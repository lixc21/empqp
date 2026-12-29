//! x86_64 AVX2+FMA unified variable-major Tile-of-8 Chebyshev ball Dual Simplex kernels.
//!
//! # Architectural Boundary
//! Compiles vectorized row loading (4x4 in-register transpose), vectorized `d <= 9` LU inversion,
//! const-`P` register-resident `n_kept <= 64` pricing, Tile-of-8 `f32` Dual Simplex (`MODE_T1` for
//! `d <= 8`, `MODE_D9` 1-YMM+1-scalar for `d == 9`, `MODE_T2` for `10 <= d <= 16`, `MODE_T3` for
//! `17 <= d <= 24`, `MODE_DYN` for `d >= 25`), and Stage-0/Stage-1 `f64` certification inside a
//! single `#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]` boundary so zero `vzeroupper`
//! transition stalls occur. Zero closures inside `#[target_feature]` and zero `mul_add` calls.

use core::arch::x86_64::*;

use crate::cheb_lp::{
    classify_cheb_row_f64, BoxScreen, CenterVec, ChebLpResult, ChebStatus, RowClass,
    PACKED_CHEB_BASIS_MAX_D, WARM_BASIS_INVALID,
};
use crate::linalg::cert_below_from_y_f64;
use crate::lp_f32::{
    certify_simplex_stage0_stage1, export_internal_basis_to_caller,
    factor_and_invert_bt_var_raw_inner_f32, invalidate_warm_basis_io, map_warm_basis_to_internal,
    refactorize_box_f32, refactorize_soa_f32, select_leaving_row_f32,
    try_init_warm_basis_box_inner_f32, try_repair_1step_box_inner_f32, CertCtx, CertOps,
    ChebDualSimplexState, ChebLpScratch, SimplexStopReason, FAST_BOX_MAX_P, FAST_LD, FAST_MAX_ROWS,
};
use crate::simd::HalfspaceSoA;

#[repr(align(32))]
struct LaneMaskTable([[u32; 8]; 8]);

static LANE_MASK: LaneMaskTable = LaneMaskTable([
    [!0, 0, 0, 0, 0, 0, 0, 0],
    [0, !0, 0, 0, 0, 0, 0, 0],
    [0, 0, !0, 0, 0, 0, 0, 0],
    [0, 0, 0, !0, 0, 0, 0, 0],
    [0, 0, 0, 0, !0, 0, 0, 0],
    [0, 0, 0, 0, 0, !0, 0, 0],
    [0, 0, 0, 0, 0, 0, !0, 0],
    [0, 0, 0, 0, 0, 0, 0, !0],
]);

#[repr(align(32))]
struct PrefixMaskTable([[u32; 8]; 9]);

static PREFIX_MASK: PrefixMaskTable = PrefixMaskTable([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [!0, 0, 0, 0, 0, 0, 0, 0],
    [!0, !0, 0, 0, 0, 0, 0, 0],
    [!0, !0, !0, 0, 0, 0, 0, 0],
    [!0, !0, !0, !0, 0, 0, 0, 0],
    [!0, !0, !0, !0, !0, 0, 0, 0],
    [!0, !0, !0, !0, !0, !0, 0, 0],
    [!0, !0, !0, !0, !0, !0, !0, 0],
    [!0, !0, !0, !0, !0, !0, !0, !0],
]);

static SUFFIX_MASK: PrefixMaskTable = PrefixMaskTable([
    [!0, !0, !0, !0, !0, !0, !0, !0],
    [0, !0, !0, !0, !0, !0, !0, !0],
    [0, 0, !0, !0, !0, !0, !0, !0],
    [0, 0, 0, !0, !0, !0, !0, !0],
    [0, 0, 0, 0, !0, !0, !0, !0],
    [0, 0, 0, 0, 0, !0, !0, !0],
    [0, 0, 0, 0, 0, 0, !0, !0],
    [0, 0, 0, 0, 0, 0, 0, !0],
    [0, 0, 0, 0, 0, 0, 0, 0],
]);

#[repr(align(32))]
struct Eye8Table([[f32; 8]; 8]);

#[repr(align(32))]
struct Aligned24([f32; 24]);

static EYE8: Eye8Table = Eye8Table([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
]);

const MODE_DYN: usize = 0;
const MODE_T1: usize = 1;
const MODE_T2: usize = 2;
const MODE_T3: usize = 3;
const MODE_D8: usize = 8;
const MODE_D9: usize = 9;

pub(crate) enum FastBoxAvx2Out {
    Terminal(ChebLpResult),
    NeedStage2 { n_kept: usize },
    Fallback,
}

#[inline(always)]
unsafe fn hw_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)))
}

#[inline(always)]
unsafe fn hw_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

#[inline(always)]
unsafe fn hmax_ps(v: __m256) -> f32 {
    let m1 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let m2 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
    _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)))
}

#[inline(always)]
unsafe fn hmin_ps(v: __m256) -> f32 {
    let m1 = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let m2 = _mm_min_ps(m1, _mm_movehl_ps(m1, m1));
    _mm_cvtss_f32(_mm_min_ss(m2, _mm_shuffle_ps::<1>(m2, m2)))
}

#[inline(always)]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let s1 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2)))
}

#[inline(always)]
unsafe fn transpose4_ps(
    r0: __m128,
    r1: __m128,
    r2: __m128,
    r3: __m128,
) -> (__m128, __m128, __m128, __m128) {
    let t0 = _mm_unpacklo_ps(r0, r1);
    let t1 = _mm_unpackhi_ps(r0, r1);
    let t2 = _mm_unpacklo_ps(r2, r3);
    let t3 = _mm_unpackhi_ps(r2, r3);
    (
        _mm_movelh_ps(t0, t2),
        _mm_movehl_ps(t2, t0),
        _mm_movelh_ps(t1, t3),
        _mm_movehl_ps(t3, t1),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn transpose8_ps(
    r0: __m256,
    r1: __m256,
    r2: __m256,
    r3: __m256,
    r4: __m256,
    r5: __m256,
    r6: __m256,
    r7: __m256,
) -> [__m256; 8] {
    let (t0, t1) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpackhi_ps(r0, r1));
    let (t2, t3) = (_mm256_unpacklo_ps(r2, r3), _mm256_unpackhi_ps(r2, r3));
    let (t4, t5) = (_mm256_unpacklo_ps(r4, r5), _mm256_unpackhi_ps(r4, r5));
    let (t6, t7) = (_mm256_unpacklo_ps(r6, r7), _mm256_unpackhi_ps(r6, r7));
    let (s0, s1) = (
        _mm256_shuffle_ps::<0x44>(t0, t2),
        _mm256_shuffle_ps::<0xEE>(t0, t2),
    );
    let (s2, s3) = (
        _mm256_shuffle_ps::<0x44>(t1, t3),
        _mm256_shuffle_ps::<0xEE>(t1, t3),
    );
    let (s4, s5) = (
        _mm256_shuffle_ps::<0x44>(t4, t6),
        _mm256_shuffle_ps::<0xEE>(t4, t6),
    );
    let (s6, s7) = (
        _mm256_shuffle_ps::<0x44>(t5, t7),
        _mm256_shuffle_ps::<0xEE>(t5, t7),
    );
    [
        _mm256_permute2f128_ps::<0x20>(s0, s4),
        _mm256_permute2f128_ps::<0x20>(s1, s5),
        _mm256_permute2f128_ps::<0x20>(s2, s6),
        _mm256_permute2f128_ps::<0x20>(s3, s7),
        _mm256_permute2f128_ps::<0x31>(s0, s4),
        _mm256_permute2f128_ps::<0x31>(s1, s5),
        _mm256_permute2f128_ps::<0x31>(s2, s6),
        _mm256_permute2f128_ps::<0x31>(s3, s7),
    ]
}

#[inline(always)]
unsafe fn hsum_pd(v: __m256d) -> f64 {
    let s1 = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v));
    _mm_cvtsd_f64(_mm_add_sd(s1, _mm_unpackhi_pd(s1, s1)))
}

#[inline(always)]
unsafe fn hmin_pd(v: __m256d) -> f64 {
    let m1 = _mm_min_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v));
    _mm_cvtsd_f64(_mm_min_sd(m1, _mm_unpackhi_pd(m1, m1)))
}

#[inline(always)]
unsafe fn mask_pd_first(k: usize) -> __m256i {
    _mm256_setr_epi64x(
        if k > 0 { -1 } else { 0 },
        if k > 1 { -1 } else { 0 },
        if k > 2 { -1 } else { 0 },
        if k > 3 { -1 } else { 0 },
    )
}

#[inline(always)]
unsafe fn reduce4_pd(r0: __m256d, r1: __m256d, r2: __m256d, r3: __m256d) -> __m256d {
    let (h01, h23) = (_mm256_hadd_pd(r0, r1), _mm256_hadd_pd(r2, r3));
    _mm256_add_pd(
        _mm256_permute2f128_pd::<0x20>(h01, h23),
        _mm256_permute2f128_pd::<0x31>(h01, h23),
    )
}

#[inline(always)]
unsafe fn nonfinite_mask_ps(v: __m256, zero: __m256) -> u32 {
    _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_sub_ps(v, v), zero)) as u32
}

#[inline(always)]
unsafe fn nonfinite_mask_pd(v: __m256d, zero: __m256d) -> i32 {
    _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_UQ>(_mm256_sub_pd(v, v), zero))
}

struct Avx2CertOps;

unsafe impl CertOps for Avx2CertOps {
    const HAS_FAST_UNIT_AOS: bool = true;

    #[inline(always)]
    fn fma32(a: f32, b: f32, c: f32) -> f32 {
        unsafe { hw_fma_f32(a, b, c) }
    }

    #[inline(always)]
    fn fma64(a: f64, b: f64, c: f64) -> f64 {
        unsafe { hw_fma_f64(a, b, c) }
    }

    #[inline(always)]
    fn factor_and_invert_bt_var_raw(st: &mut ChebDualSimplexState) -> bool {
        unsafe { factor_and_invert_bt_var_raw_avx2(st) }
    }

    #[inline(always)]
    fn try_repair_1step_box(
        st: &mut ChebDualSimplexState,
        slot: usize,
        n_kept_implicit: usize,
        pos_box: &[usize],
        neg_box: &[usize],
        soa_b: Option<&[f32]>,
    ) -> bool {
        unsafe { try_repair_1step_box_avx2(st, slot, n_kept_implicit, pos_box, neg_box, soa_b) }
    }

    #[inline(always)]
    unsafe fn eval_r_lower_unit_fast(
        a_rows: &[f64],
        b_rhs: &[f64],
        kept_indices: &[usize],
        kept_errs_norm: &[f64],
        n_kept: usize,
        p: usize,
        center: &[f64],
        early_abort_neg: bool,
    ) -> (f64, f64) {
        if p <= 8 {
            eval_r_lower_64_aos_cap_avx2::<8>(
                a_rows.as_ptr(),
                a_rows.len(),
                b_rhs.as_ptr(),
                kept_indices.as_ptr(),
                kept_errs_norm.as_ptr(),
                n_kept,
                p,
                center,
                early_abort_neg,
            )
        } else {
            eval_r_lower_64_aos_cap_avx2::<FAST_BOX_MAX_P>(
                a_rows.as_ptr(),
                a_rows.len(),
                b_rhs.as_ptr(),
                kept_indices.as_ptr(),
                kept_errs_norm.as_ptr(),
                n_kept,
                p,
                center,
                early_abort_neg,
            )
        }
    }

    #[inline(always)]
    unsafe fn bt_var_dual_add(
        bt_var: &[f32],
        stride: usize,
        d: usize,
        ry: &[f64],
        y_out: &mut [f64],
    ) {
        let bt_ptr = bt_var.as_ptr();
        if d == 8 && stride == 8 {
            let (mut y_lo, mut y_hi) = (
                _mm256_loadu_pd(y_out.as_ptr()),
                _mm256_loadu_pd(y_out.as_ptr().add(4)),
            );
            for j in 0..8 {
                let rjv = _mm256_set1_pd(*ry.get_unchecked(j));
                let rp = bt_ptr.add(j * 8);
                y_lo = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(rp)), rjv, y_lo);
                y_hi = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(4))), rjv, y_hi);
            }
            _mm256_storeu_pd(y_out.as_mut_ptr(), y_lo);
            _mm256_storeu_pd(y_out.as_mut_ptr().add(4), y_hi);
            return;
        }
        if d == 9 && stride == 16 {
            let (mut y_lo, mut y_hi) = (
                _mm256_loadu_pd(y_out.as_ptr()),
                _mm256_loadu_pd(y_out.as_ptr().add(4)),
            );
            let mut y8 = *y_out.get_unchecked(8);
            for j in 0..9 {
                let rj = *ry.get_unchecked(j);
                let rjv = _mm256_set1_pd(rj);
                let rp = bt_ptr.add(j * 16);
                y_lo = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(rp)), rjv, y_lo);
                y_hi = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(4))), rjv, y_hi);
                y8 = hw_fma_f64(*rp.add(8) as f64, rj, y8);
            }
            _mm256_storeu_pd(y_out.as_mut_ptr(), y_lo);
            _mm256_storeu_pd(y_out.as_mut_ptr().add(4), y_hi);
            *y_out.get_unchecked_mut(8) = y8;
            return;
        }
        let n_tiles = stride >> 3;
        let mut y8 = [0.0f64; 8];
        for t in 0..n_tiles {
            let (off, lanes) = (t * 8, (d - t * 8).min(8));
            y8[..lanes].copy_from_slice(&y_out[off..off + lanes]);
            let (mut y_lo, mut y_hi) = (
                _mm256_loadu_pd(y8.as_ptr()),
                _mm256_loadu_pd(y8.as_ptr().add(4)),
            );
            for j in 0..d {
                let rjv = _mm256_set1_pd(*ry.get_unchecked(j));
                let rp = bt_ptr.add(j * stride + off);
                y_lo = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(rp)), rjv, y_lo);
                if lanes > 4 {
                    y_hi = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(4))), rjv, y_hi);
                }
            }
            _mm256_storeu_pd(y8.as_mut_ptr(), y_lo);
            if lanes > 4 {
                _mm256_storeu_pd(y8.as_mut_ptr().add(4), y_hi);
            }
            y_out[off..off + lanes].copy_from_slice(&y8[..lanes]);
        }
    }

    #[inline(always)]
    unsafe fn bt_var_primal_add(
        bt_var: &[f32],
        stride: usize,
        d: usize,
        rx: &[f64],
        x_in: &[f64],
        x_out: &mut [f64],
    ) {
        let bt_ptr = bt_var.as_ptr();
        if stride == 8 {
            let mut rx8 = [0.0f64; 8];
            rx8[..d].copy_from_slice(&rx[..d]);
            let (rx_lo, rx_hi) = (
                _mm256_loadu_pd(rx8.as_ptr()),
                _mm256_loadu_pd(rx8.as_ptr().add(4)),
            );
            let pmask = _mm256_castsi256_ps(_mm256_load_si256(
                PREFIX_MASK.0[d].as_ptr() as *const __m256i
            ));
            for j in 0..d {
                let bv = _mm256_and_ps(_mm256_loadu_ps(bt_ptr.add(j * 8)), pmask);
                let v0 = _mm256_cvtps_pd(_mm256_castps256_ps128(bv));
                let v1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(bv));
                let acc = _mm256_fmadd_pd(v1, rx_hi, _mm256_mul_pd(v0, rx_lo));
                *x_out.get_unchecked_mut(j) = *x_in.get_unchecked(j) + hsum_pd(acc);
            }
        } else if d == 9 && stride == 16 {
            let (rx_lo, rx_hi) = (
                _mm256_loadu_pd(rx.as_ptr()),
                _mm256_loadu_pd(rx.as_ptr().add(4)),
            );
            let rx8 = *rx.get_unchecked(8);
            for j in 0..9 {
                let rp = bt_ptr.add(j * 16);
                let v0 = _mm256_cvtps_pd(_mm_loadu_ps(rp));
                let v1 = _mm256_cvtps_pd(_mm_loadu_ps(rp.add(4)));
                let acc = _mm256_fmadd_pd(v1, rx_hi, _mm256_mul_pd(v0, rx_lo));
                *x_out.get_unchecked_mut(j) =
                    *x_in.get_unchecked(j) + hw_fma_f64(*rp.add(8) as f64, rx8, hsum_pd(acc));
            }
        } else {
            let n_tiles = stride >> 3;
            let last_lanes = d - 8 * (n_tiles - 1);
            let pmask = _mm256_castsi256_ps(_mm256_load_si256(
                PREFIX_MASK.0[last_lanes].as_ptr() as *const __m256i
            ));
            let mut rx_tail = [0.0f64; 8];
            let tail_off = (n_tiles - 1) * 8;
            rx_tail[..last_lanes].copy_from_slice(&rx[tail_off..d]);
            let (rxt_lo, rxt_hi) = (
                _mm256_loadu_pd(rx_tail.as_ptr()),
                _mm256_loadu_pd(rx_tail.as_ptr().add(4)),
            );
            let rx_ptr = rx.as_ptr();
            for j in 0..d {
                let rp = bt_ptr.add(j * stride);
                let (mut a0, mut a1) = (_mm256_setzero_pd(), _mm256_setzero_pd());
                for t in 0..(n_tiles - 1) {
                    let off = t * 8;
                    a0 = _mm256_fmadd_pd(
                        _mm256_cvtps_pd(_mm_loadu_ps(rp.add(off))),
                        _mm256_loadu_pd(rx_ptr.add(off)),
                        a0,
                    );
                    a1 = _mm256_fmadd_pd(
                        _mm256_cvtps_pd(_mm_loadu_ps(rp.add(off + 4))),
                        _mm256_loadu_pd(rx_ptr.add(off + 4)),
                        a1,
                    );
                }
                let bv = _mm256_and_ps(_mm256_loadu_ps(rp.add(tail_off)), pmask);
                a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(bv)), rxt_lo, a0);
                a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(bv)), rxt_hi, a1);
                *x_out.get_unchecked_mut(j) =
                    *x_in.get_unchecked(j) + hsum_pd(_mm256_add_pd(a0, a1));
            }
        }
    }
}

#[inline(always)]
unsafe fn init_unit_box_implicit_avx2(st: &mut ChebDualSimplexState, p: usize, n_kept: usize) {
    st.prepare_dim(p);
    let (d, stride) = (st.d, st.stride);
    let zero = _mm256_setzero_ps();
    let (bt_ptr, x_ptr, bas_ptr) = (
        st.bt_var.as_mut_ptr(),
        st.x.as_mut_ptr(),
        st.basis.as_mut_ptr(),
    );
    let mut off = 0usize;
    while off < d * stride {
        _mm256_storeu_ps(bt_ptr.add(off), zero);
        off += 8;
    }
    let mut xoff = 0usize;
    while xoff < stride {
        _mm256_storeu_ps(x_ptr.add(xoff), zero);
        xoff += 8;
    }
    *bas_ptr = n_kept;
    *bas_ptr.add(1) = n_kept + 1;
    *bt_ptr = 0.5;
    *bt_ptr.add(1) = -0.5;
    *bt_ptr.add(p * stride) = 0.5;
    *bt_ptr.add(p * stride + 1) = 0.5;
    let mut in_box = 0b11u64;
    for j in 1..p {
        *bas_ptr.add(j + 1) = n_kept + 2 * j;
        let roff = j * stride;
        *bt_ptr.add(roff) = -0.5;
        *bt_ptr.add(roff + 1) = -0.5;
        *bt_ptr.add(roff + j + 1) = 1.0;
        in_box |= 1u64 << (2 * j);
    }
    *x_ptr.add(p) = 1.0;
    st.in_basis_real = 0;
    st.skipped_real = 0;
    st.in_basis_box = in_box;
    st.skipped_box = 0;
    st.best_obj = 1.0;
    st.pivots_since_refact = 0;
    st.stall_count = 0;
    st.iters = 0;
    st.refact_retried = false;
    st.first_origin = true;
}

/// Fast AVX2+FMA compensated primal lower bound for unit-norm rows + unit box (`2 <= p <= CAP_P`).
/// Uses runtime `p` for all error constants and fail-closed finiteness checks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn eval_r_lower_64_aos_cap_avx2<const CAP_P: usize>(
    a_ptr: *const f64,
    a_len: usize,
    b_ptr: *const f64,
    ki_ptr: *const usize,
    ke_ptr: *const f64,
    n_kept: usize,
    p: usize,
    center: &[f64],
    early_abort_neg: bool,
) -> (f64, f64) {
    let (mut c_norm2, mut c_inf, mut r_lower, mut r_nom) =
        (0.0f64, 0.0f64, f64::INFINITY, f64::INFINITY);
    for j in 0..p {
        let th = center[j];
        if !th.is_finite() {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        c_inf = c_inf.max(th.abs());
        c_norm2 = hw_fma_f64(th, th, c_norm2);
        let (m_hi, m_lo) = (1.0 - th - 4.0e-16, 1.0 + th - 4.0e-16);
        r_lower = r_lower.min(m_hi).min(m_lo);
        r_nom = r_nom.min(m_hi).min(m_lo);
    }
    let c_raw = if c_norm2 < 1e-200 && c_inf > 0.0 {
        c_inf * (p as f64).sqrt()
    } else {
        c_norm2.sqrt()
    };
    let c_norm = c_raw * (1.0 + ((p + 2) as f64) * f64::EPSILON);
    if !c_norm.is_finite() {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    if (early_abort_neg && r_lower < -1e-9) || n_kept == 0 {
        return (r_lower, r_nom);
    }

    let mut c_pad = [0.0f64; CAP_P];
    c_pad[..p].copy_from_slice(&center[..p]);
    let (c_ptr, zero_pd, sign_pd) = (c_pad.as_ptr(), _mm256_setzero_pd(), _mm256_set1_pd(-0.0));
    let c_lo = _mm256_loadu_pd(c_ptr);
    let c_hi = if p > 4 {
        _mm256_loadu_pd(c_ptr.add(4))
    } else {
        zero_pd
    };
    let (mask_lo, mask_hi) = (
        mask_pd_first(p.min(4)),
        mask_pd_first(p.saturating_sub(4).min(4)),
    );
    let (mask_lo_pd, mask_hi_pd) = (_mm256_castsi256_pd(mask_lo), _mm256_castsi256_pd(mask_hi));
    let (rem, mask_rem) = (p & 3, mask_pd_first(p & 3));

    let (mut v_r_lower, mut v_r_nom) =
        (_mm256_set1_pd(f64::INFINITY), _mm256_set1_pd(f64::INFINITY));
    let v_cnorm = _mm256_set1_pd(c_norm * (1.0 + 4.0 * f64::EPSILON));
    let v_err_scale = _mm256_set1_pd(((p + 6) as f64) * 1.15e-16);
    let v_guard = _mm256_set1_pd(((p + 6) as f64) * 1.12e-16);
    let (v_min_pos, v_neg_abort) = (_mm256_set1_pd(2e-300), _mm256_set1_pd(-1e-9));

    let (mut r, mut aborted) = (0usize, false);
    let (p_le4, p_5_8) = (CAP_P == 8 && p <= 4, CAP_P == 8 && p > 4);
    while r + 4 <= n_kept {
        let (i0, i1, i2, i3) = (
            *ki_ptr.add(r),
            *ki_ptr.add(r + 1),
            *ki_ptr.add(r + 2),
            *ki_ptr.add(r + 3),
        );
        let (p0, p1, p2, p3) = (
            a_ptr.add(i0 * p),
            a_ptr.add(i1 * p),
            a_ptr.add(i2 * p),
            a_ptr.add(i3 * p),
        );
        let dot = if p_le4 {
            if p == 4 {
                reduce4_pd(
                    _mm256_mul_pd(_mm256_loadu_pd(p0), c_lo),
                    _mm256_mul_pd(_mm256_loadu_pd(p1), c_lo),
                    _mm256_mul_pd(_mm256_loadu_pd(p2), c_lo),
                    _mm256_mul_pd(_mm256_loadu_pd(p3), c_lo),
                )
            } else if i3 * p + 4 <= a_len {
                reduce4_pd(
                    _mm256_mul_pd(_mm256_and_pd(_mm256_loadu_pd(p0), mask_lo_pd), c_lo),
                    _mm256_mul_pd(_mm256_and_pd(_mm256_loadu_pd(p1), mask_lo_pd), c_lo),
                    _mm256_mul_pd(_mm256_and_pd(_mm256_loadu_pd(p2), mask_lo_pd), c_lo),
                    _mm256_mul_pd(_mm256_and_pd(_mm256_loadu_pd(p3), mask_lo_pd), c_lo),
                )
            } else {
                reduce4_pd(
                    _mm256_mul_pd(_mm256_maskload_pd(p0, mask_lo), c_lo),
                    _mm256_mul_pd(_mm256_maskload_pd(p1, mask_lo), c_lo),
                    _mm256_mul_pd(_mm256_maskload_pd(p2, mask_lo), c_lo),
                    _mm256_mul_pd(_mm256_maskload_pd(p3, mask_lo), c_lo),
                )
            }
        } else if p_5_8 {
            if p == 8 {
                reduce4_pd(
                    _mm256_fmadd_pd(
                        _mm256_loadu_pd(p0.add(4)),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p0), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_loadu_pd(p1.add(4)),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p1), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_loadu_pd(p2.add(4)),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p2), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_loadu_pd(p3.add(4)),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p3), c_lo),
                    ),
                )
            } else if i3 * p + 8 <= a_len {
                reduce4_pd(
                    _mm256_fmadd_pd(
                        _mm256_and_pd(_mm256_loadu_pd(p0.add(4)), mask_hi_pd),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p0), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_and_pd(_mm256_loadu_pd(p1.add(4)), mask_hi_pd),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p1), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_and_pd(_mm256_loadu_pd(p2.add(4)), mask_hi_pd),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p2), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_and_pd(_mm256_loadu_pd(p3.add(4)), mask_hi_pd),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p3), c_lo),
                    ),
                )
            } else {
                reduce4_pd(
                    _mm256_fmadd_pd(
                        _mm256_maskload_pd(p0.add(4), mask_hi),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p0), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_maskload_pd(p1.add(4), mask_hi),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p1), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_maskload_pd(p2.add(4), mask_hi),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p2), c_lo),
                    ),
                    _mm256_fmadd_pd(
                        _mm256_maskload_pd(p3.add(4), mask_hi),
                        c_hi,
                        _mm256_mul_pd(_mm256_loadu_pd(p3), c_lo),
                    ),
                )
            }
        } else {
            let (mut d0, mut d1, mut d2, mut d3) = (
                _mm256_mul_pd(_mm256_loadu_pd(p0), c_lo),
                _mm256_mul_pd(_mm256_loadu_pd(p1), c_lo),
                _mm256_mul_pd(_mm256_loadu_pd(p2), c_lo),
                _mm256_mul_pd(_mm256_loadu_pd(p3), c_lo),
            );
            let mut j = 4usize;
            while j + 4 <= p {
                let cv = _mm256_loadu_pd(c_ptr.add(j));
                d0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0.add(j)), cv, d0);
                d1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1.add(j)), cv, d1);
                d2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2.add(j)), cv, d2);
                d3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3.add(j)), cv, d3);
                j += 4;
            }
            if rem > 0 {
                let cv = _mm256_loadu_pd(c_ptr.add(j));
                d0 = _mm256_fmadd_pd(_mm256_maskload_pd(p0.add(j), mask_rem), cv, d0);
                d1 = _mm256_fmadd_pd(_mm256_maskload_pd(p1.add(j), mask_rem), cv, d1);
                d2 = _mm256_fmadd_pd(_mm256_maskload_pd(p2.add(j), mask_rem), cv, d2);
                d3 = _mm256_fmadd_pd(_mm256_maskload_pd(p3.add(j), mask_rem), cv, d3);
            }
            reduce4_pd(d0, d1, d2, d3)
        };
        let bi = _mm256_setr_pd(
            *b_ptr.add(i0),
            *b_ptr.add(i1),
            *b_ptr.add(i2),
            *b_ptr.add(i3),
        );
        let mag = _mm256_add_pd(
            v_cnorm,
            _mm256_add_pd(
                _mm256_andnot_pd(sign_pd, bi),
                _mm256_andnot_pd(sign_pd, dot),
            ),
        );
        let raw_q = _mm256_sub_pd(
            _mm256_sub_pd(bi, dot),
            _mm256_fmadd_pd(v_err_scale, mag, v_min_pos),
        );
        let gq = _mm256_fnmadd_pd(v_guard, _mm256_andnot_pd(sign_pd, raw_q), raw_q);
        let margin = _mm256_sub_pd(gq, _mm256_loadu_pd(ke_ptr.add(r)));
        if (nonfinite_mask_pd(margin, zero_pd) | nonfinite_mask_pd(gq, zero_pd)) != 0 {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        v_r_nom = _mm256_min_pd(v_r_nom, gq);
        v_r_lower = _mm256_min_pd(v_r_lower, margin);
        if early_abort_neg
            && _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(margin, v_neg_abort)) != 0
        {
            aborted = true;
            break;
        }
        r += 4;
    }

    r_lower = r_lower.min(hmin_pd(v_r_lower));
    r_nom = r_nom.min(hmin_pd(v_r_nom));
    if !aborted {
        let (cn_s, err_s, guard) = (
            c_norm * (1.0 + 4.0 * f64::EPSILON),
            ((p + 6) as f64) * 1.15e-16,
            ((p + 6) as f64) * 1.12e-16,
        );
        while r < n_kept {
            let orig_i = *ki_ptr.add(r);
            let rp = a_ptr.add(orig_i * p);
            let mut dot_v = if p >= 4 {
                _mm256_mul_pd(_mm256_loadu_pd(rp), c_lo)
            } else {
                _mm256_mul_pd(_mm256_maskload_pd(rp, mask_lo), c_lo)
            };
            let mut j = 4usize;
            while j + 4 <= p {
                dot_v = _mm256_fmadd_pd(
                    _mm256_loadu_pd(rp.add(j)),
                    _mm256_loadu_pd(c_ptr.add(j)),
                    dot_v,
                );
                j += 4;
            }
            if p > 4 && rem > 0 {
                dot_v = _mm256_fmadd_pd(
                    _mm256_maskload_pd(rp.add(j), mask_rem),
                    _mm256_loadu_pd(c_ptr.add(j)),
                    dot_v,
                );
            }
            let (dot, bi) = (hsum_pd(dot_v), *b_ptr.add(orig_i));
            let raw_q = (bi - dot) - hw_fma_f64(err_s, cn_s + bi.abs() + dot.abs(), 2e-300);
            let gq = hw_fma_f64(-guard, raw_q.abs(), raw_q);
            let margin = gq - *ke_ptr.add(r);
            if !margin.is_finite() || !gq.is_finite() {
                return (f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
            r_nom = r_nom.min(gq);
            r_lower = r_lower.min(margin);
            if early_abort_neg && margin < -1e-9 {
                break;
            }
            r += 1;
        }
    }
    if r_lower.is_finite() && r_nom.is_finite() {
        (r_lower, r_nom)
    } else {
        (f64::NEG_INFINITY, f64::NEG_INFINITY)
    }
}

// ---------------------------------------------------------------------------
// Single-Pass AVX2 Row Loader (`2 <= p <= 32`, `q_eff <= 64`, Implicit Unit Box)
// ---------------------------------------------------------------------------

enum LoadBoxOut {
    Ready {
        n_kept: usize,
        max_err: f64,
        all_unit_norms: bool,
        min_b_minus_err: f64,
    },
    Early(FastBoxAvx2Out),
}

#[cold]
#[inline(never)]
fn classify_degen_row_avx2(
    scratch: &mut ChebLpScratch,
    row: &[f64],
    b_val: f64,
    err_opt: Option<f64>,
    row_idx: usize,
    q_orig: usize,
    p: usize,
    unit_rows: bool,
) -> RowClass {
    let rc = classify_cheb_row_f64(
        row,
        b_val,
        err_opt,
        row_idx,
        q_orig,
        p,
        unit_rows,
        BoxScreen::InfeasAndRedundant,
    );
    if let RowClass::Terminal {
        ref res,
        cert_weight,
    } = rc
    {
        if res.status == ChebStatus::Infeasible {
            scratch.set_cert_single(row_idx, cert_weight);
        }
    }
    rc
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn cert_boxhit_single_avx2(
    scratch: &mut ChebLpScratch,
    row: &[f64],
    b_val: f64,
    norm: f64,
    ei_pos: f64,
    inv_n: f64,
    row_idx: usize,
    p: usize,
) -> Option<FastBoxAvx2Out> {
    if let Some(r_up) = cert_below_from_y_f64(row, &[b_val], &[norm], &[ei_pos], 1, p, &[inv_n]) {
        if r_up < 0.0 {
            scratch.set_cert_single(row_idx, inv_n);
            return Some(FastBoxAvx2Out::Terminal(ChebLpResult::infeasible_fast(
                r_up, 0,
            )));
        }
    }
    None
}

#[inline(always)]
unsafe fn store_transpose4_box8(
    at_dst: *mut f32,
    base: usize,
    p: usize,
    blk_lo: &[__m128; 4],
    blk_hi: &[__m128; 4],
) {
    let (c0, c1, c2, c3) = transpose4_ps(blk_lo[0], blk_lo[1], blk_lo[2], blk_lo[3]);
    _mm_storeu_ps(at_dst.add(base), c0);
    _mm_storeu_ps(at_dst.add(FAST_LD + base), c1);
    if p > 2 {
        _mm_storeu_ps(at_dst.add(2 * FAST_LD + base), c2);
    }
    if p > 3 {
        _mm_storeu_ps(at_dst.add(3 * FAST_LD + base), c3);
    }
    if p > 4 {
        let (c4, c5, c6, c7) = transpose4_ps(blk_hi[0], blk_hi[1], blk_hi[2], blk_hi[3]);
        _mm_storeu_ps(at_dst.add(4 * FAST_LD + base), c4);
        if p > 5 {
            _mm_storeu_ps(at_dst.add(5 * FAST_LD + base), c5);
        }
        if p > 6 {
            _mm_storeu_ps(at_dst.add(6 * FAST_LD + base), c6);
        }
        if p > 7 {
            _mm_storeu_ps(at_dst.add(7 * FAST_LD + base), c7);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn reserve_kept_fast(scratch: &mut ChebLpScratch) {
    if scratch.kept_indices.capacity() < FAST_LD {
        scratch.kept_indices.reserve(FAST_LD);
    }
    if scratch.kept_norms.capacity() < FAST_LD {
        scratch.kept_norms.reserve(FAST_LD);
    }
    if scratch.kept_errs_norm.capacity() < FAST_LD {
        scratch.kept_errs_norm.reserve(FAST_LD);
    }
}

/// Unified single-pass AVX2 row loader for implicit unit-box LPs (`2 <= p <= CAP_P`).
/// Specializes via `UNIT_ROWS` and `FIXED_P` (`0` = runtime `p`) to preserve the zero-branch
/// `vmovupd + vandpd` and 4x4 in-register transpose fast path for `p = 7, 8` unit-norm rows.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn load_unit_box_fast_core_avx2<
    const CAP_P: usize,
    const UNIT_ROWS: bool,
    const FIXED_P: usize,
>(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q_eff: usize,
    p_arg: usize,
    q_orig: usize,
    unit_rows_arg: bool,
) -> LoadBoxOut {
    let p = if FIXED_P != 0 { FIXED_P } else { p_arg };
    let unit_rows = if UNIT_ROWS { true } else { unit_rows_arg };

    if scratch.fast_a_cols.len() < p * FAST_LD {
        scratch.fast_a_cols.resize(p * FAST_LD, 0.0);
    }
    if scratch.fast_b.len() < FAST_LD {
        scratch.fast_b.resize(FAST_LD, f32::INFINITY);
    }
    scratch.kept_indices.clear();
    scratch.kept_norms.clear();
    scratch.kept_errs_norm.clear();
    if scratch.kept_indices.capacity() < FAST_LD
        || scratch.kept_norms.capacity() < FAST_LD
        || scratch.kept_errs_norm.capacity() < FAST_LD
    {
        reserve_kept_fast(scratch);
    }

    let zero_pd = _mm256_setzero_pd();
    let sign_pd = _mm256_set1_pd(-0.0);
    let zero_128 = _mm_setzero_ps();
    let rem = p & 3;
    let mask_lo = mask_pd_first(p.min(4));
    let mask_hi = mask_pd_first(p.saturating_sub(4).min(4));
    let mask_rem = mask_pd_first(rem);
    let mask_lo_pd = _mm256_castsi256_pd(mask_lo);
    let mask_hi_pd = _mm256_castsi256_pd(mask_hi);

    let mut max_err = 0.0f64;
    let mut all_unit_norms = true;
    let mut n_kept = 0usize;
    let mut min_b_minus_err = 1.0f64;

    let at_dst = scratch.fast_a_cols.as_mut_ptr();
    let b_dst = scratch.fast_b.as_mut_ptr();
    let ki_dst = scratch.kept_indices.as_mut_ptr();
    let kn_dst = scratch.kept_norms.as_mut_ptr();
    let ke_dst = scratch.kept_errs_norm.as_mut_ptr();
    let a_base = a_rows.as_ptr();
    let b_base = b_rhs.as_ptr();
    let err_ptr = match row_err_norm {
        Some(e) => e.as_ptr(),
        None => core::ptr::null(),
    };

    let mut row32 = [0.0f32; CAP_P];
    let mut blk_lo = [zero_128; 4];
    let mut blk_hi = [zero_128; 4];
    let mut blk_cnt = 0usize;

    for i in 0..q_eff {
        let row_ptr = a_base.add(i * p);
        let b_val = *b_base.add(i);
        let ei = if !err_ptr.is_null() {
            *err_ptr.add(i)
        } else {
            0.0
        };
        if !b_val.is_finite() || !ei.is_finite() {
            return LoadBoxOut::Early(FastBoxAvx2Out::Terminal(ChebLpResult::numerical_error(
                p, q_orig, 0,
            )));
        }
        let ei_pos = ei.max(0.0);

        let mut v_lo = zero_pd;
        let mut v_hi = zero_pd;
        let (a_l1_raw, nrm2) = if CAP_P == 8 {
            v_lo = if p >= 4 {
                _mm256_loadu_pd(row_ptr)
            } else if i + 1 < q_eff {
                _mm256_and_pd(_mm256_loadu_pd(row_ptr), mask_lo_pd)
            } else {
                _mm256_maskload_pd(row_ptr, mask_lo)
            };
            v_hi = if p == 8 {
                _mm256_loadu_pd(row_ptr.add(4))
            } else if p > 4 {
                if i + 1 < q_eff {
                    _mm256_and_pd(_mm256_loadu_pd(row_ptr.add(4)), mask_hi_pd)
                } else {
                    _mm256_maskload_pd(row_ptr.add(4), mask_hi)
                }
            } else {
                zero_pd
            };
            let abs_lo = _mm256_andnot_pd(sign_pd, v_lo);
            let l1 = if p > 4 {
                hsum_pd(_mm256_add_pd(abs_lo, _mm256_andnot_pd(sign_pd, v_hi)))
            } else {
                hsum_pd(abs_lo)
            };
            let sq = if unit_rows {
                1.0
            } else if p > 4 {
                hsum_pd(_mm256_fmadd_pd(v_hi, v_hi, _mm256_mul_pd(v_lo, v_lo)))
            } else {
                hsum_pd(_mm256_mul_pd(v_lo, v_lo))
            };
            (l1, sq)
        } else {
            let mut vl1 = zero_pd;
            let mut vsq = zero_pd;
            let mut j = 0usize;
            while j + 4 <= p {
                let v = _mm256_loadu_pd(row_ptr.add(j));
                vl1 = _mm256_add_pd(vl1, _mm256_andnot_pd(sign_pd, v));
                if !unit_rows {
                    vsq = _mm256_fmadd_pd(v, v, vsq);
                }
                j += 4;
            }
            if rem > 0 {
                let v = _mm256_maskload_pd(row_ptr.add(j), mask_rem);
                vl1 = _mm256_add_pd(vl1, _mm256_andnot_pd(sign_pd, v));
                if !unit_rows {
                    vsq = _mm256_fmadd_pd(v, v, vsq);
                }
            }
            (hsum_pd(vl1), if unit_rows { 1.0 } else { hsum_pd(vsq) })
        };

        let is_degen = if unit_rows {
            !(a_l1_raw > 0.0) || !a_l1_raw.is_finite()
        } else {
            !a_l1_raw.is_finite()
                || !nrm2.is_finite()
                || nrm2.sqrt() <= 1e-14 * a_l1_raw.max(b_val.abs()).max(1.0)
        };

        let (norm, inv_n, b_unit, a_l1) = if is_degen {
            let row = core::slice::from_raw_parts(row_ptr, p);
            let err_opt = if !err_ptr.is_null() { Some(ei) } else { None };
            match classify_degen_row_avx2(scratch, row, b_val, err_opt, i, q_orig, p, unit_rows) {
                RowClass::Redundant => continue,
                RowClass::Terminal { res, .. } => {
                    return LoadBoxOut::Early(FastBoxAvx2Out::Terminal(res));
                }
                RowClass::Keep { norm: nrm } => {
                    if nrm != 1.0 {
                        all_unit_norms = false;
                    }
                    let inv = 1.0 / nrm;
                    let bu = b_val * inv;
                    let al1 = if a_l1_raw.is_finite() {
                        a_l1_raw * inv
                    } else {
                        let mut s = 0.0f64;
                        for j in 0..p {
                            s += (*row_ptr.add(j) * inv).abs();
                        }
                        s
                    };
                    if !inv.is_finite() || !bu.is_finite() || !al1.is_finite() {
                        return LoadBoxOut::Early(FastBoxAvx2Out::Fallback);
                    }
                    (nrm, inv, bu, al1)
                }
            }
        } else if unit_rows || (nrm2 - 1.0).abs() <= 2.0 * f64::EPSILON {
            (1.0f64, 1.0f64, b_val, a_l1_raw)
        } else {
            let nrm = nrm2.sqrt();
            all_unit_norms = false;
            let inv = 1.0 / nrm;
            (nrm, inv, b_val * inv, a_l1_raw * inv)
        };

        if b_unit > a_l1 + 1.0 + ei_pos {
            continue;
        }
        if b_unit + a_l1 + ei_pos < 0.0 {
            let row = core::slice::from_raw_parts(row_ptr, p);
            if let Some(early) =
                cert_boxhit_single_avx2(scratch, row, b_val, norm, ei_pos, inv_n, i, p)
            {
                return LoadBoxOut::Early(early);
            }
        }

        let bf = b_unit as f32;
        if !bf.is_finite() {
            return LoadBoxOut::Early(FastBoxAvx2Out::Fallback);
        }

        if CAP_P == 8 {
            if inv_n != 1.0 {
                let iv = _mm256_set1_pd(inv_n);
                v_lo = _mm256_mul_pd(v_lo, iv);
                if p > 4 {
                    v_hi = _mm256_mul_pd(v_hi, iv);
                }
            }
            let f_lo = _mm256_cvtpd_ps(v_lo);
            let f_hi = if p > 4 {
                _mm256_cvtpd_ps(v_hi)
            } else {
                zero_128
            };
            if a_l1 > 1e30 {
                let bad_lo = (_mm_movemask_ps(_mm_cmpneq_ps(_mm_sub_ps(f_lo, f_lo), zero_128))
                    as u32)
                    & ((1u32 << p.min(4)) - 1);
                let bad_hi = if p > 4 {
                    (_mm_movemask_ps(_mm_cmpneq_ps(_mm_sub_ps(f_hi, f_hi), zero_128)) as u32)
                        & ((1u32 << (p - 4)) - 1)
                } else {
                    0
                };
                if (bad_lo | bad_hi) != 0 {
                    return LoadBoxOut::Early(FastBoxAvx2Out::Fallback);
                }
            }
            blk_lo[blk_cnt] = f_lo;
            blk_hi[blk_cnt] = f_hi;
            blk_cnt += 1;
        } else {
            let iv = _mm256_set1_pd(inv_n);
            let mut j = 0usize;
            while j + 4 <= p {
                let v = if inv_n != 1.0 {
                    _mm256_mul_pd(_mm256_loadu_pd(row_ptr.add(j)), iv)
                } else {
                    _mm256_loadu_pd(row_ptr.add(j))
                };
                _mm_storeu_ps(row32.as_mut_ptr().add(j), _mm256_cvtpd_ps(v));
                j += 4;
            }
            if rem > 0 {
                let mut v = _mm256_maskload_pd(row_ptr.add(j), mask_rem);
                if inv_n != 1.0 {
                    v = _mm256_mul_pd(v, iv);
                }
                let mut tail4 = [0.0f32; 4];
                _mm_storeu_ps(tail4.as_mut_ptr(), _mm256_cvtpd_ps(v));
                row32[j..(rem + j)].copy_from_slice(&tail4[..rem]);
            }
            if a_l1 > 1e30 {
                for jj in 0..p {
                    if !row32[jj].is_finite() {
                        return LoadBoxOut::Early(FastBoxAvx2Out::Fallback);
                    }
                }
            }
            for jj in 0..p {
                *at_dst.add(jj * FAST_LD + n_kept) = row32[jj];
            }
        }

        *b_dst.add(n_kept) = bf;
        *ki_dst.add(n_kept) = i;
        *kn_dst.add(n_kept) = norm;
        *ke_dst.add(n_kept) = ei_pos;
        max_err = max_err.max(ei_pos);
        min_b_minus_err = min_b_minus_err.min(b_unit - ei_pos);
        n_kept += 1;
        if CAP_P == 8 && blk_cnt == 4 {
            store_transpose4_box8(at_dst, n_kept - 4, p, &blk_lo, &blk_hi);
            blk_cnt = 0;
        }
    }

    scratch.kept_indices.set_len(n_kept);
    scratch.kept_norms.set_len(n_kept);
    scratch.kept_errs_norm.set_len(n_kept);
    let n_pad = (n_kept + 7) & !7;
    if CAP_P == 8 {
        if blk_cnt > 0 {
            let base = n_kept - blk_cnt;
            for k in blk_cnt..4 {
                blk_lo[k] = zero_128;
                blk_hi[k] = zero_128;
            }
            store_transpose4_box8(at_dst, base, p, &blk_lo, &blk_hi);
            let written = base + 4;
            if written < n_pad {
                for j in 0..p {
                    _mm_storeu_ps(at_dst.add(j * FAST_LD + written), zero_128);
                }
            }
        } else if n_kept < n_pad {
            for j in 0..p {
                _mm_storeu_ps(at_dst.add(j * FAST_LD + n_kept), zero_128);
            }
        }
    } else {
        for j in 0..p {
            for lane in n_kept..n_pad {
                *at_dst.add(j * FAST_LD + lane) = 0.0;
            }
        }
    }
    for lane in n_kept..n_pad {
        *b_dst.add(lane) = f32::INFINITY;
    }
    LoadBoxOut::Ready {
        n_kept,
        max_err,
        all_unit_norms,
        min_b_minus_err,
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn load_unit_box_fast_large_p_avx2(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q_eff: usize,
    p: usize,
    q_orig: usize,
    unit_rows: bool,
) -> LoadBoxOut {
    load_unit_box_fast_core_avx2::<FAST_BOX_MAX_P, false, 0>(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q_eff,
        p,
        q_orig,
        unit_rows,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn load_unit_box_fast_p8_fallback_avx2(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q_eff: usize,
    p: usize,
    q_orig: usize,
    unit_rows: bool,
) -> LoadBoxOut {
    load_unit_box_fast_core_avx2::<8, false, 0>(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q_eff,
        p,
        q_orig,
        unit_rows,
    )
}

// ---------------------------------------------------------------------------
// AVX2 Pricing Kernels (Implicit-Box `n_kept <= 64, p <= 32` & General SoA)
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn price_first_iter_avx2(
    b_ptr: *const f32,
    n_blk: usize,
    tol_rc: f32,
) -> Option<(usize, f32)> {
    if n_blk == 0 {
        return None;
    }
    let mut mn = _mm256_loadu_ps(b_ptr);
    for k in 1..n_blk {
        mn = _mm256_min_ps(mn, _mm256_loadu_ps(b_ptr.add(k * 8)));
    }
    let min_b = hmin_ps(mn);
    let viol = 1.0f32 - min_b;
    if !min_b.is_finite() || viol <= tol_rc {
        return None;
    }
    let bvv = _mm256_set1_ps(min_b);
    for blk in 0..n_blk {
        let msk = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(
            _mm256_loadu_ps(b_ptr.add(blk * 8)),
            bvv,
        )) as u32;
        if msk != 0 {
            return Some((blk * 8 + msk.trailing_zeros() as usize, viol));
        }
    }
    None
}

#[inline(always)]
unsafe fn price_scan_block_avx2(
    tv: __m256,
    b_off: usize,
    avail_b: u32,
    vb: &mut __m256,
    best_idx: &mut usize,
    best_val: &mut f32,
) {
    let mut gt = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(tv, *vb)) as u32) & avail_b;
    if gt != 0 {
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), tv);
        while gt != 0 {
            let l = gt.trailing_zeros() as usize;
            gt &= gt - 1;
            if tmp[l] > *best_val {
                *best_val = tmp[l];
                *best_idx = b_off + l;
            }
        }
        *vb = _mm256_set1_ps(*best_val);
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn price_scan_buf_avx2(
    buf_ptr: *const f32,
    n_blk: usize,
    avail_real: u64,
    best_idx: &mut usize,
    best_val: &mut f32,
) {
    let mut v_best = _mm256_set1_ps(*best_val);
    for blk in 0..n_blk {
        let ac = ((avail_real >> (blk * 8)) as u32) & 0xff;
        if ac != 0 {
            price_scan_block_avx2(
                _mm256_loadu_ps(buf_ptr.add(blk * 8)),
                blk * 8,
                ac,
                &mut v_best,
                best_idx,
                best_val,
            );
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn price_real_skipped_avx2(
    at_ptr: *const f32,
    b_ptr: *const f32,
    x_ptr: *const f32,
    vr: __m256,
    p: usize,
    n_blk: usize,
    avail_real: u64,
    best_idx: &mut usize,
    best_val: &mut f32,
) {
    let mut v_best = _mm256_set1_ps(*best_val);
    for b in 0..n_blk {
        let avail_b = ((avail_real >> (b * 8)) as u32) & 0xff;
        if avail_b == 0 {
            continue;
        }
        let base0 = b * 8;
        let mut t0 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(base0)));
        for j in 0..p {
            t0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(at_ptr.add(j * FAST_LD + base0)),
                _mm256_broadcast_ss(&*x_ptr.add(j)),
                t0,
            );
        }
        price_scan_block_avx2(t0, base0, avail_b, &mut v_best, best_idx, best_val);
    }
}

macro_rules! fma_blocks {
    ($at:expr, $xp:expr, $p:expr, $off:expr, $($t:ident => $delta:expr),+ $(,)?) => {{
        for j in 0..$p {
            let xj = _mm256_broadcast_ss(&*$xp.add(j));
            let c = $at.add(j * FAST_LD + $off);
            $(
                $t = _mm256_fmadd_ps(_mm256_loadu_ps(c.add($delta)), xj, $t);
            )+
        }
    }};
}

macro_rules! finish_reg64 {
    (
        $max_v:expr, $buf_len:expr, $n_blk:expr, $avail:expr, $best_idx:expr, $best_val:expr,
        always: [$($ta:ident @ $ba:expr),+ $(,)?],
        opt: [$($to:ident @ $bo:expr),* $(,)?]
    ) => {{
        let bv = hmax_ps($max_v);
        if bv <= *$best_val {
            return;
        }
        if bv.is_finite() {
            let bvv = _mm256_set1_ps(bv);
            $(
                let ac = (($avail >> ($ba * 8)) as u32) & 0xff;
                let mc = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>($ta, bvv)) as u32) & ac;
                if mc != 0 {
                    *$best_val = bv;
                    *$best_idx = $ba * 8 + mc.trailing_zeros() as usize;
                    return;
                }
            )+
            $(
                if $n_blk > $bo {
                    let ac = (($avail >> ($bo * 8)) as u32) & 0xff;
                    let mc = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>($to, bvv)) as u32) & ac;
                    if mc != 0 {
                        *$best_val = bv;
                        *$best_idx = $bo * 8 + mc.trailing_zeros() as usize;
                        return;
                    }
                }
            )*
        }
        let mut buf = core::mem::MaybeUninit::<[f32; $buf_len]>::uninit();
        let bp = buf.as_mut_ptr() as *mut f32;
        $(
            _mm256_storeu_ps(bp.add($ba * 8), $ta);
        )+
        $(
            if $n_blk > $bo {
                _mm256_storeu_ps(bp.add($bo * 8), $to);
            }
        )*
        price_scan_buf_avx2(bp, $n_blk, $avail, $best_idx, $best_val);
        return;
    }};
}

/// Const-`P` register-resident pricing across `n_blk <= 8` (`n_kept <= 64`).
/// `TWO_HALF = false` runs a single column pass across all active blocks (`P = 7, 8`);
/// `TWO_HALF = true` splits into two 4-block halves (`2 <= P <= 6`) for lean `.text`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn price_real_reg64_p<const P: usize, const TWO_HALF: bool>(
    at_ptr: *const f32,
    b_ptr: *const f32,
    x_ptr: *const f32,
    vr: __m256,
    n_blk: usize,
    avail_real: u64,
    best_idx: &mut usize,
    best_val: &mut f32,
) {
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut t0 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr));
    let mut t1 = if n_blk > 1 {
        _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(8)))
    } else {
        ninf
    };
    let mut t2 = if n_blk > 2 {
        _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(16)))
    } else {
        ninf
    };
    let mut t3 = if n_blk > 3 {
        _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(24)))
    } else {
        ninf
    };

    if TWO_HALF || n_blk <= 4 {
        match if TWO_HALF { n_blk.min(4) } else { n_blk } {
            4 => fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8, t2 => 16, t3 => 24),
            3 => fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8, t2 => 16),
            2 => fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8),
            _ => fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0),
        }
        if n_blk <= 4 {
            let m03 = _mm256_max_ps(_mm256_max_ps(t0, t1), _mm256_max_ps(t2, t3));
            finish_reg64!(
                m03, 32, n_blk, avail_real, best_idx, best_val,
                always: [t0 @ 0],
                opt: [t1 @ 1, t2 @ 2, t3 @ 3]
            );
        }
    }

    let mut t4 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(32)));
    let mut t5 = if n_blk > 5 {
        _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(40)))
    } else {
        ninf
    };
    let mut t6 = if n_blk > 6 {
        _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(48)))
    } else {
        ninf
    };
    let mut t7 = if n_blk > 7 {
        _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(56)))
    } else {
        ninf
    };

    if TWO_HALF {
        match n_blk - 4 {
            4 => fma_blocks!(at_ptr, x_ptr, P, 32, t4 => 0, t5 => 8, t6 => 16, t7 => 24),
            3 => fma_blocks!(at_ptr, x_ptr, P, 32, t4 => 0, t5 => 8, t6 => 16),
            2 => fma_blocks!(at_ptr, x_ptr, P, 32, t4 => 0, t5 => 8),
            _ => fma_blocks!(at_ptr, x_ptr, P, 32, t4 => 0),
        }
    } else {
        match n_blk {
            5 => fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8, t2 => 16, t3 => 24, t4 => 32),
            6 => {
                fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8, t2 => 16, t3 => 24, t4 => 32, t5 => 40)
            }
            7 => {
                fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8, t2 => 16, t3 => 24, t4 => 32, t5 => 40, t6 => 48)
            }
            _ => {
                fma_blocks!(at_ptr, x_ptr, P, 0, t0 => 0, t1 => 8, t2 => 16, t3 => 24, t4 => 32, t5 => 40, t6 => 48, t7 => 56)
            }
        }
    }

    let m03 = _mm256_max_ps(_mm256_max_ps(t0, t1), _mm256_max_ps(t2, t3));
    let m47 = _mm256_max_ps(_mm256_max_ps(t4, t5), _mm256_max_ps(t6, t7));
    finish_reg64!(
        _mm256_max_ps(m03, m47), 64, n_blk, avail_real, best_idx, best_val,
        always: [t0 @ 0, t1 @ 1, t2 @ 2, t3 @ 3, t4 @ 4],
        opt: [t5 @ 5, t6 @ 6, t7 @ 7]
    );
}

/// 6-instruction SIMD implicit unit-box face pricing for `p <= 8`.
#[inline(always)]
unsafe fn price_box_faces_le8_avx2(
    x_ptr: *const f32,
    p: usize,
    n_kept: usize,
    avail_box: u64,
    best_idx: &mut usize,
    best_val: &mut f32,
) {
    let r_m1 = *x_ptr.add(p) - 1.0;
    let vx = _mm256_loadu_ps(x_ptr);
    let v_rm1 = _mm256_set1_ps(r_m1);
    let v_best = _mm256_set1_ps(*best_val);
    let p_mask = (1u32 << p) - 1;
    let mut pos_gt = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
        _mm256_add_ps(v_rm1, vx),
        v_best,
    )) as u32)
        & p_mask;
    let mut neg_gt = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
        _mm256_sub_ps(v_rm1, vx),
        v_best,
    )) as u32)
        & p_mask;
    if (pos_gt | neg_gt) != 0 {
        while pos_gt != 0 {
            let j = pos_gt.trailing_zeros() as usize;
            pos_gt &= pos_gt - 1;
            let b_off = 2 * j;
            if (avail_box & (1u64 << b_off)) != 0 {
                let v = *x_ptr.add(j) + r_m1;
                if v > *best_val {
                    *best_val = v;
                    *best_idx = n_kept + b_off;
                }
            }
        }
        while neg_gt != 0 {
            let j = neg_gt.trailing_zeros() as usize;
            neg_gt &= neg_gt - 1;
            let b_off = 2 * j + 1;
            if (avail_box & (1u64 << b_off)) != 0 {
                let v = r_m1 - *x_ptr.add(j);
                if v > *best_val {
                    *best_val = v;
                    *best_idx = n_kept + b_off;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn price_box_reg64_avx2<const FIXED_P: usize>(
    at_ptr: *const f32,
    b_ptr: *const f32,
    p_arg: usize,
    n_kept: usize,
    n_blk: usize,
    avail_real: u64,
    skipped_real: u64,
    avail_box: u64,
    x_ptr: *const f32,
    tol_rc: f32,
) -> Option<(usize, f32)> {
    let p = if FIXED_P != 0 { FIXED_P } else { p_arg };
    let (mut best_idx, mut best_val) = (usize::MAX, tol_rc);
    if avail_real != 0 && n_blk > 0 {
        let vr = _mm256_set1_ps(*x_ptr.add(p));
        if skipped_real == 0 {
            if FIXED_P != 0 {
                price_real_reg64_p::<FIXED_P, false>(
                    at_ptr,
                    b_ptr,
                    x_ptr,
                    vr,
                    n_blk,
                    avail_real,
                    &mut best_idx,
                    &mut best_val,
                );
            } else {
                macro_rules! call_2half {
                    ($k:expr) => {
                        price_real_reg64_p::<$k, true>(
                            at_ptr,
                            b_ptr,
                            x_ptr,
                            vr,
                            n_blk,
                            avail_real,
                            &mut best_idx,
                            &mut best_val,
                        )
                    };
                }
                match p {
                    6 => call_2half!(6),
                    5 => call_2half!(5),
                    4 => call_2half!(4),
                    3 => call_2half!(3),
                    _ => call_2half!(2),
                }
            }
        } else {
            price_real_skipped_avx2(
                at_ptr,
                b_ptr,
                x_ptr,
                vr,
                p,
                n_blk,
                avail_real,
                &mut best_idx,
                &mut best_val,
            );
        }
    }
    if avail_box != 0 {
        price_box_faces_le8_avx2(x_ptr, p, n_kept, avail_box, &mut best_idx, &mut best_val);
    }
    (best_idx != usize::MAX).then_some((best_idx, best_val))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn price_box_large_p_avx2(
    at_ptr: *const f32,
    b_ptr: *const f32,
    p: usize,
    n_kept: usize,
    n_blk: usize,
    avail_real: u64,
    skipped_real: u64,
    avail_box: u64,
    x_ptr: *const f32,
    tol_rc: f32,
) -> Option<(usize, f32)> {
    let (mut best_idx, mut best_val) = (usize::MAX, tol_rc);
    if avail_box != 0 {
        let (r_m1, mut mb) = (*x_ptr.add(p) - 1.0, avail_box);
        while mb != 0 {
            let b_off = mb.trailing_zeros() as usize;
            mb &= mb - 1;
            let xj = *x_ptr.add(b_off >> 1);
            let v = if (b_off & 1) == 0 {
                xj + r_m1
            } else {
                -xj + r_m1
            };
            if v > best_val {
                best_val = v;
                best_idx = n_kept + b_off;
            }
        }
    }
    if avail_real == 0 || n_blk == 0 {
        return (best_idx != usize::MAX).then_some((best_idx, best_val));
    }
    let vr = _mm256_set1_ps(*x_ptr.add(p));
    if skipped_real != 0 {
        price_real_skipped_avx2(
            at_ptr,
            b_ptr,
            x_ptr,
            vr,
            p,
            n_blk,
            avail_real,
            &mut best_idx,
            &mut best_val,
        );
        return (best_idx != usize::MAX).then_some((best_idx, best_val));
    }
    let mut blk = 0usize;
    while blk + 4 <= n_blk {
        let b0 = blk * 8;
        let mut t0 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(b0)));
        let mut t1 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(b0 + 8)));
        let mut t2 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(b0 + 16)));
        let mut t3 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(b0 + 24)));
        fma_blocks!(at_ptr, x_ptr, p, b0, t0 => 0, t1 => 8, t2 => 16, t3 => 24);
        let bv = hmax_ps(_mm256_max_ps(_mm256_max_ps(t0, t1), _mm256_max_ps(t2, t3)));
        if !(bv <= best_val) {
            let ac0 = ((avail_real >> (blk * 8)) as u32) & 0xff;
            let ac1 = ((avail_real >> ((blk + 1) * 8)) as u32) & 0xff;
            let ac2 = ((avail_real >> ((blk + 2) * 8)) as u32) & 0xff;
            let ac3 = ((avail_real >> ((blk + 3) * 8)) as u32) & 0xff;
            let mut hit = false;
            if bv.is_finite() {
                let bvv = _mm256_set1_ps(bv);
                macro_rules! chk_large {
                    ($tv:expr, $ac:expr, $off:expr) => {
                        if !hit {
                            let m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>($tv, bvv))
                                as u32)
                                & $ac;
                            if m != 0 {
                                best_val = bv;
                                best_idx = b0 + $off + m.trailing_zeros() as usize;
                                hit = true;
                            }
                        }
                    };
                }
                chk_large!(t0, ac0, 0);
                chk_large!(t1, ac1, 8);
                chk_large!(t2, ac2, 16);
                chk_large!(t3, ac3, 24);
            }
            if !hit {
                let mut v_best = _mm256_set1_ps(best_val);
                price_scan_block_avx2(t0, b0, ac0, &mut v_best, &mut best_idx, &mut best_val);
                price_scan_block_avx2(t1, b0 + 8, ac1, &mut v_best, &mut best_idx, &mut best_val);
                price_scan_block_avx2(t2, b0 + 16, ac2, &mut v_best, &mut best_idx, &mut best_val);
                price_scan_block_avx2(t3, b0 + 24, ac3, &mut v_best, &mut best_idx, &mut best_val);
            }
        }
        blk += 4;
    }
    if blk < n_blk {
        let mut v_best = _mm256_set1_ps(best_val);
        while blk < n_blk {
            let b0 = blk * 8;
            let ac = ((avail_real >> (blk * 8)) as u32) & 0xff;
            if ac != 0 {
                let mut t0 = _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(b0)));
                for j in 0..p {
                    t0 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(at_ptr.add(j * FAST_LD + b0)),
                        _mm256_broadcast_ss(&*x_ptr.add(j)),
                        t0,
                    );
                }
                price_scan_block_avx2(t0, b0, ac, &mut v_best, &mut best_idx, &mut best_val);
            }
            blk += 1;
        }
    }
    (best_idx != usize::MAX).then_some((best_idx, best_val))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn price_box_cold_check_avx2(
    at_ptr: *const f32,
    b_ptr: *const f32,
    p: usize,
    n_kept: usize,
    n_blk: usize,
    avail_real: u64,
    avail_box: u64,
    x_ptr: *const f32,
    tol_rc: f32,
) -> bool {
    price_box_large_p_avx2(
        at_ptr, b_ptr, p, n_kept, n_blk, avail_real, 0, avail_box, x_ptr, tol_rc,
    )
    .is_some()
}

#[inline(always)]
unsafe fn price_soa_avx2(
    soa: &HalfspaceSoA<f32>,
    x_ptr: *const f32,
    p: usize,
    tol_rc: f32,
) -> Option<(usize, f32)> {
    let (q, q_pad) = (soa.q, soa.q_pad);
    let (a_ptr, b_ptr, m_ptr) = (
        soa.a_cols.as_ptr(),
        soa.b.as_ptr(),
        soa.active_mask.as_ptr(),
    );
    let (mut best_idx, mut best_val) = (usize::MAX, tol_rc);
    let (vr, mut v_best, mut tmp, mut base) = (
        _mm256_set1_ps(*x_ptr.add(p)),
        _mm256_set1_ps(tol_rc),
        [0.0f32; 8],
        0usize,
    );
    while base < q {
        if (m_ptr.add(base) as *const u64).read_unaligned() != 0 {
            let (mut s0, mut s1, mut j) = (
                _mm256_sub_ps(vr, _mm256_loadu_ps(b_ptr.add(base))),
                _mm256_setzero_ps(),
                0usize,
            );
            while j + 2 <= p {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(j * q_pad + base)),
                    _mm256_broadcast_ss(&*x_ptr.add(j)),
                    s0,
                );
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add((j + 1) * q_pad + base)),
                    _mm256_broadcast_ss(&*x_ptr.add(j + 1)),
                    s1,
                );
                j += 2;
            }
            if j < p {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(j * q_pad + base)),
                    _mm256_broadcast_ss(&*x_ptr.add(j)),
                    s0,
                );
            }
            let v = _mm256_add_ps(s0, s1);
            let mut gt = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, v_best)) as u32;
            if gt != 0 {
                _mm256_storeu_ps(tmp.as_mut_ptr(), v);
                while gt != 0 {
                    let l = gt.trailing_zeros() as usize;
                    gt &= gt - 1;
                    let idx = base + l;
                    if idx < q && *m_ptr.add(idx) != 0 && tmp[l] > best_val {
                        best_val = tmp[l];
                        best_idx = idx;
                    }
                }
                v_best = _mm256_set1_ps(best_val);
            }
        }
        base += 8;
    }
    (best_idx != usize::MAX).then_some((best_idx, best_val))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn price_bland_box_avx2(
    at_ptr: *const f32,
    b_ptr: *const f32,
    x_ptr: *const f32,
    p: usize,
    n_kept: usize,
    mut avail_real: u64,
    mut avail_box: u64,
    tol_rc: f32,
) -> Option<(usize, f32)> {
    while avail_real != 0 {
        let i = avail_real.trailing_zeros() as usize;
        avail_real &= avail_real - 1;
        let mut dot = *x_ptr.add(p);
        for j in 0..p {
            dot = hw_fma_f32(*at_ptr.add(j * FAST_LD + i), *x_ptr.add(j), dot);
        }
        let viol = dot - *b_ptr.add(i);
        if viol > tol_rc {
            return Some((i, viol));
        }
    }
    let r_m1 = *x_ptr.add(p) - 1.0;
    while avail_box != 0 {
        let b_off = avail_box.trailing_zeros() as usize;
        avail_box &= avail_box - 1;
        let xj = *x_ptr.add(b_off >> 1);
        let v = if (b_off & 1) == 0 {
            xj + r_m1
        } else {
            -xj + r_m1
        };
        if v > tol_rc {
            return Some((n_kept + b_off, v));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Unified Variable-Major Tile-of-8 AVX2 Dual Simplex (`T = 1, 2, 3, 0`)
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn harris_pass1_tile(
    uv: __m256,
    yv: __m256,
    zero: __m256,
    inf: __m256,
    tpv: __m256,
    eps: __m256,
) -> (__m256, __m256, __m256) {
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(uv, tpv);
    let yk = _mm256_max_ps(yv, zero);
    (
        gt,
        yk,
        _mm256_blendv_ps(inf, _mm256_div_ps(_mm256_add_ps(yk, eps), uv), gt),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn harris_pass2_scan_tile(
    uv: __m256,
    yk: __m256,
    gt: __m256,
    v_alpha: __m256,
    tile_mask: u32,
    tile_base: usize,
    u_ptr: *const f32,
    best_k: &mut Option<usize>,
    best_u: &mut f32,
) {
    let pass2 = _mm256_and_ps(
        gt,
        _mm256_cmp_ps::<_CMP_LE_OQ>(yk, _mm256_mul_ps(v_alpha, uv)),
    );
    let mut cand_m = (_mm256_movemask_ps(pass2) as u32) & tile_mask;
    while cand_m != 0 {
        let l = cand_m.trailing_zeros() as usize;
        cand_m &= cand_m - 1;
        let k = tile_base + l;
        let uk = *u_ptr.add(k);
        if uk > *best_u {
            *best_u = uk;
            *best_k = Some(k);
        }
    }
}

#[inline(always)]
unsafe fn pick_best_cand_u(mut cand_m: u32, u_ptr: *const f32) -> Option<usize> {
    if cand_m == 0 {
        return None;
    }
    if (cand_m & (cand_m - 1)) == 0 {
        return Some(cand_m.trailing_zeros() as usize);
    }
    let (mut best_k, mut best_u) = (None, 0.0f32);
    while cand_m != 0 {
        let k = cand_m.trailing_zeros() as usize;
        cand_m &= cand_m - 1;
        let uk = *u_ptr.add(k);
        if uk > best_u {
            best_u = uk;
            best_k = Some(k);
        }
    }
    best_k
}

#[inline(always)]
unsafe fn restore_soa_skipped(
    soa_opt: &mut Option<&mut HalfspaceSoA<f32>>,
    skipped_opt: &mut Option<&mut Vec<usize>>,
) {
    if let (Some(soa), Some(sk)) = (soa_opt.as_deref_mut(), skipped_opt.as_deref_mut()) {
        for &s in sk.iter() {
            soa.active_mask[s] = 1;
        }
        sk.clear();
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn refactorize_box_avx2(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    st: &mut ChebDualSimplexState,
) -> bool {
    refactorize_box_f32::<Avx2CertOps>(at32, b32, n_kept, st)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn refactorize_soa_avx2(soa: &HalfspaceSoA<f32>, st: &mut ChebDualSimplexState) -> bool {
    refactorize_soa_f32::<Avx2CertOps>(soa, st)
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn factor_and_invert_bt_var_raw_avx2(st: &mut ChebDualSimplexState) -> bool {
    let (d, stride) = (st.d, st.stride);
    if d > 9 || (d <= 8 && stride != 8) || (d == 9 && stride != 16) {
        return factor_and_invert_bt_var_raw_inner_f32::<Avx2CertOps>(st);
    }
    let mut lu = [[0.0f32; 8]; 9];
    let mut lu_c8 = [0.0f32; 9];
    let mut b_vec = [0.0f32; 9];
    if d == 9 {
        for i in 0..9 {
            lu[i].copy_from_slice(&st.lu_f32[i * 9..i * 9 + 8]);
            lu_c8[i] = st.lu_f32[i * 9 + 8];
        }
        b_vec.copy_from_slice(&st.b_vec_f32[..9]);
        factor_and_invert_stack_d9_avx2::<true>(&mut lu, &mut lu_c8, &b_vec, st)
    } else {
        for i in 0..d {
            lu[i][..d].copy_from_slice(&st.lu_f32[i * d..i * d + d]);
        }
        b_vec[..d].copy_from_slice(&st.b_vec_f32[..d]);
        factor_and_invert_stack_d9_avx2::<false>(&mut lu, &mut lu_c8, &b_vec, st)
    }
}

#[inline(always)]
unsafe fn factor_and_invert_stack_d9_avx2<const IS_D9: bool>(
    lu: &mut [[f32; 8]; 9],
    lu_c8: &mut [f32; 9],
    b_vec: &[f32; 9],
    st: &mut ChebDualSimplexState,
) -> bool {
    let d = if IS_D9 { 9 } else { st.d };
    let stride = if IS_D9 { 16 } else { 8 };
    let mut perm = [0usize, 1, 2, 3, 4, 5, 6, 7, 8];
    for k in 0..d {
        let (mut pr, mut mv) = (k, (if IS_D9 && k == 8 { lu_c8[k] } else { lu[k][k] }).abs());
        for i in (k + 1)..d {
            let v = (if IS_D9 && k == 8 { lu_c8[i] } else { lu[i][k] }).abs();
            if v > mv {
                mv = v;
                pr = i;
            }
        }
        if !mv.is_finite() || mv < 1e-5_f32 {
            return false;
        }
        if pr != k {
            perm.swap(k, pr);
            let vk = _mm256_loadu_ps(lu[k].as_ptr());
            let vp = _mm256_loadu_ps(lu[pr].as_ptr());
            _mm256_storeu_ps(lu[k].as_mut_ptr(), vp);
            _mm256_storeu_ps(lu[pr].as_mut_ptr(), vk);
            if IS_D9 {
                lu_c8.swap(k, pr);
            }
        }
        if k < 7 {
            let inv_d = 1.0f32 / lu[k][k];
            let sm = _mm256_castsi256_ps(_mm256_load_si256(
                SUFFIX_MASK.0[k + 1].as_ptr() as *const __m256i
            ));
            let pv = _mm256_and_ps(_mm256_loadu_ps(lu[k].as_ptr()), sm);
            let pk8 = if IS_D9 { lu_c8[k] } else { 0.0 };
            for i in (k + 1)..d {
                let mult = lu[i][k] * inv_d;
                let cur = _mm256_loadu_ps(lu[i].as_ptr());
                _mm256_storeu_ps(
                    lu[i].as_mut_ptr(),
                    _mm256_fmadd_ps(_mm256_set1_ps(-mult), pv, cur),
                );
                if IS_D9 {
                    lu_c8[i] = hw_fma_f32(-mult, pk8, lu_c8[i]);
                }
                lu[i][k] = mult;
            }
        } else if IS_D9 && k == 7 {
            let mult = lu[8][7] / lu[7][7];
            lu[8][7] = mult;
            lu_c8[8] = hw_fma_f32(-mult, lu_c8[7], lu_c8[8]);
        }
    }

    let zero = _mm256_setzero_ps();
    let mut x0 = [zero; 9];
    let mut x8 = [0.0f32; 9];
    let d_lo = if IS_D9 { 8 } else { d };
    for i in 0..d_lo {
        x0[i] = _mm256_load_ps(EYE8.0[i].as_ptr());
    }
    if IS_D9 {
        x8[8] = 1.0;
    }
    for i in 1..d {
        let mut acc = x0[i];
        for c in 0..i {
            acc = _mm256_fmadd_ps(_mm256_set1_ps(-lu[i][c]), x0[c], acc);
        }
        x0[i] = acc;
    }
    for i in (0..d).rev() {
        let mut acc0 = x0[i];
        let mut acc8 = if IS_D9 { x8[i] } else { 0.0 };
        for c in (i + 1)..d {
            let u_ic = if IS_D9 && c == 8 { lu_c8[i] } else { lu[i][c] };
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(-u_ic), x0[c], acc0);
            if IS_D9 {
                acc8 = hw_fma_f32(-u_ic, x8[c], acc8);
            }
        }
        let inv_diag = 1.0f32 / (if IS_D9 && i == 8 { lu_c8[8] } else { lu[i][i] });
        let res0 = _mm256_mul_ps(acc0, _mm256_set1_ps(inv_diag));
        if nonfinite_mask_ps(res0, zero) != 0 {
            return false;
        }
        x0[i] = res0;
        if IS_D9 {
            let res8 = acc8 * inv_diag;
            if !res8.is_finite() {
                return false;
            }
            x8[i] = res8;
        }
    }

    let cols = transpose8_ps(x0[0], x0[1], x0[2], x0[3], x0[4], x0[5], x0[6], x0[7]);
    let bt_ptr = st.bt_var.as_mut_ptr();
    if !IS_D9 {
        for k0 in 0..d {
            _mm256_storeu_ps(bt_ptr.add(perm[k0] * 8), cols[k0]);
        }
    } else {
        let mut row8_lo = [0.0f32; 8];
        _mm256_storeu_ps(row8_lo.as_mut_ptr(), x0[8]);
        for k0 in 0..8 {
            let dst = bt_ptr.add(perm[k0] * 16);
            _mm256_storeu_ps(dst, cols[k0]);
            _mm256_storeu_ps(dst.add(8), zero);
            *dst.add(8) = row8_lo[k0];
        }
        let dst8 = bt_ptr.add(perm[8] * 16);
        _mm256_storeu_ps(dst8, _mm256_loadu_ps(x8.as_ptr()));
        _mm256_storeu_ps(dst8.add(8), zero);
        *dst8.add(8) = x8[8];
    }

    let bv0 = _mm256_loadu_ps(b_vec.as_ptr());
    let bv8 = if IS_D9 { b_vec[8] } else { 0.0 };
    let x_ptr = st.x.as_mut_ptr();
    _mm256_storeu_ps(x_ptr, zero);
    if IS_D9 {
        _mm256_storeu_ps(x_ptr.add(8), zero);
    }
    for j in 0..d {
        let rp = bt_ptr.add(j * stride);
        let mut s = hsum_ps(_mm256_mul_ps(_mm256_loadu_ps(rp), bv0));
        if IS_D9 {
            s = hw_fma_f32(*rp.add(8), bv8, s);
        }
        if !s.is_finite() {
            return false;
        }
        *x_ptr.add(j) = s;
    }
    true
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn try_repair_1step_box_avx2(
    st: &mut ChebDualSimplexState,
    slot: usize,
    n_kept_implicit: usize,
    pos_box: &[usize],
    neg_box: &[usize],
    soa_b: Option<&[f32]>,
) -> bool {
    try_repair_1step_box_inner_f32::<Avx2CertOps>(
        st,
        slot,
        n_kept_implicit,
        pos_box,
        neg_box,
        soa_b,
    )
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn try_init_warm_basis_box_avx2(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    p: usize,
    warm_internal: &[usize],
    st: &mut ChebDualSimplexState,
) -> bool {
    try_init_warm_basis_box_inner_f32::<Avx2CertOps>(at32, b32, n_kept, p, warm_internal, st)
}

#[inline(always)]
unsafe fn refactorize_tile<const IMPLICIT_BOX: bool>(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    soa_opt: &Option<&mut HalfspaceSoA<f32>>,
    st: &mut ChebDualSimplexState,
) -> bool {
    if IMPLICIT_BOX {
        refactorize_box_avx2(at32, b32, n_kept, st)
    } else {
        refactorize_soa_avx2(soa_opt.as_deref().unwrap(), st)
    }
}

#[inline(always)]
unsafe fn check_dual_ok_mode<const MODE: usize>(
    yp_ptr: *const f32,
    d: usize,
    tail_mask: u32,
    zero: __m256,
) -> bool {
    if MODE == MODE_D8 {
        let yp = _mm256_loadu_ps(yp_ptr);
        return ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yp, _mm256_set1_ps(-1e-5_f32)))
            as u32)
            | nonfinite_mask_ps(yp, zero))
            == 0;
    }
    if MODE == MODE_T1 {
        let yp = _mm256_loadu_ps(yp_ptr);
        return (((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yp, _mm256_set1_ps(-1e-5_f32)))
            as u32)
            | nonfinite_mask_ps(yp, zero))
            & tail_mask)
            == 0;
    }
    if MODE == MODE_D9 {
        let yp0 = _mm256_loadu_ps(yp_ptr);
        let y8 = *yp_ptr.add(8);
        return ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yp0, _mm256_set1_ps(-1e-5_f32)))
            as u32)
            | nonfinite_mask_ps(yp0, zero))
            == 0
            && y8.is_finite()
            && y8 >= -1e-5_f32;
    }
    for k in 0..d {
        let yk = *yp_ptr.add(k);
        if !yk.is_finite() || yk < -1e-5_f32 {
            return false;
        }
    }
    true
}

#[inline(always)]
unsafe fn check_and_clamp_row_mode<const MODE: usize>(
    yp_ptr: *mut f32,
    x_ptr: *const f32,
    n_tiles: usize,
    tail_mask: u32,
) -> bool {
    let (zero, neg_1e4, neg_1e5) = (
        _mm256_setzero_ps(),
        _mm256_set1_ps(-1e-4_f32),
        _mm256_set1_ps(-1e-5_f32),
    );
    if MODE == MODE_D8 || MODE == MODE_T1 {
        let (yv, vx) = (_mm256_loadu_ps(yp_ptr), _mm256_loadu_ps(x_ptr));
        let bad_raw = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yv, neg_1e4)) as u32)
            | nonfinite_mask_ps(yv, zero)
            | nonfinite_mask_ps(vx, zero);
        let bad = if MODE == MODE_D8 {
            bad_raw
        } else {
            bad_raw & tail_mask
        };
        if bad != 0 {
            return true;
        }
        let tn = _mm256_cmp_ps::<_CMP_GT_OQ>(yv, neg_1e5);
        _mm256_storeu_ps(yp_ptr, _mm256_blendv_ps(yv, _mm256_max_ps(yv, zero), tn));
        return false;
    }
    if MODE == MODE_D9 {
        let (yv0, vx0) = (_mm256_loadu_ps(yp_ptr), _mm256_loadu_ps(x_ptr));
        let (y8, x8) = (*yp_ptr.add(8), *x_ptr.add(8));
        let bad0 = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yv0, neg_1e4)) as u32)
            | nonfinite_mask_ps(yv0, zero)
            | nonfinite_mask_ps(vx0, zero);
        if bad0 != 0 || !y8.is_finite() || y8 < -1e-4_f32 || !x8.is_finite() {
            return true;
        }
        let tn = _mm256_cmp_ps::<_CMP_GT_OQ>(yv0, neg_1e5);
        _mm256_storeu_ps(yp_ptr, _mm256_blendv_ps(yv0, _mm256_max_ps(yv0, zero), tn));
        if y8 < 0.0 && y8 > -1e-5_f32 {
            *yp_ptr.add(8) = 0.0;
        }
        return false;
    }
    if MODE == MODE_T2 || MODE == MODE_T3 {
        let t_cnt = MODE;
        let (mut yp, mut bad) = ([zero; 3], 0u32);
        for t in 0..t_cnt {
            let (off, tmask) = (t * 8, if t + 1 == t_cnt { tail_mask } else { 0xff });
            let (yv, vx) = (
                _mm256_loadu_ps(yp_ptr.add(off)),
                _mm256_loadu_ps(x_ptr.add(off)),
            );
            yp[t] = yv;
            bad |= ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yv, neg_1e4)) as u32)
                | nonfinite_mask_ps(yv, zero)
                | nonfinite_mask_ps(vx, zero))
                & tmask;
        }
        if bad != 0 {
            return true;
        }
        for t in 0..t_cnt {
            let tn = _mm256_cmp_ps::<_CMP_GT_OQ>(yp[t], neg_1e5);
            _mm256_storeu_ps(
                yp_ptr.add(t * 8),
                _mm256_blendv_ps(yp[t], _mm256_max_ps(yp[t], zero), tn),
            );
        }
        return false;
    }
    for t in 0..n_tiles {
        let (off, tmask) = (t * 8, if t + 1 == n_tiles { tail_mask } else { 0xff });
        let (yp, vx) = (
            _mm256_loadu_ps(yp_ptr.add(off)),
            _mm256_loadu_ps(x_ptr.add(off)),
        );
        let bad = ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(yp, neg_1e4)) as u32)
            | nonfinite_mask_ps(yp, zero)
            | nonfinite_mask_ps(vx, zero))
            & tmask;
        if bad != 0 {
            return true;
        }
    }
    for t in 0..n_tiles {
        let off = t * 8;
        let yp = _mm256_loadu_ps(yp_ptr.add(off));
        let tn = _mm256_cmp_ps::<_CMP_GT_OQ>(yp, neg_1e5);
        _mm256_storeu_ps(
            yp_ptr.add(off),
            _mm256_blendv_ps(yp, _mm256_max_ps(yp, zero), tn),
        );
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn run_simplex_tile_avx2<const MODE: usize, const IMPLICIT_BOX: bool>(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    mut soa_opt: Option<&mut HalfspaceSoA<f32>>,
    mut skipped_opt: Option<&mut Vec<usize>>,
    early_stop_r: f32,
    feas_stop_r: f32,
    st: &mut ChebDualSimplexState,
) -> Option<SimplexStopReason> {
    if IMPLICIT_BOX && n_kept == 0 {
        return Some(SimplexStopReason::OptimalOrLimit);
    }
    let p = if MODE == MODE_D9 {
        8
    } else if MODE == MODE_D8 {
        7
    } else {
        st.p
    };
    let d = if MODE == MODE_D9 {
        9
    } else if MODE == MODE_D8 {
        8
    } else {
        st.d
    };
    let stride = if MODE == MODE_T1 || MODE == MODE_D8 {
        8
    } else if MODE == MODE_D9 || MODE == MODE_T2 {
        16
    } else if MODE == MODE_T3 {
        24
    } else {
        st.stride
    };
    let n_tiles = if MODE == MODE_T1 || MODE == MODE_D8 {
        1
    } else if MODE == MODE_D9 || MODE == MODE_T2 {
        2
    } else if MODE == MODE_T3 {
        3
    } else {
        stride >> 3
    };
    let last_lanes = if MODE == MODE_D9 {
        1
    } else if MODE == MODE_D8 {
        8
    } else {
        d - 8 * (n_tiles - 1)
    };
    let tail_mask: u32 = if MODE == MODE_D9 {
        1
    } else if MODE == MODE_D8 || last_lanes == 8 {
        0xff
    } else {
        (1u32 << last_lanes) - 1
    };

    let n_blk = if IMPLICIT_BOX { (n_kept + 7) >> 3 } else { 0 };
    let valid_real: u64 = if IMPLICIT_BOX && n_kept > 0 {
        u64::MAX >> (64 - n_kept)
    } else {
        0
    };
    let valid_box: u64 = if IMPLICIT_BOX {
        u64::MAX >> (64 - 2 * p)
    } else {
        0
    };
    let (max_iters, refact_period) = ((24 * d).max(120), (3 * d).max(24));
    if !IMPLICIT_BOX {
        st.best_obj = st.x[p];
        st.stall_count = 0;
        st.refact_retried = false;
    }
    let mut step_iters = 0usize;

    let (zero, sign_ps, inf, eps_harris) = (
        _mm256_setzero_ps(),
        _mm256_set1_ps(-0.0),
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(1e-6_f32),
    );
    let mut u_loc = Aligned24([0.0f32; 24]);
    let mut x_loc = Aligned24([0.0f32; 24]);
    macro_rules! reload_x {
        () => {{
            if MODE == MODE_T1 || MODE == MODE_D8 {
                _mm256_store_ps(x_loc.0.as_mut_ptr(), _mm256_loadu_ps(st.x.as_ptr()));
            } else if MODE == MODE_D9 {
                _mm256_store_ps(x_loc.0.as_mut_ptr(), _mm256_loadu_ps(st.x.as_ptr()));
                x_loc.0[8] = *st.x.as_ptr().add(8);
            } else if MODE == MODE_T2 || MODE == MODE_T3 {
                for t in 0..MODE {
                    _mm256_store_ps(
                        x_loc.0.as_mut_ptr().add(t * 8),
                        _mm256_loadu_ps(st.x.as_ptr().add(t * 8)),
                    );
                }
            }
        }};
    }
    reload_x!();
    let (mut in_real, mut in_box, mut sk_real, mut sk_box) = (
        st.in_basis_real,
        st.in_basis_box,
        st.skipped_real,
        st.skipped_box,
    );
    let (mut best_obj, mut pivs_since, mut stall_cnt, mut box_iters) = (
        st.best_obj,
        st.pivots_since_refact,
        st.stall_count,
        st.iters,
    );
    let (mut refact_retried, mut first_origin) = (st.refact_retried, st.first_origin);

    macro_rules! flush_state {
        () => {{
            if MODE == MODE_T1 || MODE == MODE_D8 {
                _mm256_storeu_ps(st.x.as_mut_ptr(), _mm256_load_ps(x_loc.0.as_ptr()));
            } else if MODE == MODE_D9 {
                _mm256_storeu_ps(st.x.as_mut_ptr(), _mm256_load_ps(x_loc.0.as_ptr()));
                *st.x.as_mut_ptr().add(8) = x_loc.0[8];
            } else if MODE == MODE_T2 || MODE == MODE_T3 {
                for t in 0..MODE {
                    _mm256_storeu_ps(
                        st.x.as_mut_ptr().add(t * 8),
                        _mm256_load_ps(x_loc.0.as_ptr().add(t * 8)),
                    );
                }
            }
            st.in_basis_real = in_real;
            st.in_basis_box = in_box;
            st.skipped_real = sk_real;
            st.skipped_box = sk_box;
            st.best_obj = best_obj;
            st.pivots_since_refact = pivs_since;
            st.stall_count = stall_cnt;
            st.iters = if IMPLICIT_BOX {
                box_iters
            } else {
                st.iters + step_iters
            };
            st.refact_retried = refact_retried;
            st.first_origin = first_origin;
        }};
    }

    for _guard in 0..(max_iters * 2) {
        let x_ptr_r: *const f32 = if MODE != MODE_DYN {
            x_loc.0.as_ptr()
        } else {
            st.x.as_ptr()
        };
        let yp_ptr_r = st.bt_var.as_ptr().add(p * stride);
        let x_r_cur = *x_ptr_r.add(p);
        if x_r_cur < early_stop_r && check_dual_ok_mode::<MODE>(yp_ptr_r, d, tail_mask, zero) {
            if !IMPLICIT_BOX {
                restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
            }
            flush_state!();
            return Some(SimplexStopReason::EarlyNeg);
        }
        if (IMPLICIT_BOX && box_iters >= max_iters) || (!IMPLICIT_BOX && step_iters >= max_iters) {
            break;
        }

        let use_bland = stall_cnt >= 16;
        let x_inf = if MODE == MODE_T1 || MODE == MODE_D8 {
            hmax_ps(_mm256_andnot_ps(sign_ps, _mm256_load_ps(x_ptr_r))).max(1.0)
        } else if MODE == MODE_D9 {
            hmax_ps(_mm256_andnot_ps(sign_ps, _mm256_load_ps(x_ptr_r)))
                .max(x_r_cur.abs())
                .max(1.0)
        } else if MODE == MODE_T2 || MODE == MODE_T3 {
            let mut vmax = zero;
            for t in 0..MODE {
                vmax = _mm256_max_ps(
                    vmax,
                    _mm256_andnot_ps(sign_ps, _mm256_load_ps(x_ptr_r.add(t * 8))),
                );
            }
            hmax_ps(vmax).max(1.0)
        } else {
            let mut m = 1.0f32;
            for j in 0..d {
                m = m.max((*x_ptr_r.add(j)).abs());
            }
            m
        };
        let tol_rc = 5e-7_f32 * x_inf;

        // 1. Pricing
        let enter_opt: Option<(usize, f32)> = if IMPLICIT_BOX {
            let (at_ptr, b_ptr) = (at32.as_ptr(), b32.as_ptr());
            let (avail_real, avail_box) = (
                valid_real & !in_real & !sk_real,
                valid_box & !in_box & !sk_box,
            );
            if first_origin && sk_real == 0 {
                first_origin = false;
                price_first_iter_avx2(b_ptr, n_blk, tol_rc)
            } else if use_bland {
                first_origin = false;
                price_bland_box_avx2(
                    at_ptr, b_ptr, x_ptr_r, p, n_kept, avail_real, avail_box, tol_rc,
                )
            } else {
                first_origin = false;
                if MODE == MODE_D9 {
                    price_box_reg64_avx2::<8>(
                        at_ptr, b_ptr, 8, n_kept, n_blk, avail_real, sk_real, avail_box, x_ptr_r,
                        tol_rc,
                    )
                } else if MODE == MODE_D8 {
                    price_box_reg64_avx2::<7>(
                        at_ptr, b_ptr, 7, n_kept, n_blk, avail_real, sk_real, avail_box, x_ptr_r,
                        tol_rc,
                    )
                } else if MODE == MODE_T1 {
                    price_box_reg64_avx2::<0>(
                        at_ptr, b_ptr, p, n_kept, n_blk, avail_real, sk_real, avail_box, x_ptr_r,
                        tol_rc,
                    )
                } else {
                    price_box_large_p_avx2(
                        at_ptr, b_ptr, p, n_kept, n_blk, avail_real, sk_real, avail_box, x_ptr_r,
                        tol_rc,
                    )
                }
            }
        } else {
            let soa = soa_opt.as_deref().unwrap();
            if use_bland {
                let (q, q_pad, a_ptr, b_ptr, m_ptr) = (
                    soa.q,
                    soa.q_pad,
                    soa.a_cols.as_ptr(),
                    soa.b.as_ptr(),
                    soa.active_mask.as_ptr(),
                );
                let mut found = None;
                for i in 0..q {
                    if *m_ptr.add(i) == 0 {
                        continue;
                    }
                    let mut dot = *x_ptr_r.add(p);
                    for j in 0..p {
                        dot = hw_fma_f32(*a_ptr.add(j * q_pad + i), *x_ptr_r.add(j), dot);
                    }
                    let viol = dot - *b_ptr.add(i);
                    if viol > tol_rc {
                        found = Some((i, viol));
                        break;
                    }
                }
                found
            } else {
                price_soa_avx2(soa, x_ptr_r, p, tol_rc)
            }
        };

        let Some((enter, best_viol)) = enter_opt else {
            let had_skipped = if IMPLICIT_BOX {
                let hs = (sk_real | sk_box) != 0;
                (sk_real, sk_box) = (0, 0);
                hs
            } else {
                let hs = !skipped_opt.as_deref().unwrap().is_empty();
                restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
                hs
            };
            if pivs_since >= 16 || (pivs_since > 0 && had_skipped) {
                if !refactorize_tile::<IMPLICIT_BOX>(at32, b32, n_kept, &soa_opt, st) {
                    return None;
                }
                reload_x!();
                pivs_since = 0;
                if !had_skipped {
                    let xp: *const f32 = if MODE != MODE_DYN {
                        x_loc.0.as_ptr()
                    } else {
                        st.x.as_ptr()
                    };
                    let mut x_inf2 = 1.0f32;
                    for j in 0..d {
                        x_inf2 = x_inf2.max((*xp.add(j)).abs());
                    }
                    let has_v = if IMPLICIT_BOX {
                        price_box_cold_check_avx2(
                            at32.as_ptr(),
                            b32.as_ptr(),
                            p,
                            n_kept,
                            n_blk,
                            valid_real & !in_real,
                            valid_box & !in_box,
                            xp,
                            5e-7_f32 * x_inf2,
                        )
                    } else {
                        price_soa_avx2(soa_opt.as_deref().unwrap(), xp, p, 5e-7_f32 * x_inf2)
                            .is_some()
                    };
                    if has_v {
                        continue;
                    }
                }
            } else if !IMPLICIT_BOX && had_skipped {
                let xp: *const f32 = if MODE != MODE_DYN {
                    x_loc.0.as_ptr()
                } else {
                    st.x.as_ptr()
                };
                let mut x_inf2 = 1.0f32;
                for j in 0..d {
                    x_inf2 = x_inf2.max((*xp.add(j)).abs());
                }
                if price_soa_avx2(soa_opt.as_deref().unwrap(), xp, p, 5e-7_f32 * x_inf2).is_some() {
                    return None;
                }
            }
            flush_state!();
            return Some(SimplexStopReason::OptimalOrLimit);
        };

        let delta_b = -best_viol;
        let no_skipped = if IMPLICIT_BOX {
            (sk_real | sk_box) == 0
        } else {
            skipped_opt.as_deref().unwrap().is_empty()
        };
        if !use_bland
            && no_skipped
            && x_r_cur + delta_b > feas_stop_r + 5e-5_f32 * x_inf
            && check_dual_ok_mode::<MODE>(yp_ptr_r, d, tail_mask, zero)
        {
            flush_state!();
            return Some(SimplexStopReason::EarlyFeas);
        }

        // 2. Compute `u = B^{-1} a_enter` (`MODE_T1`: 1 YMM, `MODE_D9`: 1 YMM + 1 scalar, `MODE_T2/3`: 2/3 YMM, `MODE_DYN`: dynamic).
        let (a_col_ptr, a_col_ld) = if IMPLICIT_BOX {
            (at32.as_ptr(), FAST_LD)
        } else {
            let soa = soa_opt.as_deref().unwrap();
            (soa.a_cols.as_ptr(), soa.q_pad)
        };
        let is_imp_box_row = IMPLICIT_BOX && enter >= n_kept;
        let bt_ptr = st.bt_var.as_mut_ptr();
        let yp_ptr = bt_ptr.add(p * stride);
        let u_ptr: *mut f32 = if MODE != MODE_DYN {
            u_loc.0.as_mut_ptr()
        } else {
            st.u_buf.as_mut_ptr()
        };
        let mut wv = [zero; 3];
        let mut w8 = 0.0f32;

        let (u_max, u_bad) = if MODE == MODE_D8 || MODE == MODE_T1 {
            if is_imp_box_row {
                let box_off = enter - n_kept;
                let dp = bt_ptr.add((box_off >> 1) * 8);
                let (vp, vd) = (_mm256_loadu_ps(yp_ptr), _mm256_loadu_ps(dp));
                wv[0] = if (box_off & 1) == 0 {
                    _mm256_add_ps(vp, vd)
                } else {
                    _mm256_sub_ps(vp, vd)
                };
            } else if MODE == MODE_D8 {
                let (mut v0, mut v1) = (_mm256_loadu_ps(yp_ptr), zero);
                for pair in 0..3 {
                    let (j0, j1) = (pair * 2, pair * 2 + 1);
                    let (a0, a1) = (
                        *a_col_ptr.add(j0 * a_col_ld + enter),
                        *a_col_ptr.add(j1 * a_col_ld + enter),
                    );
                    v0 = _mm256_fmadd_ps(
                        _mm256_set1_ps(a0),
                        _mm256_loadu_ps(bt_ptr.add(j0 * 8)),
                        v0,
                    );
                    v1 = _mm256_fmadd_ps(
                        _mm256_set1_ps(a1),
                        _mm256_loadu_ps(bt_ptr.add(j1 * 8)),
                        v1,
                    );
                }
                let a6 = *a_col_ptr.add(6 * a_col_ld + enter);
                v0 = _mm256_fmadd_ps(_mm256_set1_ps(a6), _mm256_loadu_ps(bt_ptr.add(6 * 8)), v0);
                wv[0] = _mm256_add_ps(v0, v1);
            } else {
                let (mut v0, mut v1, mut j) = (_mm256_loadu_ps(yp_ptr), zero, 0usize);
                while j + 2 <= p {
                    let (a0, a1) = (
                        *a_col_ptr.add(j * a_col_ld + enter),
                        *a_col_ptr.add((j + 1) * a_col_ld + enter),
                    );
                    v0 =
                        _mm256_fmadd_ps(_mm256_set1_ps(a0), _mm256_loadu_ps(bt_ptr.add(j * 8)), v0);
                    v1 = _mm256_fmadd_ps(
                        _mm256_set1_ps(a1),
                        _mm256_loadu_ps(bt_ptr.add((j + 1) * 8)),
                        v1,
                    );
                    j += 2;
                }
                if j < p {
                    let a0 = *a_col_ptr.add(j * a_col_ld + enter);
                    v0 =
                        _mm256_fmadd_ps(_mm256_set1_ps(a0), _mm256_loadu_ps(bt_ptr.add(j * 8)), v0);
                }
                wv[0] = _mm256_add_ps(v0, v1);
            }
            _mm256_storeu_ps(u_ptr, wv[0]);
            let bad = if MODE == MODE_D8 {
                nonfinite_mask_ps(wv[0], zero)
            } else {
                nonfinite_mask_ps(wv[0], zero) & tail_mask
            };
            (hmax_ps(_mm256_andnot_ps(sign_ps, wv[0])), bad != 0)
        } else if MODE == MODE_D9 {
            if is_imp_box_row {
                let box_off = enter - n_kept;
                let dp = bt_ptr.add((box_off >> 1) * 16);
                let (vp, vd) = (_mm256_loadu_ps(yp_ptr), _mm256_loadu_ps(dp));
                let (yp8, dp8) = (*yp_ptr.add(8), *dp.add(8));
                if (box_off & 1) == 0 {
                    wv[0] = _mm256_add_ps(vp, vd);
                    w8 = yp8 + dp8;
                } else {
                    wv[0] = _mm256_sub_ps(vp, vd);
                    w8 = yp8 - dp8;
                }
            } else {
                let (mut v0, mut v1) = (_mm256_loadu_ps(yp_ptr), zero);
                let (mut s0, mut s1) = (*yp_ptr.add(8), 0.0f32);
                for pair in 0..4 {
                    let (j0, j1) = (pair * 2, pair * 2 + 1);
                    let (a0, a1) = (
                        *a_col_ptr.add(j0 * a_col_ld + enter),
                        *a_col_ptr.add(j1 * a_col_ld + enter),
                    );
                    let (r0, r1) = (bt_ptr.add(j0 * 16), bt_ptr.add(j1 * 16));
                    v0 = _mm256_fmadd_ps(_mm256_set1_ps(a0), _mm256_loadu_ps(r0), v0);
                    v1 = _mm256_fmadd_ps(_mm256_set1_ps(a1), _mm256_loadu_ps(r1), v1);
                    s0 = hw_fma_f32(a0, *r0.add(8), s0);
                    s1 = hw_fma_f32(a1, *r1.add(8), s1);
                }
                wv[0] = _mm256_add_ps(v0, v1);
                w8 = s0 + s1;
            }
            _mm256_storeu_ps(u_ptr, wv[0]);
            *u_ptr.add(8) = w8;
            let bad = nonfinite_mask_ps(wv[0], zero) != 0 || !w8.is_finite();
            (hmax_ps(_mm256_andnot_ps(sign_ps, wv[0])).max(w8.abs()), bad)
        } else if MODE == MODE_T2 || MODE == MODE_T3 {
            let t_cnt = MODE;
            if is_imp_box_row {
                let box_off = enter - n_kept;
                let dp = bt_ptr.add((box_off >> 1) * stride);
                for t in 0..t_cnt {
                    let (vp, vd) = (
                        _mm256_loadu_ps(yp_ptr.add(t * 8)),
                        _mm256_loadu_ps(dp.add(t * 8)),
                    );
                    wv[t] = if (box_off & 1) == 0 {
                        _mm256_add_ps(vp, vd)
                    } else {
                        _mm256_sub_ps(vp, vd)
                    };
                }
            } else {
                for t in 0..t_cnt {
                    wv[t] = _mm256_loadu_ps(yp_ptr.add(t * 8));
                }
                for j in 0..p {
                    let aj = *a_col_ptr.add(j * a_col_ld + enter);
                    if MODE == MODE_T2 || aj != 0.0 {
                        let (va, rp) = (_mm256_set1_ps(aj), bt_ptr.add(j * stride));
                        for t in 0..t_cnt {
                            wv[t] = _mm256_fmadd_ps(va, _mm256_loadu_ps(rp.add(t * 8)), wv[t]);
                        }
                    }
                }
            }
            let (mut vmax, mut bad) = (zero, 0u32);
            for t in 0..t_cnt {
                let tmask = if t + 1 == t_cnt { tail_mask } else { 0xff };
                _mm256_storeu_ps(u_ptr.add(t * 8), wv[t]);
                bad |= nonfinite_mask_ps(wv[t], zero) & tmask;
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_ps, wv[t]));
            }
            (hmax_ps(vmax), bad != 0)
        } else {
            for t in 0..n_tiles {
                _mm256_storeu_ps(u_ptr.add(t * 8), _mm256_loadu_ps(yp_ptr.add(t * 8)));
            }
            if is_imp_box_row {
                let box_off = enter - n_kept;
                let dp = bt_ptr.add((box_off >> 1) * stride);
                for t in 0..n_tiles {
                    let (off, cur, dv) = (
                        t * 8,
                        _mm256_loadu_ps(u_ptr.add(t * 8)),
                        _mm256_loadu_ps(dp.add(t * 8)),
                    );
                    _mm256_storeu_ps(
                        u_ptr.add(off),
                        if (box_off & 1) == 0 {
                            _mm256_add_ps(cur, dv)
                        } else {
                            _mm256_sub_ps(cur, dv)
                        },
                    );
                }
            } else {
                for j in 0..p {
                    let aj = *a_col_ptr.add(j * a_col_ld + enter);
                    if aj != 0.0 {
                        let (va, rp) = (_mm256_set1_ps(aj), bt_ptr.add(j * stride));
                        for t in 0..n_tiles {
                            let off = t * 8;
                            _mm256_storeu_ps(
                                u_ptr.add(off),
                                _mm256_fmadd_ps(
                                    va,
                                    _mm256_loadu_ps(rp.add(off)),
                                    _mm256_loadu_ps(u_ptr.add(off)),
                                ),
                            );
                        }
                    }
                }
            }
            let (mut vmax, mut bad) = (zero, 0u32);
            for t in 0..n_tiles {
                let (off, tmask) = (t * 8, if t + 1 == n_tiles { tail_mask } else { 0xff });
                let uv = _mm256_loadu_ps(u_ptr.add(off));
                bad |= nonfinite_mask_ps(uv, zero) & tmask;
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_ps, uv));
            }
            (hmax_ps(vmax), bad != 0)
        };

        if u_bad || !u_max.is_finite() {
            if !IMPLICIT_BOX {
                restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
            }
            return None;
        }

        // 3. Harris two-pass ratio test (zero second `vdivps`, single-bit fast path; Bland on stall).
        let piv_floor = (1e-5_f32 * u_max).max(1e-6_f32);
        let leave_opt = if use_bland {
            select_leaving_row_f32(
                core::slice::from_raw_parts(u_ptr, d),
                core::slice::from_raw_parts(yp_ptr, d),
                &st.basis[..d],
                piv_floor,
                true,
            )
        } else {
            let (tpv, mut best_k, mut best_u) = (_mm256_set1_ps(piv_floor), None, 0.0f32);
            if MODE == MODE_D8 || MODE == MODE_T1 {
                let (gt0, yk0, rh0) =
                    harris_pass1_tile(wv[0], _mm256_loadu_ps(yp_ptr), zero, inf, tpv, eps_harris);
                let alpha_max = hmin_ps(rh0);
                if alpha_max.is_finite() {
                    let va = _mm256_set1_ps(alpha_max);
                    let raw_m = _mm256_movemask_ps(_mm256_and_ps(
                        gt0,
                        _mm256_cmp_ps::<_CMP_LE_OQ>(yk0, _mm256_mul_ps(va, wv[0])),
                    )) as u32;
                    let cand_m = if MODE == MODE_D8 {
                        raw_m
                    } else {
                        raw_m & tail_mask
                    };
                    best_k = pick_best_cand_u(cand_m, u_ptr);
                }
            } else if MODE == MODE_D9 {
                let (gt0, yk0, rh0) =
                    harris_pass1_tile(wv[0], _mm256_loadu_ps(yp_ptr), zero, inf, tpv, eps_harris);
                let y8 = (*yp_ptr.add(8)).max(0.0);
                let gt8 = w8 > piv_floor;
                let r8 = if gt8 {
                    (y8 + 1e-6_f32) / w8
                } else {
                    f32::INFINITY
                };
                let alpha_max = hmin_ps(rh0).min(r8);
                if alpha_max.is_finite() {
                    let va = _mm256_set1_ps(alpha_max);
                    let mut cand_m = _mm256_movemask_ps(_mm256_and_ps(
                        gt0,
                        _mm256_cmp_ps::<_CMP_LE_OQ>(yk0, _mm256_mul_ps(va, wv[0])),
                    )) as u32;
                    if gt8 && y8 <= alpha_max * w8 {
                        cand_m |= 1u32 << 8;
                    }
                    best_k = pick_best_cand_u(cand_m, u_ptr);
                }
            } else if MODE == MODE_T2 || MODE == MODE_T3 {
                let t_cnt = MODE;
                let (mut gt, mut yk, mut vmin) = ([zero; 3], [zero; 3], inf);
                for t in 0..t_cnt {
                    let (g, y, rh) = harris_pass1_tile(
                        wv[t],
                        _mm256_loadu_ps(yp_ptr.add(t * 8)),
                        zero,
                        inf,
                        tpv,
                        eps_harris,
                    );
                    (gt[t], yk[t]) = (g, y);
                    vmin = _mm256_min_ps(vmin, rh);
                }
                let alpha_max = hmin_ps(vmin);
                if alpha_max.is_finite() {
                    let va = _mm256_set1_ps(alpha_max);
                    for t in 0..t_cnt {
                        let tmask = if t + 1 == t_cnt { tail_mask } else { 0xff };
                        harris_pass2_scan_tile(
                            wv[t],
                            yk[t],
                            gt[t],
                            va,
                            tmask,
                            t * 8,
                            u_ptr,
                            &mut best_k,
                            &mut best_u,
                        );
                    }
                }
            } else {
                let mut vmin = inf;
                for t in 0..n_tiles {
                    let off = t * 8;
                    let (_, _, rh) = harris_pass1_tile(
                        _mm256_loadu_ps(u_ptr.add(off)),
                        _mm256_loadu_ps(yp_ptr.add(off)),
                        zero,
                        inf,
                        tpv,
                        eps_harris,
                    );
                    vmin = _mm256_min_ps(vmin, rh);
                }
                let alpha_max = hmin_ps(vmin);
                if alpha_max.is_finite() {
                    let va = _mm256_set1_ps(alpha_max);
                    for t in 0..n_tiles {
                        let (off, tmask) = (t * 8, if t + 1 == n_tiles { tail_mask } else { 0xff });
                        let uv = _mm256_loadu_ps(u_ptr.add(off));
                        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(uv, tpv);
                        let yk = _mm256_max_ps(_mm256_loadu_ps(yp_ptr.add(off)), zero);
                        harris_pass2_scan_tile(
                            uv,
                            yk,
                            gt,
                            va,
                            tmask,
                            off,
                            u_ptr,
                            &mut best_k,
                            &mut best_u,
                        );
                    }
                }
            }
            best_k
        };

        let Some(leave) = leave_opt else {
            if !refact_retried && pivs_since > 0 {
                if !refactorize_tile::<IMPLICIT_BOX>(at32, b32, n_kept, &soa_opt, st) {
                    if !IMPLICIT_BOX {
                        restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
                    }
                    return None;
                }
                reload_x!();
                pivs_since = 0;
                refact_retried = true;
                continue;
            }
            if IMPLICIT_BOX {
                if enter < n_kept {
                    sk_real |= 1u64 << enter;
                } else {
                    sk_box |= 1u64 << (enter - n_kept);
                }
                refact_retried = false;
                continue;
            }
            restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
            return None;
        };
        refact_retried = false;

        // 4. Rank-1 variable-major Sherman-Morrison pivot update (`bt_var` + `x`, auto-updating `y_b`).
        let x_ptr: *mut f32 = if MODE != MODE_DYN {
            x_loc.0.as_mut_ptr()
        } else {
            st.x.as_mut_ptr()
        };
        let bas_ptr = st.basis.as_mut_ptr();
        let (old_row, piv) = (*bas_ptr.add(leave), *u_ptr.add(leave));
        let (inv_piv, step_x) = (1.0f32 / piv, delta_b / piv);

        if MODE == MODE_D8 || MODE == MODE_T1 {
            let km = _mm256_castsi256_ps(_mm256_load_si256(
                LANE_MASK.0[leave].as_ptr() as *const __m256i
            ));
            let lim = if MODE == MODE_D8 { 8 } else { d };
            for j in 0..lim {
                let rp = bt_ptr.add(j * 8);
                let b_jl = *rp.add(leave);
                *x_ptr.add(j) = hw_fma_f32(step_x, b_jl, *x_ptr.add(j));
                let cj = b_jl * inv_piv;
                let up = _mm256_fmadd_ps(_mm256_set1_ps(-cj), wv[0], _mm256_loadu_ps(rp));
                _mm256_storeu_ps(rp, _mm256_blendv_ps(up, _mm256_set1_ps(cj), km));
            }
        } else if MODE == MODE_D9 {
            if leave < 8 {
                let km = _mm256_castsi256_ps(_mm256_load_si256(
                    LANE_MASK.0[leave].as_ptr() as *const __m256i
                ));
                for j in 0..9 {
                    let rp = bt_ptr.add(j * 16);
                    let b_jl = *rp.add(leave);
                    *x_ptr.add(j) = hw_fma_f32(step_x, b_jl, *x_ptr.add(j));
                    let cj = b_jl * inv_piv;
                    let up = _mm256_fmadd_ps(_mm256_set1_ps(-cj), wv[0], _mm256_loadu_ps(rp));
                    _mm256_storeu_ps(rp, _mm256_blendv_ps(up, _mm256_set1_ps(cj), km));
                    *rp.add(8) = hw_fma_f32(-cj, w8, *rp.add(8));
                }
            } else {
                for j in 0..9 {
                    let rp = bt_ptr.add(j * 16);
                    let b_jl = *rp.add(8);
                    *x_ptr.add(j) = hw_fma_f32(step_x, b_jl, *x_ptr.add(j));
                    let cj = b_jl * inv_piv;
                    _mm256_storeu_ps(
                        rp,
                        _mm256_fmadd_ps(_mm256_set1_ps(-cj), wv[0], _mm256_loadu_ps(rp)),
                    );
                    *rp.add(8) = cj;
                }
            }
        } else if MODE == MODE_T2 || MODE == MODE_T3 {
            let t_cnt = MODE;
            let km = _mm256_castsi256_ps(_mm256_load_si256(
                LANE_MASK.0[leave & 7].as_ptr() as *const __m256i
            ));
            let mut km_t = [zero; 3];
            km_t[leave >> 3] = km;
            for j in 0..d {
                let rp = bt_ptr.add(j * stride);
                let b_jl = *rp.add(leave);
                *x_ptr.add(j) = hw_fma_f32(step_x, b_jl, *x_ptr.add(j));
                let cj = b_jl * inv_piv;
                let (ncj, vcj) = (_mm256_set1_ps(-cj), _mm256_set1_ps(cj));
                for t in 0..t_cnt {
                    let up = _mm256_fmadd_ps(ncj, wv[t], _mm256_loadu_ps(rp.add(t * 8)));
                    _mm256_storeu_ps(rp.add(t * 8), _mm256_blendv_ps(up, vcj, km_t[t]));
                }
            }
        } else {
            for j in 0..d {
                let rp = bt_ptr.add(j * stride);
                let b_jl = *rp.add(leave);
                *x_ptr.add(j) = hw_fma_f32(step_x, b_jl, *x_ptr.add(j));
                let cj = b_jl * inv_piv;
                let ncj = _mm256_set1_ps(-cj);
                for t in 0..n_tiles {
                    let off = t * 8;
                    _mm256_storeu_ps(
                        rp.add(off),
                        _mm256_fmadd_ps(
                            ncj,
                            _mm256_loadu_ps(u_ptr.add(off)),
                            _mm256_loadu_ps(rp.add(off)),
                        ),
                    );
                }
                *rp.add(leave) = cj;
            }
        }

        let bad_y = check_and_clamp_row_mode::<MODE>(yp_ptr, x_ptr, n_tiles, tail_mask);
        *bas_ptr.add(leave) = enter;

        if pivs_since + 1 >= refact_period || piv.abs() < 2e-5_f32 * u_max || bad_y {
            if !refactorize_tile::<IMPLICIT_BOX>(at32, b32, n_kept, &soa_opt, st) {
                st.basis[leave] = old_row;
                if !refactorize_tile::<IMPLICIT_BOX>(at32, b32, n_kept, &soa_opt, st) {
                    if !IMPLICIT_BOX {
                        restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
                    }
                    return None;
                }
                reload_x!();
                if IMPLICIT_BOX {
                    if enter < n_kept {
                        sk_real |= 1u64 << enter;
                    } else {
                        sk_box |= 1u64 << (enter - n_kept);
                    }
                } else {
                    soa_opt.as_deref_mut().unwrap().active_mask[enter] = 0;
                    skipped_opt.as_deref_mut().unwrap().push(enter);
                }
                pivs_since = 0;
                continue;
            }
            reload_x!();
            pivs_since = 0;
        } else {
            pivs_since += 1;
        }

        if IMPLICIT_BOX {
            if old_row < n_kept {
                in_real &= !(1u64 << old_row);
            } else {
                in_box &= !(1u64 << (old_row - n_kept));
            }
            if enter < n_kept {
                in_real |= 1u64 << enter;
            } else {
                in_box |= 1u64 << (enter - n_kept);
            }
            (sk_real, sk_box) = (0, 0);
            box_iters += 1;
        } else {
            let soa = soa_opt.as_deref_mut().unwrap();
            soa.active_mask[old_row] = 1;
            soa.active_mask[enter] = 0;
            restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
            step_iters += 1;
        }

        let cur_obj = if MODE != MODE_DYN {
            *x_loc.0.get_unchecked(p)
        } else {
            st.x[p]
        };
        if cur_obj < best_obj - 1e-6_f32 * (1.0 + best_obj.abs()) {
            best_obj = cur_obj;
            stall_cnt = 0;
        } else {
            stall_cnt += 1;
        }
    }

    if !IMPLICIT_BOX {
        restore_soa_skipped(&mut soa_opt, &mut skipped_opt);
    }
    flush_state!();
    let (xp, yp) = (st.x.as_ptr(), st.bt_var.as_ptr().add(p * stride));
    let mut end_ok = true;
    for k in 0..d {
        let yk = *yp.add(k);
        if !yk.is_finite() || yk < -1e-4_f32 || !(*xp.add(k)).is_finite() {
            end_ok = false;
            break;
        }
    }
    (end_ok && (IMPLICIT_BOX || *xp.add(p) < 0.0)).then_some(SimplexStopReason::OptimalOrLimit)
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn run_simplex_box_mode_avx2<const MODE: usize>(
    at_ptr: *const f32,
    b_ptr: *const f32,
    n_kept: usize,
    st: &mut ChebDualSimplexState,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<SimplexStopReason> {
    let at32 = core::slice::from_raw_parts(at_ptr, st.p * FAST_LD);
    let b32 = core::slice::from_raw_parts(b_ptr, FAST_LD);
    run_simplex_tile_avx2::<MODE, true>(
        at32,
        b32,
        n_kept,
        None,
        None,
        early_stop_r,
        feas_stop_r,
        st,
    )
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn dispatch_box_large_p_avx2(
    at_ptr: *const f32,
    b_ptr: *const f32,
    n_kept: usize,
    st: &mut ChebDualSimplexState,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<SimplexStopReason> {
    let at32 = core::slice::from_raw_parts(at_ptr, st.p * FAST_LD);
    let b32 = core::slice::from_raw_parts(b_ptr, FAST_LD);
    match st.stride {
        16 => run_simplex_tile_avx2::<MODE_T2, true>(
            at32,
            b32,
            n_kept,
            None,
            None,
            early_stop_r,
            feas_stop_r,
            st,
        ),
        24 => run_simplex_tile_avx2::<MODE_T3, true>(
            at32,
            b32,
            n_kept,
            None,
            None,
            early_stop_r,
            feas_stop_r,
            st,
        ),
        _ => run_simplex_tile_avx2::<MODE_DYN, true>(
            at32,
            b32,
            n_kept,
            None,
            None,
            early_stop_r,
            feas_stop_r,
            st,
        ),
    }
}

#[inline(always)]
unsafe fn dispatch_box_avx2(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    early_stop_r: f32,
    feas_stop_r: f32,
    st: &mut ChebDualSimplexState,
) -> Option<SimplexStopReason> {
    let (at_ptr, b_ptr) = (at32.as_ptr(), b32.as_ptr());
    match (st.d, st.stride) {
        (8, 8) => run_simplex_box_mode_avx2::<MODE_D8>(
            at_ptr,
            b_ptr,
            n_kept,
            st,
            early_stop_r,
            feas_stop_r,
        ),
        (9, 16) => run_simplex_box_mode_avx2::<MODE_D9>(
            at_ptr,
            b_ptr,
            n_kept,
            st,
            early_stop_r,
            feas_stop_r,
        ),
        (_, 8) => run_simplex_box_mode_avx2::<MODE_T1>(
            at_ptr,
            b_ptr,
            n_kept,
            st,
            early_stop_r,
            feas_stop_r,
        ),
        _ => dispatch_box_large_p_avx2(at_ptr, b_ptr, n_kept, st, early_stop_r, feas_stop_r),
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn dispatch_soa_avx2(
    soa: &mut HalfspaceSoA<f32>,
    skipped: &mut Vec<usize>,
    early_stop_r: f32,
    feas_stop_r: f32,
    st: &mut ChebDualSimplexState,
) -> Option<SimplexStopReason> {
    match st.stride {
        8 => run_simplex_tile_avx2::<MODE_T1, false>(
            &[],
            &[],
            0,
            Some(soa),
            Some(skipped),
            early_stop_r,
            feas_stop_r,
            st,
        ),
        16 => run_simplex_tile_avx2::<MODE_T2, false>(
            &[],
            &[],
            0,
            Some(soa),
            Some(skipped),
            early_stop_r,
            feas_stop_r,
            st,
        ),
        24 => run_simplex_tile_avx2::<MODE_T3, false>(
            &[],
            &[],
            0,
            Some(soa),
            Some(skipped),
            early_stop_r,
            feas_stop_r,
            st,
        ),
        _ => run_simplex_tile_avx2::<MODE_DYN, false>(
            &[],
            &[],
            0,
            Some(soa),
            Some(skipped),
            early_stop_r,
            feas_stop_r,
            st,
        ),
    }
}

// ---------------------------------------------------------------------------
// Public `#[target_feature]` Entry Points (Zero `vzeroupper` Inside Solve+Cert)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn solve_cheb_unit_box_fast_avx2(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q_eff: usize,
    p: usize,
    q_orig: usize,
    orig_include_unit_box: bool,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
    mut warm_basis_io: Option<&mut [u32]>,
) -> FastBoxAvx2Out {
    if !(2..=FAST_BOX_MAX_P).contains(&p) || q_eff > FAST_MAX_ROWS {
        invalidate_warm_basis_io(&mut warm_basis_io);
        return FastBoxAvx2Out::Fallback;
    }
    scratch.clear_cert();
    scratch.simplex.iters = 0;
    let load_out = if unit_rows && p == 8 {
        load_unit_box_fast_core_avx2::<8, true, 8>(
            scratch,
            a_rows,
            b_rhs,
            row_err_norm,
            q_eff,
            8,
            q_orig,
            true,
        )
    } else if unit_rows && p == 7 {
        load_unit_box_fast_core_avx2::<8, true, 7>(
            scratch,
            a_rows,
            b_rhs,
            row_err_norm,
            q_eff,
            7,
            q_orig,
            true,
        )
    } else if p <= 8 {
        load_unit_box_fast_p8_fallback_avx2(
            scratch,
            a_rows,
            b_rhs,
            row_err_norm,
            q_eff,
            p,
            q_orig,
            unit_rows,
        )
    } else {
        load_unit_box_fast_large_p_avx2(
            scratch,
            a_rows,
            b_rhs,
            row_err_norm,
            q_eff,
            p,
            q_orig,
            unit_rows,
        )
    };
    let (n_kept, max_err, all_unit_norms, min_b_minus_err) = match load_out {
        LoadBoxOut::Ready {
            n_kept,
            max_err,
            all_unit_norms,
            min_b_minus_err,
        } => (n_kept, max_err, all_unit_norms, min_b_minus_err),
        LoadBoxOut::Early(out) => {
            invalidate_warm_basis_io(&mut warm_basis_io);
            return out;
        }
    };

    // 0-pivot `allow_lb` origin fast exit: if `theta = 0` is already strictly interior in `f64`,
    // certify directly from `b_rhs` + `kept_errs_norm` without LU or Simplex.
    if allow_lb && all_unit_norms {
        let cut_thr = r_cut.max(1e-7);
        let eps_target = 1e-9_f64.min(1e-2 * r_cut.max(0.0));
        if min_b_minus_err > cut_thr + eps_target + 1e-12 {
            let (err_s, guard) = (((p + 6) as f64) * 1.15e-16, ((p + 6) as f64) * 1.12e-16);
            let (mut r_lo, mut r_nom) = (1.0f64 - 4.0e-16, 1.0f64 - 4.0e-16);
            let (b_ptr, ki_ptr, ke_ptr) = (
                b_rhs.as_ptr(),
                scratch.kept_indices.as_ptr(),
                scratch.kept_errs_norm.as_ptr(),
            );
            for r in 0..n_kept {
                let bi = *b_ptr.add(*ki_ptr.add(r));
                let raw_q = bi - hw_fma_f64(err_s, bi.abs(), 2e-300);
                let gq = hw_fma_f64(-guard, raw_q.abs(), raw_q);
                let margin = gq - *ke_ptr.add(r);
                r_nom = r_nom.min(gq);
                r_lo = r_lo.min(margin);
            }
            if r_lo.is_finite() && r_nom.is_finite() && r_lo >= cut_thr + eps_target && r_nom >= 0.0
            {
                if let Some(io) = warm_basis_io.as_deref_mut() {
                    if io.len() == p + 1 {
                        io[0] = q_eff as u32;
                        io[1] = (q_eff + 1) as u32;
                        for j in 1..p {
                            io[j + 1] = (q_eff + 2 * j) as u32;
                        }
                    } else {
                        for slot in io.iter_mut() {
                            *slot = WARM_BASIS_INVALID;
                        }
                    }
                }
                let zeros = [0.0f64; FAST_BOX_MAX_P];
                return FastBoxAvx2Out::Terminal(ChebLpResult {
                    status: ChebStatus::Optimal,
                    center: CenterVec::from_slice(&zeros[..p]),
                    radius: r_nom,
                    r_lower_64: r_lo,
                    r_upper_64: f64::INFINITY,
                    dual_y: Vec::new(),
                    active_rows: Vec::new(),
                    iterations: 0,
                });
            }
        }
    }

    let err_early_r = -((2.0 * max_err) as f32 + 2.0e-6_f32);
    let err_feas_r = if allow_lb {
        ((r_cut.max(1e-7) + 2.0 * max_err) as f32) + 5e-5_f32
    } else {
        f32::INFINITY
    };
    let capped_err = max_err.min(1e-4);
    let mut local_early = if all_unit_norms {
        -((1.1 * capped_err) as f32 + 2.0e-6_f32)
    } else {
        err_early_r
    };
    let mut local_feas = if !allow_lb {
        f32::INFINITY
    } else if all_unit_norms {
        ((r_cut.max(1e-7) + 1.1 * capped_err) as f32) + 5e-5_f32
    } else {
        err_feas_r
    };
    let ctx = CertCtx {
        a_rows,
        b_rhs,
        n_kept,
        q_eff,
        p,
        include_unit_box: true,
        orig_include_unit_box,
        all_unit_norms,
        allow_lb,
        r_cut,
    };

    let d = p + 1;
    let mut warm_used = false;
    if n_kept > 0 && d <= PACKED_CHEB_BASIS_MAX_D {
        if let Some(io) = warm_basis_io.as_deref() {
            if io.len() == d && io[0] != WARM_BASIS_INVALID {
                let mut mapped = [0usize; PACKED_CHEB_BASIS_MAX_D];
                if map_warm_basis_to_internal(
                    &scratch.kept_indices,
                    n_kept,
                    q_eff,
                    p,
                    true,
                    io,
                    &mut mapped[..d],
                ) {
                    warm_used = try_init_warm_basis_box_avx2(
                        &scratch.fast_a_cols,
                        &scratch.fast_b,
                        n_kept,
                        p,
                        &mapped[..d],
                        &mut scratch.simplex,
                    );
                }
            }
        }
    }
    if !warm_used {
        init_unit_box_implicit_avx2(&mut scratch.simplex, p, n_kept);
    } else if scratch.simplex.x[p] < -1e-4_f32 && local_early < -1e-4_f32 {
        local_early = -1e-4_f32;
    }

    // 0-pivot warm-basis EarlyNeg certification (skips `dispatch_tile_avx2` call when warm apex already < local_early).
    if warm_used && scratch.simplex.x[p] < local_early {
        if let Some(res) =
            certify_simplex_stage0_stage1::<Avx2CertOps>(&ctx, scratch, SimplexStopReason::EarlyNeg)
        {
            if let Some(io) = warm_basis_io.as_deref_mut() {
                export_internal_basis_to_caller(
                    &scratch.simplex.basis[..d],
                    &scratch.kept_indices,
                    n_kept,
                    q_eff,
                    p,
                    true,
                    io,
                );
            }
            return FastBoxAvx2Out::Terminal(res);
        }
        local_early = if local_early > err_early_r {
            err_early_r.min(scratch.simplex.x[p] - 1e-4_f32)
        } else {
            f32::NEG_INFINITY
        };
    }

    loop {
        let Some(stop) = dispatch_box_avx2(
            &scratch.fast_a_cols,
            &scratch.fast_b,
            n_kept,
            local_early,
            local_feas,
            &mut scratch.simplex,
        ) else {
            invalidate_warm_basis_io(&mut warm_basis_io);
            return FastBoxAvx2Out::Fallback;
        };
        if let Some(res) = certify_simplex_stage0_stage1::<Avx2CertOps>(&ctx, scratch, stop) {
            if let Some(io) = warm_basis_io.as_deref_mut() {
                export_internal_basis_to_caller(
                    &scratch.simplex.basis[..d],
                    &scratch.kept_indices,
                    n_kept,
                    q_eff,
                    p,
                    true,
                    io,
                );
            }
            return FastBoxAvx2Out::Terminal(res);
        }
        match stop {
            SimplexStopReason::EarlyNeg => {
                local_early = if local_early > err_early_r {
                    err_early_r.min(scratch.simplex.x[p] - 1e-4_f32)
                } else {
                    f32::NEG_INFINITY
                };
            }
            SimplexStopReason::EarlyFeas => {
                local_feas = if local_feas < err_feas_r {
                    err_feas_r
                } else {
                    f32::INFINITY
                };
            }
            SimplexStopReason::OptimalOrLimit => break,
        }
    }
    FastBoxAvx2Out::NeedStage2 { n_kept }
}

#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn solve_from_kept_soa_avx2(
    scratch: &mut ChebLpScratch,
    n_kept: usize,
    p: usize,
    early_stop_r: f32,
    feas_stop_r: f32,
    warm_basis_in: Option<&[usize]>,
) -> Option<SimplexStopReason> {
    if n_kept > FAST_MAX_ROWS || !(2..=FAST_BOX_MAX_P).contains(&p) {
        return None;
    }
    if scratch.fast_a_cols.len() < p * FAST_LD {
        scratch.fast_a_cols.resize(p * FAST_LD, 0.0);
    }
    if scratch.fast_b.len() < FAST_LD {
        scratch.fast_b.resize(FAST_LD, f32::INFINITY);
    }
    let (q_pad, n_pad) = (scratch.soa.q_pad, (n_kept + 7) & !7);
    for j in 0..p {
        let dst = &mut scratch.fast_a_cols[j * FAST_LD..j * FAST_LD + n_pad];
        dst[..n_kept].copy_from_slice(&scratch.soa.a_cols[j * q_pad..j * q_pad + n_kept]);
        dst[n_kept..n_pad].fill(0.0);
    }
    scratch.fast_b[..n_kept].copy_from_slice(&scratch.soa.b[..n_kept]);
    scratch.fast_b[n_kept..n_pad].fill(f32::INFINITY);
    let mut warm_used = false;
    if n_kept > 0 {
        if let Some(wb) = warm_basis_in {
            warm_used = try_init_warm_basis_box_avx2(
                &scratch.fast_a_cols,
                &scratch.fast_b,
                n_kept,
                p,
                wb,
                &mut scratch.simplex,
            );
        }
    }
    let mut local_early = early_stop_r;
    if !warm_used {
        init_unit_box_implicit_avx2(&mut scratch.simplex, p, n_kept);
    } else if scratch.simplex.x[p] < -1e-4_f32 && local_early < -1e-4_f32 {
        local_early = -1e-4_f32;
    }
    dispatch_box_avx2(
        &scratch.fast_a_cols,
        &scratch.fast_b,
        n_kept,
        local_early,
        feas_stop_r,
        &mut scratch.simplex,
    )
}

#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn resume_box_simplex_avx2(
    scratch: &mut ChebLpScratch,
    n_kept: usize,
    p: usize,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<SimplexStopReason> {
    if n_kept > FAST_MAX_ROWS || !(2..=FAST_BOX_MAX_P).contains(&p) {
        return None;
    }
    dispatch_box_avx2(
        &scratch.fast_a_cols,
        &scratch.fast_b,
        n_kept,
        early_stop_r,
        feas_stop_r,
        &mut scratch.simplex,
    )
}

#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn run_cheb_dual_simplex_soa_avx2(
    soa: &mut HalfspaceSoA<f32>,
    st: &mut ChebDualSimplexState,
    skipped: &mut Vec<usize>,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<SimplexStopReason> {
    dispatch_soa_avx2(soa, skipped, early_stop_r, feas_stop_r, st)
}
