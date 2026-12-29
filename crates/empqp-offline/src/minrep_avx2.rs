//! AVX2+FMA Tile-of-8 (`p in 2..=32`) SIMD kernels for mixed-precision Clarkson `minrep` on `x86_64`.
//!
//! # Architectural Boundary
//! Provides `#[inline(always)]` AVX2+FMA kernels inlined directly into [`crate::minrep_f32::clarkson_f32_avx2`]
//! inside a single `#[target_feature]` region with zero `vzeroupper` transition stalls:
//! - Fused single-pass unit-row deduplication, box screening, centered slack evaluation, and direct
//!   `hs32.a_cols` SoA ingest (`dedup_box_slack_avx2_dispatch`) for `3 <= p <= 32`.
//! - SoA `f64 -> f32` halfspace slack/reciprocal setup (`prep_f32_soa_avx2`) and lazy `f64` reciprocal-slack setup (`init_inv_s64_avx2`).
//! - Branchless 16-wide division-free `f32` axis-ray scans (`axis_ray_scan_f32_avx2`), 16-wide 2-way
//!   certified `f32` oblique ray shoots (`ray_shoot_fast_f32_avx2`), and 4-wide directed-rounding `f64`
//!   ray shoots (`ray_shoot_soa_f64_avx2`).
//! - Variable-major `bt` Simplex kernels (`matvec_bt_avx2`, `price_kept_violated_avx2`, `maximize_cand_outlined`,
//!   `select_dual_leave_avx2`, `exec_pivot_with_refact_avx2`) tiled across `T in 1..=4` with implicit box
//!   pricing/ratio over `box_basis_id` and YMM-resident slacks for `n_kept <= 32`.
//! - Compacted SoA `cone_scan_batch_avx2` with `s_bas_min` cone-cap pre-filtering, dual-lane sparse fast path,
//!   4-column streaming `f32` multiplier evaluation (zero YMM spills up to `p = 32`) with `hbest == 1` early-out,
//!   staged hit verification, and pointer-only `f64` Farkas certification (`cone_bound_hoisted_avx2`).
//! - 8-wide `f32` SoA pre-filtered exact `f64` strict witness (`verify_witness_f64_avx2`) and capped minimum
//!   other-row slack (`min_other_slack_capped_f64_avx2`) checks.

use core::arch::x86_64::*;

use empqp_core::simd::{align_up, HalfspaceSoA, RayCertF32, LANE_ALIGN};

use crate::kkt::RowKind;
use crate::minrep::{
    find_dom_box_kind, hash_probes_from_sig, MinrepWorkspace, RowState, HASH_BUCKETS, HASH_WEIGHTS,
};
use crate::minrep_f32::{
    early_viol_thr_f32, eff_p, hoist_basis_in_place, primal_opt_tol_f32, ClarksonVtx32,
    ConeCertCtx, ConeScanCtx, HoistedBasis64, MaxCandF32, SimplexCtx32, AXIS_UNIT_ROWS,
};

/// Precomputed single-probe hash buckets for exact canonical unit-box normals `+-e_dim` (`dim = 0..32`).
///
/// Every `+-HASH_WEIGHTS[dim] * 1024.0` has fractional part in `[0.04, 0.96]`, and all 64 sides map to
/// 64 distinct buckets without neighbor-bin ambiguity.
const AXIS_HASH_BUCKETS: [usize; 64] = [
    392, 482, 457, 355, 134, 104, 425, 3, 97, 219, 174, 264, 459, 357, 507, 113, 364, 498, 376,
    226, 391, 505, 221, 95, 372, 130, 508, 126, 452, 358, 278, 320, 240, 378, 91, 17, 21, 411, 360,
    470, 107, 241, 354, 456, 363, 129, 86, 212, 341, 427, 510, 124, 338, 280, 196, 102, 22, 404,
    371, 249, 106, 384, 434, 56,
];

#[repr(C, align(32))]
struct AlignedMasks<const N: usize>([[i32; 8]; N]);

static LANE_MASK: AlignedMasks<8> = AlignedMasks([
    [-1, 0, 0, 0, 0, 0, 0, 0],
    [0, -1, 0, 0, 0, 0, 0, 0],
    [0, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, 0, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, 0, 0],
    [0, 0, 0, 0, 0, 0, -1, 0],
    [0, 0, 0, 0, 0, 0, 0, -1],
]);

static P_VALID_MASK: AlignedMasks<9> = AlignedMasks([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [-1, 0, 0, 0, 0, 0, 0, 0],
    [-1, -1, 0, 0, 0, 0, 0, 0],
    [-1, -1, -1, 0, 0, 0, 0, 0],
    [-1, -1, -1, -1, 0, 0, 0, 0],
    [-1, -1, -1, -1, -1, 0, 0, 0],
    [-1, -1, -1, -1, -1, -1, 0, 0],
    [-1, -1, -1, -1, -1, -1, -1, 0],
    [-1, -1, -1, -1, -1, -1, -1, -1],
]);

#[repr(C, align(32))]
struct AlignedPdMasks4([[i64; 4]; 5]);

static PD_MASK_4: AlignedPdMasks4 = AlignedPdMasks4([
    [0, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, -1, 0, 0],
    [-1, -1, -1, 0],
    [-1, -1, -1, -1],
]);

#[inline(always)]
const fn tile_active_lanes(p: usize, t: usize) -> usize {
    let base = 8 * t;
    if p <= base {
        0
    } else if p >= base + 8 {
        8
    } else {
        p - base
    }
}

#[inline(always)]
const fn box_bitmask_u64(p: usize) -> u64 {
    debug_assert!(p >= 1 && p <= 32);
    u64::MAX >> (64 - 2 * p)
}

#[inline(always)]
unsafe fn tile_valid_mask_ps(nl: usize) -> __m256 {
    debug_assert!(nl <= 8);
    _mm256_castsi256_ps(_mm256_load_si256(
        P_VALID_MASK.0.get_unchecked(nl).as_ptr() as *const __m256i
    ))
}

#[inline(always)]
unsafe fn pd_mask4(nl: usize) -> __m256d {
    debug_assert!(nl <= 4);
    _mm256_castsi256_pd(_mm256_load_si256(
        PD_MASK_4.0.get_unchecked(nl).as_ptr() as *const __m256i
    ))
}

#[inline(always)]
unsafe fn mask_tail_pd4<const T: usize, const P_FIXED: usize>(
    v: __m256d,
    zero: __m256d,
    nl: usize,
) -> __m256d {
    if T == 1 && P_FIXED > 0 {
        match nl {
            0 => zero,
            1 => _mm256_blend_pd::<0b0001>(zero, v),
            2 => _mm256_blend_pd::<0b0011>(zero, v),
            _ => _mm256_blend_pd::<0b0111>(zero, v),
        }
    } else {
        _mm256_and_pd(v, pd_mask4(nl))
    }
}

#[inline(always)]
fn update_price_enter(
    opt: &mut Option<(usize, f32, usize)>,
    r: usize,
    viol: f32,
    ki: usize,
    use_bland: bool,
) {
    let better = match *opt {
        None => true,
        Some((pr, bv, _)) => {
            if use_bland {
                r < pr
            } else {
                viol > bv
            }
        }
    };
    if better {
        *opt = Some((r, viol, ki));
    }
}

#[inline(always)]
fn update_min_ratio_f32(
    opt: &mut Option<(usize, usize)>,
    min_v: &mut f32,
    best_a: &mut f32,
    idx: usize,
    ki: usize,
    v: f32,
    a: f32,
    bland_lt: bool,
) {
    if !v.is_finite() {
        return;
    }
    let tie = 1e-5_f32 * min_v.abs() + 1e-12_f32;
    if opt.is_none() || v < *min_v - tie || ((v - *min_v).abs() <= tie && bland_lt) {
        if opt.is_none() || v < *min_v - tie {
            *min_v = v;
        }
        *best_a = a;
        *opt = Some((idx, ki));
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_enter_ratio(
    opt: &mut Option<(usize, usize)>,
    min_t: &mut f32,
    best_a: &mut f32,
    r: usize,
    ki: usize,
    t: f32,
    a: f32,
    use_bland: bool,
) {
    let b_lt = match *opt {
        None => true,
        Some((pr, _)) => {
            if use_bland {
                r < pr
            } else {
                a > *best_a
            }
        }
    };
    update_min_ratio_f32(opt, min_t, best_a, r, ki, t, a, b_lt);
}

#[inline(always)]
pub(crate) unsafe fn fma_f32_avx2(a: f32, b: f32, c: f32) -> f32 {
    _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)))
}

#[inline(always)]
pub(crate) unsafe fn fma_f64_avx2(a: f64, b: f64, c: f64) -> f64 {
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

#[inline(always)]
pub(crate) unsafe fn neumaier_dot_avx2<const P_FIXED: usize>(
    a: *const f64,
    b: *const f64,
    p_dyn: usize,
) -> f64 {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for j in 0..p {
        let aj = *a.add(j);
        let bj = *b.add(j);
        let prod = aj * bj;
        let pe = fma_f64_avx2(aj, bj, -prod);
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            c += (sum - t) + prod + pe;
        } else {
            c += (prod - t) + sum + pe;
        }
        sum = t;
    }
    sum + c
}

#[inline(always)]
pub(crate) unsafe fn neumaier_dot_with_err_avx2<const P_FIXED: usize>(
    a: *const f64,
    b: *const f64,
    p_dyn: usize,
) -> (f64, f64) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    let mut abs_sum = 0.0f64;
    for j in 0..p {
        let aj = *a.add(j);
        let bj = *b.add(j);
        let prod = aj * bj;
        let pe = fma_f64_avx2(aj, bj, -prod);
        abs_sum += prod.abs();
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            c += (sum - t) + prod + pe;
        } else {
            c += (prod - t) + sum + pe;
        }
        sum = t;
    }
    let val = sum + c;
    let err = 2.0e-16 * val.abs() + 2.5e-31 * (p as f64) * abs_sum + 1e-300;
    (val, err)
}

#[inline(always)]
pub(crate) unsafe fn check_witness_row_avx2<const P_FIXED: usize>(
    row: *const f64,
    b: f64,
    theta_w: *const f64,
    higham_g: f64,
    p_th_inf: f64,
    want_gt: bool,
    p_dyn: usize,
) -> bool {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut dot = 0.0f64;
    for j in 0..p {
        dot = fma_f64_avx2(*row.add(j), *theta_w.add(j), dot);
    }
    let s = if want_gt { 1.0 } else { -1.0 };
    let fm = higham_g * (p_th_inf + dot.abs()) + 4.0e-16 * (dot.abs() + b.abs()) + 1e-300;
    let diff = s * (dot - b);
    if diff > fm {
        return true;
    }
    if diff <= -fm {
        return false;
    }
    let (dt, et) = neumaier_dot_with_err_avx2::<P_FIXED>(row, theta_w, p);
    s * (dt - b) > et + 4.0e-16 * (dt.abs() + b.abs())
}

#[inline(always)]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)))
}

#[inline(always)]
unsafe fn hmin256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let m1 = _mm_min_ps(lo, hi);
    let m2 = _mm_min_ps(m1, _mm_movehl_ps(m1, m1));
    _mm_cvtss_f32(_mm_min_ss(m2, _mm_shuffle_ps::<1>(m2, m2)))
}

#[inline(always)]
pub(crate) unsafe fn hmax256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let m1 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
    _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)))
}

/// Return `Some(max_{0..p} |v[j]|)` iff all `p` active lanes across `T` tiles are finite (never swallowing `NaN`).
#[inline(always)]
pub(crate) unsafe fn hmax_abs_finite_tile_avx2<const T: usize, const P_FIXED: usize>(
    v: &[__m256; T],
    p_dyn: usize,
) -> Option<f32> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let sign_m = _mm256_set1_ps(-0.0);
    let v_zero = _mm256_setzero_ps();
    let mut mx_v = v_zero;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let v_abs = _mm256_andnot_ps(sign_m, v[t]);
        let fin = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(
            _mm256_sub_ps(v_abs, v_abs),
            v_zero,
        )) as u32;
        let t_mask: u32 = (1u32 << nl) - 1;
        if (fin & t_mask) != t_mask {
            return None;
        }
        let masked = if nl < 8 {
            _mm256_and_ps(v_abs, tile_valid_mask_ps(nl))
        } else {
            v_abs
        };
        mx_v = _mm256_max_ps(mx_v, masked);
    }
    Some(hmax256_ps(mx_v))
}

#[inline(always)]
unsafe fn dot_f32_p_avx2<const CAP: usize, const P_FIXED: usize>(
    a: &[f32; CAP],
    b: &[f32; CAP],
    p_dyn: usize,
) -> f32 {
    let p = eff_p::<P_FIXED>(p_dyn);
    if p >= 4 {
        let mut s0 = a[0] * b[0];
        let mut s1 = a[1] * b[1];
        let mut j = 2usize;
        while j + 1 < p {
            s0 = fma_f32_avx2(a[j], b[j], s0);
            s1 = fma_f32_avx2(a[j + 1], b[j + 1], s1);
            j += 2;
        }
        if j < p {
            s0 = fma_f32_avx2(a[j], b[j], s0);
        }
        s0 + s1
    } else {
        let mut acc = 0.0f32;
        for j in 0..p {
            acc = fma_f32_avx2(a[j], b[j], acc);
        }
        acc
    }
}

/// Lazily recompute squared Euclidean column norms `vtx.nrm2[k] = ||(B^{-1})_{:, k}||_2^2`
/// after dual-Simplex pivots that defer norm maintenance.
#[inline(always)]
unsafe fn recompute_nrm_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    p_dyn: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let off = 8 * t;
        let mut nv0 = _mm256_setzero_ps();
        let mut nv1 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 1 < p {
            let r0 = _mm256_load_ps(vtx.bt[j].as_ptr().add(off));
            let r1 = _mm256_load_ps(vtx.bt[j + 1].as_ptr().add(off));
            nv0 = _mm256_fmadd_ps(r0, r0, nv0);
            nv1 = _mm256_fmadd_ps(r1, r1, nv1);
            j += 2;
        }
        if j < p {
            let r0 = _mm256_load_ps(vtx.bt[j].as_ptr().add(off));
            nv0 = _mm256_fmadd_ps(r0, r0, nv0);
        }
        let mut nv = _mm256_add_ps(nv0, nv1);
        if nl < 8 {
            nv = _mm256_blendv_ps(_mm256_set1_ps(1.0_f32), nv, tile_valid_mask_ps(nl));
        }
        _mm256_store_ps(vtx.nrm2.as_mut_ptr().add(off), nv);
    }
    vtx.nrm_valid = true;
}

/// Vectorized `max_{0..p} |vtx.x[j]|` masking inactive lanes `< 8`.
#[inline(always)]
pub(crate) unsafe fn x_inf_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    p_dyn: usize,
) -> f32 {
    let p = eff_p::<P_FIXED>(p_dyn);
    let sg = _mm256_set1_ps(-0.0f32);
    let mut mx = _mm256_setzero_ps();
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let mut ax = _mm256_andnot_ps(sg, _mm256_load_ps(vtx.x.as_ptr().add(8 * t)));
        if nl < 8 {
            ax = _mm256_and_ps(ax, tile_valid_mask_ps(nl));
        }
        mx = _mm256_max_ps(mx, ax);
    }
    hmax256_ps(mx)
}

/// 1-step Newton-Raphson reciprocal square root (`~23-bit` accuracy, overflow/subnormal-safe
/// across `[1e-24, f32::MAX]` by associating `(0.5 * x) * r0` before multiplying by `r0`).
#[inline(always)]
unsafe fn rsqrt_nr1_ps(x: __m256) -> __m256 {
    let r0 = _mm256_rsqrt_ps(x);
    let hx = _mm256_mul_ps(_mm256_set1_ps(0.5_f32), x);
    let hr = _mm256_mul_ps(hx, r0);
    _mm256_mul_ps(r0, _mm256_fnmadd_ps(hr, r0, _mm256_set1_ps(1.5_f32)))
}

#[inline(always)]
unsafe fn rsqrt_nr1_ss(sq: f32) -> f32 {
    let r0 = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(sq)));
    r0 * fma_f32_avx2(-((0.5_f32 * sq) * r0), r0, 1.5_f32)
}

#[inline(always)]
unsafe fn extract_tile_lane_ps<const T: usize>(v: &[__m256; T], idx: usize) -> f32 {
    _mm256_cvtss_f32(_mm256_permutevar8x32_ps(
        *v.get_unchecked(idx >> 3),
        _mm256_set1_epi32((idx & 7) as i32),
    ))
}

/// Select leaving basis column `leave_k` for primal Simplex in AVX2 across `T` tiles.
/// Returns `Some((usize::MAX, 0.0, 0.0, 0.0, 0))` when optimal (`yk >= y_tol`),
/// `Some((leave, inv_d, sq, yk_leave, neg_m))` otherwise, and `None` on non-finite `yk` or degenerate norm.
#[inline(always)]
unsafe fn select_primal_leave_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    use_bland: bool,
    p_dyn: usize,
) -> Option<(usize, f32, f32, f32, u32)> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut yv = [_mm256_setzero_ps(); T];
    for t in 0..T {
        yv[t] = _mm256_load_ps(vtx.yk.as_ptr().add(8 * t));
    }
    let ymax = hmax_abs_finite_tile_avx2::<T, P_FIXED>(&yv, p)?;
    let y_tol = -2e-6_f32 * (1.0 + ymax);
    let v_ytol = _mm256_set1_ps(y_tol);
    let mut neg_cmp = [_mm256_setzero_ps(); T];
    let mut neg_m: u32 = 0;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let mut nc = _mm256_cmp_ps::<_CMP_LT_OQ>(yv[t], v_ytol);
        if nl < 8 {
            nc = _mm256_and_ps(nc, tile_valid_mask_ps(nl));
        }
        neg_cmp[t] = nc;
        let t_mask: u32 = (1u32 << nl) - 1;
        neg_m |= ((_mm256_movemask_ps(nc) as u32) & t_mask) << (8 * t);
    }
    if neg_m == 0 {
        return Some((usize::MAX, 0.0, 0.0, 0.0, 0));
    }
    if !vtx.nrm_valid {
        recompute_nrm_avx2::<T, CAP, P_FIXED>(vtx, p);
    }
    let leave = if use_bland {
        let mut lv = usize::MAX;
        let mut mm = neg_m;
        while mm != 0 {
            let k = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            if lv == usize::MAX || *vtx.basis.get_unchecked(k) < *vtx.basis.get_unchecked(lv) {
                lv = k;
            }
        }
        lv
    } else if (neg_m & (neg_m - 1)) == 0 {
        neg_m.trailing_zeros() as usize
    } else {
        let v_floor = _mm256_set1_ps(1e-24_f32);
        let v_neg1 = _mm256_set1_ps(-1.0_f32);
        let sg = _mm256_set1_ps(-0.0_f32);
        let mut scv = [v_neg1; T];
        let mut nrmv = [_mm256_setzero_ps(); T];
        let mut rsqv = [_mm256_setzero_ps(); T];
        let mut best_v = v_neg1;
        for t in 0..T {
            if ((neg_m >> (8 * t)) & 0xFF) == 0 {
                continue;
            }
            let raw_nv = _mm256_load_ps(vtx.nrm2.as_ptr().add(8 * t));
            nrmv[t] = raw_nv;
            let nv = _mm256_max_ps(v_floor, raw_nv);
            let rsq = rsqrt_nr1_ps(nv);
            rsqv[t] = rsq;
            let neg_y = _mm256_xor_ps(yv[t], sg);
            let s = _mm256_blendv_ps(v_neg1, _mm256_mul_ps(neg_y, rsq), neg_cmp[t]);
            scv[t] = s;
            best_v = _mm256_max_ps(best_v, s);
        }
        let sbest = hmax256_ps(best_v);
        let v_sbest = _mm256_set1_ps(sbest);
        let mut lv = usize::MAX;
        for t in 0..T {
            let tm = (neg_m >> (8 * t)) & 0xFF;
            if tm == 0 {
                continue;
            }
            let bm = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(scv[t], v_sbest)) as u32) & tm;
            if bm != 0 {
                lv = 8 * t + bm.trailing_zeros() as usize;
                break;
            }
        }
        if lv == usize::MAX {
            return None;
        }
        let lt = lv >> 3;
        let idx_v = _mm256_set1_epi32((lv & 7) as i32);
        let sq = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(*nrmv.get_unchecked(lt), idx_v));
        if !(sq > 1e-24_f32) || !sq.is_finite() {
            return None;
        }
        let inv_d = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(*rsqv.get_unchecked(lt), idx_v));
        if !inv_d.is_finite() {
            return None;
        }
        let yk_lv = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(*yv.get_unchecked(lt), idx_v));
        return Some((lv, inv_d, sq, yk_lv, neg_m));
    };
    let lt = leave >> 3;
    let idx_v = _mm256_set1_epi32((leave & 7) as i32);
    let nv = _mm256_load_ps(vtx.nrm2.as_ptr().add(8 * lt));
    let sq = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(nv, idx_v));
    if !(sq > 1e-24_f32) || !sq.is_finite() {
        return None;
    }
    let inv_d = rsqrt_nr1_ss(sq);
    if !inv_d.is_finite() {
        return None;
    }
    let yk_lv = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(*yv.get_unchecked(lt), idx_v));
    Some((leave, inv_d, sq, yk_lv, neg_m))
}

/// Vectorized AVX2 dual-Simplex ratio test across `T` tiles with a branchless single-bit fast path.
#[inline(always)]
pub(crate) unsafe fn select_dual_leave_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    wv: &[__m256; T],
    use_bland: bool,
    p_dyn: usize,
) -> Option<(usize, f32)> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let w_max = hmax_abs_finite_tile_avx2::<T, P_FIXED>(wv, p)?;
    let piv_floor = (1e-5_f32 * w_max).max(1e-6_f32);
    let v_pfloor = _mm256_set1_ps(piv_floor);
    let zero = _mm256_setzero_ps();
    let inf = _mm256_set1_ps(f32::INFINITY);
    let mut rk = [inf; T];
    let mut min_v = inf;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let y_raw = _mm256_load_ps(vtx.yk.as_ptr().add(8 * t));
        let y_fin = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(
            _mm256_sub_ps(y_raw, y_raw),
            zero,
        )) as u32;
        let t_mask: u32 = (1u32 << nl) - 1;
        if (y_fin & t_mask) != t_mask {
            return None;
        }
        let yv = _mm256_max_ps(zero, y_raw);
        let mut r_t = _mm256_blendv_ps(
            inf,
            _mm256_div_ps(yv, wv[t]),
            _mm256_cmp_ps::<_CMP_GT_OQ>(wv[t], v_pfloor),
        );
        if nl < 8 {
            r_t = _mm256_blendv_ps(inf, r_t, tile_valid_mask_ps(nl));
        }
        rk[t] = r_t;
        min_v = _mm256_min_ps(min_v, r_t);
    }
    let best = hmin256_ps(min_v);
    if !best.is_finite() {
        return None;
    }
    let band = _mm256_set1_ps(best + 1e-5_f32 * best.abs() + 1e-12_f32);
    let mut mask: u32 = 0;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let t_mask: u32 = (1u32 << nl) - 1;
        mask |= ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(rk[t], band)) as u32) & t_mask)
            << (8 * t);
    }
    if mask == 0 {
        return None;
    }
    if (mask & (mask - 1)) == 0 {
        return Some((mask.trailing_zeros() as usize, w_max));
    }
    let mut w_buf = [0.0f32; CAP];
    if !use_bland {
        for t in 0..T {
            _mm256_storeu_ps(w_buf.as_mut_ptr().add(8 * t), wv[t]);
        }
    }
    let mut leave = usize::MAX;
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if leave == usize::MAX
            || if use_bland {
                *vtx.basis.get_unchecked(k) < *vtx.basis.get_unchecked(leave)
            } else {
                *w_buf.get_unchecked(k) > *w_buf.get_unchecked(leave)
            }
        {
            leave = k;
        }
    }
    (leave != usize::MAX).then_some((leave, w_max))
}

#[inline(always)]
unsafe fn hsum256_pd(v: __m256d) -> f64 {
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd::<1>(v);
    let s = _mm_add_pd(lo, hi);
    _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)))
}

#[inline(always)]
unsafe fn accum_cone_e_y4<const CAP: usize, const NQ: usize>(
    hoisted: &HoistedBasis64<CAP>,
    ea: &mut [__m256d; NQ],
    eb: &mut [__m256d; NQ],
    ny: __m256d,
    k_base: usize,
    nk: usize,
    off_base: usize,
) {
    macro_rules! fmadd_pair {
        ($i0:expr, $p0:expr, $i1:expr, $p1:expr) => {{
            let c0 = _mm256_permute4x64_pd::<$p0>(ny);
            let c1 = _mm256_permute4x64_pd::<$p1>(ny);
            let a0 = (*hoisted.a_ptrs.get_unchecked(k_base + $i0)).add(off_base);
            let a1 = (*hoisted.a_ptrs.get_unchecked(k_base + $i1)).add(off_base);
            for q in 0..NQ {
                let off = 4 * q;
                ea[q] = _mm256_fmadd_pd(c0, _mm256_loadu_pd(a0.add(off)), ea[q]);
                eb[q] = _mm256_fmadd_pd(c1, _mm256_loadu_pd(a1.add(off)), eb[q]);
            }
        }};
    }
    macro_rules! fmadd_one {
        ($i0:expr, $p0:expr) => {{
            let c0 = _mm256_permute4x64_pd::<$p0>(ny);
            let a0 = (*hoisted.a_ptrs.get_unchecked(k_base + $i0)).add(off_base);
            for q in 0..NQ {
                ea[q] = _mm256_fmadd_pd(c0, _mm256_loadu_pd(a0.add(4 * q)), ea[q]);
            }
        }};
    }
    if nk >= 2 {
        fmadd_pair!(0, 0x00, 1, 0x55);
        if nk >= 4 {
            fmadd_pair!(2, 0xAA, 3, 0xFF);
        } else if nk == 3 {
            fmadd_one!(2, 0xAA);
        }
    } else {
        fmadd_one!(0, 0x00);
    }
}

#[inline(always)]
unsafe fn eval_cone_e_quads_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const NQ: usize,
>(
    hoisted: &HoistedBasis64<CAP>,
    cand_ptr: *const f64,
    y0_t1: __m256d,
    y1_t1: __m256d,
    y_ptr: *const f64,
    off_base: usize,
    p: usize,
) -> [__m256d; NQ] {
    let zero = _mm256_setzero_pd();
    let sg = _mm256_set1_pd(-0.0);
    let mut ea = [zero; NQ];
    let mut eb = [zero; NQ];
    for q in 0..NQ {
        ea[q] = _mm256_loadu_pd(cand_ptr.add(off_base + 4 * q));
    }
    if T == 1 && P_FIXED > 0 {
        accum_cone_e_y4::<CAP, NQ>(
            hoisted,
            &mut ea,
            &mut eb,
            _mm256_xor_pd(y0_t1, sg),
            0,
            P_FIXED.min(4),
            off_base,
        );
        if P_FIXED > 4 {
            accum_cone_e_y4::<CAP, NQ>(
                hoisted,
                &mut ea,
                &mut eb,
                _mm256_xor_pd(y1_t1, sg),
                4,
                P_FIXED - 4,
                off_base,
            );
        }
    } else {
        let nq_y = (p + 3) >> 2;
        for qy in 0..nq_y {
            let k_base = 4 * qy;
            let nk = (p - k_base).min(4);
            let ny = _mm256_xor_pd(_mm256_loadu_pd(y_ptr.add(k_base)), sg);
            accum_cone_e_y4::<CAP, NQ>(hoisted, &mut ea, &mut eb, ny, k_base, nk, off_base);
        }
    }
    for q in 0..NQ {
        let off = off_base + 4 * q;
        let mut eq = _mm256_add_pd(ea[q], eb[q]);
        let nl = p.saturating_sub(off).min(4);
        if nl < 4 {
            eq = mask_tail_pd4::<T, P_FIXED>(eq, zero, nl);
        }
        ea[q] = eq;
    }
    ea
}

#[inline(always)]
unsafe fn finalize_cone_bound_4vec(
    e_abs_v: __m256d,
    e_bnd_v: __m256d,
    sum_yb_v: __m256d,
    abs_yb_v: __m256d,
    sy_v: __m256d,
    b_dom: f64,
    sym_box: bool,
) -> (f64, f64, f64, f64, f64) {
    let h01 = _mm256_hadd_pd(e_abs_v, if sym_box { sy_v } else { e_bnd_v });
    let h23 = _mm256_hadd_pd(sum_yb_v, abs_yb_v);
    let sums4 = _mm256_add_pd(
        _mm256_permute2f128_pd::<0x20>(h01, h23),
        _mm256_permute2f128_pd::<0x31>(h01, h23),
    );
    let s_lo = _mm256_castpd256_pd128(sums4);
    let s_hi = _mm256_extractf128_pd::<1>(sums4);
    let e_l1 = _mm_cvtsd_f64(s_lo);
    let second = _mm_cvtsd_f64(_mm_unpackhi_pd(s_lo, s_lo));
    let sum_yb = _mm_cvtsd_f64(s_hi);
    let abs_yb = _mm_cvtsd_f64(_mm_unpackhi_pd(s_hi, s_hi));
    if sym_box {
        (e_l1, b_dom * e_l1, sum_yb, abs_yb, second)
    } else {
        (e_l1, second, sum_yb, abs_yb, hsum256_pd(sy_v))
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_cone_bound_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const CHECK_LU_SKIP: bool,
>(
    hoisted: &HoistedBasis64<CAP>,
    a_cand64: &[f64],
    b_cand64: f64,
    err_cand64: f64,
    cert_lb: &[f64; CAP],
    cert_ub: &[f64; CAP],
    b_dom: f64,
    sym_box: bool,
    zero_in_box: bool,
    max_row_err: f64,
    had_clamped_neg: bool,
    y0_t1: __m256d,
    y1_t1: __m256d,
    y64: &[f64; CAP],
    sum_yb_v: __m256d,
    abs_yb_v: __m256d,
    sy_v: __m256d,
    e64_out: &mut [f64; CAP],
    p_dyn: usize,
    strict_lt: bool,
) -> (bool, f64, f64, bool) {
    let p = eff_p::<P_FIXED>(p_dyn);
    debug_assert!(b_dom.is_finite());
    if sym_box {
        #[cfg(debug_assertions)]
        for j in 0..p {
            debug_assert_eq!(cert_lb[j], -b_dom);
            debug_assert_eq!(cert_ub[j], b_dom);
        }
    }
    // 3-cycle zero-matvec early exit using already-accumulated `sum_yb_v` (0 extra loads).
    if (T >= 2 || had_clamped_neg)
        && (!CHECK_LU_SKIP || had_clamped_neg)
        && (sym_box || zero_in_box)
    {
        let pre_diff = hsum256_pd(sum_yb_v) - b_cand64;
        if !pre_diff.is_finite() || pre_diff + err_cand64 >= 0.0 {
            return (false, f64::INFINITY, pre_diff, false);
        }
    }

    let zero = _mm256_setzero_pd();
    let sg = _mm256_set1_pd(-0.0);
    let y_ptr = y64.as_ptr();
    let cand_ptr = a_cand64.as_ptr();
    let e_out = e64_out.as_mut_ptr();
    let nq = (p + 3) >> 2;
    let mut e_abs_v = zero;
    let mut e_bnd_v = zero;

    let mut eq_reg = [zero; 4];
    macro_rules! eval_fixed_nq {
        ($nq_c:expr, $p_arg:expr) => {{
            let e = eval_cone_e_quads_avx2::<T, CAP, P_FIXED, $nq_c>(
                hoisted, cand_ptr, y0_t1, y1_t1, y_ptr, 0, $p_arg,
            );
            for q in 0..$nq_c {
                eq_reg[q] = e[q];
                e_abs_v = _mm256_add_pd(e_abs_v, _mm256_andnot_pd(sg, e[q]));
            }
            if !sym_box {
                let ub_ptr = cert_ub.as_ptr();
                let lb_ptr = cert_lb.as_ptr();
                for q in 0..$nq_c {
                    let off = 4 * q;
                    let e_bnd_q = _mm256_max_pd(
                        _mm256_mul_pd(e[q], _mm256_loadu_pd(ub_ptr.add(off))),
                        _mm256_mul_pd(e[q], _mm256_loadu_pd(lb_ptr.add(off))),
                    );
                    e_bnd_v = _mm256_add_pd(e_bnd_v, e_bnd_q);
                }
            }
        }};
    }
    let store_deferred = (T == 1 && P_FIXED > 0) || T == 2;
    if T == 1 && P_FIXED > 0 {
        if P_FIXED <= 4 {
            eval_fixed_nq!(1, P_FIXED);
        } else {
            eval_fixed_nq!(2, P_FIXED);
        }
    } else if T == 2 {
        if p <= 12 {
            eval_fixed_nq!(3, p);
        } else {
            eval_fixed_nq!(4, p);
        }
    } else {
        for q4 in 0..nq {
            let off = 4 * q4;
            let eq = eval_cone_e_quads_avx2::<T, CAP, P_FIXED, 1>(
                hoisted, cand_ptr, y0_t1, y1_t1, y_ptr, off, p,
            )[0];
            _mm256_storeu_pd(e_out.add(off), eq);
            e_abs_v = _mm256_add_pd(e_abs_v, _mm256_andnot_pd(sg, eq));
        }
        if !sym_box {
            let ub_ptr = cert_ub.as_ptr();
            let lb_ptr = cert_lb.as_ptr();
            for q4 in 0..nq {
                let off = 4 * q4;
                let eq = _mm256_loadu_pd(e_out.add(off));
                let e_bnd_q = _mm256_max_pd(
                    _mm256_mul_pd(eq, _mm256_loadu_pd(ub_ptr.add(off))),
                    _mm256_mul_pd(eq, _mm256_loadu_pd(lb_ptr.add(off))),
                );
                e_bnd_v = _mm256_add_pd(e_bnd_v, e_bnd_q);
            }
        }
    }

    let (e_l1, e_dir_ub, sum_yb, abs_yb, sy) =
        finalize_cone_bound_4vec(e_abs_v, e_bnd_v, sum_yb_v, abs_yb_v, sy_v, b_dom, sym_box);
    let diff = sum_yb - b_cand64;
    let gamma = ((p + 6) as f64) * f64::EPSILON;
    let g_abs_bound = (1.0 + sy) * (p as f64);
    let eps = gamma
        * (sum_yb.abs()
            + abs_yb
            + b_cand64.abs()
            + b_dom * (e_l1 + g_abs_bound)
            + err_cand64
            + 1.0);
    let ub = diff + e_dir_ub + err_cand64 + eps;
    let ok = ub.is_finite() && if strict_lt { ub < 0.0 } else { ub <= 0.0 };
    let skip_lu = if CHECK_LU_SKIP && !ok && !had_clamped_neg && max_row_err.is_finite() {
        diff - sy * max_row_err - b_dom * e_l1 - err_cand64 - eps > 0.0
    } else {
        false
    };
    if store_deferred && !ok && !skip_lu {
        for q in 0..nq {
            _mm256_storeu_pd(e_out.add(4 * q), eq_reg[q]);
        }
    }
    (ok, e_l1, diff, skip_lu)
}

#[inline(always)]
unsafe fn hmax256_pd(v: __m256d) -> f64 {
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd::<1>(v);
    let m = _mm_max_pd(lo, hi);
    _mm_cvtsd_f64(_mm_max_sd(m, _mm_unpackhi_pd(m, m)))
}

#[inline(always)]
unsafe fn hmin256_pd(v: __m256d) -> f64 {
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd::<1>(v);
    let m = _mm_min_pd(lo, hi);
    _mm_cvtsd_f64(_mm_min_sd(m, _mm_unpackhi_pd(m, m)))
}

#[cold]
#[inline(never)]
unsafe fn recompute_dedup_stats(dst: &DedupDst, m_final: usize) -> DedupStats {
    let mut s = DedupStats::new();
    for r in 0..m_final {
        s.push(
            *dst.sl.add(r),
            *dst.b.add(r),
            *dst.err.add(r),
            *dst.dside.add(r),
            *dst.tdom.add(r),
        );
    }
    s
}

#[inline(always)]
unsafe fn push_copy_node_raw(
    copy_nodes: &mut Vec<(RowKind, u32)>,
    head_ptr: *mut u32,
    tail_ptr: *mut u32,
    row_idx: usize,
    kind: RowKind,
) {
    let node = copy_nodes.len() as u32;
    copy_nodes.push((kind, u32::MAX));
    let t = *tail_ptr.add(row_idx);
    if t == u32::MAX {
        *head_ptr.add(row_idx) = node;
    } else {
        copy_nodes.get_unchecked_mut(t as usize).1 = node;
    }
    *tail_ptr.add(row_idx) = node;
}

#[inline(always)]
unsafe fn is_canonical_box_row<const P_FIXED: usize>(
    row: *const f64,
    dim: usize,
    sgn: i8,
    p_dyn: usize,
) -> bool {
    let p = eff_p::<P_FIXED>(p_dyn);
    if (*row.add(dim) - (sgn as f64)).abs() > 1e-12 {
        return false;
    }
    for j in 0..p {
        if j != dim && (*row.add(j)).abs() > 1e-12 {
            return false;
        }
    }
    true
}

#[inline(always)]
unsafe fn read_finite_pos_err(err_ptr: Option<*const f64>, idx: usize) -> f64 {
    match err_ptr {
        Some(ep) => {
            let ev = *ep.add(idx);
            if ev.is_finite() && ev > 0.0 {
                ev
            } else {
                0.0
            }
        }
        None => 0.0,
    }
}

#[inline(always)]
unsafe fn is_pruned_far_box<const P_FIXED: usize>(
    kind: RowKind,
    bi: f64,
    row_ptr: *const f64,
    far_box_mask: u64,
    p_dyn: usize,
) -> bool {
    let p = eff_p::<P_FIXED>(p_dyn);
    if let RowKind::DomainBox(dim_u16, sgn) = kind {
        let dim = dim_u16 as usize;
        let side = 2 * dim + usize::from(sgn <= 0);
        dim < p
            && (far_box_mask & (1u64 << side)) != 0
            && bi >= 1.0 - 1e-12
            && is_canonical_box_row::<P_FIXED>(row_ptr, dim, sgn, p)
    } else {
        false
    }
}

#[inline(always)]
fn eval_box_prune_guard(
    a_l1: f64,
    a_hat_inf: f64,
    ub_box: f64,
    bi: f64,
    err_i: f64,
    max_box_err: f64,
    copy_tol: f64,
) -> bool {
    let err_guard = err_i + a_l1.max(1.0) * max_box_err + 8.0e-16 * (a_l1 + bi.abs() + 1.0);
    let axis_pad = if a_hat_inf >= 1.0 - 1e-12 {
        copy_tol
    } else {
        0.0
    };
    ub_box + axis_pad + err_guard <= bi
}

#[inline(always)]
unsafe fn hoist_v8_ps<const T: usize, const P_FIXED: usize>(v: *const f32) -> [__m256; 8] {
    let mut out = [_mm256_setzero_ps(); 8];
    if T == 1 && P_FIXED > 0 {
        for j in 0..P_FIXED {
            out[j] = _mm256_set1_ps(*v.add(j));
        }
    }
    out
}

#[inline(always)]
pub(crate) unsafe fn soa_dot16_f32_avx2<const T: usize, const P_FIXED: usize>(
    a_ptr: *const f32,
    stride: usize,
    base: usize,
    v: *const f32,
    v_t1: &[__m256; 8],
    p_dyn: usize,
) -> (__m256, __m256) {
    let p = eff_p::<P_FIXED>(p_dyn);
    if T == 1 && P_FIXED > 0 {
        let v0 = *v_t1.get_unchecked(0);
        let mut d0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base)), v0);
        let mut d1 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base + 8)), v0);
        for j in 1..P_FIXED {
            let vj = *v_t1.get_unchecked(j);
            let q = a_ptr.add(j * stride + base);
            d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q), vj, d0);
            d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(8)), vj, d1);
        }
        return (d0, d1);
    }
    let v0 = _mm256_set1_ps(*v);
    let mut a0_0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base)), v0);
    let mut a0_1 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base + 8)), v0);
    if p < 2 {
        return (a0_0, a0_1);
    }
    let v1 = _mm256_set1_ps(*v.add(1));
    let p1 = a_ptr.add(stride + base);
    let mut a1_0 = _mm256_mul_ps(_mm256_loadu_ps(p1), v1);
    let mut a1_1 = _mm256_mul_ps(_mm256_loadu_ps(p1.add(8)), v1);
    let mut j = 2usize;
    while j + 1 < p {
        let vj0 = _mm256_set1_ps(*v.add(j));
        let vj1 = _mm256_set1_ps(*v.add(j + 1));
        let q0 = a_ptr.add(j * stride + base);
        let q1 = a_ptr.add((j + 1) * stride + base);
        a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0), vj0, a0_0);
        a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(8)), vj0, a0_1);
        a1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q1), vj1, a1_0);
        a1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(8)), vj1, a1_1);
        j += 2;
    }
    if j < p {
        let vj0 = _mm256_set1_ps(*v.add(j));
        let q0 = a_ptr.add(j * stride + base);
        a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0), vj0, a0_0);
        a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(8)), vj0, a0_1);
    }
    (_mm256_add_ps(a0_0, a1_0), _mm256_add_ps(a0_1, a1_1))
}

#[inline(always)]
unsafe fn soa_dot_nb_f32_avx2<const CAP: usize, const P_FIXED: usize, const NB: usize>(
    kc_ptr: *const f32,
    ks: usize,
    v: &[f32; CAP],
    p_dyn: usize,
) -> [__m256; NB] {
    let p = eff_p::<P_FIXED>(p_dyn);
    let zero = _mm256_setzero_ps();
    let mut out = [zero; NB];
    if NB == 1 {
        let dummy = [zero; 8];
        *out.get_unchecked_mut(0) =
            soa_dot8_f32_avx2::<0, P_FIXED>(kc_ptr, ks, 0, v.as_ptr(), &dummy, p);
    } else if NB == 2 {
        let dummy = [zero; 8];
        let (a0, a1) = soa_dot16_f32_avx2::<0, P_FIXED>(kc_ptr, ks, 0, v.as_ptr(), &dummy, p);
        *out.get_unchecked_mut(0) = a0;
        *out.get_unchecked_mut(1) = a1;
    } else {
        let v0 = _mm256_set1_ps(*v.get_unchecked(0));
        for b in 0..NB {
            out[b] = _mm256_mul_ps(_mm256_loadu_ps(kc_ptr.add(b * 8)), v0);
        }
        for j in 1..p {
            let vj = _mm256_set1_ps(*v.get_unchecked(j));
            let ptr = kc_ptr.add(j * ks);
            for b in 0..NB {
                out[b] = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(b * 8)), vj, out[b]);
            }
        }
    }
    out
}

#[inline(always)]
pub(crate) unsafe fn soa_dot8_f32_avx2<const T: usize, const P_FIXED: usize>(
    a_ptr: *const f32,
    stride: usize,
    base: usize,
    v: *const f32,
    v_t1: &[__m256; 8],
    p_dyn: usize,
) -> __m256 {
    let p = eff_p::<P_FIXED>(p_dyn);
    macro_rules! load_v {
        ($j:expr) => {
            if T == 1 && P_FIXED > 0 {
                *v_t1.get_unchecked($j)
            } else {
                _mm256_set1_ps(*v.add($j))
            }
        };
    }
    let mut d0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base)), load_v!(0));
    if p < 2 {
        return d0;
    }
    let mut d1 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(stride + base)), load_v!(1));
    let mut j = 2usize;
    while j + 1 < p {
        d0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add(j * stride + base)),
            load_v!(j),
            d0,
        );
        d1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add((j + 1) * stride + base)),
            load_v!(j + 1),
            d1,
        );
        j += 2;
    }
    if j < p {
        d0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add(j * stride + base)),
            load_v!(j),
            d0,
        );
    }
    _mm256_add_ps(d0, d1)
}

#[inline(always)]
unsafe fn soa_dot16_dual_f32_avx2<const P_FIXED: usize>(
    a_ptr: *const f32,
    stride: usize,
    base: usize,
    x: *const f32,
    d: *const f32,
    p_dyn: usize,
) -> (__m256, __m256, __m256, __m256) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let x0 = _mm256_set1_ps(*x);
    let d0 = _mm256_set1_ps(*d);
    let c0 = _mm256_loadu_ps(a_ptr.add(base));
    let c1 = _mm256_loadu_ps(a_ptr.add(base + 8));
    let mut ax0 = _mm256_mul_ps(c0, x0);
    let mut ad0 = _mm256_mul_ps(c0, d0);
    let mut ax1 = _mm256_mul_ps(c1, x0);
    let mut ad1 = _mm256_mul_ps(c1, d0);
    for j in 1..p {
        let xj = _mm256_set1_ps(*x.add(j));
        let dj = _mm256_set1_ps(*d.add(j));
        let ptr = a_ptr.add(j * stride + base);
        let a0 = _mm256_loadu_ps(ptr);
        let a1 = _mm256_loadu_ps(ptr.add(8));
        ax0 = _mm256_fmadd_ps(a0, xj, ax0);
        ad0 = _mm256_fmadd_ps(a0, dj, ad0);
        ax1 = _mm256_fmadd_ps(a1, xj, ax1);
        ad1 = _mm256_fmadd_ps(a1, dj, ad1);
    }
    (ax0, ax1, ad0, ad1)
}

#[inline(always)]
unsafe fn soa_dot8_dual_f32_avx2<const P_FIXED: usize>(
    a_ptr: *const f32,
    stride: usize,
    base: usize,
    x: *const f32,
    d: *const f32,
    p_dyn: usize,
) -> (__m256, __m256) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let c0 = _mm256_loadu_ps(a_ptr.add(base));
    let mut ax = _mm256_mul_ps(c0, _mm256_set1_ps(*x));
    let mut ad = _mm256_mul_ps(c0, _mm256_set1_ps(*d));
    for j in 1..p {
        let cj = _mm256_loadu_ps(a_ptr.add(j * stride + base));
        ax = _mm256_fmadd_ps(cj, _mm256_set1_ps(*x.add(j)), ax);
        ad = _mm256_fmadd_ps(cj, _mm256_set1_ps(*d.add(j)), ad);
    }
    (ax, ad)
}

#[inline(always)]
unsafe fn inv_s32_8_avx2(s_vec: __m256, zeros: __m256, ones: __m256, infs: __m256) -> __m256 {
    let valid_m = _mm256_and_ps(
        _mm256_cmp_ps::<_CMP_GT_OQ>(s_vec, zeros),
        _mm256_cmp_ps::<_CMP_LT_OQ>(s_vec, infs),
    );
    _mm256_and_ps(
        valid_m,
        _mm256_div_ps(ones, _mm256_blendv_ps(ones, s_vec, valid_m)),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_domain_box_range<const P_FIXED: usize>(
    start: usize,
    end: usize,
    a_ptr: *const f64,
    b_ptr: *const f64,
    k_ptr: *const RowKind,
    err_ptr: Option<*const f64>,
    box_mask: &mut u64,
    max_box_err: &mut f64,
    max_tilt: &mut f64,
    p_dyn: usize,
) -> bool {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut exact_all = true;
    for i in start..end {
        if let RowKind::DomainBox(dim_u16, sgn) = *k_ptr.add(i) {
            let dim = dim_u16 as usize;
            let bi = *b_ptr.add(i);
            if dim < p && bi <= 1.0 + 1e-12 {
                let row = a_ptr.add(i * p);
                let sgn_f = sgn as f64;
                let mut exact_row = bi == 1.0 && *row.add(dim) == sgn_f;
                if exact_row {
                    for j in 0..p {
                        if j != dim && *row.add(j) != 0.0 {
                            exact_row = false;
                            break;
                        }
                    }
                }
                if exact_row || is_canonical_box_row::<P_FIXED>(row, dim, sgn, p) {
                    if !exact_row {
                        exact_all = false;
                        let mut tilt = (1.0 - sgn_f * (*row.add(dim))).max(0.0);
                        for j in 0..p {
                            if j != dim {
                                tilt += (*row.add(j)).abs();
                            }
                        }
                        if !tilt.is_finite() || tilt > *max_tilt {
                            *max_tilt = tilt;
                        }
                    }
                    *box_mask |= 1u64 << (2 * dim + usize::from(sgn <= 0));
                    let total_err = read_finite_pos_err(err_ptr, i) + (bi - 1.0).max(0.0);
                    if total_err > *max_box_err {
                        *max_box_err = total_err;
                    }
                    continue;
                }
            }
        }
        exact_all = false;
    }
    exact_all
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn try_claim_dom_box_side<const P_FIXED: usize>(
    kind: RowKind,
    copy_head: u32,
    copy_nodes: &[(RowKind, u32)],
    b_hat: f64,
    row_ptr: *const f64,
    a_l1: f64,
    claimed_sides: &mut u64,
    p_dyn: usize,
) -> u8 {
    let p = eff_p::<P_FIXED>(p_dyn);
    if let Some((dim, sgn)) = find_dom_box_kind(kind, copy_head, copy_nodes) {
        let side = 2 * dim + usize::from(sgn <= 0);
        if dim < p
            && side < 2 * p
            && (*claimed_sides & (1u64 << side)) == 0
            && (1.0 - 1e-9..=1.0 + 1e-12).contains(&b_hat)
            && (*row_ptr.add(dim) - (sgn as f64)).abs() <= 1e-12
            && a_l1 <= 1.0 + 1e-12
        {
            *claimed_sides |= 1u64 << side;
            return side as u8;
        }
    }
    u8::MAX
}

#[inline(always)]
unsafe fn transpose_4x4_pd(
    r0: __m256d,
    r1: __m256d,
    r2: __m256d,
    r3: __m256d,
) -> (__m256d, __m256d, __m256d, __m256d) {
    let t0 = _mm256_unpacklo_pd(r0, r1);
    let t1 = _mm256_unpackhi_pd(r0, r1);
    let t2 = _mm256_unpacklo_pd(r2, r3);
    let t3 = _mm256_unpackhi_pd(r2, r3);
    let c0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
    let c1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
    let c2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
    let c3 = _mm256_permute2f128_pd::<0x31>(t1, t3);
    (c0, c1, c2, c3)
}

#[inline(always)]
unsafe fn finalize_slack_avx2<const P_FIXED: usize>(
    sl_raw: f64,
    b_hat: f64,
    unit_ptr: *const f64,
    th_ptr: *const f64,
    p_dyn: usize,
) -> f64 {
    if sl_raw.abs() <= 1e-9 * (b_hat.abs() + 1.0) {
        b_hat - neumaier_dot_avx2::<P_FIXED>(unit_ptr, th_ptr, p_dyn)
    } else {
        sl_raw
    }
}

struct DedupDst {
    a: *mut f64,
    b: *mut f64,
    err: *mut f64,
    l1: *mut f64,
    orig: *mut usize,
    kind: *mut RowKind,
    tdom: *mut bool,
    dside: *mut u8,
    chead: *mut u32,
    ctail: *mut u32,
    hnext: *mut u32,
    state: *mut RowState,
    sl: *mut f64,
    a32: *mut f32,
    col_stride: usize,
    buckets: *mut u32,
}

struct DedupStats {
    min_s_64: f64,
    max_s_64: f64,
    any_dom_poly: bool,
    max_b_abs: f64,
    max_row_err: f64,
    dirty: bool,
}

impl DedupStats {
    #[inline(always)]
    fn new() -> Self {
        Self {
            min_s_64: f64::INFINITY,
            max_s_64: 0.0,
            any_dom_poly: false,
            max_b_abs: 0.0,
            max_row_err: 0.0,
            dirty: false,
        }
    }

    #[inline(always)]
    fn push(&mut self, s: f64, b_hat: f64, err: f64, dside: u8, tdom: bool) {
        if !s.is_finite() {
            self.min_s_64 = f64::NEG_INFINITY;
        } else {
            if s < self.min_s_64 {
                self.min_s_64 = s;
            }
            if s > self.max_s_64 {
                self.max_s_64 = s;
            }
        }
        if dside == u8::MAX && tdom {
            self.any_dom_poly = true;
        }
        let ba = b_hat.abs();
        if !ba.is_finite() {
            self.max_b_abs = f64::INFINITY;
        } else if ba > self.max_b_abs {
            self.max_b_abs = ba;
        }
        if !err.is_finite() {
            self.max_row_err = f64::INFINITY;
        } else if err > self.max_row_err {
            self.max_row_err = err;
        }
    }
}

struct DedupAcc<'a> {
    dst: DedupDst,
    copy_nodes: &'a mut Vec<(RowKind, u32)>,
    order: &'a mut Vec<usize>,
    m_cur: usize,
    any_marked_red: bool,
    dom_box_dirty: bool,
    claimed_sides: u64,
    stats: DedupStats,
    th_ptr: *const f64,
    has_unit_box: bool,
    dom_box_b: f64,
    copy_tol: f64,
}

/// Inline dedup row insert/merge (`P_FIXED`-specialized; zero 23-arg ABI spill).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dedup_insert_row_avx2<const P_FIXED: usize>(
    acc: &mut DedupAcc<'_>,
    i: usize,
    unit_ptr: *const f64,
    kind: RowKind,
    is_dom: bool,
    b_hat: f64,
    err_i: f64,
    a_l1: f64,
    sig: f64,
    sl_raw: f64,
    p_dyn: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let dst = &acc.dst;
    let (probes, n_pr) = hash_probes_from_sig(sig);
    let bkt = probes[0];
    let u0 = *unit_ptr;
    let mut merged = false;

    'probe: for pi in 0..n_pr {
        let pb = probes[pi];
        let mut cur_idx = *dst.buckets.add(pb);
        while cur_idx != u32::MAX {
            let ex = cur_idx as usize;
            let next_idx = *dst.hnext.add(ex);
            if *dst.state.add(ex) != RowState::Redundant {
                let a_ex = dst.a.add(ex * p);
                if (*a_ex - u0).abs() <= 1e-12 {
                    let mut di = 0.0f64;
                    let mut d_l1 = 0.0f64;
                    for j in 0..p {
                        let d = (*a_ex.add(j) - *unit_ptr.add(j)).abs();
                        if d > di {
                            di = d;
                        }
                        d_l1 += d;
                    }
                    if d_l1.is_finite() && di <= 1e-12 {
                        let b_ex = *dst.b.add(ex);
                        let err_ex = *dst.err.add(ex);
                        let db = b_hat - b_ex;
                        let row_err_sum = err_ex + err_i;
                        if db.abs() <= acc.copy_tol + row_err_sum {
                            if is_dom {
                                *dst.tdom.add(ex) = true;
                                if *dst.dside.add(ex) == u8::MAX {
                                    acc.stats.any_dom_poly = true;
                                }
                            }
                            let new_err = err_ex.max(err_i);
                            *dst.err.add(ex) = new_err;
                            if !new_err.is_finite() {
                                acc.stats.max_row_err = f64::INFINITY;
                            } else if new_err > acc.stats.max_row_err {
                                acc.stats.max_row_err = new_err;
                            }
                            if db < 0.0 {
                                acc.stats.dirty = true;
                                let prev_kind = *dst.kind.add(ex);
                                if matches!(prev_kind, RowKind::DomainBox(..))
                                    || matches!(kind, RowKind::DomainBox(..))
                                {
                                    acc.dom_box_dirty = true;
                                }
                                push_copy_node_raw(
                                    acc.copy_nodes,
                                    dst.chead,
                                    dst.ctail,
                                    ex,
                                    prev_kind,
                                );
                                *dst.orig.add(ex) = i;
                                *dst.kind.add(ex) = kind;
                                core::ptr::copy_nonoverlapping(unit_ptr, a_ex, p);
                                *dst.b.add(ex) = b_hat;
                                *dst.l1.add(ex) = a_l1;
                                for j in 0..p {
                                    *dst.a32.add(j * dst.col_stride + ex) =
                                        (*unit_ptr.add(j)) as f32;
                                }
                                *dst.sl.add(ex) = finalize_slack_avx2::<P_FIXED>(
                                    sl_raw, b_hat, unit_ptr, acc.th_ptr, p,
                                );
                            } else {
                                if matches!(kind, RowKind::DomainBox(..)) {
                                    acc.dom_box_dirty = true;
                                }
                                push_copy_node_raw(acc.copy_nodes, dst.chead, dst.ctail, ex, kind);
                            }
                            merged = true;
                            break 'probe;
                        }
                        let err_guard = row_err_sum
                            + 8.0e-16 * (b_ex.abs() + b_hat.abs() + acc.dom_box_b * d_l1 + 1.0);
                        if db > 0.0 && b_ex + acc.dom_box_b * d_l1 + err_guard <= b_hat {
                            merged = true;
                            break 'probe;
                        }
                        if db <= 0.0 && b_hat + acc.dom_box_b * d_l1 + err_guard <= b_ex {
                            *dst.state.add(ex) = RowState::Redundant;
                            acc.any_marked_red = true;
                        }
                    }
                }
            }
            cur_idx = next_idx;
        }
    }

    if !merged {
        let idx = acc.m_cur;
        core::ptr::copy_nonoverlapping(unit_ptr, dst.a.add(idx * p), p);
        *dst.b.add(idx) = b_hat;
        *dst.err.add(idx) = err_i;
        *dst.l1.add(idx) = a_l1;
        *dst.orig.add(idx) = i;
        *dst.kind.add(idx) = kind;
        *dst.tdom.add(idx) = is_dom;
        *dst.chead.add(idx) = u32::MAX;
        *dst.ctail.add(idx) = u32::MAX;
        *dst.state.add(idx) = RowState::Unknown;

        let dside_val = if acc.has_unit_box {
            try_claim_dom_box_side::<P_FIXED>(
                kind,
                u32::MAX,
                acc.copy_nodes,
                b_hat,
                unit_ptr,
                a_l1,
                &mut acc.claimed_sides,
                p,
            )
        } else {
            u8::MAX
        };
        *dst.dside.add(idx) = dside_val;

        for j in 0..p {
            *dst.a32.add(j * dst.col_stride + idx) = (*unit_ptr.add(j)) as f32;
        }
        let sl_fin = finalize_slack_avx2::<P_FIXED>(sl_raw, b_hat, unit_ptr, acc.th_ptr, p);
        *dst.sl.add(idx) = sl_fin;
        acc.stats.push(sl_fin, b_hat, err_i, dside_val, is_dom);

        let prev_head = *dst.buckets.add(bkt);
        if prev_head == u32::MAX {
            acc.order.push(bkt);
        }
        *dst.hnext.add(idx) = prev_head;
        *dst.buckets.add(bkt) = idx as u32;
        acc.m_cur = idx + 1;
    }
}

/// Inline scalar tail (0..3 rows) for [`dedup_box_slack_avx2`] (single callsite).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dedup_tail_rows_avx2<const P_FIXED: usize>(
    acc: &mut DedupAcc<'_>,
    start: usize,
    poly_end: usize,
    total_a: usize,
    a_ptr: *const f64,
    b_ptr: *const f64,
    k_ptr: *const RowKind,
    err_ptr: Option<*const f64>,
    pre_red_ptr: Option<*const bool>,
    pre_sl_ptr: Option<*const f64>,
    lb_ptr: *const f64,
    ub_ptr: *const f64,
    far_box_mask: u64,
    has_k_box: bool,
    max_box_err: f64,
    p_dyn: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let abs_m = _mm256_set1_pd(-0.0);
    let v_zero = _mm256_setzero_pd();
    let nq = (p + 3) >> 2;
    let need = nq * 4;
    for i in start..poly_end {
        let kind = *k_ptr.add(i);
        let is_dom = kind.is_domain_boundary();
        if let Some(prp) = pre_red_ptr {
            if *prp.add(i) && !is_dom {
                continue;
            }
        }
        let bi = *b_ptr.add(i);
        let row_off = i * p;
        if has_k_box && is_pruned_far_box::<P_FIXED>(kind, bi, a_ptr.add(row_off), far_box_mask, p)
        {
            continue;
        }
        let mut row_tmp = [0.0f64; crate::minrep::MAX_P_F32];
        let r_base = if row_off + need <= total_a {
            a_ptr.add(row_off)
        } else {
            core::ptr::copy_nonoverlapping(a_ptr.add(row_off), row_tmp.as_mut_ptr(), p);
            row_tmp.as_ptr()
        };
        let mut l1_v = v_zero;
        let mut inf_v = v_zero;
        let mut ub_v = v_zero;
        let mut sig_v = v_zero;
        let mut dot_v = v_zero;
        #[cfg(debug_assertions)]
        let mut sq_v = v_zero;
        for q4 in 0..nq {
            let off = 4 * q4;
            let nl = (p - off).min(4);
            let mut rq = _mm256_loadu_pd(r_base.add(off));
            if nl < 4 {
                rq = _mm256_and_pd(rq, pd_mask4(nl));
            }
            let aq = _mm256_andnot_pd(abs_m, rq);
            l1_v = _mm256_add_pd(l1_v, aq);
            inf_v = _mm256_max_pd(inf_v, aq);
            sig_v = _mm256_fmadd_pd(rq, _mm256_loadu_pd(HASH_WEIGHTS.as_ptr().add(off)), sig_v);
            if pre_sl_ptr.is_none() {
                dot_v = _mm256_fmadd_pd(rq, _mm256_loadu_pd(acc.th_ptr.add(off)), dot_v);
            }
            if has_k_box {
                ub_v = _mm256_add_pd(
                    ub_v,
                    _mm256_max_pd(
                        _mm256_mul_pd(rq, _mm256_loadu_pd(ub_ptr.add(off))),
                        _mm256_mul_pd(rq, _mm256_loadu_pd(lb_ptr.add(off))),
                    ),
                );
            }
            #[cfg(debug_assertions)]
            {
                sq_v = _mm256_fmadd_pd(rq, rq, sq_v);
            }
        }
        let a_l1 = hsum256_pd(l1_v);
        let a_hat_inf = hmax256_pd(inf_v);
        if !a_l1.is_finite() || !a_hat_inf.is_finite() || a_hat_inf <= 1e-12 || !bi.is_finite() {
            continue;
        }
        #[cfg(debug_assertions)]
        {
            let nrm2 = hsum256_pd(sq_v);
            debug_assert!(
                (nrm2 - 1.0).abs() <= 1e-10,
                "dedup_box_slack_avx2 requires unit-norm rows, got nrm2={nrm2}"
            );
        }
        let err_i = read_finite_pos_err(err_ptr, i);
        if acc.has_unit_box && !is_dom {
            let ub_box = if has_k_box { hsum256_pd(ub_v) } else { a_l1 };
            if eval_box_prune_guard(
                a_l1,
                a_hat_inf,
                ub_box,
                bi,
                err_i,
                max_box_err,
                acc.copy_tol,
            ) {
                continue;
            }
        }
        let sl_raw = match pre_sl_ptr {
            Some(psp) => *psp.add(i),
            None => bi - hsum256_pd(dot_v),
        };
        dedup_insert_row_avx2::<P_FIXED>(
            acc,
            i,
            a_ptr.add(row_off),
            kind,
            is_dom,
            bi,
            err_i,
            a_l1,
            hsum256_pd(sig_v),
            sl_raw,
            p,
        );
    }
}

/// Inline exact unit-box tail ingest for [`dedup_box_slack_avx2`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dedup_exact_unit_tail_avx2<const P_FIXED: usize>(
    acc: &mut DedupAcc<'_>,
    tail_start: usize,
    q: usize,
    k_ptr: *const RowKind,
    err_ptr: Option<*const f64>,
    far_box_mask: u64,
    has_k_box: bool,
    p_dyn: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let tail_m0 = acc.m_cur;
    let max_tail = q - tail_start;
    debug_assert!(tail_m0 + max_tail <= acc.dst.col_stride);
    for j in 0..p {
        core::ptr::write_bytes(
            acc.dst.a32.add(j * acc.dst.col_stride + tail_m0),
            0,
            max_tail,
        );
    }
    for ti in tail_start..q {
        let kind = *k_ptr.add(ti);
        let RowKind::DomainBox(dim_u16, sgn) = kind else {
            continue;
        };
        let dim = dim_u16 as usize;
        let is_pos = sgn > 0;
        let side = 2 * dim + usize::from(!is_pos);
        if has_k_box && (far_box_mask & (1u64 << side)) != 0 {
            continue;
        }
        let err_i = read_finite_pos_err(err_ptr, ti);
        let bkt = AXIS_HASH_BUCKETS[side];
        let sgn_f = if is_pos { 1.0f64 } else { -1.0f64 };
        debug_assert_eq!(
            hash_probes_from_sig(sgn_f * HASH_WEIGHTS[dim]),
            ([bkt, 0], 1)
        );
        let th_d = *acc.th_ptr.add(dim);
        let sl_raw = if is_pos { 1.0 - th_d } else { 1.0 + th_d };
        if *acc.dst.buckets.add(bkt) == u32::MAX {
            let idx = acc.m_cur;
            core::ptr::copy_nonoverlapping(
                AXIS_UNIT_ROWS.0[side].as_ptr(),
                acc.dst.a.add(idx * p),
                p,
            );
            *acc.dst.b.add(idx) = 1.0;
            *acc.dst.err.add(idx) = err_i;
            *acc.dst.l1.add(idx) = 1.0;
            *acc.dst.orig.add(idx) = ti;
            *acc.dst.kind.add(idx) = kind;
            *acc.dst.tdom.add(idx) = true;
            *acc.dst.chead.add(idx) = u32::MAX;
            *acc.dst.ctail.add(idx) = u32::MAX;
            *acc.dst.hnext.add(idx) = u32::MAX;
            *acc.dst.state.add(idx) = RowState::Unknown;
            let sbit = 1u64 << side;
            let dside_val = if (acc.claimed_sides & sbit) == 0 {
                acc.claimed_sides |= sbit;
                side as u8
            } else {
                u8::MAX
            };
            *acc.dst.dside.add(idx) = dside_val;
            *acc.dst.a32.add(dim * acc.dst.col_stride + idx) = if is_pos { 1.0 } else { -1.0 };
            *acc.dst.sl.add(idx) = sl_raw;
            acc.stats.push(sl_raw, 1.0, err_i, dside_val, true);
            acc.m_cur = idx + 1;
        } else {
            dedup_insert_row_avx2::<P_FIXED>(
                acc,
                ti,
                AXIS_UNIT_ROWS.0[side].as_ptr(),
                kind,
                true,
                1.0,
                err_i,
                1.0,
                sgn_f * HASH_WEIGHTS[dim],
                sl_raw,
                p,
            );
        }
    }
}

/// Non-generic cold compaction + `dom_box_side` re-tagging for [`dedup_box_slack_avx2`].
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn dedup_compact_and_retag_cold_avx2(
    dst: &DedupDst,
    copy_nodes: &[(RowKind, u32)],
    m_cur: usize,
    any_marked_red: bool,
    dom_box_dirty: &mut bool,
    has_unit_box: bool,
    p: usize,
) -> usize {
    let m_final = if !any_marked_red {
        m_cur
    } else {
        *dom_box_dirty = true;
        let mut dst_i = 0usize;
        for src in 0..m_cur {
            if *dst.state.add(src) == RowState::Redundant {
                continue;
            }
            if dst_i != src {
                core::ptr::copy(dst.a.add(src * p), dst.a.add(dst_i * p), p);
                *dst.b.add(dst_i) = *dst.b.add(src);
                *dst.err.add(dst_i) = *dst.err.add(src);
                *dst.l1.add(dst_i) = *dst.l1.add(src);
                *dst.orig.add(dst_i) = *dst.orig.add(src);
                *dst.kind.add(dst_i) = *dst.kind.add(src);
                *dst.tdom.add(dst_i) = *dst.tdom.add(src);
                *dst.chead.add(dst_i) = *dst.chead.add(src);
                *dst.ctail.add(dst_i) = *dst.ctail.add(src);
                *dst.sl.add(dst_i) = *dst.sl.add(src);
                for j in 0..p {
                    *dst.a32.add(j * dst.col_stride + dst_i) =
                        *dst.a32.add(j * dst.col_stride + src);
                }
            }
            *dst.state.add(dst_i) = RowState::Unknown;
            dst_i += 1;
        }
        dst_i
    };
    if *dom_box_dirty {
        for r in 0..m_final {
            *dst.dside.add(r) = u8::MAX;
        }
        if has_unit_box {
            let mut cs = 0u64;
            for r in 0..m_final {
                *dst.dside.add(r) = if *dst.tdom.add(r) {
                    try_claim_dom_box_side::<0>(
                        *dst.kind.add(r),
                        *dst.chead.add(r),
                        copy_nodes,
                        *dst.b.add(r),
                        dst.a.add(r * p),
                        *dst.l1.add(r),
                        &mut cs,
                        p,
                    )
                } else {
                    u8::MAX
                };
            }
        }
    }
    m_final
}

/// Fused 4-wide transposed Tile-of-8 (`p in 2..=32`) AVX2+FMA collinear deduplication, canonical unit-box
/// screening, centered `f64` slack evaluation, `dom_box_side` tagging, and direct `hs32.a_cols` SoA ingest.
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn dedup_box_slack_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    ws: &mut MinrepWorkspace,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    row_err_norm: Option<&[f64]>,
    pre_red: Option<&[bool]>,
    pre_slacks: Option<&[f64]>,
    theta_c: &[f64],
    q: usize,
    p_dyn: usize,
    r_c: f64,
) -> (usize, bool, f64, f64) {
    let p = eff_p::<P_FIXED>(p_dyn);
    debug_assert!(CAP == 8 * T && p >= 2 && p <= CAP);
    let a_ptr = a_rows.as_ptr();
    let total_a = q * p;
    let b_ptr = b_rhs.as_ptr();
    let k_ptr = row_kinds.as_ptr();
    let err_ptr = row_err_norm.map(<[f64]>::as_ptr);
    let pre_red_ptr = pre_red.map(<[bool]>::as_ptr);
    let pre_sl_ptr = pre_slacks.map(<[f64]>::as_ptr);

    let full_box_mask: u64 = box_bitmask_u64(p);
    let mut box_mask: u64 = 0;
    let mut max_box_err = 0.0f64;
    let mut max_tilt = 0.0f64;
    let mut exact_unit_tail = false;
    let tail_start = q.saturating_sub(2 * p);
    let mut scan_end = q;
    if q >= 2 * p {
        let exact_rows = scan_domain_box_range::<P_FIXED>(
            tail_start,
            q,
            a_ptr,
            b_ptr,
            k_ptr,
            err_ptr,
            &mut box_mask,
            &mut max_box_err,
            &mut max_tilt,
            p,
        );
        exact_unit_tail = box_mask == full_box_mask && exact_rows;
        scan_end = tail_start;
    }
    if box_mask != full_box_mask {
        let _ = scan_domain_box_range::<P_FIXED>(
            0,
            scan_end,
            a_ptr,
            b_ptr,
            k_ptr,
            err_ptr,
            &mut box_mask,
            &mut max_box_err,
            &mut max_tilt,
            p,
        );
    }

    let mut has_unit_box = box_mask == full_box_mask;
    if has_unit_box && max_tilt > 0.0 {
        if !max_tilt.is_finite() || max_tilt >= 0.5 {
            has_unit_box = false;
        } else {
            max_box_err = (max_box_err + max_tilt) / (1.0 - max_tilt)
                + 4.0 * f64::EPSILON * (1.0 + max_box_err);
            if !max_box_err.is_finite() {
                has_unit_box = false;
                max_box_err = 0.0;
            }
        }
    }
    let dom_box_b = if has_unit_box { 1.0 } else { 2.0 };
    let copy_tol = (1e-3 * r_c.max(0.0)).min(1e-10);

    let mut lb_a = [0.0f64; CAP];
    let mut ub_a = [0.0f64; CAP];
    let mut far_box_mask = 0u64;
    let mut has_k_box = false;
    if let Some(ref kb) = ws.k_box {
        if kb.p == p && p <= kb.lb.len() && p <= kb.ub.len() && 2 * p <= kb.far_box.len() {
            has_k_box = true;
            for j in 0..p {
                lb_a[j] = kb.lb[j];
                ub_a[j] = kb.ub[j];
                far_box_mask |= (u64::from(kb.far_box[2 * j]) << (2 * j))
                    | (u64::from(kb.far_box[2 * j + 1]) << (2 * j + 1));
            }
        }
    }

    let mut th_arr = [0.0f64; CAP];
    th_arr[..p].copy_from_slice(&theta_c[..p]);

    let abs_m = _mm256_set1_pd(-0.0);
    let v_zero = _mm256_setzero_pd();

    macro_rules! reset_vecs {
        ($cap:expr; $($v:expr),+ $(,)?) => {
            $(
                $v.clear();
                $v.reserve($cap);
            )+
        };
    }
    ws.hs32.prepare_warm(q, p);
    let col_stride = ws.hs32.q_pad;
    reset_vecs!(q * p + CAP; ws.a_flat);
    reset_vecs!(
        q;
        ws.b_flat,
        ws.row_err_flat,
        ws.a_l1_flat,
        ws.orig_rows,
        ws.kinds,
        ws.touches_dom,
        ws.dom_box_side,
        ws.copy_head,
        ws.copy_tail,
        ws.hash_next,
        ws.state,
        ws.slacks_64,
    );
    ws.copy_nodes.clear();
    if ws.hash_buckets.len() != HASH_BUCKETS {
        ws.hash_buckets.resize(HASH_BUCKETS, u32::MAX);
    }
    ws.order.clear();
    ws.order.reserve(q);

    let mut acc = DedupAcc {
        dst: DedupDst {
            a: ws.a_flat.as_mut_ptr(),
            b: ws.b_flat.as_mut_ptr(),
            err: ws.row_err_flat.as_mut_ptr(),
            l1: ws.a_l1_flat.as_mut_ptr(),
            orig: ws.orig_rows.as_mut_ptr(),
            kind: ws.kinds.as_mut_ptr(),
            tdom: ws.touches_dom.as_mut_ptr(),
            dside: ws.dom_box_side.as_mut_ptr(),
            chead: ws.copy_head.as_mut_ptr(),
            ctail: ws.copy_tail.as_mut_ptr(),
            hnext: ws.hash_next.as_mut_ptr(),
            state: ws.state.as_mut_ptr(),
            sl: ws.slacks_64.as_mut_ptr(),
            a32: ws.hs32.a_cols.as_mut_ptr(),
            col_stride,
            buckets: ws.hash_buckets.as_mut_ptr(),
        },
        copy_nodes: &mut ws.copy_nodes,
        order: &mut ws.order,
        m_cur: 0,
        any_marked_red: false,
        dom_box_dirty: false,
        claimed_sides: 0,
        stats: DedupStats::new(),
        th_ptr: th_arr.as_ptr(),
        has_unit_box,
        dom_box_b,
        copy_tol,
    };
    let v_pos_inf = _mm256_set1_pd(f64::INFINITY);
    let mut v_min_s = v_pos_inf;
    let mut v_max_s = v_zero;
    let mut v_max_b = v_zero;
    let mut v_max_e = v_zero;

    let v_one = _mm256_set1_pd(1.0);
    let v_eps8 = _mm256_set1_pd(8.0e-16);
    let v_max_box_err = _mm256_set1_pd(max_box_err);
    let v_copy_tol = _mm256_set1_pd(copy_tol);
    let v_axis_thr = _mm256_set1_pd(1.0 - 1e-12);
    let v_1e12 = _mm256_set1_pd(1e-12);
    let v_sl_eps = _mm256_set1_pd(1e-9);

    let nq = (p + 3) >> 2;
    let need = nq * 4;
    let poly_end = if exact_unit_tail { tail_start } else { q };
    let safe_rows = if total_a >= need {
        (((total_a - need) / p) + 1).min(poly_end)
    } else {
        0
    };

    let mut v_th = [v_zero; CAP];
    let mut v_hw = [v_zero; CAP];
    let mut v_kb_lb = [v_zero; CAP];
    let mut v_kb_ub = [v_zero; CAP];
    for j in 0..p {
        v_th[j] = _mm256_set1_pd(th_arr[j]);
        v_hw[j] = _mm256_set1_pd(HASH_WEIGHTS[j]);
        if has_k_box {
            v_kb_lb[j] = _mm256_set1_pd(lb_a[j]);
            v_kb_ub[j] = _mm256_set1_pd(ub_a[j]);
        }
    }
    let all_ones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    let m_lo = if T == 1 && P_FIXED > 0 && P_FIXED < 4 {
        pd_mask4(P_FIXED)
    } else {
        all_ones
    };
    let m_hi = if T == 1 && P_FIXED > 4 && P_FIXED < 8 {
        pd_mask4(P_FIXED - 4)
    } else {
        all_ones
    };

    let mut i = 0usize;
    while i + 4 <= safe_rows {
        let mut pr_mask4 = 0u32;
        if let Some(prp) = pre_red_ptr {
            let pr_u32 = (prp.add(i) as *const u32).read_unaligned();
            if pr_u32 != 0 {
                for l in 0..4 {
                    if ((pr_u32 >> (8 * l)) & 0xFF) != 0
                        && !(*k_ptr.add(i + l)).is_domain_boundary()
                    {
                        pr_mask4 |= 1u32 << l;
                    }
                }
                if pr_mask4 == 0xF {
                    i += 4;
                    continue;
                }
            }
        }

        let p0 = a_ptr.add(i * p);
        let p1 = p0.add(p);
        let p2 = p1.add(p);
        let p3 = p2.add(p);

        let mut cols_t1 = [v_zero; 8];
        let mut v_l1 = v_zero;
        let mut v_inf = v_zero;
        let mut v_sig = v_zero;
        let mut v_dot = v_zero;
        let mut v_ub = v_zero;
        #[cfg(debug_assertions)]
        let mut v_nrm2 = v_zero;

        let defer_dot_t1 = T == 1 && P_FIXED > 0;
        let need_dot = !defer_dot_t1 && pre_sl_ptr.is_none();
        for c4 in 0..nq {
            let col_off = 4 * c4;
            let nl = (p - col_off).min(4);
            let (r0, r1, r2, r3) = if nl < 4 {
                let mq = if defer_dot_t1 {
                    if c4 == 0 {
                        m_lo
                    } else {
                        m_hi
                    }
                } else {
                    pd_mask4(nl)
                };
                (
                    _mm256_and_pd(_mm256_loadu_pd(p0.add(col_off)), mq),
                    _mm256_and_pd(_mm256_loadu_pd(p1.add(col_off)), mq),
                    _mm256_and_pd(_mm256_loadu_pd(p2.add(col_off)), mq),
                    _mm256_and_pd(_mm256_loadu_pd(p3.add(col_off)), mq),
                )
            } else {
                (
                    _mm256_loadu_pd(p0.add(col_off)),
                    _mm256_loadu_pd(p1.add(col_off)),
                    _mm256_loadu_pd(p2.add(col_off)),
                    _mm256_loadu_pd(p3.add(col_off)),
                )
            };
            let (q0, q1, q2, q3) = transpose_4x4_pd(r0, r1, r2, r3);
            let cols4 = [q0, q1, q2, q3];
            for cc in 0..nl {
                let j = col_off + cc;
                let cj = cols4[cc];
                if defer_dot_t1 {
                    cols_t1[j] = cj;
                }
                let cj_abs = _mm256_andnot_pd(abs_m, cj);
                v_l1 = _mm256_add_pd(v_l1, cj_abs);
                v_inf = _mm256_max_pd(v_inf, cj_abs);
                v_sig = _mm256_fmadd_pd(cj, v_hw[j], v_sig);
                if need_dot {
                    v_dot = _mm256_fmadd_pd(cj, v_th[j], v_dot);
                }
                if has_k_box {
                    v_ub = _mm256_add_pd(
                        v_ub,
                        _mm256_max_pd(_mm256_mul_pd(cj, v_kb_ub[j]), _mm256_mul_pd(cj, v_kb_lb[j])),
                    );
                }
                #[cfg(debug_assertions)]
                {
                    v_nrm2 = _mm256_fmadd_pd(cj, cj, v_nrm2);
                }
            }
        }
        if !has_k_box {
            v_ub = v_l1;
        }

        let v_b = _mm256_loadu_pd(b_ptr.add(i));
        let v_err = match err_ptr {
            Some(ep) => {
                let raw = _mm256_loadu_pd(ep.add(i));
                let ok_e = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(raw, v_zero),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(raw, v_pos_inf),
                );
                _mm256_and_pd(raw, ok_e)
            }
            None => v_zero,
        };

        // Check `v_l1 < +Inf` (accumulated via `vaddpd`, strictly propagating NaN/Inf;
        // `vmaxpd` can swallow NaN in its first operand on x86).
        let valid_m = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(v_inf, v_1e12),
                _mm256_cmp_pd::<_CMP_LT_OQ>(v_l1, v_pos_inf),
            ),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_sub_pd(v_b, v_b), v_zero),
        )) as u32;

        let pruned_m = if has_unit_box {
            let v_b_abs = _mm256_andnot_pd(abs_m, v_b);
            let v_guard = _mm256_add_pd(
                _mm256_add_pd(
                    v_err,
                    _mm256_mul_pd(_mm256_max_pd(v_l1, v_one), v_max_box_err),
                ),
                _mm256_mul_pd(v_eps8, _mm256_add_pd(_mm256_add_pd(v_l1, v_b_abs), v_one)),
            );
            let v_apad = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v_inf, v_axis_thr), v_copy_tol);
            let v_lhs = _mm256_add_pd(_mm256_add_pd(v_ub, v_apad), v_guard);
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(v_lhs, v_b)) as u32
        } else {
            0u32
        };

        let mut active_m = valid_m & !pr_mask4;
        if active_m == 0 {
            i += 4;
            continue;
        }
        let mut keep_m = 0u32;
        while active_m != 0 {
            let l = active_m.trailing_zeros() as usize;
            active_m &= active_m - 1;
            let kind = *k_ptr.add(i + l);
            let is_dom = kind.is_domain_boundary();
            if has_unit_box && !is_dom && (pruned_m & (1u32 << l)) != 0 {
                continue;
            }
            if has_k_box
                && is_dom
                && is_pruned_far_box::<P_FIXED>(
                    kind,
                    *b_ptr.add(i + l),
                    a_ptr.add((i + l) * p),
                    far_box_mask,
                    p,
                )
            {
                continue;
            }
            keep_m |= 1u32 << l;
        }
        if keep_m == 0 {
            i += 4;
            continue;
        }

        let v_sl = match pre_sl_ptr {
            Some(psp) => _mm256_loadu_pd(psp.add(i)),
            None => {
                if T == 1 && P_FIXED > 0 {
                    let mut dot = _mm256_mul_pd(cols_t1[0], v_th[0]);
                    for j in 1..P_FIXED {
                        dot = _mm256_fmadd_pd(cols_t1[j], v_th[j], dot);
                    }
                    _mm256_sub_pd(v_b, dot)
                } else {
                    _mm256_sub_pd(v_b, v_dot)
                }
            }
        };
        let mut l1_4 = [0.0f64; 4];
        let mut sig_4 = [0.0f64; 4];
        let mut sl_4 = [0.0f64; 4];
        let mut err_4 = [0.0f64; 4];
        let mut b_4 = [0.0f64; 4];
        _mm256_storeu_pd(l1_4.as_mut_ptr(), v_l1);
        _mm256_storeu_pd(sig_4.as_mut_ptr(), v_sig);
        _mm256_storeu_pd(sl_4.as_mut_ptr(), v_sl);
        _mm256_storeu_pd(err_4.as_mut_ptr(), v_err);
        _mm256_storeu_pd(b_4.as_mut_ptr(), v_b);

        #[cfg(debug_assertions)]
        {
            let mut nrm2_4 = [0.0f64; 4];
            _mm256_storeu_pd(nrm2_4.as_mut_ptr(), v_nrm2);
            let mut dm = keep_m;
            while dm != 0 {
                let l = dm.trailing_zeros() as usize;
                dm &= dm - 1;
                debug_assert!(
                    (nrm2_4[l] - 1.0).abs() <= 1e-10,
                    "dedup_box_slack_avx2 requires unit-norm rows, got nrm2={}",
                    nrm2_4[l]
                );
            }
        }

        let mut fast4_done = false;
        if T == 1 && P_FIXED > 0 && keep_m == 0xF {
            let k0 = *k_ptr.add(i);
            let k1 = *k_ptr.add(i + 1);
            let k2 = *k_ptr.add(i + 2);
            let k3 = *k_ptr.add(i + 3);
            let v_sl_abs = _mm256_andnot_pd(abs_m, v_sl);
            let v_b_abs = _mm256_andnot_pd(abs_m, v_b);
            let sl_ok_m = _mm256_movemask_pd(_mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(
                    v_sl_abs,
                    _mm256_mul_pd(v_sl_eps, _mm256_add_pd(v_b_abs, v_one)),
                ),
                _mm256_cmp_pd::<_CMP_LT_OQ>(v_sl_abs, v_pos_inf),
            ));
            if sl_ok_m == 0xF
                && !k0.is_domain_boundary()
                && !k1.is_domain_boundary()
                && !k2.is_domain_boundary()
                && !k3.is_domain_boundary()
            {
                let (pr0, n0) = hash_probes_from_sig(sig_4[0]);
                let (pr1, n1) = hash_probes_from_sig(sig_4[1]);
                let (pr2, n2) = hash_probes_from_sig(sig_4[2]);
                let (pr3, n3) = hash_probes_from_sig(sig_4[3]);
                let b0 = pr0[0];
                let b1 = pr1[0];
                let b2 = pr2[0];
                let b3 = pr3[0];
                if (n0 | n1 | n2 | n3) == 1
                    && b0 != b1
                    && b0 != b2
                    && b0 != b3
                    && b1 != b2
                    && b1 != b3
                    && b2 != b3
                    && (*acc.dst.buckets.add(b0)
                        & *acc.dst.buckets.add(b1)
                        & *acc.dst.buckets.add(b2)
                        & *acc.dst.buckets.add(b3))
                        == u32::MAX
                {
                    let idx0 = acc.m_cur;
                    debug_assert!(idx0 + 4 <= acc.dst.col_stride && idx0 + 4 <= q);
                    core::ptr::copy_nonoverlapping(p0, acc.dst.a.add(idx0 * P_FIXED), 4 * P_FIXED);
                    _mm256_storeu_pd(acc.dst.b.add(idx0), v_b);
                    _mm256_storeu_pd(acc.dst.err.add(idx0), v_err);
                    _mm256_storeu_pd(acc.dst.l1.add(idx0), v_l1);
                    _mm256_storeu_pd(acc.dst.sl.add(idx0), v_sl);
                    for j in 0..P_FIXED {
                        _mm_storeu_ps(
                            acc.dst.a32.add(j * acc.dst.col_stride + idx0),
                            _mm256_cvtpd_ps(cols_t1[j]),
                        );
                    }
                    core::ptr::write_bytes(acc.dst.tdom.add(idx0), 0, 4);
                    core::ptr::write_bytes(acc.dst.dside.add(idx0), 0xFF, 4);
                    core::ptr::write_bytes(acc.dst.chead.add(idx0), 0xFF, 4);
                    core::ptr::write_bytes(acc.dst.ctail.add(idx0), 0xFF, 4);
                    core::ptr::write_bytes(acc.dst.hnext.add(idx0), 0xFF, 4);
                    let ks4 = [k0, k1, k2, k3];
                    let bs4 = [b0, b1, b2, b3];
                    let o_len = acc.order.len();
                    debug_assert!(o_len + 4 <= acc.order.capacity());
                    let op = acc.order.as_mut_ptr().add(o_len);
                    for l in 0..4 {
                        *acc.dst.orig.add(idx0 + l) = i + l;
                        *acc.dst.kind.add(idx0 + l) = ks4[l];
                        *acc.dst.state.add(idx0 + l) = RowState::Unknown;
                        *acc.dst.buckets.add(bs4[l]) = (idx0 + l) as u32;
                        *op.add(l) = bs4[l];
                    }
                    acc.order.set_len(o_len + 4);
                    v_min_s = _mm256_min_pd(v_sl, v_min_s);
                    v_max_s = _mm256_max_pd(v_sl, v_max_s);
                    v_max_b = _mm256_max_pd(v_b_abs, v_max_b);
                    v_max_e = _mm256_max_pd(v_err, v_max_e);
                    acc.m_cur = idx0 + 4;
                    fast4_done = true;
                }
            }
        }
        if !fast4_done {
            while keep_m != 0 {
                let l = keep_m.trailing_zeros() as usize;
                keep_m &= keep_m - 1;
                let row_i = i + l;
                let kind = *k_ptr.add(row_i);
                let is_dom = kind.is_domain_boundary();
                dedup_insert_row_avx2::<P_FIXED>(
                    &mut acc,
                    row_i,
                    a_ptr.add(row_i * p),
                    kind,
                    is_dom,
                    b_4[l],
                    err_4[l],
                    l1_4[l],
                    sig_4[l],
                    sl_4[l],
                    p,
                );
            }
        }
        i += 4;
    }

    if i < poly_end {
        dedup_tail_rows_avx2::<P_FIXED>(
            &mut acc,
            i,
            poly_end,
            total_a,
            a_ptr,
            b_ptr,
            k_ptr,
            err_ptr,
            pre_red_ptr,
            pre_sl_ptr,
            lb_a.as_ptr(),
            ub_a.as_ptr(),
            far_box_mask,
            has_k_box,
            max_box_err,
            p,
        );
    }

    if exact_unit_tail {
        dedup_exact_unit_tail_avx2::<P_FIXED>(
            &mut acc,
            tail_start,
            q,
            k_ptr,
            err_ptr,
            far_box_mask,
            has_k_box,
            p,
        );
    }

    for &bkt in acc.order.iter() {
        *acc.dst.buckets.add(bkt) = u32::MAX;
    }

    let DedupAcc {
        dst,
        m_cur,
        any_marked_red,
        mut dom_box_dirty,
        mut stats,
        ..
    } = acc;

    ws.max_box_err = max_box_err;
    let m_final = if !any_marked_red && !dom_box_dirty {
        m_cur
    } else {
        dedup_compact_and_retag_cold_avx2(
            &dst,
            &ws.copy_nodes,
            m_cur,
            any_marked_red,
            &mut dom_box_dirty,
            has_unit_box,
            p,
        )
    };

    let m_pad = align_up(m_final, LANE_ALIGN);
    if m_final < m_pad {
        for j in 0..p {
            let tail = dst.a32.add(j * col_stride + m_final);
            for k in 0..(m_pad - m_final) {
                *tail.add(k) = 0.0;
            }
        }
    }

    let (min_s_64, max_s_64, any_dom_poly, max_b_abs, max_row_err) =
        if !any_marked_red && !dom_box_dirty && !stats.dirty {
            if T == 1 && P_FIXED > 0 {
                let s_min_v = hmin256_pd(v_min_s);
                if s_min_v < stats.min_s_64 {
                    stats.min_s_64 = s_min_v;
                }
                let s_max_v = hmax256_pd(v_max_s);
                if s_max_v > stats.max_s_64 {
                    stats.max_s_64 = s_max_v;
                }
                let b_max_v = hmax256_pd(v_max_b);
                if b_max_v > stats.max_b_abs {
                    stats.max_b_abs = b_max_v;
                }
                let e_max_v = hmax256_pd(v_max_e);
                if e_max_v > stats.max_row_err {
                    stats.max_row_err = e_max_v;
                }
            }
            #[cfg(debug_assertions)]
            {
                let chk = recompute_dedup_stats(&dst, m_final);
                debug_assert_eq!(stats.min_s_64.to_bits(), chk.min_s_64.to_bits());
                debug_assert_eq!(stats.max_s_64.to_bits(), chk.max_s_64.to_bits());
                debug_assert_eq!(stats.any_dom_poly, chk.any_dom_poly);
                debug_assert_eq!(stats.max_b_abs.to_bits(), chk.max_b_abs.to_bits());
                debug_assert_eq!(stats.max_row_err.to_bits(), chk.max_row_err.to_bits());
            }
            (
                stats.min_s_64,
                stats.max_s_64,
                stats.any_dom_poly,
                stats.max_b_abs,
                stats.max_row_err,
            )
        } else {
            let s_ref = recompute_dedup_stats(&dst, m_final);
            (
                s_ref.min_s_64,
                s_ref.max_s_64,
                s_ref.any_dom_poly,
                s_ref.max_b_abs,
                s_ref.max_row_err,
            )
        };

    macro_rules! set_lens {
        ($len:expr; $($v:expr),+ $(,)?) => {
            $( $v.set_len($len); )+
        };
    }
    ws.a_flat.set_len(m_final * p);
    set_lens!(
        m_final;
        ws.b_flat,
        ws.row_err_flat,
        ws.a_l1_flat,
        ws.orig_rows,
        ws.kinds,
        ws.touches_dom,
        ws.dom_box_side,
        ws.copy_head,
        ws.copy_tail,
        ws.hash_next,
        ws.state,
        ws.slacks_64,
    );
    ws.hs32.q = m_final;
    ws.hs32.q_pad = col_stride;
    ws.hs32.p = p;
    ws.hs32_ready = true;
    ws.dedup_any_dom_poly = any_dom_poly;
    ws.dedup_max_b_abs = max_b_abs;
    ws.dedup_max_row_err = max_row_err;
    ws.dedup_stats_ready = true;

    (m_final, has_unit_box, min_s_64, max_s_64)
}

/// Dispatch fused 4-wide AVX2+FMA unit-row deduplication and slack evaluation for `2 <= p <= 32`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dedup_box_slack_avx2_dispatch(
    ws: &mut MinrepWorkspace,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    row_err_norm: Option<&[f64]>,
    pre_red: Option<&[bool]>,
    pre_slacks: Option<&[f64]>,
    theta_c: &[f64],
    q: usize,
    p: usize,
    r_c: f64,
) -> (usize, bool, f64, f64) {
    macro_rules! call_tile {
        ($t:literal, $cap:literal, $pf:literal) => {
            unsafe {
                dedup_box_slack_avx2::<$t, $cap, $pf>(
                    ws,
                    a_rows,
                    b_rhs,
                    row_kinds,
                    row_err_norm,
                    pre_red,
                    pre_slacks,
                    theta_c,
                    q,
                    p,
                    r_c,
                )
            }
        };
    }
    match p {
        3 => call_tile!(1, 8, 3),
        4 => call_tile!(1, 8, 4),
        5 => call_tile!(1, 8, 5),
        6 => call_tile!(1, 8, 6),
        7 => call_tile!(1, 8, 7),
        8 => call_tile!(1, 8, 8),
        9..=16 => call_tile!(2, 16, 0),
        17..=24 => call_tile!(3, 24, 0),
        25..=32 => call_tile!(4, 32, 0),
        _ => unreachable!("dedup_box_slack_avx2_dispatch requires 3 <= p <= 32"),
    }
}

#[cold]
#[inline(never)]
unsafe fn fill_hs32_from_a_flat(a_flat: &[f64], hs32: &mut HalfspaceSoA<f32>, m: usize, p: usize) {
    let col_stride = hs32.q_pad;
    let m_pad = align_up(m, LANE_ALIGN);
    let a64 = a_flat.as_ptr();
    let a32 = hs32.a_cols.as_mut_ptr();
    for r in 0..m {
        let row = a64.add(r * p);
        for j in 0..p {
            *a32.add(j * col_stride + r) = (*row.add(j)) as f32;
        }
    }
    if m < m_pad {
        for j in 0..p {
            let tail = a32.add(j * col_stride + m);
            for k in 0..(m_pad - m) {
                *tail.add(k) = 0.0;
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn prep_f32_soa_avx2(
    a_flat: &[f64],
    slacks_64: &[f64],
    hs32: &mut HalfspaceSoA<f32>,
    hs32_ready: bool,
    inv_s32: &mut [f32],
    m: usize,
    p: usize,
    scale_x: f64,
) {
    if !hs32_ready {
        fill_hs32_from_a_flat(a_flat, hs32, m, p);
    }

    let m_pad = align_up(m, LANE_ALIGN);
    let sl_ptr = slacks_64.as_ptr();
    let b32_ptr = hs32.b.as_mut_ptr();
    let inv_ptr = inv_s32.as_mut_ptr();
    let ones = _mm256_set1_ps(1.0_f32);
    let zeros = _mm256_setzero_ps();
    let infs = _mm256_set1_ps(f32::INFINITY);
    let v_scale = _mm256_set1_pd(scale_x);
    let mut i = 0usize;
    while i + 8 <= m {
        let b_lo64 = _mm256_loadu_pd(sl_ptr.add(i));
        let b_hi64 = _mm256_loadu_pd(sl_ptr.add(i + 4));
        let s_unscaled = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(_mm256_cvtpd_ps(b_lo64)),
            _mm256_cvtpd_ps(b_hi64),
        );
        let s_scaled = if scale_x == 1.0 {
            s_unscaled
        } else {
            _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_mul_pd(b_lo64, v_scale))),
                _mm256_cvtpd_ps(_mm256_mul_pd(b_hi64, v_scale)),
            )
        };
        _mm256_storeu_ps(b32_ptr.add(i), s_scaled);
        _mm256_storeu_ps(
            inv_ptr.add(i),
            inv_s32_8_avx2(s_unscaled, zeros, ones, infs),
        );
        i += 8;
    }
    while i < m {
        let s = *sl_ptr.add(i);
        let su = s as f32;
        *b32_ptr.add(i) = (s * scale_x) as f32;
        *inv_ptr.add(i) = if su > 0.0 && su.is_finite() {
            1.0_f32 / su
        } else {
            0.0
        };
        i += 1;
    }
    if m < m_pad {
        hs32.b[m..m_pad].fill(0.0);
        inv_s32[m..m_pad].fill(0.0);
    }
}

/// Lazily populate `hs64` + `inv_s64[0..q_pad]` (`1.0 / hs64.b[i]` on active rows) before the first `f64` ray shoot.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn init_inv_s64_avx2<const P_FIXED: usize>(
    a_flat: &[f64],
    slacks_64: &[f64],
    state: &[RowState],
    hs64: &mut HalfspaceSoA<f64>,
    inv_s64: &mut [f64],
    m: usize,
    p_dyn: usize,
    q_pad: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let a64_ptr = hs64.a_cols.as_mut_ptr();
    let src_ptr = a_flat.as_ptr();
    let mut r = 0usize;
    while r + 4 <= m {
        let r0_ptr = src_ptr.add(r * p);
        let r1_ptr = r0_ptr.add(p);
        let r2_ptr = r1_ptr.add(p);
        let r3_ptr = r2_ptr.add(p);
        let mut j = 0usize;
        while j + 4 <= p {
            let (c0, c1, c2, c3) = transpose_4x4_pd(
                _mm256_loadu_pd(r0_ptr.add(j)),
                _mm256_loadu_pd(r1_ptr.add(j)),
                _mm256_loadu_pd(r2_ptr.add(j)),
                _mm256_loadu_pd(r3_ptr.add(j)),
            );
            _mm256_storeu_pd(a64_ptr.add(j * q_pad + r), c0);
            _mm256_storeu_pd(a64_ptr.add((j + 1) * q_pad + r), c1);
            _mm256_storeu_pd(a64_ptr.add((j + 2) * q_pad + r), c2);
            _mm256_storeu_pd(a64_ptr.add((j + 3) * q_pad + r), c3);
            j += 4;
        }
        while j < p {
            let v4 = _mm256_set_pd(
                *r3_ptr.add(j),
                *r2_ptr.add(j),
                *r1_ptr.add(j),
                *r0_ptr.add(j),
            );
            _mm256_storeu_pd(a64_ptr.add(j * q_pad + r), v4);
            j += 1;
        }
        r += 4;
    }
    while r < m {
        for j in 0..p {
            *a64_ptr.add(j * q_pad + r) = *a_flat.get_unchecked(r * p + j);
        }
        r += 1;
    }
    if m < q_pad {
        for j in 0..p {
            hs64.a_cols[j * q_pad + m..j * q_pad + q_pad].fill(0.0);
        }
    }
    hs64.b[..m].copy_from_slice(&slacks_64[..m]);
    if m < q_pad {
        hs64.b[m..q_pad].fill(0.0);
    }
    init_inv_s64_only_avx2(state, hs64, inv_s64, m, q_pad);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn init_inv_s64_only_avx2(
    state: &[RowState],
    hs64: &mut HalfspaceSoA<f64>,
    inv_s64: &mut [f64],
    m: usize,
    q_pad: usize,
) {
    for idx in 0..m {
        hs64.active_mask[idx] = u8::from(state[idx] != RowState::Redundant);
    }
    if m < q_pad {
        hs64.active_mask[m..q_pad].fill(0);
    }

    let b_ptr = hs64.b.as_ptr();
    let m_ptr = hs64.active_mask.as_ptr();
    let dst_ptr = inv_s64.as_mut_ptr();
    let v_zero = _mm256_setzero_pd();
    let v_zero_i = _mm256_setzero_si256();
    let v_one = _mm256_set1_pd(1.0);
    let v_max_b = _mm256_set1_pd(1e200);
    let mut i = 0usize;
    while i + 4 <= q_pad {
        let act_u32 = (m_ptr.add(i) as *const i32).read_unaligned();
        let act_i64 = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(act_u32));
        let act_m = _mm256_castsi256_pd(_mm256_cmpgt_epi64(act_i64, v_zero_i));
        let b_v = _mm256_loadu_pd(b_ptr.add(i));
        let valid_m = _mm256_and_pd(
            act_m,
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(b_v, v_zero),
                _mm256_cmp_pd::<_CMP_LT_OQ>(b_v, v_max_b),
            ),
        );
        let denom = _mm256_blendv_pd(v_one, b_v, valid_m);
        let inv_v = _mm256_and_pd(valid_m, _mm256_div_pd(v_one, denom));
        _mm256_storeu_pd(dst_ptr.add(i), inv_v);
        i += 4;
    }
}

#[inline(always)]
unsafe fn update_top2_ps(
    u: __m256,
    idx_v: __m256i,
    best1: &mut __m256,
    best2: &mut __m256,
    best_i1: &mut __m256i,
) {
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(u, *best1);
    *best2 = _mm256_max_ps(_mm256_blendv_ps(u, *best1, gt), *best2);
    *best1 = _mm256_blendv_ps(*best1, u, gt);
    *best_i1 = _mm256_blendv_epi8(*best_i1, idx_v, _mm256_castps_si256(gt));
}

#[inline(always)]
unsafe fn merge_top2_ps(
    a1: __m256,
    a2: __m256,
    ia: __m256i,
    b1: __m256,
    b2: __m256,
    ib: __m256i,
) -> (__m256, __m256, __m256i) {
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(b1, a1);
    let best1 = _mm256_blendv_ps(a1, b1, gt);
    let idx1 = _mm256_blendv_epi8(ia, ib, _mm256_castps_si256(gt));
    let loser1 = _mm256_blendv_ps(b1, a1, gt);
    let win2 = _mm256_blendv_ps(a2, b2, gt);
    let best2 = _mm256_max_ps(loser1, win2);
    (best1, best2, idx1)
}

#[inline(always)]
unsafe fn reduce_top2_f32_lanes(
    best1: __m256,
    best2: __m256,
    best_i1: __m256i,
    limit: usize,
) -> (usize, f32, f32) {
    let best_u1 = hmax256_ps(best1);
    if !(best_u1 > 0.0) || !best_u1.is_finite() {
        return (usize::MAX, 0.0, 0.0);
    }
    let eq_m =
        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(best1, _mm256_set1_ps(best_u1))) as u32;
    let win = eq_m.trailing_zeros() as usize;
    let mut idx_buf = [0i32; 8];
    _mm256_storeu_si256(idx_buf.as_mut_ptr() as *mut __m256i, best_i1);
    let idx = idx_buf[win];
    if idx < 0 || (idx as usize) >= limit {
        return (usize::MAX, 0.0, 0.0);
    }
    let best_row = idx as usize;
    if (eq_m & (eq_m - 1)) != 0 {
        return (best_row, best_u1, best_u1);
    }
    let km = _mm256_castsi256_ps(_mm256_load_si256(
        LANE_MASK.0[win].as_ptr() as *const __m256i
    ));
    let best_u2 = hmax256_ps(_mm256_blendv_ps(best1, best2, km));
    (best_row, best_u1, best_u2)
}

/// Branchless 16-wide 2-way ILP AVX2 axis-ray scan along `+e_axis` and `-e_axis`.
///
/// Inactive/redundant rows and tail lanes `m..q_pad` must hold `inv_s32[idx] == 0.0`.
#[inline(always)]
pub(crate) unsafe fn axis_ray_scan_f32_avx2(
    hs32: &HalfspaceSoA<f32>,
    inv_s32: &[f32],
    m: usize,
    axis: usize,
) -> ((usize, f32, f32), (usize, f32, f32)) {
    let col_stride = hs32.q_pad;
    let m_pad = align_up(m, LANE_ALIGN);
    let col_ptr = hs32.a_cols.as_ptr().add(axis * col_stride);
    let inv_ptr = inv_s32.as_ptr();
    let v_zero = _mm256_setzero_ps();
    let v_sign = _mm256_set1_ps(-0.0f32);
    let neg_one = _mm256_set1_epi32(-1);
    let mut p1a = v_zero;
    let mut p2a = v_zero;
    let mut pi1a = neg_one;
    let mut p1b = v_zero;
    let mut p2b = v_zero;
    let mut pi1b = neg_one;
    let mut n1a = v_zero;
    let mut n2a = v_zero;
    let mut ni1a = neg_one;
    let mut n1b = v_zero;
    let mut n2b = v_zero;
    let mut ni1b = neg_one;
    let mut idx_v = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let step8 = _mm256_set1_epi32(8);
    let step16 = _mm256_set1_epi32(16);

    let mut base = 0usize;
    while base + 16 <= m_pad {
        let u0 = _mm256_mul_ps(
            _mm256_loadu_ps(col_ptr.add(base)),
            _mm256_loadu_ps(inv_ptr.add(base)),
        );
        let u1 = _mm256_mul_ps(
            _mm256_loadu_ps(col_ptr.add(base + 8)),
            _mm256_loadu_ps(inv_ptr.add(base + 8)),
        );
        let idx_b = _mm256_add_epi32(idx_v, step8);
        update_top2_ps(u0, idx_v, &mut p1a, &mut p2a, &mut pi1a);
        update_top2_ps(u1, idx_b, &mut p1b, &mut p2b, &mut pi1b);
        update_top2_ps(
            _mm256_xor_ps(u0, v_sign),
            idx_v,
            &mut n1a,
            &mut n2a,
            &mut ni1a,
        );
        update_top2_ps(
            _mm256_xor_ps(u1, v_sign),
            idx_b,
            &mut n1b,
            &mut n2b,
            &mut ni1b,
        );
        idx_v = _mm256_add_epi32(idx_v, step16);
        base += 16;
    }
    while base < m_pad {
        let u0 = _mm256_mul_ps(
            _mm256_loadu_ps(col_ptr.add(base)),
            _mm256_loadu_ps(inv_ptr.add(base)),
        );
        update_top2_ps(u0, idx_v, &mut p1a, &mut p2a, &mut pi1a);
        update_top2_ps(
            _mm256_xor_ps(u0, v_sign),
            idx_v,
            &mut n1a,
            &mut n2a,
            &mut ni1a,
        );
        idx_v = _mm256_add_epi32(idx_v, step8);
        base += 8;
    }

    let (best_p1, best_p2, best_pi1) = merge_top2_ps(p1a, p2a, pi1a, p1b, p2b, pi1b);
    let (best_n1, best_n2, best_ni1) = merge_top2_ps(n1a, n2a, ni1a, n1b, n2b, ni1b);
    (
        reduce_top2_f32_lanes(best_p1, best_p2, best_pi1, m),
        reduce_top2_f32_lanes(best_n1, best_n2, best_ni1, m),
    )
}

#[inline(always)]
pub(crate) unsafe fn ray_shoot_fast_f32_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    hs32: &HalfspaceSoA<f32>,
    inv_s32: &[f32],
    skip_mask: &[u8],
    d: &[f32; CAP],
    d_norm: f32,
    p_dyn: usize,
) -> (RayCertF32, f32, f32) {
    const U32_UNIT: f32 = 0.5 * f32::EPSILON;
    let p = eff_p::<P_FIXED>(p_dyn);
    let q = hs32.q;
    let col_stride = hs32.q_pad;
    let m_pad = align_up(q, LANE_ALIGN);
    if q == 0 || !d_norm.is_finite() || d_norm <= 0.0 {
        return (RayCertF32::uncertified(), 0.0, 0.0);
    }
    for j in 0..p {
        if !d[j].is_finite() {
            return (RayCertF32::uncertified(), 0.0, 0.0);
        }
    }
    let a_ptr = hs32.a_cols.as_ptr();
    let inv_ptr = inv_s32.as_ptr();
    let use_skip = T >= 2 && q >= 32 && skip_mask.len() >= q;
    let skip_ptr = skip_mask.as_ptr();
    let zero16 = _mm_setzero_si128();
    let err_s = ((p + 4) as f32) * f32::EPSILON * d_norm;
    let v_err_s = _mm256_set1_ps(err_s);
    let v_zero = _mm256_setzero_ps();
    let neg_one = _mm256_set1_epi32(-1);

    // Single-track 2-way ILP strict Higham upper bound `u_hi[r] >= u_true[r]`.
    let mut hi1a = v_zero;
    let mut hi2a = v_zero;
    let mut id1a = neg_one;
    let mut hi1b = v_zero;
    let mut hi2b = v_zero;
    let mut id1b = neg_one;
    let mut idx_v = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let step8 = _mm256_set1_epi32(8);
    let step16 = _mm256_set1_epi32(16);
    let mut nan_v = v_zero;
    let dv_t1 = hoist_v8_ps::<T, P_FIXED>(d.as_ptr());

    let mut base = 0usize;
    while base + 16 <= m_pad {
        if use_skip && base + 16 <= q {
            let sk16 = _mm_loadu_si128(skip_ptr.add(base) as *const __m128i);
            if _mm_movemask_epi8(_mm_cmpeq_epi8(sk16, zero16)) == 0 {
                idx_v = _mm256_add_epi32(idx_v, step16);
                base += 16;
                continue;
            }
        }
        let v_inv0 = _mm256_loadu_ps(inv_ptr.add(base));
        let v_inv1 = _mm256_loadu_ps(inv_ptr.add(base + 8));
        let (dot0, dot1) =
            soa_dot16_f32_avx2::<T, P_FIXED>(a_ptr, col_stride, base, d.as_ptr(), &dv_t1, p);
        let u_hi0 = _mm256_fmadd_ps(v_err_s, v_inv0, _mm256_mul_ps(dot0, v_inv0));
        let u_hi1 = _mm256_fmadd_ps(v_err_s, v_inv1, _mm256_mul_ps(dot1, v_inv1));
        nan_v = _mm256_or_ps(nan_v, _mm256_cmp_ps::<_CMP_UNORD_Q>(u_hi0, u_hi1));
        let idx_b = _mm256_add_epi32(idx_v, step8);
        update_top2_ps(u_hi0, idx_v, &mut hi1a, &mut hi2a, &mut id1a);
        update_top2_ps(u_hi1, idx_b, &mut hi1b, &mut hi2b, &mut id1b);
        idx_v = _mm256_add_epi32(idx_v, step16);
        base += 16;
    }
    while base < m_pad {
        let v_inv = _mm256_loadu_ps(inv_ptr.add(base));
        let dot = soa_dot8_f32_avx2::<T, P_FIXED>(a_ptr, col_stride, base, d.as_ptr(), &dv_t1, p);
        let u_hi = _mm256_fmadd_ps(v_err_s, v_inv, _mm256_mul_ps(dot, v_inv));
        nan_v = _mm256_or_ps(nan_v, _mm256_cmp_ps::<_CMP_UNORD_Q>(u_hi, u_hi));
        update_top2_ps(u_hi, idx_v, &mut hi1a, &mut hi2a, &mut id1a);
        idx_v = _mm256_add_epi32(idx_v, step8);
        base += 8;
    }

    if _mm256_movemask_ps(nan_v) != 0 {
        return (RayCertF32::uncertified(), 0.0, 0.0);
    }

    let (hi1, hi2, hi_idx1) = merge_top2_ps(hi1a, hi2a, id1a, hi1b, hi2b, id1b);
    let (best_row, hi_u1, hi_u2) = reduce_top2_f32_lanes(hi1, hi2, hi_idx1, q);
    if best_row >= q || !hi_u1.is_finite() || !hi_u2.is_finite() {
        return (RayCertF32::uncertified(), 0.0, 0.0);
    }

    // Re-evaluate the single winning row `best_row` in `O(p)` to obtain exact `raw_u1` and `best_u_lo`.
    let mut dot_best = *a_ptr.add(best_row) * d[0];
    for j in 1..p {
        dot_best = fma_f32_avx2(*a_ptr.add(j * col_stride + best_row), d[j], dot_best);
    }
    let inv_best = *inv_ptr.add(best_row);
    let raw_u1 = dot_best * inv_best;
    if !raw_u1.is_finite() || !(raw_u1 > 0.0) {
        return (RayCertF32::uncertified(), 0.0, 0.0);
    }

    let best_u_lo =
        (raw_u1 * (1.0 - 10.0 * U32_UNIT) - err_s * inv_best * (1.0 + 4.0 * U32_UNIT)).max(0.0);
    let second_u = (hi_u2 + 2.0 * f32::MIN_POSITIVE) * (1.0 + 12.0 * U32_UNIT);

    let cert = RayCertF32 {
        certified: best_u_lo > 0.0
            && best_u_lo > second_u
            && best_u_lo.is_finite()
            && second_u.is_finite(),
        best_row,
        best_u: best_u_lo,
        second_u,
    };
    (cert, raw_u1, hi_u2)
}

/// Return `true` iff any active lane of `yk[0..p]` is non-finite or `< -2e-6 * (1 + ||yk||_inf)`.
#[inline(always)]
pub(crate) unsafe fn has_neg_yk_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    yk: &[f32; CAP],
    p_dyn: usize,
) -> bool {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut yv = [_mm256_setzero_ps(); T];
    for t in 0..T {
        yv[t] = _mm256_loadu_ps(yk.as_ptr().add(8 * t));
    }
    let Some(ymax) = hmax_abs_finite_tile_avx2::<T, P_FIXED>(&yv, p) else {
        return true;
    };
    let v_ytol = _mm256_set1_ps(-2e-6_f32 * (1.0 + ymax));
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let t_mask: u32 = (1u32 << nl) - 1;
        let m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(yv[t], v_ytol)) as u32) & t_mask;
        if m != 0 {
            return true;
        }
    }
    false
}

/// Multiply `vtx.bt^T * a` using 32-byte aligned AVX2 2-way ILP loads across `T` tiles.
#[inline(always)]
pub(crate) unsafe fn matvec_bt_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    a: &[f32; CAP],
    p_dyn: usize,
) -> [f32; CAP] {
    let p = eff_p::<P_FIXED>(p_dyn);
    debug_assert!(p >= 2);
    let mut w = [0.0f32; CAP];
    let mut w0 = [_mm256_setzero_ps(); T];
    let mut w1 = [_mm256_setzero_ps(); T];
    let a0 = _mm256_set1_ps(a[0]);
    let a1 = _mm256_set1_ps(a[1]);
    let p0 = vtx.bt.get_unchecked(0).as_ptr();
    let p1 = vtx.bt.get_unchecked(1).as_ptr();
    for t in 0..T {
        let off = 8 * t;
        w0[t] = _mm256_mul_ps(_mm256_load_ps(p0.add(off)), a0);
        w1[t] = _mm256_mul_ps(_mm256_load_ps(p1.add(off)), a1);
    }
    let mut j = 2usize;
    while j + 1 < p {
        let aj0 = _mm256_set1_ps(*a.get_unchecked(j));
        let aj1 = _mm256_set1_ps(*a.get_unchecked(j + 1));
        let r0 = vtx.bt.get_unchecked(j).as_ptr();
        let r1 = vtx.bt.get_unchecked(j + 1).as_ptr();
        for t in 0..T {
            let off = 8 * t;
            w0[t] = _mm256_fmadd_ps(_mm256_load_ps(r0.add(off)), aj0, w0[t]);
            w1[t] = _mm256_fmadd_ps(_mm256_load_ps(r1.add(off)), aj1, w1[t]);
        }
        j += 2;
    }
    if j < p {
        let aj0 = _mm256_set1_ps(*a.get_unchecked(j));
        let r0 = vtx.bt.get_unchecked(j).as_ptr();
        for t in 0..T {
            let off = 8 * t;
            w0[t] = _mm256_fmadd_ps(_mm256_load_ps(r0.add(off)), aj0, w0[t]);
        }
    }
    for t in 0..T {
        _mm256_storeu_ps(w.as_mut_ptr().add(8 * t), _mm256_add_ps(w0[t], w1[t]));
    }
    w
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn refactorize_vtx_avx2<const T: usize, const CAP: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    p: usize,
) -> bool {
    let (hs32, box_pos32, box_neg32, m) = (ctx.hs32, ctx.box_pos32, ctx.box_neg32, ctx.m_poly);
    let a32_ptr = hs32.a_cols.as_ptr();
    let cs = hs32.q_pad;
    let mut mat = [[0.0f32; CAP]; CAP];
    let mut inv = [[0.0f32; CAP]; CAP];
    let mut rhs = [0.0f32; CAP];
    for k in 0..p {
        inv[k][k] = 1.0;
        let r = vtx.basis[k] as usize;
        if r < m {
            for j in 0..p {
                mat[k][j] = *a32_ptr.add(j * cs + r);
            }
            rhs[k] = *hs32.b.get_unchecked(r);
        } else {
            let o = r - m;
            let dim = o >> 1;
            let is_pos = (o & 1) == 0;
            mat[k][dim] = if is_pos { 1.0 } else { -1.0 };
            rhs[k] = if is_pos {
                box_pos32[dim]
            } else {
                box_neg32[dim]
            };
        }
    }

    for col in 0..p {
        let mut piv_r = col;
        let mut max_v = mat[col][col].abs();
        for i in (col + 1)..p {
            let v = mat[i][col].abs();
            if v > max_v {
                max_v = v;
                piv_r = i;
            }
        }
        if !max_v.is_finite() || max_v < 1e-7_f32 {
            return false;
        }
        if piv_r != col {
            mat.swap(col, piv_r);
            inv.swap(col, piv_r);
        }
        let vp = _mm256_set1_ps(1.0f32 / mat[col][col]);
        let t_start = col >> 3;
        for t in t_start..T {
            let off = 8 * t;
            let a_piv = _mm256_mul_ps(_mm256_loadu_ps(mat[col].as_ptr().add(off)), vp);
            _mm256_storeu_ps(mat[col].as_mut_ptr().add(off), a_piv);
        }
        for t in 0..T {
            let off = 8 * t;
            let b_piv = _mm256_mul_ps(_mm256_loadu_ps(inv[col].as_ptr().add(off)), vp);
            _mm256_storeu_ps(inv[col].as_mut_ptr().add(off), b_piv);
        }

        for i in 0..p {
            if i == col {
                continue;
            }
            let m_val = mat[i][col];
            if !m_val.is_finite() {
                return false;
            }
            if m_val != 0.0 {
                let vm = _mm256_set1_ps(-m_val);
                for t in t_start..T {
                    let off = 8 * t;
                    let res = _mm256_fmadd_ps(
                        vm,
                        _mm256_loadu_ps(mat[col].as_ptr().add(off)),
                        _mm256_loadu_ps(mat[i].as_ptr().add(off)),
                    );
                    _mm256_storeu_ps(mat[i].as_mut_ptr().add(off), res);
                }
                for t in 0..T {
                    let off = 8 * t;
                    let res = _mm256_fmadd_ps(
                        vm,
                        _mm256_loadu_ps(inv[col].as_ptr().add(off)),
                        _mm256_loadu_ps(inv[i].as_ptr().add(off)),
                    );
                    _mm256_storeu_ps(inv[i].as_mut_ptr().add(off), res);
                }
            }
        }
    }

    let mut rhs_v = [_mm256_setzero_ps(); T];
    for t in 0..T {
        rhs_v[t] = _mm256_loadu_ps(rhs.as_ptr().add(8 * t));
    }
    let mut nrm2_v = [_mm256_setzero_ps(); T];
    vtx.x = [0.0; CAP];
    for j in 0..p {
        let mut x_acc = _mm256_setzero_ps();
        for t in 0..T {
            let off = 8 * t;
            let r_v = _mm256_loadu_ps(inv[j].as_ptr().add(off));
            _mm256_store_ps(vtx.bt[j].as_mut_ptr().add(off), r_v);
            nrm2_v[t] = _mm256_fmadd_ps(r_v, r_v, nrm2_v[t]);
            x_acc = _mm256_fmadd_ps(r_v, rhs_v[t], x_acc);
        }
        vtx.x[j] = hsum256_ps(x_acc);
    }
    for t in 0..T {
        _mm256_store_ps(vtx.nrm2.as_mut_ptr().add(8 * t), nrm2_v[t]);
    }
    for k in p..CAP {
        vtx.nrm2[k] = 1.0;
    }
    for j in 0..p {
        if !vtx.x[j].is_finite() || !vtx.nrm2[j].is_finite() {
            return false;
        }
    }
    vtx.piv_since = 0;
    vtx.sl_n = u8::MAX;
    vtx.sl_age = 0;
    vtx.cone_scanned = false;
    vtx.dom_scanned = false;
    vtx.nrm_valid = true;
    vtx.valid = true;
    true
}

#[derive(Copy, Clone)]
struct PriceTol32 {
    xtol: __m256,
    eps: __m256,
    abs_m: __m256,
    min_f: __m256,
}

#[derive(Copy, Clone)]
struct BoxRatio32<const T: usize> {
    rbox: [__m256; T],
    adbox: [__m256; T],
    neg_bm: u32,
    best: f32,
}

#[inline(always)]
unsafe fn price_blocks_small_avx2<const CAP: usize, const P_FIXED: usize, const NB: usize>(
    x: &[f32; CAP],
    sl_raw: &mut [f32; 32],
    ctx: &SimplexCtx32<'_, CAP>,
    tol: PriceTol32,
    neg_inf: __m256,
    p_dyn: usize,
) -> (f32, usize) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let (kc_ptr, kb_ptr, ks) = (ctx.kc.as_ptr(), ctx.kb.as_ptr(), ctx.ks);
    let ax = soa_dot_nb_f32_avx2::<CAP, P_FIXED, NB>(kc_ptr, ks, x, p);
    let sl_ptr = sl_raw.as_mut_ptr();
    let mut cand = [neg_inf; NB];
    for b in 0..NB {
        let bv = _mm256_loadu_ps(kb_ptr.add(b * 8));
        let sv = _mm256_sub_ps(bv, ax[b]);
        _mm256_store_ps(sl_ptr.add(b * 8), sv);
        let vv = _mm256_xor_ps(sv, tol.abs_m);
        let tv = _mm256_max_ps(
            tol.min_f,
            _mm256_fmadd_ps(tol.eps, _mm256_andnot_ps(tol.abs_m, bv), tol.xtol),
        );
        cand[b] = _mm256_blendv_ps(neg_inf, vv, _mm256_cmp_ps::<_CMP_GT_OQ>(vv, tv));
    }
    let mut vmax = cand[0];
    for b in 1..NB {
        vmax = _mm256_max_ps(vmax, cand[b]);
    }
    let bv = hmax256_ps(vmax);
    if bv == f32::NEG_INFINITY || !bv.is_finite() {
        return (bv, usize::MAX);
    }
    let bvv = _mm256_set1_ps(bv);
    for b in 0..NB {
        let m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(cand[b], bvv)) as u32;
        if m != 0 {
            return (bv, b * 8 + m.trailing_zeros() as usize);
        }
    }
    (bv, usize::MAX)
}

#[inline(always)]
unsafe fn eval_box_viol_tile_avx2<const T: usize, const CAP: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    tol: PriceTol32,
    t: usize,
) -> (__m256, __m256, __m256, __m256) {
    let off = 8 * t;
    let xo = _mm256_load_ps(vtx.x.as_ptr().add(off));
    let bu = _mm256_loadu_ps(ctx.box_pos32.as_ptr().add(off));
    let bl = _mm256_loadu_ps(ctx.box_neg32.as_ptr().add(off));
    let vu = _mm256_sub_ps(xo, bu);
    let vl = _mm256_sub_ps(_mm256_xor_ps(xo, tol.abs_m), bl);
    let thr_u = _mm256_max_ps(
        tol.min_f,
        _mm256_fmadd_ps(tol.eps, _mm256_andnot_ps(tol.abs_m, bu), tol.xtol),
    );
    let thr_l = _mm256_max_ps(
        tol.min_f,
        _mm256_fmadd_ps(tol.eps, _mm256_andnot_ps(tol.abs_m, bl), tol.xtol),
    );
    (vu, vl, thr_u, thr_l)
}

#[inline(always)]
pub(crate) unsafe fn price_kept_violated_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    x_inf: f32,
    use_bland: bool,
    p_dyn: usize,
) -> Option<(usize, f32, usize)> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let (kept, kc_ptr, kb_ptr, ks) = (ctx.kept_poly, ctx.kc.as_ptr(), ctx.kb.as_ptr(), ctx.ks);
    let box_basis_id = ctx.box_basis_id;
    let n_kept = kept.len();
    let nb = (n_kept + 7) >> 3;
    let tol = PriceTol32 {
        xtol: _mm256_set1_ps((2.0 * f32::EPSILON * (p as f32)) * x_inf),
        eps: _mm256_set1_ps(8e-6_f32),
        abs_m: _mm256_set1_ps(-0.0f32),
        min_f: _mm256_set1_ps(1e-12_f32),
    };

    if !use_bland && nb <= 4 {
        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let (poly_best, poly_ki) = match nb {
            1 => price_blocks_small_avx2::<CAP, P_FIXED, 1>(
                &vtx.x,
                &mut vtx.sl_raw,
                ctx,
                tol,
                neg_inf,
                p,
            ),
            2 => price_blocks_small_avx2::<CAP, P_FIXED, 2>(
                &vtx.x,
                &mut vtx.sl_raw,
                ctx,
                tol,
                neg_inf,
                p,
            ),
            3 => price_blocks_small_avx2::<CAP, P_FIXED, 3>(
                &vtx.x,
                &mut vtx.sl_raw,
                ctx,
                tol,
                neg_inf,
                p,
            ),
            4 => price_blocks_small_avx2::<CAP, P_FIXED, 4>(
                &vtx.x,
                &mut vtx.sl_raw,
                ctx,
                tol,
                neg_inf,
                p,
            ),
            _ => (f32::NEG_INFINITY, usize::MAX),
        };

        let mut cu = [neg_inf; T];
        let mut cl = [neg_inf; T];
        let mut max_u_v = neg_inf;
        let mut max_l_v = neg_inf;
        for t in 0..T {
            let nl = tile_active_lanes(p, t);
            if nl == 0 {
                break;
            }
            let (vu, vl, thr_u, thr_l) = eval_box_viol_tile_avx2::<T, CAP>(vtx, ctx, tol, t);
            let mut cu_t = _mm256_blendv_ps(neg_inf, vu, _mm256_cmp_ps::<_CMP_GT_OQ>(vu, thr_u));
            let mut cl_t = _mm256_blendv_ps(neg_inf, vl, _mm256_cmp_ps::<_CMP_GT_OQ>(vl, thr_l));
            if nl < 8 {
                let pv = tile_valid_mask_ps(nl);
                cu_t = _mm256_blendv_ps(neg_inf, cu_t, pv);
                cl_t = _mm256_blendv_ps(neg_inf, cl_t, pv);
            }
            cu[t] = cu_t;
            cl[t] = cl_t;
            max_u_v = _mm256_max_ps(max_u_v, cu_t);
            max_l_v = _mm256_max_ps(max_l_v, cl_t);
        }
        let mu = hmax256_ps(max_u_v);
        let ml = hmax256_ps(max_l_v);
        let box_best = mu.max(ml);
        if poly_best == f32::NEG_INFINITY && box_best == f32::NEG_INFINITY {
            if nb > 0 {
                vtx.sl_n = n_kept as u8;
                vtx.sl_age = 0;
            }
            return None;
        }
        if box_best > poly_best && box_best.is_finite() {
            let (use_u, mv, side_off) = if mu >= ml {
                (true, mu, 0)
            } else {
                (false, ml, 1)
            };
            let v_mv = _mm256_set1_ps(mv);
            for t in 0..T {
                let nl = tile_active_lanes(p, t);
                if nl == 0 {
                    break;
                }
                let cv = if use_u { cu[t] } else { cl[t] };
                let t_mask: u32 = (1u32 << nl) - 1;
                let msk =
                    (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(cv, v_mv)) as u32) & t_mask;
                if msk != 0 {
                    let dim = 8 * t + msk.trailing_zeros() as usize;
                    let r_box = box_basis_id[dim][side_off] as usize;
                    if !vtx.is_in_basis::<P_FIXED>(r_box, p) {
                        return Some((r_box, box_best, usize::MAX));
                    }
                    break;
                }
            }
        } else if poly_ki < n_kept && poly_best.is_finite() {
            let r_poly = *kept.get_unchecked(poly_ki);
            if !vtx.is_in_basis::<P_FIXED>(r_poly, p) {
                return Some((r_poly, poly_best, poly_ki));
            }
        }
    }

    let mut enter_opt = None;
    let mut v_best = _mm256_set1_ps(0.0f32);
    let mut v_buf = [0.0f32; 8];
    let xv_t1 = hoist_v8_ps::<T, P_FIXED>(vtx.x.as_ptr());
    for blk in 0..nb {
        let base = blk * 8;
        let v_ax = soa_dot8_f32_avx2::<T, P_FIXED>(kc_ptr, ks, base, vtx.x.as_ptr(), &xv_t1, p);
        let v_b = _mm256_loadu_ps(kb_ptr.add(base));
        let v_s = _mm256_sub_ps(v_b, v_ax);
        if nb <= 4 {
            _mm256_store_ps(vtx.sl_raw.as_mut_ptr().add(base), v_s);
        }
        let v_viol = _mm256_xor_ps(v_s, tol.abs_m);
        let thr_base = _mm256_max_ps(
            tol.min_f,
            _mm256_fmadd_ps(tol.eps, _mm256_andnot_ps(tol.abs_m, v_b), tol.xtol),
        );
        let thr = if use_bland {
            thr_base
        } else {
            _mm256_max_ps(thr_base, v_best)
        };
        let mut msk = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v_viol, thr)) as u32;
        if msk != 0 {
            _mm256_storeu_ps(v_buf.as_mut_ptr(), v_viol);
            while msk != 0 {
                let l = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let ki = base + l;
                if ki < n_kept {
                    let r = *kept.get_unchecked(ki);
                    if !vtx.is_in_basis::<P_FIXED>(r, p) {
                        update_price_enter(&mut enter_opt, r, v_buf[l], ki, use_bland);
                    }
                }
            }
            if !use_bland {
                if let Some((_, bv, _)) = enter_opt {
                    v_best = _mm256_set1_ps(bv);
                }
            }
        }
    }
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let t_mask: u32 = (1u32 << nl) - 1;
        let (vu, vl, thr_u, thr_l) = eval_box_viol_tile_avx2::<T, CAP>(vtx, ctx, tol, t);
        for (v_side, thr_side, side_off) in [(vu, thr_u, 0usize), (vl, thr_l, 1usize)] {
            let cmp = if use_bland {
                thr_side
            } else {
                _mm256_max_ps(thr_side, v_best)
            };
            let mut m =
                (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v_side, cmp)) as u32) & t_mask;
            if m != 0 {
                _mm256_storeu_ps(v_buf.as_mut_ptr(), v_side);
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let dim = 8 * t + l;
                    let r_box = box_basis_id[dim][side_off] as usize;
                    if !vtx.is_in_basis::<P_FIXED>(r_box, p) {
                        update_price_enter(&mut enter_opt, r_box, v_buf[l], usize::MAX, use_bland);
                    }
                }
                if !use_bland {
                    if let Some((_, bv, _)) = enter_opt {
                        v_best = _mm256_set1_ps(bv);
                    }
                }
            }
        }
    }
    if enter_opt.is_none() && nb > 0 && nb <= 4 {
        vtx.sl_n = n_kept as u8;
        vtx.sl_age = 0;
    }
    enter_opt
}

#[inline(always)]
unsafe fn box_ratio_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    dd: &[__m256; T],
    v_dir_floor: __m256,
    p_dyn: usize,
) -> BoxRatio32<T> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let zero = _mm256_setzero_ps();
    let inf = _mm256_set1_ps(f32::INFINITY);
    let sg = _mm256_set1_ps(-0.0f32);
    let mut rbox = [inf; T];
    let mut adbox = [zero; T];
    let mut neg_bm: u32 = 0;
    let mut min_v = inf;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let off = 8 * t;
        let xo = _mm256_load_ps(vtx.x.as_ptr().add(off));
        let ng = _mm256_cmp_ps::<_CMP_LT_OQ>(dd[t], zero);
        neg_bm |= (_mm256_movemask_ps(ng) as u32) << off;
        let bu = _mm256_loadu_ps(ctx.box_pos32.as_ptr().add(off));
        let bl = _mm256_loadu_ps(ctx.box_neg32.as_ptr().add(off));
        let sb = _mm256_max_ps(
            zero,
            _mm256_blendv_ps(_mm256_sub_ps(bu, xo), _mm256_add_ps(bl, xo), ng),
        );
        let ad_t = _mm256_andnot_ps(sg, dd[t]);
        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(ad_t, v_dir_floor);
        let mut r_t = _mm256_blendv_ps(inf, _mm256_div_ps(sb, ad_t), gt);
        if nl < 8 {
            r_t = _mm256_blendv_ps(inf, r_t, tile_valid_mask_ps(nl));
        }
        rbox[t] = r_t;
        adbox[t] = ad_t;
        min_v = _mm256_min_ps(min_v, r_t);
    }
    BoxRatio32 {
        rbox,
        adbox,
        neg_bm,
        best: hmin256_ps(min_v),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn select_band_enter_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const RC: usize,
>(
    ctx: &SimplexCtx32<'_, CAP>,
    br: BoxRatio32<T>,
    r_v: &[__m256; RC],
    ad_v: &[__m256; RC],
    nb: usize,
    best_r: f32,
    use_bland: bool,
    p_dyn: usize,
) -> Option<(usize, usize)> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let kept = ctx.kept_poly;
    let n_kept = kept.len();
    let best = br.best.min(best_r);
    if !best.is_finite() {
        return None;
    }
    let band = best + 1e-5_f32 * best.abs() + 1e-12_f32;
    let v_band = _mm256_set1_ps(band);
    let mut bmask: u32 = if br.best <= band {
        let mut bm: u32 = 0;
        for t in 0..T {
            let nl = tile_active_lanes(p, t);
            if nl == 0 {
                break;
            }
            let t_mask: u32 = (1u32 << nl) - 1;
            bm |= ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(br.rbox[t], v_band)) as u32)
                & t_mask)
                << (8 * t);
        }
        bm
    } else {
        0
    };
    let mut rmask = if nb > 0 && best_r <= band {
        let mut m_bits = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(r_v[0], v_band)) as u32;
        if RC >= 2 && nb >= 2 {
            m_bits |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(r_v[1], v_band)) as u32) << 8;
        }
        if RC >= 3 && nb >= 3 {
            m_bits |=
                (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(r_v[2], v_band)) as u32) << 16;
        }
        if RC >= 4 && nb >= 4 {
            m_bits |=
                (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(r_v[3], v_band)) as u32) << 24;
        }
        let n_mask = if n_kept >= 32 {
            u32::MAX
        } else {
            (1u32 << n_kept) - 1
        };
        m_bits & n_mask
    } else {
        0
    };

    if bmask == 0 && rmask != 0 && (rmask & (rmask - 1)) == 0 {
        let ki = rmask.trailing_zeros() as usize;
        return Some((*kept.get_unchecked(ki), ki));
    }
    if rmask == 0 && bmask != 0 && (bmask & (bmask - 1)) == 0 {
        let j = bmask.trailing_zeros() as usize;
        let side = usize::from(((br.neg_bm >> j) & 1) != 0);
        return Some((ctx.box_basis_id[j][side] as usize, usize::MAX));
    }

    let mut enter_opt = None;
    let mut best_alpha = 0.0f32;
    if bmask != 0 {
        let mut ad_box = [0.0f32; CAP];
        for t in 0..T {
            _mm256_storeu_ps(ad_box.as_mut_ptr().add(8 * t), br.adbox[t]);
        }
        while bmask != 0 {
            let j = bmask.trailing_zeros() as usize;
            bmask &= bmask - 1;
            let side = usize::from(((br.neg_bm >> j) & 1) != 0);
            update_band_enter(
                &mut enter_opt,
                &mut best_alpha,
                ctx.box_basis_id[j][side] as usize,
                usize::MAX,
                ad_box[j],
                use_bland,
            );
        }
    }
    if nb > 0 && rmask != 0 {
        let mut ad_a = [0.0f32; 32];
        _mm256_storeu_ps(ad_a.as_mut_ptr(), ad_v[0]);
        if RC >= 2 && nb >= 2 {
            _mm256_storeu_ps(ad_a.as_mut_ptr().add(8), ad_v[1]);
        }
        if RC >= 3 && nb >= 3 {
            _mm256_storeu_ps(ad_a.as_mut_ptr().add(16), ad_v[2]);
        }
        if RC >= 4 && nb >= 4 {
            _mm256_storeu_ps(ad_a.as_mut_ptr().add(24), ad_v[3]);
        }
        while rmask != 0 {
            let ki = rmask.trailing_zeros() as usize;
            rmask &= rmask - 1;
            update_band_enter(
                &mut enter_opt,
                &mut best_alpha,
                *kept.get_unchecked(ki),
                ki,
                ad_a[ki],
                use_bland,
            );
        }
    }
    enter_opt
}

#[inline(always)]
fn update_band_enter(
    enter_opt: &mut Option<(usize, usize)>,
    best_alpha: &mut f32,
    r: usize,
    ki: usize,
    alpha: f32,
    use_bland: bool,
) {
    let better = match *enter_opt {
        None => true,
        Some((pr, _)) => {
            if use_bland {
                r < pr
            } else {
                alpha > *best_alpha
            }
        }
    };
    if better {
        *enter_opt = Some((r, ki));
        *best_alpha = alpha;
    }
}

/// Shared helper: minimum centered `f32` slack across the `p` active basis constraints.
#[inline(always)]
unsafe fn basis_min_slack_f32<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    m_poly: usize,
    hs32_b: &[f32],
    box_pos32: &[f32; CAP],
    box_neg32: &[f32; CAP],
    p_dyn: usize,
) -> f32 {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut s_bas_raw = f32::INFINITY;
    for k in 0..p {
        let rb = vtx.basis[k] as usize;
        let sl_k = if rb < m_poly {
            *hs32_b.get_unchecked(rb)
        } else {
            let o = rb - m_poly;
            if (o & 1) == 0 {
                box_pos32[o >> 1]
            } else {
                box_neg32[o >> 1]
            }
        };
        if !sl_k.is_finite() {
            return 0.0;
        }
        if sl_k < s_bas_raw {
            s_bas_raw = sl_k;
        }
    }
    if s_bas_raw.is_finite() {
        s_bas_raw
    } else {
        0.0
    }
}

/// Outlined 2-block (16-row) unrolled incremental-slack primal ratio test for large kept sets (`n_kept >= 33`).
///
/// When `need_s == false`, reads cached slacks from `kept_sl_buf` and computes ONLY `ad = A * d`
/// using 2-way `j += 2` ILP, halving FMA and memory traffic on `p = 10..20`.
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn ratio_kept_inc_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    d: &[f32; CAP],
    dv: &[__m256; T],
    dir_floor: f32,
    use_bland: bool,
    need_s: bool,
    kept_sl_buf: &mut [f32],
    kept_ad_buf: &mut [f32],
    p_dyn: usize,
) -> Option<(usize, usize)> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let (kept, kc_ptr, kb_ptr, ks) = (ctx.kept_poly, ctx.kc.as_ptr(), ctx.kb.as_ptr(), ctx.ks);
    let n_kept = kept.len();
    let nb = (n_kept + 7) >> 3;
    debug_assert!(nb >= 5 && kept_sl_buf.len() >= nb * 8 && kept_ad_buf.len() >= nb * 8);

    let v_zero = _mm256_setzero_ps();
    let v_inf = _mm256_set1_ps(f32::INFINITY);
    let v_dir_floor = _mm256_set1_ps(dir_floor);
    let br = box_ratio_avx2::<T, CAP, P_FIXED>(vtx, ctx, dv, v_dir_floor, p);

    vtx.sl_n = u8::MAX;
    let mut enter_opt = None;
    let mut min_t = f32::INFINITY;
    let mut best_alpha = 0.0f32;
    if br.best.is_finite() {
        let mut t_box = [0.0f32; CAP];
        let mut ad_box = [0.0f32; CAP];
        for t in 0..T {
            _mm256_storeu_ps(t_box.as_mut_ptr().add(8 * t), br.rbox[t]);
            _mm256_storeu_ps(ad_box.as_mut_ptr().add(8 * t), br.adbox[t]);
        }
        for j in 0..p {
            if t_box[j].is_finite() {
                let side = usize::from(((br.neg_bm >> j) & 1) != 0);
                let r = ctx.box_basis_id[j][side] as usize;
                update_enter_ratio(
                    &mut enter_opt,
                    &mut min_t,
                    &mut best_alpha,
                    r,
                    usize::MAX,
                    t_box[j],
                    ad_box[j],
                    use_bland,
                );
            }
        }
    }
    let (mut v_band, mut v_band_guard) = if min_t.is_finite() {
        let b = min_t + 1e-5_f32 * min_t.abs() + 1e-12_f32;
        (_mm256_set1_ps(b), _mm256_set1_ps(b * 1.000002_f32))
    } else {
        (v_inf, v_inf)
    };
    let mut t_lanes = [0.0f32; 8];
    let mut ad_lanes = [0.0f32; 8];
    let sl_ptr = kept_sl_buf.as_mut_ptr();
    let ad_ptr = kept_ad_buf.as_mut_ptr();

    macro_rules! process_blk_ratio {
        ($base:expr, $v_ad:expr, $v_s_raw:expr, $upd_blk:block) => {{
            let gt_m = _mm256_cmp_ps::<_CMP_GT_OQ>($v_ad, v_dir_floor);
            if _mm256_movemask_ps(gt_m) != 0 {
                let v_s = _mm256_max_ps(v_zero, $v_s_raw);
                let cand_m = _mm256_and_ps(
                    gt_m,
                    _mm256_cmp_ps::<_CMP_LE_OQ>(v_s, _mm256_mul_ps(v_band_guard, $v_ad)),
                );
                if _mm256_movemask_ps(cand_m) != 0 {
                    let v_t = _mm256_blendv_ps(v_inf, _mm256_div_ps(v_s, $v_ad), gt_m);
                    let mut msk =
                        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(v_t, v_band)) as u32;
                    if msk != 0 {
                        _mm256_storeu_ps(t_lanes.as_mut_ptr(), v_t);
                        _mm256_storeu_ps(ad_lanes.as_mut_ptr(), $v_ad);
                        while msk != 0 {
                            let l = msk.trailing_zeros() as usize;
                            msk &= msk - 1;
                            let ki = $base + l;
                            if ki < n_kept {
                                let r = *kept.get_unchecked(ki);
                                if !vtx.is_in_basis::<P_FIXED>(r, p) {
                                    update_enter_ratio(
                                        &mut enter_opt,
                                        &mut min_t,
                                        &mut best_alpha,
                                        r,
                                        ki,
                                        t_lanes[l],
                                        ad_lanes[l],
                                        use_bland,
                                    );
                                }
                            }
                        }
                        $upd_blk
                    }
                }
            }
        }};
        ($base:expr, $v_ad:expr, $v_s_raw:expr) => {
            process_blk_ratio!($base, $v_ad, $v_s_raw, {
                if min_t.is_finite() {
                    let b = min_t + 1e-5_f32 * min_t.abs() + 1e-12_f32;
                    v_band = _mm256_set1_ps(b);
                    v_band_guard = _mm256_set1_ps(b * 1.000002_f32);
                }
            })
        };
    }

    let mut blk = 0usize;
    if need_s {
        while blk + 2 <= nb {
            let base = blk * 8;
            let (ax0, ax1, ad0, ad1) =
                soa_dot16_dual_f32_avx2::<P_FIXED>(kc_ptr, ks, base, vtx.x.as_ptr(), d.as_ptr(), p);
            let s0 = _mm256_sub_ps(_mm256_loadu_ps(kb_ptr.add(base)), ax0);
            let s1 = _mm256_sub_ps(_mm256_loadu_ps(kb_ptr.add(base + 8)), ax1);
            _mm256_storeu_ps(sl_ptr.add(base), s0);
            _mm256_storeu_ps(sl_ptr.add(base + 8), s1);
            _mm256_storeu_ps(ad_ptr.add(base), ad0);
            _mm256_storeu_ps(ad_ptr.add(base + 8), ad1);
            process_blk_ratio!(base, ad0, s0);
            process_blk_ratio!(base + 8, ad1, s1);
            blk += 2;
        }
        if blk < nb {
            let base = blk * 8;
            let (ax, ad) =
                soa_dot8_dual_f32_avx2::<P_FIXED>(kc_ptr, ks, base, vtx.x.as_ptr(), d.as_ptr(), p);
            let s = _mm256_sub_ps(_mm256_loadu_ps(kb_ptr.add(base)), ax);
            _mm256_storeu_ps(sl_ptr.add(base), s);
            _mm256_storeu_ps(ad_ptr.add(base), ad);
            process_blk_ratio!(base, ad, s, {});
        }
    } else {
        let dv_t1 = hoist_v8_ps::<T, P_FIXED>(d.as_ptr());
        while blk + 2 <= nb {
            let base = blk * 8;
            let (ad0, ad1) =
                soa_dot16_f32_avx2::<T, P_FIXED>(kc_ptr, ks, base, d.as_ptr(), &dv_t1, p);
            _mm256_storeu_ps(ad_ptr.add(base), ad0);
            _mm256_storeu_ps(ad_ptr.add(base + 8), ad1);
            let s0 = _mm256_loadu_ps(sl_ptr.add(base));
            let s1 = _mm256_loadu_ps(sl_ptr.add(base + 8));
            process_blk_ratio!(base, ad0, s0);
            process_blk_ratio!(base + 8, ad1, s1);
            blk += 2;
        }
        if blk < nb {
            let base = blk * 8;
            let ad = soa_dot8_f32_avx2::<T, P_FIXED>(kc_ptr, ks, base, d.as_ptr(), &dv_t1, p);
            _mm256_storeu_ps(ad_ptr.add(base), ad);
            let s = _mm256_loadu_ps(sl_ptr.add(base));
            process_blk_ratio!(base, ad, s, {});
        }
    }
    enter_opt
}

/// Cold fallback ratio test excluding all rows currently in `vtx.basis`.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn ratio_kept_excl_basis_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    d: &[f32; CAP],
    dir_floor: f32,
    use_bland: bool,
    p_dyn: usize,
) -> Option<(usize, usize)> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut enter_opt = None;
    let mut min_t = f32::INFINITY;
    let mut best_alpha = 0.0f32;
    for j in 0..p {
        let dj = d[j];
        let ad = dj.abs();
        if ad > dir_floor {
            let neg = dj < 0.0;
            let r = ctx.box_basis_id[j][usize::from(neg)] as usize;
            if !vtx.is_in_basis::<P_FIXED>(r, p) {
                let s = if neg {
                    (ctx.box_neg32[j] + vtx.x[j]).max(0.0)
                } else {
                    (ctx.box_pos32[j] - vtx.x[j]).max(0.0)
                };
                update_enter_ratio(
                    &mut enter_opt,
                    &mut min_t,
                    &mut best_alpha,
                    r,
                    usize::MAX,
                    s / ad,
                    ad,
                    use_bland,
                );
            }
        }
    }
    let n_kept = ctx.kept_poly.len();
    let ks = ctx.ks;
    for ki in 0..n_kept {
        let r = *ctx.kept_poly.get_unchecked(ki);
        if vtx.is_in_basis::<P_FIXED>(r, p) {
            continue;
        }
        let mut ad = 0.0f32;
        let mut ax = 0.0f32;
        for j in 0..p {
            let aij = *ctx.kc.get_unchecked(j * ks + ki);
            ad = fma_f32_avx2(aij, d[j], ad);
            ax = fma_f32_avx2(aij, vtx.x[j], ax);
        }
        if ad > dir_floor {
            let s = (*ctx.kb.get_unchecked(ki) - ax).max(0.0);
            update_enter_ratio(
                &mut enter_opt,
                &mut min_t,
                &mut best_alpha,
                r,
                ki,
                s / ad,
                ad,
                use_bland,
            );
        }
    }
    enter_opt
}

#[inline(always)]
unsafe fn gather_bt_col_tile_ps<const T: usize, const CAP: usize, const P_FIXED: usize>(
    bt: &[[f32; CAP]; CAP],
    k: usize,
    p_dyn: usize,
) -> [__m256; T] {
    let p = eff_p::<P_FIXED>(p_dyn);
    debug_assert!(k < CAP);
    let mut out = [_mm256_setzero_ps(); T];
    for t in 0..T {
        let b = 8 * t;
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let c0 = *bt.get_unchecked(b).get_unchecked(k);
        let c1 = if nl > 1 {
            *bt.get_unchecked(b + 1).get_unchecked(k)
        } else {
            0.0
        };
        let c2 = if nl > 2 {
            *bt.get_unchecked(b + 2).get_unchecked(k)
        } else {
            0.0
        };
        let c3 = if nl > 3 {
            *bt.get_unchecked(b + 3).get_unchecked(k)
        } else {
            0.0
        };
        let c4 = if nl > 4 {
            *bt.get_unchecked(b + 4).get_unchecked(k)
        } else {
            0.0
        };
        let c5 = if nl > 5 {
            *bt.get_unchecked(b + 5).get_unchecked(k)
        } else {
            0.0
        };
        let c6 = if nl > 6 {
            *bt.get_unchecked(b + 6).get_unchecked(k)
        } else {
            0.0
        };
        let c7 = if nl > 7 {
            *bt.get_unchecked(b + 7).get_unchecked(k)
        } else {
            0.0
        };
        out[t] = _mm256_setr_ps(c0, c1, c2, c3, c4, c5, c6, c7);
    }
    out
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pivot_vtx_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const UPDATE_NRM: bool,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    leave_k: usize,
    enter_orig: u16,
    delta_rhs: f32,
    piv: f32,
    wv: &[__m256; T],
    bt_col_opt: Option<&[__m256; T]>,
    yk_leave_opt: Option<f32>,
    p_dyn: usize,
) -> Option<f32> {
    let p = eff_p::<P_FIXED>(p_dyn);
    debug_assert!(leave_k < p && p <= CAP);
    if !piv.is_finite() || piv.abs() < 1e-7_f32 || !delta_rhs.is_finite() {
        return None;
    }
    let inv_piv = 1.0_f32 / piv;
    let bt_col = match bt_col_opt {
        Some(c) => *c,
        None => gather_bt_col_tile_ps::<T, CAP, P_FIXED>(&vtx.bt, leave_k, p),
    };
    let v_step = _mm256_set1_ps(delta_rhs * inv_piv);
    let v_zero = _mm256_setzero_ps();
    let mut all_fin = true;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let off = 8 * t;
        let new_x = _mm256_fmadd_ps(v_step, bt_col[t], _mm256_load_ps(vtx.x.as_ptr().add(off)));
        _mm256_store_ps(vtx.x.as_mut_ptr().add(off), new_x);
        let fin = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(
            _mm256_sub_ps(new_x, new_x),
            v_zero,
        )) as u32;
        let t_mask: u32 = (1u32 << nl) - 1;
        if (fin & t_mask) != t_mask {
            all_fin = false;
        }
    }

    let v_inv_piv = _mm256_set1_ps(inv_piv);
    let mut col_buf = [0.0f32; CAP];
    for t in 0..T {
        _mm256_storeu_ps(
            col_buf.as_mut_ptr().add(8 * t),
            _mm256_mul_ps(bt_col[t], v_inv_piv),
        );
    }

    let lv_t = leave_k >> 3;
    let lv_l = leave_k & 7;
    let km = _mm256_castsi256_ps(_mm256_load_si256(
        LANE_MASK.0.get_unchecked(lv_l).as_ptr() as *const __m256i
    ));

    let mut nv0 = [v_zero; T];
    let mut nv1 = [v_zero; T];
    let mut j = 0usize;
    while j + 1 < p {
        let col0 = *col_buf.get_unchecked(j);
        let col1 = *col_buf.get_unchecked(j + 1);
        let v_neg0 = _mm256_set1_ps(-col0);
        let v_neg1 = _mm256_set1_ps(-col1);
        let v_pos0 = _mm256_set1_ps(col0);
        let v_pos1 = _mm256_set1_ps(col1);
        let p0 = vtx.bt.get_unchecked_mut(j).as_mut_ptr();
        let p1 = vtx.bt.get_unchecked_mut(j + 1).as_mut_ptr();
        for t in 0..T {
            let off = 8 * t;
            let wt = wv[t];
            let q0 = p0.add(off);
            let q1 = p1.add(off);
            let mut r0 = _mm256_fmadd_ps(v_neg0, wt, _mm256_load_ps(q0));
            let mut r1 = _mm256_fmadd_ps(v_neg1, wt, _mm256_load_ps(q1));
            if t == lv_t {
                r0 = _mm256_blendv_ps(r0, v_pos0, km);
                r1 = _mm256_blendv_ps(r1, v_pos1, km);
            }
            _mm256_store_ps(q0, r0);
            _mm256_store_ps(q1, r1);
            if UPDATE_NRM {
                nv0[t] = _mm256_fmadd_ps(r0, r0, nv0[t]);
                nv1[t] = _mm256_fmadd_ps(r1, r1, nv1[t]);
            }
        }
        j += 2;
    }
    if j < p {
        let col0 = *col_buf.get_unchecked(j);
        let v_neg0 = _mm256_set1_ps(-col0);
        let v_pos0 = _mm256_set1_ps(col0);
        let p0 = vtx.bt.get_unchecked_mut(j).as_mut_ptr();
        for t in 0..T {
            let off = 8 * t;
            let q0 = p0.add(off);
            let mut r0 = _mm256_fmadd_ps(v_neg0, wv[t], _mm256_load_ps(q0));
            if t == lv_t {
                r0 = _mm256_blendv_ps(r0, v_pos0, km);
            }
            _mm256_store_ps(q0, r0);
            if UPDATE_NRM {
                nv0[t] = _mm256_fmadd_ps(r0, r0, nv0[t]);
            }
        }
    }
    if UPDATE_NRM {
        let ones = _mm256_set1_ps(1.0_f32);
        for t in 0..T {
            let nl = tile_active_lanes(p, t);
            let mut nt = _mm256_add_ps(nv0[t], nv1[t]);
            if nl < 8 {
                nt = _mm256_blendv_ps(ones, nt, tile_valid_mask_ps(nl));
            }
            _mm256_store_ps(vtx.nrm2.as_mut_ptr().add(8 * t), nt);
        }
        vtx.nrm_valid = true;
    } else {
        vtx.nrm_valid = false;
    }

    let y_raw_lv = match yk_leave_opt {
        Some(y) => y,
        None => {
            let yv_t = _mm256_load_ps(vtx.yk.as_ptr().add(8 * lv_t));
            _mm256_cvtss_f32(_mm256_permutevar8x32_ps(
                yv_t,
                _mm256_set1_epi32(lv_l as i32),
            ))
        }
    };
    let y_lv = y_raw_lv * inv_piv;
    let v_ny = _mm256_set1_ps(-y_lv);
    let v_py = _mm256_set1_ps(y_lv);
    for t in 0..T {
        let py = vtx.yk.as_mut_ptr().add(8 * t);
        let mut new_yk = _mm256_fmadd_ps(v_ny, wv[t], _mm256_load_ps(py));
        if t == lv_t {
            new_yk = _mm256_blendv_ps(new_yk, v_py, km);
        }
        _mm256_store_ps(py, new_yk);
    }

    *vtx.basis.get_unchecked_mut(leave_k) = enter_orig;
    vtx.cone_scanned = false;
    vtx.dom_scanned = false;
    if all_fin {
        Some(inv_piv)
    } else {
        None
    }
}

/// Constant-index register-resident 2-block (16-row) 2-way ILP ratio test for `nb in 1..=4`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_kept_ratios_small_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const NB: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    d: &[f32; CAP],
    need_s: bool,
    v_dir_floor: __m256,
    s_raw: &mut [__m256; 4],
    ad_v: &mut [__m256; 4],
    r_v: &mut [__m256; 4],
    p_dyn: usize,
) -> f32 {
    let p = eff_p::<P_FIXED>(p_dyn);
    let (kc_ptr, kb_ptr, ks) = (ctx.kc.as_ptr(), ctx.kb.as_ptr(), ctx.ks);
    let zero = _mm256_setzero_ps();
    let inf = _mm256_set1_ps(f32::INFINITY);
    let ad = if need_s {
        let mut ax = [zero; NB];
        let mut ad = [zero; NB];
        let x0 = _mm256_set1_ps(*vtx.x.get_unchecked(0));
        let d0 = _mm256_set1_ps(*d.get_unchecked(0));
        for b in 0..NB {
            let ab = _mm256_loadu_ps(kc_ptr.add(b * 8));
            ax[b] = _mm256_mul_ps(ab, x0);
            ad[b] = _mm256_mul_ps(ab, d0);
        }
        for j in 1..p {
            let xj = _mm256_set1_ps(*vtx.x.get_unchecked(j));
            let dj = _mm256_set1_ps(*d.get_unchecked(j));
            let ptr = kc_ptr.add(j * ks);
            for b in 0..NB {
                let ab = _mm256_loadu_ps(ptr.add(b * 8));
                ax[b] = _mm256_fmadd_ps(ab, xj, ax[b]);
                ad[b] = _mm256_fmadd_ps(ab, dj, ad[b]);
            }
        }
        for b in 0..NB {
            s_raw[b] = _mm256_sub_ps(_mm256_loadu_ps(kb_ptr.add(b * 8)), ax[b]);
        }
        ad
    } else {
        soa_dot_nb_f32_avx2::<CAP, P_FIXED, NB>(kc_ptr, ks, d, p)
    };
    let mut r_min = inf;
    for b in 0..NB {
        ad_v[b] = ad[b];
        let sb = _mm256_max_ps(zero, s_raw[b]);
        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(ad[b], v_dir_floor);
        let rb = _mm256_blendv_ps(inf, _mm256_div_ps(sb, ad[b]), gt);
        r_v[b] = rb;
        r_min = if b == 0 { rb } else { _mm256_min_ps(r_min, rb) };
    }
    hmin256_ps(r_min)
}

/// Register-resident primal Simplex solver over kept polyhedral facets and implicit box bounds.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn maximize_cand_impl<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    kept_sl_buf: &mut [f32],
    kept_ad_buf: &mut [f32],
    a_cand: &[f32; CAP],
    s_c: f32,
    allow_early: bool,
    allow_early_farkas: bool,
    early_farkas_box_scale: f32,
    yk_ready: bool,
    p_dyn: usize,
) -> Option<MaxCandF32<CAP>> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut stall = 0usize;
    let mut cur_obj = dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p);
    if allow_early
        && cur_obj > s_c
        && cur_obj > early_viol_thr_f32(s_c, x_inf_avx2::<T, CAP, P_FIXED>(vtx, p), p)
    {
        return Some(MaxCandF32::Violated(0, true));
    }
    let mut best_obj = cur_obj;
    if !yk_ready {
        vtx.yk = matvec_bt_avx2::<T, CAP, P_FIXED>(vtx, a_cand, p);
    }

    let n_kept = ctx.kept_poly.len();
    let nb = (n_kept + 7) >> 3;
    let zero = _mm256_setzero_ps();
    let inf = _mm256_set1_ps(f32::INFINITY);
    let dir_floor = 3e-6_f32;
    let v_dir_floor = _mm256_set1_ps(dir_floor);

    let (mut s_valid, mut s_age) = if nb > 0 && nb <= 4 {
        let hit = (vtx.sl_n as usize) == n_kept && vtx.sl_age < 10;
        (hit, if hit { vtx.sl_age } else { 0 })
    } else {
        (false, 0)
    };
    let mut s_raw = [zero; 4];

    macro_rules! save_sl {
        () => {
            if nb > 0 && nb <= 4 && s_valid {
                _mm256_store_ps(vtx.sl_raw.as_mut_ptr(), s_raw[0]);
                if nb >= 2 {
                    _mm256_store_ps(vtx.sl_raw.as_mut_ptr().add(8), s_raw[1]);
                }
                if nb >= 3 {
                    _mm256_store_ps(vtx.sl_raw.as_mut_ptr().add(16), s_raw[2]);
                }
                if nb == 4 {
                    _mm256_store_ps(vtx.sl_raw.as_mut_ptr().add(24), s_raw[3]);
                }
                vtx.sl_n = n_kept as u8;
                vtx.sl_age = s_age;
            } else if nb <= 4 {
                vtx.sl_n = u8::MAX;
                vtx.sl_age = 0;
            }
        };
    }

    let mut c_cand = *a_cand;
    for iter in 0..(6 * p + 20) {
        if allow_early && iter > 0 && cur_obj >= s_c {
            cur_obj = dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p);
            if cur_obj > early_viol_thr_f32(s_c, x_inf_avx2::<T, CAP, P_FIXED>(vtx, p), p) {
                save_sl!();
                return Some(MaxCandF32::Violated(iter, true));
            }
        }
        if stall == 10 && vtx.piv_since > 0 {
            if refact_vtx_and_dual_avx2::<T, CAP, P_FIXED>(vtx, ctx, &mut c_cand, false, p) == 0 {
                vtx.valid = false;
                vtx.sl_n = u8::MAX;
                return None;
            }
            s_valid = false;
            s_age = 0;
            cur_obj = dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p);
        }
        let use_bland = stall >= 8;
        let Some((leave, inv_d, sq, yk_leave, neg_m)) =
            select_primal_leave_avx2::<T, CAP, P_FIXED>(vtx, use_bland, p)
        else {
            vtx.valid = false;
            vtx.sl_n = u8::MAX;
            return None;
        };
        if leave == usize::MAX {
            let mut y_out = [0.0f32; CAP];
            for t in 0..T {
                let off = 8 * t;
                let yv = _mm256_max_ps(zero, _mm256_load_ps(vtx.yk.as_ptr().add(off)));
                _mm256_storeu_ps(y_out.as_mut_ptr().add(off), yv);
            }
            if iter > 0 {
                cur_obj = dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p);
                save_sl!();
            }
            let opt_tol = primal_opt_tol_f32(s_c, x_inf_avx2::<T, CAP, P_FIXED>(vtx, p), p);
            return if cur_obj - s_c <= opt_tol {
                Some(MaxCandF32::Optimal(y_out, iter))
            } else {
                Some(MaxCandF32::Violated(iter, false))
            };
        }
        if allow_early_farkas && iter >= 2 && cur_obj < s_c && neg_m.count_ones() <= 4 {
            let mut y_neg_sum = 0.0f32;
            let mut nm = neg_m;
            while nm != 0 {
                let k = nm.trailing_zeros() as usize;
                nm &= nm - 1;
                let yk = *vtx.yk.get_unchecked(k);
                if yk < 0.0 {
                    y_neg_sum -= yk;
                }
            }
            if y_neg_sum * early_farkas_box_scale < (s_c - cur_obj) {
                cur_obj = dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p);
                let gap = s_c - cur_obj;
                if gap > 0.0 && y_neg_sum * early_farkas_box_scale < gap {
                    let s_bas_min = basis_min_slack_f32::<T, CAP, P_FIXED>(
                        vtx,
                        ctx.m_poly,
                        &ctx.hs32.b,
                        ctx.box_pos32,
                        ctx.box_neg32,
                        p,
                    )
                    .max(0.0);
                    let coeff = s_bas_min + early_farkas_box_scale;
                    if coeff.is_finite() && y_neg_sum * coeff < gap {
                        save_sl!();
                        return Some(MaxCandF32::EarlyFarkas(iter));
                    }
                }
            }
        }
        if iter == 0 && s_valid {
            s_raw[0] = _mm256_load_ps(vtx.sl_raw.as_ptr());
            if nb >= 2 {
                s_raw[1] = _mm256_load_ps(vtx.sl_raw.as_ptr().add(8));
            }
            if nb >= 3 {
                s_raw[2] = _mm256_load_ps(vtx.sl_raw.as_ptr().add(16));
            }
            if nb == 4 {
                s_raw[3] = _mm256_load_ps(vtx.sl_raw.as_ptr().add(24));
            }
        }

        let bt_col = gather_bt_col_tile_ps::<T, CAP, P_FIXED>(&vtx.bt, leave, p);
        let v_neg_inv_d = _mm256_set1_ps(-inv_d);
        let mut dv = [zero; T];
        let mut d = [0.0f32; CAP];
        for t in 0..T {
            dv[t] = _mm256_mul_ps(bt_col[t], v_neg_inv_d);
            _mm256_storeu_ps(d.as_mut_ptr().add(8 * t), dv[t]);
        }

        let mut ad_v = [zero; 4];
        let need_s = !s_valid || s_age >= 10 || use_bland;
        if need_s {
            s_age = 0;
        }
        let enter_opt = if nb <= 4 {
            let br = box_ratio_avx2::<T, CAP, P_FIXED>(vtx, ctx, &dv, v_dir_floor, p);
            let mut r_v = [inf; 4];
            let best_r = match nb {
                1 => eval_kept_ratios_small_avx2::<T, CAP, P_FIXED, 1>(
                    vtx,
                    ctx,
                    &d,
                    need_s,
                    v_dir_floor,
                    &mut s_raw,
                    &mut ad_v,
                    &mut r_v,
                    p,
                ),
                2 => eval_kept_ratios_small_avx2::<T, CAP, P_FIXED, 2>(
                    vtx,
                    ctx,
                    &d,
                    need_s,
                    v_dir_floor,
                    &mut s_raw,
                    &mut ad_v,
                    &mut r_v,
                    p,
                ),
                3 => eval_kept_ratios_small_avx2::<T, CAP, P_FIXED, 3>(
                    vtx,
                    ctx,
                    &d,
                    need_s,
                    v_dir_floor,
                    &mut s_raw,
                    &mut ad_v,
                    &mut r_v,
                    p,
                ),
                4 => eval_kept_ratios_small_avx2::<T, CAP, P_FIXED, 4>(
                    vtx,
                    ctx,
                    &d,
                    need_s,
                    v_dir_floor,
                    &mut s_raw,
                    &mut ad_v,
                    &mut r_v,
                    p,
                ),
                _ => f32::INFINITY,
            };
            if nb > 0 && need_s {
                s_valid = true;
            }
            select_band_enter_avx2::<T, CAP, P_FIXED, 4>(
                ctx, br, &r_v, &ad_v, nb, best_r, use_bland, p,
            )
        } else {
            let res = ratio_kept_inc_avx2::<T, CAP, P_FIXED>(
                vtx,
                ctx,
                &d,
                &dv,
                dir_floor,
                use_bland,
                need_s,
                kept_sl_buf,
                kept_ad_buf,
                p,
            );
            if need_s {
                s_valid = true;
            }
            res
        };
        let Some((mut enter, mut enter_ki)) = enter_opt else {
            vtx.sl_n = u8::MAX;
            return None;
        };

        if vtx.is_in_basis::<P_FIXED>(enter, p) {
            if let Some((alt, alt_ki)) =
                ratio_kept_excl_basis_avx2::<T, CAP, P_FIXED>(vtx, ctx, &d, dir_floor, use_bland, p)
            {
                enter = alt;
                enter_ki = alt_ki;
            } else if vtx.piv_since > 0
                && refact_vtx_and_dual_avx2::<T, CAP, P_FIXED>(vtx, ctx, &mut c_cand, false, p) != 0
            {
                s_valid = false;
                s_age = 0;
                cur_obj = dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p);
                continue;
            } else {
                vtx.valid = false;
                vtx.sl_n = u8::MAX;
                return None;
            }
        }

        let (wv, mut delta_rhs) =
            enter_w_and_delta_rhs_avx2::<T, CAP, P_FIXED>(vtx, ctx, enter, enter_ki, p);
        if delta_rhs < 0.0 {
            delta_rhs = 0.0;
        }
        let Some(w_max) = hmax_abs_finite_tile_avx2::<T, P_FIXED>(&wv, p) else {
            vtx.valid = false;
            vtx.sl_n = u8::MAX;
            return None;
        };
        let (piv_ok, did_refact, _, inv_piv) = exec_pivot_with_refact_avx2::<T, CAP, P_FIXED, true>(
            vtx,
            ctx,
            leave,
            enter,
            delta_rhs,
            &wv,
            w_max,
            Some(&bt_col),
            Some(yk_leave),
            &mut c_cand,
            false,
            p,
        );
        if !piv_ok {
            vtx.sl_n = u8::MAX;
            return None;
        }
        let step_d = if !did_refact {
            (-delta_rhs * inv_piv) * (sq * inv_d)
        } else {
            f32::NAN
        };
        if nb > 0 {
            if did_refact || !step_d.is_finite() || step_d.abs() > 1e4_f32 {
                s_valid = false;
                s_age = 0;
            } else if s_valid {
                if step_d != 0.0 {
                    let stv = _mm256_set1_ps(step_d);
                    if nb <= 4 {
                        s_raw[0] = _mm256_fnmadd_ps(stv, ad_v[0], s_raw[0]);
                        if nb >= 2 {
                            s_raw[1] = _mm256_fnmadd_ps(stv, ad_v[1], s_raw[1]);
                        }
                        if nb >= 3 {
                            s_raw[2] = _mm256_fnmadd_ps(stv, ad_v[2], s_raw[2]);
                        }
                        if nb == 4 {
                            s_raw[3] = _mm256_fnmadd_ps(stv, ad_v[3], s_raw[3]);
                        }
                    } else {
                        let sl_ptr = kept_sl_buf.as_mut_ptr();
                        let ad_ptr = kept_ad_buf.as_ptr();
                        let n_pad = nb * 8;
                        let mut base = 0usize;
                        while base + 16 <= n_pad {
                            let s0 = _mm256_loadu_ps(sl_ptr.add(base));
                            let s1 = _mm256_loadu_ps(sl_ptr.add(base + 8));
                            let a0 = _mm256_loadu_ps(ad_ptr.add(base));
                            let a1 = _mm256_loadu_ps(ad_ptr.add(base + 8));
                            _mm256_storeu_ps(sl_ptr.add(base), _mm256_fnmadd_ps(stv, a0, s0));
                            _mm256_storeu_ps(sl_ptr.add(base + 8), _mm256_fnmadd_ps(stv, a1, s1));
                            base += 16;
                        }
                        if base < n_pad {
                            let s0 = _mm256_loadu_ps(sl_ptr.add(base));
                            let a0 = _mm256_loadu_ps(ad_ptr.add(base));
                            _mm256_storeu_ps(sl_ptr.add(base), _mm256_fnmadd_ps(stv, a0, s0));
                        }
                    }
                }
                s_age = s_age.saturating_add(1);
            }
        }
        cur_obj = if step_d.is_finite() {
            fma_f32_avx2(step_d, -yk_leave * inv_d, cur_obj)
        } else {
            dot_f32_p_avx2::<CAP, P_FIXED>(a_cand, &vtx.x, p)
        };
        if cur_obj > best_obj + 1e-6_f32 * (1.0 + best_obj.abs()) {
            best_obj = cur_obj;
            stall = 0;
        } else {
            stall += 1;
        }
    }
    vtx.sl_n = u8::MAX;
    None
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn maximize_cand_outlined<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    kept_sl_buf: &mut [f32],
    kept_ad_buf: &mut [f32],
    a_cand: &[f32; CAP],
    s_c: f32,
    allow_early: bool,
    allow_early_farkas: bool,
    early_farkas_box_scale: f32,
    yk_ready: bool,
    p_dyn: usize,
) -> Option<MaxCandF32<CAP>> {
    maximize_cand_impl::<T, CAP, P_FIXED>(
        vtx,
        ctx,
        kept_sl_buf,
        kept_ad_buf,
        a_cand,
        s_c,
        allow_early,
        allow_early_farkas,
        early_farkas_box_scale,
        yk_ready,
        p_dyn,
    )
}

/// Cold iterative refinement (up to 2 cheap `f32`-`bt` steps) for [`cone_bound_hoisted_avx2`].
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn cone_bound_refine_cold_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    cert: &ConeCertCtx<'_, CAP>,
    b_bas_arr: &[f64; CAP],
    y64: &mut [f64; CAP],
    e64: &mut [f64; CAP],
    e_l1_init: f64,
    sym_box: bool,
) -> bool {
    let p = eff_p::<P_FIXED>(cert.p_dyn);
    let zero_d = _mm256_setzero_pd();
    let sg_d = _mm256_set1_pd(-0.0);
    let zero_s = _mm256_setzero_ps();
    let b_ptr = b_bas_arr.as_ptr();
    let mut e_l1_cur = e_l1_init;
    for step in 0..2 {
        let mut e32 = [0.0f32; CAP];
        for t in 0..T {
            let nl = tile_active_lanes(p, t);
            if nl == 0 {
                break;
            }
            let off = 8 * t;
            _mm_storeu_ps(
                e32.as_mut_ptr().add(off),
                _mm256_cvtpd_ps(_mm256_loadu_pd(e64.as_ptr().add(off))),
            );
            if nl > 4 {
                _mm_storeu_ps(
                    e32.as_mut_ptr().add(off + 4),
                    _mm256_cvtpd_ps(_mm256_loadu_pd(e64.as_ptr().add(off + 4))),
                );
            }
        }
        let dy = matvec_bt_avx2::<T, CAP, P_FIXED>(vtx, &e32, p);
        let mut y0_t1 = zero_d;
        let mut y1_t1 = zero_d;
        let mut sum_yb_v = zero_d;
        let mut abs_yb_v = zero_d;
        let mut sy_v = zero_d;
        for t in 0..T {
            let nl = tile_active_lanes(p, t);
            if nl == 0 {
                break;
            }
            let off = 8 * t;
            let dy_v = _mm256_loadu_ps(dy.as_ptr().add(off));
            let fin_m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(
                _mm256_sub_ps(dy_v, dy_v),
                zero_s,
            )) as u32;
            let t_mask: u32 = (1u32 << nl) - 1;
            if (fin_m & t_mask) != t_mask {
                return false;
            }
            let dy0 = _mm256_cvtps_pd(_mm256_castps256_ps128(dy_v));
            let mut y0_p = _mm256_max_pd(
                _mm256_add_pd(_mm256_loadu_pd(y64.as_ptr().add(off)), dy0),
                zero_d,
            );
            if nl < 4 {
                y0_p = _mm256_and_pd(y0_p, pd_mask4(nl));
            }
            _mm256_storeu_pd(y64.as_mut_ptr().add(off), y0_p);
            let b0 = _mm256_loadu_pd(b_ptr.add(off));
            sum_yb_v = _mm256_fmadd_pd(y0_p, b0, sum_yb_v);
            abs_yb_v = _mm256_fmadd_pd(y0_p, _mm256_andnot_pd(sg_d, b0), abs_yb_v);
            sy_v = _mm256_add_pd(sy_v, y0_p);
            if T == 1 {
                y0_t1 = y0_p;
            }
            if nl > 4 {
                let dy1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(dy_v));
                let mut y1_p = _mm256_max_pd(
                    _mm256_add_pd(_mm256_loadu_pd(y64.as_ptr().add(off + 4)), dy1),
                    zero_d,
                );
                if nl < 8 {
                    y1_p = _mm256_and_pd(y1_p, pd_mask4(nl - 4));
                }
                _mm256_storeu_pd(y64.as_mut_ptr().add(off + 4), y1_p);
                let b1 = _mm256_loadu_pd(b_ptr.add(off + 4));
                sum_yb_v = _mm256_fmadd_pd(y1_p, b1, sum_yb_v);
                abs_yb_v = _mm256_fmadd_pd(y1_p, _mm256_andnot_pd(sg_d, b1), abs_yb_v);
                sy_v = _mm256_add_pd(sy_v, y1_p);
                if T == 1 {
                    y1_t1 = y1_p;
                }
            }
        }
        let (ok, e_l1_n, diff_n, _) = eval_cone_bound_avx2::<T, CAP, P_FIXED, false>(
            cert.hoisted,
            cert.a_cand64,
            cert.b_cand64,
            cert.err_cand64,
            cert.cert_lb,
            cert.cert_ub,
            cert.b_dom,
            sym_box,
            cert.zero_in_box,
            cert.max_row_err,
            false,
            y0_t1,
            y1_t1,
            y64,
            sum_yb_v,
            abs_yb_v,
            sy_v,
            e64,
            p,
            cert.strict_lt,
        );
        if ok {
            return true;
        }
        if step == 1
            || !e_l1_n.is_finite()
            || e_l1_n <= 1e-12
            || !(e_l1_n < 0.25 * e_l1_cur)
            || diff_n > cert.b_dom * e_l1_n + 1e-6
        {
            return false;
        }
        e_l1_cur = e_l1_n;
    }
    false
}

#[inline(always)]
unsafe fn cone_bound_hoisted_impl<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const CHECK_LU_SKIP: bool,
    const SYM_BOX: bool,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    cert: &ConeCertCtx<'_, CAP>,
    negate_y: bool,
) -> (bool, bool) {
    let p = eff_p::<P_FIXED>(cert.p_dyn);
    let b_bas_arr = if cert.touches_dom {
        &cert.hoisted.b_bas_dom
    } else {
        &cert.hoisted.b_bas
    };
    let b_ptr = b_bas_arr.as_ptr();
    let zero_d = _mm256_setzero_pd();
    let sg_d = _mm256_set1_pd(-0.0);
    let zero_s = _mm256_setzero_ps();
    let sg_s = _mm256_set1_ps(-0.0_f32);
    let v_clamp_thr = _mm256_set1_ps(-1e-4_f32);

    let mut y64 = [0.0f64; CAP];
    let mut y0_t1 = zero_d;
    let mut y1_t1 = zero_d;
    let mut sum_yb_v = zero_d;
    let mut abs_yb_v = zero_d;
    let mut sy_v = zero_d;
    let mut had_clamped_neg = false;
    for t in 0..T {
        let nl = tile_active_lanes(p, t);
        if nl == 0 {
            break;
        }
        let off = 8 * t;
        let raw_v = _mm256_loadu_ps(cert.y32.as_ptr().add(off));
        let y_v = if negate_y {
            _mm256_xor_ps(raw_v, sg_s)
        } else {
            raw_v
        };
        let fin_m =
            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(y_v, y_v), zero_s)) as u32;
        let t_mask: u32 = (1u32 << nl) - 1;
        if (fin_m & t_mask) != t_mask {
            return (false, false);
        }
        if (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(y_v, v_clamp_thr)) as u32 & t_mask) != 0
        {
            had_clamped_neg = true;
        }
        let mut ylo = _mm256_max_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(y_v)), zero_d);
        if nl < 4 {
            ylo = mask_tail_pd4::<T, P_FIXED>(ylo, zero_d, nl);
        }
        let b0 = _mm256_loadu_pd(b_ptr.add(off));
        sum_yb_v = _mm256_fmadd_pd(ylo, b0, sum_yb_v);
        abs_yb_v = _mm256_fmadd_pd(ylo, _mm256_andnot_pd(sg_d, b0), abs_yb_v);
        sy_v = _mm256_add_pd(sy_v, ylo);
        if T == 1 && P_FIXED > 0 {
            y0_t1 = ylo;
        } else {
            _mm256_storeu_pd(y64.as_mut_ptr().add(off), ylo);
        }
        if nl > 4 {
            let mut yhi = _mm256_max_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(y_v)), zero_d);
            if nl < 8 {
                yhi = mask_tail_pd4::<T, P_FIXED>(yhi, zero_d, nl - 4);
            }
            let b1 = _mm256_loadu_pd(b_ptr.add(off + 4));
            sum_yb_v = _mm256_fmadd_pd(yhi, b1, sum_yb_v);
            abs_yb_v = _mm256_fmadd_pd(yhi, _mm256_andnot_pd(sg_d, b1), abs_yb_v);
            sy_v = _mm256_add_pd(sy_v, yhi);
            if T == 1 && P_FIXED > 0 {
                y1_t1 = yhi;
            } else {
                _mm256_storeu_pd(y64.as_mut_ptr().add(off + 4), yhi);
            }
        }
    }

    let mut e64 = [0.0f64; CAP];
    let (ok1, e_l1, diff1, skip_lu) = eval_cone_bound_avx2::<T, CAP, P_FIXED, CHECK_LU_SKIP>(
        cert.hoisted,
        cert.a_cand64,
        cert.b_cand64,
        cert.err_cand64,
        cert.cert_lb,
        cert.cert_ub,
        cert.b_dom,
        SYM_BOX,
        cert.zero_in_box,
        cert.max_row_err,
        had_clamped_neg,
        y0_t1,
        y1_t1,
        &y64,
        sum_yb_v,
        abs_yb_v,
        sy_v,
        &mut e64,
        p,
        cert.strict_lt,
    );
    if ok1 {
        return (true, false);
    }
    if skip_lu {
        return (false, true);
    }
    if had_clamped_neg
        || !e_l1.is_finite()
        || e_l1 <= 1e-11
        || e_l1 > 1e-2
        || diff1 > cert.b_dom * e_l1 + 1e-6
    {
        return (false, false);
    }
    if T == 1 && P_FIXED > 0 {
        _mm256_storeu_pd(y64.as_mut_ptr(), y0_t1);
        if P_FIXED > 4 {
            _mm256_storeu_pd(y64.as_mut_ptr().add(4), y1_t1);
        }
    }
    (
        cone_bound_refine_cold_avx2::<T, CAP, P_FIXED>(
            vtx, cert, b_bas_arr, &mut y64, &mut e64, e_l1, SYM_BOX,
        ),
        false,
    )
}

/// Fast inline `f64` Farkas cone certification (compile-time specialized symmetric & asymmetric boxes).
#[inline(always)]
pub(crate) unsafe fn cone_bound_hoisted_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const CHECK_LU_SKIP: bool,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    cert: &ConeCertCtx<'_, CAP>,
    sym_box: bool,
) -> (bool, bool) {
    if sym_box {
        cone_bound_hoisted_impl::<T, CAP, P_FIXED, CHECK_LU_SKIP, true>(vtx, cert, false)
    } else {
        cone_bound_hoisted_impl::<T, CAP, P_FIXED, CHECK_LU_SKIP, false>(vtx, cert, false)
    }
}

/// Outlined fast-only `f64` Farkas certification for `EarlyFarkas` (keeps `clarkson_f32_avx2` compact).
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn cone_bound_hoisted_outlined_fast_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    cert: &ConeCertCtx<'_, CAP>,
    sym_box: bool,
) -> bool {
    cone_bound_hoisted_avx2::<T, CAP, P_FIXED, false>(vtx, cert, sym_box).0
}

const MAX_STAGED_CONE_HITS: usize = 32;

#[inline(always)]
unsafe fn compute_cone_y_quad_t1_avx2<const CAP: usize, const P_FIXED: usize, const BASE: usize>(
    a_ptr: *const f32,
    undec_stride: usize,
    base: usize,
    bt: &[[f32; CAP]; CAP],
) -> [__m256; 4] {
    let v_zero = _mm256_setzero_ps();
    let mut y = [v_zero; 4];
    let a0 = _mm256_loadu_ps(a_ptr.add(base));
    for c in 0..4 {
        if BASE + c < P_FIXED {
            y[c] = _mm256_mul_ps(a0, _mm256_set1_ps(bt[0][BASE + c]));
        }
    }
    for j in 1..P_FIXED {
        let aj = _mm256_loadu_ps(a_ptr.add(j * undec_stride + base));
        for c in 0..4 {
            if BASE + c < P_FIXED {
                y[c] = _mm256_fmadd_ps(aj, _mm256_set1_ps(bt[j][BASE + c]), y[c]);
            }
        }
    }
    y
}

#[inline(always)]
unsafe fn map_cone_row(dense_rows_ptr: *const u32, idx: usize) -> usize {
    if dense_rows_ptr.is_null() {
        idx
    } else {
        *dense_rows_ptr.add(idx) as usize
    }
}

/// Compact undecided polyhedral halfspaces into a dense 8-wide SoA to eliminate empty SIMD lanes.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_cone_dense_soa_avx2(
    hs32: &HalfspaceSoA<f32>,
    undec_poly_bits: &[u64],
    m_poly: usize,
    p: usize,
    n_undec: usize,
    cone_dense_a32: &mut Vec<f32>,
    cone_dense_b32: &mut Vec<f32>,
    cone_dense_rows: &mut Vec<u32>,
    cone_dense_stride: &mut usize,
    cone_dense_len: &mut usize,
) {
    let stride = align_up(n_undec.max(8), 8);
    if cone_dense_a32.len() < p * stride {
        cone_dense_a32.resize(p * stride, 0.0);
    }
    if cone_dense_b32.len() < stride {
        cone_dense_b32.resize(stride, 0.0);
    }
    if cone_dense_rows.len() < stride {
        cone_dense_rows.resize(stride, 0);
    }
    let rows_ptr = cone_dense_rows.as_mut_ptr();
    let dst_b = cone_dense_b32.as_mut_ptr();
    let src_b = hs32.b.as_ptr();
    let n_words = (m_poly + 63) >> 6;
    let mut cnt = 0usize;
    for w in 0..n_words {
        let mut word = *undec_poly_bits.get_unchecked(w);
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let r = (w << 6) + bit;
            if r < m_poly && cnt < stride {
                *rows_ptr.add(cnt) = r as u32;
                *dst_b.add(cnt) = *src_b.add(r);
                cnt += 1;
            }
        }
    }
    let pad_end = align_up(cnt, 8);
    for di in cnt..pad_end {
        *rows_ptr.add(di) = 0;
        *dst_b.add(di) = 0.0;
    }
    let src_a = hs32.a_cols.as_ptr();
    let src_stride = hs32.q_pad;
    let dst_a = cone_dense_a32.as_mut_ptr();
    for j in 0..p {
        let s_col = src_a.add(j * src_stride);
        let d_col = dst_a.add(j * stride);
        for di in 0..cnt {
            let r = *rows_ptr.add(di) as usize;
            *d_col.add(di) = *s_col.add(r);
        }
        for di in cnt..pad_end {
            *d_col.add(di) = 0.0;
        }
    }
    *cone_dense_stride = stride;
    *cone_dense_len = cnt;
}

struct ConeStageBuf<const CAP: usize> {
    rows: core::mem::MaybeUninit<[usize; MAX_STAGED_CONE_HITS]>,
    y: core::mem::MaybeUninit<[[f32; CAP]; MAX_STAGED_CONE_HITS]>,
    y_cols: core::mem::MaybeUninit<[[f32; 8]; CAP]>,
    n_hits: usize,
    hbest: i32,
    v_hbest: __m256i,
    hint: Option<usize>,
}

impl<const CAP: usize> ConeStageBuf<CAP> {
    #[inline(always)]
    unsafe fn new() -> Self {
        Self {
            rows: core::mem::MaybeUninit::uninit(),
            y: core::mem::MaybeUninit::uninit(),
            y_cols: core::mem::MaybeUninit::uninit(),
            n_hits: 0,
            hbest: 2,
            v_hbest: _mm256_set1_epi32(2),
            hint: None,
        }
    }

    #[inline(always)]
    unsafe fn record_hint(&mut self, r: usize, nc: i32) {
        if nc > 0 && nc < self.hbest {
            self.hbest = nc;
            self.v_hbest = _mm256_set1_epi32(nc);
            self.hint = Some(r);
        }
    }

    #[inline(always)]
    unsafe fn push_block_t1<const P_FIXED: usize>(
        &mut self,
        y_lo: [__m256; 4],
        y_hi: [__m256; 4],
        mask: u32,
        base: usize,
        dense_rows_ptr: *const u32,
    ) {
        if self.n_hits >= MAX_STAGED_CONE_HITS {
            return;
        }
        let y_cols_ptr = self.y_cols.as_mut_ptr().cast::<f32>();
        for c in 0..4 {
            if c < P_FIXED {
                _mm256_storeu_ps(y_cols_ptr.add(c * 8), y_lo[c]);
            }
            if P_FIXED > 4 && 4 + c < P_FIXED {
                _mm256_storeu_ps(y_cols_ptr.add((4 + c) * 8), y_hi[c]);
            }
        }
        self.push_block_staged_cols(mask, base, dense_rows_ptr, P_FIXED);
    }

    #[inline(always)]
    unsafe fn push_block_staged_cols(
        &mut self,
        mut mask: u32,
        base: usize,
        dense_rows_ptr: *const u32,
        p: usize,
    ) {
        if self.n_hits >= MAX_STAGED_CONE_HITS {
            return;
        }
        let y_cols_ptr = self.y_cols.as_ptr().cast::<f32>();
        let rows_ptr = self.rows.as_mut_ptr().cast::<usize>();
        let hit_y_ptr = self.y.as_mut_ptr().cast::<[f32; CAP]>();
        while mask != 0 && self.n_hits < MAX_STAGED_CONE_HITS {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            rows_ptr
                .add(self.n_hits)
                .write(map_cone_row(dense_rows_ptr, base + l));
            let mut y32 = [0.0f32; CAP];
            for k in 0..p {
                y32[k] = *y_cols_ptr.add(k * 8 + l);
            }
            hit_y_ptr.add(self.n_hits).write(y32);
            self.n_hits += 1;
        }
    }

    #[inline(always)]
    unsafe fn classify_sparse<const T: usize, const P_FIXED: usize>(
        &mut self,
        r: usize,
        wv: &[__m256; T],
        v_ymin_thr: __m256,
        v_neg_tol: __m256,
        state: &[RowState],
        p_dyn: usize,
    ) {
        let p = eff_p::<P_FIXED>(p_dyn);
        let mut all_ok = true;
        for t in 0..T {
            let nl = tile_active_lanes(p, t);
            if nl == 0 {
                break;
            }
            let t_mask: u32 = (1u32 << nl) - 1;
            let ok_m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(wv[t], v_ymin_thr)) as u32)
                & t_mask;
            if ok_m != t_mask {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            if self.n_hits < MAX_STAGED_CONE_HITS {
                self.rows
                    .as_mut_ptr()
                    .cast::<usize>()
                    .add(self.n_hits)
                    .write(r);
                let dst = self.y.as_mut_ptr().cast::<f32>().add(self.n_hits * CAP);
                for t in 0..T {
                    _mm256_storeu_ps(dst.add(8 * t), wv[t]);
                }
                self.n_hits += 1;
            }
        } else if self.hbest > 1 && *state.get_unchecked(r) == RowState::Unknown {
            let mut all_ord = true;
            let mut nc = 0i32;
            for t in 0..T {
                let nl = tile_active_lanes(p, t);
                if nl == 0 {
                    break;
                }
                let t_mask: u32 = (1u32 << nl) - 1;
                let ord_m =
                    (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_ORD_Q>(wv[t], wv[t])) as u32) & t_mask;
                if ord_m != t_mask {
                    all_ord = false;
                    break;
                }
                nc += ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(wv[t], v_neg_tol)) as u32)
                    & t_mask)
                    .count_ones() as i32;
            }
            if all_ord && nc > 0 && nc < self.hbest {
                self.record_hint(r, nc);
            }
        }
    }
}

#[inline(always)]
unsafe fn eval_cone_quad_ok_avx2<const P_FIXED: usize, const BASE: usize>(
    y: &[__m256; 4],
    v_ymin_thr: __m256,
) -> __m256 {
    let mut ok = _mm256_cmp_ps::<_CMP_GT_OQ>(y[0], v_ymin_thr);
    for c in 1..4 {
        if BASE + c < P_FIXED {
            ok = _mm256_and_ps(ok, _mm256_cmp_ps::<_CMP_GT_OQ>(y[c], v_ymin_thr));
        }
    }
    ok
}

#[inline(always)]
unsafe fn eval_cone_quad_neg_avx2<const P_FIXED: usize, const BASE: usize>(
    y: &[__m256; 4],
    v_neg_tol: __m256,
) -> __m256i {
    let mut neg = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(y[0], v_neg_tol));
    for c in 1..4 {
        if BASE + c < P_FIXED {
            neg = _mm256_add_epi32(
                neg,
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(y[c], v_neg_tol)),
            );
        }
    }
    neg
}

/// Exact `f64` Farkas certification for polyhedral hits staged by [`cone_scan_batch_avx2`].
///
/// Outlined so the hot SIMD cone-scan loop keeps minimal live state and lean `.text`.
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn verify_cone_stage_avx2<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &mut ConeScanCtx<'_, CAP>,
    rows_ptr: *const usize,
    hit_y_ptr: *const [f32; CAP],
    n_hits: usize,
) {
    let p = eff_p::<P_FIXED>(ctx.p_dyn);
    let m_poly = ctx.m_poly;
    let inv_s64_ready = ctx.inv_s64_ready;
    let cert_lb_poly = ctx.cert_lb_poly;
    let cert_ub_poly = ctx.cert_ub_poly;
    let cert_lb_unit = ctx.cert_lb_unit;
    let cert_ub_unit = ctx.cert_ub_unit;
    let poly_cert_bnd = ctx.poly_cert_bnd;
    let unit_cert_bnd = ctx.unit_cert_bnd;
    let max_row_err = ctx.max_row_err;
    let sym_poly_box = ctx.sym_poly_box;
    let zero_in_poly_box = ctx.zero_in_poly_box;
    let hoisted = &mut *ctx.hoisted;
    let MinrepWorkspace {
        ref mut undec_poly_bits,
        ref mut n_undec,
        ref mut hs64,
        ref mut inv_s32,
        ref mut inv_s64,
        ref a_flat,
        ref b_flat,
        ref row_err_flat,
        ref touches_dom,
        ref dom_box_side,
        ref mut state,
        ref mut skip_mask,
        ..
    } = *ctx.ws;

    if !hoisted.valid {
        hoist_basis_in_place::<T, CAP, P_FIXED>(
            vtx,
            hoisted,
            a_flat,
            b_flat,
            row_err_flat,
            cert_lb_poly,
            cert_ub_poly,
            unit_cert_bnd,
            m_poly,
            p,
        );
    }
    macro_rules! clear_undec_r {
        ($r:expr) => {{
            let bit = 1u64 << ($r & 63);
            let uw = undec_poly_bits.get_unchecked_mut($r >> 6);
            if (*uw & bit) != 0 {
                *uw &= !bit;
                *n_undec -= 1;
            }
        }};
    }
    for hi in 0..n_hits {
        let r = *rows_ptr.add(hi);
        if state[r] != RowState::Unknown {
            clear_undec_r!(r);
            continue;
        }
        #[cfg(debug_assertions)]
        debug_assert_eq!(dom_box_side[r], u8::MAX);
        let _ = dom_box_side;
        let (tdom, clb, cub, b_dom) = if !touches_dom[r] {
            (false, cert_lb_poly, cert_ub_poly, poly_cert_bnd)
        } else {
            (true, cert_lb_unit, cert_ub_unit, unit_cert_bnd)
        };
        let y32 = &*hit_y_ptr.add(hi);
        let err_r = row_err_flat[r];
        if err_r.is_finite() {
            let cert = ConeCertCtx {
                hoisted: &*hoisted,
                a_cand64: &a_flat[r * p..],
                cert_lb: clb,
                cert_ub: cub,
                y32,
                b_cand64: b_flat[r],
                err_cand64: err_r.max(0.0),
                b_dom,
                max_row_err,
                p_dyn: p,
                touches_dom: tdom,
                zero_in_box: tdom || zero_in_poly_box,
                strict_lt: false,
            };
            if cone_bound_hoisted_avx2::<T, CAP, P_FIXED, false>(vtx, &cert, tdom || sym_poly_box).0
            {
                state[r] = RowState::Redundant;
                skip_mask[r] = 1;
                inv_s32[r] = 0.0;
                if inv_s64_ready {
                    hs64.active_mask[r] = 0;
                    inv_s64[r] = 0.0;
                }
                clear_undec_r!(r);
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn cone_scan_batch_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &mut ConeScanCtx<'_, CAP>,
) -> Option<usize> {
    let p = eff_p::<P_FIXED>(ctx.p_dyn);
    let m_poly = ctx.m_poly;
    let box_pos32 = ctx.box_pos32;
    let box_neg32 = ctx.box_neg32;
    let scale32 = ctx.scale32;
    if ctx.ws.n_undec == 0 || m_poly == 0 {
        return None;
    }
    let s_bas_min = basis_min_slack_f32::<T, CAP, P_FIXED>(
        vtx,
        m_poly,
        &ctx.ws.hs32.b,
        box_pos32,
        box_neg32,
        p,
    );
    ctx.s_bas_min_cached = s_bas_min.max(0.0);
    let floor_pad = 1e-4_f32 * (scale32 + vtx.x_inf::<P_FIXED>(p));
    let ax_floor = (0.85_f32 * s_bas_min - floor_pad).max(-floor_pad);

    let mut stage = ConeStageBuf::<CAP>::new();
    {
        let MinrepWorkspace {
            ref undec_poly_bits,
            n_undec,
            ref mut cone_dense_a32,
            ref mut cone_dense_b32,
            ref mut cone_dense_rows,
            ref mut cone_dense_stride,
            ref mut cone_dense_len,
            ref hs32,
            ref state,
            ..
        } = *ctx.ws;

        let v_zero = _mm256_setzero_ps();
        let v_sign = _mm256_set1_ps(-0.0_f32);
        let v_vv_cap = _mm256_set1_ps(1e-4_f32 * scale32);
        let v_ax_floor = _mm256_set1_ps(ax_floor);
        let v_neg_tol = _mm256_set1_ps(-5e-4_f32);
        let v_ymin_thr = _mm256_set1_ps(-5e-4_f32);

        // Compute extreme-cone axis `d_one = B^{-1} 1` for `T >= 2 && n_undec >= 8`.
        let use_d1 = T >= 2 && n_undec >= 8;
        let mut d1v_hoist = [v_zero; CAP];
        let mut tot_abs_v = v_zero;
        if use_d1 {
            for j in 0..p {
                let mut s_v = v_zero;
                for t in 0..T {
                    let nl = tile_active_lanes(p, t);
                    if nl == 0 {
                        break;
                    }
                    let btv = _mm256_load_ps(vtx.bt.get_unchecked(j).as_ptr().add(8 * t));
                    let btm = if nl < 8 {
                        _mm256_and_ps(btv, tile_valid_mask_ps(nl))
                    } else {
                        btv
                    };
                    s_v = _mm256_add_ps(s_v, btm);
                    tot_abs_v = _mm256_add_ps(tot_abs_v, _mm256_andnot_ps(v_sign, btm));
                }
                d1v_hoist[j] = _mm256_set1_ps(hsum256_ps(s_v));
            }
        }
        let d1_floor = if use_d1 {
            let tot_abs = hsum256_ps(tot_abs_v);
            if tot_abs.is_finite() {
                let err_d1 = ((p + 4) as f32) * f32::EPSILON * (1.0_f32 + tot_abs) + 1e-4_f32;
                let fl = 1.0_f32 - 2.0_f32 * (p as f32) * 5e-4_f32 - err_d1;
                if fl.is_finite() {
                    fl
                } else {
                    f32::NEG_INFINITY
                }
            } else {
                d1v_hoist = [v_zero; CAP];
                f32::NEG_INFINITY
            }
        } else {
            f32::NEG_INFINITY
        };
        let use_d1 = use_d1 && d1_floor.is_finite();
        let v_d1_floor = _mm256_set1_ps(d1_floor);

        let use_dense = T >= 2 && m_poly >= 48 && n_undec <= (m_poly >> 1);
        if use_dense && (*cone_dense_len == 0 || n_undec <= (*cone_dense_len >> 1)) {
            pack_cone_dense_soa_avx2(
                hs32,
                undec_poly_bits,
                m_poly,
                p,
                n_undec,
                cone_dense_a32,
                cone_dense_b32,
                cone_dense_rows,
                cone_dense_stride,
                cone_dense_len,
            );
        }
        let (a_ptr, rhs_ptr, col_stride, dense_rows_ptr, dense_len) =
            if use_dense && *cone_dense_len > 0 {
                (
                    cone_dense_a32.as_ptr(),
                    cone_dense_b32.as_ptr(),
                    *cone_dense_stride,
                    cone_dense_rows.as_ptr(),
                    *cone_dense_len,
                )
            } else {
                (
                    hs32.a_cols.as_ptr(),
                    hs32.b.as_ptr(),
                    hs32.q_pad,
                    core::ptr::null(),
                    0usize,
                )
            };

        let mut cnt_buf = [0i32; 8];
        let mut xv_hoist = [v_zero; CAP];
        if T >= 2 {
            for j in 0..p {
                xv_hoist[j] = _mm256_set1_ps(*vtx.x.get_unchecked(j));
            }
        }
        let xv_t1 = hoist_v8_ps::<T, P_FIXED>(vtx.x.as_ptr());

        let n_words = (m_poly + 63) >> 6;
        let mut w = 0usize;
        let mut word = if dense_rows_ptr.is_null() && n_words > 0 {
            *undec_poly_bits.get_unchecked(0)
        } else {
            0u64
        };
        let mut dense_base = 0usize;
        loop {
            let (base, open8) = if dense_rows_ptr.is_null() {
                while word == 0 {
                    w += 1;
                    if w >= n_words {
                        break;
                    }
                    word = *undec_poly_bits.get_unchecked(w);
                }
                if word == 0 {
                    break;
                }
                let blk = (word.trailing_zeros() as usize) >> 3;
                let o8 = ((word >> (blk << 3)) & 0xFF) as u32;
                word &= !(0xFFu64 << (blk << 3));
                ((w << 6) + (blk << 3), o8)
            } else {
                let mut found_base = usize::MAX;
                let mut found_o8 = 0u32;
                while dense_base < dense_len {
                    let b = dense_base;
                    dense_base += 8;
                    let lim = (dense_len - b).min(8);
                    let mut o8 = 0u32;
                    for l in 0..lim {
                        o8 |= u32::from(
                            *state.get_unchecked(*dense_rows_ptr.add(b + l) as usize)
                                == RowState::Unknown,
                        ) << l;
                    }
                    if o8 != 0 {
                        found_base = b;
                        found_o8 = o8;
                        break;
                    }
                }
                if found_base == usize::MAX {
                    break;
                }
                (found_base, found_o8)
            };

            let rhs_v = _mm256_loadu_ps(rhs_ptr.add(base));
            let c_geo = if use_d1 {
                let a0 = _mm256_loadu_ps(a_ptr.add(base));
                let a1 = _mm256_loadu_ps(a_ptr.add(col_stride + base));
                let mut acc0 = _mm256_mul_ps(a0, xv_hoist[0]);
                let mut acc1 = _mm256_mul_ps(a1, xv_hoist[1]);
                let mut d1_0 = _mm256_mul_ps(a0, d1v_hoist[0]);
                let mut d1_1 = _mm256_mul_ps(a1, d1v_hoist[1]);
                let mut j = 2usize;
                while j + 1 < p {
                    let aj0 = _mm256_loadu_ps(a_ptr.add(j * col_stride + base));
                    let aj1 = _mm256_loadu_ps(a_ptr.add((j + 1) * col_stride + base));
                    acc0 = _mm256_fmadd_ps(aj0, *xv_hoist.get_unchecked(j), acc0);
                    acc1 = _mm256_fmadd_ps(aj1, *xv_hoist.get_unchecked(j + 1), acc1);
                    d1_0 = _mm256_fmadd_ps(aj0, *d1v_hoist.get_unchecked(j), d1_0);
                    d1_1 = _mm256_fmadd_ps(aj1, *d1v_hoist.get_unchecked(j + 1), d1_1);
                    j += 2;
                }
                if j < p {
                    let aj0 = _mm256_loadu_ps(a_ptr.add(j * col_stride + base));
                    acc0 = _mm256_fmadd_ps(aj0, *xv_hoist.get_unchecked(j), acc0);
                    d1_0 = _mm256_fmadd_ps(aj0, *d1v_hoist.get_unchecked(j), d1_0);
                }
                let ax_v = _mm256_add_ps(acc0, acc1);
                let ad1_v = _mm256_add_ps(d1_0, d1_1);
                let vv_v = _mm256_sub_ps(ax_v, rhs_v);
                _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(ax_v, v_ax_floor),
                        _mm256_cmp_ps::<_CMP_LE_OQ>(vv_v, v_vv_cap),
                    ),
                    _mm256_cmp_ps::<_CMP_GE_OQ>(ad1_v, v_d1_floor),
                )
            } else {
                let ax_v = if T >= 2 {
                    let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base)), xv_hoist[0]);
                    let mut acc1 =
                        _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(col_stride + base)), xv_hoist[1]);
                    let mut j = 2usize;
                    while j + 1 < p {
                        acc0 = _mm256_fmadd_ps(
                            _mm256_loadu_ps(a_ptr.add(j * col_stride + base)),
                            *xv_hoist.get_unchecked(j),
                            acc0,
                        );
                        acc1 = _mm256_fmadd_ps(
                            _mm256_loadu_ps(a_ptr.add((j + 1) * col_stride + base)),
                            *xv_hoist.get_unchecked(j + 1),
                            acc1,
                        );
                        j += 2;
                    }
                    if j < p {
                        acc0 = _mm256_fmadd_ps(
                            _mm256_loadu_ps(a_ptr.add(j * col_stride + base)),
                            *xv_hoist.get_unchecked(j),
                            acc0,
                        );
                    }
                    _mm256_add_ps(acc0, acc1)
                } else {
                    soa_dot8_f32_avx2::<T, P_FIXED>(
                        a_ptr,
                        col_stride,
                        base,
                        vtx.x.as_ptr(),
                        &xv_t1,
                        p,
                    )
                };
                let vv_v = _mm256_sub_ps(ax_v, rhs_v);
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_GE_OQ>(ax_v, v_ax_floor),
                    _mm256_cmp_ps::<_CMP_LE_OQ>(vv_v, v_vv_cap),
                )
            };
            let m_cand = (_mm256_movemask_ps(c_geo) as u32) & open8;
            if m_cand == 0 {
                continue;
            }

            let sparse_lim = if T == 1 && P_FIXED >= 5 { 4 } else { 2 };
            if m_cand.count_ones() <= sparse_lim {
                let mut bt_r = [v_zero; 8];
                if T == 1 && P_FIXED > 0 {
                    for j in 0..P_FIXED {
                        bt_r[j] = _mm256_load_ps(vtx.bt.get_unchecked(j).as_ptr());
                    }
                }
                macro_rules! load_bt {
                    ($j:expr, $t:expr) => {
                        if T == 1 && P_FIXED > 0 {
                            *bt_r.get_unchecked($j)
                        } else {
                            _mm256_load_ps(vtx.bt.get_unchecked($j).as_ptr().add(8 * $t))
                        }
                    };
                }
                let mut rem = m_cand;
                while rem != 0 {
                    let idx0 = base + rem.trailing_zeros() as usize;
                    let orig_r0 = map_cone_row(dense_rows_ptr, idx0);
                    rem &= rem - 1;
                    if rem != 0 {
                        let idx1 = base + rem.trailing_zeros() as usize;
                        let orig_r1 = map_cone_row(dense_rows_ptr, idx1);
                        rem &= rem - 1;
                        let mut w0 = [v_zero; T];
                        let mut w1 = [v_zero; T];
                        let a0_0 = _mm256_set1_ps(*a_ptr.add(idx0));
                        let a1_0 = _mm256_set1_ps(*a_ptr.add(idx1));
                        for t in 0..T {
                            let b0 = load_bt!(0, t);
                            w0[t] = _mm256_mul_ps(b0, a0_0);
                            w1[t] = _mm256_mul_ps(b0, a1_0);
                        }
                        for j in 1..p {
                            let col = a_ptr.add(j * col_stride);
                            let a0_j = _mm256_set1_ps(*col.add(idx0));
                            let a1_j = _mm256_set1_ps(*col.add(idx1));
                            for t in 0..T {
                                let bj = load_bt!(j, t);
                                w0[t] = _mm256_fmadd_ps(bj, a0_j, w0[t]);
                                w1[t] = _mm256_fmadd_ps(bj, a1_j, w1[t]);
                            }
                        }
                        stage.classify_sparse::<T, P_FIXED>(
                            orig_r0, &w0, v_ymin_thr, v_neg_tol, state, p,
                        );
                        stage.classify_sparse::<T, P_FIXED>(
                            orig_r1, &w1, v_ymin_thr, v_neg_tol, state, p,
                        );
                    } else {
                        let mut wa = [v_zero; T];
                        let mut wb = [v_zero; T];
                        let a0_0 = _mm256_set1_ps(*a_ptr.add(idx0));
                        let a0_1 = _mm256_set1_ps(*a_ptr.add(col_stride + idx0));
                        for t in 0..T {
                            wa[t] = _mm256_mul_ps(load_bt!(0, t), a0_0);
                            wb[t] = _mm256_mul_ps(load_bt!(1, t), a0_1);
                        }
                        let mut j = 2usize;
                        while j + 1 < p {
                            let aj0 = _mm256_set1_ps(*a_ptr.add(j * col_stride + idx0));
                            let aj1 = _mm256_set1_ps(*a_ptr.add((j + 1) * col_stride + idx0));
                            for t in 0..T {
                                wa[t] = _mm256_fmadd_ps(load_bt!(j, t), aj0, wa[t]);
                                wb[t] = _mm256_fmadd_ps(load_bt!(j + 1, t), aj1, wb[t]);
                            }
                            j += 2;
                        }
                        if j < p {
                            let aj0 = _mm256_set1_ps(*a_ptr.add(j * col_stride + idx0));
                            for t in 0..T {
                                wa[t] = _mm256_fmadd_ps(load_bt!(j, t), aj0, wa[t]);
                            }
                        }
                        for t in 0..T {
                            wa[t] = _mm256_add_ps(wa[t], wb[t]);
                        }
                        stage.classify_sparse::<T, P_FIXED>(
                            orig_r0, &wa, v_ymin_thr, v_neg_tol, state, p,
                        );
                    }
                }
                continue;
            }

            if T == 1 && P_FIXED > 0 {
                let y_lo = compute_cone_y_quad_t1_avx2::<CAP, P_FIXED, 0>(
                    a_ptr, col_stride, base, &vtx.bt,
                );
                let mut ok_all = eval_cone_quad_ok_avx2::<P_FIXED, 0>(&y_lo, v_ymin_thr);
                let want_hints = stage.hbest > 1;
                let mut cnt_v = _mm256_setzero_si256();
                let mut alive = if want_hints {
                    cnt_v = _mm256_sub_epi32(
                        cnt_v,
                        eval_cone_quad_neg_avx2::<P_FIXED, 0>(&y_lo, v_neg_tol),
                    );
                    let hm = _mm256_castsi256_ps(_mm256_cmpgt_epi32(stage.v_hbest, cnt_v));
                    (_mm256_movemask_ps(_mm256_or_ps(ok_all, hm)) as u32) & m_cand
                } else {
                    (_mm256_movemask_ps(ok_all) as u32) & m_cand
                };
                if alive == 0 {
                    continue;
                }
                let y_hi = if P_FIXED > 4 {
                    let yh = compute_cone_y_quad_t1_avx2::<CAP, P_FIXED, 4>(
                        a_ptr, col_stride, base, &vtx.bt,
                    );
                    ok_all = _mm256_and_ps(
                        ok_all,
                        eval_cone_quad_ok_avx2::<P_FIXED, 4>(&yh, v_ymin_thr),
                    );
                    alive = if want_hints {
                        cnt_v = _mm256_sub_epi32(
                            cnt_v,
                            eval_cone_quad_neg_avx2::<P_FIXED, 4>(&yh, v_neg_tol),
                        );
                        let hm = _mm256_castsi256_ps(_mm256_cmpgt_epi32(stage.v_hbest, cnt_v));
                        (_mm256_movemask_ps(_mm256_or_ps(ok_all, hm)) as u32) & m_cand
                    } else {
                        alive & (_mm256_movemask_ps(ok_all) as u32)
                    };
                    if alive == 0 {
                        continue;
                    }
                    yh
                } else {
                    [v_zero; 4]
                };
                let m_cert = (_mm256_movemask_ps(ok_all) as u32) & alive;
                if want_hints && (alive & !m_cert) != 0 {
                    _mm256_storeu_si256(cnt_buf.as_mut_ptr() as *mut __m256i, cnt_v);
                    let mut m_it = alive & !m_cert;
                    while m_it != 0 {
                        let l = m_it.trailing_zeros() as usize;
                        m_it &= m_it - 1;
                        let nc = cnt_buf[l];
                        if nc > 0 && nc < stage.hbest {
                            let r = map_cone_row(dense_rows_ptr, base + l);
                            if state[r] == RowState::Unknown {
                                stage.record_hint(r, nc);
                            }
                        }
                    }
                }
                if m_cert != 0 {
                    stage.push_block_t1::<P_FIXED>(y_lo, y_hi, m_cert, base, dense_rows_ptr);
                }
                continue;
            }

            // Streaming 4-column basis-group path for T >= 2 (p in 9..=32): <= 6 YMMs, zero spills.
            let mut ok_all = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            let mut cnt_v = _mm256_setzero_si256();
            let mut alive = m_cand;
            let y_cols_ptr = stage.y_cols.as_mut_ptr().cast::<f32>();
            let want_hints = stage.hbest > 1;
            let nq = (p + 3) >> 2;
            for q4 in 0..nq {
                let base_k = 4 * q4;
                let nc_q = (p - base_k).min(4);
                let mut y = [v_zero; 4];
                let a0 = _mm256_loadu_ps(a_ptr.add(base));
                let bt0 = vtx.bt.get_unchecked(0).as_ptr().add(base_k);
                for c in 0..nc_q {
                    y[c] = _mm256_mul_ps(a0, _mm256_set1_ps(*bt0.add(c)));
                }
                for j in 1..p {
                    let aj = _mm256_loadu_ps(a_ptr.add(j * col_stride + base));
                    let btj = vtx.bt.get_unchecked(j).as_ptr().add(base_k);
                    for c in 0..nc_q {
                        y[c] = _mm256_fmadd_ps(aj, _mm256_set1_ps(*btj.add(c)), y[c]);
                    }
                }
                for c in 0..nc_q {
                    ok_all = _mm256_and_ps(ok_all, _mm256_cmp_ps::<_CMP_GT_OQ>(y[c], v_ymin_thr));
                }
                if !want_hints {
                    alive &= _mm256_movemask_ps(ok_all) as u32;
                    if alive == 0 {
                        break;
                    }
                    for c in 0..nc_q {
                        _mm256_storeu_ps(y_cols_ptr.add((base_k + c) * 8), y[c]);
                    }
                } else {
                    for c in 0..nc_q {
                        cnt_v = _mm256_sub_epi32(
                            cnt_v,
                            _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(y[c], v_neg_tol)),
                        );
                    }
                    let hint_m = _mm256_castsi256_ps(_mm256_cmpgt_epi32(stage.v_hbest, cnt_v));
                    alive &= _mm256_movemask_ps(_mm256_or_ps(ok_all, hint_m)) as u32;
                    if alive == 0 {
                        break;
                    }
                    if ((_mm256_movemask_ps(ok_all) as u32) & alive) != 0 {
                        for c in 0..nc_q {
                            _mm256_storeu_ps(y_cols_ptr.add((base_k + c) * 8), y[c]);
                        }
                    }
                }
            }
            if alive != 0 {
                let m_cert = (_mm256_movemask_ps(ok_all) as u32) & alive;
                if want_hints && (alive & !m_cert) != 0 {
                    _mm256_storeu_si256(cnt_buf.as_mut_ptr() as *mut __m256i, cnt_v);
                    let mut m_it = alive & !m_cert;
                    while m_it != 0 {
                        let l = m_it.trailing_zeros() as usize;
                        m_it &= m_it - 1;
                        let nc = cnt_buf[l];
                        if nc > 0 && nc < stage.hbest {
                            let r = map_cone_row(dense_rows_ptr, base + l);
                            if state[r] == RowState::Unknown {
                                stage.record_hint(r, nc);
                            }
                        }
                    }
                }
                if m_cert != 0 {
                    stage.push_block_staged_cols(m_cert, base, dense_rows_ptr, p);
                    if stage.n_hits >= MAX_STAGED_CONE_HITS && stage.hbest == 1 {
                        break;
                    }
                }
            }
        }
    }

    if stage.n_hits > 0 {
        verify_cone_stage_avx2::<T, CAP, P_FIXED>(
            vtx,
            ctx,
            stage.rows.as_ptr() as *const usize,
            stage.y.as_ptr() as *const [f32; CAP],
            stage.n_hits,
        );
    }
    match stage.hint {
        Some(h) if ctx.ws.state[h] == RowState::Unknown => Some(h),
        _ => None,
    }
}

/// Exact `f64` Farkas certification for unit-box walls passing the inline normal-cone screen
/// (always certifies `y_+ = max(y, 0)` over symmetric `[-unit_cert_bnd, +unit_cert_bnd]^p` with
/// unconditional `strict_lt: true`).
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn cone_scan_dom_box_verify_cold_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &mut ConeScanCtx<'_, CAP>,
    mut hit_sides: u64,
) {
    let p = eff_p::<P_FIXED>(ctx.p_dyn);
    let m_poly = ctx.m_poly;
    let inv_s64_ready = ctx.inv_s64_ready;
    let cert_lb_poly = ctx.cert_lb_poly;
    let cert_ub_poly = ctx.cert_ub_poly;
    let cert_lb_unit = ctx.cert_lb_unit;
    let cert_ub_unit = ctx.cert_ub_unit;
    let unit_cert_bnd = ctx.unit_cert_bnd;
    let hoisted = &mut *ctx.hoisted;
    let undec_dom_rows = &mut *ctx.undec_dom_rows;
    let undec_dom_mask = &mut *ctx.undec_dom_mask;
    let MinrepWorkspace {
        ref mut hs64,
        ref mut inv_s32,
        ref mut inv_s64,
        ref a_flat,
        ref b_flat,
        ref row_err_flat,
        ref mut state,
        ref mut skip_mask,
        ..
    } = *ctx.ws;

    if !hoisted.valid {
        hoist_basis_in_place::<T, CAP, P_FIXED>(
            vtx,
            hoisted,
            a_flat,
            b_flat,
            row_err_flat,
            cert_lb_poly,
            cert_ub_poly,
            unit_cert_bnd,
            m_poly,
            p,
        );
    }

    while hit_sides != 0 {
        let side = hit_sides.trailing_zeros() as usize;
        hit_sides &= hit_sides - 1;
        let dim = side >> 1;
        let is_pos = (side & 1) == 0;
        let r = undec_dom_rows[dim][side & 1] as usize;
        let err_r = *row_err_flat.get_unchecked(r);
        if !err_r.is_finite() {
            continue;
        }
        let cert = ConeCertCtx {
            hoisted: &*hoisted,
            a_cand64: &a_flat[r * p..],
            cert_lb: cert_lb_unit,
            cert_ub: cert_ub_unit,
            y32: &vtx.bt[dim],
            b_cand64: *b_flat.get_unchecked(r),
            err_cand64: err_r.max(0.0),
            b_dom: unit_cert_bnd,
            max_row_err: ctx.max_row_err,
            p_dyn: p,
            touches_dom: true,
            zero_in_box: true,
            strict_lt: true,
        };
        if cone_bound_hoisted_impl::<T, CAP, P_FIXED, false, true>(vtx, &cert, !is_pos).0 {
            *state.get_unchecked_mut(r) = RowState::Redundant;
            *skip_mask.get_unchecked_mut(r) = 1;
            *inv_s32.get_unchecked_mut(r) = 0.0;
            if inv_s64_ready {
                *hs64.active_mask.get_unchecked_mut(r) = 0;
                *inv_s64.get_unchecked_mut(r) = 0.0;
            }
            *undec_dom_mask &= !(1u64 << side);
            undec_dom_rows[dim][side & 1] = u16::MAX;
        }
    }
}

/// Direct `vtx.bt[dim]` normal-cone redundancy sweep over undecided canonical domain-box walls
/// with zero-spill tightened clamped-negative `y_+` pre-filter and `hint_row` chaining.
#[inline(always)]
pub(crate) unsafe fn cone_scan_dom_box_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &mut ConeScanCtx<'_, CAP>,
    want_hint: bool,
) -> Option<usize> {
    let p = eff_p::<P_FIXED>(ctx.p_dyn);
    let m_poly = ctx.m_poly;
    let cur_mask = *ctx.undec_dom_mask;
    if cur_mask == 0 {
        return None;
    }
    let mut virt_mask = 0u64;
    for k in 0..p {
        let rb = vtx.basis[k] as usize;
        if rb >= m_poly {
            let bside = rb - m_poly;
            if bside < 64 {
                virt_mask |= 1u64 << bside;
            }
        }
    }
    let check_mask = cur_mask & !virt_mask;
    if check_mask == 0 {
        return None;
    }

    let v_ymin_thr = _mm256_set1_ps(-5e-4_f32);
    let v_ypos_thr = _mm256_set1_ps(5e-4_f32);
    let v_zero = _mm256_setzero_ps();
    let v_sign = _mm256_set1_ps(-0.0_f32);
    let vv_cap = 1e-4_f32 * ctx.scale32;
    let dom_coeff = ctx.dom_box_base_coeff + ctx.s_bas_min_cached;
    let dom_coeff_ok = dom_coeff > 0.0 && dom_coeff.is_finite();

    let mut hit_sides = 0u64;
    let mut neg_cnts = core::mem::MaybeUninit::<[u8; 64]>::uninit();
    let nc_ptr = neg_cnts.as_mut_ptr().cast::<u8>();
    let mut best_cnt = u32::MAX;
    let mut best_row = usize::MAX;
    let mut rem_dims = check_mask;

    macro_rules! eval_dom_side {
        ($side:expr, $r:expr, $nc:expr, $gap:expr, $y_neg_sum_expr:expr) => {{
            let nc: u32 = $nc;
            let pass = if nc == 0 {
                true
            } else if nc < (p as u32) && $gap > 0.0 && dom_coeff_ok {
                ($y_neg_sum_expr) * dom_coeff < $gap
            } else {
                false
            };
            if pass {
                hit_sides |= 1u64 << $side;
                if want_hint {
                    nc_ptr.add($side).write(nc as u8);
                }
            } else if want_hint && nc > 0 && nc < best_cnt {
                best_cnt = nc;
                best_row = $r;
            }
        }};
    }

    while rem_dims != 0 {
        let bit_idx = rem_dims.trailing_zeros() as usize;
        let dim = bit_idx >> 1;
        let pair_mask = (check_mask >> (2 * dim)) & 3;
        rem_dims &= !(3u64 << (2 * dim));

        let mut want_pos = false;
        let mut r_pos = usize::MAX;
        let mut gap_pos = 0.0f32;
        if (pair_mask & 1) != 0 {
            let side = 2 * dim;
            let r = ctx.undec_dom_rows[dim][0] as usize;
            if ctx.ws.state[r] != RowState::Unknown {
                *ctx.undec_dom_mask &= !(1u64 << side);
                ctx.undec_dom_rows[dim][0] = u16::MAX;
            } else {
                gap_pos = *ctx.ws.hs32.b.get_unchecked(r) - vtx.x[dim];
                if gap_pos >= -vv_cap {
                    want_pos = true;
                    r_pos = r;
                }
            }
        }
        let mut want_neg = false;
        let mut r_neg = usize::MAX;
        let mut gap_neg = 0.0f32;
        if (pair_mask & 2) != 0 {
            let side = 2 * dim + 1;
            let r = ctx.undec_dom_rows[dim][1] as usize;
            if ctx.ws.state[r] != RowState::Unknown {
                *ctx.undec_dom_mask &= !(1u64 << side);
                ctx.undec_dom_rows[dim][1] = u16::MAX;
            } else {
                gap_neg = *ctx.ws.hs32.b.get_unchecked(r) + vtx.x[dim];
                if gap_neg >= -vv_cap {
                    want_neg = true;
                    r_neg = r;
                }
            }
        }
        if !want_pos && !want_neg {
            continue;
        }
        if T == 1 && P_FIXED > 0 {
            let t_mask: u32 = (1u32 << P_FIXED) - 1;
            let bt_d = _mm256_load_ps(vtx.bt[dim].as_ptr());
            let bt_m = if P_FIXED < 8 {
                _mm256_and_ps(bt_d, tile_valid_mask_ps(P_FIXED))
            } else {
                bt_d
            };
            if want_pos {
                let neg_m = (!(_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(bt_d, v_ymin_thr))
                    as u32))
                    & t_mask;
                eval_dom_side!(
                    2 * dim,
                    r_pos,
                    neg_m.count_ones(),
                    gap_pos,
                    hsum256_ps(_mm256_max_ps(v_zero, _mm256_xor_ps(bt_m, v_sign)))
                );
            }
            if want_neg {
                let neg_m = (!(_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(bt_d, v_ypos_thr))
                    as u32))
                    & t_mask;
                eval_dom_side!(
                    2 * dim + 1,
                    r_neg,
                    neg_m.count_ones(),
                    gap_neg,
                    hsum256_ps(_mm256_max_ps(v_zero, bt_m))
                );
            }
        } else {
            let mut nc_p = 0u32;
            let mut nc_n = 0u32;
            let mut neg_sum_v = v_zero;
            let mut pos_sum_v = v_zero;
            for t in 0..T {
                let nl = tile_active_lanes(p, t);
                if nl == 0 {
                    break;
                }
                let t_mask: u32 = (1u32 << nl) - 1;
                let bt_d = _mm256_load_ps(vtx.bt[dim].as_ptr().add(8 * t));
                let bt_m = if nl < 8 {
                    _mm256_and_ps(bt_d, tile_valid_mask_ps(nl))
                } else {
                    bt_d
                };
                if want_pos {
                    let neg_m = (!(_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(bt_d, v_ymin_thr))
                        as u32))
                        & t_mask;
                    nc_p += neg_m.count_ones();
                    neg_sum_v = _mm256_add_ps(
                        neg_sum_v,
                        _mm256_max_ps(v_zero, _mm256_xor_ps(bt_m, v_sign)),
                    );
                }
                if want_neg {
                    let neg_m = (!(_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(bt_d, v_ypos_thr))
                        as u32))
                        & t_mask;
                    nc_n += neg_m.count_ones();
                    pos_sum_v = _mm256_add_ps(pos_sum_v, _mm256_max_ps(v_zero, bt_m));
                }
            }
            if want_pos {
                eval_dom_side!(2 * dim, r_pos, nc_p, gap_pos, hsum256_ps(neg_sum_v));
            }
            if want_neg {
                eval_dom_side!(2 * dim + 1, r_neg, nc_n, gap_neg, hsum256_ps(pos_sum_v));
            }
        }
    }

    if hit_sides != 0 {
        cone_scan_dom_box_verify_cold_avx2::<T, CAP, P_FIXED>(vtx, ctx, hit_sides);
        if want_hint {
            let mut surv = hit_sides & *ctx.undec_dom_mask;
            while surv != 0 {
                let side = surv.trailing_zeros() as usize;
                surv &= surv - 1;
                let nc = *nc_ptr.add(side) as u32;
                if nc > 0 && nc < best_cnt {
                    let r = ctx.undec_dom_rows[side >> 1][side & 1] as usize;
                    if r < m_poly {
                        best_cnt = nc;
                        best_row = r;
                    }
                }
            }
        }
    }
    if want_hint && best_row != usize::MAX {
        Some(best_row)
    } else {
        None
    }
}

#[inline(always)]
unsafe fn prep_f32_slack_dx_avx2(
    cur_theta: &[f64],
    pt: &[f64],
    scale_x: f64,
    p: usize,
) -> (bool, [f32; crate::minrep::MAX_P_F32], f32, f64) {
    let mut c_inf = 0.0f64;
    let mut dx32 = [0.0f32; crate::minrep::MAX_P_F32];
    let mut dx32_inf = 0.0f32;
    let mut can_use_f32 = true;
    for j in 0..p {
        let pj = *pt.get_unchecked(j);
        let ct = *cur_theta.get_unchecked(j);
        c_inf = c_inf.max(ct.abs()).max(pj.abs());
        let d = ((pj - ct) * scale_x) as f32;
        if !d.is_finite() || d.abs() > 1e30_f32 {
            can_use_f32 = false;
        } else {
            dx32[j] = d;
            dx32_inf = dx32_inf.max(d.abs());
        }
    }
    (can_use_f32, dx32, dx32_inf, c_inf)
}

#[inline(always)]
unsafe fn soa_dot16_hoist8_f32_avx2(
    a_ptr: *const f32,
    stride: usize,
    base: usize,
    v: *const f32,
    vh: &[__m256; 8],
    p: usize,
) -> (__m256, __m256) {
    let v0 = *vh.get_unchecked(0);
    let mut a0_0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base)), v0);
    let mut a0_1 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base + 8)), v0);
    if p < 2 {
        return (a0_0, a0_1);
    }
    let v1 = *vh.get_unchecked(1);
    let p1 = a_ptr.add(stride + base);
    let mut a1_0 = _mm256_mul_ps(_mm256_loadu_ps(p1), v1);
    let mut a1_1 = _mm256_mul_ps(_mm256_loadu_ps(p1.add(8)), v1);
    let h_lim = p.min(8);
    let mut j = 2usize;
    while j + 1 < h_lim {
        let vj0 = *vh.get_unchecked(j);
        let vj1 = *vh.get_unchecked(j + 1);
        let q0 = a_ptr.add(j * stride + base);
        let q1 = a_ptr.add((j + 1) * stride + base);
        a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0), vj0, a0_0);
        a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(8)), vj0, a0_1);
        a1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q1), vj1, a1_0);
        a1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(8)), vj1, a1_1);
        j += 2;
    }
    if j < h_lim {
        let vj0 = *vh.get_unchecked(j);
        let q0 = a_ptr.add(j * stride + base);
        a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0), vj0, a0_0);
        a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(8)), vj0, a0_1);
        j += 1;
    }
    while j + 1 < p {
        let vj0 = _mm256_set1_ps(*v.add(j));
        let vj1 = _mm256_set1_ps(*v.add(j + 1));
        let q0 = a_ptr.add(j * stride + base);
        let q1 = a_ptr.add((j + 1) * stride + base);
        a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0), vj0, a0_0);
        a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(8)), vj0, a0_1);
        a1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q1), vj1, a1_0);
        a1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(8)), vj1, a1_1);
        j += 2;
    }
    if j < p {
        let vj0 = _mm256_set1_ps(*v.add(j));
        let q0 = a_ptr.add(j * stride + base);
        a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0), vj0, a0_0);
        a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(8)), vj0, a0_1);
    }
    (_mm256_add_ps(a0_0, a1_0), _mm256_add_ps(a0_1, a1_1))
}

#[inline(always)]
unsafe fn soa_dot8_hoist8_f32_avx2(
    a_ptr: *const f32,
    stride: usize,
    base: usize,
    v: *const f32,
    vh: &[__m256; 8],
    p: usize,
) -> __m256 {
    let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(base)), *vh.get_unchecked(0));
    if p < 2 {
        return a0;
    }
    let mut a1 = _mm256_mul_ps(
        _mm256_loadu_ps(a_ptr.add(stride + base)),
        *vh.get_unchecked(1),
    );
    let h_lim = p.min(8);
    let mut j = 2usize;
    while j + 1 < h_lim {
        a0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add(j * stride + base)),
            *vh.get_unchecked(j),
            a0,
        );
        a1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add((j + 1) * stride + base)),
            *vh.get_unchecked(j + 1),
            a1,
        );
        j += 2;
    }
    if j < h_lim {
        a0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add(j * stride + base)),
            *vh.get_unchecked(j),
            a0,
        );
        j += 1;
    }
    while j + 1 < p {
        a0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add(j * stride + base)),
            _mm256_set1_ps(*v.add(j)),
            a0,
        );
        a1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add((j + 1) * stride + base)),
            _mm256_set1_ps(*v.add(j + 1)),
            a1,
        );
        j += 2;
    }
    if j < p {
        a0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a_ptr.add(j * stride + base)),
            _mm256_set1_ps(*v.add(j)),
            a0,
        );
    }
    _mm256_add_ps(a0, a1)
}

/// Shared 16-wide/8-wide `f32` SoA pre-filtered exact `f64` witness row check (used by both
/// full-table `verify_witness_f64_avx2` and kept-only `verify_witness_dom_tail_avx2`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn verify_witness_soa_rows_avx2(
    a32_ptr: *const f32,
    b32_ptr: *const f32,
    stride: usize,
    n_rows: usize,
    row_map: Option<*const usize>,
    state_opt: Option<&[RowState]>,
    skip_opt: Option<&[u8]>,
    a_base: *const f64,
    b_flat: &[f64],
    cur_theta: &[f64],
    theta_w: &[f64],
    scale_x: f64,
    higham_g: f64,
    p_th_inf: f64,
    rel_eps: f32,
    min_f32_rows: usize,
    target: usize,
    p: usize,
) -> bool {
    macro_rules! check_idx {
        ($pos:expr) => {{
            let r = match row_map {
                Some(mp) => *mp.add($pos),
                None => $pos,
            };
            let active = match state_opt {
                Some(st) => *st.get_unchecked(r) != RowState::Redundant,
                None => true,
            };
            if r != target
                && active
                && !check_witness_row_avx2::<0>(
                    a_base.add(r * p),
                    *b_flat.get_unchecked(r),
                    theta_w.as_ptr(),
                    higham_g,
                    p_th_inf,
                    false,
                    p,
                )
            {
                return false;
            }
        }};
    }
    let (can_f32_dx, dx32, dx32_inf, c_inf) =
        prep_f32_slack_dx_avx2(cur_theta, theta_w, scale_x, p);
    let base_guard = 32.0 * f32::EPSILON * (p as f32) * dx32_inf
        + (scale_x * 1e-11 * (1.0 + c_inf + p_th_inf)) as f32
        + 64.0 * f32::MIN_POSITIVE;
    let can_use_f32 = can_f32_dx
        && n_rows >= min_f32_rows
        && scale_x.is_finite()
        && scale_x > 0.0
        && base_guard.is_finite();
    if !can_use_f32 {
        for pos in 0..n_rows {
            check_idx!(pos);
        }
        return true;
    }

    let zero16 = _mm_setzero_si128();
    let sg = _mm256_set1_ps(-0.0);
    let v_rel = _mm256_set1_ps(rel_eps);
    let v_thr = _mm256_set1_ps(base_guard);
    let mut dx_h = [_mm256_setzero_ps(); 8];
    for j in 0..p.min(8) {
        dx_h[j] = _mm256_set1_ps(dx32[j]);
    }
    let mut base = 0usize;
    while base + 16 <= n_rows {
        if let Some(sk) = skip_opt {
            let sk16 = _mm_loadu_si128(sk.as_ptr().add(base) as *const __m128i);
            if _mm_movemask_epi8(_mm_cmpeq_epi8(sk16, zero16)) == 0 {
                base += 16;
                continue;
            }
        }
        let (d0, d1) = soa_dot16_hoist8_f32_avx2(a32_ptr, stride, base, dx32.as_ptr(), &dx_h, p);
        let b0 = _mm256_loadu_ps(b32_ptr.add(base));
        let b1 = _mm256_loadu_ps(b32_ptr.add(base + 8));
        let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(
            _mm256_sub_ps(b0, d0),
            _mm256_fmadd_ps(v_rel, _mm256_andnot_ps(sg, b0), v_thr),
        )) as u32;
        let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(
            _mm256_sub_ps(b1, d1),
            _mm256_fmadd_ps(v_rel, _mm256_andnot_ps(sg, b1), v_thr),
        )) as u32;
        let mut msk = m0 | (m1 << 8);
        while msk != 0 {
            let l = msk.trailing_zeros() as usize;
            msk &= msk - 1;
            check_idx!(base + l);
        }
        base += 16;
    }
    while base < n_rows {
        let lane_mask = if base + 8 <= n_rows {
            0xFFu32
        } else {
            (1u32 << (n_rows - base)) - 1
        };
        let dot_v = soa_dot8_hoist8_f32_avx2(a32_ptr, stride, base, dx32.as_ptr(), &dx_h, p);
        let b_v = _mm256_loadu_ps(b32_ptr.add(base));
        let margin_v = _mm256_fmadd_ps(v_rel, _mm256_andnot_ps(sg, b_v), v_thr);
        let mut msk = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(
            _mm256_sub_ps(b_v, dot_v),
            margin_v,
        )) as u32)
            & lane_mask;
        while msk != 0 {
            let l = msk.trailing_zeros() as usize;
            msk &= msk - 1;
            check_idx!(base + l);
        }
        base += 8;
    }
    true
}

/// 8-wide `f32` L1 SoA witness pre-filter with exact inline `f64` AVX2 verification (non-generic).
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn verify_witness_f64_avx2(
    hs32: &HalfspaceSoA<f32>,
    a_flat: &[f64],
    b_flat: &[f64],
    cur_theta: &[f64],
    state: &[RowState],
    skip_mask: &[u8],
    m: usize,
    p: usize,
    scale_x: f64,
    target: usize,
    theta_w: &[f64],
) -> bool {
    let mut th_inf = 0.0f64;
    for j in 0..p {
        let av = (*theta_w.get_unchecked(j)).abs();
        if !av.is_finite() {
            return false;
        }
        if av > th_inf {
            th_inf = av;
        }
    }
    let p_th_inf = (p as f64) * th_inf;
    let higham_g = ((p + 3) as f64) * (0.5 * f64::EPSILON);
    let a_base = a_flat.as_ptr();
    if !check_witness_row_avx2::<0>(
        a_base.add(target * p),
        b_flat[target],
        theta_w.as_ptr(),
        higham_g,
        p_th_inf,
        true,
        p,
    ) {
        return false;
    }
    debug_assert!(hs32.b.len() >= align_up(m, 8) && hs32.q_pad >= align_up(m, 8));
    let skip_opt = (p > 8 && m >= 32 && skip_mask.len() >= m).then_some(skip_mask);
    verify_witness_soa_rows_avx2(
        hs32.a_cols.as_ptr(),
        hs32.b.as_ptr(),
        hs32.q_pad,
        m,
        None,
        Some(state),
        skip_opt,
        a_base,
        b_flat,
        cur_theta,
        theta_w,
        scale_x,
        higham_g,
        p_th_inf,
        32.0 * f32::EPSILON,
        1,
        target,
        p,
    )
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn check_min_slack_row_avx2(
    a_base: *const f64,
    b_flat: &[f64],
    row_err_flat: &[f64],
    pt_ptr: *const f64,
    pt_inf: f64,
    idx: usize,
    s_min: &mut f64,
    p: usize,
) -> bool {
    let b = *b_flat.get_unchecked(idx);
    let er_raw = *row_err_flat.get_unchecked(idx);
    if !er_raw.is_finite() {
        *s_min = 0.0;
        return false;
    }
    let err_r = er_raw.max(0.0);
    let row = a_base.add(idx * p);
    let (dot_fast, abs_dot) = if p >= 4 {
        let abs_m = _mm256_set1_pd(-0.0);
        let r0 = _mm256_loadu_pd(row);
        let p0 = _mm256_loadu_pd(pt_ptr);
        let mut vd = _mm256_mul_pd(r0, p0);
        let mut va = _mm256_andnot_pd(abs_m, vd);
        let mut j = 4usize;
        while j + 4 <= p {
            let rv = _mm256_loadu_pd(row.add(j));
            let pv = _mm256_loadu_pd(pt_ptr.add(j));
            vd = _mm256_fmadd_pd(rv, pv, vd);
            va = _mm256_fmadd_pd(_mm256_andnot_pd(abs_m, rv), _mm256_andnot_pd(abs_m, pv), va);
            j += 4;
        }
        let mut d = hsum256_pd(vd);
        let mut a = hsum256_pd(va);
        while j < p {
            let rj = *row.add(j);
            let pj = *pt_ptr.add(j);
            d = fma_f64_avx2(rj, pj, d);
            a = fma_f64_avx2(rj.abs(), pj.abs(), a);
            j += 1;
        }
        (d, a)
    } else {
        let mut d = 0.0f64;
        let mut a = 0.0f64;
        for j in 0..p {
            let rj = *row.add(j);
            let pj = *pt_ptr.add(j);
            d = fma_f64_avx2(rj, pj, d);
            a = fma_f64_avx2(rj.abs(), pj.abs(), a);
        }
        (d, a)
    };
    let fm = ((p + 4) as f64) * (0.5 * f64::EPSILON) * abs_dot
        + 4.0e-16 * (dot_fast.abs() + b.abs() + pt_inf + 1.0);
    let s_lo = b - err_r - dot_fast - fm;
    let s_hi = b - err_r - dot_fast + fm;
    if s_lo.is_finite() && fm.is_finite() && s_lo > 16.0 * fm {
        if s_lo < *s_min {
            *s_min = s_lo;
        }
        return true;
    }
    if s_hi.is_finite() && fm.is_finite() && s_hi <= 0.0 {
        *s_min = 0.0;
        return false;
    }
    let (dot, dot_err) = neumaier_dot_with_err_avx2::<0>(row, pt_ptr, p);
    let s = b - err_r - dot - dot_err - 4.0e-16 * (dot.abs() + b.abs() + pt_inf + 1.0);
    if !s.is_finite() || s <= 0.0 {
        *s_min = 0.0;
        return false;
    }
    if s < *s_min {
        *s_min = s;
    }
    true
}

/// Rigorous capped lower bound on `min_{r != target, active} (b_r - err_r - a_r^T pt)` up to `cap`.
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn min_other_slack_capped_f64_avx2(
    hs32: &HalfspaceSoA<f32>,
    a_flat: &[f64],
    b_flat: &[f64],
    row_err_flat: &[f64],
    cur_theta: &[f64],
    state: &[RowState],
    m: usize,
    p: usize,
    scale_x: f64,
    max_row_err: f64,
    target: usize,
    pt: &[f64],
    cap: f64,
) -> f64 {
    let mut pt_inf = 0.0f64;
    for j in 0..p {
        let av = (*pt.get_unchecked(j)).abs();
        if !av.is_finite() {
            return 0.0;
        }
        if av > pt_inf {
            pt_inf = av;
        }
    }
    let a_base = a_flat.as_ptr();
    let mut s_min = cap;
    let (can_use_f32, dx32, dx32_inf, c_inf) = prep_f32_slack_dx_avx2(cur_theta, pt, scale_x, p);
    if !can_use_f32 {
        for idx in 0..m {
            if idx != target
                && state[idx] != RowState::Redundant
                && !check_min_slack_row_avx2(
                    a_base,
                    b_flat,
                    row_err_flat,
                    pt.as_ptr(),
                    pt_inf,
                    idx,
                    &mut s_min,
                    p,
                )
            {
                return 0.0;
            }
        }
        return s_min;
    }

    let q_pad = hs32.q_pad;
    let a32_ptr = hs32.a_cols.as_ptr();
    let b32_ptr = hs32.b.as_ptr();
    let sg = _mm256_set1_ps(-0.0);
    let v_rel = _mm256_set1_ps(32.0 * f32::EPSILON);
    let base_guard =
        32.0 * f32::EPSILON * (p as f32) * dx32_inf + (scale_x * 1e-11 * (1.0 + c_inf)) as f32;
    let cap_scaled = ((cap + max_row_err) * scale_x) as f32;
    let v_base_guard = _mm256_set1_ps(base_guard);
    let v_thr = _mm256_set1_ps(if cap_scaled.is_finite() {
        base_guard + cap_scaled
    } else {
        f32::INFINITY
    });
    let mut dx_h = [_mm256_setzero_ps(); 8];
    for j in 0..p.min(8) {
        dx_h[j] = _mm256_set1_ps(dx32[j]);
    }

    debug_assert!(hs32.b.len() >= align_up(m, 8) && q_pad >= align_up(m, 8));
    let mut suspects = [0usize; 32];
    let mut n_susp = 0usize;

    macro_rules! process_min_slack_masks {
        ($base:expr, $v_msk_in:expr, $m_msk_in:expr) => {{
            let mut v_msk = $v_msk_in;
            while v_msk != 0 {
                let l = v_msk.trailing_zeros() as usize;
                v_msk &= v_msk - 1;
                let idx = $base + l;
                if idx != target
                    && *state.get_unchecked(idx) != RowState::Redundant
                    && !check_min_slack_row_avx2(
                        a_base,
                        b_flat,
                        row_err_flat,
                        pt.as_ptr(),
                        pt_inf,
                        idx,
                        &mut s_min,
                        p,
                    )
                {
                    return 0.0;
                }
            }
            let mut msk = $m_msk_in & !$v_msk_in;
            while msk != 0 {
                let l = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let idx = $base + l;
                if idx != target && *state.get_unchecked(idx) != RowState::Redundant {
                    if n_susp < suspects.len() {
                        suspects[n_susp] = idx;
                        n_susp += 1;
                    } else if !check_min_slack_row_avx2(
                        a_base,
                        b_flat,
                        row_err_flat,
                        pt.as_ptr(),
                        pt_inf,
                        idx,
                        &mut s_min,
                        p,
                    ) {
                        return 0.0;
                    }
                }
            }
        }};
    }

    macro_rules! eval_min_slack_8 {
        ($b_v:expr, $dot_v:expr) => {{
            let b_abs = _mm256_andnot_ps(sg, $b_v);
            let err_v = _mm256_fmadd_ps(v_rel, b_abs, v_base_guard);
            let mar_v = _mm256_fmadd_ps(v_rel, b_abs, v_thr);
            let sl_v = _mm256_sub_ps($b_v, $dot_v);
            (
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(sl_v, _mm256_xor_ps(err_v, sg)))
                    as u32,
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGT_UQ>(sl_v, mar_v)) as u32,
            )
        }};
    }

    let mut base = 0usize;
    while base + 16 <= m {
        let (dot0, dot1) = soa_dot16_hoist8_f32_avx2(a32_ptr, q_pad, base, dx32.as_ptr(), &dx_h, p);
        let (v0, m0) = eval_min_slack_8!(_mm256_loadu_ps(b32_ptr.add(base)), dot0);
        let (v1, m1) = eval_min_slack_8!(_mm256_loadu_ps(b32_ptr.add(base + 8)), dot1);
        process_min_slack_masks!(base, v0 | (v1 << 8), m0 | (m1 << 8));
        base += 16;
    }
    while base < m {
        let lane_mask = if base + 8 <= m {
            0xFFu32
        } else {
            (1u32 << (m - base)) - 1
        };
        let dot_v = soa_dot8_hoist8_f32_avx2(a32_ptr, q_pad, base, dx32.as_ptr(), &dx_h, p);
        let (v0, m0) = eval_min_slack_8!(_mm256_loadu_ps(b32_ptr.add(base)), dot_v);
        process_min_slack_masks!(base, v0 & lane_mask, m0 & lane_mask);
        base += 8;
    }
    for si in 0..n_susp {
        let idx = suspects[si];
        if !check_min_slack_row_avx2(
            a_base,
            b_flat,
            row_err_flat,
            pt.as_ptr(),
            pt_inf,
            idx,
            &mut s_min,
            p,
        ) {
            return 0.0;
        }
    }
    s_min
}

/// Division-free 4-wide `f64` ray shoot with directed-rounding upper bounds `u_hi = max(0, a^T d + err) * inv_s64`.
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
unsafe fn ray_shoot_soa_f64_core_avx2(
    hs64: &HalfspaceSoA<f64>,
    inv_s64: &[f64],
    dir: &[f64],
    skip_mask: &[u8],
    p: usize,
) -> (Option<usize>, f64, f64) {
    let q = hs64.q;
    let q_pad = hs64.q_pad;
    if q == 0 {
        return (None, f64::INFINITY, f64::INFINITY);
    }
    for j in 0..p {
        if !dir[j].is_finite() {
            return (None, f64::INFINITY, f64::INFINITY);
        }
    }

    let a_ptr = hs64.a_cols.as_ptr();
    let inv_ptr = inv_s64.as_ptr();
    let m_ptr = hs64.active_mask.as_ptr();
    let v_zero = _mm256_setzero_pd();
    let v_zero_i = _mm256_setzero_si256();
    let v_err_ad = _mm256_set1_pd(((p + 6) as f64) * f64::EPSILON);
    let mut hit_idx = None;
    let mut u1 = 0.0f64;
    let mut u2 = 0.0f64;
    let mut v_u2 = v_zero;
    let mut nf_acc = v_zero;
    let mut u_buf = [0.0f64; 4];

    let mut base = 0usize;
    while base < q {
        let act_u32 = (m_ptr.add(base) as *const u32).read_unaligned();
        if act_u32 != 0 {
            let mut v_ad = _mm256_mul_pd(_mm256_loadu_pd(a_ptr.add(base)), _mm256_set1_pd(dir[0]));
            for j in 1..p {
                v_ad = _mm256_fmadd_pd(
                    _mm256_loadu_pd(a_ptr.add(j * q_pad + base)),
                    _mm256_set1_pd(*dir.get_unchecked(j)),
                    v_ad,
                );
            }
            let v_ad_hi = _mm256_add_pd(v_ad, v_err_ad);
            let gt_dir = _mm256_cmp_pd::<_CMP_GT_OQ>(v_ad_hi, v_zero);
            let v_u = _mm256_mul_pd(v_ad_hi, _mm256_loadu_pd(inv_ptr.add(base)));
            let act_i64 = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(act_u32 as i32));
            let act_m = _mm256_castsi256_pd(_mm256_cmpgt_epi64(act_i64, v_zero_i));
            let ad_act = _mm256_and_pd(act_m, v_ad_hi);
            let u_act = _mm256_and_pd(act_m, v_u);
            nf_acc = _mm256_add_pd(
                nf_acc,
                _mm256_add_pd(_mm256_sub_pd(ad_act, ad_act), _mm256_sub_pd(u_act, u_act)),
            );
            let mut mask = _mm256_movemask_pd(_mm256_and_pd(
                gt_dir,
                _mm256_cmp_pd::<_CMP_GT_OQ>(v_u, v_u2),
            )) as u32;
            if mask != 0 {
                _mm256_storeu_pd(u_buf.as_mut_ptr(), v_u);
                while mask != 0 {
                    let l = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = base + l;
                    if idx >= q || *m_ptr.add(idx) == 0 || *skip_mask.get_unchecked(idx) != 0 {
                        continue;
                    }
                    let u = u_buf[l];
                    if u > u1 {
                        u2 = u1;
                        u1 = u;
                        hit_idx = Some(idx);
                    } else if u > u2 {
                        u2 = u;
                    }
                }
                v_u2 = _mm256_set1_pd(u2);
            }
        }
        base += 4;
    }
    if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(nf_acc, v_zero)) != 0xF
        || hit_idx.is_none()
        || !u1.is_finite()
        || u1 <= 0.0
        || !u2.is_finite()
    {
        return (None, f64::INFINITY, f64::INFINITY);
    }
    let t_min = 1.0 / u1;
    let u2_hi = u2 * (1.0 + 8.0 * f64::EPSILON);
    (hit_idx, t_min, u2_hi)
}

#[inline(always)]
pub(crate) unsafe fn ray_shoot_soa_f64_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    hs64: &HalfspaceSoA<f64>,
    inv_s64: &[f64],
    dir: &[f64; CAP],
    skip_mask: &[u8],
    p_dyn: usize,
) -> (Option<usize>, f64, f64) {
    ray_shoot_soa_f64_core_avx2(hs64, inv_s64, dir, skip_mask, eff_p::<P_FIXED>(p_dyn))
}

#[inline(always)]
pub(crate) unsafe fn basis_cone_interior_dir_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    p_dyn: usize,
) -> [f32; CAP] {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut c_rep = [0.0f32; CAP];
    vtx.yk = [0.0; CAP];
    let m = ctx.m_poly;
    let a32 = ctx.hs32.a_cols.as_ptr();
    let cs = ctx.hs32.q_pad;
    for k in 0..p {
        let w_k = 1.0f32 + 0.03125f32 * (k as f32);
        vtx.yk[k] = w_k;
        let r = vtx.basis[k] as usize;
        if r < m {
            for j in 0..p {
                c_rep[j] = fma_f32_avx2(w_k, *a32.add(j * cs + r), c_rep[j]);
            }
        } else {
            let o = r - m;
            let dim = o >> 1;
            if (o & 1) == 0 {
                c_rep[dim] += w_k;
            } else {
                c_rep[dim] -= w_k;
            }
        }
    }
    c_rep
}

/// Ensure `vtx.yk = B^{-T} c_dual` lies in the nonnegative dual cone.
#[inline(always)]
pub(crate) unsafe fn ensure_dual_cone_feasible_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    c_dual: &mut [f32; CAP],
    yk_precomputed: bool,
    p_dyn: usize,
) -> u8 {
    let p = eff_p::<P_FIXED>(p_dyn);
    if !yk_precomputed {
        vtx.yk = matvec_bt_avx2::<T, CAP, P_FIXED>(vtx, c_dual, p);
    }
    let mut min_y = f32::INFINITY;
    for k in 0..p {
        let yk = vtx.yk[k];
        if !yk.is_finite() {
            return 0;
        }
        if yk < min_y {
            min_y = yk;
        }
    }
    if min_y < 1e-5_f32 {
        let eps = (-min_y + 2e-5_f32).max(2e-5_f32);
        for k in 0..p {
            let wk = eps * (1.0f32 + 0.03125f32 * (k as f32));
            let (a_bk, _) = vtx.row_a_b::<P_FIXED>(ctx, vtx.basis[k] as usize, p);
            for j in 0..p {
                c_dual[j] = fma_f32_avx2(wk, a_bk[j], c_dual[j]);
            }
            vtx.yk[k] = (vtx.yk[k] + wk).max(1e-6_f32);
        }
        return 2;
    }
    1
}

#[inline(always)]
pub(crate) unsafe fn enter_w_and_delta_rhs_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    enter: usize,
    enter_ki: usize,
    p_dyn: usize,
) -> ([__m256; T], f32) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut wv = [_mm256_setzero_ps(); T];
    if enter >= ctx.m_poly {
        let o = enter - ctx.m_poly;
        let dim = o >> 1;
        if (o & 1) == 0 {
            for t in 0..T {
                wv[t] = _mm256_load_ps(vtx.bt[dim].as_ptr().add(8 * t));
            }
            (wv, ctx.box_pos32[dim] - vtx.x[dim])
        } else {
            let sign_v = _mm256_set1_ps(-0.0);
            for t in 0..T {
                wv[t] = _mm256_xor_ps(_mm256_load_ps(vtx.bt[dim].as_ptr().add(8 * t)), sign_v);
            }
            (wv, ctx.box_neg32[dim] + vtx.x[dim])
        }
    } else {
        let (a32, cs, row_i, b_val) = if enter_ki < ctx.kept_poly.len() {
            debug_assert_eq!(*ctx.kept_poly.get_unchecked(enter_ki), enter);
            (
                ctx.kc.as_ptr(),
                ctx.ks,
                enter_ki,
                *ctx.kb.get_unchecked(enter_ki),
            )
        } else {
            (
                ctx.hs32.a_cols.as_ptr(),
                ctx.hs32.q_pad,
                enter,
                *ctx.hs32.b.get_unchecked(enter),
            )
        };
        debug_assert!(p >= 2);
        let a0_0 = *a32.add(row_i);
        let a0_1 = *a32.add(cs + row_i);
        let va0 = _mm256_set1_ps(a0_0);
        let va1 = _mm256_set1_ps(a0_1);
        let p0 = vtx.bt.get_unchecked(0).as_ptr();
        let p1 = vtx.bt.get_unchecked(1).as_ptr();
        let mut wv0 = [_mm256_setzero_ps(); T];
        let mut wv1 = [_mm256_setzero_ps(); T];
        for t in 0..T {
            let off = 8 * t;
            wv0[t] = _mm256_mul_ps(_mm256_load_ps(p0.add(off)), va0);
            wv1[t] = _mm256_mul_ps(_mm256_load_ps(p1.add(off)), va1);
        }
        let mut ax0 = a0_0 * vtx.x[0];
        let mut ax1 = a0_1 * vtx.x[1];
        let mut j = 2usize;
        while j + 1 < p {
            let a0 = *a32.add(j * cs + row_i);
            let a1 = *a32.add((j + 1) * cs + row_i);
            let va0 = _mm256_set1_ps(a0);
            let va1 = _mm256_set1_ps(a1);
            let r0 = vtx.bt.get_unchecked(j).as_ptr();
            let r1 = vtx.bt.get_unchecked(j + 1).as_ptr();
            for t in 0..T {
                let off = 8 * t;
                wv0[t] = _mm256_fmadd_ps(_mm256_load_ps(r0.add(off)), va0, wv0[t]);
                wv1[t] = _mm256_fmadd_ps(_mm256_load_ps(r1.add(off)), va1, wv1[t]);
            }
            ax0 = fma_f32_avx2(a0, *vtx.x.get_unchecked(j), ax0);
            ax1 = fma_f32_avx2(a1, *vtx.x.get_unchecked(j + 1), ax1);
            j += 2;
        }
        if j < p {
            let a0 = *a32.add(j * cs + row_i);
            let va0 = _mm256_set1_ps(a0);
            let r0 = vtx.bt.get_unchecked(j).as_ptr();
            for t in 0..T {
                let off = 8 * t;
                wv0[t] = _mm256_fmadd_ps(_mm256_load_ps(r0.add(off)), va0, wv0[t]);
            }
            ax0 = fma_f32_avx2(a0, *vtx.x.get_unchecked(j), ax0);
        }
        for t in 0..T {
            wv[t] = _mm256_add_ps(wv0[t], wv1[t]);
        }
        (wv, b_val - (ax0 + ax1))
    }
}

/// Refactorize the current basis and rebuild dual multipliers.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn refact_vtx_and_dual_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    c_dual: &mut [f32; CAP],
    clamp_dual: bool,
    p_dyn: usize,
) -> u8 {
    let p = eff_p::<P_FIXED>(p_dyn);
    if !refactorize_vtx_avx2::<T, CAP>(vtx, ctx, p) {
        return 0;
    }
    if clamp_dual {
        ensure_dual_cone_feasible_avx2::<T, CAP, P_FIXED>(vtx, ctx, c_dual, false, p)
    } else {
        vtx.yk = matvec_bt_avx2::<T, CAP, P_FIXED>(vtx, c_dual, p);
        for k in 0..p {
            if !vtx.yk[k].is_finite() {
                return 0;
            }
        }
        1
    }
}

/// Execute a basis pivot with lazy refactorization on pivot failure or extreme shrinkage.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exec_pivot_with_refact_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const UPDATE_NRM: bool,
>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    leave: usize,
    enter: usize,
    delta_rhs: f32,
    wv: &[__m256; T],
    w_max: f32,
    bt_col_opt: Option<&[__m256; T]>,
    yk_leave_opt: Option<f32>,
    c_dual: &mut [f32; CAP],
    clamp_dual: bool,
    p_dyn: usize,
) -> (bool, bool, bool, f32) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let old_r = vtx.basis[leave];
    let piv = extract_tile_lane_ps(wv, leave);
    let small_piv = piv.abs() < 1e-6_f32 * w_max;
    let Some(inv_piv) = pivot_vtx_avx2::<T, CAP, P_FIXED, UPDATE_NRM>(
        vtx,
        leave,
        enter as u16,
        delta_rhs,
        piv,
        wv,
        bt_col_opt,
        yk_leave_opt,
        p,
    ) else {
        vtx.basis[leave] = enter as u16;
        let st = refact_vtx_and_dual_avx2::<T, CAP, P_FIXED>(vtx, ctx, c_dual, clamp_dual, p);
        if st == 0 {
            vtx.basis[leave] = old_r;
            let _ = refactorize_vtx_avx2::<T, CAP>(vtx, ctx, p);
            vtx.valid = false;
            return (false, true, false, 0.0);
        }
        return (true, true, st == 2, 0.0);
    };
    if clamp_dual {
        let zero = _mm256_setzero_ps();
        for t in 0..T {
            let py = vtx.yk.as_mut_ptr().add(8 * t);
            _mm256_store_ps(py, _mm256_max_ps(zero, _mm256_load_ps(py)));
        }
    }
    vtx.piv_since = vtx.piv_since.saturating_add(1);
    if small_piv {
        let st = refact_vtx_and_dual_avx2::<T, CAP, P_FIXED>(vtx, ctx, c_dual, clamp_dual, p);
        if st == 0 {
            vtx.valid = false;
            return (false, true, false, 0.0);
        }
        return (true, true, st == 2, 0.0);
    }
    (true, false, false, inv_piv)
}
