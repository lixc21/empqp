//! Runtime-gated x86 / x86_64 AVX2+FMA and AVX-512 constraint-batch SIMD kernels.
//!
//! # Architectural Boundary
//! Implements `#[target_feature]`-annotated SIMD inner loops invoked via runtime [`crate::cpu::CpuTier`]
//! dispatch from [`crate::simd`]. Never uses `-C target-cpu=native` or external UCRT `fma` / `fmaf` symbols.
//!
//! # Primary Entry Points
//! - `price_max_f32_avx2` / `price_max_f32_avx512`: 8-wide and 16-wide `f32` maximum-violation pricing.
//! - `ray_shoot_certified_f32_avx2` / `ray_shoot_certified_f32_avx512`: Interval-certified `f32` ray tests.
//! - `ray_shoot_f64_avx2` / `ray_shoot_f64_avx512`: 4-wide and 8-wide `f64` forward ray intersection
//!   over [`HalfspaceSoA<f64>`].
//! - `build_kkt_rows_f64_batch_4x4_avx2` / `build_kkt_rows_f64_batch_4x8_avx2` /
//!   `build_kkt_rows_f64_batch_avx2` / `build_kkt_rows_f64_batch_4x8_avx512` /
//!   `build_kkt_rows_f64_batch_avx512`: Register-tiled `4x4` (`p_eff <= 4`), `4x8` (`5 <= p_eff <= 8`),
//!   and wide (`p_eff >= 9`) `f64` inactive-row halfspace matrix-matrix assembly.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::simd::{
    box_post_axpy_check, box_pre_axpy_check, eval_kkt_row_err, finalize_ray_cert, pack_f_u_stride,
    BoxFilterParams, ComponentwiseRowErr, HalfspaceSoA, KktBatchOutcome, RayCertF32,
    RayShootResult,
};

const U32_UNIT: f32 = 0.5 * f32::EPSILON;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hw_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

macro_rules! x86_f32_op {
    (@cmp_gt avx2, $v:expr, $vb:expr) => {
        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>($v, $vb)) as u32
    };
    (@cmp_gt avx512, $v:expr, $vb:expr) => {
        _mm512_cmp_ps_mask::<_CMP_GT_OQ>($v, $vb) as u32
    };
    (@cmp_nle_or avx2, $a1:expr, $b1:expr, $a2:expr, $b2:expr) => {
        _mm256_movemask_ps(_mm256_or_ps(
            _mm256_cmp_ps::<_CMP_NLE_UQ>($a1, $b1),
            _mm256_cmp_ps::<_CMP_NLE_UQ>($a2, $b2),
        )) as u32
    };
    (@cmp_nle_or avx512, $a1:expr, $b1:expr, $a2:expr, $b2:expr) => {
        (_mm512_cmp_ps_mask::<_CMP_NLE_UQ>($a1, $b1) | _mm512_cmp_ps_mask::<_CMP_NLE_UQ>($a2, $b2))
            as u32
    };
}

macro_rules! impl_f32_tier_kernels {
    (
        $tag:ident, $feat:literal, $lanes:expr, $mask_chunk:ty, $vec_ty:ty,
        $dot_fn:ident, $price_fn:ident, $ray_fn:ident,
        $setzero:ident, $set1:ident, $loadu:ident, $storeu:ident,
        $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $max:ident
    ) => {
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $dot_fn(
            a: *const f32,
            q_pad: usize,
            base: usize,
            p: usize,
            x: &[f32],
        ) -> $vec_ty {
            let mut s0 = $setzero();
            let mut s1 = $setzero();
            let mut j = 0usize;
            while j + 4 <= p {
                s0 = $fmadd(
                    $loadu(a.add(j * q_pad + base)),
                    $set1(*x.get_unchecked(j)),
                    s0,
                );
                s1 = $fmadd(
                    $loadu(a.add((j + 1) * q_pad + base)),
                    $set1(*x.get_unchecked(j + 1)),
                    s1,
                );
                s0 = $fmadd(
                    $loadu(a.add((j + 2) * q_pad + base)),
                    $set1(*x.get_unchecked(j + 2)),
                    s0,
                );
                s1 = $fmadd(
                    $loadu(a.add((j + 3) * q_pad + base)),
                    $set1(*x.get_unchecked(j + 3)),
                    s1,
                );
                j += 4;
            }
            s0 = $add(s0, s1);
            while j < p {
                s0 = $fmadd(
                    $loadu(a.add(j * q_pad + base)),
                    $set1(*x.get_unchecked(j)),
                    s0,
                );
                j += 1;
            }
            s0
        }

        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $price_fn(soa: &HalfspaceSoA<f32>, x: &[f32]) -> (usize, f32) {
            let q = soa.q;
            let q_pad = soa.q_pad;
            let p = soa.p;
            if q == 0 {
                return (usize::MAX, f32::NEG_INFINITY);
            }
            let a_ptr = soa.a_cols.as_ptr();
            let b_ptr = soa.b.as_ptr();
            let m_ptr = soa.active_mask.as_ptr();
            let mut best_idx = usize::MAX;
            let mut best_val = f32::NEG_INFINITY;
            let mut v_best = $set1(best_val);
            let mut tmp = [0.0f32; $lanes];
            let mut base = 0usize;

            while base < q {
                if (m_ptr.add(base) as *const $mask_chunk).read_unaligned() != 0 {
                    let v = $sub($dot_fn(a_ptr, q_pad, base, p, x), $loadu(b_ptr.add(base)));
                    let mut gt = x86_f32_op!(@cmp_gt $tag, v, v_best);
                    if gt != 0 {
                        $storeu(tmp.as_mut_ptr(), v);
                        while gt != 0 {
                            let l = gt.trailing_zeros() as usize;
                            gt &= gt - 1;
                            let idx = base + l;
                            if idx < q && *m_ptr.add(idx) != 0 && tmp[l] > best_val {
                                best_val = tmp[l];
                                best_idx = idx;
                            }
                        }
                        v_best = $set1(best_val);
                    }
                }
                base += $lanes;
            }
            (best_idx, best_val)
        }

        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $ray_fn(
            soa: &HalfspaceSoA<f32>,
            inv_s: &[f32],
            d: &[f32],
            d_norm: f32,
            skip_mask: &[u8],
        ) -> RayCertF32 {
            let q = soa.q;
            let q_pad = soa.q_pad;
            let p = soa.p;
            if q == 0 || !d_norm.is_finite() || d_norm <= 0.0 {
                return RayCertF32::uncertified();
            }
            let v_err = $set1(((p + 4) as f32) * f32::EPSILON * d_norm);
            let v_zero = $setzero();
            let v_lo_g = $set1(1.0 - 4.0 * U32_UNIT);
            let v_hi_g = $set1(1.0 + 4.0 * U32_UNIT);
            let a_ptr = soa.a_cols.as_ptr();
            let act_ptr = soa.active_mask.as_ptr();
            let inv_ptr = inv_s.as_ptr();
            let skip_ptr = skip_mask.as_ptr();

            let mut best_row = usize::MAX;
            let mut best_u_lo = 0.0f32;
            let mut hi1_row = usize::MAX;
            let mut hi1_val = 0.0f32;
            let mut hi2_val = 0.0f32;
            let mut v_best_lo = v_zero;
            let mut v_hi2 = v_zero;
            let mut buf_lo = [0.0f32; $lanes];
            let mut buf_hi = [0.0f32; $lanes];
            let mut base = 0usize;

            while base < q {
                let rem = (q - base).min($lanes);
                let v_inv = if rem == $lanes {
                    $loadu(inv_ptr.add(base))
                } else {
                    let mut inv_tail = [0.0f32; $lanes];
                    core::ptr::copy_nonoverlapping(inv_ptr.add(base), inv_tail.as_mut_ptr(), rem);
                    $loadu(inv_tail.as_ptr())
                };
                let dot = $dot_fn(a_ptr, q_pad, base, p, d);
                // `x - x` is `+0.0` iff finite, else `NaN` — traps `+-Inf` and `NaN` via `_CMP_NLE_UQ`.
                let nf = $add($sub(dot, dot), $sub(v_inv, v_inv));
                let u_lo = $mul($mul($max(v_zero, $sub(dot, v_err)), v_inv), v_lo_g);
                let u_hi = $add($mul($mul($max(v_zero, $add(dot, v_err)), v_inv), v_hi_g), nf);
                let mut mask = x86_f32_op!(@cmp_nle_or $tag, u_lo, v_best_lo, u_hi, v_hi2);
                if mask != 0 {
                    $storeu(buf_lo.as_mut_ptr(), u_lo);
                    $storeu(buf_hi.as_mut_ptr(), u_hi);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let idx = base + lane;
                        if lane >= rem || *act_ptr.add(idx) == 0 || *skip_ptr.add(idx) != 0 {
                            continue;
                        }
                        let ul = buf_lo[lane];
                        let uh = buf_hi[lane];
                        if !ul.is_finite() || !uh.is_finite() {
                            return RayCertF32::uncertified();
                        }
                        if ul > best_u_lo {
                            best_u_lo = ul;
                            best_row = idx;
                        }
                        if uh > hi1_val {
                            hi2_val = hi1_val;
                            hi1_val = uh;
                            hi1_row = idx;
                        } else if uh > hi2_val {
                            hi2_val = uh;
                        }
                    }
                    v_best_lo = $set1(best_u_lo);
                    v_hi2 = $set1(hi2_val);
                }
                base += $lanes;
            }
            finalize_ray_cert(best_row, best_u_lo, hi1_row, hi1_val, hi2_val)
        }
    };
}

impl_f32_tier_kernels!(
    avx2,
    "avx2,fma,bmi1,bmi2,popcnt",
    8,
    u64,
    __m256,
    dot8_f32_avx2,
    price_max_f32_avx2,
    ray_shoot_certified_f32_avx2,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_add_ps,
    _mm256_sub_ps,
    _mm256_mul_ps,
    _mm256_fmadd_ps,
    _mm256_max_ps
);

impl_f32_tier_kernels!(
    avx512,
    "avx2,fma,bmi1,bmi2,popcnt,avx512f,avx512vl,avx512dq,avx512bw,avx512vbmi2",
    16,
    u128,
    __m512,
    dot16_f32_avx512,
    price_max_f32_avx512,
    ray_shoot_certified_f32_avx512,
    _mm512_setzero_ps,
    _mm512_set1_ps,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_add_ps,
    _mm512_sub_ps,
    _mm512_mul_ps,
    _mm512_fmadd_ps,
    _mm512_max_ps
);

macro_rules! x86_f64_ray_op {
    (@gt_dir avx2, $ad:expr, $eps:expr) => {
        _mm256_cmp_pd::<_CMP_GT_OQ>($ad, $eps)
    };
    (@gt_dir avx512, $ad:expr, $eps:expr) => {
        _mm512_cmp_pd_mask::<_CMP_GT_OQ>($ad, $eps)
    };
    (@any_gt avx2, $gt:expr) => {
        _mm256_movemask_pd($gt) != 0
    };
    (@any_gt avx512, $gt:expr) => {
        $gt != 0
    };
    (@cand_mask avx2, $gt:expr, $vt:expr, $vts:expr) => {
        _mm256_movemask_pd(_mm256_and_pd($gt, _mm256_cmp_pd::<_CMP_LT_OQ>($vt, $vts))) as u32
    };
    (@cand_mask avx512, $gt:expr, $vt:expr, $vts:expr) => {
        ($gt & _mm512_cmp_pd_mask::<_CMP_LT_OQ>($vt, $vts)) as u32
    };
}

macro_rules! impl_ray_shoot_f64_kernel {
    (
        $tag:ident, $feat:literal, $lanes:expr, $mask_chunk:ty, $fn_name:ident,
        $setzero:ident, $set1:ident, $loadu:ident, $storeu:ident,
        $add:ident, $sub:ident, $div:ident, $fmadd:ident
    ) => {
        #[inline]
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $fn_name(
            hs: &HalfspaceSoA<f64>,
            origin: &[f64],
            dir: &[f64],
            skip_mask: Option<&[u8]>,
            eps_dir: f64,
        ) -> RayShootResult {
            let q = hs.q;
            let q_pad = hs.q_pad;
            let p = hs.p;
            let mut hit_idx = None;
            let mut t_min = f64::INFINITY;
            let mut second_idx = None;
            let mut t_second = f64::INFINITY;
            if q == 0 {
                return RayShootResult {
                    hit_idx,
                    t_min,
                    second_idx,
                    t_second,
                };
            }

            let a_ptr = hs.a_cols.as_ptr();
            let b_ptr = hs.b.as_ptr();
            let m_ptr = hs.active_mask.as_ptr();
            let v_eps = $set1(eps_dir);
            let mut v_t_second = $set1(t_second);
            let mut t_buf = [0.0f64; $lanes];

            let mut base = 0usize;
            while base < q {
                if (m_ptr.add(base) as *const $mask_chunk).read_unaligned() != 0 {
                    let rem = (q - base).min($lanes);
                    let all_skipped = if let Some(skip) = skip_mask {
                        let mut any_active = false;
                        for l in 0..rem {
                            if *m_ptr.add(base + l) != 0 && *skip.get_unchecked(base + l) == 0 {
                                any_active = true;
                                break;
                            }
                        }
                        !any_active
                    } else {
                        false
                    };
                    if !all_skipped {
                        let mut ad0 = $setzero();
                        let mut ad1 = $setzero();
                        let mut ao0 = $setzero();
                        let mut ao1 = $setzero();
                        let mut j = 0usize;
                        while j + 2 <= p {
                            let a_vec0 = $loadu(a_ptr.add(j * q_pad + base));
                            let a_vec1 = $loadu(a_ptr.add((j + 1) * q_pad + base));
                            ad0 = $fmadd(a_vec0, $set1(*dir.get_unchecked(j)), ad0);
                            ao0 = $fmadd(a_vec0, $set1(*origin.get_unchecked(j)), ao0);
                            ad1 = $fmadd(a_vec1, $set1(*dir.get_unchecked(j + 1)), ad1);
                            ao1 = $fmadd(a_vec1, $set1(*origin.get_unchecked(j + 1)), ao1);
                            j += 2;
                        }
                        let mut v_ad = $add(ad0, ad1);
                        let mut v_ao = $add(ao0, ao1);
                        if j < p {
                            let a_vec = $loadu(a_ptr.add(j * q_pad + base));
                            v_ad = $fmadd(a_vec, $set1(*dir.get_unchecked(j)), v_ad);
                            v_ao = $fmadd(a_vec, $set1(*origin.get_unchecked(j)), v_ao);
                        }

                        let gt_dir = x86_f64_ray_op!(@gt_dir $tag, v_ad, v_eps);
                        if x86_f64_ray_op!(@any_gt $tag, gt_dir) {
                            let v_t = $div($sub($loadu(b_ptr.add(base)), v_ao), v_ad);
                            let mut mask = x86_f64_ray_op!(@cand_mask $tag, gt_dir, v_t, v_t_second);
                            if mask != 0 {
                                $storeu(t_buf.as_mut_ptr(), v_t);
                                while mask != 0 {
                                    let l = mask.trailing_zeros() as usize;
                                    mask &= mask - 1;
                                    let idx = base + l;
                                    if idx >= q || *m_ptr.add(idx) == 0 {
                                        continue;
                                    }
                                    if let Some(skip) = skip_mask {
                                        if *skip.get_unchecked(idx) != 0 {
                                            continue;
                                        }
                                    }
                                    let t = t_buf[l];
                                    if t < t_min {
                                        second_idx = hit_idx;
                                        t_second = t_min;
                                        hit_idx = Some(idx);
                                        t_min = t;
                                    } else if t < t_second {
                                        second_idx = Some(idx);
                                        t_second = t;
                                    }
                                }
                                v_t_second = $set1(t_second);
                            }
                        }
                    }
                }
                base += $lanes;
            }
            RayShootResult {
                hit_idx,
                t_min,
                second_idx,
                t_second,
            }
        }
    };
}

impl_ray_shoot_f64_kernel!(
    avx2,
    "avx2,fma,bmi1,bmi2,popcnt",
    4,
    u32,
    ray_shoot_f64_avx2,
    _mm256_setzero_pd,
    _mm256_set1_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_div_pd,
    _mm256_fmadd_pd
);

impl_ray_shoot_f64_kernel!(
    avx512,
    "avx2,fma,bmi1,bmi2,popcnt,avx512f,avx512dq,avx512bw,avx512vl",
    8,
    u64,
    ray_shoot_f64_avx512,
    _mm512_setzero_pd,
    _mm512_set1_pd,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_add_pd,
    _mm512_sub_pd,
    _mm512_div_pd,
    _mm512_fmadd_pd
);

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum4_pd(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let s = _mm_add_pd(_mm256_castpd256_pd128(v), hi);
    _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hmax4_pd(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let m = _mm_max_pd(_mm256_castpd256_pd128(v), hi);
    _mm_cvtsd_f64(_mm_max_sd(m, _mm_unpackhi_pd(m, m)))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn reduce4_pd(v0: __m256d, v1: __m256d, v2: __m256d, v3: __m256d) -> __m256d {
    let s01 = _mm256_hadd_pd(v0, v1);
    let s23 = _mm256_hadd_pd(v2, v3);
    _mm256_add_pd(
        _mm256_permute2f128_pd::<0x20>(s01, s23),
        _mm256_permute2f128_pd::<0x31>(s01, s23),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_neg_wt_4(
    wt_ptr: *const f64,
    p_eff: usize,
    abs_mask: __m256d,
    sign_mask: __m256d,
) -> (__m256d, f64) {
    let w = if p_eff == 4 {
        _mm256_loadu_pd(wt_ptr)
    } else {
        let mut tmp = [0.0f64; 4];
        core::ptr::copy_nonoverlapping(wt_ptr, tmp.as_mut_ptr(), p_eff);
        _mm256_loadu_pd(tmp.as_ptr())
    };
    let wt_inf = hmax4_pd(_mm256_and_pd(w, abs_mask));
    (_mm256_xor_pd(w, sign_mask), wt_inf)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_neg_wt_8(
    wt_ptr: *const f64,
    p_eff: usize,
    abs_mask: __m256d,
    sign_lo: __m256d,
    sign_hi: __m256d,
) -> (__m256d, __m256d, f64) {
    let w_lo = _mm256_loadu_pd(wt_ptr);
    let w_hi = if p_eff == 8 {
        _mm256_loadu_pd(wt_ptr.add(4))
    } else {
        let mut tmp = [0.0f64; 4];
        core::ptr::copy_nonoverlapping(wt_ptr.add(4), tmp.as_mut_ptr(), p_eff - 4);
        _mm256_loadu_pd(tmp.as_ptr())
    };
    let abs_m = _mm256_max_pd(_mm256_and_pd(w_lo, abs_mask), _mm256_and_pd(w_hi, abs_mask));
    let wt_inf = hmax4_pd(abs_m);
    (
        _mm256_xor_pd(w_lo, sign_lo),
        _mm256_xor_pd(w_hi, sign_hi),
        wt_inf,
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_neg_wt_12(
    wt_ptr: *const f64,
    p_eff: usize,
    abs_mask: __m256d,
    sign_full: __m256d,
    sign_hi: __m256d,
) -> (__m256d, __m256d, __m256d, f64) {
    let w0 = _mm256_loadu_pd(wt_ptr);
    let w1 = _mm256_loadu_pd(wt_ptr.add(4));
    let w2 = if p_eff == 12 {
        _mm256_loadu_pd(wt_ptr.add(8))
    } else {
        let mut tmp = [0.0f64; 4];
        core::ptr::copy_nonoverlapping(wt_ptr.add(8), tmp.as_mut_ptr(), p_eff - 8);
        _mm256_loadu_pd(tmp.as_ptr())
    };
    let abs_m = _mm256_max_pd(
        _mm256_max_pd(_mm256_and_pd(w0, abs_mask), _mm256_and_pd(w1, abs_mask)),
        _mm256_and_pd(w2, abs_mask),
    );
    let wt_inf = hmax4_pd(abs_m);
    (
        _mm256_xor_pd(w0, sign_full),
        _mm256_xor_pd(w1, sign_full),
        _mm256_xor_pd(w2, sign_hi),
        wt_inf,
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_gu_4rows_avx2(
    au0: *const f64,
    au1: *const f64,
    au2: *const f64,
    au3: *const f64,
    gu_ptr: *const f64,
    n_red: usize,
) -> [f64; 4] {
    let mut dg0 = _mm256_setzero_pd();
    let mut dg1 = _mm256_setzero_pd();
    let mut dg2 = _mm256_setzero_pd();
    let mut dg3 = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 4 <= n_red {
        let g = _mm256_loadu_pd(gu_ptr.add(j));
        dg0 = _mm256_fmadd_pd(_mm256_loadu_pd(au0.add(j)), g, dg0);
        dg1 = _mm256_fmadd_pd(_mm256_loadu_pd(au1.add(j)), g, dg1);
        dg2 = _mm256_fmadd_pd(_mm256_loadu_pd(au2.add(j)), g, dg2);
        dg3 = _mm256_fmadd_pd(_mm256_loadu_pd(au3.add(j)), g, dg3);
        j += 4;
    }
    let mut dots = [0.0f64; 4];
    _mm256_storeu_pd(dots.as_mut_ptr(), reduce4_pd(dg0, dg1, dg2, dg3));
    while j < n_red {
        let gj = *gu_ptr.add(j);
        dots[0] = hw_fma_f64(*au0.add(j), gj, dots[0]);
        dots[1] = hw_fma_f64(*au1.add(j), gj, dots[1]);
        dots[2] = hw_fma_f64(*au2.add(j), gj, dots[2]);
        dots[3] = hw_fma_f64(*au3.add(j), gj, dots[3]);
        j += 1;
    }
    dots
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_gu_and_comp_4rows_avx2(
    au0: *const f64,
    au1: *const f64,
    au2: *const f64,
    au3: *const f64,
    gu_ptr: *const f64,
    err_u_ptr: *const f64,
    umag_ptr: *const f64,
    n_red: usize,
    abs_mask: __m256d,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut dg0 = _mm256_setzero_pd();
    let mut dg1 = _mm256_setzero_pd();
    let mut dg2 = _mm256_setzero_pd();
    let mut dg3 = _mm256_setzero_pd();
    let mut eu0 = _mm256_setzero_pd();
    let mut eu1 = _mm256_setzero_pd();
    let mut eu2 = _mm256_setzero_pd();
    let mut eu3 = _mm256_setzero_pd();
    let mut um0 = _mm256_setzero_pd();
    let mut um1 = _mm256_setzero_pd();
    let mut um2 = _mm256_setzero_pd();
    let mut um3 = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 4 <= n_red {
        let g = _mm256_loadu_pd(gu_ptr.add(j));
        let eu = _mm256_loadu_pd(err_u_ptr.add(j));
        let um = _mm256_loadu_pd(umag_ptr.add(j));

        let a0 = _mm256_loadu_pd(au0.add(j));
        let aa0 = _mm256_and_pd(a0, abs_mask);
        dg0 = _mm256_fmadd_pd(a0, g, dg0);
        eu0 = _mm256_fmadd_pd(aa0, eu, eu0);
        um0 = _mm256_fmadd_pd(aa0, um, um0);

        let a1 = _mm256_loadu_pd(au1.add(j));
        let aa1 = _mm256_and_pd(a1, abs_mask);
        dg1 = _mm256_fmadd_pd(a1, g, dg1);
        eu1 = _mm256_fmadd_pd(aa1, eu, eu1);
        um1 = _mm256_fmadd_pd(aa1, um, um1);

        let a2 = _mm256_loadu_pd(au2.add(j));
        let aa2 = _mm256_and_pd(a2, abs_mask);
        dg2 = _mm256_fmadd_pd(a2, g, dg2);
        eu2 = _mm256_fmadd_pd(aa2, eu, eu2);
        um2 = _mm256_fmadd_pd(aa2, um, um2);

        let a3 = _mm256_loadu_pd(au3.add(j));
        let aa3 = _mm256_and_pd(a3, abs_mask);
        dg3 = _mm256_fmadd_pd(a3, g, dg3);
        eu3 = _mm256_fmadd_pd(aa3, eu, eu3);
        um3 = _mm256_fmadd_pd(aa3, um, um3);

        j += 4;
    }
    let mut dots = [0.0f64; 4];
    let mut errs = [0.0f64; 4];
    let mut umags = [0.0f64; 4];
    _mm256_storeu_pd(dots.as_mut_ptr(), reduce4_pd(dg0, dg1, dg2, dg3));
    _mm256_storeu_pd(errs.as_mut_ptr(), reduce4_pd(eu0, eu1, eu2, eu3));
    _mm256_storeu_pd(umags.as_mut_ptr(), reduce4_pd(um0, um1, um2, um3));
    while j < n_red {
        let gj = *gu_ptr.add(j);
        let euj = *err_u_ptr.add(j);
        let umj = *umag_ptr.add(j);
        let a0 = *au0.add(j);
        let a1 = *au1.add(j);
        let a2 = *au2.add(j);
        let a3 = *au3.add(j);
        dots[0] = hw_fma_f64(a0, gj, dots[0]);
        dots[1] = hw_fma_f64(a1, gj, dots[1]);
        dots[2] = hw_fma_f64(a2, gj, dots[2]);
        dots[3] = hw_fma_f64(a3, gj, dots[3]);
        errs[0] = hw_fma_f64(a0.abs(), euj, errs[0]);
        errs[1] = hw_fma_f64(a1.abs(), euj, errs[1]);
        errs[2] = hw_fma_f64(a2.abs(), euj, errs[2]);
        errs[3] = hw_fma_f64(a3.abs(), euj, errs[3]);
        umags[0] = hw_fma_f64(a0.abs(), umj, umags[0]);
        umags[1] = hw_fma_f64(a1.abs(), umj, umags[1]);
        umags[2] = hw_fma_f64(a2.abs(), umj, umags[2]);
        umags[3] = hw_fma_f64(a3.abs(), umj, umags[3]);
        j += 1;
    }
    (dots, errs, umags)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_gu_and_comp_1row_avx2(
    au: *const f64,
    gu_ptr: *const f64,
    err_u_ptr: *const f64,
    umag_ptr: *const f64,
    n_red: usize,
    abs_mask: __m256d,
) -> (f64, f64, f64) {
    let mut dg = _mm256_setzero_pd();
    let mut eu = _mm256_setzero_pd();
    let mut um = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 4 <= n_red {
        let av = _mm256_loadu_pd(au.add(j));
        let aav = _mm256_and_pd(av, abs_mask);
        dg = _mm256_fmadd_pd(av, _mm256_loadu_pd(gu_ptr.add(j)), dg);
        eu = _mm256_fmadd_pd(aav, _mm256_loadu_pd(err_u_ptr.add(j)), eu);
        um = _mm256_fmadd_pd(aav, _mm256_loadu_pd(umag_ptr.add(j)), um);
        j += 4;
    }
    let mut dot = hsum4_pd(dg);
    let mut err_u = hsum4_pd(eu);
    let mut u_row = hsum4_pd(um);
    while j < n_red {
        let a = *au.add(j);
        let aa = a.abs();
        dot = hw_fma_f64(a, *gu_ptr.add(j), dot);
        err_u = hw_fma_f64(aa, *err_u_ptr.add(j), err_u);
        u_row = hw_fma_f64(aa, *umag_ptr.add(j), u_row);
        j += 1;
    }
    (dot, err_u, u_row)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_gu_1row_avx2(au: *const f64, gu_ptr: *const f64, n_red: usize) -> f64 {
    let mut dg = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 4 <= n_red {
        dg = _mm256_fmadd_pd(
            _mm256_loadu_pd(au.add(j)),
            _mm256_loadu_pd(gu_ptr.add(j)),
            dg,
        );
        j += 4;
    }
    let mut dot = hsum4_pd(dg);
    while j < n_red {
        dot = hw_fma_f64(*au.add(j), *gu_ptr.add(j), dot);
        j += 1;
    }
    dot
}

#[inline]
fn sign_lane_mask_4(active_lanes: usize) -> [f64; 4] {
    let neg0 = f64::from_bits(1u64 << 63);
    [
        if active_lanes > 0 { neg0 } else { 0.0 },
        if active_lanes > 1 { neg0 } else { 0.0 },
        if active_lanes > 2 { neg0 } else { 0.0 },
        if active_lanes > 3 { neg0 } else { 0.0 },
    ]
}

#[inline]
fn sign_lane_mask_8(active_lanes: usize) -> [f64; 8] {
    let neg0 = f64::from_bits(1u64 << 63);
    let mut out = [0.0f64; 8];
    let mut i = 0usize;
    while i < active_lanes && i < 8 {
        out[i] = neg0;
        i += 1;
    }
    out
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn load_neg_wt_8_avx512(
    wt_ptr: *const f64,
    p_eff: usize,
    sign_mask: __m512d,
) -> (__m512d, f64) {
    let w = if p_eff == 8 {
        _mm512_loadu_pd(wt_ptr)
    } else {
        let mut tmp = [0.0f64; 8];
        core::ptr::copy_nonoverlapping(wt_ptr, tmp.as_mut_ptr(), p_eff);
        _mm512_loadu_pd(tmp.as_ptr())
    };
    let wt_inf = _mm512_reduce_max_pd(_mm512_abs_pd(w));
    (_mm512_xor_pd(w, sign_mask), wt_inf)
}

macro_rules! x86_kkt_prologue {
    ($a_rows:ident, $b_rhs:ident, $row_err_norm:ident, $raw_grad_norm:ident, $inactive_ids:ident,
     $a_u_unit:ident, $w_const_unit:ident, $w_th_unit:ident, $a_u_norms:ident, $g_u:ident,
     $p_eff:ident, $pad_a:expr =>
     $n_inact:ident, $start_row:ident, $gn_out:ident, $a_out:ident, $b_out:ident, $e_out:ident,
     $au_base:ident, $wc_base:ident, $wt_base:ident, $an_base:ident, $gu_ptr:ident, $ids_mut:ident,
     $all_nonzero_finite:ident, $w_out:ident, $skipped:ident) => {
        let $start_row = $b_rhs.len();
        $a_rows.reserve($n_inact * $p_eff + $pad_a);
        $b_rhs.reserve($n_inact);
        $row_err_norm.reserve($n_inact);
        let $gn_out = if let Some(gn) = $raw_grad_norm.as_deref_mut() {
            gn.reserve($n_inact);
            gn.as_mut_ptr().add($start_row)
        } else {
            core::ptr::null_mut()
        };
        let $a_out = $a_rows.as_mut_ptr().add($start_row * $p_eff);
        let $b_out = $b_rhs.as_mut_ptr().add($start_row);
        let $e_out = $row_err_norm.as_mut_ptr().add($start_row);
        let $au_base = $a_u_unit.as_ptr();
        let $wc_base = $w_const_unit.as_ptr();
        let $wt_base = $w_th_unit.as_ptr();
        let $an_base = $a_u_norms.as_ptr();
        let $gu_ptr = $g_u.as_ptr();
        let $ids_mut = $inactive_ids.as_mut_ptr();
        let mut $all_nonzero_finite = true;
        let mut $w_out = 0usize;
        let mut $skipped = 0u64;
    };
}

macro_rules! x86_kkt_epilogue {
    ($a_rows:ident, $b_rhs:ident, $row_err_norm:ident, $raw_grad_norm:ident, $inactive_ids:ident,
     $start_row:ident, $w_out:ident, $p_eff:ident, $all_nonzero_finite:ident, $skipped:ident) => {{
        $a_rows.set_len(($start_row + $w_out) * $p_eff);
        $b_rhs.set_len($start_row + $w_out);
        $row_err_norm.set_len($start_row + $w_out);
        if let Some(gn) = $raw_grad_norm {
            gn.set_len($start_row + $w_out);
        }
        $inactive_ids.truncate($w_out);
        KktBatchOutcome::Ok {
            all_nonzero_finite: $all_nonzero_finite,
            skipped: $skipped,
        }
    }};
}

macro_rules! x86_kkt_dot_gu {
    (@4 $au0:expr, $au1:expr, $au2:expr, $au3:expr, $gu_ptr:expr, $n_red:expr, $abs_mask:expr, $comp:expr) => {
        if let (true, Some(ce)) = (HAS_COMP, $comp) {
            dot_gu_and_comp_4rows_avx2(
                $au0,
                $au1,
                $au2,
                $au3,
                $gu_ptr,
                ce.err_u_tot.as_ptr(),
                ce.u_box_mag.as_ptr(),
                $n_red,
                $abs_mask,
            )
        } else {
            (
                dot_gu_4rows_avx2($au0, $au1, $au2, $au3, $gu_ptr, $n_red),
                [0.0; 4],
                [0.0; 4],
            )
        }
    };
    (@1 $au:expr, $gu_ptr:expr, $n_red:expr, $abs_mask:expr, $comp:expr) => {
        if let (true, Some(ce)) = (HAS_COMP, $comp) {
            dot_gu_and_comp_1row_avx2(
                $au,
                $gu_ptr,
                ce.err_u_tot.as_ptr(),
                ce.u_box_mag.as_ptr(),
                $n_red,
                $abs_mask,
            )
        } else {
            (dot_gu_1row_avx2($au, $gu_ptr, $n_red), 0.0, 0.0)
        }
    };
}

macro_rules! x86_kkt_finish_row {
    (
        idx: $idx:expr, dot_gu: $dot_gu:expr, norm: $norm:expr, wt_inf: $wt_inf:expr,
        a_inf: $a_inf:expr, err_u: $err_u:expr, u_row: $u_row:expr, w_scale: $w_scale:expr,
        wc_base: $wc_base:expr, an_base: $an_base:expr, amp: $amp:expr, u_mag: $u_mag:expr,
        comp: $comp:expr, box_filter: $box_filter:expr, box_guard: $box_guard:expr,
        a_l1: $a_l1:expr, inv: $inv_expr:expr,
        a_out: $a_out:expr, b_out: $b_out:expr, e_out: $e_out:expr, gn_out: $gn_out:expr,
        ids_mut: $ids_mut:expr, inactive_ids: $inactive_ids:ident, p_eff: $p_eff:expr,
        w_out: $w_out:ident, skipped: $skipped:ident, all_nonzero_finite: $all_nonzero_finite:ident,
        store_scaled: |$dst_s:ident, $inv_s:ident| $store_scaled:block,
        store_zero: |$dst_z:ident| $store_zero:block
    ) => {{
        let idx = $idx;
        let norm = $norm;
        let (b_val, raw_err, deg_err, ok) = eval_kkt_row_err::<HAS_COMP>(
            *$wc_base.add(idx),
            $dot_gu,
            norm,
            $wt_inf,
            $a_inf,
            *$an_base.add(idx),
            $amp,
            $u_mag,
            $err_u,
            $u_row,
            $w_scale,
            $comp,
        );
        if ok {
            let mut skip_row = false;
            if $box_guard {
                if let Some(bf) = $box_filter {
                    let a_l1 = $a_l1;
                    let (act, box_hi) = box_post_axpy_check::<HAS_COMP>(
                        bf, b_val, norm, a_l1, raw_err, $amp, $comp,
                    );
                    if act > 0 {
                        $skipped += 1;
                        skip_row = true;
                    } else if act < 0 {
                        $inactive_ids.clear();
                        return KktBatchOutcome::BoxInfeasible {
                            row_idx: idx,
                            box_hi,
                            skipped: $skipped,
                        };
                    }
                }
            }
            if !skip_row {
                let $dst_s = $a_out.add($w_out * $p_eff);
                let $inv_s = $inv_expr;
                $store_scaled
                *$b_out.add($w_out) = b_val * $inv_s;
                *$e_out.add($w_out) = raw_err * $inv_s;
                if !$gn_out.is_null() {
                    *$gn_out.add($w_out) = norm;
                }
                *$ids_mut.add($w_out) = idx;
                $w_out += 1;
            }
        } else {
            let $dst_z = $a_out.add($w_out * $p_eff);
            $store_zero
            *$b_out.add($w_out) = b_val;
            *$e_out.add($w_out) = deg_err;
            if !$gn_out.is_null() {
                *$gn_out.add($w_out) = 0.0;
            }
            $all_nonzero_finite = false;
            *$ids_mut.add($w_out) = idx;
            $w_out += 1;
        }
    }};
}

macro_rules! x86_kkt_tiled4_op {
    (@init_ctx avx2_4, $p_eff:expr) => {{
        let abs_mask = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
        let sign_arr = sign_lane_mask_4($p_eff);
        let sign_mask = _mm256_loadu_pd(sign_arr.as_ptr());
        (abs_mask, sign_mask, _mm256_setzero_pd())
    }};
    (@init_ctx avx2_8, $p_eff:expr) => {{
        let abs_mask = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
        let sign_lo = _mm256_set1_pd(f64::from_bits(1u64 << 63));
        let sign_hi_arr = sign_lane_mask_4($p_eff - 4);
        let sign_hi = _mm256_loadu_pd(sign_hi_arr.as_ptr());
        (abs_mask, sign_lo, sign_hi, _mm256_setzero_pd())
    }};
    (@init_ctx avx512_8, $p_eff:expr) => {{
        let sign_arr = sign_lane_mask_8($p_eff);
        (_mm512_loadu_pd(sign_arr.as_ptr()), _mm512_setzero_pd())
    }};
    (@load_wt avx2_4, $wt:expr, $p_eff:expr, $ctx:expr) => {
        load_neg_wt_4($wt, $p_eff, $ctx.0, $ctx.1)
    };
    (@load_wt avx2_8, $wt:expr, $p_eff:expr, $ctx:expr) => {{
        let (lo, hi, wi) = load_neg_wt_8($wt, $p_eff, $ctx.0, $ctx.1, $ctx.2);
        ((lo, hi), wi)
    }};
    (@load_wt avx512_8, $wt:expr, $p_eff:expr, $ctx:expr) => {
        load_neg_wt_8_avx512($wt, $p_eff, $ctx.0)
    };
    (@fmadd_4 avx2_4, $f_row:expr, $au0:expr, $au1:expr, $au2:expr, $au3:expr, $r0:ident, $r1:ident, $r2:ident, $r3:ident) => {{
        let fu0 = _mm256_loadu_pd($f_row);
        $r0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*$au0), fu0, $r0);
        $r1 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*$au1), fu0, $r1);
        $r2 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*$au2), fu0, $r2);
        $r3 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*$au3), fu0, $r3);
    }};
    (@fmadd_4 avx2_8, $f_row:expr, $au0:expr, $au1:expr, $au2:expr, $au3:expr, $r0:ident, $r1:ident, $r2:ident, $r3:ident) => {{
        let fu0 = _mm256_loadu_pd($f_row);
        let fu1 = _mm256_loadu_pd($f_row.add(4));
        let a0 = _mm256_broadcast_sd(&*$au0);
        $r0.0 = _mm256_fmadd_pd(a0, fu0, $r0.0);
        $r0.1 = _mm256_fmadd_pd(a0, fu1, $r0.1);
        let a1 = _mm256_broadcast_sd(&*$au1);
        $r1.0 = _mm256_fmadd_pd(a1, fu0, $r1.0);
        $r1.1 = _mm256_fmadd_pd(a1, fu1, $r1.1);
        let a2 = _mm256_broadcast_sd(&*$au2);
        $r2.0 = _mm256_fmadd_pd(a2, fu0, $r2.0);
        $r2.1 = _mm256_fmadd_pd(a2, fu1, $r2.1);
        let a3 = _mm256_broadcast_sd(&*$au3);
        $r3.0 = _mm256_fmadd_pd(a3, fu0, $r3.0);
        $r3.1 = _mm256_fmadd_pd(a3, fu1, $r3.1);
    }};
    (@fmadd_4 avx512_8, $f_row:expr, $au0:expr, $au1:expr, $au2:expr, $au3:expr, $r0:ident, $r1:ident, $r2:ident, $r3:ident) => {{
        let fu = _mm512_loadu_pd($f_row);
        $r0 = _mm512_fmadd_pd(_mm512_set1_pd(*$au0), fu, $r0);
        $r1 = _mm512_fmadd_pd(_mm512_set1_pd(*$au1), fu, $r1);
        $r2 = _mm512_fmadd_pd(_mm512_set1_pd(*$au2), fu, $r2);
        $r3 = _mm512_fmadd_pd(_mm512_set1_pd(*$au3), fu, $r3);
    }};
    (@fmadd_1 avx2_4, $f_row:expr, $au:expr, $r:ident) => {{
        $r = _mm256_fmadd_pd(_mm256_broadcast_sd(&*$au), _mm256_loadu_pd($f_row), $r);
    }};
    (@fmadd_1 avx2_8, $f_row:expr, $au:expr, $r:ident) => {{
        let f_row = $f_row;
        let va = _mm256_broadcast_sd(&*$au);
        $r.0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row), $r.0);
        $r.1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row.add(4)), $r.1);
    }};
    (@fmadd_1 avx512_8, $f_row:expr, $au:expr, $r:ident) => {{
        $r = _mm512_fmadd_pd(_mm512_set1_pd(*$au), _mm512_loadu_pd($f_row), $r);
    }};
    (@n2_vec avx2_4, $r0:expr, $r1:expr, $r2:expr, $r3:expr) => {
        reduce4_pd(
            _mm256_mul_pd($r0, $r0),
            _mm256_mul_pd($r1, $r1),
            _mm256_mul_pd($r2, $r2),
            _mm256_mul_pd($r3, $r3),
        )
    };
    (@n2_vec avx2_8, $r0:expr, $r1:expr, $r2:expr, $r3:expr) => {
        reduce4_pd(
            _mm256_fmadd_pd($r0.1, $r0.1, _mm256_mul_pd($r0.0, $r0.0)),
            _mm256_fmadd_pd($r1.1, $r1.1, _mm256_mul_pd($r1.0, $r1.0)),
            _mm256_fmadd_pd($r2.1, $r2.1, _mm256_mul_pd($r2.0, $r2.0)),
            _mm256_fmadd_pd($r3.1, $r3.1, _mm256_mul_pd($r3.0, $r3.0)),
        )
    };
    (@n2_vec avx512_8, $r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
        let n2 = [
            _mm512_reduce_add_pd(_mm512_mul_pd($r0, $r0)),
            _mm512_reduce_add_pd(_mm512_mul_pd($r1, $r1)),
            _mm512_reduce_add_pd(_mm512_mul_pd($r2, $r2)),
            _mm512_reduce_add_pd(_mm512_mul_pd($r3, $r3)),
        ];
        _mm256_loadu_pd(n2.as_ptr())
    }};
    (@norm_1 avx2_4, $r:expr) => {
        hsum4_pd(_mm256_mul_pd($r, $r)).sqrt()
    };
    (@norm_1 avx2_8, $r:expr) => {
        hsum4_pd(_mm256_fmadd_pd($r.1, $r.1, _mm256_mul_pd($r.0, $r.0))).sqrt()
    };
    (@norm_1 avx512_8, $r:expr) => {
        _mm512_reduce_add_pd(_mm512_mul_pd($r, $r)).sqrt()
    };
    (@a_inf avx2_4, $r:expr, $ctx:expr) => {
        hmax4_pd(_mm256_and_pd($r, $ctx.0))
    };
    (@a_inf avx2_8, $r:expr, $ctx:expr) => {
        hmax4_pd(_mm256_max_pd(
            _mm256_and_pd($r.0, $ctx.0),
            _mm256_and_pd($r.1, $ctx.0),
        ))
    };
    (@a_inf avx512_8, $r:expr, $ctx:expr) => {
        _mm512_reduce_max_pd(_mm512_abs_pd($r))
    };
    (@a_l1 avx2_4, $r:expr, $ctx:expr) => {
        hsum4_pd(_mm256_and_pd($r, $ctx.0))
    };
    (@a_l1 avx2_8, $r:expr, $ctx:expr) => {
        hsum4_pd(_mm256_add_pd(
            _mm256_and_pd($r.0, $ctx.0),
            _mm256_and_pd($r.1, $ctx.0),
        ))
    };
    (@a_l1 avx512_8, $r:expr, $ctx:expr) => {
        _mm512_reduce_add_pd(_mm512_abs_pd($r))
    };
    (@store_scaled avx2_4, $dst:expr, $r:expr, $inv:expr) => {{
        _mm256_storeu_pd($dst, _mm256_mul_pd($r, _mm256_set1_pd($inv)));
    }};
    (@store_scaled avx2_8, $dst:expr, $r:expr, $inv:expr) => {{
        let vi = _mm256_set1_pd($inv);
        _mm256_storeu_pd($dst, _mm256_mul_pd($r.0, vi));
        _mm256_storeu_pd($dst.add(4), _mm256_mul_pd($r.1, vi));
    }};
    (@store_scaled avx512_8, $dst:expr, $r:expr, $inv:expr) => {{
        _mm512_storeu_pd($dst, _mm512_mul_pd($r, _mm512_set1_pd($inv)));
    }};
    (@store_zero avx2_4, $dst:expr, $ctx:expr) => {{
        _mm256_storeu_pd($dst, $ctx.2);
    }};
    (@store_zero avx2_8, $dst:expr, $ctx:expr) => {{
        _mm256_storeu_pd($dst, $ctx.3);
        _mm256_storeu_pd($dst.add(4), $ctx.3);
    }};
    (@store_zero avx512_8, $dst:expr, $ctx:expr) => {{
        _mm512_storeu_pd($dst, $ctx.1);
    }};
}

macro_rules! impl_build_kkt_tiled4_x86 {
    ($tag:ident, $stride:literal, $p_lo:literal, $p_hi:literal, $feat:literal, $fn_name:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $fn_name<const HAS_COMP: bool>(
            a_u_unit: &[f64],
            w_const_unit: &[f64],
            w_th_unit: &[f64],
            a_u_norms: &[f64],
            f_u: &[f64],
            g_u: &[f64],
            inactive_ids: &mut Vec<usize>,
            n_red: usize,
            p_eff: usize,
            amp: f64,
            u_mag: f64,
            comp: Option<ComponentwiseRowErr<'_>>,
            box_filter: Option<&BoxFilterParams<'_>>,
            a_rows: &mut Vec<f64>,
            b_rhs: &mut Vec<f64>,
            row_err_norm: &mut Vec<f64>,
            mut raw_grad_norm: Option<&mut Vec<f64>>,
        ) -> KktBatchOutcome {
            debug_assert!(($p_lo..=$p_hi).contains(&p_eff));
            let n_inact = inactive_ids.len();
            if n_inact == 0 {
                return KktBatchOutcome::Ok {
                    all_nonzero_finite: true,
                    skipped: 0,
                };
            }
            for &v in f_u {
                if !v.is_finite() {
                    return KktBatchOutcome::Ok {
                        all_nonzero_finite: false,
                        skipped: 0,
                    };
                }
            }

            let mut fu_stack = [0.0f64; $stride * 64];
            let mut fu_heap = Vec::new();
            let fu_ptr = pack_f_u_stride::<$stride>(f_u, n_red, p_eff, &mut fu_stack, &mut fu_heap);
            x86_kkt_prologue!(
                a_rows, b_rhs, row_err_norm, raw_grad_norm, inactive_ids,
                a_u_unit, w_const_unit, w_th_unit, a_u_norms, g_u, p_eff, $stride =>
                n_inact, start_row, gn_out, a_out, b_out, e_out,
                au_base, wc_base, wt_base, an_base, gu_ptr, ids_mut,
                all_nonzero_finite, w_out, skipped
            );

            let abs_mask_256 = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
            let v_one_256 = _mm256_set1_pd(1.0);
            let v_box_guard_256 = _mm256_set1_pd(1.0 - 1e-9);
            let ctx = x86_kkt_tiled4_op!(@init_ctx $tag, p_eff);

            let mut c = 0usize;
            while c + 4 <= n_inact {
                let (i0, i1, i2, i3) = (
                    *ids_mut.add(c),
                    *ids_mut.add(c + 1),
                    *ids_mut.add(c + 2),
                    *ids_mut.add(c + 3),
                );
                let (au0, au1, au2, au3) = (
                    au_base.add(i0 * n_red),
                    au_base.add(i1 * n_red),
                    au_base.add(i2 * n_red),
                    au_base.add(i3 * n_red),
                );
                let (dots, err_u_rows, u_rows) =
                    x86_kkt_dot_gu!(@4 au0, au1, au2, au3, gu_ptr, n_red, abs_mask_256, comp);
                let (mut r0, wt_inf0) =
                    x86_kkt_tiled4_op!(@load_wt $tag, wt_base.add(i0 * p_eff), p_eff, ctx);
                let (mut r1, wt_inf1) =
                    x86_kkt_tiled4_op!(@load_wt $tag, wt_base.add(i1 * p_eff), p_eff, ctx);
                let (mut r2, wt_inf2) =
                    x86_kkt_tiled4_op!(@load_wt $tag, wt_base.add(i2 * p_eff), p_eff, ctx);
                let (mut r3, wt_inf3) =
                    x86_kkt_tiled4_op!(@load_wt $tag, wt_base.add(i3 * p_eff), p_eff, ctx);

                for j in 0..n_red {
                    let f_row = fu_ptr.add(j * $stride);
                    x86_kkt_tiled4_op!(
                        @fmadd_4 $tag, f_row, au0.add(j), au1.add(j), au2.add(j), au3.add(j),
                        r0, r1, r2, r3
                    );
                }

                let v_nrm = _mm256_sqrt_pd(x86_kkt_tiled4_op!(@n2_vec $tag, r0, r1, r2, r3));
                let v_inv = _mm256_div_pd(v_one_256, v_nrm);
                let cand_mask = if box_filter.is_some() {
                    let v_wc = _mm256_set_pd(
                        *wc_base.add(i3),
                        *wc_base.add(i2),
                        *wc_base.add(i1),
                        *wc_base.add(i0),
                    );
                    let v_b_abs =
                        _mm256_and_pd(_mm256_sub_pd(v_wc, _mm256_loadu_pd(dots.as_ptr())), abs_mask_256);
                    _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(
                        v_b_abs,
                        _mm256_mul_pd(v_nrm, v_box_guard_256),
                    ))
                } else {
                    0
                };
                let (mut norms, mut invs) = ([0.0f64; 4], [0.0f64; 4]);
                _mm256_storeu_pd(norms.as_mut_ptr(), v_nrm);
                _mm256_storeu_pd(invs.as_mut_ptr(), v_inv);

                let rows = [
                    (0usize, i0, r0, wt_inf0),
                    (1usize, i1, r1, wt_inf1),
                    (2usize, i2, r2, wt_inf2),
                    (3usize, i3, r3, wt_inf3),
                ];
                for (lane, idx, rv, wt_inf) in rows {
                    let w_scale = if let (true, Some(ce)) = (HAS_COMP, comp) {
                        *ce.w_input_scale.get_unchecked(idx)
                    } else {
                        0.0
                    };
                    x86_kkt_finish_row!(
                        idx: idx, dot_gu: dots[lane], norm: norms[lane], wt_inf: wt_inf,
                        a_inf: x86_kkt_tiled4_op!(@a_inf $tag, rv, ctx),
                        err_u: err_u_rows[lane], u_row: u_rows[lane], w_scale: w_scale,
                        wc_base: wc_base, an_base: an_base, amp: amp, u_mag: u_mag,
                        comp: comp, box_filter: box_filter, box_guard: (cand_mask & (1 << lane)) != 0,
                        a_l1: x86_kkt_tiled4_op!(@a_l1 $tag, rv, ctx), inv: invs[lane],
                        a_out: a_out, b_out: b_out, e_out: e_out, gn_out: gn_out,
                        ids_mut: ids_mut, inactive_ids: inactive_ids, p_eff: p_eff,
                        w_out: w_out, skipped: skipped, all_nonzero_finite: all_nonzero_finite,
                        store_scaled: |dst_a, inv| { x86_kkt_tiled4_op!(@store_scaled $tag, dst_a, rv, inv); },
                        store_zero: |dst_a| { x86_kkt_tiled4_op!(@store_zero $tag, dst_a, ctx); }
                    );
                }
                c += 4;
            }

            while c < n_inact {
                let idx = *ids_mut.add(c);
                let au = au_base.add(idx * n_red);
                let (dot_gu, err_u_row, u_row) =
                    x86_kkt_dot_gu!(@1 au, gu_ptr, n_red, abs_mask_256, comp);
                let (mut rv, wt_inf) =
                    x86_kkt_tiled4_op!(@load_wt $tag, wt_base.add(idx * p_eff), p_eff, ctx);
                for j in 0..n_red {
                    x86_kkt_tiled4_op!(@fmadd_1 $tag, fu_ptr.add(j * $stride), au.add(j), rv);
                }
                let norm = x86_kkt_tiled4_op!(@norm_1 $tag, rv);
                let w_scale = if let (true, Some(ce)) = (HAS_COMP, comp) {
                    *ce.w_input_scale.get_unchecked(idx)
                } else {
                    0.0
                };
                x86_kkt_finish_row!(
                    idx: idx, dot_gu: dot_gu, norm: norm, wt_inf: wt_inf,
                    a_inf: x86_kkt_tiled4_op!(@a_inf $tag, rv, ctx),
                    err_u: err_u_row, u_row: u_row, w_scale: w_scale,
                    wc_base: wc_base, an_base: an_base, amp: amp, u_mag: u_mag,
                    comp: comp, box_filter: box_filter,
                    box_guard: (*wc_base.add(idx) - dot_gu).abs() > norm * (1.0 - 1e-9),
                    a_l1: x86_kkt_tiled4_op!(@a_l1 $tag, rv, ctx), inv: 1.0 / norm,
                    a_out: a_out, b_out: b_out, e_out: e_out, gn_out: gn_out,
                    ids_mut: ids_mut, inactive_ids: inactive_ids, p_eff: p_eff,
                    w_out: w_out, skipped: skipped, all_nonzero_finite: all_nonzero_finite,
                    store_scaled: |dst_a, inv| { x86_kkt_tiled4_op!(@store_scaled $tag, dst_a, rv, inv); },
                    store_zero: |dst_a| { x86_kkt_tiled4_op!(@store_zero $tag, dst_a, ctx); }
                );
                c += 1;
            }

            x86_kkt_epilogue!(
                a_rows, b_rhs, row_err_norm, raw_grad_norm, inactive_ids,
                start_row, w_out, p_eff, all_nonzero_finite, skipped
            )
        }
    };
}

impl_build_kkt_tiled4_x86!(
    avx2_4,
    4,
    1,
    4,
    "avx2,fma,bmi1,bmi2,popcnt",
    build_kkt_rows_f64_batch_4x4_avx2
);

impl_build_kkt_tiled4_x86!(
    avx2_8,
    8,
    5,
    8,
    "avx2,fma,bmi1,bmi2,popcnt",
    build_kkt_rows_f64_batch_4x8_avx2
);

impl_build_kkt_tiled4_x86!(
    avx512_8,
    8,
    5,
    8,
    "avx2,fma,bmi1,bmi2,popcnt,avx512f,avx512dq,avx512bw,avx512vl",
    build_kkt_rows_f64_batch_4x8_avx512
);

/// Register-tiled `2x12` AVX2+FMA inactive-row KKT builder for `9 <= p_eff <= 12`.
/// Batches 4 rows of `dot_gu` + `box_pre_axpy_check` before pairing surviving rows into
/// zero-spill `2x12` AXPY (10 YMM peak) + `1x12` tail with direct pre-reserved pointer writes.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn build_kkt_rows_f64_batch_2x12_avx2<const HAS_COMP: bool>(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    inactive_ids: &mut Vec<usize>,
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_mag: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
    box_filter: Option<&BoxFilterParams<'_>>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    mut raw_grad_norm: Option<&mut Vec<f64>>,
) -> KktBatchOutcome {
    debug_assert!((9..=12).contains(&p_eff));
    let n_inact = inactive_ids.len();
    if n_inact == 0 {
        return KktBatchOutcome::Ok {
            all_nonzero_finite: true,
            skipped: 0,
        };
    }
    for &v in f_u {
        if !v.is_finite() {
            return KktBatchOutcome::Ok {
                all_nonzero_finite: false,
                skipped: 0,
            };
        }
    }

    let mut fu_stack = [0.0f64; 12 * 64];
    let mut fu_heap = Vec::new();
    let fu_ptr = pack_f_u_stride::<12>(f_u, n_red, p_eff, &mut fu_stack, &mut fu_heap);
    x86_kkt_prologue!(
        a_rows, b_rhs, row_err_norm, raw_grad_norm, inactive_ids,
        a_u_unit, w_const_unit, w_th_unit, a_u_norms, g_u, p_eff, 12 =>
        n_inact, start_row, gn_out, a_out, b_out, e_out,
        au_base, wc_base, wt_base, an_base, gu_ptr, ids_mut,
        all_nonzero_finite, w_out, skipped
    );

    let abs_mask = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
    let sign_full = _mm256_set1_pd(f64::from_bits(1u64 << 63));
    let sign_hi_arr = sign_lane_mask_4(p_eff - 8);
    let sign_hi = _mm256_loadu_pd(sign_hi_arr.as_ptr());
    let v_zero = _mm256_setzero_pd();

    macro_rules! finish_row_12 {
        ($idx:expr, $dot_gu:expr, $err_u:expr, $u_row:expr, $w_scale:expr, $r0:expr, $r1:expr, $r2:expr, $wt_inf:expr) => {{
            let norm = hsum4_pd(_mm256_fmadd_pd(
                $r2,
                $r2,
                _mm256_fmadd_pd($r1, $r1, _mm256_mul_pd($r0, $r0)),
            ))
            .sqrt();
            let (a0, a1, a2) = (
                _mm256_and_pd($r0, abs_mask),
                _mm256_and_pd($r1, abs_mask),
                _mm256_and_pd($r2, abs_mask),
            );
            x86_kkt_finish_row!(
                idx: $idx, dot_gu: $dot_gu, norm: norm, wt_inf: $wt_inf,
                a_inf: hmax4_pd(_mm256_max_pd(_mm256_max_pd(a0, a1), a2)),
                err_u: $err_u, u_row: $u_row, w_scale: $w_scale,
                wc_base: wc_base, an_base: an_base, amp: amp, u_mag: u_mag,
                comp: comp, box_filter: box_filter,
                box_guard: (*wc_base.add($idx) - $dot_gu).abs() > norm * (1.0 - 1e-9),
                a_l1: hsum4_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), a2)), inv: 1.0 / norm,
                a_out: a_out, b_out: b_out, e_out: e_out, gn_out: gn_out,
                ids_mut: ids_mut, inactive_ids: inactive_ids, p_eff: p_eff,
                w_out: w_out, skipped: skipped, all_nonzero_finite: all_nonzero_finite,
                store_scaled: |dst_a, inv| {
                    let vi = _mm256_set1_pd(inv);
                    _mm256_storeu_pd(dst_a, _mm256_mul_pd($r0, vi));
                    _mm256_storeu_pd(dst_a.add(4), _mm256_mul_pd($r1, vi));
                    _mm256_storeu_pd(dst_a.add(8), _mm256_mul_pd($r2, vi));
                },
                store_zero: |dst_a| {
                    _mm256_storeu_pd(dst_a, v_zero);
                    _mm256_storeu_pd(dst_a.add(4), v_zero);
                    _mm256_storeu_pd(dst_a.add(8), v_zero);
                }
            );
        }};
    }

    let mut c = 0usize;
    while c + 4 <= n_inact {
        let idx4 = [
            *ids_mut.add(c),
            *ids_mut.add(c + 1),
            *ids_mut.add(c + 2),
            *ids_mut.add(c + 3),
        ];
        let (dots, err_u_rows, u_rows) = x86_kkt_dot_gu!(
            @4 au_base.add(idx4[0] * n_red), au_base.add(idx4[1] * n_red),
            au_base.add(idx4[2] * n_red), au_base.add(idx4[3] * n_red),
            gu_ptr, n_red, abs_mask, comp
        );

        let mut surv = [(0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 4];
        let mut n_surv = 0usize;
        for lane in 0..4 {
            let idx = idx4[lane];
            let w_scale = if let (true, Some(ce)) = (HAS_COMP, comp) {
                *ce.w_input_scale.get_unchecked(idx)
            } else {
                0.0
            };
            if let Some(bf) = box_filter {
                let (act, box_hi) = box_pre_axpy_check::<HAS_COMP>(
                    bf,
                    idx,
                    *wc_base.add(idx),
                    dots[lane],
                    *an_base.add(idx),
                    amp,
                    u_mag,
                    err_u_rows[lane],
                    u_rows[lane],
                    w_scale,
                    comp,
                );
                if act > 0 {
                    skipped += 1;
                    continue;
                }
                if act < 0 {
                    inactive_ids.clear();
                    return KktBatchOutcome::BoxInfeasible {
                        row_idx: idx,
                        box_hi,
                        skipped,
                    };
                }
            }
            surv[n_surv] = (idx, dots[lane], err_u_rows[lane], u_rows[lane], w_scale);
            n_surv += 1;
        }

        let mut s = 0usize;
        while s + 2 <= n_surv {
            let (ia, dot_a, eu_a, ur_a, ws_a) = surv[s];
            let (ib, dot_b, eu_b, ur_b, ws_b) = surv[s + 1];
            let (aua, aub) = (au_base.add(ia * n_red), au_base.add(ib * n_red));
            let (mut ra0, mut ra1, mut ra2, wt_infa) =
                load_neg_wt_12(wt_base.add(ia * p_eff), p_eff, abs_mask, sign_full, sign_hi);
            let (mut rb0, mut rb1, mut rb2, wt_infb) =
                load_neg_wt_12(wt_base.add(ib * p_eff), p_eff, abs_mask, sign_full, sign_hi);
            for j in 0..n_red {
                let f_row = fu_ptr.add(j * 12);
                let (fu0, fu1, fu2) = (
                    _mm256_loadu_pd(f_row),
                    _mm256_loadu_pd(f_row.add(4)),
                    _mm256_loadu_pd(f_row.add(8)),
                );
                let va = _mm256_broadcast_sd(&*aua.add(j));
                ra0 = _mm256_fmadd_pd(va, fu0, ra0);
                ra1 = _mm256_fmadd_pd(va, fu1, ra1);
                ra2 = _mm256_fmadd_pd(va, fu2, ra2);
                let vb = _mm256_broadcast_sd(&*aub.add(j));
                rb0 = _mm256_fmadd_pd(vb, fu0, rb0);
                rb1 = _mm256_fmadd_pd(vb, fu1, rb1);
                rb2 = _mm256_fmadd_pd(vb, fu2, rb2);
            }
            finish_row_12!(ia, dot_a, eu_a, ur_a, ws_a, ra0, ra1, ra2, wt_infa);
            finish_row_12!(ib, dot_b, eu_b, ur_b, ws_b, rb0, rb1, rb2, wt_infb);
            s += 2;
        }
        if s < n_surv {
            let (ia, dot_a, eu_a, ur_a, ws_a) = surv[s];
            let aua = au_base.add(ia * n_red);
            let (mut ra0, mut ra1, mut ra2, wt_infa) =
                load_neg_wt_12(wt_base.add(ia * p_eff), p_eff, abs_mask, sign_full, sign_hi);
            for j in 0..n_red {
                let f_row = fu_ptr.add(j * 12);
                let va = _mm256_broadcast_sd(&*aua.add(j));
                ra0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row), ra0);
                ra1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row.add(4)), ra1);
                ra2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row.add(8)), ra2);
            }
            finish_row_12!(ia, dot_a, eu_a, ur_a, ws_a, ra0, ra1, ra2, wt_infa);
        }
        c += 4;
    }

    while c < n_inact {
        let idx = *ids_mut.add(c);
        let au = au_base.add(idx * n_red);
        let (dot_gu, err_u_row, u_row) = x86_kkt_dot_gu!(@1 au, gu_ptr, n_red, abs_mask, comp);
        let w_scale = if let (true, Some(ce)) = (HAS_COMP, comp) {
            *ce.w_input_scale.get_unchecked(idx)
        } else {
            0.0
        };
        if let Some(bf) = box_filter {
            let (act, box_hi) = box_pre_axpy_check::<HAS_COMP>(
                bf,
                idx,
                *wc_base.add(idx),
                dot_gu,
                *an_base.add(idx),
                amp,
                u_mag,
                err_u_row,
                u_row,
                w_scale,
                comp,
            );
            if act > 0 {
                skipped += 1;
                c += 1;
                continue;
            }
            if act < 0 {
                inactive_ids.clear();
                return KktBatchOutcome::BoxInfeasible {
                    row_idx: idx,
                    box_hi,
                    skipped,
                };
            }
        }
        let (mut r0, mut r1, mut r2, wt_inf) = load_neg_wt_12(
            wt_base.add(idx * p_eff),
            p_eff,
            abs_mask,
            sign_full,
            sign_hi,
        );
        for j in 0..n_red {
            let f_row = fu_ptr.add(j * 12);
            let va = _mm256_broadcast_sd(&*au.add(j));
            r0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row), r0);
            r1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row.add(4)), r1);
            r2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(f_row.add(8)), r2);
        }
        finish_row_12!(idx, dot_gu, err_u_row, u_row, w_scale, r0, r1, r2, wt_inf);
        c += 1;
    }

    x86_kkt_epilogue!(
        a_rows,
        b_rhs,
        row_err_norm,
        raw_grad_norm,
        inactive_ids,
        start_row,
        w_out,
        p_eff,
        all_nonzero_finite,
        skipped
    )
}

macro_rules! x86_kkt_wide_op {
    (@init_wt avx2, $wt_ptr:expr, $row_ptr:expr, $p_eff:expr, $abs256:expr) => {{
        let sign_256 = _mm256_set1_pd(f64::from_bits(1u64 << 63));
        let mut v_wt = _mm256_setzero_pd();
        let mut t = 0usize;
        while t + 4 <= $p_eff {
            let wv = _mm256_loadu_pd($wt_ptr.add(t));
            v_wt = _mm256_max_pd(v_wt, _mm256_and_pd(wv, $abs256));
            _mm256_storeu_pd($row_ptr.add(t), _mm256_xor_pd(wv, sign_256));
            t += 4;
        }
        let mut wt_inf = hmax4_pd(v_wt);
        while t < $p_eff {
            let wv = *$wt_ptr.add(t);
            wt_inf = wt_inf.max(wv.abs());
            *$row_ptr.add(t) = -wv;
            t += 1;
        }
        wt_inf
    }};
    (@init_wt avx512, $wt_ptr:expr, $row_ptr:expr, $p_eff:expr, $abs256:expr) => {{
        let sign_512 = _mm512_set1_pd(f64::from_bits(1u64 << 63));
        let sign_256 = _mm256_set1_pd(f64::from_bits(1u64 << 63));
        let mut v_wt512 = _mm512_setzero_pd();
        let mut t = 0usize;
        while t + 8 <= $p_eff {
            let wv = _mm512_loadu_pd($wt_ptr.add(t));
            v_wt512 = _mm512_max_pd(v_wt512, _mm512_abs_pd(wv));
            _mm512_storeu_pd($row_ptr.add(t), _mm512_xor_pd(wv, sign_512));
            t += 8;
        }
        let mut wt_inf = _mm512_reduce_max_pd(v_wt512);
        if t + 4 <= $p_eff {
            let wv = _mm256_loadu_pd($wt_ptr.add(t));
            wt_inf = wt_inf.max(hmax4_pd(_mm256_and_pd(wv, $abs256)));
            _mm256_storeu_pd($row_ptr.add(t), _mm256_xor_pd(wv, sign_256));
            t += 4;
        }
        while t < $p_eff {
            let wv = *$wt_ptr.add(t);
            wt_inf = wt_inf.max(wv.abs());
            *$row_ptr.add(t) = -wv;
            t += 1;
        }
        wt_inf
    }};
    (@axpy avx2, $aij:expr, $frow:expr, $row_ptr:expr, $p_eff:expr) => {{
        let va = _mm256_set1_pd($aij);
        let mut t = 0usize;
        while t + 4 <= $p_eff {
            let acc = _mm256_loadu_pd($row_ptr.add(t));
            _mm256_storeu_pd(
                $row_ptr.add(t),
                _mm256_fmadd_pd(va, _mm256_loadu_pd($frow.add(t)), acc),
            );
            t += 4;
        }
        while t < $p_eff {
            *$row_ptr.add(t) = hw_fma_f64($aij, *$frow.add(t), *$row_ptr.add(t));
            t += 1;
        }
    }};
    (@axpy avx512, $aij:expr, $frow:expr, $row_ptr:expr, $p_eff:expr) => {{
        let va512 = _mm512_set1_pd($aij);
        let mut t = 0usize;
        while t + 8 <= $p_eff {
            let acc = _mm512_loadu_pd($row_ptr.add(t));
            _mm512_storeu_pd(
                $row_ptr.add(t),
                _mm512_fmadd_pd(va512, _mm512_loadu_pd($frow.add(t)), acc),
            );
            t += 8;
        }
        if t + 4 <= $p_eff {
            let va256 = _mm256_set1_pd($aij);
            let acc = _mm256_loadu_pd($row_ptr.add(t));
            _mm256_storeu_pd(
                $row_ptr.add(t),
                _mm256_fmadd_pd(va256, _mm256_loadu_pd($frow.add(t)), acc),
            );
            t += 4;
        }
        while t < $p_eff {
            *$row_ptr.add(t) = hw_fma_f64($aij, *$frow.add(t), *$row_ptr.add(t));
            t += 1;
        }
    }};
    (@norm_ainf avx2, $row_ptr:expr, $p_eff:expr, $abs256:expr) => {{
        let mut v_n2 = _mm256_setzero_pd();
        let mut v_ainf = _mm256_setzero_pd();
        let mut v_al1 = _mm256_setzero_pd();
        let mut t = 0usize;
        while t + 4 <= $p_eff {
            let v = _mm256_loadu_pd($row_ptr.add(t));
            let va = _mm256_and_pd(v, $abs256);
            v_n2 = _mm256_fmadd_pd(v, v, v_n2);
            v_ainf = _mm256_max_pd(v_ainf, va);
            v_al1 = _mm256_add_pd(v_al1, va);
            t += 4;
        }
        let (mut norm2, mut a_inf, mut a_l1) = (hsum4_pd(v_n2), hmax4_pd(v_ainf), hsum4_pd(v_al1));
        while t < $p_eff {
            let v = *$row_ptr.add(t);
            let av = v.abs();
            norm2 = hw_fma_f64(v, v, norm2);
            a_inf = a_inf.max(av);
            a_l1 += av;
            t += 1;
        }
        (norm2.sqrt(), a_inf, a_l1)
    }};
    (@norm_ainf avx512, $row_ptr:expr, $p_eff:expr, $abs256:expr) => {{
        let mut v_n2 = _mm512_setzero_pd();
        let mut v_ainf = _mm512_setzero_pd();
        let mut v_al1 = _mm512_setzero_pd();
        let mut t = 0usize;
        while t + 8 <= $p_eff {
            let v = _mm512_loadu_pd($row_ptr.add(t));
            let va = _mm512_abs_pd(v);
            v_n2 = _mm512_fmadd_pd(v, v, v_n2);
            v_ainf = _mm512_max_pd(v_ainf, va);
            v_al1 = _mm512_add_pd(v_al1, va);
            t += 8;
        }
        let mut norm2 = _mm512_reduce_add_pd(v_n2);
        let mut a_inf = _mm512_reduce_max_pd(v_ainf);
        let mut a_l1 = _mm512_reduce_add_pd(v_al1);
        if t + 4 <= $p_eff {
            let v = _mm256_loadu_pd($row_ptr.add(t));
            let va = _mm256_and_pd(v, $abs256);
            norm2 += hsum4_pd(_mm256_mul_pd(v, v));
            a_inf = a_inf.max(hmax4_pd(va));
            a_l1 += hsum4_pd(va);
            t += 4;
        }
        while t < $p_eff {
            let v = *$row_ptr.add(t);
            let av = v.abs();
            norm2 = hw_fma_f64(v, v, norm2);
            a_inf = a_inf.max(av);
            a_l1 += av;
            t += 1;
        }
        (norm2.sqrt(), a_inf, a_l1)
    }};
}

macro_rules! impl_build_kkt_wide_x86 {
    ($tag:ident, $feat:literal, $fn_name:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $fn_name<const HAS_COMP: bool>(
            a_u_unit: &[f64],
            w_const_unit: &[f64],
            w_th_unit: &[f64],
            a_u_norms: &[f64],
            f_u: &[f64],
            g_u: &[f64],
            inactive_ids: &mut Vec<usize>,
            n_red: usize,
            p_eff: usize,
            amp: f64,
            u_mag: f64,
            comp: Option<ComponentwiseRowErr<'_>>,
            box_filter: Option<&BoxFilterParams<'_>>,
            a_rows: &mut Vec<f64>,
            b_rhs: &mut Vec<f64>,
            row_err_norm: &mut Vec<f64>,
            mut raw_grad_norm: Option<&mut Vec<f64>>,
        ) -> KktBatchOutcome {
            let n_inact = inactive_ids.len();
            if n_inact == 0 {
                return KktBatchOutcome::Ok {
                    all_nonzero_finite: true,
                    skipped: 0,
                };
            }
            x86_kkt_prologue!(
                a_rows, b_rhs, row_err_norm, raw_grad_norm, inactive_ids,
                a_u_unit, w_const_unit, w_th_unit, a_u_norms, g_u, p_eff, 0 =>
                n_inact, start_row, gn_out, a_out, b_out, e_out,
                au_base, wc_base, wt_base, an_base, gu_ptr, ids_mut,
                all_nonzero_finite, w_out, skipped
            );
            let mut row_stack = [0.0f64; 64];
            let mut row_heap = if p_eff > 64 {
                vec![0.0f64; p_eff]
            } else {
                Vec::new()
            };
            let row_tmp: &mut [f64] = if p_eff <= 64 {
                &mut row_stack[..p_eff]
            } else {
                &mut row_heap[..p_eff]
            };
            let fu_ptr = f_u.as_ptr();
            let abs_mask_256 = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
            let v_zero_256 = _mm256_setzero_pd();

            for c in 0..n_inact {
                let i = *ids_mut.add(c);
                let au_ptr = au_base.add(i * n_red);
                let (dot_gu, err_u_row, u_row) =
                    x86_kkt_dot_gu!(@1 au_ptr, gu_ptr, n_red, abs_mask_256, comp);
                let w_scale = if let (true, Some(ce)) = (HAS_COMP, comp) {
                    *ce.w_input_scale.get_unchecked(i)
                } else {
                    0.0
                };
                if let Some(bf) = box_filter {
                    let (act, box_hi) = box_pre_axpy_check::<HAS_COMP>(
                        bf, i, *wc_base.add(i), dot_gu, *an_base.add(i), amp, u_mag,
                        err_u_row, u_row, w_scale, comp,
                    );
                    if act > 0 {
                        skipped += 1;
                        continue;
                    }
                    if act < 0 {
                        inactive_ids.clear();
                        return KktBatchOutcome::BoxInfeasible {
                            row_idx: i,
                            box_hi,
                            skipped,
                        };
                    }
                }
                let row_ptr = row_tmp.as_mut_ptr();
                let wt_inf = x86_kkt_wide_op!(
                    @init_wt $tag, wt_base.add(i * p_eff), row_ptr, p_eff, abs_mask_256
                );
                for j in 0..n_red {
                    let aij = *au_ptr.add(j);
                    if aij == 0.0 {
                        continue;
                    }
                    x86_kkt_wide_op!(@axpy $tag, aij, fu_ptr.add(j * p_eff), row_ptr, p_eff);
                }
                let (norm, a_inf, a_l1) =
                    x86_kkt_wide_op!(@norm_ainf $tag, row_ptr, p_eff, abs_mask_256);
                x86_kkt_finish_row!(
                    idx: i, dot_gu: dot_gu, norm: norm, wt_inf: wt_inf, a_inf: a_inf,
                    err_u: err_u_row, u_row: u_row, w_scale: w_scale,
                    wc_base: wc_base, an_base: an_base, amp: amp, u_mag: u_mag,
                    comp: comp, box_filter: box_filter, box_guard: true,
                    a_l1: a_l1, inv: 1.0 / norm,
                    a_out: a_out, b_out: b_out, e_out: e_out, gn_out: gn_out,
                    ids_mut: ids_mut, inactive_ids: inactive_ids, p_eff: p_eff,
                    w_out: w_out, skipped: skipped, all_nonzero_finite: all_nonzero_finite,
                    store_scaled: |dst_a, inv| {
                        let v_inv = _mm256_set1_pd(inv);
                        let mut t = 0usize;
                        while t + 4 <= p_eff {
                            _mm256_storeu_pd(
                                dst_a.add(t),
                                _mm256_mul_pd(_mm256_loadu_pd(row_ptr.add(t)), v_inv),
                            );
                            t += 4;
                        }
                        while t < p_eff {
                            *dst_a.add(t) = *row_ptr.add(t) * inv;
                            t += 1;
                        }
                    },
                    store_zero: |dst_a| {
                        let mut t = 0usize;
                        while t + 4 <= p_eff {
                            _mm256_storeu_pd(dst_a.add(t), v_zero_256);
                            t += 4;
                        }
                        while t < p_eff {
                            *dst_a.add(t) = 0.0;
                            t += 1;
                        }
                    }
                );
            }
            x86_kkt_epilogue!(
                a_rows, b_rhs, row_err_norm, raw_grad_norm, inactive_ids,
                start_row, w_out, p_eff, all_nonzero_finite, skipped
            )
        }
    };
}

impl_build_kkt_wide_x86!(
    avx2,
    "avx2,fma,bmi1,bmi2,popcnt",
    build_kkt_rows_f64_batch_avx2
);

impl_build_kkt_wide_x86!(
    avx512,
    "avx2,fma,bmi1,bmi2,popcnt,avx512f,avx512dq,avx512bw,avx512vl",
    build_kkt_rows_f64_batch_avx512
);
