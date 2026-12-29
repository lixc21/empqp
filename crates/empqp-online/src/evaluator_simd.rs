//! Runtime-dispatched SIMD and adaptive 106-bit EFT evaluation kernels for [`crate::ExplicitEvaluator`].
//!
//! # Architectural Boundary
//! Provides allocation-free, zero-dependency vectorized kernels backing explicit point location:
//! 1. [`region_max_violation_soa`]: 4-row transposed SoA normalized halfspace violation with
//!    cutoff early exit and adaptive 106-bit EFT boundary refinement.
//! 2. [`eval_primal_law_simd`]: Vectorized affine law evaluation `z = g_z + F_z * theta` with
//!    componentwise cancellation tracking and selective 106-bit compensated summation.
//!
//! Dispatches dynamically on [`CpuTier`] (`Avx2Fma` on x86/x86_64, `Neon` on aarch64, `Scalar`
//! fallback everywhere) without `-C target-cpu=native`, external math runtime (`fma`) imports, or
//! closures inside `#[target_feature]` functions.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::eft_affine_eval;

use crate::evaluator::EvalPrecision;

/// Dimensionless high-cancellation trigger factor for halfspace residuals `|a^T theta - b|`.
const HALFSPACE_CANCEL_EPS: f64 = 1e-11;

/// Minimum normalized violation band around `cutoff` triggering adaptive 106-bit EFT refinement.
const HALFSPACE_VIOL_BAND_MIN: f64 = 1e-9;

/// Componentwise cancellation multiplier (`abs_sum > 64 * |z_i|`) triggering 106-bit EFT law eval.
const PRIMAL_CANCEL_FACTOR: f64 = 64.0;

/// Compute exact 106-bit compensated normalized halfspace violation `(a^T theta - b) * inv_nrm`.
#[inline]
pub(crate) fn eft_halfspace_violation(row: &[f64], b: f64, inv_nrm: f64, theta: &[f64]) -> f64 {
    if !inv_nrm.is_finite() {
        return f64::INFINITY;
    }
    let diff = eft_affine_eval(-b, row, theta);
    if diff.is_nan() {
        return f64::INFINITY;
    }
    if inv_nrm > 0.0 {
        diff * inv_nrm
    } else if diff > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// 1. 4-row Transposed SoA Normalized Halfspace Violation
// ---------------------------------------------------------------------------

/// Compute normalized `[-1, 1]^p` maximum halfspace violation for one region stored in
/// 4-row transposed SoA blocks, returning early once any valid halfspace exceeds `cutoff`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn region_max_violation_soa(
    soa_a: &[f64],
    soa_b: &[f64],
    soa_inv_norm: &[f64],
    a_reg_orig: &[f64],
    b_reg_orig: &[f64],
    inv_norm_orig: &[f64],
    n_hs: usize,
    theta: &[f64],
    cutoff: f64,
    precision: EvalPrecision,
    tier: CpuTier,
) -> f64 {
    if n_hs == 0 {
        return 0.0;
    }
    let p = theta.len();
    let n_blocks = (n_hs - 1) / 4 + 1;
    let req_b = n_blocks
        .checked_mul(4)
        .expect("region SoA halfspace block count overflow");
    let req_a = req_b
        .checked_mul(p)
        .expect("region SoA halfspace matrix length overflow");
    let req_orig = n_hs
        .checked_mul(p)
        .expect("region halfspace row-major length overflow");
    assert!(
        soa_a.len() >= req_a
            && soa_b.len() >= req_b
            && soa_inv_norm.len() >= req_b
            && a_reg_orig.len() >= req_orig
            && b_reg_orig.len() >= n_hs
            && inv_norm_orig.len() >= n_hs,
        "region SoA halfspace slice too short"
    );

    if precision == EvalPrecision::ExactEft106 {
        let mut max_v = f64::NEG_INFINITY;
        for h in 0..n_hs {
            let v = eft_halfspace_violation(
                &a_reg_orig[h * p..(h + 1) * p],
                b_reg_orig[h],
                inv_norm_orig[h],
                theta,
            );
            if v.is_nan() {
                return f64::INFINITY;
            }
            if v > max_v {
                max_v = v;
                if v > cutoff {
                    return v;
                }
            }
        }
        return if max_v == f64::NEG_INFINITY {
            0.0
        } else {
            max_v
        };
    }

    let adaptive = precision == EvalPrecision::AdaptiveEft106;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; all slice lengths checked above.
        return unsafe {
            if adaptive {
                region_max_violation_avx2::<true>(
                    soa_a,
                    soa_b,
                    soa_inv_norm,
                    a_reg_orig,
                    b_reg_orig,
                    inv_norm_orig,
                    n_hs,
                    theta,
                    cutoff,
                )
            } else {
                region_max_violation_avx2::<false>(
                    soa_a,
                    soa_b,
                    soa_inv_norm,
                    a_reg_orig,
                    b_reg_orig,
                    inv_norm_orig,
                    n_hs,
                    theta,
                    cutoff,
                )
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if tier >= CpuTier::Neon && CpuTier::active() >= CpuTier::Neon {
        // SAFETY: `tier >= Neon` and `CpuTier::active() >= Neon` verified; all slice lengths checked above.
        return unsafe {
            if adaptive {
                region_max_violation_neon::<true>(
                    soa_a,
                    soa_b,
                    soa_inv_norm,
                    a_reg_orig,
                    b_reg_orig,
                    inv_norm_orig,
                    n_hs,
                    theta,
                    cutoff,
                )
            } else {
                region_max_violation_neon::<false>(
                    soa_a,
                    soa_b,
                    soa_inv_norm,
                    a_reg_orig,
                    b_reg_orig,
                    inv_norm_orig,
                    n_hs,
                    theta,
                    cutoff,
                )
            }
        };
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = tier;

    if adaptive {
        region_max_violation_scalar::<true>(
            soa_a,
            soa_b,
            soa_inv_norm,
            a_reg_orig,
            b_reg_orig,
            inv_norm_orig,
            n_hs,
            theta,
            cutoff,
        )
    } else {
        region_max_violation_scalar::<false>(
            soa_a,
            soa_b,
            soa_inv_norm,
            a_reg_orig,
            b_reg_orig,
            inv_norm_orig,
            n_hs,
            theta,
            cutoff,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn region_max_violation_scalar<const ADAPTIVE_EFT: bool>(
    soa_a: &[f64],
    soa_b: &[f64],
    soa_inv_norm: &[f64],
    a_reg_orig: &[f64],
    b_reg_orig: &[f64],
    inv_norm_orig: &[f64],
    n_hs: usize,
    theta: &[f64],
    cutoff: f64,
) -> f64 {
    let p = theta.len();
    let n_blocks = (n_hs - 1) / 4 + 1;
    let mut max_v = f64::NEG_INFINITY;

    for blk in 0..n_blocks {
        let row_base = blk * 4;
        let valid_lanes = (n_hs - row_base).min(4);
        let a_blk_base = blk * p * 4;
        let mut dot = [0.0f64; 4];
        let mut abs_dot = [0.0f64; 4];

        for j in 0..p {
            let tj = theta[j];
            let atj = tj.abs();
            let col_base = a_blk_base + j * 4;
            for lane in 0..4 {
                let a = soa_a[col_base + lane];
                dot[lane] = fmadd(a, tj, dot[lane]);
                if ADAPTIVE_EFT {
                    abs_dot[lane] = fmadd(a.abs(), atj, abs_dot[lane]);
                }
            }
        }

        let mut viol = [0.0f64; 4];
        let mut uncertain_mask = 0u8;
        let mut exceed_mask = 0u8;

        for lane in 0..valid_lanes {
            let b = soa_b[row_base + lane];
            let inv = soa_inv_norm[row_base + lane];
            let diff = dot[lane] - b;
            let v = if inv > 0.0 {
                diff * inv
            } else if diff.is_nan() || diff > 0.0 {
                f64::INFINITY
            } else {
                0.0
            };
            viol[lane] = v;
            if v > cutoff || v.is_nan() {
                exceed_mask |= 1u8 << lane;
            }
            if ADAPTIVE_EFT {
                let db = HALFSPACE_CANCEL_EPS * (b.abs() + abs_dot[lane]);
                let near_zero = diff.abs() <= db;
                let near_cutoff = if inv > 0.0 {
                    let viol_band = (db * inv).max(HALFSPACE_VIOL_BAND_MIN);
                    (v - cutoff).abs() <= viol_band
                } else {
                    false
                };
                if near_zero || near_cutoff {
                    uncertain_mask |= 1u8 << lane;
                }
            }
        }

        if !ADAPTIVE_EFT {
            if exceed_mask != 0 {
                let lane = exceed_mask.trailing_zeros() as usize;
                let v = viol[lane];
                return if v.is_nan() { f64::INFINITY } else { v };
            }
            for lane in 0..valid_lanes {
                if viol[lane] > max_v {
                    max_v = viol[lane];
                }
            }
            continue;
        }

        let certain_exceed = exceed_mask & (!uncertain_mask);
        if certain_exceed != 0 {
            let lane = certain_exceed.trailing_zeros() as usize;
            let v = viol[lane];
            return if v.is_nan() { f64::INFINITY } else { v };
        }

        for lane in 0..valid_lanes {
            let mut v = viol[lane];
            if (uncertain_mask & (1u8 << lane)) != 0 {
                let h = row_base + lane;
                v = eft_halfspace_violation(
                    &a_reg_orig[h * p..(h + 1) * p],
                    b_reg_orig[h],
                    inv_norm_orig[h],
                    theta,
                );
            }
            if v.is_nan() {
                return f64::INFINITY;
            }
            if v > max_v {
                max_v = v;
                if v > cutoff {
                    return v;
                }
            }
        }
    }

    if max_v == f64::NEG_INFINITY {
        0.0
    } else {
        max_v
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn region_max_violation_avx2<const ADAPTIVE_EFT: bool>(
    soa_a: &[f64],
    soa_b: &[f64],
    soa_inv_norm: &[f64],
    a_reg_orig: &[f64],
    b_reg_orig: &[f64],
    inv_norm_orig: &[f64],
    n_hs: usize,
    theta: &[f64],
    cutoff: f64,
) -> f64 {
    let p = theta.len();
    let n_blocks = (n_hs - 1) / 4 + 1;
    let a_ptr = soa_a.as_ptr();
    let b_ptr = soa_b.as_ptr();
    let inv_ptr = soa_inv_norm.as_ptr();
    let th_ptr = theta.as_ptr();

    let v_zero = _mm256_setzero_pd();
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let v_cutoff = _mm256_set1_pd(cutoff);
    let v_sign = _mm256_set1_pd(-0.0);
    let v_cancel_eps = _mm256_set1_pd(HALFSPACE_CANCEL_EPS);
    let v_viol_band_min = _mm256_set1_pd(HALFSPACE_VIOL_BAND_MIN);
    let mut v_max = _mm256_set1_pd(f64::NEG_INFINITY);

    let mut max_v = f64::NEG_INFINITY;
    let mut viol_buf = [0.0f64; 4];

    for blk in 0..n_blocks {
        let row_base = blk * 4;
        let valid_lanes = (n_hs - row_base).min(4);
        let valid_mask = ((1u32 << valid_lanes) - 1) as u8;

        let a_blk = a_ptr.add(blk * p * 4);
        let mut v_dot = v_zero;
        let mut v_abs_dot = v_zero;

        for j in 0..p {
            let tj = *th_ptr.add(j);
            let vt = _mm256_set1_pd(tj);
            let va = _mm256_loadu_pd(a_blk.add(j * 4));
            v_dot = _mm256_fmadd_pd(va, vt, v_dot);
            if ADAPTIVE_EFT {
                let vat = _mm256_set1_pd(tj.abs());
                let vaa = _mm256_andnot_pd(v_sign, va);
                v_abs_dot = _mm256_fmadd_pd(vaa, vat, v_abs_dot);
            }
        }

        let vb = _mm256_loadu_pd(b_ptr.add(row_base));
        let v_inv = _mm256_loadu_pd(inv_ptr.add(row_base));
        let v_diff = _mm256_sub_pd(v_dot, vb);

        let v_mul = _mm256_mul_pd(v_diff, v_inv);
        let v_inv_pos = _mm256_cmp_pd(v_inv, v_zero, _CMP_GT_OQ);
        let v_deg = _mm256_andnot_pd(_mm256_cmp_pd(v_diff, v_zero, _CMP_LE_OQ), v_inf);
        let v_viol = _mm256_blendv_pd(v_deg, v_mul, v_inv_pos);

        // Ordered `<=` mask: a valid lane has bit=0 iff `viol > cutoff` or `viol` is NaN.
        let le_mask = _mm256_movemask_pd(_mm256_cmp_pd(v_viol, v_cutoff, _CMP_LE_OQ)) as u8;
        let exceed_mask = (!le_mask) & valid_mask;

        if !ADAPTIVE_EFT {
            if exceed_mask != 0 {
                _mm256_storeu_pd(viol_buf.as_mut_ptr(), v_viol);
                let lane = exceed_mask.trailing_zeros() as usize;
                let v = viol_buf[lane];
                return if v.is_nan() { f64::INFINITY } else { v };
            }
            if valid_lanes == 4 {
                v_max = _mm256_max_pd(v_max, v_viol);
            } else {
                _mm256_storeu_pd(viol_buf.as_mut_ptr(), v_viol);
                for lane in 0..valid_lanes {
                    let v = viol_buf[lane];
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
            continue;
        }

        let v_abs_diff = _mm256_andnot_pd(v_sign, v_diff);
        let v_abs_b = _mm256_andnot_pd(v_sign, vb);
        let v_diff_band = _mm256_mul_pd(v_cancel_eps, _mm256_add_pd(v_abs_b, v_abs_dot));
        let v_near_zero = _mm256_cmp_pd(v_abs_diff, v_diff_band, _CMP_LE_OQ);

        let v_viol_band = _mm256_max_pd(_mm256_mul_pd(v_diff_band, v_inv), v_viol_band_min);
        let v_abs_vc = _mm256_andnot_pd(v_sign, _mm256_sub_pd(v_viol, v_cutoff));
        let v_near_cutoff =
            _mm256_and_pd(v_inv_pos, _mm256_cmp_pd(v_abs_vc, v_viol_band, _CMP_LE_OQ));
        let uncertain_mask =
            (_mm256_movemask_pd(_mm256_or_pd(v_near_zero, v_near_cutoff)) as u8) & valid_mask;

        let certain_exceed = exceed_mask & (!uncertain_mask);
        if certain_exceed != 0 {
            _mm256_storeu_pd(viol_buf.as_mut_ptr(), v_viol);
            let lane = certain_exceed.trailing_zeros() as usize;
            let v = viol_buf[lane];
            return if v.is_nan() { f64::INFINITY } else { v };
        }

        if uncertain_mask == 0 {
            if valid_lanes == 4 {
                v_max = _mm256_max_pd(v_max, v_viol);
            } else {
                _mm256_storeu_pd(viol_buf.as_mut_ptr(), v_viol);
                for lane in 0..valid_lanes {
                    let v = viol_buf[lane];
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
        } else {
            _mm256_storeu_pd(viol_buf.as_mut_ptr(), v_viol);
            for lane in 0..valid_lanes {
                let mut v = viol_buf[lane];
                if (uncertain_mask & (1u8 << lane)) != 0 {
                    let h = row_base + lane;
                    v = eft_halfspace_violation(
                        &a_reg_orig[h * p..(h + 1) * p],
                        *b_reg_orig.get_unchecked(h),
                        *inv_norm_orig.get_unchecked(h),
                        theta,
                    );
                }
                if v.is_nan() {
                    return f64::INFINITY;
                }
                if v > max_v {
                    max_v = v;
                    if v > cutoff {
                        return v;
                    }
                }
            }
        }
    }

    let hi = _mm256_extractf128_pd(v_max, 1);
    let lo = _mm256_castpd256_pd128(v_max);
    let m2 = _mm_max_pd(lo, hi);
    let m1 = _mm_max_sd(m2, _mm_unpackhi_pd(m2, m2));
    let simd_max = _mm_cvtsd_f64(m1);
    if simd_max > max_v {
        max_v = simd_max;
    }

    if max_v == f64::NEG_INFINITY {
        0.0
    } else {
        max_v
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn region_max_violation_neon<const ADAPTIVE_EFT: bool>(
    soa_a: &[f64],
    soa_b: &[f64],
    soa_inv_norm: &[f64],
    a_reg_orig: &[f64],
    b_reg_orig: &[f64],
    inv_norm_orig: &[f64],
    n_hs: usize,
    theta: &[f64],
    cutoff: f64,
) -> f64 {
    let p = theta.len();
    let n_blocks = (n_hs - 1) / 4 + 1;
    let a_ptr = soa_a.as_ptr();
    let b_ptr = soa_b.as_ptr();
    let inv_ptr = soa_inv_norm.as_ptr();
    let th_ptr = theta.as_ptr();

    let v_zero = vdupq_n_f64(0.0);
    let v_inf = vdupq_n_f64(f64::INFINITY);
    let v_cutoff = vdupq_n_f64(cutoff);
    let v_cancel_eps = vdupq_n_f64(HALFSPACE_CANCEL_EPS);
    let v_viol_band_min = vdupq_n_f64(HALFSPACE_VIOL_BAND_MIN);

    let mut max_v = f64::NEG_INFINITY;
    let mut viol_buf = [0.0f64; 4];

    for blk in 0..n_blocks {
        let row_base = blk * 4;
        let valid_lanes = (n_hs - row_base).min(4);
        let valid_mask = ((1u32 << valid_lanes) - 1) as u8;

        let a_blk = a_ptr.add(blk * p * 4);
        let mut v_dot0 = v_zero;
        let mut v_dot1 = v_zero;
        let mut v_abs0 = v_zero;
        let mut v_abs1 = v_zero;

        for j in 0..p {
            let tj = *th_ptr.add(j);
            let vt = vdupq_n_f64(tj);
            let col = a_blk.add(j * 4);
            let va0 = vld1q_f64(col);
            let va1 = vld1q_f64(col.add(2));
            v_dot0 = vfmaq_f64(v_dot0, va0, vt);
            v_dot1 = vfmaq_f64(v_dot1, va1, vt);
            if ADAPTIVE_EFT {
                let vat = vdupq_n_f64(tj.abs());
                v_abs0 = vfmaq_f64(v_abs0, vabsq_f64(va0), vat);
                v_abs1 = vfmaq_f64(v_abs1, vabsq_f64(va1), vat);
            }
        }

        let vb0 = vld1q_f64(b_ptr.add(row_base));
        let vb1 = vld1q_f64(b_ptr.add(row_base + 2));
        let v_inv0 = vld1q_f64(inv_ptr.add(row_base));
        let v_inv1 = vld1q_f64(inv_ptr.add(row_base + 2));

        let v_diff0 = vsubq_f64(v_dot0, vb0);
        let v_diff1 = vsubq_f64(v_dot1, vb1);

        let v_deg0 = vbslq_f64(vcleq_f64(v_diff0, v_zero), v_zero, v_inf);
        let v_deg1 = vbslq_f64(vcleq_f64(v_diff1, v_zero), v_zero, v_inf);
        let v_inv_pos0 = vcgtq_f64(v_inv0, v_zero);
        let v_inv_pos1 = vcgtq_f64(v_inv1, v_zero);
        let v_viol0 = vbslq_f64(v_inv_pos0, vmulq_f64(v_diff0, v_inv0), v_deg0);
        let v_viol1 = vbslq_f64(v_inv_pos1, vmulq_f64(v_diff1, v_inv1), v_deg1);

        let le0 = vcleq_f64(v_viol0, v_cutoff);
        let le1 = vcleq_f64(v_viol1, v_cutoff);
        let le_mask = ((vgetq_lane_u64(le0, 0) & 1) as u8)
            | (((vgetq_lane_u64(le0, 1) & 1) as u8) << 1)
            | (((vgetq_lane_u64(le1, 0) & 1) as u8) << 2)
            | (((vgetq_lane_u64(le1, 1) & 1) as u8) << 3);
        let exceed_mask = (!le_mask) & valid_mask;

        vst1q_f64(viol_buf.as_mut_ptr(), v_viol0);
        vst1q_f64(viol_buf.as_mut_ptr().add(2), v_viol1);

        if !ADAPTIVE_EFT {
            if exceed_mask != 0 {
                let lane = exceed_mask.trailing_zeros() as usize;
                let v = viol_buf[lane];
                return if v.is_nan() { f64::INFINITY } else { v };
            }
            for lane in 0..valid_lanes {
                let v = viol_buf[lane];
                if v > max_v {
                    max_v = v;
                }
            }
            continue;
        }

        let v_band0 = vmulq_f64(v_cancel_eps, vaddq_f64(vabsq_f64(vb0), v_abs0));
        let v_band1 = vmulq_f64(v_cancel_eps, vaddq_f64(vabsq_f64(vb1), v_abs1));
        let c0 = vcleq_f64(vabsq_f64(v_diff0), v_band0);
        let c1 = vcleq_f64(vabsq_f64(v_diff1), v_band1);

        let v_vb_raw0 = vmulq_f64(v_band0, v_inv0);
        let v_vb_raw1 = vmulq_f64(v_band1, v_inv1);
        let v_vb0 = vbslq_f64(
            vcgtq_f64(v_vb_raw0, v_viol_band_min),
            v_vb_raw0,
            v_viol_band_min,
        );
        let v_vb1 = vbslq_f64(
            vcgtq_f64(v_vb_raw1, v_viol_band_min),
            v_vb_raw1,
            v_viol_band_min,
        );
        let nc0 = vandq_u64(
            v_inv_pos0,
            vcleq_f64(vabsq_f64(vsubq_f64(v_viol0, v_cutoff)), v_vb0),
        );
        let nc1 = vandq_u64(
            v_inv_pos1,
            vcleq_f64(vabsq_f64(vsubq_f64(v_viol1, v_cutoff)), v_vb1),
        );
        let u0 = vorrq_u64(c0, nc0);
        let u1 = vorrq_u64(c1, nc1);
        let uncertain_mask = (((vgetq_lane_u64(u0, 0) & 1) as u8)
            | (((vgetq_lane_u64(u0, 1) & 1) as u8) << 1)
            | (((vgetq_lane_u64(u1, 0) & 1) as u8) << 2)
            | (((vgetq_lane_u64(u1, 1) & 1) as u8) << 3))
            & valid_mask;

        let certain_exceed = exceed_mask & (!uncertain_mask);
        if certain_exceed != 0 {
            let lane = certain_exceed.trailing_zeros() as usize;
            let v = viol_buf[lane];
            return if v.is_nan() { f64::INFINITY } else { v };
        }

        if uncertain_mask == 0 {
            for lane in 0..valid_lanes {
                let v = viol_buf[lane];
                if v > max_v {
                    max_v = v;
                }
            }
        } else {
            for lane in 0..valid_lanes {
                let mut v = viol_buf[lane];
                if (uncertain_mask & (1u8 << lane)) != 0 {
                    let h = row_base + lane;
                    v = eft_halfspace_violation(
                        &a_reg_orig[h * p..(h + 1) * p],
                        *b_reg_orig.get_unchecked(h),
                        *inv_norm_orig.get_unchecked(h),
                        theta,
                    );
                }
                if v.is_nan() {
                    return f64::INFINITY;
                }
                if v > max_v {
                    max_v = v;
                    if v > cutoff {
                        return v;
                    }
                }
            }
        }
    }

    if max_v == f64::NEG_INFINITY {
        0.0
    } else {
        max_v
    }
}

// ---------------------------------------------------------------------------
// 3. Vectorized Primal Affine Control Law Evaluation with 106-bit EFT Alignment
// ---------------------------------------------------------------------------

/// Evaluate primal affine law `out_z[i] = g_z[i] + sum_j f_z[i, j] * theta[j]` for `i in 0..n`.
///
/// Under [`EvalPrecision::AdaptiveEft106`], tracks `abs_sum_i = |g_z[i]| + sum_j |f_z[i, j] * theta[j]|`
/// in SIMD and escalates only high-cancellation components (`abs_sum_i > 64 * |z_i|`) to 106-bit
/// compensated evaluation (`eft_dot + two_sum`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_primal_law_simd(
    f_z: &[f64],
    g_z: &[f64],
    theta: &[f64],
    n: usize,
    p: usize,
    out_z: &mut [f64],
    precision: EvalPrecision,
    tier: CpuTier,
) {
    if n == 0 {
        return;
    }
    let req_f = n.checked_mul(p).expect("primal law f_z length overflow");
    assert!(
        theta.len() == p && f_z.len() >= req_f && g_z.len() >= n && out_z.len() >= n,
        "primal law slice dimension mismatch"
    );

    if precision == EvalPrecision::ExactEft106 {
        for i in 0..n {
            out_z[i] = eft_affine_eval(g_z[i], &f_z[i * p..(i + 1) * p], theta);
        }
        return;
    }

    let check_cancel = precision == EvalPrecision::AdaptiveEft106;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; all slice lengths checked above.
        unsafe {
            if check_cancel {
                eval_primal_law_avx2::<true>(f_z, g_z, theta, n, p, out_z);
            } else {
                eval_primal_law_avx2::<false>(f_z, g_z, theta, n, p, out_z);
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if tier >= CpuTier::Neon && CpuTier::active() >= CpuTier::Neon {
        // SAFETY: `tier >= Neon` and `CpuTier::active() >= Neon` verified; all slice lengths checked above.
        unsafe {
            if check_cancel {
                eval_primal_law_neon::<true>(f_z, g_z, theta, n, p, out_z);
            } else {
                eval_primal_law_neon::<false>(f_z, g_z, theta, n, p, out_z);
            }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = tier;

    if check_cancel {
        eval_primal_law_scalar::<true>(f_z, g_z, theta, n, p, out_z);
    } else {
        eval_primal_law_scalar::<false>(f_z, g_z, theta, n, p, out_z);
    }
}

fn eval_primal_law_scalar<const CHECK_CANCEL: bool>(
    f_z: &[f64],
    g_z: &[f64],
    theta: &[f64],
    n: usize,
    p: usize,
    out_z: &mut [f64],
) {
    for i in 0..n {
        let row = &f_z[i * p..(i + 1) * p];
        let mut dot = 0.0f64;
        let mut abs_sum = 0.0f64;
        for j in 0..p {
            let a = row[j];
            let t = theta[j];
            dot = fmadd(a, t, dot);
            if CHECK_CANCEL {
                abs_sum = fmadd(a.abs(), t.abs(), abs_sum);
            }
        }
        let g_i = g_z[i];
        let z_i = g_i + dot;
        if CHECK_CANCEL && g_i.abs() + abs_sum > PRIMAL_CANCEL_FACTOR * z_i.abs() {
            out_z[i] = eft_affine_eval(g_i, row, theta);
        } else {
            out_z[i] = z_i;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_pd(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd(v, 1);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline]
unsafe fn scalar_fma_x86(a: f64, b: f64, c: f64) -> f64 {
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_primal_law_avx2<const CHECK_CANCEL: bool>(
    f_z: &[f64],
    g_z: &[f64],
    theta: &[f64],
    n: usize,
    p: usize,
    out_z: &mut [f64],
) {
    let f_ptr = f_z.as_ptr();
    let g_ptr = g_z.as_ptr();
    let th_ptr = theta.as_ptr();
    let out_ptr = out_z.as_mut_ptr();
    let v_zero = _mm256_setzero_pd();
    let v_sign = _mm256_set1_pd(-0.0);

    for i in 0..n {
        let row_ptr = f_ptr.add(i * p);
        let mut j = 0usize;
        let (mut dot, mut abs_sum) = if p >= 4 {
            let mut v_dot = v_zero;
            let mut v_abs = v_zero;
            while j + 4 <= p {
                let va = _mm256_loadu_pd(row_ptr.add(j));
                let vt = _mm256_loadu_pd(th_ptr.add(j));
                v_dot = _mm256_fmadd_pd(va, vt, v_dot);
                if CHECK_CANCEL {
                    let vaa = _mm256_andnot_pd(v_sign, va);
                    let vat = _mm256_andnot_pd(v_sign, vt);
                    v_abs = _mm256_fmadd_pd(vaa, vat, v_abs);
                }
                j += 4;
            }
            (
                hsum256_pd(v_dot),
                if CHECK_CANCEL { hsum256_pd(v_abs) } else { 0.0 },
            )
        } else {
            (0.0, 0.0)
        };

        while j < p {
            let a = *row_ptr.add(j);
            let t = *th_ptr.add(j);
            dot = scalar_fma_x86(a, t, dot);
            if CHECK_CANCEL {
                abs_sum = scalar_fma_x86(a.abs(), t.abs(), abs_sum);
            }
            j += 1;
        }

        let g_i = *g_ptr.add(i);
        let z_i = g_i + dot;
        if CHECK_CANCEL && g_i.abs() + abs_sum > PRIMAL_CANCEL_FACTOR * z_i.abs() {
            *out_ptr.add(i) = eft_affine_eval(g_i, &f_z[i * p..(i + 1) * p], theta);
        } else {
            *out_ptr.add(i) = z_i;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_primal_law_neon<const CHECK_CANCEL: bool>(
    f_z: &[f64],
    g_z: &[f64],
    theta: &[f64],
    n: usize,
    p: usize,
    out_z: &mut [f64],
) {
    let f_ptr = f_z.as_ptr();
    let g_ptr = g_z.as_ptr();
    let th_ptr = theta.as_ptr();
    let out_ptr = out_z.as_mut_ptr();
    let v_zero = vdupq_n_f64(0.0);

    for i in 0..n {
        let row_ptr = f_ptr.add(i * p);
        let mut j = 0usize;
        let (mut dot, mut abs_sum) = if p >= 2 {
            let mut v_dot = v_zero;
            let mut v_abs = v_zero;
            while j + 2 <= p {
                let va = vld1q_f64(row_ptr.add(j));
                let vt = vld1q_f64(th_ptr.add(j));
                v_dot = vfmaq_f64(v_dot, va, vt);
                if CHECK_CANCEL {
                    v_abs = vfmaq_f64(v_abs, vabsq_f64(va), vabsq_f64(vt));
                }
                j += 2;
            }
            (
                vgetq_lane_f64(v_dot, 0) + vgetq_lane_f64(v_dot, 1),
                if CHECK_CANCEL {
                    vgetq_lane_f64(v_abs, 0) + vgetq_lane_f64(v_abs, 1)
                } else {
                    0.0
                },
            )
        } else {
            (0.0, 0.0)
        };

        while j < p {
            let a = *row_ptr.add(j);
            let t = *th_ptr.add(j);
            dot = fmadd(a, t, dot);
            if CHECK_CANCEL {
                abs_sum = fmadd(a.abs(), t.abs(), abs_sum);
            }
            j += 1;
        }

        let g_i = *g_ptr.add(i);
        let z_i = g_i + dot;
        if CHECK_CANCEL && g_i.abs() + abs_sum > PRIMAL_CANCEL_FACTOR * z_i.abs() {
            *out_ptr.add(i) = eft_affine_eval(g_i, &f_z[i * p..(i + 1) * p], theta);
        } else {
            *out_ptr.add(i) = z_i;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 4-Wide SoA Apollonius Signed Chebyshev-Ball Distance Leaf Scanner
// ---------------------------------------------------------------------------

/// Scalar best-so-far accumulator for Apollonius signed Chebyshev-ball distance
/// `argmin_i (||theta_norm - c_i||_2 - r_i)`.
pub(crate) struct ApolloniusScanState {
    pub best_dist: f64,
    pub best_idx: Option<usize>,
}

impl ApolloniusScanState {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            best_dist: f64::INFINITY,
            best_idx: None,
        }
    }

    #[inline]
    pub(crate) fn consider(&mut self, region_idx: usize, ap_dist: f64) {
        if ap_dist < self.best_dist
            || (ap_dist == self.best_dist && self.best_idx.is_none_or(|b| region_idx < b))
        {
            self.best_dist = ap_dist;
            self.best_idx = Some(region_idx);
        }
    }
}

/// Scan one leaf of 4-wide SoA normalized Chebyshev centers + radii for minimum Apollonius
/// signed ball distance `||theta_norm - c_i||_2 - r_i` with pre-`unsafe` slice bounds validation.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn scan_leaf_apollonius_soa(
    centers_soa: &[f64],
    radii_soa: &[f64],
    kd_order: &[usize],
    leaf_start: usize,
    leaf_end: usize,
    blk_start: usize,
    theta_norm: &[f64],
    state: &mut ApolloniusScanState,
    tier: CpuTier,
) {
    assert!(
        leaf_start <= leaf_end && leaf_end <= kd_order.len(),
        "apollonius leaf range [{leaf_start}, {leaf_end}) out of bounds (len={})",
        kd_order.len()
    );
    let count = leaf_end - leaf_start;
    if count == 0 {
        return;
    }
    let p = theta_norm.len();
    let n_blocks = count.div_ceil(4);
    let end_blk = blk_start
        .checked_add(n_blocks)
        .expect("apollonius SoA block index overflow");
    let req_r = end_blk
        .checked_mul(4)
        .expect("apollonius SoA radii length overflow");
    let req_c = req_r
        .checked_mul(p)
        .expect("apollonius SoA centers length overflow");
    assert!(
        centers_soa.len() >= req_c && radii_soa.len() >= req_r,
        "apollonius SoA slice too short (centers={} < {req_c} or radii={} < {req_r})",
        centers_soa.len(),
        radii_soa.len()
    );

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; all slice bounds asserted above.
        unsafe {
            scan_leaf_apollonius_avx2(
                centers_soa,
                radii_soa,
                kd_order,
                leaf_start,
                leaf_end,
                blk_start,
                theta_norm,
                state,
            );
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if tier >= CpuTier::Neon && CpuTier::active() >= CpuTier::Neon {
        // SAFETY: `tier >= Neon` and `CpuTier::active() >= Neon` verified; all slice bounds asserted above.
        unsafe {
            scan_leaf_apollonius_neon(
                centers_soa,
                radii_soa,
                kd_order,
                leaf_start,
                leaf_end,
                blk_start,
                theta_norm,
                state,
            );
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = tier;

    scan_leaf_apollonius_scalar(
        centers_soa,
        radii_soa,
        kd_order,
        leaf_start,
        leaf_end,
        blk_start,
        theta_norm,
        state,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scan_leaf_apollonius_scalar(
    centers_soa: &[f64],
    radii_soa: &[f64],
    kd_order: &[usize],
    leaf_start: usize,
    leaf_end: usize,
    blk_start: usize,
    theta_norm: &[f64],
    state: &mut ApolloniusScanState,
) {
    let p = theta_norm.len();
    let mut pos = leaf_start;
    let mut blk = blk_start;
    while pos < leaf_end {
        let valid = (leaf_end - pos).min(4);
        let blk_base = blk * p * 4;
        let rad_base = blk * 4;
        let mut d2 = [0.0f64; 4];
        for (j, &tj) in theta_norm.iter().enumerate() {
            let col = blk_base + j * 4;
            for lane in 0..4 {
                let diff = tj - centers_soa[col + lane];
                d2[lane] = fmadd(diff, diff, d2[lane]);
            }
        }
        for lane in 0..valid {
            let ap = d2[lane].sqrt() - radii_soa[rad_base + lane];
            if ap <= state.best_dist {
                state.consider(kd_order[pos + lane], ap);
            }
        }
        pos += 4;
        blk += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_leaf_apollonius_avx2(
    centers_soa: &[f64],
    radii_soa: &[f64],
    kd_order: &[usize],
    leaf_start: usize,
    leaf_end: usize,
    blk_start: usize,
    theta_norm: &[f64],
    state: &mut ApolloniusScanState,
) {
    let p = theta_norm.len();
    let c_ptr = centers_soa.as_ptr();
    let r_ptr = radii_soa.as_ptr();
    let t_ptr = theta_norm.as_ptr();
    let v_zero = _mm256_setzero_pd();
    let mut v_best = _mm256_set1_pd(state.best_dist);
    let mut ap_buf = [0.0f64; 4];

    let mut pos = leaf_start;
    let mut blk = blk_start;
    while pos < leaf_end {
        let valid = (leaf_end - pos).min(4);
        let valid_mask = ((1u32 << valid) - 1) as u8;
        let blk_ptr = c_ptr.add(blk * p * 4);

        let mut v_d2 = v_zero;
        for j in 0..p {
            let vt = _mm256_set1_pd(*t_ptr.add(j));
            let vc = _mm256_loadu_pd(blk_ptr.add(j * 4));
            let vdiff = _mm256_sub_pd(vt, vc);
            v_d2 = _mm256_fmadd_pd(vdiff, vdiff, v_d2);
        }
        let v_rad = _mm256_loadu_pd(r_ptr.add(blk * 4));
        let v_ap = _mm256_sub_pd(_mm256_sqrt_pd(v_d2), v_rad);
        let mask = (_mm256_movemask_pd(_mm256_cmp_pd(v_ap, v_best, _CMP_LE_OQ)) as u8) & valid_mask;
        if mask != 0 {
            _mm256_storeu_pd(ap_buf.as_mut_ptr(), v_ap);
            for (lane, &ap) in ap_buf.iter().enumerate().take(valid) {
                state.consider(kd_order[pos + lane], ap);
            }
            v_best = _mm256_set1_pd(state.best_dist);
        }
        pos += 4;
        blk += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_leaf_apollonius_neon(
    centers_soa: &[f64],
    radii_soa: &[f64],
    kd_order: &[usize],
    leaf_start: usize,
    leaf_end: usize,
    blk_start: usize,
    theta_norm: &[f64],
    state: &mut ApolloniusScanState,
) {
    let p = theta_norm.len();
    let c_ptr = centers_soa.as_ptr();
    let r_ptr = radii_soa.as_ptr();
    let t_ptr = theta_norm.as_ptr();
    let v_zero = vdupq_n_f64(0.0);
    let mut v_best = vdupq_n_f64(state.best_dist);
    let mut ap_buf = [0.0f64; 4];

    let mut pos = leaf_start;
    let mut blk = blk_start;
    while pos < leaf_end {
        let valid = (leaf_end - pos).min(4);
        let valid_mask = ((1u32 << valid) - 1) as u8;
        let blk_ptr = c_ptr.add(blk * p * 4);

        let mut v_d0 = v_zero;
        let mut v_d1 = v_zero;
        for j in 0..p {
            let vt = vdupq_n_f64(*t_ptr.add(j));
            let col = blk_ptr.add(j * 4);
            let diff0 = vsubq_f64(vt, vld1q_f64(col));
            let diff1 = vsubq_f64(vt, vld1q_f64(col.add(2)));
            v_d0 = vfmaq_f64(v_d0, diff0, diff0);
            v_d1 = vfmaq_f64(v_d1, diff1, diff1);
        }
        let v_ap0 = vsubq_f64(vsqrtq_f64(v_d0), vld1q_f64(r_ptr.add(blk * 4)));
        let v_ap1 = vsubq_f64(vsqrtq_f64(v_d1), vld1q_f64(r_ptr.add(blk * 4 + 2)));
        let m0 = vcleq_f64(v_ap0, v_best);
        let m1 = vcleq_f64(v_ap1, v_best);
        let mask = (((vgetq_lane_u64(m0, 0) & 1) as u8)
            | (((vgetq_lane_u64(m0, 1) & 1) as u8) << 1)
            | (((vgetq_lane_u64(m1, 0) & 1) as u8) << 2)
            | (((vgetq_lane_u64(m1, 1) & 1) as u8) << 3))
            & valid_mask;
        if mask != 0 {
            vst1q_f64(ap_buf.as_mut_ptr(), v_ap0);
            vst1q_f64(ap_buf.as_mut_ptr().add(2), v_ap1);
            for (lane, &ap) in ap_buf.iter().enumerate().take(valid) {
                state.consider(kd_order[pos + lane], ap);
            }
            v_best = vdupq_n_f64(state.best_dist);
        }
        pos += 4;
        blk += 1;
    }
}
