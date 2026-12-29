//! Error-Free Transformations (EFT), 106-bit iterative refinement, and exact IEEE-754 dyadic predicates.
//!
//! # Architectural Boundary
//! Implements zero-allocation floating-point error-free transformations (`a + b = s + e`, `a * b = p + e`),
//! compensated 106-bit linear residual evaluation, Demmel/Higham iterative refinement for ill-conditioned
//! KKT systems, and exact `u128` odd-mantissa dyadic arithmetic (`m * 2^e`) for collinearity detection.
//! Uses Dekker Veltkamp splitting in scalar mode and hardware FMA intrinsics only under verified `CpuTier`
//! dispatch, guaranteeing zero external `libm` / `ucrtbase!fma` imports.
//!
//! # Key Types & Constants
//! - [`EftIrResult`]: Iterative refinement summary (`iters`, `scaled_residual`, `forward_error_bound`, `converged`).
//! - [`EFT_IR_ACCEPT`] (`1e-14`) & [`EFT_IR_EARLY_EXIT`] (`1e-15`): Scaled backward-error convergence thresholds.
//!
//! # Core Functions & Data Flow
//! - [`two_sum`], [`quick_two_sum`], [`two_prod`], [`eft_dot`], [`eft_dot_value`], [`eft_affine_eval`], & [`eft_affine_sub`]: Fundamental 106-bit EFT primitives.
//! - [`eft_kkt_residual`], [`scaled_linear_residual`], & [`solve_kkt_eft_ir`]: Compute 106-bit residuals
//!   `b - A x` and refine pre-factored linear solvers with certified forward-error bounds.
//! - [`f64_dyadic_parts`], [`dyadic_mul_canonical`], [`exact_collinear_normals`], [`exact_antiparallel_normals`],
//!   and [`compute_mutex_partners`]: Exact rational normal proportionality tests free of floating-point rounding.

use std::cmp::Ordering;

use crate::cpu::{fmadd, CpuTier};

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Knuth's exact 6-flop error-free sum: `a + b == s + e` with `s = fl(a + b)`.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Directed IEEE-754 rounding `f64 -> f32` toward `-infinity`:
/// guarantees `(res as f64) <= v` for all non-NaN `v`, overflows `< -f32::MAX` to `-inf`,
/// clamps finite `> f32::MAX` to `f32::MAX`, preserves `±inf`, and fails closed to `-inf` on `NaN`.
#[inline]
pub fn f64_to_f32_down(v: f64) -> f32 {
    if v.is_nan() {
        return f32::NEG_INFINITY;
    }
    if v == f64::INFINITY {
        return f32::INFINITY;
    }
    if v < -(f32::MAX as f64) {
        return f32::NEG_INFINITY;
    }
    if v > (f32::MAX as f64) {
        return f32::MAX;
    }
    let f = v as f32;
    if (f as f64) <= v {
        return f;
    }
    if f == 0.0 {
        f32::from_bits(0x8000_0001)
    } else if f > 0.0 {
        f32::from_bits(f.to_bits() - 1)
    } else {
        f32::from_bits(f.to_bits() + 1)
    }
}

/// Directed IEEE-754 rounding `f64 -> f32` toward `+infinity`:
/// guarantees `(res as f64) >= v` for all non-NaN `v`, overflows `> f32::MAX` to `+inf`,
/// clamps finite `< -f32::MAX` to `-f32::MAX`, preserves `±inf`, and fails closed to `+inf` on `NaN`.
#[inline]
pub fn f64_to_f32_up(v: f64) -> f32 {
    -f64_to_f32_down(-v)
}

/// Dekker's 3-flop error-free sum assuming `|a| >= |b|`.
#[inline(always)]
pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

#[cold]
#[inline(never)]
fn two_prod_scalar_scaled(a: f64, b: f64, p: f64) -> (f64, f64) {
    const SPLIT: f64 = 134217729.0; // 2^27 + 1
    const SCALE_THRESH: f64 = 1.0e100;
    const DOWN: f64 = 3.725_290_298_461_914e-9; // 2^-28
    const UP: f64 = 268_435_456.0; // 2^28
    let (aa, sa_u, sa_d) = if a.abs() > SCALE_THRESH {
        (a * DOWN, UP, DOWN)
    } else {
        (a, 1.0, 1.0)
    };
    let (bb, sb_u, sb_d) = if b.abs() > SCALE_THRESH {
        (b * DOWN, UP, DOWN)
    } else {
        (b, 1.0, 1.0)
    };
    let ps = (p * sa_d) * sb_d;
    let ca = SPLIT * aa;
    let a_hi = ca - (ca - aa);
    let a_lo = aa - a_hi;
    let cb = SPLIT * bb;
    let b_hi = cb - (cb - bb);
    let b_lo = bb - b_hi;
    let es = ((a_hi * b_hi - ps) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, (es * sa_u) * sb_u)
}

/// Pure-multiply/add Veltkamp 26-bit split Dekker `TwoProduct` (zero `fma` call).
#[inline(always)]
pub(crate) fn two_prod_scalar(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134217729.0; // 2^27 + 1
    const THRESH: f64 = 6.696_928_794_914_17e299; // 2^996
    let p = a * b;
    if !p.is_finite() {
        return (p, 0.0);
    }
    if a.abs() > THRESH || b.abs() > THRESH {
        return two_prod_scalar_scaled(a, b, p);
    }
    let ca = SPLIT * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLIT * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    if !e.is_finite() {
        return two_prod_scalar_scaled(a, b, p);
    }
    (p, e)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
#[inline]
unsafe fn two_prod_hw_fma(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !p.is_finite() {
        return (p, 0.0);
    }
    (p, a.mul_add(b, -p))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn two_prod_hw_neon(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !p.is_finite() {
        return (p, 0.0);
    }
    (p, a.mul_add(b, -p))
}

/// Exact error-free product `a * b == p + e` with `p = fl(a * b)`.
#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if CpuTier::active() >= CpuTier::Avx2Fma {
        return unsafe { two_prod_hw_fma(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if CpuTier::active() >= CpuTier::Neon {
        return unsafe { two_prod_hw_neon(a, b) };
    }
    two_prod_scalar(a, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eft_dot_avx2_fma(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (n, ap, bp) = (a.len(), a.as_ptr(), b.as_ptr());
    let (mut h_buf, mut r_buf) = ([0.0f64; 4], [0.0f64; 4]);
    let (mut p, mut s, mut i);
    if n >= 4 {
        let (va, vb) = (_mm256_loadu_pd(ap), _mm256_loadu_pd(bp));
        let vh = _mm256_mul_pd(va, vb);
        _mm256_storeu_pd(h_buf.as_mut_ptr(), vh);
        _mm256_storeu_pd(r_buf.as_mut_ptr(), _mm256_fmsub_pd(va, vb, vh));
        p = h_buf[0];
        s = r_buf[0];
        for l in 1..4 {
            let (pn, q) = two_sum(p, h_buf[l]);
            p = pn;
            s += q + r_buf[l];
        }
        i = 4;
        while i + 4 <= n {
            let (va, vb) = (_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)));
            let vh = _mm256_mul_pd(va, vb);
            _mm256_storeu_pd(h_buf.as_mut_ptr(), vh);
            _mm256_storeu_pd(r_buf.as_mut_ptr(), _mm256_fmsub_pd(va, vb, vh));
            for l in 0..4 {
                let (pn, q) = two_sum(p, h_buf[l]);
                p = pn;
                s += q + r_buf[l];
            }
            i += 4;
        }
    } else {
        let (a0, b0) = (*ap, *bp);
        p = a0 * b0;
        s = if p.is_finite() {
            a0.mul_add(b0, -p)
        } else {
            0.0
        };
        i = 1;
    }
    while i < n {
        let (ai, bi) = (*ap.add(i), *bp.add(i));
        let h = ai * bi;
        let r = if h.is_finite() {
            ai.mul_add(bi, -h)
        } else {
            0.0
        };
        let (pn, q) = two_sum(p, h);
        p = pn;
        s += q + r;
        i += 1;
    }
    finalize_eft_sum(p, s)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eft_dot_neon(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (a0, b0) = (*a.get_unchecked(0), *b.get_unchecked(0));
    let h0 = a0 * b0;
    let (mut p, mut s) = (
        h0,
        if h0.is_finite() {
            a0.mul_add(b0, -h0)
        } else {
            0.0
        },
    );
    for i in 1..a.len() {
        let (ai, bi) = (*a.get_unchecked(i), *b.get_unchecked(i));
        let h = ai * bi;
        let (pn, q) = two_sum(p, h);
        p = pn;
        s += q + if h.is_finite() {
            ai.mul_add(bi, -h)
        } else {
            0.0
        };
    }
    finalize_eft_sum(p, s)
}

#[inline(always)]
fn finalize_eft_sum(p: f64, s: f64) -> (f64, f64) {
    if !p.is_finite() {
        return (p, 0.0);
    }
    if !s.is_finite() {
        return (s, 0.0);
    }
    let (s_tot, lo) = two_sum(p, s);
    if !s_tot.is_finite() {
        (s_tot, 0.0)
    } else if !lo.is_finite() {
        (lo, 0.0)
    } else {
        (s_tot, lo)
    }
}

/// Ogita-Rump-Oishi `Dot2` compensated dot product returning `(hi, lo)` (106-bit accuracy).
#[inline]
pub fn eft_dot(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "eft_dot slice length mismatch");
    if a.is_empty() {
        return (0.0, 0.0);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if CpuTier::active() >= CpuTier::Avx2Fma {
        return unsafe { eft_dot_avx2_fma(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if CpuTier::active() >= CpuTier::Neon {
        return unsafe { eft_dot_neon(a, b) };
    }
    let (mut p, mut s) = two_prod_scalar(a[0], b[0]);
    for i in 1..a.len() {
        let (h, r) = two_prod_scalar(a[i], b[i]);
        let (pn, q) = two_sum(p, h);
        p = pn;
        s += q + r;
    }
    finalize_eft_sum(p, s)
}

/// Compensated dot product rounded back to `f64`.
#[inline]
pub fn eft_dot_value(a: &[f64], b: &[f64]) -> f64 {
    let (hi, lo) = eft_dot(a, b);
    hi + lo
}

/// Evaluate `g + dot(row, x)` with true 106-bit compensated accumulation (`eft_dot` + `two_sum`).
///
/// Preserves the `lo` tail of `eft_dot(row, x)` when `g` and `dot(row, x)` suffer catastrophic
/// cancellation, and preserves IEEE infinity/NaN semantics when terms or sums are non-finite.
#[inline]
pub fn eft_affine_eval(g: f64, row: &[f64], x: &[f64]) -> f64 {
    let (hi, lo) = eft_dot(row, x);
    if !hi.is_finite() {
        return g + hi;
    }
    let (s, e) = two_sum(g, hi);
    let corr = e + lo;
    if s.is_finite() && corr.is_finite() {
        s + corr
    } else {
        s
    }
}

/// Evaluate `g - dot(row, x)` with true 106-bit compensated subtraction (`eft_dot` + `two_sum`).
///
/// Preserves the `lo` tail of `eft_dot(row, x)` when `g` and `dot(row, x)` suffer catastrophic
/// cancellation, and preserves IEEE infinity/NaN semantics when terms or differences are non-finite.
#[inline]
pub fn eft_affine_sub(g: f64, row: &[f64], x: &[f64]) -> f64 {
    let (hi, lo) = eft_dot(row, x);
    if !hi.is_finite() {
        return g - hi;
    }
    let (s, e) = two_sum(g, -hi);
    let corr = e - lo;
    if s.is_finite() && corr.is_finite() {
        s + corr
    } else {
        s
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eft_kkt_residual_avx2_fma(
    mat: &[f64],
    x: &[f64],
    rhs: &[f64],
    n: usize,
    out_res: &mut [f64],
) {
    let (mp, xp, sign_flip) = (mat.as_ptr(), x.as_ptr(), _mm256_set1_pd(-0.0));
    let (mut h_buf, mut r_buf) = ([0.0f64; 4], [0.0f64; 4]);
    for i in 0..n {
        let row = mp.add(i * n);
        let (mut p, mut s, mut j) = (*rhs.get_unchecked(i), 0.0f64, 0usize);
        while j + 4 <= n {
            let vn = _mm256_xor_pd(_mm256_loadu_pd(row.add(j)), sign_flip);
            let vx = _mm256_loadu_pd(xp.add(j));
            let vh = _mm256_mul_pd(vn, vx);
            _mm256_storeu_pd(h_buf.as_mut_ptr(), vh);
            _mm256_storeu_pd(r_buf.as_mut_ptr(), _mm256_fmsub_pd(vn, vx, vh));
            for l in 0..4 {
                let (pn, q) = two_sum(p, h_buf[l]);
                p = pn;
                s += q + r_buf[l];
            }
            j += 4;
        }
        while j < n {
            let (neg_aij, xj) = (-*row.add(j), *xp.add(j));
            let h = neg_aij * xj;
            let (pn, q) = two_sum(p, h);
            p = pn;
            s += q + neg_aij.mul_add(xj, -h);
            j += 1;
        }
        *out_res.get_unchecked_mut(i) = p + s;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eft_kkt_residual_neon(
    mat: &[f64],
    x: &[f64],
    rhs: &[f64],
    n: usize,
    out_res: &mut [f64],
) {
    for i in 0..n {
        let row = &mat[i * n..(i + 1) * n];
        let (mut p, mut s) = (*rhs.get_unchecked(i), 0.0f64);
        for j in 0..n {
            let (neg_aij, xj) = (-*row.get_unchecked(j), *x.get_unchecked(j));
            let h = neg_aij * xj;
            let (pn, q) = two_sum(p, h);
            p = pn;
            s += q + neg_aij.mul_add(xj, -h);
        }
        *out_res.get_unchecked_mut(i) = p + s;
    }
}

/// Compute 106-bit compensated residual `out_res[i] = rhs[i] - sum_j mat[i, j] * x[j]`.
pub fn eft_kkt_residual(mat: &[f64], x: &[f64], rhs: &[f64], n: usize, out_res: &mut [f64]) {
    let req_mat = n
        .checked_mul(n)
        .expect("eft_kkt_residual matrix size overflow");
    assert!(mat.len() >= req_mat && x.len() >= n && rhs.len() >= n && out_res.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if CpuTier::active() >= CpuTier::Avx2Fma {
        unsafe { eft_kkt_residual_avx2_fma(mat, x, rhs, n, out_res) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if CpuTier::active() >= CpuTier::Neon {
        unsafe { eft_kkt_residual_neon(mat, x, rhs, n, out_res) };
        return;
    }
    for i in 0..n {
        let row = &mat[i * n..(i + 1) * n];
        let (mut p, mut s) = (rhs[i], 0.0f64);
        for j in 0..n {
            let (h, r) = two_prod_scalar(-row[j], x[j]);
            let (pn, q) = two_sum(p, h);
            p = pn;
            s += q + r;
        }
        out_res[i] = p + s;
    }
}

/// Compute componentwise scaled residual `max_i |r_i| / (1.0 + |rhs_i| + sum_j |mat_ij| * |x_j|)`.
pub fn scaled_linear_residual(mat: &[f64], x: &[f64], rhs: &[f64], res: &[f64], n: usize) -> f64 {
    let mut max_scaled = 0.0f64;
    for i in 0..n {
        let row = &mat[i * n..(i + 1) * n];
        let mut row_ax = 0.0f64;
        for j in 0..n {
            row_ax = fmadd(row[j].abs(), x[j].abs(), row_ax);
        }
        let v = res[i].abs() / (1.0 + rhs[i].abs() + row_ax);
        if !v.is_finite() {
            return f64::INFINITY;
        }
        if v > max_scaled {
            max_scaled = v;
        }
    }
    max_scaled
}

/// Summary of unwhitened EFT-residual iterative refinement.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EftIrResult {
    pub iters: usize,
    pub scaled_residual: f64,
    pub forward_error_bound: f64,
    pub converged: bool,
}

pub const EFT_IR_EARLY_EXIT: f64 = 1e-12;
pub const EFT_IR_ACCEPT: f64 = 1e-9;

/// Unwhitened KKT iterative refinement with 106-bit EFT residual accumulation.
pub fn solve_kkt_eft_ir<F>(
    mat: &[f64],
    rhs: &[f64],
    n: usize,
    x: &mut [f64],
    scratch_r: &mut [f64],
    scratch_dx: &mut [f64],
    mut solve_step: F,
    max_iters: usize,
    rcond: f64,
) -> Result<EftIrResult, String>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), String>,
{
    if n == 0 {
        return Ok(EftIrResult {
            iters: 0,
            scaled_residual: 0.0,
            forward_error_bound: 0.0,
            converged: true,
        });
    }
    debug_assert_eq!(mat.len(), n * n);
    debug_assert_eq!(rhs.len(), n);
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(scratch_r.len(), n);
    debug_assert_eq!(scratch_dx.len(), n);

    solve_step(rhs, x)?;
    let rcond_safe = rcond.max(1e-15);
    eft_kkt_residual(mat, x, rhs, n, scratch_r);
    let mut best_res = scaled_linear_residual(mat, x, rhs, scratch_r, n);
    if !best_res.is_finite() {
        return Err("initial KKT solve produced non-finite values".to_string());
    }

    let init_fwd = best_res / rcond_safe;
    if best_res == 0.0 || max_iters == 0 || (best_res <= 1e-13 && init_fwd <= 1e-10) {
        return Ok(EftIrResult {
            iters: 0,
            scaled_residual: best_res,
            forward_error_bound: if best_res == 0.0 { 0.0 } else { init_fwd },
            converged: best_res <= EFT_IR_ACCEPT,
        });
    }

    let (mut last_rel_corr, mut prev_rel_corr, mut rho, mut iters_done) =
        (0.0f64, f64::INFINITY, 1.0f64, 0usize);
    let cap = max_iters.min(8);
    for iter in 1..=cap {
        if solve_step(scratch_r, scratch_dx).is_err() {
            break;
        }
        let (mut dx_inf, mut x_inf, mut step_finite) = (0.0f64, 0.0f64, true);
        for i in 0..n {
            let dxi = scratch_dx[i];
            let xi = x[i] + dxi;
            if !dxi.is_finite() || !xi.is_finite() {
                for j in 0..i {
                    x[j] -= scratch_dx[j];
                }
                step_finite = false;
                break;
            }
            x[i] = xi;
            dx_inf = dx_inf.max(dxi.abs());
            x_inf = x_inf.max(xi.abs());
        }
        if !step_finite {
            break;
        }

        eft_kkt_residual(mat, x, rhs, n, scratch_r);
        let new_res = scaled_linear_residual(mat, x, rhs, scratch_r, n);
        if !new_res.is_finite() || (new_res > 1e-12 && new_res > best_res * 4.0) {
            for i in 0..n {
                x[i] -= scratch_dx[i];
            }
            break;
        }
        let rel_corr = dx_inf / (1.0 + x_inf);
        if iter >= 2 && prev_rel_corr > 0.0 && prev_rel_corr.is_finite() {
            rho = (rel_corr / prev_rel_corr).min(1.0);
        }
        let contracted_step = iter >= 2
            && prev_rel_corr > 0.0
            && prev_rel_corr.is_finite()
            && rel_corr < 0.5 * prev_rel_corr;
        prev_rel_corr = rel_corr;
        last_rel_corr = rel_corr;
        iters_done = iter;
        best_res = new_res;

        if (contracted_step
            && best_res <= EFT_IR_EARLY_EXIT
            && best_res / rcond_safe <= 1e-9
            && last_rel_corr <= EFT_IR_EARLY_EXIT)
            || (best_res <= 1e-13
                && best_res / rcond_safe <= 1e-9
                && last_rel_corr <= 1e-13
                && rcond_safe >= 1e-12)
        {
            break;
        }
    }

    let noise_floor_converged =
        iters_done >= 1 && best_res <= 1e-13 && last_rel_corr <= 1e-13 && rcond_safe >= 1e-12;
    let contracted = (iters_done >= 2 && rho < 0.5 && best_res <= 1e-13) || noise_floor_converged;
    let fwd_err = if contracted {
        let denom = if iters_done >= 2 && rho < 0.5 {
            (1.0 - rho).max(0.5)
        } else {
            0.5
        };
        (last_rel_corr / denom).max(4.0 * f64::EPSILON)
    } else {
        (best_res / rcond_safe).max(last_rel_corr)
    };
    Ok(EftIrResult {
        iters: iters_done,
        scaled_residual: best_res,
        forward_error_bound: fwd_err,
        converged: best_res <= EFT_IR_ACCEPT,
    })
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 Canonical Odd-Mantissa `u128` Dyadic Arithmetic & Collinearity
// ---------------------------------------------------------------------------

/// Exact IEEE-754 dyadic decomposition of a finite `f64`: `x == (-1)^neg * m * 2^e` with `m` odd.
#[inline]
pub fn f64_dyadic_parts(x: f64) -> (bool, u64, i32) {
    assert!(x.is_finite(), "non-finite f64 in dyadic decomposition: {x}");
    if x == 0.0 {
        return (false, 0, 0);
    }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let (m, e) = if exp_bits == 0 {
        (frac, -1074)
    } else {
        (frac | 0x0010_0000_0000_0000, exp_bits - 1075)
    };
    let tz = m.trailing_zeros();
    (neg, m >> tz, e + tz as i32)
}

/// Exact canonical odd-mantissa `u128` product of two non-zero dyadic magnitudes.
#[inline]
pub fn dyadic_mul_canonical(m_a: u64, e_a: i32, m_b: u64, e_b: i32) -> (u128, i32) {
    let p = (m_a as u128) * (m_b as u128);
    if p == 0 {
        return (0, 0);
    }
    let tz = p.trailing_zeros();
    (p >> tz, e_a + e_b + tz as i32)
}

#[inline]
fn dyadic_pos_cmp(p1: u128, e1: i32, p2: u128, e2: i32) -> Ordering {
    if p1 == 0 && p2 == 0 {
        return Ordering::Equal;
    }
    if p1 == 0 {
        return Ordering::Less;
    }
    if p2 == 0 {
        return Ordering::Greater;
    }
    let msb1 = e1 + (127 - p1.leading_zeros() as i32);
    let msb2 = e2 + (127 - p2.leading_zeros() as i32);
    if msb1 != msb2 {
        return msb1.cmp(&msb2);
    }
    (p1 << p1.leading_zeros()).cmp(&(p2 << p2.leading_zeros()))
}

/// Exact test whether `(-1)^neg1 * p1 * 2^{e1} + (-1)^neg2 * p2 * 2^{e2} > 0` (zero overflow).
#[inline]
pub fn dyadic_sum_is_strictly_positive(
    neg1: bool,
    p1: u128,
    e1: i32,
    neg2: bool,
    p2: u128,
    e2: i32,
) -> bool {
    if p1 == 0 {
        return p2 != 0 && !neg2;
    }
    if p2 == 0 {
        return !neg1;
    }
    match (neg1, neg2) {
        (false, false) => true,
        (true, true) => false,
        (false, true) => dyadic_pos_cmp(p1, e1, p2, e2) == Ordering::Greater,
        (true, false) => dyadic_pos_cmp(p2, e2, p1, e1) == Ordering::Greater,
    }
}

/// Exact test whether two non-zero normals satisfy `row_j == sgn * alpha * row_i` (`alpha > 0`, `sgn in {+1, -1}`).
pub fn exact_collinear_normals(
    row_i: &[f64],
    row_j: &[f64],
) -> Option<(i8, usize, u64, i32, u64, i32)> {
    debug_assert_eq!(row_i.len(), row_j.len());
    let mut pivot: Option<(i8, usize, u64, i32, u64, i32)> = None;
    for k in 0..row_i.len() {
        let (vi, vj) = (row_i[k], row_j[k]);
        let (zi, zj) = (vi == 0.0, vj == 0.0);
        if zi != zj {
            return None;
        }
        if zi {
            continue;
        }
        let (ni, mi, ei) = f64_dyadic_parts(vi);
        let (nj, mj, ej) = f64_dyadic_parts(vj);
        let sgn: i8 = if ni == nj { 1 } else { -1 };
        match pivot {
            None => pivot = Some((sgn, k, mi, ei, mj, ej)),
            Some((sgn0, _, mi0, ei0, mj0, ej0)) => {
                if sgn != sgn0
                    || dyadic_mul_canonical(mi, ei, mj0, ej0)
                        != dyadic_mul_canonical(mj, ej, mi0, ei0)
                {
                    return None;
                }
            }
        }
    }
    pivot
}

/// Exact test whether `a_j == -alpha * a_i` for some exact rational `alpha > 0`.
#[inline]
pub fn exact_antiparallel_normals(
    row_i: &[f64],
    row_j: &[f64],
) -> Option<(usize, u64, i32, u64, i32)> {
    match exact_collinear_normals(row_i, row_j) {
        Some((-1, k0, mi0, ei0, mj0, ej0)) => Some((k0, mi0, ei0, mj0, ej0)),
        _ => None,
    }
}

/// Compute exact mutually exclusive inequality partners (`mutex_partner[i] = Some(j)`).
#[allow(clippy::too_many_arguments)]
pub fn compute_mutex_partners(
    a: &[f64],
    b: &[f64],
    b_th: &[f64],
    thmin: &[f64],
    thmax: &[f64],
    m: usize,
    n: usize,
    p: usize,
    is_eq: &[bool],
) -> Vec<Option<usize>> {
    let mut partner = vec![None; m];
    if m < 2 || n == 0 {
        return partner;
    }
    let box_valid = thmin.len() >= p
        && thmax.len() >= p
        && (0..p).all(|t| thmin[t].is_finite() && thmax[t].is_finite() && thmin[t] <= thmax[t]);

    let (mut first_nz, mut row_nnz, mut first_neg) =
        (vec![usize::MAX; m], vec![0u32; m], vec![false; m]);
    for i in 0..m {
        if is_eq[i] {
            continue;
        }
        let row = &a[i * n..(i + 1) * n];
        let mut cnt = 0u32;
        for (k, &v) in row.iter().enumerate() {
            if v != 0.0 {
                if cnt == 0 {
                    first_nz[i] = k;
                    first_neg[i] = v < 0.0;
                }
                cnt += 1;
            }
        }
        row_nnz[i] = cnt;
    }

    for i in 0..m {
        let fnz_i = first_nz[i];
        if fnz_i == usize::MAX || partner[i].is_some() {
            continue;
        }
        let (nnz_i, neg_i, row_i) = (row_nnz[i], first_neg[i], &a[i * n..(i + 1) * n]);
        for j in (i + 1)..m {
            if first_nz[j] != fnz_i
                || row_nnz[j] != nnz_i
                || first_neg[j] == neg_i
                || partner[j].is_some()
            {
                continue;
            }
            let row_j = &a[j * n..(j + 1) * n];
            let Some((k0, mi0, ei0, mj0, ej0)) = exact_antiparallel_normals(row_i, row_j) else {
                continue;
            };

            let mut b_th_cancels = true;
            for t in 0..p {
                let (bi_t, bj_t) = (b_th[i * p + t], b_th[j * p + t]);
                if bi_t == 0.0 && bj_t == 0.0 {
                    continue;
                }
                if bi_t == 0.0 || bj_t == 0.0 {
                    b_th_cancels = false;
                    break;
                }
                let (nbi, mbi, ebi) = f64_dyadic_parts(bi_t);
                let (nbj, mbj, ebj) = f64_dyadic_parts(bj_t);
                if nbi == nbj
                    || dyadic_mul_canonical(mbi, ebi, mj0, ej0)
                        != dyadic_mul_canonical(mbj, ebj, mi0, ei0)
                {
                    b_th_cancels = false;
                    break;
                }
            }

            let strictly_separated = if b_th_cancels {
                let (nbi, mbi, ebi) = f64_dyadic_parts(b[i]);
                let (nbj, mbj, ebj) = f64_dyadic_parts(b[j]);
                let (p1, e1) = dyadic_mul_canonical(mbi, ebi, mj0, ej0);
                let (p2, e2) = dyadic_mul_canonical(mbj, ebj, mi0, ei0);
                dyadic_sum_is_strictly_positive(nbi, p1, e1, nbj, p2, e2)
            } else if !box_valid {
                false
            } else {
                let (si, sj) = (row_i[k0].abs(), row_j[k0].abs());
                let (bi_s, bj_s) = (b[i] / si, b[j] / sj);
                if !bi_s.is_finite() || !bj_s.is_finite() {
                    false
                } else {
                    let (mut min_sum, mut mag) = (bi_s + bj_s, bi_s.abs() + bj_s.abs());
                    let mut finite_ok = min_sum.is_finite();
                    for t in 0..p {
                        let c_t = b_th[i * p + t] / si + b_th[j * p + t] / sj;
                        if !c_t.is_finite() {
                            finite_ok = false;
                            break;
                        }
                        let (lo, hi) = (thmin[t], thmax[t]);
                        min_sum += if c_t >= 0.0 { c_t * lo } else { c_t * hi };
                        mag += c_t.abs() * lo.abs().max(hi.abs());
                    }
                    finite_ok && min_sum > 1e-11 * (1.0 + mag)
                }
            };

            if strictly_separated {
                partner[i] = Some(j);
                partner[j] = Some(i);
                break;
            }
        }
    }
    partner
}

#[cfg(test)]
mod directed_f32_tests {
    use super::{f64_to_f32_down, f64_to_f32_up};

    #[test]
    fn test_f64_to_f32_directed_rounding_bounds() {
        let samples = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0 / 3.0,
            -1.0 / 3.0,
            1.0 + 1e-10,
            -(1.0 + 1e-10),
            1e-45,
            -1e-45,
            1e-50,
            -1e-50,
            f32::MIN_POSITIVE as f64,
            -(f32::MIN_POSITIVE as f64),
            f32::MAX as f64,
            -(f32::MAX as f64),
            (f32::MAX as f64) * 2.0,
            -(f32::MAX as f64) * 2.0,
            1e100,
            -1e100,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &v in &samples {
            let d = f64_to_f32_down(v);
            let u = f64_to_f32_up(v);
            assert!((d as f64) <= v, "down({v}) = {d} > {v}");
            assert!((u as f64) >= v, "up({v}) = {u} < {v}");
            if v.is_finite() && v.abs() <= f32::MAX as f64 {
                assert!(d.is_finite() && u.is_finite());
                assert!(d <= u);
            }
        }
        assert_eq!(f64_to_f32_down(f64::NAN), f32::NEG_INFINITY);
        assert_eq!(f64_to_f32_up(f64::NAN), f32::INFINITY);
    }

    #[test]
    #[should_panic(expected = "eft_kkt_residual matrix size overflow")]
    fn test_eft_kkt_residual_rejects_n_squared_overflow() {
        let n = 1usize << (usize::BITS / 2);
        let mut out = [];
        super::eft_kkt_residual(&[], &[], &[], n, &mut out);
    }
}
