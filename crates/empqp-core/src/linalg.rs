//! Dense linear algebra, equilibrated unwhitened KKT solvers, and `f64` certification primitives.
//!
//! # Architectural Boundary
//! Consolidates lower-triangular Cholesky, symmetric Jacobi eigensolvers, column-pivoted Householder QR
//! (`pivoted_qr_into`, `pivoted_qr_or_licq_into`), compact one-sided Jacobi SVD, [`RowEquilibratedKktSolver`]
//! (Ruiz equilibration + cached SVD + 106-bit EFT-IR), and re-exports [`crate::eft_cert`].
//!
//! # Key Types
//! - [`PivotedQr`] & [`JacobiSvd`]: Reusable column-pivoted Householder QR and one-sided Jacobi SVD factorizations.
//! - [`RowEquilibratedKktSolver`]: Row-equilibrated symmetric/saddle solver with 106-bit EFT iterative refinement.
//!
//! # Core Functions & Data Flow
//! - [`cholesky_lower`], [`cholesky_solve_in_place`], [`inv_l_fro2`], & [`estimate_cond2_from_chol`]:
//!   SPD Cholesky factorization, triangular solves, and Frobenius condition-number bounds.
//! - [`pivoted_qr_into`], [`pivoted_qr_or_licq_into`], [`qr_extract_q`], & [`qr_solve_ls_into`]:
//!   Rank-revealing Householder QR with early rank-deficiency abort for LICQ screening.
//! - [`jacobi_svd`], [`svd_solve_min_norm`], [`symmetric_eig_minmax`], & [`solve_unwhitened_kkt_eft_ir`]:
//!   Spectral decomposition, minimum-norm pseudoinverse solves, and refined unwhitened KKT solves.

use std::sync::OnceLock;

use crate::cpu::fmadd;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::cpu::CpuTier;
use crate::eft::{eft_dot, solve_kkt_eft_ir, two_prod, two_sum, EftIrResult};
pub use crate::eft_cert::*;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// ---------------------------------------------------------------------------
// Dense Cholesky & Triangular Solves
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn cholesky_lower_avx2(a: &[f64], n: usize, out_l: &mut [f64]) -> Result<(), usize> {
    out_l.fill(0.0);
    let lp = out_l.as_mut_ptr();
    let mut db = [0.0f64; 4];
    for i in 0..n {
        let row_i = lp.add(i * n);
        for j in 0..=i {
            let row_j = lp.add(j * n);
            let a_ij = a[i * n + j];
            let a_ji = a[j * n + i];
            let mut sum = if a_ij == a_ji {
                a_ij
            } else {
                0.5 * a_ij + 0.5 * a_ji
            };
            let (mut v0, mut v1, mut k) = (_mm256_setzero_pd(), _mm256_setzero_pd(), 0usize);
            while k + 8 <= j {
                v0 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(row_i.add(k)),
                    _mm256_loadu_pd(row_j.add(k)),
                    v0,
                );
                v1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(row_i.add(k + 4)),
                    _mm256_loadu_pd(row_j.add(k + 4)),
                    v1,
                );
                k += 8;
            }
            if k + 4 <= j {
                v0 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(row_i.add(k)),
                    _mm256_loadu_pd(row_j.add(k)),
                    v0,
                );
                k += 4;
            }
            _mm256_storeu_pd(db.as_mut_ptr(), _mm256_add_pd(v0, v1));
            sum -= (db[0] + db[1]) + (db[2] + db[3]);
            while k < j {
                sum = (-*row_i.add(k)).mul_add(*row_j.add(k), sum);
                k += 1;
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(i);
                }
                *row_i.add(i) = sum.sqrt();
            } else {
                let diag = *row_j.add(j);
                if !diag.is_finite() || diag == 0.0 {
                    return Err(j);
                }
                *row_i.add(j) = sum / diag;
            }
        }
    }
    Ok(())
}

/// Compute lower-triangular Cholesky factor `L` (`n x n` row-major) such that `L L^T = A`.
pub fn cholesky_lower(a: &[f64], n: usize, out_l: &mut [f64]) -> Result<(), usize> {
    assert_eq!(a.len(), n * n);
    assert_eq!(out_l.len(), n * n);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if n >= 8 && CpuTier::active() >= CpuTier::Avx2Fma {
        return unsafe { cholesky_lower_avx2(a, n, out_l) };
    }
    out_l.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let a_ij = a[i * n + j];
            let a_ji = a[j * n + i];
            let mut sum = if a_ij == a_ji {
                a_ij
            } else {
                0.5 * a_ij + 0.5 * a_ji
            };
            for k in 0..j {
                sum = fmadd(-out_l[i * n + k], out_l[j * n + k], sum);
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(i);
                }
                out_l[i * n + i] = sum.sqrt();
            } else {
                let diag = out_l[j * n + j];
                if !diag.is_finite() || diag == 0.0 {
                    return Err(j);
                }
                out_l[i * n + j] = sum / diag;
            }
        }
    }
    Ok(())
}

/// Solve lower-triangular `L y = rhs` in-place.
pub fn solve_lower_in_place(l: &[f64], n: usize, rhs: &mut [f64]) {
    debug_assert_eq!(l.len(), n * n);
    debug_assert_eq!(rhs.len(), n);
    for i in 0..n {
        let mut s = rhs[i];
        let row = &l[i * n..i * n + i];
        for j in 0..i {
            s = fmadd(-row[j], rhs[j], s);
        }
        rhs[i] = s / l[i * n + i];
    }
}

/// Solve upper-triangular `L^T x = rhs` in-place (given lower-triangular `L`).
pub fn solve_upper_from_lower_t_in_place(l: &[f64], n: usize, rhs: &mut [f64]) {
    debug_assert_eq!(l.len(), n * n);
    debug_assert_eq!(rhs.len(), n);
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n {
            s = fmadd(-l[j * n + i], rhs[j], s);
        }
        rhs[i] = s / l[i * n + i];
    }
}

/// Solve `L L^T x = rhs` in-place.
pub fn cholesky_solve_in_place(l: &[f64], n: usize, rhs: &mut [f64]) {
    solve_lower_in_place(l, n, rhs);
    solve_upper_from_lower_t_in_place(l, n, rhs);
}

/// Solve `L L^T out = rhs`.
pub fn cholesky_solve(l: &[f64], n: usize, rhs: &[f64], out: &mut [f64]) {
    out.copy_from_slice(rhs);
    cholesky_solve_in_place(l, n, out);
}

/// Compute exact `||L^{-1}||_F^2` via forward substitution on canonical basis vectors.
pub fn inv_l_fro2(l: &[f64], n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let mut col = vec![0.0f64; n];
    let mut fro2 = 0.0f64;
    for j in 0..n {
        col[j..n].fill(0.0);
        col[j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut s = 0.0f64;
            for k in j..i {
                s = fmadd(-l[i * n + k], col[k], s);
            }
            col[i] = s / l[i * n + i];
        }
        for &v in &col[j..n] {
            fro2 = fmadd(v, v, fro2);
        }
    }
    fro2
}

/// Overflow- and subnormal-safe Euclidean norm `||v||_2` using direct division by `max_abs`
/// (never multiplying by `1.0 / max_abs`, which overflows for subnormal magnitudes).
#[inline]
fn safe_l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &x in v {
        let ax = x.abs();
        if ax.is_nan() || ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let mut s = 0.0f64;
    for &x in v {
        let r = x / max_abs;
        s = fmadd(r, r, s);
    }
    max_abs * s.sqrt()
}

/// Estimate 2-norm condition number `cond_2(L)` from lower Cholesky factor `L`.
pub fn estimate_cond2_l(l: &[f64], n: usize) -> f64 {
    if n <= 1 {
        return 1.0;
    }
    let mut l_max = 0.0f64;
    for i in 0..n {
        for j in 0..=i {
            let av = l[i * n + j].abs();
            if av.is_nan() || av > l_max {
                l_max = av;
            }
        }
    }
    if !(l_max > 0.0) || !l_max.is_finite() {
        return f64::INFINITY;
    }
    // Scale by an exact power of two when `L` is outside `[1e-100, 1e100]` so triangular solves
    // stay well inside normal `f64` range while leaving `cond_2(L)` mathematically invariant.
    let l_scaled_buf: Vec<f64>;
    let l_work: &[f64] = if l_max < 1e-100 || l_max > 1e100 {
        let exp_bits = ((l_max.to_bits() >> 52) & 0x7ff) as i32;
        let shift = if exp_bits == 0 {
            1022
        } else {
            (1023 - exp_bits).clamp(-1022, 1022)
        };
        let scale_up = f64::from_bits(((1023 + shift) as u64) << 52);
        l_scaled_buf = l.iter().map(|&v| v * scale_up).collect();
        &l_scaled_buf
    } else {
        l
    };

    let mut v = vec![1.0 / (n as f64).sqrt(); n];
    let mut w = vec![0.0f64; n];
    let mut sigma_max = 0.0f64;
    for _ in 0..16 {
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..=i {
                s = fmadd(l_work[i * n + j], v[j], s);
            }
            w[i] = s;
        }
        let nrm = safe_l2_norm(&w);
        if !(nrm > 0.0) || !nrm.is_finite() {
            return f64::INFINITY;
        }
        sigma_max = nrm;
        for x in &mut w {
            *x /= nrm;
        }
        for j in 0..n {
            let mut s = 0.0;
            for i in j..n {
                s = fmadd(l_work[i * n + j], w[i], s);
            }
            v[j] = s;
        }
        let vnrm = safe_l2_norm(&v);
        if !(vnrm > 0.0) || !vnrm.is_finite() {
            return f64::INFINITY;
        }
        for x in &mut v {
            *x /= vnrm;
        }
    }

    let (mut min_idx, mut min_diag) = (0usize, l_work[0].abs());
    for i in 1..n {
        let d = l_work[i * n + i].abs();
        if d < min_diag {
            min_diag = d;
            min_idx = i;
        }
    }
    v.fill(1.0 / ((n as f64) * 10.0));
    v[min_idx] = 1.0;
    let v0 = safe_l2_norm(&v);
    if !(v0 > 0.0) || !v0.is_finite() {
        return f64::INFINITY;
    }
    for x in &mut v {
        *x /= v0;
    }

    let mut inv_sigma_min = 0.0f64;
    for _ in 0..16 {
        w.copy_from_slice(&v);
        solve_lower_in_place(l_work, n, &mut w);
        let nrm = safe_l2_norm(&w);
        if !(nrm > 0.0) || !nrm.is_finite() {
            return f64::INFINITY;
        }
        inv_sigma_min = nrm;
        for x in &mut w {
            *x /= nrm;
        }
        solve_upper_from_lower_t_in_place(l_work, n, &mut w);
        let wnrm = safe_l2_norm(&w);
        if !(wnrm > 0.0) || !wnrm.is_finite() {
            return f64::INFINITY;
        }
        for i in 0..n {
            v[i] = w[i] / wnrm;
        }
    }
    (sigma_max * inv_sigma_min).max(1.0)
}

/// Estimate 2-norm condition number `cond_2(H) = cond_2(L)^2` from lower Cholesky factor `L`.
pub fn estimate_cond2_from_chol(l: &[f64], n: usize) -> f64 {
    let kl = estimate_cond2_l(l, n);
    kl * kl
}

// ---------------------------------------------------------------------------
// Symmetric Jacobi Eigensolver (for PSD vs NonConvex classification)
// ---------------------------------------------------------------------------

/// Compute scaled `(min_eigenvalue_scaled, max_eigenvalue_scaled, scale_down)` of a symmetric
/// `n x n` matrix via cyclic Jacobi such that true eigenvalues equal `(min_scaled * scale_down,
/// max_scaled * scale_down)` and the scaled outputs never overflow even for `1e308 * ones(n, n)`.
pub fn symmetric_eig_minmax_scaled(a: &[f64], n: usize) -> (f64, f64, f64) {
    if n == 0 {
        return (0.0, 0.0, 1.0);
    }
    let mut m = vec![0.0f64; n * n];
    let mut max_entry = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let a_ij = a[i * n + j];
            let a_ji = a[j * n + i];
            let v = if a_ij == a_ji {
                a_ij
            } else {
                0.5 * a_ij + 0.5 * a_ji
            };
            if !v.is_finite() {
                return (f64::NAN, f64::NAN, 1.0);
            }
            m[i * n + j] = v;
            max_entry = max_entry.max(v.abs());
        }
    }
    if max_entry == 0.0 {
        return (0.0, 0.0, 1.0);
    }
    // Scale by an exact power of two so `max_i,j |m[i, j]|` lies in `[1.0, 8.0)` (zero rounding),
    // making Jacobi convergence criteria completely scale-invariant across all finite exponents.
    let exp_bits = ((max_entry.to_bits() >> 52) & 0x7ff) as i32;
    let shift = if exp_bits == 0 {
        1022
    } else {
        (1023 - exp_bits).clamp(-1022, 1022)
    };
    let scale_up = f64::from_bits(((1023 + shift) as u64) << 52);
    let scale_down = f64::from_bits(((1023 - shift) as u64) << 52);
    if shift != 0 {
        for v in &mut m {
            *v *= scale_up;
        }
    }
    for _ in 0..60 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(m[p * n + q].abs());
            }
        }
        let scale = (0..n)
            .fold(0.0f64, |acc, i| acc.max(m[i * n + i].abs()))
            .max(max_off)
            .max(1e-300);
        if max_off <= 1e-14 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1e-15 * scale {
                    continue;
                }
                let (app, aqq) = (m[p * n + p], m[q * n + q]);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..n {
                    if i != p && i != q {
                        let (mip, miq) = (m[i * n + p], m[i * n + q]);
                        let (np, nq) = (c * mip - s * miq, s * mip + c * miq);
                        m[i * n + p] = np;
                        m[p * n + i] = np;
                        m[i * n + q] = nq;
                        m[q * n + i] = nq;
                    }
                }
                m[p * n + p] = app - t * apq;
                m[q * n + q] = aqq + t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
            }
        }
    }
    let (mut min_e, mut max_e) = (m[0], m[0]);
    for i in 1..n {
        let d = m[i * n + i];
        if d < min_e {
            min_e = d;
        }
        if d > max_e {
            max_e = d;
        }
    }
    (min_e, max_e, scale_down)
}

/// Compute `(min_eigenvalue, max_eigenvalue)` of a symmetric `n x n` matrix via cyclic Jacobi.
pub fn symmetric_eig_minmax(a: &[f64], n: usize) -> (f64, f64) {
    let (min_s, max_s, scale_down) = symmetric_eig_minmax_scaled(a, n);
    (min_s * scale_down, max_s * scale_down)
}

// ---------------------------------------------------------------------------
// Column-Pivoted Householder QR (Zero-Allocation Workspace + AVX2+FMA)
// ---------------------------------------------------------------------------

/// Column-pivoted Householder QR factorization `A P = Q R`.
#[derive(Clone, Debug, Default)]
pub struct PivotedQr {
    pub m: usize,
    pub n: usize,
    /// Packed `m x n` row-major: upper triangle is `R`, strict lower triangle holds Householder `v[1..]`.
    pub qr: Vec<f64>,
    /// Householder scalars `tau[0..min(m, n)]`.
    pub tau: Vec<f64>,
    /// Column permutation `perm[j]` = original column index mapped to factorized column `j`.
    pub perm: Vec<usize>,
    pub rank: usize,
}

impl PivotedQr {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

fn pivoted_qr_sweeps_scalar(
    qr: &mut [f64],
    tau: &mut [f64],
    perm: &mut [usize],
    m: usize,
    n: usize,
    k_max: usize,
    early_licq_ratio: Option<f64>,
    halt_step: &mut usize,
) -> bool {
    let mut r00_ref = 0.0f64;
    for k in 0..k_max {
        let (mut piv_col, mut best_n2) = (k, -1.0f64);
        for j in k..n {
            let mut s = 0.0;
            for i in k..m {
                let v = qr[i * n + j];
                s = fmadd(v, v, s);
            }
            if s > best_n2 {
                best_n2 = s;
                piv_col = j;
            }
        }
        if piv_col != k {
            perm.swap(k, piv_col);
            for i in 0..m {
                qr.swap(i * n + k, i * n + piv_col);
            }
        }
        let norm = best_n2.sqrt();
        if k == 0 {
            r00_ref = norm;
            if early_licq_ratio.is_some() && (norm == 0.0 || !norm.is_finite()) {
                *halt_step = 0;
                return false;
            }
        } else if let Some(licq_r) = early_licq_ratio {
            if !norm.is_finite() || r00_ref <= 0.0 || norm < licq_r * r00_ref {
                *halt_step = k;
                return false;
            }
        }
        if norm == 0.0 || !norm.is_finite() {
            tau[k] = 0.0;
            continue;
        }

        let x0 = qr[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_norm2 = 1.0f64;
        for i in (k + 1)..m {
            let vi = qr[i * n + k] / v0;
            qr[i * n + k] = vi;
            v_norm2 = fmadd(vi, vi, v_norm2);
        }
        let beta = 2.0 / v_norm2;
        qr[k * n + k] = alpha;
        tau[k] = beta;

        for j in (k + 1)..n {
            let mut dot = qr[k * n + j];
            for i in (k + 1)..m {
                dot = fmadd(qr[i * n + k], qr[i * n + j], dot);
            }
            let scale = beta * dot;
            qr[k * n + j] -= scale;
            for i in (k + 1)..m {
                qr[i * n + j] = fmadd(-scale, qr[i * n + k], qr[i * n + j]);
            }
        }
    }
    true
}

fn pivoted_qr_inner_into(
    a: &[f64],
    m: usize,
    n: usize,
    rtol: f64,
    early_licq_ratio: Option<f64>,
    out: &mut PivotedQr,
) -> bool {
    assert_eq!(a.len(), m * n);
    if early_licq_ratio.is_some() && m < n {
        return false;
    }
    let k_max = m.min(n);
    out.m = m;
    out.n = n;
    out.qr.clear();
    out.qr.extend_from_slice(a);
    out.tau.clear();
    out.tau.resize(k_max, 0.0);
    out.perm.clear();
    out.perm.extend(0..n);
    out.rank = 0;

    let mut halt_step = 0usize;
    let ok = pivoted_qr_sweeps_scalar(
        &mut out.qr,
        &mut out.tau,
        &mut out.perm,
        m,
        n,
        k_max,
        early_licq_ratio,
        &mut halt_step,
    );
    if !ok {
        out.rank = halt_step;
        return false;
    }

    let r00 = if k_max > 0 { out.qr[0].abs() } else { 0.0 };
    let thresh = rtol * r00;
    let mut rank = 0usize;
    if r00 > 0.0 {
        for k in 0..k_max {
            if out.qr[k * n + k].abs() > thresh {
                rank += 1;
            } else {
                break;
            }
        }
    }
    out.rank = rank;
    true
}

/// Zero-allocation column-pivoted Householder QR into reusable `out`.
pub fn pivoted_qr_into(a: &[f64], m: usize, n: usize, rtol: f64, out: &mut PivotedQr) {
    let ok = pivoted_qr_inner_into(a, m, n, rtol, None, out);
    debug_assert!(ok);
}

/// Zero-allocation column-pivoted Householder QR with certified early-abort on `ST_LICQ`.
pub fn pivoted_qr_or_licq_into(
    a: &[f64],
    m: usize,
    n: usize,
    rtol: f64,
    licq_ratio: f64,
    out: &mut PivotedQr,
) -> bool {
    pivoted_qr_inner_into(a, m, n, rtol, Some(licq_ratio), out)
}

/// Factorize `a` (`m x n` row-major) using column-pivoted Householder QR (`A P = Q R`).
pub fn pivoted_qr(a: &[f64], m: usize, n: usize, rtol: f64) -> PivotedQr {
    let mut out = PivotedQr::new();
    pivoted_qr_into(a, m, n, rtol, &mut out);
    out
}

/// Column-pivoted Householder QR with certified early-abort on `ST_LICQ`.
pub fn pivoted_qr_or_licq(
    a: &[f64],
    m: usize,
    n: usize,
    rtol: f64,
    licq_ratio: f64,
) -> Option<PivotedQr> {
    let mut out = PivotedQr::new();
    pivoted_qr_or_licq_into(a, m, n, rtol, licq_ratio, &mut out).then_some(out)
}

/// Return `(numerical_rank, rcond)` where `rcond = |R[rank-1, rank-1]| / |R[0, 0]|`.
pub fn qr_rank_and_rcond(qr: &PivotedQr) -> (usize, f64) {
    if qr.m.min(qr.n) == 0 || qr.rank == 0 {
        return (0, 0.0);
    }
    let r00 = qr.qr[0].abs();
    if r00 == 0.0 || !r00.is_finite() {
        return (0, 0.0);
    }
    let r_last = qr.qr[(qr.rank - 1) * qr.n + (qr.rank - 1)].abs();
    (qr.rank, (r_last / r00).clamp(0.0, 1.0))
}

/// Apply `Q^T` in-place to `vec` (length `qr.m`).
pub fn qr_apply_qt(qr: &PivotedQr, vec: &mut [f64]) {
    assert_eq!(vec.len(), qr.m);
    for k in 0..qr.m.min(qr.n) {
        let beta = qr.tau[k];
        if beta == 0.0 {
            continue;
        }
        let mut dot = vec[k];
        for i in (k + 1)..qr.m {
            dot = fmadd(qr.qr[i * qr.n + k], vec[i], dot);
        }
        let scale = beta * dot;
        vec[k] -= scale;
        for i in (k + 1)..qr.m {
            vec[i] = fmadd(-scale, qr.qr[i * qr.n + k], vec[i]);
        }
    }
}

/// Materialize full orthogonal matrix `Q` (`m x m` row-major).
pub fn qr_extract_q(qr: &PivotedQr) -> Vec<f64> {
    let (m, k_max) = (qr.m, qr.m.min(qr.n));
    let mut q = vec![0.0f64; m * m];
    for i in 0..m {
        q[i * m + i] = 1.0;
    }
    for k in (0..k_max).rev() {
        let beta = qr.tau[k];
        if beta == 0.0 {
            continue;
        }
        for col in k..m {
            let mut dot = q[k * m + col];
            for i in (k + 1)..m {
                dot = fmadd(qr.qr[i * qr.n + k], q[i * m + col], dot);
            }
            let scale = beta * dot;
            q[k * m + col] -= scale;
            for i in (k + 1)..m {
                q[i * m + col] = fmadd(-scale, qr.qr[i * qr.n + k], q[i * m + col]);
            }
        }
    }
    q
}

fn qr_backsub_permuted(qr: &PivotedQr, qtb: &[f64], out_x: &mut [f64]) -> Result<(), String> {
    out_x.fill(0.0);
    let r = qr.rank;
    for i in (0..r).rev() {
        let mut s = qtb[i];
        for j in (i + 1)..r {
            s = fmadd(-qr.qr[i * qr.n + j], out_x[qr.perm[j]], s);
        }
        let diag = qr.qr[i * qr.n + i];
        if !diag.is_finite() || diag == 0.0 {
            return Err("zero diagonal in PivotedQr back-substitution".to_string());
        }
        out_x[qr.perm[i]] = s / diag;
    }
    Ok(())
}

/// Zero-allocation least-squares solve `min ||A x - rhs||_2` using `qtb_ws` (`qtb_ws.len() >= qr.m`).
pub fn qr_solve_ls_into(
    qr: &PivotedQr,
    rhs: &[f64],
    out_x: &mut [f64],
    qtb_ws: &mut [f64],
) -> Result<(), String> {
    assert_eq!(rhs.len(), qr.m);
    assert_eq!(out_x.len(), qr.n);
    assert!(qtb_ws.len() >= qr.m, "qr_solve_ls_into qtb_ws too small");
    let qtb = &mut qtb_ws[..qr.m];
    qtb.copy_from_slice(rhs);
    qr_apply_qt(qr, qtb);
    qr_backsub_permuted(qr, qtb, out_x)
}

/// Solve `min ||A x - rhs||_2` using `PivotedQr` (basic least-squares solution).
pub fn qr_solve_ls(qr: &PivotedQr, rhs: &[f64], out_x: &mut [f64]) -> Result<(), String> {
    let mut stack_ws = [0.0f64; 128];
    if qr.m <= 128 {
        qr_solve_ls_into(qr, rhs, out_x, &mut stack_ws[..qr.m])
    } else {
        let mut qtb = vec![0.0f64; qr.m];
        qr_solve_ls_into(qr, rhs, out_x, &mut qtb)
    }
}

// ---------------------------------------------------------------------------
// Compact One-Sided Jacobi SVD (fallback for rank-deficient / near-singular blocks)
// ---------------------------------------------------------------------------

/// Compact SVD `A = U diag(S) V^T` via one-sided Jacobi rotations (for small dense blocks).
#[derive(Clone, Debug)]
pub struct JacobiSvd {
    pub m: usize,
    pub n: usize,
    pub u: Vec<f64>,
    pub s: Vec<f64>,
    pub v: Vec<f64>,
}

/// Compute compact SVD of `a` (`m x n`, `m >= n`) via one-sided Jacobi orthogonalization.
pub fn jacobi_svd(a: &[f64], m: usize, n: usize) -> JacobiSvd {
    assert_eq!(a.len(), m * n);
    let mut u = a.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _ in 0..50 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let (mut app, mut aqq, mut apq) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let (up, uq) = (u[i * n + p], u[i * n + q]);
                    app = fmadd(up, up, app);
                    aqq = fmadd(uq, uq, aqq);
                    apq = fmadd(up, uq, apq);
                }
                if apq.abs() <= 1e-15 * (app * aqq).sqrt() {
                    continue;
                }
                rotated = true;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..m {
                    let (up, uq) = (u[i * n + p], u[i * n + q]);
                    u[i * n + p] = c * up - s * uq;
                    u[i * n + q] = s * up + c * uq;
                }
                for i in 0..n {
                    let (vp, vq) = (v[i * n + p], v[i * n + q]);
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut s_vals = vec![0.0f64; n];
    for j in 0..n {
        let mut n2 = 0.0;
        for i in 0..m {
            let val = u[i * n + j];
            n2 = fmadd(val, val, n2);
        }
        let sig = n2.sqrt();
        s_vals[j] = sig;
        if sig > 0.0 {
            for i in 0..m {
                u[i * n + j] /= sig;
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| {
        s_vals[b_i]
            .partial_cmp(&s_vals[a_i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (mut u_sorted, mut v_sorted, mut s_sorted) =
        (vec![0.0f64; m * n], vec![0.0f64; n * n], vec![0.0f64; n]);
    for (new_j, &old_j) in order.iter().enumerate() {
        s_sorted[new_j] = s_vals[old_j];
        for i in 0..m {
            u_sorted[i * n + new_j] = u[i * n + old_j];
        }
        for i in 0..n {
            v_sorted[i * n + new_j] = v[i * n + old_j];
        }
    }
    JacobiSvd {
        m,
        n,
        u: u_sorted,
        s: s_sorted,
        v: v_sorted,
    }
}

/// Minimum-norm least-squares solve `min ||x||_2 s.t. x in argmin ||A x - rhs||_2` via SVD.
pub fn svd_solve_min_norm(
    svd: &JacobiSvd,
    rhs: &[f64],
    rtol: f64,
    out_x: &mut [f64],
) -> (usize, f64) {
    assert_eq!(rhs.len(), svd.m);
    assert_eq!(out_x.len(), svd.n);
    out_x.fill(0.0);
    if svd.n == 0 || svd.s[0] == 0.0 || !svd.s[0].is_finite() {
        return (0, 0.0);
    }
    let thresh = rtol * svd.s[0];
    let mut rank = 0usize;
    for j in 0..svd.n {
        if svd.s[j] > thresh {
            rank += 1;
            let mut utb = 0.0;
            for i in 0..svd.m {
                utb = fmadd(svd.u[i * svd.n + j], rhs[i], utb);
            }
            let coeff = utb / svd.s[j];
            for i in 0..svd.n {
                out_x[i] = fmadd(svd.v[i * svd.n + j], coeff, out_x[i]);
            }
        }
    }
    let rcond = if rank > 0 {
        (svd.s[rank - 1] / svd.s[0]).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (rank, rcond)
}

// ---------------------------------------------------------------------------
// Row/Col Equilibrated Unwhitened KKT Solver + Cached SVD + EFT-IR
// ---------------------------------------------------------------------------

#[inline(always)]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = two_sum(s, e + t);
    two_sum(s, e + f)
}

#[inline(always)]
fn dd_mul_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let (p, e) = two_prod(a.0, b);
    two_sum(p, fmadd(a.1, b, e))
}

/// Overflow- and underflow-safe outward-rounded Euclidean norm upper bound `>= ||v||_2`.
fn safe_l2_norm_ub(vals: &[f64], up: f64) -> Option<f64> {
    let mut max_abs = 0.0f64;
    for &v in vals {
        let av = v.abs();
        if !av.is_finite() {
            return None;
        }
        max_abs = max_abs.max(av);
    }
    if max_abs == 0.0 {
        return Some(0.0);
    }
    let mut sum_sq = 0.0f64;
    for &v in vals {
        let r = v / max_abs;
        sum_sq = fmadd(r, r, sum_sq);
    }
    let u = 0.5 * f64::EPSILON;
    let ub = max_abs * (sum_sq * up).sqrt() * (1.0 + 8.0 * u);
    ub.is_finite().then_some(ub)
}

/// Certified upper bound on `||R^{-1}||_inf` for a full-rank square `PivotedQr` factor `R`.
/// Combines Higham M-matrix (`O(d^2)`) with explicit upper-triangular inverse + Banach residual
/// (`O(d^3/6)` for `d <= 64`), returning the tighter certified bound.
fn certified_qr_r_inv_ub(qr: &PivotedQr, r_inf_ub: f64) -> Option<f64> {
    let d = qr.n;
    if d == 0 {
        return Some(0.0);
    }
    if qr.m != d || qr.rank != d || !(r_inf_ub > 0.0 && r_inf_ub.is_finite()) {
        return None;
    }
    let u = 0.5 * f64::EPSILON;
    let omega0 = f64::MIN_POSITIVE;
    let df = (d + 1) as f64;
    let up = 1.0 + 4.0 * df * u;

    // Path A: Higham M-matrix upper bound.
    let mut w = vec![0.0f64; d];
    let mut w_max = 0.0f64;
    let mut mmat_ok = true;
    for i in (0..d).rev() {
        let diag = qr.qr[i * d + i].abs();
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
        let mut s = 1.0f64;
        for j in (i + 1)..d {
            s = fmadd(qr.qr[i * d + j].abs(), w[j], s);
        }
        let wi = (s / diag) * up + omega0;
        if !wi.is_finite() {
            mmat_ok = false;
            break;
        }
        w[i] = wi;
        w_max = w_max.max(wi);
    }
    let mmat_ub = (mmat_ok && w_max > 0.0 && w_max.is_finite()).then_some(w_max);

    // Path B (`d <= 64`): explicit upper-triangular inverse + Banach residual certification.
    let exact_ub = if d <= 64 {
        let mut x_inv = vec![0.0f64; d * d];
        let mut ok = true;
        'inv: for col in 0..d {
            let d_col = qr.qr[col * d + col];
            if !(d_col != 0.0 && d_col.is_finite()) {
                ok = false;
                break;
            }
            let inv_diag = 1.0 / d_col;
            if !inv_diag.is_finite() {
                ok = false;
                break;
            }
            x_inv[col * d + col] = inv_diag;
            for i in (0..col).rev() {
                let mut sum = 0.0f64;
                for t in (i + 1)..=col {
                    sum = fmadd(qr.qr[i * d + t], x_inv[t * d + col], sum);
                }
                let val = -sum / qr.qr[i * d + i];
                if !val.is_finite() {
                    ok = false;
                    break 'inv;
                }
                x_inv[i * d + col] = val;
            }
        }
        if ok {
            let mut x_inf = 0.0f64;
            let mut res_inf = 0.0f64;
            for i in 0..d {
                let mut rx = 0.0f64;
                let mut rr = 0.0f64;
                for j in i..d {
                    rx += x_inv[i * d + j].abs();
                    let mut dot = 0.0f64;
                    for t in i..=j {
                        dot = fmadd(qr.qr[i * d + t], x_inv[t * d + j], dot);
                    }
                    let delta = if i == j { 1.0 } else { 0.0 };
                    let diff = (delta - dot).abs();
                    if !diff.is_finite() {
                        ok = false;
                        break;
                    }
                    rr += diff;
                }
                if !ok || !rx.is_finite() || !rr.is_finite() {
                    ok = false;
                    break;
                }
                x_inf = x_inf.max(rx);
                res_inf = res_inf.max(rr);
            }
            if ok {
                let x_inf_ub = x_inf * up + (d as f64) * omega0;
                let prod_ub = r_inf_ub * x_inf_ub;
                let eta_inv = up * res_inf + 4.0 * df * u * prod_ub + ((d * d) as f64) * omega0;
                let denom_inv_lb = (1.0 - eta_inv) - 2.0 * u;
                if x_inf_ub.is_finite()
                    && prod_ub.is_finite()
                    && eta_inv.is_finite()
                    && eta_inv < 0.25
                    && denom_inv_lb > 0.0
                {
                    let ub = (x_inf_ub / denom_inv_lb) * (1.0 + 2.0 * u);
                    (ub > 0.0 && ub.is_finite()).then_some(ub)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    match (mmat_ub, exact_ub) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Pre-factored unwhitened KKT linear solver combining Ruiz row+col equilibration,
/// column-pivoted Householder QR (with cached Jacobi SVD fallback), and 106-bit EFT-IR.
#[derive(Clone, Debug)]
pub struct RowEquilibratedKktSolver {
    pub d: usize,
    pub orig_mat: Vec<f64>,
    scaled_mat: Vec<f64>,
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    qr: Option<PivotedQr>,
    cached_svd: OnceLock<JacobiSvd>,
    pub rank: usize,
    pub rcond: f64,
}

impl RowEquilibratedKktSolver {
    /// Equilibrate and factorize an unwhitened `d x d` KKT matrix.
    pub fn factor(kkt: &[f64], d: usize) -> Result<Self, String> {
        assert_eq!(kkt.len(), d * d);
        if d == 0 {
            return Ok(Self {
                d: 0,
                orig_mat: Vec::new(),
                scaled_mat: Vec::new(),
                row_scale: Vec::new(),
                col_scale: Vec::new(),
                qr: None,
                cached_svd: OnceLock::new(),
                rank: 0,
                rcond: 1.0,
            });
        }

        let mut scaled = kkt.to_vec();
        let (mut row_scale, mut col_scale) = (vec![1.0f64; d], vec![1.0f64; d]);
        for sweep in 0..16 {
            let mut max_dev = 0.0f64;
            for i in 0..d {
                let mut rmax = 0.0f64;
                for &v in &scaled[i * d..(i + 1) * d] {
                    if sweep == 0 && !v.is_finite() {
                        return Err("non-finite entry in KKT matrix".to_string());
                    }
                    let av = v.abs();
                    if av > rmax {
                        rmax = av;
                    }
                }
                if rmax > 0.0 && rmax.is_finite() {
                    max_dev = max_dev.max((rmax - 1.0).abs());
                    let dr = 1.0 / rmax.sqrt();
                    row_scale[i] *= dr;
                    for j in 0..d {
                        scaled[i * d + j] *= dr;
                    }
                }
            }
            for j in 0..d {
                let mut cmax = 0.0f64;
                for i in 0..d {
                    let av = scaled[i * d + j].abs();
                    if av > cmax {
                        cmax = av;
                    }
                }
                if cmax > 0.0 && cmax.is_finite() {
                    max_dev = max_dev.max((cmax - 1.0).abs());
                    let dc = 1.0 / cmax.sqrt();
                    col_scale[j] *= dc;
                    for i in 0..d {
                        scaled[i * d + j] *= dc;
                    }
                }
            }
            if max_dev <= 1e-3 {
                break;
            }
        }

        let qr = pivoted_qr(&scaled, d, d, 1e-14);
        let (rank, rcond) = qr_rank_and_rcond(&qr);

        if rank < d || rcond < 1e-13 {
            let svd = jacobi_svd(&scaled, d, d);
            let s0 = svd.s.first().copied().unwrap_or(0.0);
            let s_last = svd.s.last().copied().unwrap_or(0.0);
            let svd_rcond = if s0 > 0.0 { s_last / s0 } else { 0.0 };
            let svd_rank = svd.s.iter().filter(|&&sv| sv > 1e-14 * s0).count();
            if svd_rank < d {
                return Err(format!(
                    "singular or extreme-conditioned KKT matrix (d={d}, svd_rank={svd_rank}, rcond={svd_rcond:.3e})"
                ));
            }
            let cached_svd = OnceLock::new();
            let _ = cached_svd.set(svd);
            return Ok(Self {
                d,
                orig_mat: kkt.to_vec(),
                scaled_mat: scaled,
                row_scale,
                col_scale,
                qr: None,
                cached_svd,
                rank: svd_rank,
                rcond: svd_rcond,
            });
        }

        Ok(Self {
            d,
            orig_mat: kkt.to_vec(),
            scaled_mat: scaled,
            row_scale,
            col_scale,
            qr: Some(qr),
            cached_svd: OnceLock::new(),
            rank,
            rcond,
        })
    }

    fn solve_single_step(
        &self,
        rhs: &[f64],
        out_x: &mut [f64],
        scaled_rhs: &mut [f64],
    ) -> Result<(), String> {
        let d = self.d;
        for i in 0..d {
            scaled_rhs[i] = rhs[i] * self.row_scale[i];
        }
        if let Some(qr) = &self.qr {
            qr_apply_qt(qr, &mut scaled_rhs[..d]);
            qr_backsub_permuted(qr, &scaled_rhs[..d], out_x)?;
        } else if let Some(svd) = self.cached_svd.get() {
            let (rk, _) = svd_solve_min_norm(svd, &scaled_rhs[..d], 1e-15, out_x);
            if rk < d {
                return Err("SVD rank deficient in KKT step".to_string());
            }
        } else if d > 0 {
            return Err("uninitialized KKT solver".to_string());
        }
        for j in 0..d {
            out_x[j] *= self.col_scale[j];
        }
        Ok(())
    }

    /// Compute `(r_min, r_max, c_min, c_max, scale_cond)` for Ruiz row/col scalings,
    /// returning `None` if any scaling is non-positive, non-finite, or `scale_cond` overflows.
    fn ruiz_scale_bounds(&self) -> Option<(f64, f64, f64, f64, f64)> {
        if self.d == 0 {
            return Some((1.0, 1.0, 1.0, 1.0, 1.0));
        }
        if self.row_scale.len() != self.d || self.col_scale.len() != self.d {
            return None;
        }
        let (mut r_min, mut r_max) = (f64::INFINITY, 0.0f64);
        let (mut c_min, mut c_max) = (f64::INFINITY, 0.0f64);
        for &v in &self.row_scale {
            if !(v > 0.0 && v.is_finite()) {
                return None;
            }
            r_min = r_min.min(v);
            r_max = r_max.max(v);
        }
        for &v in &self.col_scale {
            if !(v > 0.0 && v.is_finite()) {
                return None;
            }
            c_min = c_min.min(v);
            c_max = c_max.max(v);
        }
        let scale_cond = (r_max / r_min) * (c_max / c_min);
        if !(scale_cond.is_finite() && scale_cond >= 1.0) {
            return None;
        }
        Some((r_min, r_max, c_min, c_max, scale_cond))
    }

    /// Unscaled reciprocal condition estimate for `orig_mat` passed into `solve_kkt_eft_ir`.
    /// Prevents premature `iter = 0` early exit and forward-error underestimation when
    /// Ruiz equilibration reduces `scale_cond >> 1`.
    #[inline]
    fn orig_rcond_estimate(&self, scaled_rcond: f64) -> f64 {
        if !(scaled_rcond.is_finite() && scaled_rcond >= 0.0) {
            return 0.0;
        }
        match self.ruiz_scale_bounds() {
            Some((_, _, _, _, scale_cond)) => (scaled_rcond / scale_cond).min(scaled_rcond),
            None => 0.0,
        }
    }

    /// Zero-allocation workspace variant of `solve_with_eft_ir` (`ws.len() >= 4 * self.d`).
    pub fn solve_with_eft_ir_ws(
        &self,
        rhs: &[f64],
        out_x: &mut [f64],
        max_iters: usize,
        ws: &mut [f64],
    ) -> Result<EftIrResult, String> {
        let d = self.d;
        assert_eq!(rhs.len(), d);
        assert_eq!(out_x.len(), d);
        assert!(
            ws.len() >= 4 * d,
            "solve_with_eft_ir_ws requires ws.len() >= 4*d"
        );
        let (scratch_r, rest) = ws[..4 * d].split_at_mut(d);
        let (scratch_dx, rest) = rest.split_at_mut(d);
        let (scaled_rhs, x_svd) = rest.split_at_mut(d);

        let ir_cap = if self.qr.is_none() {
            max_iters.max(6)
        } else {
            max_iters
        };
        let orig_rcond = self.orig_rcond_estimate(self.rcond);
        let res = solve_kkt_eft_ir(
            &self.orig_mat,
            rhs,
            d,
            out_x,
            scratch_r,
            scratch_dx,
            |r_in, x_out| self.solve_single_step(r_in, x_out, scaled_rhs),
            ir_cap,
            orig_rcond,
        )?;
        if self.qr.is_some() && (!res.converged || res.scaled_residual > 1e-10) {
            let svd = self
                .cached_svd
                .get_or_init(|| jacobi_svd(&self.scaled_mat, d, d));
            let svd_rcond = match (svd.s.first(), svd.s.last()) {
                (Some(&s0), Some(&sl)) if s0 > 0.0 => (sl / s0).clamp(0.0, 1.0),
                _ => self.rcond,
            };
            let orig_svd_rcond = self.orig_rcond_estimate(svd_rcond);
            x_svd.fill(0.0);
            if let Ok(res_svd) = solve_kkt_eft_ir(
                &self.orig_mat,
                rhs,
                d,
                x_svd,
                scratch_r,
                scratch_dx,
                |r_in, x_out| {
                    for i in 0..d {
                        scaled_rhs[i] = r_in[i] * self.row_scale[i];
                    }
                    let (rk, _) = svd_solve_min_norm(svd, scaled_rhs, 1e-15, x_out);
                    if rk < d {
                        return Err("SVD rank deficient in KKT fallback".to_string());
                    }
                    for j in 0..d {
                        x_out[j] *= self.col_scale[j];
                    }
                    Ok(())
                },
                max_iters.max(6),
                orig_svd_rcond,
            ) {
                if res_svd.scaled_residual < res.scaled_residual {
                    out_x.copy_from_slice(x_svd);
                    return Ok(res_svd);
                }
            }
        }
        Ok(res)
    }

    /// Compute certified outward-rounded `(k_inf_ub, k_inv_ub)` (`>= ||K||_inf`, `>= ||K^{-1}||_inf`)
    /// directly in original coordinates via explicit standard-basis solves `X_qr[:, j] = S_hat(e_j)`
    /// and 106-bit EFT Banach residual certification `E_0 = ||I - K * X_qr||_inf < 0.5`.
    ///
    /// Immune to Kahan QR diagonal-ratio spoofing and completely avoids Ruiz `scale_cond`
    /// overestimation. Uses stack buffers for `d <= 48` (zero heap allocation on online rescue).
    fn banach_orig_inv_inf_ub(&self) -> Option<(f64, f64)> {
        let d = self.d;
        if d == 0 {
            return Some((0.0, 0.0));
        }
        if self.orig_mat.len() != d * d || self.row_scale.len() != d || self.col_scale.len() != d {
            return None;
        }
        let u = 0.5 * f64::EPSILON;
        let omega0 = f64::MIN_POSITIVE;
        let df = (d + 1) as f64;
        let up_d = 1.0 + 4.0 * df * u;
        let m_eft = ((2 * d + 2) as f64) * u;
        if !(m_eft.is_finite() && m_eft < 0.5) {
            return None;
        }
        let g_eft = m_eft / (1.0 - m_eft);
        let eps_eft = (4.0 * g_eft * g_eft) * (1.0 + 4.0 * u);
        let uf_eft = 32.0 * df * omega0;
        if !(eps_eft.is_finite() && uf_eft.is_finite()) {
            return None;
        }

        let mut x_qr_stack = [0.0f64; 48 * 48];
        let mut x_qr_heap = Vec::new();
        let x_qr: &mut [f64] = if d <= 48 {
            &mut x_qr_stack[..d * d]
        } else {
            x_qr_heap.resize(d * d, 0.0);
            &mut x_qr_heap
        };
        let mut x_col_inf_stack = [0.0f64; 48];
        let mut e_stack = [0.0f64; 48];
        let mut s_stack = [0.0f64; 48];
        let mut x_col_inf_heap = Vec::new();
        let mut e_heap = Vec::new();
        let mut s_heap = Vec::new();
        let (x_col_inf, e_vec, scaled_rhs): (&mut [f64], &mut [f64], &mut [f64]) = if d <= 48 {
            (
                &mut x_col_inf_stack[..d],
                &mut e_stack[..d],
                &mut s_stack[..d],
            )
        } else {
            x_col_inf_heap.resize(d, 0.0);
            e_heap.resize(d, 0.0);
            s_heap.resize(d, 0.0);
            (&mut x_col_inf_heap, &mut e_heap, &mut s_heap)
        };

        for j in 0..d {
            e_vec.fill(0.0);
            e_vec[j] = 1.0;
            let x_col = &mut x_qr[j * d..(j + 1) * d];
            self.solve_single_step(e_vec, x_col, scaled_rhs).ok()?;
            let mut c_inf = 0.0f64;
            for &v in x_col.iter() {
                if !v.is_finite() {
                    return None;
                }
                c_inf = c_inf.max(v.abs());
            }
            x_col_inf[j] = c_inf;
        }

        let mut k_inf = 0.0f64;
        let mut x_qr_inf = 0.0f64;
        let mut e0_inf = 0.0f64;
        for i in 0..d {
            let k_row = &self.orig_mat[i * d..(i + 1) * d];
            let mut rk = 0.0f64;
            for &kij in k_row {
                let av = kij.abs();
                if !av.is_finite() {
                    return None;
                }
                rk += av;
            }
            if !rk.is_finite() {
                return None;
            }
            k_inf = k_inf.max(rk);
            let k_row_l1_ub = rk * up_d;
            if !k_row_l1_ub.is_finite() {
                return None;
            }

            let mut rx = 0.0f64;
            let mut re = 0.0f64;
            for j in 0..d {
                let x_col = &x_qr[j * d..(j + 1) * d];
                rx += x_col[i].abs();
                let (dot_hi, dot_lo) = eft_dot(k_row, x_col);
                if !(dot_hi.is_finite() && dot_lo.is_finite()) {
                    return None;
                }
                let abs_dot_ub = k_row_l1_ub * x_col_inf[j];
                if !abs_dot_ub.is_finite() {
                    return None;
                }
                let delta = if i == j { 1.0 } else { 0.0 };
                let (s, e) = two_sum(delta, -dot_hi);
                let diff = s + (e - dot_lo);
                if !diff.is_finite() {
                    return None;
                }
                let err_ij = 2.0 * u * diff.abs() + eps_eft * (delta + abs_dot_ub) + uf_eft;
                if !err_ij.is_finite() {
                    return None;
                }
                re += diff.abs() + err_ij;
            }
            if !(rx.is_finite() && re.is_finite()) {
                return None;
            }
            x_qr_inf = x_qr_inf.max(rx);
            e0_inf = e0_inf.max(re);
        }

        let k_inf_ub = k_inf * up_d + (d as f64) * omega0;
        let x_qr_inf_ub = x_qr_inf * up_d + (d as f64) * omega0;
        let e0_ub = e0_inf * up_d + (d as f64) * omega0;
        if !(k_inf_ub > 0.0
            && k_inf_ub.is_finite()
            && x_qr_inf_ub.is_finite()
            && e0_ub.is_finite()
            && e0_ub < 0.5)
        {
            return None;
        }
        let denom_e0 = (1.0 - e0_ub) - 2.0 * u;
        if denom_e0 <= 0.0 {
            return None;
        }
        let k_inv_ub = (x_qr_inf_ub / denom_e0) * (1.0 + 4.0 * u);
        if !(k_inv_ub > 0.0 && k_inv_ub.is_finite()) {
            return None;
        }
        Some((k_inf_ub, k_inv_ub))
    }

    /// Offline Banach upper bound `g_inv_ub >= ||G^{-1}||_inf` for the exact Ruiz-equilibrated
    /// matrix `G = D_r K D_c`, accounting for `G_hat = fl(fl(D_r K) D_c)` rounding and underflow.
    fn banach_scaled_inv_inf_ub(&self, qr: &PivotedQr, c_max_s: f64) -> Option<f64> {
        let d = self.d;
        if d == 0 {
            return Some(0.0);
        }
        let u = 0.5 * f64::EPSILON;
        let omega0 = f64::MIN_POSITIVE;
        let df = (d + 1) as f64;
        let up_d = 1.0 + 4.0 * df * u;
        let m_eft = ((2 * d + 2) as f64) * u;
        if !(m_eft.is_finite() && m_eft < 0.5) {
            return None;
        }
        let g_eft = m_eft / (1.0 - m_eft);
        let eps_eft = (4.0 * g_eft * g_eft) * (1.0 + 4.0 * u);
        let uf_eft = 32.0 * df * omega0;
        if !(eps_eft.is_finite() && uf_eft.is_finite()) {
            return None;
        }

        let mut g_hat = vec![0.0f64; d * d];
        let mut g_row_l1 = vec![0.0f64; d];
        let mut g_hat_inf = 0.0f64;
        for i in 0..d {
            let dri = self.row_scale[i];
            let mut rg = 0.0f64;
            for j in 0..d {
                let gij = (dri * self.orig_mat[i * d + j]) * self.col_scale[j];
                if !gij.is_finite() {
                    return None;
                }
                g_hat[i * d + j] = gij;
                rg += gij.abs();
            }
            if !rg.is_finite() {
                return None;
            }
            g_row_l1[i] = rg;
            g_hat_inf = g_hat_inf.max(rg);
        }

        let mut w_qr = vec![0.0f64; d * d];
        let mut w_col_inf = vec![0.0f64; d];
        let mut rhs_e = vec![0.0f64; d];
        for j in 0..d {
            rhs_e.fill(0.0);
            rhs_e[j] = 1.0;
            qr_apply_qt(qr, &mut rhs_e);
            let w_col = &mut w_qr[j * d..(j + 1) * d];
            qr_backsub_permuted(qr, &rhs_e, w_col).ok()?;
            let mut c_inf = 0.0f64;
            for &v in w_col.iter() {
                if !v.is_finite() {
                    return None;
                }
                c_inf = c_inf.max(v.abs());
            }
            w_col_inf[j] = c_inf;
        }

        let mut w_qr_inf = 0.0f64;
        let mut eg_hat_inf = 0.0f64;
        for i in 0..d {
            let g_row = &g_hat[i * d..(i + 1) * d];
            let g_l1_ub = g_row_l1[i] * up_d;
            if !g_l1_ub.is_finite() {
                return None;
            }
            let mut rw = 0.0f64;
            let mut re = 0.0f64;
            for j in 0..d {
                let w_col = &w_qr[j * d..(j + 1) * d];
                rw += w_col[i].abs();
                let (dot_hi, dot_lo) = eft_dot(g_row, w_col);
                if !(dot_hi.is_finite() && dot_lo.is_finite()) {
                    return None;
                }
                let abs_dot_ub = g_l1_ub * w_col_inf[j];
                if !abs_dot_ub.is_finite() {
                    return None;
                }
                let delta = if i == j { 1.0 } else { 0.0 };
                let (s, e) = two_sum(delta, -dot_hi);
                let diff = s + (e - dot_lo);
                if !diff.is_finite() {
                    return None;
                }
                let err_ij = 2.0 * u * diff.abs() + eps_eft * (delta + abs_dot_ub) + uf_eft;
                if !err_ij.is_finite() {
                    return None;
                }
                re += diff.abs() + err_ij;
            }
            if !(rw.is_finite() && re.is_finite()) {
                return None;
            }
            w_qr_inf = w_qr_inf.max(rw);
            eg_hat_inf = eg_hat_inf.max(re);
        }

        let g_hat_inf_ub = g_hat_inf * up_d + (d as f64) * omega0;
        let w_qr_inf_ub = w_qr_inf * up_d + (d as f64) * omega0;
        let eg_hat_ub = eg_hat_inf * up_d + (d as f64) * omega0;
        // `|G_hat - G| <= 3 u |G_hat| + 2 (c_max_s + 1) omega0 * 11^T`
        let uf_scale = ((2.0 * (d as f64) * (c_max_s + 1.0)) * omega0) * (w_qr_inf_ub + 1.0);
        let eg_scale_err = (3.0 * u * g_hat_inf_ub * w_qr_inf_ub + uf_scale) * (1.0 + 4.0 * u);
        let eg_ub = (eg_hat_ub + eg_scale_err) * (1.0 + 4.0 * u);
        if !(w_qr_inf_ub.is_finite() && eg_ub.is_finite() && eg_ub < 0.5) {
            return None;
        }
        let denom_eg = (1.0 - eg_ub) - 2.0 * u;
        if denom_eg <= 0.0 {
            return None;
        }
        let g_inv_ub = (w_qr_inf_ub / denom_eg) * (1.0 + 4.0 * u);
        (g_inv_ub > 0.0 && g_inv_ub.is_finite()).then_some(g_inv_ub)
    }

    /// Rigorously certify that the unscaled KKT matrix `K` has full numerical rank `d` and
    /// return a certified upper bound `orig_cond_ub >= kappa_inf(K)` (capped at `max_cond`).
    ///
    /// Returns `None` (fail-closed) whenever `K` may be rank-deficient, ill-conditioned beyond
    /// `max_cond`, or numerically uncertifiable (immune to Kahan-type QR diagonal-ratio spoofing
    /// and stale QR state after SVD fallback).
    pub fn certified_full_rank_cond_ub(&self, max_cond: f64) -> Option<f64> {
        self.certified_full_rank_cond_ub_impl(max_cond, true)
    }

    /// Fast online variant of [`Self::certified_full_rank_cond_ub`]: short-circuits on the first
    /// certified path (Path A `O(d^2)` -> Path B stack `O(d^3/6)` -> Path C 106-bit EFT Banach)
    /// proving `kappa_inf(orig_mat) <= max_cond`.
    pub fn certified_full_rank_cond_ub_fast(&self, max_cond: f64) -> Option<f64> {
        self.certified_full_rank_cond_ub_impl(max_cond, false)
    }

    fn certified_full_rank_cond_ub_impl(
        &self,
        max_cond: f64,
        tighten_if_accepted: bool,
    ) -> Option<f64> {
        let d = self.d;
        if d == 0 {
            return Some(1.0);
        }
        if !(max_cond.is_finite() && max_cond >= 1.0) || self.rank != d {
            return None;
        }
        let (_, _, _, _, scale_cond) = self.ruiz_scale_bounds()?;

        let u = 0.5 * f64::EPSILON;
        let df = (d + 1) as f64;
        let up = 1.0 + 4.0 * df * u;

        // If SVD has ever been computed (either in `factor` or during SVD fallback), certify
        // strictly from the true singular values rather than stale QR diagonal ratios.
        if let Some(svd) = self.cached_svd.get() {
            if svd.s.len() != d {
                return None;
            }
            let s0 = svd.s[0];
            let sl = svd.s[d - 1];
            if !(s0 > 0.0 && sl > 0.0 && s0.is_finite() && sl.is_finite() && sl > 1e-14 * s0) {
                return None;
            }
            let sl_lb = sl - 8.0 * df * df * u * s0;
            if !(sl_lb > 0.0 && sl_lb.is_finite()) {
                return None;
            }
            let orig_cond_ub = (s0 / sl_lb) * (d as f64) * scale_cond * up;
            return (orig_cond_ub.is_finite() && orig_cond_ub <= max_cond).then_some(orig_cond_ub);
        }

        let qr = self.qr.as_ref()?;
        if qr.rank != d || qr.m != d || qr.n != d {
            return None;
        }

        // Compute `||scaled||_inf` and `||R||_inf`.
        let mut s_inf = 0.0f64;
        let mut r_inf = 0.0f64;
        for i in 0..d {
            let mut rs = 0.0f64;
            for j in 0..d {
                let v = self.scaled_mat[i * d + j].abs();
                if !v.is_finite() {
                    return None;
                }
                rs += v;
            }
            if !rs.is_finite() {
                return None;
            }
            s_inf = s_inf.max(rs);

            let mut rr = 0.0f64;
            for j in i..d {
                let v = qr.qr[i * d + j].abs();
                if !v.is_finite() {
                    return None;
                }
                rr += v;
            }
            if !rr.is_finite() {
                return None;
            }
            r_inf = r_inf.max(rr);
        }
        if !(s_inf > 0.0 && r_inf > 0.0) {
            return None;
        }
        let s_inf_ub = s_inf * up;
        let r_inf_ub = r_inf * up;
        if !(s_inf_ub.is_finite() && r_inf_ub.is_finite()) {
            return None;
        }
        let sqrt_d = (d as f64).sqrt();
        // Conservative Householder QR backward error bound in infinity norm:
        // `||Q^T Delta A||_inf <= sqrt(d) ||Delta A||_F <= 8 * (d+1)^3 * u * ||scaled||_inf`.
        let qr_bw_err = 8.0 * df * df * df * u * s_inf_ub;
        if !qr_bw_err.is_finite() {
            return None;
        }

        let certify_from_r_inv_ub = |r_inv_ub: f64| -> Option<f64> {
            if !(r_inv_ub > 0.0 && r_inv_ub.is_finite()) {
                return None;
            }
            let eta_qr = r_inv_ub * qr_bw_err;
            if !(eta_qr.is_finite() && eta_qr < 0.5) {
                return None;
            }
            let denom_qr_lb = (1.0 - eta_qr) - 2.0 * u;
            if denom_qr_lb <= 0.0 {
                return None;
            }
            let cond_scaled_ub = (r_inv_ub / denom_qr_lb) * sqrt_d * s_inf_ub * (1.0 + 4.0 * u);
            let orig_cond_ub = cond_scaled_ub * scale_cond;
            (orig_cond_ub.is_finite() && orig_cond_ub <= max_cond).then_some(orig_cond_ub)
        };

        // Fast path A (`O(d^2)`): Higham M-matrix upper bound on `||R^{-1}||_inf`.
        let mut w_stack = [0.0f64; 48];
        let mut w_heap = Vec::new();
        let w: &mut [f64] = if d <= 48 {
            &mut w_stack[..d]
        } else {
            w_heap.resize(d, 0.0);
            &mut w_heap
        };
        let mut w_max = 0.0f64;
        let mut mmat_ok = true;
        for i in (0..d).rev() {
            let diag = qr.qr[i * d + i].abs();
            if !(diag > 0.0 && diag.is_finite()) {
                return None;
            }
            let mut s = 1.0f64;
            for j in (i + 1)..d {
                s = fmadd(qr.qr[i * d + j].abs(), w[j], s);
            }
            let wi = (s / diag) * up;
            if !wi.is_finite() {
                mmat_ok = false;
                break;
            }
            w[i] = wi;
            w_max = w_max.max(wi);
        }
        let mmat_cert = if mmat_ok {
            certify_from_r_inv_ub(w_max)
        } else {
            None
        };
        // In fast online mode, `mmat_cert.is_some()` already proves `c_mmat <= max_cond`.
        // In offline tight mode, only short-circuit when comfortably below `1e5` (or `d > 48`).
        if let Some(c_mmat) = mmat_cert {
            if !tighten_if_accepted || c_mmat <= 1e5 || d > 48 {
                return Some(c_mmat);
            }
        }

        // Exact path B (`d <= 48`, stack-only `O(d^3/6)`): explicit upper-triangular inverse
        // `X_hat ~ R^{-1}` with rigorous Banach residual certification `||I - R * X_hat||_inf`.
        if d > 48 {
            return mmat_cert;
        }
        let mut x_inv = [0.0f64; 48 * 48];
        let mut exact_ok = true;
        'inv_b: for col in 0..d {
            let d_col = qr.qr[col * d + col];
            if !(d_col != 0.0 && d_col.is_finite()) {
                exact_ok = false;
                break;
            }
            let inv_diag = 1.0 / d_col;
            if !inv_diag.is_finite() {
                exact_ok = false;
                break;
            }
            x_inv[col * d + col] = inv_diag;
            for i in (0..col).rev() {
                let mut sum = 0.0f64;
                for t in (i + 1)..=col {
                    sum = fmadd(qr.qr[i * d + t], x_inv[t * d + col], sum);
                }
                let val = -sum / qr.qr[i * d + i];
                if !val.is_finite() {
                    exact_ok = false;
                    break 'inv_b;
                }
                x_inv[i * d + col] = val;
            }
        }
        let exact_cert = if exact_ok {
            let mut x_inf = 0.0f64;
            let mut res_inf = 0.0f64;
            for i in 0..d {
                let mut rx = 0.0f64;
                let mut rr = 0.0f64;
                for j in i..d {
                    let xij = x_inv[i * d + j].abs();
                    rx += xij;
                    let mut dot = 0.0f64;
                    for t in i..=j {
                        dot = fmadd(qr.qr[i * d + t], x_inv[t * d + j], dot);
                    }
                    let delta = if i == j { 1.0 } else { 0.0 };
                    let diff = (delta - dot).abs();
                    if !diff.is_finite() {
                        exact_ok = false;
                        break;
                    }
                    rr += diff;
                }
                if !exact_ok || !rx.is_finite() || !rr.is_finite() {
                    exact_ok = false;
                    break;
                }
                x_inf = x_inf.max(rx);
                res_inf = res_inf.max(rr);
            }
            if exact_ok {
                let x_inf_ub = x_inf * up;
                let prod_ub = r_inf_ub * x_inf_ub;
                if x_inf_ub.is_finite() && prod_ub.is_finite() {
                    let eta_inv = up * res_inf + 4.0 * df * u * prod_ub;
                    let denom_inv_lb = (1.0 - eta_inv) - 2.0 * u;
                    if eta_inv.is_finite() && eta_inv < 0.25 && denom_inv_lb > 0.0 {
                        let r_inv_ub = (x_inf_ub / denom_inv_lb) * (1.0 + 2.0 * u);
                        certify_from_r_inv_ub(r_inv_ub)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let best_c = match (mmat_cert, exact_cert) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, b) => b,
        };

        // Exact path C (`d <= 48`):
        // - In fast online mode, only needed when BOTH Path A and Path B failed (`best_c.is_none()`).
        // - In offline tight mode, also refines whenever `best_c > 1e6`.
        if best_c.is_none() || (tighten_if_accepted && best_c.is_some_and(|c| c > 1e6)) {
            if let Some((k_inf_ub, k_inv_ub)) = self.banach_orig_inv_inf_ub() {
                let c_banach = ((k_inf_ub * k_inv_ub) * (1.0 + 4.0 * u)).max(1.0);
                if c_banach.is_finite() && c_banach <= max_cond {
                    return Some(match best_c {
                        Some(prev) => prev.min(c_banach),
                        None => c_banach,
                    });
                }
            }
        }
        best_c
    }

    /// Universally certify (for ALL finite `rhs` with `||rhs||_inf <= rhs_max_inf`) that
    /// `self.solve_with_eft_ir(rhs, out_x, 4)` closes strictly inside Ruiz + Pivoted QR + 4-step
    /// 106-bit EFT-IR WITHOUT ever triggering delayed Jacobi SVD (`linalg.rs`) and satisfies all
    /// numerical `eq_full_rank_solved` solver gates (`converged`, finite `out_x`,
    /// `scaled_residual <= 1e-12`, `forward_error_bound <= 1e-7`, and
    /// `scaled_residual * orig_cond_ub <= 1e-7`) across every exit path of `solve_kkt_eft_ir`
    /// (`iter = 0`, `iter >= 1` noise-floor, `iter >= 2` contracted-step, and `iter = 4` full loop,
    /// under both `contracted == true` and `contracted == false` branches).
    ///
    /// Returns `Some(orig_cond_ub)` only when every mathematical precondition is proven; otherwise
    /// fails closed with `None`.
    pub fn certify_qr_eft_ir_universal(&self, rhs_max_inf: f64, max_cond: f64) -> Option<f64> {
        if !(rhs_max_inf.is_finite()
            && rhs_max_inf >= 0.0
            && max_cond.is_finite()
            && max_cond >= 1.0)
        {
            return None;
        }
        let d = self.d;
        if d == 0 {
            return Some(1.0);
        }
        if self.orig_mat.len() != d * d
            || self.scaled_mat.len() != d * d
            || self.cached_svd.get().is_some()
            || self.rank != d
            || !(self.rcond.is_finite() && self.rcond >= 1e-13)
        {
            return None;
        }
        let qr = self.qr.as_ref()?;
        if qr.m != d
            || qr.n != d
            || qr.rank != d
            || qr.qr.len() != d * d
            || qr.tau.len() != d
            || qr.perm.len() != d
        {
            return None;
        }
        // Verify `qr.perm` is a valid permutation of `0..d`.
        let mut seen_perm = vec![false; d];
        for &p_idx in &qr.perm {
            if p_idx >= d || seen_perm[p_idx] {
                return None;
            }
            seen_perm[p_idx] = true;
        }

        // 1. Reuse certified dual-layer Banach condition upper bound (robust to Kahan triangular matrices).
        let c_orig = self.certified_full_rank_cond_ub(max_cond)?;
        if !(c_orig.is_finite() && c_orig >= 1.0 && c_orig <= max_cond) {
            return None;
        }

        // 2. Verify Ruiz scaling bounds lie within a safe positive range (no underflow/overflow).
        let (r_min, r_max_s, c_min, c_max_s, _scale_cond) = self.ruiz_scale_bounds()?;
        if !(r_min >= 1e-80 && r_max_s <= 1e80 && c_min >= 1e-80 && c_max_s <= 1e80) {
            return None;
        }
        let orig_rcond = self.orig_rcond_estimate(self.rcond);
        let rcond_safe = orig_rcond.max(1e-15);

        let u = 0.5 * f64::EPSILON;
        let omega0 = f64::MIN_POSITIVE;
        let df = (d + 1) as f64;
        let sqrt_d = (d as f64).sqrt();
        let up_d = 1.0 + 4.0 * df * u;
        let gamma = |m: usize| -> Option<f64> {
            let mu = (m as f64) * u;
            if !(mu.is_finite() && mu < 0.5) {
                return None;
            }
            let g = mu / (1.0 - mu);
            (g.is_finite() && g >= 0.0).then_some(g)
        };
        let g_eft = gamma(2 * d + 2)?;
        let eps_eft = (4.0 * g_eft * g_eft) * (1.0 + 4.0 * u);
        let uf_eft = 32.0 * df * omega0;
        let sr_round_up = 1.0 + 2.0 * ((d + 5) as f64) * u;

        // 3. Outward-rounded infinity norms of `K = orig_mat`, `G = D_r K D_c`, and `R`,
        //    plus tight certified `||R^{-1}||_inf`.
        let mut k_inf = 0.0f64;
        let mut g_inf = 0.0f64;
        let mut r_inf = 0.0f64;
        for i in 0..d {
            let diag = qr.qr[i * d + i].abs();
            if !(diag > 0.0 && diag.is_finite()) {
                return None;
            }
            let dri = self.row_scale[i];
            let mut rk = 0.0f64;
            let mut rg = 0.0f64;
            for j in 0..d {
                let kij = self.orig_mat[i * d + j].abs();
                if !kij.is_finite() {
                    return None;
                }
                rk += kij;
                let gij = (dri * kij) * self.col_scale[j];
                if !gij.is_finite() {
                    return None;
                }
                rg += gij;
            }
            let mut rr = 0.0f64;
            for j in i..d {
                let rij = qr.qr[i * d + j].abs();
                if !rij.is_finite() {
                    return None;
                }
                rr += rij;
            }
            if !(rk.is_finite() && rg.is_finite() && rr.is_finite()) {
                return None;
            }
            k_inf = k_inf.max(rk);
            g_inf = g_inf.max(rg);
            r_inf = r_inf.max(rr);
        }
        let k_inf_ub = k_inf * up_d + (d as f64) * omega0;
        let g_inf_ub = g_inf * up_d * (1.0 + 4.0 * u) + (d as f64) * (c_max_s + 1.0) * omega0;
        let r_inf_ub = r_inf * up_d + (d as f64) * omega0;
        if !(k_inf_ub > 0.0
            && k_inf_ub.is_finite()
            && k_inf_ub <= 1e140
            && g_inf_ub > 0.0
            && g_inf_ub.is_finite()
            && g_inf_ub <= 1e100
            && r_inf_ub > 0.0
            && r_inf_ub.is_finite()
            && r_inf_ub <= 1e100)
        {
            return None;
        }
        let r_inv_ub = certified_qr_r_inv_ub(qr, r_inf_ub)?;
        if !(r_inv_ub > 0.0 && r_inv_ub.is_finite() && r_inv_ub <= 1e12) {
            return None;
        }

        // 4. Explicit Householder reflector verification for stored `Q = H_0 ... H_{d-1}`:
        //    bounds `||Q||_2`, `||Q Q^T - I||_2`, `||Q^T Q - I||_2`, and `qr_apply_qt` rounding.
        let mut q_norm2_ub = 1.0f64;
        let mut c_m2_max = 0.0f64;
        let mut c_k_ub_vec = vec![2.0f64; d];
        let mut c_m2_vec = vec![0.0f64; d];
        let mut amp_qt = 1.0f64;
        let mut eps_qt_2 = 0.0f64;
        let mut uf_qt_2 = 0.0f64;
        let mut v_tail = Vec::with_capacity(d);
        let g2 = gamma(2)?;

        for k in 0..d {
            let beta = qr.tau[k];
            if !(beta.is_finite() && beta >= 0.0) {
                return None;
            }
            if beta == 0.0 {
                continue;
            }
            v_tail.clear();
            for i in (k + 1)..d {
                let vi = qr.qr[i * d + k];
                if !(vi.is_finite() && vi.abs() <= 2.0) {
                    return None;
                }
                v_tail.push(vi);
            }
            let (sq_hi, sq_lo) = eft_dot(&v_tail, &v_tail);
            if !(sq_hi.is_finite() && sq_lo.is_finite()) {
                return None;
            }
            let (a_hi, a_e) = two_sum(1.0, sq_hi);
            let a_lo = a_e + sq_lo;
            let alpha_err = eps_eft * (1.0 + sq_hi.abs()) + uf_eft;
            let (p_hi, p_lo) = two_prod(beta, a_hi);
            let c_lo = fmadd(beta, a_lo, p_lo);
            let (d_hi, d_e) = two_sum(p_hi, -2.0);
            let diff = d_hi + (d_e + c_lo);
            let c_m2 = diff.abs() * (1.0 + 4.0 * u)
                + beta * alpha_err
                + 16.0 * u * u * (2.0 + p_hi.abs())
                + 16.0 * (beta + 1.0) * omega0;
            if !(c_m2.is_finite() && c_m2 <= 1e-10) {
                return None;
            }
            let c_k_ub = 2.0 + c_m2;
            let hk = 1.0 + c_m2;
            c_k_ub_vec[k] = c_k_ub;
            c_m2_vec[k] = c_m2;
            c_m2_max = c_m2_max.max(c_m2);
            q_norm2_ub = (q_norm2_ub * hk) * (1.0 + 4.0 * u);

            let g_dot = gamma(d - k + 1)?;
            let eps_step = (c_k_ub * g_dot + u + c_k_ub * g2 * (1.0 + g_dot)) * (1.0 + 4.0 * u);
            let uf_step = 8.0 * (d as f64) * sqrt_d * omega0;
            eps_qt_2 = (hk * eps_qt_2 + eps_step * amp_qt) * (1.0 + 4.0 * u);
            uf_qt_2 = ((hk + eps_step) * uf_qt_2 + uf_step) * (1.0 + 4.0 * u);
            amp_qt = ((hk + eps_step) * amp_qt) * (1.0 + 4.0 * u);
        }
        let h_max = 1.0 + c_m2_max;
        let mut q_orth_err2_ub = 0.0f64;
        for (&ck, &cm2) in c_k_ub_vec.iter().zip(c_m2_vec.iter()) {
            q_orth_err2_ub = (h_max * h_max * q_orth_err2_ub + ck * cm2) * (1.0 + 4.0 * u);
        }
        let q_inf_ub = sqrt_d * q_norm2_ub * (1.0 + 4.0 * u);
        if !(q_norm2_ub.is_finite()
            && q_inf_ub.is_finite()
            && q_orth_err2_ub.is_finite()
            && q_orth_err2_ub < 1e-6
            && eps_qt_2.is_finite()
            && uf_qt_2.is_finite())
        {
            return None;
        }

        // 5. Measure exact factorization residual `F = D_r K D_c P - Q R` via 106-bit double-double
        //    Householder application `Q^T (D_r K D_c P) - R` (eliminates a-priori Ruiz/QR error slack).
        let u_dd = 16.0 * u * u;
        let eps_qt_dd = 8.0 * df * df * u_dd * q_norm2_ub;
        let uf_dd_col = q_norm2_ub
            * (8.0 * sqrt_d * (c_max_s + 1.0) + 160.0 * df * sqrt_d)
            * omega0
            * (1.0 + 16.0 * u);
        let mut col_dd = vec![(0.0f64, 0.0f64); d];
        let mut gp_col_vals = vec![0.0f64; d];
        let mut r_col_vals = vec![0.0f64; d];
        let mut res_col_vals = vec![0.0f64; d];
        let mut qtf_col_norms = vec![0.0f64; d];
        let mut qtf_col_sum = 0.0f64;

        for j in 0..d {
            let orig_col = qr.perm[j];
            let dc_j = self.col_scale[orig_col];
            for i in 0..d {
                let (p0, e0) = two_prod(self.row_scale[i], self.orig_mat[i * d + orig_col]);
                let entry = dd_mul_f64((p0, e0), dc_j);
                if !(entry.0.is_finite() && entry.1.is_finite()) {
                    return None;
                }
                col_dd[i] = entry;
                gp_col_vals[i] = entry.0;
            }
            let gp_col_norm2 = safe_l2_norm_ub(&gp_col_vals, up_d)? + sqrt_d * omega0;
            if !gp_col_norm2.is_finite() {
                return None;
            }
            for k in 0..d {
                let beta = qr.tau[k];
                if beta == 0.0 {
                    continue;
                }
                let mut dot = col_dd[k];
                for i in (k + 1)..d {
                    let term = dd_mul_f64(col_dd[i], qr.qr[i * d + k]);
                    dot = dd_add(dot, term);
                }
                let scale = dd_mul_f64(dot, beta);
                col_dd[k] = dd_add(col_dd[k], (-scale.0, -scale.1));
                for i in (k + 1)..d {
                    let prod = dd_mul_f64(scale, qr.qr[i * d + k]);
                    col_dd[i] = dd_add(col_dd[i], (-prod.0, -prod.1));
                }
            }
            for (i, &c_i) in col_dd.iter().enumerate() {
                if !(c_i.0.is_finite() && c_i.1.is_finite()) {
                    return None;
                }
                let r_ij = if i <= j { qr.qr[i * d + j] } else { 0.0 };
                r_col_vals[i] = r_ij;
                let diff = dd_add(c_i, (-r_ij, 0.0));
                let da = (diff.0 + diff.1).abs();
                if !da.is_finite() {
                    return None;
                }
                res_col_vals[i] = da;
            }
            let r_col_norm2 = safe_l2_norm_ub(&r_col_vals, up_d)? + sqrt_d * omega0;
            let res_col_norm2 = safe_l2_norm_ub(&res_col_vals, up_d)?;
            let qtf_j =
                res_col_norm2 + eps_qt_dd * gp_col_norm2 + uf_dd_col + q_orth_err2_ub * r_col_norm2;
            if !qtf_j.is_finite() {
                return None;
            }
            qtf_col_norms[j] = qtf_j;
            qtf_col_sum += qtf_j;
        }
        let qtf_fro = safe_l2_norm_ub(&qtf_col_norms, up_d)?;
        let qtf_col_sum_ub = qtf_col_sum * up_d;
        let f_inf2_ub = (q_norm2_ub / (1.0 - q_orth_err2_ub))
            * qtf_col_sum_ub.min(sqrt_d * qtf_fro)
            * (1.0 + 8.0 * u);
        if !f_inf2_ub.is_finite() {
            return None;
        }

        // 6. Explicit standard-basis single-step operator `X_qr` + 106-bit EFT Banach inverse bound:
        //    `E_0 = ||I - K * X_qr||_inf < 0.5 => ||K^{-1}||_inf <= ||X_qr||_inf / (1 - E_{0,ub})`.
        let (_, k_inv_ub) = self.banach_orig_inv_inf_ub()?;

        // 7. Universal single-step residual contraction constant `rho_tilde` in Ruiz row-scaled
        //    norm (`||D_r (K * S_hat(r) - r)||_inf <= rho_tilde * ||D_r r||_inf + eta_tilde_uf`)
        //    covering nonlinear floating-point rounding in Ruiz scaling, `qr_apply_qt`,
        //    `qr_backsub_permuted`, and exact factorization residual `F`.
        let g_bs = gamma(d + 2)?;
        let eta_bs = g_bs * r_inv_ub * r_inf_ub * (1.0 + 4.0 * u);
        if !(eta_bs.is_finite() && eta_bs < 0.25) {
            return None;
        }
        let alpha_y = (q_inf_ub * u + sqrt_d * eps_qt_2 * (1.0 + u)) * (1.0 + 8.0 * u);
        let uf_y = (q_inf_ub * omega0 + sqrt_d * eps_qt_2 * omega0 + uf_qt_2) * (1.0 + 8.0 * u);
        let beta_y = (q_inf_ub + alpha_y) * (1.0 + 4.0 * u);
        let uf_r = ((d as f64) + r_inf_ub) * omega0;
        let inv_bs = (r_inv_ub / (1.0 - eta_bs)) * (1.0 + 4.0 * u);
        let beta_w_qr = inv_bs * beta_y * (1.0 + 4.0 * u);
        let uf_w_qr = inv_bs * (uf_y + uf_r) * (1.0 + 4.0 * u);

        // Non-circular Banach tightening of `(beta_w, uf_w)` using certified `g_inv_ub >= ||G^{-1}||_inf`:
        // `||G w_hat - r_tilde||_inf <= a0 * ||r_tilde||_inf + a1_pre * ||w_hat||_inf + u0`,
        // solving `||w_hat||_inf <= g_inv_ub * ((1 + a0) ||r_tilde||_inf + a1_pre ||w_hat||_inf + u0)`
        // whenever `g_inv_ub * a1_pre < 0.25` removes the `||R^{-1}||_inf * sqrt(d)` blowup.
        let g_inv_ub_opt = self.banach_scaled_inv_inf_ub(qr, c_max_s);
        let (beta_w, uf_w) = if let Some(g_inv_ub) = g_inv_ub_opt {
            let a0 = (sqrt_d * q_orth_err2_ub + q_inf_ub * alpha_y) * (1.0 + 8.0 * u);
            let a1_pre = (q_inf_ub * g_bs * r_inf_ub + f_inf2_ub) * (1.0 + 8.0 * u);
            let u0 = (q_inf_ub * (uf_y + uf_r)) * (1.0 + 8.0 * u);
            let theta_g = g_inv_ub * a1_pre;
            let denom_g = (1.0 - theta_g) - 2.0 * u;
            if a0.is_finite()
                && a1_pre.is_finite()
                && u0.is_finite()
                && theta_g.is_finite()
                && theta_g < 0.25
                && denom_g > 0.0
            {
                let beta_w_g = (g_inv_ub * (1.0 + a0) / denom_g) * (1.0 + 8.0 * u);
                let uf_w_g = ((g_inv_ub * u0 + omega0) / denom_g) * (1.0 + 8.0 * u);
                if beta_w_g.is_finite() && uf_w_g.is_finite() && beta_w_g < beta_w_qr {
                    (beta_w_g, uf_w_g)
                } else {
                    (beta_w_qr, uf_w_qr)
                }
            } else {
                (beta_w_qr, uf_w_qr)
            }
        } else {
            (beta_w_qr, uf_w_qr)
        };

        let alpha_dy = (alpha_y + g_bs * r_inf_ub * beta_w) * (1.0 + 8.0 * u);
        let uf_dy = (uf_y + g_bs * r_inf_ub * uf_w + uf_r) * (1.0 + 8.0 * u);
        let beta_x = c_max_s * (1.0 + u) * beta_w * (1.0 + 4.0 * u);
        let uf_x = (c_max_s * (1.0 + u) * uf_w + omega0) * (1.0 + 4.0 * u);

        let rho_tilde = (sqrt_d * q_orth_err2_ub
            + q_inf_ub * alpha_dy
            + f_inf2_ub * beta_w
            + u * g_inf_ub * beta_w)
            * (1.0 + 16.0 * u);
        let eta_tilde_uf = (q_inf_ub * uf_dy
            + f_inf2_ub * uf_w
            + u * g_inf_ub * uf_w
            + r_max_s * k_inf_ub * omega0)
            * (1.0 + 16.0 * u);
        if !(rho_tilde.is_finite()
            && rho_tilde <= 1e-3
            && eta_tilde_uf.is_finite()
            && beta_x.is_finite()
            && uf_x.is_finite())
        {
            return None;
        }

        // 8. Exact 4-step EFT-IR trajectory bounds (`t = 0..=4`), rollback immunity (`eft.rs:513`),
        //    and domain-wide non-overflow guards (`<= 1e140`).
        let b_tilde_max = r_max_s * rhs_max_inf * (1.0 + 4.0 * u);
        if !b_tilde_max.is_finite() {
            return None;
        }
        let b_tilde_x = ((1.0 + u) * u + eps_eft) * (g_inf_ub / c_min) * (1.0 + 4.0 * u);
        let b_x = beta_x * b_tilde_x * (1.0 + 4.0 * u);

        let mut s_ub = [0.0f64; 5];
        let mut rel_corr_ub = [0.0f64; 5];

        let mut z_cur =
            ((1.0 + u) * (beta_w * b_tilde_max + uf_w) + omega0 / c_min) * (1.0 + 4.0 * u);
        let mut x_cur = (beta_x * b_tilde_max + uf_x) * (1.0 + 4.0 * u);
        let mut r_dec_cur = (rho_tilde * b_tilde_max + eta_tilde_uf) * (1.0 + 4.0 * u);
        let r_tot_0 = r_dec_cur;
        let mut e_eft_cur =
            (u * r_tot_0 + eps_eft * (b_tilde_max + g_inf_ub * z_cur) + r_max_s * uf_eft)
                * (1.0 + 8.0 * u);
        let mut r_hat_cur = (r_tot_0 + e_eft_cur) * (1.0 + 4.0 * u);
        s_ub[0] =
            sr_round_up * ((1.0 + u) * (r_dec_cur / r_min) + eps_eft + uf_eft) * (1.0 + 4.0 * u);

        let mut x_max_all = x_cur;
        let mut dx_max_all = 0.0f64;
        let mut r_hat_tilde_max = r_hat_cur;

        for t in 1..=4usize {
            let dmax_dr_prev = (1.0 + 2.0 * ((d + 4) as f64) * u)
                * (r_max_s + b_tilde_max + g_inf_ub * z_cur)
                * (1.0 + 4.0 * u);
            let m_t = sr_round_up
                * (1.0 + u)
                * (dmax_dr_prev / r_min)
                * (rho_tilde + 2.0 * u)
                * (1.0 + 8.0 * u);
            let c_t = sr_round_up
                * ((1.0 + u)
                    * ((eta_tilde_uf
                        + 2.0 * eps_eft * (b_tilde_max + g_inf_ub * z_cur)
                        + 2.0 * r_max_s * uf_eft)
                        / r_min
                        + u)
                    + eps_eft
                    + uf_eft)
                * (1.0 + 8.0 * u);

            let dz_t = ((1.0 + u) * (beta_w * r_hat_cur + uf_w) + omega0 / c_min) * (1.0 + 4.0 * u);
            let dx_t = (beta_x * r_hat_cur + uf_x) * (1.0 + 4.0 * u);
            dx_max_all = dx_max_all.max(dx_t);
            r_hat_tilde_max = r_hat_tilde_max.max(r_hat_cur);

            let dx_rel_raw = dx_t * (1.0 + 4.0 * u);
            rel_corr_ub[t] = if t >= 2 && b_x.is_finite() && b_x < 0.5 {
                let a_prev = ((1.0 + u) * r_dec_cur + eps_eft * b_tilde_max + r_max_s * uf_eft)
                    * (1.0 + 8.0 * u);
                let a_t = (beta_x * a_prev + uf_x) * (1.0 + 4.0 * u);
                let rc_cancel = ((a_t + b_x * (1.0 + u)) / (1.0 - b_x)) * (1.0 + 8.0 * u);
                if rc_cancel.is_finite() {
                    dx_rel_raw.min(rc_cancel)
                } else {
                    dx_rel_raw
                }
            } else {
                dx_rel_raw
            };

            x_cur = (1.0 + u) * (x_cur + dx_t) * (1.0 + 4.0 * u);
            z_cur = (1.0 + u) * (z_cur + dz_t) * (1.0 + 4.0 * u);
            x_max_all = x_max_all.max(x_cur);

            let r_dec_new = (rho_tilde * r_hat_cur + eta_tilde_uf + e_eft_cur) * (1.0 + 8.0 * u);
            let r_tot_new = (r_dec_new + u * g_inf_ub * z_cur) * (1.0 + 4.0 * u);
            if let Some(g_inv_ub) = g_inv_ub_opt {
                let z_exact_ub = (g_inv_ub * (b_tilde_max + r_tot_new) + omega0) * (1.0 + 4.0 * u);
                if z_exact_ub.is_finite() {
                    z_cur = z_cur.min(z_exact_ub);
                }
            }
            let e_eft_new =
                (u * r_tot_new + eps_eft * (b_tilde_max + g_inf_ub * z_cur) + r_max_s * uf_eft)
                    * (1.0 + 8.0 * u);
            let r_hat_new = (r_tot_new + e_eft_new) * (1.0 + 4.0 * u);
            s_ub[t] = sr_round_up
                * ((1.0 + u) * (r_dec_new / r_min + u) + eps_eft + uf_eft)
                * (1.0 + 4.0 * u);

            // Rollback (`new_res > 1e-12 && new_res > 4 * best_res`) is strictly impossible for
            // ALL `best_res >= 0` whenever `m_t / 4 + c_t / 1e-12 < 1` (since `m_t * b + c_t > 4 b`
            // implies `b < c_t / (4 - m_t)` and hence `new_res < 4 c_t / (4 - m_t) <= 1e-12`).
            let no_rollback_t = s_ub[t].is_finite()
                && (s_ub[t] <= 1e-12
                    || (m_t.is_finite()
                        && c_t.is_finite()
                        && m_t >= 0.0
                        && c_t >= 0.0
                        && m_t <= 3.9
                        && (m_t / 4.0 + c_t / 1e-12) <= 1.0 - 1e-9));
            if !no_rollback_t {
                return None;
            }
            r_dec_cur = r_dec_new;
            e_eft_cur = e_eft_new;
            r_hat_cur = r_hat_new;
        }

        // Domain-wide non-overflow guard across every intermediate operand in `solve_single_step`,
        // `x + dx`, `eft_kkt_residual`, and `scaled_linear_residual`.
        let r_rhs = rhs_max_inf.max(1.0);
        let b_tilde_ovf = r_max_s * r_rhs * (1.0 + 4.0 * u);
        let b1_ovf = b_tilde_ovf.max(r_hat_tilde_max);
        let y_ovf = beta_y * b1_ovf + uf_y;
        let w_ovf = beta_w * b1_ovf + uf_w;
        let qt_work_ovf = 4.0 * (d as f64) * q_norm2_ub * sqrt_d * b1_ovf;
        let bs_work_ovf = y_ovf + r_inf_ub * w_ovf;
        let x_ovf = x_max_all.max(dx_max_all).max(beta_x * b1_ovf + uf_x);
        let ovf_checks = [
            k_inv_ub * r_rhs * (k_inf_ub + 1.0),
            b1_ovf,
            qt_work_ovf,
            bs_work_ovf,
            w_ovf,
            x_ovf,
            1.0 + r_rhs + k_inf_ub * x_ovf,
            (d as f64) * k_inf_ub * x_ovf,
            r_max_s * (r_rhs + k_inf_ub * x_ovf),
        ];
        if !ovf_checks.iter().all(|&v| v.is_finite() && v <= 1e140) {
            return None;
        }

        // 9. Verify ALL 4 exit paths of `solve_kkt_eft_ir` against delayed SVD (`linalg.rs`)
        //    and all solver gates of `eq_full_rank_solved` (`preprocess::verify`):
        //    (a) Exit path 1 (`iter = 0`, `solve_kkt_eft_ir` initial early exit):
        //        `fl(best_res / rcond_safe) <= 1e-10` implies `best_res <= (1e-10 * rcond_safe) * (1 + 4u)`
        //        (outward-rounded to guard against 1-ULP IEEE-754 division/multiplication inversion).
        let r_exit_0 = s_ub[0]
            .min(1e-13)
            .min((1e-10 * rcond_safe) * (1.0 + 4.0 * u));
        if !(r_exit_0.is_finite() && r_exit_0 * c_orig <= 1e-7) {
            return None;
        }

        //    (b) Exit path 2 (`iter in 1..=4`, noise-floor early break in `solve_kkt_eft_ir`):
        //        `rcond_safe >= 1e-12 && best_res <= 1e-13 && best_res / rcond_safe <= 1e-9
        //        && last_rel_corr <= 1e-13`.
        let s_ub_1_4 = s_ub[1].max(s_ub[2]).max(s_ub[3]).max(s_ub[4]);
        if rcond_safe >= 1e-12 {
            let r_exit_nf = s_ub_1_4
                .min(1e-13)
                .min((1e-9 * rcond_safe) * (1.0 + 4.0 * u));
            if !(r_exit_nf.is_finite() && r_exit_nf * c_orig <= 1e-7) {
                return None;
            }
        }

        //    (c) Exit path 3 (`iter in 2..=4`, `contracted_step` early break in `solve_kkt_eft_ir`):
        //        `best_res <= 1e-12 && best_res / rcond_safe <= 1e-9 && last_rel_corr <= 1e-12`;
        //        if `best_res > 1e-13`, `solve_kkt_eft_ir` sets `contracted = false`, so also check
        //        `r_exit_cs / rcond_safe <= 1e-7`.
        let s_ub_2_4 = s_ub[2].max(s_ub[3]).max(s_ub[4]);
        let r_exit_cs = s_ub_2_4
            .min(1e-12)
            .min((1e-9 * rcond_safe) * (1.0 + 4.0 * u));
        if !(r_exit_cs.is_finite() && r_exit_cs * c_orig <= 1e-7) {
            return None;
        }
        if r_exit_cs > 1e-13 {
            let fwd_cs_uncontracted = (r_exit_cs / rcond_safe).max(1e-12);
            if !(fwd_cs_uncontracted.is_finite() && fwd_cs_uncontracted <= 1e-7) {
                return None;
            }
        }

        //    (d) Exit path 4 (`iter = 4`, full loop completion):
        //        Verify `s_ub[4] <= 1e-12` (rules out delayed SVD `> 1e-10` and satisfies
        //        `converged` and `scaled_residual <= 1e-12`), `s_ub[4] * c_orig <= 1e-7`,
        //        and `forward_error_bound <= 1e-7` (proven `contracted == true` when
        //        `noise_floor_converged` holds universally; otherwise both branches checked).
        let res_4 = s_ub[4];
        let fwd_contracted_ub = (2.0 * rel_corr_ub[4]).max(4.0 * f64::EPSILON);
        let guaranteed_contracted =
            rcond_safe >= 1e-12 && res_4 <= 1e-13 && rel_corr_ub[4] <= 1e-13;
        let fwd_uncontracted_ub = (res_4 / rcond_safe).max(rel_corr_ub[4]);
        if !(res_4.is_finite()
            && res_4 <= 1e-12
            && (res_4 * c_orig).is_finite()
            && res_4 * c_orig <= 1e-7
            && fwd_contracted_ub.is_finite()
            && fwd_contracted_ub <= 1e-7
            && (guaranteed_contracted
                || (fwd_uncontracted_ub.is_finite() && fwd_uncontracted_ub <= 1e-7)))
        {
            return None;
        }

        Some(c_orig)
    }

    /// Solve `K x = rhs` with up to `max_iters` 106-bit EFT iterative refinement steps.
    pub fn solve_with_eft_ir(
        &self,
        rhs: &[f64],
        out_x: &mut [f64],
        max_iters: usize,
    ) -> Result<EftIrResult, String> {
        let d = self.d;
        let mut stack_ws = [0.0f64; 256];
        if 4 * d <= 256 {
            self.solve_with_eft_ir_ws(rhs, out_x, max_iters, &mut stack_ws[..4 * d])
        } else {
            let mut ws = vec![0.0f64; 4 * d];
            self.solve_with_eft_ir_ws(rhs, out_x, max_iters, &mut ws)
        }
    }
}

/// Convenience one-shot unwhitened equilibrated KKT solve + up to 4 EFT-IR steps.
pub fn solve_unwhitened_kkt_eft_ir(
    kkt: &[f64],
    d: usize,
    rhs: &[f64],
    out_x: &mut [f64],
) -> Result<EftIrResult, String> {
    let solver = RowEquilibratedKktSolver::factor(kkt, d)?;
    solver.solve_with_eft_ir(rhs, out_x, 4)
}

#[cfg(test)]
mod extreme_scale_tests {
    use super::*;

    #[test]
    fn estimate_cond2_l_handles_extreme_scales_without_overflow_or_underflow() {
        let l_huge = vec![1e150, 0.0, 0.0, 1e150];
        let k_huge = estimate_cond2_l(&l_huge, 2);
        assert!(k_huge.is_finite() && (k_huge - 1.0).abs() <= 1e-12);

        let l_tiny = vec![1e-155, 0.0, 0.0, 1e-155];
        let k_tiny = estimate_cond2_l(&l_tiny, 2);
        assert!(k_tiny.is_finite() && (k_tiny - 1.0).abs() <= 1e-12);

        let l_subnormal = vec![1e-310, 0.0, 0.0, 1e-310];
        let k_sub = estimate_cond2_l(&l_subnormal, 2);
        assert!(k_sub.is_finite() && (k_sub - 1.0).abs() <= 1e-12);

        let l_aniso = vec![1e150, 0.0, 0.0, 1e147];
        let k_aniso = estimate_cond2_l(&l_aniso, 2);
        assert!(k_aniso.is_finite() && (k_aniso - 1e3).abs() <= 1e-9 * 1e3);
    }

    #[test]
    fn symmetric_eig_minmax_scaled_avoids_overflow_at_f64_max_scale() {
        let h_eye = vec![1e308, 0.0, 0.0, 1e308];
        let (min_e, max_e, sd) = symmetric_eig_minmax_scaled(&h_eye, 2);
        assert!(min_e.is_finite() && max_e.is_finite() && sd.is_finite() && sd > 0.0);
        assert!((min_e - max_e).abs() <= 1e-14 * max_e.abs());

        let h_ones = vec![1e308, 1e308, 1e308, 1e308];
        let (min_o, max_o, sd_o) = symmetric_eig_minmax_scaled(&h_ones, 2);
        assert!(min_o.is_finite() && max_o.is_finite() && sd_o.is_finite() && sd_o > 0.0);
        assert!(min_o.abs() <= 1e-12 * max_o.abs() && max_o > 0.0);

        let h_neg = vec![-1e308, -1e308, -1e308, -1e308];
        let (min_n, max_n, _) = symmetric_eig_minmax_scaled(&h_neg, 2);
        assert!(min_n.is_finite() && max_n.is_finite() && min_n < -0.5 * min_n.abs());

        let h_sub = vec![1e-310, 0.0, 0.0, 1e-310];
        let (min_s, max_s, sd_s) = symmetric_eig_minmax_scaled(&h_sub, 2);
        assert!(min_s.is_finite() && max_s.is_finite() && sd_s.is_finite() && min_s > 0.0);
    }

    #[test]
    fn certified_full_rank_rejects_ruiz_invariant_kahan_saddle_and_accepts_dense_spd_saddle() {
        // 1. Ruiz-invariant 23D Kahan saddle matrix (d = 46):
        //    G_n(c=0.85, s=sqrt(1-c^2)) has tiny sigma_min << 1e-7 while Householder QR diagonal
        //    ratios can stay artificially large. Construct exact rank-(n-1) G_sing by subtracting
        //    sigma_min * u_min * v_min^T via SVD and build K = [I, G_sing/c; G_sing^T/c, 0].
        //    `certified_full_rank_cond_ub(1e10)` MUST return `None` (never spoofed by QR diagonal!).
        let n = 23usize;
        let d = 2 * n;
        let c = 0.85f64;
        let s = (1.0 - c * c).sqrt();
        let mut g = vec![0.0f64; n * n];
        for i in 0..n {
            let si = s.powi(i as i32);
            g[i * n + i] = si;
            for j in (i + 1)..n {
                g[i * n + j] = -c * si;
            }
        }
        let svd_g = jacobi_svd(&g, n, n);
        let sigma_min = svd_g.s[n - 1];
        let mut g_sing = g.clone();
        for i in 0..n {
            for j in 0..n {
                g_sing[i * n + j] -=
                    sigma_min * svd_g.u[i * n + (n - 1)] * svd_g.v[j * n + (n - 1)];
            }
        }
        let mut k_kahan = vec![0.0f64; d * d];
        for i in 0..n {
            k_kahan[i * d + i] = 1.0;
            for j in 0..n {
                let val = g_sing[i * n + j] / c;
                k_kahan[i * d + (n + j)] = val;
                k_kahan[(n + j) * d + i] = val;
            }
        }
        if let Ok(solver) = RowEquilibratedKktSolver::factor(&k_kahan, d) {
            assert!(
                solver.certified_full_rank_cond_ub(1e10).is_none(),
                "exact singular Ruiz-invariant Kahan saddle must never be certified full rank"
            );
        }

        // 2. Well-conditioned 20D dense SPD saddle (d = 40, imitating high-k active sets):
        //    Must certify full rank via fast M-matrix or stack upper-triangular Banach inverse.
        let n2 = 20usize;
        let d2 = 2 * n2;
        let mut k_good = vec![0.0f64; d2 * d2];
        for i in 0..n2 {
            for j in 0..n2 {
                let mut h_ij = if i == j { 0.2 } else { 0.0 };
                for t in 0..n2 {
                    h_ij += 0.4f64.powi((t as i32 - i as i32).abs())
                        * 0.4f64.powi((t as i32 - j as i32).abs());
                }
                k_good[i * d2 + j] = h_ij;
            }
            // Nonsingular banded A_W (diagonally dominant)
            k_good[i * d2 + (n2 + i)] = 1.0;
            k_good[(n2 + i) * d2 + i] = 1.0;
            if i + 1 < n2 {
                k_good[i * d2 + (n2 + i + 1)] = 0.25;
                k_good[(n2 + i + 1) * d2 + i] = 0.25;
            }
        }
        let solver_good =
            RowEquilibratedKktSolver::factor(&k_good, d2).expect("20D dense saddle factors");
        let cond_ub = solver_good
            .certified_full_rank_cond_ub(1e10)
            .expect("well-conditioned 40x40 dense saddle must certify full rank");
        assert!(
            (1.0..=1e6).contains(&cond_ub),
            "unexpected cond_ub={cond_ub:e}"
        );
    }

    #[test]
    fn certify_qr_eft_ir_universal_accepts_ruiz_ill_cond_and_rejects_kahan_and_overflow() {
        // 1. Regression for the 3x3 scaled saddle matrix K = [1, 1, 1; 1, 1e7, 0; 1, 0, 0]
        //    (kappa ~ 1e7, Ruiz-equilibrated well-conditioned):
        //    With unscaled `orig_rcond_estimate`, `solve_with_eft_ir` never early-exits at iter 0
        //    with `res * orig_cond_ub > 1e-7`, and `certify_qr_eft_ir_universal` MUST certify it!
        let k_3x3 = vec![1.0, 1.0, 1.0, 1.0, 1e7, 0.0, 1.0, 0.0, 0.0];
        let solver_3x3 =
            RowEquilibratedKktSolver::factor(&k_3x3, 3).expect("3x3 Ruiz saddle factors");
        let c_3x3 = solver_3x3
            .certify_qr_eft_ir_universal(1e3, 1e10)
            .expect("3x3 Ruiz-equilibrated kappa=1e7 saddle must certify universally");
        assert!((1e7..=1e10).contains(&c_3x3), "unexpected c_3x3={c_3x3:e}");
        // Verify actual runtime `solve_with_eft_ir(..., 4)` satisfies all 5 `eq_full_rank_solved`
        // gates across adversarial RHS directions (including `b = [1000, 0, 0]`).
        for rhs in [
            [1000.0, 0.0, 0.0],
            [0.0, 1000.0, 0.0],
            [1000.0, -500.0, 250.0],
            [1e-6, 0.0, 1e-6],
            [0.0, 0.0, 0.0],
        ] {
            let mut x = [0.0f64; 3];
            let res = solver_3x3
                .solve_with_eft_ir(&rhs, &mut x, 4)
                .expect("3x3 EFT-IR solve succeeds");
            assert!(res.converged && x.iter().all(|v| v.is_finite()));
            assert!(res.scaled_residual <= 1e-12);
            assert!(res.forward_error_bound <= 1e-7);
            assert!(
                res.scaled_residual * c_3x3 <= 1e-7,
                "forward-error bound violated for rhs={rhs:?}: res={:e}, c_orig={:e}",
                res.scaled_residual,
                c_3x3
            );
        }

        // 2. Well-conditioned-after-Ruiz kappa ~ 1e6 saddle matrix (n = 4, d = 8):
        //    must pass `certify_qr_eft_ir_universal` AND fail closed on huge `rhs_max_inf`.
        let n_r = 4usize;
        let d_r = 2 * n_r;
        let mut k_ruiz = vec![0.0f64; d_r * d_r];
        let scales = [1.0, 1e2, 1e4, 1e6];
        for i in 0..n_r {
            k_ruiz[i * d_r + i] = scales[i];
            if i + 1 < n_r {
                let off = 0.1 * (scales[i] * scales[i + 1]).sqrt();
                k_ruiz[i * d_r + (i + 1)] = off;
                k_ruiz[(i + 1) * d_r + i] = off;
            }
            let a_ii = scales[i].sqrt();
            k_ruiz[i * d_r + (n_r + i)] = a_ii;
            k_ruiz[(n_r + i) * d_r + i] = a_ii;
            if i + 1 < n_r {
                let a_ij = 0.2 * scales[i + 1].sqrt();
                k_ruiz[(i + 1) * d_r + (n_r + i)] = a_ij;
                k_ruiz[(n_r + i) * d_r + (i + 1)] = a_ij;
            }
        }
        let solver_ruiz =
            RowEquilibratedKktSolver::factor(&k_ruiz, d_r).expect("kappa=1e6 Ruiz saddle factors");
        let c_ruiz = solver_ruiz
            .certify_qr_eft_ir_universal(1e4, 1e10)
            .expect("kappa=1e6 Ruiz-equilibrated saddle must certify universally");
        assert!(
            (1e5..=1e10).contains(&c_ruiz),
            "unexpected c_ruiz={c_ruiz:e}"
        );

        // Overflow guard: huge `rhs_max_inf` MUST strictly fail closed (`None`).
        assert!(
            solver_ruiz
                .certify_qr_eft_ir_universal(1e145, 1e10)
                .is_none(),
            "huge rhs_max_inf must fail closed"
        );
        assert!(
            solver_ruiz
                .certify_qr_eft_ir_universal(f64::INFINITY, 1e10)
                .is_none(),
            "infinite rhs_max_inf must fail closed"
        );
        assert!(
            solver_ruiz
                .certify_qr_eft_ir_universal(f64::NAN, 1e10)
                .is_none(),
            "NaN rhs_max_inf must fail closed"
        );

        // 3. 23D Ruiz-invariant Kahan ill-conditioned saddle matrix (d = 46):
        //    even the nonsingular (un-deflated) Kahan matrix has tiny sigma_min << 1e-7 and
        //    MUST strictly fail closed (`None`), immune to QR diagonal-ratio spoofing!
        let n_k = 23usize;
        let d_k = 2 * n_k;
        let c = 0.85f64;
        let s = (1.0 - c * c).sqrt();
        let mut k_kahan = vec![0.0f64; d_k * d_k];
        for i in 0..n_k {
            k_kahan[i * d_k + i] = 1.0;
            let si = s.powi(i as i32);
            let d_val = si / c;
            k_kahan[i * d_k + (n_k + i)] = d_val;
            k_kahan[(n_k + i) * d_k + i] = d_val;
            for j in (i + 1)..n_k {
                let off_val = -si;
                k_kahan[i * d_k + (n_k + j)] = off_val;
                k_kahan[(n_k + j) * d_k + i] = off_val;
            }
        }
        if let Ok(solver_kahan) = RowEquilibratedKktSolver::factor(&k_kahan, d_k) {
            assert!(
                solver_kahan
                    .certify_qr_eft_ir_universal(10.0, 1e10)
                    .is_none(),
                "23D Ruiz-invariant Kahan matrix must strictly fail closed"
            );
        }
    }

    #[test]
    fn certify_qr_eft_ir_universal_d16_ill_cond_path_c_and_d36_dense_spd() {
        // 1. High-condition saddle regression (`d = 16`, `n = 8, k = 8`, `kappa(H) ~ 6e6`, coupled `A`):
        //    `scale_cond ~ 6e6` causes Path B (`r_inv_ub * sqrt(d) * s_inf_ub * scale_cond`) to
        //    inflate into `~1e9` where `s_ub[4] * c_orig <= 1e-7` is impossible. Path C 106-bit
        //    EFT Banach inverse + aligned `noise_floor_converged` guard must certify cleanly!
        let n_p = 8usize;
        let d_p = 2 * n_p;
        let mut s_p = vec![0.0f64; n_p];
        for (i, slot) in s_p.iter_mut().enumerate() {
            *slot = 6.0e6_f64.powf((i as f64) / (2.0 * ((n_p - 1) as f64)));
        }
        let mut k_pop = vec![0.0f64; d_p * d_p];
        for i in 0..n_p {
            for j in 0..n_p {
                let h0 = if i == j {
                    2.0
                } else if i.abs_diff(j) == 1 {
                    0.3
                } else if i.abs_diff(j) == 2 {
                    0.05
                } else {
                    0.0
                };
                k_pop[i * d_p + j] = s_p[i] * h0 * s_p[j];
            }
            for j in 0..n_p {
                let a0 = if i == j {
                    1.0
                } else if j == i + 1 {
                    0.2
                } else if i == j + 1 {
                    -0.15
                } else {
                    0.0
                };
                let a_ij = a0 * s_p[j];
                k_pop[(n_p + i) * d_p + j] = a_ij;
                k_pop[j * d_p + (n_p + i)] = a_ij;
            }
        }
        let solver_pop =
            RowEquilibratedKktSolver::factor(&k_pop, d_p).expect("d=16 ill-cond saddle factors");
        let c_pop = solver_pop
            .certify_qr_eft_ir_universal(10.0, 1e10)
            .expect("d=16 (kappa(H)~6e6) saddle must certify via Path C + Tier-1");
        assert!(
            (5.0e6..=2.0e8).contains(&c_pop),
            "Path C must tighten d=16 cond_ub well below Path B blowup (got {c_pop:e})"
        );
        let mut rhs_pop = [0.0f64; 16];
        for (i, slot) in rhs_pop.iter_mut().enumerate() {
            *slot = if (i & 1) == 0 { 10.0 } else { -7.5 };
        }
        let mut x_pop = [0.0f64; 16];
        let res_pop = solver_pop
            .solve_with_eft_ir(&rhs_pop, &mut x_pop, 4)
            .expect("d=16 ill-cond EFT-IR solve succeeds");
        assert!(res_pop.converged && x_pop.iter().all(|v| v.is_finite()));
        assert!(res_pop.scaled_residual <= 1e-12);
        assert!(res_pop.forward_error_bound <= 1e-7);
        assert!(
            res_pop.scaled_residual * c_pop <= 1e-7,
            "d=16 ill-cond forward-error bound failed: res={:e}, c_pop={:e}",
            res_pop.scaled_residual,
            c_pop
        );

        // 2. Dense SPD saddle regression (`d = 36`, `n = 18, k = 18`, `kappa(H) ~ 250`,
        //    `rhs_max_inf = 50.0`): Banach-tightened `g_inv_ub` + exact rollback-immunity guard
        //    must certify universally without tripping `m_1` or `s_ub[1]`!
        let n_g = 18usize;
        let d_g = 2 * n_g;
        let mut s_g = vec![0.0f64; n_g];
        for (i, slot) in s_g.iter_mut().enumerate() {
            *slot = 100.0_f64.powf((i as f64) / (2.0 * ((n_g - 1) as f64)));
        }
        let mut k_nnls = vec![0.0f64; d_g * d_g];
        for i in 0..n_g {
            for j in 0..n_g {
                let h0 = 0.35_f64.powi(i.abs_diff(j) as i32) + if i == j { 0.5 } else { 0.0 };
                k_nnls[i * d_g + j] = s_g[i] * h0 * s_g[j];
            }
            k_nnls[(n_g + i) * d_g + i] = -1.0;
            k_nnls[i * d_g + (n_g + i)] = -1.0;
            if i > 0 {
                k_nnls[(n_g + i) * d_g + (i - 1)] = 0.2;
                k_nnls[(i - 1) * d_g + (n_g + i)] = 0.2;
            }
        }
        let solver_nnls =
            RowEquilibratedKktSolver::factor(&k_nnls, d_g).expect("d=36 dense SPD saddle factors");
        let c_nnls = solver_nnls
            .certify_qr_eft_ir_universal(50.0, 1e10)
            .expect("d=36 (kappa(H)~250, rhs=50) saddle must certify via Tier-1");
        assert!(
            (1.0e2..=1.0e7).contains(&c_nnls),
            "unexpected d=36 dense SPD c_nnls={c_nnls:e}"
        );
        let mut rhs_nnls = [0.0f64; 36];
        for (i, slot) in rhs_nnls.iter_mut().enumerate() {
            *slot = if i % 3 == 1 { 50.0 } else { -35.0 };
        }
        let mut x_nnls = [0.0f64; 36];
        let res_nnls = solver_nnls
            .solve_with_eft_ir(&rhs_nnls, &mut x_nnls, 4)
            .expect("d=36 dense SPD EFT-IR solve succeeds");
        assert!(res_nnls.converged && x_nnls.iter().all(|v| v.is_finite()));
        assert!(res_nnls.scaled_residual <= 1e-12);
        assert!(res_nnls.forward_error_bound <= 1e-7);
        assert!(
            res_nnls.scaled_residual * c_nnls <= 1e-7,
            "d=36 dense SPD forward-error bound failed: res={:e}, c_nnls={:e}",
            res_nnls.scaled_residual,
            c_nnls
        );
    }
}
