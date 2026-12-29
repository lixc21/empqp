//! Tier-2 unwhitened QR-nullspace and saddle-point linear KKT solvers with two-stage coarse/EFT-IR execution.
//!
//! # Architectural Boundary
//! Solves unwhitened reduced KKT systems `[H_red, A_A^T; A_A, 0] [z; lam] = [rhs_z; rhs_b]` using
//! column-pivoted Householder QR (`factor_tier2_qr_a_ws`), single-pass reduced Hessian `H_22` factorization
//! (`factor_tier2_qr_h22_ws`), a fast 0-IR coarse `f64` nullspace solver (`solve_kkt_qr_nullspace_coarse_ws`)
//! for early infeasibility/sub-cutoff screening, and full 106-bit coupled EFT-IR (`solve_kkt_qr_nullspace_from_factors_ws`)
//! reusing the already-computed factors. Also extracts minimal `2..=5`-bit dependent inequality circuits
//! into `licq_circuits` whenever Householder QR halts on a rank-deficient active constraint set.
//!
//! # Primary Types & Entry Points
//! - [`Tier2Scratch`], [`Tier2Laws`], & [`QrNullspaceFactors`]: Reusable scratch arenas, solved affine laws, and pre-factored `H_22` state.
//! - [`factor_tier2_qr_a_ws`] & [`factor_tier2_qr_h22_ws`]: Active-constraint QR + `licq_circuit` extraction and `H_22` factorization.
//! - [`solve_kkt_qr_nullspace_coarse_ws`], [`solve_kkt_qr_nullspace_from_factors_ws`], & [`solve_tier2_saddle_ws`]:
//!   Coarse `f64`, full 106-bit EFT-IR nullspace, and equilibrated saddle-point solvers.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, eft_kkt_residual, solve_kkt_eft_ir, two_prod, two_sum};
use empqp_core::linalg::{
    cholesky_lower, cholesky_solve, inv_l_fro2, jacobi_svd, pivoted_qr_into,
    pivoted_qr_or_licq_into, PivotedQr, RowEquilibratedKktSolver,
};
use empqp_core::problem::NormalizedProblem;

use crate::kkt::{overflow_safe_l2, KktWorkspace};
use crate::kkt_mgs_qr::{
    record_licq_circuit_indices, verify_and_record_unwhitened_circuit, CompactCircuit,
    LicqCircuitEntry, MAX_LICQ_SUPP,
};
use crate::presolve::{exact_pow2_shift, f64_unbiased_exp2};

/// Zero-capacity lazy scratch buffers for Tier-2 QR-nullspace and saddle-point solvers.
#[derive(Clone, Debug, Default)]
pub(crate) struct Tier2Scratch {
    pub at_norm: Vec<f64>,
    pub a_row_norms: Vec<f64>,
    pub qr_a: PivotedQr,
    pub q_full: Vec<f64>,
    pub hq2: Vec<f64>,
    pub h22: Vec<f64>,
    pub l_h22: Vec<f64>,
    pub kkt_mat: Vec<f64>,
    pub rhs: Vec<f64>,
    pub sol: Vec<f64>,
    pub var_exp: Vec<i32>,
    pub cc_parent: Vec<usize>,
    pub is_active: Vec<bool>,
    pub row_state: Vec<u8>,
    pub row_tmp: Vec<f64>,
    pub fz_col: Vec<f64>,
    pub dot_abs_fz: Vec<f64>,
    pub dep_v: Vec<f64>,
    pub last_exact_a_svd: Option<f64>,
    pub last_a_sigma_min_lb: f64,
    pub last_const_infeas_kind: Option<crate::kkt::RowKind>,
    pub last_dir_shifts: Vec<f64>,
    pub coarse_g_z: Vec<f64>,
    pub coarse_g_lam: Vec<f64>,
    pub coarse_f_z: Vec<f64>,
    pub coarse_f_lam: Vec<f64>,
    pub coarse_fwd_cols: Vec<f64>,
    pub coarse_stat_err_cols: Vec<f64>,
    pub coarse_dz_ub: Vec<f64>,
    pub laws_g_z: Vec<f64>,
    pub laws_g_lam: Vec<f64>,
    pub laws_f_z: Vec<f64>,
    pub laws_f_lam: Vec<f64>,
    pub laws_fwd_cols: Vec<f64>,
    pub laws_z_fwd_cols: Vec<f64>,
    pub coarse_attempts: u32,
    pub coarse_hits: u32,
    pub coarse_skips: u32,
}

impl Tier2Scratch {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn recycle_laws(&mut self, laws: Tier2Laws) {
        self.laws_g_z = laws.g_z_red;
        self.laws_g_lam = laws.g_lam;
        self.laws_f_z = laws.f_z_red;
        self.laws_f_lam = laws.f_lam;
        self.laws_fwd_cols = laws.fwd_cols;
        self.laws_z_fwd_cols = laws.z_fwd_cols;
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        (self.at_norm.capacity()
            + self.a_row_norms.capacity()
            + self.qr_a.qr.capacity()
            + self.qr_a.tau.capacity()
            + self.q_full.capacity()
            + self.hq2.capacity()
            + self.h22.capacity()
            + self.l_h22.capacity()
            + self.kkt_mat.capacity()
            + self.rhs.capacity()
            + self.sol.capacity()
            + self.row_tmp.capacity()
            + self.fz_col.capacity()
            + self.dot_abs_fz.capacity()
            + self.dep_v.capacity()
            + self.coarse_g_z.capacity()
            + self.coarse_g_lam.capacity()
            + self.coarse_f_z.capacity()
            + self.coarse_f_lam.capacity()
            + self.coarse_fwd_cols.capacity()
            + self.coarse_stat_err_cols.capacity()
            + self.coarse_dz_ub.capacity()
            + self.laws_g_z.capacity()
            + self.laws_g_lam.capacity()
            + self.laws_f_z.capacity()
            + self.laws_f_lam.capacity()
            + self.laws_fwd_cols.capacity()
            + self.laws_z_fwd_cols.capacity()
            + self.last_dir_shifts.capacity())
            * std::mem::size_of::<f64>()
            + (self.qr_a.perm.capacity() + self.cc_parent.capacity()) * std::mem::size_of::<usize>()
            + self.var_exp.capacity() * std::mem::size_of::<i32>()
            + self.is_active.capacity()
            + self.row_state.capacity()
    }
}

pub(crate) struct Tier2Laws {
    pub g_z_red: Vec<f64>,
    pub g_lam: Vec<f64>,
    pub f_z_red: Vec<f64>,
    pub f_lam: Vec<f64>,
    pub fwd_c: f64,
    pub fwd_cols: Vec<f64>,
    pub z_fwd_c: f64,
    pub z_fwd_cols: Vec<f64>,
    pub diag_rcond: f64,
    pub a_svd_ratio: f64,
    pub used_eft_ir: bool,
    pub from_nullspace: bool,
}

pub(crate) enum H22Solver {
    Chol { rcond: f64 },
    Equil(RowEquilibratedKktSolver),
}

pub(crate) struct QrNullspaceFactors {
    pub h22_solver: Option<H22Solver>,
    pub rcond_ns: f64,
    pub eff_rcond: f64,
    pub a_svd_ratio: f64,
    pub a_sigma_min_lb: f64,
    pub h_inf: f64,
    pub h22_inf: f64,
    pub h12_fro: f64,
}

/// Compute `||R^{-1}||_F` for the leading `k x k` upper-triangular factor `R` stored in `qr`
/// (row-major with stride `k`), returning `f64::INFINITY` on zero/non-finite diagonals or overflow.
#[inline]
fn inv_upper_tri_fro_from_qr(qr: &[f64], k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    let mut stack_col = [0.0f64; 64];
    let mut heap_col = Vec::new();
    let col: &mut [f64] = if k <= 64 {
        &mut stack_col[..k]
    } else {
        heap_col.resize(k, 0.0);
        &mut heap_col[..]
    };
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for j in 0..k {
        let diag_j = qr[j * k + j];
        if !diag_j.is_finite() || diag_j == 0.0 {
            return f64::INFINITY;
        }
        col[j] = 1.0 / diag_j;
        for i in (0..j).rev() {
            let mut sum = 0.0f64;
            let row_off = i * k;
            for m in (i + 1)..=j {
                sum = fmadd(qr[row_off + m], col[m], sum);
            }
            let diag_i = qr[row_off + i];
            if !diag_i.is_finite() || diag_i == 0.0 {
                return f64::INFINITY;
            }
            let xi = -sum / diag_i;
            if !xi.is_finite() {
                return f64::INFINITY;
            }
            col[i] = xi;
        }
        for &v in &col[..=j] {
            let av = v.abs();
            if !av.is_finite() {
                return f64::INFINITY;
            }
            if av > 0.0 {
                if av > scale {
                    let r = scale / av;
                    ssq = fmadd(ssq, r * r, 1.0);
                    scale = av;
                } else {
                    let r = av / scale;
                    ssq = fmadd(r, r, ssq);
                }
            }
        }
    }
    if scale == 0.0 {
        0.0
    } else {
        let fro = scale * ssq.sqrt();
        if fro.is_finite() {
            fro
        } else {
            f64::INFINITY
        }
    }
}

/// Neumann-certified lower bound on `sigma_min(A_tilde_A)` from the unit-column QR factor `R`
/// (`||R||_F = sqrt(k)`). Protects against Kahan upper-triangular matrices where diagonal ratios
/// look benign while `sigma_min(R)` decays exponentially; returns `0.0` (fail-closed) when unsafe.
#[inline]
pub(crate) fn compute_qr_sigma_min_lb(qr: &[f64], n: usize, k: usize) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let inv_r_fro = inv_upper_tri_fro_from_qr(qr, k);
    if !inv_r_fro.is_finite() || inv_r_fro <= 0.0 {
        return 0.0;
    }
    let k_sqrt = (k as f64).sqrt();
    let rho_r = ((k + 4) as f64) * f64::EPSILON * k_sqrt * inv_r_fro;
    if !rho_r.is_finite() || rho_r >= 0.5 {
        return 0.0;
    }
    let qr_shift = 16.0 * ((n + k) as f64) * k_sqrt * f64::EPSILON;
    let raw_lb = 0.99 * (1.0 - rho_r) / inv_r_fro;
    if raw_lb > qr_shift {
        raw_lb - qr_shift
    } else {
        0.0
    }
}

/// Cold-path certified lower bound on `sigma_min(A_tilde_act)` for an active inequality set in
/// reduced coordinates (unit-normalized columns of `A_act^T`). Returns `0.0` (fail-closed) if
/// `k > n_red`, any row norm is non-positive/non-finite, or `A_act^T` is rank-deficient.
#[cold]
#[inline(never)]
pub(crate) fn compute_active_a_sigma_min_lb(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    a_ineq_norms: &[f64],
) -> f64 {
    let (n_red, k) = (prob.n_red, active_ineq.len());
    if k == 0 {
        return 1.0;
    }
    if k > n_red {
        return 0.0;
    }
    let mut at_norm = vec![0.0f64; n_red * k];
    for (c, &idx) in active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let nrm = a_ineq_norms
            .get(idx)
            .copied()
            .unwrap_or_else(|| overflow_safe_l2(row));
        if !(nrm > 0.0 && nrm.is_finite()) {
            return 0.0;
        }
        let inv = 1.0 / nrm;
        for i in 0..n_red {
            at_norm[i * k + c] = row[i] * inv;
        }
    }
    let mut qr = PivotedQr::default();
    pivoted_qr_into(&at_norm, n_red, k, 1e-15, &mut qr);
    if qr.rank < k {
        return 0.0;
    }
    compute_qr_sigma_min_lb(&qr.qr, n_red, k)
}

/// Compute exact power-of-two Sylvester-congruence variable-scaling exponents `col_exp[j]`
/// from `diag(H_red)` (`2^{2 e_j} H_jj ~ O(1)`). Returns `None` when `H_red` is missing,
/// has zero diagonal entries, or spans fewer than 4 exponent bits (`< 2^8` diagonal ratio),
/// ensuring isotropic rank-deficient constraint blocks (`H = I`) strictly fail closed.
#[cold]
#[inline(never)]
fn compute_multiscale_col_exps(prob: &NormalizedProblem<'_>) -> Option<Vec<i32>> {
    let n_red = prob.n_red;
    if n_red < 2 || prob.h_red.len() != n_red * n_red {
        return None;
    }
    let mut col_exp = vec![0i32; n_red];
    let mut min_e = i32::MAX;
    let mut max_e = i32::MIN;
    for j in 0..n_red {
        let h_jj = prob.h_red[j * n_red + j].abs();
        if !(h_jj > 0.0 && h_jj.is_finite()) {
            return None;
        }
        let e = (-f64_unbiased_exp2(h_jj).div_euclid(2)).clamp(-500, 500);
        col_exp[j] = e;
        min_e = min_e.min(e);
        max_e = max_e.max(e);
    }
    if max_e - min_e >= 4 {
        Some(col_exp)
    } else {
        None
    }
}

/// Exact power-of-two shift rejecting both overflow and nonzero subnormal/zero underflow.
#[inline]
fn checked_pow2_shift(x: f64, e: i32) -> Option<f64> {
    if x == 0.0 {
        return Some(0.0);
    }
    let v = exact_pow2_shift(x, e);
    (v.is_finite() && v.abs() >= f64::MIN_POSITIVE).then_some(v)
}

/// Cold-path exact power-of-two column-balanced singular-value ratio `sigma_min / sigma_max` of
/// `(A_{ineq, A} D_z)^T` (with unit-normalized columns). Because `D_z = diag(2^{e_j})` is strictly
/// positive diagonal, `rank(A_A D_z) == rank(A_A)` identically while restoring `O(1)` conditioning
/// on cross-scale oblique SPD vertices.
#[cold]
#[inline(never)]
fn try_col_balanced_a_svd_ratio(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
) -> Option<f64> {
    let n_red = prob.n_red;
    let k = active_ineq.len();
    if k < 2 || k > n_red || n_red < 2 {
        return None;
    }
    let col_exp = compute_multiscale_col_exps(prob)?;
    let mut at_bal = vec![0.0f64; n_red * k];
    let mut row_bal = vec![0.0f64; n_red];
    for (c, &idx) in active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        for i in 0..n_red {
            row_bal[i] = checked_pow2_shift(row[i], col_exp[i])?;
        }
        let nrm = overflow_safe_l2(&row_bal);
        if !(nrm > 0.0 && nrm.is_finite()) {
            return None;
        }
        let inv = 1.0 / nrm;
        for i in 0..n_red {
            at_bal[i * k + c] = if inv.is_finite() {
                row_bal[i] * inv
            } else {
                row_bal[i] / nrm
            };
        }
    }
    let svd = jacobi_svd(&at_bal, n_red, k);
    let s0 = svd.s.first().copied().unwrap_or(0.0);
    let s_last = svd.s.last().copied().unwrap_or(0.0);
    if s0 > 0.0 && s_last.is_finite() {
        Some(s_last / s0)
    } else {
        None
    }
}

/// Exact directional dual sensitivity shifts `shift_out[r]` (in unnormalized `lam_r` units)
/// for Tier-2 / EFT-IR systems via column-pivoted Householder QR of row-normalized `A_act^T`:
/// `A_hat^T P = Q_1 R  =>  Delta lam_tilde(theta) = -P R^{-1} Q_1^T (r_c + M dtheta + e(theta))`.
///
/// Tightly resolves directional cancellation (e.g. large `f64` multiplier rounding along the
/// dominant singular direction of `A_act^T` without multiplying it by `1 / sigma_min`), while
/// remaining 100% rigorous via Neumann-certified `R^{-1}` row norms and exact posteriori `R`
/// residuals. Falls back to exact power-of-two variable-equilibrated QR when unscaled `A_act^T`
/// is multiscale ill-conditioned. Returns `Some(max_r (shift_out[r] * ||a_r||_2))` or `None`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tier2_directional_dual_shifts(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    a_ineq_norms: &[f64],
    r_c: &[f64],
    r_m: &[f64],
    export_eta: &[f64],
    r_b: f64,
    shift_out: &mut [f64],
) -> Option<f64> {
    let unscaled = compute_tier2_directional_dual_shifts_inner(
        prob,
        active_ineq,
        a_ineq_norms,
        r_c,
        r_m,
        export_eta,
        r_b,
        None,
        shift_out,
    );
    let k = active_ineq.len();
    let n_red = prob.n_red;
    // Strictly restrict `D_z` variable equilibration to square full-rank systems (`k == n_red`),
    // where `(D_z A_act^T)^{-1} (D_z r) == (A_act^T)^{-1} r` is an exact algebraic identity with
    // zero orthogonal complement. For overdetermined `k < n_red`, a `D_z`-weighted pseudoinverse
    // differs from unweighted least-squares dual recovery and must never substitute for it.
    if k == 0 || k != n_red || n_red <= 1 {
        return unscaled;
    }
    if let Some(u_base) = unscaled {
        if u_base <= 1e-12 {
            return Some(u_base);
        }
    }
    if let Some(col_exp) = compute_multiscale_col_exps(prob) {
        let mut bal_shifts = vec![f64::INFINITY; k];
        if let Some(b_base) = compute_tier2_directional_dual_shifts_inner(
            prob,
            active_ineq,
            a_ineq_norms,
            r_c,
            r_m,
            export_eta,
            r_b,
            Some(&col_exp),
            &mut bal_shifts,
        ) {
            if unscaled.is_none_or(|u_base| b_base < u_base) {
                shift_out[..k].copy_from_slice(&bal_shifts);
                return Some(b_base);
            }
        }
    }
    unscaled
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compute_tier2_directional_dual_shifts_inner(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    a_ineq_norms: &[f64],
    r_c: &[f64],
    r_m: &[f64],
    export_eta: &[f64],
    r_b: f64,
    col_exp: Option<&[i32]>,
    shift_out: &mut [f64],
) -> Option<f64> {
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, active_ineq.len());
    if k == 0 {
        return Some(0.0);
    }
    if k > n_red
        || r_c.len() != n_red
        || r_m.len() != n_red * p_eff
        || export_eta.len() != n_red
        || shift_out.len() != k
        || !r_b.is_finite()
        || r_b < 0.0
    {
        return None;
    }
    let mut at_norm = vec![0.0f64; n_red * k];
    let mut orig_nrms = vec![0.0f64; k];
    let mut row_nrms = vec![0.0f64; k];
    let mut row_bal = if col_exp.is_some() {
        vec![0.0f64; n_red]
    } else {
        Vec::new()
    };
    for (c, &idx) in active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let orig_nrm = a_ineq_norms
            .get(idx)
            .copied()
            .unwrap_or_else(|| overflow_safe_l2(row));
        if !(orig_nrm > 0.0 && orig_nrm.is_finite()) {
            return None;
        }
        orig_nrms[c] = orig_nrm;
        if let Some(ce) = col_exp {
            for i in 0..n_red {
                row_bal[i] = checked_pow2_shift(row[i], ce[i])?;
            }
            let nrm = overflow_safe_l2(&row_bal);
            if !(nrm > 0.0 && nrm.is_finite()) {
                return None;
            }
            row_nrms[c] = nrm;
            let inv = 1.0 / nrm;
            for i in 0..n_red {
                at_norm[i * k + c] = if inv.is_finite() {
                    row_bal[i] * inv
                } else {
                    row_bal[i] / nrm
                };
            }
        } else {
            row_nrms[c] = orig_nrm;
            let inv = 1.0 / orig_nrm;
            for i in 0..n_red {
                at_norm[i * k + c] = row[i] * inv;
            }
        }
    }
    let mut qr = PivotedQr::default();
    pivoted_qr_into(&at_norm, n_red, k, 1e-15, &mut qr);
    if qr.rank < k {
        return None;
    }

    // Compute `R^{-1}` row-wise L2 norms + Neumann contraction factor `rho_r < 0.5`.
    let mut inv_r = vec![0.0f64; k * k];
    for j in 0..k {
        let diag_j = qr.qr[j * k + j];
        if !diag_j.is_finite() || diag_j == 0.0 {
            return None;
        }
        inv_r[j * k + j] = 1.0 / diag_j;
        for i in (0..j).rev() {
            let mut sum = 0.0f64;
            let row_off = i * k;
            for m in (i + 1)..=j {
                sum = fmadd(qr.qr[row_off + m], inv_r[m * k + j], sum);
            }
            let diag_i = qr.qr[row_off + i];
            if !diag_i.is_finite() || diag_i == 0.0 {
                return None;
            }
            let xi = -sum / diag_i;
            if !xi.is_finite() {
                return None;
            }
            inv_r[row_off + j] = xi;
        }
    }
    let inv_r_fro = overflow_safe_l2(&inv_r);
    let k_sqrt = (k as f64).sqrt();
    let rho_r = ((k + 4) as f64) * f64::EPSILON * k_sqrt * inv_r_fro;
    if !inv_r_fro.is_finite() || inv_r_fro <= 0.0 || !rho_r.is_finite() || rho_r >= 0.5 {
        return None;
    }
    let qr_shift = 16.0 * ((n_red + k) as f64) * k_sqrt * f64::EPSILON;
    let inv_r_fro_cert = inv_r_fro / (1.0 - rho_r);
    let beta = inv_r_fro_cert * qr_shift;
    if !inv_r_fro_cert.is_finite() || !beta.is_finite() || beta >= 0.5 {
        return None;
    }
    let cert_fac = 1.01 / (1.0 - rho_r);
    let mut inv_r_row_l2_cert = vec![0.0f64; k];
    for i in 0..k {
        let rl2 = overflow_safe_l2(&inv_r[i * k + i..(i + 1) * k]);
        if !rl2.is_finite() {
            return None;
        }
        inv_r_row_l2_cert[i] = rl2 * cert_fac;
    }

    let mut tmp = vec![0.0f64; n_red];
    let mut res_r = vec![0.0f64; k];
    let mut dy_r = vec![0.0f64; k];
    let backsolve_r_with_ir = |q_rhs: &[f64],
                               y_out: &mut [f64],
                               res_buf: &mut [f64],
                               dy_buf: &mut [f64]|
     -> Option<f64> {
        for i in (0..k).rev() {
            let mut s = q_rhs[i];
            let row_off = i * k;
            for c in (i + 1)..k {
                s = fmadd(-qr.qr[row_off + c], y_out[c], s);
            }
            let yi = s / qr.qr[row_off + i];
            if !yi.is_finite() {
                return None;
            }
            y_out[i] = yi;
        }
        // One EFT residual refinement step on `R y = q_rhs`.
        for i in 0..k {
            let (ry_hi, ry_lo) = eft_dot(&qr.qr[i * k + i..(i + 1) * k], &y_out[i..k]);
            let (s, e) = two_sum(q_rhs[i], -ry_hi);
            res_buf[i] = s + (e - ry_lo);
        }
        for i in (0..k).rev() {
            let mut s = res_buf[i];
            let row_off = i * k;
            for c in (i + 1)..k {
                s = fmadd(-qr.qr[row_off + c], dy_buf[c], s);
            }
            let di = s / qr.qr[row_off + i];
            if !di.is_finite() {
                return None;
            }
            dy_buf[i] = di;
        }
        for i in 0..k {
            let ny = y_out[i] + dy_buf[i];
            if !ny.is_finite() {
                return None;
            }
            y_out[i] = ny;
        }
        // Exact posteriori residual `||q_rhs - R y||_2`.
        for i in 0..k {
            let (ry_hi, ry_lo) = eft_dot(&qr.qr[i * k + i..(i + 1) * k], &y_out[i..k]);
            let (s, e) = two_sum(q_rhs[i], -ry_hi);
            res_buf[i] = s + (e - ry_lo);
        }
        let res_l2 = overflow_safe_l2(res_buf);
        res_l2.is_finite().then_some(res_l2)
    };

    // Apply `Q_1^T` to `D_z r_c` and solve `R y_c = Q_1^T (D_z r_c)`.
    if let Some(ce) = col_exp {
        for i in 0..n_red {
            tmp[i] = checked_pow2_shift(r_c[i], ce[i])?;
        }
    } else {
        tmp.copy_from_slice(r_c);
    }
    let rc_l2 = overflow_safe_l2(&tmp);
    for s in 0..k {
        let beta = qr.tau[s];
        if beta == 0.0 {
            continue;
        }
        let mut dot = tmp[s];
        for i in (s + 1)..n_red {
            dot = fmadd(qr.qr[i * k + s], tmp[i], dot);
        }
        let sc = beta * dot;
        tmp[s] -= sc;
        for i in (s + 1)..n_red {
            tmp[i] = fmadd(-sc, qr.qr[i * k + s], tmp[i]);
        }
    }
    let q2_rc_l2 = if k < n_red {
        overflow_safe_l2(&tmp[k..n_red])
    } else {
        0.0
    };
    let mut y_c = vec![0.0f64; k];
    let res_c_l2 = backsolve_r_with_ir(&tmp[..k], &mut y_c, &mut res_r, &mut dy_r)?;

    // Apply `Q_1^T` to each slope column `D_z r_m[:, t]` and solve `R y_m[:, t] = Q_1^T (D_z r_m[:, t])`.
    let mut y_m_cols = vec![0.0f64; k * p_eff];
    let mut y_col = vec![0.0f64; k];
    let mut res_m_sq = 0.0f64;
    let mut q2_rm_sq = 0.0f64;
    let mut rm_sq = 0.0f64;
    for t in 0..p_eff {
        if let Some(ce) = col_exp {
            for i in 0..n_red {
                tmp[i] = checked_pow2_shift(r_m[i * p_eff + t], ce[i])?;
            }
        } else {
            for i in 0..n_red {
                tmp[i] = r_m[i * p_eff + t];
            }
        }
        let col_l2 = overflow_safe_l2(&tmp);
        rm_sq = fmadd(col_l2, col_l2, rm_sq);
        for s in 0..k {
            let beta_h = qr.tau[s];
            if beta_h == 0.0 {
                continue;
            }
            let mut dot = tmp[s];
            for i in (s + 1)..n_red {
                dot = fmadd(qr.qr[i * k + s], tmp[i], dot);
            }
            let sc = beta_h * dot;
            tmp[s] -= sc;
            for i in (s + 1)..n_red {
                tmp[i] = fmadd(-sc, qr.qr[i * k + s], tmp[i]);
            }
        }
        if k < n_red {
            let q2_t = overflow_safe_l2(&tmp[k..n_red]);
            q2_rm_sq = fmadd(q2_t, q2_t, q2_rm_sq);
        }
        let res_t = backsolve_r_with_ir(&tmp[..k], &mut y_col, &mut res_r, &mut dy_r)?;
        res_m_sq = fmadd(res_t, res_t, res_m_sq);
        for j in 0..k {
            y_m_cols[j * p_eff + t] = y_col[j];
        }
    }
    let res_m_fro = res_m_sq.sqrt();
    let q2_rm_fro = q2_rm_sq.sqrt();
    let rm_fro = rm_sq.sqrt();
    let eta_l2 = if let Some(ce) = col_exp {
        for i in 0..n_red {
            tmp[i] = checked_pow2_shift(export_eta[i], ce[i])?;
        }
        overflow_safe_l2(&tmp)
    } else {
        overflow_safe_l2(export_eta)
    };
    if !res_m_fro.is_finite()
        || !q2_rc_l2.is_finite()
        || !q2_rm_fro.is_finite()
        || !rc_l2.is_finite()
        || !rm_fro.is_finite()
        || !eta_l2.is_finite()
    {
        return None;
    }
    // Complete perturbed normal-equations closure (Wedin / Higham): covers both `Delta A`
    // forward drift `qr_shift * x_l2_ub` and overdetermined `Q_2^T v` leakage `beta * r_ls_ub`.
    let q_apply_err = 16.0 * ((n_red + k) as f64) * f64::EPSILON * (rc_l2 + r_b * rm_fro);
    let qr_back_err = q_apply_err + res_c_l2 + r_b * res_m_fro;
    let y_l2_ub = overflow_safe_l2(&y_c)
        + r_b * overflow_safe_l2(&y_m_cols)
        + inv_r_fro_cert * (eta_l2 + qr_back_err);
    let q2_v_ub = if k < n_red {
        q2_rc_l2 + r_b * q2_rm_fro + eta_l2 + q_apply_err
    } else {
        0.0
    };
    let r_ls_ub = q2_v_ub + qr_shift * y_l2_ub;
    let x_l2_ub = (y_l2_ub + inv_r_fro_cert * beta * r_ls_ub) / (1.0 - beta);
    let extra_rhs_err =
        eta_l2 + qr_back_err + qr_shift * x_l2_ub + if k < n_red { beta * r_ls_ub } else { 0.0 };
    if !y_l2_ub.is_finite()
        || !r_ls_ub.is_finite()
        || !x_l2_ub.is_finite()
        || !extra_rhs_err.is_finite()
    {
        return None;
    }
    let mut max_tilde = 0.0f64;
    for j in 0..k {
        let orig_r = qr.perm[j];
        let ym_l2 = overflow_safe_l2(&y_m_cols[j * p_eff..(j + 1) * p_eff]);
        let shift_tilde = y_c[j].abs() + r_b * ym_l2 + inv_r_row_l2_cert[j] * extra_rhs_err;
        let a_nrm = row_nrms[orig_r];
        let shift_r = shift_tilde / a_nrm;
        let report_tilde = if col_exp.is_some() {
            shift_r * orig_nrms[orig_r]
        } else {
            shift_tilde
        };
        if !shift_tilde.is_finite() || !shift_r.is_finite() || !report_tilde.is_finite() {
            return None;
        }
        shift_out[orig_r] = shift_r;
        if report_tilde > max_tilde {
            max_tilde = report_tilde;
        }
    }
    Some(max_tilde)
}

/// Zero-allocation orthogonal factor `Q` (`m x m` row-major) extraction into `out_q`.
pub(crate) fn qr_extract_q_into(qr: &PivotedQr, out_q: &mut Vec<f64>) {
    let m = qr.m;
    let k_max = qr.m.min(qr.n);
    out_q.resize(m * m, 0.0);
    out_q.fill(0.0);
    for i in 0..m {
        out_q[i * m + i] = 1.0;
    }
    for k in (0..k_max).rev() {
        let beta = qr.tau[k];
        if beta == 0.0 {
            continue;
        }
        for col in k..m {
            let mut dot = out_q[k * m + col];
            for i in (k + 1)..m {
                dot = fmadd(qr.qr[i * qr.n + k], out_q[i * m + col], dot);
            }
            let scale = beta * dot;
            out_q[k * m + col] -= scale;
            for i in (k + 1)..m {
                out_q[i * m + col] = fmadd(-scale, qr.qr[i * qr.n + k], out_q[i * m + col]);
            }
        }
    }
}

/// Apply `Q_1` (`n x k`) to `y1` (`k`) into `z_out` (`n`), using implicit Householder reflectors when `m2 == 0`.
#[inline]
fn qr_apply_q1_into(qr: &PivotedQr, q_full: &[f64], m2: usize, y1: &[f64], z_out: &mut [f64]) {
    let n = qr.m;
    let k = qr.n;
    if m2 == 0 {
        z_out[..k].copy_from_slice(&y1[..k]);
        for s in (0..k).rev() {
            let beta = qr.tau[s];
            if beta == 0.0 {
                continue;
            }
            let mut dot = z_out[s];
            for i in (s + 1)..k {
                dot = fmadd(qr.qr[i * k + s], z_out[i], dot);
            }
            let scale = beta * dot;
            z_out[s] -= scale;
            for i in (s + 1)..k {
                z_out[i] = fmadd(-scale, qr.qr[i * k + s], z_out[i]);
            }
        }
    } else {
        let q_slice = &q_full[..n * n];
        for i in 0..n {
            let q_row = &q_slice[i * n..i * n + k];
            z_out[i] = (0..k).fold(0.0f64, |s, j| fmadd(q_row[j], y1[j], s));
        }
    }
}

/// Apply `Q_1^T` (`k x n`) to `rz` (`n`) into `q1_out` (`k`), using implicit Householder reflectors when `m2 == 0`.
#[inline]
fn qr_apply_q1t_into(qr: &PivotedQr, q_full: &[f64], m2: usize, rz: &[f64], q1_out: &mut [f64]) {
    let n = qr.m;
    let k = qr.n;
    if m2 == 0 {
        q1_out[..k].copy_from_slice(&rz[..k]);
        for s in 0..k {
            let beta = qr.tau[s];
            if beta == 0.0 {
                continue;
            }
            let mut dot = q1_out[s];
            for i in (s + 1)..k {
                dot = fmadd(qr.qr[i * k + s], q1_out[i], dot);
            }
            let scale = beta * dot;
            q1_out[s] -= scale;
            for i in (s + 1)..k {
                q1_out[i] = fmadd(-scale, qr.qr[i * k + s], q1_out[i]);
            }
        }
    } else {
        let q_slice = &q_full[..n * n];
        for j in 0..k {
            q1_out[j] = (0..n).fold(0.0f64, |s, i| fmadd(q_slice[i * n + j], rz[i], s));
        }
    }
}

/// Compute exact unit-row singular value ratio `sigma_min / sigma_max` of `A_{ineq, A}^T`.
pub(crate) fn compute_exact_unit_a_svd_ratio(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    tier2: &mut Tier2Scratch,
) -> f64 {
    let n_red = prob.n_red;
    let k = active_ineq.len();
    if k == 0 {
        return 1.0;
    }
    if k > n_red || n_red == 0 {
        return 0.0;
    }
    tier2.at_norm.resize(n_red * k, 0.0);
    for (c, &idx) in active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let nrm = crate::kkt_precomp::overflow_safe_l2(row);
        if nrm <= 0.0 || !nrm.is_finite() {
            return 0.0;
        }
        let inv = 1.0 / nrm;
        for i in 0..n_red {
            tier2.at_norm[i * k + c] = row[i] * inv;
        }
    }
    if k == 1 {
        return 1.0;
    }
    let svd = jacobi_svd(&tier2.at_norm[..n_red * k], n_red, k);
    let s0 = svd.s.first().copied().unwrap_or(0.0);
    let s_last = svd.s.last().copied().unwrap_or(0.0);
    let unscaled = if s0 > 0.0 { s_last / s0 } else { 0.0 };
    if unscaled < 1e-10 {
        if let Some(bal) = try_col_balanced_a_svd_ratio(prob, active_ineq) {
            return unscaled.max(bal);
        }
    }
    unscaled
}

/// Extract minimal dependent inequality subset (`2..=12` bits) from `tier2.qr_a` halted at `rank = r < k`.
pub(crate) fn try_extract_qr_licq_circuit(
    prob: &NormalizedProblem<'_>,
    a_ineq_norms: &[f64],
    active_ineq: &[usize],
    r: usize,
    tier2: &mut Tier2Scratch,
    licq64: &mut Vec<u64>,
    licq_compact: &mut Vec<CompactCircuit>,
) -> Option<LicqCircuitEntry> {
    let k = active_ineq.len();
    if r == 0 || r >= k || tier2.qr_a.perm.len() < k || tier2.qr_a.qr.len() < r * k + k {
        return None;
    }
    tier2.dep_v.resize(r, 0.0);
    for i in (0..r).rev() {
        let mut s = tier2.qr_a.qr[i * k + r];
        for j in (i + 1)..r {
            s = fmadd(-tier2.qr_a.qr[i * k + j], tier2.dep_v[j], s);
        }
        let diag = tier2.qr_a.qr[i * k + i];
        if !diag.is_finite() || diag.abs() <= 1e-15 {
            return None;
        }
        tier2.dep_v[i] = s / diag;
    }

    let mut supp_idx = [0usize; MAX_LICQ_SUPP];
    let mut supp_v = [0.0f64; MAX_LICQ_SUPP];
    let mut supp_len = 0usize;
    for i in 0..r {
        let vi = tier2.dep_v[i];
        if !vi.is_finite() {
            return None;
        }
        if vi.abs() > 1e-11 {
            if supp_len >= MAX_LICQ_SUPP {
                return None;
            }
            supp_idx[supp_len] = active_ineq[tier2.qr_a.perm[i]];
            supp_v[supp_len] = vi;
            supp_len += 1;
        }
    }
    if supp_len > 0 {
        let dep_ineq = active_ineq[tier2.qr_a.perm[r]];
        return verify_and_record_unwhitened_circuit(
            prob,
            a_ineq_norms,
            dep_ineq,
            &supp_idx[..supp_len],
            Some(&supp_v[..supp_len]),
            licq64,
            licq_compact,
        )
        .1;
    }
    None
}

/// Equilibrate `A_{ineq, A}^T` (`n_red x k`) and compute pivoted QR (+ SVD check on `[1e-13, 1e-10]` if `strict_licq`).
pub(crate) fn factor_tier2_qr_a_ws(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    strict_licq: bool,
    tol: f64,
    tier2: &mut Tier2Scratch,
) -> Option<f64> {
    factor_tier2_qr_a_with_circuits_ws(prob, None, active_ineq, strict_licq, tol, tier2, None).ok()
}

/// Equilibrate `A_{ineq, A}^T` (`n_red x k`), compute pivoted QR, and optionally record minimal `licq_circuits`.
pub(crate) fn factor_tier2_qr_a_with_circuits_ws(
    prob: &NormalizedProblem<'_>,
    a_ineq_norms_opt: Option<&[f64]>,
    active_ineq: &[usize],
    strict_licq: bool,
    tol: f64,
    tier2: &mut Tier2Scratch,
    mut licq_out: Option<(&mut Vec<u64>, &mut Vec<CompactCircuit>)>,
) -> Result<f64, Option<LicqCircuitEntry>> {
    let n_red = prob.n_red;
    let k = active_ineq.len();
    tier2.last_exact_a_svd = None;
    tier2.last_a_sigma_min_lb = 0.0;
    tier2.a_row_norms.resize(k, 1.0);
    if k == 0 {
        tier2.last_exact_a_svd = Some(1.0);
        tier2.last_a_sigma_min_lb = 1.0;
        return Ok(1.0);
    }
    tier2.at_norm.resize(n_red * k, 0.0);
    for (c, &idx) in active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let nrm = a_ineq_norms_opt.map_or_else(|| overflow_safe_l2(row), |norms| norms[idx]);
        if nrm <= 0.0 || !nrm.is_finite() {
            let mut recorded = None;
            if nrm == 0.0 {
                if let Some((ref mut c64, ref mut ccomp)) = licq_out {
                    recorded = record_licq_circuit_indices(c64, ccomp, prob.m_ineq, &[idx]);
                }
            }
            return Err(recorded);
        }
        tier2.a_row_norms[c] = nrm;
        let inv = 1.0 / nrm;
        for i in 0..n_red {
            tier2.at_norm[i * k + c] = row[i] * inv;
        }
    }

    if strict_licq {
        if !pivoted_qr_or_licq_into(
            &tier2.at_norm[..n_red * k],
            n_red,
            k,
            tol,
            tol,
            &mut tier2.qr_a,
        ) {
            if let Some(bal_ratio) = try_col_balanced_a_svd_ratio(prob, active_ineq) {
                if bal_ratio >= 1e-12 {
                    tier2.qr_a.rank = 0;
                    tier2.last_exact_a_svd = Some(bal_ratio);
                    tier2.last_a_sigma_min_lb = 0.0;
                    return Ok(bal_ratio);
                }
            }
            let recorded = if let (Some(norms), Some((c64, ccomp))) = (a_ineq_norms_opt, licq_out) {
                let r = tier2.qr_a.rank;
                try_extract_qr_licq_circuit(prob, norms, active_ineq, r, tier2, c64, ccomp)
            } else {
                None
            };
            return Err(recorded);
        }
    } else {
        pivoted_qr_into(&tier2.at_norm[..n_red * k], n_red, k, tol, &mut tier2.qr_a);
        if tier2.qr_a.rank < k {
            if let Some(bal_ratio) = try_col_balanced_a_svd_ratio(prob, active_ineq) {
                if bal_ratio >= 1e-12 {
                    tier2.qr_a.rank = 0;
                    tier2.last_exact_a_svd = Some(bal_ratio);
                    tier2.last_a_sigma_min_lb = 0.0;
                    return Ok(bal_ratio);
                }
            }
            return Err(None);
        }
    }

    if tier2.qr_a.rank < k {
        if let Some(bal_ratio) = try_col_balanced_a_svd_ratio(prob, active_ineq) {
            if bal_ratio >= 1e-12 {
                tier2.qr_a.rank = 0;
                tier2.last_exact_a_svd = Some(bal_ratio);
                tier2.last_a_sigma_min_lb = 0.0;
                return Ok(bal_ratio);
            }
        }
        let recorded = if let (Some(norms), Some((c64, ccomp))) = (a_ineq_norms_opt, licq_out) {
            let r = tier2.qr_a.rank;
            try_extract_qr_licq_circuit(prob, norms, active_ineq, r, tier2, c64, ccomp)
        } else {
            None
        };
        return Err(recorded);
    }

    let r00 = tier2.qr_a.qr[0].abs();
    let r_last = tier2.qr_a.qr[(k - 1) * k + (k - 1)].abs();
    let coarse_ratio = if r00 > 0.0 { r_last / r00 } else { 0.0 };
    let mut a_sigma_min_lb = compute_qr_sigma_min_lb(&tier2.qr_a.qr, n_red, k);
    let mut a_svd_ratio = coarse_ratio.min(a_sigma_min_lb.max(0.0));
    if k == 1 && r00 > 0.0 {
        tier2.last_exact_a_svd = Some(1.0);
        a_svd_ratio = 1.0;
    }
    if strict_licq {
        if coarse_ratio < 1e-13 {
            if let Some(bal_ratio) = try_col_balanced_a_svd_ratio(prob, active_ineq) {
                if bal_ratio >= 1e-12 {
                    tier2.qr_a.rank = 0;
                    tier2.last_exact_a_svd = Some(bal_ratio);
                    tier2.last_a_sigma_min_lb = 0.0;
                    return Ok(bal_ratio);
                }
            }
            let recorded = if let (Some(norms), Some((c64, ccomp))) = (a_ineq_norms_opt, licq_out) {
                if k >= 2 {
                    try_extract_qr_licq_circuit(prob, norms, active_ineq, k - 1, tier2, c64, ccomp)
                } else {
                    None
                }
            } else {
                None
            };
            tier2.last_a_sigma_min_lb = 0.0;
            return Err(recorded);
        }
        if coarse_ratio < 1e-7 || a_sigma_min_lb < 1e-7 {
            let svd = jacobi_svd(&tier2.at_norm[..n_red * k], n_red, k);
            let s0 = svd.s.first().copied().unwrap_or(0.0);
            let s_last = svd.s.last().copied().unwrap_or(0.0);
            a_svd_ratio = if s0 > 0.0 { s_last / s0 } else { 0.0 };
            tier2.last_exact_a_svd = Some(a_svd_ratio);
            if a_sigma_min_lb > 0.0 && s_last.is_finite() {
                a_sigma_min_lb = a_sigma_min_lb.min(s_last);
            }
            if a_svd_ratio < 1e-12 {
                if let Some(bal_ratio) = try_col_balanced_a_svd_ratio(prob, active_ineq) {
                    if bal_ratio >= 1e-12 {
                        tier2.qr_a.rank = 0;
                        tier2.last_exact_a_svd = Some(bal_ratio);
                        tier2.last_a_sigma_min_lb = 0.0;
                        return Ok(bal_ratio);
                    }
                }
                let recorded =
                    if let (Some(norms), Some((c64, ccomp))) = (a_ineq_norms_opt, licq_out) {
                        if k >= 2 {
                            try_extract_qr_licq_circuit(
                                prob,
                                norms,
                                active_ineq,
                                k - 1,
                                tier2,
                                c64,
                                ccomp,
                            )
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                tier2.last_a_sigma_min_lb = 0.0;
                return Err(recorded);
            }
        }
    }
    tier2.last_a_sigma_min_lb = a_sigma_min_lb;
    Ok(a_svd_ratio)
}

/// Extract `Q` from `tier2.qr_a` and factor reduced Hessian `H_22 = Q_2^T H_red Q_2` once into `tier2`.
pub(crate) fn factor_tier2_qr_h22_ws(
    prob: &NormalizedProblem<'_>,
    k: usize,
    a_svd_ratio: f64,
    tier2: &mut Tier2Scratch,
) -> Result<QrNullspaceFactors, String> {
    let n = prob.n_red;
    if tier2.qr_a.rank < k || k > n {
        return Err("QR nullspace: A_A rank deficient".to_string());
    }
    let m2 = n - k;
    let h_diag = crate::kkt::is_h_red_diag(prob);

    let (h22_solver, rcond_ns, h22_inf, h12_fro) = if m2 > 0 {
        qr_extract_q_into(&tier2.qr_a, &mut tier2.q_full);
        tier2.hq2.resize(n * m2, 0.0);
        if h_diag {
            for i in 0..n {
                let h_ii = prob.h_red[i * n + i];
                let q_row = &tier2.q_full[i * n + k..i * n + n];
                let hq_row = &mut tier2.hq2[i * m2..(i + 1) * m2];
                for j in 0..m2 {
                    hq_row[j] = h_ii * q_row[j];
                }
            }
        } else {
            for i in 0..n {
                let h_row = &prob.h_red[i * n..(i + 1) * n];
                for j in 0..m2 {
                    tier2.hq2[i * m2 + j] = (0..n).fold(0.0f64, |s, l| {
                        fmadd(h_row[l], tier2.q_full[l * n + (k + j)], s)
                    });
                }
            }
        }
        let mut h12_fro2 = 0.0f64;
        for i in 0..k {
            for j in 0..m2 {
                let s = (0..n).fold(0.0f64, |acc, l| {
                    fmadd(tier2.q_full[l * n + i], tier2.hq2[l * m2 + j], acc)
                });
                h12_fro2 = fmadd(s, s, h12_fro2);
            }
        }
        let h12_fro_v = h12_fro2.sqrt();
        tier2.h22.resize(m2 * m2, 0.0);
        for i in 0..m2 {
            for j in 0..=i {
                let s = (0..n).fold(0.0f64, |acc, l| {
                    fmadd(tier2.q_full[l * n + (k + i)], tier2.hq2[l * m2 + j], acc)
                });
                tier2.h22[i * m2 + j] = s;
                tier2.h22[j * m2 + i] = s;
            }
        }
        let h22_inf_v = (0..m2)
            .map(|i| {
                tier2.h22[i * m2..(i + 1) * m2]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
            })
            .fold(0.0f64, f64::max);
        tier2.l_h22.resize(m2 * m2, 0.0);
        let solver =
            if cholesky_lower(&tier2.h22[..m2 * m2], m2, &mut tier2.l_h22[..m2 * m2]).is_ok() {
                let cond_ub = (h22_inf_v * inv_l_fro2(&tier2.l_h22[..m2 * m2], m2)).max(1.0);
                if cond_ub.is_finite() && cond_ub <= 1e11 {
                    H22Solver::Chol {
                        rcond: (1.0 / cond_ub).max(1e-15),
                    }
                } else {
                    H22Solver::Equil(RowEquilibratedKktSolver::factor(&tier2.h22[..m2 * m2], m2)?)
                }
            } else {
                H22Solver::Equil(RowEquilibratedKktSolver::factor(&tier2.h22[..m2 * m2], m2)?)
            };
        let rc = match &solver {
            H22Solver::Chol { rcond } => *rcond,
            H22Solver::Equil(s) => s.rcond,
        };
        (Some(solver), rc, h22_inf_v, h12_fro_v)
    } else {
        (None, 1.0, 1.0, 0.0)
    };

    let h_inf = if h_diag {
        (0..n)
            .map(|i| prob.h_red[i * n + i].abs())
            .fold(0.0f64, f64::max)
    } else {
        (0..n)
            .map(|i| {
                prob.h_red[i * n..(i + 1) * n]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
            })
            .fold(0.0f64, f64::max)
    };

    let a_sigma_min_lb = tier2.last_a_sigma_min_lb;
    Ok(QrNullspaceFactors {
        h22_solver,
        rcond_ns,
        eff_rcond: a_svd_ratio.min(a_sigma_min_lb).min(rcond_ns).max(1e-15),
        a_svd_ratio,
        a_sigma_min_lb,
        h_inf,
        h22_inf,
        h12_fro,
    })
}

/// Stage-A zero-allocation plain `f64` QR-nullspace solve (`0` EFT-IR sweeps) into `ws.tier2.coarse_*`.
pub(crate) fn solve_kkt_qr_nullspace_coarse_ws(
    prob: &NormalizedProblem<'_>,
    fac: &QrNullspaceFactors,
    ws: &mut KktWorkspace,
) -> Result<f64, String> {
    let n = prob.n_red;
    let k = ws.tier1.active_idx.len();
    let p_eff = prob.p_eff;
    let m2 = n
        .checked_sub(k)
        .ok_or_else(|| "QR nullspace: k > n".to_string())?;
    let fwd_coarse = 32.0 * ((n + p_eff) as f64) * f64::EPSILON / fac.eff_rcond.max(1e-15);
    if !fwd_coarse.is_finite() {
        return Err("non-finite coarse forward bound".to_string());
    }

    ws.tier1.arena_f64.resize(2 * n + 4 * k + 6 * m2 + 8, 0.0);
    ws.tier2.rhs.resize(n + k, 0.0);
    ws.tier2.coarse_g_z.resize(n, 0.0);
    ws.tier2.coarse_g_lam.resize(k, 0.0);
    ws.tier2.coarse_f_z.resize(n * p_eff, 0.0);
    ws.tier2.coarse_f_lam.resize(k * p_eff, 0.0);
    ws.tier2.coarse_fwd_cols.resize(p_eff, fwd_coarse);
    ws.tier2.coarse_fwd_cols[..p_eff].fill(fwd_coarse);
    ws.tier2
        .coarse_stat_err_cols
        .resize(1 + p_eff, f64::INFINITY);
    ws.tier2.coarse_dz_ub.resize(1 + p_eff, f64::INFINITY);

    let h_diag = crate::kkt::is_h_red_diag(prob);
    let a_sigma_min_lb = fac.a_sigma_min_lb;
    let use_eft_rb = a_sigma_min_lb < 1e-3 || fac.a_svd_ratio < 1e-3;
    let gamma_rb = ((n + 2) as f64) * f64::EPSILON;
    let gamma_rb_eft = (((n + 4) * (n + 4)) as f64) * (f64::EPSILON * f64::EPSILON);
    let gamma_rs = ((2 * n + k + 8) as f64) * f64::EPSILON;
    let h12_norm_ub = fac.h12_fro + ((4 * n) as f64) * f64::EPSILON * fac.h_inf;
    let is_chol_h22 = matches!(fac.h22_solver, Some(H22Solver::Chol { .. }));
    let is_psd_h = prob.l_h.is_some()
        || matches!(
            prob.class,
            empqp_core::types::ProblemClass::StrictConvexQp
                | empqp_core::types::ProblemClass::PositiveSemidefiniteQp
        );
    let h22_min_lb = match fac.h22_solver {
        Some(H22Solver::Chol { rcond })
            if rcond > 0.0 && rcond.is_finite() && fac.h22_inf > 0.0 && fac.h22_inf.is_finite() =>
        {
            0.99 * rcond * fac.h22_inf
        }
        _ => 0.0,
    };
    let active_idx = &ws.tier1.active_idx;
    #[allow(clippy::too_many_arguments)]
    let solve_coarse_col = |rhs_z_in: &[f64],
                            rhs_b_in: &[f64],
                            qr_a: &PivotedQr,
                            a_row_norms: &[f64],
                            q_full: &[f64],
                            hq2_slice: &[f64],
                            l_h22_slice: &[f64],
                            arena: &mut [f64],
                            out_z: &mut [f64],
                            out_lam: &mut [f64]|
     -> Result<(f64, f64), String> {
        let (y1, rest) = arena.split_at_mut(k);
        let (q1_res, rest) = rest.split_at_mut(k);
        let (lam_perm, rest) = rest.split_at_mut(k);
        let (res_z, rest) = rest.split_at_mut(n);
        let (rhs2, rest) = rest.split_at_mut(m2);
        let (y2, eq_ws) = rest.split_at_mut(m2);

        for i in 0..k {
            let orig_c = qr_a.perm[i];
            let mut s = rhs_b_in[orig_c] / a_row_norms[orig_c];
            for j in 0..i {
                s = fmadd(-qr_a.qr[j * k + i], y1[j], s);
            }
            let diag = qr_a.qr[i * k + i];
            if !diag.is_finite() || diag.abs() <= 1e-15 {
                return Err("zero R diagonal in coarse QR nullspace".to_string());
            }
            y1[i] = s / diag;
        }
        qr_apply_q1_into(qr_a, q_full, m2, y1, out_z);

        if let Some(ref h22_s) = fac.h22_solver {
            let q_slice = &q_full[..n * n];
            if h_diag {
                for i in 0..n {
                    res_z[i] = fmadd(-prob.h_red[i * n + i], out_z[i], rhs_z_in[i]);
                }
            } else {
                for i in 0..n {
                    let h_row = &prob.h_red[i * n..(i + 1) * n];
                    res_z[i] = (0..n).fold(rhs_z_in[i], |s, j| fmadd(-h_row[j], out_z[j], s));
                }
            }
            for j in 0..m2 {
                rhs2[j] = (0..n).fold(0.0f64, |s, i| fmadd(q_slice[i * n + (k + j)], res_z[i], s));
            }
            match h22_s {
                H22Solver::Chol { .. } => {
                    cholesky_solve(l_h22_slice, m2, rhs2, y2);
                }
                H22Solver::Equil(s) => {
                    s.solve_with_eft_ir_ws(rhs2, y2, 0, &mut eq_ws[..4 * m2])?;
                }
            }
            for i in 0..n {
                for j in 0..m2 {
                    out_z[i] = fmadd(q_slice[i * n + (k + j)], y2[j], out_z[i]);
                }
            }
            if h_diag {
                for i in 0..n {
                    res_z[i] = fmadd(-prob.h_red[i * n + i], out_z[i], rhs_z_in[i]);
                }
            } else {
                for i in 0..n {
                    let hq_row = &hq2_slice[i * m2..(i + 1) * m2];
                    res_z[i] = (0..m2).fold(res_z[i], |s, j| fmadd(-hq_row[j], y2[j], s));
                }
            }
        } else if h_diag {
            for i in 0..n {
                res_z[i] = fmadd(-prob.h_red[i * n + i], out_z[i], rhs_z_in[i]);
            }
        } else {
            for i in 0..n {
                let h_row = &prob.h_red[i * n..(i + 1) * n];
                res_z[i] = (0..n).fold(rhs_z_in[i], |s, j| fmadd(-h_row[j], out_z[j], s));
            }
        }
        qr_apply_q1t_into(qr_a, q_full, m2, res_z, q1_res);
        for i in (0..k).rev() {
            let s = ((i + 1)..k).fold(q1_res[i], |acc, j| {
                fmadd(-qr_a.qr[i * k + j], lam_perm[j], acc)
            });
            lam_perm[i] = s / qr_a.qr[i * k + i];
        }
        for i in 0..k {
            let orig_c = qr_a.perm[i];
            out_lam[orig_c] = lam_perm[i] / a_row_norms[orig_c];
        }

        if out_z.iter().any(|v| !v.is_finite()) || out_lam.iter().any(|v| !v.is_finite()) {
            return Err("non-finite value in coarse QR nullspace".to_string());
        }

        // Measure actual primal (`A_A z - rhs_b`) and stationarity (`rhs_z - H z - A_A^T lam`)
        // residuals in O(n*k) reusing `res_z = fl(rhs_z - H z)` for a certified block-inverse bound.
        let z_l2 = out_z.iter().fold(0.0f64, |acc, &v| fmadd(v, v, acc)).sqrt();
        let rhs_z_l2 = rhs_z_in
            .iter()
            .fold(0.0f64, |acc, &v| fmadd(v, v, acc))
            .sqrt();
        let mut rb_norm2 = 0.0f64;
        let mut at_lam_abs_l2 = 0.0f64;
        for r in 0..k {
            let act_r = active_idx[r];
            let a_row = &prob.a_ineq[act_r * n..(act_r + 1) * n];
            let a_nrm = a_row_norms[r].max(1e-30);
            let eb_ub = if use_eft_rb {
                let (az_hi, az_lo) = eft_dot(a_row, out_z);
                let (s, e) = two_sum(rhs_b_in[r], -az_hi);
                let rb = (s + (e - az_lo)).abs();
                rb + 4.0 * f64::EPSILON * rb + gamma_rb_eft * (rhs_b_in[r].abs() + a_nrm * z_l2)
            } else {
                let mut az = 0.0f64;
                let mut abs_az = 0.0f64;
                for j in 0..n {
                    let aij = a_row[j];
                    let zj = out_z[j];
                    az = fmadd(aij, zj, az);
                    abs_az = fmadd(aij.abs(), zj.abs(), abs_az);
                }
                (rhs_b_in[r] - az).abs() + gamma_rb * (rhs_b_in[r].abs() + abs_az)
            };
            let eb_unit = eb_ub / a_nrm;
            rb_norm2 = fmadd(eb_unit, eb_unit, rb_norm2);

            let lr = out_lam[r];
            if lr != 0.0 {
                for i in 0..n {
                    res_z[i] = fmadd(-a_row[i], lr, res_z[i]);
                }
                at_lam_abs_l2 = fmadd(a_nrm, lr.abs(), at_lam_abs_l2);
            }
        }
        let rb_l2 = rb_norm2.sqrt();
        let rs_l2 = res_z.iter().fold(0.0f64, |acc, &v| fmadd(v, v, acc)).sqrt();
        let hz_scale = if h_diag {
            (0..n)
                .fold(0.0f64, |acc, i| {
                    let v = prob.h_red[i * n + i] * out_z[i];
                    fmadd(v, v, acc)
                })
                .sqrt()
        } else {
            (2.0 + (n as f64).sqrt()) * fac.h_inf * z_l2
        };
        let s_ub = rs_l2 + gamma_rs * (rhs_z_l2 + hz_scale + at_lam_abs_l2);
        let dy1_ub = if a_sigma_min_lb > 0.0 && a_sigma_min_lb.is_finite() {
            rb_l2 / a_sigma_min_lb
        } else {
            f64::INFINITY
        };
        let (dz_ub, h_dz_ub) = if !dy1_ub.is_finite() || !s_ub.is_finite() {
            (f64::INFINITY, f64::INFINITY)
        } else if fac.h_inf == 0.0 {
            (dy1_ub, 0.0)
        } else if m2 == 0 {
            (dy1_ub, fac.h_inf * dy1_ub)
        } else if is_chol_h22 && h22_min_lb > 0.0 && h22_min_lb.is_finite() {
            let dy2_ub = (s_ub + h12_norm_ub * dy1_ub) / h22_min_lb;
            let direct_h12_dy2 = h12_norm_ub * dy2_ub;
            // SPD orthogonal-projection theorem (`P = H^{1/2} Q_2 H_{22}^{-1} Q_2^T H^{1/2}`, `||P||_2 = 1`):
            // valid only when `H_22` is Cholesky-certified SPD and `H >= 0`, with finite guard against `NaN.min`.
            let h12_dy2_ub = if is_psd_h {
                let proj_ub = (fac.h_inf / h22_min_lb).sqrt() * s_ub + fac.h_inf * dy1_ub;
                if direct_h12_dy2.is_finite() && proj_ub.is_finite() {
                    direct_h12_dy2.min(proj_ub)
                } else {
                    f64::INFINITY
                }
            } else {
                direct_h12_dy2
            };
            (dy1_ub + dy2_ub, fac.h_inf * dy1_ub + h12_dy2_ub)
        } else {
            (f64::INFINITY, f64::INFINITY)
        };
        let stat_ub = if dz_ub.is_finite() && h_dz_ub.is_finite() {
            s_ub + h_dz_ub
        } else {
            f64::INFINITY
        };
        Ok((stat_ub, dz_ub))
    };

    for i in 0..n {
        ws.tier2.rhs[i] = -prob.f_red[i];
    }
    for (r, &idx) in ws.tier1.active_idx.iter().enumerate() {
        ws.tier2.rhs[n + r] = prob.b_ineq[idx];
    }
    {
        let tier2 = &mut ws.tier2;
        let hq2_slice = if m2 > 0 { &tier2.hq2[..n * m2] } else { &[] };
        let l_h22_slice = if m2 > 0 { &tier2.l_h22[..m2 * m2] } else { &[] };
        let (stat_c, dz_c) = solve_coarse_col(
            &tier2.rhs[..n],
            &tier2.rhs[n..n + k],
            &tier2.qr_a,
            &tier2.a_row_norms[..k],
            &tier2.q_full,
            hq2_slice,
            l_h22_slice,
            &mut ws.tier1.arena_f64.as_mut_slice()[n + k..],
            &mut tier2.coarse_g_z[..n],
            &mut tier2.coarse_g_lam[..k],
        )?;
        tier2.coarse_stat_err_cols[0] = stat_c;
        tier2.coarse_dz_ub[0] = dz_c;
    }

    for t in 0..p_eff {
        for i in 0..n {
            ws.tier2.rhs[i] = -prob.f_th_red[i * p_eff + t];
        }
        for (r, &idx) in ws.tier1.active_idx.iter().enumerate() {
            ws.tier2.rhs[n + r] = prob.b_th_ineq[idx * p_eff + t];
        }
        let (col_out, work_arena) = ws.tier1.arena_f64.as_mut_slice().split_at_mut(n + k);
        let (zt_slice, lt_slice) = col_out.split_at_mut(n);
        let tier2 = &mut ws.tier2;
        let hq2_slice = if m2 > 0 { &tier2.hq2[..n * m2] } else { &[] };
        let l_h22_slice = if m2 > 0 { &tier2.l_h22[..m2 * m2] } else { &[] };
        let (stat_t, dz_t) = solve_coarse_col(
            &tier2.rhs[..n],
            &tier2.rhs[n..n + k],
            &tier2.qr_a,
            &tier2.a_row_norms[..k],
            &tier2.q_full,
            hq2_slice,
            l_h22_slice,
            work_arena,
            zt_slice,
            lt_slice,
        )?;
        tier2.coarse_stat_err_cols[1 + t] = stat_t;
        tier2.coarse_dz_ub[1 + t] = dz_t;
        for i in 0..n {
            tier2.coarse_f_z[i * p_eff + t] = zt_slice[i];
        }
        for r in 0..k {
            tier2.coarse_f_lam[r * p_eff + t] = lt_slice[r];
        }
    }

    Ok(fwd_coarse)
}

/// Solve a single KKT column `[H_red, A_A^T; A_A, 0] [z; lam] = [rhs_z_in; rhs_b_in]` via pre-factored
/// QR-nullspace + `H_22` + on-demand 106-bit EFT-IR + coupled outer nullspace-stationarity EFT-IR.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_qr_nullspace_col_ws(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    fac: &QrNullspaceFactors,
    tier2: &Tier2Scratch,
    rhs_z_in: &[f64],
    rhs_b_in: &[f64],
    arena: &mut [f64],
    out_z: &mut [f64],
    out_lam: &mut [f64],
) -> Result<(f64, f64, bool), String> {
    let n = prob.n_red;
    let k = active_ineq.len();
    let m2 = n - k;
    let qr_a = &tier2.qr_a;
    let a_row_norms = &tier2.a_row_norms[..k];
    let q_full = tier2.q_full.as_slice();
    let h22_slice = if m2 > 0 { &tier2.h22[..m2 * m2] } else { &[] };
    let l_h22_slice = if m2 > 0 { &tier2.l_h22[..m2 * m2] } else { &[] };
    let mut used_eft_ir = false;

    let (y1, rest) = arena.split_at_mut(k);
    let (res_b, rest) = rest.split_at_mut(k);
    let (dz, rest) = rest.split_at_mut(n);
    let (res_z, rest) = rest.split_at_mut(n);
    let (res_z_lo, rest) = rest.split_at_mut(n);
    let (col_a, rest) = rest.split_at_mut(k);
    let (stat_res, rest) = rest.split_at_mut(n);
    let (dlam, rest) = rest.split_at_mut(k);
    let (q1_res, rest) = rest.split_at_mut(k);
    let (lam_perm, rest) = rest.split_at_mut(k);
    let (rhs2, rest) = rest.split_at_mut(m2);
    let (y2, ir_ws) = rest.split_at_mut(m2);

    let solve_rt_to_q1 =
        |b_vec: &[f64], y1_tmp: &mut [f64], z_dst: &mut [f64]| -> Result<(), String> {
            for i in 0..k {
                let orig_c = qr_a.perm[i];
                let mut s = b_vec[orig_c] / a_row_norms[orig_c];
                for j in 0..i {
                    s = fmadd(-qr_a.qr[j * k + i], y1_tmp[j], s);
                }
                let diag = qr_a.qr[i * k + i];
                if diag.abs() <= 1e-15 {
                    return Err("zero R diagonal in QR nullspace".to_string());
                }
                y1_tmp[i] = s / diag;
            }
            qr_apply_q1_into(qr_a, q_full, m2, y1_tmp, z_dst);
            Ok(())
        };

    let eval_rb = |zv: &[f64], rb_out: &mut [f64]| -> (f64, f64) {
        let z_inf = zv.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let mut max_unscaled = 0.0f64;
        let mut max_scaled = 0.0f64;
        for (r, &idx) in active_ineq.iter().enumerate() {
            let (az_hi, az_lo) = eft_dot(&prob.a_ineq[idx * n..(idx + 1) * n], zv);
            let (s, e) = two_sum(rhs_b_in[r], -az_hi);
            let rb = s + (e - az_lo);
            rb_out[r] = rb;
            let denom = (a_row_norms[r] * z_inf + rhs_b_in[r].abs()).max(1e-30);
            max_unscaled = max_unscaled.max(rb.abs() / a_row_norms[r].max(1e-30));
            max_scaled = max_scaled.max(rb.abs() / denom);
        }
        (max_unscaled, max_scaled)
    };

    solve_rt_to_q1(rhs_b_in, y1, out_z)?;

    let h_diag = crate::kkt::is_h_red_diag(prob);
    let mut extra_z_fwd = 0.0f64;
    let mut y2_init_fwd = 0.0f64;
    if let Some(ref h22_s) = fac.h22_solver {
        let q_slice = &q_full[..n * n];
        let (_, init_sc) = eval_rb(out_z, res_b);
        if init_sc > 1e-11 {
            used_eft_ir = true;
            if solve_rt_to_q1(res_b, y1, dz).is_ok() && dz.iter().all(|v| v.is_finite()) {
                for i in 0..n {
                    out_z[i] += dz[i];
                }
            }
        }
        for i in 0..n {
            let (hz_hi, hz_lo) = if h_diag {
                two_prod(prob.h_red[i * n + i], out_z[i])
            } else {
                eft_dot(&prob.h_red[i * n..(i + 1) * n], out_z)
            };
            let (s, e) = two_sum(rhs_z_in[i], -hz_hi);
            res_z[i] = s + (e - hz_lo);
        }
        for j in 0..m2 {
            rhs2[j] = (0..n).fold(0.0f64, |s, i| fmadd(q_slice[i * n + (k + j)], res_z[i], s));
        }
        let y2_fwd = match h22_s {
            H22Solver::Chol { rcond } => {
                let (ir_r, ir_dx) = ir_ws[..2 * m2].split_at_mut(m2);
                let ir = solve_kkt_eft_ir(
                    h22_slice,
                    rhs2,
                    m2,
                    y2,
                    ir_r,
                    ir_dx,
                    |r_in, x_out| {
                        cholesky_solve(l_h22_slice, m2, r_in, x_out);
                        Ok(())
                    },
                    6,
                    *rcond,
                )?;
                if !ir.converged {
                    return Err("H_22 Cholesky EFT-IR failed in QR nullspace".to_string());
                }
                if ir.iters > 0 {
                    used_eft_ir = true;
                }
                ir.forward_error_bound
            }
            H22Solver::Equil(s) => {
                let r0 = s.solve_with_eft_ir_ws(rhs2, y2, 0, &mut ir_ws[..4 * m2])?;
                if r0.scaled_residual <= 1e-13 && r0.forward_error_bound <= 1e-10 {
                    r0.forward_error_bound
                } else {
                    used_eft_ir = true;
                    let r1 = s.solve_with_eft_ir_ws(rhs2, y2, 6, &mut ir_ws[..4 * m2])?;
                    if !r1.converged {
                        return Err("H_22 EFT-IR failed in QR nullspace".to_string());
                    }
                    r1.forward_error_bound
                }
            }
        };
        for i in 0..n {
            for j in 0..m2 {
                out_z[i] = fmadd(q_slice[i * n + (k + j)], y2[j], out_z[i]);
            }
        }
        let h22_scale_ratio = (fac.h_inf / fac.h22_inf.max(1e-30)).max(1.0);
        let h22_form_err =
            (2.0 * (n as f64) * f64::EPSILON) * h22_scale_ratio / fac.rcond_ns.max(1e-15);
        y2_init_fwd = y2_fwd;
        extra_z_fwd = y2_fwd.max(h22_form_err);
    }

    let (mut best_unsc, mut best_sc) = eval_rb(out_z, res_b);
    let eff_rcond = fac.eff_rcond;
    let mut z_range_fwd = if best_sc == 0.0 || (best_sc <= 4e-16 && best_sc / eff_rcond <= 1e-11) {
        (best_sc / eff_rcond).max(4.0 * f64::EPSILON)
    } else {
        used_eft_ir = true;
        let mut last_rel = 0.0f64;
        let mut prev_rel = f64::INFINITY;
        let mut rho = 1.0f64;
        let mut sweeps = 0usize;
        for iter in 1..=6 {
            if best_sc <= 4e-16 && best_sc / eff_rcond <= 1e-11 {
                break;
            }
            if solve_rt_to_q1(res_b, y1, dz).is_err() || !dz.iter().all(|v| v.is_finite()) {
                break;
            }
            let mut dz_inf = 0.0f64;
            let mut z_inf = 0.0f64;
            for i in 0..n {
                out_z[i] += dz[i];
                dz_inf = dz_inf.max(dz[i].abs());
                z_inf = z_inf.max(out_z[i].abs());
            }
            let rel = dz_inf / (1.0 + z_inf);
            let (new_unsc, new_sc) = eval_rb(out_z, res_b);
            if new_unsc > best_unsc * 1.01 && best_sc <= 1e-14 {
                for i in 0..n {
                    out_z[i] -= dz[i];
                }
                if iter >= 2 && prev_rel > 0.0 && prev_rel.is_finite() {
                    rho = (rel / prev_rel).min(1.0);
                }
                last_rel = rel;
                sweeps = iter;
                break;
            }
            if iter >= 2 && prev_rel > 0.0 && prev_rel.is_finite() {
                rho = (rel / prev_rel).min(1.0);
            }
            prev_rel = rel;
            last_rel = rel;
            sweeps = iter;
            best_unsc = new_unsc;
            best_sc = new_sc;
            if sweeps >= 1 && best_sc <= 1e-15 && last_rel <= 1e-14 {
                break;
            }
        }
        let z_noise_conv =
            sweeps >= 1 && best_sc <= 1e-13 && last_rel <= 1e-13 && eff_rcond >= 1e-12;
        if best_sc <= 4e-16 && best_sc / eff_rcond <= 1e-11 {
            (best_sc / eff_rcond).max(4.0 * f64::EPSILON)
        } else if (sweeps >= 2 && rho < 0.5 && best_sc <= 1e-13) || z_noise_conv {
            let denom = if sweeps >= 2 && rho < 0.5 {
                (1.0 - rho).max(0.5)
            } else {
                0.5
            };
            (last_rel / denom).max(4.0 * f64::EPSILON)
        } else {
            (best_sc / eff_rcond).max(if sweeps >= 2 { last_rel } else { 0.0 })
        }
    };

    for i in 0..n {
        let (hz_hi, hz_lo) = if h_diag {
            two_prod(prob.h_red[i * n + i], out_z[i])
        } else {
            eft_dot(&prob.h_red[i * n..(i + 1) * n], out_z)
        };
        let (s, e) = two_sum(rhs_z_in[i], -hz_hi);
        let (s2, e2) = two_sum(s, e - hz_lo);
        res_z[i] = s2;
        res_z_lo[i] = e2;
    }
    let solve_r_from_q1 =
        |rz: &[f64], q1_tmp: &mut [f64], lp_tmp: &mut [f64], lam_dst: &mut [f64]| {
            qr_apply_q1t_into(qr_a, q_full, m2, rz, q1_tmp);
            for i in (0..k).rev() {
                let s = ((i + 1)..k).fold(q1_tmp[i], |acc, j| {
                    fmadd(-qr_a.qr[i * k + j], lp_tmp[j], acc)
                });
                lp_tmp[i] = s / qr_a.qr[i * k + i];
            }
            for i in 0..k {
                let orig_c = qr_a.perm[i];
                lam_dst[orig_c] = lp_tmp[i] / a_row_norms[orig_c];
            }
        };
    solve_r_from_q1(res_z, q1_res, lam_perm, out_lam);

    let eval_sr = |zv: &[f64],
                   rz_hi: &[f64],
                   rz_lo: &[f64],
                   lv: &[f64],
                   sr_out: &mut [f64],
                   ca: &mut [f64]|
     -> (f64, f64) {
        let mut max_unsc = 0.0f64;
        let mut max_sc = 0.0f64;
        for i in 0..n {
            let mut row_ax = if h_diag {
                prob.h_red[i * n + i].abs() * zv[i].abs()
            } else {
                let h_row = &prob.h_red[i * n..(i + 1) * n];
                let mut acc = 0.0f64;
                for j in 0..n {
                    acc = fmadd(h_row[j].abs(), zv[j].abs(), acc);
                }
                acc
            };
            for (r, &idx) in active_ineq.iter().enumerate() {
                let a_ri = prob.a_ineq[idx * n + i];
                ca[r] = a_ri;
                row_ax = fmadd(a_ri.abs(), lv[r].abs(), row_ax);
            }
            let (atl_hi, atl_lo) = eft_dot(ca, lv);
            let (s, e) = two_sum(rz_hi[i], -atl_hi);
            let sr = s + (e + rz_lo[i] - atl_lo);
            sr_out[i] = sr;
            let sr_abs = sr.abs();
            max_unsc = max_unsc.max(sr_abs);
            max_sc = max_sc.max(sr_abs / (1.0 + rhs_z_in[i].abs() + row_ax));
        }
        (max_unsc, max_sc)
    };

    let (mut best_sr_unsc, mut best_sr_sc) =
        eval_sr(out_z, res_z, res_z_lo, out_lam, stat_res, col_a);
    let lam_fwd = if best_sr_sc == 0.0 || (best_sr_sc <= 4e-16 && best_sr_sc / eff_rcond <= 1e-11) {
        (best_sr_sc / eff_rcond).max(4.0 * f64::EPSILON)
    } else {
        used_eft_ir = true;
        let mut lam_last_rel = 0.0f64;
        let mut lam_prev_rel = f64::INFINITY;
        let mut lam_rho = 1.0f64;
        let mut lam_sweeps = 0usize;
        for iter in 1..=6 {
            if best_sr_sc <= 4e-16 && best_sr_sc / eff_rcond <= 1e-11 {
                break;
            }
            solve_r_from_q1(stat_res, q1_res, lam_perm, dlam);
            if !dlam.iter().all(|v| v.is_finite()) {
                break;
            }
            let mut dl_inf = 0.0f64;
            let mut l_inf = 0.0f64;
            for r in 0..k {
                out_lam[r] += dlam[r];
                dl_inf = dl_inf.max(dlam[r].abs());
                l_inf = l_inf.max(out_lam[r].abs());
            }
            let rel = dl_inf / (1.0 + l_inf);
            let (new_unsc, new_sc) = eval_sr(out_z, res_z, res_z_lo, out_lam, stat_res, col_a);
            if new_unsc > best_sr_unsc * 1.01 && best_sr_sc <= 1e-14 {
                for r in 0..k {
                    out_lam[r] -= dlam[r];
                }
                if iter >= 2 && lam_prev_rel > 0.0 && lam_prev_rel.is_finite() {
                    lam_rho = (rel / lam_prev_rel).min(1.0);
                }
                lam_last_rel = rel;
                lam_sweeps = iter;
                break;
            }
            if iter >= 2 && lam_prev_rel > 0.0 && lam_prev_rel.is_finite() {
                lam_rho = (rel / lam_prev_rel).min(1.0);
            }
            lam_prev_rel = rel;
            lam_last_rel = rel;
            lam_sweeps = iter;
            best_sr_unsc = new_unsc;
            best_sr_sc = new_sc;
            if lam_sweeps >= 1 && best_sr_sc <= 1e-15 && lam_last_rel <= 1e-14 {
                break;
            }
        }

        if let Some(ref h22_s) = fac.h22_solver {
            let q_slice = &q_full[..n * n];
            let mut last_outer_rel = y2_init_fwd;
            let mut prev_outer_rel = f64::INFINITY;
            let mut outer_done = 0usize;
            for _outer in 0..3 {
                if best_sr_sc <= 1e-14 && best_sc <= 1e-14 && extra_z_fwd <= 1e-11 {
                    break;
                }
                for j in 0..m2 {
                    rhs2[j] = (0..n).fold(0.0f64, |acc, i| {
                        fmadd(q_slice[i * n + (k + j)], stat_res[i], acc)
                    });
                }
                let ok_y2 = match h22_s {
                    H22Solver::Chol { .. } => {
                        cholesky_solve(l_h22_slice, m2, rhs2, y2);
                        y2.iter().all(|v| v.is_finite())
                    }
                    H22Solver::Equil(s) => s
                        .solve_with_eft_ir_ws(rhs2, y2, 2, &mut ir_ws[..4 * m2])
                        .is_ok_and(|r| r.converged),
                };
                if !ok_y2 {
                    break;
                }
                let mut dy_inf = 0.0f64;
                let mut z_inf = 0.0f64;
                for i in 0..n {
                    let mut corr_i = 0.0f64;
                    for j in 0..m2 {
                        corr_i = fmadd(q_slice[i * n + (k + j)], y2[j], corr_i);
                    }
                    out_z[i] += corr_i;
                    dy_inf = dy_inf.max(corr_i.abs());
                    z_inf = z_inf.max(out_z[i].abs());
                }
                let _ = eval_rb(out_z, res_b);
                if solve_rt_to_q1(res_b, y1, dz).is_ok() && dz.iter().all(|v| v.is_finite()) {
                    for i in 0..n {
                        out_z[i] += dz[i];
                        dy_inf = dy_inf.max(dz[i].abs());
                        z_inf = z_inf.max(out_z[i].abs());
                    }
                }
                prev_outer_rel = last_outer_rel;
                last_outer_rel = dy_inf / (1.0 + z_inf);
                outer_done += 1;
                let (_, ns_rb) = eval_rb(out_z, res_b);
                best_sc = ns_rb;
                for i in 0..n {
                    let (hz_hi, hz_lo) = if h_diag {
                        two_prod(prob.h_red[i * n + i], out_z[i])
                    } else {
                        eft_dot(&prob.h_red[i * n..(i + 1) * n], out_z)
                    };
                    let (s, e) = two_sum(rhs_z_in[i], -hz_hi);
                    let (s2, e2) = two_sum(s, e - hz_lo);
                    res_z[i] = s2;
                    res_z_lo[i] = e2;
                }
                let (_, ns_sr0) = eval_sr(out_z, res_z, res_z_lo, out_lam, stat_res, col_a);
                best_sr_sc = ns_sr0;
                for _ in 0..2 {
                    solve_r_from_q1(stat_res, q1_res, lam_perm, dlam);
                    if !dlam.iter().all(|v| v.is_finite()) {
                        break;
                    }
                    let mut dl_inf = 0.0f64;
                    let mut l_inf = 0.0f64;
                    for r in 0..k {
                        out_lam[r] += dlam[r];
                        dl_inf = dl_inf.max(dlam[r].abs());
                        l_inf = l_inf.max(out_lam[r].abs());
                    }
                    lam_last_rel = dl_inf / (1.0 + l_inf);
                    lam_sweeps = lam_sweeps.max(1);
                    let (_, ns) = eval_sr(out_z, res_z, res_z_lo, out_lam, stat_res, col_a);
                    best_sr_sc = ns;
                }
                if last_outer_rel <= 1e-14 && best_sr_sc <= 1e-14 && best_sc <= 1e-14 {
                    break;
                }
            }
            if outer_done >= 1 && best_sr_sc <= 1e-13 && fac.rcond_ns >= 1e-12 {
                let h22_scale_ratio = (fac.h_inf / fac.h22_inf.max(1e-30)).max(1.0);
                let res_bound = (best_sr_sc * h22_scale_ratio) / fac.rcond_ns.max(1e-15);
                let contracted = last_outer_rel <= 1e-14
                    || (outer_done >= 2 && last_outer_rel < 0.5 * prev_outer_rel);
                let ns_res_fwd = if contracted {
                    res_bound.min(2.0 * last_outer_rel)
                } else {
                    res_bound
                };
                extra_z_fwd = ns_res_fwd.max(4.0 * f64::EPSILON);
                if best_sc <= 1e-13 && eff_rcond >= 1e-12 && contracted {
                    z_range_fwd = z_range_fwd.min((2.0 * last_outer_rel).max(4.0 * f64::EPSILON));
                }
            }
        }

        let lam_noise_conv =
            lam_sweeps >= 1 && best_sr_sc <= 1e-13 && lam_last_rel <= 1e-13 && eff_rcond >= 1e-12;
        if best_sr_sc <= 4e-16 && best_sr_sc / eff_rcond <= 1e-11 {
            (best_sr_sc / eff_rcond).max(4.0 * f64::EPSILON)
        } else if (lam_sweeps >= 2 && lam_rho < 0.5 && best_sr_sc <= 1e-13) || lam_noise_conv {
            let denom = if lam_sweeps >= 2 && lam_rho < 0.5 {
                (1.0 - lam_rho).max(0.5)
            } else {
                0.5
            };
            (lam_last_rel / denom).max(4.0 * f64::EPSILON)
        } else {
            (best_sr_sc / eff_rcond).max(if lam_sweeps >= 2 { lam_last_rel } else { 0.0 })
        }
    };
    let z_fwd = z_range_fwd.max(extra_z_fwd);

    if out_z.iter().any(|v| !v.is_finite()) || out_lam.iter().any(|v| !v.is_finite()) {
        return Err("non-finite value in QR nullspace solve".to_string());
    }
    let fwd = z_fwd.max(lam_fwd);
    if !fwd.is_finite() || best_sc > 1e-8 || best_sr_sc > 1e-8 || fwd > 1e-2 {
        return Err("Tier-2 QR nullspace EFT-IR failed to converge".to_string());
    }
    Ok((z_fwd.max(1e-15), lam_fwd.max(1e-15), used_eft_ir))
}

/// Stage-B full 106-bit EFT-IR QR-nullspace solver reusing pre-computed `fac` and `ws.tier2` (zero re-factorizations).
pub(crate) fn solve_kkt_qr_nullspace_from_factors_ws(
    prob: &NormalizedProblem<'_>,
    fac: &QrNullspaceFactors,
    ws: &mut KktWorkspace,
) -> Result<Tier2Laws, String> {
    let n = prob.n_red;
    let k = ws.tier1.active_idx.len();
    let p_eff = prob.p_eff;
    let m2 = n
        .checked_sub(k)
        .ok_or_else(|| "QR nullspace: k > n".to_string())?;

    let scratch_len = 7 * n + 8 * k + 6 * m2 + 8;
    ws.tier1.arena_f64.resize(scratch_len, 0.0);
    ws.tier2.rhs.resize(n + k, 0.0);
    for i in 0..n {
        ws.tier2.rhs[i] = -prob.f_red[i];
    }
    for (r, &idx) in ws.tier1.active_idx.iter().enumerate() {
        ws.tier2.rhs[n + r] = prob.b_ineq[idx];
    }

    let mut g_z_red = std::mem::take(&mut ws.tier2.laws_g_z);
    g_z_red.clear();
    g_z_red.resize(n, 0.0);
    let mut g_lam = std::mem::take(&mut ws.tier2.laws_g_lam);
    g_lam.clear();
    g_lam.resize(k, 0.0);
    let (z_fwd_c, lam_fwd_c, mut used_eft_ir) = solve_qr_nullspace_col_ws(
        prob,
        &ws.tier1.active_idx,
        fac,
        &ws.tier2,
        &ws.tier2.rhs[..n],
        &ws.tier2.rhs[n..n + k],
        &mut ws.tier1.arena_f64.as_mut_slice()[n + k..],
        &mut g_z_red,
        &mut g_lam,
    )?;

    let mut f_z_red = std::mem::take(&mut ws.tier2.laws_f_z);
    f_z_red.clear();
    f_z_red.resize(n * p_eff, 0.0);
    let mut f_lam = std::mem::take(&mut ws.tier2.laws_f_lam);
    f_lam.clear();
    f_lam.resize(k * p_eff, 0.0);
    let mut fwd_cols = std::mem::take(&mut ws.tier2.laws_fwd_cols);
    fwd_cols.clear();
    fwd_cols.resize(p_eff, 0.0);
    let mut z_fwd_cols = std::mem::take(&mut ws.tier2.laws_z_fwd_cols);
    z_fwd_cols.clear();
    z_fwd_cols.resize(p_eff, 0.0);
    for t in 0..p_eff {
        for i in 0..n {
            ws.tier2.rhs[i] = -prob.f_th_red[i * p_eff + t];
        }
        for (r, &idx) in ws.tier1.active_idx.iter().enumerate() {
            ws.tier2.rhs[n + r] = prob.b_th_ineq[idx * p_eff + t];
        }
        let (col_out, work_arena) = ws.tier1.arena_f64.as_mut_slice().split_at_mut(n + k);
        let (zt_slice, lt_slice) = col_out.split_at_mut(n);
        let (z_fc, lam_fc, u_ir) = solve_qr_nullspace_col_ws(
            prob,
            &ws.tier1.active_idx,
            fac,
            &ws.tier2,
            &ws.tier2.rhs[..n],
            &ws.tier2.rhs[n..n + k],
            work_arena,
            zt_slice,
            lt_slice,
        )?;
        z_fwd_cols[t] = z_fc;
        fwd_cols[t] = lam_fc;
        used_eft_ir |= u_ir;
        for i in 0..n {
            f_z_red[i * p_eff + t] = zt_slice[i];
        }
        for r in 0..k {
            f_lam[r * p_eff + t] = lt_slice[r];
        }
    }

    Ok(Tier2Laws {
        g_z_red,
        g_lam,
        f_z_red,
        f_lam,
        fwd_c: lam_fwd_c,
        fwd_cols,
        z_fwd_c,
        z_fwd_cols,
        diag_rcond: fac.eff_rcond,
        a_svd_ratio: fac.a_svd_ratio,
        used_eft_ir,
        from_nullspace: true,
    })
}

/// Primary zero-allocation QR-nullspace KKT affine-law solver reusing `ws.tier2.qr_a`.
pub(crate) fn solve_kkt_qr_nullspace_ws(
    prob: &NormalizedProblem<'_>,
    a_svd_ratio: f64,
    ws: &mut KktWorkspace,
) -> Result<Tier2Laws, String> {
    let k = ws.tier1.active_idx.len();
    let fac = factor_tier2_qr_h22_ws(prob, k, a_svd_ratio, &mut ws.tier2)?;
    solve_kkt_qr_nullspace_from_factors_ws(prob, &fac, ws)
}

/// Unconstrained (`k == 0`) Tier-2 solver reusing `prob.l_h` Cholesky + EFT-IR (0 factorizations).
pub(crate) fn solve_tier2_unconstrained_ws(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
) -> Result<Tier2Laws, String> {
    let n = prob.n_red;
    let p_eff = prob.p_eff;
    let mut used_eft_ir = false;
    if let Some(l_h) = prob.l_h.as_deref() {
        if prob.cond_h < 1e12 {
            let rcond = (1.0 / prob.cond_h.max(1.0)).max(1e-15);
            ws.tier1.arena_f64.resize(4 * n, 0.0);
            let (rhs, rest) = ws.tier1.arena_f64.as_mut_slice()[..4 * n].split_at_mut(n);
            let (sol, rest) = rest.split_at_mut(n);
            let (ir_r, ir_dx) = rest.split_at_mut(n);

            for i in 0..n {
                rhs[i] = -prob.f_red[i];
            }
            let mut ok = true;
            let mut fwd_c = 1e-15;
            match solve_kkt_eft_ir(
                &prob.h_red,
                rhs,
                n,
                sol,
                ir_r,
                ir_dx,
                |r_in, x_out| {
                    cholesky_solve(l_h, n, r_in, x_out);
                    Ok(())
                },
                6,
                rcond,
            ) {
                Ok(ir) if ir.converged && ir.scaled_residual <= 1e-9 => {
                    used_eft_ir |= ir.iters > 0;
                    fwd_c = ir
                        .forward_error_bound
                        .max(ir.scaled_residual * 4.0)
                        .max(1e-15);
                }
                _ => ok = false,
            }
            if ok {
                let g_z_red = sol.to_vec();
                let mut f_z_red = vec![0.0f64; n * p_eff];
                let mut fwd_cols = vec![0.0f64; p_eff];
                for t in 0..p_eff {
                    for i in 0..n {
                        rhs[i] = -prob.f_th_red[i * p_eff + t];
                    }
                    match solve_kkt_eft_ir(
                        &prob.h_red,
                        rhs,
                        n,
                        sol,
                        ir_r,
                        ir_dx,
                        |r_in, x_out| {
                            cholesky_solve(l_h, n, r_in, x_out);
                            Ok(())
                        },
                        6,
                        rcond,
                    ) {
                        Ok(ir) if ir.converged && ir.scaled_residual <= 1e-9 => {
                            used_eft_ir |= ir.iters > 0;
                            fwd_cols[t] = ir
                                .forward_error_bound
                                .max(ir.scaled_residual * 4.0)
                                .max(1e-15);
                            for i in 0..n {
                                f_z_red[i * p_eff + t] = sol[i];
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let z_fwd_cols = fwd_cols.clone();
                    return Ok(Tier2Laws {
                        g_z_red,
                        g_lam: Vec::new(),
                        f_z_red,
                        f_lam: Vec::new(),
                        fwd_c,
                        fwd_cols,
                        z_fwd_c: fwd_c,
                        z_fwd_cols,
                        diag_rcond: rcond,
                        a_svd_ratio: 1.0,
                        used_eft_ir,
                        from_nullspace: true,
                    });
                }
            }
        }
    }
    solve_tier2_saddle_ws(prob, 1.0, ws)
}

/// Componentwise row-relative residual `(ir_row_rel, report_row_rel, has_significant_violation, max_viol_abs_res)`.
///
/// `ir_row_rel` never skips zero-RHS rows above the subnormal floor (`f64::MIN_POSITIVE`), so
/// coupled multiscale variables with zero RHS still trigger componentwise EFT-IR. True-zero `0/0`
/// noise exemption (`rhs[i] == 0.0 && denom <= zero_tol && ri <= zero_tol`) applies strictly to
/// post-IR reporting (`report_row_rel`, `has_significant_violation`).
#[inline]
fn floor_free_row_rel_residual(
    mat: &[f64],
    x: &[f64],
    rhs: &[f64],
    res: &[f64],
    d: usize,
) -> (f64, f64, bool, f64) {
    let mut x_inf = 0.0f64;
    for &v in x.iter().take(d) {
        x_inf = x_inf.max(v.abs());
    }
    let zero_rhs_fac = 1e-30 * (1.0 + x_inf);
    let mut ir_rel = 0.0f64;
    let mut report_rel = 0.0f64;
    let mut has_significant_violation = false;
    let mut viol_r_inf = 0.0f64;
    for i in 0..d {
        let row = &mat[i * d..(i + 1) * d];
        let mut denom = rhs[i].abs();
        let mut row_inf = 0.0f64;
        for j in 0..d {
            let a_abs = row[j].abs();
            row_inf = row_inf.max(a_abs);
            denom = fmadd(a_abs, x[j].abs(), denom);
        }
        let ri = res[i].abs();
        if denom <= f64::MIN_POSITIVE && ri <= f64::MIN_POSITIVE {
            continue;
        }
        let v = if denom > 0.0 {
            ri / denom
        } else {
            f64::INFINITY
        };
        if !v.is_finite() {
            return (f64::INFINITY, f64::INFINITY, true, f64::INFINITY);
        }
        if v > ir_rel {
            ir_rel = v;
        }
        if v > 1e-14 {
            viol_r_inf = viol_r_inf.max(ri);
        }
        if rhs[i] == 0.0 {
            let zero_tol = zero_rhs_fac * row_inf;
            if denom <= zero_tol && ri <= zero_tol {
                continue;
            }
        }
        if v > report_rel {
            report_rel = v;
        }
        if v > 1e-9 {
            has_significant_violation = true;
        }
    }
    (ir_rel, report_rel, has_significant_violation, viol_r_inf)
}

/// Fill `out_scaled` with `exact_pow2_shift(res[i], r_exp)`, zeroing ONLY already-converged rows
/// (`rel_i <= 1e-14`) whose residual magnitude exceeds `1e3 * viol_max` (drowning out smaller
/// unconverged exponent tiers) while preserving all coupled rows at or below `viol_max`.
#[inline]
fn build_violating_scaled_residual(
    mat: &[f64],
    x: &[f64],
    rhs: &[f64],
    res: &[f64],
    d: usize,
    out_scaled: &mut [f64],
) -> Option<i32> {
    let mut viol_max = 0.0f64;
    for i in 0..d {
        let row = &mat[i * d..(i + 1) * d];
        let mut denom = rhs[i].abs();
        for j in 0..d {
            denom = fmadd(row[j].abs(), x[j].abs(), denom);
        }
        let ri = res[i].abs();
        let is_viol = if denom <= f64::MIN_POSITIVE && ri <= f64::MIN_POSITIVE {
            false
        } else if denom > 0.0 {
            ri > 1e-14 * denom
        } else {
            ri > 0.0
        };
        if is_viol {
            viol_max = viol_max.max(ri);
        }
    }
    if !(viol_max > 0.0 && viol_max.is_finite()) {
        return None;
    }
    let drown_cap = 1e3 * viol_max;
    let mut kept_max = 0.0f64;
    for i in 0..d {
        let ri = res[i].abs();
        if ri <= drown_cap {
            out_scaled[i] = res[i];
            kept_max = kept_max.max(ri);
        } else {
            out_scaled[i] = 0.0;
        }
    }
    if !(kept_max > 0.0 && kept_max.is_finite()) {
        return None;
    }
    let r_exp = -f64_unbiased_exp2(kept_max);
    for v in out_scaled.iter_mut().take(d) {
        if *v != 0.0 {
            *v = exact_pow2_shift(*v, r_exp);
        }
    }
    Some(r_exp)
}

#[inline]
fn assemble_scaled_saddle_kkt(
    prob: &NormalizedProblem<'_>,
    active_idx: &[usize],
    var_exp: &[i32],
    kkt_mat: &mut [f64],
) {
    let n_red = prob.n_red;
    let k = active_idx.len();
    let d = n_red + k;
    kkt_mat[..d * d].fill(0.0);
    for i in 0..n_red {
        let ei = var_exp[i];
        for j in 0..n_red {
            kkt_mat[i * d + j] = exact_pow2_shift(prob.h_red[i * n_red + j], ei + var_exp[j]);
        }
    }
    for (r, &idx) in active_idx.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let er = var_exp[n_red + r];
        for j in 0..n_red {
            let v = exact_pow2_shift(row[j], var_exp[j] + er);
            kkt_mat[j * d + (n_red + r)] = v;
            kkt_mat[(n_red + r) * d + j] = v;
        }
    }
}

#[inline]
fn fill_dual_row_exps(prob: &NormalizedProblem<'_>, active_idx: &[usize], var_exp: &mut [i32]) {
    let n_red = prob.n_red;
    for (r, &idx) in active_idx.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let mut max_row_exp: Option<i32> = None;
        for (j, &v) in row.iter().enumerate() {
            let av = v.abs();
            if av > 0.0 && av.is_finite() {
                let e = f64_unbiased_exp2(av) + var_exp[j];
                max_row_exp = Some(max_row_exp.map_or(e, |cur| cur.max(e)));
            }
        }
        var_exp[n_red + r] = max_row_exp.map_or(0, |e| (-e).clamp(-900, 900));
    }
}

/// Fallback `(n_red + k) x (n_red + k)` equilibrated saddle-point solver (assembled only on fallback).
///
/// Applies exact power-of-two symmetric primal/dual block equilibration `S K S` (0-ULP bit shifts)
/// with connected-component uniform primal shifts across active-constraint coupled variables so
/// cross-scale active rows never distort `cond(A_act)`, paired with exact power-of-two RHS scaling
/// and floor-free componentwise 106-bit EFT-IR.
pub(crate) fn solve_tier2_saddle_ws(
    prob: &NormalizedProblem<'_>,
    a_svd_ratio: f64,
    ws: &mut KktWorkspace,
) -> Result<Tier2Laws, String> {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = ws.tier1.active_idx.len();
    let d = n_red + k;

    // Step 1: Per-variable diagonal Hessian shifts `var_exp[i]` so `2^{2 e_i} H_ii in [1, 4)`.
    ws.tier2.var_exp.resize(d, 0);
    ws.tier2.var_exp[..d].fill(0);
    for i in 0..n_red {
        let h_diag = prob.h_red[i * n_red + i].abs();
        let h_scale = if h_diag > 0.0 && h_diag.is_finite() {
            h_diag
        } else {
            prob.h_red[i * n_red..(i + 1) * n_red]
                .iter()
                .fold(0.0f64, |acc, &v| acc.max(v.abs()))
        };
        if h_scale > 0.0 && h_scale.is_finite() {
            ws.tier2.var_exp[i] = (-f64_unbiased_exp2(h_scale).div_euclid(2)).clamp(-500, 500);
        }
    }
    let diag_exp: Vec<i32> = ws.tier2.var_exp[..n_red].to_vec();

    // Step 2: Unify primal shifts across connected components of variables coupled by any active
    // constraint row (`e_C = min_{i in C} e_i`, matching the largest `H_ii` in `C`). This keeps
    // every entry of `S H S` <= 4 by Cauchy-Schwarz while strictly preserving `A_act` geometry.
    if n_red > 1 && k > 0 {
        ws.tier2.cc_parent.resize(n_red, 0);
        for i in 0..n_red {
            ws.tier2.cc_parent[i] = i;
        }
        let find_root = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for &idx in &ws.tier1.active_idx {
            let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
            let mut first_nz: Option<usize> = None;
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 && v.is_finite() {
                    if let Some(f0) = first_nz {
                        let r0 = find_root(&mut ws.tier2.cc_parent, f0);
                        let rj = find_root(&mut ws.tier2.cc_parent, j);
                        if r0 != rj {
                            ws.tier2.cc_parent[rj] = r0;
                        }
                    } else {
                        first_nz = Some(j);
                    }
                }
            }
        }
        for i in 0..n_red {
            let r = find_root(&mut ws.tier2.cc_parent, i);
            ws.tier2.var_exp[r] = ws.tier2.var_exp[r].min(ws.tier2.var_exp[i]);
        }
        for i in 0..n_red {
            let r = find_root(&mut ws.tier2.cc_parent, i);
            ws.tier2.var_exp[i] = ws.tier2.var_exp[r];
        }
    }
    fill_dual_row_exps(prob, &ws.tier1.active_idx, &mut ws.tier2.var_exp[..d]);

    ws.tier2.kkt_mat.resize(d * d, 0.0);
    assemble_scaled_saddle_kkt(
        prob,
        &ws.tier1.active_idx,
        &ws.tier2.var_exp[..d],
        &mut ws.tier2.kkt_mat[..d * d],
    );
    let mut solver_res = RowEquilibratedKktSolver::factor(&ws.tier2.kkt_mat[..d * d], d);

    // Safety net A: on cross-scale oblique SPD systems (`H = D^{-1} H_0 D^{-1}`, `A = A_0 D^{-1}`),
    // connected-component unification erases Sylvester congruence and leaves `kkt_mat` with huge
    // row-norm spread (`10^{16}..10^{30}`), which row-equilibrated LU hides from `rcond` while
    // destroying componentwise residual accuracy on tiny-scale rows. Compare against per-variable
    // diagonal congruence `diag_exp` whenever Step 2 fails, yields `rcond < 1e-10`, or `diag_exp`
    // spans `>= 4` bits (`>= 2^8` Hessian diagonal spread), adopting `diag_exp` if it improves
    // `rcond` or keeps `rcond >= 1e-10` while cutting row-norm spread by `>= 100x`.
    let diag_differs = diag_exp != ws.tier2.var_exp[..n_red];
    let diag_spread = if n_red > 1 {
        let lo = diag_exp.iter().copied().min().unwrap_or(0);
        let hi = diag_exp.iter().copied().max().unwrap_or(0);
        hi - lo
    } else {
        0
    };
    if diag_differs && (diag_spread >= 4 || solver_res.as_ref().map_or(true, |s| s.rcond < 1e-10)) {
        let row_norm_spread = |mat: &[f64]| -> f64 {
            let (mut rmin, mut rmax) = (f64::INFINITY, 0.0f64);
            for i in 0..d {
                let mut rs = 0.0f64;
                for &v in &mat[i * d..(i + 1) * d] {
                    rs += v.abs();
                }
                if rs > 0.0 && rs.is_finite() {
                    rmin = rmin.min(rs);
                    rmax = rmax.max(rs);
                }
            }
            if rmin > 0.0 && rmin.is_finite() && rmax.is_finite() {
                rmax / rmin
            } else {
                f64::INFINITY
            }
        };
        let step2_spread = row_norm_spread(&ws.tier2.kkt_mat[..d * d]);
        let prev_rcond = solver_res.as_ref().map_or(-1.0, |s| s.rcond);
        let mut d_exp = vec![0i32; d];
        d_exp[..n_red].copy_from_slice(&diag_exp);
        fill_dual_row_exps(prob, &ws.tier1.active_idx, &mut d_exp);
        assemble_scaled_saddle_kkt(
            prob,
            &ws.tier1.active_idx,
            &d_exp,
            &mut ws.tier2.kkt_mat[..d * d],
        );
        let diag_mat_spread = row_norm_spread(&ws.tier2.kkt_mat[..d * d]);
        if let Ok(diag_solver) = RowEquilibratedKktSolver::factor(&ws.tier2.kkt_mat[..d * d], d) {
            let better_rcond = diag_solver.rcond > prev_rcond;
            let much_better_balance = diag_solver.rcond >= 1e-10
                && diag_mat_spread.is_finite()
                && diag_mat_spread * 1e2 < step2_spread;
            if better_rcond || much_better_balance {
                ws.tier2.var_exp[..d].copy_from_slice(&d_exp);
                solver_res = Ok(diag_solver);
            }
        }
    }

    // Safety net B: if primal shifts are non-uniform and factorization failed or yielded severe
    // ill-conditioning, compare against isotropic scalar primal equilibration (`min_i var_exp[i]`).
    let primal_non_uniform = n_red > 1
        && ws.tier2.var_exp[1..n_red]
            .iter()
            .any(|&e| e != ws.tier2.var_exp[0]);
    let need_iso_check =
        primal_non_uniform && solver_res.as_ref().map_or(true, |s| s.rcond < 1e-12);
    if need_iso_check {
        let e_iso = ws.tier2.var_exp[..n_red].iter().copied().min().unwrap_or(0);
        let prev_rcond = solver_res.as_ref().map_or(-1.0, |s| s.rcond);
        let mut iso_exp = vec![0i32; d];
        iso_exp[..n_red].fill(e_iso);
        fill_dual_row_exps(prob, &ws.tier1.active_idx, &mut iso_exp);
        assemble_scaled_saddle_kkt(
            prob,
            &ws.tier1.active_idx,
            &iso_exp,
            &mut ws.tier2.kkt_mat[..d * d],
        );
        if let Ok(iso_solver) = RowEquilibratedKktSolver::factor(&ws.tier2.kkt_mat[..d * d], d) {
            if iso_solver.rcond > prev_rcond {
                ws.tier2.var_exp[..d].copy_from_slice(&iso_exp);
                solver_res = Ok(iso_solver);
            }
        }
    }
    let solver = solver_res?;
    let var_exp = &ws.tier2.var_exp[..d];
    ws.tier2.rhs.resize(d, 0.0);
    ws.tier2.sol.resize(d, 0.0);
    ws.tier1.arena_f64.resize(11 * d, 0.0);
    let (ir_ws, scratch_rest) = ws.tier1.arena_f64.as_mut_slice()[..11 * d].split_at_mut(4 * d);
    let (scaled_rhs, scratch_rest) = scratch_rest.split_at_mut(d);
    let (x_hat, scratch_rest) = scratch_rest.split_at_mut(d);
    let (res_buf, scratch_rest) = scratch_rest.split_at_mut(d);
    let (res_scaled, scratch_rest) = scratch_rest.split_at_mut(d);
    let (dx_buf, scratch_rest) = scratch_rest.split_at_mut(d);
    let (cand_x, cand_res) = scratch_rest.split_at_mut(d);
    let mut used_eft_ir = false;

    let mut solve_col = |rhs_orig: &[f64], out_vec: &mut [f64]| -> Result<f64, String> {
        let mut max_b_exp: Option<i32> = None;
        for i in 0..d {
            let v = rhs_orig[i];
            if !v.is_finite() {
                return Err("non-finite saddle-point RHS".to_string());
            }
            if v != 0.0 {
                let e = f64_unbiased_exp2(v.abs()) + var_exp[i];
                max_b_exp = Some(max_b_exp.map_or(e, |cur| cur.max(e)));
            }
        }
        let Some(b_exp_max) = max_b_exp else {
            out_vec[..d].fill(0.0);
            return Ok(0.0);
        };
        let rhs_exp = -b_exp_max;
        for i in 0..d {
            scaled_rhs[i] = exact_pow2_shift(rhs_orig[i], var_exp[i] + rhs_exp);
        }

        let r0 = solver.solve_with_eft_ir_ws(scaled_rhs, x_hat, 0, ir_ws)?;
        eft_kkt_residual(&solver.orig_mat, x_hat, scaled_rhs, d, res_buf);
        let (ir_rel0, rep_rel0, _, _) =
            floor_free_row_rel_residual(&solver.orig_mat, x_hat, scaled_rhs, res_buf, d);
        let deep_zero_rhs_ir =
            prob.cond_h > 1e9 || !prob.cond_h.is_finite() || solver.rcond < 1e-10;
        let eff_rel0 = if deep_zero_rhs_ir { ir_rel0 } else { rep_rel0 };
        let fwd_out = if r0.scaled_residual <= 1e-15
            && r0.forward_error_bound <= 1e-14
            && eff_rel0 <= 1e-14
        {
            r0.forward_error_bound.max(rep_rel0).max(4e-16)
        } else {
            used_eft_ir = true;
            let r1 = solver.solve_with_eft_ir_ws(scaled_rhs, x_hat, 6, ir_ws)?;
            if !r1.converged || r1.scaled_residual > 1e-9 {
                return Err(format!(
                    "EFT-IR failed to converge (scaled_res={:.3e}, rcond={:.3e})",
                    r1.scaled_residual, solver.rcond
                ));
            }
            eft_kkt_residual(&solver.orig_mat, x_hat, scaled_rhs, d, res_buf);
            let (mut best_ir_rel, mut best_rep_rel, mut has_sig_viol, mut best_viol_r) =
                floor_free_row_rel_residual(&solver.orig_mat, x_hat, scaled_rhs, res_buf, d);
            let eff_rel = |ir: f64, rep: f64| if deep_zero_rhs_ir { ir } else { rep };
            if eff_rel(best_ir_rel, best_rep_rel) > 1e-14 {
                for _ in 0..6 {
                    let mut accepted = false;
                    // Always attempt exact full-residual refinement (`masked = false`) first so
                    // coupled rows at the same scale stay consistent; fall back to masking out
                    // drowning converged O(eps) rows (`masked = true`) only when full IR stalls.
                    for masked in [false, true] {
                        let r_exp = if masked {
                            let Some(e) = build_violating_scaled_residual(
                                &solver.orig_mat,
                                x_hat,
                                scaled_rhs,
                                res_buf,
                                d,
                                res_scaled,
                            ) else {
                                continue;
                            };
                            e
                        } else {
                            let r_max = res_buf.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
                            if r_max == 0.0 || !r_max.is_finite() {
                                break;
                            }
                            let e = -f64_unbiased_exp2(r_max);
                            for i in 0..d {
                                res_scaled[i] = exact_pow2_shift(res_buf[i], e);
                            }
                            e
                        };
                        if solver
                            .solve_with_eft_ir_ws(res_scaled, dx_buf, 0, ir_ws)
                            .is_err()
                        {
                            continue;
                        }
                        let mut cand_ok = true;
                        for i in 0..d {
                            let v = x_hat[i] + exact_pow2_shift(dx_buf[i], -r_exp);
                            if !v.is_finite() {
                                cand_ok = false;
                                break;
                            }
                            cand_x[i] = v;
                        }
                        if !cand_ok {
                            continue;
                        }
                        eft_kkt_residual(&solver.orig_mat, cand_x, scaled_rhs, d, cand_res);
                        let (new_ir_rel, new_rep_rel, new_sig_viol, new_viol_r) =
                            floor_free_row_rel_residual(
                                &solver.orig_mat,
                                cand_x,
                                scaled_rhs,
                                cand_res,
                                d,
                            );
                        let improved = new_rep_rel < best_rep_rel
                            || (deep_zero_rhs_ir
                                && (new_ir_rel < best_ir_rel || new_viol_r < 0.5 * best_viol_r));
                        if new_rep_rel <= best_rep_rel.max(1e-14) * (1.0 + 1e-12) && improved {
                            x_hat.copy_from_slice(cand_x);
                            res_buf.copy_from_slice(cand_res);
                            best_ir_rel = new_ir_rel;
                            best_rep_rel = new_rep_rel;
                            has_sig_viol = new_sig_viol;
                            best_viol_r = new_viol_r;
                            accepted = true;
                            break;
                        }
                    }
                    if !accepted || eff_rel(best_ir_rel, best_rep_rel) <= 1e-14 {
                        break;
                    }
                }
            }
            if has_sig_viol {
                return Err(format!(
                    "saddle-point componentwise EFT-IR failed to converge (row_rel={best_rep_rel:.3e}, rcond={:.3e})",
                    solver.rcond
                ));
            }
            r1.forward_error_bound
                .max(r1.scaled_residual * 4.0)
                .max(best_rep_rel)
                .max(1e-15)
        };

        for i in 0..d {
            let v = exact_pow2_shift(x_hat[i], var_exp[i] - rhs_exp);
            if !v.is_finite() {
                return Err("non-finite unscaled saddle-point solution".to_string());
            }
            out_vec[i] = v;
        }
        Ok(fwd_out)
    };

    for i in 0..n_red {
        ws.tier2.rhs[i] = -prob.f_red[i];
    }
    for (r, &idx) in ws.tier1.active_idx.iter().enumerate() {
        ws.tier2.rhs[n_red + r] = prob.b_ineq[idx];
    }
    let fwd_c = solve_col(&ws.tier2.rhs[..d], &mut ws.tier2.sol[..d])?;
    let g_z_red = ws.tier2.sol[0..n_red].to_vec();
    let g_lam = ws.tier2.sol[n_red..d].to_vec();

    let mut f_z_red = vec![0.0f64; n_red * p_eff];
    let mut f_lam = vec![0.0f64; k * p_eff];
    let mut fwd_cols = vec![0.0f64; p_eff];
    for t in 0..p_eff {
        for i in 0..n_red {
            ws.tier2.rhs[i] = -prob.f_th_red[i * p_eff + t];
        }
        for (r, &idx) in ws.tier1.active_idx.iter().enumerate() {
            ws.tier2.rhs[n_red + r] = prob.b_th_ineq[idx * p_eff + t];
        }
        fwd_cols[t] = solve_col(&ws.tier2.rhs[..d], &mut ws.tier2.sol[..d])?;
        for i in 0..n_red {
            f_z_red[i * p_eff + t] = ws.tier2.sol[i];
        }
        for r in 0..k {
            f_lam[r * p_eff + t] = ws.tier2.sol[n_red + r];
        }
    }
    let z_fwd_cols = fwd_cols.clone();
    Ok(Tier2Laws {
        g_z_red,
        g_lam,
        f_z_red,
        f_lam,
        fwd_c,
        fwd_cols,
        z_fwd_c: fwd_c,
        z_fwd_cols,
        diag_rcond: solver.rcond,
        a_svd_ratio,
        used_eft_ir,
        from_nullspace: false,
    })
}
