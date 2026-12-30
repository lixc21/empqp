//! Standalone fixed-parameter active-set QP/LP/PSD-QP solver and reusable workspace (`OnlineSolver`).
//!
//! # Architectural Boundary
//! Solves fixed-parameter optimization instances `MpqpRaw` at a query vector `theta` without artificial
//! RHS perturbations, serving `ExplicitEvaluator` online fallback, `empqp-offline` seed discovery and
//! outward ray rescue, and `empqp-verify` uncovered-gap feasibility checks. Handles antiparallel tight
//! slabs as locked implicit equalities and prevents active-set 2-cycles via exact dependent-row swaps.
//!
//! # Key Types
//! - [`OnlineSolver`]: Pre-validated problem factorizations (`L_H`, symmetry-symmetrized `H`, `SlabRelation`s).
//! - [`OnlineWorkspace`]: Reusable primal, dual, working-set, QR, and LP scratch buffers with optional `deadline`.
//! - [`OnlineSolution`] & [`OnlineStatus`]: Primal vector `z`, dual multipliers `lambda`, active inequality
//!   indices, objective value, iteration count, and certified status (`Optimal`, `Infeasible`, `Unbounded`, `NumericalError`).
//!
//! # Core Functions & Data Flow
//! - [`OnlineSolver::from_raw`], [`OnlineSolver::from_raw_with_chol`], & [`OnlineSolver::from_normalized`]:
//!   Classify `H`, precompute row norms and antiparallel slab relations, and build solver state.
//! - [`OnlineSolver::solve_at`], [`OnlineSolver::solve_at_into`], & [`OnlineSolver::solve_at_warm_noalloc`]:
//!   Find or warm-start a feasible point, iterate primal active-set steps (`kkt_subproblem`), and finalize KKT (`solver_psd`).

use std::time::Instant;

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::{eft_dot, eft_dot_value};
use empqp_core::linalg::{cholesky_lower, jacobi_svd, pivoted_qr, qr_extract_q, PivotedQr};
use empqp_core::problem::{classify_problem_with_chol, NormalizedProblem};
use empqp_core::types::{MpqpRaw, MpqpRawView, ProblemClass};

/// Overflow- and subnormal-safe Euclidean norm `||v||_2` using direct division by `max_abs`
/// (never multiplying by `1.0 / max_abs`, which overflows for subnormal magnitudes).
#[inline]
pub(crate) fn safe_l2_norm(v: &[f64]) -> f64 {
    let mut a_inf = 0.0f64;
    for &x in v {
        let ax = x.abs();
        if ax.is_nan() || ax > a_inf {
            a_inf = ax;
        }
    }
    if a_inf == 0.0 || !a_inf.is_finite() {
        return a_inf;
    }
    let mut s = 0.0f64;
    for &x in v {
        let sx = x / a_inf;
        s = fmadd(sx, sx, s);
    }
    a_inf * s.sqrt()
}

/// Maximum finite parameter / linear-term magnitude accepted by `OnlineSolver` (`sqrt(f64::MAX) ~ 1.34e154`).
/// Beyond this scale, quadratic forms, Euclidean norms, and KKT scale products `s_p * s_d` overflow `f64`.
pub(crate) const MAX_SAFE_ONLINE_MAG: f64 = 1e150;

/// Terminal status for fixed-parameter online solves.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OnlineStatus {
    Optimal,
    Infeasible,
    Unbounded,
    NonConvex,
    NumericalError,
}

/// Solution returned by `OnlineSolver`.
#[derive(Clone, Debug, PartialEq)]
pub struct OnlineSolution {
    pub status: OnlineStatus,
    pub z: Vec<f64>,
    pub lambda: Vec<f64>,
    /// Sorted 0-based active inequality indices (excluding equalities).
    pub active_set: Vec<usize>,
    pub objective: f64,
    pub kkt_residual: f64,
    pub iterations: usize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct QrScratch {
    pub mat: Vec<f64>,
    pub qr: PivotedQr,
    pub rhs: Vec<f64>,
    pub qtb: Vec<f64>,
    pub gamma: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct SlabRelation {
    pub q_row: usize,
    pub terms: Vec<(usize, f64)>,
}

#[inline]
fn reserve_cap<T>(v: &mut Vec<T>, target: usize) {
    if v.capacity() < target {
        v.reserve(target - v.len());
    }
}

/// Reusable scratch buffers for allocation-free repeated calls to `OnlineSolver::solve_at_warm`.
#[derive(Clone, Debug, Default)]
pub struct OnlineWorkspace {
    pub deadline: Option<Instant>,
    pub g_th: Vec<f64>,
    pub rhs_th: Vec<f64>,
    pub g_th_eval: Vec<f64>,
    pub rhs_th_eval: Vec<f64>,
    pub z: Vec<f64>,
    pub lambda: Vec<f64>,
    pub z_bak: Vec<f64>,
    pub lam_bak: Vec<f64>,
    pub p_step: Vec<f64>,
    pub grad: Vec<f64>,
    pub neg_grad: Vec<f64>,
    pub eq_res: Vec<f64>,
    pub working_set: Vec<usize>,
    pub ws_copy: Vec<usize>,
    pub ws_trial: Vec<usize>,
    pub in_ws: Vec<bool>,
    pub(crate) locked_eq: Vec<bool>,
    pub(crate) slab_rels: Vec<SlabRelation>,
    pub kkt_mat: Vec<f64>,
    pub kkt_rhs: Vec<f64>,
    pub kkt_sol: Vec<f64>,
    pub(crate) ns_bak: Vec<f64>,
    pub schur: Vec<f64>,
    pub schur_l: Vec<f64>,
    pub h_inv_at: Vec<f64>,
    pub col_tmp: Vec<f64>,
    pub z0: Vec<f64>,
    pub lam: Vec<f64>,
    pub ir_res_p: Vec<f64>,
    pub ir_res_d: Vec<f64>,
    pub ir_dz: Vec<f64>,
    pub ir_dlam: Vec<f64>,
    pub active_out: Vec<usize>,
    pub(crate) qr_scratch: QrScratch,
    pub(crate) psd_h_reg: Vec<f64>,
    pub(crate) psd_l_reg: Vec<f64>,
    pub(crate) psd_z_prev: Vec<f64>,
    pub(crate) psd_g_prox: Vec<f64>,
    pub(crate) psd_warm: Vec<usize>,
    pub(crate) index_ws: crate::index::IndexWorkspace,
    pub(crate) eval_candidates: Vec<usize>,
    pub(crate) eval_trial_z: Vec<f64>,
}

impl OnlineWorkspace {
    pub fn new(n: usize, m: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_dims(n, m);
        ws
    }

    #[inline]
    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
    }

    #[inline]
    pub(crate) fn is_expired(&self) -> bool {
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    pub(crate) fn ensure_dims(&mut self, n: usize, m: usize) {
        if self.g_th.len() != n {
            for v in [
                &mut self.g_th,
                &mut self.g_th_eval,
                &mut self.z,
                &mut self.z_bak,
                &mut self.p_step,
                &mut self.grad,
                &mut self.neg_grad,
                &mut self.col_tmp,
                &mut self.z0,
                &mut self.ir_res_p,
                &mut self.ir_dz,
                &mut self.qr_scratch.rhs,
                &mut self.qr_scratch.qtb,
            ] {
                v.resize(n, 0.0);
            }
        }
        if self.rhs_th.len() != m {
            for v in [
                &mut self.rhs_th,
                &mut self.rhs_th_eval,
                &mut self.lambda,
                &mut self.lam_bak,
            ] {
                v.resize(m, 0.0);
            }
            self.in_ws.resize(m, false);
            self.locked_eq.resize(m, false);
        }
        let max_ws = n + 2;
        for v in [
            &mut self.working_set,
            &mut self.ws_copy,
            &mut self.ws_trial,
            &mut self.qr_scratch.qr.perm,
        ] {
            reserve_cap(v, max_ws);
        }
        for v in [
            &mut self.eq_res,
            &mut self.lam,
            &mut self.ir_res_d,
            &mut self.ir_dlam,
            &mut self.qr_scratch.gamma,
            &mut self.qr_scratch.qr.tau,
        ] {
            reserve_cap(v, max_ws);
        }
        for v in [&mut self.schur, &mut self.schur_l, &mut self.h_inv_at] {
            reserve_cap(v, n * n);
        }
        reserve_cap(&mut self.qr_scratch.mat, n * max_ws);
        reserve_cap(&mut self.qr_scratch.qr.qr, n * max_ws);
        for v in [&mut self.kkt_sol, &mut self.ns_bak, &mut self.kkt_rhs] {
            reserve_cap(v, 2 * n);
        }
        reserve_cap(&mut self.active_out, m.min(n + 4));
    }
}

/// Equality-eliminated convex subspace metadata used when ambient `raw.h` has negative curvature
/// orthogonal to `ker(A_eq)` while the equality-reduced Hessian `Q_2^T H Q_2` is PSD or zero.
#[derive(Clone, Debug)]
pub(crate) struct EqReducedOnline {
    pub(crate) n_red: usize,
    pub(crate) eq_basis: Vec<usize>,
    pub(crate) eq_norms: Vec<f64>,
    pub(crate) eq_qr: PivotedQr,
    pub(crate) eq_q1: Vec<f64>,       // n x r_eq row-major
    pub(crate) nullspace_z: Vec<f64>, // n x n_red row-major
    pub(crate) ineq_orig_indices: Vec<usize>,
    pub(crate) h_red: Vec<f64>,  // n_red x n_red
    pub(crate) a_ineq: Vec<f64>, // m_ineq x n_red
}

/// Fixed-parameter QP / PSD-QP / LP solver directly backed by `MpqpRaw`.
#[derive(Clone, Debug)]
pub struct OnlineSolver {
    pub(crate) raw: MpqpRaw,
    pub(crate) class: ProblemClass,
    pub(crate) h_sym: Vec<f64>,
    l_h: Option<Vec<f64>>,
    cond_h: f64,
    pub(crate) h_inf: f64,
    pub(crate) a_row_norms: Vec<f64>,
    pub(crate) a_max_norm: f64,
    pub(crate) is_eq: Vec<bool>,
    pub(crate) psd_null_v: Vec<f64>,
    pub(crate) psd_d_null: usize,
    pub(crate) eq_reduced: Option<EqReducedOnline>,
}

impl OnlineSolver {
    #[inline]
    pub fn from_raw(raw: &MpqpRaw) -> Result<Self, String> {
        Self::from_view(raw.as_view())
    }

    pub fn from_view(raw: MpqpRawView<'_>) -> Result<Self, String> {
        raw.validate_structure()?;
        let (h_sym, h_inf) = Self::build_h_sym(raw);
        let (class, l_h, _cond_l, cond_h) = classify_problem_with_chol(&h_sym, raw.n);
        if raw.n_eq > 0 && class != ProblemClass::StrictConvexQp {
            // Ambient `raw.h` may be indefinite, PSD, or zero orthogonal to `ker(A_eq)` while
            // the equality-reduced Hessian `Q_2^T H Q_2` is strictly convex (or convex when
            // ambient `H` was nonconvex). Promote PSD/LP only when the reduced problem is
            // strictly convex so genuine nullspace-PSD / LP problems retain their original-space
            // canonical solvers.
            if let Some((red_class, red)) = Self::try_build_eq_reduced_from_raw(raw, &h_sym) {
                if class == ProblemClass::NonConvex || red_class == ProblemClass::StrictConvexQp {
                    let mut solver =
                        Self::finish_init(raw, red_class, h_sym, h_inf, None, f64::INFINITY)?;
                    solver.eq_reduced = Some(red);
                    return Ok(solver);
                }
            }
        }
        Self::finish_init(raw, class, h_sym, h_inf, l_h, cond_h)
    }

    #[inline]
    pub fn from_raw_with_chol(
        raw: &MpqpRaw,
        class: ProblemClass,
        l_h: Option<&[f64]>,
        cond_h: f64,
    ) -> Result<Self, String> {
        Self::from_view_with_chol(raw.as_view(), class, l_h, cond_h)
    }

    pub fn from_view_with_chol(
        raw: MpqpRawView<'_>,
        class: ProblemClass,
        l_h: Option<&[f64]>,
        cond_h: f64,
    ) -> Result<Self, String> {
        raw.validate_structure()?;
        let n = raw.n;
        let (h_sym, h_inf) = Self::build_h_sym(raw);
        let (lh_out, ch_out) = match class {
            ProblemClass::StrictConvexQp => match l_h {
                Some(ls) if ls.len() == n * n && cond_h.is_finite() => (Some(ls.to_vec()), cond_h),
                _ => {
                    let mut l_try = vec![0.0f64; n * n];
                    (
                        cholesky_lower(&h_sym, n, &mut l_try).ok().map(|()| l_try),
                        cond_h,
                    )
                }
            },
            ProblemClass::PositiveSemidefiniteQp => (None, f64::INFINITY),
            _ => (None, cond_h),
        };
        Self::finish_init(raw, class, h_sym, h_inf, lh_out, ch_out)
    }

    pub fn from_normalized(prob: &NormalizedProblem<'_>) -> Result<Self, String> {
        if prob.rank_eq == 0 {
            return Self::from_view_with_chol(
                prob.raw,
                prob.class,
                prob.l_h.as_deref(),
                prob.cond_h,
            );
        }
        match prob.class {
            ProblemClass::NonConvex
            | ProblemClass::Infeasible
            | ProblemClass::EmptyParameterDomain
            | ProblemClass::Unbounded => {
                Self::from_view_with_chol(prob.raw, prob.class, None, f64::INFINITY)
            }
            _ => {
                prob.raw.validate_structure()?;
                let (h_sym, h_inf) = Self::build_h_sym(prob.raw);
                let (raw_class, l_h, _cond_l, cond_h) =
                    classify_problem_with_chol(&h_sym, prob.raw.n);
                if raw_class == ProblemClass::NonConvex
                    || (prob.class == ProblemClass::StrictConvexQp
                        && raw_class != ProblemClass::StrictConvexQp)
                {
                    // Ambient `raw.h` is nonconvex, PSD, or zero orthogonal to `ker(A_eq)`
                    // while `H_red = Q_2^T H Q_2` is convex (or strictly convex on `ker(A_eq)`).
                    let mut solver =
                        Self::finish_init(prob.raw, prob.class, h_sym, h_inf, None, f64::INFINITY)?;
                    let red =
                        Self::build_eq_reduced(prob, &solver.a_row_norms).ok_or_else(|| {
                            "failed to construct equality-reduced convex subspace".to_string()
                        })?;
                    solver.eq_reduced = Some(red);
                    Ok(solver)
                } else {
                    Self::finish_init(prob.raw, raw_class, h_sym, h_inf, l_h, cond_h)
                }
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn build_eq_qr_basis(
        raw: MpqpRawView<'_>,
        a_row_norms: Option<&[f64]>,
        expected_rank: Option<usize>,
    ) -> Option<(usize, Vec<usize>, Vec<f64>, PivotedQr, Vec<f64>, Vec<f64>)> {
        let n = raw.n;
        let mut valid_eq = Vec::with_capacity(raw.eq.len());
        let mut valid_norms = Vec::with_capacity(raw.eq.len());
        for &eq_idx in raw.eq {
            let r = eq_idx as usize;
            let nrm = match a_row_norms {
                Some(norms) => norms[r],
                None => safe_l2_norm(&raw.a[r * n..(r + 1) * n]),
            };
            if nrm > 0.0 && nrm.is_finite() {
                valid_eq.push(r);
                valid_norms.push(nrm);
            }
        }
        let k_all = valid_eq.len();
        if k_all == 0 {
            return None;
        }
        let mut at_all = vec![0.0f64; n * k_all];
        for (c, &r) in valid_eq.iter().enumerate() {
            let nrm = valid_norms[c];
            let row = &raw.a[r * n..(r + 1) * n];
            for i in 0..n {
                at_all[i * k_all + c] = row[i] / nrm;
            }
        }
        let qr_all = pivoted_qr(&at_all, n, k_all, 1e-12);
        let r_eq = match expected_rank {
            Some(exp_r) => {
                if exp_r == 0 || qr_all.rank < exp_r {
                    return None;
                }
                exp_r
            }
            None => {
                if qr_all.rank == 0 {
                    return None;
                }
                qr_all.rank
            }
        };
        let mut eq_basis = Vec::with_capacity(r_eq);
        let mut eq_norms = Vec::with_capacity(r_eq);
        let mut at_basis = vec![0.0f64; n * r_eq];
        for c in 0..r_eq {
            let src_c = qr_all.perm[c];
            let r = valid_eq[src_c];
            let nrm = valid_norms[src_c];
            eq_basis.push(r);
            eq_norms.push(nrm);
            let row = &raw.a[r * n..(r + 1) * n];
            for i in 0..n {
                at_basis[i * r_eq + c] = row[i] / nrm;
            }
        }
        let eq_qr = pivoted_qr(&at_basis, n, r_eq, 1e-12);
        if eq_qr.rank != r_eq {
            return None;
        }
        let q_full = qr_extract_q(&eq_qr);
        let mut eq_q1 = vec![0.0f64; n * r_eq];
        for i in 0..n {
            for j in 0..r_eq {
                eq_q1[i * r_eq + j] = q_full[i * n + j];
            }
        }
        let n_red = n - r_eq;
        let mut nullspace_z = vec![0.0f64; n * n_red];
        for i in 0..n {
            for j in 0..n_red {
                nullspace_z[i * n_red + j] = q_full[i * n + (r_eq + j)];
            }
        }
        Some((r_eq, eq_basis, eq_norms, eq_qr, eq_q1, nullspace_z))
    }

    fn try_build_eq_reduced_from_raw(
        raw: MpqpRawView<'_>,
        h_sym: &[f64],
    ) -> Option<(ProblemClass, EqReducedOnline)> {
        let (n, m) = (raw.n, raw.m);
        let (r_eq, eq_basis, eq_norms, eq_qr, eq_q1, nullspace_z) =
            Self::build_eq_qr_basis(raw, None, None)?;
        let n_red = n - r_eq;

        let mut is_eq = vec![false; m];
        for &idx in raw.eq {
            is_eq[idx as usize] = true;
        }
        let mut ineq_orig_indices = Vec::with_capacity(m.saturating_sub(raw.n_eq));
        for (i, &eq_flag) in is_eq.iter().enumerate() {
            if !eq_flag {
                ineq_orig_indices.push(i);
            }
        }
        let m_ineq = ineq_orig_indices.len();

        if n_red == 0 {
            return Some((
                ProblemClass::StrictConvexQp,
                EqReducedOnline {
                    n_red: 0,
                    eq_basis,
                    eq_norms,
                    eq_qr,
                    eq_q1,
                    nullspace_z,
                    ineq_orig_indices,
                    h_red: Vec::new(),
                    a_ineq: Vec::new(),
                },
            ));
        }

        let mut q_cols = vec![vec![0.0f64; n]; n_red];
        for j in 0..n_red {
            for k in 0..n {
                q_cols[j][k] = nullspace_z[k * n_red + j];
            }
        }
        let mut hz_cols = vec![vec![0.0f64; n]; n_red];
        let mut abs_hz_cols = vec![vec![0.0f64; n]; n_red];
        for i in 0..n {
            let h_row = &h_sym[i * n..(i + 1) * n];
            for j in 0..n_red {
                let (hi, lo) = eft_dot(h_row, &q_cols[j]);
                hz_cols[j][i] = hi + lo;
                let mut abs_acc = 0.0f64;
                for k in 0..n {
                    abs_acc = fmadd(h_row[k].abs(), q_cols[j][k].abs(), abs_acc);
                }
                abs_hz_cols[j][i] = abs_acc;
            }
        }
        let mut h_red = vec![0.0f64; n_red * n_red];
        let mut proj_h_abs_max = 0.0f64;
        for i in 0..n_red {
            for j in 0..n_red {
                let (hi, lo) = eft_dot(&q_cols[i], &hz_cols[j]);
                h_red[i * n_red + j] = hi + lo;
                let mut abs_acc = 0.0f64;
                for k in 0..n {
                    abs_acc = fmadd(q_cols[i][k].abs(), abs_hz_cols[j][k], abs_acc);
                }
                proj_h_abs_max = proj_h_abs_max.max(abs_acc);
            }
        }
        for i in 0..n_red {
            for j in (i + 1)..n_red {
                let a = h_red[i * n_red + j];
                let b = h_red[j * n_red + i];
                let avg = if a == b { a } else { 0.5 * a + 0.5 * b };
                h_red[i * n_red + j] = avg;
                h_red[j * n_red + i] = avg;
            }
        }
        if h_red.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let tol_qr_1st = ((n as f64) * 64.0 * f64::EPSILON).clamp(1e-13, 1e-11);
        let h_red_max = h_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if h_red_max <= tol_qr_1st * proj_h_abs_max {
            h_red.fill(0.0);
        }
        let (red_class, _, _, _) = classify_problem_with_chol(&h_red, n_red);
        if red_class == ProblemClass::NonConvex {
            return None;
        }

        let mut a_ineq = vec![0.0f64; m_ineq * n_red];
        for (ii, &orig_r) in ineq_orig_indices.iter().enumerate() {
            let a_row = &raw.a[orig_r * n..(orig_r + 1) * n];
            for j in 0..n_red {
                let (hi, lo) = eft_dot(a_row, &q_cols[j]);
                let val = hi + lo;
                if !val.is_finite() {
                    return None;
                }
                a_ineq[ii * n_red + j] = val;
            }
        }

        Some((
            red_class,
            EqReducedOnline {
                n_red,
                eq_basis,
                eq_norms,
                eq_qr,
                eq_q1,
                nullspace_z,
                ineq_orig_indices,
                h_red,
                a_ineq,
            },
        ))
    }

    fn build_eq_reduced(
        prob: &NormalizedProblem<'_>,
        a_row_norms: &[f64],
    ) -> Option<EqReducedOnline> {
        let (_r_eq, eq_basis, eq_norms, eq_qr, eq_q1, _nullspace_z) =
            Self::build_eq_qr_basis(prob.raw, Some(a_row_norms), Some(prob.rank_eq))?;
        Some(EqReducedOnline {
            n_red: prob.n_red,
            eq_basis,
            eq_norms,
            eq_qr,
            eq_q1,
            nullspace_z: prob.nullspace_z.clone(),
            ineq_orig_indices: prob.ineq_orig_indices.clone(),
            h_red: prob.h_red.clone(),
            a_ineq: prob.a_ineq.clone(),
        })
    }

    fn build_h_sym(raw: MpqpRawView<'_>) -> (Vec<f64>, f64) {
        let n = raw.n;
        let (mut h_sym, mut h_inf) = (vec![0.0f64; n * n], 0.0f64);
        for i in 0..n {
            let mut row_s = 0.0;
            for j in 0..n {
                let v = raw.h_sym(i, j);
                h_sym[i * n + j] = v;
                row_s += v.abs();
            }
            h_inf = h_inf.max(row_s);
        }
        (h_sym, h_inf)
    }

    fn finish_init(
        raw: MpqpRawView<'_>,
        class: ProblemClass,
        h_sym: Vec<f64>,
        h_inf: f64,
        l_h: Option<Vec<f64>>,
        cond_h: f64,
    ) -> Result<Self, String> {
        let (n, m) = (raw.n, raw.m);
        let mut is_eq = vec![false; m];
        for &idx in raw.eq {
            is_eq[idx as usize] = true;
        }
        let a_row_norms: Vec<f64> = (0..m)
            .map(|i| safe_l2_norm(&raw.a[i * n..(i + 1) * n]))
            .collect();
        let a_max_norm =
            a_row_norms.iter().copied().fold(
                0.0f64,
                |acc, v| {
                    if v.is_nan() || v > acc {
                        v
                    } else {
                        acc
                    }
                },
            );
        let (psd_null_v, psd_d_null) = if class == ProblemClass::PositiveSemidefiniteQp {
            let h_max = h_sym.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let h_scaled: Vec<f64> = if h_max > 0.0 && h_max.is_finite() {
                let exp_bits = ((h_max.to_bits() >> 52) & 0x7ff) as i32;
                let shift = if exp_bits == 0 {
                    1022
                } else {
                    (1023 - exp_bits).clamp(-1022, 1022)
                };
                let scale_up = f64::from_bits(((1023 + shift) as u64) << 52);
                h_sym.iter().map(|&v| v * scale_up).collect()
            } else {
                h_sym.clone()
            };
            let svd = jacobi_svd(&h_scaled, n, n);
            let s0 = svd.s.first().copied().unwrap_or(0.0);
            let null_cols: Vec<usize> = (0..n).filter(|&j| svd.s[j] <= 1e-14 * s0).collect();
            let d_null = null_cols.len();
            let mut v_null = vec![0.0f64; n * d_null];
            for i in 0..n {
                for (k, &col) in null_cols.iter().enumerate() {
                    v_null[i * d_null + k] = svd.v[i * n + col];
                }
            }
            (v_null, d_null)
        } else {
            (Vec::new(), 0)
        };
        Ok(Self {
            raw: raw.to_owned_raw(),
            class,
            h_sym,
            l_h,
            cond_h,
            h_inf,
            a_row_norms,
            a_max_norm,
            is_eq,
            psd_null_v,
            psd_d_null,
            eq_reduced: None,
        })
    }

    #[inline]
    pub(crate) fn row_feas_scale(&self, row_idx: usize, rhs_i: f64, z: &[f64]) -> f64 {
        let n = self.raw.n;
        let a_row = &self.raw.a[row_idx * n..(row_idx + 1) * n];
        let mut row_dot_abs = 0.0f64;
        for j in 0..n {
            row_dot_abs += a_row[j].abs() * z[j].abs();
        }
        1.0 + rhs_i.abs() + row_dot_abs
    }

    #[inline]
    pub fn raw(&self) -> &MpqpRaw {
        &self.raw
    }

    #[inline]
    pub fn problem_class(&self) -> ProblemClass {
        self.class
    }

    pub fn solve_at(&self, theta: &[f64]) -> OnlineSolution {
        self.solve_at_warm(
            theta,
            None,
            &mut OnlineWorkspace::new(self.raw.n, self.raw.m),
        )
    }
    pub fn solve_at_into(&self, theta: &[f64], ws: &mut OnlineWorkspace) -> OnlineSolution {
        self.solve_at_warm(theta, None, ws)
    }

    pub fn solve_at_warm_noalloc(
        &self,
        theta: &[f64],
        warm_active: Option<&[usize]>,
        ws: &mut OnlineWorkspace,
    ) -> (OnlineStatus, f64, f64, usize) {
        assert_eq!(theta.len(), self.raw.p, "theta length mismatch");
        let _tier = CpuTier::active();
        let (n, m, p) = (self.raw.n, self.raw.m, self.raw.p);
        ws.ensure_dims(n, m);
        if ws.is_expired() || !theta.iter().all(|v| v.is_finite()) {
            ws.z.fill(0.0);
            ws.lambda.fill(0.0);
            ws.active_out.clear();
            return (
                OnlineStatus::NumericalError,
                f64::INFINITY,
                f64::INFINITY,
                0,
            );
        }
        let mut g_inf = 0.0f64;
        for i in 0..n {
            let v = self.raw.f[i] + eft_dot_value(&self.raw.f_th[i * p..(i + 1) * p], theta);
            if !v.is_finite() || v.abs() > MAX_SAFE_ONLINE_MAG {
                ws.z.fill(0.0);
                ws.lambda.fill(0.0);
                ws.active_out.clear();
                return (
                    OnlineStatus::NumericalError,
                    f64::INFINITY,
                    f64::INFINITY,
                    0,
                );
            }
            g_inf = g_inf.max(v.abs());
            ws.g_th[i] = v;
            ws.g_th_eval[i] = v;
        }
        let mut rhs_inf = 0.0f64;
        for i in 0..m {
            let v = self.raw.b[i] + eft_dot_value(&self.raw.b_th[i * p..(i + 1) * p], theta);
            if !v.is_finite() || v.abs() > MAX_SAFE_ONLINE_MAG {
                ws.z.fill(0.0);
                ws.lambda.fill(0.0);
                ws.active_out.clear();
                return (
                    OnlineStatus::NumericalError,
                    f64::INFINITY,
                    f64::INFINITY,
                    0,
                );
            }
            rhs_inf = rhs_inf.max(v.abs());
            ws.rhs_th[i] = v;
            ws.rhs_th_eval[i] = v;
        }
        let p_scale = 1.0 + rhs_inf + self.a_max_norm;
        let d_scale = 1.0 + g_inf + self.h_inf;
        if !p_scale.is_finite()
            || !d_scale.is_finite()
            || p_scale > MAX_SAFE_ONLINE_MAG
            || d_scale > MAX_SAFE_ONLINE_MAG
            || !(p_scale * d_scale).is_finite()
        {
            ws.z.fill(0.0);
            ws.lambda.fill(0.0);
            ws.active_out.clear();
            return (
                OnlineStatus::NumericalError,
                f64::INFINITY,
                f64::INFINITY,
                0,
            );
        }
        if let Some(ref red) = self.eq_reduced {
            return self.solve_eq_reduced_ws(red, theta, ws);
        }
        match self.class {
            ProblemClass::NonConvex => {
                ws.z.fill(0.0);
                ws.lambda.fill(0.0);
                ws.active_out.clear();
                (OnlineStatus::NonConvex, f64::NAN, f64::INFINITY, 0)
            }
            ProblemClass::StrictConvexQp => self.solve_strict_convex_qp_ws(theta, warm_active, ws),
            ProblemClass::LinearProgram => self.solve_fixed_lp_canonical_ws(theta, ws),
            ProblemClass::PositiveSemidefiniteQp => self.solve_psd_qp_canonical_ws(theta, ws),
            _ => {
                ws.z.fill(0.0);
                ws.lambda.fill(0.0);
                ws.active_out.clear();
                (OnlineStatus::Infeasible, f64::INFINITY, f64::INFINITY, 0)
            }
        }
    }

    pub fn solve_at_warm(
        &self,
        theta: &[f64],
        warm_active: Option<&[usize]>,
        ws: &mut OnlineWorkspace,
    ) -> OnlineSolution {
        let (status, objective, kkt_residual, iterations) =
            self.solve_at_warm_noalloc(theta, warm_active, ws);
        OnlineSolution {
            status,
            z: ws.z.clone(),
            lambda: ws.lambda.clone(),
            active_set: ws.active_out.clone(),
            objective,
            kkt_residual,
            iterations,
        }
    }

    fn split_locked_slab_multipliers(&self, ws: &mut OnlineWorkspace) {
        for rel in ws.slab_rels.iter().rev() {
            let mut t_shift = 0.0f64;
            for &(r_idx, beta) in &rel.terms {
                if !self.is_eq[r_idx] && beta > 0.0 && ws.lambda[r_idx] < 0.0 {
                    t_shift = t_shift.max(-ws.lambda[r_idx] / beta);
                }
            }
            if t_shift > 0.0 {
                ws.lambda[rel.q_row] += t_shift;
                for &(r_idx, beta) in &rel.terms {
                    ws.lambda[r_idx] += t_shift * beta;
                    if !self.is_eq[r_idx]
                        && ws.lambda[r_idx] < 0.0
                        && ws.lambda[r_idx] > -1e-15 * t_shift
                    {
                        ws.lambda[r_idx] = 0.0;
                    }
                }
            }
        }
    }

    fn init_eq_working_set(&self, ws: &mut OnlineWorkspace) {
        for &eq_idx in &self.raw.eq {
            let r = eq_idx as usize;
            if self.is_row_independent_qr(&ws.working_set, r, &mut ws.qr_scratch) {
                ws.working_set.push(r);
                ws.in_ws[r] = true;
            }
        }
    }

    /// Find a valid positive-gamma working-set row to exchange with dependent row `cand`.
    fn find_dependent_ws_swap(
        &self,
        cand: usize,
        qr_tols: &[f64],
        use_bland: bool,
        ws: &mut OnlineWorkspace,
    ) -> Option<usize> {
        let (n, k_ws, c_nrm) = (
            self.raw.n,
            ws.working_set.len(),
            self.a_row_norms[cand].max(1e-30),
        );
        for &qr_tol in qr_tols {
            let gamma_floor = if qr_tol > 1e-12 { 1e-11 } else { 1e-13 };
            let (mut swap_pos, mut best_ratio) = (None, f64::INFINITY);
            for pos in 0..k_ws {
                let r_idx = ws.working_set[pos];
                if ws.locked_eq[r_idx]
                    || ws.lam[pos] * (self.a_row_norms[r_idx] / c_nrm) <= gamma_floor
                {
                    continue;
                }
                ws.ws_trial.clear();
                for (idx_p, &w_r) in ws.working_set.iter().enumerate() {
                    if idx_p != pos {
                        ws.ws_trial.push(w_r);
                    }
                }
                if !self.is_row_independent_qr_tol(&ws.ws_trial, cand, qr_tol, &mut ws.qr_scratch) {
                    continue;
                }
                if use_bland {
                    if swap_pos.is_none_or(|prev| r_idx < ws.working_set[prev]) {
                        swap_pos = Some(pos);
                    }
                } else {
                    let ratio = ws.kkt_sol.get(n + pos).copied().unwrap_or(0.0) / ws.lam[pos];
                    if ratio < best_ratio {
                        best_ratio = ratio;
                        swap_pos = Some(pos);
                    }
                }
            }
            if swap_pos.is_some() {
                return swap_pos;
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_active_set_qp(
        &self,
        h_mat: &[f64],
        l_h_opt: Option<&[f64]>,
        cond_h: f64,
        g_vec: &[f64],
        rhs_vec: &[f64],
        warm_active: Option<&[usize]>,
        ws: &mut OnlineWorkspace,
    ) -> Result<(OnlineStatus, usize), String> {
        if ws.is_expired() {
            return Err("online QP deadline exceeded".to_string());
        }
        let (n, m) = (self.raw.n, self.raw.m);
        let g_scale = 1.0 + self.h_inf + g_vec.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let s_p = 1.0 + rhs_vec.iter().fold(0.0f64, |a, &v| a.max(v.abs()));

        ws.working_set.clear();
        ws.in_ws.fill(false);
        ws.locked_eq.copy_from_slice(&self.is_eq);
        ws.slab_rels.clear();
        for i in 0..n {
            ws.neg_grad[i] = -g_vec[i];
        }

        if self.raw.n_eq == 0 && warm_active.is_none() {
            ws.ws_copy.clear();
            ws.eq_res.clear();
            if self
                .solve_kkt_subproblem_ws(h_mat, l_h_opt, cond_h, g_scale, ws)
                .is_ok()
            {
                ws.z.copy_from_slice(&ws.kkt_sol[..n]);
                let feas = ws.z.iter().all(|v| v.is_finite())
                    && (0..m).all(|i| {
                        let row_s = self.row_feas_scale(i, rhs_vec[i], &ws.z);
                        let az = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z);
                        let diff = az - rhs_vec[i];
                        row_s.is_finite() && diff.is_finite() && diff <= 1e-11 * row_s
                    });
                if feas {
                    ws.lambda.fill(0.0);
                    return Ok((OnlineStatus::Optimal, 0));
                }
            }
        }

        let (mut have_feasible_start, mut at_subspace_min) = (false, false);
        if let Some(warm) = warm_active {
            self.init_eq_working_set(ws);
            for &r in warm {
                if r < m
                    && !ws.in_ws[r]
                    && self.is_row_independent_qr(&ws.working_set, r, &mut ws.qr_scratch)
                {
                    ws.working_set.push(r);
                    ws.in_ws[r] = true;
                }
            }
            ws.ws_copy.clear();
            ws.ws_copy.extend_from_slice(&ws.working_set);
            ws.eq_res.clear();
            for &r in &ws.ws_copy {
                ws.eq_res.push(rhs_vec[r]);
            }
            if self
                .solve_kkt_subproblem_ws(h_mat, l_h_opt, cond_h, g_scale, ws)
                .is_ok()
            {
                ws.z.copy_from_slice(&ws.kkt_sol[..n]);
                let feas = ws.z.iter().all(|v| v.is_finite())
                    && (0..m).all(|i| {
                        let row_s = self.row_feas_scale(i, rhs_vec[i], &ws.z);
                        let az = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z);
                        let diff = az - rhs_vec[i];
                        if !row_s.is_finite() || !diff.is_finite() {
                            return false;
                        }
                        let viol = if self.is_eq[i] {
                            diff.abs()
                        } else {
                            diff.max(0.0)
                        };
                        viol <= 1e-11 * row_s
                    });
                if feas {
                    have_feasible_start = true;
                    at_subspace_min = true;
                    if ws.working_set.iter().enumerate().all(|(pos, &r_idx)| {
                        self.is_eq[r_idx]
                            || ws.kkt_sol[n + pos] * self.a_row_norms[r_idx].max(1.0)
                                >= -1e-13 * g_scale
                    }) {
                        self.polish_subproblem_solution(h_mat, g_vec, rhs_vec, g_scale, ws);
                        return Ok((OnlineStatus::Optimal, 0));
                    }
                }
            }
        }

        if !have_feasible_start {
            ws.working_set.clear();
            ws.in_ws.fill(false);
            let z0 = match self.find_feasible_point_ws(rhs_vec, ws.deadline) {
                (OnlineStatus::Optimal, Some(z)) => z,
                (OnlineStatus::Infeasible, _) => return Ok((OnlineStatus::Infeasible, 0)),
                _ => return Err("Phase-I feasibility LP numerical error".to_string()),
            };
            ws.z.copy_from_slice(&z0);
            self.init_eq_working_set(ws);
            for i in 0..m {
                if ws.in_ws[i] || ws.working_set.len() >= n {
                    continue;
                }
                let row_s = self.row_feas_scale(i, rhs_vec[i], &ws.z);
                let az = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z);
                if row_s.is_finite()
                    && az.is_finite()
                    && (rhs_vec[i] - az).abs() <= 1e-10 * row_s
                    && self.is_row_independent_qr(&ws.working_set, i, &mut ws.qr_scratch)
                {
                    ws.working_set.push(i);
                    ws.in_ws[i] = true;
                }
            }
        }

        let max_iters = 500 + 15 * m;
        let (mut stall_count, mut weak_drop_count, mut iter) = (0usize, 0usize, 0usize);
        while iter < max_iters {
            iter += 1;
            if (iter & 31) == 0 && ws.is_expired() {
                return Err("online QP deadline exceeded".to_string());
            }

            ws.ws_copy.clear();
            ws.ws_copy.extend_from_slice(&ws.working_set);
            ws.eq_res.clear();
            let mut max_rel_eq_viol = 0.0f64;
            for &r_idx in &ws.ws_copy {
                let row_s = self.row_feas_scale(r_idx, rhs_vec[r_idx], &ws.z);
                let az = eft_dot_value(&self.raw.a[r_idx * n..(r_idx + 1) * n], &ws.z);
                let eq_err = (rhs_vec[r_idx] - az).abs();
                if !row_s.is_finite() || !eq_err.is_finite() {
                    return Err("non-finite working-set residual in active-set QP".to_string());
                }
                max_rel_eq_viol = max_rel_eq_viol.max(eq_err / row_s);
                ws.eq_res.push(rhs_vec[r_idx]);
            }
            self.solve_kkt_subproblem_ws(h_mat, l_h_opt, cond_h, g_scale, ws)?;

            let (mut p_inf, mut z_inf) = (0.0f64, 1.0f64);
            for i in 0..n {
                let pi = ws.kkt_sol[i] - ws.z[i];
                ws.p_step[i] = pi;
                p_inf = p_inf.max(pi.abs());
                z_inf = z_inf.max(ws.z[i].abs()).max(ws.kkt_sol[i].abs());
            }

            if at_subspace_min || (p_inf <= 1e-12 * z_inf && max_rel_eq_viol <= 1e-10) {
                ws.z.copy_from_slice(&ws.kkt_sol[..n]);
                at_subspace_min = false;
                let eff_stall = stall_count.max(weak_drop_count);
                let use_bland = eff_stall >= 8;
                let drop_tol = if eff_stall < 8 {
                    1e-13 * g_scale
                } else if eff_stall < 16 {
                    1e-11 * g_scale
                } else {
                    1e-10 * g_scale
                };
                let (mut drop_pos, mut min_force) = (None, -drop_tol);
                for (pos, &r_idx) in ws.working_set.iter().enumerate() {
                    if ws.locked_eq[r_idx] {
                        continue;
                    }
                    let force_i = ws.kkt_sol[n + pos] * self.a_row_norms[r_idx].max(1.0);
                    if force_i < -drop_tol {
                        if use_bland {
                            if drop_pos.is_none_or(|prev| r_idx < ws.working_set[prev]) {
                                drop_pos = Some(pos);
                            }
                        } else if force_i < min_force {
                            min_force = force_i;
                            drop_pos = Some(pos);
                        }
                    }
                }

                let Some(pos) = drop_pos else {
                    let (mut worst_viol, mut worst_i) = (0.0f64, None);
                    for i in 0..m {
                        if ws.in_ws[i] {
                            continue;
                        }
                        let row_s = self.row_feas_scale(i, rhs_vec[i], &ws.z);
                        let viol =
                            eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z) - rhs_vec[i];
                        if !row_s.is_finite() || !viol.is_finite() {
                            return Err(
                                "non-finite constraint residual in active-set QP".to_string()
                            );
                        }
                        if ws.locked_eq[i] {
                            if viol.abs() > 1e-10 * row_s {
                                return Err("violated locked-equality residual in active-set QP"
                                    .to_string());
                            }
                            continue;
                        }
                        if viol > 1e-10 * row_s && viol / row_s > worst_viol {
                            worst_viol = viol / row_s;
                            worst_i = Some(i);
                        }
                    }
                    if let Some(v_idx) = worst_i {
                        if self.is_row_independent_qr_tol(
                            &ws.working_set,
                            v_idx,
                            1e-13,
                            &mut ws.qr_scratch,
                        ) {
                            ws.working_set.push(v_idx);
                            ws.in_ws[v_idx] = true;
                            stall_count += 1;
                            continue;
                        }
                        if let Some(rel_err) = self.solve_dependent_row_gamma(
                            &ws.working_set,
                            v_idx,
                            &mut ws.qr_scratch,
                            &mut ws.lam,
                        ) {
                            if let Some(p_i) =
                                self.find_dependent_ws_swap(v_idx, &[1e-13], false, ws)
                            {
                                ws.in_ws[ws.working_set.remove(p_i)] = false;
                                ws.working_set.push(v_idx);
                                ws.in_ws[v_idx] = true;
                                stall_count += 1;
                                continue;
                            }
                            if rel_err <= 1e-10 {
                                if let Some(infeas) =
                                    self.handle_antiparallel_slab(v_idx, rhs_vec, s_p, ws)
                                {
                                    if infeas {
                                        return Ok((OnlineStatus::Infeasible, iter));
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    self.polish_subproblem_solution(h_mat, g_vec, rhs_vec, g_scale, ws);
                    self.split_locked_slab_multipliers(ws);
                    return Ok((OnlineStatus::Optimal, iter));
                };
                let dropped_r = ws.working_set.remove(pos);
                let dropped_force = ws.kkt_sol[n + pos] * self.a_row_norms[dropped_r].max(1.0);
                if dropped_force > -1e-10 * g_scale {
                    weak_drop_count = weak_drop_count.saturating_add(1);
                }
                ws.in_ws[dropped_r] = false;
            } else {
                let use_bland = stall_count.max(weak_drop_count) >= 8;
                let (mut alpha, mut block_idx) = (1.0f64, None::<usize>);
                for i in 0..m {
                    if ws.in_ws[i] || ws.locked_eq[i] {
                        continue;
                    }
                    let row_norm = self.a_row_norms[i];
                    if row_norm <= 1e-14 {
                        continue;
                    }
                    let a_row = &self.raw.a[i * n..(i + 1) * n];
                    let ap = eft_dot_value(a_row, &ws.p_step);
                    let ap_thresh = 1e-13 * p_inf * row_norm;
                    if !ap.is_finite() || !ap_thresh.is_finite() {
                        return Err(
                            "non-finite step direction projection in active-set QP".to_string()
                        );
                    }
                    if ap > ap_thresh {
                        let slack = rhs_vec[i] - eft_dot_value(a_row, &ws.z);
                        if !slack.is_finite() {
                            return Err("non-finite line-search slack in active-set QP".to_string());
                        }
                        let step = slack.max(0.0) / ap;
                        if !step.is_finite() {
                            return Err("non-finite line-search step in active-set QP".to_string());
                        }
                        if use_bland && step <= 1e-13 && alpha <= 1e-13 {
                            alpha = alpha.min(step);
                            if block_idx.is_none_or(|prev| i < prev) {
                                block_idx = Some(i);
                            }
                            continue;
                        }
                        let tie_tol = 1e-13 * alpha;
                        if step < alpha - tie_tol {
                            alpha = step;
                            block_idx = Some(i);
                        } else if (step - alpha).abs() <= tie_tol {
                            if let Some(prev) = block_idx {
                                if i < prev {
                                    block_idx = Some(i);
                                }
                                alpha = alpha.min(step);
                            } else if step < 1.0 {
                                alpha = step;
                                block_idx = Some(i);
                            }
                        }
                    }
                }

                if let Some(b_idx) = block_idx {
                    for i in 0..n {
                        ws.z[i] = fmadd(alpha, ws.p_step[i], ws.z[i]);
                    }
                    at_subspace_min = false;
                    stall_count = if alpha <= 1e-13 || alpha * p_inf <= 1e-12 * z_inf {
                        stall_count + 1
                    } else {
                        0
                    };

                    if self.is_row_independent_qr(&ws.working_set, b_idx, &mut ws.qr_scratch) {
                        ws.working_set.push(b_idx);
                        ws.in_ws[b_idx] = true;
                    } else {
                        let rel_err_opt = self.solve_dependent_row_gamma(
                            &ws.working_set,
                            b_idx,
                            &mut ws.qr_scratch,
                            &mut ws.lam,
                        );
                        let swap_pos = rel_err_opt.and_then(|_| {
                            self.find_dependent_ws_swap(b_idx, &[1e-11, 1e-13], use_bland, ws)
                        });
                        if let Some(pos) = swap_pos {
                            ws.in_ws[ws.working_set.remove(pos)] = false;
                            ws.working_set.push(b_idx);
                            ws.in_ws[b_idx] = true;
                        } else if self.is_row_independent_qr_tol(
                            &ws.working_set,
                            b_idx,
                            1e-13,
                            &mut ws.qr_scratch,
                        ) {
                            ws.working_set.push(b_idx);
                            ws.in_ws[b_idx] = true;
                        } else if rel_err_opt.is_some_and(|e| e <= 1e-10) {
                            if let Some(infeas) =
                                self.handle_antiparallel_slab(b_idx, rhs_vec, s_p, ws)
                            {
                                if infeas {
                                    return Ok((OnlineStatus::Infeasible, iter));
                                }
                                continue;
                            }
                            return Err(
                                "degenerate blocking constraint could not be exchanged".to_string()
                            );
                        } else {
                            return Err("degenerate blocking constraint stalled".to_string());
                        }
                    }
                } else {
                    ws.z.copy_from_slice(&ws.kkt_sol[..n]);
                    at_subspace_min = true;
                    if p_inf > 1e-10 * z_inf {
                        stall_count = 0;
                    } else {
                        stall_count += 1;
                    }
                }
            }
        }
        Err(format!("active-set QP reached iteration limit {max_iters}"))
    }

    fn handle_antiparallel_slab(
        &self,
        q_idx: usize,
        rhs_vec: &[f64],
        s_p: f64,
        ws: &mut OnlineWorkspace,
    ) -> Option<bool> {
        let (k_ws, q_nrm) = (ws.working_set.len(), self.a_row_norms[q_idx].max(1e-30));
        for pos in 0..k_ws {
            let r_idx = ws.working_set[pos];
            if !ws.locked_eq[r_idx] && ws.lam[pos] * (self.a_row_norms[r_idx] / q_nrm) > 1e-11 {
                return None;
            }
        }
        let (mut coeffs, mut rhs_sub) =
            (Vec::with_capacity(k_ws + 1), Vec::with_capacity(k_ws + 1));
        coeffs.push(1.0);
        rhs_sub.push(rhs_vec[q_idx]);
        for pos in 0..k_ws {
            let (r_idx, g_un) = (ws.working_set[pos], ws.lam[pos]);
            coeffs.push(-g_un);
            rhs_sub.push(rhs_vec[r_idx]);
        }
        let delta_b = eft_dot_value(&coeffs, &rhs_sub);
        let mut y_orig = vec![0.0f64; self.raw.m];
        y_orig[q_idx] = 1.0;
        for pos in 0..k_ws {
            let (r_idx, beta) = (ws.working_set[pos], -ws.lam[pos]);
            y_orig[r_idx] += if self.is_eq[r_idx] {
                beta
            } else {
                beta.max(0.0)
            };
        }
        if self.verify_orig_farkas_ray(&y_orig, rhs_vec) || delta_b < -1e-9 * s_p {
            return Some(true);
        }
        if delta_b.abs() <= 1e-9 * s_p {
            let mut terms = Vec::new();
            let mut newly_locked = !ws.locked_eq[q_idx];
            ws.locked_eq[q_idx] = true;
            for pos in 0..k_ws {
                let (r_idx, beta) = (ws.working_set[pos], -ws.lam[pos]);
                if !self.is_eq[r_idx] && beta * (self.a_row_norms[r_idx] / q_nrm) > 1e-12 {
                    if !ws.locked_eq[r_idx] {
                        ws.locked_eq[r_idx] = true;
                        newly_locked = true;
                    }
                    terms.push((r_idx, beta));
                } else if self.is_eq[r_idx] && beta != 0.0 {
                    terms.push((r_idx, beta));
                }
            }
            if newly_locked {
                ws.slab_rels.push(SlabRelation {
                    q_row: q_idx,
                    terms,
                });
                return Some(false);
            }
        }
        None
    }

    fn solve_strict_convex_qp_ws(
        &self,
        theta: &[f64],
        warm_active: Option<&[usize]>,
        ws: &mut OnlineWorkspace,
    ) -> (OnlineStatus, f64, f64, usize) {
        let (g, rhs) = (
            std::mem::take(&mut ws.g_th_eval),
            std::mem::take(&mut ws.rhs_th_eval),
        );
        let first = match self.run_active_set_qp(
            &self.h_sym,
            self.l_h.as_deref(),
            self.cond_h,
            &g,
            &rhs,
            warm_active,
            ws,
        ) {
            Ok((status, iters)) => self.finalize_solution_ws(theta, status, iters, ws),
            Err(_) => self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws),
        };
        if first.0 != OnlineStatus::NumericalError || ws.is_expired() {
            ws.g_th_eval = g;
            ws.rhs_th_eval = rhs;
            return first;
        }
        let out = match self.find_feasible_point_ws(&rhs, ws.deadline) {
            (OnlineStatus::Infeasible, _) => {
                self.finalize_solution_ws(theta, OnlineStatus::Infeasible, first.3, ws)
            }
            (OnlineStatus::Optimal, _) if warm_active.is_some() && !ws.is_expired() => {
                if let Ok((st, iters)) = self.run_active_set_qp(
                    &self.h_sym,
                    self.l_h.as_deref(),
                    self.cond_h,
                    &g,
                    &rhs,
                    None,
                    ws,
                ) {
                    self.finalize_solution_ws(theta, st, iters, ws)
                } else {
                    first
                }
            }
            _ => first,
        };
        ws.g_th_eval = g;
        ws.rhs_th_eval = rhs;
        out
    }

    /// Solve at `theta` using an authorized active-set hint (`hint`), attempting bounded direct
    /// KKT add/drop repair before falling back seamlessly to full cold [`Self::solve_at_warm`].
    pub fn solve_with_hint_into(
        &self,
        theta: &[f64],
        hint: &[usize],
        ws: &mut OnlineWorkspace,
    ) -> OnlineSolution {
        let mut feas_buf = Vec::with_capacity(self.raw.n + 4);
        let default_steps = (self.raw.n + 2).clamp(8, 12);
        if let Some((status, objective, kkt_residual, iterations)) =
            self.try_warm_active_set_noalloc(theta, hint, default_steps, &mut feas_buf, ws)
        {
            return OnlineSolution {
                status,
                z: ws.z.clone(),
                lambda: ws.lambda.clone(),
                active_set: ws.active_out.clone(),
                objective,
                kkt_residual,
                iterations,
            };
        }
        self.solve_at_warm(theta, None, ws)
    }

    /// Zero-trust fast active-set warm-start probe for strictly convex QPs.
    ///
    /// Executes up to `max_repair_steps` direct equality-KKT add/drop steps from `warm_active`
    /// so both newly deactivated and newly activated adjacent constraints resolve in 0–3 KKT
    /// solves without invoking Phase-I Simplex LP. If a primal-feasible working set is reached
    /// without immediate dual optimality, hands off to `run_active_set_qp` starting from that
    /// feasible working set (still skipping Phase-I LP).
    ///
    /// Returns `Some((OnlineStatus::Optimal, obj, kkt_res, iters))` ONLY when original-space
    /// KKT certification satisfies `kkt_res <= 1e-9`; returns `None` otherwise so callers fall
    /// back seamlessly to full cold [`Self::solve_at_warm_noalloc`].
    pub(crate) fn try_warm_active_set_noalloc(
        &self,
        theta: &[f64],
        warm_active: &[usize],
        max_repair_steps: usize,
        feas_buf: &mut Vec<usize>,
        ws: &mut OnlineWorkspace,
    ) -> Option<(OnlineStatus, f64, f64, usize)> {
        const KKT_CERT_TOL: f64 = 1e-9;
        assert_eq!(theta.len(), self.raw.p, "theta length mismatch");
        let _tier = CpuTier::active();
        if self.class != ProblemClass::StrictConvexQp
            || self.eq_reduced.is_some()
            || ws.is_expired()
            || !theta.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let (n, m, p) = (self.raw.n, self.raw.m, self.raw.p);
        ws.ensure_dims(n, m);

        let mut g_inf = 0.0f64;
        for i in 0..n {
            let v = self.raw.f[i] + eft_dot_value(&self.raw.f_th[i * p..(i + 1) * p], theta);
            if !v.is_finite() || v.abs() > MAX_SAFE_ONLINE_MAG {
                return None;
            }
            g_inf = g_inf.max(v.abs());
            ws.g_th[i] = v;
            ws.g_th_eval[i] = v;
            ws.neg_grad[i] = -v;
        }
        let mut rhs_inf = 0.0f64;
        for i in 0..m {
            let v = self.raw.b[i] + eft_dot_value(&self.raw.b_th[i * p..(i + 1) * p], theta);
            if !v.is_finite() || v.abs() > MAX_SAFE_ONLINE_MAG {
                return None;
            }
            rhs_inf = rhs_inf.max(v.abs());
            ws.rhs_th[i] = v;
            ws.rhs_th_eval[i] = v;
        }
        let p_scale = 1.0 + rhs_inf + self.a_max_norm;
        let d_scale = 1.0 + g_inf + self.h_inf;
        if !p_scale.is_finite()
            || !d_scale.is_finite()
            || p_scale > MAX_SAFE_ONLINE_MAG
            || d_scale > MAX_SAFE_ONLINE_MAG
            || !(p_scale * d_scale).is_finite()
        {
            return None;
        }
        let g_scale = 1.0 + self.h_inf + ws.g_th.iter().fold(0.0f64, |a, &v| a.max(v.abs()));

        ws.working_set.clear();
        ws.in_ws.fill(false);
        ws.locked_eq.copy_from_slice(&self.is_eq);
        ws.slab_rels.clear();
        self.init_eq_working_set(ws);
        for &r in warm_active {
            if r < m
                && !ws.in_ws[r]
                && self.is_row_independent_qr(&ws.working_set, r, &mut ws.qr_scratch)
            {
                ws.working_set.push(r);
                ws.in_ws[r] = true;
            }
        }

        let mut have_feasible_ws = false;
        let mut overshoot_after_feas = 0usize;
        let mut steps_taken = 0usize;
        feas_buf.clear();

        let (g, rhs) = (
            std::mem::take(&mut ws.g_th_eval),
            std::mem::take(&mut ws.rhs_th_eval),
        );

        let mut result: Option<(OnlineStatus, f64, f64, usize)> = None;

        for step in 0..=max_repair_steps {
            steps_taken = step;
            if ws.is_expired() {
                break;
            }
            ws.ws_copy.clear();
            ws.ws_copy.extend_from_slice(&ws.working_set);
            ws.eq_res.clear();
            for &r in &ws.ws_copy {
                ws.eq_res.push(rhs[r]);
            }
            if self
                .solve_kkt_subproblem_ws(&self.h_sym, self.l_h.as_deref(), self.cond_h, g_scale, ws)
                .is_err()
            {
                break;
            }

            ws.z.copy_from_slice(&ws.kkt_sol[..n]);
            let z_inf = ws.z.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
            if !z_inf.is_finite() {
                break;
            }

            let mut eq_ok = true;
            let mut worst_viol_rel = 0.0f64;
            let mut worst_viol_idx: Option<usize> = None;
            for i in 0..m {
                let row_s = self.row_feas_scale(i, rhs[i], &ws.z);
                let az = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z);
                let diff = az - rhs[i];
                if !row_s.is_finite() || !diff.is_finite() {
                    eq_ok = false;
                    break;
                }
                if self.is_eq[i] {
                    if diff.abs() > 1e-11 * row_s {
                        eq_ok = false;
                        break;
                    }
                } else if diff > 1e-11 * row_s {
                    let rel = diff / row_s;
                    if rel > worst_viol_rel {
                        worst_viol_rel = rel;
                        worst_viol_idx = Some(i);
                    }
                }
            }
            if !eq_ok {
                break;
            }

            let mut worst_drop_pos: Option<usize> = None;
            let mut min_force = -1e-13 * g_scale;
            for (pos, &r_idx) in ws.working_set.iter().enumerate() {
                if ws.locked_eq[r_idx] {
                    continue;
                }
                let force_i = ws.kkt_sol[n + pos] * self.a_row_norms[r_idx].max(1.0);
                if force_i < min_force {
                    min_force = force_i;
                    worst_drop_pos = Some(pos);
                }
            }

            if worst_viol_idx.is_none() {
                if worst_drop_pos.is_none() {
                    self.polish_subproblem_solution(&self.h_sym, &g, &rhs, g_scale, ws);
                    let fin = self.finalize_solution_ws(theta, OnlineStatus::Optimal, step, ws);
                    if fin.0 == OnlineStatus::Optimal && fin.2 <= KKT_CERT_TOL {
                        result = Some(fin);
                    }
                    break;
                }
                have_feasible_ws = true;
                overshoot_after_feas = 0;
                feas_buf.clear();
                feas_buf.extend_from_slice(&ws.working_set);
                if step < max_repair_steps {
                    let d_pos = worst_drop_pos.unwrap();
                    let removed = ws.working_set.remove(d_pos);
                    ws.in_ws[removed] = false;
                    continue;
                }
                break;
            }

            if have_feasible_ws {
                overshoot_after_feas += 1;
                if overshoot_after_feas >= 2 {
                    break;
                }
            }

            if step >= max_repair_steps {
                break;
            }

            let v_idx = worst_viol_idx.unwrap();
            if let Some(d_pos) = worst_drop_pos {
                let removed = ws.working_set.remove(d_pos);
                ws.in_ws[removed] = false;
                if !ws.in_ws[v_idx]
                    && self.is_row_independent_qr(&ws.working_set, v_idx, &mut ws.qr_scratch)
                {
                    ws.working_set.push(v_idx);
                    ws.in_ws[v_idx] = true;
                }
                continue;
            }

            if !ws.in_ws[v_idx]
                && self.is_row_independent_qr(&ws.working_set, v_idx, &mut ws.qr_scratch)
            {
                ws.working_set.push(v_idx);
                ws.in_ws[v_idx] = true;
                continue;
            }

            if !ws.in_ws[v_idx]
                && self
                    .solve_dependent_row_gamma(
                        &ws.working_set,
                        v_idx,
                        &mut ws.qr_scratch,
                        &mut ws.lam,
                    )
                    .is_some()
            {
                if let Some(p_i) = self.find_dependent_ws_swap(v_idx, &[1e-11, 1e-13], false, ws) {
                    let removed = ws.working_set.remove(p_i);
                    ws.in_ws[removed] = false;
                    ws.working_set.push(v_idx);
                    ws.in_ws[v_idx] = true;
                    continue;
                }
            }
            break;
        }

        if result.is_none() && have_feasible_ws && !ws.is_expired() {
            if let Ok((OnlineStatus::Optimal, iters)) = self.run_active_set_qp(
                &self.h_sym,
                self.l_h.as_deref(),
                self.cond_h,
                &g,
                &rhs,
                Some(feas_buf.as_slice()),
                ws,
            ) {
                let total_iters = steps_taken.saturating_add(iters);
                let fin = self.finalize_solution_ws(theta, OnlineStatus::Optimal, total_iters, ws);
                if fin.0 == OnlineStatus::Optimal && fin.2 <= KKT_CERT_TOL {
                    result = Some(fin);
                }
            }
        }

        ws.g_th_eval = g;
        ws.rhs_th_eval = rhs;
        result
    }

    /// Compute exact canonical KKT primal sensitivity `dz*/dtheta` (`n x p` row-major) from
    /// the optimal primal vector `z_star` and active inequality indices `active_ineq`.
    #[inline]
    pub fn compute_kkt_jacobian(
        &self,
        theta: &[f64],
        z_star: &[f64],
        active_ineq: &[usize],
        fz_out: &mut [f64],
    ) {
        crate::sensitivity::compute_online_kkt_jacobian_from_active(
            &self.raw,
            theta,
            z_star,
            active_ineq,
            fz_out,
        );
    }
}
