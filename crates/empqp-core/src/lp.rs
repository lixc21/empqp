//! Double-precision two-phase Dual Simplex linear programming engine (`DualSimplexLp`).
//!
//! # Architectural Boundary
//! Solves moderate-dimension dense linear programs `min c^T x  s.t.  A x <= b` (with optional explicit
//! coordinate box bounds) in `f64` precision using Harris two-pass ratio tests, Sherman-Morrison eta updates,
//! periodic column-equilibrated `PA = LU` refactorization (`lp_basis`), anti-stalling perturbation with
//! unperturbed polish, and certified primal/dual/Farkas output verification. Also re-exports [`crate::cheb_lp`].
//!
//! # Key Types
//! - [`DualSimplexLp`]: Reusable LP workspace supporting zero-allocation problem resets (`reset_in_place`)
//!   and incremental cutting-plane appends (`push_cut_rows`).
//! - [`LpStatus`] & [`LpCert`]: Terminal LP status (`Optimal`, `Infeasible`, `Unbounded`, `NumericalError`)
//!   and certified primal vector `x`, dual multipliers `y >= 0` (or Farkas ray), objective, and pivot count.
//! - `BasisVar`: Basis slot tag distinguishing constraint rows, box bounds, and Phase-I artificial variables.
//!
//! # Core Functions & Data Flow
//! - [`DualSimplexLp::new`], [`DualSimplexLp::with_box_bounds`], [`DualSimplexLp::reset_in_place`], &
//!   [`DualSimplexLp::push_cut_rows`]: Initialize or warm-extend an LP instance in existing memory buffers.
//! - [`DualSimplexLp::solve`] & [`solve_fixed_lp`]: Execute Phase-I dual feasibility (when needed) followed
//!   by Phase-II optimization, unperturbed basis cleanup, and primal/dual residual verification.

use std::time::Instant;

pub use crate::cheb_lp::*;
use crate::cpu::fmadd;
use crate::eft::eft_dot_value;
pub use crate::lp_stack::{StackDualSimplex64, StackLpOutcome, STACK_LP_MAX_D};

/// Terminal LP status.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    IterationLimit,
    NumericalError,
}

/// Primal and dual certificate exported by `DualSimplexLp`.
#[derive(Clone, Debug, PartialEq)]
pub struct LpCert {
    pub status: LpStatus,
    pub objective: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub basis_rows: Vec<usize>,
    pub iterations: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BasisVar {
    Real(usize),
    Art { dim: usize, sign: i8 },
}

impl BasisVar {
    #[inline]
    fn order_id(self, m_rows: usize) -> usize {
        match self {
            Self::Real(idx) => idx,
            Self::Art { dim, .. } => m_rows + dim,
        }
    }
}

/// Unified Dual Simplex solver for `min c^T x  s.t.  A x <= b`.
#[derive(Clone, Debug, Default)]
pub struct DualSimplexLp {
    pub(crate) d: usize,
    pub(crate) c: Vec<f64>,
    pub(crate) c_orig: Vec<f64>,
    pub(crate) perturbed: bool,
    pub(crate) a_rows: Vec<f64>,
    pub(crate) b_rhs: Vec<f64>,
    pub(crate) m_rows: usize,
    pub(crate) basis: Vec<BasisVar>,
    pub(crate) locked: Vec<bool>,
    pub(crate) inv_b: Vec<f64>,
    pub(crate) y_b: Vec<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) has_phase2_basis: bool,
    pub(crate) last_infeas_enter: Option<usize>,
    pub(crate) last_infeas_u: Vec<f64>,
    pub(crate) max_iters: usize,
    pub(crate) deadline: Option<Instant>,
    pub(crate) lu_buf: Vec<f64>,
    pub(crate) b_mat_buf: Vec<f64>,
    pub(crate) col_scale: Vec<f64>,
    pub(crate) inv_col_scale: Vec<f64>,
    pub(crate) perm_buf: Vec<usize>,
    pub(crate) work_rhs: Vec<f64>,
    pub(crate) work_sol: Vec<f64>,
    pub(crate) work_res: Vec<f64>,
    pub(crate) work_cand: Vec<f64>,
    pub(crate) salvage_cert: Option<LpCert>,
}

impl DualSimplexLp {
    /// Construct an empty reusable `DualSimplexLp` with zero initial heap allocations.
    #[inline]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Construct a new LP `min c^T x  s.t.  A x <= b` (`a_rows` is `m x d` row-major).
    pub fn new(d: usize, c: &[f64], a_rows: &[f64], b_rhs: &[f64]) -> Self {
        let mut lp = Self::empty();
        lp.reset_in_place(d, c, a_rows, b_rhs);
        lp
    }

    /// Reset LP problem data in place, reusing all existing heap buffers without reallocation.
    pub fn reset_in_place(&mut self, d: usize, c: &[f64], a_rows: &[f64], b_rhs: &[f64]) {
        assert_eq!(c.len(), d);
        let m_rows = b_rhs.len();
        assert_eq!(a_rows.len(), m_rows * d);
        self.d = d;
        self.c.clear();
        self.c.extend_from_slice(c);
        self.c_orig.clear();
        self.c_orig.extend_from_slice(c);
        self.perturbed = false;
        self.a_rows.clear();
        self.a_rows.extend_from_slice(a_rows);
        self.b_rhs.clear();
        self.b_rhs.extend_from_slice(b_rhs);
        self.m_rows = m_rows;
        self.basis.clear();
        self.locked.clear();
        self.col_scale.clear();
        self.inv_col_scale.clear();
        self.inv_b.resize(d * d, 0.0);
        self.y_b.resize(d, 0.0);
        self.x.resize(d, 0.0);
        self.has_phase2_basis = false;
        self.last_infeas_enter = None;
        self.last_infeas_u.clear();
        self.max_iters = 20_000.max(d.saturating_mul(1_000));
        self.deadline = None;
        self.salvage_cert = None;
    }

    /// Reset in place from `min c^T x  s.t.  A x <= b,  lb <= x <= ub`.
    pub fn reset_with_box_bounds_in_place(
        &mut self,
        d: usize,
        c: &[f64],
        a_rows: &[f64],
        b_rhs: &[f64],
        lb: &[f64],
        ub: &[f64],
    ) {
        assert_eq!(lb.len(), d);
        assert_eq!(ub.len(), d);
        self.reset_in_place(d, c, a_rows, b_rhs);
        for j in 0..d {
            for &(bound, sgn) in &[(ub[j], 1.0f64), (-lb[j], -1.0f64)] {
                if bound.is_finite() {
                    let s = self.a_rows.len();
                    self.a_rows.resize(s + d, 0.0);
                    self.a_rows[s + j] = sgn;
                    self.b_rhs.push(bound);
                    self.m_rows += 1;
                }
            }
        }
    }

    /// Construct from `min c^T x  s.t.  A x <= b,  lb <= x <= ub` (finite bounds appended as rows).
    pub fn with_box_bounds(
        d: usize,
        c: &[f64],
        a_rows: &[f64],
        b_rhs: &[f64],
        lb: &[f64],
        ub: &[f64],
    ) -> Self {
        let mut lp = Self::empty();
        lp.reset_with_box_bounds_in_place(d, c, a_rows, b_rhs, lb, ub);
        lp
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.d
    }

    /// Set optional wall-clock deadline (polled every 64 steps; returns `LpStatus::IterationLimit`).
    #[inline]
    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
    }

    /// Set a deterministic upper bound on simplex iterations per solve pass.
    #[inline]
    pub fn set_max_iters(&mut self, max_iters: usize) {
        self.max_iters = max_iters;
    }

    #[inline]
    pub(crate) fn deadline_exceeded(&self) -> bool {
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    /// Append new inequality cut rows `A_new x <= b_new` while preserving any warm Phase-II basis.
    pub fn push_cut_rows(&mut self, a_new: &[f64], b_new: &[f64]) {
        let k = b_new.len();
        assert_eq!(a_new.len(), k * self.d);
        if k == 0 {
            return;
        }
        self.a_rows.extend_from_slice(a_new);
        self.b_rhs.extend_from_slice(b_new);
        self.m_rows += k;
        if self.locked.iter().any(|&l| l) {
            self.has_phase2_basis = false;
        }
    }

    fn init_artificial_basis(&mut self) {
        let d = self.d;
        self.basis.clear();
        self.locked.clear();
        self.col_scale.resize(d, 1.0);
        self.col_scale.fill(1.0);
        self.inv_col_scale.resize(d, 1.0);
        self.inv_col_scale.fill(1.0);
        self.inv_b.resize(d * d, 0.0);
        self.inv_b.fill(0.0);
        self.y_b.resize(d, 0.0);
        self.x.resize(d, 0.0);
        self.c.copy_from_slice(&self.c_orig);
        self.perturbed = false;
        self.has_phase2_basis = false;
        for j in 0..d {
            let rhs_j = -self.c[j];
            let sign: i8 = if rhs_j < 0.0 { -1 } else { 1 };
            self.basis.push(BasisVar::Art { dim: j, sign });
            self.locked.push(false);
            self.inv_b[j * d + j] = sign as f64;
            self.y_b[j] = rhs_j.abs();
        }
    }

    #[inline]
    pub(crate) fn basis_cost(&self, bv: BasisVar, phase_i: bool) -> f64 {
        match bv {
            BasisVar::Real(r) => {
                if phase_i {
                    0.0
                } else {
                    self.b_rhs[r]
                }
            }
            BasisVar::Art { .. } => {
                if phase_i {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    fn current_obj(&self, phase_i: bool) -> f64 {
        (0..self.d).fold(0.0f64, |s, k| {
            fmadd(self.basis_cost(self.basis[k], phase_i), self.y_b[k], s)
        })
    }

    pub(crate) fn recompute_x(&mut self, phase_i: bool) {
        let d = self.d;
        self.x.fill(0.0);
        for k in 0..d {
            let ck = self.basis_cost(self.basis[k], phase_i);
            if ck == 0.0 {
                continue;
            }
            let inv_row = &self.inv_b[k * d..(k + 1) * d];
            for j in 0..d {
                self.x[j] = fmadd(inv_row[j], ck, self.x[j]);
            }
        }
    }

    #[inline]
    pub(crate) fn c_tol_scale_for(c: &[f64]) -> f64 {
        let c_inf = c.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if c_inf > 0.0 && c_inf.is_finite() {
            c_inf
        } else {
            1.0
        }
    }

    #[cold]
    #[inline(never)]
    fn row_norm_l2_scaled(row: &[f64]) -> f64 {
        let mut max_a = 0.0f64;
        for &v in row {
            let av = v.abs();
            if av.is_nan() {
                return f64::NAN;
            }
            if av > max_a {
                max_a = av;
            }
        }
        if !(max_a > 0.0 && max_a.is_finite()) {
            return if max_a == 0.0 { 0.0 } else { max_a };
        }
        let mut s = 0.0f64;
        for &v in row {
            let t = v / max_a;
            s = fmadd(t, t, s);
        }
        max_a * s.sqrt()
    }

    #[inline]
    pub(crate) fn row_norm_l2(row: &[f64]) -> f64 {
        let mut s = 0.0f64;
        for &v in row {
            s = fmadd(v, v, s);
        }
        if s > 1e-200 && s < 1e200 {
            s.sqrt()
        } else {
            Self::row_norm_l2_scaled(row)
        }
    }

    #[inline]
    pub(crate) fn row_inf_scale(row: &[f64]) -> f64 {
        let max_a = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if max_a > 0.0 && max_a.is_finite() {
            max_a
        } else {
            1.0
        }
    }

    #[inline]
    pub(crate) fn basis_col_scale_slow(&self, k: usize) -> f64 {
        match self.basis[k] {
            BasisVar::Real(r) => {
                let nrm = Self::row_norm_l2(&self.a_rows[r * self.d..(r + 1) * self.d]);
                if nrm > 0.0 && nrm.is_finite() {
                    nrm
                } else {
                    1.0
                }
            }
            BasisVar::Art { .. } => 1.0,
        }
    }

    #[inline]
    pub(crate) fn sync_basis_scales(&mut self) {
        let d = self.d;
        if self.col_scale.len() != d || self.inv_col_scale.len() != d {
            self.col_scale.resize(d, 1.0);
            self.inv_col_scale.resize(d, 1.0);
            for k in 0..d {
                let cs = self.basis_col_scale_slow(k);
                self.col_scale[k] = cs;
                self.inv_col_scale[k] = 1.0 / cs;
            }
        }
    }

    #[inline]
    pub(crate) fn basis_col_scale(&self, k: usize) -> f64 {
        if k < self.col_scale.len() {
            self.col_scale[k]
        } else {
            self.basis_col_scale_slow(k)
        }
    }

    #[inline]
    pub(crate) fn basis_inv_col_scale(&self, k: usize) -> f64 {
        if k < self.inv_col_scale.len() {
            self.inv_col_scale[k]
        } else {
            1.0 / self.basis_col_scale_slow(k)
        }
    }

    pub(crate) fn pivot_step(
        &mut self,
        leave: usize,
        enter: usize,
        u: &[f64],
        phase_i: bool,
    ) -> f64 {
        let (d, inv_piv, leave_base) = (self.d, 1.0 / u[leave], leave * self.d);
        let c_tol_scale = Self::c_tol_scale_for(&self.c);
        for j in 0..d {
            self.inv_b[leave_base + j] *= inv_piv;
        }
        let step = (self.y_b[leave] * inv_piv).max(0.0);
        for r in 0..d {
            if r == leave || u[r] == 0.0 {
                continue;
            }
            let (ur, r_base) = (u[r], r * d);
            for j in 0..d {
                let lval = self.inv_b[leave_base + j];
                self.inv_b[r_base + j] = fmadd(-ur, lval, self.inv_b[r_base + j]);
            }
            self.y_b[r] = fmadd(-ur, step, self.y_b[r]);
            let y_clamp = 1e-11 * c_tol_scale * self.basis_inv_col_scale(r);
            if self.y_b[r] < 0.0 && self.y_b[r] > -y_clamp {
                self.y_b[r] = 0.0;
            }
        }
        self.y_b[leave] = step;
        self.basis[leave] = BasisVar::Real(enter);
        let enter_nrm = Self::row_norm_l2(&self.a_rows[enter * d..(enter + 1) * d]);
        let (cs, inv_n) = if enter_nrm > 0.0 && enter_nrm.is_finite() {
            let inv = 1.0 / enter_nrm;
            if inv.is_finite() {
                (enter_nrm, inv)
            } else {
                (1.0, 1.0)
            }
        } else {
            (1.0, 1.0)
        };
        if leave < self.col_scale.len() {
            self.col_scale[leave] = cs;
        }
        if leave < self.inv_col_scale.len() {
            self.inv_col_scale[leave] = inv_n;
        }
        self.recompute_x(phase_i);
        step
    }

    fn has_any_dual_violation(&self, is_basic: &[bool], phase_i: bool, tol_rc: f64) -> bool {
        let (d, m) = (self.d, self.m_rows);
        let fast_factor = ((d + 4) as f64) * 1.15e-16;
        for i in 0..m {
            if is_basic[i] {
                continue;
            }
            let row = &self.a_rows[i * d..(i + 1) * d];
            let (mut ax, mut ax_abs, mut row_inf) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..d {
                let rj = row[j];
                let rj_abs = rj.abs();
                row_inf = row_inf.max(rj_abs);
                ax = fmadd(rj, self.x[j], ax);
                ax_abs = fmadd(rj_abs, self.x[j].abs(), ax_abs);
            }
            let row_scale = if row_inf > 0.0 && row_inf.is_finite() {
                row_inf
            } else {
                1.0
            };
            let cost = if phase_i { 0.0 } else { self.b_rhs[i] };
            let tol_row = tol_rc * row_scale + 1e-13 * (cost.abs() + ax_abs);
            if cost - ax < -(tol_row - fast_factor * ax_abs)
                && cost - eft_dot_value(row, &self.x) < -tol_row
            {
                return true;
            }
        }
        false
    }

    fn run_simplex(
        &mut self,
        phase_i: bool,
        allow_pert: bool,
        strict_ratio: bool,
        total_iters: &mut usize,
    ) -> Result<LpStatus, String> {
        let (d, m) = (self.d, self.m_rows);
        let refact_period = (2 * d).clamp(16, 48);
        let (tol_rc, tol_piv) = (1e-10, 1e-11);
        let fast_factor = ((d + 4) as f64) * 1.15e-16;

        let mut is_basic = vec![false; m];
        for &bv in &self.basis {
            if let BasisVar::Real(r) = bv {
                if r < m {
                    is_basic[r] = true;
                }
            }
        }

        self.sync_basis_scales();
        let mut u = vec![0.0f64; d];
        let (mut pivots_since_refact, mut stall_count, mut pert_level) = (0usize, 0usize, 0u8);
        let mut refact_retried = false;
        let mut skipped_enter = vec![false; m];
        let (mut guard_steps, max_guard) = (0usize, self.max_iters.saturating_mul(2).max(256));
        self.last_infeas_enter = None;
        self.last_infeas_u.clear();
        if phase_i || self.x.len() != d || !self.x.iter().all(|v| v.is_finite()) {
            self.recompute_x(phase_i);
        }
        let mut best_obj = self.current_obj(phase_i);

        loop {
            if (guard_steps & 63) == 0 && self.deadline_exceeded() {
                return Ok(LpStatus::IterationLimit);
            }
            if *total_iters >= self.max_iters || guard_steps >= max_guard {
                return Err("LP iteration limit".to_string());
            }
            guard_steps += 1;

            if !phase_i && allow_pert && stall_count >= 24 && pert_level < 5 {
                let eps = match pert_level {
                    0 => 1e-7,
                    1 => 1e-5,
                    2 => 1e-3,
                    3 => 3e-4,
                    _ => 3e-3,
                };
                if self.apply_rhs_perturbation(eps).is_ok() {
                    pert_level += 1;
                    stall_count = 0;
                    pivots_since_refact = 0;
                    skipped_enter.fill(false);
                    best_obj = self.current_obj(false);
                }
            }
            let use_bland = if allow_pert {
                pert_level >= 5
                    || stall_count >= 256
                    || (stall_count >= 16 && ((stall_count - 16) % 128) < 96)
            } else {
                stall_count >= 16
            };
            let active_c_scale = Self::c_tol_scale_for(&self.c);
            let eff_harris_base = if self.perturbed || strict_ratio {
                0.0
            } else {
                1e-10 * active_c_scale
            };

            let mut enter_opt: Option<(usize, f64)> = None;
            for i in 0..m {
                if is_basic[i] || skipped_enter[i] {
                    continue;
                }
                let row = &self.a_rows[i * d..(i + 1) * d];
                let (mut ax_fast, mut ax_abs, mut row_inf) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..d {
                    let (rj, xj) = (row[j], self.x[j]);
                    let rj_abs = rj.abs();
                    row_inf = row_inf.max(rj_abs);
                    ax_fast = fmadd(rj, xj, ax_fast);
                    ax_abs = fmadd(rj_abs, xj.abs(), ax_abs);
                }
                let row_scale = if row_inf > 0.0 && row_inf.is_finite() {
                    row_inf
                } else {
                    1.0
                };
                let cost = if phase_i { 0.0 } else { self.b_rhs[i] };
                let tol_row = tol_rc * row_scale + 1e-13 * (cost.abs() + ax_abs);
                let fast_guard = fast_factor * ax_abs;
                let rc_fast = cost - ax_fast;
                if rc_fast >= -(tol_row - fast_guard) {
                    continue;
                }
                if !use_bland
                    && enter_opt.is_some_and(|(_, best_rc)| {
                        rc_fast > best_rc + fast_guard + 1e-14 * (row_scale + best_rc.abs())
                    })
                {
                    continue;
                }
                let rc = cost - eft_dot_value(row, &self.x);
                if rc < -tol_row {
                    if use_bland {
                        enter_opt = Some((i, rc));
                        break;
                    }
                    if enter_opt.is_none_or(|(_, best)| rc < best) {
                        enter_opt = Some((i, rc));
                    }
                }
            }

            let Some((enter, rc_enter)) = enter_opt else {
                let any_skipped = skipped_enter.iter().any(|&s| s);
                if pivots_since_refact > 0 {
                    self.refactorize_basis(phase_i)?;
                    pivots_since_refact = 0;
                    skipped_enter.fill(false);
                    if self.has_any_dual_violation(&is_basic, phase_i, tol_rc) {
                        continue;
                    }
                } else if any_skipped && self.has_any_dual_violation(&is_basic, phase_i, tol_rc) {
                    if !phase_i && allow_pert && pert_level < 3 {
                        let eps = match pert_level {
                            0 => 1e-7,
                            1 => 1e-5,
                            _ => 1e-3,
                        };
                        if self.apply_rhs_perturbation(eps).is_ok() {
                            pert_level += 1;
                            stall_count = 0;
                            pivots_since_refact = 0;
                            skipped_enter.fill(false);
                            best_obj = self.current_obj(false);
                            continue;
                        }
                    }
                    if !phase_i && !self.has_any_dual_violation(&is_basic, false, 1e-7) {
                        return Ok(LpStatus::Optimal);
                    }
                    return Err(
                        "skipped violated entering column cannot form non-singular basis"
                            .to_string(),
                    );
                }
                return Ok(LpStatus::Optimal);
            };

            let a_enter = &self.a_rows[enter * d..(enter + 1) * d];
            let mut u_max = 0.0f64;
            let mut u_eq_max = 0.0f64;
            let mut u_eq_abs_max = 0.0f64;
            for k in 0..d {
                let cs = self.col_scale[k];
                let mut s = 0.0;
                let mut s_abs = 0.0;
                let inv_row = &self.inv_b[k * d..(k + 1) * d];
                for j in 0..d {
                    let (ij, aj) = (inv_row[j], a_enter[j]);
                    s = fmadd(ij, aj, s);
                    s_abs = fmadd(ij.abs(), aj.abs(), s_abs);
                }
                u[k] = s;
                if phase_i || !self.locked[k] {
                    u_max = u_max.max(s.abs());
                    u_eq_max = u_eq_max.max(s.abs() * cs);
                    u_eq_abs_max = u_eq_abs_max.max(s_abs * cs);
                }
            }

            let piv_rel = if strict_ratio { 1e-12 } else { tol_piv };
            let piv_floor_eq = (piv_rel * u_eq_max.max(u_eq_abs_max)).max(1e-300);
            let ratio_scale = active_c_scale / u_eq_max.max(piv_floor_eq);
            let mut leave_opt: Option<usize> = None;
            if use_bland {
                let mut min_ratio = f64::INFINITY;
                for k in 0..d {
                    let u_eq_k = u[k] * self.col_scale[k];
                    if (!phase_i && self.locked[k]) || u_eq_k <= piv_floor_eq {
                        continue;
                    }
                    let r = self.y_b[k].max(0.0) / u[k];
                    if let Some(prev) = leave_opt {
                        let tie_tol = 1e-12 * (ratio_scale + min_ratio.abs());
                        if r < min_ratio - tie_tol {
                            min_ratio = r;
                            leave_opt = Some(k);
                        } else if (r - min_ratio).abs() <= tie_tol {
                            let cur_art = phase_i
                                && matches!(self.basis[k], BasisVar::Art { .. })
                                && u_eq_k >= 1e-4 * u_eq_max;
                            let prev_art = phase_i
                                && matches!(self.basis[prev], BasisVar::Art { .. })
                                && u[prev] * self.col_scale[prev] >= 1e-4 * u_eq_max;
                            if if cur_art != prev_art {
                                cur_art
                            } else {
                                self.basis[k].order_id(m) < self.basis[prev].order_id(m)
                            } {
                                leave_opt = Some(k);
                            }
                        }
                    } else {
                        min_ratio = r;
                        leave_opt = Some(k);
                    }
                }
            } else {
                let mut alpha_max = f64::INFINITY;
                for k in 0..d {
                    let u_eq_k = u[k] * self.col_scale[k];
                    if (!phase_i && self.locked[k]) || u_eq_k <= piv_floor_eq {
                        continue;
                    }
                    let eff_harris_k = eff_harris_base * self.inv_col_scale[k];
                    alpha_max = alpha_max.min((self.y_b[k].max(0.0) + eff_harris_k) / u[k]);
                }
                if alpha_max.is_finite() {
                    let pass2_bound = alpha_max + 1e-14 * (ratio_scale + alpha_max.abs());
                    let (mut best_u_eq, mut best_is_art) = (0.0f64, false);
                    for k in 0..d {
                        let u_eq_k = u[k] * self.col_scale[k];
                        if (!phase_i && self.locked[k]) || u_eq_k <= piv_floor_eq {
                            continue;
                        }
                        let r = self.y_b[k].max(0.0) / u[k];
                        if r <= pass2_bound {
                            let cur_art = phase_i
                                && matches!(self.basis[k], BasisVar::Art { .. })
                                && u_eq_k >= 1e-4 * u_eq_max
                                && r <= 1e-12 * ratio_scale;
                            if if cur_art != best_is_art {
                                cur_art
                            } else {
                                u_eq_k > best_u_eq
                            } {
                                best_u_eq = u_eq_k;
                                best_is_art = cur_art;
                                leave_opt = Some(k);
                            }
                        }
                    }
                }
            }

            let Some(leave) = leave_opt else {
                if !refact_retried && pivots_since_refact > 0 {
                    self.refactorize_basis(phase_i)?;
                    pivots_since_refact = 0;
                    refact_retried = true;
                    continue;
                }
                if phase_i {
                    let art_sum: f64 = self
                        .basis
                        .iter()
                        .enumerate()
                        .filter_map(|(k, bv)| {
                            matches!(bv, BasisVar::Art { .. }).then_some(self.y_b[k].max(0.0))
                        })
                        .sum();
                    let c_scale = Self::c_tol_scale_for(&self.c);
                    if art_sum <= 1e-9 * c_scale {
                        return Ok(LpStatus::Optimal);
                    }
                    return Err("Phase-I unexpectedly unbounded".to_string());
                }
                self.last_infeas_enter = Some(enter);
                self.last_infeas_u.clear();
                self.last_infeas_u.extend_from_slice(&u);
                return Ok(LpStatus::Infeasible);
            };

            let enter_scale = Self::row_inf_scale(a_enter);
            let tiny_rc = rc_enter.abs()
                < 1e-7
                    * (enter_scale
                        + if phase_i {
                            0.0
                        } else {
                            self.b_rhs[enter].abs()
                        });
            if (u[leave] < 1e-7 * u_max || tiny_rc) && pivots_since_refact > 0 && !refact_retried {
                self.refactorize_basis(phase_i)?;
                pivots_since_refact = 0;
                refact_retried = true;
                continue;
            }
            refact_retried = false;

            let (old_bv, piv_val) = (self.basis[leave], u[leave]);
            let _step = self.pivot_step(leave, enter, &u, phase_i);
            let bad_y = self.y_b.iter().enumerate().any(|(k, &v)| {
                !v.is_finite() || v < -1e-10 * active_c_scale * self.basis_inv_col_scale(k)
            });
            if pivots_since_refact + 1 >= refact_period || piv_val.abs() < 1e-5 * u_max || bad_y {
                if self.refactorize_basis(phase_i).is_err() {
                    self.basis[leave] = old_bv;
                    self.refactorize_basis(phase_i)?;
                    pivots_since_refact = 0;
                    skipped_enter[enter] = true;
                    continue;
                }
                pivots_since_refact = 0;
            } else {
                pivots_since_refact += 1;
            }

            if let BasisVar::Real(old_r) = old_bv {
                if old_r < m {
                    is_basic[old_r] = false;
                }
            }
            is_basic[enter] = true;
            skipped_enter.fill(false);
            *total_iters += 1;

            let cur_obj = self.current_obj(phase_i);
            let obj_eps = if self.perturbed { 1e-14 } else { 1e-11 };
            let obj_floor = active_c_scale;
            if cur_obj < best_obj - obj_eps * (obj_floor + best_obj.abs()) {
                best_obj = cur_obj;
                stall_count = 0;
            } else {
                stall_count += 1;
            }
        }
    }

    fn empty_cert(&self, status: LpStatus, objective: f64, iterations: usize) -> LpCert {
        LpCert {
            status,
            objective,
            x: vec![0.0; self.d],
            y: vec![0.0; self.m_rows],
            basis_rows: Vec::new(),
            iterations,
        }
    }

    fn unperturb_basis(&mut self) -> Result<(), LpStatus> {
        if self.perturbed {
            self.c.copy_from_slice(&self.c_orig);
            self.perturbed = false;
            if self.refactorize_basis(false).is_err() {
                self.has_phase2_basis = false;
                return Err(LpStatus::NumericalError);
            }
        }
        Ok(())
    }

    fn ensure_dual_nonneg(
        &mut self,
        total_iters: &mut usize,
        c_scale: f64,
    ) -> Result<(), LpStatus> {
        if self
            .y_b
            .iter()
            .enumerate()
            .any(|(k, &v)| !v.is_finite() || v < -1e-11 * c_scale * self.basis_inv_col_scale(k))
            && !self.dual_feas_cleanup(total_iters)
        {
            return Err(if self.deadline_exceeded() {
                LpStatus::IterationLimit
            } else {
                LpStatus::NumericalError
            });
        }
        if self
            .y_b
            .iter()
            .enumerate()
            .any(|(k, &v)| !v.is_finite() || v < -1e-9 * c_scale * self.basis_inv_col_scale(k))
        {
            return Err(LpStatus::NumericalError);
        }
        Ok(())
    }

    fn verify_and_polish_optimal(
        &mut self,
        total_iters: &mut usize,
        c_scale: f64,
    ) -> Result<(), LpStatus> {
        let (d, m) = (self.d, self.m_rows);
        self.unperturb_basis()?;
        let had_neg_y =
            self.y_b.iter().enumerate().any(|(k, &v)| {
                !v.is_finite() || v < -1e-11 * c_scale * self.basis_inv_col_scale(k)
            });
        self.ensure_dual_nonneg(total_iters, c_scale)?;
        if had_neg_y {
            let fast_factor = ((d + 4) as f64) * 1.15e-16;
            let needs_polish = (0..m).any(|i| {
                let row = &self.a_rows[i * d..(i + 1) * d];
                let (mut ax, mut ax_abs, mut row_inf) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..d {
                    let rj = row[j];
                    let rj_abs = rj.abs();
                    row_inf = row_inf.max(rj_abs);
                    ax = fmadd(rj, self.x[j], ax);
                    ax_abs = fmadd(rj_abs, self.x[j].abs(), ax_abs);
                }
                let row_scale = if row_inf > 0.0 && row_inf.is_finite() {
                    row_inf
                } else {
                    1.0
                };
                let tol = 1e-9 * row_scale + 1e-12 * (self.b_rhs[i].abs() + ax_abs);
                self.b_rhs[i] - ax < -(tol - fast_factor * ax_abs)
                    && self.b_rhs[i] - eft_dot_value(row, &self.x) < -tol
            });
            if needs_polish {
                let pr = self.run_simplex(false, true, false, total_iters);
                if matches!(pr, Ok(LpStatus::IterationLimit)) {
                    return Err(LpStatus::IterationLimit);
                }
                self.unperturb_basis()?;
                if !matches!(pr, Ok(LpStatus::Optimal)) {
                    return Err(LpStatus::NumericalError);
                }
                self.ensure_dual_nonneg(total_iters, c_scale)?;
            }
        }
        Ok(())
    }

    fn capture_salvage_cert(&mut self, total_iters: usize, c_scale: f64) {
        if self.salvage_cert.is_some() || self.basis.len() != self.d {
            return;
        }
        if self.perturbed {
            self.c.copy_from_slice(&self.c_orig);
            self.perturbed = false;
            if self.refactorize_basis(false).is_err() {
                return;
            }
        }
        if self.x.len() != self.d
            || !self.x.iter().all(|v| v.is_finite())
            || self.y_b.len() != self.d
            || !self
                .y_b
                .iter()
                .enumerate()
                .all(|(k, &v)| v.is_finite() && v >= -1e-6 * c_scale * self.basis_inv_col_scale(k))
        {
            return;
        }
        let art_ok = self.basis.iter().enumerate().all(|(k, bv)| match bv {
            BasisVar::Real(_) => true,
            BasisVar::Art { .. } => self.y_b[k].abs() <= 1e-7 * c_scale,
        });
        if art_ok {
            self.salvage_cert = Some(self.build_optimal_cert(total_iters));
        }
    }

    fn capture_better_salvage_cert(&mut self, total_iters: usize, c_scale: f64) {
        let prev_salv = self.salvage_cert.take();
        self.capture_salvage_cert(total_iters, c_scale);
        if let Some(prev) = prev_salv {
            match &self.salvage_cert {
                Some(curr)
                    if curr.objective.is_finite()
                        && (!prev.objective.is_finite() || curr.objective > prev.objective) => {}
                _ => self.salvage_cert = Some(prev),
            }
        }
    }

    fn strict_cold_retry(&mut self, total_iters: &mut usize, c_scale: f64) -> LpCert {
        if self.deadline_exceeded() {
            self.c.copy_from_slice(&self.c_orig);
            self.perturbed = false;
            self.has_phase2_basis = false;
            return self.empty_cert(LpStatus::IterationLimit, f64::NAN, *total_iters);
        }
        self.capture_salvage_cert(*total_iters, c_scale);
        self.c.copy_from_slice(&self.c_orig);
        self.perturbed = false;
        self.has_phase2_basis = false;
        self.init_artificial_basis();
        let mut retry_iters = 0usize;
        let p1 = self.run_simplex(true, false, true, &mut retry_iters);
        *total_iters += retry_iters;
        match p1 {
            Ok(LpStatus::Optimal) => {}
            Ok(LpStatus::IterationLimit) => {
                return self.empty_cert(LpStatus::IterationLimit, f64::NAN, *total_iters)
            }
            Err(ref msg) if msg == "LP iteration limit" => {
                return self.empty_cert(LpStatus::IterationLimit, f64::NAN, *total_iters)
            }
            _ => return self.empty_cert(LpStatus::NumericalError, f64::NAN, *total_iters),
        }
        if self.drive_out_artificials().is_err() {
            return self.empty_cert(LpStatus::NumericalError, f64::NAN, *total_iters);
        }
        let mut p2_iters = 0usize;
        let r3 = self.run_simplex(false, false, true, &mut p2_iters);
        *total_iters += p2_iters;
        match r3 {
            Ok(LpStatus::Optimal)
                if self.y_b.iter().enumerate().all(|(k, &v)| {
                    v.is_finite() && v >= -1e-9 * c_scale * self.basis_inv_col_scale(k)
                }) =>
            {
                for v in &mut self.y_b {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
                self.has_phase2_basis = true;
                self.build_optimal_cert(*total_iters)
            }
            Ok(LpStatus::Infeasible) => LpCert {
                status: LpStatus::Infeasible,
                objective: f64::INFINITY,
                x: self.x.clone(),
                y: self.extract_farkas_ray(),
                basis_rows: Vec::new(),
                iterations: *total_iters,
            },
            Ok(LpStatus::IterationLimit) => {
                self.strict_cold_retry_perturbed_phase2(total_iters, c_scale)
            }
            Err(ref msg) if msg == "LP iteration limit" => {
                self.strict_cold_retry_perturbed_phase2(total_iters, c_scale)
            }
            _ => {
                self.capture_better_salvage_cert(*total_iters, c_scale);
                self.empty_cert(LpStatus::NumericalError, f64::NAN, *total_iters)
            }
        }
    }

    fn strict_cold_retry_perturbed_phase2(
        &mut self,
        total_iters: &mut usize,
        c_scale: f64,
    ) -> LpCert {
        if !self.deadline_exceeded() {
            self.capture_better_salvage_cert(*total_iters, c_scale);
            let mut p2_pert_iters = 0usize;
            let r4 = self.run_simplex(false, true, false, &mut p2_pert_iters);
            *total_iters += p2_pert_iters;
            match r4 {
                Ok(LpStatus::Optimal) => {
                    if self.verify_and_polish_optimal(total_iters, c_scale).is_ok() {
                        for v in &mut self.y_b {
                            if *v < 0.0 {
                                *v = 0.0;
                            }
                        }
                        self.has_phase2_basis = true;
                        return self.build_optimal_cert(*total_iters);
                    }
                    self.capture_better_salvage_cert(*total_iters, c_scale);
                    self.c.copy_from_slice(&self.c_orig);
                    self.perturbed = false;
                    self.has_phase2_basis = false;
                }
                Ok(LpStatus::Infeasible) => {
                    self.c.copy_from_slice(&self.c_orig);
                    self.perturbed = false;
                    let y_farkas = self.extract_farkas_ray();
                    self.has_phase2_basis = false;
                    return LpCert {
                        status: LpStatus::Infeasible,
                        objective: f64::INFINITY,
                        x: self.x.clone(),
                        y: y_farkas,
                        basis_rows: Vec::new(),
                        iterations: *total_iters,
                    };
                }
                _ => {
                    if !self.deadline_exceeded() {
                        self.capture_better_salvage_cert(*total_iters, c_scale);
                    }
                    self.c.copy_from_slice(&self.c_orig);
                    self.perturbed = false;
                    self.has_phase2_basis = false;
                }
            }
        }
        self.empty_cert(LpStatus::IterationLimit, f64::NAN, *total_iters)
    }

    /// Solve the LP (reusing the warm Phase-II basis if already initialized and valid).
    pub fn solve(&mut self) -> LpCert {
        let (d, m) = (self.d, self.m_rows);
        if self.deadline_exceeded() {
            return self.empty_cert(LpStatus::IterationLimit, f64::NAN, 0);
        }
        if d == 0 {
            let feas = self.b_rhs.iter().all(|&b| b >= -1e-12);
            return LpCert {
                status: if feas {
                    LpStatus::Optimal
                } else {
                    LpStatus::Infeasible
                },
                objective: 0.0,
                x: Vec::new(),
                y: vec![0.0; m],
                basis_rows: Vec::new(),
                iterations: 0,
            };
        }
        if m == 0 {
            let zc = self.c.iter().all(|&v| v == 0.0);
            return LpCert {
                status: if zc {
                    LpStatus::Optimal
                } else {
                    LpStatus::Unbounded
                },
                objective: if zc { 0.0 } else { f64::NEG_INFINITY },
                x: vec![0.0; d],
                y: Vec::new(),
                basis_rows: Vec::new(),
                iterations: 0,
            };
        }

        let mut total_iters = 0usize;
        let c_scale = Self::c_tol_scale_for(&self.c_orig);

        if !self.has_phase2_basis {
            self.init_artificial_basis();
            match self.run_simplex(true, false, false, &mut total_iters) {
                Ok(LpStatus::Optimal) => {}
                Ok(LpStatus::IterationLimit) => {
                    return self.empty_cert(LpStatus::IterationLimit, f64::NAN, total_iters)
                }
                Err(ref msg) if msg == "LP iteration limit" => {
                    return self.empty_cert(LpStatus::IterationLimit, f64::NAN, total_iters)
                }
                _ => return self.empty_cert(LpStatus::NumericalError, f64::NAN, total_iters),
            }
            let art_sum: f64 = self
                .basis
                .iter()
                .enumerate()
                .filter_map(|(k, bv)| matches!(bv, BasisVar::Art { .. }).then_some(self.y_b[k]))
                .sum();
            if art_sum > 1e-8 * c_scale {
                let (status, obj) = match self.check_primal_feasible_box() {
                    Some(true) => (LpStatus::Unbounded, f64::NEG_INFINITY),
                    Some(false) => (LpStatus::Infeasible, f64::INFINITY),
                    None => (
                        if self.deadline_exceeded() {
                            LpStatus::IterationLimit
                        } else {
                            LpStatus::NumericalError
                        },
                        f64::NAN,
                    ),
                };
                return LpCert {
                    status,
                    objective: obj,
                    x: self.x.clone(),
                    y: vec![0.0; m],
                    basis_rows: Vec::new(),
                    iterations: total_iters,
                };
            }
            if self.drive_out_artificials().is_err() {
                return self.empty_cert(LpStatus::NumericalError, f64::NAN, total_iters);
            }
            self.has_phase2_basis = true;
        } else if self.x.len() != self.d || !self.x.iter().all(|v| v.is_finite()) {
            self.recompute_x(false);
        }

        match self.run_simplex(false, true, false, &mut total_iters) {
            Ok(LpStatus::Optimal) => {
                match self.verify_and_polish_optimal(&mut total_iters, c_scale) {
                    Ok(()) => {
                        for v in &mut self.y_b {
                            if *v < 0.0 {
                                *v = 0.0;
                            }
                        }
                        self.has_phase2_basis = true;
                        self.build_optimal_cert(total_iters)
                    }
                    Err(LpStatus::IterationLimit) => {
                        self.c.copy_from_slice(&self.c_orig);
                        self.perturbed = false;
                        self.has_phase2_basis = false;
                        self.empty_cert(LpStatus::IterationLimit, f64::NAN, total_iters)
                    }
                    Err(_) => self.strict_cold_retry(&mut total_iters, c_scale),
                }
            }
            Ok(LpStatus::Infeasible) => {
                self.c.copy_from_slice(&self.c_orig);
                self.perturbed = false;
                let y_farkas = self.extract_farkas_ray();
                self.has_phase2_basis = false;
                LpCert {
                    status: LpStatus::Infeasible,
                    objective: f64::INFINITY,
                    x: self.x.clone(),
                    y: y_farkas,
                    basis_rows: Vec::new(),
                    iterations: total_iters,
                }
            }
            Ok(LpStatus::IterationLimit) => {
                if !self.deadline_exceeded() {
                    return self.strict_cold_retry(&mut total_iters, c_scale);
                }
                self.c.copy_from_slice(&self.c_orig);
                self.perturbed = false;
                self.has_phase2_basis = false;
                self.empty_cert(LpStatus::IterationLimit, f64::NAN, total_iters)
            }
            _ => self.strict_cold_retry(&mut total_iters, c_scale),
        }
    }

    /// Re-optimize `min c_new^T x  s.t.  A x <= b` for a new objective vector `c_new` on the
    /// existing constraint tableau, warm-starting from the current Phase-II basis when valid and
    /// transparently falling back to a cold Phase-I solve if bounded dual restoration fails.
    pub fn reoptimize_objective(&mut self, c_new: &[f64]) -> LpCert {
        assert_eq!(c_new.len(), self.d);
        self.c.clear();
        self.c.extend_from_slice(c_new);
        self.c_orig.clear();
        self.c_orig.extend_from_slice(c_new);
        self.perturbed = false;
        self.salvage_cert = None;

        let d = self.d;
        let mut warm_iters = 0usize;
        let can_warm = self.has_phase2_basis
            && d > 0
            && self.m_rows > 0
            && self.basis.len() == d
            && self.locked.len() == d
            && self.inv_b.len() == d * d
            && self.y_b.len() == d
            && self.x.len() == d
            && !self.locked.iter().any(|&l| l)
            && self
                .basis
                .iter()
                .all(|bv| matches!(bv, BasisVar::Real(r) if *r < self.m_rows))
            && self.x.iter().all(|v| v.is_finite())
            && self.c_orig.iter().all(|v| v.is_finite());

        if can_warm {
            self.sync_basis_scales();
            let c_tol_scale = Self::c_tol_scale_for(&self.c_orig);
            for k in 0..d {
                let inv_row = &self.inv_b[k * d..(k + 1) * d];
                let mut s = 0.0f64;
                for j in 0..d {
                    s = fmadd(inv_row[j], c_new[j], s);
                }
                self.y_b[k] = -s;
            }
            let mut need_refact = self.y_b.iter().any(|&v| !v.is_finite());
            if !need_refact {
                let res_tol = 1e-12 * c_tol_scale;
                let round_fac = ((d + 2) as f64) * f64::EPSILON;
                for i in 0..d {
                    let mut res_i = c_new[i];
                    let mut abs_sum = c_new[i].abs();
                    for (k, &bv) in self.basis.iter().enumerate() {
                        if let BasisVar::Real(r) = bv {
                            let a_ik = self.a_rows[r * d + i];
                            let y_k = self.y_b[k];
                            res_i = fmadd(a_ik, y_k, res_i);
                            abs_sum += (a_ik * y_k).abs();
                        }
                    }
                    if !res_i.is_finite()
                        || !abs_sum.is_finite()
                        || res_i.abs() + round_fac * abs_sum > res_tol
                    {
                        need_refact = true;
                        break;
                    }
                }
            }
            if need_refact && self.refactorize_basis(false).is_err() {
                self.has_phase2_basis = false;
            }
            if self.has_phase2_basis {
                if self.y_b.iter().any(|&v| !v.is_finite()) {
                    self.has_phase2_basis = false;
                } else if self
                    .y_b
                    .iter()
                    .enumerate()
                    .any(|(k, &v)| v < -1e-11 * c_tol_scale * self.basis_inv_col_scale(k))
                {
                    let max_steps = (8 * d).max(64);
                    if !self.dual_feas_cleanup_bounded(&mut warm_iters, max_steps) {
                        self.has_phase2_basis = false;
                    }
                } else {
                    for v in &mut self.y_b {
                        if *v < 0.0 {
                            *v = 0.0;
                        }
                    }
                }
            }
        } else {
            self.has_phase2_basis = false;
        }

        let mut cert = self.solve();
        cert.iterations = cert.iterations.saturating_add(warm_iters);
        cert
    }

    pub(crate) fn build_optimal_cert(&self, total_iters: usize) -> LpCert {
        let (d, m) = (self.d, self.m_rows);
        let (mut y, mut basis_rows) = (vec![0.0f64; m], Vec::with_capacity(d));
        for (k, &bv) in self.basis.iter().enumerate() {
            if let BasisVar::Real(r) = bv {
                if r < m {
                    y[r] = self.y_b[k].max(0.0);
                    basis_rows.push(r);
                }
            }
        }
        let obj = (0..d).fold(0.0f64, |s, j| fmadd(self.c_orig[j], self.x[j], s));
        LpCert {
            status: LpStatus::Optimal,
            objective: obj,
            x: self.x.clone(),
            y,
            basis_rows,
            iterations: total_iters,
        }
    }
}

/// Fixed-parameter LP solve helper: `min c^T z  s.t.  A_ineq z <= b_ineq,  A_eq z = b_eq`.
pub fn solve_fixed_lp(
    n: usize,
    m: usize,
    c: &[f64],
    a: &[f64],
    rhs: &[f64],
    eq_indices: &[u32],
) -> (LpStatus, Vec<f64>, Vec<f64>, f64, usize) {
    solve_fixed_lp_with_deadline(n, m, c, a, rhs, eq_indices, None)
}

/// Fixed-parameter LP solve helper with an optional wall-clock `deadline`.
pub fn solve_fixed_lp_with_deadline(
    n: usize,
    m: usize,
    c: &[f64],
    a: &[f64],
    rhs: &[f64],
    eq_indices: &[u32],
    deadline: Option<Instant>,
) -> (LpStatus, Vec<f64>, Vec<f64>, f64, usize) {
    assert_eq!(c.len(), n);
    assert_eq!(a.len(), m * n);
    assert_eq!(rhs.len(), m);
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return (
            LpStatus::IterationLimit,
            vec![0.0f64; n],
            vec![0.0f64; m],
            f64::NAN,
            0,
        );
    }
    let mut is_eq = vec![false; m];
    for &idx in eq_indices {
        is_eq[idx as usize] = true;
    }
    let total_rows = m + eq_indices.len();
    let (mut lp_a, mut lp_b, mut eq_map) = (
        Vec::with_capacity(total_rows * n),
        Vec::with_capacity(total_rows),
        Vec::with_capacity(eq_indices.len()),
    );
    lp_a.extend_from_slice(a);
    lp_b.extend_from_slice(rhs);
    for (i, &flag) in is_eq.iter().enumerate() {
        if flag {
            let neg_idx = lp_b.len();
            for &v in &a[i * n..(i + 1) * n] {
                lp_a.push(-v);
            }
            lp_b.push(-rhs[i]);
            eq_map.push((i, neg_idx));
        }
    }
    let mut lp = DualSimplexLp::new(n, c, &lp_a, &lp_b);
    lp.set_deadline(deadline);
    let cert = lp.solve();
    let mut lambda = vec![0.0f64; m];
    if cert.status == LpStatus::Optimal {
        lambda.copy_from_slice(&cert.y[..m]);
        for (orig_i, neg_idx) in eq_map {
            lambda[orig_i] = cert.y[orig_i] - cert.y[neg_idx];
        }
    }
    (cert.status, cert.x, lambda, cert.objective, cert.iterations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reoptimize_objective_micro_scale_1e13_and_preserve_x() {
        // 1. 1D micro-scale objective reversal: min -x s.t. x <= 1, -x <= 1, then min 1e-13 * x.
        let a = [1.0, -1.0];
        let b = [1.0, 1.0];
        let mut lp = DualSimplexLp::new(1, &[-1.0], &a, &b);
        let c0 = lp.solve();
        assert_eq!(c0.status, LpStatus::Optimal);
        assert!((c0.x[0] - 1.0).abs() <= 1e-14);
        assert!((c0.objective - (-1.0)).abs() <= 1e-14);

        let c1 = lp.reoptimize_objective(&[1e-13]);
        assert_eq!(c1.status, LpStatus::Optimal);
        assert!(
            (c1.x[0] - (-1.0)).abs() <= 1e-14,
            "expected x=[-1.0], got {:?}",
            c1.x
        );
        assert!(
            (c1.objective - (-1e-13)).abs() <= 1e-26,
            "expected obj=-1e-13, got {:e}",
            c1.objective
        );
        assert!(c1.y[0].abs() <= 1e-26, "expected y[0]=0, got {:e}", c1.y[0]);
        assert!(
            (c1.y[1] - 1e-13).abs() <= 1e-26,
            "expected y[1]=1e-13, got {:e}",
            c1.y[1]
        );

        // 2. strict_cold_retry on the same 1e-13 micro-scale objective must match identically.
        let mut retry_iters = 0usize;
        let c_scale = DualSimplexLp::c_tol_scale_for(&lp.c_orig);
        let c_retry = lp.strict_cold_retry(&mut retry_iters, c_scale);
        assert_eq!(c_retry.status, LpStatus::Optimal);
        assert!((c_retry.x[0] - (-1.0)).abs() <= 1e-14);
        assert!((c_retry.objective - (-1e-13)).abs() <= 1e-26);
        assert!(c_retry.y[0].abs() <= 1e-26);
        assert!((c_retry.y[1] - 1e-13).abs() <= 1e-26);

        // 3. 2D micro-scale objective reversal (exercises pivot_step y_b clamping and Harris tol).
        let a2 = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
        let b2 = [1.0, 1.0, 1.0, 1.0];
        let mut lp2 = DualSimplexLp::new(2, &[-1.0, -1.0], &a2, &b2);
        let r0 = lp2.solve();
        assert_eq!(r0.status, LpStatus::Optimal);
        assert!((r0.x[0] - 1.0).abs() <= 1e-14 && (r0.x[1] - 1.0).abs() <= 1e-14);
        let r1 = lp2.reoptimize_objective(&[1e-13, 2e-13]);
        assert_eq!(r1.status, LpStatus::Optimal);
        assert!((r1.x[0] - (-1.0)).abs() <= 1e-14 && (r1.x[1] - (-1.0)).abs() <= 1e-14);
        assert!((r1.objective - (-3e-13)).abs() <= 1e-25);
        assert!((r1.y[1] - 1e-13).abs() <= 1e-26 && (r1.y[3] - 2e-13).abs() <= 1e-26);

        // 4. 0-pivot Phase-II must preserve 106-bit EFT-IR refined `self.x` instead of overwriting
        //    it via `recompute_x(false)` (which uses plain `inv_b * b_B`).
        let eps = 1e-7;
        let a_ill = [1.0, 1.0, 1.0, 1.0 + eps, -1.0, 0.0, 0.0, -1.0];
        let b_ill = [1.0, 1.0 + eps / 3.0, 10.0, 10.0];
        let mut lp_ill = DualSimplexLp::new(2, &[-2.0, -(2.0 + eps)], &a_ill, &b_ill);
        let ri0 = lp_ill.solve();
        assert_eq!(ri0.status, LpStatus::Optimal);
        assert!(
            (ri0.x[0] - 2.0 / 3.0).abs() <= 1e-7 && (ri0.x[1] - 1.0 / 3.0).abs() <= 1e-7,
            "expected basis rows (0,1) with x~(2/3, 1/3), got {:?}",
            ri0.x
        );
        lp_ill
            .refactorize_basis(false)
            .expect("refactorize ill-conditioned basis");
        let refined_x = lp_ill.x.clone();
        // Verify plain `recompute_x` measurably differs from EFT-IR `refined_x`, while 0-pivot
        // `reoptimize_objective` preserves `refined_x` bit-for-bit.
        let mut lp_probe = lp_ill.clone();
        lp_probe.recompute_x(false);
        let err_refined = (a_ill[0] * refined_x[0] + a_ill[1] * refined_x[1] - b_ill[0])
            .abs()
            .max((a_ill[2] * refined_x[0] + a_ill[3] * refined_x[1] - b_ill[1]).abs());
        let err_plain = (a_ill[0] * lp_probe.x[0] + a_ill[1] * lp_probe.x[1] - b_ill[0])
            .abs()
            .max((a_ill[2] * lp_probe.x[0] + a_ill[3] * lp_probe.x[1] - b_ill[1]).abs());
        assert_ne!(
            lp_probe.x, refined_x,
            "ill-conditioned basis should distinguish EFT-IR x from plain inv_b*b_B"
        );
        assert!(
            err_refined <= err_plain,
            "EFT-IR refined x should be at least as accurate: {err_refined:e} vs {err_plain:e}"
        );
        // Same dual cone scaled by 1e-13 -> 0-pivot Phase-II warm start.
        let ri1 = lp_ill.reoptimize_objective(&[-2e-13, -(2.0 + eps) * 1e-13]);
        assert_eq!(ri1.status, LpStatus::Optimal);
        assert_eq!(ri1.iterations, 0);
        assert_eq!(
            ri1.x, refined_x,
            "0-pivot Phase-II must preserve 106-bit EFT-IR refined x bit-for-bit"
        );

        // 5. NaN objective must not bypass `can_warm` via `0.0f64.max(NaN)`.
        let r_nan = lp.reoptimize_objective(&[f64::NAN]);
        assert_ne!(r_nan.status, LpStatus::Optimal);
        assert!(!lp.has_phase2_basis);

        // 6. IterationLimit exit restores `c == c_orig` and `perturbed == false`.
        let mut lp_lim = DualSimplexLp::new(1, &[-1.0], &a, &b);
        let _ = lp_lim.solve();
        lp_lim.c[0] = -1.25;
        lp_lim.perturbed = true;
        lp_lim.max_iters = 0;
        let r_lim = lp_lim.solve();
        assert_eq!(r_lim.status, LpStatus::IterationLimit);
        assert!(!lp_lim.perturbed);
        assert_eq!(lp_lim.c, lp_lim.c_orig);
    }
}
