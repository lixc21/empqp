//! Basis refactorization, 106-bit EFT refinement, and primal/dual certificates for [`DualSimplexLp`].
//!
//! # Architectural Boundary
//! Implements the numerical basis-maintenance backend of [`crate::lp::DualSimplexLp`]: column-equilibrated
//! partial-pivoting `PA = LU` refactorization, 106-bit EFT residual iterative refinement on `B^T x = c_B`
//! and `B y_B = e_k`, artificial variable expulsion at the Phase-I to Phase-II boundary, dual-feasibility
//! repair pivots, and exact Farkas infeasibility ray extraction.
//!
//! # Key Types
//! - Extends [`crate::lp::DualSimplexLp`] and [`crate::lp::BasisVar`] with basis LU and certificate methods.
//!
//! # Core Functions & Data Flow
//! - `DualSimplexLp::refactorize_basis`: Equilibrates active basis columns, factors `PA = LU` with Rook/partial
//!   pivoting, and refines primal/dual basis solutions using `eft_kkt_residual` and `scaled_linear_residual`.
//! - `DualSimplexLp::drive_out_artificials` & `DualSimplexLp::dual_feas_cleanup`: Expel zero-level artificial
//!   variables after Phase-I and restore strict dual non-negativity after basis refactorization.
//! - `DualSimplexLp::check_primal_feasible_box` & `DualSimplexLp::extract_farkas_ray`: Verify primal box/row
//!   satisfaction and assemble certified nonnegative Farkas multipliers `y >= 0` on infeasible LPs.

use crate::cpu::fmadd;
use crate::eft::{eft_kkt_residual, two_prod, two_sum};
use crate::lp::{BasisVar, DualSimplexLp, LpStatus};

impl DualSimplexLp {
    pub(crate) fn dual_feas_cleanup(&mut self, total_iters: &mut usize) -> bool {
        let max_steps = (32 * self.d).max(128);
        self.dual_feas_cleanup_inner(total_iters, max_steps, 0, false)
    }

    /// Bounded dual-feasibility restoration for objective warm-starts (`reoptimize_objective`):
    /// stops cleanly with `false` if `max_steps` is exceeded, if 16 consecutive degenerate
    /// (`ratio == 0.0`) pivots occur, or if dual non-negativity cannot be restored without
    /// falling back to a fresh Phase-I solve.
    pub(crate) fn dual_feas_cleanup_bounded(
        &mut self,
        iters: &mut usize,
        max_steps: usize,
    ) -> bool {
        self.dual_feas_cleanup_inner(iters, max_steps, 16, true)
    }

    fn dual_feas_cleanup_inner(
        &mut self,
        total_iters: &mut usize,
        max_steps: usize,
        max_degen_streak: usize,
        strict_nonneg_exit: bool,
    ) -> bool {
        let (d, m) = (self.d, self.m_rows);
        self.sync_basis_scales();
        let c_tol_scale = Self::c_tol_scale_for(&self.c_orig);
        let refact_period = (2 * d).clamp(16, 48);
        let mut is_basic = vec![false; m];
        for &bv in &self.basis {
            if let BasisVar::Real(r) = bv {
                if r < m {
                    is_basic[r] = true;
                }
            }
        }
        let (mut u, mut skipped, mut pivots_since_refact, mut degen_streak) =
            (vec![0.0f64; d], vec![false; m], 0usize, 0usize);

        for step_idx in 0..max_steps {
            if ((step_idx & 63) == 0 && self.deadline_exceeded()) || *total_iters >= self.max_iters
            {
                return false;
            }
            if !self.y_b.iter().all(|v| v.is_finite()) {
                return false;
            }
            let mut leave_opt: Option<(usize, f64)> = None;
            for k in 0..d {
                let cs_k = self.basis_col_scale(k);
                let y_tol_k = 1e-11 * c_tol_scale / cs_k;
                let norm_y = self.y_b[k] * cs_k;
                if !self.locked[k]
                    && self.y_b[k] < -y_tol_k
                    && leave_opt.is_none_or(|(_, b)| norm_y < b)
                {
                    leave_opt = Some((k, norm_y));
                }
            }
            let Some((leave, _)) = leave_opt else {
                if pivots_since_refact > 0 {
                    if self.refactorize_basis(false).is_err() {
                        return false;
                    }
                    pivots_since_refact = 0;
                    if !self.y_b.iter().all(|v| v.is_finite()) {
                        return false;
                    }
                    if self.y_b.iter().enumerate().any(|(k, &v)| {
                        !self.locked[k] && v < -1e-11 * c_tol_scale * self.basis_inv_col_scale(k)
                    }) {
                        continue;
                    }
                }
                return true;
            };

            let inv_row = &self.inv_b[leave * d..(leave + 1) * d];
            let mut enter_opt: Option<(usize, f64, f64)> = None;
            for i in 0..m {
                if is_basic[i] || skipped[i] {
                    continue;
                }
                let row = &self.a_rows[i * d..(i + 1) * d];
                let (mut wi, mut wi_abs) = (0.0f64, 0.0f64);
                for j in 0..d {
                    wi = fmadd(inv_row[j], row[j], wi);
                    wi_abs = fmadd(inv_row[j].abs(), row[j].abs(), wi_abs);
                }
                if wi >= -(1e-11 * wi_abs).max(1e-300) {
                    continue;
                }
                let mut ax = 0.0f64;
                for j in 0..d {
                    ax = fmadd(row[j], self.x[j], ax);
                }
                let ratio = (self.b_rhs[i] - ax).max(0.0) / (-wi);
                if !ratio.is_finite() {
                    continue;
                }
                let better = enter_opt.is_none_or(|(_, br, bw)| {
                    let tie = 1e-12 * (1.0 + br.abs());
                    ratio < br - tie || ((ratio - br).abs() <= tie && -wi > bw)
                });
                if better {
                    enter_opt = Some((i, ratio, -wi));
                }
            }
            let Some((enter, enter_ratio, _)) = enter_opt else {
                if pivots_since_refact > 0 {
                    if self.refactorize_basis(false).is_err() {
                        return false;
                    }
                    pivots_since_refact = 0;
                    skipped.fill(false);
                    continue;
                }
                if strict_nonneg_exit {
                    return false;
                }
                return self.y_b.iter().enumerate().all(|(k, &v)| {
                    v.is_finite() && v >= -1e-9 * c_tol_scale * self.basis_inv_col_scale(k)
                });
            };

            let a_enter = &self.a_rows[enter * d..(enter + 1) * d];
            let (mut u_leave_abs, mut u_max) = (0.0f64, 0.0f64);
            for r in 0..d {
                let (mut s, mut s_abs) = (0.0f64, 0.0f64);
                for j in 0..d {
                    let (ij, aj) = (self.inv_b[r * d + j], a_enter[j]);
                    s = fmadd(ij, aj, s);
                    s_abs = fmadd(ij.abs(), aj.abs(), s_abs);
                }
                u[r] = s;
                u_max = u_max.max(s.abs());
                if r == leave {
                    u_leave_abs = s_abs;
                }
            }
            if !u[leave].is_finite() || u[leave] >= -(1e-11 * u_leave_abs).max(1e-300) {
                if pivots_since_refact > 0 && self.refactorize_basis(false).is_ok() {
                    pivots_since_refact = 0;
                    skipped.fill(false);
                    continue;
                }
                skipped[enter] = true;
                continue;
            }

            let old_bv = self.basis[leave];
            self.pivot_step(leave, enter, &u, false);
            if pivots_since_refact + 1 >= refact_period || u[leave].abs() < 1e-5 * u_max {
                if self.refactorize_basis(false).is_err() {
                    self.basis[leave] = old_bv;
                    if self.refactorize_basis(false).is_err() {
                        return false;
                    }
                    pivots_since_refact = 0;
                    skipped[enter] = true;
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
            skipped.fill(false);
            *total_iters += 1;
            if max_degen_streak > 0 {
                if enter_ratio == 0.0 {
                    degen_streak += 1;
                    if degen_streak >= max_degen_streak {
                        return false;
                    }
                } else {
                    degen_streak = 0;
                }
            }
        }
        false
    }

    pub(crate) fn apply_rhs_perturbation(&mut self, eps: f64) -> Result<(), String> {
        let d = self.d;
        self.c.copy_from_slice(&self.c_orig);
        self.refactorize_basis(false)?;
        let c_scale = Self::c_tol_scale_for(&self.c_orig);
        for k in 0..d {
            if self.locked[k] {
                continue;
            }
            let frac = (((k.wrapping_mul(2654435761) ^ 0x9e3779b9) % 1009) as f64) / 1009.0;
            let eta_k = eps * c_scale * self.basis_inv_col_scale(k) * (1.0 + frac);
            match self.basis[k] {
                BasisVar::Real(r) => {
                    let row = &self.a_rows[r * d..(r + 1) * d];
                    for i in 0..d {
                        self.c[i] -= row[i] * eta_k;
                    }
                }
                BasisVar::Art { dim, sign } => self.c[dim] -= (sign as f64) * eta_k,
            }
        }
        self.perturbed = true;
        self.refactorize_basis(false)
    }

    pub(crate) fn refactorize_basis(&mut self, phase_i: bool) -> Result<(), String> {
        let d = self.d;
        if d == 0 {
            return Ok(());
        }
        self.inv_b.resize(d * d, 0.0);
        self.y_b.resize(d, 0.0);
        self.x.resize(d, 0.0);
        self.lu_buf.resize(d * d, 0.0);
        self.b_mat_buf.resize(d * d, 0.0);
        self.col_scale.resize(d, 1.0);
        self.inv_col_scale.resize(d, 1.0);
        self.perm_buf.resize(d, 0);
        self.work_rhs.resize(d, 0.0);
        self.work_sol.resize(d, 0.0);
        self.work_res.resize(d, 0.0);
        self.work_cand.resize(d, 0.0);

        self.b_mat_buf.fill(0.0);
        for (col_k, &bv) in self.basis.iter().enumerate() {
            match bv {
                BasisVar::Real(r) => {
                    let row = &self.a_rows[r * d..(r + 1) * d];
                    for i in 0..d {
                        self.b_mat_buf[i * d + col_k] = row[i];
                    }
                }
                BasisVar::Art { dim, sign } => self.b_mat_buf[dim * d + col_k] = sign as f64,
            }
        }

        for col_k in 0..d {
            let mut max_a = 0.0f64;
            let mut has_nan = false;
            for i in 0..d {
                let av = self.b_mat_buf[i * d + col_k].abs();
                if av.is_nan() {
                    has_nan = true;
                    break;
                }
                if av > max_a {
                    max_a = av;
                }
            }
            let nrm = if !has_nan && max_a > 0.0 && max_a.is_finite() {
                let mut n2 = 0.0f64;
                for i in 0..d {
                    let t = self.b_mat_buf[i * d + col_k] / max_a;
                    n2 = fmadd(t, t, n2);
                }
                max_a * n2.sqrt()
            } else {
                0.0
            };
            let (cs, inv_n) = if nrm > 0.0 && nrm.is_finite() {
                let inv = 1.0 / nrm;
                if inv.is_finite() {
                    (nrm, inv)
                } else {
                    (1.0, 1.0)
                }
            } else {
                (1.0, 1.0)
            };
            self.col_scale[col_k] = cs;
            self.inv_col_scale[col_k] = inv_n;
            for i in 0..d {
                self.lu_buf[i * d + col_k] = self.b_mat_buf[i * d + col_k] * inv_n;
            }
            self.perm_buf[col_k] = col_k;
        }

        let mut max_diag = 0.0f64;
        for k in 0..d {
            let (mut pr, mut mv) = (k, self.lu_buf[k * d + k].abs());
            for i in (k + 1)..d {
                let v = self.lu_buf[i * d + k].abs();
                if v > mv {
                    mv = v;
                    pr = i;
                }
            }
            max_diag = max_diag.max(mv);
            if !mv.is_finite() || mv <= 1e-14 * max_diag.max(1.0) {
                return Err("singular LP basis in LU".to_string());
            }
            if pr != k {
                self.perm_buf.swap(k, pr);
                for j in 0..d {
                    self.lu_buf.swap(k * d + j, pr * d + j);
                }
            }
            let inv_piv = 1.0 / self.lu_buf[k * d + k];
            for i in (k + 1)..d {
                let mult = self.lu_buf[i * d + k] * inv_piv;
                self.lu_buf[i * d + k] = mult;
                if mult != 0.0 {
                    for j in (k + 1)..d {
                        let ukj = self.lu_buf[k * d + j];
                        self.lu_buf[i * d + j] = fmadd(-mult, ukj, self.lu_buf[i * d + j]);
                    }
                }
            }
        }

        for k0 in 0..d {
            let orig_col = self.perm_buf[k0];
            self.work_sol[..k0].fill(0.0);
            self.work_sol[k0] = 1.0;
            for i in (k0 + 1)..d {
                let mut s = 0.0f64;
                for c in k0..i {
                    s = fmadd(-self.lu_buf[i * d + c], self.work_sol[c], s);
                }
                self.work_sol[i] = s;
            }
            for i in (0..d).rev() {
                let mut s = self.work_sol[i];
                for c in (i + 1)..d {
                    s = fmadd(-self.lu_buf[i * d + c], self.work_sol[c], s);
                }
                let val = s / self.lu_buf[i * d + i];
                if !val.is_finite() {
                    return Err("non-finite entry in LP B^{-1}".to_string());
                }
                self.work_sol[i] = val;
                self.inv_b[i * d + orig_col] = val * self.inv_col_scale[i];
            }
        }

        for i in 0..d {
            self.work_rhs[i] = -self.c[i];
        }
        lu_solve_scaled(
            d,
            &self.lu_buf,
            &self.perm_buf,
            &self.inv_col_scale,
            &self.work_rhs,
            &mut self.work_sol,
            &mut self.y_b,
        );
        eft_kkt_residual(
            &self.b_mat_buf,
            &self.y_b,
            &self.work_rhs,
            d,
            &mut self.work_res,
        );
        let c_tol_scale = Self::c_tol_scale_for(&self.c);
        let y_res_floor = c_tol_scale.min(1.0);
        let mut best_y_sc = scaled_y_residual(
            &self.b_mat_buf,
            &self.y_b,
            &self.work_rhs,
            &self.work_res,
            d,
            y_res_floor,
        );
        for _ in 0..2 {
            if best_y_sc <= 1e-15 {
                break;
            }
            lu_solve_scaled(
                d,
                &self.lu_buf,
                &self.perm_buf,
                &self.inv_col_scale,
                &self.work_res,
                &mut self.work_sol,
                &mut self.work_cand,
            );
            if self.work_cand.iter().any(|v| !v.is_finite()) {
                break;
            }
            for i in 0..d {
                self.work_sol[i] = self.y_b[i] + self.work_cand[i];
            }
            eft_kkt_residual(
                &self.b_mat_buf,
                &self.work_sol,
                &self.work_rhs,
                d,
                &mut self.work_res,
            );
            let new_sc = scaled_y_residual(
                &self.b_mat_buf,
                &self.work_sol,
                &self.work_rhs,
                &self.work_res,
                d,
                y_res_floor,
            );
            if new_sc < best_y_sc {
                self.y_b.copy_from_slice(&self.work_sol);
                best_y_sc = new_sc;
            } else {
                break;
            }
        }
        if !best_y_sc.is_finite() || best_y_sc > 1e-8 {
            return Err(format!(
                "ill-conditioned LP basis (y_b res={best_y_sc:.3e})"
            ));
        }
        for k in 0..d {
            let v = &mut self.y_b[k];
            if *v < 0.0 && *v > -1e-12 * c_tol_scale * self.inv_col_scale[k] {
                *v = 0.0;
            }
        }

        for k in 0..d {
            self.work_rhs[k] = self.basis_cost(self.basis[k], phase_i);
        }
        lu_solve_bt_scaled(
            d,
            &self.lu_buf,
            &self.perm_buf,
            &self.inv_col_scale,
            &self.work_rhs,
            &mut self.work_sol,
            &mut self.x,
        );
        let mut best_x_sc = eft_bt_residual(
            &self.b_mat_buf,
            &self.x,
            &self.work_rhs,
            d,
            &mut self.work_res,
        );
        for _ in 0..2 {
            if best_x_sc <= 1e-15 {
                break;
            }
            lu_solve_bt_scaled(
                d,
                &self.lu_buf,
                &self.perm_buf,
                &self.inv_col_scale,
                &self.work_res,
                &mut self.work_sol,
                &mut self.work_cand,
            );
            if self.work_cand.iter().any(|v| !v.is_finite()) {
                break;
            }
            for j in 0..d {
                self.work_sol[j] = self.x[j] + self.work_cand[j];
            }
            let new_sc = eft_bt_residual(
                &self.b_mat_buf,
                &self.work_sol,
                &self.work_rhs,
                d,
                &mut self.work_res,
            );
            if new_sc < best_x_sc {
                self.x.copy_from_slice(&self.work_sol);
                best_x_sc = new_sc;
            } else {
                break;
            }
        }
        if !best_x_sc.is_finite() || best_x_sc > 1e-8 {
            return Err(format!("ill-conditioned LP basis (x res={best_x_sc:.3e})"));
        }
        Ok(())
    }

    pub(crate) fn drive_out_artificials(&mut self) -> Result<(), String> {
        let (d, m) = (self.d, self.m_rows);
        let mut is_basic = vec![false; m];
        for &bv in &self.basis {
            if let BasisVar::Real(r) = bv {
                if r < m {
                    is_basic[r] = true;
                }
            }
        }
        let mut u = vec![0.0f64; d];
        let mut pivots_since_refact = 0usize;
        for k in 0..d {
            if !matches!(self.basis[k], BasisVar::Art { .. }) {
                continue;
            }
            let (mut best_col, mut best_score) = (None, 1e-8);
            let inv_row = &self.inv_b[k * d..(k + 1) * d];
            for i in 0..m {
                if is_basic[i] {
                    continue;
                }
                let a_i = &self.a_rows[i * d..(i + 1) * d];
                let a_i_norm = Self::row_norm_l2(a_i);
                if !(a_i_norm > 0.0 && a_i_norm.is_finite()) {
                    continue;
                }
                let mut uk = 0.0;
                for j in 0..d {
                    uk = fmadd(inv_row[j], a_i[j], uk);
                }
                if uk.abs() <= 1e-8 * a_i_norm {
                    continue;
                }
                let mut u_eq_inf = uk.abs();
                for r in 0..d {
                    if r == k {
                        continue;
                    }
                    let mut s = 0.0;
                    for j in 0..d {
                        s = fmadd(self.inv_b[r * d + j], a_i[j], s);
                    }
                    u_eq_inf = u_eq_inf.max(s.abs() * self.basis_col_scale(r));
                }
                let rel = uk.abs() / u_eq_inf.max(a_i_norm);
                if rel > best_score {
                    best_score = rel;
                    best_col = Some(i);
                }
            }
            if let Some(enter) = best_col {
                let prev_bv = self.basis[k];
                let a_enter = &self.a_rows[enter * d..(enter + 1) * d];
                for r in 0..d {
                    let mut s = 0.0;
                    for j in 0..d {
                        s = fmadd(self.inv_b[r * d + j], a_enter[j], s);
                    }
                    u[r] = s;
                }
                self.y_b[k] = 0.0;
                self.pivot_step(k, enter, &u, false);
                pivots_since_refact += 1;
                if pivots_since_refact >= 6 || best_score < 1e-4 {
                    if self.refactorize_basis(false).is_err() {
                        self.basis[k] = prev_bv;
                        self.y_b[k] = 0.0;
                        self.locked[k] = true;
                        self.refactorize_basis(false)?;
                        pivots_since_refact = 0;
                        continue;
                    }
                    pivots_since_refact = 0;
                }
                is_basic[enter] = true;
                self.locked[k] = false;
            } else {
                self.y_b[k] = 0.0;
                self.locked[k] = true;
            }
        }
        self.refactorize_basis(false)
    }

    pub(crate) fn check_primal_feasible_box(&self) -> Option<bool> {
        let (d, m) = (self.d, self.m_rows);
        if m == 0 {
            return Some(true);
        }
        let b_max = self.b_rhs.iter().fold(1.0f64, |acc, &v| acc.max(v.abs()));
        let (big_m, d_aux) = ((1e8 * b_max).min(1e12), d + 1);
        let mut c_aux = vec![0.0; d_aux];
        c_aux[d] = 1.0;
        let mut a_aux = Vec::with_capacity((m + 2 * d + 1) * d_aux);
        let mut b_aux = Vec::with_capacity(m + 2 * d + 1);
        for i in 0..m {
            a_aux.extend_from_slice(&self.a_rows[i * d..(i + 1) * d]);
            a_aux.push(-1.0);
            b_aux.push(self.b_rhs[i]);
        }
        a_aux.resize(a_aux.len() + d, 0.0);
        a_aux.push(-1.0);
        b_aux.push(1.0);
        for j in 0..d {
            for &sgn in &[1.0f64, -1.0] {
                let s = a_aux.len();
                a_aux.resize(s + d_aux, 0.0);
                a_aux[s + j] = sgn;
                b_aux.push(big_m);
            }
        }
        let mut aux_lp = DualSimplexLp::new(d_aux, &c_aux, &a_aux, &b_aux);
        aux_lp.set_deadline(self.deadline);
        aux_lp.set_max_iters(self.max_iters.min(aux_lp.max_iters));
        let cert = aux_lp.solve();
        match cert.status {
            LpStatus::Optimal => Some(cert.objective <= 1e-7 * b_max),
            LpStatus::Infeasible => Some(false),
            _ => None,
        }
    }

    pub(crate) fn extract_farkas_ray(&self) -> Vec<f64> {
        let mut y = vec![0.0f64; self.m_rows];
        if let Some(enter) = self.last_infeas_enter {
            if enter < self.m_rows && self.last_infeas_u.len() == self.d {
                y[enter] = 1.0;
                for k in 0..self.d {
                    if !self.locked[k] {
                        if let BasisVar::Real(r) = self.basis[k] {
                            if r < self.m_rows {
                                y[r] = (-self.last_infeas_u[k]).max(0.0);
                            }
                        }
                    }
                }
            }
        }
        y
    }
}

#[inline]
fn lu_solve_scaled(
    d: usize,
    lu: &[f64],
    perm: &[usize],
    inv_col_scale: &[f64],
    rhs: &[f64],
    z_tmp: &mut [f64],
    out_y: &mut [f64],
) {
    for i in 0..d {
        let mut s = rhs[perm[i]];
        for j in 0..i {
            s = fmadd(-lu[i * d + j], z_tmp[j], s);
        }
        z_tmp[i] = s;
    }
    for i in (0..d).rev() {
        let mut s = z_tmp[i];
        for j in (i + 1)..d {
            s = fmadd(-lu[i * d + j], z_tmp[j], s);
        }
        z_tmp[i] = s / lu[i * d + i];
        out_y[i] = z_tmp[i] * inv_col_scale[i];
    }
}

#[inline]
fn lu_solve_bt_scaled(
    d: usize,
    lu: &[f64],
    perm: &[usize],
    inv_col_scale: &[f64],
    rhs: &[f64],
    w_tmp: &mut [f64],
    out_x: &mut [f64],
) {
    for i in 0..d {
        let mut s = rhs[i] * inv_col_scale[i];
        for j in 0..i {
            s = fmadd(-lu[j * d + i], w_tmp[j], s);
        }
        w_tmp[i] = s / lu[i * d + i];
    }
    for i in (0..d).rev() {
        let mut s = w_tmp[i];
        for j in (i + 1)..d {
            s = fmadd(-lu[j * d + i], w_tmp[j], s);
        }
        w_tmp[i] = s;
        out_x[perm[i]] = s;
    }
}

fn scaled_y_residual(
    mat: &[f64],
    x: &[f64],
    rhs: &[f64],
    res: &[f64],
    n: usize,
    floor: f64,
) -> f64 {
    let mut max_scaled = 0.0f64;
    for i in 0..n {
        let row = &mat[i * n..(i + 1) * n];
        let mut row_ax = 0.0f64;
        for j in 0..n {
            row_ax = fmadd(row[j].abs(), x[j].abs(), row_ax);
        }
        let v = res[i].abs() / (floor + rhs[i].abs() + row_ax);
        if !v.is_finite() {
            return f64::INFINITY;
        }
        if v > max_scaled {
            max_scaled = v;
        }
    }
    max_scaled
}

fn eft_bt_residual(b_mat: &[f64], x: &[f64], c_b: &[f64], d: usize, out_res: &mut [f64]) -> f64 {
    let mut max_scaled = 0.0f64;
    for k in 0..d {
        let (mut p, mut s, mut row_ax) = (c_b[k], 0.0f64, 0.0f64);
        for i in 0..d {
            let (b_ik, xi) = (b_mat[i * d + k], x[i]);
            row_ax = fmadd(b_ik.abs(), xi.abs(), row_ax);
            let (h, r) = two_prod(-b_ik, xi);
            let (pn, q) = two_sum(p, h);
            p = pn;
            s += q + r;
        }
        let rk = p + s;
        out_res[k] = rk;
        let v = rk.abs() / (1.0 + c_b[k].abs() + row_ax);
        if !v.is_finite() {
            return f64::INFINITY;
        }
        max_scaled = max_scaled.max(v);
    }
    max_scaled
}
