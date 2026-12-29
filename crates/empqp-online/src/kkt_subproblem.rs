//! Equality-constrained KKT subproblem solvers and Carathéodory support reduction for [`OnlineSolver`].
//!
//! # Architectural Boundary
//! Solves each working-set equality-constrained QP subproblem inside [`crate::solver::OnlineSolver`]
//! through a three-tier numerical hierarchy (Cholesky Schur complement, single-factor Householder
//! QR nullspace with coupled 106-bit EFT-IR, and row-equilibrated saddle-point SVD/LU) and reduces
//! over-determined active dual cones (`|W| > n`) to linearly independent Carathéodory supports (`|W| <= n`).
//!
//! # Key Types
//! - Extends [`crate::solver::OnlineSolver`] and [`crate::solver::OnlineWorkspace`] with subproblem
//!   factorization, residual evaluation, and conical support-reduction routines.
//!
//! # Core Functions & Data Flow
//! - `OnlineSolver::solve_kkt_subproblem_ws` & `OnlineSolver::solve_kkt_subproblem`: Route working sets
//!   across Tier-1 Schur (`solve_eq_kkt_direct`), Tier-2 QR nullspace (`solve_nullspace_subproblem`),
//!   and Tier-3 saddle-point EFT-IR (`solve_saddle_eft_ir`), followed by `polish_subproblem_solution`.
//! - `OnlineSolver::is_row_independent_qr` & `solve_dependent_row_gamma`: Screen working-set rank and
//!   compute linear-dependence multipliers for exchange pivots.
//! - `OnlineSolver::caratheodory_reduce_support`: Prune dependent active inequalities while preserving `A^T lam = -g` and `lam >= 0`.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot_value, two_prod, two_sum};
use empqp_core::linalg::{
    cholesky_lower, cholesky_solve, cholesky_solve_in_place, jacobi_svd, pivoted_qr,
    pivoted_qr_into, qr_extract_q, qr_solve_ls, qr_solve_ls_into, solve_unwhitened_kkt_eft_ir,
    svd_solve_min_norm, RowEquilibratedKktSolver,
};

use crate::solver::{OnlineSolver, OnlineWorkspace, QrScratch};

#[inline]
pub(crate) fn eft_acc(p: &mut f64, s: &mut f64, a: f64, b: f64) {
    let (hi, lo) = two_prod(a, b);
    let (pn, q) = two_sum(*p, hi);
    *p = pn;
    *s += q + lo;
}

pub(crate) use empqp_core::eft::eft_affine_sub as eft_sub_dot;

impl OnlineSolver {
    #[inline]
    pub(crate) fn is_row_independent_qr(
        &self,
        ws_rows: &[usize],
        cand: usize,
        qs: &mut QrScratch,
    ) -> bool {
        self.is_row_independent_qr_tol(ws_rows, cand, 1e-11, qs)
    }

    pub(crate) fn is_row_independent_qr_tol(
        &self,
        ws_rows: &[usize],
        cand: usize,
        tol: f64,
        qs: &mut QrScratch,
    ) -> bool {
        let (n, k, cand_nrm) = (self.raw.n, ws_rows.len() + 1, self.a_row_norms[cand]);
        if k > n || cand_nrm <= 1e-14 || !cand_nrm.is_finite() {
            return false;
        }
        if k == 1 {
            return true;
        }
        qs.mat.resize(n * k, 0.0);
        for (c, &r) in ws_rows.iter().enumerate() {
            let nrm = self.a_row_norms[r];
            if nrm <= 1e-14 || !nrm.is_finite() {
                return false;
            }
            let (inv_n, row) = (1.0 / nrm, &self.raw.a[r * n..(r + 1) * n]);
            for i in 0..n {
                qs.mat[i * k + c] = row[i] * inv_n;
            }
        }
        let (inv_c, row_c) = (1.0 / cand_nrm, &self.raw.a[cand * n..(cand + 1) * n]);
        for i in 0..n {
            qs.mat[i * k + (k - 1)] = row_c[i] * inv_c;
        }
        pivoted_qr_into(&qs.mat[..n * k], n, k, tol, &mut qs.qr);
        qs.qr.rank == k
    }

    /// Solve `A_W^T gamma_unscaled = a_cand` via column-unitized QR + 2-step EFT-IR into `out_gamma`.
    pub(crate) fn solve_dependent_row_gamma(
        &self,
        ws_rows: &[usize],
        cand: usize,
        qs: &mut QrScratch,
        out_gamma: &mut Vec<f64>,
    ) -> Option<f64> {
        let (n, k, cand_nrm) = (self.raw.n, ws_rows.len(), self.a_row_norms[cand]);
        if k == 0 || cand_nrm <= 1e-14 || !cand_nrm.is_finite() {
            return None;
        }
        qs.mat.resize(n * k, 0.0);
        for (c, &r_idx) in ws_rows.iter().enumerate() {
            let (inv_n, row) = (
                1.0 / self.a_row_norms[r_idx].max(1e-30),
                &self.raw.a[r_idx * n..(r_idx + 1) * n],
            );
            for i in 0..n {
                qs.mat[i * k + c] = row[i] * inv_n;
            }
        }
        let (inv_c, row_c) = (1.0 / cand_nrm, &self.raw.a[cand * n..(cand + 1) * n]);
        for i in 0..n {
            qs.rhs[i] = row_c[i] * inv_c;
        }
        pivoted_qr_into(&qs.mat[..n * k], n, k, 1e-13, &mut qs.qr);
        qs.gamma.resize(k, 0.0);
        qr_solve_ls_into(&qs.qr, &qs.rhs[..n], &mut qs.gamma[..k], &mut qs.qtb[..n]).ok()?;

        out_gamma.resize(k, 0.0);
        for c in 0..k {
            out_gamma[c] = qs.gamma[c] * (cand_nrm / self.a_row_norms[ws_rows[c]].max(1e-30));
        }
        for _ in 0..2 {
            for i in 0..n {
                let (mut p, mut s) = (row_c[i], 0.0f64);
                for (c, &r_idx) in ws_rows.iter().enumerate() {
                    eft_acc(&mut p, &mut s, -self.raw.a[r_idx * n + i], out_gamma[c]);
                }
                qs.rhs[i] = (p + s) * inv_c;
            }
            if qr_solve_ls_into(&qs.qr, &qs.rhs[..n], &mut qs.gamma[..k], &mut qs.qtb[..n]).is_ok()
            {
                for c in 0..k {
                    out_gamma[c] +=
                        qs.gamma[c] * (cand_nrm / self.a_row_norms[ws_rows[c]].max(1e-30));
                }
            }
        }
        let mut max_err = 0.0f64;
        for i in 0..n {
            let (mut p, mut s) = (row_c[i], 0.0f64);
            for (c, &r_idx) in ws_rows.iter().enumerate() {
                eft_acc(&mut p, &mut s, -self.raw.a[r_idx * n + i], out_gamma[c]);
            }
            max_err = max_err.max((p + s).abs());
        }
        Some(max_err / cand_nrm)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_subproblem_eft_residual(
        &self,
        h_mat: &[f64],
        ws_rows: &[usize],
        rhs_p: &[f64],
        rhs_d: &[f64],
        sol: &[f64],
        out_res_p: &mut [f64],
        out_res_d: &mut [f64],
    ) -> (f64, f64) {
        let (n, k) = (self.raw.n, ws_rows.len());
        let (z_sol, lam_sol) = (&sol[..n], &sol[n..n + k]);
        let mut max_p = 0.0f64;
        for i in 0..n {
            let h_row = &h_mat[i * n..(i + 1) * n];
            let (mut p, mut s) = (rhs_p[i], 0.0f64);
            for j in 0..n {
                eft_acc(&mut p, &mut s, -h_row[j], z_sol[j]);
            }
            for (ci, &r_idx) in ws_rows.iter().enumerate() {
                eft_acc(&mut p, &mut s, -self.raw.a[r_idx * n + i], lam_sol[ci]);
            }
            out_res_p[i] = p + s;
            max_p = max_p.max(out_res_p[i].abs());
        }
        let mut max_d = 0.0f64;
        for (ri, &r_idx) in ws_rows.iter().enumerate() {
            out_res_d[ri] = eft_sub_dot(rhs_d[ri], &self.raw.a[r_idx * n..(r_idx + 1) * n], z_sol);
            max_d = max_d.max(out_res_d[ri].abs());
        }
        (max_p, max_d)
    }

    #[inline]
    pub(crate) fn active_subproblem_scales(
        &self,
        ws_rows: &[usize],
        rhs_d: &[f64],
        sol: &[f64],
        g_scale: f64,
    ) -> (f64, f64) {
        let (n, k) = (self.raw.n, ws_rows.len());
        let z_inf = sol[..n].iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let lam_inf = sol[n..n + k].iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let rhs_d_inf = rhs_d.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let a_w_inf = ws_rows
            .iter()
            .fold(0.0f64, |a, &r| a.max(self.a_row_norms[r]));
        (
            g_scale.max(1.0 + self.h_inf * z_inf + a_w_inf * lam_inf),
            1.0 + rhs_d_inf + a_w_inf * z_inf,
        )
    }

    pub(crate) fn eval_subproblem_kkt_scaled(
        &self,
        h_mat: &[f64],
        g_vec: &[f64],
        rhs_vec: &[f64],
        z: &[f64],
        lambda: &[f64],
        locked_eq: &[bool],
    ) -> f64 {
        let (n, m) = (self.raw.n, self.raw.m);
        if z.iter().any(|v| !v.is_finite()) || lambda.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        let z_inf = z.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        let h_inf_loc = (0..n).fold(0.0f64, |mx, i| {
            mx.max(h_mat[i * n..(i + 1) * n].iter().map(|v| v.abs()).sum())
        });
        let s_d = 1.0 + h_inf_loc * z_inf + g_vec.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let (mut max_primal_rel, mut max_dual, mut max_comp_rel) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..m {
            let row_s = 1.0 + rhs_vec[i].abs() + self.a_row_norms[i] * z_inf;
            let diff = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], z) - rhs_vec[i];
            if locked_eq[i] {
                max_primal_rel = max_primal_rel.max(diff.abs() / row_s);
            } else {
                max_primal_rel = max_primal_rel.max(diff.max(0.0) / row_s);
                max_dual = max_dual.max((-lambda[i]).max(0.0));
                max_comp_rel = max_comp_rel.max((lambda[i] * diff).abs() / (row_s * s_d));
            }
        }
        let mut max_stat = 0.0f64;
        for i in 0..n {
            let h_row = &h_mat[i * n..(i + 1) * n];
            let (mut p, mut s) = (g_vec[i], 0.0f64);
            for j in 0..n {
                eft_acc(&mut p, &mut s, h_row[j], z[j]);
            }
            for (r, &lam_r) in lambda.iter().enumerate() {
                if lam_r != 0.0 {
                    eft_acc(&mut p, &mut s, self.raw.a[r * n + i], lam_r);
                }
            }
            max_stat = max_stat.max((p + s).abs());
        }
        max_primal_rel
            .max(max_dual / s_d)
            .max(max_comp_rel)
            .max(max_stat / s_d)
    }

    fn solve_saddle_eft_ir(
        &self,
        h_mat: &[f64],
        ws_rows: &[usize],
        rhs_p: &[f64],
        rhs_d: &[f64],
        kkt_mat: &mut Vec<f64>,
        kkt_rhs: &mut Vec<f64>,
        out_sol: &mut [f64],
    ) -> bool {
        let (n, k) = (self.raw.n, ws_rows.len());
        let d = n + k;
        kkt_mat.resize(d * d, 0.0);
        kkt_mat.fill(0.0);
        for i in 0..n {
            kkt_mat[i * d..i * d + n].copy_from_slice(&h_mat[i * n..(i + 1) * n]);
        }
        for (ri, &row_idx) in ws_rows.iter().enumerate() {
            let a_row = &self.raw.a[row_idx * n..(row_idx + 1) * n];
            for j in 0..n {
                kkt_mat[j * d + (n + ri)] = a_row[j];
                kkt_mat[(n + ri) * d + j] = a_row[j];
            }
        }
        kkt_rhs.resize(d, 0.0);
        kkt_rhs[..n].copy_from_slice(rhs_p);
        kkt_rhs[n..d].copy_from_slice(rhs_d);
        solve_unwhitened_kkt_eft_ir(&kkt_mat[..d * d], d, &kkt_rhs[..d], &mut out_sol[..d])
            .is_ok_and(|ir| ir.converged && out_sol[..d].iter().all(|v| v.is_finite()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_kkt_subproblem(
        &self,
        h_mat: &[f64],
        l_h_opt: Option<&[f64]>,
        cond_h: f64,
        ws_rows: &[usize],
        rhs_p: &[f64],
        rhs_d: &[f64],
        g_scale: f64,
        ws: &mut OnlineWorkspace,
    ) -> Result<(), String> {
        let (n, k) = (self.raw.n, ws_rows.len());
        let d = n + k;

        // Tier 1: Schur complement (`schur_l` diag ratio >= 1e-4) + 106-bit EFT-IR.
        if let Some(l_h) = l_h_opt {
            if cond_h <= 1e5 && k <= n {
                if k == 0 {
                    ws.kkt_sol.resize(n, 0.0);
                    cholesky_solve(l_h, n, rhs_p, &mut ws.kkt_sol[..n]);
                    ws.ir_res_d.clear();
                    let (mut err_p, _) = self.compute_subproblem_eft_residual(
                        h_mat,
                        &[],
                        rhs_p,
                        &[],
                        &ws.kkt_sol[..n],
                        &mut ws.ir_res_p[..n],
                        &mut ws.ir_res_d,
                    );
                    let (w_g, _) =
                        self.active_subproblem_scales(&[], &[], &ws.kkt_sol[..n], g_scale);
                    for _ in 0..2 {
                        if err_p <= 1e-14 * w_g {
                            break;
                        }
                        cholesky_solve(l_h, n, &ws.ir_res_p[..n], &mut ws.ir_dz[..n]);
                        if ws.ir_dz[..n].iter().any(|v| !v.is_finite()) {
                            break;
                        }
                        for i in 0..n {
                            ws.kkt_sol[i] += ws.ir_dz[i];
                        }
                        (err_p, _) = self.compute_subproblem_eft_residual(
                            h_mat,
                            &[],
                            rhs_p,
                            &[],
                            &ws.kkt_sol[..n],
                            &mut ws.ir_res_p[..n],
                            &mut ws.ir_res_d,
                        );
                    }
                    if ws.kkt_sol[..n].iter().all(|v| v.is_finite()) && err_p <= 1e-12 * w_g {
                        return Ok(());
                    }
                } else {
                    ws.h_inv_at.resize(n * k, 0.0);
                    for (ci, &r_idx) in ws_rows.iter().enumerate() {
                        ws.col_tmp[..n].copy_from_slice(&self.raw.a[r_idx * n..(r_idx + 1) * n]);
                        cholesky_solve_in_place(l_h, n, &mut ws.col_tmp[..n]);
                        for i in 0..n {
                            ws.h_inv_at[i * k + ci] = ws.col_tmp[i];
                        }
                    }
                    ws.schur.resize(k * k, 0.0);
                    for ri in 0..k {
                        let a_row = &self.raw.a[ws_rows[ri] * n..(ws_rows[ri] + 1) * n];
                        for ci in 0..=ri {
                            let s = (0..n)
                                .fold(0.0, |acc, j| fmadd(a_row[j], ws.h_inv_at[j * k + ci], acc));
                            ws.schur[ri * k + ci] = s;
                            ws.schur[ci * k + ri] = s;
                        }
                    }
                    ws.schur_l.resize(k * k, 0.0);
                    if cholesky_lower(&ws.schur[..k * k], k, &mut ws.schur_l[..k * k]).is_ok() {
                        let (mut min_d, mut max_d) = (f64::INFINITY, 0.0f64);
                        for i in 0..k {
                            let di = ws.schur_l[i * k + i].abs();
                            min_d = min_d.min(di);
                            max_d = max_d.max(di);
                        }
                        if max_d > 0.0 && min_d >= 1e-4 * max_d {
                            ws.lam.resize(k, 0.0);
                            ws.ir_res_d.resize(k, 0.0);
                            ws.ir_dlam.resize(k, 0.0);
                            ws.kkt_sol.resize(d, 0.0);
                            cholesky_solve(l_h, n, rhs_p, &mut ws.z0[..n]);
                            let z0_inf = ws.z0[..n].iter().fold(0.0f64, |a, &v| a.max(v.abs()));
                            for ri in 0..k {
                                let a_row = &self.raw.a[ws_rows[ri] * n..(ws_rows[ri] + 1) * n];
                                ws.lam[ri] = a_row
                                    .iter()
                                    .zip(&ws.z0[..n])
                                    .fold(0.0, |s, (&a, &z)| fmadd(a, z, s))
                                    - rhs_d[ri];
                            }
                            cholesky_solve_in_place(&ws.schur_l[..k * k], k, &mut ws.lam[..k]);
                            for i in 0..n {
                                ws.kkt_sol[i] = (0..k).fold(ws.z0[i], |zi, ci| {
                                    fmadd(-ws.h_inv_at[i * k + ci], ws.lam[ci], zi)
                                });
                            }
                            ws.kkt_sol[n..d].copy_from_slice(&ws.lam[..k]);

                            let (mut w_g, mut w_rhs) = self.active_subproblem_scales(
                                ws_rows,
                                rhs_d,
                                &ws.kkt_sol[..d],
                                g_scale,
                            );
                            let cancelled = z0_inf
                                > 10.0
                                    * (1.0
                                        + ws.kkt_sol[..n]
                                            .iter()
                                            .fold(0.0f64, |a, &v| a.max(v.abs())));
                            let (mut err_p, mut err_d) = self.compute_subproblem_eft_residual(
                                h_mat,
                                ws_rows,
                                rhs_p,
                                rhs_d,
                                &ws.kkt_sol[..d],
                                &mut ws.ir_res_p[..n],
                                &mut ws.ir_res_d[..k],
                            );
                            for sweep in 0..3 {
                                if (!cancelled || sweep > 0)
                                    && err_p <= 1e-14 * w_g
                                    && err_d <= 1e-14 * w_rhs
                                {
                                    break;
                                }
                                cholesky_solve(l_h, n, &ws.ir_res_p[..n], &mut ws.z0[..n]);
                                for ri in 0..k {
                                    let a_row = &self.raw.a[ws_rows[ri] * n..(ws_rows[ri] + 1) * n];
                                    ws.ir_dlam[ri] = a_row
                                        .iter()
                                        .zip(&ws.z0[..n])
                                        .fold(0.0, |s, (&a, &z)| fmadd(a, z, s))
                                        - ws.ir_res_d[ri];
                                }
                                cholesky_solve_in_place(
                                    &ws.schur_l[..k * k],
                                    k,
                                    &mut ws.ir_dlam[..k],
                                );
                                for i in 0..n {
                                    ws.ir_dz[i] = (0..k).fold(ws.z0[i], |dzi, ci| {
                                        fmadd(-ws.h_inv_at[i * k + ci], ws.ir_dlam[ci], dzi)
                                    });
                                }
                                if ws.ir_dz[..n].iter().any(|v| !v.is_finite())
                                    || ws.ir_dlam[..k].iter().any(|v| !v.is_finite())
                                {
                                    break;
                                }
                                let prev_s = (err_p / w_g).max(err_d / w_rhs);
                                for i in 0..n {
                                    ws.kkt_sol[i] += ws.ir_dz[i];
                                }
                                for ci in 0..k {
                                    ws.kkt_sol[n + ci] += ws.ir_dlam[ci];
                                }
                                let (new_p, new_d) = self.compute_subproblem_eft_residual(
                                    h_mat,
                                    ws_rows,
                                    rhs_p,
                                    rhs_d,
                                    &ws.kkt_sol[..d],
                                    &mut ws.ir_res_p[..n],
                                    &mut ws.ir_res_d[..k],
                                );
                                (w_g, w_rhs) = self.active_subproblem_scales(
                                    ws_rows,
                                    rhs_d,
                                    &ws.kkt_sol[..d],
                                    g_scale,
                                );
                                let new_s = (new_p / w_g).max(new_d / w_rhs);
                                if !new_s.is_finite() || (new_s > 1e-13 && new_s > prev_s * 4.0) {
                                    for i in 0..n {
                                        ws.kkt_sol[i] -= ws.ir_dz[i];
                                    }
                                    for ci in 0..k {
                                        ws.kkt_sol[n + ci] -= ws.ir_dlam[ci];
                                    }
                                    break;
                                }
                                err_p = new_p;
                                err_d = new_d;
                            }
                            if ws.kkt_sol[..d].iter().all(|v| v.is_finite())
                                && err_p <= 1e-12 * g_scale.max(1e-3 * w_g)
                                && err_d <= 1e-13 * w_rhs
                            {
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }

        // Tier 2: Single-factor Nullspace QR + coupled 106-bit EFT-IR.
        ws.kkt_sol.resize(d, 0.0);
        ws.ir_res_d.resize(k, 0.0);
        let (mut has_ns, mut ns_score) = (false, f64::INFINITY);
        if self
            .solve_nullspace_subproblem(h_mat, ws_rows, rhs_p, rhs_d, &mut ws.kkt_sol[..d])
            .is_ok()
        {
            let (err_p, err_d) = self.compute_subproblem_eft_residual(
                h_mat,
                ws_rows,
                rhs_p,
                rhs_d,
                &ws.kkt_sol[..d],
                &mut ws.ir_res_p[..n],
                &mut ws.ir_res_d[..k],
            );
            let (w_g, w_rhs) =
                self.active_subproblem_scales(ws_rows, rhs_d, &ws.kkt_sol[..d], g_scale);
            if err_p <= 1e-12 * g_scale.max(1e-3 * w_g) && err_d <= 1e-12 * w_rhs {
                return Ok(());
            }
            ns_score = (err_p / w_g).max(err_d / w_rhs);
            if ns_score.is_finite() {
                ws.ns_bak.resize(d, 0.0);
                ws.ns_bak[..d].copy_from_slice(&ws.kkt_sol[..d]);
                has_ns = true;
            }
        }

        // Tier 3: Unwhitened equilibrated saddle-point QR/SVD + EFT-IR backup.
        if self.solve_saddle_eft_ir(
            h_mat,
            ws_rows,
            rhs_p,
            rhs_d,
            &mut ws.kkt_mat,
            &mut ws.kkt_rhs,
            &mut ws.kkt_sol[..d],
        ) {
            let (err_p, err_d) = self.compute_subproblem_eft_residual(
                h_mat,
                ws_rows,
                rhs_p,
                rhs_d,
                &ws.kkt_sol[..d],
                &mut ws.ir_res_p[..n],
                &mut ws.ir_res_d[..k],
            );
            let (w_g, w_rhs) =
                self.active_subproblem_scales(ws_rows, rhs_d, &ws.kkt_sol[..d], g_scale);
            let sp_score = (err_p / w_g).max(err_d / w_rhs);
            if has_ns && ns_score <= sp_score {
                ws.kkt_sol[..d].copy_from_slice(&ws.ns_bak[..d]);
                return Ok(());
            }
            if sp_score.is_finite() {
                return Ok(());
            }
        }
        if has_ns {
            ws.kkt_sol[..d].copy_from_slice(&ws.ns_bak[..d]);
            return Ok(());
        }
        Err(
            "KKT subproblem failed in both nullspace and equilibrated saddle-point solvers"
                .to_string(),
        )
    }

    pub(crate) fn solve_kkt_subproblem_ws(
        &self,
        h_mat: &[f64],
        l_h_opt: Option<&[f64]>,
        cond_h: f64,
        g_scale: f64,
        ws: &mut OnlineWorkspace,
    ) -> Result<(), String> {
        let ws_rows = std::mem::take(&mut ws.ws_copy);
        let rhs_p = std::mem::take(&mut ws.neg_grad);
        let rhs_d = std::mem::take(&mut ws.eq_res);
        let (n, k) = (self.raw.n, ws_rows.len());
        let res = self.solve_kkt_subproblem(
            h_mat,
            l_h_opt,
            cond_h,
            &ws_rows,
            &rhs_p[..n],
            &rhs_d[..k],
            g_scale,
            ws,
        );
        ws.ws_copy = ws_rows;
        ws.neg_grad = rhs_p;
        ws.eq_res = rhs_d;
        res
    }

    /// Unified equality-constrained KKT solve into `out_sol` (`len == n + ws_rows.len()`).
    pub(crate) fn solve_eq_kkt_direct(
        &self,
        h_mat: &[f64],
        ws_rows: &[usize],
        rhs_p: &[f64],
        rhs_d: &[f64],
        out_sol: &mut [f64],
    ) -> bool {
        if self
            .solve_nullspace_subproblem(h_mat, ws_rows, rhs_p, rhs_d, out_sol)
            .is_ok()
            && out_sol.iter().all(|v| v.is_finite())
        {
            return true;
        }
        let (mut kkt_m, mut kkt_r) = (Vec::new(), Vec::new());
        self.solve_saddle_eft_ir(
            h_mat, ws_rows, rhs_p, rhs_d, &mut kkt_m, &mut kkt_r, out_sol,
        )
    }

    /// Single-factor Nullspace QR + coupled 106-bit EFT-IR subproblem solver (`zhz` assembled & factored ONCE!).
    pub(crate) fn solve_nullspace_subproblem(
        &self,
        h_mat: &[f64],
        ws_rows: &[usize],
        rhs_p: &[f64],
        rhs_d: &[f64],
        out_sol: &mut [f64],
    ) -> Result<(), String> {
        let (n, k) = (self.raw.n, ws_rows.len());
        if k == 0 {
            let sol = RowEquilibratedKktSolver::factor(h_mat, n)?;
            let ir = sol.solve_with_eft_ir(rhs_p, &mut out_sol[..n], 4)?;
            return if ir.converged {
                Ok(())
            } else {
                Err("unconstrained nullspace solve failed".to_string())
            };
        }

        let (mut col_s, mut at_scaled) = (vec![1.0f64; k], vec![0.0f64; n * k]);
        for (ci, &r_idx) in ws_rows.iter().enumerate() {
            let nrm = self.a_row_norms[r_idx];
            if nrm > 1e-30 && nrm.is_finite() {
                col_s[ci] = 1.0 / nrm;
            }
            for i in 0..n {
                at_scaled[i * k + ci] = self.raw.a[r_idx * n + i] * col_s[ci];
            }
        }
        let qr = pivoted_qr(&at_scaled, n, k, 1e-13);
        let (r, q_full) = (qr.rank, qr_extract_q(&qr));
        let mut y_buf = vec![0.0f64; r];

        let mut solve_particular = |d_in: &[f64], zp_out: &mut [f64]| -> Result<(), String> {
            for i in 0..r {
                let orig_ci = qr.perm[i];
                let mut s = d_in[orig_ci] * col_s[orig_ci];
                for j in 0..i {
                    s = fmadd(-qr.qr[j * k + i], y_buf[j], s);
                }
                let diag = qr.qr[i * k + i];
                if !diag.is_finite() || diag.abs() <= 1e-15 {
                    return Err("singular R11 in nullspace particular solve".to_string());
                }
                y_buf[i] = s / diag;
            }
            for i in 0..n {
                zp_out[i] = (0..r).fold(0.0, |acc, j| fmadd(q_full[i * n + j], y_buf[j], acc));
            }
            Ok(())
        };

        let (mut z_sub, mut d_res, mut dz_p) = (vec![0.0f64; n], vec![0.0f64; k], vec![0.0f64; n]);
        solve_particular(rhs_d, &mut z_sub)?;
        for _ in 0..3 {
            for (ri, &r_idx) in ws_rows.iter().enumerate() {
                d_res[ri] = eft_sub_dot(rhs_d[ri], &self.raw.a[r_idx * n..(r_idx + 1) * n], &z_sub);
            }
            if solve_particular(&d_res, &mut dz_p).is_ok() {
                for i in 0..n {
                    z_sub[i] += dz_p[i];
                }
            }
        }

        let n_null = n - r;
        let mut cached_ns_sol: Option<RowEquilibratedKktSolver> = None;
        if n_null > 0 {
            let mut hz = vec![0.0f64; n * n_null];
            for i in 0..n {
                let h_row = &h_mat[i * n..(i + 1) * n];
                for col in 0..n_null {
                    hz[i * n_null + col] =
                        (0..n).fold(0.0, |s, j| fmadd(h_row[j], q_full[j * n + (r + col)], s));
                }
            }
            let mut zhz = vec![0.0f64; n_null * n_null];
            for r_i in 0..n_null {
                for c_j in 0..n_null {
                    zhz[r_i * n_null + c_j] = (0..n).fold(0.0, |s, i| {
                        fmadd(q_full[i * n + (r + r_i)], hz[i * n_null + c_j], s)
                    });
                }
            }
            let mut rhs_null = vec![0.0f64; n_null];
            for i in 0..n {
                let r_i = eft_sub_dot(rhs_p[i], &h_mat[i * n..(i + 1) * n], &z_sub);
                for col in 0..n_null {
                    rhs_null[col] = fmadd(q_full[i * n + (r + col)], r_i, rhs_null[col]);
                }
            }
            let mut v = vec![0.0f64; n_null];
            if let Ok(ns_sol) = RowEquilibratedKktSolver::factor(&zhz, n_null) {
                let _ = ns_sol.solve_with_eft_ir(&rhs_null, &mut v, 4);
                cached_ns_sol = Some(ns_sol);
            } else {
                let svd = jacobi_svd(&zhz, n_null, n_null);
                svd_solve_min_norm(&svd, &rhs_null, 1e-13, &mut v);
            }
            for i in 0..n {
                for col in 0..n_null {
                    z_sub[i] = fmadd(q_full[i * n + (r + col)], v[col], z_sub[i]);
                }
            }
            for (ri, &r_idx) in ws_rows.iter().enumerate() {
                d_res[ri] = eft_sub_dot(rhs_d[ri], &self.raw.a[r_idx * n..(r_idx + 1) * n], &z_sub);
            }
            if solve_particular(&d_res, &mut dz_p).is_ok() {
                for i in 0..n {
                    z_sub[i] += dz_p[i];
                }
            }
        }

        let mut stat_rhs: Vec<f64> = (0..n)
            .map(|i| eft_sub_dot(rhs_p[i], &h_mat[i * n..(i + 1) * n], &z_sub))
            .collect();
        let mut lam_scaled = vec![0.0f64; k];
        if r == k && qr_solve_ls(&qr, &stat_rhs, &mut lam_scaled).is_ok() {
            let mut lam: Vec<f64> = (0..k).map(|ci| lam_scaled[ci] * col_s[ci]).collect();
            let (mut res_s, mut dlam_s) = (vec![0.0f64; n], vec![0.0f64; k]);
            let refine_lam = |stat_in: &[f64],
                              lam_io: &mut [f64],
                              res_buf: &mut [f64],
                              dl_buf: &mut [f64],
                              sweeps: usize| {
                for _ in 0..sweeps {
                    for i in 0..n {
                        let (mut p, mut s) = (stat_in[i], 0.0f64);
                        for (ci, &r_idx) in ws_rows.iter().enumerate() {
                            eft_acc(&mut p, &mut s, -self.raw.a[r_idx * n + i], lam_io[ci]);
                        }
                        res_buf[i] = p + s;
                    }
                    if qr_solve_ls(&qr, res_buf, dl_buf).is_ok() {
                        for ci in 0..k {
                            lam_io[ci] += dl_buf[ci] * col_s[ci];
                        }
                    }
                }
            };
            refine_lam(&stat_rhs, &mut lam, &mut res_s, &mut dlam_s, 3);

            // Reuse `cached_ns_sol` (ZERO second `zhz` assembly or factorization!) for coupled `(z_sub, lam)` EFT-IR.
            if let Some(ref ns_sol) = cached_ns_sol {
                let (mut rhs_null, mut dv) = (vec![0.0f64; n_null], vec![0.0f64; n_null]);
                for _outer in 0..3 {
                    let mut max_rs = 0.0f64;
                    for i in 0..n {
                        let (mut p, mut s) = (rhs_p[i], 0.0f64);
                        for j in 0..n {
                            eft_acc(&mut p, &mut s, -h_mat[i * n + j], z_sub[j]);
                        }
                        for (ci, &r_idx) in ws_rows.iter().enumerate() {
                            eft_acc(&mut p, &mut s, -self.raw.a[r_idx * n + i], lam[ci]);
                        }
                        res_s[i] = p + s;
                        max_rs = max_rs.max(res_s[i].abs());
                    }
                    if max_rs <= 1e-14 {
                        break;
                    }
                    for col in 0..n_null {
                        rhs_null[col] = (0..n).fold(0.0, |acc, i| {
                            fmadd(q_full[i * n + (r + col)], res_s[i], acc)
                        });
                    }
                    if ns_sol.solve_with_eft_ir(&rhs_null, &mut dv, 2).is_err()
                        || dv.iter().any(|v| !v.is_finite())
                    {
                        break;
                    }
                    for i in 0..n {
                        for col in 0..n_null {
                            z_sub[i] = fmadd(q_full[i * n + (r + col)], dv[col], z_sub[i]);
                        }
                    }
                    for (ri, &r_idx) in ws_rows.iter().enumerate() {
                        d_res[ri] =
                            eft_sub_dot(rhs_d[ri], &self.raw.a[r_idx * n..(r_idx + 1) * n], &z_sub);
                    }
                    if solve_particular(&d_res, &mut dz_p).is_ok() {
                        for i in 0..n {
                            z_sub[i] += dz_p[i];
                        }
                    }
                    for i in 0..n {
                        stat_rhs[i] = eft_sub_dot(rhs_p[i], &h_mat[i * n..(i + 1) * n], &z_sub);
                    }
                    refine_lam(&stat_rhs, &mut lam, &mut res_s, &mut dlam_s, 2);
                }
            }
            out_sol[..n].copy_from_slice(&z_sub);
            out_sol[n..n + k].copy_from_slice(&lam);
        } else {
            let svd = jacobi_svd(&at_scaled, n, k);
            svd_solve_min_norm(&svd, &stat_rhs, 1e-13, &mut lam_scaled);
            out_sol[..n].copy_from_slice(&z_sub);
            for ci in 0..k {
                out_sol[n + ci] = lam_scaled[ci] * col_s[ci];
            }
        }
        if out_sol[..n + k].iter().any(|v| !v.is_finite()) {
            return Err("non-finite values in nullspace subproblem".to_string());
        }
        Ok(())
    }

    fn scatter_ws_lambda(&self, g_scale: f64, ws: &mut OnlineWorkspace) {
        let n = self.raw.n;
        ws.lambda.fill(0.0);
        for (pos, &r_idx) in ws.working_set.iter().enumerate() {
            let mut lv = ws.kkt_sol[n + pos];
            if !ws.locked_eq[r_idx]
                && lv < 0.0
                && lv * self.a_row_norms[r_idx].max(1.0) >= -1e-10 * g_scale
            {
                lv = 0.0;
            }
            ws.lambda[r_idx] = lv;
        }
    }

    pub(crate) fn polish_subproblem_solution(
        &self,
        h_mat: &[f64],
        g_vec: &[f64],
        rhs_vec: &[f64],
        g_scale: f64,
        ws: &mut OnlineWorkspace,
    ) {
        let n = self.raw.n;
        self.scatter_ws_lambda(g_scale, ws);
        let pre_kkt = self.eval_subproblem_kkt_scaled(
            h_mat,
            g_vec,
            rhs_vec,
            &ws.z,
            &ws.lambda,
            &ws.locked_eq,
        );
        if pre_kkt <= 1e-14 {
            return;
        }

        ws.z_bak.copy_from_slice(&ws.z);
        ws.lam_bak.copy_from_slice(&ws.lambda);
        ws.ws_copy.clear();
        ws.ws_copy.extend_from_slice(&ws.working_set);
        ws.eq_res.clear();
        for &r in &ws.ws_copy {
            ws.eq_res.push(rhs_vec[r]);
        }
        for i in 0..n {
            ws.neg_grad[i] = -g_vec[i];
        }

        if self
            .solve_kkt_subproblem_ws(h_mat, None, f64::INFINITY, g_scale, ws)
            .is_ok()
        {
            ws.z.copy_from_slice(&ws.kkt_sol[..n]);
            self.scatter_ws_lambda(g_scale, ws);
            if self.eval_subproblem_kkt_scaled(
                h_mat,
                g_vec,
                rhs_vec,
                &ws.z,
                &ws.lambda,
                &ws.locked_eq,
            ) < pre_kkt
            {
                return;
            }
        }
        ws.z.copy_from_slice(&ws.z_bak);
        ws.lambda.copy_from_slice(&ws.lam_bak);
    }

    /// Exact Carathéodory conical support reduction: eliminates linearly dependent columns along
    /// exact nullspace directions `A_supp^T v = 0` until `supp` has full column rank (`<= n`).
    pub(crate) fn caratheodory_reduce_support(
        &self,
        supp: &mut Vec<usize>,
        lam_tilde: &mut Vec<f64>,
    ) {
        let n = self.raw.n;
        loop {
            let ks = supp.len();
            if ks == 0 {
                break;
            }
            let mut ats = vec![0.0f64; n * ks];
            for (ci, &r_idx) in supp.iter().enumerate() {
                let inv_n = 1.0 / self.a_row_norms[r_idx].max(1e-30);
                for i in 0..n {
                    ats[i * ks + ci] = self.raw.a[r_idx * n + i] * inv_n;
                }
            }
            let qr = pivoted_qr(&ats, n, ks, 1e-13);
            let r = qr.rank;
            if r >= ks {
                break;
            }

            let mut v_perm = vec![0.0f64; ks];
            v_perm[r] = -1.0;
            let mut ok = true;
            for i in (0..r).rev() {
                let mut s = qr.qr[i * ks + r];
                for j in (i + 1)..r {
                    s = fmadd(-qr.qr[i * ks + j], v_perm[j], s);
                }
                let diag = qr.qr[i * ks + i];
                if !diag.is_finite() || diag.abs() <= 1e-15 {
                    ok = false;
                    break;
                }
                v_perm[i] = s / diag;
            }
            if !ok {
                supp.pop();
                lam_tilde.pop();
                continue;
            }
            let mut v = vec![0.0f64; ks];
            for p_i in 0..ks {
                v[qr.perm[p_i]] = v_perm[p_i];
            }

            if r > 0 {
                let q_mat = qr_extract_q(&qr);
                for _ in 0..2 {
                    let mut res = vec![0.0f64; n];
                    for i in 0..n {
                        let (mut p, mut s) = (0.0f64, 0.0f64);
                        for ci in 0..ks {
                            eft_acc(&mut p, &mut s, ats[i * ks + ci], v[ci]);
                        }
                        res[i] = -(p + s);
                    }
                    let mut dv_p = vec![0.0f64; r];
                    for i in (0..r).rev() {
                        let mut s = (0..n).fold(0.0, |acc, row_i| {
                            fmadd(q_mat[row_i * n + i], res[row_i], acc)
                        });
                        for j in (i + 1)..r {
                            s = fmadd(-qr.qr[i * ks + j], dv_p[j], s);
                        }
                        dv_p[i] = s / qr.qr[i * ks + i];
                    }
                    for p_i in 0..r {
                        v[qr.perm[p_i]] += dv_p[p_i];
                    }
                }
            }

            let v_inf = v.iter().fold(0.0f64, |m, &val| m.max(val.abs()));
            if v_inf <= 1e-15 {
                let drop_c = qr.perm[r];
                supp.remove(drop_c);
                lam_tilde.remove(drop_c);
                continue;
            }
            if !(0..ks).any(|ci| !self.is_eq[supp[ci]] && v[ci].abs() > 1e-13 * v_inf) {
                let drop_c = qr.perm[r];
                let scale = lam_tilde[drop_c] / (-v[drop_c]);
                for ci in 0..ks {
                    lam_tilde[ci] += scale * v[ci];
                }
                supp.remove(drop_c);
                lam_tilde.remove(drop_c);
                continue;
            }
            if !(0..ks).any(|ci| !self.is_eq[supp[ci]] && v[ci] < -1e-13 * v_inf) {
                for val in &mut v {
                    *val = -*val;
                }
            }
            let (mut best_c, mut min_step) = (usize::MAX, f64::INFINITY);
            for ci in 0..ks {
                if !self.is_eq[supp[ci]] && v[ci] < -1e-13 * v_inf {
                    let step = lam_tilde[ci].max(0.0) / (-v[ci]);
                    if step < min_step {
                        min_step = step;
                        best_c = ci;
                    }
                }
            }
            if best_c == usize::MAX || !min_step.is_finite() {
                break;
            }
            for ci in 0..ks {
                lam_tilde[ci] += min_step * v[ci];
                if !self.is_eq[supp[ci]] && lam_tilde[ci] < 0.0 {
                    lam_tilde[ci] = 0.0;
                }
            }
            supp.remove(best_c);
            lam_tilde.remove(best_c);
        }
    }
}
