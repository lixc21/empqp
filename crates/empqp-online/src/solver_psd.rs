//! Phase-I Farkas-certified feasibility, strict `<= 1e-9` KKT finalization, and canonical LP / PSD-QP solvers.
//!
//! # Architectural Boundary
//! Implements primal feasibility initialization, terminal KKT residual polishing, and non-strictly-convex
//! fixed-parameter solvers on [`crate::solver::OnlineSolver`]. Certifies infeasibility directly in original
//! coordinates via nonnegative Farkas rays and resolves dual degeneracy or over-determined Haar vertices
//! via Carathéodory reduction and nonnegative dual LP rescue so optimal solutions satisfy `<= 1e-9` scaled KKT.
//!
//! # Key Types
//! - Extends [`crate::solver::OnlineSolver`] with feasibility, finalization, and LP/PSD-QP methods returning
//!   [`crate::solver::OnlineSolution`] and [`crate::solver::OnlineStatus`].
//!
//! # Core Functions & Data Flow
//! - `OnlineSolver::find_feasible_point_ws` & `OnlineSolver::verify_orig_farkas_ray`: Unit-2-norm scaled
//!   Phase-I Simplex feasibility solver with QR + EFT-IR equality projection and exact Farkas certification.
//! - `OnlineSolver::finalize_solution_ws` & `solve_nonneg_dual_rescue_lp`: Verify original-space KKT residuals
//!   (`verify_kkt_orig`) and run dual-cone LP polish whenever multiplier cancellation exceeds `1e-9`.
//! - `OnlineSolver::solve_fixed_lp_canonical_ws` & `OnlineSolver::solve_psd_qp_canonical_ws`: Compute canonical
//!   minimum-Euclidean-norm optimizers on optimal LP and PSD-QP primal faces.

use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::eft::eft_dot_value;
use empqp_core::linalg::{
    cholesky_lower, estimate_cond2_from_chol, jacobi_svd, pivoted_qr, qr_extract_q, qr_solve_ls,
    verify_kkt_orig, KktResiduals, RowEquilibratedKktSolver,
};
use empqp_core::lp::{solve_fixed_lp_with_deadline, DualSimplexLp, LpStatus};
use empqp_core::types::{MpqpRaw, ProblemClass};

use crate::kkt_subproblem::{eft_acc, eft_sub_dot};
use crate::solver::{safe_l2_norm, EqReducedOnline, OnlineSolver, OnlineStatus, OnlineWorkspace};

#[inline]
fn lp_face_row<'a>(
    raw: &'a MpqpRaw,
    a_row_norms: &[f64],
    is_eq: &[bool],
    r: usize,
    g_th: &'a [f64],
    g_nrm: f64,
) -> (&'a [f64], f64, bool) {
    let n = raw.n;
    if r < raw.m {
        (&raw.a[r * n..(r + 1) * n], a_row_norms[r], is_eq[r])
    } else {
        (g_th, g_nrm, true)
    }
}

#[inline]
fn lp_face_rhs(m: usize, r: usize, rhs_th: &[f64], obj: f64) -> f64 {
    if r < m {
        rhs_th[r]
    } else {
        obj
    }
}

impl OnlineSolver {
    /// Phase-I LP checking primal feasibility of `A_ineq z <= rhs_th, A_eq z = rhs_eq` with true
    /// unit-2-norm scaling (`1.0 / nrm`), original-space Farkas certification, and QR+EFT-IR projection.
    pub(crate) fn find_feasible_point_ws(
        &self,
        rhs_th: &[f64],
        deadline: Option<Instant>,
    ) -> (OnlineStatus, Option<Vec<f64>>) {
        let (n, m) = (self.raw.n, self.raw.m);
        if m == 0 {
            return (OnlineStatus::Optimal, Some(vec![0.0; n]));
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return (OnlineStatus::NumericalError, None);
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum OrigFeasState {
            Feasible,
            Violated,
            NonFinite,
        }
        let check_orig_feas = |z_c: &[f64], tol_rel: f64| -> OrigFeasState {
            if !z_c.iter().all(|v| v.is_finite()) {
                return OrigFeasState::NonFinite;
            }
            let mut any_nonfinite = false;
            let mut any_violated = false;
            for i in 0..m {
                if !rhs_th[i].is_finite() {
                    return OrigFeasState::NonFinite;
                }
                let a_row = &self.raw.a[i * n..(i + 1) * n];
                let az = eft_dot_value(a_row, z_c);
                let mut row_dot_abs = 0.0f64;
                for j in 0..n {
                    row_dot_abs += a_row[j].abs() * z_c[j].abs();
                }
                if !az.is_finite() || !row_dot_abs.is_finite() {
                    any_nonfinite = true;
                    continue;
                }
                let tol_bound = tol_rel * (1.0 + rhs_th[i].abs() + row_dot_abs);
                if !tol_bound.is_finite() {
                    any_nonfinite = true;
                    continue;
                }
                let diff = az - rhs_th[i];
                if !diff.is_finite() {
                    any_nonfinite = true;
                    continue;
                }
                let viol = if self.is_eq[i] {
                    diff.abs()
                } else {
                    diff.max(0.0)
                };
                if !viol.is_finite() {
                    any_nonfinite = true;
                    continue;
                }
                if viol > tol_bound {
                    any_violated = true;
                }
            }
            if any_nonfinite {
                OrigFeasState::NonFinite
            } else if any_violated {
                OrigFeasState::Violated
            } else {
                OrigFeasState::Feasible
            }
        };
        let z_zero = vec![0.0; n];
        match check_orig_feas(&z_zero, 1e-12) {
            OrigFeasState::Feasible => return (OnlineStatus::Optimal, Some(z_zero)),
            OrigFeasState::NonFinite => return (OnlineStatus::NumericalError, None),
            OrigFeasState::Violated => {}
        }

        let rhs_scale = 1.0 + rhs_th.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let (mut norm_rhs_scale, d) = (1.0f64, n + 1);
        let mut c = vec![0.0; d];
        c[n] = 1.0;

        let mut lp_a = Vec::with_capacity((m + 2 * n + 2) * d);
        let mut lp_b = Vec::with_capacity(m + 2 * n + 2);
        let mut row_meta: Vec<(usize, f64, f64)> = Vec::with_capacity(m + self.raw.n_eq);
        for i in 0..m {
            let (row, nrm, row_s) = (
                &self.raw.a[i * n..(i + 1) * n],
                self.a_row_norms[i],
                1.0 + rhs_th[i].abs(),
            );
            if !nrm.is_finite() {
                return (OnlineStatus::NumericalError, None);
            }
            if nrm == 0.0 {
                if (self.is_eq[i] && rhs_th[i].abs() > 1e-10 * row_s)
                    || (!self.is_eq[i] && rhs_th[i] < -1e-10 * row_s)
                {
                    return (OnlineStatus::Infeasible, None);
                }
                continue;
            }
            let inv_s = 1.0 / nrm;
            let rhs_scaled = if inv_s.is_finite() {
                rhs_th[i] * inv_s
            } else {
                rhs_th[i] / nrm
            };
            if !rhs_scaled.is_finite() {
                if !self.is_eq[i] && rhs_th[i] > 0.0 {
                    continue;
                }
                return (OnlineStatus::NumericalError, None);
            }
            if self.is_eq[i] || rhs_th[i] < 0.0 {
                norm_rhs_scale = norm_rhs_scale.max(rhs_scaled.abs());
            }
            for &sgn in if self.is_eq[i] {
                &[1.0f64, -1.0][..]
            } else {
                &[1.0f64][..]
            } {
                if inv_s.is_finite() {
                    for &v in row {
                        lp_a.push(sgn * v * inv_s);
                    }
                } else {
                    for &v in row {
                        lp_a.push(sgn * (v / nrm));
                    }
                }
                lp_a.push(-1.0);
                lp_b.push(sgn * rhs_scaled);
                row_meta.push((i, sgn, nrm));
            }
        }
        lp_a.extend(std::iter::repeat_n(0.0, n));
        lp_a.push(-1.0);
        lp_b.push(1.0);
        let n_real_rows = lp_b.len();
        let n_constr_rows = row_meta.len();

        const MAX_Z_BOX: f64 = 1e100;
        let b0 = (1e4 * norm_rhs_scale).clamp(1e4, MAX_Z_BOX);
        let b1 = (1e8 * norm_rhs_scale.max(rhs_scale)).clamp(1e12, MAX_Z_BOX);
        let mut boxes = vec![b0];
        if b1 > b0 * 1.5 {
            boxes.push(b1);
        }
        let mut lp = DualSimplexLp::empty();
        let mut attempt = 0usize;
        while attempt < boxes.len() {
            let big_box = boxes[attempt];
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return (OnlineStatus::NumericalError, None);
            }
            // Exact power-of-two joint rescaling `(z, s) = z_scale * (z_tilde, s_tilde)` whenever
            // `big_box > 1e12` keeps both `a_r` and slack column `-1.0` O(1) while scaling only
            // real constraint RHS `b_try[r] /= z_scale` (preserving `-s_tilde <= 1.0` on the last row).
            let z_scale = if big_box > 1e12 {
                let exp_bits = ((big_box.to_bits() >> 52) & 0x7ff) as i32;
                let shift = (exp_bits - 1023 - 20).clamp(0, 300);
                f64::from_bits(((1023 + shift) as u64) << 52)
            } else {
                1.0
            };
            let box_scaled = big_box / z_scale;
            let (mut a_try, mut b_try) = (lp_a.clone(), lp_b.clone());
            if z_scale != 1.0 {
                let inv_zs = 1.0 / z_scale;
                for r in 0..n_constr_rows {
                    b_try[r] *= inv_zs;
                }
            }
            for j in 0..n {
                for &sgn in &[1.0f64, -1.0] {
                    for k in 0..d {
                        a_try.push(if k == j { sgn } else { 0.0 });
                    }
                    b_try.push(box_scaled);
                }
            }
            lp.reset_in_place(d, &c, &a_try, &b_try);
            lp.set_deadline(deadline);
            let cert = lp.solve();
            match cert.status {
                LpStatus::Optimal => {
                    let z_cand: Vec<f64> = cert.x[0..n].iter().map(|&v| v * z_scale).collect();
                    let eff_obj = cert.objective * z_scale;
                    let feas_strict = if eff_obj.is_finite() {
                        check_orig_feas(&z_cand, 1e-10)
                    } else {
                        OrigFeasState::NonFinite
                    };
                    if (eff_obj <= 1e-11 || cert.objective <= 1e-11)
                        && feas_strict == OrigFeasState::Feasible
                    {
                        return (OnlineStatus::Optimal, Some(z_cand));
                    }
                    let box_active = cert.y[n_real_rows..]
                        .iter()
                        .any(|&yi| yi > 1e-15 || yi * box_scaled > 1e-12);
                    if !box_active && eff_obj.is_finite() && eff_obj > 0.0 {
                        let mut y_orig = vec![0.0f64; m];
                        for (lp_r, &(orig_i, sgn, nrm)) in row_meta.iter().enumerate() {
                            let yk = cert.y[lp_r].max(0.0);
                            if yk > 0.0 {
                                y_orig[orig_i] += (sgn * yk) / nrm;
                            }
                        }
                        if self.verify_orig_farkas_ray(&y_orig, rhs_th) {
                            return (OnlineStatus::Infeasible, None);
                        }
                    }
                    if feas_strict == OrigFeasState::NonFinite {
                        return (OnlineStatus::NumericalError, None);
                    }
                    if (eff_obj <= 1e-6 || cert.objective <= 1e-6)
                        && check_orig_feas(&z_cand, 1e-5) == OrigFeasState::Feasible
                    {
                        let mut z_proj = z_cand.clone();
                        if self.project_gray_feasible(&mut z_proj, rhs_th)
                            && check_orig_feas(&z_proj, 5e-10) == OrigFeasState::Feasible
                        {
                            return (OnlineStatus::Optimal, Some(z_proj));
                        }
                        if check_orig_feas(&z_cand, 5e-10) == OrigFeasState::Feasible {
                            return (OnlineStatus::Optimal, Some(z_cand));
                        }
                    }
                    if box_active && attempt + 1 == boxes.len() && big_box < MAX_Z_BOX {
                        let next_box = (big_box * 1e6).min(MAX_Z_BOX);
                        if next_box > big_box {
                            boxes.push(next_box);
                        }
                    }
                    if box_active && attempt + 1 == boxes.len() {
                        return (OnlineStatus::NumericalError, None);
                    }
                    if !box_active {
                        if cert.objective > 1e-10 && eff_obj > 1e-10 {
                            return (OnlineStatus::Infeasible, None);
                        }
                        return match check_orig_feas(&z_cand, 1e-9) {
                            OrigFeasState::Feasible => (OnlineStatus::Optimal, Some(z_cand)),
                            OrigFeasState::NonFinite => (OnlineStatus::NumericalError, None),
                            OrigFeasState::Violated => (OnlineStatus::Infeasible, None),
                        };
                    }
                }
                LpStatus::Infeasible => return (OnlineStatus::Infeasible, None),
                _ => return (OnlineStatus::NumericalError, None),
            }
            attempt += 1;
        }
        (OnlineStatus::NumericalError, None)
    }

    pub(crate) fn verify_orig_farkas_ray(&self, y_orig: &[f64], rhs_th: &[f64]) -> bool {
        let (n, m) = (self.raw.n, self.raw.m);
        let (mut w_norm, mut s_ray) = (0.0f64, 0.0f64);
        let (mut y_nz, mut b_nz, mut idx_nz) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &yi) in y_orig.iter().enumerate().take(m) {
            if !self.is_eq[i] && yi < -1e-14 {
                return false;
            }
            let ay = yi.abs();
            if ay > 0.0 {
                w_norm += ay * self.a_row_norms[i];
                s_ray += ay * (1.0 + rhs_th[i].abs() + self.a_row_norms[i]);
                y_nz.push(yi);
                b_nz.push(rhs_th[i]);
                idx_nz.push(i);
            }
        }
        if !w_norm.is_finite() || w_norm <= 0.0 {
            return false;
        }
        let mut g_vec = vec![0.0f64; n];
        for j in 0..n {
            let col_a: Vec<f64> = idx_nz.iter().map(|&i| self.raw.a[i * n + j]).collect();
            g_vec[j] = eft_dot_value(&col_a, &y_nz);
        }
        let g_norm = safe_l2_norm(&g_vec);
        g_norm.is_finite()
            && g_norm <= 1e-11 * w_norm
            && eft_dot_value(&y_nz, &b_nz) < -1e-12 * s_ray
    }

    fn project_gray_feasible(&self, z: &mut [f64], rhs_th: &[f64]) -> bool {
        let (n, m) = (self.raw.n, self.raw.m);
        let mut cands: Vec<(f64, usize)> = Vec::new();
        for i in 0..m {
            if !self.a_row_norms[i].is_finite() || !(self.a_row_norms[i] > 1e-14) {
                continue;
            }
            let row_s = self.row_feas_scale(i, rhs_th[i], z);
            if !row_s.is_finite() {
                continue;
            }
            let diff = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], z) - rhs_th[i];
            if self.is_eq[i] {
                cands.push((f64::NEG_INFINITY, i));
            } else if diff.is_finite() && diff >= -1e-8 * row_s {
                cands.push((-diff / row_s, i));
            }
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut rows, mut at) = (Vec::with_capacity(n), Vec::new());
        for &(_, r_idx) in &cands {
            if rows.len() >= n {
                break;
            }
            let k_try = rows.len() + 1;
            at.resize(n * k_try, 0.0);
            for (c, &ri) in rows.iter().chain(std::iter::once(&r_idx)).enumerate() {
                let inv_n = 1.0 / self.a_row_norms[ri];
                for j in 0..n {
                    at[j * k_try + c] = self.raw.a[ri * n + j] * inv_n;
                }
            }
            if pivoted_qr(&at, n, k_try, 1e-12).rank == k_try {
                rows.push(r_idx);
            }
        }
        if rows.is_empty() {
            return false;
        }
        let k = rows.len();
        let mut at_f = vec![0.0f64; n * k];
        for (c, &ri) in rows.iter().enumerate() {
            let inv_n = 1.0 / self.a_row_norms[ri];
            for j in 0..n {
                at_f[j * k + c] = self.raw.a[ri * n + j] * inv_n;
            }
        }
        let qr = pivoted_qr(&at_f, n, k, 1e-13);
        if qr.rank < k {
            return false;
        }
        let (q_full, mut y) = (qr_extract_q(&qr), vec![0.0f64; k]);
        for _ in 0..3 {
            for i in 0..k {
                let r_id = rows[qr.perm[i]];
                let mut s = eft_sub_dot(rhs_th[r_id], &self.raw.a[r_id * n..(r_id + 1) * n], z)
                    / self.a_row_norms[r_id];
                for j in 0..i {
                    s = fmadd(-qr.qr[j * k + i], y[j], s);
                }
                let diag = qr.qr[i * k + i];
                if !diag.is_finite() || diag.abs() <= 1e-15 {
                    return false;
                }
                y[i] = s / diag;
            }
            for j in 0..n {
                let dz = (0..k).fold(0.0, |acc, i| fmadd(q_full[j * n + i], y[i], acc));
                if !dz.is_finite() {
                    return false;
                }
                z[j] += dz;
            }
        }
        true
    }

    fn eval_supp_kkt(
        &self,
        theta: &[f64],
        z_cand: &[f64],
        supp: &[usize],
        lam_vals: &[f64],
        s_d: f64,
    ) -> (Vec<f64>, KktResiduals) {
        let mut lam_full = vec![0.0f64; self.raw.m];
        for (pos, &r_idx) in supp.iter().enumerate() {
            let mut lv = lam_vals[pos];
            if !self.is_eq[r_idx]
                && lv < 0.0
                && lv * self.a_row_norms[r_idx].max(1.0) >= -1e-9 * s_d
            {
                lv = 0.0;
            }
            lam_full[r_idx] = lv;
        }
        let kkt = verify_kkt_orig(&self.raw, theta, z_cand, &lam_full);
        (lam_full, kkt)
    }

    pub(crate) fn finalize_solution_ws(
        &self,
        theta: &[f64],
        status: OnlineStatus,
        iterations: usize,
        ws: &mut OnlineWorkspace,
    ) -> (OnlineStatus, f64, f64, usize) {
        let n = self.raw.n;
        if status != OnlineStatus::Optimal {
            ws.z.fill(0.0);
            ws.lambda.fill(0.0);
            ws.active_out.clear();
            let obj = if status == OnlineStatus::Unbounded {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            return (status, obj, f64::INFINITY, iterations);
        }

        let mut kkt = verify_kkt_orig(&self.raw, theta, &ws.z, &ws.lambda);
        if kkt.max_scaled > 1e-9 && !ws.is_expired() {
            ws.z_bak.copy_from_slice(&ws.z);
            ws.lam_bak.copy_from_slice(&ws.lambda);
            let mut cand_sets: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            for cset in &mut cand_sets {
                for &eq_u32 in &self.raw.eq {
                    let r = eq_u32 as usize;
                    if self.is_row_independent_qr(cset, r, &mut ws.qr_scratch) {
                        cset.push(r);
                    }
                }
            }
            for &r in &ws.working_set {
                if !cand_sets[0].contains(&r)
                    && self.is_row_independent_qr(&cand_sets[0], r, &mut ws.qr_scratch)
                {
                    cand_sets[0].push(r);
                }
            }
            for (i, &is_e) in self.is_eq.iter().enumerate() {
                if !is_e && cand_sets[1].len() < n {
                    let az = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z_bak);
                    if (ws.rhs_th[i] - az).abs() <= 1e-6 * kkt.s_p
                        && ws.lam_bak[i] * self.a_row_norms[i].max(1.0) >= -1e-9 * kkt.s_d
                        && self.is_row_independent_qr(&cand_sets[1], i, &mut ws.qr_scratch)
                    {
                        cand_sets[1].push(i);
                    }
                }
            }
            let neg_g: Vec<f64> = ws.g_th.iter().map(|&v| -v).collect();
            for cset in &cand_sets {
                if cset.is_empty() && self.raw.n_eq > 0 {
                    continue;
                }
                let rhs_d: Vec<f64> = cset.iter().map(|&r| ws.rhs_th[r]).collect();
                let mut sol_buf = vec![0.0f64; n + cset.len()];
                if self.solve_eq_kkt_direct(&self.h_sym, cset, &neg_g, &rhs_d, &mut sol_buf) {
                    let (lam_try, kkt_try) =
                        self.eval_supp_kkt(theta, &sol_buf[..n], cset, &sol_buf[n..], kkt.s_d);
                    if kkt_try.max_scaled < kkt.max_scaled {
                        ws.z.copy_from_slice(&sol_buf[..n]);
                        ws.lambda.copy_from_slice(&lam_try);
                        kkt = kkt_try;
                    }
                }
                if self.class == ProblemClass::PositiveSemidefiniteQp
                    && kkt.max_scaled > 1e-11
                    && self.solve_psd_reduced_kkt_direct(cset, &neg_g, &rhs_d, &mut sol_buf)
                {
                    let (lam_try, kkt_try) =
                        self.eval_supp_kkt(theta, &sol_buf[..n], cset, &sol_buf[n..], kkt.s_d);
                    if kkt_try.max_scaled < kkt.max_scaled {
                        ws.z.copy_from_slice(&sol_buf[..n]);
                        ws.lambda.copy_from_slice(&lam_try);
                        kkt = kkt_try;
                    }
                }
                if kkt.max_scaled <= 1e-11 {
                    break;
                }
            }
            if kkt.max_scaled > 1e-9 && kkt.primal <= 1e-7 && !ws.is_expired() {
                if let Some((z_lp, lam_lp, kkt_lp)) =
                    self.solve_nonneg_dual_rescue_lp(theta, &ws.z, kkt.s_p, kkt.s_d, ws)
                {
                    if kkt_lp.max_scaled < kkt.max_scaled {
                        ws.z.copy_from_slice(&z_lp);
                        ws.lambda.copy_from_slice(&lam_lp);
                        kkt = kkt_lp;
                    }
                }
            }
        }

        ws.active_out.clear();
        for (i, &is_e) in self.is_eq.iter().enumerate() {
            if !is_e {
                let row_s = self.row_feas_scale(i, ws.rhs_th[i], &ws.z);
                if row_s.is_finite()
                    && (ws.rhs_th[i] - eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &ws.z)).abs()
                        <= 1e-8 * row_s.max(1.0)
                    && ws.lambda[i] > 1e-11 * kkt.s_d
                {
                    ws.active_out.push(i);
                }
            }
        }
        let obj = self.raw.eval_objective(&ws.z, theta);
        let ok = ws.z.iter().all(|v| v.is_finite())
            && ws.lambda.iter().all(|v| v.is_finite())
            && obj.is_finite()
            && kkt.max_scaled.is_finite()
            && kkt.max_scaled <= 1e-9;
        if ok {
            (OnlineStatus::Optimal, obj, kkt.max_scaled, iterations)
        } else {
            ws.z.fill(0.0);
            ws.lambda.fill(0.0);
            ws.active_out.clear();
            (
                OnlineStatus::NumericalError,
                f64::INFINITY,
                f64::INFINITY,
                iterations,
            )
        }
    }

    fn solve_psd_reduced_kkt_direct(
        &self,
        cset: &[usize],
        neg_g: &[f64],
        rhs_d: &[f64],
        out: &mut [f64],
    ) -> bool {
        let (n, k) = (self.raw.n, cset.len());
        if n == 0 || out.len() != n + k {
            return false;
        }
        let h_max = self.h_sym.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let h_scale_up = if h_max > 0.0 && h_max.is_finite() {
            let exp_bits = ((h_max.to_bits() >> 52) & 0x7ff) as i32;
            let shift = if exp_bits == 0 {
                1022
            } else {
                (1023 - exp_bits).clamp(-1022, 1022)
            };
            f64::from_bits(((1023 + shift) as u64) << 52)
        } else {
            1.0
        };

        let s_rows = n + k;
        let mut s_mat = vec![0.0f64; s_rows * n];
        for i in 0..n {
            for j in 0..n {
                s_mat[i * n + j] = self.h_sym[i * n + j] * h_scale_up;
            }
        }
        for (ri, &orig_r) in cset.iter().enumerate() {
            let nrm = self.a_row_norms[orig_r];
            if !nrm.is_finite() || !(nrm > 0.0) {
                return false;
            }
            for j in 0..n {
                s_mat[(n + ri) * n + j] = self.raw.a[orig_r * n + j] / nrm;
            }
        }
        let svd = jacobi_svd(&s_mat, s_rows, n);
        let s0 = svd.s.first().copied().unwrap_or(0.0);
        if !s0.is_finite() || !(s0 > 0.0) {
            return false;
        }
        let sv_tol = ((n as f64) * 4.0 * f64::EPSILON).clamp(1e-15, 1e-13) * s0;
        let r_u = svd.s.iter().filter(|&&sv| sv > sv_tol).count();
        if r_u == 0 {
            return false;
        }
        let mut u_mat = vec![0.0f64; n * r_u];
        for i in 0..n {
            for j in 0..r_u {
                u_mat[i * r_u + j] = svd.v[i * n + j];
            }
        }

        let d_kkt = r_u + k;
        let mut hu_tmp = vec![0.0f64; n * r_u];
        for i in 0..n {
            for j in 0..r_u {
                let mut acc = 0.0f64;
                for l in 0..n {
                    acc = fmadd(self.h_sym[i * n + l], u_mat[l * r_u + j], acc);
                }
                hu_tmp[i * r_u + j] = acc;
            }
        }
        let mut h_u = vec![0.0f64; r_u * r_u];
        for i in 0..r_u {
            for j in 0..r_u {
                let mut acc = 0.0f64;
                for l in 0..n {
                    acc = fmadd(u_mat[l * r_u + i], hu_tmp[l * r_u + j], acc);
                }
                h_u[i * r_u + j] = acc;
            }
        }
        let mut kkt_u = vec![0.0f64; d_kkt * d_kkt];
        for i in 0..r_u {
            for j in 0..r_u {
                kkt_u[i * d_kkt + j] = 0.5 * h_u[i * r_u + j] + 0.5 * h_u[j * r_u + i];
            }
        }
        for (ri, &orig_r) in cset.iter().enumerate() {
            let a_row = &self.raw.a[orig_r * n..(orig_r + 1) * n];
            for j in 0..r_u {
                let mut acc = 0.0f64;
                for l in 0..n {
                    acc = fmadd(a_row[l], u_mat[l * r_u + j], acc);
                }
                kkt_u[j * d_kkt + (r_u + ri)] = acc;
                kkt_u[(r_u + ri) * d_kkt + j] = acc;
            }
        }
        let Ok(solver) = RowEquilibratedKktSolver::factor(&kkt_u, d_kkt) else {
            return false;
        };
        let mut rhs_u = vec![0.0f64; d_kkt];
        for j in 0..r_u {
            let mut acc = 0.0f64;
            for i in 0..n {
                acc = fmadd(u_mat[i * r_u + j], neg_g[i], acc);
            }
            rhs_u[j] = acc;
        }
        rhs_u[r_u..d_kkt].copy_from_slice(rhs_d);
        let mut sol_u = vec![0.0f64; d_kkt];
        if solver.solve_with_eft_ir(&rhs_u, &mut sol_u, 4).is_err()
            || !sol_u.iter().all(|v| v.is_finite())
        {
            return false;
        }
        for i in 0..n {
            let mut acc = 0.0f64;
            for j in 0..r_u {
                acc = fmadd(u_mat[i * r_u + j], sol_u[j], acc);
            }
            if !acc.is_finite() {
                return false;
            }
            out[i] = acc;
        }
        out[n..n + k].copy_from_slice(&sol_u[r_u..d_kkt]);
        true
    }

    fn solve_nonneg_dual_rescue_lp(
        &self,
        theta: &[f64],
        z: &[f64],
        s_p: f64,
        s_d: f64,
        ws: &OnlineWorkspace,
    ) -> Option<(Vec<f64>, Vec<f64>, KktResiduals)> {
        let (n, m) = (self.raw.n, self.raw.m);
        let mut tight: Vec<usize> = Vec::new();
        for i in 0..m {
            if !self.a_row_norms[i].is_finite() || !(self.a_row_norms[i] > 1e-14) {
                continue;
            }
            let row_s = self.row_feas_scale(i, ws.rhs_th[i], z);
            let row_tol = 1e-6 * row_s.max(1e-7 * s_p);
            let res = (ws.rhs_th[i] - eft_dot_value(&self.raw.a[i * n..(i + 1) * n], z)).abs();
            if !row_s.is_finite() || !row_tol.is_finite() || !res.is_finite() {
                return None;
            }
            if self.is_eq[i] || res <= row_tol {
                tight.push(i);
            }
        }
        let k = tight.len();
        if k == 0 {
            return None;
        }

        let compute_neg_grad = |z_pt: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let (mut p, mut s) = (ws.g_th[i], 0.0f64);
                    for j in 0..n {
                        eft_acc(&mut p, &mut s, self.h_sym[i * n + j], z_pt[j]);
                    }
                    -(p + s)
                })
                .collect()
        };
        let neg_grad = compute_neg_grad(z);
        let inv_nrms: Vec<f64> = tight
            .iter()
            .map(|&r| 1.0 / self.a_row_norms[r].max(1e-30))
            .collect();
        let d = k + 1;
        let mut c = vec![0.0f64; d];
        c[k] = 1.0;

        let mut lp_a = Vec::with_capacity((2 * n + 2 * k + 2) * d);
        let mut lp_b = Vec::with_capacity(2 * n + 2 * k + 2);
        for j in 0..n {
            for &sgn in &[1.0f64, -1.0] {
                for (ci, &r_idx) in tight.iter().enumerate() {
                    lp_a.push(sgn * self.raw.a[r_idx * n + j] * inv_nrms[ci]);
                }
                lp_a.push(-1.0);
                lp_b.push(sgn * neg_grad[j]);
            }
        }
        let grad_inf = neg_grad.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        let (mut best_cert, mut lp) = (None, DualSimplexLp::empty());
        for &mult in &[1e4_f64, 1e9_f64] {
            let big = (mult * grad_inf.max(s_d)).clamp(1e4, 1e13);
            let (mut a_try, mut b_try) = (lp_a.clone(), lp_b.clone());
            for (ci, &r_idx) in tight.iter().enumerate() {
                for &(sgn, bound) in &[
                    (-1.0f64, if self.is_eq[r_idx] { big } else { 0.0 }),
                    (1.0, big),
                ] {
                    for col in 0..d {
                        a_try.push(if col == ci { sgn } else { 0.0 });
                    }
                    b_try.push(bound);
                }
            }
            for &(sgn, bound) in &[(-1.0f64, 0.0), (1.0, big)] {
                for col in 0..d {
                    a_try.push(if col == k { sgn } else { 0.0 });
                }
                b_try.push(bound);
            }
            lp.reset_in_place(d, &c, &a_try, &b_try);
            lp.set_deadline(ws.deadline);
            let cert = lp.solve();
            if cert.status == LpStatus::Optimal {
                let hit_cap = cert.x[..k].iter().any(|&v| v.abs() > 0.9 * big);
                best_cert = Some(cert);
                if !hit_cap {
                    break;
                }
            }
        }
        let cert = best_cert?;

        let (mut best_z, mut best_lam) = (z.to_vec(), vec![0.0f64; m]);
        let (mut supp, mut lam_tilde) = (Vec::new(), Vec::new());
        for (ci, &r_idx) in tight.iter().enumerate() {
            let xt = if self.is_eq[r_idx] {
                cert.x[ci]
            } else {
                cert.x[ci].max(0.0)
            };
            best_lam[r_idx] = xt * inv_nrms[ci];
            if self.is_eq[r_idx] || xt > 1e-13 * grad_inf.max(s_d) {
                supp.push(r_idx);
                lam_tilde.push(xt);
            }
        }
        let mut best_kkt = verify_kkt_orig(&self.raw, theta, &best_z, &best_lam);

        self.caratheodory_reduce_support(&mut supp, &mut lam_tilde);
        if supp.is_empty() || supp.len() > n {
            return Some((best_z, best_lam, best_kkt));
        }

        let neg_g: Vec<f64> = ws.g_th.iter().map(|&v| -v).collect();
        let rhs_d: Vec<f64> = supp.iter().map(|&r| ws.rhs_th[r]).collect();
        let mut sol_buf = vec![0.0f64; n + supp.len()];
        if self.solve_eq_kkt_direct(&self.h_sym, &supp, &neg_g, &rhs_d, &mut sol_buf) {
            let (lam_j, kkt_j) =
                self.eval_supp_kkt(theta, &sol_buf[..n], &supp, &sol_buf[n..], s_d);
            if kkt_j.max_scaled < best_kkt.max_scaled {
                best_z.copy_from_slice(&sol_buf[..n]);
                best_lam = lam_j;
                best_kkt = kkt_j;
            }
        }

        let ks = supp.len();
        let (mut cs, mut ats) = (vec![1.0f64; ks], vec![0.0f64; n * ks]);
        for (ci, &r_idx) in supp.iter().enumerate() {
            cs[ci] = 1.0 / self.a_row_norms[r_idx].max(1e-30);
            for i in 0..n {
                ats[i * ks + ci] = self.raw.a[r_idx * n + i] * cs[ci];
            }
        }
        let qr = pivoted_qr(&ats, n, ks, 1e-14);
        if qr.rank == ks {
            let z_ref = best_z.clone();
            let ng_ref = compute_neg_grad(&z_ref);
            let mut ls = vec![0.0f64; ks];
            if qr_solve_ls(&qr, &ng_ref, &mut ls).is_ok() {
                let mut lam_p: Vec<f64> = (0..ks).map(|ci| ls[ci] * cs[ci]).collect();
                let (mut res, mut dl) = (vec![0.0f64; n], vec![0.0f64; ks]);
                for _ in 0..4 {
                    for i in 0..n {
                        let (mut p, mut s) = (ng_ref[i], 0.0f64);
                        for (ci, &r_idx) in supp.iter().enumerate() {
                            eft_acc(&mut p, &mut s, -self.raw.a[r_idx * n + i], lam_p[ci]);
                        }
                        res[i] = p + s;
                    }
                    if qr_solve_ls(&qr, &res, &mut dl).is_ok() {
                        for ci in 0..ks {
                            lam_p[ci] += dl[ci] * cs[ci];
                        }
                    }
                }
                let (lam_pol, kkt_p) = self.eval_supp_kkt(theta, &z_ref, &supp, &lam_p, s_d);
                if kkt_p.max_scaled < best_kkt.max_scaled {
                    best_z = z_ref;
                    best_lam = lam_pol;
                    best_kkt = kkt_p;
                }
            }
        }
        Some((best_z, best_lam, best_kkt))
    }

    pub(crate) fn solve_fixed_lp_canonical_ws(
        &self,
        theta: &[f64],
        ws: &mut OnlineWorkspace,
    ) -> (OnlineStatus, f64, f64, usize) {
        if ws.deadline.is_some_and(|dl| Instant::now() >= dl) {
            return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
        }
        let (lp_st, z_lp, lam_lp, obj, iters) = solve_fixed_lp_with_deadline(
            self.raw.n,
            self.raw.m,
            &ws.g_th,
            &self.raw.a,
            &ws.rhs_th,
            &self.raw.eq,
            ws.deadline,
        );
        match lp_st {
            LpStatus::Optimal => {
                ws.z.copy_from_slice(&z_lp);
                ws.lambda.copy_from_slice(&lam_lp);
                self.project_lp_min_norm_on_optimal_face(theta, obj, ws);
                self.finalize_solution_ws(theta, OnlineStatus::Optimal, iters, ws)
            }
            LpStatus::Infeasible => {
                self.finalize_solution_ws(theta, OnlineStatus::Infeasible, iters, ws)
            }
            LpStatus::Unbounded => {
                self.finalize_solution_ws(theta, OnlineStatus::Unbounded, iters, ws)
            }
            LpStatus::IterationLimit | LpStatus::NumericalError => {
                self.finalize_solution_ws(theta, OnlineStatus::NumericalError, iters, ws)
            }
        }
    }

    fn project_lp_min_norm_on_optimal_face(
        &self,
        theta: &[f64],
        obj: f64,
        ws: &mut OnlineWorkspace,
    ) {
        let (n, m) = (self.raw.n, self.raw.m);
        if n <= 1 || ws.is_expired() {
            return;
        }
        let g_nrm = safe_l2_norm(&ws.g_th);
        let has_obj_eq = g_nrm.is_finite() && g_nrm > 1e-14;
        let m_tot = m + usize::from(has_obj_eq);

        let (mut lock_at, mut n_lock) = (Vec::with_capacity(n * (self.raw.n_eq + n + 1)), 0usize);
        for r in 0..m_tot {
            let (row, nrm, is_e) = lp_face_row(
                &self.raw,
                &self.a_row_norms,
                &self.is_eq,
                r,
                &ws.g_th,
                g_nrm,
            );
            if nrm > 1e-14 && (is_e || (r < m && ws.lambda[r] > 1e-10 * (1.0 + g_nrm))) {
                for &v in row {
                    lock_at.push(v / nrm);
                }
                n_lock += 1;
            }
        }
        if n_lock >= n {
            let mut at_mat = vec![0.0f64; n * n_lock];
            for c in 0..n_lock {
                for i in 0..n {
                    at_mat[i * n_lock + c] = lock_at[c * n + i];
                }
            }
            if pivoted_qr(&at_mat, n, n_lock, 1e-11).rank == n {
                return;
            }
        }

        let mut z_cur = ws.z.clone();
        let (mut wset, mut in_w) = (Vec::with_capacity(n), vec![false; m_tot]);
        let indep_with = |cur_w: &[usize], cand: usize, g_th: &[f64]| -> bool {
            let k = cur_w.len() + 1;
            let (rc, nc, _) =
                lp_face_row(&self.raw, &self.a_row_norms, &self.is_eq, cand, g_th, g_nrm);
            if k > n || nc <= 1e-14 {
                return false;
            }
            if k == 1 {
                return true;
            }
            let mut at = vec![0.0f64; n * k];
            for (c, &r) in cur_w.iter().enumerate() {
                let (rr, nr, _) =
                    lp_face_row(&self.raw, &self.a_row_norms, &self.is_eq, r, g_th, g_nrm);
                for i in 0..n {
                    at[i * k + c] = rr[i] / nr;
                }
            }
            for i in 0..n {
                at[i * k + (k - 1)] = rc[i] / nc;
            }
            pivoted_qr(&at, n, k, 1e-11).rank == k
        };

        if has_obj_eq && indep_with(&wset, m, &ws.g_th) {
            wset.push(m);
            in_w[m] = true;
        }
        for &eq_idx in &self.raw.eq {
            let r = eq_idx as usize;
            if !in_w[r] && indep_with(&wset, r, &ws.g_th) {
                wset.push(r);
                in_w[r] = true;
            }
        }
        for r in 0..m {
            if in_w[r] || wset.len() >= n {
                continue;
            }
            let (row, nrm, _) = lp_face_row(
                &self.raw,
                &self.a_row_norms,
                &self.is_eq,
                r,
                &ws.g_th,
                g_nrm,
            );
            let rhs_r = lp_face_rhs(m, r, &ws.rhs_th, obj);
            let row_s = self.row_feas_scale(r, rhs_r, &z_cur);
            if nrm > 1e-14
                && row_s.is_finite()
                && (rhs_r - eft_dot_value(row, &z_cur)).abs() <= 1e-9 * row_s
                && indep_with(&wset, r, &ws.g_th)
            {
                wset.push(r);
                in_w[r] = true;
            }
        }

        let (mut at_min, mut p_dir) = (false, vec![0.0f64; n]);
        for _it in 0..(64 + 8 * m_tot) {
            if ws.is_expired() {
                return;
            }
            let k = wset.len();
            let (mut z_sub, mut mu) = (vec![0.0f64; n], vec![0.0f64; k]);
            if k > 0 {
                let (mut bt, mut col_s) = (vec![0.0f64; n * k], vec![1.0f64; k]);
                for (c, &r) in wset.iter().enumerate() {
                    let (row, nrm, _) = lp_face_row(
                        &self.raw,
                        &self.a_row_norms,
                        &self.is_eq,
                        r,
                        &ws.g_th,
                        g_nrm,
                    );
                    col_s[c] = 1.0 / nrm.max(1e-30);
                    for i in 0..n {
                        bt[i * k + c] = row[i] * col_s[c];
                    }
                }
                let qr = pivoted_qr(&bt, n, k, 1e-12);
                if qr.rank < k {
                    break;
                }
                let (q_mat, mut y, mut ok) = (qr_extract_q(&qr), vec![0.0f64; k], true);
                for i in 0..k {
                    let orig_c = qr.perm[i];
                    let mut s = lp_face_rhs(m, wset[orig_c], &ws.rhs_th, obj) * col_s[orig_c];
                    for j in 0..i {
                        s = fmadd(-qr.qr[j * k + i], y[j], s);
                    }
                    if qr.qr[i * k + i].abs() <= 1e-14 {
                        ok = false;
                        break;
                    }
                    y[i] = s / qr.qr[i * k + i];
                }
                if !ok {
                    break;
                }
                for i in 0..n {
                    z_sub[i] = (0..k).fold(0.0, |s, j| fmadd(q_mat[i * n + j], y[j], s));
                }
                let mut mu_perm = vec![0.0f64; k];
                for i in (0..k).rev() {
                    let s = ((i + 1)..k)
                        .fold(-y[i], |acc, j| fmadd(-qr.qr[i * k + j], mu_perm[j], acc));
                    mu_perm[i] = s / qr.qr[i * k + i];
                }
                for c in 0..k {
                    mu[qr.perm[c]] = mu_perm[c] * col_s[c];
                }
            }
            let (mut p_inf, mut z_inf) = (0.0f64, 1.0f64);
            for i in 0..n {
                p_dir[i] = z_sub[i] - z_cur[i];
                p_inf = p_inf.max(p_dir[i].abs());
                z_inf = z_inf.max(z_cur[i].abs()).max(z_sub[i].abs());
            }
            if at_min || p_inf <= 1e-12 * z_inf {
                z_cur.copy_from_slice(&z_sub);
                at_min = false;
                let (mut drop_p, mut min_mu) = (None, -1e-10 * z_inf);
                for (pos, &r) in wset.iter().enumerate() {
                    let (_, _, is_e) = lp_face_row(
                        &self.raw,
                        &self.a_row_norms,
                        &self.is_eq,
                        r,
                        &ws.g_th,
                        g_nrm,
                    );
                    if !is_e && mu[pos] < min_mu {
                        min_mu = mu[pos];
                        drop_p = Some(pos);
                    }
                }
                if let Some(pos) = drop_p {
                    in_w[wset.remove(pos)] = false;
                } else {
                    if z_cur.iter().map(|v| v * v).sum::<f64>()
                        <= ws.z.iter().map(|v| v * v).sum::<f64>() + 1e-12
                        && verify_kkt_orig(&self.raw, theta, &z_cur, &ws.lambda).max_scaled <= 1e-9
                    {
                        ws.z.copy_from_slice(&z_cur);
                    }
                    return;
                }
            } else {
                let (mut alpha, mut blk) = (1.0f64, None::<usize>);
                for r in 0..m {
                    if in_w[r] || self.is_eq[r] {
                        continue;
                    }
                    let (row, nrm, _) = lp_face_row(
                        &self.raw,
                        &self.a_row_norms,
                        &self.is_eq,
                        r,
                        &ws.g_th,
                        g_nrm,
                    );
                    if nrm <= 1e-14 {
                        continue;
                    }
                    let ap = eft_dot_value(row, &p_dir);
                    if ap > 1e-13 * p_inf * nrm {
                        let step = (lp_face_rhs(m, r, &ws.rhs_th, obj)
                            - eft_dot_value(row, &z_cur))
                        .max(0.0)
                            / ap;
                        let tie = 1e-13 * alpha;
                        if step < alpha - tie
                            || ((step - alpha).abs() <= tie && blk.is_none() && step < 1.0)
                        {
                            alpha = step;
                            blk = Some(r);
                        }
                    }
                }
                if let Some(b_idx) = blk {
                    for i in 0..n {
                        z_cur[i] = fmadd(alpha, p_dir[i], z_cur[i]);
                    }
                    at_min = false;
                    if indep_with(&wset, b_idx, &ws.g_th) {
                        wset.push(b_idx);
                        in_w[b_idx] = true;
                    } else {
                        break;
                    }
                } else {
                    z_cur.copy_from_slice(&z_sub);
                    at_min = true;
                }
            }
        }
    }

    fn has_psd_unbounded_ray(&self, g_orig: &[f64], deadline: Option<Instant>) -> bool {
        let (n, m, d_null) = (self.raw.n, self.raw.m, self.psd_d_null);
        if d_null == 0 || deadline.is_some_and(|dl| Instant::now() >= dl) {
            return false;
        }
        let g_inf_orig = g_orig.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        if !g_inf_orig.is_finite() || g_inf_orig == 0.0 {
            return false;
        }
        let (mut c_null, mut c_inf) = (vec![0.0f64; d_null], 0.0f64);
        for k in 0..d_null {
            let s = (0..n).fold(0.0, |acc, i| {
                fmadd(self.psd_null_v[i * d_null + k], g_orig[i], acc)
            });
            if !s.is_finite() {
                return false;
            }
            c_null[k] = s;
            c_inf = c_inf.max(s.abs());
        }
        if c_inf == 0.0 || c_inf <= 1e-13 * g_inf_orig {
            return false;
        }
        // Normalize objective by `c_inf` and rows of `A V_null` by their safe L2 norms using direct
        // division (never multiplying by `1.0 / scale`) for complete scale and subnormal invariance.
        for v in &mut c_null {
            *v /= c_inf;
        }
        let (mut lp_a, mut lp_b, mut row_buf) = (
            Vec::with_capacity((m + self.raw.n_eq) * d_null),
            Vec::with_capacity(m + self.raw.n_eq),
            vec![0.0f64; d_null],
        );
        for i in 0..m {
            let a_row = &self.raw.a[i * n..(i + 1) * n];
            for k in 0..d_null {
                let v = (0..n).fold(0.0, |s, j| {
                    fmadd(a_row[j], self.psd_null_v[j * d_null + k], s)
                });
                row_buf[k] = v;
            }
            let r_nrm = safe_l2_norm(&row_buf);
            let a_nrm = self.a_row_norms[i];
            if !r_nrm.is_finite() || !a_nrm.is_finite() || !(r_nrm > 1e-14 * a_nrm) {
                continue;
            }
            for v in &mut row_buf {
                *v /= r_nrm;
            }
            lp_a.extend_from_slice(&row_buf);
            lp_b.push(0.0);
            if self.is_eq[i] {
                for &v in &row_buf {
                    lp_a.push(-v);
                }
                lp_b.push(0.0);
            }
        }
        let (lb, ub) = (vec![-1.0f64; d_null], vec![1.0f64; d_null]);
        let mut lp = DualSimplexLp::with_box_bounds(d_null, &c_null, &lp_a, &lp_b, &lb, &ub);
        lp.set_deadline(deadline);
        let cert = lp.solve();
        if cert.status != LpStatus::Optimal || !(cert.objective < -1e-9) {
            return false;
        }

        // Zero-trust post-certification of candidate recession ray `d = V_null * cert.x` in original coordinates.
        let mut d_ray = vec![0.0f64; n];
        let mut d_inf = 0.0f64;
        for i in 0..n {
            let mut s = 0.0f64;
            for k in 0..d_null {
                s = fmadd(self.psd_null_v[i * d_null + k], cert.x[k], s);
            }
            if !s.is_finite() {
                return false;
            }
            d_ray[i] = s;
            d_inf = d_inf.max(s.abs());
        }
        let d_l2 = safe_l2_norm(&d_ray);
        if !(d_inf > 0.0) || !d_inf.is_finite() || !(d_l2 > 0.0) || !d_l2.is_finite() {
            return false;
        }
        let mut hd = vec![0.0f64; n];
        let mut hd_inf = 0.0f64;
        for i in 0..n {
            let v = eft_dot_value(&self.h_sym[i * n..(i + 1) * n], &d_ray);
            if !v.is_finite() {
                return false;
            }
            hd[i] = v;
            hd_inf = hd_inf.max(v.abs());
        }
        let dhd = eft_dot_value(&d_ray, &hd);
        let gd = eft_dot_value(g_orig, &d_ray);
        let dhd_tol = ((n as f64) * 4.0 * f64::EPSILON).clamp(1e-15, 1e-13);
        if !dhd.is_finite()
            || !gd.is_finite()
            || !(gd < 0.0)
            || !(hd_inf <= 1e-13 * self.h_inf * d_inf)
            || !(dhd <= (dhd_tol * self.h_inf) * (d_l2 * d_l2))
        {
            return false;
        }
        for i in 0..m {
            let ad = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &d_ray);
            let row_tol = 1e-13 * self.a_row_norms[i] * d_l2;
            if !ad.is_finite() || !row_tol.is_finite() {
                return false;
            }
            if self.is_eq[i] {
                if ad.abs() > row_tol {
                    return false;
                }
            } else if ad > row_tol {
                return false;
            }
        }
        true
    }

    pub(crate) fn solve_eq_reduced_ws(
        &self,
        red: &EqReducedOnline,
        theta: &[f64],
        ws: &mut OnlineWorkspace,
    ) -> (OnlineStatus, f64, f64, usize) {
        let (n, m) = (self.raw.n, self.raw.m);
        let r_eq = red.eq_basis.len();
        let n_red = red.n_red;
        let m_ineq = red.ineq_orig_indices.len();

        // 1. Minimum-norm particular solution `z_p` of `A_eq_basis z_p = rhs_eq` via QR + EFT-IR.
        let mut w = vec![0.0f64; r_eq];
        for i in 0..r_eq {
            let c = red.eq_qr.perm[i];
            let mut s = ws.rhs_th[red.eq_basis[c]] / red.eq_norms[c];
            for j in 0..i {
                s = fmadd(-red.eq_qr.qr[j * r_eq + i], w[j], s);
            }
            let diag = red.eq_qr.qr[i * r_eq + i];
            if !diag.is_finite() || diag == 0.0 {
                return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
            }
            w[i] = s / diag;
        }
        let mut z_p = vec![0.0f64; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..r_eq {
                s = fmadd(red.eq_q1[i * r_eq + j], w[j], s);
            }
            z_p[i] = s;
        }
        for _ in 0..3 {
            for i in 0..r_eq {
                let c = red.eq_qr.perm[i];
                let r_id = red.eq_basis[c];
                let mut s =
                    eft_sub_dot(ws.rhs_th[r_id], &self.raw.a[r_id * n..(r_id + 1) * n], &z_p)
                        / red.eq_norms[c];
                for j in 0..i {
                    s = fmadd(-red.eq_qr.qr[j * r_eq + i], w[j], s);
                }
                w[i] = s / red.eq_qr.qr[i * r_eq + i];
            }
            for i in 0..n {
                let mut dz = 0.0;
                for j in 0..r_eq {
                    dz = fmadd(red.eq_q1[i * r_eq + j], w[j], dz);
                }
                if !dz.is_finite() {
                    return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
                }
                z_p[i] += dz;
            }
        }
        if !z_p.iter().all(|v| v.is_finite()) {
            return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
        }
        // Check linearly independent basis equalities first: residual failure here is numerical.
        for &r in &red.eq_basis {
            let res = eft_sub_dot(ws.rhs_th[r], &self.raw.a[r * n..(r + 1) * n], &z_p).abs();
            let row_s = self.row_feas_scale(r, ws.rhs_th[r], &z_p);
            if !res.is_finite() || !row_s.is_finite() || res > 1e-9 * row_s {
                return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
            }
        }
        // Check remaining dependent equality rows: finite mismatch certifies infeasibility.
        for &eq_idx in &self.raw.eq {
            let r = eq_idx as usize;
            if red.eq_basis.contains(&r) {
                continue;
            }
            let res = eft_sub_dot(ws.rhs_th[r], &self.raw.a[r * n..(r + 1) * n], &z_p).abs();
            let row_s = self.row_feas_scale(r, ws.rhs_th[r], &z_p);
            if !res.is_finite() || !row_s.is_finite() {
                return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
            }
            if res > 1e-9 * row_s {
                return self.finalize_solution_ws(theta, OnlineStatus::Infeasible, 0, ws);
            }
        }

        // 2. Solve convex reduced problem on `ker(A_eq)` (`z = z_p + Q_2 y`).
        let mut sub_iters = 0usize;
        ws.lambda.fill(0.0);
        if n_red == 0 {
            for &orig_r in &red.ineq_orig_indices {
                let viol = -eft_sub_dot(
                    ws.rhs_th[orig_r],
                    &self.raw.a[orig_r * n..(orig_r + 1) * n],
                    &z_p,
                );
                let row_s = self.row_feas_scale(orig_r, ws.rhs_th[orig_r], &z_p);
                if !viol.is_finite() || !row_s.is_finite() {
                    return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
                }
                if viol > 1e-9 * row_s {
                    return self.finalize_solution_ws(theta, OnlineStatus::Infeasible, 0, ws);
                }
            }
            ws.z.copy_from_slice(&z_p);
        } else {
            let mut hz_plus_g = vec![0.0f64; n];
            for i in 0..n {
                let (mut p_acc, mut s_acc) = (ws.g_th[i], 0.0f64);
                for k in 0..n {
                    eft_acc(&mut p_acc, &mut s_acc, self.h_sym[i * n + k], z_p[k]);
                }
                hz_plus_g[i] = p_acc + s_acc;
            }
            let mut g_red = vec![0.0f64; n_red];
            for j in 0..n_red {
                let (mut p_acc, mut s_acc) = (0.0f64, 0.0f64);
                for i in 0..n {
                    eft_acc(
                        &mut p_acc,
                        &mut s_acc,
                        red.nullspace_z[i * n_red + j],
                        hz_plus_g[i],
                    );
                }
                let v = p_acc + s_acc;
                if !v.is_finite() {
                    return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
                }
                g_red[j] = v;
            }
            let mut b_red = vec![0.0f64; m_ineq];
            for (ii, &orig_r) in red.ineq_orig_indices.iter().enumerate() {
                let v = eft_sub_dot(
                    ws.rhs_th[orig_r],
                    &self.raw.a[orig_r * n..(orig_r + 1) * n],
                    &z_p,
                );
                if !v.is_finite() {
                    return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
                }
                b_red[ii] = v;
            }
            let sub_raw = MpqpRaw {
                n: n_red,
                m: m_ineq,
                p: 1,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: red.h_red.clone(),
                f: g_red,
                f_th: vec![0.0; n_red],
                a: red.a_ineq.clone(),
                b: b_red,
                b_th: vec![0.0; m_ineq],
                thmin: vec![0.0],
                thmax: vec![0.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let Ok(sub_solver) = OnlineSolver::from_view_with_chol(
                sub_raw.as_view(),
                self.class,
                None,
                f64::INFINITY,
            ) else {
                return self.finalize_solution_ws(theta, OnlineStatus::NumericalError, 0, ws);
            };
            let mut sub_ws = OnlineWorkspace::new(n_red, m_ineq);
            sub_ws.set_deadline(ws.deadline);
            let sub_sol = sub_solver.solve_at_into(&[0.0], &mut sub_ws);
            sub_iters = sub_sol.iterations;
            if sub_sol.status != OnlineStatus::Optimal {
                return self.finalize_solution_ws(theta, sub_sol.status, sub_iters, ws);
            }
            for i in 0..n {
                let (mut p_acc, mut s_acc) = (z_p[i], 0.0f64);
                for j in 0..n_red {
                    eft_acc(
                        &mut p_acc,
                        &mut s_acc,
                        red.nullspace_z[i * n_red + j],
                        sub_sol.z[j],
                    );
                }
                ws.z[i] = p_acc + s_acc;
            }
            for (ii, &orig_r) in red.ineq_orig_indices.iter().enumerate() {
                ws.lambda[orig_r] = sub_sol.lambda[ii].max(0.0);
            }
        }

        // 3. Recover equality multipliers `A_eq_basis^T lam_eq = -(H z + g + A_ineq^T lam_ineq)` via QR + EFT-IR.
        let mut r_stat = vec![0.0f64; n];
        for i in 0..n {
            let (mut p_acc, mut s_acc) = (ws.g_th[i], 0.0f64);
            for k in 0..n {
                eft_acc(&mut p_acc, &mut s_acc, self.h_sym[i * n + k], ws.z[k]);
            }
            for r in 0..m {
                if !self.is_eq[r] && ws.lambda[r] != 0.0 {
                    eft_acc(&mut p_acc, &mut s_acc, self.raw.a[r * n + i], ws.lambda[r]);
                }
            }
            r_stat[i] = -(p_acc + s_acc);
        }
        let mut lam_basis = vec![0.0f64; r_eq];
        let mut q1_rhs = vec![0.0f64; r_eq];
        let mut u_perm = vec![0.0f64; r_eq];
        let mut rem = r_stat.clone();
        for iter in 0..4 {
            if iter > 0 {
                for i in 0..n {
                    let (mut p_acc, mut s_acc) = (r_stat[i], 0.0f64);
                    for (c, &r_id) in red.eq_basis.iter().enumerate() {
                        eft_acc(
                            &mut p_acc,
                            &mut s_acc,
                            -self.raw.a[r_id * n + i],
                            lam_basis[c],
                        );
                    }
                    rem[i] = p_acc + s_acc;
                }
            }
            for j in 0..r_eq {
                let mut s = 0.0f64;
                for i in 0..n {
                    s = fmadd(red.eq_q1[i * r_eq + j], rem[i], s);
                }
                q1_rhs[j] = s;
            }
            for i in (0..r_eq).rev() {
                let mut s = q1_rhs[i];
                for j in (i + 1)..r_eq {
                    s = fmadd(-red.eq_qr.qr[i * r_eq + j], u_perm[j], s);
                }
                let diag = red.eq_qr.qr[i * r_eq + i];
                if !diag.is_finite() || diag == 0.0 {
                    return self.finalize_solution_ws(
                        theta,
                        OnlineStatus::NumericalError,
                        sub_iters,
                        ws,
                    );
                }
                u_perm[i] = s / diag;
            }
            for i in 0..r_eq {
                let c = red.eq_qr.perm[i];
                lam_basis[c] += u_perm[i] / red.eq_norms[c];
            }
        }
        for (c, &r_id) in red.eq_basis.iter().enumerate() {
            ws.lambda[r_id] = lam_basis[c];
        }
        self.finalize_solution_ws(theta, OnlineStatus::Optimal, sub_iters, ws)
    }

    /// Exact zero-trust two-stage canonical minimum-Euclidean-norm polish for a converged PSD-QP
    /// solution `(ws.z, ws.lambda)`:
    /// 1. Stage 1 solves the well-conditioned reduced saddle system on `U_1 = range([H; A_+])^T`
    ///    using `RowEquilibratedKktSolver` + EFT-IR to eliminate proximal `O(rho)` bias.
    /// 2. Stage 2 projects onto the exact Phase-2 optimal face `z = z_1 + Q_sec w` by solving the
    ///    unit-conditioned strictly convex QP `min 0.5 ||w||_2^2 s.t. (A_ineq Q_sec) w <= rhs - A_ineq z_1`
    ///    directly on `ker([H; A_+])` (eliminating any proximal drift along `ker(H)` regardless of
    ///    how `ws.z` drifted during proximal iterations).
    ///
    /// Accepted ONLY if original-space KKT does not degrade (`<= base_kkt.clamp(1e-12, 1e-11)`),
    /// primal residual does not worsen (`<= base_kkt.primal.max(1e-12)`), and Euclidean norm is
    /// conserved (`<= ||z_prox||_2 + 1e-7 * (1 + ||z_prox||_2)`).
    fn polish_psd_qp_canonical_two_stage(
        &self,
        theta: &[f64],
        g_orig: &[f64],
        rhs_orig: &[f64],
        cur_rho: f64,
        ws: &mut OnlineWorkspace,
    ) {
        let (n, m) = (self.raw.n, self.raw.m);
        if n == 0 || !ws.z.iter().all(|v| v.is_finite()) || !ws.lambda.iter().all(|v| v.is_finite())
        {
            return;
        }
        let lam_scale = ws.lambda.iter().fold(1.0f64, |acc, &v| acc.max(v.abs()));
        let base_kkt = verify_kkt_orig(&self.raw, theta, &ws.z, &ws.lambda);

        // Try 3 descending multiplier-filter thresholds so O(cur_rho) proximal multipliers on
        // secondary constraints are cleanly handed to Stage 2 while small genuine primary
        // multipliers remain protected via fallback to tighter thresholds.
        let t_hi = (1e2 * cur_rho).max(1e-7 * lam_scale);
        let t_mid = (1e1 * cur_rho).max(1e-9 * lam_scale);
        let t_lo = 1e-11 * lam_scale;
        let mut thresholds = [0.0f64; 3];
        let mut n_attempts = 0usize;
        for &cand_t in &[t_hi, t_mid, t_lo] {
            if n_attempts == 0 || cand_t < thresholds[n_attempts - 1] * 0.5 {
                thresholds[n_attempts] = cand_t;
                n_attempts += 1;
            }
        }

        let base_norm = safe_l2_norm(&ws.z);
        let kkt_target = if base_kkt.max_scaled.is_finite() {
            base_kkt.max_scaled.clamp(1e-12, 1e-11)
        } else {
            1e-11
        };
        let prim_target = base_kkt.primal.max(1e-12);
        let g_scale = 1.0 + g_orig.iter().fold(0.0f64, |a, &v| a.max(v.abs()));

        for &lam_thr in &thresholds[..n_attempts] {
            let mut primary_cand: Vec<usize> = Vec::with_capacity(self.raw.eq.len() + n);
            for &eq_r in &self.raw.eq {
                let r = eq_r as usize;
                if r < m {
                    primary_cand.push(r);
                }
            }
            for r in 0..m {
                if !self.is_eq[r] && ws.lambda[r] > lam_thr {
                    primary_cand.push(r);
                }
            }
            primary_cand.sort_unstable();
            primary_cand.dedup();

            // Select full-row-rank primary basis `A_+` via unit-row-normalized pivoted QR.
            let mut a_plus: Vec<usize> = Vec::with_capacity(primary_cand.len().min(n));
            let mut normed_cols: Vec<f64> = Vec::new();
            for &r in &primary_cand {
                if a_plus.len() >= n {
                    break;
                }
                let nrm = self.a_row_norms[r];
                if !nrm.is_finite() || nrm <= 1e-14 {
                    continue;
                }
                let row = &self.raw.a[r * n..(r + 1) * n];
                let inv = 1.0 / nrm;
                let k_try = a_plus.len() + 1;
                let mut at = vec![0.0f64; n * k_try];
                for c in 0..a_plus.len() {
                    for i in 0..n {
                        at[i * k_try + c] = normed_cols[c * n + i];
                    }
                }
                for i in 0..n {
                    at[i * k_try + a_plus.len()] = row[i] * inv;
                }
                if k_try == 1 || pivoted_qr(&at, n, k_try, 1e-12).rank == k_try {
                    a_plus.push(r);
                    for &v in row {
                        normed_cols.push(v * inv);
                    }
                }
            }
            let k_plus = a_plus.len();

            // Compute orthonormal range/nullspace `(U_1, Q_sec)` of `[H / h_scale; D_a^{-1} A_+]`
            // so `A_+` rows are never swamped by a large Hessian norm.
            let h_scale = if self.h_inf > 0.0 && self.h_inf.is_finite() {
                self.h_inf.clamp(1e-100, 1e100)
            } else {
                1.0
            };
            let inv_h = 1.0 / h_scale;
            let m_rows = n + k_plus;
            let mut m_plus = vec![0.0f64; m_rows * n];
            for i in 0..n {
                for j in 0..n {
                    m_plus[i * n + j] = self.h_sym[i * n + j] * inv_h;
                }
            }
            for (ri, &r) in a_plus.iter().enumerate() {
                let inv_a = 1.0 / self.a_row_norms[r].max(1e-14);
                let row = &self.raw.a[r * n..(r + 1) * n];
                for j in 0..n {
                    m_plus[(n + ri) * n + j] = row[j] * inv_a;
                }
            }
            let svd_plus = jacobi_svd(&m_plus, m_rows, n);
            let s0 = svd_plus.s.first().copied().unwrap_or(0.0);
            let r1 = if s0 <= 1e-14 {
                0
            } else {
                svd_plus.s.iter().filter(|&&sv| sv > 1e-11 * s0).count()
            };
            let d_sec = n.saturating_sub(r1);

            // Stage 1: Solve `[U_1^T H U_1, (A_+ U_1)^T; A_+ U_1, 0] [y_1; lam_+] = [-U_1^T g; rhs_+]`.
            let mut z_1 = vec![0.0f64; n];
            let mut lam_cand = vec![0.0f64; m];
            if r1 > 0 {
                let mut u1 = vec![0.0f64; n * r1];
                for i in 0..n {
                    for c in 0..r1 {
                        u1[i * r1 + c] = svd_plus.v[i * n + c];
                    }
                }
                let mut hu1 = vec![0.0f64; n * r1];
                for i in 0..n {
                    for c in 0..r1 {
                        let mut acc = 0.0f64;
                        for l in 0..n {
                            acc = fmadd(self.h_sym[i * n + l], u1[l * r1 + c], acc);
                        }
                        hu1[i * r1 + c] = acc;
                    }
                }
                let d1 = r1 + k_plus;
                let mut kkt1 = vec![0.0f64; d1 * d1];
                for i in 0..r1 {
                    for j in 0..r1 {
                        let mut acc = 0.0f64;
                        for l in 0..n {
                            acc = fmadd(u1[l * r1 + i], hu1[l * r1 + j], acc);
                        }
                        kkt1[i * d1 + j] = acc;
                    }
                }
                for (ri, &r) in a_plus.iter().enumerate() {
                    let row = &self.raw.a[r * n..(r + 1) * n];
                    for c in 0..r1 {
                        let mut acc = 0.0f64;
                        for l in 0..n {
                            acc = fmadd(row[l], u1[l * r1 + c], acc);
                        }
                        kkt1[(r1 + ri) * d1 + c] = acc;
                        kkt1[c * d1 + (r1 + ri)] = acc;
                    }
                }
                let Ok(solver1) = RowEquilibratedKktSolver::factor(&kkt1, d1) else {
                    continue;
                };
                let mut rhs1 = vec![0.0f64; d1];
                for c in 0..r1 {
                    let mut acc = 0.0f64;
                    for i in 0..n {
                        acc = fmadd(u1[i * r1 + c], g_orig[i], acc);
                    }
                    rhs1[c] = -acc;
                }
                for (ri, &r) in a_plus.iter().enumerate() {
                    rhs1[r1 + ri] = rhs_orig[r];
                }
                let mut sol1 = vec![0.0f64; d1];
                if solver1.solve_with_eft_ir(&rhs1, &mut sol1, 4).is_err()
                    || !sol1.iter().all(|v| v.is_finite())
                {
                    continue;
                }
                for i in 0..n {
                    let mut acc = 0.0f64;
                    for c in 0..r1 {
                        acc = fmadd(u1[i * r1 + c], sol1[c], acc);
                    }
                    z_1[i] = acc;
                }
                for (ri, &r) in a_plus.iter().enumerate() {
                    lam_cand[r] = sol1[r1 + ri];
                }
            }

            // Stage 2: Exact minimum-Euclidean-norm projection on `ker([H; A_+])`:
            // Since `z_1 = U_1 y_1` is orthogonal to `Q_sec`, minimizing `0.5 ||z_1 + Q_sec w||_2^2`
            // is equivalent to the unit-conditioned strictly convex QP
            // `min_w 0.5 ||w||_2^2  s.t.  (A_ineq Q_sec) w <= rhs_ineq - A_ineq z_1`.
            let mut z_cand = z_1.clone();
            let mut stage2_ok = true;
            if d_sec > 0 {
                let mut q_sec = vec![0.0f64; n * d_sec];
                for i in 0..n {
                    for c in 0..d_sec {
                        q_sec[i * d_sec + c] = svd_plus.v[i * n + (r1 + c)];
                    }
                }
                // Confirm `Q_sec^T g_orig == 0` (Phase-1 objective is flat on `Q_sec`).
                let mut flat_ok = true;
                for c in 0..d_sec {
                    let mut acc = 0.0f64;
                    for i in 0..n {
                        acc = fmadd(q_sec[i * d_sec + c], g_orig[i], acc);
                    }
                    if !acc.is_finite() || acc.abs() > 1e-10 * g_scale {
                        flat_ok = false;
                        break;
                    }
                }
                if !flat_ok {
                    continue;
                }

                // Assemble Stage-2 inequalities `(a_r^T Q_sec) w <= rhs_r - a_r^T z_1`.
                let mut a2: Vec<f64> = Vec::with_capacity(m * d_sec);
                let mut b2: Vec<f64> = Vec::with_capacity(m);
                let mut any_viol_at_zero = false;
                let mut row_proj = vec![0.0f64; d_sec];
                for r in 0..m {
                    if self.is_eq[r] || a_plus.binary_search(&r).is_ok() {
                        continue;
                    }
                    let a_row = &self.raw.a[r * n..(r + 1) * n];
                    let sl0 = eft_sub_dot(rhs_orig[r], a_row, &z_1);
                    if !sl0.is_finite() {
                        stage2_ok = false;
                        break;
                    }
                    let row_s = self.row_feas_scale(r, rhs_orig[r], &z_1);
                    for c in 0..d_sec {
                        let mut acc = 0.0f64;
                        for i in 0..n {
                            acc = fmadd(a_row[i], q_sec[i * d_sec + c], acc);
                        }
                        row_proj[c] = acc;
                    }
                    let pn = safe_l2_norm(&row_proj);
                    if !pn.is_finite() {
                        stage2_ok = false;
                        break;
                    }
                    if pn <= 1e-14 * self.a_row_norms[r].max(1.0) {
                        if sl0 < -1e-9 * row_s {
                            stage2_ok = false;
                            break;
                        }
                        continue;
                    }
                    if sl0 < -1e-14 * row_s {
                        any_viol_at_zero = true;
                    }
                    a2.extend_from_slice(&row_proj);
                    b2.push(sl0);
                }

                if stage2_ok && any_viol_at_zero && !b2.is_empty() {
                    let m2 = b2.len();
                    let mut h2 = vec![0.0f64; d_sec * d_sec];
                    for c in 0..d_sec {
                        h2[c * d_sec + c] = 1.0;
                    }
                    let sub_raw = MpqpRaw {
                        n: d_sec,
                        m: m2,
                        p: 1,
                        k_th: 0,
                        n_eq: 0,
                        flags: 0,
                        h: h2,
                        f: vec![0.0; d_sec],
                        f_th: vec![0.0; d_sec],
                        a: a2,
                        b: b2,
                        b_th: vec![0.0; m2],
                        thmin: vec![0.0],
                        thmax: vec![0.0],
                        ath: Vec::new(),
                        bth: Vec::new(),
                        eq: Vec::new(),
                        meta_json: String::new(),
                    };
                    if let Ok(sub_solver) = OnlineSolver::from_view_with_chol(
                        sub_raw.as_view(),
                        ProblemClass::StrictConvexQp,
                        None,
                        1.0,
                    ) {
                        let mut sub_ws = OnlineWorkspace::new(d_sec, m2);
                        sub_ws.set_deadline(ws.deadline);
                        let sub_sol = sub_solver.solve_at_into(&[0.0], &mut sub_ws);
                        if sub_sol.status == OnlineStatus::Optimal
                            && sub_sol.kkt_residual <= 1e-10
                            && sub_sol.z.iter().all(|v| v.is_finite())
                        {
                            for i in 0..n {
                                let (mut p_acc, mut s_acc) = (z_1[i], 0.0f64);
                                for c in 0..d_sec {
                                    eft_acc(
                                        &mut p_acc,
                                        &mut s_acc,
                                        q_sec[i * d_sec + c],
                                        sub_sol.z[c],
                                    );
                                }
                                z_cand[i] = p_acc + s_acc;
                            }
                        } else {
                            stage2_ok = false;
                        }
                    } else {
                        stage2_ok = false;
                    }
                }
            }

            if !stage2_ok || !z_cand.iter().all(|v| v.is_finite()) {
                continue;
            }
            let cand_kkt = verify_kkt_orig(&self.raw, theta, &z_cand, &lam_cand);
            let cand_norm = safe_l2_norm(&z_cand);
            if cand_kkt.max_scaled.is_finite()
                && cand_kkt.max_scaled <= kkt_target
                && cand_kkt.primal.is_finite()
                && cand_kkt.primal <= prim_target
                && base_norm.is_finite()
                && cand_norm.is_finite()
                && cand_norm <= base_norm + 1e-7 * (1.0 + base_norm)
            {
                ws.z.copy_from_slice(&z_cand);
                ws.lambda.copy_from_slice(&lam_cand);
                return;
            }
        }
    }

    pub(crate) fn solve_psd_qp_canonical_ws(
        &self,
        theta: &[f64],
        ws: &mut OnlineWorkspace,
    ) -> (OnlineStatus, f64, f64, usize) {
        let n = self.raw.n;
        let h_scale = if self.h_inf > 0.0 && self.h_inf.is_finite() {
            self.h_inf.clamp(1e-100, 1e100)
        } else {
            1.0
        };
        let rho_schedule = [
            1e-5 * h_scale,
            1e-6 * h_scale,
            1e-7 * h_scale,
            1e-8 * h_scale,
            1e-9 * h_scale,
            1e-10 * h_scale,
        ];
        let (g_orig, rhs_orig) = (
            std::mem::take(&mut ws.g_th_eval),
            std::mem::take(&mut ws.rhs_th_eval),
        );
        let (mut h_reg, mut l_reg) = (
            std::mem::take(&mut ws.psd_h_reg),
            std::mem::take(&mut ws.psd_l_reg),
        );
        let (mut z_prev, mut g_prox, mut warm) = (
            std::mem::take(&mut ws.psd_z_prev),
            std::mem::take(&mut ws.psd_g_prox),
            std::mem::take(&mut ws.psd_warm),
        );
        h_reg.resize(n * n, 0.0);
        l_reg.resize(n * n, 0.0);
        z_prev.resize(n, 0.0);
        z_prev.fill(0.0);
        g_prox.resize(n, 0.0);
        warm.clear();

        let scale_ref = 1.0
            + rhs_orig.iter().fold(0.0f64, |a, &v| a.max(v.abs()))
            + g_orig.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let (mut total_iters, mut converged, mut have_chol, mut checked_unbounded) =
            (0usize, false, false, false);
        let (mut cur_rho, mut cond_reg, mut terminal_override) =
            (rho_schedule[0], f64::INFINITY, None);

        for outer in 0..8 {
            if ws.is_expired() {
                break;
            }
            let cand_rho = rho_schedule[outer.min(rho_schedule.len() - 1)];
            if outer == 0 || cand_rho < cur_rho {
                h_reg.copy_from_slice(&self.h_sym);
                for i in 0..n {
                    h_reg[i * n + i] += cand_rho;
                }
                let mut l_try = vec![0.0f64; n * n];
                if cholesky_lower(&h_reg, n, &mut l_try).is_ok() {
                    cur_rho = cand_rho;
                    l_reg.copy_from_slice(&l_try);
                    cond_reg = estimate_cond2_from_chol(&l_reg, n);
                    have_chol = true;
                } else if !have_chol {
                    let fb_rho = (1e-4 * h_scale).max(1e-5);
                    h_reg.copy_from_slice(&self.h_sym);
                    for i in 0..n {
                        h_reg[i * n + i] += fb_rho;
                    }
                    if cholesky_lower(&h_reg, n, &mut l_reg).is_err() {
                        terminal_override = Some(OnlineStatus::NumericalError);
                        break;
                    }
                    cur_rho = fb_rho;
                    cond_reg = estimate_cond2_from_chol(&l_reg, n);
                    have_chol = true;
                } else {
                    h_reg.copy_from_slice(&self.h_sym);
                    for i in 0..n {
                        h_reg[i * n + i] += cur_rho;
                    }
                }
            }
            for i in 0..n {
                g_prox[i] = g_orig[i] - cur_rho * z_prev[i];
            }
            match self.run_active_set_qp(
                &h_reg,
                Some(&l_reg),
                cond_reg,
                &g_prox,
                &rhs_orig,
                (outer > 0).then_some(warm.as_slice()),
                ws,
            ) {
                Ok((OnlineStatus::Optimal, iters)) => {
                    total_iters += iters;
                    // Once primal feasibility is confirmed, certify whether a strictly improving
                    // recession ray exists in `ker(H)` before accepting small-slope proximal KKT.
                    if !checked_unbounded && self.psd_d_null > 0 {
                        checked_unbounded = true;
                        if self.has_psd_unbounded_ray(&g_orig, ws.deadline) {
                            terminal_override = Some(OnlineStatus::Unbounded);
                            break;
                        }
                    }
                    warm.clear();
                    for &r in &ws.working_set {
                        if !self.is_eq[r] {
                            warm.push(r);
                        }
                    }
                    let (mut diff, mut z_inf) = (0.0f64, 0.0f64);
                    for i in 0..n {
                        diff = diff.max((ws.z[i] - z_prev[i]).abs());
                        z_inf = z_inf.max(ws.z[i].abs());
                    }
                    z_prev.copy_from_slice(&ws.z);
                    let kkt = verify_kkt_orig(&self.raw, theta, &ws.z, &ws.lambda);
                    if kkt.max_scaled <= 1e-10 || (outer >= 3 && diff <= 1e-12 * (1.0 + z_inf)) {
                        converged = kkt.max_scaled <= 1e-9;
                        if converged {
                            break;
                        }
                    }
                    if z_inf > 1e5 * scale_ref && self.has_psd_unbounded_ray(&g_orig, ws.deadline) {
                        terminal_override = Some(OnlineStatus::Unbounded);
                        break;
                    }
                }
                Ok((st, iters)) => {
                    total_iters += iters;
                    terminal_override = Some(st);
                    break;
                }
                Err(_) => {
                    terminal_override = Some(
                        if matches!(
                            self.find_feasible_point_ws(&rhs_orig, ws.deadline),
                            (OnlineStatus::Infeasible, _)
                        ) {
                            OnlineStatus::Infeasible
                        } else if self.has_psd_unbounded_ray(&g_orig, ws.deadline) {
                            OnlineStatus::Unbounded
                        } else {
                            OnlineStatus::NumericalError
                        },
                    );
                    break;
                }
            }
        }
        let final_st = match terminal_override {
            Some(st) => st,
            None if !converged && self.has_psd_unbounded_ray(&g_orig, ws.deadline) => {
                OnlineStatus::Unbounded
            }
            None => OnlineStatus::Optimal,
        };
        if final_st == OnlineStatus::Optimal {
            self.polish_psd_qp_canonical_two_stage(theta, &g_orig, &rhs_orig, cur_rho, ws);
        }
        ws.g_th_eval = g_orig;
        ws.rhs_th_eval = rhs_orig;
        ws.psd_h_reg = h_reg;
        ws.psd_l_reg = l_reg;
        ws.psd_z_prev = z_prev;
        ws.psd_g_prox = g_prox;
        ws.psd_warm = warm;
        self.finalize_solution_ws(theta, final_st, total_iters, ws)
    }
}
