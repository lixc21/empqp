//! Chord-midpoint witness screening, pointwise KKT verification, and single-row lazy cut assembly.
//!
//! # Architectural Boundary
//! Supports [`crate::kkt_lazy`] and [`crate::kkt_tier2`] with zero-LP geometric witness acceptance
//! across shared facets and on-demand unit-normalized inactive halfspace generation during lazy
//! cutting-plane rounds. Certifies an inscribed ball around either the midpoint of a forward ray chord
//! (`p_eff >= 1`, gated at `2.1 * r_cut` on well-conditioned Tier-1 systems) or an
//! outward step (`t_mid`, `2.1 * r_cut`, or `1.05 * r_cut`) along `normal` without invoking Simplex.
//!
//! # Key Types
//! - [`FacetHint`]: Borrowed interior facet witness point `theta_f` and outward unit normal `normal`
//!   propagated from [`crate::graph_expand`] into candidate evaluation.
//!
//! # Core Functions & Data Flow
//! - [`try_chord_midpoint_witness`]: Shoots a ray from `theta_f` along `+normal` across active-dual,
//!   domain, and inactive constraints to certify `(center, r_lb >= r_cut, kkt_res)` in `O(m)` flops.
//! - [`check_orig_kkt_at_point`] & [`eval_u_and_lam`]: Evaluate whitened primal/dual laws at a point
//!   and compute zero-allocation original-coordinate scaled KKT residuals.
//! - [`materialize_inactive_row_unit`] & [`exact_inactive_row_norm_plus`]: Emit single unit-normalized
//!   inactive halfspaces and tight row-norm upper bounds for lazy cutting-plane separation.

use empqp_core::cpu::{fmadd, fmadd_f32};
use empqp_core::eft::eft_dot_value;
use empqp_core::linalg::{neumaier_dot, neumaier_dot_with_err, solve_upper_from_lower_t_in_place};
use empqp_core::lp::CenterVec;
use empqp_core::problem::NormalizedProblem;
use empqp_core::simd::ComponentwiseRowErr;

use crate::kkt::{
    higham_gamma_kkt, max_fail_closed, pos_fail_closed, verify_orig_kkt_from_reduced,
    ConstRowOutcome, KktWorkspace, ProblemKktPrecomp, RowKind, Tier1Scratch,
};

/// Zero-LP interior facet point and outward unit normal passed from `expand_neighbors` for chord-midpoint witness screening.
#[derive(Copy, Clone, Debug)]
pub struct FacetHint<'a> {
    pub theta_f: &'a [f64],
    pub normal: &'a [f64],
}

/// Stage-B specialized diagonal-Hessian fallback for original-coordinate KKT checking when
/// `pre.h_red_is_diag && prob.raw.n_eq == 0`. Checks ALL `0..raw.m` primal rows (100% sound even
/// when `prob.m_ineq < raw.m` after deduplication), reuses `pre.raw_h_inf`, uses exact diagonal
/// `H[i,i] * z[i]`, and computes EFT `A^T lam` over `active_ineq` only (equivalent, up to <= 1 ULP
/// from `active_ineq` summation order, since inactive multipliers are zero).
fn check_orig_kkt_diag_fallback(
    prob: &NormalizedProblem<'_>,
    raw_h_inf: f64,
    active_ineq: &[usize],
    theta_norm: &[f64],
    z_red: &[f64],
    lam_act: &[f64],
) -> f64 {
    let raw = prob.raw;
    let (n, m, p, k) = (raw.n, raw.m, raw.p, active_ineq.len());
    crate::kkt_polish::stack_or_heap_f64!(buf, p + k, 128);
    let (theta_orig, col_a_act) = buf.split_at_mut(p);
    prob.theta_norm_to_orig(theta_norm, theta_orig);

    let mut rhs_inf = 0.0f64;
    let mut max_primal = 0.0f64;
    for i in 0..m {
        let r_i = raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], theta_orig);
        let resid = eft_dot_value(&raw.a[i * n..(i + 1) * n], z_red) - r_i;
        if !r_i.is_finite() || !resid.is_finite() {
            return f64::INFINITY;
        }
        rhs_inf = max_fail_closed(rhs_inf, r_i.abs());
        max_primal = max_fail_closed(max_primal, pos_fail_closed(resid));
    }

    let mut max_dual = 0.0f64;
    let mut max_comp = 0.0f64;
    for (r, &ii) in active_ineq.iter().enumerate() {
        let lam = lam_act[r];
        let oi = prob.ineq_orig_indices[ii];
        let r_i = raw.b[oi] + eft_dot_value(&raw.b_th[oi * p..(oi + 1) * p], theta_orig);
        let resid = eft_dot_value(&raw.a[oi * n..(oi + 1) * n], z_red) - r_i;
        max_dual = max_fail_closed(max_dual, pos_fail_closed(-lam));
        max_comp = max_fail_closed(max_comp, (lam * resid).abs());
    }

    let mut lin_inf = 0.0f64;
    let mut max_stat = 0.0f64;
    for i in 0..n {
        let c_i = raw.f[i] + eft_dot_value(&raw.f_th[i * p..(i + 1) * p], theta_orig);
        lin_inf = max_fail_closed(lin_inf, c_i.abs());
        let hz = raw.h_sym(i, i) * z_red[i];
        for (r, &ii) in active_ineq.iter().enumerate() {
            let oi = prob.ineq_orig_indices[ii];
            col_a_act[r] = raw.a[oi * n + i];
        }
        let atl = eft_dot_value(col_a_act, lam_act);
        max_stat = max_fail_closed(max_stat, (hz + c_i + atl).abs());
    }

    let s_p = 1.0 + rhs_inf;
    let s_d = 1.0 + raw_h_inf + lin_inf;
    max_fail_closed(
        max_fail_closed(max_primal / s_p, max_dual / s_d),
        max_fail_closed(max_comp / (s_p * s_d), max_stat / s_d),
    )
}

/// Zero-allocation original-coordinate KKT residual check at `theta_norm` from `(u_hat, lam_tilde_hat)`.
pub(crate) fn check_orig_kkt_at_point(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    active_ineq: &[usize],
    theta_norm: &[f64],
    u_hat: &[f64],
    lam_tilde_hat: &[f64],
) -> f64 {
    let (Some(l_h), Some(u_shift_c), Some(u_shift_th)) = (
        prob.l_h.as_deref(),
        prob.u_shift_c.as_deref(),
        prob.u_shift_th.as_deref(),
    ) else {
        return f64::INFINITY;
    };
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, active_ineq.len());
    crate::kkt_polish::stack_or_heap_f64!(zl_buf, n_red + k, 128);
    let (z_red, lam_act) = zl_buf.split_at_mut(n_red);
    if pre.h_red_is_diag && prob.raw.n_eq == 0 && l_h.len() == n_red * n_red && n_red == prob.n_orig
    {
        for j in 0..n_red {
            let d = l_h[j * n_red + j];
            if d == 0.0 || !d.is_finite() {
                return f64::INFINITY;
            }
            let ush =
                u_shift_c[j] + eft_dot_value(&u_shift_th[j * p_eff..(j + 1) * p_eff], theta_norm);
            z_red[j] = (u_hat[j] + ush) / d;
        }
        for r in 0..k {
            lam_act[r] = lam_tilde_hat[r] / pre.a_u_norms[active_ineq[r]];
        }
        return check_orig_kkt_diag_fallback(
            prob,
            pre.raw_h_inf,
            active_ineq,
            theta_norm,
            z_red,
            lam_act,
        );
    }
    for j in 0..n_red {
        let ush = u_shift_c[j] + eft_dot_value(&u_shift_th[j * p_eff..(j + 1) * p_eff], theta_norm);
        z_red[j] = u_hat[j] + ush;
    }
    solve_upper_from_lower_t_in_place(l_h, n_red, z_red);
    for r in 0..k {
        lam_act[r] = lam_tilde_hat[r] / pre.a_u_norms[active_ineq[r]];
    }
    verify_orig_kkt_from_reduced(prob, &pre.eq_qr, active_ineq, theta_norm, z_red, lam_act)
        .max_scaled
}

#[inline(always)]
pub(crate) fn higham_gamma_f32(steps: usize) -> f64 {
    let nu = (steps as f64) * (0.5 * (f32::EPSILON as f64));
    if nu >= 0.5 {
        f64::INFINITY
    } else {
        nu / (1.0 - nu)
    }
}

/// Stage-A L1-hot whitened pointwise certifier (`O(k * (n_red + p_eff))`, zero raw-matrix reads,
/// zero `L_H^T` back-solve, zero `O(m*n)`/`O(n^2)` scans).
///
/// Strictly fail-closed: returns `Some(kkt_ub)` ONLY when `kkt_ub.is_finite() && kkt_ub <= 5e-10`
/// and `kkt_ub` is a mathematically rigorous upper bound on `check_orig_kkt_at_point(...)` across
/// ALL 4 KKT residuals (primal active+inactive+equality, dual, complementarity, stationarity).
/// Supports both `raw.n_eq == 0` and full-row-rank `raw.n_eq == rank_eq` via certified `EqPrecomp`.
/// Assumes `verify_witness_point_at_theta` already certified exact `w_c_unit[i] + w_th_unit[i]*theta_mid
/// - a_u_unit[i]*u_hat > 0` for every inactive row `i` and `|theta_mid[t]| <= 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_orig_kkt_chord_fast(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    t1: &Tier1Scratch,
    theta_mid: &[f64],
    th_norm: f64,
    u_mid_norm: f64,
    is_mgs_qr: bool,
) -> Option<f64> {
    let has_eq = prob.raw.n_eq > 0;
    if !pre.tier1_a_u_valid
        || (has_eq && prob.raw.n_eq != prob.rank_eq)
        || (!has_eq && prob.rank_eq != 0)
    {
        return None;
    }
    let eq_opt = if has_eq {
        let eq = pre.eq.as_ref()?;
        if !eq.valid
            || eq.eq_qr_rcond < 1e-10
            || !eq.eq_pinv_fro.is_finite()
            || !eq.r_eq_inv_op_ub.is_finite()
            || !eq.z_subspace_amp.is_finite()
            || !(eq.z_orth_err < 0.5)
            || eq.eq_orig_a_row_l2.len() != prob.m_ineq
            || prob.m_ineq + prob.raw.n_eq != prob.raw.m
        {
            return None;
        }
        Some(eq)
    } else {
        if prob.m_ineq != prob.raw.m && !pre.dropped_ineq_cs_valid {
            return None;
        }
        None
    };
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, t1.active_idx.len());
    if n_red == 0
        || (!has_eq && prob.n_orig != n_red)
        || (has_eq && n_red + prob.rank_eq != prob.n_orig)
        || prob.ineq_orig_indices.len() != prob.m_ineq
    {
        return None;
    }
    let diag_h = pre.h_diag_safe;
    let dense_h = !diag_h && pre.whiten_err.valid && pre.inv_lh_fro.is_finite();
    if !(diag_h || dense_h) {
        return None;
    }
    let l_h = prob.l_h.as_deref()?;
    if l_h.len() != n_red * n_red {
        return None;
    }
    let u_hat = &t1.lazy.u_hat;
    let lam_hat = &t1.lazy.lam_hat;
    if u_hat.len() != n_red
        || lam_hat.len() != k
        || theta_mid.len() != p_eff
        || !th_norm.is_finite()
        || !u_mid_norm.is_finite()
    {
        return None;
    }
    let mut th_inf_mid = 0.0f64;
    for &v in theta_mid {
        if !v.is_finite() || v.abs() > 1.0 {
            return None;
        }
        th_inf_mid = max_fail_closed(th_inf_mid, v.abs());
    }
    for &idx in &t1.active_idx {
        let s_i = pre.a_u_norms[idx];
        if !s_i.is_finite() || !(1e-200..=1e200).contains(&s_i) {
            return None;
        }
    }

    let s_d_lb = 1.0 + pre.raw_h_inf;
    let s_p_lb = 1.0 + pre.max_const_raw_b_abs;
    if !s_d_lb.is_finite() || !s_p_lb.is_finite() || s_d_lb < 1.0 || s_p_lb < 1.0 {
        return None;
    }

    let u = 0.5 * f64::EPSILON;
    let pad_n4 = 1.0 + higham_gamma_kkt(n_red + 4);
    let subnorm_n = (n_red as f64) * 1e-240;
    let raw_b_shift = 2.0 * pre.max_raw_b_shift_err;
    let raw_f_shift = 2.0 * pre.max_raw_f_shift_err;
    let we = &pre.whiten_err;

    let mut u_d_l2 = 0.0f64;
    let mut z_shift_l2 = 0.0f64;
    let g_dz = higham_gamma_kkt(2 * n_red + 8);
    let g_dnp = higham_gamma_kkt(2 * n_red + p_eff + 12);
    let g_n4 = higham_gamma_kkt(n_red + 4);
    let lh_fro_ub = pre.l_h_fro * pad_n4;
    let g_chol = higham_gamma_kkt(n_red + 2);
    let lh_op_ub = if diag_h {
        0.0
    } else {
        let lh_op_sq = pre.h_red_inf + g_chol * lh_fro_ub * lh_fro_ub;
        if lh_op_sq.is_finite() && lh_op_sq >= 0.0 {
            (lh_op_sq.sqrt() * pad_n4).min(lh_fro_ub)
        } else {
            lh_fro_ub
        }
    };
    if !diag_h
        && (we.eps_h >= 0.05 || u_hat.iter().any(|v| !v.is_finite()) || !lh_op_ub.is_finite())
    {
        return None;
    }

    let z_op2_ub = eq_opt
        .map(|eq| ((1.0 + eq.z_orth_err).sqrt() * (1.0 + 4.0 * u)).min(eq.z_norm_op_ub))
        .unwrap_or(0.0);

    let max_passes = if diag_h { 1 } else { 2 };
    for exact_z_pass in 0..max_passes {
        let mut u_tot_2 = 0.0f64;
        let mut lt_z_ub = 0.0f64;
        let mut tri_back_u = 0.0f64;
        let z_l2_ub;

        let inact_primal_ub = if diag_h {
            let (mut inv_d_sq, mut d_sq) = (0.0f64, 0.0f64);
            for j in 0..n_red {
                let uj = u_hat[j];
                if !uj.is_finite() {
                    return None;
                }
                let u_id = uj * pre.inv_lh_diag[j];
                let u_d = l_h[j * n_red + j] * uj;
                inv_d_sq = fmadd(u_id, u_id, inv_d_sq);
                d_sq = fmadd(u_d, u_d, d_sq);
            }
            let u_inv_d_l2 = inv_d_sq.sqrt() * pad_n4;
            u_d_l2 = d_sq.sqrt() * pad_n4;
            z_shift_l2 = pre.z_shift_c_norm + pre.z_shift_th_fro * th_norm;
            z_l2_ub = u_inv_d_l2 + z_shift_l2;
            if !u_inv_d_l2.is_finite() || !u_d_l2.is_finite() || !z_l2_ub.is_finite() {
                return None;
            }
            if prob.m_ineq > k {
                let wz = g_dz * pre.max_a_ineq_norm * (z_l2_ub + z_shift_l2) + subnorm_n;
                let wr = g_dnp
                    * (pre.max_a_ineq_norm * z_shift_l2
                        + pre.max_b_ineq_abs
                        + pre.max_b_th_ineq_norm * th_norm)
                    + raw_b_shift
                    + subnorm_n;
                let ur = 4.0 * u * (pre.max_w_const_abs + pre.max_w_th_raw_norm * th_norm)
                    + g_n4 * pre.max_a_u_norm * u_mid_norm
                    + subnorm_n;
                wz + wr + ur
            } else {
                0.0
            }
        } else {
            if exact_z_pass == 0 {
                u_tot_2 = (u_mid_norm + pre.u_shift_c_norm + pre.u_shift_th_fro * th_norm) * pad_n4;
                let rho_tri = g_chol * lh_fro_ub * pre.inv_lh_fro;
                if !u_tot_2.is_finite() || !rho_tri.is_finite() || rho_tri >= 0.5 {
                    continue;
                }
                lt_z_ub = u_tot_2 * (1.0 + 2.0 * u) / (1.0 - rho_tri);
                z_l2_ub = pre.inv_lh_fro * lt_z_ub;
                tri_back_u = ((rho_tri + 2.0 * u) / (1.0 - rho_tri)) * u_tot_2;
            } else {
                // Stage-A2 exact `z_red` back-solve (`O(n_red^2 / 2)`, zero heap alloc for `n <= 128`):
                // eliminates the `||L_H^{-1}||_F` and triangle-inequality overestimation by 25x-70x
                // using Higham Theorem 8.5 (`||L_H^T z_red - u_tot_hat||_2 <= gamma_{n+2} ||L_H||_F ||z_red||_2`).
                let (Some(u_shift_c), Some(u_shift_th)) =
                    (prob.u_shift_c.as_deref(), prob.u_shift_th.as_deref())
                else {
                    return None;
                };
                crate::kkt_polish::stack_or_heap_f64!(z_red, n_red, 128);
                let mut u_tot_sq = 0.0f64;
                for j in 0..n_red {
                    let ush = u_shift_c[j]
                        + eft_dot_value(&u_shift_th[j * p_eff..(j + 1) * p_eff], theta_mid);
                    let utj = u_hat[j] + ush;
                    if !utj.is_finite() {
                        return None;
                    }
                    z_red[j] = utj;
                    u_tot_sq = fmadd(utj, utj, u_tot_sq);
                }
                let u_tot_actual = u_tot_sq.sqrt() * pad_n4;
                solve_upper_from_lower_t_in_place(l_h, n_red, z_red);
                let mut z_sq = 0.0f64;
                for &zv in z_red.iter() {
                    if !zv.is_finite() {
                        return None;
                    }
                    z_sq = fmadd(zv, zv, z_sq);
                }
                z_l2_ub = z_sq.sqrt() * pad_n4;
                let back_tri = g_chol * lh_fro_ub * z_l2_ub;
                let u_form_err =
                    4.0 * u * (u_mid_norm + pre.u_shift_c_norm + pre.u_shift_th_fro * th_norm)
                        + (n_red as f64) * 1e-300;
                u_tot_2 = u_tot_actual;
                tri_back_u = back_tri + u_form_err;
                lt_z_ub = (u_tot_actual + back_tri) * (1.0 + 4.0 * u);
            }
            if !lt_z_ub.is_finite() || !z_l2_ub.is_finite() || !tri_back_u.is_finite() {
                if exact_z_pass == 0 {
                    continue;
                }
                return None;
            }
            if prob.m_ineq > k {
                pre.max_a_u_norm * ((1.0 + 2.0 * u) * tri_back_u + we.eps_au_max * lt_z_ub)
                    + we.max_w_const_form_err
                    + we.max_w_th_form_err_l2 * th_norm
                    + raw_b_shift
                    + 4.0
                        * u
                        * (pre.max_w_const_abs.max(pre.max_b_ineq_abs)
                            + pre.max_w_th_raw_norm.max(pre.max_b_th_ineq_norm) * th_norm
                            + pre.max_a_u_norm * u_tot_2)
            } else {
                0.0
            }
        };

        if !has_eq && !pre.dropped_ineq_cs.is_empty() {
            let z_norm_ub = z_l2_ub;
            if !z_norm_ub.is_finite() {
                continue;
            }
            let mut drop_ok = true;
            for &(a_l2, b_th_l2, b_lo) in &pre.dropped_ineq_cs {
                if !(a_l2 * z_norm_ub + b_th_l2 * th_norm + raw_b_shift < b_lo) {
                    drop_ok = false;
                    break;
                }
            }
            if !drop_ok {
                continue;
            }
        }

        let g_act_ev = higham_gamma_kkt(n_red + p_eff + 6);
        let mut max_dual = 0.0f64;
        let mut max_primal_act = 0.0f64;
        let mut max_comp = 0.0f64;
        let mut sum_act_a_lam_mag = 0.0f64;
        let mut sum_act_a_lam_abs = 0.0f64;
        let mut sum_act_au_stat = 0.0f64;
        let mut sum_act_au_abs = 0.0f64;
        let mut sum_act_eps_au_stat = 0.0f64;
        let mut sum_act_eps_au_abs = 0.0f64;
        let mut sum_act_lam_abs = 0.0f64;
        let mut sum_act_a_orig_lam_abs = 0.0f64;
        let mut max_act_lam_abs = 0.0f64;

        let mut act_ok = true;
        for (r, &idx) in t1.active_idx.iter().enumerate() {
            let s_i = pre.a_u_norms[idx];
            let lam_hat_r = lam_hat[r];
            let lam_act_r = lam_hat_r / s_i;
            if !lam_hat_r.is_finite() || !lam_act_r.is_finite() {
                return None;
            }
            max_dual = max_fail_closed(max_dual, pos_fail_closed(-lam_act_r));
            if let Some(eq) = eq_opt {
                let la = lam_act_r.abs();
                sum_act_lam_abs += la;
                sum_act_a_orig_lam_abs += eq.eq_orig_a_row_l2[idx] * la;
                max_act_lam_abs = max_fail_closed(max_act_lam_abs, la);
            }

            let au = &pre.a_u_unit[idx * n_red..(idx + 1) * n_red];
            let wt = &pre.w_th_unit[idx * p_eff..(idx + 1) * p_eff];
            let (mut dot_u, mut abs_u) = (0.0f64, 0.0f64);
            for j in 0..n_red {
                let a = au[j];
                let uv = u_hat[j];
                dot_u = fmadd(a, uv, dot_u);
                abs_u = fmadd(a.abs(), uv.abs(), abs_u);
            }
            let (mut dot_wt, mut abs_wt) = (0.0f64, 0.0f64);
            for t in 0..p_eff {
                let w = wt[t];
                let tv = theta_mid[t];
                dot_wt = fmadd(w, tv, dot_wt);
                abs_wt = fmadd(w.abs(), tv.abs(), abs_wt);
            }
            let wci = pre.w_const_unit[idx];
            let res_u = dot_u - (wci + dot_wt);
            let ev_u = g_act_ev * (abs_u + wci.abs() + abs_wt) + 1e-300;
            let row_err = if diag_h {
                let a_nrm = pre.a_ineq_norms[idx];
                let wz_r = g_dz * a_nrm * (z_l2_ub + z_shift_l2) + subnorm_n;
                let wr_r = g_dnp
                    * (a_nrm * z_shift_l2
                        + pre.max_b_ineq_abs
                        + pre.b_th_ineq_norms[idx] * th_norm)
                    + raw_b_shift
                    + subnorm_n;
                let ur_r = 4.0 * u * s_i * (wci.abs() + pre.w_th_norms[idx] * th_norm)
                    + g_n4 * s_i * u_mid_norm
                    + subnorm_n;
                wz_r + wr_r + ur_r
            } else {
                s_i * ((1.0 + 2.0 * u) * tri_back_u + we.eps_au_row[idx] * lt_z_ub)
                    + we.max_w_const_form_err
                    + we.max_w_th_form_err_l2 * th_norm
                    + raw_b_shift
                    + 4.0
                        * u
                        * (pre.max_b_ineq_abs.max(s_i * wci.abs())
                            + pre.b_th_ineq_norms[idx].max(s_i * pre.w_th_norms[idx]) * th_norm
                            + s_i * u_tot_2)
            };
            let prim_abs_r = s_i * (res_u.abs() + ev_u) + row_err;
            if !prim_abs_r.is_finite() {
                act_ok = false;
                break;
            }
            max_primal_act = max_fail_closed(max_primal_act, prim_abs_r);
            max_comp = max_fail_closed(max_comp, lam_act_r.abs() * prim_abs_r);

            if is_mgs_qr {
                let lh_abs = lam_hat_r.abs();
                if diag_h {
                    sum_act_a_lam_abs += pre.a_ineq_norms[idx] * lam_act_r.abs();
                } else {
                    sum_act_au_abs += lh_abs;
                    sum_act_eps_au_abs += we.eps_au_row[idx] * lh_abs;
                }
            } else {
                let fl_row = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
                let mut fl_sq = 0.0f64;
                for &v in fl_row {
                    fl_sq = fmadd(v, v, fl_sq);
                }
                let fl_r_l2 = fl_sq.sqrt() * (1.0 + 4.0 * u);
                let lam_tilde_mag_r =
                    (t1.g_lam_tilde[r].abs() + fl_r_l2 * th_norm).max(lam_hat_r.abs());
                if diag_h {
                    sum_act_a_lam_mag += pre.a_ineq_norms[idx] * (lam_tilde_mag_r / s_i);
                } else {
                    sum_act_au_stat += lam_tilde_mag_r;
                    sum_act_eps_au_stat += we.eps_au_row[idx] * lam_tilde_mag_r;
                }
            }
        }
        if !act_ok {
            continue;
        }

        let f_norm_pt = pre.f_red_norm + pre.f_th_red_fro * th_norm;
        let stat_ub = if !is_mgs_qr {
            if diag_h {
                10.0 * u * u_d_l2
                    + higham_gamma_kkt(p_eff + 10) * f_norm_pt
                    + raw_f_shift
                    + higham_gamma_kkt(2 * k + 2 * p_eff + 12) * sum_act_a_lam_mag
                    + ((k + n_red + 1) as f64) * 1e-240
            } else {
                let term1 = we.eps_h * lt_z_ub;
                let term2 = tri_back_u;
                let term3 = we.eps_u_c + we.eps_u_th_fro * th_norm;
                let term5 =
                    (higham_gamma_kkt(2 * k + 2 * p_eff + 12) + 4.0 * u) * pad_n4 * sum_act_au_stat;
                let term6 = (1.0 + 4.0 * u) * sum_act_eps_au_stat;
                let subnorm_pad = ((k + 1) as f64) * 1e-50;
                let u_core = term1 + term2 + term3 + term5 + term6 + subnorm_pad;
                lh_op_ub * u_core
                    + raw_f_shift
                    + 4.0 * u * (lh_op_ub * (lt_z_ub + sum_act_au_stat) + f_norm_pt)
            }
        } else {
            crate::kkt_polish::stack_or_heap_f64!(du_buf, 2 * n_red, 128);
            let (du, abs_du) = du_buf.split_at_mut(n_red);
            for j in 0..n_red {
                du[j] = u_hat[j];
                abs_du[j] = u_hat[j].abs();
            }
            for (r, &idx) in t1.active_idx.iter().enumerate() {
                let l = lam_hat[r];
                let la = l.abs();
                let au = &pre.a_u_unit[idx * n_red..(idx + 1) * n_red];
                for j in 0..n_red {
                    let a = au[j];
                    du[j] = fmadd(a, l, du[j]);
                    abs_du[j] = fmadd(a.abs(), la, abs_du[j]);
                }
            }
            let g_k4 = higham_gamma_kkt(k + 4);
            if diag_h {
                let mut max_d_du = 0.0f64;
                for j in 0..n_red {
                    let du_abs_j = du[j].abs() + g_k4 * abs_du[j] + 1e-300;
                    max_d_du = max_fail_closed(max_d_du, l_h[j * n_red + j] * du_abs_j);
                }
                max_d_du
                    + 10.0 * u * u_d_l2
                    + higham_gamma_kkt(p_eff + 10) * f_norm_pt
                    + raw_f_shift
                    + 8.0 * u * sum_act_a_lam_abs
                    + ((k + n_red + 1) as f64) * 1e-240
            } else {
                let mut du_sq = 0.0f64;
                for j in 0..n_red {
                    let du_abs_j = du[j].abs() + g_k4 * abs_du[j] + 1e-300;
                    du_sq = fmadd(du_abs_j, du_abs_j, du_sq);
                }
                let du_l2 = du_sq.sqrt() * pad_n4;
                let term1 = we.eps_h * lt_z_ub;
                let term2 = tri_back_u;
                let term3 = we.eps_u_c + we.eps_u_th_fro * th_norm;
                let term5 = du_l2 + 4.0 * u * pad_n4 * sum_act_au_abs;
                let term6 = (1.0 + 4.0 * u) * sum_act_eps_au_abs;
                let subnorm_pad = ((k + 1) as f64) * 1e-50;
                let u_core = term1 + term2 + term3 + term5 + term6 + subnorm_pad;
                lh_op_ub * u_core
                    + raw_f_shift
                    + 4.0 * u * (lh_op_ub * (lt_z_ub + sum_act_au_abs) + f_norm_pt)
            }
        };

        let (primal_ub_final, comp_ub_final, stat_ub_final) = if let Some(eq) = eq_opt {
            let z_sum_l2 = eq.z0_const_l2 + eq.z0_th_fro * th_norm + z_op2_ub * z_l2_ub;
            let z_eval_back = higham_gamma_kkt(p_eff + n_red + 8)
                * (eq.z0_const_l2 + eq.z0_th_fro * th_norm + eq.z_fro_ub * z_l2_ub);
            let orig_back_err = z_eval_back + 4.0 * u * z_sum_l2;
            let z_orig_l2 = z_sum_l2 + orig_back_err;
            let r_eq_prim = eq.eq_prim_c_inf
                + eq.eq_prim_th_inf * th_inf_mid
                + eq.eq_null_inf * z_l2_ub
                + eq.eq_a_row_l2_max * orig_back_err
                + 2.0 * u * (eq.eq_a_row_l2_max * z_orig_l2);
            let g_orig_l2 = eq.eq_orig_h_op_ub * z_orig_l2
                + eq.eq_f_orig_c_l2
                + eq.eq_f_orig_th_col_l2_sum * th_inf_mid
                + sum_act_a_orig_lam_abs;
            let lam_eq_l2_ub = eq.eq_pinv_fro * g_orig_l2 * (1.0 + 4.0 * eq.eq_qr_ls_fac);
            let eq_comp_ub = lam_eq_l2_ub * r_eq_prim;
            let eq_ineq_drift = eq.eq_ineq_a_drift * z_l2_ub
                + eq.eq_ineq_b_drift_c
                + eq.eq_ineq_b_drift_th * th_inf_mid
                + eq.eq_orig_a_max_l2 * orig_back_err;
            let eq_stat_drift_l2 = eq.eq_stat_h_drift * z_l2_ub
                + eq.eq_stat_f_c_drift
                + eq.eq_stat_f_th_drift * th_inf_mid
                + eq.eq_stat_a_drift * sum_act_lam_abs
                + z_op2_ub * eq.eq_orig_h_op_ub * orig_back_err;
            let n_sqrt = (n_red as f64).sqrt();
            let r_stat_red_l2 = if is_mgs_qr && diag_h {
                n_sqrt * stat_ub
            } else {
                stat_ub + n_sqrt * raw_f_shift
            };
            let stat_orig_ub = eq.z_subspace_amp
                * (r_stat_red_l2 + eq_stat_drift_l2 + eq.z_leak_beta * g_orig_l2)
                + eq.eq_qr_ls_fac * g_orig_l2
                + 2.0 * u * (eq.eq_a_fro_ub * lam_eq_l2_ub + g_orig_l2);
            let prim_act_eff = if k > 0 {
                max_primal_act + eq_ineq_drift
            } else {
                0.0
            };
            let inact_eff = if prob.m_ineq > k {
                inact_primal_ub + eq_ineq_drift
            } else {
                0.0
            };
            let prim_eff = max_fail_closed(max_fail_closed(prim_act_eff, inact_eff), r_eq_prim);
            let comp_eff = max_fail_closed(
                if k > 0 {
                    max_comp + max_act_lam_abs * eq_ineq_drift
                } else {
                    0.0
                },
                eq_comp_ub,
            );
            (prim_eff, comp_eff, stat_orig_ub)
        } else {
            (
                max_fail_closed(max_primal_act, inact_primal_ub),
                max_comp,
                stat_ub,
            )
        };

        let kkt_ub = max_fail_closed(
            max_fail_closed(primal_ub_final / s_p_lb, max_dual / s_d_lb),
            max_fail_closed(comp_ub_final / (s_p_lb * s_d_lb), stat_ub_final / s_d_lb),
        );
        if kkt_ub.is_finite() && kkt_ub <= 5e-10 {
            return Some(kkt_ub);
        }
    }
    None
}

/// Evaluate `u_hat = g_u + F_u * theta` and `lam_tilde_hat = g_lam_tilde + F_lam_tilde * theta`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_u_and_lam(
    f_u: &[f64],
    g_u: &[f64],
    f_lam: &[f64],
    g_lam: &[f64],
    n_red: usize,
    k: usize,
    p_eff: usize,
    theta: &[f64],
    u_hat: &mut Vec<f64>,
    lam_hat: &mut Vec<f64>,
) {
    u_hat.resize(n_red, 0.0);
    lam_hat.resize(k, 0.0);
    for j in 0..n_red {
        let row = &f_u[j * p_eff..(j + 1) * p_eff];
        u_hat[j] = (0..p_eff).fold(g_u[j], |s, t| fmadd(row[t], theta[t], s));
    }
    for r in 0..k {
        let row = &f_lam[r * p_eff..(r + 1) * p_eff];
        lam_hat[r] = (0..p_eff).fold(g_lam[r], |s, t| fmadd(row[t], theta[t], s));
    }
}

/// Outcome of `try_chord_midpoint_witness`, retaining a valid interior `t_mid` step when rejected
/// only by `gate`, or signaling a pure perturbation-margin block when every raw slack passes `gate`.
pub(crate) enum ChordWitnessOut {
    Accepted {
        center: CenterVec,
        r_lb: f64,
        kkt_res: f64,
    },
    Rejected {
        t_mid: Option<f64>,
    },
    MarginBlocked {
        t_mid: f64,
        gate: f64,
        raw_r_lb: f64,
        kkt_failed: bool,
    },
}

#[allow(clippy::too_many_arguments)]
fn eval_unit_rows_at_step(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p_eff: usize,
    req: f64,
    hint: FacetHint<'_>,
    step: f64,
) -> Option<(CenterVec, f64)> {
    if !step.is_finite() || step <= 0.0 {
        return None;
    }
    crate::kkt_polish::stack_or_heap_f64!(theta_step, p_eff, 32);
    let mut r_lb = f64::INFINITY;
    let mut th_inf = 0.0f64;
    for j in 0..p_eff {
        let v = fmadd(step, hint.normal[j], hint.theta_f[j]);
        if !v.is_finite() {
            return None;
        }
        let box_s = (1.0 - v - 4e-16).min(1.0 + v - 4e-16);
        if box_s < req {
            return None;
        }
        r_lb = r_lb.min(box_s);
        th_inf = th_inf.max(v.abs());
        theta_step[j] = v;
    }
    let higham_g = ((p_eff + 3) as f64) * (0.5 * f64::EPSILON);
    let p_th_inf = (p_eff as f64) * th_inf;
    for r in 0..q_rows {
        let row = &a_rows[r * p_eff..(r + 1) * p_eff];
        let mut dot = 0.0f64;
        for t in 0..p_eff {
            dot = fmadd(row[t], theta_step[t], dot);
        }
        let br = b_rhs[r];
        let er = row_err_norm[r];
        let fm = higham_g * (p_th_inf + dot.abs()) + 4e-16 * (br.abs() + dot.abs());
        let mut s_lo = br - dot - er - fm;
        if !s_lo.is_finite() {
            return None;
        }
        if s_lo < req {
            if br - dot - er + fm < req {
                return None;
            }
            let (dn, en) = neumaier_dot_with_err(row, theta_step);
            s_lo = br - dn - en - er - 4e-16 * (br.abs() + dn.abs());
            if !s_lo.is_finite() || s_lo < req {
                return None;
            }
        }
        r_lb = r_lb.min(s_lo);
    }
    (r_lb.is_finite() && r_lb >= req).then(|| (CenterVec::from_slice(theta_step), r_lb))
}

/// Outward-step witness trying chord midpoint `t_mid_hint` first (when available), then `2.1 * r_cut`, then `1.05 * r_cut`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_unit_rows_outward_step_witness_with_tmid(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p_eff: usize,
    r_cut: f64,
    eps_target: f64,
    t_mid_hint: Option<f64>,
    hint: FacetHint<'_>,
) -> Option<(CenterVec, f64)> {
    if p_eff == 0 || hint.theta_f.len() != p_eff || hint.normal.len() != p_eff {
        return None;
    }
    let req = r_cut + eps_target;
    let wide_step = 2.1 * r_cut;
    let default_step = 1.05 * r_cut;
    if let Some(tm) = t_mid_hint {
        if tm.is_finite() && tm > req {
            if let Some(hit) =
                eval_unit_rows_at_step(a_rows, b_rhs, row_err_norm, q_rows, p_eff, req, hint, tm)
            {
                return Some(hit);
            }
            if (tm - default_step).abs() <= 1e-12 {
                return None;
            }
        }
    }
    if wide_step > req && t_mid_hint.is_none_or(|tm| (tm - wide_step).abs() > 1e-12) {
        if let Some(hit) = eval_unit_rows_at_step(
            a_rows,
            b_rhs,
            row_err_norm,
            q_rows,
            p_eff,
            req,
            hint,
            wide_step,
        ) {
            return Some(hit);
        }
    }
    eval_unit_rows_at_step(
        a_rows,
        b_rhs,
        row_err_norm,
        q_rows,
        p_eff,
        req,
        hint,
        default_step,
    )
}

/// Blocking constraint wall that tightened `t_max` along Ray 1 in `try_chord_midpoint_witness`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BlockWall {
    None,
    Box(usize, bool),
    DomainPoly(usize),
    Dual(usize),
    Inactive(usize),
}

#[inline(always)]
fn update_chord_step(
    c0: f64,
    cp: f64,
    wall: BlockWall,
    bidir: bool,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
) -> bool {
    if !c0.is_finite() || !cp.is_finite() {
        return false;
    }
    if cp.abs() <= 1e-14 {
        return c0 > 1e-12;
    }
    if cp < -1e-14 {
        let tmax = *t_max;
        if tmax.is_finite() && c0 > (-cp) * tmax {
            return tmax > *t_min;
        }
        let cand = c0 / (-cp);
        if !cand.is_finite() {
            return false;
        }
        if cand < tmax {
            *t_max = cand;
            *block_wall = wall;
        }
    } else if bidir || c0 < 0.0 {
        let tmin = *t_min;
        if tmin.is_finite() && (-c0) < cp * tmin {
            return *t_max > tmin;
        }
        let cand = (-c0) / cp;
        if !cand.is_finite() {
            return false;
        }
        if cand > tmin {
            *t_min = cand;
        }
    }
    *t_max > *t_min
}

/// Convert `src: &[f64]` into `dst: &mut [f32]` returning `false` if any element overflows `f32`.
#[inline]
pub(crate) fn cast_f64_to_f32_finite(src: &[f64], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    for i in 0..src.len() {
        let v = src[i] as f32;
        if !v.is_finite() {
            return false;
        }
        dst[i] = v;
    }
    true
}

/// Exact single-row `f64` chord evaluation used only on the cold 1-5 tight/boundary rows per
/// `f32` chord scan so `f32` rounding noise at the entry facet (`c0 ~ 0`) NEVER causes spurious
/// `t_min > 1e-6` or pinched-interval false chord rejections.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_chord_row_exact_f64(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    u0: &[f64],
    ud: &[f64],
    theta0: &[f64],
    dir: &[f64],
    row_i: usize,
    n_red: usize,
    p_eff: usize,
) -> (f64, f64) {
    let au = &a_u_unit[row_i * n_red..(row_i + 1) * n_red];
    let wt = &w_th_unit[row_i * p_eff..(row_i + 1) * p_eff];
    let (mut du0, mut dud) = (0.0f64, 0.0f64);
    for j in 0..n_red {
        let a = au[j];
        du0 = fmadd(a, u0[j], du0);
        dud = fmadd(a, ud[j], dud);
    }
    let (mut dwt0, mut dwtd) = (0.0f64, 0.0f64);
    for t in 0..p_eff {
        let w = wt[t];
        dwt0 = fmadd(w, theta0[t], dwt0);
        dwtd = fmadd(w, dir[t], dwtd);
    }
    ((w_const_unit[row_i] + dwt0) - du0, dwtd - dud)
}

struct ChordScanCtx<'a> {
    is_active: &'a [bool],
    au_wt_aosoa8_f32: &'a [f32],
    w_const_unit_f32: &'a [f32],
    a_u_unit: &'a [f64],
    w_const_unit: &'a [f64],
    w_th_unit: &'a [f64],
    nz_off: &'a [usize],
    nz_u0: &'a [f32],
    nz_ud: &'a [f32],
    theta0: &'a [f32],
    dir: &'a [f32],
    u0_64: &'a [f64],
    ud_64: &'a [f64],
    theta0_64: &'a [f64],
    dir_64: &'a [f64],
    t_mid1_32: f32,
    c0_exact_tol: f32,
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    bidir: bool,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn refine_and_update_chord_row<const DIR_ONLY: bool>(
    c: &ChordScanCtx<'_>,
    row_i: usize,
    c0_f32: f32,
    cp_f32: f32,
    bidir_eff: bool,
    cur_min: &mut f64,
    cur_max: &mut f64,
    cur_wall: &mut BlockWall,
) -> bool {
    let (c0_v, cp_v) =
        if !DIR_ONLY && (!c0_f32.is_finite() || !cp_f32.is_finite() || c0_f32 <= c.c0_exact_tol) {
            eval_chord_row_exact_f64(
                c.a_u_unit,
                c.w_const_unit,
                c.w_th_unit,
                c.u0_64,
                c.ud_64,
                c.theta0_64,
                c.dir_64,
                row_i,
                c.n_red,
                c.p_eff,
            )
        } else {
            (c0_f32 as f64, cp_f32 as f64)
        };
    update_chord_step(
        c0_v,
        cp_v,
        BlockWall::Inactive(row_i),
        bidir_eff,
        cur_min,
        cur_max,
        cur_wall,
    )
}

#[cfg(target_arch = "x86_64")]
macro_rules! avx2_aosoa8_dot2 {
    (@idx $base:expr, $off_ptr:expr, $k:expr) => {
        $base.add(*$off_ptr.add($k))
    };
    (@str $base:expr, _unused, $k:expr) => {
        $base.add(($k) * 8)
    };
    (@single $mode:tt, $base:expr, $off:tt, $len:expr, $s_ptr:expr, $v_zero:expr) => {{
        let (mut va, mut vb) = ($v_zero, $v_zero);
        let mut k = 0usize;
        while k + 2 <= $len {
            let v0 = _mm256_loadu_ps(avx2_aosoa8_dot2!(@$mode $base, $off, k));
            let v1 = _mm256_loadu_ps(avx2_aosoa8_dot2!(@$mode $base, $off, k + 1));
            va = _mm256_fmadd_ps(v0, _mm256_set1_ps(*$s_ptr.add(k)), va);
            vb = _mm256_fmadd_ps(v1, _mm256_set1_ps(*$s_ptr.add(k + 1)), vb);
            k += 2;
        }
        let mut v = _mm256_add_ps(va, vb);
        if k < $len {
            let v0 = _mm256_loadu_ps(avx2_aosoa8_dot2!(@$mode $base, $off, k));
            v = _mm256_fmadd_ps(v0, _mm256_set1_ps(*$s_ptr.add(k)), v);
        }
        v
    }};
    (@dual $mode:tt, $base:expr, $off:tt, $len:expr, $s0_ptr:expr, $s1_ptr:expr, $v_zero:expr) => {{
        let (mut v0a, mut v0b, mut v1a, mut v1b) = ($v_zero, $v_zero, $v_zero, $v_zero);
        let mut k = 0usize;
        while k + 2 <= $len {
            let a0 = _mm256_loadu_ps(avx2_aosoa8_dot2!(@$mode $base, $off, k));
            let a1 = _mm256_loadu_ps(avx2_aosoa8_dot2!(@$mode $base, $off, k + 1));
            v0a = _mm256_fmadd_ps(a0, _mm256_set1_ps(*$s0_ptr.add(k)), v0a);
            v1a = _mm256_fmadd_ps(a0, _mm256_set1_ps(*$s1_ptr.add(k)), v1a);
            v0b = _mm256_fmadd_ps(a1, _mm256_set1_ps(*$s0_ptr.add(k + 1)), v0b);
            v1b = _mm256_fmadd_ps(a1, _mm256_set1_ps(*$s1_ptr.add(k + 1)), v1b);
            k += 2;
        }
        let (mut v0, mut v1) = (_mm256_add_ps(v0a, v0b), _mm256_add_ps(v1a, v1b));
        if k < $len {
            let a0 = _mm256_loadu_ps(avx2_aosoa8_dot2!(@$mode $base, $off, k));
            v0 = _mm256_fmadd_ps(a0, _mm256_set1_ps(*$s0_ptr.add(k)), v0);
            v1 = _mm256_fmadd_ps(a0, _mm256_set1_ps(*$s1_ptr.add(k)), v1);
        }
        (v0, v1)
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_inactive_chord_avx2_f32<const DIR_ONLY: bool>(
    c: &ChordScanCtx<'_>,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
    c0_io: &mut [f32],
    cp_io: &mut [f32],
) -> bool {
    use core::arch::x86_64::*;

    let bidir_eff = DIR_ONLY || c.bidir;
    let (m_ineq, n_red, p_eff) = (c.m_ineq, c.n_red, c.p_eff);
    let tile_stride = (n_red + p_eff) * 8;
    let act_ptr = c.is_active.as_ptr();
    let aosoa_ptr = c.au_wt_aosoa8_f32.as_ptr();
    let wc_base = c.w_const_unit_f32.as_ptr();
    let nz_len = c.nz_off.len();
    let nz_off_ptr = c.nz_off.as_ptr();
    let nz_u0_ptr = c.nz_u0.as_ptr();
    let nz_ud_ptr = c.nz_ud.as_ptr();
    let th_ptr = c.theta0.as_ptr();
    let dr_ptr = c.dir.as_ptr();
    let c0_ptr = c0_io.as_mut_ptr();
    let cp_ptr = cp_io.as_mut_ptr();

    let (mut cur_min, mut cur_max, mut cur_wall) = (*t_min, *t_max, *block_wall);
    if !(cur_max > cur_min) {
        return false;
    }

    let v_zero = _mm256_setzero_ps();
    let v_zero_i = _mm_setzero_si128();
    let v_sign = _mm256_set1_ps(-0.0_f32);
    let v_pos_1e14 = _mm256_set1_ps(1e-14_f32);
    let v_neg_1e14 = _mm256_set1_ps(-1e-14_f32);
    let v_1e12 = _mm256_set1_ps(1e-12_f32);
    let v_tmid1 = if DIR_ONLY {
        _mm256_set1_ps(c.t_mid1_32)
    } else {
        v_zero
    };

    let mut tmax_fast = cur_max.is_finite() && cur_max > 1e-20 && cur_max < 1e30;
    let mut v_tmax_hi = if tmax_fast {
        _mm256_set1_ps((cur_max * 1.0001_f64) as f32)
    } else {
        v_zero
    };
    let mut tmin_fast = bidir_eff && cur_min.is_finite() && cur_min < -1e-20 && cur_min > -1e30;
    let mut v_neg_tmin_hi = if tmin_fast {
        _mm256_set1_ps(((-cur_min) * 1.0001_f64) as f32)
    } else {
        v_zero
    };

    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(8);
        let inact_m: u32 = if nl == 8 {
            let v_act = _mm_loadl_epi64(act_ptr.add(i) as *const __m128i);
            (_mm_movemask_epi8(_mm_cmpeq_epi8(v_act, v_zero_i)) as u32) & 0xFF
        } else {
            let mut m = 0u32;
            for l in 0..nl {
                if !*act_ptr.add(i + l) {
                    m |= 1u32 << l;
                }
            }
            m
        };
        if inact_m == 0 {
            i += 8;
            continue;
        }

        let blk_ptr = aosoa_ptr.add((i >> 3) * tile_stride);
        let au_ptr = blk_ptr;
        let wt_ptr = blk_ptr.add(n_red * 8);
        let is_dense = nz_len == n_red;
        let (v_c0, v_cp) = if DIR_ONLY {
            let v_c0 = _mm256_fmadd_ps(
                v_tmid1,
                _mm256_loadu_ps(cp_ptr.add(i)),
                _mm256_loadu_ps(c0_ptr.add(i)),
            );
            let v_ud = if is_dense {
                avx2_aosoa8_dot2!(@single str, au_ptr, _unused, n_red, nz_ud_ptr, v_zero)
            } else {
                avx2_aosoa8_dot2!(@single idx, au_ptr, nz_off_ptr, nz_len, nz_ud_ptr, v_zero)
            };
            let v_wtd = avx2_aosoa8_dot2!(@single str, wt_ptr, _unused, p_eff, dr_ptr, v_zero);
            (v_c0, _mm256_sub_ps(v_wtd, v_ud))
        } else {
            let (v_u0, v_ud) = if is_dense {
                avx2_aosoa8_dot2!(@dual str, au_ptr, _unused, n_red, nz_u0_ptr, nz_ud_ptr, v_zero)
            } else {
                avx2_aosoa8_dot2!(@dual idx, au_ptr, nz_off_ptr, nz_len, nz_u0_ptr, nz_ud_ptr, v_zero)
            };
            let (v_wt0, v_wtd) =
                avx2_aosoa8_dot2!(@dual str, wt_ptr, _unused, p_eff, th_ptr, dr_ptr, v_zero);
            (
                _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(wc_base.add(i)), v_wt0), v_u0),
                _mm256_sub_ps(v_wtd, v_ud),
            )
        };
        _mm256_storeu_ps(c0_ptr.add(i), v_c0);
        _mm256_storeu_ps(cp_ptr.add(i), v_cp);

        let v_fin = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(v_c0, v_c0), v_zero),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(v_cp, v_cp), v_zero),
        );
        let v_cp_lt = _mm256_cmp_ps::<_CMP_LT_OQ>(v_cp, v_neg_1e14);
        let v_cp_gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v_cp, v_pos_1e14);
        let v_safe_neg = if tmax_fast {
            _mm256_and_ps(
                v_cp_lt,
                _mm256_cmp_ps::<_CMP_GT_OQ>(
                    v_c0,
                    _mm256_mul_ps(_mm256_xor_ps(v_cp, v_sign), v_tmax_hi),
                ),
            )
        } else {
            v_zero
        };
        let v_safe_pos = if !bidir_eff {
            _mm256_and_ps(v_cp_gt, _mm256_cmp_ps::<_CMP_GE_OQ>(v_c0, v_zero))
        } else if tmin_fast {
            _mm256_and_ps(
                v_cp_gt,
                _mm256_cmp_ps::<_CMP_GT_OQ>(v_c0, _mm256_mul_ps(v_cp, v_neg_tmin_hi)),
            )
        } else {
            v_zero
        };
        let v_safe_mid = _mm256_andnot_ps(
            _mm256_or_ps(v_cp_lt, v_cp_gt),
            _mm256_cmp_ps::<_CMP_GT_OQ>(v_c0, v_1e12),
        );
        let v_safe = _mm256_and_ps(
            v_fin,
            _mm256_or_ps(_mm256_or_ps(v_safe_neg, v_safe_pos), v_safe_mid),
        );
        let safe_m = _mm256_movemask_ps(v_safe) as u32;
        let mut need_m = inact_m & !safe_m;
        while need_m != 0 {
            let l = need_m.trailing_zeros() as usize;
            need_m &= need_m - 1;
            let row_i = i + l;
            if !refine_and_update_chord_row::<DIR_ONLY>(
                c,
                row_i,
                *c0_ptr.add(row_i),
                *cp_ptr.add(row_i),
                bidir_eff,
                &mut cur_min,
                &mut cur_max,
                &mut cur_wall,
            ) {
                return false;
            }
            tmax_fast = cur_max.is_finite() && cur_max > 1e-20 && cur_max < 1e30;
            if tmax_fast {
                v_tmax_hi = _mm256_set1_ps((cur_max * 1.0001_f64) as f32);
            }
            if bidir_eff {
                tmin_fast = cur_min.is_finite() && cur_min < -1e-20 && cur_min > -1e30;
                if tmin_fast {
                    v_neg_tmin_hi = _mm256_set1_ps(((-cur_min) * 1.0001_f64) as f32);
                }
            }
        }
        i += 8;
    }

    *t_min = cur_min;
    *t_max = cur_max;
    *block_wall = cur_wall;
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_inactive_chord_neon_f32<const DIR_ONLY: bool>(
    c: &ChordScanCtx<'_>,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
    c0_io: &mut [f32],
    cp_io: &mut [f32],
) -> bool {
    use core::arch::aarch64::*;

    let bidir_eff = DIR_ONLY || c.bidir;
    let (m_ineq, n_red, p_eff) = (c.m_ineq, c.n_red, c.p_eff);
    let tile_stride = (n_red + p_eff) * 8;
    let act_ptr = c.is_active.as_ptr();
    let aosoa_ptr = c.au_wt_aosoa8_f32.as_ptr();
    let wc_base = c.w_const_unit_f32.as_ptr();
    let nz_len = c.nz_off.len();
    let c0_ptr = c0_io.as_mut_ptr();
    let cp_ptr = cp_io.as_mut_ptr();

    let (mut cur_min, mut cur_max, mut cur_wall) = (*t_min, *t_max, *block_wall);
    if !(cur_max > cur_min) {
        return false;
    }
    let v_zero = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(4);
        let mut inact_m = 0u32;
        for l in 0..nl {
            if !*act_ptr.add(i + l) {
                inact_m |= 1u32 << l;
            }
        }
        if inact_m == 0 {
            i += 4;
            continue;
        }
        let tile_ptr = if tile_stride > 0 {
            aosoa_ptr.add((i >> 3) * tile_stride + (i & 4))
        } else {
            aosoa_ptr
        };
        let wt_ptr = if p_eff > 0 {
            tile_ptr.add(n_red * 8)
        } else {
            tile_ptr
        };
        let (v_c0, v_cp) = if DIR_ONLY {
            let v_c0 = vfmaq_n_f32(
                vld1q_f32(c0_ptr.add(i)),
                vld1q_f32(cp_ptr.add(i)),
                c.t_mid1_32,
            );
            let mut v_ud = v_zero;
            for k in 0..nz_len {
                let off = *c.nz_off.get_unchecked(k);
                v_ud = vfmaq_n_f32(
                    v_ud,
                    vld1q_f32(tile_ptr.add(off)),
                    *c.nz_ud.get_unchecked(k),
                );
            }
            let mut v_wtd = v_zero;
            for t in 0..p_eff {
                v_wtd = vfmaq_n_f32(v_wtd, vld1q_f32(wt_ptr.add(t * 8)), *c.dir.get_unchecked(t));
            }
            (v_c0, vsubq_f32(v_wtd, v_ud))
        } else {
            let (mut v_u0, mut v_ud) = (v_zero, v_zero);
            for k in 0..nz_len {
                let av = vld1q_f32(tile_ptr.add(*c.nz_off.get_unchecked(k)));
                v_u0 = vfmaq_n_f32(v_u0, av, *c.nz_u0.get_unchecked(k));
                v_ud = vfmaq_n_f32(v_ud, av, *c.nz_ud.get_unchecked(k));
            }
            let (mut v_wt0, mut v_wtd) = (v_zero, v_zero);
            for t in 0..p_eff {
                let wv = vld1q_f32(wt_ptr.add(t * 8));
                v_wt0 = vfmaq_n_f32(v_wt0, wv, *c.theta0.get_unchecked(t));
                v_wtd = vfmaq_n_f32(v_wtd, wv, *c.dir.get_unchecked(t));
            }
            (
                vsubq_f32(vaddq_f32(vld1q_f32(wc_base.add(i)), v_wt0), v_u0),
                vsubq_f32(v_wtd, v_ud),
            )
        };
        vst1q_f32(c0_ptr.add(i), v_c0);
        vst1q_f32(cp_ptr.add(i), v_cp);
        let mut m = inact_m;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            let row_i = i + l;
            if !refine_and_update_chord_row::<DIR_ONLY>(
                c,
                row_i,
                *c0_ptr.add(row_i),
                *cp_ptr.add(row_i),
                bidir_eff,
                &mut cur_min,
                &mut cur_max,
                &mut cur_wall,
            ) {
                return false;
            }
        }
        i += 4;
    }
    *t_min = cur_min;
    *t_max = cur_max;
    *block_wall = cur_wall;
    true
}

#[cfg_attr(target_arch = "x86_64", cold, inline(never))]
fn scan_inactive_chord_scalar_f32<const DIR_ONLY: bool>(
    c: &ChordScanCtx<'_>,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
    c0_io: &mut [f32],
    cp_io: &mut [f32],
) -> bool {
    let bidir_eff = DIR_ONLY || c.bidir;
    let (m_ineq, n_red, p_eff) = (c.m_ineq, c.n_red, c.p_eff);
    let tile_stride = (n_red + p_eff) * 8;
    let nz_len = c.nz_off.len();
    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(4);
        if (0..nl).all(|l| c.is_active[i + l]) {
            i += 4;
            continue;
        }
        let tile_base = (i >> 3) * tile_stride + (i & 4);
        let (mut du0, mut dud) = ([0.0f32; 4], [0.0f32; 4]);
        for k in 0..nz_len {
            let base = tile_base + c.nz_off[k];
            let udj = c.nz_ud[k];
            if DIR_ONLY {
                for l in 0..nl {
                    dud[l] = fmadd_f32(c.au_wt_aosoa8_f32[base + l], udj, dud[l]);
                }
            } else {
                let u0j = c.nz_u0[k];
                for l in 0..nl {
                    let a = c.au_wt_aosoa8_f32[base + l];
                    du0[l] = fmadd_f32(a, u0j, du0[l]);
                    dud[l] = fmadd_f32(a, udj, dud[l]);
                }
            }
        }
        let (mut dwt0, mut dwtd) = ([0.0f32; 4], [0.0f32; 4]);
        for t in 0..p_eff {
            let base = tile_base + (n_red + t) * 8;
            let drt = c.dir[t];
            if DIR_ONLY {
                for l in 0..nl {
                    dwtd[l] = fmadd_f32(c.au_wt_aosoa8_f32[base + l], drt, dwtd[l]);
                }
            } else {
                let tht = c.theta0[t];
                for l in 0..nl {
                    let w = c.au_wt_aosoa8_f32[base + l];
                    dwt0[l] = fmadd_f32(w, tht, dwt0[l]);
                    dwtd[l] = fmadd_f32(w, drt, dwtd[l]);
                }
            }
        }
        for l in 0..nl {
            let row_i = i + l;
            if c.is_active[row_i] {
                continue;
            }
            let c0 = if DIR_ONLY {
                fmadd_f32(c.t_mid1_32, cp_io[row_i], c0_io[row_i])
            } else {
                (c.w_const_unit_f32[row_i] + dwt0[l]) - du0[l]
            };
            let cp = dwtd[l] - dud[l];
            c0_io[row_i] = c0;
            cp_io[row_i] = cp;
            if !refine_and_update_chord_row::<DIR_ONLY>(
                c, row_i, c0, cp, bidir_eff, t_min, t_max, block_wall,
            ) {
                return false;
            }
        }
        i += 4;
    }
    true
}

/// Pre-filter chord ray across domain box, domain polytope, and active dual constraints ONLY
/// (`O((p_eff + k_th + k) * p_eff)`), before computing `(u0, ud)` or scanning inactive rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_chord_box_poly_dual(
    prob: &NormalizedProblem<'_>,
    t1: &Tier1Scratch,
    theta0: &[f64],
    dir: &[f64],
    bidir: bool,
) -> Option<(f64, f64, BlockWall)> {
    let (p_eff, k) = (prob.p_eff, t1.active_idx.len());
    let (mut t_min, mut t_max) = if bidir {
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        (0.0f64, f64::INFINITY)
    };
    let mut block_wall = BlockWall::None;

    for j in 0..p_eff {
        if !update_chord_step(
            1.0 - theta0[j],
            -dir[j],
            BlockWall::Box(j, true),
            bidir,
            &mut t_min,
            &mut t_max,
            &mut block_wall,
        ) || !update_chord_step(
            1.0 + theta0[j],
            dir[j],
            BlockWall::Box(j, false),
            bidir,
            &mut t_min,
            &mut t_max,
            &mut block_wall,
        ) {
            return None;
        }
    }
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p_eff..(c + 1) * p_eff];
        let (mut d0, mut dd) = (0.0f64, 0.0f64);
        for j in 0..p_eff {
            let rj = row[j];
            d0 = fmadd(rj, theta0[j], d0);
            dd = fmadd(rj, dir[j], dd);
        }
        if !update_chord_step(
            prob.b_th_norm[c] - d0,
            -dd,
            BlockWall::DomainPoly(c),
            bidir,
            &mut t_min,
            &mut t_max,
            &mut block_wall,
        ) {
            return None;
        }
    }
    for r in 0..k {
        let row = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
        let (mut d0, mut dd) = (t1.g_lam_tilde[r], 0.0f64);
        for j in 0..p_eff {
            let rj = row[j];
            d0 = fmadd(rj, theta0[j], d0);
            dd = fmadd(rj, dir[j], dd);
        }
        if !update_chord_step(
            d0,
            dd,
            BlockWall::Dual(r),
            bidir,
            &mut t_min,
            &mut t_max,
            &mut block_wall,
        ) {
            return None;
        }
    }
    Some((t_min, t_max, block_wall))
}

/// Unified `f32` AoSoA-8 inactive-constraint chord scan (`DIR_ONLY = false` for Ray-1, `true` for Ray-2).
#[allow(clippy::too_many_arguments)]
fn scan_inactive_chord_dispatch_f32<const DIR_ONLY: bool>(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    theta0: &[f64],
    dir: &[f64],
    t_mid1: f64,
    bidir: bool,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
) -> bool {
    let (n_red, m_ineq, p_eff) = (prob.n_red, prob.m_ineq, prob.p_eff);
    if m_ineq == 0 {
        return true;
    }
    let t_mid1_32 = if DIR_ONLY { t_mid1 as f32 } else { 0.0 };
    if (DIR_ONLY && !t_mid1_32.is_finite())
        || !pre.f32_soa_valid
        || pre.m_pad8 < m_ineq
        || (pre.m_pad8 & 7) != 0
        || pre.au_wt_aosoa8_f32.len() < pre.m_pad8 * (n_red + p_eff)
        || (!DIR_ONLY && pre.w_const_unit_f32.len() < pre.m_pad8)
        || (DIR_ONLY
            && (t1.lazy.chord_c0.len() < pre.m_pad8 || t1.lazy.chord_cp.len() < pre.m_pad8))
    {
        return false;
    }
    // Uninitialized fixed stack scratch avoids 2,304 B per-call zero-init on hot chord scans;
    // falls back to exact-sized heap `Vec` only for `n_red > 128` / `p_need > 64`.
    use core::mem::MaybeUninit;
    #[inline(always)]
    fn uninit_scratch<'a, T: Copy, const N: usize>(
        stack: &'a mut [MaybeUninit<T>; N],
        heap: &'a mut Vec<MaybeUninit<T>>,
        len: usize,
    ) -> &'a mut [MaybeUninit<T>] {
        if len <= N {
            &mut stack[..len]
        } else {
            heap.resize(len, MaybeUninit::uninit());
            &mut heap[..len]
        }
    }
    let (mut off_s, mut off_h) = ([MaybeUninit::<usize>::uninit(); 128], Vec::new());
    let (mut u0_s, mut u0_h) = ([MaybeUninit::<f32>::uninit(); 128], Vec::new());
    let (mut ud_s, mut ud_h) = ([MaybeUninit::<f32>::uninit(); 128], Vec::new());
    let off_buf = uninit_scratch(&mut off_s, &mut off_h, n_red);
    let u0_buf = uninit_scratch(&mut u0_s, &mut u0_h, if DIR_ONLY { 0 } else { n_red });
    let ud_buf = uninit_scratch(&mut ud_s, &mut ud_h, n_red);
    let (mut nz_len, mut u0_inf) = (0usize, 0.0f32);
    for j in 0..n_red {
        let udj = t1.lazy.ud[j] as f32;
        let u0j = if DIR_ONLY { 0.0 } else { t1.lazy.u0[j] as f32 };
        if !udj.is_finite() || (!DIR_ONLY && !u0j.is_finite()) {
            return false;
        }
        if !DIR_ONLY {
            u0_inf = u0_inf.max(u0j.abs());
        }
        if udj != 0.0 || (!DIR_ONLY && u0j != 0.0) {
            off_buf[nz_len].write(j * 8);
            if !DIR_ONLY {
                u0_buf[nz_len].write(u0j);
            }
            ud_buf[nz_len].write(udj);
            nz_len += 1;
        }
    }
    // SAFETY: indices `0..nz_len` (`nz_len <= n_red`) were sequentially written above.
    let (nz_off, nz_u0, nz_ud) = unsafe {
        (
            core::slice::from_raw_parts(off_buf.as_ptr() as *const usize, nz_len),
            if DIR_ONLY {
                &[][..]
            } else {
                core::slice::from_raw_parts(u0_buf.as_ptr() as *const f32, nz_len)
            },
            core::slice::from_raw_parts(ud_buf.as_ptr() as *const f32, nz_len),
        )
    };

    let p_need = if DIR_ONLY { p_eff } else { 2 * p_eff };
    let (mut p_s, mut p_h) = ([MaybeUninit::<f32>::uninit(); 64], Vec::new());
    let p_raw = uninit_scratch(&mut p_s, &mut p_h, p_need);
    for slot in p_raw.iter_mut() {
        slot.write(0.0f32);
    }
    // SAFETY: all `p_need` slots in `p_raw` were initialized immediately above.
    let p_buf = unsafe { core::slice::from_raw_parts_mut(p_raw.as_mut_ptr() as *mut f32, p_need) };
    let mut th0_inf = 0.0f32;
    let (th0_32, dir_32): (&[f32], &[f32]) = if DIR_ONLY {
        if !cast_f64_to_f32_finite(&dir[..p_eff], p_buf) {
            return false;
        }
        (&[], p_buf)
    } else {
        let (a, b) = p_buf.split_at_mut(p_eff);
        if !cast_f64_to_f32_finite(&theta0[..p_eff], a) || !cast_f64_to_f32_finite(&dir[..p_eff], b)
        {
            return false;
        }
        for &v in a.iter() {
            th0_inf = th0_inf.max(v.abs());
        }
        (a, b)
    };
    let c0_exact_tol = 1e-4_f32.max(16.0 * f32::EPSILON * (1.0 + u0_inf + th0_inf));
    if !DIR_ONLY {
        t1.lazy.chord_c0.resize(pre.m_pad8, 0.0);
        t1.lazy.chord_cp.resize(pre.m_pad8, 0.0);
    }
    let u0_64 = if DIR_ONLY {
        &[][..]
    } else {
        &t1.lazy.u0[..n_red]
    };
    let ud_64 = if DIR_ONLY {
        &[][..]
    } else {
        &t1.lazy.ud[..n_red]
    };

    let ctx = ChordScanCtx {
        is_active: &t1.is_active,
        au_wt_aosoa8_f32: &pre.au_wt_aosoa8_f32,
        w_const_unit_f32: &pre.w_const_unit_f32,
        a_u_unit: &pre.a_u_unit,
        w_const_unit: &pre.w_const_unit,
        w_th_unit: &pre.w_th_unit,
        nz_off,
        nz_u0,
        nz_ud,
        theta0: th0_32,
        dir: dir_32,
        u0_64,
        ud_64,
        theta0_64: theta0,
        dir_64: dir,
        t_mid1_32,
        c0_exact_tol,
        m_ineq,
        n_red,
        p_eff,
        bidir,
    };
    #[cfg(target_arch = "x86_64")]
    if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
        debug_assert!(ctx.nz_off.iter().all(|&o| o + 8 <= n_red * 8));
        assert!(
            ctx.is_active.len() >= m_ineq
                && pre.m_pad8 >= m_ineq
                && (pre.m_pad8 & 7) == 0
                && ctx.au_wt_aosoa8_f32.len() >= pre.m_pad8 * (n_red + p_eff)
                && (DIR_ONLY || ctx.w_const_unit_f32.len() >= pre.m_pad8)
                && (DIR_ONLY || ctx.nz_u0.len() >= ctx.nz_off.len())
                && ctx.nz_ud.len() >= ctx.nz_off.len()
                && (DIR_ONLY || th0_32.len() >= p_eff)
                && dir_32.len() >= p_eff
                && t1.lazy.chord_c0.len() >= pre.m_pad8
                && t1.lazy.chord_cp.len() >= pre.m_pad8
        );
        // SAFETY: `CpuTier::active() >= Avx2Fma` verified AVX2+FMA at runtime and slice bounds are
        // asserted above (`nz_off` elements are constructed strictly as `j * 8` for `j < n_red`).
        return unsafe {
            scan_inactive_chord_avx2_f32::<DIR_ONLY>(
                &ctx,
                t_min,
                t_max,
                block_wall,
                &mut t1.lazy.chord_c0,
                &mut t1.lazy.chord_cp,
            )
        };
    }

    #[cfg(target_arch = "aarch64")]
    if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Neon {
        debug_assert!(ctx.nz_off.iter().all(|&o| o + 8 <= n_red * 8));
        assert!(
            ctx.is_active.len() >= m_ineq
                && pre.m_pad8 >= m_ineq
                && (pre.m_pad8 & 7) == 0
                && ctx.au_wt_aosoa8_f32.len() >= pre.m_pad8 * (n_red + p_eff)
                && (DIR_ONLY || ctx.w_const_unit_f32.len() >= pre.m_pad8)
                && (DIR_ONLY || ctx.nz_u0.len() >= ctx.nz_off.len())
                && ctx.nz_ud.len() >= ctx.nz_off.len()
                && (DIR_ONLY || th0_32.len() >= p_eff)
                && dir_32.len() >= p_eff
                && t1.lazy.chord_c0.len() >= pre.m_pad8
                && t1.lazy.chord_cp.len() >= pre.m_pad8
        );
        // SAFETY: `CpuTier::active() >= Neon` verified NEON at runtime and slice bounds are asserted above.
        return unsafe {
            scan_inactive_chord_neon_f32::<DIR_ONLY>(
                &ctx,
                t_min,
                t_max,
                block_wall,
                &mut t1.lazy.chord_c0,
                &mut t1.lazy.chord_cp,
            )
        };
    }

    scan_inactive_chord_scalar_f32::<DIR_ONLY>(
        &ctx,
        t_min,
        t_max,
        block_wall,
        &mut t1.lazy.chord_c0,
        &mut t1.lazy.chord_cp,
    )
}

#[allow(clippy::too_many_arguments)]
fn scan_inactive_chord_f32(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    theta0: &[f64],
    dir: &[f64],
    bidir: bool,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
) -> bool {
    scan_inactive_chord_dispatch_f32::<false>(
        prob, pre, t1, theta0, dir, 0.0, bidir, t_min, t_max, block_wall,
    )
}

#[allow(clippy::too_many_arguments)]
fn scan_chord_inactive_dir_only_f32(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    dir2: &[f64],
    t_mid1: f64,
    t_min: &mut f64,
    t_max: &mut f64,
    block_wall: &mut BlockWall,
) -> bool {
    scan_inactive_chord_dispatch_f32::<true>(
        prob,
        pre,
        t1,
        &[],
        dir2,
        t_mid1,
        true,
        t_min,
        t_max,
        block_wall,
    )
}

fn materialize_block_wall_normal(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    t1: &Tier1Scratch,
    u_law_ready: bool,
    wall: BlockWall,
    out: &mut [f64],
) -> bool {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    match wall {
        BlockWall::None => return false,
        BlockWall::Box(dim, is_pos) => {
            out.fill(0.0);
            out[dim] = if is_pos { 1.0 } else { -1.0 };
            return true;
        }
        BlockWall::DomainPoly(c) => {
            out.copy_from_slice(&prob.a_th_norm[c * p_eff..(c + 1) * p_eff]);
        }
        BlockWall::Dual(r) => {
            let row = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
            for t in 0..p_eff {
                out[t] = -row[t];
            }
        }
        BlockWall::Inactive(i) => {
            let au = &pre.a_u_unit[i * n_red..(i + 1) * n_red];
            let wt = &pre.w_th_unit[i * p_eff..(i + 1) * p_eff];
            for t in 0..p_eff {
                out[t] = -wt[t];
            }
            if u_law_ready {
                for j in 0..n_red {
                    let aij = au[j];
                    if aij == 0.0 {
                        continue;
                    }
                    let frow = &t1.f_u[j * p_eff..(j + 1) * p_eff];
                    for t in 0..p_eff {
                        out[t] = fmadd(aij, frow[t], out[t]);
                    }
                }
            } else {
                for (r, &act_idx) in t1.active_idx.iter().enumerate() {
                    let a_act = &pre.a_u_unit[act_idx * n_red..(act_idx + 1) * n_red];
                    let mut dot_a = 0.0f64;
                    for j in 0..n_red {
                        dot_a = fmadd(au[j], a_act[j], dot_a);
                    }
                    if dot_a == 0.0 {
                        continue;
                    }
                    let neg_dot_a = -dot_a;
                    let fl_r = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
                    for t in 0..p_eff {
                        out[t] = fmadd(neg_dot_a, fl_r[t], out[t]);
                    }
                }
            }
        }
    }
    let nrm = crate::kkt::overflow_safe_l2(out);
    if !nrm.is_finite() || nrm <= 1e-14 {
        return false;
    }
    let inv = 1.0 / nrm;
    for v in out.iter_mut() {
        *v *= inv;
    }
    out.iter().all(|v| v.is_finite())
}

enum InactRowStep {
    Ok,
    RejNone,
    RejTmid(usize),
}

#[derive(Copy, Clone)]
struct InactVerifyParams {
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    th_norm: f64,
    c_round: f64,
    u_f_fro: f64,
    u_eff_mag: f64,
    amp: f64,
    use_comp: bool,
    comp_c_w: f64,
    comp_c_self: f64,
    comp_dense_u_err: f64,
    gate: f64,
    u_law_ready: bool,
    e_u_mid: f64,
    sum_fl_row_l2: f64,
}

#[derive(Copy, Clone)]
struct FusedRowParams {
    near_gate: f64,
    step: f64,
    step_abs: f64,
    au_err_const: f64,
    wtn_err_coeff: f64,
    wci_err_coeff: f64,
    g2_pad: f64,
    sub_aff_pad: f64,
    amp_u_eff_th: f64,
    amp_u_eff: f64,
    amp_tiny: f64,
    one_plus_c_round: f64,
    u_f_fro_scaled: f64,
    comp_au_fixed: f64,
    comp_self_th: f64,
    inv_div_pad: f64,
}

/// Shared non-binding fast-accept check for both exact-`f64` and fused-`f32` inactive rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn try_fast_accept_inact_row(
    mu_raw: f64,
    mu_lo: f64,
    err_mu: f64,
    err_u_bnd: f64,
    u_raw_plus: f64,
    u_plus: f64,
    gate: f64,
    near_gate: f64,
    inv_div_pad: f64,
    raw_r_lb: &mut f64,
    r_lb: &mut f64,
) -> bool {
    if !(mu_raw.is_finite()
        && mu_raw > 0.0
        && mu_lo.is_finite()
        && mu_lo > 0.0
        && u_raw_plus.is_finite()
        && u_raw_plus > 0.0
        && u_plus.is_finite()
        && u_plus > 0.0
        && err_mu <= 0.1 * mu_raw
        && err_u_bnd <= 0.1 * u_raw_plus
        && err_mu <= 5e-5 * u_raw_plus)
    {
        return false;
    }
    let cur_raw = *raw_r_lb;
    let cur_cert = *r_lb;
    if cur_raw.is_finite() && cur_raw >= near_gate && cur_cert.is_finite() && cur_cert >= gate {
        let prod_raw = (cur_raw * inv_div_pad) * u_raw_plus;
        let prod_cert = (cur_cert * inv_div_pad) * u_plus;
        if prod_raw >= f64::MIN_POSITIVE
            && prod_cert >= f64::MIN_POSITIVE
            && mu_raw >= prod_raw
            && mu_lo >= prod_cert
        {
            return true;
        }
    }
    let raw_ratio = mu_raw / u_raw_plus;
    let cert_ratio = mu_lo / u_plus;
    if raw_ratio >= near_gate && cert_ratio >= gate {
        *raw_r_lb = cur_raw.min(raw_ratio);
        *r_lb = cur_cert.min(cert_ratio);
        return true;
    }
    false
}

fn verify_one_inactive_row_scalar(
    pre: &ProblemKktPrecomp,
    t1: &Tier1Scratch,
    theta_mid: &[f64],
    i: usize,
    u_mid_norm: f64,
    vp: &InactVerifyParams,
    raw_r_lb: &mut f64,
    r_lb: &mut f64,
    margin_blocked: &mut bool,
) -> InactRowStep {
    let (n_red, p_eff) = (vp.n_red, vp.p_eff);
    let au = &pre.a_u_unit[i * n_red..(i + 1) * n_red];
    let wt = &pre.w_th_unit[i * p_eff..(i + 1) * p_eff];
    let (dot_u, err_u) = neumaier_dot_with_err(au, &t1.lazy.u_hat);
    let (dot_wt, err_wt) = neumaier_dot_with_err(wt, theta_mid);
    let au_nrm = if pre.a_u_norms[i] > 0.0 { 1.0 } else { 0.0 };
    let (wtn, wci) = (pre.w_th_norms[i], pre.w_const_unit[i]);
    let mu_raw = (wci + dot_wt - dot_u)
        - err_u
        - err_wt
        - vp.c_round * (wci.abs() + wtn * vp.th_norm + au_nrm * u_mid_norm)
        - au_nrm * vp.e_u_mid;
    if !mu_raw.is_finite() || mu_raw <= 0.0 {
        return InactRowStep::RejNone;
    }
    let norm_mu_err =
        vp.amp * (au_nrm * vp.u_eff_mag * (1.0 + vp.th_norm) + wci.abs() + wtn + 1e-30);
    let norm_u_err = vp.amp * (au_nrm * vp.u_eff_mag + wtn + 1e-30);
    let (err_mu, err_u_bnd, has_comp_i) = if vp.use_comp {
        let mut err_u_row = 0.0f64;
        for d in 0..n_red {
            err_u_row = fmadd(au[d].abs(), t1.comp.err_u_tot[d], err_u_row);
        }
        let err_i_raw = vp.comp_c_w * pre.w_input_scale[i]
            + err_u_row
            + vp.comp_dense_u_err * au_nrm
            + vp.comp_c_self * (wci.abs() + wtn * vp.th_norm + dot_u.abs());
        (err_i_raw.min(norm_mu_err), err_i_raw.min(norm_u_err), true)
    } else {
        (norm_mu_err, norm_u_err, false)
    };
    let mu_lo = mu_raw - err_mu;
    let u_raw_plus = (1.0 + vp.c_round) * (wtn + au_nrm * vp.u_f_fro);
    let u_plus = u_raw_plus + err_u_bnd;
    if !mu_lo.is_finite() || !u_plus.is_finite() {
        return InactRowStep::RejNone;
    }
    if try_fast_accept_inact_row(
        mu_raw,
        mu_lo,
        err_mu,
        err_u_bnd,
        u_raw_plus,
        u_plus,
        vp.gate,
        2.0 * vp.gate,
        1.0 + 2.0 * f64::EPSILON,
        raw_r_lb,
        r_lb,
    ) {
        return InactRowStep::Ok;
    }
    if u_plus > 0.0 {
        if !(err_mu <= 0.1 * mu_raw && err_u_bnd <= 0.1 * u_raw_plus) {
            *margin_blocked = true;
        }
        let mut raw_ratio = if u_raw_plus > 0.0 {
            mu_raw / u_raw_plus
        } else {
            f64::INFINITY
        };
        let mut cert_ratio = if mu_lo > 0.0 {
            mu_lo / u_plus
        } else {
            f64::NEG_INFINITY
        };
        let need_exact = raw_ratio < 2.0 * vp.gate
            || (!*margin_blocked && mu_lo > 0.0 && cert_ratio < (*r_lb).min(vp.gate))
            || err_mu > 5e-5 * u_raw_plus;
        if need_exact {
            let (g_nrm, u_ex_raw) = if vp.u_law_ready {
                let g_nrm = exact_inactive_row_grad_norm(au, wt, &t1.f_u, n_red, p_eff);
                let u_ex = if has_comp_i {
                    g_nrm + vp.c_round * (wtn + g_nrm)
                } else {
                    g_nrm + vp.c_round * (wtn + au_nrm * vp.u_f_fro)
                };
                (g_nrm, u_ex)
            } else {
                let g_nrm = exact_inactive_row_grad_norm_factored(
                    &pre.a_u_unit,
                    &t1.active_idx,
                    &t1.f_lam_tilde,
                    au,
                    wt,
                    n_red,
                    p_eff,
                );
                let k_act = t1.active_idx.len();
                let u_ex = g_nrm
                    + vp.c_round * (wtn + au_nrm * vp.u_f_fro)
                    + au_nrm * higham_gamma_kkt(2 * n_red + 2 * k_act + 8) * vp.sum_fl_row_l2;
                (g_nrm, u_ex)
            };
            let u_ex = u_ex_raw + err_u_bnd;
            if !u_ex.is_finite() || !u_ex_raw.is_finite() {
                return InactRowStep::RejNone;
            }
            raw_ratio = if u_ex_raw > 0.0 {
                mu_raw / u_ex_raw
            } else {
                f64::INFINITY
            };
            cert_ratio = if mu_lo > 0.0 {
                if u_ex > 0.0 {
                    mu_lo / u_ex
                } else {
                    f64::INFINITY
                }
            } else {
                f64::NEG_INFINITY
            };
            if g_nrm > 1e-14 * u_raw_plus.max(1.0) {
                let exact_err_unit = err_mu / g_nrm;
                let exact_err_cap = (0.1 * raw_ratio).min(5e-5);
                if !exact_err_unit.is_finite() || exact_err_unit > exact_err_cap {
                    *margin_blocked = true;
                }
            }
        }
        if raw_ratio < vp.gate {
            return InactRowStep::RejTmid(i);
        }
        *raw_r_lb = (*raw_r_lb).min(raw_ratio);
        if cert_ratio < vp.gate {
            *margin_blocked = true;
        } else {
            *r_lb = (*r_lb).min(cert_ratio);
        }
    } else if mu_lo <= 0.0 || err_mu > 0.1 * mu_raw {
        *margin_blocked = true;
    }
    InactRowStep::Ok
}

/// Certified ray-affine Higham `f32` error metadata enabling `verify_witness_point_at_theta` to
/// fast-skip >92% of non-binding inactive rows directly from `f32` `(chord_c0[i], chord_cp[i])`
/// without reading `f64` `a_u_unit` or `w_th_unit`.
#[derive(Copy, Clone, Debug)]
struct FusedChordMeta {
    step: f64,
    u_mid_norm_ub: f64,
    au_aff_err: f64,
    wt_aff_err: f64,
    wc_aff_err: f64,
    sub_aff_pad: f64,
}

#[inline]
fn eval_u_only(
    f_u: &[f64],
    g_u: &[f64],
    n_red: usize,
    p_eff: usize,
    theta: &[f64],
    u_hat: &mut Vec<f64>,
) -> f64 {
    u_hat.resize(n_red, 0.0);
    let mut u_sq = 0.0f64;
    for j in 0..n_red {
        let row = &f_u[j * p_eff..(j + 1) * p_eff];
        let mut s = g_u[j];
        for t in 0..p_eff {
            s = fmadd(row[t], theta[t], s);
        }
        u_hat[j] = s;
        u_sq = fmadd(s, s, u_sq);
    }
    u_sq.sqrt() * (1.0 + higham_gamma_kkt(n_red + 2))
}

#[inline]
fn eval_u_from_lam_hat(
    a_u_unit: &[f64],
    active_idx: &[usize],
    lam_hat: &[f64],
    n_red: usize,
    u_hat: &mut Vec<f64>,
) -> f64 {
    u_hat.resize(n_red, 0.0);
    u_hat.fill(0.0);
    for (r, &idx) in active_idx.iter().enumerate() {
        let nl = -lam_hat[r];
        let a_row = &a_u_unit[idx * n_red..(idx + 1) * n_red];
        for j in 0..n_red {
            u_hat[j] = fmadd(a_row[j], nl, u_hat[j]);
        }
    }
    let mut u_sq = 0.0f64;
    for &v in u_hat.iter() {
        u_sq = fmadd(v, v, u_sq);
    }
    u_sq.sqrt() * (1.0 + higham_gamma_kkt(n_red + 2))
}

#[inline]
fn eval_u_only_dispatch(
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    n_red: usize,
    p_eff: usize,
    theta: &[f64],
    u_law_ready: bool,
) -> f64 {
    if u_law_ready {
        eval_u_only(&t1.f_u, &t1.g_u, n_red, p_eff, theta, &mut t1.lazy.u_hat)
    } else {
        eval_u_from_lam_hat(
            &pre.a_u_unit,
            &t1.active_idx,
            &t1.lazy.lam_hat,
            n_red,
            &mut t1.lazy.u_hat,
        )
    }
}

/// Cold direct inactive-row verification (reached only when `fused_chord` is `None`).
fn verify_inactive_rows_direct(
    pre: &ProblemKktPrecomp,
    t1: &Tier1Scratch,
    theta_mid: &[f64],
    u_mid_norm: f64,
    vp: &InactVerifyParams,
    raw_r_lb: &mut f64,
    r_lb: &mut f64,
    margin_blocked: &mut bool,
) -> InactRowStep {
    for i in 0..vp.m_ineq {
        if t1.is_active[i] {
            continue;
        }
        let step = verify_one_inactive_row_scalar(
            pre,
            t1,
            theta_mid,
            i,
            u_mid_norm,
            vp,
            raw_r_lb,
            r_lb,
            margin_blocked,
        );
        if !matches!(step, InactRowStep::Ok) {
            return step;
        }
    }
    InactRowStep::Ok
}

/// Single-row exact `f64` fused Higham check with scalar `f64` fallback (`verify_one_inactive_row_scalar`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn verify_one_fused_row_f64(
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    theta_mid: &[f64],
    i: usize,
    u_mid_norm: &mut f64,
    u_ready: &mut bool,
    vp: &InactVerifyParams,
    fp: &FusedRowParams,
    raw_r_lb: &mut f64,
    r_lb: &mut f64,
    margin_blocked: &mut bool,
) -> InactRowStep {
    let c0_i = t1.lazy.chord_c0[i] as f64;
    let cp_i = t1.lazy.chord_cp[i] as f64;
    let has_au = pre.a_u_norms[i] > 0.0;
    let wtn = pre.w_th_norms[i];
    let wci_abs = pre.w_const_unit[i].abs();
    if c0_i.is_finite() && cp_i.is_finite() {
        let err_tot_aff = (if has_au { fp.au_err_const } else { 0.0 })
            + wtn * fp.wtn_err_coeff
            + wci_abs * fp.wci_err_coeff
            + fp.g2_pad * (c0_i.abs() + fp.step_abs * cp_i.abs())
            + fp.sub_aff_pad;
        let mu_raw_aff = fmadd(fp.step, cp_i, c0_i) - err_tot_aff;
        let norm_mu_err =
            (if has_au { fp.amp_u_eff_th } else { 0.0 }) + vp.amp * (wci_abs + wtn) + fp.amp_tiny;
        let norm_u_err = (if has_au { fp.amp_u_eff } else { 0.0 }) + vp.amp * wtn + fp.amp_tiny;
        let (err_mu_aff, err_u_aff) = if vp.use_comp {
            let err_i_aff = vp.comp_c_w * pre.w_input_scale[i]
                + (if has_au { fp.comp_au_fixed } else { 0.0 })
                + vp.comp_c_self * wci_abs
                + fp.comp_self_th * wtn;
            (err_i_aff.min(norm_mu_err), err_i_aff.min(norm_u_err))
        } else {
            (norm_mu_err, norm_u_err)
        };
        let mu_lo_aff = mu_raw_aff - err_mu_aff;
        let u_raw_plus = fp.one_plus_c_round * wtn + (if has_au { fp.u_f_fro_scaled } else { 0.0 });
        let u_plus = u_raw_plus + err_u_aff;
        if try_fast_accept_inact_row(
            mu_raw_aff,
            mu_lo_aff,
            err_mu_aff,
            err_u_aff,
            u_raw_plus,
            u_plus,
            vp.gate,
            fp.near_gate,
            fp.inv_div_pad,
            raw_r_lb,
            r_lb,
        ) {
            return InactRowStep::Ok;
        }
    }
    if !*u_ready {
        *u_mid_norm = eval_u_only_dispatch(pre, t1, vp.n_red, vp.p_eff, theta_mid, vp.u_law_ready);
        *u_ready = true;
    }
    verify_one_inactive_row_scalar(
        pre,
        t1,
        theta_mid,
        i,
        *u_mid_norm,
        vp,
        raw_r_lb,
        r_lb,
        margin_blocked,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn f32_hi_pad(v: f64) -> f32 {
    crate::kkt_precomp::f64_to_f32_nonneg_hi(v * (1.0 + 32.0 * (f32::EPSILON as f64)))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn f32_lo_pad(v: f64) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        return 0.0f32;
    }
    let scaled = v * (1.0 - 32.0 * (f32::EPSILON as f64));
    if scaled <= 0.0 {
        return 0.0f32;
    }
    let f = scaled as f32;
    if !f.is_finite() || f <= 0.0 {
        0.0f32
    } else if (f as f64) > scaled {
        f32::from_bits(f.to_bits() - 1)
    } else {
        f
    }
}

/// 8-wide `f32` AVX2 fast-skip pass for [`verify_inactive_rows_fused`]: certifies >99.5% of
/// non-binding inactive rows in ~8 vector instructions with ZERO divisions and ZERO `f64` reads,
/// using strict upward-rounded error envelopes so every skipped lane is mathematically proven
/// non-binding in exact `f64`. Any tight, updating, or non-finite lane falls cleanly into
/// [`verify_one_fused_row_f64`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn verify_inactive_rows_fused_avx2_f32(
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    theta_mid: &[f64],
    u_mid_norm: &mut f64,
    u_ready: &mut bool,
    vp: &InactVerifyParams,
    fp: &FusedRowParams,
    raw_r_lb: &mut f64,
    r_lb: &mut f64,
    margin_blocked: &mut bool,
) -> InactRowStep {
    use core::arch::x86_64::*;

    let m_ineq = vp.m_ineq;
    let step_32 = fp.step as f32;
    let step_cast_err = (fp.step - (step_32 as f64)).abs();
    let u32_half = 0.5 * (f32::EPSILON as f64);
    let f32_min = f32::MIN_POSITIVE as f64;

    let v_zero = _mm256_setzero_ps();
    let v_zero_i = _mm_setzero_si128();
    let v_sign = _mm256_set1_ps(-0.0_f32);
    let v_step = _mm256_set1_ps(step_32);
    let v_step_abs_hi = _mm256_set1_ps(f32_hi_pad(fp.step_abs));
    let v_au_err_hi = _mm256_set1_ps(f32_hi_pad(fp.au_err_const));
    let v_wtn_err_hi = _mm256_set1_ps(f32_hi_pad(fp.wtn_err_coeff));
    let v_wci_err_hi = _mm256_set1_ps(f32_hi_pad(fp.wci_err_coeff));
    let v_g2_hi = _mm256_set1_ps(f32_hi_pad(fp.g2_pad + 8.0 * u32_half));
    let v_step_cp_err = _mm256_set1_ps(f32_hi_pad(step_cast_err));
    let v_sub_hi = _mm256_set1_ps(f32_hi_pad(fp.sub_aff_pad + 16.0 * f32_min));
    let v_amp_hi = _mm256_set1_ps(f32_hi_pad(vp.amp));
    let v_amp_u_th_hi = _mm256_set1_ps(f32_hi_pad(fp.amp_u_eff_th));
    let v_amp_u_hi = _mm256_set1_ps(f32_hi_pad(fp.amp_u_eff));
    let v_amp_tiny_hi = _mm256_set1_ps(f32_hi_pad(fp.amp_tiny + 4.0 * f32_min));
    let v_comp_cw_hi = _mm256_set1_ps(f32_hi_pad(vp.comp_c_w));
    let v_comp_au_hi = _mm256_set1_ps(f32_hi_pad(fp.comp_au_fixed));
    let v_comp_self_hi = _mm256_set1_ps(f32_hi_pad(vp.comp_c_self));
    let v_comp_th_hi = _mm256_set1_ps(f32_hi_pad(fp.comp_self_th));
    let v_one_cr_hi = _mm256_set1_ps(f32_hi_pad(fp.one_plus_c_round));
    let v_one_cr_lo = _mm256_set1_ps(f32_lo_pad(fp.one_plus_c_round));
    let v_uf_hi = _mm256_set1_ps(f32_hi_pad(fp.u_f_fro_scaled));
    let v_uf_lo = _mm256_set1_ps(f32_lo_pad(fp.u_f_fro_scaled));
    let v_2fmin = _mm256_set1_ps(4.0 * f32::MIN_POSITIVE);
    let v_shrink = _mm256_set1_ps(1.0_f32 - 8.0 * f32::EPSILON);
    let v_grow = _mm256_set1_ps(1.0_f32 + 8.0 * f32::EPSILON);
    let v_cap_01 = _mm256_set1_ps(0.099_f32);
    let v_cap_5e5 = _mm256_set1_ps(4.99e-5_f32);

    let mut fast_gate_ok = step_32.is_finite()
        && raw_r_lb.is_finite()
        && *raw_r_lb >= fp.near_gate
        && r_lb.is_finite()
        && *r_lb >= vp.gate;
    let mut cur_raw_hi_32 = if fast_gate_ok {
        f32_hi_pad((*raw_r_lb) * fp.inv_div_pad)
    } else {
        f32::INFINITY
    };
    let mut cur_cert_hi_32 = if fast_gate_ok {
        f32_hi_pad((*r_lb) * fp.inv_div_pad)
    } else {
        f32::INFINITY
    };
    if !cur_raw_hi_32.is_finite() || !cur_cert_hi_32.is_finite() {
        fast_gate_ok = false;
    }
    let mut v_cur_raw_hi = _mm256_set1_ps(cur_raw_hi_32);
    let mut v_cur_cert_hi = _mm256_set1_ps(cur_cert_hi_32);

    let act_ptr = t1.is_active.as_ptr();
    let c0_ptr = t1.lazy.chord_c0.as_ptr();
    let cp_ptr = t1.lazy.chord_cp.as_ptr();
    let has_ptr = pre.has_au_f32.as_ptr();
    let wtn_ptr = pre.w_th_norms_f32_hi.as_ptr();
    let wca_ptr = pre.w_const_abs_f32_hi.as_ptr();
    let win_ptr = pre.w_input_scale_f32_hi.as_ptr();

    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(8);
        let inact_m: u32 = if nl == 8 {
            let v_act = _mm_loadl_epi64(act_ptr.add(i) as *const __m128i);
            (_mm_movemask_epi8(_mm_cmpeq_epi8(v_act, v_zero_i)) as u32) & 0xFF
        } else {
            let mut m = 0u32;
            for l in 0..nl {
                if !*act_ptr.add(i + l) {
                    m |= 1u32 << l;
                }
            }
            m
        };
        if inact_m == 0 {
            i += 8;
            continue;
        }

        let mut need_m = inact_m;
        if fast_gate_ok {
            let v_c0 = _mm256_loadu_ps(c0_ptr.add(i));
            let v_cp = _mm256_loadu_ps(cp_ptr.add(i));
            let v_has = _mm256_loadu_ps(has_ptr.add(i));
            let v_wtn = _mm256_loadu_ps(wtn_ptr.add(i));
            let v_wca = _mm256_loadu_ps(wca_ptr.add(i));

            let v_abs_c0 = _mm256_andnot_ps(v_sign, v_c0);
            let v_abs_cp = _mm256_andnot_ps(v_sign, v_cp);
            let v_mag_c = _mm256_fmadd_ps(v_step_abs_hi, v_abs_cp, v_abs_c0);
            let mut v_err_tot = _mm256_fmadd_ps(v_has, v_au_err_hi, v_sub_hi);
            v_err_tot = _mm256_fmadd_ps(v_wtn, v_wtn_err_hi, v_err_tot);
            v_err_tot = _mm256_fmadd_ps(v_wca, v_wci_err_hi, v_err_tot);
            v_err_tot = _mm256_fmadd_ps(v_g2_hi, v_mag_c, v_err_tot);
            v_err_tot = _mm256_fmadd_ps(v_step_cp_err, v_abs_cp, v_err_tot);

            let v_mu_raw_lo = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_fmadd_ps(v_step, v_cp, v_c0), v_err_tot),
                v_shrink,
            );

            let v_norm_mu = _mm256_fmadd_ps(
                v_has,
                v_amp_u_th_hi,
                _mm256_fmadd_ps(v_amp_hi, _mm256_add_ps(v_wca, v_wtn), v_amp_tiny_hi),
            );
            let v_norm_u = _mm256_fmadd_ps(
                v_has,
                v_amp_u_hi,
                _mm256_fmadd_ps(v_amp_hi, v_wtn, v_amp_tiny_hi),
            );
            let (v_err_mu_hi, v_err_u_hi) = if vp.use_comp {
                let v_win = _mm256_loadu_ps(win_ptr.add(i));
                let mut v_ci = _mm256_mul_ps(v_comp_cw_hi, v_win);
                v_ci = _mm256_fmadd_ps(v_has, v_comp_au_hi, v_ci);
                v_ci = _mm256_fmadd_ps(v_comp_self_hi, v_wca, v_ci);
                v_ci = _mm256_fmadd_ps(v_comp_th_hi, v_wtn, v_ci);
                (
                    _mm256_min_ps(v_ci, v_norm_mu),
                    _mm256_min_ps(v_ci, v_norm_u),
                )
            } else {
                (v_norm_mu, v_norm_u)
            };

            let v_mu_lo_lo = _mm256_mul_ps(_mm256_sub_ps(v_mu_raw_lo, v_err_mu_hi), v_shrink);
            let v_u_raw_hi = _mm256_fmadd_ps(v_has, v_uf_hi, _mm256_mul_ps(v_one_cr_hi, v_wtn));
            let v_u_raw_lo = _mm256_max_ps(
                _mm256_sub_ps(
                    _mm256_fmadd_ps(v_has, v_uf_lo, _mm256_mul_ps(v_one_cr_lo, v_wtn)),
                    v_2fmin,
                ),
                v_zero,
            );
            let v_u_plus_hi = _mm256_mul_ps(_mm256_add_ps(v_u_raw_hi, v_err_u_hi), v_grow);

            let v_fin = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(v_c0, v_c0), v_zero),
                _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(v_cp, v_cp), v_zero),
            );
            let v_pos = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_GT_OQ>(v_mu_lo_lo, v_zero),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(v_u_raw_lo, v_zero),
                ),
                _mm256_cmp_ps::<_CMP_GT_OQ>(v_mu_raw_lo, v_zero),
            );
            let v_caps = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(v_err_mu_hi, _mm256_mul_ps(v_cap_01, v_mu_raw_lo)),
                    _mm256_cmp_ps::<_CMP_LE_OQ>(v_err_u_hi, _mm256_mul_ps(v_cap_01, v_u_raw_lo)),
                ),
                _mm256_cmp_ps::<_CMP_LE_OQ>(v_err_mu_hi, _mm256_mul_ps(v_cap_5e5, v_u_raw_lo)),
            );
            let v_bnd = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(v_mu_raw_lo, _mm256_mul_ps(v_cur_raw_hi, v_u_raw_hi)),
                _mm256_cmp_ps::<_CMP_GE_OQ>(v_mu_lo_lo, _mm256_mul_ps(v_cur_cert_hi, v_u_plus_hi)),
            );
            let v_pass = _mm256_and_ps(_mm256_and_ps(v_fin, v_pos), _mm256_and_ps(v_caps, v_bnd));
            let pass_m = _mm256_movemask_ps(v_pass) as u32;
            need_m = inact_m & !pass_m;
        }

        while need_m != 0 {
            let l = need_m.trailing_zeros() as usize;
            need_m &= need_m - 1;
            let row_i = i + l;
            let prev_raw = *raw_r_lb;
            let prev_cert = *r_lb;
            let step_res = verify_one_fused_row_f64(
                pre,
                t1,
                theta_mid,
                row_i,
                u_mid_norm,
                u_ready,
                vp,
                fp,
                raw_r_lb,
                r_lb,
                margin_blocked,
            );
            if !matches!(step_res, InactRowStep::Ok) {
                return step_res;
            }
            if *raw_r_lb != prev_raw || *r_lb != prev_cert {
                fast_gate_ok = step_32.is_finite()
                    && raw_r_lb.is_finite()
                    && *raw_r_lb >= fp.near_gate
                    && r_lb.is_finite()
                    && *r_lb >= vp.gate;
                if fast_gate_ok {
                    cur_raw_hi_32 = f32_hi_pad((*raw_r_lb) * fp.inv_div_pad);
                    cur_cert_hi_32 = f32_hi_pad((*r_lb) * fp.inv_div_pad);
                    if cur_raw_hi_32.is_finite() && cur_cert_hi_32.is_finite() {
                        v_cur_raw_hi = _mm256_set1_ps(cur_raw_hi_32);
                        v_cur_cert_hi = _mm256_set1_ps(cur_cert_hi_32);
                    } else {
                        fast_gate_ok = false;
                    }
                }
            }
        }
        i += 8;
    }
    InactRowStep::Ok
}

#[allow(clippy::too_many_arguments)]
fn verify_inactive_rows_fused(
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    theta_mid: &[f64],
    u_mid_norm: &mut f64,
    u_ready: &mut bool,
    vp: &InactVerifyParams,
    fused: FusedChordMeta,
    raw_r_lb: &mut f64,
    r_lb: &mut f64,
    margin_blocked: &mut bool,
) -> InactRowStep {
    let u = 0.5 * f64::EPSILON;
    let step = fused.step;
    let step_abs = step.abs();
    let g2 = higham_gamma_kkt(2);
    let pad_outer = 1.0 + 8.0 * u;
    let u_mid_norm_ub = fused.u_mid_norm_ub;
    let au_aff_err = fused.au_aff_err;
    let wt_aff_err = fused.wt_aff_err;
    let wc_aff_err = fused.wc_aff_err;
    let g2_pad = pad_outer * g2;
    let sub_aff_pad = fused.sub_aff_pad;
    let near_gate = 2.0 * vp.gate;

    let fused_ready = step.is_finite()
        && u_mid_norm_ub.is_finite()
        && au_aff_err.is_finite()
        && wt_aff_err.is_finite()
        && wc_aff_err.is_finite()
        && sub_aff_pad.is_finite()
        && t1.lazy.chord_c0.len() >= vp.m_ineq
        && t1.lazy.chord_cp.len() >= vp.m_ineq;
    if !fused_ready {
        if !*u_ready {
            *u_mid_norm =
                eval_u_only_dispatch(pre, t1, vp.n_red, vp.p_eff, theta_mid, vp.u_law_ready);
            *u_ready = true;
        }
        return verify_inactive_rows_direct(
            pre,
            t1,
            theta_mid,
            *u_mid_norm,
            vp,
            raw_r_lb,
            r_lb,
            margin_blocked,
        );
    }

    let err_u_tot_l2 = if vp.use_comp {
        let mut s2 = 0.0f64;
        for d in 0..vp.n_red {
            let e = t1.comp.err_u_tot[d];
            s2 = fmadd(e, e, s2);
        }
        s2.sqrt() * (1.0 + higham_gamma_kkt(vp.n_red + 4))
    } else {
        0.0
    };
    let au_unit_pad = 1.0 + 4.0 * u;
    let pad2 = 1.0 + 2.0 * u;
    let inv_div_pad = 1.0 + 4.0 * u;
    let one_plus_c_round = 1.0 + vp.c_round;
    let fp = FusedRowParams {
        near_gate,
        step,
        step_abs,
        au_err_const: (au_aff_err + vp.c_round * u_mid_norm_ub + vp.e_u_mid) * pad2,
        wtn_err_coeff: (wt_aff_err + vp.c_round * vp.th_norm) * pad2,
        wci_err_coeff: (wc_aff_err + vp.c_round) * pad2,
        g2_pad,
        sub_aff_pad,
        amp_u_eff_th: vp.amp * vp.u_eff_mag * (1.0 + vp.th_norm) * pad2,
        amp_u_eff: vp.amp * vp.u_eff_mag * pad2,
        amp_tiny: vp.amp * 1e-30,
        one_plus_c_round,
        u_f_fro_scaled: one_plus_c_round * vp.u_f_fro,
        comp_au_fixed: (au_unit_pad * err_u_tot_l2
            + vp.comp_dense_u_err
            + vp.comp_c_self * au_unit_pad * u_mid_norm_ub)
            * inv_div_pad,
        comp_self_th: vp.comp_c_self * vp.th_norm * pad2,
        inv_div_pad,
    };

    #[cfg(target_arch = "x86_64")]
    if vp.m_ineq >= 8
        && pre.f32_soa_valid
        && pre.m_pad8 >= vp.m_ineq
        && (pre.m_pad8 & 7) == 0
        && t1.lazy.chord_c0.len() >= pre.m_pad8
        && t1.lazy.chord_cp.len() >= pre.m_pad8
        && pre.has_au_f32.len() >= pre.m_pad8
        && pre.w_th_norms_f32_hi.len() >= pre.m_pad8
        && pre.w_const_abs_f32_hi.len() >= pre.m_pad8
        && pre.w_input_scale_f32_hi.len() >= pre.m_pad8
        && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
    {
        assert!(t1.is_active.len() >= vp.m_ineq);
        // SAFETY: `CpuTier::active() >= Avx2Fma` verified at runtime and all `m_pad8` slice lengths verified above.
        return unsafe {
            verify_inactive_rows_fused_avx2_f32(
                pre,
                t1,
                theta_mid,
                u_mid_norm,
                u_ready,
                vp,
                &fp,
                raw_r_lb,
                r_lb,
                margin_blocked,
            )
        };
    }

    for i in 0..vp.m_ineq {
        if t1.is_active[i] {
            continue;
        }
        let step_res = verify_one_fused_row_f64(
            pre,
            t1,
            theta_mid,
            i,
            u_mid_norm,
            u_ready,
            vp,
            &fp,
            raw_r_lb,
            r_lb,
            margin_blocked,
        );
        if !matches!(step_res, InactRowStep::Ok) {
            return step_res;
        }
    }
    InactRowStep::Ok
}

/// Fast eligibility predicate for `try_chord_midpoint_witness`, shared with `kkt_lazy` pre-screen.
#[inline]
pub(crate) fn chord_witness_eligible(
    prob: &NormalizedProblem<'_>,
    amp: f64,
    amp_dual: f64,
    inv_r_fro2: f64,
    is_mgs_qr: bool,
    hint: FacetHint<'_>,
) -> bool {
    let max_fro2 = if is_mgs_qr { 1e10 } else { 1e7 };
    inv_r_fro2.is_finite()
        && inv_r_fro2 >= 0.0
        && inv_r_fro2 <= max_fro2
        && amp.is_finite()
        && amp <= 1e-4
        && amp_dual.is_finite()
        && amp_dual <= 1e-4
        && prob.cond_l_h.is_finite()
        && prob.cond_l_h <= 1e4
        && hint.theta_f.len() == prob.p_eff
        && hint.normal.len() == prob.p_eff
}

/// Zero-LP chord-midpoint witness fast-accept across facet `hint` with 1-step angle-bisector bounce.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_chord_midpoint_witness(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    u_f_fro: f64,
    u_eff_mag: f64,
    amp: f64,
    amp_dual: f64,
    active_w_input_scale: f64,
    inv_r_fro2: f64,
    comp_inact: Option<(f64, f64, f64)>,
    is_mgs_qr: bool,
    r_cut: f64,
    hint: FacetHint<'_>,
    pre_dual_chord: Option<(f64, f64, BlockWall)>,
    u_law_ready: bool,
    sum_fl_row_l2: f64,
) -> ChordWitnessOut {
    let rej_none = ChordWitnessOut::Rejected { t_mid: None };
    if !chord_witness_eligible(prob, amp, amp_dual, inv_r_fro2, is_mgs_qr, hint) {
        return rej_none;
    }
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let (theta_f, a_f) = (hint.theta_f, hint.normal);

    // Ray 1 pre-filter: reuse pre-screened Box+DomainPoly+Dual chord when supplied by `kkt_lazy`,
    // otherwise scan Box+DomainPoly+Dual BEFORE computing `(u0, ud)` or inactive rows.
    // For `p_eff >= 2`, allow any `t_max > t_min` so narrow Ray-1 wedge corners still reach Ray 2.
    let min_span = if p_eff >= 2 { 0.0 } else { 2.0 * r_cut };
    let (mut t_min, mut t_max, mut block_wall) = match pre_dual_chord {
        Some(pre_c) => pre_c,
        None => {
            let Some(c) = scan_chord_box_poly_dual(prob, &ws.tier1, theta_f, a_f, false) else {
                return rej_none;
            };
            c
        }
    };
    if t_min > 1e-6 || (t_max.is_finite() && t_max <= t_min + min_span) {
        return rej_none;
    }

    let u64_half = 0.5 * f64::EPSILON;
    let u32_half = 0.5 * (f32::EPSILON as f64);
    let pad_n4 = 1.0 + higham_gamma_kkt(n_red + 4);
    let pad_p4 = 1.0 + higham_gamma_kkt(p_eff + 4);
    let g_2p2 = higham_gamma_kkt(2 * p_eff + 2);
    let g2_64 = higham_gamma_kkt(2);
    let pad_f32_out = 1.0 + 8.0 * u32_half;
    let g32_n6 = higham_gamma_f32(n_red + 6);
    let g32_p6 = higham_gamma_f32(p_eff + 6);
    let th0_nrm = theta_f.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt() * pad_p4;
    let d_nrm = a_f.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt() * pad_p4;

    let (u0_nrm, ud_nrm, e_u0, e_ud) = {
        let pre = &*ws.pre;
        let t1 = &mut ws.tier1;
        t1.lazy.u0.resize(n_red, 0.0);
        t1.lazy.ud.resize(n_red, 0.0);
        let norms_and_errs = if u_law_ready {
            let (mut u0_sq, mut ud_sq, mut e0_sq, mut ed_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for j in 0..n_red {
                let row = &t1.f_u[j * p_eff..(j + 1) * p_eff];
                let (mut s0, mut sd) = (t1.g_u[j], 0.0f64);
                let (mut abs_s0, mut abs_sd) = (t1.g_u[j].abs(), 0.0f64);
                for t in 0..p_eff {
                    let f = row[t];
                    let fa = f.abs();
                    s0 = fmadd(f, theta_f[t], s0);
                    sd = fmadd(f, a_f[t], sd);
                    abs_s0 = fmadd(fa, theta_f[t].abs(), abs_s0);
                    abs_sd = fmadd(fa, a_f[t].abs(), abs_sd);
                }
                t1.lazy.u0[j] = s0;
                t1.lazy.ud[j] = sd;
                u0_sq = fmadd(s0, s0, u0_sq);
                ud_sq = fmadd(sd, sd, ud_sq);
                e0_sq = fmadd(abs_s0, abs_s0, e0_sq);
                ed_sq = fmadd(abs_sd, abs_sd, ed_sq);
            }
            (
                u0_sq.sqrt() * pad_n4,
                ud_sq.sqrt() * pad_n4,
                g_2p2 * e0_sq.sqrt() * pad_n4,
                g_2p2 * ed_sq.sqrt() * pad_n4,
            )
        } else {
            t1.lazy.u0.fill(0.0);
            t1.lazy.ud.fill(0.0);
            let k_act = t1.active_idx.len();
            if k_act == 0 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let pad_k4 = 1.0 + higham_gamma_kkt(k_act + 4);
                let g_2k = higham_gamma_kkt(2 * k_act);
                let (mut sum_m0, mut sum_md) = (0.0f64, 0.0f64);
                let (mut sum_lam0_abs, mut sum_lamd_abs) = (0.0f64, 0.0f64);
                for (r, &idx) in t1.active_idx.iter().enumerate() {
                    let frow = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
                    let mut l0 = t1.g_lam_tilde[r];
                    let mut m0 = l0.abs();
                    let (mut ld, mut md) = (0.0f64, 0.0f64);
                    for t in 0..p_eff {
                        let f = frow[t];
                        let fa = f.abs();
                        l0 = fmadd(f, theta_f[t], l0);
                        ld = fmadd(f, a_f[t], ld);
                        m0 = fmadd(fa, theta_f[t].abs(), m0);
                        md = fmadd(fa, a_f[t].abs(), md);
                    }
                    sum_m0 += m0;
                    sum_md += md;
                    sum_lam0_abs += l0.abs();
                    sum_lamd_abs += ld.abs();
                    let a_row = &pre.a_u_unit[idx * n_red..(idx + 1) * n_red];
                    let nl0 = -l0;
                    let nld = -ld;
                    for j in 0..n_red {
                        let aij = a_row[j];
                        t1.lazy.u0[j] = fmadd(aij, nl0, t1.lazy.u0[j]);
                        t1.lazy.ud[j] = fmadd(aij, nld, t1.lazy.ud[j]);
                    }
                }
                let (mut u0_sq, mut ud_sq) = (0.0f64, 0.0f64);
                for j in 0..n_red {
                    let v0 = t1.lazy.u0[j];
                    let vd = t1.lazy.ud[j];
                    u0_sq = fmadd(v0, v0, u0_sq);
                    ud_sq = fmadd(vd, vd, ud_sq);
                }
                (
                    u0_sq.sqrt() * pad_n4,
                    ud_sq.sqrt() * pad_n4,
                    pad_n4 * pad_k4 * (g_2p2 * sum_m0 + g_2k * sum_lam0_abs),
                    pad_n4 * pad_k4 * (g_2p2 * sum_md + g_2k * sum_lamd_abs),
                )
            }
        };
        if !scan_inactive_chord_f32(
            prob,
            pre,
            t1,
            theta_f,
            a_f,
            false,
            &mut t_min,
            &mut t_max,
            &mut block_wall,
        ) {
            return rej_none;
        }
        norms_and_errs
    };

    if !t_max.is_finite() || t_min > 1e-6 || t_max <= t_min + min_span {
        return rej_none;
    }
    let ray1_narrow = t_max <= t_min + 2.0 * r_cut;
    let h_chord = 0.5 * (t_max - t_min);
    let t_mid = 0.5 * (t_min + t_max);
    let gate = 2.1 * r_cut;
    crate::kkt_polish::stack_or_heap_f64!(theta_mid, p_eff, 32);
    let mut theta_mid_ready = false;
    let (ray1_out, side_wall) = if h_chord < gate {
        (
            ChordWitnessOut::Rejected { t_mid: Some(t_mid) },
            BlockWall::None,
        )
    } else {
        for j in 0..p_eff {
            theta_mid[j] = fmadd(t_mid, a_f[j], theta_f[j]);
        }
        theta_mid_ready = true;
        let t_abs = t_mid.abs();
        let du_ray1_ub = (2.0 + 6.0 * u64_half) * (e_u0 + t_abs * e_ud)
            + u_f_fro * g2_64 * (th0_nrm + t_abs * d_nrm);
        let u_mid1_norm_ub = (u0_nrm + t_abs * ud_nrm + du_ray1_ub) * pad_n4;
        let au_err1 = pad_f32_out * (g32_n6 * (u0_nrm + t_abs * ud_nrm) + du_ray1_ub);
        let wt_err1 = pad_f32_out * ((g32_p6 + g2_64) * (th0_nrm + t_abs * d_nrm));
        let wc_err1 = pad_f32_out * (5.0 * u32_half);
        let sub_pad1 = pad_f32_out
            * (1.0 + t_abs)
            * ((2 * n_red + 2 * p_eff + 16) as f64)
            * (f32::MIN_POSITIVE as f64);
        verify_witness_point_at_theta(
            prob,
            ws,
            u_f_fro,
            u_eff_mag,
            amp,
            amp_dual,
            active_w_input_scale,
            inv_r_fro2,
            comp_inact,
            is_mgs_qr,
            gate,
            theta_mid,
            t_mid,
            Some(FusedChordMeta {
                step: t_mid,
                u_mid_norm_ub: u_mid1_norm_ub,
                au_aff_err: au_err1,
                wt_aff_err: wt_err1,
                wc_aff_err: wc_err1,
                sub_aff_pad: sub_pad1,
            }),
            u_law_ready,
            sum_fl_row_l2,
        )
    };
    let ChordWitnessOut::Rejected {
        t_mid: Some(t_mid1),
    } = ray1_out
    else {
        return ray1_out;
    };
    let fallback_out = if ray1_narrow { rej_none } else { ray1_out };
    // Skip pointless Ray-2 bounce when Ray 1 is pinched at `t_max <= 1e-11` against the entry facet.
    if p_eff < 2
        || t_max <= 1e-11
        || (block_wall == BlockWall::None && side_wall == BlockWall::None)
    {
        return fallback_out;
    }

    // 1-step dogleg bounce from `theta_mid = theta_f + t_mid1 * a_f` along `±d2`:
    // - Case A (2-wall steepest-margin bounce): when Ray 1's midpoint failed on a distinct
    //   `side_wall`, bounce along `-normalize(a_w + a_jstar)` (or `-a_w` if degenerate/absent);
    // - Case B (oblique entry-vs-blocking wedge): bisect `d2 = normalize(a_f - a_jstar)`.
    // Any non-`Accepted` bounce outcome is discarded so `fallback_out` is returned untouched.
    crate::kkt_polish::stack_or_heap_f64!(b_buf, 4 * p_eff, 128);
    let (a_jstar, rest) = b_buf.split_at_mut(p_eff);
    let (a_w, rest) = rest.split_at_mut(p_eff);
    let (d2, theta_mid2) = rest.split_at_mut(p_eff);

    let mut got_d2 = false;
    if side_wall != BlockWall::None
        && side_wall != block_wall
        && materialize_block_wall_normal(prob, &ws.pre, &ws.tier1, u_law_ready, side_wall, a_w)
    {
        let mut used_sum = false;
        if block_wall != BlockWall::None
            && materialize_block_wall_normal(
                prob,
                &ws.pre,
                &ws.tier1,
                u_law_ready,
                block_wall,
                a_jstar,
            )
        {
            for t in 0..p_eff {
                d2[t] = a_w[t] + a_jstar[t];
            }
            let sum_nrm = crate::kkt::overflow_safe_l2(d2);
            if sum_nrm.is_finite() && sum_nrm > 1e-3 {
                let inv_sum = -1.0 / sum_nrm;
                for t in 0..p_eff {
                    d2[t] *= inv_sum;
                }
                used_sum = true;
            }
        }
        if !used_sum {
            for t in 0..p_eff {
                d2[t] = -a_w[t];
            }
        }
        got_d2 = true;
    }
    if !got_d2 {
        if block_wall == BlockWall::None
            || !materialize_block_wall_normal(
                prob,
                &ws.pre,
                &ws.tier1,
                u_law_ready,
                block_wall,
                a_jstar,
            )
        {
            return fallback_out;
        }
        let cos_ang = neumaier_dot(a_f, a_jstar);
        if !cos_ang.is_finite() || cos_ang <= 0.0 || cos_ang > 0.999 {
            return fallback_out;
        }
        for t in 0..p_eff {
            d2[t] = a_f[t] - a_jstar[t];
        }
        let d2_nrm = crate::kkt::overflow_safe_l2(d2);
        if !d2_nrm.is_finite() || d2_nrm <= 1e-12 {
            return fallback_out;
        }
        let inv_d2 = 1.0 / d2_nrm;
        for t in 0..p_eff {
            d2[t] *= inv_d2;
        }
    }
    if !theta_mid_ready {
        for t in 0..p_eff {
            let tm = fmadd(t_mid1, a_f[t], theta_f[t]);
            if !d2[t].is_finite() || !tm.is_finite() {
                return fallback_out;
            }
            theta_mid[t] = tm;
        }
    } else {
        for t in 0..p_eff {
            if !d2[t].is_finite() || !theta_mid[t].is_finite() {
                return fallback_out;
            }
        }
    }

    let gate2 = gate;
    // Ray 2 pre-filter: scan Box + DomainPoly + Dual BEFORE computing `ud_2` or inactive rows.
    let Some((mut s_min, mut s_max, mut bw2)) =
        scan_chord_box_poly_dual(prob, &ws.tier1, theta_mid, d2, true)
    else {
        return fallback_out;
    };
    if s_min > 0.0
        || s_max < 0.0
        || (s_min.is_finite() && s_max.is_finite() && 0.5 * (s_max - s_min) < gate2)
    {
        return fallback_out;
    }

    let th0_2_nrm = theta_mid.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt() * pad_p4;
    let d2_nrm_pad = d2.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt() * pad_p4;
    let t1_abs = t_mid1.abs();
    let u0_2_nrm_ub = (u0_nrm + t1_abs * ud_nrm) * (1.0 + 4.0 * u64_half);
    let e_u0_2 = g2_64 * (u0_nrm + t1_abs * ud_nrm)
        + e_u0
        + t1_abs * e_ud
        + u_f_fro * g2_64 * (th0_nrm + t1_abs * d_nrm);

    let (ud_2_nrm, e_ud_2) = {
        let pre = &*ws.pre;
        let t1 = &mut ws.tier1;
        let norms_and_err = if u_law_ready {
            let (mut ud_sq, mut ed_sq) = (0.0f64, 0.0f64);
            for j in 0..n_red {
                let row = &t1.f_u[j * p_eff..(j + 1) * p_eff];
                let (mut sd2, mut abs_sd2) = (0.0f64, 0.0f64);
                for t in 0..p_eff {
                    let f = row[t];
                    sd2 = fmadd(f, d2[t], sd2);
                    abs_sd2 = fmadd(f.abs(), d2[t].abs(), abs_sd2);
                }
                t1.lazy.ud[j] = sd2;
                ud_sq = fmadd(sd2, sd2, ud_sq);
                ed_sq = fmadd(abs_sd2, abs_sd2, ed_sq);
            }
            (ud_sq.sqrt() * pad_n4, g_2p2 * ed_sq.sqrt() * pad_n4)
        } else {
            t1.lazy.ud.fill(0.0);
            let k_act = t1.active_idx.len();
            if k_act == 0 {
                (0.0, 0.0)
            } else {
                let pad_k4 = 1.0 + higham_gamma_kkt(k_act + 4);
                let g_2k = higham_gamma_kkt(2 * k_act);
                let (mut sum_md2, mut sum_lamd2_abs) = (0.0f64, 0.0f64);
                for (r, &idx) in t1.active_idx.iter().enumerate() {
                    let frow = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
                    let (mut ld2, mut md2) = (0.0f64, 0.0f64);
                    for t in 0..p_eff {
                        let f = frow[t];
                        ld2 = fmadd(f, d2[t], ld2);
                        md2 = fmadd(f.abs(), d2[t].abs(), md2);
                    }
                    sum_md2 += md2;
                    sum_lamd2_abs += ld2.abs();
                    let a_row = &pre.a_u_unit[idx * n_red..(idx + 1) * n_red];
                    let nld2 = -ld2;
                    for j in 0..n_red {
                        t1.lazy.ud[j] = fmadd(a_row[j], nld2, t1.lazy.ud[j]);
                    }
                }
                let mut ud_sq = 0.0f64;
                for j in 0..n_red {
                    let vd = t1.lazy.ud[j];
                    ud_sq = fmadd(vd, vd, ud_sq);
                }
                (
                    ud_sq.sqrt() * pad_n4,
                    pad_n4 * pad_k4 * (g_2p2 * sum_md2 + g_2k * sum_lamd2_abs),
                )
            }
        };
        // Reuse Ray-1's `(chord_c0, chord_cp)` via `c0_2 = fmadd(t_mid1, cp_1, c0_1)` and compute
        // only direction term `cp_2 = W_th * d2 - A_u * ud2` (halving Ray-2 bandwidth & FLOPs).
        if !scan_chord_inactive_dir_only_f32(
            prob, pre, t1, d2, t_mid1, &mut s_min, &mut s_max, &mut bw2,
        ) {
            return fallback_out;
        }
        norms_and_err
    };

    if !s_min.is_finite() || !s_max.is_finite() || s_min > 0.0 || s_max < 0.0 {
        return fallback_out;
    }
    let h_chord2 = 0.5 * (s_max - s_min);
    if !h_chord2.is_finite() || h_chord2 < gate2 {
        return fallback_out;
    }
    let s_mid = 0.5 * (s_min + s_max);
    for t in 0..p_eff {
        let v = fmadd(s_mid, d2[t], theta_mid[t]);
        if !v.is_finite() {
            return fallback_out;
        }
        theta_mid2[t] = v;
    }
    let s_abs = s_mid.abs();
    let g32_n9 = higham_gamma_f32(n_red + 9);
    let g32_p9 = higham_gamma_f32(p_eff + 9);
    let du_ray2_ub = (2.0 + 6.0 * u64_half) * (e_u0_2 + s_abs * e_ud_2)
        + u_f_fro * g2_64 * (th0_2_nrm + s_abs * d2_nrm_pad);
    let u_mid2_norm_ub = (u0_2_nrm_ub + s_abs * ud_2_nrm + du_ray2_ub) * pad_n4;
    let au_err2 = pad_f32_out
        * (g32_n9 * (u0_nrm + t1_abs * ud_nrm) + s_abs * g32_n6 * ud_2_nrm + du_ray2_ub);
    let wt_err2 = pad_f32_out
        * (g32_p9 * (th0_nrm + t1_abs * d_nrm)
            + s_abs * g32_p6 * d2_nrm_pad
            + g2_64 * (th0_2_nrm + s_abs * d2_nrm_pad));
    let wc_err2 = pad_f32_out * (8.0 * u32_half);
    let sub_pad2 = pad_f32_out
        * (1.0 + t1_abs + s_abs)
        * ((2 * n_red + 2 * p_eff + 24) as f64)
        * (f32::MIN_POSITIVE as f64);
    if let (
        ChordWitnessOut::Accepted {
            center,
            r_lb,
            kkt_res,
        },
        _,
    ) = verify_witness_point_at_theta(
        prob,
        ws,
        u_f_fro,
        u_eff_mag,
        amp,
        amp_dual,
        active_w_input_scale,
        inv_r_fro2,
        comp_inact,
        is_mgs_qr,
        gate2,
        theta_mid2,
        0.0,
        Some(FusedChordMeta {
            step: s_mid,
            u_mid_norm_ub: u_mid2_norm_ub,
            au_aff_err: au_err2,
            wt_aff_err: wt_err2,
            wc_aff_err: wc_err2,
            sub_aff_pad: sub_pad2,
        }),
        u_law_ready,
        sum_fl_row_l2,
    ) {
        return ChordWitnessOut::Accepted {
            center,
            r_lb,
            kkt_res,
        };
    }
    fallback_out
}

/// Verify chord-midpoint ball certification at a precomputed step `t_mid` along `hint`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_chord_midpoint_at_tmid(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    u_f_fro: f64,
    u_eff_mag: f64,
    amp: f64,
    amp_dual: f64,
    active_w_input_scale: f64,
    inv_r_fro2: f64,
    comp_inact: Option<(f64, f64, f64)>,
    is_mgs_qr: bool,
    gate: f64,
    t_mid: f64,
    hint: FacetHint<'_>,
) -> ChordWitnessOut {
    let p_eff = prob.p_eff;
    let (theta_f, a_f) = (hint.theta_f, hint.normal);
    crate::kkt_polish::stack_or_heap_f64!(theta_mid, p_eff, 32);
    for j in 0..p_eff {
        theta_mid[j] = fmadd(t_mid, a_f[j], theta_f[j]);
    }
    verify_witness_point_at_theta(
        prob,
        ws,
        u_f_fro,
        u_eff_mag,
        amp,
        amp_dual,
        active_w_input_scale,
        inv_r_fro2,
        comp_inact,
        is_mgs_qr,
        gate,
        theta_mid,
        t_mid,
        None,
        true,
        0.0,
    )
    .0
}

/// Verify ball certification at an explicit normalized witness point `theta_mid`.
#[allow(clippy::too_many_arguments)]
fn verify_witness_point_at_theta(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    u_f_fro: f64,
    u_eff_mag: f64,
    amp: f64,
    amp_dual: f64,
    active_w_input_scale: f64,
    inv_r_fro2: f64,
    comp_inact: Option<(f64, f64, f64)>,
    is_mgs_qr: bool,
    gate: f64,
    theta_mid: &[f64],
    t_mid: f64,
    fused_chord: Option<FusedChordMeta>,
    u_law_ready: bool,
    sum_fl_row_l2: f64,
) -> (ChordWitnessOut, BlockWall) {
    let rej_none = ChordWitnessOut::Rejected { t_mid: None };
    let rej_tmid = ChordWitnessOut::Rejected { t_mid: Some(t_mid) };
    let pre = &*ws.pre;
    let t1 = &mut ws.tier1;
    let (n_red, m_ineq, p_eff, k) = (prob.n_red, prob.m_ineq, prob.p_eff, t1.active_idx.len());

    let mut r_lb = f64::INFINITY;
    let mut min_wall = BlockWall::None;
    for (j, &th) in theta_mid.iter().enumerate() {
        let sl_pos = 1.0 - th - 4e-16;
        if sl_pos < r_lb || sl_pos.is_nan() {
            r_lb = sl_pos;
            min_wall = BlockWall::Box(j, true);
        }
        let sl_neg = 1.0 + th - 4e-16;
        if sl_neg < r_lb || sl_neg.is_nan() {
            r_lb = sl_neg;
            min_wall = BlockWall::Box(j, false);
        }
    }
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p_eff..(c + 1) * p_eff];
        let (dot, err) = neumaier_dot_with_err(row, theta_mid);
        let poly_err = prob.b_th_norm_err.get(c).copied().unwrap_or(f64::INFINITY);
        if !dot.is_finite() || !err.is_finite() || !poly_err.is_finite() {
            return (rej_none, BlockWall::None);
        }
        let sl_c = if prob.a_th_norm_is_unit {
            (prob.b_th_norm[c] - dot - err) - poly_err.max(4e-15)
        } else {
            let row_nrm = crate::kkt::overflow_safe_l2(row);
            if !(row_nrm > 0.0 && row_nrm.is_finite()) {
                return (rej_none, BlockWall::None);
            }
            ((prob.b_th_norm[c] - dot - err) / row_nrm)
                - poly_err.max(poly_err / row_nrm).max(4e-15)
        };
        if !sl_c.is_finite() {
            return (rej_none, BlockWall::None);
        }
        if sl_c < r_lb {
            r_lb = sl_c;
            min_wall = BlockWall::DomainPoly(c);
        }
    }
    if !r_lb.is_finite() || r_lb <= 0.0 {
        return (rej_none, BlockWall::None);
    }
    if r_lb < gate {
        return (rej_tmid, min_wall);
    }
    let mut raw_r_lb = r_lb;
    let mut margin_blocked = false;

    let use_comp = comp_inact.is_some()
        && t1.comp.err_lam.len() == k
        && t1.comp.err_u_tot.len() == n_red
        && t1.comp.u_box_mag.len() == n_red;
    let (comp_c_w, comp_c_self, comp_dense_u_err) = comp_inact.unwrap_or((0.0, 0.0, 0.0));
    let self_fac = 8.0 * ((p_eff + 4) as f64) * f64::EPSILON;
    t1.lazy.lam_hat.resize(k, 0.0);
    let mut sum_lam_err = 0.0f64;
    let mut sum_lam_abs = 0.0f64;
    for r in 0..k {
        let row = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
        let (dot, err) = neumaier_dot_with_err(row, theta_mid);
        let slack = t1.g_lam_tilde[r] + dot;
        t1.lazy.lam_hat[r] = slack;
        sum_lam_err += err + f64::EPSILON * (t1.g_lam_tilde[r].abs() + dot.abs());
        sum_lam_abs += slack.abs();
        let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        let normwise_dual =
            amp_dual * (nrm + t1.g_lam_tilde[r].abs() + active_w_input_scale + pre.u_shift_mag);
        let raw_err = if use_comp {
            (t1.comp.err_lam[r] + self_fac * (nrm + t1.g_lam_tilde[r].abs())).min(normwise_dual)
                + err
        } else {
            normwise_dual + err
        };
        if !slack.is_finite() || !nrm.is_finite() || !raw_err.is_finite() {
            return (rej_none, BlockWall::None);
        }
        if nrm > 1e-14 * nrm.max(t1.g_lam_tilde[r].abs()) && nrm > 0.0 {
            let raw_sl = (slack - err) / nrm;
            if !raw_sl.is_finite() || raw_sl <= 0.0 {
                return (rej_none, BlockWall::None);
            }
            if raw_sl < gate {
                return (rej_tmid, BlockWall::Dual(r));
            }
            raw_r_lb = raw_r_lb.min(raw_sl);
            let sl_lo = (slack - raw_err) / nrm;
            let row_err_unit = raw_err / nrm;
            let row_err_cap = (0.1 * raw_sl).min(5e-5);
            if !sl_lo.is_finite()
                || !row_err_unit.is_finite()
                || sl_lo < gate
                || row_err_unit > row_err_cap
            {
                margin_blocked = true;
            } else {
                r_lb = r_lb.min(sl_lo);
            }
        } else {
            if slack - err <= 0.0 {
                return (rej_none, BlockWall::None);
            }
            if slack - raw_err <= 0.0 || raw_err > 0.1 * (slack - err) {
                margin_blocked = true;
            }
        }
    }

    let th_norm =
        theta_mid.iter().map(|v| v * v).sum::<f64>().sqrt() * (1.0 + higham_gamma_kkt(p_eff + 2));
    let c_round = 4.0 * ((n_red + p_eff + 2) as f64) * 2.220446049250313e-16_f64;

    let e_u_mid = if u_law_ready || k == 0 {
        0.0
    } else {
        let pad_n4 = 1.0 + higham_gamma_kkt(n_red + 4);
        let pad_k4 = 1.0 + higham_gamma_kkt(k + 4);
        pad_n4 * pad_k4 * (sum_lam_err + higham_gamma_kkt(2 * k) * sum_lam_abs)
    };

    let vp = InactVerifyParams {
        m_ineq,
        n_red,
        p_eff,
        th_norm,
        c_round,
        u_f_fro,
        u_eff_mag,
        amp,
        use_comp,
        comp_c_w,
        comp_c_self,
        comp_dense_u_err,
        gate,
        u_law_ready,
        e_u_mid,
        sum_fl_row_l2,
    };
    let mut u_ready = false;
    let mut u_mid_norm = 0.0f64;
    let inact_step = if let Some(fused) = fused_chord {
        verify_inactive_rows_fused(
            pre,
            t1,
            theta_mid,
            &mut u_mid_norm,
            &mut u_ready,
            &vp,
            fused,
            &mut raw_r_lb,
            &mut r_lb,
            &mut margin_blocked,
        )
    } else {
        u_mid_norm = eval_u_only_dispatch(pre, t1, n_red, p_eff, theta_mid, u_law_ready);
        u_ready = true;
        verify_inactive_rows_direct(
            pre,
            t1,
            theta_mid,
            u_mid_norm,
            &vp,
            &mut raw_r_lb,
            &mut r_lb,
            &mut margin_blocked,
        )
    };
    match inact_step {
        InactRowStep::Ok => {}
        InactRowStep::RejNone => return (rej_none, BlockWall::None),
        InactRowStep::RejTmid(i) => return (rej_tmid, BlockWall::Inactive(i)),
    }
    if margin_blocked {
        return (
            ChordWitnessOut::MarginBlocked {
                t_mid,
                gate,
                raw_r_lb,
                kkt_failed: false,
            },
            BlockWall::None,
        );
    }
    if !r_lb.is_finite() || r_lb < gate {
        return (rej_tmid, BlockWall::None);
    }

    let mut kkt_res = 0.0f64;
    let s_d_floor = 1.0 + pre.raw_h_inf;
    let whiten_err_est = pre.whiten_err.c_w_eff
        * (1.0 + pre.l_h_fro)
        * (active_w_input_scale + pre.u_shift_mag + u_eff_mag);
    let dual_err_est = if use_comp {
        t1.comp.err_lam[..k]
            .iter()
            .copied()
            .fold(0.0f64, crate::kkt::max_fail_closed)
    } else {
        whiten_err_est
    };
    let dense_whiten_risky = !pre.h_red_is_diag
        && (!pre.whiten_err.valid
            || pre.whiten_err.c_w_eff > 1e-11
            || pre.whiten_err.eps_h > 1e-11
            || pre.whiten_err.eps_au_max > 1e-11
            || !whiten_err_est.is_finite()
            || whiten_err_est > 1e-10 * s_d_floor
            || !dual_err_est.is_finite()
            || dual_err_est > 1e-10 * s_d_floor);
    let eq_risky = prob.raw.n_eq > 0
        && (prob.raw.n_eq > prob.rank_eq
            || pre.eq.as_ref().is_none_or(|eq| {
                !eq.valid
                    || eq.eq_qr_rcond < 1e-8
                    || !eq.eq_qr_ls_fac.is_finite()
                    || eq.eq_qr_ls_fac > 1e-11
                    || !eq.eq_pinv_fro.is_finite()
                    || eq.z_orth_err > 1e-10
                    || eq.eq_farkas_drift > 1e-10
                    || eq.eq_pinv_fro * (eq.eq_prim_c_inf + eq.eq_prim_th_inf + eq.eq_null_inf)
                        > 1e-12
            }));
    if dense_whiten_risky || inv_r_fro2 > 100.0 || eq_risky || is_mgs_qr {
        if !u_ready {
            u_mid_norm = eval_u_only_dispatch(pre, t1, n_red, p_eff, theta_mid, u_law_ready);
        }
        kkt_res =
            certify_orig_kkt_chord_fast(prob, pre, t1, theta_mid, th_norm, u_mid_norm, is_mgs_qr)
                .unwrap_or_else(|| {
                    check_orig_kkt_at_point(
                        prob,
                        pre,
                        &t1.active_idx,
                        theta_mid,
                        &t1.lazy.u_hat,
                        &t1.lazy.lam_hat,
                    )
                });
        if !kkt_res.is_finite() || kkt_res > 5e-10 {
            return (
                ChordWitnessOut::MarginBlocked {
                    t_mid,
                    gate,
                    raw_r_lb,
                    kkt_failed: true,
                },
                BlockWall::None,
            );
        }
    }
    (
        ChordWitnessOut::Accepted {
            center: CenterVec::from_slice(theta_mid),
            r_lb,
            kkt_res,
        },
        BlockWall::None,
    )
}

#[inline]
fn exact_inactive_row_grad_norm(
    au: &[f64],
    wt: &[f64],
    f_u: &[f64],
    n_red: usize,
    p_eff: usize,
) -> f64 {
    let (mut row_tmp, mut heap_tmp) = (
        [0.0f64; 32],
        if p_eff <= 32 {
            Vec::new()
        } else {
            vec![0.0f64; p_eff]
        },
    );
    let rslice: &mut [f64] = if p_eff <= 32 {
        &mut row_tmp[..p_eff]
    } else {
        &mut heap_tmp[..p_eff]
    };
    for t in 0..p_eff {
        rslice[t] = -wt[t];
    }
    for j in 0..n_red {
        let aij = au[j];
        if aij == 0.0 {
            continue;
        }
        let frow = &f_u[j * p_eff..(j + 1) * p_eff];
        for t in 0..p_eff {
            rslice[t] = fmadd(aij, frow[t], rslice[t]);
        }
    }
    rslice
        .iter()
        .fold(0.0f64, |acc, &v| fmadd(v, v, acc))
        .sqrt()
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn exact_inactive_row_grad_norm_factored(
    a_u_unit: &[f64],
    active_idx: &[usize],
    f_lam_tilde: &[f64],
    au: &[f64],
    wt: &[f64],
    n_red: usize,
    p_eff: usize,
) -> f64 {
    let (mut row_tmp, mut heap_tmp) = (
        [0.0f64; 32],
        if p_eff <= 32 {
            Vec::new()
        } else {
            vec![0.0f64; p_eff]
        },
    );
    let rslice: &mut [f64] = if p_eff <= 32 {
        &mut row_tmp[..p_eff]
    } else {
        &mut heap_tmp[..p_eff]
    };
    for t in 0..p_eff {
        rslice[t] = -wt[t];
    }
    for (r, &act_idx) in active_idx.iter().enumerate() {
        let a_act = &a_u_unit[act_idx * n_red..(act_idx + 1) * n_red];
        let mut dot_a = 0.0f64;
        for j in 0..n_red {
            dot_a = fmadd(au[j], a_act[j], dot_a);
        }
        if dot_a == 0.0 {
            continue;
        }
        let neg_dot_a = -dot_a;
        let fl_r = &f_lam_tilde[r * p_eff..(r + 1) * p_eff];
        for t in 0..p_eff {
            rslice[t] = fmadd(neg_dot_a, fl_r[t], rslice[t]);
        }
    }
    rslice
        .iter()
        .fold(0.0f64, |acc, &v| fmadd(v, v, acc))
        .sqrt()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn exact_inactive_row_norm_plus(
    au: &[f64],
    wt: &[f64],
    f_u: &[f64],
    n_red: usize,
    p_eff: usize,
    au_nrm: f64,
    wtn: f64,
    u_f_fro: f64,
    u_eff_mag: f64,
    c_round: f64,
    amp: f64,
    comp_err_i: Option<f64>,
) -> f64 {
    let g_nrm = exact_inactive_row_grad_norm(au, wt, f_u, n_red, p_eff);
    if let Some(err_i) = comp_err_i {
        g_nrm + c_round * (wtn + g_nrm) + err_i
    } else {
        g_nrm + c_round * (wtn + au_nrm * u_f_fro) + amp * (au_nrm * u_eff_mag + wtn + 1e-30)
    }
}

/// Materialize one inactive row `i` as a strictly unit-normalized row (`||a||_2 == 1.0`),
/// returning `ConstRowOutcome::Ok` (appended if non-zero, skipped if strictly satisfied constant),
/// `ConstRowOutcome::Infeasible(Some((i, margin_neg)))`, or `ConstRowOutcome::Ambiguous`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn materialize_inactive_row_unit(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_eff_mag: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
    i: usize,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    row_raw_grad_norm: Option<&mut Vec<f64>>,
    row_kinds: &mut Vec<RowKind>,
) -> (ConstRowOutcome, bool) {
    let au = &a_u_unit[i * n_red..(i + 1) * n_red];
    let mut dot_gu = 0.0f64;
    let mut err_u_row = 0.0f64;
    let mut u_row = 0.0f64;
    if let Some(ce) = comp {
        for j in 0..n_red {
            let aij = au[j];
            let aa = aij.abs();
            dot_gu = fmadd(aij, g_u[j], dot_gu);
            err_u_row = fmadd(aa, ce.err_u_tot[j], err_u_row);
            u_row = fmadd(aa, ce.u_box_mag[j], u_row);
        }
    } else {
        dot_gu = (0..n_red).fold(0.0f64, |s, j| fmadd(au[j], g_u[j], s));
    }
    let (mut row_tmp, mut heap_tmp) = (
        [0.0f64; 32],
        if p_eff <= 32 {
            Vec::new()
        } else {
            vec![0.0f64; p_eff]
        },
    );
    let rslice: &mut [f64] = if p_eff <= 32 {
        &mut row_tmp[..p_eff]
    } else {
        &mut heap_tmp[..p_eff]
    };
    let mut wt_inf = 0.0f64;
    for t in 0..p_eff {
        let wv = w_th_unit[i * p_eff + t];
        wt_inf = wt_inf.max(wv.abs());
        rslice[t] = -wv;
    }
    for j in 0..n_red {
        let aij = au[j];
        if aij == 0.0 {
            continue;
        }
        let frow = &f_u[j * p_eff..(j + 1) * p_eff];
        for t in 0..p_eff {
            rslice[t] = fmadd(aij, frow[t], rslice[t]);
        }
    }
    let (mut norm2, mut a_inf, mut a_l1) = (0.0f64, 0.0f64, 0.0f64);
    for &v in rslice.iter() {
        norm2 = fmadd(v, v, norm2);
        let av = v.abs();
        a_inf = a_inf.max(av);
        a_l1 += av;
    }
    let b_val = w_const_unit[i] - dot_gu;
    let norm = norm2.sqrt();
    let au_nrm = if a_u_norms[i] > 0.0 { 1.0 } else { 0.0 };
    let norm_u = au_nrm * u_eff_mag;
    let normwise_err = amp * (norm_u + norm + b_val.abs());
    let (cancel_scale, raw_err) = if let Some(ce) = comp {
        let cs = u_row
            .min(norm_u)
            .max(wt_inf)
            .max(w_const_unit[i].abs())
            .max(a_inf)
            .max(1.0);
        let re = (ce.c_w * ce.w_input_scale[i]
            + err_u_row
            + ce.dense_u_err * au_nrm
            + ce.c_self * (norm + b_val.abs()))
        .min(normwise_err);
        (cs, re)
    } else {
        let cs = norm_u
            .max(wt_inf)
            .max(w_const_unit[i].abs())
            .max(a_inf)
            .max(1.0);
        (cs, normwise_err)
    };
    if !b_val.is_finite() || !a_l1.is_finite() || !raw_err.is_finite() {
        return (ConstRowOutcome::Ambiguous, false);
    }
    let box_guard = 1.0 + ((p_eff + 8) as f64) * 2.220446049250313e-16_f64;
    let margin_neg = b_val + (a_l1 + raw_err) * box_guard;
    if margin_neg < 0.0 {
        return (ConstRowOutcome::Infeasible(Some((i, margin_neg))), false);
    }
    if norm > 1e-14 * cancel_scale && norm > 0.0 {
        let inv = 1.0 / norm;
        for &v in rslice.iter() {
            a_rows.push(v * inv);
        }
        b_rhs.push(b_val * inv);
        row_err_norm.push(raw_err * inv);
        if let Some(gn) = row_raw_grad_norm {
            gn.push(norm);
        }
        row_kinds.push(RowKind::Inactive(i as u32));
        (ConstRowOutcome::Ok, true)
    } else {
        let err = raw_err.max(1.1e-14 * (p_eff as f64).sqrt() * cancel_scale);
        if b_val + err < 0.0 {
            (ConstRowOutcome::Infeasible(Some((i, b_val + err))), false)
        } else if b_val - err <= 1e-9 {
            (ConstRowOutcome::Ambiguous, false)
        } else {
            (ConstRowOutcome::Ok, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkt::{factor_and_solve_tier1_active, mark_active_flags, Tier1ActiveOutcome};
    use empqp_core::types::{ActiveSetKey, MpqpRaw};

    fn make_test_mpqp(
        n: usize,
        m: usize,
        p: usize,
        dense_h: bool,
        non_zero_center: bool,
        add_scaled_dup: bool,
    ) -> MpqpRaw {
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0 + 0.35 * (i as f64);
            if dense_h && i + 1 < n {
                h[i * n + (i + 1)] = 0.4;
                h[(i + 1) * n + i] = 0.4;
            }
        }
        let f: Vec<f64> = (0..n).map(|i| 0.07 * ((i % 3) as f64 - 1.0)).collect();
        let mut f_th = vec![0.0f64; n * p];
        for i in 0..n {
            for j in 0..p {
                f_th[i * p + j] = if i % p == j {
                    0.9
                } else {
                    0.11 * ((((i * 5 + j * 3) % 7) as f64) - 3.0)
                };
            }
        }
        let total_m = m + usize::from(add_scaled_dup);
        let mut a = vec![0.0f64; total_m * n];
        let mut b = vec![0.0f64; total_m];
        let mut b_th = vec![0.0f64; total_m * p];
        for i in 0..m {
            let mut n2 = 0.0f64;
            for j in 0..n {
                let v = if i < 2 * n {
                    let dim = i / 2;
                    if j == dim {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    (((i * 19 + j * 13 + 3) % 23) as f64 - 11.0) * 0.1
                };
                a[i * n + j] = v;
                n2 += v * v;
            }
            let inv = 1.0 / n2.sqrt();
            for j in 0..n {
                a[i * n + j] *= inv;
            }
            b[i] = if i == 0 || i == 2 {
                0.05
            } else {
                1.5 + 0.06 * ((i % 9) as f64)
            };
            for j in 0..p {
                b_th[i * p + j] = 0.12 * ((((i * 7 + j * 11 + 1) % 13) as f64) - 6.0) / 6.0;
            }
        }
        if add_scaled_dup && m > 0 {
            let s = 2.5_f64;
            for j in 0..n {
                a[m * n + j] = s * a[j];
            }
            b[m] = s * b[0];
            for j in 0..p {
                b_th[m * p + j] = s * b_th[j];
            }
        }
        let (thmin, thmax) = if non_zero_center {
            (
                (0..p).map(|j| -0.35 - 0.1 * (j as f64)).collect(),
                (0..p).map(|j| 1.25 + 0.07 * (j as f64)).collect(),
            )
        } else {
            (vec![-1.0; p], vec![1.0; p])
        };
        MpqpRaw {
            n,
            m: total_m,
            p,
            n_eq: 0,
            k_th: 0,
            h,
            f,
            f_th,
            a,
            b,
            b_th,
            eq: Vec::new(),
            thmin,
            thmax,
            ath: Vec::new(),
            bth: Vec::new(),
            flags: 0,
            meta_json: String::new(),
        }
    }

    fn exact_orig_kkt_reference(
        prob: &NormalizedProblem<'_>,
        pre: &ProblemKktPrecomp,
        active_ineq: &[usize],
        theta_norm: &[f64],
        u_hat: &[f64],
        lam_hat: &[f64],
    ) -> f64 {
        let l_h = prob.l_h.as_deref().unwrap();
        let uc = prob.u_shift_c.as_deref().unwrap();
        let ut = prob.u_shift_th.as_deref().unwrap();
        let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, active_ineq.len());
        let mut z_red = vec![0.0f64; n_red];
        for j in 0..n_red {
            let ush = uc[j] + eft_dot_value(&ut[j * p_eff..(j + 1) * p_eff], theta_norm);
            z_red[j] = u_hat[j] + ush;
        }
        solve_upper_from_lower_t_in_place(l_h, n_red, &mut z_red);
        let lam_act: Vec<f64> = (0..k)
            .map(|r| lam_hat[r] / pre.a_u_norms[active_ineq[r]])
            .collect();
        verify_orig_kkt_from_reduced(prob, &pre.eq_qr, active_ineq, theta_norm, &z_red, &lam_act)
            .max_scaled
    }

    #[test]
    fn test_certify_orig_kkt_chord_fast_soundness_and_dedup_fallback() {
        let test_points: [[f64; 3]; 5] = [
            [0.5, 0.5, 0.0],
            [0.3, 0.2, 0.08],
            [0.15, 0.12, -0.15],
            [-0.9, -0.9, 0.0],
            [-0.85, -0.85, -0.1],
        ];
        let mut certified_k0 = 0usize;
        let mut certified_kpos = 0usize;
        for &dense_h in &[false, true] {
            for &non_zero_center in &[false, true] {
                let raw = make_test_mpqp(5, 16, 3, dense_h, non_zero_center, false);
                let prob = NormalizedProblem::from_raw(&raw).expect("normalize");
                assert_eq!(prob.m_ineq, prob.raw.m);
                let mut ws = KktWorkspace::new(&prob);

                for key in [
                    ActiveSetKey::empty(prob.m_ineq),
                    ActiveSetKey::from_indices(prob.m_ineq, &[0, 2]),
                ] {
                    for &force_mgs in &[false, true] {
                        let Tier1ActiveOutcome::Solved(mut solved) = factor_and_solve_tier1_active(
                            &prob, &key, true, force_mgs, false, 1e-6, &mut ws, None,
                        ) else {
                            panic!("expected Tier1 solve");
                        };
                        solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
                        mark_active_flags(
                            &mut ws.tier1.is_active,
                            prob.m_ineq,
                            &ws.tier1.active_idx,
                        );
                        let k = ws.tier1.active_idx.len();

                        for th in &test_points {
                            let pre = &*ws.pre;
                            let t1 = &mut ws.tier1;
                            eval_u_and_lam(
                                &t1.f_u,
                                &t1.g_u,
                                &t1.f_lam_tilde,
                                &t1.g_lam_tilde,
                                prob.n_red,
                                k,
                                prob.p_eff,
                                th,
                                &mut t1.lazy.u_hat,
                                &mut t1.lazy.lam_hat,
                            );
                            // Ensure all inactive rows are strictly feasible in whitened space
                            // (precondition guaranteed by `verify_witness_point_at_theta`).
                            let all_inact_pos = (0..prob.m_ineq).all(|i| {
                                if t1.is_active[i] {
                                    return true;
                                }
                                let au = &pre.a_u_unit[i * prob.n_red..(i + 1) * prob.n_red];
                                let wt = &pre.w_th_unit[i * prob.p_eff..(i + 1) * prob.p_eff];
                                pre.w_const_unit[i] + neumaier_dot(wt, th)
                                    - neumaier_dot(au, &t1.lazy.u_hat)
                                    > 1e-6
                            });
                            if !all_inact_pos {
                                continue;
                            }
                            let all_dual_pos = t1.lazy.lam_hat.iter().all(|&l| l >= 0.0);
                            let th_norm = th.iter().map(|v| v * v).sum::<f64>().sqrt();
                            let u_mid_norm =
                                t1.lazy.u_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
                            let ub = certify_orig_kkt_chord_fast(
                                &prob,
                                pre,
                                t1,
                                th,
                                th_norm,
                                u_mid_norm,
                                solved.is_mgs_qr(),
                            );
                            let exact = check_orig_kkt_at_point(
                                &prob,
                                pre,
                                &t1.active_idx,
                                th,
                                &t1.lazy.u_hat,
                                &t1.lazy.lam_hat,
                            );
                            let full_ref = exact_orig_kkt_reference(
                                &prob,
                                pre,
                                &t1.active_idx,
                                th,
                                &t1.lazy.u_hat,
                                &t1.lazy.lam_hat,
                            );
                            // Stage B diagonal fallback must match full reference bit-for-bit.
                            assert_eq!(
                                exact.to_bits(),
                                full_ref.to_bits(),
                                "Stage B mismatch (dense_h={dense_h}, nzc={non_zero_center})"
                            );
                            if all_dual_pos {
                                let ub_val = ub.expect(
                                    "Stage A should certify well-conditioned feasible point",
                                );
                                assert!(
                                    ub_val <= 5e-10,
                                    "Stage A ub too large: {ub_val} (exact={exact})"
                                );
                                assert!(
                                    ub_val >= exact,
                                    "Stage A SOUNDNESS VIOLATION: ub={ub_val} < exact={exact} (dense_h={dense_h}, nzc={non_zero_center}, mgs={force_mgs})"
                                );
                                if k == 0 {
                                    certified_k0 += 1;
                                } else {
                                    certified_kpos += 1;
                                }
                            } else if exact > 5e-10 {
                                assert!(
                                    ub.is_none(),
                                    "Stage A must fail-closed on dual-infeasible point (exact={exact})"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(
            certified_k0 >= 8 && certified_kpos >= 8,
            "expected coverage across all modes: k0={certified_k0}, kpos={certified_kpos}"
        );

        // Dedup guard: when `presolve_dedup_identical_ineq` drops a scaled duplicate of
        // an active row (`key = {0}`), the Cauchy-Schwarz strict-slack check MUST fail closed to
        // Stage B (`None`), and Stage B must match full reference bit-for-bit across `0..raw.m`.
        let raw_dup = make_test_mpqp(4, 12, 3, false, false, true);
        let mut prob_dup = NormalizedProblem::from_raw(&raw_dup).expect("normalize dup");
        let n_dropped = crate::presolve::presolve_dedup_identical_ineq(&mut prob_dup);
        assert!(
            n_dropped >= 1 && prob_dup.m_ineq < prob_dup.raw.m,
            "expected presolve dedup to drop scaled duplicate row"
        );
        let mut ws_dup = KktWorkspace::new(&prob_dup);
        let key = ActiveSetKey::from_indices(prob_dup.m_ineq, &[0]);
        let Tier1ActiveOutcome::Solved(mut solved) = factor_and_solve_tier1_active(
            &prob_dup,
            &key,
            true,
            false,
            false,
            1e-6,
            &mut ws_dup,
            None,
        ) else {
            panic!("expected solve");
        };
        solved.ensure_u_law_and_comp_parts(&prob_dup, &ws_dup.pre, &mut ws_dup.tier1);
        let th = [-0.9, 0.0, 0.0];
        let pre = &*ws_dup.pre;
        let t1 = &mut ws_dup.tier1;
        eval_u_and_lam(
            &t1.f_u,
            &t1.g_u,
            &t1.f_lam_tilde,
            &t1.g_lam_tilde,
            prob_dup.n_red,
            1,
            prob_dup.p_eff,
            &th,
            &mut t1.lazy.u_hat,
            &mut t1.lazy.lam_hat,
        );
        let th_n = th.iter().map(|v| v * v).sum::<f64>().sqrt();
        let u_n = t1.lazy.u_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            certify_orig_kkt_chord_fast(&prob_dup, pre, t1, &th, th_n, u_n, false).is_none(),
            "Stage A must fail-closed when a dropped scaled duplicate is active"
        );
        let stage_b = check_orig_kkt_at_point(
            &prob_dup,
            pre,
            &t1.active_idx,
            &th,
            &t1.lazy.u_hat,
            &t1.lazy.lam_hat,
        );
        let full_ref = exact_orig_kkt_reference(
            &prob_dup,
            pre,
            &t1.active_idx,
            &th,
            &t1.lazy.u_hat,
            &t1.lazy.lam_hat,
        );
        assert_eq!(stage_b.to_bits(), full_ref.to_bits());

        // Big-M dropped row (`b = 1e6`) MUST be certified soundly by Stage A (`ub >= exact`)!
        let mut raw_bigm = make_test_mpqp(4, 12, 3, false, false, false);
        raw_bigm.m += 1;
        raw_bigm.a.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        raw_bigm.b.push(1e6);
        raw_bigm.b_th.extend_from_slice(&[0.0, 0.0, 0.0]);
        let mut prob_bm = NormalizedProblem::from_raw(&raw_bigm).expect("normalize bigm");
        let n_bm = crate::presolve::presolve_bigm_box_fast(&mut prob_bm);
        assert!(n_bm >= 1 && prob_bm.m_ineq < prob_bm.raw.m);
        let mut ws_bm = KktWorkspace::new(&prob_bm);
        let key_bm = ActiveSetKey::from_indices(prob_bm.m_ineq, &[0]);
        let Tier1ActiveOutcome::Solved(mut solved_bm) = factor_and_solve_tier1_active(
            &prob_bm, &key_bm, true, false, false, 1e-6, &mut ws_bm, None,
        ) else {
            panic!("expected bigm solve");
        };
        solved_bm.ensure_u_law_and_comp_parts(&prob_bm, &ws_bm.pre, &mut ws_bm.tier1);
        let pre_bm = &*ws_bm.pre;
        let t1_bm = &mut ws_bm.tier1;
        eval_u_and_lam(
            &t1_bm.f_u,
            &t1_bm.g_u,
            &t1_bm.f_lam_tilde,
            &t1_bm.g_lam_tilde,
            prob_bm.n_red,
            1,
            prob_bm.p_eff,
            &th,
            &mut t1_bm.lazy.u_hat,
            &mut t1_bm.lazy.lam_hat,
        );
        let u_bm_n = t1_bm.lazy.u_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
        let ub_bm = certify_orig_kkt_chord_fast(&prob_bm, pre_bm, t1_bm, &th, th_n, u_bm_n, false)
            .expect("Stage A must certify strictly redundant Big-M dropped row");
        let exact_bm = check_orig_kkt_at_point(
            &prob_bm,
            pre_bm,
            &t1_bm.active_idx,
            &th,
            &t1_bm.lazy.u_hat,
            &t1_bm.lazy.lam_hat,
        );
        assert!(
            ub_bm <= 5e-10 && ub_bm >= exact_bm,
            "bigm ub={ub_bm} < exact={exact_bm}"
        );
    }

    #[test]
    fn test_fused_chord_vs_nonfused_equivalence_and_edge_cases() {
        // Test `m_ineq > 64` (80 constraints, n=6, p=4) across interior & near-boundary points.
        let raw = make_test_mpqp(6, 80, 4, true, false, false);
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize 80-row mpqp");
        assert!(prob.m_ineq > 64);
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::empty(prob.m_ineq);
        let Tier1ActiveOutcome::Solved(mut solved) =
            factor_and_solve_tier1_active(&prob, &key, true, false, false, 1e-6, &mut ws, None)
        else {
            panic!("expected solve");
        };
        solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
        mark_active_flags(&mut ws.tier1.is_active, prob.m_ineq, &ws.tier1.active_idx);

        let theta0 = [0.0, 0.0, 0.0, 0.0];
        let dir = [1.0, 0.0, 0.0, 0.0];
        let (mut t_min, mut t_max, mut bw) =
            scan_chord_box_poly_dual(&prob, &ws.tier1, &theta0, &dir, false).expect("box/dual");
        let pad_n4 = 1.0 + higham_gamma_kkt(prob.n_red + 4);
        let pad_p4 = 1.0 + higham_gamma_kkt(prob.p_eff + 4);
        let g_2p2 = higham_gamma_kkt(2 * prob.p_eff + 2);
        let (u0_nrm, ud_nrm, e_u0, e_ud) = {
            let pre = &*ws.pre;
            let t1 = &mut ws.tier1;
            t1.lazy.u0.resize(prob.n_red, 0.0);
            t1.lazy.ud.resize(prob.n_red, 0.0);
            let (mut u0_sq, mut ud_sq, mut e0_sq, mut ed_sq) = (0.0, 0.0, 0.0, 0.0);
            for j in 0..prob.n_red {
                let row = &t1.f_u[j * prob.p_eff..(j + 1) * prob.p_eff];
                let (mut s0, mut sd) = (t1.g_u[j], 0.0);
                let (mut abs_s0, mut abs_sd) = (t1.g_u[j].abs(), 0.0);
                for t in 0..prob.p_eff {
                    s0 = fmadd(row[t], theta0[t], s0);
                    sd = fmadd(row[t], dir[t], sd);
                    abs_s0 = fmadd(row[t].abs(), theta0[t].abs(), abs_s0);
                    abs_sd = fmadd(row[t].abs(), dir[t].abs(), abs_sd);
                }
                t1.lazy.u0[j] = s0;
                t1.lazy.ud[j] = sd;
                u0_sq = fmadd(s0, s0, u0_sq);
                ud_sq = fmadd(sd, sd, ud_sq);
                e0_sq = fmadd(abs_s0, abs_s0, e0_sq);
                ed_sq = fmadd(abs_sd, abs_sd, ed_sq);
            }
            assert!(scan_inactive_chord_f32(
                &prob, pre, t1, &theta0, &dir, false, &mut t_min, &mut t_max, &mut bw,
            ));
            (
                u0_sq.sqrt() * pad_n4,
                ud_sq.sqrt() * pad_n4,
                g_2p2 * e0_sq.sqrt() * pad_n4,
                g_2p2 * ed_sq.sqrt() * pad_n4,
            )
        };
        let gate = 5e-6;
        let u64_half = 0.5 * f64::EPSILON;
        let u32_half = 0.5 * (f32::EPSILON as f64);
        let g2_64 = higham_gamma_kkt(2);
        let pad_f32_out = 1.0 + 8.0 * u32_half;
        let g32_n6 = higham_gamma_f32(prob.n_red + 6);
        let g32_p6 = higham_gamma_f32(prob.p_eff + 6);
        // Test interior midpoint, near-boundary point (narrow-band scalar fallback), and rejected outside point.
        for &step in &[0.5 * (t_min + t_max), t_max - 1.5 * gate, t_max + 0.05] {
            let theta_mid = [
                fmadd(step, dir[0], theta0[0]),
                fmadd(step, dir[1], theta0[1]),
                fmadd(step, dir[2], theta0[2]),
                fmadd(step, dir[3], theta0[3]),
            ];
            let s_abs = step.abs();
            let d_nrm = 1.0 * pad_p4;
            let du_ray_ub = (2.0 + 6.0 * u64_half) * (e_u0 + s_abs * e_ud)
                + solved.u_f_fro * g2_64 * (s_abs * d_nrm);
            let fused = FusedChordMeta {
                step,
                u_mid_norm_ub: (u0_nrm + s_abs * ud_nrm + du_ray_ub) * pad_n4,
                au_aff_err: pad_f32_out * (g32_n6 * (u0_nrm + s_abs * ud_nrm) + du_ray_ub),
                wt_aff_err: pad_f32_out * ((g32_p6 + g2_64) * (s_abs * d_nrm)),
                wc_aff_err: pad_f32_out * (5.0 * u32_half),
                sub_aff_pad: pad_f32_out
                    * (1.0 + s_abs)
                    * ((2 * prob.n_red + 2 * prob.p_eff + 16) as f64)
                    * (f32::MIN_POSITIVE as f64),
            };
            let (out_fused, _) = verify_witness_point_at_theta(
                &prob,
                &mut ws,
                solved.u_f_fro,
                solved.u_eff_mag,
                solved.amp,
                solved.amp_dual,
                solved.active_w_input_scale,
                solved.inv_r_fro2,
                solved.comp_inact_params,
                solved.is_mgs_qr(),
                gate,
                &theta_mid,
                step,
                Some(fused),
                true,
                0.0,
            );
            let (out_plain, _) = verify_witness_point_at_theta(
                &prob,
                &mut ws,
                solved.u_f_fro,
                solved.u_eff_mag,
                solved.amp,
                solved.amp_dual,
                solved.active_w_input_scale,
                solved.inv_r_fro2,
                solved.comp_inact_params,
                solved.is_mgs_qr(),
                gate,
                &theta_mid,
                step,
                None,
                true,
                0.0,
            );
            match (&out_fused, &out_plain) {
                (
                    ChordWitnessOut::Accepted { r_lb: r_f, .. },
                    ChordWitnessOut::Accepted { r_lb: r_p, .. },
                ) => {
                    assert!(
                        *r_f <= *r_p + 1e-12,
                        "fused r_lb must remain conservative: r_f={r_f}, r_p={r_p}"
                    );
                }
                (ChordWitnessOut::Rejected { .. }, ChordWitnessOut::Rejected { .. })
                | (ChordWitnessOut::MarginBlocked { .. }, ChordWitnessOut::MarginBlocked { .. }) => {
                }
                _ => panic!("fused vs non-fused outcome mismatch at step={step}"),
            }
        }

        // Edge case: `m_ineq == 0` (unconstrained mpQP).
        let raw_0 = make_test_mpqp(3, 0, 2, false, false, false);
        let prob_0 = NormalizedProblem::from_raw(&raw_0).expect("normalize m=0");
        let mut ws_0 = KktWorkspace::new(&prob_0);
        let Tier1ActiveOutcome::Solved(mut solved_0) = factor_and_solve_tier1_active(
            &prob_0,
            &ActiveSetKey::empty(0),
            true,
            false,
            false,
            1e-6,
            &mut ws_0,
            None,
        ) else {
            panic!("expected m=0 solve");
        };
        solved_0.ensure_u_law_and_comp_parts(&prob_0, &ws_0.pre, &mut ws_0.tier1);
        mark_active_flags(&mut ws_0.tier1.is_active, 0, &ws_0.tier1.active_idx);
        let out_0 = try_chord_midpoint_witness(
            &prob_0,
            &mut ws_0,
            solved_0.u_f_fro,
            solved_0.u_eff_mag,
            solved_0.amp,
            solved_0.amp_dual,
            solved_0.active_w_input_scale,
            solved_0.inv_r_fro2,
            solved_0.comp_inact_params,
            solved_0.is_mgs_qr(),
            1e-6,
            FacetHint {
                theta_f: &[-1.0, 0.0],
                normal: &[1.0, 0.0],
            },
            None,
            true,
            0.0,
        );
        assert!(matches!(out_0, ChordWitnessOut::Accepted { .. }));
    }

    /// `f32` SoA chord scan + Higham `verify_inactive_rows_fused` vs exact `f64`
    /// non-fused verification — verifies zero false accepts across tight-row boundary injection,
    /// scalar `f64` tight-row fallback, and `NaN`/`Inf` fail-closed handling.
    #[test]
    fn test_f32_chord_higham_zero_false_accept_and_nan_fail_closed() {
        for &dense_h in &[false, true] {
            let mut raw = make_test_mpqp(10, 96, 6, dense_h, true, false);
            // Force constraints 0 & 2 strictly active at theta=0 and keep row 20 tight along the ray.
            raw.b[0] = -0.5;
            raw.b[2] = -0.5;
            raw.b[20] = 0.4;
            let prob = NormalizedProblem::from_raw(&raw).expect("normalize ray-witness test QP");
            let mut ws = KktWorkspace::new(&prob);
            assert!(ws.pre.f32_soa_valid);
            assert_eq!(ws.pre.m_pad8 % 8, 0);
            assert!(ws.pre.m_pad8 >= prob.m_ineq);

            let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 2]);
            let Tier1ActiveOutcome::Solved(mut solved) =
                factor_and_solve_tier1_active(&prob, &key, true, false, false, 1e-6, &mut ws, None)
            else {
                panic!("expected Tier1 active solve (dense_h={dense_h})");
            };
            solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
            mark_active_flags(&mut ws.tier1.is_active, prob.m_ineq, &ws.tier1.active_idx);

            let theta0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let dir = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            let (mut t_min, mut t_max, mut bw) =
                scan_chord_box_poly_dual(&prob, &ws.tier1, &theta0, &dir, false)
                    .expect("box/poly/dual chord interval");
            let pad_n4 = 1.0 + higham_gamma_kkt(prob.n_red + 4);
            let pad_p4 = 1.0 + higham_gamma_kkt(prob.p_eff + 4);
            let g_2p2 = higham_gamma_kkt(2 * prob.p_eff + 2);
            let (u0_nrm, ud_nrm, e_u0, e_ud) = {
                let pre = &*ws.pre;
                let t1 = &mut ws.tier1;
                t1.lazy.u0.resize(prob.n_red, 0.0);
                t1.lazy.ud.resize(prob.n_red, 0.0);
                let (mut u0_sq, mut ud_sq, mut e0_sq, mut ed_sq) = (0.0, 0.0, 0.0, 0.0);
                for j in 0..prob.n_red {
                    let row = &t1.f_u[j * prob.p_eff..(j + 1) * prob.p_eff];
                    let (mut s0, mut sd) = (t1.g_u[j], 0.0);
                    let (mut a0, mut ad) = (t1.g_u[j].abs(), 0.0);
                    for t in 0..prob.p_eff {
                        s0 = fmadd(row[t], theta0[t], s0);
                        sd = fmadd(row[t], dir[t], sd);
                        a0 = fmadd(row[t].abs(), theta0[t].abs(), a0);
                        ad = fmadd(row[t].abs(), dir[t].abs(), ad);
                    }
                    t1.lazy.u0[j] = s0;
                    t1.lazy.ud[j] = sd;
                    u0_sq = fmadd(s0, s0, u0_sq);
                    ud_sq = fmadd(sd, sd, ud_sq);
                    e0_sq = fmadd(a0, a0, e0_sq);
                    ed_sq = fmadd(ad, ad, ed_sq);
                }
                assert!(scan_inactive_chord_f32(
                    &prob, pre, t1, &theta0, &dir, false, &mut t_min, &mut t_max, &mut bw,
                ));
                (
                    u0_sq.sqrt() * pad_n4,
                    ud_sq.sqrt() * pad_n4,
                    g_2p2 * e0_sq.sqrt() * pad_n4,
                    g_2p2 * ed_sq.sqrt() * pad_n4,
                )
            };

            let gate = 1e-6;
            let u64_half = 0.5 * f64::EPSILON;
            let u32_half = 0.5 * (f32::EPSILON as f64);
            let g2_64 = higham_gamma_kkt(2);
            let pad_f32_out = 1.0 + 8.0 * u32_half;
            let g32_n6 = higham_gamma_f32(prob.n_red + 6);
            let g32_p6 = higham_gamma_f32(prob.p_eff + 6);
            let build_meta = |step: f64| {
                let s_abs = step.abs();
                let d_nrm = pad_p4;
                let du_ray_ub = (2.0 + 6.0 * u64_half) * (e_u0 + s_abs * e_ud)
                    + solved.u_f_fro * g2_64 * (s_abs * d_nrm);
                FusedChordMeta {
                    step,
                    u_mid_norm_ub: (u0_nrm + s_abs * ud_nrm + du_ray_ub) * pad_n4,
                    au_aff_err: pad_f32_out * (g32_n6 * (u0_nrm + s_abs * ud_nrm) + du_ray_ub),
                    wt_aff_err: pad_f32_out * ((g32_p6 + g2_64) * (s_abs * d_nrm)),
                    wc_aff_err: pad_f32_out * (5.0 * u32_half),
                    sub_aff_pad: pad_f32_out
                        * (1.0 + s_abs)
                        * ((2 * prob.n_red + 2 * prob.p_eff + 16) as f64)
                        * (f32::MIN_POSITIVE as f64),
                }
            };

            // Sweep interior, tight near-boundary (`+1.5*gate`, `+0.5*gate`), and exterior steps.
            let mid = 0.5 * (t_min + t_max);
            for &step in &[
                mid,
                t_max - 1.5 * gate,
                t_max - 0.5 * gate,
                t_max + 2.0 * gate,
            ] {
                let mut theta_mid = [0.0f64; 6];
                for j in 0..6 {
                    theta_mid[j] = fmadd(step, dir[j], theta0[j]);
                }
                let fused = build_meta(step);
                let (out_fused, _) = verify_witness_point_at_theta(
                    &prob,
                    &mut ws,
                    solved.u_f_fro,
                    solved.u_eff_mag,
                    solved.amp,
                    solved.amp_dual,
                    solved.active_w_input_scale,
                    solved.inv_r_fro2,
                    solved.comp_inact_params,
                    solved.is_mgs_qr(),
                    gate,
                    &theta_mid,
                    step,
                    Some(fused),
                    true,
                    0.0,
                );
                let (out_plain, _) = verify_witness_point_at_theta(
                    &prob,
                    &mut ws,
                    solved.u_f_fro,
                    solved.u_eff_mag,
                    solved.amp,
                    solved.amp_dual,
                    solved.active_w_input_scale,
                    solved.inv_r_fro2,
                    solved.comp_inact_params,
                    solved.is_mgs_qr(),
                    gate,
                    &theta_mid,
                    step,
                    None,
                    true,
                    0.0,
                );
                match (&out_fused, &out_plain) {
                    (
                        ChordWitnessOut::Accepted {
                            r_lb: r_f,
                            kkt_res: k_f,
                            ..
                        },
                        ChordWitnessOut::Accepted { r_lb: r_p, .. },
                    ) => {
                        assert!(
                            *r_f <= *r_p + 1e-12,
                            "fused r_lb must never exceed f64 r_lb: r_f={r_f}, r_p={r_p}"
                        );
                        assert!(
                            k_f.is_finite() && *k_f <= 5e-10,
                            "accepted fused witness must certify orig KKT <= 5e-10, got {k_f:.3e}"
                        );
                    }
                    (ChordWitnessOut::Accepted { .. }, _) => {
                        panic!(
                            "ZERO FALSE ACCEPT violated at dense_h={dense_h} step={step}: fused accepted while f64 rejected"
                        );
                    }
                    _ => {}
                }
            }

            // Inject NaN / Inf into `chord_c0` and `FusedChordMeta` -> must fail closed (fallback to f64, never false-accept).
            let out_bad_step = t_max + 0.05;
            let mut theta_out = [0.0f64; 6];
            for j in 0..6 {
                theta_out[j] = fmadd(out_bad_step, dir[j], theta0[j]);
            }
            let saved_c0 = ws.tier1.lazy.chord_c0[5];
            let saved_cp = ws.tier1.lazy.chord_cp[5];
            ws.tier1.lazy.chord_c0[5] = f32::NAN;
            ws.tier1.lazy.chord_cp[5] = f32::INFINITY;
            let (out_nan_row, _) = verify_witness_point_at_theta(
                &prob,
                &mut ws,
                solved.u_f_fro,
                solved.u_eff_mag,
                solved.amp,
                solved.amp_dual,
                solved.active_w_input_scale,
                solved.inv_r_fro2,
                solved.comp_inact_params,
                solved.is_mgs_qr(),
                gate,
                &theta_out,
                out_bad_step,
                Some(build_meta(out_bad_step)),
                true,
                0.0,
            );
            assert!(
                !matches!(out_nan_row, ChordWitnessOut::Accepted { .. }),
                "NaN/Inf in cached f32 chord row must NEVER falsely accept an outside point"
            );
            ws.tier1.lazy.chord_c0[5] = saved_c0;
            ws.tier1.lazy.chord_cp[5] = saved_cp;

            let mut meta_nan = build_meta(out_bad_step);
            meta_nan.au_aff_err = f64::NAN;
            let (out_nan_meta, _) = verify_witness_point_at_theta(
                &prob,
                &mut ws,
                solved.u_f_fro,
                solved.u_eff_mag,
                solved.amp,
                solved.amp_dual,
                solved.active_w_input_scale,
                solved.inv_r_fro2,
                solved.comp_inact_params,
                solved.is_mgs_qr(),
                gate,
                &theta_out,
                out_bad_step,
                Some(meta_nan),
                true,
                0.0,
            );
            assert!(
                !matches!(out_nan_meta, ChordWitnessOut::Accepted { .. }),
                "NaN in FusedChordMeta must fail closed via f64 fallback"
            );
        }
    }

    /// Ray-2 `c0_2 = fmadd(t_mid1, cp_1, c0_1)` reuse equivalence against
    /// full fresh `scan_inactive_chord_f32`, plus pinched Ray-1 (`t_max <= 1e-11`) skip.
    #[test]
    fn test_ray2_c0_reuse_equivalence_and_pinched_ray1_skip() {
        let mut raw = make_test_mpqp(10, 80, 6, true, true, false);
        raw.b[0] = -0.5;
        raw.b[2] = -0.5;
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize ray2 test QP");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 2]);
        let Tier1ActiveOutcome::Solved(mut solved) =
            factor_and_solve_tier1_active(&prob, &key, true, false, false, 1e-6, &mut ws, None)
        else {
            panic!("expected Tier1 active solve");
        };
        solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
        mark_active_flags(&mut ws.tier1.is_active, prob.m_ineq, &ws.tier1.active_idx);

        let theta0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let d1 = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let d2 = [0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        let pre = &*ws.pre;
        let t1 = &mut ws.tier1;
        t1.lazy.u0.resize(prob.n_red, 0.0);
        t1.lazy.ud.resize(prob.n_red, 0.0);
        for j in 0..prob.n_red {
            let row = &t1.f_u[j * prob.p_eff..(j + 1) * prob.p_eff];
            let (mut s0, mut sd) = (t1.g_u[j], 0.0);
            for t in 0..prob.p_eff {
                s0 = fmadd(row[t], theta0[t], s0);
                sd = fmadd(row[t], d1[t], sd);
            }
            t1.lazy.u0[j] = s0;
            t1.lazy.ud[j] = sd;
        }
        let (mut t1_min, mut t1_max, mut bw1) =
            scan_chord_box_poly_dual(&prob, t1, &theta0, &d1, false).expect("ray1 dual chord");
        assert!(scan_inactive_chord_f32(
            &prob,
            pre,
            t1,
            &theta0,
            &d1,
            false,
            &mut t1_min,
            &mut t1_max,
            &mut bw1,
        ));
        let t_mid1 = 0.5 * (t1_min + t1_max);
        let mut theta1 = [0.0f64; 6];
        for t in 0..6 {
            theta1[t] = fmadd(t_mid1, d1[t], theta0[t]);
        }
        // Compute ud2 for Ray-2 reuse path.
        for j in 0..prob.n_red {
            let row = &t1.f_u[j * prob.p_eff..(j + 1) * prob.p_eff];
            let mut sd2 = 0.0;
            for t in 0..prob.p_eff {
                sd2 = fmadd(row[t], d2[t], sd2);
            }
            t1.lazy.ud[j] = sd2;
        }
        let (mut r2_min_reuse, mut r2_max_reuse, mut r2_bw_reuse) =
            scan_chord_box_poly_dual(&prob, t1, &theta1, &d2, true).expect("ray2 dual chord");
        assert!(scan_chord_inactive_dir_only_f32(
            &prob,
            pre,
            t1,
            &d2,
            t_mid1,
            &mut r2_min_reuse,
            &mut r2_max_reuse,
            &mut r2_bw_reuse,
        ));
        let c0_reuse = t1.lazy.chord_c0[..prob.m_ineq].to_vec();
        let cp_reuse = t1.lazy.chord_cp[..prob.m_ineq].to_vec();

        // Compare against full fresh Ray-2 recomputation from `(theta1, u(theta1), d2, ud2)`.
        for j in 0..prob.n_red {
            let row = &t1.f_u[j * prob.p_eff..(j + 1) * prob.p_eff];
            let mut s1 = t1.g_u[j];
            for t in 0..prob.p_eff {
                s1 = fmadd(row[t], theta1[t], s1);
            }
            t1.lazy.u0[j] = s1;
        }
        let (mut r2_min_fresh, mut r2_max_fresh, mut r2_bw_fresh) =
            scan_chord_box_poly_dual(&prob, t1, &theta1, &d2, true).expect("ray2 fresh dual chord");
        assert!(scan_inactive_chord_f32(
            &prob,
            pre,
            t1,
            &theta1,
            &d2,
            false,
            &mut r2_min_fresh,
            &mut r2_max_fresh,
            &mut r2_bw_fresh,
        ));
        for i in 0..prob.m_ineq {
            if t1.is_active[i] {
                continue;
            }
            let diff_c0 = (c0_reuse[i] - t1.lazy.chord_c0[i]).abs();
            let diff_cp = (cp_reuse[i] - t1.lazy.chord_cp[i]).abs();
            let scale = 1.0f32
                + c0_reuse[i].abs()
                + t1.lazy.chord_c0[i].abs()
                + cp_reuse[i].abs()
                + t1.lazy.chord_cp[i].abs();
            assert!(
                diff_c0 <= 1e-4 * scale,
                "row {i}: Ray-2 c0 reuse mismatch: reuse={} fresh={} diff={diff_c0}",
                c0_reuse[i],
                t1.lazy.chord_c0[i]
            );
            assert!(
                diff_cp <= 1e-5 * scale,
                "row {i}: Ray-2 cp mismatch: reuse={} fresh={} diff={diff_cp}",
                cp_reuse[i],
                t1.lazy.chord_cp[i]
            );
        }
        assert!(
            (r2_min_reuse - r2_min_fresh).abs() <= 1e-4 * (1.0 + r2_min_fresh.abs())
                && (r2_max_reuse - r2_max_fresh).abs() <= 1e-4 * (1.0 + r2_max_fresh.abs()),
            "Ray-2 chord bounds mismatch: reuse=({r2_min_reuse},{r2_max_reuse}) fresh=({r2_min_fresh},{r2_max_fresh})"
        );

        // Pinched Ray-1 (`t_max <= 1e-11` against the domain box wall `theta[0] = 1 - 1e-12`):
        // must reject cleanly without spurious Ray-2 acceptance.
        let out_pinch = try_chord_midpoint_witness(
            &prob,
            &mut ws,
            solved.u_f_fro,
            solved.u_eff_mag,
            solved.amp,
            solved.amp_dual,
            solved.active_w_input_scale,
            solved.inv_r_fro2,
            solved.comp_inact_params,
            solved.is_mgs_qr(),
            1e-6,
            FacetHint {
                theta_f: &[1.0 - 1e-12, 0.0, 0.0, 0.0, 0.0, 0.0],
                normal: &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            None,
            true,
            0.0,
        );
        assert!(
            matches!(out_pinch, ChordWitnessOut::Rejected { .. }),
            "pinched Ray-1 (t_max <= 1e-11) must skip Ray-2 and reject"
        );
    }

    /// `certify_orig_kkt_chord_fast` for `n_eq > 0` — verifies certified
    /// `ub <= 5e-10` and `ub >= exact_kkt` on well-conditioned equality QPs (diag & dense `H`,
    /// Cholesky & MGS-QR) AND strict `None` fail-closed on ill-conditioned / rank-deficient /
    /// dropped-inequality equality QPs.
    #[test]
    fn test_certify_orig_kkt_chord_fast_neq_gt0_and_fail_closed() {
        fn make_eq_qp(
            dense_h: bool,
            ill_cond_eq: bool,
            rank_def_eq: bool,
            drop_ineq: bool,
        ) -> MpqpRaw {
            let n = 8usize;
            let p = 4usize;
            let n_eq = 2usize;
            let m_ineq = 14usize;
            let m = n_eq + m_ineq;
            let mut h = vec![0.0f64; n * n];
            for i in 0..n {
                h[i * n + i] = 2.0 + 0.25 * (i as f64);
                if dense_h && i + 1 < n {
                    h[i * n + (i + 1)] = 0.35;
                    h[(i + 1) * n + i] = 0.35;
                }
            }
            let f: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 3) as f64 - 1.0)).collect();
            let mut f_th = vec![0.0f64; n * p];
            for i in 0..n {
                for j in 0..p {
                    f_th[i * p + j] = if i % p == j { 0.4 } else { 0.05 };
                }
            }
            let mut a = vec![0.0f64; m * n];
            let mut b = vec![0.0f64; m];
            let mut b_th = vec![0.0f64; m * p];
            // Equality rows 0 and 1.
            a[0] = 1.0;
            a[1] = 0.5;
            b[0] = 0.1;
            b_th[0] = 0.2;
            if rank_def_eq {
                a[n] = 2.0;
                a[n + 1] = 1.0;
                b[1] = 0.2;
                b_th[p] = 0.4;
            } else if ill_cond_eq {
                a[n] = 1.0;
                a[n + 1] = 0.5;
                a[n + 2] = 1e-11;
                b[1] = 0.1;
                b_th[p] = 0.2;
            } else {
                a[n + 2] = 1.0;
                a[n + 3] = -0.5;
                b[1] = -0.05;
                b_th[p + 1] = 0.15;
            }
            // Inequality rows 2..m.
            for r in 0..m_ineq {
                let row = n_eq + r;
                if drop_ineq && r == m_ineq - 1 {
                    // Exact scaled duplicate of row `n_eq + 1` -> dropped by presolve (`m_ineq + n_eq < raw.m`).
                    let src = n_eq + 1;
                    for j in 0..n {
                        a[row * n + j] = 2.0 * a[src * n + j];
                    }
                    b[row] = 2.0 * b[src];
                    for t in 0..p {
                        b_th[row * p + t] = 2.0 * b_th[src * p + t];
                    }
                } else {
                    let dim = 2 + (r % (n - 2));
                    let sgn = if r % 2 == 0 { 1.0 } else { -1.0 };
                    a[row * n + dim] = sgn;
                    b[row] = if r == 0 {
                        -0.25
                    } else {
                        2.0 + 0.1 * (r as f64)
                    };
                    b_th[row * p + (r % p)] = 0.1;
                }
            }
            MpqpRaw {
                n,
                m,
                p,
                n_eq,
                k_th: 0,
                h,
                f,
                f_th,
                a,
                b,
                b_th,
                eq: vec![0, 1],
                thmin: vec![-1.0; p],
                thmax: vec![1.0; p],
                ath: Vec::new(),
                bth: Vec::new(),
                flags: 0,
                meta_json: String::new(),
            }
        }

        // 1. Well-conditioned equality QPs: diag & dense H, Cholesky & MGS-QR.
        for &dense_h in &[false, true] {
            let raw = make_eq_qp(dense_h, false, false, false);
            let prob = NormalizedProblem::from_raw(&raw).expect("normalize well-cond eq QP");
            assert_eq!(prob.raw.n_eq, 2);
            assert_eq!(prob.rank_eq, 2);
            let mut ws = KktWorkspace::new(&prob);
            let key = ActiveSetKey::from_indices(prob.m_ineq, &[0]);
            for &use_mgs in &[false, true] {
                let Tier1ActiveOutcome::Solved(mut solved) = factor_and_solve_tier1_active(
                    &prob, &key, true, false, use_mgs, 1e-6, &mut ws, None,
                ) else {
                    panic!("expected Tier1 solve (dense_h={dense_h}, use_mgs={use_mgs})");
                };
                solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
                let theta = [0.05, -0.08, 0.04, -0.03];
                let u_mid_norm = eval_u_only(
                    &ws.tier1.f_u,
                    &ws.tier1.g_u,
                    prob.n_red,
                    prob.p_eff,
                    &theta,
                    &mut ws.tier1.lazy.u_hat,
                );
                let k = ws.tier1.active_idx.len();
                ws.tier1.lazy.lam_hat.resize(k, 0.0);
                for r in 0..k {
                    let row = &ws.tier1.f_lam_tilde[r * prob.p_eff..(r + 1) * prob.p_eff];
                    ws.tier1.lazy.lam_hat[r] = ws.tier1.g_lam_tilde[r] + neumaier_dot(row, &theta);
                }
                let th_norm =
                    crate::kkt::overflow_safe_l2(&theta) * (1.0 + higham_gamma_kkt(prob.p_eff + 2));
                let fast_ub = certify_orig_kkt_chord_fast(
                    &prob,
                    &ws.pre,
                    &ws.tier1,
                    &theta,
                    th_norm,
                    u_mid_norm,
                    solved.is_mgs_qr(),
                )
                .unwrap_or_else(|| {
                    panic!(
                        "expected Some(ub) on well-cond eq QP (dense_h={dense_h}, use_mgs={use_mgs})"
                    )
                });
                let exact_res = check_orig_kkt_at_point(
                    &prob,
                    &ws.pre,
                    &ws.tier1.active_idx,
                    &theta,
                    &ws.tier1.lazy.u_hat,
                    &ws.tier1.lazy.lam_hat,
                );
                assert!(
                    fast_ub.is_finite() && fast_ub <= 5e-10,
                    "expected fast_ub <= 5e-10, got {fast_ub:.3e}"
                );
                assert!(
                    fast_ub >= exact_res,
                    "soundness violation (dense_h={dense_h}, use_mgs={use_mgs}): fast_ub={fast_ub:.3e} < exact={exact_res:.3e}"
                );
            }
        }

        // 2. Fail-closed checks: ill-conditioned eq, rank-deficient eq, and dropped inequality.
        for &(label, ill, rdef, drop_i) in &[
            ("ill_cond_eq", true, false, false),
            ("rank_def_eq", false, true, false),
            ("drop_ineq_eq", false, false, true),
        ] {
            let raw = make_eq_qp(true, ill, rdef, drop_i);
            let mut prob = NormalizedProblem::from_raw(&raw).expect(label);
            if drop_i {
                let n_drop = crate::presolve::presolve_dedup_identical_ineq(&mut prob);
                assert!(
                    n_drop >= 1 && prob.m_ineq + prob.raw.n_eq < prob.raw.m,
                    "expected presolve to drop duplicate inequality"
                );
            }
            let mut ws = KktWorkspace::new(&prob);
            let key = ActiveSetKey::empty(prob.m_ineq);
            let Tier1ActiveOutcome::Solved(mut solved) =
                factor_and_solve_tier1_active(&prob, &key, true, false, false, 1e-6, &mut ws, None)
            else {
                panic!("expected empty active-set solve for {label}");
            };
            solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
            let theta = [0.05, -0.04, 0.03, -0.02];
            let u_mid_norm = eval_u_only(
                &ws.tier1.f_u,
                &ws.tier1.g_u,
                prob.n_red,
                prob.p_eff,
                &theta,
                &mut ws.tier1.lazy.u_hat,
            );
            ws.tier1.lazy.lam_hat.clear();
            let th_norm =
                crate::kkt::overflow_safe_l2(&theta) * (1.0 + higham_gamma_kkt(prob.p_eff + 2));
            let res = certify_orig_kkt_chord_fast(
                &prob, &ws.pre, &ws.tier1, &theta, th_norm, u_mid_norm, false,
            );
            assert!(
                res.is_none(),
                "{label} MUST fail closed to None in certify_orig_kkt_chord_fast, got {res:?}"
            );
        }
    }
}
