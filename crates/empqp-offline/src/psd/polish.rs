//! Export-time certification, unregularized Primal Active-Set multiscale PSD-QP seed polish, and
//! unified subspace `w`-canonical dual LP (serving both Phase 1 primary and Phase 2 secondary cones).

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, eft_dot_value, two_prod, two_sum};
use empqp_core::linalg::{
    pivoted_qr, pivoted_qr_into, qr_apply_qt, qr_rank_and_rcond, qr_solve_ls_into, PivotedQr,
};
use empqp_core::lp::{solve_chebyshev_ball_lp, CenterVec, ChebStatus, LpStatus};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{ActiveSetKey, ProblemClass};
use empqp_online::OnlineWorkspace;

use crate::kkt::{overflow_safe_l2, KktSystem, KktWorkspace, PolishExportOutcome};
use crate::kkt_polish::{
    check_exported_orig_kkt_at, check_orig_kkt_detail_ws_with_recovery,
    min_slack_and_max_err_on_sys,
};
use crate::kkt_precomp::higham_gamma_kkt;

use super::phase1::{
    assemble_and_factor_psd_kkt, build_q_sec_basis, project_onto_q_sec, solve_equil_kkt_cond_eft,
};
use super::{
    build_a_nh_qr, canon_dual_weight, check_active_rows_full_rank, dot_f64, fill_unit_at_cols,
    lift_psd_z_col, mat_mul_add, mat_t_mul, qr_apply_q, qr_back_sub, qr_forward_sub_rt,
    solve_boxed_dual_simplex_lp, with_psd_state, PsdPrecomp, PsdScratch,
};

/// Export-time exact ball recentering & full-ball `<= 1e-9` original-space KKT certification for
/// PSD-QP / pure mpLP regions (preserves every primary and secondary minimum-norm dual halfspace).
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_psd_region_for_export(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &mut CenterVec,
    radius: &mut f64,
    r_lower_64: &mut f64,
    is_radius_lower_bound: &mut bool,
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> Result<PolishExportOutcome, String> {
    let p_eff = prob.p_eff;
    let assume_unit = prob.k_th_norm == 0 || prob.a_th_norm_is_unit;

    let mut cached_slack_err: Option<(f64, f64)> = None;
    let mut ran_exact_cheb = false;
    if p_eff > 0 && sys.q_rows > 0 {
        let (s_min, max_err) = if center.len() == p_eff {
            min_slack_and_max_err_on_sys(assume_unit, sys, center)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let need_exact_cheb = *is_radius_lower_bound
            || !radius.is_finite()
            || !s_min.is_finite()
            || !max_err.is_finite()
            || *radius < r_cut
            || s_min < r_cut
            || (ws.strict_radius_cut && (*r_lower_64 < r_cut || s_min - max_err < r_cut))
            || (s_min - *radius).abs() > 5e-7 * (1.0 + s_min.abs());
        if need_exact_cheb {
            ran_exact_cheb = true;
            let mut cheb = solve_chebyshev_ball_lp(
                &sys.a_rows,
                &sys.b_rhs,
                Some(&sys.row_err_norm),
                sys.q_rows,
                p_eff,
                assume_unit,
            );
            if ws.strict_radius_cut
                && cheb.status == ChebStatus::Optimal
                && cheb.r_lower_64 < r_cut
                && cheb.r_upper_64 >= r_cut
            {
                crate::kkt_polish::tighten_cheb_r_upper_slices(
                    &sys.a_rows,
                    &sys.b_rhs,
                    &sys.row_err_norm,
                    sys.q_rows,
                    p_eff,
                    &mut cheb,
                );
                if cheb.r_lower_64 < r_cut && cheb.r_upper_64 >= r_cut {
                    return Err(format!(
                        "PSD/mpLP export certified radius interval [r_lo={:.3e}, r_hi={:.3e}] renders r_cut={r_cut:.1e} ambiguous",
                        cheb.r_lower_64, cheb.r_upper_64
                    ));
                }
            }
            match cheb.status {
                ChebStatus::NumericalError | ChebStatus::AmbiguousConstantRow { .. } => {
                    return Err(format!(
                        "exact f64 Chebyshev LP failed during PSD/mpLP export ({:?})",
                        cheb.status
                    ));
                }
                ChebStatus::Infeasible => return Ok(PolishExportOutcome::Prune),
                ChebStatus::Optimal if cheb.r_upper_64 <= 0.0 => {
                    return Ok(PolishExportOutcome::Prune);
                }
                ChebStatus::Optimal if cheb.r_upper_64 < r_cut || cheb.radius < r_cut => {
                    return Ok(if cheb.r_lower_64 > 0.0 && cheb.radius >= 1e-12 {
                        PolishExportOutcome::DemoteThin
                    } else {
                        PolishExportOutcome::Prune
                    });
                }
                ChebStatus::Optimal => {
                    if cheb.center.len() != p_eff || !cheb.radius.is_finite() || cheb.radius < 0.0 {
                        return Ok(PolishExportOutcome::Prune);
                    }
                    let max_row_err = sys.row_err_norm[..sys.q_rows]
                        .iter()
                        .fold(0.0f64, |a, &v| a.max(v));
                    *center = cheb.center;
                    *radius = cheb.radius;
                    *r_lower_64 = cheb.r_lower_64;
                    *is_radius_lower_bound = !cheb.r_upper_64.is_finite()
                        || (cheb.r_upper_64 - cheb.radius) > 5e-7 * (1.0 + cheb.radius.abs())
                        || !max_row_err.is_finite()
                        || max_row_err > 5e-7 * (1.0 + cheb.radius.abs());
                    let s_nom_cheb = min_slack_and_max_err_on_sys(assume_unit, sys, center).0;
                    cached_slack_err = Some((s_nom_cheb, max_row_err));
                }
            }
        } else {
            // Eliminate any tiny f32 Chebyshev LP radius overhang (`radius > s_min` by ~1e-8)
            // so the exported ball `B_2(center, *radius)` is strictly inside every f64 halfspace.
            if s_min < *radius {
                *radius = s_min;
                if *r_lower_64 > s_min {
                    *r_lower_64 = s_min;
                }
            }
            cached_slack_err = Some((s_min, max_err));
        }
    }

    if center.len() != p_eff {
        return Ok(PolishExportOutcome::Prune);
    }
    if p_eff > 0 && sys.q_rows > 0 && !*is_radius_lower_bound {
        let (s_nom, max_err) = cached_slack_err
            .unwrap_or_else(|| min_slack_and_max_err_on_sys(assume_unit, sys, center));
        let r_tol = 5e-7 * (1.0 + radius.abs());
        if !max_err.is_finite() || max_err > r_tol || (s_nom.is_finite() && s_nom - *radius > r_tol)
        {
            *is_radius_lower_bound = true;
        }
    }
    let non_canonical_box = !prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2;
    let (high_export_risk, ctr_ratio, s_min_p, s_max_p) = if non_canonical_box {
        let (mut ctr_ratio, mut s_min_p, mut s_max_p) = (0.0f64, f64::INFINITY, 0.0f64);
        for &oj in &prob.free_param_indices {
            let sc = prob.theta_scale[oj].abs();
            if sc > 0.0 && sc.is_finite() {
                ctr_ratio = ctr_ratio.max((prob.theta_center[oj] / sc).abs());
                s_min_p = s_min_p.min(sc);
                s_max_p = s_max_p.max(sc);
            } else {
                ctr_ratio = f64::INFINITY;
            }
        }
        let risk = !ctr_ratio.is_finite()
            || ctr_ratio > 1e3
            || (s_min_p > 0.0 && s_max_p >= 1e5 * s_min_p);
        (risk, ctr_ratio, s_min_p, s_max_p)
    } else {
        (false, 0.0, 1.0, 1.0)
    };
    let (c_kkt, mut any_dual_recovery) =
        check_orig_kkt_detail_ws_with_recovery(&ws.pre.eq_qr, prob, sys, center);
    let mut max_res = c_kkt.max_scaled;
    let mut exported_law: Option<(Vec<f64>, Vec<f64>)> =
        if high_export_risk || (non_canonical_box && (!max_res.is_finite() || max_res > 1e-11)) {
            let mut f_orig = vec![0.0f64; prob.n_orig * prob.p_orig];
            let mut g_orig = vec![0.0f64; prob.n_orig];
            prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, &mut f_orig, &mut g_orig);
            Some((f_orig, g_orig))
        } else {
            None
        };
    if let Some((ref f_orig, ref g_orig)) = exported_law {
        let r_exp = check_exported_orig_kkt_at(&ws.pre.eq_qr, prob, sys, f_orig, g_orig, center);
        max_res = if max_res.is_finite() && r_exp.is_finite() {
            max_res.max(r_exp)
        } else {
            f64::INFINITY
        };
    }
    if !max_res.is_finite() || max_res > 1e-9 {
        return Err(format!(
            "PSD/mpLP export center KKT residual {max_res:.3e} exceeds 1e-9"
        ));
    }
    let r_probe = (*r_lower_64).min(*radius).max(0.0);
    let mut any_pole_clamped = false;
    if p_eff > 0 && r_probe > 0.0 && r_probe.is_finite() {
        let mut pole = [0.0f64; 32];
        let mut pole_heap = Vec::new();
        let pt: &mut [f64] = if p_eff <= 32 {
            &mut pole[..p_eff]
        } else {
            pole_heap.resize(p_eff, 0.0);
            &mut pole_heap[..]
        };
        pt.copy_from_slice(center);
        for t in 0..p_eff {
            let orig_t = center[t];
            for sgn in [1.0f64, -1.0f64] {
                let p_raw = fmadd(sgn, r_probe, orig_t);
                if !(-1.0..=1.0).contains(&p_raw) {
                    any_pole_clamped = true;
                }
                pt[t] = p_raw.clamp(-1.0, 1.0);
                let (p_kkt, p_rec) =
                    check_orig_kkt_detail_ws_with_recovery(&ws.pre.eq_qr, prob, sys, pt);
                any_dual_recovery |= p_rec;
                let mut r_p = p_kkt.max_scaled;
                if exported_law.is_none() && non_canonical_box && (!r_p.is_finite() || r_p > 1e-11)
                {
                    let mut f_orig = vec![0.0f64; prob.n_orig * prob.p_orig];
                    let mut g_orig = vec![0.0f64; prob.n_orig];
                    prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, &mut f_orig, &mut g_orig);
                    let r_c_exp = check_exported_orig_kkt_at(
                        &ws.pre.eq_qr,
                        prob,
                        sys,
                        &f_orig,
                        &g_orig,
                        center,
                    );
                    if !r_c_exp.is_finite() || r_c_exp > 1e-9 {
                        return Err(format!(
                            "PSD/mpLP export center KKT residual {r_c_exp:.3e} exceeds 1e-9"
                        ));
                    }
                    max_res = max_res.max(r_c_exp);
                    exported_law = Some((f_orig, g_orig));
                }
                if let Some((ref f_orig, ref g_orig)) = exported_law {
                    let r_exp =
                        check_exported_orig_kkt_at(&ws.pre.eq_qr, prob, sys, f_orig, g_orig, pt);
                    r_p = if r_p.is_finite() && r_exp.is_finite() {
                        r_p.max(r_exp)
                    } else {
                        f64::INFINITY
                    };
                }
                if !r_p.is_finite() || r_p > 1e-9 {
                    return Err(format!(
                        "PSD/mpLP export ball-pole KKT residual {r_p:.3e} exceeds 1e-9"
                    ));
                }
                max_res = max_res.max(r_p);
            }
            pt[t] = orig_t;
        }
    }

    // Analytical ball-wide + slope stationarity and dual non-negativity certification over the
    // full exported ball `B_2(center, r_ball)` (matches `empqp-verify` Stage 3 contract `<= 1e-9`).
    // Fast rigorous theorem screen: since stationarity `e(theta) = e(c) + E (theta - c)` is exact
    // affine in `theta` and `s_d(c +/- r_probe e_t) <= s_d_ball` by triangle inequality, unclamped
    // pole checks (without pointwise dual substitution) ALREADY prove
    // `ball_stat <= max_res * (1 + sqrt(p_eff) * r_ball / r_probe)` and
    // `slope_rel <= max_res / r_probe`. Combining this with an `O(k * p_eff)` dual-ball check
    // certifies well-conditioned regions in nanoseconds without scanning `H`, `A`, or `F_theta`.
    let mut r_ball = (*radius).max(0.0);
    if prob.n_red > 0 && p_eff > 0 && r_ball > 0.0 && r_ball.is_finite() {
        let mut rt_diff = compute_rt_diff(prob, center);
        let r_eff = r_ball + rt_diff;
        let k = sys.active_ineq.len();
        let min_a_act_norm = sys
            .active_ineq
            .iter()
            .fold(f64::INFINITY, |acc, &idx| acc.min(ws.pre.a_ineq_norms[idx]));
        let act_norm_bad = k > 0 && (!min_a_act_norm.is_finite() || !(min_a_act_norm > 0.0));
        let small_row_stat_cap = if k > 0 && !act_norm_bad {
            if min_a_act_norm >= 1.0 {
                2e-10
            } else {
                (1e-10 * min_a_act_norm).min(2e-10)
            }
        } else {
            f64::INFINITY
        };

        let eq_pole_safe = prob.rank_eq == 0
            || (!non_canonical_box
                && max_res <= 1e-11
                && ws.pre.eq.as_ref().is_some_and(|eq| {
                    eq.valid
                        && eq.eq_qr_rcond >= 1e-8
                        && eq.z0_const_l2 <= 1e4
                        && eq.z0_th_fro <= 1e4
                }));
        let (z_exp_drift, export_primal_drift, export_stat_rel) = if non_canonical_box {
            psd_non_canonical_export_drifts(prob, sys, ws, ctr_ratio, r_eff, s_min_p, s_max_p)
        } else {
            (0.0, 0.0, 0.0)
        };
        let (primal_fast_certified, dropped_primal_ok) = psd_primal_ball_fast_certified(
            prob,
            sys,
            ws,
            center,
            r_eff,
            cached_slack_err,
            high_export_risk,
            non_canonical_box,
            z_exp_drift,
            export_primal_drift,
        );
        let pole_stat_ub = if r_probe > 0.0 && max_res.is_finite() && export_stat_rel.is_finite() {
            max_res * (1.0 + (p_eff as f64).sqrt() * (r_ball / r_probe)) + export_stat_rel
        } else {
            f64::INFINITY
        };
        let pole_small_row_risk = k > 0
            && (act_norm_bad
                || !pole_stat_ub.is_finite()
                || pole_stat_ub.max(f64::EPSILON) > small_row_stat_cap);
        let pole_ball_certified = !any_pole_clamped
            && !any_dual_recovery
            && r_probe > 0.0
            && r_probe >= 0.99 * r_ball
            && exported_law.is_none()
            && rt_diff <= 1e-14
            && eq_pole_safe
            && primal_fast_certified
            && !pole_small_row_risk
            && max_res.is_finite()
            && pole_stat_ub <= 2e-10
            && max_res + export_stat_rel * r_probe <= 2e-10 * r_probe
            && psd_ball_dual_fast_ok(sys, center, r_eff, p_eff);

        if !pole_ball_certified {
            let non_canon_fast_ok = !non_canonical_box
                || (!high_export_risk
                    && prob.rank_eq == 0
                    && prob.raw.n_eq == 0
                    && (1e-6..=1e6).contains(&s_min_p)
                    && (1e-6..=1e6).contains(&s_max_p)
                    && ws.pre.max_a_ineq_norm <= 1e100
                    && ws.pre.raw_h_inf <= 1e100
                    && export_primal_drift.is_finite()
                    && export_primal_drift <= 5e-11
                    && export_stat_rel.is_finite()
                    && export_stat_rel <= 5e-11
                    && (k == 0 || export_stat_rel <= 0.25 * small_row_stat_cap));
            let mut need_orig_ball = exported_law.is_some()
                || !non_canon_fast_ok
                || prob.rank_eq > 0
                || prob.raw.n_eq > 0
                || rt_diff > 1e-14
                || !dropped_primal_ok
                || !ws.pre.max_raw_b_shift_err.is_finite()
                || ws.pre.max_raw_b_shift_err > 1e-11
                || act_norm_bad;
            let mut fast_ball_err = 0.0f64;
            if !need_orig_ball {
                let (err, stat) = psd_reduced_ball_stat_dual_fast(
                    prob,
                    sys,
                    center,
                    r_eff,
                    !primal_fast_certified,
                    export_primal_drift,
                    export_stat_rel,
                );
                fast_ball_err = err;
                need_orig_ball = !err.is_finite()
                    || err > 2e-10
                    || (k > 0
                        && (!stat.is_finite() || stat.max(f64::EPSILON) > small_row_stat_cap));
            }
            if need_orig_ball {
                let (f_orig, g_orig) = match exported_law.as_ref() {
                    Some((fo, go)) => (fo.as_slice(), go.as_slice()),
                    None => {
                        let mut fo = vec![0.0f64; prob.n_orig * prob.p_orig];
                        let mut go = vec![0.0f64; prob.n_orig];
                        prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, &mut fo, &mut go);
                        exported_law = Some((fo, go));
                        let (fo_r, go_r) = exported_law.as_ref().unwrap();
                        (fo_r.as_slice(), go_r.as_slice())
                    }
                };
                let mut orig_ball = check_psd_orig_ball_stat_exact(
                    &ws.pre.eq_qr,
                    prob,
                    sys,
                    f_orig,
                    g_orig,
                    center,
                    r_ball,
                );
                // If the center/radius came from f32 LP and hit >1e-9, retry once with exact f64 Cheb LP
                // before failing closed (eliminates any f32 dual-wall overhang without slowing normal regions).
                if (!orig_ball.max_err().is_finite() || orig_ball.max_err() > 1e-9)
                    && !ran_exact_cheb
                    && sys.q_rows > 0
                {
                    let cheb = solve_chebyshev_ball_lp(
                        &sys.a_rows,
                        &sys.b_rhs,
                        Some(&sys.row_err_norm),
                        sys.q_rows,
                        p_eff,
                        assume_unit,
                    );
                    match cheb.status {
                        ChebStatus::Infeasible => return Ok(PolishExportOutcome::Prune),
                        ChebStatus::Optimal if cheb.r_upper_64 <= 0.0 => {
                            return Ok(PolishExportOutcome::Prune);
                        }
                        ChebStatus::Optimal if cheb.r_upper_64 < r_cut || cheb.radius < r_cut => {
                            return Ok(if cheb.r_lower_64 > 0.0 && cheb.radius >= 1e-12 {
                                PolishExportOutcome::DemoteThin
                            } else {
                                PolishExportOutcome::Prune
                            });
                        }
                        ChebStatus::Optimal
                            if cheb.center.len() == p_eff
                                && cheb.radius.is_finite()
                                && cheb.radius >= 0.0 =>
                        {
                            let max_row_err = sys.row_err_norm[..sys.q_rows]
                                .iter()
                                .fold(0.0f64, |a, &v| a.max(v));
                            *center = cheb.center;
                            rt_diff = compute_rt_diff(prob, center);
                            *radius = cheb.radius;
                            *r_lower_64 = cheb.r_lower_64;
                            *is_radius_lower_bound = !cheb.r_upper_64.is_finite()
                                || (cheb.r_upper_64 - cheb.radius)
                                    > 5e-7 * (1.0 + cheb.radius.abs())
                                || !max_row_err.is_finite()
                                || max_row_err > 5e-7 * (1.0 + cheb.radius.abs());
                            let (fo_r, go_r) = exported_law.as_ref().unwrap();
                            let new_c_res = ws.check_orig_kkt_at(prob, sys, center);
                            let new_exp_res = check_exported_orig_kkt_at(
                                &ws.pre.eq_qr,
                                prob,
                                sys,
                                fo_r.as_slice(),
                                go_r.as_slice(),
                                center,
                            );
                            let new_c_max = if new_c_res.is_finite() && new_exp_res.is_finite() {
                                new_c_res.max(new_exp_res)
                            } else {
                                f64::INFINITY
                            };
                            if !new_c_max.is_finite() || new_c_max > 1e-9 {
                                return Err(format!(
                                    "PSD/mpLP export recentered center KKT residual {new_c_max:.3e} exceeds 1e-9"
                                ));
                            }
                            max_res = max_res.max(new_c_max);
                            r_ball = (*radius).max(0.0);
                            orig_ball = check_psd_orig_ball_stat_exact(
                                &ws.pre.eq_qr,
                                prob,
                                sys,
                                fo_r.as_slice(),
                                go_r.as_slice(),
                                center,
                                r_ball,
                            );
                        }
                        _ => {}
                    }
                }
                // If only dual non-negativity at the quantized exported ball boundary exceeds 1e-9
                // (e.g. eccentric-box `cheb_center_orig` round-trip drift or small-row-norm dual
                // sensitivity), clamp `radius` strictly inside the certified dual-safe inscribed
                // ball (capped at `<= 5e-7 * (1 + r_ball)`, keeping `r_safe >= r_cut` and marking
                // `is_radius_lower_bound = true`) and re-verify in full 106-bit EFT.
                if orig_ball.ball_dual > 1e-9
                    && orig_ball.ball_primal <= 1e-9
                    && orig_ball.ball_stat <= 1e-9
                    && orig_ball.slope_rel <= 1e-9
                    && orig_ball.ball_comp <= 1e-9
                    && orig_ball.max_safe_dual_r.is_finite()
                {
                    let r_dual_safe = orig_ball.max_safe_dual_r * (1.0 - 1e-11) - 1e-12;
                    let r_safe = if !prob.is_zero_theta_center && rt_diff > 0.0 && sys.q_rows > 0 {
                        let mut c_rt_buf = vec![0.0f64; p_eff];
                        for (fj, &oj) in prob.free_param_indices.iter().enumerate() {
                            let sc = prob.theta_scale[oj];
                            let tc = prob.theta_center[oj];
                            c_rt_buf[fj] = if sc != 0.0 && sc.is_finite() {
                                (fmadd(sc, center[fj], tc) - tc) / sc
                            } else {
                                center[fj]
                            };
                        }
                        let s_rt = min_slack_and_max_err_on_sys(assume_unit, sys, &c_rt_buf).0;
                        if s_rt.is_finite() && s_rt > 0.0 {
                            r_dual_safe.min(s_rt)
                        } else {
                            r_dual_safe
                        }
                    } else {
                        r_dual_safe
                    };
                    if r_safe.is_finite()
                        && r_safe >= r_cut
                        && r_safe < r_ball
                        && (r_ball - r_safe) <= 5e-7 * (1.0 + r_ball)
                    {
                        *radius = r_safe;
                        *r_lower_64 = (*r_lower_64).min(r_safe);
                        *is_radius_lower_bound = true;
                        r_ball = r_safe;
                        let (fo_r, go_r) = exported_law.as_ref().unwrap();
                        orig_ball = check_psd_orig_ball_stat_exact(
                            &ws.pre.eq_qr,
                            prob,
                            sys,
                            fo_r.as_slice(),
                            go_r.as_slice(),
                            center,
                            r_ball,
                        );
                    }
                }
                let orig_ball_err = orig_ball.max_err();
                if !orig_ball_err.is_finite() || orig_ball_err > 1e-9 {
                    return Err(format!(
                        "PSD/mpLP export ball-wide KKT residual {orig_ball_err:.3e} (prim={:.3e}, dual={:.3e}, stat={:.3e}, slope={:.3e}, comp={:.3e}) exceeds 1e-9",
                        orig_ball.ball_primal, orig_ball.ball_dual, orig_ball.ball_stat, orig_ball.slope_rel, orig_ball.ball_comp
                    ));
                }
                max_res = max_res.max(orig_ball_err);
            }
            if !need_orig_ball {
                max_res = max_res.max(fast_ball_err);
            }
        }
    }
    Ok(PolishExportOutcome::KeepRegion(max_res))
}

/// Compute Euclidean round-trip drift `||c_rt - center||_2` under original-coordinate export.
#[inline]
fn compute_rt_diff(prob: &NormalizedProblem<'_>, center: &[f64]) -> f64 {
    if prob.is_zero_theta_center {
        return 0.0;
    }
    let mut diff_sq = 0.0f64;
    for (fj, &oj) in prob.free_param_indices.iter().enumerate() {
        let sc = prob.theta_scale[oj];
        let tc = prob.theta_center[oj];
        let rt = if sc != 0.0 && sc.is_finite() {
            (fmadd(sc, center[fj], tc) - tc) / sc
        } else {
            center[fj]
        };
        let d = rt - center[fj];
        diff_sq = fmadd(d, d, diff_sq);
    }
    diff_sq.sqrt()
}

/// Rigorous full-ball `ball_primal <= 2e-10` (and active complementarity) fast certification over
/// `B_2(center, r_eff)` covering every equality, active (including weakly active `lambda_r == 0`),
/// inactive, and presolve-dropped inequality without scanning all `m_ineq` rows.
/// Returns `(primal_fast_certified, dropped_primal_ok)`. Precomputed non-canonical export drift
/// bounds `(z_exp_drift, export_primal_drift)` are `0.0` on canonical boxes.
#[allow(clippy::too_many_arguments)]
#[inline]
fn psd_primal_ball_fast_certified(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    ws: &KktWorkspace,
    center: &[f64],
    r_eff: f64,
    cached_slack_err: Option<(f64, f64)>,
    high_export_risk: bool,
    non_canonical_box: bool,
    z_exp_drift: f64,
    export_primal_drift: f64,
) -> (bool, bool) {
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
    let has_dropped = prob.m_ineq + prob.raw.n_eq < prob.raw.m;
    let basic_inact_ok = sys.q_rows > 0
        && !high_export_risk
        && !sys.psd_inact_dropped_near_const
        && sys.psd_max_inact_u_norm.is_finite()
        && sys.psd_max_inact_raw_err.is_finite()
        && r_eff.is_finite()
        && sys.g_z_red.len() >= n_red
        && sys.f_z_red.len() >= n_red * p_eff
        && sys.g_lam.len() >= k
        && sys.f_lam.len() >= k * p_eff;
    let inact_red_ub = if basic_inact_ok {
        match cached_slack_err {
            Some((s_nom, max_err)) if s_nom.is_finite() && max_err.is_finite() => {
                // Exact row-separated upper bound over `B_2(center, r_eff)`:
                // `d_q(theta) <= ||u_q||_2 * max(0, r_eff - s_nom + pad_s) + raw_err_q`.
                let pad_s = 16.0 * ((p_eff + 2) as f64) * f64::EPSILON * (1.0 + r_eff);
                let overhang = (r_eff - s_nom + pad_s).max(0.0);
                let ub = overhang * sys.psd_max_inact_u_norm + sys.psd_max_inact_raw_err;
                if ub.is_finite() && ub <= 2e-10 {
                    ub
                } else {
                    f64::INFINITY
                }
            }
            _ => f64::INFINITY,
        }
    } else {
        f64::INFINITY
    };

    // Fast path when `k == 0 && raw.n_eq == 0 && !has_dropped && !non_canonical_box`:
    // zero active rows, zero equalities, zero dropped rows, exact coordinate identity.
    if k == 0
        && prob.raw.n_eq == 0
        && prob.rank_eq == 0
        && !has_dropped
        && !non_canonical_box
        && ws.pre.max_raw_b_shift_err == 0.0
        && ws.pre.max_raw_b_th_scale_err == 0.0
    {
        return (inact_red_ub <= 2e-10, true);
    }

    // If `inact_red_ub` already fails AND there are no dropped rows to inspect separately,
    // fail closed immediately (`dropped_primal_ok = !has_dropped`).
    if !(inact_red_ub <= 2e-10) && !has_dropped {
        return (false, true);
    }
    if !r_eff.is_finite()
        || sys.g_z_red.len() < n_red
        || sys.f_z_red.len() < n_red * p_eff
        || sys.g_lam.len() < k
        || sys.f_lam.len() < k * p_eff
    {
        return (false, false);
    }

    // Compute `z_c`, `z_c_abs`, `||z_c||_2`, and `||F_z_red||_F` in stack buffers (`O(n_red * p_eff)`).
    let mut zc_stack = [0.0f64; 64];
    let mut zc_heap = Vec::new();
    let z_c: &mut [f64] = if n_red <= 64 {
        &mut zc_stack[..n_red]
    } else {
        zc_heap.resize(n_red, 0.0);
        &mut zc_heap[..]
    };
    let mut zabs_stack = [0.0f64; 64];
    let mut zabs_heap = Vec::new();
    let z_c_abs: &mut [f64] = if n_red <= 64 {
        &mut zabs_stack[..n_red]
    } else {
        zabs_heap.resize(n_red, 0.0);
        &mut zabs_heap[..]
    };
    let need_z_l2 = has_dropped || prob.raw.n_eq > 0 || prob.rank_eq > 0;
    let mut fz_fro_sq = 0.0f64;
    for j in 0..n_red {
        let mut s = sys.g_z_red[j];
        let mut sa = s.abs();
        let f_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
        for t in 0..p_eff {
            let fv = f_row[t];
            let ct = center[t];
            s = fmadd(fv, ct, s);
            sa = fmadd(fv.abs(), ct.abs(), sa);
            if need_z_l2 {
                fz_fro_sq = fmadd(fv, fv, fz_fro_sq);
            }
        }
        if !s.is_finite() || !sa.is_finite() {
            return (false, false);
        }
        z_c[j] = s;
        z_c_abs[j] = sa;
    }
    let g_np2 = higham_gamma_kkt(n_red + p_eff + 6);
    let g_n4 = higham_gamma_kkt(n_red + 4);
    let z_ball_l2_ub = if need_z_l2 {
        let fz_fro = if fz_fro_sq.is_finite() {
            fz_fro_sq.sqrt()
        } else {
            overflow_safe_l2(&sys.f_z_red[..n_red * p_eff])
        };
        let z_c_l2 = overflow_safe_l2(z_c);
        let ub = (z_c_l2 + fz_fro * r_eff) * (1.0 + g_np2);
        if !ub.is_finite() || !fz_fro.is_finite() {
            return (false, false);
        }
        ub
    } else {
        0.0
    };
    let rad_fac = 1.0 + r_eff.max(0.0);

    // Certify any presolve-dropped original inequalities via fast startup Cauchy-Schwarz bounds,
    // falling back to exact per-row ball evaluation on the few dropped rows (`<= 32`, covers
    // both `n_eq == 0` and `n_eq > 0` Big-M / FBBT rows without scanning all `raw.m` rows).
    let dropped_primal_ok = if !has_dropped {
        true
    } else {
        let c_l2 = overflow_safe_l2(center);
        let th_l2_ub = c_l2 + r_eff;
        if !th_l2_ub.is_finite() {
            false
        } else if ws.pre.dropped_ineq_cs_valid
            && ws.pre.dropped_ineq_cs.iter().all(|&(a_l2, b_th_l2, b_lo)| {
                let ub = fmadd(a_l2, z_ball_l2_ub, fmadd(b_th_l2, th_l2_ub, -b_lo));
                ub.is_finite() && ub <= 2e-10
            })
        {
            true
        } else if prob.raw.n_eq == prob.rank_eq {
            with_psd_state(prob, &ws.pre, |pre, _| {
                if !pre.dropped_ineq_rows_valid {
                    return false;
                }
                let mut u_d_stack = [0.0f64; 32];
                let mut u_d_heap = Vec::new();
                let u_d: &mut [f64] = if p_eff <= 32 {
                    &mut u_d_stack[..p_eff]
                } else {
                    u_d_heap.resize(p_eff, 0.0);
                    &mut u_d_heap[..]
                };
                let mut ua_d_stack = [0.0f64; 32];
                let mut ua_d_heap = Vec::new();
                let ua_d: &mut [f64] = if p_eff <= 32 {
                    &mut ua_d_stack[..p_eff]
                } else {
                    ua_d_heap.resize(p_eff, 0.0);
                    &mut ua_d_heap[..]
                };
                for dr in &pre.dropped_ineq_rows {
                    let mut d_c = -dr.b_lo;
                    let mut abs_c = dr.b_lo.abs();
                    for t in 0..p_eff {
                        let ut = dr.u_th[t];
                        let ct = center[t];
                        d_c = fmadd(ut, ct, d_c);
                        abs_c = fmadd(ut.abs(), ct.abs(), abs_c);
                        u_d[t] = ut;
                        ua_d[t] = ut.abs();
                    }
                    for j in 0..n_red {
                        let aj = dr.a_red[j];
                        if aj == 0.0 {
                            continue;
                        }
                        let aja = aj.abs();
                        d_c = fmadd(aj, z_c[j], d_c);
                        abs_c = fmadd(aja, z_c_abs[j], abs_c);
                        let f_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
                        for t in 0..p_eff {
                            let fjt = f_row[t];
                            u_d[t] = fmadd(aj, fjt, u_d[t]);
                            ua_d[t] = fmadd(aja, fjt.abs(), ua_d[t]);
                        }
                    }
                    let mut u_sq = 0.0f64;
                    let mut ua_l1 = 0.0f64;
                    for t in 0..p_eff {
                        let ut = u_d[t];
                        u_sq = fmadd(ut, ut, u_sq);
                        ua_l1 += ua_d[t];
                    }
                    let u_l2 =
                        if u_sq.is_finite() && u_sq <= 1e280 && (u_sq == 0.0 || u_sq >= 1e-280) {
                            u_sq.sqrt()
                        } else {
                            overflow_safe_l2(u_d)
                        };
                    let exp_dr_drift = if non_canonical_box {
                        rad_fac * overflow_safe_l2(&dr.a_red) * z_exp_drift
                    } else {
                        0.0
                    };
                    let ub = d_c
                        + g_np2 * abs_c
                        + dr.a_red_err_l2 * z_ball_l2_ub
                        + dr.u_th_err_l2 * th_l2_ub
                        + exp_dr_drift
                        + (u_l2 + g_n4 * ua_l1) * r_eff;
                    if !ub.is_finite() || ub > 2e-10 {
                        return false;
                    }
                }
                true
            })
        } else {
            false
        }
    };
    if !dropped_primal_ok || !(inact_red_ub <= 2e-10) {
        return (false, dropped_primal_ok);
    }

    // Coordinate-reduction & equality-elimination drift bounds (`O(1)` from startup `ProblemKktPrecomp`).
    let (eq_ball_ub, ineq_coord_drift) = if prob.raw.n_eq == 0 && prob.rank_eq == 0 {
        let drift = if non_canonical_box {
            export_primal_drift
        } else {
            ws.pre.max_raw_b_shift_err + ws.pre.max_raw_b_th_scale_err * (p_eff as f64)
        };
        (0.0, drift)
    } else if prob.raw.n_eq == prob.rank_eq {
        let Some(eq) = ws.pre.eq.as_ref().filter(|eq| eq.valid) else {
            return (false, dropped_primal_ok);
        };
        let export_eq_drift = if non_canonical_box {
            rad_fac * eq.eq_a_row_l2_max * z_exp_drift
        } else {
            0.0
        };
        let export_ineq_drift = if non_canonical_box {
            rad_fac * eq.eq_orig_a_max_l2 * z_exp_drift
        } else {
            0.0
        };
        let eq_ub =
            eq.eq_prim_c_inf + eq.eq_prim_th_inf + eq.eq_null_inf * z_ball_l2_ub + export_eq_drift;
        let ineq_drift = eq.eq_ineq_b_drift_c
            + eq.eq_ineq_b_drift_th
            + eq.eq_ineq_a_drift * z_ball_l2_ub
            + export_ineq_drift;
        (eq_ub, ineq_drift)
    } else {
        return (false, dropped_primal_ok);
    };
    if !eq_ball_ub.is_finite()
        || !ineq_coord_drift.is_finite()
        || eq_ball_ub > 2e-10
        || (inact_red_ub + ineq_coord_drift) > 2e-10
    {
        return (false, dropped_primal_ok);
    }

    // Verify ALL `k` active constraints (including weakly active `lambda_r == 0` omitted from
    // `sys.a_rows`) over the entire Euclidean ball `B_2(center, r_eff)` with Higham 53-bit error
    // bounds (`O(k * n_red * p_eff)` contiguous row-major stack-only).
    if k == 0 {
        return (true, dropped_primal_ok);
    }
    let mut u_stack = [0.0f64; 32];
    let mut u_heap = Vec::new();
    let u_row: &mut [f64] = if p_eff <= 32 {
        &mut u_stack[..p_eff]
    } else {
        u_heap.resize(p_eff, 0.0);
        &mut u_heap[..]
    };
    let mut ua_stack = [0.0f64; 32];
    let mut ua_heap = Vec::new();
    let u_abs: &mut [f64] = if p_eff <= 32 {
        &mut ua_stack[..p_eff]
    } else {
        ua_heap.resize(p_eff, 0.0);
        &mut ua_heap[..]
    };
    for (r, &idx) in sys.active_ineq.iter().enumerate() {
        let a_row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let bth_row = &prob.b_th_ineq[idx * p_eff..(idx + 1) * p_eff];
        let mut rhs_i = prob.b_ineq[idx];
        let mut abs_c = rhs_i.abs();
        for t in 0..p_eff {
            let bt = bth_row[t];
            let ct = center[t];
            rhs_i = fmadd(bt, ct, rhs_i);
            abs_c = fmadd(bt.abs(), ct.abs(), abs_c);
            u_row[t] = -bt;
            u_abs[t] = bt.abs();
        }
        let mut d_c = -rhs_i;
        for j in 0..n_red {
            let aj = a_row[j];
            if aj == 0.0 {
                continue;
            }
            let aja = aj.abs();
            d_c = fmadd(aj, z_c[j], d_c);
            abs_c = fmadd(aja, z_c_abs[j], abs_c);
            let f_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
            for t in 0..p_eff {
                let fjt = f_row[t];
                u_row[t] = fmadd(aj, fjt, u_row[t]);
                u_abs[t] = fmadd(aja, fjt.abs(), u_abs[t]);
            }
        }
        let err_c = g_np2 * abs_c;
        let mut u_sq = 0.0f64;
        let mut err_u_l1 = 0.0f64;
        for t in 0..p_eff {
            let ut = u_row[t];
            u_sq = fmadd(ut, ut, u_sq);
            err_u_l1 += u_abs[t];
        }
        let u_l2 = if u_sq.is_finite() && u_sq <= 1e280 && (u_sq == 0.0 || u_sq >= 1e-280) {
            u_sq.sqrt()
        } else {
            overflow_safe_l2(u_row)
        };
        let u_ub = u_l2 + g_n4 * err_u_l1;
        let d_abs_ub = d_c.abs() + err_c + u_ub * r_eff + ineq_coord_drift;
        if !d_abs_ub.is_finite() || d_abs_ub > 2e-10 {
            return (false, dropped_primal_ok);
        }
        // Also bound active complementarity `|lam_r(theta) * d_r(theta)| <= 2e-10` (`s_p * s_d >= 1`).
        let fl_row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        let mut lam_c = sys.g_lam[r];
        let mut lam_c_abs = lam_c.abs();
        let mut fl_l1 = 0.0f64;
        for t in 0..p_eff {
            let fl = fl_row[t];
            let fla = fl.abs();
            lam_c = fmadd(fl, center[t], lam_c);
            lam_c_abs = fmadd(fla, center[t].abs(), lam_c_abs);
            fl_l1 += fla;
        }
        let lam_ub = lam_c.abs() + g_np2 * lam_c_abs + fl_l1 * (1.0 + g_np2) * r_eff;
        if !lam_ub.is_finite() || lam_ub * d_abs_ub > 2e-10 {
            return (false, dropped_primal_ok);
        }
    }
    (true, dropped_primal_ok)
}

/// Cold `O(n_red * p_eff)` upper bound on `(z_exp_drift, export_primal_drift, export_stat_rel)`
/// for non-canonical boxes (`0.0` on canonical boxes).
#[cold]
#[inline(never)]
fn psd_non_canonical_export_drifts(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    ws: &KktWorkspace,
    ctr_ratio: f64,
    r_eff: f64,
    s_min_p: f64,
    s_max_p: f64,
) -> (f64, f64, f64) {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    if !ctr_ratio.is_finite()
        || !r_eff.is_finite()
        || !(1e-6..=1e6).contains(&s_min_p)
        || !(1e-6..=1e6).contains(&s_max_p)
        || !(ws.pre.max_a_ineq_norm <= 1e100)
        || !(ws.pre.raw_h_inf <= 1e100)
        || sys.g_z_red.len() < n_red
        || sys.f_z_red.len() < n_red * p_eff
    {
        return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    }
    let fz_fro = overflow_safe_l2(&sys.f_z_red[..n_red * p_eff]);
    let g_z_l2 = overflow_safe_l2(&sys.g_z_red[..n_red]);
    let rad_fac = 1.0 + r_eff.max(0.0);
    let z_exp_drift = ((p_eff + 4) as f64)
        * f64::EPSILON
        * (g_z_l2 + (1.0 + ctr_ratio + r_eff.max(0.0)) * (p_eff as f64).sqrt() * fz_fro)
        + ((n_red.max(1) * p_eff.max(1)) as f64) * f64::MIN_POSITIVE * s_max_p;
    let export_primal_drift = rad_fac
        * (ws.pre.max_raw_b_shift_err
            + ws.pre.max_raw_b_th_scale_err * (p_eff as f64)
            + ws.pre.max_a_ineq_norm * z_exp_drift);
    let stat_num = rad_fac
        * (ws.pre.raw_h_inf * z_exp_drift
            + ws.pre.max_raw_f_shift_err
            + ws.pre.max_raw_f_th_scale_err * (p_eff as f64));
    let s_d_lb = 1.0 + ws.pre.raw_h_inf;
    let export_stat_rel = if stat_num.is_finite() && s_d_lb.is_finite() && s_d_lb > 0.0 {
        stat_num / s_d_lb
    } else {
        f64::INFINITY
    };
    if z_exp_drift.is_finite() && export_primal_drift.is_finite() && export_stat_rel.is_finite() {
        (z_exp_drift, export_primal_drift, export_stat_rel)
    } else {
        (f64::INFINITY, f64::INFINITY, f64::INFINITY)
    }
}

/// Ultra-cheap `O(k * p_eff)` dual non-negativity check over `B_2(center, r_ball)` without `sqrt`
/// or problem-matrix reads. Since `s_d_ball >= 1.0`, proving `lam_c - r_ball * ||f_lam[r]||_2 >= -1.5e-10`
/// (with a 53-bit cancellation guard on `lam_c`) rigorously certifies `ball_dual <= 1.5e-10 < 2e-10`.
/// Returns `false` on any borderline, cancelling, or out-of-range case to escalate safely.
#[inline]
pub(crate) fn psd_ball_dual_fast_ok(
    sys: &KktSystem,
    center: &[f64],
    r_ball: f64,
    p_eff: usize,
) -> bool {
    let k = sys.active_ineq.len();
    if k == 0 {
        return true;
    }
    if sys.g_lam.len() < k || sys.f_lam.len() < k * p_eff || !(0.0..=1.0 + 1e-12).contains(&r_ball)
    {
        return false;
    }
    let cancel_fac = ((p_eff + 2) as f64) * f64::EPSILON;
    let r2_safe = (1.0 + 1e-12) * (r_ball * r_ball);
    for r in 0..k {
        let mut lam_c = sys.g_lam[r];
        let mut lam_abs = lam_c.abs();
        let mut f_sq = 0.0f64;
        let row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        for t in 0..p_eff {
            let ft = row[t];
            let ct = center[t];
            lam_c = fmadd(ft, ct, lam_c);
            lam_abs = fmadd(ft.abs(), ct.abs(), lam_abs);
            f_sq = fmadd(ft, ft, f_sq);
        }
        if !lam_c.is_finite()
            || !lam_abs.is_finite()
            || !f_sq.is_finite()
            || cancel_fac * lam_abs > 1e-11
            || lam_c < -1.5e-10
            || f_sq > 1e280
        {
            return false;
        }
        let slack = lam_c + 1.5e-10;
        if slack > 1e140 {
            continue;
        }
        if slack * slack < r2_safe * f_sq {
            return false;
        }
    }
    true
}

/// Reduced-coordinate ball-wide + slope stationarity and dual non-negativity fallback screen
/// on `B_2(center, r_ball)` when the pole-bound fast pass is inconclusive. Returns
/// `(max_err, max_ball_stat)` and escalates to 106-bit original-space certification whenever
/// `max_err > 2e-10`, non-finite, or small active-row dual recovery risk triggers.
#[cold]
#[inline(never)]
fn psd_reduced_ball_stat_dual_fast(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_ball: f64,
    check_primal_all: bool,
    export_primal_drift: f64,
    export_stat_rel: f64,
) -> (f64, f64) {
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
    if sys.g_z_red.len() < n_red
        || sys.f_z_red.len() < n_red * p_eff
        || sys.g_lam.len() < k
        || sys.f_lam.len() < k * p_eff
    {
        return (f64::INFINITY, f64::INFINITY);
    }
    let is_lp = prob.class == ProblemClass::LinearProgram || prob.h_red.len() < n_red * n_red;

    let mut z_stack = [0.0f64; 64];
    let mut z_heap = Vec::new();
    let z_c: &mut [f64] = if n_red <= 64 {
        &mut z_stack[..n_red]
    } else {
        z_heap.resize(n_red, 0.0);
        &mut z_heap[..]
    };
    let mut lam_stack = [0.0f64; 64];
    let mut lam_heap = Vec::new();
    let lam_c: &mut [f64] = if k <= 64 {
        &mut lam_stack[..k]
    } else {
        lam_heap.resize(k, 0.0);
        &mut lam_heap[..]
    };
    let mut slope_stack = [0.0f64; 32];
    let mut slope_heap = Vec::new();
    let slope_row: &mut [f64] = if p_eff <= 32 {
        &mut slope_stack[..p_eff]
    } else {
        slope_heap.resize(p_eff, 0.0);
        &mut slope_heap[..]
    };

    for i in 0..n_red {
        let mut s = sys.g_z_red[i];
        let f_row = &sys.f_z_red[i * p_eff..(i + 1) * p_eff];
        for t in 0..p_eff {
            s = fmadd(f_row[t], center[t], s);
        }
        if !s.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        z_c[i] = s;
    }
    for r in 0..k {
        let (hi, lo) = eft_dot(&sys.f_lam[r * p_eff..(r + 1) * p_eff], center);
        let (s, e) = two_sum(sys.g_lam[r], hi);
        let val = s + (e + lo);
        if !val.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        lam_c[r] = val;
    }

    let mut h_inf = 0.0f64;
    if !is_lp {
        for i in 0..n_red {
            let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
            let mut rs = 0.0f64;
            for &v in h_row {
                rs += v.abs();
            }
            h_inf = h_inf.max(rs);
        }
    }
    let mut lin_inf = 0.0f64;
    let mut fth_s_inf = 0.0f64;
    for i in 0..n_red {
        let fth_row = &prob.f_th_red[i * p_eff..(i + 1) * p_eff];
        let mut lin_i = prob.f_red[i];
        let mut rs = 0.0f64;
        for t in 0..p_eff {
            let ft = fth_row[t];
            lin_i = fmadd(ft, center[t], lin_i);
            rs += ft.abs();
        }
        lin_inf = lin_inf.max(lin_i.abs());
        fth_s_inf = fth_s_inf.max(rs);
    }
    let s_d_ball = 1.0 + h_inf + lin_inf + r_ball * fth_s_inf;
    if !s_d_ball.is_finite() || !(s_d_ball > 0.0) {
        return (f64::INFINITY, f64::INFINITY);
    }

    let mut max_ball_stat = 0.0f64;
    let mut max_slope_rel = 0.0f64;
    for i in 0..n_red {
        let fth_row = &prob.f_th_red[i * p_eff..(i + 1) * p_eff];
        let mut e_c = prob.f_red[i];
        for t in 0..p_eff {
            e_c = fmadd(fth_row[t], center[t], e_c);
        }
        if !is_lp {
            let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
            for j in 0..n_red {
                e_c = fmadd(h_row[j], z_c[j], e_c);
            }
        }
        for (r, &idx) in sys.active_ineq.iter().enumerate() {
            e_c = fmadd(prob.a_ineq[idx * n_red + i], lam_c[r], e_c);
        }
        if !e_c.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        for t in 0..p_eff {
            let mut m_it = fth_row[t];
            if !is_lp {
                let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
                for j in 0..n_red {
                    m_it = fmadd(h_row[j], sys.f_z_red[j * p_eff + t], m_it);
                }
            }
            let mut e_it = m_it;
            let mut abs_at_f = 0.0f64;
            for (r, &idx) in sys.active_ineq.iter().enumerate() {
                let a_ri = prob.a_ineq[idx * n_red + i];
                let f_rt = sys.f_lam[r * p_eff + t];
                e_it = fmadd(a_ri, f_rt, e_it);
                abs_at_f = fmadd(a_ri.abs(), f_rt.abs(), abs_at_f);
            }
            let sc_it = s_d_ball + m_it.abs() + abs_at_f;
            if !e_it.is_finite() || !sc_it.is_finite() || !(sc_it > 0.0) {
                return (f64::INFINITY, f64::INFINITY);
            }
            let sr = e_it.abs() / sc_it;
            if sr > max_slope_rel {
                max_slope_rel = sr;
            }
            slope_row[t] = e_it;
        }
        let bs = (e_c.abs() + overflow_safe_l2(slope_row) * r_ball) / s_d_ball;
        if !bs.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if bs > max_ball_stat {
            max_ball_stat = bs;
        }
    }

    let g_np2 = higham_gamma_kkt(n_red + p_eff + 6);
    let mut lam_ub_stack = [0.0f64; 64];
    let mut lam_ub_heap = Vec::new();
    let lam_ub: &mut [f64] = if k <= 64 {
        &mut lam_ub_stack[..k]
    } else {
        lam_ub_heap.resize(k, 0.0);
        &mut lam_ub_heap[..]
    };
    let mut max_ball_dual = 0.0f64;
    for r in 0..k {
        let f_nrm = overflow_safe_l2(&sys.f_lam[r * p_eff..(r + 1) * p_eff]);
        let viol = -(lam_c[r] - f_nrm * r_ball);
        let lu = lam_c[r].abs() + f_nrm * (1.0 + g_np2) * r_ball;
        if !viol.is_finite() || !lu.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        lam_ub[r] = lu;
        if viol > 0.0 {
            let bd = viol / s_d_ball;
            if bd > max_ball_dual {
                max_ball_dual = bd;
            }
        }
    }

    let denom_fac = if export_primal_drift > 0.0 || export_stat_rel > 0.0 {
        1.0001
    } else {
        1.0
    };
    let stat_ub = (max_ball_stat + export_stat_rel) * denom_fac;
    let slope_ub = (max_slope_rel + export_stat_rel) * denom_fac;
    let dual_ub = max_ball_dual * denom_fac;

    if !check_primal_all {
        return (stat_ub.max(slope_ub).max(dual_ub), stat_ub);
    }

    let g_n4 = higham_gamma_kkt(n_red + 4);
    let mut zabs_stack = [0.0f64; 64];
    let mut zabs_heap = Vec::new();
    let z_c_abs: &mut [f64] = if n_red <= 64 {
        &mut zabs_stack[..n_red]
    } else {
        zabs_heap.resize(n_red, 0.0);
        &mut zabs_heap[..]
    };
    for j in 0..n_red {
        let mut sa = sys.g_z_red[j].abs();
        let f_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
        for t in 0..p_eff {
            sa = fmadd(f_row[t].abs(), center[t].abs(), sa);
        }
        z_c_abs[j] = sa;
    }
    let mut eu_stack = [0.0f64; 32];
    let mut eu_heap = Vec::new();
    let u_abs: &mut [f64] = if p_eff <= 32 {
        &mut eu_stack[..p_eff]
    } else {
        eu_heap.resize(p_eff, 0.0);
        &mut eu_heap[..]
    };
    let mut act_rank_stack = [-1i32; 128];
    let mut act_rank_heap = Vec::new();
    let act_rank: &mut [i32] = if prob.m_ineq <= 128 {
        &mut act_rank_stack[..prob.m_ineq]
    } else {
        act_rank_heap.resize(prob.m_ineq, -1);
        &mut act_rank_heap[..]
    };
    for (r, &idx) in sys.active_ineq.iter().enumerate() {
        if idx >= prob.m_ineq || act_rank[idx] >= 0 {
            return (f64::INFINITY, f64::INFINITY);
        }
        act_rank[idx] = r as i32;
    }
    let mut act_d_stack = [f64::INFINITY; 64];
    let mut act_d_heap = Vec::new();
    let act_d_abs_ub: &mut [f64] = if k <= 64 {
        &mut act_d_stack[..k]
    } else {
        act_d_heap.resize(k, f64::INFINITY);
        &mut act_d_heap[..]
    };
    let mut rhs_inf = 0.0f64;
    let mut max_ball_prim = 0.0f64;
    for idx in 0..prob.m_ineq {
        let a_row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let bth_row = &prob.b_th_ineq[idx * p_eff..(idx + 1) * p_eff];
        let mut rhs_i = prob.b_ineq[idx];
        let mut abs_c = rhs_i.abs();
        for t in 0..p_eff {
            let bt = bth_row[t];
            let ct = center[t];
            rhs_i = fmadd(bt, ct, rhs_i);
            abs_c = fmadd(bt.abs(), ct.abs(), abs_c);
            slope_row[t] = -bt;
            u_abs[t] = bt.abs();
        }
        rhs_inf = rhs_inf.max(rhs_i.abs());
        let mut d_c = -rhs_i;
        for j in 0..n_red {
            let aj = a_row[j];
            if aj == 0.0 {
                continue;
            }
            let aja = aj.abs();
            d_c = fmadd(aj, z_c[j], d_c);
            abs_c = fmadd(aja, z_c_abs[j], abs_c);
            let f_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
            for t in 0..p_eff {
                let fjt = f_row[t];
                slope_row[t] = fmadd(aj, fjt, slope_row[t]);
                u_abs[t] = fmadd(aja, fjt.abs(), u_abs[t]);
            }
        }
        let mut u_sq = 0.0f64;
        let mut err_u_l1 = 0.0f64;
        for t in 0..p_eff {
            let ut = slope_row[t];
            u_sq = fmadd(ut, ut, u_sq);
            err_u_l1 += u_abs[t];
        }
        let u_l2 = if u_sq.is_finite() && u_sq <= 1e280 && (u_sq == 0.0 || u_sq >= 1e-280) {
            u_sq.sqrt()
        } else {
            overflow_safe_l2(slope_row)
        };
        let rad_term = (u_l2 + g_n4 * err_u_l1) * r_ball + export_primal_drift;
        let err_c = g_np2 * abs_c;
        let viol = d_c + err_c + rad_term;
        if !viol.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if viol > 0.0 {
            max_ball_prim = max_ball_prim.max(viol);
        }
        let r_i32 = act_rank[idx];
        if r_i32 >= 0 {
            act_d_abs_ub[r_i32 as usize] = d_c.abs() + err_c + rad_term;
        }
    }
    let s_p_c = 1.0 + rhs_inf;
    let ball_primal = if s_p_c.is_finite() && s_p_c > 0.0 {
        (max_ball_prim / s_p_c) * denom_fac
    } else {
        f64::INFINITY
    };
    let mut max_ball_comp = 0.0f64;
    let s_pd = s_p_c * s_d_ball;
    if k > 0 && (!s_pd.is_finite() || !(s_pd > 0.0)) {
        return (f64::INFINITY, f64::INFINITY);
    }
    for r in 0..k {
        let comp = (lam_ub[r] * act_d_abs_ub[r] / s_pd) * denom_fac;
        if !comp.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if comp > max_ball_comp {
            max_ball_comp = comp;
        }
    }
    (
        stat_ub
            .max(slope_ub)
            .max(dual_ub)
            .max(ball_primal)
            .max(max_ball_comp),
        stat_ub,
    )
}

#[derive(Copy, Clone, Debug)]
struct PsdBallCert {
    ball_primal: f64,
    ball_dual: f64,
    ball_stat: f64,
    slope_rel: f64,
    ball_comp: f64,
    max_safe_dual_r: f64,
}

impl PsdBallCert {
    #[inline]
    fn inf() -> Self {
        Self {
            ball_primal: f64::INFINITY,
            ball_dual: f64::INFINITY,
            ball_stat: f64::INFINITY,
            slope_rel: f64::INFINITY,
            ball_comp: f64::INFINITY,
            max_safe_dual_r: 0.0,
        }
    }

    #[inline]
    fn max_err(self) -> f64 {
        if !self.ball_primal.is_finite()
            || !self.ball_dual.is_finite()
            || !self.ball_stat.is_finite()
            || !self.slope_rel.is_finite()
            || !self.ball_comp.is_finite()
        {
            f64::INFINITY
        } else {
            self.ball_primal
                .max(self.ball_dual)
                .max(self.ball_stat)
                .max(self.slope_rel)
                .max(self.ball_comp)
        }
    }
}

/// Cold-path exact 106-bit EFT original-coordinate ball-wide primal, dual, stationarity, slope,
/// and complementarity verifier over the exported quantized center `th_orig = theta_norm_to_orig(center)`
/// matching `empqp-verify` Stage 3.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn check_psd_orig_ball_stat_exact(
    eq_qr: &Option<(PivotedQr, Vec<f64>)>,
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    f_orig: &[f64],
    g_orig: &[f64],
    center: &[f64],
    r_ball: f64,
) -> PsdBallCert {
    let raw = prob.raw;
    let (n, m, p_orig, p_eff, k) = (
        prob.n_orig,
        raw.m,
        prob.p_orig,
        prob.p_eff,
        sys.active_ineq.len(),
    );
    let k_eq = eq_qr.as_ref().map_or(0, |(_, cn)| cn.len());

    let mut th_orig = vec![0.0f64; p_orig];
    prob.theta_norm_to_orig(center, &mut th_orig);
    // Exact round-tripped normalized center matching exported `cheb_center_orig`.
    let mut c_rt = vec![0.0f64; p_eff];
    for (fj, &oj) in prob.free_param_indices.iter().enumerate() {
        let sc = prob.theta_scale[oj];
        c_rt[fj] = if sc != 0.0 && sc.is_finite() {
            (th_orig[oj] - prob.theta_center[oj]) / sc
        } else {
            center[fj]
        };
    }

    let mut z_c = vec![0.0f64; n];
    for i in 0..n {
        let (hi, lo) = eft_dot(&f_orig[i * p_orig..(i + 1) * p_orig], &th_orig);
        let (s, e) = two_sum(g_orig[i], hi);
        z_c[i] = s + (e + lo);
        if !z_c[i].is_finite() {
            return PsdBallCert::inf();
        }
    }
    let mut lam_c = vec![0.0f64; k];
    let mut lam_c_unq = vec![0.0f64; k];
    for r in 0..k {
        let row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        let (hi, lo) = eft_dot(row, &c_rt);
        let (s, e) = two_sum(sys.g_lam[r], hi);
        lam_c[r] = s + (e + lo);
        let (hi0, lo0) = eft_dot(row, center);
        let (s0, e0) = two_sum(sys.g_lam[r], hi0);
        lam_c_unq[r] = s0 + (e0 + lo0);
        if !lam_c[r].is_finite() || !lam_c_unq[r].is_finite() {
            return PsdBallCert::inf();
        }
    }

    // 1) Exact 106-bit original-space primal feasibility over `B_2(th_orig, r_ball)`.
    let mut is_eq = vec![false; m];
    for &eq_u32 in raw.eq {
        let idx = eq_u32 as usize;
        if idx < m {
            is_eq[idx] = true;
        }
    }
    let mut d_center = vec![0.0f64; m];
    let mut u_norms = vec![0.0f64; m];
    let mut f_col = vec![0.0f64; n];
    let mut u_row = vec![0.0f64; p_eff];
    let mut rhs_inf = 0.0f64;
    for i in 0..m {
        let a_row = &raw.a[i * n..(i + 1) * n];
        let bth_row = &raw.b_th[i * p_orig..(i + 1) * p_orig];
        let (bt_hi, bt_lo) = eft_dot(bth_row, &th_orig);
        let (r_hi, r_lo) = two_sum(raw.b[i], bt_hi);
        let rhs_i = r_hi + (r_lo + bt_lo);
        rhs_inf = rhs_inf.max(rhs_i.abs());
        let (az_hi, az_lo) = eft_dot(a_row, &z_c);
        let (s1, e1) = two_sum(az_hi, -r_hi);
        let d_i = s1 + (e1 + az_lo - r_lo - bt_lo);
        if !d_i.is_finite() {
            return PsdBallCert::inf();
        }
        d_center[i] = d_i;

        for t in 0..p_eff {
            let oj = prob.free_param_indices[t];
            let s_j = prob.theta_scale[oj];
            if s_j == 0.0 {
                u_row[t] = 0.0;
                continue;
            }
            for j in 0..n {
                f_col[j] = f_orig[j * p_orig + oj];
            }
            let (af_hi, af_lo) = eft_dot(a_row, &f_col);
            let (us, ue) = two_sum(af_hi, -bth_row[oj]);
            let u_it = (us + (ue + af_lo)) * s_j;
            if !u_it.is_finite() {
                return PsdBallCert::inf();
            }
            u_row[t] = u_it;
        }
        u_norms[i] = overflow_safe_l2(&u_row);
        if !u_norms[i].is_finite() {
            return PsdBallCert::inf();
        }
    }
    let s_p_c = 1.0 + rhs_inf;
    if !s_p_c.is_finite() || !(s_p_c > 0.0) {
        return PsdBallCert::inf();
    }
    let (mut max_ball_eq, mut max_ball_ineq) = (0.0f64, 0.0f64);
    for i in 0..m {
        if is_eq[i] {
            max_ball_eq = max_ball_eq.max(d_center[i].abs() + u_norms[i] * r_ball);
        } else {
            max_ball_ineq = max_ball_ineq.max((d_center[i] + u_norms[i] * r_ball).max(0.0));
        }
    }
    let ball_primal = (max_ball_eq / s_p_c).max(max_ball_ineq / s_p_c);

    let mut h_row = vec![0.0f64; n];
    let mut g_c_hi = vec![0.0f64; n];
    let mut g_c_lo = vec![0.0f64; n];
    let mut m_norm = vec![0.0f64; n * p_eff];
    let mut h_inf = 0.0f64;
    let mut lin_inf = 0.0f64;
    let mut fth_s_inf = 0.0f64;

    for i in 0..n {
        let mut h_rs = 0.0f64;
        for j in 0..n {
            let v = raw.h_sym(i, j);
            h_row[j] = v;
            h_rs += v.abs();
        }
        h_inf = h_inf.max(h_rs);

        let fth_i = &raw.f_th[i * p_orig..(i + 1) * p_orig];
        let (ft_hi, ft_lo) = eft_dot(fth_i, &th_orig);
        let (c_hi, c_lo) = two_sum(raw.f[i], ft_hi);
        let c_i = c_hi + (c_lo + ft_lo);
        lin_inf = lin_inf.max(c_i.abs());
        let mut fs_rs = 0.0f64;
        for &oj in &prob.free_param_indices {
            fs_rs += (fth_i[oj] * prob.theta_scale[oj]).abs();
        }
        fth_s_inf = fth_s_inf.max(fs_rs);

        let (hz_hi, hz_lo) = if h_rs > 0.0 {
            eft_dot(&h_row, &z_c)
        } else {
            (0.0, 0.0)
        };
        let (s1, e1) = two_sum(c_hi, hz_hi);
        let (g_hi, g_lo) = two_sum(s1, c_lo + ft_lo + e1 + hz_lo);
        g_c_hi[i] = g_hi;
        g_c_lo[i] = g_lo;

        for t in 0..p_eff {
            let oj = prob.free_param_indices[t];
            let s_j = prob.theta_scale[oj];
            if s_j == 0.0 {
                continue;
            }
            let m_ij = if h_rs > 0.0 {
                for j in 0..n {
                    f_col[j] = f_orig[j * p_orig + oj];
                }
                let (hf_hi, hf_lo) = eft_dot(&h_row, &f_col);
                let (ms, me) = two_sum(fth_i[oj], hf_hi);
                (ms + (me + hf_lo)) * s_j
            } else {
                fth_i[oj] * s_j
            };
            if !m_ij.is_finite() {
                return PsdBallCert::inf();
            }
            m_norm[i * p_eff + t] = m_ij;
        }
    }

    let s_d_c = 1.0 + h_inf + lin_inf;
    let s_d_ball = s_d_c + r_ball * fth_s_inf;
    if !s_d_ball.is_finite() || !(s_d_ball > 0.0) {
        return PsdBallCert::inf();
    }

    // Solve equality multipliers `(nu_c, f_nu)` via precomputed `eq_qr` + 1-step EFT-IR when `k_eq > 0`.
    let mut nu_c = vec![0.0f64; k_eq];
    let mut f_nu = vec![0.0f64; k_eq * p_eff];
    if let Some((ref qr, ref col_norms)) = *eq_qr {
        let mut rhs = vec![0.0f64; n];
        let mut qtb = vec![0.0f64; n];
        let mut x_tilde = vec![0.0f64; k_eq];
        let mut dx_tilde = vec![0.0f64; k_eq];

        // Center equality multipliers `nu_c`.
        for i in 0..n {
            let (mut s_hi, mut s_lo) = (g_c_hi[i], g_c_lo[i]);
            for (r, &ii) in sys.active_ineq.iter().enumerate() {
                let orig_r = prob.ineq_orig_indices[ii];
                let (p, e) = two_prod(raw.a[orig_r * n + i], lam_c[r]);
                let (sn, q) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += q + e;
            }
            rhs[i] = -(s_hi + s_lo);
        }
        if qr_solve_ls_into(qr, &rhs, &mut x_tilde, &mut qtb).is_err() {
            return PsdBallCert::inf();
        }
        for q in 0..k_eq {
            nu_c[q] = if col_norms[q] > 0.0 {
                x_tilde[q] / col_norms[q]
            } else {
                0.0
            };
        }
        // 1-step EFT-IR on `nu_c`.
        for i in 0..n {
            let (mut s_hi, mut s_lo) = (g_c_hi[i], g_c_lo[i]);
            for (r, &ii) in sys.active_ineq.iter().enumerate() {
                let orig_r = prob.ineq_orig_indices[ii];
                let (p, e) = two_prod(raw.a[orig_r * n + i], lam_c[r]);
                let (sn, q) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += q + e;
            }
            for (q, &eq_u32) in raw.eq.iter().enumerate().take(k_eq) {
                let (p, e) = two_prod(raw.a[(eq_u32 as usize) * n + i], nu_c[q]);
                let (sn, qq) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += qq + e;
            }
            rhs[i] = -(s_hi + s_lo);
        }
        if qr_solve_ls_into(qr, &rhs, &mut dx_tilde, &mut qtb).is_err() {
            return PsdBallCert::inf();
        }
        for q in 0..k_eq {
            if col_norms[q] > 0.0 && dx_tilde[q].is_finite() {
                nu_c[q] += dx_tilde[q] / col_norms[q];
            }
            if !nu_c[q].is_finite() {
                return PsdBallCert::inf();
            }
        }

        // Slope equality multipliers `f_nu[:, t]`.
        for t in 0..p_eff {
            for i in 0..n {
                let (mut s_hi, mut s_lo) = (m_norm[i * p_eff + t], 0.0f64);
                for (r, &ii) in sys.active_ineq.iter().enumerate() {
                    let orig_r = prob.ineq_orig_indices[ii];
                    let (p, e) = two_prod(raw.a[orig_r * n + i], sys.f_lam[r * p_eff + t]);
                    let (sn, q) = two_sum(s_hi, p);
                    s_hi = sn;
                    s_lo += q + e;
                }
                rhs[i] = -(s_hi + s_lo);
            }
            if qr_solve_ls_into(qr, &rhs, &mut x_tilde, &mut qtb).is_err() {
                return PsdBallCert::inf();
            }
            for q in 0..k_eq {
                f_nu[q * p_eff + t] = if col_norms[q] > 0.0 {
                    x_tilde[q] / col_norms[q]
                } else {
                    0.0
                };
            }
            for i in 0..n {
                let (mut s_hi, mut s_lo) = (m_norm[i * p_eff + t], 0.0f64);
                for (r, &ii) in sys.active_ineq.iter().enumerate() {
                    let orig_r = prob.ineq_orig_indices[ii];
                    let (p, e) = two_prod(raw.a[orig_r * n + i], sys.f_lam[r * p_eff + t]);
                    let (sn, q) = two_sum(s_hi, p);
                    s_hi = sn;
                    s_lo += q + e;
                }
                for (q, &eq_u32) in raw.eq.iter().enumerate().take(k_eq) {
                    let (p, e) = two_prod(raw.a[(eq_u32 as usize) * n + i], f_nu[q * p_eff + t]);
                    let (sn, qq) = two_sum(s_hi, p);
                    s_hi = sn;
                    s_lo += qq + e;
                }
                rhs[i] = -(s_hi + s_lo);
            }
            if qr_solve_ls_into(qr, &rhs, &mut dx_tilde, &mut qtb).is_err() {
                return PsdBallCert::inf();
            }
            for q in 0..k_eq {
                if col_norms[q] > 0.0 && dx_tilde[q].is_finite() {
                    f_nu[q * p_eff + t] += dx_tilde[q] / col_norms[q];
                }
                if !f_nu[q * p_eff + t].is_finite() {
                    return PsdBallCert::inf();
                }
            }
        }
    }

    let mut max_ball_stat = 0.0f64;
    let mut max_slope_rel = 0.0f64;
    let mut slope_row = vec![0.0f64; p_eff];
    for i in 0..n {
        let (mut ec_hi, mut ec_lo) = (g_c_hi[i], g_c_lo[i]);
        for (r, &ii) in sys.active_ineq.iter().enumerate() {
            let orig_r = prob.ineq_orig_indices[ii];
            let (p, e) = two_prod(raw.a[orig_r * n + i], lam_c[r]);
            let (sn, q) = two_sum(ec_hi, p);
            ec_hi = sn;
            ec_lo += q + e;
        }
        for (q, &eq_u32) in raw.eq.iter().enumerate().take(k_eq) {
            let (p, e) = two_prod(raw.a[(eq_u32 as usize) * n + i], nu_c[q]);
            let (sn, qq) = two_sum(ec_hi, p);
            ec_hi = sn;
            ec_lo += qq + e;
        }
        let e_c = ec_hi + ec_lo;
        if !e_c.is_finite() {
            return PsdBallCert::inf();
        }
        for t in 0..p_eff {
            let m_it = m_norm[i * p_eff + t];
            let (mut s_hi, mut s_lo) = (m_it, 0.0f64);
            let mut abs_at_f = 0.0f64;
            for (r, &ii) in sys.active_ineq.iter().enumerate() {
                let orig_r = prob.ineq_orig_indices[ii];
                let a_ri = raw.a[orig_r * n + i];
                let f_rt = sys.f_lam[r * p_eff + t];
                let (p, e) = two_prod(a_ri, f_rt);
                let (sn, q) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += q + e;
                abs_at_f = fmadd(a_ri.abs(), f_rt.abs(), abs_at_f);
            }
            for (q, &eq_u32) in raw.eq.iter().enumerate().take(k_eq) {
                let a_qi = raw.a[(eq_u32 as usize) * n + i];
                let f_qt = f_nu[q * p_eff + t];
                let (p, e) = two_prod(a_qi, f_qt);
                let (sn, qq) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += qq + e;
                abs_at_f = fmadd(a_qi.abs(), f_qt.abs(), abs_at_f);
            }
            let e_it = s_hi + s_lo;
            let sc_it = s_d_ball + m_it.abs() + abs_at_f;
            if !e_it.is_finite() || !sc_it.is_finite() || !(sc_it > 0.0) {
                return PsdBallCert::inf();
            }
            max_slope_rel = max_slope_rel.max(e_it.abs() / sc_it);
            slope_row[t] = e_it;
        }
        let bs = (e_c.abs() + overflow_safe_l2(&slope_row) * r_ball) / s_d_ball;
        if !bs.is_finite() {
            return PsdBallCert::inf();
        }
        max_ball_stat = max_ball_stat.max(bs);
    }

    let mut max_ball_dual = 0.0f64;
    let mut max_ball_comp = 0.0f64;
    let mut direct_safe_dual_r = f64::INFINITY;
    let mut min_a_act_norm = f64::INFINITY;
    for (r, &ii) in sys.active_ineq.iter().enumerate() {
        let orig_r = prob.ineq_orig_indices[ii];
        min_a_act_norm = min_a_act_norm.min(overflow_safe_l2(&raw.a[orig_r * n..(orig_r + 1) * n]));
        let f_nrm = overflow_safe_l2(&sys.f_lam[r * p_eff..(r + 1) * p_eff]);
        let lam_min_c = lam_c[r].min(lam_c_unq[r]);
        if f_nrm > 0.0 && f_nrm.is_finite() {
            direct_safe_dual_r = direct_safe_dual_r.min((lam_min_c / f_nrm).max(0.0));
        } else if lam_min_c < 0.0 {
            direct_safe_dual_r = 0.0;
        }
        let viol = -(lam_min_c - f_nrm * r_ball);
        if !viol.is_finite() {
            return PsdBallCert::inf();
        }
        if viol > 0.0 {
            max_ball_dual = max_ball_dual.max(viol / s_d_ball);
        }
        let lam_ub = lam_c[r].abs() + f_nrm * r_ball;
        let comp = lam_ub * (d_center[orig_r].abs() + u_norms[orig_r] * r_ball);
        if !comp.is_finite() {
            return PsdBallCert::inf();
        }
        max_ball_comp = max_ball_comp.max(comp / (s_p_c * s_d_ball));
    }
    for (q, &eq_u32) in raw.eq.iter().enumerate().take(k_eq) {
        let orig_r = eq_u32 as usize;
        let f_nrm = overflow_safe_l2(&f_nu[q * p_eff..(q + 1) * p_eff]);
        let lam_ub = nu_c[q].abs() + f_nrm * r_ball;
        let comp = lam_ub * (d_center[orig_r].abs() + u_norms[orig_r] * r_ball);
        if !comp.is_finite() {
            return PsdBallCert::inf();
        }
        max_ball_comp = max_ball_comp.max(comp / (s_p_c * s_d_ball));
    }
    let direct = PsdBallCert {
        ball_primal,
        ball_dual: max_ball_dual,
        ball_stat: max_ball_stat,
        slope_rel: max_slope_rel,
        ball_comp: max_ball_comp,
        max_safe_dual_r: direct_safe_dual_r,
    };
    let small_row_dual_risk = k > 0
        && (!min_a_act_norm.is_finite()
            || !(min_a_act_norm > 0.0)
            || direct.ball_stat > 1e-11 * min_a_act_norm.min(1.0));
    if (direct.max_err() <= 1e-9 && !small_row_dual_risk) || ball_primal > 1e-9 || (k + k_eq) == 0 {
        return direct;
    }

    // Cold-path exact column-equilibrated QR + 2-step 106-bit EFT-IR affine dual recovery on
    // `[A_act; A_eq]^T` (matches `empqp-verify` Stage 3 `EquilibratedAtSolver`). Separates
    // harmless `O(eps * ||F_lam||)` rounding in unrefined `sys.f_lam` from genuine primal-law
    // stationarity defects (where no valid affine dual law exists on `B_2(center, r_ball)`).
    let k_tot = k + k_eq;
    let mut rows = Vec::with_capacity(k_tot);
    for &ii in &sys.active_ineq {
        rows.push(prob.ineq_orig_indices[ii]);
    }
    for &eq_u32 in raw.eq.iter().take(k_eq) {
        rows.push(eq_u32 as usize);
    }
    let mut col_norms = vec![0.0f64; k_tot];
    let mut a_t = vec![0.0f64; n * k_tot];
    for (c, &orig_r) in rows.iter().enumerate() {
        let a_row = &raw.a[orig_r * n..(orig_r + 1) * n];
        let nrm = overflow_safe_l2(a_row);
        if !nrm.is_finite() || !(nrm > 0.0) {
            return direct;
        }
        col_norms[c] = nrm;
        let inv = 1.0 / nrm;
        for i in 0..n {
            a_t[i * k_tot + c] = if inv.is_finite() {
                a_row[i] * inv
            } else {
                a_row[i] / nrm
            };
        }
    }
    let qr = pivoted_qr(&a_t, n, k_tot, 1e-13);
    let (rank, _) = qr_rank_and_rcond(&qr);
    if rank < k_tot {
        return direct;
    }

    let mut rhs = vec![0.0f64; n];
    let mut qtb = vec![0.0f64; n];
    let mut x_tilde = vec![0.0f64; k_tot];
    let mut dx_tilde = vec![0.0f64; k_tot];

    // Recover center multipliers `lam_rec_c` with 2-step 106-bit EFT-IR.
    for i in 0..n {
        rhs[i] = -(g_c_hi[i] + g_c_lo[i]);
    }
    if qr_solve_ls_into(&qr, &rhs, &mut x_tilde, &mut qtb).is_err() {
        return direct;
    }
    let mut lam_rec_c = vec![0.0f64; k_tot];
    for c in 0..k_tot {
        lam_rec_c[c] = x_tilde[c] / col_norms[c];
        if !lam_rec_c[c].is_finite() {
            return direct;
        }
    }
    for _ in 0..2 {
        for i in 0..n {
            let (mut s_hi, mut s_lo) = (g_c_hi[i], g_c_lo[i]);
            for (c, &orig_r) in rows.iter().enumerate() {
                let (p, e) = two_prod(raw.a[orig_r * n + i], lam_rec_c[c]);
                let (sn, q) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += q + e;
            }
            rhs[i] = -(s_hi + s_lo);
        }
        if qr_solve_ls_into(&qr, &rhs, &mut dx_tilde, &mut qtb).is_err() {
            break;
        }
        for c in 0..k_tot {
            let dv = dx_tilde[c] / col_norms[c];
            if dv.is_finite() {
                lam_rec_c[c] += dv;
            }
        }
    }

    // Recover affine slope multipliers `f_rec` (`k_tot x p_eff`) with 2-step 106-bit EFT-IR.
    let mut f_rec = vec![0.0f64; k_tot * p_eff];
    for t in 0..p_eff {
        for i in 0..n {
            rhs[i] = -m_norm[i * p_eff + t];
        }
        if qr_solve_ls_into(&qr, &rhs, &mut x_tilde, &mut qtb).is_err() {
            return direct;
        }
        for c in 0..k_tot {
            let v = x_tilde[c] / col_norms[c];
            if !v.is_finite() {
                return direct;
            }
            f_rec[c * p_eff + t] = v;
        }
        for _ in 0..2 {
            for i in 0..n {
                let (mut s_hi, mut s_lo) = (m_norm[i * p_eff + t], 0.0f64);
                for (c, &orig_r) in rows.iter().enumerate() {
                    let (p, e) = two_prod(raw.a[orig_r * n + i], f_rec[c * p_eff + t]);
                    let (sn, q) = two_sum(s_hi, p);
                    s_hi = sn;
                    s_lo += q + e;
                }
                rhs[i] = -(s_hi + s_lo);
            }
            if qr_solve_ls_into(&qr, &rhs, &mut dx_tilde, &mut qtb).is_err() {
                break;
            }
            for c in 0..k_tot {
                let dv = dx_tilde[c] / col_norms[c];
                if dv.is_finite() {
                    f_rec[c * p_eff + t] += dv;
                }
            }
        }
    }

    let mut rec_ball_stat = 0.0f64;
    let mut rec_slope_rel = 0.0f64;
    for i in 0..n {
        let (mut ec_hi, mut ec_lo) = (g_c_hi[i], g_c_lo[i]);
        for (c, &orig_r) in rows.iter().enumerate() {
            let (p, e) = two_prod(raw.a[orig_r * n + i], lam_rec_c[c]);
            let (sn, q) = two_sum(ec_hi, p);
            ec_hi = sn;
            ec_lo += q + e;
        }
        let e_c = ec_hi + ec_lo;
        if !e_c.is_finite() {
            return direct;
        }
        for t in 0..p_eff {
            let m_it = m_norm[i * p_eff + t];
            let (mut s_hi, mut s_lo) = (m_it, 0.0f64);
            let mut abs_at_f = 0.0f64;
            for (c, &orig_r) in rows.iter().enumerate() {
                let a_ci = raw.a[orig_r * n + i];
                let f_ct = f_rec[c * p_eff + t];
                let (p, e) = two_prod(a_ci, f_ct);
                let (sn, q) = two_sum(s_hi, p);
                s_hi = sn;
                s_lo += q + e;
                abs_at_f = fmadd(a_ci.abs(), f_ct.abs(), abs_at_f);
            }
            let e_it = s_hi + s_lo;
            let sc_it = s_d_ball + m_it.abs() + abs_at_f;
            if !e_it.is_finite() || !sc_it.is_finite() || !(sc_it > 0.0) {
                return direct;
            }
            rec_slope_rel = rec_slope_rel.max(e_it.abs() / sc_it);
            slope_row[t] = e_it;
        }
        let bs = (e_c.abs() + overflow_safe_l2(&slope_row) * r_ball) / s_d_ball;
        if !bs.is_finite() {
            return direct;
        }
        rec_ball_stat = rec_ball_stat.max(bs);
    }

    let mut rec_ball_dual = 0.0f64;
    let mut rec_ball_comp = 0.0f64;
    let mut rec_safe_dual_r = f64::INFINITY;
    for c in 0..k_tot {
        let orig_r = rows[c];
        let f_nrm = overflow_safe_l2(&f_rec[c * p_eff..(c + 1) * p_eff]);
        if c < k {
            if f_nrm > 0.0 && f_nrm.is_finite() {
                rec_safe_dual_r = rec_safe_dual_r.min((lam_rec_c[c] / f_nrm).max(0.0));
            } else if lam_rec_c[c] < 0.0 {
                rec_safe_dual_r = 0.0;
            }
            let viol = -(lam_rec_c[c] - f_nrm * r_ball);
            if !viol.is_finite() {
                return direct;
            }
            if viol > 0.0 {
                rec_ball_dual = rec_ball_dual.max(viol / s_d_ball);
            }
        }
        let lam_ub = lam_rec_c[c].abs() + f_nrm * r_ball;
        let comp = lam_ub * (d_center[orig_r].abs() + u_norms[orig_r] * r_ball);
        if !comp.is_finite() {
            return direct;
        }
        rec_ball_comp = rec_ball_comp.max(comp / (s_p_c * s_d_ball));
    }
    let recovered = PsdBallCert {
        ball_primal,
        ball_dual: rec_ball_dual,
        ball_stat: rec_ball_stat,
        slope_rel: rec_slope_rel,
        ball_comp: rec_ball_comp,
        max_safe_dual_r: rec_safe_dual_r,
    };
    // When `direct` passed <= 1e-9 yet small active-row norms allow primal-reconstructed duals
    // (`recovered`, matching external zero-trust verification without stored duals) to dip
    // negative on the ball, surface the tighter dual violation and safe radius bound.
    if direct.max_err() <= 1e-9 {
        if recovered.ball_stat <= 1e-9
            && recovered.slope_rel <= 1e-9
            && (recovered.ball_dual > 1e-9 || recovered.ball_comp > 1e-9)
        {
            return PsdBallCert {
                ball_dual: direct.ball_dual.max(recovered.ball_dual),
                ball_comp: direct.ball_comp.max(recovered.ball_comp),
                max_safe_dual_r: direct.max_safe_dual_r.min(recovered.max_safe_dual_r),
                ..direct
            };
        }
        return direct;
    }
    if recovered.max_err() < direct.max_err() {
        PsdBallCert {
            max_safe_dual_r: direct.max_safe_dual_r.min(recovered.max_safe_dual_r),
            ..recovered
        }
    } else {
        PsdBallCert {
            max_safe_dual_r: direct.max_safe_dual_r.min(recovered.max_safe_dual_r),
            ..direct
        }
    }
}

/// Extract the `w`-canonical two-phase active set `A_+^* U A_0^*` from `online_ws`.
/// For multiscale PSD-QPs where `OnlineSolver`'s `H + eps I` regularization biases `N_H`, runs
/// exact unregularized Primal Feasible Active-Set PSD-QP from `online_ws.z` first.
pub(crate) fn extract_canonical_psd_keys_from_online(
    prob: &NormalizedProblem<'_>,
    orig_to_ineq: &[usize],
    online_ws: &OnlineWorkspace,
    ws: &KktWorkspace,
    theta_norm_opt: Option<&[f64]>,
) -> Vec<ActiveSetKey> {
    let (n_orig, n_red, m_orig, m_ineq) = (prob.n_orig, prob.n_red, prob.raw.m, prob.m_ineq);
    if n_red == 0
        || m_ineq == 0
        || online_ws.z.len() != n_orig
        || online_ws.lambda.len() != m_orig
        || online_ws.rhs_th.len() != m_orig
        || online_ws.g_th.len() != n_orig
        || !online_ws.z.iter().all(|v| v.is_finite())
        || !online_ws.lambda.iter().all(|v| v.is_finite())
    {
        return Vec::new();
    }

    let mut hz_plus_g = vec![0.0f64; n_orig];
    let mut h_row_buf = vec![0.0f64; n_orig];
    for i in 0..n_orig {
        for j in 0..n_orig {
            h_row_buf[j] = prob.raw.h_sym(i, j);
        }
        let (hi, lo) = eft_dot(&h_row_buf, &online_ws.z);
        let (shi, slo) = two_sum(hi, online_ws.g_th[i]);
        hz_plus_g[i] = shi + (slo + lo);
    }
    let mut z_red = vec![0.0f64; n_red];
    let mut c_red = vec![0.0f64; n_red];
    if prob.rank_eq == 0 {
        z_red.copy_from_slice(&online_ws.z[..n_red]);
        c_red.copy_from_slice(&hz_plus_g[..n_red]);
    } else {
        mat_t_mul(&prob.nullspace_z, n_orig, n_red, &online_ws.z, &mut z_red);
        mat_t_mul(&prob.nullspace_z, n_orig, n_red, &hz_plus_g, &mut c_red);
    }

    let z_orig_inf = online_ws.z.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
    let mut sl_0 = vec![0.0f64; m_ineq];
    let mut tight_ineq: Vec<usize> = Vec::new();
    for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
        let a_row = &prob.raw.a[orig_r * n_orig..(orig_r + 1) * n_orig];
        let a_nrm = overflow_safe_l2(a_row);
        if !a_nrm.is_finite() || !(a_nrm > 1e-14) {
            continue;
        }
        let sl = online_ws.rhs_th[orig_r] - eft_dot_value(a_row, &online_ws.z);
        sl_0[ii] = sl;
        let row_s = 1.0 + online_ws.rhs_th[orig_r].abs() + a_nrm * z_orig_inf;
        if row_s.is_finite() && sl.abs() <= 1e-6 * row_s {
            tight_ineq.push(ii);
        }
    }

    let max_lam = online_ws
        .lambda
        .iter()
        .enumerate()
        .filter(|&(r, _)| r < orig_to_ineq.len() && orig_to_ineq[r] != usize::MAX)
        .fold(0.0f64, |a, (_, &v)| a.max(v));
    let pos_tol = (max_lam * 1e-10).max(1e-24);
    let mut seen_pos = vec![false; prob.m_ineq];
    let mut raw_pos = Vec::new();
    for (orig_r, &ii) in orig_to_ineq.iter().enumerate() {
        if ii < prob.m_ineq
            && orig_r < online_ws.lambda.len()
            && online_ws.lambda[orig_r] > pos_tol
            && !seen_pos[ii]
        {
            seen_pos[ii] = true;
            raw_pos.push(ii);
        }
    }
    raw_pos.sort_unstable();

    with_psd_state(prob, &ws.pre, |pre, sc| {
        // When `pre.is_lp`, `Q_2^T H_orig Q_2 == 0` holds, but if ambient `H_orig` is nonconvex
        // with `rank_eq > 0` then `Q_2^T H_orig Q_1` may be nonzero, contributing `Q_2^T H_orig z_0(theta)`.
        // Use the exact equality-reduced linear gradient `prob.f_red + prob.f_th_red * theta_norm`
        // when `theta_norm` is known, or `Q_2^T (H_orig (z - Q_2 z_red) + g_th)` otherwise, which
        // preserves `Q_2^T H_orig z_0(theta)` while remaining immune to `O(eps * ||H_orig|| * ||z_red||)`.
        if pre.is_lp {
            if prob.rank_eq == 0 {
                c_red.copy_from_slice(&online_ws.g_th[..n_red]);
            } else if let Some(th_norm) = theta_norm_opt.filter(|th| th.len() == prob.p_eff) {
                let p_eff = prob.p_eff;
                for i in 0..n_red {
                    let (hi, lo) = eft_dot(&prob.f_th_red[i * p_eff..(i + 1) * p_eff], th_norm);
                    let (s, e) = two_sum(prob.f_red[i], hi);
                    c_red[i] = s + (e + lo);
                }
            } else {
                let mut z_part = vec![0.0f64; n_orig];
                for i in 0..n_orig {
                    let (qz_hi, qz_lo) =
                        eft_dot(&prob.nullspace_z[i * n_red..(i + 1) * n_red], &z_red);
                    let (s, e) = two_sum(online_ws.z[i], -qz_hi);
                    z_part[i] = s + (e - qz_lo);
                }
                let mut hz_part_g = vec![0.0f64; n_orig];
                for i in 0..n_orig {
                    for j in 0..n_orig {
                        h_row_buf[j] = prob.raw.h_sym(i, j);
                    }
                    let (hi, lo) = eft_dot(&h_row_buf, &z_part);
                    let (shi, slo) = two_sum(hi, online_ws.g_th[i]);
                    hz_part_g[i] = shi + (slo + lo);
                }
                mat_t_mul(&prob.nullspace_z, n_orig, n_red, &hz_part_g, &mut c_red);
            }
            if pre.nh_f_is_zero {
                c_red.fill(0.0);
            }
        } else if prob.rank_eq == 0 && pre.d_h > 0 && pre.has_clean_nullspace {
            let (r_h, d_h) = (pre.r_h, pre.d_h);
            let mut c_vh = vec![0.0f64; r_h];
            let mut z_vh = vec![0.0f64; r_h];
            let mut c_nh = vec![0.0f64; d_h];
            if r_h > 0 {
                mat_t_mul(&pre.v_h, n_red, r_h, &online_ws.g_th[..n_red], &mut c_vh);
                mat_t_mul(&pre.v_h, n_red, r_h, &z_red, &mut z_vh);
                for i in 0..r_h {
                    c_vh[i] += pre.s_h * dot_f64(&pre.h_vh[i * r_h..(i + 1) * r_h], &z_vh);
                }
            }
            if pre.nh_f_is_zero {
                c_nh.fill(0.0);
            } else {
                mat_t_mul(&pre.n_h, n_red, d_h, &online_ws.g_th[..n_red], &mut c_nh);
            }
            c_red.fill(0.0);
            if r_h > 0 {
                mat_mul_add(&pre.v_h, n_red, r_h, &c_vh, &mut c_red);
            }
            mat_mul_add(&pre.n_h, n_red, d_h, &c_nh, &mut c_red);
        } else if prob.rank_eq > 0 && pre.d_h > 0 && pre.nh_f_is_zero {
            // Project out residual `ker(H)` noise when `PsdPrecomp` classified `N_H^T f` as zero.
            let d_h = pre.d_h;
            let mut c_nh = vec![0.0f64; d_h];
            mat_t_mul(&pre.n_h, n_red, d_h, &c_red, &mut c_nh);
            for v in &mut c_nh {
                *v = -*v;
            }
            mat_mul_add(&pre.n_h, n_red, d_h, &c_nh, &mut c_red);
        }

        let mut polished_key: Option<Vec<usize>> = None;
        if pre.is_lp && pre.nh_f_max > 0.0 {
            let mut stat_red = c_red.clone();
            for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
                let lv = online_ws.lambda[orig_r];
                if lv != 0.0 {
                    let row = &prob.a_ineq[ii * n_red..(ii + 1) * n_red];
                    for i in 0..n_red {
                        stat_red[i] = fmadd(row[i], lv, stat_red[i]);
                    }
                }
            }
            let stat_inf = stat_red.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
            let c_norm = overflow_safe_l2(&c_red);
            if c_norm > 1e-14 && (stat_inf > 1e-6 * c_norm.max(pre.f_max) || tight_ineq.is_empty())
            {
                let mut valid_rows = Vec::with_capacity(m_ineq);
                let mut lp_a = Vec::with_capacity(m_ineq * n_red);
                let mut lp_b = Vec::with_capacity(m_ineq);
                for ii in 0..m_ineq {
                    let an = pre.a_norms[ii];
                    if !an.is_finite() || !(an > 1e-14) {
                        continue;
                    }
                    let row = &prob.a_ineq[ii * n_red..(ii + 1) * n_red];
                    for &v in row {
                        lp_a.push(v / an);
                    }
                    lp_b.push(sl_0[ii] / an);
                    valid_rows.push(ii);
                }
                let c_unit: Vec<f64> = c_red.iter().map(|&v| v / c_norm).collect();
                let cert = solve_boxed_dual_simplex_lp(n_red, &c_unit, lp_a, lp_b, 1e6);
                let mv = valid_rows.len();
                if cert.status == LpStatus::Optimal
                    && cert.x.len() == n_red
                    && cert.x.iter().all(|v| v.is_finite())
                    && cert.y.len() >= mv
                    && cert.y[mv..].iter().all(|&v| v <= 1e-7)
                {
                    for j in 0..n_red {
                        z_red[j] += cert.x[j];
                    }
                    tight_ineq.clear();
                    let z_opt_inf = z_red.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
                    for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
                        let an = pre.a_norms[ii];
                        if !an.is_finite() || !(an > 1e-14) {
                            continue;
                        }
                        let (hi, lo) = eft_dot(&prob.a_ineq[ii * n_red..(ii + 1) * n_red], &cert.x);
                        let (shi, slo) = two_sum(sl_0[ii], -hi);
                        let sl_opt = shi + (slo - lo);
                        let row_s = 1.0 + online_ws.rhs_th[orig_r].abs() + an * z_opt_inf;
                        if sl_opt.abs() <= 1e-7 * row_s {
                            tight_ineq.push(ii);
                        }
                    }
                    let mut w_opt: Vec<usize> = cert
                        .basis_rows
                        .iter()
                        .copied()
                        .filter(|&r| r < mv)
                        .map(|r| valid_rows[r])
                        .collect();
                    w_opt.sort_unstable();
                    w_opt.dedup();
                    if !w_opt.is_empty()
                        && w_opt.len() <= n_red
                        && check_active_rows_full_rank(prob, pre, &w_opt, sc)
                    {
                        polished_key = Some(w_opt);
                    }
                }
            }
        } else if !pre.is_lp && pre.d_h > 0 && pre.nh_f_max > 0.0 {
            let mut stat_red = c_red.clone();
            for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
                let lv = online_ws.lambda[orig_r];
                if lv != 0.0 {
                    let row = &prob.a_ineq[ii * n_red..(ii + 1) * n_red];
                    for i in 0..n_red {
                        stat_red[i] = fmadd(row[i], lv, stat_red[i]);
                    }
                }
            }
            let d_h = pre.d_h;
            let mut stat_nh = vec![0.0f64; d_h];
            let mut c_n = vec![0.0f64; d_h];
            mat_t_mul(&pre.n_h, n_red, d_h, &stat_red, &mut stat_nh);
            mat_t_mul(&pre.n_h, n_red, d_h, &c_red, &mut c_n);
            let stat_nh_inf = stat_nh.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
            let cn_norm = overflow_safe_l2(&c_n);
            if stat_nh_inf > 1e-6 * cn_norm.max(pre.nh_f_max) && cn_norm > 1e-14 {
                if let Some((z_opt, c_opt, sl_opt, w_opt)) = polish_psd_primal_active_set(
                    prob, pre, &z_red, &c_red, &sl_0, &c_n, cn_norm, sc,
                ) {
                    z_red = z_opt;
                    c_red = c_opt;
                    tight_ineq.clear();
                    let z_opt_inf = z_red.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
                    for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
                        let an = pre.a_norms[ii];
                        if !an.is_finite() || !(an > 1e-14) {
                            continue;
                        }
                        let row_s = 1.0 + online_ws.rhs_th[orig_r].abs() + an * z_opt_inf;
                        if sl_opt[ii].abs() <= 1e-7 * row_s {
                            tight_ineq.push(ii);
                        }
                    }
                    polished_key = Some(w_opt);
                }
            }
        }

        let mut out: Vec<ActiveSetKey> = Vec::with_capacity(8);
        let mut push_key = |idxs: &[usize]| {
            if idxs.len() <= n_red {
                let k = ActiveSetKey::from_indices(m_ineq, idxs);
                if !out.contains(&k) {
                    out.push(k);
                }
            }
        };
        if let Some(ref wk) = polished_key {
            push_key(wk);
        }

        // For multiscale PSD-QPs with non-zero `ker(H)` cost, isolate `O(eps * s_H)` cancellation
        // noise in `V_H^T c_red` so weakly-active range-space constraints (`lam_r == 0`) cannot
        // swamp smaller genuine `ker(H)` duals inside `solve_w_canonical_dual_lp`.
        let mut c_red_vh_clean: Option<Vec<f64>> = None;
        if !pre.is_lp && pre.r_h > 0 && pre.d_h > 0 && pre.nh_f_max > 0.0 {
            let (r_h, d_h) = (pre.r_h, pre.d_h);
            let mut c_vh = vec![0.0f64; r_h];
            let mut z_vh = vec![0.0f64; r_h];
            let mut c_nh = vec![0.0f64; d_h];
            mat_t_mul(&pre.v_h, n_red, r_h, &c_red, &mut c_vh);
            mat_t_mul(&pre.v_h, n_red, r_h, &z_red, &mut z_vh);
            mat_t_mul(&pre.n_h, n_red, d_h, &c_red, &mut c_nh);
            let vh_scale = pre.s_h * (1.0 + overflow_safe_l2(&z_vh)) + pre.f_max;
            let vh_noise_tol = 1e-11 * vh_scale;
            let mut cleaned = false;
            for v in &mut c_vh {
                if *v != 0.0 && v.abs() <= vh_noise_tol {
                    *v = 0.0;
                    cleaned = true;
                }
            }
            if cleaned {
                let mut cc = vec![0.0f64; n_red];
                mat_mul_add(&pre.v_h, n_red, r_h, &c_vh, &mut cc);
                mat_mul_add(&pre.n_h, n_red, d_h, &c_nh, &mut cc);
                c_red_vh_clean = Some(cc);
            }
        }
        let c_candidates: [&[f64]; 2] = if let Some(ref cc) = c_red_vh_clean {
            [cc.as_slice(), c_red.as_slice()]
        } else {
            [c_red.as_slice(), &[]]
        };
        for c_cand in c_candidates {
            if c_cand.is_empty() {
                continue;
            }
            if let Some((ref lp_basis, ref lp_pos)) =
                solve_w_canonical_dual_lp(prob, pre, c_cand, &tight_ineq, sc)
            {
                if lp_basis.len() <= n_red {
                    let mut kb = lp_basis.clone();
                    kb.sort_unstable();
                    push_key(&kb);
                }
                let sec_idx =
                    identify_secondary_min_norm_red(prob, pre, &z_red, lp_pos, &tight_ineq, sc);
                let mut canon = lp_pos.clone();
                canon.extend_from_slice(&sec_idx);
                canon.sort_unstable();
                canon.dedup();
                push_key(&canon);
                if !sec_idx.is_empty() {
                    push_key(lp_pos);
                }
            }
        }

        if !raw_pos.is_empty() {
            if raw_pos.len() > n_red || !check_active_rows_full_rank(prob, pre, &raw_pos, sc) {
                raw_pos.sort_by(|&a, &b| {
                    let la = online_ws.lambda[prob.ineq_orig_indices[a]] * pre.a_norms[a];
                    let lb = online_ws.lambda[prob.ineq_orig_indices[b]] * pre.a_norms[b];
                    lb.total_cmp(&la).then_with(|| a.cmp(&b))
                });
                let mut ind = Vec::with_capacity(n_red);
                for &cand in &raw_pos {
                    if ind.len() >= n_red {
                        break;
                    }
                    ind.push(cand);
                    if !check_active_rows_full_rank(prob, pre, &ind, sc) {
                        ind.pop();
                    }
                }
                ind.sort_unstable();
                raw_pos = ind;
            }
            let sec_idx =
                identify_secondary_min_norm_red(prob, pre, &z_red, &raw_pos, &tight_ineq, sc);
            let mut canon = raw_pos.clone();
            canon.extend_from_slice(&sec_idx);
            canon.sort_unstable();
            canon.dedup();
            push_key(&canon);
            if !sec_idx.is_empty() {
                push_key(&raw_pos);
            }
        }
        out
    })
}

/// Textbook Nocedal & Wright Primal Feasible Active-Set PSD-QP (with nullspace LP warm-start and
/// exact nullspace descent rays). Removes `OnlineSolver`'s `H + eps I` regularization bias on
/// extreme multiscale PSD-QPs (`||H||_inf ~ 1e13` vs `||N_H^T f|| ~ 10^2`).
#[allow(clippy::too_many_arguments)]
fn polish_psd_primal_active_set(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    z_init: &[f64],
    c_init: &[f64],
    sl_0: &[f64],
    c_n: &[f64],
    cn_norm: f64,
    sc: &mut PsdScratch,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>)> {
    let (n_red, m_ineq, r_h, d_h) = (prob.n_red, prob.m_ineq, pre.r_h, pre.d_h);
    let mut x = vec![0.0f64; n_red];
    let mut sl_cur = sl_0.to_vec();

    // 1. Optional 1-shot feasible LP warm-start strictly inside `N_H` (`H dx == 0`).
    let mut lp_a = Vec::with_capacity(m_ineq * d_h);
    let mut lp_b = Vec::with_capacity(m_ineq);
    for ii in 0..m_ineq {
        let an = pre.a_norms[ii];
        if !an.is_finite() || !(an > 1e-14) || pre.a_nh_norm[ii] <= 1e-14 {
            continue;
        }
        lp_a.extend_from_slice(&pre.a_nh[ii * d_h..(ii + 1) * d_h]);
        lp_b.push((sl_0[ii] / an).max(0.0));
    }
    let c_n_unit: Vec<f64> = c_n.iter().map(|&v| v / cn_norm).collect();
    let cert = solve_boxed_dual_simplex_lp(d_h, &c_n_unit, lp_a, lp_b, 1e6);
    if cert.status == LpStatus::Optimal && cert.x.len() == d_h {
        mat_mul_add(&pre.n_h, n_red, d_h, &cert.x, &mut x);
        for ii in 0..m_ineq {
            let (hi, lo) = eft_dot(&prob.a_ineq[ii * n_red..(ii + 1) * n_red], &x);
            let (shi, slo) = two_sum(sl_0[ii], -hi);
            sl_cur[ii] = shi + (slo - lo);
        }
    }

    // 2. Initialize full-rank working set `W` from tight inequalities at `x`.
    let mut w_set: Vec<usize> = Vec::with_capacity(n_red);
    for ii in 0..m_ineq {
        let an = pre.a_norms[ii];
        if !an.is_finite() || !(an > 1e-14) {
            continue;
        }
        if sl_cur[ii].abs() <= 1e-8 * an.max(1.0) && w_set.len() < n_red {
            w_set.push(ii);
            if !check_active_rows_full_rank(prob, pre, &w_set, sc) {
                w_set.pop();
            }
        }
    }

    let mut g_cur = vec![0.0f64; n_red];
    let mut p_dir = vec![0.0f64; n_red];
    let mut p_vh = vec![0.0f64; r_h];
    let mut vh_x = vec![0.0f64; r_h];
    let mut c_init_vh = vec![0.0f64; r_h];
    if r_h > 0 {
        mat_t_mul(&pre.v_h, n_red, r_h, c_init, &mut c_init_vh);
    }
    let mut g_vh = vec![0.0f64; r_h];
    let h_vh_solver = if r_h > 0 {
        empqp_core::linalg::RowEquilibratedKktSolver::factor(&pre.h_vh, r_h).ok()
    } else {
        None
    };
    let max_iters = (n_red + m_ineq).saturating_mul(2).clamp(64, 256);

    for _iter in 0..max_iters {
        // Maintain `g_vh` from incrementally tracked spectral `vh_x` (`V_H^T x`, never re-projected
        // from raw `x` so `O(eps * s_H * ||x_ker||)` orthogonality leakage from `V_H^T N_H` is zero).
        if r_h > 0 {
            for i in 0..r_h {
                g_vh[i] =
                    c_init_vh[i] + pre.s_h * dot_f64(&pre.h_vh[i * r_h..(i + 1) * r_h], &vh_x);
            }
        }
        g_cur.fill(0.0);
        if r_h > 0 {
            mat_mul_add(&pre.v_h, n_red, r_h, &g_vh, &mut g_cur);
        }
        mat_mul_add(&pre.n_h, n_red, d_h, c_n, &mut g_cur);

        let k = w_set.len();
        if k > 0 && !fill_unit_at_cols(prob, pre, &w_set, &mut sc.at_norm) {
            return None;
        }
        let r_n = if d_h == 0 || k == 0 {
            0
        } else {
            build_a_nh_qr(pre, &w_set, None, &mut sc.b_nh, &mut sc.qr_b)
        };
        let (d_0, r_u) = (d_h - r_n, r_h + r_n);
        let d_kkt = r_u + k;

        let mut is_null_ray = false;
        p_vh.fill(0.0);
        if d_0 > 0 {
            sc.vec_dh.resize(d_h, 0.0);
            sc.vec_dh[..d_h].copy_from_slice(c_n);
            if r_n > 0 {
                qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
            }
            let n_stat = overflow_safe_l2(&sc.vec_dh[r_n..d_h]);
            if n_stat > 1e-8 * cn_norm.max(pre.nh_f_max) {
                is_null_ray = true;
                sc.vec_dh[..r_n].fill(0.0);
                for v in &mut sc.vec_dh[r_n..d_h] {
                    *v = -*v / n_stat;
                }
                if r_n > 0 {
                    qr_apply_q(&sc.qr_b, &mut sc.vec_dh[..d_h]);
                }
                p_dir.fill(0.0);
                mat_mul_add(&pre.n_h, n_red, d_h, &sc.vec_dh[..d_h], &mut p_dir);
            }
        }

        if !is_null_ray {
            if d_kkt == 0 {
                return None;
            }
            let r_b_min = if k > 0 && r_n == k {
                sc.qr_b.qr[(k - 1) * k + (k - 1)].abs()
            } else {
                0.0
            };
            let mut lam_u_buf = vec![0.0f64; k];
            if pre.has_clean_nullspace
                && k > 0
                && r_n == k
                && r_b_min > 1e-12
                && (r_h == 0 || h_vh_solver.is_some())
            {
                // Exact decoupled 3-step spectral equality subproblem (free of `s_H` and `y_N`).
                sc.vec_dh.resize(d_h, 0.0);
                sc.vec_dh[..d_h].copy_from_slice(c_n);
                qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
                let mut rhs_k = vec![0.0f64; k];
                let mut lam_perm = vec![0.0f64; k];
                for j in 0..k {
                    rhs_k[j] = -sc.vec_dh[j];
                }
                if !qr_back_sub(&sc.qr_b, &rhs_k, &mut lam_perm) {
                    return None;
                }
                for j in 0..k {
                    if !lam_perm[j].is_finite() {
                        return None;
                    }
                    lam_u_buf[sc.qr_b.perm[j]] = lam_perm[j];
                }
                sc.sol.resize(r_h.max(1), 0.0);
                if r_h > 0 {
                    sc.rhs.resize(r_h, 0.0);
                    sc.eft_ws.resize(4 * r_h, 0.0);
                    for j in 0..r_h {
                        let mut acc = g_vh[j];
                        for (r, &idx) in w_set.iter().enumerate() {
                            acc = fmadd(pre.a_vh[idx * r_h + j], lam_u_buf[r], acc);
                        }
                        sc.rhs[j] = -acc * pre.inv_s_h;
                    }
                    let mut used_ir = false;
                    solve_equil_kkt_cond_eft(
                        h_vh_solver.as_ref()?,
                        &sc.rhs[..r_h],
                        &mut sc.sol[..r_h],
                        &mut sc.eft_ws,
                        &mut used_ir,
                    )
                    .ok()?;
                }
                for (r, &idx) in w_set.iter().enumerate() {
                    let mut rhs_r = sl_cur[idx] / pre.a_norms[idx];
                    if r_h > 0 {
                        let av_row = &pre.a_vh[idx * r_h..(idx + 1) * r_h];
                        for j in 0..r_h {
                            rhs_r = fmadd(-av_row[j], sc.sol[j], rhs_r);
                        }
                    }
                    rhs_k[r] = rhs_r;
                }
                if !qr_forward_sub_rt(&sc.qr_b, &rhs_k, &mut sc.vec_dh[..d_h]) {
                    return None;
                }
                p_dir.fill(0.0);
                if r_h > 0 {
                    p_vh.copy_from_slice(&sc.sol[..r_h]);
                    mat_mul_add(&pre.v_h, n_red, r_h, &p_vh, &mut p_dir);
                }
                mat_mul_add(&pre.n_h, n_red, d_h, &sc.vec_dh[..d_h], &mut p_dir);
            } else {
                let direct_raw = d_h == 0 || (d_0 == 0 && !pre.has_clean_nullspace);
                let solver = assemble_and_factor_psd_kkt(pre, &w_set, direct_raw, r_n, sc).ok()?;
                sc.rhs.resize(d_kkt, 0.0);
                sc.rhs[..d_kkt].fill(0.0);
                if direct_raw {
                    for i in 0..n_red {
                        sc.rhs[i] = -g_cur[i] * pre.inv_s_h;
                    }
                } else {
                    for i in 0..r_h {
                        sc.rhs[i] = -g_vh[i] * pre.inv_s_h;
                    }
                    if r_n > 0 {
                        sc.vec_dh.resize(d_h, 0.0);
                        sc.vec_dh[..d_h].copy_from_slice(c_n);
                        qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
                        for j in 0..r_n {
                            sc.rhs[r_h + j] = -sc.vec_dh[j] * pre.inv_s_h;
                        }
                    }
                }
                for (r, &idx) in w_set.iter().enumerate() {
                    sc.rhs[r_u + r] = sl_cur[idx] / pre.a_norms[idx];
                }
                sc.sol.resize(d_kkt, 0.0);
                sc.eft_ws.resize(4 * d_kkt, 0.0);
                let mut used_ir = false;
                solve_equil_kkt_cond_eft(
                    &solver,
                    &sc.rhs[..d_kkt],
                    &mut sc.sol[..d_kkt],
                    &mut sc.eft_ws,
                    &mut used_ir,
                )
                .ok()?;
                lift_psd_z_col(
                    pre,
                    direct_raw,
                    r_n,
                    &sc.qr_b,
                    &sc.sol[..r_u],
                    &mut sc.vec_dh,
                    &mut p_dir,
                );
                if direct_raw {
                    if r_h > 0 {
                        mat_t_mul(&pre.v_h, n_red, r_h, &p_dir, &mut p_vh);
                    }
                } else if r_h > 0 {
                    p_vh.copy_from_slice(&sc.sol[..r_h]);
                }
                for r in 0..k {
                    lam_u_buf[r] = sc.sol[r_u + r] * pre.s_h;
                }
            }

            let p_norm = overflow_safe_l2(&p_dir);
            let x_norm = overflow_safe_l2(&x);
            let mut hp_inf = 0.0f64;
            for i in 0..r_h {
                hp_inf =
                    hp_inf.max((pre.s_h * dot_f64(&pre.h_vh[i * r_h..(i + 1) * r_h], &p_vh)).abs());
            }
            let g_inf = g_cur.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
            if p_norm <= 1e-12 * (1.0 + x_norm) && hp_inf <= 1e-8 * g_inf {
                let nh_sc = cn_norm.max(pre.nh_f_max);
                let mut worst_ratio = -1e-9;
                let mut worst_r = None;
                for (r, &idx) in w_set.iter().enumerate() {
                    let lam_u = lam_u_buf[r];
                    let rscale = if pre.a_vh_norm[idx] <= 1e-12 {
                        nh_sc
                    } else {
                        g_inf
                    };
                    let ratio = lam_u / rscale;
                    if ratio < worst_ratio {
                        worst_ratio = ratio;
                        worst_r = Some(r);
                    }
                }
                if let Some(wr) = worst_r {
                    w_set.remove(wr);
                    continue;
                }
                let z_opt: Vec<f64> = z_init.iter().zip(&x).map(|(a, b)| a + b).collect();
                if !z_opt.iter().all(|v| v.is_finite())
                    || !g_cur.iter().all(|v| v.is_finite())
                    || !sl_cur.iter().all(|v| v.is_finite())
                {
                    return None;
                }
                w_set.sort_unstable();
                return Some((z_opt, g_cur, sl_cur, w_set));
            }
        }

        let p_norm = overflow_safe_l2(&p_dir);
        let mut alpha = if is_null_ray { f64::INFINITY } else { 1.0 };
        let mut i_block = None;
        for ii in 0..m_ineq {
            if w_set.contains(&ii) {
                continue;
            }
            let an = pre.a_norms[ii];
            if !an.is_finite() || !(an > 1e-14) {
                continue;
            }
            let denom = eft_dot_value(&prob.a_ineq[ii * n_red..(ii + 1) * n_red], &p_dir);
            if denom > 1e-11 * an * p_norm {
                let t = sl_cur[ii].max(0.0) / denom;
                if t < alpha {
                    alpha = t;
                    i_block = Some(ii);
                }
            }
        }
        if !alpha.is_finite() {
            return None;
        }
        if alpha > 0.0 {
            for j in 0..n_red {
                x[j] = fmadd(alpha, p_dir[j], x[j]);
            }
            for j in 0..r_h {
                vh_x[j] = fmadd(alpha, p_vh[j], vh_x[j]);
            }
            for ii in 0..m_ineq {
                let (hi, lo) = eft_dot(&prob.a_ineq[ii * n_red..(ii + 1) * n_red], &x);
                let (shi, slo) = two_sum(sl_0[ii], -hi);
                sl_cur[ii] = shi + (slo - lo);
            }
        }
        if let Some(bi) = i_block {
            if w_set.len() < n_red {
                w_set.push(bi);
            } else {
                return None;
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Unified Subspace `w`-Canonical Dual LP (Phase 1 & Phase 2 Min-Norm)
// ---------------------------------------------------------------------------

/// Solve `min (Q_1^T c_vec)^T v s.t. (A_unit Q_1) v <= w_cand, |v_j| <= 1e6` over the column space
/// of `A_unit^T` (`dim x m_c`, passed row-major as `m_c` unit rows in `rows_unit`).
/// When `require_in_span` is true, rejects if `||Q_2^T c_vec|| > 1e-6 ||c_vec||`.
fn solve_subspace_w_canonical_lp(
    dim: usize,
    rows_unit: &[f64],
    cand_idxs: &[usize],
    c_vec: &[f64],
    require_in_span: bool,
    qr_buf: &mut PivotedQr,
    at_buf: &mut Vec<f64>,
    qtb: &mut Vec<f64>,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let m_c = cand_idxs.len();
    if dim == 0 || m_c == 0 {
        return None;
    }
    at_buf.resize(dim * m_c, 0.0);
    for c in 0..m_c {
        let r_slice = &rows_unit[c * dim..(c + 1) * dim];
        for i in 0..dim {
            at_buf[i * m_c + c] = r_slice[i];
        }
    }
    pivoted_qr_into(&at_buf[..dim * m_c], dim, m_c, 1e-12, qr_buf);
    let r_t = qr_buf.rank;
    if r_t == 0 {
        return None;
    }

    qtb.resize(dim, 0.0);
    qtb[..dim].copy_from_slice(&c_vec[..dim]);
    qr_apply_qt(qr_buf, &mut qtb[..dim]);
    let c_norm = overflow_safe_l2(&qtb[..r_t]);
    if !c_norm.is_finite() || c_norm <= 1e-14 {
        return Some((Vec::new(), Vec::new()));
    }
    if require_in_span && r_t < dim && overflow_safe_l2(&qtb[r_t..dim]) > 1e-6 * c_norm {
        return None;
    }
    let c_sub: Vec<f64> = qtb[..r_t].iter().map(|&v| v / c_norm).collect();

    let mut lp_a = Vec::with_capacity(m_c * r_t);
    let mut lp_b = Vec::with_capacity(m_c);
    for (c, &idx) in cand_idxs.iter().enumerate() {
        qtb[..dim].copy_from_slice(&rows_unit[c * dim..(c + 1) * dim]);
        qr_apply_qt(qr_buf, &mut qtb[..dim]);
        lp_a.extend_from_slice(&qtb[..r_t]);
        lp_b.push(canon_dual_weight(idx));
    }
    let cert = solve_boxed_dual_simplex_lp(r_t, &c_sub, lp_a, lp_b, 1e6);
    if cert.status != LpStatus::Optimal
        || cert.y.len() < m_c
        || cert.y[m_c..].iter().any(|&v| v > 1e-7)
    {
        return None;
    }
    let y_max = cert.y[..m_c].iter().fold(0.0f64, |a, &v| a.max(v));
    let y_tol = (1e-10 * y_max).max(1e-14);
    let basis: Vec<usize> = cert
        .basis_rows
        .iter()
        .copied()
        .filter(|&r| r < m_c)
        .map(|r| cand_idxs[r])
        .collect();
    let mut pos: Vec<usize> = (0..m_c)
        .filter(|&r| cert.y[r] > y_tol)
        .map(|r| cand_idxs[r])
        .collect();
    pos.sort_unstable();
    Some((basis, pos))
}

/// Phase-1 `w`-canonical dual basis extraction on `tight_ineq`.
pub(super) fn solve_w_canonical_dual_lp(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    c_red: &[f64],
    tight_ineq: &[usize],
    sc: &mut PsdScratch,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let (n_red, m_t) = (prob.n_red, tight_ineq.len());
    if m_t == 0 {
        return None;
    }
    let mut rows_unit = Vec::with_capacity(m_t * n_red);
    for &idx in tight_ineq {
        let a_nrm = pre.a_norms[idx];
        if !a_nrm.is_finite() || !(a_nrm > 0.0) {
            return None;
        }
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        for i in 0..n_red {
            rows_unit.push(row[i] / a_nrm);
        }
    }
    solve_subspace_w_canonical_lp(
        n_red,
        &rows_unit,
        tight_ineq,
        c_red,
        false,
        &mut sc.qr_a,
        &mut sc.at_norm,
        &mut sc.qtb,
    )
}

/// Phase-2 `w`-canonical secondary min-norm active set `A_0^*` on `Q_sec = ker([H_red; A_+^*])`
/// via the exact same `solve_subspace_w_canonical_lp` primitive (`c_sub = Q_sec^T z_red`).
pub(super) fn identify_secondary_min_norm_red(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    z_red: &[f64],
    pos_idx: &[usize],
    tight_ineq: &[usize],
    sc: &mut PsdScratch,
) -> Vec<usize> {
    let (n_red, k_pos) = (prob.n_red, pos_idx.len());
    let (d_sec, r_pos_eff) = build_q_sec_basis(prob, pre, pos_idx, sc);
    if d_sec == 0 {
        return Vec::new();
    }
    sc.vec_n.resize(n_red, 0.0);
    sc.vec_dh.resize(pre.d_h.max(1), 0.0);
    let mut q_z = vec![0.0f64; d_sec];
    project_onto_q_sec(
        pre,
        &sc.qr_pos,
        k_pos,
        r_pos_eff,
        d_sec,
        z_red,
        &mut sc.vec_n,
        &mut sc.vec_dh,
        &mut q_z,
    );
    let q_z_norm = overflow_safe_l2(&q_z);
    if !q_z_norm.is_finite() || q_z_norm <= 1e-11 * (1.0 + overflow_safe_l2(z_red)) {
        return Vec::new();
    }

    let mut cand_rows = Vec::new();
    let mut cand_vhat = Vec::new();
    let mut v_tmp = vec![0.0f64; d_sec];
    for &ii in tight_ineq {
        if pos_idx.binary_search(&ii).is_ok()
            || !pre.a_norms[ii].is_finite()
            || !(pre.a_norms[ii] > 1e-14)
        {
            continue;
        }
        project_onto_q_sec(
            pre,
            &sc.qr_pos,
            k_pos,
            r_pos_eff,
            d_sec,
            &prob.a_ineq[ii * n_red..(ii + 1) * n_red],
            &mut sc.vec_n,
            &mut sc.vec_dh,
            &mut v_tmp,
        );
        let vn = overflow_safe_l2(&v_tmp);
        if !vn.is_finite() || vn <= 1e-11 * pre.a_norms[ii] {
            continue;
        }
        for vc in &mut v_tmp {
            *vc /= vn;
        }
        cand_rows.push(ii);
        cand_vhat.extend_from_slice(&v_tmp);
    }
    solve_subspace_w_canonical_lp(
        d_sec,
        &cand_vhat,
        &cand_rows,
        &q_z,
        true,
        &mut sc.qr_sec,
        &mut sc.m_sec,
        &mut sc.qtb,
    )
    .map_or_else(Vec::new, |(_, pos)| pos)
}
