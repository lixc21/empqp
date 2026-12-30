//! Tier-2 unwhitened KKT evaluation, two-stage coarse/EFT-IR screening, halfspace assembly, and center re-anchoring.
//!
//! # Architectural Boundary
//! Evaluates active constraint sets whose conditioning or boundary proximity exceeds Tier-1 Cholesky / MGS QR
//! tolerances. Executes a lazy two-stage nullspace solve: Stage A computes plain `f64` nullspace laws
//! (`0` EFT-IR sweeps) and runs active-dual + primal Chebyshev LP screening to prune infeasible/sub-cutoff
//! candidates and directly accept coarse `Region`s verified to `<= 5e-10` original-space KKT in `< 3 us`,
//! escalating to Stage B (full 106-bit coupled EFT-IR + `eft_dot`
//! halfspace assembly, with cold-path [`crate::kkt_dd::dd_solve_and_assemble_tier2_ws`] 106-bit `Dd`
//! law and halfspace assembly when `f64` EFT-IR leaves finite KKT residuals above `1e-9` or facet
//! cancellation error above `0.25 * r_cut`) only for surviving expandable or gray-band
//! candidates while reusing the already computed `qr_a` and `H_22` factorizations.
//!
//! # Primary Entry Points
//! - [`evaluate_tier2_unwhitened`]: Full two-stage Tier-2 KKT and Chebyshev ball evaluator.
//! - [`polish_kkt_laws_and_halfspaces_in_place`] & [`reanchor_tier2_laws_at_center_exact`]:
//!   In-place EFT-IR / `Dd` law and halfspace polishing and 106-bit center re-anchoring.
//! - [`build_tier2_system_for_expand_ws`], [`build_tier2_system_only_ws`], &
//!   [`build_tier2_system_only`]: Fast Tier-2 `KktSystem` rebuilders.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_sum};
use empqp_core::linalg::{
    cert_below_from_y_f64, pivoted_qr_into, PivotedQr, RowEquilibratedKktSolver,
};
use empqp_core::lp::{
    solve_chebyshev_ball_lp, CenterVec, ChebLpResult, ChebStatus, DualSimplexLp, LpStatus,
};
use empqp_core::lp_f32::solve_chebyshev_ball_lp_fast_opts;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::farkas_clause::ConstFail;
use crate::kkt::{
    append_domain_poly_rows, append_domain_rows, append_unit_box_rows, max_fail_closed,
    overflow_safe_l2, pos_fail_closed, solve_cheb_lp_sys, verify_orig_kkt_from_reduced,
    CachedTier1Factor, KktEvalResult, KktSystem, KktWorkspace, RowKind,
};
use crate::kkt_tier2_solve::{
    compute_exact_unit_a_svd_ratio, factor_tier2_qr_a_with_circuits_ws, factor_tier2_qr_a_ws,
    factor_tier2_qr_h22_ws, solve_kkt_qr_nullspace_coarse_ws,
    solve_kkt_qr_nullspace_from_factors_ws, solve_kkt_qr_nullspace_ws, solve_qr_nullspace_col_ws,
    solve_tier2_saddle_ws, solve_tier2_unconstrained_ws, try_extract_qr_licq_circuit, Tier2Laws,
};
use crate::kkt_witness::{try_unit_rows_outward_step_witness_with_tmid, FacetHint};
use crate::presolve::{exact_pow2_shift, f64_unbiased_exp2};
use crate::prof::{PhaseProfiler, PruneCounter};

#[inline]
fn learn_tier2_const_clause(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    prof: &mut Option<&mut PhaseProfiler>,
    fail: ConstFail,
) {
    let pre = &*ws.pre;
    if prob.l_h.is_some()
        && pre.tier1_a_u_valid
        && ws.cache.clause_cache.is_unit_prop_enabled()
        && ws.cache.clause_cache.learn_from_const_row(
            &ws.tier1.active_idx,
            None,
            fail,
            &pre.a_u_unit,
            &pre.a_u_norms,
            &pre.w_const_unit,
            &pre.w_th_unit,
            &pre.w_input_scale,
            pre.eq.as_ref(),
            ws.cache.shared_clauses.as_deref(),
        )
    {
        if let Some(p) = prof.as_deref_mut() {
            p.inc_counter(PruneCounter::FarkasClauseLearn);
        }
    }
}

#[inline]
fn learn_tier2_const_dual_clause(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    prof: &mut Option<&mut PhaseProfiler>,
    failed_slot: usize,
) {
    learn_tier2_const_clause(prob, ws, prof, ConstFail::DualSlot(failed_slot));
}

#[inline]
fn learn_tier2_const_inactive_clause(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    prof: &mut Option<&mut PhaseProfiler>,
    failed_ineq: usize,
) {
    learn_tier2_const_clause(prob, ws, prof, ConstFail::InactiveIneq(failed_ineq));
}

#[inline]
fn learn_tier2_const_infeas_from_last_kind(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    prof: &mut Option<&mut PhaseProfiler>,
) {
    if let Some(rk) = ws.tier2.last_const_infeas_kind {
        match rk {
            RowKind::Dual(act_idx) => {
                if let Some(slot) = ws
                    .tier1
                    .active_idx
                    .iter()
                    .position(|&x| x == act_idx as usize)
                {
                    learn_tier2_const_dual_clause(prob, ws, prof, slot);
                }
            }
            RowKind::Inactive(inact_idx) => {
                learn_tier2_const_inactive_clause(prob, ws, prof, inact_idx as usize);
            }
            RowKind::DomainPoly(_) | RowKind::DomainBox(_, _) => {}
        }
    }
}

#[inline]
fn learn_tier2_lp_clause(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    prof: &mut Option<&mut PhaseProfiler>,
    f_lam_unw: &[f64],
    f_z_red: &[f64],
    row_kinds: &[RowKind],
) {
    let pre = &*ws.pre;
    if prob.l_h.is_some()
        && pre.tier1_a_u_valid
        && ws.cache.clause_cache.is_unit_prop_enabled()
        && !ws.cheb_scratch.cert_rows.is_empty()
        && ws.cache.clause_cache.learn_from_tier2_farkas(
            prob,
            &ws.tier1.active_idx,
            f_lam_unw,
            f_z_red,
            &ws.cheb_scratch.cert_rows,
            row_kinds,
            &pre.a_u_unit,
            &pre.a_u_norms,
            &pre.w_const_unit,
            &pre.w_th_unit,
            &pre.w_input_scale,
            pre.eq.as_ref(),
            ws.cache.shared_clauses.as_deref(),
        )
    {
        if let Some(p) = prof.as_deref_mut() {
            p.inc_counter(PruneCounter::FarkasClauseLearn);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_coarse_tier2_kkt_at(
    prob: &NormalizedProblem<'_>,
    ws: &KktWorkspace,
    n_red: usize,
    k: usize,
    p_eff: usize,
    theta: &[f64],
) -> f64 {
    let mut stack_zl = [0.0f64; 128];
    let mut heap_zl = Vec::new();
    let zl_buf: &mut [f64] = if n_red + k <= 128 {
        &mut stack_zl[..n_red + k]
    } else {
        heap_zl.resize(n_red + k, 0.0);
        &mut heap_zl[..]
    };
    let (z_pt, lam_pt) = zl_buf.split_at_mut(n_red);
    for j in 0..n_red {
        let fz_row = &ws.tier2.coarse_f_z[j * p_eff..(j + 1) * p_eff];
        z_pt[j] = (0..p_eff).fold(ws.tier2.coarse_g_z[j], |s, t| fmadd(fz_row[t], theta[t], s));
    }
    for r in 0..k {
        let fl_row = &ws.tier2.coarse_f_lam[r * p_eff..(r + 1) * p_eff];
        lam_pt[r] = (0..p_eff).fold(ws.tier2.coarse_g_lam[r], |s, t| {
            fmadd(fl_row[t], theta[t], s)
        });
    }
    verify_orig_kkt_from_reduced(
        prob,
        &ws.pre.eq_qr,
        &ws.tier1.active_idx,
        theta,
        z_pt,
        lam_pt,
    )
    .max_scaled
}

fn pack_coarse_tier2_sys(
    ws: &mut KktWorkspace,
    key: &ActiveSetKey,
    n_red: usize,
    k: usize,
    p_eff: usize,
    is_degen_dual: bool,
    is_degen_primal: bool,
) -> KktSystem {
    append_unit_box_rows(
        p_eff,
        &mut ws.tier1.lazy.a_rows,
        &mut ws.tier1.lazy.b_rhs,
        &mut ws.tier1.lazy.row_err,
        &mut ws.tier1.lazy.row_kinds,
    );
    let q_rows = ws.tier1.lazy.b_rhs.len();
    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);
    sys.active_ineq.extend_from_slice(&ws.tier1.active_idx);
    sys.q_rows = q_rows;
    sys.a_rows.extend_from_slice(&ws.tier1.lazy.a_rows);
    sys.b_rhs.extend_from_slice(&ws.tier1.lazy.b_rhs);
    sys.row_err_norm.extend_from_slice(&ws.tier1.lazy.row_err);
    sys.row_kinds.extend_from_slice(&ws.tier1.lazy.row_kinds);
    sys.f_z_red
        .extend_from_slice(&ws.tier2.coarse_f_z[..n_red * p_eff]);
    sys.g_z_red.extend_from_slice(&ws.tier2.coarse_g_z[..n_red]);
    sys.f_lam
        .extend_from_slice(&ws.tier2.coarse_f_lam[..k * p_eff]);
    sys.g_lam.extend_from_slice(&ws.tier2.coarse_g_lam[..k]);
    sys.used_qr_protection = true;
    sys.used_eft_ir = false;
    sys.used_nullspace = true;
    sys.is_degen_dual = is_degen_dual;
    sys.is_degen_primal = is_degen_primal;
    sys.tier2_a_sigma_min_lb = ws.tier2.last_a_sigma_min_lb;
    sys
}

const ZERO_SLIVER_TOL: f64 = 1e-9;

#[derive(Copy, Clone)]
pub(crate) struct ExactAnchor<'a> {
    pub apt: &'a [f64],
    pub zc: &'a [f64],
    pub lc: &'a [f64],
    pub fwd_apt: f64,
    pub z_fwd_apt: f64,
    pub rad: Option<&'a [f64]>,
}

/// Certify coordinate displacement bounds `max_{theta in P_outer} |theta_t - apt_t|` over
/// `P_outer = { theta in [-1, 1]^p : A_sys theta <= b_sys + row_err }` via 4-pass FBBT + weak-duality LPs.
fn bound_outer_poly_rad_from_apt(sys: &KktSystem, apt: &[f64]) -> Vec<f64> {
    let p = sys.p_eff;
    let q = sys.q_rows;
    let mut lo = vec![-1.0f64; p];
    let mut hi = vec![1.0f64; p];
    let mut b_outer = Vec::with_capacity(q);
    for i in 0..q {
        let nrm = sys.a_rows[i * p..(i + 1) * p]
            .iter()
            .fold(0.0f64, |acc, &v| fmadd(v, v, acc))
            .sqrt();
        b_outer.push(sys.b_rhs[i] + nrm * sys.row_err_norm[i].max(0.0));
    }
    for _pass in 0..4 {
        for i in 0..q {
            let row = &sys.a_rows[i * p..(i + 1) * p];
            let mut min_sum = 0.0f64;
            for t in 0..p {
                let a = row[t];
                min_sum += if a >= 0.0 { a * lo[t] } else { a * hi[t] };
            }
            let slack = b_outer[i] - min_sum;
            if !slack.is_finite() || slack < -1e-9 {
                break;
            }
            for t in 0..p {
                let a = row[t];
                if a.abs() <= 1e-12 {
                    continue;
                }
                let contrib = if a >= 0.0 { a * lo[t] } else { a * hi[t] };
                let rhs_rem = b_outer[i] - (min_sum - contrib) + 1e-13 * (1.0 + b_outer[i].abs());
                let bnd = rhs_rem / a;
                if a > 0.0 && bnd < hi[t] {
                    hi[t] = bnd.max(lo[t]);
                } else if a < 0.0 && bnd > lo[t] {
                    lo[t] = bnd.min(hi[t]);
                }
            }
        }
    }
    if p >= 1 && q >= p {
        let mut c = vec![0.0f64; p];
        let mut lp = DualSimplexLp::new(p, &c, &sys.a_rows, &b_outer);
        let mut at_y = vec![0.0f64; p];
        for t in 0..p {
            if hi[t] - lo[t] <= 1e-4 {
                continue;
            }
            for sgn in [1.0f64, -1.0f64] {
                c.fill(0.0);
                c[t] = sgn;
                lp.reset_in_place(p, &c, &sys.a_rows, &b_outer);
                let cert = lp.solve();
                if cert.status == LpStatus::Optimal && cert.y.len() == q {
                    at_y.fill(0.0);
                    let mut yb = 0.0f64;
                    let mut abs_yb = 0.0f64;
                    for (i, &yi) in cert.y.iter().enumerate() {
                        if yi > 0.0 {
                            yb = fmadd(yi, b_outer[i], yb);
                            abs_yb += (yi * b_outer[i]).abs();
                            let row = &sys.a_rows[i * p..(i + 1) * p];
                            for j in 0..p {
                                at_y[j] = fmadd(yi, row[j], at_y[j]);
                            }
                        }
                    }
                    at_y[t] += sgn;
                    let rem_l1: f64 = at_y.iter().map(|v| v.abs()).sum();
                    let pad = 1e-13 * (1.0 + abs_yb + rem_l1);
                    if sgn > 0.0 {
                        let lo_cert = -(yb + rem_l1 + pad);
                        if lo_cert.is_finite() && lo_cert > lo[t] {
                            lo[t] = lo_cert.min(hi[t]);
                        }
                    } else {
                        let hi_cert = yb + rem_l1 + pad;
                        if hi_cert.is_finite() && hi_cert < hi[t] {
                            hi[t] = hi_cert.max(lo[t]);
                        }
                    }
                }
            }
        }
    }
    (0..p)
        .map(|t| {
            let at = apt[t].clamp(-1.0, 1.0);
            (at - lo[t])
                .abs()
                .max((hi[t] - at).abs())
                .clamp(1e-12, 1.0 + at.abs())
        })
        .collect()
}

fn make_empty_tier2_eval(
    key: &ActiveSetKey,
    p_eff: usize,
    used_eft_ir: bool,
    from_nullspace: bool,
    cheb: ChebLpResult,
) -> KktEvalResult {
    let sys = KktSystem {
        key: key.clone(),
        active_ineq: Vec::new(),
        q_rows: 0,
        p_eff,
        a_rows: Vec::new(),
        b_rhs: Vec::new(),
        row_err_norm: Vec::new(),
        row_raw_grad_norm: Vec::new(),
        row_kinds: Vec::new(),
        f_z_red: Vec::new(),
        g_z_red: Vec::new(),
        f_lam: Vec::new(),
        g_lam: Vec::new(),
        used_qr_protection: true,
        used_eft_ir,
        used_nullspace: from_nullspace,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: f64::INFINITY,
        tier1_inv_r_fro: f64::INFINITY,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: f64::INFINITY,
        halfspace_gen: 0,
        tier1_factor: CachedTier1Factor::None,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
    };
    KktEvalResult::Evaluated {
        sys,
        cheb,
        max_kkt_residual: 0.0,
    }
}

fn make_infeasible_tier2_eval(
    key: &ActiveSetKey,
    p_eff: usize,
    used_eft_ir: bool,
    from_nullspace: bool,
) -> KktEvalResult {
    let cheb = ChebLpResult {
        status: ChebStatus::Infeasible,
        center: CenterVec::new(),
        radius: -1.0,
        r_lower_64: f64::NEG_INFINITY,
        r_upper_64: -1.0,
        dual_y: Vec::new(),
        active_rows: Vec::new(),
        iterations: 0,
    };
    make_empty_tier2_eval(key, p_eff, used_eft_ir, from_nullspace, cheb)
}

/// Classify an unresolvable Tier-2 active set after both nullspace EFT-IR and saddle EFT-IR
/// have been exhausted: genuinely near-collinear active constraints map to `StructuralLicq`,
/// whereas well-conditioned active sets hitting Hessian conditioning limits remain `NumericalError`.
fn classify_tier2_near_licq_or_err(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    exact_a_svd_opt: Option<f64>,
    r_cut: f64,
    msg: String,
) -> KktEvalResult {
    let k = ws.tier1.active_idx.len();
    if k == 0 {
        return KktEvalResult::NumericalError(msg);
    }
    let a_svd_ratio = exact_a_svd_opt.unwrap_or_else(|| {
        compute_exact_unit_a_svd_ratio(prob, &ws.tier1.active_idx, &mut ws.tier2)
    });
    let is_near_licq = a_svd_ratio < 1e-10
        || (a_svd_ratio < 1e-8
            && prob.cond_h <= 1e9
            && a_svd_ratio * r_cut < 1e-14 * prob.cond_h.sqrt().max(1.0));
    if is_near_licq {
        if a_svd_ratio < 1e-11 && k >= 2 {
            let _ = factor_tier2_qr_a_ws(prob, &ws.tier1.active_idx, false, 0.0, &mut ws.tier2);
            let recorded = try_extract_qr_licq_circuit(
                prob,
                &ws.pre.a_ineq_norms,
                &ws.tier1.active_idx,
                k - 1,
                &mut ws.tier2,
                &mut ws.cache.licq_circuits64,
                &mut ws.cache.licq_circuits_compact,
            );
            ws.publish_local_licq(recorded);
        }
        KktEvalResult::StructuralLicq
    } else if msg.contains("a_svd=") {
        KktEvalResult::NumericalError(msg)
    } else {
        KktEvalResult::NumericalError(format!(
            "{msg} [a_svd={a_svd_ratio:.3e}, cond_h={:.3e}]",
            prob.cond_h
        ))
    }
}

enum CoarseScreenOut {
    Done(KktEvalResult),
    Continue(Option<CenterVec>),
}

/// Certify a recycled coarse Chebyshev center directly on an EFT-IR polished Tier-2 `KktSystem`
/// in `O(q * p_eff)` without solving a second cold Chebyshev LP.
#[inline]
fn try_certify_tier2_center_witness(
    sys: &KktSystem,
    center: CenterVec,
    r_cut: f64,
) -> Option<ChebLpResult> {
    let p_eff = sys.p_eff;
    if p_eff == 0 || sys.q_rows == 0 || center.len() != p_eff {
        return None;
    }
    if !center.iter().all(|&x| x.is_finite() && x.abs() <= 1.0) {
        return None;
    }
    let min_nom = (2.0 * r_cut).max(2e-7);
    let dot_gamma = ((p_eff + 4) as f64) * f64::EPSILON;
    let unit_guard = 1.0 - ((p_eff + 6) as f64) * f64::EPSILON;
    let mut s_min = f64::INFINITY;
    let mut r_lb = f64::INFINITY;
    for i in 0..sys.q_rows {
        let row = &sys.a_rows[i * p_eff..(i + 1) * p_eff];
        let bi = sys.b_rhs[i];
        let ei = sys.row_err_norm[i];
        if !bi.is_finite() || !ei.is_finite() || ei < 0.0 {
            return None;
        }
        let mut dot = 0.0f64;
        let mut abs_dot = bi.abs();
        for t in 0..p_eff {
            let rt = row[t];
            let ct = center[t];
            abs_dot = fmadd(rt.abs(), ct.abs(), abs_dot);
            dot = fmadd(rt, ct, dot);
        }
        let mut s = bi - dot;
        let mut err_tot = ei + dot_gamma * (abs_dot + 1.0);
        if matches!(sys.row_kinds[i], RowKind::DomainPoly(_)) {
            let nrm = crate::kkt::overflow_safe_l2(row);
            if !nrm.is_finite() || nrm <= 1e-14 {
                return None;
            }
            let inv = 1.0 / nrm;
            s *= inv;
            err_tot = ei.max(ei * inv) + dot_gamma * (abs_dot + 1.0) * inv;
        }
        let sl_lb = (s - err_tot) * unit_guard;
        if !s.is_finite() || !sl_lb.is_finite() || s < min_nom || sl_lb < r_cut {
            return None;
        }
        s_min = s_min.min(s);
        r_lb = r_lb.min(sl_lb);
    }
    Some(ChebLpResult {
        status: ChebStatus::Optimal,
        center,
        radius: s_min,
        r_lower_64: r_lb,
        r_upper_64: f64::INFINITY,
        dual_y: Vec::new(),
        active_rows: Vec::new(),
        iterations: 0,
    })
}

#[inline]
fn compute_hz_vec_l2(prob: &NormalizedProblem<'_>, h_diag: bool, z: &[f64]) -> f64 {
    let n = prob.n_red;
    let mut sq = 0.0f64;
    if h_diag {
        for i in 0..n {
            let v = prob.h_red[i * n + i].abs() * z[i].abs();
            sq = fmadd(v, v, sq);
        }
    } else {
        for i in 0..n {
            let h_row = &prob.h_red[i * n..(i + 1) * n];
            let mut row_s = 0.0f64;
            for j in 0..n {
                row_s = fmadd(h_row[j].abs(), z[j].abs(), row_s);
            }
            sq = fmadd(row_s, row_s, sq);
        }
    }
    sq.sqrt()
}

#[inline]
fn compute_hz_mat_cols_l2(
    prob: &NormalizedProblem<'_>,
    h_diag: bool,
    f_z: &[f64],
    p_eff: usize,
    out: &mut [f64],
) {
    let n = prob.n_red;
    if h_diag {
        for v in out.iter_mut().take(p_eff) {
            *v = 0.0;
        }
        for i in 0..n {
            let h_ii = prob.h_red[i * n + i].abs();
            let f_row = &f_z[i * p_eff..(i + 1) * p_eff];
            for t in 0..p_eff {
                let v = h_ii * f_row[t].abs();
                out[t] = fmadd(v, v, out[t]);
            }
        }
        for v in out.iter_mut().take(p_eff) {
            *v = v.sqrt();
        }
    } else {
        for t in 0..p_eff {
            let mut sq = 0.0f64;
            for i in 0..n {
                let h_row = &prob.h_red[i * n..(i + 1) * n];
                let mut row_s = 0.0f64;
                for j in 0..n {
                    row_s = fmadd(h_row[j].abs(), f_z[j * p_eff + t].abs(), row_s);
                }
                sq = fmadd(row_s, row_s, sq);
            }
            out[t] = sq.sqrt();
        }
    }
}

#[inline]
fn tier2_rows_have_high_facet_err(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err: &[f64],
    row_kinds: &[RowKind],
    q: usize,
    p_eff: usize,
    err_cap: f64,
) -> bool {
    for i in 0..q {
        let err = row_err[i];
        if err.is_finite() && err <= err_cap {
            continue;
        }
        match row_kinds[i] {
            RowKind::Dual(_) | RowKind::Inactive(_) => {
                let row = &a_rows[i * p_eff..(i + 1) * p_eff];
                let l1: f64 = row.iter().map(|v| v.abs()).sum();
                if !err.is_finite() || b_rhs[i] <= l1 + err + 1e-9 {
                    return true;
                }
            }
            RowKind::DomainPoly(_) | RowKind::DomainBox(_, _) => {}
        }
    }
    false
}

#[inline]
fn tier2_sys_has_high_facet_err(sys: &KktSystem, err_cap: f64) -> bool {
    tier2_rows_have_high_facet_err(
        &sys.a_rows,
        &sys.b_rhs,
        &sys.row_err_norm,
        &sys.row_kinds,
        sys.q_rows,
        sys.p_eff,
        err_cap,
    )
}

/// Upgrade `sys` in place via 106-bit `Dd` KKT solve + direct halfspace assembly whenever any
/// active/inactive facet has normalized error above `err_cap`. Returns `Some(dd_infeas)` on upgrade.
fn maybe_upgrade_sys_to_dd_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    a_svd_ratio: f64,
    anchor_pt: Option<&[f64]>,
    err_cap: f64,
    sys: &mut KktSystem,
    ws: &mut KktWorkspace,
) -> Option<bool> {
    if !tier2_sys_has_high_facet_err(sys, err_cap) {
        return None;
    }
    let (mut dd_sys, dd_laws, dd_infeas) =
        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(prob, key, a_svd_ratio, anchor_pt, ws)?;
    dd_sys.tier2_a_sigma_min_lb = if ws.tier2.last_a_sigma_min_lb > 0.0 {
        ws.tier2.last_a_sigma_min_lb
    } else {
        sys.tier2_a_sigma_min_lb
    };
    let old = sys.replace_preserving_gen(dd_sys);
    ws.recycle_sys(old);
    ws.tier2.recycle_laws(dd_laws);
    Some(dd_infeas)
}

struct Tier2EscalationState {
    tried_saddle: bool,
    tried_nullspace: bool,
    tried_dd: bool,
}

impl Tier2EscalationState {
    #[allow(clippy::too_many_arguments)]
    fn try_escalate(
        &mut self,
        prob: &NormalizedProblem<'_>,
        key: &ActiveSetKey,
        a_svd_ratio: f64,
        k: usize,
        anchor_pt: Option<&[f64]>,
        allow_dd: bool,
        laws: &mut Tier2Laws,
        prebuilt_sys: &mut Option<(KktSystem, bool)>,
        ws: &mut KktWorkspace,
    ) -> bool {
        if laws.from_nullspace && !self.tried_saddle && k > 0 {
            self.tried_saddle = true;
            if let Ok(sp_laws) = solve_tier2_saddle_ws(prob, a_svd_ratio, ws) {
                *laws = sp_laws;
                return true;
            }
        } else if !laws.from_nullspace && !self.tried_nullspace && k > 0 {
            self.tried_nullspace = true;
            if let Ok(ns_laws) = solve_kkt_qr_nullspace_ws(prob, a_svd_ratio, ws) {
                *laws = ns_laws;
                return true;
            }
        }
        if allow_dd && !self.tried_dd {
            self.tried_dd = true;
            if let Some((dd_sys, dd_laws, dd_infeas)) =
                crate::kkt_dd::dd_solve_and_assemble_tier2_ws(prob, key, a_svd_ratio, anchor_pt, ws)
            {
                *laws = dd_laws;
                *prebuilt_sys = Some((dd_sys, dd_infeas));
                return true;
            }
        }
        false
    }
}

/// Stage-A coarse Tier-2 screen (0 EFT-IR sweeps, 0 `eft_dot`, 0 heap allocations on prune):
/// Returns `Done(KktEvalResult)` when the candidate is provably `Infeasible`, witness-accepted,
/// or certified sub-cutoff (`r_upper_64 < r_cut - eps_target` outside the `ZERO_SLIVER_TOL` band),
/// else `Continue(coarse_center_opt)` to trigger Stage-B EFT-IR while preserving the LP center.
#[allow(clippy::too_many_arguments)]
fn try_screen_tier2_coarse_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    fwd_coarse: f64,
    a_sigma_min_lb: f64,
    eff_rcond: f64,
    r_cut: f64,
    eps_target: f64,
    facet_hint: Option<FacetHint<'_>>,
    ws: &mut KktWorkspace,
    mut prof: Option<&mut PhaseProfiler>,
) -> CoarseScreenOut {
    let n_red = prob.n_red;
    let m_ineq = prob.m_ineq;
    let p_eff = prob.p_eff;
    let k = ws.tier1.active_idx.len();
    ws.tier2.row_tmp.resize(p_eff, 0.0);
    ws.tier2.dot_abs_fz.resize(p_eff, 0.0);

    let box_guard = 1.0 + ((p_eff + 8) as f64) * f64::EPSILON;
    ws.tier1.lazy.clear_rows();
    let mut any_coarse_degen = false;

    // 1. Coarse active dual rows + 0-LP box screen (including stationarity cancellation bound).
    let (mut hz_t_stack, mut hz_t_heap) = ([0.0f64; 32], Vec::new());
    let (hz_c_l2, hz_t_l2): (f64, &[f64]) = if k > 0 {
        let h_diag = ws.pre.h_red_is_diag;
        let hz_c = compute_hz_vec_l2(prob, h_diag, &ws.tier2.coarse_g_z[..n_red]);
        let hz_t: &mut [f64] = if p_eff <= 32 {
            &mut hz_t_stack[..p_eff]
        } else {
            hz_t_heap.resize(p_eff, 0.0);
            &mut hz_t_heap[..]
        };
        compute_hz_mat_cols_l2(
            prob,
            h_diag,
            &ws.tier2.coarse_f_z[..n_red * p_eff],
            p_eff,
            hz_t,
        );
        (hz_c, &*hz_t)
    } else {
        (0.0, &[])
    };
    if !a_sigma_min_lb.is_finite() || a_sigma_min_lb <= 0.0 {
        return CoarseScreenOut::Continue(None);
    }
    let a_svd_safe = a_sigma_min_lb;
    let unit_rows = prob.k_th_norm == 0 || prob.a_th_norm_is_unit;
    let _ = eff_rcond;
    let f_red_norm = ws.pre.f_red_norm;
    let hz_rhs_sum =
        hz_c_l2 + f_red_norm + hz_t_l2.iter().sum::<f64>() + ws.pre.f_th_red_col_l2_sum;
    let row_arith_gamma = ((p_eff + 4) as f64) * f64::EPSILON;

    for r in 0..k {
        let pre = &*ws.pre;
        let act_r = ws.tier1.active_idx[r];
        let a_nrm_r = pre.a_ineq_norms[act_r].max(1e-30);
        let inv_a_scale = 1.0 / (a_svd_safe * a_nrm_r);
        let base_c = ws.tier2.coarse_g_lam[r];
        let mut norm2 = 0.0f64;
        let mut a_l1 = 0.0f64;
        let mut stat_err_sum = ws.tier2.coarse_stat_err_cols[0] * inv_a_scale;
        for t in 0..p_eff {
            let v = -ws.tier2.coarse_f_lam[r * p_eff + t];
            ws.tier2.row_tmp[t] = v;
            norm2 = fmadd(v, v, norm2);
            let av = v.abs();
            a_l1 += av;
            stat_err_sum += ws.tier2.coarse_stat_err_cols[1 + t] * inv_a_scale;
        }
        let norm = norm2.sqrt();
        let row_mag = norm.max(base_c.abs());
        let dual_phys = hz_rhs_sum / a_nrm_r;
        let dual_scale_floor = if dual_phys > 0.0 && dual_phys.is_finite() {
            dual_phys.min(1.0)
        } else {
            (1.0 / a_nrm_r).min(1.0)
        };
        let cancel_scale = row_mag.max(dual_scale_floor);
        let raw_err =
            (2.0 * stat_err_sum + row_arith_gamma * (base_c.abs() + a_l1)).max(8e-15 * row_mag);
        if !base_c.is_finite() || !a_l1.is_finite() || !raw_err.is_finite() {
            return CoarseScreenOut::Continue(None);
        }
        if base_c + (a_l1 + raw_err) * box_guard < 0.0 {
            learn_tier2_const_dual_clause(prob, ws, &mut prof, r);
            return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
        }
        if norm > 1e-14 * row_mag && norm <= 1e-14 * cancel_scale {
            return CoarseScreenOut::Continue(None);
        }
        if norm <= 1e-14 * cancel_scale || norm == 0.0 {
            if base_c + a_l1 < -raw_err {
                learn_tier2_const_dual_clause(prob, ws, &mut prof, r);
                return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
            }
            if base_c.abs() <= a_l1 + raw_err {
                any_coarse_degen = true;
            }
            continue;
        }
        let inv = 1.0 / norm;
        let b_norm = base_c * inv;
        let err_norm = raw_err * inv;
        let l1_norm = a_l1 * inv;
        if b_norm + (l1_norm + err_norm) * box_guard < 0.0 {
            learn_tier2_const_dual_clause(prob, ws, &mut prof, r);
            return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
        }
        if b_norm > l1_norm + 2.0 + err_norm {
            continue;
        }
        for &v in &ws.tier2.row_tmp[..p_eff] {
            ws.tier1.lazy.a_rows.push(v * inv);
        }
        ws.tier1.lazy.b_rhs.push(b_norm);
        ws.tier1.lazy.row_err.push(err_norm);
        ws.tier1.lazy.row_kinds.push(RowKind::Dual(act_r as u32));
    }

    append_domain_poly_rows(
        prob,
        &mut ws.tier1.lazy.a_rows,
        &mut ws.tier1.lazy.b_rhs,
        &mut ws.tier1.lazy.row_err,
        &mut ws.tier1.lazy.row_kinds,
    );
    let dual_poly_end = ws.tier1.lazy.b_rhs.len();

    // 2. Anchor-gated active-dual LP screen BEFORE `O((m - k) * n_red * p_eff)` inactive-row assembly.
    if dual_poly_end >= 2 && p_eff >= 1 {
        let zero_ok =
            (0..dual_poly_end).all(|r| ws.tier1.lazy.b_rhs[r] + ws.tier1.lazy.row_err[r] >= 1e-12);
        let anchor_ok = !zero_ok
            && facet_hint.is_some_and(|h| {
                h.theta_f.len() == p_eff
                    && h.theta_f.iter().all(|&x| x.abs() <= 1.0)
                    && (0..dual_poly_end).all(|r| {
                        let row = &ws.tier1.lazy.a_rows[r * p_eff..(r + 1) * p_eff];
                        let mut dot = 0.0f64;
                        for t in 0..p_eff {
                            dot = fmadd(row[t], h.theta_f[t], dot);
                        }
                        dot <= ws.tier1.lazy.b_rhs[r] + ws.tier1.lazy.row_err[r] - 1e-12
                    })
            });
        if !zero_ok && !anchor_ok {
            let d_lp = solve_chebyshev_ball_lp_fast_opts(
                &mut ws.cheb_scratch,
                &ws.tier1.lazy.a_rows,
                &ws.tier1.lazy.b_rhs,
                Some(&ws.tier1.lazy.row_err),
                dual_poly_end,
                p_eff,
                true,
                unit_rows,
                true,
                0.0,
            );
            if d_lp.status == ChebStatus::Infeasible || d_lp.r_upper_64 < 0.0 {
                let pre = &*ws.pre;
                if prob.l_h.is_some()
                    && pre.tier1_a_u_valid
                    && ws.cache.clause_cache.is_unit_prop_enabled()
                    && !ws.cheb_scratch.cert_rows.is_empty()
                    && ws.cache.clause_cache.learn_from_tier2_farkas(
                        prob,
                        &ws.tier1.active_idx,
                        &ws.tier2.coarse_f_lam[..k * p_eff],
                        &[],
                        &ws.cheb_scratch.cert_rows,
                        &ws.tier1.lazy.row_kinds[..dual_poly_end],
                        &pre.a_u_unit,
                        &pre.a_u_norms,
                        &pre.w_const_unit,
                        &pre.w_th_unit,
                        &pre.w_input_scale,
                        pre.eq.as_ref(),
                        ws.cache.shared_clauses.as_deref(),
                    )
                {
                    if let Some(p) = prof {
                        p.inc_counter(PruneCounter::FarkasClauseLearn);
                    }
                }
                return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
            }
        }
    }

    // 3. Coarse inactive primal rows (standard FMA without `eft_dot`).
    ws.tier2.is_active.resize(m_ineq, false);
    ws.tier2.is_active.fill(false);
    for &idx in &ws.tier1.active_idx {
        ws.tier2.is_active[idx] = true;
    }
    let z_mag = (ws.tier2.coarse_f_z[..n_red * p_eff]
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        + ws.tier2.coarse_g_z[..n_red]
            .iter()
            .map(|v| v * v)
            .sum::<f64>())
    .sqrt();
    let p_sqrt = (p_eff as f64).sqrt();

    let a_ineq_norms = &ws.pre.a_ineq_norms;
    for i in 0..m_ineq {
        if ws.tier2.is_active[i] {
            continue;
        }
        let a_row = &prob.a_ineq[i * n_red..(i + 1) * n_red];
        let mut dot_gz = 0.0f64;
        let mut dot_abs_gz = 0.0f64;
        let mut bth_inf = 0.0f64;
        for t in 0..p_eff {
            let bt = prob.b_th_ineq[i * p_eff + t];
            bth_inf = bth_inf.max(bt.abs());
            ws.tier2.row_tmp[t] = -bt;
            ws.tier2.dot_abs_fz[t] = 0.0;
        }
        for j in 0..n_red {
            let aij = a_row[j];
            if aij == 0.0 {
                continue;
            }
            let aij_abs = aij.abs();
            let gzj = ws.tier2.coarse_g_z[j];
            dot_gz = fmadd(aij, gzj, dot_gz);
            dot_abs_gz = fmadd(aij_abs, gzj.abs(), dot_abs_gz);
            let fz_row = &ws.tier2.coarse_f_z[j * p_eff..(j + 1) * p_eff];
            for t in 0..p_eff {
                let fz_jt = fz_row[t];
                ws.tier2.row_tmp[t] = fmadd(aij, fz_jt, ws.tier2.row_tmp[t]);
                ws.tier2.dot_abs_fz[t] = fmadd(aij_abs, fz_jt.abs(), ws.tier2.dot_abs_fz[t]);
            }
        }
        let b_val = prob.b_ineq[i] - dot_gz;
        let a_nrm = a_ineq_norms[i];
        let mut norm2 = 0.0f64;
        let mut a_inf = 0.0f64;
        let mut a_l1 = 0.0f64;
        let mut max_dot_abs_fz = 0.0f64;
        let mut col_err_sum = if a_nrm == 0.0 {
            0.0
        } else if ws.tier2.coarse_dz_ub[0].is_finite() {
            a_nrm * ws.tier2.coarse_dz_ub[0]
        } else {
            return CoarseScreenOut::Continue(None);
        };
        for t in 0..p_eff {
            let v = ws.tier2.row_tmp[t];
            norm2 = fmadd(v, v, norm2);
            let av = v.abs();
            a_inf = a_inf.max(av);
            a_l1 += av;
            let daf = ws.tier2.dot_abs_fz[t];
            max_dot_abs_fz = max_dot_abs_fz.max(daf);
            let dz_t = ws.tier2.coarse_dz_ub[1 + t];
            let err_t = if a_nrm == 0.0 {
                0.0
            } else if dz_t.is_finite() {
                a_nrm * dz_t
            } else {
                return CoarseScreenOut::Continue(None);
            };
            col_err_sum += err_t;
        }
        let norm = norm2.sqrt();
        let raw_z_scale = (a_nrm * z_mag)
            .max(bth_inf)
            .max(prob.b_ineq[i].abs())
            .max(a_inf)
            .max(1e-30);
        let b_raw_scale = prob.b_ineq[i].abs() + dot_abs_gz;
        let cancel_scale = raw_z_scale.max(1.0);
        let fma_b = ((n_red + 2) as f64) * f64::EPSILON * b_raw_scale;
        let fma_s = ((n_red + 2) as f64) * f64::EPSILON * p_sqrt * (max_dot_abs_fz + bth_inf);
        let raw_err = (1.5 * col_err_sum + fma_b + fma_s + 2e-15 * (norm + b_val.abs()))
            .max(16.0 * f64::EPSILON * raw_z_scale);

        if !b_val.is_finite() || !a_l1.is_finite() || !raw_err.is_finite() {
            return CoarseScreenOut::Continue(None);
        }
        if norm <= 1e-14 * cancel_scale || norm == 0.0 {
            let a_row_l1: f64 = a_row.iter().map(|v| v.abs()).sum();
            let const_err = raw_err
                .max(1.5 * fwd_coarse * a_row_l1)
                .max(64.0 * f64::EPSILON * a_nrm.max(cancel_scale));
            if b_val < -const_err {
                learn_tier2_const_inactive_clause(prob, ws, &mut prof, i);
                return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
            }
            if b_val.abs() <= const_err {
                any_coarse_degen = true;
            }
            continue;
        }
        if b_val + (a_l1 + raw_err) * box_guard < 0.0 {
            learn_tier2_const_inactive_clause(prob, ws, &mut prof, i);
            return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
        }
        let inv = 1.0 / norm;
        let b_norm = b_val * inv;
        let err_norm = raw_err * inv;
        let l1_norm = a_l1 * inv;
        if b_norm > l1_norm + 2.0 + err_norm {
            continue;
        }
        for &v in &ws.tier2.row_tmp[..p_eff] {
            ws.tier1.lazy.a_rows.push(v * inv);
        }
        ws.tier1.lazy.b_rhs.push(b_norm);
        ws.tier1.lazy.row_err.push(err_norm);
        ws.tier1.lazy.row_kinds.push(RowKind::Inactive(i as u32));
    }

    let q_poly = ws.tier1.lazy.b_rhs.len();
    let coarse_errs_ok = !tier2_rows_have_high_facet_err(
        &ws.tier1.lazy.a_rows,
        &ws.tier1.lazy.b_rhs,
        &ws.tier1.lazy.row_err,
        &ws.tier1.lazy.row_kinds,
        q_poly,
        p_eff,
        0.25 * r_cut,
    );
    if unit_rows {
        if let Some(hint) = facet_hint {
            let mut t_max = f64::INFINITY;
            for j in 0..p_eff {
                let dj = hint.normal[j];
                if dj > 1e-14 {
                    t_max = t_max.min((1.0 - hint.theta_f[j]) / dj);
                } else if dj < -1e-14 {
                    t_max = t_max.min((-1.0 - hint.theta_f[j]) / dj);
                }
            }
            for r in 0..q_poly {
                let row = &ws.tier1.lazy.a_rows[r * p_eff..(r + 1) * p_eff];
                let mut ad = 0.0f64;
                let mut af = 0.0f64;
                for t in 0..p_eff {
                    ad = fmadd(row[t], hint.normal[t], ad);
                    af = fmadd(row[t], hint.theta_f[t], af);
                }
                if ad > 1e-12 {
                    let sl = ws.tier1.lazy.b_rhs[r] - af - ws.tier1.lazy.row_err[r];
                    if sl <= 0.0 {
                        t_max = 0.0;
                        break;
                    }
                    t_max = t_max.min(sl / ad);
                }
            }
            let t_mid_hint =
                (t_max.is_finite() && t_max > 2.0 * (r_cut + eps_target)).then_some(0.5 * t_max);
            if let Some((theta_step, r_lb)) = try_unit_rows_outward_step_witness_with_tmid(
                &ws.tier1.lazy.a_rows,
                &ws.tier1.lazy.b_rhs,
                &ws.tier1.lazy.row_err,
                q_poly,
                p_eff,
                r_cut,
                eps_target,
                t_mid_hint,
                hint,
            ) {
                if !coarse_errs_ok || any_coarse_degen {
                    return CoarseScreenOut::Continue(Some(theta_step));
                }
                let kkt_res = verify_coarse_tier2_kkt_at(prob, ws, n_red, k, p_eff, &theta_step);
                if kkt_res.is_finite() && kkt_res <= 5e-10 {
                    let sys = pack_coarse_tier2_sys(ws, key, n_red, k, p_eff, false, false);
                    let cheb = ChebLpResult {
                        status: ChebStatus::Optimal,
                        center: theta_step,
                        radius: r_lb,
                        r_lower_64: r_lb,
                        r_upper_64: f64::INFINITY,
                        dual_y: Vec::new(),
                        active_rows: Vec::new(),
                        iterations: 0,
                    };
                    return CoarseScreenOut::Done(KktEvalResult::Evaluated {
                        sys,
                        cheb,
                        max_kkt_residual: kkt_res,
                    });
                }
            }
        }
    }

    let cheb = solve_chebyshev_ball_lp_fast_opts(
        &mut ws.cheb_scratch,
        &ws.tier1.lazy.a_rows,
        &ws.tier1.lazy.b_rhs,
        Some(&ws.tier1.lazy.row_err),
        q_poly,
        p_eff,
        true,
        unit_rows,
        true,
        r_cut,
    );
    if cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 < 0.0 {
        let pre = &*ws.pre;
        if prob.l_h.is_some()
            && pre.tier1_a_u_valid
            && ws.cache.clause_cache.is_unit_prop_enabled()
            && !ws.cheb_scratch.cert_rows.is_empty()
            && ws.cache.clause_cache.learn_from_tier2_farkas(
                prob,
                &ws.tier1.active_idx,
                &ws.tier2.coarse_f_lam[..k * p_eff],
                &ws.tier2.coarse_f_z[..n_red * p_eff],
                &ws.cheb_scratch.cert_rows,
                &ws.tier1.lazy.row_kinds[..q_poly],
                &pre.a_u_unit,
                &pre.a_u_norms,
                &pre.w_const_unit,
                &pre.w_th_unit,
                &pre.w_input_scale,
                pre.eq.as_ref(),
                ws.cache.shared_clauses.as_deref(),
            )
        {
            if let Some(p) = prof {
                p.inc_counter(PruneCounter::FarkasClauseLearn);
            }
        }
        return CoarseScreenOut::Done(make_infeasible_tier2_eval(key, p_eff, false, true));
    }
    let z_sliver = ZERO_SLIVER_TOL.min(0.01 * r_cut.max(0.0));
    if cheb.status == ChebStatus::Optimal
        && cheb.r_upper_64 < r_cut - eps_target
        && !(cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 > z_sliver)
    {
        if cheb.r_lower_64 <= 0.0 {
            return CoarseScreenOut::Done(make_empty_tier2_eval(key, p_eff, false, true, cheb));
        }
        if any_coarse_degen {
            return CoarseScreenOut::Continue(None);
        }
        let sys = pack_coarse_tier2_sys(ws, key, n_red, k, p_eff, false, false);
        return CoarseScreenOut::Done(KktEvalResult::Evaluated {
            sys,
            cheb,
            max_kkt_residual: 0.0,
        });
    }
    if coarse_errs_ok
        && !any_coarse_degen
        && cheb.status == ChebStatus::Optimal
        && cheb.r_lower_64 >= r_cut
        && cheb.center.len() == p_eff
    {
        let kkt_res = verify_coarse_tier2_kkt_at(prob, ws, n_red, k, p_eff, &cheb.center);
        if kkt_res.is_finite() && kkt_res <= 5e-10 {
            let sys = pack_coarse_tier2_sys(ws, key, n_red, k, p_eff, false, false);
            return CoarseScreenOut::Done(KktEvalResult::Evaluated {
                sys,
                cheb,
                max_kkt_residual: kkt_res,
            });
        }
    }
    let coarse_center = if cheb.status == ChebStatus::Optimal
        && cheb.r_upper_64 >= r_cut
        && cheb.center.len() == p_eff
    {
        Some(cheb.center)
    } else {
        None
    };
    CoarseScreenOut::Continue(coarse_center)
}

/// Explicit 3-state result of nominal (`row_err = None`) Chebyshev ball certification on `sys`:
/// distinguishes certified `Optimal` / `Infeasible` from LP numerical failure (`Failed`) so
/// `NumericalError` / `AmbiguousConstantRow` is never conflated with nominal infeasibility.
#[derive(Clone, Debug)]
pub(crate) enum NominalBall {
    Optimal {
        center: CenterVec,
        r_nom: f64,
        r_hi: f64,
    },
    Infeasible,
    Failed,
}

/// Solve nominal (`row_err = None`) Chebyshev ball LP on `sys` and classify into [`NominalBall`].
/// Only `ChebStatus::Optimal` supplies a certified nominal upper bound `r_hi` (never fabricated
/// from a single-point lower bound); `NumericalError` / `AmbiguousConstantRow` return `Failed`.
pub(crate) fn compute_nominal_ball_on_sys(
    sys: &KktSystem,
    cheb: &ChebLpResult,
    p_eff: usize,
) -> NominalBall {
    let mut c_nom =
        solve_chebyshev_ball_lp(&sys.a_rows, &sys.b_rhs, None, sys.q_rows, p_eff, false);
    let mut r_ch = f64::NEG_INFINITY;
    let cheb_pt_valid = cheb.center.len() == p_eff && cheb.center.iter().all(|v| v.is_finite());
    if cheb_pt_valid {
        let s_ch = crate::kkt_polish::min_nominal_slack_on_sys(sys, &cheb.center);
        if s_ch.is_finite() && cheb.radius.is_finite() {
            r_ch = cheb.radius.min(s_ch);
        }
    }
    match c_nom.status {
        ChebStatus::Optimal => {
            let zero_err = vec![0.0f64; sys.q_rows];
            crate::kkt_polish::tighten_cheb_r_upper_slices(
                &sys.a_rows,
                &sys.b_rhs,
                &zero_err,
                sys.q_rows,
                p_eff,
                &mut c_nom,
            );
            if !c_nom.r_upper_64.is_finite() {
                return NominalBall::Failed;
            }
            let c_nom_valid =
                c_nom.center.len() == p_eff && c_nom.center.iter().all(|v| v.is_finite());
            let r_nom_lp = if c_nom_valid && c_nom.radius.is_finite() {
                let s_nom = crate::kkt_polish::min_nominal_slack_on_sys(sys, &c_nom.center);
                if s_nom.is_finite() {
                    c_nom.radius.min(s_nom)
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                f64::NEG_INFINITY
            };
            if cheb_pt_valid
                && r_ch.is_finite()
                && r_ch > 0.0
                && (!r_nom_lp.is_finite() || r_ch > r_nom_lp)
            {
                return NominalBall::Optimal {
                    center: cheb.center.clone(),
                    r_nom: r_ch,
                    r_hi: c_nom.r_upper_64.max(r_ch),
                };
            }
            if c_nom_valid && r_nom_lp.is_finite() && r_nom_lp > 0.0 {
                return NominalBall::Optimal {
                    center: c_nom.center,
                    r_nom: r_nom_lp,
                    r_hi: c_nom.r_upper_64.max(r_nom_lp),
                };
            }
            if c_nom.r_upper_64 <= 0.0 {
                return NominalBall::Infeasible;
            }
            NominalBall::Optimal {
                center: if c_nom_valid {
                    c_nom.center
                } else {
                    CenterVec::zeros(0)
                },
                r_nom: 0.0,
                r_hi: c_nom.r_upper_64,
            }
        }
        ChebStatus::Infeasible => {
            if cheb_pt_valid && r_ch.is_finite() && r_ch > 0.0 {
                // Contradiction between LP infeasibility and a strictly interior point: fail closed.
                NominalBall::Failed
            } else {
                NominalBall::Infeasible
            }
        }
        ChebStatus::NumericalError | ChebStatus::AmbiguousConstantRow { .. } => NominalBall::Failed,
    }
}

/// Profiled Tier-2 unwhitened QR-nullspace (+ saddle-point fallback) KKT evaluator using `ws.active_idx_buf`.
pub(crate) fn evaluate_tier2_unwhitened_prof(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    eps_target: f64,
    facet_hint: Option<FacetHint<'_>>,
    ws: &mut KktWorkspace,
    prof: Option<&mut PhaseProfiler>,
) -> KktEvalResult {
    evaluate_tier2_unwhitened_prof_opts(prob, key, r_cut, eps_target, facet_hint, false, ws, prof)
}

/// Strictly history-independent Tier-2 evaluator for `evaluate_canonical_full_domain`
/// (skips stateful `coarse_attempts`/`coarse_hits`/`coarse_skips` circuit breaker, skips
/// lazy Stage-B `sub_center` witness shortcuts, and forces cold `PackedChebBasis::empty()`
/// over canonical ascending rows so `theta_canon(A)` is bit-exact across leaves & threads).
pub(crate) fn evaluate_tier2_canonical_prof(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    eps_target: f64,
    ws: &mut KktWorkspace,
    prof: Option<&mut PhaseProfiler>,
) -> KktEvalResult {
    evaluate_tier2_unwhitened_prof_opts(prob, key, r_cut, eps_target, None, true, ws, prof)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_tier2_unwhitened_prof_opts(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    eps_target: f64,
    facet_hint: Option<FacetHint<'_>>,
    canonical_deterministic: bool,
    ws: &mut KktWorkspace,
    mut prof: Option<&mut PhaseProfiler>,
) -> KktEvalResult {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = ws.tier1.active_idx.len();
    let a_svd_ratio = match factor_tier2_qr_a_with_circuits_ws(
        prob,
        Some(&ws.pre.a_ineq_norms),
        &ws.tier1.active_idx,
        true,
        1e-13,
        &mut ws.tier2,
        Some((
            &mut ws.cache.licq_circuits64,
            &mut ws.cache.licq_circuits_compact,
        )),
    ) {
        Ok(ratio) => ratio,
        Err(recorded) => {
            ws.publish_local_licq(recorded);
            return KktEvalResult::StructuralLicq;
        }
    };
    let exact_a_svd_opt = ws.tier2.last_exact_a_svd;
    let a_sigma_min_lb = ws.tier2.last_a_sigma_min_lb;

    let mut esc = Tier2EscalationState {
        tried_saddle: false,
        tried_nullspace: false,
        tried_dd: false,
    };
    let mut coarse_center_hint: Option<CenterVec> = None;
    let mut laws = if k == 0 {
        match solve_tier2_unconstrained_ws(prob, ws) {
            Ok(l) => l,
            Err(reason) => {
                return KktEvalResult::NumericalError(format!(
                    "unwhitened unconstrained KKT failed (n={n_red}): {reason}"
                ));
            }
        }
    } else if prob.cond_h < 1e13 {
        esc.tried_nullspace = true;
        let ns_res = match factor_tier2_qr_h22_ws(prob, k, a_svd_ratio, &mut ws.tier2) {
            Ok(fac) => {
                if !canonical_deterministic {
                    let fwd_coarse =
                        32.0 * ((n_red + p_eff) as f64) * f64::EPSILON / fac.eff_rcond.max(1e-15);
                    let coarse_paused = ws.tier2.coarse_attempts >= 32
                        && ws.tier2.coarse_hits.saturating_mul(16) < ws.tier2.coarse_attempts;
                    let probe_now = if coarse_paused {
                        ws.tier2.coarse_skips = ws.tier2.coarse_skips.saturating_add(1);
                        if ws.tier2.coarse_skips >= 64 {
                            ws.tier2.coarse_skips = 0;
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    };
                    if fwd_coarse <= 5e-2 && probe_now {
                        ws.tier2.coarse_attempts = ws.tier2.coarse_attempts.saturating_add(1);
                        if let Ok(fc) = solve_kkt_qr_nullspace_coarse_ws(prob, &fac, ws) {
                            match try_screen_tier2_coarse_ws(
                                prob,
                                key,
                                fc,
                                fac.a_sigma_min_lb,
                                fac.eff_rcond,
                                r_cut,
                                eps_target,
                                facet_hint,
                                ws,
                                prof.as_deref_mut(),
                            ) {
                                CoarseScreenOut::Done(early_res) => {
                                    if coarse_paused {
                                        ws.tier2.coarse_attempts = 1;
                                        ws.tier2.coarse_hits = 1;
                                    } else {
                                        ws.tier2.coarse_hits =
                                            ws.tier2.coarse_hits.saturating_add(1);
                                    }
                                    return early_res;
                                }
                                CoarseScreenOut::Continue(cc) => coarse_center_hint = cc,
                            }
                        }
                    }
                }
                solve_kkt_qr_nullspace_from_factors_ws(prob, &fac, ws)
            }
            Err(e) => Err(e),
        };
        match ns_res {
            Ok(l) => l,
            Err(ns_err) => {
                esc.tried_saddle = true;
                match solve_tier2_saddle_ws(prob, a_svd_ratio, ws) {
                    Ok(l) => l,
                    Err(sp_err) => {
                        return classify_tier2_near_licq_or_err(
                            prob,
                            ws,
                            exact_a_svd_opt,
                            r_cut,
                            format!(
                                "QR-nullspace & saddle KKT failed (n={n_red}, k={k}, a_svd={a_svd_ratio:.3e}): {ns_err}; {sp_err}"
                            ),
                        );
                    }
                }
            }
        }
    } else {
        esc.tried_saddle = true;
        match solve_tier2_saddle_ws(prob, a_svd_ratio, ws) {
            Ok(l) => l,
            Err(sp_err) => {
                esc.tried_nullspace = true;
                match solve_kkt_qr_nullspace_ws(prob, a_svd_ratio, ws) {
                    Ok(l) => l,
                    Err(ns_err) => {
                        return classify_tier2_near_licq_or_err(
                            prob,
                            ws,
                            exact_a_svd_opt,
                            r_cut,
                            format!(
                                "saddle & QR-nullspace KKT failed (n={n_red}, k={k}, a_svd={a_svd_ratio:.3e}): {sp_err}; {ns_err}"
                            ),
                        );
                    }
                }
            }
        }
    };

    let mut tried_recenter_hrep = false;
    let mut tried_gray_local_anchor = false;
    let mut anchor_data: Option<(CenterVec, Vec<f64>, Vec<f64>, f64, f64, Option<Vec<f64>>)> = None;
    let mut prebuilt_sys: Option<(KktSystem, bool)> = None;
    loop {
        let exact_ref = anchor_data
            .as_ref()
            .map(|(apt, zc, lc, z_fwd_apt, fwd_apt, rad_opt)| ExactAnchor {
                apt: apt.as_slice(),
                zc: zc.as_slice(),
                lc: lc.as_slice(),
                fwd_apt: *fwd_apt,
                z_fwd_apt: *z_fwd_apt,
                rad: rad_opt.as_deref(),
            });
        let (mut sys, const_infeas) = if let Some(pair) = prebuilt_sys.take() {
            pair
        } else if !canonical_deterministic
            && exact_ref.is_none()
            && prob.m_ineq.saturating_sub(k) >= 64
        {
            match try_lazy_tier2_stage_b_ws(prob, key, &laws, r_cut, eps_target, ws, &mut prof) {
                LazyStageBOut::EarlyDone(early_res) => {
                    ws.tier2.recycle_laws(laws);
                    return early_res;
                }
                LazyStageBOut::Ready {
                    sys,
                    const_infeas,
                    sub_center,
                } => {
                    if coarse_center_hint.is_none() {
                        coarse_center_hint = sub_center;
                    }
                    (sys, const_infeas)
                }
            }
        } else {
            assemble_tier2_system_ws(prob, key, &laws, exact_ref, ws)
        };
        if canonical_deterministic {
            sys.set_warm_basis(empqp_core::lp::PackedChebBasis::empty());
        }
        sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
        if const_infeas {
            learn_tier2_const_infeas_from_last_kind(prob, ws, &mut prof);
            let cheb = ChebLpResult {
                status: ChebStatus::Infeasible,
                center: CenterVec::new(),
                radius: -1.0,
                r_lower_64: f64::NEG_INFINITY,
                r_upper_64: -1.0,
                dual_y: Vec::new(),
                active_rows: Vec::new(),
                iterations: 0,
            };
            return KktEvalResult::Evaluated {
                sys,
                cheb,
                max_kkt_residual: 0.0,
            };
        }

        let unit_rows = prob.k_th_norm == 0 || prob.a_th_norm_is_unit;
        let mut cheb = if let Some(cc) = coarse_center_hint.take() {
            if let Some(wit) = try_certify_tier2_center_witness(&sys, cc, r_cut) {
                wit
            } else {
                solve_cheb_lp_sys(&mut ws.cheb_scratch, &sys, unit_rows, r_cut)
            }
        } else {
            solve_cheb_lp_sys(&mut ws.cheb_scratch, &sys, unit_rows, r_cut)
        };
        match cheb.status {
            ChebStatus::NumericalError => {
                if esc.try_escalate(
                    prob,
                    key,
                    a_svd_ratio,
                    k,
                    anchor_data.as_ref().map(|(apt, ..)| apt.as_slice()),
                    true,
                    &mut laws,
                    &mut prebuilt_sys,
                    ws,
                ) {
                    ws.recycle_sys(sys);
                    continue;
                }
                let mut any_nonfinite = false;
                let mut max_b_abs = 0.0f64;
                let mut max_err = 0.0f64;
                for &v in &sys.a_rows {
                    if !v.is_finite() {
                        any_nonfinite = true;
                        break;
                    }
                }
                for &b in &sys.b_rhs {
                    if !b.is_finite() {
                        any_nonfinite = true;
                    } else {
                        max_b_abs = max_b_abs.max(b.abs());
                    }
                }
                for &e in &sys.row_err_norm {
                    if !e.is_finite() {
                        any_nonfinite = true;
                    } else {
                        max_err = max_err.max(e);
                    }
                }
                let q_rows = sys.q_rows;
                let diag_rcond = laws.diag_rcond;
                let lp_iters = cheb.iterations;
                ws.recycle_sys(sys);
                ws.tier2.recycle_laws(laws);
                return classify_tier2_near_licq_or_err(
                    prob,
                    ws,
                    exact_a_svd_opt,
                    r_cut,
                    format!(
                        "Chebyshev LP failed numerically on Tier-2 active set (k={k}, q_rows={q_rows}, a_svd_ratio={a_svd_ratio:.3e}, diag_rcond={diag_rcond:.3e}, lp_iters={lp_iters}, any_nonfinite={any_nonfinite}, max_b_abs={max_b_abs:.3e}, max_err={max_err:.3e})"
                    ),
                );
            }
            ChebStatus::AmbiguousConstantRow { row_idx } => {
                if esc.try_escalate(
                    prob,
                    key,
                    a_svd_ratio,
                    k,
                    anchor_data.as_ref().map(|(apt, ..)| apt.as_slice()),
                    true,
                    &mut laws,
                    &mut prebuilt_sys,
                    ws,
                ) {
                    ws.recycle_sys(sys);
                    continue;
                }
                ws.recycle_sys(sys);
                ws.tier2.recycle_laws(laws);
                return classify_tier2_near_licq_or_err(
                    prob,
                    ws,
                    exact_a_svd_opt,
                    r_cut,
                    format!("unresolved ambiguous constant row {row_idx} on Tier-2"),
                );
            }
            ChebStatus::Infeasible => {
                learn_tier2_lp_clause(
                    prob,
                    ws,
                    &mut prof,
                    &laws.f_lam,
                    &laws.f_z_red,
                    &sys.row_kinds,
                );
                return KktEvalResult::Evaluated {
                    sys,
                    cheb,
                    max_kkt_residual: 0.0,
                };
            }
            ChebStatus::Optimal if cheb.r_upper_64 < 0.0 => {
                learn_tier2_lp_clause(
                    prob,
                    ws,
                    &mut prof,
                    &laws.f_lam,
                    &laws.f_z_red,
                    &sys.row_kinds,
                );
                return KktEvalResult::Evaluated {
                    sys,
                    cheb,
                    max_kkt_residual: 0.0,
                };
            }
            ChebStatus::Optimal => {}
        }

        // Antiparallel inactive-slab width bound (`a_j = -alpha * a_i`, `alpha > 0`).
        if prob.rank_eq == 0
            && cheb.r_lower_64 < r_cut
            && cheb.r_upper_64 >= r_cut - eps_target
            && prob.collinear_cliques.len() == prob.m_ineq
        {
            let max_fwd_col = laws.z_fwd_cols.iter().copied().fold(0.0f64, f64::max);
            let mut fz_col_l2_stack = [0.0f64; 32];
            let mut fz_col_l2_heap = Vec::new();
            let fz_col_l2: &mut [f64] = if p_eff <= 32 {
                &mut fz_col_l2_stack[..p_eff]
            } else {
                fz_col_l2_heap.resize(p_eff, 0.0);
                &mut fz_col_l2_heap[..]
            };
            for t in 0..p_eff {
                let mut col2 = 0.0f64;
                for l in 0..n_red {
                    let v = laws.f_z_red[l * p_eff + t];
                    col2 = fmadd(v, v, col2);
                }
                fz_col_l2[t] = col2.sqrt();
            }
            for i in 0..prob.m_ineq {
                if key.contains(i) || prob.collinear_cliques[i].is_empty() {
                    continue;
                }
                let ai = &prob.a_ineq[i * n_red..(i + 1) * n_red];
                let ai_nrm = ai.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
                if ai_nrm <= 1e-14 {
                    continue;
                }
                let ai_l1 = ai.iter().fold(0.0f64, |s, &v| s + v.abs());
                let ai_norm_bound = ai_l1.max(ai_nrm);
                for &(j, sgn) in &prob.collinear_cliques[i] {
                    if j <= i || sgn != -1 || key.contains(j) {
                        continue;
                    }
                    let aj_nrm = prob.a_ineq[j * n_red..(j + 1) * n_red]
                        .iter()
                        .fold(0.0f64, |s, &v| fmadd(v, v, s))
                        .sqrt();
                    if aj_nrm <= 1e-14 {
                        continue;
                    }
                    let inv_alpha = ai_nrm / aj_nrm;
                    let mut w_nrm2 = 0.0f64;
                    let mut bth_sum_l1 = 0.0f64;
                    let mut eps_f = 0.0f64;
                    for t in 0..p_eff {
                        let mut af_t = 0.0f64;
                        let mut abs_af_t = 0.0f64;
                        for l in 0..n_red {
                            let f_lt = laws.f_z_red[l * p_eff + t];
                            af_t = fmadd(ai[l], f_lt, af_t);
                            abs_af_t = fmadd(ai[l].abs(), f_lt.abs(), abs_af_t);
                        }
                        let bti = prob.b_th_ineq[i * p_eff + t];
                        let btj = prob.b_th_ineq[j * p_eff + t] * inv_alpha;
                        let wt = 2.0 * af_t - bti + btj;
                        w_nrm2 = fmadd(wt, wt, w_nrm2);
                        bth_sum_l1 += (bti + btj).abs();
                        eps_f += max_fwd_col * ai_norm_bound * (1.0 + fz_col_l2[t])
                            + 4.0
                                * ((n_red + 2) as f64)
                                * f64::EPSILON
                                * (abs_af_t + bti.abs() + btj.abs());
                    }
                    let denom = w_nrm2.sqrt() - 2.0 * eps_f;
                    if denom > 1e-12 {
                        let numer = (prob.b_ineq[i] + inv_alpha * prob.b_ineq[j]) + bth_sum_l1;
                        let pad = ((4 * n_red + 16) as f64)
                            * f64::EPSILON
                            * (prob.b_ineq[i].abs()
                                + inv_alpha * prob.b_ineq[j].abs()
                                + bth_sum_l1
                                + 1.0);
                        let r_slab_ub = (numer + pad) / denom;
                        if r_slab_ub.is_finite() && r_slab_ub < cheb.r_upper_64 {
                            cheb.r_upper_64 = r_slab_ub;
                            if cheb.r_upper_64 < 0.0 {
                                cheb.status = ChebStatus::Infeasible;
                                ws.tier2.recycle_laws(laws);
                                return KktEvalResult::Evaluated {
                                    sys,
                                    cheb,
                                    max_kkt_residual: 0.0,
                                };
                            }
                        }
                    }
                }
            }
        }

        // Cold gray-band tightening (`r_lower_64 < r_cut <= r_upper_64`).
        // Layer 1a: exact EFT-IR slice upper-bound tightening before outer LP.
        let mut outer_center_opt: Option<CenterVec> = None;
        if cheb.r_lower_64 < r_cut && cheb.r_upper_64 >= r_cut - eps_target {
            crate::kkt_polish::tighten_cheb_r_upper_slices(
                &sys.a_rows,
                &sys.b_rhs,
                &sys.row_err_norm,
                sys.q_rows,
                p_eff,
                &mut cheb,
            );
            if cheb.r_upper_64 < 0.0 {
                ws.cheb_scratch.cert_rows.clear();
                for (row_idx, &yi) in cheb.dual_y.iter().enumerate() {
                    if yi.is_finite() && yi > 0.0 && row_idx < sys.row_kinds.len() {
                        ws.cheb_scratch.cert_rows.push((row_idx as u32, yi));
                    }
                }
                learn_tier2_lp_clause(
                    prob,
                    ws,
                    &mut prof,
                    &laws.f_lam,
                    &laws.f_z_red,
                    &sys.row_kinds,
                );
                cheb.status = ChebStatus::Infeasible;
                ws.tier2.recycle_laws(laws);
                return KktEvalResult::Evaluated {
                    sys,
                    cheb,
                    max_kkt_residual: 0.0,
                };
            }
        }
        if cheb.r_lower_64 < r_cut && cheb.r_upper_64 >= r_cut - eps_target {
            let mut b_outer = Vec::with_capacity(sys.q_rows);
            let mut norms_q = Vec::with_capacity(sys.q_rows);
            for i in 0..sys.q_rows {
                let nrm = sys.a_rows[i * p_eff..(i + 1) * p_eff]
                    .iter()
                    .fold(0.0f64, |acc, &v| fmadd(v, v, acc))
                    .sqrt();
                norms_q.push(nrm);
                b_outer.push(sys.b_rhs[i] + nrm * pos_fail_closed(sys.row_err_norm[i]));
            }
            let mut outer_cheb =
                solve_chebyshev_ball_lp(&sys.a_rows, &b_outer, None, sys.q_rows, p_eff, false);
            match outer_cheb.status {
                ChebStatus::Infeasible => {
                    if outer_cheb.r_upper_64 < cheb.r_upper_64 {
                        cheb.r_upper_64 = outer_cheb.r_upper_64;
                    }
                    if cheb.r_upper_64 < 0.0 {
                        ws.cheb_scratch.cert_rows.clear();
                        for (row_idx, &yi) in outer_cheb.dual_y.iter().enumerate() {
                            if yi.is_finite() && yi > 0.0 && row_idx < sys.row_kinds.len() {
                                ws.cheb_scratch.cert_rows.push((row_idx as u32, yi));
                            }
                        }
                        learn_tier2_lp_clause(
                            prob,
                            ws,
                            &mut prof,
                            &laws.f_lam,
                            &laws.f_z_red,
                            &sys.row_kinds,
                        );
                        cheb.status = ChebStatus::Infeasible;
                        ws.tier2.recycle_laws(laws);
                        return KktEvalResult::Evaluated {
                            sys,
                            cheb,
                            max_kkt_residual: 0.0,
                        };
                    }
                }
                ChebStatus::Optimal => {
                    let mut sp_a = Vec::new();
                    let mut sp_b = Vec::new();
                    let mut sp_n = Vec::new();
                    let mut sp_e = Vec::new();
                    let mut sp_y = Vec::new();
                    for (i, &yi) in outer_cheb.dual_y.iter().enumerate() {
                        if yi > 0.0 && norms_q[i] > 0.0 {
                            sp_a.extend_from_slice(&sys.a_rows[i * p_eff..(i + 1) * p_eff]);
                            sp_b.push(sys.b_rhs[i]);
                            sp_n.push(norms_q[i]);
                            sp_e.push(pos_fail_closed(sys.row_err_norm[i]));
                            sp_y.push(yi);
                        }
                    }
                    if !sp_y.is_empty() {
                        if let Some(r_up_tight) = cert_below_from_y_f64(
                            &sp_a,
                            &sp_b,
                            &sp_n,
                            &sp_e,
                            sp_y.len(),
                            p_eff,
                            &sp_y,
                        ) {
                            if r_up_tight < cheb.r_upper_64 {
                                cheb.r_upper_64 = r_up_tight;
                                cheb.dual_y = outer_cheb.dual_y.clone();
                                cheb.active_rows = outer_cheb.active_rows.clone();
                            }
                        }
                    }
                    // Also refine `r_upper_64` directly from `outer_cheb.active_rows` with EFT-IR.
                    if outer_cheb.active_rows.len() == p_eff + 1 {
                        outer_cheb.r_upper_64 = cheb.r_upper_64;
                        outer_cheb.radius = cheb.radius.min(outer_cheb.radius);
                        crate::kkt_polish::tighten_cheb_r_upper_slices(
                            &sys.a_rows,
                            &sys.b_rhs,
                            &sys.row_err_norm,
                            sys.q_rows,
                            p_eff,
                            &mut outer_cheb,
                        );
                        if outer_cheb.r_upper_64 < cheb.r_upper_64 {
                            cheb.r_upper_64 = outer_cheb.r_upper_64;
                            cheb.dual_y = outer_cheb.dual_y;
                            cheb.active_rows = outer_cheb.active_rows;
                        }
                    }
                    if cheb.r_upper_64 < 0.0 {
                        cheb.status = ChebStatus::Infeasible;
                        ws.tier2.recycle_laws(laws);
                        return KktEvalResult::Evaluated {
                            sys,
                            cheb,
                            max_kkt_residual: 0.0,
                        };
                    }
                    if cheb.radius <= 0.0 && outer_cheb.radius > 0.0 {
                        outer_center_opt = Some(outer_cheb.center);
                    }
                }
                _ => {}
            }
        }

        let mut kkt_res = 0.0f64;
        if cheb.r_upper_64 >= r_cut {
            // Layer 1b (post-DD, non-strict only): inspect nominal (`row_err = None`) Chebyshev
            // ball so tiny-gradient rows with huge `err_norm = raw_err / norm` neither mask a
            // clean nominal interior nor force KKT verification onto an error-bloated infeasible
            // `outer_center_opt`. Gated on `!ws.strict_radius_cut` to preserve exact v1.0.0 behavior.
            let mut nom_ball_opt: Option<NominalBall> = None;
            if !ws.strict_radius_cut && esc.tried_dd && cheb.r_lower_64 < r_cut {
                nom_ball_opt = Some(compute_nominal_ball_on_sys(&sys, &cheb, p_eff));
            }
            let check_pt_vec = match nom_ball_opt {
                Some(NominalBall::Optimal {
                    ref center, r_nom, ..
                }) if r_nom > 0.0
                    && center.len() == p_eff
                    && (outer_center_opt.is_some()
                        || cheb.radius <= 0.0
                        || cheb.center.len() != p_eff) =>
                {
                    center.clone()
                }
                _ => outer_center_opt
                    .clone()
                    .unwrap_or_else(|| cheb.center.clone()),
            };
            let mut best_det = ws.check_orig_kkt_detail(prob, &sys, &check_pt_vec);
            kkt_res = best_det.max_scaled;
            if !kkt_res.is_finite() || kkt_res > 1e-9 {
                if esc.tried_dd {
                    if let Some((dd_sys, dd_laws, dd_infeas)) =
                        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(
                            prob,
                            key,
                            a_svd_ratio,
                            Some(&check_pt_vec),
                            ws,
                        )
                    {
                        if dd_infeas {
                            learn_tier2_const_infeas_from_last_kind(prob, ws, &mut prof);
                            ws.recycle_sys(sys);
                            laws = dd_laws;
                            cheb.status = ChebStatus::Infeasible;
                            cheb.radius = -1.0;
                            cheb.r_lower_64 = f64::NEG_INFINITY;
                            cheb.r_upper_64 = -1.0;
                            ws.tier2.recycle_laws(laws);
                            return KktEvalResult::Evaluated {
                                sys: dd_sys,
                                cheb,
                                max_kkt_residual: 0.0,
                            };
                        }
                        let det_dd = ws.check_orig_kkt_detail(prob, &dd_sys, &check_pt_vec);
                        if det_dd.max_scaled.is_finite() && det_dd.max_scaled < kkt_res {
                            best_det = det_dd;
                        }
                        if det_dd.max_scaled.is_finite() && det_dd.max_scaled <= 1e-9 {
                            ws.recycle_sys(sys);
                            sys = dd_sys;
                            sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
                            laws = dd_laws;
                            kkt_res = det_dd.max_scaled;
                        } else {
                            ws.recycle_sys(dd_sys);
                            ws.tier2.recycle_laws(dd_laws);
                        }
                    }
                } else if let Some((zc, lc, z_fwd_apt, fwd_apt)) =
                    reanchor_tier2_laws_at_center_with_fwd(prob, &mut sys, &check_pt_vec, ws)
                {
                    let det2 = ws.check_orig_kkt_detail(prob, &sys, &check_pt_vec);
                    if det2.max_scaled.is_finite() && det2.max_scaled < kkt_res {
                        best_det = det2;
                    }
                    if det2.max_scaled.is_finite() && det2.max_scaled <= 1e-9 {
                        kkt_res = det2.max_scaled;
                    } else if !tried_recenter_hrep
                        && (det2.dual > 1e-9 || det2.primal > 1e-9 || det2.stationarity > 1e-9)
                    {
                        tried_recenter_hrep = true;
                        anchor_data = Some((check_pt_vec, zc, lc, z_fwd_apt, fwd_apt, None));
                        ws.recycle_sys(sys);
                        continue;
                    }
                }
            }
            let outer_slack_only = (outer_center_opt.is_some()
                || (!ws.strict_radius_cut
                    && matches!(nom_ball_opt, Some(NominalBall::Infeasible))))
                && cheb.r_lower_64 < r_cut
                && best_det.stationarity.is_finite()
                && best_det.comp.is_finite()
                && best_det.stationarity <= 1e-9
                && best_det.comp <= 1e-9;
            if (!kkt_res.is_finite() || kkt_res > 1e-9) && !outer_slack_only {
                let allow_dd = true;
                if esc.try_escalate(
                    prob,
                    key,
                    a_svd_ratio,
                    k,
                    Some(&check_pt_vec),
                    allow_dd,
                    &mut laws,
                    &mut prebuilt_sys,
                    ws,
                ) {
                    ws.recycle_sys(sys);
                    continue;
                }
                ws.recycle_sys(sys);
                return classify_tier2_near_licq_or_err(
                    prob,
                    ws,
                    exact_a_svd_opt,
                    r_cut,
                    format!(
                        "Tier-2/EFT-IR KKT residual {kkt_res:.3e} exceeds 1e-9 (p={:.3e}, d={:.3e}, s={:.3e}, c={:.3e}, rcond={:.3e})",
                        best_det.primal,
                        best_det.dual,
                        best_det.stationarity,
                        best_det.comp,
                        laws.diag_rcond
                    ),
                );
            }
            if cheb.r_lower_64 < r_cut {
                let max_basis_err = cheb
                    .active_rows
                    .iter()
                    .filter_map(|&ar| sys.row_err_norm.get(ar).copied())
                    .fold(0.0f64, max_fail_closed);
                // Any active set whose certified `[r_lower_64, r_upper_64]` straddles `r_cut`
                // escalates all the way through 106-bit `Dd` before final classification, so both
                // strict and default modes share the exact same certified post-DD radius interval.
                let _ = eps_target;
                if !tried_gray_local_anchor && !esc.tried_dd {
                    tried_gray_local_anchor = true;
                    let rad = bound_outer_poly_rad_from_apt(&sys, &check_pt_vec);
                    if let Some((zc, lc, z_fwd_apt, fwd_apt)) =
                        reanchor_tier2_laws_at_center_with_fwd(prob, &mut sys, &check_pt_vec, ws)
                    {
                        anchor_data = Some((check_pt_vec, zc, lc, z_fwd_apt, fwd_apt, Some(rad)));
                        ws.recycle_sys(sys);
                        continue;
                    }
                }
                if esc.try_escalate(
                    prob,
                    key,
                    a_svd_ratio,
                    k,
                    Some(&check_pt_vec),
                    max_basis_err.is_finite(),
                    &mut laws,
                    &mut prebuilt_sys,
                    ws,
                ) {
                    ws.recycle_sys(sys);
                    continue;
                }
                if !ws.strict_radius_cut
                    && esc.tried_dd
                    && !outer_slack_only
                    && kkt_res.is_finite()
                    && kkt_res <= 1e-9
                    && cheb.r_lower_64 >= 0.5 * r_cut
                    && max_basis_err.is_finite()
                    && max_basis_err <= 1e-2 * r_cut
                {
                    sys.ambiguous_radius_kept = true;
                } else {
                    // Layer 2: Safe continuation when `!ws.strict_radius_cut` after 106-bit DD
                    // has already been attempted. Case C (KKT > 1e-9) still fails closed.
                    // Margin `r_cut - 5e-9` leaves `5e-9` headroom for `a_norm -> a_orig -> a_norm`
                    // round-trip rounding against `empqp-verify`'s `min_norm_radius - 1e-8` gate.
                    if !ws.strict_radius_cut && esc.tried_dd {
                        let r_cut_keep_lb = r_cut - 5e-9_f64.min(0.05 * r_cut);
                        let nom_ball = nom_ball_opt
                            .unwrap_or_else(|| compute_nominal_ball_on_sys(&sys, &cheb, p_eff));
                        match nom_ball {
                            NominalBall::Optimal {
                                center: nom_c,
                                r_nom,
                                r_hi: nom_r_hi,
                            } => {
                                if nom_r_hi >= r_cut_keep_lb {
                                    // Case A: nominal feasible with `r_nom > 0`, certified
                                    // `nom_r_hi >= r_cut - 5e-9`, and original-space KKT `<= 1e-9`
                                    // -> keep-biased Region (counted transactionally on commit).
                                    if r_nom > 0.0 && nom_c.len() == p_eff {
                                        let nom_det = ws.check_orig_kkt_detail(prob, &sys, &nom_c);
                                        if nom_det.max_scaled.is_finite()
                                            && nom_det.max_scaled <= 1e-9
                                        {
                                            cheb.center = nom_c;
                                            cheb.radius = r_nom;
                                            cheb.r_lower_64 = cheb.r_lower_64.min(r_nom);
                                            sys.ambiguous_radius_kept = true;
                                            ws.tier2.recycle_laws(laws);
                                            return KktEvalResult::Evaluated {
                                                sys,
                                                cheb,
                                                max_kkt_residual: nom_det.max_scaled,
                                            };
                                        }
                                    }
                                } else {
                                    // Case B1: nominal LP certified `nom_r_hi < r_cut - 5e-9`
                                    // (only error-inflated `r_upper` crossed `r_cut`). Verify
                                    // stationarity & complementarity `<= 1e-9`, then demote to
                                    // `ZeroOrSubEps` so parent outward ray-rescue jumps over
                                    // the sliver cleanly without dropping neighbors.
                                    let det_b = if nom_c.len() == p_eff
                                        && nom_c.iter().all(|v| v.is_finite())
                                    {
                                        ws.check_orig_kkt_detail(prob, &sys, &nom_c)
                                    } else {
                                        best_det
                                    };
                                    if det_b.stationarity.is_finite()
                                        && det_b.comp.is_finite()
                                        && det_b.stationarity <= 1e-9
                                        && det_b.comp <= 1e-9
                                    {
                                        cheb.r_upper_64 = (0.5 * r_cut).max(0.0);
                                        cheb.r_lower_64 = cheb.r_lower_64.min(0.0);
                                        cheb.radius = 0.0;
                                        ws.n_ambiguous_radius_thin += 1;
                                        ws.tier2.recycle_laws(laws);
                                        return KktEvalResult::Evaluated {
                                            sys,
                                            cheb,
                                            max_kkt_residual: 0.0,
                                        };
                                    }
                                }
                            }
                            NominalBall::Infeasible => {
                                // Case B2: nominal LP certified `Infeasible` while stationarity
                                // & complementarity are `<= 1e-9` -> demote to `ZeroOrSubEps`.
                                if best_det.stationarity.is_finite()
                                    && best_det.comp.is_finite()
                                    && best_det.stationarity <= 1e-9
                                    && best_det.comp <= 1e-9
                                {
                                    cheb.r_upper_64 = (0.5 * r_cut).max(0.0);
                                    cheb.r_lower_64 = cheb.r_lower_64.min(0.0);
                                    cheb.radius = 0.0;
                                    ws.n_ambiguous_radius_thin += 1;
                                    ws.tier2.recycle_laws(laws);
                                    return KktEvalResult::Evaluated {
                                        sys,
                                        cheb,
                                        max_kkt_residual: 0.0,
                                    };
                                }
                            }
                            NominalBall::Failed => {
                                // Nominal LP failed (`NumericalError` / `AmbiguousConstantRow`):
                                // NEVER silently prune! Keep-bias only if `cheb.center` has
                                // strictly positive nominal slack and original KKT `<= 1e-9`,
                                // otherwise fail closed with `NumericalError`.
                                if cheb.center.len() == p_eff
                                    && cheb.center.iter().all(|v| v.is_finite())
                                    && cheb.radius.is_finite()
                                {
                                    let s_ch = crate::kkt_polish::min_nominal_slack_on_sys(
                                        &sys,
                                        &cheb.center,
                                    );
                                    let r_ch = if s_ch.is_finite() {
                                        cheb.radius.min(s_ch)
                                    } else {
                                        f64::NEG_INFINITY
                                    };
                                    if r_ch.is_finite() && r_ch > 0.0 {
                                        let det_ch =
                                            ws.check_orig_kkt_detail(prob, &sys, &cheb.center);
                                        if det_ch.max_scaled.is_finite()
                                            && det_ch.max_scaled <= 1e-9
                                        {
                                            cheb.radius = r_ch;
                                            cheb.r_lower_64 = cheb.r_lower_64.min(r_ch);
                                            sys.ambiguous_radius_kept = true;
                                            ws.tier2.recycle_laws(laws);
                                            return KktEvalResult::Evaluated {
                                                sys,
                                                cheb,
                                                max_kkt_residual: det_ch.max_scaled,
                                            };
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ws.recycle_sys(sys);
                    return classify_tier2_near_licq_or_err(
                            prob,
                            ws,
                            exact_a_svd_opt,
                            r_cut,
                            format!(
                                "Tier-2 forward row error {max_basis_err:.3e} renders r_cut={r_cut:.1e} ambiguous (r_lo={:.3e}, r_hi={:.3e})",
                                cheb.r_lower_64, cheb.r_upper_64
                            ),
                        );
                }
            }
            if !esc.tried_dd && tier2_sys_has_high_facet_err(&sys, 0.25 * r_cut) {
                esc.tried_dd = true;
                if let Some(dd_infeas) = maybe_upgrade_sys_to_dd_ws(
                    prob,
                    key,
                    a_svd_ratio,
                    Some(&check_pt_vec),
                    0.25 * r_cut,
                    &mut sys,
                    ws,
                ) {
                    sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
                    if dd_infeas {
                        prebuilt_sys = Some((sys, true));
                        continue;
                    }
                    if cheb.center.len() == p_eff {
                        if let Some(wit) =
                            try_certify_tier2_center_witness(&sys, cheb.center.clone(), r_cut)
                        {
                            let dd_kkt = ws.check_orig_kkt_at(prob, &sys, &wit.center);
                            if dd_kkt.is_finite() && dd_kkt <= 1e-9 {
                                ws.tier2.recycle_laws(laws);
                                return KktEvalResult::Evaluated {
                                    sys,
                                    cheb: wit,
                                    max_kkt_residual: dd_kkt,
                                };
                            }
                        }
                        coarse_center_hint = Some(cheb.center);
                    }
                    prebuilt_sys = Some((sys, false));
                    continue;
                }
            }
        }
        ws.tier2.recycle_laws(laws);
        return KktEvalResult::Evaluated {
            sys,
            cheb,
            max_kkt_residual: kkt_res,
        };
    }
}

fn solve_polished_tier2_laws_ws(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    ws: &mut KktWorkspace,
) -> Result<Tier2Laws, String> {
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(active_ineq);
    if active_ineq.is_empty() {
        ws.tier2.last_a_sigma_min_lb = 1.0;
        return solve_tier2_unconstrained_ws(prob, ws);
    }
    let a_svd_ratio = factor_tier2_qr_a_ws(prob, &ws.tier1.active_idx, false, 1e-13, &mut ws.tier2)
        .ok_or_else(|| "singular/zero-norm active row in polish_kkt_laws".to_string())?;
    match solve_kkt_qr_nullspace_ws(prob, a_svd_ratio, ws) {
        Ok(l) => Ok(l),
        Err(_) => solve_tier2_saddle_ws(prob, a_svd_ratio, ws),
    }
}

/// Polish both affine laws and halfspace H-rep (`a_rows, b_rhs, row_err_norm, row_kinds`) of `sys` in place.
pub(crate) fn polish_kkt_laws_and_halfspaces_in_place(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> Result<bool, String> {
    let laws = solve_polished_tier2_laws_ws(prob, &sys.active_ineq, ws)?;
    let a_sigma_min_lb = ws.tier2.last_a_sigma_min_lb;
    let a_svd_ratio = laws.a_svd_ratio;
    let (mut new_sys, mut const_infeas) = assemble_tier2_system_ws(prob, &sys.key, &laws, None, ws);
    new_sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
    ws.tier2.recycle_laws(laws);
    if !const_infeas {
        if let Some(dd_infeas) = maybe_upgrade_sys_to_dd_ws(
            prob,
            &sys.key,
            a_svd_ratio,
            None,
            0.25 * r_cut,
            &mut new_sys,
            ws,
        ) {
            const_infeas = dd_infeas;
            new_sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
        }
    }
    let old = sys.replace_preserving_gen(new_sys);
    ws.recycle_sys(old);
    sys.used_eft_ir = true;
    ws.parent_cache.invalidate();
    Ok(const_infeas)
}

/// Refresh `sys` halfspaces centered in 106-bit arithmetic around `(anchor_pt, zc, lc)`.
pub(crate) fn refresh_tier2_anchored_halfspaces_in_place(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    anchor_pt: &[f64],
    zc: &[f64],
    lc: &[f64],
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> bool {
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(&sys.active_ineq);
    let a_svd_ratio = if ws.tier1.active_idx.is_empty() {
        ws.tier2.last_a_sigma_min_lb = 1.0;
        1.0
    } else {
        factor_tier2_qr_a_ws(prob, &ws.tier1.active_idx, false, 1e-15, &mut ws.tier2)
            .unwrap_or(1e-15)
    };
    let a_sigma_min_lb = ws.tier2.last_a_sigma_min_lb;
    let laws = Tier2Laws {
        g_z_red: sys.g_z_red.clone(),
        g_lam: sys.g_lam.clone(),
        f_z_red: sys.f_z_red.clone(),
        f_lam: sys.f_lam.clone(),
        fwd_c: 4e-15,
        fwd_cols: vec![4e-15; prob.p_eff],
        z_fwd_c: 4e-15,
        z_fwd_cols: vec![4e-15; prob.p_eff],
        diag_rcond: 1.0,
        a_svd_ratio,
        used_eft_ir: true,
        from_nullspace: sys.used_nullspace,
    };
    let (mut new_sys, mut const_infeas) = assemble_tier2_system_ws(
        prob,
        &sys.key,
        &laws,
        Some(ExactAnchor {
            apt: anchor_pt,
            zc,
            lc,
            fwd_apt: 4e-15,
            z_fwd_apt: 4e-15,
            rad: None,
        }),
        ws,
    );
    if !const_infeas {
        let dd_err_cap = if r_cut.is_finite() && r_cut > 0.0 {
            (0.25 * r_cut).min(2.5e-8)
        } else {
            2.5e-8
        };
        if let Some(dd_infeas) = maybe_upgrade_sys_to_dd_ws(
            prob,
            &sys.key,
            a_svd_ratio,
            Some(anchor_pt),
            dd_err_cap,
            &mut new_sys,
            ws,
        ) {
            const_infeas = dd_infeas;
        }
    }
    new_sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
    let old = sys.replace_preserving_gen(new_sys);
    ws.recycle_sys(old);
    ws.parent_cache.invalidate();
    const_infeas
}

/// Refresh `sys` halfspaces directly from its aligned `f64` laws anchored at `anchor_pt`,
/// preserving the exported `f64` slopes and intercepts verbatim so halfspaces match the evaluated laws.
pub(crate) fn refresh_tier2_halfspaces_from_aligned_laws_in_place(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    anchor_pt: &[f64],
    ws: &mut KktWorkspace,
) -> bool {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = sys.active_ineq.len();
    if anchor_pt.len() != p_eff
        || sys.g_z_red.len() != n_red
        || sys.f_z_red.len() != n_red * p_eff
        || sys.g_lam.len() != k
        || sys.f_lam.len() != k * p_eff
    {
        return false;
    }
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(&sys.active_ineq);
    let mut zc = vec![0.0f64; n_red];
    for i in 0..n_red {
        let (hi, lo) = eft_dot(&sys.f_z_red[i * p_eff..(i + 1) * p_eff], anchor_pt);
        let (s, e) = two_sum(sys.g_z_red[i], hi);
        zc[i] = s + (e + lo);
    }
    let mut lc = vec![0.0f64; k];
    for r in 0..k {
        let (hi, lo) = eft_dot(&sys.f_lam[r * p_eff..(r + 1) * p_eff], anchor_pt);
        let (s, e) = two_sum(sys.g_lam[r], hi);
        lc[r] = s + (e + lo);
    }
    let laws = Tier2Laws {
        g_z_red: sys.g_z_red.clone(),
        g_lam: sys.g_lam.clone(),
        f_z_red: sys.f_z_red.clone(),
        f_lam: sys.f_lam.clone(),
        fwd_c: 4e-15,
        fwd_cols: vec![4e-15; p_eff],
        z_fwd_c: 4e-15,
        z_fwd_cols: vec![4e-15; p_eff],
        diag_rcond: 1.0,
        a_svd_ratio: 1.0,
        used_eft_ir: true,
        from_nullspace: sys.used_nullspace,
    };
    let (mut new_sys, const_infeas) = assemble_tier2_system_ws(
        prob,
        &sys.key,
        &laws,
        Some(ExactAnchor {
            apt: anchor_pt,
            zc: &zc,
            lc: &lc,
            fwd_apt: 4e-15,
            z_fwd_apt: 4e-15,
            rad: None,
        }),
        ws,
    );
    new_sys.f_z_red = laws.f_z_red;
    new_sys.g_z_red = laws.g_z_red;
    new_sys.f_lam = laws.f_lam;
    new_sys.g_lam = laws.g_lam;
    new_sys.tier2_a_sigma_min_lb = sys.tier2_a_sigma_min_lb;
    let old = sys.replace_preserving_gen(new_sys);
    ws.recycle_sys(old);
    ws.parent_cache.invalidate();
    const_infeas
}

/// Fast Tier-2 `KktSystem` rebuild for stack-pop expansion (zero Chebyshev LP).
///
/// When `used_nullspace && !used_eft_ir`, attempts the coarse `f64` QR-nullspace solver first so
/// evicted coarse Tier-2 entries do not pay full 106-bit EFT-IR unless required.
pub(crate) fn build_tier2_system_for_expand_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    used_nullspace: bool,
    used_eft_ir: bool,
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    let err_cap = 0.25 * r_cut;
    let k = ws.tier1.active_idx.len();
    if k == 0 {
        let laws = solve_tier2_unconstrained_ws(prob, ws).ok()?;
        let mut sys = assemble_tier2_system_ws(prob, key, &laws, None, ws).0;
        ws.tier2.recycle_laws(laws);
        let _ = maybe_upgrade_sys_to_dd_ws(prob, key, 1.0, None, err_cap, &mut sys, ws);
        return Some(sys);
    }
    let a_svd_ratio =
        factor_tier2_qr_a_ws(prob, &ws.tier1.active_idx, false, 1e-13, &mut ws.tier2)?;
    let a_sigma_min_lb = ws.tier2.last_a_sigma_min_lb;
    if used_nullspace && !used_eft_ir && prob.cond_h < 1e13 {
        if let Ok(fac) = factor_tier2_qr_h22_ws(prob, k, a_svd_ratio, &mut ws.tier2) {
            let fwd_coarse =
                32.0 * ((prob.n_red + prob.p_eff) as f64) * f64::EPSILON / fac.eff_rcond.max(1e-15);
            if fwd_coarse <= 5e-2 {
                if let Ok(fc) = solve_kkt_qr_nullspace_coarse_ws(prob, &fac, ws) {
                    let coarse_fwd_cols = std::mem::take(&mut ws.tier2.coarse_fwd_cols);
                    let coarse_z_fwd_cols = coarse_fwd_cols.clone();
                    let laws = Tier2Laws {
                        g_z_red: std::mem::take(&mut ws.tier2.coarse_g_z),
                        g_lam: std::mem::take(&mut ws.tier2.coarse_g_lam),
                        f_z_red: std::mem::take(&mut ws.tier2.coarse_f_z),
                        f_lam: std::mem::take(&mut ws.tier2.coarse_f_lam),
                        fwd_c: fc,
                        fwd_cols: coarse_fwd_cols,
                        z_fwd_c: fc,
                        z_fwd_cols: coarse_z_fwd_cols,
                        diag_rcond: fac.eff_rcond,
                        a_svd_ratio,
                        used_eft_ir: false,
                        from_nullspace: true,
                    };
                    let mut sys = assemble_tier2_system_ws(prob, key, &laws, None, ws).0;
                    sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
                    ws.tier2.coarse_g_z = laws.g_z_red;
                    ws.tier2.coarse_g_lam = laws.g_lam;
                    ws.tier2.coarse_f_z = laws.f_z_red;
                    ws.tier2.coarse_f_lam = laws.f_lam;
                    ws.tier2.coarse_fwd_cols = laws.fwd_cols;
                    if !tier2_sys_has_high_facet_err(&sys, err_cap) {
                        return Some(sys);
                    }
                    ws.recycle_sys(sys);
                }
            }
            let laws = solve_kkt_qr_nullspace_from_factors_ws(prob, &fac, ws)
                .or_else(|_| solve_tier2_saddle_ws(prob, a_svd_ratio, ws))
                .ok()?;
            let mut sys = assemble_tier2_system_ws(prob, key, &laws, None, ws).0;
            ws.tier2.recycle_laws(laws);
            let _ = maybe_upgrade_sys_to_dd_ws(prob, key, a_svd_ratio, None, err_cap, &mut sys, ws);
            sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
            return Some(sys);
        }
    }
    let laws = if used_nullspace {
        solve_kkt_qr_nullspace_ws(prob, a_svd_ratio, ws)
            .or_else(|_| solve_tier2_saddle_ws(prob, a_svd_ratio, ws))
            .ok()?
    } else {
        solve_tier2_saddle_ws(prob, a_svd_ratio, ws)
            .or_else(|_| solve_kkt_qr_nullspace_ws(prob, a_svd_ratio, ws))
            .ok()?
    };
    let mut sys = assemble_tier2_system_ws(prob, key, &laws, None, ws).0;
    ws.tier2.recycle_laws(laws);
    let _ = maybe_upgrade_sys_to_dd_ws(prob, key, a_svd_ratio, None, err_cap, &mut sys, ws);
    sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
    Some(sys)
}

/// Fast Tier-2 `KktSystem` rebuild with full EFT-IR accuracy (zero Chebyshev LP).
pub(crate) fn build_tier2_system_only_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    used_nullspace: bool,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    build_tier2_system_for_expand_ws(prob, key, used_nullspace, true, 1e-7, ws)
}

/// Standalone Tier-2 `KktSystem` rebuild.
pub fn build_tier2_system_only(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    active_ineq: &[usize],
    used_nullspace: bool,
) -> Option<KktSystem> {
    let mut ws = KktWorkspace::new(prob);
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(active_ineq);
    build_tier2_system_only_ws(prob, key, used_nullspace, &mut ws)
}

enum LazyStageBOut {
    EarlyDone(KktEvalResult),
    Ready {
        sys: KktSystem,
        const_infeas: bool,
        sub_center: Option<CenterVec>,
    },
}

/// Cold-path row-projected physical scale and structural decoupling metrics for active dual row `r`,
/// using the exact `H`-energy minimum-norm dual sensitivity basis
/// `v_r = H^{-1} A_act^T (A_act H^{-1} A_act^T)^{-1} e_r`:
/// - For diagonal `H_red` (or unwhitened extreme exponents), solves `A_act W u_tilde = e_r` with
///   exact power-of-two `W = diag(2^{e_j}) ~ diag(H)^{-1/2}` (`v_r = W u_tilde`, 0-ULP scaling).
/// - For dense/rotated `H_red` with Cholesky factor `L_H`, solves `L_H^{-1} A_act^T` QR so
///   `v_r = L_H^{-T} u_tilde` and `H v_r = L_H u_tilde` (rotation-invariant, cancellation-free).
///
/// Lower-bounds `dual_phys_r` by `||H v_r||_2 * max(1, ||z_c||_2 + sum_t ||F_{z,t}||_2)` so
/// weakly active zero-solution coordinates (`z_j == 0`) cannot collapse `dual_phys_r` to noise.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_dual_row_local_scale(
    prob: &NormalizedProblem<'_>,
    h_red_is_diag: bool,
    active_ineq: &[usize],
    a_ineq_norms: &[f64],
    r: usize,
    z_c: &[f64],
    f_z_red: &[f64],
    qr_cache: &mut Option<(PivotedQr, Vec<i32>, Vec<f64>, bool)>,
) -> Option<(f64, f64, f64, f64)> {
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, active_ineq.len());
    if n_red == 0 || k == 0 || r >= k || k > n_red {
        return None;
    }
    let _ = a_ineq_norms;
    let l_h_opt = if !h_red_is_diag {
        prob.l_h.as_deref()
    } else {
        None
    };

    let mut u_r = vec![0.0f64; n_red];
    let mut hu_abs = vec![0.0f64; n_red];
    let mut used_lh = false;

    if let Some(l_h) = l_h_opt {
        let solve_lh_fwd = |row: &[f64], out: &mut [f64]| -> bool {
            for i in 0..n_red {
                let mut s = row[i];
                for j in 0..i {
                    s = fmadd(-l_h[i * n_red + j], out[j], s);
                }
                let diag = l_h[i * n_red + i];
                if !(diag > 0.0 && diag.is_finite()) {
                    return false;
                }
                let v = s / diag;
                if !v.is_finite() {
                    return false;
                }
                out[i] = v;
            }
            true
        };
        let mut u_tilde = vec![0.0f64; n_red];
        let mut lh_ok = true;
        if k == 1 {
            let act0 = active_ineq[0];
            let row = &prob.a_ineq[act0 * n_red..(act0 + 1) * n_red];
            if !solve_lh_fwd(row, &mut u_tilde) {
                lh_ok = false;
            } else {
                let ynrm = overflow_safe_l2(&u_tilde);
                let inv = 1.0 / ynrm;
                if !(ynrm > 0.0 && ynrm.is_finite() && inv.is_finite()) {
                    lh_ok = false;
                } else {
                    for v in &mut u_tilde {
                        *v = (*v * inv) * inv;
                        if !v.is_finite() {
                            lh_ok = false;
                            break;
                        }
                    }
                }
            }
        } else {
            if qr_cache.is_none() {
                let mut at_norm = vec![0.0f64; n_red * k];
                let mut y_norms = vec![0.0f64; k];
                let mut y_row = vec![0.0f64; n_red];
                for (c, &idx) in active_ineq.iter().enumerate() {
                    let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
                    if !solve_lh_fwd(row, &mut y_row) {
                        lh_ok = false;
                        break;
                    }
                    let nrm = overflow_safe_l2(&y_row);
                    let inv = 1.0 / nrm;
                    if !(nrm > 0.0 && nrm.is_finite() && inv.is_finite()) {
                        lh_ok = false;
                        break;
                    }
                    y_norms[c] = nrm;
                    for i in 0..n_red {
                        at_norm[i * k + c] = y_row[i] * inv;
                    }
                }
                if lh_ok {
                    let mut qr = PivotedQr::default();
                    pivoted_qr_into(&at_norm, n_red, k, 1e-15, &mut qr);
                    *qr_cache = Some((qr, Vec::new(), y_norms, true));
                }
            }
            if lh_ok {
                if let Some((qr, _, y_norms, true)) = qr_cache.as_ref() {
                    if qr.rank < k {
                        lh_ok = false;
                    } else if let Some(c) = qr.perm.iter().position(|&p_idx| p_idx == r) {
                        for i in c..k {
                            let mut s = if i == c { 1.0 } else { 0.0 };
                            for j in c..i {
                                s = fmadd(-qr.qr[j * k + i], u_tilde[j], s);
                            }
                            let diag = qr.qr[i * k + i];
                            if !diag.is_finite() || diag == 0.0 {
                                lh_ok = false;
                                break;
                            }
                            u_tilde[i] = s / diag;
                        }
                        if lh_ok {
                            for step in (0..n_red.min(k)).rev() {
                                let beta = qr.tau[step];
                                if beta == 0.0 {
                                    continue;
                                }
                                let mut dot = u_tilde[step];
                                for i in (step + 1)..n_red {
                                    dot = fmadd(qr.qr[i * k + step], u_tilde[i], dot);
                                }
                                let scale = beta * dot;
                                u_tilde[step] -= scale;
                                for i in (step + 1)..n_red {
                                    u_tilde[i] = fmadd(-scale, qr.qr[i * k + step], u_tilde[i]);
                                }
                            }
                            let yn = y_norms[r];
                            let inv = 1.0 / yn;
                            if !(yn > 0.0 && yn.is_finite() && inv.is_finite()) {
                                lh_ok = false;
                            } else {
                                for v in &mut u_tilde {
                                    *v *= inv;
                                    if !v.is_finite() {
                                        lh_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    } else {
                        lh_ok = false;
                    }
                } else {
                    lh_ok = false;
                }
            }
        }
        if lh_ok {
            for i in (0..n_red).rev() {
                let mut s = u_tilde[i];
                for j in (i + 1)..n_red {
                    s = fmadd(-l_h[j * n_red + i], u_r[j], s);
                }
                let diag = l_h[i * n_red + i];
                if !(diag > 0.0 && diag.is_finite()) {
                    lh_ok = false;
                    break;
                }
                let v = s / diag;
                if !v.is_finite() {
                    lh_ok = false;
                    break;
                }
                u_r[i] = v;
            }
        }
        if lh_ok {
            for i in 0..n_red {
                let mut acc = 0.0f64;
                for j in 0..=i {
                    acc = fmadd(l_h[i * n_red + j], u_tilde[j], acc);
                }
                if !acc.is_finite() {
                    lh_ok = false;
                    break;
                }
                hu_abs[i] = acc.abs();
            }
        }
        if lh_ok {
            used_lh = true;
        } else {
            u_r.fill(0.0);
            hu_abs.fill(0.0);
        }
    }

    if !used_lh {
        let mut w_exp = vec![0i32; n_red];
        for j in 0..n_red {
            let h_diag = prob.h_red[j * n_red + j].abs();
            if h_diag > 0.0 && h_diag.is_finite() {
                w_exp[j] = (-f64_unbiased_exp2(h_diag).div_euclid(2)).clamp(-500, 500);
            }
        }
        if k == 1 {
            let act0 = active_ineq[0];
            let row = &prob.a_ineq[act0 * n_red..(act0 + 1) * n_red];
            let mut w_row = vec![0.0f64; n_red];
            for j in 0..n_red {
                w_row[j] = exact_pow2_shift(row[j], w_exp[j]);
            }
            let wnrm = overflow_safe_l2(&w_row);
            if !(wnrm > 0.0 && wnrm.is_finite()) {
                return None;
            }
            let inv_nrm = 1.0 / wnrm;
            if !inv_nrm.is_finite() {
                return None;
            }
            for j in 0..n_red {
                let v = exact_pow2_shift((w_row[j] * inv_nrm) * inv_nrm, w_exp[j]);
                if !v.is_finite() {
                    return None;
                }
                u_r[j] = v;
            }
        } else {
            if qr_cache.as_ref().is_none_or(|c| c.3) {
                let mut at_norm = vec![0.0f64; n_red * k];
                let mut w_norms = vec![0.0f64; k];
                let mut w_row = vec![0.0f64; n_red];
                for (c, &idx) in active_ineq.iter().enumerate() {
                    let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
                    for i in 0..n_red {
                        w_row[i] = exact_pow2_shift(row[i], w_exp[i]);
                    }
                    let nrm = overflow_safe_l2(&w_row);
                    if !(nrm > 0.0 && nrm.is_finite()) {
                        return None;
                    }
                    let inv = 1.0 / nrm;
                    if !inv.is_finite() {
                        return None;
                    }
                    w_norms[c] = nrm;
                    for i in 0..n_red {
                        at_norm[i * k + c] = w_row[i] * inv;
                    }
                }
                let mut qr = PivotedQr::default();
                pivoted_qr_into(&at_norm, n_red, k, 1e-15, &mut qr);
                *qr_cache = Some((qr, w_exp, w_norms, false));
            }
            let (qr, cached_w_exp, w_norms, _) = qr_cache.as_ref()?;
            if qr.rank < k {
                return None;
            }
            let c = qr.perm.iter().position(|&p_idx| p_idx == r)?;
            for i in c..k {
                let mut s = if i == c { 1.0 } else { 0.0 };
                for j in c..i {
                    s = fmadd(-qr.qr[j * k + i], u_r[j], s);
                }
                let diag = qr.qr[i * k + i];
                if !diag.is_finite() || diag == 0.0 {
                    return None;
                }
                u_r[i] = s / diag;
            }
            for step in (0..n_red.min(k)).rev() {
                let beta = qr.tau[step];
                if beta == 0.0 {
                    continue;
                }
                let mut dot = u_r[step];
                for i in (step + 1)..n_red {
                    dot = fmadd(qr.qr[i * k + step], u_r[i], dot);
                }
                let scale = beta * dot;
                u_r[step] -= scale;
                for i in (step + 1)..n_red {
                    u_r[i] = fmadd(-scale, qr.qr[i * k + step], u_r[i]);
                }
            }
            let a_nrm = w_norms[r];
            if !(a_nrm > 0.0 && a_nrm.is_finite()) {
                return None;
            }
            let inv_a = 1.0 / a_nrm;
            if !inv_a.is_finite() {
                return None;
            }
            for (j, v) in u_r.iter_mut().enumerate() {
                let scaled = exact_pow2_shift(*v * inv_a, cached_w_exp[j]);
                if !scaled.is_finite() {
                    return None;
                }
                *v = scaled;
            }
        }
        if h_red_is_diag {
            for j in 0..n_red {
                hu_abs[j] = prob.h_red[j * n_red + j].abs() * u_r[j].abs();
            }
        } else {
            for j in 0..n_red {
                let row = &prob.h_red[j * n_red..(j + 1) * n_red];
                let mut acc = 0.0f64;
                for l in 0..n_red {
                    acc = fmadd(row[l].abs(), u_r[l].abs(), acc);
                }
                hu_abs[j] = acc;
            }
        }
    }
    let u_r_l2 = overflow_safe_l2(&u_r);
    let hu_l2 = overflow_safe_l2(&hu_abs);
    if !u_r_l2.is_finite() || !hu_l2.is_finite() {
        return None;
    }

    let mut z_glob = overflow_safe_l2(z_c);
    let mut fz_col = vec![0.0f64; n_red];
    for t in 0..p_eff {
        for j in 0..n_red {
            fz_col[j] = f_z_red[j * p_eff + t];
        }
        z_glob += overflow_safe_l2(&fz_col);
    }
    let z_glob_floor = if z_glob.is_finite() {
        z_glob.max(1.0)
    } else {
        return None;
    };

    let mut dual_phys_r = 0.0f64;
    let mut f_local_r = 0.0f64;
    for j in 0..n_red {
        let mut z_sum = z_c[j].abs();
        let mut f_sum = prob.f_red[j].abs();
        for t in 0..p_eff {
            z_sum += f_z_red[j * p_eff + t].abs();
            f_sum += prob.f_th_red[j * p_eff + t].abs();
        }
        dual_phys_r = fmadd(hu_abs[j], z_sum, dual_phys_r);
        f_local_r = fmadd(u_r[j].abs(), f_sum, f_local_r);
    }
    dual_phys_r = (dual_phys_r + f_local_r).max(hu_l2 * z_glob_floor);
    if !dual_phys_r.is_finite() || !f_local_r.is_finite() {
        return None;
    }
    Some((dual_phys_r, hu_l2, u_r_l2, f_local_r))
}

/// Assemble only Stage-1 active dual rows (plus optional `DomainPoly` rows) into a recycled `KktSystem`.
#[inline(never)]
fn assemble_tier2_dual_and_poly_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    laws: &Tier2Laws,
    exact_anchor: Option<ExactAnchor<'_>>,
    append_poly: bool,
    ws: &mut KktWorkspace,
) -> (KktSystem, bool) {
    let n_red = prob.n_red;
    let m_ineq = prob.m_ineq;
    let p_eff = prob.p_eff;
    let k = ws.tier1.active_idx.len();
    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);
    sys.active_ineq.extend_from_slice(&ws.tier1.active_idx);
    let pre = &*ws.pre;
    ws.tier2.row_tmp.resize(p_eff, 0.0);
    ws.tier2.dot_abs_fz.resize(p_eff, 0.0);
    ws.tier2.fz_col.resize(n_red, 0.0);

    let box_guard = 1.0 + ((p_eff + 8) as f64) * f64::EPSILON;
    let mut is_degen_dual = false;
    let mut const_infeas = false;
    ws.tier2.last_const_infeas_kind = None;
    let cap = if append_poly {
        k + prob.k_th_norm + 64
    } else {
        m_ineq + prob.k_th_norm + 2 * p_eff
    };
    sys.a_rows.reserve(cap * p_eff);
    sys.b_rhs.reserve(cap);
    sys.row_err_norm.reserve(cap);
    sys.row_kinds.reserve(cap);

    // Stage 1: `k` active dual rows (including stationarity cancellation error term).
    let (mut hz_t_stack, mut hz_t_heap) = ([0.0f64; 32], Vec::new());
    let (hz_c_l2, hz_t_l2): (f64, &[f64]) = if k > 0 {
        let z_c_ref = exact_anchor.map_or(laws.g_z_red.as_slice(), |anc| anc.zc);
        let hz_c = compute_hz_vec_l2(prob, pre.h_red_is_diag, z_c_ref);
        let hz_t: &mut [f64] = if p_eff <= 32 {
            &mut hz_t_stack[..p_eff]
        } else {
            hz_t_heap.resize(p_eff, 0.0);
            &mut hz_t_heap[..]
        };
        compute_hz_mat_cols_l2(prob, pre.h_red_is_diag, &laws.f_z_red, p_eff, hz_t);
        (hz_c, &*hz_t)
    } else {
        (0.0, &[])
    };
    let a_svd_safe = laws.a_svd_ratio.max(1e-15);
    let hz_rhs_sum = if k > 0 {
        hz_c_l2 + hz_t_l2.iter().sum::<f64>() + pre.f_red_norm + pre.f_th_red_col_l2_sum
    } else {
        0.0
    };

    let mut dual_basis_qr: Option<(PivotedQr, Vec<i32>, Vec<f64>, bool)> = None;
    let mut h_inf_cache: Option<f64> = None;

    for r in 0..k {
        let act_r = sys.active_ineq[r];
        let a_nrm_r = pre.a_ineq_norms[act_r].max(1e-30);
        let inv_a_scale = 1.0 / (a_svd_safe * a_nrm_r);
        let base_c = exact_anchor.map_or(laws.g_lam[r], |anc| anc.lc[r]);
        let base_fwd = exact_anchor.map_or(laws.fwd_c, |anc| anc.fwd_apt);
        let base_z_fwd = exact_anchor.map_or(laws.z_fwd_c, |anc| anc.z_fwd_apt);
        let mut norm2 = 0.0;
        let mut a_l1 = 0.0;
        let stat_err_c = base_z_fwd.max(0.5 * f64::EPSILON) * hz_c_l2 * inv_a_scale;
        let mut col_err_sum = base_fwd * base_c.abs() + stat_err_c;
        for t in 0..p_eff {
            let v = -laws.f_lam[r * p_eff + t];
            ws.tier2.row_tmp[t] = v;
            norm2 = fmadd(v, v, norm2);
            let av = v.abs();
            a_l1 += av;
            let disp_t = match exact_anchor {
                Some(anc) => anc.rad.map_or_else(|| 1.0 + anc.apt[t].abs(), |rad| rad[t]),
                None => 1.0,
            };
            let stat_err_t =
                laws.z_fwd_cols[t].max(0.5 * f64::EPSILON) * disp_t * hz_t_l2[t] * inv_a_scale;
            col_err_sum = fmadd(laws.fwd_cols[t] * disp_t, av, col_err_sum) + stat_err_t;
        }
        let norm = norm2.sqrt();
        let (b_hi, b_lo) = if let Some(anc) = exact_anchor {
            let (hi, lo) = eft_dot(&ws.tier2.row_tmp[..p_eff], anc.apt);
            let (s, e) = two_sum(anc.lc[r], hi);
            (s, e + lo)
        } else {
            (laws.g_lam[r], 0.0)
        };
        let b_val = b_hi + b_lo;
        let row_mag = norm.max(base_c.abs()).max(b_val.abs());
        let dual_phys = hz_rhs_sum / a_nrm_r;
        let dual_scale_floor = if dual_phys > 0.0 && dual_phys.is_finite() {
            dual_phys.min(1.0)
        } else {
            (1.0 / a_nrm_r).min(1.0)
        };
        let mut cancel_scale = row_mag.max(dual_scale_floor);
        let mut raw_err = (2.0 * col_err_sum).max(8e-15 * row_mag);
        if row_mag > 0.0
            && ((norm > 1e-14 * row_mag && norm <= 1e-14 * cancel_scale)
                || (raw_err > 1e-10 * row_mag && dual_phys > 1e4 * row_mag))
        {
            let z_c_ref = exact_anchor.map_or(laws.g_z_red.as_slice(), |anc| anc.zc);
            if let Some((dual_phys_r, hu_l2, u_r_l2, f_local_r)) = compute_dual_row_local_scale(
                prob,
                pre.h_red_is_diag,
                &sys.active_ineq,
                &pre.a_ineq_norms,
                r,
                z_c_ref,
                &laws.f_z_red,
                &mut dual_basis_qr,
            ) {
                let h_inf = *h_inf_cache
                    .get_or_insert_with(|| prob.h_red.iter().fold(0.0f64, |a, &v| a.max(v.abs())));
                // Structural multiscale decoupling gate: require both the Hessian (`H v_r`) and
                // linear cost along `v_r` to decouple by >= 10^3 from the global KKT force scale,
                // while `dual_phys_r` stays lower-bounded by `||H v_r||_2 * max(1, ||z||)`.
                if hu_l2 < 1e-3 * h_inf * u_r_l2
                    && f_local_r <= 1e-3 * hz_rhs_sum * u_r_l2
                    && dual_phys_r < 1e-3 * dual_phys
                {
                    let z_c_l2 = overflow_safe_l2(z_c_ref);
                    let stat_err_c_r =
                        (base_z_fwd.max(0.5 * f64::EPSILON) * hu_l2 * z_c_l2).min(stat_err_c);
                    let mut col_err_sum_r = base_fwd * base_c.abs() + stat_err_c_r;
                    for t in 0..p_eff {
                        let av = ws.tier2.row_tmp[t].abs();
                        let disp_t = match exact_anchor {
                            Some(anc) => {
                                anc.rad.map_or_else(|| 1.0 + anc.apt[t].abs(), |rad| rad[t])
                            }
                            None => 1.0,
                        };
                        let stat_err_t_glob = laws.z_fwd_cols[t].max(0.5 * f64::EPSILON)
                            * disp_t
                            * hz_t_l2[t]
                            * inv_a_scale;
                        for j in 0..n_red {
                            ws.tier2.fz_col[j] = laws.f_z_red[j * p_eff + t];
                        }
                        let fz_t_l2 = overflow_safe_l2(&ws.tier2.fz_col[..n_red]);
                        let stat_err_t_r =
                            (laws.z_fwd_cols[t].max(0.5 * f64::EPSILON) * disp_t * hu_l2 * fz_t_l2)
                                .min(stat_err_t_glob);
                        col_err_sum_r =
                            fmadd(laws.fwd_cols[t] * disp_t, av, col_err_sum_r) + stat_err_t_r;
                    }
                    let dual_scale_floor_r = if dual_phys_r > 0.0 && dual_phys_r.is_finite() {
                        dual_phys_r.min(1.0)
                    } else {
                        dual_scale_floor
                    };
                    cancel_scale = row_mag.max(dual_scale_floor_r);
                    raw_err = (2.0 * col_err_sum_r).max(8e-15 * row_mag);
                }
            }
        }
        if b_val.is_finite()
            && a_l1.is_finite()
            && raw_err.is_finite()
            && b_val + (a_l1 + raw_err) * box_guard < 0.0
        {
            const_infeas = true;
            ws.tier2.last_const_infeas_kind = Some(RowKind::Dual(act_r as u32));
            break;
        }
        if norm <= 1e-14 * cancel_scale || norm == 0.0 {
            if b_val + a_l1 < -raw_err {
                const_infeas = true;
                ws.tier2.last_const_infeas_kind = Some(RowKind::Dual(act_r as u32));
                break;
            }
            if b_val.abs() <= a_l1 + raw_err {
                is_degen_dual = true;
            }
            continue;
        }
        let inv = 1.0 / norm;
        let b_norm = (b_hi * inv) + (b_lo * inv);
        let err_norm = raw_err * inv;
        let l1_norm = a_l1 * inv;
        if b_norm + (l1_norm + err_norm) * box_guard < 0.0 {
            const_infeas = true;
            ws.tier2.last_const_infeas_kind = Some(RowKind::Dual(act_r as u32));
            break;
        }
        if b_norm > l1_norm + 2.0 + err_norm {
            continue;
        }
        for &v in &ws.tier2.row_tmp[..p_eff] {
            sys.a_rows.push(v * inv);
        }
        sys.b_rhs.push(b_norm);
        sys.row_err_norm.push(err_norm);
        sys.row_kinds.push(RowKind::Dual(act_r as u32));
    }

    sys.is_degen_dual = is_degen_dual;
    sys.is_degen_primal = false;
    if !const_infeas && append_poly {
        append_domain_poly_rows(
            prob,
            &mut sys.a_rows,
            &mut sys.b_rhs,
            &mut sys.row_err_norm,
            &mut sys.row_kinds,
        );
    }
    (sys, const_infeas)
}

/// Assemble a single Stage-B inactive primal inequality `i` with lazy 106-bit `eft_dot`
/// cancellation protection. Returns `true` iff `const_infeas` triggered on row `i`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn assemble_one_tier2_inactive_row_ws(
    prob: &NormalizedProblem<'_>,
    laws: &Tier2Laws,
    exact_anchor: Option<ExactAnchor<'_>>,
    i: usize,
    z_mag: f64,
    p_sqrt: f64,
    box_guard: f64,
    sys: &mut KktSystem,
    ws: &mut KktWorkspace,
) -> bool {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let pre = &*ws.pre;
    let a_row = &prob.a_ineq[i * n_red..(i + 1) * n_red];

    if let Some(anc) = exact_anchor {
        let dot_abs_zc: f64 = a_row
            .iter()
            .zip(anc.zc)
            .map(|(a, z)| a.abs() * z.abs())
            .sum();
        let mut norm2 = 0.0f64;
        let mut a_l1 = 0.0f64;
        let mut col_err_sum = anc.z_fwd_apt * dot_abs_zc;
        for t in 0..p_eff {
            for j in 0..n_red {
                ws.tier2.fz_col[j] = laws.f_z_red[j * p_eff + t];
            }
            let (df_hi, df_lo) = eft_dot(a_row, &ws.tier2.fz_col[..n_red]);
            let (vs, ve) = two_sum(df_hi, -prob.b_th_ineq[i * p_eff + t]);
            let v = vs + (ve + df_lo);
            ws.tier2.row_tmp[t] = v;
            norm2 = fmadd(v, v, norm2);
            a_l1 += v.abs();
            let daf: f64 = a_row
                .iter()
                .zip(&ws.tier2.fz_col[..n_red])
                .map(|(a, f)| a.abs() * f.abs())
                .sum();
            let disp_t = anc.rad.map_or_else(|| 1.0 + anc.apt[t].abs(), |rad| rad[t]);
            col_err_sum = fmadd(laws.z_fwd_cols[t] * disp_t, daf, col_err_sum);
        }
        let norm = norm2.sqrt();
        let (az_hi, az_lo) = eft_dot(a_row, anc.zc);
        let (bt_hi, bt_lo) = eft_dot(&prob.b_th_ineq[i * p_eff..(i + 1) * p_eff], anc.apt);
        let (s1, e1) = two_sum(prob.b_ineq[i], bt_hi);
        let (s2, e2) = two_sum(s1, -az_hi);
        let (ra_hi, ra_lo) = eft_dot(&ws.tier2.row_tmp[..p_eff], anc.apt);
        let (bs, be) = two_sum(s2, ra_hi);
        let b_rem = be + (e1 + e2 + bt_lo - az_lo) + ra_lo;
        let raw_err = (2.0 * col_err_sum).max(16.0 * f64::EPSILON * norm.max(bs.abs()));
        if norm <= 1e-14 * bs.abs().max(1.0) || norm == 0.0 {
            if bs + b_rem < -raw_err {
                ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
                return true;
            }
            if (bs + b_rem).abs() <= raw_err {
                sys.is_degen_primal = true;
            }
            return false;
        }
        let inv = 1.0 / norm;
        let b_norm = (bs * inv) + (b_rem * inv);
        let err_norm = raw_err * inv;
        let l1_norm = a_l1 * inv;
        if b_norm + (l1_norm + err_norm) * box_guard < 0.0 {
            ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
            return true;
        }
        if b_norm > l1_norm + 2.0 + err_norm {
            return false;
        }
        for &v in &ws.tier2.row_tmp[..p_eff] {
            sys.a_rows.push(v * inv);
        }
        sys.b_rhs.push(b_norm);
        sys.row_err_norm.push(err_norm);
        sys.row_kinds.push(RowKind::Inactive(i as u32));
        return false;
    }

    let mut dot_gz = 0.0;
    let mut dot_abs_gz = 0.0;
    let mut bth_inf = 0.0f64;
    for t in 0..p_eff {
        let bt = prob.b_th_ineq[i * p_eff + t];
        bth_inf = bth_inf.max(bt.abs());
        ws.tier2.row_tmp[t] = -bt;
        ws.tier2.dot_abs_fz[t] = 0.0;
    }
    for j in 0..n_red {
        let aij = a_row[j];
        if aij == 0.0 {
            continue;
        }
        let aij_abs = aij.abs();
        let gzj = laws.g_z_red[j];
        dot_gz = fmadd(aij, gzj, dot_gz);
        dot_abs_gz = fmadd(aij_abs, gzj.abs(), dot_abs_gz);
        let fz_row = &laws.f_z_red[j * p_eff..(j + 1) * p_eff];
        for t in 0..p_eff {
            let fz_jt = fz_row[t];
            ws.tier2.row_tmp[t] = fmadd(aij, fz_jt, ws.tier2.row_tmp[t]);
            ws.tier2.dot_abs_fz[t] = fmadd(aij_abs, fz_jt.abs(), ws.tier2.dot_abs_fz[t]);
        }
    }
    let mut b_val = prob.b_ineq[i] - dot_gz;
    let a_nrm = pre.a_ineq_norms[i];
    let mut norm2 = 0.0;
    let mut a_inf = 0.0f64;
    let mut a_l1 = 0.0f64;
    let mut max_dot_abs_fz = 0.0f64;
    let mut col_err_sum = laws.z_fwd_c * dot_abs_gz;
    for t in 0..p_eff {
        let v = ws.tier2.row_tmp[t];
        norm2 = fmadd(v, v, norm2);
        let av = v.abs();
        a_inf = a_inf.max(av);
        a_l1 += av;
        let daf = ws.tier2.dot_abs_fz[t];
        max_dot_abs_fz = max_dot_abs_fz.max(daf);
        col_err_sum = fmadd(laws.z_fwd_cols[t], daf, col_err_sum);
    }
    let mut norm = norm2.sqrt();
    let mut raw_z_scale = (a_nrm * z_mag)
        .max(bth_inf)
        .max(prob.b_ineq[i].abs())
        .max(a_inf)
        .max(1e-30);
    let b_raw_scale = prob.b_ineq[i].abs() + dot_abs_gz;

    let mut used_eft_b = false;
    if b_raw_scale > 0.0 && b_val.abs() <= 1e-4 * b_raw_scale {
        let (dot_gz_hi, dot_gz_lo) = eft_dot(a_row, &laws.g_z_red);
        let (bg_s, bg_e) = two_sum(prob.b_ineq[i], -dot_gz_hi);
        b_val = bg_s + (bg_e - dot_gz_lo);
        used_eft_b = true;
    }
    let mut used_eft_slope = false;
    if norm <= 1e-4 * raw_z_scale {
        norm2 = 0.0;
        a_inf = 0.0;
        a_l1 = 0.0;
        for t in 0..p_eff {
            for j in 0..n_red {
                ws.tier2.fz_col[j] = laws.f_z_red[j * p_eff + t];
            }
            let (dot_fz_hi, dot_fz_lo) = eft_dot(a_row, &ws.tier2.fz_col[..n_red]);
            let (vs, ve) = two_sum(dot_fz_hi, -prob.b_th_ineq[i * p_eff + t]);
            let v = vs + (ve + dot_fz_lo);
            ws.tier2.row_tmp[t] = v;
            norm2 = fmadd(v, v, norm2);
            let av = v.abs();
            a_inf = a_inf.max(av);
            a_l1 += av;
        }
        norm = norm2.sqrt();
        raw_z_scale = (a_nrm * z_mag)
            .max(bth_inf)
            .max(prob.b_ineq[i].abs())
            .max(a_inf)
            .max(1e-30);
        used_eft_slope = true;
    }
    let cancel_scale = raw_z_scale.max(1.0);
    let fma_b = if used_eft_b {
        0.0
    } else {
        ((n_red + 2) as f64) * f64::EPSILON * b_raw_scale
    };
    let fma_s = if used_eft_slope {
        0.0
    } else {
        ((n_red + 2) as f64) * f64::EPSILON * p_sqrt * (max_dot_abs_fz + bth_inf)
    };
    let raw_err = (1.5 * col_err_sum + fma_b + fma_s + 2e-15 * (norm + b_val.abs()))
        .max(16.0 * f64::EPSILON * raw_z_scale);

    if norm <= 1e-14 * cancel_scale || norm == 0.0 {
        let a_row_l1: f64 = a_row.iter().map(|v| v.abs()).sum();
        let const_err = raw_err
            .max(1.5 * laws.z_fwd_c * a_row_l1)
            .max(64.0 * f64::EPSILON * a_nrm.max(cancel_scale));
        if b_val < -const_err {
            ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
            return true;
        }
        if b_val.abs() <= const_err {
            sys.is_degen_primal = true;
        }
        return false;
    }
    if b_val.is_finite()
        && a_l1.is_finite()
        && raw_err.is_finite()
        && b_val + (a_l1 + raw_err) * box_guard < 0.0
    {
        ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
        return true;
    }
    let inv = 1.0 / norm;
    let b_norm = b_val * inv;
    let err_norm = raw_err * inv;
    let l1_norm = a_l1 * inv;
    if b_norm > l1_norm + 2.0 + err_norm {
        return false;
    }
    for &v in &ws.tier2.row_tmp[..p_eff] {
        sys.a_rows.push(v * inv);
    }
    sys.b_rhs.push(b_norm);
    sys.row_err_norm.push(err_norm);
    sys.row_kinds.push(RowKind::Inactive(i as u32));
    false
}

fn finalize_tier2_system_ws(
    prob: &NormalizedProblem<'_>,
    laws: &Tier2Laws,
    exact_anchor: Option<ExactAnchor<'_>>,
    const_infeas: bool,
    append_poly: bool,
    sys: &mut KktSystem,
) {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = sys.active_ineq.len();
    sys.f_z_red.extend_from_slice(&laws.f_z_red);
    sys.g_z_red.extend_from_slice(&laws.g_z_red);
    sys.f_lam.extend_from_slice(&laws.f_lam);
    sys.g_lam.extend_from_slice(&laws.g_lam);
    if let Some(anc) = exact_anchor {
        for i in 0..n_red {
            let (hi, lo) = eft_dot(&laws.f_z_red[i * p_eff..(i + 1) * p_eff], anc.apt);
            let (s, e) = two_sum(anc.zc[i], -hi);
            sys.g_z_red[i] = s + (e - lo);
        }
        for r in 0..k {
            let (hi, lo) = eft_dot(&laws.f_lam[r * p_eff..(r + 1) * p_eff], anc.apt);
            let (s, e) = two_sum(anc.lc[r], -hi);
            sys.g_lam[r] = s + (e - lo);
        }
    }
    sys.used_qr_protection = true;
    sys.used_eft_ir = laws.used_eft_ir;
    sys.used_nullspace = laws.from_nullspace;

    if const_infeas {
        sys.q_rows = 0;
        sys.a_rows.clear();
        sys.b_rhs.clear();
        sys.row_err_norm.clear();
        sys.row_kinds.clear();
        return;
    }

    if append_poly {
        append_domain_rows(
            prob,
            &mut sys.a_rows,
            &mut sys.b_rhs,
            &mut sys.row_err_norm,
            &mut sys.row_kinds,
        );
    } else {
        append_unit_box_rows(
            p_eff,
            &mut sys.a_rows,
            &mut sys.b_rhs,
            &mut sys.row_err_norm,
            &mut sys.row_kinds,
        );
    }
    sys.q_rows = sys.b_rhs.len();
}

/// Two-stage lazy tight-row Stage-B assembly for large-constraint problems (`m_ineq - k >= 64`):
/// Phase B1 screens `k` dual rows + `DomainPoly`; Phase B2 adds up to 4 rounds of `<= 8` tightest
/// inactive primal rows evaluated at the current subset LP center `theta*`.
///
/// SOUNDNESS: Since `P_full subseteq P_S`, `r_max(P_full) <= r_upper(P_S)`. Early exits are
/// strictly restricted to provably `Infeasible` (`r_upper_64 < 0`) or `ZeroOrSubEps`
/// (`r_lower_64 <= 0 && r_upper_64 <= min(ZERO_SLIVER_TOL, r_cut - eps_target)`). Never returns
/// `Thin` or `Region` from a subset; survivors reuse already-assembled rows and complete assembly
/// of remaining inactive rows with zero duplicate work.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn try_lazy_tier2_stage_b_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    laws: &Tier2Laws,
    r_cut: f64,
    eps_target: f64,
    ws: &mut KktWorkspace,
    prof: &mut Option<&mut PhaseProfiler>,
) -> LazyStageBOut {
    let n_red = prob.n_red;
    let m_ineq = prob.m_ineq;
    let p_eff = prob.p_eff;
    let (mut sys, mut const_infeas) =
        assemble_tier2_dual_and_poly_ws(prob, key, laws, None, true, ws);
    if const_infeas {
        finalize_tier2_system_ws(prob, laws, None, true, false, &mut sys);
        return LazyStageBOut::Ready {
            sys,
            const_infeas: true,
            sub_center: None,
        };
    }

    let unit_rows = prob.k_th_norm == 0 || prob.a_th_norm_is_unit;
    let sliver_cap = ZERO_SLIVER_TOL.min((r_cut - eps_target).max(0.0));
    let mut sub_center: Option<CenterVec> = None;

    // Phase B1: screen dual + DomainPoly rows before touching inactive rows.
    let b1_ok = if sys.b_rhs.is_empty() {
        sub_center = Some(CenterVec::zeros(p_eff));
        true
    } else {
        let b1 = solve_chebyshev_ball_lp_fast_opts(
            &mut ws.cheb_scratch,
            &sys.a_rows,
            &sys.b_rhs,
            Some(&sys.row_err_norm),
            sys.b_rhs.len(),
            p_eff,
            true,
            unit_rows,
            true,
            0.0,
        );
        if b1.status == ChebStatus::Infeasible || b1.r_upper_64 < 0.0 {
            learn_tier2_lp_clause(prob, ws, prof, &laws.f_lam, &laws.f_z_red, &sys.row_kinds);
            ws.recycle_sys(sys);
            return LazyStageBOut::EarlyDone(make_infeasible_tier2_eval(
                key,
                p_eff,
                laws.used_eft_ir,
                laws.from_nullspace,
            ));
        }
        if b1.status == ChebStatus::Optimal && b1.r_lower_64 <= 0.0 && b1.r_upper_64 <= sliver_cap {
            ws.recycle_sys(sys);
            return LazyStageBOut::EarlyDone(make_empty_tier2_eval(
                key,
                p_eff,
                laws.used_eft_ir,
                laws.from_nullspace,
                b1,
            ));
        }
        if b1.status == ChebStatus::Optimal
            && b1.center.len() == p_eff
            && b1.center.iter().all(|v| v.is_finite())
        {
            sub_center = Some(b1.center);
            true
        } else {
            false
        }
    };

    // Prepare row_state: 0 = unassembled inactive, 1 = active, 2 = assembled inactive.
    ws.tier2.row_state.resize(m_ineq, 0);
    ws.tier2.row_state[..m_ineq].fill(0);
    for &idx in &sys.active_ineq {
        ws.tier2.row_state[idx] = 1;
    }

    let box_guard = 1.0 + ((p_eff + 8) as f64) * f64::EPSILON;
    let z_mag = (laws.f_z_red.iter().map(|v| v * v).sum::<f64>()
        + laws.g_z_red.iter().map(|v| v * v).sum::<f64>())
    .sqrt();
    let p_sqrt = (p_eff as f64).sqrt();
    let z_fwd_max = laws.z_fwd_cols.iter().copied().fold(laws.z_fwd_c, f64::max);

    // Phase B2: up to 4 cutting-plane rounds picking <= 8 tightest/violated inactive rows at theta*.
    if b1_ok {
        const MAX_B2_ROUNDS: usize = 4;
        const MAX_B2_PICK: usize = 8;
        for _round in 0..MAX_B2_ROUNDS {
            let Some(ref theta) = sub_center else {
                break;
            };
            ws.tier2.fz_col.resize(n_red, 0.0);
            let mut z_l2_sq = 0.0f64;
            for j in 0..n_red {
                let fz_row = &laws.f_z_red[j * p_eff..(j + 1) * p_eff];
                let zj = (0..p_eff).fold(laws.g_z_red[j], |s, t| fmadd(fz_row[t], theta[t], s));
                ws.tier2.fz_col[j] = zj;
                z_l2_sq = fmadd(zj, zj, z_l2_sq);
            }
            let z_l2 = z_l2_sq.sqrt();
            let err_scale = (z_fwd_max * (1.0 + p_sqrt)
                + ((n_red + p_eff + 4) as f64) * f64::EPSILON)
                * (1.0 + z_l2);

            // Pick up to `MAX_B2_PICK` rows with smallest normalized slack (most violated first).
            let mut best = [(f64::INFINITY, usize::MAX); MAX_B2_PICK];
            let mut n_picked = 0usize;
            {
                let a_ineq_norms = &ws.pre.a_ineq_norms;
                let z_pt = &ws.tier2.fz_col[..n_red];
                let row_state = &ws.tier2.row_state[..m_ineq];
                for i in 0..m_ineq {
                    if row_state[i] != 0 {
                        continue;
                    }
                    let a_row = &prob.a_ineq[i * n_red..(i + 1) * n_red];
                    let mut az = 0.0f64;
                    for j in 0..n_red {
                        az = fmadd(a_row[j], z_pt[j], az);
                    }
                    let b_row = &prob.b_th_ineq[i * p_eff..(i + 1) * p_eff];
                    let rhs = (0..p_eff).fold(prob.b_ineq[i], |s, t| fmadd(b_row[t], theta[t], s));
                    let raw_slack = rhs - az;
                    let a_nrm = a_ineq_norms[i].max(1e-30);
                    let err_est = a_nrm * err_scale;
                    if !raw_slack.is_finite() || raw_slack >= (10.0 * err_est).max(1e-6) {
                        continue;
                    }
                    let score = raw_slack / a_nrm;
                    if n_picked < MAX_B2_PICK {
                        best[n_picked] = (score, i);
                        n_picked += 1;
                        let mut pos = n_picked - 1;
                        while pos > 0 && best[pos].0 < best[pos - 1].0 {
                            best.swap(pos, pos - 1);
                            pos -= 1;
                        }
                    } else if score < best[MAX_B2_PICK - 1].0 {
                        best[MAX_B2_PICK - 1] = (score, i);
                        let mut pos = MAX_B2_PICK - 1;
                        while pos > 0 && best[pos].0 < best[pos - 1].0 {
                            best.swap(pos, pos - 1);
                            pos -= 1;
                        }
                    }
                }
            }
            if n_picked == 0 {
                break;
            }
            let prev_rows = sys.b_rhs.len();
            for &(_, idx) in &best[..n_picked] {
                ws.tier2.row_state[idx] = 2;
                if assemble_one_tier2_inactive_row_ws(
                    prob, laws, None, idx, z_mag, p_sqrt, box_guard, &mut sys, ws,
                ) {
                    const_infeas = true;
                    break;
                }
            }
            if const_infeas {
                finalize_tier2_system_ws(prob, laws, None, true, false, &mut sys);
                return LazyStageBOut::Ready {
                    sys,
                    const_infeas: true,
                    sub_center: None,
                };
            }
            if sys.b_rhs.len() == prev_rows {
                break;
            }
            let b2 = solve_chebyshev_ball_lp_fast_opts(
                &mut ws.cheb_scratch,
                &sys.a_rows,
                &sys.b_rhs,
                Some(&sys.row_err_norm),
                sys.b_rhs.len(),
                p_eff,
                true,
                unit_rows,
                true,
                0.0,
            );
            if b2.status == ChebStatus::Infeasible || b2.r_upper_64 < 0.0 {
                learn_tier2_lp_clause(prob, ws, prof, &laws.f_lam, &laws.f_z_red, &sys.row_kinds);
                ws.recycle_sys(sys);
                return LazyStageBOut::EarlyDone(make_infeasible_tier2_eval(
                    key,
                    p_eff,
                    laws.used_eft_ir,
                    laws.from_nullspace,
                ));
            }
            if b2.status == ChebStatus::Optimal
                && b2.r_lower_64 <= 0.0
                && b2.r_upper_64 <= sliver_cap
            {
                ws.recycle_sys(sys);
                return LazyStageBOut::EarlyDone(make_empty_tier2_eval(
                    key,
                    p_eff,
                    laws.used_eft_ir,
                    laws.from_nullspace,
                    b2,
                ));
            }
            if b2.status == ChebStatus::Optimal
                && b2.center.len() == p_eff
                && b2.center.iter().all(|v| v.is_finite())
            {
                sub_center = Some(b2.center);
            } else {
                sub_center = None;
                break;
            }
        }
    }

    // Not early-exited: complete remaining unassembled inactive rows into `sys` (zero duplication).
    let rem_cap = m_ineq + prob.k_th_norm + 2 * p_eff;
    if sys.b_rhs.capacity() < rem_cap {
        let extra = rem_cap - sys.b_rhs.len();
        sys.a_rows.reserve(extra * p_eff);
        sys.b_rhs.reserve(extra);
        sys.row_err_norm.reserve(extra);
        sys.row_kinds.reserve(extra);
    }
    for i in 0..m_ineq {
        if ws.tier2.row_state[i] != 0 {
            continue;
        }
        if assemble_one_tier2_inactive_row_ws(
            prob, laws, None, i, z_mag, p_sqrt, box_guard, &mut sys, ws,
        ) {
            const_infeas = true;
            break;
        }
    }
    finalize_tier2_system_ws(prob, laws, None, const_infeas, false, &mut sys);
    LazyStageBOut::Ready {
        sys,
        const_infeas,
        sub_center: if const_infeas { None } else { sub_center },
    }
}

/// Single-pass Tier-2 halfspace assembly with 0-LP active-dual box screen, lazy 106-bit `eft_dot`
/// cancellation protection, and optional `ExactAnchor` 106-bit centering.
pub(crate) fn assemble_tier2_system_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    laws: &Tier2Laws,
    exact_anchor: Option<ExactAnchor<'_>>,
    ws: &mut KktWorkspace,
) -> (KktSystem, bool) {
    let m_ineq = prob.m_ineq;
    let p_eff = prob.p_eff;
    let (mut sys, mut const_infeas) =
        assemble_tier2_dual_and_poly_ws(prob, key, laws, exact_anchor, false, ws);

    // Stage 2: Inactive primal rows.
    if !const_infeas {
        ws.tier2.is_active.resize(m_ineq, false);
        ws.tier2.is_active.fill(false);
        for &idx in &sys.active_ineq {
            ws.tier2.is_active[idx] = true;
        }
        let box_guard = 1.0 + ((p_eff + 8) as f64) * f64::EPSILON;
        let z_mag = (laws.f_z_red.iter().map(|v| v * v).sum::<f64>()
            + laws.g_z_red.iter().map(|v| v * v).sum::<f64>())
        .sqrt();
        let p_sqrt = (p_eff as f64).sqrt();

        for i in 0..m_ineq {
            if ws.tier2.is_active[i] {
                continue;
            }
            if assemble_one_tier2_inactive_row_ws(
                prob,
                laws,
                exact_anchor,
                i,
                z_mag,
                p_sqrt,
                box_guard,
                &mut sys,
                ws,
            ) {
                const_infeas = true;
                break;
            }
        }
    }

    finalize_tier2_system_ws(prob, laws, exact_anchor, const_infeas, true, &mut sys);
    (sys, const_infeas)
}

/// Re-solve `(z_c, lam_c)` directly at `center` reusing `factor_tier2_qr_h22_ws` + `solve_qr_nullspace_col_ws`.
pub(crate) fn reanchor_tier2_laws_at_center_exact(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &[f64],
    ws: &mut KktWorkspace,
) -> Option<(Vec<f64>, Vec<f64>)> {
    reanchor_tier2_laws_at_center_with_fwd(prob, sys, center, ws).map(|(zc, lc, _, _)| (zc, lc))
}

fn reanchor_tier2_laws_at_center_with_fwd(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &[f64],
    ws: &mut KktWorkspace,
) -> Option<(Vec<f64>, Vec<f64>, f64, f64)> {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = sys.active_ineq.len();
    if center.len() != p_eff || n_red == 0 {
        return None;
    }
    let mut rhs_z = vec![0.0f64; n_red];
    let mut rhs_b = vec![0.0f64; k];
    for i in 0..n_red {
        let (hi, lo) = eft_dot(&prob.f_th_red[i * p_eff..(i + 1) * p_eff], center);
        let (s, e) = two_sum(prob.f_red[i], hi);
        rhs_z[i] = -(s + (e + lo));
    }
    for (r, &idx) in sys.active_ineq.iter().enumerate() {
        let (hi, lo) = eft_dot(&prob.b_th_ineq[idx * p_eff..(idx + 1) * p_eff], center);
        let (s, e) = two_sum(prob.b_ineq[idx], hi);
        rhs_b[r] = s + (e + lo);
    }

    let apply_reanchor = |sys: &mut KktSystem, zc: &[f64], lc: &[f64]| {
        for i in 0..n_red {
            let (hi, lo) = eft_dot(&sys.f_z_red[i * p_eff..(i + 1) * p_eff], center);
            let (s, e) = two_sum(zc[i], -hi);
            sys.g_z_red[i] = s + (e - lo);
        }
        if sys.g_lam.len() == k && sys.f_lam.len() == k * p_eff {
            for r in 0..k {
                let (hi, lo) = eft_dot(&sys.f_lam[r * p_eff..(r + 1) * p_eff], center);
                let (s, e) = two_sum(lc[r], -hi);
                sys.g_lam[r] = s + (e - lo);
            }
        }
        sys.used_eft_ir = true;
    };

    if k > 0 && k <= n_red && prob.cond_h < 1e13 {
        if let Some(a_svd) =
            factor_tier2_qr_a_ws(prob, &sys.active_ineq, false, 1e-15, &mut ws.tier2)
        {
            if let Ok(fac) = factor_tier2_qr_h22_ws(prob, k, a_svd, &mut ws.tier2) {
                let m2 = n_red - k;
                ws.tier1
                    .arena_f64
                    .resize(6 * n_red + 7 * k + 6 * m2 + 8, 0.0);
                let mut zc = vec![0.0f64; n_red];
                let mut lc = vec![0.0f64; k];
                if let Ok((z_fwd, lam_fwd, _)) = solve_qr_nullspace_col_ws(
                    prob,
                    &sys.active_ineq,
                    &fac,
                    &ws.tier2,
                    &rhs_z,
                    &rhs_b,
                    ws.tier1.arena_f64.as_mut_slice(),
                    &mut zc,
                    &mut lc,
                ) {
                    apply_reanchor(sys, &zc, &lc);
                    ws.parent_cache.invalidate();
                    return Some((zc, lc, z_fwd, lam_fwd));
                }
            }
        }
    }

    let d = n_red + k;
    ws.tier2.rhs.resize(d, 0.0);
    ws.tier2.rhs[..n_red].copy_from_slice(&rhs_z);
    ws.tier2.rhs[n_red..d].copy_from_slice(&rhs_b);
    ws.tier2.sol.resize(d, 0.0);
    ws.tier2.kkt_mat.resize(d * d, 0.0);
    ws.tier2.kkt_mat[..d * d].fill(0.0);
    for i in 0..n_red {
        for j in 0..n_red {
            ws.tier2.kkt_mat[i * d + j] = prob.h_red[i * n_red + j];
        }
    }
    for (r, &idx) in sys.active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        for j in 0..n_red {
            ws.tier2.kkt_mat[j * d + (n_red + r)] = row[j];
            ws.tier2.kkt_mat[(n_red + r) * d + j] = row[j];
        }
    }
    let solver = RowEquilibratedKktSolver::factor(&ws.tier2.kkt_mat[..d * d], d).ok()?;
    ws.tier1.arena_f64.resize(4 * d, 0.0);
    let ir = solver
        .solve_with_eft_ir_ws(
            &ws.tier2.rhs[..d],
            &mut ws.tier2.sol[..d],
            6,
            &mut ws.tier1.arena_f64.as_mut_slice()[..4 * d],
        )
        .ok()?;
    if !ir.converged {
        return None;
    }
    let fwd = ir
        .forward_error_bound
        .max(ir.scaled_residual * 4.0)
        .max(1e-15);
    let zc = ws.tier2.sol[..n_red].to_vec();
    let lc = ws.tier2.sol[n_red..d].to_vec();
    apply_reanchor(sys, &zc, &lc);
    ws.parent_cache.invalidate();
    Some((zc, lc, fwd, fwd))
}
