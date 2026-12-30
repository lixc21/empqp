//! Fast candidate active-set evaluator with rank-1 updates, Tier-1 MGS QR, active-dual screening, and lazy cuts.
//!
//! # Architectural Boundary
//! Evaluates candidate active inequality sets before full [`KktSystem`] materialization by chaining
//! `licq_circuit` and [`crate::farkas_clause::FarkasClauseCache`] bitmask pruning, the unified Tier-1
//! active-set solver ([`crate::kkt::factor_and_solve_tier1_active`]), smart active-dual prior Chebyshev
//! LP screening, zero-LP chord-midpoint (`p_eff >= 1`) and outward-step witnesses (attaching recycled
//! [`CachedTier1Dual`] payloads onto chord/lazy-cut accepted entries), and mixed-precision `f32`/`f64`
//! Chebyshev ball LPs. Eliminates `FallbackFull` re-factorization ping-pong by materializing remaining
//! inactive rows directly on the already-computed `u` law whenever lazy-cut rounds finish early, and
//! escalating ill-conditioned or boundary-ambiguous candidates straight to Tier-1 MGS-QR or Tier-2.
//!
//! # Primary Types & Entry Points
//! - [`CandidateEval`]: Fast evaluation outcome (`Fast`, `StructuralLicq`, or `Full` fallback).
//! - [`evaluate_candidate`]: Main candidate evaluation entry point invoked during neighbor expansion.
//! - `ZERO_SLIVER_TOL`: Certified sub-nanometer zero-radius threshold (`1e-9`, strictly below `R_MIN`)
//!   preventing false Tier-2 QR escalations on `r* = 0` facet ridges.

use empqp_core::cheb_lp::{
    PackedChebBasis, PackedChebRow, PACKED_CHEB_BASIS_MAX_D, WARM_BASIS_INVALID,
};
use empqp_core::cpu::fmadd;
use empqp_core::linalg::neumaier_dot_with_err;
use empqp_core::lp::{CenterVec, ChebLpResult, ChebStatus};
use empqp_core::lp_f32::ChebLpF32Warm;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::graph::{classify_cheb_result, PendingEntry};
use crate::kkt::{
    append_domain_poly_rows, append_unit_box_rows, cheb_in_gray_band, encode_cheb_basis_from_kinds,
    evaluate_active_set_with_hint, evaluate_zero_dim_primal, factor_and_solve_tier1_active,
    mark_active_flags, materialize_ws_tier1_laws_into_sys, solve_cheb_lp_unified_opts_raw_warm,
    tighten_dual_row_errs_slice, CachedTier1Dual, ConstRowOutcome, KktEvalResult, KktWorkspace,
    LazyRowScratch, ProblemKktPrecomp, Tier1ActiveOutcome, Tier1Scratch, Tier1SolvedActive,
};
use crate::kkt_mgs_qr::MgsQrScratch;
use crate::kkt_witness::{
    check_orig_kkt_at_point, chord_witness_eligible, eval_u_and_lam, exact_inactive_row_norm_plus,
    materialize_inactive_row_unit, scan_chord_box_poly_dual, try_chord_midpoint_witness,
    try_unit_rows_outward_step_witness_with_tmid, verify_chord_midpoint_at_tmid, BlockWall,
    ChordWitnessOut,
};
use crate::prof::{PhaseBucket, PhaseProfiler, PruneCounter};
use crate::visited::CellState;

pub use crate::kkt_witness::FacetHint;

const ZERO_SLIVER_TOL: f64 = 1e-9;

/// Fast `O(d)` check whether a packed logical basis references any `Inactive` row.
/// Used to skip futile `prepare_raw_io_from_basis` scans on lazy-cut prefix LPs that
/// contain only `DomainBox` + `Dual` + `DomainPoly` rows.
#[inline]
fn basis_has_inactive_slot(basis: PackedChebBasis) -> bool {
    for &code in basis.as_slice() {
        if matches!(
            PackedChebBasis::decode_slot(code),
            Some(PackedChebRow::Inactive(_))
        ) {
            return true;
        }
    }
    false
}

/// Check whether any row in `lazy.row_err[0..q_cur]` trips the export radius-ambiguity test at `center`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn lazy_rows_ambiguous_at_point(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err: &[f64],
    q_cur: usize,
    p_eff: usize,
    center: &[f64],
    r_b: f64,
    r_lb_cert: f64,
    r_cut: f64,
) -> bool {
    let near_cap = 2.0 * r_b.max(1e-3);
    let cert_ok = r_lb_cert >= r_cut;
    for r in 0..q_cur {
        let err = row_err[r];
        if cert_ok && err <= 1e-4 {
            continue;
        }
        let row = &a_rows[r * p_eff..(r + 1) * p_eff];
        let dot = (0..p_eff).fold(0.0f64, |s, t| fmadd(row[t], center[t], s));
        let sl = b_rhs[r] - dot;
        if sl - err < r_cut || (sl < near_cap && err > 1e-4 * sl.abs().max(1.0)) {
            return true;
        }
    }
    false
}

/// Fast candidate evaluation outcome avoiding `KktSystem` materialization on rejected or lazily accepted candidates.
#[derive(Debug)]
pub enum CandidateEval {
    Fast {
        state: CellState,
        entry: Option<PendingEntry>,
        max_kkt_residual: f64,
    },
    StructuralLicq,
    Full(KktEvalResult),
}

enum FastEvalAction {
    Done(CandidateEval),
    RetryMgsQr,
    EscalateTier2,
}

#[inline]
fn gray_band_action(solved: &Tier1SolvedActive, prob: &NormalizedProblem<'_>) -> FastEvalAction {
    if solved.can_retry_mgs(prob) {
        FastEvalAction::RetryMgsQr
    } else {
        FastEvalAction::EscalateTier2
    }
}

#[inline]
fn done_infeas() -> FastEvalAction {
    FastEvalAction::Done(CandidateEval::Fast {
        state: CellState::Infeas,
        entry: None,
        max_kkt_residual: 0.0,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn done_fast_entry(
    key: &ActiveSetKey,
    state: CellState,
    center: CenterVec,
    radius: f64,
    r_lower_64: f64,
    is_radius_lower_bound: bool,
    used_mgs_qr: bool,
    max_kkt_residual: f64,
    cached_dual: Option<Box<CachedTier1Dual>>,
    r_cut: f64,
) -> FastEvalAction {
    FastEvalAction::Done(CandidateEval::Fast {
        state,
        entry: Some(PendingEntry::new(
            key.clone(),
            center,
            radius,
            r_lower_64,
            is_radius_lower_bound,
            used_mgs_qr,
            false,
            false,
            false,
            state == CellState::Thin,
            max_kkt_residual,
            None,
            cached_dual,
            r_cut,
        )),
        max_kkt_residual,
    })
}

#[inline]
fn append_lazy_unit_box_rows(p_eff: usize, lazy: &mut LazyRowScratch) {
    append_unit_box_rows(
        p_eff,
        &mut lazy.a_rows,
        &mut lazy.b_rhs,
        &mut lazy.row_err,
        &mut lazy.row_kinds,
    );
    lazy.raw_grad_norm.resize(lazy.b_rhs.len(), 0.0);
}

/// Tighten lazy rows on export ambiguity; returns `true` if caller should retry MGS-QR.
#[allow(clippy::too_many_arguments)]
fn check_lazy_rows_ambig_or_tighten(
    prob: &NormalizedProblem<'_>,
    solved: &mut Tier1SolvedActive,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
    q_cur: usize,
    center: &[f64],
    r_b: f64,
    r_lb_cert: f64,
    r_cut: f64,
) -> bool {
    let p_eff = prob.p_eff;
    let is_ambig = |lazy: &LazyRowScratch| {
        lazy_rows_ambiguous_at_point(
            &lazy.a_rows,
            &lazy.b_rhs,
            &lazy.row_err,
            q_cur,
            p_eff,
            center,
            r_b,
            r_lb_cert,
            r_cut,
        )
    };
    if !is_ambig(&ws.tier1.lazy) {
        return false;
    }
    if solved.can_try_comp() {
        let t_comp = prof.start();
        let _ = solved.tighten_emitted_rows_comp(prob, ws, q_cur, (0.1 * r_cut).min(1e-5));
        prof.stop(PhaseBucket::ChkKkt, t_comp);
    }
    solved.can_retry_mgs(prob) && is_ambig(&ws.tier1.lazy)
}

#[inline]
fn should_use_dual_slab(prob: &NormalizedProblem<'_>) -> bool {
    prob.m_ineq <= 128
        && prob
            .m_ineq
            .saturating_mul(prob.n_red)
            .saturating_mul(prob.p_eff)
            <= 65_536
}

#[allow(clippy::too_many_arguments)]
fn cache_expandable_lazy_kkt(
    prob: &NormalizedProblem<'_>,
    solved: &Tier1SolvedActive,
    key: &ActiveSetKey,
    ws: &mut KktWorkspace,
    cheb: &ChebLpResult,
    kkt_res: f64,
    warm_basis: PackedChebBasis,
) {
    let p_eff = prob.p_eff;
    if let Some((_, prev_sys, _, _)) = ws.cache.last_lp.take() {
        ws.recycle_sys(prev_sys);
    }
    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);
    let record_grad_norm =
        ws.cache.clause_cache.is_unit_prop_enabled() && ws.cache.clause_cache.len() > 0;
    sys.active_ineq.extend_from_slice(&ws.tier1.active_idx);
    sys.q_rows = ws.tier1.lazy.b_rhs.len();
    sys.a_rows.extend_from_slice(&ws.tier1.lazy.a_rows);
    sys.b_rhs.extend_from_slice(&ws.tier1.lazy.b_rhs);
    sys.row_err_norm.extend_from_slice(&ws.tier1.lazy.row_err);
    if record_grad_norm && ws.tier1.lazy.raw_grad_norm.len() == ws.tier1.lazy.b_rhs.len() {
        sys.row_raw_grad_norm
            .extend_from_slice(&ws.tier1.lazy.raw_grad_norm);
    }
    sys.row_kinds.extend_from_slice(&ws.tier1.lazy.row_kinds);
    sys.tier1_gram_amp = solved.amp_dual;
    sys.tier1_inv_r_fro = if solved.k == 0 {
        0.0
    } else {
        solved.inv_r_fro2.max(0.0).sqrt()
    };
    sys.f_u_fro = solved.u_f_fro;
    sys.tier1_factor = solved.export_cached_factor(prob, ws, true);
    sys.set_warm_basis(warm_basis);

    let need_primal_law = solved.is_mgs_qr() || !sys.tier1_factor.has_factor(solved.k);
    if prob.l_h.is_some() && prob.u_shift_c.is_some() && prob.u_shift_th.is_some() {
        materialize_ws_tier1_laws_into_sys(prob, ws, need_primal_law, &mut sys);
    }
    ws.cache.last_lp = Some((key.clone(), sys, cheb.clone(), kkt_res));
}

fn pack_cached_tier1_dual(
    prob: &NormalizedProblem<'_>,
    solved: &Tier1SolvedActive,
    ws: &mut KktWorkspace,
    warm_basis: PackedChebBasis,
) -> Box<CachedTier1Dual> {
    let (k, n_red, p_eff) = (solved.k, prob.n_red, prob.p_eff);
    let mut dual = ws.take_recycled_dual();
    let has_u_law = solved.is_mgs_qr();
    let has_comp = solved.comp_inact_params.is_some()
        && ws.tier1.comp.err_lam.len() == k
        && ws.tier1.comp.err_u_tot.len() == n_red
        && ws.tier1.comp.u_box_mag.len() == n_red;
    let u_law_len = if has_u_law { n_red * p_eff + n_red } else { 0 };
    let max_f64 = k * p_eff + k + u_law_len + k * k + if has_comp { k + 2 * n_red } else { 0 };
    dual.data.reserve(max_f64);
    dual.set_active_from_usize(&ws.tier1.active_idx);
    dual.n_red = n_red as u16;
    dual.p_eff = p_eff as u16;
    dual.has_u_law = has_u_law;
    dual.data.extend_from_slice(&ws.tier1.f_lam_tilde);
    dual.data.extend_from_slice(&ws.tier1.g_lam_tilde);
    if has_u_law {
        debug_assert!(solved.u_law_ready);
        dual.data.extend_from_slice(&ws.tier1.f_u);
        dual.data.extend_from_slice(&ws.tier1.g_u);
    }
    let (factor_kind, factor_has_mat, factor_gen, factor_min_d, factor_max_d) =
        solved.append_factor_mat_into(prob, ws, &mut dual.data);
    dual.factor_kind = factor_kind;
    dual.factor_has_mat = factor_has_mat;
    dual.factor_gen = factor_gen;
    dual.factor_min_d = factor_min_d;
    dual.factor_max_d = factor_max_d;
    dual.warm_basis = warm_basis;
    if has_comp {
        let (c_w, c_self, dense_u_err) = solved.comp_inact_params.unwrap();
        dual.data.extend_from_slice(&ws.tier1.comp.err_lam);
        dual.data.extend_from_slice(&ws.tier1.comp.err_u_tot);
        dual.data.extend_from_slice(&ws.tier1.comp.u_box_mag);
        dual.comp_valid = true;
        dual.comp_c_w = c_w;
        dual.comp_c_self = c_self;
        dual.comp_dense_u_err = dense_u_err;
    }
    dual.inv_r_fro2 = solved.inv_r_fro2;
    dual.amp = solved.amp;
    dual.amp_dual = solved.amp_dual;
    dual.active_w_input_scale = solved.active_w_input_scale;
    dual.u_eff_mag = solved.u_eff_mag;
    dual.f_u_fro = solved.u_f_fro;
    debug_assert_eq!(dual.data.len(), dual.expected_data_len());
    dual
}

enum MatOneOut {
    Ok { pushed: bool, comp_tightened: bool },
    Infeasible(Option<usize>),
    Ambiguous,
}

/// Materialize one inactive row `idx` into `t1.lazy`, retrying once with MGS componentwise bounds on ambiguity.
#[allow(clippy::too_many_arguments)]
fn materialize_one_inactive_into_lazy(
    prob: &NormalizedProblem<'_>,
    solved: &mut Tier1SolvedActive,
    pre: &ProblemKktPrecomp,
    mgs: &mut MgsQrScratch,
    t1: &mut Tier1Scratch,
    idx: usize,
    dual_range: (usize, usize),
) -> MatOneOut {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let mut comp_tightened = false;
    loop {
        let mat_comp = solved.inact_comp_err(pre, &t1.comp);
        let (m_out, pushed) = materialize_inactive_row_unit(
            &pre.a_u_unit,
            &pre.w_const_unit,
            &pre.w_th_unit,
            &pre.a_u_norms,
            &t1.f_u,
            &t1.g_u,
            n_red,
            p_eff,
            solved.amp,
            solved.u_eff_mag,
            mat_comp,
            idx,
            &mut t1.lazy.a_rows,
            &mut t1.lazy.b_rhs,
            &mut t1.lazy.row_err,
            Some(&mut t1.lazy.raw_grad_norm),
            &mut t1.lazy.row_kinds,
        );
        if matches!(m_out, ConstRowOutcome::Ambiguous)
            && solved
                .try_mgs_comp_bounds_parts(prob, pre, mgs, t1)
                .is_some()
        {
            comp_tightened = true;
            tighten_dual_row_errs_slice(
                &t1.active_idx,
                &t1.f_lam_tilde,
                &t1.g_lam_tilde,
                &t1.comp.err_lam,
                &t1.lazy.row_kinds,
                &mut t1.lazy.row_err,
                dual_range.0,
                dual_range.1,
                p_eff,
            );
            continue;
        }
        return match m_out {
            ConstRowOutcome::Ok => MatOneOut::Ok {
                pushed,
                comp_tightened,
            },
            ConstRowOutcome::Infeasible(infeas_opt) => {
                MatOneOut::Infeasible(infeas_opt.map(|(inact_j, _)| inact_j))
            }
            ConstRowOutcome::Ambiguous => MatOneOut::Ambiguous,
        };
    }
}

/// Evaluate one unmaterialized inactive row with exact Neumaier dots + tight exact-norm fallback.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_lazy_inactive_row_scalar(
    pre: &ProblemKktPrecomp,
    f_u: &[f64],
    u_hat: &[f64],
    err_u_tot: &[f64],
    center: &[f64],
    i: usize,
    n_red: usize,
    p_eff: usize,
    th_norm: f64,
    u_hat_norm: f64,
    c_round: f64,
    amp: f64,
    u_eff_mag: f64,
    u_f_fro: f64,
    use_comp_lazy: bool,
    comp_c_w: f64,
    comp_c_self: f64,
    comp_dense_u_err: f64,
    r_req: f64,
    min_ratio: &mut f64,
    all_mu_pos: &mut bool,
    viol_cands: &mut Vec<(f64, usize)>,
) -> bool {
    let au = &pre.a_u_unit[i * n_red..(i + 1) * n_red];
    let wt = &pre.w_th_unit[i * p_eff..(i + 1) * p_eff];
    let (dot_u, err_u) = neumaier_dot_with_err(au, u_hat);
    let (dot_wt, err_wt) = neumaier_dot_with_err(wt, center);
    let au_nrm = if pre.a_u_norms[i] > 0.0 { 1.0 } else { 0.0 };
    let wtn = pre.w_th_norms[i];
    let wci = pre.w_const_unit[i];
    let norm_mu_err = amp * (au_nrm * u_eff_mag * (1.0 + th_norm) + wci.abs() + wtn + 1e-30);
    let norm_u_err = amp * (au_nrm * u_eff_mag + wtn + 1e-30);
    let (err_mu, err_u_bnd, comp_err_i) = if use_comp_lazy {
        let mut err_u_row = 0.0f64;
        for d in 0..n_red {
            err_u_row = fmadd(au[d].abs(), err_u_tot[d], err_u_row);
        }
        let err_i_raw = comp_c_w * pre.w_input_scale[i]
            + err_u_row
            + comp_dense_u_err * au_nrm
            + comp_c_self * (wci.abs() + wtn * th_norm + dot_u.abs());
        let err_u_b = err_i_raw.min(norm_u_err);
        (err_i_raw.min(norm_mu_err), err_u_b, Some(err_u_b))
    } else {
        (norm_mu_err, norm_u_err, None)
    };
    let mu_lo = (wci + dot_wt - dot_u)
        - err_u
        - err_wt
        - c_round * (wci.abs() + wtn * th_norm + au_nrm * u_hat_norm)
        - err_mu;
    let u_plus = (1.0 + c_round) * (wtn + au_nrm * u_f_fro) + err_u_bnd;
    if !mu_lo.is_finite() || !u_plus.is_finite() {
        return false;
    }
    if mu_lo <= 0.0 {
        *all_mu_pos = false;
    }
    let mut ratio = if u_plus > 0.0 {
        mu_lo / u_plus
    } else if mu_lo > 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    if mu_lo > 0.0 && ratio < r_req {
        let u_exact = exact_inactive_row_norm_plus(
            au, wt, f_u, n_red, p_eff, au_nrm, wtn, u_f_fro, u_eff_mag, c_round, amp, comp_err_i,
        );
        if !u_exact.is_finite() {
            return false;
        }
        ratio = if u_exact > 0.0 {
            mu_lo / u_exact
        } else {
            f64::INFINITY
        };
    }
    *min_ratio = (*min_ratio).min(ratio);
    if mu_lo <= 0.0 || ratio < r_req {
        viol_cands.push((ratio, i));
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn f32_hi_pad_lazy(v: f64) -> f32 {
    crate::kkt_precomp::f64_to_f32_nonneg_hi(v * (1.0 + 32.0 * (f32::EPSILON as f64)))
}

#[cfg(target_arch = "x86_64")]
use crate::kkt_witness::higham_gamma_f32 as higham_gamma_f32_lazy;

/// 8-wide `f32` SoA AVX2 lazy-cut inactive scanner: reads half the memory bandwidth at 2x SIMD
/// width with 2 vector accumulators (`v_u`, `v_wt`) instead of 5 `f64` accumulators, fast-skipping
/// over 98% of strictly satisfied rows (`mu_lo_32 >= r_req_hi * u_plus_hi`) with ZERO `f64` loads
/// and ZERO `viol_cands` pushes. Any tight, violated, or non-finite lane falls back to exact `f64`
/// [`eval_lazy_inactive_row_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_lazy_inactive_avx2_f32(
    pre: &ProblemKktPrecomp,
    materialized: &[bool],
    f_u: &[f64],
    u_hat: &[f64],
    err_u_tot: &[f64],
    center: &[f64],
    u_32: &[f32],
    th_32: &[f32],
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    th_norm: f64,
    u_hat_norm: f64,
    c_round: f64,
    amp: f64,
    u_eff_mag: f64,
    u_f_fro: f64,
    use_comp_lazy: bool,
    comp_c_w: f64,
    comp_c_self: f64,
    comp_dense_u_err: f64,
    r_req: f64,
    min_ratio: &mut f64,
    all_mu_pos: &mut bool,
    viol_cands: &mut Vec<(f64, usize)>,
) -> bool {
    use core::arch::x86_64::*;

    let skip_ratio = if r_req > 0.0 { r_req } else { 1e-12_f64 };
    let u64_half = 0.5 * f64::EPSILON;
    let u32_half = 0.5 * (f32::EPSILON as f64);
    let pad_f32 = 1.0 + 8.0 * u32_half;
    let pad_n4 = 1.0 + crate::kkt_precomp::higham_gamma_kkt(n_red + 4);
    let pad_p4 = 1.0 + crate::kkt_precomp::higham_gamma_kkt(p_eff + 4);
    let u_nrm_ub = u_hat_norm * pad_n4;
    let th_nrm_ub = th_norm * pad_p4;
    let g32_n6 = higham_gamma_f32_lazy(n_red + 6);
    let g32_p6 = higham_gamma_f32_lazy(p_eff + 6);
    let f32_min = f32::MIN_POSITIVE as f64;

    let au_err_c = pad_f32 * (g32_n6 + c_round) * u_nrm_ub;
    let wt_err_c = pad_f32 * (g32_p6 + c_round) * th_nrm_ub;
    let wc_err_c = pad_f32 * (5.0 * u32_half + c_round);
    let sub_c = pad_f32 * ((2 * n_red + 2 * p_eff + 24) as f64) * f32_min;

    let err_u_tot_l2 = if use_comp_lazy {
        let mut s2 = 0.0f64;
        for d in 0..n_red {
            let e = *err_u_tot.get_unchecked(d);
            s2 = fmadd(e, e, s2);
        }
        s2.sqrt() * pad_n4
    } else {
        0.0
    };
    let au_unit_pad = 1.0 + 4.0 * u64_half;
    let comp_au_fixed =
        au_unit_pad * err_u_tot_l2 + comp_dense_u_err + comp_c_self * au_unit_pad * u_nrm_ub;
    let comp_self_th = comp_c_self * th_nrm_ub;

    let v_zero = _mm256_setzero_ps();
    let v_zero_i = _mm_setzero_si128();
    let v_au_err_hi = _mm256_set1_ps(f32_hi_pad_lazy(au_err_c));
    let v_wt_err_hi = _mm256_set1_ps(f32_hi_pad_lazy(wt_err_c));
    let v_wc_err_hi = _mm256_set1_ps(f32_hi_pad_lazy(wc_err_c));
    let v_sub_hi = _mm256_set1_ps(f32_hi_pad_lazy(sub_c));
    let v_amp_hi = _mm256_set1_ps(f32_hi_pad_lazy(amp));
    let v_amp_u_th_hi = _mm256_set1_ps(f32_hi_pad_lazy(amp * u_eff_mag * (1.0 + th_nrm_ub)));
    let v_amp_u_hi = _mm256_set1_ps(f32_hi_pad_lazy(amp * u_eff_mag));
    let v_amp_tiny_hi = _mm256_set1_ps(f32_hi_pad_lazy(amp * 1e-30 + 4.0 * f32_min));
    let v_comp_cw_hi = _mm256_set1_ps(f32_hi_pad_lazy(comp_c_w));
    let v_comp_au_hi = _mm256_set1_ps(f32_hi_pad_lazy(comp_au_fixed));
    let v_comp_self_hi = _mm256_set1_ps(f32_hi_pad_lazy(comp_c_self));
    let v_comp_th_hi = _mm256_set1_ps(f32_hi_pad_lazy(comp_self_th));
    let v_one_cr_hi = _mm256_set1_ps(f32_hi_pad_lazy(1.0 + c_round));
    let v_uf_hi = _mm256_set1_ps(f32_hi_pad_lazy((1.0 + c_round) * u_f_fro));
    let v_shrink = _mm256_set1_ps(1.0_f32 - 8.0 * f32::EPSILON);
    let v_grow = _mm256_set1_ps(1.0_f32 + 8.0 * f32::EPSILON);
    let skip_hi_32 = f32_hi_pad_lazy(skip_ratio);
    let v_skip_hi = _mm256_set1_ps(skip_hi_32);
    let can_fast_skip = skip_hi_32.is_finite()
        && au_err_c.is_finite()
        && wt_err_c.is_finite()
        && wc_err_c.is_finite();

    let mat_ptr = materialized.as_ptr();
    let tile_stride = (n_red + p_eff) * 8;
    let aosoa_ptr = pre.au_wt_aosoa8_f32.as_ptr();
    let wc_base = pre.w_const_unit_f32.as_ptr();
    let has_ptr = pre.has_au_f32.as_ptr();
    let wtn_ptr = pre.w_th_norms_f32_hi.as_ptr();
    let wca_ptr = pre.w_const_abs_f32_hi.as_ptr();
    let win_ptr = pre.w_input_scale_f32_hi.as_ptr();
    let u_ptr = u_32.as_ptr();
    let th_ptr = th_32.as_ptr();

    let mut any_fast_skipped = false;
    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(8);
        let open_m: u32 = if nl == 8 {
            let v_mat = _mm_loadl_epi64(mat_ptr.add(i) as *const __m128i);
            (_mm_movemask_epi8(_mm_cmpeq_epi8(v_mat, v_zero_i)) as u32) & 0xFF
        } else {
            let mut m = 0u32;
            for l in 0..nl {
                if !*mat_ptr.add(i + l) {
                    m |= 1u32 << l;
                }
            }
            m
        };
        if open_m == 0 {
            i += 8;
            continue;
        }

        let mut need_m = open_m;
        if can_fast_skip {
            let blk_ptr = aosoa_ptr.add((i >> 3) * tile_stride);
            let au_ptr = blk_ptr;
            let wt_ptr = blk_ptr.add(n_red * 8);
            let mut v_u_a = v_zero;
            let mut v_u_b = v_zero;
            let mut j = 0usize;
            while j + 2 <= n_red {
                let av0 = _mm256_loadu_ps(au_ptr.add(j * 8));
                let av1 = _mm256_loadu_ps(au_ptr.add((j + 1) * 8));
                v_u_a = _mm256_fmadd_ps(av0, _mm256_set1_ps(*u_ptr.add(j)), v_u_a);
                v_u_b = _mm256_fmadd_ps(av1, _mm256_set1_ps(*u_ptr.add(j + 1)), v_u_b);
                j += 2;
            }
            let mut v_u = _mm256_add_ps(v_u_a, v_u_b);
            if j < n_red {
                let av = _mm256_loadu_ps(au_ptr.add(j * 8));
                v_u = _mm256_fmadd_ps(av, _mm256_set1_ps(*u_ptr.add(j)), v_u);
            }

            let mut v_wt_a = v_zero;
            let mut v_wt_b = v_zero;
            let mut t = 0usize;
            while t + 2 <= p_eff {
                let wv0 = _mm256_loadu_ps(wt_ptr.add(t * 8));
                let wv1 = _mm256_loadu_ps(wt_ptr.add((t + 1) * 8));
                v_wt_a = _mm256_fmadd_ps(wv0, _mm256_set1_ps(*th_ptr.add(t)), v_wt_a);
                v_wt_b = _mm256_fmadd_ps(wv1, _mm256_set1_ps(*th_ptr.add(t + 1)), v_wt_b);
                t += 2;
            }
            let mut v_wt = _mm256_add_ps(v_wt_a, v_wt_b);
            if t < p_eff {
                let wv = _mm256_loadu_ps(wt_ptr.add(t * 8));
                v_wt = _mm256_fmadd_ps(wv, _mm256_set1_ps(*th_ptr.add(t)), v_wt);
            }

            let v_wc = _mm256_loadu_ps(wc_base.add(i));
            let v_mu = _mm256_sub_ps(_mm256_add_ps(v_wc, v_wt), v_u);

            let v_has = _mm256_loadu_ps(has_ptr.add(i));
            let v_wtn = _mm256_loadu_ps(wtn_ptr.add(i));
            let v_wca = _mm256_loadu_ps(wca_ptr.add(i));

            let mut v_err_tot = _mm256_fmadd_ps(v_has, v_au_err_hi, v_sub_hi);
            v_err_tot = _mm256_fmadd_ps(v_wtn, v_wt_err_hi, v_err_tot);
            v_err_tot = _mm256_fmadd_ps(v_wca, v_wc_err_hi, v_err_tot);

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
            let (v_err_mu_hi, v_err_u_hi) = if use_comp_lazy {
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

            let v_mu_lo = _mm256_mul_ps(
                _mm256_sub_ps(v_mu, _mm256_add_ps(v_err_tot, v_err_mu_hi)),
                v_shrink,
            );
            let v_u_raw_hi = _mm256_fmadd_ps(v_has, v_uf_hi, _mm256_mul_ps(v_one_cr_hi, v_wtn));
            let v_u_plus_hi = _mm256_mul_ps(_mm256_add_ps(v_u_raw_hi, v_err_u_hi), v_grow);

            let v_fin = _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(v_mu, v_mu), v_zero);
            let v_pass = _mm256_and_ps(
                _mm256_and_ps(
                    v_fin,
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GT_OQ>(v_mu_lo, v_zero),
                        _mm256_cmp_ps::<_CMP_GT_OQ>(v_u_plus_hi, v_zero),
                    ),
                ),
                _mm256_cmp_ps::<_CMP_GE_OQ>(v_mu_lo, _mm256_mul_ps(v_skip_hi, v_u_plus_hi)),
            );
            let pass_m = _mm256_movemask_ps(v_pass) as u32;
            if (open_m & pass_m) != 0 {
                any_fast_skipped = true;
            }
            need_m = open_m & !pass_m;
        }

        while need_m != 0 {
            let l = need_m.trailing_zeros() as usize;
            need_m &= need_m - 1;
            let row_i = i + l;
            if !eval_lazy_inactive_row_scalar(
                pre,
                f_u,
                u_hat,
                err_u_tot,
                center,
                row_i,
                n_red,
                p_eff,
                th_norm,
                u_hat_norm,
                c_round,
                amp,
                u_eff_mag,
                u_f_fro,
                use_comp_lazy,
                comp_c_w,
                comp_c_self,
                comp_dense_u_err,
                r_req,
                min_ratio,
                all_mu_pos,
                viol_cands,
            ) {
                return false;
            }
        }
        i += 8;
    }
    if any_fast_skipped {
        *min_ratio = (*min_ratio).min(skip_ratio);
    }
    true
}

#[inline]
fn init_lazy_prefix_warm_lp<'a>(
    cheb_scratch: &'a mut empqp_core::lp_f32::ChebLpScratch,
    warm: &mut crate::kkt::ChebWarmCache,
    lazy: &crate::kkt::LazyRowScratch,
    prefix_warm_hint: PackedChebBasis,
    dual_poly_end: usize,
    max_q: usize,
    p_eff: usize,
) -> Result<Option<ChebLpF32Warm<'a>>, ChebLpResult> {
    let warm_in_ok = (2..=32).contains(&p_eff)
        && !prefix_warm_hint.is_empty()
        && !basis_has_inactive_slot(prefix_warm_hint)
        && warm.prepare_raw_io_from_basis(
            prefix_warm_hint,
            &lazy.row_kinds[..dual_poly_end],
            p_eff,
            false,
        );
    let warm_in_opt = warm_in_ok.then(|| &warm.raw_io[..p_eff + 1]);
    ChebLpF32Warm::new_unit_box_prefix_warm(
        cheb_scratch,
        &lazy.a_rows,
        &lazy.b_rhs,
        &lazy.row_err,
        dual_poly_end,
        max_q,
        p_eff,
        warm_in_opt,
    )
}

#[inline(always)]
fn finish_warm_lp_basis(
    warm_lp: Option<ChebLpF32Warm<'_>>,
    loop_raw_basis: &mut [u32; 33],
    has_loop_raw: &mut bool,
    row_kinds: &[crate::kkt::RowKind],
    p_eff: usize,
    fallback: PackedChebBasis,
) -> PackedChebBasis {
    if (2..=32).contains(&p_eff) {
        if let Some(ref w) = warm_lp {
            if w.export_basis_rows(&mut loop_raw_basis[..p_eff + 1]) {
                *has_loop_raw = true;
            }
        }
    }
    let _ = warm_lp;
    if *has_loop_raw && (2..=32).contains(&p_eff) {
        encode_cheb_basis_from_kinds(&loop_raw_basis[..p_eff + 1], row_kinds, p_eff, false)
    } else {
        fallback
    }
}

/// Unified Chebyshev LP post-processing shared by `!use_lazy_cuts`, `use_lazy_cuts` (`n_unmat == 0`),
/// and post-loop full materialization on the already-computed `u` law.
#[allow(clippy::too_many_arguments)]
fn finalize_tier1_cheb_outcome(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    eps_target: f64,
    solved: &mut Tier1SolvedActive,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
    mut cheb: ChebLpResult,
    include_unit_box: bool,
    is_lazy_path: bool,
    mut term_basis: PackedChebBasis,
) -> FastEvalAction {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let q_cur = ws.tier1.lazy.b_rhs.len();

    if solved.can_try_comp() {
        let need_retry_comp = match cheb.status {
            ChebStatus::Optimal => cheb_in_gray_band(&cheb, r_cut, eps_target),
            ChebStatus::AmbiguousConstantRow { .. } => solved.is_mgs_qr() || is_lazy_path,
            _ => false,
        };
        if need_retry_comp {
            let t_comp = prof.start();
            let tightened = solved.tighten_emitted_rows_comp(prob, ws, q_cur, 0.0);
            prof.stop(PhaseBucket::ChkKkt, t_comp);
            if tightened.is_some() {
                let t_lp2 = prof.start();
                if (2..=32).contains(&p_eff) {
                    if !term_basis.is_empty() {
                        let _ = ws.warm.prepare_raw_io_from_basis(
                            term_basis,
                            &ws.tier1.lazy.row_kinds[..q_cur],
                            p_eff,
                            include_unit_box,
                        );
                    } else {
                        ws.warm.raw_io[..p_eff + 1].fill(WARM_BASIS_INVALID);
                    }
                }
                let (c2, b2) = solve_cheb_lp_unified_opts_raw_warm(
                    &mut ws.warm,
                    &mut ws.cheb_scratch,
                    &ws.tier1.lazy.a_rows,
                    &ws.tier1.lazy.b_rhs,
                    &ws.tier1.lazy.row_err,
                    &ws.tier1.lazy.row_kinds,
                    q_cur,
                    p_eff,
                    include_unit_box,
                    true,
                    include_unit_box,
                    r_cut,
                );
                cheb = c2;
                if !b2.is_empty() {
                    term_basis = b2;
                }
                prof.stop(PhaseBucket::ChkLp, t_lp2);
            }
        }
    }

    if cheb.status == ChebStatus::Infeasible
        || (cheb.status == ChebStatus::Optimal && cheb.r_upper_64 < 0.0)
    {
        ws.warm.record_infeas_basis(key, term_basis);
        ws.warm.clear_same_key_retry_basis();
        solved.learn_clause_from_lp(ws, Some(prof), None, true, 0);
        if is_lazy_path {
            prof.inc_counter(PruneCounter::LazyCutInfeas);
        }
        return done_infeas();
    }
    if cheb_in_gray_band(&cheb, r_cut, eps_target) {
        ws.warm.set_same_key_retry_basis(key, term_basis);
        return gray_band_action(solved, prob);
    }

    let st = classify_cheb_result(&cheb, r_cut);
    if !st.is_expandable() {
        ws.warm.clear_same_key_retry_basis();
        return FastEvalAction::Done(CandidateEval::Fast {
            state: st,
            entry: None,
            max_kkt_residual: 0.0,
        });
    }

    let mut kkt_res = 0.0f64;
    if st == CellState::Region && prob.raw.n_eq > prob.rank_eq {
        let pre = &*ws.pre;
        let t1 = &mut ws.tier1;
        eval_u_and_lam(
            &t1.f_u,
            &t1.g_u,
            &t1.f_lam_tilde,
            &t1.g_lam_tilde,
            n_red,
            solved.k,
            p_eff,
            &cheb.center,
            &mut t1.lazy.u_hat,
            &mut t1.lazy.lam_hat,
        );
        kkt_res = check_orig_kkt_at_point(
            prob,
            pre,
            &t1.active_idx,
            &cheb.center,
            &t1.lazy.u_hat,
            &t1.lazy.lam_hat,
        );
        if !kkt_res.is_finite() || kkt_res > 5e-10 {
            ws.warm.set_same_key_retry_basis(key, term_basis);
            return gray_band_action(solved, prob);
        }
    }

    if st == CellState::Region
        && cheb.center.len() == p_eff
        && check_lazy_rows_ambig_or_tighten(
            prob,
            solved,
            ws,
            prof,
            q_cur,
            &cheb.center,
            cheb.radius.max(cheb.r_lower_64),
            cheb.r_lower_64,
            r_cut,
        )
    {
        ws.warm.set_same_key_retry_basis(key, term_basis);
        return FastEvalAction::RetryMgsQr;
    }

    if include_unit_box {
        append_lazy_unit_box_rows(p_eff, &mut ws.tier1.lazy);
    }
    ws.tier1.lazy.set_last_lazy_complete(key);
    ws.warm.clear_same_key_retry_basis();
    let is_rad_lb = !cheb.r_upper_64.is_finite()
        || (cheb.r_upper_64 - cheb.radius) > 5e-7 * (1.0 + cheb.radius.abs());
    let cached_dual = if should_use_dual_slab(prob) {
        if ws.cache.last_lp.as_ref().is_some_and(|(ck, ..)| ck == key) {
            if let Some((_, prev_sys, _, _)) = ws.cache.last_lp.take() {
                ws.recycle_sys(prev_sys);
            }
        }
        solved.ensure_export_comp_bounds(prob, ws, r_cut);
        Some(pack_cached_tier1_dual(prob, solved, ws, term_basis))
    } else {
        cache_expandable_lazy_kkt(prob, solved, key, ws, &cheb, kkt_res, term_basis);
        None
    };
    done_fast_entry(
        key,
        st,
        cheb.center,
        cheb.radius,
        cheb.r_lower_64,
        is_rad_lb,
        solved.is_mgs_qr(),
        kkt_res,
        cached_dual,
        r_cut,
    )
}

/// Fast candidate evaluator chaining `licq_circuit` pruning, unified Tier-1 factorization
/// (`k == 0`, rank-1, fresh Gram Cholesky, two-pass MGS QR), unconditional active-dual screening,
/// chord/outward-step witnesses, and Chebyshev LP without `FallbackFull` ping-pong.
fn try_evaluate_candidate_fast(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    facet_hint: Option<FacetHint<'_>>,
    force_mgs: bool,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
) -> FastEvalAction {
    const LAZY_CUT_MIN_INACTIVE: usize = 36;
    let (n_red, m_ineq, p_eff, k) = (prob.n_red, prob.m_ineq, prob.p_eff, key.len());
    if k > n_red {
        return FastEvalAction::Done(CandidateEval::StructuralLicq);
    }
    if !force_mgs && k >= 1 {
        ws.sync_from_shared_licq();
        if ws.cache.is_licq_superset(key) {
            prof.inc_counter(PruneCounter::LicqCircuit);
            return FastEvalAction::Done(CandidateEval::StructuralLicq);
        }
    }
    if n_red == 0 {
        return FastEvalAction::Done(CandidateEval::Full(evaluate_zero_dim_primal(
            prob,
            key,
            r_cut,
            ws,
            Some(prof),
            false,
        )));
    }
    {
        let pre = &*ws.pre;
        if prob.l_h.is_none()
            || prob.cond_l_h > 1e4
            || !pre.tier1_a_u_valid
            || pre.a_u_unit.len() != m_ineq * n_red
            || (prob.k_th_norm > 0 && !prob.a_th_norm_is_unit)
        {
            return FastEvalAction::EscalateTier2;
        }
    }

    let t_kkt = prof.start();
    let mut solved = match factor_and_solve_tier1_active(
        prob,
        key,
        true,
        force_mgs,
        false,
        r_cut,
        ws,
        Some(prof),
    ) {
        Tier1ActiveOutcome::Solved(s) => s,
        Tier1ActiveOutcome::StructuralLicq(recorded) => {
            ws.publish_local_licq(recorded);
            prof.stop(PhaseBucket::ChkKkt, t_kkt);
            return FastEvalAction::Done(CandidateEval::StructuralLicq);
        }
        Tier1ActiveOutcome::Escalate => {
            prof.stop(PhaseBucket::ChkKkt, t_kkt);
            return FastEvalAction::EscalateTier2;
        }
    };

    let mut n_unmat = m_ineq - k;
    let use_lazy_cuts =
        p_eff >= 1 && m_ineq + prob.k_th_norm > 64 && n_unmat >= LAZY_CUT_MIN_INACTIVE;

    ws.tier1.lazy.clear_rows();
    if use_lazy_cuts {
        append_lazy_unit_box_rows(p_eff, &mut ws.tier1.lazy);
    }
    let dual_poly_start = ws.tier1.lazy.b_rhs.len();
    match solved.emit_dual_rows_into_lazy(prob, ws) {
        ConstRowOutcome::Ok => {}
        ConstRowOutcome::Infeasible(infeas_opt) => {
            if let Some((r_slot, _)) = infeas_opt {
                solved.learn_clause_from_const_dual(ws, Some(prof), r_slot);
            }
            prof.stop(PhaseBucket::ChkKkt, t_kkt);
            return done_infeas();
        }
        ConstRowOutcome::Ambiguous => {
            prof.stop(PhaseBucket::ChkKkt, t_kkt);
            return gray_band_action(&solved, prob);
        }
    }
    append_domain_poly_rows(
        prob,
        &mut ws.tier1.lazy.a_rows,
        &mut ws.tier1.lazy.b_rhs,
        &mut ws.tier1.lazy.row_err,
        &mut ws.tier1.lazy.row_kinds,
    );
    ws.tier1
        .lazy
        .raw_grad_norm
        .resize(ws.tier1.lazy.b_rhs.len(), 0.0);
    let dual_poly_end = ws.tier1.lazy.b_rhs.len();
    let dual_poly_cnt = dual_poly_end - dual_poly_start;
    let mut will_try_chord_witness = p_eff >= 1 && facet_hint.is_some();

    // Dual-chord pre-screen BEFORE `ensure_u_law_and_comp_parts`: `scan_chord_box_poly_dual`
    // depends only on Box + DomainPoly + active duals `(f_lam_tilde, g_lam_tilde)`. If duals
    // already kill the chord, skip `O(k * n_red * p)` `f_u/g_u` assembly and route straight
    // into lightweight `(k + 2p)`-row `round0_cheb` infeasibility kill!
    let mut pre_dual_chord: Option<(f64, f64, BlockWall)> = None;
    let mut kkt_timer_stopped = false;
    if will_try_chord_witness {
        let hint = facet_hint.unwrap();
        if chord_witness_eligible(
            prob,
            solved.amp,
            solved.amp_dual,
            solved.inv_r_fro2,
            solved.is_mgs_qr(),
            hint,
        ) {
            prof.stop(PhaseBucket::ChkKkt, t_kkt);
            kkt_timer_stopped = true;
            let t_dual_ch = prof.start();
            let min_span = if p_eff >= 2 { 0.0 } else { 2.0 * r_cut };
            let survived =
                scan_chord_box_poly_dual(prob, &ws.tier1, hint.theta_f, hint.normal, false).filter(
                    |&(tmin, tmax, _)| {
                        tmin <= 1e-6 && (!tmax.is_finite() || tmax > tmin + min_span)
                    },
                );
            prof.stop(PhaseBucket::ChkChord, t_dual_ch);
            if let Some(c) = survived {
                pre_dual_chord = Some(c);
            } else {
                will_try_chord_witness = false;
            }
        } else {
            will_try_chord_witness = false;
        }
    }

    let prefix_warm_hint = if use_lazy_cuts {
        ws.warm
            .resolve_warm_basis_for_key(key, dual_poly_cnt, p_eff)
    } else {
        PackedChebBasis::empty()
    };
    let mut warm_lp: Option<ChebLpF32Warm<'_>> = None;
    let mut round0_cheb: Option<ChebLpResult> = None;
    let mut force_materialize_all = false;

    if use_lazy_cuts && !will_try_chord_witness {
        let dual_violated = dual_poly_cnt >= 2
            && (dual_poly_start..dual_poly_end)
                .any(|r| ws.tier1.lazy.b_rhs[r] + ws.tier1.lazy.row_err[r] < 0.0);
        match init_lazy_prefix_warm_lp(
            &mut ws.cheb_scratch,
            &mut ws.warm,
            &ws.tier1.lazy,
            prefix_warm_hint,
            dual_poly_end,
            m_ineq + prob.k_th_norm + 2 * p_eff,
            p_eff,
        ) {
            Ok(w) => warm_lp = w,
            Err(early) => {
                if !kkt_timer_stopped {
                    prof.stop(PhaseBucket::ChkKkt, t_kkt);
                }
                if early.status == ChebStatus::Infeasible {
                    solved.learn_clause_from_lp(ws, Some(prof), None, solved.u_law_ready, 0);
                    prof.inc_counter(PruneCounter::LazyCutInfeas);
                    return done_infeas();
                }
                force_materialize_all = true;
            }
        }
        if !force_materialize_all {
            if !kkt_timer_stopped {
                prof.stop(PhaseBucket::ChkKkt, t_kkt);
            }
            if dual_violated {
                if let Some(ref mut w) = warm_lp {
                    let t_lp0 = prof.start();
                    let res0 = w.solve_current_opts(
                        &ws.tier1.lazy.a_rows,
                        &ws.tier1.lazy.b_rhs,
                        0.0,
                        true,
                    );
                    prof.stop(PhaseBucket::ChkLp, t_lp0);
                    if let Some(c0) = res0 {
                        if c0.status == ChebStatus::Infeasible || c0.r_upper_64 < 0.0 {
                            let mut rb = [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D];
                            let got_rb = (2..=32).contains(&p_eff)
                                && w.export_basis_rows(&mut rb[..p_eff + 1]);
                            let _ = warm_lp;
                            if got_rb {
                                let tb = encode_cheb_basis_from_kinds(
                                    &rb[..p_eff + 1],
                                    &ws.tier1.lazy.row_kinds,
                                    p_eff,
                                    false,
                                );
                                ws.warm.record_infeas_basis(key, tb);
                            }
                            solved.learn_clause_from_lp(
                                ws,
                                Some(prof),
                                None,
                                solved.u_law_ready,
                                0,
                            );
                            prof.inc_counter(PruneCounter::LazyCutInfeas);
                            return done_infeas();
                        }
                        round0_cheb = Some(c0);
                    } else {
                        warm_lp = None;
                    }
                }
            }
        }
    } else if !kkt_timer_stopped {
        prof.stop(PhaseBucket::ChkKkt, t_kkt);
    }

    mark_active_flags(&mut ws.tier1.is_active, m_ineq, &ws.tier1.active_idx);

    // Zero-LP chord-midpoint witness fast-accept (`p_eff >= 1`), running BEFORE `f_u/g_u`
    // materialization so chord-accepted Cholesky candidates skip `O(k * n_red * p)` `F_u` assembly.
    let mut chord_t_mid_hint = None::<f64>;
    if will_try_chord_witness {
        let _ = warm_lp;
        let t_chord = prof.start();
        let sum_fl_row_l2 = solved.compute_tier1_u_bounds_no_fu(prob, ws);
        let hint = facet_hint.unwrap();
        let mut chord_out = try_chord_midpoint_witness(
            prob,
            ws,
            solved.u_f_fro,
            solved.u_eff_mag,
            solved.amp,
            solved.amp_dual,
            solved.active_w_input_scale,
            solved.inv_r_fro2,
            solved.comp_inact_params,
            solved.is_mgs_qr(),
            r_cut,
            hint,
            pre_dual_chord,
            solved.u_law_ready,
            sum_fl_row_l2,
        );
        if let ChordWitnessOut::MarginBlocked {
            t_mid,
            gate,
            kkt_failed: false,
            ..
        } = chord_out
        {
            if solved.comp_inact_params.is_none()
                && (!solved.is_mgs_qr() || !solved.mgs_comp_attempted)
            {
                let t_comp = prof.start();
                if solved.compute_comp_bounds(prob, ws).is_some() {
                    solved.tighten_emitted_dual_row_errs(ws, dual_poly_start, dual_poly_end, p_eff);
                    prof.stop(PhaseBucket::ChkKkt, t_comp);
                    chord_out = verify_chord_midpoint_at_tmid(
                        prob,
                        ws,
                        solved.u_f_fro,
                        solved.u_eff_mag,
                        solved.amp,
                        solved.amp_dual,
                        solved.active_w_input_scale,
                        solved.inv_r_fro2,
                        solved.comp_inact_params,
                        solved.is_mgs_qr(),
                        gate,
                        t_mid,
                        hint,
                    );
                } else {
                    prof.stop(PhaseBucket::ChkKkt, t_comp);
                }
            }
        }
        match chord_out {
            ChordWitnessOut::Accepted {
                center,
                r_lb,
                kkt_res,
            } => {
                prof.inc_counter(PruneCounter::ChordWitnessAccept);
                solved.ensure_export_comp_bounds(prob, ws, r_cut);
                let cached_dual = Some(pack_cached_tier1_dual(
                    prob,
                    &solved,
                    ws,
                    PackedChebBasis::empty(),
                ));
                prof.stop(PhaseBucket::ChkChord, t_chord);
                return done_fast_entry(
                    key,
                    CellState::Region,
                    center,
                    r_lb,
                    r_lb,
                    true,
                    solved.is_mgs_qr(),
                    kkt_res,
                    cached_dual,
                    r_cut,
                );
            }
            ChordWitnessOut::MarginBlocked {
                t_mid,
                raw_r_lb,
                kkt_failed,
                ..
            } => {
                prof.stop(PhaseBucket::ChkChord, t_chord);
                if solved.can_retry_mgs(prob) && raw_r_lb > 2.0 * r_cut {
                    return FastEvalAction::RetryMgsQr;
                }
                chord_t_mid_hint = if kkt_failed { None } else { Some(t_mid) };
            }
            ChordWitnessOut::Rejected { t_mid } => {
                prof.stop(PhaseBucket::ChkChord, t_chord);
                chord_t_mid_hint = t_mid;
            }
        }
        if use_lazy_cuts {
            match init_lazy_prefix_warm_lp(
                &mut ws.cheb_scratch,
                &mut ws.warm,
                &ws.tier1.lazy,
                prefix_warm_hint,
                dual_poly_end,
                m_ineq + prob.k_th_norm + 2 * p_eff,
                p_eff,
            ) {
                Ok(w) => warm_lp = w,
                Err(early) => {
                    if early.status == ChebStatus::Infeasible {
                        solved.learn_clause_from_lp(ws, Some(prof), None, solved.u_law_ready, 0);
                        prof.inc_counter(PruneCounter::LazyCutInfeas);
                        return done_infeas();
                    }
                    warm_lp = None;
                    force_materialize_all = true;
                }
            }
        } else {
            warm_lp = None;
        }
    }

    let t_u = prof.start();
    solved.ensure_u_law_and_comp_parts(prob, &ws.pre, &mut ws.tier1);
    let c_round = 4.0 * ((n_red + p_eff + 2) as f64) * 2.220446049250313e-16_f64;
    prof.stop(PhaseBucket::ChkKkt, t_u);

    let eps_target = 1e-9_f64.min(1e-2 * r_cut);

    // Direct unit-row + implicit-box fast path (`!use_lazy_cuts`).
    if !use_lazy_cuts {
        let _ = warm_lp;
        let t_inact = prof.start();
        let inact_out =
            solved.append_inactive_rows_into_lazy(prob, ws, (dual_poly_start, dual_poly_end));
        prof.stop(PhaseBucket::ChkKkt, t_inact);
        match inact_out {
            ConstRowOutcome::Ok => {}
            ConstRowOutcome::Infeasible(infeas_opt) => {
                if let Some((inact_j, _)) = infeas_opt {
                    solved.learn_clause_from_const_inact(ws, Some(prof), inact_j);
                }
                return done_infeas();
            }
            ConstRowOutcome::Ambiguous => {
                return gray_band_action(&solved, prob);
            }
        }

        let q_cur = ws.tier1.lazy.b_rhs.len();
        if let Some(hint) = facet_hint {
            let t_chord2 = prof.start();
            if let Some((theta_step, r_lb)) = try_unit_rows_outward_step_witness_with_tmid(
                &ws.tier1.lazy.a_rows,
                &ws.tier1.lazy.b_rhs,
                &ws.tier1.lazy.row_err,
                q_cur,
                p_eff,
                r_cut,
                eps_target,
                chord_t_mid_hint,
                hint,
            ) {
                let kkt_res = {
                    let pre = &*ws.pre;
                    let t1 = &mut ws.tier1;
                    eval_u_and_lam(
                        &t1.f_u,
                        &t1.g_u,
                        &t1.f_lam_tilde,
                        &t1.g_lam_tilde,
                        n_red,
                        k,
                        p_eff,
                        &theta_step,
                        &mut t1.lazy.u_hat,
                        &mut t1.lazy.lam_hat,
                    );
                    check_orig_kkt_at_point(
                        prob,
                        pre,
                        &t1.active_idx,
                        &theta_step,
                        &t1.lazy.u_hat,
                        &t1.lazy.lam_hat,
                    )
                };
                if kkt_res.is_finite() && kkt_res <= 5e-10 {
                    if check_lazy_rows_ambig_or_tighten(
                        prob,
                        &mut solved,
                        ws,
                        prof,
                        q_cur,
                        &theta_step,
                        r_lb,
                        r_lb,
                        r_cut,
                    ) {
                        prof.stop(PhaseBucket::ChkChord, t_chord2);
                        return FastEvalAction::RetryMgsQr;
                    }
                    prof.inc_counter(PruneCounter::ChordWitnessAccept);
                    append_lazy_unit_box_rows(p_eff, &mut ws.tier1.lazy);
                    ws.tier1.lazy.set_last_lazy_complete(key);
                    let cached_dual = if should_use_dual_slab(prob) {
                        if ws.cache.last_lp.as_ref().is_some_and(|(ck, ..)| ck == key) {
                            if let Some((_, prev_sys, _, _)) = ws.cache.last_lp.take() {
                                ws.recycle_sys(prev_sys);
                            }
                        }
                        solved.ensure_export_comp_bounds(prob, ws, r_cut);
                        Some(pack_cached_tier1_dual(
                            prob,
                            &solved,
                            ws,
                            PackedChebBasis::empty(),
                        ))
                    } else {
                        let cheb_w = ChebLpResult {
                            status: ChebStatus::Optimal,
                            center: theta_step.clone(),
                            radius: r_lb,
                            r_lower_64: r_lb,
                            r_upper_64: f64::INFINITY,
                            dual_y: Vec::new(),
                            active_rows: Vec::new(),
                            iterations: 0,
                        };
                        cache_expandable_lazy_kkt(
                            prob,
                            &solved,
                            key,
                            ws,
                            &cheb_w,
                            kkt_res,
                            PackedChebBasis::empty(),
                        );
                        None
                    };
                    prof.stop(PhaseBucket::ChkChord, t_chord2);
                    return done_fast_entry(
                        key,
                        CellState::Region,
                        theta_step,
                        r_lb,
                        r_lb,
                        true,
                        solved.is_mgs_qr(),
                        kkt_res,
                        cached_dual,
                        r_cut,
                    );
                }
            }
            prof.stop(PhaseBucket::ChkChord, t_chord2);
        }

        let p_sqrt = (p_eff as f64).sqrt();
        let pre_err_gate = (10.0 * r_cut).max(1e-9);
        let need_pre_tighten = solved.can_try_comp()
            && (0..q_cur).any(|r| {
                let e = ws.tier1.lazy.row_err[r];
                e > pre_err_gate && ws.tier1.lazy.b_rhs[r] <= p_sqrt + e + r_cut
            });
        if need_pre_tighten {
            let t_comp = prof.start();
            let _ = solved.tighten_emitted_rows_comp(prob, ws, q_cur, (0.1 * r_cut).max(1e-10));
            prof.stop(PhaseBucket::ChkKkt, t_comp);
        }

        let t_lp = prof.start();
        if (2..=32).contains(&p_eff) {
            let warm_hint = ws.warm.resolve_warm_basis_for_key(key, q_cur, p_eff);
            let warm_ok = !warm_hint.is_empty()
                && ws.warm.prepare_raw_io_from_basis(
                    warm_hint,
                    &ws.tier1.lazy.row_kinds[..q_cur],
                    p_eff,
                    true,
                );
            if !warm_ok {
                ws.warm.raw_io[..p_eff + 1].fill(WARM_BASIS_INVALID);
            }
        }
        let (cheb, term_basis) = solve_cheb_lp_unified_opts_raw_warm(
            &mut ws.warm,
            &mut ws.cheb_scratch,
            &ws.tier1.lazy.a_rows,
            &ws.tier1.lazy.b_rhs,
            &ws.tier1.lazy.row_err,
            &ws.tier1.lazy.row_kinds,
            q_cur,
            p_eff,
            true,
            true,
            true,
            r_cut,
        );
        prof.stop(PhaseBucket::ChkLp, t_lp);

        return finalize_tier1_cheb_outcome(
            prob,
            key,
            r_cut,
            eps_target,
            &mut solved,
            ws,
            prof,
            cheb,
            true,
            false,
            term_basis,
        );
    }

    // Warm-started lazy-inactive cutting-plane path (`m_ineq - k >= LAZY_CUT_MIN_INACTIVE`).
    ws.tier1.lazy.materialized.resize(m_ineq, false);
    ws.tier1.lazy.materialized.fill(false);
    for &idx in &ws.tier1.active_idx {
        ws.tier1.lazy.materialized[idx] = true;
    }

    let mut pending_cheb = round0_cheb.take();
    let mut mat_rounds = 0usize;
    let mut polished_this_round = false;
    let mut loop_raw_basis = [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D];
    let mut has_loop_raw = false;
    let mut loop_packed_basis = prefix_warm_hint;
    while !force_materialize_all && mat_rounds < 8 {
        let cheb = if let Some(c) = pending_cheb.take() {
            c
        } else {
            let t_lp = prof.start();
            let q_cur = ws.tier1.lazy.b_rhs.len();
            let warm_res = if let Some(ref mut w) = warm_lp {
                w.solve_current_opts(
                    &ws.tier1.lazy.a_rows,
                    &ws.tier1.lazy.b_rhs,
                    if n_unmat > 0 { 0.0 } else { r_cut },
                    true,
                )
            } else {
                None
            };
            let c = if let Some(res) = warm_res {
                if (2..=32).contains(&p_eff) {
                    if let Some(ref w) = warm_lp {
                        has_loop_raw = w.export_basis_rows(&mut loop_raw_basis[..p_eff + 1]);
                    }
                }
                res
            } else {
                if (2..=32).contains(&p_eff) {
                    if let Some(ref w) = warm_lp {
                        has_loop_raw = w.export_basis_rows(&mut loop_raw_basis[..p_eff + 1]);
                    }
                }
                warm_lp = None;
                if (2..=32).contains(&p_eff) {
                    if has_loop_raw {
                        ws.warm.raw_io[..p_eff + 1].copy_from_slice(&loop_raw_basis[..p_eff + 1]);
                    } else {
                        let fb_hint = if !loop_packed_basis.is_empty() {
                            loop_packed_basis
                        } else {
                            ws.warm.resolve_warm_basis_for_key(
                                key,
                                q_cur.saturating_sub(2 * p_eff),
                                p_eff,
                            )
                        };
                        if !fb_hint.is_empty() {
                            let _ = ws.warm.prepare_raw_io_from_basis(
                                fb_hint,
                                &ws.tier1.lazy.row_kinds[..q_cur],
                                p_eff,
                                false,
                            );
                        } else {
                            ws.warm.raw_io[..p_eff + 1].fill(WARM_BASIS_INVALID);
                        }
                    }
                }
                let (c_fb, b_fb) = solve_cheb_lp_unified_opts_raw_warm(
                    &mut ws.warm,
                    &mut ws.cheb_scratch,
                    &ws.tier1.lazy.a_rows,
                    &ws.tier1.lazy.b_rhs,
                    &ws.tier1.lazy.row_err,
                    &ws.tier1.lazy.row_kinds,
                    q_cur,
                    p_eff,
                    false,
                    true,
                    false,
                    r_cut,
                );
                if !b_fb.is_empty() {
                    loop_packed_basis = b_fb;
                }
                if (2..=32).contains(&p_eff) && ws.warm.raw_io[0] != WARM_BASIS_INVALID {
                    loop_raw_basis[..p_eff + 1].copy_from_slice(&ws.warm.raw_io[..p_eff + 1]);
                    has_loop_raw = true;
                }
                c_fb
            };
            prof.stop(PhaseBucket::ChkLp, t_lp);
            c
        };

        if cheb.status == ChebStatus::Infeasible
            || (cheb.status == ChebStatus::Optimal && cheb.r_upper_64 < 0.0)
        {
            let tb = finish_warm_lp_basis(
                warm_lp,
                &mut loop_raw_basis,
                &mut has_loop_raw,
                &ws.tier1.lazy.row_kinds,
                p_eff,
                loop_packed_basis,
            );
            ws.warm.record_infeas_basis(key, tb);
            ws.warm.clear_same_key_retry_basis();
            solved.learn_clause_from_lp(ws, Some(prof), None, true, 0);
            prof.inc_counter(PruneCounter::LazyCutInfeas);
            return done_infeas();
        }
        if matches!(
            cheb.status,
            ChebStatus::AmbiguousConstantRow { .. } | ChebStatus::NumericalError
        ) {
            let tb = finish_warm_lp_basis(
                warm_lp,
                &mut loop_raw_basis,
                &mut has_loop_raw,
                &ws.tier1.lazy.row_kinds,
                p_eff,
                PackedChebBasis::empty(),
            );
            warm_lp = None;
            if !tb.is_empty() {
                loop_packed_basis = tb;
            }
            if matches!(cheb.status, ChebStatus::AmbiguousConstantRow { .. })
                && solved.can_try_comp()
            {
                let q_cur = ws.tier1.lazy.b_rhs.len();
                let t_comp = prof.start();
                let tightened = solved.tighten_emitted_rows_comp(prob, ws, q_cur, 0.0);
                prof.stop(PhaseBucket::ChkKkt, t_comp);
                if tightened.is_some() {
                    polished_this_round = false;
                    continue;
                }
            }
            if solved.can_retry_mgs(prob) {
                ws.warm.set_same_key_retry_basis(key, loop_packed_basis);
                return FastEvalAction::RetryMgsQr;
            }
            if n_unmat == 0 {
                ws.warm.set_same_key_retry_basis(key, loop_packed_basis);
                return FastEvalAction::EscalateTier2;
            }
            break;
        }

        if n_unmat == 0 {
            let tb = finish_warm_lp_basis(
                warm_lp,
                &mut loop_raw_basis,
                &mut has_loop_raw,
                &ws.tier1.lazy.row_kinds,
                p_eff,
                loop_packed_basis,
            );
            return finalize_tier1_cheb_outcome(
                prob,
                key,
                r_cut,
                eps_target,
                &mut solved,
                ws,
                prof,
                cheb,
                false,
                true,
                tb,
            );
        }

        let z_sliver = ZERO_SLIVER_TOL.min(0.01 * r_cut.max(0.0));
        if cheb.center.len() != p_eff {
            if !polished_this_round && cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 <= z_sliver {
                if let Some(ref mut w) = warm_lp {
                    if let Some(c_pol) =
                        w.solve_current(&ws.tier1.lazy.a_rows, &ws.tier1.lazy.b_rhs, r_cut)
                    {
                        polished_this_round = true;
                        pending_cheb = Some(c_pol);
                        continue;
                    }
                }
            }
            break;
        }

        let t_scan = prof.start();
        let (min_ratio, all_mu_pos, r_req) = {
            let pre = &*ws.pre;
            let t1 = &mut ws.tier1;
            eval_u_and_lam(
                &t1.f_u,
                &t1.g_u,
                &t1.f_lam_tilde,
                &t1.g_lam_tilde,
                n_red,
                k,
                p_eff,
                &cheb.center,
                &mut t1.lazy.u_hat,
                &mut t1.lazy.lam_hat,
            );
            let th_norm = cheb.center.iter().map(|v| v * v).sum::<f64>().sqrt();
            let u_hat_norm = t1.lazy.u_hat.iter().map(|v| v * v).sum::<f64>().sqrt();

            t1.lazy.viol_cands.clear();
            let r_req = cheb
                .r_lower_64
                .min((0.25 * cheb.r_lower_64).max(2.0 * r_cut));
            let mut min_ratio = f64::INFINITY;
            let mut all_mu_pos = true;
            let use_comp_lazy = solved.comp_inact_params.is_some()
                && t1.comp.err_u_tot.len() == n_red
                && t1.comp.u_box_mag.len() == n_red;
            let (comp_c_w, comp_c_self, comp_dense_u_err) =
                solved.comp_inact_params.unwrap_or((0.0, 0.0, 0.0));
            let mut non_finite = false;
            #[cfg(target_arch = "x86_64")]
            let mut used_avx2_lazy = m_ineq >= 8
                && pre.f32_soa_valid
                && pre.m_pad8 >= m_ineq
                && (pre.m_pad8 & 7) == 0
                && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma;
            #[cfg(not(target_arch = "x86_64"))]
            let used_avx2_lazy = false;
            #[cfg(target_arch = "x86_64")]
            if used_avx2_lazy {
                let mut stack_u32 = [0.0f32; 128];
                let mut heap_u32 = Vec::new();
                let u_32: &mut [f32] = if n_red <= 128 {
                    &mut stack_u32[..n_red]
                } else {
                    heap_u32.resize(n_red, 0.0);
                    &mut heap_u32[..]
                };
                for j in 0..n_red {
                    let vf = t1.lazy.u_hat[j] as f32;
                    if !vf.is_finite() {
                        used_avx2_lazy = false;
                        break;
                    }
                    u_32[j] = vf;
                }
                let mut stack_th32 = [0.0f32; 32];
                let mut heap_th32 = Vec::new();
                let th_32: &mut [f32] = if p_eff <= 32 {
                    &mut stack_th32[..p_eff]
                } else {
                    heap_th32.resize(p_eff, 0.0);
                    &mut heap_th32[..]
                };
                if used_avx2_lazy {
                    for t in 0..p_eff {
                        let vf = cheb.center[t] as f32;
                        if !vf.is_finite() {
                            used_avx2_lazy = false;
                            break;
                        }
                        th_32[t] = vf;
                    }
                }
                if used_avx2_lazy {
                    assert!(
                        t1.lazy.materialized.len() >= m_ineq
                            && pre.m_pad8 >= m_ineq
                            && (pre.m_pad8 & 7) == 0
                            && pre.a_u_unit.len() >= m_ineq * n_red
                            && pre.au_wt_aosoa8_f32.len() >= pre.m_pad8 * (n_red + p_eff)
                            && pre.w_th_unit.len() >= m_ineq * p_eff
                            && pre.w_const_unit.len() >= m_ineq
                            && pre.w_const_unit_f32.len() >= pre.m_pad8
                            && pre.has_au_f32.len() >= pre.m_pad8
                            && pre.w_th_norms_f32_hi.len() >= pre.m_pad8
                            && pre.w_const_abs_f32_hi.len() >= pre.m_pad8
                            && pre.w_input_scale_f32_hi.len() >= pre.m_pad8
                            && pre.w_th_norms.len() >= m_ineq
                            && pre.a_u_norms.len() >= m_ineq
                            && t1.lazy.u_hat.len() >= n_red
                            && cheb.center.len() >= p_eff
                            && (!use_comp_lazy
                                || (t1.comp.err_u_tot.len() >= n_red
                                    && pre.w_input_scale.len() >= m_ineq))
                    );
                    // SAFETY: `CpuTier::active() >= Avx2Fma` verified AVX2+FMA at runtime and slice bounds asserted above.
                    if !unsafe {
                        scan_lazy_inactive_avx2_f32(
                            pre,
                            &t1.lazy.materialized,
                            &t1.f_u,
                            &t1.lazy.u_hat,
                            &t1.comp.err_u_tot,
                            &cheb.center,
                            u_32,
                            th_32,
                            m_ineq,
                            n_red,
                            p_eff,
                            th_norm,
                            u_hat_norm,
                            c_round,
                            solved.amp,
                            solved.u_eff_mag,
                            solved.u_f_fro,
                            use_comp_lazy,
                            comp_c_w,
                            comp_c_self,
                            comp_dense_u_err,
                            r_req,
                            &mut min_ratio,
                            &mut all_mu_pos,
                            &mut t1.lazy.viol_cands,
                        )
                    } {
                        non_finite = true;
                    }
                }
            }
            if !used_avx2_lazy {
                for i in 0..m_ineq {
                    if t1.lazy.materialized[i] {
                        continue;
                    }
                    if !eval_lazy_inactive_row_scalar(
                        pre,
                        &t1.f_u,
                        &t1.lazy.u_hat,
                        &t1.comp.err_u_tot,
                        &cheb.center,
                        i,
                        n_red,
                        p_eff,
                        th_norm,
                        u_hat_norm,
                        c_round,
                        solved.amp,
                        solved.u_eff_mag,
                        solved.u_f_fro,
                        use_comp_lazy,
                        comp_c_w,
                        comp_c_self,
                        comp_dense_u_err,
                        r_req,
                        &mut min_ratio,
                        &mut all_mu_pos,
                        &mut t1.lazy.viol_cands,
                    ) {
                        non_finite = true;
                        break;
                    }
                }
            }
            if non_finite {
                prof.stop(PhaseBucket::ChkKkt, t_scan);
                let _ = warm_lp;
                return gray_band_action(&solved, prob);
            }
            (min_ratio, all_mu_pos, r_req)
        };
        prof.stop(PhaseBucket::ChkKkt, t_scan);

        if !polished_this_round
            && all_mu_pos
            && cheb.r_lower_64 < r_cut
            && cheb.r_upper_64 >= r_cut - eps_target
        {
            if let Some(ref mut w) = warm_lp {
                let t_pol = prof.start();
                let pol_opt = w.solve_current(&ws.tier1.lazy.a_rows, &ws.tier1.lazy.b_rhs, r_cut);
                prof.stop(PhaseBucket::ChkLp, t_pol);
                if let Some(c_pol) = pol_opt {
                    polished_this_round = true;
                    pending_cheb = Some(c_pol);
                    continue;
                }
            }
        }

        let subset_gray = (cheb.r_lower_64 < r_cut && cheb.r_upper_64 >= r_cut - eps_target)
            || (cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 > z_sliver);
        if all_mu_pos && subset_gray {
            if (2..=32).contains(&p_eff) {
                if let Some(ref w) = warm_lp {
                    if w.export_basis_rows(&mut loop_raw_basis[..p_eff + 1]) {
                        has_loop_raw = true;
                    }
                }
            }
            if solved.can_try_comp() {
                let _ = warm_lp;
                warm_lp = None;
                let q_cur = ws.tier1.lazy.b_rhs.len();
                let t_comp = prof.start();
                let tightened = solved.tighten_emitted_rows_comp(prob, ws, q_cur, 0.0);
                prof.stop(PhaseBucket::ChkKkt, t_comp);
                if tightened.is_some() {
                    polished_this_round = false;
                    continue;
                }
            }
            if solved.can_retry_mgs(prob) {
                let _ = warm_lp;
                if has_loop_raw && (2..=32).contains(&p_eff) {
                    let tb = encode_cheb_basis_from_kinds(
                        &loop_raw_basis[..p_eff + 1],
                        &ws.tier1.lazy.row_kinds,
                        p_eff,
                        false,
                    );
                    ws.warm.set_same_key_retry_basis(key, tb);
                } else {
                    ws.warm.set_same_key_retry_basis(key, loop_packed_basis);
                }
                return FastEvalAction::RetryMgsQr;
            }
            break;
        }

        let r_cert_region = cheb.r_lower_64.min(min_ratio);
        if cheb.r_lower_64 >= r_cut
            && min_ratio >= r_req
            && r_cert_region.is_finite()
            && r_cert_region >= r_cut
        {
            let r_cert = r_cert_region;
            let mut kkt_res = 0.0f64;
            if prob.raw.n_eq > prob.rank_eq {
                let pre = &*ws.pre;
                let t1 = &ws.tier1;
                kkt_res = check_orig_kkt_at_point(
                    prob,
                    pre,
                    &t1.active_idx,
                    &cheb.center,
                    &t1.lazy.u_hat,
                    &t1.lazy.lam_hat,
                );
                if !kkt_res.is_finite() || kkt_res > 5e-10 {
                    return FastEvalAction::EscalateTier2;
                }
            }
            prof.inc_counter(PruneCounter::LazyCutRegion);
            let tb = finish_warm_lp_basis(
                warm_lp,
                &mut loop_raw_basis,
                &mut has_loop_raw,
                &ws.tier1.lazy.row_kinds,
                p_eff,
                loop_packed_basis,
            );
            solved.ensure_export_comp_bounds(prob, ws, r_cut);
            let cached_dual = Some(pack_cached_tier1_dual(prob, &solved, ws, tb));
            return done_fast_entry(
                key,
                CellState::Region,
                cheb.center,
                r_cert,
                r_cert,
                true,
                solved.is_mgs_qr(),
                kkt_res,
                cached_dual,
                r_cut,
            );
        } else if cheb.r_lower_64 > 0.0 && cheb.r_upper_64 < r_cut && all_mu_pos {
            let r_cert = cheb.r_lower_64.min(min_ratio.max(0.0));
            if r_cert > 0.0 {
                let tb = finish_warm_lp_basis(
                    warm_lp,
                    &mut loop_raw_basis,
                    &mut has_loop_raw,
                    &ws.tier1.lazy.row_kinds,
                    p_eff,
                    loop_packed_basis,
                );
                solved.ensure_export_comp_bounds(prob, ws, r_cut);
                let cached_dual = Some(pack_cached_tier1_dual(prob, &solved, ws, tb));
                return done_fast_entry(
                    key,
                    CellState::Thin,
                    cheb.center,
                    r_cert,
                    r_cert,
                    true,
                    solved.is_mgs_qr(),
                    0.0,
                    cached_dual,
                    r_cut,
                );
            }
        } else if cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 <= z_sliver && all_mu_pos {
            return FastEvalAction::Done(CandidateEval::Fast {
                state: CellState::ZeroOrSubEps,
                entry: None,
                max_kkt_residual: 0.0,
            });
        }

        let t_mat = prof.start();
        let n_viol = ws.tier1.lazy.viol_cands.len();
        if n_viol == 0 || n_viol > n_unmat / 4 || (mat_rounds >= 3 && n_viol > 2 * p_eff) {
            prof.stop(PhaseBucket::ChkKkt, t_mat);
            break;
        }
        let sel_k = n_viol.min((2 * p_eff).max(16) << mat_rounds.min(2));
        if n_viol > sel_k {
            ws.tier1
                .lazy
                .viol_cands
                .select_nth_unstable_by(sel_k - 1, |a, b| a.0.total_cmp(&b.0));
        }
        ws.tier1.lazy.viol_cands[..sel_k].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut added = 0usize;
        let mut break_to_full_mat = false;
        for c_pos in 0..sel_k {
            let idx = ws.tier1.lazy.viol_cands[c_pos].1;
            if ws.tier1.lazy.materialized[idx] {
                continue;
            }
            let orig_r = ws.tier1.lazy.b_rhs.len();
            match materialize_one_inactive_into_lazy(
                prob,
                &mut solved,
                &ws.pre,
                &mut ws.mgs,
                &mut ws.tier1,
                idx,
                (dual_poly_start, dual_poly_end),
            ) {
                MatOneOut::Ok {
                    pushed,
                    comp_tightened,
                } => {
                    if comp_tightened {
                        warm_lp = None;
                    }
                    if pushed {
                        if let Some(ref mut w) = warm_lp {
                            let row_sl =
                                &ws.tier1.lazy.a_rows[orig_r * p_eff..(orig_r + 1) * p_eff];
                            match w.push_unit_row(
                                row_sl,
                                ws.tier1.lazy.b_rhs[orig_r],
                                ws.tier1.lazy.row_err[orig_r],
                                orig_r,
                            ) {
                                Ok(true) => {}
                                Ok(false) => warm_lp = None,
                                Err(early) => {
                                    let _ = warm_lp;
                                    warm_lp = None;
                                    if early.status == ChebStatus::Infeasible {
                                        prof.stop(PhaseBucket::ChkKkt, t_mat);
                                        solved.learn_clause_from_lp(ws, Some(prof), None, true, 0);
                                        prof.inc_counter(PruneCounter::LazyCutInfeas);
                                        return done_infeas();
                                    }
                                    ws.tier1.lazy.materialized[idx] = true;
                                    n_unmat -= 1;
                                    break_to_full_mat = true;
                                    break;
                                }
                            }
                        }
                    }
                    ws.tier1.lazy.materialized[idx] = true;
                    n_unmat -= 1;
                    added += 1;
                }
                MatOneOut::Infeasible(inact_opt) => {
                    prof.stop(PhaseBucket::ChkKkt, t_mat);
                    let _ = warm_lp;
                    if let Some(inact_j) = inact_opt {
                        solved.learn_clause_from_const_inact(ws, Some(prof), inact_j);
                    }
                    prof.inc_counter(PruneCounter::LazyCutInfeas);
                    return done_infeas();
                }
                MatOneOut::Ambiguous => {
                    prof.stop(PhaseBucket::ChkKkt, t_mat);
                    return gray_band_action(&solved, prob);
                }
            }
        }
        prof.stop(PhaseBucket::ChkKkt, t_mat);
        if break_to_full_mat || added == 0 {
            break;
        }
        mat_rounds += 1;
        polished_this_round = false;
    }

    // Materialize all remaining unmaterialized inactive rows via SIMD batch (`build_kkt_rows_f64_batch_comp`)
    // on the ALREADY-SOLVED `u` law and warm-start one final LP from the cutting-plane loop's terminal basis.
    if (2..=32).contains(&p_eff) {
        if let Some(ref w) = warm_lp {
            if w.export_basis_rows(&mut loop_raw_basis[..p_eff + 1]) {
                has_loop_raw = true;
            }
        }
    }
    let _ = warm_lp;
    if n_unmat > 0 {
        let t_rem = prof.start();
        ws.tier1.is_active[..m_ineq].copy_from_slice(&ws.tier1.lazy.materialized[..m_ineq]);
        let inact_out =
            solved.append_inactive_rows_into_lazy(prob, ws, (dual_poly_start, dual_poly_end));
        prof.stop(PhaseBucket::ChkKkt, t_rem);
        match inact_out {
            ConstRowOutcome::Ok => {}
            ConstRowOutcome::Infeasible(infeas_opt) => {
                if let Some((inact_j, _)) = infeas_opt {
                    solved.learn_clause_from_const_inact(ws, Some(prof), inact_j);
                }
                prof.inc_counter(PruneCounter::LazyCutInfeas);
                return done_infeas();
            }
            ConstRowOutcome::Ambiguous => {
                return gray_band_action(&solved, prob);
            }
        }
    }

    let q_cur = ws.tier1.lazy.b_rhs.len();
    let t_lp = prof.start();
    if (2..=32).contains(&p_eff) {
        if has_loop_raw {
            ws.warm.raw_io[..p_eff + 1].copy_from_slice(&loop_raw_basis[..p_eff + 1]);
        } else {
            let fb_hint = if !loop_packed_basis.is_empty() {
                loop_packed_basis
            } else {
                ws.warm
                    .resolve_warm_basis_for_key(key, q_cur.saturating_sub(2 * p_eff), p_eff)
            };
            if !fb_hint.is_empty() {
                let _ = ws.warm.prepare_raw_io_from_basis(
                    fb_hint,
                    &ws.tier1.lazy.row_kinds[..q_cur],
                    p_eff,
                    false,
                );
            } else {
                ws.warm.raw_io[..p_eff + 1].fill(WARM_BASIS_INVALID);
            }
        }
    }
    let (cheb, term_basis) = solve_cheb_lp_unified_opts_raw_warm(
        &mut ws.warm,
        &mut ws.cheb_scratch,
        &ws.tier1.lazy.a_rows,
        &ws.tier1.lazy.b_rhs,
        &ws.tier1.lazy.row_err,
        &ws.tier1.lazy.row_kinds,
        q_cur,
        p_eff,
        false,
        true,
        false,
        r_cut,
    );
    prof.stop(PhaseBucket::ChkLp, t_lp);

    finalize_tier1_cheb_outcome(
        prob,
        key,
        r_cut,
        eps_target,
        &mut solved,
        ws,
        prof,
        cheb,
        false,
        true,
        term_basis,
    )
}

pub fn evaluate_candidate(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    facet_hint: Option<FacetHint<'_>>,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
) -> CandidateEval {
    let mut action = try_evaluate_candidate_fast(prob, key, r_cut, facet_hint, false, ws, prof);
    if matches!(action, FastEvalAction::RetryMgsQr) {
        action = try_evaluate_candidate_fast(prob, key, r_cut, facet_hint, true, ws, prof);
    }
    match action {
        FastEvalAction::Done(ev) => {
            ws.warm.clear_same_key_retry_basis();
            ev
        }
        FastEvalAction::RetryMgsQr | FastEvalAction::EscalateTier2 => CandidateEval::Full(
            evaluate_active_set_with_hint(prob, key, r_cut, facet_hint, ws, prof, true),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkt::{solve_cheb_lp_sys, solve_cheb_lp_sys_warm};
    use empqp_core::types::MpqpRaw;

    fn make_coupled_mpqp(n: usize, m: usize, p: usize) -> MpqpRaw {
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0 + 0.15 * (i as f64);
            if i + 1 < n {
                h[i * n + (i + 1)] = 0.25;
                h[(i + 1) * n + i] = 0.25;
            }
        }
        let f: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 3) as f64 - 1.0)).collect();
        let mut f_th = vec![0.0f64; n * p];
        for i in 0..n {
            for j in 0..p {
                f_th[i * p + j] = if i % p == j {
                    0.8
                } else {
                    0.12 * ((((i * 5 + j * 3) % 7) as f64) - 3.0)
                };
            }
        }
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![0.0f64; m];
        let mut b_th = vec![0.0f64; m * p];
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
            b[i] = 0.35 + 0.04 * ((i % 9) as f64);
            for j in 0..p {
                b_th[i * p + j] = 0.15 * ((((i * 7 + j * 11 + 1) % 13) as f64) - 6.0) / 6.0;
            }
        }
        MpqpRaw {
            n,
            m,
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
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            flags: 0,
            meta_json: String::new(),
        }
    }

    fn extract_eval_state(ev: &CandidateEval, r_cut: f64) -> CellState {
        match ev {
            CandidateEval::StructuralLicq => CellState::Licq,
            CandidateEval::Fast { state, .. } => *state,
            CandidateEval::Full(KktEvalResult::StructuralLicq) => CellState::Licq,
            CandidateEval::Full(KktEvalResult::Evaluated { cheb, .. }) => {
                classify_cheb_result(cheb, r_cut)
            }
            CandidateEval::Full(KktEvalResult::NumericalError(msg)) => {
                panic!("unexpected numerical error: {msg}");
            }
        }
    }

    #[test]
    fn test_same_system_and_parent_child_warm_basis_transfer() {
        let r_cut = 1e-6_f64;
        let raw = make_coupled_mpqp(6, 20, 4);
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize mpqp");

        let mut ws_warm = KktWorkspace::new(&prob);
        let mut ws_cold = KktWorkspace::new(&prob);
        let mut prof = PhaseProfiler::new();

        let take_eval_sys = |prob: &NormalizedProblem<'_>,
                             key: &ActiveSetKey,
                             ev: CandidateEval,
                             ws: &mut KktWorkspace|
         -> Option<crate::kkt::KktSystem> {
            if let Some(sys) = ws.take_last_lp_sys(key) {
                return Some(sys);
            }
            if let CandidateEval::Fast {
                entry: Some(mut e), ..
            } = ev
            {
                if let Some(dual) = e.cached_dual.take() {
                    return crate::kkt::rebuild_kkt_for_expand_with_cached(
                        prob,
                        key,
                        e.used_mgs_qr(),
                        e.used_tier2(),
                        e.used_nullspace(),
                        e.used_eft_ir(),
                        true,
                        r_cut,
                        None,
                        Some(dual),
                        ws,
                    );
                }
            }
            None
        };

        // 1. Evaluate parent `A = {}`, verify non-empty `warm_basis` transferred via `CachedTier1Dual` or `last_lp`.
        let parent_key = ActiveSetKey::empty(prob.m_ineq);
        let ev_parent =
            evaluate_candidate(&prob, &parent_key, r_cut, None, &mut ws_warm, &mut prof);
        assert_eq!(extract_eval_state(&ev_parent, r_cut), CellState::Region);
        let mut parent_sys = take_eval_sys(&prob, &parent_key, ev_parent, &mut ws_warm)
            .expect("parent KktSystem materialized via cached_dual or last_lp");
        let parent_basis = parent_sys.warm_basis();
        assert_eq!(
            parent_basis.len(),
            prob.p_eff + 1,
            "parent KktSystem must record p_eff + 1 logical basis rows"
        );

        // 2. Exact `need_recheb` + same-system warm re-solve:
        //    First `solve_cheb_lp_sys_warm` computes the exact Chebyshev center/optimal basis
        //    (matching cold `solve_cheb_lp_sys` 100%); re-solving with the stored optimal basis
        //    must converge in 0 pivots!
        let mut cold_sys = parent_sys.clone();
        cold_sys.set_warm_basis(PackedChebBasis::empty());
        let cheb_cold = solve_cheb_lp_sys(&mut ws_cold.cheb_scratch, &cold_sys, true, r_cut);
        let cheb_recheb = solve_cheb_lp_sys_warm(&mut ws_warm, &mut parent_sys, true, r_cut);
        assert_eq!(cheb_recheb.status, cheb_cold.status);
        assert_eq!(cheb_recheb.status, ChebStatus::Optimal);
        assert!((cheb_recheb.radius - cheb_cold.radius).abs() <= 1e-7);
        assert!(cheb_recheb.iterations <= cheb_cold.iterations);

        let cheb_warm = solve_cheb_lp_sys_warm(&mut ws_warm, &mut parent_sys, true, r_cut);
        assert_eq!(cheb_warm.status, cheb_cold.status);
        assert_eq!(cheb_warm.status, ChebStatus::Optimal);
        assert!(
            (cheb_warm.radius - cheb_cold.radius).abs() <= 1e-7,
            "warm radius {} vs cold {}",
            cheb_warm.radius,
            cheb_cold.radius
        );
        for j in 0..prob.p_eff {
            assert!(
                (cheb_warm.center[j] - cheb_cold.center[j]).abs() <= 1e-6,
                "center[{j}] mismatch: warm={} cold={}",
                cheb_warm.center[j],
                cheb_cold.center[j]
            );
        }
        assert!(
            cheb_cold.iterations > 0 && cheb_warm.iterations == 0,
            "same-system warm re-solve must converge in 0 pivots (warm={}, cold={})",
            cheb_warm.iterations,
            cheb_cold.iterations
        );

        // 3. Realistic multi-constraint parent (`p = 6, m = 32`, off-origin active set `A` with
        //    `k >= 2`) -> 1-add & 1-drop children + infeasible sibling 1-exchange batch:
        //    verify 100% `CellState` & exact radius/center parity AND strictly fewer simplex pivots!
        let raw_deep = make_coupled_mpqp(6, 32, 6);
        let prob_deep = NormalizedProblem::from_raw(&raw_deep).expect("normalize deep mpqp");
        let mut ws_dw = KktWorkspace::new(&prob_deep);
        let mut ws_dc = KktWorkspace::new(&prob_deep);

        // Find a genuine off-origin Region parent with `k = 2` active constraints.
        let mut deep_parent: Option<(ActiveSetKey, crate::kkt::KktSystem)> = None;
        'find_parent: for i in 0..prob_deep.m_ineq {
            for j in (i + 1)..prob_deep.m_ineq {
                let k2 = ActiveSetKey::from_indices(prob_deep.m_ineq, &[i, j]);
                let ev = evaluate_candidate(&prob_deep, &k2, r_cut, None, &mut ws_dw, &mut prof);
                if extract_eval_state(&ev, r_cut) == CellState::Region {
                    if let Some(mut sys2) = take_eval_sys(&prob_deep, &k2, ev, &mut ws_dw) {
                        let c_opt = solve_cheb_lp_sys_warm(&mut ws_dw, &mut sys2, true, r_cut);
                        if c_opt.status == ChebStatus::Optimal
                            && !sys2.warm_basis().is_empty()
                            && c_opt.radius < 0.35
                        {
                            deep_parent = Some((k2, sys2));
                            break 'find_parent;
                        }
                    }
                }
            }
        }
        let (deep_key, deep_sys) = deep_parent.expect("must find off-origin k=2 parent region");
        ws_dw
            .warm
            .set_parent_basis(&deep_key, deep_sys.warm_basis());

        // Verify Occam cost gate on `resolve_warm_basis_for_key`:
        // - `Same` always resolves even for `q_rows < 4 * d`;
        // - `Add1`/`Drop1` are gated off when `q_rows < 4 * d` and enabled when `q_rows >= 4 * d`.
        let gate_d = prob_deep.p_eff + 1;
        let sample_add_c = (0..prob_deep.m_ineq)
            .find(|&c| !deep_key.contains(c))
            .expect("must have inactive constraint");
        let sample_drop_d = (0..prob_deep.m_ineq)
            .find(|&c| deep_key.contains(c))
            .expect("must have active constraint");
        assert_eq!(
            ws_dw
                .warm
                .resolve_warm_basis_for_key(&deep_key, 4 * gate_d - 1, prob_deep.p_eff),
            deep_sys.warm_basis(),
            "Same-key warm basis must bypass q_rows >= 4*d gate"
        );
        assert!(
            ws_dw
                .warm
                .resolve_warm_basis_for_key(
                    &deep_key.with_inserted(sample_add_c),
                    4 * gate_d - 1,
                    prob_deep.p_eff,
                )
                .is_empty(),
            "Add1 must be gated off when q_rows < 4*d"
        );
        assert!(
            ws_dw
                .warm
                .resolve_warm_basis_for_key(
                    &deep_key.with_removed(sample_drop_d),
                    4 * gate_d - 1,
                    prob_deep.p_eff,
                )
                .is_empty(),
            "Drop1 must be gated off when q_rows < 4*d"
        );
        assert!(
            !ws_dw
                .warm
                .resolve_warm_basis_for_key(
                    &deep_key.with_inserted(sample_add_c),
                    4 * gate_d,
                    prob_deep.p_eff,
                )
                .is_empty(),
            "Add1 must be enabled when q_rows >= 4*d"
        );
        assert!(
            !ws_dw
                .warm
                .resolve_warm_basis_for_key(
                    &deep_key.with_removed(sample_drop_d),
                    4 * gate_d,
                    prob_deep.p_eff,
                )
                .is_empty(),
            "Drop1 must be enabled when q_rows >= 4*d"
        );

        let mut total_warm_iters = 0usize;
        let mut total_cold_iters = 0usize;
        let mut total_exact_warm_iters = 0usize;
        let mut total_exact_cold_iters = 0usize;
        // 3a. 1-add and 1-drop neighbors of the `k = 2` parent.
        let mut neighbors: Vec<ActiveSetKey> = Vec::new();
        for c in 0..prob_deep.m_ineq {
            if !deep_key.contains(c) {
                neighbors.push(deep_key.with_inserted(c));
            } else {
                neighbors.push(deep_key.with_removed(c));
            }
        }
        for child_key in &neighbors {
            let calls_w0 = ws_dw.cheb_scratch.n_lp_calls;
            let ev_w =
                evaluate_candidate(&prob_deep, child_key, r_cut, None, &mut ws_dw, &mut prof);
            if ws_dw.cheb_scratch.n_lp_calls > calls_w0 {
                total_warm_iters += ws_dw.cheb_scratch.last_simplex_iters();
            }
            let calls_c0 = ws_dc.cheb_scratch.n_lp_calls;
            let ev_c =
                evaluate_candidate(&prob_deep, child_key, r_cut, None, &mut ws_dc, &mut prof);
            if ws_dc.cheb_scratch.n_lp_calls > calls_c0 {
                total_cold_iters += ws_dc.cheb_scratch.last_simplex_iters();
            }

            let sw = extract_eval_state(&ev_w, r_cut);
            let sc = extract_eval_state(&ev_c, r_cut);
            assert_eq!(sw, sc, "neighbor {child_key:?} state mismatch");

            if let Some(mut child_sys) = take_eval_sys(&prob_deep, child_key, ev_w, &mut ws_dw) {
                let saved_wb = child_sys.warm_basis();
                let mut child_sys_cold = child_sys.clone();
                child_sys_cold.set_warm_basis(PackedChebBasis::empty());
                let c_exact_cold =
                    solve_cheb_lp_sys(&mut ws_dc.cheb_scratch, &child_sys_cold, true, r_cut);
                // Re-solve with `need_recheb` using stored `warm_basis` (mirrors the warm-basis re-Chebyshev path in `graph.rs`).
                child_sys.set_warm_basis(saved_wb);
                let c_exact_warm = solve_cheb_lp_sys_warm(&mut ws_dw, &mut child_sys, true, r_cut);
                assert_eq!(c_exact_warm.status, c_exact_cold.status);
                assert!(
                    (c_exact_warm.radius - c_exact_cold.radius).abs() <= 1e-6,
                    "neighbor exact radius mismatch: warm={} cold={}",
                    c_exact_warm.radius,
                    c_exact_cold.radius
                );
                if c_exact_warm.status == ChebStatus::Optimal
                    && c_exact_warm.center.len() == prob_deep.p_eff
                    && c_exact_cold.center.len() == prob_deep.p_eff
                {
                    for j in 0..prob_deep.p_eff {
                        assert!(
                            (c_exact_warm.center[j] - c_exact_cold.center[j]).abs() <= 1e-5,
                            "neighbor exact center[{j}] mismatch"
                        );
                    }
                }
                total_exact_warm_iters += c_exact_warm.iterations;
                total_exact_cold_iters += c_exact_cold.iterations;
            }
        }
        assert!(
            total_warm_iters < total_cold_iters && total_exact_warm_iters < total_exact_cold_iters,
            "warm basis transfer must strictly reduce simplex pivots (fast: warm={total_warm_iters}/cold={total_cold_iters}, recheb: warm={total_exact_warm_iters}/cold={total_exact_cold_iters})"
        );
    }

    #[test]
    fn test_lazy_cut_finalize_and_sibling_exchange_parity() {
        let r_cut = 1e-6_f64;
        // `m = 72 > 64` triggers `use_lazy_cuts = true` (`ChebLpF32Warm` + finalize path!).
        let raw = make_coupled_mpqp(6, 72, 4);
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize lazy mpqp");

        let mut ws_warm = KktWorkspace::new(&prob);
        let mut ws_cold = KktWorkspace::new(&prob);
        let mut prof = PhaseProfiler::new();

        let root_key = ActiveSetKey::empty(prob.m_ineq);
        let ev_root_w = evaluate_candidate(&prob, &root_key, r_cut, None, &mut ws_warm, &mut prof);
        let ev_root_c = evaluate_candidate(&prob, &root_key, r_cut, None, &mut ws_cold, &mut prof);
        assert_eq!(
            extract_eval_state(&ev_root_w, r_cut),
            extract_eval_state(&ev_root_c, r_cut)
        );

        // Test 1-exchange siblings `(A \ {d}) U {add_c}` under `begin_sibling_exchange_batch`:
        // exact parity against cold evaluation!
        let parent_key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 2, 4]);
        let add_c = 1usize; // opposing constraint to `0` (`+e_0` vs `-e_0`!)
        ws_warm
            .warm
            .set_parent_basis(&parent_key, PackedChebBasis::empty());
        ws_warm.warm.begin_sibling_exchange_batch(add_c);
        for d in [2usize, 4, 0] {
            let sib_key = parent_key.with_removed(d).with_inserted(add_c);
            let ev_w = evaluate_candidate(&prob, &sib_key, r_cut, None, &mut ws_warm, &mut prof);
            let sw = extract_eval_state(&ev_w, r_cut);
            if sw == CellState::Infeas {
                ws_warm.warm.promote_last_infeas_to_sibling(&sib_key, add_c);
            }
            let ev_c = evaluate_candidate(&prob, &sib_key, r_cut, None, &mut ws_cold, &mut prof);
            let sc = extract_eval_state(&ev_c, r_cut);
            assert_eq!(sw, sc, "sibling exchange d={d} state mismatch");
        }
        ws_warm.warm.clear_sibling_infeas();

        // Verify `basis_has_inactive_slot` and sibling-infeas bypass of `q_rows < 4 * d`.
        let dual_only_basis = PackedChebBasis::from_rows(&[
            PackedChebRow::Dual(0),
            PackedChebRow::DomainBox(0),
            PackedChebRow::DomainBox(1),
        ])
        .expect("dual-only basis");
        let with_inact_basis = PackedChebBasis::from_rows(&[
            PackedChebRow::Dual(0),
            PackedChebRow::Inactive(3),
            PackedChebRow::DomainBox(0),
        ])
        .expect("inactive-containing basis");
        assert!(!basis_has_inactive_slot(dual_only_basis));
        assert!(basis_has_inactive_slot(with_inact_basis));
        ws_warm.warm.begin_sibling_exchange_batch(add_c);
        let sib0 = parent_key.with_removed(2).with_inserted(add_c);
        let sib1 = parent_key.with_removed(4).with_inserted(add_c);
        ws_warm.warm.record_infeas_basis(&sib0, dual_only_basis);
        ws_warm.warm.promote_last_infeas_to_sibling(&sib0, add_c);
        assert_eq!(
            ws_warm
                .warm
                .resolve_warm_basis_for_key(&sib1, 1, prob.p_eff),
            dual_only_basis,
            "sibling_infeas_basis must bypass q_rows >= 4*d gate"
        );
        ws_warm.warm.clear_sibling_infeas();
    }

    #[test]
    fn test_cached_tier1_dual_flat_slab_roundtrip_and_factor_order() {
        use crate::kkt::DualFactorKind;

        // 1. Inline factor-order preservation (`k <= 32`, intentionally unsorted rank-1 order) + comp bounds + warm basis.
        let mut d = CachedTier1Dual::default();
        let active_unsorted = [17usize, 3, 29, 0, 11];
        let (k, n_red, p_eff) = (active_unsorted.len(), 6usize, 4usize);
        d.set_active_from_usize(&active_unsorted);
        d.n_red = n_red as u16;
        d.p_eff = p_eff as u16;
        assert_eq!(
            d.active_heap.capacity(),
            0,
            "k <= 32 must not allocate active_heap"
        );
        for (i, &want) in active_unsorted.iter().enumerate() {
            assert_eq!(d.active_at(i), want);
        }
        let mut out_act = Vec::new();
        d.write_active_into(&mut out_act);
        assert_eq!(out_act, active_unsorted);

        let f_lt: Vec<f64> = (0..k * p_eff).map(|i| 1.0 + i as f64).collect();
        let g_lt: Vec<f64> = (0..k).map(|i| 100.0 + i as f64).collect();
        let f_u: Vec<f64> = (0..n_red * p_eff).map(|i| 200.0 + i as f64).collect();
        let g_u: Vec<f64> = (0..n_red).map(|i| 300.0 + i as f64).collect();
        let fmat: Vec<f64> = (0..k * k).map(|i| 400.0 + i as f64).collect();
        let err_lam: Vec<f64> = (0..k).map(|i| 500.0 + i as f64).collect();
        let err_u_tot: Vec<f64> = (0..n_red).map(|i| 600.0 + i as f64).collect();
        let u_box_mag: Vec<f64> = (0..n_red).map(|i| 700.0 + i as f64).collect();

        d.data.extend_from_slice(&f_lt);
        d.data.extend_from_slice(&g_lt);
        d.has_u_law = true;
        d.data.extend_from_slice(&f_u);
        d.data.extend_from_slice(&g_u);
        d.data.extend_from_slice(&fmat);
        d.factor_kind = DualFactorKind::MgsQr;
        d.factor_has_mat = true;
        d.factor_gen = 0;
        d.data.extend_from_slice(&err_lam);
        d.data.extend_from_slice(&err_u_tot);
        d.data.extend_from_slice(&u_box_mag);
        d.comp_valid = true;
        let wb = PackedChebBasis::from_rows(&[
            PackedChebRow::Dual(17),
            PackedChebRow::Inactive(5),
            PackedChebRow::DomainBox(0),
        ])
        .unwrap();
        d.warm_basis = wb;

        assert!(d.is_valid_for(n_red, p_eff));
        assert_eq!(d.f_lt(), f_lt.as_slice());
        assert_eq!(d.g_lt(), g_lt.as_slice());
        assert_eq!(d.f_u(), f_u.as_slice());
        assert_eq!(d.g_u(), g_u.as_slice());
        assert_eq!(d.factor_mat(), fmat.as_slice());
        assert_eq!(d.err_lam(), err_lam.as_slice());
        assert_eq!(d.err_u_tot(), err_u_tot.as_slice());
        assert_eq!(d.u_box_mag(), u_box_mag.as_slice());
        assert_eq!(d.warm_basis, wb);
        assert_eq!(d.heap_bytes(), d.data.capacity() * 8);

        // 2. Heap spillover for `k = 36 > 32` preserving unsorted factor order, reset() retains slab capacity.
        let prev_cap = d.data.capacity();
        d.reset();
        assert_eq!(d.data.capacity(), prev_cap);
        assert!(d.warm_basis.is_empty());
        assert!(!d.comp_valid);
        let active_36: Vec<usize> = (0..36).rev().collect();
        d.set_active_from_usize(&active_36);
        d.n_red = 40;
        d.p_eff = 2;
        assert_eq!(d.active_heap.len(), 36);
        for (i, &want) in active_36.iter().enumerate() {
            assert_eq!(d.active_at(i), want);
        }
        d.write_active_into(&mut out_act);
        assert_eq!(out_act, active_36);
        assert_eq!(
            d.heap_bytes(),
            d.data.capacity() * 8 + d.active_heap.capacity() * 4
        );
    }

    #[test]
    fn test_slim_dual_and_zero_fu_chord_witness() {
        use crate::kkt::{rebuild_kkt_for_expand_with_cached, DualFactorKind};
        use crate::kkt_witness::{try_chord_midpoint_witness, ChordWitnessOut, FacetHint};
        use empqp_core::types::MpqpRaw;

        let (n, m, p) = (8usize, 48usize, 6usize);
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0 + 0.1 * (i as f64);
        }
        let mut f_th = vec![0.0; n * p];
        for i in 0..n {
            f_th[i * p + (i % p)] = -0.8;
            f_th[i * p + ((i + 1) % p)] = 0.25;
        }
        let mut a = vec![0.0; m * n];
        let mut b = vec![0.0; m];
        let mut b_th = vec![0.0; m * p];
        for i in 0..m {
            let j0 = i % n;
            let j1 = (i + 3) % n;
            a[i * n + j0] = 1.0;
            a[i * n + j1] = if i % 2 == 0 { 0.3 } else { -0.25 };
            b[i] = if i < 2 { -0.2 } else { 0.8 + 0.05 * (i as f64) };
            b_th[i * p + (i % p)] = 0.15;
        }
        let raw = MpqpRaw {
            n,
            m,
            p,
            n_eq: 0,
            k_th: 0,
            h,
            f: vec![0.0; n],
            f_th,
            a,
            b,
            b_th,
            eq: Vec::new(),
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            flags: 0,
            meta_json: String::new(),
        };
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize chord-witness test QP");
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);

        // 1. Zero-F_u chord witness (`u_law_ready = false`, with `t1.f_u`/`g_u` poisoned with NaN!)
        //    vs exact `u_law_ready = true`.
        let mut ws_nofu = KktWorkspace::new(&prob);
        let Tier1ActiveOutcome::Solved(mut s_nofu) = factor_and_solve_tier1_active(
            &prob,
            &key,
            true,
            false,
            false,
            1e-6,
            &mut ws_nofu,
            None,
        ) else {
            panic!("expected Cholesky Tier1 solve");
        };
        assert!(!s_nofu.u_law_ready);
        ws_nofu.tier1.f_u = vec![f64::NAN; n * p];
        ws_nofu.tier1.g_u = vec![f64::NAN; n];
        mark_active_flags(
            &mut ws_nofu.tier1.is_active,
            prob.m_ineq,
            &ws_nofu.tier1.active_idx,
        );
        let sum_fl = s_nofu.compute_tier1_u_bounds_no_fu(&prob, &mut ws_nofu);
        assert!(!s_nofu.u_law_ready);
        assert!(s_nofu.u_f_fro.is_finite() && s_nofu.u_f_fro > 0.0);

        let mut ws_full = KktWorkspace::new(&prob);
        let Tier1ActiveOutcome::Solved(mut s_full) = factor_and_solve_tier1_active(
            &prob,
            &key,
            true,
            false,
            false,
            1e-6,
            &mut ws_full,
            None,
        ) else {
            panic!("expected Cholesky Tier1 solve");
        };
        s_full.ensure_u_law_and_comp_parts(&prob, &ws_full.pre, &mut ws_full.tier1);
        mark_active_flags(
            &mut ws_full.tier1.is_active,
            prob.m_ineq,
            &ws_full.tier1.active_idx,
        );
        assert!(
            s_nofu.u_f_fro >= s_full.u_f_fro * (1.0 - 1e-12),
            "no-F_u u_f_fro bound must strictly upper-bound exact: nofu={}, exact={}",
            s_nofu.u_f_fro,
            s_full.u_f_fro
        );
        assert!(
            s_nofu.u_eff_mag >= s_full.u_eff_mag * (1.0 - 1e-12),
            "no-F_u u_eff_mag bound must strictly upper-bound exact: nofu={}, exact={}",
            s_nofu.u_eff_mag,
            s_full.u_eff_mag
        );

        let hint = FacetHint {
            theta_f: &[-0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            normal: &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let out_nofu = try_chord_midpoint_witness(
            &prob,
            &mut ws_nofu,
            s_nofu.u_f_fro,
            s_nofu.u_eff_mag,
            s_nofu.amp,
            s_nofu.amp_dual,
            s_nofu.active_w_input_scale,
            s_nofu.inv_r_fro2,
            s_nofu.comp_inact_params,
            s_nofu.is_mgs_qr(),
            1e-6,
            hint,
            None,
            false,
            sum_fl,
        );
        let out_full = try_chord_midpoint_witness(
            &prob,
            &mut ws_full,
            s_full.u_f_fro,
            s_full.u_eff_mag,
            s_full.amp,
            s_full.amp_dual,
            s_full.active_w_input_scale,
            s_full.inv_r_fro2,
            s_full.comp_inact_params,
            s_full.is_mgs_qr(),
            1e-6,
            hint,
            None,
            true,
            0.0,
        );
        match (&out_nofu, &out_full) {
            (
                ChordWitnessOut::Accepted {
                    r_lb: r_nf,
                    kkt_res: k_nf,
                    ..
                },
                ChordWitnessOut::Accepted { r_lb: r_fl, .. },
            ) => {
                assert!(r_nf.is_finite() && *r_nf >= 1e-6);
                assert!(
                    *r_nf <= *r_fl + 1e-10,
                    "zero-F_u r_lb must remain conservative"
                );
                assert!(k_nf.is_finite() && *k_nf <= 5e-10);
            }
            _ => panic!("expected both zero-F_u and full chord witnesses to accept"),
        }

        // 2. Slim CachedTier1Dual: Cholesky packs `has_u_law = false` (saving `n*(p+1)` f64s),
        //    rebuilds identical KktSystem, and is recycled; MGS-QR packs `has_u_law = true` and is NOT pooled.
        let dual_chol =
            pack_cached_tier1_dual(&prob, &s_nofu, &mut ws_nofu, PackedChebBasis::empty());
        assert!(!dual_chol.has_u_law);
        assert!(dual_chol.f_u().is_empty() && dual_chol.g_u().is_empty());
        assert_eq!(dual_chol.factor_kind, DualFactorKind::Cholesky);
        assert!(dual_chol.is_valid_for(n, p));

        let mut ws_mgs = KktWorkspace::new(&prob);
        let Tier1ActiveOutcome::Solved(s_mgs) =
            factor_and_solve_tier1_active(&prob, &key, true, true, false, 1e-6, &mut ws_mgs, None)
        else {
            panic!("expected MGS-QR Tier1 solve");
        };
        assert!(s_mgs.is_mgs_qr() && s_mgs.u_law_ready);
        let dual_mgs = pack_cached_tier1_dual(&prob, &s_mgs, &mut ws_mgs, PackedChebBasis::empty());
        assert!(dual_mgs.has_u_law);
        assert_eq!(dual_mgs.f_u().len(), n * p);
        assert_eq!(dual_mgs.g_u().len(), n);
        assert_eq!(dual_mgs.factor_kind, DualFactorKind::MgsQr);
        assert!(dual_mgs.is_valid_for(n, p));
        assert!(
            dual_chol.data.len() + n * (p + 1) <= dual_mgs.data.len() + 2 * 2,
            "slim Cholesky dual slab must omit n*(p+1) f_u/g_u entries"
        );

        let mut ws_reb1 = KktWorkspace::new(&prob);
        let mut ws_reb2 = KktWorkspace::new(&prob);
        let sys_chol = rebuild_kkt_for_expand_with_cached(
            &prob,
            &key,
            false,
            false,
            false,
            true,
            true,
            1e-6,
            None,
            Some(dual_chol.clone()),
            &mut ws_reb1,
        )
        .expect("rebuild from slim Cholesky dual");
        let sys_mgs = rebuild_kkt_for_expand_with_cached(
            &prob,
            &key,
            true,
            false,
            false,
            true,
            true,
            1e-6,
            None,
            Some(dual_mgs.clone()),
            &mut ws_reb2,
        )
        .expect("rebuild from MGS-QR dual");
        assert_eq!(sys_chol.q_rows, sys_mgs.q_rows);
        assert!(
            (sys_chol.f_u_fro - sys_mgs.f_u_fro).abs() <= 1e-11 * (1.0 + sys_mgs.f_u_fro),
            "rebuilt f_u_fro must match exact: chol={}, mgs={}",
            sys_chol.f_u_fro,
            sys_mgs.f_u_fro
        );

        // Recycle policy: MGS (`has_u_law = true`) dropped; Cholesky (`has_u_law = false`) pooled.
        ws_reb1.cache.recycled_dual.clear();
        ws_reb1.recycle_dual(dual_mgs);
        assert!(
            ws_reb1.cache.recycled_dual.is_empty(),
            "MGS-QR dual slab (has_u_law=true) must be dropped, not pooled"
        );
        ws_reb1.recycle_dual(dual_chol);
        assert_eq!(ws_reb1.cache.recycled_dual.len(), 1);
    }

    #[test]
    fn test_domain_poly_and_adaptive_lazy_bail_parity() {
        let r_cut = 1e-6_f64;

        // 1. `m <= 64` with `DomainPoly` rows (`k_th > 0`): verify direct `!use_lazy_cuts` path
        //    matches Tier-2 `evaluate_active_set_with_hint(..., force_tier2 = true)` 100%.
        let mut raw_poly = make_coupled_mpqp(6, 36, 4);
        raw_poly.k_th = 2;
        raw_poly.ath = vec![
            1.0, 0.0, 0.0, 0.0, // th_0 <= 0.2
            0.0, 1.0, 0.0, 0.0, // th_1 <= 0.2
        ];
        raw_poly.bth = vec![0.2, 0.2];
        let prob_poly = NormalizedProblem::from_raw(&raw_poly).expect("norm poly");
        let mut ws_fast = KktWorkspace::new(&prob_poly);
        let mut ws_t2 = KktWorkspace::new(&prob_poly);
        let mut prof = PhaseProfiler::new();
        for i in 0..8usize {
            for j in (i + 1)..10usize {
                let key = ActiveSetKey::from_indices(prob_poly.m_ineq, &[i, j]);
                let ev_f =
                    evaluate_candidate(&prob_poly, &key, r_cut, None, &mut ws_fast, &mut prof);
                let ev_t2 = evaluate_active_set_with_hint(
                    &prob_poly, &key, r_cut, None, &mut ws_t2, &mut prof, true,
                );
                let sf = extract_eval_state(&ev_f, r_cut);
                let st2 = extract_eval_state(&CandidateEval::Full(ev_t2), r_cut);
                assert_eq!(
                    sf, st2,
                    "m<=64 DomainPoly dual-only kill parity mismatch on {key:?}"
                );
            }
        }

        // 2. `m = 120 > 64` high-violation region exercising adaptive `sel_k` + early SIMD batch bail:
        //    verify exact parity vs Tier-2 across k = 0..3 candidates.
        let raw_big = make_coupled_mpqp(8, 120, 6);
        let prob_big = NormalizedProblem::from_raw(&raw_big).expect("norm big");
        let mut ws_bf = KktWorkspace::new(&prob_big);
        let mut ws_bt2 = KktWorkspace::new(&prob_big);
        let keys = [
            ActiveSetKey::empty(prob_big.m_ineq),
            ActiveSetKey::from_indices(prob_big.m_ineq, &[0]),
            ActiveSetKey::from_indices(prob_big.m_ineq, &[0, 2]),
            ActiveSetKey::from_indices(prob_big.m_ineq, &[0, 1]),
            ActiveSetKey::from_indices(prob_big.m_ineq, &[2, 4, 6]),
        ];
        for key in &keys {
            let ev_f = evaluate_candidate(&prob_big, key, r_cut, None, &mut ws_bf, &mut prof);
            let ev_t2 = evaluate_active_set_with_hint(
                &prob_big,
                key,
                r_cut,
                None,
                &mut ws_bt2,
                &mut prof,
                true,
            );
            assert_eq!(
                extract_eval_state(&ev_f, r_cut),
                extract_eval_state(&CandidateEval::Full(ev_t2), r_cut),
                "m=120 adaptive lazy bail parity mismatch on {key:?}"
            );
        }
    }
}
