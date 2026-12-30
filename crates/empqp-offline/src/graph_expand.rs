//! Neighbor active-set expansion and outward facet coverage verification across critical-region facets.
//!
//! # Architectural Boundary
//! Shared by both single-threaded (`ExplorationCtx`) and multi-threaded (`mt`) graph traversal via
//! [`GraphBackend`]. Resolves clean non-degenerate facets via 1-add, 1-drop, and 1-exchange active-set
//! transitions without anchor LPs whenever an expandable region/thin cell covers the shared facet
//! without zero-volume collapse, skips coincident-facet `RayRescue` when an `r_cut`-stepped probe is
//! strictly covered by a full-dimensional region, and escalates uncovered facets to outward ray rescue.
//!
//! # Primary Entry Points
//! - [`expand_neighbors_generic`]: Iterates over all minimal facets in a [`FacetBatch`] and enqueues adjacent cells.
//! - `classify_candidate_ext`: Claims, evaluates, forwards parent entry-facet witness hints, and optionally
//!   verifies outward facet coverage of a candidate active-set key.

use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::linalg::neumaier_dot;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{ActiveSetKey, SolveStatus};

use crate::graph::{classify_cheb_result, ClaimOutcome, GraphBackend, PendingEntry};
use crate::kkt::{KktEvalResult, KktSystem, KktWorkspace, RowKind};
use crate::kkt_cover::{
    rebuild_kkt_for_cover_opts, verify_key_covers_facet_pointwise_detail, PointwiseCoverOut,
};
use crate::kkt_lazy::{evaluate_candidate, CandidateEval, FacetHint};
use crate::kkt_mgs_qr::{CompactCircuit, MAX_COMPACT_LICQ_M, MAX_LICQ_CIRCUIT_BITS};
use crate::kkt_rank1::{InactiveAddScreenCode, SmallDrops, SmallV};
use crate::minrep::{AnchorVec, EntryFacetHint, FacetBatch};
use crate::prof::{PhaseBucket, PruneCounter};
use crate::psd::{
    evaluate_psd_active_set, evaluate_psd_cover_only, extract_canonical_psd_keys_from_online,
    find_psd_dual_drop_entering, screen_psd_inactive_drops, take_psd_canon_redirect, PsdDropScreen,
};
use crate::ray_rescue::{
    compute_facet_anchor_0lp, compute_facet_cover_point_0lp, ray_dist_to_k_boundary_prob,
    run_outward_ray_rescue_generic, solve_facet_chebyshev_anchor_lp_certified, FacetAnchorOutcome,
};
use crate::visited::{hash_active_set_key, hash_dyn_words, CellState, VisitedEntry};

/// Single-allocation 1-exchange `(cur_key \ {drop_d}) U {add_c}` avoiding the intermediate `Dyn`
/// heap allocation of `cur_key.with_removed(drop_d).with_inserted(add_c)`.
#[inline]
fn active_set_exchange(cur_key: &ActiveSetKey, drop_d: usize, add_c: usize) -> ActiveSetKey {
    match cur_key {
        ActiveSetKey::Dyn(ws) => {
            let mut next = ws.clone();
            next[drop_d >> 6] &= !(1u64 << (drop_d & 63));
            next[add_c >> 6] |= 1u64 << (add_c & 63);
            ActiveSetKey::Dyn(next)
        }
        _ => cur_key.with_removed(drop_d).with_inserted(add_c),
    }
}

/// Pre-screen for `Dual(d)` tight inactive rows (`slack <= 1e-6`), appending every row `k` with
/// `slack_approx <= 1e-4 + err_est` into `out_cands` so the exact `neumaier_dot` +
/// `dual_screen.cert_infeas` pass runs only on the tiny tight set.
#[allow(clippy::too_many_arguments)]
fn prescreen_dual_tight_inactive(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
    z_red_f: &[f64],
    tf: &[f64],
    cur_key: &ActiveSetKey,
    out_cands: &mut Vec<usize>,
) {
    out_cands.clear();
    let (m_ineq, n_red, p_eff) = (prob.m_ineq, prob.n_red, prob.p_eff);
    let z_l2 = crate::kkt::overflow_safe_l2(z_red_f);
    let tf_l2 = crate::kkt::overflow_safe_l2(tf);

    let g_np = ((n_red + p_eff + 8) as f64) * f64::EPSILON;
    for k in 0..m_ineq {
        if cur_key.contains(k) {
            continue;
        }
        let a_nrm = pre.a_ineq_norms[k];
        if !a_nrm.is_finite() || a_nrm <= 1e-14 {
            continue;
        }
        let a_row = &prob.a_ineq[k * n_red..(k + 1) * n_red];
        let b_row = &prob.b_th_ineq[k * p_eff..(k + 1) * p_eff];
        let mut dot_a = 0.0f64;
        for j in 0..n_red {
            dot_a = fmadd(a_row[j], z_red_f[j], dot_a);
        }
        let mut dot_b = 0.0f64;
        for t in 0..p_eff {
            dot_b = fmadd(b_row[t], tf[t], dot_b);
        }
        let bk = prob.b_ineq[k];
        let slack_approx = (bk + dot_b - dot_a) / a_nrm;
        let err_est = g_np * ((bk.abs() + pre.b_th_ineq_norms[k] * tf_l2) / a_nrm + z_l2);
        if !slack_approx.is_finite() || !err_est.is_finite() || slack_approx <= 1e-4 + err_est {
            out_cands.push(k);
        }
    }
}

/// Check whether halfspaces `(a_rows, b_rhs)` cover `theta_f` on the outward side (`+facet_normal`)
/// using micro-step `step_out = (1e-3 * r_cut).clamp(1e-11, 1e-8)` so narrow oblique wedges are
/// never falsely rejected!
#[allow(clippy::too_many_arguments)]
fn check_rows_cover_outward_facet(
    a_rows: &[f64],
    b_rhs: &[f64],
    q_rows: usize,
    p: usize,
    theta_f: &[f64],
    facet_normal: &[f64],
    r_cut: f64,
) -> bool {
    if theta_f.len() != p || facet_normal.len() != p {
        return false;
    }
    let step_out = (1e-3 * r_cut).clamp(1e-11, 1e-8);
    for r in 0..q_rows {
        let row = &a_rows[r * p..(r + 1) * p];
        let nrm = row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
        let rhs = b_rhs[r];
        if nrm <= 1e-14 * rhs.abs().max(1.0) {
            if rhs < -1e-9 {
                return false;
            }
            continue;
        }
        let inv_n = 1.0 / nrm;
        let dot_f = neumaier_dot(row, theta_f);
        let viol = (dot_f - rhs) * inv_n;
        if !viol.is_finite() || viol > 1e-5 {
            return false;
        }
        if neumaier_dot(row, facet_normal) * inv_n > 0.999 && (rhs - dot_f) * inv_n < step_out {
            return false;
        }
    }
    true
}

/// Check whether `theta_probe = theta_f + r_cut * f_normal` lies strictly inside `(a_rows, b_rhs, row_err)`
/// (`(rhs - a_r^T theta_probe) > row_err[r] + 1e-9 * ||a_r||` across all rows), matching
/// `RayRescue` step 0 (`delta = r_cut`) hitting `ProbeOutcome::HitRegion(_) => break`.
#[allow(clippy::too_many_arguments)]
fn check_rows_cover_rcut_probe(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p: usize,
    theta_f: &[f64],
    f_normal: &[f64],
    r_cut: f64,
) -> bool {
    if theta_f.len() != p || f_normal.len() != p {
        return false;
    }
    let mut stack_probe = [0.0f64; 32];
    let mut heap_probe = Vec::new();
    let theta_probe: &mut [f64] = if p <= 32 {
        &mut stack_probe[..p]
    } else {
        heap_probe.resize(p, 0.0);
        &mut heap_probe[..]
    };
    for j in 0..p {
        let v = fmadd(r_cut, f_normal[j], theta_f[j]);
        if !v.is_finite() || v.abs() >= 1.0 - 1e-9 {
            return false;
        }
        theta_probe[j] = v;
    }
    for r in 0..q_rows {
        let row = &a_rows[r * p..(r + 1) * p];
        let nrm = row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
        let rhs = b_rhs[r];
        let err = row_err_norm.get(r).copied().unwrap_or(0.0).max(0.0);
        let slack = rhs - neumaier_dot(row, theta_probe);
        if !slack.is_finite() || slack <= err + 1e-9 * nrm {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_rows_cover_pair(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p: usize,
    st: CellState,
    theta_f: &[f64],
    facet_normal: &[f64],
    r_cut: f64,
    want_rcut_probe: bool,
) -> (bool, bool) {
    let cov_out =
        check_rows_cover_outward_facet(a_rows, b_rhs, q_rows, p, theta_f, facet_normal, r_cut);
    let cov_rcut = want_rcut_probe
        && st == CellState::Region
        && check_rows_cover_rcut_probe(
            a_rows,
            b_rhs,
            row_err_norm,
            q_rows,
            p,
            theta_f,
            facet_normal,
            r_cut,
        );
    (cov_out, cov_rcut)
}

#[inline]
fn eval_sys_cover_pair(
    sys: &KktSystem,
    st: CellState,
    theta_f: &[f64],
    facet_normal: &[f64],
    r_cut: f64,
    want_rcut_probe: bool,
) -> (bool, bool) {
    eval_rows_cover_pair(
        &sys.a_rows,
        &sys.b_rhs,
        &sys.row_err_norm,
        sys.q_rows,
        sys.p_eff,
        st,
        theta_f,
        facet_normal,
        r_cut,
        want_rcut_probe,
    )
}

/// Side-effect-free outward-facet (and optional `r_cut`-probe) coverage check reading `ws.last_lp`,
/// zero-copy complete `ws.tier1.lazy` rows, or `rebuild_kkt_for_cover`.
fn verify_key_covers_facet_ext<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    canon_key: &ActiveSetKey,
    st: CellState,
    theta_f: &[f64],
    facet_normal: &[f64],
    want_rcut_probe: bool,
) -> (bool, bool) {
    if !matches!(st, CellState::Region | CellState::Thin) {
        return (false, false);
    }
    let params = backend.params();
    let sc = backend.scratch();
    if params.is_psd_or_lp {
        if let Some(sys) = sc.kkt_ws.peek_cover_sys(params.prob, canon_key) {
            return eval_sys_cover_pair(
                sys,
                st,
                theta_f,
                facet_normal,
                params.r_cut,
                want_rcut_probe,
            );
        }
        if let Some(sys) = evaluate_psd_cover_only(params.prob, canon_key, sc.kkt_ws, sc.prof) {
            let res = eval_sys_cover_pair(
                &sys,
                st,
                theta_f,
                facet_normal,
                params.r_cut,
                want_rcut_probe,
            );
            sc.kkt_ws.stash_cover_sys(params.prob, sys);
            return res;
        }
        return (false, false);
    }
    if let Some(sys) = sc.kkt_ws.peek_cover_sys(params.prob, canon_key) {
        return eval_sys_cover_pair(
            sys,
            st,
            theta_f,
            facet_normal,
            params.r_cut,
            want_rcut_probe,
        );
    }
    let lazy = &sc.kkt_ws.tier1.lazy;
    let p_eff = params.prob.p_eff;
    if lazy.last_lazy_complete
        && lazy.last_lazy_key.as_ref() == Some(canon_key)
        && lazy.a_rows.len() == lazy.b_rhs.len() * p_eff
    {
        return eval_rows_cover_pair(
            &lazy.a_rows,
            &lazy.b_rhs,
            &lazy.row_err,
            lazy.b_rhs.len(),
            p_eff,
            st,
            theta_f,
            facet_normal,
            params.r_cut,
            want_rcut_probe,
        );
    }
    let skip_tier1 = match verify_key_covers_facet_pointwise_detail(
        params.prob,
        canon_key,
        st == CellState::Region,
        theta_f,
        facet_normal,
        params.r_cut,
        want_rcut_probe,
        sc.kkt_ws,
    ) {
        PointwiseCoverOut::Decided(co, cr) => return (co, cr),
        PointwiseCoverOut::Tier1AmbigConstZero => true,
        PointwiseCoverOut::Fallback => false,
    };
    let Some(sys) = rebuild_kkt_for_cover_opts(params.prob, canon_key, skip_tier1, sc.kkt_ws)
    else {
        return (false, false);
    };
    let res = eval_sys_cover_pair(
        &sys,
        st,
        theta_f,
        facet_normal,
        params.r_cut,
        want_rcut_probe,
    );
    if sys.used_qr_protection || sys.used_eft_ir || sys.is_degen_primal || sys.is_degen_dual {
        sc.kkt_ws.stash_cover_sys(params.prob, sys);
    } else {
        sc.kkt_ws.recycle_sys(sys);
    }
    res
}

#[inline]
fn anchor_vec_from_slice(src: &[f64]) -> AnchorVec {
    let mut out = AnchorVec::zeros(src.len());
    out.as_mut_slice().copy_from_slice(src);
    out
}

/// Per-region Structure-of-Arrays transpose of `FacetBatch` normals (`p × f_pad4`) built once
/// per region (`facets.len() >= 32`) so heuristic chord-hint interiority & 0-LP tangent scans
/// run 4-wide AVX2 FMA (instead of `O(F^2)` scalar `neumaier_dot` loops).
#[cfg(target_arch = "x86_64")]
struct FacetSoA {
    f_len: usize,
    f_pad4: usize,
    p: usize,
    a_soa: Vec<f64>,
    rhs_pad: Vec<f64>,
}

#[cfg(not(target_arch = "x86_64"))]
struct FacetSoA;

impl FacetSoA {
    #[cfg(target_arch = "x86_64")]
    fn from_facets(facets: &FacetBatch, p: usize) -> Option<Self> {
        let f_len = facets.len();
        if f_len < 32 || p == 0 {
            return None;
        }
        let f_pad4 = (f_len + 3) & !3;
        let mut a_soa = vec![0.0f64; p * f_pad4];
        let mut rhs_pad = vec![1e300_f64; f_pad4];
        for k in 0..f_len {
            let row = facets.normal(k);
            for d in 0..p {
                a_soa[d * f_pad4 + k] = row[d];
            }
            rhs_pad[k] = facets.rhs[k];
        }
        Some(Self {
            f_len,
            f_pad4,
            p,
            a_soa,
            rhs_pad,
        })
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn from_facets(_facets: &FacetBatch, _p: usize) -> Option<Self> {
        None
    }
}

#[inline(always)]
fn fast_dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for j in 0..a.len() {
        s = fmadd(a[j], b[j], s);
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn is_interior_facets_avx2(soa: &FacetSoA, f_idx: usize, pt: &[f64], margin: f64) -> bool {
    use core::arch::x86_64::*;

    let f_len = soa.f_len;
    let f_pad4 = soa.f_pad4;
    let p = soa.p;
    let a_ptr = soa.a_soa.as_ptr();
    let r_ptr = soa.rhs_pad.as_ptr();
    let pt_ptr = pt.as_ptr();
    let v_zero = _mm256_setzero_pd();
    let v_margin = _mm256_set1_pd(margin);

    let mut k = 0usize;
    while k < f_len {
        let mut v_dot = v_zero;
        let mut d = 0usize;
        while d + 2 <= p {
            let a0 = _mm256_loadu_pd(a_ptr.add(d * f_pad4 + k));
            let a1 = _mm256_loadu_pd(a_ptr.add((d + 1) * f_pad4 + k));
            v_dot = _mm256_fmadd_pd(a0, _mm256_set1_pd(*pt_ptr.add(d)), v_dot);
            v_dot = _mm256_fmadd_pd(a1, _mm256_set1_pd(*pt_ptr.add(d + 1)), v_dot);
            d += 2;
        }
        if d < p {
            let a0 = _mm256_loadu_pd(a_ptr.add(d * f_pad4 + k));
            v_dot = _mm256_fmadd_pd(a0, _mm256_set1_pd(*pt_ptr.add(d)), v_dot);
        }
        let v_sl = _mm256_sub_pd(_mm256_loadu_pd(r_ptr.add(k)), v_dot);
        let v_ok = _mm256_cmp_pd::<_CMP_GT_OQ>(v_sl, v_margin);
        let mut bad = (!_mm256_movemask_pd(v_ok)) & 0xF;
        if k + 4 > f_len {
            bad &= (1i32 << (f_len - k)) - 1;
        }
        if f_idx >= k && f_idx < k + 4 {
            bad &= !(1i32 << (f_idx - k));
        }
        if bad != 0 {
            return false;
        }
        k += 4;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn worst_facet_avx2(soa: &FacetSoA, f_idx: usize, pt: &[f64]) -> (f64, usize) {
    use core::arch::x86_64::*;

    let f_len = soa.f_len;
    let f_pad4 = soa.f_pad4;
    let p = soa.p;
    let a_ptr = soa.a_soa.as_ptr();
    let r_ptr = soa.rhs_pad.as_ptr();
    let pt_ptr = pt.as_ptr();
    let v_zero = _mm256_setzero_pd();
    let mut best_sl = f64::INFINITY;
    let mut best_k = usize::MAX;
    let mut v_best = _mm256_set1_pd(best_sl);

    let mut k = 0usize;
    while k < f_len {
        let mut v_dot = v_zero;
        let mut d = 0usize;
        while d + 2 <= p {
            let a0 = _mm256_loadu_pd(a_ptr.add(d * f_pad4 + k));
            let a1 = _mm256_loadu_pd(a_ptr.add((d + 1) * f_pad4 + k));
            v_dot = _mm256_fmadd_pd(a0, _mm256_set1_pd(*pt_ptr.add(d)), v_dot);
            v_dot = _mm256_fmadd_pd(a1, _mm256_set1_pd(*pt_ptr.add(d + 1)), v_dot);
            d += 2;
        }
        if d < p {
            let a0 = _mm256_loadu_pd(a_ptr.add(d * f_pad4 + k));
            v_dot = _mm256_fmadd_pd(a0, _mm256_set1_pd(*pt_ptr.add(d)), v_dot);
        }
        let v_sl = _mm256_sub_pd(_mm256_loadu_pd(r_ptr.add(k)), v_dot);
        let mut lt_m = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(v_sl, v_best)) as u32;
        if k + 4 > f_len {
            lt_m &= (1u32 << (f_len - k)) - 1;
        }
        if f_idx >= k && f_idx < k + 4 {
            lt_m &= !(1u32 << (f_idx - k));
        }
        if lt_m != 0 {
            let mut sl4 = [0.0f64; 4];
            _mm256_storeu_pd(sl4.as_mut_ptr(), v_sl);
            let mut m = lt_m;
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                if sl4[l] < best_sl {
                    best_sl = sl4[l];
                    best_k = k + l;
                }
            }
            v_best = _mm256_set1_pd(best_sl);
        }
        k += 4;
    }
    (best_sl, best_k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn facet_line_interval_avx2(
    soa: &FacetSoA,
    f_idx: usize,
    pt: &[f64],
    dir: &[f64],
    t_lo: &mut f64,
    t_hi: &mut f64,
) -> bool {
    use core::arch::x86_64::*;

    let f_len = soa.f_len;
    let f_pad4 = soa.f_pad4;
    let p = soa.p;
    let a_ptr = soa.a_soa.as_ptr();
    let r_ptr = soa.rhs_pad.as_ptr();
    let pt_ptr = pt.as_ptr();
    let dr_ptr = dir.as_ptr();
    let v_zero = _mm256_setzero_pd();
    let mut cur_lo = *t_lo;
    let mut cur_hi = *t_hi;

    let mut k = 0usize;
    while k < f_len {
        let mut v_dot_p = v_zero;
        let mut v_dot_d = v_zero;
        for d in 0..p {
            let av = _mm256_loadu_pd(a_ptr.add(d * f_pad4 + k));
            v_dot_p = _mm256_fmadd_pd(av, _mm256_set1_pd(*pt_ptr.add(d)), v_dot_p);
            v_dot_d = _mm256_fmadd_pd(av, _mm256_set1_pd(*dr_ptr.add(d)), v_dot_d);
        }
        let v_sl = _mm256_sub_pd(_mm256_loadu_pd(r_ptr.add(k)), v_dot_p);
        let mut sl4 = [0.0f64; 4];
        let mut dn4 = [0.0f64; 4];
        _mm256_storeu_pd(sl4.as_mut_ptr(), v_sl);
        _mm256_storeu_pd(dn4.as_mut_ptr(), v_dot_d);
        let nl = (f_len - k).min(4);
        for l in 0..nl {
            let row_k = k + l;
            if row_k == f_idx {
                continue;
            }
            let slack = sl4[l];
            let denom = dn4[l];
            if denom > 1e-12 {
                cur_hi = cur_hi.min(slack / denom);
            } else if denom < -1e-12 {
                cur_lo = cur_lo.max(slack / denom);
            } else if slack <= 0.0 {
                return false;
            }
            if !(cur_lo < cur_hi) {
                return false;
            }
        }
        k += 4;
    }
    *t_lo = cur_lo;
    *t_hi = cur_hi;
    cur_lo.is_finite() && cur_hi.is_finite() && cur_lo < cur_hi
}

fn is_interior_fast_hint(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    facet_soa: Option<&FacetSoA>,
    f_idx: usize,
    pt: &[f64],
    margin: f64,
) -> bool {
    let p = prob.p_eff;
    for &v in pt {
        if !v.is_finite() || v.abs() >= 1.0 - margin {
            return false;
        }
    }
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p..(c + 1) * p];
        if (fast_dot_f64(row, a_j) - 1.0).abs() <= 1e-12 && (prob.b_th_norm[c] - b_j).abs() <= 1e-9
        {
            continue;
        }
        if !(prob.b_th_norm[c] - fast_dot_f64(row, pt) > margin) {
            return false;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(soa) = facet_soa {
        if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
            && soa.p == p
            && pt.len() >= p
        {
            // SAFETY: AVX2+FMA verified at runtime and `soa` is `f_pad4`-aligned.
            return unsafe { is_interior_facets_avx2(soa, f_idx, pt, margin) };
        }
    }
    let _ = facet_soa;
    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        if !(facets.rhs[k] - fast_dot_f64(facets.normal(k), pt) > margin) {
            return false;
        }
    }
    true
}

fn worst_constraint_fast_hint(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    facet_soa: Option<&FacetSoA>,
    f_idx: usize,
    pt: &[f64],
    worst_normal: &mut [f64],
) -> f64 {
    let p = prob.p_eff;
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];
    let mut min_slack = f64::INFINITY;
    for d in 0..p {
        let s_hi = 1.0 - pt[d];
        if s_hi < min_slack {
            min_slack = s_hi;
            worst_normal.fill(0.0);
            worst_normal[d] = 1.0;
        }
        let s_lo = 1.0 + pt[d];
        if s_lo < min_slack {
            min_slack = s_lo;
            worst_normal.fill(0.0);
            worst_normal[d] = -1.0;
        }
    }
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p..(c + 1) * p];
        if (fast_dot_f64(row, a_j) - 1.0).abs() <= 1e-12 && (prob.b_th_norm[c] - b_j).abs() <= 1e-9
        {
            continue;
        }
        let s = prob.b_th_norm[c] - fast_dot_f64(row, pt);
        if s < min_slack {
            min_slack = s;
            worst_normal.copy_from_slice(row);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(soa) = facet_soa {
        if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
            && soa.p == p
            && pt.len() >= p
        {
            // SAFETY: AVX2+FMA verified at runtime and `soa` is `f_pad4`-aligned.
            let (sl_f, k_f) = unsafe { worst_facet_avx2(soa, f_idx, pt) };
            if k_f < facets.len() && sl_f < min_slack {
                min_slack = sl_f;
                worst_normal.copy_from_slice(facets.normal(k_f));
            }
            return min_slack;
        }
    }
    let _ = facet_soa;
    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        let row = facets.normal(k);
        let s = facets.rhs[k] - fast_dot_f64(row, pt);
        if s < min_slack {
            min_slack = s;
            worst_normal.copy_from_slice(row);
        }
    }
    min_slack
}

fn facet_line_interval_fast_hint(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    facet_soa: Option<&FacetSoA>,
    f_idx: usize,
    pt: &[f64],
    dir: &[f64],
) -> Option<(f64, f64)> {
    let p = prob.p_eff;
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];
    let mut t_lo = f64::NEG_INFINITY;
    let mut t_hi = f64::INFINITY;
    for d in 0..p {
        let s_hi = 1.0 - pt[d];
        let dd = dir[d];
        if dd > 1e-12 {
            t_hi = t_hi.min(s_hi / dd);
        } else if dd < -1e-12 {
            t_lo = t_lo.max(s_hi / dd);
        } else if s_hi <= 0.0 {
            return None;
        }
        let s_lo = 1.0 + pt[d];
        let ndd = -dd;
        if ndd > 1e-12 {
            t_hi = t_hi.min(s_lo / ndd);
        } else if ndd < -1e-12 {
            t_lo = t_lo.max(s_lo / ndd);
        } else if s_lo <= 0.0 {
            return None;
        }
        if !(t_lo < t_hi) {
            return None;
        }
    }
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p..(c + 1) * p];
        if (fast_dot_f64(row, a_j) - 1.0).abs() <= 1e-12 && (prob.b_th_norm[c] - b_j).abs() <= 1e-9
        {
            continue;
        }
        let slack = prob.b_th_norm[c] - fast_dot_f64(row, pt);
        let denom = fast_dot_f64(row, dir);
        if denom > 1e-12 {
            t_hi = t_hi.min(slack / denom);
        } else if denom < -1e-12 {
            t_lo = t_lo.max(slack / denom);
        } else if slack <= 0.0 {
            return None;
        }
        if !(t_lo < t_hi) {
            return None;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(soa) = facet_soa {
        if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
            && soa.p == p
            && pt.len() >= p
            && dir.len() >= p
        {
            // SAFETY: AVX2+FMA verified at runtime and `soa` is `f_pad4`-aligned.
            return unsafe {
                facet_line_interval_avx2(soa, f_idx, pt, dir, &mut t_lo, &mut t_hi)
                    .then_some((t_lo, t_hi))
            };
        }
    }
    let _ = facet_soa;
    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        let row = facets.normal(k);
        let slack = facets.rhs[k] - fast_dot_f64(row, pt);
        let denom = fast_dot_f64(row, dir);
        if denom > 1e-12 {
            t_hi = t_hi.min(slack / denom);
        } else if denom < -1e-12 {
            t_lo = t_lo.max(slack / denom);
        } else if slack <= 0.0 {
            return None;
        }
        if !(t_lo < t_hi) {
            return None;
        }
    }
    (t_lo.is_finite() && t_hi.is_finite() && t_lo < t_hi).then_some((t_lo, t_hi))
}

/// Fast SIMD/FMA heuristic facet starting point strictly for `FacetHint` (`try_chord_midpoint_witness`,
/// which independently certifies all constraints with full Higham + EFT rigor).
fn compute_chord_hint_0lp_fast(
    prob: &NormalizedProblem<'_>,
    theta_c: &[f64],
    r_c: f64,
    r_cut: f64,
    facets: &FacetBatch,
    facet_soa: Option<&FacetSoA>,
    f_idx: usize,
    entry_pt_opt: Option<&[f64]>,
) -> Option<AnchorVec> {
    let p = prob.p_eff;
    if p == 0 {
        return None;
    }
    let margin = (2.0 * r_cut).min(0.25 * r_c).max(1e-10);
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];
    let dist = b_j - fast_dot_f64(a_j, theta_c);
    if !dist.is_finite() {
        return None;
    }

    if let Some(ept) = entry_pt_opt {
        if is_interior_fast_hint(prob, facets, facet_soa, f_idx, ept, margin) {
            return Some(anchor_vec_from_slice(ept));
        }
    }

    let mut stack_buf = [0.0f64; 192];
    let mut heap_buf = Vec::new();
    let buf: &mut [f64] = if p <= 32 {
        &mut stack_buf[..6 * p]
    } else {
        heap_buf.resize(6 * p, 0.0);
        &mut heap_buf[..]
    };
    let (p_proj, rest) = buf.split_at_mut(p);
    let (best_pt, rest) = rest.split_at_mut(p);
    let (cur_pt, rest) = rest.split_at_mut(p);
    let (worst_n, rest) = rest.split_at_mut(p);
    let (alt_worst, dir) = rest.split_at_mut(p);

    for j in 0..p {
        p_proj[j] = fmadd(dist, a_j[j], theta_c[j]);
    }
    if is_interior_fast_hint(prob, facets, facet_soa, f_idx, p_proj, margin) {
        return Some(anchor_vec_from_slice(p_proj));
    }
    if p <= 1 {
        if margin > 1e-10 {
            if let Some(ept) = entry_pt_opt {
                if is_interior_fast_hint(prob, facets, facet_soa, f_idx, ept, 1e-10) {
                    return Some(anchor_vec_from_slice(ept));
                }
            }
            if is_interior_fast_hint(prob, facets, facet_soa, f_idx, p_proj, 1e-10) {
                return Some(anchor_vec_from_slice(p_proj));
            }
        }
        return None;
    }

    let mut best_slack =
        worst_constraint_fast_hint(prob, facets, facet_soa, f_idx, p_proj, worst_n);
    best_pt.copy_from_slice(p_proj);
    cur_pt.copy_from_slice(p_proj);
    if let Some(ept) = entry_pt_opt {
        let s_anc = worst_constraint_fast_hint(prob, facets, facet_soa, f_idx, ept, alt_worst);
        if s_anc > best_slack {
            best_slack = s_anc;
            best_pt.copy_from_slice(ept);
            cur_pt.copy_from_slice(ept);
            worst_n.copy_from_slice(alt_worst);
        }
    }

    for _ in 0..2 {
        let alpha = fast_dot_f64(worst_n, a_j);
        let mut d_nrm2 = 0.0f64;
        for d in 0..p {
            let v = fmadd(alpha, a_j[d], -worst_n[d]);
            dir[d] = v;
            d_nrm2 = fmadd(v, v, d_nrm2);
        }
        let d_nrm = d_nrm2.sqrt();
        if !d_nrm.is_finite() || d_nrm <= 1e-12 {
            break;
        }
        let inv_d = 1.0 / d_nrm;
        for v in dir.iter_mut() {
            *v *= inv_d;
        }
        let Some((t_lo, t_hi)) =
            facet_line_interval_fast_hint(prob, facets, facet_soa, f_idx, cur_pt, dir)
        else {
            break;
        };
        let t_mid = 0.5 * (t_lo + t_hi);
        for d in 0..p {
            cur_pt[d] = fmadd(t_mid, dir[d], cur_pt[d]);
        }
        let s_new = worst_constraint_fast_hint(prob, facets, facet_soa, f_idx, cur_pt, worst_n);
        if s_new > best_slack {
            best_slack = s_new;
            best_pt.copy_from_slice(cur_pt);
            if best_slack > margin {
                return Some(anchor_vec_from_slice(best_pt));
            }
        }
    }
    let min_ok = margin.min(1e-10);
    if best_slack > min_ok {
        Some(anchor_vec_from_slice(best_pt))
    } else {
        None
    }
}

/// Unified per-facet lazy anchor cache sharing `(1 - t) * theta_c + t * theta_w` between
/// `FacetHint` (certified interior facet point via exact convexity bypass or fast SIMD 0-LP)
/// and `EntryFacetHint` (child minrep entry-facet witness), computed at most once per facet
/// with zero heap allocations for `p <= 8`.
struct LazyFacetAnchor<'p, 'f, 'raw> {
    prob: &'p empqp_core::problem::NormalizedProblem<'raw>,
    theta_c: &'f [f64],
    r_c: f64,
    r_cut: f64,
    is_region: bool,
    facets: &'f FacetBatch,
    row_err_norm: &'f [f64],
    facet_soa: Option<&'f FacetSoA>,
    f_idx: usize,
    has_copies: bool,
    clean_nondegen_facet: bool,
    // `entry_state`: 0 = uncomputed, 1 = witness in `entry_pt`, 2 = no witness (proj uncomputed),
    // 3 = orthogonal projection in `entry_pt` (mutually exclusive with witness).
    entry_state: u8,
    // `anchor_state`: 0 = uncomputed, 1 = certified witness in `entry_pt`, 2 = fallback in `anchor`, 3 = None.
    anchor_state: u8,
    // `chord_hint_state`: 0 = uncomputed, 1 = `entry_pt`, 2 = `chord_hint`, 3 = None.
    chord_hint_state: u8,
    // `anchor_lp_state`: 0 = not run, 1 = Anchor, 2 = ZeroMeasureOrRedundant, 3 = Unknown.
    anchor_lp_state: u8,
    witness_dist: f64,
    witness_t: f64,
    entry_pt: Option<AnchorVec>,
    anchor: Option<AnchorVec>,
    chord_hint: Option<AnchorVec>,
}

impl<'p, 'f, 'raw> LazyFacetAnchor<'p, 'f, 'raw> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn new(
        prob: &'p empqp_core::problem::NormalizedProblem<'raw>,
        theta_c: &'f [f64],
        r_c: f64,
        r_cut: f64,
        is_region: bool,
        facets: &'f FacetBatch,
        row_err_norm: &'f [f64],
        facet_soa: Option<&'f FacetSoA>,
        f_idx: usize,
        has_copies: bool,
        clean_nondegen_facet: bool,
    ) -> Self {
        Self {
            prob,
            theta_c,
            r_c,
            r_cut,
            is_region,
            facets,
            row_err_norm,
            facet_soa,
            f_idx,
            has_copies,
            clean_nondegen_facet,
            entry_state: 0,
            anchor_state: 0,
            chord_hint_state: 0,
            anchor_lp_state: 0,
            witness_dist: 0.0,
            witness_t: 0.0,
            entry_pt: None,
            anchor: None,
            chord_hint: None,
        }
    }

    #[inline]
    fn ensure_witness_pt(&mut self) -> bool {
        if self.entry_state != 0 {
            return self.entry_state == 1;
        }
        self.entry_state = 2;
        let p = self.prob.p_eff;
        if p == 0 {
            return false;
        }
        if let Some(tw) = self.facets.witness(self.f_idx) {
            let a_f = self.facets.normal(self.f_idx);
            let b_f = self.facets.rhs[self.f_idx];
            let dist = b_f - neumaier_dot(a_f, self.theta_c);
            let v_w = neumaier_dot(a_f, tw) - b_f;
            if dist.is_finite() && v_w.is_finite() && dist > 0.0 && v_w > 0.0 {
                let t = dist / (dist + v_w);
                let mut pt = AnchorVec::zeros(p);
                let dst = pt.as_mut_slice();
                for j in 0..p {
                    dst[j] = (1.0 - t) * self.theta_c[j] + t * tw[j];
                }
                self.witness_dist = dist;
                self.witness_t = t;
                self.entry_pt = Some(pt);
                self.entry_state = 1;
                return true;
            }
        }
        false
    }

    /// Exact convexity certification bypass: since `B(theta_c, r_c)` lies strictly inside every
    /// minimal facet and `theta_w` satisfies all other minimal facets `k != f_idx`, the segment
    /// intersection `theta_a = (1 - t) * theta_c + t * theta_w` has slack `>= (1 - t) * r_c`
    /// on every other facet. Explicit box and `a_th_norm` guards certify strict domain interiority.
    #[inline]
    fn try_certify_witness_convexity(&mut self) -> bool {
        if self.prob.k_th_norm > 0 && !self.prob.a_th_norm_is_unit {
            return false;
        }
        if !self.ensure_witness_pt() {
            return false;
        }
        let margin = (2.0 * self.r_cut).min(0.25 * self.r_c).max(1e-10);
        if !(self.r_c > 1e-9
            && self.witness_dist >= 0.5 * self.r_c
            && (1.0 - self.witness_t) * self.r_c >= 1.05 * margin)
        {
            return false;
        }
        let pt = self.entry_pt.as_ref().unwrap().as_slice();
        let p = self.prob.p_eff;
        for &v in pt {
            if !v.is_finite() || v.abs() >= 1.0 - margin {
                return false;
            }
        }
        if self.prob.k_th_norm > 0 {
            let a_f = self.facets.normal(self.f_idx);
            let b_f = self.facets.rhs[self.f_idx];
            for c in 0..self.prob.k_th_norm {
                let row = &self.prob.a_th_norm[c * p..(c + 1) * p];
                if (neumaier_dot(row, a_f) - 1.0).abs() <= 1e-12
                    && (self.prob.b_th_norm[c] - b_f).abs() <= 1e-9
                {
                    continue;
                }
                if neumaier_dot(row, pt) >= self.prob.b_th_norm[c] - margin {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn ensure_vec(&mut self) -> Option<&[f64]> {
        if self.anchor_state == 0 {
            if self.try_certify_witness_convexity() {
                self.anchor_state = 1;
            } else if let Some(v) = compute_facet_anchor_0lp(
                self.prob,
                self.theta_c,
                self.r_c,
                self.r_cut,
                self.facets,
                self.f_idx,
            ) {
                self.anchor = Some(anchor_vec_from_slice(&v));
                self.anchor_state = 2;
            } else {
                self.anchor_state = 3;
            }
        }
        match self.anchor_state {
            1 => self.entry_pt.as_ref().map(AnchorVec::as_slice),
            2 => self.anchor.as_ref().map(AnchorVec::as_slice),
            _ => None,
        }
    }

    #[inline]
    fn try_certify_witness_for_chord(&mut self) -> bool {
        if self.prob.k_th_norm > 0 && !self.prob.a_th_norm_is_unit {
            return false;
        }
        if !self.ensure_witness_pt() {
            return false;
        }
        let min_m = 1e-11_f64;
        if !(self.r_c > 1e-11
            && self.witness_dist > 0.0
            && (1.0 - self.witness_t) * self.r_c >= min_m)
        {
            return false;
        }
        let pt = self.entry_pt.as_ref().unwrap().as_slice();
        let p = self.prob.p_eff;
        for &v in pt {
            if !v.is_finite() || v.abs() >= 1.0 - min_m {
                return false;
            }
        }
        if self.prob.k_th_norm > 0 {
            let a_f = self.facets.normal(self.f_idx);
            let b_f = self.facets.rhs[self.f_idx];
            for c in 0..self.prob.k_th_norm {
                let row = &self.prob.a_th_norm[c * p..(c + 1) * p];
                if (fast_dot_f64(row, a_f) - 1.0).abs() <= 1e-12
                    && (self.prob.b_th_norm[c] - b_f).abs() <= 1e-9
                {
                    continue;
                }
                if fast_dot_f64(row, pt) >= self.prob.b_th_norm[c] - min_m {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn get_hint(&mut self) -> Option<FacetHint<'_>> {
        let normal = self.facets.normal(self.f_idx);
        if self.anchor_state == 1 {
            return self.entry_pt.as_ref().map(|v| FacetHint {
                theta_f: v.as_slice(),
                normal,
            });
        }
        if self.anchor_state == 2 {
            return self.anchor.as_ref().map(|v| FacetHint {
                theta_f: v.as_slice(),
                normal,
            });
        }
        if self.chord_hint_state == 0 {
            if self.try_certify_witness_for_chord() {
                self.chord_hint_state = 1;
            } else {
                let ept = if self.entry_state == 1 {
                    self.entry_pt.as_ref().map(AnchorVec::as_slice)
                } else {
                    None
                };
                if let Some(av) = compute_chord_hint_0lp_fast(
                    self.prob,
                    self.theta_c,
                    self.r_c,
                    self.r_cut,
                    self.facets,
                    self.facet_soa,
                    self.f_idx,
                    ept,
                ) {
                    self.chord_hint = Some(av);
                    self.chord_hint_state = 2;
                } else {
                    self.chord_hint_state = 3;
                }
            }
        }
        match self.chord_hint_state {
            1 => self.entry_pt.as_ref().map(|v| FacetHint {
                theta_f: v.as_slice(),
                normal,
            }),
            2 => self.chord_hint.as_ref().map(|v| FacetHint {
                theta_f: v.as_slice(),
                normal,
            }),
            _ => None,
        }
    }

    #[inline]
    fn materialize_entry(&mut self, spec: LazyEntryHintSpec) -> Option<EntryFacetHint> {
        if self.has_copies {
            return None;
        }
        if self.ensure_witness_pt() {
            let pt = self.entry_pt.as_ref().unwrap();
            return Some(EntryFacetHint {
                kind: spec.kind,
                exact_1bit_flip: spec.allow_exact_1bit
                    && self.clean_nondegen_facet
                    && pt.len() >= 2,
                anchor: pt.clone(),
            });
        }
        if self.entry_state == 2 {
            self.entry_state = 3;
            let p = self.prob.p_eff;
            if p >= 1 {
                let a_f = self.facets.normal(self.f_idx);
                let b_f = self.facets.rhs[self.f_idx];
                let dist = b_f - neumaier_dot(a_f, self.theta_c);
                if dist.is_finite() && dist >= 0.0 {
                    let mut pt = AnchorVec::zeros(p);
                    let dst = pt.as_mut_slice();
                    for j in 0..p {
                        dst[j] = fmadd(dist, a_f[j], self.theta_c[j]);
                    }
                    self.entry_pt = Some(pt);
                }
            }
        }
        Some(EntryFacetHint {
            kind: spec.kind,
            exact_1bit_flip: false,
            anchor: self.entry_pt.clone().unwrap_or_else(AnchorVec::new),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn ensure_facet_theta_f<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    lazy_anchor: &mut LazyFacetAnchor<'_, '_, 'raw>,
    theta_f: &mut Option<Vec<f64>>,
    cover_0lp_tried: &mut bool,
    allow_lp: bool,
) -> Result<(), SolveStatus> {
    if theta_f.is_none() {
        if let Some(a) = lazy_anchor.ensure_vec() {
            *theta_f = Some(a.to_vec());
        } else if !*cover_0lp_tried {
            *cover_0lp_tried = true;
            *theta_f = compute_facet_cover_point_0lp(
                lazy_anchor.prob,
                lazy_anchor.theta_c,
                lazy_anchor.r_c,
                lazy_anchor.r_cut,
                lazy_anchor.facets,
                lazy_anchor.f_idx,
            );
        }
    }
    if allow_lp && theta_f.is_none() && lazy_anchor.anchor_lp_state == 0 {
        let ps = backend.params();
        let sc = backend.scratch();
        sc.diag.facet_anchor_lp_fallbacks += 1;
        match solve_facet_chebyshev_anchor_lp_certified(
            ps.prob,
            lazy_anchor.facets,
            lazy_anchor.f_idx,
            Some(lazy_anchor.row_err_norm),
            lazy_anchor.is_region,
            lazy_anchor.r_c,
            lazy_anchor.r_cut,
            ps.deadline,
            &mut sc.kkt_ws.rescue,
        )? {
            FacetAnchorOutcome::Anchor(pt) => {
                lazy_anchor.anchor_lp_state = 1;
                *theta_f = Some(pt);
            }
            FacetAnchorOutcome::ZeroMeasureOrRedundant => {
                lazy_anchor.anchor_lp_state = 2;
            }
            FacetAnchorOutcome::Unknown => {
                lazy_anchor.anchor_lp_state = 3;
            }
        }
    }
    Ok(())
}

/// Stack-backed `RowKind` list for per-facet coincident kinds (zero heap alloc for `<= 8` kinds).
enum SmallRowKinds {
    Inline { buf: [RowKind; 8], len: u8 },
    Heap(Vec<RowKind>),
}

impl SmallRowKinds {
    #[inline(always)]
    fn new() -> Self {
        Self::Inline {
            buf: [RowKind::Dual(0); 8],
            len: 0,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[RowKind] {
        match self {
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline(always)]
    fn contains(&self, k: &RowKind) -> bool {
        self.as_slice().contains(k)
    }

    #[inline]
    fn push(&mut self, k: RowKind) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                if n < 8 {
                    buf[n] = k;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&buf[..8]);
                    v.push(k);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(k),
        }
    }
}

/// 8-byte `Copy` descriptor for lazily materializing an `EntryFacetHint` only when actually needed.
#[derive(Copy, Clone, Debug)]
struct LazyEntryHintSpec {
    kind: RowKind,
    allow_exact_1bit: bool,
}

#[inline]
pub(crate) fn canonicalize_cand(
    sym: Option<&crate::symmetry::SymmetryGroup>,
    raw_c: ActiveSetKey,
) -> (ActiveSetKey, usize) {
    if let Some(s) = sym {
        if s.is_canonical(&raw_c) {
            (raw_c, 0)
        } else {
            s.canonicalize_with_elem(&raw_c)
        }
    } else {
        (raw_c, 0)
    }
}

#[inline(always)]
fn map_entry_hint_sym(
    eh: EntryFacetHint,
    sym: Option<&crate::symmetry::SymmetryGroup>,
    sym_elem_idx: usize,
    p_eff: usize,
) -> Option<EntryFacetHint> {
    if sym_elem_idx == 0 {
        return Some(eh);
    }
    if let Some(s) = sym {
        map_entry_hint_sym_cold(eh, s, sym_elem_idx, p_eff)
    } else {
        Some(eh)
    }
}

#[cold]
#[inline(never)]
fn map_entry_hint_sym_cold(
    eh: EntryFacetHint,
    sym: &crate::symmetry::SymmetryGroup,
    sym_elem_idx: usize,
    p_eff: usize,
) -> Option<EntryFacetHint> {
    let g = &sym.elements[sym_elem_idx];
    let mapped_kind = match eh.kind {
        RowKind::Dual(i) => Some(RowKind::Dual(g.perm_m[i as usize] as u32)),
        RowKind::Inactive(i) => Some(RowKind::Inactive(g.perm_m[i as usize] as u32)),
        _ => None,
    };
    mapped_kind.map(|kind| {
        let plen = eh.anchor.len();
        let rot_anchor = if plen > 0 && plen == p_eff {
            let mut out = AnchorVec::zeros(plen);
            g.apply_theta(eh.anchor.as_slice(), out.as_mut_slice());
            out
        } else {
            AnchorVec::new()
        };
        let out_p = rot_anchor.len();
        EntryFacetHint {
            kind,
            anchor: rot_anchor,
            exact_1bit_flip: eh.exact_1bit_flip && out_p >= 2,
        }
    })
}

/// Evaluate a candidate `key` (or look up in `visited`), recording its state, enqueueing a slim
/// `StackEntry` if newly discovered & expandable, and optionally checking outward coverage of `theta_f`.
pub(crate) fn classify_candidate_with_cover<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    key: ActiveSetKey,
    facet_hint: Option<FacetHint<'_>>,
    facet_cover_query: Option<(&[f64], &[f64])>,
    mut entry_facet_hint: Option<EntryFacetHint>,
) -> Result<(CellState, bool), SolveStatus> {
    let owned_ref = entry_facet_hint.is_some().then_some(&mut entry_facet_hint);
    let (st, cov, _) = classify_candidate_ext(
        backend,
        key,
        facet_hint,
        None,
        facet_cover_query,
        false,
        None,
        owned_ref,
        false,
    )?;
    Ok((st, cov))
}

pub(crate) fn classify_candidate_with_cover_rcut<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    key: ActiveSetKey,
    facet_hint: Option<FacetHint<'_>>,
    facet_cover_query: Option<(&[f64], &[f64])>,
    mut entry_facet_hint: Option<EntryFacetHint>,
) -> Result<(CellState, bool, bool), SolveStatus> {
    let owned_ref = entry_facet_hint.is_some().then_some(&mut entry_facet_hint);
    let (st, cov, rcut) = classify_candidate_ext(
        backend,
        key,
        facet_hint,
        None,
        facet_cover_query,
        facet_cover_query.is_some(),
        None,
        owned_ref,
        false,
    )?;
    if backend.params().is_psd_or_lp
        && facet_cover_query.is_some()
        && !(st == CellState::Region && cov)
    {
        let extra_keys = {
            let params = backend.params();
            let orig_to_ineq = backend.orig_to_ineq().to_vec();
            let sc = backend.scratch();
            extract_canonical_psd_keys_from_online(
                params.prob,
                &orig_to_ineq,
                sc.online_ws,
                sc.kkt_ws,
                None,
            )
        };
        for ck in extra_keys {
            let (st2, cov2, rcut2) = classify_candidate_ext(
                backend,
                ck,
                None,
                None,
                facet_cover_query,
                true,
                None,
                None,
                false,
            )?;
            if st2 == CellState::Region && cov2 {
                return Ok((st2, cov2, rcut2));
            }
        }
    }
    Ok((st, cov, rcut))
}

#[inline(always)]
pub(crate) fn with_mapped_sym_theta_pair<R>(
    tf: &[f64],
    nrm: &[f64],
    sym: Option<&crate::symmetry::SymmetryGroup>,
    sym_elem_idx: usize,
    f: impl FnOnce(&[f64], &[f64]) -> R,
) -> R {
    if sym_elem_idx == 0 {
        return f(tf, nrm);
    }
    if let Some(s) = sym {
        with_mapped_sym_theta_pair_cold(tf, nrm, s, sym_elem_idx, f)
    } else {
        f(tf, nrm)
    }
}

#[cold]
#[inline(never)]
fn with_mapped_sym_theta_pair_cold<R>(
    tf: &[f64],
    nrm: &[f64],
    s: &crate::symmetry::SymmetryGroup,
    sym_elem_idx: usize,
    f: impl FnOnce(&[f64], &[f64]) -> R,
) -> R {
    let g = &s.elements[sym_elem_idx];
    let p = tf.len();
    if p != g.perm_th.len() || nrm.len() != p {
        return f(tf, nrm);
    }
    if p <= 32 {
        let mut tf_buf = [0.0f64; 32];
        let mut nrm_buf = [0.0f64; 32];
        g.apply_theta(tf, &mut tf_buf[..p]);
        g.apply_theta(nrm, &mut nrm_buf[..p]);
        f(&tf_buf[..p], &nrm_buf[..p])
    } else {
        let mut tf_vec = vec![0.0f64; p];
        let mut nrm_vec = vec![0.0f64; p];
        g.apply_theta(tf, &mut tf_vec);
        g.apply_theta(nrm, &mut nrm_vec);
        f(&tf_vec, &nrm_vec)
    }
}

/// Direct single-candidate cover/r_cut classification without re-invoking online PSD key extraction.
pub(crate) fn classify_candidate_cover_rcut_direct<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    key: ActiveSetKey,
    facet_cover_query: Option<(&[f64], &[f64])>,
) -> Result<(CellState, bool, bool), SolveStatus> {
    classify_candidate_ext(
        backend,
        key,
        None,
        None,
        facet_cover_query,
        facet_cover_query.is_some(),
        None,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn classify_candidate_ext<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    key: ActiveSetKey,
    facet_hint: Option<FacetHint<'_>>,
    lazy_anchor: Option<&mut LazyFacetAnchor<'_, '_, 'raw>>,
    facet_cover_query: Option<(&[f64], &[f64])>,
    want_rcut_probe: bool,
    entry_hint_spec: Option<LazyEntryHintSpec>,
    owned_entry_hint: Option<&mut Option<EntryFacetHint>>,
    known_unvisited_1t: bool,
) -> Result<(CellState, bool, bool), SolveStatus> {
    classify_candidate_ext_hops(
        backend,
        key,
        facet_hint,
        lazy_anchor,
        facet_cover_query,
        want_rcut_probe,
        entry_hint_spec,
        owned_entry_hint,
        known_unvisited_1t,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn classify_candidate_ext_hops<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    key: ActiveSetKey,
    facet_hint: Option<FacetHint<'_>>,
    mut lazy_anchor: Option<&mut LazyFacetAnchor<'_, '_, 'raw>>,
    facet_cover_query: Option<(&[f64], &[f64])>,
    want_rcut_probe: bool,
    entry_hint_spec: Option<LazyEntryHintSpec>,
    owned_entry_hint: Option<&mut Option<EntryFacetHint>>,
    known_unvisited_1t: bool,
    psd_redirect_hops: u8,
) -> Result<(CellState, bool, bool), SolveStatus> {
    if backend.is_stop_requested() {
        return Err(SolveStatus::TimeLimitReached);
    }

    let params = backend.params();

    // Monotonic permanent dead-node pruning BEFORE `canonicalize_cand`, hashing, or `Visited` claim:
    // writes 0 bytes to `Visited` and acquires 0 shard locks on `k > n_red`, certified LICQ
    // supersets, and Farkas-infeasible clauses. Periodic limit check every 64 prunes preserves
    // tight timeout discipline.
    if key.len() > params.prob.n_red {
        let ticks = {
            let sc = backend.scratch();
            sc.diag.n_licq += 1;
            sc.kkt_ws.cache.pre_prune_ticks = sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
            sc.kkt_ws.cache.pre_prune_ticks
        };
        if (ticks & 63) == 0 {
            backend.check_periodic_limits()?;
        }
        return Ok((CellState::Licq, false, false));
    }

    let (canon_key, sym_elem_idx) = canonicalize_cand(params.sym, key);
    let h = hash_active_set_key(&canon_key);

    // Zero-write LICQ & Farkas-clause pruning on `Visited` miss (0 scans on revisits!):
    // - On `Small64` (`m <= 64`, 10 B/slot) below high memory pressure, write-through preserves
    //   Stage-1 `s1_all_done` 30 ns short-circuiting.
    // - Zero-write `PrunedClause` is gated dynamically on `backend.is_high_mem_pressure()` so
    //   runs with ample headroom (including generous `--max-mem`) write `CellState::Infeas` into
    //   `SharedVisited` once (preventing post-hub-saturation cross-worker clause divergence and
    //   redundant LP/QR solves), while tight-RAM runs dynamically engage zero-write pruning.
    // - Never intercepts `facet_cover_query` degenerate cover queries.
    let high_mem_pressure = backend.is_high_mem_pressure();
    let skip_write_licq = !params.is_psd_or_lp && (params.prob.m_ineq > 64 || high_mem_pressure);
    let pre_claim_clause = !params.is_psd_or_lp && facet_cover_query.is_none() && high_mem_pressure;

    if !known_unvisited_1t {
        match backend.visited_claim_unless_licq(&canon_key, h, skip_write_licq, pre_claim_clause)? {
            ClaimOutcome::Existing(ve) => {
                let existing_st = ve.state();
                let (cov, cov_rcut) = if matches!(existing_st, CellState::Region | CellState::Thin)
                {
                    facet_cover_query.map_or((false, false), |(tf, nrm)| {
                        with_mapped_sym_theta_pair(
                            tf,
                            nrm,
                            params.sym,
                            sym_elem_idx,
                            |tf_q, nrm_q| {
                                verify_key_covers_facet_ext(
                                    backend,
                                    &canon_key,
                                    existing_st,
                                    tf_q,
                                    nrm_q,
                                    want_rcut_probe,
                                )
                            },
                        )
                    })
                } else {
                    (false, false)
                };
                return Ok((existing_st, cov, cov_rcut));
            }
            ClaimOutcome::PrunedLicq => {
                let ticks = {
                    let sc = backend.scratch();
                    sc.prof.inc_counter(PruneCounter::LicqCircuit);
                    sc.diag.n_licq += 1;
                    sc.kkt_ws.cache.pre_prune_ticks =
                        sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
                    sc.kkt_ws.cache.pre_prune_ticks
                };
                if (ticks & 63) == 0 {
                    backend.check_periodic_limits()?;
                }
                return Ok((CellState::Licq, false, false));
            }
            ClaimOutcome::PrunedClause => {
                let ticks = {
                    let sc = backend.scratch();
                    sc.prof.inc_counter(PruneCounter::FarkasClausePrune);
                    sc.kkt_ws.cache.pre_prune_ticks =
                        sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
                    sc.kkt_ws.cache.pre_prune_ticks
                };
                if (ticks & 63) == 0 {
                    backend.check_periodic_limits()?;
                }
                return Ok((CellState::Infeas, false, false));
            }
            ClaimOutcome::Claimed => {}
        }
    } else {
        debug_assert!(backend.visited_is_local_small64() && params.sym.is_none());
        debug_assert!(backend.visited_get_raw(&canon_key, h).is_none());
        if skip_write_licq && !canon_key.is_empty() {
            let licq_hit = {
                let sc = backend.scratch();
                if sc.kkt_ws.cache.is_licq_superset(&canon_key) {
                    sc.prof.inc_counter(PruneCounter::LicqCircuit);
                    sc.diag.n_licq += 1;
                    sc.kkt_ws.cache.pre_prune_ticks =
                        sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
                    Some(sc.kkt_ws.cache.pre_prune_ticks)
                } else {
                    None
                }
            };
            if let Some(ticks) = licq_hit {
                if (ticks & 63) == 0 {
                    backend.check_periodic_limits()?;
                }
                return Ok((CellState::Licq, false, false));
            }
        }
        if pre_claim_clause {
            let clause_hit = {
                let sc = backend.scratch();
                if sc.kkt_ws.cache.clause_cache.is_cand_infeasible(&canon_key) {
                    sc.prof.inc_counter(PruneCounter::FarkasClausePrune);
                    sc.kkt_ws.cache.pre_prune_ticks =
                        sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
                    Some(sc.kkt_ws.cache.pre_prune_ticks)
                } else {
                    None
                }
            };
            if let Some(ticks) = clause_hit {
                if (ticks & 63) == 0 {
                    backend.check_periodic_limits()?;
                }
                return Ok((CellState::Infeas, false, false));
            }
        }
    }

    let n_checked = {
        let sc = backend.scratch();
        sc.diag.n_candidates_checked += 1;
        sc.diag.n_candidates_checked
    };
    let lim_mask = if params.prob.p_eff >= 9 { 7 } else { 31 };
    if (n_checked & lim_mask) == 0 {
        if let Err(st) = backend.check_periodic_limits() {
            backend.visited_finish(canon_key, h, CellState::Infeas);
            return Err(st);
        }
    }
    if params.is_psd_or_lp && params.deadline.is_some_and(|dl| Instant::now() >= dl) {
        backend.visited_finish(canon_key, h, CellState::Infeas);
        return Err(SolveStatus::TimeLimitReached);
    }
    if !params.is_psd_or_lp {
        let clause_pruned = {
            let sc = backend.scratch();
            if pre_claim_clause {
                let prev_synced = sc.kkt_ws.cache.synced_clauses_len;
                if sc.kkt_ws.cache.shared_clauses.is_some() {
                    sc.kkt_ws.sync_from_shared_clauses();
                }
                if sc.kkt_ws.cache.synced_clauses_len != prev_synced
                    && sc.kkt_ws.cache.clause_cache.is_cand_infeasible(&canon_key)
                {
                    sc.prof.inc_counter(PruneCounter::FarkasClausePrune);
                    true
                } else {
                    false
                }
            } else if sc.kkt_ws.cache.clause_cache.len() > 0
                || sc.kkt_ws.cache.shared_clauses.is_some()
            {
                sc.kkt_ws.sync_from_shared_clauses();
                if sc.kkt_ws.cache.clause_cache.is_cand_infeasible(&canon_key) {
                    sc.prof.inc_counter(PruneCounter::FarkasClausePrune);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if clause_pruned {
            backend.visited_finish(canon_key, h, CellState::Infeas);
            return Ok((CellState::Infeas, false, false));
        }
    }

    let eval_res = if params.is_psd_or_lp {
        let sc = backend.scratch();
        CandidateEval::Full(evaluate_psd_active_set(
            params.prob,
            &canon_key,
            params.r_cut,
            sc.kkt_ws,
            sc.prof,
        ))
    } else if let Some(h_in) =
        facet_hint.or_else(|| lazy_anchor.as_deref_mut().and_then(|la| la.get_hint()))
    {
        with_mapped_sym_theta_pair(
            h_in.theta_f,
            h_in.normal,
            params.sym,
            sym_elem_idx,
            |tf_q, nrm_q| {
                let sc = backend.scratch();
                evaluate_candidate(
                    params.prob,
                    &canon_key,
                    params.r_cut,
                    Some(FacetHint {
                        theta_f: tf_q,
                        normal: nrm_q,
                    }),
                    sc.kkt_ws,
                    sc.prof,
                )
            },
        )
    } else {
        let sc = backend.scratch();
        evaluate_candidate(
            params.prob,
            &canon_key,
            params.r_cut,
            None,
            sc.kkt_ws,
            sc.prof,
        )
    };

    let mut push_entry: Option<PendingEntry> = None;
    let mut covers_tf = false;
    let mut covers_rcut = false;
    let state = match eval_res {
        CandidateEval::StructuralLicq => {
            backend.scratch().diag.n_licq += 1;
            CellState::Licq
        }
        CandidateEval::Fast {
            state,
            entry,
            max_kkt_residual,
        } => {
            {
                let sc = backend.scratch();
                if max_kkt_residual > sc.diag.max_kkt_residual {
                    sc.diag.max_kkt_residual = max_kkt_residual;
                }
                if state == CellState::ZeroOrSubEps {
                    sc.diag.n_zero_vol_skipped += 1;
                }
            }
            if matches!(state, CellState::Region | CellState::Thin) {
                if let Some((tf, nrm)) = facet_cover_query {
                    (covers_tf, covers_rcut) = with_mapped_sym_theta_pair(
                        tf,
                        nrm,
                        params.sym,
                        sym_elem_idx,
                        |tf_q, nrm_q| {
                            verify_key_covers_facet_ext(
                                backend,
                                &canon_key,
                                state,
                                tf_q,
                                nrm_q,
                                want_rcut_probe,
                            )
                        },
                    );
                }
            }
            if state.is_expandable() {
                push_entry = entry;
            }
            state
        }
        CandidateEval::Full(KktEvalResult::StructuralLicq) => {
            backend.scratch().diag.n_licq += 1;
            CellState::Licq
        }
        CandidateEval::Full(KktEvalResult::NumericalError(reason)) => {
            backend.visited_finish(canon_key, h, CellState::Infeas);
            if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            return Err(SolveStatus::NumericalError { reason });
        }
        CandidateEval::Full(KktEvalResult::Evaluated {
            sys,
            cheb,
            max_kkt_residual,
        }) => {
            {
                let sc = backend.scratch();
                if sys.used_qr_protection {
                    sc.diag.n_qr_protected += 1;
                }
                if sys.used_eft_ir {
                    sc.diag.n_eft_ir_calls += 1;
                }
                if max_kkt_residual > sc.diag.max_kkt_residual {
                    sc.diag.max_kkt_residual = max_kkt_residual;
                }
            }
            let st = classify_cheb_result(&cheb, params.r_cut);
            if matches!(st, CellState::Region | CellState::Thin) {
                if let Some((tf, nrm)) = facet_cover_query {
                    (covers_tf, covers_rcut) = with_mapped_sym_theta_pair(
                        tf,
                        nrm,
                        params.sym,
                        sym_elem_idx,
                        |tf_q, nrm_q| {
                            eval_sys_cover_pair(
                                &sys,
                                st,
                                tf_q,
                                nrm_q,
                                params.r_cut,
                                want_rcut_probe,
                            )
                        },
                    );
                }
            }
            if st == CellState::ZeroOrSubEps {
                let sc = backend.scratch();
                sc.diag.n_zero_vol_skipped += 1;
                sc.kkt_ws.recycle_sys(sys);
            } else if st.is_expandable() {
                let used_mgs = sys.is_mgs_qr();
                let used_t2 = sys.used_qr_protection || sys.used_eft_ir;
                let used_ns = sys.used_nullspace;
                let used_eft = sys.used_eft_ir;
                let ambig_kept = sys.ambiguous_radius_kept;
                let can_cache_sys = sys.q_rows > 0;
                let cached_sys = if can_cache_sys {
                    Some(backend.scratch().kkt_ws.box_sys(sys))
                } else {
                    backend.scratch().kkt_ws.recycle_sys(sys);
                    None
                };
                let is_rad_lb = cheb.r_lower_64 < params.r_cut
                    || !cheb.r_upper_64.is_finite()
                    || (cheb.r_upper_64 - cheb.radius) > 5e-7 * (1.0 + cheb.radius.abs());
                push_entry = Some(
                    PendingEntry::new(
                        canon_key.clone(),
                        cheb.center,
                        cheb.radius,
                        cheb.r_lower_64,
                        is_rad_lb,
                        used_mgs,
                        used_t2,
                        used_ns,
                        used_eft,
                        st == CellState::Thin,
                        max_kkt_residual,
                        cached_sys,
                        None,
                        params.r_cut,
                    )
                    .with_ambiguous_radius_kept(ambig_kept),
                );
            } else {
                backend.scratch().kkt_ws.recycle_sys(sys);
            }
            st
        }
    };

    backend.visited_finish(canon_key.clone(), h, state);
    if params.is_psd_or_lp && state == CellState::Infeas && psd_redirect_hops < 2 {
        if let Some(b_star) = take_psd_canon_redirect() {
            if b_star != canon_key {
                return classify_candidate_ext_hops(
                    backend,
                    b_star,
                    None,
                    lazy_anchor,
                    facet_cover_query,
                    want_rcut_probe,
                    entry_hint_spec,
                    owned_entry_hint,
                    false,
                    psd_redirect_hops + 1,
                );
            }
        }
    }
    if let Some(entry) = push_entry {
        let mapped_entry_hint = if let (Some(la), Some(spec)) = (lazy_anchor, entry_hint_spec) {
            la.materialize_entry(spec)
                .and_then(|eh| map_entry_hint_sym(eh, params.sym, sym_elem_idx, params.prob.p_eff))
        } else if let Some(eh) = owned_entry_hint.and_then(Option::take) {
            map_entry_hint_sym(eh, params.sym, sym_elem_idx, params.prob.p_eff)
        } else {
            None
        };
        backend.enqueue_child(entry, mapped_entry_hint);
    }
    Ok((state, covers_tf, covers_rcut))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn check_drops_cover_facet_cold<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    add_c: usize,
    drops: &SmallDrops,
    lazy_anchor: &mut LazyFacetAnchor<'_, '_, 'raw>,
    theta_f: &mut Option<Vec<f64>>,
    cover_0lp_tried: &mut bool,
    facet_normal: &[f64],
) -> Result<bool, SolveStatus> {
    ensure_facet_theta_f(backend, lazy_anchor, theta_f, cover_0lp_tried, false)?;
    let Some(tf) = theta_f.as_deref() else {
        return Ok(false);
    };
    let sym = backend.params().sym;
    for i in 0..drops.len() {
        if backend.is_stop_requested() {
            return Err(SolveStatus::TimeLimitReached);
        }
        let d = drops.get(i);
        let rk = cur_key.with_removed(d).with_inserted(add_c);
        let (ck, gi) = canonicalize_cand(sym, rk);
        let h = hash_active_set_key(&ck);
        if backend
            .visited_get_raw(&ck, h)
            .is_some_and(|e| e.state() == CellState::Region)
        {
            let cov = with_mapped_sym_theta_pair(tf, facet_normal, sym, gi, |tf_m, nr_m| {
                verify_key_covers_facet_ext(backend, &ck, CellState::Region, tf_m, nr_m, false).0
            });
            if cov {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ExchangeSummary {
    matched_covering_region: bool,
    matched_rcut_region: bool,
    farkas_infeasible: bool,
    all_clean_infeas: bool,
}

/// Look up a certified minimal LICQ circuit `C` contained in `cur_key ∪ {add_c}` (in `cur_key`'s
/// unpermuted inequality coordinates) with `add_c ∈ C` and `C \ {add_c} ⊆ cur_key`.
///
/// Circuit-Directed Drop Theorem: if `C ⊆ cur_key ∪ {add_c}` is linearly dependent with `add_c ∈ C`,
/// then for any `d ∈ cur_key \ C`, `(cur_key \ {d}) ∪ {add_c}` still contains `C` and is therefore
/// unconditionally `StructuralLicq`. Fails closed (`None`) on any validation/symmetry mismatch.
pub(crate) fn find_circuit_for_add_key(
    prob: &NormalizedProblem<'_>,
    sym: Option<&crate::symmetry::SymmetryGroup>,
    ws: &mut KktWorkspace,
    cur_key: &ActiveSetKey,
    add_c: usize,
) -> Option<CompactCircuit> {
    if prob.m_ineq == 0 || prob.m_ineq > MAX_COMPACT_LICQ_M || add_c >= prob.m_ineq {
        return None;
    }
    ws.sync_from_shared_licq();
    let cc = if sym.is_none() {
        let cc_raw = match cur_key {
            ActiveSetKey::Dyn(cur_ws) => {
                let n_w = cur_ws.len();
                let mut stack_w = [0u64; 32];
                let mut heap_w = Vec::new();
                let words: &mut [u64] = if n_w <= 32 {
                    stack_w[..n_w].copy_from_slice(cur_ws);
                    &mut stack_w[..n_w]
                } else {
                    heap_w.extend_from_slice(cur_ws);
                    &mut heap_w[..]
                };
                words[add_c >> 6] |= 1u64 << (add_c & 63);
                ws.cache.find_matching_licq_compact_words(words)?
            }
            _ => {
                let add_key = cur_key.with_inserted(add_c);
                ws.cache.find_matching_licq_circuit(&add_key)?
            }
        };
        if !cc_raw.is_valid_for(prob.m_ineq) {
            return None;
        }
        cc_raw
    } else {
        let add_key = cur_key.with_inserted(add_c);
        let (canon_add, sym_elem_idx) = canonicalize_cand(sym, add_key.clone());
        let cc_canon = ws.cache.find_matching_licq_circuit(&canon_add)?;
        if !cc_canon.is_valid_for(prob.m_ineq) {
            return None;
        }
        if sym_elem_idx == 0 {
            cc_canon
        } else {
            let g = sym?.elements.get(sym_elem_idx)?;
            let c_len = cc_canon.len as usize;
            let mut mapped = [0usize; MAX_LICQ_CIRCUIT_BITS];
            let mut stack_idx = [0usize; 64];
            let mut heap_idx: Vec<usize> = Vec::new();
            let add_indices: &[usize] = if add_key.len() <= 64 {
                let mut n = 0usize;
                for idx in add_key.iter_bits() {
                    stack_idx[n] = idx;
                    n += 1;
                }
                &stack_idx[..n]
            } else {
                add_key.write_usize_indices(&mut heap_idx);
                &heap_idx[..]
            };
            for t in 0..c_len {
                let target = cc_canon.idx[t] as usize;
                let mut found = None;
                for &orig_idx in add_indices {
                    if orig_idx < g.perm_m.len() && g.perm_m[orig_idx] == target {
                        found = Some(orig_idx);
                        break;
                    }
                }
                mapped[t] = found?;
            }
            CompactCircuit::from_indices(prob.m_ineq, &mapped[..c_len])?
        }
    };
    if !cc.is_valid_for(prob.m_ineq) || !cc.contains(add_c) {
        return None;
    }
    let c_len = cc.len as usize;
    for t in 0..c_len {
        let idx = cc.idx[t] as usize;
        if idx != add_c && !cur_key.contains(idx) {
            return None;
        }
    }
    Some(cc)
}

/// Equality-constraint quality guard required before applying reduced-space `collinear_cliques`
/// shortcuts (ensures equality elimination has full row rank and negligible Farkas drift `<= 1e-13`).
#[inline]
pub(crate) fn collinear_eq_ok(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
) -> bool {
    prob.raw.n_eq == 0
        || (prob.raw.n_eq == prob.rank_eq
            && pre.eq.as_ref().is_some_and(|eq| {
                eq.valid && eq.eq_farkas_drift.is_finite() && eq.eq_farkas_drift <= 1e-13
            }))
}

/// Find an active collinear partner `(partner, sgn)` of inactive constraint `c` in `cur_key`.
/// For strictly convex QPs with certified equality quality (`eq_ok`), checks the full exact dyadic
/// `prob.collinear_cliques[c]`; falls back to `prob.mutex_partner[c]` otherwise.
#[inline]
fn find_active_collinear_partner(
    prob: &NormalizedProblem<'_>,
    is_psd_or_lp: bool,
    eq_ok: bool,
    cur_key: &ActiveSetKey,
    c: usize,
) -> Option<(usize, i8)> {
    if !is_psd_or_lp && eq_ok && c < prob.collinear_cliques.len() {
        for &(p_idx, sgn) in &prob.collinear_cliques[c] {
            if cur_key.contains(p_idx) {
                return Some((p_idx, sgn));
            }
        }
    }
    if eq_ok && c < prob.mutex_partner.len() {
        if let Some(partner) = prob.mutex_partner[c] {
            if cur_key.contains(partner) {
                return Some((partner, -1));
            }
        }
    }
    None
}

#[inline]
fn screen_inactive_drops_stage2<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    sys: &KktSystem,
    cur_key: &ActiveSetKey,
    add_c: usize,
    drops: &mut SmallDrops,
    cached_v: &mut SmallV,
) -> (Option<ExchangeSummary>, bool) {
    drops.clear();
    cached_v.len = 0;
    cached_v.valid = false;
    if backend.params().is_psd_or_lp {
        let params = backend.params();
        let pre_arc = std::sync::Arc::clone(&backend.scratch().kkt_ws.pre);
        match screen_psd_inactive_drops(params.prob, &pre_arc, cur_key, sys, add_c, drops) {
            PsdDropScreen::FarkasOuterBoundary => {
                backend
                    .scratch()
                    .prof
                    .inc_counter(PruneCounter::SparseFarkasPruned);
                return (
                    Some(ExchangeSummary {
                        matched_covering_region: false,
                        matched_rcut_region: false,
                        farkas_infeasible: true,
                        all_clean_infeas: true,
                    }),
                    false,
                );
            }
            PsdDropScreen::Screened { pruned } => {
                if pruned > 0 {
                    backend
                        .scratch()
                        .prof
                        .add_counter(PruneCounter::PrimalSignPruned, pruned as u64);
                }
                return (None, pruned > 0);
            }
            PsdDropScreen::Unscreened => {
                drops.fill_from_key(cur_key);
                return (None, false);
            }
        }
    }
    let screen_code = if sys.used_qr_protection {
        InactiveAddScreenCode::None
    } else {
        backend.screen_inactive_add_into(cur_key, add_c, drops, Some(cached_v))
    };
    match screen_code {
        InactiveAddScreenCode::FarkasPrimalInfeasible => {
            backend
                .scratch()
                .prof
                .inc_counter(PruneCounter::SparseFarkasPruned);
            return (
                Some(ExchangeSummary {
                    matched_covering_region: false,
                    matched_rcut_region: false,
                    farkas_infeasible: true,
                    all_clean_infeas: true,
                }),
                false,
            );
        }
        InactiveAddScreenCode::KeepDrops { pruned } => {
            backend
                .scratch()
                .prof
                .add_counter(PruneCounter::PrimalSignPruned, pruned as u64);
        }
        InactiveAddScreenCode::None => drops.fill_from_key(cur_key),
    }
    (None, false)
}

/// Evaluate 1-exchange candidates `(cur_key \ {d}) U {add_c}`:
/// - On `clean_nondegen_facet`: 2-stage zero-double-probe `visited` fast path over `SmallDrops`,
///   traversing ALL surviving `screen_inactive_add` `drops` (no early break so split facets
///   enqueue every adjacent region!) with **0 `anchor_lp` and 0 `ray_rescue`** whenever
///   `region_hits >= 1 && !saw_degen_collapse`!
/// - On degenerate/copy facets: uses outward `theta_f` micro-step coverage check.
#[allow(clippy::too_many_arguments)]
fn try_inactive_exchanges_generic<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    sys: &KktSystem,
    theta_c: &[f64],
    add_c: usize,
    lazy_anchor: &mut LazyFacetAnchor<'_, '_, 'raw>,
    facets: &FacetBatch,
    f_idx: usize,
    theta_f: &mut Option<Vec<f64>>,
    cover_0lp_tried: &mut bool,
    facet_normal: &[f64],
    clean_nondegen_facet: bool,
    has_copies: bool,
    anchor_d0_ok: bool,
    st_add_is_clean_infeas: bool,
    st_add_is_licq: bool,
    entry_hint_spec: LazyEntryHintSpec,
    drops: &mut SmallDrops,
    cached_v: &mut SmallV,
    dyn_probe_buf: &mut Vec<u64>,
) -> Result<ExchangeSummary, SolveStatus> {
    if clean_nondegen_facet {
        let params = backend.params();
        let prob = params.prob;
        let sym = params.sym;

        // O(clique) exact dyadic collinearity shortcut (2 ns, 0 flops) BEFORE any hash probes or screening:
        // `sgn == -1` certifies Farkas primal infeasibility; `sgn == +1` leaves `[p_idx]` as sole non-LICQ drop.
        let eq_ok = collinear_eq_ok(prob, &backend.scratch().kkt_ws.pre);
        if !params.is_psd_or_lp && eq_ok && add_c < prob.collinear_cliques.len() {
            for &(p_idx, sgn) in &prob.collinear_cliques[add_c] {
                if cur_key.contains(p_idx) {
                    if sgn == -1 {
                        if !sys.used_qr_protection
                            && (prob.rank_eq == 0 || prob.max_rhs_ratio <= 1e8)
                        {
                            backend
                                .scratch()
                                .prof
                                .inc_counter(PruneCounter::SparseFarkasPruned);
                            return Ok(ExchangeSummary {
                                matched_covering_region: false,
                                matched_rcut_region: false,
                                farkas_infeasible: true,
                                all_clean_infeas: true,
                            });
                        }
                        return Ok(ExchangeSummary {
                            matched_covering_region: false,
                            matched_rcut_region: false,
                            farkas_infeasible: false,
                            all_clean_infeas: false,
                        });
                    }
                    let k_cur = cur_key.len();
                    if k_cur > 1 {
                        backend
                            .scratch()
                            .prof
                            .add_counter(PruneCounter::PrimalSignPruned, (k_cur - 1) as u64);
                    }
                    let cand = cur_key.with_removed(p_idx).with_inserted(add_c);
                    let (st, _, _) = classify_candidate_ext(
                        backend,
                        cand,
                        None,
                        Some(lazy_anchor),
                        None,
                        false,
                        Some(entry_hint_spec),
                        None,
                        false,
                    )?;
                    return Ok(ExchangeSummary {
                        matched_covering_region: st.is_expandable(),
                        matched_rcut_region: false,
                        farkas_infeasible: false,
                        all_clean_infeas: matches!(st, CellState::Infeas | CellState::Licq),
                    });
                }
            }
        }

        let mut cached_raw = [0xFFu8; 64];
        let is_local_s64 = backend.visited_is_local_small64();
        let use_prefetched_s1 = st_add_is_clean_infeas
            && sym.is_none()
            && is_local_s64
            && cur_key.len() <= 8
            && add_c < 64
            && matches!(cur_key, ActiveSetKey::U64(_));

        // Stage 1 (Hybrid Prefetched Probe-Before-Screen): gated strictly on local `Small64`, `sym.is_none()`,
        // `st_add_is_clean_infeas`, and `|A| <= 8`. Runs BEFORE `find_circuit_for_add_key` and
        // `screen_inactive_add_into` so already-visited facets short-circuit in ~30 ns!
        if use_prefetched_s1 {
            let cur_w = match *cur_key {
                ActiveSetKey::U64(w) => w,
                _ => unreachable!(),
            };
            let add_bit = 1u64 << add_c;
            let mut s1_d = [0usize; 8];
            let mut s1_w = [0u64; 8];
            let mut s1_h = [0u64; 8];
            let mut n_s1 = 0usize;
            let mut bits = cur_w;
            while bits != 0 {
                let d = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let w = (cur_w & !(1u64 << d)) | add_bit;
                let ck = ActiveSetKey::U64(w);
                let h = hash_active_set_key(&ck);
                backend.visited_prefetch_hash(h);
                s1_d[n_s1] = d;
                s1_w[n_s1] = w;
                s1_h[n_s1] = h;
                n_s1 += 1;
            }

            let mut s1_all_done = true;
            let mut s1_expandable = 0usize;
            let mut s1_all_clean_infeas = true;

            for i in 0..n_s1 {
                let d = s1_d[i];
                let ck = ActiveSetKey::U64(s1_w[i]);
                let raw_byte = match backend.visited_get_raw(&ck, s1_h[i]) {
                    Some(ve) => {
                        let st = ve.state();
                        if matches!(st, CellState::Unvisited | CellState::Pending) {
                            0u8
                        } else {
                            ve.0
                        }
                    }
                    None => 0u8,
                };
                if d < 64 {
                    cached_raw[d] = raw_byte;
                }
                if raw_byte == 0 {
                    s1_all_done = false;
                    continue;
                }
                let st = VisitedEntry(raw_byte).state();
                if st == CellState::ZeroOrSubEps {
                    s1_all_done = false;
                    continue;
                }
                if s1_all_done {
                    if !matches!(st, CellState::Infeas | CellState::Licq) {
                        s1_all_clean_infeas = false;
                    }
                    if st.is_expandable() {
                        s1_expandable += 1;
                    }
                }
            }

            if s1_all_done && (s1_expandable > 0 || s1_all_clean_infeas) {
                return Ok(ExchangeSummary {
                    matched_covering_region: s1_expandable > 0,
                    matched_rcut_region: false,
                    farkas_infeasible: false,
                    all_clean_infeas: s1_all_clean_infeas,
                });
            }
        }

        let licq_circuit = if st_add_is_licq && !params.is_psd_or_lp {
            let sc = backend.scratch();
            find_circuit_for_add_key(prob, sym, sc.kkt_ws, cur_key, add_c)
        } else {
            None
        };

        // Singleton LICQ circuit `{add_c}` (exact zero-norm row): every 1-drop exchange is Licq.
        if let Some(cc) = licq_circuit {
            if cc.len <= 1 {
                backend
                    .scratch()
                    .prof
                    .add_counter(PruneCounter::LicqCircuit, cur_key.len() as u64);
                return Ok(ExchangeSummary {
                    matched_covering_region: false,
                    matched_rcut_region: false,
                    farkas_infeasible: false,
                    all_clean_infeas: true,
                });
            }
        }

        // Stage 2 (Screen-Before-Probe): Screen into reused `SmallDrops` capturing `SmallV`.
        let (early_opt, psd_heuristic_pruned) =
            screen_inactive_drops_stage2(backend, sys, cur_key, add_c, drops, cached_v);
        if let Some(early) = early_opt {
            return Ok(early);
        }

        let drops_empty_before_circ = drops.is_empty();
        if let Some(cc) = licq_circuit {
            let pruned_circ = drops.retain(|d| cc.contains(d));
            if pruned_circ > 0 {
                backend
                    .scratch()
                    .prof
                    .add_counter(PruneCounter::LicqCircuit, pruned_circ as u64);
            }
            if drops.is_empty() && !drops_empty_before_circ {
                // `drops.retain` dropped `A \ cc` (all guaranteed `Licq`) while `PrimalSignPruned`
                // dropped `cc \ {add_c}`. Certify the unwhitened Farkas cone `y_0 a_{add_c} + sum y_d a_d = 0`
                // directly over `cc` before claiming `farkas_infeasible / all_clean_infeas`; fail closed
                // to `false` (preserving `ray_rescue`) if any guard fails.
                let cert_farkas = !sys.used_qr_protection
                    && crate::kkt_rank1::verify_circuit_unwhitened_farkas(
                        params.prob,
                        &backend.scratch().kkt_ws.pre,
                        cc,
                        add_c,
                    );
                if cert_farkas {
                    backend
                        .scratch()
                        .prof
                        .inc_counter(PruneCounter::SparseFarkasPruned);
                }
                return Ok(ExchangeSummary {
                    matched_covering_region: false,
                    matched_rcut_region: false,
                    farkas_infeasible: cert_farkas,
                    all_clean_infeas: cert_farkas,
                });
            }
        }

        if drops.is_empty() {
            return Ok(ExchangeSummary {
                matched_covering_region: false,
                matched_rcut_region: false,
                farkas_infeasible: false,
                all_clean_infeas: false,
            });
        }

        if !use_prefetched_s1 && is_local_s64 && sym.is_none() {
            let n_pf = drops.len().min(8);
            for i in 0..n_pf {
                let d = drops.get(i);
                if d >= 64 || cached_raw[d] == 0xFF {
                    let ck = cur_key.with_removed(d).with_inserted(add_c);
                    backend.visited_prefetch_hash(hash_active_set_key(&ck));
                }
            }
        }

        let n_drops_s2 = drops.len();
        let mut drop_raw_stack = [0xFFu8; 96];
        let mut drop_raw_heap = Vec::new();
        let drop_raw: &mut [u8] = if n_drops_s2 <= 96 {
            &mut drop_raw_stack[..n_drops_s2]
        } else {
            drop_raw_heap.resize(n_drops_s2, 0xFF);
            &mut drop_raw_heap[..]
        };

        let mut dyn_probe_words: Option<&mut [u64]> = if sym.is_none() {
            if let ActiveSetKey::Dyn(cur_ws) = cur_key {
                dyn_probe_buf.clear();
                dyn_probe_buf.extend_from_slice(cur_ws);
                dyn_probe_buf[add_c >> 6] |= 1u64 << (add_c & 63);
                Some(dyn_probe_buf.as_mut_slice())
            } else {
                None
            }
        } else {
            None
        };

        let mut surv_has_unvis = false;
        let mut surv_saw_zero = false;
        let mut surv_has_region = false;
        let mut surv_expandable = 0usize;
        let mut surv_all_clean_infeas = true;
        // Single-drop shortcut on non-Small64 backends (MT / m > 64): check local L1 cache lock-free
        // first; on miss, skip the redundant `visited_get_raw` shard lock and let `classify_candidate_ext`
        // perform a single atomic `visited_claim_unless_licq` lock.
        let single_drop_skip_get = n_drops_s2 == 1 && !is_local_s64;
        // Zero-write worker-local clause pre-check BEFORE `visited_get_raw` / `visited_get_raw_dyn`
        // under dynamic memory pressure (below pressure, write `Infeas` into `Visited` to prevent
        // MT divergence).
        let pre_clause_s2 = !params.is_psd_or_lp
            && backend.is_high_mem_pressure()
            && backend.scratch().kkt_ws.cache.clause_cache.len() > 0;
        for i in 0..n_drops_s2 {
            if backend.is_stop_requested() {
                return Err(SolveStatus::TimeLimitReached);
            }
            let d = drops.get(i);
            let raw_byte = if d < 64 && cached_raw[d] != 0xFF {
                cached_raw[d]
            } else if single_drop_skip_get {
                let raw_c = active_set_exchange(cur_key, d, add_c);
                let ck = if let Some(s) = sym {
                    if s.is_canonical(&raw_c) {
                        raw_c
                    } else {
                        s.canonicalize(&raw_c).0
                    }
                } else {
                    raw_c
                };
                let l1_hit = if backend.visited_has_l1() {
                    let h = hash_active_set_key(&ck);
                    backend.visited_get_l1(&ck, h).and_then(|ve| {
                        let st = ve.state();
                        (!matches!(st, CellState::Unvisited | CellState::Pending)).then_some(ve.0)
                    })
                } else {
                    None
                };
                l1_hit.unwrap_or(0u8)
            } else if let Some(ref mut words) = dyn_probe_words {
                let dw = d >> 6;
                let db = 1u64 << (d & 63);
                words[dw] &= !db;
                let h = hash_dyn_words(words);
                let vis = backend.visited_get_raw_dyn(words, h);
                let rb = match vis {
                    Some(ve) => {
                        words[dw] |= db;
                        let st = ve.state();
                        if matches!(st, CellState::Unvisited | CellState::Pending) {
                            0u8
                        } else {
                            ve.0
                        }
                    }
                    None => {
                        let clause_ticks = if pre_clause_s2 {
                            let sc = backend.scratch();
                            if sc.kkt_ws.cache.clause_cache.is_cand_words_infeasible(words) {
                                sc.prof.inc_counter(PruneCounter::FarkasClausePrune);
                                sc.kkt_ws.cache.pre_prune_ticks =
                                    sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
                                Some(sc.kkt_ws.cache.pre_prune_ticks)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        words[dw] |= db;
                        if let Some(ticks) = clause_ticks {
                            if (ticks & 63) == 0 {
                                backend.check_periodic_limits()?;
                            }
                            CellState::Infeas as u8
                        } else {
                            0u8
                        }
                    }
                };
                rb
            } else {
                let raw_c = active_set_exchange(cur_key, d, add_c);
                let ck = if let Some(s) = sym {
                    if s.is_canonical(&raw_c) {
                        raw_c
                    } else {
                        s.canonicalize(&raw_c).0
                    }
                } else {
                    raw_c
                };
                let h = hash_active_set_key(&ck);
                let rb = match backend.visited_get_raw(&ck, h) {
                    Some(ve) => {
                        let st = ve.state();
                        if matches!(st, CellState::Unvisited | CellState::Pending) {
                            0u8
                        } else {
                            ve.0
                        }
                    }
                    None => {
                        let clause_ticks = if pre_clause_s2 {
                            let sc = backend.scratch();
                            if sc.kkt_ws.cache.clause_cache.is_cand_infeasible(&ck) {
                                sc.prof.inc_counter(PruneCounter::FarkasClausePrune);
                                sc.kkt_ws.cache.pre_prune_ticks =
                                    sc.kkt_ws.cache.pre_prune_ticks.wrapping_add(1);
                                Some(sc.kkt_ws.cache.pre_prune_ticks)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(ticks) = clause_ticks {
                            if (ticks & 63) == 0 {
                                backend.check_periodic_limits()?;
                            }
                            CellState::Infeas as u8
                        } else {
                            0u8
                        }
                    }
                };
                if d < 64 {
                    cached_raw[d] = rb;
                }
                rb
            };
            drop_raw[i] = raw_byte;
            if raw_byte == 0 {
                surv_has_unvis = true;
            } else {
                let st = VisitedEntry(raw_byte).state();
                if !matches!(st, CellState::Infeas | CellState::Licq) {
                    surv_all_clean_infeas = false;
                }
                match st {
                    CellState::Region => {
                        surv_expandable += 1;
                        surv_has_region = true;
                    }
                    CellState::Thin => {
                        surv_expandable += 1;
                    }
                    CellState::ZeroOrSubEps => surv_saw_zero = true,
                    CellState::Infeas
                    | CellState::Licq
                    | CellState::Unvisited
                    | CellState::Pending => {}
                }
            }
        }

        if !surv_has_unvis {
            let mut covered = surv_expandable > 0 && !surv_saw_zero;
            if !covered && surv_has_region && !backend.is_stop_requested() {
                covered = check_drops_cover_facet_cold(
                    backend,
                    cur_key,
                    add_c,
                    drops,
                    lazy_anchor,
                    theta_f,
                    cover_0lp_tried,
                    facet_normal,
                )?;
            }
            return Ok(ExchangeSummary {
                matched_covering_region: covered,
                matched_rcut_region: false,
                farkas_infeasible: false,
                all_clean_infeas: surv_all_clean_infeas && !psd_heuristic_pruned,
            });
        }

        if drops.len() >= 2 && !sys.used_qr_protection && !backend.params().is_psd_or_lp {
            let params = backend.params();
            let sc = backend.scratch();
            let mws_opt = (!sys.used_qr_protection).then_some(&*sc.minrep_ws);
            let pr = crate::kkt_rank1::prune_dominated_drops_by_ratio_with_whiten(
                params.prob,
                Some(&sc.kkt_ws.pre),
                &sc.kkt_ws.pre.a_u_unit,
                &sc.kkt_ws.parent_cache,
                cur_key,
                add_c,
                drops,
                facet_normal,
                facets.rhs[f_idx],
                theta_c,
                theta_f.as_deref(),
                facets,
                f_idx,
                Some(cached_v),
                mws_opt,
                Some(&sys.row_err_norm),
                Some(drop_raw),
            );
            if pr > 0 {
                sc.prof
                    .add_counter(PruneCounter::PrimalSignPruned, pr as u64);
            }
        }
        let can_share_sibling = !backend.params().is_psd_or_lp;
        if can_share_sibling {
            backend
                .scratch()
                .kkt_ws
                .warm
                .begin_sibling_exchange_batch(add_c);
        }
        let mut has_region = false;
        let mut expandable_count = 0usize;
        let mut saw_zero_collapse = false;
        let mut all_clean_infeas = true;
        for i in 0..drops.len() {
            if backend.is_stop_requested() {
                return Err(SolveStatus::TimeLimitReached);
            }
            let d = drops.get(i);
            let rb = drop_raw[i];
            if rb != 0 && rb != 0xFF {
                let st = VisitedEntry(rb).state();
                if !matches!(st, CellState::Infeas | CellState::Licq) {
                    all_clean_infeas = false;
                }
                match st {
                    CellState::Region => {
                        expandable_count += 1;
                        has_region = true;
                    }
                    CellState::Thin => {
                        expandable_count += 1;
                    }
                    CellState::ZeroOrSubEps => saw_zero_collapse = true,
                    CellState::Infeas
                    | CellState::Licq
                    | CellState::Unvisited
                    | CellState::Pending => {}
                }
                continue;
            }
            let cand = active_set_exchange(cur_key, d, add_c);
            let known_unvis = is_local_s64 && sym.is_none() && rb == 0;
            let (st, _, _) = classify_candidate_ext(
                backend,
                cand.clone(),
                None,
                Some(lazy_anchor),
                None,
                false,
                Some(entry_hint_spec),
                None,
                known_unvis,
            )?;
            if can_share_sibling
                && st == CellState::Infeas
                && backend.params().sym.is_none_or(|s| s.is_canonical(&cand))
            {
                backend
                    .scratch()
                    .kkt_ws
                    .warm
                    .promote_last_infeas_to_sibling(&cand, add_c);
            }
            if !matches!(st, CellState::Infeas | CellState::Licq) {
                all_clean_infeas = false;
            }
            match st {
                CellState::Region => {
                    expandable_count += 1;
                    has_region = true;
                }
                CellState::Thin => {
                    expandable_count += 1;
                }
                CellState::ZeroOrSubEps => saw_zero_collapse = true,
                CellState::Infeas | CellState::Licq | CellState::Unvisited | CellState::Pending => {
                }
            }
        }
        if can_share_sibling {
            backend.scratch().kkt_ws.warm.clear_sibling_infeas();
        }
        let mut covered = expandable_count > 0 && !saw_zero_collapse;
        if !covered && has_region && !backend.is_stop_requested() {
            covered = check_drops_cover_facet_cold(
                backend,
                cur_key,
                add_c,
                drops,
                lazy_anchor,
                theta_f,
                cover_0lp_tried,
                facet_normal,
            )?;
        }
        return Ok(ExchangeSummary {
            matched_covering_region: covered,
            matched_rcut_region: false,
            farkas_infeasible: false,
            all_clean_infeas: all_clean_infeas && !psd_heuristic_pruned,
        });
    }

    let (early_opt, psd_heuristic_pruned) =
        screen_inactive_drops_stage2(backend, sys, cur_key, add_c, drops, cached_v);
    if let Some(early) = early_opt {
        return Ok(early);
    }

    let licq_circuit = if st_add_is_licq && !backend.params().is_psd_or_lp && !drops.is_empty() {
        let params = backend.params();
        let sc = backend.scratch();
        find_circuit_for_add_key(params.prob, params.sym, sc.kkt_ws, cur_key, add_c)
    } else {
        None
    };

    if let Some(cc) = licq_circuit {
        let pruned_circ = drops.retain(|d| cc.contains(d));
        if pruned_circ > 0 {
            backend
                .scratch()
                .prof
                .add_counter(PruneCounter::LicqCircuit, pruned_circ as u64);
        }
    }

    if drops.is_empty() {
        let cert_farkas = licq_circuit.is_some_and(|cc| {
            cc.len <= 1
                || (!sys.used_qr_protection
                    && crate::kkt_rank1::verify_circuit_unwhitened_farkas(
                        backend.params().prob,
                        &backend.scratch().kkt_ws.pre,
                        cc,
                        add_c,
                    ))
        });
        if cert_farkas && licq_circuit.is_some_and(|cc| cc.len >= 2) {
            backend
                .scratch()
                .prof
                .inc_counter(PruneCounter::SparseFarkasPruned);
        }
        return Ok(ExchangeSummary {
            matched_covering_region: false,
            matched_rcut_region: false,
            farkas_infeasible: cert_farkas && licq_circuit.is_some_and(|cc| cc.len >= 2),
            all_clean_infeas: cert_farkas,
        });
    }

    ensure_facet_theta_f(backend, lazy_anchor, theta_f, cover_0lp_tried, true)?;

    // Full-rank (`cur_len == n_red`) uncopied shared-facet AABB dual-sign dominance screen.
    // Strictly forbidden on copied/split facets (`has_copies == true`) and never uses single-point `theta_f` pruning.
    if drops.len() > 1 {
        let params = backend.params();
        let prob = params.prob;
        let n_red = prob.n_red;
        if !has_copies
            && cur_key.len() == n_red
            && !params.is_psd_or_lp
            && !sys.used_qr_protection
            && prob.cond_l_h <= 1e4
        {
            let sc = backend.scratch();
            let eq_ok = prob.raw.n_eq == 0
                || (prob.raw.n_eq == prob.rank_eq
                    && sc.kkt_ws.pre.eq.as_ref().is_some_and(|eq| {
                        eq.valid
                            && eq.eq_farkas_drift.is_finite()
                            && eq.eq_farkas_drift >= 0.0
                            && eq.eq_farkas_drift < 1e-4
                    }));
            if eq_ok
                && sc.kkt_ws.parent_cache.valid
                && sc.kkt_ws.parent_cache.parent_key == *cur_key
                && crate::kkt_rank1::FactorReusePolicy::can_cache_fresh(
                    sc.kkt_ws.parent_cache.factor_is_upper,
                    sc.kkt_ws.parent_cache.min_d,
                    sc.kkt_ws.parent_cache.inv_r_fro2,
                    sc.kkt_ws.pre.eff_cond_lh(prob),
                    prob.cond_l_h,
                )
            {
                let pr = crate::kkt_rank1::prune_dominated_drops_by_ratio_with_whiten(
                    prob,
                    Some(&sc.kkt_ws.pre),
                    &sc.kkt_ws.pre.a_u_unit,
                    &sc.kkt_ws.parent_cache,
                    cur_key,
                    add_c,
                    drops,
                    facet_normal,
                    facets.rhs[f_idx],
                    theta_c,
                    theta_f.as_deref(),
                    facets,
                    f_idx,
                    Some(cached_v),
                    Some(&*sc.minrep_ws),
                    Some(&sys.row_err_norm),
                    None,
                );
                if pr > 0 {
                    sc.prof
                        .add_counter(PruneCounter::PrimalSignPruned, pr as u64);
                }
            }
        }
    }

    if drops.len() > 1 {
        if let Some(tf) = theta_f.as_deref() {
            let params = backend.params();
            let prob = params.prob;
            let sorted_exact = if !params.is_psd_or_lp && !sys.used_qr_protection {
                let sc = backend.scratch();
                crate::kkt_rank1::sort_drops_by_exact_ratio_at_theta_f(
                    prob,
                    &sc.kkt_ws.pre,
                    &sc.kkt_ws.parent_cache,
                    cur_key,
                    add_c,
                    tf,
                    drops,
                    Some(cached_v),
                )
            } else {
                false
            };
            if !sorted_exact {
                let (n_red, p_eff, k_act) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
                if sys.g_lam.len() == k_act && sys.f_lam.len() == k_act * p_eff && tf.len() == p_eff
                {
                    drops.sort_by(|da, db| {
                        let score = |d: usize| -> f64 {
                            let Some(pos) = sys.active_ineq.iter().position(|&x| x == d) else {
                                return f64::INFINITY;
                            };
                            let lam_f = sys.g_lam[pos]
                                + neumaier_dot(&sys.f_lam[pos * p_eff..(pos + 1) * p_eff], tf);
                            let a_row = &prob.a_ineq[d * n_red..(d + 1) * n_red];
                            let a_nrm = a_row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
                            lam_f.abs() * a_nrm.max(1e-12)
                        };
                        score(da).total_cmp(&score(db))
                    });
                }
            }
        }
    }

    let can_share_sibling = !backend.params().is_psd_or_lp;
    if can_share_sibling {
        backend
            .scratch()
            .kkt_ws
            .warm
            .begin_sibling_exchange_batch(add_c);
    }
    let mut matched_covering_region = false;
    let mut matched_rcut_region = false;
    let mut all_clean_infeas = true;
    for i in 0..drops.len() {
        if backend.is_stop_requested() {
            return Err(SolveStatus::TimeLimitReached);
        }
        let d = drops.get(i);
        let cand = active_set_exchange(cur_key, d, add_c);
        let need_rcut = anchor_d0_ok && !matched_rcut_region;
        let cover_q = if !matched_covering_region || need_rcut {
            theta_f.as_deref().map(|tf| (tf, facet_normal))
        } else {
            None
        };
        let (st, cov, cov_rcut) = classify_candidate_ext(
            backend,
            cand.clone(),
            None,
            Some(lazy_anchor),
            cover_q,
            need_rcut,
            Some(entry_hint_spec),
            None,
            false,
        )?;
        if can_share_sibling
            && st == CellState::Infeas
            && backend.params().sym.is_none_or(|s| s.is_canonical(&cand))
        {
            backend
                .scratch()
                .kkt_ws
                .warm
                .promote_last_infeas_to_sibling(&cand, add_c);
        }
        if st != CellState::Infeas {
            all_clean_infeas = false;
        }
        if matches!(st, CellState::Region | CellState::Thin) && cov {
            matched_covering_region = true;
        }
        if cov_rcut {
            matched_rcut_region = true;
        }
    }
    if can_share_sibling {
        backend.scratch().kkt_ws.warm.clear_sibling_infeas();
    }

    Ok(ExchangeSummary {
        matched_covering_region,
        matched_rcut_region,
        farkas_infeasible: false,
        all_clean_infeas: all_clean_infeas && !psd_heuristic_pruned,
    })
}

/// Complete neighbor expansion across all minimal facets in `FacetBatch` (shared 100% by `1T` and `MT`).
pub(crate) fn expand_neighbors_generic<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    sys: &KktSystem,
    theta_c: &[f64],
    r_c: f64,
    is_region: bool,
    facets: &FacetBatch,
) -> Result<(), SolveStatus> {
    let params = backend.params();
    let (n_red, p_eff, r_cut) = (params.prob.n_red, params.prob.p_eff, params.r_cut);
    let cur_len = cur_key.len();
    let cur_is_degen = sys.is_degen_primal || sys.is_degen_dual;
    let collinear_eq_ok_flag = collinear_eq_ok(params.prob, &backend.scratch().kkt_ws.pre);
    if !params.is_psd_or_lp {
        backend
            .scratch()
            .kkt_ws
            .warm
            .set_parent_basis(cur_key, sys.warm_basis());
    }

    let mut z_red_f: Vec<f64> = Vec::new();
    let mut all_kinds = SmallRowKinds::new();
    let mut ex_drops = SmallDrops::new();
    let mut ex_cached_v = SmallV::empty();
    let mut ex_dyn_probe_buf: Vec<u64> = Vec::new();
    let facet_soa = FacetSoA::from_facets(facets, p_eff);

    let cur_u64_pf = if backend.visited_is_local_small64() && params.sym.is_none() {
        match *cur_key {
            ActiveSetKey::U64(w) => Some(w),
            _ => None,
        }
    } else {
        None
    };
    let fast_u64_1t = cur_u64_pf.is_some() && !cur_is_degen;
    // 16-slot prefetch ring storing `(cand_w, cand_h, tag)`:
    // `tag == 0`: none/domain, `1`: Dual(d), `2`: mutex Inactive(c), `3`: cur_len < n_red Inactive(c).
    let mut pf_ring = [(0u64, 0u64, 0u8); 16];
    let prefetch_facet_1bit =
        |fi: usize, cur_w: u64, backend: &B, ring: &mut [(u64, u64, u8); 16]| {
            let slot = fi & 15;
            ring[slot] = (0, 0, 0);
            if facets.touches_dom[fi] {
                return;
            }
            match facets.kinds[fi] {
                RowKind::Dual(d_u32) => {
                    let d = d_u32 as usize;
                    if d < 64 {
                        let w = cur_w & !(1u64 << d);
                        let h = hash_active_set_key(&ActiveSetKey::U64(w));
                        backend.visited_prefetch_hash(h);
                        ring[slot] = (w, h, 1);
                    }
                }
                RowKind::Inactive(c_u32) => {
                    let c = c_u32 as usize;
                    if c < 64 {
                        if let Some((partner, sgn)) = find_active_collinear_partner(
                            params.prob,
                            params.is_psd_or_lp,
                            collinear_eq_ok_flag,
                            cur_key,
                            c,
                        ) {
                            if !params.is_psd_or_lp
                                && sgn == -1
                                && !cur_is_degen
                                && !sys.used_qr_protection
                                && (params.prob.rank_eq == 0 || params.prob.max_rhs_ratio <= 1e8)
                            {
                                return;
                            }
                            if partner < 64 && ((cur_w >> partner) & 1) != 0 {
                                let w = (cur_w & !(1u64 << partner)) | (1u64 << c);
                                let h = hash_active_set_key(&ActiveSetKey::U64(w));
                                backend.visited_prefetch_hash(h);
                                ring[slot] = (w, h, 2);
                                return;
                            }
                        }
                        if cur_len < n_red {
                            let w = cur_w | (1u64 << c);
                            let h = hash_active_set_key(&ActiveSetKey::U64(w));
                            backend.visited_prefetch_hash(h);
                            ring[slot] = (w, h, 3);
                        }
                    }
                }
                _ => {}
            }
        };
    if let Some(cur_w) = cur_u64_pf {
        let n_init_pf = facets.len().min(16);
        for fi in 0..n_init_pf {
            prefetch_facet_1bit(fi, cur_w, backend, &mut pf_ring);
        }
    }

    for f_idx in 0..facets.len() {
        let pf_entry = pf_ring[f_idx & 15];
        if let Some(cur_w) = cur_u64_pf {
            let pf_next = f_idx + 16;
            if pf_next < facets.len() {
                prefetch_facet_1bit(pf_next, cur_w, backend, &mut pf_ring);
            }
        }
        if backend.is_stop_requested() {
            if !params.is_psd_or_lp {
                backend.scratch().kkt_ws.warm.clear_parent_basis();
            }
            return Ok(());
        }
        if facets.touches_dom[f_idx] {
            continue;
        }
        let f_copies = facets.copy_kinds(f_idx);
        let mut pre_existing_st: Option<CellState> = None;
        let mut pre_unvis_1t = false;
        if fast_u64_1t && f_copies.is_empty() && pf_entry.2 != 0 {
            let (cand_w, cand_h, tag) = pf_entry;
            match backend.visited_get_raw(&ActiveSetKey::U64(cand_w), cand_h) {
                Some(ve) => {
                    let st = ve.state();
                    if matches!(st, CellState::Region | CellState::Thin) {
                        continue;
                    }
                    if tag == 2 && matches!(st, CellState::Infeas | CellState::Licq) {
                        continue;
                    }
                    if matches!(
                        st,
                        CellState::Infeas | CellState::Licq | CellState::ZeroOrSubEps
                    ) {
                        pre_existing_st = Some(st);
                    }
                }
                None => {
                    pre_unvis_1t = true;
                }
            }
        }
        let f_normal = facets.normal(f_idx);
        let f_kind = facets.kinds[f_idx];

        let mut theta_f: Option<Vec<f64>> = None;
        let mut cover_0lp_tried = false;

        all_kinds.clear();
        if !f_kind.is_domain_boundary() {
            all_kinds.push(f_kind);
        }
        for &ck in f_copies {
            if !ck.is_domain_boundary() && !all_kinds.contains(&ck) {
                all_kinds.push(ck);
            }
        }
        let has_copies = !f_copies.is_empty();
        let clean_nondegen_facet = !cur_is_degen && !has_copies;
        let mut lazy_anchor = LazyFacetAnchor::new(
            params.prob,
            theta_c,
            r_c,
            r_cut,
            is_region,
            facets,
            &sys.row_err_norm,
            facet_soa.as_ref(),
            f_idx,
            has_copies,
            clean_nondegen_facet,
        );
        let anchor_d0_ok = has_copies
            && lazy_anchor.ensure_vec().is_some_and(|pt0| {
                let d0 = ray_dist_to_k_boundary_prob(params.prob, pt0, f_normal);
                d0.is_finite() && d0 >= 2.0 * r_cut
            });

        let mut matched_covering_region = false;
        let mut matched_rcut_region = false;
        let mut is_clean_outer_boundary = false;
        let mut z_red_computed = false;

        for k_idx in 0..all_kinds.len() {
            if backend.is_stop_requested() {
                return Err(SolveStatus::TimeLimitReached);
            }
            let kind = all_kinds.as_slice()[k_idx];
            match kind {
                RowKind::Dual(d_u32) => {
                    let d = d_u32 as usize;
                    let drop_key = cur_key.with_removed(d);
                    let child_entry_spec = LazyEntryHintSpec {
                        kind: RowKind::Inactive(d_u32),
                        allow_exact_1bit: true,
                    };
                    let st = if let Some(pst) = pre_existing_st {
                        debug_assert!(clean_nondegen_facet && pf_entry.2 == 1);
                        debug_assert_eq!(drop_key, ActiveSetKey::U64(pf_entry.0));
                        pst
                    } else if clean_nondegen_facet {
                        debug_assert!(!pre_unvis_1t || drop_key == ActiveSetKey::U64(pf_entry.0));
                        let (st_d, _, _) = classify_candidate_ext(
                            backend,
                            drop_key.clone(),
                            None,
                            Some(&mut lazy_anchor),
                            None,
                            false,
                            Some(child_entry_spec),
                            None,
                            pre_unvis_1t,
                        )?;
                        if matches!(st_d, CellState::Region | CellState::Thin) {
                            matched_covering_region = true;
                        }
                        st_d
                    } else {
                        if !matched_covering_region {
                            ensure_facet_theta_f(
                                backend,
                                &mut lazy_anchor,
                                &mut theta_f,
                                &mut cover_0lp_tried,
                                true,
                            )?;
                        }
                        let need_rcut = anchor_d0_ok && !matched_rcut_region;
                        let cover_q = if !matched_covering_region || need_rcut {
                            theta_f.as_deref().map(|tf| (tf, f_normal))
                        } else {
                            None
                        };
                        let (st_d, cov, cov_rcut) = classify_candidate_ext(
                            backend,
                            drop_key.clone(),
                            None,
                            Some(&mut lazy_anchor),
                            cover_q,
                            need_rcut,
                            Some(child_entry_spec),
                            None,
                            false,
                        )?;
                        if matches!(st_d, CellState::Region | CellState::Thin) && cov {
                            matched_covering_region = true;
                        }
                        if cov_rcut {
                            matched_rcut_region = true;
                        }
                        st_d
                    };

                    if !st.is_expandable() {
                        ensure_facet_theta_f(
                            backend,
                            &mut lazy_anchor,
                            &mut theta_f,
                            &mut cover_0lp_tried,
                            true,
                        )?;
                        if let Some(ref tf) = theta_f {
                            let prob = backend.params().prob;
                            if !z_red_computed {
                                z_red_computed = crate::kkt::eval_sys_z_red_at_point(
                                    prob,
                                    sys,
                                    backend.scratch().kkt_ws,
                                    tf,
                                    &mut z_red_f,
                                );
                            }
                            if z_red_computed {
                                let dual_screen = if clean_nondegen_facet && !sys.used_qr_protection
                                {
                                    crate::kkt_rank1::prepare_dual_drop_screen(
                                        prob,
                                        backend.scratch().kkt_ws,
                                        cur_key,
                                        d,
                                    )
                                } else {
                                    None
                                };
                                let mut z_red_out: Vec<f64> = Vec::new();
                                let mut theta_out = [0.0f64; 32];
                                let mut theta_out_vec: Vec<f64> = Vec::new();
                                let z_red_out_ok = if dual_screen.is_some() {
                                    let th_out: &[f64] = if p_eff <= 32 {
                                        for j in 0..p_eff {
                                            theta_out[j] = fmadd(1e-5, f_normal[j], tf[j]);
                                        }
                                        &theta_out[..p_eff]
                                    } else {
                                        theta_out_vec.resize(p_eff, 0.0);
                                        for j in 0..p_eff {
                                            theta_out_vec[j] = fmadd(1e-5, f_normal[j], tf[j]);
                                        }
                                        &theta_out_vec
                                    };
                                    crate::kkt::eval_sys_z_red_at_point(
                                        prob,
                                        sys,
                                        backend.scratch().kkt_ws,
                                        th_out,
                                        &mut z_red_out,
                                    )
                                } else {
                                    false
                                };
                                let th_out_slice: &[f64] = if p_eff <= 32 {
                                    &theta_out[..p_eff]
                                } else {
                                    &theta_out_vec
                                };
                                let tilde_lam_d_out = if let Some(ref scr) = dual_screen {
                                    let pc = &backend.scratch().kkt_ws.parent_cache;
                                    pc.g_lam_tilde[scr.pos]
                                        + neumaier_dot(
                                            &pc.f_lam_tilde[scr.pos * p_eff..(scr.pos + 1) * p_eff],
                                            th_out_slice,
                                        )
                                } else {
                                    0.0
                                };
                                let mut dual_pruned = 0u64;
                                let mut tight_inact: Vec<(f64, usize)> = Vec::new();
                                let kws = &backend.scratch().kkt_ws;
                                let pre = &*kws.pre;
                                let dual_vw =
                                    dual_screen.as_ref().map(|scr| scr.v_w.as_slice(n_red));
                                // Explicit L_H^T z_red_out = u + u_shift back-solve backward error in u-space
                                // (`gamma_{n+2} * (1 + eps_au_max) * || |L_H^T| z_mag ||_2`), using cross-column
                                // magnitude `|g_z| + |F_z||th_out|` when `z_red_out` came from materialized laws
                                // (preventing cross-column cancellation from hiding per-column back-solve error).
                                let mut z_mag_stack = [0.0f64; 64];
                                let mut z_mag_heap = Vec::new();
                                let z_mag: &mut [f64] = if n_red <= 64 {
                                    &mut z_mag_stack[..n_red]
                                } else {
                                    z_mag_heap.resize(n_red, 0.0);
                                    &mut z_mag_heap[..]
                                };
                                let (z_out_l2, z_backsolve_u_err) = if z_red_out_ok {
                                    compute_z_mag_and_dense_backsolve_u_err(
                                        prob,
                                        pre,
                                        sys,
                                        th_out_slice,
                                        &z_red_out,
                                        dual_screen.is_some(),
                                        z_mag,
                                    )
                                } else {
                                    (0.0, 0.0)
                                };
                                let mut pre_tight_cands: Vec<usize> = Vec::new();
                                prescreen_dual_tight_inactive(
                                    prob,
                                    pre,
                                    &z_red_f,
                                    tf,
                                    cur_key,
                                    &mut pre_tight_cands,
                                );
                                for &k in &pre_tight_cands {
                                    let a_nrm = pre.a_ineq_norms[k];
                                    let a_row = &prob.a_ineq[k * n_red..(k + 1) * n_red];
                                    let rhs = prob.b_ineq[k]
                                        + neumaier_dot(
                                            &prob.b_th_ineq[k * p_eff..(k + 1) * p_eff],
                                            tf,
                                        );
                                    let slack = (rhs - neumaier_dot(a_row, &z_red_f)) / a_nrm;
                                    if slack <= 1e-6 {
                                        if let (Some(ref scr), Some(v_w), true) =
                                            (&dual_screen, dual_vw, z_red_out_ok)
                                        {
                                            let au_nrm = pre.a_u_norms[k];
                                            if au_nrm > 1e-14 && au_nrm.is_finite() {
                                                let bth_row =
                                                    &prob.b_th_ineq[k * p_eff..(k + 1) * p_eff];
                                                let rhs_out = prob.b_ineq[k]
                                                    + neumaier_dot(bth_row, th_out_slice);
                                                let s_u_out = (rhs_out
                                                    - neumaier_dot(a_row, &z_red_out))
                                                    / au_nrm;
                                                let mut rhs_abs = prob.b_ineq[k].abs();
                                                for t in 0..p_eff {
                                                    rhs_abs = fmadd(
                                                        bth_row[t].abs(),
                                                        th_out_slice[t].abs(),
                                                        rhs_abs,
                                                    );
                                                }
                                                let mut az_abs = 0.0f64;
                                                for col in 0..n_red {
                                                    az_abs =
                                                        fmadd(a_row[col].abs(), z_mag[col], az_abs);
                                                }
                                                let eval_err = ((n_red + p_eff + 8) as f64)
                                                    * f64::EPSILON
                                                    * (rhs_abs + az_abs)
                                                    / au_nrm;
                                                let err_slack = scr.err_z_base
                                                    + z_backsolve_u_err
                                                    + scr.c_w * (a_nrm / au_nrm) * z_out_l2
                                                    + eval_err;
                                                let au_row =
                                                    &pre.a_u_unit[k * n_red..(k + 1) * n_red];
                                                let mut u_k = 0.0f64;
                                                for col in 0..n_red {
                                                    u_k = fmadd(au_row[col], v_w[col], u_k);
                                                }
                                                if scr.cert_infeas(
                                                    tilde_lam_d_out,
                                                    u_k,
                                                    s_u_out,
                                                    err_slack,
                                                ) {
                                                    dual_pruned += 1;
                                                    continue;
                                                }
                                            }
                                        }
                                        tight_inact.push((slack.abs(), k));
                                    }
                                }
                                if dual_pruned > 0 {
                                    backend
                                        .scratch()
                                        .prof
                                        .add_counter(PruneCounter::PrimalSignPruned, dual_pruned);
                                }
                                tight_inact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                                if backend.params().is_psd_or_lp {
                                    let pre_arc =
                                        std::sync::Arc::clone(&backend.scratch().kkt_ws.pre);
                                    let mut psd_enter = Vec::new();
                                    find_psd_dual_drop_entering(
                                        prob,
                                        &pre_arc,
                                        cur_key,
                                        sys,
                                        d,
                                        &z_red_f,
                                        tf,
                                        &mut psd_enter,
                                    );
                                    if !psd_enter.is_empty() {
                                        let mut merged: Vec<(f64, usize)> =
                                            Vec::with_capacity(psd_enter.len() + tight_inact.len());
                                        for &k_e in &psd_enter {
                                            merged.push((-1.0, k_e));
                                        }
                                        for &(sl, k_t) in &tight_inact {
                                            if !psd_enter.contains(&k_t) {
                                                merged.push((sl, k_t));
                                            }
                                        }
                                        tight_inact = merged;
                                    }
                                }
                                let mut selected_cands = [0usize; 24];
                                let n_selected = if tight_inact.len() <= 16 {
                                    for (idx, &(_, k)) in tight_inact.iter().enumerate() {
                                        selected_cands[idx] = k;
                                    }
                                    tight_inact.len()
                                } else {
                                    select_tight_inact_candidates(
                                        prob,
                                        &backend.scratch().kkt_ws.pre.a_ineq_norms,
                                        &tight_inact,
                                        &mut selected_cands,
                                    )
                                };
                                for &k in &selected_cands[..n_selected] {
                                    if backend.is_stop_requested() {
                                        return Err(SolveStatus::TimeLimitReached);
                                    }
                                    let swap_key = drop_key.with_inserted(k);
                                    let swap_entry_spec = LazyEntryHintSpec {
                                        kind: RowKind::Dual(k as u32),
                                        allow_exact_1bit: false,
                                    };
                                    let need_rcut = anchor_d0_ok && !matched_rcut_region;
                                    let cq = if !matched_covering_region || need_rcut {
                                        Some((tf.as_slice(), f_normal))
                                    } else {
                                        None
                                    };
                                    let (st_sw, cov_sw, rcut_sw) = classify_candidate_ext(
                                        backend,
                                        swap_key,
                                        None,
                                        Some(&mut lazy_anchor),
                                        cq,
                                        need_rcut,
                                        Some(swap_entry_spec),
                                        None,
                                        false,
                                    )?;
                                    if rcut_sw {
                                        matched_rcut_region = true;
                                    }
                                    if matches!(st_sw, CellState::Region | CellState::Thin)
                                        && cov_sw
                                    {
                                        matched_covering_region = true;
                                        if clean_nondegen_facet {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                RowKind::Inactive(c_u32) => {
                    let c = c_u32 as usize;
                    if let Some((partner, sgn)) = find_active_collinear_partner(
                        params.prob,
                        params.is_psd_or_lp,
                        collinear_eq_ok_flag,
                        cur_key,
                        c,
                    ) {
                        if !params.is_psd_or_lp
                            && sgn == -1
                            && clean_nondegen_facet
                            && !sys.used_qr_protection
                            && (params.prob.rank_eq == 0 || params.prob.max_rhs_ratio <= 1e8)
                        {
                            backend
                                .scratch()
                                .prof
                                .inc_counter(PruneCounter::SparseFarkasPruned);
                            is_clean_outer_boundary = true;
                            continue;
                        }
                        let cand = cur_key.with_removed(partner).with_inserted(c);
                        let mutex_entry_spec = LazyEntryHintSpec {
                            kind: RowKind::Dual(c_u32),
                            allow_exact_1bit: false,
                        };
                        if clean_nondegen_facet {
                            let st = if let Some(pst) = pre_existing_st {
                                debug_assert!(
                                    pf_entry.2 == 2 && cand == ActiveSetKey::U64(pf_entry.0)
                                );
                                pst
                            } else {
                                debug_assert!(
                                    !pre_unvis_1t || cand == ActiveSetKey::U64(pf_entry.0)
                                );
                                let (s, _, _) = classify_candidate_ext(
                                    backend,
                                    cand,
                                    None,
                                    Some(&mut lazy_anchor),
                                    None,
                                    false,
                                    Some(mutex_entry_spec),
                                    None,
                                    pre_unvis_1t,
                                )?;
                                s
                            };
                            if matches!(st, CellState::Region | CellState::Thin) {
                                matched_covering_region = true;
                            } else if matches!(st, CellState::Infeas | CellState::Licq) {
                                is_clean_outer_boundary = true;
                            }
                        } else {
                            if !matched_covering_region {
                                ensure_facet_theta_f(
                                    backend,
                                    &mut lazy_anchor,
                                    &mut theta_f,
                                    &mut cover_0lp_tried,
                                    true,
                                )?;
                            }
                            let need_rcut = anchor_d0_ok && !matched_rcut_region;
                            let cover_q = if !matched_covering_region || need_rcut {
                                theta_f.as_deref().map(|tf| (tf, f_normal))
                            } else {
                                None
                            };
                            let (st, cov, cov_rcut) = classify_candidate_ext(
                                backend,
                                cand,
                                None,
                                Some(&mut lazy_anchor),
                                cover_q,
                                need_rcut,
                                Some(mutex_entry_spec),
                                None,
                                false,
                            )?;
                            if matches!(st, CellState::Region | CellState::Thin) && cov {
                                matched_covering_region = true;
                            }
                            if cov_rcut {
                                matched_rcut_region = true;
                            }
                        }
                        continue;
                    }

                    let add_entry_spec = LazyEntryHintSpec {
                        kind: RowKind::Dual(c_u32),
                        allow_exact_1bit: true,
                    };
                    if cur_len < n_red {
                        let st_add = if let Some(pst) = pre_existing_st {
                            debug_assert!(clean_nondegen_facet && pf_entry.2 == 3);
                            debug_assert_eq!(
                                cur_key.with_inserted(c),
                                ActiveSetKey::U64(pf_entry.0)
                            );
                            pst
                        } else if clean_nondegen_facet {
                            let add_key = cur_key.with_inserted(c);
                            debug_assert!(
                                !pre_unvis_1t || add_key == ActiveSetKey::U64(pf_entry.0)
                            );
                            let (sa, _, _) = classify_candidate_ext(
                                backend,
                                add_key,
                                None,
                                Some(&mut lazy_anchor),
                                None,
                                false,
                                Some(add_entry_spec),
                                None,
                                pre_unvis_1t,
                            )?;
                            if matches!(sa, CellState::Region | CellState::Thin) {
                                matched_covering_region = true;
                            }
                            sa
                        } else {
                            if !matched_covering_region {
                                ensure_facet_theta_f(
                                    backend,
                                    &mut lazy_anchor,
                                    &mut theta_f,
                                    &mut cover_0lp_tried,
                                    true,
                                )?;
                            }
                            let need_rcut = anchor_d0_ok && !matched_rcut_region;
                            let cover_q = if !matched_covering_region || need_rcut {
                                theta_f.as_deref().map(|tf| (tf, f_normal))
                            } else {
                                None
                            };
                            let (sa, cov_add, rcut_add) = classify_candidate_ext(
                                backend,
                                cur_key.with_inserted(c),
                                None,
                                Some(&mut lazy_anchor),
                                cover_q,
                                need_rcut,
                                Some(add_entry_spec),
                                None,
                                false,
                            )?;
                            if matches!(sa, CellState::Region | CellState::Thin) && cov_add {
                                matched_covering_region = true;
                            }
                            if rcut_add {
                                matched_rcut_region = true;
                            }
                            sa
                        };

                        if !matched_covering_region && !st_add.is_expandable() {
                            if cur_len > 0 {
                                let ex_entry_spec = LazyEntryHintSpec {
                                    kind: RowKind::Dual(c_u32),
                                    allow_exact_1bit: false,
                                };
                                let st_add_is_clean_infeas =
                                    matches!(st_add, CellState::Infeas | CellState::Licq);
                                let ex = try_inactive_exchanges_generic(
                                    backend,
                                    cur_key,
                                    sys,
                                    theta_c,
                                    c,
                                    &mut lazy_anchor,
                                    facets,
                                    f_idx,
                                    &mut theta_f,
                                    &mut cover_0lp_tried,
                                    f_normal,
                                    clean_nondegen_facet,
                                    has_copies,
                                    anchor_d0_ok && !matched_rcut_region,
                                    st_add_is_clean_infeas,
                                    st_add == CellState::Licq,
                                    ex_entry_spec,
                                    &mut ex_drops,
                                    &mut ex_cached_v,
                                    &mut ex_dyn_probe_buf,
                                )?;
                                if ex.matched_covering_region {
                                    matched_covering_region = true;
                                }
                                if ex.matched_rcut_region {
                                    matched_rcut_region = true;
                                }
                                if ex.farkas_infeasible
                                    || (clean_nondegen_facet
                                        && st_add_is_clean_infeas
                                        && ex.all_clean_infeas)
                                {
                                    is_clean_outer_boundary = true;
                                }
                            } else if clean_nondegen_facet && st_add == CellState::Infeas {
                                is_clean_outer_boundary = true;
                            }
                        }
                    } else if cur_len == n_red && n_red > 0 {
                        let ex_entry_spec = LazyEntryHintSpec {
                            kind: RowKind::Dual(c_u32),
                            allow_exact_1bit: false,
                        };
                        let ex = try_inactive_exchanges_generic(
                            backend,
                            cur_key,
                            sys,
                            theta_c,
                            c,
                            &mut lazy_anchor,
                            facets,
                            f_idx,
                            &mut theta_f,
                            &mut cover_0lp_tried,
                            f_normal,
                            clean_nondegen_facet,
                            has_copies,
                            anchor_d0_ok && !matched_rcut_region,
                            true,
                            true,
                            ex_entry_spec,
                            &mut ex_drops,
                            &mut ex_cached_v,
                            &mut ex_dyn_probe_buf,
                        )?;
                        if ex.matched_covering_region {
                            matched_covering_region = true;
                        }
                        if ex.matched_rcut_region {
                            matched_rcut_region = true;
                        }
                        if ex.farkas_infeasible || (clean_nondegen_facet && ex.all_clean_infeas) {
                            is_clean_outer_boundary = true;
                        }
                    }
                }
                RowKind::DomainPoly(_) | RowKind::DomainBox(_, _) => {}
            }
        }

        // Coincident hyperplane explicit `(Dual(d), Inactive(c))` pairings and multi-flip subsets.
        if all_kinds.len() >= 2 {
            if !matched_covering_region {
                ensure_facet_theta_f(
                    backend,
                    &mut lazy_anchor,
                    &mut theta_f,
                    &mut cover_0lp_tried,
                    true,
                )?;
            }
            let try_cover_cand = |backend: &mut B,
                                  cand: ActiveSetKey,
                                  lazy_anchor: &mut LazyFacetAnchor<'_, '_, 'raw>,
                                  matched_cov: &mut bool,
                                  matched_rcut: &mut bool|
             -> Result<(), SolveStatus> {
                let need_rcut = anchor_d0_ok && !*matched_rcut;
                let cq = if !*matched_cov || need_rcut {
                    theta_f.as_deref().map(|tf| (tf, f_normal))
                } else {
                    None
                };
                let (st, cov, cov_rcut) = classify_candidate_ext(
                    backend,
                    cand,
                    None,
                    Some(lazy_anchor),
                    cq,
                    need_rcut,
                    None,
                    None,
                    false,
                )?;
                if matches!(st, CellState::Region | CellState::Thin) && cov {
                    *matched_cov = true;
                }
                if cov_rcut {
                    *matched_rcut = true;
                }
                Ok(())
            };
            for &ka in all_kinds.as_slice() {
                if backend.is_stop_requested() {
                    return Err(SolveStatus::TimeLimitReached);
                }
                if let RowKind::Dual(d_u32) = ka {
                    let d = d_u32 as usize;
                    if !cur_key.contains(d) {
                        continue;
                    }
                    for &kb in all_kinds.as_slice() {
                        if backend.is_stop_requested() {
                            return Err(SolveStatus::TimeLimitReached);
                        }
                        if let RowKind::Inactive(c_u32) = kb {
                            let c = c_u32 as usize;
                            if !cur_key.contains(c) {
                                try_cover_cand(
                                    backend,
                                    cur_key.with_removed(d).with_inserted(c),
                                    &mut lazy_anchor,
                                    &mut matched_covering_region,
                                    &mut matched_rcut_region,
                                )?;
                            }
                        }
                    }
                }
            }

            if (2..=4).contains(&all_kinds.len()) {
                let n_k = all_kinds.len();
                for mask in 1usize..(1usize << n_k) {
                    if mask.count_ones() < 2 {
                        continue;
                    }
                    let mut cand = cur_key.clone();
                    let mut valid = true;
                    for (bit, &k_item) in all_kinds.as_slice().iter().enumerate() {
                        if ((mask >> bit) & 1) == 0 {
                            continue;
                        }
                        match k_item {
                            RowKind::Dual(d_u32) => {
                                let d = d_u32 as usize;
                                if cand.contains(d) {
                                    cand = cand.with_removed(d);
                                } else {
                                    valid = false;
                                    break;
                                }
                            }
                            RowKind::Inactive(c_u32) => {
                                let c = c_u32 as usize;
                                if let Some(partner) = backend.params().prob.mutex_partner[c] {
                                    if cand.contains(partner) {
                                        cand = cand.with_removed(partner);
                                    }
                                }
                                cand = cand.with_inserted(c);
                            }
                            _ => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if valid && cand != *cur_key && cand.len() <= n_red {
                        try_cover_cand(
                            backend,
                            cand,
                            &mut lazy_anchor,
                            &mut matched_covering_region,
                            &mut matched_rcut_region,
                        )?;
                    }
                }
            }
        }

        let facet_done = (!has_copies && matched_covering_region)
            || (anchor_d0_ok && matched_rcut_region)
            || is_clean_outer_boundary
            || lazy_anchor.anchor_lp_state == 2;
        if !facet_done && !backend.is_stop_requested() {
            let pre_anchor = if lazy_anchor.anchor_lp_state == 1 {
                theta_f.as_deref()
            } else {
                None
            };
            let t_ray = backend.scratch().prof.start();
            let res = run_outward_ray_rescue_generic(
                backend,
                cur_key,
                theta_c,
                r_c,
                is_region,
                facets,
                f_idx,
                &sys.row_err_norm,
                pre_anchor,
            );
            backend.scratch().prof.stop(PhaseBucket::RayRescue, t_ray);
            res?;
        }
    }
    if !params.is_psd_or_lp {
        backend.scratch().kkt_ws.warm.clear_parent_basis();
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn select_tight_inact_candidates(
    prob: &NormalizedProblem<'_>,
    a_norms: &[f64],
    tight_inact: &[(f64, usize)],
    selected_cands: &mut [usize; 24],
) -> usize {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let mut n_sel = 0usize;
    let mut distinct_a = 0usize;
    // Pass 1: preserve exact original order up to 16 candidates while skipping positively
    // collinear replicas sharing the same `(a_ineq, b_th_ineq)` parametric direction.
    for &(_, k) in tight_inact {
        let a_k = &prob.a_ineq[k * n_red..(k + 1) * n_red];
        let bt_k = &prob.b_th_ineq[k * p_eff..(k + 1) * p_eff];
        let n_k = a_norms[k];
        let mut is_par_a = false;
        let mut is_joint_par = false;
        if n_k > 1e-14 {
            for &p_idx in &selected_cands[..n_sel] {
                let n_p = a_norms[p_idx];
                if !(n_p > 1e-14) {
                    continue;
                }
                let a_p = &prob.a_ineq[p_idx * n_red..(p_idx + 1) * n_red];
                let mut d = 0.0f64;
                for col in 0..n_red {
                    d = fmadd(a_k[col], a_p[col], d);
                }
                if d > (1.0 - 1e-10) * n_k * n_p {
                    is_par_a = true;
                    let scale = n_k / n_p;
                    let bt_p = &prob.b_th_ineq[p_idx * p_eff..(p_idx + 1) * p_eff];
                    let mut diff2 = 0.0f64;
                    let mut ref2 = 0.0f64;
                    for t in 0..p_eff {
                        let dv = bt_k[t] - scale * bt_p[t];
                        diff2 = fmadd(dv, dv, diff2);
                        ref2 = fmadd(bt_k[t], bt_k[t], ref2);
                    }
                    if diff2 <= 1e-12 * (1.0 + ref2) {
                        is_joint_par = true;
                        break;
                    }
                }
            }
        }
        if !is_joint_par {
            selected_cands[n_sel] = k;
            n_sel += 1;
            if !is_par_a {
                distinct_a += 1;
            }
            if n_sel == 16 {
                break;
            }
        }
    }
    // Pass 2: if Pass 1 hit 16 candidates with fewer than 16 distinct `a_ineq` normal directions,
    // append up to 8 additional distinct-direction candidates from the tail without perturbing
    // the exact head ordering.
    if n_sel == 16 && distinct_a < 16 {
        for &(_, k) in tight_inact {
            if selected_cands[..n_sel].contains(&k) {
                continue;
            }
            let a_k = &prob.a_ineq[k * n_red..(k + 1) * n_red];
            let n_k = a_norms[k];
            let is_par_a = n_k > 1e-14
                && selected_cands[..n_sel].iter().any(|&p_idx| {
                    let n_p = a_norms[p_idx];
                    if !(n_p > 1e-14) {
                        return false;
                    }
                    let a_p = &prob.a_ineq[p_idx * n_red..(p_idx + 1) * n_red];
                    let mut d = 0.0f64;
                    for col in 0..n_red {
                        d = fmadd(a_k[col], a_p[col], d);
                    }
                    d > (1.0 - 1e-10) * n_k * n_p
                });
            if !is_par_a {
                selected_cands[n_sel] = k;
                n_sel += 1;
                if n_sel == selected_cands.len() {
                    break;
                }
            }
        }
    }
    n_sel
}

/// Compute coordinatewise magnitude `z_mag` and dense `L_H^T z = u + u_shift` back-solve error
/// `z_backsolve_u_err` at `th_out_slice`. When `sys` holds materialized affine laws (`g_z_red`,
/// `f_z_red`), `z_mag[j] = |g_z_red[j]| + sum_t |f_z_red[j,t] * th_out[t]|` preserves per-column
/// triangular back-solve backward error even when columns cancel to `z_red_out == 0`.
pub(crate) fn compute_z_mag_and_dense_backsolve_u_err(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
    sys: &KktSystem,
    th_out_slice: &[f64],
    z_red_out: &[f64],
    need_backsolve: bool,
    z_mag: &mut [f64],
) -> (f64, f64) {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    debug_assert_eq!(z_mag.len(), n_red);
    if sys.g_z_red.len() == n_red
        && sys.f_z_red.len() == n_red * p_eff
        && th_out_slice.len() == p_eff
    {
        for j in 0..n_red {
            let mut mj = sys.g_z_red[j].abs();
            let fz_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
            for t in 0..p_eff {
                mj = fmadd(fz_row[t].abs(), th_out_slice[t].abs(), mj);
            }
            z_mag[j] = mj;
        }
    } else {
        for j in 0..n_red {
            z_mag[j] = z_red_out[j].abs();
        }
    }
    let z_out_l2 = crate::kkt::overflow_safe_l2(z_mag);
    if !z_out_l2.is_finite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    if !(need_backsolve && !pre.h_red_is_diag) {
        return (z_out_l2, 0.0);
    }
    let eps_au_pad = if pre.whiten_err.valid {
        1.0 + pre.whiten_err.eps_au_max
    } else {
        1.1
    };
    let g_n2 = crate::kkt::higham_gamma_kkt(n_red + 2);
    let z_bs_cheap = g_n2
        * eps_au_pad
        * pre.l_h_fro
        * z_out_l2
        * (1.0 + crate::kkt::higham_gamma_kkt(n_red + 6));
    let z_bs = if z_bs_cheap.is_finite() && z_bs_cheap <= 1e-11 {
        z_bs_cheap
    } else if let Some(lh) = prob.l_h.as_deref() {
        if lh.len() == n_red * n_red {
            let mut lt_stack = [0.0f64; 64];
            let mut lt_heap = Vec::new();
            let lt_z: &mut [f64] = if n_red <= 64 {
                &mut lt_stack[..n_red]
            } else {
                lt_heap.resize(n_red, 0.0);
                &mut lt_heap[..]
            };
            for i in 0..n_red {
                let mut s = 0.0f64;
                for j in i..n_red {
                    s = fmadd(lh[j * n_red + i].abs(), z_mag[j], s);
                }
                lt_z[i] = s;
            }
            let exact = g_n2
                * eps_au_pad
                * crate::kkt::overflow_safe_l2(lt_z)
                * (1.0 + crate::kkt::higham_gamma_kkt(2 * n_red + 6));
            if z_bs_cheap.is_finite() {
                exact.min(z_bs_cheap)
            } else {
                exact
            }
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    (z_out_l2, z_bs)
}

#[cfg(test)]
mod circuit_fail_closed_tests {
    use super::*;
    use crate::graph::{ExplorationCtx, LocalBackend};
    use crate::kkt::evaluate_active_set;
    use crate::kkt_mgs_qr::record_licq_circuit_indices;
    use crate::sinks::CountOnlySink;
    use empqp_core::types::ResourceLimits;
    use empqp_online::OnlineSolver;

    #[test]
    fn test_empty_drops_before_circuit_fail_closed() {
        // 3D strictly convex QP where `cur_key = {0, 1}` (`a_0 = e_0, a_1 = e_1`) and inactive
        // `add_c = 2` (`a_2 = [-1, -1, 1e-12]`) passes `in_span` (`<= 1e-11`) and has negative
        // projection on both active rows (`PrimalSignPruned` empties `drops` ->
        // `drops_empty_before_circ == true`), yet fails the unwhitened Farkas column residual check.
        let raw = crate::tests::make_raw(
            3,
            3,
            1,
            vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            vec![-2.0, -2.0, 0.0],
            vec![0.5, 0.5, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 1e-12],
            vec![0.2, 0.2, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![-1.0],
            vec![1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("valid 3D QP");
        let online = OnlineSolver::from_raw(&raw).expect("valid online solver");
        let limits = ResourceLimits::default();
        let mut ctx =
            ExplorationCtx::new(&prob, &online, 1e-6, true, &limits, Instant::now(), 0, None);
        let cur_key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        let KktEvalResult::Evaluated { sys, cheb, .. } =
            evaluate_active_set(&prob, &cur_key, 1e-6, &mut ctx.kkt_ws, &mut ctx.prof, false)
        else {
            panic!("expected Tier-1 evaluated region for {{0, 1}}");
        };
        assert!(!sys.used_qr_protection);
        ctx.kkt_ws.warm.set_parent_basis(&cur_key, sys.warm_basis());
        crate::kkt_rank1::refresh_parent_cache_from_key(&prob, &cur_key, &mut ctx.kkt_ws);

        let mut sink = CountOnlySink::new();
        let mut backend = LocalBackend {
            ctx: &mut ctx,
            sink: &mut sink,
        };

        // Pre-verify `screen_inactive_add_into` indeed returns `KeepDrops { pruned: 2 }` with empty `drops`.
        let mut chk_drops = SmallDrops::new();
        let code = backend.screen_inactive_add_into(&cur_key, 2, &mut chk_drops, None);
        assert_eq!(code, InactiveAddScreenCode::KeepDrops { pruned: 2 });
        assert!(chk_drops.is_empty());

        let mut facets = FacetBatch::new();
        facets.p = 1;
        facets.n_facets = 1;
        facets.normals = vec![1.0];
        facets.rhs = vec![1.0];
        facets.kinds = vec![RowKind::Inactive(2)];
        facets.touches_dom = vec![false];
        facets.orig_rows = vec![0];
        facets.has_witness = vec![0];
        facets.witnesses = vec![0.0];
        facets.copy_offsets = vec![0, 0];
        let theta_c = cheb.center.to_vec();
        let facet_normal = [1.0f64];
        let hint_spec = LazyEntryHintSpec {
            kind: RowKind::Inactive(2),
            allow_exact_1bit: false,
        };

        // Case 1: `drops_empty_before_circ == true` with `licq_circuit == None`.
        let mut lazy_anchor = LazyFacetAnchor::new(
            &prob,
            &theta_c,
            cheb.radius,
            1e-6,
            true,
            &facets,
            &sys.row_err_norm,
            None,
            0,
            false,
            true,
        );
        let mut theta_f = None;
        let mut cover_0lp = false;
        let mut drops = SmallDrops::new();
        let mut cached_v = SmallV::empty();
        let mut dyn_probe_buf = Vec::new();
        let ex_none = try_inactive_exchanges_generic(
            &mut backend,
            &cur_key,
            &sys,
            &theta_c,
            2,
            &mut lazy_anchor,
            &facets,
            0,
            &mut theta_f,
            &mut cover_0lp,
            &facet_normal,
            true,
            false,
            false,
            false,
            false,
            hint_spec,
            &mut drops,
            &mut cached_v,
            &mut dyn_probe_buf,
        )
        .expect("try_inactive_exchanges_generic (licq_circuit = None)");
        assert!(
            !ex_none.all_clean_infeas && !ex_none.farkas_infeasible,
            "drops_empty_before_circ with licq_circuit=None must fail closed to all_clean_infeas=false"
        );

        // Case 2: `drops_empty_before_circ == true` with `licq_circuit == Some({0, 1, 2})`.
        {
            let sc = backend.scratch();
            assert!(record_licq_circuit_indices(
                &mut sc.kkt_ws.cache.licq_circuits64,
                &mut sc.kkt_ws.cache.licq_circuits_compact,
                prob.m_ineq,
                &[0, 1, 2],
            )
            .is_some());
        }
        let mut lazy_anchor2 = LazyFacetAnchor::new(
            &prob,
            &theta_c,
            cheb.radius,
            1e-6,
            true,
            &facets,
            &sys.row_err_norm,
            None,
            0,
            false,
            true,
        );
        let mut theta_f2 = None;
        let mut cover_0lp2 = false;
        let ex_some = try_inactive_exchanges_generic(
            &mut backend,
            &cur_key,
            &sys,
            &theta_c,
            2,
            &mut lazy_anchor2,
            &facets,
            0,
            &mut theta_f2,
            &mut cover_0lp2,
            &facet_normal,
            true,
            false,
            false,
            false,
            true,
            hint_spec,
            &mut drops,
            &mut cached_v,
            &mut dyn_probe_buf,
        )
        .expect("try_inactive_exchanges_generic (licq_circuit = Some)");
        assert!(
            !ex_some.all_clean_infeas && !ex_some.farkas_infeasible,
            "drops_empty_before_circ with licq_circuit=Some must fail closed to all_clean_infeas=false"
        );
    }
}
