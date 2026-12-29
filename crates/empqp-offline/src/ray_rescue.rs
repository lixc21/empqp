//! Outward-only degenerate ray rescue and outer-domain boundary certification across unmatched facets.
//!
//! # Architectural Boundary
//! Resolves critical-region facets that remain uncovered after clean 1-add, 1-drop, and 1-exchange
//! active-set transitions while strictly enforcing outward-only probing (`delta >= r_cut`, so
//! `inward_probes == 0`). Combines zero-LP projection anchors, `(p - 1)`-dimensional facet Chebyshev
//! LPs, outward geometric-ladder online QP probes with Caratheodory active-set extraction, an `O(m)`
//! pure-parameter parallel halfspace screen, and a lifted `(n_red + p_eff + 1)`-dimensional
//! outer-halfspace Chebyshev radius upper-bound LP.
//!
//! # Primary Types & Entry Points
//! - [`RescueWorkspace`]: Reusable Dual-Simplex LP and scratch buffers eliminating per-rescue heap allocations.
//! - [`OuterHalfspaceCert`]: Certified sub-cutoff certificate or interior witness from outer-halfspace screening.
//! - [`run_outward_ray_rescue_generic`], [`solve_outer_halfspace_cheb_lp`], & [`solve_facet_chebyshev_anchor_lp`]:
//!   Shared single-thread and multi-thread rescue and boundary certification routines.

use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::eft::eft_dot_value;
use empqp_core::linalg::{neumaier_dot, neumaier_dot_with_err, pivoted_qr, qr_solve_ls};
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{ActiveSetKey, MpqpRawView, ProblemClass, SolveStatus};
use empqp_online::OnlineStatus;

use crate::graph::{
    canonicalize_key_only, classify_candidate_with_cover_rcut, key_from_orig_active_map,
    key_from_tight_at_raw, ExplorationCtx, GraphBackend,
};
use crate::graph_expand::{
    canonicalize_cand, classify_candidate_cover_rcut_direct, eval_rows_cover_pair,
    with_mapped_sym_theta_pair,
};
use crate::kkt_cover::rebuild_kkt_for_cover;
use crate::minrep::{FacetBatch, MinimalFacet};
use crate::psd::extract_canonical_psd_keys_from_online;
use crate::visited::{hash_active_set_key, CellState};

const MAX_OUTER_CUTS: usize = 64;
const MAX_PROBE_REGIONS: usize = 64;

#[derive(Clone, Debug)]
pub(crate) struct OuterCut {
    pub a: Vec<f64>,
    pub b: f64,
    pub r_upper: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct ProbeRegionEntry {
    pub raw_key: ActiveSetKey,
    pub sym_elem_idx: usize,
    pub a_rows: Vec<f64>,
    pub b_rhs: Vec<f64>,
    pub row_err: Vec<f64>,
}

/// Reusable scratch buffers and Dual-Simplex solver for facet anchor and outer-halfspace LPs.
#[derive(Clone, Debug, Default)]
pub(crate) struct RescueWorkspace {
    pub lp: DualSimplexLp,
    pub a_buf: Vec<f64>,
    pub b_buf: Vec<f64>,
    pub c_buf: Vec<f64>,
    pub col_buf: Vec<f64>,
    pub y_pos_buf: Vec<f64>,
    pub theta_norm_buf: Vec<f64>,
    pub theta_orig_buf: Vec<f64>,
    pub orig_active_buf: Vec<usize>,
    pub cached_prob_id: u64,
    pub outer_cuts: Vec<OuterCut>,
    pub probe_regions: Vec<ProbeRegionEntry>,
    pub probe_rejected: Vec<ActiveSetKey>,
}

impl RescueWorkspace {
    /// Drop all per-problem cached cuts/regions (and release capacity) on problem switch,
    /// domain-decomp leaf switch, or memory-pressure eviction.
    #[inline]
    pub fn clear_caches(&mut self) {
        self.outer_cuts.clear();
        self.outer_cuts.shrink_to_fit();
        self.probe_regions.clear();
        self.probe_regions.shrink_to_fit();
        self.probe_rejected.clear();
        self.probe_rejected.shrink_to_fit();
        self.cached_prob_id = 0;
    }

    #[inline]
    pub fn sync_outer_cuts(&mut self, prob: &NormalizedProblem<'_>) {
        if self.cached_prob_id != prob.instance_id {
            self.clear_caches();
            self.cached_prob_id = prob.instance_id;
        }
    }

    pub fn push_outer_cut(
        &mut self,
        prob: &NormalizedProblem<'_>,
        a_j: &[f64],
        b_j: f64,
        r_upper: f64,
    ) {
        self.sync_outer_cuts(prob);
        let r_u = r_upper.max(0.0);
        if !r_u.is_finite() || !b_j.is_finite() {
            return;
        }
        // Skip if an existing cached cut already dominates `(a_j, b_j, r_u)`.
        for c in &self.outer_cuts {
            if c.a.len() == a_j.len() {
                let mut l1 = 0.0f64;
                for t in 0..a_j.len() {
                    l1 += (c.a[t] - a_j[t]).abs();
                }
                if c.r_upper + ((c.b - b_j) + l1).max(0.0) <= r_u + 1e-12 {
                    return;
                }
            }
        }
        if self.outer_cuts.len() >= MAX_OUTER_CUTS {
            self.outer_cuts.remove(0);
        }
        self.outer_cuts.push(OuterCut {
            a: a_j.to_vec(),
            b: b_j,
            r_upper: r_u,
        });
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let cuts_bytes: usize = self
            .outer_cuts
            .iter()
            .map(|c| std::mem::size_of::<OuterCut>() + c.a.capacity() * std::mem::size_of::<f64>())
            .sum();
        let probe_bytes: usize = self
            .probe_regions
            .iter()
            .map(|e| {
                std::mem::size_of::<ProbeRegionEntry>()
                    + (e.a_rows.capacity() + e.b_rhs.capacity() + e.row_err.capacity())
                        * std::mem::size_of::<f64>()
            })
            .sum();
        (self.a_buf.capacity()
            + self.b_buf.capacity()
            + self.c_buf.capacity()
            + self.col_buf.capacity()
            + self.y_pos_buf.capacity()
            + self.theta_norm_buf.capacity()
            + self.theta_orig_buf.capacity())
            * std::mem::size_of::<f64>()
            + self.orig_active_buf.capacity() * std::mem::size_of::<usize>()
            + self.probe_rejected.capacity() * std::mem::size_of::<ActiveSetKey>()
            + cuts_bytes
            + probe_bytes
    }
}

#[derive(Clone, Debug)]
pub(crate) enum FacetAnchorOutcome {
    Anchor(Vec<f64>),
    ZeroMeasureOrRedundant,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ProbeOutcome {
    HitRegion { covers_facet: bool },
    HitThinOrNonRegion,
    PrimalInfeasible,
    OutOfK,
}

#[derive(Clone, Debug)]
pub(crate) enum OuterHalfspaceCert {
    CertifiedBelowCut,
    Witness { theta_w: Vec<f64>, r_opt: f64 },
    Uncertified,
}

/// Dual stationarity scale `s_d = 1 + ||H||_inf + ||f + F_th * theta_orig||_inf`.
pub(crate) fn compute_dual_scale_orig(raw: MpqpRawView<'_>, theta_orig: &[f64]) -> f64 {
    let n = raw.n;
    let p = raw.p;
    let mut h_inf = 0.0f64;
    for i in 0..n {
        let row_l1: f64 = (0..n).map(|j| raw.h_sym(i, j).abs()).sum();
        h_inf = h_inf.max(row_l1);
    }
    let mut lin_inf = 0.0f64;
    for i in 0..n {
        let ci = raw.f[i] + eft_dot_value(&raw.f_th[i * p..(i + 1) * p], theta_orig);
        lin_inf = lin_inf.max(ci.abs());
    }
    1.0 + h_inf + lin_inf
}

pub(crate) fn compute_facet_anchor_0lp(
    prob: &NormalizedProblem<'_>,
    theta_c: &[f64],
    r_c: f64,
    r_cut: f64,
    facets: &FacetBatch,
    f_idx: usize,
) -> Option<Vec<f64>> {
    let margin = (2.0 * r_cut).min(0.25 * r_c).max(1e-10);
    compute_facet_point_with_margin_0lp(prob, theta_c, facets, f_idx, margin)
}

pub(crate) fn compute_facet_cover_point_0lp(
    prob: &NormalizedProblem<'_>,
    theta_c: &[f64],
    r_c: f64,
    r_cut: f64,
    facets: &FacetBatch,
    f_idx: usize,
) -> Option<Vec<f64>> {
    compute_facet_anchor_0lp(prob, theta_c, r_c, r_cut, facets, f_idx).or_else(|| {
        let margin = (0.05 * r_cut).min(0.05 * r_c).max(1e-11);
        compute_facet_point_with_margin_0lp(prob, theta_c, facets, f_idx, margin)
    })
}

fn worst_constraint_on_facet(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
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
        if (neumaier_dot(row, a_j) - 1.0).abs() <= 1e-12 && (prob.b_th_norm[c] - b_j).abs() <= 1e-9
        {
            continue;
        }
        let s = prob.b_th_norm[c] - neumaier_dot(row, pt);
        if s < min_slack {
            min_slack = s;
            worst_normal.copy_from_slice(row);
        }
    }
    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        let row = facets.normal(k);
        let s = facets.rhs[k] - neumaier_dot(row, pt);
        if s < min_slack {
            min_slack = s;
            worst_normal.copy_from_slice(row);
        }
    }
    min_slack
}

fn facet_line_feasible_interval(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    f_idx: usize,
    pt: &[f64],
    dir: &[f64],
) -> Option<(f64, f64)> {
    let p = prob.p_eff;
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];
    let mut t_lo = f64::NEG_INFINITY;
    let mut t_hi = f64::INFINITY;

    let mut update = |slack: f64, denom: f64| -> bool {
        if denom > 1e-12 {
            t_hi = t_hi.min(slack / denom);
        } else if denom < -1e-12 {
            t_lo = t_lo.max(slack / denom);
        } else if slack <= 0.0 {
            return false;
        }
        t_lo < t_hi
    };

    for d in 0..p {
        if !update(1.0 - pt[d], dir[d]) || !update(1.0 + pt[d], -dir[d]) {
            return None;
        }
    }
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p..(c + 1) * p];
        if (neumaier_dot(row, a_j) - 1.0).abs() <= 1e-12 && (prob.b_th_norm[c] - b_j).abs() <= 1e-9
        {
            continue;
        }
        if !update(
            prob.b_th_norm[c] - neumaier_dot(row, pt),
            neumaier_dot(row, dir),
        ) {
            return None;
        }
    }
    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        let row = facets.normal(k);
        if !update(
            facets.rhs[k] - neumaier_dot(row, pt),
            neumaier_dot(row, dir),
        ) {
            return None;
        }
    }
    if t_lo.is_finite() && t_hi.is_finite() && t_lo < t_hi {
        Some((t_lo, t_hi))
    } else {
        None
    }
}

fn compute_facet_point_with_margin_0lp(
    prob: &NormalizedProblem<'_>,
    theta_c: &[f64],
    facets: &FacetBatch,
    f_idx: usize,
    margin: f64,
) -> Option<Vec<f64>> {
    let p = prob.p_eff;
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];
    let dist = b_j - neumaier_dot(a_j, theta_c);

    // 7 scratch vectors (`anchor`, `p_proj`, `best_pt`, `cur_pt`, `worst_n`, `alt_worst`, `dir`)
    // backed by stack storage for `p <= 32`, spilling to a single heap `Vec` only for `p > 32`.
    let mut stack_buf = [0.0f64; 224];
    let mut heap_buf = Vec::new();
    let buf: &mut [f64] = if p <= 32 {
        &mut stack_buf[..7 * p]
    } else {
        heap_buf.resize(7 * p, 0.0);
        &mut heap_buf[..]
    };
    let (anchor, rest) = buf.split_at_mut(p);
    let (p_proj, rest) = rest.split_at_mut(p);
    let (best_pt, rest) = rest.split_at_mut(p);
    let (cur_pt, rest) = rest.split_at_mut(p);
    let (worst_n, rest) = rest.split_at_mut(p);
    let (alt_worst, dir) = rest.split_at_mut(p);

    // Try witness convexity point FIRST (even on copied/split facets) before orthogonal projection.
    let mut has_anchor = false;
    if let Some(theta_w) = facets.witness(f_idx) {
        let v_w = neumaier_dot(a_j, theta_w) - b_j;
        if dist.is_finite() && v_w.is_finite() && dist > 0.0 && v_w > 0.0 {
            let t = dist / (dist + v_w);
            for j in 0..p {
                anchor[j] = (1.0 - t) * theta_c[j] + t * theta_w[j];
            }
            if is_strictly_interior_on_facet(prob, facets, f_idx, anchor, margin) {
                return Some(anchor.to_vec());
            }
            has_anchor = true;
        }
    }

    for j in 0..p {
        p_proj[j] = fmadd(dist, a_j[j], theta_c[j]);
    }
    if is_strictly_interior_on_facet(prob, facets, f_idx, p_proj, margin) {
        return Some(p_proj.to_vec());
    }

    if p <= 1 {
        if margin > 1e-10 {
            if has_anchor && is_strictly_interior_on_facet(prob, facets, f_idx, anchor, 1e-10) {
                return Some(anchor.to_vec());
            }
            if is_strictly_interior_on_facet(prob, facets, f_idx, p_proj, 1e-10) {
                return Some(p_proj.to_vec());
            }
        }
        return None;
    }

    let mut best_slack = worst_constraint_on_facet(prob, facets, f_idx, p_proj, worst_n);
    best_pt.copy_from_slice(p_proj);
    cur_pt.copy_from_slice(p_proj);
    if has_anchor {
        let s_anchor = worst_constraint_on_facet(prob, facets, f_idx, anchor, alt_worst);
        if s_anchor > best_slack {
            best_slack = s_anchor;
            best_pt.copy_from_slice(anchor);
            cur_pt.copy_from_slice(anchor);
            worst_n.copy_from_slice(alt_worst);
        }
    }

    // Two zero-LP tangent-projected chord-bisection steps along the facet hyperplane `a_j^T x = b_j`.
    for _ in 0..2 {
        let alpha = neumaier_dot(worst_n, a_j);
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
        let Some((t_lo, t_hi)) = facet_line_feasible_interval(prob, facets, f_idx, cur_pt, dir)
        else {
            break;
        };
        let t_mid = 0.5 * (t_lo + t_hi);
        for d in 0..p {
            cur_pt[d] = fmadd(t_mid, dir[d], cur_pt[d]);
        }
        let corr = b_j - neumaier_dot(a_j, cur_pt);
        for d in 0..p {
            cur_pt[d] = fmadd(corr, a_j[d], cur_pt[d]);
        }
        let s_new = worst_constraint_on_facet(prob, facets, f_idx, cur_pt, worst_n);
        if s_new > margin && is_strictly_interior_on_facet(prob, facets, f_idx, cur_pt, margin) {
            return Some(cur_pt.to_vec());
        }
        if s_new > best_slack {
            best_slack = s_new;
            best_pt.copy_from_slice(cur_pt);
        }
    }

    if margin > 1e-10
        && best_slack > 1e-10
        && is_strictly_interior_on_facet(prob, facets, f_idx, best_pt, 1e-10)
    {
        Some(best_pt.to_vec())
    } else {
        None
    }
}

/// Outward-only degenerate ray rescue shared between single-thread (`graph.rs`) and multi-thread (`mt.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_outward_ray_rescue_generic<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    theta_c: &[f64],
    r_c: f64,
    is_region: bool,
    facets: &FacetBatch,
    f_idx: usize,
    row_err_norm: &[f64],
    precomputed_anchor: Option<&[f64]>,
) -> Result<(), SolveStatus> {
    if backend.is_stop_requested() {
        return Ok(());
    }
    backend.check_periodic_limits()?;
    backend.scratch().diag.n_ray_rescues += 1;

    let params = backend.params();
    let p = params.prob.p_eff;
    let r_cut = params.r_cut;
    let deadline = params.deadline;
    let a_j = facets.normal(f_idx);
    let b_j = facets.rhs[f_idx];

    {
        let sc = backend.scratch();
        sc.kkt_ws.rescue.sync_outer_cuts(params.prob);
        if certify_facet_is_outer_domain_boundary(
            params.prob,
            &sc.kkt_ws.pre.a_ineq_norms,
            &sc.kkt_ws.pre.b_th_ineq_norms,
            &sc.kkt_ws.rescue.outer_cuts,
            a_j,
            b_j,
            r_cut,
        ) {
            return Ok(());
        }
    }

    let (theta_f_opt, delta_max) = if let Some(pre_pt) = precomputed_anchor {
        let d_pre = ray_dist_to_k_boundary_prob(params.prob, pre_pt, a_j);
        (Some(pre_pt.to_vec()), d_pre)
    } else {
        match compute_facet_anchor_0lp(params.prob, theta_c, r_c, r_cut, facets, f_idx) {
            Some(pt0) => {
                let d0 = ray_dist_to_k_boundary_prob(params.prob, &pt0, a_j);
                if d0.is_finite() && d0 >= 2.0 * r_cut {
                    (Some(pt0), d0)
                } else {
                    let anc_out = {
                        let sc = backend.scratch();
                        sc.diag.facet_anchor_lp_fallbacks += 1;
                        solve_facet_chebyshev_anchor_lp_certified(
                            params.prob,
                            facets,
                            f_idx,
                            Some(row_err_norm),
                            is_region,
                            r_c,
                            r_cut,
                            deadline,
                            &mut sc.kkt_ws.rescue,
                        )?
                    };
                    match anc_out {
                        FacetAnchorOutcome::ZeroMeasureOrRedundant => return Ok(()),
                        FacetAnchorOutcome::Anchor(pt_lp) => {
                            let d_lp = ray_dist_to_k_boundary_prob(params.prob, &pt_lp, a_j);
                            if d_lp.is_finite() && (!d0.is_finite() || d_lp > d0) {
                                (Some(pt_lp), d_lp)
                            } else {
                                (Some(pt0), d0)
                            }
                        }
                        FacetAnchorOutcome::Unknown => (Some(pt0), d0),
                    }
                }
            }
            None => {
                let anc_out = {
                    let sc = backend.scratch();
                    sc.diag.facet_anchor_lp_fallbacks += 1;
                    solve_facet_chebyshev_anchor_lp_certified(
                        params.prob,
                        facets,
                        f_idx,
                        Some(row_err_norm),
                        is_region,
                        r_c,
                        r_cut,
                        deadline,
                        &mut sc.kkt_ws.rescue,
                    )?
                };
                match anc_out {
                    FacetAnchorOutcome::ZeroMeasureOrRedundant => return Ok(()),
                    FacetAnchorOutcome::Anchor(pt_lp) => {
                        let d_lp = ray_dist_to_k_boundary_prob(params.prob, &pt_lp, a_j);
                        (Some(pt_lp), d_lp)
                    }
                    FacetAnchorOutcome::Unknown => (None, 0.0),
                }
            }
        }
    };

    let mut found_any_region = false;
    let mut saw_persistent_num_err = false;
    let mut unresolved_opt_delta: Option<f64> = None;
    let mut short_1d_exit = !delta_max.is_finite() || delta_max <= 2.0 * r_cut * (1.0 + 1e-6);

    if let Some(ref theta_f) = theta_f_opt {
        if delta_max.is_finite() && delta_max >= r_cut {
            const MAX_LADDER_STEPS: usize = 8;
            let mut schedule = [0.0f64; MAX_LADDER_STEPS + 1];
            let mut sched_len = 0usize;
            let mut d = r_cut;
            while d <= delta_max && sched_len < MAX_LADDER_STEPS {
                schedule[sched_len] = d;
                sched_len += 1;
                d *= 10.0;
            }
            let delta_term = delta_max - r_cut;
            let last_d = if sched_len > 0 {
                schedule[sched_len - 1]
            } else {
                0.0
            };
            if delta_term >= r_cut && delta_term > last_d + 0.25 * r_cut {
                schedule[sched_len] = delta_term;
                sched_len += 1;
            }

            let mut prev_delta = 0.0f64;
            let mut prev_outcome: Option<ProbeOutcome> = None;

            for (step_idx, &delta) in schedule[..sched_len].iter().enumerate() {
                if backend.is_stop_requested() {
                    break;
                }
                let outcome = probe_ray_point_generic(
                    backend,
                    cur_key,
                    theta_f,
                    a_j,
                    delta,
                    p,
                    true,
                    false,
                    &mut found_any_region,
                    &mut saw_persistent_num_err,
                    &mut unresolved_opt_delta,
                )?;

                if step_idx == 0 {
                    match outcome {
                        ProbeOutcome::HitRegion { .. } => break,
                        ProbeOutcome::PrimalInfeasible | ProbeOutcome::OutOfK => {
                            short_1d_exit = true;
                            break;
                        }
                        ProbeOutcome::HitThinOrNonRegion => {}
                    }
                } else if matches!(prev_outcome, Some(ProbeOutcome::HitThinOrNonRegion)) {
                    match &outcome {
                        ProbeOutcome::HitRegion { covers_facet } => {
                            if !*covers_facet {
                                let _ = bisect_bracket_generic(
                                    backend,
                                    cur_key,
                                    theta_f,
                                    a_j,
                                    prev_delta,
                                    delta,
                                    p,
                                    &mut found_any_region,
                                    &mut saw_persistent_num_err,
                                    &mut unresolved_opt_delta,
                                )?;
                            }
                            break;
                        }
                        ProbeOutcome::PrimalInfeasible | ProbeOutcome::OutOfK => {
                            let mut infeas_hi = delta;
                            let stop_w = if saw_persistent_num_err {
                                0.5 * r_cut
                            } else {
                                2.0 * r_cut
                            };
                            if delta - prev_delta > stop_w {
                                infeas_hi = bisect_bracket_generic(
                                    backend,
                                    cur_key,
                                    theta_f,
                                    a_j,
                                    prev_delta,
                                    delta,
                                    p,
                                    &mut found_any_region,
                                    &mut saw_persistent_num_err,
                                    &mut unresolved_opt_delta,
                                )?;
                            }
                            if infeas_hi <= 2.0 * r_cut * (1.0 + 1e-6) {
                                short_1d_exit = true;
                            }
                            break;
                        }
                        ProbeOutcome::HitThinOrNonRegion => {}
                    }
                }

                if matches!(
                    outcome,
                    ProbeOutcome::PrimalInfeasible | ProbeOutcome::OutOfK
                ) {
                    break;
                }
                prev_delta = delta;
                prev_outcome = Some(outcome);
            }
        }
    }

    // Only when the entire 1D fast ladder failed to find any region on a PSD/mpLP problem and
    // observed an unresolved optimal probe do we pay for canonical PSD key extraction on the
    // deepest unresolved point (0 overhead on all normal facets resolved by the fast ladder).
    if !found_any_region && !backend.is_stop_requested() && params.is_psd_or_lp {
        if let (Some(theta_f), Some(d_unres)) = (theta_f_opt.as_ref(), unresolved_opt_delta) {
            let mut still_unres: Option<f64> = None;
            let _ = probe_ray_point_generic(
                backend,
                cur_key,
                theta_f,
                a_j,
                d_unres,
                p,
                true,
                true,
                &mut found_any_region,
                &mut saw_persistent_num_err,
                &mut still_unres,
            )?;
            unresolved_opt_delta = still_unres;
        }
    }

    // When the 1D normal ray exited within `<= 2 * r_cut`, hit persistent numerical error, or
    // returned an unresolved PSD/mpLP optimal probe without finding a region, screen pure-parameter
    // parallel boundaries in O(m) and fall back to the lifted `(n_red + p_eff + 1)` outer-halfspace
    // Chebyshev LP.
    if !found_any_region
        && !backend.is_stop_requested()
        && (saw_persistent_num_err
            || (params.is_psd_or_lp && unresolved_opt_delta.is_some())
            || (short_1d_exit && p >= 2))
    {
        let outer_cert = {
            let sc = backend.scratch();
            solve_outer_halfspace_cheb_lp(
                params.prob,
                &sc.kkt_ws.pre.a_ineq_norms,
                &sc.kkt_ws.pre.b_th_ineq_norms,
                a_j,
                b_j,
                r_cut,
                deadline,
                &mut sc.kkt_ws.rescue,
            )?
        };
        match outer_cert {
            OuterHalfspaceCert::CertifiedBelowCut => {
                saw_persistent_num_err = false;
                unresolved_opt_delta = None;
            }
            OuterHalfspaceCert::Witness { theta_w, r_opt } => {
                let d_w = (neumaier_dot(a_j, &theta_w) - b_j).max(r_cut);
                let mut stack_base = [0.0f64; 32];
                let mut heap_base = Vec::new();
                let base_w: &mut [f64] = if p <= 32 {
                    &mut stack_base[..p]
                } else {
                    heap_base.resize(p, 0.0);
                    &mut heap_base[..]
                };
                for j in 0..p {
                    base_w[j] = fmadd(-d_w, a_j[j], theta_w[j]);
                }
                let _ = probe_ray_point_generic(
                    backend,
                    cur_key,
                    base_w,
                    a_j,
                    d_w,
                    p,
                    false,
                    true,
                    &mut found_any_region,
                    &mut saw_persistent_num_err,
                    &mut unresolved_opt_delta,
                )?;
                if !found_any_region && r_opt > r_cut && !backend.is_stop_requested() {
                    let _ = probe_ray_point_generic(
                        backend,
                        cur_key,
                        base_w,
                        a_j,
                        d_w + 0.5 * r_opt,
                        p,
                        false,
                        true,
                        &mut found_any_region,
                        &mut saw_persistent_num_err,
                        &mut unresolved_opt_delta,
                    )?;
                }
            }
            OuterHalfspaceCert::Uncertified => {}
        }
    }

    if !found_any_region && !backend.is_stop_requested() {
        if saw_persistent_num_err {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            return Err(SolveStatus::NumericalError {
                reason: "outward ray rescue OnlineSolver failed numerically after cold-start retry"
                    .to_string(),
            });
        }
        if params.is_psd_or_lp && unresolved_opt_delta.is_some() {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            return Err(SolveStatus::NumericalError {
                reason: "outward ray rescue optimal probe yielded no canonical region or certified thin cell"
                    .to_string(),
            });
        }
    }
    Ok(())
}

/// Fast `O(m)` pure-parameter parallel halfspace + certified outer-cut cache check certifying
/// `r_upper < r_cut` over `[-1, 1]^{p_eff}` before building the outer-halfspace LP.
fn certify_facet_is_outer_domain_boundary(
    prob: &NormalizedProblem<'_>,
    a_ineq_norms: &[f64],
    b_th_ineq_norms: &[f64],
    outer_cuts: &[OuterCut],
    a_j: &[f64],
    b_j: f64,
    r_cut: f64,
) -> bool {
    let p_eff = prob.p_eff;
    if p_eff == 0 || a_j.len() != p_eff {
        return false;
    }

    // 1. Unit box faces `+-theta_t <= 1`.
    let a_l1: f64 = a_j.iter().map(|v| v.abs()).sum();
    for t in 0..p_eff {
        for sgn in [1.0f64, -1.0f64] {
            let dot = sgn * a_j[t];
            if dot > 0.999 {
                let l1_diff = (a_l1 - a_j[t].abs()) + (sgn - a_j[t]).abs();
                let r_ub = ((1.0 - b_j) + l1_diff + 8e-15) * 0.5;
                if r_ub < r_cut {
                    return true;
                }
            }
        }
    }

    // 2. Explicit parameter domain polytope rows `a_th_norm[c]^T theta <= b_th_norm[c]`.
    for c_idx in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c_idx * p_eff..(c_idx + 1) * p_eff];
        let rhs = prob.b_th_norm[c_idx];
        let mut dot = 0.0f64;
        let mut l1_diff = 0.0f64;
        for t in 0..p_eff {
            dot = fmadd(row[t], a_j[t], dot);
            l1_diff += (row[t] - a_j[t]).abs();
        }
        if dot > 0.999 {
            let pad = 8e-15 * (1.0 + rhs.abs());
            let r_ub = ((rhs - b_j) + l1_diff + pad) * 0.5;
            if r_ub < r_cut {
                return true;
            }
        }
    }

    // 3. Pure-parameter problem inequalities (`||a_ineq[i]||_2 == 0`, `-b_th_ineq[i]^T theta <= b_ineq[i]`).
    if a_ineq_norms.len() == prob.m_ineq && b_th_ineq_norms.len() == prob.m_ineq {
        for i in 0..prob.m_ineq {
            if a_ineq_norms[i] > 0.0 {
                continue;
            }
            let nrm = b_th_ineq_norms[i];
            if nrm <= 1e-14 || !nrm.is_finite() {
                continue;
            }
            let inv_nrm = 1.0 / nrm;
            let b_hat = prob.b_ineq[i] * inv_nrm;
            let bth_row = &prob.b_th_ineq[i * p_eff..(i + 1) * p_eff];
            let mut dot = 0.0f64;
            let mut l1_diff = 0.0f64;
            for t in 0..p_eff {
                let n_hat_t = -bth_row[t] * inv_nrm;
                dot = fmadd(n_hat_t, a_j[t], dot);
                l1_diff += (n_hat_t - a_j[t]).abs();
            }
            if dot > 0.999 {
                let pad = 8e-15 * (1.0 + b_hat.abs());
                let r_ub = ((b_hat - b_j) + l1_diff + pad) / (1.0 + dot);
                if r_ub < r_cut {
                    return true;
                }
            }
        }
    }

    // 4. Exact geometric reuse of previously certified outer halfspace upper bounds:
    //    any ball `B(theta_c, r) <= Theta_feas cap K_norm` in `{a_j^T theta >= b_j}` yields a
    //    ball of radius `r' = r - max(0, (b_prev - b_j) + ||a_prev - a_j||_1)` feasible for the
    //    cached LP `(a_prev, b_prev)`, so `r <= r_upper_prev + max(0, (b_prev - b_j) + l1_diff)`.
    for cut in outer_cuts {
        if cut.a.len() != p_eff {
            continue;
        }
        let mut l1_diff = 0.0f64;
        for t in 0..p_eff {
            l1_diff += (cut.a[t] - a_j[t]).abs();
        }
        let pad = 8e-15 * (1.0 + cut.b.abs() + b_j.abs() + p_eff as f64);
        let delta = ((cut.b - b_j) + l1_diff + pad).max(0.0);
        if cut.r_upper + delta < r_cut {
            return true;
        }
    }

    false
}

/// Shared weak-duality upper-bound evaluator for Chebyshev-radius LPs over `theta in [-1, 1]^p`
/// and `r in [0, 2]`, with optional per-row RHS error padding `row_eps_opt`.
/// Returns `Some(r_upper_certified)` when weak duality proves `r <= r_cap` (or `< r_cap` if `strict_less`).
#[allow(clippy::too_many_arguments)]
fn eval_lp_weak_duality_bound(
    a_buf: &[f64],
    b_buf: &[f64],
    y_pos: &[f64],
    row_eps_opt: Option<&[f64]>,
    th_col_start: usize,
    p_eff: usize,
    d: usize,
    r_col: usize,
    status: LpStatus,
    r_cap: f64,
    strict_less: bool,
    col_buf: &mut Vec<f64>,
) -> Option<f64> {
    let m_lp = b_buf.len();
    col_buf.resize(m_lp, 0.0);
    let mut th_err_l1 = 0.0f64;
    for t in 0..p_eff {
        for r in 0..m_lp {
            col_buf[r] = a_buf[r * d + (th_col_start + t)];
        }
        let (dot, err) = neumaier_dot_with_err(col_buf, y_pos);
        th_err_l1 += dot.abs() + err;
    }
    for r in 0..m_lp {
        col_buf[r] = a_buf[r * d + r_col];
    }
    let (yr_dot, yr_err) = neumaier_dot_with_err(col_buf, y_pos);
    let (yb_dot, yb_err) = neumaier_dot_with_err(b_buf, y_pos);
    let y_eps_ub = if let Some(row_eps) = row_eps_opt {
        let mut s = 0.0f64;
        for r in 0..m_lp {
            let yv = y_pos[r];
            if yv > 0.0 {
                s = fmadd(yv, row_eps[r], s);
            }
        }
        s * (1.0 + 4.0 * ((m_lp + 2) as f64) * f64::EPSILON)
    } else {
        0.0
    };
    let rhs_ub = yb_dot + yb_err + y_eps_ub + th_err_l1;
    let denom = yr_dot - yr_err;
    if status == LpStatus::Infeasible && rhs_ub + (-denom).max(0.0) * 2.0 < 0.0 {
        return Some(0.0);
    }
    if denom > 1e-6 && rhs_ub.is_finite() {
        let r_upper = rhs_ub / denom;
        let ok = if strict_less {
            r_upper < r_cap
        } else {
            r_upper <= r_cap
        };
        if ok {
            return Some(r_upper.max(0.0));
        }
    }
    None
}

/// Rigorous weak-duality check on `y_pos >= 0` for the lifted outer-halfspace Chebyshev LP.
/// Returns `Some(r_upper_certified)` strictly below `r_cut` on certified proof.
#[allow(clippy::too_many_arguments)]
fn check_outer_weak_duality(
    a_buf: &[f64],
    b_buf: &[f64],
    y_pos: &[f64],
    n_red: usize,
    p_eff: usize,
    d: usize,
    r_col: usize,
    status: LpStatus,
    r_cut: f64,
    col_buf: &mut Vec<f64>,
) -> Option<f64> {
    let m_lp = b_buf.len();
    col_buf.resize(m_lp, 0.0);
    for col in 0..n_red {
        let mut col_l1 = 0.0f64;
        for r in 0..m_lp {
            let a = a_buf[r * d + col];
            col_buf[r] = a;
            col_l1 += (a * y_pos[r]).abs();
        }
        let (dot, err) = neumaier_dot_with_err(col_buf, y_pos);
        if !dot.is_finite() || dot.abs() + err > 1e-11 * col_l1.max(1e-12) {
            return None;
        }
    }
    eval_lp_weak_duality_bound(
        a_buf, b_buf, y_pos, None, n_red, p_eff, d, r_col, status, r_cut, true, col_buf,
    )
}

/// Lifted `(n_red + p_eff + 1)`-dimensional Chebyshev radius upper-bound LP over the outer halfspace
/// `{ theta in K_norm : a_j^T theta >= b_j,  theta + r * a_j in Theta_feas }`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_outer_halfspace_cheb_lp(
    prob: &NormalizedProblem<'_>,
    a_ineq_norms: &[f64],
    b_th_ineq_norms: &[f64],
    a_j: &[f64],
    b_j: f64,
    r_cut: f64,
    deadline: Option<Instant>,
    rws: &mut RescueWorkspace,
) -> Result<OuterHalfspaceCert, SolveStatus> {
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }
    rws.sync_outer_cuts(prob);
    if certify_facet_is_outer_domain_boundary(
        prob,
        a_ineq_norms,
        b_th_ineq_norms,
        &rws.outer_cuts,
        a_j,
        b_j,
        r_cut,
    ) {
        return Ok(OuterHalfspaceCert::CertifiedBelowCut);
    }

    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let d = n_red + p_eff + 1;
    let r_col = n_red + p_eff;

    rws.c_buf.resize(d, 0.0);
    rws.c_buf.fill(0.0);
    rws.c_buf[r_col] = -1.0;

    let n_rows = prob.m_ineq + 1 + prob.k_th_norm + 2 * p_eff + 1;
    rws.a_buf.clear();
    rws.a_buf.reserve(n_rows * d);
    rws.b_buf.clear();
    rws.b_buf.reserve(n_rows);

    // 1. North-pole primal feasibility `theta_c + r * a_j in Theta_feas`:
    //    `A_ineq z_plus - B_th theta_c + (-B_th a_j) r <= b_ineq`.
    for i in 0..prob.m_ineq {
        rws.a_buf
            .extend_from_slice(&prob.a_ineq[i * n_red..(i + 1) * n_red]);
        let bth_row = &prob.b_th_ineq[i * p_eff..(i + 1) * p_eff];
        let mut neg_bth_aj = 0.0f64;
        for t in 0..p_eff {
            rws.a_buf.push(-bth_row[t]);
            neg_bth_aj = fmadd(-bth_row[t], a_j[t], neg_bth_aj);
        }
        rws.a_buf.push(neg_bth_aj);
        rws.b_buf.push(prob.b_ineq[i]);
    }

    // 2. Outer halfspace ball containment `-a_j^T theta_c + r <= -b_j`.
    rws.a_buf.resize(rws.a_buf.len() + n_red, 0.0);
    for t in 0..p_eff {
        rws.a_buf.push(-a_j[t]);
    }
    rws.a_buf.push(1.0);
    rws.b_buf.push(-b_j);

    // 3. Explicit parameter polytope `a_th_norm[c]^T theta_c + r <= b_th_norm[c]`.
    for c_idx in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c_idx * p_eff..(c_idx + 1) * p_eff];
        rws.a_buf.resize(rws.a_buf.len() + n_red, 0.0);
        rws.a_buf.extend_from_slice(row);
        rws.a_buf.push(1.0);
        rws.b_buf.push(prob.b_th_norm[c_idx]);
    }

    // 4. Unit hypercube `+-theta_{c, t} + r <= 1` and `r <= 2`.
    for t in 0..p_eff {
        for sgn in [1.0f64, -1.0f64] {
            for col in 0..d {
                let val = if col == n_red + t {
                    sgn
                } else if col == r_col {
                    1.0
                } else {
                    0.0
                };
                rws.a_buf.push(val);
            }
            rws.b_buf.push(1.0);
        }
    }
    for col in 0..d {
        rws.a_buf.push(if col == r_col { 1.0 } else { 0.0 });
    }
    rws.b_buf.push(2.0);

    rws.lp.reset_in_place(d, &rws.c_buf, &rws.a_buf, &rws.b_buf);
    rws.lp.set_deadline(deadline);
    let cert = rws.lp.solve();
    if cert.status == LpStatus::IterationLimit && deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }

    // Weak-duality certification from `cert.y >= 0`, with active-support QR dual refinement when
    // raw Simplex multipliers drift slightly on unbounded primal `z` columns (`r_opt < r_cut`).
    let m_lp = rws.b_buf.len();
    if cert.y.len() == m_lp && cert.y.iter().all(|&yv| yv.is_finite() && yv >= -1e-11) {
        rws.y_pos_buf.clear();
        rws.y_pos_buf.extend(cert.y.iter().map(|&v| v.max(0.0)));
        if let Some(r_up) = check_outer_weak_duality(
            &rws.a_buf,
            &rws.b_buf,
            &rws.y_pos_buf,
            n_red,
            p_eff,
            d,
            r_col,
            cert.status,
            r_cut,
            &mut rws.col_buf,
        ) {
            rws.push_outer_cut(prob, a_j, b_j, r_up);
            return Ok(OuterHalfspaceCert::CertifiedBelowCut);
        }
        if cert.status == LpStatus::Optimal
            && cert.x.len() == d
            && cert.x[r_col] < r_cut * (1.0 - 1e-6)
        {
            let supp: Vec<usize> = (0..m_lp).filter(|&r| rws.y_pos_buf[r] > 1e-15).collect();
            let ks = supp.len();
            if ks > 0 && ks <= d {
                let mut m_mat = vec![0.0f64; d * ks];
                for (s, &r) in supp.iter().enumerate() {
                    for col in 0..d {
                        m_mat[col * ks + s] = rws.a_buf[r * d + col];
                    }
                }
                let mut rhs_d = vec![0.0f64; d];
                rhs_d[r_col] = 1.0;
                let qr = pivoted_qr(&m_mat, d, ks, 1e-14);
                let mut y_ref = vec![0.0f64; ks];
                if qr.rank == ks
                    && qr_solve_ls(&qr, &rhs_d, &mut y_ref).is_ok()
                    && y_ref.iter().all(|&v| v.is_finite() && v >= -1e-11)
                {
                    rws.y_pos_buf.fill(0.0);
                    for (s, &r) in supp.iter().enumerate() {
                        rws.y_pos_buf[r] = y_ref[s].max(0.0);
                    }
                    if let Some(r_up) = check_outer_weak_duality(
                        &rws.a_buf,
                        &rws.b_buf,
                        &rws.y_pos_buf,
                        n_red,
                        p_eff,
                        d,
                        r_col,
                        cert.status,
                        r_cut,
                        &mut rws.col_buf,
                    ) {
                        rws.push_outer_cut(prob, a_j, b_j, r_up);
                        return Ok(OuterHalfspaceCert::CertifiedBelowCut);
                    }
                }
            }
        }
    }

    if cert.status == LpStatus::Optimal
        && cert.x.len() == d
        && cert.x[r_col] >= r_cut * (1.0 - 1e-6)
    {
        return Ok(OuterHalfspaceCert::Witness {
            theta_w: cert.x[n_red..n_red + p_eff].to_vec(),
            r_opt: cert.x[r_col],
        });
    }
    Ok(OuterHalfspaceCert::Uncertified)
}

#[allow(clippy::too_many_arguments)]
fn bisect_bracket_generic<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    theta_f: &[f64],
    a_j: &[f64],
    mut lo: f64,
    mut hi: f64,
    p: usize,
    found_any_region: &mut bool,
    saw_persistent_num_err: &mut bool,
    unresolved_opt_delta: &mut Option<f64>,
) -> Result<f64, SolveStatus> {
    let r_cut = backend.params().r_cut;
    let stop_width = if *saw_persistent_num_err {
        0.5 * r_cut
    } else {
        2.0 * r_cut
    };
    for _ in 0..24 {
        if (hi - lo) <= stop_width || backend.is_stop_requested() {
            break;
        }
        let mid = (0.5 * (lo + hi)).max(r_cut);
        if mid <= lo + 1e-15 || mid >= hi - 1e-15 {
            break;
        }
        match probe_ray_point_generic(
            backend,
            cur_key,
            theta_f,
            a_j,
            mid,
            p,
            true,
            false,
            found_any_region,
            saw_persistent_num_err,
            unresolved_opt_delta,
        )? {
            ProbeOutcome::HitRegion { covers_facet } => {
                if covers_facet {
                    return Ok(mid);
                }
                hi = mid;
            }
            ProbeOutcome::PrimalInfeasible | ProbeOutcome::OutOfK => {
                hi = mid;
            }
            ProbeOutcome::HitThinOrNonRegion => {
                lo = mid;
            }
        }
    }
    Ok(hi)
}

#[inline]
fn is_key_visited<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &B,
    key: &ActiveSetKey,
) -> bool {
    let canon = canonicalize_key_only(backend.params().sym, key);
    backend
        .visited_get_raw(&canon, hash_active_set_key(&canon))
        .is_some()
}

#[allow(clippy::too_many_arguments)]
fn probe_ray_point_generic<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    theta_f: &[f64],
    a_j: &[f64],
    delta: f64,
    p: usize,
    check_facet_cover: bool,
    allow_psd_canonical: bool,
    found_any_region: &mut bool,
    saw_persistent_num_err: &mut bool,
    unresolved_opt_delta: &mut Option<f64>,
) -> Result<ProbeOutcome, SolveStatus> {
    if backend.is_stop_requested() {
        return Ok(ProbeOutcome::OutOfK);
    }
    let params = backend.params();
    if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }
    let r_cut = params.r_cut;
    if delta < r_cut * (1.0 - 1e-12) {
        backend.scratch().diag.inward_probes += 1;
        debug_assert!(false, "inward probe delta={delta} < r_cut={r_cut}");
        return Ok(ProbeOutcome::OutOfK);
    }

    let online = params.online.get()?;
    let can_cache_probe = !params.is_psd_or_lp && params.prob.class == ProblemClass::StrictConvexQp;
    {
        let sc = backend.scratch();
        let rws = &mut sc.kkt_ws.rescue;
        rws.sync_outer_cuts(params.prob);
        rws.theta_norm_buf.resize(p, 0.0);
        for j in 0..p {
            let v = fmadd(delta, a_j[j], theta_f[j]);
            if !(-1.0 - 1e-12..=1.0 + 1e-12).contains(&v) {
                return Ok(ProbeOutcome::OutOfK);
            }
            rws.theta_norm_buf[j] = v.clamp(-1.0, 1.0);
        }
        for c in 0..params.prob.k_th_norm {
            let row = &params.prob.a_th_norm[c * p..(c + 1) * p];
            if neumaier_dot(row, &rws.theta_norm_buf) > params.prob.b_th_norm[c] + 1e-11 {
                return Ok(ProbeOutcome::OutOfK);
            }
        }

        // Strict-convexity interior witness cache: if `theta_probe` lies strictly inside an
        // already-visited non-degenerate `CellState::Region` (`b_r - a_r^T th > err_r + 1e-6 ||a_r||`),
        // its active set is the unique optimal, tight, strict-complementarity active set at `theta_probe`,
        // skipping the `O(10-60 ms)` cold/warm online QP solve completely.
        if can_cache_probe && !rws.probe_regions.is_empty() {
            let th_probe = &rws.theta_norm_buf;
            let mut hit_idx: Option<(usize, bool)> = None;
            for (idx, entry) in rws.probe_regions.iter().enumerate().rev() {
                if &entry.raw_key == cur_key {
                    continue;
                }
                let q_rows = entry.b_rhs.len();
                let hit = with_mapped_sym_theta_pair(
                    th_probe,
                    a_j,
                    params.sym,
                    entry.sym_elem_idx,
                    |th_m, _aj_m| {
                        for r in 0..q_rows {
                            let row = &entry.a_rows[r * p..(r + 1) * p];
                            let nrm = row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
                            if !nrm.is_finite() || nrm <= 0.0 {
                                return false;
                            }
                            let sl = entry.b_rhs[r] - neumaier_dot(row, th_m);
                            let err = entry.row_err[r];
                            if !sl.is_finite() || !err.is_finite() || sl <= err + 1e-6 * nrm {
                                return false;
                            }
                        }
                        true
                    },
                );
                if hit {
                    let covers_facet = if check_facet_cover {
                        with_mapped_sym_theta_pair(
                            theta_f,
                            a_j,
                            params.sym,
                            entry.sym_elem_idx,
                            |tf_m, aj_m| {
                                let (co, cr) = eval_rows_cover_pair(
                                    &entry.a_rows,
                                    &entry.b_rhs,
                                    &entry.row_err,
                                    q_rows,
                                    p,
                                    CellState::Region,
                                    tf_m,
                                    aj_m,
                                    r_cut,
                                    true,
                                );
                                co && cr
                            },
                        )
                    } else {
                        false
                    };
                    hit_idx = Some((idx, covers_facet));
                    break;
                }
            }
            if let Some((idx, covers_facet)) = hit_idx {
                let last = rws.probe_regions.len() - 1;
                if idx != last {
                    rws.probe_regions.swap(idx, last);
                }
                *found_any_region = true;
                return Ok(ProbeOutcome::HitRegion { covers_facet });
            }
        }
    }

    let mut sol = {
        let sc = backend.scratch();
        sc.diag.n_ray_probes += 1;
        let rws = &mut sc.kkt_ws.rescue;
        rws.theta_orig_buf.resize(params.prob.p_orig, 0.0);
        params
            .prob
            .theta_norm_to_orig(&rws.theta_norm_buf, &mut rws.theta_orig_buf);
        rws.orig_active_buf.clear();
        for ii in cur_key.iter_bits() {
            rws.orig_active_buf.push(params.prob.ineq_orig_indices[ii]);
        }

        sc.online_ws.set_deadline(params.deadline);
        online.solve_at_warm(
            &rws.theta_orig_buf,
            Some(&rws.orig_active_buf),
            sc.online_ws,
        )
    };
    if sol.status == OnlineStatus::NumericalError {
        if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(SolveStatus::TimeLimitReached);
        }
        sol = {
            let sc = backend.scratch();
            sc.online_ws.set_deadline(params.deadline);
            online.solve_at_warm(&sc.kkt_ws.rescue.theta_orig_buf, None, sc.online_ws)
        };
        if sol.status == OnlineStatus::NumericalError
            && params.deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            return Err(SolveStatus::TimeLimitReached);
        }
    }

    match sol.status {
        OnlineStatus::Infeasible => Ok(ProbeOutcome::PrimalInfeasible),
        OnlineStatus::Unbounded => Err(SolveStatus::Unbounded),
        OnlineStatus::NonConvex => Err(SolveStatus::NonConvex),
        OnlineStatus::NumericalError => {
            *saw_persistent_num_err = true;
            Ok(ProbeOutcome::HitThinOrNonRegion)
        }
        OnlineStatus::Optimal => {
            let m_ineq = params.prob.m_ineq;
            let cover_q = check_facet_cover.then_some((theta_f, a_j));
            let probe_key =
                key_from_orig_active_map(backend.orig_to_ineq(), m_ineq, &sol.active_set);
            let probe_was_visited = (&probe_key == cur_key) || is_key_visited(backend, &probe_key);
            let (st, probe_covers) = if &probe_key == cur_key {
                (CellState::Thin, false)
            } else {
                let (s, cov_out, cov_rcut) = classify_candidate_with_cover_rcut(
                    backend,
                    probe_key.clone(),
                    None,
                    cover_q,
                    None,
                )?;
                (s, cov_out && cov_rcut)
            };
            if st == CellState::Region {
                if can_cache_probe {
                    let (canon_key, sym_elem_idx) =
                        canonicalize_cand(params.sym, probe_key.clone());
                    let sym_exact = sym_elem_idx == 0
                        || params.sym.is_some_and(|s| {
                            let el = &s.elements[sym_elem_idx];
                            el.max_rel_err == 0.0 && el.perm_th.len() == p
                        });
                    let sc = backend.scratch();
                    let already = sc
                        .kkt_ws
                        .rescue
                        .probe_regions
                        .iter()
                        .any(|e| e.raw_key == probe_key)
                        || sc.kkt_ws.rescue.probe_rejected.contains(&probe_key);
                    if sym_exact && !already {
                        let sys_opt = sc
                            .kkt_ws
                            .peek_cover_sys(params.prob, &canon_key)
                            .cloned()
                            .or_else(|| {
                                if probe_was_visited {
                                    rebuild_kkt_for_cover(params.prob, &canon_key, sc.kkt_ws)
                                } else {
                                    None
                                }
                            });
                        if let Some(sys) = sys_opt {
                            let cacheable = !sys.is_degen_dual
                                && !sys.is_degen_primal
                                && sys.q_rows > 0
                                && sys.a_rows.len() == sys.q_rows * p
                                && sys.row_err_norm.len() == sys.q_rows
                                && sys.row_err_norm.iter().all(|v| v.is_finite());
                            let rws = &mut sc.kkt_ws.rescue;
                            rws.sync_outer_cuts(params.prob);
                            if cacheable {
                                if rws.probe_regions.len() >= MAX_PROBE_REGIONS {
                                    rws.probe_regions.remove(0);
                                }
                                rws.probe_regions.push(ProbeRegionEntry {
                                    raw_key: probe_key.clone(),
                                    sym_elem_idx,
                                    a_rows: sys.a_rows,
                                    b_rhs: sys.b_rhs,
                                    row_err: sys.row_err_norm,
                                });
                            } else {
                                if rws.probe_rejected.len() >= MAX_PROBE_REGIONS {
                                    rws.probe_rejected.remove(0);
                                }
                                rws.probe_rejected.push(probe_key.clone());
                            }
                        } else if probe_was_visited {
                            let rws = &mut sc.kkt_ws.rescue;
                            rws.sync_outer_cuts(params.prob);
                            if rws.probe_rejected.len() >= MAX_PROBE_REGIONS {
                                rws.probe_rejected.remove(0);
                            }
                            rws.probe_rejected.push(probe_key.clone());
                        }
                    }
                }
                if !probe_was_visited || probe_covers {
                    *found_any_region = true;
                    return Ok(ProbeOutcome::HitRegion {
                        covers_facet: probe_covers,
                    });
                }
            }
            let mut hit_existing_region: Option<bool> =
                (st == CellState::Region && &probe_key != cur_key).then_some(probe_covers);
            let mut saw_confirmed_thin = st == CellState::Thin && &probe_key != cur_key;

            let (tight_key, s_d) = {
                let sc = backend.scratch();
                let tk =
                    key_from_tight_at_raw(params.prob, &sol.z, &sc.kkt_ws.rescue.theta_orig_buf);
                let sd = compute_dual_scale_orig(params.prob.raw, &sc.kkt_ws.rescue.theta_orig_buf);
                (tk, sd)
            };

            if tight_key != probe_key && &tight_key != cur_key {
                let tight_was_visited = is_key_visited(backend, &tight_key);
                let (st_tight, cov_out, cov_rcut) = classify_candidate_with_cover_rcut(
                    backend,
                    tight_key.clone(),
                    None,
                    cover_q,
                    None,
                )?;
                let tight_covers = cov_out && cov_rcut;
                if st_tight == CellState::Region {
                    *found_any_region = true;
                    if !tight_was_visited || tight_covers {
                        return Ok(ProbeOutcome::HitRegion {
                            covers_facet: tight_covers,
                        });
                    }
                    if hit_existing_region.is_none() {
                        hit_existing_region = Some(tight_covers);
                    }
                } else if st_tight == CellState::Thin {
                    saw_confirmed_thin = true;
                }
            }

            let need_degen_decomp = matches!(
                st,
                CellState::Licq | CellState::ZeroOrSubEps | CellState::Infeas | CellState::Thin
            ) || (probe_was_visited && tight_key != probe_key);

            if need_degen_decomp {
                let lam_tol = 1e-10 * s_d;
                let strict_orig: Vec<usize> = sol
                    .active_set
                    .iter()
                    .copied()
                    .filter(|&orig_i| sol.lambda[orig_i] > lam_tol)
                    .collect();
                if strict_orig.len() < sol.active_set.len() {
                    let strict_key =
                        key_from_orig_active_map(backend.orig_to_ineq(), m_ineq, &strict_orig);
                    if &strict_key != cur_key && strict_key != probe_key {
                        let strict_was_visited = is_key_visited(backend, &strict_key);
                        let (st2, cov_out, cov_rcut) = classify_candidate_with_cover_rcut(
                            backend,
                            strict_key.clone(),
                            None,
                            cover_q,
                            None,
                        )?;
                        let strict_covers = cov_out && cov_rcut;
                        if st2 == CellState::Region {
                            *found_any_region = true;
                            if !strict_was_visited || strict_covers {
                                return Ok(ProbeOutcome::HitRegion {
                                    covers_facet: strict_covers,
                                });
                            }
                            if hit_existing_region.is_none() {
                                hit_existing_region = Some(strict_covers);
                            }
                        } else if st2 == CellState::Thin {
                            saw_confirmed_thin = true;
                        }
                    }
                }

                let skip_caratheodory = st == CellState::Thin
                    && sol.active_set.len() <= params.prob.n_red
                    && tight_key == probe_key
                    && strict_orig.len() + 1 >= sol.active_set.len();
                if !skip_caratheodory {
                    for cand_key in extract_caratheodory_licq_keys(
                        params.prob,
                        backend.orig_to_ineq(),
                        &sol.active_set,
                        &sol.lambda,
                        &tight_key,
                        s_d,
                    ) {
                        if &cand_key != cur_key && cand_key != probe_key {
                            let cand_was_visited = is_key_visited(backend, &cand_key);
                            let (st_c, cov_out, cov_rcut) = classify_candidate_with_cover_rcut(
                                backend,
                                cand_key.clone(),
                                None,
                                cover_q,
                                None,
                            )?;
                            let cand_covers = cov_out && cov_rcut;
                            if st_c == CellState::Region {
                                *found_any_region = true;
                                if !cand_was_visited || cand_covers {
                                    return Ok(ProbeOutcome::HitRegion {
                                        covers_facet: cand_covers,
                                    });
                                }
                                if hit_existing_region.is_none() {
                                    hit_existing_region = Some(cand_covers);
                                }
                            } else if st_c == CellState::Thin {
                                saw_confirmed_thin = true;
                            }
                        }
                    }
                }
            }

            let mut saw_cur_key_exact = &probe_key == cur_key && tight_key == probe_key;
            if allow_psd_canonical
                && params.is_psd_or_lp
                && hit_existing_region.is_none()
                && !saw_confirmed_thin
                && !saw_cur_key_exact
            {
                let extra_keys = {
                    let orig_to_ineq = backend.orig_to_ineq().to_vec();
                    let sc = backend.scratch();
                    let th_norm_snap = sc.kkt_ws.rescue.theta_norm_buf.clone();
                    extract_canonical_psd_keys_from_online(
                        params.prob,
                        &orig_to_ineq,
                        sc.online_ws,
                        sc.kkt_ws,
                        Some(&th_norm_snap),
                    )
                };
                for ck in extra_keys {
                    if &ck == cur_key {
                        saw_cur_key_exact = true;
                        continue;
                    }
                    if ck == probe_key || ck == tight_key {
                        continue;
                    }
                    let ck_was_visited = is_key_visited(backend, &ck);
                    let (st_ck, cov_out, cov_rcut) =
                        classify_candidate_cover_rcut_direct(backend, ck, cover_q)?;
                    let ck_covers = cov_out && cov_rcut;
                    if st_ck == CellState::Region {
                        *found_any_region = true;
                        if !ck_was_visited || ck_covers {
                            return Ok(ProbeOutcome::HitRegion {
                                covers_facet: ck_covers,
                            });
                        }
                        if hit_existing_region.is_none() {
                            hit_existing_region = Some(ck_covers);
                        }
                    } else if st_ck == CellState::Thin {
                        saw_confirmed_thin = true;
                    }
                }
            }

            if let Some(cov) = hit_existing_region {
                *found_any_region = true;
                Ok(ProbeOutcome::HitRegion { covers_facet: cov })
            } else {
                if !saw_confirmed_thin && !saw_cur_key_exact {
                    *unresolved_opt_delta =
                        Some(unresolved_opt_delta.map_or(delta, |prev| prev.max(delta)));
                }
                Ok(ProbeOutcome::HitThinOrNonRegion)
            }
        }
    }
}

pub(crate) fn extract_caratheodory_licq_keys(
    prob: &NormalizedProblem<'_>,
    orig_to_ineq: &[usize],
    orig_active: &[usize],
    orig_lambda: &[f64],
    tight_key: &ActiveSetKey,
    s_d: f64,
) -> Vec<ActiveSetKey> {
    let n = prob.n_red;
    let m_ineq = prob.m_ineq;
    if n == 0 || m_ineq == 0 {
        return Vec::new();
    }
    let (n_raw, m_raw) = (prob.raw.n, prob.raw.m);
    let can_scale_alias =
        prob.ineq_orig_indices.len() == m_ineq && n_raw > 0 && prob.raw.a.len() == m_raw * n_raw;

    // Accumulate positive multipliers mapped onto surviving presolved rows, rescaling aliased
    // scaled duplicates by `||a_orig||_2 / ||a_rep||_2` so `A_act^T * lam` stays exact.
    let mut raw_idx = Vec::new();
    let mut raw_lam = Vec::new();
    for &orig_i in orig_active {
        if orig_i < orig_to_ineq.len() && orig_i < orig_lambda.len() {
            let ii = orig_to_ineq[orig_i];
            if ii != usize::MAX && orig_lambda[orig_i] > 0.0 {
                let mut lam_eq = orig_lambda[orig_i];
                if can_scale_alias {
                    let rep_orig = prob.ineq_orig_indices[ii];
                    if orig_i != rep_orig && orig_i < m_raw && rep_orig < m_raw {
                        let n_orig = crate::kkt_precomp::overflow_safe_l2(
                            &prob.raw.a[orig_i * n_raw..(orig_i + 1) * n_raw],
                        );
                        let n_rep = crate::kkt_precomp::overflow_safe_l2(
                            &prob.raw.a[rep_orig * n_raw..(rep_orig + 1) * n_raw],
                        );
                        if n_orig.is_finite() && n_rep.is_finite() && n_rep > 0.0 {
                            let scaled = lam_eq * (n_orig / n_rep);
                            if scaled.is_finite() {
                                lam_eq = scaled;
                            }
                        }
                    }
                }
                if let Some(pos) = raw_idx.iter().position(|&x| x == ii) {
                    raw_lam[pos] += lam_eq;
                } else {
                    raw_idx.push(ii);
                    raw_lam.push(lam_eq);
                }
            }
        }
    }
    let max_lam = raw_lam.iter().copied().fold(0.0f64, f64::max);
    let pos_tol = (1e-12 * s_d).min(max_lam * 1e-9).max(1e-30);

    let mut base_idx = Vec::with_capacity(raw_idx.len());
    let mut base_lam = Vec::with_capacity(raw_lam.len());
    for (ii, lam_eq) in raw_idx.into_iter().zip(raw_lam) {
        if lam_eq > pos_tol {
            base_idx.push(ii);
            base_lam.push(lam_eq);
        }
    }

    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<ActiveSetKey>, k: ActiveSetKey| {
        if list.len() < 32 && !list.contains(&k) {
            list.push(k);
        }
    };
    let tight_rows: Vec<usize> = tight_key.iter_bits().collect();

    if base_idx.is_empty() {
        greedy_mgs_complete(prob, &[], &tight_rows, m_ineq, &mut out, &push_unique);
        return out;
    }

    for dir_sign in [1.0f64, -1.0f64] {
        let mut idx = base_idx.clone();
        let mut lam = base_lam.clone();
        let mut initially_full_rank = false;
        for step in 0..base_idx.len() {
            let k = idx.len();
            if k == 0 {
                break;
            }
            let mut at = vec![0.0f64; n * k];
            let mut norms = vec![1.0f64; k];
            for c in 0..k {
                let row = &prob.a_ineq[idx[c] * n..(idx[c] + 1) * n];
                let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
                if nrm <= 1e-14 {
                    norms[c] = 0.0;
                    continue;
                }
                norms[c] = nrm;
                let inv = 1.0 / nrm;
                for i in 0..n {
                    at[i * k + c] = row[i] * inv;
                }
            }
            let qr = pivoted_qr(&at, n, k, 1e-12);
            if qr.rank == k {
                if step == 0 {
                    initially_full_rank = true;
                }
                break;
            }
            let r = qr.rank;
            let mut v_perm = vec![0.0f64; k];
            v_perm[r] = 1.0;
            for i in (0..r).rev() {
                let mut s = -qr.qr[i * k + r];
                for j in (i + 1)..r {
                    s = fmadd(-qr.qr[i * k + j], v_perm[j], s);
                }
                let diag = qr.qr[i * k + i];
                v_perm[i] = if diag.abs() > 1e-15 { s / diag } else { 0.0 };
            }
            let mut v = vec![0.0f64; k];
            for c in 0..k {
                let orig_c = qr.perm[c];
                v[orig_c] = if norms[orig_c] > 0.0 {
                    dir_sign * v_perm[c] / norms[orig_c]
                } else {
                    dir_sign * v_perm[c]
                };
            }
            if !v.iter().any(|&vi| vi > 1e-14) {
                for vi in &mut v {
                    *vi = -*vi;
                }
            }
            let mut alpha = f64::INFINITY;
            let mut drop_pos = None;
            for c in 0..k {
                if v[c] > 1e-14 && lam[c] / v[c] < alpha {
                    alpha = lam[c] / v[c];
                    drop_pos = Some(c);
                }
            }
            let Some(dp) = drop_pos else {
                break;
            };
            for c in 0..k {
                lam[c] = (lam[c] - alpha * v[c]).max(0.0);
            }
            lam[dp] = 0.0;
            let mut next_idx = Vec::with_capacity(k);
            let mut next_lam = Vec::with_capacity(k);
            for c in 0..k {
                if c != dp && lam[c] > pos_tol {
                    next_idx.push(idx[c]);
                    next_lam.push(lam[c]);
                }
            }
            idx = next_idx;
            lam = next_lam;
        }
        if !idx.is_empty() && idx.len() <= n {
            let mut key = ActiveSetKey::empty(m_ineq);
            for &ii in &idx {
                key = key.with_inserted(ii);
            }
            push_unique(&mut out, key);
            if idx.len() < n && tight_rows.iter().any(|ii| !idx.contains(ii)) {
                greedy_mgs_complete(prob, &idx, &tight_rows, m_ineq, &mut out, &push_unique);
            }
        }
        if initially_full_rank {
            break;
        }
    }
    out
}

/// Multi-row 2-pass Modified Gram-Schmidt orthogonal basis completion (forward + reverse passes).
fn greedy_mgs_complete<P: Fn(&mut Vec<ActiveSetKey>, ActiveSetKey)>(
    prob: &NormalizedProblem<'_>,
    base_idx: &[usize],
    tight_rows: &[usize],
    m_ineq: usize,
    out: &mut Vec<ActiveSetKey>,
    push_unique: &P,
) {
    let n = prob.n_red;
    let mgs_try_add = |q_basis: &mut Vec<f64>, cand_ii: usize, work: &mut [f64]| -> bool {
        let k = q_basis.len() / n;
        if k >= n {
            return false;
        }
        let row = &prob.a_ineq[cand_ii * n..(cand_ii + 1) * n];
        let nrm = row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
        if nrm <= 1e-14 || !nrm.is_finite() {
            return false;
        }
        let inv = 1.0 / nrm;
        for j in 0..n {
            work[j] = row[j] * inv;
        }
        for _ in 0..2 {
            for b in 0..k {
                let qb = &q_basis[b * n..(b + 1) * n];
                let dot = neumaier_dot(qb, work);
                for j in 0..n {
                    work[j] = fmadd(-dot, qb[j], work[j]);
                }
            }
        }
        let rem_nrm = work.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
        if rem_nrm <= 1e-10 {
            return false;
        }
        let inv_rem = 1.0 / rem_nrm;
        for j in 0..n {
            q_basis.push(work[j] * inv_rem);
        }
        true
    };

    let mut base_q = Vec::with_capacity(n * n);
    let mut work = vec![0.0f64; n];
    let mut base_key = ActiveSetKey::empty(m_ineq);
    for &ii in base_idx {
        if mgs_try_add(&mut base_q, ii, &mut work) {
            base_key = base_key.with_inserted(ii);
        } else {
            return;
        }
    }
    let rem: Vec<usize> = tight_rows
        .iter()
        .copied()
        .filter(|ii| !base_idx.contains(ii))
        .collect();
    if rem.is_empty() {
        return;
    }

    for (seed_pos, &first_ii) in rem.iter().enumerate().take(12) {
        let mut q_cur = base_q.clone();
        if !mgs_try_add(&mut q_cur, first_ii, &mut work) {
            continue;
        }
        let cur_key = base_key.with_inserted(first_ii);
        push_unique(out, cur_key.clone());
        if q_cur.len() / n >= n {
            continue;
        }

        let dirs: &[bool] = if rem.len() >= 3 {
            &[false, true]
        } else {
            &[false]
        };
        for &rev in dirs {
            let mut q_chain = q_cur.clone();
            let mut k_chain = cur_key.clone();
            for step in 1..rem.len() {
                if q_chain.len() / n >= n {
                    break;
                }
                let cand = if rev {
                    rem[rem.len() - step]
                } else {
                    rem[(seed_pos + step) % rem.len()]
                };
                if cand == first_ii {
                    continue;
                }
                if mgs_try_add(&mut q_chain, cand, &mut work) {
                    k_chain = k_chain.with_inserted(cand);
                    push_unique(out, k_chain.clone());
                }
            }
        }
    }
}

pub(crate) fn ray_dist_to_k_boundary_prob(
    prob: &NormalizedProblem<'_>,
    origin: &[f64],
    dir: &[f64],
) -> f64 {
    let p = prob.p_eff;
    let mut t_max = f64::INFINITY;
    for j in 0..p {
        let dj = dir[j];
        if dj > 1e-14 {
            t_max = t_max.min((1.0 - origin[j]) / dj);
        } else if dj < -1e-14 {
            t_max = t_max.min((-1.0 - origin[j]) / dj);
        }
    }
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p..(c + 1) * p];
        let ad = neumaier_dot(row, dir);
        if ad > 1e-14 {
            t_max = t_max.min((prob.b_th_norm[c] - neumaier_dot(row, origin)) / ad);
        }
    }
    t_max.max(0.0)
}

impl<'a, 'raw> ExplorationCtx<'a, 'raw> {
    /// Zero-LP interior facet anchor with cold `(p - 1)`-dimensional Chebyshev LP fallback.
    pub fn compute_facet_anchor(
        &mut self,
        theta_c: &[f64],
        r_c: f64,
        facets: &[MinimalFacet],
        f_idx: usize,
    ) -> Option<Vec<f64>> {
        let batch = FacetBatch::from_facets(facets, self.prob.p_eff);
        if let Some(pt) =
            compute_facet_anchor_0lp(self.prob, theta_c, r_c, self.r_cut, &batch, f_idx)
        {
            return Some(pt);
        }
        self.diag.facet_anchor_lp_fallbacks += 1;
        solve_facet_chebyshev_anchor_lp(
            self.prob,
            &batch,
            f_idx,
            self.deadline,
            &mut self.kkt_ws.rescue,
        )
        .ok()
        .flatten()
    }
}

pub(crate) fn is_strictly_interior_on_facet(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    f_idx: usize,
    pt: &[f64],
    margin: f64,
) -> bool {
    let p = prob.p_eff;
    for &v in pt {
        if v <= -1.0 + margin || v >= 1.0 - margin {
            return false;
        }
    }
    let fj_n = facets.normal(f_idx);
    let fj_b = facets.rhs[f_idx];
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p..(c + 1) * p];
        if (neumaier_dot(row, fj_n) - 1.0).abs() <= 1e-12
            && (prob.b_th_norm[c] - fj_b).abs() <= 1e-9
        {
            continue;
        }
        if neumaier_dot(row, pt) >= prob.b_th_norm[c] - margin {
            return false;
        }
    }
    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        if neumaier_dot(facets.normal(k), pt) >= facets.rhs[k] - margin {
            return false;
        }
    }
    true
}

/// Facet-restricted Chebyshev ball LP with fail-closed error-padded weak-duality certification of
/// zero-measure / redundant facets (`r_facet_upper(P^+) <= min(1e-6 * r_cut, 1e-12)`):
/// `max r  s.t.  a_j^T theta = b_j,  a_k^T theta + r <= b_k (k != j),`
/// `a_th_norm[c]^T theta + 0.5 r <= b_th_norm[c],  +-theta_i + 0.5 r <= 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_facet_chebyshev_anchor_lp_certified(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    f_idx: usize,
    row_err_norm_opt: Option<&[f64]>,
    is_region: bool,
    r_c: f64,
    r_cut: f64,
    deadline: Option<Instant>,
    rws: &mut RescueWorkspace,
) -> Result<FacetAnchorOutcome, SolveStatus> {
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }
    let p = prob.p_eff;
    let d = p + 1;

    rws.c_buf.resize(d, 0.0);
    rws.c_buf.fill(0.0);
    rws.c_buf[p] = -1.0;

    let max_rows = facets.len() + prob.k_th_norm + 2 * p + 3;
    rws.a_buf.clear();
    rws.a_buf.reserve(max_rows * d);
    rws.b_buf.clear();
    rws.b_buf.reserve(max_rows);
    // Only certify zero-measure / redundant facets on certified full-dimensional regions
    // (`is_region && r_c >= r_cut`) in `p >= 2`: a `Thin` or `DemoteThin` cell (`!is_region`)
    // must still be escaped via outward ray rescue to reach neighboring full-dimensional regions.
    let track_eps = row_err_norm_opt.is_some() && is_region && r_c >= r_cut && p >= 2;
    let mut row_eps: Vec<f64> = if track_eps {
        Vec::with_capacity(max_rows)
    } else {
        Vec::new()
    };
    let facet_eps = |k: usize| -> f64 {
        let Some(errs) = row_err_norm_opt else {
            return f64::INFINITY;
        };
        let orig = facets.orig_rows.get(k).copied().unwrap_or(usize::MAX);
        errs.get(orig)
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(f64::INFINITY)
    };

    let fj_n = facets.normal(f_idx);
    let fj_b = facets.rhs[f_idx];
    let eps_j = if track_eps { facet_eps(f_idx) } else { 0.0 };
    rws.a_buf.extend_from_slice(fj_n);
    rws.a_buf.push(0.0);
    rws.b_buf.push(fj_b);
    for &v in fj_n {
        rws.a_buf.push(-v);
    }
    rws.a_buf.push(0.0);
    rws.b_buf.push(-fj_b);
    if track_eps {
        row_eps.push(eps_j);
        row_eps.push(eps_j);
    }

    for k in 0..facets.len() {
        if k == f_idx {
            continue;
        }
        rws.a_buf.extend_from_slice(facets.normal(k));
        rws.a_buf.push(1.0);
        rws.b_buf.push(facets.rhs[k]);
        if track_eps {
            row_eps.push(facet_eps(k));
        }
    }
    for c_idx in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c_idx * p..(c_idx + 1) * p];
        if (neumaier_dot(row, fj_n) - 1.0).abs() <= 1e-12
            && (prob.b_th_norm[c_idx] - fj_b).abs() <= 1e-9
        {
            continue;
        }
        rws.a_buf.extend_from_slice(row);
        rws.a_buf.push(0.5);
        rws.b_buf.push(prob.b_th_norm[c_idx]);
        if track_eps {
            let ec = prob
                .b_th_norm_err
                .get(c_idx)
                .copied()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(f64::INFINITY);
            row_eps.push(ec);
        }
    }
    for j in 0..p {
        for sgn in [1.0f64, -1.0f64] {
            for col in 0..d {
                let val = if col == j {
                    sgn
                } else if col == p {
                    0.5
                } else {
                    0.0
                };
                rws.a_buf.push(val);
            }
            rws.b_buf.push(1.0);
            if track_eps {
                row_eps.push(0.0);
            }
        }
    }
    for col in 0..d {
        rws.a_buf.push(if col == p { 1.0 } else { 0.0 });
    }
    rws.b_buf.push(2.0);
    if track_eps {
        row_eps.push(0.0);
    }

    rws.lp.reset_in_place(d, &rws.c_buf, &rws.a_buf, &rws.b_buf);
    rws.lp.set_deadline(deadline);
    let cert = rws.lp.solve();
    if cert.status == LpStatus::IterationLimit && deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }

    let zero_area_cap = (1e-6 * r_cut).min(1e-12);
    let m_lp = rws.b_buf.len();
    if track_eps
        && (cert.status == LpStatus::Infeasible
            || (cert.status == LpStatus::Optimal
                && cert.x.len() == d
                && cert.x[p] <= zero_area_cap))
        && cert.y.len() == m_lp
        && cert.y.iter().all(|&yv| yv.is_finite() && yv >= -1e-11)
    {
        rws.y_pos_buf.clear();
        rws.y_pos_buf.extend(cert.y.iter().map(|&v| v.max(0.0)));
        if eval_lp_weak_duality_bound(
            &rws.a_buf,
            &rws.b_buf,
            &rws.y_pos_buf,
            Some(&row_eps),
            0,
            p,
            d,
            p,
            cert.status,
            zero_area_cap,
            false,
            &mut rws.col_buf,
        )
        .is_some()
        {
            return Ok(FacetAnchorOutcome::ZeroMeasureOrRedundant);
        }
    }

    if cert.status == LpStatus::Optimal && cert.x.len() == d && cert.x[p] > 0.0 {
        Ok(FacetAnchorOutcome::Anchor(cert.x[0..p].to_vec()))
    } else {
        Ok(FacetAnchorOutcome::Unknown)
    }
}

/// Facet-restricted Chebyshev ball LP returning an interior point when strictly positive.
pub(crate) fn solve_facet_chebyshev_anchor_lp(
    prob: &NormalizedProblem<'_>,
    facets: &FacetBatch,
    f_idx: usize,
    deadline: Option<Instant>,
    rws: &mut RescueWorkspace,
) -> Result<Option<Vec<f64>>, SolveStatus> {
    match solve_facet_chebyshev_anchor_lp_certified(
        prob, facets, f_idx, None, false, 0.0, 0.0, deadline, rws,
    )? {
        FacetAnchorOutcome::Anchor(pt) => Ok(Some(pt)),
        FacetAnchorOutcome::ZeroMeasureOrRedundant | FacetAnchorOutcome::Unknown => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkt::RowKind;
    use empqp_core::types::MpqpRaw;

    fn make_2d_box_raw() -> MpqpRaw {
        MpqpRaw {
            n: 1,
            m: 2,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-1.0, 0.0],
            a: vec![1.0, -1.0],
            b: vec![0.5, 0.5],
            b_th: vec![0.0, 0.0, 0.0, 0.0],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        }
    }

    #[test]
    fn outer_cut_cache_certifies_outward_shift_and_rejects_inward_shift() {
        let raw = make_2d_box_raw();
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut rws = RescueWorkspace::default();
        let r_cut = 1e-6;
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let a_prev = [inv_s2, inv_s2];
        let b_prev = 0.8;

        rws.push_outer_cut(&prob, &a_prev, b_prev, 1e-9);
        assert!(certify_facet_is_outer_domain_boundary(
            &prob,
            &[],
            &[],
            &rws.outer_cuts,
            &a_prev,
            b_prev,
            r_cut,
        ));
        assert!(certify_facet_is_outer_domain_boundary(
            &prob,
            &[],
            &[],
            &rws.outer_cuts,
            &a_prev,
            b_prev + 0.05,
            r_cut,
        ));
        // Shifting inward by 10 * r_cut MUST NOT certify below r_cut.
        assert!(!certify_facet_is_outer_domain_boundary(
            &prob,
            &[],
            &[],
            &rws.outer_cuts,
            &a_prev,
            b_prev - 10.0 * r_cut,
            r_cut,
        ));
        // Problem change clears cached cuts cleanly.
        let mut raw2 = make_2d_box_raw();
        raw2.thmax = vec![2.0, 2.0];
        let prob2 = NormalizedProblem::from_raw(&raw2).unwrap();
        rws.sync_outer_cuts(&prob2);
        assert!(rws.outer_cuts.is_empty());
    }

    #[test]
    fn facet_anchor_lp_certifies_redundant_facet_and_respects_row_err_padding() {
        let raw = make_2d_box_raw();
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut rws = RescueWorkspace::default();
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

        // Square [-0.5, 0.5]^2 plus strictly redundant facet `(x + y)/sqrt(2) <= 0.85` (> sqrt(2)*0.5 = 0.7071).
        let facets_vec = vec![
            MinimalFacet {
                orig_row: 0,
                kind: RowKind::Inactive(0),
                copy_kinds: Vec::new(),
                touches_domain_boundary: false,
                normal: vec![1.0, 0.0],
                rhs: 0.5,
                witness: None,
            },
            MinimalFacet {
                orig_row: 1,
                kind: RowKind::Inactive(1),
                copy_kinds: Vec::new(),
                touches_domain_boundary: false,
                normal: vec![0.0, 1.0],
                rhs: 0.5,
                witness: None,
            },
            MinimalFacet {
                orig_row: 2,
                kind: RowKind::Dual(0),
                copy_kinds: Vec::new(),
                touches_domain_boundary: false,
                normal: vec![inv_s2, inv_s2],
                rhs: 0.85,
                witness: None,
            },
        ];
        let batch = FacetBatch::from_facets(&facets_vec, 2);

        // Tight error bounds on a certified full-dimensional Region (`is_region = true, r_c = 0.5 >= r_cut`):
        // facet 2 is certified redundant (`ZeroMeasureOrRedundant`), facet 0 has positive Anchor.
        let tight_errs = [1e-13, 1e-13, 1e-13];
        assert!(matches!(
            solve_facet_chebyshev_anchor_lp_certified(
                &prob,
                &batch,
                2,
                Some(&tight_errs),
                true,
                0.5,
                1e-6,
                None,
                &mut rws,
            )
            .unwrap(),
            FacetAnchorOutcome::ZeroMeasureOrRedundant
        ));
        assert!(matches!(
            solve_facet_chebyshev_anchor_lp_certified(
                &prob,
                &batch,
                0,
                Some(&tight_errs),
                true,
                0.5,
                1e-6,
                None,
                &mut rws,
            )
            .unwrap(),
            FacetAnchorOutcome::Anchor(_)
        ));

        // Thin / DemoteThin cell (`!is_region`, even if `r_c >= r_cut`): MUST NOT certify ZeroMeasureOrRedundant.
        assert!(matches!(
            solve_facet_chebyshev_anchor_lp_certified(
                &prob,
                &batch,
                2,
                Some(&tight_errs),
                false,
                0.5,
                1e-6,
                None,
                &mut rws,
            )
            .unwrap(),
            FacetAnchorOutcome::Unknown
        ));

        // Fail-closed: huge error padding overlaps the square, so facet 2 MUST NOT be certified redundant.
        let huge_errs = [0.2, 0.2, 0.2];
        assert!(matches!(
            solve_facet_chebyshev_anchor_lp_certified(
                &prob,
                &batch,
                2,
                Some(&huge_errs),
                true,
                0.5,
                1e-6,
                None,
                &mut rws,
            )
            .unwrap(),
            FacetAnchorOutcome::Unknown
        ));
    }
}
