//! Global uncovered-domain gap auditor (`>= min_norm_radius`) directly against `&MpqpRaw`.
//!
//! # Architectural Boundary
//! Certifies that no primal-feasible uncovered subset of `K_norm` contains an inscribed Euclidean
//! ball of radius `>= min_norm_radius`. Combines outward facet ray-stepping from every emitted region
//! (stepping cleanly across certified `< min_norm_radius` thin critical regions so sandwiched large
//! regions cannot hide behind thin seams) with deterministic Halton interior domain probes.
//!
//! # Key Types
//! - `GapAuditCaches` & `CachedFarkasCut`: Reusable caches storing certified global Farkas infeasibility
//!   halfspaces, certified `< r_cut` thin critical regions (`CachedThinPoly`), and BVH query stamps.
//! - `FacetAnchorScratch`: Reusable LP workspace computing interior facet anchors when projection misses.
//!
//! # Core Functions & Data Flow
//! - `audit_uncovered_gaps_with_bvh`:
//!   Generate outward facet probes and Halton probes, filter covered points via `OverlapBvh::query_point`
//!   and cached Farkas/thin-CR certificates, and invoke [`crate::gap_witness::audit_uncovered_witness`].
//! - `solve_cheb_free_dims_with_deadline` & `solve_cheb_free_dims_rcut`: Project normalized halfspaces onto
//!   `free_dims` (`scale > 0`) and solve certified mixed-precision/`f64` Chebyshev ball LPs.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::eft::eft_dot_value;
use empqp_core::lp::{solve_chebyshev_ball_lp, CenterVec, ChebLpResult, ChebStatus};
use empqp_core::lp_f32::{solve_chebyshev_ball_lp_fast_opts, ChebLpScratch};
use empqp_core::types::{ExplicitSolution, MpqpRaw};
use empqp_online::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use crate::bvh_overlap::OverlapBvh;
use crate::gap_witness::{audit_uncovered_witness, CachedThinPoly, WitnessOutcome};
use crate::geometry::{
    audit_primal_feasibility_with_eq_reduction, l2_norm_safe, online_z_violates_row_feas,
    EqReduction, NormalizedRegion, PrimalFeasAudit, RawNormDomain,
};
use crate::types::{merge_accs_into_report, LocalVerifyAcc, VerifyConfig, VerifyReport};

/// Solve normalized Chebyshev ball LP over `dom.free_dims` (full center & bounds for `r >= 0`).
pub(crate) fn solve_cheb_free_dims_with_deadline(
    dom: &RawNormDomain,
    a_rows: &[f64],
    b_rhs: &[f64],
    q: usize,
    deadline: Option<Instant>,
) -> ChebLpResult {
    solve_cheb_free_dims_rcut(dom, a_rows, b_rhs, q, -1e-12, deadline)
}

/// Solve normalized Chebyshev ball LP over `dom.free_dims` with early-cutoff threshold `r_cut`
/// via `empqp_core::lp_f32` + `empqp_core::lp::solve_chebyshev_ball_lp`.
pub(crate) fn solve_cheb_free_dims_rcut(
    dom: &RawNormDomain,
    a_rows: &[f64],
    b_rhs: &[f64],
    q: usize,
    r_cut: f64,
    deadline: Option<Instant>,
) -> ChebLpResult {
    let mut a_proj = Vec::with_capacity(q * dom.free_dims.len());
    let mut b_proj = Vec::with_capacity(q);
    let mut cheb_scratch = ChebLpScratch::new();
    solve_cheb_free_dims_rcut_ws(
        dom,
        a_rows,
        b_rhs,
        q,
        r_cut,
        deadline,
        &mut a_proj,
        &mut b_proj,
        &mut cheb_scratch,
    )
}

/// Zero-allocation reusable-scratch variant of [`solve_cheb_free_dims_rcut`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_cheb_free_dims_rcut_ws(
    dom: &RawNormDomain,
    a_rows: &[f64],
    b_rhs: &[f64],
    q: usize,
    r_cut: f64,
    deadline: Option<Instant>,
    a_proj: &mut Vec<f64>,
    b_proj: &mut Vec<f64>,
    cheb_scratch: &mut ChebLpScratch,
) -> ChebLpResult {
    assert_eq!(a_rows.len(), q * dom.p);
    assert_eq!(b_rhs.len(), q);
    let p = dom.p;
    if dom.empty_domain {
        return ChebLpResult {
            status: ChebStatus::Infeasible,
            center: CenterVec::zeros(p),
            radius: f64::NEG_INFINITY,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: -1.0,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations: 0,
        };
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return ChebLpResult {
            status: ChebStatus::NumericalError,
            center: CenterVec::zeros(p),
            radius: f64::NEG_INFINITY,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: f64::INFINITY,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations: 0,
        };
    }

    let p_eff = dom.free_dims.len();
    if p_eff == 0 {
        for i in 0..q {
            let row = &a_rows[i * p..(i + 1) * p];
            let sc = row
                .iter()
                .fold(1.0 + b_rhs[i].abs(), |acc, &v| acc.max(v.abs()));
            if !b_rhs[i].is_finite() || b_rhs[i] < -1e-12 * sc {
                return ChebLpResult {
                    status: ChebStatus::Infeasible,
                    center: CenterVec::zeros(p),
                    radius: f64::NEG_INFINITY,
                    r_lower_64: f64::NEG_INFINITY,
                    r_upper_64: -1.0,
                    dual_y: Vec::new(),
                    active_rows: vec![i],
                    iterations: 0,
                };
            }
        }
        return ChebLpResult {
            status: ChebStatus::Optimal,
            center: CenterVec::zeros(p),
            radius: 0.0,
            r_lower_64: 0.0,
            r_upper_64: 0.0,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations: 0,
        };
    }

    a_proj.clear();
    b_proj.clear();
    for i in 0..q {
        let row = &a_rows[i * p..(i + 1) * p];
        let sc = row.iter().fold(b_rhs[i].abs(), |acc, &v| {
            let av = v.abs();
            if av.is_nan() || av > acc {
                av
            } else {
                acc
            }
        });
        let start = a_proj.len();
        for &fj in &dom.free_dims {
            a_proj.push(row[fj]);
        }
        let nrm = l2_norm_safe(&a_proj[start..]);
        if !nrm.is_finite() || !sc.is_finite() || !b_rhs[i].is_finite() {
            return ChebLpResult {
                status: ChebStatus::NumericalError,
                center: CenterVec::zeros(p),
                radius: f64::NEG_INFINITY,
                r_lower_64: f64::NEG_INFINITY,
                r_upper_64: f64::INFINITY,
                dual_y: Vec::new(),
                active_rows: vec![i],
                iterations: 0,
            };
        }
        if !(nrm > 1e-14 * sc) {
            a_proj.truncate(start);
            let infeasible_zero = if sc == 0.0 {
                b_rhs[i] < 0.0
            } else {
                b_rhs[i] < -1e-12 * sc
            };
            if infeasible_zero {
                return ChebLpResult {
                    status: ChebStatus::Infeasible,
                    center: CenterVec::zeros(p),
                    radius: f64::NEG_INFINITY,
                    r_lower_64: f64::NEG_INFINITY,
                    r_upper_64: -1.0,
                    dual_y: Vec::new(),
                    active_rows: vec![i],
                    iterations: 0,
                };
            }
        } else if (nrm - 1.0).abs() > 1e-12 {
            let inv = 1.0 / nrm;
            if inv.is_finite() {
                for v in &mut a_proj[start..] {
                    *v *= inv;
                }
                b_proj.push(b_rhs[i] * inv);
            } else {
                for v in &mut a_proj[start..] {
                    *v /= nrm;
                }
                b_proj.push(b_rhs[i] / nrm);
            }
        } else {
            b_proj.push(b_rhs[i]);
        }
    }

    let q_kept = b_proj.len();
    cheb_scratch.set_deadline(deadline);
    let f32_res = solve_chebyshev_ball_lp_fast_opts(
        cheb_scratch,
        a_proj,
        b_proj,
        None,
        q_kept,
        p_eff,
        true,
        true,
        false,
        r_cut,
    );
    let res_proj = if f32_res.status == ChebStatus::Infeasible
        || (f32_res.status == ChebStatus::Optimal
            && (f32_res.r_upper_64 <= r_cut || f32_res.r_upper_64 - f32_res.r_lower_64 <= 1e-9))
    {
        f32_res
    } else if deadline.is_some_and(|dl| Instant::now() >= dl) {
        ChebLpResult {
            status: ChebStatus::NumericalError,
            center: CenterVec::new(),
            radius: f64::NEG_INFINITY,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: f64::INFINITY,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations: 0,
        }
    } else {
        solve_chebyshev_ball_lp(a_proj, b_proj, None, q_kept, p_eff, true)
    };

    let mut full_c = vec![0.0f64; p];
    for (fj, &orig_j) in dom.free_dims.iter().enumerate() {
        if fj < res_proj.center.len() {
            full_c[orig_j] = res_proj.center[fj];
        }
    }
    ChebLpResult {
        status: res_proj.status,
        center: CenterVec::from_vec(full_c),
        radius: res_proj.radius,
        r_lower_64: res_proj.r_lower_64,
        r_upper_64: res_proj.r_upper_64,
        dual_y: Vec::new(),
        active_rows: Vec::new(),
        iterations: res_proj.iterations,
    }
}

/// Shared immutable row metadata computed once per gap audit and borrowed by all workers.
pub(crate) struct GapProblemMeta {
    pub a_row_norms: Vec<f64>,
    pub is_eq: Vec<bool>,
    pub eq_reduction: OnceLock<Option<EqReduction>>,
}

impl GapProblemMeta {
    pub(crate) fn from_raw(raw: &MpqpRaw) -> Self {
        let (n, m) = (raw.n, raw.m);
        let a_row_norms: Vec<f64> = (0..m)
            .map(|i| l2_norm_safe(&raw.a[i * n..(i + 1) * n]))
            .collect();
        let mut is_eq = vec![false; m];
        for &e in &raw.eq {
            is_eq[e as usize] = true;
        }
        Self {
            a_row_norms,
            is_eq,
            eq_reduction: OnceLock::new(),
        }
    }

    #[cold]
    #[inline(never)]
    fn get_eq_reduction_cold(&self, raw: &MpqpRaw, dom: &RawNormDomain) -> Option<&EqReduction> {
        self.eq_reduction
            .get_or_init(|| EqReduction::try_build(raw, dom))
            .as_ref()
    }

    #[inline]
    pub(crate) fn get_eq_reduction(
        &self,
        raw: &MpqpRaw,
        dom: &RawNormDomain,
    ) -> Option<&EqReduction> {
        if raw.n_eq == 0 {
            None
        } else {
            self.get_eq_reduction_cold(raw, dom)
        }
    }
}

/// Certified Farkas infeasible halfspace `unit_a^T theta_norm <= unit_b` (`||unit_a||_2 == 1`).
#[derive(Clone, Debug)]
pub(crate) struct CachedFarkasCut {
    pub unit_a: Vec<f64>,
    pub unit_b: f64,
}

impl CachedFarkasCut {
    /// Normalize a raw certified Farkas cut `a_cut^T theta_norm <= b_cut` to unit 2-norm.
    pub(crate) fn from_raw(a_cut: &[f64], b_cut: f64) -> Option<Self> {
        let nrm = l2_norm_safe(a_cut);
        if !nrm.is_finite() || !(nrm > 1e-14) || !b_cut.is_finite() {
            return None;
        }
        let unit_a: Vec<f64> = a_cut.iter().map(|&v| v / nrm).collect();
        let unit_b = b_cut / nrm;
        if !unit_b.is_finite() || !unit_a.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { unit_a, unit_b })
    }

    /// Returns `true` iff this certified cut strictly separates `theta_norm`
    /// (`unit_a^T theta_norm > unit_b + tol`), proving `theta_norm` is in the infeasible halfspace.
    #[inline]
    pub(crate) fn strictly_separates(&self, theta_norm: &[f64], tol: f64) -> bool {
        eft_dot_value(&self.unit_a, theta_norm) > self.unit_b + tol
    }
}

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

#[inline]
fn thin_poly_approx_eq(a: &CachedThinPoly, b: &CachedThinPoly) -> bool {
    a.is_exact_cr == b.is_exact_cr
        && a.p_eff == b.p_eff
        && a.q == b.q
        && a.aabb_lo_free
            .iter()
            .zip(b.aabb_lo_free.iter())
            .all(|(&x, &y)| (x - y).abs() <= 1e-11)
        && a.aabb_hi_free
            .iter()
            .zip(b.aabb_hi_free.iter())
            .all(|(&x, &y)| (x - y).abs() <= 1e-11)
        && a.unit_b
            .iter()
            .zip(b.unit_b.iter())
            .all(|(&x, &y)| (x - y).abs() <= 1e-11)
        && a.unit_a_free
            .iter()
            .zip(b.unit_a_free.iter())
            .all(|(&x, &y)| (x - y).abs() <= 1e-11)
}

/// Non-blocking cross-worker cache hub for certified Farkas cuts (cap 256) and thin CRs (cap 512).
pub(crate) struct SharedGapHub {
    farkas_len: AlignedAtomicUsize,
    thin_len: AlignedAtomicUsize,
    farkas: RwLock<Vec<CachedFarkasCut>>,
    thin: RwLock<Vec<CachedThinPoly>>,
}

impl SharedGapHub {
    pub(crate) fn new() -> Self {
        Self {
            farkas_len: AlignedAtomicUsize(AtomicUsize::new(0)),
            thin_len: AlignedAtomicUsize(AtomicUsize::new(0)),
            farkas: RwLock::new(Vec::new()),
            thin: RwLock::new(Vec::new()),
        }
    }

    pub(crate) fn sync_into(&self, caches: &mut GapAuditCaches<'_>) {
        let shared_f = self.farkas_len.0.load(Ordering::Acquire);
        if shared_f > caches.synced_farkas_len && caches.farkas_cuts.len() < 256 {
            if let Ok(guard) = self.farkas.try_read() {
                let n = guard.len();
                for cut in guard.iter().skip(caches.synced_farkas_len) {
                    if caches.farkas_cuts.len() >= 256 {
                        break;
                    }
                    if !caches.farkas_cuts.iter().any(|c| {
                        eft_dot_value(&c.unit_a, &cut.unit_a) > 1.0 - 1e-7
                            && (c.unit_b - cut.unit_b).abs() <= 1e-7
                    }) {
                        caches.farkas_cuts.push(cut.clone());
                    }
                }
                caches.synced_farkas_len = n;
            }
        }
        let shared_t = self.thin_len.0.load(Ordering::Acquire);
        if shared_t > caches.synced_thin_len && caches.thin_polys.len() < 512 {
            if let Ok(guard) = self.thin.try_read() {
                let n = guard.len();
                for tp in guard.iter().skip(caches.synced_thin_len) {
                    if caches.thin_polys.len() >= 512 {
                        break;
                    }
                    if !caches
                        .thin_polys
                        .iter()
                        .any(|existing| thin_poly_approx_eq(existing, tp))
                    {
                        let _ = caches.push_thin_poly(tp.clone());
                    }
                }
                caches.synced_thin_len = n;
            }
        }
    }

    pub(crate) fn publish_farkas_cut(&self, cut: &CachedFarkasCut) {
        if self.farkas_len.0.load(Ordering::Relaxed) >= 256 {
            return;
        }
        if let Ok(mut guard) = self.farkas.try_write() {
            if guard.len() < 256
                && !guard.iter().any(|c| {
                    eft_dot_value(&c.unit_a, &cut.unit_a) > 1.0 - 1e-7
                        && (c.unit_b - cut.unit_b).abs() <= 1e-7
                })
            {
                guard.push(cut.clone());
                self.farkas_len.0.store(guard.len(), Ordering::Release);
            }
        }
    }

    pub(crate) fn publish_thin_poly(&self, tp: &CachedThinPoly) {
        if self.thin_len.0.load(Ordering::Relaxed) >= 512 {
            return;
        }
        if let Ok(mut guard) = self.thin.try_write() {
            if guard.len() >= 512 {
                return;
            }
            if !tp.is_exact_cr && guard.iter().filter(|e| !e.is_exact_cr).count() >= 256 {
                return;
            }
            if !guard.iter().any(|e| thin_poly_approx_eq(e, tp)) {
                guard.push(tp.clone());
                self.thin_len.0.store(guard.len(), Ordering::Release);
            }
        }
    }
}

pub(crate) struct GapAuditCaches<'a> {
    pub meta: &'a GapProblemMeta,
    pub farkas_cuts: Vec<CachedFarkasCut>,
    pub thin_polys: Vec<CachedThinPoly>,
    pub n_stepb_thin: usize,
    pub last_hit_region: Option<usize>,
    /// Lazily allocated only if Step B cutting-plane LP actually runs (`Vec::new()` initially).
    pub reg_stamp: Vec<u32>,
    pub thin_stamp: Vec<u32>,
    pub cur_stamp: u32,
    pub synced_farkas_len: usize,
    pub synced_thin_len: usize,
}

impl<'a> GapAuditCaches<'a> {
    pub(crate) fn new(meta: &'a GapProblemMeta) -> Self {
        Self {
            meta,
            farkas_cuts: Vec::new(),
            thin_polys: Vec::new(),
            n_stepb_thin: 0,
            last_hit_region: None,
            reg_stamp: Vec::new(),
            thin_stamp: Vec::new(),
            cur_stamp: 0,
            synced_farkas_len: 0,
            synced_thin_len: 0,
        }
    }

    #[inline]
    pub(crate) fn next_stamp(&mut self) -> u32 {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.reg_stamp.fill(0);
            self.thin_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.cur_stamp
    }

    #[inline]
    pub(crate) fn is_farkas_infeasible(&self, theta_norm: &[f64]) -> bool {
        self.farkas_cuts
            .iter()
            .any(|c| eft_dot_value(&c.unit_a, theta_norm) > c.unit_b + 1e-9)
    }

    pub(crate) fn try_cache_farkas_cut(&mut self, cut: &CachedFarkasCut) -> bool {
        if self.farkas_cuts.len() >= 256 {
            return false;
        }
        if self.farkas_cuts.iter().any(|c| {
            eft_dot_value(&c.unit_a, &cut.unit_a) > 1.0 - 1e-7
                && (c.unit_b - cut.unit_b).abs() <= 1e-7
        }) {
            return false;
        }
        self.farkas_cuts.push(cut.clone());
        true
    }

    /// Insert a certified thin poly into the cache (cap `512` total, Step-B non-exact cells capped at `256`
    /// so exact thin CR slots are never crowded out). Returns `Err(tp)` unchanged on cap overflow so callers
    /// can still execute exact `ray_exit_step_free` without cloning or losing sandwiched gaps.
    pub(crate) fn push_thin_poly(&mut self, tp: CachedThinPoly) -> Result<usize, CachedThinPoly> {
        if self.thin_polys.len() >= 512 || (!tp.is_exact_cr && self.n_stepb_thin >= 256) {
            return Err(tp);
        }
        let idx = self.thin_polys.len();
        if !tp.is_exact_cr {
            self.n_stepb_thin += 1;
        }
        self.thin_polys.push(tp);
        if self.thin_stamp.len() <= idx {
            self.thin_stamp.resize(idx + 1, 0);
        }
        Ok(idx)
    }

    /// Check if `theta_norm` lies strictly inside a cached `is_exact_cr` thin critical region
    /// (`Some(Some(tp_idx))`), or inside a certified Step-B thin hole poly (`Some(None)`).
    pub(crate) fn check_thin_poly_hit(
        &self,
        dom: &RawNormDomain,
        regions: &[NormalizedRegion],
        theta_norm: &[f64],
        r_cut: f64,
    ) -> Option<Option<usize>> {
        let p_eff = dom.free_dims.len();
        if p_eff == 0 || self.thin_polys.is_empty() {
            return None;
        }
        for (idx, tp) in self.thin_polys.iter().enumerate() {
            if tp.p_eff != p_eff || !tp.in_aabb_free(theta_norm, &dom.free_dims, 1e-9) {
                continue;
            }
            let mv = tp.max_violation_free(theta_norm, &dom.free_dims);
            if tp.is_exact_cr {
                if mv < -1e-11 {
                    return Some(Some(idx));
                }
            } else if mv <= 1e-11
                && tp.separators.iter().all(|&(r_m, f_m)| {
                    regions[r_m].other_facets_min_slack(f_m, theta_norm) >= 2.0 * r_cut + 1e-9
                })
            {
                return Some(None);
            }
        }
        None
    }
}

/// Deterministically keyed candidate gap witness collected per worker before global ball dedup.
pub(crate) struct GapWitnessRecord {
    pub key: (usize, usize),
    pub probe: Vec<f64>,
    pub center: Vec<f64>,
    pub radius: f64,
    pub is_true_gap: bool,
    pub reason: String,
}

/// Per-worker gap-audit accumulator merged deterministically after joining.
#[derive(Default)]
pub(crate) struct GapWorkerAcc {
    pub local_gaps: Vec<(Vec<f64>, f64)>,
    pub witnesses: Vec<GapWitnessRecord>,
    pub acc: LocalVerifyAcc,
    pub timed_out: bool,
}

impl GapWorkerAcc {
    #[inline]
    pub(crate) fn is_covered_by_local_gap(&self, pt: &[f64], r_cut: f64) -> bool {
        self.local_gaps
            .iter()
            .any(|(gc, gr)| l2_dist(gc, pt) <= (*gr).max(r_cut))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_gap(
        &mut self,
        key: (usize, usize),
        probe: &[f64],
        center: Vec<f64>,
        radius: f64,
        r_cut: f64,
        is_true_gap: bool,
        reason: String,
    ) {
        if self.is_covered_by_local_gap(&center, r_cut) {
            return;
        }
        let store_r = radius.max(r_cut);
        self.local_gaps.push((center.clone(), store_r));
        self.witnesses.push(GapWitnessRecord {
            key,
            probe: probe.to_vec(),
            center,
            radius: store_r,
            is_true_gap,
            reason,
        });
    }

    #[inline]
    pub(crate) fn record_unresolved(&mut self, key: (usize, usize), reason: String, cap: usize) {
        self.acc.unresolved_gaps += 1;
        self.acc.push_tagged_reason(key, reason, cap);
    }
}

fn merge_gap_workers_into_report(
    workers: Vec<GapWorkerAcc>,
    r_cut: f64,
    report: &mut VerifyReport,
    cap: usize,
) {
    let remaining_cap = cap.saturating_sub(report.fail_reasons.len());
    let mut all_witnesses: Vec<GapWitnessRecord> = Vec::new();
    let mut all_accs: Vec<LocalVerifyAcc> = Vec::with_capacity(workers.len() + 1);
    let mut any_timed_out = false;
    for w in workers {
        any_timed_out |= w.timed_out;
        all_witnesses.extend(w.witnesses);
        all_accs.push(w.acc);
    }

    // Stable sort by deterministic key (`(r_idx, f_idx)` for Source 1, `(usize::MAX, k)` for Source 2),
    // then run uniform ball deduplication so multi-thread hits on the same gap never double-count.
    all_witnesses.sort_by_key(|w| w.key);
    let mut accepted_balls: Vec<(Vec<f64>, f64)> = Vec::new();
    let mut witness_acc = LocalVerifyAcc::default();
    for w in all_witnesses {
        let dup = accepted_balls.iter().any(|(gc, gr)| {
            let lim = gr.max(r_cut);
            l2_dist(gc, &w.center) <= lim || l2_dist(gc, &w.probe) <= lim
        });
        if dup {
            continue;
        }
        accepted_balls.push((w.center, w.radius));
        if w.is_true_gap {
            witness_acc.true_gaps += 1;
        } else {
            witness_acc.unresolved_gaps += 1;
        }
        witness_acc.push_tagged_reason(w.key, w.reason, remaining_cap);
    }
    all_accs.push(witness_acc);
    merge_accs_into_report(all_accs, report, cap);

    if any_timed_out {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[timeout] verification max_time_secs reached during gap audit".to_string(),
            cap,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_source1_region(
    r_idx: usize,
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    bvh_hits: &mut Vec<usize>,
    solver_cell: &OnceLock<Result<OnlineSolver, String>>,
    ws: &mut OnlineWorkspace,
    caches: &mut GapAuditCaches<'_>,
    hub: Option<&SharedGapHub>,
    strict_convex: bool,
    r_cut: f64,
    cover_tol: f64,
    deadline: Option<Instant>,
    timed_out_flag: Option<&AtomicBool>,
    remaining_cap: usize,
    probe: &mut [f64],
    theta_f: &mut [f64],
    f_scratch: &mut FacetAnchorScratch,
    worker_acc: &mut GapWorkerAcc,
) {
    // Scope online `local_gaps` suppression strictly to this single region `r_idx` (owned by one thread
    // in identical `f_idx` order across 1T and NT); cross-region ball dedup runs deterministically at merge!
    worker_acc.local_gaps.clear();
    let p = dom.p;
    let reg = &regions[r_idx];
    if reg.cheb_lp.status != ChebStatus::Optimal {
        return;
    }
    let anchor_c = reg.cheb_lp.center.as_slice();
    for f_idx in 0..reg.q {
        if worker_acc.timed_out || timed_out_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            worker_acc.timed_out = true;
            return;
        }
        if !reg.valid_row[f_idx] {
            continue;
        }
        let (unit_a, unit_b) = (&reg.unit_a[f_idx * p..(f_idx + 1) * p], reg.unit_b[f_idx]);
        if dom.is_on_k_boundary(unit_a, unit_b) {
            continue;
        }
        if !find_facet_interior_anchor(
            dom, reg, f_idx, unit_a, unit_b, anchor_c, f_scratch, deadline, theta_f,
        ) {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                worker_acc.timed_out = true;
                if let Some(flag) = timed_out_flag {
                    flag.store(true, Ordering::Relaxed);
                }
                return;
            }
            continue;
        }
        let delta_max = dom.ray_max_in_k(theta_f, unit_a);
        if delta_max < r_cut {
            continue;
        }

        let key = (r_idx, f_idx);
        let (mut delta, mut prev_delta, mut probes_done) = (r_cut, 0.0f64, 0usize);
        while delta <= delta_max && probes_done < 12 {
            probes_done += 1;
            for j in 0..p {
                probe[j] = theta_f[j] + delta * unit_a[j];
            }
            if dom.k_norm_violation(probe) > 1e-9 {
                break;
            }
            if let Some(hit_r) = find_covering_region_prefer_other(
                regions,
                bvh,
                probe,
                cover_tol,
                Some(r_idx),
                &mut caches.last_hit_region,
            ) {
                if hit_r != r_idx && probes_done == 1 {
                    break;
                }
                if probes_done > 1 && prev_delta >= r_cut {
                    let mid = (0.5 * (prev_delta + delta)).max(r_cut);
                    let mid_pt: Vec<f64> = (0..p).map(|j| theta_f[j] + mid * unit_a[j]).collect();
                    if find_covering_region(
                        regions,
                        bvh,
                        &mid_pt,
                        cover_tol,
                        &mut caches.last_hit_region,
                    )
                    .is_none()
                    {
                        if let Some(h) = hub {
                            h.sync_into(caches);
                        }
                        let _ = audit_uncovered_witness(
                            raw,
                            dom,
                            regions,
                            bvh,
                            bvh_hits,
                            solver_cell,
                            ws,
                            caches,
                            hub,
                            strict_convex,
                            &mid_pt,
                            key,
                            r_cut,
                            cover_tol,
                            deadline,
                            timed_out_flag,
                            remaining_cap,
                            worker_acc,
                        );
                        if worker_acc.timed_out || deadline.is_some_and(|dl| Instant::now() >= dl) {
                            worker_acc.timed_out = true;
                            if let Some(flag) = timed_out_flag {
                                flag.store(true, Ordering::Relaxed);
                            }
                            return;
                        }
                    }
                }
                break;
            }
            if let Some(h) = hub {
                h.sync_into(caches);
            }
            if caches.is_farkas_infeasible(probe) {
                break;
            }
            let outcome = audit_uncovered_witness(
                raw,
                dom,
                regions,
                bvh,
                bvh_hits,
                solver_cell,
                ws,
                caches,
                hub,
                strict_convex,
                probe,
                key,
                r_cut,
                cover_tol,
                deadline,
                timed_out_flag,
                remaining_cap,
                worker_acc,
            );
            if worker_acc.timed_out || deadline.is_some_and(|dl| Instant::now() >= dl) {
                worker_acc.timed_out = true;
                if let Some(flag) = timed_out_flag {
                    flag.store(true, Ordering::Relaxed);
                }
                return;
            }
            match outcome {
                WitnessOutcome::Infeasible => break,
                WitnessOutcome::CoveredByThin(tp_idx) => {
                    // Step across the certified `< r_cut` thin CR so sandwiched big CRs are NEVER missed!
                    let t_exit =
                        caches.thin_polys[tp_idx].ray_exit_step_free(probe, unit_a, &dom.free_dims);
                    prev_delta = delta;
                    delta += t_exit + r_cut;
                }
                WitnessOutcome::CoveredByThinUncached(tp) => {
                    // Exact ray-exit step even when thin-CR cache is full (512): zero sandwiched gaps skipped!
                    let t_exit = tp.ray_exit_step_free(probe, unit_a, &dom.free_dims);
                    prev_delta = delta;
                    delta += t_exit + r_cut;
                }
                WitnessOutcome::Covered => {
                    if worker_acc.is_covered_by_local_gap(probe, r_cut) {
                        break;
                    }
                    prev_delta = delta;
                    delta *= 10.0;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_source2_probe(
    k: usize,
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    bvh_hits: &mut Vec<usize>,
    solver_cell: &OnceLock<Result<OnlineSolver, String>>,
    ws: &mut OnlineWorkspace,
    caches: &mut GapAuditCaches<'_>,
    hub: Option<&SharedGapHub>,
    strict_convex: bool,
    r_cut: f64,
    cover_tol: f64,
    deadline: Option<Instant>,
    timed_out_flag: Option<&AtomicBool>,
    remaining_cap: usize,
    probe: &mut [f64],
    worker_acc: &mut GapWorkerAcc,
) {
    worker_acc.local_gaps.clear();
    let p = dom.p;
    for j in 0..p {
        probe[j] = if dom.s[j] > 0.0 {
            2.0 * halton(k, prime_for_dim(j)) - 1.0
        } else {
            0.0
        };
    }
    if dom.k_norm_violation(probe) > 0.0 || caches.is_farkas_infeasible(probe) {
        return;
    }
    if find_covering_region(regions, bvh, probe, cover_tol, &mut caches.last_hit_region).is_none() {
        if let Some(h) = hub {
            h.sync_into(caches);
            if caches.is_farkas_infeasible(probe) {
                return;
            }
        }
        let _ = audit_uncovered_witness(
            raw,
            dom,
            regions,
            bvh,
            bvh_hits,
            solver_cell,
            ws,
            caches,
            hub,
            strict_convex,
            probe,
            (usize::MAX, k),
            r_cut,
            cover_tol,
            deadline,
            timed_out_flag,
            remaining_cap,
            worker_acc,
        );
    }
}

struct EmptyAuditSubPoly {
    a_rows: Vec<f64>,
    b_rhs: Vec<f64>,
    r_upper: f64,
    center: Vec<f64>,
}

enum EmptySplitOutcome {
    Split,
    TimedOut,
    Failed(String),
}

fn poly_has_similar_halfspace_free(
    dom: &RawNormDomain,
    a_rows: &[f64],
    b_rhs: &[f64],
    cand_a: &[f64],
    cand_b: f64,
) -> bool {
    let p = dom.p;
    let cand_nrm = dom
        .free_dims
        .iter()
        .fold(0.0f64, |acc, &fj| fmadd(cand_a[fj], cand_a[fj], acc))
        .sqrt();
    if !cand_nrm.is_finite() || cand_nrm <= 1e-14 || !cand_b.is_finite() {
        return true;
    }
    let inv_c = 1.0 / cand_nrm;
    let cb = cand_b * inv_c;
    if !cb.is_finite() {
        return true;
    }
    for (i, &bi) in b_rhs.iter().enumerate() {
        let row = &a_rows[i * p..(i + 1) * p];
        let r_nrm = dom
            .free_dims
            .iter()
            .fold(0.0f64, |acc, &fj| fmadd(row[fj], row[fj], acc))
            .sqrt();
        if !r_nrm.is_finite() || r_nrm <= 1e-14 || !bi.is_finite() {
            continue;
        }
        let inv_r = 1.0 / r_nrm;
        let rb = bi * inv_r;
        let mut l1_diff = (rb - cb).max(0.0);
        if l1_diff > 1e-12 {
            continue;
        }
        for &fj in &dom.free_dims {
            l1_diff += (cand_a[fj] * inv_c - row[fj] * inv_r).abs();
            if l1_diff > 1e-12 {
                break;
            }
        }
        if l1_diff <= 1e-12 {
            return true;
        }
    }
    false
}

fn is_unit_box_facet_free(u_free: &[f64], b_unit: f64) -> bool {
    if b_unit < 1.0 - 1e-12 {
        return false;
    }
    let mut axis_hits = 0usize;
    for &v in u_free {
        let av = v.abs();
        if av > 1.0 - 1e-12 {
            axis_hits += 1;
        } else if av > 1e-12 {
            return false;
        }
    }
    axis_hits == 1
}

#[allow(clippy::too_many_arguments)]
fn split_subpoly_excluding_thin_cr(
    dom: &RawNormDomain,
    node: &EmptyAuditSubPoly,
    tp: &CachedThinPoly,
    r_cut: f64,
    deadline: Option<Instant>,
    max_worklist_nodes: usize,
    worklist: &mut Vec<EmptyAuditSubPoly>,
) -> EmptySplitOutcome {
    let p = dom.p;
    let p_eff = dom.free_dims.len();
    let mut any_valid_facet = false;
    let mut neg_row = vec![0.0f64; p];

    for i in 0..tp.q {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return EmptySplitOutcome::TimedOut;
        }
        let u_free = &tp.unit_a_free[i * p_eff..(i + 1) * p_eff];
        let b_unit = tp.unit_b[i];
        if is_unit_box_facet_free(u_free, b_unit) {
            continue;
        }
        neg_row.fill(0.0);
        for (fj, &oj) in dom.free_dims.iter().enumerate() {
            neg_row[oj] = -u_free[fj];
        }
        let neg_b = -b_unit;
        if poly_has_similar_halfspace_free(dom, &node.a_rows, &node.b_rhs, &neg_row, neg_b) {
            continue;
        }
        any_valid_facet = true;

        let mut child_a = Vec::with_capacity(node.a_rows.len() + p);
        child_a.extend_from_slice(&node.a_rows);
        child_a.extend_from_slice(&neg_row);
        let mut child_b = Vec::with_capacity(node.b_rhs.len() + 1);
        child_b.extend_from_slice(&node.b_rhs);
        child_b.push(neg_b);

        let child_cheb =
            solve_cheb_free_dims_with_deadline(dom, &child_a, &child_b, child_b.len(), deadline);
        match child_cheb.status {
            ChebStatus::Infeasible => {}
            ChebStatus::Optimal => {
                if !(child_cheb.r_upper_64.is_finite() && child_cheb.r_upper_64 < r_cut) {
                    if worklist.len() >= max_worklist_nodes {
                        return EmptySplitOutcome::Failed(format!(
                            "[gap] zero-region thin-CR decomposition exceeded worklist limit ({max_worklist_nodes})"
                        ));
                    }
                    worklist.push(EmptyAuditSubPoly {
                        a_rows: child_a,
                        b_rhs: child_b,
                        r_upper: child_cheb.r_upper_64,
                        center: child_cheb.center.into_vec(),
                    });
                }
            }
            _ => {
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    return EmptySplitOutcome::TimedOut;
                }
                return EmptySplitOutcome::Failed(format!(
                    "[gap] zero-region child Chebyshev LP returned {:?}",
                    child_cheb.status
                ));
            }
        }
    }

    if any_valid_facet {
        EmptySplitOutcome::Split
    } else {
        EmptySplitOutcome::Failed(format!(
            "[gap] exact thin CR failed to partition remaining zero-region polytope at theta_norm={:?}",
            node.center
        ))
    }
}

/// Exact geometric zero-region gap audit over `K_norm` combining certified Chebyshev balls,
/// Farkas infeasibility cutting planes, and exact `< r_cut` thin critical-region splitting.
#[allow(clippy::too_many_arguments)]
fn audit_empty_regions_exact(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    meta: &GapProblemMeta,
    solver_cell: &OnceLock<Result<OnlineSolver, String>>,
    strict_convex: bool,
    r_cut: f64,
    cover_tol: f64,
    deadline: Option<Instant>,
    remaining_cap: usize,
    cap: usize,
    report: &mut VerifyReport,
) {
    const MAX_EMPTY_AUDIT_ITERS: usize = 256;
    const MAX_WORKLIST_NODES: usize = 512;

    let mut ws = OnlineWorkspace::default();
    ws.set_deadline(deadline);
    let mut caches = GapAuditCaches::new(meta);
    let mut bvh_hits = Vec::with_capacity(64);
    let mut worker_acc = GapWorkerAcc::default();

    let init_cheb =
        solve_cheb_free_dims_with_deadline(dom, &dom.ath_norm, &dom.bth_norm, dom.n_ath, deadline);
    match init_cheb.status {
        ChebStatus::Infeasible => return,
        ChebStatus::Optimal => {
            if dom.free_dims.is_empty() {
                let _ = audit_uncovered_witness(
                    raw,
                    dom,
                    regions,
                    bvh,
                    &mut bvh_hits,
                    solver_cell,
                    &mut ws,
                    &mut caches,
                    None,
                    strict_convex,
                    &init_cheb.center,
                    (0, 0),
                    r_cut,
                    cover_tol,
                    deadline,
                    None,
                    remaining_cap,
                    &mut worker_acc,
                );
                merge_gap_workers_into_report(vec![worker_acc], r_cut, report, cap);
                return;
            }
            if init_cheb.r_upper_64.is_finite() && init_cheb.r_upper_64 < r_cut {
                return;
            }
        }
        _ => {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                report.unresolved_gaps += 1;
                report.push_reason(
                    "[timeout] verification max_time_secs reached during gap audit".to_string(),
                    cap,
                );
            } else {
                report.unresolved_gaps += 1;
                report.push_reason(
                    format!(
                        "[gap] domain Chebyshev LP returned {:?} for 0-region solution",
                        init_cheb.status
                    ),
                    cap,
                );
            }
            return;
        }
    }

    let p_eff = dom.free_dims.len();
    let mut worklist = vec![EmptyAuditSubPoly {
        a_rows: dom.ath_norm.clone(),
        b_rhs: dom.bth_norm.clone(),
        r_upper: init_cheb.r_upper_64,
        center: init_cheb.center.into_vec(),
    }];

    for iter in 0..MAX_EMPTY_AUDIT_ITERS {
        if worklist.is_empty() {
            break;
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            worker_acc.timed_out = true;
            break;
        }

        // Best-first pop: prioritize largest remaining `r_upper` (non-finite first).
        let mut best_idx = 0usize;
        for i in 1..worklist.len() {
            let ri = worklist[i].r_upper;
            let rb = worklist[best_idx].r_upper;
            if !ri.is_finite() || (rb.is_finite() && ri > rb) {
                best_idx = i;
            }
        }
        let mut node = worklist.swap_remove(best_idx);

        // 1. Apply any cached global Farkas cut that strictly separates `node.center`.
        let mut applied_cached_farkas = false;
        for fc in &caches.farkas_cuts {
            if fc.strictly_separates(&node.center, 1e-12)
                && !poly_has_similar_halfspace_free(
                    dom,
                    &node.a_rows,
                    &node.b_rhs,
                    &fc.unit_a,
                    fc.unit_b,
                )
            {
                node.a_rows.extend_from_slice(&fc.unit_a);
                node.b_rhs.push(fc.unit_b);
                applied_cached_farkas = true;
            }
        }
        if applied_cached_farkas {
            let next_cheb = solve_cheb_free_dims_with_deadline(
                dom,
                &node.a_rows,
                &node.b_rhs,
                node.b_rhs.len(),
                deadline,
            );
            match next_cheb.status {
                ChebStatus::Infeasible => continue,
                ChebStatus::Optimal => {
                    if !(next_cheb.r_upper_64.is_finite() && next_cheb.r_upper_64 < r_cut) {
                        node.r_upper = next_cheb.r_upper_64;
                        node.center = next_cheb.center.into_vec();
                        worklist.push(node);
                    }
                    continue;
                }
                _ => {
                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                        worker_acc.timed_out = true;
                    } else {
                        worker_acc.record_unresolved(
                            (0, iter),
                            format!(
                                "[gap] zero-region Chebyshev LP returned {:?} after Farkas cut",
                                next_cheb.status
                            ),
                            remaining_cap,
                        );
                    }
                    break;
                }
            }
        }

        // 2. If `node.center` already lies strictly inside a cached exact thin CR, split directly.
        if let Some(tp_idx) = caches.thin_polys.iter().position(|tp| {
            tp.is_exact_cr
                && tp.p_eff == p_eff
                && tp.in_aabb_free(&node.center, &dom.free_dims, 1e-9)
                && tp.max_violation_free(&node.center, &dom.free_dims) < -1e-11
        }) {
            let tp = caches.thin_polys[tp_idx].clone();
            match split_subpoly_excluding_thin_cr(
                dom,
                &node,
                &tp,
                r_cut,
                deadline,
                MAX_WORKLIST_NODES,
                &mut worklist,
            ) {
                EmptySplitOutcome::Split => continue,
                EmptySplitOutcome::TimedOut => {
                    worker_acc.timed_out = true;
                    break;
                }
                EmptySplitOutcome::Failed(msg) => {
                    worker_acc.record_unresolved((0, iter), msg, remaining_cap);
                    break;
                }
            }
        }

        // 3. Probe primal feasibility at the Chebyshev ball center.
        let solver = match solver_cell.get_or_init(|| OnlineSolver::from_raw(raw)) {
            Ok(s) => s,
            Err(e) => {
                worker_acc.record_unresolved(
                    (0, iter),
                    format!("[gap] OnlineSolver init failed during 0-region audit: {e}"),
                    remaining_cap,
                );
                break;
            }
        };
        let theta_c_orig = dom.norm_to_orig(&node.center);
        let online_sol = solver.solve_at_into(&theta_c_orig, &mut ws);
        let eq_red = caches.meta.get_eq_reduction(raw, dom);
        let optimal_needs_audit = online_sol.status == OnlineStatus::Optimal
            && raw.n_eq > 0
            && eq_red.map_or_else(
                || {
                    online_z_violates_row_feas(
                        raw,
                        &caches.meta.a_row_norms,
                        &caches.meta.is_eq,
                        &theta_c_orig,
                        &online_sol.z,
                    )
                },
                |er| {
                    er.online_z_needs_audit(
                        raw,
                        &caches.meta.a_row_norms,
                        &caches.meta.is_eq,
                        &theta_c_orig,
                        &online_sol.z,
                    )
                },
            );
        let center_feasible = match online_sol.status {
            OnlineStatus::Optimal if !optimal_needs_audit => true,
            OnlineStatus::Optimal | OnlineStatus::Infeasible | OnlineStatus::NumericalError => {
                let confirmed_optimal = online_sol.status == OnlineStatus::Optimal;
                match audit_primal_feasibility_with_eq_reduction(
                    raw,
                    dom,
                    &caches.meta.a_row_norms,
                    &caches.meta.is_eq,
                    eq_red,
                    &theta_c_orig,
                    true,
                    deadline,
                ) {
                    PrimalFeasAudit::Infeasible { farkas_cut_norm } => {
                        let valid_cut = farkas_cut_norm
                            .and_then(|(ca, cb)| CachedFarkasCut::from_raw(&ca, cb))
                            .filter(|fc| {
                                let fnrm = dom
                                    .free_dims
                                    .iter()
                                    .fold(0.0f64, |acc, &fj| {
                                        fmadd(fc.unit_a[fj], fc.unit_a[fj], acc)
                                    })
                                    .sqrt();
                                fnrm.is_finite()
                                    && fnrm > 1e-14
                                    && fc.strictly_separates(&node.center, 1e-12)
                                    && !poly_has_similar_halfspace_free(
                                        dom,
                                        &node.a_rows,
                                        &node.b_rhs,
                                        &fc.unit_a,
                                        fc.unit_b,
                                    )
                            });
                        if let Some(fc) = valid_cut {
                            let _ = caches.try_cache_farkas_cut(&fc);
                            node.a_rows.extend_from_slice(&fc.unit_a);
                            node.b_rhs.push(fc.unit_b);
                            let next_cheb = solve_cheb_free_dims_with_deadline(
                                dom,
                                &node.a_rows,
                                &node.b_rhs,
                                node.b_rhs.len(),
                                deadline,
                            );
                            match next_cheb.status {
                                ChebStatus::Infeasible => continue,
                                ChebStatus::Optimal => {
                                    if !(next_cheb.r_upper_64.is_finite()
                                        && next_cheb.r_upper_64 < r_cut)
                                    {
                                        node.r_upper = next_cheb.r_upper_64;
                                        node.center = next_cheb.center.into_vec();
                                        worklist.push(node);
                                    }
                                    continue;
                                }
                                _ => {
                                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                        worker_acc.timed_out = true;
                                    } else {
                                        worker_acc.record_unresolved(
                                            (0, iter),
                                            format!(
                                                "[gap] zero-region Chebyshev LP returned {:?} after Farkas cut",
                                                next_cheb.status
                                            ),
                                            remaining_cap,
                                        );
                                    }
                                    break;
                                }
                            }
                        }
                        worker_acc.record_unresolved(
                            (0, iter),
                            format!(
                                "[gap] infeasible 0-region center without valid separating Farkas cut at theta_norm={:?}",
                                node.center
                            ),
                            remaining_cap,
                        );
                        break;
                    }
                    PrimalFeasAudit::Feasible if confirmed_optimal || strict_convex => true,
                    _ => {
                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                            worker_acc.timed_out = true;
                        } else {
                            worker_acc.record_unresolved(
                                (0, iter),
                                format!(
                                    "[gap] unresolved feasibility at 0-region center theta_norm={:?}",
                                    node.center
                                ),
                                remaining_cap,
                            );
                        }
                        break;
                    }
                }
            }
            other => {
                worker_acc.record_unresolved(
                    (0, iter),
                    format!(
                        "[gap] OnlineSolver returned {other:?} at 0-region center theta_norm={:?}",
                        node.center
                    ),
                    remaining_cap,
                );
                break;
            }
        };

        if !center_feasible {
            break;
        }

        // 4. Feasible center: delegate to zero-trust `audit_uncovered_witness` (local active-set
        //    Chebyshev ball + thin-CR certification + cutting-plane hole audit).
        let prev_farkas_len = caches.farkas_cuts.len();
        let prev_thin_len = caches.thin_polys.len();
        let outcome = audit_uncovered_witness(
            raw,
            dom,
            regions,
            bvh,
            &mut bvh_hits,
            solver_cell,
            &mut ws,
            &mut caches,
            None,
            strict_convex,
            &node.center,
            (0, iter),
            r_cut,
            cover_tol,
            deadline,
            None,
            remaining_cap,
            &mut worker_acc,
        );
        if worker_acc.timed_out
            || !worker_acc.witnesses.is_empty()
            || worker_acc.acc.unresolved_gaps > 0
        {
            break;
        }

        match outcome {
            WitnessOutcome::CoveredByThin(tp_idx) => {
                let tp = caches.thin_polys[tp_idx].clone();
                match split_subpoly_excluding_thin_cr(
                    dom,
                    &node,
                    &tp,
                    r_cut,
                    deadline,
                    MAX_WORKLIST_NODES,
                    &mut worklist,
                ) {
                    EmptySplitOutcome::Split => continue,
                    EmptySplitOutcome::TimedOut => {
                        worker_acc.timed_out = true;
                        break;
                    }
                    EmptySplitOutcome::Failed(msg) => {
                        worker_acc.record_unresolved((0, iter), msg, remaining_cap);
                        break;
                    }
                }
            }
            WitnessOutcome::CoveredByThinUncached(tp) => {
                match split_subpoly_excluding_thin_cr(
                    dom,
                    &node,
                    &tp,
                    r_cut,
                    deadline,
                    MAX_WORKLIST_NODES,
                    &mut worklist,
                ) {
                    EmptySplitOutcome::Split => continue,
                    EmptySplitOutcome::TimedOut => {
                        worker_acc.timed_out = true;
                        break;
                    }
                    EmptySplitOutcome::Failed(msg) => {
                        worker_acc.record_unresolved((0, iter), msg, remaining_cap);
                        break;
                    }
                }
            }
            WitnessOutcome::Covered | WitnessOutcome::Infeasible => {
                // First apply any newly discovered global Farkas cuts to `node`.
                let mut added_farkas = false;
                let mut separated_center = false;
                for fc in caches.farkas_cuts.iter().skip(prev_farkas_len) {
                    if !poly_has_similar_halfspace_free(
                        dom,
                        &node.a_rows,
                        &node.b_rhs,
                        &fc.unit_a,
                        fc.unit_b,
                    ) {
                        if fc.strictly_separates(&node.center, 1e-12) {
                            separated_center = true;
                        }
                        node.a_rows.extend_from_slice(&fc.unit_a);
                        node.b_rhs.push(fc.unit_b);
                        added_farkas = true;
                    }
                }
                if added_farkas {
                    let next_cheb = solve_cheb_free_dims_with_deadline(
                        dom,
                        &node.a_rows,
                        &node.b_rhs,
                        node.b_rhs.len(),
                        deadline,
                    );
                    match next_cheb.status {
                        ChebStatus::Infeasible => continue,
                        ChebStatus::Optimal
                            if next_cheb.r_upper_64.is_finite() && next_cheb.r_upper_64 < r_cut =>
                        {
                            continue;
                        }
                        ChebStatus::Optimal
                            if separated_center
                                || (node.r_upper.is_finite()
                                    && next_cheb.r_upper_64.is_finite()
                                    && next_cheb.r_upper_64 < node.r_upper - 1e-12) =>
                        {
                            node.r_upper = next_cheb.r_upper_64;
                            node.center = next_cheb.center.into_vec();
                            worklist.push(node);
                            continue;
                        }
                        ChebStatus::Optimal => {}
                        _ => {
                            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                worker_acc.timed_out = true;
                            } else {
                                worker_acc.record_unresolved(
                                    (0, iter),
                                    format!(
                                        "[gap] zero-region Chebyshev LP returned {:?}",
                                        next_cheb.status
                                    ),
                                    remaining_cap,
                                );
                            }
                            break;
                        }
                    }
                }

                // Otherwise partition `node` by any exact thin CR containing `node.center`
                // (including boundary seam hits discovered during Step A/B).
                let covering_tp = caches
                    .thin_polys
                    .iter()
                    .skip(prev_thin_len)
                    .chain(caches.thin_polys.iter().take(prev_thin_len))
                    .find(|tp| {
                        tp.is_exact_cr
                            && tp.p_eff == p_eff
                            && tp.in_aabb_free(&node.center, &dom.free_dims, 1e-9)
                            && tp.max_violation_free(&node.center, &dom.free_dims) <= 1e-9
                    })
                    .cloned();
                if let Some(tp) = covering_tp {
                    match split_subpoly_excluding_thin_cr(
                        dom,
                        &node,
                        &tp,
                        r_cut,
                        deadline,
                        MAX_WORKLIST_NODES,
                        &mut worklist,
                    ) {
                        EmptySplitOutcome::Split => continue,
                        EmptySplitOutcome::TimedOut => {
                            worker_acc.timed_out = true;
                            break;
                        }
                        EmptySplitOutcome::Failed(msg) => {
                            worker_acc.record_unresolved((0, iter), msg, remaining_cap);
                            break;
                        }
                    }
                }

                worker_acc.record_unresolved(
                    (0, iter),
                    format!(
                        "[gap] 0-region witness at theta_norm={:?} could not be certified with Farkas or thin-CR partition",
                        node.center
                    ),
                    remaining_cap,
                );
                break;
            }
        }
    }

    if !worklist.is_empty()
        && !worker_acc.timed_out
        && worker_acc.witnesses.is_empty()
        && worker_acc.acc.unresolved_gaps == 0
    {
        worker_acc.record_unresolved(
            (0, MAX_EMPTY_AUDIT_ITERS),
            format!(
                "[gap] 0-region domain audit exceeded {MAX_EMPTY_AUDIT_ITERS} iterations with {} remaining sub-polytopes",
                worklist.len()
            ),
            remaining_cap,
        );
    }

    merge_gap_workers_into_report(vec![worker_acc], r_cut, report, cap);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_uncovered_gaps_with_bvh(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    prebuilt_bvh: Option<&OverlapBvh>,
    strict_convex: bool,
    config: &VerifyConfig,
    eff_threads: usize,
    deadline: Option<Instant>,
    report: &mut VerifyReport,
) {
    let (cap, r_cut, p) = (config.max_fail_reasons, sol.min_norm_radius, dom.p);
    if dom.empty_domain {
        return;
    }

    let meta = GapProblemMeta::from_raw(raw);
    let solver_cell: OnceLock<Result<OnlineSolver, String>> = OnceLock::new();
    let cover_tol = 1e-9_f64.min(0.01 * r_cut);
    let owned_bvh;
    let bvh = match prebuilt_bvh {
        Some(b) => b,
        None => {
            owned_bvh = OverlapBvh::build(dom, regions);
            &owned_bvh
        }
    };
    let remaining_cap = cap.saturating_sub(report.fail_reasons.len());

    if regions.is_empty() {
        audit_empty_regions_exact(
            raw,
            dom,
            regions,
            bvh,
            &meta,
            &solver_cell,
            strict_convex,
            r_cut,
            cover_tol,
            deadline,
            remaining_cap,
            cap,
            report,
        );
        return;
    }
    if dom.free_dims.is_empty() {
        return;
    }

    let nr = regions.len();
    let n_probes = config.quasi_random_probes;
    let run_par_s1 = eff_threads >= 2 && nr >= 64;
    let run_par_s2 = eff_threads >= 2 && n_probes >= 64;

    if !run_par_s1 && !run_par_s2 {
        let mut ws = OnlineWorkspace::default();
        ws.set_deadline(deadline);
        let mut caches = GapAuditCaches::new(&meta);
        let mut bvh_hits = Vec::with_capacity(64);
        let (mut probe, mut theta_f) = (vec![0.0f64; p], vec![0.0f64; p]);
        let mut f_scratch = FacetAnchorScratch::new(p);
        let mut worker_acc = GapWorkerAcc::default();

        for r_idx in 0..nr {
            if (r_idx & 15) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                worker_acc.timed_out = true;
                break;
            }
            audit_source1_region(
                r_idx,
                raw,
                dom,
                regions,
                bvh,
                &mut bvh_hits,
                &solver_cell,
                &mut ws,
                &mut caches,
                None,
                strict_convex,
                r_cut,
                cover_tol,
                deadline,
                None,
                remaining_cap,
                &mut probe,
                &mut theta_f,
                &mut f_scratch,
                &mut worker_acc,
            );
            if worker_acc.timed_out {
                break;
            }
        }

        if !worker_acc.timed_out {
            for k in 1..=n_probes {
                if (k & 31) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                    worker_acc.timed_out = true;
                    break;
                }
                audit_source2_probe(
                    k,
                    raw,
                    dom,
                    regions,
                    bvh,
                    &mut bvh_hits,
                    &solver_cell,
                    &mut ws,
                    &mut caches,
                    None,
                    strict_convex,
                    r_cut,
                    cover_tol,
                    deadline,
                    None,
                    remaining_cap,
                    &mut probe,
                    &mut worker_acc,
                );
                if worker_acc.timed_out {
                    break;
                }
            }
        }
        merge_gap_workers_into_report(vec![worker_acc], r_cut, report, cap);
        return;
    }

    let hub = SharedGapHub::new();
    let timed_out = AtomicBool::new(false);
    let meta_ref = &meta;
    let solver_cell_ref = &solver_cell;
    let hub_ref = &hub;
    let timed_out_ref = &timed_out;

    if run_par_s1 {
        let chunk_s1 = (nr / (eff_threads * 16)).clamp(16, 256);
        let chunk_s2 = 16usize;
        let total_chunks = nr.div_ceil(chunk_s1)
            + if n_probes > 0 {
                n_probes.div_ceil(chunk_s2)
            } else {
                0
            };
        let n_workers = eff_threads.min(total_chunks).max(1);
        let next_r = AtomicUsize::new(0);
        let next_k = AtomicUsize::new(0);
        let next_r_ref = &next_r;
        let next_k_ref = &next_k;

        let worker_accs: Vec<GapWorkerAcc> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            let mut ws = OnlineWorkspace::default();
                            ws.set_deadline(deadline);
                            let mut caches = GapAuditCaches::new(meta_ref);
                            let mut bvh_hits = Vec::with_capacity(64);
                            let (mut probe, mut theta_f) = (vec![0.0f64; p], vec![0.0f64; p]);
                            let mut f_scratch = FacetAnchorScratch::new(p);
                            let mut worker_acc = GapWorkerAcc::default();

                            // Source 1: dynamic chunks over `0..nr`.
                            loop {
                                if worker_acc.timed_out || timed_out_ref.load(Ordering::Relaxed) {
                                    break;
                                }
                                let start = next_r_ref.fetch_add(chunk_s1, Ordering::Relaxed);
                                if start >= nr {
                                    break;
                                }
                                let end = (start + chunk_s1).min(nr);
                                for (local_i, r_idx) in (start..end).enumerate() {
                                    if (local_i & 15) == 0 {
                                        if timed_out_ref.load(Ordering::Relaxed) {
                                            break;
                                        }
                                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                            worker_acc.timed_out = true;
                                            timed_out_ref.store(true, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                    audit_source1_region(
                                        r_idx,
                                        raw,
                                        dom,
                                        regions,
                                        bvh,
                                        &mut bvh_hits,
                                        solver_cell_ref,
                                        &mut ws,
                                        &mut caches,
                                        Some(hub_ref),
                                        strict_convex,
                                        r_cut,
                                        cover_tol,
                                        deadline,
                                        Some(timed_out_ref),
                                        remaining_cap,
                                        &mut probe,
                                        &mut theta_f,
                                        &mut f_scratch,
                                        &mut worker_acc,
                                    );
                                    if worker_acc.timed_out {
                                        break;
                                    }
                                }
                            }

                            // Source 2: dynamic chunks over Halton probes `1..=n_probes`.
                            while n_probes > 0
                                && !worker_acc.timed_out
                                && !timed_out_ref.load(Ordering::Relaxed)
                            {
                                let start = next_k_ref.fetch_add(chunk_s2, Ordering::Relaxed);
                                if start >= n_probes {
                                    break;
                                }
                                let end = (start + chunk_s2).min(n_probes);
                                for offset in start..end {
                                    if ((offset - start) & 15) == 0 {
                                        if timed_out_ref.load(Ordering::Relaxed) {
                                            break;
                                        }
                                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                            worker_acc.timed_out = true;
                                            timed_out_ref.store(true, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                    audit_source2_probe(
                                        offset + 1,
                                        raw,
                                        dom,
                                        regions,
                                        bvh,
                                        &mut bvh_hits,
                                        solver_cell_ref,
                                        &mut ws,
                                        &mut caches,
                                        Some(hub_ref),
                                        strict_convex,
                                        r_cut,
                                        cover_tol,
                                        deadline,
                                        Some(timed_out_ref),
                                        remaining_cap,
                                        &mut probe,
                                        &mut worker_acc,
                                    );
                                    if worker_acc.timed_out {
                                        break;
                                    }
                                }
                            }

                            worker_acc
                        })
                        .expect("failed to spawn empqp-verify gap-audit worker"),
                );
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("empqp-verify gap-audit worker panicked"))
                .collect()
        });
        merge_gap_workers_into_report(worker_accs, r_cut, report, cap);
    } else {
        // `nr < 64` and `n_probes >= 64`: Source 1 sequentially (publishing into `hub`), Source 2 in parallel.
        let mut ws = OnlineWorkspace::default();
        ws.set_deadline(deadline);
        let mut caches = GapAuditCaches::new(meta_ref);
        let mut bvh_hits = Vec::with_capacity(64);
        let (mut probe, mut theta_f) = (vec![0.0f64; p], vec![0.0f64; p]);
        let mut f_scratch = FacetAnchorScratch::new(p);
        let mut s1_acc = GapWorkerAcc::default();

        for r_idx in 0..nr {
            if (r_idx & 15) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                s1_acc.timed_out = true;
                timed_out_ref.store(true, Ordering::Relaxed);
                break;
            }
            audit_source1_region(
                r_idx,
                raw,
                dom,
                regions,
                bvh,
                &mut bvh_hits,
                solver_cell_ref,
                &mut ws,
                &mut caches,
                Some(hub_ref),
                strict_convex,
                r_cut,
                cover_tol,
                deadline,
                Some(timed_out_ref),
                remaining_cap,
                &mut probe,
                &mut theta_f,
                &mut f_scratch,
                &mut s1_acc,
            );
            if s1_acc.timed_out {
                break;
            }
        }

        if s1_acc.timed_out || timed_out_ref.load(Ordering::Relaxed) {
            merge_gap_workers_into_report(vec![s1_acc], r_cut, report, cap);
            return;
        }

        let chunk_s2 = 16usize;
        let n_workers = eff_threads.min(n_probes.div_ceil(chunk_s2)).max(1);
        let next_k = AtomicUsize::new(0);
        let next_k_ref = &next_k;

        let mut all_accs: Vec<GapWorkerAcc> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            let mut ws_w = OnlineWorkspace::default();
                            ws_w.set_deadline(deadline);
                            let mut caches_w = GapAuditCaches::new(meta_ref);
                            let mut bvh_hits_w = Vec::with_capacity(64);
                            let mut probe_w = vec![0.0f64; p];
                            let mut worker_acc = GapWorkerAcc::default();
                            loop {
                                if worker_acc.timed_out || timed_out_ref.load(Ordering::Relaxed) {
                                    break;
                                }
                                let start = next_k_ref.fetch_add(chunk_s2, Ordering::Relaxed);
                                if start >= n_probes {
                                    break;
                                }
                                let end = (start + chunk_s2).min(n_probes);
                                for offset in start..end {
                                    if ((offset - start) & 15) == 0 {
                                        if timed_out_ref.load(Ordering::Relaxed) {
                                            break;
                                        }
                                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                            worker_acc.timed_out = true;
                                            timed_out_ref.store(true, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                    audit_source2_probe(
                                        offset + 1,
                                        raw,
                                        dom,
                                        regions,
                                        bvh,
                                        &mut bvh_hits_w,
                                        solver_cell_ref,
                                        &mut ws_w,
                                        &mut caches_w,
                                        Some(hub_ref),
                                        strict_convex,
                                        r_cut,
                                        cover_tol,
                                        deadline,
                                        Some(timed_out_ref),
                                        remaining_cap,
                                        &mut probe_w,
                                        &mut worker_acc,
                                    );
                                    if worker_acc.timed_out {
                                        break;
                                    }
                                }
                            }
                            worker_acc
                        })
                        .expect("failed to spawn empqp-verify halton worker"),
                );
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("empqp-verify halton worker panicked"))
                .collect()
        });
        all_accs.push(s1_acc);
        merge_gap_workers_into_report(all_accs, r_cut, report, cap);
    }
}

fn is_strictly_inside_facet(
    dom: &RawNormDomain,
    reg: &NormalizedRegion,
    f_idx: usize,
    unit_a: &[f64],
    unit_b: f64,
    pt: &[f64],
) -> bool {
    let p = dom.p;
    if (eft_dot_value(unit_a, pt) - unit_b).abs() > 1e-11 {
        return false;
    }
    for k in 0..reg.q {
        if k != f_idx
            && reg.valid_row[k]
            && reg.unit_b[k] - eft_dot_value(&reg.unit_a[k * p..(k + 1) * p], pt) <= 1e-10
        {
            return false;
        }
    }
    if dom
        .free_dims
        .iter()
        .any(|&fj| 1.0 - pt[fj] <= 1e-10 || 1.0 + pt[fj] <= 1e-10)
    {
        return false;
    }
    (0..dom.n_ath).all(|i| {
        (dom.bth_norm[i] - eft_dot_value(&dom.ath_norm[i * p..(i + 1) * p], pt)) / dom.ath_norms[i]
            > 1e-10
    })
}

pub(crate) struct FacetAnchorScratch {
    proj: Vec<f64>,
    g_tan: Vec<f64>,
    u_f: Vec<f64>,
    x0: Vec<f64>,
    hv: Vec<f64>,
    q_scaled: Vec<f64>,
    proj_a: Vec<f64>,
    proj_b: Vec<f64>,
    cheb_scratch: ChebLpScratch,
}

impl FacetAnchorScratch {
    pub(crate) fn new(p: usize) -> Self {
        Self {
            proj: vec![0.0; p],
            g_tan: vec![0.0; p],
            u_f: Vec::with_capacity(p),
            x0: Vec::with_capacity(p),
            hv: Vec::with_capacity(p),
            q_scaled: Vec::new(),
            proj_a: Vec::new(),
            proj_b: Vec::new(),
            cheb_scratch: ChebLpScratch::new(),
        }
    }
}

/// Zero-alloc facet relative-interior anchor via certified-AABB pre-filter + relaxed tangent
/// projection + Householder `(p_eff - 1)`D `f32` Cheb LP!
#[allow(clippy::too_many_arguments)]
fn find_facet_interior_anchor(
    dom: &RawNormDomain,
    reg: &NormalizedRegion,
    f_idx: usize,
    unit_a: &[f64],
    unit_b: f64,
    theta_c: &[f64],
    sc: &mut FacetAnchorScratch,
    deadline: Option<Instant>,
    out_pt: &mut [f64],
) -> bool {
    let (p, p_eff) = (reg.p, dom.free_dims.len());
    if p_eff == 0 {
        return false;
    }

    // Step 0 (exact certified-AABB screen): if `max_{x in AABB} u_f^T x < b_f - eps`, the facet
    // hyperplane cannot intersect `R ∩ K_norm` at all (redundant facet -> skip without LP!).
    let mut box_max_dot = 0.0f64;
    let mut box_ok = true;
    for &j in &dom.free_dims {
        let (lo, hi) = (reg.aabb_lo[j], reg.aabb_hi[j]);
        if !lo.is_finite() || !hi.is_finite() {
            box_ok = false;
            break;
        }
        let u = unit_a[j];
        box_max_dot += (u * lo).max(u * hi);
    }
    if box_ok && box_max_dot < unit_b - 1e-8 * (1.0 + unit_b.abs()) {
        return false;
    }

    sc.proj.fill(0.0);
    let shift = unit_b - eft_dot_value(unit_a, theta_c);
    for &j in &dom.free_dims {
        sc.proj[j] = theta_c[j] + shift * unit_a[j];
    }
    if is_strictly_inside_facet(dom, reg, f_idx, unit_a, unit_b, &sc.proj) {
        out_pt.copy_from_slice(&sc.proj);
        return true;
    }
    if p_eff == 1 {
        return false;
    }

    let target_margin = (1e-5 * reg.cheb_lp.r_lower_64.max(1e-7)).min(1e-4);
    let push_wall = |row: &[f64],
                     inv: f64,
                     ub: f64,
                     relax: f64,
                     proj_v: &mut [f64],
                     g_tan: &mut [f64]|
     -> Result<bool, ()> {
        let gp = (0..p).fold(0.0f64, |s, k| fmadd(row[k], proj_v[k], s)) * inv;
        let rhs_t = ub - target_margin;
        if gp <= rhs_t {
            return Ok(false);
        }
        let dot_ua = (0..p).fold(0.0f64, |s, k| fmadd(row[k], unit_a[k], s)) * inv;
        let mut gt_n2 = 0.0f64;
        for &j in &dom.free_dims {
            let gt = row[j] * inv - dot_ua * unit_a[j];
            g_tan[j] = gt;
            gt_n2 = fmadd(gt, gt, gt_n2);
        }
        if gt_n2 <= 1e-20 {
            return if gp > ub + 1e-11 { Err(()) } else { Ok(false) };
        }
        let alpha = relax * (gp - rhs_t) / gt_n2;
        for &j in &dom.free_dims {
            proj_v[j] -= alpha * g_tan[j];
        }
        Ok(true)
    };

    for step in 0..10 {
        let relax = if step >= 2 { 1.15 } else { 1.0 };
        let mut pushed = false;
        for k in 0..reg.q {
            if k != f_idx && reg.valid_row[k] {
                let Ok(pw) = push_wall(
                    &reg.unit_a[k * p..(k + 1) * p],
                    1.0,
                    reg.unit_b[k],
                    relax,
                    &mut sc.proj,
                    &mut sc.g_tan,
                ) else {
                    return false;
                };
                pushed |= pw;
            }
        }
        for &j in &dom.free_dims {
            for &sgn in &[1.0f64, -1.0f64] {
                let (gp, rhs_t) = (sgn * sc.proj[j], 1.0 - target_margin);
                if gp > rhs_t {
                    let dot_ua = sgn * unit_a[j];
                    let gt_n2 = 1.0 - dot_ua * dot_ua;
                    if gt_n2 <= 1e-20 {
                        if gp > 1.0 + 1e-11 {
                            return false;
                        }
                        continue;
                    }
                    let alpha = relax * (gp - rhs_t) / gt_n2;
                    for &idx_j in &dom.free_dims {
                        sc.proj[idx_j] -=
                            alpha * ((if idx_j == j { sgn } else { 0.0 }) - dot_ua * unit_a[idx_j]);
                    }
                    pushed = true;
                }
            }
        }
        for i in 0..dom.n_ath {
            let inv = 1.0 / dom.ath_norms[i];
            let Ok(pw) = push_wall(
                &dom.ath_norm[i * p..(i + 1) * p],
                inv,
                dom.bth_norm[i] * inv,
                relax,
                &mut sc.proj,
                &mut sc.g_tan,
            ) else {
                return false;
            };
            pushed |= pw;
        }
        let re_shift = unit_b - eft_dot_value(unit_a, &sc.proj);
        for &j in &dom.free_dims {
            sc.proj[j] += re_shift * unit_a[j];
        }
        if is_strictly_inside_facet(dom, reg, f_idx, unit_a, unit_b, &sc.proj) {
            out_pt.copy_from_slice(&sc.proj);
            return true;
        }
        if !pushed {
            break;
        }
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return false;
    }

    // Exact Householder orthonormal nullspace `x(w) = x0 + q_scaled * w` (`w in [-1, 1]^{p_eff - 1}`)!
    let d_sub = p_eff - 1;
    let span = 2.0 * (p_eff as f64).sqrt();
    sc.u_f.resize(p_eff, 0.0);
    sc.x0.resize(p_eff, 0.0);
    for (k, &fj) in dom.free_dims.iter().enumerate() {
        sc.u_f[k] = unit_a[fj];
        sc.x0[k] = sc.proj[fj].clamp(-1.0, 1.0);
    }
    let u_nrm = l2_norm_safe(&sc.u_f);
    if !u_nrm.is_finite() || !(u_nrm > 1e-12) {
        return false;
    }
    for v in &mut sc.u_f {
        *v /= u_nrm;
    }
    let b_f = unit_b / u_nrm;
    let s0 = b_f - (0..p_eff).fold(0.0, |s, k| fmadd(sc.u_f[k], sc.x0[k], s));
    for k in 0..p_eff {
        sc.x0[k] += s0 * sc.u_f[k];
    }
    if sc.x0.iter().any(|v| v.abs() > span) {
        return false;
    }

    sc.hv.clear();
    sc.hv.extend_from_slice(&sc.u_f);
    sc.hv[0] += if sc.u_f[0] >= 0.0 { 1.0 } else { -1.0 };
    let beta = 2.0 / sc.hv.iter().fold(0.0f64, |s, &v| fmadd(v, v, s));
    sc.q_scaled.resize(p_eff * d_sub, 0.0);
    for row in 0..p_eff {
        for c in 0..d_sub {
            sc.q_scaled[row * d_sub + c] =
                span * ((if row == c + 1 { 1.0 } else { 0.0 }) - beta * sc.hv[row] * sc.hv[c + 1]);
        }
    }

    sc.proj_a.clear();
    sc.proj_b.clear();
    let x0_ref = &sc.x0;
    let push_sub_row = |row_p: &[f64],
                        inv: f64,
                        rhs_u: f64,
                        qs: &[f64],
                        pa: &mut Vec<f64>,
                        pb: &mut Vec<f64>|
     -> bool {
        let ax0 = (0..p_eff).fold(0.0f64, |s, k| {
            fmadd(row_p[dom.free_dims[k]] * inv, x0_ref[k], s)
        });
        let rem = rhs_u - ax0;
        let (mut n2, start) = (0.0f64, pa.len());
        for c in 0..d_sub {
            let ac = (0..p_eff).fold(0.0f64, |s, r| {
                fmadd(row_p[dom.free_dims[r]] * inv, qs[r * d_sub + c], s)
            });
            pa.push(ac);
            n2 = fmadd(ac, ac, n2);
        }
        if n2.sqrt() <= 1e-13 * span {
            pa.truncate(start);
            return rem > 1e-10;
        }
        pb.push(rem);
        true
    };

    for k in 0..reg.q {
        if k != f_idx
            && reg.valid_row[k]
            && !push_sub_row(
                &reg.unit_a[k * p..(k + 1) * p],
                1.0,
                reg.unit_b[k],
                &sc.q_scaled,
                &mut sc.proj_a,
                &mut sc.proj_b,
            )
        {
            return false;
        }
    }
    for i in 0..dom.n_ath {
        let inv = 1.0 / dom.ath_norms[i];
        if !push_sub_row(
            &dom.ath_norm[i * p..(i + 1) * p],
            inv,
            dom.bth_norm[i] * inv,
            &sc.q_scaled,
            &mut sc.proj_a,
            &mut sc.proj_b,
        ) {
            return false;
        }
    }
    for row in 0..p_eff {
        for &sgn in &[1.0f64, -1.0] {
            let rem = 1.0 - sgn * sc.x0[row];
            let (mut n2, start) = (0.0f64, sc.proj_a.len());
            for c in 0..d_sub {
                let ac = sgn * sc.q_scaled[row * d_sub + c];
                sc.proj_a.push(ac);
                n2 = fmadd(ac, ac, n2);
            }
            if n2.sqrt() <= 1e-13 * span {
                sc.proj_a.truncate(start);
                if rem <= 1e-10 {
                    return false;
                }
            } else {
                sc.proj_b.push(rem);
            }
        }
    }

    let q_sub = sc.proj_b.len();
    let r_min_sub = 2e-10 / span;
    let mut res = solve_chebyshev_ball_lp_fast_opts(
        &mut sc.cheb_scratch,
        &sc.proj_a,
        &sc.proj_b,
        None,
        q_sub,
        d_sub,
        true,
        false,
        true,
        r_min_sub,
    );
    if res.status == ChebStatus::Infeasible
        || (res.status == ChebStatus::Optimal && res.r_upper_64 <= 1e-10 / span)
    {
        return false;
    }
    let try_reconstruct = |w_c: &[f64], out: &mut [f64]| -> bool {
        if w_c.len() != d_sub {
            return false;
        }
        out.fill(0.0);
        for (row, &oj) in dom.free_dims.iter().enumerate() {
            out[oj] = (0..d_sub).fold(sc.x0[row], |s, c| {
                fmadd(sc.q_scaled[row * d_sub + c], w_c[c], s)
            });
        }
        let rs = unit_b - eft_dot_value(unit_a, out);
        for &oj in &dom.free_dims {
            out[oj] += rs * unit_a[oj];
        }
        is_strictly_inside_facet(dom, reg, f_idx, unit_a, unit_b, out)
    };
    if res.status == ChebStatus::Optimal && try_reconstruct(&res.center, out_pt) {
        return true;
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return false;
    }
    res = solve_chebyshev_ball_lp(&sc.proj_a, &sc.proj_b, None, q_sub, d_sub, true);
    res.status == ChebStatus::Optimal && try_reconstruct(&res.center, out_pt)
}

#[inline]
pub(crate) fn l2_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).fold(0.0f64, |s, (&x, &y)| {
        let d = x - y;
        fmadd(d, d, s)
    })
}

#[inline]
pub(crate) fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    l2_dist_sq(a, b).sqrt()
}

#[inline]
fn in_reg_aabb(reg: &NormalizedRegion, pt: &[f64], tol: f64) -> bool {
    (0..pt.len()).all(|j| pt[j] >= reg.aabb_lo[j] - tol && pt[j] <= reg.aabb_hi[j] + tol)
}

/// $O(\log N_{\text{reg}})$ `OverlapBvh` coverage query accelerated by `last_hit_region`,
/// certified inscribed ball, and early-exit leaf traversal (stops on first covering region).
pub(crate) fn find_covering_region(
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    pt: &[f64],
    tol: f64,
    last_hit: &mut Option<usize>,
) -> Option<usize> {
    find_covering_region_prefer_other(regions, bvh, pt, tol, None, last_hit)
}

#[inline]
fn find_covering_region_prefer_other(
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    pt: &[f64],
    tol: f64,
    prefer_other_than: Option<usize>,
    last_hit: &mut Option<usize>,
) -> Option<usize> {
    if let Some(lh) = *last_hit {
        if prefer_other_than != Some(lh) {
            let reg = &regions[lh];
            let r_lo = reg.cheb_lp.r_lower_64;
            if (r_lo > 0.0 && l2_dist_sq(pt, &reg.cheb_lp.center) <= (r_lo + tol) * (r_lo + tol))
                || (in_reg_aabb(reg, pt, tol) && reg.contains_point_within(pt, tol))
            {
                return Some(lh);
            }
        }
    }
    let hit = bvh.find_covering_region(regions, pt, tol, prefer_other_than);
    if let Some(r_idx) = hit {
        *last_hit = Some(r_idx);
    }
    hit
}

fn halton(mut idx: usize, base: usize) -> f64 {
    let (mut f, mut r, bf) = (1.0f64, 0.0f64, base as f64);
    while idx > 0 {
        f /= bf;
        r += f * ((idx % base) as f64);
        idx /= base;
    }
    r
}

fn prime_for_dim(dim: usize) -> usize {
    const PRIMES: [usize; 64] = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181,
        191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281,
        283, 293, 307, 311,
    ];
    PRIMES[dim % PRIMES.len()]
}

#[cfg(test)]
mod gap_norm_tests {
    use super::*;

    #[test]
    fn gap_meta_and_cheb_free_dims_handle_extreme_and_subnormal_rows() {
        let raw = MpqpRaw {
            n: 2,
            m: 2,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0; 4],
            a: vec![1e300, 0.0, 1e-310, 0.0],
            b: vec![1.0, 1.0],
            b_th: vec![0.0; 4],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let meta = GapProblemMeta::from_raw(&raw);
        assert!(meta.a_row_norms[0].is_finite() && (meta.a_row_norms[0] - 1e300).abs() <= 1e286);
        assert!(meta.a_row_norms[1].is_finite() && (meta.a_row_norms[1] - 1e-310).abs() <= 1e-324);

        let dom = RawNormDomain::from_raw(&raw);
        let cheb = solve_cheb_free_dims_rcut(&dom, &[1e-310, 0.0], &[0.0], 1, -1e-12, None);
        assert_eq!(cheb.status, ChebStatus::Optimal);
        assert!(cheb.radius.is_finite() && cheb.radius > 0.4);
        assert!(cheb.center.iter().all(|v| v.is_finite()));
    }
}
