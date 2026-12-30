//! Adaptive zero-duplication shallow hybrid tree builder (`build_hybrid_tree`).
//!
//! Combines offline exact linear complexity certification ([`super::certifier`]), sound
//! outward-expanded oblique/axis hyperplane splitting, deduplicated [`PreFactoredLdlt`] factor
//! pooling (`HashMap<Vec<u16>, u32>`), and deterministic parallel top-level subtree construction
//! to produce an L3-cache-resident [`ShallowHybridTree`] (`<< 50 MiB`).

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::eft_affine_sub;
use empqp_core::lp::{DualSimplexLp, LpStatus, StackDualSimplex64, StackLpOutcome, STACK_LP_MAX_D};

use crate::evaluator::run_scoped_batch;
use crate::index::preprocess::SchurQpCore;
use crate::solver::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use super::certifier::{
    box_affine_lower_bound, box_affine_upper_bound, certify_leaf_polytope, find_polytope_center,
    is_polytope_proven_empty, CertOutcome, CertWorkspace, ParamPolytope,
};
use super::ldlt_daqp::{
    extract_infeasible_benders_cut, flops_for_cert_leaf_solve, solve_from_prefactored_with_cert_ws,
    DaqpSolveOutcome, InfeasibleBendersCut, PreFactoredLdlt, StackLdltState, CERT_MAX_K,
    CERT_PIVOT_DIAG_TOL, CERT_ZERO_TOL,
};
use super::tree::{CertifiedLeaf, ShallowHybridTree, SplitNode, LEAF_TAG_BIT};
use super::{eval_ru_into, eval_ru_with_inf};

/// Build configuration for [`super::CertifiedActiveSetTree`].
#[derive(Clone, Debug)]
pub struct HybridTreeConfig {
    /// Target worst-case DAQP iterations per certified leaf (default: `6`).
    pub target_max_iters: u32,
    /// Maximum binary partition depth (default: `16`).
    pub max_depth: u32,
    /// Hard cap on total leaves to keep memory comfortably L3-resident (default: `32_768`).
    pub max_leaves: usize,
    /// Soft memory cap in bytes (default: `48 MiB`).
    pub max_memory_bytes: usize,
    /// Maximum DFS states explored per leaf certification attempt (default: `2_048`).
    pub max_cert_states_per_leaf: usize,
    /// Enable oblique hyperplane splits guided by critical-region boundaries / bisectors
    /// (falling back to balanced widest-axis center splits when unbalanced; default: `true`).
    pub allow_oblique_splits: bool,
    /// Worker thread count for parallel top-level subtree builds (`0` = auto, `1` = serial).
    pub n_threads: usize,
}

impl Default for HybridTreeConfig {
    fn default() -> Self {
        Self {
            target_max_iters: 6,
            max_depth: 16,
            max_leaves: 32_768,
            max_memory_bytes: 48 * 1024 * 1024,
            max_cert_states_per_leaf: 2_048,
            allow_oblique_splits: true,
            n_threads: 0,
        }
    }
}

/// Summary telemetry produced by [`build_hybrid_tree`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HybridTreeBuildReport {
    pub all_certified: bool,
    pub certified_leaves: usize,
    pub total_leaves: usize,
    pub unique_factors: usize,
    pub max_depth: u32,
    pub certified_max_iters: u32,
    pub certified_max_k: u16,
    /// Global worst-case total FLOPs (exact root-to-leaf traversal + DAQP solve budget).
    pub certified_max_flops: u64,
    /// Worst-case root-to-leaf tree traversal FLOPs alone.
    pub tree_traversal_flops: u64,
    pub memory_bytes: usize,
    pub build_secs: f64,
}

/// Local deduplicated factor pool used during serial or per-thread subtree construction.
struct LocalFactorPool {
    factors: Vec<PreFactoredLdlt>,
    map: HashMap<Vec<u16>, u32>,
    bytes: usize,
}

impl LocalFactorPool {
    fn new() -> Self {
        Self {
            factors: Vec::new(),
            map: HashMap::new(),
            bytes: 0,
        }
    }

    fn intern(&mut self, pf: PreFactoredLdlt) -> u32 {
        if let Some(&id) = self.map.get(&pf.act) {
            return id;
        }
        let id = self.factors.len() as u32;
        self.bytes += pf.memory_bytes();
        self.map.insert(pf.act.clone(), id);
        self.factors.push(pf);
        id
    }
}

/// Build a valid, well-conditioned [`PreFactoredLdlt`] seed from a candidate active inequality set.
///
/// Sorts and deduplicates `raw_act`; if the full set fails direct `LDL^T` factorization (e.g.,
/// degenerate corner or `k > CERT_MAX_K`), greedily extracts a maximal independent subset with
/// Schur pivots `> 10 * CERT_PIVOT_DIAG_TOL`, falling back cleanly to the empty set.
fn factor_seed_from_active(qp: &SchurQpCore, raw_act: &[usize]) -> PreFactoredLdlt {
    let m = qp.raw.m;
    let mut act: Vec<u16> = raw_act
        .iter()
        .copied()
        .filter(|&c| c < m && c <= u16::MAX as usize && !qp.is_eq[c])
        .map(|c| c as u16)
        .collect();
    act.sort_unstable();
    act.dedup();

    if act.len() <= CERT_MAX_K {
        if let Some(pf) = PreFactoredLdlt::factor_from_schur(qp, &act) {
            if pf.cond_ratio_lb >= 1e-10 {
                return pf;
            }
        }
    }

    // Greedy linearly-independent subset extraction for degenerate or oversized active sets.
    let mut st = StackLdltState::new();
    let mut p_buf = [0.0f64; CERT_MAX_K];
    let mut y_buf = [0.0f64; CERT_MAX_K];
    let mut kept: Vec<u16> = Vec::with_capacity(act.len().min(CERT_MAX_K));
    for &c in &act {
        if kept.len() >= CERT_MAX_K {
            break;
        }
        if let Some(d_new) = st.solve_add_direction(qp, c, &mut p_buf, &mut y_buf) {
            if d_new > 10.0 * CERT_PIVOT_DIAG_TOL && st.append_from_cached_y(c, &y_buf, d_new) {
                kept.push(c);
            }
        }
    }
    PreFactoredLdlt::factor_from_schur(qp, &kept).unwrap_or_else(PreFactoredLdlt::empty)
}

enum SplitChoice {
    Axis {
        axis: usize,
        thresh: f64,
        left: ParamPolytope,
        right: ParamPolytope,
    },
    Oblique {
        normal: Vec<f64>,
        rhs: f64,
        left: ParamPolytope,
        right: ParamPolytope,
    },
}

/// Overflow-safe L2 normalization of a hyperplane `a^T theta <= b`, returning unit `(u, ub)`.
fn normalize_unit_plane(a: &[f64], b: f64) -> Option<(Vec<f64>, f64)> {
    if a.is_empty() || !b.is_finite() {
        return None;
    }
    let mut a_inf = 0.0f64;
    for &v in a {
        if !v.is_finite() {
            return None;
        }
        a_inf = a_inf.max(v.abs());
    }
    if a_inf <= 1e-15 {
        return None;
    }
    let mut s2 = 0.0f64;
    for &v in a {
        let sv = v / a_inf;
        s2 = fmadd(sv, sv, s2);
    }
    let nrm = a_inf * s2.sqrt();
    if !(nrm.is_finite() && nrm > 1e-15) {
        return None;
    }
    let inv = 1.0 / nrm;
    let ub = b * inv;
    if !ub.is_finite() {
        return None;
    }
    let mut u = Vec::with_capacity(a.len());
    for &v in a {
        let uv = v * inv;
        if !uv.is_finite() {
            return None;
        }
        u.push(uv);
    }
    Some((u, ub))
}

/// Maximum `StackDualSimplex64` iterations per lightweight `d = p` support-projection solve.
const SUPPORT_LP_MAX_ITERS: usize = 128;

/// Maximum `DualSimplexLp` fallback iterations for `p > STACK_LP_MAX_D` or oblique axis projection.
const SUPPORT_FALLBACK_LP_MAX_ITERS: usize = 512;

/// Reusable `d = p` normalized direction-LP workspace prepared once per polytope and shared across
/// true projection support-balance scoring (`<= 8` candidates) and oblique axis-midpoint splits.
struct DirLpScratch {
    stack_lp: Box<StackDualSimplex64>,
    dual_lp: DualSimplexLp,
    lp_a: Vec<f64>,
    lp_b: Vec<f64>,
    box_base: usize,
    p: usize,
    is_pure_box: bool,
    ready: bool,
}

impl DirLpScratch {
    fn new() -> Self {
        Self {
            stack_lp: Box::new(StackDualSimplex64::new()),
            dual_lp: DualSimplexLp::empty(),
            lp_a: Vec::new(),
            lp_b: Vec::new(),
            box_base: 0,
            p: 0,
            is_pure_box: true,
            ready: false,
        }
    }

    /// Build normalized `d = p` LP rows for `poly` once (skipping box-redundant cuts and appending
    /// the `2 * p` coordinate box rows at `box_base`). Pure-box polytopes complete in `O(p)`.
    fn prepare(&mut self, poly: &ParamPolytope) -> bool {
        let p = poly.p;
        self.p = p;
        self.ready = false;
        if p == 0 {
            return false;
        }
        for j in 0..p {
            if !(poly.lo[j].is_finite() && poly.hi[j].is_finite()) || poly.lo[j] > poly.hi[j] {
                return false;
            }
        }
        if poly.b_rhs.is_empty() {
            self.is_pure_box = true;
            self.ready = true;
            return true;
        }

        self.lp_a.clear();
        self.lp_b.clear();
        for i in 0..poly.b_rhs.len() {
            let row = &poly.a_rows[i * p..(i + 1) * p];
            let rhs = poly.b_rhs[i];
            if !rhs.is_finite() {
                return false;
            }
            if let Some(ub) = box_affine_upper_bound(row, &poly.lo, &poly.hi) {
                if ub <= rhs {
                    continue;
                }
            }
            let mut r_inf = 0.0f64;
            for &v in row {
                if !v.is_finite() {
                    return false;
                }
                r_inf = r_inf.max(v.abs());
            }
            if r_inf == 0.0 {
                if rhs < 0.0 {
                    return false;
                }
                continue;
            }
            let mut s2 = 0.0f64;
            for &v in row {
                let sv = v / r_inf;
                s2 = fmadd(sv, sv, s2);
            }
            let nrm = r_inf * s2.sqrt();
            if !(nrm.is_finite() && nrm > 0.0) {
                return false;
            }
            let inv_n = 1.0 / nrm;
            let bn = rhs * inv_n;
            if !(inv_n.is_finite() && bn.is_finite()) {
                return false;
            }
            for &v in row {
                let vn = v * inv_n;
                if !vn.is_finite() {
                    return false;
                }
                self.lp_a.push(vn);
            }
            self.lp_b.push(bn);
        }

        if self.lp_b.is_empty() {
            self.is_pure_box = true;
            self.ready = true;
            return true;
        }

        let box_base = self.lp_b.len();
        for j in 0..p {
            for k in 0..p {
                self.lp_a.push(if k == j { 1.0 } else { 0.0 });
            }
            self.lp_b.push(poly.hi[j]);
            for k in 0..p {
                self.lp_a.push(if k == j { -1.0 } else { 0.0 });
            }
            self.lp_b.push(-poly.lo[j]);
        }
        self.box_base = box_base;
        self.is_pure_box = false;
        self.ready = true;
        true
    }

    /// Maximize `dir^T theta` over the prepared polytope via `StackDualSimplex64` (`p <= 32`),
    /// with optional `DualSimplexLp` fallback.
    fn solve_max_dir(
        &mut self,
        dir: &[f64],
        dir_scale: f64,
        allow_dual_fallback: bool,
    ) -> Option<f64> {
        let p = self.p;
        let m_lp = self.lp_b.len();
        if p <= STACK_LP_MAX_D {
            let mut d_scaled = [0.0f64; STACK_LP_MAX_D];
            for j in 0..p {
                let v = dir[j] / dir_scale;
                if !v.is_finite() {
                    return None;
                }
                d_scaled[j] = v;
            }
            self.stack_lp
                .init_dir_box(p, self.box_base, &d_scaled[..p], &self.lp_b);
            let out = self.stack_lp.run_phase2(
                &self.lp_a,
                &self.lp_b,
                m_lp,
                SUPPORT_LP_MAX_ITERS,
                |_| false,
            );
            if out == StackLpOutcome::Optimal {
                let x = self.stack_lp.x();
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(dir[j], x[j], dot);
                }
                if dot.is_finite() {
                    return Some(dot);
                }
            }
            if !allow_dual_fallback {
                return None;
            }
        }

        let mut c_obj = Vec::with_capacity(p);
        for &dj in &dir[..p] {
            let v = -dj / dir_scale;
            if !v.is_finite() {
                return None;
            }
            c_obj.push(v);
        }
        self.dual_lp
            .reset_in_place(p, &c_obj, &self.lp_a, &self.lp_b);
        self.dual_lp.set_max_iters(SUPPORT_FALLBACK_LP_MAX_ITERS);
        let cert = self.dual_lp.solve();
        if cert.status == LpStatus::Optimal && cert.x.len() >= p {
            let mut dot = 0.0f64;
            for j in 0..p {
                dot = fmadd(dir[j], cert.x[j], dot);
            }
            if dot.is_finite() {
                return Some(dot);
            }
        }
        None
    }

    /// True projection support range `[u_min, u_max]` of `dir^T theta` over `poly`:
    /// exact `O(p)` on pure boxes, or two lightweight `d = p` `StackDualSimplex64` solves on
    /// oblique polytopes.
    fn support_range(
        &mut self,
        poly: &ParamPolytope,
        dir: &[f64],
        allow_dual_fallback: bool,
    ) -> Option<(f64, f64)> {
        let p = poly.p;
        if !self.ready || self.p != p || dir.len() != p {
            return None;
        }
        let (box_min, box_max) = box_dir_support_range(poly, dir)?;
        if self.is_pure_box {
            return Some((box_min, box_max));
        }

        let mut dir_scale = 0.0f64;
        for &dj in dir {
            if !dj.is_finite() {
                return None;
            }
            dir_scale = dir_scale.max(dj.abs());
        }
        if !(dir_scale.is_finite() && dir_scale > 1e-15) {
            return None;
        }

        let raw_max = self.solve_max_dir(dir, dir_scale, allow_dual_fallback)?;
        let raw_min = if p <= STACK_LP_MAX_D {
            let mut neg_dir = [0.0f64; STACK_LP_MAX_D];
            for j in 0..p {
                neg_dir[j] = -dir[j];
            }
            -self.solve_max_dir(&neg_dir[..p], dir_scale, allow_dual_fallback)?
        } else {
            let neg_dir: Vec<f64> = dir.iter().map(|&v| -v).collect();
            -self.solve_max_dir(&neg_dir, dir_scale, allow_dual_fallback)?
        };
        if !(raw_min.is_finite() && raw_max.is_finite()) {
            return None;
        }
        let u_min = raw_min.max(box_min);
        let u_max = raw_max.min(box_max);
        (u_max >= u_min).then_some((u_min, u_max))
    }

    /// True axial projection `[x_min, x_max]` of `poly` onto coordinate axis `ax` using two
    /// `StackDualSimplex64(+-e_ax)` solves (with `DualSimplexLp` fallback).
    fn axis_support_range(&mut self, poly: &ParamPolytope, ax: usize) -> Option<(f64, f64)> {
        let p = poly.p;
        if !self.ready || self.p != p || ax >= p {
            return None;
        }
        if self.is_pure_box {
            return Some((poly.lo[ax], poly.hi[ax]));
        }
        if p <= STACK_LP_MAX_D {
            let mut e_ax = [0.0f64; STACK_LP_MAX_D];
            e_ax[ax] = 1.0;
            self.support_range(poly, &e_ax[..p], true)
        } else {
            let mut e_ax = vec![0.0f64; p];
            e_ax[ax] = 1.0;
            self.support_range(poly, &e_ax, true)
        }
    }
}

/// Exact `O(p)` support interval `[u_min, u_max]` of `u^T theta` over outer box `[lo, hi]`.
fn box_dir_support_range(poly: &ParamPolytope, u: &[f64]) -> Option<(f64, f64)> {
    let p = poly.p;
    if u.len() != p {
        return None;
    }
    let mut u_min = 0.0f64;
    let mut u_max = 0.0f64;
    for j in 0..p {
        let uj = u[j];
        let lo = poly.lo[j];
        let hi = poly.hi[j];
        if !(uj.is_finite() && lo.is_finite() && hi.is_finite()) || lo > hi {
            return None;
        }
        if uj >= 0.0 {
            u_min = fmadd(uj, lo, u_min);
            u_max = fmadd(uj, hi, u_max);
        } else {
            u_min = fmadd(uj, hi, u_min);
            u_max = fmadd(uj, lo, u_max);
        }
    }
    (u_min.is_finite() && u_max.is_finite() && u_max >= u_min).then_some((u_min, u_max))
}

/// Support balance `min(ub - u_min, u_max - ub) / (u_max - u_min)` from `[u_min, u_max]`,
/// requiring `u_max > u_min + 1e-12` and strictly interior `u_min < ub < u_max`.
#[inline]
fn support_balance_from_range(u_min: f64, u_max: f64, ub: f64) -> Option<f64> {
    if !(u_min.is_finite() && u_max.is_finite() && ub.is_finite()) {
        return None;
    }
    if !(u_max > u_min + 1e-12 && ub > u_min && ub < u_max) {
        return None;
    }
    let bal = (ub - u_min).min(u_max - ub) / (u_max - u_min);
    (bal.is_finite() && bal > 0.0).then_some(bal)
}

/// Exact `O(p)` pure-box support balance of hyperplane `u^T theta <= ub`.
fn box_plane_support_balance(poly: &ParamPolytope, u: &[f64], ub: f64) -> Option<f64> {
    let (u_min, u_max) = box_dir_support_range(poly, u)?;
    support_balance_from_range(u_min, u_max, ub)
}

/// True projection support balance of unit hyperplane `u^T theta <= ub` over `poly`.
fn plane_support_balance(
    poly: &ParamPolytope,
    u: &[f64],
    ub: f64,
    dir_lp: &mut DirLpScratch,
) -> Option<f64> {
    let (u_min, u_max) = dir_lp.support_range(poly, u, false)?;
    support_balance_from_range(u_min, u_max, ub)
}

enum BendersSplitResult {
    Split(SplitChoice),
    PureInfeasible,
    Unbalanced,
}

/// Attempt to cleave off a primal-infeasible outer region along exact Benders feasibility boundary
/// `bn^T theta - br < 0` (infeasible side) vs `>= 0` (feasible side), certifying `PureInfeasible`
/// only via `box_affine_upper_bound <= ub + tol` or `is_polytope_proven_empty(feas_child)`, and
/// relaxing support balance to `bal >= 0.02` when `stagnant_streak < 2`.
fn try_benders_split(
    poly: &ParamPolytope,
    bn: &[f64],
    br: f64,
    allow_oblique: bool,
    stagnant_streak: u8,
    ws: &mut CertWorkspace,
    dir_lp: &mut DirLpScratch,
) -> BendersSplitResult {
    let p = poly.p;
    let Some((u, ub)) = normalize_unit_plane(bn, br) else {
        return BendersSplitResult::Unbalanced;
    };
    if u.len() != p {
        return BendersSplitResult::Unbalanced;
    }
    let ub_tol = 1e-12 * (1.0 + ub.abs());
    if box_affine_upper_bound(&u, &poly.lo, &poly.hi).is_some_and(|box_ub| box_ub <= ub + ub_tol) {
        return BendersSplitResult::PureInfeasible;
    }

    let min_bal = if stagnant_streak < 2 { 0.02 } else { 0.30 };

    let u_inf = u.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let axis_tol = 1e-12 * u_inf;
    let mut single_axis: Option<usize> = None;
    let mut multi_axis = false;
    for (j, &v) in u.iter().enumerate() {
        if v.abs() > axis_tol {
            if single_axis.is_none() {
                single_axis = Some(j);
            } else {
                multi_axis = true;
                break;
            }
        }
    }

    if !multi_axis {
        let Some(ax) = single_axis else {
            return BendersSplitResult::Unbalanced;
        };
        let thresh = ub / u[ax];
        let Some((pl, pr)) = poly.split_axis(ax, thresh) else {
            // Threshold lies outside `[lo[ax], hi[ax]]`: check if entire box is infeasible.
            if (u[ax] > 0.0 && poly.hi[ax] <= thresh) || (u[ax] < 0.0 && poly.lo[ax] >= thresh) {
                return BendersSplitResult::PureInfeasible;
            }
            return BendersSplitResult::Unbalanced;
        };
        let feas_child = if u[ax] > 0.0 { &pr } else { &pl };
        if is_polytope_proven_empty(feas_child, ws) {
            return BendersSplitResult::PureInfeasible;
        }
        if !dir_lp.prepare(poly) {
            return BendersSplitResult::Unbalanced;
        }
        let Some(bal) = plane_support_balance(poly, &u, ub, dir_lp) else {
            return BendersSplitResult::Unbalanced;
        };
        if bal < min_bal {
            return BendersSplitResult::Unbalanced;
        }
        if let (Some((_, rl)), Some((_, rr))) =
            (find_polytope_center(&pl, ws), find_polytope_center(&pr, ws))
        {
            if rl > 0.0 && rr > 0.0 {
                return BendersSplitResult::Split(SplitChoice::Axis {
                    axis: ax,
                    thresh,
                    left: pl,
                    right: pr,
                });
            }
        }
        return BendersSplitResult::Unbalanced;
    }

    let Some((pl, pr)) = poly.split_oblique_outward(&u, ub) else {
        return BendersSplitResult::Unbalanced;
    };
    // Right child is `-u^T theta <= -ub + eps` (the feasible side `g_inf(theta) >= 0`).
    if is_polytope_proven_empty(&pr, ws) {
        return BendersSplitResult::PureInfeasible;
    }
    if !allow_oblique || !dir_lp.prepare(poly) {
        return BendersSplitResult::Unbalanced;
    }
    let Some(bal) = plane_support_balance(poly, &u, ub, dir_lp) else {
        return BendersSplitResult::Unbalanced;
    };
    if bal < min_bal {
        return BendersSplitResult::Unbalanced;
    }
    if let (Some((_, rl)), Some((_, rr))) =
        (find_polytope_center(&pl, ws), find_polytope_center(&pr, ws))
    {
        if rl > 0.0 && rr > 0.0 {
            return BendersSplitResult::Split(SplitChoice::Oblique {
                normal: u,
                rhs: ub,
                left: pl,
                right: pr,
            });
        }
    }
    BendersSplitResult::Unbalanced
}

/// Inward-shifted Benders split along `(bn, 0.5 * (dot(bn, theta_c) + br))` used when a pure
/// infeasible cell touches an ill-conditioned Benders boundary and returns
/// `infeasible_farkas_margin_uncertified`, cleaving off the deep infeasible half to certify in
/// one leaf.
fn try_shifted_infeasible_benders_split(
    poly: &ParamPolytope,
    theta_c: &[f64],
    bn: &[f64],
    br: f64,
    allow_oblique: bool,
    ws: &mut CertWorkspace,
) -> Option<SplitChoice> {
    let p = poly.p;
    if theta_c.len() < p {
        return None;
    }
    let (u, ub) = normalize_unit_plane(bn, br)?;
    if u.len() != p {
        return None;
    }
    let mut dot_c = 0.0f64;
    for j in 0..p {
        dot_c = fmadd(u[j], theta_c[j], dot_c);
    }
    if !(dot_c.is_finite() && dot_c < ub) {
        return None;
    }
    let shifted_rhs = 0.5 * dot_c + 0.5 * ub;
    if !(shifted_rhs.is_finite() && shifted_rhs > dot_c && shifted_rhs < ub) {
        return None;
    }

    let u_inf = u.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let axis_tol = 1e-12 * u_inf;
    let mut single_axis: Option<usize> = None;
    let mut multi_axis = false;
    for (j, &v) in u.iter().enumerate() {
        if v.abs() > axis_tol {
            if single_axis.is_none() {
                single_axis = Some(j);
            } else {
                multi_axis = true;
                break;
            }
        }
    }

    if !multi_axis {
        let ax = single_axis?;
        let thresh = shifted_rhs / u[ax];
        let (pl, pr) = poly.split_axis(ax, thresh)?;
        if !is_polytope_proven_empty(&pl, ws) && !is_polytope_proven_empty(&pr, ws) {
            return Some(SplitChoice::Axis {
                axis: ax,
                thresh,
                left: pl,
                right: pr,
            });
        }
        return None;
    }

    if !allow_oblique {
        return None;
    }
    let (pl, pr) = poly.split_oblique_outward(&u, shifted_rhs)?;
    if !is_polytope_proven_empty(&pl, ws) && !is_polytope_proven_empty(&pr, ws) {
        return Some(SplitChoice::Oblique {
            normal: u,
            rhs: shifted_rhs,
            left: pl,
            right: pr,
        });
    }
    None
}

/// Select a sound, projection-support balanced split of `poly`:
/// 1. Prepares the normalized `d = p` direction LP once and scores up to `5` critical hyperplanes
///    by true projection support balance (`plane_support_balance`) with dimension-independent
///    Chebyshev radius thresholds and `stagnant_streak >= 1` anti-stagnation
///    (`rl.max(rr) <= 0.85 * parent_radius`).
/// 2. Ranks critical hyperplanes by composite score `bal + if sep { 0.10 } else { 0.0 }` and
///    returns immediately on the first hyperplane passing radius checks, skipping witness-bisector
///    support LPs entirely when a critical hyperplane succeeds.
/// 3. Evaluates the heuristic `witness` bisector only if all critical hyperplanes fail, enforcing
///    strict radius-shrinking gates (`bal >= 0.30`, `rl, rr >= 0.25 * R`, `min/max >= 0.35`,
///    `max(rl, rr) <= 0.85 * R`) to prevent high-dimensional corner-peeling comb trees.
/// 4. Falls back to outer-box-width-ranked axis splits (`0.85 * max_span` prioritizes witness
///    separation), cutting at exact projection midpoint `0.5 * (x_min + x_max)` via two
///    `StackDualSimplex64(+-e_ax)` solves when stagnating or when box midpoint leaves an oblique
///    half empty.
///
/// Sound 0-LP 1-cut Lagrangian dual lower bound on `c0 + row^T theta` over `poly`, returning
/// early as soon as the lower bound reaches `thresh`.
#[inline]
fn poly_lagrangian_lb(
    c0: f64,
    row: &[f64],
    poly: &ParamPolytope,
    cut_inv_n2: &[f64],
    thresh: f64,
    adj: &mut [f64],
) -> f64 {
    let p = poly.p;
    let Some(box_lb) = box_affine_lower_bound(row, &poly.lo, &poly.hi) else {
        return f64::NEG_INFINITY;
    };
    let mut v_best = c0 + box_lb;
    if v_best >= thresh {
        return v_best;
    }
    for (i, &inv_n2) in cut_inv_n2.iter().enumerate() {
        if inv_n2 == 0.0 {
            continue;
        }
        let a_i = &poly.a_rows[i * p..(i + 1) * p];
        let mut dot = 0.0f64;
        for d in 0..p {
            dot = fmadd(row[d], a_i[d], dot);
        }
        if !(dot.is_finite() && dot < 0.0) {
            continue;
        }
        let lam = (-dot) * inv_n2;
        if !(lam.is_finite() && lam > 0.0) {
            continue;
        }
        for d in 0..p {
            adj[d] = fmadd(lam, a_i[d], row[d]);
        }
        if let Some(lb_adj) = box_affine_lower_bound(&adj[..p], &poly.lo, &poly.hi) {
            let v_cut = c0 + lb_adj - lam * poly.b_rhs[i];
            if v_cut.is_finite() && v_cut > v_best {
                v_best = v_cut;
                if v_best >= thresh {
                    return v_best;
                }
            }
        }
    }
    v_best
}

fn precompute_cut_inv_n2(poly: &ParamPolytope) -> Vec<f64> {
    let p = poly.p;
    let n_cuts = poly.b_rhs.len();
    let mut out = Vec::with_capacity(n_cuts);
    for i in 0..n_cuts {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let mut n2 = 0.0f64;
        for &v in row {
            n2 = fmadd(v, v, n2);
        }
        out.push(if n2.is_finite() && n2 > 1e-24 {
            1.0 / n2
        } else {
            0.0
        });
    }
    out
}

/// Fast `O(m * (k + p))` switching-constraint count (with exact polytope LP refinement via
/// `dir_lp` when `!poly.b_rhs.is_empty() && p <= STACK_LP_MAX_D`, so oblique critical hyperplanes
/// get exact credit when they eliminate a switching constraint on a child polytope).
/// Unpack `pf` into `st` and solve exact affine multipliers `lam(theta) = lam_c0 + lam_cth * theta`
/// (`k x p` row-major) for all `k = pf.act.len()` active constraints.
fn solve_seed_affine_lam(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    st: &mut StackLdltState,
    lam_c0: &mut [f64; CERT_MAX_K],
    lam_cth: &mut Vec<f64>,
) -> bool {
    let p = qp.raw.p;
    let m_pad = qp.m_pad;
    let k = pf.act.len();
    st.load_prefactored(pf);
    lam_cth.resize(k * p, 0.0);
    if k == 0 {
        return true;
    }
    let mut rhs = [0.0f64; CERT_MAX_K];
    let mut sol = [0.0f64; CERT_MAX_K];
    for r in 0..k {
        rhs[r] = -qp.ru0[st.act[r] as usize];
    }
    if !st.solve_rhs(&rhs[..k], &mut lam_c0[..k]) {
        return false;
    }
    for d in 0..p {
        for r in 0..k {
            rhs[r] = -qp.ru_t[d * m_pad + st.act[r] as usize];
        }
        if !st.solve_rhs(&rhs[..k], &mut sol[..k]) {
            return false;
        }
        for r in 0..k {
            lam_cth[r * p + d] = sol[r];
        }
    }
    true
}

/// Evaluate exact affine inactive slack `s_j(theta) = s_c0 + s_cth^T theta` at constraint `j`
/// given the unpacked seed `st` and affine multipliers `(lam_c0, lam_cth)`.
#[inline]
fn eval_inactive_affine_slack(
    qp: &SchurQpCore,
    st: &StackLdltState,
    lam_c0: &[f64],
    lam_cth: &[f64],
    j: usize,
    s_cth: &mut [f64],
) -> f64 {
    let p = qp.raw.p;
    let m_pad = qp.m_pad;
    let k = st.k;
    let mut s_c0 = qp.ru0[j];
    for d in 0..p {
        s_cth[d] = qp.ru_t[d * m_pad + j];
    }
    for r in 0..k {
        let ar = st.act[r] as usize;
        let mij = qp.m_mat[ar * m_pad + j];
        s_c0 = fmadd(mij, lam_c0[r], s_c0);
        let lrow = &lam_cth[r * p..(r + 1) * p];
        for d in 0..p {
            s_cth[d] = fmadd(mij, lrow[d], s_cth[d]);
        }
    }
    s_c0
}

/// Optionally appends deadband-center switching hyperplanes into `out_hints`.
fn count_switching_and_hints(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    poly: &ParamPolytope,
    dir_lp: Option<&mut DirLpScratch>,
    mut out_hints: Option<&mut Vec<(Vec<f64>, f64)>>,
) -> (usize, f64) {
    let m = qp.raw.m;
    let p = poly.p;
    let m_pad = qp.m_pad;
    let k = pf.act.len();
    let n_cuts = poly.b_rhs.len();
    let mut dir_lp = dir_lp;
    let use_exact_lp = n_cuts > 0
        && p <= STACK_LP_MAX_D
        && dir_lp.as_deref_mut().is_some_and(|dl| dl.prepare(poly));

    let cut_inv_n2 = precompute_cut_inv_n2(poly);

    let mut st = StackLdltState::new();
    let mut lam_c0 = [0.0f64; CERT_MAX_K];
    let mut lam_cth = Vec::new();
    if !solve_seed_affine_lam(qp, pf, &mut st, &mut lam_c0, &mut lam_cth) {
        return (m, f64::INFINITY);
    }
    let mut neg_dir = vec![0.0f64; p];
    let mut adj_row = vec![0.0f64; p];
    let mut sw_count = 0usize;
    let mut viol_sum = 0.0f64;

    let poly_min_val = |c0: f64,
                        row: &[f64],
                        thresh: f64,
                        neg_d: &mut [f64],
                        adj: &mut [f64],
                        dl_opt: &mut Option<&mut DirLpScratch>|
     -> f64 {
        let v_best = poly_lagrangian_lb(c0, row, poly, &cut_inv_n2, thresh, adj);
        if v_best >= thresh || !use_exact_lp {
            return v_best;
        }
        let mut scale = 0.0f64;
        for d in 0..p {
            let nv = -row[d];
            neg_d[d] = nv;
            scale = scale.max(nv.abs());
        }
        if scale <= 1e-15 || !scale.is_finite() {
            return v_best;
        }
        if let Some(dl) = dl_opt.as_deref_mut() {
            if let Some(max_neg) = dl.solve_max_dir(neg_d, scale, false) {
                let v_lp = c0 - max_neg;
                if v_lp.is_finite() {
                    return v_lp.max(v_best);
                }
            }
        }
        v_best
    };

    let poly_max_exceeds = |c0: f64, row: &[f64], thresh: f64, adj: &mut [f64]| -> bool {
        let Some(box_ub) = box_affine_upper_bound(row, &poly.lo, &poly.hi) else {
            return false;
        };
        let mut ub_best = c0 + box_ub;
        if ub_best <= thresh {
            return false;
        }
        for (i, &inv_n2) in cut_inv_n2.iter().enumerate() {
            if inv_n2 == 0.0 {
                continue;
            }
            let a_i = &poly.a_rows[i * p..(i + 1) * p];
            let mut dot = 0.0f64;
            for d in 0..p {
                dot = fmadd(row[d], a_i[d], dot);
            }
            if !(dot.is_finite() && dot > 0.0) {
                continue;
            }
            let mu = dot * inv_n2;
            if !(mu.is_finite() && mu > 0.0) {
                continue;
            }
            for d in 0..p {
                adj[d] = fmadd(-mu, a_i[d], row[d]);
            }
            if let Some(ub_adj) = box_affine_upper_bound(&adj[..p], &poly.lo, &poly.hi) {
                let v_cut = c0 + ub_adj + mu * poly.b_rhs[i];
                if v_cut.is_finite() && v_cut < ub_best {
                    ub_best = v_cut;
                    if ub_best <= thresh {
                        return false;
                    }
                }
            }
        }
        ub_best > thresh
    };

    for r in 0..k {
        let lrow = &lam_cth[r * p..(r + 1) * p];
        let ar = st.act[r] as usize;
        let m_rr = qp.m_mat[ar * m_pad + ar].max(1e-6);
        let lam_db = (0.5 * CERT_ZERO_TOL / m_rr).clamp(2e-13, 1e-11);
        // Evaluate switching at `0.25 * lam_db` (matching certifier's `~lam_err` trigger)
        // while placing split hyperplanes at `lam_db` so outward-rounded children strictly
        // clear the switching boundary on both sides.
        let lam_sw_thr = 0.25 * lam_db;
        let v = poly_min_val(
            lam_c0[r],
            lrow,
            lam_sw_thr,
            &mut neg_dir,
            &mut adj_row,
            &mut dir_lp,
        );
        if v < lam_sw_thr {
            sw_count += 1;
            viol_sum += (lam_sw_thr - v).min(10.0);
            if let Some(hints) = out_hints.as_deref_mut() {
                if poly_max_exceeds(lam_c0[r], lrow, lam_db, &mut adj_row) {
                    hints.push((lrow.to_vec(), -lam_c0[r] + lam_db));
                }
            }
        }
    }

    let mut s_cth = vec![0.0f64; p];
    let s_sw_thr = -0.9 * CERT_ZERO_TOL;
    for j in 0..m {
        if qp.is_eq[j] || st.contains(j as u16) {
            continue;
        }
        let s_c0 = eval_inactive_affine_slack(qp, &st, &lam_c0, &lam_cth, j, &mut s_cth);
        let v = poly_min_val(
            s_c0,
            &s_cth,
            s_sw_thr,
            &mut neg_dir,
            &mut adj_row,
            &mut dir_lp,
        );
        if v < s_sw_thr {
            sw_count += 1;
            viol_sum += (s_sw_thr - v).min(10.0);
            if let Some(hints) = out_hints.as_deref_mut() {
                if poly_max_exceeds(s_c0, &s_cth, -0.5 * CERT_ZERO_TOL, &mut adj_row) {
                    hints.push((s_cth.clone(), -s_c0 - 0.5 * CERT_ZERO_TOL));
                }
            }
        }
    }
    (sw_count, viol_sum)
}

/// Fast 0-LP probe returning `(exceeded, max_iters_seen)` across `theta_c` + `2p` axial + up to 8
/// diagonal rays inside `poly`.
fn probe_max_iters_fast(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    poly: &ParamPolytope,
    theta_c: &[f64],
    target_max_iters: u32,
    ws: &mut ProbeWorkspace,
) -> (bool, u32) {
    let p = poly.p;
    if theta_c.len() < p || !contains_point_eft(poly, theta_c) {
        return (false, 0);
    }
    let mut max_it = 0u32;
    let lim = target_max_iters.saturating_add(4);
    let mut check_pt = |pt: &[f64], ws: &mut ProbeWorkspace| -> bool {
        match eval_point_iters(qp, pf, pt, lim, ws) {
            Some(it) => {
                if it > max_it {
                    max_it = it;
                }
                it > target_max_iters
            }
            None => {
                max_it = lim + 1;
                true
            }
        }
    };
    if check_pt(&theta_c[..p], ws) {
        return (true, max_it);
    }
    let n_cuts = poly.b_rhs.len();
    ws.cut_slacks.clear();
    for i in 0..n_cuts {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let sl = eft_affine_sub(poly.b_rhs[i], row, &theta_c[..p]);
        if !sl.is_finite() || sl < 0.0 {
            return (false, max_it);
        }
        ws.cut_slacks.push(sl);
    }
    let mut pt = vec![0.0f64; p];
    for ax in 0..p {
        for &dir in &[1.0f64, -1.0f64] {
            let mut tmax = if dir > 0.0 {
                (poly.hi[ax] - theta_c[ax]).max(0.0)
            } else {
                (theta_c[ax] - poly.lo[ax]).max(0.0)
            };
            for (i, &sl) in ws.cut_slacks.iter().enumerate() {
                let alpha = dir * poly.a_rows[i * p + ax];
                if alpha > 0.0 {
                    let b = sl / alpha;
                    if b.is_finite() && b < tmax {
                        tmax = b.max(0.0);
                    }
                }
            }
            if !(tmax.is_finite() && tmax > 1e-12) {
                continue;
            }
            pt.copy_from_slice(&theta_c[..p]);
            pt[ax] = (theta_c[ax] + dir * 0.99 * tmax).clamp(poly.lo[ax], poly.hi[ax]);
            if contains_point_eft(poly, &pt) && check_pt(&pt, ws) {
                return (true, max_it);
            }
        }
    }
    if p >= 2 {
        let n_diag = (2 * p).min(8);
        let mut rng_state =
            0x9E37_79B9_7F4A_7C15u64 ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut dbuf = vec![0.0f64; p];
        for r in 0..n_diag {
            match r {
                0 => dbuf.fill(1.0),
                1 => dbuf.fill(-1.0),
                2 => {
                    for (j, slot) in dbuf.iter_mut().enumerate() {
                        *slot = if (j & 1) == 0 { 1.0 } else { -1.0 };
                    }
                }
                3 => {
                    for (j, slot) in dbuf.iter_mut().enumerate() {
                        *slot = if (j & 1) == 0 { -1.0 } else { 1.0 };
                    }
                }
                k if (k & 1) == 0 => {
                    for slot in &mut dbuf {
                        *slot = if (splitmix64_next(&mut rng_state) & 1) == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                    }
                }
                _ => {
                    for slot in &mut dbuf {
                        *slot = -*slot;
                    }
                }
            }
            let mut tmax = f64::INFINITY;
            for j in 0..p {
                let sp_j = (poly.hi[j] - poly.lo[j]).max(1e-12);
                let dj = dbuf[j] * sp_j;
                let b = if dj > 0.0 {
                    (poly.hi[j] - theta_c[j]).max(0.0) / dj
                } else {
                    (theta_c[j] - poly.lo[j]).max(0.0) / (-dj)
                };
                if b.is_finite() && b < tmax {
                    tmax = b;
                }
            }
            for (i, &sl) in ws.cut_slacks.iter().enumerate() {
                let row = &poly.a_rows[i * p..(i + 1) * p];
                let mut al = 0.0f64;
                for j in 0..p {
                    let sp_j = (poly.hi[j] - poly.lo[j]).max(1e-12);
                    al = fmadd(row[j], dbuf[j] * sp_j, al);
                }
                if al > 0.0 {
                    let b = sl / al;
                    if b.is_finite() && b < tmax {
                        tmax = b.max(0.0);
                    }
                }
            }
            if !(tmax.is_finite() && tmax > 1e-12) {
                continue;
            }
            for j in 0..p {
                let sp_j = (poly.hi[j] - poly.lo[j]).max(1e-12);
                pt[j] =
                    fmadd(dbuf[j] * sp_j, 0.99 * tmax, theta_c[j]).clamp(poly.lo[j], poly.hi[j]);
            }
            if contains_point_eft(poly, &pt) && check_pt(&pt, ws) {
                return (true, max_it);
            }
        }
    }
    (false, max_it)
}

/// Fast single-point DAQP solve from the empty set returning the sorted optimal active inequality
/// set at `theta[..p]` (in ~1 us with 0 heap overhead beyond the returned `Vec<u16>`).
fn solve_daqp_active_at(
    qp: &SchurQpCore,
    theta: &[f64],
    ws: &mut ProbeWorkspace,
) -> Option<Vec<u16>> {
    let p = qp.raw.p;
    let n = qp.raw.n;
    if theta.len() < p {
        return None;
    }
    let tier = CpuTier::active();
    let ru_inf = eval_ru_with_inf(qp, &theta[..p], &mut ws.ru, tier)?;
    let empty_pf = PreFactoredLdlt::empty();
    ws.act_out.clear();
    match solve_from_prefactored_with_cert_ws(
        qp,
        &empty_pf,
        &theta[..p],
        &ws.ru,
        ru_inf,
        64,
        true,
        tier,
        &mut ws.ldlt,
        &mut ws.slacks,
        &mut ws.z[..n],
        &mut ws.lam_act,
        &mut ws.act_out,
    ) {
        DaqpSolveOutcome::Optimal(_, _) => {
            let mut act = ws.act_out.clone();
            act.sort_unstable();
            act.dedup();
            Some(act)
        }
        _ => None,
    }
}

/// Factorize a well-conditioned [`PreFactoredLdlt`] by greedily keeping linearly independent
/// constraints in priority order, then re-factoring in canonical sorted order for deduplication.
fn factor_priority_u16_seed(qp: &SchurQpCore, ordered_act: &[u16]) -> PreFactoredLdlt {
    let m = qp.raw.m;
    let mut dedup: Vec<u16> = Vec::with_capacity(ordered_act.len());
    for &c in ordered_act {
        if (c as usize) < m && !qp.is_eq[c as usize] && !dedup.contains(&c) {
            dedup.push(c);
        }
    }
    if dedup.is_empty() {
        return PreFactoredLdlt::empty();
    }
    if dedup.len() <= CERT_MAX_K {
        let mut sorted = dedup.clone();
        sorted.sort_unstable();
        if let Some(pf) = PreFactoredLdlt::factor_from_schur(qp, &sorted) {
            if pf.cond_ratio_lb >= 1e-10 {
                return pf;
            }
        }
    }
    let mut st = StackLdltState::new();
    let mut p_buf = [0.0f64; CERT_MAX_K];
    let mut y_buf = [0.0f64; CERT_MAX_K];
    let mut kept: Vec<u16> = Vec::with_capacity(dedup.len().min(CERT_MAX_K));
    for &c in &dedup {
        if kept.len() >= CERT_MAX_K {
            break;
        }
        if let Some(d_new) = st.solve_add_direction(qp, c, &mut p_buf, &mut y_buf) {
            if d_new > 10.0 * CERT_PIVOT_DIAG_TOL && st.append_from_cached_y(c, &y_buf, d_new) {
                kept.push(c);
            }
        }
    }
    kept.sort_unstable();
    PreFactoredLdlt::factor_from_schur(qp, &kept)
        .filter(|pf| pf.cond_ratio_lb >= 1e-10)
        .unwrap_or_else(PreFactoredLdlt::empty)
}

fn priority_union_u16(primary: &[u16], secondary: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(primary.len() + secondary.len());
    for &c in primary {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    for &c in secondary {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// Factor a child polytope's center seed using fast DAQP evaluation, falling back to `empty`.
fn quick_child_seed(qp: &SchurQpCore, theta: &[f64], ws: &mut ProbeWorkspace) -> PreFactoredLdlt {
    solve_daqp_active_at(qp, theta, ws)
        .and_then(|act| {
            if act.is_empty() {
                Some(PreFactoredLdlt::empty())
            } else {
                factor_u16_seed(qp, &act)
            }
        })
        .unwrap_or_else(PreFactoredLdlt::empty)
}

type SplitWithCenters = (
    SplitChoice,
    Option<(Vec<f64>, f64)>,
    Option<(Vec<f64>, f64)>,
);

#[inline]
fn box_cheb_radius(poly: &ParamPolytope) -> f64 {
    let mut r = f64::INFINITY;
    for j in 0..poly.p {
        let half = 0.5 * (poly.hi[j] - poly.lo[j]);
        if half < r {
            r = half;
        }
    }
    if r.is_finite() && r > 0.0 {
        r
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_balanced_split(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    pf: &PreFactoredLdlt,
    cfg: &HybridTreeConfig,
    poly: &ParamPolytope,
    theta_c: &[f64],
    parent_radius: f64,
    depth: u32,
    stagnant_streak: u8,
    hint: Option<(&[f64], &[f64], f64)>, // (witness_theta, split_normal, split_rhs)
    extra_hints: &[(Vec<f64>, f64)],
    online_ws: &mut OnlineWorkspace,
    ws: &mut CertWorkspace,
    probe_ws: &mut ProbeWorkspace,
) -> Option<SplitWithCenters> {
    let target_max_iters = cfg.target_max_iters;
    let max_depth = cfg.max_depth;
    let allow_oblique = cfg.allow_oblique_splits;
    fn try_plane<F: Fn(f64, f64) -> bool>(
        poly: &ParamPolytope,
        cand_n: Vec<f64>,
        cand_b: f64,
        allow_oblique: bool,
        ws: &mut CertWorkspace,
        radius_ok: F,
    ) -> Option<(SplitChoice, (Vec<f64>, f64), (Vec<f64>, f64))> {
        let mut n_inf = 0.0f64;
        let mut all_fin = cand_b.is_finite();
        for &v in &cand_n {
            if !v.is_finite() {
                all_fin = false;
                break;
            }
            n_inf = n_inf.max(v.abs());
        }
        if !(all_fin && n_inf > 0.0) {
            return None;
        }

        let axis_tol = 1e-12 * n_inf;
        let mut single_axis: Option<usize> = None;
        let mut multi_axis = false;
        for (j, &v) in cand_n.iter().enumerate() {
            if v.abs() > axis_tol {
                if single_axis.is_none() {
                    single_axis = Some(j);
                } else {
                    multi_axis = true;
                    break;
                }
            }
        }

        if !multi_axis {
            let ax = single_axis?;
            let thresh = cand_b / cand_n[ax];
            let (pl, pr) = poly.split_axis(ax, thresh)?;
            let ((cl, rl), (cr, rr)) = if poly.b_rhs.is_empty() {
                (
                    (pl.box_center(), box_cheb_radius(&pl)),
                    (pr.box_center(), box_cheb_radius(&pr)),
                )
            } else {
                let (Some(l_cr), Some(r_cr)) =
                    (find_polytope_center(&pl, ws), find_polytope_center(&pr, ws))
                else {
                    return None;
                };
                (l_cr, r_cr)
            };
            return if radius_ok(rl, rr) {
                Some((
                    SplitChoice::Axis {
                        axis: ax,
                        thresh,
                        left: pl,
                        right: pr,
                    },
                    (cl, rl),
                    (cr, rr),
                ))
            } else {
                None
            };
        }

        if !allow_oblique {
            return None;
        }
        let (pl, pr) = poly.split_oblique_outward(&cand_n, cand_b)?;
        let (Some((cl, rl)), Some((cr, rr))) =
            (find_polytope_center(&pl, ws), find_polytope_center(&pr, ws))
        else {
            return None;
        };
        if radius_ok(rl, rr) {
            Some((
                SplitChoice::Oblique {
                    normal: cand_n,
                    rhs: cand_b,
                    left: pl,
                    right: pr,
                },
                (cl, rl),
                (cr, rr),
            ))
        } else {
            None
        }
    }

    let p = poly.p;
    let is_last_split = depth.saturating_add(1) == max_depth;
    let near_leaf = depth.saturating_add(2) >= max_depth;
    let witness_opt =
        hint.and_then(|(w, _, _)| (w.len() == p && w.iter().all(|v| v.is_finite())).then_some(w));
    let dir_lp_ready = probe_ws.dir_lp.prepare(poly);

    // 1. Compute exact true axis projection ranges `(x_min, x_max)` and root-normalized relative
    //    spans `rel_span = span / (thmax[j] - thmin[j])` so every axis split is a scale-invariant
    //    50/50 bisection rather than a skewed loose-box sliver cut.
    let mut axis_ranges: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(p);
    let mut true_max_span = 0.0f64;
    let mut rel_max_span = 0.0f64;
    let mut rel_min_span = f64::INFINITY;
    let large_tree = cfg.max_leaves > 8_192 || p > 8;
    let use_true_proj =
        !poly.b_rhs.is_empty() && dir_lp_ready && p <= STACK_LP_MAX_D && (!large_tree || p <= 8);
    for j in 0..p {
        let (x_min, x_max) = if use_true_proj {
            probe_ws
                .dir_lp
                .axis_support_range(poly, j)
                .unwrap_or((poly.lo[j], poly.hi[j]))
        } else {
            (poly.lo[j], poly.hi[j])
        };
        let mag = x_min.abs().max(x_max.abs()).max(1e-30);
        let span = x_max - x_min;
        let mid = 0.5 * x_min + 0.5 * x_max;
        let root_sp = (qp.raw.thmax[j] - qp.raw.thmin[j]).abs().max(1e-12);
        let rel_sp = span / root_sp;
        if span.is_finite()
            && rel_sp.is_finite()
            && mid.is_finite()
            && span > 64.0 * f64::EPSILON * mag
        {
            if span > true_max_span {
                true_max_span = span;
            }
            if rel_sp > rel_max_span {
                rel_max_span = rel_sp;
            }
            if rel_sp < rel_min_span {
                rel_min_span = rel_sp;
            }
            let w_sep = if theta_c.len() >= p {
                witness_opt
                    .map(|w| (w[j] - theta_c[j]).abs() / root_sp)
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            axis_ranges.push((j, rel_sp, mid, w_sep, 0.5 * poly.lo[j] + 0.5 * poly.hi[j]));
        }
    }
    if !rel_min_span.is_finite() {
        rel_min_span = rel_max_span;
    }

    // For small dimensions (`p <= 6`), preserve the top `p` axis-aligned levels so the initial
    // orthant decomposition stays clean, parallel, and 1-compare/node before oblique refinement.
    let axis_first_d: u32 = if p <= 6 && max_depth >= (p as u32).saturating_add(4) {
        p as u32
    } else {
        0
    };
    let is_elongated =
        poly.b_rhs.len() >= p && parent_radius > 0.0 && true_max_span > 8.0 * (2.0 * parent_radius);
    let force_wide_axis = !is_last_split
        && rel_min_span > 0.0
        && rel_max_span > (if p > 8 { 8.0 } else { 4.5 }) * rel_min_span;
    let too_many_cuts = poly.b_rhs.len() >= p.saturating_add(3);
    let force_axis_now = depth < axis_first_d
        || force_wide_axis
        || (!is_last_split
            && !poly.b_rhs.is_empty()
            && (is_elongated || (too_many_cuts && stagnant_streak >= 3)));

    let (min_bal, min_r_frac, min_radius_ratio) = if is_last_split {
        (1e-4, 1e-4, 1e-4)
    } else if stagnant_streak >= 3 {
        (0.22, 0.18, 0.24)
    } else if near_leaf {
        (0.015, 0.015, 0.02)
    } else if p > 8 {
        (0.05, 0.04, 0.05)
    } else if depth >= axis_first_d {
        (0.02, 0.02, 0.025)
    } else {
        (0.12, 0.10, 0.12)
    };
    let min_r = (min_r_frac * parent_radius).max(1e-14 * parent_radius.max(1e-30));

    struct CandSplit {
        choice: SplitChoice,
        center_l: Vec<f64>,
        radius_l: f64,
        center_r: Vec<f64>,
        radius_r: f64,
        is_oblique: bool,
        bal: f64,
        sep: bool,
        span_ratio: f64,
    }
    let mut cands: Vec<CandSplit> = Vec::with_capacity(14);

    // 2. Gather deduplicated critical hyperplanes (hint + extra_hints + 0-LP switching planes
    //    from `pf` when `extra_hints` is short).
    if allow_oblique && !force_axis_now {
        struct RawCrit {
            u: Vec<f64>,
            ub: f64,
            sep: bool,
        }
        let mut raw_crits: Vec<RawCrit> = Vec::with_capacity(extra_hints.len() + 8);
        let push_raw_crit = |raw_crits: &mut Vec<RawCrit>, raw_a: &[f64], raw_b: f64| {
            if raw_a.len() != p || !raw_b.is_finite() {
                return;
            }
            let Some((u, ub)) = normalize_unit_plane(raw_a, raw_b) else {
                return;
            };
            for existing in raw_crits.iter() {
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(u[j], existing.u[j], dot);
                }
                if dot.abs() > 0.9999 {
                    let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
                    if (ub - sgn * existing.ub).abs() <= 1e-6 * (1.0 + ub.abs() + existing.ub.abs())
                    {
                        return;
                    }
                }
            }
            let sep = witness_opt.is_some_and(|w| {
                if theta_c.len() < p {
                    return false;
                }
                let mut dc = -ub;
                let mut dw = -ub;
                for j in 0..p {
                    dc = fmadd(u[j], theta_c[j], dc);
                    dw = fmadd(u[j], w[j], dw);
                }
                let sep_tol = 1e-12 * (1.0 + ub.abs());
                dc.is_finite()
                    && dw.is_finite()
                    && dc * dw < 0.0
                    && dc.abs() > sep_tol
                    && dw.abs() > sep_tol
            });
            raw_crits.push(RawCrit { u, ub, sep });
        };

        if let Some((_, sn, sr)) = hint {
            push_raw_crit(&mut raw_crits, sn, sr);
        }
        for (ha, hb) in extra_hints {
            push_raw_crit(&mut raw_crits, ha, *hb);
        }
        let max_raw_crits = if large_tree { 12 } else { 20 };
        if (!large_tree && (qp.raw.m <= 64 || near_leaf || raw_crits.len() < 4))
            || (large_tree && (raw_crits.len() < 4 || qp.raw.m <= 96))
        {
            let mut sw_hints = Vec::new();
            let _ = count_switching_and_hints(qp, pf, poly, None, Some(&mut sw_hints));
            if let Some(w) = witness_opt {
                let pf_w = quick_child_seed(qp, w, probe_ws);
                if pf_w.act != pf.act {
                    let _ = count_switching_and_hints(qp, &pf_w, poly, None, Some(&mut sw_hints));
                }
            }
            for (ha, hb) in sw_hints {
                push_raw_crit(&mut raw_crits, &ha, hb);
                if raw_crits.len() >= max_raw_crits {
                    break;
                }
            }
        }

        // For high-dim / large trees, 0-LP pre-rank `raw_crits` by box support balance so only the
        // best candidates incur `dir_lp` support LPs.
        if large_tree && raw_crits.len() > 10 {
            raw_crits.sort_by(|a, b| {
                let ba = box_plane_support_balance(poly, &a.u, a.ub).unwrap_or(0.0)
                    + if a.sep { 0.25 } else { 0.0 };
                let bb = box_plane_support_balance(poly, &b.u, b.ub).unwrap_or(0.0)
                    + if b.sep { 0.25 } else { 0.0 };
                bb.total_cmp(&ba)
            });
            raw_crits.truncate(10);
        }

        let mut crit_scored: Vec<(RawCrit, f64)> = Vec::with_capacity(raw_crits.len());
        if dir_lp_ready {
            for rc in raw_crits {
                if let Some(bal) = plane_support_balance(poly, &rc.u, rc.ub, &mut probe_ws.dir_lp) {
                    if bal >= min_bal {
                        crit_scored.push((rc, bal));
                    }
                }
            }
        }
        crit_scored.sort_by(|a, b| {
            let a_score = a.1 + if a.0.sep { 0.25 } else { 0.0 };
            let b_score = b.1 + if b.0.sep { 0.25 } else { 0.0 };
            b_score.total_cmp(&a_score)
        });

        let max_crit_cands = if large_tree {
            6
        } else if is_last_split {
            12
        } else {
            10
        };
        for (rc, bal) in crit_scored.into_iter().take(max_crit_cands) {
            let need_shrink = !is_last_split && stagnant_streak >= 3 && !rc.sep;
            let check_radius_ok = |rl: f64, rr: f64| -> bool {
                rl >= min_r
                    && rr >= min_r
                    && rl.min(rr) >= min_radius_ratio * rl.max(rr)
                    && (!need_shrink || parent_radius <= 0.0 || rl.max(rr) <= 0.85 * parent_radius)
            };
            if let Some((choice, (cl, rl), (cr, rr))) =
                try_plane(poly, rc.u, rc.ub, allow_oblique, ws, check_radius_ok)
            {
                let is_ob = matches!(choice, SplitChoice::Oblique { .. });
                cands.push(CandSplit {
                    choice,
                    center_l: cl,
                    radius_l: rl,
                    center_r: cr,
                    radius_r: rr,
                    is_oblique: is_ob,
                    bal,
                    sep: rc.sep,
                    span_ratio: 1.0,
                });
            }
        }

        // Optional witness bisector when not already cut-heavy.
        if dir_lp_ready && theta_c.len() >= p && poly.b_rhs.len() < p {
            if let Some(witness) = witness_opt {
                let mut diff = vec![0.0f64; p];
                let mut n2 = 0.0f64;
                for j in 0..p {
                    let dj = witness[j] - theta_c[j];
                    diff[j] = dj;
                    n2 = fmadd(dj, dj, n2);
                }
                if n2 > 1e-22 && n2.is_finite() {
                    let inv = 1.0 / n2.sqrt();
                    let mut rhs = 0.0f64;
                    for j in 0..p {
                        diff[j] *= inv;
                        rhs = fmadd(diff[j], 0.5 * theta_c[j] + 0.5 * witness[j], rhs);
                    }
                    if rhs.is_finite() {
                        if let Some(bal) =
                            plane_support_balance(poly, &diff, rhs, &mut probe_ws.dir_lp)
                        {
                            if bal >= 0.30 {
                                let bisector_min_r =
                                    (0.25 * parent_radius).max(1e-14 * parent_radius.max(1e-30));
                                let bisector_ok = |rl: f64, rr: f64| -> bool {
                                    rl >= bisector_min_r
                                        && rr >= bisector_min_r
                                        && rl.min(rr) >= 0.35 * rl.max(rr)
                                        && (is_last_split
                                            || parent_radius <= 0.0
                                            || rl.max(rr) <= 0.85 * parent_radius)
                                };
                                if let Some((choice, (cl, rl), (cr, rr))) =
                                    try_plane(poly, diff, rhs, allow_oblique, ws, bisector_ok)
                                {
                                    let is_ob = matches!(choice, SplitChoice::Oblique { .. });
                                    cands.push(CandSplit {
                                        choice,
                                        center_l: cl,
                                        radius_l: rl,
                                        center_r: cr,
                                        radius_r: rr,
                                        is_oblique: is_ob,
                                        bal,
                                        sep: true,
                                        span_ratio: 1.0,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Add top true-midpoint axis splits ranked by root-normalized relative span (prioritizing
    //    witness separation within `0.85 * rel_max_span`).
    let near_wide_thresh = 0.85 * rel_max_span;
    axis_ranges.sort_by(|a, b| {
        let a_wide = a.1 >= near_wide_thresh;
        let b_wide = b.1 >= near_wide_thresh;
        b_wide
            .cmp(&a_wide)
            .then_with(|| {
                if a_wide && b_wide {
                    b.3.total_cmp(&a.3).then_with(|| b.1.total_cmp(&a.1))
                } else {
                    b.1.total_cmp(&a.1).then_with(|| b.3.total_cmp(&a.3))
                }
            })
            .then_with(|| a.0.cmp(&b.0))
    });

    let try_axis_thresh = |ax: usize,
                           thresh: f64,
                           ws: &mut CertWorkspace|
     -> Option<(SplitChoice, (Vec<f64>, f64), (Vec<f64>, f64))> {
        let (pl, pr) = poly.split_axis(ax, thresh)?;
        if poly.b_rhs.is_empty() {
            let cl = pl.box_center();
            let rl = box_cheb_radius(&pl);
            let cr = pr.box_center();
            let rr = box_cheb_radius(&pr);
            Some((
                SplitChoice::Axis {
                    axis: ax,
                    thresh,
                    left: pl,
                    right: pr,
                },
                (cl, rl),
                (cr, rr),
            ))
        } else {
            let (Some(l_cr), Some(r_cr)) =
                (find_polytope_center(&pl, ws), find_polytope_center(&pr, ws))
            else {
                return None;
            };
            Some((
                SplitChoice::Axis {
                    axis: ax,
                    thresh,
                    left: pl,
                    right: pr,
                },
                l_cr,
                r_cr,
            ))
        }
    };

    let restrict_wide =
        force_wide_axis || (!is_last_split && !poly.b_rhs.is_empty() && is_elongated);
    let max_axis_cands = if depth < axis_first_d {
        1
    } else if large_tree {
        p.min(2)
    } else if p <= 8 {
        p
    } else {
        4
    };
    let allow_quartiles = near_leaf && p <= 6 && cfg.max_leaves <= 8_192;
    for &(ax, rel_sp, true_mid, _w_sep, box_mid) in axis_ranges.iter().take(max_axis_cands) {
        if restrict_wide && rel_max_span > 0.0 && rel_sp < 0.65 * rel_max_span && !cands.is_empty()
        {
            continue;
        }
        let span_ratio = if rel_max_span > 0.0 {
            (rel_sp / rel_max_span).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let chosen = try_axis_thresh(ax, true_mid, ws).or_else(|| {
            if (box_mid - true_mid).abs() > 1e-15 {
                try_axis_thresh(ax, box_mid, ws)
            } else {
                None
            }
        });
        if let Some((choice, (cl, rl), (cr, rr))) = chosen {
            let sep = witness_opt.is_some_and(|w| {
                theta_c.len() >= p && (theta_c[ax] - true_mid) * (w[ax] - true_mid) < 0.0
            });
            cands.push(CandSplit {
                choice,
                center_l: cl,
                radius_l: rl,
                center_r: cr,
                radius_r: rr,
                is_oblique: false,
                bal: 0.5,
                sep,
                span_ratio,
            });
        }
        if allow_quartiles {
            let root_sp = (qp.raw.thmax[ax] - qp.raw.thmin[ax]).abs().max(1e-12);
            let true_half = 0.5 * rel_sp * root_sp;
            for &q_off in &[-0.5 * true_half, 0.5 * true_half] {
                let q_th = true_mid + q_off;
                if let Some((choice, (cl, rl), (cr, rr))) = try_axis_thresh(ax, q_th, ws) {
                    let sep = witness_opt.is_some_and(|w| {
                        theta_c.len() >= p && (theta_c[ax] - q_th) * (w[ax] - q_th) < 0.0
                    });
                    cands.push(CandSplit {
                        choice,
                        center_l: cl,
                        radius_l: rl,
                        center_r: cr,
                        radius_r: rr,
                        is_oblique: false,
                        bal: 0.25,
                        sep,
                        span_ratio,
                    });
                }
            }
        }
    }

    let take_cand = |mut v: Vec<CandSplit>, idx: usize| -> SplitWithCenters {
        let c = v.swap_remove(idx);
        (
            c.choice,
            Some((c.center_l, c.radius_l)),
            Some((c.center_r, c.radius_r)),
        )
    };

    if cands.is_empty() {
        // Guaranteed fallback across remaining axes if every prioritized candidate failed.
        for &(ax, _span, true_mid, _, box_mid) in axis_ranges.iter().skip(max_axis_cands) {
            if let Some((choice, l_cr, r_cr)) =
                try_axis_thresh(ax, true_mid, ws).or_else(|| try_axis_thresh(ax, box_mid, ws))
            {
                return Some((choice, Some(l_cr), Some(r_cr)));
            }
        }
        return None;
    }
    if cands.len() == 1 {
        return Some(take_cand(cands, 0));
    }
    if p > 8 {
        // 0-LP switching-count scoring for `p > 8` (`~2 us/cand`, zero extra LPs) so true
        // switching-reducing critical hyperplanes cleanly beat blind axis midpoints.
        let (parent_sw, _) = count_switching_and_hints(qp, pf, poly, None, None);
        let mut best_idx = 0usize;
        let mut best_key: Option<(u8, usize, usize, u8, f64)> = None;
        for (idx, cand) in cands.iter().enumerate() {
            let (pl, pr) = match &cand.choice {
                SplitChoice::Axis { left, right, .. }
                | SplitChoice::Oblique { left, right, .. } => (left, right),
            };
            let pf_l = quick_child_seed(qp, &cand.center_l, probe_ws);
            let pf_r = quick_child_seed(qp, &cand.center_r, probe_ws);
            let (sw_l, v_l) = count_switching_and_hints(qp, &pf_l, pl, None, None);
            let (sw_r, v_r) = count_switching_and_hints(qp, &pf_r, pr, None, None);
            let raw_max_sw = sw_l.max(sw_r);
            let reduces_sw = raw_max_sw < parent_sw;
            let sep_bonus = usize::from(cand.sep && (reduces_sw || cand.bal >= 0.22));
            let key = (
                u8::from(!reduces_sw),
                raw_max_sw.saturating_sub(sep_bonus),
                sw_l + sw_r,
                u8::from(!cand.sep),
                (v_l + v_r) - 0.1 * cand.bal,
            );
            let better = match best_key {
                None => true,
                Some(bk) => (key.0, key.1, key.2, key.3)
                    .cmp(&(bk.0, bk.1, bk.2, bk.3))
                    .then_with(|| key.4.total_cmp(&bk.4))
                    .is_lt(),
            };
            if better {
                best_key = Some(key);
                best_idx = idx;
            }
        }
        return Some(take_cand(cands, best_idx));
    }

    // 4. Unified anti-comb complexity scoring across all candidates:
    //    First pass uses 0-LP box switching counts across every candidate, then refines ONLY the
    //    top 4 finalists with exact `dir_lp` switching counts when `use_exact_sw_lp` is enabled.
    let aspect_skewed = rel_min_span > 0.0 && rel_max_span > 2.2 * rel_min_span;
    let use_exact_sw_lp = p <= 6 && qp.raw.m <= 32 && cfg.max_leaves <= 8_192;
    let (parent_sw, _) = count_switching_and_hints(qp, pf, poly, None, None);
    let run_probe_all = !large_tree && qp.raw.m <= 96;
    struct ScoredEntry {
        idx: usize,
        pf_l: PreFactoredLdlt,
        pf_r: PreFactoredLdlt,
        probe_fails: u8,
        tier: u8,
        max_it: u32,
        max_sw: usize,
        sum_sw: usize,
        is_oblique: u8,
        viol_sum: f64,
    }
    let mut scored: Vec<ScoredEntry> = Vec::with_capacity(cands.len());
    for (idx, cand) in cands.iter().enumerate() {
        let (pl, pr) = match &cand.choice {
            SplitChoice::Axis { left, right, .. } | SplitChoice::Oblique { left, right, .. } => {
                (left, right)
            }
        };
        let pf_l = quick_child_seed(qp, &cand.center_l, probe_ws);
        let pf_r = quick_child_seed(qp, &cand.center_r, probe_ws);
        let (sw_l, v_l) = count_switching_and_hints(qp, &pf_l, pl, None, None);
        let (sw_r, v_r) = count_switching_and_hints(qp, &pf_r, pr, None, None);
        let (probe_fails, max_it) = if run_probe_all {
            let (mut fl, mut itl) =
                probe_max_iters_fast(qp, &pf_l, pl, &cand.center_l, target_max_iters, probe_ws);
            let (mut fr, mut itr) =
                probe_max_iters_fast(qp, &pf_r, pr, &cand.center_r, target_max_iters, probe_ws);
            if near_leaf {
                if let Some(w) = witness_opt {
                    if !fl && contains_point_eft(pl, w) {
                        match eval_point_iters(
                            qp,
                            &pf_l,
                            w,
                            target_max_iters.saturating_add(4),
                            probe_ws,
                        ) {
                            Some(it) => {
                                itl = itl.max(it);
                                if it > target_max_iters {
                                    fl = true;
                                }
                            }
                            None => {
                                fl = true;
                                itl = target_max_iters.saturating_add(5);
                            }
                        }
                    }
                    if !fr && contains_point_eft(pr, w) {
                        match eval_point_iters(
                            qp,
                            &pf_r,
                            w,
                            target_max_iters.saturating_add(4),
                            probe_ws,
                        ) {
                            Some(it) => {
                                itr = itr.max(it);
                                if it > target_max_iters {
                                    fr = true;
                                }
                            }
                            None => {
                                fr = true;
                                itr = target_max_iters.saturating_add(5);
                            }
                        }
                    }
                }
            }
            (u8::from(fl) + u8::from(fr), itl.max(itr))
        } else {
            (0, 0)
        };
        let tier = if !near_leaf {
            u8::from(probe_fails > 0)
        } else {
            probe_fails
        };

        let raw_max_sw = sw_l.max(sw_r);
        let reduces_sw = raw_max_sw < parent_sw;
        let mut skew_pen = 0usize;
        if !near_leaf {
            if cand.is_oblique {
                if !reduces_sw && (cand.bal < 0.24 || aspect_skewed) {
                    skew_pen = 2;
                } else if reduces_sw && cand.bal < 0.06 {
                    skew_pen = 1;
                }
            } else if !cand.is_oblique && cand.span_ratio < 0.45 {
                skew_pen = 3;
            } else if !cand.is_oblique && cand.span_ratio < 0.65 {
                skew_pen = 2;
            }
        }
        let sep_bonus = usize::from(
            cand.sep && (!cand.is_oblique || near_leaf || reduces_sw || cand.bal >= 0.24),
        );
        let max_sw = raw_max_sw
            .saturating_add(skew_pen)
            .saturating_sub(sep_bonus);
        let sum_sw = sw_l + sw_r + skew_pen;
        scored.push(ScoredEntry {
            idx,
            pf_l,
            pf_r,
            probe_fails,
            tier,
            max_it: if probe_fails == 0 {
                max_it
            } else {
                target_max_iters.saturating_add(1)
            },
            max_sw,
            sum_sw,
            is_oblique: u8::from(cand.is_oblique),
            viol_sum: v_l + v_r,
        });
    }

    scored.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| a.max_sw.cmp(&b.max_sw))
            .then_with(|| a.sum_sw.cmp(&b.sum_sw))
            .then_with(|| a.max_it.cmp(&b.max_it))
            .then_with(|| a.viol_sum.total_cmp(&b.viol_sum))
    });

    if use_exact_sw_lp {
        // Refine top-10 diverse finalists (up to 5 oblique + 5 axis) with exact `dir_lp`
        // switching counts so strong oblique cuts are never dropped by 0-LP misranking.
        let mut ref_idxs: Vec<usize> = Vec::with_capacity(10);
        let (mut na, mut no) = (0usize, 0usize);
        for (si, e) in scored.iter().enumerate() {
            if e.is_oblique == 0 && na < 5 {
                na += 1;
                ref_idxs.push(si);
            } else if e.is_oblique != 0 && no < 5 {
                no += 1;
                ref_idxs.push(si);
            }
            if ref_idxs.len() >= 10 {
                break;
            }
        }
        for si in 0..scored.len() {
            if ref_idxs.len() >= 10 {
                break;
            }
            if !ref_idxs.contains(&si) {
                ref_idxs.push(si);
            }
        }
        let (parent_sw_ex, _) =
            count_switching_and_hints(qp, pf, poly, Some(&mut probe_ws.dir_lp), None);
        for &si in &ref_idxs {
            let entry = &mut scored[si];
            let cand = &cands[entry.idx];
            let (pl, pr) = match &cand.choice {
                SplitChoice::Axis { left, right, .. }
                | SplitChoice::Oblique { left, right, .. } => (left, right),
            };
            let (sw_l, v_l) =
                count_switching_and_hints(qp, &entry.pf_l, pl, Some(&mut probe_ws.dir_lp), None);
            let (sw_r, v_r) =
                count_switching_and_hints(qp, &entry.pf_r, pr, Some(&mut probe_ws.dir_lp), None);
            let raw_max_sw = sw_l.max(sw_r);
            let reduces_sw = raw_max_sw < parent_sw_ex;
            let mut skew_pen = 0usize;
            if !near_leaf {
                if cand.is_oblique {
                    if !reduces_sw && (cand.bal < 0.24 || aspect_skewed) {
                        skew_pen = 2;
                    } else if reduces_sw && cand.bal < 0.06 {
                        skew_pen = 1;
                    }
                } else if cand.span_ratio < 0.45 {
                    skew_pen = 3;
                } else if cand.span_ratio < 0.65 {
                    skew_pen = 2;
                }
            }
            let sep_bonus = usize::from(
                cand.sep && (!cand.is_oblique || near_leaf || reduces_sw || cand.bal >= 0.24),
            );
            entry.max_sw = raw_max_sw
                .saturating_add(skew_pen)
                .saturating_sub(sep_bonus);
            entry.sum_sw = sw_l + sw_r + skew_pen;
            entry.viol_sum = v_l + v_r;
        }
        scored.sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| a.max_sw.cmp(&b.max_sw))
                .then_with(|| a.sum_sw.cmp(&b.sum_sw))
                .then_with(|| a.max_it.cmp(&b.max_it))
                .then_with(|| a.viol_sum.total_cmp(&b.viol_sum))
        });
    }

    if !run_probe_all && !large_tree {
        for entry in scored.iter_mut().take(4) {
            let cand = &cands[entry.idx];
            let (pl, pr) = match &cand.choice {
                SplitChoice::Axis { left, right, .. }
                | SplitChoice::Oblique { left, right, .. } => (left, right),
            };
            let (fl, itl) = probe_max_iters_fast(
                qp,
                &entry.pf_l,
                pl,
                &cand.center_l,
                target_max_iters,
                probe_ws,
            );
            let (fr, itr) = probe_max_iters_fast(
                qp,
                &entry.pf_r,
                pr,
                &cand.center_r,
                target_max_iters,
                probe_ws,
            );
            entry.probe_fails = u8::from(fl) + u8::from(fr);
            entry.tier = if !near_leaf {
                u8::from(entry.probe_fails > 0)
            } else {
                entry.probe_fails
            };
            entry.max_it = if entry.probe_fails == 0 {
                itl.max(itr)
            } else {
                target_max_iters.saturating_add(1)
            };
        }
        let n_top = scored.len().min(4);
        scored[..n_top].sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| a.max_sw.cmp(&b.max_sw))
                .then_with(|| a.sum_sw.cmp(&b.sum_sw))
                .then_with(|| a.max_it.cmp(&b.max_it))
                .then_with(|| a.viol_sum.total_cmp(&b.viol_sum))
        });
    }

    // 5. Fast 1-ply lookahead at the final split level (`depth + 1 == max_depth`): pick a diverse
    //    mix (up to 6 axis + 6 oblique) and verify with fast center-seed certification first; if
    //    none certifies both halves immediately, run full `seal_leaf_with_probe_gate` on top 6 so
    //    `k=5,6` superset CEGIS can certify both children in one shot.
    let max_la = if p <= 8 && cfg.max_leaves <= 8_192 {
        12
    } else if p <= 8 {
        2
    } else {
        0
    };
    if is_last_split && max_la > 0 {
        let half_la = (max_la / 2).max(1);
        let mut la_entries: Vec<usize> = Vec::with_capacity(max_la);
        let (mut na, mut no) = (0usize, 0usize);
        for (si, entry) in scored.iter().enumerate() {
            if entry.probe_fails >= 2 {
                continue;
            }
            if entry.is_oblique == 0 && na < half_la {
                na += 1;
                la_entries.push(si);
            } else if entry.is_oblique != 0 && no < half_la {
                no += 1;
                la_entries.push(si);
            }
            if na >= half_la && no >= half_la {
                break;
            }
        }
        for (si, entry) in scored.iter().enumerate() {
            if la_entries.len() >= max_la || entry.probe_fails >= 2 {
                break;
            }
            if !la_entries.contains(&si) {
                la_entries.push(si);
            }
        }

        let la_states = cfg.max_cert_states_per_leaf.clamp(128, 512);
        let mut best_la_idx: Option<usize> = None;
        let mut best_la_cert = 0u8;
        for &si in &la_entries {
            let entry = &scored[si];
            let cand = &cands[entry.idx];
            let (pl, pr) = match &cand.choice {
                SplitChoice::Axis { left, right, .. }
                | SplitChoice::Oblique { left, right, .. } => (left, right),
            };
            let c_l = matches!(
                certify_leaf_polytope(qp, &entry.pf_l, pl, target_max_iters, la_states, ws),
                CertOutcome::Certified { .. }
            );
            let c_r = matches!(
                certify_leaf_polytope(qp, &entry.pf_r, pr, target_max_iters, la_states, ws),
                CertOutcome::Certified { .. }
            );
            let n_cert = u8::from(c_l) + u8::from(c_r);
            if n_cert == 2 {
                return Some(take_cand(cands, entry.idx));
            }
            if n_cert > best_la_cert {
                best_la_cert = n_cert;
                best_la_idx = Some(entry.idx);
            }
        }
        let _ = (solver, online_ws);
        if let Some(idx) = best_la_idx {
            return Some(take_cand(cands, idx));
        }
    }

    let best_idx = scored[0].idx;
    Some(take_cand(cands, best_idx))
}

/// Reusable zero-allocation scratch buffers for the fast online counterexample pre-probe and
/// `d = p` support-projection direction LPs.
struct ProbeWorkspace {
    pt: Vec<f64>,
    ru: Vec<f64>,
    slacks: Vec<f64>,
    ldlt: Box<StackLdltState>,
    z: Vec<f64>,
    lam_act: [f64; CERT_MAX_K],
    act_out: Vec<u16>,
    cut_slacks: Vec<f64>,
    dir_buf: Vec<f64>,
    dir_lp: DirLpScratch,
    last_probe_iters: u32,
}

impl ProbeWorkspace {
    fn new(qp: &SchurQpCore) -> Self {
        let m_pad = qp.m_pad.max(qp.raw.m);
        Self {
            pt: vec![0.0; qp.raw.p],
            ru: vec![0.0; m_pad],
            slacks: vec![0.0; m_pad],
            ldlt: Box::new(StackLdltState::new()),
            z: vec![0.0; qp.raw.n],
            lam_act: [0.0; CERT_MAX_K],
            act_out: Vec::with_capacity(CERT_MAX_K),
            cut_slacks: Vec::new(),
            dir_buf: vec![0.0; qp.raw.p],
            dir_lp: DirLpScratch::new(),
            last_probe_iters: 0,
        }
    }
}

/// Construct a strictly smaller core active-set seed `pf_core` when `pf` (`k > 0`) triggers
/// Phase-0 combinatorial blowup (`BudgetExceeded` / `StatesExceeded` / pre-probe violation):
/// 1. Screens every feasible probe point uniformly (`O(k^2)` `pf.solve_neg_ru`, dropping any
///    constraint with `lam_r < 0` or absent from a feasible witness's active set): feasible
///    `witness_opt` (never clearing on an infeasible witness), all `2p` axial rays, and up to
///    `min(2 * p, 8)` deterministic diagonal rays (never stopping early after 1 dropped row).
/// 2. At worst falls back cleanly to `PreFactoredLdlt::empty()` so `pf_core.act.len() < pf.act.len()`.
#[allow(clippy::too_many_arguments)]
fn build_core_intersection_seed(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    pf: &PreFactoredLdlt,
    poly: &ParamPolytope,
    theta_c: &[f64],
    witness_opt: Option<&[f64]>,
    online_ws: &mut OnlineWorkspace,
    probe_ws: &mut ProbeWorkspace,
) -> Option<PreFactoredLdlt> {
    fn screen_neg_lam(
        qp: &SchurQpCore,
        pf: &PreFactoredLdlt,
        pt: &[f64],
        ru: &mut [f64],
        lam: &mut [f64; CERT_MAX_K],
        keep: &mut [bool],
    ) {
        let m = qp.raw.m;
        let k0 = pf.act.len();
        eval_ru_into(qp, pt, ru);
        if pf.solve_neg_ru(&ru[..m], lam) {
            for r in 0..k0 {
                if !lam[r].is_finite() || lam[r] < 0.0 {
                    keep[r] = false;
                }
            }
        }
    }

    let k0 = pf.act.len();
    if k0 == 0 {
        return None;
    }
    let p = poly.p;
    let mut keep = vec![true; k0];

    // 1. Feasible witness screening (fast stack DAQP first, OnlineSolver fallback).
    if let Some(w) = witness_opt {
        if w.len() == p && w.iter().all(|v| v.is_finite()) {
            if let Some(wact) = solve_daqp_active_at(qp, w, probe_ws) {
                for (r, &c) in pf.act.iter().enumerate() {
                    if !wact.contains(&c) {
                        keep[r] = false;
                    }
                }
                screen_neg_lam(
                    qp,
                    pf,
                    w,
                    &mut probe_ws.ru,
                    &mut probe_ws.lam_act,
                    &mut keep,
                );
            } else {
                let wsol = solver.solve_at_into(w, online_ws);
                if wsol.status == OnlineStatus::Optimal {
                    for (r, &c) in pf.act.iter().enumerate() {
                        if !wsol.active_set.contains(&(c as usize)) {
                            keep[r] = false;
                        }
                    }
                    screen_neg_lam(
                        qp,
                        pf,
                        w,
                        &mut probe_ws.ru,
                        &mut probe_ws.lam_act,
                        &mut keep,
                    );
                }
            }
        }
    }

    // 2. Unconditionally screen `lam_r < 0` across all `2p` axial and up to `8` diagonal rays.
    if keep.iter().any(|&b| b) && theta_c.len() >= p && contains_point_eft(poly, theta_c) {
        let n_cuts = poly.b_rhs.len();
        probe_ws.cut_slacks.clear();
        probe_ws.cut_slacks.reserve(n_cuts);
        let mut slacks_ok = true;
        for i in 0..n_cuts {
            let row = &poly.a_rows[i * p..(i + 1) * p];
            let sl = eft_affine_sub(poly.b_rhs[i], row, &theta_c[..p]);
            if !sl.is_finite() || sl < 0.0 {
                slacks_ok = false;
                break;
            }
            probe_ws.cut_slacks.push(sl);
        }

        if slacks_ok {
            // Axial boundary probes `+-e_ax`.
            'axial: for ax in 0..p {
                for &dir in &[1.0f64, -1.0f64] {
                    if !keep.iter().any(|&b| b) {
                        break 'axial;
                    }
                    let mut t_max = if dir > 0.0 {
                        (poly.hi[ax] - theta_c[ax]).max(0.0)
                    } else {
                        (theta_c[ax] - poly.lo[ax]).max(0.0)
                    };
                    if !(t_max.is_finite() && t_max > 0.0) {
                        continue;
                    }
                    for (i, &sl) in probe_ws.cut_slacks.iter().enumerate() {
                        let alpha = dir * poly.a_rows[i * p + ax];
                        if alpha > 0.0 {
                            let bound = sl / alpha;
                            if bound.is_finite() && bound < t_max {
                                t_max = bound.max(0.0);
                            }
                        }
                    }
                    if t_max <= 1e-12 {
                        continue;
                    }
                    probe_ws.pt[..p].copy_from_slice(&theta_c[..p]);
                    let mut valid = false;
                    for &frac in &[0.999f64, 0.95, 0.5] {
                        probe_ws.pt[ax] =
                            (theta_c[ax] + dir * frac * t_max).clamp(poly.lo[ax], poly.hi[ax]);
                        if contains_point_eft(poly, &probe_ws.pt[..p]) {
                            valid = true;
                            break;
                        }
                    }
                    if valid {
                        screen_neg_lam(
                            qp,
                            pf,
                            &probe_ws.pt[..p],
                            &mut probe_ws.ru,
                            &mut probe_ws.lam_act,
                            &mut keep,
                        );
                    }
                }
            }

            // Up to `min(2 * p, 8)` deterministic diagonal boundary probes when `p >= 2`.
            if p >= 2 && keep.iter().any(|&b| b) {
                let n_diag = (2 * p).min(8);
                let mut rng_state =
                    0xC04E_5EED_2026_1221u64 ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                for ray_idx in 0..n_diag {
                    if !keep.iter().any(|&b| b) {
                        break;
                    }
                    match ray_idx {
                        0 => probe_ws.dir_buf[..p].fill(1.0),
                        1 => probe_ws.dir_buf[..p].fill(-1.0),
                        2 => {
                            for j in 0..p {
                                probe_ws.dir_buf[j] = if (j & 1) == 0 { 1.0 } else { -1.0 };
                            }
                        }
                        3 => {
                            for j in 0..p {
                                probe_ws.dir_buf[j] = if (j & 1) == 0 { -1.0 } else { 1.0 };
                            }
                        }
                        r if (r & 1) == 0 => {
                            for j in 0..p {
                                let bits = splitmix64_next(&mut rng_state);
                                probe_ws.dir_buf[j] = if (bits & 1) == 0 { 1.0 } else { -1.0 };
                            }
                        }
                        _ => {
                            for j in 0..p {
                                probe_ws.dir_buf[j] = -probe_ws.dir_buf[j];
                            }
                        }
                    }

                    let mut t_max = f64::INFINITY;
                    for j in 0..p {
                        let dj = probe_ws.dir_buf[j];
                        let bound = if dj > 0.0 {
                            (poly.hi[j] - theta_c[j]).max(0.0) / dj
                        } else {
                            (theta_c[j] - poly.lo[j]).max(0.0) / (-dj)
                        };
                        if bound.is_finite() && bound < t_max {
                            t_max = bound;
                        }
                    }
                    for (i, &sl) in probe_ws.cut_slacks.iter().enumerate() {
                        let row = &poly.a_rows[i * p..(i + 1) * p];
                        let mut alpha = 0.0f64;
                        for j in 0..p {
                            alpha = fmadd(row[j], probe_ws.dir_buf[j], alpha);
                        }
                        if alpha > 0.0 {
                            let bound = sl / alpha;
                            if bound.is_finite() && bound < t_max {
                                t_max = bound.max(0.0);
                            }
                        }
                    }
                    if !(t_max.is_finite() && t_max > 1e-12) {
                        continue;
                    }
                    let mut valid = false;
                    for &frac in &[0.999f64, 0.95, 0.5] {
                        let step = frac * t_max;
                        for j in 0..p {
                            probe_ws.pt[j] = fmadd(probe_ws.dir_buf[j], step, theta_c[j])
                                .clamp(poly.lo[j], poly.hi[j]);
                        }
                        if contains_point_eft(poly, &probe_ws.pt[..p]) {
                            valid = true;
                            break;
                        }
                    }
                    if valid {
                        screen_neg_lam(
                            qp,
                            pf,
                            &probe_ws.pt[..p],
                            &mut probe_ws.ru,
                            &mut probe_ws.lam_act,
                            &mut keep,
                        );
                    }
                }
            }
        }
    }

    let mut core_act: Vec<u16> = pf
        .act
        .iter()
        .enumerate()
        .filter_map(|(r, &c)| keep[r].then_some(c))
        .collect();

    // 3. Worst-case fallback: always shrink strictly below `k0`.
    if core_act.len() == k0 {
        core_act.clear();
    }

    if core_act.is_empty() {
        Some(PreFactoredLdlt::empty())
    } else {
        Some(
            PreFactoredLdlt::factor_from_schur(qp, &core_act)
                .filter(|f| f.cond_ratio_lb >= 1e-10)
                .unwrap_or_else(PreFactoredLdlt::empty),
        )
    }
}

/// Exact 106-bit containment check `pt in poly` (`lo <= pt <= hi` and `b_i - a_i^T pt >= 0`).
#[inline]
fn contains_point_eft(poly: &ParamPolytope, pt: &[f64]) -> bool {
    let p = poly.p;
    if pt.len() < p {
        return false;
    }
    for j in 0..p {
        let v = pt[j];
        if !v.is_finite() || v < poly.lo[j] || v > poly.hi[j] {
            return false;
        }
    }
    for (i, &bi) in poly.b_rhs.iter().enumerate() {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let sl = eft_affine_sub(bi, row, &pt[..p]);
        if !sl.is_finite() || sl < 0.0 {
            return false;
        }
    }
    true
}

/// Deterministic SplitMix64 PRNG for repeatable diagonal/corner probe ray generation.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Extract the exact L2-normalized critical hyperplane `(normal, rhs)` for the first active-set
/// violation triggered from `pf` at `witness` (`ru_w = ru(witness)`) in `O(k^2 + k*p)` (0 LP).
fn extract_witness_critical_hyperplane(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    ru_w: &[f64],
) -> Option<(Vec<f64>, f64)> {
    let m = qp.raw.m;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;

    let mut st = StackLdltState::new();
    st.load_prefactored(pf);
    let k = st.k;
    let mut lam_w = [0.0f64; CERT_MAX_K];
    if !st.solve_neg_ru(ru_w, &mut lam_w) {
        return None;
    }

    let mut raw_a = vec![0.0f64; p];
    let raw_b: f64;

    // 1. Phase 0 trigger: most-negative scaled active multiplier `lam_r(witness) * p0_scale < 0.0`.
    let mut drop_pos: Option<usize> = None;
    let mut min_lam_sc = 0.0f64;
    for r in 0..k {
        let v = lam_w[r];
        if !v.is_finite() {
            return None;
        }
        let sc = v * qp.daqp_p0_scale[st.act[r] as usize];
        if !sc.is_finite() {
            return None;
        }
        if sc < 0.0 {
            let better = match drop_pos {
                None => true,
                Some(prev) => sc < min_lam_sc || (sc == min_lam_sc && st.act[r] < st.act[prev]),
            };
            if better {
                min_lam_sc = sc;
                drop_pos = Some(r);
            }
        }
    }

    if let Some(r_drop) = drop_pos {
        // Solve `L D L^T v = e_{r_drop}` so `lam_{r_drop}(theta) = -v^T ru_W(theta)`.
        let mut e_r = [0.0f64; CERT_MAX_K];
        let mut v_vec = [0.0f64; CERT_MAX_K];
        e_r[r_drop] = 1.0;
        if !st.solve_rhs(&e_r[..k], &mut v_vec[..k]) {
            return None;
        }
        let mut c0 = 0.0f64;
        for i in 0..k {
            let ai = st.act[i] as usize;
            let vi = -v_vec[i];
            c0 = fmadd(vi, qp.ru0[ai], c0);
            for d in 0..p {
                raw_a[d] = fmadd(vi, qp.ru_t[d * m_pad + ai], raw_a[d]);
            }
        }
        let ar_drop = st.act[r_drop] as usize;
        let m_rr = qp.m_mat[ar_drop * m_pad + ar_drop].max(1e-6);
        let lam_db = (0.5 * CERT_ZERO_TOL / m_rr).clamp(2e-13, 1e-11);
        raw_b = -c0 + lam_db;
    } else {
        // 2. Phase 1A trigger: most-violated scaled inactive inequality `s_j * p1_scale < -CERT_ZERO_TOL`.
        let mut worst_j: Option<u16> = None;
        let mut min_s_sc = -CERT_ZERO_TOL;
        for j in 0..m {
            if qp.is_eq[j] {
                continue;
            }
            let j_u16 = j as u16;
            if st.contains(j_u16) {
                continue;
            }
            let mut s = ru_w[j];
            for r in 0..k {
                let ar = st.act[r] as usize;
                s = fmadd(qp.m_mat[ar * m_pad + j], lam_w[r], s);
            }
            if !s.is_finite() {
                return None;
            }
            let s_sc = s * qp.daqp_p1_scale[j];
            if !s_sc.is_finite() {
                return None;
            }
            if s_sc < min_s_sc {
                min_s_sc = s_sc;
                worst_j = Some(j_u16);
            }
        }
        let j_star = worst_j?;
        let j_idx = j_star as usize;
        let mut p_dir = [0.0f64; CERT_MAX_K];
        let mut y_buf = [0.0f64; CERT_MAX_K];
        st.solve_add_direction(qp, j_star, &mut p_dir, &mut y_buf)?;

        // Exact affine slack `s_{j*}(theta) = ru_{j*}(theta) + p_dir^T ru_W(theta)`.
        let mut s_c0 = qp.ru0[j_idx];
        for d in 0..p {
            raw_a[d] = qp.ru_t[d * m_pad + j_idx];
        }
        for r in 0..k {
            let ar = st.act[r] as usize;
            let pr = p_dir[r];
            s_c0 = fmadd(pr, qp.ru0[ar], s_c0);
            for d in 0..p {
                raw_a[d] = fmadd(pr, qp.ru_t[d * m_pad + ar], raw_a[d]);
            }
        }
        raw_b = -s_c0 - 0.5 * CERT_ZERO_TOL;
    }

    let mut n2 = 0.0f64;
    for &v in &raw_a {
        if !v.is_finite() {
            return None;
        }
        n2 = fmadd(v, v, n2);
    }
    if !(n2 > 1e-24 && n2.is_finite() && raw_b.is_finite()) {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    let nb = raw_b * inv;
    if !nb.is_finite() {
        return None;
    }
    for v in &mut raw_a {
        *v *= inv;
        if !v.is_finite() {
            return None;
        }
    }
    Some((raw_a, nb))
}

/// Test a single verified interior/boundary point `ws.pt[..p]` against `target_max_iters`;
/// if budget is exceeded, returns `(witness, split_normal, split_rhs)` with 0 LP calls.
/// Certified-budget `PrimalInfeasible` points are NOT misclassified as budget violations.
fn eval_probe_point(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    target_max_iters: u32,
    ws: &mut ProbeWorkspace,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let p = qp.raw.p;
    let m = qp.raw.m;
    let n = qp.raw.n;
    let tier = CpuTier::active();

    let Some(ru_inf) = eval_ru_with_inf(qp, &ws.pt[..p], &mut ws.ru, tier) else {
        return Some((ws.pt[..p].to_vec(), Vec::new(), 0.0));
    };
    ws.act_out.clear();
    let (exceeded, iters) = match solve_from_prefactored_with_cert_ws(
        qp,
        pf,
        &ws.pt[..p],
        &ws.ru,
        ru_inf,
        target_max_iters,
        true,
        tier,
        &mut ws.ldlt,
        &mut ws.slacks,
        &mut ws.z[..n],
        &mut ws.lam_act,
        &mut ws.act_out,
    ) {
        DaqpSolveOutcome::Optimal(stats, _) | DaqpSolveOutcome::PrimalInfeasible(stats) => {
            (stats.iters > target_max_iters, stats.iters)
        }
        DaqpSolveOutcome::Failed(_) => (true, target_max_iters.saturating_add(1)),
    };
    ws.last_probe_iters = iters;
    if exceeded {
        let (sn, sr) = extract_witness_critical_hyperplane(qp, pf, &ws.ru[..m])
            .unwrap_or_else(|| (Vec::new(), 0.0));
        return Some((ws.pt[..p].to_vec(), sn, sr));
    }
    None
}

/// Evaluate exact DAQP iteration count of seed `pf` at `theta[..p]` within `max_iters`
/// (accepting both `Optimal` and `PrimalInfeasible` terminal states).
fn eval_point_iters(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    theta: &[f64],
    max_iters: u32,
    ws: &mut ProbeWorkspace,
) -> Option<u32> {
    let p = qp.raw.p;
    let n = qp.raw.n;
    if theta.len() < p {
        return None;
    }
    let tier = CpuTier::active();
    let ru_inf = eval_ru_with_inf(qp, &theta[..p], &mut ws.ru, tier)?;
    ws.act_out.clear();
    match solve_from_prefactored_with_cert_ws(
        qp,
        pf,
        &theta[..p],
        &ws.ru,
        ru_inf,
        max_iters,
        true,
        tier,
        &mut ws.ldlt,
        &mut ws.slacks,
        &mut ws.z[..n],
        &mut ws.lam_act,
        &mut ws.act_out,
    ) {
        DaqpSolveOutcome::Optimal(stats, _) | DaqpSolveOutcome::PrimalInfeasible(stats) => {
            Some(stats.iters)
        }
        DaqpSolveOutcome::Failed(_) => None,
    }
}

/// Factorize a well-conditioned `PreFactoredLdlt` from a candidate `u16` inequality working set,
/// trying sorted order first for factor-pool deduplication and falling back to original order.
fn factor_u16_seed(qp: &SchurQpCore, raw_act: &[u16]) -> Option<PreFactoredLdlt> {
    if raw_act.is_empty() || raw_act.len() > CERT_MAX_K {
        return None;
    }
    let mut sorted = raw_act.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if let Some(pf) = PreFactoredLdlt::factor_from_schur(qp, &sorted) {
        if pf.cond_ratio_lb >= 1e-10 {
            return Some(pf);
        }
    }
    PreFactoredLdlt::factor_from_schur(qp, raw_act).filter(|pf| pf.cond_ratio_lb >= 1e-10)
}

/// Choose the fastest well-conditioned infeasible-leaf seed among `pf(s_farkas)`, `pf(w_farkas)`,
/// and `PreFactoredLdlt::empty()` via `1 us` single-point evaluation at `theta_c`, picking minimum
/// DAQP iterations (breaking ties by smallest `k`).
fn pick_infeasible_seed(
    qp: &SchurQpCore,
    theta_c: &[f64],
    cut: &InfeasibleBendersCut,
    max_iters: u32,
    probe_ws: &mut ProbeWorkspace,
) -> PreFactoredLdlt {
    let mut best_pf = PreFactoredLdlt::empty();
    let mut best_iters =
        eval_point_iters(qp, &best_pf, theta_c, max_iters, probe_ws).unwrap_or(u32::MAX);
    let mut best_k = 0usize;

    let mut consider = |cand_act: &[u16]| {
        if let Some(cand_pf) = factor_u16_seed(qp, cand_act) {
            let cand_k = cand_pf.act.len();
            let cand_iters =
                eval_point_iters(qp, &cand_pf, theta_c, max_iters, probe_ws).unwrap_or(u32::MAX);
            if cand_iters < best_iters || (cand_iters == best_iters && cand_k < best_k) {
                best_pf = cand_pf;
                best_iters = cand_iters;
                best_k = cand_k;
            }
        }
    };

    consider(&cut.s_farkas);
    if cut.w_farkas != cut.s_farkas {
        consider(&cut.w_farkas);
    }
    best_pf
}

/// Fast online counterexample pre-probe inside `poly`: checks `theta_c`, then pushes `theta_c`
/// along all `2p` coordinate axis rays plus up to `min(2p, 16)` deterministic diagonal/corner
/// rays to the polytope boundary (strictly verified via 106-bit `contains_point_eft`) and runs
/// `solve_from_prefactored`.
///
/// On budget exceedance, returns `(witness_theta, split_normal, split_rhs)` where `(split_normal,
/// split_rhs)` is the exact critical hyperplane of the first violated constraint at `witness`
/// (0 LP calls, 100% sound).
fn probe_budget_counterexample(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    poly: &ParamPolytope,
    theta_c: &[f64],
    target_max_iters: u32,
    ws: &mut ProbeWorkspace,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let p = poly.p;
    if theta_c.len() < p || !contains_point_eft(poly, theta_c) {
        return None;
    }

    // 0. Check `theta_c` itself (`~1 us`, immediately catches doomed `pf_core` / `pf_empty` seeds).
    ws.pt[..p].copy_from_slice(&theta_c[..p]);
    if let Some(hit) = eval_probe_point(qp, pf, target_max_iters, ws) {
        return Some(hit);
    }
    let mut best_iters = ws.last_probe_iters;
    let mut best_pt = [0.0f64; STACK_LP_MAX_D];
    let can_walk = p <= STACK_LP_MAX_D;
    if can_walk {
        best_pt[..p].copy_from_slice(&theta_c[..p]);
    }

    let n_cuts = poly.b_rhs.len();
    ws.cut_slacks.clear();
    ws.cut_slacks.reserve(n_cuts);
    for i in 0..n_cuts {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let sl = eft_affine_sub(poly.b_rhs[i], row, &theta_c[..p]);
        if !sl.is_finite() || sl < 0.0 {
            return None;
        }
        ws.cut_slacks.push(sl);
    }

    // Shared 0-LP ray-boundary shooter from `theta_c` along `ws.dir_buf[..p]`, with optional
    // 2-step projected-gradient boundary slide (`slide == true`) to reach adversarial polytope
    // edges/vertices in `O(n_cuts * p)` without solving LPs.
    let shoot_dir = |ws: &mut ProbeWorkspace,
                     scale_span: bool,
                     slide: bool,
                     best_iters: &mut u32,
                     best_pt: &mut [f64; STACK_LP_MAX_D]|
     -> Option<(Vec<f64>, Vec<f64>, f64)> {
        let mut t_max = f64::INFINITY;
        let mut any_nz = false;
        let mut hit_axis: Option<usize> = None;
        let mut hit_cut: Option<usize> = None;
        for j in 0..p {
            let sp_j = if scale_span {
                (poly.hi[j] - poly.lo[j]).max(1e-12)
            } else {
                1.0
            };
            let dj = ws.dir_buf[j] * sp_j;
            if dj.abs() <= 1e-18 {
                continue;
            }
            any_nz = true;
            let bound = if dj > 0.0 {
                (poly.hi[j] - theta_c[j]).max(0.0) / dj
            } else {
                (theta_c[j] - poly.lo[j]).max(0.0) / (-dj)
            };
            if bound.is_finite() && bound < t_max {
                t_max = bound;
                hit_axis = Some(j);
                hit_cut = None;
            }
        }
        if !any_nz {
            return None;
        }
        for (i, &sl) in ws.cut_slacks.iter().enumerate() {
            let row = &poly.a_rows[i * p..(i + 1) * p];
            let mut alpha = 0.0f64;
            for j in 0..p {
                let sp_j = if scale_span {
                    (poly.hi[j] - poly.lo[j]).max(1e-12)
                } else {
                    1.0
                };
                alpha = fmadd(row[j], ws.dir_buf[j] * sp_j, alpha);
            }
            if alpha > 0.0 {
                let bound = sl / alpha;
                if bound.is_finite() && bound < t_max {
                    t_max = bound.max(0.0);
                    hit_axis = None;
                    hit_cut = Some(i);
                }
            }
        }
        if !(t_max.is_finite() && t_max > 1e-12) {
            return None;
        }
        let mut valid = false;
        for &frac in &[0.999f64, 0.99, 0.9, 0.5] {
            let step = frac * t_max;
            for j in 0..p {
                let sp_j = if scale_span {
                    (poly.hi[j] - poly.lo[j]).max(1e-12)
                } else {
                    1.0
                };
                ws.pt[j] =
                    fmadd(ws.dir_buf[j] * sp_j, step, theta_c[j]).clamp(poly.lo[j], poly.hi[j]);
            }
            if contains_point_eft(poly, &ws.pt[..p]) {
                valid = true;
                break;
            }
        }
        if !valid {
            return None;
        }
        if let Some(hit) = eval_probe_point(qp, pf, target_max_iters, ws) {
            return Some(hit);
        }
        if can_walk && ws.last_probe_iters > *best_iters {
            *best_iters = ws.last_probe_iters;
            best_pt[..p].copy_from_slice(&ws.pt[..p]);
        }
        if !slide {
            return None;
        }
        // Projected-gradient boundary slide (up to 2 tangent steps toward an adversarial vertex).
        let mut cur_dir = [0.0f64; STACK_LP_MAX_D];
        if !can_walk {
            return None;
        }
        cur_dir[..p].copy_from_slice(&ws.dir_buf[..p]);
        let mut base_pt = [0.0f64; STACK_LP_MAX_D];
        for _step in 0..2 {
            if let Some(ax) = hit_axis {
                cur_dir[ax] = 0.0;
            } else if let Some(ci) = hit_cut {
                let row = &poly.a_rows[ci * p..(ci + 1) * p];
                let mut dot = 0.0f64;
                let mut n2 = 0.0f64;
                for j in 0..p {
                    dot = fmadd(cur_dir[j], row[j], dot);
                    n2 = fmadd(row[j], row[j], n2);
                }
                if n2.is_finite() && n2 > 1e-24 && dot.is_finite() {
                    let scale = dot / n2;
                    for j in 0..p {
                        cur_dir[j] = fmadd(-scale, row[j], cur_dir[j]);
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
            base_pt[..p].copy_from_slice(&ws.pt[..p]);
            let mut t2 = f64::INFINITY;
            let mut nz2 = false;
            hit_axis = None;
            hit_cut = None;
            for j in 0..p {
                let dj = cur_dir[j];
                if dj.abs() <= 1e-18 {
                    continue;
                }
                nz2 = true;
                let b = if dj > 0.0 {
                    (poly.hi[j] - base_pt[j]).max(0.0) / dj
                } else {
                    (base_pt[j] - poly.lo[j]).max(0.0) / (-dj)
                };
                if b.is_finite() && b < t2 {
                    t2 = b;
                    hit_axis = Some(j);
                    hit_cut = None;
                }
            }
            if !nz2 {
                break;
            }
            for i in 0..n_cuts {
                let row = &poly.a_rows[i * p..(i + 1) * p];
                let mut alpha = 0.0f64;
                for j in 0..p {
                    alpha = fmadd(row[j], cur_dir[j], alpha);
                }
                if alpha > 0.0 {
                    let sl = eft_affine_sub(poly.b_rhs[i], row, &base_pt[..p]);
                    if !sl.is_finite() || sl <= 0.0 {
                        t2 = 0.0;
                        break;
                    }
                    let b = sl / alpha;
                    if b.is_finite() && b < t2 {
                        t2 = b.max(0.0);
                        hit_axis = None;
                        hit_cut = Some(i);
                    }
                }
            }
            if !(t2.is_finite() && t2 > 1e-12) {
                break;
            }
            let mut ok2 = false;
            for &frac in &[0.995f64, 0.95, 0.8] {
                let s = frac * t2;
                for j in 0..p {
                    ws.pt[j] = fmadd(cur_dir[j], s, base_pt[j]).clamp(poly.lo[j], poly.hi[j]);
                }
                if contains_point_eft(poly, &ws.pt[..p]) {
                    ok2 = true;
                    break;
                }
            }
            if !ok2 {
                break;
            }
            if let Some(hit) = eval_probe_point(qp, pf, target_max_iters, ws) {
                return Some(hit);
            }
            if ws.last_probe_iters > *best_iters {
                *best_iters = ws.last_probe_iters;
                best_pt[..p].copy_from_slice(&ws.pt[..p]);
            }
        }
        None
    };

    // 1. 0-LP Constraint-Gradient Adversarial Corner Rays (`p >= 2`): accumulate normalized
    //    violation gradients of box-violatable inactive constraints (`-grad s_j`) and droppable
    //    active multipliers (`-grad lam_r`) to hit worst-case `> target_max_iters` corners in
    //    ~20 us instead of spending 50-150 ms inside `certify_leaf_polytope`.
    let mut worst_v = [0.0f64; 4];
    let mut worst_g = [
        vec![0.0f64; p],
        vec![0.0f64; p],
        vec![0.0f64; p],
        vec![0.0f64; p],
    ];
    if p >= 2 && qp.raw.m <= 128 {
        let m = qp.raw.m;
        let k = pf.act.len();
        let mut g_inact = vec![0.0f64; p];
        let mut g_cone = vec![0.0f64; p];
        let mut g_cone_opp = vec![0.0f64; p];
        let mut g_act = vec![0.0f64; p];

        let mut st = StackLdltState::new();
        let mut lam_c0 = [0.0f64; CERT_MAX_K];
        let mut lam_cth = Vec::new();
        let lam_ok = solve_seed_affine_lam(qp, pf, &mut st, &mut lam_c0, &mut lam_cth);
        if lam_ok {
            for r in 0..k {
                let row = &lam_cth[r * p..(r + 1) * p];
                if let Some(lb) = box_affine_lower_bound(row, &poly.lo, &poly.hi) {
                    if lam_c0[r] + lb < 0.0 {
                        let mut n2 = 0.0f64;
                        for &v in row {
                            n2 = fmadd(v, v, n2);
                        }
                        if n2.is_finite() && n2 > 1e-24 {
                            let inv = 1.0 / n2.sqrt();
                            for d in 0..p {
                                g_act[d] = fmadd(-inv, row[d], g_act[d]);
                            }
                        }
                    }
                }
            }
            let mut s_cth = vec![0.0f64; p];
            for j in 0..m {
                if qp.is_eq[j] || st.contains(j as u16) {
                    continue;
                }
                let s_c0 = eval_inactive_affine_slack(qp, &st, &lam_c0, &lam_cth, j, &mut s_cth);
                if let Some(lb) = box_affine_lower_bound(&s_cth, &poly.lo, &poly.hi) {
                    let viol = -(s_c0 + lb);
                    if viol > 0.0 {
                        let mut n2 = 0.0f64;
                        for &v in &s_cth {
                            n2 = fmadd(v, v, n2);
                        }
                        if n2.is_finite() && n2 > 1e-24 {
                            let inv = 1.0 / n2.sqrt();
                            for d in 0..p {
                                g_inact[d] = fmadd(-inv, s_cth[d], g_inact[d]);
                            }
                            let mut dot_c = 0.0f64;
                            let mut has_c = false;
                            for d in 0..p {
                                if g_cone[d] != 0.0 {
                                    has_c = true;
                                }
                                dot_c = fmadd(g_cone[d], -inv * s_cth[d], dot_c);
                            }
                            if !has_c || dot_c >= 0.0 {
                                for d in 0..p {
                                    g_cone[d] = fmadd(-inv, s_cth[d], g_cone[d]);
                                }
                            } else {
                                for d in 0..p {
                                    g_cone_opp[d] = fmadd(-inv, s_cth[d], g_cone_opp[d]);
                                }
                            }
                            for slot in 0..4 {
                                if viol > worst_v[slot] {
                                    for sh in (slot + 1..4).rev() {
                                        worst_v[sh] = worst_v[sh - 1];
                                        let (lo_s, hi_s) = worst_g.split_at_mut(sh);
                                        hi_s[0].copy_from_slice(&lo_s[sh - 1]);
                                    }
                                    worst_v[slot] = viol;
                                    for d in 0..p {
                                        worst_g[slot][d] = -inv * s_cth[d];
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            // Shoot targeted rays: aligned cones + sums + top-4 individual + sign-pushed corners
            // (extreme box vertices that avoid cancellation in high dimensions).
            for mode in 0..16 {
                let sign_push = mode >= 12;
                for d in 0..p {
                    let raw_d = match mode {
                        0 => g_cone[d],
                        1 => g_cone_opp[d],
                        2 => g_act[d],
                        3 => g_cone[d] + g_act[d],
                        4 => g_cone_opp[d] + g_act[d],
                        5 => g_inact[d] + g_act[d],
                        6 => worst_g[0][d],
                        7 => worst_g[1][d],
                        8 => worst_g[2][d],
                        9 => worst_g[3][d],
                        10 => worst_g[0][d] + worst_g[1][d],
                        11 => worst_g[0][d] + worst_g[2][d],
                        12 => g_cone[d] + g_act[d],
                        13 => g_cone_opp[d] + g_act[d],
                        14 => worst_g[0][d] + worst_g[1][d],
                        _ => g_act[d],
                    };
                    ws.dir_buf[d] = if sign_push {
                        if raw_d > 1e-12 {
                            1.0
                        } else if raw_d < -1e-12 {
                            -1.0
                        } else {
                            0.0
                        }
                    } else {
                        raw_d
                    };
                }
                let do_slide = !(8..10).contains(&mode);
                if let Some(hit) = shoot_dir(ws, sign_push, do_slide, &mut best_iters, &mut best_pt)
                {
                    return Some(hit);
                }
            }
        }
    }

    // 2. Coordinate axis rays `+-e_ax`.
    for ax in 0..p {
        for &dir in &[1.0f64, -1.0f64] {
            let mut t_max = if dir > 0.0 {
                (poly.hi[ax] - theta_c[ax]).max(0.0)
            } else {
                (theta_c[ax] - poly.lo[ax]).max(0.0)
            };
            if !(t_max.is_finite() && t_max > 0.0) {
                continue;
            }
            for (i, &sl) in ws.cut_slacks.iter().enumerate() {
                let alpha = dir * poly.a_rows[i * p + ax];
                if alpha > 0.0 {
                    let bound = sl / alpha;
                    if bound.is_finite() && bound < t_max {
                        t_max = bound.max(0.0);
                    }
                }
            }
            if t_max <= 1e-12 {
                continue;
            }

            ws.pt[..p].copy_from_slice(&theta_c[..p]);
            let mut valid = false;
            for &frac in &[0.999f64, 0.99, 0.9, 0.5] {
                ws.pt[ax] = (theta_c[ax] + dir * frac * t_max).clamp(poly.lo[ax], poly.hi[ax]);
                if contains_point_eft(poly, &ws.pt[..p]) {
                    valid = true;
                    break;
                }
            }
            if !valid {
                continue;
            }
            if let Some(hit) = eval_probe_point(qp, pf, target_max_iters, ws) {
                return Some(hit);
            }
            if can_walk && ws.last_probe_iters > best_iters {
                best_iters = ws.last_probe_iters;
                best_pt[..p].copy_from_slice(&ws.pt[..p]);
            }
        }
    }

    // 3. Deterministic diagonal/corner rays (up to `min(2 * p, 16)` when `p >= 2`):
    //    all `+1`, all `-1`, alternating `+-1`, alternating `-+1`, and antipodal SplitMix64 pairs.
    if p >= 2 {
        let n_diag = (2 * p).min(16);
        let mut rng_state =
            0x9E37_79B9_7F4A_7C15u64 ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for ray_idx in 0..n_diag {
            match ray_idx {
                0 => ws.dir_buf[..p].fill(1.0),
                1 => ws.dir_buf[..p].fill(-1.0),
                2 => {
                    for j in 0..p {
                        ws.dir_buf[j] = if (j & 1) == 0 { 1.0 } else { -1.0 };
                    }
                }
                3 => {
                    for j in 0..p {
                        ws.dir_buf[j] = if (j & 1) == 0 { -1.0 } else { 1.0 };
                    }
                }
                r if (r & 1) == 0 => {
                    for j in 0..p {
                        let bits = splitmix64_next(&mut rng_state);
                        ws.dir_buf[j] = if (bits & 1) == 0 { 1.0 } else { -1.0 };
                    }
                }
                _ => {
                    // Antipodal opposite of the preceding SplitMix64 corner ray.
                    for j in 0..p {
                        ws.dir_buf[j] = -ws.dir_buf[j];
                    }
                }
            }
            if let Some(hit) = shoot_dir(ws, true, false, &mut best_iters, &mut best_pt) {
                return Some(hit);
            }
        }
    }

    // 4. 0-LP In-Place Gauss-Seidel Adversarial Vertex Hill-Climb (100% sound, triggers on
    //    near-budget hits `best_iters >= target_max_iters - 3`): sweeps all `2p` coordinates and
    //    top-4 constraint gradients, immediately updating `cur_pt` on any iteration increase so a
    //    single sweep can push all `p` coordinates simultaneously into a worst-case vertex.
    if can_walk && best_iters >= target_max_iters.saturating_sub(3) && best_iters > 0 {
        let mut cur_pt = best_pt;
        let mut cur_best = best_iters;
        let max_sweeps = if p > 6 { 3 } else { 2 };
        for _walk in 0..max_sweeps {
            ws.cut_slacks.clear();
            let mut sl_ok = true;
            for i in 0..n_cuts {
                let row = &poly.a_rows[i * p..(i + 1) * p];
                let sl = eft_affine_sub(poly.b_rhs[i], row, &cur_pt[..p]);
                if !sl.is_finite() || sl < 0.0 {
                    sl_ok = false;
                    break;
                }
                ws.cut_slacks.push(sl);
            }
            if !sl_ok {
                break;
            }
            let mut improved = false;
            // 4a. In-place Gauss-Seidel axial steps from `cur_pt`.
            for ax in 0..p {
                for &dir in &[1.0f64, -1.0f64] {
                    let mut t_max = if dir > 0.0 {
                        (poly.hi[ax] - cur_pt[ax]).max(0.0)
                    } else {
                        (cur_pt[ax] - poly.lo[ax]).max(0.0)
                    };
                    if !(t_max.is_finite() && t_max > 1e-12) {
                        continue;
                    }
                    for (i, &sl) in ws.cut_slacks.iter().enumerate() {
                        let alpha = dir * poly.a_rows[i * p + ax];
                        if alpha > 0.0 {
                            let b = sl / alpha;
                            if b.is_finite() && b < t_max {
                                t_max = b.max(0.0);
                            }
                        }
                    }
                    if t_max <= 1e-12 {
                        continue;
                    }
                    ws.pt[..p].copy_from_slice(&cur_pt[..p]);
                    let mut valid = false;
                    for &frac in &[0.995f64, 0.95, 0.8] {
                        ws.pt[ax] =
                            (cur_pt[ax] + dir * frac * t_max).clamp(poly.lo[ax], poly.hi[ax]);
                        if contains_point_eft(poly, &ws.pt[..p]) {
                            valid = true;
                            break;
                        }
                    }
                    if !valid {
                        continue;
                    }
                    if let Some(hit) = eval_probe_point(qp, pf, target_max_iters, ws) {
                        return Some(hit);
                    }
                    if ws.last_probe_iters > cur_best {
                        cur_best = ws.last_probe_iters;
                        cur_pt[..p].copy_from_slice(&ws.pt[..p]);
                        improved = true;
                        for i in 0..n_cuts {
                            let row = &poly.a_rows[i * p..(i + 1) * p];
                            let sl = eft_affine_sub(poly.b_rhs[i], row, &cur_pt[..p]);
                            if !sl.is_finite() || sl < 0.0 {
                                sl_ok = false;
                                break;
                            }
                            ws.cut_slacks[i] = sl;
                        }
                        if !sl_ok {
                            break;
                        }
                        break;
                    }
                }
                if !sl_ok {
                    break;
                }
            }
            if !sl_ok {
                break;
            }
            // 4b. Top-4 worst constraint-gradient steps from `cur_pt`.
            for slot in 0..4 {
                if worst_v[slot] <= 0.0 {
                    break;
                }
                let g = &worst_g[slot];
                let mut t_max = f64::INFINITY;
                let mut nz = false;
                for j in 0..p {
                    let dj = g[j];
                    if dj.abs() <= 1e-18 {
                        continue;
                    }
                    nz = true;
                    let b = if dj > 0.0 {
                        (poly.hi[j] - cur_pt[j]).max(0.0) / dj
                    } else {
                        (cur_pt[j] - poly.lo[j]).max(0.0) / (-dj)
                    };
                    if b.is_finite() && b < t_max {
                        t_max = b;
                    }
                }
                if !nz {
                    continue;
                }
                for (i, &sl) in ws.cut_slacks.iter().enumerate() {
                    let row = &poly.a_rows[i * p..(i + 1) * p];
                    let mut alpha = 0.0f64;
                    for j in 0..p {
                        alpha = fmadd(row[j], g[j], alpha);
                    }
                    if alpha > 0.0 {
                        let b = sl / alpha;
                        if b.is_finite() && b < t_max {
                            t_max = b.max(0.0);
                        }
                    }
                }
                if !(t_max.is_finite() && t_max > 1e-12) {
                    continue;
                }
                let mut valid = false;
                for &frac in &[0.995f64, 0.95, 0.8] {
                    let s = frac * t_max;
                    for j in 0..p {
                        ws.pt[j] = fmadd(g[j], s, cur_pt[j]).clamp(poly.lo[j], poly.hi[j]);
                    }
                    if contains_point_eft(poly, &ws.pt[..p]) {
                        valid = true;
                        break;
                    }
                }
                if !valid {
                    continue;
                }
                if let Some(hit) = eval_probe_point(qp, pf, target_max_iters, ws) {
                    return Some(hit);
                }
                if ws.last_probe_iters > cur_best {
                    cur_best = ws.last_probe_iters;
                    cur_pt[..p].copy_from_slice(&ws.pt[..p]);
                    improved = true;
                    for i in 0..n_cuts {
                        let row = &poly.a_rows[i * p..(i + 1) * p];
                        let sl = eft_affine_sub(poly.b_rhs[i], row, &cur_pt[..p]);
                        if !sl.is_finite() || sl < 0.0 {
                            sl_ok = false;
                            break;
                        }
                        ws.cut_slacks[i] = sl;
                    }
                    if !sl_ok {
                        break;
                    }
                }
            }
            if !improved || !sl_ok {
                break;
            }
        }
    }

    None
}

/// Fast `O(m * (k + p))` box-lower-bound prescreen on an unsplit shallow pure-box node's initial
/// seed `pf`: counts inactive inequality constraints that can be violated on `poly`'s outer box
/// (`s_lb < -CERT_ZERO_TOL`) and returns the best support-balanced critical hyperplane `(na, nb)`
/// whenever at least `min_violatable` constraints can violate.
fn prescreen_many_violatable_inactive(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    poly: &ParamPolytope,
    min_violatable: usize,
) -> Option<(Vec<f64>, f64)> {
    let m = qp.raw.m;
    let p = poly.p;
    let k = pf.act.len();
    if m.saturating_sub(k + qp.n_eq) < min_violatable {
        return None;
    }

    let mut st = StackLdltState::new();
    let mut lam_c0 = [0.0f64; CERT_MAX_K];
    let mut lam_cth = Vec::new();
    if !solve_seed_affine_lam(qp, pf, &mut st, &mut lam_c0, &mut lam_cth) {
        return None;
    }

    let cut_inv_n2 = precompute_cut_inv_n2(poly);
    let mut s_cth = vec![0.0f64; p];
    let mut adj_row = vec![0.0f64; p];
    let mut violatable = 0usize;
    let mut best_hint: Option<(Vec<f64>, f64, f64)> = None;

    for r in 0..k {
        let lrow = &lam_cth[r * p..(r + 1) * p];
        if !(lam_c0[r].is_finite() && lrow.iter().all(|v| v.is_finite())) {
            continue;
        }
        let lb = poly_lagrangian_lb(lam_c0[r], lrow, poly, &cut_inv_n2, 0.0, &mut adj_row);
        if lb < 0.0 {
            violatable += 1;
            if let Some((na, nb)) = normalize_unit_plane(lrow, -lam_c0[r]) {
                if let Some(bal) = box_plane_support_balance(poly, &na, nb) {
                    if bal >= 0.20 && best_hint.as_ref().is_none_or(|(_, _, prev)| bal > *prev) {
                        best_hint = Some((na, nb, bal));
                    }
                }
            }
        }
    }

    for j in 0..m {
        if qp.is_eq[j] || st.contains(j as u16) {
            continue;
        }
        let s_c0 = eval_inactive_affine_slack(qp, &st, &lam_c0, &lam_cth, j, &mut s_cth);
        if !(s_c0.is_finite() && s_cth.iter().all(|v| v.is_finite())) {
            continue;
        }
        let lb = poly_lagrangian_lb(
            s_c0,
            &s_cth,
            poly,
            &cut_inv_n2,
            -0.5 * CERT_ZERO_TOL,
            &mut adj_row,
        );
        if lb < -0.5 * CERT_ZERO_TOL {
            violatable += 1;
            let raw_rhs = -s_c0 - 0.5 * CERT_ZERO_TOL;
            if let Some((na, nb)) = normalize_unit_plane(&s_cth, raw_rhs) {
                if let Some(bal) = box_plane_support_balance(poly, &na, nb) {
                    if bal >= 0.20 && best_hint.as_ref().is_none_or(|(_, _, prev)| bal > *prev) {
                        best_hint = Some((na, nb, bal));
                    }
                }
            }
        }
    }

    if violatable >= min_violatable {
        if let Some((na, nb, _)) = best_hint {
            return Some((na, nb));
        }
        return Some((Vec::new(), 0.0));
    }
    None
}

/// Depth-adaptive DFS state limit for splittable interior nodes to avoid spending full budgets
/// on doomed shallow cells while giving full capacity near `max_depth`.
#[inline]
fn adaptive_cert_states(
    depth: u32,
    max_depth: u32,
    max_cert_states: usize,
    large_tree: bool,
) -> usize {
    if max_cert_states == 0 {
        return 0;
    }
    if large_tree {
        if depth.saturating_add(4) <= max_depth {
            (max_cert_states / 128).clamp(12, 16).min(max_cert_states)
        } else if depth.saturating_add(2) <= max_depth {
            (max_cert_states / 64).clamp(16, 24).min(max_cert_states)
        } else {
            (max_cert_states / 32).clamp(24, 32).min(max_cert_states)
        }
    } else if depth.saturating_add(4) <= max_depth {
        (max_cert_states / 4).clamp(128, 512).min(max_cert_states)
    } else if depth.saturating_add(2) <= max_depth {
        (max_cert_states / 2).clamp(256, 1024).min(max_cert_states)
    } else {
        max_cert_states
    }
}

struct BfsItem {
    parent_node: Option<(usize, bool)>,
    poly: ParamPolytope,
    depth: u32,
    stagnant_streak: u8,
    parent_radius: f64,
    cached_center: Option<(Vec<f64>, f64)>,
    parent_witness: Option<Vec<f64>>,
}

struct UncertifiedLeafRecord {
    local_leaf_idx: usize,
    parent_node: Option<(usize, bool)>,
    poly: ParamPolytope,
    theta_c: Vec<f64>,
    sol_is_optimal: bool,
    depth: u32,
    stagnant_streak: u8,
    need_fine_seal: bool,
}

struct SealLeafOut {
    pf: PreFactoredLdlt,
    leaf: CertifiedLeaf,
    is_uncertified: bool,
    hit_states_exceeded: bool,
    ran_pass4: bool,
}

/// Pre-probe-gated leaf certification (`pf`, `pf_core`, `pf_empty`) strictly respecting
/// `cfg.target_max_iters` (never widening budget):
/// - Every pass is gated by `probe_budget_counterexample` (`0 LP` skip on counterexample hit).
/// - Pass 3 (`pf_empty`) is skipped when `lightweight == true`, when
///   `sol_is_optimal && pf.act.len() > cfg.target_max_iters`, or when Pass 2 already tested an
///   empty `pf_core`.
/// - `lightweight == true` (temporary leaves queued for Phase-2) caps Pass 1 at
///   `(max_cert_states_per_leaf / 4).clamp(128, 512)` and Pass 2 at `(s1 / 2).clamp(64, 256)`;
///   `lightweight == false` (final seal) runs under the strict `1x` contract (`s1 = max_states`,
///   `s2 = (s1 / 4).clamp(128, 512)`, `s3 = (s1 / 8).clamp(64, 256)`).
#[allow(clippy::too_many_arguments)]
fn seal_leaf_with_probe_gate(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    mut pf: PreFactoredLdlt,
    sol_is_optimal: bool,
    poly: &ParamPolytope,
    theta_c: &[f64],
    hint_witness: Option<&[f64]>,
    lightweight: bool,
    allow_pass4: bool,
    cfg: &HybridTreeConfig,
    online_ws: &mut OnlineWorkspace,
    cert_ws: &mut CertWorkspace,
    probe_ws: &mut ProbeWorkspace,
) -> SealLeafOut {
    let n = qp.raw.n;
    let orig_k = pf.act.len();
    let skip_empty_pass = sol_is_optimal && orig_k > cfg.target_max_iters as usize;

    let large_tree = cfg.max_leaves > 8_192 || qp.raw.p > 8;
    let (s1, s2, s3) = if lightweight {
        let target_states = if large_tree {
            (cfg.max_cert_states_per_leaf / 64)
                .clamp(24, 32)
                .min(cfg.max_cert_states_per_leaf)
        } else {
            (cfg.max_cert_states_per_leaf / 4)
                .clamp(128, 512)
                .min(cfg.max_cert_states_per_leaf)
        };
        let core_states = (target_states / 2).clamp(12, 256).min(target_states);
        (target_states, core_states, 0)
    } else if large_tree {
        let s1 = (cfg.max_cert_states_per_leaf / 64)
            .clamp(24, 32)
            .min(cfg.max_cert_states_per_leaf)
            .max(1);
        let s2 = (s1 / 2).clamp(12, 16).min(s1);
        let s3 = (s1 / 4).clamp(8, 12).min(s1);
        (s1, s2, s3)
    } else {
        let s1 = cfg.max_cert_states_per_leaf.max(1);
        let s2 = (s1 / 4).clamp(128, 512).min(s1);
        let s3 = (s1 / 8).clamp(64, 256).min(s1);
        (s1, s2, s3)
    };

    // Pass 1: inherited-witness + pre-probe gate, then certify `pf` strictly within `target_max_iters`.
    let mut certified_outcome: Option<CertOutcome> = None;
    let mut pass1_budget_or_states = false;
    let mut pass1_witness: Option<Vec<f64>> = None;
    let mut hit_states_exceeded = false;

    let inherited_hit = hint_witness.and_then(|pw| {
        if pw.len() == poly.p && contains_point_eft(poly, pw) {
            probe_ws.pt[..poly.p].copy_from_slice(pw);
            eval_probe_point(qp, &pf, cfg.target_max_iters, probe_ws)
        } else {
            None
        }
    });
    if let Some((w, _, _)) = inherited_hit.or_else(|| {
        probe_budget_counterexample(qp, &pf, poly, theta_c, cfg.target_max_iters, probe_ws)
    }) {
        pass1_budget_or_states = true;
        pass1_witness = Some(w);
    } else {
        let out1 = certify_leaf_polytope(qp, &pf, poly, cfg.target_max_iters, s1, cert_ws);
        match out1 {
            CertOutcome::Certified { .. } => {
                certified_outcome = Some(out1);
            }
            CertOutcome::BudgetExceeded { witness_theta, .. } => {
                pass1_budget_or_states = true;
                pass1_witness = Some(witness_theta);
            }
            CertOutcome::StatesExceeded { witness_theta, .. } => {
                pass1_budget_or_states = true;
                pass1_witness = Some(witness_theta);
                hit_states_exceeded = true;
            }
            CertOutcome::Uncertified { .. } => {}
        }
    }

    // Pass 2 (`pf_core`) and (only when `!lightweight`) Pass 3 (`pf_empty`), both strictly
    // pre-probe gated. For large/high-dim trees, skip Pass 2 when Pass 1 already hit
    // `StatesExceeded` (shrinking the seed further increases branching factor).
    if certified_outcome.is_none()
        && orig_k > 0
        && pass1_budget_or_states
        && !(large_tree && hit_states_exceeded)
    {
        if let Some(pf_core) = build_core_intersection_seed(
            qp,
            solver,
            &pf,
            poly,
            theta_c,
            pass1_witness.as_deref(),
            online_ws,
            probe_ws,
        ) {
            let core_is_empty = pf_core.act.is_empty();
            let mut core_failed_budget_or_states = false;

            if !(core_is_empty && skip_empty_pass) {
                let p1_wit_fails_core = pass1_witness.as_deref().is_some_and(|w| {
                    w.len() == poly.p
                        && !eval_point_iters(qp, &pf_core, w, cfg.target_max_iters, probe_ws)
                            .is_some_and(|it| it <= cfg.target_max_iters)
                });
                if p1_wit_fails_core
                    || probe_budget_counterexample(
                        qp,
                        &pf_core,
                        poly,
                        theta_c,
                        cfg.target_max_iters,
                        probe_ws,
                    )
                    .is_some()
                {
                    core_failed_budget_or_states = true;
                } else {
                    let core_states = if !lightweight && core_is_empty {
                        s3
                    } else {
                        s2
                    };
                    let core_out = certify_leaf_polytope(
                        qp,
                        &pf_core,
                        poly,
                        cfg.target_max_iters,
                        core_states,
                        cert_ws,
                    );
                    match core_out {
                        CertOutcome::Certified { .. } => {
                            pf = pf_core;
                            certified_outcome = Some(core_out);
                        }
                        CertOutcome::BudgetExceeded { .. } => {
                            core_failed_budget_or_states = true;
                        }
                        CertOutcome::StatesExceeded { .. } => {
                            core_failed_budget_or_states = true;
                            hit_states_exceeded = true;
                        }
                        CertOutcome::Uncertified { .. } => {}
                    }
                }
            }

            if !lightweight
                && !(large_tree && orig_k >= 2)
                && certified_outcome.is_none()
                && !core_is_empty
                && core_failed_budget_or_states
                && !skip_empty_pass
            {
                let pf_empty = PreFactoredLdlt::empty();
                let p1_wit_fails_empty = pass1_witness.as_deref().is_some_and(|w| {
                    w.len() == poly.p
                        && !eval_point_iters(qp, &pf_empty, w, cfg.target_max_iters, probe_ws)
                            .is_some_and(|it| it <= cfg.target_max_iters)
                });
                if !p1_wit_fails_empty
                    && probe_budget_counterexample(
                        qp,
                        &pf_empty,
                        poly,
                        theta_c,
                        cfg.target_max_iters,
                        probe_ws,
                    )
                    .is_none()
                {
                    let empty_out = certify_leaf_polytope(
                        qp,
                        &pf_empty,
                        poly,
                        cfg.target_max_iters,
                        s3,
                        cert_ws,
                    );
                    if matches!(empty_out, CertOutcome::Certified { .. }) {
                        pf = pf_empty;
                        certified_outcome = Some(empty_out);
                    }
                }
            }
        }
    }

    // Pass 4 (final leaf seal only, bounded per worker & skipped on budget-capped/high-dim leaves):
    // lightweight CEGIS minimax seed synthesis strictly within `cfg.target_max_iters`.
    let mut ran_pass4 = false;
    if !lightweight
        && allow_pass4
        && certified_outcome.is_none()
        && theta_c.len() >= poly.p
        && contains_point_eft(poly, theta_c)
    {
        ran_pass4 = true;
        let p = poly.p;
        let mut w_pts: Vec<Vec<f64>> = Vec::with_capacity(2 * p.min(8) + 4);
        w_pts.push(theta_c[..p].to_vec());
        if let Some(ref w) = pass1_witness {
            if w.len() == p && w.iter().all(|v| v.is_finite()) {
                w_pts.push(w.clone());
            }
        }
        let n_cuts = poly.b_rhs.len();
        let mut cut_slacks = Vec::with_capacity(n_cuts);
        let mut sl_ok = true;
        for i in 0..n_cuts {
            let row = &poly.a_rows[i * p..(i + 1) * p];
            let sl = eft_affine_sub(poly.b_rhs[i], row, &theta_c[..p]);
            if !sl.is_finite() || sl < 0.0 {
                sl_ok = false;
                break;
            }
            cut_slacks.push(sl);
        }
        if sl_ok {
            let mut pt = vec![0.0f64; p];
            for ax in 0..p.min(8) {
                for &sgn in &[-1.0f64, 1.0f64] {
                    let mut tmax = if sgn > 0.0 {
                        (poly.hi[ax] - theta_c[ax]).max(0.0)
                    } else {
                        (theta_c[ax] - poly.lo[ax]).max(0.0)
                    };
                    for (i, &sl) in cut_slacks.iter().enumerate() {
                        let alpha = sgn * poly.a_rows[i * p + ax];
                        if alpha > 0.0 {
                            let b = sl / alpha;
                            if b.is_finite() && b < tmax {
                                tmax = b.max(0.0);
                            }
                        }
                    }
                    if !(tmax.is_finite() && tmax > 1e-12) {
                        continue;
                    }
                    pt.copy_from_slice(&theta_c[..p]);
                    pt[ax] = (theta_c[ax] + sgn * 0.995 * tmax).clamp(poly.lo[ax], poly.hi[ax]);
                    if contains_point_eft(poly, &pt) {
                        w_pts.push(pt.clone());
                    }
                }
            }
        }

        let mut freq: Vec<(u16, usize)> = Vec::new();
        let mut add_freq = |ids: &[u16], wt: usize| {
            for &c in ids {
                if let Some(e) = freq.iter_mut().find(|x| x.0 == c) {
                    e.1 += wt;
                } else {
                    freq.push((c, wt));
                }
            }
        };
        let mut orig_sorted = pf.act.clone();
        orig_sorted.sort_unstable();
        add_freq(&orig_sorted, 3);
        let init_bud_act = cert_ws.last_budget_act.clone();
        let init_touched = cert_ws.last_touched_c.clone();
        add_freq(&init_bud_act, 3);
        add_freq(&init_touched, 2);

        let mut witness_acts: Vec<Vec<u16>> = Vec::new();
        for w in &w_pts {
            if let Some(wa) = solve_daqp_active_at(qp, w, probe_ws) {
                add_freq(&wa, 2);
                if !witness_acts.contains(&wa) {
                    witness_acts.push(wa);
                }
            }
        }
        freq.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut univ: Vec<u16> = freq.iter().take(8).map(|x| x.0).collect();
        univ.sort_unstable();

        let mut raw_sets: Vec<Vec<u16>> = Vec::with_capacity(180);
        let mut push_set = |mut s: Vec<u16>| {
            s.sort_unstable();
            s.dedup();
            if s.len() <= n.min(CERT_MAX_K) && s != orig_sorted && !raw_sets.contains(&s) {
                raw_sets.push(s);
            }
        };
        if !skip_empty_pass && !orig_sorted.is_empty() {
            push_set(Vec::new());
        }
        if !init_bud_act.is_empty() {
            push_set(init_bud_act.clone());
            push_set(priority_union_u16(&orig_sorted, &init_bud_act));
        }
        for wa in &witness_acts {
            push_set(wa.clone());
            push_set(priority_union_u16(&orig_sorted, wa));
            push_set(priority_union_u16(wa, &orig_sorted));
        }
        for i in 0..witness_acts.len().min(8) {
            for j in (i + 1)..witness_acts.len().min(8) {
                let inter: Vec<u16> = witness_acts[i]
                    .iter()
                    .copied()
                    .filter(|c| witness_acts[j].contains(c))
                    .collect();
                push_set(inter);
                let mut uni = witness_acts[i].clone();
                uni.extend_from_slice(&witness_acts[j]);
                push_set(uni);
            }
        }
        // Also include constraints with low box-min unconstrained slack so full-rank superset
        // seeds can convert 2-iter partial exchanges into 1-iter Phase-0 drops.
        if univ.len() < 10 && qp.raw.m <= 64 {
            let mut low_ru: Vec<(f64, u16)> = Vec::new();
            let mut ru_row = vec![0.0f64; p];
            for j in 0..qp.raw.m {
                if qp.is_eq[j] || univ.contains(&(j as u16)) {
                    continue;
                }
                for d in 0..p {
                    ru_row[d] = qp.ru_t[d * qp.m_pad + j];
                }
                if let Some(lb_off) = box_affine_lower_bound(&ru_row, &poly.lo, &poly.hi) {
                    let lb = qp.ru0[j] + lb_off;
                    if lb.is_finite() && lb < 0.02 {
                        low_ru.push((lb, j as u16));
                    }
                }
            }
            low_ru.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, cid) in low_ru {
                if univ.len() >= 10 {
                    break;
                }
                univ.push(cid);
            }
            univ.sort_unstable();
        }
        let ulen = univ.len();
        let max_k_sub = n
            .min(CERT_MAX_K)
            .min(if ulen <= 7 { 5 } else { 4 })
            .min(ulen);
        if max_k_sub >= 1 {
            for &u0 in &univ {
                push_set(vec![u0]);
            }
        }
        if max_k_sub >= 2 {
            for i in 0..ulen {
                for j in (i + 1)..ulen {
                    push_set(vec![univ[i], univ[j]]);
                }
            }
        }
        if max_k_sub >= 3 {
            for i in 0..ulen {
                for j in (i + 1)..ulen {
                    for l in (j + 1)..ulen {
                        push_set(vec![univ[i], univ[j], univ[l]]);
                    }
                }
            }
        }
        if max_k_sub >= 4 {
            for i in 0..ulen {
                for j in (i + 1)..ulen {
                    for l in (j + 1)..ulen {
                        for q in (l + 1)..ulen {
                            push_set(vec![univ[i], univ[j], univ[l], univ[q]]);
                        }
                    }
                }
            }
        }
        let target_hi_k = n.min(CERT_MAX_K).min(6).min(ulen);
        if qp.raw.m <= 64 && p <= 8 && n <= 10 && target_hi_k >= 5 && ulen <= 10 {
            for i in 0..ulen {
                for j in (i + 1)..ulen {
                    for l in (j + 1)..ulen {
                        for q in (l + 1)..ulen {
                            for r in (q + 1)..ulen {
                                push_set(vec![univ[i], univ[j], univ[l], univ[q], univ[r]]);
                                if target_hi_k >= 6 {
                                    for t in (r + 1)..ulen {
                                        push_set(vec![
                                            univ[i], univ[j], univ[l], univ[q], univ[r], univ[t],
                                        ]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        struct CegisCand {
            pf: PreFactoredLdlt,
            max_it: u32,
            sum_it: u32,
            tested: bool,
        }
        let mut cands: Vec<CegisCand> = Vec::with_capacity(raw_sets.len());
        for s in raw_sets {
            if s.is_empty() && skip_empty_pass {
                continue;
            }
            let pf_c = if s.is_empty() {
                PreFactoredLdlt::empty()
            } else {
                let Some(pf_ok) = PreFactoredLdlt::factor_from_schur(qp, &s) else {
                    continue;
                };
                if pf_ok.cond_ratio_lb < 1e-10 {
                    continue;
                }
                pf_ok
            };
            let mut max_it = 0u32;
            let mut sum_it = 0u32;
            let mut bad = false;
            for w in &w_pts {
                match eval_point_iters(qp, &pf_c, w, cfg.target_max_iters, probe_ws) {
                    Some(it) if it <= cfg.target_max_iters => {
                        max_it = max_it.max(it);
                        sum_it += it;
                    }
                    _ => {
                        bad = true;
                        break;
                    }
                }
            }
            if !bad {
                cands.push(CegisCand {
                    pf: pf_c,
                    max_it,
                    sum_it,
                    tested: false,
                });
            }
        }

        let cegis_states = s1.min(512);
        let mut cegis_calls = 0usize;
        let mut superset_tries = 0usize;
        while cegis_calls < 14 {
            let want_superset = (cegis_calls & 1) == 1 && superset_tries < 10;
            let mut best_i: Option<usize> = None;
            let mut best_key = (u32::MAX, usize::MAX, u32::MAX);
            for (i, c) in cands.iter().enumerate() {
                if c.tested || c.max_it > cfg.target_max_iters {
                    continue;
                }
                let key = if want_superset {
                    (c.max_it, usize::MAX - c.pf.act.len(), c.sum_it)
                } else {
                    (c.max_it, c.sum_it as usize, c.pf.act.len() as u32)
                };
                if key < best_key {
                    best_key = key;
                    best_i = Some(i);
                }
            }
            if want_superset {
                superset_tries += 1;
            }
            let Some(bi) = best_i else {
                break;
            };
            cands[bi].tested = true;
            if let Some((w_hit, _, _)) = probe_budget_counterexample(
                qp,
                &cands[bi].pf,
                poly,
                theta_c,
                cfg.target_max_iters,
                probe_ws,
            ) {
                for c in &mut cands {
                    if !c.tested && c.max_it <= cfg.target_max_iters {
                        match eval_point_iters(qp, &c.pf, &w_hit, cfg.target_max_iters, probe_ws) {
                            Some(it) if it <= cfg.target_max_iters => {
                                c.max_it = c.max_it.max(it);
                                c.sum_it = c.sum_it.saturating_add(it);
                            }
                            _ => c.max_it = u32::MAX,
                        }
                    }
                }
                continue;
            }
            cegis_calls += 1;
            let out_c = certify_leaf_polytope(
                qp,
                &cands[bi].pf,
                poly,
                cfg.target_max_iters,
                cegis_states,
                cert_ws,
            );
            match out_c {
                CertOutcome::Certified { .. } => {
                    pf = cands.swap_remove(bi).pf;
                    certified_outcome = Some(out_c);
                    break;
                }
                CertOutcome::BudgetExceeded { witness_theta, .. } => {
                    for c in &mut cands {
                        if !c.tested && c.max_it <= cfg.target_max_iters {
                            match eval_point_iters(
                                qp,
                                &c.pf,
                                &witness_theta,
                                cfg.target_max_iters,
                                probe_ws,
                            ) {
                                Some(it) if it <= cfg.target_max_iters => {
                                    c.max_it = c.max_it.max(it);
                                    c.sum_it = c.sum_it.saturating_add(it);
                                }
                                _ => c.max_it = u32::MAX,
                            }
                        }
                    }
                }
                CertOutcome::StatesExceeded { .. } => {
                    hit_states_exceeded = true;
                }
                CertOutcome::Uncertified { .. } => {}
            }
        }
    }

    let k0 = pf.act.len() as u16;
    let (leaf, is_uncertified) = match certified_outcome {
        Some(CertOutcome::Certified {
            max_iters,
            max_k,
            fast_accept_guaranteed,
            ..
        }) => (
            CertifiedLeaf {
                factor_id: 0,
                certified: true,
                fast_accept_guaranteed,
                includes_traversal_flops: false,
                certified_max_k: max_k,
                certified_max_iters: max_iters,
                certified_max_flops: flops_for_cert_leaf_solve(
                    qp,
                    max_k as usize,
                    max_iters,
                    fast_accept_guaranteed,
                ),
            },
            false,
        ),
        _ => {
            let est_k = k0.max(n.min(CERT_MAX_K) as u16);
            (
                CertifiedLeaf {
                    factor_id: 0,
                    certified: false,
                    fast_accept_guaranteed: false,
                    includes_traversal_flops: false,
                    certified_max_k: est_k,
                    certified_max_iters: cfg.target_max_iters,
                    certified_max_flops: flops_for_cert_leaf_solve(
                        qp,
                        est_k as usize,
                        cfg.target_max_iters,
                        false,
                    ),
                },
                true,
            )
        }
    };
    SealLeafOut {
        pf,
        leaf,
        is_uncertified,
        hit_states_exceeded: is_uncertified && hit_states_exceeded,
        ran_pass4,
    }
}

/// Self-contained subtree arena built by a single thread via starvation-free BFS and later
/// merged deterministically into the global [`ShallowHybridTree`].
struct SubtreeArena {
    p: usize,
    nodes: Vec<SplitNode>,
    oblique_normals: Vec<f64>,
    pool: LocalFactorPool,
    leaves: Vec<CertifiedLeaf>,
    uncertified_records: Vec<UncertifiedLeafRecord>,
    max_depth: u32,
    pass4_cegis_leaves: usize,
}

impl SubtreeArena {
    fn new(p: usize) -> Self {
        Self {
            p,
            nodes: Vec::new(),
            oblique_normals: Vec::new(),
            pool: LocalFactorPool::new(),
            leaves: Vec::new(),
            uncertified_records: Vec::new(),
            max_depth: 0,
            pass4_cegis_leaves: 0,
        }
    }

    #[inline]
    fn estimated_bytes(&self, pending_queue_len: usize) -> usize {
        self.nodes.len() * std::mem::size_of::<SplitNode>()
            + self.oblique_normals.len() * std::mem::size_of::<f64>()
            + (self.leaves.len() + pending_queue_len) * std::mem::size_of::<CertifiedLeaf>()
            + self.pool.bytes
    }

    fn push_leaf(&mut self, leaf: CertifiedLeaf, depth: u32) -> u32 {
        if depth > self.max_depth {
            self.max_depth = depth;
        }
        let lid = self.leaves.len() as u32;
        self.leaves.push(leaf);
        lid | LEAF_TAG_BIT
    }

    fn push_empty_leaf(&mut self, qp: &SchurQpCore, depth: u32) -> u32 {
        let fast_ok = qp.n_eq == 0 && qp.well_conditioned_ru;
        let factor_id = self.pool.intern(PreFactoredLdlt::empty());
        let leaf = CertifiedLeaf {
            factor_id,
            certified: true,
            fast_accept_guaranteed: fast_ok,
            includes_traversal_flops: false,
            certified_max_k: 0,
            certified_max_iters: 0,
            certified_max_flops: flops_for_cert_leaf_solve(qp, 0, 0, fast_ok),
        };
        self.push_leaf(leaf, depth)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_certify_pf_core(
        &mut self,
        qp: &SchurQpCore,
        solver: &OnlineSolver,
        pf: &PreFactoredLdlt,
        sol_is_optimal: bool,
        poly: &ParamPolytope,
        theta_c: &[f64],
        witness_opt: Option<&[f64]>,
        depth: u32,
        cert_states: usize,
        cfg: &HybridTreeConfig,
        online_ws: &mut OnlineWorkspace,
        cert_ws: &mut CertWorkspace,
        probe_ws: &mut ProbeWorkspace,
    ) -> Option<u32> {
        let skip_empty = sol_is_optimal && pf.act.len() > cfg.target_max_iters as usize;
        let mut orig_sorted = pf.act.clone();
        orig_sorted.sort_unstable();
        orig_sorted.dedup();
        let mut seen: Vec<Vec<u16>> = Vec::with_capacity(6);
        seen.push(orig_sorted.clone());
        let mut cands: Vec<PreFactoredLdlt> = Vec::with_capacity(5);

        let mut push_act = |raw: Vec<u16>| {
            let cand_pf = factor_priority_u16_seed(qp, &raw);
            let mut eff = cand_pf.act.clone();
            eff.sort_unstable();
            eff.dedup();
            if eff.is_empty() && skip_empty {
                return;
            }
            if !seen.iter().any(|s| s == &eff) {
                seen.push(eff);
                cands.push(cand_pf);
            }
        };

        let allow_union_seeds = cfg.max_leaves <= 8_192 && qp.raw.p <= 8;
        if allow_union_seeds {
            if let Some(w) = witness_opt {
                if let Some(wact) = solve_daqp_active_at(qp, w, probe_ws) {
                    if !wact.is_empty() {
                        push_act(priority_union_u16(&orig_sorted, &wact));
                        push_act(priority_union_u16(&wact, &orig_sorted));
                        push_act(wact);
                    }
                }
            }
            if !cert_ws.last_budget_act.is_empty() {
                let ba = cert_ws.last_budget_act.clone();
                push_act(priority_union_u16(&orig_sorted, &ba));
                push_act(ba);
            }
        }
        if let Some(pf_core) = build_core_intersection_seed(
            qp,
            solver,
            pf,
            poly,
            theta_c,
            witness_opt,
            online_ws,
            probe_ws,
        ) {
            let mut eff = pf_core.act.clone();
            eff.sort_unstable();
            eff.dedup();
            if !(eff.is_empty() && skip_empty) && !seen.iter().any(|s| s == &eff) {
                seen.push(eff);
                cands.push(pf_core);
            }
        }

        let max_cert_calls = if allow_union_seeds { 2 } else { 1 };
        let mut cert_calls = 0usize;
        for cand_pf in cands {
            if cert_calls >= max_cert_calls {
                break;
            }
            if let Some(w) = witness_opt {
                if !eval_point_iters(qp, &cand_pf, w, cfg.target_max_iters, probe_ws)
                    .is_some_and(|it| it <= cfg.target_max_iters)
                {
                    continue;
                }
            }
            if probe_budget_counterexample(
                qp,
                &cand_pf,
                poly,
                theta_c,
                cfg.target_max_iters,
                probe_ws,
            )
            .is_some()
            {
                continue;
            }
            cert_calls += 1;
            if let CertOutcome::Certified {
                max_iters,
                max_k,
                fast_accept_guaranteed,
                ..
            } = certify_leaf_polytope(
                qp,
                &cand_pf,
                poly,
                cfg.target_max_iters,
                cert_states,
                cert_ws,
            ) {
                let factor_id = self.pool.intern(cand_pf);
                let leaf = CertifiedLeaf {
                    factor_id,
                    certified: true,
                    fast_accept_guaranteed,
                    includes_traversal_flops: false,
                    certified_max_k: max_k,
                    certified_max_iters: max_iters,
                    certified_max_flops: flops_for_cert_leaf_solve(
                        qp,
                        max_k as usize,
                        max_iters,
                        fast_accept_guaranteed,
                    ),
                };
                return Some(self.push_leaf(leaf, depth));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn seal_leaf(
        &mut self,
        qp: &SchurQpCore,
        solver: &OnlineSolver,
        pf: PreFactoredLdlt,
        sol_is_optimal: bool,
        poly: &ParamPolytope,
        theta_c: &[f64],
        hint_witness: Option<&[f64]>,
        parent_node: Option<(usize, bool)>,
        depth: u32,
        stagnant_streak: u8,
        record_for_refine: bool,
        cfg: &HybridTreeConfig,
        online_ws: &mut OnlineWorkspace,
        cert_ws: &mut CertWorkspace,
        probe_ws: &mut ProbeWorkspace,
    ) -> u32 {
        let will_record_for_refine = record_for_refine && depth < cfg.max_depth;
        let allow_pass4 = !will_record_for_refine
            && cfg.max_leaves <= 8_192
            && qp.raw.p <= 8
            && self.pass4_cegis_leaves < 96;
        let sealed = seal_leaf_with_probe_gate(
            qp,
            solver,
            pf,
            sol_is_optimal,
            poly,
            theta_c,
            hint_witness,
            will_record_for_refine,
            allow_pass4,
            cfg,
            online_ws,
            cert_ws,
            probe_ws,
        );
        if sealed.ran_pass4 {
            self.pass4_cegis_leaves += 1;
        }
        let mut leaf = sealed.leaf;
        leaf.factor_id = self.pool.intern(sealed.pf);
        let handle = self.push_leaf(leaf, depth);
        if sealed.is_uncertified && will_record_for_refine {
            self.uncertified_records.push(UncertifiedLeafRecord {
                local_leaf_idx: (handle & !LEAF_TAG_BIT) as usize,
                parent_node,
                poly: poly.clone(),
                theta_c: theta_c.to_vec(),
                sol_is_optimal,
                depth,
                stagnant_streak,
                need_fine_seal: sealed.hit_states_exceeded,
            });
        }
        handle
    }

    fn push_split_node(&mut self, choice: SplitChoice) -> (usize, ParamPolytope, ParamPolytope) {
        let node_idx = self.nodes.len();
        let (axis, plane_idx, thresh, left_poly, right_poly) = match choice {
            SplitChoice::Axis {
                axis,
                thresh,
                left,
                right,
            } => (axis as i16, 0u32, thresh, left, right),
            SplitChoice::Oblique {
                normal,
                rhs,
                left,
                right,
            } => {
                let pidx = (self.oblique_normals.len() / self.p) as u32;
                self.oblique_normals.extend_from_slice(&normal);
                (-1i16, pidx, rhs, left, right)
            }
        };
        self.nodes.push(SplitNode {
            axis,
            plane_idx,
            thresh,
            left: 0,
            right: 0,
        });
        (node_idx, left_poly, right_poly)
    }

    /// Build a subtree under `root_poly` via a deterministic shallow-first BFS work queue
    /// maintaining exact leaf-slot conservation:
    /// `leaves.len() + queue.len() + frontier.len() + rem_slots == leaf_budget`.
    ///
    /// When `stop_depth_for_frontier` is `Some(fd)`, uncertified nodes reaching depth `fd` are
    /// emitted into `out_frontier` for parallel worker expansion instead of being solved serially.
    #[allow(clippy::too_many_arguments)]
    fn build_bfs(
        &mut self,
        qp: &SchurQpCore,
        solver: &OnlineSolver,
        root_poly: ParamPolytope,
        start_depth: u32,
        start_stagnant_streak: u8,
        start_parent_radius: f64,
        stop_depth_for_frontier: Option<u32>,
        out_frontier: Option<&mut Vec<FrontierTask>>,
        allow_phase2_refine: bool,
        leaf_budget: usize,
        mem_budget: usize,
        cfg: &HybridTreeConfig,
        online_ws: &mut OnlineWorkspace,
        cert_ws: &mut CertWorkspace,
        probe_ws: &mut ProbeWorkspace,
    ) -> u32 {
        self.build_bfs_with_cegar(
            qp,
            solver,
            root_poly,
            start_depth,
            start_stagnant_streak,
            start_parent_radius,
            stop_depth_for_frontier,
            out_frontier,
            allow_phase2_refine,
            leaf_budget,
            mem_budget,
            None,
            cfg,
            online_ws,
            cert_ws,
            probe_ws,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bfs_with_cegar(
        &mut self,
        qp: &SchurQpCore,
        solver: &OnlineSolver,
        root_poly: ParamPolytope,
        start_depth: u32,
        start_stagnant_streak: u8,
        start_parent_radius: f64,
        stop_depth_for_frontier: Option<u32>,
        mut out_frontier: Option<&mut Vec<FrontierTask>>,
        allow_phase2_refine: bool,
        leaf_budget: usize,
        mem_budget: usize,
        cegar_pool: Option<&CegarConflictPool>,
        cfg: &HybridTreeConfig,
        online_ws: &mut OnlineWorkspace,
        cert_ws: &mut CertWorkspace,
        probe_ws: &mut ProbeWorkspace,
    ) -> u32 {
        let mut root_handle = 0u32;
        let mut rem_slots = leaf_budget.saturating_sub(1);
        let mut queue: VecDeque<BfsItem> = VecDeque::new();
        queue.push_back(BfsItem {
            parent_node: None,
            poly: root_poly,
            depth: start_depth,
            stagnant_streak: start_stagnant_streak,
            parent_radius: start_parent_radius,
            cached_center: None,
            parent_witness: None,
        });

        let attach = |nodes: &mut [SplitNode],
                      root_h: &mut u32,
                      parent: Option<(usize, bool)>,
                      handle: u32| {
            match parent {
                None => *root_h = handle,
                Some((p_idx, true)) => nodes[p_idx].left = handle,
                Some((p_idx, false)) => nodes[p_idx].right = handle,
            }
        };

        while let Some(item) = queue.pop_front() {
            if let Some(fd) = stop_depth_for_frontier {
                if item.depth >= fd {
                    if let (Some((p_idx, is_left)), Some(frontier_vec)) =
                        (item.parent_node, out_frontier.as_deref_mut())
                    {
                        frontier_vec.push(FrontierTask {
                            parent_node: p_idx,
                            is_left,
                            poly: item.poly,
                            depth: item.depth,
                            stagnant_streak: item.stagnant_streak,
                            parent_radius: item.parent_radius,
                            leaf_budget: 0,
                        });
                        continue;
                    }
                }
            }

            let (theta_c, radius) = if let Some(cr) = item.cached_center {
                cr
            } else {
                match find_polytope_center(&item.poly, cert_ws) {
                    Some(cr) => cr,
                    None => {
                        if is_polytope_proven_empty(&item.poly, cert_ws) {
                            let handle = self.push_empty_leaf(qp, item.depth);
                            attach(&mut self.nodes, &mut root_handle, item.parent_node, handle);
                            continue;
                        }
                        (item.poly.box_center(), 0.0)
                    }
                }
            };

            let stagnant_streak = if item.parent_radius > 0.0 {
                if radius > 0.85 * item.parent_radius {
                    item.stagnant_streak.saturating_add(1)
                } else {
                    0
                }
            } else {
                item.stagnant_streak
            };

            let est_bytes = self.estimated_bytes(queue.len() + 1);
            let can_split = item.depth < cfg.max_depth && rem_slots >= 1 && est_bytes < mem_budget;

            let mut pure_infeasible_block = false;
            let mut benders_plane: Option<(Vec<f64>, f64)> = None;
            let (sol_is_optimal, pf) = if let Some(daqp_act) =
                solve_daqp_active_at(qp, &theta_c, probe_ws)
            {
                let seed = if daqp_act.is_empty() {
                    PreFactoredLdlt::empty()
                } else {
                    factor_u16_seed(qp, &daqp_act).unwrap_or_else(PreFactoredLdlt::empty)
                };
                (true, seed)
            } else {
                let sol = solver.solve_at_into(&theta_c, online_ws);
                let is_opt = sol.status == OnlineStatus::Optimal;
                let seed = if is_opt {
                    factor_seed_from_active(qp, &sol.active_set)
                } else if sol.status == OnlineStatus::Infeasible {
                    eval_ru_into(qp, &theta_c, &mut probe_ws.ru);
                    if let Some(cut) =
                        extract_infeasible_benders_cut(qp, &theta_c, &probe_ws.ru[..qp.raw.m], 64)
                    {
                        let box_ub = box_affine_upper_bound(&cut.bn, &item.poly.lo, &item.poly.hi);
                        let box_lb = box_affine_lower_bound(&cut.bn, &item.poly.lo, &item.poly.hi);
                        let br_tol = 1e-12 * (1.0 + cut.br.abs());
                        if box_ub.is_some_and(|u| u <= cut.br + br_tol) {
                            pure_infeasible_block = true;
                        } else if can_split
                            && box_lb.is_some_and(|l| l < cut.br)
                            && box_ub.is_some_and(|u| u > cut.br + br_tol)
                        {
                            match try_benders_split(
                                &item.poly,
                                &cut.bn,
                                cut.br,
                                cfg.allow_oblique_splits,
                                stagnant_streak,
                                cert_ws,
                                &mut probe_ws.dir_lp,
                            ) {
                                BendersSplitResult::Split(choice) => {
                                    let (node_idx, left_poly, right_poly) =
                                        self.push_split_node(choice);
                                    attach(
                                        &mut self.nodes,
                                        &mut root_handle,
                                        item.parent_node,
                                        node_idx as u32,
                                    );
                                    rem_slots -= 1;
                                    queue.push_back(BfsItem {
                                        parent_node: Some((node_idx, true)),
                                        poly: left_poly,
                                        depth: item.depth + 1,
                                        stagnant_streak,
                                        parent_radius: radius,
                                        cached_center: None,
                                        parent_witness: None,
                                    });
                                    queue.push_back(BfsItem {
                                        parent_node: Some((node_idx, false)),
                                        poly: right_poly,
                                        depth: item.depth + 1,
                                        stagnant_streak,
                                        parent_radius: radius,
                                        cached_center: None,
                                        parent_witness: None,
                                    });
                                    continue;
                                }
                                BendersSplitResult::PureInfeasible => {
                                    pure_infeasible_block = true;
                                }
                                BendersSplitResult::Unbalanced => {}
                            }
                        }
                        let seed = pick_infeasible_seed(
                            qp,
                            &theta_c,
                            &cut,
                            cfg.target_max_iters.max(64),
                            probe_ws,
                        );
                        benders_plane = Some((cut.bn, cut.br));
                        seed
                    } else {
                        PreFactoredLdlt::empty()
                    }
                } else {
                    PreFactoredLdlt::empty()
                };
                (is_opt, seed)
            };

            if !can_split {
                let record_for_refine = allow_phase2_refine
                    && item.depth < cfg.max_depth
                    && (rem_slots == 0 || est_bytes >= mem_budget);
                let handle = self.seal_leaf(
                    qp,
                    solver,
                    pf,
                    sol_is_optimal,
                    &item.poly,
                    &theta_c,
                    item.parent_witness.as_deref(),
                    item.parent_node,
                    item.depth,
                    stagnant_streak,
                    record_for_refine,
                    cfg,
                    online_ws,
                    cert_ws,
                    probe_ws,
                );
                attach(&mut self.nodes, &mut root_handle, item.parent_node, handle);
                continue;
            }

            let large_tree = cfg.max_leaves > 8_192 || qp.raw.p > 8;
            let is_last_split = item.depth.saturating_add(1) == cfg.max_depth;
            let cert_states = if pure_infeasible_block {
                cfg.max_cert_states_per_leaf
            } else {
                adaptive_cert_states(
                    item.depth,
                    cfg.max_depth,
                    cfg.max_cert_states_per_leaf,
                    large_tree,
                )
            };

            if !pure_infeasible_block {
                // 0. CEGAR active-conflict shortcut (ConflictGuided mode only): if a known
                //    counterexample endpoint inside `item.poly` already exceeds `target_max_iters`
                //    under `pf`, split directly along the best conflict-separating plane.
                if !is_last_split {
                    if let Some(pool) = cegar_pool {
                        if matches!(pool.mode, CegarMode::ConflictGuided)
                            && pool.has_violating_active_pair(
                                qp,
                                &pf,
                                &item.poly,
                                cfg.target_max_iters,
                                probe_ws,
                            )
                        {
                            if let Some(choice) = choose_cegar_split(
                                qp, &pf, cfg, &item.poly, &theta_c, radius, item.depth, pool,
                                cert_ws, probe_ws,
                            ) {
                                let (node_idx, left_poly, right_poly) =
                                    self.push_split_node(choice);
                                attach(
                                    &mut self.nodes,
                                    &mut root_handle,
                                    item.parent_node,
                                    node_idx as u32,
                                );
                                rem_slots -= 1;
                                queue.push_back(BfsItem {
                                    parent_node: Some((node_idx, true)),
                                    poly: left_poly,
                                    depth: item.depth + 1,
                                    stagnant_streak,
                                    parent_radius: radius,
                                    cached_center: None,
                                    parent_witness: None,
                                });
                                queue.push_back(BfsItem {
                                    parent_node: Some((node_idx, false)),
                                    poly: right_poly,
                                    depth: item.depth + 1,
                                    stagnant_streak,
                                    parent_radius: radius,
                                    cached_center: None,
                                    parent_witness: None,
                                });
                                continue;
                            }
                        }
                    }
                }

                // 1. Fast online counterexample pre-probe (inherited parent witness first in 0.5 us,
                //    then projected-gradient slides + axis/diagonal rays) with 0-LP hyperplane hint.
                let inherited_hit = item.parent_witness.as_deref().and_then(|pw| {
                    if pw.len() == item.poly.p && contains_point_eft(&item.poly, pw) {
                        probe_ws.pt[..item.poly.p].copy_from_slice(pw);
                        eval_probe_point(qp, &pf, cfg.target_max_iters, probe_ws)
                    } else {
                        None
                    }
                });
                let probe_res = inherited_hit.or_else(|| {
                    probe_budget_counterexample(
                        qp,
                        &pf,
                        &item.poly,
                        &theta_c,
                        cfg.target_max_iters,
                        probe_ws,
                    )
                });
                if let Some((witness, sn, sr)) = probe_res {
                    // Before splitting near leaves (small/medium trees), pre-probe `pf_core`.
                    let core_min_depth = (cfg.max_depth / 3).max(3);
                    if !large_tree && item.depth >= core_min_depth && !pf.act.is_empty() {
                        let core_states = if item.depth.saturating_add(2) >= cfg.max_depth {
                            (cert_states / 4).clamp(64, 256).min(cert_states)
                        } else {
                            (cert_states / 8).clamp(64, 128).min(cert_states)
                        };
                        if let Some(leaf_handle) = self.try_certify_pf_core(
                            qp,
                            solver,
                            &pf,
                            sol_is_optimal,
                            &item.poly,
                            &theta_c,
                            Some(witness.as_slice()),
                            item.depth,
                            core_states,
                            cfg,
                            online_ws,
                            cert_ws,
                            probe_ws,
                        ) {
                            attach(
                                &mut self.nodes,
                                &mut root_handle,
                                item.parent_node,
                                leaf_handle,
                            );
                            continue;
                        }
                    }

                    let split_opt: Option<SplitWithCenters> = cegar_pool
                        .and_then(|pool| match pool.mode {
                            CegarMode::ConflictGuided => choose_cegar_split(
                                qp, &pf, cfg, &item.poly, &theta_c, radius, item.depth, pool,
                                cert_ws, probe_ws,
                            ),
                            CegarMode::CritOnlyBal | CegarMode::CritOnlySw => {
                                choose_crit_only_split(
                                    qp,
                                    &pf,
                                    cfg,
                                    &item.poly,
                                    &theta_c,
                                    radius,
                                    Some((witness.as_slice(), sn.as_slice(), sr)),
                                    &[],
                                    pool,
                                    cert_ws,
                                    probe_ws,
                                )
                            }
                        })
                        .map(|c| (c, None, None))
                        .or_else(|| {
                            choose_balanced_split(
                                qp,
                                solver,
                                &pf,
                                cfg,
                                &item.poly,
                                &theta_c,
                                radius,
                                item.depth,
                                stagnant_streak,
                                Some((witness.as_slice(), sn.as_slice(), sr)),
                                &[],
                                online_ws,
                                cert_ws,
                                probe_ws,
                            )
                        });
                    if let Some((choice, c_l, c_r)) = split_opt {
                        let (node_idx, left_poly, right_poly) = self.push_split_node(choice);
                        attach(
                            &mut self.nodes,
                            &mut root_handle,
                            item.parent_node,
                            node_idx as u32,
                        );
                        rem_slots -= 1;
                        let w_l = contains_point_eft(&left_poly, &witness).then(|| witness.clone());
                        let w_r = contains_point_eft(&right_poly, &witness).then_some(witness);
                        queue.push_back(BfsItem {
                            parent_node: Some((node_idx, true)),
                            poly: left_poly,
                            depth: item.depth + 1,
                            stagnant_streak,
                            parent_radius: radius,
                            cached_center: c_l,
                            parent_witness: w_l,
                        });
                        queue.push_back(BfsItem {
                            parent_node: Some((node_idx, false)),
                            poly: right_poly,
                            depth: item.depth + 1,
                            stagnant_streak,
                            parent_radius: radius,
                            cached_center: c_r,
                            parent_witness: w_r,
                        });
                        continue;
                    }
                }

                // 2. Fast `O(m*(k+p))` 1-cut Lagrangian prescreen on splittable interior nodes:
                //    when many active/inactive constraints can still switch over `poly`, bypass
                //    the doomed combinatorial DFS and split immediately along the best critical plane.
                let prescreen_max_depth = if large_tree {
                    cfg.max_depth.saturating_sub(1)
                } else {
                    (cfg.max_depth / 3).min(4)
                };
                let prescreen_min_viol = if large_tree {
                    if item.depth
                        < (qp.raw.p as u32)
                            .saturating_sub(2)
                            .min(cfg.max_depth.saturating_sub(4))
                    {
                        1
                    } else if item.depth < (qp.raw.p as u32).min(cfg.max_depth.saturating_sub(3)) {
                        (cfg.target_max_iters as usize + 1).max(7)
                    } else if item.depth.saturating_add(3) <= cfg.max_depth {
                        (cfg.target_max_iters as usize + 3).max(9)
                    } else if item.depth.saturating_add(2) <= cfg.max_depth {
                        (cfg.target_max_iters as usize + 5).max(11)
                    } else {
                        (cfg.target_max_iters as usize + 6).max(12)
                    }
                } else {
                    (3 * cfg.target_max_iters as usize).max(16)
                };
                if cegar_pool.is_none()
                    && item.depth <= prescreen_max_depth
                    && (large_tree || item.poly.b_rhs.is_empty())
                    && rem_slots >= 2
                {
                    if let Some((sn, sr)) =
                        prescreen_many_violatable_inactive(qp, &pf, &item.poly, prescreen_min_viol)
                    {
                        let sp_res = choose_balanced_split(
                            qp,
                            solver,
                            &pf,
                            cfg,
                            &item.poly,
                            &theta_c,
                            radius,
                            item.depth,
                            stagnant_streak,
                            Some((&[], sn.as_slice(), sr)),
                            &[],
                            online_ws,
                            cert_ws,
                            probe_ws,
                        );
                        if let Some((choice, c_l, c_r)) = sp_res {
                            let (node_idx, left_poly, right_poly) = self.push_split_node(choice);
                            attach(
                                &mut self.nodes,
                                &mut root_handle,
                                item.parent_node,
                                node_idx as u32,
                            );
                            rem_slots -= 1;
                            queue.push_back(BfsItem {
                                parent_node: Some((node_idx, true)),
                                poly: left_poly,
                                depth: item.depth + 1,
                                stagnant_streak,
                                parent_radius: radius,
                                cached_center: c_l,
                                parent_witness: None,
                            });
                            queue.push_back(BfsItem {
                                parent_node: Some((node_idx, false)),
                                poly: right_poly,
                                depth: item.depth + 1,
                                stagnant_streak,
                                parent_radius: radius,
                                cached_center: c_r,
                                parent_witness: None,
                            });
                            continue;
                        }
                    }
                }
            }

            // 3. Depth-adaptive offline linear complexity certification.
            let cert = certify_leaf_polytope(
                qp,
                &pf,
                &item.poly,
                cfg.target_max_iters,
                cert_states,
                cert_ws,
            );
            match cert {
                CertOutcome::Certified {
                    max_iters,
                    max_k,
                    fast_accept_guaranteed,
                    ..
                } => {
                    let factor_id = self.pool.intern(pf);
                    let leaf = CertifiedLeaf {
                        factor_id,
                        certified: true,
                        fast_accept_guaranteed,
                        includes_traversal_flops: false,
                        certified_max_k: max_k,
                        certified_max_iters: max_iters,
                        certified_max_flops: flops_for_cert_leaf_solve(
                            qp,
                            max_k as usize,
                            max_iters,
                            fast_accept_guaranteed,
                        ),
                    };
                    let handle = self.push_leaf(leaf, item.depth);
                    attach(&mut self.nodes, &mut root_handle, item.parent_node, handle);
                }
                other => {
                    // Pure infeasible cell touching an ill-conditioned Benders boundary: cleave off
                    // the deep infeasible half via `(bn, 0.5 * (dot(bn, theta_c) + br))`.
                    if pure_infeasible_block
                        && matches!(
                            other,
                            CertOutcome::Uncertified {
                                reason: "infeasible_farkas_margin_uncertified"
                            }
                        )
                    {
                        if let Some((bn, br)) = benders_plane.as_ref() {
                            if let Some(choice) = try_shifted_infeasible_benders_split(
                                &item.poly,
                                &theta_c,
                                bn,
                                *br,
                                cfg.allow_oblique_splits,
                                cert_ws,
                            ) {
                                let (node_idx, left_poly, right_poly) =
                                    self.push_split_node(choice);
                                attach(
                                    &mut self.nodes,
                                    &mut root_handle,
                                    item.parent_node,
                                    node_idx as u32,
                                );
                                rem_slots -= 1;
                                queue.push_back(BfsItem {
                                    parent_node: Some((node_idx, true)),
                                    poly: left_poly,
                                    depth: item.depth + 1,
                                    stagnant_streak,
                                    parent_radius: radius,
                                    cached_center: None,
                                    parent_witness: None,
                                });
                                queue.push_back(BfsItem {
                                    parent_node: Some((node_idx, false)),
                                    poly: right_poly,
                                    depth: item.depth + 1,
                                    stagnant_streak,
                                    parent_radius: radius,
                                    cached_center: None,
                                    parent_witness: None,
                                });
                                continue;
                            }
                        }
                    }

                    // Pre-probe-gated `pf_core` trial on interior nodes (small/medium trees only;
                    // `large_tree` runs `pf_core` only on final leaves in `seal_leaf`).
                    let allow_core_trial = !large_tree && item.depth >= 2;
                    if allow_core_trial && !pf.act.is_empty() {
                        let core_trial = match &other {
                            CertOutcome::StatesExceeded { witness_theta, .. } => {
                                let states = if item.depth.saturating_add(2) >= cfg.max_depth {
                                    (cert_states / 4).clamp(64, 256).min(cert_states)
                                } else {
                                    (cert_states / 8).clamp(64, 128).min(cert_states)
                                };
                                Some((witness_theta.as_slice(), states))
                            }
                            CertOutcome::BudgetExceeded { witness_theta, .. } => {
                                let states = if item.depth.saturating_add(2) >= cfg.max_depth {
                                    (cert_states / 2).clamp(128, 512).min(cert_states)
                                } else {
                                    (cert_states / 4).clamp(64, 256).min(cert_states)
                                };
                                Some((witness_theta.as_slice(), states))
                            }
                            _ => None,
                        };
                        if let Some((witness_slice, core_states)) = core_trial {
                            if let Some(leaf_handle) = self.try_certify_pf_core(
                                qp,
                                solver,
                                &pf,
                                sol_is_optimal,
                                &item.poly,
                                &theta_c,
                                Some(witness_slice),
                                item.depth,
                                core_states,
                                cfg,
                                online_ws,
                                cert_ws,
                                probe_ws,
                            ) {
                                attach(
                                    &mut self.nodes,
                                    &mut root_handle,
                                    item.parent_node,
                                    leaf_handle,
                                );
                                continue;
                            }
                        }
                    }

                    let (split_hint, extra_hints) = match &other {
                        CertOutcome::BudgetExceeded {
                            witness_theta,
                            split_normal,
                            split_rhs,
                            extra_hints,
                        }
                        | CertOutcome::StatesExceeded {
                            witness_theta,
                            split_normal,
                            split_rhs,
                            extra_hints,
                        } => (
                            Some((
                                witness_theta.as_slice(),
                                split_normal.as_slice(),
                                *split_rhs,
                            )),
                            extra_hints.as_slice(),
                        ),
                        _ => (None, &[][..]),
                    };
                    let split_opt: Option<SplitWithCenters> = cegar_pool
                        .and_then(|pool| match pool.mode {
                            CegarMode::ConflictGuided => choose_cegar_split(
                                qp, &pf, cfg, &item.poly, &theta_c, radius, item.depth, pool,
                                cert_ws, probe_ws,
                            ),
                            CegarMode::CritOnlyBal | CegarMode::CritOnlySw => {
                                choose_crit_only_split(
                                    qp,
                                    &pf,
                                    cfg,
                                    &item.poly,
                                    &theta_c,
                                    radius,
                                    split_hint,
                                    extra_hints,
                                    pool,
                                    cert_ws,
                                    probe_ws,
                                )
                            }
                        })
                        .map(|c| (c, None, None))
                        .or_else(|| {
                            choose_balanced_split(
                                qp,
                                solver,
                                &pf,
                                cfg,
                                &item.poly,
                                &theta_c,
                                radius,
                                item.depth,
                                stagnant_streak,
                                split_hint,
                                extra_hints,
                                online_ws,
                                cert_ws,
                                probe_ws,
                            )
                        });
                    if let Some((choice, c_l, c_r)) = split_opt {
                        let (node_idx, left_poly, right_poly) = self.push_split_node(choice);
                        attach(
                            &mut self.nodes,
                            &mut root_handle,
                            item.parent_node,
                            node_idx as u32,
                        );
                        rem_slots -= 1;
                        let wit_opt = split_hint.and_then(|(w, _, _)| {
                            (w.len() == item.poly.p && w.iter().all(|v| v.is_finite())).then_some(w)
                        });
                        let w_l = wit_opt
                            .filter(|w| contains_point_eft(&left_poly, w))
                            .map(|w| w.to_vec());
                        let w_r = wit_opt
                            .filter(|w| contains_point_eft(&right_poly, w))
                            .map(|w| w.to_vec());
                        queue.push_back(BfsItem {
                            parent_node: Some((node_idx, true)),
                            poly: left_poly,
                            depth: item.depth + 1,
                            stagnant_streak,
                            parent_radius: radius,
                            cached_center: c_l,
                            parent_witness: w_l,
                        });
                        queue.push_back(BfsItem {
                            parent_node: Some((node_idx, false)),
                            poly: right_poly,
                            depth: item.depth + 1,
                            stagnant_streak,
                            parent_radius: radius,
                            cached_center: c_r,
                            parent_witness: w_r,
                        });
                    } else {
                        let handle = self.seal_leaf(
                            qp,
                            solver,
                            pf,
                            sol_is_optimal,
                            &item.poly,
                            &theta_c,
                            item.parent_witness.as_deref(),
                            item.parent_node,
                            item.depth,
                            stagnant_streak,
                            false,
                            cfg,
                            online_ws,
                            cert_ws,
                            probe_ws,
                        );
                        attach(&mut self.nodes, &mut root_handle, item.parent_node, handle);
                    }
                }
            }
        }

        root_handle
    }
}

struct FrontierTask {
    parent_node: usize,
    is_left: bool,
    poly: ParamPolytope,
    depth: u32,
    stagnant_streak: u8,
    parent_radius: f64,
    leaf_budget: usize,
}

struct PendingRefine {
    global_leaf_idx: usize,
    parent_node: (usize, bool),
    poly: ParamPolytope,
    theta_c: Vec<f64>,
    sol_is_optimal: bool,
    depth: u32,
    stagnant_streak: u8,
    need_fine_seal: bool,
}

struct FineSealOut {
    pf: PreFactoredLdlt,
    leaf: CertifiedLeaf,
}

/// Build an adaptive zero-duplication [`ShallowHybridTree`] with offline complexity certification
/// and deduplicated `LDL^T` factor pooling.
pub fn build_hybrid_tree(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    cfg: &HybridTreeConfig,
) -> Result<(ShallowHybridTree, HybridTreeBuildReport), String> {
    let t0 = Instant::now();
    let p = qp.raw.p;
    if p == 0 {
        return Err("parameter dimension p must be >= 1".to_string());
    }
    if p > i16::MAX as usize {
        return Err(format!("parameter dimension p={p} exceeds i16::MAX"));
    }
    if qp.raw.m > u16::MAX as usize {
        return Err(format!("constraint count m={} exceeds u16::MAX", qp.raw.m));
    }
    if cfg.max_leaves == 0 {
        return Err("HybridTreeConfig::max_leaves must be >= 1".to_string());
    }

    let root_poly = ParamPolytope::from_raw(&qp.raw)?;
    let n_threads = if cfg.n_threads == 0 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, 64)
    } else {
        cfg.n_threads.clamp(1, 64)
    };

    // Adapt serial frontier depth to `n_threads` (up to depth 6 = 64 parallel frontier subtrees)
    // while guaranteeing each frontier task keeps >= 2 leaves and >= 1 split level below it.
    let frontier_depth: u32 = if n_threads <= 1 || cfg.max_depth < 3 || cfg.max_leaves < 8 {
        0
    } else {
        let target_d = (n_threads.next_power_of_two().trailing_zeros() + 1).clamp(2, 6);
        let max_by_depth = cfg.max_depth.saturating_sub(1);
        let max_by_leaves = (cfg.max_leaves / 2).ilog2();
        target_d.min(max_by_depth).min(max_by_leaves)
    };

    let mut online_ws = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
    let mut cert_ws = CertWorkspace::new();
    let mut probe_ws = ProbeWorkspace::new(qp);

    if frontier_depth == 0 {
        let mut arena = SubtreeArena::new(p);
        let root_handle = arena.build_bfs(
            qp,
            solver,
            root_poly.clone(),
            0,
            0,
            0.0,
            None,
            None,
            false,
            cfg.max_leaves,
            cfg.max_memory_bytes,
            cfg,
            &mut online_ws,
            &mut cert_ws,
            &mut probe_ws,
        );
        // Ensure root is either node 0 or single leaf 0 with empty `nodes`.
        if (root_handle & LEAF_TAG_BIT) != 0 {
            debug_assert!(arena.nodes.is_empty());
        } else {
            debug_assert_eq!(root_handle, 0);
            repair_conflict_subtrees(
                qp,
                solver,
                &root_poly,
                &mut arena.nodes,
                &mut arena.oblique_normals,
                &mut arena.pool,
                &mut arena.leaves,
                &mut arena.max_depth,
                cfg,
                1,
            );
            cegar_rebuild_conflict_subtrees(
                qp,
                solver,
                &root_poly,
                &mut arena.nodes,
                &mut arena.oblique_normals,
                &mut arena.pool,
                &mut arena.leaves,
                &mut arena.max_depth,
                cfg,
                1,
            );
        }
        return finalize_tree(
            arena.nodes,
            arena.oblique_normals,
            arena.pool.factors,
            arena.leaves,
            arena.max_depth,
            p,
            t0,
        );
    }

    // Serial BFS top-level expansion up to `frontier_depth`, collecting uncertified frontier tasks.
    let mut root_arena = SubtreeArena::new(p);
    let mut frontier: Vec<FrontierTask> = Vec::new();
    let root_handle = root_arena.build_bfs(
        qp,
        solver,
        root_poly.clone(),
        0,
        0,
        0.0,
        Some(frontier_depth),
        Some(&mut frontier),
        false,
        cfg.max_leaves,
        cfg.max_memory_bytes,
        cfg,
        &mut online_ws,
        &mut cert_ws,
        &mut probe_ws,
    );

    if frontier.is_empty() {
        if (root_handle & LEAF_TAG_BIT) == 0 {
            debug_assert_eq!(root_handle, 0);
        }
        return finalize_tree(
            root_arena.nodes,
            root_arena.oblique_normals,
            root_arena.pool.factors,
            root_arena.leaves,
            root_arena.max_depth,
            p,
            t0,
        );
    }

    // Distribute remaining leaf budget evenly across the actual collected frontier tasks.
    let n_tasks = frontier.len();
    let rem_for_frontier = cfg
        .max_leaves
        .saturating_sub(root_arena.leaves.len())
        .max(n_tasks);
    let base_budget = rem_for_frontier / n_tasks;
    let rem_budget = rem_for_frontier % n_tasks;
    for (i, task) in frontier.iter_mut().enumerate() {
        task.leaf_budget = base_budget + usize::from(i < rem_budget);
    }

    // Phase 1: Dynamic work-stealing across frontier tasks with deterministic slot-indexed merging.
    let per_task_mem = (cfg.max_memory_bytes / n_tasks.max(1))
        .max(2 * 1024 * 1024)
        .min(cfg.max_memory_bytes.max(256 * 1024));
    let n_workers = n_threads.min(n_tasks);
    let next_task = AtomicUsize::new(0);
    let results_mu: Mutex<Vec<Option<(SubtreeArena, u32)>>> =
        Mutex::new((0..n_tasks).map(|_| None).collect());
    let worker_ids: Vec<usize> = (0..n_workers).collect();
    run_scoped_batch(worker_ids, |_| {
        let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
        let mut cws = CertWorkspace::new();
        let mut pws = ProbeWorkspace::new(qp);
        loop {
            let ti = next_task.fetch_add(1, Ordering::Relaxed);
            if ti >= n_tasks {
                break;
            }
            let task = &frontier[ti];
            let mut local_arena = SubtreeArena::new(p);
            let sub_root = local_arena.build_bfs(
                qp,
                solver,
                task.poly.clone(),
                task.depth,
                task.stagnant_streak,
                task.parent_radius,
                None,
                None,
                true,
                task.leaf_budget,
                per_task_mem,
                cfg,
                &mut ows,
                &mut cws,
                &mut pws,
            );
            results_mu.lock().expect("frontier results lock")[ti] = Some((local_arena, sub_root));
        }
    });
    let results = results_mu.into_inner().expect("frontier results inner");

    // Deterministically merge Phase 1 frontier arenas into the root tree with global factor
    // deduplication, collecting any budget-capped uncertified leaves for Phase 2 surplus recovery.
    let mut nodes = root_arena.nodes;
    let mut oblique_normals = root_arena.oblique_normals;
    let mut global_pool = root_arena.pool;
    let mut leaves = root_arena.leaves;
    let mut max_depth = root_arena.max_depth;
    let mut pending_refines: Vec<PendingRefine> = Vec::new();

    for (task, res_opt) in frontier.into_iter().zip(results) {
        let (sub, sub_root) = res_opt.expect("frontier worker populated result");
        if sub.max_depth > max_depth {
            max_depth = sub.max_depth;
        }
        let node_off = nodes.len() as u32;
        let plane_off = (oblique_normals.len() / p) as u32;
        let leaf_off = leaves.len() as u32;

        let mut factor_remap = Vec::with_capacity(sub.pool.factors.len());
        for pf in sub.pool.factors {
            factor_remap.push(global_pool.intern(pf));
        }

        oblique_normals.extend_from_slice(&sub.oblique_normals);

        for mut lf in sub.leaves {
            lf.factor_id = factor_remap[lf.factor_id as usize];
            leaves.push(lf);
        }

        let remap_child = |ch: u32| -> u32 {
            if (ch & LEAF_TAG_BIT) != 0 {
                ((ch & !LEAF_TAG_BIT) + leaf_off) | LEAF_TAG_BIT
            } else {
                ch + node_off
            }
        };

        for mut nd in sub.nodes {
            if nd.axis < 0 {
                nd.plane_idx += plane_off;
            }
            nd.left = remap_child(nd.left);
            nd.right = remap_child(nd.right);
            nodes.push(nd);
        }

        let merged_root = remap_child(sub_root);
        if task.is_left {
            nodes[task.parent_node].left = merged_root;
        } else {
            nodes[task.parent_node].right = merged_root;
        }

        for urec in sub.uncertified_records {
            let g_lid = urec.local_leaf_idx + leaf_off as usize;
            let g_parent = match urec.parent_node {
                None => (task.parent_node, task.is_left),
                Some((p_local, il)) => (p_local + node_off as usize, il),
            };
            pending_refines.push(PendingRefine {
                global_leaf_idx: g_lid,
                parent_node: g_parent,
                poly: urec.poly,
                theta_c: urec.theta_c,
                sol_is_optimal: urec.sol_is_optimal,
                depth: urec.depth,
                stagnant_streak: urec.stagnant_streak,
                need_fine_seal: urec.need_fine_seal,
            });
        }
    }

    // Phase 2: Cross-frontier surplus leaf-budget recovery. Reclaims unused slots from easy
    // frontier subtrees and deterministically refines remaining uncertified leaves in parallel,
    // overwriting slot 0 in place so zero orphaned/zombie leaves ever exist.
    const MAX_REFINE_ROUNDS: usize = 8;
    let mut refine_round = 0usize;
    while !pending_refines.is_empty() && refine_round < MAX_REFINE_ROUNDS {
        let surplus = cfg.max_leaves.saturating_sub(leaves.len());
        let cur_mem = nodes.len() * std::mem::size_of::<SplitNode>()
            + oblique_normals.len() * std::mem::size_of::<f64>()
            + leaves.len() * std::mem::size_of::<CertifiedLeaf>()
            + global_pool.bytes;
        if surplus == 0 || cur_mem >= cfg.max_memory_bytes {
            break;
        }
        refine_round += 1;

        pending_refines.sort_by_key(|r| (r.depth, r.global_leaf_idx));
        let k_ref = pending_refines.len().min(surplus);
        let active_batch: Vec<PendingRefine> = pending_refines.drain(..k_ref).collect();

        let base_extra = surplus / k_ref;
        let rem_extra = surplus % k_ref;
        let budgets: Vec<usize> = (0..k_ref)
            .map(|i| 1 + base_extra + usize::from(i < rem_extra))
            .collect();
        let rem_mem = cfg.max_memory_bytes.saturating_sub(cur_mem);
        let per_ref_mem = (rem_mem / k_ref.max(1))
            .max(2 * 1024 * 1024)
            .min(rem_mem.max(256 * 1024));

        let n_workers = n_threads.min(k_ref);
        let next_ref = AtomicUsize::new(0);
        let ref_mu: Mutex<Vec<Option<(SubtreeArena, u32)>>> =
            Mutex::new((0..k_ref).map(|_| None).collect());
        let allow_next_refine = refine_round < MAX_REFINE_ROUNDS;
        let worker_ids: Vec<usize> = (0..n_workers).collect();
        run_scoped_batch(worker_ids, |_| {
            let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
            let mut cws = CertWorkspace::new();
            let mut pws = ProbeWorkspace::new(qp);
            loop {
                let ri = next_ref.fetch_add(1, Ordering::Relaxed);
                if ri >= k_ref {
                    break;
                }
                let rec = &active_batch[ri];
                let bud = budgets[ri];
                let mut local_arena = SubtreeArena::new(p);
                let sub_root = local_arena.build_bfs(
                    qp,
                    solver,
                    rec.poly.clone(),
                    rec.depth,
                    rec.stagnant_streak,
                    0.0,
                    None,
                    None,
                    allow_next_refine,
                    bud,
                    per_ref_mem,
                    cfg,
                    &mut ows,
                    &mut cws,
                    &mut pws,
                );
                ref_mu.lock().expect("refine results lock")[ri] = Some((local_arena, sub_root));
            }
        });
        let ref_results = ref_mu.into_inner().expect("refine results inner");

        let leaves_before_round = leaves.len();
        let mut next_pending: Vec<PendingRefine> = Vec::new();

        for (rec, res_opt) in active_batch.into_iter().zip(ref_results) {
            let (sub, sub_root) = res_opt.expect("refine worker populated result");
            if sub.max_depth > max_depth {
                max_depth = sub.max_depth;
            }
            if sub.leaves.is_empty() {
                continue;
            }
            let node_off = nodes.len() as u32;
            let plane_off = (oblique_normals.len() / p) as u32;
            let extra_leaf_off = leaves.len() as u32;
            let slot0_global = rec.global_leaf_idx as u32;

            let mut factor_remap = Vec::with_capacity(sub.pool.factors.len());
            for pf in sub.pool.factors {
                factor_remap.push(global_pool.intern(pf));
            }
            oblique_normals.extend_from_slice(&sub.oblique_normals);

            let mut leaf_iter = sub.leaves.into_iter();
            let mut first_leaf = leaf_iter.next().expect("checked non-empty");
            first_leaf.factor_id = factor_remap[first_leaf.factor_id as usize];
            leaves[rec.global_leaf_idx] = first_leaf;
            for mut lf in leaf_iter {
                lf.factor_id = factor_remap[lf.factor_id as usize];
                leaves.push(lf);
            }

            let remap_leaf = |local_lid: u32| -> u32 {
                if local_lid == 0 {
                    slot0_global
                } else {
                    extra_leaf_off + (local_lid - 1)
                }
            };
            let remap_child = |ch: u32| -> u32 {
                if (ch & LEAF_TAG_BIT) != 0 {
                    remap_leaf(ch & !LEAF_TAG_BIT) | LEAF_TAG_BIT
                } else {
                    ch + node_off
                }
            };

            for mut nd in sub.nodes {
                if nd.axis < 0 {
                    nd.plane_idx += plane_off;
                }
                nd.left = remap_child(nd.left);
                nd.right = remap_child(nd.right);
                nodes.push(nd);
            }

            let merged_root = remap_child(sub_root);
            let (p_node, is_left) = rec.parent_node;
            if is_left {
                nodes[p_node].left = merged_root;
            } else {
                nodes[p_node].right = merged_root;
            }

            for urec in sub.uncertified_records {
                let g_lid = remap_leaf(urec.local_leaf_idx as u32) as usize;
                let g_parent = match urec.parent_node {
                    None => rec.parent_node,
                    Some((p_local, il)) => (p_local + node_off as usize, il),
                };
                next_pending.push(PendingRefine {
                    global_leaf_idx: g_lid,
                    parent_node: g_parent,
                    poly: urec.poly,
                    theta_c: urec.theta_c,
                    sol_is_optimal: urec.sol_is_optimal,
                    depth: urec.depth,
                    stagnant_streak: urec.stagnant_streak,
                    need_fine_seal: urec.need_fine_seal,
                });
            }
        }

        pending_refines.extend(next_pending);
        if leaves.len() == leaves_before_round {
            break;
        }
    }

    // Unified post-Phase-2 fine-sealing pass: run exactly one pre-probe-gated `1x` seal in
    // parallel across final uncertified leaves whose lightweight seal hit `StatesExceeded`
    // (0-LP skip for `BudgetExceeded` leaves where extra DFS states cannot change the verdict).
    let large_tree_global = cfg.max_leaves > 8_192 || p > 8;
    pending_refines.retain(|r| {
        r.need_fine_seal
            && !(large_tree_global && r.depth.saturating_add(1) >= cfg.max_depth)
            && r.global_leaf_idx < leaves.len()
            && !leaves[r.global_leaf_idx].certified
    });
    pending_refines.sort_by_key(|r| r.global_leaf_idx);
    pending_refines.dedup_by_key(|r| r.global_leaf_idx);

    if !pending_refines.is_empty() {
        let n_seal = pending_refines.len();
        let mut seal_results: Vec<Option<FineSealOut>> = (0..n_seal).map(|_| None).collect();
        let n_workers = n_threads.min(n_seal);
        let chunk_sz = n_seal.div_ceil(n_workers);
        let mut seal_chunks: Vec<(&[PendingRefine], &mut [Option<FineSealOut>])> =
            Vec::with_capacity(n_workers);
        let mut rem_res = seal_results.as_mut_slice();
        let mut idx = 0usize;
        while idx < n_seal {
            let take = chunk_sz.min(n_seal - idx);
            let (rh, rt) = rem_res.split_at_mut(take);
            seal_chunks.push((&pending_refines[idx..idx + take], rh));
            rem_res = rt;
            idx += take;
        }

        let leaves_ref: &[CertifiedLeaf] = &leaves;
        let factors_ref: &[PreFactoredLdlt] = &global_pool.factors;
        run_scoped_batch(seal_chunks, |(rec_slice, out_slice)| {
            let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
            let mut cws = CertWorkspace::new();
            let mut pws = ProbeWorkspace::new(qp);
            for (rec, out_slot) in rec_slice.iter().zip(out_slice.iter_mut()) {
                let fid = leaves_ref[rec.global_leaf_idx].factor_id as usize;
                let init_pf = factors_ref[fid].clone();
                let sealed = seal_leaf_with_probe_gate(
                    qp,
                    solver,
                    init_pf,
                    rec.sol_is_optimal,
                    &rec.poly,
                    &rec.theta_c,
                    None,
                    false,
                    n_seal <= 128 && qp.raw.p <= 8,
                    cfg,
                    &mut ows,
                    &mut cws,
                    &mut pws,
                );
                if !sealed.is_uncertified {
                    *out_slot = Some(FineSealOut {
                        pf: sealed.pf,
                        leaf: sealed.leaf,
                    });
                }
            }
        });

        for (rec, res_opt) in pending_refines.into_iter().zip(seal_results) {
            if let Some(mut sealed) = res_opt {
                sealed.leaf.factor_id = global_pool.intern(sealed.pf);
                leaves[rec.global_leaf_idx] = sealed.leaf;
            }
        }
    }

    if !nodes.is_empty() {
        repair_conflict_subtrees(
            qp,
            solver,
            &root_poly,
            &mut nodes,
            &mut oblique_normals,
            &mut global_pool,
            &mut leaves,
            &mut max_depth,
            cfg,
            n_threads,
        );
        cegar_rebuild_conflict_subtrees(
            qp,
            solver,
            &root_poly,
            &mut nodes,
            &mut oblique_normals,
            &mut global_pool,
            &mut leaves,
            &mut max_depth,
            cfg,
            n_threads,
        );
    }

    finalize_tree(
        nodes,
        oblique_normals,
        global_pool.factors,
        leaves,
        max_depth,
        p,
        t0,
    )
}

struct ConflictAncestor {
    node_idx: usize,
    parent_node: Option<(usize, bool)>,
    poly: ParamPolytope,
    cur_unc: usize,
    cur_leaves: usize,
    failed_leaves: Vec<(ParamPolytope, u32)>,
}

/// Walk the live tree from root `0` carrying exact polytopes, returning `(total_unc, total_live,
/// conflict_ancestors_at_target_depth)`.
fn collect_conflict_ancestors(
    nodes: &[SplitNode],
    oblique_normals: &[f64],
    leaves: &[CertifiedLeaf],
    root_poly: &ParamPolytope,
    target_depth: u32,
) -> (usize, usize, Vec<ConflictAncestor>) {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        nodes: &[SplitNode],
        oblique_normals: &[f64],
        leaves: &[CertifiedLeaf],
        handle: u32,
        parent_node: Option<(usize, bool)>,
        poly: ParamPolytope,
        depth: u32,
        target_depth: u32,
        out: &mut Vec<ConflictAncestor>,
    ) -> (usize, usize, Vec<(ParamPolytope, u32)>) {
        if (handle & LEAF_TAG_BIT) != 0 {
            let lid = (handle & !LEAF_TAG_BIT) as usize;
            let lf = leaves[lid];
            return if lf.certified {
                (0, 1, Vec::new())
            } else {
                (1, 1, vec![(poly, lf.factor_id)])
            };
        }
        let nidx = handle as usize;
        let nd = nodes[nidx];
        let p = poly.p;
        let split_res = if nd.axis >= 0 {
            poly.split_axis(nd.axis as usize, nd.thresh)
        } else {
            let off = (nd.plane_idx as usize) * p;
            poly.split_oblique_outward(&oblique_normals[off..off + p], nd.thresh)
        };
        let Some((pl, pr)) = split_res else {
            return (0, 0, Vec::new());
        };
        let (ul, ll, mut fl) = walk(
            nodes,
            oblique_normals,
            leaves,
            nd.left,
            Some((nidx, true)),
            pl,
            depth + 1,
            target_depth,
            out,
        );
        let (ur, lr, mut fr) = walk(
            nodes,
            oblique_normals,
            leaves,
            nd.right,
            Some((nidx, false)),
            pr,
            depth + 1,
            target_depth,
            out,
        );
        let unc = ul + ur;
        let live = ll + lr;
        if fl.len() < 16 {
            for item in fr.drain(..) {
                if fl.len() < 16 {
                    fl.push(item);
                }
            }
        }
        if depth == target_depth && unc > 0 {
            out.push(ConflictAncestor {
                node_idx: nidx,
                parent_node,
                poly,
                cur_unc: unc,
                cur_leaves: live,
                failed_leaves: fl.clone(),
            });
        }
        (unc, live, fl)
    }

    let mut out = Vec::new();
    let (tot_unc, tot_live, _) = walk(
        nodes,
        oblique_normals,
        leaves,
        0,
        None,
        root_poly.clone(),
        0,
        target_depth,
        &mut out,
    );
    (tot_unc, tot_live, out)
}

/// Rebuild compact, zero-orphan `(nodes, oblique_normals, factors, leaves)` reachable from root `0`.
fn compact_tree(
    nodes: &mut Vec<SplitNode>,
    oblique_normals: &mut Vec<f64>,
    pool: &mut LocalFactorPool,
    leaves: &mut Vec<CertifiedLeaf>,
    max_depth: &mut u32,
    p: usize,
) {
    if nodes.is_empty() {
        return;
    }
    let old_nodes = std::mem::take(nodes);
    let old_normals = std::mem::take(oblique_normals);
    let old_factors = std::mem::take(&mut pool.factors);
    pool.map.clear();
    pool.bytes = 0;
    let old_leaves = std::mem::take(leaves);
    let mut new_max_d = 0u32;

    #[allow(clippy::too_many_arguments)]
    fn copy_sub(
        handle: u32,
        depth: u32,
        p: usize,
        old_nodes: &[SplitNode],
        old_normals: &[f64],
        old_factors: &[PreFactoredLdlt],
        old_leaves: &[CertifiedLeaf],
        nodes: &mut Vec<SplitNode>,
        oblique_normals: &mut Vec<f64>,
        pool: &mut LocalFactorPool,
        leaves: &mut Vec<CertifiedLeaf>,
        new_max_d: &mut u32,
    ) -> u32 {
        if (handle & LEAF_TAG_BIT) != 0 {
            if depth > *new_max_d {
                *new_max_d = depth;
            }
            let mut lf = old_leaves[(handle & !LEAF_TAG_BIT) as usize];
            lf.factor_id = pool.intern(old_factors[lf.factor_id as usize].clone());
            let new_lid = leaves.len() as u32;
            leaves.push(lf);
            return new_lid | LEAF_TAG_BIT;
        }
        let nd = old_nodes[handle as usize];
        let new_idx = nodes.len();
        let new_pidx = if nd.axis < 0 {
            let off = (nd.plane_idx as usize) * p;
            let pidx = (oblique_normals.len() / p) as u32;
            oblique_normals.extend_from_slice(&old_normals[off..off + p]);
            pidx
        } else {
            0
        };
        nodes.push(SplitNode {
            axis: nd.axis,
            plane_idx: new_pidx,
            thresh: nd.thresh,
            left: 0,
            right: 0,
        });
        let nl = copy_sub(
            nd.left,
            depth + 1,
            p,
            old_nodes,
            old_normals,
            old_factors,
            old_leaves,
            nodes,
            oblique_normals,
            pool,
            leaves,
            new_max_d,
        );
        let nr = copy_sub(
            nd.right,
            depth + 1,
            p,
            old_nodes,
            old_normals,
            old_factors,
            old_leaves,
            nodes,
            oblique_normals,
            pool,
            leaves,
            new_max_d,
        );
        nodes[new_idx].left = nl;
        nodes[new_idx].right = nr;
        new_idx as u32
    }

    let _ = copy_sub(
        0,
        0,
        p,
        &old_nodes,
        &old_normals,
        &old_factors,
        &old_leaves,
        nodes,
        oblique_normals,
        pool,
        leaves,
        &mut new_max_d,
    );
    *max_depth = new_max_d;
}

#[inline]
fn raw_tree_bytes(
    nodes: &[SplitNode],
    oblique_normals: &[f64],
    pool: &LocalFactorPool,
    leaves: &[CertifiedLeaf],
) -> usize {
    std::mem::size_of_val(nodes)
        + std::mem::size_of_val(oblique_normals)
        + std::mem::size_of_val(leaves)
        + pool.bytes
}

/// Try alternative conflict-driven splits for one failing ancestor at `target_depth` (`rem =
/// max_depth - target_depth`), returning a strictly improved replacement `(SplitChoice,
/// left_arena, left_root, right_arena, right_root, new_unc)` if found.
#[allow(clippy::too_many_arguments)]
fn repair_one_ancestor(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    anc: &ConflictAncestor,
    cur_node: SplitNode,
    cur_oblique_normals: &[f64],
    factors: &[PreFactoredLdlt],
    target_depth: u32,
    rem: u32,
    extra_leaf_slack: usize,
    sub_mem_budget: usize,
    allow_inner_rem: u32,
    fast_only: bool,
    cfg: &HybridTreeConfig,
    ows: &mut OnlineWorkspace,
    cws: &mut CertWorkspace,
    pws: &mut ProbeWorkspace,
) -> Option<(SplitChoice, SubtreeArena, u32, SubtreeArena, u32, usize)> {
    let poly = &anc.poly;
    let p = poly.p;
    let is_same_as_cur = |ch: &SplitChoice| -> bool {
        match ch {
            SplitChoice::Axis { axis, thresh, .. } => {
                i32::from(cur_node.axis) == (*axis as i32)
                    && (cur_node.thresh - *thresh).abs() <= 1e-9 * (1.0 + thresh.abs())
            }
            SplitChoice::Oblique { normal, rhs, .. } => {
                if cur_node.axis >= 0 {
                    return false;
                }
                let off = (cur_node.plane_idx as usize) * p;
                if off + p > cur_oblique_normals.len() {
                    return false;
                }
                let cn = &cur_oblique_normals[off..off + p];
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(normal[j], cn[j], dot);
                }
                if dot.abs() > 0.9999 {
                    let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
                    (*rhs - sgn * cur_node.thresh).abs()
                        <= 1e-7 * (1.0 + rhs.abs() + cur_node.thresh.abs())
                } else {
                    false
                }
            }
        }
    };
    let (theta_c, parent_r) =
        find_polytope_center(poly, cws).unwrap_or_else(|| (poly.box_center(), 0.0));
    let pf_self = quick_child_seed(qp, &theta_c, pws);

    // 1. Harvest exact conflict hyperplanes from failed descendant leaves + exact CR facets of
    //    both `W_center` (`pf_self`) and `W_wit` (`witness_theta` optimal active set), prioritizing
    //    planes that strictly separate `theta_c` from a real `BudgetExceeded` witness.
    let mut raw_planes: Vec<(Vec<f64>, f64, bool)> = Vec::with_capacity(32);
    let mut witnesses: Vec<Vec<f64>> = Vec::with_capacity(4);
    let push_plane =
        |raw_planes: &mut Vec<(Vec<f64>, f64, bool)>, a: &[f64], b: f64, is_fb: bool| {
            if a.len() != p || !b.is_finite() {
                return;
            }
            let Some((u, ub)) = normalize_unit_plane(a, b) else {
                return;
            };
            for (eu, eub, e_fb) in raw_planes.iter_mut() {
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(u[j], eu[j], dot);
                }
                if dot.abs() > 0.9999 {
                    let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
                    if (ub - sgn * *eub).abs() <= 1e-6 * (1.0 + ub.abs() + eub.abs()) {
                        if is_fb {
                            *e_fb = true;
                        }
                        return;
                    }
                }
            }
            raw_planes.push((u, ub, is_fb));
        };

    if cfg.allow_oblique_splits {
        for (fpoly, fid) in anc.failed_leaves.iter().take(3) {
            if let Some(fpf) = factors.get(*fid as usize) {
                match certify_leaf_polytope(qp, fpf, fpoly, cfg.target_max_iters, 256, cws) {
                    CertOutcome::BudgetExceeded {
                        witness_theta,
                        split_normal,
                        split_rhs,
                        extra_hints,
                    }
                    | CertOutcome::StatesExceeded {
                        witness_theta,
                        split_normal,
                        split_rhs,
                        extra_hints,
                    } => {
                        if witness_theta.len() == p && witness_theta.iter().all(|v| v.is_finite()) {
                            witnesses.push(witness_theta);
                        }
                        push_plane(&mut raw_planes, &split_normal, split_rhs, true);
                        for (ha, hb) in extra_hints.into_iter().take(4) {
                            push_plane(&mut raw_planes, &ha, hb, true);
                        }
                    }
                    _ => {}
                }
            }
        }
        if witnesses.is_empty() {
            match certify_leaf_polytope(qp, &pf_self, poly, cfg.target_max_iters, 256, cws) {
                CertOutcome::BudgetExceeded {
                    witness_theta,
                    split_normal,
                    split_rhs,
                    extra_hints,
                }
                | CertOutcome::StatesExceeded {
                    witness_theta,
                    split_normal,
                    split_rhs,
                    extra_hints,
                } => {
                    if witness_theta.len() == p && witness_theta.iter().all(|v| v.is_finite()) {
                        witnesses.push(witness_theta);
                    }
                    push_plane(&mut raw_planes, &split_normal, split_rhs, true);
                    for (ha, hb) in extra_hints.into_iter().take(4) {
                        push_plane(&mut raw_planes, &ha, hb, true);
                    }
                }
                _ => {}
            }
        }
        // Exact mpQP CR boundary hyperplanes of `W_wit` (`lam_r(theta) = 0` active on `W_wit`
        // and `s_j(theta) = 0` inactive on `W_wit`) plus `W_center` (`pf_self`).
        let mut sw_hints = Vec::new();
        for w in witnesses.iter().take(3) {
            let pf_w = quick_child_seed(qp, w, pws);
            if pf_w.act != pf_self.act {
                let mut w_hints = Vec::new();
                let _ = count_switching_and_hints(qp, &pf_w, poly, None, Some(&mut w_hints));
                for (ha, hb) in w_hints {
                    let sep = normalize_unit_plane(&ha, hb).is_some_and(|(u, ub)| {
                        let mut dc = -ub;
                        let mut dw = -ub;
                        for j in 0..p {
                            dc = fmadd(u[j], theta_c[j], dc);
                            dw = fmadd(u[j], w[j], dw);
                        }
                        dc * dw < -1e-12
                    });
                    push_plane(&mut raw_planes, &ha, hb, sep);
                    if raw_planes.len() >= 32 {
                        break;
                    }
                }
            }
        }
        let _ = count_switching_and_hints(qp, &pf_self, poly, None, Some(&mut sw_hints));
        for (fpoly, _) in anc.failed_leaves.iter().take(2) {
            let fc = find_polytope_center(fpoly, cws)
                .map(|(c, _)| c)
                .unwrap_or_else(|| fpoly.box_center());
            let pf_f = quick_child_seed(qp, &fc, pws);
            if pf_f.act != pf_self.act {
                let _ = count_switching_and_hints(qp, &pf_f, poly, None, Some(&mut sw_hints));
            }
        }
        for (ha, hb) in sw_hints {
            let sep = witnesses.iter().any(|w| {
                normalize_unit_plane(&ha, hb).is_some_and(|(u, ub)| {
                    let mut dc = -ub;
                    let mut dw = -ub;
                    for j in 0..p {
                        dc = fmadd(u[j], theta_c[j], dc);
                        dw = fmadd(u[j], w[j], dw);
                    }
                    dc * dw < -1e-12
                })
            });
            push_plane(&mut raw_planes, &ha, hb, sep);
            if raw_planes.len() >= 36 {
                break;
            }
        }
    }

    // 2. Build valid split candidates: conflict/switching planes + all `p` true-midpoint axes
    //    (plus 0.33 / 0.67 axis cuts at `rem == 1`).
    let dir_ready = pws.dir_lp.prepare(poly);
    let mut cands: Vec<(SplitChoice, Vec<f64>, Vec<f64>, bool)> = Vec::with_capacity(28);
    let min_r = if rem == 1 {
        1e-12
    } else {
        (0.02 * parent_r).max(1e-12)
    };

    if cfg.allow_oblique_splits && dir_ready {
        let mut scored_p: Vec<(Vec<f64>, f64, bool, f64)> = Vec::with_capacity(raw_planes.len());
        for (u, ub, is_fb) in raw_planes {
            if let Some(bal) = plane_support_balance(poly, &u, ub, &mut pws.dir_lp) {
                if bal >= 1e-4 && (rem == 1 || is_fb || bal >= 0.04) {
                    scored_p.push((u, ub, is_fb, bal));
                }
            }
        }
        scored_p.sort_by(|a, b| {
            let sa = a.3 + if a.2 { 0.25 } else { 0.0 };
            let sb = b.3 + if b.2 { 0.25 } else { 0.0 };
            sb.total_cmp(&sa)
        });
        for (u, ub, is_fb, _) in scored_p.into_iter().take(if rem == 1 { 14 } else { 10 }) {
            let mut n_inf = 0.0f64;
            for &v in &u {
                n_inf = n_inf.max(v.abs());
            }
            let axis_tol = 1e-12 * n_inf;
            let mut s_ax: Option<usize> = None;
            let mut multi = false;
            for (j, &v) in u.iter().enumerate() {
                if v.abs() > axis_tol {
                    if s_ax.is_none() {
                        s_ax = Some(j);
                    } else {
                        multi = true;
                        break;
                    }
                }
            }
            if !multi {
                if let Some(ax) = s_ax {
                    let th = ub / u[ax];
                    if let Some((pl, pr)) = poly.split_axis(ax, th) {
                        if let (Some((cl, rl)), Some((cr, rr))) = (
                            find_polytope_center(&pl, cws),
                            find_polytope_center(&pr, cws),
                        ) {
                            if rl >= min_r && rr >= min_r {
                                cands.push((
                                    SplitChoice::Axis {
                                        axis: ax,
                                        thresh: th,
                                        left: pl,
                                        right: pr,
                                    },
                                    cl,
                                    cr,
                                    is_fb,
                                ));
                            }
                        }
                    }
                }
            } else if let Some((pl, pr)) = poly.split_oblique_outward(&u, ub) {
                if let (Some((cl, rl)), Some((cr, rr))) = (
                    find_polytope_center(&pl, cws),
                    find_polytope_center(&pr, cws),
                ) {
                    if rl >= min_r && rr >= min_r {
                        cands.push((
                            SplitChoice::Oblique {
                                normal: u,
                                rhs: ub,
                                left: pl,
                                right: pr,
                            },
                            cl,
                            cr,
                            is_fb,
                        ));
                    }
                }
            }
        }
    }

    let use_true_proj = !poly.b_rhs.is_empty() && dir_ready && p <= STACK_LP_MAX_D;
    let fracs: &[f64] = &[0.50, 0.25, 0.75];
    for ax in 0..p {
        let (x_min, x_max) = if use_true_proj {
            pws.dir_lp
                .axis_support_range(poly, ax)
                .unwrap_or((poly.lo[ax], poly.hi[ax]))
        } else {
            (poly.lo[ax], poly.hi[ax])
        };
        let span = x_max - x_min;
        let mag = x_min.abs().max(x_max.abs()).max(1e-30);
        if !(span.is_finite() && span > 64.0 * f64::EPSILON * mag) {
            continue;
        }
        for &frac in fracs {
            let th = x_min + frac * span;
            if let Some((pl, pr)) = poly.split_axis(ax, th) {
                let centers = if poly.b_rhs.is_empty() {
                    Some((pl.box_center(), pr.box_center()))
                } else {
                    match (
                        find_polytope_center(&pl, cws),
                        find_polytope_center(&pr, cws),
                    ) {
                        (Some((cl, rl)), Some((cr, rr))) if rl >= min_r && rr >= min_r => {
                            Some((cl, cr))
                        }
                        _ => None,
                    }
                };
                if let Some((cl, cr)) = centers {
                    cands.push((
                        SplitChoice::Axis {
                            axis: ax,
                            thresh: th,
                            left: pl,
                            right: pr,
                        },
                        cl,
                        cr,
                        false,
                    ));
                }
            }
        }
    }

    if cands.is_empty() {
        return None;
    }

    // 3. Filter out the already-existing failed split, score remaining candidates via anti-comb
    //    0-LP switching count + `probe_max_iters_fast`, and guarantee widest-axis coverage at
    //    `rem >= 2` so unsplit wide dimensions are always explored.
    let mut widest_ax_idx: Option<(usize, f64)> = None;
    let mut second_ax_idx: Option<(usize, f64)> = None;
    let mut ranked: Vec<(usize, u8, u32, usize, usize, f64)> = Vec::with_capacity(cands.len());
    for (idx, (ch, cl, cr, is_fb)) in cands.iter().enumerate() {
        if is_same_as_cur(ch) {
            continue;
        }
        if let SplitChoice::Axis { axis, .. } = ch {
            let root_sp = (qp.raw.thmax[*axis] - qp.raw.thmin[*axis]).abs().max(1e-12);
            let sp = (poly.hi[*axis] - poly.lo[*axis]) / root_sp;
            if widest_ax_idx.is_none_or(|(_, s)| sp > s) {
                second_ax_idx = widest_ax_idx;
                widest_ax_idx = Some((idx, sp));
            } else if second_ax_idx.is_none_or(|(_, s)| sp > s) {
                second_ax_idx = Some((idx, sp));
            }
        }
        let (pl, pr) = match ch {
            SplitChoice::Axis { left, right, .. } | SplitChoice::Oblique { left, right, .. } => {
                (left, right)
            }
        };
        let pf_l = quick_child_seed(qp, cl, pws);
        let pf_r = quick_child_seed(qp, cr, pws);
        let (sw_l, v_l) = count_switching_and_hints(qp, &pf_l, pl, None, None);
        let (sw_r, v_r) = count_switching_and_hints(qp, &pf_r, pr, None, None);
        let (fl, itl) = probe_max_iters_fast(qp, &pf_l, pl, cl, cfg.target_max_iters, pws);
        let (fr, itr) = probe_max_iters_fast(qp, &pf_r, pr, cr, cfg.target_max_iters, pws);
        let pfail = u8::from(fl) + u8::from(fr);
        let tier = if rem >= 3 { u8::from(pfail > 0) } else { pfail };
        let it_key = if pfail == 0 {
            itl.max(itr)
        } else {
            cfg.target_max_iters.saturating_add(1)
        };
        let fb_bonus = usize::from(*is_fb);
        ranked.push((
            idx,
            tier,
            it_key,
            sw_l.max(sw_r).saturating_sub(fb_bonus),
            sw_l + sw_r,
            v_l + v_r,
        ));
    }
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.5.total_cmp(&b.5))
    });

    let max_trials = match rem {
        1 => {
            if fast_only {
                8
            } else {
                12
            }
        }
        2 => 5,
        _ => 3,
    };
    let mut trial_indices: Vec<usize> = Vec::with_capacity(max_trials + 2);
    let is_near_dup_choice = |a_idx: usize, b_idx: usize| -> bool {
        match (&cands[a_idx].0, &cands[b_idx].0) {
            (
                SplitChoice::Axis {
                    axis: ax1,
                    thresh: t1,
                    ..
                },
                SplitChoice::Axis {
                    axis: ax2,
                    thresh: t2,
                    ..
                },
            ) => rem >= 2 && ax1 == ax2 && (t1 - t2).abs() <= 0.1 * (poly.hi[*ax1] - poly.lo[*ax1]),
            (
                SplitChoice::Oblique {
                    normal: n1,
                    rhs: r1,
                    ..
                },
                SplitChoice::Oblique {
                    normal: n2,
                    rhs: r2,
                    ..
                },
            ) => {
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(n1[j], n2[j], dot);
                }
                dot.abs() > 0.99 && (r1 - dot.signum() * r2).abs() <= 1e-2 * (1.0 + r1.abs())
            }
            _ => false,
        }
    };
    // Ensure balanced family coverage (CR/oblique conflict planes + axis quartiles) within `max_trials`.
    let ob_quota = if rem == 1 {
        max_trials / 2
    } else if rem == 2 {
        3
    } else {
        1
    };
    let ax_quota = max_trials.saturating_sub(ob_quota);
    let mut n_ob = 0usize;
    let mut n_ax = 0usize;
    for &(idx, _, _, _, _, _) in &ranked {
        if trial_indices.len() >= max_trials {
            break;
        }
        let is_ob = matches!(cands[idx].0, SplitChoice::Oblique { .. });
        if is_ob && n_ob >= ob_quota {
            continue;
        }
        if !is_ob && n_ax >= ax_quota {
            continue;
        }
        if trial_indices.iter().any(|&e| is_near_dup_choice(idx, e)) {
            continue;
        }
        trial_indices.push(idx);
        if is_ob {
            n_ob += 1;
        } else {
            n_ax += 1;
        }
    }
    for &(idx, _, _, _, _, _) in &ranked {
        if trial_indices.len() >= max_trials {
            break;
        }
        if !trial_indices.contains(&idx)
            && !trial_indices.iter().any(|&e| is_near_dup_choice(idx, e))
        {
            trial_indices.push(idx);
        }
    }
    if rem == 2 && trial_indices.len() < max_trials {
        for (ax_i, _) in [widest_ax_idx, second_ax_idx].into_iter().flatten() {
            if trial_indices.len() >= max_trials {
                break;
            }
            if !trial_indices.contains(&ax_i) {
                trial_indices.push(ax_i);
            }
        }
    }
    let max_sub_leaves = (anc.cur_leaves + extra_leaf_slack).min(1usize << rem.min(10));
    let mut best_unc = anc.cur_unc;
    let mut best_out: Option<(SplitChoice, SubtreeArena, u32, SubtreeArena, u32, usize)> = None;

    // At `rem == 1`, run a fast center-seed certification screen across top candidates first so
    // easy splits certify in microseconds without running CEGIS on every candidate.
    if rem == 1 {
        let fast_states = cfg.max_cert_states_per_leaf.clamp(256, 512);
        for &idx in &trial_indices {
            let (ch, cl, cr, _) = &cands[idx];
            let (pl, pr) = match ch {
                SplitChoice::Axis { left, right, .. }
                | SplitChoice::Oblique { left, right, .. } => (left, right),
            };
            let pf_l = quick_child_seed(qp, cl, pws);
            let out_l =
                certify_leaf_polytope(qp, &pf_l, pl, cfg.target_max_iters, fast_states, cws);
            let CertOutcome::Certified {
                max_iters: it_l,
                max_k: k_l,
                fast_accept_guaranteed: fa_l,
                ..
            } = out_l
            else {
                continue;
            };
            let pf_r = quick_child_seed(qp, cr, pws);
            let out_r =
                certify_leaf_polytope(qp, &pf_r, pr, cfg.target_max_iters, fast_states, cws);
            if let CertOutcome::Certified {
                max_iters: it_r,
                max_k: k_r,
                fast_accept_guaranteed: fa_r,
                ..
            } = out_r
            {
                let mut al = SubtreeArena::new(p);
                let fid_l = al.pool.intern(pf_l);
                let rl = al.push_leaf(
                    CertifiedLeaf {
                        factor_id: fid_l,
                        certified: true,
                        fast_accept_guaranteed: fa_l,
                        includes_traversal_flops: false,
                        certified_max_k: k_l,
                        certified_max_iters: it_l,
                        certified_max_flops: flops_for_cert_leaf_solve(
                            qp,
                            k_l as usize,
                            it_l,
                            fa_l,
                        ),
                    },
                    target_depth + 1,
                );
                let mut ar = SubtreeArena::new(p);
                let fid_r = ar.pool.intern(pf_r);
                let rr = ar.push_leaf(
                    CertifiedLeaf {
                        factor_id: fid_r,
                        certified: true,
                        fast_accept_guaranteed: fa_r,
                        includes_traversal_flops: false,
                        certified_max_k: k_r,
                        certified_max_iters: it_r,
                        certified_max_flops: flops_for_cert_leaf_solve(
                            qp,
                            k_r as usize,
                            it_r,
                            fa_r,
                        ),
                    },
                    target_depth + 1,
                );
                let ch_clone = match ch {
                    SplitChoice::Axis {
                        axis,
                        thresh,
                        left,
                        right,
                    } => SplitChoice::Axis {
                        axis: *axis,
                        thresh: *thresh,
                        left: left.clone(),
                        right: right.clone(),
                    },
                    SplitChoice::Oblique {
                        normal,
                        rhs,
                        left,
                        right,
                    } => SplitChoice::Oblique {
                        normal: normal.clone(),
                        rhs: *rhs,
                        left: left.clone(),
                        right: right.clone(),
                    },
                };
                return Some((ch_clone, al, rl, ar, rr, 0));
            }
        }
    }

    if rem == 1 && fast_only {
        return None;
    }

    let cegis_limit = if rem == 1 {
        trial_indices.len().min(4)
    } else {
        trial_indices.len()
    };
    for &idx in trial_indices.iter().take(cegis_limit) {
        let (ch, cl, cr, _) = &cands[idx];
        let (pl, pr) = match ch {
            SplitChoice::Axis { left, right, .. } | SplitChoice::Oblique { left, right, .. } => {
                (left, right)
            }
        };

        if rem == 1 {
            let pf_l = quick_child_seed(qp, cl, pws);
            let s_l = seal_leaf_with_probe_gate(
                qp,
                solver,
                pf_l,
                true,
                pl,
                cl,
                None,
                false,
                qp.raw.p <= 8,
                cfg,
                ows,
                cws,
                pws,
            );
            let u_l = usize::from(s_l.is_uncertified);
            if u_l >= best_unc {
                continue;
            }
            let pf_r = quick_child_seed(qp, cr, pws);
            let s_r = seal_leaf_with_probe_gate(
                qp,
                solver,
                pf_r,
                true,
                pr,
                cr,
                None,
                false,
                qp.raw.p <= 8,
                cfg,
                ows,
                cws,
                pws,
            );
            let u_tot = u_l + usize::from(s_r.is_uncertified);
            if u_tot < best_unc {
                let mut al = SubtreeArena::new(p);
                let mut lf_l = s_l.leaf;
                lf_l.factor_id = al.pool.intern(s_l.pf);
                let rl = al.push_leaf(lf_l, target_depth + 1);
                let mut ar = SubtreeArena::new(p);
                let mut lf_r = s_r.leaf;
                lf_r.factor_id = ar.pool.intern(s_r.pf);
                let rr = ar.push_leaf(lf_r, target_depth + 1);
                let ch_clone = match ch {
                    SplitChoice::Axis {
                        axis,
                        thresh,
                        left,
                        right,
                    } => SplitChoice::Axis {
                        axis: *axis,
                        thresh: *thresh,
                        left: left.clone(),
                        right: right.clone(),
                    },
                    SplitChoice::Oblique {
                        normal,
                        rhs,
                        left,
                        right,
                    } => SplitChoice::Oblique {
                        normal: normal.clone(),
                        rhs: *rhs,
                        left: left.clone(),
                        right: right.clone(),
                    },
                };
                best_unc = u_tot;
                best_out = Some((ch_clone, al, rl, ar, rr, u_tot));
                if best_unc == 0 {
                    break;
                }
            }
        } else {
            let half_bud = (max_sub_leaves / 2).max(1);
            let half_mem = (sub_mem_budget / 2).max(64 * 1024).min(sub_mem_budget);
            let mut al = SubtreeArena::new(p);
            let rl = al.build_bfs(
                qp,
                solver,
                pl.clone(),
                target_depth + 1,
                0,
                parent_r,
                None,
                None,
                false,
                half_bud,
                half_mem,
                cfg,
                ows,
                cws,
                pws,
            );
            let mut u_l = al.leaves.iter().filter(|l| !l.certified).count();
            // Bounded single-leaf `rem == 1` local rescue (strictly non-recursive for `rem >= 3`)
            // when a trial child leaves exactly 1 uncertified leaf.
            if allow_inner_rem >= 1 && u_l == 1 && !al.nodes.is_empty() && rl == 0 {
                let mut sub_d = al.max_depth;
                repair_arena_bottom_up(
                    qp,
                    solver,
                    pl,
                    &mut al,
                    &mut sub_d,
                    target_depth + 1,
                    1,
                    true,
                    half_bud,
                    half_mem,
                    cfg,
                    ows,
                    cws,
                    pws,
                );
                u_l = al.leaves.iter().filter(|l| !l.certified).count();
            }
            if u_l >= best_unc {
                continue;
            }
            let right_bud = max_sub_leaves.saturating_sub(al.leaves.len()).max(1);
            let right_mem = sub_mem_budget
                .saturating_sub(al.estimated_bytes(0))
                .max(64 * 1024)
                .min(sub_mem_budget);
            let mut ar = SubtreeArena::new(p);
            let rr = ar.build_bfs(
                qp,
                solver,
                pr.clone(),
                target_depth + 1,
                0,
                parent_r,
                None,
                None,
                false,
                right_bud,
                right_mem,
                cfg,
                ows,
                cws,
                pws,
            );
            let mut u_r = ar.leaves.iter().filter(|l| !l.certified).count();
            if allow_inner_rem >= 1
                && u_r == 1
                && u_l + u_r <= best_unc
                && !ar.nodes.is_empty()
                && rr == 0
            {
                let mut sub_d = ar.max_depth;
                repair_arena_bottom_up(
                    qp,
                    solver,
                    pr,
                    &mut ar,
                    &mut sub_d,
                    target_depth + 1,
                    1,
                    true,
                    right_bud,
                    right_mem,
                    cfg,
                    ows,
                    cws,
                    pws,
                );
                u_r = ar.leaves.iter().filter(|l| !l.certified).count();
            }
            let u_tot = u_l + u_r;
            if u_tot < best_unc
                && al.leaves.len() + ar.leaves.len() <= max_sub_leaves
                && al.estimated_bytes(0).saturating_add(ar.estimated_bytes(0)) <= sub_mem_budget
            {
                let ch_clone = match ch {
                    SplitChoice::Axis {
                        axis,
                        thresh,
                        left,
                        right,
                    } => SplitChoice::Axis {
                        axis: *axis,
                        thresh: *thresh,
                        left: left.clone(),
                        right: right.clone(),
                    },
                    SplitChoice::Oblique {
                        normal,
                        rhs,
                        left,
                        right,
                    } => SplitChoice::Oblique {
                        normal: normal.clone(),
                        rhs: *rhs,
                        left: left.clone(),
                        right: right.clone(),
                    },
                };
                best_unc = u_tot;
                best_out = Some((ch_clone, al, rl, ar, rr, u_tot));
                if best_unc == 0 {
                    break;
                }
            }
        }
    }

    best_out
}

/// Bounded bottom-up repair (`1..=max_local_rem`, capped at `2`) inside a local `SubtreeArena`
/// rooted at absolute depth `base_depth`, enabling `rem = 2..=6` ancestor trials to achieve full
/// apples-to-apples certification parity with already-repaired subtrees.
#[allow(clippy::too_many_arguments)]
fn repair_arena_bottom_up(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    sub_poly: &ParamPolytope,
    arena: &mut SubtreeArena,
    max_depth: &mut u32,
    base_depth: u32,
    max_local_rem: u32,
    fast_only_rem1: bool,
    sub_leaf_cap: usize,
    sub_mem_cap: usize,
    cfg: &HybridTreeConfig,
    ows: &mut OnlineWorkspace,
    cws: &mut CertWorkspace,
    pws: &mut ProbeWorkspace,
) {
    let p = sub_poly.p;
    let max_r = max_local_rem.min(2);
    for local_rem in 1..=max_r {
        if cfg.max_depth < base_depth + local_rem {
            continue;
        }
        let rel_target_d = cfg.max_depth - base_depth - local_rem;
        let (tot_unc, tot_live, ancs) = collect_conflict_ancestors(
            &arena.nodes,
            &arena.oblique_normals,
            &arena.leaves,
            sub_poly,
            rel_target_d,
        );
        if tot_unc == 0 {
            break;
        }
        if ancs.is_empty() || ancs.len() > 20 {
            continue;
        }
        let cur_sub_mem = raw_tree_bytes(
            &arena.nodes,
            &arena.oblique_normals,
            &arena.pool,
            &arena.leaves,
        );
        if cur_sub_mem >= sub_mem_cap {
            break;
        }
        let rem_sub_mem = sub_mem_cap.saturating_sub(cur_sub_mem);
        let slack = sub_leaf_cap.saturating_sub(tot_live) / ancs.len().max(1);
        let per_anc_mem = (rem_sub_mem / ancs.len().max(1))
            .max(64 * 1024)
            .min(sub_mem_cap);
        let mut spliced = false;
        let orig_nodes = arena.nodes.clone();
        let orig_normals = arena.oblique_normals.clone();
        let orig_factors = arena.pool.factors.clone();
        let use_fast_only = if local_rem == 1 { fast_only_rem1 } else { true };
        for anc in ancs {
            let cur_nd = orig_nodes[anc.node_idx];
            if let Some((choice, al, rl, ar, rr, _)) = repair_one_ancestor(
                qp,
                solver,
                &anc,
                cur_nd,
                &orig_normals,
                &orig_factors,
                base_depth + rel_target_d,
                local_rem,
                slack,
                per_anc_mem,
                local_rem.saturating_sub(1),
                use_fast_only,
                cfg,
                ows,
                cws,
                pws,
            ) {
                splice_arena_replacement(
                    &mut arena.nodes,
                    &mut arena.oblique_normals,
                    &mut arena.pool,
                    &mut arena.leaves,
                    max_depth,
                    p,
                    anc.node_idx,
                    choice,
                    al,
                    rl,
                    ar,
                    rr,
                );
                spliced = true;
            }
        }
        if spliced {
            compact_tree(
                &mut arena.nodes,
                &mut arena.oblique_normals,
                &mut arena.pool,
                &mut arena.leaves,
                max_depth,
                p,
            );
            if arena.leaves.iter().all(|l| l.certified) {
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn splice_arena_replacement(
    nodes: &mut Vec<SplitNode>,
    oblique_normals: &mut Vec<f64>,
    global_pool: &mut LocalFactorPool,
    leaves: &mut Vec<CertifiedLeaf>,
    max_depth: &mut u32,
    p: usize,
    node_idx: usize,
    choice: SplitChoice,
    al: SubtreeArena,
    rl: u32,
    ar: SubtreeArena,
    rr: u32,
) {
    let mut append_sub = |sub: SubtreeArena, sub_root: u32| -> u32 {
        if sub.max_depth > *max_depth {
            *max_depth = sub.max_depth;
        }
        let node_off = nodes.len() as u32;
        let plane_off = (oblique_normals.len() / p) as u32;
        let leaf_off = leaves.len() as u32;
        let mut fmap = Vec::with_capacity(sub.pool.factors.len());
        for pf in sub.pool.factors {
            fmap.push(global_pool.intern(pf));
        }
        oblique_normals.extend_from_slice(&sub.oblique_normals);
        for mut lf in sub.leaves {
            lf.factor_id = fmap[lf.factor_id as usize];
            leaves.push(lf);
        }
        let remap = |ch: u32| -> u32 {
            if (ch & LEAF_TAG_BIT) != 0 {
                ((ch & !LEAF_TAG_BIT) + leaf_off) | LEAF_TAG_BIT
            } else {
                ch + node_off
            }
        };
        for mut nd in sub.nodes {
            if nd.axis < 0 {
                nd.plane_idx += plane_off;
            }
            nd.left = remap(nd.left);
            nd.right = remap(nd.right);
            nodes.push(nd);
        }
        remap(sub_root)
    };

    let new_left = append_sub(al, rl);
    let new_right = append_sub(ar, rr);
    match choice {
        SplitChoice::Axis { axis, thresh, .. } => {
            nodes[node_idx] = SplitNode {
                axis: axis as i16,
                plane_idx: 0,
                thresh,
                left: new_left,
                right: new_right,
            };
        }
        SplitChoice::Oblique { normal, rhs, .. } => {
            let pidx = (oblique_normals.len() / p) as u32;
            oblique_normals.extend_from_slice(&normal);
            nodes[node_idx] = SplitNode {
                axis: -1,
                plane_idx: pidx,
                thresh: rhs,
                left: new_left,
                right: new_right,
            };
        }
    }
}

/// Surgical, deterministic bottom-up conflict-driven subtree repair (`rem = 1..=5`):
/// activates ONLY when a small number of depth-capped leaves (`0 < unc <= 128`) remain with
/// spare leaf budget (`leaves.len() < cfg.max_leaves`), so budget-capped high-scale problems
/// incur zero overhead. Strictly honors `cfg.target_max_iters` with
/// zero widening and compacts away all replaced subtrees cleanly.
#[allow(clippy::too_many_arguments)]
fn repair_conflict_subtrees(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    root_poly: &ParamPolytope,
    nodes: &mut Vec<SplitNode>,
    oblique_normals: &mut Vec<f64>,
    global_pool: &mut LocalFactorPool,
    leaves: &mut Vec<CertifiedLeaf>,
    max_depth: &mut u32,
    cfg: &HybridTreeConfig,
    n_threads: usize,
) {
    if cfg.max_depth < 2 || nodes.is_empty() {
        return;
    }
    let init_unc = leaves.iter().filter(|l| !l.certified).count();
    let init_mem = raw_tree_bytes(nodes, oblique_normals, global_pool, leaves);
    if init_unc == 0
        || init_unc > 128
        || leaves.len() >= cfg.max_leaves
        || init_mem >= cfg.max_memory_bytes
    {
        return;
    }
    let p = root_poly.p;
    let max_rem = cfg.max_depth.min(2);

    for _round in 0..1usize {
        let round_start_unc = leaves.iter().filter(|l| !l.certified).count();
        let mut round_spliced = false;
        for rem in 1..=max_rem {
            let cur_mem = raw_tree_bytes(nodes, oblique_normals, global_pool, leaves);
            if cur_mem >= cfg.max_memory_bytes {
                break;
            }
            let target_depth = cfg.max_depth.saturating_sub(rem);
            let (tot_unc, tot_live, ancs) =
                collect_conflict_ancestors(nodes, oblique_normals, leaves, root_poly, target_depth);
            if tot_unc == 0 {
                break;
            }
            if ancs.is_empty() || (rem >= 3 && ancs.len() > 32) {
                continue;
            }
            let slack_total = cfg.max_leaves.saturating_sub(tot_live);
            let per_anc_slack = slack_total / ancs.len().max(1);
            let rem_mem = cfg.max_memory_bytes.saturating_sub(cur_mem);
            let per_anc_mem = (rem_mem / ancs.len().max(1))
                .max(64 * 1024)
                .min(cfg.max_memory_bytes);
            let n_anc = ancs.len();
            let inner_rem = if rem == 2 && n_anc <= 32 { 1 } else { 0 };
            type RepairRes = Option<(SplitChoice, SubtreeArena, u32, SubtreeArena, u32, usize)>;
            let mut results: Vec<RepairRes> = (0..n_anc).map(|_| None).collect();

            let nodes_ref: &[SplitNode] = nodes;
            let normals_ref: &[f64] = oblique_normals;
            let factors_ref: &[PreFactoredLdlt] = &global_pool.factors;
            if n_threads <= 1 || n_anc == 1 {
                let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
                let mut cws = CertWorkspace::new();
                let mut pws = ProbeWorkspace::new(qp);
                for (anc, slot) in ancs.iter().zip(results.iter_mut()) {
                    let anc_mem = per_anc_mem
                        .saturating_add(anc.cur_leaves.saturating_mul(
                            std::mem::size_of::<SplitNode>()
                                + std::mem::size_of::<CertifiedLeaf>()
                                + 512,
                        ))
                        .min(cfg.max_memory_bytes);
                    *slot = repair_one_ancestor(
                        qp,
                        solver,
                        anc,
                        nodes_ref[anc.node_idx],
                        normals_ref,
                        factors_ref,
                        target_depth,
                        rem,
                        per_anc_slack,
                        anc_mem,
                        inner_rem,
                        false,
                        cfg,
                        &mut ows,
                        &mut cws,
                        &mut pws,
                    );
                }
            } else {
                let n_workers = n_threads.min(n_anc);
                let chunk_sz = n_anc.div_ceil(n_workers);
                let mut chunks: Vec<(&[ConflictAncestor], &mut [RepairRes])> =
                    Vec::with_capacity(n_workers);
                let mut rem_res = results.as_mut_slice();
                let mut idx = 0usize;
                while idx < n_anc {
                    let take = chunk_sz.min(n_anc - idx);
                    let (rh, rt) = rem_res.split_at_mut(take);
                    chunks.push((&ancs[idx..idx + take], rh));
                    rem_res = rt;
                    idx += take;
                }
                run_scoped_batch(chunks, |(anc_slice, out_slice)| {
                    let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
                    let mut cws = CertWorkspace::new();
                    let mut pws = ProbeWorkspace::new(qp);
                    for (anc, slot) in anc_slice.iter().zip(out_slice.iter_mut()) {
                        let anc_mem = per_anc_mem
                            .saturating_add(anc.cur_leaves.saturating_mul(
                                std::mem::size_of::<SplitNode>()
                                    + std::mem::size_of::<CertifiedLeaf>()
                                    + 512,
                            ))
                            .min(cfg.max_memory_bytes);
                        *slot = repair_one_ancestor(
                            qp,
                            solver,
                            anc,
                            nodes_ref[anc.node_idx],
                            normals_ref,
                            factors_ref,
                            target_depth,
                            rem,
                            per_anc_slack,
                            anc_mem,
                            inner_rem,
                            false,
                            cfg,
                            &mut ows,
                            &mut cws,
                            &mut pws,
                        );
                    }
                });
            }

            let mut spliced_this_level = false;
            let mut tracked_mem = cur_mem;
            for (anc, res_opt) in ancs.into_iter().zip(results) {
                if let Some((choice, al, rl, ar, rr, _)) = res_opt {
                    let added_mem = al.estimated_bytes(0).saturating_add(ar.estimated_bytes(0));
                    if tracked_mem.saturating_add(added_mem) > cfg.max_memory_bytes {
                        continue;
                    }
                    tracked_mem = tracked_mem.saturating_add(added_mem);
                    splice_arena_replacement(
                        nodes,
                        oblique_normals,
                        global_pool,
                        leaves,
                        max_depth,
                        p,
                        anc.node_idx,
                        choice,
                        al,
                        rl,
                        ar,
                        rr,
                    );
                    spliced_this_level = true;
                    round_spliced = true;
                }
            }
            if spliced_this_level {
                compact_tree(nodes, oblique_normals, global_pool, leaves, max_depth, p);
                if leaves.iter().all(|l| l.certified) {
                    break;
                }
            }
        }
        let round_end_unc = leaves.iter().filter(|l| !l.certified).count();
        if !round_spliced
            || round_end_unc == 0
            || (round_end_unc > 16 && round_end_unc * 3 > round_start_unc * 2)
        {
            break;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CegarMode {
    ConflictGuided,
    CritOnlyBal,
    CritOnlySw,
}

/// Accumulated CEGAR conflict evidence (counterexample point pairs + exact mpQP CR separating
/// hyperplanes) for rebuilding a single failing ancestor subtree top-down.
struct CegarConflictPool {
    p: usize,
    pairs: Vec<(Vec<f64>, Vec<f64>)>,
    planes: Vec<(Vec<f64>, f64)>,
    mode: CegarMode,
    prefer_cr_over_bal: bool,
    root_depth: u32,
    root_rank_skip: usize,
}

impl CegarConflictPool {
    fn new(p: usize, root_depth: u32) -> Self {
        Self {
            p,
            pairs: Vec::with_capacity(24),
            planes: Vec::with_capacity(64),
            mode: CegarMode::ConflictGuided,
            prefer_cr_over_bal: false,
            root_depth,
            root_rank_skip: 0,
        }
    }

    fn push_pair(&mut self, a: Vec<f64>, b: Vec<f64>) -> bool {
        if a.len() != self.p
            || b.len() != self.p
            || !a.iter().all(|v| v.is_finite())
            || !b.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let mut diff_inf = 0.0f64;
        for j in 0..self.p {
            diff_inf = diff_inf.max((a[j] - b[j]).abs());
        }
        if diff_inf <= 1e-11 {
            return false;
        }
        for (ea, eb) in &self.pairs {
            let mut d1 = 0.0f64;
            let mut d2 = 0.0f64;
            for j in 0..self.p {
                d1 = d1.max((a[j] - ea[j]).abs()).max((b[j] - eb[j]).abs());
                d2 = d2.max((a[j] - eb[j]).abs()).max((b[j] - ea[j]).abs());
            }
            if d1.min(d2) <= 1e-7 {
                return false;
            }
        }
        if self.pairs.len() < 64 {
            self.pairs.push((a, b));
            return true;
        }
        false
    }

    fn push_plane(&mut self, a: &[f64], b: f64) -> bool {
        if a.len() != self.p || !b.is_finite() {
            return false;
        }
        let Some((u, ub)) = normalize_unit_plane(a, b) else {
            return false;
        };
        for (eu, eub) in &self.planes {
            let mut dot = 0.0f64;
            for j in 0..self.p {
                dot = fmadd(u[j], eu[j], dot);
            }
            if dot.abs() > 0.9999 {
                let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
                if (ub - sgn * *eub).abs() <= 1e-6 * (1.0 + ub.abs() + eub.abs()) {
                    return false;
                }
            }
        }
        if self.planes.len() < 160 {
            self.planes.push((u, ub));
            return true;
        }
        false
    }

    fn active_pairs_in(&self, poly: &ParamPolytope) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, (a, b)) in self.pairs.iter().enumerate() {
            if poly.contains_point(a, 1e-9) && poly.contains_point(b, 1e-9) {
                out.push(i);
            }
        }
        out
    }

    fn has_violating_active_pair(
        &self,
        qp: &SchurQpCore,
        pf: &PreFactoredLdlt,
        poly: &ParamPolytope,
        target_max_iters: u32,
        pws: &mut ProbeWorkspace,
    ) -> bool {
        for (a, b) in &self.pairs {
            if !(poly.contains_point(a, 1e-9) && poly.contains_point(b, 1e-9)) {
                continue;
            }
            let a_ok = eval_point_iters(qp, pf, a, target_max_iters, pws)
                .is_some_and(|it| it <= target_max_iters);
            if !a_ok {
                return true;
            }
            let b_ok = eval_point_iters(qp, pf, b, target_max_iters, pws)
                .is_some_and(|it| it <= target_max_iters);
            if !b_ok {
                return true;
            }
        }
        false
    }
}

/// Collect all uncertified `(poly, factor_id)` leaves reachable from `root_handle` in a local
/// `SubtreeArena` (capped at `16`).
fn collect_arena_failed_leaves(
    nodes: &[SplitNode],
    oblique_normals: &[f64],
    leaves: &[CertifiedLeaf],
    root_handle: u32,
    root_poly: &ParamPolytope,
) -> Vec<(ParamPolytope, u32)> {
    let mut out = Vec::new();
    let mut stack: Vec<(u32, ParamPolytope)> = vec![(root_handle, root_poly.clone())];
    while let Some((handle, poly)) = stack.pop() {
        if out.len() >= 16 {
            break;
        }
        if (handle & LEAF_TAG_BIT) != 0 {
            let lid = (handle & !LEAF_TAG_BIT) as usize;
            if let Some(lf) = leaves.get(lid) {
                if !lf.certified {
                    out.push((poly, lf.factor_id));
                }
            }
            continue;
        }
        let nidx = handle as usize;
        let Some(&nd) = nodes.get(nidx) else {
            continue;
        };
        let p = poly.p;
        let split_res = if nd.axis >= 0 {
            poly.split_axis(nd.axis as usize, nd.thresh)
        } else {
            let off = (nd.plane_idx as usize) * p;
            poly.split_oblique_outward(&oblique_normals[off..off + p], nd.thresh)
        };
        if let Some((pl, pr)) = split_res {
            stack.push((nd.right, pr));
            stack.push((nd.left, pl));
        }
    }
    out
}

/// Extract conflict pairs `(theta_c, witness)` and exact CR separating hyperplanes from failed
/// leaves into `pool`, returning `(added_pairs, added_planes)`.
#[allow(clippy::too_many_arguments)]
fn harvest_failed_leaves_into_pool(
    qp: &SchurQpCore,
    anc_poly: &ParamPolytope,
    failed_leaves: &[(ParamPolytope, u32)],
    factors: &[PreFactoredLdlt],
    cfg: &HybridTreeConfig,
    pool: &mut CegarConflictPool,
    cws: &mut CertWorkspace,
    pws: &mut ProbeWorkspace,
) -> (usize, usize) {
    let p = anc_poly.p;
    let mut added_pairs = 0usize;
    let mut added_planes = 0usize;
    let states = cfg.max_cert_states_per_leaf.clamp(256, 512);

    let plane_separates = |a: &[f64], b: f64, pt1: &[f64], pt2: &[f64]| -> bool {
        let Some((u, ub)) = normalize_unit_plane(a, b) else {
            return false;
        };
        let mut d1 = -ub;
        let mut d2 = -ub;
        for j in 0..p {
            d1 = fmadd(u[j], pt1[j], d1);
            d2 = fmadd(u[j], pt2[j], d2);
        }
        d1 * d2 < -1e-18
    };

    for (fpoly, fid) in failed_leaves.iter().take(16) {
        let theta_c = find_polytope_center(fpoly, cws)
            .map(|(c, _)| c)
            .unwrap_or_else(|| fpoly.box_center());
        let Some(fpf) = factors.get(*fid as usize) else {
            continue;
        };
        let mut witness_opt: Option<Vec<f64>> = None;
        let mut raw_hints: Vec<(Vec<f64>, f64)> = Vec::new();
        match certify_leaf_polytope(qp, fpf, fpoly, cfg.target_max_iters, states, cws) {
            CertOutcome::BudgetExceeded {
                witness_theta,
                split_normal,
                split_rhs,
                extra_hints,
            }
            | CertOutcome::StatesExceeded {
                witness_theta,
                split_normal,
                split_rhs,
                extra_hints,
            } => {
                if witness_theta.len() == p && witness_theta.iter().all(|v| v.is_finite()) {
                    witness_opt = Some(witness_theta);
                }
                if split_normal.len() == p && split_rhs.is_finite() {
                    raw_hints.push((split_normal, split_rhs));
                }
                for (ha, hb) in extra_hints.into_iter().take(6) {
                    raw_hints.push((ha, hb));
                }
            }
            _ => {}
        }

        // Ensure a genuine non-degenerate conflict partner `w` distinct from `theta_c` inside
        // `fpoly` (falling back to probe counterexample or worst-iter / distinct-active ray
        // endpoint when `certify_leaf_polytope` returned `StatesExceeded` near center).
        let is_distinct = |w: &[f64]| -> bool {
            let mut d = 0.0f64;
            for j in 0..p {
                d = d.max((w[j] - theta_c[j]).abs());
            }
            d > 1e-9
        };
        let mut w_pt = witness_opt.filter(|w| is_distinct(w));
        if w_pt.is_none() {
            if let Some((pw, sn, sr)) =
                probe_budget_counterexample(qp, fpf, fpoly, &theta_c, cfg.target_max_iters, pws)
            {
                if sn.len() == p && sr.is_finite() {
                    raw_hints.push((sn, sr));
                }
                if is_distinct(&pw) {
                    w_pt = Some(pw);
                }
            }
        }
        if w_pt.is_none() {
            let act_c = solve_daqp_active_at(qp, &theta_c, pws);
            let mut best_ep: Option<(u32, bool, f64, Vec<f64>)> = None;
            let mut cand = theta_c.clone();
            for d in 0..p {
                for &sgn in &[-1.0f64, 1.0f64] {
                    let mut tmax = if sgn > 0.0 {
                        fpoly.hi[d] - theta_c[d]
                    } else {
                        theta_c[d] - fpoly.lo[d]
                    };
                    if !(tmax.is_finite() && tmax > 1e-9) {
                        continue;
                    }
                    let n_rows = fpoly.b_rhs.len();
                    for r in 0..n_rows {
                        let a_rd = fpoly.a_rows[r * p + d];
                        let dir_a = sgn * a_rd;
                        if dir_a <= 1e-15 {
                            continue;
                        }
                        let mut dot = 0.0f64;
                        let row = &fpoly.a_rows[r * p..(r + 1) * p];
                        for j in 0..p {
                            dot = fmadd(row[j], theta_c[j], dot);
                        }
                        let slack = (fpoly.b_rhs[r] - dot).max(0.0);
                        tmax = tmax.min(slack / dir_a);
                    }
                    if !(tmax.is_finite() && tmax > 1e-9) {
                        continue;
                    }
                    cand.copy_from_slice(&theta_c);
                    cand[d] += sgn * (0.98 * tmax);
                    let it = eval_point_iters(qp, fpf, &cand, cfg.target_max_iters, pws)
                        .unwrap_or(cfg.target_max_iters.saturating_add(1));
                    let diff_act = solve_daqp_active_at(qp, &cand, pws) != act_c;
                    let better = match &best_ep {
                        None => true,
                        Some((bi, bd, bt, _)) => (it, diff_act, tmax) > (*bi, *bd, *bt),
                    };
                    if better {
                        best_ep = Some((it, diff_act, tmax, cand.clone()));
                    }
                }
            }
            if let Some((_, _, _, ep)) = best_ep {
                if is_distinct(&ep) {
                    w_pt = Some(ep);
                }
            }
        }

        let pf_c = quick_child_seed(qp, &theta_c, pws);
        let mut cr_hints: Vec<(Vec<f64>, f64)> = Vec::new();
        if let Some(ref w) = w_pt {
            if pool.push_pair(theta_c.clone(), w.clone()) {
                added_pairs += 1;
            }
            let pf_w = quick_child_seed(qp, w, pws);
            if pf_w.act != pf_c.act {
                let _ = count_switching_and_hints(qp, &pf_w, anc_poly, None, Some(&mut cr_hints));
            }
            let _ = count_switching_and_hints(qp, &pf_c, anc_poly, None, Some(&mut cr_hints));
            if fpf.act != pf_c.act {
                let _ = count_switching_and_hints(qp, fpf, anc_poly, None, Some(&mut cr_hints));
            }
            // Push strictly separating conflict planes first so the plane cap never drops them.
            for (ha, hb) in raw_hints.iter().chain(cr_hints.iter()) {
                if plane_separates(ha, *hb, &theta_c, w) && pool.push_plane(ha, *hb) {
                    added_planes += 1;
                }
            }
        }
        for (ha, hb) in raw_hints.into_iter().take(2) {
            if pool.push_plane(&ha, hb) {
                added_planes += 1;
            }
        }
    }
    (added_pairs, added_planes)
}

/// CEGAR conflict-driven split selector: when `poly` contains at least one active conflict pair
/// from `pool`, chooses a non-degenerate hyperplane (exact CR facet, conflict bisector, or axis
/// cut) that strictly separates the maximum number of active conflict pairs into balanced sides.
/// Returns `None` when no active conflict pairs remain inside `poly` (caller falls back to
/// `choose_balanced_split`).
#[allow(clippy::too_many_arguments)]
fn choose_cegar_split(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    cfg: &HybridTreeConfig,
    poly: &ParamPolytope,
    _theta_c: &[f64],
    parent_r: f64,
    depth: u32,
    pool: &CegarConflictPool,
    cws: &mut CertWorkspace,
    pws: &mut ProbeWorkspace,
) -> Option<SplitChoice> {
    let active_idx = pool.active_pairs_in(poly);
    if active_idx.is_empty() {
        return None;
    }
    let p = poly.p;
    let dir_ready = pws.dir_lp.prepare(poly);
    let rem_depth = cfg.max_depth.saturating_sub(depth);
    let min_bal = if rem_depth >= 5 {
        if pool.prefer_cr_over_bal {
            0.03
        } else {
            0.07
        }
    } else {
        0.02
    };
    let min_r = (0.01 * parent_r).max(1e-12);

    // Count `(unsep_l, unsep_r, n_sep)` for hyperplane `u^T theta = ub` in O(|active_idx| * p).
    let eval_plane_sep = |u: &[f64], ub: f64| -> (usize, usize, usize) {
        let mut ul = 0usize;
        let mut ur = 0usize;
        let mut sep = 0usize;
        for &pi in &active_idx {
            let (a, b) = &pool.pairs[pi];
            let mut da = -ub;
            let mut db = -ub;
            for j in 0..p {
                da = fmadd(u[j], a[j], da);
                db = fmadd(u[j], b[j], db);
            }
            if da <= -1e-12 && db >= 1e-12 || db <= -1e-12 && da >= 1e-12 {
                sep += 1;
            } else if da <= 1e-12 && db <= 1e-12 {
                ul += 1;
            } else if da >= -1e-12 && db >= -1e-12 {
                ur += 1;
            } else {
                ul += 1;
                ur += 1;
            }
        }
        (ul, ur, sep)
    };

    let eval_axis_sep = |ax: usize, th: f64| -> (usize, usize, usize) {
        let mut ul = 0usize;
        let mut ur = 0usize;
        let mut sep = 0usize;
        for &pi in &active_idx {
            let (a, b) = &pool.pairs[pi];
            let da = a[ax] - th;
            let db = b[ax] - th;
            if da <= -1e-12 && db >= 1e-12 || db <= -1e-12 && da >= 1e-12 {
                sep += 1;
            } else if da <= 1e-12 && db <= 1e-12 {
                ul += 1;
            } else if da >= -1e-12 && db >= -1e-12 {
                ur += 1;
            } else {
                ul += 1;
                ur += 1;
            }
        }
        (ul, ur, sep)
    };

    struct PreCand {
        choice: SplitChoice,
        cl: Vec<f64>,
        cr: Vec<f64>,
        unsep_max: usize,
        unsep_sum: usize,
        bal: f64,
        is_cr: bool,
    }

    let mut pre_cands: Vec<PreCand> = Vec::with_capacity(24);
    let mut try_oblique_plane = |u: &[f64], ub: f64, is_cr: bool| {
        if !cfg.allow_oblique_splits || !dir_ready {
            return;
        }
        let (ul, ur, sep) = eval_plane_sep(u, ub);
        if sep == 0 {
            return;
        }
        let Some(bal) = plane_support_balance(poly, u, ub, &mut pws.dir_lp) else {
            return;
        };
        if bal < min_bal {
            return;
        }
        let mut n_inf = 0.0f64;
        for &v in u {
            n_inf = n_inf.max(v.abs());
        }
        let axis_tol = 1e-12 * n_inf;
        let mut s_ax: Option<usize> = None;
        let mut multi = false;
        for (j, &v) in u.iter().enumerate() {
            if v.abs() > axis_tol {
                if s_ax.is_none() {
                    s_ax = Some(j);
                } else {
                    multi = true;
                    break;
                }
            }
        }
        if !multi {
            if let Some(ax) = s_ax {
                let th = ub / u[ax];
                if let Some((pl, pr)) = poly.split_axis(ax, th) {
                    if let (Some((cl, rl)), Some((cr, rr))) = (
                        find_polytope_center(&pl, cws),
                        find_polytope_center(&pr, cws),
                    ) {
                        if rl >= min_r && rr >= min_r {
                            pre_cands.push(PreCand {
                                choice: SplitChoice::Axis {
                                    axis: ax,
                                    thresh: th,
                                    left: pl,
                                    right: pr,
                                },
                                cl,
                                cr,
                                unsep_max: ul.max(ur),
                                unsep_sum: ul + ur,
                                bal,
                                is_cr,
                            });
                        }
                    }
                }
            }
        } else if let Some((pl, pr)) = poly.split_oblique_outward(u, ub) {
            if let (Some((cl, rl)), Some((cr, rr))) = (
                find_polytope_center(&pl, cws),
                find_polytope_center(&pr, cws),
            ) {
                if rl >= min_r && rr >= min_r {
                    pre_cands.push(PreCand {
                        choice: SplitChoice::Oblique {
                            normal: u.to_vec(),
                            rhs: ub,
                            left: pl,
                            right: pr,
                        },
                        cl,
                        cr,
                        unsep_max: ul.max(ur),
                        unsep_sum: ul + ur,
                        bal,
                        is_cr,
                    });
                }
            }
        }
    };

    // 1. Exact CR hyperplanes harvested into `pool` + current node's `pf` switching planes.
    for (u, ub) in &pool.planes {
        try_oblique_plane(u, *ub, true);
    }
    if cfg.allow_oblique_splits && dir_ready {
        let mut local_hints = Vec::new();
        let _ = count_switching_and_hints(qp, pf, poly, None, Some(&mut local_hints));
        for (ha, hb) in local_hints.into_iter().take(12) {
            if let Some((u, ub)) = normalize_unit_plane(&ha, hb) {
                try_oblique_plane(&u, ub, true);
            }
        }
    }

    // 2. Exact perpendicular bisectors of active conflict pairs (guaranteed separator).
    if cfg.allow_oblique_splits && dir_ready {
        let mut b_n = vec![0.0f64; p];
        for &pi in active_idx.iter().take(8) {
            let (a, b) = &pool.pairs[pi];
            let mut rhs = 0.0f64;
            for j in 0..p {
                b_n[j] = b[j] - a[j];
                rhs = fmadd(b_n[j], 0.5 * (a[j] + b[j]), rhs);
            }
            if let Some((u, ub)) = normalize_unit_plane(&b_n, rhs) {
                try_oblique_plane(&u, ub, false);
            }
        }
    }

    // 3. Quartile `{0.25, 0.50, 0.75}` axis cuts + active-pair midpoint axis cuts.
    let use_true_proj = !poly.b_rhs.is_empty() && dir_ready && p <= STACK_LP_MAX_D;
    for ax in 0..p {
        let (x_min, x_max) = if use_true_proj {
            pws.dir_lp
                .axis_support_range(poly, ax)
                .unwrap_or((poly.lo[ax], poly.hi[ax]))
        } else {
            (poly.lo[ax], poly.hi[ax])
        };
        let span = x_max - x_min;
        let mag = x_min.abs().max(x_max.abs()).max(1e-30);
        if !(span.is_finite() && span > 64.0 * f64::EPSILON * mag) {
            continue;
        }
        let mut ax_ths: Vec<f64> = vec![
            x_min + 0.50 * span,
            x_min + 0.25 * span,
            x_min + 0.75 * span,
        ];
        for &pi in active_idx.iter().take(6) {
            let (a, b) = &pool.pairs[pi];
            let mid = 0.5 * (a[ax] + b[ax]);
            if (b[ax] - a[ax]).abs() > 1e-9
                && mid > x_min + 0.02 * span
                && mid < x_max - 0.02 * span
            {
                ax_ths.push(mid);
            }
        }
        for th in ax_ths {
            let (ul, ur, sep) = eval_axis_sep(ax, th);
            if sep == 0 {
                continue;
            }
            let bal = ((th - x_min).min(x_max - th) / span).clamp(0.0, 0.5);
            if bal < min_bal {
                continue;
            }
            if let Some((pl, pr)) = poly.split_axis(ax, th) {
                let centers = if poly.b_rhs.is_empty() {
                    Some((pl.box_center(), pr.box_center()))
                } else {
                    match (
                        find_polytope_center(&pl, cws),
                        find_polytope_center(&pr, cws),
                    ) {
                        (Some((cl, rl)), Some((cr, rr))) if rl >= min_r && rr >= min_r => {
                            Some((cl, cr))
                        }
                        _ => None,
                    }
                };
                if let Some((cl, cr)) = centers {
                    pre_cands.push(PreCand {
                        choice: SplitChoice::Axis {
                            axis: ax,
                            thresh: th,
                            left: pl,
                            right: pr,
                        },
                        cl,
                        cr,
                        unsep_max: ul.max(ur),
                        unsep_sum: ul + ur,
                        bal,
                        is_cr: false,
                    });
                }
            }
        }
    }

    if pre_cands.is_empty() {
        return None;
    }

    let bal_tier = |b: f64| -> u8 {
        if pool.prefer_cr_over_bal {
            u8::from(b < 0.05)
        } else if b >= 0.15 {
            0
        } else if b >= 0.05 {
            1
        } else {
            2
        }
    };

    pre_cands.sort_by(|a, b| {
        let ka = (
            a.unsep_max,
            a.unsep_sum,
            if pool.prefer_cr_over_bal {
                u8::from(!a.is_cr)
            } else {
                bal_tier(a.bal)
            },
            if pool.prefer_cr_over_bal {
                bal_tier(a.bal)
            } else {
                u8::from(!a.is_cr)
            },
        );
        let kb = (
            b.unsep_max,
            b.unsep_sum,
            if pool.prefer_cr_over_bal {
                u8::from(!b.is_cr)
            } else {
                bal_tier(b.bal)
            },
            if pool.prefer_cr_over_bal {
                bal_tier(b.bal)
            } else {
                u8::from(!b.is_cr)
            },
        );
        ka.cmp(&kb).then_with(|| b.bal.total_cmp(&a.bal))
    });
    pre_cands.truncate(16);

    let mut scored: Vec<(usize, (usize, usize, u8, u8, u8, usize, usize, f64))> =
        Vec::with_capacity(pre_cands.len());
    for (i, c) in pre_cands.iter().enumerate() {
        let (pl, pr) = match &c.choice {
            SplitChoice::Axis { left, right, .. } | SplitChoice::Oblique { left, right, .. } => {
                (left, right)
            }
        };
        let pf_l = quick_child_seed(qp, &c.cl, pws);
        let pf_r = quick_child_seed(qp, &c.cr, pws);
        let (sw_l, _) = count_switching_and_hints(qp, &pf_l, pl, None, None);
        let (sw_r, _) = count_switching_and_hints(qp, &pf_r, pr, None, None);
        let (fl, _) = probe_max_iters_fast(qp, &pf_l, pl, &c.cl, cfg.target_max_iters, pws);
        let (fr, _) = probe_max_iters_fast(qp, &pf_r, pr, &c.cr, cfg.target_max_iters, pws);
        let pfail = u8::from(fl) + u8::from(fr);
        let tier = bal_tier(c.bal);
        let cr_pen = u8::from(!c.is_cr);
        let (k2, k3) = if pool.prefer_cr_over_bal {
            (cr_pen, tier)
        } else {
            (tier, cr_pen)
        };
        scored.push((
            i,
            (
                c.unsep_max,
                c.unsep_sum,
                k2,
                k3,
                pfail,
                sw_l.max(sw_r),
                sw_l + sw_r,
                -c.bal,
            ),
        ));
    }
    scored.sort_by(|a, b| {
        let ka = a.1;
        let kb = b.1;
        (ka.0, ka.1, ka.2, ka.3, ka.4, ka.5, ka.6)
            .cmp(&(kb.0, kb.1, kb.2, kb.3, kb.4, kb.5, kb.6))
            .then_with(|| ka.7.total_cmp(&kb.7))
    });
    let pick_pos = if depth == pool.root_depth {
        pool.root_rank_skip.min(scored.len().saturating_sub(1))
    } else {
        0
    };
    let best_i = scored[pick_pos].0;
    Some(pre_cands.swap_remove(best_i).choice)
}

/// Pure critical-hyperplane arrangement splitter: splits solely along exact mpQP critical
/// hyperplanes (`lam_r(theta) = 0`, `s_j(theta) = 0`, and certifier conflict hints) with
/// `plane_support_balance >= 0.015` — zero `skew_pen`, zero elongated-axis lock, zero forced axis
/// splits — falling back to the longest true-support axis midpoint only when no valid critical
/// plane crosses `poly`.
#[allow(clippy::too_many_arguments)]
fn choose_crit_only_split(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    cfg: &HybridTreeConfig,
    poly: &ParamPolytope,
    theta_c: &[f64],
    parent_r: f64,
    split_hint: Option<(&[f64], &[f64], f64)>,
    extra_hints: &[(Vec<f64>, f64)],
    pool: &CegarConflictPool,
    cws: &mut CertWorkspace,
    pws: &mut ProbeWorkspace,
) -> Option<SplitChoice> {
    let p = poly.p;
    let dir_ready = pws.dir_lp.prepare(poly);
    let min_bal = 0.015f64;
    let min_r = (0.005 * parent_r).max(1e-12);
    let wit_opt = split_hint.and_then(|(w, _, _)| {
        if w.len() == p && w.iter().all(|v| v.is_finite()) {
            Some(w)
        } else {
            None
        }
    });

    let mut raw: Vec<(Vec<f64>, f64)> = Vec::with_capacity(40);
    let mut push_norm = |a: &[f64], b: f64| {
        if a.len() != p || !b.is_finite() {
            return;
        }
        let Some((u, ub)) = normalize_unit_plane(a, b) else {
            return;
        };
        for (eu, eub) in &raw {
            let mut dot = 0.0f64;
            for j in 0..p {
                dot = fmadd(u[j], eu[j], dot);
            }
            if dot.abs() > 0.9999 {
                let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
                if (ub - sgn * *eub).abs() <= 1e-6 * (1.0 + ub.abs() + eub.abs()) {
                    return;
                }
            }
        }
        if raw.len() < 48 {
            raw.push((u, ub));
        }
    };

    if cfg.allow_oblique_splits && dir_ready {
        if let Some((_, sn, sr)) = split_hint {
            push_norm(sn, sr);
        }
        for (ha, hb) in extra_hints.iter().take(8) {
            push_norm(ha, *hb);
        }
        let mut sw_hints = Vec::new();
        let _ = count_switching_and_hints(qp, pf, poly, None, Some(&mut sw_hints));
        if let Some(w) = wit_opt {
            let pf_w = quick_child_seed(qp, w, pws);
            if pf_w.act != pf.act {
                let _ = count_switching_and_hints(qp, &pf_w, poly, None, Some(&mut sw_hints));
            }
        }
        for (ha, hb) in sw_hints {
            push_norm(&ha, hb);
        }
        for (u, ub) in pool.planes.iter().take(16) {
            push_norm(u, *ub);
        }

        struct CritCand {
            choice: SplitChoice,
            cl: Vec<f64>,
            cr: Vec<f64>,
            bal: f64,
            sep_wit: bool,
        }
        let mut cands: Vec<CritCand> = Vec::with_capacity(24);
        for (u, ub) in raw {
            let Some(bal) = plane_support_balance(poly, &u, ub, &mut pws.dir_lp) else {
                continue;
            };
            if bal < min_bal {
                continue;
            }
            let sep_wit = wit_opt.is_some_and(|w| {
                let mut dc = -ub;
                let mut dw = -ub;
                for j in 0..p {
                    dc = fmadd(u[j], theta_c[j], dc);
                    dw = fmadd(u[j], w[j], dw);
                }
                dc * dw < -1e-18
            });
            let mut n_inf = 0.0f64;
            for &v in &u {
                n_inf = n_inf.max(v.abs());
            }
            let axis_tol = 1e-12 * n_inf;
            let mut s_ax: Option<usize> = None;
            let mut multi = false;
            for (j, &v) in u.iter().enumerate() {
                if v.abs() > axis_tol {
                    if s_ax.is_none() {
                        s_ax = Some(j);
                    } else {
                        multi = true;
                        break;
                    }
                }
            }
            if !multi {
                if let Some(ax) = s_ax {
                    let th = ub / u[ax];
                    if let Some((pl, pr)) = poly.split_axis(ax, th) {
                        if let (Some((cl, rl)), Some((cr, rr))) = (
                            find_polytope_center(&pl, cws),
                            find_polytope_center(&pr, cws),
                        ) {
                            if rl >= min_r && rr >= min_r {
                                cands.push(CritCand {
                                    choice: SplitChoice::Axis {
                                        axis: ax,
                                        thresh: th,
                                        left: pl,
                                        right: pr,
                                    },
                                    cl,
                                    cr,
                                    bal,
                                    sep_wit,
                                });
                            }
                        }
                    }
                }
            } else if let Some((pl, pr)) = poly.split_oblique_outward(&u, ub) {
                if let (Some((cl, rl)), Some((cr, rr))) = (
                    find_polytope_center(&pl, cws),
                    find_polytope_center(&pr, cws),
                ) {
                    if rl >= min_r && rr >= min_r {
                        cands.push(CritCand {
                            choice: SplitChoice::Oblique {
                                normal: u,
                                rhs: ub,
                                left: pl,
                                right: pr,
                            },
                            cl,
                            cr,
                            bal,
                            sep_wit,
                        });
                    }
                }
            }
        }

        if !cands.is_empty() {
            if matches!(pool.mode, CegarMode::CritOnlyBal) {
                let mut best_i = 0usize;
                let mut best_sc = f64::NEG_INFINITY;
                for (i, c) in cands.iter().enumerate() {
                    let sc = c.bal + if c.sep_wit { 0.06 } else { 0.0 };
                    if sc > best_sc {
                        best_sc = sc;
                        best_i = i;
                    }
                }
                return Some(cands.swap_remove(best_i).choice);
            }
            // `CritOnlySw`: rank top `12` balanced CR planes by switching + fast probe.
            cands.sort_by(|a, b| {
                let sa = a.bal + if a.sep_wit { 0.08 } else { 0.0 };
                let sb = b.bal + if b.sep_wit { 0.08 } else { 0.0 };
                sb.total_cmp(&sa)
            });
            cands.truncate(12);
            let mut best_i = 0usize;
            let mut best_key: Option<(u8, u8, usize, usize, f64)> = None;
            for (i, c) in cands.iter().enumerate() {
                let (pl, pr) = match &c.choice {
                    SplitChoice::Axis { left, right, .. }
                    | SplitChoice::Oblique { left, right, .. } => (left, right),
                };
                let pf_l = quick_child_seed(qp, &c.cl, pws);
                let pf_r = quick_child_seed(qp, &c.cr, pws);
                let (sw_l, _) = count_switching_and_hints(qp, &pf_l, pl, None, None);
                let (sw_r, _) = count_switching_and_hints(qp, &pf_r, pr, None, None);
                let (fl, _) = probe_max_iters_fast(qp, &pf_l, pl, &c.cl, cfg.target_max_iters, pws);
                let (fr, _) = probe_max_iters_fast(qp, &pf_r, pr, &c.cr, cfg.target_max_iters, pws);
                let key = (
                    u8::from(!c.sep_wit),
                    u8::from(fl) + u8::from(fr),
                    sw_l.max(sw_r),
                    sw_l + sw_r,
                    -c.bal,
                );
                let better = match best_key {
                    None => true,
                    Some(bk) => (key.0, key.1, key.2, key.3)
                        .cmp(&(bk.0, bk.1, bk.2, bk.3))
                        .then_with(|| key.4.total_cmp(&bk.4))
                        .is_lt(),
                };
                if better {
                    best_key = Some(key);
                    best_i = i;
                }
            }
            return Some(cands.swap_remove(best_i).choice);
        }
    }

    // Fallback: longest true-support axis midpoint.
    let use_true_proj = !poly.b_rhs.is_empty() && dir_ready && p <= STACK_LP_MAX_D;
    let mut best_ax: Option<(usize, f64, f64)> = None;
    for ax in 0..p {
        let (x_min, x_max) = if use_true_proj {
            pws.dir_lp
                .axis_support_range(poly, ax)
                .unwrap_or((poly.lo[ax], poly.hi[ax]))
        } else {
            (poly.lo[ax], poly.hi[ax])
        };
        let span = x_max - x_min;
        let mag = x_min.abs().max(x_max.abs()).max(1e-30);
        if span.is_finite()
            && span > 64.0 * f64::EPSILON * mag
            && best_ax.is_none_or(|(_, s, _)| span > s)
        {
            best_ax = Some((ax, span, 0.5 * (x_min + x_max)));
        }
    }
    if let Some((ax, _, th)) = best_ax {
        if let Some((pl, pr)) = poly.split_axis(ax, th) {
            return Some(SplitChoice::Axis {
                axis: ax,
                thresh: th,
                left: pl,
                right: pr,
            });
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn splice_whole_arena_replacement(
    nodes: &mut Vec<SplitNode>,
    oblique_normals: &mut Vec<f64>,
    global_pool: &mut LocalFactorPool,
    leaves: &mut Vec<CertifiedLeaf>,
    max_depth: &mut u32,
    p: usize,
    anc_node_idx: usize,
    anc_parent: Option<(usize, bool)>,
    sub: SubtreeArena,
    sub_root: u32,
) {
    if sub.max_depth > *max_depth {
        *max_depth = sub.max_depth;
    }
    if anc_parent.is_none() && anc_node_idx == 0 && (sub_root & LEAF_TAG_BIT) == 0 {
        *nodes = sub.nodes;
        *oblique_normals = sub.oblique_normals;
        *global_pool = sub.pool;
        *leaves = sub.leaves;
        *max_depth = sub.max_depth;
        return;
    }
    let node_off = nodes.len() as u32;
    let plane_off = (oblique_normals.len() / p) as u32;
    let leaf_off = leaves.len() as u32;
    let mut fmap = Vec::with_capacity(sub.pool.factors.len());
    for pf in sub.pool.factors {
        fmap.push(global_pool.intern(pf));
    }
    oblique_normals.extend_from_slice(&sub.oblique_normals);
    for mut lf in sub.leaves {
        lf.factor_id = fmap[lf.factor_id as usize];
        leaves.push(lf);
    }
    let remap = |ch: u32| -> u32 {
        if (ch & LEAF_TAG_BIT) != 0 {
            ((ch & !LEAF_TAG_BIT) + leaf_off) | LEAF_TAG_BIT
        } else {
            ch + node_off
        }
    };
    for mut nd in sub.nodes {
        if nd.axis < 0 {
            nd.plane_idx += plane_off;
        }
        nd.left = remap(nd.left);
        nd.right = remap(nd.right);
        nodes.push(nd);
    }
    let new_handle = remap(sub_root);
    match anc_parent {
        Some((p_idx, true)) => nodes[p_idx].left = new_handle,
        Some((p_idx, false)) => nodes[p_idx].right = new_handle,
        None => {
            if (new_handle & LEAF_TAG_BIT) == 0 {
                nodes[anc_node_idx] = nodes[new_handle as usize];
            }
        }
    }
}

/// CEGAR conflict-feedback subtree rebuild: activates ONLY when `0 < tot_unc <= 64` remain after
/// lightweight `rem = 1..=2` repair and budget/memory remain. For each disjoint failing ancestor
/// at `d_sub = max_depth.saturating_sub(8)`, harvests bottom-level `witness_theta` + exact CR
/// boundary hyperplanes into a cumulative `CegarConflictPool` and rebuilds the subtree top-down
/// (up to 4 CEGAR rounds, parallel across disjoint ancestors, strictly monotone acceptance).
#[allow(clippy::too_many_arguments)]
fn cegar_rebuild_conflict_subtrees(
    qp: &SchurQpCore,
    solver: &OnlineSolver,
    root_poly: &ParamPolytope,
    nodes: &mut Vec<SplitNode>,
    oblique_normals: &mut Vec<f64>,
    global_pool: &mut LocalFactorPool,
    leaves: &mut Vec<CertifiedLeaf>,
    max_depth: &mut u32,
    cfg: &HybridTreeConfig,
    n_threads: usize,
) {
    if cfg.max_depth < 4 || nodes.is_empty() {
        return;
    }
    let init_unc = leaves.iter().filter(|l| !l.certified).count();
    let init_mem = raw_tree_bytes(nodes, oblique_normals, global_pool, leaves);
    if init_unc == 0
        || init_unc > 64
        || leaves.len() >= cfg.max_leaves
        || init_mem >= cfg.max_memory_bytes
    {
        return;
    }
    let p = root_poly.p;
    // Fast, bounded bottom-up CEGAR schedule: `rem=4` clears localized deep pockets and `rem=6`
    // clears mid-level subtrees (`<= 8` ancestors).
    let mut rem_schedule: Vec<u32> = Vec::with_capacity(2);
    for r_try in [4u32, 6] {
        let r_eff = cfg.max_depth.min(r_try);
        if r_eff >= 3 && !rem_schedule.contains(&r_eff) {
            rem_schedule.push(r_eff);
        }
    }

    for rem in rem_schedule {
        let cur_mem = raw_tree_bytes(nodes, oblique_normals, global_pool, leaves);
        if cur_mem >= cfg.max_memory_bytes || leaves.len() >= cfg.max_leaves {
            break;
        }
        let d_sub = cfg.max_depth.saturating_sub(rem);
        let (tot_unc, tot_live, ancs) =
            collect_conflict_ancestors(nodes, oblique_normals, leaves, root_poly, d_sub);
        if tot_unc == 0 {
            break;
        }
        let max_ancs = if rem <= 4 { 64 } else { 8 };
        if ancs.is_empty() || ancs.len() > max_ancs {
            continue;
        }
        let n_cegar_rounds: usize = 2;
        let slack_total = cfg.max_leaves.saturating_sub(tot_live);
        let per_anc_slack = slack_total / ancs.len().max(1);
        let rem_mem = cfg.max_memory_bytes.saturating_sub(cur_mem);
        let per_anc_mem = (rem_mem / ancs.len().max(1))
            .max(64 * 1024)
            .min(cfg.max_memory_bytes);
        let n_anc = ancs.len();

        type CegarRes = Option<(SubtreeArena, u32)>;
        let mut results: Vec<CegarRes> = (0..n_anc).map(|_| None).collect();
        let factors_ref: &[PreFactoredLdlt] = &global_pool.factors;

        let run_one = |anc: &ConflictAncestor,
                       ows: &mut OnlineWorkspace,
                       cws: &mut CertWorkspace,
                       pws: &mut ProbeWorkspace|
         -> CegarRes {
            let max_sub_leaves = (anc.cur_leaves + per_anc_slack).min(1usize << rem.min(10));
            let anc_mem = per_anc_mem
                .saturating_add(anc.cur_leaves.saturating_mul(
                    std::mem::size_of::<SplitNode>() + std::mem::size_of::<CertifiedLeaf>() + 512,
                ))
                .min(cfg.max_memory_bytes);
            let parent_r = find_polytope_center(&anc.poly, cws)
                .map(|(_, r)| r)
                .unwrap_or(0.0);
            let mut pool = CegarConflictPool::new(p, d_sub);
            let _ = harvest_failed_leaves_into_pool(
                qp,
                &anc.poly,
                &anc.failed_leaves,
                factors_ref,
                cfg,
                &mut pool,
                cws,
                pws,
            );
            let mut best_unc = anc.cur_unc;
            let mut best_out: CegarRes = None;
            let mut tie_cand: Option<(SubtreeArena, u32)> = None;
            let repair_cap = if rem <= 4 { 8 } else { 12 };

            // Phase A: 2 fast pure critical-hyperplane arrangement trials (~0.1-1.5s each) +
            // `local_rem=1` CEGIS repair (for `u <= 4`).
            let phase_a_modes: &[CegarMode] = &[CegarMode::CritOnlyBal, CegarMode::CritOnlySw];
            for &cmode in phase_a_modes {
                pool.mode = cmode;
                let mut arena = SubtreeArena::new(p);
                let sub_root = arena.build_bfs_with_cegar(
                    qp,
                    solver,
                    anc.poly.clone(),
                    d_sub,
                    0,
                    parent_r,
                    None,
                    None,
                    false,
                    max_sub_leaves,
                    anc_mem,
                    Some(&pool),
                    cfg,
                    ows,
                    cws,
                    pws,
                );
                let mut u = arena.leaves.iter().filter(|l| !l.certified).count();
                if u > 0 && u <= repair_cap && !arena.nodes.is_empty() && sub_root == 0 {
                    let mut sub_d = arena.max_depth;
                    repair_arena_bottom_up(
                        qp,
                        solver,
                        &anc.poly,
                        &mut arena,
                        &mut sub_d,
                        d_sub,
                        1,
                        u > 4,
                        max_sub_leaves,
                        anc_mem,
                        cfg,
                        ows,
                        cws,
                        pws,
                    );
                    arena.max_depth = sub_d;
                    u = arena.leaves.iter().filter(|l| !l.certified).count();
                }
                let fits =
                    arena.leaves.len() <= max_sub_leaves && arena.estimated_bytes(0) <= anc_mem;
                if u < best_unc && fits {
                    best_unc = u;
                    if best_unc == 0 {
                        best_out = Some((arena, sub_root));
                        break;
                    }
                    if u <= best_unc + 3 {
                        let new_failed = collect_arena_failed_leaves(
                            &arena.nodes,
                            &arena.oblique_normals,
                            &arena.leaves,
                            sub_root,
                            &anc.poly,
                        );
                        let _ = harvest_failed_leaves_into_pool(
                            qp,
                            &anc.poly,
                            &new_failed[..new_failed.len().min(8)],
                            &arena.pool.factors,
                            cfg,
                            &mut pool,
                            cws,
                            pws,
                        );
                    }
                    best_out = Some((arena, sub_root));
                } else if best_out.is_none()
                    && tie_cand.is_none()
                    && fits
                    && u == 1
                    && anc.cur_unc == 1
                    && !arena.nodes.is_empty()
                    && sub_root == 0
                {
                    tie_cand = Some((arena, sub_root));
                }
            }

            // Phase B: Conflict-guided CEGAR rounds (skipped entirely if Phase A already hit 0).
            if best_unc > 0 && !pool.pairs.is_empty() {
                pool.mode = CegarMode::ConflictGuided;
                for round in 0..n_cegar_rounds {
                    pool.prefer_cr_over_bal = round >= 1;
                    pool.root_rank_skip = round.saturating_sub(1);
                    let mut arena = SubtreeArena::new(p);
                    let sub_root = arena.build_bfs_with_cegar(
                        qp,
                        solver,
                        anc.poly.clone(),
                        d_sub,
                        0,
                        parent_r,
                        None,
                        None,
                        false,
                        max_sub_leaves,
                        anc_mem,
                        Some(&pool),
                        cfg,
                        ows,
                        cws,
                        pws,
                    );
                    let mut u = arena.leaves.iter().filter(|l| !l.certified).count();
                    if u > 0 && u <= repair_cap && !arena.nodes.is_empty() && sub_root == 0 {
                        let mut sub_d = arena.max_depth;
                        repair_arena_bottom_up(
                            qp,
                            solver,
                            &anc.poly,
                            &mut arena,
                            &mut sub_d,
                            d_sub,
                            1,
                            u > 4,
                            max_sub_leaves,
                            anc_mem,
                            cfg,
                            ows,
                            cws,
                            pws,
                        );
                        arena.max_depth = sub_d;
                        u = arena.leaves.iter().filter(|l| !l.certified).count();
                    }
                    let fits =
                        arena.leaves.len() <= max_sub_leaves && arena.estimated_bytes(0) <= anc_mem;
                    let improved = u < best_unc && fits;
                    if improved {
                        best_unc = u;
                        if best_unc == 0 {
                            best_out = Some((arena, sub_root));
                            break;
                        }
                    }
                    if round + 1 < n_cegar_rounds && (round == 0 || u <= best_unc + 3) {
                        let new_failed = collect_arena_failed_leaves(
                            &arena.nodes,
                            &arena.oblique_normals,
                            &arena.leaves,
                            sub_root,
                            &anc.poly,
                        );
                        let _ = harvest_failed_leaves_into_pool(
                            qp,
                            &anc.poly,
                            &new_failed[..new_failed.len().min(8)],
                            &arena.pool.factors,
                            cfg,
                            &mut pool,
                            cws,
                            pws,
                        );
                    }
                    if improved {
                        best_out = Some((arena, sub_root));
                    } else if best_out.is_none()
                        && tie_cand.is_none()
                        && fits
                        && u == 1
                        && anc.cur_unc == 1
                        && !arena.nodes.is_empty()
                        && sub_root == 0
                    {
                        tie_cand = Some((arena, sub_root));
                    }
                }
            }

            // Single final `local_rem = 2` polish on `best_out` (or a single `u == 1` tie
            // candidate when `cur_unc == 1`) to close remaining deep-pocket remnants to 0.
            if best_unc > 0 && best_unc <= 2 {
                if let Some((ref mut best_arena, best_root)) = best_out {
                    if !best_arena.nodes.is_empty() && best_root == 0 {
                        let mut sub_d = best_arena.max_depth;
                        repair_arena_bottom_up(
                            qp,
                            solver,
                            &anc.poly,
                            best_arena,
                            &mut sub_d,
                            d_sub,
                            2,
                            false,
                            max_sub_leaves,
                            anc_mem,
                            cfg,
                            ows,
                            cws,
                            pws,
                        );
                        best_arena.max_depth = sub_d;
                    }
                } else if let Some((mut tie_arena, tie_root)) = tie_cand {
                    let mut sub_d = tie_arena.max_depth;
                    repair_arena_bottom_up(
                        qp,
                        solver,
                        &anc.poly,
                        &mut tie_arena,
                        &mut sub_d,
                        d_sub,
                        2,
                        false,
                        max_sub_leaves,
                        anc_mem,
                        cfg,
                        ows,
                        cws,
                        pws,
                    );
                    tie_arena.max_depth = sub_d;
                    let u2 = tie_arena.leaves.iter().filter(|l| !l.certified).count();
                    if u2 < best_unc
                        && tie_arena.leaves.len() <= max_sub_leaves
                        && tie_arena.estimated_bytes(0) <= anc_mem
                    {
                        best_out = Some((tie_arena, tie_root));
                    }
                }
            }
            best_out
        };

        if n_threads <= 1 || n_anc == 1 {
            let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
            let mut cws = CertWorkspace::new();
            let mut pws = ProbeWorkspace::new(qp);
            for (anc, slot) in ancs.iter().zip(results.iter_mut()) {
                *slot = run_one(anc, &mut ows, &mut cws, &mut pws);
            }
        } else {
            let n_workers = n_threads.min(n_anc);
            let chunk_sz = n_anc.div_ceil(n_workers);
            let mut chunks: Vec<(&[ConflictAncestor], &mut [CegarRes])> =
                Vec::with_capacity(n_workers);
            let mut rem_res = results.as_mut_slice();
            let mut idx = 0usize;
            while idx < n_anc {
                let take = chunk_sz.min(n_anc - idx);
                let (rh, rt) = rem_res.split_at_mut(take);
                chunks.push((&ancs[idx..idx + take], rh));
                rem_res = rt;
                idx += take;
            }
            run_scoped_batch(chunks, |(anc_slice, out_slice)| {
                let mut ows = OnlineWorkspace::new(qp.raw.n, qp.raw.m);
                let mut cws = CertWorkspace::new();
                let mut pws = ProbeWorkspace::new(qp);
                for (anc, slot) in anc_slice.iter().zip(out_slice.iter_mut()) {
                    *slot = run_one(anc, &mut ows, &mut cws, &mut pws);
                }
            });
        }

        let mut spliced_any = false;
        let mut tracked_mem = cur_mem;
        let mut tracked_leaves = tot_live;
        for (anc, res_opt) in ancs.into_iter().zip(results) {
            if let Some((arena, sub_root)) = res_opt {
                let added_mem = arena.estimated_bytes(0);
                let next_leaves = tracked_leaves
                    .saturating_sub(anc.cur_leaves)
                    .saturating_add(arena.leaves.len());
                if tracked_mem.saturating_add(added_mem) > cfg.max_memory_bytes
                    || next_leaves > cfg.max_leaves
                {
                    continue;
                }
                tracked_mem = tracked_mem.saturating_add(added_mem);
                tracked_leaves = next_leaves;
                splice_whole_arena_replacement(
                    nodes,
                    oblique_normals,
                    global_pool,
                    leaves,
                    max_depth,
                    p,
                    anc.node_idx,
                    anc.parent_node,
                    arena,
                    sub_root,
                );
                spliced_any = true;
            }
        }
        if spliced_any {
            compact_tree(nodes, oblique_normals, global_pool, leaves, max_depth, p);
            if leaves.iter().all(|l| l.certified) {
                break;
            }
        }
    }
}

/// Add each leaf's exact unique root-to-leaf tree traversal FLOPs (`1` per axis split,
/// `2 * p + 1` per oblique split) into `leaf.certified_max_flops` and mark
/// `leaf.includes_traversal_flops = true` so per-leaf budgets and `global_certified_stats` match
/// `CertifiedActiveSetTree::eval_with_ws` identically without double-counting traversal.
fn add_traversal_flops_to_leaves(nodes: &[SplitNode], leaves: &mut [CertifiedLeaf], p: usize) {
    if leaves.is_empty() {
        return;
    }
    if nodes.is_empty() {
        for leaf in leaves.iter_mut() {
            leaf.includes_traversal_flops = true;
        }
        return;
    }
    let oblique_cost = (p as u64).saturating_mul(2).saturating_add(1);
    let mut stack: Vec<(u32, u64)> = Vec::with_capacity(64);
    stack.push((0u32, 0u64));
    while let Some((handle, path_flops)) = stack.pop() {
        if (handle & LEAF_TAG_BIT) != 0 {
            let lid = (handle & !LEAF_TAG_BIT) as usize;
            if let Some(leaf) = leaves.get_mut(lid) {
                if !leaf.includes_traversal_flops {
                    leaf.certified_max_flops = leaf.certified_max_flops.saturating_add(path_flops);
                    leaf.includes_traversal_flops = true;
                }
            }
        } else if let Some(node) = nodes.get(handle as usize) {
            let step = if node.axis >= 0 { 1u64 } else { oblique_cost };
            let next_flops = path_flops.saturating_add(step);
            stack.push((node.right, next_flops));
            stack.push((node.left, next_flops));
        }
    }
}

fn finalize_tree(
    nodes: Vec<SplitNode>,
    oblique_normals: Vec<f64>,
    factors: Vec<PreFactoredLdlt>,
    mut leaves: Vec<CertifiedLeaf>,
    max_depth: u32,
    p: usize,
    t0: Instant,
) -> Result<(ShallowHybridTree, HybridTreeBuildReport), String> {
    if leaves.len() >= LEAF_TAG_BIT as usize || nodes.len() >= LEAF_TAG_BIT as usize {
        return Err("tree exceeded 31-bit handle capacity".to_string());
    }
    add_traversal_flops_to_leaves(&nodes, &mut leaves, p);
    let tree = ShallowHybridTree {
        p,
        nodes,
        oblique_normals,
        factors,
        leaves,
        max_depth,
    };
    let (all_certified, certified_max_iters, certified_max_flops) = tree.global_certified_stats();
    let certified_leaves = tree.leaves.iter().filter(|l| l.certified).count();
    let certified_max_k = tree
        .leaves
        .iter()
        .map(|l| l.certified_max_k)
        .max()
        .unwrap_or(0);
    let tree_traversal_flops = tree.tree_traversal_flops();
    let memory_bytes = tree.memory_bytes();
    let report = HybridTreeBuildReport {
        all_certified,
        certified_leaves,
        total_leaves: tree.leaves.len(),
        unique_factors: tree.factors.len(),
        max_depth: tree.max_depth,
        certified_max_iters,
        certified_max_k,
        certified_max_flops,
        tree_traversal_flops,
        memory_bytes,
        build_secs: t0.elapsed().as_secs_f64(),
    };
    Ok((tree, report))
}
