//! Semi-explicit hybrid mpQP/mpLP evaluation engine (`HybridEvaluator`).
//!
//! # Architectural Boundary
//! Combines a compact memory-bounded Top-$K$ explicit critical-region table with an exact
//! facet-hyperplane Binary Space Partition (BSP) tree, a normalized Chebyshev-center KD-tree
//! using Apollonius signed Chebyshev-ball distance, authorized active-set warm-starting, and
//! zero-trust exact [`OnlineSolver`] fallback. Contains zero `unsafe` blocks (all SIMD kernels
//! reside in `evaluator_simd`).
//!
//! # Three-Stage Zero-Trust Pipeline
//! 1. **Stage 1 (`HybridPath::ExplicitHit`)**: Scale-invariant domain check (`[thmin, thmax]` and
//!    `A_th^T theta <= b_th`) followed by $O(1)$ trajectory region locality and Exact Facet-Hyperplane
//!    BSP traversal. Accepts a region ONLY when `theta` is strictly interior (`viol < -1e-12` in
//!    normalized `[-1, 1]^p` coordinates with 106-bit EFT escalation near zero, and never accepts
//!    zero-halfspace regions when `m > 0`). Boundary/near-boundary hits (`-1e-12 <= viol <= 1e-11`)
//!    route to Stage 2/3 with that region's active set as a zero-trust guard hint.
//! 2. **Stage 2 (`HybridPath::WarmStart`)**: On a Stage 1 miss or boundary guard for strictly convex
//!    QPs, tries the guard region active set, caller trajectory active set (`eval_warm` /
//!    `eval_trajectory`), and Apollonius nearest Top-$K$ Chebyshev-ball active set
//!    (`argmin_i (||theta_norm - c_i||_2 - r_i)`), running bounded direct KKT add/drop repair on
//!    [`OnlineSolver`] and accepting ONLY certified `<= 1e-9` original-space KKT solutions.
//! 3. **Stage 3 (`HybridPath::ColdFallback`)**: Falls back seamlessly to full exact
//!    [`OnlineSolver::solve_at_warm_noalloc`] for `K == 0`, infeasible queries, LP/PSD-QP canonical
//!    minimum-norm solves, or degenerate corners.
//!
//! # Key Types & Entry Points
//! - [`HybridEvaluator`]: Top-$K$ [`ExplicitSolution`] + Exact BSP + Apollonius KD-tree + [`OnlineSolver`].
//! - [`HybridWorkspace`]: Reusable allocation-free scratch buffers for single, trajectory, and batch calls.
//! - [`HybridPath`], [`HybridOutcome`], [`HybridResult`], [`HybridBatchResult`], [`HybridStats`],
//!   and [`HybridMemoryReport`]: Structured evaluation outcomes and RAM telemetry.
//! - [`TopKRanking`], [`truncate_top_k_solution`], [`truncate_top_k_solution_with_ranking`], &
//!   [`estimate_explicit_solution_bytes`]: Deterministic geometric Top-$K$ selection (exact
//!   inscribed cross-polytope volume proxy + exact Chebyshev ball upgrade) and memory accounting.

use std::cmp::Ordering;

use empqp_core::active_set::ActiveSetKey;
use empqp_core::cpu::{fmadd, AlignedVec, CpuTier};
use empqp_core::eft::eft_affine_sub;
#[cfg(test)]
use empqp_core::linalg::verify_kkt_orig;
use empqp_core::lp::ChebStatus;
use empqp_core::lp_f32::{solve_chebyshev_ball_lp_fast, ChebLpScratch};
use empqp_core::types::{
    EvalStatus, ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags, SolveDiagnostics,
};

use crate::evaluator::{
    eval_halfspace_violation_scalar, is_in_parameter_domain_common, resolve_parallel_batch_plan,
    run_scoped_batch, EvalPrecision, REGION_NONE,
};
use crate::evaluator_simd::{self, ApolloniusScanState};
use crate::index::preprocess::{
    normalize_halfspace_row_eft, polish_solution_laws_in_place, CanonicalPartition,
    CenteredHalfspaces, RegionAabbBounds,
};
use crate::index::tondel_ohdd::{
    OhddLayoutOrder, OhddPlanePrecision, OhddSplitObjective, TondelOhdd, TondelOhddConfig,
};
use crate::solver::{OnlineSolver, OnlineStatus, OnlineWorkspace};

/// Strict interior normalized `[-1, 1]^p` threshold required to accept a Stage 1 explicit hit.
///
/// Any point with `viol >= -1e-12` (boundary or near-boundary) is routed to Stage 2/3 for full
/// original-space `<= 1e-9` KKT certification rather than relying on primal-only checks.
const STAGE1_STRICT_INTERIOR_CUTOFF: f64 = -1e-12;

/// Upper normalized violation bound for capturing a near-boundary region as a Stage 2 guard hint.
const EXPLICIT_GUARD_TOL: f64 = 1e-11;

/// Normalized `[-1, 1]^p` boundary tolerance for parameter domain membership checks (`Theta`).
const DOMAIN_TOL: f64 = 1e-7;

/// Hard KKT residual acceptance threshold matching the frozen `empQP 1.0` contract.
const KKT_CERT_TOL: f64 = 1e-9;

/// Default lower floor for bounded direct KKT add/drop repair steps in Stage 2.
const DEFAULT_MAX_REPAIR_STEPS: usize = 8;

/// Normalized Chebyshev-center KD-tree leaf sizing and visit cap for Stage 2 Apollonius NN search.
const KD_LEAF_CAP: usize = 16;
const KD_MAX_LEAVES_VISIT: usize = 16;

/// Exact Tøndel-OHDD dual-branch query guard tolerance (`100%` Top-$K$ recall, `< 0.6 us` Stage 1).
const BSP_QUERY_EPS: f64 = 1e-7;

/// Execution path taken by [`HybridEvaluator`] for a query `theta`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HybridPath {
    /// Stage 1: strict-interior hit in the Top-$K$ explicit table (`0` QP/LP iterations).
    ExplicitHit,
    /// Stage 2: certified `<= 1e-9` KKT solution via authorized active-set warm-start.
    WarmStart,
    /// Stage 3: certified `<= 1e-9` KKT solution via full cold [`OnlineSolver`] fallback.
    ColdFallback,
    /// Query `theta` is non-finite or lies outside `[thmin, thmax]` / `A_th^T theta <= b_th`.
    OutOfDomain,
    /// Query `theta` is inside `Theta` and certified primal-infeasible by [`OnlineSolver`].
    Infeasible,
    /// [`OnlineSolver`] could not certify a `<= 1e-9` KKT residual.
    NumericalError,
}

impl HybridPath {
    /// Map this execution path to the coarse [`EvalStatus`] taxonomy.
    #[inline]
    pub const fn to_eval_status(self) -> EvalStatus {
        match self {
            Self::ExplicitHit => EvalStatus::HitExplicit,
            Self::WarmStart | Self::ColdFallback => EvalStatus::HitOnlineFallback,
            Self::OutOfDomain => EvalStatus::OutOfDomain,
            Self::Infeasible => EvalStatus::Infeasible,
            Self::NumericalError => EvalStatus::NumericalError,
        }
    }
}

/// Allocation-free scalar outcome returned by [`HybridEvaluator::eval_single_into`] and
/// [`HybridEvaluator::eval_warm_into`].
///
/// On [`HybridPath::ExplicitHit`], `objective` is set to `f64::INFINITY` to avoid an extra
/// `O(n^2)` Hessian product on the sub-microsecond fast path and `kkt_residual` is `0.0`
/// (strict interior of a certified region). On [`HybridPath::WarmStart`] and
/// [`HybridPath::ColdFallback`], `objective` is the exact quadratic/linear objective and
/// `kkt_residual` is the certified original-space scaled KKT residual (`<= 1e-9`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HybridOutcome {
    pub path: HybridPath,
    pub status: EvalStatus,
    /// Matched region index (`0..K`) inside the Top-$K$ table on [`HybridPath::ExplicitHit`].
    pub region_idx: Option<usize>,
    /// Matched region index inside the source full [`ExplicitSolution`] on [`HybridPath::ExplicitHit`].
    pub orig_region_idx: Option<usize>,
    /// Top-$K$ index (`0..K`) of the region hint used when Stage 2 warm-start succeeded.
    pub nearest_hint_idx: Option<usize>,
    pub objective: f64,
    pub kkt_residual: f64,
    pub iterations: usize,
}

/// Owned single-query result returned by [`HybridEvaluator::eval_single`] and
/// [`HybridEvaluator::eval_warm`].
#[derive(Clone, Debug, PartialEq)]
pub struct HybridResult {
    pub path: HybridPath,
    pub status: EvalStatus,
    pub region_idx: Option<usize>,
    pub orig_region_idx: Option<usize>,
    pub nearest_hint_idx: Option<usize>,
    pub z: Vec<f64>,
    /// Certified active inequality set (`0..m`, excluding equalities) for trajectory chaining.
    pub active_set: ActiveSetKey,
    pub objective: Option<f64>,
    pub kkt_residual: f64,
    pub iterations: usize,
}

/// Owned batch evaluation output returned by [`HybridEvaluator::eval_batch`],
/// [`HybridEvaluator::eval_batch_parallel`], and [`HybridEvaluator::eval_trajectory`].
#[derive(Clone, Debug, PartialEq)]
pub struct HybridBatchResult {
    /// Row-major `[n_queries * n]` primal decision vectors.
    pub z: Vec<f64>,
    /// Per-query hybrid execution path `[n_queries]`.
    pub paths: Vec<HybridPath>,
    /// Per-query [`EvalStatus`] `[n_queries]`.
    pub status: Vec<EvalStatus>,
    /// Per-query matched Top-$K$ region index `[n_queries]` (`REGION_NONE` when not `ExplicitHit`).
    pub regions: Vec<u32>,
    /// Per-query active-set iteration count `[n_queries]` (`0` on `ExplicitHit`).
    pub iterations: Vec<u32>,
}

/// Aggregated telemetry counts over a batch or trajectory evaluation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HybridStats {
    pub total: usize,
    pub explicit_hits: usize,
    pub warm_starts: usize,
    pub cold_fallbacks: usize,
    pub out_of_domain: usize,
    pub infeasible: usize,
    pub numerical_errors: usize,
    pub total_iterations: usize,
}

impl HybridStats {
    /// Aggregate statistics from per-query paths and iteration counts.
    pub fn from_paths(paths: &[HybridPath], iterations: &[u32]) -> Self {
        let mut s = Self {
            total: paths.len(),
            ..Self::default()
        };
        for (i, &path) in paths.iter().enumerate() {
            match path {
                HybridPath::ExplicitHit => s.explicit_hits += 1,
                HybridPath::WarmStart => s.warm_starts += 1,
                HybridPath::ColdFallback => s.cold_fallbacks += 1,
                HybridPath::OutOfDomain => s.out_of_domain += 1,
                HybridPath::Infeasible => s.infeasible += 1,
                HybridPath::NumericalError => s.numerical_errors += 1,
            }
            if let Some(&it) = iterations.get(i) {
                s.total_iterations += it as usize;
            }
        }
        s
    }

    /// Fraction of queries resolved directly by Stage 1 explicit hits (`0.0..=1.0`).
    #[inline]
    pub fn explicit_hit_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.explicit_hits as f64) / (self.total as f64)
        }
    }

    /// Fraction of Stage 1 misses resolved by Stage 2 warm-start (`0.0..=1.0`).
    #[inline]
    pub fn warm_start_rate_on_misses(&self) -> f64 {
        let online_total = self.warm_starts + self.cold_fallbacks;
        if online_total == 0 {
            0.0
        } else {
            (self.warm_starts as f64) / (online_total as f64)
        }
    }
}

/// Transparent RAM accounting for a [`HybridEvaluator`] deployment (zero dead BVH overhead).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HybridMemoryReport {
    pub top_k_regions: usize,
    /// Heap bytes of the retained Top-$K$ [`ExplicitSolution`] payload (halfspaces, centers, laws).
    pub explicit_solution_bytes: usize,
    /// Heap bytes of the Exact Facet-Hyperplane BSP tree and LP-tightened normalized AABBs.
    pub bsp_index_bytes: usize,
    /// Heap bytes of the Apollonius Chebyshev-center KD-tree, SoA blocks, and active-set hints.
    pub nn_hint_bytes: usize,
    /// Total heap footprint of all Top-$K$ tables and indices (`explicit + bsp + nn`).
    pub total_table_bytes: usize,
}

/// Reusable allocation-free workspace for [`HybridEvaluator`] queries.
#[derive(Clone, Debug, Default)]
pub struct HybridWorkspace {
    pub online_ws: OnlineWorkspace,
    pub active_buf: Vec<usize>,
    pub feas_buf: Vec<usize>,
    pub theta_norm_buf: Vec<f64>,
    pub last_active_set: Option<ActiveSetKey>,
    pub last_hit_region: Option<usize>,
}

impl HybridWorkspace {
    /// Pre-size buffers for problem dimensions `(n, m, p)`.
    pub fn new(n: usize, m: usize, p: usize) -> Self {
        let mut ws = Self {
            online_ws: OnlineWorkspace::new(n, m),
            active_buf: Vec::with_capacity(n + 4),
            feas_buf: Vec::with_capacity(n + 4),
            theta_norm_buf: vec![0.0; p],
            last_active_set: None,
            last_hit_region: None,
        };
        ws.ensure_dims(n, m, p);
        ws
    }

    #[inline]
    pub(crate) fn ensure_dims(&mut self, n: usize, m: usize, p: usize) {
        self.online_ws.ensure_dims(n, m);
        if self.theta_norm_buf.len() != p {
            self.theta_norm_buf.resize(p, 0.0);
        }
        let target_cap = n + 4;
        if self.active_buf.capacity() < target_cap {
            self.active_buf.reserve(target_cap - self.active_buf.len());
        }
        if self.feas_buf.capacity() < target_cap {
            self.feas_buf.reserve(target_cap - self.feas_buf.len());
        }
    }

    /// Clear carried trajectory active-set and region-locality state.
    #[inline]
    pub fn reset_trajectory(&mut self) {
        self.last_active_set = None;
        self.last_hit_region = None;
    }
}

/// Estimate heap payload bytes of an [`ExplicitSolution`] (halfspaces, centers, laws, offsets, flags).
pub fn estimate_explicit_solution_bytes(sol: &ExplicitSolution) -> usize {
    let f64_elems = sol.theta_center.len()
        + sol.theta_scale.len()
        + sol.a_reg.len()
        + sol.b_reg.len()
        + sol.cheb_centers.len()
        + sol.cheb_radii_norm.len()
        + sol.f_z.len()
        + sol.g_z.len();
    let u64_elems = sol.region_halfspace_offsets.len() + sol.active_offsets.len();
    let u32_elems = sol.region_flags.len() + sol.active_indices.len();
    let aux_bytes = sol.aux.as_ref().map_or(0, |a| {
        (a.dual_offsets.len() * 8)
            + (a.dual_indices.len() * 4)
            + ((a.dual_f.len()
                + a.dual_g.len()
                + a.val_q.len()
                + a.val_c.len()
                + a.val_d.len()
                + a.out_f.len()
                + a.out_g.len())
                * 8)
    });
    f64_elems
        .saturating_mul(8)
        .saturating_add(u64_elems.saturating_mul(8))
        .saturating_add(u32_elems.saturating_mul(4))
        .saturating_add(aux_bytes)
}

fn validate_solution_structure(sol: &ExplicitSolution) -> Result<(), String> {
    let nr = sol.n_regions;
    let p = sol.p;
    if sol.n == 0 || p == 0 {
        return Err(format!(
            "invalid ExplicitSolution dimensions n={}, p={}",
            sol.n, p
        ));
    }
    if sol.region_halfspace_offsets.len() != nr + 1 {
        return Err(format!(
            "region_halfspace_offsets len {} != n_regions + 1 ({})",
            sol.region_halfspace_offsets.len(),
            nr + 1
        ));
    }
    if sol.active_offsets.len() != nr + 1 {
        return Err(format!(
            "active_offsets len {} != n_regions + 1 ({})",
            sol.active_offsets.len(),
            nr + 1
        ));
    }
    if sol.cheb_centers.len() != nr.saturating_mul(p) {
        return Err(format!(
            "cheb_centers len {} != n_regions * p ({})",
            sol.cheb_centers.len(),
            nr.saturating_mul(p)
        ));
    }
    if sol.cheb_radii_norm.len() != nr {
        return Err(format!(
            "cheb_radii_norm len {} != n_regions ({nr})",
            sol.cheb_radii_norm.len()
        ));
    }
    if sol.a_reg.len() != sol.b_reg.len().saturating_mul(p) {
        return Err(format!(
            "a_reg len {} != b_reg.len() * p ({})",
            sol.a_reg.len(),
            sol.b_reg.len().saturating_mul(p)
        ));
    }
    let last_hs = sol.region_halfspace_offsets[nr] as usize;
    if last_hs > sol.b_reg.len() {
        return Err(format!(
            "region_halfspace_offsets tail {last_hs} > b_reg.len() ({})",
            sol.b_reg.len()
        ));
    }
    let last_act = sol.active_offsets[nr] as usize;
    if last_act > sol.active_indices.len() {
        return Err(format!(
            "active_offsets tail {last_act} > active_indices.len() ({})",
            sol.active_indices.len()
        ));
    }
    for r in 0..nr {
        if sol.region_halfspace_offsets[r] > sol.region_halfspace_offsets[r + 1] {
            return Err(format!("non-monotonic region_halfspace_offsets at {r}"));
        }
        if sol.active_offsets[r] > sol.active_offsets[r + 1] {
            return Err(format!("non-monotonic active_offsets at {r}"));
        }
    }
    Ok(())
}

/// Geometric ranking policy used to select Top-$K$ critical regions from an [`ExplicitSolution`].
///
/// Canonical `empqp-offline` tables early-stop witness Chebyshev LPs once full-dimensionality is
/// certified, setting [`RegionFlags::IS_RADIUS_LOWER_BOUND`] on the vast majority of regions.
/// Ranking directly by stored `cheb_radii_norm` can severely mis-order large regions, whereas
/// upgrading `IS_RADIUS_LOWER_BOUND` regions to exact Chebyshev balls and scoring by inscribed
/// cross-polytope volume yields dramatically higher Stage-1 hit rates and tighter Stage-2
/// Apollonius warm-start distances.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TopKRanking {
    /// Recommended default: solves exact Chebyshev ball `(c_i^*, r_i^*)` for every region with
    /// [`RegionFlags::IS_RADIUS_LOWER_BOUND`] (parallelized with `std::thread::scope` when
    /// `n_regions >= 2048`), updates the retained Top-$K$ regions' `cheb_centers` &
    /// `cheb_radii_norm` while clearing `IS_RADIUS_LOWER_BOUND`, and scores each region by log
    /// inscribed cross-polytope volume `sum_j ln(t_j^+ + t_j^-)` from `c_i^*`.
    #[default]
    CrossPolytopeExact,
    /// Zero-LP fast mode: shoots `2p` axis-aligned rays from each region's existing stored center
    /// against its halfspaces and `[-1, 1]^p` domain box, ranking by log inscribed cross-polytope
    /// volume `sum_j ln(t_j^+ + t_j^-)`.
    CrossPolytopeZeroLp,
    /// Solves exact Chebyshev ball `(c_i^*, r_i^*)` for every region with
    /// [`RegionFlags::IS_RADIUS_LOWER_BOUND`], updates retained Top-$K$ centers/radii while
    /// clearing `IS_RADIUS_LOWER_BOUND`, and ranks by descending exact Chebyshev radius `r_i^*`.
    ExactChebyshevRadius,
    /// `O(N)` zero-LP ranking by descending stored `cheb_radii_norm` (preserves stored
    /// centers, radii, and flags unchanged).
    StoredRadius,
}

/// Minimum region count before `truncate_top_k_solution_with_ranking` fans out across worker threads.
const PARALLEL_RANK_MIN_REGIONS: usize = 2048;

#[inline]
fn cmp_region_by_score_desc(scores: &[f64], a: usize, b: usize) -> Ordering {
    let sa = scores[a];
    let sb = scores[b];
    let fa = if sa.is_finite() {
        sa
    } else {
        f64::NEG_INFINITY
    };
    let fb = if sb.is_finite() {
        sb
    } else {
        f64::NEG_INFINITY
    };
    fb.total_cmp(&fa).then_with(|| a.cmp(&b))
}

struct RegionNormCtx {
    p: usize,
    theta_center: Vec<f64>,
    theta_scale: Vec<f64>,
    free_dims: Vec<usize>,
}

impl RegionNormCtx {
    fn from_solution(full: &ExplicitSolution) -> Self {
        let p = full.p;
        let mut theta_center = vec![0.0f64; p];
        let mut theta_scale = vec![1.0f64; p];
        for j in 0..p {
            if let Some(&c) = full.theta_center.get(j) {
                if c.is_finite() {
                    theta_center[j] = c;
                }
            }
            if let Some(&s) = full.theta_scale.get(j) {
                if s.is_finite() && s >= 0.0 {
                    theta_scale[j] = s;
                }
            }
        }
        let free_dims: Vec<usize> = (0..p).filter(|&j| theta_scale[j] > 0.0).collect();
        Self {
            p,
            theta_center,
            theta_scale,
            free_dims,
        }
    }

    #[inline]
    fn p_eff(&self) -> usize {
        self.free_dims.len()
    }
}

#[derive(Default)]
struct RankScratch {
    cheb: ChebLpScratch,
    a_tmp: Vec<f64>,
    a_norm: Vec<f64>,
    b_norm: Vec<f64>,
    c_norm: Vec<f64>,
    t_pos: Vec<f64>,
    t_neg: Vec<f64>,
}

impl RankScratch {
    fn new(p: usize, p_eff: usize) -> Self {
        Self {
            cheb: ChebLpScratch::new(),
            a_tmp: vec![0.0; p],
            a_norm: Vec::with_capacity(32 * p_eff.max(1)),
            b_norm: Vec::with_capacity(32),
            c_norm: vec![0.0; p_eff],
            t_pos: vec![0.0; p_eff],
            t_neg: vec![0.0; p_eff],
        }
    }
}

#[inline]
fn resolve_rank_threads(n_items: usize) -> usize {
    const MIN_CHUNK_ITEMS: usize = 512;
    const MAX_RANK_THREADS: usize = 16;
    if n_items < PARALLEL_RANK_MIN_REGIONS {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, MAX_RANK_THREADS);
    avail.min((n_items / MIN_CHUNK_ITEMS).max(1))
}

#[inline]
fn region_is_radius_lower_bound(full: &ExplicitSolution, r: usize) -> bool {
    full.region_flags
        .get(r)
        .is_some_and(|&bits| RegionFlags(bits).contains(RegionFlags::IS_RADIUS_LOWER_BOUND))
}

/// Convert region `r`'s halfspaces to unit-normalized `[-1, 1]^{p_eff}` form using 106-bit EFT shift.
fn build_region_norm_halfspaces(
    full: &ExplicitSolution,
    norm: &RegionNormCtx,
    r: usize,
    a_tmp: &mut Vec<f64>,
    a_norm: &mut Vec<f64>,
    b_norm: &mut Vec<f64>,
) {
    let p = norm.p;
    let p_eff = norm.p_eff();
    let hs_s = full.region_halfspace_offsets[r] as usize;
    let hs_e = full.region_halfspace_offsets[r + 1] as usize;
    a_norm.clear();
    b_norm.clear();
    if a_tmp.len() != p {
        a_tmp.resize(p, 0.0);
    }

    for h in hs_s..hs_e {
        let row = &full.a_reg[h * p..(h + 1) * p];
        let (inv_n, b_hat) = normalize_halfspace_row_eft(
            row,
            full.b_reg[h],
            &norm.theta_center,
            &norm.theta_scale,
            a_tmp,
        );
        if inv_n > 0.0 {
            for &orig_j in &norm.free_dims {
                a_norm.push(a_tmp[orig_j]);
            }
            b_norm.push(b_hat);
        } else {
            let b_shift = eft_affine_sub(full.b_reg[h], row, &norm.theta_center);
            if !b_shift.is_finite() || b_shift < 0.0 {
                for _ in 0..p_eff {
                    a_norm.push(0.0);
                }
                b_norm.push(b_shift);
            }
        }
    }
}

/// Solve the exact normalized Chebyshev ball LP for region `r` over `[-1, 1]^{p_eff}` using
/// `empqp-core`'s certified solver (`allow_lb = false`, `r_cut = 0.0`).
///
/// On success, writes the exact normalized center into `sc.c_norm[..p_eff]` and returns the
/// certified inscribed exact radius `r_exact >= 0.0`.
fn solve_exact_chebyshev_region(
    full: &ExplicitSolution,
    norm: &RegionNormCtx,
    r: usize,
    sc: &mut RankScratch,
) -> Option<f64> {
    let p_eff = norm.p_eff();
    if p_eff == 0 {
        return None;
    }
    build_region_norm_halfspaces(full, norm, r, &mut sc.a_tmp, &mut sc.a_norm, &mut sc.b_norm);
    let q_norm = sc.b_norm.len();
    if q_norm == 0 {
        sc.c_norm[..p_eff].fill(0.0);
        return Some(1.0);
    }
    let res = solve_chebyshev_ball_lp_fast(
        &mut sc.cheb,
        &sc.a_norm,
        &sc.b_norm,
        None,
        q_norm,
        p_eff,
        true,
        0.0,
    );
    if res.status == ChebStatus::Optimal
        && res.radius.is_finite()
        && res.radius >= 0.0
        && res.center.len() == p_eff
        && res.center.iter().all(|v| v.is_finite())
    {
        sc.c_norm[..p_eff].copy_from_slice(res.center.as_slice());
        let r_exact = if res.r_lower_64.is_finite() && res.r_lower_64 >= 0.0 {
            res.radius.min(res.r_lower_64)
        } else {
            res.radius.max(0.0)
        };
        Some(r_exact)
    } else {
        None
    }
}

/// Shoot `2 * p_eff` axis-aligned rays from normalized center `c_norm` against unit-normalized
/// halfspaces `(a_norm, b_norm)` and the `[-1, 1]^{p_eff}` box, returning log cross-polytope volume
/// `sum_j ln(max(t_j^+ + t_j^-, 1e-300))`.
fn log_cross_polytope_from_norm(
    a_norm: &[f64],
    b_norm: &[f64],
    c_norm: &[f64],
    p_eff: usize,
    t_pos: &mut [f64],
    t_neg: &mut [f64],
) -> f64 {
    for fj in 0..p_eff {
        let cj = c_norm[fj];
        if !cj.is_finite() {
            return f64::NEG_INFINITY;
        }
        t_pos[fj] = (1.0 - cj).max(0.0);
        t_neg[fj] = (1.0 + cj).max(0.0);
    }
    for (h, &bh) in b_norm.iter().enumerate() {
        let row = &a_norm[h * p_eff..(h + 1) * p_eff];
        let slack = eft_affine_sub(bh, row, c_norm).max(0.0);
        for fj in 0..p_eff {
            let aj = row[fj];
            if aj > 1e-15 {
                let d = slack / aj;
                if d < t_pos[fj] {
                    t_pos[fj] = d;
                }
            } else if aj < -1e-15 {
                let d = slack / (-aj);
                if d < t_neg[fj] {
                    t_neg[fj] = d;
                }
            }
        }
    }
    let mut log_v = 0.0f64;
    for fj in 0..p_eff {
        log_v += (t_pos[fj] + t_neg[fj]).max(1e-300).ln();
    }
    log_v
}

/// Shoot `2 * p_eff` axis-aligned rays directly from original-coordinate center `c_orig` against
/// region `r`'s original halfspaces and `[-1, 1]^{p_eff}` box (106-bit EFT slack, zero LP calls).
fn log_cross_polytope_from_orig(
    full: &ExplicitSolution,
    norm: &RegionNormCtx,
    r: usize,
    c_orig: &[f64],
    t_pos: &mut [f64],
    t_neg: &mut [f64],
) -> f64 {
    if !c_orig.iter().all(|v| v.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let p = norm.p;
    let p_eff = norm.p_eff();
    for (fj, &orig_j) in norm.free_dims.iter().enumerate() {
        let cj_norm = (c_orig[orig_j] - norm.theta_center[orig_j]) / norm.theta_scale[orig_j];
        if !cj_norm.is_finite() {
            return f64::NEG_INFINITY;
        }
        t_pos[fj] = (1.0 - cj_norm).max(0.0);
        t_neg[fj] = (1.0 + cj_norm).max(0.0);
    }

    let hs_s = full.region_halfspace_offsets[r] as usize;
    let hs_e = full.region_halfspace_offsets[r + 1] as usize;
    for h in hs_s..hs_e {
        let row = &full.a_reg[h * p..(h + 1) * p];
        let slack = eft_affine_sub(full.b_reg[h], row, c_orig).max(0.0);
        let mut n2 = 0.0f64;
        for &orig_j in &norm.free_dims {
            let a_hat = row[orig_j] * norm.theta_scale[orig_j];
            n2 = fmadd(a_hat, a_hat, n2);
        }
        let nrm = n2.sqrt();
        if !(nrm > 1e-30 && nrm.is_finite()) {
            continue;
        }
        let eps_a = 1e-15 * nrm;
        for (fj, &orig_j) in norm.free_dims.iter().enumerate() {
            let a_hat = row[orig_j] * norm.theta_scale[orig_j];
            if a_hat > eps_a {
                let d = slack / a_hat;
                if d < t_pos[fj] {
                    t_pos[fj] = d;
                }
            } else if a_hat < -eps_a {
                let d = slack / (-a_hat);
                if d < t_neg[fj] {
                    t_neg[fj] = d;
                }
            }
        }
    }

    let mut log_v = 0.0f64;
    for fj in 0..p_eff {
        log_v += (t_pos[fj] + t_neg[fj]).max(1e-300).ln();
    }
    log_v
}

#[inline]
fn score_region_for_ranking(
    full: &ExplicitSolution,
    norm: &RegionNormCtx,
    r: usize,
    ranking: TopKRanking,
    sc: &mut RankScratch,
) -> f64 {
    match ranking {
        TopKRanking::StoredRadius => full.cheb_radii_norm[r],
        TopKRanking::CrossPolytopeZeroLp => log_cross_polytope_from_orig(
            full,
            norm,
            r,
            full.region_cheb_center(r),
            &mut sc.t_pos,
            &mut sc.t_neg,
        ),
        TopKRanking::ExactChebyshevRadius => {
            if region_is_radius_lower_bound(full, r) {
                solve_exact_chebyshev_region(full, norm, r, sc).unwrap_or(full.cheb_radii_norm[r])
            } else {
                full.cheb_radii_norm[r]
            }
        }
        TopKRanking::CrossPolytopeExact => {
            if region_is_radius_lower_bound(full, r)
                && solve_exact_chebyshev_region(full, norm, r, sc).is_some()
            {
                log_cross_polytope_from_norm(
                    &sc.a_norm,
                    &sc.b_norm,
                    &sc.c_norm,
                    norm.p_eff(),
                    &mut sc.t_pos,
                    &mut sc.t_neg,
                )
            } else {
                log_cross_polytope_from_orig(
                    full,
                    norm,
                    r,
                    full.region_cheb_center(r),
                    &mut sc.t_pos,
                    &mut sc.t_neg,
                )
            }
        }
    }
}

fn compute_ranking_scores(
    full: &ExplicitSolution,
    norm: &RegionNormCtx,
    ranking: TopKRanking,
) -> Vec<f64> {
    let nr = full.n_regions;
    let p_eff = norm.p_eff();
    let mut scores = vec![f64::NEG_INFINITY; nr];
    let n_threads = resolve_rank_threads(nr);
    if n_threads <= 1 {
        let mut sc = RankScratch::new(norm.p, p_eff);
        for (r, slot) in scores.iter_mut().enumerate() {
            *slot = score_region_for_ranking(full, norm, r, ranking, &mut sc);
        }
        return scores;
    }

    let chunk_len = nr.div_ceil(n_threads);
    let mut chunks = Vec::with_capacity(n_threads);
    let mut rem = scores.as_mut_slice();
    let mut start = 0usize;
    while !rem.is_empty() {
        let take = chunk_len.min(rem.len());
        let (head, tail) = rem.split_at_mut(take);
        chunks.push((start, head));
        start += take;
        rem = tail;
    }
    run_scoped_batch(chunks, |(base, dst)| {
        let mut sc = RankScratch::new(norm.p, p_eff);
        for (offset, slot) in dst.iter_mut().enumerate() {
            *slot = score_region_for_ranking(full, norm, base + offset, ranking, &mut sc);
        }
    });
    scores
}

fn fill_selected_cheb_metadata(
    full: &ExplicitSolution,
    norm: &RegionNormCtx,
    order: &[usize],
    upgrade_exact_cheb: bool,
    cheb_centers: &mut [f64],
    cheb_radii_norm: &mut [f64],
    region_flags: &mut [u32],
) {
    let p = norm.p;
    let p_eff = norm.p_eff();
    let k = order.len();
    let any_lb = upgrade_exact_cheb
        && p_eff > 0
        && order.iter().any(|&r| region_is_radius_lower_bound(full, r));

    if !any_lb {
        for (dst_idx, &orig_r) in order.iter().enumerate() {
            cheb_centers[dst_idx * p..(dst_idx + 1) * p]
                .copy_from_slice(full.region_cheb_center(orig_r));
            cheb_radii_norm[dst_idx] = full.cheb_radii_norm[orig_r];
            region_flags[dst_idx] = full.region_flags.get(orig_r).copied().unwrap_or(0);
        }
        return;
    }

    let write_one = |orig_r: usize,
                     c_out: &mut [f64],
                     r_out: &mut f64,
                     f_out: &mut u32,
                     sc: &mut RankScratch| {
        let flags = full.region_flags.get(orig_r).copied().unwrap_or(0);
        if RegionFlags(flags).contains(RegionFlags::IS_RADIUS_LOWER_BOUND) {
            if let Some(r_exact) = solve_exact_chebyshev_region(full, norm, orig_r, sc) {
                c_out.copy_from_slice(&norm.theta_center);
                for (fj, &orig_j) in norm.free_dims.iter().enumerate() {
                    c_out[orig_j] = fmadd(
                        norm.theta_scale[orig_j],
                        sc.c_norm[fj],
                        norm.theta_center[orig_j],
                    );
                }
                *r_out = r_exact;
                *f_out = flags & !RegionFlags::IS_RADIUS_LOWER_BOUND;
                return;
            }
        }
        c_out.copy_from_slice(full.region_cheb_center(orig_r));
        *r_out = full.cheb_radii_norm[orig_r];
        *f_out = flags;
    };

    let n_threads = resolve_rank_threads(k);
    if n_threads <= 1 {
        let mut sc = RankScratch::new(p, p_eff);
        for (dst_idx, &orig_r) in order.iter().enumerate() {
            write_one(
                orig_r,
                &mut cheb_centers[dst_idx * p..(dst_idx + 1) * p],
                &mut cheb_radii_norm[dst_idx],
                &mut region_flags[dst_idx],
                &mut sc,
            );
        }
        return;
    }

    let chunk_len = k.div_ceil(n_threads);
    let mut chunks = Vec::with_capacity(n_threads);
    let mut rem_ord = order;
    let mut rem_c = cheb_centers;
    let mut rem_r = cheb_radii_norm;
    let mut rem_f = region_flags;
    while !rem_ord.is_empty() {
        let take = chunk_len.min(rem_ord.len());
        let (o_head, o_tail) = rem_ord.split_at(take);
        let (c_head, c_tail) = rem_c.split_at_mut(take * p);
        let (r_head, r_tail) = rem_r.split_at_mut(take);
        let (f_head, f_tail) = rem_f.split_at_mut(take);
        chunks.push((o_head, c_head, r_head, f_head));
        rem_ord = o_tail;
        rem_c = c_tail;
        rem_r = r_tail;
        rem_f = f_tail;
    }
    run_scoped_batch(chunks, |(o_c, c_c, r_c, f_c)| {
        let mut sc = RankScratch::new(p, p_eff);
        for (i, &orig_r) in o_c.iter().enumerate() {
            write_one(
                orig_r,
                &mut c_c[i * p..(i + 1) * p],
                &mut r_c[i],
                &mut f_c[i],
                &mut sc,
            );
        }
    });
}

/// Extract a compact Top-$K$ [`ExplicitSolution`] using the recommended default
/// [`TopKRanking::CrossPolytopeExact`] policy (exact Chebyshev ball upgrade for
/// [`RegionFlags::IS_RADIUS_LOWER_BOUND`] regions + log inscribed cross-polytope volume ranking,
/// deterministic ascending index tie-break).
pub fn truncate_top_k_solution(
    full: &ExplicitSolution,
    top_k: usize,
) -> Result<(ExplicitSolution, Vec<usize>), String> {
    truncate_top_k_solution_with_ranking(full, top_k, TopKRanking::CrossPolytopeExact)
}

/// Extract a compact Top-$K$ [`ExplicitSolution`] under an explicit [`TopKRanking`] policy
/// (deterministic ascending original-index tie-break).
pub fn truncate_top_k_solution_with_ranking(
    full: &ExplicitSolution,
    top_k: usize,
    ranking: TopKRanking,
) -> Result<(ExplicitSolution, Vec<usize>), String> {
    validate_solution_structure(full)?;
    let (n, p, nr) = (full.n, full.p, full.n_regions);
    let k = top_k.min(nr);

    let norm = RegionNormCtx::from_solution(full);
    let mut order: Vec<usize> = if k == 0 {
        Vec::new()
    } else {
        let computed_scores = if ranking == TopKRanking::StoredRadius || norm.p_eff() == 0 {
            None
        } else {
            Some(compute_ranking_scores(full, &norm, ranking))
        };
        let scores: &[f64] = computed_scores.as_deref().unwrap_or(&full.cheb_radii_norm);

        let mut ord: Vec<usize> = (0..nr).collect();
        if k < nr {
            ord.select_nth_unstable_by(k, |&a, &b| cmp_region_by_score_desc(scores, a, b));
            ord.truncate(k);
        }
        ord.sort_unstable_by(|&a, &b| cmp_region_by_score_desc(scores, a, b));
        ord
    };

    let mut total_hs = 0usize;
    let mut total_act = 0usize;
    for &orig_r in &order {
        total_hs += (full.region_halfspace_offsets[orig_r + 1]
            - full.region_halfspace_offsets[orig_r]) as usize;
        total_act += (full.active_offsets[orig_r + 1] - full.active_offsets[orig_r]) as usize;
    }

    let has_laws = full.has_primal_laws();
    let mut region_halfspace_offsets = Vec::with_capacity(k + 1);
    let mut a_reg = Vec::with_capacity(total_hs * p);
    let mut b_reg = Vec::with_capacity(total_hs);
    let mut cheb_centers = vec![0.0f64; k * p];
    let mut cheb_radii_norm = vec![0.0f64; k];
    let mut region_flags = vec![0u32; k];
    let mut active_offsets = Vec::with_capacity(k + 1);
    let mut active_indices = Vec::with_capacity(total_act);
    let mut f_z = if has_laws {
        Vec::with_capacity(k * n * p)
    } else {
        Vec::new()
    };
    let mut g_z = if has_laws {
        Vec::with_capacity(k * n)
    } else {
        Vec::new()
    };

    region_halfspace_offsets.push(0u64);
    active_offsets.push(0u64);

    let upgrade_exact_cheb = matches!(
        ranking,
        TopKRanking::CrossPolytopeExact | TopKRanking::ExactChebyshevRadius
    );
    if k > 0 {
        fill_selected_cheb_metadata(
            full,
            &norm,
            &order,
            upgrade_exact_cheb,
            &mut cheb_centers,
            &mut cheb_radii_norm,
            &mut region_flags,
        );
    }

    for &orig_r in &order {
        let (a_slice, b_slice) = full.region_halfspaces(orig_r);
        a_reg.extend_from_slice(a_slice);
        b_reg.extend_from_slice(b_slice);
        region_halfspace_offsets.push(b_reg.len() as u64);

        let act = full.region_active_set(orig_r);
        active_indices.extend_from_slice(act);
        active_offsets.push(active_indices.len() as u64);

        if let Some((fz_r, gz_r)) = full.region_law(orig_r) {
            f_z.extend_from_slice(fz_r);
            g_z.extend_from_slice(gz_r);
        }
    }

    order.shrink_to_fit();

    let mut diag = SolveDiagnostics {
        n_regions: k,
        max_kkt_residual: full.diagnostics.max_kkt_residual,
        solve_time_secs: full.diagnostics.solve_time_secs,
        cpu_tier_used: full.diagnostics.cpu_tier_used.clone(),
        ..SolveDiagnostics::default()
    };
    if k == 0 {
        diag.max_kkt_residual = 0.0;
    }

    let top_sol = ExplicitSolution {
        status: full.status.clone(),
        problem_class: full.problem_class,
        n: full.n,
        m: full.m,
        p: full.p,
        min_norm_radius: full.min_norm_radius,
        theta_center: full.theta_center.clone(),
        theta_scale: full.theta_scale.clone(),
        n_regions: k,
        region_halfspace_offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags,
        active_offsets,
        active_indices,
        f_z,
        g_z,
        aux: None,
        diagnostics: diag,
    };
    Ok((top_sol, order))
}

// Law polishing and exact hyperplane decision-tree construction are unified in
// `crate::index::preprocess::polish_solution_laws_in_place` and `crate::index::tondel_ohdd::TondelOhdd`.

// ---------------------------------------------------------------------------
// Normalized Chebyshev-Center KD-Tree for Apollonius Stage 2 NN Lookup
// ---------------------------------------------------------------------------

/// Flat heap-free KD-tree node over normalized Top-$K$ Chebyshev centers `c_r in [-1, 1]^p`
/// supporting branch-and-bound Apollonius signed Chebyshev-ball distance search
/// `argmin_i (||theta_norm - c_i||_2 - r_i)`.
#[derive(Copy, Clone, Debug)]
struct CenterKdNode {
    left: u32,
    right: u32,
    leaf_start: u32,
    leaf_end: u32,
    leaf_block_start: u32,
    max_radius: f64,
}

#[inline]
fn point_box_dist2(lo: &[f64], hi: &[f64], pt: &[f64]) -> f64 {
    let mut d2 = 0.0f64;
    for j in 0..pt.len() {
        let t = pt[j];
        let diff = if t < lo[j] {
            lo[j] - t
        } else if t > hi[j] {
            t - hi[j]
        } else {
            0.0
        };
        d2 = fmadd(diff, diff, d2);
    }
    d2
}

// ---------------------------------------------------------------------------
// HybridEvaluator: Top-K Explicit Fast Path + Authorized Warm-Start + Cold Fallback
// ---------------------------------------------------------------------------

/// Semi-explicit three-stage zero-trust evaluator combining a compact Top-$K$ explicit solution,
/// Exact Facet-Hyperplane BSP tree (`< 0.6 us` Stage 1), Apollonius Chebyshev-ball KD-tree
/// warm-starting, and exact [`OnlineSolver`] fallback.
#[derive(Clone, Debug)]
pub struct HybridEvaluator {
    top_sol: ExplicitSolution,
    online: OnlineSolver,
    precision: EvalPrecision,
    max_repair_steps: usize,
    has_primal_laws: bool,
    top_k_count: usize,
    orig_region_indices: Vec<usize>,
    active_hints: Vec<ActiveSetKey>,
    inv_row_norm_box: Vec<f64>,
    reg_aabb_lo: Vec<f64>,
    reg_aabb_hi: Vec<f64>,
    ohdd: Option<TondelOhdd>,
    kd_nodes: Vec<CenterKdNode>,
    kd_lo: Vec<f64>,
    kd_hi: Vec<f64>,
    kd_order: Vec<usize>,
    centers_norm_soa: AlignedVec<f64>,
    radii_norm_soa: AlignedVec<f64>,
    theta_center: Vec<f64>,
    inv_scale_eff: Vec<f64>,
    dom_lo_pad: Vec<f64>,
    dom_hi_pad: Vec<f64>,
    ath_rows: Vec<f64>,
    bth_vals: Vec<f64>,
    ath_inv_norm_box: Vec<f64>,
    mem_report: HybridMemoryReport,
}

impl HybridEvaluator {
    /// Construct a [`HybridEvaluator`] selecting the Top-$K$ critical regions from `full` using
    /// the recommended default [`TopKRanking::CrossPolytopeExact`] policy and initializing an
    /// exact [`OnlineSolver`] from `raw`.
    pub fn from_top_k_solution(
        full: &ExplicitSolution,
        raw: &MpqpRaw,
        top_k: usize,
    ) -> Result<Self, String> {
        Self::from_top_k_solution_with_ranking(full, raw, top_k, TopKRanking::CrossPolytopeExact)
    }

    /// Construct a [`HybridEvaluator`] selecting the Top-$K$ critical regions from `full` under an
    /// explicit [`TopKRanking`] policy and initializing an exact [`OnlineSolver`] from `raw`.
    pub fn from_top_k_solution_with_ranking(
        full: &ExplicitSolution,
        raw: &MpqpRaw,
        top_k: usize,
        ranking: TopKRanking,
    ) -> Result<Self, String> {
        let online = OnlineSolver::from_raw(raw)?;
        Self::from_top_k_with_solver_ranked(full, online, top_k, ranking)
    }

    /// Construct a [`HybridEvaluator`] from `full` and an already-initialized [`OnlineSolver`]
    /// using the recommended default [`TopKRanking::CrossPolytopeExact`] policy.
    pub fn from_top_k_with_solver(
        full: &ExplicitSolution,
        online: OnlineSolver,
        top_k: usize,
    ) -> Result<Self, String> {
        Self::from_top_k_with_solver_ranked(full, online, top_k, TopKRanking::CrossPolytopeExact)
    }

    /// Construct a [`HybridEvaluator`] from `full` and an already-initialized [`OnlineSolver`]
    /// under an explicit [`TopKRanking`] policy.
    pub fn from_top_k_with_solver_ranked(
        full: &ExplicitSolution,
        online: OnlineSolver,
        top_k: usize,
        ranking: TopKRanking,
    ) -> Result<Self, String> {
        let raw = online.raw();
        if full.n != raw.n || full.m != raw.m || full.p != raw.p {
            return Err(format!(
                "dimension mismatch: solution (n={}, m={}, p={}) != raw (n={}, m={}, p={})",
                full.n, full.m, full.p, raw.n, raw.m, raw.p
            ));
        }

        let (mut top_sol, orig_region_indices) =
            truncate_top_k_solution_with_ranking(full, top_k, ranking)?;
        let k = top_sol.n_regions;
        let m = raw.m;
        let p = raw.p;
        let has_primal_laws = top_sol.has_primal_laws();

        let centered = CenteredHalfspaces::build(&top_sol, Some(raw), 0)?;
        let theta_center = centered.theta_center.clone();
        let scale_eff = centered.scale_eff.clone();
        let inv_scale_eff = centered.inv_scale.clone();

        polish_solution_laws_in_place(&mut top_sol, &online, &scale_eff);

        let mut dom_lo_pad = Vec::with_capacity(p);
        let mut dom_hi_pad = Vec::with_capacity(p);
        for j in 0..p {
            let pad = DOMAIN_TOL * scale_eff[j];
            dom_lo_pad.push(raw.thmin[j] - pad);
            dom_hi_pad.push(raw.thmax[j] + pad);
        }
        let ath_rows = centered.ath_rows.clone();
        let bth_vals = centered.bth_vals.clone();
        let ath_inv_norm_box = centered.ath_inv_norm_box.clone();
        let norm_centers = centered.norm_cheb_centers.clone();

        let mut active_hints = Vec::with_capacity(k);
        for r in 0..k {
            let mut key = ActiveSetKey::empty(m);
            for &idx_u32 in top_sol.region_active_set(r) {
                let idx = idx_u32 as usize;
                if idx < m && !online.is_eq[idx] {
                    key = key.with_inserted(idx);
                }
            }
            active_hints.push(key);
        }

        // Only build LP-tightened AABBs and unified Tøndel-OHDD when primal laws exist.
        // Use dedup_tol = 1e-11 << class_eps (1e-9) << BSP_QUERY_EPS (1e-7) for zero recall loss.
        let (inv_row_norm_box, reg_aabb_lo, reg_aabb_hi, ohdd) = if has_primal_laws && k > 0 {
            let aabb = RegionAabbBounds::build(&centered, 1e-8, true, 0);
            let canon = CanonicalPartition::build(&centered, 1e-11);
            let ocfg = TondelOhddConfig {
                objective: OhddSplitObjective::SahBal,
                layout: OhddLayoutOrder::Veb,
                plane_precision: OhddPlanePrecision::F64,
                max_leaf: 8,
                max_depth: 20,
                class_eps: 1e-9,
                eps_frag: BSP_QUERY_EPS,
                max_dual_branches: 32,
                allow_axis_medians: true,
                ..TondelOhddConfig::default()
            };
            let tree = TondelOhdd::build(&centered, &aabb, &canon, None, &ocfg);
            (centered.inv_row_norm_box, aabb.lo, aabb.hi, Some(tree))
        } else {
            (Vec::new(), Vec::new(), Vec::new(), None)
        };

        // Build flat normalized Chebyshev-center KD-tree and pack leaf 4-wide SoA Apollonius blocks.
        let mut kd_nodes = Vec::new();
        let mut kd_order: Vec<usize> = (0..k).collect();
        if k > 0 {
            kd_nodes.reserve((k / KD_LEAF_CAP).max(1) * 2 + 2);
            Self::build_center_kd_rec(&mut kd_nodes, &mut kd_order, 0, &norm_centers, p);
        }

        let mut total_leaf_blocks = 0usize;
        for node in &mut kd_nodes {
            if node.left == u32::MAX {
                node.leaf_block_start = total_leaf_blocks as u32;
                let count = (node.leaf_end - node.leaf_start) as usize;
                total_leaf_blocks += count.div_ceil(4);
            }
        }
        let mut centers_norm_soa = AlignedVec::from_elem(f64::INFINITY, total_leaf_blocks * p * 4);
        let mut radii_norm_soa = AlignedVec::from_elem(0.0f64, total_leaf_blocks * 4);
        let mut kd_lo = vec![f64::INFINITY; kd_nodes.len() * p];
        let mut kd_hi = vec![f64::NEG_INFINITY; kd_nodes.len() * p];

        for ni in (0..kd_nodes.len()).rev() {
            let node = kd_nodes[ni];
            let nbase = ni * p;
            if node.left == u32::MAX {
                let mut max_r = 0.0f64;
                let ls = node.leaf_start as usize;
                let le = node.leaf_end as usize;
                let mut blk = node.leaf_block_start as usize;
                let mut pos = ls;
                while pos < le {
                    let count = (le - pos).min(4);
                    let blk_base = blk * p * 4;
                    let rad_base = blk * 4;
                    for lane in 0..count {
                        let r = kd_order[pos + lane];
                        let rad = top_sol.cheb_radii_norm[r];
                        let rad_eff = if rad.is_finite() && rad > 0.0 {
                            rad
                        } else {
                            0.0
                        };
                        max_r = max_r.max(rad_eff);
                        radii_norm_soa[rad_base + lane] = rad_eff;
                        for j in 0..p {
                            let v = norm_centers[r * p + j];
                            centers_norm_soa[blk_base + j * 4 + lane] = v;
                            if v < kd_lo[nbase + j] {
                                kd_lo[nbase + j] = v;
                            }
                            if v > kd_hi[nbase + j] {
                                kd_hi[nbase + j] = v;
                            }
                        }
                    }
                    pos += 4;
                    blk += 1;
                }
                kd_nodes[ni].max_radius = max_r;
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let lbase = l * p;
                let rbase = r * p;
                for j in 0..p {
                    kd_lo[nbase + j] = kd_lo[lbase + j].min(kd_lo[rbase + j]);
                    kd_hi[nbase + j] = kd_hi[lbase + j].max(kd_hi[rbase + j]);
                }
                kd_nodes[ni].max_radius = kd_nodes[l].max_radius.max(kd_nodes[r].max_radius);
            }
        }

        let explicit_solution_bytes = estimate_explicit_solution_bytes(&top_sol);
        let bsp_index_bytes = inv_row_norm_box
            .len()
            .saturating_mul(8)
            .saturating_add((reg_aabb_lo.len() + reg_aabb_hi.len()).saturating_mul(8))
            .saturating_add(ohdd.as_ref().map_or(0, TondelOhdd::memory_bytes));
        let active_dyn_bytes: usize = active_hints
            .iter()
            .map(|key| match key {
                ActiveSetKey::Dyn(words) => words.len() * 8,
                _ => 0,
            })
            .sum();
        let nn_hint_bytes = centers_norm_soa
            .len()
            .saturating_mul(8)
            .saturating_add(radii_norm_soa.len().saturating_mul(8))
            .saturating_add((kd_lo.len() + kd_hi.len()).saturating_mul(8))
            .saturating_add(
                kd_nodes
                    .len()
                    .saturating_mul(std::mem::size_of::<CenterKdNode>()),
            )
            .saturating_add(kd_order.len().saturating_mul(std::mem::size_of::<usize>()))
            .saturating_add(
                active_hints
                    .len()
                    .saturating_mul(std::mem::size_of::<ActiveSetKey>()),
            )
            .saturating_add(active_dyn_bytes)
            .saturating_add(
                orig_region_indices
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            );
        let mem_report = HybridMemoryReport {
            top_k_regions: k,
            explicit_solution_bytes,
            bsp_index_bytes,
            nn_hint_bytes,
            total_table_bytes: explicit_solution_bytes
                .saturating_add(bsp_index_bytes)
                .saturating_add(nn_hint_bytes),
        };
        let default_repair = (raw.n + 2).clamp(DEFAULT_MAX_REPAIR_STEPS, 12);

        Ok(Self {
            top_sol,
            online,
            precision: EvalPrecision::AdaptiveEft106,
            max_repair_steps: default_repair,
            has_primal_laws,
            top_k_count: k,
            orig_region_indices,
            active_hints,
            inv_row_norm_box,
            reg_aabb_lo,
            reg_aabb_hi,
            ohdd,
            kd_nodes,
            kd_lo,
            kd_hi,
            kd_order,
            centers_norm_soa,
            radii_norm_soa,
            theta_center,
            inv_scale_eff,
            dom_lo_pad,
            dom_hi_pad,
            ath_rows,
            bth_vals,
            ath_inv_norm_box,
            mem_report,
        })
    }

    fn build_center_kd_rec(
        nodes: &mut Vec<CenterKdNode>,
        order: &mut [usize],
        offset: usize,
        norm_centers: &[f64],
        p: usize,
    ) -> u32 {
        let node_idx = nodes.len();
        if order.len() <= KD_LEAF_CAP {
            nodes.push(CenterKdNode {
                left: u32::MAX,
                right: u32::MAX,
                leaf_start: offset as u32,
                leaf_end: (offset + order.len()) as u32,
                leaf_block_start: 0,
                max_radius: 0.0,
            });
            return node_idx as u32;
        }

        let mut split_axis = 0usize;
        let mut best_span = -1.0f64;
        for j in 0..p {
            let mut cmin = f64::INFINITY;
            let mut cmax = f64::NEG_INFINITY;
            for &r in order.iter() {
                let v = norm_centers[r * p + j];
                if v < cmin {
                    cmin = v;
                }
                if v > cmax {
                    cmax = v;
                }
            }
            let span = cmax - cmin;
            if span > best_span {
                best_span = span;
                split_axis = j;
            }
        }

        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            norm_centers[a * p + split_axis]
                .total_cmp(&norm_centers[b * p + split_axis])
                .then_with(|| a.cmp(&b))
        });

        nodes.push(CenterKdNode {
            left: u32::MAX,
            right: u32::MAX,
            leaf_start: 0,
            leaf_end: 0,
            leaf_block_start: 0,
            max_radius: 0.0,
        });
        let (left_slice, right_slice) = order.split_at_mut(mid);
        let left_id = Self::build_center_kd_rec(nodes, left_slice, offset, norm_centers, p);
        let right_id = Self::build_center_kd_rec(nodes, right_slice, offset + mid, norm_centers, p);
        nodes[node_idx].left = left_id;
        nodes[node_idx].right = right_id;
        node_idx as u32
    }

    /// Builder helper to configure [`EvalPrecision`] (default: [`EvalPrecision::AdaptiveEft106`]).
    #[inline]
    pub fn with_precision(mut self, precision: EvalPrecision) -> Self {
        self.precision = precision;
        self
    }

    #[inline]
    pub fn set_precision(&mut self, precision: EvalPrecision) {
        self.precision = precision;
    }

    #[inline]
    pub fn precision(&self) -> EvalPrecision {
        self.precision
    }

    /// Configure the maximum number of Stage 2 direct KKT repair steps before cold fallback.
    #[inline]
    pub fn with_max_repair_steps(mut self, steps: usize) -> Self {
        self.max_repair_steps = steps;
        self
    }

    #[inline]
    pub fn top_k_count(&self) -> usize {
        self.top_k_count
    }

    /// Borrow the retained Top-$K$ [`ExplicitSolution`].
    #[inline]
    pub fn top_k_solution(&self) -> &ExplicitSolution {
        &self.top_sol
    }

    #[inline]
    pub fn online_solver(&self) -> &OnlineSolver {
        &self.online
    }

    #[inline]
    pub fn region_active_hint(&self, top_k_idx: usize) -> Option<&ActiveSetKey> {
        self.active_hints.get(top_k_idx)
    }

    #[inline]
    pub fn orig_region_index(&self, top_k_idx: usize) -> Option<usize> {
        self.orig_region_indices.get(top_k_idx).copied()
    }

    #[inline]
    pub fn memory_report(&self) -> HybridMemoryReport {
        self.mem_report
    }

    #[inline]
    pub fn new_workspace(&self) -> HybridWorkspace {
        let raw = self.online.raw();
        HybridWorkspace::new(raw.n, raw.m, raw.p)
    }

    #[inline]
    fn is_in_parameter_domain(&self, theta: &[f64]) -> bool {
        is_in_parameter_domain_common(
            theta,
            &self.dom_lo_pad,
            &self.dom_hi_pad,
            &self.ath_rows,
            &self.bth_vals,
            &self.ath_inv_norm_box,
            DOMAIN_TOL,
            self.precision,
        )
    }

    /// Pruned halfspace check over region `r` in `self.top_sol`, exiting early if any halfspace
    /// exceeds `EXPLICIT_GUARD_TOL`. Returns `f64::NEG_INFINITY` only if `n_hs == 0`.
    #[inline]
    fn region_violation_direct(&self, r: usize, theta: &[f64]) -> f64 {
        let p = self.top_sol.p;
        let hs_s = self.top_sol.region_halfspace_offsets[r] as usize;
        let hs_e = self.top_sol.region_halfspace_offsets[r + 1] as usize;
        let mut max_v = f64::NEG_INFINITY;
        for h in hs_s..hs_e {
            let v = eval_halfspace_violation_scalar(
                &self.top_sol.a_reg[h * p..(h + 1) * p],
                self.top_sol.b_reg[h],
                self.inv_row_norm_box[h],
                theta,
                0.0,
                self.precision,
            );
            if v > EXPLICIT_GUARD_TOL || v.is_nan() {
                return if v.is_nan() { f64::INFINITY } else { v };
            }
            if v > max_v {
                max_v = v;
            }
        }
        max_v
    }

    /// Strict-interior-only Stage 1 verification for region `r`.
    ///
    /// - Returns `Ok(0.0)` ONLY when `theta` lies strictly inside EVERY halfspace of `r`
    ///   (`viol < STAGE1_STRICT_INTERIOR_CUTOFF = -1e-12`, and never accepts `0`-halfspace
    ///   regions when `m > 0`) and `out_z` is finite.
    /// - Returns `Err(true)` for boundary / near-boundary queries (`-1e-12 <= viol <= 1e-11`, or
    ///   `0`-halfspace region with `m > 0`) so Stage 2/3 certifies full `<= 1e-9` KKT.
    /// - Returns `Err(false)` when `theta` is clearly outside region `r` (`viol > 1e-11`).
    #[inline]
    fn try_eval_region_direct(
        &self,
        r: usize,
        theta: &[f64],
        out_z: &mut [f64],
        tier: CpuTier,
    ) -> Result<f64, bool> {
        let hs_s = self.top_sol.region_halfspace_offsets[r] as usize;
        let hs_e = self.top_sol.region_halfspace_offsets[r + 1] as usize;
        if hs_s == hs_e && self.online.raw().m > 0 {
            return Err(true);
        }
        let viol = self.region_violation_direct(r, theta);
        if viol.is_nan() || viol > EXPLICIT_GUARD_TOL {
            return Err(false);
        }
        if viol >= STAGE1_STRICT_INTERIOR_CUTOFF {
            return Err(true);
        }
        let Some((fz, gz)) = self.top_sol.region_law(r) else {
            return Err(false);
        };
        evaluator_simd::eval_primal_law_simd(
            fz,
            gz,
            theta,
            self.top_sol.n,
            self.top_sol.p,
            out_z,
            self.precision,
            tier,
        );
        if out_z.iter().all(|v| v.is_finite()) {
            Ok(0.0)
        } else {
            Err(true)
        }
    }

    /// Best-first branch-and-bound Apollonius signed Chebyshev-ball distance search
    /// (`argmin_i (||theta_norm - c_i||_2 - r_i)`) over Top-$K$ normalized centers.
    fn search_apollonius_nn(&self, theta_norm: &[f64], tier: CpuTier) -> Option<usize> {
        if self.kd_nodes.is_empty() {
            return None;
        }
        let p = theta_norm.len();
        let mut state = ApolloniusScanState::new();
        let mut stack = [(0usize, 0.0f64); 64];
        let mut sp = 1usize;
        let root_d = point_box_dist2(&self.kd_lo[..p], &self.kd_hi[..p], theta_norm).sqrt();
        stack[0] = (0, root_d - self.kd_nodes[0].max_radius);
        let mut leaves_visited = 0usize;

        while sp > 0 {
            sp -= 1;
            let (ni, ap_lb) = stack[sp];
            if ap_lb > state.best_dist {
                continue;
            }
            let node = self.kd_nodes[ni];
            if node.left == u32::MAX {
                evaluator_simd::scan_leaf_apollonius_soa(
                    &self.centers_norm_soa,
                    &self.radii_norm_soa,
                    &self.kd_order,
                    node.leaf_start as usize,
                    node.leaf_end as usize,
                    node.leaf_block_start as usize,
                    theta_norm,
                    &mut state,
                    tier,
                );
                leaves_visited += 1;
                if leaves_visited >= KD_MAX_LEAVES_VISIT {
                    break;
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let l_lb = point_box_dist2(
                    &self.kd_lo[l * p..(l + 1) * p],
                    &self.kd_hi[l * p..(l + 1) * p],
                    theta_norm,
                )
                .sqrt()
                    - self.kd_nodes[l].max_radius;
                let r_lb = point_box_dist2(
                    &self.kd_lo[r * p..(r + 1) * p],
                    &self.kd_hi[r * p..(r + 1) * p],
                    theta_norm,
                )
                .sqrt()
                    - self.kd_nodes[r].max_radius;

                if l_lb <= r_lb {
                    if sp < stack.len() {
                        stack[sp] = (r, r_lb);
                        sp += 1;
                    }
                    if sp < stack.len() {
                        stack[sp] = (l, l_lb);
                        sp += 1;
                    }
                } else {
                    if sp < stack.len() {
                        stack[sp] = (l, l_lb);
                        sp += 1;
                    }
                    if sp < stack.len() {
                        stack[sp] = (r, r_lb);
                        sp += 1;
                    }
                }
            }
        }
        state.best_idx
    }

    #[inline]
    fn try_stage2_hint(
        &self,
        theta: &[f64],
        hint: &ActiveSetKey,
        nn_hint_idx: Option<usize>,
        out_z: &mut [f64],
        ws: &mut HybridWorkspace,
    ) -> Option<HybridOutcome> {
        let m = self.online.raw().m;
        hint.write_usize_indices(&mut ws.active_buf);
        let (OnlineStatus::Optimal, obj, kkt_res, iters) =
            self.online.try_warm_active_set_noalloc(
                theta,
                &ws.active_buf,
                self.max_repair_steps,
                &mut ws.feas_buf,
                &mut ws.online_ws,
            )?
        else {
            return None;
        };
        out_z.copy_from_slice(&ws.online_ws.z);
        ws.last_active_set = Some(ActiveSetKey::from_indices(m, &ws.online_ws.active_out));
        ws.last_hit_region = None;
        Some(HybridOutcome {
            path: HybridPath::WarmStart,
            status: EvalStatus::HitOnlineFallback,
            region_idx: None,
            orig_region_idx: None,
            nearest_hint_idx: nn_hint_idx,
            objective: obj,
            kkt_residual: kkt_res,
            iterations: iters,
        })
    }

    /// Evaluate a single independent query `theta` (allocating temporary workspace).
    pub fn eval_single(&self, theta: &[f64]) -> HybridResult {
        let mut ws = self.new_workspace();
        self.eval_warm_with_ws(theta, None, &mut ws)
    }

    /// Evaluate a single independent query `theta` reusing `ws`.
    pub fn eval_single_with_ws(&self, theta: &[f64], ws: &mut HybridWorkspace) -> HybridResult {
        ws.last_hit_region = None;
        self.eval_warm_with_ws(theta, None, ws)
    }

    /// Zero-allocation single-point evaluation writing `z*(theta)` directly into `out_z`.
    #[inline]
    pub fn eval_single_into(
        &self,
        theta: &[f64],
        out_z: &mut [f64],
        ws: &mut HybridWorkspace,
    ) -> HybridOutcome {
        ws.last_hit_region = None;
        self.eval_warm_into_with_tier(theta, None, out_z, ws, CpuTier::active())
    }

    /// Evaluate a query `theta` with an optional trajectory active-set hint `prev_active_set`.
    pub fn eval_warm(&self, theta: &[f64], prev_active_set: Option<&ActiveSetKey>) -> HybridResult {
        let mut ws = self.new_workspace();
        self.eval_warm_with_ws(theta, prev_active_set, &mut ws)
    }

    /// Evaluate a query `theta` with an optional trajectory active-set hint reusing `ws`.
    pub fn eval_warm_with_ws(
        &self,
        theta: &[f64],
        prev_active_set: Option<&ActiveSetKey>,
        ws: &mut HybridWorkspace,
    ) -> HybridResult {
        let raw = self.online.raw();
        let mut z = vec![0.0f64; raw.n];
        let out = self.eval_warm_into(theta, prev_active_set, &mut z, ws);
        let active_set = ws
            .last_active_set
            .clone()
            .unwrap_or_else(|| ActiveSetKey::empty(raw.m));
        HybridResult {
            path: out.path,
            status: out.status,
            region_idx: out.region_idx,
            orig_region_idx: out.orig_region_idx,
            nearest_hint_idx: out.nearest_hint_idx,
            z,
            active_set,
            objective: if out.objective.is_finite() {
                Some(out.objective)
            } else {
                None
            },
            kkt_residual: out.kkt_residual,
            iterations: out.iterations,
        }
    }

    /// Zero-allocation three-stage evaluation writing `z*(theta)` into `out_z`.
    #[inline]
    pub fn eval_warm_into(
        &self,
        theta: &[f64],
        prev_active_set: Option<&ActiveSetKey>,
        out_z: &mut [f64],
        ws: &mut HybridWorkspace,
    ) -> HybridOutcome {
        self.eval_warm_into_with_tier(theta, prev_active_set, out_z, ws, CpuTier::active())
    }

    pub(crate) fn eval_warm_into_with_tier(
        &self,
        theta: &[f64],
        prev_active_set: Option<&ActiveSetKey>,
        out_z: &mut [f64],
        ws: &mut HybridWorkspace,
        tier: CpuTier,
    ) -> HybridOutcome {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        let raw = self.online.raw();
        let (n, m, p) = (raw.n, raw.m, raw.p);
        assert_eq!(theta.len(), p, "theta length mismatch");
        assert_eq!(out_z.len(), n, "out_z length mismatch");
        ws.ensure_dims(n, m, p);

        if !self.is_in_parameter_domain(theta) {
            out_z.fill(0.0);
            ws.last_active_set = None;
            ws.last_hit_region = None;
            return HybridOutcome {
                path: HybridPath::OutOfDomain,
                status: EvalStatus::OutOfDomain,
                region_idx: None,
                orig_region_idx: None,
                nearest_hint_idx: None,
                objective: f64::INFINITY,
                kkt_residual: f64::INFINITY,
                iterations: 0,
            };
        }

        // Stage 1a: O(1) trajectory region-locality fast path.
        let mut stage1_guard_hint: Option<usize> = None;
        if self.has_primal_laws {
            if let Some(prev_r) = ws.last_hit_region {
                if prev_r < self.top_k_count {
                    match self.try_eval_region_direct(prev_r, theta, out_z, tier) {
                        Ok(viol) => {
                            ws.last_active_set = Some(self.active_hints[prev_r].clone());
                            ws.last_hit_region = Some(prev_r);
                            return HybridOutcome {
                                path: HybridPath::ExplicitHit,
                                status: EvalStatus::HitExplicit,
                                region_idx: Some(prev_r),
                                orig_region_idx: Some(self.orig_region_indices[prev_r]),
                                nearest_hint_idx: None,
                                objective: f64::INFINITY,
                                kkt_residual: viol,
                                iterations: 0,
                            };
                        }
                        Err(true) => stage1_guard_hint = Some(prev_r),
                        Err(false) => {}
                    }
                }
            }
        }

        // Stage 1b: Unified Tøndel-OHDD traversal (`O(log K)` dot products,
        // `100%` Top-$K$ recall, strict-interior-only acceptance).
        if self.top_k_count > 0 {
            for j in 0..p {
                ws.theta_norm_buf[j] = (theta[j] - self.theta_center[j]) * self.inv_scale_eff[j];
            }
            if self.has_primal_laws {
                if let Some(ohdd) = self.ohdd.as_ref() {
                    let last_hit = ws.last_hit_region;
                    let q_hat = &ws.theta_norm_buf[..p];
                    let direct_hit = ohdd.visit_leaves(q_hat, Some(BSP_QUERY_EPS), |regs| {
                        for &r_u32 in regs {
                            let r = r_u32 as usize;
                            if Some(r) == last_hit {
                                continue;
                            }
                            let rb = r * p;
                            let mut in_box = true;
                            for j in 0..p {
                                let t = q_hat[j];
                                if t < self.reg_aabb_lo[rb + j] - 1e-8
                                    || t > self.reg_aabb_hi[rb + j] + 1e-8
                                {
                                    in_box = false;
                                    break;
                                }
                            }
                            if !in_box {
                                continue;
                            }
                            match self.try_eval_region_direct(r, theta, out_z, tier) {
                                Ok(viol) => return Some((r, viol)),
                                Err(true) if stage1_guard_hint.is_none() => {
                                    stage1_guard_hint = Some(r);
                                }
                                Err(_) => {}
                            }
                        }
                        None
                    });
                    if let Some((r, viol)) = direct_hit {
                        ws.last_active_set = Some(self.active_hints[r].clone());
                        ws.last_hit_region = Some(r);
                        return HybridOutcome {
                            path: HybridPath::ExplicitHit,
                            status: EvalStatus::HitExplicit,
                            region_idx: Some(r),
                            orig_region_idx: Some(self.orig_region_indices[r]),
                            nearest_hint_idx: None,
                            objective: f64::INFINITY,
                            kkt_residual: viol,
                            iterations: 0,
                        };
                    }
                }
            }
        }

        // Stage 2: Authorized active-set warm-start (strictly convex QPs) with 2-slot dedup guard.
        if self.online.problem_class() == ProblemClass::StrictConvexQp {
            let mut tried_keys: [Option<&ActiveSetKey>; 2] = [None, None];
            let mut n_tried = 0usize;

            if let Some(r_guard) = stage1_guard_hint {
                let guard_key = &self.active_hints[r_guard];
                if let Some(out) = self.try_stage2_hint(theta, guard_key, Some(r_guard), out_z, ws)
                {
                    return out;
                }
                tried_keys[n_tried] = Some(guard_key);
                n_tried += 1;
            }
            if let Some(prev) = prev_active_set {
                if !tried_keys[..n_tried].contains(&Some(prev)) {
                    if let Some(out) = self.try_stage2_hint(theta, prev, None, out_z, ws) {
                        return out;
                    }
                    tried_keys[n_tried] = Some(prev);
                    n_tried += 1;
                }
            }
            if self.top_k_count > 0 {
                if let Some(nn_r) = self.search_apollonius_nn(&ws.theta_norm_buf, tier) {
                    let nn_key = &self.active_hints[nn_r];
                    if !tried_keys[..n_tried].contains(&Some(nn_key)) {
                        if let Some(out) =
                            self.try_stage2_hint(theta, nn_key, Some(nn_r), out_z, ws)
                        {
                            return out;
                        }
                    }
                }
            }
        }

        // Stage 3: Zero-trust exact cold fallback & KKT certification.
        let (st, obj, kkt_res, iters) =
            self.online
                .solve_at_warm_noalloc(theta, None, &mut ws.online_ws);
        ws.last_hit_region = None;
        match st {
            OnlineStatus::Optimal if kkt_res <= KKT_CERT_TOL => {
                out_z.copy_from_slice(&ws.online_ws.z);
                ws.last_active_set = Some(ActiveSetKey::from_indices(m, &ws.online_ws.active_out));
                HybridOutcome {
                    path: HybridPath::ColdFallback,
                    status: EvalStatus::HitOnlineFallback,
                    region_idx: None,
                    orig_region_idx: None,
                    nearest_hint_idx: None,
                    objective: if obj.is_finite() { obj } else { f64::INFINITY },
                    kkt_residual: kkt_res,
                    iterations: iters,
                }
            }
            OnlineStatus::Infeasible => {
                out_z.fill(0.0);
                ws.last_active_set = None;
                HybridOutcome {
                    path: HybridPath::Infeasible,
                    status: EvalStatus::Infeasible,
                    region_idx: None,
                    orig_region_idx: None,
                    nearest_hint_idx: None,
                    objective: f64::INFINITY,
                    kkt_residual: f64::INFINITY,
                    iterations: iters,
                }
            }
            _ => {
                out_z.fill(0.0);
                ws.last_active_set = None;
                HybridOutcome {
                    path: HybridPath::NumericalError,
                    status: EvalStatus::NumericalError,
                    region_idx: None,
                    orig_region_idx: None,
                    nearest_hint_idx: None,
                    objective: f64::INFINITY,
                    kkt_residual: if kkt_res.is_nan() {
                        f64::INFINITY
                    } else {
                        kkt_res
                    },
                    iterations: iters,
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_batch_slices(
        &self,
        thetas: &[f64],
        out_z: &[f64],
        out_paths: &[HybridPath],
        out_status: &[EvalStatus],
        out_regions: &Option<&mut [u32]>,
        out_iters: &Option<&mut [u32]>,
    ) -> usize {
        let raw = self.online.raw();
        let (n, p) = (raw.n, raw.p);
        assert!(p > 0, "parameter dimension p must be positive");
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        assert_eq!(out_z.len(), n_queries * n, "out_z length mismatch");
        assert_eq!(out_paths.len(), n_queries, "out_paths length mismatch");
        assert_eq!(out_status.len(), n_queries, "out_status length mismatch");
        if let Some(regs) = out_regions {
            assert_eq!(regs.len(), n_queries, "out_regions length mismatch");
        }
        if let Some(its) = out_iters {
            assert_eq!(its.len(), n_queries, "out_iters length mismatch");
        }
        n_queries
    }

    /// Allocation-free single-thread batch evaluation over independent row-major `thetas`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_into(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_paths: &mut [HybridPath],
        out_status: &mut [EvalStatus],
        mut out_regions: Option<&mut [u32]>,
        mut out_iters: Option<&mut [u32]>,
        ws: &mut HybridWorkspace,
    ) {
        let n_queries = self.validate_batch_slices(
            thetas,
            out_z,
            out_paths,
            out_status,
            &out_regions,
            &out_iters,
        );
        if n_queries == 0 {
            return;
        }
        let raw = self.online.raw();
        let (n, m, p) = (raw.n, raw.m, raw.p);
        ws.ensure_dims(n, m, p);
        let tier = CpuTier::active();
        for q in 0..n_queries {
            ws.last_hit_region = None;
            let theta = &thetas[q * p..(q + 1) * p];
            let z_slot = &mut out_z[q * n..(q + 1) * n];
            let out = self.eval_warm_into_with_tier(theta, None, z_slot, ws, tier);
            out_paths[q] = out.path;
            out_status[q] = out.status;
            if let Some(ref mut regs) = out_regions {
                regs[q] = out
                    .region_idx
                    .and_then(|r| u32::try_from(r).ok())
                    .unwrap_or(REGION_NONE);
            }
            if let Some(ref mut its) = out_iters {
                its[q] = u32::try_from(out.iterations).unwrap_or(u32::MAX);
            }
        }
    }

    /// Evaluate a row-major batch of independent queries `thetas` (`[n_queries * p]`) on one thread.
    pub fn eval_batch(&self, thetas: &[f64]) -> HybridBatchResult {
        let raw = self.online.raw();
        let (n, p) = (raw.n, raw.p);
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        let mut z = vec![0.0f64; n_queries * n];
        let mut paths = vec![HybridPath::OutOfDomain; n_queries];
        let mut status = vec![EvalStatus::OutOfDomain; n_queries];
        let mut regions = vec![REGION_NONE; n_queries];
        let mut iterations = vec![0u32; n_queries];
        let mut ws = self.new_workspace();
        self.eval_batch_into(
            thetas,
            &mut z,
            &mut paths,
            &mut status,
            Some(&mut regions),
            Some(&mut iterations),
            &mut ws,
        );
        HybridBatchResult {
            z,
            paths,
            status,
            regions,
            iterations,
        }
    }

    /// Allocation-free sequential trajectory evaluation chaining both `last_hit_region` (Stage 1)
    /// and `last_active_set` (Stage 2) across consecutive time steps in row-major `thetas`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_trajectory_into(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_paths: &mut [HybridPath],
        out_status: &mut [EvalStatus],
        mut out_regions: Option<&mut [u32]>,
        mut out_iters: Option<&mut [u32]>,
        ws: &mut HybridWorkspace,
    ) {
        let n_queries = self.validate_batch_slices(
            thetas,
            out_z,
            out_paths,
            out_status,
            &out_regions,
            &out_iters,
        );
        if n_queries == 0 {
            return;
        }
        let raw = self.online.raw();
        let (n, m, p) = (raw.n, raw.m, raw.p);
        ws.ensure_dims(n, m, p);
        let tier = CpuTier::active();
        for q in 0..n_queries {
            let theta = &thetas[q * p..(q + 1) * p];
            let z_slot = &mut out_z[q * n..(q + 1) * n];
            let prev = ws.last_active_set.take();
            let out = self.eval_warm_into_with_tier(theta, prev.as_ref(), z_slot, ws, tier);
            out_paths[q] = out.path;
            out_status[q] = out.status;
            if let Some(ref mut regs) = out_regions {
                regs[q] = out
                    .region_idx
                    .and_then(|r| u32::try_from(r).ok())
                    .unwrap_or(REGION_NONE);
            }
            if let Some(ref mut its) = out_iters {
                its[q] = u32::try_from(out.iterations).unwrap_or(u32::MAX);
            }
        }
    }

    /// Evaluate a sequential trajectory `thetas` (`[n_steps * p]`) with active-set & region chaining.
    pub fn eval_trajectory(&self, thetas: &[f64]) -> HybridBatchResult {
        let raw = self.online.raw();
        let (n, p) = (raw.n, raw.p);
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        let mut z = vec![0.0f64; n_queries * n];
        let mut paths = vec![HybridPath::OutOfDomain; n_queries];
        let mut status = vec![EvalStatus::OutOfDomain; n_queries];
        let mut regions = vec![REGION_NONE; n_queries];
        let mut iterations = vec![0u32; n_queries];
        let mut ws = self.new_workspace();
        self.eval_trajectory_into(
            thetas,
            &mut z,
            &mut paths,
            &mut status,
            Some(&mut regions),
            Some(&mut iterations),
            &mut ws,
        );
        HybridBatchResult {
            z,
            paths,
            status,
            regions,
            iterations,
        }
    }

    /// Parallel batch evaluation over independent row-major `thetas` (`[n_queries * p]`) using
    /// the shared scoped batch runner in [`crate::evaluator`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_parallel_into(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_paths: &mut [HybridPath],
        out_status: &mut [EvalStatus],
        out_regions: Option<&mut [u32]>,
        out_iters: Option<&mut [u32]>,
        threads: usize,
    ) {
        let n_queries = self.validate_batch_slices(
            thetas,
            out_z,
            out_paths,
            out_status,
            &out_regions,
            &out_iters,
        );
        if n_queries == 0 {
            return;
        }
        let raw = self.online.raw();
        let (n, p) = (raw.n, raw.p);

        let (n_threads, chunk_queries) = resolve_parallel_batch_plan(n_queries, threads);
        if n_threads <= 1 {
            let mut ws = self.new_workspace();
            self.eval_batch_into(
                thetas,
                out_z,
                out_paths,
                out_status,
                out_regions,
                out_iters,
                &mut ws,
            );
            return;
        }

        let mut chunks = Vec::with_capacity(n_threads);
        let mut rem_thetas = thetas;
        let mut rem_z = out_z;
        let mut rem_paths = out_paths;
        let mut rem_status = out_status;
        let mut rem_regions = out_regions;
        let mut rem_iters = out_iters;

        while !rem_status.is_empty() {
            let take = chunk_queries.min(rem_status.len());
            let (th_chunk, th_rest) = rem_thetas.split_at(take * p);
            let (z_chunk, z_rest) = rem_z.split_at_mut(take * n);
            let (p_chunk, p_rest) = rem_paths.split_at_mut(take);
            let (st_chunk, st_rest) = rem_status.split_at_mut(take);
            let (reg_chunk, reg_rest) = match rem_regions {
                Some(r) => {
                    let (a, b) = r.split_at_mut(take);
                    (Some(a), Some(b))
                }
                None => (None, None),
            };
            let (it_chunk, it_rest) = match rem_iters {
                Some(it) => {
                    let (a, b) = it.split_at_mut(take);
                    (Some(a), Some(b))
                }
                None => (None, None),
            };
            rem_thetas = th_rest;
            rem_z = z_rest;
            rem_paths = p_rest;
            rem_status = st_rest;
            rem_regions = reg_rest;
            rem_iters = it_rest;
            chunks.push((th_chunk, z_chunk, p_chunk, st_chunk, reg_chunk, it_chunk));
        }

        run_scoped_batch(chunks, |(th_c, z_c, p_c, st_c, reg_c, it_c)| {
            let mut ws = self.new_workspace();
            self.eval_batch_into(th_c, z_c, p_c, st_c, reg_c, it_c, &mut ws);
        });
    }

    /// Evaluate a row-major batch of independent queries `thetas` (`[n_queries * p]`) across `threads`.
    pub fn eval_batch_parallel(&self, thetas: &[f64], threads: usize) -> HybridBatchResult {
        let raw = self.online.raw();
        let (n, p) = (raw.n, raw.p);
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        let mut z = vec![0.0f64; n_queries * n];
        let mut paths = vec![HybridPath::OutOfDomain; n_queries];
        let mut status = vec![EvalStatus::OutOfDomain; n_queries];
        let mut regions = vec![REGION_NONE; n_queries];
        let mut iterations = vec![0u32; n_queries];
        self.eval_batch_parallel_into(
            thetas,
            &mut z,
            &mut paths,
            &mut status,
            Some(&mut regions),
            Some(&mut iterations),
            threads,
        );
        HybridBatchResult {
            z,
            paths,
            status,
            regions,
            iterations,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::types::{SolveStatus, R_MIN};

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_unit(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_unit()
        }
    }

    fn make_dense_2d_qp() -> MpqpRaw {
        MpqpRaw {
            n: 2,
            m: 6,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![4.0, 1.2, 1.2, 3.0],
            f: vec![0.1, -0.2],
            f_th: vec![-3.0, -0.5, -0.4, -2.5],
            a: vec![
                1.0, 0.0, // 0: z0 <= 1
                -1.0, 0.0, // 1: -z0 <= 1
                0.0, 1.0, // 2: z1 <= 1
                0.0, -1.0, // 3: -z1 <= 1
                1.0, 1.0, // 4: z0 + z1 <= 1.2
                -1.0, 2.0, // 5: -z0 + 2 z1 <= 1.5
            ],
            b: vec![1.0, 1.0, 1.0, 1.0, 1.2, 1.5],
            b_th: vec![0.0; 12],
            thmin: vec![-2.5, -2.5],
            thmax: vec![2.5, 2.5],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        }
    }

    fn fit_exact_region_law(
        solver: &OnlineSolver,
        center: &[f64],
        eps: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
        let raw = solver.raw();
        let (n, p) = (raw.n, raw.p);
        let sol_c = solver.solve_at(center);
        assert_eq!(sol_c.status, OnlineStatus::Optimal);
        let active_u32: Vec<u32> = sol_c.active_set.iter().map(|&i| i as u32).collect();

        let mut f_z = vec![0.0f64; n * p];
        let mut g_z = vec![0.0f64; n];
        let mut th_p = center.to_vec();
        let mut th_m = center.to_vec();
        for j in 0..p {
            th_p[j] = center[j] + eps;
            th_m[j] = center[j] - eps;
            let sp = solver.solve_at(&th_p);
            let sm = solver.solve_at(&th_m);
            assert_eq!(sp.status, OnlineStatus::Optimal);
            assert_eq!(sm.status, OnlineStatus::Optimal);
            assert_eq!(sp.active_set, sol_c.active_set);
            assert_eq!(sm.active_set, sol_c.active_set);
            for i in 0..n {
                f_z[i * p + j] = (sp.z[i] - sm.z[i]) / (2.0 * eps);
            }
            th_p[j] = center[j];
            th_m[j] = center[j];
        }
        for i in 0..n {
            let mut f_c = 0.0;
            for j in 0..p {
                f_c += f_z[i * p + j] * center[j];
            }
            g_z[i] = sol_c.z[i] - f_c;
        }
        (f_z, g_z, active_u32)
    }

    fn build_certified_box_solution(raw: &MpqpRaw, boxes: &[(&[f64], &[f64])]) -> ExplicitSolution {
        let solver = OnlineSolver::from_raw(raw).unwrap();
        let (n, m, p) = (raw.n, raw.m, raw.p);
        let theta_center: Vec<f64> = (0..p)
            .map(|j| 0.5 * (raw.thmin[j] + raw.thmax[j]))
            .collect();
        let theta_scale: Vec<f64> = (0..p)
            .map(|j| 0.5 * (raw.thmax[j] - raw.thmin[j]))
            .collect();

        let mut region_halfspace_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii_norm = Vec::new();
        let mut region_flags = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut active_indices = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();

        for &(lo, hi) in boxes {
            assert_eq!(lo.len(), p);
            assert_eq!(hi.len(), p);
            let mut center = vec![0.0; p];
            let mut min_r_norm = f64::INFINITY;
            let mut min_half_phys = f64::INFINITY;
            for j in 0..p {
                center[j] = 0.5 * (lo[j] + hi[j]);
                let half = 0.5 * (hi[j] - lo[j]);
                min_half_phys = min_half_phys.min(half);
                let s = if theta_scale[j] > 0.0 {
                    theta_scale[j]
                } else {
                    1.0
                };
                min_r_norm = min_r_norm.min(half / s);

                for &sgn in &[1.0f64, -1.0f64] {
                    for k in 0..p {
                        a_reg.push(if k == j { sgn } else { 0.0 });
                    }
                    b_reg.push(if sgn > 0.0 { hi[j] } else { -lo[j] });
                }
            }
            region_halfspace_offsets.push(b_reg.len() as u64);

            let eps = (min_half_phys * 0.25).min(1e-3);
            let (fz_r, gz_r, act_r) = fit_exact_region_law(&solver, &center, eps);
            if p <= 4 {
                let mut corner = vec![0.0; p];
                let mut z_law = vec![0.0; n];
                for mask in 0..(1usize << p) {
                    for j in 0..p {
                        corner[j] = if ((mask >> j) & 1) == 0 { lo[j] } else { hi[j] };
                    }
                    for i in 0..n {
                        let mut acc = gz_r[i];
                        for j in 0..p {
                            acc = fmadd(fz_r[i * p + j], corner[j], acc);
                        }
                        z_law[i] = acc;
                    }
                    let ex = solver.solve_at(&corner);
                    assert_eq!(ex.status, OnlineStatus::Optimal);
                    let err = max_linf_diff(&z_law, &ex.z);
                    assert!(
                        err <= 1e-9,
                        "synthetic box ({lo:?}..{hi:?}) corner {corner:?} crosses boundary (err={err:.3e})"
                    );
                }
            }
            cheb_centers.extend_from_slice(&center);
            cheb_radii_norm.push(min_r_norm);
            region_flags.push(0);
            active_indices.extend_from_slice(&act_r);
            active_offsets.push(active_indices.len() as u64);
            f_z.extend_from_slice(&fz_r);
            g_z.extend_from_slice(&gz_r);
        }

        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: solver.problem_class(),
            n,
            m,
            p,
            min_norm_radius: R_MIN,
            theta_center,
            theta_scale,
            n_regions: boxes.len(),
            region_halfspace_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm,
            region_flags,
            active_offsets,
            active_indices,
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: boxes.len(),
                ..SolveDiagnostics::default()
            },
        }
    }

    fn max_linf_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .fold(0.0f64, |acc, (&x, &y)| acc.max((x - y).abs()))
    }

    #[test]
    fn test_hybrid_top_k_selection_ordering_and_memory() {
        let raw = make_dense_2d_qp();
        let boxes: [(&[f64], &[f64]); 5] = [
            (&[-0.375, -0.375], &[0.375, 0.375]),
            (&[1.0, 1.0], &[1.5, 1.5]),
            (&[2.25, 0.5], &[2.5, 0.75]),
            (&[-2.5, -2.5], &[-1.875, -1.875]),
            (&[-0.25, -2.25], &[0.25, -1.75]),
        ];
        let full = build_certified_box_solution(&raw, &boxes);

        let h0 = HybridEvaluator::from_top_k_solution(&full, &raw, 0).unwrap();
        assert_eq!(h0.top_k_count(), 0);
        assert_eq!(h0.memory_report().top_k_regions, 0);

        let h3 = HybridEvaluator::from_top_k_solution(&full, &raw, 3).unwrap();
        assert_eq!(h3.top_k_count(), 3);
        assert_eq!(h3.orig_region_index(0), Some(0));
        assert_eq!(h3.orig_region_index(1), Some(3));
        assert_eq!(h3.orig_region_index(2), Some(1));
        assert_eq!(h3.orig_region_index(3), None);

        let h_full = HybridEvaluator::from_top_k_solution(&full, &raw, 100).unwrap();
        assert_eq!(h_full.top_k_count(), 5);
        assert_eq!(h_full.orig_region_index(0), Some(0));
        assert_eq!(h_full.orig_region_index(1), Some(3));
        assert_eq!(h_full.orig_region_index(2), Some(1));
        assert_eq!(h_full.orig_region_index(3), Some(4));
        assert_eq!(h_full.orig_region_index(4), Some(2));
        assert!(h3.memory_report().total_table_bytes < h_full.memory_report().total_table_bytes);
    }

    #[test]
    fn test_hybrid_dense_h_all_k_regimes_and_equivalence() {
        let raw = make_dense_2d_qp();
        let boxes: [(&[f64], &[f64]); 5] = [
            (&[-0.375, -0.375], &[0.375, 0.375]),
            (&[1.0, 1.0], &[1.5, 1.5]),
            (&[2.25, 0.5], &[2.5, 0.75]),
            (&[-2.5, -2.5], &[-1.875, -1.875]),
            (&[-0.25, -2.25], &[0.25, -1.75]),
        ];
        let full = build_certified_box_solution(&raw, &boxes);
        let exact_solver = OnlineSolver::from_raw(&raw).unwrap();

        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        let mut points: Vec<[f64; 2]> = vec![
            [0.0, 0.0],
            [1.2, 1.2],
            [2.35, 0.6],
            [-2.2, -2.2],
            [0.0, -2.0],
            [1.6, 1.6],
            [-2.4, 2.4],
            [2.5, 2.5],
            [-2.5, -2.5],
            [0.375, 0.0],
        ];
        for _ in 0..200 {
            points.push([rng.next_range(-2.5, 2.5), rng.next_range(-2.5, 2.5)]);
        }

        let mut exact_ws = OnlineWorkspace::new(raw.n, raw.m);
        let exact_z: Vec<Vec<f64>> = points
            .iter()
            .map(|th| {
                let s = exact_solver.solve_at_into(th, &mut exact_ws);
                assert_eq!(s.status, OnlineStatus::Optimal);
                assert!(s.kkt_residual <= 1e-9);
                s.z
            })
            .collect();

        for &k in &[0usize, 1, 2, 4, 5] {
            let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, k).unwrap();
            let mut ws = hybrid.new_workspace();
            let (mut n_explicit, mut n_warm, mut n_cold) = (0usize, 0usize, 0usize);

            for (idx, th) in points.iter().enumerate() {
                let res = hybrid.eval_single_with_ws(th, &mut ws);
                let err = max_linf_diff(&res.z, &exact_z[idx]);
                assert!(
                    err <= 1e-9,
                    "K={k}, pt #{idx} ({th:?}): path={:?}, err={err:.3e} > 1e-9",
                    res.path
                );
                match res.path {
                    HybridPath::ExplicitHit => {
                        n_explicit += 1;
                        assert_eq!(res.iterations, 0);
                        assert_eq!(res.status, EvalStatus::HitExplicit);
                    }
                    HybridPath::WarmStart => {
                        n_warm += 1;
                        assert!(res.kkt_residual <= 1e-9);
                        assert_eq!(res.status, EvalStatus::HitOnlineFallback);
                    }
                    HybridPath::ColdFallback => {
                        n_cold += 1;
                        assert!(res.kkt_residual <= 1e-9);
                        assert_eq!(res.status, EvalStatus::HitOnlineFallback);
                    }
                    other => panic!("unexpected path {other:?} at in-domain feasible point"),
                }
            }

            if k == 0 {
                assert_eq!(n_explicit, 0);
                assert_eq!(n_warm, 0);
                assert_eq!(n_cold, points.len());
            } else {
                assert!(n_explicit > 0, "K={k} must record Stage 1 explicit hits");
                assert!(n_warm > 0, "K={k} must record Stage 2 warm-start hits");
            }
        }
    }

    #[test]
    fn test_hybrid_equality_constraints_n_eq_gt_0() {
        let raw = MpqpRaw {
            n: 4,
            m: 8,
            p: 2,
            k_th: 0,
            n_eq: 2,
            flags: 0x13,
            h: vec![
                3.0, 0.5, 0.2, 0.1, //
                0.5, 2.5, 0.3, -0.2, //
                0.2, 0.3, 2.0, 0.4, //
                0.1, -0.2, 0.4, 2.2, //
            ],
            f: vec![0.0, 0.1, -0.1, 0.05],
            f_th: vec![-2.0, 0.3, -0.2, -2.0, 0.5, -0.4, -0.3, 0.6],
            a: vec![
                1.0, 0.0, 0.0, 0.0, //
                -1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, -1.0, 0.0, 0.0, //
                1.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 1.0, // EQ 5
                0.0, 0.0, 1.0, -1.0, // EQ 6
                0.0, 0.0, 1.0, 0.0, //
            ],
            b: vec![0.8, 0.8, 0.8, 0.8, 1.1, 0.0, 0.0, 0.9],
            b_th: vec![
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.4, 0.0, 0.0,
            ],
            thmin: vec![-1.5, -1.5],
            thmax: vec![1.5, 1.5],
            ath: vec![],
            bth: vec![],
            eq: vec![5, 6],
            meta_json: String::new(),
        };

        let boxes: [(&[f64], &[f64]); 3] = [
            (&[-0.15, -0.15], &[0.15, 0.15]),
            (&[1.25, 0.8], &[1.45, 0.95]),
            (&[-1.45, -1.45], &[-1.3, -1.3]),
        ];
        let full = build_certified_box_solution(&raw, &boxes);
        let exact_solver = OnlineSolver::from_raw(&raw).unwrap();
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 2).unwrap();

        let mut rng = SplitMix64::new(0xE011_2026);
        let mut ws = hybrid.new_workspace();
        let (mut hit_explicit, mut hit_warm) = (0usize, 0usize);
        for _ in 0..120 {
            let th = [rng.next_range(-1.5, 1.5), rng.next_range(-1.5, 1.5)];
            let exact = exact_solver.solve_at(&th);
            assert_eq!(exact.status, OnlineStatus::Optimal);
            let res = hybrid.eval_single_with_ws(&th, &mut ws);
            assert!(max_linf_diff(&res.z, &exact.z) <= 1e-9);
            assert!((res.z[2] + res.z[3] - 0.5 * th[0]).abs() <= 1e-10);
            assert!((res.z[2] - res.z[3] - 0.4 * th[1]).abs() <= 1e-10);
            assert!(!res.active_set.contains(5) && !res.active_set.contains(6));
            if res.path == HybridPath::ExplicitHit {
                hit_explicit += 1;
            } else if res.path == HybridPath::WarmStart {
                hit_warm += 1;
            }
        }
        assert!(hit_explicit > 0 && hit_warm > 0);
    }

    #[test]
    fn test_hybrid_polyhedral_theta_and_out_of_domain() {
        let mut raw = make_dense_2d_qp();
        raw.k_th = 2;
        raw.ath = vec![1.0, -1.0, 1.0, 1.0];
        raw.bth = vec![2.3, 2.0];

        let boxes: [(&[f64], &[f64]); 2] = [
            (&[-0.375, -0.375], &[0.375, 0.375]),
            (&[1.0, 1.0], &[1.5, 1.5]),
        ];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 2).unwrap();
        let exact = OnlineSolver::from_raw(&raw).unwrap();

        for ood in &[
            [3.0, 0.0],
            [1.3, 1.3],
            [-1.5, 1.5],
            [f64::NAN, 0.0],
            [0.0, f64::INFINITY],
        ] {
            assert_eq!(hybrid.eval_single(ood).path, HybridPath::OutOfDomain);
        }

        for th in &[
            [0.0, 0.0],
            [1.05, 1.05],
            [1.2, 1.05],
            [1.6, 0.65],
            [-1.0, -1.5],
        ] {
            let res = hybrid.eval_single(th);
            let ex = exact.solve_at(th);
            assert_eq!(ex.status, OnlineStatus::Optimal);
            assert!(max_linf_diff(&res.z, &ex.z) <= 1e-9);
        }
    }

    #[test]
    fn test_hybrid_infeasible_region_inside_theta() {
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![1.0, -1.0],
            b: vec![0.0, -1.0],
            b_th: vec![1.0, 0.0],
            thmin: vec![-2.0],
            thmax: vec![3.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let boxes: [(&[f64], &[f64]); 1] = [(&[2.2], &[2.8])];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();

        let r_hit = hybrid.eval_single(&[2.5]);
        assert_eq!(r_hit.path, HybridPath::ExplicitHit);
        assert!((r_hit.z[0] - 1.25).abs() <= 1e-10);

        let r_feas = hybrid.eval_single(&[1.4]);
        assert!(matches!(
            r_feas.path,
            HybridPath::WarmStart | HybridPath::ColdFallback
        ));
        assert!((r_feas.z[0] - 1.0).abs() <= 1e-10);

        let r_inf = hybrid.eval_single(&[0.2]);
        assert_eq!(r_inf.path, HybridPath::Infeasible);
        assert_eq!(r_inf.status, EvalStatus::Infeasible);
        assert_eq!(r_inf.z, vec![0.0]);
    }

    #[test]
    fn test_hybrid_trajectory_warm_start_and_setpoint_jump() {
        let raw = make_dense_2d_qp();
        let boxes: [(&[f64], &[f64]); 2] = [
            (&[-0.375, -0.375], &[0.375, 0.375]),
            (&[-2.5, -2.5], &[-1.875, -1.875]),
        ];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();
        let exact = OnlineSolver::from_raw(&raw).unwrap();

        let mut traj = Vec::new();
        for step in 0..40 {
            let t = (step as f64) / 39.0;
            traj.push(2.3 * t);
            traj.push(2.1 * t - 0.3 * t * t);
        }
        for step in 0..20 {
            let t = (step as f64) / 19.0;
            traj.push(-2.2 + 0.5 * t);
            traj.push(-2.0 + 0.8 * t);
        }

        let batch = hybrid.eval_trajectory(&traj);
        let stats = HybridStats::from_paths(&batch.paths, &batch.iterations);
        assert!(stats.explicit_hits > 0 && stats.warm_starts > 20);

        let n_steps = traj.len() / 2;
        for q in 0..n_steps {
            let th = &traj[q * 2..(q + 1) * 2];
            let ex = exact.solve_at(th);
            assert_eq!(ex.status, OnlineStatus::Optimal);
            assert!(max_linf_diff(&batch.z[q * 2..(q + 1) * 2], &ex.z) <= 1e-9);
        }

        let step_a = hybrid.eval_single(&[1.4, 1.4]);
        let step_b = hybrid.eval_warm(&[1.45, 1.42], Some(&step_a.active_set));
        assert_eq!(step_b.path, HybridPath::WarmStart);
        assert_eq!(step_b.iterations, 0);
        assert!(step_b.kkt_residual <= 1e-9);
    }

    #[test]
    fn test_hybrid_parallel_batch_matches_single() {
        let raw = make_dense_2d_qp();
        let boxes: [(&[f64], &[f64]); 4] = [
            (&[-0.375, -0.375], &[0.375, 0.375]),
            (&[1.0, 1.0], &[1.5, 1.5]),
            (&[2.25, 0.5], &[2.5, 0.75]),
            (&[-2.5, -2.5], &[-1.875, -1.875]),
        ];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 3).unwrap();

        let mut rng = SplitMix64::new(0xABCD_EF01_2345_6789);
        let n_queries = 256usize;
        let mut thetas = Vec::with_capacity(n_queries * 2);
        for _ in 0..n_queries {
            thetas.push(rng.next_range(-2.6, 2.6));
            thetas.push(rng.next_range(-2.6, 2.6));
        }

        let seq = hybrid.eval_batch(&thetas);
        let par4 = hybrid.eval_batch_parallel(&thetas, 4);
        assert_eq!(seq.z, par4.z);
        assert_eq!(seq.paths, par4.paths);
        assert_eq!(seq.status, par4.status);
        assert_eq!(seq.regions, par4.regions);
        assert_eq!(seq.iterations, par4.iterations);

        let mut ws = hybrid.new_workspace();
        for q in 0..n_queries {
            let single = hybrid.eval_single_with_ws(&thetas[q * 2..(q + 1) * 2], &mut ws);
            assert_eq!(single.path, seq.paths[q]);
            assert_eq!(single.status, seq.status[q]);
            assert_eq!(single.z, seq.z[q * 2..(q + 1) * 2]);
        }
    }

    #[test]
    fn test_hybrid_dual_path_simd_vs_scalar_parity_and_large_k() {
        let raw = MpqpRaw {
            n: 3,
            m: 6,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.5, 0.3, -0.1, 0.3, 2.2, 0.2, -0.1, 0.2, 2.8],
            f: vec![0.0; 3],
            f_th: vec![-2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, -2.0],
            a: vec![
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0,
            ],
            b: vec![1.0; 6],
            b_th: vec![0.0; 18],
            thmin: vec![-2.0; 3],
            thmax: vec![2.0; 3],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };

        let mut owned_boxes: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for ix in 0..5 {
            for iy in 0..5 {
                for iz in 0..5 {
                    let x0 = -0.55 + (ix as f64) * 0.22;
                    let y0 = -0.55 + (iy as f64) * 0.22;
                    let z0 = -0.55 + (iz as f64) * 0.22;
                    let w = 0.16 + 0.004 * ((ix + iy + iz) as f64);
                    owned_boxes.push((vec![x0, y0, z0], vec![x0 + w, y0 + w, z0 + w]));
                }
            }
        }
        for ix in 0..7 {
            for iy in 0..5 {
                for iz in 0..4 {
                    let x0 = 1.45 + (ix as f64) * 0.07;
                    let y0 = 1.45 + (iy as f64) * 0.10;
                    let z0 = 1.45 + (iz as f64) * 0.12;
                    owned_boxes.push((vec![x0, y0, z0], vec![x0 + 0.05, y0 + 0.08, z0 + 0.09]));
                }
            }
        }
        assert_eq!(owned_boxes.len(), 265);
        let box_refs: Vec<(&[f64], &[f64])> = owned_boxes
            .iter()
            .map(|(lo, hi)| (lo.as_slice(), hi.as_slice()))
            .collect();
        let full = build_certified_box_solution(&raw, &box_refs);
        let exact = OnlineSolver::from_raw(&raw).unwrap();

        let mut rng = SplitMix64::new(0x51AD_5CA1);
        let pts: Vec<[f64; 3]> = (0..80)
            .map(|_| {
                [
                    rng.next_range(-2.0, 2.0),
                    rng.next_range(-2.0, 2.0),
                    rng.next_range(-2.0, 2.0),
                ]
            })
            .collect();

        let active_tier = CpuTier::active();
        for &k in &[0usize, 1, 5, 16, 17, 256, 265] {
            let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, k).unwrap();
            let mut ws_simd = hybrid.new_workspace();
            let mut ws_scalar = hybrid.new_workspace();
            let mut z_simd = [0.0f64; 3];
            let mut z_scalar = [0.0f64; 3];

            for th in &pts {
                ws_simd.last_hit_region = None;
                ws_scalar.last_hit_region = None;
                let o_simd = hybrid.eval_warm_into_with_tier(
                    th,
                    None,
                    &mut z_simd,
                    &mut ws_simd,
                    active_tier,
                );
                let o_scalar = hybrid.eval_warm_into_with_tier(
                    th,
                    None,
                    &mut z_scalar,
                    &mut ws_scalar,
                    CpuTier::Scalar,
                );
                assert_eq!(o_simd.status, o_scalar.status);
                assert_eq!(o_simd.region_idx, o_scalar.region_idx);
                assert_eq!(o_simd.nearest_hint_idx, o_scalar.nearest_hint_idx);
                assert!(max_linf_diff(&z_simd, &z_scalar) <= 1e-12);
                let ex = exact.solve_at(th);
                assert_eq!(ex.status, OnlineStatus::Optimal);
                assert!(max_linf_diff(&z_simd, &ex.z) <= 1e-9);
            }
        }
    }

    #[test]
    fn test_hybrid_zero_trust_boundary_sliver_guard() {
        let raw = MpqpRaw {
            n: 1,
            m: 1,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-2.0],
            a: vec![1.0],
            b: vec![0.0],
            b_th: vec![0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let boxes: [(&[f64], &[f64]); 1] = [(&[-1.0], &[0.0])];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();

        let r_sliver = hybrid.eval_single(&[5.0e-8]);
        assert_eq!(r_sliver.path, HybridPath::WarmStart);
        assert!(r_sliver.z[0].abs() <= 1e-12);
        assert!(r_sliver.kkt_residual <= 1e-9);
    }

    #[test]
    fn test_hybrid_lp_and_psd_fallback() {
        let raw_lp = MpqpRaw {
            n: 2,
            m: 4,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x01,
            h: vec![0.0; 4],
            f: vec![-1.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![1.0, 0.0, 1.0, 1.0],
            b_th: vec![0.5, 0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let lp_boxes: [(&[f64], &[f64]); 1] = [(&[-0.5], &[0.2])];
        let lp_full = build_certified_box_solution(&raw_lp, &lp_boxes);
        let lp_hybrid = HybridEvaluator::from_top_k_solution(&lp_full, &raw_lp, 1).unwrap();
        let lp_exact = OnlineSolver::from_raw(&raw_lp).unwrap();

        let hit_lp = lp_hybrid.eval_single(&[0.0]);
        assert_eq!(hit_lp.path, HybridPath::ExplicitHit);
        assert!(max_linf_diff(&hit_lp.z, &lp_exact.solve_at(&[0.0]).z) <= 1e-9);

        let miss_lp = lp_hybrid.eval_single(&[0.8]);
        assert_eq!(miss_lp.path, HybridPath::ColdFallback);
        let ex_lp = lp_exact.solve_at(&[0.8]);
        assert!(max_linf_diff(&miss_lp.z, &ex_lp.z) <= 1e-9);
        assert!(verify_kkt_orig(&raw_lp, &[0.8], &ex_lp.z, &ex_lp.lambda).max_scaled <= 1e-9);

        let mut raw_psd = raw_lp.clone();
        raw_psd.h = vec![2.0, 0.0, 0.0, 0.0];
        raw_psd.f = vec![0.0, 0.0];
        raw_psd.f_th = vec![-2.0, 0.0];
        raw_psd.b_th = vec![0.0; 4];
        let psd_boxes: [(&[f64], &[f64]); 1] = [(&[0.1], &[0.5])];
        let psd_full = build_certified_box_solution(&raw_psd, &psd_boxes);
        let psd_hybrid = HybridEvaluator::from_top_k_solution(&psd_full, &raw_psd, 1).unwrap();
        let psd_exact = OnlineSolver::from_raw(&raw_psd).unwrap();

        let hit_psd = psd_hybrid.eval_single(&[0.3]);
        assert_eq!(hit_psd.path, HybridPath::ExplicitHit);
        assert!(max_linf_diff(&hit_psd.z, &psd_exact.solve_at(&[0.3]).z) <= 1e-9);

        let miss_psd = psd_hybrid.eval_single(&[0.9]);
        assert_eq!(miss_psd.path, HybridPath::ColdFallback);
        assert!(max_linf_diff(&miss_psd.z, &psd_exact.solve_at(&[0.9]).z) <= 1e-9);
    }

    #[test]
    fn test_online_solve_with_hint_into_activates_and_deactivates() {
        let raw = make_dense_2d_qp();
        let solver = OnlineSolver::from_raw(&raw).unwrap();
        let mut ws = OnlineWorkspace::new(raw.n, raw.m);

        let exact = solver.solve_at(&[2.2, 0.4]);
        assert_eq!(exact.status, OnlineStatus::Optimal);
        assert_eq!(exact.active_set, vec![0, 4]);

        let s_add = solver.solve_with_hint_into(&[2.2, 0.4], &[4], &mut ws);
        assert_eq!(s_add.status, OnlineStatus::Optimal);
        assert!(max_linf_diff(&s_add.z, &exact.z) <= 1e-10);
        assert!(s_add.iterations <= 2);

        let exact2 = solver.solve_at(&[1.0, 1.0]);
        let s_drop = solver.solve_with_hint_into(&[1.0, 1.0], &[0, 4], &mut ws);
        assert_eq!(s_drop.status, OnlineStatus::Optimal);
        assert!(max_linf_diff(&s_drop.z, &exact2.z) <= 1e-10);
        assert!(s_drop.iterations <= 2);
    }

    #[test]
    fn test_hybrid_apollonius_avoids_giant_region_center_bias() {
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-2.0],
            a: vec![1.0, -1.0],
            b: vec![1.0, 1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-2.0],
            thmax: vec![2.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let boxes: [(&[f64], &[f64]); 2] = [(&[-0.95], &[0.95]), (&[1.45], &[1.55])];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 2).unwrap();

        let res = hybrid.eval_single(&[1.05]);
        assert_eq!(res.path, HybridPath::WarmStart);
        assert_eq!(res.nearest_hint_idx, Some(0));
        assert!((res.z[0] - 1.0).abs() <= 1e-12);
    }

    // -----------------------------------------------------------------------
    // Numerical & Boundary Regression Tests (Large Scale, Dual Violation, Near-Boundary, mpLP, Tilted Facet)
    // -----------------------------------------------------------------------

    #[test]
    fn test_primal_bypass_large_theta_scale() {
        // Large-scale boundary check: theta in [-1e6, 1e6] (theta_scale = 1e6), min z^2 - 2 theta z s.t. z <= 0.
        // R0 = [-1e6, 0] with law z = theta. Query theta = +5e-8 has normalized viol = 5e-14,
        // so primal verification must still catch the physical z = 5e-8 > 1e-9 violation.
        let raw = MpqpRaw {
            n: 1,
            m: 1,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-2.0],
            a: vec![1.0],
            b: vec![0.0],
            b_th: vec![0.0],
            thmin: vec![-1.0e6],
            thmax: vec![1.0e6],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let full = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![1.0e6],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![1.0, -1.0],
            b_reg: vec![0.0, 1.0e6], // -1e6 <= theta <= 0
            cheb_centers: vec![-5.0e5],
            cheb_radii_norm: vec![0.5],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: vec![],
            f_z: vec![1.0],
            g_z: vec![0.0],
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: 1,
                ..SolveDiagnostics::default()
            },
        };
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();

        let res = hybrid.eval_single(&[5.0e-8]);
        assert_eq!(res.path, HybridPath::WarmStart);
        assert!(
            res.z[0].abs() <= 1e-12,
            "CE-1A expected z*=0, got {}",
            res.z[0]
        );
        assert!(res.kkt_residual <= 1e-9);

        let res_int = hybrid.eval_single(&[-5.0e5]);
        assert_eq!(res_int.path, HybridPath::ExplicitHit);
        assert!((res_int.z[0] + 5.0e5).abs() <= 1e-9);
    }

    #[test]
    fn test_dual_violation_passing_primal_check() {
        // CE-1B: theta in [-1e6, 1e6], min z^2 - 2 theta z s.t. z <= 0.
        // R1 = [0, 1e6] has law z = 0 (active {0}, dual lambda = 2*theta >= 0).
        // Query theta = -5e-6 has normalized viol = +5e-12 <= 1e-11 for R1, AND z = 0 has
        // max_primal_violation == 0.0 (primal feasible!), yet true z* = -5e-6 (dual infeasible!).
        let raw = MpqpRaw {
            n: 1,
            m: 1,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-2.0],
            a: vec![1.0],
            b: vec![0.0],
            b_th: vec![0.0],
            thmin: vec![-1.0e6],
            thmax: vec![1.0e6],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let boxes: [(&[f64], &[f64]); 1] = [(&[0.0], &[1.0e6])];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();

        let th = [-5.0e-6];
        let res = hybrid.eval_single(&th);
        assert_eq!(res.path, HybridPath::WarmStart);
        assert!(
            (res.z[0] - th[0]).abs() <= 1e-12,
            "CE-1B expected z*={:?}, got {}",
            th[0],
            res.z[0]
        );
        assert!(res.kkt_residual <= 1e-9);
    }

    #[test]
    fn test_infeasible_near_boundary_returns_infeasible() {
        // CE-1C: 1 <= z <= theta on theta in [-1e5, 1e5] (feasible iff theta >= 1.0).
        // R0 = [1.0, 1e5] with law z = 1.0. Query theta = 1.0 - 5e-9 is strictly INFEASIBLE
        // yet has normalized viol = 5e-14 for R0; MUST return HybridPath::Infeasible!
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![1.0, -1.0],
            b: vec![0.0, -1.0],
            b_th: vec![1.0, 0.0],
            thmin: vec![-1.0e5],
            thmax: vec![1.0e5],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let boxes: [(&[f64], &[f64]); 1] = [(&[1.0], &[1.0e5])];
        let full = build_certified_box_solution(&raw, &boxes);
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();

        let res = hybrid.eval_single(&[1.0 - 5.0e-9]);
        assert_eq!(res.path, HybridPath::Infeasible);
        assert_eq!(res.status, EvalStatus::Infeasible);
    }

    #[test]
    fn test_mplp_discontinuous_dual_boundary_jump() {
        // CE-1D: Pure mpLP min (-theta * z) s.t. -1 <= z <= 1 on theta in [-1, 1].
        // Exact canonical minimum-norm optimizer: z* = +1 (theta > 0), 0 (theta == 0), -1 (theta < 0).
        // R0 = [0, 1] has law z = +1. At theta = 0.0 (viol = 0) and theta = -5e-14 (viol = 5e-14),
        // Stage 1 MUST reject and Stage 3 MUST return exact z* = 0.0 and z* = -1.0!
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x01,
            h: vec![0.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![1.0, -1.0],
            b: vec![1.0, 1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let full = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::LinearProgram,
            n: 1,
            m: 2,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![1.0, -1.0],
            b_reg: vec![1.0, 0.0], // 0 <= theta <= 1
            cheb_centers: vec![0.5],
            cheb_radii_norm: vec![0.5],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![0],
            f_z: vec![0.0],
            g_z: vec![1.0],
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: 1,
                ..SolveDiagnostics::default()
            },
        };
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();
        let exact = OnlineSolver::from_raw(&raw).unwrap();

        let r_zero = hybrid.eval_single(&[0.0]);
        let ex_zero = exact.solve_at(&[0.0]);
        assert_eq!(r_zero.path, HybridPath::ColdFallback);
        assert!(
            (r_zero.z[0] - ex_zero.z[0]).abs() <= 1e-12,
            "CE-1D at theta=0 must match OnlineSolver ({}), got {}",
            ex_zero.z[0],
            r_zero.z[0]
        );
        assert!(r_zero.kkt_residual <= 1e-9);

        let r_neg = hybrid.eval_single(&[-5.0e-14]);
        assert_eq!(r_neg.path, HybridPath::ColdFallback);
        assert!(
            (r_neg.z[0] + 1.0).abs() <= 1e-12,
            "CE-1D at theta=-5e-14 expected z*=-1, got {}",
            r_neg.z[0]
        );
        assert!(r_neg.kkt_residual <= 1e-9);

        let r_int = hybrid.eval_single(&[0.5]);
        assert_eq!(r_int.path, HybridPath::ExplicitHit);
        assert!((r_int.z[0] - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn test_tilted_facet_4e6_exact_interval_bound() {
        // Region R0 in [-1, 1]^2 bounded by tilted facet: (cos a) x0 + (sin a) x1 <= 0,
        // with a = 4e-6 (so cos(a) = 1 - 8e-12 > 1 - 1e-11!).
        // Against split plane u = (1, 0), beta = 0: at corner (x0 = +3e-6, x1 = -1.0),
        // (cos a)(3e-6) + (sin a)(-1) = -1e-6 < 0 (STRICTLY inside R0!), YET u^T x = +3e-6 >> 1e-7!
        // `facet_direct_side_interval` MUST return `None`, and `classify_region_against_plane`
        // MUST return `0` (straddles both sides)!
        use crate::index::preprocess::SupportLpScratch;
        use crate::index::tondel_ohdd::{
            classify_region_against_plane, facet_direct_side_interval,
        };

        let alpha = 4.0e-6_f64;
        let (ca, sa) = (alpha.cos(), alpha.sin());
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0u64, 4],
            a_reg: vec![ca, sa, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b_reg: vec![0.0, 1.0, 1.0, 1.0],
            cheb_centers: vec![-0.5, 0.0],
            cheb_radii_norm: vec![0.25],
            region_flags: vec![0u32],
            active_offsets: vec![0u64, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0, 0.0],
            g_z: vec![0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let centered = CenteredHalfspaces::build(&sol, None, 1).expect("centered");
        let aabb = RegionAabbBounds::build(&centered, 1e-9, false, 1);
        let (a_r, b_r) = centered.region_norm_halfspaces(0);
        let u = [1.0, 0.0];
        assert_eq!(
            facet_direct_side_interval(2, a_r, b_r, &aabb.lo[0..2], &aabb.hi[0..2], &u, 0.0, 1e-9),
            None,
            "tilted facet alpha=4e-6 must NOT be falsely classified as Left-only"
        );
        let mut sc = SupportLpScratch::new(2);
        assert_eq!(
            classify_region_against_plane(&centered, &aabb, 0, &u, 0.0, 1e-9, &mut sc),
            0,
            "region extends to x0 = +tan(4e-6) >> 1e-7 and must straddle both sides"
        );
    }

    #[test]
    fn test_zero_halfspace_region_rejected_when_m_gt_0() {
        // A 0-halfspace region when m > 0 must NOT bypass KKT verification in Stage 1.
        let raw = make_dense_2d_qp();
        let full = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 6,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.5, 2.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 0], // 0 halfspaces!
            a_reg: vec![],
            b_reg: vec![],
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: vec![],
            f_z: vec![0.0; 4], // deliberately wrong law!
            g_z: vec![0.0; 2],
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: 1,
                ..SolveDiagnostics::default()
            },
        };
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();
        let exact = OnlineSolver::from_raw(&raw).unwrap();
        let th = [1.8, 1.5];
        let res = hybrid.eval_single(&th);
        assert_ne!(res.path, HybridPath::ExplicitHit);
        assert!(max_linf_diff(&res.z, &exact.solve_at(&th).z) <= 1e-9);
    }

    #[test]
    fn test_polish_per_row_scale_with_bigm_and_large_norm() {
        // Active constraint z <= 1.0 + theta alongside a redundant big-M constraint z <= 1e7.
        // Stored law has 1e-7 perturbation (which global s_p=1e7 would mask as 1e-14!), yet
        // per-row scaling catches it and restores machine precision via single-factor KKT polish.
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0],
            f: vec![-10.0],
            f_th: vec![0.0],
            a: vec![1.0, 1.0],
            b: vec![1.0, 1.0e7],
            b_th: vec![1.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let full = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 2,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![1.0, -1.0],
            b_reg: vec![1.0, 1.0],
            cheb_centers: vec![0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![0],
            f_z: vec![1.0],
            g_z: vec![1.0 + 1.5e-7], // rounding drift masked by global s_p = 1e7!
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: 1,
                ..SolveDiagnostics::default()
            },
        };
        let hybrid = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();
        let res = hybrid.eval_single(&[0.25]);
        assert_eq!(res.path, HybridPath::ExplicitHit);
        assert!(
            (res.z[0] - 1.25).abs() <= 1e-12,
            "polished law expected 1.25, got {}",
            res.z[0]
        );
    }

    #[test]
    fn test_top_k_ranking_exact_upgrades_early_stopped_witness() {
        let raw = make_dense_2d_qp();
        let boxes: [(&[f64], &[f64]); 2] = [
            (&[-0.375, -0.375], &[0.375, 0.375]), // true center (0, 0), true r_norm = 0.15
            (&[2.25, 0.5], &[2.5, 0.75]),         // true center (2.375, 0.625), true r_norm = 0.05
        ];
        let mut full = build_certified_box_solution(&raw, &boxes);

        // Simulate an early-stopped offline Chebyshev LP witness on large Region 0.
        full.cheb_centers[0] = -0.3749;
        full.cheb_centers[1] = -0.3749;
        full.cheb_radii_norm[0] = 4.0e-5;
        full.region_flags[0] = RegionFlags::IS_RADIUS_LOWER_BOUND | RegionFlags::USED_QR_PROTECTION;

        // StoredRadius ranks directly by the early-stopped lower bound.
        let (sol_stored, ord_stored) =
            truncate_top_k_solution_with_ranking(&full, 2, TopKRanking::StoredRadius).unwrap();
        assert_eq!(ord_stored, vec![1, 0]);
        assert!(
            RegionFlags(sol_stored.region_flags[1]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND)
        );
        assert!((sol_stored.cheb_radii_norm[1] - 4.0e-5).abs() <= 1e-12);

        // Zero-LP CrossPolytope already rescues Region 0 to #1 without running any LP.
        let (sol_zlp, ord_zlp) =
            truncate_top_k_solution_with_ranking(&full, 2, TopKRanking::CrossPolytopeZeroLp)
                .unwrap();
        assert_eq!(ord_zlp, vec![0, 1]);
        assert!(RegionFlags(sol_zlp.region_flags[0]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND));
        assert!((sol_zlp.cheb_radii_norm[0] - 4.0e-5).abs() <= 1e-12);

        // CrossPolytopeExact (default) and ExactChebyshevRadius both upgrade (c_0^*, r_0^*) and
        // clear IS_RADIUS_LOWER_BOUND while preserving unrelated flags.
        for &ranking in &[
            TopKRanking::CrossPolytopeExact,
            TopKRanking::ExactChebyshevRadius,
        ] {
            let (sol_ex, ord_ex) = truncate_top_k_solution_with_ranking(&full, 2, ranking).unwrap();
            assert_eq!(ord_ex, vec![0, 1], "ranking={ranking:?}");
            assert!(
                (sol_ex.cheb_radii_norm[0] - 0.15).abs() <= 1e-6,
                "ranking={ranking:?} expected upgraded r=0.15, got {}",
                sol_ex.cheb_radii_norm[0]
            );
            assert!(sol_ex.cheb_centers[0].abs() <= 1e-6);
            assert!(sol_ex.cheb_centers[1].abs() <= 1e-6);
            let f0 = RegionFlags(sol_ex.region_flags[0]);
            assert!(!f0.contains(RegionFlags::IS_RADIUS_LOWER_BOUND));
            assert!(f0.contains(RegionFlags::USED_QR_PROTECTION));
        }

        // End-to-end HybridEvaluator comparison at K=1: default CrossPolytopeExact hits (0,0),
        // whereas StoredRadius misses it; both match OnlineSolver within 1e-9.
        let exact = OnlineSolver::from_raw(&raw).unwrap();
        let h_default = HybridEvaluator::from_top_k_solution(&full, &raw, 1).unwrap();
        let h_stored = HybridEvaluator::from_top_k_solution_with_ranking(
            &full,
            &raw,
            1,
            TopKRanking::StoredRadius,
        )
        .unwrap();
        let r_def = h_default.eval_single(&[0.0, 0.0]);
        let r_sto = h_stored.eval_single(&[0.0, 0.0]);
        let ex0 = exact.solve_at(&[0.0, 0.0]);
        assert_eq!(r_def.path, HybridPath::ExplicitHit);
        assert_eq!(r_def.orig_region_idx, Some(0));
        assert_ne!(r_sto.path, HybridPath::ExplicitHit);
        assert!(max_linf_diff(&r_def.z, &ex0.z) <= 1e-9);
        assert!(max_linf_diff(&r_sto.z, &ex0.z) <= 1e-9);

        // Upgraded exact ball (c=(0,0), r=0.15) makes Apollonius NN pick adjacent Region 0 at (0.42, 0).
        let h_full = HybridEvaluator::from_top_k_solution(&full, &raw, 2).unwrap();
        let r_miss = h_full.eval_single(&[0.42, 0.0]);
        assert_eq!(r_miss.path, HybridPath::WarmStart);
        assert_eq!(r_miss.nearest_hint_idx, Some(0));
        assert!(max_linf_diff(&r_miss.z, &exact.solve_at(&[0.42, 0.0]).z) <= 1e-9);
    }

    #[test]
    fn test_top_k_ranking_cross_polytope_beats_exact_radius_on_thin_slab() {
        // Region 0: small square [-0.90, -0.70] x [-0.10, 0.10] -> r* = 0.10, area = 0.04.
        // Region 1: wide thin slab [0.00, 0.16] x [-0.90, 0.90] -> r* = 0.08 < 0.10, area = 0.288 (7.2x!).
        let make_slab_solution = |with_lb_flag: bool| ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 2,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 4, 8],
            a_reg: vec![
                // R0: -0.90 <= x <= -0.70, -0.10 <= y <= 0.10
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
                // R1: 0.00 <= x <= 0.16, -0.90 <= y <= 0.90
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
            ],
            b_reg: vec![-0.70, 0.90, 0.10, 0.10, 0.16, 0.0, 0.90, 0.90],
            cheb_centers: if with_lb_flag {
                vec![-0.899, -0.099, 0.001, -0.899]
            } else {
                vec![-0.80, 0.0, 0.08, 0.0]
            },
            cheb_radii_norm: if with_lb_flag {
                vec![1.0e-3, 1.0e-3]
            } else {
                vec![0.10, 0.08]
            },
            region_flags: if with_lb_flag {
                vec![
                    RegionFlags::IS_RADIUS_LOWER_BOUND,
                    RegionFlags::IS_RADIUS_LOWER_BOUND,
                ]
            } else {
                vec![0, 0]
            },
            active_offsets: vec![0, 0, 0],
            active_indices: vec![],
            f_z: vec![],
            g_z: vec![],
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: 2,
                ..SolveDiagnostics::default()
            },
        };

        for &with_lb in &[false, true] {
            let full = make_slab_solution(with_lb);

            let (sol_r, ord_r) =
                truncate_top_k_solution_with_ranking(&full, 1, TopKRanking::ExactChebyshevRadius)
                    .unwrap();
            assert_eq!(
                ord_r,
                vec![0],
                "with_lb={with_lb}: exact radius picks square R0"
            );
            assert!((sol_r.cheb_radii_norm[0] - 0.10).abs() <= 1e-6);
            assert!(
                !RegionFlags(sol_r.region_flags[0]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND)
            );

            let (sol_cp, ord_cp) =
                truncate_top_k_solution_with_ranking(&full, 1, TopKRanking::CrossPolytopeExact)
                    .unwrap();
            assert_eq!(
                ord_cp,
                vec![1],
                "with_lb={with_lb}: cross-polytope picks 7.2x larger slab R1"
            );
            assert!((sol_cp.cheb_radii_norm[0] - 0.08).abs() <= 1e-6);
            assert!((sol_cp.cheb_centers[0] - 0.08).abs() <= 1e-6);
            assert!(
                !RegionFlags(sol_cp.region_flags[0]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND)
            );

            let (_, ord_zlp) =
                truncate_top_k_solution_with_ranking(&full, 1, TopKRanking::CrossPolytopeZeroLp)
                    .unwrap();
            assert_eq!(
                ord_zlp,
                vec![1],
                "with_lb={with_lb}: zero-LP cross picks slab R1"
            );
        }
    }

    #[test]
    fn test_top_k_ranking_parallel_fanout_fixed_dim_and_zero_hs() {
        // Part A: N_cr = 2500 >= PARALLEL_RANK_MIN_REGIONS with inverted early-stopped radii.
        let nr = 2500usize;
        let mut hs_off = Vec::with_capacity(nr + 1);
        let mut a_reg = Vec::with_capacity(nr * 4 * 2);
        let mut b_reg = Vec::with_capacity(nr * 4);
        let mut centers = Vec::with_capacity(nr * 2);
        let mut radii = Vec::with_capacity(nr);
        let mut flags = Vec::with_capacity(nr);
        let mut act_off = Vec::with_capacity(nr + 1);
        hs_off.push(0u64);
        act_off.push(0u64);
        for r in 0..nr {
            let half = 0.01 + 0.45 * ((r + 1) as f64 / nr as f64);
            // [-half, half]^2
            a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            b_reg.extend_from_slice(&[half, half, half, half]);
            hs_off.push(b_reg.len() as u64);
            // Corrupted witness near corner + inverted tiny stored radius.
            centers.extend_from_slice(&[-half + 1e-5, -half + 1e-5]);
            radii.push(1.0e-5 * ((nr - r) as f64 / nr as f64));
            flags.push(RegionFlags::IS_RADIUS_LOWER_BOUND);
            act_off.push(0u64);
        }
        let big = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: nr,
            region_halfspace_offsets: hs_off,
            a_reg,
            b_reg,
            cheb_centers: centers,
            cheb_radii_norm: radii,
            region_flags: flags,
            active_offsets: act_off,
            active_indices: vec![],
            f_z: vec![],
            g_z: vec![],
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: nr,
                ..SolveDiagnostics::default()
            },
        };

        let (sol_k0, ord_k0) = truncate_top_k_solution(&big, 0).unwrap();
        assert_eq!(sol_k0.n_regions, 0);
        assert!(ord_k0.is_empty());

        let expected_top16: Vec<usize> = ((nr - 16)..nr).rev().collect();
        for &ranking in &[
            TopKRanking::CrossPolytopeExact,
            TopKRanking::ExactChebyshevRadius,
        ] {
            let (top16, ord16) = truncate_top_k_solution_with_ranking(&big, 16, ranking).unwrap();
            assert_eq!(ord16, expected_top16, "ranking={ranking:?}");
            for (i, &orig_r) in ord16.iter().enumerate() {
                let exp_r = 0.01 + 0.45 * ((orig_r + 1) as f64 / nr as f64);
                assert!(
                    (top16.cheb_radii_norm[i] - exp_r).abs() <= 1e-6,
                    "ranking={ranking:?} slot {i}: expected {exp_r}, got {}",
                    top16.cheb_radii_norm[i]
                );
                assert!(top16.cheb_centers[i * 2].abs() <= 1e-6);
                assert!(top16.cheb_centers[i * 2 + 1].abs() <= 1e-6);
                assert!(!RegionFlags(top16.region_flags[i])
                    .contains(RegionFlags::IS_RADIUS_LOWER_BOUND));
            }
        }

        // Part B: Fixed parameter coordinate (theta_scale[1] == 0.0) + 0-halfspace region.
        let fixed_sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 3.0],
            theta_scale: vec![1.0, 0.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 0, 2],
            a_reg: vec![1.0, 0.0, -1.0, 0.0],
            b_reg: vec![0.2, 0.2],
            cheb_centers: vec![0.9, 3.0, -0.19, 3.0],
            cheb_radii_norm: vec![1.0e-5, 1.0e-4],
            region_flags: vec![
                RegionFlags::IS_RADIUS_LOWER_BOUND,
                RegionFlags::IS_RADIUS_LOWER_BOUND,
            ],
            active_offsets: vec![0, 0, 0],
            active_indices: vec![],
            f_z: vec![],
            g_z: vec![],
            aux: None,
            diagnostics: SolveDiagnostics {
                n_regions: 2,
                ..SolveDiagnostics::default()
            },
        };
        let (f_top, f_ord) = truncate_top_k_solution(&fixed_sol, 2).unwrap();
        assert_eq!(f_ord, vec![0, 1]);
        assert!((f_top.cheb_radii_norm[0] - 1.0).abs() <= 1e-12);
        assert!((f_top.cheb_radii_norm[1] - 0.2).abs() <= 1e-6);
        assert!((f_top.cheb_centers[1] - 3.0).abs() <= 1e-12);
        assert!((f_top.cheb_centers[3] - 3.0).abs() <= 1e-12);
        assert!(!RegionFlags(f_top.region_flags[0]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND));
        assert!(!RegionFlags(f_top.region_flags[1]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND));
    }
}
