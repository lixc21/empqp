//! Explicit mpQP and mpLP point-location evaluator (`ExplicitEvaluator`).
//!
//! # Architectural Boundary
//! High-level explicit lookup evaluator wrapping [`crate::index::ExactSearchIndex`] (`k-DOP` BVH,
//! `SuperNode8` Tier-1 router, two-tier `ParetoHotAtlas`, `ColdHrepI8`, and Farkas isolation engine).
//!
//! Preserves 100% backward compatibility across:
//! - [`FallbackPolicy::ExplicitOnly`], [`FallbackPolicy::NearestRegion`], and
//!   [`FallbackPolicy::AllowOnlineFallback`];
//! - [`EvalPrecision::Fast53`], [`EvalPrecision::AdaptiveEft106`], and
//!   [`EvalPrecision::ExactEft106`] (106-bit EFT alignment under extreme parameter offsets `1e8`);
//! - Deterministic `(objective, max_violation, region_idx)` overlap arbitration and strict-interior
//!   trajectory locality gated by Farkas isolation certificates;
//! - Allocation-free single, trajectory-coherent batch, `12-way AMAC`, and `std::thread::scope`
//!   parallel batch evaluation.

use empqp_core::cpu::{fmadd, AlignedVec, CpuTier};
use empqp_core::types::{EvalStatus, ExplicitSolution, FallbackPolicy, MpqpRaw};

use crate::evaluator_simd;
use crate::index::preprocess::{certify_region_isolation_farkas, PreprocessedPartition};
use crate::index::{
    ExactSearchIndex, IndexBuildConfig, IndexMemoryReport, IndexMode, StaticWcetBounds,
};
use crate::solver::{OnlineSolver, OnlineStatus, OnlineWorkspace};

/// Sentinel region index stored in batch region arrays when no explicit region matched.
pub const REGION_NONE: u32 = u32::MAX;

/// Shared worker stack size (4 MiB) for parallel batch evaluators.
const BATCH_WORKER_STACK_BYTES: usize = 4 * 1024 * 1024;

/// Maximum region count for running full pairwise Farkas isolation certification & 4-wide `f64` SoA
/// overlap arbitration scratch inside [`ExplicitEvaluator`]. Above this threshold, [`ExactSearchIndex`]
/// (`ParetoSlim` / `MaxSpeed` / `TondelOhdd` / `UltraSlim`) serves queries directly in compact memory.
const ISOLATION_AND_SOA_MAX_REGIONS: usize = 8192;

/// Overflow/underflow-proof inverse box-weighted Euclidean norm `1 / ||row * scale_eff||_2`.
#[inline]
pub(crate) fn box_row_inv_norm(row: &[f64], scale_eff: &[f64]) -> f64 {
    let mut max_a = 0.0f64;
    let mut max_s = 0.0f64;
    for (&a, &s) in row.iter().zip(scale_eff.iter()) {
        if !(a.is_finite() && s.is_finite()) {
            return 0.0;
        }
        max_a = max_a.max(a.abs());
        max_s = max_s.max(s.abs());
    }
    if max_a <= 0.0 || max_s <= 0.0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for (&a, &s) in row.iter().zip(scale_eff.iter()) {
        let u = (a / max_a) * (s / max_s);
        sum_sq = fmadd(u, u, sum_sq);
    }
    let scaled_nrm = sum_sq.sqrt();
    if scaled_nrm <= 0.0 || !scaled_nrm.is_finite() {
        return 0.0;
    }
    let nrm = scaled_nrm * max_a * max_s;
    if nrm.is_finite() && nrm > 1e-30 {
        1.0 / nrm
    } else if !nrm.is_finite() {
        // Compute 1 / (scaled_nrm * max_a * max_s) without intermediate overflow.
        let inv = (1.0 / max_a) * (1.0 / max_s) / scaled_nrm;
        if inv.is_finite() && inv > 0.0 {
            inv
        } else {
            0.0
        }
    } else {
        0.0
    }
}

/// Build row-major polyhedral domain constraints `A_th^T theta <= b_th` and inverse `[-1, 1]^p`
/// Euclidean row norms from `raw` and effective parameter scales `scale_eff`.
pub(crate) fn build_domain_polytope(
    raw: &MpqpRaw,
    scale_eff: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = raw.p;
    let k_th = raw.k_th;
    let mut rows = vec![0.0f64; k_th * p];
    let mut inv_norms = vec![0.0f64; k_th];
    for c in 0..k_th {
        for j in 0..p {
            rows[c * p + j] = raw.ath[j * k_th + c];
        }
        inv_norms[c] = box_row_inv_norm(&rows[c * p..(c + 1) * p], scale_eff);
    }
    (rows, raw.bth.clone(), inv_norms)
}

/// Evaluate a single normalized `[-1, 1]^p` halfspace violation with selectable [`EvalPrecision`].
#[inline]
pub(crate) fn eval_halfspace_violation_scalar(
    row: &[f64],
    b_val: f64,
    inv_nrm: f64,
    theta: &[f64],
    cutoff: f64,
    precision: EvalPrecision,
) -> f64 {
    if precision == EvalPrecision::ExactEft106 {
        return evaluator_simd::eft_halfspace_violation(row, b_val, inv_nrm, theta);
    }
    let adaptive = precision == EvalPrecision::AdaptiveEft106;
    let mut dot = 0.0f64;
    let mut abs_dot = 0.0f64;
    for j in 0..theta.len() {
        let a = row[j];
        let t = theta[j];
        dot = fmadd(a, t, dot);
        if adaptive {
            abs_dot = fmadd(a.abs(), t.abs(), abs_dot);
        }
    }
    let diff = dot - b_val;
    let v = if inv_nrm > 0.0 {
        diff * inv_nrm
    } else if diff.is_nan() || diff > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    if adaptive {
        let diff_band = 1e-11 * (b_val.abs() + abs_dot);
        let near_zero = diff.abs() <= diff_band;
        let near_cutoff = if inv_nrm > 0.0 {
            let viol_band = (diff_band * inv_nrm).max(1e-9);
            !v.is_finite() || (v - cutoff).abs() <= viol_band
        } else {
            false
        };
        if near_zero || near_cutoff {
            return evaluator_simd::eft_halfspace_violation(row, b_val, inv_nrm, theta);
        }
    }
    v
}

/// Shared scale-invariant check that `theta` is finite and lies in `[dom_lo_pad, dom_hi_pad]`
/// and `A_th^T theta <= b_th` within normalized tolerance `tol`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn is_in_parameter_domain_common(
    theta: &[f64],
    dom_lo_pad: &[f64],
    dom_hi_pad: &[f64],
    ath_rows: &[f64],
    bth_vals: &[f64],
    ath_inv_norm_box: &[f64],
    tol: f64,
    precision: EvalPrecision,
) -> bool {
    let p = theta.len();
    for j in 0..p {
        let t = theta[j];
        if !t.is_finite() || !(t >= dom_lo_pad[j] && t <= dom_hi_pad[j]) {
            return false;
        }
    }
    for c in 0..bth_vals.len() {
        let row = &ath_rows[c * p..(c + 1) * p];
        let viol = eval_halfspace_violation_scalar(
            row,
            bth_vals[c],
            ath_inv_norm_box[c],
            theta,
            tol,
            precision,
        );
        if viol > tol || viol.is_nan() {
            return false;
        }
    }
    true
}

/// Resolve `(n_threads, chunk_queries)` for parallel batch evaluation (`n_threads == 1` selects
/// the direct single-thread path).
pub(crate) fn resolve_parallel_batch_plan(n_queries: usize, threads: usize) -> (usize, usize) {
    const MIN_CHUNK_QUERIES: usize = 16;
    const MAX_THREADS: usize = 64;
    let req_threads = if threads == 0 {
        match std::thread::available_parallelism() {
            Ok(c) => c.get(),
            Err(_) => 1,
        }
    } else {
        threads
    }
    .clamp(1, MAX_THREADS);
    let n_threads = req_threads.min((n_queries / MIN_CHUNK_QUERIES).max(1));
    if n_queries < 64 || n_threads <= 1 {
        (1, n_queries)
    } else {
        (n_threads, n_queries.div_ceil(n_threads))
    }
}

/// Execute `chunks` across scoped 4 MiB worker threads, running the final chunk on the caller.
pub(crate) fn run_scoped_batch<C: Send, F: Fn(C) + Sync>(chunks: Vec<C>, f: F) {
    if chunks.is_empty() {
        return;
    }
    std::thread::scope(|scope| {
        let mut iter = chunks.into_iter();
        let mut handles = Vec::with_capacity(iter.len().saturating_sub(1));
        let f_ref = &f;
        let mut last = iter.next().unwrap();
        for next in iter {
            let work = std::mem::replace(&mut last, next);
            let handle = std::thread::Builder::new()
                .stack_size(BATCH_WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || f_ref(work))
                .expect("failed to spawn empqp batch evaluator worker thread");
            handles.push(handle);
        }
        f_ref(last);
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

/// Numerical precision mode for halfspace membership checks and primal affine control law evaluation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum EvalPrecision {
    /// Pure 53-bit IEEE-754 SIMD evaluation (fastest; may lose accuracy under extreme parameter
    /// offset cancellation such as `||theta_center|| >= 1e6`).
    Fast53,
    /// Default adaptive mode: runs the 53-bit SIMD fast path and selectively escalates
    /// high-cancellation halfspace boundary rows or primal law components to 106-bit EFT.
    #[default]
    AdaptiveEft106,
    /// Always evaluate halfspace membership and primal affine control laws with 106-bit EFT.
    ExactEft106,
}

/// Allocation-free scalar outcome returned by [`ExplicitEvaluator::evaluate_into`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EvalOutcome {
    pub status: EvalStatus,
    pub region_idx: Option<usize>,
    pub objective: f64,
    pub max_violation: f64,
}

/// Evaluation output returned by [`ExplicitEvaluator::evaluate`] and [`ExplicitEvaluator::evaluate_with_ws`].
#[derive(Clone, Debug, PartialEq)]
pub struct EvalResult {
    pub status: EvalStatus,
    pub region_idx: Option<usize>,
    pub z: Vec<f64>,
    pub objective: Option<f64>,
    pub max_violation: f64,
}

/// Owned batch evaluation output returned by [`ExplicitEvaluator::evaluate_batch`] and
/// [`ExplicitEvaluator::evaluate_batch_parallel`].
#[derive(Clone, Debug, PartialEq)]
pub struct BatchEvalResult {
    /// Row-major `[n_queries * n]` primal decision vectors.
    pub z: Vec<f64>,
    /// Per-query evaluation status `[n_queries]`.
    pub status: Vec<EvalStatus>,
    /// Per-query matched region index `[n_queries]` (`REGION_NONE` when no explicit region matched).
    pub regions: Vec<u32>,
}

/// Scale-invariant explicit point-location evaluator backed by [`ExactSearchIndex`].
#[derive(Clone, Debug)]
pub struct ExplicitEvaluator {
    solution: ExplicitSolution,
    index: ExactSearchIndex,
    index_cfg: IndexBuildConfig,
    fallback: FallbackPolicy,
    precision: EvalPrecision,
    online: Option<OnlineSolver>,
    tol: f64,
    max_snap_tol: f64,
    has_large_offset: bool,
    all_isolated: bool,
    dom_lo_pad: Vec<f64>,
    dom_hi_pad: Vec<f64>,
    /// Per-region isolation certificate (populated for `nr <= 8192` via `certify_region_isolation_farkas`).
    region_isolated: Vec<bool>,
    /// Normalized unpadded per-region AABBs `[nr * p]` (populated for `nr <= 8192` for O(1) trajectory check).
    norm_aabb_lo: Vec<f64>,
    norm_aabb_hi: Vec<f64>,
    /// Precomputed inverse `[-1, 1]^p` row norms + optional 4-wide `f64` SoA halfspaces (`nr <= 8192`).
    inv_row_norm_box: Vec<f64>,
    reg_soa_offsets: Vec<u64>,
    reg_soa_a: AlignedVec<f64>,
    reg_soa_b: AlignedVec<f64>,
    reg_soa_inv_norm: AlignedVec<f64>,
}

impl ExplicitEvaluator {
    /// Construct an explicit-only evaluator (`FallbackPolicy::ExplicitOnly`, normalized `tol = 1e-7`).
    pub fn try_new(solution: ExplicitSolution) -> Result<Self, String> {
        Self::try_build(
            solution,
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            IndexBuildConfig::default(),
        )
    }

    /// Construct an explicit-only evaluator (`FallbackPolicy::ExplicitOnly`, normalized `tol = 1e-7`).
    pub fn new(solution: ExplicitSolution) -> Self {
        Self::try_new(solution).expect("failed to build ExplicitEvaluator")
    }

    /// Construct an evaluator directly from an [`ExplicitSolution`] and optional [`OnlineSolver`]
    /// using the default [`ExactSearchIndex`] (`ParetoSlim`) configuration.
    pub fn try_from_table(
        solution: ExplicitSolution,
        online: Option<OnlineSolver>,
    ) -> Result<Self, String> {
        let fallback = if online.is_some() {
            FallbackPolicy::AllowOnlineFallback
        } else {
            FallbackPolicy::ExplicitOnly
        };
        Self::try_build(
            solution,
            fallback,
            online,
            1e-7,
            0.0,
            IndexBuildConfig::default(),
        )
    }

    /// Construct an evaluator directly from an [`ExplicitSolution`] and optional [`OnlineSolver`]
    /// using the default [`ExactSearchIndex`] (`ParetoSlim`) configuration.
    pub fn from_table(solution: ExplicitSolution, online: Option<OnlineSolver>) -> Self {
        Self::try_from_table(solution, online).expect("failed to build ExplicitEvaluator")
    }

    /// Construct an evaluator with an explicit [`IndexBuildConfig`] (`ParetoSlim`, `MaxSpeed`,
    /// `TondelOhdd`, or `UltraSlim`) and fallback policy, returning `Err` on malformed input.
    pub fn try_with_config(
        solution: ExplicitSolution,
        fallback: FallbackPolicy,
        online: Option<OnlineSolver>,
        tol: f64,
        max_snap_tol: f64,
        config: IndexBuildConfig,
    ) -> Result<Self, String> {
        Self::try_build(solution, fallback, online, tol, max_snap_tol, config)
    }

    /// Construct an evaluator with an explicit [`IndexBuildConfig`] (`ParetoSlim`, `MaxSpeed`,
    /// `TondelOhdd`, or `UltraSlim`) and fallback policy.
    pub fn with_config(
        solution: ExplicitSolution,
        fallback: FallbackPolicy,
        online: Option<OnlineSolver>,
        tol: f64,
        max_snap_tol: f64,
        config: IndexBuildConfig,
    ) -> Self {
        Self::try_with_config(solution, fallback, online, tol, max_snap_tol, config)
            .expect("failed to build ExplicitEvaluator")
    }

    /// Construct an evaluator with `FallbackPolicy::NearestRegion` up to normalized distance `max_snap_tol`.
    pub fn try_with_nearest_region(
        solution: ExplicitSolution,
        online: Option<OnlineSolver>,
        max_snap_tol: f64,
    ) -> Result<Self, String> {
        if !(max_snap_tol >= 0.0 && !max_snap_tol.is_nan()) {
            return Err("max_snap_tol must be non-negative and non-NaN".to_string());
        }
        let tol = 1e-7_f64.min(max_snap_tol);
        Self::try_build(
            solution,
            FallbackPolicy::NearestRegion,
            online,
            tol,
            max_snap_tol,
            IndexBuildConfig::default(),
        )
    }

    /// Construct an evaluator with `FallbackPolicy::NearestRegion` up to normalized distance `max_snap_tol`.
    pub fn with_nearest_region(
        solution: ExplicitSolution,
        online: Option<OnlineSolver>,
        max_snap_tol: f64,
    ) -> Self {
        Self::try_with_nearest_region(solution, online, max_snap_tol)
            .expect("failed to build ExplicitEvaluator")
    }

    /// Construct an evaluator with online fallback (`FallbackPolicy::AllowOnlineFallback`, normalized `tol = 1e-7`).
    pub fn try_with_online_fallback(
        solution: ExplicitSolution,
        online: OnlineSolver,
    ) -> Result<Self, String> {
        Self::try_build(
            solution,
            FallbackPolicy::AllowOnlineFallback,
            Some(online),
            1e-7,
            0.0,
            IndexBuildConfig::default(),
        )
    }

    /// Construct an evaluator with online fallback (`FallbackPolicy::AllowOnlineFallback`, normalized `tol = 1e-7`).
    pub fn with_online_fallback(solution: ExplicitSolution, online: OnlineSolver) -> Self {
        Self::try_with_online_fallback(solution, online).expect("failed to build ExplicitEvaluator")
    }

    /// Borrow the underlying [`ExactSearchIndex`].
    #[inline]
    pub fn index(&self) -> &ExactSearchIndex {
        &self.index
    }

    /// Runtime memory report of the underlying [`ExactSearchIndex`].
    #[inline]
    pub fn memory_report(&self) -> IndexMemoryReport {
        self.index.memory_report()
    }

    /// Static WCET bounds of the underlying [`ExactSearchIndex`].
    #[inline]
    pub fn wcet_bounds(&self) -> StaticWcetBounds {
        self.index.wcet_bounds()
    }

    /// Builder helper to configure [`EvalPrecision`] (default: [`EvalPrecision::AdaptiveEft106`]).
    #[inline]
    pub fn with_precision(mut self, precision: EvalPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Update the numerical [`EvalPrecision`] mode.
    #[inline]
    pub fn set_precision(&mut self, precision: EvalPrecision) {
        self.precision = precision;
    }

    /// Return the active [`EvalPrecision`] mode.
    #[inline]
    pub fn precision(&self) -> EvalPrecision {
        self.precision
    }

    /// Update the normalized `[-1, 1]^p` boundary membership tolerance `tol` and refresh bounds/isolation.
    pub fn set_tolerance(&mut self, tol: f64) {
        assert!(
            tol >= 0.0 && tol.is_finite(),
            "tol must be finite and non-negative"
        );
        let old_tol = self.index_cfg.tol;
        self.tol = tol;
        let hit_tol = self.explicit_hit_tol();
        self.index_cfg.tol = hit_tol;
        let raw_ref = self.online.as_ref().map(OnlineSolver::raw);
        let nr = self.solution.n_regions;
        let dom = self.index.domain();
        for j in 0..dom.p {
            let pad = tol * dom.scale_eff[j];
            self.dom_lo_pad[j] = dom.dom_lo[j] - pad;
            self.dom_hi_pad[j] = dom.dom_hi[j] + pad;
        }
        if nr <= ISOLATION_AND_SOA_MAX_REGIONS || tol != old_tol {
            if let Ok(prep) = PreprocessedPartition::build(
                &self.solution,
                raw_ref,
                tol.max(1e-9),
                self.index_cfg.mode == IndexMode::TondelOhdd,
                self.index_cfg.threads,
            ) {
                if let Ok(new_idx) = ExactSearchIndex::build_from_preprocessed(
                    &self.solution,
                    &prep,
                    &self.index_cfg,
                ) {
                    self.index = new_idx;
                }
                if nr <= ISOLATION_AND_SOA_MAX_REGIONS && nr > 0 {
                    let iso = certify_region_isolation_farkas(
                        &prep.centered,
                        &prep.aabb,
                        hit_tol,
                        false,
                        None,
                    );
                    self.norm_aabb_lo = prep.aabb.lo;
                    self.norm_aabb_hi = prep.aabb.hi;
                    self.region_isolated = iso.region_isolated;
                    self.all_isolated = self.region_isolated.iter().all(|&v| v);
                }
            }
        }
    }

    #[inline]
    pub fn solution(&self) -> &ExplicitSolution {
        &self.solution
    }

    #[inline]
    pub fn fallback_policy(&self) -> FallbackPolicy {
        self.fallback
    }

    /// Return the active normalized `[-1, 1]^p` boundary membership tolerance.
    #[inline]
    pub fn tolerance(&self) -> f64 {
        self.tol
    }

    /// Return the underlying [`IndexMode`] (`ParetoSlim`, `MaxSpeed`, `TondelOhdd`, or `UltraSlim`).
    #[inline]
    pub fn index_mode(&self) -> IndexMode {
        self.index.mode()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn region_isolated(&self) -> &[bool] {
        &self.region_isolated
    }

    /// Fallible constructor validating solution structure, status, online dimensions, primal-law
    /// presence, and tolerances.
    pub fn try_build(
        solution: ExplicitSolution,
        fallback: FallbackPolicy,
        online: Option<OnlineSolver>,
        tol: f64,
        max_snap_tol: f64,
        mut config: IndexBuildConfig,
    ) -> Result<Self, String> {
        if !(tol >= 0.0 && tol.is_finite()) {
            return Err("tol must be finite and non-negative".to_string());
        }
        if !(max_snap_tol >= 0.0 && !max_snap_tol.is_nan()) {
            return Err("max_snap_tol must be non-negative and non-NaN".to_string());
        }
        match &solution.status {
            empqp_core::types::SolveStatus::Solved
            | empqp_core::types::SolveStatus::TimeLimitReached
            | empqp_core::types::SolveStatus::RegionLimitReached
            | empqp_core::types::SolveStatus::MemoryLimitReached => {}
            st => {
                return Err(format!(
                    "ExplicitEvaluator requires an evaluable solution status, got {st}"
                ));
            }
        }
        if solution.n == 0 || solution.p == 0 {
            return Err(format!(
                "invalid ExplicitSolution dimensions n={}, p={}",
                solution.n, solution.p
            ));
        }
        if solution.theta_center.len() != solution.p || solution.theta_scale.len() != solution.p {
            return Err(format!(
                "theta_center/theta_scale length mismatch with p={}",
                solution.p
            ));
        }
        if solution.theta_center.iter().any(|v| !v.is_finite()) {
            return Err("non-finite theta_center".to_string());
        }
        if let Some(ref solver) = online {
            let raw = solver.raw();
            if raw.n != solution.n || raw.p != solution.p {
                return Err(format!(
                    "OnlineSolver dimensions (n={}, p={}) do not match ExplicitSolution (n={}, p={})",
                    raw.n, raw.p, solution.n, solution.p
                ));
            }
        }
        if solution.n_regions > 0 && !solution.has_primal_laws() {
            return Err(
                "ExplicitEvaluator requires primal control laws (f_z/g_z); re-solve with compute_primal_laws=true"
                    .to_string(),
            );
        }
        let hit_tol = if fallback == FallbackPolicy::AllowOnlineFallback && online.is_some() {
            tol.min(1e-12)
        } else {
            tol
        };
        config.tol = hit_tol;
        let raw_ref = online.as_ref().map(OnlineSolver::raw);
        let prep = PreprocessedPartition::build(
            &solution,
            raw_ref,
            tol.max(1e-9),
            config.mode == IndexMode::TondelOhdd,
            config.threads,
        )?;
        let index = ExactSearchIndex::build_from_preprocessed(&solution, &prep, &config)?;

        let p = solution.p;
        let nr = solution.n_regions;
        let dom = index.domain();

        let has_large_offset = (0..p).any(|j| {
            let c = dom.theta_center[j].abs();
            let s = dom.scale_eff[j].max(1e-30);
            c > 1e3 * s || c > 1e4
        });

        let mut dom_lo_pad = Vec::with_capacity(p);
        let mut dom_hi_pad = Vec::with_capacity(p);
        for j in 0..p {
            let pad = tol * dom.scale_eff[j];
            dom_lo_pad.push(dom.dom_lo[j] - pad);
            dom_hi_pad.push(dom.dom_hi[j] + pad);
        }

        // For small/medium tables (`nr <= 8192`), compute Farkas isolation certificates and pack
        // 4-wide `f64` SoA halfspaces for exact overlap arbitration & EFT106 precision checks.
        let mut region_isolated = vec![false; nr];
        let mut all_isolated = false;
        let mut norm_aabb_lo = Vec::new();
        let mut norm_aabb_hi = Vec::new();
        let mut inv_row_norm_box = Vec::new();
        let mut reg_soa_offsets = Vec::new();
        let mut reg_soa_a = AlignedVec::zeroed(0);
        let mut reg_soa_b = AlignedVec::zeroed(0);
        let mut reg_soa_inv_norm = AlignedVec::zeroed(0);

        if nr <= ISOLATION_AND_SOA_MAX_REGIONS {
            inv_row_norm_box = prep.centered.inv_row_norm_box.clone();

            reg_soa_offsets = Vec::with_capacity(nr + 1);
            let mut total_reg_blocks = 0usize;
            reg_soa_offsets.push(0u64);
            for r in 0..nr {
                let hs_start = solution.region_halfspace_offsets[r] as usize;
                let hs_end = solution.region_halfspace_offsets[r + 1] as usize;
                total_reg_blocks += (hs_end - hs_start).div_ceil(4);
                reg_soa_offsets.push(total_reg_blocks as u64);
            }
            reg_soa_a = AlignedVec::zeroed(total_reg_blocks * p * 4);
            reg_soa_b = AlignedVec::zeroed(total_reg_blocks * 4);
            reg_soa_inv_norm = AlignedVec::zeroed(total_reg_blocks * 4);
            for r in 0..nr {
                let hs_start = solution.region_halfspace_offsets[r] as usize;
                let hs_end = solution.region_halfspace_offsets[r + 1] as usize;
                let k = hs_end - hs_start;
                let blk_start = reg_soa_offsets[r] as usize;
                let n_blk = k.div_ceil(4);
                for lb in 0..n_blk {
                    let blk = blk_start + lb;
                    let row_off = lb * 4;
                    let count = (k - row_off).min(4);
                    let a_blk_base = blk * p * 4;
                    let b_blk_base = blk * 4;
                    for lane in 0..count {
                        let h = hs_start + row_off + lane;
                        reg_soa_b[b_blk_base + lane] = solution.b_reg[h];
                        reg_soa_inv_norm[b_blk_base + lane] = inv_row_norm_box[h];
                        for j in 0..p {
                            reg_soa_a[a_blk_base + j * 4 + lane] = solution.a_reg[h * p + j];
                        }
                    }
                }
            }

            if nr > 0 {
                let iso = certify_region_isolation_farkas(
                    &prep.centered,
                    &prep.aabb,
                    hit_tol,
                    false,
                    None,
                );
                norm_aabb_lo = prep.aabb.lo;
                norm_aabb_hi = prep.aabb.hi;
                region_isolated = iso.region_isolated;
                all_isolated = region_isolated.iter().all(|&v| v);
            }
        }

        Ok(Self {
            solution,
            index,
            index_cfg: config,
            fallback,
            precision: EvalPrecision::AdaptiveEft106,
            online,
            tol,
            max_snap_tol,
            has_large_offset,
            all_isolated,
            dom_lo_pad,
            dom_hi_pad,
            region_isolated,
            norm_aabb_lo,
            norm_aabb_hi,
            inv_row_norm_box,
            reg_soa_offsets,
            reg_soa_a,
            reg_soa_b,
            reg_soa_inv_norm,
        })
    }

    /// Effective explicit-hit halfspace tolerance.
    ///
    /// Under `FallbackPolicy::AllowOnlineFallback` with an attached `OnlineSolver`, cap explicit-hit
    /// boundary slack at `1e-12` so points landing inside sub-`min_norm_radius` skipped thin regions
    /// cleanly escalate to `OnlineSolver` rather than silently returning a neighboring suboptimal law.
    #[inline]
    fn explicit_hit_tol(&self) -> f64 {
        if self.fallback == FallbackPolicy::AllowOnlineFallback && self.online.is_some() {
            self.tol.min(1e-12)
        } else {
            self.tol
        }
    }

    #[inline]
    fn strict_interior_cutoff(&self) -> (f64, f64) {
        let eps_buf = 1.0e-9_f64.max(self.tol * 1.0e-6);
        let strict_cutoff = -self.tol - eps_buf;
        let actual_buf = ((-strict_cutoff) - self.tol).max(0.0);
        (strict_cutoff, actual_buf)
    }

    /// Check whether `theta` lies inside `[thmin, thmax]` and `A_th^T theta <= b_th` within normalized `self.tol`.
    fn is_in_parameter_domain(&self, theta: &[f64]) -> bool {
        let dom = self.index.domain();
        is_in_parameter_domain_common(
            theta,
            &self.dom_lo_pad,
            &self.dom_hi_pad,
            &dom.ath_rows,
            &dom.bth_vals,
            &dom.ath_inv_norm_box,
            self.tol,
            self.precision,
        )
    }

    /// Compute normalized `[-1, 1]^p` maximum violation for region `r`, returning early once `v > cutoff`.
    #[inline]
    fn region_max_violation_pruned_with_tier(
        &self,
        r: usize,
        theta: &[f64],
        cutoff: f64,
        tier: CpuTier,
    ) -> f64 {
        let p = self.solution.p;
        let hs_start = self.solution.region_halfspace_offsets[r] as usize;
        let hs_end = self.solution.region_halfspace_offsets[r + 1] as usize;
        let n_hs = hs_end - hs_start;
        if n_hs == 0 {
            return 0.0;
        }
        if !self.reg_soa_offsets.is_empty() {
            let blk_start = self.reg_soa_offsets[r] as usize;
            let blk_end = self.reg_soa_offsets[r + 1] as usize;
            return evaluator_simd::region_max_violation_soa(
                &self.reg_soa_a[blk_start * p * 4..blk_end * p * 4],
                &self.reg_soa_b[blk_start * 4..blk_end * 4],
                &self.reg_soa_inv_norm[blk_start * 4..blk_end * 4],
                &self.solution.a_reg[hs_start * p..hs_end * p],
                &self.solution.b_reg[hs_start..hs_end],
                &self.inv_row_norm_box[hs_start..hs_end],
                n_hs,
                theta,
                cutoff,
                self.precision,
                tier,
            );
        }
        // Fallback scalar check for large tables (`nr > 8192`) without SoA memory bloat.
        let dom = self.index.domain();
        let mut max_v = f64::NEG_INFINITY;
        for h in hs_start..hs_end {
            let row = &self.solution.a_reg[h * p..(h + 1) * p];
            let inv = box_row_inv_norm(row, &dom.scale_eff);
            let v = eval_halfspace_violation_scalar(
                row,
                self.solution.b_reg[h],
                inv,
                theta,
                cutoff,
                self.precision,
            );
            if v.is_nan() {
                return f64::INFINITY;
            }
            if v > max_v {
                max_v = v;
            }
            if max_v > cutoff {
                return max_v;
            }
        }
        max_v
    }

    #[inline]
    fn eval_primal_region(
        &self,
        r: usize,
        theta: &[f64],
        out_z: &mut [f64],
        tier: CpuTier,
    ) -> bool {
        let Some((fz, gz)) = self.solution.region_law(r) else {
            return false;
        };
        evaluator_simd::eval_primal_law_simd(
            fz,
            gz,
            theta,
            self.solution.n,
            self.solution.p,
            out_z,
            self.precision,
            tier,
        );
        true
    }

    /// Collect candidates from the active index (`TondelOhdd` if enabled, else `KdopBvh`).
    /// Returns `true` when candidates were produced by `TondelOhdd` (allowing a sound `KdopBvh`
    /// fallback scan if no OHDD candidate verifies within `self.tol`).
    fn collect_candidates(&self, theta: &[f64], out: &mut Vec<usize>, tier: CpuTier) -> bool {
        out.clear();
        let dom = self.index.domain();
        let p = dom.p;
        let mut q_hat_stack = [0.0f64; 32];
        let mut q_hat_dyn;
        let q_hat: &mut [f64] = if p <= 32 {
            &mut q_hat_stack[..p]
        } else {
            q_hat_dyn = vec![0.0f64; p];
            &mut q_hat_dyn
        };
        for j in 0..p {
            let qh = (theta[j] - dom.theta_center[j]) * dom.inv_scale[j];
            if !qh.is_finite() {
                return false;
            }
            q_hat[j] = qh;
        }
        if self.index.mode() == IndexMode::TondelOhdd {
            if let Some(ohdd) = self.index.tondel_ohdd() {
                ohdd.visit_leaves(q_hat, None, |regs| {
                    for &r in regs {
                        let ri = r as usize;
                        if !out.contains(&ri) {
                            out.push(ri);
                        }
                    }
                    None::<()>
                });
                if !out.is_empty() {
                    return true;
                }
            }
        }
        if let Some(bvh) = self.index.kdop_bvh() {
            bvh.visit_leaves(q_hat, tier, |regs, _| {
                for &r in regs {
                    out.push(r as usize);
                }
                None::<()>
            });
        }
        false
    }

    fn collect_bvh_candidates(&self, theta: &[f64], out: &mut Vec<usize>, tier: CpuTier) {
        out.clear();
        let Some(bvh) = self.index.kdop_bvh() else {
            return;
        };
        let dom = self.index.domain();
        let p = dom.p;
        let mut q_hat_stack = [0.0f64; 32];
        let mut q_hat_dyn;
        let q_hat: &mut [f64] = if p <= 32 {
            &mut q_hat_stack[..p]
        } else {
            q_hat_dyn = vec![0.0f64; p];
            &mut q_hat_dyn
        };
        for j in 0..p {
            let qh = (theta[j] - dom.theta_center[j]) * dom.inv_scale[j];
            if !qh.is_finite() {
                return;
            }
            q_hat[j] = qh;
        }
        bvh.visit_leaves(q_hat, tier, |regs, _| {
            for &r in regs {
                out.push(r as usize);
            }
            None::<()>
        });
    }

    fn eval_candidates_exact(
        &self,
        theta: &[f64],
        out_z: &mut [f64],
        ws: &mut OnlineWorkspace,
        tier: CpuTier,
    ) -> Option<EvalOutcome> {
        let n = self.solution.n;
        let (strict_cutoff, _) = self.strict_interior_cutoff();

        let max_rowwise_primal_rel = |raw: &MpqpRaw, z: &[f64]| -> f64 {
            let (rn, rm, rp) = (raw.n, raw.m, raw.p);
            if !z.iter().all(|v| v.is_finite()) {
                return f64::INFINITY;
            }
            let mut eq_stack = [false; 64];
            let mut eq_dyn = Vec::new();
            let is_eq: &mut [bool] = if rm <= 64 {
                &mut eq_stack[..rm]
            } else {
                eq_dyn.resize(rm, false);
                &mut eq_dyn
            };
            for &e in &raw.eq {
                let idx = e as usize;
                if idx < rm {
                    is_eq[idx] = true;
                }
            }
            let mut max_rel = 0.0f64;
            for i in 0..rm {
                let a_row = &raw.a[i * rn..(i + 1) * rn];
                let bth_row = &raw.b_th[i * rp..(i + 1) * rp];
                let mut az = 0.0f64;
                let mut abs_az = 0.0f64;
                for j in 0..rn {
                    az = fmadd(a_row[j], z[j], az);
                    abs_az = fmadd(a_row[j].abs(), z[j].abs(), abs_az);
                }
                let mut rhs = raw.b[i];
                for j in 0..rp {
                    rhs = fmadd(bth_row[j], theta[j], rhs);
                }
                let diff = az - rhs;
                if !diff.is_finite() {
                    return f64::INFINITY;
                }
                let v = if is_eq[i] { diff.abs() } else { diff.max(0.0) };
                if v > 0.0 {
                    let sc = 1.0 + rhs.abs() + abs_az;
                    if !sc.is_finite() {
                        return f64::INFINITY;
                    }
                    let rel = v / sc;
                    if !rel.is_finite() {
                        return f64::INFINITY;
                    }
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
            }
            max_rel
        };

        let mut best_r: Option<usize> = None;
        let mut best_viol = f64::INFINITY;
        let mut best_obj = f64::INFINITY;
        let mut best_pv: Option<f64> = None;

        let hit_tol = self.explicit_hit_tol();
        for idx in 0..ws.eval_candidates.len() {
            let r = ws.eval_candidates[idx];
            let viol = self.region_max_violation_pruned_with_tier(r, theta, hit_tol, tier);
            if viol > hit_tol || viol.is_nan() {
                continue;
            }

            if best_r.is_none() {
                let has_law = self.eval_primal_region(r, theta, out_z, tier);
                if !has_law {
                    continue;
                }
                let obj = self
                    .online
                    .as_ref()
                    .map(|s| s.raw().eval_objective(out_z, theta))
                    .filter(|o| o.is_finite());
                best_r = Some(r);
                best_viol = viol;
                best_obj = obj.unwrap_or(f64::INFINITY);
                // Only break early strictly inside Farkas-certified interior (preserve boundary arbitration!).
                if self.all_isolated && viol < strict_cutoff {
                    break;
                }
                continue;
            }

            if ws.eval_trial_z.len() != n {
                ws.eval_trial_z.resize(n, 0.0);
            }
            let has_law = self.eval_primal_region(r, theta, &mut ws.eval_trial_z, tier);
            if !has_law {
                continue;
            }
            let obj = self
                .online
                .as_ref()
                .map(|s| s.raw().eval_objective(&ws.eval_trial_z, theta))
                .filter(|o| o.is_finite());

            // Gate boundary/overlap objective arbitration on primal feasibility so a slightly
            // outside-the-facet (`0 < viol <= tol`) infeasible law cannot win with a lower objective.
            let mut cur_pv_opt: Option<f64> = None;
            let pv_decided = if let Some(s) = self.online.as_ref() {
                let raw = s.raw();
                let bpv = *best_pv.get_or_insert_with(|| max_rowwise_primal_rel(raw, out_z));
                let cpv = max_rowwise_primal_rel(raw, &ws.eval_trial_z);
                cur_pv_opt = Some(cpv);
                let pv_tol = 1e-9_f64;
                let best_feas = bpv <= pv_tol;
                let cur_feas = cpv <= pv_tol;
                if cur_feas != best_feas {
                    Some(cur_feas)
                } else if !cur_feas && (cpv - bpv).abs() > 1e-11 * (1.0 + bpv) {
                    Some(cpv < bpv)
                } else {
                    None
                }
            } else {
                None
            };

            let prev_r = best_r.unwrap_or(usize::MAX);
            let better = if let Some(dec) = pv_decided {
                dec
            } else {
                match (obj, best_obj.is_finite()) {
                    (Some(cur_o), true) => {
                        if cur_o < best_obj - 1e-12 * (1.0 + best_obj.abs()) {
                            true
                        } else if (cur_o - best_obj).abs() <= 1e-12 * (1.0 + best_obj.abs()) {
                            viol < best_viol - 1e-14
                                || ((viol - best_viol).abs() <= 1e-14 && r < prev_r)
                        } else {
                            false
                        }
                    }
                    (Some(_), false) => true,
                    (None, true) => false,
                    (None, false) => {
                        viol < best_viol - 1e-14
                            || ((viol - best_viol).abs() <= 1e-14 && r < prev_r)
                    }
                }
            };

            if better {
                best_r = Some(r);
                best_viol = viol;
                best_obj = obj.unwrap_or(f64::INFINITY);
                if cur_pv_opt.is_some() {
                    best_pv = cur_pv_opt;
                }
                out_z.copy_from_slice(&ws.eval_trial_z);
            }
        }

        best_r.map(|r| EvalOutcome {
            status: EvalStatus::HitExplicit,
            region_idx: Some(r),
            objective: best_obj,
            max_violation: best_viol.max(0.0),
        })
    }

    /// Evaluate explicit control law at `theta` (allocating temporary query scratch if needed).
    pub fn evaluate(&self, theta: &[f64]) -> EvalResult {
        let mut ws = OnlineWorkspace::default();
        self.evaluate_with_ws(theta, &mut ws)
    }

    /// Evaluate explicit control law at `theta` reusing `ws`.
    pub fn evaluate_with_ws(&self, theta: &[f64], ws: &mut OnlineWorkspace) -> EvalResult {
        let mut z = vec![0.0f64; self.solution.n];
        let out = self.evaluate_into(theta, &mut z, ws);
        EvalResult {
            status: out.status,
            region_idx: out.region_idx,
            z,
            objective: if out.objective.is_finite() {
                Some(out.objective)
            } else {
                None
            },
            max_violation: out.max_violation,
        }
    }

    /// Single-point evaluation writing `z*(theta)` directly into `out_z`.
    pub fn evaluate_into(
        &self,
        theta: &[f64],
        out_z: &mut [f64],
        ws: &mut OnlineWorkspace,
    ) -> EvalOutcome {
        self.evaluate_into_with_tier(theta, out_z, ws, CpuTier::active())
    }

    pub(crate) fn evaluate_into_with_tier(
        &self,
        theta: &[f64],
        out_z: &mut [f64],
        ws: &mut OnlineWorkspace,
        tier: CpuTier,
    ) -> EvalOutcome {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        assert_eq!(theta.len(), self.solution.p, "theta length mismatch");
        assert_eq!(out_z.len(), self.solution.n, "out_z length mismatch");
        let nr = self.solution.n_regions;

        // Fail closed on any NaN/Inf or out-of-domain parameter BEFORE explicit lookup.
        if !theta.iter().all(|v| v.is_finite()) || !self.is_in_parameter_domain(theta) {
            out_z.fill(0.0);
            return EvalOutcome {
                status: EvalStatus::OutOfDomain,
                region_idx: None,
                objective: f64::INFINITY,
                max_violation: f64::INFINITY,
            };
        }

        // Fast path for large tables (`nr > 8192`) via unified ExactSearchIndex (zero-allocation via ws.index_ws)!
        if nr > ISOLATION_AND_SOA_MAX_REGIONS {
            let res = self
                .index
                .eval_into_with_tier(theta, out_z, &mut ws.index_ws, tier);
            if let Some(r) = res.region_idx {
                if self.has_large_offset && self.precision != EvalPrecision::Fast53 {
                    let _ = self
                        .index
                        .eval_region_eft106(r, theta, out_z, &mut ws.index_ws, tier);
                }
                let obj = self
                    .online
                    .as_ref()
                    .map(|s| s.raw().eval_objective(out_z, theta))
                    .filter(|o| o.is_finite())
                    .unwrap_or(f64::INFINITY);
                return EvalOutcome {
                    status: EvalStatus::HitExplicit,
                    region_idx: Some(r),
                    objective: obj,
                    max_violation: 0.0,
                };
            }
        } else if nr > 0 {
            // Exact overlap-arbitrated lookup backed by `ExactSearchIndex` (TondelOhdd or KdopBvh)!
            let used_ohdd = self.collect_candidates(theta, &mut ws.eval_candidates, tier);
            if let Some(outcome) = self.eval_candidates_exact(theta, out_z, ws, tier) {
                return outcome;
            }
            // Sound BVH fallback when TondelOhdd misses or truncates dual-branch exploration.
            if used_ohdd && self.index.kdop_bvh().is_some() {
                self.collect_bvh_candidates(theta, &mut ws.eval_candidates, tier);
                if let Some(outcome) = self.eval_candidates_exact(theta, out_z, ws, tier) {
                    return outcome;
                }
            }
        }

        if self.fallback == FallbackPolicy::NearestRegion {
            let mut nearest_r: Option<usize> = None;
            let mut nearest_viol = self.max_snap_tol;
            for r in 0..nr {
                let cutoff = nearest_viol + 1e-14;
                let v = self.region_max_violation_pruned_with_tier(r, theta, cutoff, tier);
                if v.is_finite() && v <= self.max_snap_tol {
                    let take = match nearest_r {
                        None => true,
                        Some(prev_r) => {
                            v < nearest_viol - 1e-14
                                || ((v - nearest_viol).abs() <= 1e-14 && r < prev_r)
                        }
                    };
                    if take {
                        nearest_r = Some(r);
                        nearest_viol = v;
                    }
                }
            }

            if let Some(r) = nearest_r {
                let has_law = self.eval_primal_region(r, theta, out_z, tier);
                let prim_tol = self.tol.max(1e-7);
                let prim_ok = has_law
                    && self
                        .online
                        .as_ref()
                        .is_none_or(|s| s.raw().max_primal_violation(out_z, theta) <= prim_tol);
                if prim_ok {
                    let obj = self
                        .online
                        .as_ref()
                        .map(|s| s.raw().eval_objective(out_z, theta))
                        .filter(|o| o.is_finite())
                        .unwrap_or(f64::INFINITY);
                    return EvalOutcome {
                        status: EvalStatus::HitNearestRegion,
                        region_idx: Some(r),
                        objective: obj,
                        max_violation: nearest_viol.max(0.0),
                    };
                }
                out_z.fill(0.0);
            }

            if let Some(ref solver) = self.online {
                return Self::run_online_fallback_into(solver, theta, out_z, ws);
            }
            out_z.fill(0.0);
            return EvalOutcome {
                status: EvalStatus::OutOfDomain,
                region_idx: None,
                objective: f64::INFINITY,
                max_violation: f64::INFINITY,
            };
        }

        match (self.fallback, &self.online) {
            (FallbackPolicy::AllowOnlineFallback, Some(solver)) => {
                Self::run_online_fallback_into(solver, theta, out_z, ws)
            }
            _ => {
                out_z.fill(0.0);
                EvalOutcome {
                    status: EvalStatus::OutOfDomain,
                    region_idx: None,
                    objective: f64::INFINITY,
                    max_violation: f64::INFINITY,
                }
            }
        }
    }

    /// Allocation-free batch evaluation over row-major `thetas` (`[n_queries * p]`).
    pub fn evaluate_batch_into(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_status: &mut [EvalStatus],
        out_regions: Option<&mut [u32]>,
        ws: &mut OnlineWorkspace,
    ) {
        self.evaluate_batch_into_with_tier(
            thetas,
            out_z,
            out_status,
            out_regions,
            ws,
            CpuTier::active(),
        );
    }

    pub(crate) fn evaluate_batch_into_with_tier(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_status: &mut [EvalStatus],
        mut out_regions: Option<&mut [u32]>,
        ws: &mut OnlineWorkspace,
        tier: CpuTier,
    ) {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        let p = self.solution.p;
        let n = self.solution.n;
        let nr = self.solution.n_regions;
        assert!(p > 0, "parameter dimension p must be positive");
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        assert_eq!(out_z.len(), n_queries * n, "out_z length mismatch");
        assert_eq!(out_status.len(), n_queries, "out_status length mismatch");
        if let Some(ref regs) = out_regions {
            assert_eq!(regs.len(), n_queries, "out_regions length mismatch");
        }
        if n_queries == 0 {
            return;
        }

        // Large-table AMAC-12 fast path (`nr > 8192`): hide L3/DRAM latency via ExactSearchIndex!
        if nr > ISOLATION_AND_SOA_MAX_REGIONS && !self.has_large_offset {
            let mut tmp_regs;
            let reg_slice: &mut [u32] = match out_regions.as_deref_mut() {
                Some(r) => r,
                None => {
                    tmp_regs = vec![REGION_NONE; n_queries];
                    &mut tmp_regs
                }
            };
            self.index
                .eval_batch_amac_with_tier(thetas, out_z, Some(reg_slice), tier);
            for q in 0..n_queries {
                if reg_slice[q] != REGION_NONE {
                    out_status[q] = EvalStatus::HitExplicit;
                } else {
                    let th = &thetas[q * p..(q + 1) * p];
                    let z_slot = &mut out_z[q * n..(q + 1) * n];
                    let out = self.evaluate_into_with_tier(th, z_slot, ws, tier);
                    out_status[q] = out.status;
                    reg_slice[q] = out
                        .region_idx
                        .and_then(|r| u32::try_from(r).ok())
                        .unwrap_or(REGION_NONE);
                }
            }
            return;
        }

        let dom = self.index.domain();
        let (strict_cutoff, _actual_buf) = self.strict_interior_cutoff();
        let mut last_r: Option<usize> = None;

        for q in 0..n_queries {
            let theta = &thetas[q * p..(q + 1) * p];
            let z_slot = &mut out_z[q * n..(q + 1) * n];

            if !theta.iter().all(|v| v.is_finite()) || !self.is_in_parameter_domain(theta) {
                z_slot.fill(0.0);
                out_status[q] = EvalStatus::OutOfDomain;
                if let Some(ref mut regs) = out_regions {
                    regs[q] = REGION_NONE;
                }
                continue;
            }

            // Provably sound strict-interior trajectory locality fast path gated by Farkas isolation.
            if let Some(r) = last_r {
                if r < self.region_isolated.len() && self.region_isolated[r] {
                    let r_base = r * p;
                    let mut in_box = true;
                    for j in 0..p {
                        let qh = (theta[j] - dom.theta_center[j]) * dom.inv_scale[j];
                        if !(qh >= self.norm_aabb_lo[r_base + j]
                            && qh <= self.norm_aabb_hi[r_base + j])
                        {
                            in_box = false;
                            break;
                        }
                    }
                    if in_box {
                        let viol = self.region_max_violation_pruned_with_tier(
                            r,
                            theta,
                            strict_cutoff,
                            tier,
                        );
                        if viol < strict_cutoff {
                            let has_law = self.eval_primal_region(r, theta, z_slot, tier);
                            if !has_law {
                                z_slot.fill(0.0);
                            }
                            out_status[q] = EvalStatus::HitExplicit;
                            if let Some(ref mut regs) = out_regions {
                                regs[q] = u32::try_from(r).unwrap_or(REGION_NONE);
                            }
                            continue;
                        }
                    }
                }
            }

            let out = self.evaluate_into_with_tier(theta, z_slot, ws, tier);
            out_status[q] = out.status;
            if let Some(ref mut regs) = out_regions {
                regs[q] = out
                    .region_idx
                    .and_then(|r| u32::try_from(r).ok())
                    .unwrap_or(REGION_NONE);
            }
            if let Some(r) = out.region_idx {
                last_r = Some(r);
            }
        }
    }

    /// Evaluate a row-major batch of queries `thetas` (`[n_queries * p]`) on a single thread.
    pub fn evaluate_batch(&self, thetas: &[f64]) -> BatchEvalResult {
        let p = self.solution.p;
        let n = self.solution.n;
        assert!(p > 0, "parameter dimension p must be positive");
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        let mut z = vec![0.0f64; n_queries * n];
        let mut status = vec![EvalStatus::OutOfDomain; n_queries];
        let mut regions = vec![REGION_NONE; n_queries];
        let mut ws = OnlineWorkspace::default();
        self.evaluate_batch_into(thetas, &mut z, &mut status, Some(&mut regions), &mut ws);
        BatchEvalResult { z, status, regions }
    }

    /// Parallel batch evaluation over row-major `thetas` (`[n_queries * p]`) using `std::thread::scope`.
    pub fn evaluate_batch_parallel_into(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_status: &mut [EvalStatus],
        out_regions: Option<&mut [u32]>,
        threads: usize,
    ) {
        let p = self.solution.p;
        let n = self.solution.n;
        assert!(p > 0, "parameter dimension p must be positive");
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        assert_eq!(out_z.len(), n_queries * n, "out_z length mismatch");
        assert_eq!(out_status.len(), n_queries, "out_status length mismatch");
        if let Some(ref regs) = out_regions {
            assert_eq!(regs.len(), n_queries, "out_regions length mismatch");
        }
        if n_queries == 0 {
            return;
        }

        let (n_threads, chunk_queries) = resolve_parallel_batch_plan(n_queries, threads);
        if n_threads <= 1 {
            let mut ws = OnlineWorkspace::default();
            self.evaluate_batch_into(thetas, out_z, out_status, out_regions, &mut ws);
            return;
        }

        let mut chunks = Vec::with_capacity(n_threads);
        let mut rem_thetas = thetas;
        let mut rem_z = out_z;
        let mut rem_status = out_status;
        let mut rem_regions = out_regions;
        while !rem_status.is_empty() {
            let take = chunk_queries.min(rem_status.len());
            let (th_chunk, th_rest) = rem_thetas.split_at(take * p);
            let (z_chunk, z_rest) = rem_z.split_at_mut(take * n);
            let (st_chunk, st_rest) = rem_status.split_at_mut(take);
            let (reg_chunk, reg_rest) = match rem_regions {
                Some(r) => {
                    let (a, b) = r.split_at_mut(take);
                    (Some(a), Some(b))
                }
                None => (None, None),
            };
            rem_thetas = th_rest;
            rem_z = z_rest;
            rem_status = st_rest;
            rem_regions = reg_rest;
            chunks.push((th_chunk, z_chunk, st_chunk, reg_chunk));
        }

        run_scoped_batch(chunks, |(th_c, z_c, st_c, reg_c)| {
            let mut ws = OnlineWorkspace::default();
            self.evaluate_batch_into(th_c, z_c, st_c, reg_c, &mut ws);
        });
    }

    /// Evaluate a row-major batch of queries `thetas` (`[n_queries * p]`) across `threads` workers.
    pub fn evaluate_batch_parallel(&self, thetas: &[f64], threads: usize) -> BatchEvalResult {
        let p = self.solution.p;
        let n = self.solution.n;
        assert!(p > 0, "parameter dimension p must be positive");
        assert_eq!(thetas.len() % p, 0, "thetas length must be a multiple of p");
        let n_queries = thetas.len() / p;
        let mut z = vec![0.0f64; n_queries * n];
        let mut status = vec![EvalStatus::OutOfDomain; n_queries];
        let mut regions = vec![REGION_NONE; n_queries];
        self.evaluate_batch_parallel_into(thetas, &mut z, &mut status, Some(&mut regions), threads);
        BatchEvalResult { z, status, regions }
    }

    fn run_online_fallback_into(
        solver: &OnlineSolver,
        theta: &[f64],
        out_z: &mut [f64],
        ws: &mut OnlineWorkspace,
    ) -> EvalOutcome {
        let (online_status, objective, kkt_residual, _iterations) =
            solver.solve_at_warm_noalloc(theta, None, ws);
        let status = match online_status {
            OnlineStatus::Optimal => EvalStatus::HitOnlineFallback,
            OnlineStatus::Infeasible => EvalStatus::Infeasible,
            _ => EvalStatus::NumericalError,
        };
        if ws.z.len() == out_z.len() {
            out_z.copy_from_slice(&ws.z);
        } else {
            out_z.fill(0.0);
        }
        EvalOutcome {
            status,
            region_idx: None,
            objective: if objective.is_finite() {
                objective
            } else {
                f64::INFINITY
            },
            max_violation: if kkt_residual.is_nan() {
                f64::INFINITY
            } else {
                kkt_residual
            },
        }
    }
}
