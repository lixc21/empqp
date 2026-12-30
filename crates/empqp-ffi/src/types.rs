//! Opaque handle definitions, `#[repr(C)]` POD structs, and ABI status/enum mappings.
//!
//! # Architectural Boundary
//! Defines the exact C99 binary layout shared with `include/empqp.h` and `bindings/python/empqp/_ffi.py`.
//! All `#[repr(C)]` structures are explicitly ordered for zero implicit padding across 64-bit
//! `x86_64` and `aarch64` ABIs.

use std::ffi::{c_char, c_void};

use empqp_core::types::{
    EvalStatus, ExplicitSolution, FallbackPolicy, MpqpRaw, OutputMap, ProblemClass, RegionFlags,
    SolveStatus, R_MIN,
};
use empqp_online::{
    EvalPrecision, ExplicitEvaluator, HybridPath, IndexMemoryReport, IndexMode, OnlineSolver,
    OnlineStatus, StaticWcetBounds, TopKRanking,
};
use empqp_verify::{AuditStatus, VerifyReport, VerifyStatus};

// ---------------------------------------------------------------------------
// Opaque FFI Handles
// ---------------------------------------------------------------------------

/// Opaque handle owning an unnormalized mpQP/mpLP [`MpqpRaw`] and optional [`OutputMap`].
pub struct EmpqpProblem {
    pub(crate) raw: MpqpRaw,
    pub(crate) output_map: Option<OutputMap>,
}

/// Opaque handle owning an explicit polyhedral solution ([`ExplicitSolution`]).
pub struct EmpqpSolution {
    pub(crate) inner: ExplicitSolution,
}

/// Opaque handle owning an [`ExplicitEvaluator`] plus optional [`OnlineSolver`] for
/// fallback Jacobian sensitivity extraction.
pub struct EmpqpEvaluator {
    pub(crate) inner: ExplicitEvaluator,
    pub(crate) fallback_solver: Option<OnlineSolver>,
}

/// Opaque handle owning a fixed-parameter [`OnlineSolver`].
pub struct EmpqpOnlineSolver {
    pub(crate) inner: OnlineSolver,
}

// ---------------------------------------------------------------------------
// ABI Constants Matching `include/empqp.h`
// ---------------------------------------------------------------------------

/// Sentinel region index returned when no explicit critical region matched.
pub const EMPQP_REGION_NONE: u32 = empqp_online::REGION_NONE;

// Sink modes (`EmpqpSolveConfig::sink_mode` / `EmpqpSolveConfigEx::sink_mode`)
pub const EMPQP_SINK_FULL: u32 = 0;
pub const EMPQP_SINK_COUNT_ONLY: u32 = 1;
pub const EMPQP_SINK_BOUNDARY: u32 = 2;
pub const EMPQP_SINK_LIPSCHITZ: u32 = 3;

// Per-region provenance & degeneracy bitflags (`empqp_solution_get_region_flags`)
pub const EMPQP_REGION_FLAG_QR_PROTECTED: u32 = RegionFlags::USED_QR_PROTECTION;
pub const EMPQP_REGION_FLAG_DEGENERATE_PRIMAL: u32 = RegionFlags::IS_DEGENERATE_PRIMAL;
pub const EMPQP_REGION_FLAG_DEGENERATE_DUAL: u32 = RegionFlags::IS_DEGENERATE_DUAL;
pub const EMPQP_REGION_FLAG_RADIUS_LOWER_BOUND: u32 = RegionFlags::IS_RADIUS_LOWER_BOUND;

// Evaluator index profile (`empqp_evaluator_new_ex`)
pub const EMPQP_INDEX_PARETO_SLIM: i32 = 0;
pub const EMPQP_INDEX_MAX_SPEED: i32 = 1;
pub const EMPQP_INDEX_TONDEL_OHDD: i32 = 2;
pub const EMPQP_INDEX_ULTRA_SLIM: i32 = 3;

// HybridEvaluator Top-K region ranking policy (`empqp_hybrid_new`)
pub const EMPQP_TOPK_CROSS_EXACT: i32 = 0;
pub const EMPQP_TOPK_CROSS_ZERO_LP: i32 = 1;
pub const EMPQP_TOPK_EXACT_CHEB: i32 = 2;
pub const EMPQP_TOPK_STORED_RADIUS: i32 = 3;

// HybridEvaluator per-query execution path (`empqp_online::HybridPath`)
pub const EMPQP_HYBRID_EXPLICIT_HIT: i32 = 0;
pub const EMPQP_HYBRID_WARM_START: i32 = 1;
pub const EMPQP_HYBRID_COLD_FALLBACK: i32 = 2;
pub const EMPQP_HYBRID_OUT_OF_DOMAIN: i32 = 3;
pub const EMPQP_HYBRID_INFEASIBLE: i32 = 4;
pub const EMPQP_HYBRID_NUMERICAL_ERROR: i32 = 5;

// Fair-audit verdict (`EmpqpFairAuditReport::strict_status` / `relaxed_status`)
pub const EMPQP_AUDIT_PASS: i32 = 0;
pub const EMPQP_AUDIT_FAIL: i32 = 1;
pub const EMPQP_AUDIT_UNKNOWN: i32 = 2;

// Solution payload availability bitflags (`empqp_solution_aux_flags`)
pub const EMPQP_SOL_HAS_PRIMAL_LAWS: u32 = 1 << 0;
pub const EMPQP_SOL_HAS_DUALS: u32 = 1 << 1;
pub const EMPQP_SOL_HAS_VALUE_FN: u32 = 1 << 2;
pub const EMPQP_SOL_HAS_OUTPUT_MAP: u32 = 1 << 3;

// Problem class (`EmpqpSolveStats::problem_class`)
pub const EMPQP_CLASS_STRICT_CONVEX_QP: i32 = 0;
pub const EMPQP_CLASS_PSD_QP: i32 = 1;
pub const EMPQP_CLASS_LINEAR_PROGRAM: i32 = 2;
pub const EMPQP_CLASS_NON_CONVEX: i32 = 3;
pub const EMPQP_CLASS_INFEASIBLE: i32 = 4;
pub const EMPQP_CLASS_EMPTY_DOMAIN: i32 = 5;
pub const EMPQP_CLASS_UNBOUNDED: i32 = 6;

// Offline solve status (`EmpqpSolveStats::solve_status`)
pub const EMPQP_SOLVE_STATUS_SOLVED: i32 = 0;
pub const EMPQP_SOLVE_STATUS_INFEASIBLE: i32 = 1;
pub const EMPQP_SOLVE_STATUS_EMPTY_DOMAIN: i32 = 2;
pub const EMPQP_SOLVE_STATUS_NON_CONVEX: i32 = 3;
pub const EMPQP_SOLVE_STATUS_UNBOUNDED: i32 = 4;
pub const EMPQP_SOLVE_STATUS_INVALID_INPUT: i32 = 5;
pub const EMPQP_SOLVE_STATUS_TIME_LIMIT: i32 = 6;
pub const EMPQP_SOLVE_STATUS_REGION_LIMIT: i32 = 7;
pub const EMPQP_SOLVE_STATUS_MEMORY_LIMIT: i32 = 8;
pub const EMPQP_SOLVE_STATUS_NUMERICAL_ERROR: i32 = 9;

// Verification verdict (`EmpqpVerifyReport::status`)
pub const EMPQP_VERIFY_NOT_RUN: i32 = -1;
pub const EMPQP_VERIFY_PASS: i32 = 0;
pub const EMPQP_VERIFY_STRUCTURAL_ERROR: i32 = 1;
pub const EMPQP_VERIFY_FAILED_KKT: i32 = 2;
pub const EMPQP_VERIFY_OVERLAP: i32 = 3;
pub const EMPQP_VERIFY_UNCOVERED_GAP: i32 = 4;
pub const EMPQP_VERIFY_UNRESOLVED_COVERAGE: i32 = 5;
pub const EMPQP_VERIFY_HREP_MISMATCH: i32 = 6;
pub const EMPQP_VERIFY_INTERIOR_FAILURE: i32 = 7;

// Evaluator fallback policy
pub const EMPQP_FALLBACK_EXPLICIT_ONLY: i32 = 0;
pub const EMPQP_FALLBACK_NEAREST_REGION: i32 = 1;
pub const EMPQP_FALLBACK_ONLINE: i32 = 2;

// Evaluator numerical precision
pub const EMPQP_PRECISION_FAST_53: i32 = 0;
pub const EMPQP_PRECISION_ADAPTIVE_EFT_106: i32 = 1;
pub const EMPQP_PRECISION_EXACT_EFT_106: i32 = 2;

// Evaluator status
pub const EMPQP_EVAL_HIT_EXPLICIT: i32 = 0;
pub const EMPQP_EVAL_HIT_NEAREST_REGION: i32 = 1;
pub const EMPQP_EVAL_HIT_ONLINE_FALLBACK: i32 = 2;
pub const EMPQP_EVAL_OUT_OF_DOMAIN: i32 = 3;
pub const EMPQP_EVAL_INFEASIBLE: i32 = 4;
pub const EMPQP_EVAL_NUMERICAL_ERROR: i32 = 5;

// Online solver status
pub const EMPQP_ONLINE_OPTIMAL: i32 = 0;
pub const EMPQP_ONLINE_INFEASIBLE: i32 = 1;
pub const EMPQP_ONLINE_UNBOUNDED: i32 = 2;
pub const EMPQP_ONLINE_NON_CONVEX: i32 = 3;
pub const EMPQP_ONLINE_NUMERICAL_ERROR: i32 = 4;

// ---------------------------------------------------------------------------
// `#[repr(C)]` Configuration & Telemetry Structs
// ---------------------------------------------------------------------------

/// Offline solver configuration passed to `empqp_solve_offline`.
///
/// Layout: 64 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpSolveConfig {
    /// Minimum normalized Chebyshev radius (`0.0` => default `R_MIN = 1e-7`, else `>= 1e-7`).
    pub radius: f64,
    /// Wall-clock time limit in seconds (`0.0` => unlimited).
    pub timeout_s: f64,
    /// Memory budget in bytes (`0` => unlimited).
    pub max_mem_bytes: u64,
    /// Maximum critical regions (`0` => unlimited).
    pub max_regions: u64,
    /// Per-leaf visited budget for cooperative domain decomposition (`0` => auto).
    pub decomp_budget: u64,
    /// Worker thread count (`0` => auto, clamped to `[1, 64]`).
    pub threads: u32,
    /// Sink mode (`0` = `EMPQP_SINK_FULL`, `1` = `EMPQP_SINK_COUNT_ONLY`).
    pub sink_mode: u32,
    /// Run independent `empqp-verify` after full solve (`0` = off, `1` = on).
    pub verify_flag: u32,
    /// Compute active dual affine laws (`0` = off, `1` = on).
    pub compute_duals: u32,
    /// Compute piecewise-quadratic value function `V*(theta)` (`0` = off, `1` = on).
    pub compute_value_fn: u32,
    /// Reserved for future flags; must be `0`.
    pub reserved_flags: u32,
}

impl Default for EmpqpSolveConfig {
    fn default() -> Self {
        Self {
            radius: R_MIN,
            timeout_s: 0.0,
            max_mem_bytes: 0,
            max_regions: 0,
            decomp_budget: 0,
            threads: 1,
            sink_mode: EMPQP_SINK_FULL,
            verify_flag: 0,
            compute_duals: 0,
            compute_value_fn: 0,
            reserved_flags: 0,
        }
    }
}

/// Offline solve telemetry written by `empqp_solve_offline`.
///
/// Layout: 112 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpSolveStats {
    pub n_regions: u64,
    pub n_halfspaces: u64,
    pub n_candidates_checked: u64,
    pub n_lp_calls: u64,
    pub n_qr_protected: u64,
    pub n_ray_rescues: u64,
    pub inward_probes: u64,
    pub zero_vol_expanded: u64,
    pub max_kkt_residual: f64,
    pub solve_time_secs: f64,
    pub min_radius_norm: f64,
    pub max_radius_norm: f64,
    pub solve_status: i32,
    pub problem_class: i32,
    pub verify_status: i32,
    pub verify_passed: i32,
}

impl Default for EmpqpSolveStats {
    fn default() -> Self {
        Self {
            n_regions: 0,
            n_halfspaces: 0,
            n_candidates_checked: 0,
            n_lp_calls: 0,
            n_qr_protected: 0,
            n_ray_rescues: 0,
            inward_probes: 0,
            zero_vol_expanded: 0,
            max_kkt_residual: 0.0,
            solve_time_secs: 0.0,
            min_radius_norm: 0.0,
            max_radius_norm: 0.0,
            solve_status: EMPQP_SOLVE_STATUS_INVALID_INPUT,
            problem_class: EMPQP_CLASS_STRICT_CONVEX_QP,
            verify_status: EMPQP_VERIFY_NOT_RUN,
            verify_passed: -1,
        }
    }
}

/// Independent verification report written by `empqp_verify_solution`.
///
/// Layout: 80 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpVerifyReport {
    pub structural_errors: u64,
    pub kkt_failures: u64,
    pub interior_failures: u64,
    pub hrep_mismatches: u64,
    pub overlap_errors: u64,
    pub true_gaps: u64,
    pub unresolved_gaps: u64,
    pub max_kkt_err: f64,
    pub elapsed_secs: f64,
    pub passed: i32,
    pub status: i32,
}

impl From<&VerifyReport> for EmpqpVerifyReport {
    fn from(r: &VerifyReport) -> Self {
        Self {
            structural_errors: r.structural_errors as u64,
            kkt_failures: r.kkt_failures as u64,
            interior_failures: r.interior_failures as u64,
            hrep_mismatches: r.hrep_mismatches as u64,
            overlap_errors: r.overlap_errors as u64,
            true_gaps: r.true_gaps as u64,
            unresolved_gaps: r.unresolved_gaps as u64,
            max_kkt_err: r.max_kkt_err,
            elapsed_secs: r.elapsed_secs,
            passed: i32::from(r.passed),
            status: verify_status_to_code(r.status),
        }
    }
}

// ---------------------------------------------------------------------------
// ABI v1.1 Extended `#[repr(C)]` Configuration, Telemetry & Callback Structs
// ---------------------------------------------------------------------------

/// Extended offline solver configuration passed to `empqp_solve_offline_ex` and
/// `empqp_solve_stream`.
///
/// Layout: 72 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpSolveConfigEx {
    /// Minimum normalized Chebyshev radius (`0.0` => default `R_MIN = 1e-7`, else `>= 1e-7`).
    pub radius: f64,
    /// Wall-clock time limit in seconds (`0.0` => unlimited).
    pub timeout_s: f64,
    /// Memory budget in bytes (`0` => unlimited).
    pub max_mem_bytes: u64,
    /// Maximum critical regions (`0` => unlimited).
    pub max_regions: u64,
    /// Per-leaf visited budget for cooperative domain decomposition (`0` => auto).
    pub decomp_budget: u64,
    /// Worker thread count (`0` => auto, clamped to `[1, 64]`).
    pub threads: u32,
    /// Sink mode: `0`=Full, `1`=CountOnly, `2`=Boundary, `3`=Lipschitz.
    pub sink_mode: u32,
    /// Run independent `empqp-verify` after full solve (`0` = off, `1` = on).
    pub verify_flag: u32,
    /// Materialize primal affine laws `z*(theta) = F_z theta + g_z` (`0` = off, `1` = on, default `1`).
    pub compute_primal_laws: u32,
    /// Compute active dual affine laws (`0` = off, `1` = on).
    pub compute_duals: u32,
    /// Compute piecewise-quadratic value function `V*(theta)` (`0` = off, `1` = on).
    pub compute_value_fn: u32,
    /// Fail closed on `r_cut`-straddling Chebyshev radii (`0` = keep-biased default, `1` = strict).
    pub strict_radius_cut: u32,
    /// Reserved for future flags; must be `0`.
    pub reserved_flags: u32,
}

impl Default for EmpqpSolveConfigEx {
    fn default() -> Self {
        Self {
            radius: R_MIN,
            timeout_s: 0.0,
            max_mem_bytes: 0,
            max_regions: 0,
            decomp_budget: 0,
            threads: 1,
            sink_mode: EMPQP_SINK_FULL,
            verify_flag: 0,
            compute_primal_laws: 1,
            compute_duals: 0,
            compute_value_fn: 0,
            strict_radius_cut: 0,
            reserved_flags: 0,
        }
    }
}

/// Extended offline solve telemetry written by `empqp_solve_offline_ex` and `empqp_solve_stream`.
///
/// Layout: 448 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpSolveStatsEx {
    pub n_regions: u64,
    pub n_halfspaces: u64,
    pub n_candidates_checked: u64,
    pub n_lp_calls: u64,
    pub n_qr_protected: u64,
    pub n_ray_rescues: u64,
    pub inward_probes: u64,
    pub zero_vol_expanded: u64,
    pub n_thin_traversed: u64,
    pub n_eft_ir_calls: u64,
    pub n_ambiguous_radius_kept: u64,
    pub n_ambiguous_radius_thin: u64,
    /// Region index achieving `lipschitz_max_spectral_norm`, or `UINT64_MAX` if none.
    pub lipschitz_worst_region_idx: u64,
    /// Retained sink heap bytes (e.g. `FullExplicitSink` / `BoundaryOnlySink`).
    pub sink_bytes: u64,
    pub max_kkt_residual: f64,
    pub solve_time_secs: f64,
    pub min_radius_norm: f64,
    pub max_radius_norm: f64,
    pub lipschitz_max_spectral_norm: f64,
    pub lipschitz_max_frobenius_norm: f64,
    pub lipschitz_max_l1_norm: f64,
    pub lipschitz_max_linf_norm: f64,
    pub solve_status: i32,
    pub problem_class: i32,
    pub verify_status: i32,
    pub verify_passed: i32,
    /// NUL-terminated UTF-8 status detail (e.g. `NumericalError` reason or `"stopped by callback"`).
    pub status_reason: [c_char; 256],
}

impl Default for EmpqpSolveStatsEx {
    fn default() -> Self {
        Self {
            n_regions: 0,
            n_halfspaces: 0,
            n_candidates_checked: 0,
            n_lp_calls: 0,
            n_qr_protected: 0,
            n_ray_rescues: 0,
            inward_probes: 0,
            zero_vol_expanded: 0,
            n_thin_traversed: 0,
            n_eft_ir_calls: 0,
            n_ambiguous_radius_kept: 0,
            n_ambiguous_radius_thin: 0,
            lipschitz_worst_region_idx: u64::MAX,
            sink_bytes: 0,
            max_kkt_residual: 0.0,
            solve_time_secs: 0.0,
            min_radius_norm: 0.0,
            max_radius_norm: 0.0,
            lipschitz_max_spectral_norm: 0.0,
            lipschitz_max_frobenius_norm: 0.0,
            lipschitz_max_l1_norm: 0.0,
            lipschitz_max_linf_norm: 0.0,
            solve_status: EMPQP_SOLVE_STATUS_INVALID_INPUT,
            problem_class: EMPQP_CLASS_STRICT_CONVEX_QP,
            verify_status: EMPQP_VERIFY_NOT_RUN,
            verify_passed: -1,
            status_reason: [0; 256],
        }
    }
}

/// Borrowed view of one emitted critical region passed to `EmpqpRegionCallback` during
/// `empqp_solve_stream`. Pointers remain valid only for the duration of the callback invocation.
///
/// Layout: 88 bytes on 64-bit platforms (56 bytes on 32-bit), 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct EmpqpRegionCallbackView {
    pub region_idx: u64,
    pub cheb_radius_norm: f64,
    pub n_facets: usize,
    pub n_active: usize,
    pub active_set: *const u32,
    pub a_orig: *const f64,
    pub b_orig: *const f64,
    pub cheb_center_orig: *const f64,
    /// Optional row-major `[n * p]` primal gain (`NULL` when `compute_primal_laws == 0`).
    pub f_z: *const f64,
    /// Optional `[n]` primal offset (`NULL` when `compute_primal_laws == 0`).
    pub g_z: *const f64,
    /// Bitmask of `EMPQP_REGION_FLAG_*`.
    pub flags: u32,
    /// Explicit padding; always `0`.
    pub _pad: u32,
}

/// Streaming region callback invoked by `empqp_solve_stream`.
///
/// Return `0` to continue, `> 0` to stop early cleanly (`EMPQP_OK`), or `< 0` to abort with an
/// error (`EMPQP_ERR_SOLVE_FAILED`).
pub type EmpqpRegionCallback =
    unsafe extern "C" fn(view: *const EmpqpRegionCallbackView, user_data: *mut c_void) -> i32;

/// Cross-solver Tier-A & optional Tier-B fair-audit report written by `empqp_fair_audit`.
///
/// Layout: 120 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpFairAuditReport {
    pub n_emp_ge_1e7: u64,
    pub n_emp_gt_1e6: u64,
    pub n_certified_witnesses: u64,
    pub n_evaluated: u64,
    pub n_unresolved: u64,
    pub n_ext: u64,
    pub missed_uncovered: u64,
    pub missed_infeasible: u64,
    pub missed_suboptimal: u64,
    pub missed_total: u64,
    pub missed_upper_bound: u64,
    pub n_distinct_laws_gt_1e6: u64,
    pub runtime_secs: f64,
    pub strict_status: i32,
    pub relaxed_status: i32,
    pub has_tier_b: i32,
    pub is_strictly_convex: i32,
}

impl Default for EmpqpFairAuditReport {
    fn default() -> Self {
        Self {
            n_emp_ge_1e7: 0,
            n_emp_gt_1e6: 0,
            n_certified_witnesses: 0,
            n_evaluated: 0,
            n_unresolved: 0,
            n_ext: 0,
            missed_uncovered: 0,
            missed_infeasible: 0,
            missed_suboptimal: 0,
            missed_total: 0,
            missed_upper_bound: 0,
            n_distinct_laws_gt_1e6: 0,
            runtime_secs: 0.0,
            strict_status: EMPQP_AUDIT_UNKNOWN,
            relaxed_status: EMPQP_AUDIT_UNKNOWN,
            has_tier_b: 0,
            is_strictly_convex: 0,
        }
    }
}

/// Runtime memory breakdown of an [`EmpqpEvaluator`]'s underlying `ExactSearchIndex`
/// (1:1 mirror of [`IndexMemoryReport`]).
///
/// Layout: 112 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EmpqpEvaluatorMemoryReport {
    pub super_tree_bytes: u64,
    pub hot_hrep_bytes: u64,
    pub hot_law_bytes: u64,
    pub cold_hrep_i8_bytes: u64,
    pub exact_cold_hrep_bytes: u64,
    pub full_hrep_bytes: u64,
    pub rank1_forest_bytes: u64,
    pub bvh_bytes: u64,
    pub ohdd_bytes: u64,
    pub active_sets_bytes: u64,
    pub qp_core_bytes: u64,
    pub exact_hrep_fallback_bytes: u64,
    pub total_bytes: u64,
    pub bytes_per_region: f64,
}

impl From<&IndexMemoryReport> for EmpqpEvaluatorMemoryReport {
    fn from(r: &IndexMemoryReport) -> Self {
        Self {
            super_tree_bytes: r.super_tree_bytes as u64,
            hot_hrep_bytes: r.hot_hrep_bytes as u64,
            hot_law_bytes: r.hot_law_bytes as u64,
            cold_hrep_i8_bytes: r.cold_hrep_i8_bytes as u64,
            exact_cold_hrep_bytes: r.exact_cold_hrep_bytes as u64,
            full_hrep_bytes: r.full_hrep_bytes as u64,
            rank1_forest_bytes: r.rank1_forest_bytes as u64,
            bvh_bytes: r.bvh_bytes as u64,
            ohdd_bytes: r.ohdd_bytes as u64,
            active_sets_bytes: r.active_sets_bytes as u64,
            qp_core_bytes: r.qp_core_bytes as u64,
            exact_hrep_fallback_bytes: r.exact_hrep_fallback_bytes as u64,
            total_bytes: r.total_bytes as u64,
            bytes_per_region: r.bytes_per_region,
        }
    }
}

/// Static worst-case execution time & structural envelope of an [`EmpqpEvaluator`]
/// (1:1 mirror of [`StaticWcetBounds`]).
///
/// Layout: 120 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EmpqpEvaluatorWcetBounds {
    pub n_regions: u64,
    pub p: u64,
    pub n: u64,
    pub m: u64,
    pub super_tree_max_depth: u64,
    pub bvh_max_depth: u64,
    pub bvh_leaf_size: u64,
    pub ohdd_max_depth: u64,
    pub ohdd_max_leaf_size: u64,
    pub ohdd_worst_case_dot_flops: u64,
    pub max_active_set_size: u64,
    pub hot_regions: u64,
    pub l3_hot_regions: u64,
    pub cold_regions: u64,
    pub index_mode: i32,
    pub _pad: i32,
}

impl From<&StaticWcetBounds> for EmpqpEvaluatorWcetBounds {
    fn from(b: &StaticWcetBounds) -> Self {
        Self {
            n_regions: b.n_regions as u64,
            p: b.p as u64,
            n: b.n as u64,
            m: b.m as u64,
            super_tree_max_depth: b.super_tree_max_depth as u64,
            bvh_max_depth: b.bvh_max_depth as u64,
            bvh_leaf_size: b.bvh_leaf_size as u64,
            ohdd_max_depth: b.ohdd_max_depth as u64,
            ohdd_max_leaf_size: b.ohdd_max_leaf_size as u64,
            ohdd_worst_case_dot_flops: b.ohdd_worst_case_dot_flops as u64,
            max_active_set_size: b.max_active_set_size as u64,
            hot_regions: b.hot_regions as u64,
            l3_hot_regions: b.l3_hot_regions as u64,
            cold_regions: b.cold_regions as u64,
            index_mode: index_mode_to_code(b.mode),
            _pad: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Enum Conversion Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn solve_status_to_code(status: &SolveStatus) -> i32 {
    status.code() as i32
}

#[inline]
pub(crate) fn problem_class_to_code(class: ProblemClass) -> i32 {
    class as u8 as i32
}

#[inline]
pub(crate) fn verify_status_to_code(status: VerifyStatus) -> i32 {
    match status {
        VerifyStatus::Pass => EMPQP_VERIFY_PASS,
        VerifyStatus::StructuralError => EMPQP_VERIFY_STRUCTURAL_ERROR,
        VerifyStatus::FailedKkt => EMPQP_VERIFY_FAILED_KKT,
        VerifyStatus::Overlap => EMPQP_VERIFY_OVERLAP,
        VerifyStatus::UncoveredGap => EMPQP_VERIFY_UNCOVERED_GAP,
        VerifyStatus::UnresolvedCoverage => EMPQP_VERIFY_UNRESOLVED_COVERAGE,
        VerifyStatus::HrepMismatch => EMPQP_VERIFY_HREP_MISMATCH,
        VerifyStatus::InteriorFailure => EMPQP_VERIFY_INTERIOR_FAILURE,
    }
}

#[inline]
pub(crate) fn fallback_policy_from_code(code: i32) -> Option<FallbackPolicy> {
    match code {
        EMPQP_FALLBACK_EXPLICIT_ONLY => Some(FallbackPolicy::ExplicitOnly),
        EMPQP_FALLBACK_NEAREST_REGION => Some(FallbackPolicy::NearestRegion),
        EMPQP_FALLBACK_ONLINE => Some(FallbackPolicy::AllowOnlineFallback),
        _ => None,
    }
}

#[inline]
pub(crate) fn precision_from_code(code: i32) -> Option<EvalPrecision> {
    match code {
        EMPQP_PRECISION_FAST_53 => Some(EvalPrecision::Fast53),
        EMPQP_PRECISION_ADAPTIVE_EFT_106 => Some(EvalPrecision::AdaptiveEft106),
        EMPQP_PRECISION_EXACT_EFT_106 => Some(EvalPrecision::ExactEft106),
        _ => None,
    }
}

#[inline]
pub(crate) fn eval_status_to_code(status: EvalStatus) -> i32 {
    match status {
        EvalStatus::HitExplicit => EMPQP_EVAL_HIT_EXPLICIT,
        EvalStatus::HitNearestRegion => EMPQP_EVAL_HIT_NEAREST_REGION,
        EvalStatus::HitOnlineFallback => EMPQP_EVAL_HIT_ONLINE_FALLBACK,
        EvalStatus::OutOfDomain => EMPQP_EVAL_OUT_OF_DOMAIN,
        EvalStatus::Infeasible => EMPQP_EVAL_INFEASIBLE,
        EvalStatus::NumericalError => EMPQP_EVAL_NUMERICAL_ERROR,
    }
}

#[inline]
pub(crate) fn online_status_to_code(status: OnlineStatus) -> i32 {
    match status {
        OnlineStatus::Optimal => EMPQP_ONLINE_OPTIMAL,
        OnlineStatus::Infeasible => EMPQP_ONLINE_INFEASIBLE,
        OnlineStatus::Unbounded => EMPQP_ONLINE_UNBOUNDED,
        OnlineStatus::NonConvex => EMPQP_ONLINE_NON_CONVEX,
        OnlineStatus::NumericalError => EMPQP_ONLINE_NUMERICAL_ERROR,
    }
}

#[inline]
pub(crate) fn index_mode_from_code(code: i32) -> Option<IndexMode> {
    match code {
        EMPQP_INDEX_PARETO_SLIM => Some(IndexMode::ParetoSlim),
        EMPQP_INDEX_MAX_SPEED => Some(IndexMode::MaxSpeed),
        EMPQP_INDEX_TONDEL_OHDD => Some(IndexMode::TondelOhdd),
        EMPQP_INDEX_ULTRA_SLIM => Some(IndexMode::UltraSlim),
        _ => None,
    }
}

#[inline]
pub(crate) fn index_mode_to_code(mode: IndexMode) -> i32 {
    match mode {
        IndexMode::ParetoSlim => EMPQP_INDEX_PARETO_SLIM,
        IndexMode::MaxSpeed => EMPQP_INDEX_MAX_SPEED,
        IndexMode::TondelOhdd => EMPQP_INDEX_TONDEL_OHDD,
        IndexMode::UltraSlim => EMPQP_INDEX_ULTRA_SLIM,
    }
}

#[inline]
pub(crate) fn topk_ranking_from_code(code: i32) -> Option<TopKRanking> {
    match code {
        EMPQP_TOPK_CROSS_EXACT => Some(TopKRanking::CrossPolytopeExact),
        EMPQP_TOPK_CROSS_ZERO_LP => Some(TopKRanking::CrossPolytopeZeroLp),
        EMPQP_TOPK_EXACT_CHEB => Some(TopKRanking::ExactChebyshevRadius),
        EMPQP_TOPK_STORED_RADIUS => Some(TopKRanking::StoredRadius),
        _ => None,
    }
}

#[inline]
pub(crate) fn hybrid_path_to_code(path: HybridPath) -> i32 {
    match path {
        HybridPath::ExplicitHit => EMPQP_HYBRID_EXPLICIT_HIT,
        HybridPath::WarmStart => EMPQP_HYBRID_WARM_START,
        HybridPath::ColdFallback => EMPQP_HYBRID_COLD_FALLBACK,
        HybridPath::OutOfDomain => EMPQP_HYBRID_OUT_OF_DOMAIN,
        HybridPath::Infeasible => EMPQP_HYBRID_INFEASIBLE,
        HybridPath::NumericalError => EMPQP_HYBRID_NUMERICAL_ERROR,
    }
}

#[inline]
pub(crate) fn audit_status_to_code(status: AuditStatus) -> i32 {
    match status {
        AuditStatus::Pass => EMPQP_AUDIT_PASS,
        AuditStatus::Fail => EMPQP_AUDIT_FAIL,
        AuditStatus::Unknown => EMPQP_AUDIT_UNKNOWN,
    }
}
