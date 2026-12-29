//! Opaque handle definitions, `#[repr(C)]` POD structs, and ABI status/enum mappings.
//!
//! # Architectural Boundary
//! Defines the exact C99 binary layout shared with `include/empqp.h` and `bindings/python/empqp/_ffi.py`.
//! All `#[repr(C)]` structures are explicitly ordered for zero implicit padding across 64-bit
//! `x86_64` and `aarch64` ABIs.

use empqp_core::types::{
    EvalStatus, ExplicitSolution, FallbackPolicy, MpqpRaw, OutputMap, ProblemClass, SolveStatus,
    R_MIN,
};
use empqp_online::{EvalPrecision, ExplicitEvaluator, OnlineSolver, OnlineStatus};
use empqp_verify::{VerifyReport, VerifyStatus};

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

// Sink modes (`EmpqpSolveConfig::sink_mode`)
pub const EMPQP_SINK_FULL: u32 = 0;
pub const EMPQP_SINK_COUNT_ONLY: u32 = 1;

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
