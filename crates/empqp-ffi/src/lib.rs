//! Zero-dependency stable C99 ABI and FFI crate for `empQP` (`empqp-ffi`).
//!
//! # Architectural Boundary
//! Exposes a panic-safe, C99-compatible ABI over `empqp-core`, `empqp-offline`, `empqp-online`,
//! and `empqp-verify` with zero external runtime crate dependencies, zero `-C target-cpu=native`,
//! and zero platform `fma`/`fmaf`/`fmal` imports. Every `extern "C"` symbol catches unwinds,
//! validates pointers, alignment, dimensions, buffer overlap, and finiteness, and reports rich
//! diagnostics via [`empqp_last_error`].
//!
//! # Modules
//! - [`error`]: ABI version (`v1.1`, 100% binary compatible with `v1.0`), status codes,
//!   thread-local error messages, and pointer validation.
//! - [`types`]: Opaque handles and zero-padding `#[repr(C)]` configuration/telemetry structures.
//! - [`problem`]: Dense `f64` problem construction, `.mpqpbin` load/save, and output-map attachment.
//! - [`solve`]: Offline explicit/count/boundary/lipschitz solving, streaming callback sink,
//!   `EMPQPSOL 1.0` I/O, direct region geometry accessors, independent verification, and fair audit.
//! - [`eval`]: Single/parallel-batch explicit evaluation (`ParetoSlim`/`MaxSpeed`/`TondelOhdd`/
//!   `UltraSlim`, memory & WCET reports, exact `F_z` Jacobian) and single/parallel-batch
//!   [`empqp_online::OnlineSolver`] evaluation.
//! - [`cert_tree`]: Certified shallow hybrid active-set tree (`CertifiedActiveSetTree`).
//! - [`hybrid`]: Semi-explicit Top-K `HybridEvaluator` (single, parallel-batch, trajectory).
//! - [`codegen`]: Freestanding zero-heap C99 codegen (`FastBst`, `TondelOhdd`, `Bvh`, clipping,
//!   storage precision, boundary policy, single-header).

#![deny(unsafe_op_in_unsafe_fn)]
// C99 ABI pointer, lifetime, and concurrency safety contracts are documented in `include/empqp.h`.
#![allow(clippy::missing_safety_doc)]

pub mod cert_tree;
pub mod codegen;
pub mod error;
pub mod eval;
pub mod hybrid;
pub mod problem;
pub mod solve;
pub mod types;

#[cfg(test)]
mod tests;

pub use cert_tree::{
    empqp_cert_tree_config_default, empqp_cert_tree_dims, empqp_cert_tree_eval_batch_f64,
    empqp_cert_tree_eval_single_f64, empqp_cert_tree_free, empqp_cert_tree_new,
    empqp_cert_tree_report, EmpqpCertBatchSummary, EmpqpCertQueryStats, EmpqpCertTree,
    EmpqpCertTreeConfig, EmpqpCertTreeReport,
};
pub use codegen::{
    empqp_codegen_options_default, empqp_codegen_options_ex_default, empqp_codegen_output_free,
    empqp_codegen_output_header, empqp_codegen_output_source, empqp_codegen_output_wcet,
    empqp_codegen_output_wcet_ex, empqp_codegen_output_write_files, empqp_solution_codegen_c99,
    empqp_solution_codegen_c99_ex, EmpqpCodegenOptions, EmpqpCodegenOptionsEx, EmpqpCodegenOutput,
    EmpqpCodegenWcet, EmpqpCodegenWcetEx, EMPQP_CODEGEN_BOUNDARY_AUTO,
    EMPQP_CODEGEN_BOUNDARY_CLAMP_DOMAIN, EMPQP_CODEGEN_BOUNDARY_EXTRAPOLATE,
    EMPQP_CODEGEN_BOUNDARY_STRICT, EMPQP_CODEGEN_INDEX_BVH, EMPQP_CODEGEN_INDEX_FAST_BST,
    EMPQP_CODEGEN_INDEX_TONDEL_OHDD, EMPQP_CODEGEN_SCALAR_F32, EMPQP_CODEGEN_SCALAR_F64,
    EMPQP_CODEGEN_STORAGE_F32, EMPQP_CODEGEN_STORAGE_F64, EMPQP_CODEGEN_STORAGE_SAME,
};
pub use error::{
    empqp_abi_version, empqp_last_error, EMPQP_ABI_VERSION, EMPQP_ABI_VERSION_1_0,
    EMPQP_ABI_VERSION_1_1, EMPQP_ERR_INVALID_ARG, EMPQP_ERR_IO, EMPQP_ERR_NULL,
    EMPQP_ERR_OUT_OF_MEMORY, EMPQP_ERR_PANIC, EMPQP_ERR_SOLVE_FAILED, EMPQP_ERR_UNSUPPORTED,
    EMPQP_OK,
};
pub use eval::{
    empqp_evaluator_dims, empqp_evaluator_eval_batch_f64, empqp_evaluator_eval_single_f64,
    empqp_evaluator_free, empqp_evaluator_memory_report, empqp_evaluator_new,
    empqp_evaluator_new_ex, empqp_evaluator_wcet_bounds, empqp_online_solver_dims,
    empqp_online_solver_free, empqp_online_solver_new, empqp_online_solver_solve_batch_f64,
    empqp_online_solver_solve_f64,
};
pub use hybrid::{
    empqp_hybrid_dims, empqp_hybrid_eval_batch_f64, empqp_hybrid_eval_single_f64,
    empqp_hybrid_eval_trajectory_f64, empqp_hybrid_free, empqp_hybrid_memory_report,
    empqp_hybrid_new, EmpqpHybridEvaluator, EmpqpHybridMemoryReport,
};
pub use problem::{
    empqp_problem_dims, empqp_problem_free, empqp_problem_load_file, empqp_problem_new_dense_f64,
    empqp_problem_save_file, empqp_problem_set_output_map,
};
pub use solve::{
    empqp_fair_audit, empqp_solution_aux_flags, empqp_solution_copy_all_geometry_f64,
    empqp_solution_dims, empqp_solution_domain_normalization, empqp_solution_free,
    empqp_solution_get_region_active_set, empqp_solution_get_region_cheb_ball_f64,
    empqp_solution_get_region_duals_f64, empqp_solution_get_region_flags,
    empqp_solution_get_region_halfspaces_f64, empqp_solution_get_region_law_f64,
    empqp_solution_get_region_output_law_f64, empqp_solution_get_region_value_fn_f64,
    empqp_solution_load_file, empqp_solution_num_regions, empqp_solution_save_file,
    empqp_solve_config_default, empqp_solve_config_ex_default, empqp_solve_offline,
    empqp_solve_offline_ex, empqp_solve_stream, empqp_verify_solution, empqp_verify_solution_ex,
};
pub use types::{
    EmpqpEvaluator, EmpqpEvaluatorMemoryReport, EmpqpEvaluatorWcetBounds, EmpqpFairAuditReport,
    EmpqpOnlineSolver, EmpqpProblem, EmpqpRegionCallback, EmpqpRegionCallbackView, EmpqpSolution,
    EmpqpSolveConfig, EmpqpSolveConfigEx, EmpqpSolveStats, EmpqpSolveStatsEx, EmpqpVerifyReport,
    EMPQP_AUDIT_FAIL, EMPQP_AUDIT_PASS, EMPQP_AUDIT_UNKNOWN, EMPQP_CLASS_EMPTY_DOMAIN,
    EMPQP_CLASS_INFEASIBLE, EMPQP_CLASS_LINEAR_PROGRAM, EMPQP_CLASS_NON_CONVEX, EMPQP_CLASS_PSD_QP,
    EMPQP_CLASS_STRICT_CONVEX_QP, EMPQP_CLASS_UNBOUNDED, EMPQP_EVAL_HIT_EXPLICIT,
    EMPQP_EVAL_HIT_NEAREST_REGION, EMPQP_EVAL_HIT_ONLINE_FALLBACK, EMPQP_EVAL_INFEASIBLE,
    EMPQP_EVAL_NUMERICAL_ERROR, EMPQP_EVAL_OUT_OF_DOMAIN, EMPQP_FALLBACK_EXPLICIT_ONLY,
    EMPQP_FALLBACK_NEAREST_REGION, EMPQP_FALLBACK_ONLINE, EMPQP_HYBRID_COLD_FALLBACK,
    EMPQP_HYBRID_EXPLICIT_HIT, EMPQP_HYBRID_INFEASIBLE, EMPQP_HYBRID_NUMERICAL_ERROR,
    EMPQP_HYBRID_OUT_OF_DOMAIN, EMPQP_HYBRID_WARM_START, EMPQP_INDEX_MAX_SPEED,
    EMPQP_INDEX_PARETO_SLIM, EMPQP_INDEX_TONDEL_OHDD, EMPQP_INDEX_ULTRA_SLIM,
    EMPQP_ONLINE_INFEASIBLE, EMPQP_ONLINE_NON_CONVEX, EMPQP_ONLINE_NUMERICAL_ERROR,
    EMPQP_ONLINE_OPTIMAL, EMPQP_ONLINE_UNBOUNDED, EMPQP_PRECISION_ADAPTIVE_EFT_106,
    EMPQP_PRECISION_EXACT_EFT_106, EMPQP_PRECISION_FAST_53, EMPQP_REGION_FLAG_DEGENERATE_DUAL,
    EMPQP_REGION_FLAG_DEGENERATE_PRIMAL, EMPQP_REGION_FLAG_QR_PROTECTED,
    EMPQP_REGION_FLAG_RADIUS_LOWER_BOUND, EMPQP_REGION_NONE, EMPQP_SINK_BOUNDARY,
    EMPQP_SINK_COUNT_ONLY, EMPQP_SINK_FULL, EMPQP_SINK_LIPSCHITZ, EMPQP_SOLVE_STATUS_EMPTY_DOMAIN,
    EMPQP_SOLVE_STATUS_INFEASIBLE, EMPQP_SOLVE_STATUS_INVALID_INPUT,
    EMPQP_SOLVE_STATUS_MEMORY_LIMIT, EMPQP_SOLVE_STATUS_NON_CONVEX,
    EMPQP_SOLVE_STATUS_NUMERICAL_ERROR, EMPQP_SOLVE_STATUS_REGION_LIMIT, EMPQP_SOLVE_STATUS_SOLVED,
    EMPQP_SOLVE_STATUS_TIME_LIMIT, EMPQP_SOLVE_STATUS_UNBOUNDED, EMPQP_SOL_HAS_DUALS,
    EMPQP_SOL_HAS_OUTPUT_MAP, EMPQP_SOL_HAS_PRIMAL_LAWS, EMPQP_SOL_HAS_VALUE_FN,
    EMPQP_TOPK_CROSS_EXACT, EMPQP_TOPK_CROSS_ZERO_LP, EMPQP_TOPK_EXACT_CHEB,
    EMPQP_TOPK_STORED_RADIUS, EMPQP_VERIFY_FAILED_KKT, EMPQP_VERIFY_HREP_MISMATCH,
    EMPQP_VERIFY_INTERIOR_FAILURE, EMPQP_VERIFY_NOT_RUN, EMPQP_VERIFY_OVERLAP, EMPQP_VERIFY_PASS,
    EMPQP_VERIFY_STRUCTURAL_ERROR, EMPQP_VERIFY_UNCOVERED_GAP, EMPQP_VERIFY_UNRESOLVED_COVERAGE,
};
