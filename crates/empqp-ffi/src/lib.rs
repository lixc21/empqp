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
//! - [`error`]: ABI version, status codes, thread-local error messages, and pointer validation.
//! - [`types`]: Opaque handles and zero-padding `#[repr(C)]` configuration/telemetry structures.
//! - [`problem`]: Dense `f64` problem construction, `.mpqpbin` loading, and output-map attachment.
//! - [`solve`]: Offline explicit/count-only solving, `EMPQPSOL 1.0` I/O, and independent verification.
//! - [`eval`]: Single/parallel-batch explicit evaluation with exact `F_z` Jacobian export and
//!   direct fixed-parameter [`empqp_online::OnlineSolver`] evaluation.

#![deny(unsafe_op_in_unsafe_fn)]
// C99 ABI pointer, lifetime, and concurrency safety contracts are documented in `include/empqp.h`.
#![allow(clippy::missing_safety_doc)]

pub mod codegen;
pub mod error;
pub mod eval;
pub mod problem;
pub mod solve;
pub mod types;

#[cfg(test)]
mod tests;

pub use codegen::{
    empqp_codegen_options_default, empqp_codegen_output_free, empqp_codegen_output_header,
    empqp_codegen_output_source, empqp_codegen_output_wcet, empqp_codegen_output_write_files,
    empqp_solution_codegen_c99, EmpqpCodegenOptions, EmpqpCodegenOutput, EmpqpCodegenWcet,
    EMPQP_CODEGEN_INDEX_BVH, EMPQP_CODEGEN_INDEX_TONDEL_OHDD, EMPQP_CODEGEN_SCALAR_F32,
    EMPQP_CODEGEN_SCALAR_F64,
};

pub use error::{
    empqp_abi_version, empqp_last_error, EMPQP_ABI_VERSION, EMPQP_ERR_INVALID_ARG, EMPQP_ERR_IO,
    EMPQP_ERR_NULL, EMPQP_ERR_OUT_OF_MEMORY, EMPQP_ERR_PANIC, EMPQP_ERR_SOLVE_FAILED,
    EMPQP_ERR_UNSUPPORTED, EMPQP_OK,
};
pub use eval::{
    empqp_evaluator_dims, empqp_evaluator_eval_batch_f64, empqp_evaluator_eval_single_f64,
    empqp_evaluator_free, empqp_evaluator_new, empqp_online_solver_dims, empqp_online_solver_free,
    empqp_online_solver_new, empqp_online_solver_solve_f64,
};
pub use problem::{
    empqp_problem_dims, empqp_problem_free, empqp_problem_load_file, empqp_problem_new_dense_f64,
    empqp_problem_set_output_map,
};
pub use solve::{
    empqp_solution_aux_flags, empqp_solution_dims, empqp_solution_free,
    empqp_solution_get_region_duals_f64, empqp_solution_get_region_law_f64,
    empqp_solution_get_region_output_law_f64, empqp_solution_get_region_value_fn_f64,
    empqp_solution_load_file, empqp_solution_num_regions, empqp_solution_save_file,
    empqp_solve_config_default, empqp_solve_offline, empqp_verify_solution,
};
pub use types::{
    EmpqpEvaluator, EmpqpOnlineSolver, EmpqpProblem, EmpqpSolution, EmpqpSolveConfig,
    EmpqpSolveStats, EmpqpVerifyReport, EMPQP_CLASS_EMPTY_DOMAIN, EMPQP_CLASS_INFEASIBLE,
    EMPQP_CLASS_LINEAR_PROGRAM, EMPQP_CLASS_NON_CONVEX, EMPQP_CLASS_PSD_QP,
    EMPQP_CLASS_STRICT_CONVEX_QP, EMPQP_CLASS_UNBOUNDED, EMPQP_EVAL_HIT_EXPLICIT,
    EMPQP_EVAL_HIT_NEAREST_REGION, EMPQP_EVAL_HIT_ONLINE_FALLBACK, EMPQP_EVAL_INFEASIBLE,
    EMPQP_EVAL_NUMERICAL_ERROR, EMPQP_EVAL_OUT_OF_DOMAIN, EMPQP_FALLBACK_EXPLICIT_ONLY,
    EMPQP_FALLBACK_NEAREST_REGION, EMPQP_FALLBACK_ONLINE, EMPQP_ONLINE_INFEASIBLE,
    EMPQP_ONLINE_NON_CONVEX, EMPQP_ONLINE_NUMERICAL_ERROR, EMPQP_ONLINE_OPTIMAL,
    EMPQP_ONLINE_UNBOUNDED, EMPQP_PRECISION_ADAPTIVE_EFT_106, EMPQP_PRECISION_EXACT_EFT_106,
    EMPQP_PRECISION_FAST_53, EMPQP_REGION_NONE, EMPQP_SINK_COUNT_ONLY, EMPQP_SINK_FULL,
    EMPQP_SOLVE_STATUS_EMPTY_DOMAIN, EMPQP_SOLVE_STATUS_INFEASIBLE,
    EMPQP_SOLVE_STATUS_INVALID_INPUT, EMPQP_SOLVE_STATUS_MEMORY_LIMIT,
    EMPQP_SOLVE_STATUS_NON_CONVEX, EMPQP_SOLVE_STATUS_NUMERICAL_ERROR,
    EMPQP_SOLVE_STATUS_REGION_LIMIT, EMPQP_SOLVE_STATUS_SOLVED, EMPQP_SOLVE_STATUS_TIME_LIMIT,
    EMPQP_SOLVE_STATUS_UNBOUNDED, EMPQP_SOL_HAS_DUALS, EMPQP_SOL_HAS_OUTPUT_MAP,
    EMPQP_SOL_HAS_PRIMAL_LAWS, EMPQP_SOL_HAS_VALUE_FN, EMPQP_VERIFY_FAILED_KKT,
    EMPQP_VERIFY_HREP_MISMATCH, EMPQP_VERIFY_INTERIOR_FAILURE, EMPQP_VERIFY_NOT_RUN,
    EMPQP_VERIFY_OVERLAP, EMPQP_VERIFY_PASS, EMPQP_VERIFY_STRUCTURAL_ERROR,
    EMPQP_VERIFY_UNCOVERED_GAP, EMPQP_VERIFY_UNRESOLVED_COVERAGE,
};
