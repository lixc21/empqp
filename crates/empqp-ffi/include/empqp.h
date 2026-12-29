/*
 * empqp.h -- Stable C99 ABI for empQP (v1.0)
 *
 * Mathematical problem formulation:
 *
 *     min_z  0.5 * z^T H z + (c + F * theta)^T z
 *     s.t.   A * z <= b + S * theta
 *            A_eq * z == b_eq + S_eq * theta
 *            lb_th <= theta <= ub_th
 *            G_th * theta <= h_th
 *
 * Optional linear output map:
 *     y*(theta) = u_map_c * z*(theta) + u_map_d
 *
 * Conventions:
 * - All dense matrices are row-major IEEE-754 double arrays.
 * - Every function catches panics internally and returns an int32_t error code
 *   (EMPQP_OK == 0 on success, negative on error), except empqp_abi_version(),
 *   empqp_last_error(), empqp_solve_config_default(), and *_free().
 * - On any error, empqp_last_error() returns a thread-local NUL-terminated UTF-8
 *   diagnostic string valid until the next empqp_* call on the same thread.
 * - Freeing a NULL handle is always a safe no-op.
 * - Const evaluator and online-solver handles are thread-safe for concurrent queries.
 */

#ifndef EMPQP_H
#define EMPQP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* ABI Version & Error Codes                                                 */
/* ========================================================================= */

#define EMPQP_ABI_VERSION_1_0 ((uint32_t)0x00010000u)
#define EMPQP_ABI_VERSION     EMPQP_ABI_VERSION_1_0

#define EMPQP_OK                ((int32_t)0)
#define EMPQP_ERR_NULL          ((int32_t)-1)
#define EMPQP_ERR_INVALID_ARG   ((int32_t)-2)
#define EMPQP_ERR_SOLVE_FAILED  ((int32_t)-3)
#define EMPQP_ERR_IO            ((int32_t)-4)
#define EMPQP_ERR_PANIC         ((int32_t)-5)
#define EMPQP_ERR_UNSUPPORTED   ((int32_t)-6)
#define EMPQP_ERR_OUT_OF_MEMORY ((int32_t)-7)

/* ========================================================================= */
/* Enumerations & Constants                                                  */
/* ========================================================================= */

#define EMPQP_REGION_NONE ((uint32_t)0xFFFFFFFFu)

/* Sink modes (EmpqpSolveConfig.sink_mode) */
#define EMPQP_SINK_FULL       ((uint32_t)0u)
#define EMPQP_SINK_COUNT_ONLY ((uint32_t)1u)

/* Solution payload availability bitflags (empqp_solution_aux_flags) */
#define EMPQP_SOL_HAS_PRIMAL_LAWS ((uint32_t)(1u << 0))
#define EMPQP_SOL_HAS_DUALS       ((uint32_t)(1u << 1))
#define EMPQP_SOL_HAS_VALUE_FN    ((uint32_t)(1u << 2))
#define EMPQP_SOL_HAS_OUTPUT_MAP  ((uint32_t)(1u << 3))

/* Problem class (EmpqpSolveStats.problem_class) */
#define EMPQP_CLASS_STRICT_CONVEX_QP ((int32_t)0)
#define EMPQP_CLASS_PSD_QP           ((int32_t)1)
#define EMPQP_CLASS_LINEAR_PROGRAM   ((int32_t)2)
#define EMPQP_CLASS_NON_CONVEX       ((int32_t)3)
#define EMPQP_CLASS_INFEASIBLE       ((int32_t)4)
#define EMPQP_CLASS_EMPTY_DOMAIN     ((int32_t)5)
#define EMPQP_CLASS_UNBOUNDED        ((int32_t)6)

/* Offline solve terminal status (EmpqpSolveStats.solve_status) */
#define EMPQP_SOLVE_STATUS_SOLVED          ((int32_t)0)
#define EMPQP_SOLVE_STATUS_INFEASIBLE      ((int32_t)1)
#define EMPQP_SOLVE_STATUS_EMPTY_DOMAIN    ((int32_t)2)
#define EMPQP_SOLVE_STATUS_NON_CONVEX      ((int32_t)3)
#define EMPQP_SOLVE_STATUS_UNBOUNDED       ((int32_t)4)
#define EMPQP_SOLVE_STATUS_INVALID_INPUT   ((int32_t)5)
#define EMPQP_SOLVE_STATUS_TIME_LIMIT      ((int32_t)6)
#define EMPQP_SOLVE_STATUS_REGION_LIMIT    ((int32_t)7)
#define EMPQP_SOLVE_STATUS_MEMORY_LIMIT    ((int32_t)8)
#define EMPQP_SOLVE_STATUS_NUMERICAL_ERROR ((int32_t)9)

/* Verification verdict (EmpqpVerifyReport.status / EmpqpSolveStats.verify_status) */
#define EMPQP_VERIFY_NOT_RUN             ((int32_t)-1)
#define EMPQP_VERIFY_PASS                ((int32_t)0)
#define EMPQP_VERIFY_STRUCTURAL_ERROR    ((int32_t)1)
#define EMPQP_VERIFY_FAILED_KKT          ((int32_t)2)
#define EMPQP_VERIFY_OVERLAP             ((int32_t)3)
#define EMPQP_VERIFY_UNCOVERED_GAP       ((int32_t)4)
#define EMPQP_VERIFY_UNRESOLVED_COVERAGE ((int32_t)5)
#define EMPQP_VERIFY_HREP_MISMATCH       ((int32_t)6)
#define EMPQP_VERIFY_INTERIOR_FAILURE    ((int32_t)7)

/* Evaluator fallback policy */
#define EMPQP_FALLBACK_EXPLICIT_ONLY  ((int32_t)0)
#define EMPQP_FALLBACK_NEAREST_REGION ((int32_t)1)
#define EMPQP_FALLBACK_ONLINE         ((int32_t)2)

/* Evaluator numerical precision */
#define EMPQP_PRECISION_FAST_53          ((int32_t)0)
#define EMPQP_PRECISION_ADAPTIVE_EFT_106 ((int32_t)1)
#define EMPQP_PRECISION_EXACT_EFT_106    ((int32_t)2)

/* Evaluator per-query status */
#define EMPQP_EVAL_HIT_EXPLICIT        ((int32_t)0)
#define EMPQP_EVAL_HIT_NEAREST_REGION  ((int32_t)1)
#define EMPQP_EVAL_HIT_ONLINE_FALLBACK ((int32_t)2)
#define EMPQP_EVAL_OUT_OF_DOMAIN       ((int32_t)3)
#define EMPQP_EVAL_INFEASIBLE          ((int32_t)4)
#define EMPQP_EVAL_NUMERICAL_ERROR     ((int32_t)5)

/* Direct online solver status */
#define EMPQP_ONLINE_OPTIMAL         ((int32_t)0)
#define EMPQP_ONLINE_INFEASIBLE      ((int32_t)1)
#define EMPQP_ONLINE_UNBOUNDED       ((int32_t)2)
#define EMPQP_ONLINE_NON_CONVEX      ((int32_t)3)
#define EMPQP_ONLINE_NUMERICAL_ERROR ((int32_t)4)

/* Embedded C99 codegen index modes (EmpqpCodegenOptions.index_mode) */
#define EMPQP_CODEGEN_INDEX_BVH         ((uint32_t)0u)
#define EMPQP_CODEGEN_INDEX_TONDEL_OHDD ((uint32_t)1u)

/* Embedded C99 codegen scalar precision (EmpqpCodegenOptions.scalar_type) */
#define EMPQP_CODEGEN_SCALAR_F64 ((uint32_t)0u)
#define EMPQP_CODEGEN_SCALAR_F32 ((uint32_t)1u)

/* ========================================================================= */
/* Opaque Handle Types                                                       */
/* ========================================================================= */

typedef struct EmpqpProblem EmpqpProblem;
typedef struct EmpqpSolution EmpqpSolution;
typedef struct EmpqpEvaluator EmpqpEvaluator;
typedef struct EmpqpOnlineSolver EmpqpOnlineSolver;
typedef struct EmpqpCodegenOutput EmpqpCodegenOutput;

/* ========================================================================= */
/* POD Configuration & Telemetry Structures (Zero Implicit Padding)          */
/* ========================================================================= */

typedef struct EmpqpSolveConfig {
    double   radius;           /* 0.0 => default R_MIN (1e-7); otherwise >= 1e-7 */
    double   timeout_s;        /* 0.0 => unlimited; > 0.0 => wall-clock seconds */
    uint64_t max_mem_bytes;    /* 0 => unlimited */
    uint64_t max_regions;      /* 0 => unlimited */
    uint64_t decomp_budget;    /* 0 => auto; > 0 => per-leaf visited budget */
    uint32_t threads;          /* 0 => auto (clamped to [1, 64]); >= 1 => workers */
    uint32_t sink_mode;        /* EMPQP_SINK_FULL (0) or EMPQP_SINK_COUNT_ONLY (1) */
    uint32_t verify_flag;      /* 0 = off, 1 = run empqp-verify after full solve */
    uint32_t compute_duals;    /* 0 = off, 1 = materialize active dual affine laws */
    uint32_t compute_value_fn; /* 0 = off, 1 = materialize piecewise-quadratic V* */
    uint32_t reserved_flags;   /* reserved for future flags; must be 0 */
} EmpqpSolveConfig;

typedef struct EmpqpSolveStats {
    uint64_t n_regions;
    uint64_t n_halfspaces;
    uint64_t n_candidates_checked;
    uint64_t n_lp_calls;
    uint64_t n_qr_protected;
    uint64_t n_ray_rescues;
    uint64_t inward_probes;
    uint64_t zero_vol_expanded;
    double   max_kkt_residual;
    double   solve_time_secs;
    double   min_radius_norm;
    double   max_radius_norm;
    int32_t  solve_status;
    int32_t  problem_class;
    int32_t  verify_status;
    int32_t  verify_passed;
} EmpqpSolveStats;

typedef struct EmpqpVerifyReport {
    uint64_t structural_errors;
    uint64_t kkt_failures;
    uint64_t interior_failures;
    uint64_t hrep_mismatches;
    uint64_t overlap_errors;
    uint64_t true_gaps;
    uint64_t unresolved_gaps;
    double   max_kkt_err;
    double   elapsed_secs;
    int32_t  passed;
    int32_t  status;
} EmpqpVerifyReport;

typedef struct EmpqpCodegenOptions {
    double   tol_override;        /* -1.0 => default (1e-7 f64, 1e-5 f32); >= 0.0 => override */
    double   ohdd_eps_frag;       /* 0.0 => auto-calibrated */
    uint32_t index_mode;          /* EMPQP_CODEGEN_INDEX_BVH (0) or EMPQP_CODEGEN_INDEX_TONDEL_OHDD (1) */
    uint32_t scalar_type;         /* EMPQP_CODEGEN_SCALAR_F64 (0) or EMPQP_CODEGEN_SCALAR_F32 (1) */
    uint32_t emit_static_asserts; /* 0 = off, 1 = on (default 1) */
    uint32_t max_bvh_leaf_size;   /* 0 => default (8) */
    uint32_t ohdd_max_leaf;       /* 0 => default (4) */
    uint32_t ohdd_max_depth;      /* 0 => auto */
    uint32_t ohdd_max_nodes;      /* 0 => default (500000) */
    uint32_t ohdd_enable_dag;     /* 0 = off (default), 1 = on */
    uint32_t ohdd_max_dual;       /* 0 => strict zero-backtrack (default) */
    uint32_t reserved_flags;      /* reserved for future flags; must be 0 */
} EmpqpCodegenOptions;

typedef struct EmpqpCodegenWcet {
    uint64_t flash_bytes_total;
    uint64_t flash_bytes_bvh;
    uint64_t flash_bytes_ohdd;
    uint64_t flash_bytes_halfspaces;
    uint64_t flash_bytes_laws;
    uint64_t stack_bytes_est;
    uint64_t worst_case_halfspace_dots;
    uint64_t worst_case_flops;
    uint64_t n_regions;
    uint64_t n_bvh_nodes;
    uint64_t n_halfspaces;
    uint64_t n_out;
    uint32_t index_mode;
    uint32_t max_bvh_depth;
    uint32_t ohdd_max_depth;
    uint32_t ohdd_n_internal;
    uint32_t ohdd_n_leaves;
    uint32_t ohdd_n_planes;
    uint32_t ohdd_max_leaf_regions;
    uint32_t ohdd_max_leaf_halfspaces;
    uint32_t ohdd_max_dual_branches;
    uint32_t ohdd_dag_merges;
} EmpqpCodegenWcet;

/* ========================================================================= */
/* ABI Version & Diagnostics                                                 */
/* ========================================================================= */

uint32_t empqp_abi_version(void);
const char *empqp_last_error(void);
EmpqpSolveConfig empqp_solve_config_default(void);

/* ========================================================================= */
/* Problem Construction & I/O                                                */
/* ========================================================================= */

/*
 * Construct an EmpqpProblem from dense row-major double arrays.
 *
 * Required non-NULL pointers:
 *   - lb_th (len p), ub_th (len p), out_prob
 *   - a (len m_ineq * n) and b (len m_ineq) when m_ineq > 0
 *   - a_eq (len m_eq * n) and b_eq (len m_eq) when m_eq > 0
 *   - g_th (len m_th * p) and h_th (len m_th) when m_th > 0
 *   - u_map_c (len ny * n) when ny > 0
 *
 * Optional pointers (NULL treated as all zeros):
 *   - h (len n * n; NULL defines a pure mpLP)
 *   - c (len n), f (len n * p), s (len m_ineq * p), s_eq (len m_eq * p), u_map_d (len ny)
 */
int32_t empqp_problem_new_dense_f64(
    size_t n,
    size_t m_ineq,
    size_t p,
    const double *h,
    const double *c,
    const double *f,
    const double *a,
    const double *b,
    const double *s,
    size_t m_eq,
    const double *a_eq,
    const double *b_eq,
    const double *s_eq,
    const double *lb_th,
    const double *ub_th,
    size_t m_th,
    const double *g_th,
    const double *h_th,
    size_t ny,
    const double *u_map_c,
    const double *u_map_d,
    EmpqpProblem **out_prob
);

int32_t empqp_problem_load_file(
    const char *path_utf8,
    EmpqpProblem **out_prob
);

int32_t empqp_problem_dims(
    const EmpqpProblem *prob,
    size_t *n_out,
    size_t *m_out,
    size_t *p_out,
    size_t *m_eq_out,
    size_t *m_th_out,
    size_t *ny_out
);

int32_t empqp_problem_set_output_map(
    EmpqpProblem *prob,
    size_t ny,
    const double *u_map_c,
    const double *u_map_d
);

void empqp_problem_free(EmpqpProblem *prob);

/* ========================================================================= */
/* Offline Explicit Solver, Solution I/O & Verifier                          */
/* ========================================================================= */

int32_t empqp_solve_offline(
    const EmpqpProblem *prob,
    const EmpqpSolveConfig *config,
    EmpqpSolveStats *stats_out,
    EmpqpSolution **sol_out
);

int32_t empqp_solution_save_file(
    const EmpqpSolution *sol,
    const char *path_utf8
);

int32_t empqp_solution_load_file(
    const char *path_utf8,
    EmpqpSolution **out_sol
);

int32_t empqp_solution_num_regions(
    const EmpqpSolution *sol,
    uint64_t *out_n_regions
);

int32_t empqp_solution_dims(
    const EmpqpSolution *sol,
    size_t *n_out,
    size_t *m_out,
    size_t *p_out,
    size_t *ny_out,
    uint64_t *n_halfspaces_out
);

int32_t empqp_solution_get_region_law_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    double *fz_out_opt,
    double *gz_out_opt
);

int32_t empqp_solution_aux_flags(
    const EmpqpSolution *sol,
    uint32_t *flags_out
);

int32_t empqp_solution_get_region_output_law_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    double *fy_out_opt,
    double *gy_out_opt
);

int32_t empqp_solution_get_region_duals_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    size_t *n_duals_out,
    uint32_t *indices_out_opt,
    double *f_lam_out_opt,
    double *g_lam_out_opt
);

int32_t empqp_solution_get_region_value_fn_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    double *q_out_opt,
    double *c_out_opt,
    double *d_out_opt
);

void empqp_solution_free(EmpqpSolution *sol);

int32_t empqp_verify_solution(
    const EmpqpProblem *prob,
    const EmpqpSolution *sol,
    uint32_t threads,
    EmpqpVerifyReport *report_out
);

/* ========================================================================= */
/* Online Explicit Evaluator (Single + Zero-Copy Batch + F_z Jacobian)       */
/* ========================================================================= */

int32_t empqp_evaluator_new(
    const EmpqpSolution *sol,
    const EmpqpProblem *prob_opt,
    int32_t fallback_policy,
    int32_t precision,
    EmpqpEvaluator **out_eval
);

int32_t empqp_evaluator_dims(
    const EmpqpEvaluator *eval,
    size_t *n_out,
    size_t *p_out
);

int32_t empqp_evaluator_eval_single_f64(
    const EmpqpEvaluator *eval,
    const double *theta,
    double *z_out,
    uint32_t *region_id_out,
    int32_t *status_out
);

/*
 * Evaluate n_batch row-major parameter vectors thetas_row_major [n_batch * p].
 *
 * Writes:
 *   - z_out [n_batch * n] row-major (required when n_batch > 0)
 *   - region_ids_out_opt [n_batch] (optional, may be NULL)
 *   - status_out_opt [n_batch] (optional, may be NULL)
 *   - fz_jacobian_out_opt [n_batch * n * p] row-major exact F_z = d(z*)/dtheta
 *     per query (optional, may be NULL)
 */
int32_t empqp_evaluator_eval_batch_f64(
    const EmpqpEvaluator *eval,
    const double *thetas_row_major,
    size_t n_batch,
    uint32_t threads,
    double *z_out,
    uint32_t *region_ids_out_opt,
    int32_t *status_out_opt,
    double *fz_jacobian_out_opt
);

void empqp_evaluator_free(EmpqpEvaluator *eval);

/* ========================================================================= */
/* Direct Fixed-Parameter Online QP / LP Solver                              */
/* ========================================================================= */

int32_t empqp_online_solver_new(
    const EmpqpProblem *prob,
    EmpqpOnlineSolver **out_solver
);

int32_t empqp_online_solver_dims(
    const EmpqpOnlineSolver *solver,
    size_t *n_out,
    size_t *p_out
);

int32_t empqp_online_solver_solve_f64(
    const EmpqpOnlineSolver *solver,
    const double *theta,
    double *z_out,
    double *obj_out,
    int32_t *status_out
);

void empqp_online_solver_free(EmpqpOnlineSolver *solver);

/* ========================================================================= */
/* Freestanding Zero-Heap Embedded C99 Code Generation                       */
/* ========================================================================= */

EmpqpCodegenOptions empqp_codegen_options_default(void);

/*
 * Generate self-contained ISO C99 (.h / .c) controller source and static WCET report.
 *
 * - prefix_utf8_opt: optional C identifier prefix (NULL => "empqp_ctrl").
 * - opts_opt: optional EmpqpCodegenOptions (NULL => empqp_codegen_options_default()).
 * - u_indices_opt / n_u_indices: optional primal output projection indices.
 *   Pass u_indices_opt == NULL and n_u_indices == 0 to emit all n primal outputs.
 * - On success, writes an owned handle to *out_codegen; release with empqp_codegen_output_free().
 */
int32_t empqp_solution_codegen_c99(
    const EmpqpSolution *sol,
    const char *prefix_utf8_opt,
    const EmpqpCodegenOptions *opts_opt,
    const size_t *u_indices_opt,
    size_t n_u_indices,
    EmpqpCodegenOutput **out_codegen
);

/* Borrow NUL-terminated UTF-8 header source valid until empqp_codegen_output_free(out). */
int32_t empqp_codegen_output_header(
    const EmpqpCodegenOutput *out,
    const char **ptr_out,
    size_t *len_out_opt
);

/* Borrow NUL-terminated UTF-8 C99 source valid until empqp_codegen_output_free(out). */
int32_t empqp_codegen_output_source(
    const EmpqpCodegenOutput *out,
    const char **ptr_out,
    size_t *len_out_opt
);

/* Copy static Flash/Stack/WCET report from generated codegen output. */
int32_t empqp_codegen_output_wcet(
    const EmpqpCodegenOutput *out,
    EmpqpCodegenWcet *wcet_out
);

/* Write <out_dir_utf8>/<prefix>.h and <out_dir_utf8>/<prefix>.c to disk. */
int32_t empqp_codegen_output_write_files(
    const EmpqpCodegenOutput *out,
    const char *out_dir_utf8
);

void empqp_codegen_output_free(EmpqpCodegenOutput *out);

#ifdef __cplusplus
}
#endif

#endif /* EMPQP_H */
