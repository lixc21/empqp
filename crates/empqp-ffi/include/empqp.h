/*
 * empqp.h -- Stable C99 ABI for empQP (v1.1, 100% binary compatible with v1.0)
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
 *   empqp_last_error(), *_default(), and *_free().
 * - On any error, empqp_last_error() returns a thread-local NUL-terminated UTF-8
 *   diagnostic string valid until the next empqp_* call on the same thread.
 * - Freeing a NULL handle is always a safe no-op.
 * - Const evaluator, online-solver, cert-tree, and hybrid-evaluator handles are
 *   thread-safe for concurrent read-only queries.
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

/* C ABI version (v1.1 = 0x00010001) versions independently of package release version (e.g. 1.0.1). */
#define EMPQP_ABI_VERSION_1_0 ((uint32_t)0x00010000u)
#define EMPQP_ABI_VERSION_1_1 ((uint32_t)0x00010001u)
#define EMPQP_ABI_VERSION     EMPQP_ABI_VERSION_1_1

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

/* Sink modes (EmpqpSolveConfig.sink_mode / EmpqpSolveConfigEx.sink_mode)
 * - EMPQP_SINK_BOUNDARY (2) and EMPQP_SINK_LIPSCHITZ (3) are supported by EmpqpSolveConfigEx /
 *   empqp_solve_offline_ex only; v1.0 empqp_solve_offline accepts only FULL (0) and COUNT_ONLY (1).
 * - Note for EMPQP_SINK_LIPSCHITZ: evaluates over regions with normalized Chebyshev radius
 *   >= min_norm_radius; reported Lipschitz norms are exact for continuous piecewise-affine
 *   solutions (strictly convex mpQP); for discontinuous mpLP / PSD-QP solutions they represent
 *   the maximum Jacobian norm across visited critical regions (not global jump discontinuities).
 */
#define EMPQP_SINK_FULL       ((uint32_t)0u)
#define EMPQP_SINK_COUNT_ONLY ((uint32_t)1u)
#define EMPQP_SINK_BOUNDARY   ((uint32_t)2u)
#define EMPQP_SINK_LIPSCHITZ  ((uint32_t)3u)

/* Per-region provenance & degeneracy bitflags (empqp_solution_get_region_flags) */
#define EMPQP_REGION_FLAG_QR_PROTECTED       ((uint32_t)(1u << 0))
#define EMPQP_REGION_FLAG_DEGENERATE_PRIMAL  ((uint32_t)(1u << 1))
#define EMPQP_REGION_FLAG_DEGENERATE_DUAL    ((uint32_t)(1u << 2))
#define EMPQP_REGION_FLAG_RADIUS_LOWER_BOUND ((uint32_t)(1u << 3))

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

/* Evaluator fallback policy
 * - EMPQP_FALLBACK_ONLINE: caps explicit-hit halfspace slack at 1e-12 so points inside
 *   skipped sub-radius thin regions escalate to OnlineSolver for exact optimality.
 * - EMPQP_FALLBACK_NEAREST_REGION: snaps only within a built-in normalized halfspace
 *   violation cap (~1e-3). When prob_opt == NULL, points farther than ~1e-3 from all regions
 *   return EMPQP_EVAL_OUT_OF_DOMAIN. When prob_opt != NULL, the snapped law is primal-feasibility
 *   checked and misses beyond ~1e-3 (or failing primal feasibility) cascade to OnlineSolver
 *   (EMPQP_EVAL_HIT_ONLINE_FALLBACK or EMPQP_EVAL_INFEASIBLE). Points outside [lb_th, ub_th] or
 *   G_th always return EMPQP_EVAL_OUT_OF_DOMAIN before any fallback is attempted.
 */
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

/* Evaluator index profile (empqp_evaluator_new_ex) */
#define EMPQP_INDEX_PARETO_SLIM ((int32_t)0)
#define EMPQP_INDEX_MAX_SPEED   ((int32_t)1)
#define EMPQP_INDEX_TONDEL_OHDD ((int32_t)2)
#define EMPQP_INDEX_ULTRA_SLIM  ((int32_t)3)

/* HybridEvaluator Top-K region ranking policy (empqp_hybrid_new) */
#define EMPQP_TOPK_CROSS_EXACT   ((int32_t)0)
#define EMPQP_TOPK_CROSS_ZERO_LP ((int32_t)1)
#define EMPQP_TOPK_EXACT_CHEB    ((int32_t)2)
#define EMPQP_TOPK_STORED_RADIUS ((int32_t)3)

/* HybridEvaluator per-query execution path (mirrors empqp_online::HybridPath) */
#define EMPQP_HYBRID_EXPLICIT_HIT    ((int32_t)0)
#define EMPQP_HYBRID_WARM_START      ((int32_t)1)
#define EMPQP_HYBRID_COLD_FALLBACK   ((int32_t)2)
#define EMPQP_HYBRID_OUT_OF_DOMAIN   ((int32_t)3)
#define EMPQP_HYBRID_INFEASIBLE      ((int32_t)4)
#define EMPQP_HYBRID_NUMERICAL_ERROR ((int32_t)5)

/* Fair-audit verdict (EmpqpFairAuditReport.strict_status / relaxed_status) */
#define EMPQP_AUDIT_PASS    ((int32_t)0)
#define EMPQP_AUDIT_FAIL    ((int32_t)1)
#define EMPQP_AUDIT_UNKNOWN ((int32_t)2)

/* Embedded C99 codegen index modes (EmpqpCodegenOptions.index_mode / OptionsEx) */
#define EMPQP_CODEGEN_INDEX_BVH         ((uint32_t)0u)
#define EMPQP_CODEGEN_INDEX_TONDEL_OHDD ((uint32_t)1u)
#define EMPQP_CODEGEN_INDEX_FAST_BST    ((uint32_t)2u)

/* Embedded C99 codegen scalar precision (EmpqpCodegenOptions.scalar_type) */
#define EMPQP_CODEGEN_SCALAR_F64 ((uint32_t)0u)
#define EMPQP_CODEGEN_SCALAR_F32 ((uint32_t)1u)

/* Embedded C99 codegen boundary policy (EmpqpCodegenOptionsEx.boundary_policy)
 * - EMPQP_CODEGEN_INDEX_FAST_BST (2) rejects EMPQP_CODEGEN_BOUNDARY_STRICT (1).
 * - EMPQP_CODEGEN_BOUNDARY_CLAMP_DOMAIN (3) clamps to the axis-aligned box [lb_th, ub_th]
 *   (does NOT project onto arbitrary polyhedral G_th * theta <= h_th constraints).
 */
#define EMPQP_CODEGEN_BOUNDARY_AUTO         ((uint32_t)0u)
#define EMPQP_CODEGEN_BOUNDARY_STRICT       ((uint32_t)1u)
#define EMPQP_CODEGEN_BOUNDARY_EXTRAPOLATE  ((uint32_t)2u)
#define EMPQP_CODEGEN_BOUNDARY_CLAMP_DOMAIN ((uint32_t)3u)

/* Embedded C99 codegen Flash table storage scalar (EmpqpCodegenOptionsEx.storage_scalar) */
#define EMPQP_CODEGEN_STORAGE_SAME ((uint32_t)0u)
#define EMPQP_CODEGEN_STORAGE_F64  ((uint32_t)1u)
#define EMPQP_CODEGEN_STORAGE_F32  ((uint32_t)2u)

/* ========================================================================= */
/* Opaque Handle Types                                                       */
/* ========================================================================= */

typedef struct EmpqpProblem EmpqpProblem;
typedef struct EmpqpSolution EmpqpSolution;
typedef struct EmpqpEvaluator EmpqpEvaluator;
typedef struct EmpqpOnlineSolver EmpqpOnlineSolver;
typedef struct EmpqpCodegenOutput EmpqpCodegenOutput;
typedef struct EmpqpCertTree EmpqpCertTree;
typedef struct EmpqpHybridEvaluator EmpqpHybridEvaluator;

/* ========================================================================= */
/* POD Configuration & Telemetry Structures (Zero Implicit Padding)          */
/* ========================================================================= */

typedef struct EmpqpSolveConfig {
    double   radius;           /* 0.0 => default R_MIN (1e-7); otherwise >= 1e-10 */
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
    uint32_t index_mode;          /* 0=BVH (default), 1=TONDEL_OHDD, 2=FAST_BST */
    uint32_t scalar_type;         /* EMPQP_CODEGEN_SCALAR_F64 (0) or EMPQP_CODEGEN_SCALAR_F32 (1) */
    uint32_t emit_static_asserts; /* 0 = off, 1 = on (default 1) */
    uint32_t max_bvh_leaf_size;   /* 0 => default (8) */
    uint32_t ohdd_max_leaf;       /* 0 => default (4) */
    uint32_t ohdd_max_depth;      /* 0 => auto */
    uint32_t ohdd_max_nodes;      /* 0 => default (500000) */
    uint32_t ohdd_enable_dag;     /* 0 = path-cut clipping + bottom-up DAG (default), 1 = top-down Zobrist subset DAG */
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
/* ABI v1.1 Extended POD Structures (Zero Implicit Padding)                  */
/* ========================================================================= */

/* 72 bytes, 8-byte aligned */
typedef struct EmpqpSolveConfigEx {
    double   radius;              /* 0.0 => default R_MIN (1e-7); otherwise >= 1e-10 */
    double   timeout_s;           /* 0.0 => unlimited; > 0.0 => wall-clock seconds */
    uint64_t max_mem_bytes;       /* 0 => unlimited */
    uint64_t max_regions;         /* 0 => unlimited */
    uint64_t decomp_budget;       /* 0 => auto; > 0 => per-leaf visited budget */
    uint32_t threads;             /* 0 => auto (clamped to [1, 64]); >= 1 => workers */
    uint32_t sink_mode;           /* 0=FULL, 1=COUNT_ONLY, 2=BOUNDARY, 3=LIPSCHITZ */
    uint32_t verify_flag;         /* 0 = off, 1 = run empqp-verify after full solve */
    uint32_t compute_primal_laws; /* 0 = off, 1 = on (default 1) */
    uint32_t compute_duals;       /* 0 = off, 1 = materialize active dual affine laws */
    uint32_t compute_value_fn;    /* 0 = off, 1 = materialize piecewise-quadratic V* */
    uint32_t strict_radius_cut;   /* 0 = keep-biased default, 1 = strict fail-closed */
    uint32_t reserved_flags;      /* reserved for future flags; must be 0 */
} EmpqpSolveConfigEx;

/* 448 bytes, 8-byte aligned */
typedef struct EmpqpSolveStatsEx {
    uint64_t n_regions;
    uint64_t n_halfspaces;
    uint64_t n_candidates_checked;
    uint64_t n_lp_calls;
    uint64_t n_qr_protected;
    uint64_t n_ray_rescues;
    uint64_t inward_probes;
    uint64_t zero_vol_expanded;
    uint64_t n_thin_traversed;
    uint64_t n_eft_ir_calls;
    uint64_t n_ambiguous_radius_kept;
    uint64_t n_ambiguous_radius_thin;
    uint64_t lipschitz_worst_region_idx; /* UINT64_MAX if none */
    uint64_t sink_bytes;
    double   max_kkt_residual;
    double   solve_time_secs;
    double   min_radius_norm;
    double   max_radius_norm;
    double   lipschitz_max_spectral_norm;
    double   lipschitz_max_frobenius_norm;
    double   lipschitz_max_l1_norm;
    double   lipschitz_max_linf_norm;
    int32_t  solve_status;
    int32_t  problem_class;
    int32_t  verify_status;
    int32_t  verify_passed;
    char     status_reason[256]; /* NUL-terminated UTF-8 */
} EmpqpSolveStatsEx;

/* 88 bytes on 64-bit platforms (56 bytes on 32-bit), 8-byte aligned */
typedef struct EmpqpRegionCallbackView {
    uint64_t        region_idx;
    double          cheb_radius_norm;
    size_t          n_facets;
    size_t          n_active;
    const uint32_t *active_set;       /* len n_active (NULL when 0) */
    const double   *a_orig;           /* row-major [n_facets * p] (NULL when 0) */
    const double   *b_orig;           /* len n_facets (NULL when 0) */
    const double   *cheb_center_orig; /* len p */
    const double   *f_z;              /* row-major [n * p] (NULL when compute_primal_laws==0) */
    const double   *g_z;              /* len n (NULL when compute_primal_laws==0) */
    uint32_t        flags;            /* EMPQP_REGION_FLAG_* bitmask */
    uint32_t        _pad;             /* explicit padding; always 0 */
} EmpqpRegionCallbackView;

/* Return 0 to continue, > 0 to stop early cleanly (EMPQP_OK), < 0 to abort with error. */
typedef int32_t (*EmpqpRegionCallback)(const EmpqpRegionCallbackView *view, void *user_data);

/* 120 bytes, 8-byte aligned */
typedef struct EmpqpFairAuditReport {
    uint64_t n_emp_ge_1e7;
    uint64_t n_emp_gt_1e6;
    uint64_t n_certified_witnesses;
    uint64_t n_evaluated;
    uint64_t n_unresolved;
    uint64_t n_ext;
    uint64_t missed_uncovered;
    uint64_t missed_infeasible;
    uint64_t missed_suboptimal;
    uint64_t missed_total;
    uint64_t missed_upper_bound;
    uint64_t n_distinct_laws_gt_1e6;
    double   runtime_secs;
    int32_t  strict_status;      /* EMPQP_AUDIT_PASS / FAIL / UNKNOWN */
    int32_t  relaxed_status;     /* EMPQP_AUDIT_PASS / FAIL / UNKNOWN */
    int32_t  has_tier_b;         /* 0 or 1 */
    int32_t  is_strictly_convex; /* 0 or 1 */
} EmpqpFairAuditReport;

/* 112 bytes, 8-byte aligned (1:1 mirror of empqp_online::IndexMemoryReport)
 * Note: in EMPQP_INDEX_MAX_SPEED mode, exact_cold_hrep_bytes is a sub-component already
 * included inside cold_hrep_i8_bytes; do not double-count them (total_bytes is the true sum).
 */
typedef struct EmpqpEvaluatorMemoryReport {
    uint64_t super_tree_bytes;
    uint64_t hot_hrep_bytes;
    uint64_t hot_law_bytes;
    uint64_t cold_hrep_i8_bytes;
    uint64_t exact_cold_hrep_bytes;
    uint64_t full_hrep_bytes;
    uint64_t rank1_forest_bytes;
    uint64_t bvh_bytes;
    uint64_t ohdd_bytes;
    uint64_t active_sets_bytes;
    uint64_t qp_core_bytes;
    uint64_t exact_hrep_fallback_bytes;
    uint64_t total_bytes;
    double   bytes_per_region;
} EmpqpEvaluatorMemoryReport;

/* 120 bytes, 8-byte aligned (1:1 mirror of empqp_online::StaticWcetBounds) */
typedef struct EmpqpEvaluatorWcetBounds {
    uint64_t n_regions;
    uint64_t p;
    uint64_t n;
    uint64_t m;
    uint64_t super_tree_max_depth;
    uint64_t bvh_max_depth;
    uint64_t bvh_leaf_size;
    uint64_t ohdd_max_depth;
    uint64_t ohdd_max_leaf_size;
    uint64_t ohdd_worst_case_dot_flops;
    uint64_t max_active_set_size;
    uint64_t hot_regions;
    uint64_t l3_hot_regions;
    uint64_t cold_regions;
    int32_t  index_mode; /* EMPQP_INDEX_* */
    int32_t  _pad;       /* explicit padding; always 0 */
} EmpqpEvaluatorWcetBounds;

/* 48 bytes, 8-byte aligned (mirrors empqp_online::HybridTreeConfig) */
typedef struct EmpqpCertTreeConfig {
    uint64_t max_leaves;               /* 0 => default 32768 */
    uint64_t max_memory_bytes;         /* 0 => default 48 MiB */
    uint64_t max_cert_states_per_leaf; /* 0 => default 2048 */
    uint32_t target_max_iters;         /* default 6 */
    uint32_t max_depth;                /* default 16 */
    uint32_t allow_oblique_splits;     /* 0 = axis-only, 1 = allow oblique (default 1) */
    uint32_t n_threads;                /* 0 = auto, clamped to [1, 64] */
    uint32_t reserved_flags;           /* must be 0 */
    uint32_t _pad;                     /* must be 0 */
} EmpqpCertTreeConfig;

/* 72 bytes, 8-byte aligned (mirrors empqp_online::HybridTreeBuildReport) */
typedef struct EmpqpCertTreeReport {
    uint64_t certified_leaves;
    uint64_t total_leaves;
    uint64_t unique_factors;
    uint64_t certified_max_flops;
    uint64_t tree_traversal_flops;
    uint64_t memory_bytes;
    double   build_secs;
    uint32_t max_depth;
    uint32_t certified_max_iters;
    uint32_t certified_max_k;
    int32_t  all_certified; /* 0 or 1 */
} EmpqpCertTreeReport;

/* 48 bytes, 8-byte aligned (mirrors empqp_online::DaqpQueryStats + ok) */
typedef struct EmpqpCertQueryStats {
    uint64_t actual_flops;
    double   kkt_res;
    uint32_t iters;
    uint32_t adds;
    uint32_t drops;
    uint32_t exchanges;
    uint32_t leaf_id;
    int32_t  used_fallback;  /* 0 or 1 */
    int32_t  certified_leaf; /* 0 or 1 */
    int32_t  ok;             /* 0 or 1 */
} EmpqpCertQueryStats;

/* 64 bytes, 8-byte aligned (mirrors empqp_online::BatchEvalSummary) */
typedef struct EmpqpCertBatchSummary {
    uint64_t n_queries;
    uint64_t n_ok;
    uint64_t n_fallbacks;
    uint64_t n_certified_leaf_hits;
    uint64_t max_actual_flops;
    uint64_t budget_violations;
    double   max_kkt_res;
    uint32_t max_iters;
    uint32_t _pad;
} EmpqpCertBatchSummary;

/* 40 bytes, 8-byte aligned (mirrors empqp_online::HybridMemoryReport) */
typedef struct EmpqpHybridMemoryReport {
    uint64_t top_k_regions;
    uint64_t explicit_solution_bytes;
    uint64_t bsp_index_bytes;
    uint64_t nn_hint_bytes;
    uint64_t total_table_bytes;
} EmpqpHybridMemoryReport;

/* 88 bytes, 8-byte aligned
 * Notes:
 * - C99 codegen exports primal decision variables z* (or u_indices subset), not output_map y*.
 * - EMPQP_CODEGEN_INDEX_FAST_BST (2) rejects EMPQP_CODEGEN_BOUNDARY_STRICT (1).
 * - EMPQP_CODEGEN_BOUNDARY_CLAMP_DOMAIN (3) clamps to [lb_th, ub_th] box only (no polyhedral G_th projection).
 * - single_header = 1 emits standalone <prefix>.h plus a 5-line <prefix>.c wrapper.
 */
typedef struct EmpqpCodegenOptionsEx {
    double   tol_override;         /* -1.0 => default (1e-7 f64, 1e-5 f32); >= 0.0 => override */
    double   ohdd_eps_frag;        /* 0.0 => auto-calibrated */
    double   law_dedup_tol;        /* -1.0 => default 1e-9; >= 0.0 => override */
    uint32_t index_mode;           /* 0=BVH, 1=TONDEL_OHDD, 2=FAST_BST (default 2) */
    uint32_t scalar_type;          /* 0=F64 (default), 1=F32 */
    uint32_t storage_scalar;       /* 0=SAME (default), 1=F64, 2=F32 */
    uint32_t boundary_policy;      /* 0=AUTO (default), 1=STRICT (non-FastBst), 2=EXTRAPOLATE, 3=CLAMP_DOMAIN (box) */
    uint32_t emit_static_asserts;  /* 0 = off, 1 = on (default 1) */
    uint32_t single_header;        /* 0 = off (default), 1 = standalone <prefix>.h + 5-line <prefix>.c wrapper */
    uint32_t clip_prune_saturated; /* 0 = off (default), 1 = verified FastBST saturation pruning */
    int32_t  inline_node_limit;    /* -1 => default 128, 0 => force table loop, > 0 => cap */
    uint32_t fast_bst_max_nodes;   /* 0 => default 500000 */
    uint32_t max_bvh_leaf_size;    /* 0 => default 8 */
    uint32_t ohdd_max_leaf;        /* 0 => default 4 */
    uint32_t ohdd_max_depth;       /* 0 => auto */
    uint32_t ohdd_max_nodes;       /* 0 => default 500000 */
    uint32_t ohdd_enable_dag;      /* 0 = path-cut clipping + bottom-up DAG (default), 1 = top-down Zobrist subset DAG */
    uint32_t ohdd_max_dual;        /* 0 => strict zero-backtrack (default) */
    uint32_t reserved_flags;       /* must be 0 */
} EmpqpCodegenOptionsEx;

/* 160 bytes, 8-byte aligned */
typedef struct EmpqpCodegenWcetEx {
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
    uint64_t fast_bst_n_unique_laws;
    uint64_t fast_bst_pruned_saturated;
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
    uint32_t fast_bst_is_inlined; /* 0 or 1 */
    uint32_t _pad;                /* always 0 */
} EmpqpCodegenWcetEx;

/* ========================================================================= */
/* ABI Version & Diagnostics                                                 */
/* ========================================================================= */

uint32_t empqp_abi_version(void);
const char *empqp_last_error(void);
EmpqpSolveConfig empqp_solve_config_default(void);
EmpqpSolveConfigEx empqp_solve_config_ex_default(void);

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
 *   - h (len n * n; NULL defines a pure mpLP; non-symmetric H is symmetrized as 0.5 * (H + H^T))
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

/* Save problem to .mpqpbin v1 file (does NOT persist optional output_map). */
/*
 * Save a problem to disk in `.mpqpbin` v1 format (with IEEE CRC32).
 * Note: `.mpqpbin` v1 stores the mathematical problem only (H, c, F, A, b, S,
 * equalities, box/polyhedral domain); optional `output_map` (C_out, d_out) is
 * not part of `.mpqpbin` v1 (re-apply after load, or save a `.empqpsol`).
 */
int32_t empqp_problem_save_file(
    const EmpqpProblem *prob,
    const char *path_utf8
);

/*
 * Query problem dimensions (each output pointer is optional; NULL skips it).
 * Note: *m_out receives total constraints m = m_ineq + m_eq (inequality + equality),
 * while *m_eq_out receives the equality constraint count m_eq.
 */
int32_t empqp_problem_dims(
    const EmpqpProblem *prob,
    size_t *n_out,
    size_t *m_out,
    size_t *p_out,
    size_t *m_eq_out,
    size_t *m_th_out,
    size_t *ny_out
);

/* Attach or clear linear output projection y*(theta) = u_map_c * z*(theta) + u_map_d.
 * Pass ny == 0 (with u_map_c == NULL, u_map_d == NULL) to clear any existing output map.
 */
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

/*
 * Extended offline solve supporting FULL (with optional compute_primal_laws=0), COUNT_ONLY,
 * BOUNDARY, and LIPSCHITZ sinks.
 *
 * - In COUNT_ONLY / LIPSCHITZ modes, sol_out is optional; if sol_out != NULL,
 *   *sol_out is set to NULL and the call returns EMPQP_OK (no EmpqpSolution handle is produced).
 * - In BOUNDARY mode, sol_out is optional; if sol_out != NULL and the solve succeeds,
 *   *sol_out receives a geometry-only EmpqpSolution handle (has_primal_laws=0) that the caller
 *   must release with empqp_solution_free().
 * - In LIPSCHITZ mode:
 *   - Evaluates over regions with normalized Chebyshev radius >= min_norm_radius.
 *   - lip_row_indices_opt / n_lip_rows selects primal rows for ||F_z[rows, :]||; setting both
 *     prob output_map and lip_row_indices_opt fails with EMPQP_ERR_INVALID_ARG.
 *   - Reported Lipschitz norms are exact for continuous piecewise-affine solutions (strictly
 *     convex mpQP); for discontinuous mpLP / PSD-QP solutions they give the maximum Jacobian
 *     norm over visited critical regions (not global jump discontinuities).
 *   - Even on timeout / memory / region limit, retained Lipschitz bounds and worst witness are
 *     written to stats_out, lip_worst_center_out_opt [p], lip_worst_active_out_opt [cap], and
 *     *lip_worst_active_len_inout_opt.
 *   - Witness presence indicator: lip_worst_center_out_opt contains finite coordinates if and
 *     only if a worst-case witness was observed (including under TIME_LIMIT / MEMORY_LIMIT
 *     where lipschitz_worst_region_idx == UINT64_MAX and n_regions may be 0); when no witness
 *     was observed, lip_worst_center_out_opt is filled with NaN and
 *     *lip_worst_active_len_inout_opt = 0.
 *   - When lip_worst_active_out_opt != NULL, lip_worst_active_len_inout_opt MUST be non-NULL:
 *     pass buffer capacity on entry; up to min(cap, actual_len) elements are copied and
 *     *lip_worst_active_len_inout_opt is updated to actual_len on return.
 * - Outside LIPSCHITZ mode, any non-NULL lip_worst_* buffers are zero-filled and
 *   *lip_worst_active_len_inout_opt is set to 0.
 */
int32_t empqp_solve_offline_ex(
    const EmpqpProblem *prob,
    const EmpqpSolveConfigEx *config,
    const size_t *lip_row_indices_opt,
    size_t n_lip_rows,
    EmpqpSolveStatsEx *stats_out,
    EmpqpSolution **sol_out,
    double *lip_worst_center_out_opt,
    uint32_t *lip_worst_active_out_opt,
    size_t *lip_worst_active_len_inout_opt
);

/*
 * Streaming offline solve invoking callback serially on the calling thread for each region.
 *
 * - All pointers inside EmpqpRegionCallbackView are borrowed and valid ONLY during that single
 *   callback invocation.
 * - Requires config == NULL or config->sink_mode == EMPQP_SINK_FULL (0) with
 *   verify_flag == compute_duals == compute_value_fn == 0.
 * - Callback return value: 0 continues; > 0 performs a clean early stop returning EMPQP_OK with
 *   stats_out->solve_status == EMPQP_SOLVE_STATUS_REGION_LIMIT and
 *   stats_out->status_reason == "stopped by callback"; < 0 aborts with EMPQP_ERR_SOLVE_FAILED.
 */
int32_t empqp_solve_stream(
    const EmpqpProblem *prob,
    const EmpqpSolveConfigEx *config,
    EmpqpRegionCallback callback,
    void *user_data,
    EmpqpSolveStatsEx *stats_out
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

/* Copy primal affine law z*(theta) = F_z * theta + g_z: fz_out_opt [n * p] row-major, gz_out_opt [n]. */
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

/* Copy projected output law y*(theta) = F_y * theta + g_y: fy_out_opt [ny * p] row-major, gy_out_opt [ny]. */
int32_t empqp_solution_get_region_output_law_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    double *fy_out_opt,
    double *gy_out_opt
);

/*
 * Copy active dual affine laws lambda*(theta) = F_lam * theta + g_lam (requires EMPQP_SOL_HAS_DUALS):
 *   - *n_duals_out receives n_active + m_eq (active inequalities 0..m_ineq-1 followed by all m_eq
 *     equalities indexed at m_ineq..m-1).
 *   - Optional outputs (pass NULL to query count first): indices_out_opt [n_duals],
 *     f_lam_out_opt [n_duals * p] row-major, g_lam_out_opt [n_duals].
 */
int32_t empqp_solution_get_region_duals_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    size_t *n_duals_out,
    uint32_t *indices_out_opt,
    double *f_lam_out_opt,
    double *g_lam_out_opt
);

/*
 * Copy piecewise-quadratic value function V*(theta) = 0.5 * theta^T Q theta + c^T theta + d
 * (requires EMPQP_SOL_HAS_VALUE_FN):
 *   - q_out_opt: [p * p] row-major symmetric Q (optional)
 *   - c_out_opt: [p] linear term c (optional)
 *   - d_out_opt: scalar constant term d (optional)
 */
int32_t empqp_solution_get_region_value_fn_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    double *q_out_opt,
    double *c_out_opt,
    double *d_out_opt
);

/*
 * Copy parameter-domain normalization theta_norm = (theta - center) / scale:
 *   - theta_center_out_opt [p], theta_scale_out_opt [p], min_norm_radius_out_opt [1] (all optional).
 */
int32_t empqp_solution_domain_normalization(
    const EmpqpSolution *sol,
    double *theta_center_out_opt,
    double *theta_scale_out_opt,
    double *min_norm_radius_out_opt
);

/*
 * Copy original-coordinate region halfspaces A_orig * theta <= b_orig:
 *   - *n_facets_out receives facet count; optional a_orig_out_opt [n_facets * p] row-major,
 *     b_orig_out_opt [n_facets] (pass NULL to query count first).
 */
int32_t empqp_solution_get_region_halfspaces_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    size_t *n_facets_out,
    double *a_orig_out_opt,
    double *b_orig_out_opt
);

/* Copy Chebyshev ball: center_orig_out_opt [p] (original coords), radius_norm_out_opt [1] (normalized). */
int32_t empqp_solution_get_region_cheb_ball_f64(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    double *center_orig_out_opt,
    double *radius_norm_out_opt
);

/*
 * Copy active inequality constraint indices (0..m_ineq-1 only; equalities are not listed here—see
 * empqp_solution_get_region_duals_f64): *n_active_out receives count, optional indices_out_opt [n_active].
 */
int32_t empqp_solution_get_region_active_set(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    size_t *n_active_out,
    uint32_t *indices_out_opt
);

int32_t empqp_solution_get_region_flags(
    const EmpqpSolution *sol,
    uint64_t region_idx,
    uint32_t *flags_out
);

/*
 * Bulk-copy full CSR geometry in one FFI call:
 *   - offsets_out_opt:         [n_regions + 1]
 *   - a_reg_out_opt:           [n_halfspaces * p]
 *   - b_reg_out_opt:           [n_halfspaces]
 *   - cheb_centers_out_opt:    [n_regions * p]
 *   - cheb_radii_norm_out_opt: [n_regions]
 *   - region_flags_out_opt:    [n_regions]
 */
int32_t empqp_solution_copy_all_geometry_f64(
    const EmpqpSolution *sol,
    uint64_t *offsets_out_opt,
    double *a_reg_out_opt,
    double *b_reg_out_opt,
    double *cheb_centers_out_opt,
    double *cheb_radii_norm_out_opt,
    uint32_t *region_flags_out_opt
);

void empqp_solution_free(EmpqpSolution *sol);

int32_t empqp_verify_solution(
    const EmpqpProblem *prob,
    const EmpqpSolution *sol,
    uint32_t threads,
    EmpqpVerifyReport *report_out
);

/*
 * Extended verifier with optional wall-clock timeout_s (0.0 => unlimited) and UTF-8
 * failure diagnostics ('\n'-joined, always NUL-terminated on a valid UTF-8 boundary;
 * *reasons_len_out_opt receives the full untruncated byte length excluding NUL).
 */
int32_t empqp_verify_solution_ex(
    const EmpqpProblem *prob,
    const EmpqpSolution *sol,
    uint32_t threads,
    double timeout_s,
    EmpqpVerifyReport *report_out,
    char *reasons_buf_opt,
    size_t reasons_buf_cap,
    size_t *reasons_len_out_opt
);

/*
 * Run Tier-A (and optionally Tier-B when compute_tier_b == 1) fair audit.
 *
 * - Returns EMPQP_OK whenever the audit finishes (even when strict_status == EMPQP_AUDIT_FAIL);
 *   always inspect report_out->strict_status / relaxed_status (same convention as
 *   empqp_verify_solution / empqp_verify_solution_ex returning EMPQP_OK with report->passed == 0).
 * - When ext_sol_opt != NULL, audits ext_sol_opt against certified witnesses from emp_sol.
 * - When ext_sol_opt == NULL, self-audits emp_sol against itself (matching CLI
 *   `empqp-cli fair-audit prob sol`).
 * - Both emp_sol and (when non-NULL) ext_sol_opt MUST match prob's (n, p) dimensions and
 *   contain materialized primal laws whenever n_regions > 0 (otherwise EMPQP_ERR_INVALID_ARG).
 */
int32_t empqp_fair_audit(
    const EmpqpProblem *prob,
    const EmpqpSolution *emp_sol,
    const EmpqpSolution *ext_sol_opt,
    uint32_t compute_tier_b,
    EmpqpFairAuditReport *report_out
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

/*
 * Extended evaluator constructor with explicit index_mode (EMPQP_INDEX_*), normalized boundary
 * tolerance tol (<= 0.0 => default 1e-7), and index-build threads (0 => auto, clamped [1, 64]).
 */
int32_t empqp_evaluator_new_ex(
    const EmpqpSolution *sol,
    const EmpqpProblem *prob_opt,
    int32_t fallback_policy,
    int32_t precision,
    int32_t index_mode,
    double tol,
    uint32_t threads,
    EmpqpEvaluator **out_eval
);

int32_t empqp_evaluator_dims(
    const EmpqpEvaluator *eval,
    size_t *n_out,
    size_t *p_out
);

int32_t empqp_evaluator_memory_report(
    const EmpqpEvaluator *eval,
    EmpqpEvaluatorMemoryReport *report_out
);

int32_t empqp_evaluator_wcet_bounds(
    const EmpqpEvaluator *eval,
    EmpqpEvaluatorWcetBounds *bounds_out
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
/* Note: solves for any feasible theta without clipping to [lb_th, ub_th]    */
/* or rejecting points outside G_th * theta <= h_th.                         */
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

/*
 * Single-pass parallel batch fixed-parameter solve over [n_batch * p] thetas:
 *   - z_out:               [n_batch * n] row-major (required when n_batch > 0)
 *   - obj_out_opt:         [n_batch] (optional)
 *   - status_out_opt:      [n_batch] EMPQP_ONLINE_* (optional)
 *   - kkt_out_opt:         [n_batch] scaled KKT residual (optional)
 *   - iters_out_opt:       [n_batch] iteration count (optional)
 *   - fz_jacobian_out_opt: [n_batch * n * p] canonical KKT Jacobian (optional)
 *   - active_mask_out_opt: [n_batch * m] per-constraint 0/1 active mask (optional), where
 *                          m = m_ineq + m_eq is the total constraint count reported by
 *                          empqp_problem_dims(..., &m_out, ...); callers MUST allocate
 *                          n_batch * m bytes. Active inequality columns [0..m_ineq-1] are set
 *                          to 1; equality columns [m_ineq..m-1] are always 0.
 */
int32_t empqp_online_solver_solve_batch_f64(
    const EmpqpOnlineSolver *solver,
    const double *thetas_row_major,
    size_t n_batch,
    uint32_t threads,
    double *z_out,
    double *obj_out_opt,
    int32_t *status_out_opt,
    double *kkt_out_opt,
    uint32_t *iters_out_opt,
    double *fz_jacobian_out_opt,
    uint8_t *active_mask_out_opt
);

void empqp_online_solver_free(EmpqpOnlineSolver *solver);

/* ========================================================================= */
/* Certified Shallow Hybrid Active-Set Tree (CertifiedActiveSetTree)         */
/* Note: solves for any feasible theta without clipping to [lb_th, ub_th]    */
/* or rejecting points outside G_th * theta <= h_th.                         */
/* ========================================================================= */

EmpqpCertTreeConfig empqp_cert_tree_config_default(void);

int32_t empqp_cert_tree_new(
    const EmpqpProblem *prob,
    const EmpqpCertTreeConfig *cfg_opt,
    EmpqpCertTree **out_tree
);

int32_t empqp_cert_tree_dims(
    const EmpqpCertTree *tree,
    size_t *n_out,
    size_t *m_out,
    size_t *p_out
);

int32_t empqp_cert_tree_report(
    const EmpqpCertTree *tree,
    EmpqpCertTreeReport *report_out
);

int32_t empqp_cert_tree_eval_single_f64(
    const EmpqpCertTree *tree,
    const double *theta,
    double *z_out,
    int32_t *ok_out_opt,
    EmpqpCertQueryStats *stats_out_opt
);

int32_t empqp_cert_tree_eval_batch_f64(
    const EmpqpCertTree *tree,
    const double *thetas_row_major,
    size_t n_batch,
    uint32_t threads,
    double *z_out,
    EmpqpCertBatchSummary *summary_out_opt
);

void empqp_cert_tree_free(EmpqpCertTree *tree);

/* ========================================================================= */
/* Semi-Explicit Top-K Hybrid Evaluator (HybridEvaluator)                    */
/* ========================================================================= */

int32_t empqp_hybrid_new(
    const EmpqpSolution *sol,
    const EmpqpProblem *prob,
    size_t top_k,
    int32_t ranking,
    int32_t precision,
    EmpqpHybridEvaluator **out_hybrid
);

int32_t empqp_hybrid_dims(
    const EmpqpHybridEvaluator *hybrid,
    size_t *n_out,
    size_t *m_out,
    size_t *p_out,
    size_t *top_k_out
);

int32_t empqp_hybrid_memory_report(
    const EmpqpHybridEvaluator *hybrid,
    EmpqpHybridMemoryReport *report_out
);

/*
 * Semi-explicit Top-K hybrid evaluation (single / parallel batch / sequential trajectory):
 * - status_out_opt writes EMPQP_EVAL_* status codes.
 * - region_id_out_opt / region_ids_out_opt report the local 0..top_k region index within the
 *   Top-K explicit table (or EMPQP_REGION_NONE when not answered by an explicit hit).
 * - On EMPQP_HYBRID_EXPLICIT_HIT (0), obj_out_opt is set to +INFINITY (objective is not
 *   computed on explicit hits).
 */
int32_t empqp_hybrid_eval_single_f64(
    const EmpqpHybridEvaluator *hybrid,
    const double *theta,
    double *z_out,
    int32_t *path_out_opt,
    int32_t *status_out_opt,
    uint32_t *region_id_out_opt,
    uint32_t *iters_out_opt,
    double *obj_out_opt,
    double *kkt_out_opt
);

int32_t empqp_hybrid_eval_batch_f64(
    const EmpqpHybridEvaluator *hybrid,
    const double *thetas_row_major,
    size_t n_batch,
    uint32_t threads,
    double *z_out,
    int32_t *paths_out_opt,
    int32_t *status_out_opt,
    uint32_t *region_ids_out_opt,
    uint32_t *iters_out_opt
);

int32_t empqp_hybrid_eval_trajectory_f64(
    const EmpqpHybridEvaluator *hybrid,
    const double *thetas_row_major,
    size_t n_steps,
    double *z_out,
    int32_t *paths_out_opt,
    int32_t *status_out_opt,
    uint32_t *region_ids_out_opt,
    uint32_t *iters_out_opt
);

void empqp_hybrid_free(EmpqpHybridEvaluator *hybrid);

/* ========================================================================= */
/* Freestanding Zero-Heap Embedded C99 Code Generation                       */
/* ========================================================================= */

EmpqpCodegenOptions empqp_codegen_options_default(void);
EmpqpCodegenOptionsEx empqp_codegen_options_ex_default(void);

/*
 * Generate self-contained ISO C99 (.h / .c) controller source and static WCET report.
 * Exports primal decision variables z* (or u_indices subset), not output_map y*.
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

/*
 * Extended freestanding C99 codegen supporting FastBst (rejects BOUNDARY_STRICT), boundary policy
 * (CLAMP_DOMAIN clamps to box [lb_th, ub_th] only), Flash storage scalar, per-output clipping
 * (clip_min_opt / clip_max_opt of length n_out; +/-Inf allowed, NaN rejected), verified saturated
 * pruning, inline node limit, law dedup tolerance, and single-header mode (standalone <prefix>.h
 * plus a 5-line <prefix>.c wrapper). Exports primal z* (or u_indices subset), not output_map y*.
 */
int32_t empqp_solution_codegen_c99_ex(
    const EmpqpSolution *sol,
    const char *prefix_utf8_opt,
    const EmpqpCodegenOptionsEx *opts_opt,
    const size_t *u_indices_opt,
    size_t n_u_indices,
    const double *clip_min_opt,
    const double *clip_max_opt,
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

/* Copy extended static Flash/Stack/WCET report (including FastBst counters). */
int32_t empqp_codegen_output_wcet_ex(
    const EmpqpCodegenOutput *out,
    EmpqpCodegenWcetEx *wcet_out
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
