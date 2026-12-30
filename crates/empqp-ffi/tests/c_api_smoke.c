/*
 * Strict C99 smoke and integration test for empqp-ffi (libempqp_ffi.so / libempqp_ffi.a).
 * Compile with: gcc -std=c99 -Wall -Wextra -Werror -O2
 */

#include "empqp.h"

#include <math.h>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s (last_error=\"%s\")\n", __FILE__,    \
                    __LINE__, (msg), empqp_last_error());                          \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static double rand_uniform(uint64_t *state, double lo, double hi) {
    uint64_t r = xorshift64(state);
    double u = (double)(r >> 11) * (1.0 / 9007199254740992.0); /* 2^-53 */
    return lo + (hi - lo) * u;
}

static int test_error_paths(void) {
    EmpqpProblem *prob = NULL;
    EmpqpSolution *sol = NULL;
    EmpqpEvaluator *eval = NULL;
    EmpqpOnlineSolver *online = NULL;
    EmpqpVerifyReport rep;
    uint64_t n_reg = 0;
    double z_dummy[2] = {0.0, 0.0};
    double th_dummy[2] = {0.0, 0.0};
    double lb[2] = {-1.0, -1.0};
    double ub[2] = {1.0, 1.0};
    double a_ok[2] = {1.0, 0.0};
    double b_ok[1] = {1.0};
    double h_nan[4] = {2.0, 0.0, 0.0, 0.0};

    /* Freeing NULL handles must be a safe no-op. */
    empqp_problem_free(NULL);
    empqp_solution_free(NULL);
    empqp_evaluator_free(NULL);
    empqp_online_solver_free(NULL);
    empqp_codegen_output_free(NULL);
    empqp_cert_tree_free(NULL);
    empqp_hybrid_free(NULL);

    /* ABI version check. */
    CHECK(empqp_abi_version() == EMPQP_ABI_VERSION, "ABI version mismatch");
    CHECK(EMPQP_ABI_VERSION == EMPQP_ABI_VERSION_1_1, "ABI version v1.1 macro mismatch");
    CHECK(EMPQP_ABI_VERSION_1_0 == ((uint32_t)0x00010000u), "ABI v1.0 macro mismatch");

    /* Null pointer checks across every subsystem. */
    CHECK(empqp_problem_load_file(NULL, &prob) == EMPQP_ERR_NULL, "load NULL path");
    CHECK(strlen(empqp_last_error()) > 0, "last_error populated after NULL path");
    CHECK(empqp_problem_load_file("/nonexistent_empqp_file.mpqpbin", &prob) == EMPQP_ERR_IO,
          "load missing .mpqpbin should return EMPQP_ERR_IO");
    CHECK(prob == NULL, "out_prob must be NULL on error");

    CHECK(empqp_problem_new_dense_f64(2, 1, 2, NULL, NULL, NULL, NULL, b_ok, NULL,
                                      0, NULL, NULL, NULL, lb, ub, 0, NULL, NULL,
                                      0, NULL, NULL, &prob) == EMPQP_ERR_NULL,
          "NULL A with m_ineq > 0 must fail");

    /* NaN rejection (construct NaN cleanly in C99). */
    h_nan[3] = (double)NAN;
    CHECK(empqp_problem_new_dense_f64(2, 1, 2, h_nan, NULL, NULL, a_ok, b_ok, NULL,
                                      0, NULL, NULL, NULL, lb, ub, 0, NULL, NULL,
                                      0, NULL, NULL, &prob) == EMPQP_ERR_INVALID_ARG,
          "NaN in H must fail with EMPQP_ERR_INVALID_ARG");
    CHECK(strlen(empqp_last_error()) > 0, "last_error populated after NaN");

    CHECK(empqp_solve_offline(NULL, NULL, NULL, &sol) == EMPQP_ERR_NULL, "solve NULL prob");
    CHECK(empqp_solution_num_regions(NULL, &n_reg) == EMPQP_ERR_NULL, "num_regions NULL sol");
    CHECK(empqp_verify_solution(NULL, NULL, 1, &rep) == EMPQP_ERR_NULL, "verify NULL args");
    CHECK(empqp_evaluator_new(NULL, NULL, EMPQP_FALLBACK_EXPLICIT_ONLY,
                              EMPQP_PRECISION_ADAPTIVE_EFT_106, &eval) == EMPQP_ERR_NULL,
          "evaluator_new NULL sol");
    CHECK(empqp_evaluator_eval_single_f64(NULL, th_dummy, z_dummy, NULL, NULL) == EMPQP_ERR_NULL,
          "eval_single NULL eval");
    CHECK(empqp_online_solver_new(NULL, &online) == EMPQP_ERR_NULL, "online_solver_new NULL prob");
    CHECK(empqp_online_solver_solve_f64(NULL, th_dummy, z_dummy, NULL, NULL) == EMPQP_ERR_NULL,
          "online_solve NULL solver");

    return 0;
}

#if defined(__unix__) || defined(__APPLE__)
typedef struct ConcurrentQueryCtx {
    const EmpqpEvaluator *eval;
    const EmpqpOnlineSolver *online;
    size_t tid;
    int failed;
} ConcurrentQueryCtx;

static void *concurrent_query_worker(void *arg) {
    ConcurrentQueryCtx *ctx = (ConcurrentQueryCtx *)arg;
    size_t step;
    for (step = 0U; step < 64U; ++step) {
        double th[2];
        double ze[3] = {0.0, 0.0, 0.0};
        double zo[3] = {0.0, 0.0, 0.0};
        double obj = 0.0;
        uint32_t rid = EMPQP_REGION_NONE;
        int32_t ste = -1;
        int32_t sto = -1;
        size_t i;

        th[0] = -0.9 + 0.025 * (double)((ctx->tid * 11U + step) % 64U);
        th[1] = 0.8 - 0.02 * (double)((ctx->tid * 7U + step) % 64U);
        if (empqp_evaluator_eval_single_f64(ctx->eval, th, ze, &rid, &ste) != EMPQP_OK ||
            empqp_online_solver_solve_f64(ctx->online, th, zo, &obj, &sto) != EMPQP_OK) {
            ctx->failed = 1;
            return NULL;
        }
        if (ste != EMPQP_EVAL_HIT_EXPLICIT || sto != EMPQP_ONLINE_OPTIMAL || !isfinite(obj)) {
            ctx->failed = 2;
            return NULL;
        }
        for (i = 0U; i < 3U; ++i) {
            if (fabs(ze[i] - zo[i]) >= 1e-10) {
                ctx->failed = 3;
                return NULL;
            }
        }
    }
    return NULL;
}
#endif

static int test_psd_mplp_fallback_jacobian_and_edges(
    const EmpqpEvaluator *eval,
    const EmpqpOnlineSolver *online,
    const EmpqpSolution *sol
) {
    /* 1. Invalid enum values. */
    {
        EmpqpEvaluator *bad_ev = NULL;
        CHECK(empqp_evaluator_new(sol, NULL, 99, EMPQP_PRECISION_FAST_53, &bad_ev) ==
                  EMPQP_ERR_INVALID_ARG,
              "invalid fallback_policy must be rejected");
        CHECK(bad_ev == NULL, "bad_ev must stay NULL");
        CHECK(empqp_evaluator_new(sol, NULL, EMPQP_FALLBACK_EXPLICIT_ONLY, 99, &bad_ev) ==
                  EMPQP_ERR_INVALID_ARG,
              "invalid precision must be rejected");
        CHECK(bad_ev == NULL, "bad_ev must stay NULL");
    }

    /* 2. 0-batch, 1, 63, 64 batch sizes x threads in {0, 1, UINT32_MAX} and overlap guard. */
    {
        const size_t sizes[4] = {0U, 1U, 63U, 64U};
        const uint32_t th_vals[3] = {0U, 1U, UINT32_MAX};
        size_t si, ti;
        double overlap_buf[16];
        memset(overlap_buf, 0, sizeof(overlap_buf));

        CHECK(empqp_evaluator_eval_batch_f64(eval, overlap_buf, 4U, 1U,
                                             overlap_buf + 2, NULL, NULL, NULL) ==
                  EMPQP_ERR_INVALID_ARG,
              "overlapping thetas and z_out in eval_batch must fail");

        for (si = 0U; si < 4U; ++si) {
            size_t nb = sizes[si];
            double *th = nb > 0U ? (double *)malloc(nb * 2U * sizeof(double)) : NULL;
            double *z0 = nb > 0U ? (double *)malloc(nb * 3U * sizeof(double)) : NULL;
            double *z1 = nb > 0U ? (double *)malloc(nb * 3U * sizeof(double)) : NULL;
            double *fz1 = nb > 0U ? (double *)malloc(nb * 6U * sizeof(double)) : NULL;
            size_t q;
            for (q = 0U; q < nb; ++q) {
                th[2U * q + 0U] = -0.5 + 0.01 * (double)q;
                th[2U * q + 1U] = 0.4 - 0.01 * (double)q;
            }
            if (nb > 0U) {
                CHECK(empqp_evaluator_eval_batch_f64(eval, th, nb, 1U, z0, NULL, NULL, NULL) ==
                          EMPQP_OK,
                      "baseline batch eval failed");
            }
            for (ti = 0U; ti < 3U; ++ti) {
                CHECK(empqp_evaluator_eval_batch_f64(eval, th, nb, th_vals[ti],
                                                     z1, NULL, NULL, fz1) == EMPQP_OK,
                      "batch eval with clamped threads failed");
                for (q = 0U; q < nb * 3U; ++q) {
                    CHECK(fabs(z1[q] - z0[q]) < 1e-12, "clamped thread batch mismatch");
                }
            }
            free(fz1);
            free(z1);
            free(z0);
            free(th);
        }
    }

    /* 3. Concurrent multi-threaded queries on shared Evaluator & OnlineSolver handles. */
#if defined(__unix__) || defined(__APPLE__)
    {
        pthread_t threads[4];
        ConcurrentQueryCtx ctx[4];
        size_t t;
        for (t = 0U; t < 4U; ++t) {
            ctx[t].eval = eval;
            ctx[t].online = online;
            ctx[t].tid = t;
            ctx[t].failed = 0;
            CHECK(pthread_create(&threads[t], NULL, concurrent_query_worker, &ctx[t]) == 0,
                  "pthread_create failed");
        }
        for (t = 0U; t < 4U; ++t) {
            CHECK(pthread_join(threads[t], NULL) == 0, "pthread_join failed");
            CHECK(ctx[t].failed == 0, "concurrent query worker failed");
        }
    }
#else
    (void)online;
#endif

    /* 4. Degenerate PSD QP online fallback Jacobian finite-difference check. */
    {
        const double h[9] = {
            1.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0
        };
        const double f[6] = {
            -1.0, 0.0,
             0.0, 0.0,
             0.0, 0.0
        };
        const double a[21] = {
             1.0,  1.0,  0.0,
             1.0,  0.0,  0.0,
            -1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0, -1.0,  0.0,
             0.0,  0.0,  1.0,
             0.0,  0.0, -1.0
        };
        const double b[7] = {-1.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0};
        const double s[14] = {
            0.0, 1.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0
        };
        const double lb[2] = {-2.0, -2.0};
        const double ub[2] = { 2.0,  2.0};
        EmpqpProblem *p_psd = NULL;
        EmpqpSolution *s_coarse = NULL;
        EmpqpEvaluator *e_psd = NULL;
        EmpqpOnlineSolver *on_psd = NULL;
        EmpqpSolveConfig cfg = empqp_solve_config_default();
        EmpqpSolveStats st_psd;
        /* Radius > 1.0 yields 0 regions on [-1, 1]^2, forcing 100% HitOnlineFallback! */
        cfg.radius = 1.5;
        CHECK(empqp_problem_new_dense_f64(3U, 7U, 2U, h, NULL, f, a, b, s,
                                          0U, NULL, NULL, NULL, lb, ub, 0U, NULL, NULL,
                                          0U, NULL, NULL, &p_psd) == EMPQP_OK,
              "PSD problem creation failed");
        CHECK(empqp_solve_offline(p_psd, &cfg, &st_psd, &s_coarse) == EMPQP_OK,
              "PSD coarse solve failed");
        CHECK(st_psd.n_regions == 0U, "expected 0 regions with radius=1.5 to force online fallback");
        CHECK(empqp_evaluator_new(s_coarse, p_psd, EMPQP_FALLBACK_ONLINE,
                                  EMPQP_PRECISION_ADAPTIVE_EFT_106, &e_psd) == EMPQP_OK,
              "PSD evaluator creation failed");
        CHECK(empqp_online_solver_new(p_psd, &on_psd) == EMPQP_OK,
              "PSD online solver creation failed");
        {
            const double th[4] = {0.2, -0.3, -0.8, 0.8};
            double z_out[6];
            int32_t st_out[2];
            double fz_out[12];
            size_t q, i, j;
            const double eps = 1e-6;
            CHECK(empqp_evaluator_eval_batch_f64(e_psd, th, 2U, 1U, z_out, NULL, st_out, fz_out) ==
                      EMPQP_OK,
                  "PSD batch eval failed");
            for (q = 0U; q < 2U; ++q) {
                CHECK(st_out[q] == EMPQP_EVAL_HIT_ONLINE_FALLBACK,
                      "expected EMPQP_EVAL_HIT_ONLINE_FALLBACK on PSD QP");
                for (j = 0U; j < 2U; ++j) {
                    double tp[2] = {th[2U * q], th[2U * q + 1U]};
                    double tm[2] = {th[2U * q], th[2U * q + 1U]};
                    double zp[3], zm[3];
                    int32_t sp = -1, sm = -1;
                    tp[j] += eps;
                    tm[j] -= eps;
                    CHECK(empqp_online_solver_solve_f64(on_psd, tp, zp, NULL, &sp) == EMPQP_OK,
                          "PSD FD +eps failed");
                    CHECK(empqp_online_solver_solve_f64(on_psd, tm, zm, NULL, &sm) == EMPQP_OK,
                          "PSD FD -eps failed");
                    CHECK(sp == EMPQP_ONLINE_OPTIMAL && sm == EMPQP_ONLINE_OPTIMAL,
                          "PSD FD solve not optimal");
                    for (i = 0U; i < 3U; ++i) {
                        double fd = (zp[i] - zm[i]) / (2.0 * eps);
                        CHECK(fabs(fz_out[q * 6U + i * 2U + j] - fd) < 1e-7,
                              "PSD Jacobian FD mismatch");
                    }
                }
            }
        }
        empqp_online_solver_free(on_psd);
        empqp_evaluator_free(e_psd);
        empqp_solution_free(s_coarse);
        empqp_problem_free(p_psd);
    }

    /* 5. Pure mpLP (H = NULL) online fallback Jacobian finite-difference check. */
    {
        const double c_lp[2] = {-1.0, -1.0};
        const double a_lp[10] = {
             1.0,  1.0,
            -1.0,  0.0,
             0.0, -1.0,
             1.0,  0.0,
             0.0,  1.0
        };
        const double b_lp[5] = {1.0, -0.8, 5.0, 5.0, 5.0};
        const double s_lp[10] = {
             0.0, 1.0,
            -1.0, 0.0,
             0.0, 0.0,
             0.0, 0.0,
             0.0, 0.0
        };
        const double lb_lp[2] = {-1.0, -0.5};
        const double ub_lp[2] = { 1.0,  1.0};
        EmpqpProblem *p_lp = NULL;
        EmpqpSolution *s_lp_empty = NULL;
        EmpqpEvaluator *e_lp = NULL;
        EmpqpOnlineSolver *on_lp = NULL;
        EmpqpSolveConfig cfg = empqp_solve_config_default();
        EmpqpSolveStats st_lp;
        cfg.radius = 1.5;
        CHECK(empqp_problem_new_dense_f64(2U, 5U, 2U, NULL, c_lp, NULL, a_lp, b_lp, s_lp,
                                          0U, NULL, NULL, NULL, lb_lp, ub_lp, 0U, NULL, NULL,
                                          0U, NULL, NULL, &p_lp) == EMPQP_OK,
              "mpLP problem creation failed");
        CHECK(empqp_solve_offline(p_lp, &cfg, &st_lp, &s_lp_empty) == EMPQP_OK,
              "mpLP empty-radius solve failed");
        CHECK(st_lp.n_regions == 0U, "expected 0 regions with radius=1.5 on mpLP");
        CHECK(empqp_evaluator_new(s_lp_empty, p_lp, EMPQP_FALLBACK_ONLINE,
                                  EMPQP_PRECISION_ADAPTIVE_EFT_106, &e_lp) == EMPQP_OK,
              "mpLP evaluator creation failed");
        CHECK(empqp_online_solver_new(p_lp, &on_lp) == EMPQP_OK,
              "mpLP online solver creation failed");
        {
            const double th[4] = {-0.5, 0.2, 0.1, 0.0};
            double z_out[4];
            int32_t st_out[2];
            double fz_out[8];
            size_t q, i, j;
            const double eps = 1e-6;
            CHECK(empqp_evaluator_eval_batch_f64(e_lp, th, 2U, 1U, z_out, NULL, st_out, fz_out) ==
                      EMPQP_OK,
                  "mpLP batch eval failed");
            for (q = 0U; q < 2U; ++q) {
                CHECK(st_out[q] == EMPQP_EVAL_HIT_ONLINE_FALLBACK,
                      "expected EMPQP_EVAL_HIT_ONLINE_FALLBACK on mpLP");
                for (j = 0U; j < 2U; ++j) {
                    double tp[2] = {th[2U * q], th[2U * q + 1U]};
                    double tm[2] = {th[2U * q], th[2U * q + 1U]};
                    double zp[2], zm[2];
                    int32_t sp = -1, sm = -1;
                    tp[j] += eps;
                    tm[j] -= eps;
                    CHECK(empqp_online_solver_solve_f64(on_lp, tp, zp, NULL, &sp) == EMPQP_OK,
                          "mpLP FD +eps failed");
                    CHECK(empqp_online_solver_solve_f64(on_lp, tm, zm, NULL, &sm) == EMPQP_OK,
                          "mpLP FD -eps failed");
                    CHECK(sp == EMPQP_ONLINE_OPTIMAL && sm == EMPQP_ONLINE_OPTIMAL,
                          "mpLP FD solve not optimal");
                    for (i = 0U; i < 2U; ++i) {
                        double fd = (zp[i] - zm[i]) / (2.0 * eps);
                        CHECK(fabs(fz_out[q * 4U + i * 2U + j] - fd) < 1e-7,
                              "mpLP Jacobian FD mismatch");
                    }
                }
            }
        }
        empqp_online_solver_free(on_lp);
        empqp_evaluator_free(e_lp);
        empqp_solution_free(s_lp_empty);
        empqp_problem_free(p_lp);
    }

    return 0;
}

static int32_t c_smoke_stream_cb(const EmpqpRegionCallbackView *view, void *user_data) {
    uint64_t *cnt = (uint64_t *)user_data;
    if (!view || !cnt || view->_pad != 0U) {
        return -1;
    }
    (*cnt)++;
    return (*cnt >= 2U) ? 1 : 0;
}

static int test_v11_c99_extensions(
    const EmpqpProblem *prob,
    const EmpqpSolution *sol,
    const EmpqpOnlineSolver *online,
    uint64_t expected_regions
) {
    /* 1. v1.1 POD struct layout size checks (64-bit & portable checks). */
    CHECK(sizeof(EmpqpSolveConfigEx) == 72U, "EmpqpSolveConfigEx size != 72");
    CHECK(sizeof(EmpqpSolveStatsEx) == 448U, "EmpqpSolveStatsEx size != 448");
    CHECK(sizeof(EmpqpRegionCallbackView) == (16U + 8U * sizeof(size_t) + 8U),
          "EmpqpRegionCallbackView size mismatch");
    CHECK(sizeof(EmpqpFairAuditReport) == 120U, "EmpqpFairAuditReport size != 120");
    CHECK(sizeof(EmpqpEvaluatorMemoryReport) == 112U, "EmpqpEvaluatorMemoryReport size != 112");
    CHECK(sizeof(EmpqpEvaluatorWcetBounds) == 120U, "EmpqpEvaluatorWcetBounds size != 120");
    CHECK(sizeof(EmpqpCertTreeConfig) == 48U, "EmpqpCertTreeConfig size != 48");
    CHECK(sizeof(EmpqpCertTreeReport) == 72U, "EmpqpCertTreeReport size != 72");
    CHECK(sizeof(EmpqpCertQueryStats) == 48U, "EmpqpCertQueryStats size != 48");
    CHECK(sizeof(EmpqpCertBatchSummary) == 64U, "EmpqpCertBatchSummary size != 64");
    CHECK(sizeof(EmpqpHybridMemoryReport) == 40U, "EmpqpHybridMemoryReport size != 40");
    CHECK(sizeof(EmpqpCodegenOptionsEx) == 88U, "EmpqpCodegenOptionsEx size != 88");
    CHECK(sizeof(EmpqpCodegenWcetEx) == 160U, "EmpqpCodegenWcetEx size != 160");

    /* 2. Problem save/load round-trip. */
    {
        char tmp_prob_path[512];
        EmpqpProblem *p_loaded = NULL;
        const char *tmp_dir = getenv("TEMP");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = getenv("TMP");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = getenv("TMPDIR");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = ".";
        snprintf(tmp_prob_path, sizeof(tmp_prob_path), "%s/empqp_c_smoke_v11.mpqpbin", tmp_dir);
        CHECK(empqp_problem_save_file(prob, tmp_prob_path) == EMPQP_OK, "problem_save_file failed");
        CHECK(empqp_problem_load_file(tmp_prob_path, &p_loaded) == EMPQP_OK, "problem_load_file failed");
        remove(tmp_prob_path);
        empqp_problem_free(p_loaded);
    }

    /* 3. Extended solve (LIPSCHITZ + BOUNDARY) & streaming callback early stop. */
    {
        EmpqpSolveConfigEx cfg = empqp_solve_config_ex_default();
        EmpqpSolveStatsEx st_ex;
        double worst_c[2] = {0.0, 0.0};
        uint32_t worst_act[16];
        size_t act_len = 16U;
        uint64_t cb_count = 0U;

        cfg.sink_mode = EMPQP_SINK_LIPSCHITZ;
        CHECK(empqp_solve_offline_ex(prob, &cfg, NULL, 0U, &st_ex, NULL,
                                     worst_c, worst_act, &act_len) == EMPQP_OK,
              "solve_offline_ex LIPSCHITZ failed");
        CHECK(st_ex.n_regions == expected_regions, "LIPSCHITZ n_regions mismatch");
        CHECK(st_ex.lipschitz_max_spectral_norm > 0.0 && st_ex.lipschitz_max_l1_norm > 0.0,
              "LIPSCHITZ norms invalid");

        cfg = empqp_solve_config_ex_default();
        cfg.sink_mode = EMPQP_SINK_BOUNDARY;
        CHECK(empqp_solve_offline_ex(prob, &cfg, NULL, 0U, &st_ex, NULL, NULL, NULL, NULL) ==
                  EMPQP_OK,
              "solve_offline_ex BOUNDARY failed");
        CHECK(st_ex.n_regions == expected_regions && st_ex.sink_bytes > 0U,
              "BOUNDARY stats mismatch");

        cfg = empqp_solve_config_ex_default();
        CHECK(empqp_solve_stream(prob, &cfg, c_smoke_stream_cb, &cb_count, &st_ex) == EMPQP_OK,
              "solve_stream early stop failed");
        CHECK(cb_count == 2U && st_ex.n_regions == 2U &&
                  strcmp(st_ex.status_reason, "stopped by callback") == 0,
              "solve_stream early stop status mismatch");
    }

    /* 4. Direct region geometry & bulk copy. */
    {
        double tc[2] = {0.0, 0.0}, ts[2] = {0.0, 0.0}, rmin = 0.0;
        size_t nf = 0U, na = 0U;
        uint32_t fl = 0U;
        uint64_t *offs = (uint64_t *)malloc((size_t)(expected_regions + 1U) * sizeof(uint64_t));
        CHECK(offs != NULL, "malloc offsets failed");
        CHECK(empqp_solution_domain_normalization(sol, tc, ts, &rmin) == EMPQP_OK,
              "domain_normalization failed");
        CHECK(empqp_solution_get_region_halfspaces_f64(sol, 0U, &nf, NULL, NULL) == EMPQP_OK &&
                  nf > 0U,
              "get_region_halfspaces failed");
        CHECK(empqp_solution_get_region_cheb_ball_f64(sol, 0U, tc, &rmin) == EMPQP_OK &&
                  rmin > 0.0,
              "get_region_cheb_ball failed");
        CHECK(empqp_solution_get_region_active_set(sol, 0U, &na, NULL) == EMPQP_OK,
              "get_region_active_set failed");
        CHECK(empqp_solution_get_region_flags(sol, 0U, &fl) == EMPQP_OK,
              "get_region_flags failed");
        CHECK(empqp_solution_copy_all_geometry_f64(sol, offs, NULL, NULL, NULL, NULL, NULL) ==
                  EMPQP_OK,
              "copy_all_geometry failed");
        CHECK(offs[1] - offs[0] == (uint64_t)nf, "bulk offset mismatch");
        free(offs);
    }

    /* 5. verify_solution_ex & fair_audit. */
    {
        EmpqpVerifyReport vr;
        char rbuf[32];
        size_t rlen = 99U;
        EmpqpFairAuditReport fa;
        CHECK(empqp_verify_solution_ex(prob, sol, 2U, 10.0, &vr, rbuf, sizeof(rbuf), &rlen) ==
                  EMPQP_OK,
              "verify_solution_ex failed");
        CHECK(vr.passed == 1 && rlen == 0U && rbuf[0] == '\0', "verify_ex pass mismatch");
        CHECK(empqp_fair_audit(prob, sol, sol, 1U, &fa) == EMPQP_OK, "fair_audit failed");
        CHECK(fa.strict_status == EMPQP_AUDIT_PASS && fa.has_tier_b == 1 && fa.missed_total == 0U,
              "fair_audit verdict mismatch");
        CHECK(empqp_fair_audit(prob, sol, NULL, 1U, &fa) == EMPQP_OK, "fair_audit NULL self failed");
        CHECK(fa.strict_status == EMPQP_AUDIT_PASS && fa.n_ext == expected_regions &&
                  fa.missed_total == 0U && fa.has_tier_b == 1,
              "fair_audit NULL self verdict mismatch");
    }

    /* 6. Evaluator ex + memory_report + wcet_bounds + OnlineSolver batch. */
    {
        EmpqpEvaluator *ev_ex = NULL;
        EmpqpEvaluatorMemoryReport mem;
        EmpqpEvaluatorWcetBounds wc;
        const double batch_th[4] = {0.1, -0.2, -0.4, 0.3};
        double z_on[6], obj_on[2], kkt_on[2], fz_on[12];
        int32_t st_on[2];
        uint32_t it_on[2];
        uint8_t mask_on[16];

        CHECK(empqp_evaluator_new_ex(sol, prob, EMPQP_FALLBACK_ONLINE,
                                     EMPQP_PRECISION_ADAPTIVE_EFT_106,
                                     EMPQP_INDEX_TONDEL_OHDD, 0.0, 1U, &ev_ex) == EMPQP_OK,
              "evaluator_new_ex failed");
        CHECK(empqp_evaluator_memory_report(ev_ex, &mem) == EMPQP_OK && mem.total_bytes > 0U,
              "evaluator_memory_report failed");
        CHECK(empqp_evaluator_wcet_bounds(ev_ex, &wc) == EMPQP_OK &&
                  wc.index_mode == EMPQP_INDEX_TONDEL_OHDD,
              "evaluator_wcet_bounds failed");
        empqp_evaluator_free(ev_ex);

        CHECK(empqp_online_solver_solve_batch_f64(online, batch_th, 2U, 2U, z_on, obj_on, st_on,
                                                  kkt_on, it_on, fz_on, mask_on) == EMPQP_OK,
              "online_solver_solve_batch_f64 failed");
        CHECK(st_on[0] == EMPQP_ONLINE_OPTIMAL && st_on[1] == EMPQP_ONLINE_OPTIMAL &&
                  kkt_on[0] <= 1e-9 && kkt_on[1] <= 1e-9,
              "online batch output mismatch");
    }

    /* 7. CertifiedActiveSetTree + HybridEvaluator. */
    {
        EmpqpCertTreeConfig ct_cfg = empqp_cert_tree_config_default();
        EmpqpCertTree *ct = NULL;
        EmpqpCertTreeReport ct_rep;
        EmpqpCertQueryStats ct_qs;
        EmpqpCertBatchSummary ct_bs;
        const double th2[4] = {0.1, -0.2, -0.3, 0.25};
        double z_ct[6];
        int32_t ok_ct = 0;

        ct_cfg.max_leaves = 1024U;
        ct_cfg.n_threads = 1U;
        CHECK(empqp_cert_tree_new(prob, &ct_cfg, &ct) == EMPQP_OK, "cert_tree_new failed");
        CHECK(empqp_cert_tree_report(ct, &ct_rep) == EMPQP_OK && ct_rep.all_certified == 1,
              "cert_tree_report failed");
        CHECK(empqp_cert_tree_eval_single_f64(ct, th2, z_ct, &ok_ct, &ct_qs) == EMPQP_OK &&
                  ok_ct == 1 && ct_qs.kkt_res <= 1e-9,
              "cert_tree_eval_single failed");
        CHECK(empqp_cert_tree_eval_batch_f64(ct, th2, 2U, 2U, z_ct, &ct_bs) == EMPQP_OK &&
                  ct_bs.n_ok == 2U && ct_bs.budget_violations == 0U,
              "cert_tree_eval_batch failed");
        empqp_cert_tree_free(ct);
    }
    {
        EmpqpHybridEvaluator *hyb = NULL;
        EmpqpHybridMemoryReport hmem;
        const double traj[4] = {0.1, -0.2, 0.15, -0.18};
        double zh[6];
        int32_t hp[2], hs[2];
        uint32_t hr[2], hi[2];

        CHECK(empqp_hybrid_new(sol, prob, 3U, EMPQP_TOPK_CROSS_EXACT,
                               EMPQP_PRECISION_ADAPTIVE_EFT_106, &hyb) == EMPQP_OK,
              "hybrid_new failed");
        CHECK(empqp_hybrid_memory_report(hyb, &hmem) == EMPQP_OK && hmem.top_k_regions == 3U,
              "hybrid_memory_report failed");
        CHECK(empqp_hybrid_eval_single_f64(hyb, traj, zh, &hp[0], &hs[0], &hr[0], &hi[0],
                                           NULL, NULL) == EMPQP_OK,
              "hybrid_eval_single failed");
        CHECK(empqp_hybrid_eval_batch_f64(hyb, traj, 2U, 2U, zh, hp, hs, hr, hi) == EMPQP_OK,
              "hybrid_eval_batch failed");
        CHECK(empqp_hybrid_eval_trajectory_f64(hyb, traj, 2U, zh, hp, hs, hr, hi) == EMPQP_OK,
              "hybrid_eval_trajectory failed");
        empqp_hybrid_free(hyb);
    }

    /* 8. Extended C99 codegen (FastBst + F32 storage + clip + single_header). */
    {
        EmpqpCodegenOptionsEx cg_ex = empqp_codegen_options_ex_default();
        EmpqpCodegenOutput *cg = NULL;
        EmpqpCodegenWcetEx wex;
        const size_t u0[1] = {0U};
        const double cmin[1] = {-0.8};
        const double cmax[1] = {0.8};

        cg_ex.storage_scalar = EMPQP_CODEGEN_STORAGE_F32;
        cg_ex.boundary_policy = EMPQP_CODEGEN_BOUNDARY_CLAMP_DOMAIN;
        cg_ex.single_header = 1U;
        CHECK(empqp_solution_codegen_c99_ex(sol, "smoke_fastbst", &cg_ex, u0, 1U, cmin, cmax,
                                            &cg) == EMPQP_OK,
              "codegen_c99_ex FastBst failed");
        CHECK(empqp_codegen_output_wcet_ex(cg, &wex) == EMPQP_OK &&
                  wex.index_mode == EMPQP_CODEGEN_INDEX_FAST_BST &&
                  wex.fast_bst_n_unique_laws >= 1U,
              "codegen_output_wcet_ex failed");
        empqp_codegen_output_free(cg);
    }

    return 0;
}

int main(void) {
    /* Dense strictly convex 3-var, 2-param mpQP with polyhedral parameter constraint and equality. */
    /* min 0.5 z^T H z + (c + F theta)^T z
     * H = [[3.0, 0.6, -0.2],
     *      [0.6, 2.5,  0.4],
     *      [-0.2, 0.4, 2.0]]  (strictly SPD dense Hessian)
     */
    const size_t n = 3;
    const size_t m_ineq = 7;
    const size_t m_eq = 1;
    const size_t p = 2;
    const size_t m_th = 2;
    const size_t ny = 1;

    const double h[9] = {
        3.0,  0.6, -0.2,
        0.6,  2.5,  0.4,
       -0.2,  0.4,  2.0
    };
    const double c[3] = {0.1, -0.15, 0.05};
    const double f[6] = {
       -2.2,  0.3,
        0.4, -2.0,
       -0.5, -0.6
    };
    const double a[21] = {
        1.0,  0.0,  0.0,   /*  z0 <= 1.0 */
       -1.0,  0.0,  0.0,   /* -z0 <= 1.0 */
        0.0,  1.0,  0.0,   /*  z1 <= 1.0 */
        0.0, -1.0,  0.0,   /* -z1 <= 1.0 */
        0.0,  0.0,  1.0,   /*  z2 <= 1.2 */
        0.0,  0.0, -1.0,   /* -z2 <= 1.2 */
        1.0,  1.0,  0.5    /*  z0 + z1 + 0.5*z2 <= 1.1 + 0.15*th0 - 0.1*th1 */
    };
    const double b[7] = {1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.1};
    const double s[14] = {
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.15, -0.10
    };
    /* Equality: 0.5*z0 - 0.5*z1 + z2 == 0.2*th0 + 0.1*th1 */
    const double a_eq[3] = {0.5, -0.5, 1.0};
    const double b_eq[1] = {0.0};
    const double s_eq[2] = {0.2, 0.1};

    const double lb_th[2] = {-1.5, -1.5};
    const double ub_th[2] = { 1.5,  1.5};
    /* Polyhedral parameter domain: th0 + th1 <= 2.0, -th0 - th1 <= 2.0 */
    const double g_th[4] = {
        1.0,  1.0,
       -1.0, -1.0
    };
    const double h_th[2] = {2.0, 2.0};
    const double u_map_c[3] = {1.0, 0.0, 0.0};
    const double u_map_d[1] = {0.0};

    EmpqpProblem *prob = NULL;
    EmpqpSolution *sol = NULL;
    EmpqpSolution *sol_loaded = NULL;
    EmpqpEvaluator *eval = NULL;
    EmpqpOnlineSolver *online = NULL;
    EmpqpSolveConfig cfg;
    EmpqpSolveStats stats;
    EmpqpSolveStats count_stats;
    EmpqpVerifyReport vrep;
    uint64_t n_regions = 0;
    uint64_t n_regions_loaded = 0;
    size_t dn = 0, dm = 0, dp = 0, dny = 0;
    uint64_t dnh = 0;

    const size_t n_batch = 1000;
    double *thetas = NULL;
    double *z_batch = NULL;
    uint32_t *reg_batch = NULL;
    int32_t *st_batch = NULL;
    double *fz_batch = NULL;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    size_t q = 0;
    size_t fd_checked = 0;
    double max_online_diff = 0.0;
    double max_fd_err = 0.0;
    char tmp_sol_path[512];
    {
        const char *tmp_dir = getenv("TEMP");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = getenv("TMP");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = getenv("TMPDIR");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = ".";
        snprintf(tmp_sol_path, sizeof(tmp_sol_path), "%s/empqp_c_api_smoke_test.empsol", tmp_dir);
    }

    if (test_error_paths() != 0) {
        return 1;
    }

    CHECK(sizeof(EmpqpSolveConfig) == 64, "EmpqpSolveConfig size != 64");
    CHECK(sizeof(EmpqpSolveStats) == 112, "EmpqpSolveStats size != 112");
    CHECK(sizeof(EmpqpVerifyReport) == 80, "EmpqpVerifyReport size != 80");

    /* 1. Build dense mpQP problem. */
    CHECK(empqp_problem_new_dense_f64(
              n, m_ineq, p, h, c, f, a, b, s,
              m_eq, a_eq, b_eq, s_eq,
              lb_th, ub_th, m_th, g_th, h_th,
              ny, u_map_c, u_map_d, &prob) == EMPQP_OK,
          "empqp_problem_new_dense_f64 failed");
    CHECK(prob != NULL, "prob handle is NULL");

    /* 2. Solve offline (Full + verify_flag=1). */
    cfg = empqp_solve_config_default();
    cfg.reserved_flags = 1;
    CHECK(empqp_solve_offline(prob, &cfg, &stats, &sol) == EMPQP_ERR_INVALID_ARG,
          "non-zero reserved_flags must be rejected");
    CHECK(sol == NULL, "sol must remain NULL on reserved_flags error");

    cfg = empqp_solve_config_default();
    cfg.threads = 2;
    cfg.verify_flag = 1;
    cfg.compute_duals = 1;
    cfg.compute_value_fn = 1;
    CHECK(empqp_solve_offline(prob, &cfg, &stats, &sol) == EMPQP_OK,
          "empqp_solve_offline full failed");
    CHECK(sol != NULL, "sol handle is NULL");
    CHECK(stats.solve_status == EMPQP_SOLVE_STATUS_SOLVED, "solve_status != SOLVED");
    CHECK(stats.problem_class == EMPQP_CLASS_STRICT_CONVEX_QP, "problem_class != STRICT_CONVEX_QP");
    CHECK(stats.verify_passed == 1, "integrated verify did not pass");
    CHECK(stats.verify_status == EMPQP_VERIFY_PASS, "integrated verify_status != PASS");
    CHECK(stats.n_regions >= 5, "expected at least 5 critical regions");
    CHECK(stats.inward_probes == 0 && stats.zero_vol_expanded == 0, "hard invariants violated");

    /* 2b. Auxiliary payload flags & getters (output law, duals, value fn). */
    {
        uint32_t aux_flags = 0;
        double fy[2] = {0.0, 0.0};
        double gy[1] = {0.0};
        double val_q[4] = {0.0, 0.0, 0.0, 0.0};
        double val_c[2] = {0.0, 0.0};
        double val_d = 0.0;
        size_t n_duals = 0;
        CHECK(empqp_solution_aux_flags(sol, &aux_flags) == EMPQP_OK, "aux_flags failed");
        CHECK((aux_flags & EMPQP_SOL_HAS_PRIMAL_LAWS) != 0, "expected primal laws");
        CHECK((aux_flags & EMPQP_SOL_HAS_DUALS) != 0, "expected duals");
        CHECK((aux_flags & EMPQP_SOL_HAS_VALUE_FN) != 0, "expected value_fn");
        CHECK((aux_flags & EMPQP_SOL_HAS_OUTPUT_MAP) != 0, "expected output_map");
        CHECK(empqp_solution_get_region_output_law_f64(sol, 0, fy, gy) == EMPQP_OK,
              "get_region_output_law failed");
        CHECK(empqp_solution_get_region_value_fn_f64(sol, 0, val_q, val_c, &val_d) == EMPQP_OK,
              "get_region_value_fn failed");
        CHECK(isfinite(val_d) && isfinite(val_q[0]), "value_fn not finite");
        CHECK(empqp_solution_get_region_duals_f64(sol, 0, &n_duals, NULL, NULL, NULL) == EMPQP_OK,
              "get_region_duals count query failed");
        if (n_duals > 0) {
            uint32_t *d_idx = (uint32_t *)malloc(n_duals * sizeof(uint32_t));
            double *d_f = (double *)malloc(n_duals * p * sizeof(double));
            double *d_g = (double *)malloc(n_duals * sizeof(double));
            CHECK(d_idx && d_f && d_g, "malloc duals failed");
            CHECK(empqp_solution_get_region_duals_f64(sol, 0, &n_duals, d_idx, d_f, d_g) == EMPQP_OK,
                  "get_region_duals data query failed");
            free(d_g);
            free(d_f);
            free(d_idx);
        }
    }

    /* 3. Count-only sink parity. */
    cfg = empqp_solve_config_default();
    cfg.sink_mode = EMPQP_SINK_COUNT_ONLY;
    cfg.threads = 2;
    CHECK(empqp_solve_offline(prob, &cfg, &count_stats, NULL) == EMPQP_OK,
          "empqp_solve_offline count-only failed");
    CHECK(count_stats.n_regions == stats.n_regions, "count-only region count mismatch");

    /* 4. Standalone independent verification. */
    CHECK(empqp_verify_solution(prob, sol, 2, &vrep) == EMPQP_OK,
          "empqp_verify_solution failed");
    CHECK(vrep.passed == 1, "standalone verify did not pass");
    CHECK(vrep.status == EMPQP_VERIFY_PASS, "standalone verify status != PASS");
    CHECK(vrep.structural_errors == 0 && vrep.kkt_failures == 0 &&
              vrep.overlap_errors == 0 && vrep.true_gaps == 0 && vrep.unresolved_gaps == 0,
          "standalone verify reported nonzero error counters");
    CHECK(vrep.max_kkt_err <= 1e-9, "standalone verify max_kkt_err > 1e-9");

    /* 5. Save & load .empsol round-trip. */
    CHECK(empqp_solution_num_regions(sol, &n_regions) == EMPQP_OK, "num_regions failed");
    CHECK(n_regions == stats.n_regions, "num_regions mismatch");
    CHECK(empqp_solution_save_file(sol, tmp_sol_path) == EMPQP_OK, "solution save failed");
    CHECK(empqp_solution_load_file(tmp_sol_path, &sol_loaded) == EMPQP_OK, "solution load failed");
    remove(tmp_sol_path);
    CHECK(empqp_solution_num_regions(sol_loaded, &n_regions_loaded) == EMPQP_OK,
          "loaded num_regions failed");
    CHECK(n_regions_loaded == n_regions, "reloaded region count mismatch");
    CHECK(empqp_solution_dims(sol_loaded, &dn, &dm, &dp, &dny, &dnh) == EMPQP_OK,
          "solution dims failed");
    CHECK(dn == n && dm == (m_ineq + m_eq) && dp == p && dny == ny && dnh > 0,
          "solution dims mismatch");

    /* 6. Evaluator (single + N=1000 batch with F_z Jacobian) and direct OnlineSolver. */
    CHECK(empqp_evaluator_new(sol_loaded, prob, EMPQP_FALLBACK_ONLINE,
                              EMPQP_PRECISION_ADAPTIVE_EFT_106, &eval) == EMPQP_OK,
          "empqp_evaluator_new failed");
    CHECK(empqp_online_solver_new(prob, &online) == EMPQP_OK,
          "empqp_online_solver_new failed");

    thetas = (double *)malloc(n_batch * p * sizeof(double));
    z_batch = (double *)malloc(n_batch * n * sizeof(double));
    reg_batch = (uint32_t *)malloc(n_batch * sizeof(uint32_t));
    st_batch = (int32_t *)malloc(n_batch * sizeof(int32_t));
    fz_batch = (double *)malloc(n_batch * n * p * sizeof(double));
    CHECK(thetas && z_batch && reg_batch && st_batch && fz_batch, "malloc failed");

    /* Sample 1000 interior parameter queries inside box [-1.5, 1.5]^2 and |th0 + th1| <= 1.95. */
    q = 0;
    while (q < n_batch) {
        double t0 = rand_uniform(&rng, -1.45, 1.45);
        double t1 = rand_uniform(&rng, -1.45, 1.45);
        if (fabs(t0 + t1) <= 1.95) {
            thetas[q * p + 0] = t0;
            thetas[q * p + 1] = t1;
            q++;
        }
    }

    CHECK(empqp_evaluator_eval_batch_f64(eval, thetas, n_batch, 2, z_batch,
                                         reg_batch, st_batch, fz_batch) == EMPQP_OK,
          "empqp_evaluator_eval_batch_f64 failed");

    /* Compare single vs batch vs OnlineSolver and check ||z_explicit - z_online||_inf < 1e-10. */
    for (q = 0; q < n_batch; q++) {
        double z_single[3] = {0.0, 0.0, 0.0};
        double z_online[3] = {0.0, 0.0, 0.0};
        double obj_online = 0.0;
        uint32_t rid_single = 0;
        int32_t st_single = -1;
        int32_t st_online = -1;
        size_t i = 0;

        CHECK(st_batch[q] == EMPQP_EVAL_HIT_EXPLICIT, "expected HitExplicit for interior query");
        CHECK(reg_batch[q] != EMPQP_REGION_NONE, "expected valid region_id");

        CHECK(empqp_evaluator_eval_single_f64(eval, &thetas[q * p], z_single,
                                              &rid_single, &st_single) == EMPQP_OK,
              "eval_single failed");
        CHECK(st_single == EMPQP_EVAL_HIT_EXPLICIT, "single status mismatch");
        for (i = 0; i < n; i++) {
            CHECK(fabs(z_single[i] - z_batch[q * n + i]) < 1e-12, "single vs batch z mismatch");
        }

        CHECK(empqp_online_solver_solve_f64(online, &thetas[q * p], z_online,
                                            &obj_online, &st_online) == EMPQP_OK,
              "online solve failed");
        CHECK(st_online == EMPQP_ONLINE_OPTIMAL, "online status != OPTIMAL");
        CHECK(isfinite(obj_online), "online objective is not finite");
        for (i = 0; i < n; i++) {
            double diff = fabs(z_batch[q * n + i] - z_online[i]);
            if (diff > max_online_diff) {
                max_online_diff = diff;
            }
        }
    }
    CHECK(max_online_diff < 1e-10, "||z_explicit - z_online||_inf >= 1e-10");

    /* 7. Finite-difference verification of exported F_z Jacobian = d(z*)/dtheta. */
    for (q = 0; q < n_batch; q++) {
        const double eps = 1e-6;
        double fd[6];
        int interior = 1;
        size_t i = 0, j = 0;

        for (j = 0; j < p; j++) {
            double th_p[2] = {thetas[q * p + 0], thetas[q * p + 1]};
            double th_m[2] = {thetas[q * p + 0], thetas[q * p + 1]};
            double zp[3], zm[3];
            uint32_t rp = 0, rm = 0;
            int32_t sp_st = -1, sm_st = -1;
            th_p[j] += eps;
            th_m[j] -= eps;
            CHECK(empqp_evaluator_eval_single_f64(eval, th_p, zp, &rp, &sp_st) == EMPQP_OK,
                  "FD +eps eval failed");
            CHECK(empqp_evaluator_eval_single_f64(eval, th_m, zm, &rm, &sm_st) == EMPQP_OK,
                  "FD -eps eval failed");
            if (rp != reg_batch[q] || rm != reg_batch[q]) {
                interior = 0;
                break;
            }
            for (i = 0; i < n; i++) {
                fd[i * p + j] = (zp[i] - zm[i]) / (2.0 * eps);
            }
        }
        if (interior) {
            fd_checked++;
            for (i = 0; i < n * p; i++) {
                double err = fabs(fz_batch[q * n * p + i] - fd[i]);
                if (err > max_fd_err) {
                    max_fd_err = err;
                }
            }
        }
    }
    CHECK(fd_checked >= 500, "too few interior points for F_z finite-difference check");
    CHECK(max_fd_err < 1e-8, "F_z Jacobian finite-difference error >= 1e-8");

    /* Verify NaN rejection on live evaluator and online solver. */
    {
        double bad_th[2] = {(double)NAN, 0.0};
        double z_tmp[3] = {0.0, 0.0, 0.0};
        CHECK(empqp_evaluator_eval_single_f64(eval, bad_th, z_tmp, NULL, NULL) ==
                  EMPQP_ERR_INVALID_ARG,
              "NaN theta in eval_single must fail");
        CHECK(empqp_evaluator_eval_batch_f64(eval, bad_th, 1, 1, z_tmp, NULL, NULL, NULL) ==
                  EMPQP_ERR_INVALID_ARG,
              "NaN theta in eval_batch must fail");
        CHECK(empqp_online_solver_solve_f64(online, bad_th, z_tmp, NULL, NULL) ==
                  EMPQP_ERR_INVALID_ARG,
              "NaN theta in online_solve must fail");
    }

    if (test_psd_mplp_fallback_jacobian_and_edges(eval, online, sol_loaded) != 0) {
        free(fz_batch);
        free(st_batch);
        free(reg_batch);
        free(z_batch);
        free(thetas);
        empqp_online_solver_free(online);
        empqp_evaluator_free(eval);
        empqp_solution_free(sol_loaded);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
        return 1;
    }

    /* Embedded C99 codegen FFI smoke test (TondelOhdd f32 + BVH f64 + error guards). */
    {
        EmpqpCodegenOptions cg_opts = empqp_codegen_options_default();
        EmpqpCodegenOutput *cg_out = NULL;
        EmpqpCodegenWcet wcet;
        const char *hdr = NULL;
        const char *src = NULL;
        size_t hdr_len = 0U;
        size_t src_len = 0U;
        size_t u_idx[1] = {0U};

        CHECK(sizeof(EmpqpCodegenOptions) == 56U, "EmpqpCodegenOptions ABI size");
        CHECK(sizeof(EmpqpCodegenWcet) == 136U, "EmpqpCodegenWcet ABI size");
        CHECK(empqp_solution_codegen_c99(NULL, NULL, NULL, NULL, 0U, &cg_out) == EMPQP_ERR_NULL,
              "codegen NULL sol");
        CHECK(cg_out == NULL, "cg_out NULL on error");

        cg_opts.index_mode = EMPQP_CODEGEN_INDEX_TONDEL_OHDD;
        cg_opts.scalar_type = EMPQP_CODEGEN_SCALAR_F32;
        CHECK(empqp_solution_codegen_c99(sol_loaded, "smoke_ohdd", &cg_opts, u_idx, 1U, &cg_out) ==
                  EMPQP_OK,
              "codegen tondel f32");
        CHECK(cg_out != NULL, "cg_out non-NULL");
        CHECK(empqp_codegen_output_header(cg_out, &hdr, &hdr_len) == EMPQP_OK, "codegen header");
        CHECK(empqp_codegen_output_source(cg_out, &src, &src_len) == EMPQP_OK, "codegen source");
        CHECK(empqp_codegen_output_wcet(cg_out, &wcet) == EMPQP_OK, "codegen wcet");
        CHECK(hdr != NULL && hdr_len > 100U && strlen(hdr) == hdr_len, "header valid");
        CHECK(src != NULL && src_len > 200U && strlen(src) == src_len, "source valid");
        CHECK(wcet.index_mode == EMPQP_CODEGEN_INDEX_TONDEL_OHDD && wcet.n_out == 1U &&
                  wcet.n_regions == n_regions && wcet.flash_bytes_total > 0U,
              "wcet fields valid");
        empqp_codegen_output_free(cg_out);
        cg_out = NULL;

        CHECK(empqp_solution_codegen_c99(sol_loaded, "smoke_bvh", NULL, NULL, 0U, &cg_out) ==
                  EMPQP_OK,
              "codegen default bvh f64");
        CHECK(empqp_codegen_output_wcet(cg_out, &wcet) == EMPQP_OK, "codegen bvh wcet");
        CHECK(wcet.index_mode == EMPQP_CODEGEN_INDEX_BVH && wcet.n_out == n &&
                  wcet.flash_bytes_total > 0U,
              "bvh wcet valid");
        empqp_codegen_output_free(cg_out);
    }

    if (test_v11_c99_extensions(prob, sol_loaded, online, n_regions) != 0) {
        free(fz_batch);
        free(st_batch);
        free(reg_batch);
        free(z_batch);
        free(thetas);
        empqp_online_solver_free(online);
        empqp_evaluator_free(eval);
        empqp_solution_free(sol_loaded);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
        return 1;
    }

    printf("C99_SMOKE_PASS regions=%llu n_batch=%zu fd_checked=%zu "
           "max_online_diff=%.3e max_fd_err=%.3e max_kkt_err=%.3e\n",
           (unsigned long long)n_regions, n_batch, fd_checked,
           max_online_diff, max_fd_err, vrep.max_kkt_err);

    free(fz_batch);
    free(st_batch);
    free(reg_batch);
    free(z_batch);
    free(thetas);
    empqp_online_solver_free(online);
    empqp_evaluator_free(eval);
    empqp_solution_free(sol_loaded);
    empqp_solution_free(sol);
    empqp_problem_free(prob);
    return 0;
}
