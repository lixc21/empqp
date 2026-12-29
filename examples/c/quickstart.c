/*
 * empQP C99 Quickstart Example
 *
 * Solves a 2-variable, 2-parameter constrained quadratic program offline into
 * an exact piecewise-affine feedback law, verifies the partition, and evaluates
 * a batch of parameter queries.
 *
 * Build with CMake:
 *   cargo build --release -p empqp-ffi
 *   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build && ctest --test-dir build --output-on-failure
 *
 * Build with pkg-config (after `cmake --install build --prefix ./stage`):
 *   export PKG_CONFIG_PATH="$PWD/stage/lib/pkgconfig"
 *   cc -std=c99 -O2 examples/c/quickstart.c $(pkg-config --cflags --libs empqp) \
 *     -Wl,-rpath,"$PWD/stage/lib" -o empqp_quickstart
 */

#include "empqp.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum {
    N_VAR = 2,
    M_INEQ = 5,
    P_PARAM = 2,
    N_QUERIES = 4
};

static int report_error(const char *step) {
    fprintf(stderr, "empQP error during %s: %s\n", step, empqp_last_error());
    return 1;
}

int main(void) {
    /* Quadratic objective: 0.5 * z^T H z + (c + F * theta)^T z */
    const double h[N_VAR * N_VAR] = {
        2.0, 0.3,
        0.3, 1.8
    };
    const double c[N_VAR] = {0.1, -0.1};
    const double f[N_VAR * P_PARAM] = {
        -1.5,  0.2,
        -0.2, -1.4
    };

    /* Constraints: |z0| <= 0.5, |z1| <= 0.4, and z0 + z1 <= 0.65 + 0.1 * theta0 */
    const double a[M_INEQ * N_VAR] = {
         1.0,  0.0,
        -1.0,  0.0,
         0.0,  1.0,
         0.0, -1.0,
         1.0,  1.0
    };
    const double b[M_INEQ] = {0.5, 0.5, 0.4, 0.4, 0.65};
    const double s[M_INEQ * P_PARAM] = {
        0.0, 0.0,
        0.0, 0.0,
        0.0, 0.0,
        0.0, 0.0,
        0.1, 0.0
    };
    const double lb_th[P_PARAM] = {-1.0, -1.0};
    const double ub_th[P_PARAM] = { 1.0,  1.0};

    const double queries[N_QUERIES * P_PARAM] = {
         0.05, -0.05,
         0.85,  0.10,
         0.55,  0.75,
        -0.90, -0.90
    };

    EmpqpProblem *prob = NULL;
    EmpqpSolution *sol = NULL;
    EmpqpEvaluator *eval = NULL;
    EmpqpSolveConfig cfg;
    EmpqpSolveStats stats;
    double z_out[N_QUERIES * N_VAR];
    uint32_t regions[N_QUERIES];
    int32_t statuses[N_QUERIES];
    size_t q = 0U;
    int exit_code = 0;

    /* 1. Build the dense parametric QP problem. */
    if (empqp_problem_new_dense_f64(
            (size_t)N_VAR, (size_t)M_INEQ, (size_t)P_PARAM,
            h, c, f, a, b, s,
            0U, NULL, NULL, NULL,
            lb_th, ub_th,
            0U, NULL, NULL,
            0U, NULL, NULL,
            &prob) != EMPQP_OK) {
        exit_code = report_error("problem creation");
        goto cleanup;
    }

    /* 2. Solve offline and run independent partition verification. */
    cfg = empqp_solve_config_default();
    cfg.threads = 2U;
    cfg.verify_flag = 1U;
    if (empqp_solve_offline(prob, &cfg, &stats, &sol) != EMPQP_OK) {
        exit_code = report_error("offline solve");
        goto cleanup;
    }

    printf("Solved %llu critical regions in %.2f ms (verified=%d, max KKT=%.2e)\n",
           (unsigned long long)stats.n_regions,
           stats.solve_time_secs * 1e3,
           (int)stats.verify_passed,
           stats.max_kkt_residual);

    /* 3. Build an explicit evaluator with online fallback and evaluate a batch. */
    if (empqp_evaluator_new(sol, prob, EMPQP_FALLBACK_ONLINE,
                            EMPQP_PRECISION_ADAPTIVE_EFT_106, &eval) != EMPQP_OK) {
        exit_code = report_error("evaluator creation");
        goto cleanup;
    }

    if (empqp_evaluator_eval_batch_f64(
            eval, queries, (size_t)N_QUERIES, 2U,
            z_out, regions, statuses, NULL) != EMPQP_OK) {
        exit_code = report_error("batch evaluation");
        goto cleanup;
    }

    for (q = 0U; q < (size_t)N_QUERIES; ++q) {
        const double *th = &queries[q * (size_t)P_PARAM];
        const double *z = &z_out[q * (size_t)N_VAR];
        printf("  theta=[%+.2f, %+.2f] -> region=%2u, status=%d, z*=[%+.4f, %+.4f]\n",
               th[0], th[1], (unsigned)regions[q], (int)statuses[q], z[0], z[1]);
    }

cleanup:
    empqp_evaluator_free(eval);
    empqp_solution_free(sol);
    empqp_problem_free(prob);
    return exit_code;
}
