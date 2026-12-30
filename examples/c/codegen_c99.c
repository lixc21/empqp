/*
 * empQP C99 Embedded Code Generation Example
 *
 * Solves a 3-variable, 2-parameter QP with an equality constraint and exports
 * two standalone, zero-malloc ISO C99 controllers:
 *   1. Full-vector float64 controller (bounding-box hierarchy index)
 *   2. Single-output float32 controller (decision-tree index, u_indices = {0})
 *
 * Pass an optional output directory on the command line to write the generated
 * .h and .c files to disk.
 *
 * Build with CMake:
 *   cargo build --release -p empqp-ffi
 *   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build && ctest --test-dir build --output-on-failure
 *
 * Build with pkg-config (after `cmake --install build --prefix ./stage`):
 *   export PKG_CONFIG_PATH="$PWD/stage/lib/pkgconfig"
 *   cc -std=c99 -O2 examples/c/codegen_c99.c $(pkg-config --cflags --libs empqp) \
 *     -Wl,-rpath,"$PWD/stage/lib" -o empqp_codegen
 */

#include "empqp.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum {
    N_VAR = 3,
    M_INEQ = 6,
    M_EQ = 1,
    P_PARAM = 2
};

static int report_error(const char *step) {
    fprintf(stderr, "empQP error during %s: %s\n", step, empqp_last_error());
    return 1;
}

int main(int argc, char **argv) {
    const char *out_dir = (argc >= 2) ? argv[1] : NULL;

    /* 3x3 positive-definite Hessian and parametric linear cost */
    const double h[N_VAR * N_VAR] = {
         2.4,  0.3, -0.1,
         0.3,  2.0,  0.2,
        -0.1,  0.2,  1.8
    };
    const double c[N_VAR] = {0.05, -0.05, 0.02};
    const double f[N_VAR * P_PARAM] = {
        -1.6,  0.2,
         0.1, -1.5,
        -0.4, -0.6
    };

    /* Box limits |z_i| <= 0.55 and one parametric equality constraint */
    const double a[M_INEQ * N_VAR] = {
         1.0,  0.0,  0.0,
        -1.0,  0.0,  0.0,
         0.0,  1.0,  0.0,
         0.0, -1.0,  0.0,
         0.0,  0.0,  1.0,
         0.0,  0.0, -1.0
    };
    const double b[M_INEQ] = {0.55, 0.55, 0.55, 0.55, 0.55, 0.55};
    const double a_eq[M_EQ * N_VAR] = {1.0, 0.5, -1.0};
    const double b_eq[M_EQ] = {0.0};
    const double s_eq[M_EQ * P_PARAM] = {0.15, -0.10};
    const double lb_th[P_PARAM] = {-1.0, -1.0};
    const double ub_th[P_PARAM] = { 1.0,  1.0};
    const size_t first_output[1] = {0U};

    EmpqpProblem *prob = NULL;
    EmpqpSolution *sol = NULL;
    EmpqpCodegenOutput *cg_bvh = NULL;
    EmpqpCodegenOutput *cg_tree = NULL;
    EmpqpSolveConfig scfg;
    EmpqpSolveStats stats;
    EmpqpCodegenOptions opts;
    EmpqpCodegenWcet rep_bvh;
    EmpqpCodegenWcet rep_tree;
    int exit_code = 0;

    /* 1. Build and solve the parametric QP offline with verification. */
    if (empqp_problem_new_dense_f64(
            (size_t)N_VAR, (size_t)M_INEQ, (size_t)P_PARAM,
            h, c, f, a, b, NULL,
            (size_t)M_EQ, a_eq, b_eq, s_eq,
            lb_th, ub_th,
            0U, NULL, NULL,
            0U, NULL, NULL,
            &prob) != EMPQP_OK) {
        exit_code = report_error("problem creation");
        goto cleanup;
    }

    scfg = empqp_solve_config_default();
    scfg.threads = 2U;
    scfg.verify_flag = 1U;
    if (empqp_solve_offline(prob, &scfg, &stats, &sol) != EMPQP_OK) {
        exit_code = report_error("offline solve");
        goto cleanup;
    }

    /* 2. Generate a full-vector float64 bounding-box controller. */
    opts = empqp_codegen_options_default();
    opts.index_mode = EMPQP_CODEGEN_INDEX_BVH;
    opts.scalar_type = EMPQP_CODEGEN_SCALAR_F64;
    if (empqp_solution_codegen_c99(sol, "demo_full_f64", &opts, NULL, 0U, &cg_bvh) != EMPQP_OK ||
        empqp_codegen_output_wcet(cg_bvh, &rep_bvh) != EMPQP_OK) {
        exit_code = report_error("float64 codegen");
        goto cleanup;
    }

    /* 3. Generate a compact single-output float32 decision-tree controller. */
    opts = empqp_codegen_options_default();
    opts.index_mode = EMPQP_CODEGEN_INDEX_TONDEL_OHDD;
    opts.scalar_type = EMPQP_CODEGEN_SCALAR_F32;
    if (empqp_solution_codegen_c99(sol, "demo_u0_f32", &opts, first_output, 1U, &cg_tree) != EMPQP_OK ||
        empqp_codegen_output_wcet(cg_tree, &rep_tree) != EMPQP_OK) {
        exit_code = report_error("float32 codegen");
        goto cleanup;
    }

    if (out_dir != NULL) {
        if (empqp_codegen_output_write_files(cg_bvh, out_dir) != EMPQP_OK ||
            empqp_codegen_output_write_files(cg_tree, out_dir) != EMPQP_OK) {
            exit_code = report_error("writing C99 files");
            goto cleanup;
        }
        printf("Wrote generated C99 controllers to %s\n", out_dir);
    }

    printf("Solved & verified %llu regions (max KKT=%.2e)\n",
           (unsigned long long)stats.n_regions, stats.max_kkt_residual);
    printf("  Bounding-box f64 (n_out=%llu): Flash=%llu B | Stack=%llu B | Worst-case=%llu FLOPs\n",
           (unsigned long long)rep_bvh.n_out,
           (unsigned long long)rep_bvh.flash_bytes_total,
           (unsigned long long)rep_bvh.stack_bytes_est,
           (unsigned long long)rep_bvh.worst_case_flops);
    printf("  Decision-tree f32 (n_out=%llu): Flash=%llu B | Stack=%llu B | Worst-case=%llu FLOPs\n",
           (unsigned long long)rep_tree.n_out,
           (unsigned long long)rep_tree.flash_bytes_total,
           (unsigned long long)rep_tree.stack_bytes_est,
           (unsigned long long)rep_tree.worst_case_flops);

    /*
     * Firmware status-handling pattern for generated <prefix>_eval():
     *   empqp_cg_status_t st = demo_u0_f32_eval(theta, u, &rid);
     *   if (st == EMPQP_CG_OK || st == EMPQP_CG_EXTRAPOLATED) {
     *       apply_actuator(u);
     *   } else if (st == EMPQP_CG_THIN) {
     *       // On tondel/bvh f32, THIN means theta sits within the 1e-5 facet band.
     *       // Acceptable with output_clip, or re-evaluate with an f64/backup law
     *       // when strict constraint satisfaction (< 1e-6) is required.
     *       apply_or_fallback_f64(theta, u);
     *   } else {
     *       // OUT_OF_DOMAIN (2), NOT_FOUND (3), ERR_NULL (-1): u is zero-filled.
     *       command_safe_stop();
     *   }
     */

cleanup:
    empqp_codegen_output_free(cg_tree);
    empqp_codegen_output_free(cg_bvh);
    empqp_solution_free(sol);
    empqp_problem_free(prob);
    return exit_code;
}
