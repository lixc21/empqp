/*
 * Strict C++17 consumer smoke and integration test for empqp-ffi (empqp.h).
 *
 * Verifies:
 *   1. Clean C++17 header inclusion (`extern "C"`) with zero warnings under
 *      g++/clang++ (`-std=c++17 -Wall -Wextra -Werror`) and MSVC (`/std:c++17 /W4 /WX`).
 *   2. Exact C ABI version and POD standard-layout struct sizes.
 *   3. Idiomatic C++17 RAII `std::unique_ptr` handle ownership and safe null frees.
 *   4. Error handling across invalid pointers, I/O errors, NaN/Inf inputs, zero dims,
 *      and thread-local `empqp_last_error()` diagnostics.
 *   5. End-to-end offline solve + integrated & standalone verification + aux payloads.
 *   6. Multi-threaded `std::thread` concurrent read-only queries on shared
 *      `const EmpqpEvaluator*` and `const EmpqpOnlineSolver*` handles.
 */

#include "empqp.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

static_assert(sizeof(EmpqpSolveConfig) == 64, "EmpqpSolveConfig ABI size mismatch");
static_assert(sizeof(EmpqpSolveStats) == 112, "EmpqpSolveStats ABI size mismatch");
static_assert(sizeof(EmpqpVerifyReport) == 80, "EmpqpVerifyReport ABI size mismatch");
static_assert(sizeof(EmpqpCodegenOptions) == 56, "EmpqpCodegenOptions ABI size mismatch");
static_assert(sizeof(EmpqpCodegenWcet) == 136, "EmpqpCodegenWcet ABI size mismatch");
static_assert(sizeof(EmpqpSolveConfigEx) == 72, "EmpqpSolveConfigEx ABI size mismatch");
static_assert(sizeof(EmpqpSolveStatsEx) == 448, "EmpqpSolveStatsEx ABI size mismatch");
static_assert(sizeof(EmpqpRegionCallbackView) == 16 + 8 * sizeof(std::size_t) + 8,
              "EmpqpRegionCallbackView ABI size mismatch");
static_assert(sizeof(EmpqpFairAuditReport) == 120, "EmpqpFairAuditReport ABI size mismatch");
static_assert(sizeof(EmpqpEvaluatorMemoryReport) == 112,
              "EmpqpEvaluatorMemoryReport ABI size mismatch");
static_assert(sizeof(EmpqpEvaluatorWcetBounds) == 120,
              "EmpqpEvaluatorWcetBounds ABI size mismatch");
static_assert(sizeof(EmpqpCertTreeConfig) == 48, "EmpqpCertTreeConfig ABI size mismatch");
static_assert(sizeof(EmpqpCertTreeReport) == 72, "EmpqpCertTreeReport ABI size mismatch");
static_assert(sizeof(EmpqpCertQueryStats) == 48, "EmpqpCertQueryStats ABI size mismatch");
static_assert(sizeof(EmpqpCertBatchSummary) == 64, "EmpqpCertBatchSummary ABI size mismatch");
static_assert(sizeof(EmpqpHybridMemoryReport) == 40, "EmpqpHybridMemoryReport ABI size mismatch");
static_assert(sizeof(EmpqpCodegenOptionsEx) == 88, "EmpqpCodegenOptionsEx ABI size mismatch");
static_assert(sizeof(EmpqpCodegenWcetEx) == 160, "EmpqpCodegenWcetEx ABI size mismatch");
static_assert(std::is_standard_layout_v<EmpqpSolveConfig>, "EmpqpSolveConfig must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpSolveStats>, "EmpqpSolveStats must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpVerifyReport>, "EmpqpVerifyReport must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCodegenOptions>, "EmpqpCodegenOptions must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCodegenWcet>, "EmpqpCodegenWcet must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpSolveConfigEx>, "EmpqpSolveConfigEx must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpSolveStatsEx>, "EmpqpSolveStatsEx must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpRegionCallbackView>, "EmpqpRegionCallbackView must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpFairAuditReport>, "EmpqpFairAuditReport must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpEvaluatorMemoryReport>, "EmpqpEvaluatorMemoryReport must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpEvaluatorWcetBounds>, "EmpqpEvaluatorWcetBounds must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCertTreeConfig>, "EmpqpCertTreeConfig must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCertTreeReport>, "EmpqpCertTreeReport must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCertQueryStats>, "EmpqpCertQueryStats must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCertBatchSummary>, "EmpqpCertBatchSummary must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpHybridMemoryReport>, "EmpqpHybridMemoryReport must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCodegenOptionsEx>, "EmpqpCodegenOptionsEx must be standard-layout");
static_assert(std::is_standard_layout_v<EmpqpCodegenWcetEx>, "EmpqpCodegenWcetEx must be standard-layout");

struct ProblemDeleter {
    void operator()(EmpqpProblem *p) const noexcept { empqp_problem_free(p); }
};
struct SolutionDeleter {
    void operator()(EmpqpSolution *p) const noexcept { empqp_solution_free(p); }
};
struct EvaluatorDeleter {
    void operator()(EmpqpEvaluator *p) const noexcept { empqp_evaluator_free(p); }
};
struct OnlineSolverDeleter {
    void operator()(EmpqpOnlineSolver *p) const noexcept { empqp_online_solver_free(p); }
};
struct CodegenOutputDeleter {
    void operator()(EmpqpCodegenOutput *p) const noexcept { empqp_codegen_output_free(p); }
};
struct CertTreeDeleter {
    void operator()(EmpqpCertTree *p) const noexcept { empqp_cert_tree_free(p); }
};
struct HybridDeleter {
    void operator()(EmpqpHybridEvaluator *p) const noexcept { empqp_hybrid_free(p); }
};

using ProblemPtr = std::unique_ptr<EmpqpProblem, ProblemDeleter>;
using SolutionPtr = std::unique_ptr<EmpqpSolution, SolutionDeleter>;
using EvaluatorPtr = std::unique_ptr<EmpqpEvaluator, EvaluatorDeleter>;
using OnlineSolverPtr = std::unique_ptr<EmpqpOnlineSolver, OnlineSolverDeleter>;
using CodegenOutputPtr = std::unique_ptr<EmpqpCodegenOutput, CodegenOutputDeleter>;
using CertTreePtr = std::unique_ptr<EmpqpCertTree, CertTreeDeleter>;
using HybridPtr = std::unique_ptr<EmpqpHybridEvaluator, HybridDeleter>;

bool check_cond(bool cond, const char *msg, int line) {
    if (!cond) {
        const char *err = empqp_last_error();
        std::fprintf(stderr, "FAIL [cpp_api_smoke.cpp:%d]: %s (last_error=\"%s\")\n",
                     line, msg, err ? err : "");
        return false;
    }
    return true;
}

#define CHECK(cond, msg)                         \
    do {                                         \
        if (!check_cond((cond), (msg), __LINE__)) { \
            return 1;                            \
        }                                        \
    } while (0)

int test_error_and_null_paths() {
    // Null frees must be safe no-ops (also exercised by empty unique_ptr destruction).
    empqp_problem_free(nullptr);
    empqp_solution_free(nullptr);
    empqp_evaluator_free(nullptr);
    empqp_online_solver_free(nullptr);
    empqp_codegen_output_free(nullptr);
    empqp_cert_tree_free(nullptr);
    empqp_hybrid_free(nullptr);

    CHECK(empqp_abi_version() == EMPQP_ABI_VERSION, "ABI version mismatch");
    CHECK(EMPQP_ABI_VERSION == EMPQP_ABI_VERSION_1_1, "ABI version v1.1 macro mismatch");
    CHECK(EMPQP_ABI_VERSION_1_0 == 0x00010000U, "ABI version v1.0 macro mismatch");

    EmpqpProblem *raw_prob = nullptr;
    CHECK(empqp_problem_load_file(nullptr, &raw_prob) == EMPQP_ERR_NULL,
          "load_file(nullptr) must return EMPQP_ERR_NULL");
    CHECK(std::strlen(empqp_last_error()) > 0, "last_error must be non-empty after NULL error");

    CHECK(empqp_problem_load_file("/nonexistent_empqp_cpp_smoke.mpqpbin", &raw_prob) == EMPQP_ERR_IO,
          "missing file must return EMPQP_ERR_IO");
    CHECK(raw_prob == nullptr, "out_prob must be null after load failure");

    const std::array<double, 2> lb{-1.0, -1.0};
    const std::array<double, 2> ub{1.0, 1.0};
    const std::array<double, 2> a_ok{1.0, 0.0};
    const std::array<double, 1> b_ok{1.0};

    // Zero dimensions must be rejected.
    CHECK(empqp_problem_new_dense_f64(
              0U, 0U, 2U, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              0U, nullptr, nullptr, nullptr, lb.data(), ub.data(),
              0U, nullptr, nullptr, 0U, nullptr, nullptr, &raw_prob) == EMPQP_ERR_INVALID_ARG,
          "n == 0 must return EMPQP_ERR_INVALID_ARG");
    CHECK(raw_prob == nullptr, "out_prob must remain null on n == 0");

    CHECK(empqp_problem_new_dense_f64(
              2U, 1U, 0U, nullptr, nullptr, nullptr, a_ok.data(), b_ok.data(), nullptr,
              0U, nullptr, nullptr, nullptr, lb.data(), ub.data(),
              0U, nullptr, nullptr, 0U, nullptr, nullptr, &raw_prob) == EMPQP_ERR_INVALID_ARG,
          "p == 0 must return EMPQP_ERR_INVALID_ARG");

    // NaN / Inf in H must be rejected.
    std::array<double, 4> h_bad{2.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN()};
    CHECK(empqp_problem_new_dense_f64(
              2U, 1U, 2U, h_bad.data(), nullptr, nullptr, a_ok.data(), b_ok.data(), nullptr,
              0U, nullptr, nullptr, nullptr, lb.data(), ub.data(),
              0U, nullptr, nullptr, 0U, nullptr, nullptr, &raw_prob) == EMPQP_ERR_INVALID_ARG,
          "NaN in H must return EMPQP_ERR_INVALID_ARG");

    h_bad[3] = std::numeric_limits<double>::infinity();
    CHECK(empqp_problem_new_dense_f64(
              2U, 1U, 2U, h_bad.data(), nullptr, nullptr, a_ok.data(), b_ok.data(), nullptr,
              0U, nullptr, nullptr, nullptr, lb.data(), ub.data(),
              0U, nullptr, nullptr, 0U, nullptr, nullptr, &raw_prob) == EMPQP_ERR_INVALID_ARG,
          "Inf in H must return EMPQP_ERR_INVALID_ARG");

    // Null handle guards across solve, verify, evaluator, and online solver.
    EmpqpSolution *raw_sol = nullptr;
    EmpqpEvaluator *raw_eval = nullptr;
    EmpqpOnlineSolver *raw_online = nullptr;
    EmpqpVerifyReport rep{};
    std::array<double, 2> th{0.0, 0.0};
    std::array<double, 2> z{0.0, 0.0};

    CHECK(empqp_solve_offline(nullptr, nullptr, nullptr, &raw_sol) == EMPQP_ERR_NULL,
          "solve_offline(nullptr) must fail");
    CHECK(empqp_verify_solution(nullptr, nullptr, 1U, &rep) == EMPQP_ERR_NULL,
          "verify_solution(nullptr) must fail");
    CHECK(empqp_evaluator_new(nullptr, nullptr, EMPQP_FALLBACK_EXPLICIT_ONLY,
                              EMPQP_PRECISION_ADAPTIVE_EFT_106, &raw_eval) == EMPQP_ERR_NULL,
          "evaluator_new(nullptr) must fail");
    CHECK(empqp_evaluator_eval_single_f64(nullptr, th.data(), z.data(), nullptr, nullptr) ==
              EMPQP_ERR_NULL,
          "eval_single(nullptr) must fail");
    CHECK(empqp_online_solver_new(nullptr, &raw_online) == EMPQP_ERR_NULL,
          "online_solver_new(nullptr) must fail");
    CHECK(empqp_online_solver_solve_f64(nullptr, th.data(), z.data(), nullptr, nullptr) ==
              EMPQP_ERR_NULL,
          "online_solver_solve(nullptr) must fail");

    return 0;
}

}  // namespace

int main() {
    if (test_error_and_null_paths() != 0) {
        return 1;
    }

    // Strictly convex 3-var, 2-param dense mpQP with equality, polyhedral Theta, and output map.
    static constexpr std::size_t kN = 3;
    static constexpr std::size_t kMIneq = 7;
    static constexpr std::size_t kMEq = 1;
    static constexpr std::size_t kP = 2;
    static constexpr std::size_t kMTh = 2;
    static constexpr std::size_t kNy = 1;

    const std::array<double, kN * kN> h{
        3.0,  0.6, -0.2,
        0.6,  2.5,  0.4,
       -0.2,  0.4,  2.0
    };
    const std::array<double, kN> c{0.1, -0.15, 0.05};
    const std::array<double, kN * kP> f{
       -2.2,  0.3,
        0.4, -2.0,
       -0.5, -0.6
    };
    const std::array<double, kMIneq * kN> a{
        1.0,  0.0,  0.0,
       -1.0,  0.0,  0.0,
        0.0,  1.0,  0.0,
        0.0, -1.0,  0.0,
        0.0,  0.0,  1.0,
        0.0,  0.0, -1.0,
        1.0,  1.0,  0.5
    };
    const std::array<double, kMIneq> b{1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.1};
    const std::array<double, kMIneq * kP> s{
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.0,  0.0,
        0.15, -0.10
    };
    const std::array<double, kMEq * kN> a_eq{0.5, -0.5, 1.0};
    const std::array<double, kMEq> b_eq{0.0};
    const std::array<double, kMEq * kP> s_eq{0.2, 0.1};
    const std::array<double, kP> lb_th{-1.5, -1.5};
    const std::array<double, kP> ub_th{1.5, 1.5};
    const std::array<double, kMTh * kP> g_th{
        1.0,  1.0,
       -1.0, -1.0
    };
    const std::array<double, kMTh> h_th{2.0, 2.0};
    const std::array<double, kNy * kN> u_map_c{1.0, 0.0, 0.0};
    const std::array<double, kNy> u_map_d{0.25};

    EmpqpProblem *raw_prob = nullptr;
    CHECK(empqp_problem_new_dense_f64(
              kN, kMIneq, kP, h.data(), c.data(), f.data(), a.data(), b.data(), s.data(),
              kMEq, a_eq.data(), b_eq.data(), s_eq.data(),
              lb_th.data(), ub_th.data(), kMTh, g_th.data(), h_th.data(),
              kNy, u_map_c.data(), u_map_d.data(), &raw_prob) == EMPQP_OK,
          "empqp_problem_new_dense_f64 failed");
    ProblemPtr prob(raw_prob);

    std::size_t dn = 0, dm = 0, dp = 0, dmeq = 0, dmth = 0, dny = 0;
    CHECK(empqp_problem_dims(prob.get(), &dn, &dm, &dp, &dmeq, &dmth, &dny) == EMPQP_OK,
          "empqp_problem_dims failed");
    CHECK(dn == kN && dm == kMIneq + kMEq && dp == kP && dmeq == kMEq && dmth == kMTh && dny == kNy,
          "problem dimensions mismatch");

    // Non-zero reserved_flags rejected.
    EmpqpSolveConfig cfg = empqp_solve_config_default();
    cfg.reserved_flags = 1U;
    EmpqpSolveStats stats{};
    EmpqpSolution *raw_sol = nullptr;
    CHECK(empqp_solve_offline(prob.get(), &cfg, &stats, &raw_sol) == EMPQP_ERR_INVALID_ARG,
          "non-zero reserved_flags must be rejected");
    CHECK(raw_sol == nullptr, "raw_sol must remain null on invalid config");

    // Offline solve with integrated verification, duals, and value function.
    cfg = empqp_solve_config_default();
    cfg.threads = 2U;
    cfg.verify_flag = 1U;
    cfg.compute_duals = 1U;
    cfg.compute_value_fn = 1U;
    CHECK(empqp_solve_offline(prob.get(), &cfg, &stats, &raw_sol) == EMPQP_OK,
          "empqp_solve_offline failed");
    SolutionPtr sol(raw_sol);

    CHECK(stats.solve_status == EMPQP_SOLVE_STATUS_SOLVED, "solve_status != SOLVED");
    CHECK(stats.problem_class == EMPQP_CLASS_STRICT_CONVEX_QP, "problem_class mismatch");
    CHECK(stats.verify_passed == 1 && stats.verify_status == EMPQP_VERIFY_PASS,
          "integrated verify did not pass");
    CHECK(stats.n_regions >= 5U, "expected >= 5 regions");
    CHECK(stats.inward_probes == 0U && stats.zero_vol_expanded == 0U, "hard invariants violated");

    // Standalone verification.
    EmpqpVerifyReport vrep{};
    CHECK(empqp_verify_solution(prob.get(), sol.get(), 2U, &vrep) == EMPQP_OK,
          "empqp_verify_solution failed");
    CHECK(vrep.passed == 1 && vrep.status == EMPQP_VERIFY_PASS, "standalone verify failed");
    CHECK(vrep.structural_errors == 0U && vrep.kkt_failures == 0U &&
              vrep.overlap_errors == 0U && vrep.true_gaps == 0U && vrep.unresolved_gaps == 0U,
          "standalone verify reported nonzero error counters");
    CHECK(vrep.max_kkt_err <= 1e-9, "standalone verify max_kkt_err > 1e-9");

    // Auxiliary payload getters.
    std::uint32_t aux_flags = 0U;
    CHECK(empqp_solution_aux_flags(sol.get(), &aux_flags) == EMPQP_OK, "aux_flags failed");
    constexpr std::uint32_t kExpectedFlags = EMPQP_SOL_HAS_PRIMAL_LAWS | EMPQP_SOL_HAS_DUALS |
                                             EMPQP_SOL_HAS_VALUE_FN | EMPQP_SOL_HAS_OUTPUT_MAP;
    CHECK((aux_flags & kExpectedFlags) == kExpectedFlags, "missing expected aux flags");

    std::array<double, kN * kP> fz0{};
    std::array<double, kN> gz0{};
    std::array<double, kNy * kP> fy0{};
    std::array<double, kNy> gy0{};
    std::array<double, kP * kP> val_q{};
    std::array<double, kP> val_c{};
    double val_d = 0.0;
    CHECK(empqp_solution_get_region_law_f64(sol.get(), 0U, fz0.data(), gz0.data()) == EMPQP_OK,
          "get_region_law failed");
    CHECK(empqp_solution_get_region_output_law_f64(sol.get(), 0U, fy0.data(), gy0.data()) == EMPQP_OK,
          "get_region_output_law failed");
    CHECK(std::fabs(fy0[0] - fz0[0]) < 1e-12 && std::fabs(fy0[1] - fz0[1]) < 1e-12 &&
              std::fabs(gy0[0] - (gz0[0] + 0.25)) < 1e-12,
          "output law projection mismatch");
    CHECK(empqp_solution_get_region_value_fn_f64(sol.get(), 0U, val_q.data(), val_c.data(), &val_d) ==
              EMPQP_OK,
          "get_region_value_fn failed");
    CHECK(std::isfinite(val_d) && std::isfinite(val_q[0]), "value_fn not finite");

    // Out-of-range region_idx returns EMPQP_ERR_INVALID_ARG.
    CHECK(empqp_solution_get_region_law_f64(sol.get(), stats.n_regions, fz0.data(), gz0.data()) ==
              EMPQP_ERR_INVALID_ARG,
          "out-of-range region_idx must fail");

    // Construct shared read-only Evaluator (explicit-only + online-fallback) and OnlineSolver.
    EmpqpEvaluator *raw_eval = nullptr;
    EmpqpEvaluator *raw_eval_strict = nullptr;
    EmpqpOnlineSolver *raw_online = nullptr;
    CHECK(empqp_evaluator_new(sol.get(), prob.get(), EMPQP_FALLBACK_ONLINE,
                              EMPQP_PRECISION_ADAPTIVE_EFT_106, &raw_eval) == EMPQP_OK,
          "empqp_evaluator_new (online) failed");
    CHECK(empqp_evaluator_new(sol.get(), nullptr, EMPQP_FALLBACK_EXPLICIT_ONLY,
                              EMPQP_PRECISION_ADAPTIVE_EFT_106, &raw_eval_strict) == EMPQP_OK,
          "empqp_evaluator_new (strict) failed");
    CHECK(empqp_online_solver_new(prob.get(), &raw_online) == EMPQP_OK,
          "empqp_online_solver_new failed");
    EvaluatorPtr eval(raw_eval);
    EvaluatorPtr eval_strict(raw_eval_strict);
    OnlineSolverPtr online(raw_online);

    // Concurrent C++17 std::thread read-only queries + thread-local error isolation.
    static constexpr std::size_t kThreads = 4;
    static constexpr std::size_t kStepsPerThread = 64;
    std::atomic<int> worker_failure{0};
    std::array<double, kThreads> thread_max_diff{};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (std::size_t tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            double local_max_diff = 0.0;
            std::vector<double> batch_th;
            batch_th.reserve(kStepsPerThread * kP);

            for (std::size_t step = 0; step < kStepsPerThread; ++step) {
                const double t0 = -0.9 + 0.025 * static_cast<double>((tid * 13U + step) % 64U);
                const double t1 = 0.8 - 0.02 * static_cast<double>((tid * 7U + step) % 64U);
                const std::array<double, kP> th{t0, t1};
                batch_th.push_back(t0);
                batch_th.push_back(t1);

                std::array<double, kN> ze{};
                std::array<double, kN> zo{};
                double obj = 0.0;
                std::uint32_t rid = EMPQP_REGION_NONE;
                std::int32_t ste = -1;
                std::int32_t sto = -1;

                if (empqp_evaluator_eval_single_f64(eval.get(), th.data(), ze.data(), &rid, &ste) !=
                        EMPQP_OK ||
                    empqp_online_solver_solve_f64(online.get(), th.data(), zo.data(), &obj, &sto) !=
                        EMPQP_OK) {
                    worker_failure.store(1);
                    return;
                }
                if (ste != EMPQP_EVAL_HIT_EXPLICIT || rid == EMPQP_REGION_NONE ||
                    sto != EMPQP_ONLINE_OPTIMAL || !std::isfinite(obj)) {
                    worker_failure.store(2);
                    return;
                }
                for (std::size_t i = 0; i < kN; ++i) {
                    const double diff = std::fabs(ze[i] - zo[i]);
                    if (diff > local_max_diff) {
                        local_max_diff = diff;
                    }
                    if (diff >= 1e-10) {
                        worker_failure.store(3);
                        return;
                    }
                }
            }

            // Batch query with exact F_z Jacobian on the same shared evaluator.
            std::vector<double> z_batch(kStepsPerThread * kN, 0.0);
            std::vector<std::uint32_t> reg_batch(kStepsPerThread, EMPQP_REGION_NONE);
            std::vector<std::int32_t> st_batch(kStepsPerThread, -1);
            std::vector<double> fz_batch(kStepsPerThread * kN * kP, 0.0);
            if (empqp_evaluator_eval_batch_f64(
                    eval.get(), batch_th.data(), kStepsPerThread, 1U,
                    z_batch.data(), reg_batch.data(), st_batch.data(), fz_batch.data()) != EMPQP_OK) {
                worker_failure.store(4);
                return;
            }
            for (std::size_t q = 0; q < kStepsPerThread; ++q) {
                if (st_batch[q] != EMPQP_EVAL_HIT_EXPLICIT || reg_batch[q] == EMPQP_REGION_NONE) {
                    worker_failure.store(5);
                    return;
                }
                for (std::size_t k = 0; k < kN * kP; ++k) {
                    if (!std::isfinite(fz_batch[q * kN * kP + k])) {
                        worker_failure.store(6);
                        return;
                    }
                }
            }

            // Out-of-domain query on strict evaluator.
            const std::array<double, kP> ood{5.0, -5.0};
            std::array<double, kN> z_ood{};
            std::uint32_t rid_ood = 0U;
            std::int32_t st_ood = -1;
            if (empqp_evaluator_eval_single_f64(
                    eval_strict.get(), ood.data(), z_ood.data(), &rid_ood, &st_ood) != EMPQP_OK ||
                st_ood != EMPQP_EVAL_OUT_OF_DOMAIN || rid_ood != EMPQP_REGION_NONE) {
                worker_failure.store(7);
                return;
            }

            // Thread-local error isolation: trigger NaN error on thread 0 without affecting others.
            if (tid == 0U) {
                const std::array<double, kP> bad_th{std::numeric_limits<double>::quiet_NaN(), 0.0};
                std::array<double, kN> z_tmp{};
                if (empqp_evaluator_eval_single_f64(
                        eval.get(), bad_th.data(), z_tmp.data(), nullptr, nullptr) !=
                        EMPQP_ERR_INVALID_ARG ||
                    std::strlen(empqp_last_error()) == 0U) {
                    worker_failure.store(8);
                    return;
                }
            }

            thread_max_diff[tid] = local_max_diff;
        });
    }

    for (auto &t : workers) {
        t.join();
    }
    CHECK(worker_failure.load() == 0, "concurrent C++17 worker failed");

    double max_online_diff = 0.0;
    for (double d : thread_max_diff) {
        if (d > max_online_diff) {
            max_online_diff = d;
        }
    }

    // Embedded C99 codegen RAII verification.
    {
        EmpqpCodegenOptions cg_opts = empqp_codegen_options_default();
        cg_opts.index_mode = EMPQP_CODEGEN_INDEX_TONDEL_OHDD;
        cg_opts.scalar_type = EMPQP_CODEGEN_SCALAR_F64;
        const std::array<std::size_t, 1> u0{0U};
        EmpqpCodegenOutput *raw_cg = nullptr;
        CHECK(empqp_solution_codegen_c99(
                  sol.get(), "cpp_ohdd_ctrl", &cg_opts, u0.data(), u0.size(), &raw_cg) == EMPQP_OK,
              "C++17 codegen_c99 failed");
        CodegenOutputPtr cg(raw_cg);
        const char *hdr = nullptr;
        const char *src = nullptr;
        std::size_t hdr_len = 0U;
        std::size_t src_len = 0U;
        EmpqpCodegenWcet wcet{};
        CHECK(empqp_codegen_output_header(cg.get(), &hdr, &hdr_len) == EMPQP_OK, "codegen header");
        CHECK(empqp_codegen_output_source(cg.get(), &src, &src_len) == EMPQP_OK, "codegen source");
        CHECK(empqp_codegen_output_wcet(cg.get(), &wcet) == EMPQP_OK, "codegen wcet");
        CHECK(hdr != nullptr && std::strlen(hdr) == hdr_len && src != nullptr &&
                  std::strlen(src) == src_len,
              "codegen buffers valid");
        CHECK(wcet.index_mode == EMPQP_CODEGEN_INDEX_TONDEL_OHDD && wcet.n_out == 1U &&
                  wcet.n_regions == stats.n_regions && wcet.flash_bytes_total > 0U,
              "codegen wcet valid");
    }

    // ABI v1.1 C++17 RAII smoke checks (CertTree, Hybrid, EvaluatorEx, OnlineBatch, CodegenEx, FairAudit).
    {
        EmpqpCertTreeConfig ct_cfg = empqp_cert_tree_config_default();
        ct_cfg.max_leaves = 1024U;
        ct_cfg.n_threads = 1U;
        EmpqpCertTree *raw_ct = nullptr;
        CHECK(empqp_cert_tree_new(prob.get(), &ct_cfg, &raw_ct) == EMPQP_OK,
              "C++17 cert_tree_new failed");
        CertTreePtr ct(raw_ct);
        EmpqpCertTreeReport ct_rep{};
        CHECK(empqp_cert_tree_report(ct.get(), &ct_rep) == EMPQP_OK && ct_rep.all_certified == 1,
              "C++17 cert_tree_report failed");
        const std::array<double, kP> qpt{0.1, -0.2};
        std::array<double, kN> zct{};
        EmpqpCertQueryStats qs{};
        std::int32_t ok_ct = 0;
        CHECK(empqp_cert_tree_eval_single_f64(ct.get(), qpt.data(), zct.data(), &ok_ct, &qs) ==
                  EMPQP_OK &&
                  ok_ct == 1 && qs.kkt_res <= 1e-9,
              "C++17 cert_tree_eval_single failed");

        EmpqpHybridEvaluator *raw_hyb = nullptr;
        CHECK(empqp_hybrid_new(sol.get(), prob.get(), 3U, EMPQP_TOPK_CROSS_EXACT,
                               EMPQP_PRECISION_ADAPTIVE_EFT_106, &raw_hyb) == EMPQP_OK,
              "C++17 hybrid_new failed");
        HybridPtr hyb(raw_hyb);
        EmpqpHybridMemoryReport hmem{};
        CHECK(empqp_hybrid_memory_report(hyb.get(), &hmem) == EMPQP_OK && hmem.top_k_regions == 3U,
              "C++17 hybrid_memory_report failed");

        EmpqpEvaluator *raw_ev_ex = nullptr;
        CHECK(empqp_evaluator_new_ex(sol.get(), prob.get(), EMPQP_FALLBACK_ONLINE,
                                     EMPQP_PRECISION_ADAPTIVE_EFT_106, EMPQP_INDEX_ULTRA_SLIM,
                                     0.0, 1U, &raw_ev_ex) == EMPQP_OK,
              "C++17 evaluator_new_ex failed");
        EvaluatorPtr ev_ex(raw_ev_ex);
        EmpqpEvaluatorMemoryReport emem{};
        EmpqpEvaluatorWcetBounds ewcet{};
        CHECK(empqp_evaluator_memory_report(ev_ex.get(), &emem) == EMPQP_OK && emem.total_bytes > 0U,
              "C++17 evaluator_memory_report failed");
        CHECK(empqp_evaluator_wcet_bounds(ev_ex.get(), &ewcet) == EMPQP_OK &&
                  ewcet.index_mode == EMPQP_INDEX_ULTRA_SLIM,
              "C++17 evaluator_wcet_bounds failed");

        EmpqpFairAuditReport fa{};
        CHECK(empqp_fair_audit(prob.get(), sol.get(), sol.get(), 1U, &fa) == EMPQP_OK &&
                  fa.strict_status == EMPQP_AUDIT_PASS && fa.has_tier_b == 1,
              "C++17 fair_audit failed");

        EmpqpCodegenOptionsEx cg_ex = empqp_codegen_options_ex_default();
        cg_ex.single_header = 1U;
        EmpqpCodegenOutput *raw_cg_ex = nullptr;
        CHECK(empqp_solution_codegen_c99_ex(sol.get(), "cpp_fast_ctrl", &cg_ex, nullptr, 0U,
                                            nullptr, nullptr, &raw_cg_ex) == EMPQP_OK,
              "C++17 codegen_c99_ex failed");
        CodegenOutputPtr cg_ex_ptr(raw_cg_ex);
        EmpqpCodegenWcetEx wex{};
        CHECK(empqp_codegen_output_wcet_ex(cg_ex_ptr.get(), &wex) == EMPQP_OK &&
                  wex.index_mode == EMPQP_CODEGEN_INDEX_FAST_BST,
              "C++17 codegen_output_wcet_ex failed");
    }

    std::printf("CPP17_SMOKE_PASS regions=%llu threads=%zu queries=%zu "
                "max_online_diff=%.3e max_kkt_err=%.3e\n",
                static_cast<unsigned long long>(stats.n_regions),
                kThreads,
                kThreads * kStepsPerThread,
                max_online_diff,
                vrep.max_kkt_err);
    return 0;
}
