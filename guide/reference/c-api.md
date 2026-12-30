# C99 FFI API Reference (`empqp.h`)

The canonical header is [`crates/empqp-ffi/include/empqp.h`](https://github.com/lixc21/empqp/blob/main/crates/empqp-ffi/include/empqp.h) (package release `1.0.3`, C ABI `v1.1` / `0x00010001` — 100% binary backward compatible with `v1.0` / `0x00010000`; package and ABI version numbers evolve independently). Every function catches Rust panics internally and returns `EMPQP_OK (0)` on success or a negative `int32_t` error code.

---

## 1. Conventions, Thread Safety & Error Codes

- **Layout:** Dense matrices are row-major IEEE-754 `double` arrays. Non-symmetric `H` is symmetrized as $\frac{1}{2}(H + H^\top)$.
- **Errors:** On any negative return code, call `const char *empqp_last_error(void)` on the same thread for a NUL-terminated UTF-8 message (TLS-isolated; never returns `NULL`).
- **ABI check:** Verify `(empqp_abi_version() >> 16) == (EMPQP_ABI_VERSION >> 16)` at startup.
- **Memory & threads:** Every `empqp_*_free(NULL)` is a safe no-op. Immutable handles (`EmpqpEvaluator`, `EmpqpOnlineSolver`, `EmpqpCertTree`, `EmpqpHybridEvaluator`) support concurrent read-only queries across threads; never free or mutate (`empqp_problem_set_output_map`) a handle concurrently with other operations on the same handle.

| Constant | Value | Meaning |
|---|---:|---|
| `EMPQP_OK` | `0` | Success |
| `EMPQP_ERR_NULL` | `-1` | Required pointer argument was `NULL` |
| `EMPQP_ERR_INVALID_ARG` | `-2` | Invalid dimension, enum, non-finite float, aliased I/O buffers, or out-of-range index |
| `EMPQP_ERR_SOLVE_FAILED` | `-3` | Solve ended non-`Solved` or verification failed (inspect `stats_out`) |
| `EMPQP_ERR_IO` | `-4` | File I/O error or CRC32 / format mismatch |
| `EMPQP_ERR_PANIC` | `-5` | Internal panic caught at FFI boundary |
| `EMPQP_ERR_UNSUPPORTED` | `-6` | Operation unsupported for this handle / configuration |
| `EMPQP_ERR_OUT_OF_MEMORY` | `-7` | Memory limit exceeded |

---

## 2. Entry Points by Area

Opaque handles: `EmpqpProblem`, `EmpqpSolution`, `EmpqpEvaluator`, `EmpqpOnlineSolver`, `EmpqpCodegenOutput`, `EmpqpCertTree`, and `EmpqpHybridEvaluator`. Full v1.0 and v1.1 POD struct layouts are documented inline in `empqp.h`.

| Area | Functions |
|---|---|
| **Diagnostics** | `empqp_abi_version`, `empqp_last_error` |
| **Problem** | `empqp_problem_new_dense_f64` (`h = NULL` for mpLP), `empqp_problem_load_file`, `empqp_problem_save_file`, `empqp_problem_dims` (`m = m_ineq + m_eq`), `empqp_problem_set_output_map`, `empqp_problem_free` |
| **Solve, Stream & Audit** | `empqp_solve_config_default`, `empqp_solve_offline`, `empqp_solve_config_ex_default`, `empqp_solve_offline_ex`, `empqp_solve_stream`, `empqp_verify_solution`, `empqp_verify_solution_ex`, `empqp_fair_audit` (`ext_sol_opt == NULL` self-audits `emp_sol`) |
| **Solution I/O & Geometry** | `empqp_solution_save_file`, `empqp_solution_load_file`, `empqp_solution_num_regions`, `empqp_solution_dims`, `empqp_solution_aux_flags`, `empqp_solution_domain_normalization`, `empqp_solution_get_region_{halfspaces_f64,cheb_ball_f64,active_set,flags,law_f64,output_law_f64,duals_f64,value_fn_f64}`, `empqp_solution_copy_all_geometry_f64`, `empqp_solution_free` |
| **CPU Evaluation** | `empqp_evaluator_new`, `empqp_evaluator_new_ex`, `empqp_evaluator_dims`, `empqp_evaluator_memory_report`, `empqp_evaluator_wcet_bounds`, `empqp_evaluator_eval_{single,batch}_f64`, `empqp_evaluator_free` |
| **CertTree & Hybrid** | `empqp_cert_tree_config_default`, `empqp_cert_tree_{new,dims,report,eval_single_f64,eval_batch_f64,free}`, `empqp_hybrid_{new,dims,memory_report,eval_single_f64,eval_batch_f64,eval_trajectory_f64,free}` |
| **Direct Online Solver** | `empqp_online_solver_{new,dims,solve_f64,solve_batch_f64,free}` |
| **Embedded C99 Export** | `empqp_codegen_options{,_ex}_default`, `empqp_solution_codegen_c99{,_ex}`, `empqp_codegen_output_{header,source,wcet,wcet_ex,write_files,free}` |

### Minimal Embedded C99 Export Pattern

```c
EmpqpCodegenOptionsEx opts = empqp_codegen_options_ex_default();
opts.index_mode      = EMPQP_CODEGEN_INDEX_FAST_BST; /* default; or TONDEL_OHDD / BVH */
opts.boundary_policy = EMPQP_CODEGEN_BOUNDARY_AUTO;  /* AUTO / STRICT / EXTRAPOLATE / CLAMP_DOMAIN */
opts.scalar_type     = EMPQP_CODEGEN_SCALAR_F64;     /* or EMPQP_CODEGEN_SCALAR_F32 */

size_t u0_idx[1] = {0};
EmpqpCodegenOutput *cg = NULL;
if (empqp_solution_codegen_c99_ex(sol, "mpc_ctrl", &opts, u0_idx, 1, NULL, NULL, &cg) == EMPQP_OK) {
    EmpqpCodegenWcetEx wcet;
    empqp_codegen_output_wcet_ex(cg, &wcet);
    empqp_codegen_output_write_files(cg, "./gen_c");
    empqp_codegen_output_free(cg);
}
```

See runnable examples in [`examples/c/quickstart.c`](https://github.com/lixc21/empqp/blob/main/examples/c/quickstart.c) and [`examples/c/codegen_c99.c`](https://github.com/lixc21/empqp/blob/main/examples/c/codegen_c99.c).

---

## 3. Key Contract Notes

| Area | Contract |
|---|---|
| **Total constraints `m`** | `empqp_problem_dims` reports `m = m_ineq + m_eq`. Allocate `active_mask_out_opt` of length `n_batch * m` (active inequalities `[0..m_ineq-1]` = `1`; equality slots `[m_ineq..m-1]` = `0`). |
| **Value function** | `empqp_solution_get_region_value_fn_f64` returns `(Q[p*p], c[p], d)` for $V^*(\theta) = \frac{1}{2}\theta^\top Q \theta + c^\top \theta + d$. |
| **Halfspaces, active set & duals** | Halfspaces satisfy $A_{\text{orig}} \theta \le b_{\text{orig}}$. `active_set` holds active inequality indices (`0..m_ineq-1`); `duals` has `n_active + m_eq` rows (active inequalities `0..m_ineq-1` followed by all `m_eq` equalities indexed `m_ineq..m-1`). `empqp_problem_set_output_map(prob, 0, NULL, NULL)` clears any attached output map. |
| **`EMPQP_SINK_LIPSCHITZ` & `BOUNDARY`** | Valid on `empqp_solve_offline_ex` (not v1.0 `empqp_solve_offline`). In `COUNT_ONLY`/`LIPSCHITZ`, `sol_out` is optional (`*sol_out = NULL`); in `BOUNDARY`, `sol_out` is optional and, if non-NULL on success, returns a geometry-only `EmpqpSolution*` (`has_primal_laws=0`) that must be freed with `empqp_solution_free()`. In `LIPSCHITZ`, whenever $\ge 1$ region is observed (even if `lipschitz_worst_region_idx == UINT64_MAX` on `TIME_LIMIT`/`MEMORY_LIMIT`), `lip_worst_center_out_opt[p]` is all-finite and `lip_worst_active_*` holds the worst active set; when 0 regions are observed, `lip_worst_center_out_opt` is filled with `NAN` and length `0`. |
| **`verify` & `empqp_fair_audit`** | Standalone `empqp_verify_solution*` and `empqp_fair_audit` return `EMPQP_OK` whenever the check finishes (even on `FAIL`) — always inspect `report->passed` / `report->strict_status`. In `empqp_fair_audit`, `ext_sol_opt == NULL` self-audits `emp_sol`; dimension mismatch or `--no-laws` (`n_regions > 0`) returns `EMPQP_ERR_INVALID_ARG`. |
| **`EmpqpHybridEvaluator`** | `status_out_opt` uses `EMPQP_EVAL_*` codes (distinct from `path_out_opt` using `EMPQP_HYBRID_*`); `obj_out_opt` is `+INFINITY` on `EMPQP_HYBRID_EXPLICIT_HIT`. Points outside `[lb_th, ub_th]` or `G_th` return `EMPQP_EVAL_OUT_OF_DOMAIN` before fallback. |
| **Online & CertTree domain** | `EmpqpOnlineSolver` and `EmpqpCertTree` solve any feasible $\theta$ without clipping to `[lb_th, ub_th]` or `G_th`. |
| **Evaluator memory & fallback** | `EmpqpEvaluator` rejects points outside `[lb_th, ub_th]` or `G_th` with `EMPQP_EVAL_OUT_OF_DOMAIN` before any fallback. `EMPQP_FALLBACK_ONLINE` caps explicit hits at `1e-12` slack so skipped `< radius` thin regions escalate to `OnlineSolver`. In `EMPQP_INDEX_MAX_SPEED`, `exact_cold_hrep_bytes` is already included inside `cold_hrep_i8_bytes`. `EMPQP_FALLBACK_NEAREST_REGION` snaps within $\approx 10^{-3}$: when `prob_opt == NULL`, farther misses return `OUT_OF_DOMAIN`; when `prob_opt != NULL`, snapped laws are primal-checked and misses/violations cascade to `OnlineSolver`. |
| **Embedded C99 export** | `FAST_BST` rejects `BOUNDARY_STRICT`; `CLAMP_DOMAIN` clamps to axis-box `[lb_th, ub_th]` (not `G_th`) across `_eval`, `_eval_fast`, `_eval_with_jacobian`, and `_eval_region`; codegen exports primal $z^*$ (or `u_indices`), not `output_map` $y^*$; `single_header = 1` writes `<prefix>.h` plus a 5-line `<prefix>.c` wrapper; on stiff high-gain/thin-sliver partitions prefer `SCALAR_F64` (optionally with `STORAGE_F32`) + `output_clip` over pure `SCALAR_F32`. |

---

## 4. Building & Linking

=== "CMake"

    ```cmake
    find_package(empqp REQUIRED)
    add_executable(my_ctrl main.c)
    target_link_libraries(my_ctrl PRIVATE empqp::ffi) # or empqp::ffi_static
    ```

    ```bash
    cargo build --release -p empqp-ffi
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/stage"
    cmake --build build && ctest --test-dir build --output-on-failure && cmake --install build
    ```

=== "pkg-config"

    ```bash
    export PKG_CONFIG_PATH="$PWD/stage/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
    cc -std=c99 examples/c/quickstart.c $(pkg-config --cflags --libs empqp) \
        -Wl,-rpath,"$PWD/stage/lib" -o quickstart
    ```

=== "Direct `gcc` (Linux)"

    ```bash
    # Dynamic
    gcc -std=c99 -O2 -I crates/empqp-ffi/include examples/c/quickstart.c \
        -L target/release -lempqp_ffi -Wl,-rpath,"$PWD/target/release" -lm -lpthread -ldl -o quickstart

    # Static
    gcc -std=c99 -O2 -I crates/empqp-ffi/include examples/c/quickstart.c \
        target/release/libempqp_ffi.a -lm -lpthread -ldl -lrt -o quickstart_static
    ```

=== "Windows (MSVC / MinGW)"

    ```powershell
    # MSVC (Developer Command Prompt): link empqp_ffi.dll.lib and keep empqp_ffi.dll beside the .exe
    cl /std:c11 /O2 /I crates\empqp-ffi\include examples\c\quickstart.c target\release\empqp_ffi.dll.lib

    # MinGW-w64 gcc: link directly against empqp_ffi.dll (or -L bin -lempqp_ffi);
    # note lib\ ships MSVC's empqp_ffi.dll.lib rather than libempqp_ffi.dll.a
    gcc -std=c99 -O2 -I crates/empqp-ffi/include examples/c/quickstart.c target/release/empqp_ffi.dll -o quickstart.exe
    ```

    Installed CMake packages place `empqp.h` in `include/`, `empqp_ffi.dll` in `bin/`, and `empqp_ffi.dll.lib` in `lib/`.
