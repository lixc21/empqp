# C99 FFI API Reference (`empqp.h`)

The full header lives at [`crates/empqp-ffi/include/empqp.h`](https://github.com/lixc21/empqp/blob/main/crates/empqp-ffi/include/empqp.h) (ABI `v1.0`, `0x00010000`). Every entry point catches Rust panics internally and returns `EMPQP_OK (0)` on success or a negative `int32_t` error code.

---

## 1. Conventions & Thread Safety

- **Matrix layout:** Dense matrices are row-major IEEE-754 `double` arrays.
- **Error reporting:** On any negative return code, call `const char *empqp_last_error(void)` on the same thread for a NUL-terminated UTF-8 message.
- **ABI check:** Verify `(empqp_abi_version() >> 16) == (EMPQP_ABI_VERSION >> 16)` at startup.
- **Memory & concurrency:** All `empqp_*_free(NULL)` calls are safe no-ops. Immutable `EmpqpEvaluator*` and `EmpqpOnlineSolver*` handles are safe for concurrent read-only queries across threads; never free or mutate a handle while another thread is using it.

### Error Codes

| Constant | Value | Meaning |
|---|---:|---|
| `EMPQP_OK` | `0` | Success |
| `EMPQP_ERR_NULL` | `-1` | Required pointer argument was `NULL` |
| `EMPQP_ERR_INVALID_ARG` | `-2` | Invalid dimension, enum, non-finite float, or out-of-range index |
| `EMPQP_ERR_SOLVE_FAILED` | `-3` | Solve ended with a non-`Solved` status or failed verification (inspect `stats_out`) |
| `EMPQP_ERR_IO` | `-4` | File I/O error or CRC32/format mismatch |
| `EMPQP_ERR_PANIC` | `-5` | Internal panic caught at FFI boundary |
| `EMPQP_ERR_UNSUPPORTED` | `-6` | Operation unsupported for this handle/configuration |
| `EMPQP_ERR_OUT_OF_MEMORY` | `-7` | Memory limit exceeded |

---

## 2. Handle Lifecycle & Entry Points

Opaque handle types: `EmpqpProblem`, `EmpqpSolution`, `EmpqpEvaluator`, `EmpqpOnlineSolver`, and `EmpqpCodegenOutput`. Free handles when done (`empqp_*_free`); full struct definitions (`EmpqpSolveConfig`, `EmpqpSolveStats`, `EmpqpVerifyReport`, `EmpqpCodegenOptions`, `EmpqpCodegenWcet`) are documented directly in [`empqp.h`](https://github.com/lixc21/empqp/blob/main/crates/empqp-ffi/include/empqp.h).

| Area | Key Functions |
|---|---|
| **Diagnostics** | `empqp_abi_version`, `empqp_last_error` |
| **Problem** | `empqp_problem_new_dense_f64` (`h = NULL` for pure mpLP), `empqp_problem_load_file`, `empqp_problem_dims`, `empqp_problem_set_output_map`, `empqp_problem_free` |
| **Solve & Verify** | `empqp_solve_config_default`, `empqp_solve_offline`, `empqp_verify_solution` |
| **Solution I/O & Inspection** | `empqp_solution_save_file`, `empqp_solution_load_file`, `empqp_solution_num_regions`, `empqp_solution_dims`, `empqp_solution_aux_flags`, `empqp_solution_get_region_law_f64`, `empqp_solution_get_region_output_law_f64`, `empqp_solution_get_region_duals_f64`, `empqp_solution_get_region_value_fn_f64`, `empqp_solution_free` |
| **CPU Evaluation** | `empqp_evaluator_new`, `empqp_evaluator_dims`, `empqp_evaluator_eval_single_f64`, `empqp_evaluator_eval_batch_f64`, `empqp_evaluator_free` |
| **Direct Online Solver** | `empqp_online_solver_new`, `empqp_online_solver_dims`, `empqp_online_solver_solve_f64`, `empqp_online_solver_free` |
| **Embedded C99 Export** | `empqp_codegen_options_default`, `empqp_solution_codegen_c99`, `empqp_codegen_output_header`, `empqp_codegen_output_source`, `empqp_codegen_output_wcet`, `empqp_codegen_output_write_files`, `empqp_codegen_output_free` |

See runnable C99 examples in [`examples/c/quickstart.c`](https://github.com/lixc21/empqp/blob/main/examples/c/quickstart.c) and [`examples/c/codegen_c99.c`](https://github.com/lixc21/empqp/blob/main/examples/c/codegen_c99.c).

### Minimal Embedded Codegen Pattern

```c
EmpqpCodegenOptions opts = empqp_codegen_options_default();
opts.index_mode  = EMPQP_CODEGEN_INDEX_TONDEL_OHDD; /* or EMPQP_CODEGEN_INDEX_BVH */
opts.scalar_type = EMPQP_CODEGEN_SCALAR_F32;        /* or EMPQP_CODEGEN_SCALAR_F64 */

size_t u0_idx[1] = {0};
EmpqpCodegenOutput *cg = NULL;
if (empqp_solution_codegen_c99(sol, "mpc_ctrl", &opts, u0_idx, 1, &cg) == EMPQP_OK) {
    EmpqpCodegenWcet wcet;
    empqp_codegen_output_wcet(cg, &wcet);
    empqp_codegen_output_write_files(cg, "./gen_c");
    empqp_codegen_output_free(cg);
}
```

---

## 3. Building & Linking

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

=== "Direct `gcc`"

    ```bash
    # Dynamic
    gcc -std=c99 -O2 -I crates/empqp-ffi/include examples/c/quickstart.c \
        -L target/release -lempqp_ffi -Wl,-rpath,"$PWD/target/release" -lm -lpthread -ldl -o quickstart

    # Static (Linux)
    gcc -std=c99 -O2 -I crates/empqp-ffi/include examples/c/quickstart.c \
        target/release/libempqp_ffi.a -lm -lpthread -ldl -lrt -o quickstart_static
    ```
