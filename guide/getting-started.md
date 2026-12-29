# Getting Started

## 1. Installation

### Python (3.10+)

```bash
pip install empqp                 # core solver + NumPy + empqp.mpc
pip install "empqp[viz]"          # Matplotlib 2D/3D plots
pip install "empqp[torch]"        # differentiable PyTorch QpLayer
pip install "empqp[cuda]"         # NVIDIA GPU runtime (Linux/Windows x86_64)
pip install "empqp[all]"          # viz + torch (add ",cuda" for NVIDIA GPUs)
```

- **Prebuilt wheels:** Linux (`x86_64`, `aarch64`), macOS (Apple Silicon), Windows (`x86_64`).
- **Other platforms:** Build via `python bindings/python/scripts/build_wheel.py`. (`empqp-cli` is built with Cargo below.)

### Rust (MSRV 1.89+)

```toml
[dependencies]
empqp-core    = "1.0"
empqp-offline = "1.0"
empqp-online  = "1.0"
empqp-verify  = "1.0"
# Or pin to GitHub tag v1.0.0:
# empqp-offline = { git = "https://github.com/lixc21/empqp", tag = "v1.0.0" }
```

### From Source (CLI, C/C++, & CUDA)

```bash
git clone https://github.com/lixc21/empqp.git && cd empqp
cargo build --release -p empqp-cli -p empqp-ffi                                         # CLI + C99 libs
EMPQP_CUDA_STATIC_CUDART=1 cargo build --release -p empqp-cuda -p empqp-cli --features cuda  # optional CUDA (cc >= 7.5)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/stage" && cmake --build build && ctest --test-dir build --output-on-failure && cmake --install build
```

Editable Python checkout: `pip install -e "bindings/python[dev,viz]"` with `EMPQP_LIB_DIR="$PWD/target/release"`.

## 2. Minimal Examples

=== "Python"

    Direct matrix API (for linear MPC, see [Formulation & MPC](formulation.md); full script: [`01_quickstart.py`](https://github.com/lixc21/empqp/blob/main/examples/python/01_quickstart.py)).

    ```python
    import numpy as np
    import empqp

    with empqp.Problem.from_dense(
        H=np.array([[2.0, 0.3], [0.3, 1.8]]),
        c=np.array([0.1, -0.1]),
        F=np.array([[-1.5, 0.2], [-0.2, -1.4]]),
        A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]]),
        b=np.array([0.5, 0.5, 0.4, 0.4, 0.65]),
        S=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.1, 0.0]]),
        lb_th=np.array([-1.0, -1.0]),
        ub_th=np.array([1.0, 1.0]),
    ) as prob:
        sol, stats = prob.solve(threads=2, verify=True)

    with sol:
        print(f"Solved {sol.num_regions} regions (verified={stats.verify_passed})")
        out = sol.eval(np.array([[0.05, -0.05], [0.85, 0.10]]))
        print("z* =", out.z)
    ```

=== "Rust"

    Run [`quickstart.rs`](https://github.com/lixc21/empqp/blob/main/crates/empqp-offline/examples/quickstart.rs) with `cargo run --release -p empqp-offline --example quickstart`:

    ```rust
    use empqp_core::types::{MpqpRaw, SolveSettings};
    use empqp_offline::solve_with_settings;
    use empqp_online::{ExplicitEvaluator, OnlineSolver};
    use empqp_verify::verify_solution;

    fn main() {
        // min 0.5 * 2 * z^2 - 2 * theta * z  s.t.  -0.5 <= z <= 0.5,  theta in [-1, 1]
        let raw = MpqpRaw {
            n: 1, m: 2, p: 1, k_th: 0, n_eq: 0, flags: 1,
            h: vec![2.0], f: vec![0.0], f_th: vec![-2.0],
            a: vec![1.0, -1.0], b: vec![0.5, 0.5], b_th: vec![0.0, 0.0],
            thmin: vec![-1.0], thmax: vec![1.0],
            ath: Vec::new(), bth: Vec::new(), eq: Vec::new(), meta_json: String::new(),
        };
        let sol = solve_with_settings(&raw, &SolveSettings::default());
        assert!(verify_solution(&raw, &sol).passed);
        let eval = ExplicitEvaluator::with_online_fallback(sol, OnlineSolver::from_raw(&raw).expect("valid"));
        let out = eval.evaluate(&[0.25]);
        println!("region = {:?}, z* = {:?}", out.region_idx, out.z);
    }
    ```

=== "C99"

    Full scripts: [`quickstart.c`](https://github.com/lixc21/empqp/blob/main/examples/c/quickstart.c) · [`codegen_c99.c`](https://github.com/lixc21/empqp/blob/main/examples/c/codegen_c99.c).

    ```c
    #include <stdio.h>
    #include "empqp.h"

    int main(void) {
        EmpqpProblem *prob = NULL;
        EmpqpSolution *sol = NULL;
        EmpqpSolveConfig cfg = empqp_solve_config_default();
        EmpqpSolveStats stats;
        cfg.threads = 2;
        cfg.verify_flag = 1;

        if (empqp_problem_load_file("problem.mpqpbin", &prob) != EMPQP_OK ||
            empqp_solve_offline(prob, &cfg, &stats, &sol) != EMPQP_OK) {
            fprintf(stderr, "empQP error: %s\n", empqp_last_error());
            empqp_problem_free(prob);
            return 1;
        }
        printf("Solved %llu regions (verified=%d)\n",
               (unsigned long long)stats.n_regions, stats.verify_passed);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
        return 0;
    }
    ```

=== "CLI"

    ```bash
    empqp-cli solve problem.mpqpbin --threads 4 --verify --out solution.empqpsol
    empqp-cli codegen-c solution.empqpsol --out-dir ./gen_c --prefix mpc_ctrl --index tondel --scalar f32 --verify-cc
    empqp-cli eval-exact solution.empqpsol --prob problem.mpqpbin --queries 100000 --verify-kkt
    ```

## 3. Notebooks & Install Check

- **Notebooks:** [`01_explicit_mpc_quickstart.ipynb`](https://github.com/lixc21/empqp/blob/main/notebooks/01_explicit_mpc_quickstart.ipynb) · [`02_gpu_batch_and_pytorch_autograd.ipynb`](https://github.com/lixc21/empqp/blob/main/notebooks/02_gpu_batch_and_pytorch_autograd.ipynb)
- **Quick check:** `python -c "import empqp; print(empqp.__version__, 'CUDA:', empqp.is_cuda_available())"`
