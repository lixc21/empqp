# Changelog

All notable changes to **empQP** are recorded here. This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-27

Initial public release of **empQP**, licensed under the MIT + NO CLAUDE License (`MITNC-1.0`, see [`LICENSE`](LICENSE)).

### Added
- **Offline explicit solver (`empqp-core`, `empqp-offline`)**: Zero-dependency Rust solver for bounded strictly convex mpQP, positive semidefinite (PSD) mpQP, and pure mpLP (`H = 0`), supporting linear equalities, polyhedral parameter domains, active duals, quadratic value functions, automatic symmetry reduction, and streaming sinks (`full`, `count`, `boundary`, `lipschitz`).
- **Independent verifier (`empqp-verify`)**: Standalone verifier sharing zero code with `empqp-offline`, checking structure, Chebyshev geometry, scaled original-coordinate KKT residuals ($\le 10^{-9}$), overlaps, and uncovered-region witnesses down to the configured cutoff radius.
- **CPU, embedded C99, and GPU runtimes (`empqp-online`, `empqp-codegen-c`, `empqp-cuda`)**:
  - Exact CPU lookup (`Evaluator`), semi-explicit hybrid lookup, certified shallow active-set trees, and direct fixed-parameter `OnlineSolver`.
  - Standalone zero-heap, zero-`libm`, zero-recursion C99 `.h`/`.c` code generation (`tondel` decision tree and `bvh` bounding-box tree) with static `.rodata` table size, stack, and worst-case FLOP reports.
  - NVIDIA CUDA batch evaluation (`CudaParetoTable`, `CudaExplicitTable`) with trajectory warm-starting and exact interior analytical Jacobians.
- **Python, PyTorch, C99 FFI, and CLI (`bindings/python`, `bindings/python-cuda`, `empqp-ffi`, `empqp-cli`)**:
  - `empqp` PyPI package (Python 3.10+, NumPy included) and `empqp-cuda` companion package (`pip install "empqp[cuda]"` on Linux/Windows `x86_64`), with pure-NumPy linear MPC builder (`empqp.mpc`), exact 2D/3D vector plotting (`empqp.viz`), convenience evaluation and plotting methods (`sol.eval`, `empqp.QpLayer`, `sol.plot_regions`, `sol.plot_control`), and one-call C99 export (`sol.generate_c99`).
  - Thread-safe C99 ABI (`include/empqp.h`) with CMake and `pkg-config` integration, standalone `empqp-cli`, bilingual documentation, runnable examples, and executed interactive notebooks.
  - Companion benchmark suite [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) (206 problems: 192 Core including 15 Online + 14 Frontier).

[1.0.0]: https://github.com/lixc21/empqp/releases/tag/v1.0.0
