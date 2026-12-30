# Changelog

All notable changes to **empQP** are recorded here. This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.3] - 2026-12-31

### Fixed
- **CUDA `QpLayer(sol, problem=prob)` online fallback parity:** `QpLayer` on CUDA now attaches a CPU `OnlineSolver` fallback when `problem` is provided, recovering exact solutions and analytical Jacobians on uncovered explicit gaps (1D/2D, `float32`/`float64`, masked `on_miss="nan"` gradients) with thread-safe `close()` ordering and `closed` state checks.
- **Verifier `output_map` and off-center numerical precision:**
  - `prob.verify(sol)` (and `VerifyConfig::expected_output_map`) now mathematically verifies projected output-map dimensions, center values, and scaled slopes whenever both `prob` and `sol` carry an `output_map` (preserving `.mpqpbin` reload compatibility).
  - Upgraded `ExplicitSolution::eval_primal`, `ExplicitAuxData::eval_value`/`eval_output`, `MpqpRawView::eval_objective`, `verify_kkt_orig_view_ws`, `aux_data.rs`, and `empqp-verify` value-function checks to center-anchored 106-bit EFT with fixed-dimension folding, overflow-safe column norms, explicit `val_q` symmetry checks, reference-bounded tolerances, and coordinate-quantization-aware `r_check` bounds. Fixes false verification failures on extreme off-center domains (e.g. `[1e6, 1e6 + 1e-2]`), large fixed parameters (`1e9`–`1e12`), and high-cancellation Hessians (`1e11`–`1e12`).
  - Zero-region solutions (`n_regions == 0`) no longer set contradictory `has_duals`/`has_value_fn`/`has_output_map` flags (`aux_flags == 0` consistently, while still rejecting invalid `output_map` inputs).
- **Visualization & Python ergonomics:**
  - `empqp.viz` skips `Poly3DCollection`/`Line3DCollection` ragged-face autolimiting on Matplotlib 3.9.1–3.11 (`autolim=False`, while remaining compatible with Matplotlib 3.7–3.9.0 and proxy axes), eliminating intermittent `RuntimeWarning: overflow encountered in scalar subtract` in 3D plots.
  - Added `LinearMpc.param_names` property and module `__dir__()` on `empqp` and `empqp.torch_layer` so lazily imported `QpLayer` appears in `dir()` and IDE completion without importing PyTorch.
- **Documentation & C header accuracy:** Fixed `OnlineSolveResult`, `OnlineBatchResult`, `HybridSingleResult`, and `HybridBatchResult` field names in the Python API reference; documented `ref_domain_min`/`ref_domain_max` for `C_ref` tracking, `wcet.flash_bytes_total` table-payload scope, `sol.eval` miss status checks, and `EmpqpSolveConfigEx.radius` (`>= 1e-10`) / `EMPQP_SINK_BOUNDARY` handle ownership in `empqp.h` and the C API reference.

## [1.0.2] - 2026-12-30

### Fixed
- **`.mpqpbin` v1 compatibility with `empqp-bench v1.0`:** Restored support for informational header flag bits `1..4` (`FLAG_STRICT_CONVEX`, `FLAG_POINT_SYMMETRIC`, `FLAG_HAS_POLYHEDRAL_THETA`, `FLAG_HAS_EQ`, mask `0x1F`) in `empqp-core::io::MpqpRaw` while continuing to reject unknown bits `>= bit 5`. Fixes a `v1.0.1` regression that rejected 188/206 official `empqp-bench v1.0` problem files.
- **Python packaging & visualization polish:** Added `authors` metadata to `empqp` and `empqp-cuda` `pyproject.toml`; updated `empqp.viz` Matplotlib install hint to `pip install "empqp[viz]"` and switched title weight from `"semibold"` to `"bold"` to eliminate Matplotlib 3.11 font-weight fallback warnings on Linux; clarified `Problem.save()` `.mpqpbin` scope (`output_map` stored in `.empqpsol`), `ohdd_enable_dag`, and ISO C99 §7.26 reserved prefix rules in Python/C docstrings.

### Documentation & Benchmarks
- **Cleaner README, Home, Deployment Guides, and Benchmarks:** Replaced cramped multi-panel charts with 4 large standalone vector figures (192-problem single-core survival curve, solve rate by problem type, generated C99 speed vs. ParametricDAQP, and CPU/GPU online lookup speed) and simplified English/Chinese guides for readability.

## [1.0.1] - 2026-12-30

### Added
- **Embedded C99 codegen (`FastBst` default & competitor modes)**:
  - New default `FastBst` backend (`index="fast_bst"` / `--index fast-bst`) with scale-invariant unique-law deduplication, DAG folding, pre-denormalized physical-coordinate planes, direct inline branch-compiled C99 (`inline_node_limit`, 0-FLOP axis splits and pre-clipped constant leaves), compact table-driven loop fallback, hardware FMA enabled, and `<prefix>_eval_fast`.
  - Orthogonal boundary policies (`CodegenBoundaryPolicy`: `auto`, `strict`, `extrapolate`, `clamp_domain`), output clipping (`output_clip_min`/`output_clip_max`, supporting one-sided `±inf`) with LP-verified `clip_prune_saturated`, mixed Flash `storage_scalar` (`f32` tables + `f64` compute), `single_header` emission, exact clipped/clamped Jacobian zeroing in `_eval_with_jacobian`, and consistent domain clamping in `_eval_region`.
- **Full C99 ABI `v1.1` (`0x00010001`, 100% backward compatible with `v1.0.0`) & complete Python bindings**:
  - Streaming sinks (`SinkMode.LIPSCHITZ` with `L2`/`Fro`/`L1`/`Linf`, `output_map`, `lipschitz_rows`, worst-case witness center & active set; `SinkMode.BOUNDARY`; `compute_primal_laws=False`) and custom streaming region callback (`prob.solve(..., on_region=fn)` / `empqp_solve_stream`).
  - `Problem.save(path)` (`.mpqpbin`), direct `Solution` region geometry APIs (`domain_normalization`, `region_halfspaces`, `region_cheb_ball`, `region_active_set`, `region_flags`, `geometry_arrays`), `VerifyReport.fail_reasons`, `fair_audit`, `Evaluator` `index_mode`/`tol`/`threads`/`memory_report()`/`wcet_bounds()`, `CertifiedActiveSetTree` (including equality-nullspace-SPD problems), `HybridEvaluator` (Top-K single/batch/trajectory), `OnlineSolver.solve_batch` (with optional Jacobians and active masks/sets), and `LinearMpc.u0_clip_bounds()` / `LinearMpc.generate_c99()`.
- **Streaming `LipschitzSink` domain decomposition & live `max_L2` progress**:
  - `LipschitzSink` now auto-triggers domain decomposition under `--max-mem` with true $O(1)$ per-leaf reduction (zero `f_z` retention, 75%/80% cooperative leaf memory quota), prints live `max_L2` on every `[split #k]` and periodic `[progress]` to `stderr`, and preserves the observed monotone-max norms and worst witness across splits, rollbacks, timeouts, and memory limits.

### Changed & Fixed
- **Safe continuation for `r_cut`-straddling certified radius intervals**: `SolveSettings::strict_radius_cut` defaults to `false` (retaining `true` / `--strict-radius-cut` for `v1.0.0` fail-closed behavior), tightening near-constant-row 106-bit intervals, keeping KKT-certified nominal-feasible straddling regions (`n_ambiguous_radius_kept`), and demoting error-inflated slivers (`n_ambiguous_radius_thin`).
- **Fixed `Evaluator` initialization latency cliff**: decoupled `k-DOP` (`AntipodalKmeans`) from `SuperTree` activation (`nr > 512` for `ParetoSlim`/`UltraSlim`, `nr > 256` for `MaxSpeed`), smoothed probe ramps, and lowered `SuperTree` parallel threshold to `4096`, cutting `nr = 75..143` init from ~65 ms to < 1.3 ms while preserving high-dimensional query speed and WCET.
- **Fixed `QpLayer.__del__` crash & hardened PyTorch / FFI / CLI edge cases**:
  - Bypassed `torch.nn.Module.__setattr__` during `QpLayer.close()`/`__del__`, eliminated `0 * NaN` masked-loss gradient poisoning under `on_miss="nan"`, forwarded `threads` and `super()._apply`/`to` cleanly, and guarded concurrent `Problem.set_output_map()` with an exclusive lock.
  - Hardened offline solver & binary I/O (exact power-of-2 equality equilibration, deterministic canonical Tier-2 `cheb.center` under tight `--max-mem`, strict UTF-8 `.mpqpbin` metadata & unknown flag rejection, strict `.empqpsol` header checks in `empqp.viz`).
  - Hardened C99 codegen & online runtimes (pre-clip non-finite fail-closed checks, `NULL`-argument output zero-fill, zero `-Wfloat-equal` warnings, `CertTree` infeasible-fallback & equality-nullspace KKT reporting, `eval-hybrid --fallback nearest` `G_th` enforcement & unified `--ranking` aliases).
- **Narrow-region accuracy & relaxed radius floor**: relaxed the minimum explicit `radius` floor from `1e-7` to `1e-10` (default remains `1e-7`) for high-gain/narrow-region problems, and capped `Evaluator(..., fallback=ONLINE)` explicit-hit slack at `1e-12` so points landing inside skipped `< radius` thin regions automatically escalate to `OnlineSolver` rather than silently returning a neighboring suboptimal law.
- **Refactored `empqp.viz` & aligned documentation**: `empqp.viz` reads in-memory `Solution` geometry directly without temp files and rasterizes 2D `plot_control_law` heatmaps by default (`rasterized=True`) for compact paper SVGs; restructured `README.md`, `guide/`, and reference docs for quick-start clarity, `EMPQP_CG_THIN` firmware guidance, and crisp parameter/contract tables.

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

[1.0.3]: https://github.com/lixc21/empqp/releases/tag/v1.0.3
[1.0.2]: https://github.com/lixc21/empqp/releases/tag/v1.0.2
[1.0.1]: https://github.com/lixc21/empqp/releases/tag/v1.0.1
[1.0.0]: https://github.com/lixc21/empqp/releases/tag/v1.0.0
