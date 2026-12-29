# Python & PyTorch API Reference

The `empqp` Python package wraps `libempqp_ffi` (and optional `empqp-cuda`) via zero-copy `ctypes`. All native handles support context managers (`with ...`) and safe concurrent read-only queries.

```python
import empqp

empqp.__version__          # package version
empqp.abi_version()        # C ABI version (0x00010000)
empqp.is_cuda_available()  # True when empqp-cuda and a CUDA GPU are available
empqp.REGION_NONE          # 0xFFFFFFFF (no explicit region matched)
```

---

## `Problem`

```python
prob = empqp.Problem.from_dense(
    *,
    H=None,          # (n, n) symmetric PSD/SPD float64; None for pure mpLP
    c=None, F=None,  # (n,), (n, p) linear & parametric cost (default zeros)
    A=None, b=None, S=None,             # inequalities A z <= b + S theta
    A_eq=None, b_eq=None, S_eq=None,    # equalities A_eq z = b_eq + S_eq theta
    lb_th=..., ub_th=...,               # REQUIRED finite (p,) parameter box
    G_th=None, h_th=None,               # optional parameter polytope G_th theta <= h_th
    u_map_C=None, u_map_d=None,         # optional output projection y* = C z* + d
    n=None,
)
prob = empqp.Problem.load("problem.mpqpbin")
```

- **Properties:** `prob.dims` → `(n, m, p, m_eq, m_th, ny)` (also `.n`, `.m`, `.p`, `.m_eq`, `.m_th`, `.ny`).
- **Methods:**
  - `prob.set_output_map(C, d=None)` — attach or clear (`C=None`) $y^* = C z^* + d$.
  - `prob.solve(radius=1e-7, threads=1, max_mem_bytes=0, max_regions=0, timeout_s=0.0, sink_mode=SinkMode.FULL, verify=False, compute_duals=False, compute_value_fn=False, decomp_budget=0, raise_on_status=True)` → `(Optional[Solution], SolveStats)`.
  - `prob.verify(solution, *, threads=1)` → `VerifyReport`.
  - `prob.online_solver()` → `OnlineSolver` (`solver.solve(theta_1d)` → `OnlineSolveResult(z, objective, status)`).

---

## `Solution` & `Evaluator`

- **I/O & metadata:** `Solution.load(path)`, `sol.save(path)` (`.empqpsol`), `sol.num_regions`, `sol.num_halfspaces`, `sol.dims` → `(n, m, p, ny, n_halfspaces)`, `sol.has_primal_laws`, `sol.has_duals`, `sol.has_value_fn`, `sol.has_output_map`.
- **Quick evaluation:**
  - `sol.eval(theta, *, return_jacobian=False, threads=1, return_region_ids=True, return_status=True)` — accepts a 1D vector (`SingleEvalResult`) or 2D batch (`BatchEvalResult`) using a lazily cached `Evaluator`.
- **Reusable evaluator:**
  - `sol.evaluator(problem=None, *, fallback=FallbackPolicy.EXPLICIT_ONLY, precision=EvalPrecision.ADAPTIVE_EFT_106)` → `Evaluator` (thread-safe; exposes `eval_single(theta_1d)` and `eval_batch(thetas_2d, threads=1, return_region_ids=True, return_status=True, return_jacobian=False, z_out=None, region_ids_out=None, status_out=None, fz_out=None)`).
- **Region inspection & verification:**
  - `sol.region_law(r)` → `(F_z, g_z)`, `sol.region_output_law(r)` → `(F_y, g_y)`
  - `sol.region_duals(r)` → `(indices, F_lam, g_lam)`
  - `sol.region_value_fn(r)` → `(Q, c, d)` for $V^*(\theta) = \frac{1}{2}\theta^\top Q \theta + c^\top \theta + d$
  - `sol.verify(problem, *, threads=1)` → `VerifyReport`
- **Quick plotting:** `sol.plot_regions(**kwargs)` and `sol.plot_control(*, surface_3d=False, **kwargs)` (requires `pip install "empqp[viz]"`).
- **Embedded C99 export:**

```python
gen = sol.generate_c99(
    prefix="empqp_ctrl",   # valid C99 identifier
    index="tondel",        # "tondel" (Python default: compact decision tree) or "bvh" (CLI default: general bounding-box tree)
    scalar="f64",          # "f64" or "f32"
    u_indices=None,        # optional 0-based output indices (e.g. [0])
    out_dir=None,          # if given, writes <prefix>.h and <prefix>.c immediately
)
# GeneratedC99: gen.prefix, gen.header, gen.source, gen.wcet (CodegenReport), gen.write(out_dir)
```

<details>
<summary>Advanced C99 codegen tuning arguments</summary>

`emit_static_asserts=True`, `tol_override=None`, `max_bvh_leaf_size=0`, `ohdd_max_leaf=0`, `ohdd_max_depth=0`, `ohdd_max_nodes=0`, `ohdd_enable_dag=False`, `ohdd_max_dual=0`, `ohdd_eps_frag=0.0`.

</details>

---

## Linear MPC Builder (`empqp.mpc`)

Pure-NumPy discrete-time linear MPC builder (`x_{k+1} = A x_k + B u_k`), re-exported at top level:

```python
P = empqp.dare(A, B, Q, R, max_iter=500, tol=1e-12)  # also empqp.mpc.dare

mpc = empqp.LinearMpc.from_state_space(
    A, B, Q, R, N,
    P=P, u_min=None, u_max=None, x_min=None, x_max=None,
    constrain_terminal_state=True,
    du_min=None, du_max=None, R_du=None,
    track_reference=False, C_ref=None,
    G_x=None, G_u=None, g_stage=None, G_f=None, g_f=None,
    x_domain_min=None, x_domain_max=None,
    ref_domain_min=None, ref_domain_max=None,
    u_prev_min=None, u_prev_max=None,
    theta_min=None, theta_max=None, A_theta=None, b_theta=None,
)
```

- **Helpers:** `mpc.bounds` → `(lb_th, ub_th)`, `mpc.meta` (`MpcModelMeta`), `mpc.condense()`, `mpc.prediction_matrices()` → `(Phi, Gamma)`, `mpc.to_problem()`, `mpc.solve(**solve_kwargs)`, `mpc.pack_theta(x0, *, ref=None, u_prev=None)`, `mpc.extract_u0(z)`, `mpc.extract_u_sequence(z)`.
- **Functional forms:** `empqp.build_linear_mpc(...)` → `(Problem, MpcModelMeta)`, `empqp.condense_matrices(...)` → `(mats_dict, MpcModelMeta)`.

---

## Visualization (`empqp.viz`)

Install with `pip install "empqp[viz]"`. Functions accept either a `Solution` or an `.empqpsol` path:

- `region_polygons_2d(sol, dims=(0, 1), fixed=None, bounds=None, max_regions=25000)` and `region_intervals_1d(sol, ...)` — pure-NumPy exact polygon extraction.
- `color_polygons_2d(polys, n_colors=8)` — planar graph coloring for adjacent regions.
- `plot_regions(sol, dims=(0, 1), fixed=None, bounds=None, ax=None, cmap="tol_light", graph_coloring=True, infeasible_hatch=True, domain_polytope=None, unbounded_sides=None, ...)`
- `plot_control_law(sol, output_index=0, use_output_map=False, ...)` — 2D heatmap or 1D curve.
- `plot_control_surface_3d(sol, output_index=0, use_output_map=False, color_by="region", cmap=None, project_regions=False, ...)`
- `plot_value_surface_3d(sol, color_by="value", cmap=None, show_seams=True, ...)` — requires `compute_value_fn=True`.
- `save_figure(fig, path, dpi=240, svg_fonttype="path", ...)` and `apply_publication_style(ax, is_3d=False)`.
- Built-in palettes (`PALETTES`): `"tol_light"`, `"nordic"`, `"ocean"`, `"okabe"`, and diverging `"vik_soft"`.

---

## PyTorch & CUDA (`empqp.torch_layer`, `empqp.cuda`)

### Differentiable PyTorch (`pip install "empqp[torch]"`)

```python
# Stateful torch.nn.Module (auto-selects CUDA if empqp-cuda + GPU are present, else CPU)
with empqp.QpLayer(sol, problem=None, device="auto", on_miss="raise", threads=1) as layer:
    z_star = layer(theta)  # theta: 1D (p,) or 2D (B, p) torch.Tensor

# Functional helper
z_star = empqp.torch_eval(sol, theta, device="auto", on_miss="raise", threads=1, prev_regions=None)
```

`on_miss` controls out-of-domain or missed queries: `"raise"` (default in `QpLayer`/`torch_eval`), `"nan"`, or `"zero"`. Backpropagation uses the exact analytical Jacobian $F_r = \partial z^* / \partial \theta$ inside each region interior (on switching boundaries between regions, backward uses the region selected by the evaluator).

### Direct CUDA Evaluators (`pip install "empqp[cuda]"`)

- **`CudaParetoTable`** (recommended for $p \le 32, n \le 32, |W_r| \le 64$):
  - Construct via `CudaParetoTable.from_solution(sol, prob=None, device_id=0, threads=0)` or `CudaParetoTable.from_files(sol_path, prob_path=None, device_id=0, threads=0)`.
  - Evaluate via `eval_numpy(theta_np, prev_regions=None, precision="f64", return_jacobian=False, ...)`, `eval_torch(theta_cuda, prev_regions=None, return_jacobian=False, return_regions=False, record_timing=False)`, or `eval_torch_differentiable(theta_cuda, prev_regions=None, on_miss="nan")`.
- **`CudaExplicitTable`** (shared-memory / flat-BVH GPU evaluator supporting $n > 32$):
  - Construct via `CudaExplicitTable.from_empqpsol(sol_path, precision=CudaPrecision.F32, tol=None, device_id=0)`.

---

## Status Codes and Troubleshooting

### `SolveStatus`

| Status (`Python` / `C99`) | Meaning & Next Step |
|---|---|
| `SOLVED` (`0`) | Complete partition computed. |
| `INFEASIBLE` (`1`) | No feasible $z$ exists for any $\theta \in \Theta$. Test a sample point with `prob.online_solver().solve(th0)`. |
| `EMPTY_DOMAIN` (`2`) | Parameter box and $G_\theta \theta \le h_\theta$ have empty interior. Check `lb_th <= ub_th`. |
| `NON_CONVEX` (`3`) | Symmetric $H$ has a negative eigenvalue on the equality nullspace. |
| `UNBOUNDED` (`4`) | Objective is unbounded below (common in mpLP/PSD-QP missing variable bounds). |
| `INVALID_INPUT` (`5`) | Non-finite float, bad shape, or `radius < 1e-7`. Inspect `EmpqpError.message`. |
| `TIME_LIMIT` (`6`) / `REGION_LIMIT` (`7`) / `MEMORY_LIMIT` (`8`) | Hit a resource cap. Increase limits, inspect size with `SinkMode.COUNT_ONLY`, or use a tree/online runtime. |
| `NUMERICAL_ERROR` (`9`) | Conditioning exceeded tolerance. Rescale variables and constraints near $O(1)$. |

### `VerifyStatus`

| Status | Meaning |
|---|---|
| `NOT_RUN` (`-1`) | Verification was not requested. |
| `PASS` (`0`) | All five audits passed (`max_kkt_err <= 1e-9`). |
| `STRUCTURAL_ERROR` (`1`) / `HREP_MISMATCH` (`6`) / `INTERIOR_FAILURE` (`7`) | Malformed solution or mismatch against `prob`. |
| `FAILED_KKT` (`2`) / `OVERLAP` (`3`) / `UNCOVERED_GAP` (`4`) | Optimality, overlap, or coverage violation found. |
| `UNRESOLVED_COVERAGE` (`5`) | Coverage probes timed out before completion; increase timeout. |

### Key Enums & Dataclasses

- `ErrorCode`: `OK`, `NULL`, `INVALID_ARG`, `SOLVE_FAILED`, `IO`, `PANIC`, `UNSUPPORTED`, `OUT_OF_MEMORY`
- `SinkMode`: `FULL`, `COUNT_ONLY` · `FallbackPolicy`: `EXPLICIT_ONLY`, `NEAREST_REGION`, `ONLINE` · `EvalPrecision`: `FAST_53`, `ADAPTIVE_EFT_106`, `EXACT_EFT_106`
- `EvalStatus`: `HIT_EXPLICIT`, `HIT_NEAREST_REGION`, `HIT_ONLINE_FALLBACK`, `OUT_OF_DOMAIN`, `INFEASIBLE`, `NUMERICAL_ERROR`
- `SolveStats`, `VerifyReport`, `CodegenReport`, `GeneratedC99`, `EmpqpError` (subclass of `RuntimeError` with `.code`, `.message`, `.stats`).
