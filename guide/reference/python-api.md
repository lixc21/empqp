# Python & PyTorch API Reference

The `empqp` Python package wraps `libempqp_ffi` (and optional `empqp-cuda`) via zero-copy `ctypes`. All native handles support `with ...` context managers and concurrent read-only queries.

```python
import empqp

empqp.__version__          # "1.0.3" (package release version)
empqp.abi_version()        # 0x00010001 (C ABI v1.1; versioned independently of package)
empqp.is_cuda_available()  # True when empqp-cuda and a CUDA GPU are present
empqp.REGION_NONE          # 0xFFFFFFFF (sentinel when no explicit region matched)
```

### Quick Guide: Picking the Right Tool

| Need | Primary API | Notes |
|---|---|---|
| Build linear MPC from $(A, B, Q, R, N)$ | `empqp.LinearMpc.from_state_space(...)` | Condenses in NumPy; attaches $u_0^*$ `output_map` automatically |
| Solve explicit partition & verify | `prob.solve(threads=4, verify=True)` | Returns `(Solution, SolveStats)`; KKT $\le 10^{-9}$ |
| Streaming Lipschitz / billion-region count | `prob.solve(sink_mode=SinkMode.LIPSCHITZ, max_mem_bytes=...)` | Constant-memory auto-decomposition; live `max_L2` on `stderr` |
| Export MCU C99 code | `sol.generate_c99(...)` / `mpc.generate_c99(...)` | Default `fast_bst`; `tondel`/`bvh` for `boundary="strict"` |
| Differentiable PyTorch control layer | `empqp.QpLayer(sol)` / `empqp.torch_eval(...)` | Exact interior Jacobian $F_r$; CPU or CUDA |
| Large partition / high dim ($p > 6$) | `prob.build_cert_tree(...)` · `sol.hybrid_evaluator(...)` · `prob.online_solver()` | Bounded-iter tree, Top-$K$ hybrid, or direct online QP/LP |

---

## 1. `Problem` — Formulation, Solving & Verification

Solves the multi-parametric quadratic/linear program:

$$\min_z \; \tfrac{1}{2} z^\top H z + (c + F \theta)^\top z \quad \text{s.t.} \quad A z \le b + S \theta, \; A_{\text{eq}} z = b_{\text{eq}} + S_{\text{eq}} \theta, \; \text{lb}_\theta \le \theta \le \text{ub}_\theta, \; G_\theta \theta \le h_\theta$$

### Construction & I/O

```python
prob = empqp.Problem.from_dense(
    *,
    H=None,                             # (n, n) PSD/SPD float64 (symmetrized as 0.5*(H+H^T)); None for mpLP
    c=None, F=None,                     # (n,), (n, p) linear & parametric cost (default zeros)
    A=None, b=None, S=None,             # inequalities A z <= b + S theta (A and b paired)
    A_eq=None, b_eq=None, S_eq=None,    # equalities A_eq z = b_eq + S_eq theta (A_eq and b_eq paired)
    lb_th=..., ub_th=...,               # REQUIRED finite (p,) bounds (lb_th[j] == ub_th[j] fixes dim j)
    G_th=None, h_th=None,               # optional parameter polytope G_th theta <= h_th (paired)
    u_map_C=None, u_map_d=None,         # optional output projection y* = C z* + d
    n=None,
)
prob = empqp.Problem.load("problem.mpqpbin")
prob.save("problem.mpqpbin")            # saves .mpqpbin v1 with CRC32 (does not persist output_map)
prob.set_output_map(C, d=None)          # attach or clear (C=None) y* = C z* + d
```

- **Properties:** `prob.dims` → `(n, m, p, m_eq, m_th, ny)` where `m = m_ineq + m_eq` (also `.n`, `.m`, `.p`, `.m_eq`, `.m_th`, `.ny`).

### `prob.solve(...)`

```python
sol, stats = prob.solve(
    radius=1e-7, threads=1,
    max_mem_bytes=0, max_regions=0, timeout_s=0.0,
    sink_mode=SinkMode.FULL,
    verify=False, compute_primal_laws=True, compute_duals=False, compute_value_fn=False,
    decomp_budget=0, strict_radius_cut=False,
    lipschitz_rows=None, on_region=None, raise_on_status=True,
)
```

| Parameter | Default | Description |
|---|---|---|
| `radius` | `1e-7` | Minimum normalized Chebyshev radius (`0.0` uses default `1e-7`; minimum `1e-10`). Regions below `radius` are skipped (`stats.n_thin_traversed` counts them). |
| `threads` | `1` | Worker threads (`0` = auto). |
| `max_mem_bytes` / `max_regions` / `timeout_s` | `0` / `0` / `0.0` | Resource caps (`0` = unlimited). `max_mem_bytes > 0` auto-triggers domain decomposition for `COUNT_ONLY` and `LIPSCHITZ` (leave headroom for at least one active leaf, typically several MiB+; too-tight budgets return `MEMORY_LIMIT` while keeping observed Lipschitz witnesses). Reaching `max_regions` returns `sol=None` with `SolveStatus.REGION_LIMIT`. |
| `sink_mode` | `SinkMode.FULL` | `FULL` (table), `COUNT_ONLY` (count only), `BOUNDARY` (geometry only, `has_primal_laws=False`), `LIPSCHITZ` (constant-memory Jacobian norms + worst witness). |
| `lipschitz_rows` | `None` | Row subset (e.g. `[0]`) for `SinkMode.LIPSCHITZ`. Mutually exclusive with `prob`'s `output_map` (`LinearMpc.to_problem()` attaches $u_0^*$ automatically). |
| `on_region` | `None` | Streaming callback `(RegionView) -> Optional[bool]` called serially on the caller thread (`SinkMode.FULL` only; returns `sol=None`). Return `False` to stop cleanly. |
| `strict_radius_cut` | `False` | `False`: safe continuation when a certified radius interval straddles `radius`. `True`: fail closed (`NUMERICAL_ERROR`). |
| `verify` | `False` | Run independent gap/overlap/KKT ($\le 10^{-9}$) audit after `SOLVED`. |
| `raise_on_status` | `True` | Raise `EmpqpError` on non-`SOLVED` status (`stats` attached on `err.stats`). |

**Key `SolveStats` fields:** `solve_status`, `problem_class` (reflects convexity on the equality nullspace $\ker(A_{\text{eq}})$), `n_regions`, `n_halfspaces`, `verify_status`, `verify_passed`, `max_kkt_residual`, `solve_time_secs`, `min_radius_norm`, `max_radius_norm`, `n_thin_traversed`, `n_ambiguous_radius_kept`, `n_ambiguous_radius_thin`, `status_reason`, `sink_bytes`, and Lipschitz fields (`lipschitz_spectral_norm`, `lipschitz_frobenius_norm`, `lipschitz_l1_norm`, `lipschitz_linf_norm`, `lipschitz_worst_region`, `lipschitz_worst_center`, `lipschitz_worst_active_set`; `0.0` / `None` outside `SinkMode.LIPSCHITZ`).

### Verification & Cross-Solver Audit

| Call | Returns | Summary |
|---|---|---|
| `prob.verify(sol, *, threads=1, timeout_s=0.0)` | `VerifyReport` | Checks structure, geometry, KKT ($\le 10^{-9}$), overlaps, and coverage up to `sol.min_norm_radius`. Includes `fail_reasons: Tuple[str, ...]`. |
| `prob.fair_audit(sol, ext_solution=None, *, tier_b=False)` | `FairAuditReport` | Compares `ext_solution` against `sol`'s certified witnesses (`ext_solution=None` self-audits `sol`). Key fields: `strict_status`, `relaxed_status`, `n_emp_ge_1e7`, `n_emp_gt_1e6`, `n_distinct_laws_gt_1e6`, `n_ext`, `missed_total`, `missed_upper_bound`, `has_tier_b`, `is_strictly_convex`. |

<details>
<summary>Detailed semantics & edge cases (<code>LIPSCHITZ</code>, <code>on_region</code>, <code>verify</code>, <code>set_output_map</code>)</summary>

- **`SinkMode.LIPSCHITZ` norms:** `lipschitz_spectral_norm` ($\|F\|_2$), `lipschitz_frobenius_norm` ($\|F\|_F$), `lipschitz_l1_norm` (induced matrix 1-norm $\max_j \sum_i |F_{ij}|$), `lipschitz_linf_norm` (induced matrix $\infty$-norm $\max_i \sum_j |F_{ij}|$). Exact global Lipschitz constant for continuous PWA strictly convex mpQPs; on mpLP/PSD-QPs (where solutions may jump across switching boundaries and tie-breaking returns the minimum Euclidean norm solution), these report the maximum per-region Jacobian norm rather than a bound across jumps.
- **`radius` & Lipschitz:** Only regions with normalized radius $\ge \text{radius}$ are visited; keep default `radius=1e-7` for safety certification and inspect `stats.n_thin_traversed`.
- **Partial retention:** Under domain-decomposition `TIME_LIMIT` or `MEMORY_LIMIT`, observed norms and `lipschitz_worst_center` / `lipschitz_worst_active_set` are preserved even when `lipschitz_worst_region is None`.
- **`.mpqpbin` + CLI Lipschitz:** `.mpqpbin` does not store `output_map`; pass `--lip-rows 0,...` when running CLI `--sink lipschitz` on saved MPC files.
- **`on_region` callback:** Receives a deep-copied `RegionView(region_idx, active_set, a_orig, b_orig, cheb_center_orig, cheb_radius_norm, f_z, g_z, flags)`. Returning `False` (or `np.bool_(False)`) stops cleanly with `SolveStatus.REGION_LIMIT` and does **not** raise even if `raise_on_status=True` (unlike `max_regions`). Calling `prob.close()` or `prob.set_output_map(...)` inside the callback raises `RuntimeError`.
- **`set_output_map` thread safety:** Protected by an exclusive lock on the handle; safe to call concurrently with read-only operations on other threads.
- **`verify` coverage & `output_map`:** Holes with normalized Chebyshev radius $< \text{sol.min\_norm\_radius}$ are intentionally exempted. When both `prob` and `sol` carry an `output_map`, `verify()` checks output dimension `ny` and exact projected laws across all regions (after reloading a `.mpqpbin`, call `prob.set_output_map(...)` first if you also want output-map verification).

</details>

---

## 2. `Solution`, `Evaluator` & Large-Scale Runtimes

### `Solution` I/O, Quick Eval & Region Inspection

```python
sol = empqp.Solution.load("sol.empqpsol")
sol.save("sol.empqpsol")

res1 = sol.eval(theta_1d)                                    # SingleEvalResult(z, region_id, status); check status == EvalStatus.HIT_EXPLICIT (misses zero z)
resB = sol.eval(thetas_2d, threads=4, return_jacobian=True)  # BatchEvalResult(z, region_ids, status, fz_jacobian)
```

| Property / Method | Returns | Description |
|---|---|---|
| `sol.dims` / `sol.num_regions` / `sol.num_halfspaces` | `(n, m, p, ny, n_hs)` / `int` | Dimensions and sizes; flags: `has_primal_laws`, `has_duals`, `has_value_fn`, `has_output_map`. |
| `sol.domain_normalization()` | `(center, scale, min_rad)` | Parameter-box normalization vectors and `min_norm_radius`. |
| `sol.region_halfspaces(r)` / `sol.region_cheb_ball(r)` | `(A_orig, b_orig)` / `(c_orig, r_norm)` | Region polytope $A\theta \le b$ and Chebyshev ball. |
| `sol.region_active_set(r)` / `sol.region_flags(r)` | `uint32[k]` / `RegionFlags` | Active inequality indices and region diagnostic flags. |
| `sol.region_law(r)` / `sol.region_output_law(r)` | `(F_z, g_z)` / `(F_y, g_y)` | Affine primal law $z^* = F_z\theta + g_z$ or projected output law. |
| `sol.region_duals(r)` / `sol.region_value_fn(r)` | `(idx, F_lam, g_lam)` / `(Q, c, d)` | Dual laws (`compute_duals=True`) and $V^*(\theta) = \frac{1}{2}\theta^\top Q\theta + c^\top\theta + d$ (`compute_value_fn=True`). |
| `sol.geometry_arrays()` | `SolutionGeometry` | Bulk in-memory CSR geometry read (zero temp files). |
| `sol.plot_regions(**kw)` / `sol.plot_control(*, surface_3d=False, **kw)` | `(fig, ax)` | Shortcuts to `empqp.viz` (requires `empqp[viz]`). |

### Online & Large-Partition Runtimes

| Runtime | Constructor | Key Methods | Domain Box Check |
|---|---|---|---|
| **`Evaluator`** | `sol.evaluator(problem=None, *, fallback=EXPLICIT_ONLY, precision=ADAPTIVE_EFT_106, index_mode=PARETO_SLIM, tol=1e-7, threads=0)` | `eval_single`, `eval_batch`, `memory_report()`, `wcet_bounds()` | Enforces `[lb_th, ub_th]` & `G_th` |
| **`HybridEvaluator`** | `sol.hybrid_evaluator(problem, *, top_k, ranking=CROSS_EXACT, precision=ADAPTIVE_EFT_106)` | `eval_single`, `eval_batch`, `eval_trajectory`, `memory_report()` | Enforces `[lb_th, ub_th]` & `G_th` |
| **`CertifiedActiveSetTree`** | `prob.build_cert_tree(*, target_max_iters=6, max_depth=16, max_leaves=0, max_memory_bytes=0, max_cert_states_per_leaf=0, allow_oblique_splits=True, threads=0)` | `report()`, `eval_single`, `eval_batch(thetas, *, threads=0)` | None (solves any feasible $\theta$) |
| **`OnlineSolver`** | `prob.online_solver()` | `solve(theta_1d)`, `solve_batch(thetas_2d, *, threads=1, return_objective=True, return_status=True, return_kkt=False, return_iters=False, return_jacobian=False, return_active_sets=False)` | None (solves any feasible $\theta$) |

<details>
<summary>Detailed semantics & edge cases (threads, tolerances, Jacobians, memory reports)</summary>

- **Build vs query threads:** In `Evaluator(..., threads=T)`, `threads` controls index **build** threads; pass `threads=...` to `eval_batch(...)` for parallel queries.
- **`return_jacobian=True`:** `sol.eval(..., return_jacobian=True)` requires a 2D `(B, p)` batch input.
- **Fixed dimensions (`lb_th[j] == ub_th[j]`):** `Evaluator` folds fixed dimensions into `g_z` and reports `0` in Jacobian column `j`, while `OnlineSolver` returns the raw parametric partial derivative.
- **`OnlineSolver.solve_batch(..., return_active_sets=True)`:** `active_mask` has shape `(K, m)` (`m = m_ineq + m_eq`); active inequality columns `[0..m_ineq-1]` are `1` and equality columns `[m_ineq..m-1]` are always `0`.
- **`Evaluator` domain check, tolerances & fallback:** Queries outside `[lb_th, ub_th]` or $G_\theta \theta \le h_\theta$ return `OUT_OF_DOMAIN` before any fallback. `tol` is in normalized $[-1, 1]^p$ coordinates. Under `FallbackPolicy.ONLINE`, explicit hits require halfspace slack $\le 10^{-12}$, so points inside skipped `< radius` thin regions automatically escalate to `OnlineSolver` for exact optimality. `FallbackPolicy.NEAREST_REGION` snaps within $\approx 10^{-3}$: when `problem=None`, farther misses return `OUT_OF_DOMAIN`; when `problem` is supplied, snapped laws are primal-checked and misses/violations cascade to `OnlineSolver`.
- **`EvaluatorMemoryReport` (`MAX_SPEED`):** `exact_cold_hrep_bytes` is already included inside `cold_hrep_i8_bytes` (`total_bytes` is the true sum).
- **`HybridEvaluator` ranking strings:** Accepts both Python and CLI names: `'cross-exact'`, `'cross-zero-lp'`/`'cross-0lp'`, `'exact-cheb'`/`'cheb-exact'`, `'stored-radius'`/`'stored'`.
- **`CertifiedActiveSetTree`:** Requires `ProblemClass.STRICT_CONVEX_QP` (including equality-nullspace SPD). Defaults of `0` select C defaults (`32768` leaves, `48 MiB`, `2048` states/leaf). Set `allow_oblique_splits=False` for faster builds in higher dimensions ($p \ge 5$).

</details>

---

## 3. Embedded C99 Code Generation

```python
gen = sol.generate_c99(
    prefix="empqp_ctrl",        # valid C99 identifier (excludes ISO C99 §7.26 prefixes: is*, to*, str*, mem*, ...)
    index="fast_bst",           # "fast_bst" (default), "tondel", or "bvh"
    scalar="f64",               # compute precision: "f64" or "f32"
    boundary="auto",            # "auto", "strict", "extrapolate", or "clamp_domain"
    storage_scalar=None,        # optional Flash storage precision ("f32" with scalar="f64")
    u_indices=None,             # optional 0-based primal output indices (e.g. [0])
    output_clip_min=None,       # optional (n_out,) lower clip bounds (-inf allowed)
    output_clip_max=None,       # optional (n_out,) upper clip bounds (+inf allowed)
    clip_prune_saturated=False, # LP-verified pruning of saturated regions (fast_bst + finite clip)
    single_header=False,        # emit single-header <prefix>.h (#define <UPPER>_IMPLEMENTATION)
    out_dir=None,               # if set, writes files immediately
)
# Returns GeneratedC99(prefix, header, source, wcet: CodegenReport, single_header) with gen.write(out_dir)
```

| Parameter | Options & Behavior |
|---|---|
| `index` | `fast_bst` *(default)*: fastest inlined/table unique-law BST (rejects `boundary="strict"`). `tondel`: exact OHDD tree. `bvh`: exact bounding-box tree. |
| `boundary` | `auto` (`extrapolate` for `fast_bst`, `strict` for `tondel`/`bvh`), `strict`, `extrapolate`, `clamp_domain` (clamps to `[lb_th, ub_th]`). |
| `scalar` / `storage_scalar` | `f64` or `f32` compute; `storage_scalar="f32"` with `scalar="f64"` halves Flash table size. |
| `output_clip_min`/`max` + `clip_prune_saturated` | Clips outputs and zeroes saturated Jacobian rows; `clip_prune_saturated=True` prunes LP-verified saturated regions. |
| `wcet` (`CodegenReport`) | `flash_bytes_total`, `stack_bytes_est`, `worst_case_flops`, `worst_case_halfspace_dots`, `fast_bst_n_unique_laws`, `fast_bst_is_inlined`, `fast_bst_pruned_saturated`, `ohdd_*`. |

<details>
<summary>Advanced tuning arguments & codegen semantics</summary>

- **Tuning kwargs:** `emit_static_asserts=True`, `tol_override=None`, `law_dedup_tol=None` (default `1e-9`), `inline_node_limit=None` (`0` forces table loop; default `128`), `fast_bst_max_nodes=0`, `max_bvh_leaf_size=0`, `ohdd_max_leaf=0`, `ohdd_max_depth=0`, `ohdd_max_nodes=0`, `ohdd_enable_dag=False`, `ohdd_max_dual=0`, `ohdd_eps_frag=0.0`.
- **Law deduplication & `_locate`:** In `fast_bst`, regions sharing an identical projected law within `law_dedup_tol` merge; `_locate` / `region_id_out` returns the canonical representative region ID of the unique law (always valid for `_eval_region`).
- **Flash estimate & `clip_prune_saturated`:** `wcet.flash_bytes_total` estimates lookup-table payload bytes (excluding compiler `.rodata` alignment padding and `.text` kernel code; check your target linker `.map` for final Flash). Inline mode (`fast_bst_is_inlined=True`) adds a conservative `-Os`-calibrated branch+literal estimate. `clip_prune_saturated=True` is all-or-nothing LP certification: generation fails cleanly if any pruned candidate cannot be LP-certified equivalent under extrapolation.
- **Pure `scalar="f32"` on stiff partitions:** Single-precision `float` ($\varepsilon_{\text{f32}} \approx 1.2 \times 10^{-7}$) is accurate on well-conditioned 1D–5D controllers, but on stiff partitions with thin regions ($r_{\min} \lesssim 10^{-5}$) and high-gain laws ($\|F\| \cdot \text{scale} \sim 10^5$–$10^6$), pure `f32` compute can suffer cancellation or `THIN` ($10^{-5}$) misrouting; use `scalar="f64"` or mixed `scalar="f64", storage_scalar="f32"` (half Flash, `~1e-5` accuracy) together with `output_clip`.
- **Output rows & domain:** Always exports primal rows $z^*$ (`u_indices` or all $n$), not `output_map` $y^*$. `clamp_domain` clamps to the axis box `[lb_th, ub_th]` (not $G_\theta \theta \le h_\theta$) across `_eval`, `_eval_fast`, `_eval_with_jacobian`, and `_eval_region`.
- **Overflow, NULL & compiler flags:** Intermediate non-finite overflow is caught **before** `output_clip` (returns `OUT_OF_DOMAIN`, zero-fills `u_out`). `theta == NULL` returns `EMPQP_CG_ERR_NULL (-1)` and zero-fills `u_out`. Do **not** compile generated C99 with `-ffast-math`/`-Ofast` (use `-O2`/`-O3`).
- **`single_header=True`:** Emits self-contained `<prefix>.h` (`#ifdef <UPPER>_IMPLEMENTATION`) plus a 5-line `<prefix>.c` wrapper.
- **`ohdd_enable_dag`:** `tondel` already runs post-build bottom-up DAG compaction automatically; `ohdd_enable_dag=True` enables top-down Zobrist memoization (disables Stage-4 path-cut clipping and can increase Flash/nodes on oblique MPC — keep default `False`).

</details>

---

## 4. Linear MPC Builder (`empqp.mpc`)

Pure-NumPy discrete-time linear MPC builder ($x_{k+1} = A x_k + B u_k$), re-exported at top level:

```python
P = empqp.dare(A, B, Q, R, max_iter=500, tol=1e-12)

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

| Helper | Purpose |
|---|---|
| `mpc.to_problem()` / `mpc.solve(**kw)` | Condense to `Problem` (automatically attaches $u_0^*$ `output_map`) or solve directly. |
| `mpc.bounds` / `mpc.meta` | Parameter box `(lb_th, ub_th)` and `MpcModelMeta` block layout. |
| `mpc.pack_theta(x0, *, ref=None, u_prev=None)` | Pack physical state/reference/previous-input into $\theta$. |
| `mpc.extract_u0(z)` / `mpc.extract_u_sequence(z)` | Extract first control action or full $(N, m_u)$ trajectory. |
| `mpc.u0_clip_bounds()` / `mpc.generate_c99(sol, *, auto_clip_u=False, **kw)` | Export C99 controller for $u_0^*$ with optional automatic actuator clipping. |
| `empqp.build_linear_mpc(...)` / `empqp.condense_matrices(...)` | Functional builders returning `(Problem, MpcModelMeta)` or `(mats_dict, MpcModelMeta)`. |

<details>
<summary>MPC condensing notes (<code>C_ref</code>, <code>G_x</code>/<code>G_u</code>, condensed value function)</summary>

- When `C_ref` is given, `Q` and `P` have shape `(n_y, n_y)` (output dimension), not `(n_x, n_x)`.
- Stage constraints `G_x x_k + G_u u_k <= g_stage`: `G_u=None` applies to $k = 1, \dots, N$ (or $N-1$ if `constrain_terminal_state=False`); passing `G_u` (even zeros) applies to $k = 0, \dots, N-1$ (zero-`G_u` rows at $k=0$ lift to $G_\theta$).
- Condensed mpQP omits the $U$-independent term $\frac{1}{2} x_0^\top Y x_0$, so `region_value_fn(r)` gives $V_{\text{cond}}^*(x_0)$ rather than the full uncondensed MPC cost.

</details>

---

## 5. Visualization (`empqp.viz`)

Install with `pip install "empqp[viz]"`. All functions accept a `Solution` or an `.empqpsol` path:

| Function | Signature (keyword-only `*` enforced) | Purpose |
|---|---|---|
| `region_polygons_2d` | `(sol, dims=(0, 1), fixed=None, bounds=None, max_regions=25000)` | Exact CCW 2D polygons (NumPy only) |
| `region_intervals_1d` | `(sol, *, bounds=None, max_regions=5000)` | Exact 1D intervals (NumPy only) |
| `color_polygons_2d` | `(polygons, *, n_colors=8)` | Fast planar graph coloring |
| `plot_regions` | `(sol, *, dims=(0, 1), fixed=None, bounds=None, ax=None, cmap="tol_light", graph_coloring=True, infeasible_hatch=True, domain_polytope=None, ...)` | 1D/2D vector critical-region partition |
| `plot_control_law` | `(sol, *, output_index=0, use_output_map=False, dims=(0, 1), fixed=None, bounds=None, rasterized=True, ...)` | 1D curve or 2D heatmap (`rasterized=True` keeps SVG exports compact) |
| `plot_control_surface_3d` | `(sol, *, output_index=0, use_output_map=False, dims=(0, 1), color_by="region", cmap=None, project_regions=False, ...)` | Exact vector 3D piecewise-affine surface |
| `plot_value_surface_3d` | `(sol, *, dims=(0, 1), color_by="value", cmap=None, show_seams=True, ...)` | Exact 3D piecewise-quadratic $V^*(\theta)$ (`compute_value_fn=True`) |
| `save_figure` / `apply_publication_style` | `save_figure(fig, path, *, dpi=240, svg_fonttype="path")` · `apply_publication_style(ax=None, *, is_3d=False)` | Publication styling & PNG/SVG/PDF export |

- **Palettes (`PALETTES`):** Discrete region palettes `"tol_light"`, `"nordic"`, `"ocean"`, `"okabe"`, `"paper"`, `"mineral"`; continuous diverging colormap `"vik_soft"` (for scalar surfaces, not in `PALETTES`).

---

## 6. PyTorch & CUDA (`empqp.torch_layer`, `empqp.cuda`)

```python
# Stateful torch.nn.Module (auto-selects CUDA if empqp-cuda + GPU are present, else CPU)
with empqp.QpLayer(sol, problem=None, device="auto", on_miss="raise", threads=1) as layer:
    z_star = layer(theta)  # theta: 1D (p,) or 2D (B, p) float32/float64 torch.Tensor

# Functional helper
z_star = empqp.torch_eval(sol, theta, device="auto", on_miss="raise", threads=1, prev_regions=None)
```

- **`problem` & output vector:** Passing `problem=prob` enables `FallbackPolicy.ONLINE` on interior explicit misses (`problem=None` uses `EXPLICIT_ONLY`); on CUDA, explicit lookup uses `CudaParetoTable`'s `~1e-8` boundary tolerance (whereas CPU tightens explicit hits to `1e-12` to also catch sub-`1e-8` skipped thin slits). `QpLayer` always outputs the full primal vector $z^*(\theta)$ (slice `z[..., :m_u]` for $u_0^*$).
- **`on_miss`:** `"raise"` (default), `"nan"`, or `"zero"`. Under `on_miss="nan"`, masked losses (`grad_z == 0` on missed rows) produce clean zero gradients without `0 * NaN` poisoning, while unmasked non-zero gradients still propagate `NaN`.
- **Direct CUDA (`pip install "empqp[cuda]"`):**
  - `CudaParetoTable` ($p \le 32, n \le 32, |W_r| \le 64$): `from_solution` / `from_files` → `eval_numpy`, `eval_torch`, `eval_torch_differentiable`.
  - `CudaExplicitTable` ($n > 32$): `from_empqpsol(path, precision=CudaPrecision.F32, tol=None, device_id=0)`.

<details>
<summary>PyTorch device, dtype & serialization notes</summary>

- `QpLayer`'s device is fixed at construction (`device="cuda"` or `"cpu"`). Moving across devices (`.to("cuda")`/`.cuda()`/`.cpu()`) raises `RuntimeError`; non-`float32`/`float64` casts (`.half()`/`.bfloat16()`) raise `TypeError`.
- Because `QpLayer` owns a native C/CUDA handle, persist model weights with `state_dict()` and reconstruct `QpLayer(sol, ...)` rather than `copy.deepcopy(model)` or `torch.save(model)`.

</details>

---

## 7. Status Codes, Enums & Troubleshooting

### `SolveStatus`

| Status (`Python` / `C99`) | Meaning & Action |
|---|---|
| `SOLVED` (`0`) | Complete partition computed. |
| `INFEASIBLE` (`1`) | No feasible $z$ exists on $\Theta$. Check constraint signs via `prob.online_solver().solve(th0)`. |
| `EMPTY_DOMAIN` (`2`) | Parameter box and $G_\theta \theta \le h_\theta$ have empty interior. Check `lb_th <= ub_th`. |
| `NON_CONVEX` (`3`) | Symmetric $H$ has a negative eigenvalue on the equality nullspace. |
| `UNBOUNDED` (`4`) | Objective unbounded below (often missing variable bounds in mpLP/PSD-QP). |
| `INVALID_INPUT` (`5`) | Non-finite float, bad shape, or `radius < 1e-10`. Inspect `EmpqpError.message`. |
| `TIME_LIMIT` (`6`) / `REGION_LIMIT` (`7`) / `MEMORY_LIMIT` (`8`) | Resource cap reached (CLI JSONL emits `TimeLimitReached` / `RegionLimitReached` / `MemoryLimitReached`). `REGION_LIMIT` returns `sol=None`; `LIPSCHITZ` preserves observed norms/witnesses. Raise limits, use `COUNT_ONLY`/`LIPSCHITZ`, or switch to `CertTree`/`HybridEvaluator`. |
| `NUMERICAL_ERROR` (`9`) | Conditioning exceeded tolerance (or `strict_radius_cut=True` hit a straddling radius). Rescale problem near $O(1)$. |

### `VerifyStatus`

| Status | Meaning |
|---|---|
| `NOT_RUN` (`-1`) / `PASS` (`0`) | Verification skipped / all audits passed (`max_kkt_err <= 1e-9`). |
| `STRUCTURAL_ERROR` (`1`) / `HREP_MISMATCH` (`6`) / `INTERIOR_FAILURE` (`7`) | Malformed solution or geometry mismatch against `prob`. |
| `FAILED_KKT` (`2`) / `OVERLAP` (`3`) / `UNCOVERED_GAP` (`4`) | Optimality, overlap, or coverage violation (`fail_reasons` gives details). |
| `UNRESOLVED_COVERAGE` (`5`) | Coverage check timed out; increase `timeout_s`. |

### Enum & Dataclass Index

- **Errors & Solving:** `ErrorCode`, `SolveStatus`, `ProblemClass`, `SinkMode`, `RegionFlags`, `VerifyStatus`, `AuditStatus`
- **Online & Hybrid:** `IndexMode`, `FallbackPolicy`, `EvalPrecision`, `EvalStatus`, `TopKRanking`, `HybridPath`, `OnlineStatus`
- **Codegen:** `CodegenIndexMode`, `CodegenBoundaryPolicy`, `CodegenScalar`, `CodegenStorageScalar`
- **Dataclasses & Exceptions:** `SolveStats`, `RegionView`, `SolutionGeometry`, `VerifyReport`, `FairAuditReport`, `SingleEvalResult`, `BatchEvalResult`, `EvaluatorMemoryReport`, `EvaluatorWcetBounds`, `CertTreeReport`, `CertSingleResult`, `CertBatchResult`, `HybridMemoryReport`, `HybridSingleResult`, `HybridBatchResult`, `OnlineSolveResult`, `OnlineBatchResult`, `CodegenReport`, `GeneratedC99`, `EmpqpError` (subclass of `RuntimeError` with `.code`, `.message`, `.stats`).

<details>
<summary>Key return dataclass fields (<code>VerifyReport</code>, <code>CertTree*</code>, <code>Hybrid*</code>, <code>Online*</code>)</summary>

| Dataclass | Fields |
|---|---|
| `VerifyReport` | `passed`, `status`, `structural_errors`, `kkt_failures`, `interior_failures`, `hrep_mismatches`, `overlap_errors`, `true_gaps`, `unresolved_gaps`, `max_kkt_err`, `elapsed_secs`, `fail_reasons` |
| `CertTreeReport` | `total_leaves`, `certified_leaves`, `all_certified`, `certified_max_iters`, `certified_max_flops`, `max_depth`, `unique_factors`, `memory_bytes`, `build_secs` |
| `CertSingleResult` | `z`, `ok`, `used_fallback`, `certified_leaf`, `leaf_id`, `iters`, `actual_flops`, `kkt_res` |
| `CertBatchResult` | `z`, `n_queries`, `n_ok`, `n_fallbacks`, `n_certified_leaf_hits`, `max_iters`, `max_actual_flops`, `max_kkt_res`, `budget_violations` |
| `HybridSingleResult` | `z`, `path`, `status`, `region_id`, `iterations`, `objective`, `kkt_residual` |
| `HybridBatchResult` | `z`, `paths`, `status`, `region_ids`, `iterations` |
| `OnlineSolveResult` | `z`, `objective`, `status` |
| `OnlineBatchResult` | `z`, `objective`, `status`, `kkt_residual`, `iterations`, `fz_jacobian`, `active_mask` |

</details>
