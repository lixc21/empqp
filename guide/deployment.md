# Solving, Deployment & Verification

This guide walks through choosing the right workflow — from offline explicit tables and verification to embedded C99 controllers, GPU/PyTorch layers, and billion-region streaming.

---

## 1. Offline Solving & Independent Verification

Solve offline to build a verified lookup table (with automatic symmetry reduction and optional `compute_duals=True` / `compute_value_fn=True`). Enable `verify=True` (or `empqp-cli verify`) to independently audit structure, pairwise overlaps, domain coverage (up to `radius`), and original-coordinate KKT optimality ($\le 10^{-9}$).

```python
sol, stats = prob.solve(threads=4, radius=1e-7, verify=True)
```

```bash
empqp-cli solve problem.mpqpbin --threads 4 --radius 1e-7 --verify --out solution.empqpsol
empqp-cli verify problem.mpqpbin solution.empqpsol --threads 4
```

- **Radius boundary policy:** By default (`strict_radius_cut=False`), certified radius intervals straddling `radius` continue safely instead of aborting. Pass `strict_radius_cut=True` (`--strict-radius-cut`) to fail closed (`NUMERICAL_ERROR`) whenever an interval straddles `radius`.
- Status codes and troubleshooting: [Python API Reference](reference/python-api.md#7-status-codes-enums-troubleshooting).

---

## 2. CPU Evaluation

Use `sol.eval(theta)` for quick single-point or batched queries, or construct a reusable `Evaluator` for online fallback and custom layouts:

```python
single = sol.eval(np.array([0.2, -0.1]))
batch  = sol.eval(thetas_2d, threads=4, return_jacobian=True)

with sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev:
    batch = ev.eval_batch(thetas_2d, threads=4)
```

| Index Mode (`IndexMode` / `--mode`) | Best For | Trade-off |
|---|---|---|
| `PARETO_SLIM` / `pareto-slim` *(default)* | General CPU deployment | Balanced speed & RAM |
| `MAX_SPEED` / `max-speed` | Minimum latency | Highest RAM |
| `TONDEL_OHDD` / `tondel` | Small/medium partitions ($p \le 5$) | Fast decision tree |
| `ULTRA_SLIM` / `ultra-slim` | Large partitions in tight RAM | Lowest RAM |

---

## 3. Embedded C99 Controllers

Export standalone zero-dependency C99 code (`<prefix>.h` / `<prefix>.c`, or `--single-header`) with `sol.generate_c99(...)`, `mpc.generate_c99(...)`, or `empqp-cli codegen-c`:

- **Freestanding C99:** Uses only `<stdint.h>` and `<stddef.h>` — zero `malloc`, zero `libm`, zero recursion, **0 B** `.data`/`.bss` RAM.
- **Strict compiler clean:** Passes `-std=c99 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wfloat-equal -Werror` and `arm-none-eabi-gcc`.
- **Upfront resource report:** Reports Flash size (`flash_bytes_total`), estimated stack, and worst-case FLOPs before flashing.

### Choosing Index Mode & Boundary Policy

| Option | Values | When to Use |
|---|---|---|
| **`index`** | `fast_bst` *(default)* | Fastest execution (inlined or compact table unique-law BST); skips leaf halfspace checks (`extrapolate` / `clamp_domain` only). |
| | `tondel` | Exact leaf halfspace check + decision tree; supports `strict` boundary checking. |
| | `bvh` | Exact leaf halfspace check for larger partitions; supports `strict`, `extrapolate`, and `clamp_domain`. |
| **`boundary`** | `auto` *(default)* | Picks `extrapolate` for `fast_bst` and `strict` for `tondel`/`bvh`. |
| | `extrapolate` | Extends neighboring affine law across domain boundaries (no hard boundary cliff). |
| | `clamp_domain` | Clamps $\theta$ to the axis-aligned box `[lb_th, ub_th]` before lookup (zeroes clamped Jacobian columns). |
| | `strict` | Rejects out-of-domain points and infeasible holes (`tondel` / `bvh` only). |
| **Flash & clipping** | `storage_scalar="f32"` | Mixed precision: `f64` compute with `f32` Flash tables (~2× smaller Flash). |
| | `output_clip_min`/`max` + `clip_prune_saturated=True` | Clamps outputs (supports `±inf` one-sided) and LP-verifies pruning of saturated regions for smaller trees. |
| | `single_header=True` | Emits self-contained `<prefix>.h` (`#define <UPPER>_IMPLEMENTATION`) plus a 5-line `<prefix>.c` wrapper. |

```python
gen = mpc.generate_c99(
    sol,
    prefix="di_mpc",
    index="fast_bst",           # default; use "tondel" or "bvh" if you need boundary="strict"
    scalar="f32",               # or scalar="f64", storage_scalar="f32" for mixed precision
    auto_clip_u=True,           # applies mpc's u0 bounds
    clip_prune_saturated=True,  # LP-verified pruning of saturated regions
    out_dir="./gen_c",
)
print(f"Flash est.: {gen.wcet.flash_bytes_total:,} B | Stack: {gen.wcet.stack_bytes_est} B | FLOPs: {gen.wcet.worst_case_flops}")
```

Firmware integration ([Python](https://github.com/lixc21/empqp/blob/main/examples/python/03_export_embedded_c99.py) · [C](https://github.com/lixc21/empqp/blob/main/examples/c/codegen_c99.c)):

```c
#include "di_mpc.h"

void control_isr(const float theta[DI_MPC_N_PARAMS], float u_out[DI_MPC_N_OUT]) {
    uint32_t region_id = DI_MPC_REGION_NONE;
    empqp_cg_status_t st = di_mpc_eval(theta, u_out, &region_id);
    if (st == EMPQP_CG_OK || st == EMPQP_CG_EXTRAPOLATED) {
        /* Normal hit (or clamped/extrapolated boundary): u_out is ready. */
    } else if (st == EMPQP_CG_THIN) {
        /* tondel/bvh f32 facet band (0 < viol <= 1e-5): fine with output_clip,
           or fall back to an f64 / safe law if strict < 1e-6 feasibility is needed. */
    } else {
        /* OUT_OF_DOMAIN (2), NOT_FOUND (3), ERR_NULL (-1): u_out is zero-filled.
           Command your safe fallback state here instead of assuming 0 is safe. */
    }
}
```

!!! warning "Safety-critical MCU notes"
    - `fast_bst` omits leaf halfspace verification and returns `EMPQP_CG_OK` even inside infeasible holes — pair it with `output_clip` and physical state/safety checks, or use `index="tondel"` / `"bvh"` with `boundary="strict"`.
    - `boundary="clamp_domain"` clamps to the axis-aligned box `[lb_th, ub_th]`, not arbitrary polytopic cuts $G_\theta \theta \le h_\theta$.
    - Codes `0 (OK)`, `1 (THIN)`, and `4 (EXTRAPOLATED)` carry valid outputs; negative codes (`EMPQP_CG_ERR_NULL = -1`), `2 (OUT_OF_DOMAIN)`, and `3 (NOT_FOUND)` zero-fill `u_out`. Default `fast_bst f32` stays near `~1e-7` facet accuracy without `THIN` slack; on `tondel`/`bvh` `f32`, handle `THIN` with `output_clip` or an `f64` fallback if strict `< 1e-6` feasibility is required.
    - **Narrow high-gain regions:** If `stats.n_thin_traversed > 0`, regions narrower than `radius` (default `1e-7`) were skipped (exempted by `verify`). Lower `radius` (down to `1e-10`) to keep them explicitly, or use `Evaluator(prob, fallback=FallbackPolicy.ONLINE)` to catch skipped gaps automatically.
    - **Pure `scalar="f32"` vs mixed precision on stiff partitions:** Single-precision `float` ($\varepsilon_{\text{f32}} \approx 1.2 \times 10^{-7}$) works cleanly on well-conditioned 1D–5D controllers, but on stiff high-dimensional partitions with very thin regions ($r_{\min} \lesssim 10^{-5}$) and large law gains ($\|F\| \cdot \text{scale} \cdot \varepsilon_{\text{f32}} \not\ll \|u\|$), pure `f32` arithmetic can amplify rounding and `THIN` ($10^{-5}$) tolerances into large errors. Use `scalar="f64"` — or **`scalar="f64", storage_scalar="f32"`** for half-Flash mixed precision — and always pair actuator outputs with `output_clip` (`auto_clip_u=True`).
    - **Do not compile with `-ffast-math` or `-Ofast`:** fail-closed `NaN`/`Inf` input and overflow guards rely on IEEE-754 non-finite arithmetic; use `-O2` or `-O3`.

---

## 4. NVIDIA GPU and PyTorch

Install with `pip install "empqp[torch,cuda]"`.

### Differentiable PyTorch Layer (`QpLayer`)

Wraps a `Solution` as a `torch.nn.Module` (auto-selects CUDA or CPU) with exact analytical gradients $F_r = \partial z^*/\partial \theta$ inside each region ([example](https://github.com/lixc21/empqp/blob/main/examples/pytorch/differentiable_qp_layer.py)):

```python
import torch
import empqp

lb, ub = mpc.bounds
with empqp.QpLayer(sol, device="auto", on_miss="raise") as layer:
    u = torch.rand(1024, sol.p, dtype=torch.float64, device=layer.device)
    lb_t = torch.as_tensor(lb, dtype=torch.float64, device=layer.device)
    ub_t = torch.as_tensor(ub, dtype=torch.float64, device=layer.device)
    theta = (lb_t + (ub_t - lb_t) * u).detach().requires_grad_(True)
    z_star = layer(theta)
    (0.5 * (z_star ** 2).sum()).backward()
```

- Pass `problem=prob` to enable `FallbackPolicy.ONLINE` on interior misses (`problem=None` uses `EXPLICIT_ONLY`). `QpLayer` always outputs the full primal vector $z^*(\theta)$ (slice `z[:, :m_u]` for $u_0^*$).
- Use `on_miss="nan"` (or `"zero"`) when queries can fall outside the feasible domain; masked losses (`loss = (z[valid]**2).mean()`) produce clean finite gradients without `0 * NaN` poisoning.
- `QpLayer`'s device is fixed at construction (`device="cuda"` or `"cpu"`). Save surrounding weights with `state_dict()` and reconstruct `QpLayer(sol, ...)` rather than `copy.deepcopy(model)`.

### High-Throughput GPU Batching (`CudaParetoTable`)

For non-differentiable GPU rollouts with $O(1)$ trajectory warm-starting (`prev_regions`):

```python
with empqp.CudaParetoTable.from_solution(sol, prob, threads=4) as table:
    z, prev_reg, _, timing = table.eval_torch(theta_cuda, return_regions=True, record_timing=True)
    z_next, _, _, _ = table.eval_torch(theta_next, prev_regions=prev_reg)
```

Supports $p \le 32$, $n \le 32$, $\le 64$ active constraints/region, and tree depth $\le 256$; for larger $n$, use `CudaExplicitTable` (`--mode legacy`) or CPU.

---

## 5. Large-Scale Streaming, Lipschitz & Real-Time Trees

When a partition is too large to keep in RAM or cache, pick the runtime that fits your goal:

| Goal | Mode | Entry Point | Enforces `[lb_th, ub_th]` / `G_th`? |
|---|---|---|---|
| **Exact global Lipschitz constant** | `SinkMode.LIPSCHITZ` | `prob.solve(sink_mode=SinkMode.LIPSCHITZ, max_mem_bytes=...)` / `empqp-cli solve --sink lipschitz` | Yes (regions with `r >= radius`) |
| **Billion-region count / custom stream** | `COUNT_ONLY` / `on_region` | `prob.solve(sink_mode=SinkMode.COUNT_ONLY)` / `prob.solve(on_region=fn)` | Yes |
| **Bounded-iteration online solve** | `CertifiedActiveSetTree` | `prob.build_cert_tree(target_max_iters=6)` / `empqp-cli eval-cert-tree` | No (solves any feasible $\theta$) |
| **Compact Top-$K$ + online fallback** | `HybridEvaluator` | `sol.hybrid_evaluator(prob, top_k=128)` / `empqp-cli eval-hybrid` | Yes |
| **Direct online QP/LP** | `OnlineSolver` | `prob.online_solver()` | No (solves any feasible $\theta$) |

```python
# Constant-memory streaming Lipschitz constant of u0* (LinearMpc attaches u0 as output_map)
_, stats = mpc.to_problem().solve(
    sink_mode=empqp.SinkMode.LIPSCHITZ,
    max_mem_bytes=4 << 30,  # auto-triggers domain decomposition; logs live max_L2 on stderr
    threads=4,
)
print(f"L2={stats.lipschitz_spectral_norm:.4f}, worst theta={stats.lipschitz_worst_center}")
```

```bash
empqp-cli solve large.mpqpbin --threads 8 --sink lipschitz --lip-rows 0 --max-mem 16GB --timeout 0
empqp-cli eval-cert-tree problem.mpqpbin --max-iters 6 --max-mem-mb 32 --queries 10000 --verify-kkt
```

!!! note "Streaming Lipschitz & CLI `.mpqpbin` tips"
    - `SinkMode.LIPSCHITZ` evaluates all critical regions with normalized Chebyshev radius $\ge \text{radius}$. Keep default `radius=1e-7` for certification and check `stats.n_thin_traversed`.
    - For strictly convex mpQPs the PWA solution is continuous, so `L2` is the exact global Lipschitz constant; on mpLP/PSD-QP, the solution can jump across switching boundaries, so `L2` is the maximum per-region Jacobian norm (not a bound across jumps).
    - Set `--max-mem` / `max_mem_bytes` large enough for at least one active decomposition leaf plus recursion overhead (typically several MiB+); overly tight budgets return `MEMORY_LIMIT` while still preserving the best observed Lipschitz norm and worst witness.
    - `.mpqpbin` files do not store `output_map`, so pass `--lip-rows 0,...` when running CLI `--sink lipschitz` on a saved MPC `.mpqpbin` to measure $u_0^*$ instead of the full horizon sequence $z^*$.
