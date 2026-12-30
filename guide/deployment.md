# Solving, Deployment & Verification

Once you have built a problem, empQP lets you solve it offline, verify the result, and deploy the exact solution wherever it needs to run.

---

## 1. Offline Solving and Verification

Call `prob.solve(verify=True)` to build the explicit partition and run an independent verification pass in one step:

```python
sol, stats = prob.solve(threads=4, verify=True)
```

```bash
empqp-cli solve problem.mpqpbin --threads 4 --verify --out solution.empqpsol
```

The verifier shares no code with the solver. It checks that regions do not overlap, cover the parameter domain (down to `radius`, default `1e-7`), and satisfy the optimality conditions within `1e-9`.

If your problem has very thin regions from high gains, you can either lower `radius` (down to `1e-10`) or enable online fallback at evaluation time so any tiny skipped region is solved on the fly.

---

## 2. CPU Evaluation

For quick queries, call `sol.eval(theta)` directly. For repeated evaluation or automatic online fallback, create a reusable `Evaluator`:

```python
single = sol.eval(np.array([0.2, -0.1]))
batch  = sol.eval(thetas_2d, threads=4, return_jacobian=True)

with sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev:
    batch = ev.eval_batch(thetas_2d, threads=4)
```

The default index (`PARETO_SLIM`) balances speed and memory. Switch to `MAX_SPEED` for lowest latency, `ULTRA_SLIM` for tight RAM budgets, or `TONDEL_OHDD` for small-to-medium partitions.

---

## 3. Embedded C99 Controllers

Export standalone C99 code (`<prefix>.h` and `<prefix>.c`, or a single header) with no `malloc`, no math library, no recursion, and zero static RAM:

```python
gen = mpc.generate_c99(
    sol,
    prefix="di_mpc",
    scalar="f32",
    auto_clip_u=True,
    out_dir="./gen_c",
)
print(f"Flash: {gen.wcet.flash_bytes_total:,} B | Stack: {gen.wcet.stack_bytes_est} B | FLOPs: {gen.wcet.worst_case_flops}")
```

### Choosing Options

| Need | Option |
|---|---|
| **Fastest execution (default)** | `index="fast_bst"` — compiles small trees straight into branches; extrapolates smoothly outside the domain. |
| **Strict out-of-domain & hole detection** | `index="tondel"` or `index="bvh"` with `boundary="strict"`. |
| **Half the Flash with double precision math** | `scalar="f64", storage_scalar="f32"`. |
| **Single-file drop-in header** | `single_header=True`. |
| **Actuator limits** | `auto_clip_u=True` (on `LinearMpc`) or `output_clip_min` / `output_clip_max`. |

### Calling from Firmware

```c
#include "di_mpc.h"

void control_isr(const float theta[DI_MPC_N_PARAMS], float u_out[DI_MPC_N_OUT]) {
    uint32_t region_id = DI_MPC_REGION_NONE;
    empqp_cg_status_t st = di_mpc_eval(theta, u_out, &region_id);
    if (st == EMPQP_CG_OK || st == EMPQP_CG_EXTRAPOLATED) {
        /* Normal hit: u_out is ready. */
    } else if (st == EMPQP_CG_THIN) {
        /* Boundary tolerance hit in strict f32 mode: use output clipping or an f64 fallback if needed. */
    } else {
        /* Out of domain or error (u_out is zero-filled): switch to your safe fallback controller. */
    }
}
```

Compile with `-O2` or `-O3` (avoid `-ffast-math` so built-in `NaN`/`Inf` safety checks remain active). For stiff high-dimensional controllers where `float32` loses precision, switch to `scalar="f64"` or mixed precision (`scalar="f64", storage_scalar="f32"`). Full C99 examples: [Python](https://github.com/lixc21/empqp/blob/main/examples/python/03_export_embedded_c99.py) · [C](https://github.com/lixc21/empqp/blob/main/examples/c/codegen_c99.c).

---

## 4. NVIDIA GPU and PyTorch

Install GPU and PyTorch support with `pip install "empqp[torch,cuda]"`.

### Differentiable PyTorch Layer

`QpLayer` wraps a solved table as a `torch.nn.Module` (using CUDA automatically when available) and backpropagates exact analytical gradients through the optimal control law:

```python
import torch
import empqp

lb, ub = mpc.bounds
with empqp.QpLayer(sol, device="auto") as layer:
    u = torch.rand(1024, sol.p, dtype=torch.float64, device=layer.device)
    theta = (torch.as_tensor(lb, device=layer.device)
             + (torch.as_tensor(ub, device=layer.device) - torch.as_tensor(lb, device=layer.device)) * u)
    theta = theta.detach().requires_grad_(True)
    z_star = layer(theta)
    (0.5 * (z_star ** 2).sum()).backward()
```

Pass `problem=prob` to enable online fallback on misses, or `on_miss="nan"` when training with masked losses over domains that include infeasible points. Full script: [`differentiable_qp_layer.py`](https://github.com/lixc21/empqp/blob/main/examples/pytorch/differentiable_qp_layer.py).

### High-Throughput GPU Batching

For non-differentiable rollouts with trajectory warm-starting across time steps:

```python
with empqp.CudaParetoTable.from_solution(sol, prob, threads=4) as table:
    z, prev_reg, _, _ = table.eval_torch(theta_cuda, return_regions=True)
    z_next, _, _, _ = table.eval_torch(theta_next, prev_regions=prev_reg)
```

---

## 5. Large-Scale Streaming and Real-Time Trees

When a problem has too many regions to keep in RAM, choose the mode that fits your task:

| Task | How to Run It |
|---|---|
| **Global Lipschitz bound without storing the table** | `prob.solve(sink_mode=SinkMode.LIPSCHITZ, max_mem_bytes=...)` |
| **Count billions of regions or stream each region** | `prob.solve(sink_mode=SinkMode.COUNT_ONLY)` or `prob.solve(on_region=fn)` |
| **Fast online solving with bounded iterations (no full table)** | `prob.build_cert_tree(target_max_iters=6)` |
| **Keep only the Top-K most important regions + online fallback** | `sol.hybrid_evaluator(prob, top_k=128)` |
| **Direct fixed-parameter QP/LP solving** | `prob.online_solver()` |

```python
_, stats = mpc.to_problem().solve(
    sink_mode=empqp.SinkMode.LIPSCHITZ,
    max_mem_bytes=4 << 30,
    threads=4,
)
print(f"Lipschitz L2 = {stats.lipschitz_spectral_norm:.4f}, worst point = {stats.lipschitz_worst_center}")
```

For full parameter tables, edge-case contracts, and troubleshooting, see the [Python API Reference](reference/python-api.md) and [CLI Reference](reference/cli.md).
