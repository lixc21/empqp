# Solving, Deployment & Verification

From offline solving to CPU lookup, embedded C99, GPU/PyTorch, and billion-region streaming.

## 1. Offline Solving & Independent Verification

Solve offline to build the lookup table (with automatic symmetry reduction and optional `compute_duals=True` / `compute_value_fn=True`). Enable `verify=True` (or `empqp-cli verify`) to independently check for gaps, overlaps, and KKT optimality (`<= 1e-9`).

```bash
empqp-cli solve problem.mpqpbin --threads 4 --radius 1e-7 --verify --out solution.empqpsol
empqp-cli verify problem.mpqpbin solution.empqpsol --threads 4
```

Status codes and troubleshooting: [Python API Reference](reference/python-api.md#status-codes-and-troubleshooting).

## 2. CPU Evaluation

Call `sol.eval(theta)` for single points or 2D batches, or build a reusable `Evaluator` for online fallback and zero-copy buffers:

```python
single = sol.eval(np.array([0.2, -0.1]))
batch  = sol.eval(thetas_2d, threads=4, return_jacobian=True)

with sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev:
    batch = ev.eval_batch(thetas_2d, threads=4)
```

CLI index layouts (`empqp-cli eval-exact`): `pareto-slim` (default balanced), `max-speed` (fastest, more RAM), `tondel` (small/medium $p \le 5$), `ultra-slim` (minimum RAM).

## 3. Embedded C99 Controllers

Export a standalone `<prefix>.h` / `<prefix>.c` pair for microcontrollers with `sol.generate_c99(...)` or `empqp-cli codegen-c`:

- **Self-contained C99:** Only `<stdint.h>` and `<stddef.h>` — zero `malloc`, zero `libm`, zero recursion, **0 B** static RAM (all tables in `const` `.rodata`).
- **Strict & ARM-ready:** Compiles warning-free under `-std=c99 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow` and `arm-none-eabi-gcc`.
- **Upfront metrics:** Reports exact `.rodata` bytes (`flash_bytes_total`), estimated stack, and worst-case FLOPs (`.text` depends on compiler/flags).

```python
gen = sol.generate_c99(
    prefix="di_mpc", index="tondel", scalar="f32", u_indices=[0], out_dir="./gen_c",
)  # index: "tondel" (decision tree) or "bvh" (bounding-box tree); scalar: "f32" or "f64"
print(f"Flash: {gen.wcet.flash_bytes_total:,} B | Stack: {gen.wcet.stack_bytes_est} B | FLOPs: {gen.wcet.worst_case_flops}")
```

Firmware call ([Python](https://github.com/lixc21/empqp/blob/main/examples/python/03_export_embedded_c99.py) · [C](https://github.com/lixc21/empqp/blob/main/examples/c/codegen_c99.c)):

```c
#include "di_mpc.h"

void control_isr(const float theta[DI_MPC_N_PARAMS], float u_out[DI_MPC_N_OUT]) {
    uint32_t region_id = DI_MPC_REGION_NONE;
    empqp_cg_status_t st = di_mpc_eval(theta, u_out, &region_id);
    if (st != EMPQP_CG_OK && st != EMPQP_CG_THIN) { /* fail-closed: u_out is zeroed */ }
}
```

## 4. NVIDIA GPU and PyTorch

Install with `pip install "empqp[torch,cuda]"`.

### Differentiable PyTorch Layer (`QpLayer`)

Wraps a `Solution` as a `torch.nn.Module` (auto-uses CUDA or CPU) with exact analytical gradients $F_r$ inside each region ([example](https://github.com/lixc21/empqp/blob/main/examples/pytorch/differentiable_qp_layer.py)):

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

Use `on_miss="nan"` when inputs can land outside the feasible domain. On switching boundaries, backward uses the selected region.

### High-Throughput GPU Batching (`CudaParetoTable`)

For non-differentiable GPU rollouts with $O(1)$ trajectory warm-starting (`prev_regions`):

```python
with empqp.CudaParetoTable.from_solution(sol, prob, threads=4) as table:
    z, prev_reg, _, timing = table.eval_torch(theta_cuda, return_regions=True, record_timing=True)
    z_next, _, _, _ = table.eval_torch(theta_next, prev_regions=prev_reg)
```

Supports $p \le 32$, $n \le 32$, $\le 64$ active constraints/region, and tree depth $\le 256$; for larger $n$ use `CudaExplicitTable` (`--mode legacy`) or CPU.

## 5. Large-Scale Streaming & Real-Time Trees

When a problem has too many regions for RAM or CPU cache:

| Mode | Best For | Entry Point |
|---|---|---|
| **Streaming sinks** | Count billion-region partitions (`count`), inspect boundaries (`boundary`), or compute exact Lipschitz constants (`lipschitz`) without storing the full table (`--max-mem` auto-splits) | `empqp-cli solve --sink ...` · [`06_large_scale_streaming.py`](https://github.com/lixc21/empqp/blob/main/examples/python/06_large_scale_streaming.py) |
| **Certified tree** | Compact cache-resident warm-start tree built directly from `.mpqpbin` with bounded online iterations (`--max-iters`) | `empqp-cli eval-cert-tree` |
| **Semi-explicit** | Keep Top-$K$ regions for fast lookup; fall back to `OnlineSolver` on misses | `empqp-cli eval-hybrid` |
| **Direct online** | High-dimensional ($p > 15$) or time-varying problems — skip offline partitioning | `prob.online_solver()` |

```bash
empqp-cli solve large.mpqpbin --threads 16 --sink count --max-mem 16GB --timeout 0
empqp-cli solve mpc.mpqpbin --threads 4 --sink lipschitz
empqp-cli eval-cert-tree problem.mpqpbin --max-iters 6 --max-mem-mb 32 --queries 10000 --verify-kkt
```
