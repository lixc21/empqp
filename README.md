# empQP

[![PyPI](https://img.shields.io/pypi/v/empqp.svg)](https://pypi.org/project/empqp/)
[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-blue.svg)](LICENSE)
[![Rust MSRV: 1.89](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)
[![Documentation](https://img.shields.io/badge/docs-online-teal.svg)](https://lixc21.github.io/empqp/)

**empQP** is a zero-dependency Rust engine for **multi-parametric QP / LP and explicit MPC**. It turns parametric optimization problems into certified exact lookup tables offline—running **11×–249× faster** offline than existing solvers, **5.8× faster** in generated C99 on microcontrollers, and up to **965M QPs/s** on an NVIDIA GPU.

| Offline Speed (`1T`) | Suite Coverage (`30 s`) | Embedded C99 (`-O3`, `f32`) | Scale & Online Speed |
|---|---|---|---|
| **11.3× faster** than ParametricDAQP<br>**249× faster** than PPOPT<br>*(matches ParametricDAQP's 30 s count in **0.21 s**)* | **81.2%** (`1T`) / **90.1%** (`16T`)<br>vs. 45.8% (PDAQP) & 14.6% (PPOPT)<br>**100%** on PSD-QP & mpLP (`16T`) | **3.7–11.4 ns** on 27–107 regions<br>**2.0×–11.7× faster** than PDAQP<br>**0 B** static RAM · zero `malloc`/`libm` | **3.10 Billion** exact regions (`0` err)<br>**160 ns** CPU (`7.0M QPs/s`)<br>**965M QPs/s** RTX 4090 · PyTorch layer |

![empQP vs ParametricDAQP and PPOPT: 192-problem 1T offline survival curve and embedded C99 -O3 latency](guide/assets/figures/benchmark_overview.svg)

### Strict `1T` Benchmark Snapshot ([`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench), 192 Problems, 30 s Limit)

| Solver (`1T`, 30 s, Xeon 8368Q) | Solved | Rate | SGM (`1 s`) | Empty / Deadlocks | empQP (`1T`) Speedup *(shared)* |
|---|---:|---:|---:|:---:|---|
| **`empQP v1.0.2`** *(full table)* | **156 / 192** | **81.2%** | **1.92 s** | `0 / 0` | baseline (`1.0×`) |
| `ParametricDAQP 0.7.0` | 88 / 192 | 45.8% | 8.24 s | `5 / 5` | **empQP is 11.3× faster** *(13.0× on ≥100 CR)* |
| `PPOPT 1.6.12` | 28 / 192 | 14.6% | 20.59 s | `0 / 0` | **empQP is 249× faster** *(420× on ≥100 CR)* |

> **Full results & reproduction:** Multi-core `empQP (16T)` solves **173 / 192 (`90.1%`, SGM `0.81 s`)** in 30 s and **182 / 192 (`94.8%`)** in 5 min (EPYC 7742). See [Benchmarks](https://lixc21.github.io/empqp/benchmarks/) for the Dolan–Moré profile, PSD-QP/mpLP breakdown, C99 `FastBst vs ParametricDAQP` table, GPU throughput, and 3.1B-region Frontier runs.

## Quickstart (Python)

```bash
pip install empqp             # add [viz], [torch], or [cuda] as needed
```

```python
import numpy as np
import empqp

A, B = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]])
Q, R = np.diag([4.0, 1.0]), np.array([[0.2]])
mpc = empqp.LinearMpc.from_state_space(
    A, B, Q=Q, R=R, N=4, P=empqp.dare(A, B, Q, R),
    u_min=-0.8, u_max=0.8, x_min=[-3.0, -1.5], x_max=[3.0, 1.5],
)

sol, stats = mpc.solve(threads=2, verify=True)
with sol:
    out = sol.eval(np.array([[2.0, -0.5], [0.0, 0.0], [-1.5, 0.6]]))
    print(f"Solved {sol.num_regions} regions (verified={stats.verify_passed}) | u0* =", out.z[:, 0])
    gen = sol.generate_c99(prefix="di_mpc", scalar="f32", u_indices=[0], out_dir="./gen_c")
    print(f"C99 Flash est.: {gen.wcet.flash_bytes_total:,} B | Worst-case FLOPs: {gen.wcet.worst_case_flops}")
```

![Explicit linear MPC 2D region partition and 3D control surface](guide/assets/figures/hero_mpc_2d_3d.svg)

## Key Capabilities

- **General, certified offline solver:** Handles strictly convex mpQP, PSD-QP, and pure mpLP (`H = 0`) with linear equalities and polyhedral parameter domains; built-in independent verifier checks gaps, overlaps, and original-coordinate KKT residuals (`<= 1e-9`).
- **Deploy anywhere:** `FastBst` freestanding C99 (`0 B` static RAM, branch-compiled inline DAG, optional extrapolation/clipping/single-header), sub-microsecond CPU lookup (`Evaluator` / `HybridEvaluator` / `CertifiedActiveSetTree`), RTX 4090 batch CUDA kernels, and differentiable PyTorch layers (`empqp.QpLayer`).
- **Zero dependencies, extreme scale:** Pure Rust workspace with zero runtime dependencies; automatic symmetry reduction and streaming sinks (`count`, `boundary`, `lipschitz`, `on_region` callbacks) scale cleanly to billions of regions.

## Other Languages

- **Python extras (3.10+):** `empqp[viz]` (Matplotlib), `empqp[torch]` (PyTorch), `empqp[cuda]` (NVIDIA GPU on Linux/Windows `x86_64`).
- **Rust & CLI (MSRV 1.89+):** `cargo build --release -p empqp-cli -p empqp-ffi` (NVIDIA GPU: `cargo build --release -p empqp-cuda -p empqp-cli --features cuda`).
- **C / C++:** Include `crates/empqp-ffi/include/empqp.h` and link via CMake `find_package(empqp)` or `pkg-config --libs empqp`.

## Resources

- **Docs:** [Home](https://lixc21.github.io/empqp/) · [Getting Started](https://lixc21.github.io/empqp/getting-started/) · [Benchmarks](https://lixc21.github.io/empqp/benchmarks/) · [Visualization](https://lixc21.github.io/empqp/visualization/) · [中文指南](https://lixc21.github.io/empqp/zh/)
- **Benchmarks:** [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) — 206 problems: 192 Core (15 also in Online) + 14 Frontier.
- **Examples:** [`examples/python/`](examples/python) · [`examples/pytorch/`](examples/pytorch) · [`examples/c/`](examples/c) · [`crates/empqp-offline/examples/`](crates/empqp-offline/examples) · [`notebooks/`](notebooks)
- **Project:** [`CITATION.cff`](CITATION.cff) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

## License

**MIT + NO CLAUDE (`MITNC-1.0`)** — MIT permissions for everyone except Anthropic, PBC (see [`LICENSE`](LICENSE) §2). Prebuilt `empqp-cuda` wheels also statically link NVIDIA `cudart_static` under the CUDA Toolkit EULA (see [`bindings/python-cuda/THIRD_PARTY_NOTICES.md`](bindings/python-cuda/THIRD_PARTY_NOTICES.md)).
