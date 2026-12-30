# empQP

[![PyPI](https://img.shields.io/pypi/v/empqp.svg)](https://pypi.org/project/empqp/)
[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-blue.svg)](LICENSE)
[![Rust MSRV: 1.89](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)
[![Documentation](https://img.shields.io/badge/docs-online-teal.svg)](https://lixc21.github.io/empqp/)

When an embedded controller or a reinforcement learning loop needs to solve the same convex optimization problem millions of times with changing parameters, running an iterative solver online is often too slow. **empQP** solves the problem once offline and turns it into an exact piecewise-linear lookup table—so runtime is just a table lookup in nanoseconds.

It is written from scratch in pure Rust with no runtime dependencies, runs **11× faster than ParametricDAQP** and **249× faster than PPOPT** offline, generates C99 controllers that run **5.8× faster than ParametricDAQP**, and evaluates up to **965M queries/s** on an NVIDIA GPU.

<p align="center">
  <img src="guide/assets/figures/bench_survival_1t.svg" alt="Offline solve speed on 192 benchmark problems (1 core)" width="760">
</p>

| Solver (1 core, 30 s limit) | Solved | Avg. Time | Speed vs. empQP |
|---|---:|---:|---:|
| **empQP** | **156 / 192 (81%)** | **1.9 s** | **Baseline** |
| ParametricDAQP 0.7.0 | 88 / 192 (46%) | 8.2 s | 11× slower |
| PPOPT 1.6.12 | 28 / 192 (15%) | 20.6 s | 249× slower |

*With 16 cores, empQP solves **173 / 192 (90%)** in 30 s, including all 40 semidefinite QP and linear programs. See [Benchmarks](https://lixc21.github.io/empqp/benchmarks/) for C99, CPU, GPU, and billion-region results.*

## What You Can Do With It

- **Solve general parametric problems:** Handles convex QP, semidefinite QP, and pure linear programs with equality constraints and polyhedral parameter domains.
- **Verify every answer:** A separate built-in verifier checks every solution for missing regions, overlaps, and optimality error.
- **Deploy anywhere:** Export standalone C99 for microcontrollers (no `malloc`, no math library, zero static RAM), run fast CPU lookups, batch on NVIDIA GPUs, or plug into PyTorch as a differentiable layer.
- **Scale beyond memory:** Streaming mode computes region counts or global Lipschitz bounds on billions of regions without storing the full table.

## Quickstart

```bash
pip install empqp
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
    print(f"Solved {sol.num_regions} regions (verified={stats.verify_passed}) | u =", out.z[:, 0])
    gen = sol.generate_c99(prefix="di_mpc", scalar="f32", u_indices=[0], out_dir="./gen_c")
    print(f"C99 Flash: {gen.wcet.flash_bytes_total:,} B | Worst-case FLOPs: {gen.wcet.worst_case_flops}")
```

<p align="center">
  <img src="guide/assets/figures/hero_mpc_2d_3d.svg" alt="Explicit linear MPC 2D region partition and 3D control surface" width="800">
</p>

Optional Python extras: `empqp[viz]` (plots), `empqp[torch]` (PyTorch layer), `empqp[cuda]` (NVIDIA GPU). Rust, CLI, and C/C++ setup are covered in [Getting Started](https://lixc21.github.io/empqp/getting-started/).

## Links

- **Docs:** [Home](https://lixc21.github.io/empqp/) · [Getting Started](https://lixc21.github.io/empqp/getting-started/) · [Benchmarks](https://lixc21.github.io/empqp/benchmarks/) · [Visualization](https://lixc21.github.io/empqp/visualization/) · [中文文档](https://lixc21.github.io/empqp/zh/)
- **Examples:** [`examples/python/`](examples/python) · [`examples/pytorch/`](examples/pytorch) · [`examples/c/`](examples/c) · [`notebooks/`](notebooks)
- **Project:** [`CITATION.cff`](CITATION.cff) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

## License

**MIT + NO CLAUDE (`MITNC-1.0`)** — MIT permissions for everyone except Anthropic, PBC (see [`LICENSE`](LICENSE) §2). Prebuilt `empqp-cuda` wheels also statically link NVIDIA `cudart_static` under the CUDA Toolkit EULA (see [`bindings/python-cuda/THIRD_PARTY_NOTICES.md`](bindings/python-cuda/THIRD_PARTY_NOTICES.md)).
