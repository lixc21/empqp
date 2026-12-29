# empQP

[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-blue.svg)](LICENSE)
[![Rust MSRV: 1.89](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)
[![Documentation](https://img.shields.io/badge/docs-online-teal.svg)](https://lixc21.github.io/empqp/)

**empQP** turns parametric quadratic and linear programs (such as linear MPC) into fast, exact lookup tables offline—so you can evaluate optimal actions in nanoseconds on a CPU, kilobytes of Flash on a microcontroller, or up to ~1B QPs/s on an NVIDIA GPU.

![Explicit linear MPC 2D region partition and 3D control surface](guide/assets/figures/hero_mpc_2d_3d.svg)

## Why empQP

- **Fast, general offline solver:** Handles QP, PSD-QP, and pure LP with equalities and polyhedral domains — solves **82.3%** (`1T`) / **90.1%** (`16T`) of [`empqp-bench`](https://github.com/lixc21/empqp-bench) in 30 s, **12.4×** faster than ParametricDAQP and **257×** faster than PPOPT ([Benchmarks](https://lixc21.github.io/empqp/benchmarks/)).
- **Built-in verification:** Independently checks every partition for gaps, overlaps, and KKT optimality (`<= 1e-9`).
- **Deploy anywhere:** ~200 ns CPU lookup, standalone zero-malloc C99 for microcontrollers (few KB Flash, 0 B static RAM), up to 965M QPs/s on RTX 4090, and differentiable PyTorch layers (`empqp.QpLayer`).
- **Zero dependencies, huge scale:** Pure Rust with no runtime dependencies; automatic symmetry reduction and streaming mode scale to billions of regions.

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
    gen = sol.generate_c99(prefix="di_mpc", index="tondel", scalar="f32", u_indices=[0], out_dir="./gen_c")
    print(f"C99 .rodata: {gen.wcet.flash_bytes_total:,} B | Worst-case FLOPs: {gen.wcet.worst_case_flops}")
```

## Other Languages

- **Python extras (3.10+):** `empqp[viz]` (Matplotlib), `empqp[torch]` (PyTorch), `empqp[cuda]` (NVIDIA GPU on Linux/Windows `x86_64`).
- **Rust & CLI (MSRV 1.89+):** `cargo build --release -p empqp-cli -p empqp-ffi` (NVIDIA GPU: `cargo build --release -p empqp-cuda -p empqp-cli --features cuda`).
- **C / C++:** Include `crates/empqp-ffi/include/empqp.h` and link via CMake `find_package(empqp)` or `pkg-config --libs empqp`.

## Resources

- **Docs:** [Home](https://lixc21.github.io/empqp/) · [Getting Started](https://lixc21.github.io/empqp/getting-started/) · [Visualization](https://lixc21.github.io/empqp/visualization/) · [Benchmarks](https://lixc21.github.io/empqp/benchmarks/) · [中文指南](https://lixc21.github.io/empqp/zh/)
- **Benchmarks:** [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) — 206 problems: 192 Core (15 also in Online) + 14 Frontier.
- **Examples:** [`examples/python/`](examples/python) · [`examples/pytorch/`](examples/pytorch) · [`examples/c/`](examples/c) · [`crates/empqp-offline/examples/`](crates/empqp-offline/examples) · [`notebooks/`](notebooks)
- **Project:** [`CITATION.cff`](CITATION.cff) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

## License

**MIT + NO CLAUDE (`MITNC-1.0`)** — MIT permissions for everyone except Anthropic, PBC (see [`LICENSE`](LICENSE) §2). Prebuilt `empqp-cuda` wheels also statically link NVIDIA `cudart_static` under the CUDA Toolkit EULA (see [`bindings/python-cuda/THIRD_PARTY_NOTICES.md`](bindings/python-cuda/THIRD_PARTY_NOTICES.md)).
