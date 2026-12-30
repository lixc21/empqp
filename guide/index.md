# empQP

**empQP** is a zero-dependency Rust engine for **multi-parametric QP / LP and explicit MPC**. It turns parametric optimization problems into certified exact lookup tables offline—running **11×–249× faster** offline than existing solvers, **5.8× faster** in generated C99 on microcontrollers, and up to **965M QPs/s** on an NVIDIA GPU.

| Offline Speed (`1T`) | Suite Coverage (`30 s`) | Embedded C99 (`-O3`, `f32`) | Scale & Online Speed |
|---|---|---|---|
| **11.3× faster** than ParametricDAQP<br>**249× faster** than PPOPT<br>*(matches ParametricDAQP's 30 s count in **0.21 s**)* | **81.2%** (`1T`) / **90.1%** (`16T`)<br>vs. 45.8% (PDAQP) & 14.6% (PPOPT)<br>**100%** on PSD-QP & mpLP (`16T`) | **3.7–11.4 ns** on 27–107 regions<br>**2.0×–11.7× faster** than PDAQP<br>**0 B** static RAM · zero `malloc`/`libm` | **3.10 Billion** exact regions (`0` err)<br>**160 ns** CPU (`7.0M QPs/s`)<br>**965M QPs/s** RTX 4090 · PyTorch layer |

![empQP vs ParametricDAQP and PPOPT: 192-problem 1T offline survival curve and embedded C99 -O3 latency](assets/figures/benchmark_overview.svg)

## Pick Your Workflow

| Goal | Start Here | Key API |
|---|---|---|
| **Python & linear MPC** | [Getting Started](getting-started.md) · [Formulation & MPC](formulation.md) | `pip install empqp`, `LinearMpc`, `sol.eval(theta)` |
| **Embedded C99 controllers** | [Solving & Deployment](deployment.md#3-embedded-c99-controllers) | `sol.generate_c99(...)`, `empqp-cli codegen-c` |
| **GPU batching & PyTorch layers** | [Solving & Deployment](deployment.md#4-nvidia-gpu-and-pytorch) | `pip install "empqp[torch,cuda]"`, `empqp.QpLayer` |
| **Benchmarks & reproduction** | [Benchmarks](benchmarks.md) · [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) | 206 problems: 192 Core (15 in Online) + 14 Frontier |

![Explicit linear MPC 2D region partition and 3D control surface](assets/figures/hero_mpc_2d_3d.svg)

## Documentation Map

- [Getting Started](getting-started.md) — Install for Python, Rust, C/C++, CLI, and CUDA, with runnable examples.
- [Problem Formulation & MPC](formulation.md) — Standard math form, matrix conventions, and `empqp.mpc`.
- [Solving, Deployment & Verification](deployment.md) — Offline solving, verification, CPU, C99, GPU/PyTorch, and streaming modes.
- [Visualization Gallery](visualization.md) — 2D partitions, 3D control surfaces, value functions, and pure mpLP plots.
- [Benchmarks](benchmarks.md) — Head-to-head results on [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) and reproduction scripts.
- **API Reference:** [Python & PyTorch](reference/python-api.md) · [C99 FFI](reference/c-api.md) · [CLI](reference/cli.md) · [Binary Formats](reference/binary-formats.md)
- **中文文档:** [中文指南](zh/index.md)
