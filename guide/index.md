# empQP

**empQP** turns parametric quadratic and linear programs (such as linear MPC) into fast, exact lookup tables offline—so you can evaluate optimal actions in nanoseconds on a CPU, kilobytes of Flash on a microcontroller, or up to ~1B QPs/s on an NVIDIA GPU.

![Explicit linear MPC 2D region partition and 3D control surface](assets/figures/hero_mpc_2d_3d.svg)

## Pick Your Workflow

| Goal | Start Here | Key API |
|---|---|---|
| **Python & linear MPC** | [Getting Started](getting-started.md) · [Formulation & MPC](formulation.md) | `pip install empqp`, `LinearMpc`, `sol.eval(theta)` |
| **Embedded C99 controllers** | [Solving & Deployment](deployment.md#3-embedded-c99-controllers) | `sol.generate_c99(...)`, `empqp-cli codegen-c` |
| **GPU batching & PyTorch layers** | [Solving & Deployment](deployment.md#4-nvidia-gpu-and-pytorch) | `pip install "empqp[torch,cuda]"`, `empqp.QpLayer` |
| **Benchmarks** | [Benchmarks](benchmarks.md) · [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) | 206 problems: 192 Core (15 in Online) + 14 Frontier |

## Documentation Map

- [Getting Started](getting-started.md) — Install for Python, Rust, C/C++, CLI, and CUDA, with runnable examples.
- [Problem Formulation & MPC](formulation.md) — Standard math form, matrix conventions, and `empqp.mpc`.
- [Solving, Deployment & Verification](deployment.md) — Offline solving, verification, CPU, C99, GPU/PyTorch, and streaming modes.
- [Visualization Gallery](visualization.md) — 2D partitions, 3D control surfaces, value functions, and pure mpLP plots.
- [Benchmarks](benchmarks.md) — Measured results on [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) and reproduction scripts.
- **API Reference:** [Python & PyTorch](reference/python-api.md) · [C99 FFI](reference/c-api.md) · [CLI](reference/cli.md) · [Binary Formats](reference/binary-formats.md)
- **中文文档:** [中文指南](zh/index.md)
