# empQP

**empQP** solves parametric quadratic and linear programs (such as linear MPC) once offline and turns them into exact lookup tables. At runtime, finding the optimal solution is just a fast lookup—nanoseconds on a microcontroller, hundreds of nanoseconds on a CPU, or nearly a billion queries per second on an NVIDIA GPU.

Offline it runs **11× faster than ParametricDAQP** and **249× faster than PPOPT**, verifies every partition automatically, and generates C99 controllers that run **5.8× faster than ParametricDAQP**.

![Offline solve speed on 192 benchmark problems (1 core)](assets/figures/bench_survival_1t.svg)

## Where to Start

| Goal | Guide |
|---|---|
| **Install and run your first MPC example** | [Getting Started](getting-started.md) |
| **Formulate a QP, LP, or linear MPC problem** | [Problem Formulation & MPC](formulation.md) |
| **Deploy to C99, CPU, GPU, or PyTorch** | [Solving & Deployment](deployment.md) |
| **Compare speed against other solvers** | [Benchmarks](benchmarks.md) |
| **See 2D and 3D partition plots** | [Visualization Gallery](visualization.md) |
| **Read in Chinese** | [中文文档](zh/index.md) |

![Explicit linear MPC 2D region partition and 3D control surface](assets/figures/hero_mpc_2d_3d.svg)

Looking for exact function signatures? Jump straight to the API reference: [Python & PyTorch](reference/python-api.md) · [C99 FFI](reference/c-api.md) · [CLI](reference/cli.md) · [Binary Formats](reference/binary-formats.md).
