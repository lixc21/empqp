# empQP

**empQP** is a zero-dependency Rust engine for **multi-parametric QP / LP and explicit MPC**—turning parametric optimization problems into certified exact lookup tables offline (**11×–249× faster** offline than ParametricDAQP / PPOPT, **5.8× faster** in generated C99 with **0 B** static RAM, **160 ns** CPU lookup, and up to **965M QPs/s** on an NVIDIA GPU).

| Metric | Measured Result ([`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench)) |
|---|---|
| **Offline speed (`1T`, 192 problems)** | **11.3× faster** than ParametricDAQP (`0.21 s` vs. `30 s`), **249× faster** than PPOPT (`4.5 ms` vs. `30 s`) |
| **Coverage (30 s)** | **81.2%** (`1T`) / **90.1%** (`16T`), **100%** on PSD-QP & pure mpLP (`16T`) |
| **Embedded C99 (`-O3`, `f32`, `u0*`)** | **3.7–11.4 ns** on 27–107 regions (**2.0×–11.7× faster** than ParametricDAQP), **0 B** static RAM |
| **Extreme scale & online** | **3.10B** exact regions (streaming), **160 ns** CPU (`7.0M/s`), **965M QPs/s** RTX 4090, differentiable `QpLayer` |

## Installation

```bash
pip install empqp              # core solver, MPC builder, & C99 codegen (includes NumPy)
pip install "empqp[viz]"       # Matplotlib 2D/3D plots
pip install "empqp[torch]"     # differentiable PyTorch layers (CPU + CUDA)
pip install "empqp[cuda]"      # prebuilt NVIDIA CUDA runtime (Linux/Windows x86_64)
pip install "empqp[all]"       # viz + torch (add ",cuda" for NVIDIA GPUs)
```

Prebuilt wheels cover Python 3.10+ on Linux (`x86_64`, `aarch64`), macOS (Apple Silicon), and Windows (`x86_64`). Build on other platforms via `python bindings/python/scripts/build_wheel.py`.

## Quickstart

```python
import numpy as np
import empqp

A, B = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]])
Q, R = np.diag([4.0, 1.0]), np.array([[0.2]])
mpc = empqp.LinearMpc.from_state_space(
    A, B, Q, R, N=4, P=empqp.dare(A, B, Q, R),
    u_min=-1.0, u_max=1.0, x_min=[-4.0, -2.0], x_max=[4.0, 2.0],
)
sol, stats = mpc.solve(verify=True)
with sol:
    res = sol.eval(np.array([1.5, -0.5]))
    print(f"{sol.num_regions} regions (verified={stats.verify_passed}), u0*={res.z[0]:+.4f}")
    gen = sol.generate_c99(prefix="di_mpc", scalar="f32", u_indices=[0], out_dir="./build_c99")
    print(f"Flash est.: {gen.wcet.flash_bytes_total:,} B | Worst-case FLOPs: {gen.wcet.worst_case_flops}")
    sol.save("di_mpc.empqpsol")
```

## PyTorch & GPU Support

Wrap any `Solution` as a differentiable `torch.nn.Module` (auto-uses CUDA when available, else CPU) with exact analytical gradients inside each region:

```python
import torch
import empqp

with empqp.Solution.load("di_mpc.empqpsol") as sol, empqp.QpLayer(sol) as layer:
    theta = torch.tensor([[0.5, -0.2]], dtype=torch.float64, device=layer.device, requires_grad=True)
    z_star = layer(theta)
    (0.5 * (z_star ** 2).sum()).backward()
    print("dL/dtheta =", theta.grad)
```

## License & Links

**MIT + NO CLAUDE (`MITNC-1.0`)** — MIT permissions for everyone except Anthropic, PBC (see `LICENSE`).

- **Docs:** <https://lixc21.github.io/empqp/> · **Source:** <https://github.com/lixc21/empqp> · **Changelog:** <https://github.com/lixc21/empqp/blob/main/CHANGELOG.md>
