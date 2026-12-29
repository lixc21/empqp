# empQP

**empQP** turns parametric quadratic and linear programs (such as linear MPC) into fast, exact lookup tables offline—so you can evaluate optimal actions in nanoseconds on a CPU, kilobytes of Flash on a microcontroller, or up to ~1B QPs/s on an NVIDIA GPU.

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
    print(f"Table .rodata: {gen.wcet.flash_bytes_total:,} B | Worst-case FLOPs: {gen.wcet.worst_case_flops}")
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
