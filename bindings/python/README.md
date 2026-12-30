# empQP

**empQP** solves parametric quadratic and linear programs (such as linear MPC) once offline into exact lookup tables, so runtime evaluation takes nanoseconds on a microcontroller, hundreds of nanoseconds on a CPU, or up to **965M queries/s** on an NVIDIA GPU.

Offline it runs **11× faster than ParametricDAQP** and **249× faster than PPOPT**; its generated C99 controllers run **5.8× faster than ParametricDAQP** with zero static RAM.

## Installation

```bash
pip install empqp              # core solver, MPC builder, and C99 code generator
pip install "empqp[viz]"       # 2D and 3D plots (Matplotlib)
pip install "empqp[torch]"     # differentiable PyTorch layer
pip install "empqp[cuda]"      # NVIDIA GPU runtime (Linux and Windows x86_64)
```

Prebuilt wheels support Python 3.10+ on Linux, macOS (Apple Silicon), and Windows.

## Quickstart

```python
import numpy as np
import empqp

A, B = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]])
Q, R = np.diag([4.0, 1.0]), np.array([[0.2]])
mpc = empqp.LinearMpc.from_state_space(
    A, B, Q=Q, R=R, N=4, P=empqp.dare(A, B, Q, R),
    u_min=-1.0, u_max=1.0, x_min=[-4.0, -2.0], x_max=[4.0, 2.0],
)
sol, stats = mpc.solve(verify=True)
with sol:
    res = sol.eval(np.array([1.5, -0.5]))
    print(f"{sol.num_regions} regions (verified={stats.verify_passed}), u={res.z[0]:+.4f}")
    gen = sol.generate_c99(prefix="di_mpc", scalar="f32", u_indices=[0], out_dir="./build_c99")
    print(f"Flash: {gen.wcet.flash_bytes_total:,} B | Worst-case FLOPs: {gen.wcet.worst_case_flops}")
    sol.save("di_mpc.empqpsol")
```

## PyTorch Layer

```python
import torch
import empqp

with empqp.Solution.load("di_mpc.empqpsol") as sol, empqp.QpLayer(sol) as layer:
    theta = torch.tensor([[0.5, -0.2]], dtype=torch.float64, device=layer.device, requires_grad=True)
    z_star = layer(theta)
    (0.5 * (z_star ** 2).sum()).backward()
    print("dL/dtheta =", theta.grad)
```

## Links & License

- **Docs:** <https://lixc21.github.io/empqp/> · **Benchmarks:** <https://lixc21.github.io/empqp/benchmarks/> · **Source:** <https://github.com/lixc21/empqp>
- **License:** MIT + NO CLAUDE (`MITNC-1.0`), see `LICENSE`.
