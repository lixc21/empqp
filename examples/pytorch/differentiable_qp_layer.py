#!/usr/bin/env python3
"""Differentiable PyTorch QP layer (auto CPU/CUDA) with Adam optimization and gradient check."""

import argparse
import numpy as np
import torch
import empqp


def main() -> None:
    parser = argparse.ArgumentParser(description="Differentiable PyTorch QP layer example.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Target device (default: auto-select CUDA if available, else CPU).",
    )
    args = parser.parse_args()

    # 1. Solve a constrained 2D parametric QP offline
    with empqp.Problem.from_dense(
        H=np.array([[2.0, 0.3], [0.3, 1.8]]),
        c=np.array([0.1, -0.1]),
        F=np.array([[-1.5, 0.2], [-0.2, -1.4]]),
        A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]]),
        b=np.array([0.5, 0.5, 0.4, 0.4, 0.65]),
        S=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.1, 0.0]]),
        lb_th=np.array([-1.0, -1.0]),
        ub_th=np.array([1.0, 1.0]),
    ) as prob:
        sol, _ = prob.solve(threads=2, verify=True)

    # 2. Wrap the explicit solution as a differentiable torch.nn.Module
    with sol, empqp.QpLayer(sol, device=args.device, on_miss="raise") as layer:
        print(f"QpLayer ready: {layer}")

        # 3. Verify exact analytical gradients against central finite differences
        th_check = torch.tensor(
            [[0.05, -0.05], [0.85, 0.10], [0.55, 0.75]],
            dtype=torch.float64,
            device=layer.device,
            requires_grad=True,
        )
        z_ref = torch.tensor(
            [[0.10, -0.20], [0.25, 0.05], [-0.10, 0.15]],
            dtype=torch.float64,
            device=layer.device,
        )
        loss = 0.5 * ((layer(th_check) - z_ref) ** 2).sum()
        loss.backward()
        grad_exact = th_check.grad.detach().clone()

        eps = 1e-6
        grad_fd = torch.zeros_like(grad_exact)
        with torch.no_grad():
            for i in range(th_check.shape[0]):
                for j in range(th_check.shape[1]):
                    tp, tm = th_check.detach().clone(), th_check.detach().clone()
                    tp[i, j] += eps
                    tm[i, j] -= eps
                    lp = 0.5 * ((layer(tp) - z_ref) ** 2).sum()
                    lm = 0.5 * ((layer(tm) - z_ref) ** 2).sum()
                    grad_fd[i, j] = (lp - lm) / (2.0 * eps)
        print(f"Max |analytical grad - finite diff| = {float((grad_exact - grad_fd).abs().max()):.2e}")

        # 4. Optimize theta with Adam to drive z*(theta) toward a feasible target
        theta = torch.tensor([[0.85, 0.10]], dtype=torch.float64, device=layer.device, requires_grad=True)
        z_goal = torch.tensor([[-0.20, -0.25]], dtype=torch.float64, device=layer.device)
        opt = torch.optim.Adam([theta], lr=0.08)

        for step in range(40):
            opt.zero_grad()
            z_star = layer(theta)
            step_loss = 0.5 * ((z_star - z_goal) ** 2).sum()
            step_loss.backward()
            opt.step()
            with torch.no_grad():
                theta.clamp_(-0.99, 0.99)
            if step in (0, 15, 39):
                print(
                    f"  step {step:2d}: loss={step_loss.item():.3e} | "
                    f"theta={theta.detach().cpu().numpy().ravel().round(3)} | "
                    f"z*={z_star.detach().cpu().numpy().ravel().round(3)}"
                )


if __name__ == "__main__":
    main()
