#!/usr/bin/env python3
"""Plot 2D critical regions, 3D control surface, and 3D value surface."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import empqp


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2D and 3D explicit MPC plots.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./empqp_plots"),
        help="Directory for saved figures (default: ./empqp_plots).",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.5], [1.0]])
    Q = np.eye(2)
    R = np.array([[0.1]])
    P = empqp.dare(A, B, Q, R)

    mpc = empqp.LinearMpc.from_state_space(
        A, B, Q, R, N=4, P=P, u_min=-1.0, u_max=1.0, x_min=[-5.0, -2.0], x_max=[5.0, 2.0]
    )
    sol, _ = mpc.solve(threads=2, verify=True, compute_value_fn=True)

    with sol:
        fig1, _ = sol.plot_regions(
            cmap="nordic",
            show_ids=True,
            labels=("Position $x_1$", "Velocity $x_2$"),
            title=f"Critical-Region Partition ({sol.num_regions} regions)",
        )
        p1 = args.out_dir / "regions_2d.png"
        empqp.save_figure(fig1, p1)
        plt.close(fig1)

        fig2, _ = sol.plot_control(
            surface_3d=True,
            use_output_map=True,
            cmap="nordic",
            project_regions=True,
            labels=("$x_1$", "$x_2$", "$u_0^*(x)$"),
            title="Piecewise-Affine Control Surface",
        )
        p2 = args.out_dir / "control_surface_3d.png"
        empqp.save_figure(fig2, p2)
        plt.close(fig2)

        # Note: condensed LinearMpc omits the constant state-cost offset x0^T (Q + Phi^T Q_bar Phi) x0 / 2,
        # so plot_value_surface_3d displays the condensed QP optimal objective J*(x0).
        fig3, _ = empqp.plot_value_surface_3d(
            sol,
            project_regions=True,
            labels=("$x_1$", "$x_2$", "Condensed QP $J^*(x_0)$"),
            title="Condensed QP Optimal Objective",
        )
        p3 = args.out_dir / "value_surface_3d.png"
        empqp.save_figure(fig3, p3)
        plt.close(fig3)

        print(f"Saved 3 figures for {sol.num_regions}-region MPC to {args.out_dir}:")
        for path in (p1, p2, p3):
            print(f"  - {path}")


if __name__ == "__main__":
    main()
