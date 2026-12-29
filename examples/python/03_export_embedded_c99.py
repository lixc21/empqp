#!/usr/bin/env python3
"""Export a verified explicit MPC controller to standalone bare-metal C99."""

import argparse
from pathlib import Path
import numpy as np
import empqp


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an explicit MPC controller to C99.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./build_c99"),
        help="Directory where di_mpc.h and di_mpc.c are written (default: ./build_c99).",
    )
    args = parser.parse_args()

    # Discrete-time double integrator with input and slew-rate limits
    A = np.array([[1.0, 0.5], [0.0, 1.0]])
    B = np.array([[0.125], [0.5]])
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.2]])
    P = empqp.dare(A, B, Q, R)

    mpc = empqp.LinearMpc.from_state_space(
        A,
        B,
        Q,
        R,
        N=4,
        P=P,
        u_min=-0.8,
        u_max=0.8,
        du_min=-0.25,
        du_max=0.25,
        R_du=0.1,
        x_min=[-3.0, -1.5],
        x_max=[3.0, 1.5],
    )
    sol, stats = mpc.solve(threads=2, verify=True)

    with sol:
        # Export only the first control action u0 (u_indices=[0]) in float32 using a decision tree
        gen = sol.generate_c99(
            prefix="di_mpc",
            index="tondel",
            scalar="f32",
            u_indices=[0],
            out_dir=args.out_dir,
        )
        w = gen.wcet
        print(f"Solved & verified {sol.num_regions} regions (max KKT={stats.max_kkt_residual:.2e})")
        print(f"Wrote C99 controller to: {args.out_dir / 'di_mpc.h'} and {args.out_dir / 'di_mpc.c'}")
        print(f"  Flash (.rodata)         : {w.flash_bytes_total:,} bytes ({w.flash_bytes_total / 1024:.1f} KiB)")
        print(f"  Static mutable RAM      : 0 bytes (.data + .bss)")
        print(f"  Estimated stack usage   : {w.stack_bytes_est} bytes")
        print(f"  Worst-case arithmetic   : {w.worst_case_flops} FLOPs/query (tree depth {w.ohdd_max_depth})")


if __name__ == "__main__":
    main()
