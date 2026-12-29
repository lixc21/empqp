#!/usr/bin/env python3
"""Discrete-time linear MPC for a constrained double integrator."""

import argparse
import numpy as np
import empqp


def main() -> None:
    parser = argparse.ArgumentParser(description="Double-integrator explicit MPC simulation.")
    parser.add_argument("--plot", action="store_true", help="Plot the closed-loop trajectory.")
    args = parser.parse_args()

    # Discrete-time double integrator (Ts = 0.5 s): x = [position, velocity], u = acceleration
    A = np.array([[1.0, 0.5], [0.0, 1.0]])
    B = np.array([[0.125], [0.5]])
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.2]])
    P = empqp.dare(A, B, Q, R)  # Infinite-horizon LQR terminal weight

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
        print(
            f"Explicit MPC ready: {sol.num_regions} regions "
            f"(verified={stats.verify_passed}, solve={stats.solve_time_secs * 1e3:.1f} ms)"
        )

        # Simulate 25 closed-loop steps from x0 = [2.0, -0.5]
        x = np.array([2.0, -0.5])
        u_prev = np.array([0.0])
        xs, us = [x.copy()], []

        for step in range(25):
            theta = mpc.pack_theta(x, u_prev=u_prev)
            res = sol.eval(theta)
            u0 = mpc.extract_u0(res.z)
            x = A @ x + B @ u0
            u_prev = u0
            xs.append(x.copy())
            us.append(float(u0[0]))
            if step in (0, 5, 10, 15, 24):
                print(
                    f"  step {step:2d}: u0={u0[0]:+.4f} -> "
                    f"x=[{x[0]:+.4f}, {x[1]:+.4f}] (region {res.region_id})"
                )

        print(f"Final state norm ||x_25|| = {np.linalg.norm(x):.3e}")

        if args.plot:
            import matplotlib.pyplot as plt

            xs_arr = np.asarray(xs)
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
            ax1.plot(xs_arr[:, 0], label="position x1")
            ax1.plot(xs_arr[:, 1], label="velocity x2")
            ax1.set_ylabel("State")
            ax1.legend()
            ax2.step(range(len(us)), us, where="post", label="control u0")
            ax2.set_xlabel("Step")
            ax2.set_ylabel("Control")
            plt.tight_layout()
            plt.show()


if __name__ == "__main__":
    main()
