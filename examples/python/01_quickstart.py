#!/usr/bin/env python3
"""Minimal 2D constrained parametric QP quickstart."""

import numpy as np
import empqp


def main() -> None:
    # Solve: min 0.5 z^T H z + (c + F theta)^T z  s.t.  A z <= b + S theta, theta in [-1, 1]^2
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
        sol, stats = prob.solve(threads=2, verify=True)

    with sol:
        print(
            f"Solved {sol.num_regions} critical regions in {stats.solve_time_secs * 1e3:.2f} ms "
            f"(verified={stats.verify_passed}, max KKT residual={stats.max_kkt_residual:.2e})"
        )

        # Evaluate a single parameter vector
        single = sol.eval(np.array([0.20, -0.15]))
        print(f"Single query  theta=[+0.20, -0.15] -> region={single.region_id}, z*={single.z.round(4)}")

        # Evaluate a batch of parameters
        batch_thetas = np.array([[0.05, -0.05], [0.85, 0.10], [0.55, 0.75], [-0.90, -0.90]])
        batch = sol.eval(batch_thetas, threads=2)
        for th, rid, z in zip(batch_thetas, batch.region_ids, batch.z):
            print(f"Batch  query  theta=[{th[0]:+.2f}, {th[1]:+.2f}] -> region={int(rid):>2d}, z*={z.round(4)}")


if __name__ == "__main__":
    main()
