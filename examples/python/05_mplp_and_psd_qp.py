#!/usr/bin/env python3
"""Non-strictly-convex problems: minimum-fuel L1 MPC (pure mpLP) and soft-constrained allocation (PSD-QP)."""

import numpy as np
import empqp


def run_minimum_fuel_mplp() -> None:
    """Minimum-fuel L1 MPC (H=None): min sum |u_k| + 2|x_{N,0}| + |x_{N,1}|."""
    # Double integrator (Ts = 0.5 s) over horizon N = 3 with bounded thrusts |u_k| <= 1
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]])
    Bd = np.array([[0.125], [0.5]])
    N = 3

    # Terminal state: x_N = A^N x0 + M u
    A_N = np.linalg.matrix_power(Ad, N)
    M = np.hstack([np.linalg.matrix_power(Ad, N - 1 - k) @ Bd for k in range(N)])

    # Decision vector z = [u0, u1, u2, t0, t1, t2, s_pos, s_vel] (8 vars)
    # Epigraph variables: t_k >= |u_k| (fuel), s_pos >= |x_{N,0}|, s_vel >= |x_{N,1}|
    c = np.array([0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 2.0, 1.0])

    rows_A, rows_b, rows_S = [], [], []
    # Thrust limits |u_k| <= 1.0 and fuel epigraph |u_k| <= t_k
    for k in range(N):
        for sign in (1.0, -1.0):
            row = np.zeros(8)
            row[k] = sign
            rows_A.append(row)
            rows_b.append(1.0)
            rows_S.append(np.zeros(2))

            epi = np.zeros(8)
            epi[k] = sign
            epi[3 + k] = -1.0
            rows_A.append(epi)
            rows_b.append(0.0)
            rows_S.append(np.zeros(2))

    # Terminal state epigraph: |M[i] @ u + A_N[i] @ x0| <= s_i
    for i in range(2):
        for sign in (1.0, -1.0):
            row = np.zeros(8)
            row[:N] = sign * M[i]
            row[6 + i] = -1.0
            rows_A.append(row)
            rows_b.append(0.0)
            rows_S.append(-sign * A_N[i])

    with empqp.Problem.from_dense(
        H=None,  # Pure linear program (mpLP)
        c=c,
        A=np.vstack(rows_A),
        b=np.array(rows_b),
        S=np.vstack(rows_S),
        lb_th=np.array([-1.5, -1.0]),
        ub_th=np.array([1.5, 1.0]),
    ) as prob:
        sol, stats = prob.solve(threads=2, verify=True)

    with sol:
        print(
            f"[1] Minimum-fuel L1 MPC ({stats.problem_class.name}): "
            f"{sol.num_regions} regions (verified={stats.verify_passed})"
        )
        for x0 in ([0.02, 0.0], [1.2, 0.6], [-1.0, -0.5]):
            res = sol.eval(np.array(x0))
            print(f"    x0={x0} -> u*={res.z[:N].round(3)} (fuel={np.sum(np.abs(res.z[:N])):.3f})")


def run_soft_constrained_psd_qp() -> None:
    """Two-actuator tracking with a linearly penalized soft capacity slack (PSD-QP)."""
    # z = [u0, u1, slack]: quadratic cost on (u0, u1), linear-only penalty on slack >= 0
    H = np.diag([2.0, 3.0, 0.0])  # Rank-2 positive semidefinite Hessian
    c = np.array([0.0, 0.0, 0.8])
    F = np.array([[-2.0, 0.0], [0.0, -3.0], [0.0, 0.0]])

    # Actuator limits |u_i| <= 0.8, slack in [0, 1.0], and soft capacity u0 + u1 - slack <= 0.7
    A = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, -1.0],
        ]
    )
    b = np.array([0.8, 0.8, 0.8, 0.8, 0.0, 1.0, 0.7])

    with empqp.Problem.from_dense(
        H=H, c=c, F=F, A=A, b=b, lb_th=np.array([-1.0, -1.0]), ub_th=np.array([1.0, 1.0])
    ) as prob:
        sol, stats = prob.solve(threads=2, verify=True)

    with sol:
        print(
            f"[2] Soft-constrained allocation ({stats.problem_class.name}): "
            f"{sol.num_regions} regions (verified={stats.verify_passed})"
        )
        for demand in ([0.2, 0.2], [0.6, 0.5], [1.0, 1.0]):
            res = sol.eval(np.array(demand))
            print(f"    demand={demand} -> u={res.z[:2].round(3)}, slack={max(0.0, float(res.z[2])):.3f}")


if __name__ == "__main__":
    run_minimum_fuel_mplp()
    run_soft_constrained_psd_qp()
