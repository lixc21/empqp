#!/usr/bin/env python3
"""Low-memory streaming region counting and resource caps for large parametric problems."""

import numpy as np
import empqp


def build_3d_allocation_problem() -> empqp.Problem:
    """3-variable, 3-parameter QP with box limits and L1-norm coupled constraints."""
    octants = np.array(
        [[sx, sy, sz] for sx in (1.0, -1.0) for sy in (1.0, -1.0) for sz in (1.0, -1.0)]
    )
    A = np.vstack([np.eye(3), -np.eye(3), octants])
    b = np.array([0.5] * 6 + [1.1] * 8)
    return empqp.Problem.from_dense(
        H=2.0 * np.eye(3),
        c=np.zeros(3),
        F=-1.8 * np.eye(3),
        A=A,
        b=b,
        lb_th=np.full(3, -1.0),
        ub_th=np.full(3, 1.0),
    )


def main() -> None:
    with build_3d_allocation_problem() as prob:
        # 1. Streaming count mode (avoids storing the full region table in RAM)
        _, count_stats = prob.solve(threads=2, sink_mode=empqp.SinkMode.COUNT_ONLY)
        print(
            f"[1] Streaming count-only: {count_stats.n_regions} regions, "
            f"{count_stats.n_halfspaces} halfspaces ({count_stats.solve_time_secs * 1e3:.2f} ms)"
        )

        # 2. Safe region and time caps (raise_on_status=False returns structured stats on limit)
        _, cap_stats = prob.solve(
            threads=1,
            max_regions=10,
            timeout_s=5.0,
            raise_on_status=False,
        )
        print(
            f"[2] Capped solve (max_regions=10): status={cap_stats.solve_status.name}, "
            f"stopped cleanly at {cap_stats.n_regions} regions"
        )

        # 3. Full solve with verification for runtime deployment
        sol, full_stats = prob.solve(threads=2, verify=True)

    with sol:
        print(
            f"[3] Full verified solve: {sol.num_regions} regions "
            f"(matches count-only={sol.num_regions == count_stats.n_regions}, "
            f"max KKT={full_stats.max_kkt_residual:.2e})"
        )


if __name__ == "__main__":
    main()
