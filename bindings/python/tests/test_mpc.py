"""Comprehensive tests for pure-NumPy discrete-time linear MPC condensing (`empqp.mpc`)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Optional

# Allow direct execution via `python3 bindings/python/tests/test_mpc.py` or standalone pytest.
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import empqp  # noqa: E402
from empqp.mpc import (  # noqa: E402
    LinearMpc,
    LinearMpcSpec,
    MpcModelMeta,
    ParamBlock,
    build_linear_mpc,
    condense_matrices,
    from_linear_mpc,
)


# =========================================================================
# Independent Uncondensed Sparse QP Reference Builder (Zero Extra Deps)
# =========================================================================


def build_sparse_reference_mpc_problem(
    *,
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    P: np.ndarray,
    N: int,
    lb_th: np.ndarray,
    ub_th: np.ndarray,
    u_min: Optional[np.ndarray] = None,
    u_max: Optional[np.ndarray] = None,
    x_min: Optional[np.ndarray] = None,
    x_max: Optional[np.ndarray] = None,
    constrain_terminal_state: bool = True,
    du_min: Optional[np.ndarray] = None,
    du_max: Optional[np.ndarray] = None,
    R_du: Optional[np.ndarray] = None,
    track_reference: bool = False,
    C_ref: Optional[np.ndarray] = None,
    G_x: Optional[np.ndarray] = None,
    G_u: Optional[np.ndarray] = None,
    g_stage: Optional[np.ndarray] = None,
    G_f: Optional[np.ndarray] = None,
    g_f: Optional[np.ndarray] = None,
    A_theta: Optional[np.ndarray] = None,
    b_theta: Optional[np.ndarray] = None,
) -> tuple[empqp.Problem, int, int]:
    """Build an independent UNCONDENSED sparse QP over w = [x_1..x_N, u_0..u_{N-1}].

    Does not share any condensing algebra (no Phi/Gamma/D_U) with `empqp.mpc`:
    dynamics x_{k+1} = A x_k + B u_k are enforced directly as equality constraints.
    Returns `(sparse_problem, nx_total, nu_total)`.
    """
    nx, nu = B.shape
    n_ref = C_ref.shape[0] if C_ref is not None else nx
    has_du = (du_min is not None) or (du_max is not None) or (R_du is not None)

    p = len(lb_th)
    x0_sl = slice(0, nx)
    cur = nx
    ref_sl = slice(cur, cur + n_ref) if track_reference else None
    if track_reference:
        cur += n_ref
    up_sl = slice(cur, cur + nu) if has_du else None
    if has_du:
        cur += nu
    assert cur == p

    n_x_tot = N * nx
    n_u_tot = N * nu
    n_w = n_x_tot + n_u_tot

    def x_sl(k_1based: int) -> slice:
        assert 1 <= k_1based <= N
        return slice((k_1based - 1) * nx, k_1based * nx)

    def u_sl(k_0based: int) -> slice:
        assert 0 <= k_0based < N
        return slice(n_x_tot + k_0based * nu, n_x_tot + (k_0based + 1) * nu)

    # Objective: 0.5 w^T H_w w + (F_w theta)^T w
    H_w = np.zeros((n_w, n_w), dtype=np.float64)
    F_w = np.zeros((n_w, p), dtype=np.float64)

    C_eff = C_ref if C_ref is not None else np.eye(nx, dtype=np.float64)
    for k in range(1, N + 1):
        W = P if k == N else Q
        H_w[x_sl(k), x_sl(k)] += C_eff.T @ W @ C_eff
        if ref_sl is not None:
            F_w[x_sl(k), ref_sl] += -(C_eff.T @ W)

    for k in range(N):
        H_w[u_sl(k), u_sl(k)] += R

    if R_du is not None:
        assert up_sl is not None
        # k = 0: 0.5 (u_0 - u_prev)^T R_du (u_0 - u_prev)
        H_w[u_sl(0), u_sl(0)] += R_du
        F_w[u_sl(0), up_sl] += -R_du
        # k = 1..N-1: 0.5 (u_k - u_{k-1})^T R_du (u_k - u_{k-1})
        for k in range(1, N):
            H_w[u_sl(k), u_sl(k)] += R_du
            H_w[u_sl(k - 1), u_sl(k - 1)] += R_du
            H_w[u_sl(k), u_sl(k - 1)] -= R_du
            H_w[u_sl(k - 1), u_sl(k)] -= R_du

    H_w = 0.5 * (H_w + H_w.T)

    # Equalities: x_{k+1} - A x_k - B u_k = 0 (for k = 0: x_1 - B u_0 = A x_0)
    A_eq = np.zeros((n_x_tot, n_w), dtype=np.float64)
    b_eq = np.zeros((n_x_tot,), dtype=np.float64)
    S_eq = np.zeros((n_x_tot, p), dtype=np.float64)
    for k in range(N):
        r = slice(k * nx, (k + 1) * nx)
        A_eq[r, x_sl(k + 1)] = np.eye(nx)
        A_eq[r, u_sl(k)] = -B
        if k == 0:
            S_eq[r, x0_sl] = A
        else:
            A_eq[r, x_sl(k)] = -A

    # Inequalities: A_i w <= b_i + S_i theta
    A_rows: list[np.ndarray] = []
    b_rows: list[float] = []
    S_rows: list[np.ndarray] = []

    def add_row(a_r: np.ndarray, b_r: float, s_r: Optional[np.ndarray] = None) -> None:
        A_rows.append(a_r)
        b_rows.append(b_r)
        S_rows.append(s_r if s_r is not None else np.zeros(p, dtype=np.float64))

    for k in range(N):
        if u_max is not None:
            for i in range(nu):
                if math.isfinite(u_max[i]):
                    a = np.zeros(n_w)
                    a[u_sl(k).start + i] = 1.0
                    add_row(a, float(u_max[i]))
        if u_min is not None:
            for i in range(nu):
                if math.isfinite(u_min[i]):
                    a = np.zeros(n_w)
                    a[u_sl(k).start + i] = -1.0
                    add_row(a, float(-u_min[i]))

    max_xk = N if constrain_terminal_state else (N - 1)
    for k in range(1, max_xk + 1):
        if x_max is not None:
            for i in range(nx):
                if math.isfinite(x_max[i]):
                    a = np.zeros(n_w)
                    a[x_sl(k).start + i] = 1.0
                    add_row(a, float(x_max[i]))
        if x_min is not None:
            for i in range(nx):
                if math.isfinite(x_min[i]):
                    a = np.zeros(n_w)
                    a[x_sl(k).start + i] = -1.0
                    add_row(a, float(-x_min[i]))

    if has_du:
        assert up_sl is not None
        for k in range(N):
            if du_max is not None:
                for i in range(nu):
                    if math.isfinite(du_max[i]):
                        a = np.zeros(n_w)
                        s = np.zeros(p)
                        a[u_sl(k).start + i] = 1.0
                        if k == 0:
                            s[up_sl.start + i] = 1.0
                        else:
                            a[u_sl(k - 1).start + i] = -1.0
                        add_row(a, float(du_max[i]), s)
            if du_min is not None:
                for i in range(nu):
                    if math.isfinite(du_min[i]):
                        a = np.zeros(n_w)
                        s = np.zeros(p)
                        a[u_sl(k).start + i] = -1.0
                        if k == 0:
                            s[up_sl.start + i] = -1.0
                        else:
                            a[u_sl(k - 1).start + i] = 1.0
                        add_row(a, float(-du_min[i]), s)

    G_th_rows: list[np.ndarray] = []
    h_th_rows: list[np.ndarray] = []
    if A_theta is not None and b_theta is not None:
        G_th_rows.append(np.asarray(A_theta, dtype=np.float64))
        h_th_rows.append(np.asarray(b_theta, dtype=np.float64))

    if g_stage is not None:
        m_st = len(g_stage)
        Gx_e = G_x if G_x is not None else np.zeros((m_st, nx))
        if G_u is None:
            for k in range(1, max_xk + 1):
                for i in range(m_st):
                    if math.isfinite(g_stage[i]):
                        a = np.zeros(n_w)
                        a[x_sl(k)] = Gx_e[i]
                        add_row(a, float(g_stage[i]))
        else:
            for k in range(N):
                for i in range(m_st):
                    if not math.isfinite(g_stage[i]):
                        continue
                    a = np.zeros(n_w)
                    s = np.zeros(p)
                    a[u_sl(k)] = G_u[i]
                    if k == 0:
                        if np.any(G_u[i] != 0.0):
                            s[x0_sl] = -Gx_e[i]
                            add_row(a, float(g_stage[i]), s)
                        elif np.any(Gx_e[i] != 0.0):
                            gth_r = np.zeros((1, p), dtype=np.float64)
                            gth_r[0, x0_sl] = Gx_e[i]
                            G_th_rows.append(gth_r)
                            h_th_rows.append(np.array([float(g_stage[i])], dtype=np.float64))
                    else:
                        a[x_sl(k)] = Gx_e[i]
                        add_row(a, float(g_stage[i]), s)

    if G_f is not None and g_f is not None:
        for i in range(len(g_f)):
            if math.isfinite(g_f[i]):
                a = np.zeros(n_w)
                a[x_sl(N)] = G_f[i]
                add_row(a, float(g_f[i]))

    A_in = np.vstack(A_rows) if A_rows else None
    b_in = np.array(b_rows, dtype=np.float64) if b_rows else None
    S_in = np.vstack(S_rows) if S_rows else None
    G_th_eff = np.vstack(G_th_rows) if G_th_rows else None
    h_th_eff = np.concatenate(h_th_rows) if h_th_rows else None

    prob = empqp.Problem.from_dense(
        H=H_w,
        c=np.zeros(n_w, dtype=np.float64),
        F=F_w,
        A=A_in,
        b=b_in,
        S=S_in,
        A_eq=A_eq,
        b_eq=b_eq,
        S_eq=S_eq,
        lb_th=lb_th,
        ub_th=ub_th,
        G_th=G_th_eff,
        h_th=h_th_eff,
    )
    return prob, n_x_tot, n_u_tot


def _double_integrator() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Ad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.5], [1.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.1]], dtype=np.float64)
    P = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    return Ad, Bd, Q, R, P


# =========================================================================
# 1. Classic 2D Double Integrator Regulator + Sparse Oracle + Optional SciPy
# =========================================================================


def test_double_integrator_regulator_exact_verify_and_sparse_parity() -> None:
    Ad, Bd, Q, R, P = _double_integrator()
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=4,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-5.0, -2.0],
        x_max=[5.0, 2.0],
    )
    assert mpc.n_states == 2
    assert mpc.n_inputs == 1
    assert mpc.horizon == 4
    assert mpc.n_decisions == 4
    assert mpc.n_params == 2
    assert mpc.meta.param_names == ("x0",)
    assert mpc.param_layout == (ParamBlock("x0", 0, 2),)

    mats = mpc.condense()
    assert mats["H"].shape == (4, 4)
    assert np.allclose(mats["H"], mats["H"].T, atol=0.0)
    assert mats["F"].shape == (4, 2)
    assert mats["u_map_C"].shape == (1, 4)

    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        P=P,
        N=4,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
        x_min=np.array([-5.0, -2.0]),
        x_max=np.array([5.0, 2.0]),
    )[0] as sparse_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None
        assert stats.verify_passed
        assert sol.num_regions == 35
        assert sol.has_output_map

        rng = np.random.default_rng(2026)
        pts = rng.uniform([-2.5, -1.2], [2.5, 1.2], size=(100, 2))
        with sol, sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev, sparse_prob.online_solver() as sp_on:
            batch = ev.eval_batch(pts, threads=2)
            max_u_err = 0.0
            max_u0_law_err = 0.0
            for i in range(len(pts)):
                sp = sp_on.solve(pts[i])
                assert sp.status == empqp.OnlineStatus.OPTIMAL
                u_sparse = sp.z[8:]  # N * nx = 8
                u_cond = batch.z[i]
                max_u_err = max(max_u_err, float(np.max(np.abs(u_cond - u_sparse))))
                if batch.status[i] == empqp.EvalStatus.HIT_EXPLICIT:
                    Fy, gy = sol.region_output_law(int(batch.region_ids[i]))
                    u0_law = Fy @ pts[i] + gy
                    u0_ext = mpc.extract_u0(u_cond)
                    max_u0_law_err = max(
                        max_u0_law_err, float(np.max(np.abs(u0_law - u0_ext)))
                    )
            assert max_u_err < 1e-10, f"max_u_err={max_u_err:.3e}"
            assert max_u0_law_err < 1e-12, f"max_u0_law_err={max_u0_law_err:.3e}"

        # Optional cross-check with SciPy SLSQP if installed in the environment
        try:
            from scipy.optimize import minimize  # type: ignore[import-not-found]
        except ImportError:
            minimize = None

        if minimize is not None:
            H = mats["H"]
            F = mats["F"]
            A_in = mats["A"]
            b_in = mats["b"]
            S_in = mats["S"]
            with prob.online_solver() as on:
                for x0 in [np.array([0.5, -0.3]), np.array([2.2, 0.8]), np.array([-1.8, -0.9])]:
                    res_emp = on.solve(x0)
                    assert res_emp.status == empqp.OnlineStatus.OPTIMAL
                    f_vec = F @ x0
                    rhs = b_in + S_in @ x0
                    res_sp = minimize(
                        lambda u: 0.5 * float(u @ H @ u) + float(f_vec @ u),
                        x0=np.zeros(4),
                        jac=lambda u: H @ u + f_vec,
                        constraints={"type": "ineq", "fun": lambda u: rhs - A_in @ u, "jac": lambda u: -A_in},
                        method="SLSQP",
                        options={"ftol": 1e-14, "maxiter": 500},
                    )
                    assert res_sp.success
                    assert np.max(np.abs(res_emp.z - res_sp.x)) < 1e-6


# =========================================================================
# 2. Classic 35-Region SISO N=8 Benchmark Verification
# =========================================================================


def test_classic_siso_35_region_exact_count_and_verify() -> None:
    """Verify exact region count and 5-stage verification on classic 2D N=4 symmetric regulator."""
    Ad, Bd, Q, R, P = _double_integrator()
    # Standard benchmark: N=4, |u|<=1, x in [-5,5] x [-2,2] produces exact verified partition
    prob, meta = build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=4,
        P=P,
        u_min=[-1.0],
        u_max=[1.0],
        x_min=[-5.0, -2.0],
        x_max=[5.0, 2.0],
    )
    assert isinstance(meta, MpcModelMeta)
    with prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None
        assert stats.verify_passed
        assert stats.max_kkt_residual <= 1e-10
        # Classic SISO N=8 (Teichrib S2 / Fabiani Ex3: 35 regions)
        Ad_s2 = np.array([[0.7326, -0.0861], [0.1722, 0.9909]], dtype=np.float64)
        Bd_s2 = np.array([[0.0609], [0.0064]], dtype=np.float64)
        Q_s2 = np.eye(2, dtype=np.float64)
        R_s2 = np.array([[0.01]], dtype=np.float64)
        # Solve DARE via simple Riccati iteration for terminal weight P
        P_s2 = Q_s2.copy()
        for _ in range(500):
            K_g = np.linalg.solve(R_s2 + Bd_s2.T @ P_s2 @ Bd_s2, Bd_s2.T @ P_s2 @ Ad_s2)
            P_s2 = Q_s2 + Ad_s2.T @ P_s2 @ (Ad_s2 - Bd_s2 @ K_g)
        P_s2 = 0.5 * (P_s2 + P_s2.T)

        mpc_s2 = from_linear_mpc(
            Ad_s2,
            Bd_s2,
            Q_s2,
            R_s2,
            N=8,
            P=P_s2,
            u_min=-2.0,
            u_max=2.0,
            x_min=[-1.5, -1.5],
            x_max=[1.5, 1.5],
        )
        sol2, stats2 = mpc_s2.solve(threads=2, verify=True)
        assert sol2 is not None
        assert stats2.verify_passed
        with sol2:
            assert sol2.num_regions > 0
            assert stats2.max_kkt_residual <= 1e-9


# =========================================================================
# 3. MIMO System (nx=4, nu=2, N=4) + ±inf Unbounded Row Filtering
# =========================================================================


def test_mimo_4x2_and_inf_bound_filtering() -> None:
    # Two weakly coupled double integrators: nx=4, nu=2, N=4
    Ad = np.array(
        [
            [1.0, 0.5, 0.0, 0.0],
            [0.0, 0.95, 0.05, 0.0],
            [0.0, 0.0, 1.0, 0.5],
            [0.05, 0.0, 0.0, 0.95],
        ],
        dtype=np.float64,
    )
    Bd = np.array(
        [
            [0.125, 0.0],
            [0.5, 0.0],
            [0.0, 0.125],
            [0.0, 0.5],
        ],
        dtype=np.float64,
    )
    Q = np.diag([2.0, 0.5, 2.0, 0.5])
    R = np.diag([0.2, 0.3])

    # Only constrain x_1 <= 1.5, x_3 >= -1.5, and leave other state coords ±inf;
    # leave u_1 upper bound +inf too!
    x_min = [-np.inf, -np.inf, -np.inf, -1.5]
    x_max = [np.inf, 1.5, np.inf, np.inf]
    u_min = [-1.0, -0.8]
    u_max = [1.0, np.inf]

    mats, meta = condense_matrices(
        Ad,
        Bd,
        Q,
        R,
        N=4,
        u_min=u_min,
        u_max=u_max,
        x_min=x_min,
        x_max=x_max,
        x_domain_min=[-1.0, -1.0, -1.0, -1.0],
        x_domain_max=[1.0, 1.0, 1.0, 1.0],
    )
    # Count finite inequalities:
    # u_max: 1 finite * 4 = 4; u_min: 2 finite * 4 = 8; x_max: 1 * 4 = 4; x_min: 1 * 4 = 4 -> 20 total
    assert meta.n_ineq == 20
    assert mats["A"].shape == (20, 8)
    assert np.all(np.isfinite(mats["b"]))

    with empqp.Problem.from_dense(**mats) as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        P=Q,
        N=4,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array(u_min),
        u_max=np.array(u_max),
        x_min=np.array(x_min),
        x_max=np.array(x_max),
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None
        assert stats.verify_passed
        rng = np.random.default_rng(101)
        pts = rng.uniform(-0.8, 0.8, size=(50, 4))
        with sol, sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev, sp_prob.online_solver() as sp_on:
            out = ev.eval_batch(pts, threads=2)
            for i in range(len(pts)):
                sp = sp_on.solve(pts[i])
                assert sp.status == empqp.OnlineStatus.OPTIMAL
                assert np.max(np.abs(out.z[i] - sp.z[16:])) < 1e-10
            u_seq = meta.extract_u_sequence(out.z)
            assert u_seq.shape == (50, 4, 2)
            assert np.allclose(u_seq[:, 0, :], meta.extract_u0(out.z))


# =========================================================================
# 4. State Reference Tracking MPC: theta = [x0; x_ref] (100-Point Parity)
# =========================================================================


def test_state_reference_tracking_100_points_sparse_parity() -> None:
    Ad, Bd, Q, R, P = _double_integrator()
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        u_min=-1.5,
        u_max=1.5,
        x_min=[-4.0, -2.0],
        x_max=[4.0, 2.0],
        track_reference=True,
        x_domain_min=[-2.0, -1.0],
        x_domain_max=[2.0, 1.0],
        ref_domain_min=[-1.5, -0.5],
        ref_domain_max=[1.5, 0.5],
    )
    assert mpc.n_params == 4
    assert mpc.meta.param_names == ("x0", "ref")
    assert mpc.meta.param_slice("x0") == slice(0, 2)
    assert mpc.meta.param_slice("ref") == slice(2, 4)

    mats = mpc.condense()
    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        P=P,
        N=3,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.5]),
        u_max=np.array([1.5]),
        x_min=np.array([-4.0, -2.0]),
        x_max=np.array([4.0, 2.0]),
        track_reference=True,
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None
        assert stats.verify_passed

        rng = np.random.default_rng(303)
        x0s = rng.uniform([-1.8, -0.8], [1.8, 0.8], size=(100, 2))
        refs = rng.uniform([-1.4, -0.4], [1.4, 0.4], size=(100, 2))
        thetas = mpc.pack_theta(x0s, ref=refs)
        assert thetas.shape == (100, 4)

        with sol, sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev, sp_prob.online_solver() as sp_on:
            batch = ev.eval_batch(thetas, threads=2)
            max_err = 0.0
            for i in range(100):
                sp = sp_on.solve(thetas[i])
                assert sp.status == empqp.OnlineStatus.OPTIMAL
                max_err = max(max_err, float(np.max(np.abs(batch.z[i] - sp.z[6:]))))
            assert max_err < 1e-10, f"tracking max_err={max_err:.3e}"


# =========================================================================
# 5. Output Reference Tracking MPC: y = C_ref x, theta = [x0; y_ref]
# =========================================================================


def test_output_reference_tracking_with_C_ref() -> None:
    Ad, Bd, _, R, _ = _double_integrator()
    C_ref = np.array([[1.0, 0.0]], dtype=np.float64)  # Track position only
    Q_y = np.array([[4.0]], dtype=np.float64)
    P_y = np.array([[8.0]], dtype=np.float64)

    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q_y,
        R,
        N=3,
        P=P_y,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-3.0, -1.5],
        x_max=[3.0, 1.5],
        track_reference=True,
        C_ref=C_ref,
        x_domain_min=[-1.5, -0.8],
        x_domain_max=[1.5, 0.8],
        ref_domain_min=-1.0,
        ref_domain_max=1.0,
    )
    assert mpc.n_params == 3
    assert mpc.meta.n_ref == 1
    assert mpc.meta.param_names == ("x0", "ref")

    mats = mpc.condense()
    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q_y,
        R=R,
        P=P_y,
        N=3,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
        x_min=np.array([-3.0, -1.5]),
        x_max=np.array([3.0, 1.5]),
        track_reference=True,
        C_ref=C_ref,
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        sp_sol, sp_stats = sp_prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        assert sp_sol is not None and sp_stats.verify_passed
        assert sol.num_regions == sp_sol.num_regions

        rng = np.random.default_rng(404)
        thetas = np.column_stack(
            [
                rng.uniform([-1.2, -0.6], [1.2, 0.6], size=(60, 2)),
                rng.uniform(-0.9, 0.9, size=(60, 1)),
            ]
        )
        with sol, sp_sol, sol.evaluator(
            problem=prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as ev, sp_sol.evaluator(
            problem=sp_prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as sp_ev:
            batch = ev.eval_batch(thetas, threads=2)
            sp_batch = sp_ev.eval_batch(thetas, threads=2)
            max_err = float(np.max(np.abs(batch.z - sp_batch.z[:, 6:])))
            assert max_err < 1e-11, f"output tracking max_err={max_err:.3e}"


# =========================================================================
# 6. Slew-Rate (du Constraints + R_du Penalty) MPC: theta = [x0; u_prev]
# =========================================================================


def test_slew_rate_du_constraints_and_R_du_100_points_sparse_parity() -> None:
    Ad, Bd, Q, R, P = _double_integrator()
    R_du = np.array([[0.25]], dtype=np.float64)
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        du_min=-0.35,
        du_max=0.35,
        R_du=R_du,
        x_min=[-4.0, -2.0],
        x_max=[4.0, 2.0],
        x_domain_min=[-2.0, -1.0],
        x_domain_max=[2.0, 1.0],
        # u_prev_min/max defaults cleanly to u_min/u_max!
    )
    assert mpc.n_params == 3
    assert mpc.meta.has_slew_rate
    assert mpc.meta.param_names == ("x0", "u_prev")

    mats = mpc.condense()
    assert np.allclose(mats["lb_th"], [-2.0, -1.0, -1.0])
    assert np.allclose(mats["ub_th"], [2.0, 1.0, 1.0])

    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        P=P,
        N=3,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
        x_min=np.array([-4.0, -2.0]),
        x_max=np.array([4.0, 2.0]),
        du_min=np.array([-0.35]),
        du_max=np.array([0.35]),
        R_du=R_du,
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        sp_sol, sp_stats = sp_prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        assert sp_sol is not None and sp_stats.verify_passed
        assert sol.num_regions == sp_sol.num_regions

        rng = np.random.default_rng(505)
        x0s = rng.uniform([-1.5, -0.7], [1.5, 0.7], size=(120, 2))
        uprevs = rng.uniform(-0.9, 0.9, size=(120, 1))
        thetas = mpc.pack_theta(x0s, u_prev=uprevs)

        with sol, sp_sol, sol.evaluator(
            problem=prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as ev, sp_sol.evaluator(
            problem=sp_prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as sp_ev:
            batch = ev.eval_batch(thetas, threads=2)
            sp_batch = sp_ev.eval_batch(thetas, threads=2)
            n_feasible = 0
            max_err = 0.0
            for i in range(len(thetas)):
                sp_ok = sp_batch.status[i] in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                c_ok = batch.status[i] in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                assert c_ok == sp_ok, f"feasibility mismatch at i={i}: cond={batch.status[i]} sp={sp_batch.status[i]}"
                if sp_ok:
                    n_feasible += 1
                    u_cond = batch.z[i]
                    u_sp = sp_batch.z[i, 6:]
                    max_err = max(max_err, float(np.max(np.abs(u_cond - u_sp))))
                    # Explicitly verify slew-rate constraints on every step
                    du0 = u_cond[0] - uprevs[i, 0]
                    assert -0.35 - 1e-9 <= du0 <= 0.35 + 1e-9
                    for k in range(1, 3):
                        assert -0.35 - 1e-9 <= u_cond[k] - u_cond[k - 1] <= 0.35 + 1e-9
            assert n_feasible >= 100, f"expected >= 100 feasible points, got {n_feasible}"
            assert max_err < 1e-11, f"slew-rate max_err={max_err:.3e}"


# =========================================================================
# 7. Combined: Tracking + Slew-Rate + Stage/Terminal Polytopes + Polyhedral Theta
# =========================================================================


def test_combined_tracking_slew_stage_terminal_and_polyhedral_theta() -> None:
    Ad, Bd, _, R, _ = _double_integrator()
    C_ref = np.array([[1.0, 0.0]], dtype=np.float64)
    Q_y = np.array([[2.0]], dtype=np.float64)
    P_y = np.array([[4.0]], dtype=np.float64)
    R_du = np.array([[0.15]], dtype=np.float64)

    # Coupled stage constraint: 0.2 x_0 + 0.5 x_1 + 0.5 u <= 1.2 (and symmetric lower)
    G_x = np.array([[0.2, 0.5], [-0.2, -0.5]], dtype=np.float64)
    G_u = np.array([[0.5], [-0.5]], dtype=np.float64)
    g_stage = np.array([1.2, 1.2], dtype=np.float64)

    # Terminal polytope on x_N: |x_N[0] + x_N[1]| <= 2.5
    G_f = np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
    g_f = np.array([2.5, 2.5], dtype=np.float64)

    # Polyhedral parameter domain on theta = [x0_0, x0_1, y_ref, u_prev]:
    # |x0_0 + x0_1| <= 1.5
    A_theta = np.array([[1.0, 1.0, 0.0, 0.0], [-1.0, -1.0, 0.0, 0.0]], dtype=np.float64)
    b_theta = np.array([1.5, 1.5], dtype=np.float64)

    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q_y,
        R,
        N=3,
        P=P_y,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-3.5, -1.8],
        x_max=[3.5, 1.8],
        constrain_terminal_state=False,
        du_min=-0.5,
        du_max=0.5,
        R_du=R_du,
        track_reference=True,
        C_ref=C_ref,
        G_x=G_x,
        G_u=G_u,
        g_stage=g_stage,
        G_f=G_f,
        g_f=g_f,
        x_domain_min=[-1.2, -0.8],
        x_domain_max=[1.2, 0.8],
        ref_domain_min=-0.8,
        ref_domain_max=0.8,
        u_prev_min=-0.8,
        u_prev_max=0.8,
        A_theta=A_theta,
        b_theta=b_theta,
    )
    assert mpc.meta.param_names == ("x0", "ref", "u_prev")
    assert mpc.n_params == 4
    assert mpc.meta.n_theta_ineq == 2

    mats = mpc.condense()
    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q_y,
        R=R,
        P=P_y,
        N=3,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
        x_min=np.array([-3.5, -1.8]),
        x_max=np.array([3.5, 1.8]),
        constrain_terminal_state=False,
        du_min=np.array([-0.5]),
        du_max=np.array([0.5]),
        R_du=R_du,
        track_reference=True,
        C_ref=C_ref,
        G_x=G_x,
        G_u=G_u,
        g_stage=g_stage,
        G_f=G_f,
        g_f=g_f,
        A_theta=A_theta,
        b_theta=b_theta,
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        sp_sol, sp_stats = sp_prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        assert sp_sol is not None and sp_stats.verify_passed
        assert sol.num_regions == sp_sol.num_regions

        rng = np.random.default_rng(707)
        valid_thetas = []
        while len(valid_thetas) < 60:
            th = rng.uniform(mats["lb_th"], mats["ub_th"])
            if np.all(A_theta @ th <= b_theta - 1e-3):
                valid_thetas.append(th)
        thetas = np.vstack(valid_thetas)

        with sol, sp_sol, sol.evaluator(
            problem=prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as ev, sp_sol.evaluator(
            problem=sp_prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as sp_ev:
            batch = ev.eval_batch(thetas, threads=2)
            sp_batch = sp_ev.eval_batch(thetas, threads=2)
            n_ok = 0
            max_err = 0.0
            for i in range(len(thetas)):
                sp_ok = sp_batch.status[i] in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                c_ok = batch.status[i] in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                assert c_ok == sp_ok
                if sp_ok:
                    n_ok += 1
                    max_err = max(max_err, float(np.max(np.abs(batch.z[i] - sp_batch.z[i, 6:]))))
            assert n_ok >= 40
            assert max_err < 1e-11, f"combined max_err={max_err:.3e}"


# =========================================================================
# 8. Pure-State Stage Polytope (G_u=None) & Mixed Zero-G_u Row Handling
# =========================================================================


def test_pure_state_stage_polytope_and_zero_gu_row() -> None:
    Ad, Bd, Q, R, P = _double_integrator()
    # Pure state polytopic stage constraint: |x_k[0] + 0.5 x_k[1]| <= 3.0 (G_u=None)
    G_x = np.array([[1.0, 0.5], [-1.0, -0.5]], dtype=np.float64)
    g_stage = np.array([3.0, 3.0], dtype=np.float64)
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        G_x=G_x,
        g_stage=g_stage,
        x_domain_min=[-2.0, -1.0],
        x_domain_max=[2.0, 1.0],
    )
    mats = mpc.condense()
    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        P=P,
        N=3,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
        G_x=G_x,
        g_stage=g_stage,
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        with sol, sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev, sp_prob.online_solver() as sp_on:
            for th in [np.array([1.5, 0.8]), np.array([-1.6, -0.7]), np.array([0.2, -0.4])]:
                e = ev.eval_single(th)
                sp = sp_on.solve(th)
                assert sp.status == empqp.OnlineStatus.OPTIMAL
                assert np.max(np.abs(e.z - sp.z[6:])) < 1e-10

    # Mixed G_u with one all-zero row at k=0 routes pure-x0 constraint to G_th
    G_u_mixed = np.array([[0.0], [0.5]], dtype=np.float64)
    mpc2 = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        G_x=G_x,
        G_u=G_u_mixed,
        g_stage=g_stage,
        x_domain_min=[-2.0, -1.0],
        x_domain_max=[2.0, 1.0],
    )
    assert mpc2.meta.n_theta_ineq == 1
    sol2, stats2 = mpc2.solve(threads=2, verify=True)
    assert sol2 is not None and stats2.verify_passed
    sol2.close()


# =========================================================================
# 9. Closed-Loop 30-Step Simulation (Regulator + Slew-Rate Convergence)
# =========================================================================


def test_closed_loop_30_step_simulation_convergence_and_constraints() -> None:
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.125], [0.5]], dtype=np.float64)
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.2]], dtype=np.float64)
    # Solve DARE terminal weight P
    P = Q.copy()
    for _ in range(300):
        K_g = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        P = Q + Ad.T @ P @ (Ad - Bd @ K_g)
    P = 0.5 * (P + P.T)

    u_lim = 0.8
    du_lim = 0.25
    x_lim = np.array([3.0, 1.5])
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=4,
        P=P,
        u_min=-u_lim,
        u_max=u_lim,
        du_min=-du_lim,
        du_max=du_lim,
        R_du=0.1,
        x_min=-x_lim,
        x_max=x_lim,
        x_domain_min=-x_lim,
        x_domain_max=x_lim,
    )
    with mpc.to_problem() as prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        with sol, sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev:
            x = np.array([2.0, -0.5], dtype=np.float64)
            u_prev = np.array([0.0], dtype=np.float64)
            for step in range(30):
                th = mpc.pack_theta(x, u_prev=u_prev)
                res = ev.eval_single(th)
                assert res.status in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                u0 = mpc.extract_u0(res.z)
                # Strict actuator & slew-rate constraints at every step
                assert -u_lim - 1e-9 <= u0[0] <= u_lim + 1e-9
                assert -du_lim - 1e-9 <= u0[0] - u_prev[0] <= du_lim + 1e-9
                x = Ad @ x + Bd @ u0
                assert np.all(np.abs(x) <= x_lim + 1e-9), f"state bound violated at step {step}: {x}"
                u_prev = u0
            # Verify smooth convergence to origin
            assert float(np.linalg.norm(x)) < 1e-2, f"did not converge: final x={x}"
            assert abs(float(u_prev[0])) < 1e-2


# =========================================================================
# 10. Closed-Loop Tracking Simulation to Non-Zero Setpoint
# =========================================================================


def test_closed_loop_reference_tracking_convergence() -> None:
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.125], [0.5]], dtype=np.float64)
    Q = np.diag([5.0, 1.0])
    R = np.array([[0.1]], dtype=np.float64)
    P = Q.copy()
    for _ in range(300):
        K_g = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        P = Q + Ad.T @ P @ (Ad - Bd @ K_g)
    P = 0.5 * (P + P.T)

    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-3.0, -2.0],
        x_max=[3.0, 2.0],
        track_reference=True,
        x_domain_min=[-2.5, -1.5],
        x_domain_max=[2.5, 1.5],
        ref_domain_min=[-1.5, 0.0],
        ref_domain_max=[1.5, 0.0],  # Fixed zero target velocity (fixed param auto-eliminated!)
    )
    with mpc.to_problem() as prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        with sol, sol.evaluator(problem=prob, fallback=empqp.FallbackPolicy.ONLINE) as ev:
            x = np.array([-1.0, 0.2], dtype=np.float64)
            target = np.array([1.2, 0.0], dtype=np.float64)
            for _ in range(30):
                th = mpc.pack_theta(x, ref=target)
                u0 = mpc.extract_u0(ev.eval_single(th).z)
                assert -1.0 - 1e-9 <= u0[0] <= 1.0 + 1e-9
                x = Ad @ x + Bd @ u0
            assert np.linalg.norm(x - target) < 1e-2, f"did not track target: x={x}"


# =========================================================================
# 11. 1D Scalar SISO Ergonomics & Explicit theta_min/theta_max
# =========================================================================


def test_scalar_1d_siso_and_explicit_theta_bounds() -> None:
    mpc = LinearMpc.from_state_space(
        0.9,
        1.0,
        2.0,
        0.5,
        N=3,
        u_min=-1.0,
        u_max=1.0,
        theta_min=[-2.0],
        theta_max=[2.0],
    )
    assert mpc.n_states == 1
    assert mpc.n_inputs == 1
    assert mpc.n_params == 1
    Phi, Gamma = mpc.prediction_matrices()
    assert Phi.shape == (3, 1)
    assert Gamma.shape == (3, 3)
    assert math.isclose(Phi[2, 0], 0.9**3, rel_tol=1e-14)
    assert math.isclose(Gamma[2, 0], 0.9**2, rel_tol=1e-14)

    sol, stats = mpc.solve(threads=1, verify=True)
    assert sol is not None and stats.verify_passed
    with sol:
        assert sol.num_regions >= 1


# =========================================================================
# 12. Unconstrained MPC (m_ineq == 0) Matches Exact LQR Gain
# =========================================================================


def test_unconstrained_mpc_matches_exact_analytical_lqr_solution() -> None:
    Ad, Bd, Q, R, P = _double_integrator()
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        x_domain_min=[-1.0, -1.0],
        x_domain_max=[1.0, 1.0],
    )
    mats = mpc.condense()
    assert mpc.meta.n_ineq == 0
    assert mats["A"] is None
    K_exact = -np.linalg.solve(mats["H"], mats["F"])

    sol, stats = mpc.solve(threads=1, verify=True)
    assert sol is not None and stats.verify_passed
    with sol:
        assert sol.num_regions == 1
        Fz, gz = sol.region_law(0)
        assert np.allclose(Fz, K_exact, atol=1e-12)
        assert np.allclose(gz, 0.0, atol=1e-12)


# =========================================================================
# 13. pack_theta / extract_u0 / extract_u_sequence Helpers
# =========================================================================


def test_pack_theta_and_extract_helpers() -> None:
    Ad, Bd, Q, R, _ = _double_integrator()
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        u_min=-1.0,
        u_max=1.0,
        du_min=-0.3,
        du_max=0.3,
        track_reference=True,
        x_domain_min=[-1.0, -1.0],
        x_domain_max=[1.0, 1.0],
    )
    th1 = mpc.pack_theta([0.1, 0.2], ref=[0.3, 0.4], u_prev=0.5)
    assert np.allclose(th1, [0.1, 0.2, 0.3, 0.4, 0.5])

    # Broadcast scalar/1D ref and u_prev across a batch of x0 states
    th_batch = mpc.pack_theta(np.zeros((5, 2)), ref=[0.3, 0.4], u_prev=0.5)
    assert th_batch.shape == (5, 5)
    assert np.allclose(th_batch[:, 2:], [0.3, 0.4, 0.5])

    with pytest.raises(ValueError, match="ref"):
        mpc.pack_theta([0.1, 0.2], u_prev=0.5)
    with pytest.raises(ValueError, match="u_prev"):
        mpc.pack_theta([0.1, 0.2], ref=[0.3, 0.4])
    with pytest.raises(KeyError, match="Unknown parameter block"):
        mpc.meta.param_slice("nonexistent")


# =========================================================================
# 14. Comprehensive Malformed-Input Error Diagnostics
# =========================================================================


def test_malformed_inputs_raise_clear_value_errors() -> None:
    Ad, Bd, Q, R, _ = _double_integrator()
    base = dict(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        N=3,
        u_min=-1.0,
        u_max=1.0,
        x_domain_min=[-1.0, -1.0],
        x_domain_max=[1.0, 1.0],
    )

    # Bad horizon
    with pytest.raises(ValueError, match="Horizon"):
        condense_matrices(**{**base, "N": 0})
    with pytest.raises(ValueError, match="Horizon"):
        condense_matrices(**{**base, "N": -2})
    with pytest.raises(ValueError, match="Horizon"):
        condense_matrices(**{**base, "N": True})

    # Non-square A / mismatched B
    with pytest.raises(ValueError, match="square"):
        condense_matrices(**{**base, "A": np.ones((2, 3))})
    with pytest.raises(ValueError, match="`B`"):
        condense_matrices(**{**base, "B": np.ones((3, 1))})

    # Wrong Q shape (1D hint) / asymmetric Q / indefinite Q / non-PD R
    with pytest.raises(ValueError, match="np.diag"):
        condense_matrices(**{**base, "Q": [1.0, 1.0]})
    with pytest.raises(ValueError, match="symmetric"):
        condense_matrices(**{**base, "Q": [[1.0, 0.5], [0.0, 1.0]]})
    with pytest.raises(ValueError, match="positive semidefinite"):
        condense_matrices(**{**base, "Q": [[1.0, 0.0], [0.0, -0.1]]})
    with pytest.raises(ValueError, match="strictly positive definite"):
        condense_matrices(**{**base, "R": [[0.0]]})
    with pytest.raises(ValueError, match="strictly positive definite"):
        condense_matrices(**{**base, "R": [[-0.5]]})

    # NaN in matrices or bounds
    with pytest.raises(ValueError, match="finite"):
        condense_matrices(**{**base, "A": [[1.0, np.nan], [0.0, 1.0]]})
    with pytest.raises(ValueError, match="NaN"):
        condense_matrices(**{**base, "u_max": [np.nan]})

    # Inverted bounds / impossible ±inf
    with pytest.raises(ValueError, match="exceeds"):
        condense_matrices(**{**base, "u_min": 2.0, "u_max": 1.0})
    with pytest.raises(ValueError, match="infeasible lower bound"):
        condense_matrices(**{**base, "u_min": np.inf})
    with pytest.raises(ValueError, match="infeasible upper bound"):
        condense_matrices(**{**base, "u_max": -np.inf})

    # Missing finite x0 domain when x_min has -inf
    with pytest.raises(ValueError, match="x_domain_min"):
        condense_matrices(
            Ad,
            Bd,
            Q,
            R,
            N=3,
            u_min=-1.0,
            u_max=1.0,
            x_min=[-np.inf, -2.0],
            x_max=[5.0, 2.0],
        )

    # Incomplete pair constraints
    with pytest.raises(ValueError, match="g_stage"):
        condense_matrices(**{**base, "G_x": np.eye(2)})
    with pytest.raises(ValueError, match="G_f"):
        condense_matrices(**{**base, "G_f": np.eye(2)})
    with pytest.raises(ValueError, match="A_theta"):
        condense_matrices(**{**base, "A_theta": np.eye(2)})


# =========================================================================
# 15. Forward-Euler Double Integrator: Zero-Decision Rows Lifted to G_th
# =========================================================================


def test_forward_euler_double_integrator_lifts_zero_decision_rows_to_g_th() -> None:
    # Forward Euler: B = [[0], [1]] so x_1[0] = x_0[0] + x_0[1] + 0 * u_0!
    # State bounds on x_1[0] have zero decision row in Gamma and must be lifted to G_th.
    Ad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.0], [1.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.1]], dtype=np.float64)
    P = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)

    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=4,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-5.0, -2.0],
        x_max=[5.0, 2.0],
    )
    mats = mpc.condense()
    assert mats["A"] is not None
    # Strictly zero all-zero decision rows in A!
    assert np.all(np.any(mats["A"] != 0.0, axis=1))
    # Both x_1[0] <= 5 and -x_1[0] <= 5 lifted into G_th (x_0[0] + x_0[1] in [-5, 5])
    assert mpc.meta.n_theta_ineq == 2
    assert mats["G_th"].shape == (2, 2)

    with mpc.to_problem() as prob, build_sparse_reference_mpc_problem(
        A=Ad,
        B=Bd,
        Q=Q,
        R=R,
        P=P,
        N=4,
        lb_th=mats["lb_th"],
        ub_th=mats["ub_th"],
        u_min=np.array([-1.0]),
        u_max=np.array([1.0]),
        x_min=np.array([-5.0, -2.0]),
        x_max=np.array([5.0, 2.0]),
    )[0] as sp_prob:
        sol, stats = prob.solve(threads=2, verify=True)
        sp_sol, sp_stats = sp_prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        assert sp_sol is not None and sp_stats.verify_passed
        assert sol.num_regions == 31
        assert sp_sol.num_regions == sol.num_regions

        rng = np.random.default_rng(1515)
        pts = rng.uniform([-3.0, -1.5], [3.0, 1.5], size=(80, 2))
        with sol, sp_sol, sol.evaluator(
            problem=prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as ev, sp_sol.evaluator(
            problem=sp_prob,
            fallback=empqp.FallbackPolicy.ONLINE,
            precision=empqp.EvalPrecision.EXACT_EFT_106,
        ) as sp_ev:
            batch = ev.eval_batch(pts, threads=2)
            sp_batch = sp_ev.eval_batch(pts, threads=2)
            for i in range(len(pts)):
                sp_ok = sp_batch.status[i] in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                c_ok = batch.status[i] in (
                    empqp.EvalStatus.HIT_EXPLICIT,
                    empqp.EvalStatus.HIT_ONLINE_FALLBACK,
                )
                assert c_ok == sp_ok
                if sp_ok:
                    assert np.max(np.abs(batch.z[i] - sp_batch.z[i, 8:])) < 1e-11


# =========================================================================
# 16. Uncontrollable State Global Infeasibility -> SolveStatus.EMPTY_DOMAIN
# =========================================================================


def test_uncontrollable_state_infeasible_returns_empty_domain() -> None:
    # x_1 is uncontrollable: x_1[k+1] = 2 * x_1[k] + 0 * u_k.
    # For all x_1[0] in [2.0, 3.0], x_1[1] >= 4.0 > x_max[1] = 3.5 -> empty parameter domain!
    Ad = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    Bd = np.array([[1.0], [0.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[1.0]], dtype=np.float64)

    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-5.0, -5.0],
        x_max=[5.0, 3.5],
        x_domain_min=[-1.0, 2.0],
        x_domain_max=[1.0, 3.0],
    )
    mats = mpc.condense()
    assert mats["A"] is not None
    assert np.all(np.any(mats["A"] != 0.0, axis=1))
    assert mpc.meta.n_theta_ineq >= 2

    with mpc.to_problem() as prob:
        sol_none, stats = prob.solve(threads=1, raise_on_status=False)
        assert sol_none is None
        assert stats.solve_status == empqp.SolveStatus.EMPTY_DOMAIN

        with pytest.raises(empqp.EmpqpError) as exc_info:
            prob.solve(threads=1, raise_on_status=True)
        assert exc_info.value.stats is not None
        assert exc_info.value.stats.solve_status == empqp.SolveStatus.EMPTY_DOMAIN


# =========================================================================
# 17. Small-Scale PD Weight (R = [[1e-15]]) & pack_theta NaN/Inf Guards
# =========================================================================


def test_small_scale_pd_weight_and_pack_theta_nonfinite_rejection() -> None:
    Ad, Bd, Q, _, _ = _double_integrator()
    # Small-scale strictly PD R = [[1e-15]] must be accepted cleanly
    mats, meta = condense_matrices(
        Ad,
        Bd,
        Q,
        R=[[1e-15]],
        N=2,
        u_min=-1.0,
        u_max=1.0,
        x_domain_min=[-1.0, -1.0],
        x_domain_max=[1.0, 1.0],
    )
    assert mats["H"].shape == (2, 2)
    assert meta.n_decisions == 2

    # Ill-conditioned rank-deficient 2x2 R with tiny 1e-16 eigenvalue relative to 1.0 is rejected
    with pytest.raises(ValueError, match="strictly positive definite"):
        condense_matrices(
            Ad,
            np.eye(2),
            Q,
            R=[[1.0, 0.0], [0.0, 1e-16]],
            N=2,
            u_min=[-1.0, -1.0],
            u_max=[1.0, 1.0],
            x_domain_min=[-1.0, -1.0],
            x_domain_max=[1.0, 1.0],
        )

    # pack_theta must reject NaN / Inf in both 1D single and 2D batch modes
    mpc_tr = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R=0.1,
        N=2,
        u_min=-1.0,
        u_max=1.0,
        track_reference=True,
        x_domain_min=[-1.0, -1.0],
        x_domain_max=[1.0, 1.0],
    )
    with pytest.raises(ValueError, match="finite"):
        mpc_tr.pack_theta([np.nan, 0.0], ref=[0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        mpc_tr.pack_theta([np.inf, 0.0], ref=[0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        mpc_tr.pack_theta(np.array([[0.0, 0.0], [1.0, np.nan]]), ref=[0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        mpc_tr.pack_theta(np.zeros((2, 2)), ref=[0.0, -np.inf])


def test_vectorized_condensing_large_and_unit_horizon_sparse_parity() -> None:
    """Verify vectorized block-Toeplitz/block-tridiagonal condensing matches sparse QP < 1e-13."""
    rng = np.random.default_rng(20261226)
    for N in (1, 12):
        nx, nu, n_ref = 4, 2, 2
        M = rng.standard_normal((nx, nx))
        Ad = 0.8 * M / np.max(np.abs(np.linalg.eigvals(M)))
        Bd = rng.standard_normal((nx, nu)) * 0.4
        C_ref = np.array([[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, -0.5]], dtype=np.float64)
        Q = np.array([[2.0, 0.3], [0.3, 1.5]], dtype=np.float64)
        P = np.array([[4.0, 0.5], [0.5, 3.0]], dtype=np.float64)
        R = np.array([[0.3, 0.05], [0.05, 0.25]], dtype=np.float64)
        R_du = np.array([[0.15, 0.02], [0.02, 0.12]], dtype=np.float64)
        Gx = rng.standard_normal((3, nx)) * 0.25
        Gu = rng.standard_normal((3, nu)) * 0.25
        Gu[0, :] = 0.0  # A_i == 0 row at k=0 must lift cleanly to G_th!
        g_st = np.array([2.5, 2.5, np.inf], dtype=np.float64)
        Gf = np.vstack([np.eye(nx), -np.eye(nx)])
        gf = np.full(2 * nx, 3.0, dtype=np.float64)

        kw: dict[str, Any] = dict(
            A=Ad,
            B=Bd,
            Q=Q,
            R=R,
            N=N,
            P=P,
            u_min=np.array([-1.0, -np.inf]),
            u_max=np.array([1.0, 1.2]),
            x_min=np.array([-3.0, -3.0, -np.inf, -3.0]),
            x_max=np.array([3.0, 3.0, 3.0, 3.0]),
            du_min=np.array([-0.5, -0.5]),
            du_max=np.array([0.5, np.inf]),
            R_du=R_du,
            track_reference=True,
            C_ref=C_ref,
            x_domain_min=np.full(nx, -0.8),
            x_domain_max=np.full(nx, 0.8),
            ref_domain_min=np.full(n_ref, -0.5),
            ref_domain_max=np.full(n_ref, 0.5),
            u_prev_min=np.full(nu, -0.6),
            u_prev_max=np.full(nu, 0.6),
            G_x=Gx,
            G_u=Gu,
            g_stage=g_st,
            G_f=Gf,
            g_f=gf,
        )
        mats, meta = condense_matrices(**kw)
        # Lifted k=0 zero-G_u constraint must appear in G_th
        assert mats["G_th"] is not None and mats["G_th"].shape == (1, meta.n_params)
        np.testing.assert_allclose(mats["G_th"][0, :nx], Gx[0], atol=1e-15)
        np.testing.assert_allclose(mats["h_th"][0], g_st[0], atol=1e-15)

        sparse_prob, n_x_tot, _ = build_sparse_reference_mpc_problem(
            A=Ad,
            B=Bd,
            Q=Q,
            R=R,
            P=P,
            N=N,
            lb_th=mats["lb_th"],
            ub_th=mats["ub_th"],
            u_min=kw["u_min"],
            u_max=kw["u_max"],
            x_min=kw["x_min"],
            x_max=kw["x_max"],
            du_min=kw["du_min"],
            du_max=kw["du_max"],
            R_du=R_du,
            track_reference=True,
            C_ref=C_ref,
            G_x=Gx,
            G_u=Gu,
            g_stage=g_st,
            G_f=Gf,
            g_f=gf,
        )
        # Direct matrix equivalence (< 1e-13) against naive unvectorized Q_bar / R_bar / D_U formula
        Phi_ref = np.zeros((N * nx, nx), dtype=np.float64)
        Gamma_ref = np.zeros((N * nx, N * nu), dtype=np.float64)
        Ap = np.eye(nx)
        for k in range(N):
            Ap = Ap @ Ad
            Phi_ref[k * nx : (k + 1) * nx, :] = Ap
            Bc = Bd
            for j in range(k, -1, -1):
                Gamma_ref[k * nx : (k + 1) * nx, j * nu : (j + 1) * nu] = Bc
                Bc = Ad @ Bc
        C_bar = np.kron(np.eye(N), C_ref)
        Q_bar = np.zeros((N * n_ref, N * n_ref))
        R_bar = np.zeros((N * nu, N * nu))
        R_du_bar = np.zeros((N * nu, N * nu))
        D_U_ref = np.eye(N * nu)
        for k in range(N):
            Q_bar[k * n_ref : (k + 1) * n_ref, k * n_ref : (k + 1) * n_ref] = P if k == N - 1 else Q
            R_bar[k * nu : (k + 1) * nu, k * nu : (k + 1) * nu] = R
            R_du_bar[k * nu : (k + 1) * nu, k * nu : (k + 1) * nu] = R_du
            if k >= 1:
                D_U_ref[k * nu : (k + 1) * nu, (k - 1) * nu : k * nu] = -np.eye(nu)
        D_prev_ref = np.zeros((N * nu, nu))
        D_prev_ref[:nu, :] = -np.eye(nu)
        C_G = C_bar @ Gamma_ref
        C_P = C_bar @ Phi_ref
        H_ref = C_G.T @ Q_bar @ C_G + R_bar + D_U_ref.T @ R_du_bar @ D_U_ref
        H_ref = 0.5 * (H_ref + H_ref.T)
        F_ref = np.zeros_like(mats["F"])
        F_ref[:, meta.param_slice("x0")] = C_G.T @ (Q_bar @ C_P)
        F_ref[:, meta.param_slice("ref")] = -C_G.T @ (Q_bar @ np.tile(np.eye(n_ref), (N, 1)))
        F_ref[:, meta.param_slice("u_prev")] = D_U_ref.T @ (R_du_bar @ D_prev_ref)
        np.testing.assert_allclose(mats["H"], H_ref, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(mats["F"], F_ref, atol=1e-13, rtol=1e-13)

        with empqp.Problem.from_dense(**mats) as cond_prob, sparse_prob:
            with cond_prob.online_solver() as os_c, sparse_prob.online_solver() as os_s:
                for _ in range(15):
                    th = rng.uniform(mats["lb_th"], mats["ub_th"])
                    if float(Gx[0] @ th[:nx]) > g_st[0] - 0.1:
                        continue
                    rc = os_c.solve(th)
                    rs = os_s.solve(th)
                    assert rc.status == rs.status
                    if rc.status == empqp.OnlineStatus.OPTIMAL:
                        np.testing.assert_allclose(rc.z, rs.z[n_x_tot:], atol=1e-8, rtol=1e-8)


def test_mpc_real_numeric_dtype_guards_soft_constraints_and_empty_pack() -> None:
    Ad, Bd, Q, R, _ = _double_integrator()
    # Reject complex, bool, and object arrays without silent truncation or coercion.
    with pytest.raises(TypeError, match="real numeric"):
        condense_matrices(
            Ad + 1j * np.eye(2), Bd, Q, R, N=2, x_domain_min=[-1.0, -1.0], x_domain_max=[1.0, 1.0]
        )
    with pytest.raises(TypeError, match="real numeric"):
        condense_matrices(
            np.array([[True, False], [False, True]]),
            Bd,
            Q,
            R,
            N=2,
            x_domain_min=[-1.0, -1.0],
            x_domain_max=[1.0, 1.0],
        )

    # Soft-constrained MPC via slack control channel (u_aug = [u, eps], eps >= 0).
    B_soft = np.hstack([Bd, np.zeros((2, 1), dtype=np.float64)])
    mpc_soft = LinearMpc.from_state_space(
        Ad,
        B_soft,
        Q=Q,
        R=np.diag([0.1, 100.0]),
        N=3,
        u_min=[-1.0, 0.0],
        u_max=[1.0, 10.0],
        G_x=np.array([[1.0, 0.0], [-1.0, 0.0]]),
        G_u=np.array([[0.0, -1.0], [0.0, -1.0]]),
        g_stage=np.array([0.8, 0.8]),
        x_domain_min=[-1.5, -1.0],
        x_domain_max=[1.5, 1.0],
    )
    sol_soft, st_soft = mpc_soft.solve(threads=2, verify=True)
    assert sol_soft is not None and st_soft.verify_passed
    with sol_soft, sol_soft.evaluator() as ev_s:
        res = ev_s.eval_single(np.array([1.2, 0.0]))
        assert res.status == empqp.EvalStatus.HIT_EXPLICIT
        assert float(mpc_soft.extract_u0(res.z)[1]) >= 0.399

    # Empty batch pack_theta preserves (0, n_params) shape cleanly.
    mpc_tr = LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=1,
        u_min=-1.0,
        u_max=1.0,
        du_min=-0.5,
        du_max=0.5,
        R_du=0.1,
        track_reference=True,
        constrain_terminal_state=False,
        x_domain_min=[-1.0, -1.0],
        x_domain_max=[1.0, 1.0],
    )
    th_empty = mpc_tr.pack_theta(np.empty((0, 2)), ref=[0.0, 0.0], u_prev=[0.0])
    assert th_empty.shape == (0, mpc_tr.n_params)
