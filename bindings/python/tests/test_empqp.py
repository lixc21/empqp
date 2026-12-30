"""Comprehensive unittest/pytest suite for empQP Python/NumPy ctypes bindings."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import sys
import tempfile
import unittest

# Allow direct execution via `python3 bindings/python/tests/test_empqp.py`.
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402

import empqp  # noqa: E402
from empqp import (  # noqa: E402
    ABI_VERSION_1_0,
    ABI_VERSION_1_1,
    REGION_NONE,
    EmpqpError,
    ErrorCode,
    EvalPrecision,
    EvalStatus,
    Evaluator,
    FallbackPolicy,
    OnlineSolver,
    OnlineStatus,
    Problem,
    ProblemClass,
    SinkMode,
    Solution,
    SolveStatus,
    VerifyStatus,
    abi_version,
)
from empqp._ffi import _EmpqpSolveConfig, _EmpqpSolveStats, _EmpqpVerifyReport  # noqa: E402


def _make_dense_problem(*, with_output_map: bool = True) -> Problem:
    """Build a dense 3-var, 2-param strictly convex mpQP with equality + polyhedral Theta."""
    H = np.array(
        [
            [3.0, 0.6, -0.2],
            [0.6, 2.5, 0.4],
            [-0.2, 0.4, 2.0],
        ],
        dtype=np.float64,
    )
    c = np.array([0.1, -0.15, 0.05], dtype=np.float64)
    F = np.array(
        [
            [-2.2, 0.3],
            [0.4, -2.0],
            [-0.5, -0.6],
        ],
        dtype=np.float64,
    )
    A = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    b = np.array([1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.1], dtype=np.float64)
    S = np.zeros((7, 2), dtype=np.float64)
    S[6, :] = [0.15, -0.10]

    A_eq = np.array([[0.5, -0.5, 1.0]], dtype=np.float64)
    b_eq = np.array([0.0], dtype=np.float64)
    S_eq = np.array([[0.2, 0.1]], dtype=np.float64)

    lb_th = np.array([-1.5, -1.5], dtype=np.float64)
    ub_th = np.array([1.5, 1.5], dtype=np.float64)
    G_th = np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
    h_th = np.array([2.0, 2.0], dtype=np.float64)

    u_map_C = np.array([[1.0, 0.0, 0.0]], dtype=np.float64) if with_output_map else None
    u_map_d = np.array([0.25], dtype=np.float64) if with_output_map else None

    return Problem.from_dense(
        H=H,
        c=c,
        F=F,
        A=A,
        b=b,
        S=S,
        A_eq=A_eq,
        b_eq=b_eq,
        S_eq=S_eq,
        lb_th=lb_th,
        ub_th=ub_th,
        G_th=G_th,
        h_th=h_th,
        u_map_C=u_map_C,
        u_map_d=u_map_d,
    )


class TestEmpqpBindings(unittest.TestCase):
    def test_abi_version_and_struct_sizes(self) -> None:
        self.assertEqual(ABI_VERSION_1_0, 0x0001_0000)
        self.assertEqual(abi_version(), ABI_VERSION_1_1)
        self.assertEqual(ctypes.sizeof(_EmpqpSolveConfig), 64)
        self.assertEqual(ctypes.sizeof(_EmpqpSolveStats), 112)
        self.assertEqual(ctypes.sizeof(_EmpqpVerifyReport), 80)

    def test_offline_solve_verify_and_empsol_roundtrip(self) -> None:
        with _make_dense_problem(with_output_map=True) as prob:
            self.assertEqual(prob.dims, (3, 8, 2, 1, 2, 1))
            sol, stats = prob.solve(
                radius=1e-7,
                threads=2,
                verify=True,
                compute_duals=True,
                compute_value_fn=True,
            )
            assert sol is not None
            with sol:
                self.assertEqual(stats.solve_status, SolveStatus.SOLVED)
                self.assertEqual(stats.problem_class, ProblemClass.STRICT_CONVEX_QP)
                self.assertTrue(stats.verify_passed)
                self.assertEqual(stats.verify_status, VerifyStatus.PASS)
                self.assertGreaterEqual(stats.n_regions, 5)
                self.assertEqual(stats.inward_probes, 0)
                self.assertEqual(stats.zero_vol_expanded, 0)

                # Count-only sink parity.
                sol_none, c_stats = prob.solve(sink_mode=SinkMode.COUNT_ONLY, threads=2)
                self.assertIsNone(sol_none)
                self.assertEqual(c_stats.n_regions, stats.n_regions)

                # Independent verification.
                rep = sol.verify(prob, threads=2)
                self.assertTrue(rep.passed)
                self.assertEqual(rep.status, VerifyStatus.PASS)
                self.assertEqual(rep.structural_errors, 0)
                self.assertEqual(rep.kkt_failures, 0)
                self.assertEqual(rep.overlap_errors, 0)
                self.assertEqual(rep.true_gaps, 0)
                self.assertEqual(rep.unresolved_gaps, 0)
                self.assertLessEqual(rep.max_kkt_err, 1e-9)

                # .empqpsol save/load round-trip.
                with tempfile.TemporaryDirectory() as tmpdir:
                    sol_path = Path(tmpdir) / "test_roundtrip.empqpsol"
                    sol.save(sol_path)
                    self.assertTrue(sol_path.is_file())
                    with Solution.load(sol_path) as sol2:
                        self.assertEqual(sol2.num_regions, sol.num_regions)
                        self.assertEqual(sol2.dims, sol.dims)
                        fz0, gz0 = sol.region_law(0)
                        fz1, gz1 = sol2.region_law(0)
                        np.testing.assert_array_equal(fz0, fz1)
                        np.testing.assert_array_equal(gz0, gz1)

    def test_single_batch_eval_online_parity_and_jacobian_fd(self) -> None:
        rng = np.random.default_rng(20261214)
        with _make_dense_problem(with_output_map=False) as prob:
            sol, _ = prob.solve(threads=2, verify=True)
            assert sol is not None
            with sol, sol.evaluator(
                problem=prob,
                fallback=FallbackPolicy.ONLINE,
                precision=EvalPrecision.ADAPTIVE_EFT_106,
            ) as ev, prob.online_solver() as online:
                self.assertEqual((ev.n, ev.p), (3, 2))
                self.assertEqual((online.n, online.p), (3, 2))

                # Sample N=1000 interior points inside [-1.45, 1.45]^2 and |th0 + th1| <= 1.95.
                pts = []
                while len(pts) < 1000:
                    cand = rng.uniform(-1.45, 1.45, size=(2000, 2))
                    mask = np.abs(cand[:, 0] + cand[:, 1]) <= 1.95
                    pts.extend(cand[mask])
                thetas = np.ascontiguousarray(np.array(pts[:1000], dtype=np.float64))

                batch = ev.eval_batch(thetas, threads=2, return_jacobian=True)
                self.assertEqual(batch.z.shape, (1000, 3))
                self.assertEqual(batch.region_ids.shape, (1000,))
                self.assertEqual(batch.status.shape, (1000,))
                self.assertEqual(batch.fz_jacobian.shape, (1000, 3, 2))
                self.assertTrue(np.all(batch.status == int(EvalStatus.HIT_EXPLICIT)))
                self.assertTrue(np.all(batch.region_ids != REGION_NONE))

                # Verify single eval + OnlineSolver parity (||z_explicit - z_online||_inf < 1e-10).
                max_online_diff = 0.0
                for q in range(250):
                    th = thetas[q]
                    single = ev.eval_single(th)
                    self.assertEqual(single.status, EvalStatus.HIT_EXPLICIT)
                    np.testing.assert_allclose(single.z, batch.z[q], atol=1e-12, rtol=0.0)

                    on_res = online.solve(th)
                    self.assertEqual(on_res.status, OnlineStatus.OPTIMAL)
                    self.assertTrue(math.isfinite(on_res.objective))
                    diff = float(np.max(np.abs(batch.z[q] - on_res.z)))
                    max_online_diff = max(max_online_diff, diff)
                self.assertLess(max_online_diff, 1e-10)

                # Verify F_z matches exact region_law(r)[0] bit-for-bit AND central FD < 1e-8.
                eps = 1e-6
                fd_checked = 0
                max_fd_err = 0.0
                for q in range(400):
                    r_id = int(batch.region_ids[q])
                    fz_law, _ = sol.region_law(r_id)
                    np.testing.assert_array_equal(batch.fz_jacobian[q], fz_law)

                    th = thetas[q]
                    fd_jac = np.zeros((3, 2), dtype=np.float64)
                    interior = True
                    for j in range(2):
                        th_p = th.copy()
                        th_m = th.copy()
                        th_p[j] += eps
                        th_m[j] -= eps
                        rp = ev.eval_single(th_p)
                        rm = ev.eval_single(th_m)
                        if rp.region_id != r_id or rm.region_id != r_id:
                            interior = False
                            break
                        fd_jac[:, j] = (rp.z - rm.z) / (2.0 * eps)
                    if interior:
                        fd_checked += 1
                        err = float(np.max(np.abs(batch.fz_jacobian[q] - fd_jac)))
                        max_fd_err = max(max_fd_err, err)

                self.assertGreaterEqual(fd_checked, 150)
                self.assertLess(max_fd_err, 1e-8)

                # Test strided non-contiguous input slice & pre-allocated zero-copy outputs.
                strided = thetas[::4]  # non-contiguous view of shape (250, 2)
                self.assertFalse(strided.flags["C_CONTIGUOUS"])
                z_pre = np.empty((250, 3), dtype=np.float64)
                fz_pre = np.empty((250, 3, 2), dtype=np.float64)
                res_pre = ev.eval_batch(
                    strided,
                    threads=1,
                    return_region_ids=False,
                    return_status=False,
                    z_out=z_pre,
                    fz_out=fz_pre,
                )
                self.assertIs(res_pre.z, z_pre)
                self.assertIs(res_pre.fz_jacobian, fz_pre)
                self.assertIsNone(res_pre.region_ids)
                self.assertIsNone(res_pre.status)
                np.testing.assert_allclose(z_pre, batch.z[::4], atol=1e-12, rtol=0.0)
                np.testing.assert_array_equal(fz_pre, batch.fz_jacobian[::4])

    def test_pure_mplp_and_precision_modes(self) -> None:
        # Pure mpLP (H=None) with equality z0 + z1 == theta0, 0 <= z0, z1 <= 1.
        with Problem.from_dense(
            H=None,
            c=np.array([-1.0, -2.0]),
            A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
            b=np.array([1.0, 0.0, 1.0, 0.0]),
            A_eq=np.array([[1.0, 1.0]]),
            b_eq=np.array([0.0]),
            S_eq=np.array([[1.0]]),
            lb_th=np.array([0.1]),
            ub_th=np.array([1.9]),
        ) as prob:
            sol, stats = prob.solve(verify=True)
            assert sol is not None
            self.assertEqual(stats.problem_class, ProblemClass.LINEAR_PROGRAM)
            self.assertTrue(stats.verify_passed)

            with sol:
                for prec in (
                    EvalPrecision.FAST_53,
                    EvalPrecision.ADAPTIVE_EFT_106,
                    EvalPrecision.EXACT_EFT_106,
                ):
                    with Evaluator(
                        sol,
                        fallback=FallbackPolicy.EXPLICIT_ONLY,
                        precision=prec,
                    ) as ev:
                        r1 = ev.eval_single(np.array([0.6]))
                        self.assertEqual(r1.status, EvalStatus.HIT_EXPLICIT)
                        np.testing.assert_allclose(r1.z, [0.0, 0.6], atol=1e-10)

                        r2 = ev.eval_single(np.array([1.4]))
                        self.assertEqual(r2.status, EvalStatus.HIT_EXPLICIT)
                        np.testing.assert_allclose(r2.z, [0.4, 1.0], atol=1e-10)

                        # Out-of-domain point returns OUT_OF_DOMAIN cleanly.
                        r_ood = ev.eval_single(np.array([5.0]))
                        self.assertEqual(r_ood.status, EvalStatus.OUT_OF_DOMAIN)
                        self.assertEqual(r_ood.region_id, REGION_NONE)

    def test_error_handling_and_raii_safety(self) -> None:
        # Missing file -> EMPQP_ERR_IO
        with self.assertRaises(EmpqpError) as ctx:
            Problem.load("/nonexistent_empqp_py_test.mpqpbin")
        self.assertEqual(ctx.exception.code, ErrorCode.IO)

        # NaN in H -> EMPQP_ERR_INVALID_ARG
        with self.assertRaises(EmpqpError) as ctx:
            Problem.from_dense(
                H=np.array([[np.nan]], dtype=np.float64),
                A=np.array([[1.0]], dtype=np.float64),
                b=np.array([1.0], dtype=np.float64),
                lb_th=np.array([-1.0]),
                ub_th=np.array([1.0]),
            )
        self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

        # Shape mismatch -> ValueError
        with self.assertRaises(ValueError):
            Problem.from_dense(
                H=np.eye(2),
                c=np.zeros(3),
                lb_th=np.array([-1.0]),
                ub_th=np.array([1.0]),
            )

        with _make_dense_problem(with_output_map=False) as prob:
            # Invalid radius < R_MIN_FLOOR (1e-10)
            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(radius=1e-11)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

            # verify=True with COUNT_ONLY -> EMPQP_ERR_INVALID_ARG
            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(sink_mode=SinkMode.COUNT_ONLY, verify=True)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

            sol, _ = prob.solve()
            assert sol is not None
            with sol:
                # FallbackPolicy.ONLINE without problem -> EMPQP_ERR_INVALID_ARG
                with self.assertRaises(EmpqpError) as ctx:
                    Evaluator(sol, problem=None, fallback=FallbackPolicy.ONLINE)
                self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

                # NaN in eval_single / eval_batch -> EMPQP_ERR_INVALID_ARG
                with Evaluator(sol) as ev:
                    with self.assertRaises(EmpqpError) as ctx:
                        ev.eval_single(np.array([np.nan, 0.0]))
                    self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

                    with self.assertRaises(EmpqpError) as ctx:
                        ev.eval_batch(np.array([[0.0, np.inf]], dtype=np.float64))
                    self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

                    # Empty batch (n_batch == 0) succeeds cleanly.
                    empty = ev.eval_batch(np.empty((0, 2), dtype=np.float64), return_jacobian=True)
                    self.assertEqual(empty.z.shape, (0, 3))
                    self.assertEqual(empty.fz_jacobian.shape, (0, 3, 2))

            # Accessing closed Solution handle raises EmpqpError(NULL), double-close is no-op.
            self.assertTrue(sol.closed)
            sol.close()
            with self.assertRaises(EmpqpError) as ctx:
                _ = sol.num_regions
            self.assertEqual(ctx.exception.code, ErrorCode.NULL)

    def test_online_fallback_jacobian_nearest_region_and_output_map(self) -> None:
        self.assertEqual(empqp.__version__, "1.0.1")
        with _make_dense_problem(with_output_map=False) as prob:
            # Attach and verify dynamic output map setter.
            self.assertEqual(prob.ny, 0)
            prob.set_output_map(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([0.0, 1.0]))
            self.assertEqual(prob.ny, 2)

            # Solve with a coarse radius so small corner regions are omitted,
            # exercising FallbackPolicy.ONLINE (including KKT F_z Jacobian) and NEAREST_REGION.
            sol_coarse, stats = prob.solve(radius=0.6)
            assert sol_coarse is not None
            self.assertEqual(stats.solve_status, SolveStatus.SOLVED)
            self.assertEqual(sol_coarse.ny, 2)

            with sol_coarse, sol_coarse.evaluator(
                problem=prob,
                fallback=FallbackPolicy.ONLINE,
                precision=EvalPrecision.ADAPTIVE_EFT_106,
            ) as ev_online, sol_coarse.evaluator(
                problem=prob,
                fallback=FallbackPolicy.NEAREST_REGION,
                precision=EvalPrecision.ADAPTIVE_EFT_106,
            ) as ev_near, prob.online_solver() as online:
                # Sweep grid to find points hitting OnlineFallback (if any) and verify exact parity + F_z.
                grid = np.array(
                    [
                        [t0, t1]
                        for t0 in np.linspace(-1.45, 1.45, 15)
                        for t1 in np.linspace(-1.45, 1.45, 15)
                        if abs(t0 + t1) <= 1.95
                    ],
                    dtype=np.float64,
                )
                res = ev_online.eval_batch(grid, threads=2, return_jacobian=True)
                self.assertTrue(
                    np.all(
                        (res.status == int(EvalStatus.HIT_EXPLICIT))
                        | (res.status == int(EvalStatus.HIT_ONLINE_FALLBACK))
                    )
                )
                for q in range(len(grid)):
                    on_res = online.solve(grid[q])
                    self.assertEqual(on_res.status, OnlineStatus.OPTIMAL)
                    np.testing.assert_allclose(res.z[q], on_res.z, atol=1e-10, rtol=0.0)

                # Check FD on any HitOnlineFallback points too.
                fb_indices = np.where(res.status == int(EvalStatus.HIT_ONLINE_FALLBACK))[0]
                eps = 1e-6
                for q in fb_indices[:20]:
                    th = grid[q]
                    fd = np.zeros((3, 2), dtype=np.float64)
                    for j in range(2):
                        tp = th.copy()
                        tm = th.copy()
                        tp[j] += eps
                        tm[j] -= eps
                        zp = online.solve(tp).z
                        zm = online.solve(tm).z
                        fd[:, j] = (zp - zm) / (2.0 * eps)
                    # Only assert FD away from non-differentiable active-set kinks.
                    tp2 = th + np.array([2 * eps, 0.0])
                    if np.max(np.abs((online.solve(tp2).z - res.z[q]) / (2 * eps) - fd[:, 0])) < 1e-4:
                        np.testing.assert_allclose(res.fz_jacobian[q], fd, atol=1e-6, rtol=1e-5)

                # Nearest-region evaluator also succeeds cleanly across the grid.
                res_near = ev_near.eval_batch(grid[:32], threads=1)
                self.assertEqual(res_near.z.shape, (32, 3))
                self.assertTrue(
                    np.all(
                        (res_near.status == int(EvalStatus.HIT_EXPLICIT))
                        | (res_near.status == int(EvalStatus.HIT_NEAREST_REGION))
                        | (res_near.status == int(EvalStatus.HIT_ONLINE_FALLBACK))
                    )
                )

    def test_input_validation_bounds_alignment_and_list_of_ndarrays(self) -> None:
        with _make_dense_problem(with_output_map=False) as prob:
            # Negative and out-of-range unsigned integer arguments raise ValueError.
            with self.assertRaises(ValueError):
                prob.solve(threads=-1)
            with self.assertRaises(ValueError):
                prob.solve(max_mem_bytes=-16)
            with self.assertRaises(ValueError):
                prob.solve(max_regions=-1)
            with self.assertRaises(ValueError):
                prob.solve(decomp_budget=-1)
            with self.assertRaises(ValueError):
                prob.solve(sink_mode=-1)
            with self.assertRaises(ValueError):
                prob.solve(threads=1 << 32)
            # Overflowing timeout_s rejected cleanly with EMPQP_ERR_INVALID_ARG (no panic).
            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(timeout_s=1e30)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

            sol, _ = prob.solve(threads=1)
            assert sol is not None
            with sol:
                with self.assertRaises(ValueError):
                    prob.verify(sol, threads=-2)
                with self.assertRaises(ValueError):
                    sol.region_law(-1)

                with sol.evaluator() as ev:
                    with self.assertRaises(ValueError):
                        ev.eval_batch(np.zeros((2, 2), dtype=np.float64), threads=-1)

                    # List of 1D NumPy arrays handled cleanly by _infer_shape.
                    list_of_arrs = [np.array([0.1, -0.2]), np.array([-0.3, 0.4])]
                    res_list = ev.eval_batch(list_of_arrs, threads=1)
                    self.assertEqual(res_list.z.shape, (2, 3))
                    self.assertTrue(np.all(res_list.status == int(EvalStatus.HIT_EXPLICIT)))

                    # Unaligned float64 input transparently copied; unaligned output rejected.
                    raw_in = np.zeros(32, dtype=np.uint8)
                    unaligned_th = np.ndarray((2,), dtype=np.float64, buffer=raw_in[1:17])
                    unaligned_th[:] = [0.1, -0.2]
                    self.assertFalse(unaligned_th.flags["ALIGNED"])
                    r_unaligned = ev.eval_single(unaligned_th)
                    np.testing.assert_allclose(r_unaligned.z, res_list.z[0], atol=1e-12)

                    raw_out = np.zeros(64, dtype=np.uint8)
                    unaligned_z = np.ndarray((2, 3), dtype=np.float64, buffer=raw_out[1:49])
                    self.assertFalse(unaligned_z.flags["ALIGNED"])
                    with self.assertRaises(ValueError):
                        ev.eval_batch(list_of_arrs, z_out=unaligned_z)

    def test_aux_getters_solve_status_stats_strict_enums_empty_batch_and_exports(self) -> None:
        # 1. Verify top-level CUDA exports & aux flags exist cleanly.
        for sym in (
            "CudaExplicitTable",
            "CudaParetoTable",
            "CudaPrecision",
            "CudaKernelPath",
            "CudaTiming",
            "SOL_HAS_PRIMAL_LAWS",
            "SOL_HAS_DUALS",
            "SOL_HAS_VALUE_FN",
            "SOL_HAS_OUTPUT_MAP",
        ):
            self.assertTrue(hasattr(empqp, sym), f"missing export empqp.{sym}")

        # 2. Aux getters (output_law, duals, value_fn) match exact primal/objective definitions.
        with _make_dense_problem(with_output_map=True) as prob:
            sol, stats = prob.solve(
                threads=2,
                verify=True,
                compute_duals=True,
                compute_value_fn=True,
            )
            assert sol is not None
            with sol:
                self.assertTrue(sol.has_primal_laws)
                self.assertTrue(sol.has_duals)
                self.assertTrue(sol.has_value_fn)
                self.assertTrue(sol.has_output_map)

                saw_duals = False
                for r in range(sol.num_regions):
                    fz, gz = sol.region_law(r)
                    fy, gy = sol.region_output_law(r)
                    # Output map is y = [1, 0, 0] z + 0.25.
                    np.testing.assert_allclose(fy[0], fz[0], atol=1e-12)
                    np.testing.assert_allclose(gy[0], gz[0] + 0.25, atol=1e-12)

                    q_mat, c_vec, d_val = sol.region_value_fn(r)
                    self.assertEqual(q_mat.shape, (2, 2))
                    self.assertEqual(c_vec.shape, (2,))
                    self.assertTrue(math.isfinite(d_val))
                    np.testing.assert_allclose(q_mat, q_mat.T, atol=1e-12)

                    d_idx, d_f, d_g = sol.region_duals(r)
                    self.assertEqual(d_idx.ndim, 1)
                    self.assertEqual(d_f.shape, (len(d_idx), 2))
                    self.assertEqual(d_g.shape, (len(d_idx),))
                    if len(d_idx) > 0:
                        saw_duals = True
                self.assertTrue(saw_duals)

                # 3. Strict Evaluator enum / bool validation (rejects bool & out-of-range ints).
                with self.assertRaises(TypeError):
                    Evaluator(sol, fallback=True)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Evaluator(sol, precision=False)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    Evaluator(sol, fallback=1 << 32)
                with self.assertRaises(ValueError):
                    Evaluator(sol, precision=99)

                # 4. Empty list `eval_batch([])` works both with and without NumPy.
                with Evaluator(sol) as ev:
                    empty_list = ev.eval_batch([], return_jacobian=True)
                    self.assertEqual(empty_list.z.shape, (0, 3))
                    self.assertEqual(empty_list.fz_jacobian.shape, (0, 3, 2))

                    orig_np = empqp._ffi.np
                    try:
                        empqp._ffi.np = None
                        empty_no_np = ev.eval_batch([], return_jacobian=True)
                        self.assertEqual(empty_no_np.z, [])
                        self.assertEqual(empty_no_np.region_ids, [])
                        self.assertEqual(empty_no_np.status, [])
                        self.assertEqual(empty_no_np.fz_jacobian, [])
                    finally:
                        empqp._ffi.np = orig_np

            # 5. Structured SolveStats preserved on non-Solved termination (max_regions=1).
            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(max_regions=1, raise_on_status=True)
            self.assertEqual(ctx.exception.code, ErrorCode.SOLVE_FAILED)
            self.assertIsNotNone(ctx.exception.stats)
            assert ctx.exception.stats is not None
            self.assertEqual(ctx.exception.stats.solve_status, SolveStatus.REGION_LIMIT)

            sol_none, lim_stats = prob.solve(max_regions=1, raise_on_status=False)
            self.assertIsNone(sol_none)
            self.assertEqual(lim_stats.solve_status, SolveStatus.REGION_LIMIT)

            # 6. Unknown keyword arguments are rejected with TypeError.
            with self.assertRaises(TypeError):
                prob.solve(unknown_option=True)  # type: ignore[call-arg]

    def test_numpy_memory_layouts_readonly_overlap_dtypes_and_lifecycle_stress(self) -> None:
        import gc
        import threading

        with _make_dense_problem(with_output_map=False) as prob:
            sol, _ = prob.solve(threads=2, verify=True)
            assert sol is not None
            with sol:
                with sol.evaluator(
                    problem=prob,
                    fallback=FallbackPolicy.ONLINE,
                    precision=EvalPrecision.ADAPTIVE_EFT_106,
                ) as ev, prob.online_solver() as online:
                    n, p = ev.n, ev.p  # (3, 2)
                    base_th = np.array(
                        [[0.1 * i - 0.7, -0.08 * i + 0.6] for i in range(16)],
                        dtype=np.float64,
                    )
                    ref = ev.eval_batch(base_th, threads=2, return_jacobian=True)

                    # 1. Read-only NumPy arrays rejected cleanly for all output buffers (never segfault/mutate).
                    ro_z = np.zeros((16, n), dtype=np.float64)
                    ro_z.flags.writeable = False
                    with self.assertRaises(ValueError):
                        ev.eval_batch(base_th, z_out=ro_z)
                    np.testing.assert_array_equal(ro_z, np.zeros((16, n)))

                    ro_reg = np.zeros((16,), dtype=np.uint32)
                    ro_reg.flags.writeable = False
                    with self.assertRaises(ValueError):
                        ev.eval_batch(base_th, region_ids_out=ro_reg)

                    ro_st = np.zeros((16,), dtype=np.int32)
                    ro_st.flags.writeable = False
                    with self.assertRaises(ValueError):
                        ev.eval_batch(base_th, status_out=ro_st)

                    ro_fz = np.zeros((16, n, p), dtype=np.float64)
                    ro_fz.flags.writeable = False
                    with self.assertRaises(ValueError):
                        ev.eval_batch(base_th, fz_out=ro_fz)

                    # Read-only input array is allowed and produces identical output.
                    ro_in = base_th.copy()
                    ro_in.flags.writeable = False
                    res_ro_in = ev.eval_batch(ro_in, threads=1)
                    np.testing.assert_allclose(res_ro_in.z, ref.z, atol=1e-12)

                    # 2. Overlapping input/output slices:
                    #    (a) Column-slice overlap when n != p (theta is non-contiguous -> safely copied).
                    buf_col = np.zeros((16, max(p, n)), dtype=np.float64)
                    buf_col[:, :p] = base_th
                    z_col = buf_col[:, :n]
                    th_col = buf_col[:, :p]
                    res_col = ev.eval_batch(th_col, z_out=z_col)
                    np.testing.assert_allclose(res_col.z, ref.z, atol=1e-12)

                    #    (b) C-contiguous flat overlapping views (`z_out` overlaps `fz_out` or `thetas`).
                    flat_buf = np.zeros((16 * n * p,), dtype=np.float64)
                    z_alias = flat_buf[: 16 * n].reshape((16, n))
                    fz_alias = flat_buf.reshape((16, n, p))
                    with self.assertRaises(EmpqpError) as ctx_ov:
                        ev.eval_batch(base_th, z_out=z_alias, fz_out=fz_alias)
                    self.assertEqual(ctx_ov.exception.code, ErrorCode.INVALID_ARG)

                    th_alias = flat_buf[: 16 * p].reshape((16, p))
                    th_alias[:] = base_th
                    with self.assertRaises(EmpqpError) as ctx_ov2:
                        ev.eval_batch(th_alias, z_out=z_alias)
                    self.assertEqual(ctx_ov2.exception.code, ErrorCode.INVALID_ARG)

                    # 3. Fortran-order, strided slice, float32, and int64 input dtypes.
                    f_order = np.asfortranarray(base_th)
                    self.assertTrue(f_order.flags["F_CONTIGUOUS"])
                    self.assertFalse(f_order.flags["C_CONTIGUOUS"])
                    res_f = ev.eval_batch(f_order, threads=2, return_jacobian=True)
                    np.testing.assert_allclose(res_f.z, ref.z, atol=1e-12)
                    np.testing.assert_array_equal(res_f.fz_jacobian, ref.fz_jacobian)

                    strided = base_th[::2]
                    res_s = ev.eval_batch(strided, threads=1, return_jacobian=True)
                    np.testing.assert_allclose(res_s.z, ref.z[::2], atol=1e-12)

                    th_f32 = base_th.astype(np.float32)
                    res_f32 = ev.eval_batch(th_f32, threads=1)
                    np.testing.assert_allclose(res_f32.z, ref.z, atol=1e-5)

                    th_i64 = np.array([[0, 0], [1, -1], [-1, 1]], dtype=np.int64)
                    res_i64 = ev.eval_batch(th_i64, threads=1)
                    res_i64_ref = ev.eval_batch(th_i64.astype(np.float64), threads=1)
                    np.testing.assert_allclose(res_i64.z, res_i64_ref.z, atol=1e-12)

                    # Wrong output buffer dtypes rejected cleanly.
                    with self.assertRaises(ValueError):
                        ev.eval_batch(base_th, z_out=np.empty((16, n), dtype=np.float32))
                    with self.assertRaises(ValueError):
                        ev.eval_batch(base_th, z_out=np.empty((16, n), dtype=np.int64))

                    # 4. 0-batch (0, p) with various dtypes & threads, plus NaN/Inf checks.
                    for dt in (np.float64, np.float32, np.int64):
                        empty_res = ev.eval_batch(
                            np.empty((0, p), dtype=dt),
                            threads=0,
                            return_jacobian=True,
                        )
                        self.assertEqual(empty_res.z.shape, (0, n))
                        self.assertEqual(empty_res.fz_jacobian.shape, (0, n, p))

                    for bad_val in (float("nan"), float("inf"), float("-inf")):
                        with self.assertRaises(EmpqpError) as ctx_s:
                            ev.eval_single(np.array([bad_val, 0.0], dtype=np.float64))
                        self.assertEqual(ctx_s.exception.code, ErrorCode.INVALID_ARG)
                        with self.assertRaises(EmpqpError) as ctx_o:
                            online.solve(np.array([bad_val, 0.0], dtype=np.float64))
                        self.assertEqual(ctx_o.exception.code, ErrorCode.INVALID_ARG)

                # 5. Exception exit from context manager, repeated close(), __del__ GC, and concurrent close().
                ev_exc = sol.evaluator()
                with self.assertRaises(RuntimeError):
                    with ev_exc:
                        _ = ev_exc.eval_single([0.0, 0.0])
                        raise RuntimeError("intentional context exit")
                self.assertTrue(ev_exc.closed)
                ev_exc.close()
                ev_exc.close()

                # Repeated __del__ + gc.collect() reclamation without double-free.
                for _ in range(8):
                    tmp_ev = sol.evaluator()
                    _ = tmp_ev.eval_single([0.0, 0.0])
                    tmp_ev.close()
                    del tmp_ev
                gc.collect()

                # Concurrent eval_batch threads racing with close(): zero segfault / double-free.
                ev_race = sol.evaluator()
                race_errors: list[BaseException] = []

                def race_worker() -> None:
                    try:
                        for _ in range(24):
                            ev_race.eval_batch(base_th, threads=1)
                    except EmpqpError as exc:
                        if exc.code != ErrorCode.NULL:
                            race_errors.append(exc)
                    except BaseException as exc:  # pragma: no cover
                        race_errors.append(exc)

                workers = [threading.Thread(target=race_worker) for _ in range(4)]
                for w in workers:
                    w.start()
                ev_race.close()
                ev_race.close()
                for w in workers:
                    w.join()
                self.assertEqual(race_errors, [])

                # Concurrent Solution getters (`region_law`, `dims`, `aux_flags`, `region_duals`,
                # `region_value_fn`, `region_output_law`) racing with `Solution.close()`:
                # verifies handle borrow refcounting prevents use-after-free and segfaults.
                prob.set_output_map(
                    np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
                    np.array([0.0], dtype=np.float64),
                )
                counts_lock = threading.Lock()
                total_ok = 0
                total_null = 0
                for round_idx in range(12):
                    sol_race, _ = prob.solve(
                        threads=1, compute_duals=True, compute_value_fn=True
                    )
                    assert sol_race is not None
                    expected_dims = sol_race.dims
                    self.assertEqual(expected_dims[:4], (3, 8, 2, 1))
                    n_reg_race = sol_race.num_regions
                    self.assertGreater(n_reg_race, 0)
                    sol_errors: list[BaseException] = []
                    start_barrier = threading.Barrier(5)
                    entered = threading.Event()

                    def sol_getter_worker(tid: int) -> None:
                        nonlocal total_ok, total_null
                        try:
                            start_barrier.wait()
                            for step in range(48):
                                reg_id = (tid + step) % n_reg_race
                                mode = (tid + step) % 6
                                if mode == 0:
                                    fz_r, gz_r = sol_race.region_law(reg_id)
                                    if fz_r.shape != (3, 2) or gz_r.shape != (3,):
                                        sol_errors.append(AssertionError("bad law shape"))
                                elif mode == 1:
                                    dims_r = sol_race.dims
                                    if dims_r != expected_dims:
                                        sol_errors.append(
                                            AssertionError(
                                                f"bad dims {dims_r} != {expected_dims}"
                                            )
                                        )
                                elif mode == 2:
                                    _ = sol_race.aux_flags
                                elif mode == 3:
                                    _ = sol_race.region_duals(reg_id)
                                elif mode == 4:
                                    _ = sol_race.region_value_fn(reg_id)
                                else:
                                    _ = sol_race.region_output_law(reg_id)
                                with counts_lock:
                                    total_ok += 1
                                entered.set()
                        except EmpqpError as exc:
                            if exc.code == ErrorCode.NULL:
                                with counts_lock:
                                    total_null += 1
                            else:
                                sol_errors.append(exc)
                        except BaseException as exc:  # pragma: no cover
                            sol_errors.append(exc)

                    sol_threads = [
                        threading.Thread(target=sol_getter_worker, args=(i,))
                        for i in range(4)
                    ]
                    for t in sol_threads:
                        t.start()
                    if round_idx == 11:
                        # Deterministic NULL-path round (avoids scheduling flakiness on
                        # slow/low-core ARM runners while rounds 0..10 stress live races).
                        sol_race.close()
                        start_barrier.wait()
                    else:
                        start_barrier.wait()
                        if round_idx % 2 == 0:
                            entered.wait(timeout=0.05)
                        sol_race.close()
                    sol_race.close()
                    for t in sol_threads:
                        t.join()
                    self.assertEqual(sol_errors, [])
                    self.assertTrue(sol_race.closed)
                    for closed_call in (
                        lambda: sol_race.dims,
                        lambda: sol_race.aux_flags,
                        lambda: sol_race.region_law(0),
                        lambda: sol_race.__enter__(),
                    ):
                        with self.assertRaises(EmpqpError) as ctx_closed:
                            closed_call()
                        self.assertEqual(ctx_closed.exception.code, ErrorCode.NULL)
                self.assertGreater(total_ok, 0)
                self.assertGreater(total_null, 0)

                # Deterministic active-borrow wait: `close()` must block while `_active_ops > 0`.
                sol_det, _ = prob.solve(threads=1)
                assert sol_det is not None
                close_started = threading.Event()
                close_finished = threading.Event()

                def _blocking_closer() -> None:
                    close_started.set()
                    sol_det.close()
                    close_finished.set()

                with sol_det._borrow_ptr():
                    closer = threading.Thread(target=_blocking_closer)
                    closer.start()
                    self.assertTrue(close_started.wait(timeout=2.0))
                    self.assertFalse(close_finished.wait(timeout=0.05))
                    self.assertIsNotNone(sol_det._ptr)
                closer.join(timeout=2.0)
                self.assertTrue(close_finished.is_set())
                self.assertTrue(sol_det.closed)
                self.assertIsNone(sol_det._ptr)

    def test_solution_generate_c99_modes_errors_concurrency_and_gcc_parity(self) -> None:
        import shutil
        import subprocess
        import threading

        with _make_dense_problem(with_output_map=False) as prob:
            sol, stats = prob.solve(verify=True)
            assert sol is not None and stats.verify_passed
            with sol:
                # 1) All 4 (index x scalar) modes + u_indices projection + disk write
                with tempfile.TemporaryDirectory(prefix="empqp_py_c99_") as tmp:
                    tmp_dir = Path(tmp)
                    for idx_mode in ("tondel", "bvh"):
                        for sc in ("f64", "f32"):
                            pfx = f"py_{idx_mode}_{sc}"
                            gen_full = sol.generate_c99(prefix=pfx, index=idx_mode, scalar=sc)
                            self.assertIsInstance(gen_full, empqp.GeneratedC99)
                            self.assertIsInstance(gen_full.wcet, empqp.CodegenReport)
                            self.assertEqual(gen_full.prefix, pfx)
                            self.assertEqual(gen_full.wcet.n_regions, sol.num_regions)
                            self.assertEqual(gen_full.wcet.n_out, sol.n)
                            self.assertGreater(gen_full.wcet.flash_bytes_total, 0)
                            self.assertGreater(gen_full.wcet.worst_case_flops, 0)
                            self.assertIn(f"{pfx}_eval(", gen_full.header)
                            self.assertIn(f'#include "{pfx}.h"', gen_full.source)

                            sub_dir = tmp_dir / pfx
                            gen_u0 = sol.generate_c99(
                                prefix=f"{pfx}_u0",
                                index=idx_mode,
                                scalar=sc,
                                u_indices=[0],
                                out_dir=sub_dir,
                            )
                            self.assertEqual(gen_u0.wcet.n_out, 1)
                            self.assertLess(
                                gen_u0.wcet.flash_bytes_laws, gen_full.wcet.flash_bytes_laws
                            )
                            self.assertEqual(
                                (sub_dir / f"{pfx}_u0.h").read_text(encoding="utf-8"),
                                gen_u0.header,
                            )
                            self.assertEqual(
                                (sub_dir / f"{pfx}_u0.c").read_text(encoding="utf-8"),
                                gen_u0.source,
                            )

                    # 2) Input validation & error paths (incl. c_size_t wrap, np.integer/ndarray, NaN/Inf, write prefix)
                    with self.assertRaises(ValueError):
                        sol.generate_c99(prefix="")
                    with self.assertRaises(ValueError):
                        sol.generate_c99(index="invalid_mode")
                    with self.assertRaises(ValueError):
                        sol.generate_c99(scalar="f16")
                    with self.assertRaises(ValueError):
                        sol.generate_c99(u_indices=[])
                    with self.assertRaises(ValueError):
                        sol.generate_c99(u_indices=[2**64])
                    with self.assertRaises(ValueError):
                        sol.generate_c99(u_indices=[True])
                    with self.assertRaises(ValueError):
                        sol.generate_c99(u_indices=[-1])
                    with self.assertRaises(ValueError):
                        sol.generate_c99(u_indices=[1.5])  # type: ignore[list-item]
                    with self.assertRaises(ValueError):
                        sol.generate_c99(tol_override=-0.5)
                    with self.assertRaises(ValueError):
                        sol.generate_c99(tol_override=float("nan"))
                    with self.assertRaises(ValueError):
                        sol.generate_c99(tol_override=float("inf"))
                    with self.assertRaises(ValueError):
                        sol.generate_c99(ohdd_eps_frag=float("nan"))
                    with self.assertRaises(ValueError):
                        sol.generate_c99(ohdd_eps_frag=float("inf"))
                    with self.assertRaises(ValueError):
                        sol.generate_c99(ohdd_eps_frag=-1e-4)
                    with self.assertRaises(TypeError):
                        sol.generate_c99(emit_static_asserts=1)  # type: ignore[arg-type]
                    with self.assertRaises(EmpqpError):
                        sol.generate_c99(prefix="0bad_ident")
                    with self.assertRaises(EmpqpError):
                        sol.generate_c99(u_indices=[sol.n + 5])

                    # NumPy ndarray & np.integer u_indices must be accepted cleanly
                    gen_np_arr = sol.generate_c99(
                        prefix="np_u0_arr", u_indices=np.array([0], dtype=np.int64)
                    )
                    self.assertEqual(gen_np_arr.wcet.n_out, 1)
                    gen_np_scalar = sol.generate_c99(
                        prefix="np_u0_sc", u_indices=[np.int64(0)]
                    )
                    self.assertEqual(gen_np_scalar.wcet.n_out, 1)

                    # GeneratedC99.write() rejects hand-crafted unsafe prefix
                    bad_gen = empqp.GeneratedC99(
                        prefix="../escape", header="", source="", wcet=gen_np_arr.wcet
                    )
                    with self.assertRaises(ValueError):
                        bad_gen.write(tmp_dir)

                    # 3) Concurrent generate_c99 calls on a shared Solution handle
                    errs: list[Exception] = []

                    def _worker(tid: int) -> None:
                        try:
                            g = sol.generate_c99(
                                prefix=f"thr_ctrl_{tid}",
                                index="tondel" if tid % 2 == 0 else "bvh",
                                scalar="f64" if tid % 2 == 0 else "f32",
                            )
                            assert g.wcet.n_regions == sol.num_regions
                        except Exception as exc:
                            errs.append(exc)

                    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                    self.assertEqual(errs, [])

                    # 4) Live strict C99 gcc compile + numerical parity vs Evaluator (when gcc present)
                    gcc = shutil.which("gcc")
                    if gcc is not None and not sys.platform.startswith("win"):
                        with sol.evaluator() as ev:
                            rng = np.random.default_rng(202612)
                            pts_f64 = rng.uniform(-1.0, 1.0, size=(200, sol.p))
                            pts_f32 = pts_f64.astype(np.float32).astype(np.float64)
                            ev_f64 = ev.eval_batch(pts_f64)
                            ev_f32 = ev.eval_batch(pts_f32)

                            for idx_mode in ("tondel", "bvh"):
                                for sc, ctype, pts_q, ev_res, tol_err in (
                                    ("f64", ctypes.c_double, pts_f64, ev_f64, 1e-12),
                                    ("f32", ctypes.c_float, pts_f32, ev_f32, 1e-5),
                                ):
                                    pfx = f"cc_{idx_mode}_{sc}"
                                    cdir = tmp_dir / f"build_{pfx}"
                                    sol.generate_c99(
                                        prefix=pfx, index=idx_mode, scalar=sc, out_dir=cdir
                                    )
                                    so_path = cdir / f"{pfx}.so"
                                    flags = [
                                        gcc,
                                        "-std=c99",
                                        "-Wall",
                                        "-Wextra",
                                        "-Werror",
                                        "-Wpedantic",
                                        "-Wconversion",
                                        "-Wshadow",
                                        "-Wstrict-prototypes",
                                        "-O3",
                                        "-shared",
                                        "-fPIC",
                                    ]
                                    if sc == "f32":
                                        flags.append("-Wdouble-promotion")
                                    flags.extend([str(cdir / f"{pfx}.c"), "-o", str(so_path)])
                                    proc = subprocess.run(flags, capture_output=True, text=True)
                                    self.assertEqual(
                                        proc.returncode,
                                        0,
                                        f"gcc failed ({pfx}):\n{proc.stderr}",
                                    )
                                    clib = ctypes.CDLL(str(so_path))
                                    fn = getattr(clib, f"{pfx}_eval")
                                    fn.argtypes = [
                                        ctypes.POINTER(ctype),
                                        ctypes.POINTER(ctype),
                                        ctypes.POINTER(ctypes.c_uint32),
                                    ]
                                    fn.restype = ctypes.c_int32
                                    max_err = 0.0
                                    checked = 0
                                    for q in range(len(pts_q)):
                                        if int(ev_res.status[q]) != int(EvalStatus.HIT_EXPLICIT):
                                            continue
                                        th_c = (ctype * sol.p)(*[float(v) for v in pts_q[q]])
                                        z_c = (ctype * sol.n)()
                                        rid_c = ctypes.c_uint32()
                                        st_c = int(fn(th_c, z_c, ctypes.byref(rid_c)))
                                        self.assertIn(st_c, (0, 1))
                                        for i in range(sol.n):
                                            max_err = max(
                                                max_err,
                                                abs(float(z_c[i]) - float(ev_res.z[q, i])),
                                            )
                                        checked += 1
                                    self.assertGreater(checked, 100)
                                    self.assertLess(
                                        max_err,
                                        tol_err,
                                        f"{pfx}: max_err={max_err:.3e} >= {tol_err}",
                                    )

            # 5) Closed handle protection
            with self.assertRaises(EmpqpError):
                sol.generate_c99()


class TestBuildWheelPlatTag(unittest.TestCase):
    def test_normalize_and_darwin_universal2_plat_tag(self) -> None:
        import importlib.util
        from unittest import mock

        script_path = _PKG_ROOT / "scripts" / "build_wheel.py"
        spec = importlib.util.spec_from_file_location("empqp_build_wheel_test", script_path)
        assert spec is not None and spec.loader is not None
        bw = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bw
        try:
            spec.loader.exec_module(bw)
        finally:
            sys.modules.pop(spec.name, None)

        # Case-insensitive normalization and rejection of `any`.
        self.assertEqual(bw.normalize_plat_tag("Linux-x86_64"), "linux_x86_64")
        self.assertEqual(bw.normalize_plat_tag("WIN-AMD64"), "win_amd64")
        self.assertEqual(bw.normalize_plat_tag("  MacOSX-11.0-Arm64  "), "macosx_11_0_arm64")
        for bad in ("", "   ", "any", "ANY", "Any", "--ANY--"):
            with self.assertRaises(ValueError):
                bw.normalize_plat_tag(bad)

        # macOS universal2 collapses to single host architecture matching PEP 425 mac_platforms.
        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-10.9-universal2"), \
             mock.patch.object(bw.platform, "machine", return_value="arm64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_11_0_arm64")

        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-12.3-universal2"), \
             mock.patch.object(bw.platform, "machine", return_value="arm64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_12_0_arm64")

        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-10.9-universal2"), \
             mock.patch.object(bw.platform, "machine", return_value="x86_64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_10_9_x86_64")

        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-11.0-universal2"), \
             mock.patch.object(bw.platform, "machine", return_value="x86_64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_11_0_x86_64")

        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-13.2-universal2"), \
             mock.patch.object(bw.platform, "machine", return_value="x86_64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_13_0_x86_64")

        # Single-architecture macOS 11+ tags also normalize minor to 0 per PEP 425 mac_platforms.
        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-14.5-arm64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_14_0_arm64")

        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-12.3-x86_64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_12_0_x86_64")

        with mock.patch.object(bw.sys, "platform", "darwin"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="macosx-10.15-x86_64"):
            self.assertEqual(bw.default_plat_tag(), "macosx_10_15_x86_64")

        with mock.patch.object(bw.sys, "platform", "linux"), \
             mock.patch.object(bw.sysconfig, "get_platform", return_value="linux-x86_64"):
            self.assertEqual(bw.default_plat_tag(), "linux_x86_64")

    def test_cuda_find_library_discovers_bundled_libs_dir(self) -> None:
        import os
        import tempfile
        from unittest import mock
        from empqp import cuda as empqp_cuda

        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "empqp"
            libs_dir = pkg_dir / "_libs"
            libs_dir.mkdir(parents=True)
            fake_cuda_py = pkg_dir / "cuda.py"
            fake_cuda_py.write_text("", encoding="utf-8")
            lib_name = empqp_cuda._platform_lib_names()[0]
            bundled = libs_dir / lib_name
            bundled.write_bytes(b"stub")

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("EMPQP_CUDA_LIB", "EMPQP_LIB_PATH", "EMPQP_LIB_DIR")
            }
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(empqp_cuda, "__file__", str(fake_cuda_py)):
                found = empqp_cuda._find_library()
                self.assertEqual(Path(found).resolve(), bundled.resolve())

    def test_missing_library_raises_actionable_oserror(self) -> None:
        import os
        from unittest import mock

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("EMPQP_LIB_PATH", "EMPQP_FFI_LIB", "EMPQP_LIB_DIR")
        }
        orig_lib = empqp._ffi._LIB
        try:
            empqp._ffi._LIB = None
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(empqp._ffi, "_candidate_library_paths", return_value=[]), \
                 mock.patch.object(empqp._ffi.ctypes.util, "find_library", return_value=None), \
                 mock.patch.object(empqp._ffi.ctypes, "CDLL", side_effect=OSError("not found")):
                with self.assertRaises(OSError) as ctx:
                    empqp._ffi.load_library()
                msg = str(ctx.exception)
                self.assertIn("wheel", msg.lower())
                self.assertIn("EMPQP_LIB_PATH", msg)
                self.assertIn("cargo build --release -p empqp-ffi", msg)
        finally:
            empqp._ffi._LIB = orig_lib

    def test_build_wheel_elf_manylinux_audit_helpers(self) -> None:
        import importlib.util

        script_path = _PKG_ROOT / "scripts" / "build_wheel.py"
        spec = importlib.util.spec_from_file_location("empqp_build_wheel_elf_test", script_path)
        assert spec is not None and spec.loader is not None
        bw = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bw
        try:
            spec.loader.exec_module(bw)
        finally:
            sys.modules.pop(spec.name, None)

        self.assertEqual(
            bw.parse_readelf_header_arch("  Machine:                           Advanced Micro Devices X86-64\n"),
            "x86_64",
        )
        self.assertEqual(
            bw.parse_readelf_header_arch("  Machine:                           AArch64\n"),
            "aarch64",
        )

        dyn_clean = (
            " 0x0000000000000001 (NEEDED)             Shared library: [libgcc_s.so.1]\n"
            " 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]\n"
            " 0x0000000000000001 (NEEDED)             Shared library: [ld-linux-x86-64.so.2]\n"
        )
        needed, rpaths = bw.parse_readelf_dynamic(dyn_clean)
        self.assertEqual(needed, ["libgcc_s.so.1", "libc.so.6", "ld-linux-x86-64.so.2"])
        self.assertEqual(rpaths, [])

        ver_sample = (
            "Version symbols section '.gnu.version' contains 10 entries:\n"
            "  000:   0 (*local*)       2 (GLIBC_2.99)\n"
            "Version needs section '.gnu.version_r' contains 2 entries:\n"
            "  000000: Version: 1  File: libc.so.6  Cnt: 3\n"
            "  0x0010:   Name: GLIBC_2.2.5  Flags: none  Version: 4\n"
            "  0x0020:   Name: GLIBC_2.17  Flags: none  Version: 5\n"
            "  0x0030:   Name: GLIBC_2.28  Flags: none  Version: 6\n"
        )
        glibc_vers, has_priv, glibcxx_vers = bw.parse_readelf_version_info(ver_sample)
        self.assertEqual(glibc_vers, [(2, 2, 5), (2, 17), (2, 28)])
        self.assertFalse(has_priv)
        self.assertEqual(glibcxx_vers, [])

        rep_ok = bw.ElfAuditReport(
            path=Path("libempqp_ffi.so"),
            machine_arch="x86_64",
            needed=tuple(needed),
            rpaths=(),
            glibc_versions=tuple(glibc_vers),
            has_glibc_private=False,
            glibcxx_versions=(),
        )
        inferred, max_g = bw.validate_elf_reports(
            [rep_ok], plat_tag="manylinux_2_28_x86_64", strict_manylinux=True
        )
        self.assertEqual(inferred, "manylinux_2_28_x86_64")
        self.assertEqual(max_g, (2, 28))

        # Linux aarch64 (Raspberry Pi / Jetson / ARM server) manylinux_2_28_aarch64 validation.
        rep_arm = bw.ElfAuditReport(
            path=Path("libempqp_ffi.so"),
            machine_arch="aarch64",
            needed=("libgcc_s.so.1", "libm.so.6", "libc.so.6", "ld-linux-aarch64.so.1"),
            rpaths=(),
            glibc_versions=((2, 17), (2, 28)),
            has_glibc_private=False,
            glibcxx_versions=(),
        )
        inferred_arm, max_g_arm = bw.validate_elf_reports(
            [rep_arm], plat_tag="manylinux_2_28_aarch64", strict_manylinux=True
        )
        self.assertEqual(inferred_arm, "manylinux_2_28_aarch64")
        self.assertEqual(max_g_arm, (2, 28))
        # Cross-arch tag mismatch (aarch64 binary tagged as x86_64) must fail.
        with self.assertRaises(RuntimeError):
            bw.validate_elf_reports(
                [rep_arm], plat_tag="manylinux_2_28_x86_64", strict_manylinux=True
            )

        # Requesting an older manylinux floor than actual GLIBC must fail.
        with self.assertRaises(RuntimeError):
            bw.validate_elf_reports([rep_ok], plat_tag="manylinux_2_17_x86_64", strict_manylinux=True)

        # RPATH / RUNPATH must always be rejected.
        rep_rpath = bw.ElfAuditReport(
            path=Path("libempqp_cuda.so"),
            machine_arch="x86_64",
            needed=("libc.so.6",),
            rpaths=("/usr/local/cuda/lib64",),
            glibc_versions=((2, 17),),
            has_glibc_private=False,
            glibcxx_versions=(),
        )
        with self.assertRaises(RuntimeError):
            bw.validate_elf_reports([rep_rpath], plat_tag="linux_x86_64", strict_manylinux=False)

        # Dynamic libcudart.so dependency must always be rejected.
        rep_cudart = bw.ElfAuditReport(
            path=Path("libempqp_cuda.so"),
            machine_arch="x86_64",
            needed=("libcudart.so.12", "libc.so.6"),
            rpaths=(),
            glibc_versions=((2, 17),),
            has_glibc_private=False,
            glibcxx_versions=(),
        )
        with self.assertRaises(RuntimeError):
            bw.validate_elf_reports([rep_cudart], plat_tag="linux_x86_64", strict_manylinux=False)

    def test_batch_edge_layouts_and_concurrent_tls_single_queries(self) -> None:
        import threading

        rng = np.random.default_rng(20261226)
        with _make_dense_problem(with_output_map=False) as prob:
            sol, stats = prob.solve(threads=2, verify=True)
            assert sol is not None and stats.verify_passed
            with sol, sol.evaluator(problem=prob, fallback=FallbackPolicy.ONLINE) as ev, prob.online_solver() as os_h:
                pts = rng.uniform(-1.3, 1.3, size=(600, 2))
                pts = pts[np.abs(pts[:, 0] + pts[:, 1]) <= 1.9][:256]
                ref = ev.eval_batch(pts, threads=2, return_jacobian=True)

                # Fortran-order, float32, read-only, Python list, and empty (0, p) inputs.
                pts_f = np.asfortranarray(pts)
                pts_ro = pts.copy()
                pts_ro.setflags(write=False)
                pts_f32 = pts.astype(np.float32)
                for arr, tol in ((pts_f, 0.0), (pts_ro, 0.0), (pts.tolist(), 0.0), (pts_f32, 1e-5)):
                    res = ev.eval_batch(arr, threads=0, return_jacobian=True)
                    np.testing.assert_allclose(res.z, ref.z, atol=tol, rtol=0.0)
                    if tol == 0.0:
                        np.testing.assert_array_equal(res.region_ids, ref.region_ids)
                        np.testing.assert_array_equal(res.fz_jacobian, ref.fz_jacobian)

                empty_res = ev.eval_batch(np.empty((0, 2), dtype=np.float64), threads=0, return_jacobian=True)
                self.assertEqual(empty_res.z.shape, (0, 3))
                self.assertEqual(empty_res.fz_jacobian.shape, (0, 3, 2))

                # 8 concurrent threads exercising per-thread scalar scratch on shared handles.
                errors: list[BaseException] = []

                def worker(tid: int) -> None:
                    try:
                        for q in range(tid, len(pts), 8):
                            r = ev.eval_single(pts[q])
                            self.assertEqual(r.status, EvalStatus.HIT_EXPLICIT)
                            self.assertEqual(r.region_id, int(ref.region_ids[q]))
                            np.testing.assert_allclose(r.z, ref.z[q], atol=1e-12, rtol=0.0)
                            if q < 64:
                                on = os_h.solve(pts[q])
                                self.assertEqual(on.status, OnlineStatus.OPTIMAL)
                                np.testing.assert_allclose(on.z, ref.z[q], atol=1e-10, rtol=0.0)
                    except BaseException as exc:  # pragma: no cover
                        errors.append(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=15.0)
                self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
