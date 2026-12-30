"""Release-grade robustness, malformed-input, boundary, and concurrency tests for `empqp`."""

from __future__ import annotations

import gc
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402

import empqp  # noqa: E402
from empqp import (  # noqa: E402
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
    Solution,
    SolveStatus,
)


def _make_valid_problem(*, with_output_map: bool = True) -> Problem:
    """Small 2-var, 2-param strictly convex mpQP for robustness and lifecycle testing."""
    return Problem.from_dense(
        H=np.array([[2.0, 0.3], [0.3, 1.8]], dtype=np.float64),
        c=np.array([0.1, -0.1], dtype=np.float64),
        F=np.array([[-1.5, 0.2], [-0.2, -1.4]], dtype=np.float64),
        A=np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]],
            dtype=np.float64,
        ),
        b=np.array([0.5, 0.5, 0.4, 0.4, 0.65], dtype=np.float64),
        S=np.array(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.1, 0.0]],
            dtype=np.float64,
        ),
        lb_th=np.array([-1.0, -1.0], dtype=np.float64),
        ub_th=np.array([1.0, 1.0], dtype=np.float64),
        u_map_C=np.array([[1.0, 0.0]], dtype=np.float64) if with_output_map else None,
        u_map_d=np.array([0.5], dtype=np.float64) if with_output_map else None,
    )


def _build_mpqpbin_header(
    *,
    magic: bytes = b"MPQPBIN\x00",
    version: int = 1,
    flags: int = 1,
    n: int = 1,
    m: int = 1,
    p: int = 1,
    k_th: int = 0,
    n_eq: int = 0,
    meta_len: int = 0,
    crc32: int = 0,
    header_size: int = 64,
    payload_bytes: int = 0,
) -> bytes:
    """Construct a 64-byte `.mpqpbin` v1 header for malformed/truncated parser testing."""
    return struct.pack(
        "<8sIIIIIIIIIIQQ",
        magic,
        version,
        flags,
        n,
        m,
        p,
        k_th,
        n_eq,
        meta_len,
        crc32,
        header_size,
        payload_bytes,
        0,
    )


class TestCorruptedFiles(unittest.TestCase):
    def test_malformed_and_truncated_mpqpbin_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Directory path and nonexistent path must return ErrorCode.IO.
            for bad_path in (root, root / "does_not_exist.mpqpbin"):
                with self.assertRaises(EmpqpError) as ctx:
                    Problem.load(bad_path)
                self.assertEqual(ctx.exception.code, ErrorCode.IO)

            cases: dict[str, bytes] = {
                "empty.mpqpbin": b"",
                "tiny.mpqpbin": b"MPQP",
                "bad_magic.mpqpbin": b"NOTMPQP!" + b"\x00" * 128,
                "bad_version.mpqpbin": _build_mpqpbin_header(version=99, payload_bytes=64) + b"\x00" * 64,
                "missing_row_major_flag.mpqpbin": _build_mpqpbin_header(flags=0, payload_bytes=64)
                + b"\x00" * 64,
                "bad_header_size.mpqpbin": _build_mpqpbin_header(header_size=32, payload_bytes=0),
                "truncated_payload.mpqpbin": _build_mpqpbin_header(
                    n=2, m=4, p=2, payload_bytes=512
                )
                + b"\x00" * 32,
                "bad_crc.mpqpbin": _build_mpqpbin_header(
                    n=1, m=1, p=1, crc32=0xDEADBEEF, payload_bytes=64
                )
                + b"\x00" * 64,
                "huge_payload_overflow.mpqpbin": _build_mpqpbin_header(
                    n=1, m=1, p=1, payload_bytes=(1 << 63) - 1
                ),
                "random_garbage.mpqpbin": bytes(range(256)),
            }

            for name, content in cases.items():
                fp = root / name
                fp.write_bytes(content)
                with self.subTest(case=name):
                    with self.assertRaises(EmpqpError) as ctx:
                        Problem.load(fp)
                    self.assertIn(ctx.exception.code, (ErrorCode.IO, ErrorCode.INVALID_ARG))

    def test_malformed_truncated_and_bitflipped_empqpsol_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid_path = root / "valid.empqpsol"

            with _make_valid_problem(with_output_map=True) as prob:
                sol, _ = prob.solve(threads=2, verify=True, compute_duals=True, compute_value_fn=True)
                assert sol is not None
                with sol:
                    sol.save(valid_path)

            raw = valid_path.read_bytes()
            self.assertGreater(len(raw), 128)

            # Directory path and nonexistent path must return ErrorCode.IO.
            for bad_path in (root, root / "missing.empqpsol"):
                with self.assertRaises(EmpqpError) as ctx:
                    Solution.load(bad_path)
                self.assertEqual(ctx.exception.code, ErrorCode.IO)

            # Empty, bad magic, and multiple truncation boundaries.
            corrupt_cases: dict[str, bytes] = {
                "empty": b"",
                "short_4b": raw[:4],
                "mid_header_40b": raw[:40],
                "header_only_80b": raw[:80],
                "half_payload": raw[: len(raw) // 2],
                "minus_1_byte": raw[:-1],
                "bad_magic": b"BADMAGIC" + raw[8:],
                "bad_version": raw[:8] + struct.pack("<I", 99) + raw[12:],
                "trailing_garbage": raw + b"\x00\x01\x02\x03",
            }

            # Single-bit flips across header, CRC field, and payload (must be caught by CRC32).
            for label, offset in (
                ("flip_header", 20),
                ("flip_crc32", 68),
                ("flip_payload_start", 84),
                ("flip_payload_mid", len(raw) // 2),
                ("flip_payload_end", len(raw) - 1),
            ):
                mut = bytearray(raw)
                mut[offset] ^= 0x01
                corrupt_cases[label] = bytes(mut)

            for name, payload in corrupt_cases.items():
                fp = root / f"{name}.empqpsol"
                fp.write_bytes(payload)
                with self.subTest(case=name):
                    with self.assertRaises(EmpqpError) as ctx:
                        Solution.load(fp)
                    self.assertEqual(ctx.exception.code, ErrorCode.IO)


class TestNonFiniteAndDimensionMismatches(unittest.TestCase):
    def test_nan_and_inf_rejected_in_all_problem_matrices(self) -> None:
        base_kwargs = {
            "H": np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float64),
            "c": np.array([0.0, 0.0], dtype=np.float64),
            "F": np.array([[-1.0, 0.0], [0.0, -1.0]], dtype=np.float64),
            "A": np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float64),
            "b": np.array([1.0, 1.0], dtype=np.float64),
            "S": np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64),
            "A_eq": np.array([[0.0, 1.0]], dtype=np.float64),
            "b_eq": np.array([0.0], dtype=np.float64),
            "S_eq": np.array([[0.0, 0.1]], dtype=np.float64),
            "lb_th": np.array([-1.0, -1.0], dtype=np.float64),
            "ub_th": np.array([1.0, 1.0], dtype=np.float64),
            "G_th": np.array([[1.0, 1.0]], dtype=np.float64),
            "h_th": np.array([1.5], dtype=np.float64),
            "u_map_C": np.array([[1.0, 0.0]], dtype=np.float64),
            "u_map_d": np.array([0.0], dtype=np.float64),
        }

        for field in base_kwargs:
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, bad_val=bad_val):
                    kw = {k: v.copy() for k, v in base_kwargs.items()}
                    kw[field].flat[0] = bad_val
                    with self.assertRaises(EmpqpError) as ctx:
                        Problem.from_dense(**kw)
                    self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

        # set_output_map and solve numeric config guards against NaN / Inf / negative.
        with _make_valid_problem(with_output_map=False) as prob:
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(EmpqpError) as ctx:
                    prob.set_output_map(np.array([[bad_val, 0.0]]))
                self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

                with self.assertRaises(EmpqpError) as ctx:
                    prob.set_output_map(np.array([[1.0, 0.0]]), np.array([bad_val]))
                self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

                with self.assertRaises(EmpqpError) as ctx:
                    prob.solve(radius=bad_val)
                self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

                with self.assertRaises(EmpqpError) as ctx:
                    prob.solve(timeout_s=bad_val)
                self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(timeout_s=-0.5)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)

    def test_dimension_mismatches_and_malformed_shapes(self) -> None:
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])
        H2 = np.eye(2)
        A2 = np.array([[1.0, 0.0], [-1.0, 0.0]])
        b2 = np.array([1.0, 1.0])

        bad_calls = [
            ("non_square_H", dict(H=np.ones((2, 3)), A=A2, b=b2, lb_th=lb, ub_th=ub)),
            ("1d_H", dict(H=np.ones((4,)), A=A2, b=b2, lb_th=lb, ub_th=ub)),
            ("bad_c_len", dict(H=H2, c=np.zeros(3), A=A2, b=b2, lb_th=lb, ub_th=ub)),
            ("bad_F_cols", dict(H=H2, F=np.zeros((2, 3)), A=A2, b=b2, lb_th=lb, ub_th=ub)),
            ("bad_A_cols", dict(H=H2, A=np.ones((2, 3)), b=b2, lb_th=lb, ub_th=ub)),
            ("bad_b_len", dict(H=H2, A=A2, b=np.ones(3), lb_th=lb, ub_th=ub)),
            ("bad_S_shape", dict(H=H2, A=A2, b=b2, S=np.zeros((3, 2)), lb_th=lb, ub_th=ub)),
            ("bad_Aeq_cols", dict(H=H2, A=A2, b=b2, A_eq=np.ones((1, 3)), b_eq=np.zeros(1), lb_th=lb, ub_th=ub)),
            ("bad_beq_len", dict(H=H2, A=A2, b=b2, A_eq=np.ones((1, 2)), b_eq=np.zeros(2), lb_th=lb, ub_th=ub)),
            ("bad_ub_len", dict(H=H2, A=A2, b=b2, lb_th=lb, ub_th=np.ones(3))),
            ("bad_Gth_cols", dict(H=H2, A=A2, b=b2, lb_th=lb, ub_th=ub, G_th=np.ones((1, 3)), h_th=np.ones(1))),
            ("bad_hth_len", dict(H=H2, A=A2, b=b2, lb_th=lb, ub_th=ub, G_th=np.ones((1, 2)), h_th=np.ones(2))),
            ("bad_umapC_cols", dict(H=H2, A=A2, b=b2, lb_th=lb, ub_th=ub, u_map_C=np.ones((1, 3)))),
            ("bad_umapD_len", dict(H=H2, A=A2, b=b2, lb_th=lb, ub_th=ub, u_map_C=np.ones((1, 2)), u_map_d=np.zeros(2))),
        ]
        for label, kw in bad_calls:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    Problem.from_dense(**kw)  # type: ignore[arg-type]

        with _make_valid_problem() as prob:
            with self.assertRaises(ValueError):
                prob.set_output_map(np.ones((1, 3)))

            sol, _ = prob.solve(threads=1)
            assert sol is not None
            with sol, sol.evaluator() as ev, prob.online_solver() as online:
                with self.assertRaises(ValueError):
                    ev.eval_single(np.zeros((3,)))
                with self.assertRaises(ValueError):
                    ev.eval_single(np.zeros((1, 2)))
                with self.assertRaises(ValueError):
                    ev.eval_batch(np.zeros((2,)))  # 1D instead of (N, p)
                with self.assertRaises(ValueError):
                    ev.eval_batch(np.zeros((4, 3)))  # wrong p
                with self.assertRaises(ValueError):
                    ev.eval_batch(np.zeros((2, 2, 1)))  # 3D
                with self.assertRaises(ValueError):
                    online.solve(np.zeros((3,)))

                # Wrong output buffer shapes/layout.
                th = np.zeros((4, 2), dtype=np.float64)
                with self.assertRaises(ValueError):
                    ev.eval_batch(th, z_out=np.empty((4, 3), dtype=np.float64))
                with self.assertRaises(ValueError):
                    ev.eval_batch(th, z_out=np.asfortranarray(np.empty((4, 2), dtype=np.float64)))
                with self.assertRaises(ValueError):
                    ev.eval_batch(th, fz_out=np.empty((4, 2, 3), dtype=np.float64))
                with self.assertRaises(ValueError):
                    ev.eval_batch(th, region_ids_out=np.empty((3,), dtype=np.uint32))
                with self.assertRaises(ValueError):
                    ev.eval_batch(th, status_out=np.empty((4,), dtype=np.int64))


class TestDegenerateAndPathologicalProblems(unittest.TestCase):
    def test_zero_dimensional_problems_rejected(self) -> None:
        # p == 0
        with self.assertRaises(ValueError):
            Problem.from_dense(
                H=np.eye(1),
                A=np.array([[1.0]]),
                b=np.array([1.0]),
                lb_th=np.empty((0,)),
                ub_th=np.empty((0,)),
            )
        # n == 0
        with self.assertRaises(ValueError):
            Problem.from_dense(
                H=np.empty((0, 0)),
                lb_th=np.array([-1.0]),
                ub_th=np.array([1.0]),
                n=0,
            )
        # Cannot infer n when all decision matrices omitted.
        with self.assertRaises(ValueError):
            Problem.from_dense(
                lb_th=np.array([-1.0]),
                ub_th=np.array([1.0]),
            )

    def test_empty_parameter_domain(self) -> None:
        # Inverted box lb_th > ub_th rejected cleanly at construction or solve.
        with self.assertRaises(EmpqpError) as ctx:
            with Problem.from_dense(
                H=np.array([[2.0]]),
                A=np.array([[1.0], [-1.0]]),
                b=np.array([1.0, 1.0]),
                lb_th=np.array([2.0]),
                ub_th=np.array([-2.0]),
            ) as prob:
                prob.solve(raise_on_status=True)
        self.assertIn(ctx.exception.code, (ErrorCode.INVALID_ARG, ErrorCode.SOLVE_FAILED))

        # Contradictory polyhedral parameter constraints: theta <= -1 and -theta <= -1.
        with Problem.from_dense(
            H=np.array([[2.0]]),
            A=np.array([[1.0], [-1.0]]),
            b=np.array([1.0, 1.0]),
            lb_th=np.array([-2.0]),
            ub_th=np.array([2.0]),
            G_th=np.array([[1.0], [-1.0]]),
            h_th=np.array([-1.0, -1.0]),
        ) as prob:
            sol, stats = prob.solve(raise_on_status=False)
            self.assertIsNone(sol)
            self.assertIn(
                stats.solve_status,
                (SolveStatus.EMPTY_DOMAIN, SolveStatus.INFEASIBLE),
            )
            with self.assertRaises(EmpqpError) as ctx_r:
                prob.solve(raise_on_status=True)
            self.assertEqual(ctx_r.exception.code, ErrorCode.SOLVE_FAILED)
            self.assertIsNotNone(ctx_r.exception.stats)

    def test_non_convex_qp_classified_cleanly(self) -> None:
        # Indefinite Hessian H = diag(2, -3).
        with Problem.from_dense(
            H=np.array([[2.0, 0.0], [0.0, -3.0]]),
            c=np.array([0.0, 0.0]),
            A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
            b=np.array([1.0, 1.0, 1.0, 1.0]),
            lb_th=np.array([-1.0]),
            ub_th=np.array([1.0]),
        ) as prob:
            sol, stats = prob.solve(raise_on_status=False)
            self.assertIsNone(sol)
            self.assertEqual(stats.solve_status, SolveStatus.NON_CONVEX)
            self.assertEqual(stats.problem_class, ProblemClass.NON_CONVEX)

            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(raise_on_status=True)
            self.assertEqual(ctx.exception.code, ErrorCode.SOLVE_FAILED)
            assert ctx.exception.stats is not None
            self.assertEqual(ctx.exception.stats.solve_status, SolveStatus.NON_CONVEX)

            with prob.online_solver() as online:
                res = online.solve(np.array([0.0]))
                self.assertEqual(res.status, OnlineStatus.NON_CONVEX)

    def test_infeasible_qp_classified_cleanly(self) -> None:
        # Contradictory primal constraints: z <= -1 and z >= 1 for all theta.
        with Problem.from_dense(
            H=np.array([[2.0]]),
            c=np.array([0.0]),
            A=np.array([[1.0], [-1.0]]),
            b=np.array([-1.0, -1.0]),
            lb_th=np.array([-1.0]),
            ub_th=np.array([1.0]),
        ) as prob:
            sol, stats = prob.solve(raise_on_status=False)
            self.assertIsNone(sol)
            self.assertEqual(stats.solve_status, SolveStatus.INFEASIBLE)

            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(raise_on_status=True)
            self.assertEqual(ctx.exception.code, ErrorCode.SOLVE_FAILED)
            assert ctx.exception.stats is not None
            self.assertEqual(ctx.exception.stats.solve_status, SolveStatus.INFEASIBLE)

            with prob.online_solver() as online:
                res = online.solve(np.array([0.0]))
                self.assertEqual(res.status, OnlineStatus.INFEASIBLE)

    def test_unbounded_lp_and_psd_qp_classified_cleanly(self) -> None:
        # 1. Pure mpLP: min -z s.t. -z <= 0 (z >= 0) -> unbounded below.
        with Problem.from_dense(
            H=None,
            c=np.array([-1.0]),
            A=np.array([[-1.0]]),
            b=np.array([0.0]),
            lb_th=np.array([-1.0]),
            ub_th=np.array([1.0]),
        ) as prob:
            sol, stats = prob.solve(raise_on_status=False)
            self.assertIsNone(sol)
            self.assertEqual(stats.solve_status, SolveStatus.UNBOUNDED)

            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(raise_on_status=True)
            self.assertEqual(ctx.exception.code, ErrorCode.SOLVE_FAILED)
            assert ctx.exception.stats is not None
            self.assertEqual(ctx.exception.stats.solve_status, SolveStatus.UNBOUNDED)

            with prob.online_solver() as online:
                res = online.solve(np.array([0.0]))
                self.assertEqual(res.status, OnlineStatus.UNBOUNDED)

        # 2. Unbounded PSD-QP: H = diag(2, 0), c = [0, -1], -1 <= z0 <= 1, z1 >= 0 (unbounded along z1 -> +inf).
        with Problem.from_dense(
            H=np.array([[2.0, 0.0], [0.0, 0.0]]),
            c=np.array([0.0, -1.0]),
            A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]),
            b=np.array([1.0, 1.0, 0.0]),
            lb_th=np.array([-1.0]),
            ub_th=np.array([1.0]),
        ) as prob_psd:
            sol_psd, stats_psd = prob_psd.solve(raise_on_status=False)
            self.assertIsNone(sol_psd)
            self.assertEqual(stats_psd.solve_status, SolveStatus.UNBOUNDED)

            with self.assertRaises(EmpqpError) as ctx_psd:
                prob_psd.solve(raise_on_status=True)
            self.assertEqual(ctx_psd.exception.code, ErrorCode.SOLVE_FAILED)
            assert ctx_psd.exception.stats is not None
            self.assertEqual(ctx_psd.exception.stats.solve_status, SolveStatus.UNBOUNDED)

            with prob_psd.online_solver() as online_psd:
                res_psd = online_psd.solve(np.array([0.0]))
                self.assertEqual(res_psd.status, OnlineStatus.UNBOUNDED)


class TestLifecycleAndConcurrentCloseSafety(unittest.TestCase):
    def test_post_close_access_raises_canonical_null_error_for_all_handles(self) -> None:
        prob = _make_valid_problem(with_output_map=True)
        sol, _ = prob.solve(threads=2, compute_duals=True, compute_value_fn=True)
        assert sol is not None
        ev = sol.evaluator(
            problem=prob,
            fallback=FallbackPolicy.ONLINE,
            precision=EvalPrecision.ADAPTIVE_EFT_106,
        )
        online = prob.online_solver()

        # Close parent handles BEFORE child handles to confirm child handles own independent
        # Rust state (zero use-after-free when Solution/Evaluator outlive Problem/Solution).
        prob.close()
        prob.close()
        self.assertTrue(prob.closed)

        # Problem post-close guards.
        for op in (
            lambda: prob.dims,
            lambda: prob.n,
            lambda: prob.set_output_map(None),
            lambda: prob.solve(),
            lambda: prob.verify(sol),
            lambda: prob.online_solver(),
            lambda: prob.__enter__(),
        ):
            with self.assertRaises(EmpqpError) as ctx:
                op()
            self.assertEqual(ctx.exception.code, ErrorCode.NULL)

        # Child handles still work cleanly after Problem is closed!
        self.assertGreaterEqual(sol.num_regions, 5)
        self.assertEqual(ev.eval_single([0.05, -0.05]).status, EvalStatus.HIT_EXPLICIT)
        self.assertEqual(online.solve([0.05, -0.05]).status, OnlineStatus.OPTIMAL)

        # Close Solution while Evaluator still lives, then verify Evaluator still works.
        sol.close()
        sol.close()
        self.assertTrue(sol.closed)
        self.assertEqual(ev.eval_single([0.05, -0.05]).status, EvalStatus.HIT_EXPLICIT)

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "closed.empqpsol"
            for op in (
                lambda: sol.num_regions,
                lambda: sol.dims,
                lambda: sol.aux_flags,
                lambda: sol.save(out_file),
                lambda: sol.region_law(0),
                lambda: sol.region_output_law(0),
                lambda: sol.region_duals(0),
                lambda: sol.region_value_fn(0),
                lambda: sol.evaluator(),
                lambda: sol.__enter__(),
            ):
                with self.assertRaises(EmpqpError) as ctx:
                    op()
                self.assertEqual(ctx.exception.code, ErrorCode.NULL)

        # Close Evaluator and verify post-close guards.
        ev.close()
        ev.close()
        self.assertTrue(ev.closed)
        for op in (
            lambda: ev.eval_single([0.0, 0.0]),
            lambda: ev.eval_batch(np.zeros((2, 2), dtype=np.float64)),
            lambda: ev.__enter__(),
        ):
            with self.assertRaises(EmpqpError) as ctx:
                op()
            self.assertEqual(ctx.exception.code, ErrorCode.NULL)

        # Close OnlineSolver and verify post-close guards.
        online.close()
        online.close()
        self.assertTrue(online.closed)
        for op in (
            lambda: online.solve([0.0, 0.0]),
            lambda: online.__enter__(),
        ):
            with self.assertRaises(EmpqpError) as ctx:
                op()
            self.assertEqual(ctx.exception.code, ErrorCode.NULL)

        gc.collect()

    def test_multithreaded_query_and_close_race_no_uaf(self) -> None:
        with _make_valid_problem(with_output_map=True) as prob:
            sol, _ = prob.solve(threads=2, compute_duals=True, compute_value_fn=True)
            assert sol is not None
            batch = np.array(
                [[0.05, -0.05], [0.85, 0.10], [0.55, 0.75], [-0.8, -0.8]],
                dtype=np.float64,
            )

            # 1. Evaluator concurrent single + batch queries racing with close() across 8 rounds.
            for _ in range(8):
                ev = sol.evaluator(
                    problem=prob,
                    fallback=FallbackPolicy.ONLINE,
                    precision=EvalPrecision.ADAPTIVE_EFT_106,
                )
                barrier = threading.Barrier(7)
                errors: list[BaseException] = []

                def eval_worker(tid: int) -> None:
                    try:
                        barrier.wait()
                        for step in range(40):
                            if (tid + step) % 2 == 0:
                                r = ev.eval_single(batch[step % len(batch)])
                                if r.status != EvalStatus.HIT_EXPLICIT:
                                    errors.append(AssertionError(f"unexpected status {r.status}"))
                            else:
                                br = ev.eval_batch(batch, threads=1, return_jacobian=True)
                                if br.z.shape != (4, 2):
                                    errors.append(AssertionError(f"unexpected shape {br.z.shape}"))
                    except EmpqpError as exc:
                        if exc.code != ErrorCode.NULL:
                            errors.append(exc)
                    except BaseException as exc:  # pragma: no cover
                        errors.append(exc)

                threads = [threading.Thread(target=eval_worker, args=(i,)) for i in range(6)]
                for t in threads:
                    t.start()
                barrier.wait()
                ev.close()
                ev.close()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])

            # 2. OnlineSolver concurrent solve() racing with close() across 8 rounds.
            for _ in range(8):
                online = prob.online_solver()
                barrier = threading.Barrier(7)
                errors = []

                def online_worker(tid: int) -> None:
                    try:
                        barrier.wait()
                        for step in range(32):
                            r = online.solve(batch[(tid + step) % len(batch)])
                            if r.status != OnlineStatus.OPTIMAL:
                                errors.append(AssertionError(f"unexpected online status {r.status}"))
                    except EmpqpError as exc:
                        if exc.code != ErrorCode.NULL:
                            errors.append(exc)
                    except BaseException as exc:  # pragma: no cover
                        errors.append(exc)

                threads = [threading.Thread(target=online_worker, args=(i,)) for i in range(6)]
                for t in threads:
                    t.start()
                barrier.wait()
                online.close()
                online.close()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])

            sol.close()

    def test_strict_real_numeric_dtypes_companion_matrices_and_stdlib_isolation(self) -> None:
        import subprocess

        # 1. Complex, bool, and object (including None) arrays must be rejected without silent cast.
        with _make_valid_problem(with_output_map=False) as prob:
            sol, _ = prob.solve(threads=1, verify=True)
            assert sol is not None
            with sol, sol.evaluator() as ev, prob.online_solver() as online:
                for bad_batch in (
                    np.array([[0.1 + 2.0j, -0.2 - 1.0j]], dtype=np.complex128),
                    np.array([[True, False]], dtype=np.bool_),
                    np.array([[None, 0.0]], dtype=object),
                    np.array([["0.1", "0.2"]], dtype=object),
                ):
                    with self.assertRaises(TypeError):
                        ev.eval_batch(bad_batch)
                for bad_single in (
                    np.array([0.1 + 1.0j, 0.0], dtype=np.complex128),
                    np.array([True, False], dtype=np.bool_),
                    np.array([None, 0.0], dtype=object),
                ):
                    with self.assertRaises(TypeError):
                        ev.eval_single(bad_single)
                    with self.assertRaises(TypeError):
                        online.solve(bad_single)

                # Negative-stride & unaligned views produce bit-exact parity with C-contiguous arrays.
                rng = np.random.default_rng(7)
                base = rng.uniform(-0.85, 0.85, size=(16, 2)).astype(np.float64)
                ref = ev.eval_batch(base, threads=1, return_jacobian=True)
                padded = np.zeros((32, 4), dtype=np.float64)
                padded[::2, 1:3] = base[::-1, ::-1]
                neg_view = padded[-2::-2, 2:0:-1]
                self.assertLess(neg_view.strides[0], 0)
                self.assertLess(neg_view.strides[1], 0)
                res_neg = ev.eval_batch(neg_view, threads=1, return_jacobian=True)
                np.testing.assert_allclose(res_neg.z, ref.z, atol=1e-12)
                np.testing.assert_allclose(res_neg.fz_jacobian, ref.fz_jacobian, atol=1e-12)

                raw_buf = bytearray(base.nbytes + 1)
                unaligned = np.ndarray(base.shape, dtype=np.float64, buffer=raw_buf, offset=1)
                unaligned[:] = base
                self.assertFalse(unaligned.flags.aligned)
                res_ua = ev.eval_batch(unaligned, threads=1, return_jacobian=True)
                np.testing.assert_allclose(res_ua.z, ref.z, atol=1e-12)

            # Bool radius / timeout_s rejected cleanly instead of silently cast to 1.0.
            with self.assertRaises(TypeError):
                prob.solve(radius=True)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                prob.solve(timeout_s=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                prob.set_output_map(None, np.array([1.0]))

        # 2. Companion matrices cannot be silently dropped when m_ineq/m_eq/m_th/ny == 0.
        for kw in (
            dict(H=np.eye(2), S=np.ones((2, 2)), lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0]),
            dict(H=np.eye(2), A=np.empty((0, 2)), b=np.ones((3,)), lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0]),
            dict(H=np.eye(2), S_eq=np.ones((1, 2)), lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0]),
            dict(H=np.eye(2), G_th=np.empty((0, 2)), h_th=np.ones((2,)), lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0]),
            dict(H=np.eye(2), u_map_d=np.ones((2,)), lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0]),
            dict(H=np.eye(2), u_map_C=np.empty((0, 2)), u_map_d=np.ones((2,)), lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0]),
        ):
            with self.assertRaises(ValueError):
                Problem.from_dense(**kw)  # type: ignore[arg-type]

        # Explicit n must be a positive int (not bool or float).
        with self.assertRaises(TypeError):
            Problem.from_dense(H=np.eye(1), lb_th=[-1.0], ub_th=[1.0], n=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Problem.from_dense(H=np.eye(2), lb_th=[-1.0], ub_th=[1.0], n=2.0)  # type: ignore[arg-type]

        # 3. Pure stdlib mode (numpy/matplotlib/torch blocked) works end-to-end and rejects z_out / 3D lists.
        stdlib_script = (
            "import importlib.abc, sys, tempfile; from pathlib import Path\n"
            "BLOCKED = ('numpy', 'matplotlib', 'torch')\n"
            "class F(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path, target=None):\n"
            "        if name.split('.')[0] in BLOCKED: raise ModuleNotFoundError(name)\n"
            "        return None\n"
            "sys.meta_path.insert(0, F())\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import empqp\n"
            "assert empqp._ffi.np is None\n"
            "with empqp.Problem.from_dense(\n"
            "    H=[[2.0, 0.0], [0.0, 2.0]], c=[0.0, 0.0], F=[[-1.0, 0.0], [0.0, -1.0]],\n"
            "    A=[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], b=[0.5, 0.5, 0.5, 0.5],\n"
            "    A_eq=[[1.0, 1.0]], b_eq=[0.0], S_eq=[[0.1, -0.1]],\n"
            "    lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0], G_th=[[1.0, 1.0]], h_th=[1.5],\n"
            ") as prob:\n"
            "    sol, stats = prob.solve(threads=1, verify=True)\n"
            "    assert sol is not None and stats.verify_passed\n"
            "    with sol, sol.evaluator(problem=prob) as ev, prob.online_solver() as on:\n"
            "        r = ev.eval_single([0.2, -0.1]); ro = on.solve([0.2, -0.1])\n"
            "        assert max(abs(a - b) for a, b in zip(r.z, ro.z)) < 1e-9\n"
            "        br = ev.eval_batch([[0.2, -0.1], [-0.2, 0.1]], return_jacobian=True)\n"
            "        assert len(br.z) == 2 and len(br.fz_jacobian) == 2\n"
            "        try:\n"
            "            ev.eval_batch([[0.2, -0.1]], z_out=[[0.0, 0.0]])\n"
            "            raise AssertionError('z_out should require NumPy')\n"
            "        except TypeError:\n"
            "            pass\n"
            "        try:\n"
            "            ev.eval_batch([[[0.2, -0.1]]])\n"
            "            raise AssertionError('3D list should raise ValueError')\n"
            "        except ValueError:\n"
            "            pass\n"
            "        g = sol.generate_c99(prefix='stdlib_ctrl', index='bvh', scalar='f64')\n"
            "        assert g.wcet.n_regions == sol.num_regions\n"
            "        with tempfile.TemporaryDirectory() as td:\n"
            "            sp = Path(td) / 's.empqpsol'; sol.save(sp)\n"
            "            with empqp.Solution.load(sp) as s2:\n"
            "                assert s2.num_regions == sol.num_regions\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", stdlib_script, str(_PKG_ROOT)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"stdlib failed:\n{proc.stderr}")

    def test_round3_viz_header_validation_and_qplayer_contract(self) -> None:
        import struct
        import zlib
        import empqp.viz as viz

        with _make_valid_problem() as prob:
            sol, _ = prob.solve(threads=1)
            assert sol is not None
            with sol:
                # 1) Corrupt `.empqpsol` headers rejected by both geometry parser and fast header reader.
                with tempfile.TemporaryDirectory() as td:
                    valid_p = Path(td) / "valid.empqpsol"
                    sol.save(valid_p)
                    raw_ok = bytearray(valid_p.read_bytes())

                    def with_patched_header(**overrides: object) -> bytes:
                        hdr = list(struct.unpack_from(viz._EMPSOL10_HEADER_FMT, raw_ok, 0))
                        # fields: magic(0), version(1), header_size(2), status(3), prob_class(4),
                        #         sol_flags(5), n(6), m(7), p(8), ny(9), n_regions(10), n_hs(11),
                        #         min_rad(12), payload_len(13), crc(14), reserved(15)
                        idx_map = {
                            "status": 3,
                            "prob_class": 4,
                            "sol_flags": 5,
                            "n": 6,
                            "ny": 9,
                            "min_rad": 12,
                        }
                        for k, v in overrides.items():
                            hdr[idx_map[k]] = v
                        buf = bytearray(raw_ok)
                        struct.pack_into(viz._EMPSOL10_HEADER_FMT, buf, 0, *hdr)
                        crc = zlib.crc32(buf[:68])
                        crc = zlib.crc32(buf[72:], crc) & 0xFFFFFFFF
                        struct.pack_into("<I", buf, 68, crc)
                        return bytes(buf)

                    for label, patch in (
                        ("n=0", dict(n=0)),
                        ("status=99", dict(status=99)),
                        ("prob_class=99", dict(prob_class=99)),
                        ("min_rad=-1", dict(min_rad=-1.0)),
                        ("min_rad=nan", dict(min_rad=float("nan"))),
                        ("output_map_ny0", dict(sol_flags=0x09, ny=0)),
                    ):
                        bad_bytes = with_patched_header(**patch)
                        with self.assertRaises(ValueError, msg=f"parser must reject {label}"):
                            viz._parse_empqpsol_geometry_bytes(bad_bytes)
                        bad_p = Path(td) / f"bad_{label}.empqpsol"
                        bad_p.write_bytes(bad_bytes)
                        with self.assertRaises(ValueError, msg=f"header reader must reject {label}"):
                            viz._read_empqpsol_header_bounds(bad_p)

                # 2) Optional matplotlib check: plot_control_law defaults rasterized=True.
                try:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt
                    fig, ax = viz.plot_control_law(sol, grid_res=12)
                    try:
                        self.assertTrue(any(c.get_rasterized() for c in ax.collections))
                    finally:
                        plt.close(fig)
                except ImportError:
                    pass

                # 3) Optional PyTorch QpLayer Round-3 checks.
                try:
                    import torch
                except ImportError:
                    return

                with empqp.QpLayer(sol, device="cpu:0", threads=2) as layer:
                    self.assertEqual(layer.device, torch.device("cpu"))
                    with self.assertRaises(TypeError):
                        layer.to(object())  # type: ignore[arg-type]
                    with self.assertRaises(TypeError):
                        layer.to(unknown_kwarg=1)  # type: ignore[call-overload]
                    with self.assertRaises(RuntimeError):
                        layer.to("not_a_device")
                    with self.assertRaises(RuntimeError) as ctx_meta:
                        layer.to("meta")
                    self.assertNotIn("device='meta'", str(ctx_meta.exception))

                # Entering a closed QpLayer must raise RuntimeError.
                with self.assertRaises(RuntimeError):
                    layer.__enter__()

                # Subclass with nn.Parameter must have parameters cast by .to(torch.float32) / _apply.
                class WrappedQp(empqp.QpLayer):
                    def __init__(self, s: empqp.Solution) -> None:
                        super().__init__(s, device="cpu", threads=1)
                        self.scale = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

                with WrappedQp(sol) as wlayer:
                    wlayer.to(torch.float32)
                    self.assertEqual(wlayer.scale.dtype, torch.float32)
                    wlayer.double()
                    self.assertEqual(wlayer.scale.dtype, torch.float64)

    def test_narrow_region_online_fallback_and_relaxed_radius_floor(self) -> None:
        # High-gain 1D QP: min 0.5*z^2 - 1e7*theta*z s.t. -1 <= z <= 1, theta in [-2, 2].
        # Analytical solution z*(theta) = clip(1e7*theta, -1, 1); middle region has
        # normalized Chebyshev radius 1e-7 / 2 = 5e-8 (< default radius=1e-7).
        with Problem.from_dense(
            H=[[1.0]],
            c=[0.0],
            F=[[-1.0e7]],
            A=[[1.0], [-1.0]],
            b=[1.0, 1.0],
            lb_th=[-2.0],
            ub_th=[2.0],
        ) as prob:
            # 1) Default radius=1e-7 skips the 5e-8 region (`n_thin_traversed == 1`),
            #    yet `Evaluator(..., fallback=ONLINE)` MUST escalate to OnlineSolver
            #    instead of swallowing the gap within `tol=1e-7`!
            sol_def, st_def = prob.solve(threads=1, verify=True)
            assert sol_def is not None
            self.assertEqual(sol_def.num_regions, 2)
            self.assertGreaterEqual(st_def.n_thin_traversed, 1)
            self.assertTrue(st_def.verify_passed)
            with sol_def, sol_def.evaluator(prob, fallback=FallbackPolicy.ONLINE) as ev_on:
                for th, expected in ((-5e-8, -0.5), (0.0, 0.0), (5e-8, 0.5)):
                    res = ev_on.eval_single([th])
                    self.assertEqual(res.status, EvalStatus.HIT_ONLINE_FALLBACK)
                    self.assertAlmostEqual(float(res.z[0]), expected, places=9)

            # 2) Explicit smaller radius down to R_MIN_FLOOR (1e-10) captures all 3 regions
            #    explicitly and passes independent verification cleanly!
            for rad in (1e-9, 1e-10):
                sol_fine, st_fine = prob.solve(radius=rad, threads=1, verify=True)
                assert sol_fine is not None
                self.assertEqual(sol_fine.num_regions, 3)
                self.assertTrue(st_fine.verify_passed)
                with sol_fine, sol_fine.evaluator(fallback=FallbackPolicy.EXPLICIT_ONLY) as ev_ex:
                    for th, expected in ((-5e-8, -0.5), (0.0, 0.0), (5e-8, 0.5)):
                        res = ev_ex.eval_single([th])
                        self.assertEqual(res.status, EvalStatus.HIT_EXPLICIT)
                        self.assertAlmostEqual(float(res.z[0]), expected, places=9)

            # 3) Below R_MIN_FLOOR (1e-10) is still rejected cleanly.
            with self.assertRaises(EmpqpError) as ctx:
                prob.solve(radius=1e-11)
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ARG)


if __name__ == "__main__":
    unittest.main()
