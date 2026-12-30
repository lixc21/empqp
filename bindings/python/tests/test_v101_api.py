"""Comprehensive tests for empQP v1.0.1 / ABI v1.1 Python bindings and bug fixes."""

from __future__ import annotations

import ctypes
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import empqp  # noqa: E402
from empqp import (  # noqa: E402
    ABI_VERSION,
    ABI_VERSION_1_0,
    ABI_VERSION_1_1,
    AuditStatus,
    CertBatchResult,
    CertifiedActiveSetTree,
    CertSingleResult,
    CertTreeReport,
    CodegenBoundaryPolicy,
    CodegenIndexMode,
    CodegenScalar,
    CodegenStorageScalar,
    EmpqpError,
    ErrorCode,
    EvalPrecision,
    EvalStatus,
    Evaluator,
    EvaluatorMemoryReport,
    EvaluatorWcetBounds,
    FairAuditReport,
    FallbackPolicy,
    HybridBatchResult,
    HybridEvaluator,
    HybridMemoryReport,
    HybridPath,
    HybridSingleResult,
    IndexMode,
    LinearMpc,
    OnlineBatchResult,
    OnlineStatus,
    Problem,
    RegionFlags,
    RegionView,
    SinkMode,
    Solution,
    SolutionGeometry,
    SolveStatus,
    TopKRanking,
    VerifyStatus,
    abi_version,
    fair_audit,
)
from empqp._ffi import (  # noqa: E402
    _EmpqpCertBatchSummary,
    _EmpqpCertQueryStats,
    _EmpqpCertTreeConfig,
    _EmpqpCertTreeReport,
    _EmpqpCodegenOptions,
    _EmpqpCodegenOptionsEx,
    _EmpqpCodegenWcet,
    _EmpqpCodegenWcetEx,
    _EmpqpEvaluatorMemoryReport,
    _EmpqpEvaluatorWcetBounds,
    _EmpqpFairAuditReport,
    _EmpqpHybridMemoryReport,
    _EmpqpRegionCallbackView,
    _EmpqpSolveConfig,
    _EmpqpSolveConfigEx,
    _EmpqpSolveStats,
    _EmpqpSolveStatsEx,
    _EmpqpVerifyReport,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_MPL = importlib.util.find_spec("matplotlib") is not None


def _make_dense_qp(*, with_output_map: bool = False) -> Problem:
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

    u_map_C = np.array([[1.0, -0.5, 0.25], [0.0, 1.0, 0.0]], dtype=np.float64) if with_output_map else None
    u_map_d = np.array([0.1, -0.2], dtype=np.float64) if with_output_map else None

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


def _make_double_integrator_mpc(horizon: int = 4) -> LinearMpc:
    Ad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.5], [1.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.1]], dtype=np.float64)
    P = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    return LinearMpc.from_state_space(
        Ad,
        Bd,
        Q,
        R,
        N=horizon,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-5.0, -2.0],
        x_max=[5.0, 2.0],
    )


# =========================================================================
# 1. QpLayer.__del__ Interpreter Shutdown Regression Test (Issue 1a)
# =========================================================================


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_qp_layer_subprocess_exit_no_crash_or_exception_ignored() -> None:
    """Creating QpLayer without calling close() must exit cleanly with zero stderr errors."""
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import torch
import empqp

device = sys.argv[2]
prob = empqp.Problem.from_dense(
    H=np.array([[2.0, 0.3], [0.3, 1.8]]),
    c=np.array([0.1, -0.1]),
    F=np.array([[-1.5, 0.2], [-0.2, -1.4]]),
    A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
    b=np.array([0.5, 0.5, 0.4, 0.4]),
    lb_th=np.array([-1.0, -1.0]),
    ub_th=np.array([1.0, 1.0]),
)
sol, stats = prob.solve(threads=1, verify=True)
assert sol is not None and stats.verify_passed

# Intentionally keep handles alive without calling .close() so __del__ runs at interpreter exit!
ev = sol.evaluator(problem=prob)
online = prob.online_solver()
cert = prob.build_cert_tree(threads=1)
hyb = sol.hybrid_evaluator(prob, top_k=2)
layer = empqp.QpLayer(sol, device=device, on_miss="raise")

th = torch.tensor([[0.1, -0.1], [0.3, 0.2]], dtype=torch.float64, device=device, requires_grad=True)
z = layer(th)
z.sum().backward()
assert th.grad is not None and torch.isfinite(th.grad).all()
"""
    devices = ["cpu"]
    import torch  # type: ignore[import-not-found]

    if torch.cuda.is_available() and empqp.is_cuda_available():
        devices.append("cuda")

    for dev in devices:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(_PKG_ROOT), dev],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"device={dev} exited with {proc.returncode}:\n{proc.stderr}"
        assert "Exception ignored" not in proc.stderr, f"device={dev} stderr:\n{proc.stderr}"
        assert "TypeError" not in proc.stderr, f"device={dev} stderr:\n{proc.stderr}"
        assert "Traceback" not in proc.stderr, f"device={dev} stderr:\n{proc.stderr}"


# =========================================================================
# 2. ABI v1.1 Version Check & All 13 New ctypes.Structure Byte Sizes
# =========================================================================


def test_abi_v11_version_and_all_struct_sizes() -> None:
    assert ABI_VERSION_1_0 == 0x0001_0000
    assert ABI_VERSION_1_1 == 0x0001_0001
    assert ABI_VERSION == ABI_VERSION_1_1
    assert abi_version() == ABI_VERSION_1_1

    # v1.0 structures (binary stability preserved)
    assert ctypes.sizeof(_EmpqpSolveConfig) == 64
    assert ctypes.sizeof(_EmpqpSolveStats) == 112
    assert ctypes.sizeof(_EmpqpVerifyReport) == 80
    assert ctypes.sizeof(_EmpqpCodegenOptions) == 56
    assert ctypes.sizeof(_EmpqpCodegenWcet) == 136

    # All 13 v1.1 structures exact byte-for-byte match against `include/empqp.h`
    assert ctypes.sizeof(_EmpqpSolveConfigEx) == 72
    assert ctypes.sizeof(_EmpqpSolveStatsEx) == 448
    expected_cb_view_sz = 88 if ctypes.sizeof(ctypes.c_void_p) == 8 else 56
    assert ctypes.sizeof(_EmpqpRegionCallbackView) == expected_cb_view_sz
    assert ctypes.sizeof(_EmpqpFairAuditReport) == 120
    assert ctypes.sizeof(_EmpqpEvaluatorMemoryReport) == 112
    assert ctypes.sizeof(_EmpqpEvaluatorWcetBounds) == 120
    assert ctypes.sizeof(_EmpqpCertTreeConfig) == 48
    assert ctypes.sizeof(_EmpqpCertTreeReport) == 72
    assert ctypes.sizeof(_EmpqpCertQueryStats) == 48
    assert ctypes.sizeof(_EmpqpCertBatchSummary) == 64
    assert ctypes.sizeof(_EmpqpHybridMemoryReport) == 40
    assert ctypes.sizeof(_EmpqpCodegenOptionsEx) == 88
    assert ctypes.sizeof(_EmpqpCodegenWcetEx) == 160


def test_load_library_rejects_old_v10_abi_with_clear_message() -> None:
    class _OldAbiStub:
        class _VerFn:
            argtypes: list = []
            restype = None

            def __call__(self) -> int:
                return ABI_VERSION_1_0

        empqp_abi_version = _VerFn()

    orig_lib = empqp._ffi._LIB
    try:
        empqp._ffi._LIB = None
        with mock.patch.object(empqp._ffi, "_load_cdll", return_value=_OldAbiStub()), \
             mock.patch.object(Path, "is_file", return_value=True):
            with pytest.raises(RuntimeError, match="v1.1"):
                empqp._ffi.load_library(Path("fake_v10.dll"))
    finally:
        empqp._ffi._LIB = orig_lib


# =========================================================================
# 3. Problem.save / Problem.load Round-Trip
# =========================================================================


def test_problem_save_and_load_roundtrip() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        sol_orig, stats_orig = prob.solve(threads=2, verify=True)
        assert sol_orig is not None and stats_orig.verify_passed
        with sol_orig, tempfile.TemporaryDirectory(prefix="empqp_prob_rt_") as td:
            p_path = Path(td) / "dense_qp.mpqpbin"
            prob.save(p_path)
            assert p_path.is_file() and p_path.stat().st_size > 64

            with Problem.load(p_path) as prob2:
                assert prob2.dims == prob.dims
                sol2, stats2 = prob2.solve(threads=2, verify=True)
                assert sol2 is not None and stats2.verify_passed
                with sol2:
                    assert sol2.num_regions == sol_orig.num_regions
                    assert sol2.dims == sol_orig.dims
                    for r in range(sol_orig.num_regions):
                        fz1, gz1 = sol_orig.region_law(r)
                        fz2, gz2 = sol2.region_law(r)
                        np.testing.assert_allclose(fz1, fz2, atol=1e-12)
                        np.testing.assert_allclose(gz1, gz2, atol=1e-12)

            with pytest.raises(EmpqpError) as exc_io:
                prob.save(Path(td))  # directory path fails I/O
            assert exc_io.value.code == ErrorCode.IO

    # Closed handle protection
    with tempfile.TemporaryDirectory() as td, pytest.raises(EmpqpError) as exc_closed:
        prob.save(Path(td) / "closed.mpqpbin")
    assert exc_closed.value.code == ErrorCode.NULL


# =========================================================================
# 4. SinkMode.LIPSCHITZ, BOUNDARY, compute_primal_laws, strict_radius_cut
# =========================================================================


def _manual_lipschitz_metrics(mats: list[np.ndarray]) -> tuple[float, float, float, float, int]:
    best_l2 = -1.0
    best_fro = 0.0
    best_l1 = 0.0
    best_linf = 0.0
    worst_idx = 0
    for idx, M in enumerate(mats):
        l2 = float(np.linalg.norm(M, ord=2))
        fro = float(np.linalg.norm(M, ord="fro"))
        l1 = float(np.linalg.norm(M, ord=1))
        linf = float(np.linalg.norm(M, ord=np.inf))
        if l2 > best_l2:
            best_l2 = l2
            worst_idx = idx
        best_fro = max(best_fro, fro)
        best_l1 = max(best_l1, l1)
        best_linf = max(best_linf, linf)
    return best_l2, best_fro, best_l1, best_linf, worst_idx


def test_sink_lipschitz_full_output_map_rows_mem_and_timeout_preservation() -> None:
    # 4a) Full F_z parity with manual computation across all regions
    with _make_dense_qp(with_output_map=False) as prob:
        sol_full, stats_full = prob.solve(threads=2, verify=True)
        assert sol_full is not None and stats_full.verify_passed
        with sol_full:
            fzs = [sol_full.region_law(r)[0] for r in range(sol_full.num_regions)]
            ref_l2, ref_fro, ref_l1, ref_linf, _ = _manual_lipschitz_metrics(fzs)

            sol_lip, lip_stats = prob.solve(sink_mode=SinkMode.LIPSCHITZ, threads=2)
            assert sol_lip is None
            assert lip_stats.solve_status == SolveStatus.SOLVED
            assert lip_stats.n_regions == sol_full.num_regions
            assert np.isclose(lip_stats.lipschitz_spectral_norm, ref_l2, rtol=1e-10, atol=1e-11)
            assert np.isclose(lip_stats.lipschitz_frobenius_norm, ref_fro, rtol=1e-10, atol=1e-11)
            assert np.isclose(lip_stats.lipschitz_l1_norm, ref_l1, rtol=1e-10, atol=1e-11)
            assert np.isclose(lip_stats.lipschitz_linf_norm, ref_linf, rtol=1e-10, atol=1e-11)
            assert lip_stats.lipschitz_worst_region is not None
            assert lip_stats.lipschitz_worst_center is not None
            assert lip_stats.lipschitz_worst_center.shape == (prob.p,)
            assert lip_stats.lipschitz_worst_active_set is not None

            # Verify witness center actually belongs to a region achieving max spectral norm
            with sol_full.evaluator() as ev:
                w_res = ev.eval_single(lip_stats.lipschitz_worst_center)
                assert w_res.status == EvalStatus.HIT_EXPLICIT
                w_fz, _ = sol_full.region_law(w_res.region_id)
                assert np.isclose(float(np.linalg.norm(w_fz, ord=2)), ref_l2, rtol=1e-10, atol=1e-11)

            # 4b) Row subset `lipschitz_rows`
            rows = [0, 2]
            ref_r = _manual_lipschitz_metrics([M[rows, :] for M in fzs])
            sol_r, r_stats = prob.solve(
                sink_mode=SinkMode.LIPSCHITZ, lipschitz_rows=rows, threads=2
            )
            assert sol_r is None
            assert r_stats.solve_status == SolveStatus.SOLVED
            assert np.isclose(r_stats.lipschitz_spectral_norm, ref_r[0], rtol=1e-10, atol=1e-11)
            assert np.isclose(r_stats.lipschitz_frobenius_norm, ref_r[1], rtol=1e-10, atol=1e-11)
            assert np.isclose(r_stats.lipschitz_l1_norm, ref_r[2], rtol=1e-10, atol=1e-11)
            assert np.isclose(r_stats.lipschitz_linf_norm, ref_r[3], rtol=1e-10, atol=1e-11)

            # 4c) `lipschitz_rows` rejected outside SinkMode.LIPSCHITZ
            with pytest.raises(EmpqpError) as exc_bad_rows:
                prob.solve(sink_mode=SinkMode.FULL, lipschitz_rows=[0])
            assert exc_bad_rows.value.code == ErrorCode.INVALID_ARG

            # 4d) Early termination (region limit / tiny budget) preserves retained Lipschitz witness
            sol_lim, lim_stats = prob.solve(
                sink_mode=SinkMode.LIPSCHITZ,
                max_regions=3,
                threads=1,
                raise_on_status=False,
            )
            assert sol_lim is None
            assert lim_stats.solve_status == SolveStatus.REGION_LIMIT
            assert lim_stats.n_regions >= 1
            assert lim_stats.lipschitz_spectral_norm > 0.0
            assert lim_stats.lipschitz_frobenius_norm > 0.0
            assert lim_stats.lipschitz_l1_norm > 0.0
            assert lim_stats.lipschitz_linf_norm > 0.0
            assert lim_stats.lipschitz_worst_region is not None
            assert lim_stats.lipschitz_worst_center is not None
            assert lim_stats.lipschitz_worst_active_set is not None

            with pytest.raises(EmpqpError) as exc_lim:
                prob.solve(
                    sink_mode=SinkMode.LIPSCHITZ,
                    max_regions=3,
                    threads=1,
                    raise_on_status=True,
                )
            assert exc_lim.value.stats is not None
            assert exc_lim.value.stats.lipschitz_spectral_norm > 0.0
            assert exc_lim.value.stats.lipschitz_worst_center is not None

    # 4e) Projected output_map Lipschitz + ambiguity check with lipschitz_rows
    with _make_dense_qp(with_output_map=True) as prob_om:
        sol_om, _ = prob_om.solve(threads=2, verify=True)
        assert sol_om is not None
        with sol_om:
            fys = [sol_om.region_output_law(r)[0] for r in range(sol_om.num_regions)]
            ref_om = _manual_lipschitz_metrics(fys)
            sol_lip_om, om_stats = prob_om.solve(sink_mode=SinkMode.LIPSCHITZ, threads=2)
            assert sol_lip_om is None
            assert om_stats.solve_status == SolveStatus.SOLVED
            assert np.isclose(om_stats.lipschitz_spectral_norm, ref_om[0], rtol=1e-10, atol=1e-11)
            assert np.isclose(om_stats.lipschitz_frobenius_norm, ref_om[1], rtol=1e-10, atol=1e-11)
            assert np.isclose(om_stats.lipschitz_l1_norm, ref_om[2], rtol=1e-10, atol=1e-11)
            assert np.isclose(om_stats.lipschitz_linf_norm, ref_om[3], rtol=1e-10, atol=1e-11)

        with pytest.raises(ValueError, match="output_map") as exc_ambig:
            prob_om.solve(sink_mode=SinkMode.LIPSCHITZ, lipschitz_rows=[0])
        assert "lip_row_indices_opt" not in str(exc_ambig.value)

    # 4f) Auto domain decomposition under tight `max_mem_bytes` in LIPSCHITZ mode
    mpc = _make_double_integrator_mpc(horizon=4)
    with mpc.to_problem() as prob_mpc:
        sol_ref, _ = prob_mpc.solve(threads=2)
        assert sol_ref is not None
        with sol_ref:
            fys = [sol_ref.region_output_law(r)[0] for r in range(sol_ref.num_regions)]
            ref_mpc_l2 = _manual_lipschitz_metrics(fys)[0]
        _, lip_mem_stats = prob_mpc.solve(
            sink_mode=SinkMode.LIPSCHITZ,
            max_mem_bytes=2 * 1024 * 1024,
            threads=2,
        )
        assert lip_mem_stats.solve_status == SolveStatus.SOLVED
        assert np.isclose(lip_mem_stats.lipschitz_spectral_norm, ref_mpc_l2, rtol=1e-10, atol=1e-11)

    # 4g) Wall-clock timeout in LIPSCHITZ mode still preserves retained max_L2 and worst witness
    Ad3 = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd3 = np.array([[0.125], [0.5]], dtype=np.float64)
    mpc_big = LinearMpc.from_state_space(
        Ad3,
        Bd3,
        np.diag([4.0, 1.0]),
        np.array([[0.1]]),
        N=8,
        P=np.array([[8.0, 2.0], [2.0, 4.0]]),
        u_min=-0.8,
        u_max=0.8,
        du_min=-0.25,
        du_max=0.25,
        R_du=0.1,
        x_min=[-3.0, -1.5],
        x_max=[3.0, 1.5],
    )
    with mpc_big.to_problem() as prob_big:
        _, to_stats = prob_big.solve(
            sink_mode=SinkMode.LIPSCHITZ,
            timeout_s=0.005,
            threads=1,
            raise_on_status=False,
        )
        assert to_stats.solve_status in (SolveStatus.TIME_LIMIT, SolveStatus.SOLVED)
        assert to_stats.n_regions >= 1
        assert to_stats.lipschitz_spectral_norm > 0.0
        assert to_stats.lipschitz_frobenius_norm > 0.0
        assert to_stats.lipschitz_l1_norm > 0.0
        assert to_stats.lipschitz_linf_norm > 0.0
        assert to_stats.lipschitz_worst_region is not None
        assert to_stats.lipschitz_worst_center is not None
        assert to_stats.lipschitz_worst_center.shape == (prob_big.p,)
        assert to_stats.lipschitz_worst_active_set is not None


def test_sink_boundary_no_primal_laws_and_strict_radius_cut() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        sol_full, stats_full = prob.solve(threads=2, verify=True)
        assert sol_full is not None and stats_full.verify_passed
        assert stats_full.sink_bytes > 0
        assert stats_full.status_reason == ""

        # SinkMode.BOUNDARY returns geometry-only Solution (no primal laws)
        sol_bnd, stats_bnd = prob.solve(sink_mode=SinkMode.BOUNDARY, threads=2)
        assert sol_bnd is not None
        with sol_bnd:
            assert stats_bnd.solve_status == SolveStatus.SOLVED
            assert stats_bnd.n_regions == sol_full.num_regions
            assert stats_bnd.sink_bytes > 0
            assert not sol_bnd.has_primal_laws
            assert sol_bnd.num_regions == sol_full.num_regions
            g_bnd = sol_bnd.geometry_arrays()
            assert g_bnd.n_regions == sol_full.num_regions
            assert g_bnd.a_reg.shape[1] == prob.p
            with pytest.raises(EmpqpError) as exc_law:
                sol_bnd.region_law(0)
            assert exc_law.value.code == ErrorCode.INVALID_ARG

        # FULL with compute_primal_laws=False
        sol_np, stats_np = prob.solve(
            sink_mode=SinkMode.FULL, compute_primal_laws=False, threads=2
        )
        assert sol_np is not None
        with sol_np:
            assert stats_np.solve_status == SolveStatus.SOLVED
            assert sol_np.num_regions == sol_full.num_regions
            assert not sol_np.has_primal_laws
            a0, b0 = sol_np.region_halfspaces(0)
            assert a0.ndim == 2 and a0.shape[1] == prob.p and b0.shape == (a0.shape[0],)

        with pytest.raises(EmpqpError) as exc_vnp:
            prob.solve(compute_primal_laws=False, verify=True)
        assert exc_vnp.value.code == ErrorCode.INVALID_ARG

        # strict_radius_cut=True
        sol_sc, stats_sc = prob.solve(strict_radius_cut=True, threads=2, verify=True)
        assert sol_sc is not None and stats_sc.verify_passed
        assert stats_sc.n_thin_traversed >= 0
        assert stats_sc.n_eft_ir_calls >= 0
        assert stats_sc.n_ambiguous_radius_kept >= 0
        assert stats_sc.n_ambiguous_radius_thin >= 0
        sol_sc.close()
        sol_full.close()


# =========================================================================
# 5. Streaming Callback (`on_region` -> `empqp_solve_stream`)
# =========================================================================


def test_solve_stream_on_region_full_early_stop_and_exception() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        sol_ref, _ = prob.solve(threads=1, verify=True)
        assert sol_ref is not None
        with sol_ref:
            # 5a) Full traversal + retain RegionViews after solve() returns (verifies deep copy!)
            collected: list[RegionView] = []
            sol_none, st = prob.solve(threads=1, on_region=lambda rv: collected.append(rv))
            assert sol_none is None
            assert st.solve_status == SolveStatus.SOLVED
            assert st.n_regions == sol_ref.num_regions
            assert len(collected) == sol_ref.num_regions

            for idx, rv in enumerate(collected):
                assert isinstance(rv, RegionView)
                assert rv.region_idx == idx
                assert rv.cheb_radius_norm >= 1e-7
                assert isinstance(rv.flags, RegionFlags)
                assert rv.a_orig.ndim == 2 and rv.a_orig.shape[1] == prob.p
                assert rv.b_orig.shape == (rv.a_orig.shape[0],)
                assert rv.cheb_center_orig.shape == (prob.p,)
                assert rv.f_z is not None and rv.f_z.shape == (prob.n, prob.p)
                assert rv.g_z is not None and rv.g_z.shape == (prob.n,)
                # Check center strictly satisfies its own halfspaces
                assert bool(np.all(rv.a_orig @ rv.cheb_center_orig <= rv.b_orig + 1e-9))

            # 5b) Stream with compute_primal_laws=False -> f_z and g_z are None
            seen_no_law: list[RegionView] = []
            _, st_nl = prob.solve(
                threads=1, compute_primal_laws=False, on_region=lambda rv: seen_no_law.append(rv)
            )
            assert st_nl.solve_status == SolveStatus.SOLVED
            assert len(seen_no_law) == sol_ref.num_regions
            assert all(rv.f_z is None and rv.g_z is None for rv in seen_no_law)

            # 5c) Returning False cleanly stops early
            early: list[int] = []

            def stop_at_3(rv: RegionView) -> bool:
                early.append(rv.region_idx)
                return len(early) < 3

            sol_e, st_e = prob.solve(threads=1, on_region=stop_at_3)
            assert sol_e is None
            assert len(early) == 3
            assert st_e.n_regions == 3
            assert st_e.solve_status == SolveStatus.REGION_LIMIT
            assert "stopped by callback" in st_e.status_reason

            # 5d) Python exception in callback propagates faithfully
            class _CustomStreamAbort(RuntimeError):
                pass

            def boom(rv: RegionView) -> None:
                if rv.region_idx >= 1:
                    raise _CustomStreamAbort("callback-boom-42")

            with pytest.raises(_CustomStreamAbort, match="callback-boom-42"):
                prob.solve(threads=1, on_region=boom)

            # Non-callable on_region -> TypeError
            with pytest.raises(TypeError):
                prob.solve(on_region=123)  # type: ignore[arg-type]


# =========================================================================
# 6. Solution Direct Geometry Reads & viz.py Zero-Temp-File Verification
# =========================================================================


def test_solution_direct_geometry_and_viz_zero_tempfiles(monkeypatch: pytest.MonkeyPatch) -> None:
    mpc = _make_double_integrator_mpc(horizon=4)
    with mpc.to_problem() as prob:
        sol, stats = prob.solve(threads=2, verify=True, compute_value_fn=True)
        assert sol is not None and stats.verify_passed
        with sol:
            tc, ts, rmin = sol.domain_normalization()
            lb_mpc, ub_mpc = mpc.bounds
            np.testing.assert_allclose(tc - ts, lb_mpc, atol=1e-12)
            np.testing.assert_allclose(tc + ts, ub_mpc, atol=1e-12)
            assert np.isclose(rmin, 1e-7)

            geom = sol.geometry_arrays()
            assert isinstance(geom, SolutionGeometry)
            assert (geom.n, geom.m, geom.p, geom.ny, geom.n_halfspaces) == sol.dims
            assert geom.n_regions == sol.num_regions
            assert geom.offsets.shape == (sol.num_regions + 1,)
            assert int(geom.offsets[0]) == 0 and int(geom.offsets[-1]) == sol.num_halfspaces
            assert geom.a_reg.shape == (sol.num_halfspaces, sol.p)
            assert geom.b_reg.shape == (sol.num_halfspaces,)
            assert geom.cheb_centers.shape == (sol.num_regions, sol.p)
            assert geom.cheb_radii_norm.shape == (sol.num_regions,)
            assert geom.region_flags.shape == (sol.num_regions,)
            np.testing.assert_array_equal(geom.theta_center, tc)
            np.testing.assert_array_equal(geom.theta_scale, ts)

            # Per-region getters must match bulk geometry arrays bit-for-bit
            for r in range(sol.num_regions):
                s = int(geom.offsets[r])
                e = int(geom.offsets[r + 1])
                A_r, b_r = sol.region_halfspaces(r)
                np.testing.assert_array_equal(A_r, geom.a_reg[s:e])
                np.testing.assert_array_equal(b_r, geom.b_reg[s:e])

                c_r, rad_r = sol.region_cheb_ball(r)
                np.testing.assert_array_equal(c_r, geom.cheb_centers[r])
                assert rad_r == float(geom.cheb_radii_norm[r])
                assert rad_r >= rmin - 1e-15

                act_r = sol.region_active_set(r)
                assert act_r.dtype == np.uint32 and act_r.ndim == 1
                assert bool(np.all(act_r < sol.m))

                flg_r = sol.region_flags(r)
                assert isinstance(flg_r, RegionFlags)
                assert int(flg_r) == int(geom.region_flags[r])

            # Monkeypatch tempfile.TemporaryDirectory AND sol.save to prove viz.py does ZERO disk I/O!
            def _forbid_tempdir(*args, **kwargs):  # type: ignore[no-untyped-def]
                raise AssertionError("viz.py must not create TemporaryDirectory for in-memory Solution!")

            def _forbid_save(*args, **kwargs):  # type: ignore[no-untyped-def]
                raise AssertionError("viz.py must not call sol.save() for in-memory Solution!")

            monkeypatch.setattr(tempfile, "TemporaryDirectory", _forbid_tempdir)
            monkeypatch.setattr(sol, "save", _forbid_save)

            polys = empqp.region_polygons_2d(sol)
            assert len(polys) == sol.num_regions

            if _HAS_MPL:
                import matplotlib  # type: ignore[import-not-found]

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt  # type: ignore[import-not-found]

                fig1, _ = empqp.plot_regions(sol)
                fig2, _ = empqp.plot_control_law(sol, output_index=0, grid_res=25)
                fig3, _ = empqp.plot_control_surface_3d(sol, output_index=0)
                fig4, _ = empqp.plot_value_surface_3d(sol, subdivide=2)
                for f in (fig1, fig2, fig3, fig4):
                    plt.close(f)


# =========================================================================
# 7. VerifyReport.fail_reasons & fair_audit (Tier-A + Tier-B)
# =========================================================================


def test_verify_fail_reasons_and_fair_audit() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        sol_full, _ = prob.solve(threads=2)
        sol_coarse, _ = prob.solve(radius=0.6, threads=2)
        assert sol_full is not None and sol_coarse is not None
        with sol_full, sol_coarse:
            # Passing verify_ex has empty fail_reasons
            rep_ok = prob.verify(sol_full, threads=2, timeout_s=15.0)
            assert rep_ok.passed
            assert rep_ok.status == VerifyStatus.PASS
            assert rep_ok.fail_reasons == ()

            # Verify sol_full against a perturbed problem -> guaranteed failure with populated fail_reasons
            with Problem.from_dense(
                H=np.array([[3.0, 0.6, -0.2], [0.6, 2.5, 0.4], [-0.2, 0.4, 2.0]]),
                c=np.array([0.8, -0.7, 0.4]),  # perturbed linear term -> KKT mismatch
                F=np.array([[-2.2, 0.3], [0.4, -2.0], [-0.5, -0.6]]),
                A=np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, -1.0],
                        [1.0, 1.0, 0.5],
                    ]
                ),
                b=np.array([1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.1]),
                S=np.array([[0.0, 0.0]] * 6 + [[0.15, -0.10]]),
                A_eq=np.array([[0.5, -0.5, 1.0]]),
                b_eq=np.array([0.0]),
                S_eq=np.array([[0.2, 0.1]]),
                lb_th=np.array([-1.5, -1.5]),
                ub_th=np.array([1.5, 1.5]),
                G_th=np.array([[1.0, 1.0], [-1.0, -1.0]]),
                h_th=np.array([2.0, 2.0]),
            ) as prob_perturbed:
                rep_fail = sol_full.verify(prob_perturbed, threads=2, timeout_s=15.0)
                assert not rep_fail.passed
                assert rep_fail.status != VerifyStatus.PASS
                assert isinstance(rep_fail.fail_reasons, tuple)
                assert len(rep_fail.fail_reasons) >= 1
                assert all(isinstance(r, str) and len(r) > 0 for r in rep_fail.fail_reasons)

            # Fair audit without external solution self-audits sol_full (+ Tier-B)
            aud_self = prob.fair_audit(sol_full, tier_b=True)
            assert isinstance(aud_self, FairAuditReport)
            assert aud_self.n_emp_ge_1e7 == sol_full.num_regions
            assert aud_self.n_certified_witnesses > 0
            assert aud_self.strict_status == AuditStatus.PASS
            assert aud_self.relaxed_status == AuditStatus.PASS
            assert aud_self.n_ext == sol_full.num_regions
            assert aud_self.missed_total == 0
            assert aud_self.has_tier_b is True
            assert aud_self.is_strictly_convex is True
            assert aud_self.n_distinct_laws_gt_1e6 > 0
            assert aud_self.runtime_secs >= 0.0

            # Fair audit comparing complete solution against itself -> PASS, 0 missed
            aud_pass = fair_audit(prob, sol_full, sol_full, tier_b=True)
            assert aud_pass.strict_status == AuditStatus.PASS
            assert aud_pass.relaxed_status == AuditStatus.PASS
            assert aud_pass.missed_total == 0
            assert aud_pass.n_ext == sol_full.num_regions
            assert aud_pass.has_tier_b is True

            # Fair audit catching missing regions in coarse external solution
            aud_coarse = prob.fair_audit(sol_full, sol_coarse, tier_b=False)
            assert aud_coarse.has_tier_b is False
            assert aud_coarse.n_ext == sol_coarse.num_regions
            assert aud_coarse.missed_total > 0
            assert aud_coarse.strict_status == AuditStatus.FAIL

    # Pure mpLP with tier_b=True must skip Tier-B safely without error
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
    ) as lp:
        sol_lp, _ = lp.solve(threads=1)
        assert sol_lp is not None
        with sol_lp:
            aud_lp = lp.fair_audit(sol_lp, sol_lp, tier_b=True)
            assert aud_lp.has_tier_b is False
            assert aud_lp.is_strictly_convex is False
            assert aud_lp.strict_status == AuditStatus.PASS


# =========================================================================
# 8. Evaluator Index Modes, Memory Report & WCET Bounds
# =========================================================================


def test_evaluator_index_modes_memory_report_and_wcet_bounds() -> None:
    rng = np.random.default_rng(20261229)
    with _make_dense_qp(with_output_map=False) as prob:
        sol, _ = prob.solve(threads=2, verify=True)
        assert sol is not None
        with sol:
            pts = rng.uniform(-1.3, 1.3, size=(200, 2))
            pts = pts[np.abs(pts[:, 0] + pts[:, 1]) <= 1.9][:64]

            ref_z: np.ndarray | None = None
            cases = [
                (IndexMode.PARETO_SLIM, "pareto-slim"),
                (IndexMode.MAX_SPEED, "max-speed"),
                (IndexMode.TONDEL_OHDD, "tondel"),
                (IndexMode.ULTRA_SLIM, "ultra-slim"),
            ]
            for expected_mode, alias in cases:
                for mode_arg in (expected_mode, alias):
                    with sol.evaluator(
                        problem=prob,
                        fallback=FallbackPolicy.EXPLICIT_ONLY,
                        precision=EvalPrecision.ADAPTIVE_EFT_106,
                        index_mode=mode_arg,
                        tol=1e-7,
                        threads=2,
                    ) as ev:
                        res = ev.eval_batch(pts, threads=2, return_jacobian=True)
                        assert np.all(res.status == int(EvalStatus.HIT_EXPLICIT))
                        if ref_z is None:
                            ref_z = res.z.copy()
                        else:
                            np.testing.assert_allclose(res.z, ref_z, atol=1e-12)

                        mem = ev.memory_report()
                        assert isinstance(mem, EvaluatorMemoryReport)
                        assert mem.total_bytes > 0
                        assert mem.bytes_per_region > 0.0

                        wcet = ev.wcet_bounds()
                        assert isinstance(wcet, EvaluatorWcetBounds)
                        assert wcet.index_mode == expected_mode
                        assert wcet.n_regions == sol.num_regions
                        assert (wcet.n, wcet.m, wcet.p) == (sol.n, sol.m, sol.p)

            with pytest.raises(ValueError, match="index_mode"):
                Evaluator(sol, index_mode="nonexistent-mode")


# =========================================================================
# 9. CertifiedActiveSetTree
# =========================================================================


def test_certified_active_set_tree_build_single_batch_and_parity() -> None:
    rng = np.random.default_rng(10101)
    mpc = _make_double_integrator_mpc(horizon=3)
    with mpc.to_problem() as prob:
        sol, _ = prob.solve(threads=2, verify=True)
        assert sol is not None
        with sol, prob.online_solver() as online:
            for allow_oblique in (True, False):
                with prob.build_cert_tree(
                    target_max_iters=6,
                    max_depth=10,
                    allow_oblique_splits=allow_oblique,
                    threads=2,
                ) as tree:
                    assert isinstance(tree, CertifiedActiveSetTree)
                    assert tree.dims == (prob.n, prob.m, prob.p)
                    assert (tree.n, tree.m, tree.p) == tree.dims

                    rep = tree.report()
                    assert isinstance(rep, CertTreeReport)
                    assert rep.total_leaves >= 1
                    assert rep.certified_leaves <= rep.total_leaves
                    assert rep.unique_factors >= 1
                    assert rep.memory_bytes > 0
                    assert rep.build_secs >= 0.0

                    # Sample feasible interior points
                    pts = rng.uniform([-2.0, -1.0], [2.0, 1.0], size=(48, 2))
                    on_batch = online.solve_batch(pts, threads=2)
                    feas = on_batch.status == int(OnlineStatus.OPTIMAL)
                    pts_ok = pts[feas]
                    assert len(pts_ok) >= 20

                    # Single query parity
                    r0 = tree.eval_single(pts_ok[0])
                    assert isinstance(r0, CertSingleResult)
                    assert r0.ok
                    assert r0.kkt_res < 1e-7
                    assert r0.actual_flops > 0
                    np.testing.assert_allclose(r0.z, on_batch.z[feas][0], atol=1e-9)

                    # Batch query parity + pre-allocated z_out
                    z_pre = np.empty((len(pts_ok), tree.n), dtype=np.float64)
                    b_res = tree.eval_batch(pts_ok, threads=2, z_out=z_pre)
                    assert isinstance(b_res, CertBatchResult)
                    assert b_res.z is z_pre
                    assert b_res.n_queries == len(pts_ok)
                    assert b_res.n_ok == len(pts_ok)
                    assert b_res.max_kkt_res < 1e-7
                    np.testing.assert_allclose(b_res.z, on_batch.z[feas], atol=1e-9)

                    # Empty batch
                    empty = tree.eval_batch(np.empty((0, tree.p), dtype=np.float64))
                    assert empty.z.shape == (0, tree.n)
                    assert empty.n_queries == 0

                # Closed handle guard
                with pytest.raises(EmpqpError) as exc_closed:
                    tree.report()
                assert exc_closed.value.code == ErrorCode.NULL


# =========================================================================
# 10. HybridEvaluator (Single, Batch, Trajectory, Top-K Rankings, Memory)
# =========================================================================


def test_hybrid_evaluator_rankings_single_batch_and_trajectory() -> None:
    mpc = _make_double_integrator_mpc(horizon=4)
    with mpc.to_problem() as prob:
        sol, _ = prob.solve(threads=2, verify=True)
        assert sol is not None
        assert sol.num_regions >= 20
        with sol, prob.online_solver() as online:
            top_k = 8
            for ranking in (
                TopKRanking.CROSS_EXACT,
                "cross-zero-lp",
                "exact-cheb",
                "stored-radius",
            ):
                with sol.hybrid_evaluator(
                    prob,
                    top_k=top_k,
                    ranking=ranking,
                    precision=EvalPrecision.ADAPTIVE_EFT_106,
                ) as hyb:
                    assert isinstance(hyb, HybridEvaluator)
                    assert hyb.dims == (sol.n, sol.m, sol.p, top_k)
                    assert (hyb.n, hyb.m, hyb.p, hyb.top_k) == hyb.dims

                    mem = hyb.memory_report()
                    assert isinstance(mem, HybridMemoryReport)
                    assert mem.top_k_regions == top_k
                    assert mem.total_table_bytes > 0

                    # Smooth closed-loop-like trajectory inside feasible region
                    ts = np.linspace(0.0, 2.0 * np.pi, 40)
                    traj = np.column_stack([1.5 * np.cos(ts), 0.7 * np.sin(ts)])
                    ref_on = online.solve_batch(traj, threads=2)
                    assert np.all(ref_on.status == int(OnlineStatus.OPTIMAL))

                    # Single
                    s0 = hyb.eval_single(traj[0])
                    assert isinstance(s0, HybridSingleResult)
                    assert isinstance(s0.path, HybridPath)
                    assert s0.status in (EvalStatus.HIT_EXPLICIT, EvalStatus.HIT_ONLINE_FALLBACK)
                    assert s0.kkt_residual < 1e-7
                    np.testing.assert_allclose(s0.z, ref_on.z[0], atol=1e-9)

                    # Parallel batch
                    b_res = hyb.eval_batch(traj, threads=2)
                    assert isinstance(b_res, HybridBatchResult)
                    assert b_res.n_queries == len(traj)
                    assert b_res.z.shape == (len(traj), sol.n)
                    assert b_res.paths.shape == (len(traj),)
                    assert b_res.region_ids.shape == (len(traj),)
                    assert b_res.iterations.shape == (len(traj),)
                    np.testing.assert_allclose(b_res.z, ref_on.z, atol=1e-9)
                    assert (
                        b_res.n_explicit_hits + b_res.n_warm_starts + b_res.n_cold_fallbacks
                        == len(traj)
                    )
                    assert 0.0 <= b_res.explicit_hit_rate <= 1.0
                    assert b_res.mean_iterations >= 0.0
                    assert b_res.max_iterations >= 0

                    # Sequential trajectory with warm-start chaining
                    t_res = hyb.eval_trajectory(traj)
                    assert isinstance(t_res, HybridBatchResult)
                    np.testing.assert_allclose(t_res.z, ref_on.z, atol=1e-9)
                    assert (
                        t_res.n_explicit_hits + t_res.n_warm_starts + t_res.n_cold_fallbacks
                        == len(traj)
                    )

                    # Empty batch & trajectory
                    e_b = hyb.eval_batch([])
                    e_t = hyb.eval_trajectory(np.empty((0, sol.p), dtype=np.float64))
                    assert e_b.n_queries == 0 and e_b.explicit_hit_rate == 0.0
                    assert e_t.n_queries == 0 and e_t.mean_iterations == 0.0

                with pytest.raises(EmpqpError) as exc_closed:
                    hyb.memory_report()
                assert exc_closed.value.code == ErrorCode.NULL

            with pytest.raises(ValueError, match="ranking"):
                sol.hybrid_evaluator(prob, top_k=4, ranking="bad-ranking")


# =========================================================================
# 11. OnlineSolver.solve_batch (Threads, Jacobian FD, Active Sets, Infeasible)
# =========================================================================


def test_online_solver_solve_batch_jacobian_active_sets_and_infeasible() -> None:
    rng = np.random.default_rng(20261230)
    with _make_dense_qp(with_output_map=False) as prob:
        sol, _ = prob.solve(threads=2, verify=True)
        assert sol is not None
        with sol, sol.evaluator() as ev, prob.online_solver() as online:
            assert online.m == prob.m
            pts = rng.uniform(-1.3, 1.3, size=(200, 2))
            pts = pts[np.abs(pts[:, 0] + pts[:, 1]) <= 1.9][:80]

            res = online.solve_batch(
                pts,
                threads=2,
                return_objective=True,
                return_status=True,
                return_kkt=True,
                return_iters=True,
                return_jacobian=True,
                return_active_sets=True,
            )
            assert isinstance(res, OnlineBatchResult)
            assert res.z.shape == (80, prob.n)
            assert res.objective.shape == (80,)
            assert res.status.shape == (80,)
            assert res.kkt_residual.shape == (80,)
            assert res.iterations.shape == (80,)
            assert res.fz_jacobian.shape == (80, prob.n, prob.p)
            assert res.active_mask.shape == (80, prob.m)
            assert res.active_mask.dtype == np.bool_
            assert np.all(res.status == int(OnlineStatus.OPTIMAL))
            assert float(np.max(res.kkt_residual)) < 1e-8

            ev_ref = ev.eval_batch(pts, threads=2, return_jacobian=True)
            np.testing.assert_allclose(res.z, ev_ref.z, atol=1e-10)

            # Check active_sets and finite-difference Jacobian at strictly interior points
            act_sets = res.active_sets
            assert act_sets is not None and len(act_sets) == 80
            eps = 1e-6
            fd_checked = 0
            for q in range(40):
                rid = int(ev_ref.region_ids[q])
                th = pts[q]
                # Ensure point is strictly inside its region for FD and unique active set
                A_r, b_r = sol.region_halfspaces(rid)
                norms = np.maximum(1.0, np.linalg.norm(A_r, axis=1))
                margin = float(np.min((b_r - A_r @ th) / norms))
                if margin < 1e-3:
                    continue

                # Active mask matches solution region active set (inequality indices)
                sol_act = set(int(i) for i in sol.region_active_set(rid))
                on_act = set(int(i) for i in act_sets[q])
                assert on_act == sol_act

                # Central finite difference vs online KKT Jacobian
                fd = np.zeros((prob.n, prob.p), dtype=np.float64)
                for j in range(prob.p):
                    tp = th.copy()
                    tm = th.copy()
                    tp[j] += eps
                    tm[j] -= eps
                    fd[:, j] = (online.solve(tp).z - online.solve(tm).z) / (2.0 * eps)
                np.testing.assert_allclose(res.fz_jacobian[q], fd, atol=1e-6, rtol=1e-5)
                np.testing.assert_allclose(res.fz_jacobian[q], ev_ref.fz_jacobian[q], atol=1e-9)
                fd_checked += 1
            assert fd_checked >= 15

            # Empty batch
            empty = online.solve_batch([], return_jacobian=True, return_active_sets=True)
            assert empty.z.shape == (0, prob.n)
            assert empty.fz_jacobian.shape == (0, prob.n, prob.p)
            assert empty.active_mask.shape == (0, prob.m)
            assert empty.active_sets == []

    # Infeasible fixed-parameter queries return OnlineStatus.INFEASIBLE cleanly
    with Problem.from_dense(
        H=np.array([[2.0]]),
        c=np.array([0.0]),
        A=np.array([[1.0], [-1.0]]),
        b=np.array([0.5, 0.5]),
        S=np.array([[-1.0], [-1.0]]),  # z <= 0.5 - theta and -z <= 0.5 - theta => infeasible when theta > 0.5
        lb_th=np.array([-1.0]),
        ub_th=np.array([2.0]),
    ) as prob_inf, prob_inf.online_solver() as on_inf:
        q_pts = np.array([[0.0], [1.2], [-0.2], [1.8]], dtype=np.float64)
        res_inf = on_inf.solve_batch(q_pts, threads=2, return_jacobian=True, return_active_sets=True)
        assert list(res_inf.status) == [
            int(OnlineStatus.OPTIMAL),
            int(OnlineStatus.INFEASIBLE),
            int(OnlineStatus.OPTIMAL),
            int(OnlineStatus.INFEASIBLE),
        ]
        # Infeasible rows have zeroed active masks and finite Jacobians
        assert not bool(res_inf.active_mask[1].any())
        assert not bool(res_inf.active_mask[3].any())


# =========================================================================
# 12. generate_c99 v1.1 Modes & LinearMpc.u0_clip_bounds / generate_c99
# =========================================================================


def test_codegen_c99_v11_fast_bst_boundary_storage_clip_and_single_header() -> None:
    mpc = _make_double_integrator_mpc(horizon=4)
    with mpc.to_problem() as prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        with sol:
            # 12a) New default is FastBst!
            gen_def = sol.generate_c99(prefix="def_ctrl")
            assert gen_def.wcet.index_mode == CodegenIndexMode.FAST_BST
            assert gen_def.wcet.fast_bst_n_unique_laws > 0
            assert gen_def.wcet.fast_bst_n_unique_laws <= sol.num_regions
            assert not gen_def.single_header

            # 12b) All boundary policies (FastBst supports auto/extrapolate/clamp_domain; strict requires tondel/bvh)
            for bpol in (
                "auto",
                "extrapolate",
                "clamp_domain",
                "clamp",
                CodegenBoundaryPolicy.EXTRAPOLATE,
                CodegenBoundaryPolicy.CLAMP_DOMAIN,
            ):
                g_b = sol.generate_c99(prefix="bpol_ctrl", u_indices=[0], boundary=bpol)
                assert g_b.wcet.index_mode == CodegenIndexMode.FAST_BST
                assert g_b.wcet.n_out == 1

            for strict_idx in ("tondel", "bvh"):
                g_strict = sol.generate_c99(
                    prefix=f"bpol_strict_{strict_idx}",
                    index=strict_idx,
                    u_indices=[0],
                    boundary="strict",
                )
                assert g_strict.wcet.n_out == 1
            with pytest.raises(EmpqpError) as exc_strict_fb:
                sol.generate_c99(index="fast_bst", u_indices=[0], boundary=CodegenBoundaryPolicy.STRICT)
            assert exc_strict_fb.value.code == ErrorCode.INVALID_ARG

            # 12c) Storage scalar f32 vs f64 (including CodegenScalar.F32 mapping cleanly!)
            g_f64 = sol.generate_c99(
                prefix="st_f64", u_indices=[0], scalar="f64", storage_scalar="f64"
            )
            g_f32 = sol.generate_c99(
                prefix="st_f32", u_indices=[0], scalar="f64", storage_scalar="f32"
            )
            g_f32_enum = sol.generate_c99(
                prefix="st_f32",
                u_indices=[0],
                scalar=CodegenScalar.F64,
                storage_scalar=CodegenScalar.F32,
            )
            g_f32_st = sol.generate_c99(
                prefix="st_f32",
                u_indices=[0],
                scalar="f64",
                storage_scalar=CodegenStorageScalar.F32,
            )
            assert g_f32.header == g_f32_enum.header == g_f32_st.header
            assert g_f32.source == g_f32_enum.source == g_f32_st.source
            assert g_f32.wcet.flash_bytes_laws < g_f64.wcet.flash_bytes_laws

            # 12d) One-sided & two-sided output_clip + clip_prune_saturated
            g_one_sided = sol.generate_c99(
                prefix="clip_1s",
                u_indices=[0, 1],
                output_clip_min=[-1.0, float("-inf")],
                output_clip_max=[float("inf"), 1.0],
            )
            assert g_one_sided.wcet.n_out == 2

            g_pruned = sol.generate_c99(
                prefix="clip_pruned",
                u_indices=[0],
                boundary="extrapolate",
                output_clip_min=[-1.0],
                output_clip_max=[1.0],
                clip_prune_saturated=True,
                law_dedup_tol=1e-9,
                fast_bst_max_nodes=100_000,
            )
            assert g_pruned.wcet.index_mode == CodegenIndexMode.FAST_BST
            assert g_pruned.wcet.fast_bst_pruned_saturated >= 0

            # 12e) inline_node_limit=0 forces table-driven loop; high limit inlines small tree
            g_tbl = sol.generate_c99(prefix="tbl_ctrl", u_indices=[0], inline_node_limit=0)
            assert g_tbl.wcet.fast_bst_is_inlined is False
            g_inl = sol.generate_c99(prefix="inl_ctrl", u_indices=[0], inline_node_limit=512)
            assert g_inl.wcet.fast_bst_is_inlined is True

            # 12f) single_header=True + write() parity with out_dir
            with tempfile.TemporaryDirectory(prefix="empqp_sh_") as td:
                dir_ffi = Path(td) / "ffi"
                dir_py = Path(td) / "py"
                g_sh = sol.generate_c99(
                    prefix="sh_ctrl",
                    u_indices=[0],
                    single_header=True,
                    out_dir=dir_ffi,
                )
                assert g_sh.single_header is True
                assert "SH_CTRL_IMPLEMENTATION" in g_sh.header
                assert "#define SH_CTRL_IMPLEMENTATION" in g_sh.source
                h_py, c_py = g_sh.write(dir_py)
                assert h_py.read_text(encoding="utf-8") == (dir_ffi / "sh_ctrl.h").read_text(encoding="utf-8")
                assert c_py.read_text(encoding="utf-8") == (dir_ffi / "sh_ctrl.c").read_text(encoding="utf-8")

            # 12g) Validation errors
            with pytest.raises(EmpqpError) as exc_nan:
                sol.generate_c99(u_indices=[0], output_clip_min=[float("nan")])
            assert exc_nan.value.code == ErrorCode.INVALID_ARG
            with pytest.raises(EmpqpError) as exc_inv:
                sol.generate_c99(u_indices=[0], output_clip_min=[2.0], output_clip_max=[1.0])
            assert exc_inv.value.code == ErrorCode.INVALID_ARG
            with pytest.raises(ValueError):
                sol.generate_c99(inline_node_limit=-2)
            with pytest.raises(ValueError):
                sol.generate_c99(law_dedup_tol=-1e-3)
            with pytest.raises(ValueError):
                sol.generate_c99(boundary="unknown")
            with pytest.raises(ValueError):
                sol.generate_c99(storage_scalar="f16")

            # 12h) LinearMpc.u0_clip_bounds & LinearMpc.generate_c99
            bnds = mpc.u0_clip_bounds()
            assert bnds is not None
            np.testing.assert_array_equal(bnds[0], [-1.0])
            np.testing.assert_array_equal(bnds[1], [1.0])

            g_mpc = mpc.generate_c99(
                sol,
                prefix="mpc_u0_ctrl",
                auto_clip_u=True,
                clip_prune_saturated=True,
            )
            assert g_mpc.wcet.n_out == mpc.n_inputs
            assert g_mpc.wcet.index_mode == CodegenIndexMode.FAST_BST

    # Unbounded and one-sided MPC u0_clip_bounds
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]])
    Bd = np.array([[0.125], [0.5]])
    mpc_unb = LinearMpc.from_state_space(
        Ad, Bd, np.eye(2), np.array([[0.1]]), N=2, x_domain_min=[-1.0, -1.0], x_domain_max=[1.0, 1.0]
    )
    assert mpc_unb.u0_clip_bounds() is None

    mpc_1s = LinearMpc.from_state_space(
        Ad, Bd, np.eye(2), np.array([[0.1]]), N=2, u_min=-0.5, x_domain_min=[-1.0, -1.0], x_domain_max=[1.0, 1.0]
    )
    b1s = mpc_1s.u0_clip_bounds()
    assert b1s is not None
    assert float(b1s[0][0]) == -0.5 and math.isinf(float(b1s[1][0])) and float(b1s[1][0]) > 0.0


# =========================================================================
# 13. Pure-Stdlib Isolation Test for v1.1 APIs (Zero NumPy Required)
# =========================================================================


def test_v11_apis_pure_stdlib_without_numpy() -> None:
    script = """
import importlib.abc, sys, tempfile
from pathlib import Path
BLOCKED = ("numpy", "matplotlib", "torch")
class F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(name)
        return None
sys.meta_path.insert(0, F())
sys.path.insert(0, sys.argv[1])
import empqp
assert empqp._ffi.np is None
assert empqp.abi_version() == empqp.ABI_VERSION_1_1

with empqp.Problem.from_dense(
    H=[[2.0, 0.0], [0.0, 2.0]], c=[0.0, 0.0], F=[[-1.0, 0.0], [0.0, -1.0]],
    A=[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], b=[0.5, 0.5, 0.5, 0.5],
    lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0],
) as prob:
    with tempfile.TemporaryDirectory() as td:
        pfile = Path(td) / "p.mpqpbin"
        prob.save(pfile)
        with empqp.Problem.load(pfile) as prob2:
            assert prob2.dims == prob.dims

    _, lip = prob.solve(sink_mode=empqp.SinkMode.LIPSCHITZ)
    assert lip.lipschitz_spectral_norm > 0.0
    assert isinstance(lip.lipschitz_worst_center, list)
    assert isinstance(lip.lipschitz_worst_active_set, list)

    seen = []
    _, st_s = prob.solve(on_region=lambda rv: seen.append(rv.region_idx))
    assert st_s.solve_status == empqp.SolveStatus.SOLVED and len(seen) > 0

    sol, stats = prob.solve(verify=True)
    assert sol is not None and stats.verify_passed
    with sol:
        tc, ts, rmin = sol.domain_normalization()
        assert len(tc) == 2 and len(ts) == 2 and rmin > 0
        A0, b0 = sol.region_halfspaces(0)
        c0, rad0 = sol.region_cheb_ball(0)
        act0 = sol.region_active_set(0)
        flg0 = sol.region_flags(0)
        g = sol.geometry_arrays()
        assert g.n_regions == sol.num_regions and len(g.offsets) == sol.num_regions + 1

        rep = prob.verify(sol, timeout_s=10.0)
        assert rep.passed and rep.fail_reasons == ()
        aud = empqp.fair_audit(prob, sol, sol, tier_b=True)
        assert aud.strict_status == empqp.AuditStatus.PASS

        with sol.evaluator(index_mode="tondel") as ev:
            assert ev.memory_report().total_bytes > 0
            assert ev.wcet_bounds().index_mode == empqp.IndexMode.TONDEL_OHDD

        with prob.build_cert_tree(threads=1) as ct:
            assert ct.report().total_leaves >= 1
            r1 = ct.eval_single([0.1, -0.1])
            rb = ct.eval_batch([[0.1, -0.1], [-0.2, 0.2]], threads=1)
            assert r1.ok and rb.n_ok == 2

        with sol.hybrid_evaluator(prob, top_k=2, ranking="cross-exact") as hyb:
            assert hyb.memory_report().total_table_bytes > 0
            hs = hyb.eval_single([0.1, -0.1])
            hb = hyb.eval_batch([[0.1, -0.1], [0.8, 0.8]])
            ht = hyb.eval_trajectory([[0.1, -0.1], [0.2, -0.2]])
            assert hs.kkt_residual < 1e-7 and hb.n_queries == 2 and ht.n_queries == 2

        with prob.online_solver() as on:
            ob = on.solve_batch([[0.1, -0.1], [0.8, 0.8]], return_jacobian=True, return_active_sets=True)
            assert len(ob.z) == 2 and len(ob.active_sets) == 2

        cg = sol.generate_c99(prefix="std_fast", single_header=True)
        assert cg.wcet.index_mode == empqp.CodegenIndexMode.FAST_BST
        assert cg.single_header is True
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(_PKG_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"pure-stdlib v1.1 failed:\n{proc.stderr}"
    assert "Exception ignored" not in proc.stderr


# =========================================================================
# 14. Adversarial Review Regressions (B1, M1-M4, m1-m4, S1)
# =========================================================================


def test_cross_handle_type_confusion_rejected_with_typeerror() -> None:
    """Passing Problem where Solution is expected (or vice versa) must never segfault or recurse."""
    with _make_dense_qp(with_output_map=False) as prob:
        sol, _ = prob.solve(threads=1)
        assert sol is not None
        with sol:
            with pytest.raises(TypeError):
                HybridEvaluator(prob, sol, top_k=2)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                HybridEvaluator(sol, sol, top_k=2)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                empqp.OnlineSolver(sol)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                CertifiedActiveSetTree(sol)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Evaluator(prob, problem=sol)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Evaluator(sol, problem=sol)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.evaluator(problem=sol)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.hybrid_evaluator(sol, top_k=2)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                prob.verify(prob)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.verify(sol)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                prob.fair_audit(prob)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                prob.fair_audit(sol, ext_solution=prob)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                fair_audit(prob, prob)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                fair_audit(sol, sol)  # type: ignore[arg-type]

            if _HAS_TORCH:
                import torch  # type: ignore[import-not-found]

                with pytest.raises(TypeError):
                    empqp.QpLayer(prob)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    empqp.QpLayer(sol, problem=sol)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    empqp.torch_eval(prob, torch.zeros(prob.p, dtype=torch.float64))  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    empqp.QpLayer(sol, threads=-1)
                with pytest.raises(ValueError):
                    empqp.torch_eval(sol, torch.zeros(prob.p, dtype=torch.float64), threads=-1)


def test_cross_enum_collision_and_numeric_bounds_and_numpy_index_scalars() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        # Cross-IntEnum mismatches must raise TypeError (never silently collide on raw int value)
        with pytest.raises(TypeError):
            prob.solve(sink_mode=IndexMode.MAX_SPEED)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            prob.solve(threads=SinkMode.COUNT_ONLY)  # type: ignore[arg-type]

        sol, _ = prob.solve(threads=np.uint32(1))
        assert sol is not None
        with sol:
            with pytest.raises(TypeError):
                Evaluator(sol, index_mode=SinkMode.COUNT_ONLY)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Evaluator(sol, fallback=EvalPrecision.FAST_53)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Evaluator(sol, precision=FallbackPolicy.ONLINE)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.hybrid_evaluator(prob, top_k=2, ranking=IndexMode.MAX_SPEED)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.hybrid_evaluator(prob, top_k=2, precision=TopKRanking.EXACT_CHEB)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.generate_c99(index=IndexMode.TONDEL_OHDD)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.generate_c99(boundary=SinkMode.BOUNDARY)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.generate_c99(scalar=IndexMode.MAX_SPEED)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                sol.generate_c99(storage_scalar=IndexMode.MAX_SPEED)  # type: ignore[arg-type]

            # inline_node_limit=-1 and negative/non-finite Evaluator tol rejected
            with pytest.raises(ValueError):
                sol.generate_c99(inline_node_limit=-1)
            for bad_tol in (-1.0, -1e-9, float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValueError):
                    Evaluator(sol, tol=bad_tol)
            # tol == 0.0 remains accepted (default 1e-7)
            with Evaluator(sol, tol=0.0) as ev_zero_tol:
                r = ev_zero_tol.eval_batch(np.array([[0.1, -0.1]], dtype=np.float64))
                rid_np = r.region_ids[0]
                assert isinstance(rid_np, np.uint32)
                # NumPy integer scalars accepted directly by all index getters
                fz, gz = sol.region_law(rid_np)
                assert fz.shape == (sol.n, sol.p) and gz.shape == (sol.n,)
                a_r, b_r = sol.region_halfspaces(rid_np)
                assert a_r.shape[1] == sol.p and b_r.shape == (a_r.shape[0],)
                c_r, rad_r = sol.region_cheb_ball(np.int64(int(rid_np)))
                assert c_r.shape == (sol.p,) and rad_r > 0.0
                _ = sol.region_active_set(rid_np)
                _ = sol.region_flags(rid_np)

            # GeneratedC99 read-only metadata fields (S1)
            g_meta = sol.generate_c99(
                prefix="meta_ctrl",
                scalar="f64",
                storage_scalar="f32",
                boundary="clamp_domain",
                single_header=True,
            )
            assert g_meta.scalar == CodegenScalar.F64
            assert g_meta.storage_scalar == CodegenStorageScalar.F32
            assert g_meta.boundary_policy == CodegenBoundaryPolicy.CLAMP_DOMAIN
            assert g_meta.single_header is True


def test_unconstrained_qp_m_zero_lipschitz_stream_and_online_batch() -> None:
    """Unconstrained strictly convex QP (m == 0) across Lipschitz, stream, and online batch."""
    with Problem.from_dense(
        H=np.eye(2, dtype=np.float64),
        c=np.zeros(2, dtype=np.float64),
        F=-np.eye(2, dtype=np.float64),
        lb_th=np.array([-1.0, -1.0], dtype=np.float64),
        ub_th=np.array([1.0, 1.0], dtype=np.float64),
    ) as prob:
        assert prob.m == 0

        sol_none, lip = prob.solve(sink_mode=SinkMode.LIPSCHITZ, threads=1)
        assert sol_none is None
        assert lip.solve_status == SolveStatus.SOLVED
        assert lip.n_regions == 1
        assert np.isclose(lip.lipschitz_spectral_norm, 1.0, atol=1e-12)
        assert lip.lipschitz_worst_region == 0
        assert lip.lipschitz_worst_center is not None
        assert lip.lipschitz_worst_active_set is not None
        assert isinstance(lip.lipschitz_worst_active_set, np.ndarray)
        assert lip.lipschitz_worst_active_set.shape == (0,)

        views: list[RegionView] = []
        _, st_s = prob.solve(threads=1, on_region=lambda rv: views.append(rv))
        assert st_s.solve_status == SolveStatus.SOLVED and len(views) == 1
        assert views[0].active_set.shape == (0,)
        assert views[0].f_z is not None
        np.testing.assert_allclose(views[0].f_z, np.eye(2), atol=1e-12)

        with prob.online_solver() as on:
            assert on.m == 0
            pts = np.array([[0.2, -0.3], [-0.4, 0.5]], dtype=np.float64)
            ob = on.solve_batch(pts, threads=2, return_jacobian=True, return_active_sets=True)
            np.testing.assert_allclose(ob.z, pts, atol=1e-12)
            assert ob.active_mask is not None
            assert ob.active_mask.shape == (2, 0) and ob.active_mask.dtype == np.bool_
            assert ob.active_sets is not None and all(len(a) == 0 for a in ob.active_sets)
            np.testing.assert_allclose(ob.fz_jacobian[0], np.eye(2), atol=1e-12)


def test_on_region_multithreaded_numpy_bool_stop_and_option_conflicts() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        sol_ref, _ = prob.solve(threads=2)
        assert sol_ref is not None
        n_expected = sol_ref.num_regions
        sol_ref.close()

        # Multi-threaded stream (threads=4) returning explicit True continues to completion
        seen_mt: list[int] = []

        def keep_going(rv: RegionView) -> bool:
            seen_mt.append(rv.region_idx)
            return True

        _, st_mt = prob.solve(threads=4, on_region=keep_going)
        assert st_mt.solve_status == SolveStatus.SOLVED
        assert len(seen_mt) == n_expected

        # Returning np.bool_(False) cleanly stops early (M2)
        seen_np_stop: list[int] = []

        def stop_with_np_bool(rv: RegionView) -> np.bool_:
            seen_np_stop.append(rv.region_idx)
            return np.bool_(len(seen_np_stop) < 2)

        _, st_np = prob.solve(threads=1, on_region=stop_with_np_bool)
        assert len(seen_np_stop) == 2
        assert st_np.n_regions == 2
        assert st_np.solve_status == SolveStatus.REGION_LIMIT

        # Conflicting options rejected cleanly
        with pytest.raises(EmpqpError) as exc_sink:
            prob.solve(sink_mode=SinkMode.COUNT_ONLY, on_region=lambda rv: None)
        assert exc_sink.value.code == ErrorCode.INVALID_ARG
        with pytest.raises(EmpqpError) as exc_ver:
            prob.solve(verify=True, on_region=lambda rv: None)
        assert exc_ver.value.code == ErrorCode.INVALID_ARG
        with pytest.raises(EmpqpError) as exc_duals:
            prob.solve(compute_duals=True, on_region=lambda rv: None)
        assert exc_duals.value.code == ErrorCode.INVALID_ARG
        with pytest.raises(EmpqpError) as exc_vfn:
            prob.solve(compute_value_fn=True, on_region=lambda rv: None)
        assert exc_vfn.value.code == ErrorCode.INVALID_ARG
        with pytest.raises(ValueError, match="lipschitz_rows"):
            prob.solve(lipschitz_rows=[0], on_region=lambda rv: None)


@pytest.mark.skipif(not _HAS_MPL, reason="matplotlib not installed")
def test_viz_plot_regions_geometry_only_vector_ok_grid_fallback_raises() -> None:
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    mpc = _make_double_integrator_mpc(horizon=4)
    with mpc.to_problem() as prob:
        for kw in (
            dict(sink_mode=SinkMode.BOUNDARY, threads=2),
            dict(sink_mode=SinkMode.FULL, compute_primal_laws=False, threads=2),
        ):
            sol_geom, _ = prob.solve(**kw)
            assert sol_geom is not None and not sol_geom.has_primal_laws
            with sol_geom:
                # Exact vector rendering succeeds without primal laws!
                fig, _ = empqp.plot_regions(sol_geom, max_polygons=1000)
                plt.close(fig)

                # Grid fallback must raise clear ValueError (and emit zero UserWarning under -W error!)
                with pytest.raises(ValueError, match="has_primal_laws"):
                    empqp.plot_regions(sol_geom, max_polygons=1, grid_res=20)


def test_mpc_generate_c99_generator_u_indices_and_dimension_validation() -> None:
    mpc = _make_double_integrator_mpc(horizon=4)
    with mpc.to_problem() as prob:
        sol, _ = prob.solve(threads=2)
        assert sol is not None
        with sol:
            # Generator u_indices must NOT be exhausted by auto_clip_u=True (M3)
            gen = mpc.generate_c99(
                sol,
                prefix="gen_iter_ctrl",
                u_indices=(i for i in range(1)),
                auto_clip_u=True,
            )
            assert gen.wcet.n_out == 1
            assert gen.wcet.index_mode == CodegenIndexMode.FAST_BST

            # Passing a Problem instead of Solution -> TypeError
            with pytest.raises(TypeError):
                mpc.generate_c99(prob)  # type: ignore[arg-type]

            # Out-of-range u_indices -> ValueError
            with pytest.raises(ValueError):
                mpc.generate_c99(sol, u_indices=[99], auto_clip_u=True)

    # Mismatched Solution dimensions -> ValueError
    with _make_dense_qp(with_output_map=False) as other_prob:
        other_sol, _ = other_prob.solve(threads=1)
        assert other_sol is not None
        with other_sol, pytest.raises(ValueError, match="do not match"):
            mpc.generate_c99(other_sol, auto_clip_u=True)


def test_verify_fail_reasons_reallocation_and_batch_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Force two-step reallocation in Problem.verify() by shrinking initial cap to 16 bytes (m1)
    with _make_dense_qp(with_output_map=False) as prob:
        sol, _ = prob.solve(threads=2)
        assert sol is not None
        with sol, Problem.from_dense(
            H=np.array([[3.0, 0.6, -0.2], [0.6, 2.5, 0.4], [-0.2, 0.4, 2.0]]),
            c=np.array([0.8, -0.7, 0.4]),
            F=np.array([[-2.2, 0.3], [0.4, -2.0], [-0.5, -0.6]]),
            A=np.array(
                [
                    [1.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                    [1.0, 1.0, 0.5],
                ]
            ),
            b=np.array([1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.1]),
            S=np.array([[0.0, 0.0]] * 6 + [[0.15, -0.10]]),
            A_eq=np.array([[0.5, -0.5, 1.0]]),
            b_eq=np.array([0.0]),
            S_eq=np.array([[0.2, 0.1]]),
            lb_th=np.array([-1.5, -1.5]),
            ub_th=np.array([1.5, 1.5]),
            G_th=np.array([[1.0, 1.0], [-1.0, -1.0]]),
            h_th=np.array([2.0, 2.0]),
        ) as prob_bad:
            rep_full = prob_bad.verify(sol, threads=1)
            assert not rep_full.passed and len(rep_full.fail_reasons) >= 1
            assert all("\x00" not in r for r in rep_full.fail_reasons)

            monkeypatch.setattr(empqp._ffi, "_VERIFY_REASONS_INIT_CAP", 16)
            rep_realloc = prob_bad.verify(sol, threads=1)
            assert rep_realloc.fail_reasons == rep_full.fail_reasons
            assert all("\x00" not in r for r in rep_realloc.fail_reasons)

    # 2) Non-contiguous, 0-batch, and NaN/Inf negative tests for CertTree, Hybrid, OnlineBatch
    mpc = _make_double_integrator_mpc(horizon=3)
    with mpc.to_problem() as prob:
        sol, _ = prob.solve(threads=2)
        assert sol is not None
        with (
            sol,
            prob.build_cert_tree(threads=1) as tree,
            sol.hybrid_evaluator(prob, top_k=4) as hyb,
            prob.online_solver() as on,
        ):
            base = np.array(
                [[0.1, -0.1], [0.5, 0.2], [-0.4, 0.3], [0.8, -0.4], [-0.2, -0.2], [0.3, 0.4]],
                dtype=np.float64,
            )
            strided = base[::2]
            f_order = np.asfortranarray(base)
            assert not strided.flags["C_CONTIGUOUS"]
            assert not f_order.flags["C_CONTIGUOUS"]

            # Parity across C-contiguous, Fortran-order, and strided views
            np.testing.assert_allclose(tree.eval_batch(f_order).z, tree.eval_batch(base).z, atol=1e-12)
            np.testing.assert_allclose(tree.eval_batch(strided).z, tree.eval_batch(base).z[::2], atol=1e-12)
            np.testing.assert_allclose(hyb.eval_batch(f_order).z, hyb.eval_batch(base).z, atol=1e-12)
            np.testing.assert_allclose(hyb.eval_trajectory(f_order).z, hyb.eval_trajectory(base).z, atol=1e-12)
            np.testing.assert_allclose(on.solve_batch(f_order).z, on.solve_batch(base).z, atol=1e-12)
            np.testing.assert_allclose(on.solve_batch(strided).z, on.solve_batch(base).z[::2], atol=1e-12)

            # Empty (0, p) batches
            z0 = np.empty((0, prob.p), dtype=np.float64)
            assert tree.eval_batch(z0).z.shape == (0, prob.n)
            assert hyb.eval_batch(z0).z.shape == (0, prob.n)
            assert hyb.eval_trajectory(z0).z.shape == (0, prob.n)
            assert on.solve_batch(z0).z.shape == (0, prob.n)

            # NaN and Inf inputs cleanly raise EmpqpError(INVALID_ARG)
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                bad_1d = np.array([bad_val, 0.0], dtype=np.float64)
                bad_2d = np.array([[0.1, -0.1], [bad_val, 0.0]], dtype=np.float64)
                for fn in (
                    lambda: tree.eval_single(bad_1d),
                    lambda: tree.eval_batch(bad_2d),
                    lambda: hyb.eval_single(bad_1d),
                    lambda: hyb.eval_batch(bad_2d),
                    lambda: hyb.eval_trajectory(bad_2d),
                    lambda: on.solve_batch(bad_2d),
                ):
                    with pytest.raises(EmpqpError) as exc_bad:
                        fn()
                    assert exc_bad.value.code == ErrorCode.INVALID_ARG


# =========================================================================
# 15. Round-1 Blind-Test Regressions (Witness, Deadlock, UX, 0-Region Viz, QpLayer)
# =========================================================================


def test_lipschitz_domain_decomp_witness_preservation_and_zero_region_none() -> None:
    # 1) Force domain_decomp + TIME_LIMIT where lipschitz_worst_region_idx == UINT64_MAX (None),
    #    and verify lipschitz_worst_center & lipschitz_worst_active_set are still preserved!
    Ad3 = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd3 = np.array([[0.125], [0.5]], dtype=np.float64)
    mpc_big = LinearMpc.from_state_space(
        Ad3,
        Bd3,
        np.diag([4.0, 1.0]),
        np.array([[0.1]]),
        N=8,
        P=np.array([[8.0, 2.0], [2.0, 4.0]]),
        u_min=-0.8,
        u_max=0.8,
        du_min=-0.25,
        du_max=0.25,
        R_du=0.1,
        x_min=[-3.0, -1.5],
        x_max=[3.0, 1.5],
    )
    with mpc_big.to_problem() as prob_big:
        _, dd_stats = prob_big.solve(
            sink_mode=SinkMode.LIPSCHITZ,
            decomp_budget=4,
            timeout_s=0.05,
            threads=1,
            raise_on_status=False,
        )
        assert dd_stats.solve_status in (SolveStatus.TIME_LIMIT, SolveStatus.SOLVED)
        assert dd_stats.lipschitz_spectral_norm > 0.0
        assert dd_stats.lipschitz_worst_center is not None
        assert dd_stats.lipschitz_worst_center.shape == (prob_big.p,)
        assert bool(np.all(np.isfinite(dd_stats.lipschitz_worst_center)))
        assert dd_stats.lipschitz_worst_active_set is not None

        # Also directly confirm SolveStats._from_c_ex preserves witness even when worst_region_idx == u64::MAX
        c_raw = _EmpqpSolveStatsEx()
        c_raw.lipschitz_worst_region_idx = (1 << 64) - 1
        c_raw.lipschitz_max_spectral_norm = 2.5
        c_raw.solve_status = int(SolveStatus.TIME_LIMIT)
        c_raw.problem_class = int(empqp.ProblemClass.STRICT_CONVEX_QP)
        c_raw.verify_status = int(VerifyStatus.NOT_RUN)
        c_raw.verify_passed = -1
        st_syn = empqp.SolveStats._from_c_ex(
            c_raw,
            worst_center=np.array([0.1, -0.2, 0.3], dtype=np.float64),
            worst_active=np.array([1, 4], dtype=np.uint32),
        )
        assert st_syn.lipschitz_worst_region is None
        assert st_syn.lipschitz_worst_center is not None
        assert st_syn.lipschitz_worst_active_set is not None
        np.testing.assert_array_equal(st_syn.lipschitz_worst_center, [0.1, -0.2, 0.3])
        np.testing.assert_array_equal(st_syn.lipschitz_worst_active_set, [1, 4])

    # 2) 0-region LIPSCHITZ solve (infeasible or radius larger than all regions) -> witness is None
    with Problem.from_dense(
        H=np.array([[2.0]]),
        c=np.array([0.0]),
        A=np.array([[1.0], [-1.0]]),
        b=np.array([-1.0, -1.0]),  # infeasible
        lb_th=np.array([-1.0]),
        ub_th=np.array([1.0]),
    ) as prob_inf:
        _, inf_stats = prob_inf.solve(
            sink_mode=SinkMode.LIPSCHITZ, threads=1, raise_on_status=False
        )
        assert inf_stats.n_regions == 0
        assert inf_stats.lipschitz_worst_region is None
        assert inf_stats.lipschitz_worst_center is None
        assert inf_stats.lipschitz_worst_active_set is None

    # 0-region SOLVED under large radius
    with _make_dense_qp(with_output_map=False) as prob_thin:
        _, thin_stats = prob_thin.solve(
            sink_mode=SinkMode.LIPSCHITZ, radius=0.99, threads=1, raise_on_status=False
        )
        if thin_stats.n_regions == 0:
            assert thin_stats.lipschitz_worst_region is None
            assert thin_stats.lipschitz_worst_center is None
            assert thin_stats.lipschitz_worst_active_set is None


def test_close_inside_on_region_callback_raises_runtime_error_no_deadlock() -> None:
    with _make_dense_qp(with_output_map=False) as prob:
        def evil_cb(_rv: RegionView) -> None:
            prob.close()

        with pytest.raises(RuntimeError, match="cannot close"):
            prob.solve(threads=1, on_region=evil_cb)

        # Problem handle must remain valid and cleanly closeable after callback abort!
        assert not prob.closed
        sol, st = prob.solve(threads=1)
        assert sol is not None and st.solve_status == SolveStatus.SOLVED
        sol.close()
    assert prob.closed


def test_mpc_lipschitz_rows_ux_error_and_from_dense_paired_validation() -> None:
    mpc = _make_double_integrator_mpc(horizon=3)
    with mpc.to_problem() as prob_mpc:
        assert prob_mpc.ny == mpc.n_inputs
        with pytest.raises(ValueError, match="LinearMpc.to_problem") as exc:
            prob_mpc.solve(sink_mode=SinkMode.LIPSCHITZ, lipschitz_rows=[0])
        assert "lip_row_indices_opt" not in str(exc.value)

    # Missing paired arrays in Problem.from_dense raise clear Python ValueError (not NULL C ptr)
    with pytest.raises(ValueError, match="`b`"):
        Problem.from_dense(
            H=np.eye(2), A=np.eye(2), b=None, lb_th=[-1.0], ub_th=[1.0]
        )
    with pytest.raises(ValueError, match="`A`"):
        Problem.from_dense(
            H=np.eye(2), A=None, b=[1.0, 1.0], lb_th=[-1.0], ub_th=[1.0]
        )
    with pytest.raises(ValueError, match="`b_eq`"):
        Problem.from_dense(
            H=np.eye(2), A_eq=np.array([[1.0, 1.0]]), b_eq=None, lb_th=[-1.0], ub_th=[1.0]
        )
    with pytest.raises(ValueError, match="`h_th`"):
        Problem.from_dense(
            H=np.eye(2),
            lb_th=[-1.0, -1.0],
            ub_th=[1.0, 1.0],
            G_th=np.array([[1.0, 1.0]]),
            h_th=None,
        )
    with pytest.raises(ValueError, match="`lb_th`"):
        Problem.from_dense(H=np.eye(2), lb_th=None, ub_th=[1.0])
    with pytest.raises(ValueError, match="`ub_th`"):
        Problem.from_dense(H=np.eye(2), lb_th=[-1.0], ub_th=None)


@pytest.mark.skipif(not _HAS_MPL, reason="matplotlib not installed")
def test_viz_zero_region_solved_and_value_surface_default_title() -> None:
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    # 1) 0-region SOLVED solution (all critical regions have norm radius < 0.99)
    with _make_dense_qp(with_output_map=False) as prob:
        sol0, st0 = prob.solve(radius=0.99, threads=1)
        assert sol0 is not None and st0.solve_status == SolveStatus.SOLVED
        assert sol0.num_regions == 0
        with sol0:
            f1, _ = empqp.plot_regions(sol0)
            f2, _ = empqp.plot_control_law(sol0, output_index=0, grid_res=20)
            f3, _ = empqp.plot_control_surface_3d(sol0, output_index=0)
            for f in (f1, f2, f3):
                plt.close(f)

        # 2) plot_value_surface_3d default title must not hardcode "Convex"
        sol_vf, st_vf = prob.solve(threads=2, compute_value_fn=True)
        assert sol_vf is not None and st_vf.solve_status == SolveStatus.SOLVED
        with sol_vf:
            fv, axv = empqp.plot_value_surface_3d(sol_vf, subdivide=2)
            ttl = axv.get_title()
            assert "Piecewise-Quadratic Value Function" in ttl
            assert "Convex" not in ttl
            plt.close(fv)


def test_qp_layer_device_transfer_guard_and_hasattr_without_torch() -> None:
    # 1) Subprocess with torch blocked: hasattr(empqp, "QpLayer") must not leak ImportError
    script = """
import importlib.abc, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError(name)
        return None
sys.meta_path.insert(0, BlockTorch())
sys.path.insert(0, sys.argv[1])
import empqp
assert hasattr(empqp, "QpLayer") is True
from empqp import QpLayer
try:
    QpLayer(None)
    raise AssertionError("QpLayer() without torch must raise ImportError")
except ImportError as exc:
    assert "PyTorch" in str(exc)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(_PKG_ROOT)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"hasattr(QpLayer) without torch failed:\n{proc.stderr}"

    # 2) When torch is installed: QpLayer.to("cuda") / .cuda() on CPU raises RuntimeError
    if _HAS_TORCH:
        import torch  # type: ignore[import-not-found]

        with _make_dense_qp(with_output_map=False) as prob:
            sol, _ = prob.solve(threads=1)
            assert sol is not None
            with sol, empqp.QpLayer(sol, device="cpu") as layer:
                assert isinstance(layer, torch.nn.Module)
                assert layer.to("cpu") is layer
                assert layer.cpu() is layer
                assert layer.to(torch.float32) is layer
                assert layer.to(dtype=torch.float64) is layer
                with pytest.raises(RuntimeError, match="fixed at construction"):
                    layer.to("cuda")
                with pytest.raises(RuntimeError, match="fixed at construction"):
                    layer.to(torch.device("cuda:0"))
                with pytest.raises(RuntimeError, match="fixed at construction"):
                    layer.cuda()
                with pytest.raises(TypeError, match="float32 and torch.float64"):
                    layer.to(torch.int64)


# =========================================================================
# 16. Round-2 Blind-Test Regression Suite
# =========================================================================


def test_r2_set_output_map_concurrent_rw_lock_and_reentrancy() -> None:
    import threading

    with _make_dense_qp(with_output_map=False) as prob:
        n_dim = prob.n
        # 1) Concurrent set_output_map() + solve() across 4 threads (200 iters): 0 crashes
        barrier = threading.Barrier(4)
        errors: list[BaseException] = []

        def writer(tid: int) -> None:
            try:
                barrier.wait()
                for i in range(200):
                    if (i + tid) % 2 == 0:
                        C = np.zeros((1, n_dim), dtype=np.float64)
                        C[0, 0] = 1.0 + 0.01 * tid
                        C[0, 1] = -0.5
                        d = np.array([0.1 * tid], dtype=np.float64)
                        prob.set_output_map(C, d)
                    else:
                        prob.set_output_map(None)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def reader() -> None:
            try:
                barrier.wait()
                for _ in range(40):
                    sol, st = prob.solve(threads=1)
                    assert st.solve_status == SolveStatus.SOLVED
                    if sol is not None:
                        sol.close()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(1,)),
            threading.Thread(target=reader),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            assert not t.is_alive(), "Concurrent set_output_map/solve thread deadlocked"
        assert not errors, f"Concurrent set_output_map/solve raised: {errors!r}"

        # 2) Re-entrant prob.set_output_map() inside on_region must raise RuntimeError
        def mutate_in_cb(_rv: RegionView) -> None:
            prob.set_output_map(np.ones((1, n_dim), dtype=np.float64))

        with pytest.raises(RuntimeError, match="cannot mutate"):
            prob.solve(threads=1, on_region=mutate_in_cb)

        def clear_in_cb(_rv: RegionView) -> None:
            prob.set_output_map(None)

        with pytest.raises(RuntimeError, match="cannot mutate"):
            prob.solve(threads=1, on_region=clear_in_cb)

        # 3) Recursive read-only prob.solve() inside on_region must still succeed without deadlock
        nested_counts: list[int] = []

        def nested_solve_cb(_rv: RegionView) -> bool:
            sub_sol, sub_st = prob.solve(threads=1)
            assert sub_sol is not None and sub_st.solve_status == SolveStatus.SOLVED
            nested_counts.append(sub_sol.num_regions)
            sub_sol.close()
            return False  # clean stop after 1 region

        _, outer_st = prob.solve(threads=1, on_region=nested_solve_cb)
        assert outer_st.solve_status == SolveStatus.REGION_LIMIT
        assert len(nested_counts) == 1 and nested_counts[0] >= 1


def test_r2_nul_byte_paths_rejected_with_value_error() -> None:
    with tempfile.TemporaryDirectory(prefix="empqp_nul_") as td:
        base = Path(td)
        bad_prob = str(base / "p.mpqpbin") + "\x00ignored"
        bad_sol = str(base / "s.empqpsol") + "\x00ignored"
        bad_dir = str(base / "cg_out") + "\x00ignored"

        with _make_dense_qp(with_output_map=False) as prob:
            with pytest.raises(ValueError, match="NUL"):
                prob.save(bad_prob)
            with pytest.raises(ValueError, match="NUL"):
                Problem.load(bad_prob)
            assert not (base / "p.mpqpbin").exists()

            sol, _ = prob.solve(threads=1)
            assert sol is not None
            with sol:
                with pytest.raises(ValueError, match="NUL"):
                    sol.save(bad_sol)
                with pytest.raises(ValueError, match="NUL"):
                    Solution.load(bad_sol)
                assert not (base / "s.empqpsol").exists()

                with pytest.raises(ValueError, match="NUL"):
                    sol.generate_c99(prefix="nul_test", out_dir=bad_dir)
                assert not (base / "cg_out").exists()

        # Also validate CUDA path helper directly (works even without GPU hardware)
        from empqp import cuda as cuda_mod

        with pytest.raises(ValueError, match="NUL"):
            cuda_mod._encode_path(bad_sol)


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_r2_qplayer_nan_masked_grad_no_poisoning_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch  # type: ignore[import-not-found]
    from empqp import torch_layer as tl_mod

    with _make_dense_qp(with_output_map=False) as prob:
        sol, _ = prob.solve(threads=1)
        assert sol is not None
        with sol:
            # 1) on_miss="nan" with masked loss must NOT poison gradients with 0.0 * NaN = NaN
            with empqp.QpLayer(sol, device="cpu", on_miss="nan") as layer_nan:
                lin = torch.nn.Linear(2, 2, dtype=torch.float64)
                with torch.no_grad():
                    lin.weight.copy_(torch.eye(2, dtype=torch.float64))
                    lin.bias.zero_()
                x_in = torch.tensor(
                    [[0.1, -0.1], [5.0, 5.0], [-0.2, 0.15]], dtype=torch.float64
                )
                th = lin(x_in)
                z = layer_nan(th)
                valid = torch.isfinite(z).all(dim=-1)
                assert valid.tolist() == [True, False, True]
                loss = (z[valid] ** 2).mean()
                loss.backward()
                assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()
                assert lin.bias.grad is not None and torch.isfinite(lin.bias.grad).all()

                # Also verify torch.where masking pattern produces 100% finite gradients
                lin.zero_grad()
                z2 = layer_nan(lin(x_in))
                z_masked = torch.where(torch.isfinite(z2), z2, torch.zeros_like(z2))
                (z_masked ** 2).mean().backward()
                assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()

                # Unmasked linear loss still propagates NaN on the missed row
                th_unmasked = torch.tensor(
                    [[0.1, -0.1], [5.0, 5.0]], dtype=torch.float64, requires_grad=True
                )
                z_u = layer_nan(th_unmasked)
                (z_u * torch.ones_like(z_u)).sum().backward()
                assert th_unmasked.grad is not None
                assert torch.isfinite(th_unmasked.grad[0]).all()
                assert torch.isnan(th_unmasked.grad[1]).all()

                # Directly verify cuda.py miss policy + backward helpers (pure PyTorch, works w/o GPU)
                from empqp import cuda as cuda_mod

                th_mock = torch.tensor([[0.1, -0.1], [5.0, 5.0]], dtype=torch.float64)
                z_mock = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
                fz_mock = torch.ones((2, 2, 2), dtype=torch.float64)
                reg_mock = torch.tensor([0, empqp.REGION_NONE], dtype=torch.int64)
                z_o, fz_o, mm_o = cuda_mod._apply_autograd_miss_policy(
                    torch, th_mock, z_mock, fz_mock, reg_mock, "nan"
                )
                assert torch.isfinite(z_o[0]).all() and torch.isnan(z_o[1]).all()
                assert (fz_o[1] == 0.0).all()
                # Masked grad_z (row 1 zeroed) -> finite 0.0 grad_th
                gz_masked = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
                gth_m = torch.bmm(gz_masked.unsqueeze(1), fz_o).squeeze(1)
                gth_m = cuda_mod._apply_autograd_miss_backward(torch, gz_masked, gth_m, mm_o, "nan")
                assert torch.isfinite(gth_m).all() and (gth_m[1] == 0.0).all()
                # Unmasked grad_z (row 1 non-zero) -> NaN on row 1 (matching test_cuda.py)
                gz_unmasked = torch.ones((2, 2), dtype=torch.float64)
                gth_u = torch.bmm(gz_unmasked.unsqueeze(1), fz_o).squeeze(1)
                gth_u = cuda_mod._apply_autograd_miss_backward(torch, gz_unmasked, gth_u, mm_o, "nan")
                assert torch.isfinite(gth_u[0]).all() and torch.isnan(gth_u[1]).all()
                # 1D OOD unmasked -> NaN, 1D OOD zeroed -> 0.0
                z_1, fz_1, mm_1 = cuda_mod._apply_autograd_miss_policy(
                    torch, th_mock[1], z_mock[1], fz_mock[1], reg_mock[1], "nan"
                )
                assert torch.isnan(z_1).all() and (fz_1 == 0.0).all()
                g1_u = cuda_mod._apply_autograd_miss_backward(
                    torch, torch.ones(2, dtype=torch.float64), torch.mv(fz_1.T, torch.ones(2, dtype=torch.float64)), mm_1, "nan"
                )
                g1_m = cuda_mod._apply_autograd_miss_backward(
                    torch, torch.zeros(2, dtype=torch.float64), torch.mv(fz_1.T, torch.zeros(2, dtype=torch.float64)), mm_1, "nan"
                )
                assert torch.isnan(g1_u).all() and torch.isfinite(g1_m).all() and (g1_m == 0.0).all()

                # Same masked-loss check on CUDA when available
                if torch.cuda.is_available() and empqp.is_cuda_available():
                    with empqp.QpLayer(sol, device="cuda", on_miss="nan") as cuda_layer:
                        lin_c = torch.nn.Linear(2, 2, dtype=torch.float64, device="cuda")
                        with torch.no_grad():
                            lin_c.weight.copy_(torch.eye(2, dtype=torch.float64, device="cuda"))
                            lin_c.bias.zero_()
                        x_c = x_in.cuda()
                        z_c = cuda_layer(lin_c(x_c))
                        valid_c = torch.isfinite(z_c).all(dim=-1)
                        assert valid_c.cpu().tolist() == [True, False, True]
                        (z_c[valid_c] ** 2).mean().backward()
                        assert (
                            lin_c.weight.grad is not None
                            and torch.isfinite(lin_c.weight.grad).all()
                        )

            # 2) QpLayer.half() / .bfloat16() / nn.Sequential.to(float16) raise TypeError
            with empqp.QpLayer(sol, device="cpu") as layer:
                with pytest.raises(TypeError, match="float32 and torch.float64"):
                    layer.half()
                with pytest.raises(TypeError, match="float32 and torch.float64"):
                    layer.bfloat16()
                seq = torch.nn.Sequential(torch.nn.Linear(2, 2), layer)
                with pytest.raises(TypeError, match="float32 and torch.float64"):
                    seq.to(torch.float16)
                with pytest.raises(TypeError, match="float32 and torch.float64"):
                    seq.half()

                # 3) meta tensor raises ValueError in QpLayer.forward and torch_eval
                meta_th = torch.empty((2,), dtype=torch.float64, device="meta")
                with pytest.raises(ValueError, match="meta"):
                    layer(meta_th)
                with pytest.raises(ValueError, match="meta"):
                    empqp.torch_eval(sol, meta_th, device="auto")
                with pytest.raises(ValueError, match="meta"):
                    empqp.torch_eval(sol, meta_th, device="cpu")

            # 4) device=torch.device("cuda") raises RuntimeError when CUDA is unavailable
            monkeypatch.setattr(tl_mod, "is_cuda_available", lambda: False)
            with pytest.raises(RuntimeError, match="CUDA device"):
                empqp.QpLayer(sol, device=torch.device("cuda"))
            with pytest.raises(RuntimeError, match="CUDA device"):
                empqp.QpLayer(sol, device=torch.device("cuda:0"))


def test_r2_pure_stdlib_type_validation_and_array_2d_shape() -> None:
    script = """
import array, importlib.abc, sys
BLOCKED = ("numpy", "matplotlib", "torch")
class F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(name)
        return None
sys.meta_path.insert(0, F())
sys.path.insert(0, sys.argv[1])
import empqp
assert empqp._ffi.np is None

with empqp.Problem.from_dense(
    H=[[2.0, 0.0], [0.0, 2.0]], c=[0.0, 0.0], F=[[-1.0, 0.0], [0.0, -1.0]],
    A=[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], b=[0.5, 0.5, 0.5, 0.5],
    lb_th=[-1.0, -1.0], ub_th=[1.0, 1.0],
) as prob:
    sol, _ = prob.solve(threads=1)
    assert sol is not None
    with sol, sol.evaluator() as ev:
        # Reject bytes, bytearray, dict, set, str with TypeError
        for bad in (b"ab", bytearray(b"ab"), {0: 0.1, 1: 0.2}, {0.1, 0.2}, "ab"):
            try:
                ev.eval_single(bad)
                raise AssertionError(f"eval_single accepted {type(bad).__name__}")
            except TypeError:
                pass
            try:
                sol.eval(bad)
                raise AssertionError(f"sol.eval accepted {type(bad).__name__}")
            except TypeError:
                pass

        # Reject bad 2D container / row types cleanly
        for bad2d in (b"ab", {"a": [0.1, 0.2]}, [[0.1, 0.2], b"ab"], [[0.1, 0.2], {0: 0.1, 1: 0.2}]):
            try:
                ev.eval_batch(bad2d)
                raise AssertionError(f"eval_batch accepted {bad2d!r}")
            except TypeError:
                pass
        for bad2d_row in ([b"ab"], [{0: 0.1, 1: 0.2}]):
            try:
                ev.eval_batch(bad2d_row)
                raise AssertionError(f"eval_batch accepted {bad2d_row!r}")
            except (TypeError, ValueError):
                pass

        # Accept array.array 1D and [array.array] 2D cleanly
        r1 = sol.eval(array.array("d", [0.1, 0.2]))
        assert r1.status == empqp.EvalStatus.HIT_EXPLICIT
        r2 = sol.eval([array.array("d", [0.1, 0.2]), array.array("d", [-0.1, 0.05])])
        assert len(r2.z) == 2 and all(s == int(empqp.EvalStatus.HIT_EXPLICIT) for s in r2.status)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(_PKG_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Pure-stdlib R2 check failed:\n{proc.stderr}\n{proc.stdout}"


def test_r2_mpc_dare_tol_u_bounds_copy_ranking_aliases_and_closed_dims() -> None:
    # 1) dare() rejects inf / nan / non-positive tol
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]])
    Bd = np.array([[0.125], [0.5]])
    for bad_tol in (float("inf"), float("-inf"), float("nan"), 0.0, -1e-6):
        with pytest.raises(ValueError, match="tol"):
            empqp.dare(Ad, Bd, np.eye(2), np.array([[0.1]]), tol=bad_tol)

    # 2) Mutating u_min/u_max after LinearMpc construction must not affect u0_clip_bounds()
    u_min = np.array([-1.0], dtype=np.float64)
    u_max = np.array([1.0], dtype=np.float64)
    mpc = LinearMpc.from_state_space(
        Ad,
        Bd,
        np.eye(2),
        np.array([[0.1]]),
        N=2,
        u_min=u_min,
        u_max=u_max,
        x_domain_min=[-2.0, -2.0],
        x_domain_max=[2.0, 2.0],
    )
    u_min[0] = -999.0
    u_max[0] = 999.0
    bnds = mpc.u0_clip_bounds()
    assert bnds is not None
    np.testing.assert_array_equal(bnds[0], [-1.0])
    np.testing.assert_array_equal(bnds[1], [1.0])
    # Mutating returned arrays must not affect subsequent calls either
    bnds[0][0] = -123.0
    bnds2 = mpc.u0_clip_bounds()
    assert bnds2 is not None
    np.testing.assert_array_equal(bnds2[0], [-1.0])

    # 3) HybridEvaluator CLI ranking aliases + post-close .dims raising EmpqpError(NULL)
    with _make_dense_qp(with_output_map=False) as prob:
        sol, _ = prob.solve(threads=1)
        assert sol is not None
        with sol:
            for alias in (
                "cross-exact",
                "cross-0lp",
                "cross-zero-lp",
                "cheb-exact",
                "exact-cheb",
                "stored",
                "stored-radius",
            ):
                with sol.hybrid_evaluator(prob, top_k=2, ranking=alias) as hyb_a:
                    assert hyb_a.dims == (prob.n, prob.m, prob.p, 2)

            hyb = sol.hybrid_evaluator(prob, top_k=2, ranking="cross-0lp")
            assert hyb.dims == (prob.n, prob.m, prob.p, 2)
            hyb.close()
            with pytest.raises(EmpqpError) as exc_hyb:
                _ = hyb.dims
            assert exc_hyb.value.code == ErrorCode.NULL

            ct = prob.build_cert_tree(target_max_iters=4, max_depth=8, threads=1)
            assert ct.dims == (prob.n, prob.m, prob.p)
            ct.close()
            with pytest.raises(EmpqpError) as exc_ct:
                _ = ct.dims
            assert exc_ct.value.code == ErrorCode.NULL


def test_v103_blind_test_regressions() -> None:
    """Regression suite for v1.0.3 blind-test findings (output_map verify, off-center aux, 0-region flags, dir/param_names)."""
    # 1) QpLayer discoverable in dir(empqp) and dir(empqp.torch_layer)
    assert "QpLayer" in dir(empqp)
    assert "QpLayer" in dir(empqp.torch_layer)

    # 2) LinearMpc.param_names convenience property matches meta.param_names
    mpc = empqp.LinearMpc.from_state_space(
        [[0.9]],
        [[1.0]],
        Q=[[1.0]],
        R=[[1.0]],
        N=1,
        u_min=-1.0,
        u_max=1.0,
        x_domain_min=-1.0,
        x_domain_max=1.0,
    )
    assert mpc.param_names == mpc.meta.param_names == ("x0",)

    # 3) prob.verify(sol) rejects mismatched output_map (wrong C, wrong d, wrong ny)
    H = np.eye(2)
    F = -np.eye(2)
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b = np.ones(4)
    lb, ub = [-2.0, -2.0], [2.0, 2.0]
    with empqp.Problem.from_dense(
        H=H, F=F, A=A, b=b, lb_th=lb, ub_th=ub, u_map_C=[[1.0, 2.0]], u_map_d=[0.5]
    ) as pA:
        solA, _ = pA.solve(compute_duals=True, compute_value_fn=True, verify=True)
        assert solA is not None
        with solA:
            assert pA.verify(solA).passed
            for kw in (
                dict(u_map_C=[[99.0, -50.0]], u_map_d=[0.5]),
                dict(u_map_C=[[1.0, 2.0]], u_map_d=[999.0]),
                dict(u_map_C=np.eye(2), u_map_d=[0.0, 0.0]),
            ):
                with empqp.Problem.from_dense(H=H, F=F, A=A, b=b, lb_th=lb, ub_th=ub, **kw) as pB:
                    vr = pB.verify(solA)
                    assert not vr.passed, f"expected output_map mismatch to fail for {kw}"

    # 4) Extreme off-center domain [1e6, 1e6 + 1e-2] passes verify with duals + value_fn
    with empqp.Problem.from_dense(
        H=[[1.0]],
        c=[2e8],
        F=[[-200.0]],
        A=[[1.0], [-1.0]],
        b=[1.0, 1.0],
        lb_th=[1e6],
        ub_th=[1e6 + 1e-2],
    ) as p_off:
        sol_off, st_off = p_off.solve(compute_duals=True, compute_value_fn=True, verify=True)
        assert sol_off is not None and st_off.verify_passed
        with sol_off:
            assert sol_off.num_regions == 2
            assert p_off.verify(sol_off).passed

    # 5) 0-region solution has consistent aux_flags == 0
    with empqp.Problem.from_dense(
        H=[[1.0]],
        F=[[-1.0]],
        A=[[1.0], [-1.0]],
        b=[0.05, 0.05],
        lb_th=[-1.0],
        ub_th=[1.0],
        u_map_C=[[1.0]],
        u_map_d=[0.0],
    ) as p_zero:
        sol_z, _ = p_zero.solve(
            radius=1.0, compute_primal_laws=True, compute_duals=True, compute_value_fn=True
        )
        assert sol_z is not None
        with sol_z:
            assert sol_z.num_regions == 0
            assert sol_z.aux_flags == 0
            assert not sol_z.has_primal_laws
            assert not sol_z.has_duals
            assert not sol_z.has_value_fn
            assert not sol_z.has_output_map




