"""Unit tests for `empqp.cuda` (`CudaExplicitTable`, `CudaParetoTable`, NumPy, and PyTorch)."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any
import unittest

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402

from empqp import cuda as empqp_cuda  # noqa: E402
from empqp.cuda import (  # noqa: E402
    REGION_NONE,
    STATUS_HIT_EXPLICIT,
    STATUS_OUT_OF_DOMAIN,
    CudaExplicitTable,
    CudaParetoTable,
    CudaPrecision,
    is_cuda_available,
)


def _write_synthetic_2d_box_files(tmpdir: Path) -> tuple[Path, Path]:
    """Solve & save a small 2D box QP via `empqp` FFI if available, or construct directly."""
    import empqp

    prob = empqp.Problem.from_dense(
        H=np.array([[2.0, 0.3], [0.3, 1.8]], dtype=np.float64),
        c=np.array([0.1, -0.1], dtype=np.float64),
        F=np.array([[-1.5, 0.2], [-0.2, -1.4]], dtype=np.float64),
        A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64),
        b=np.array([0.5, 0.5, 0.4, 0.4], dtype=np.float64),
        lb_th=np.array([-1.0, -1.0], dtype=np.float64),
        ub_th=np.array([1.0, 1.0], dtype=np.float64),
    )
    sol_path = tmpdir / "box2d.empqpsol"
    with prob:
        sol, _ = prob.solve(threads=2, verify=True)
        assert sol is not None
        with sol:
            sol.save(sol_path)
    return sol_path, tmpdir / "box2d.mpqpbin"


def _write_mpqpbin_2d(path: Path) -> None:
    """Write a minimal `.mpqpbin` matching the 2D box problem (for optional prob_path testing)."""
    # Format matches empqp_core::io::MpqpRaw::save_mpqpbin (header + dense arrays);
    # we only need .empqpsol for ExactHrepFallback tests if empqp-ffi is absent,
    # or use empqp-cli / existing fixture when present.
    _ = (path, struct)


class TestCudaDiscovery(unittest.TestCase):
    def test_platform_names_and_bad_env_rejected(self) -> None:
        names = empqp_cuda._platform_lib_names()
        self.assertGreaterEqual(len(names), 1)
        if sys.platform == "win32":
            self.assertEqual(names, ["empqp_cuda.dll"])
        elif sys.platform == "darwin":
            self.assertEqual(names, ["libempqp_cuda.dylib"])
        else:
            self.assertEqual(names, ["libempqp_cuda.so"])

        old = os.environ.get("EMPQP_CUDA_LIB")
        try:
            os.environ["EMPQP_CUDA_LIB"] = str(Path(tempfile.gettempdir()) / "nonexistent_empqp_cuda.lib")
            with self.assertRaises(FileNotFoundError):
                empqp_cuda._find_library()
        finally:
            if old is None:
                os.environ.pop("EMPQP_CUDA_LIB", None)
            else:
                os.environ["EMPQP_CUDA_LIB"] = old

    def test_arg_validation(self) -> None:
        with self.assertRaises(ValueError):
            CudaExplicitTable.from_empqpsol("x.empqpsol", device_id=-1)
        with self.assertRaises(ValueError):
            CudaExplicitTable.from_empqpsol("x.empqpsol", device_id=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CudaExplicitTable.from_empqpsol("x.empqpsol", tol=float("nan"))
        with self.assertRaises(ValueError):
            CudaParetoTable.from_files("x.empqpsol", device_id=-1)
        with self.assertRaises(ValueError):
            CudaParetoTable.from_files("x.empqpsol", threads=True)  # type: ignore[arg-type]


@unittest.skipUnless(is_cuda_available(), "empqp-cuda library with CUDA GPU not available")
class TestCudaGpuExecution(unittest.TestCase):
    def _build_sol_file(self, tmpdir: Path) -> Path:
        try:
            sol_path, _ = _write_synthetic_2d_box_files(tmpdir)
            return sol_path
        except OSError as exc:
            if "Could not locate" in str(exc):
                self.skipTest(f"empqp FFI library not present alongside empqp-cuda: {exc}")
            raise

    def test_explicit_and_pareto_numpy_warm_and_jacobian(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            rng = np.random.default_rng(12345)
            thetas = rng.uniform(-0.95, 0.95, size=(256, 2)).astype(np.float64)
            # Make a smooth trajectory with repeated regions
            traj = np.empty((256, 2), dtype=np.float64)
            traj[0] = [0.1, -0.1]
            for i in range(1, 256):
                traj[i] = np.clip(traj[i - 1] + rng.normal(0.0, 0.02, size=2), -0.95, 0.95)

            with CudaExplicitTable.from_empqpsol(
                sol_path, precision=CudaPrecision.F64
            ) as exp_tbl, CudaParetoTable.from_files(sol_path, threads=2) as par_tbl:
                self.assertEqual((par_tbl.n, par_tbl.p), (2, 2))
                self.assertGreater(par_tbl.vram_bytes, 0)

                z_exp, reg_exp, st_exp, jac_exp, _ = exp_tbl.eval_numpy(
                    thetas, return_jacobian=True
                )
                z_par, reg_par, st_par, jac_par, t_par = par_tbl.eval_numpy(
                    thetas, precision="f64", return_jacobian=True
                )
                self.assertTrue(np.all(st_exp == STATUS_HIT_EXPLICIT))
                self.assertTrue(np.all(st_par == STATUS_HIT_EXPLICIT))
                np.testing.assert_allclose(z_par, z_exp, atol=1e-10)
                np.testing.assert_allclose(jac_par, jac_exp, atol=1e-10)
                self.assertGreater(t_par.total_ms, 0.0)

                # Trajectory warm-start in f64 & f32-io
                z_cold, reg_cold, _, jac_cold, _ = par_tbl.eval_numpy(
                    traj, precision="f64", return_jacobian=True
                )
                prev = np.empty_like(reg_cold)
                prev[0] = REGION_NONE
                prev[1:] = reg_cold[:-1]

                z_warm, reg_warm, st_warm, jac_warm, _ = par_tbl.eval_numpy(
                    traj, prev_regions=prev, precision="f64", return_jacobian=True
                )
                self.assertTrue(np.all(st_warm == STATUS_HIT_EXPLICIT))
                np.testing.assert_allclose(z_warm, z_cold, atol=1e-11)
                np.testing.assert_allclose(jac_warm, jac_cold, atol=1e-11)

                z_f32, reg_f32, st_f32, jac_f32, _ = par_tbl.eval_numpy(
                    traj.astype(np.float32),
                    prev_regions=prev,
                    precision="f32",
                    return_jacobian=True,
                )
                self.assertTrue(np.all(st_f32 == STATUS_HIT_EXPLICIT))
                np.testing.assert_allclose(z_f32, z_cold, atol=1e-4)
                np.testing.assert_allclose(jac_f32, jac_cold, atol=1e-4)

                # Out-of-domain point returns STATUS_OUT_OF_DOMAIN & zeroed z
                z_ood, reg_ood, st_ood, jac_ood, _ = par_tbl.eval_numpy(
                    np.array([5.0, -5.0]), return_jacobian=True
                )
                self.assertEqual(int(st_ood), STATUS_OUT_OF_DOMAIN)
                self.assertEqual(int(reg_ood), REGION_NONE)
                np.testing.assert_array_equal(z_ood, np.zeros(2))
                np.testing.assert_array_equal(jac_ood, np.zeros((2, 2)))

    def test_pareto_torch_zero_copy_warm_and_autograd(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("PyTorch CUDA not available")

        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            with CudaParetoTable.from_files(sol_path, threads=2) as par_tbl:
                th64 = torch.tensor(
                    [[0.05, -0.05], [0.06, -0.04], [0.85, 0.85], [-0.85, -0.85]],
                    dtype=torch.float64,
                    device="cuda",
                )
                z_cold, reg_cold, jac_cold, t_cold = par_tbl.eval_torch(
                    th64,
                    return_jacobian=True,
                    return_regions=True,
                    record_timing=True,
                )
                self.assertIsNotNone(t_cold)
                self.assertEqual(tuple(z_cold.shape), (4, 2))
                self.assertEqual(tuple(jac_cold.shape), (4, 2, 2))

                # Warm-start with previous regions (100% hit on identical batch)
                z_warm, reg_warm, jac_warm, t_warm = par_tbl.eval_torch(
                    th64,
                    prev_regions=reg_cold,
                    return_jacobian=True,
                    return_regions=True,
                    record_timing=True,
                )
                assert t_warm is not None
                self.assertEqual(t_warm.n_warm_hits, 4)
                torch.testing.assert_close(z_warm, z_cold, atol=1e-11, rtol=0.0)
                torch.testing.assert_close(jac_warm, jac_cold, atol=1e-11, rtol=0.0)

                # Zero-copy float32 path
                th32 = th64.to(torch.float32)
                z32, _, jac32, t32 = par_tbl.eval_torch(
                    th32,
                    prev_regions=reg_cold,
                    return_jacobian=True,
                    record_timing=True,
                )
                assert t32 is not None
                self.assertEqual(t32.n_warm_hits, 4)
                torch.testing.assert_close(z32.to(torch.float64), z_cold, atol=1e-4, rtol=0.0)
                torch.testing.assert_close(jac32.to(torch.float64), jac_cold, atol=1e-4, rtol=0.0)

                # Differentiable autograd check against central finite differences
                th_req = torch.tensor(
                    [[0.05, -0.05], [0.08, 0.02]],
                    dtype=torch.float64,
                    device="cuda",
                    requires_grad=True,
                )
                w = torch.tensor([[1.3, -0.7], [0.4, 1.1]], dtype=torch.float64, device="cuda")
                z_diff = par_tbl.eval_torch_differentiable(th_req)
                loss = (z_diff * w).sum()
                loss.backward()
                assert th_req.grad is not None

                eps = 1e-6
                fd = torch.zeros_like(th_req.grad)
                with torch.no_grad():
                    for b in range(2):
                        for d in range(2):
                            tp = th_req.detach().clone()
                            tm = th_req.detach().clone()
                            tp[b, d] += eps
                            tm[b, d] -= eps
                            zp, _, _, _ = par_tbl.eval_torch(tp)
                            zm, _, _, _ = par_tbl.eval_torch(tm)
                            lp = (zp * w).sum()
                            lm = (zm * w).sum()
                            fd[b, d] = (lp - lm) / (2.0 * eps)
                torch.testing.assert_close(th_req.grad, fd, atol=1e-7, rtol=0.0)

    def test_autograd_on_miss_ood_nan_and_no_laws_and_device_checks(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("PyTorch CUDA not available")

        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            with CudaExplicitTable.from_empqpsol(
                sol_path, precision=CudaPrecision.F64
            ) as exp_tbl, CudaParetoTable.from_files(sol_path, threads=2) as par_tbl:
                # Invalid on_miss rejected upfront
                th_ok = torch.tensor([[0.05, -0.05]], dtype=torch.float64, device="cuda")
                with self.assertRaises(ValueError):
                    par_tbl.eval_torch_differentiable(th_ok, on_miss="bad")
                with self.assertRaises(ValueError):
                    exp_tbl.eval_torch_differentiable(th_ok, on_miss="bad")

                # Batch containing [valid, OOD, NaN, Inf]
                th_mixed = torch.tensor(
                    [
                        [0.05, -0.05],
                        [5.0, -5.0],
                        [float("nan"), 0.0],
                        [float("inf"), 0.0],
                    ],
                    dtype=torch.float64,
                    device="cuda",
                    requires_grad=True,
                )

                for tbl in (exp_tbl, par_tbl):
                    # 1. Default on_miss="nan": valid row exact, OOD/NaN/Inf rows & grads are NaN!
                    th_m = th_mixed.detach().clone().requires_grad_(True)
                    z_nan = tbl.eval_torch_differentiable(th_m)
                    self.assertTrue(bool(torch.isfinite(z_nan[0]).all().item()))
                    self.assertTrue(bool(torch.isnan(z_nan[1]).all().item()))
                    self.assertTrue(bool(torch.isnan(z_nan[2]).all().item()))
                    self.assertTrue(bool(torch.isnan(z_nan[3]).all().item()))

                    # Use linear weights so backward produces exact grad on valid row and NaN on missed rows
                    w = torch.ones_like(z_nan)
                    (z_nan * w).sum().backward()
                    assert th_m.grad is not None
                    self.assertTrue(bool(torch.isfinite(th_m.grad[0]).all().item()))
                    self.assertTrue(bool(torch.isnan(th_m.grad[1]).all().item()))
                    self.assertTrue(bool(torch.isnan(th_m.grad[2]).all().item()))
                    self.assertTrue(bool(torch.isnan(th_m.grad[3]).all().item()))

                    # 1D OOD + NaN also become NaN
                    th_1d_ood = torch.tensor([9.0, -9.0], dtype=torch.float64, device="cuda", requires_grad=True)
                    z_1d = tbl.eval_torch_differentiable(th_1d_ood)
                    self.assertTrue(bool(torch.isnan(z_1d).all().item()))
                    z_1d.sum().backward()
                    assert th_1d_ood.grad is not None
                    self.assertTrue(bool(torch.isnan(th_1d_ood.grad).all().item()))

                    # 2. on_miss="raise" raises ValueError on OOD or NaN
                    with self.assertRaises(ValueError):
                        tbl.eval_torch_differentiable(th_mixed, on_miss="raise")
                    th_nan_only = torch.tensor(
                        [[0.05, -0.05], [float("nan"), 0.0]],
                        dtype=torch.float64,
                        device="cuda",
                    )
                    with self.assertRaises(ValueError):
                        tbl.eval_torch_differentiable(th_nan_only, on_miss="raise")

                    # 3. Explicit opt-in on_miss="zero" zeroes OOD/NaN rows & grads
                    th_z = th_mixed.detach().clone().requires_grad_(True)
                    z_zero = tbl.eval_torch_differentiable(th_z, on_miss="zero")
                    self.assertTrue(bool(torch.isfinite(z_zero[0]).all().item()))
                    torch.testing.assert_close(z_zero[1], torch.zeros(2, dtype=torch.float64, device="cuda"))
                    torch.testing.assert_close(z_zero[2], torch.zeros(2, dtype=torch.float64, device="cuda"))
                    torch.testing.assert_close(z_zero[3], torch.zeros(2, dtype=torch.float64, device="cuda"))
                    (z_zero * w).sum().backward()
                    assert th_z.grad is not None
                    torch.testing.assert_close(th_z.grad[1], torch.zeros(2, dtype=torch.float64, device="cuda"))
                    torch.testing.assert_close(th_z.grad[2], torch.zeros(2, dtype=torch.float64, device="cuda"))

                # 4. CudaExplicitTable without primal laws rejected in eval_torch_differentiable
                old_has_laws = exp_tbl.has_primal_laws
                try:
                    exp_tbl.has_primal_laws = False
                    with self.assertRaises(ValueError):
                        exp_tbl.eval_torch_differentiable(th_ok)
                    with self.assertRaises(ValueError):
                        exp_tbl.eval_torch_differentiable(th_ok, on_miss="zero")
                finally:
                    exp_tbl.has_primal_laws = old_has_laws

                # 5. prev_regions on CPU or mismatched CUDA device rejected
                prev_cpu = torch.zeros((1,), dtype=torch.int32, device="cpu")
                with self.assertRaises(ValueError):
                    par_tbl.eval_torch(th_ok, prev_regions=prev_cpu)

                class _FakeOtherCudaTensor(torch.Tensor):
                    @property
                    def is_cuda(self) -> bool:
                        return True

                    @property
                    def device(self) -> Any:
                        return torch.device("cuda", par_tbl.device_id + 1)

                prev_wrong_gpu = torch.zeros((1,), dtype=torch.int32, device="cuda").as_subclass(
                    _FakeOtherCudaTensor
                )
                with self.assertRaises(ValueError):
                    par_tbl.eval_torch(th_ok, prev_regions=prev_wrong_gpu)

    def test_pareto_torch_default_and_custom_stream_switching(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("PyTorch CUDA not available")

        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            with CudaParetoTable.from_files(sol_path, threads=2) as par_tbl:
                th = torch.tensor(
                    [[0.05, -0.05], [0.85, 0.85], [-0.85, -0.85], [5.0, -5.0]],
                    dtype=torch.float64,
                    device="cuda",
                )
                # Reference on default stream (cuda_stream == 0)
                z_ref, reg_ref, jac_ref, _ = par_tbl.eval_torch(
                    th, return_jacobian=True, return_regions=True
                )

                # Switch between custom non-blocking stream and default stream repeatedly
                custom_stream = torch.cuda.Stream()
                for _ in range(4):
                    with torch.cuda.stream(custom_stream):
                        th_s = th.clone()
                        z_s, reg_s, jac_s, _ = par_tbl.eval_torch(
                            th_s, return_jacobian=True, return_regions=True
                        )
                    custom_stream.synchronize()
                    torch.testing.assert_close(z_s, z_ref, atol=1e-12, rtol=0.0)
                    torch.testing.assert_close(jac_s, jac_ref, atol=1e-12, rtol=0.0)
                    self.assertTrue(bool(torch.equal(reg_s, reg_ref)))

                    # Back to default stream 0 (including OOD row triggering retry path)
                    z_d, reg_d, jac_d, _ = par_tbl.eval_torch(
                        th, return_jacobian=True, return_regions=True
                    )
                    torch.testing.assert_close(z_d, z_ref, atol=1e-12, rtol=0.0)
                    torch.testing.assert_close(jac_d, jac_ref, atol=1e-12, rtol=0.0)
                    self.assertTrue(bool(torch.equal(reg_d, reg_ref)))

    def test_concurrent_eval_and_close_thread_safety(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            par_tbl = CudaParetoTable.from_files(sol_path, threads=2)
            th = np.array([[0.05, -0.05], [0.1, 0.1]], dtype=np.float64)
            errors: list[BaseException] = []

            def worker() -> None:
                try:
                    for _ in range(16):
                        par_tbl.eval_numpy(th)
                except RuntimeError as exc:
                    if "closed" not in str(exc):
                        errors.append(exc)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            par_tbl.close()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])

    def test_cuda_zero_batch_layouts_dtypes_and_lifecycle(self) -> None:
        import gc

        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            base = np.array([[0.1, -0.1], [-0.2, 0.3], [0.5, -0.4], [0.0, 0.0]], dtype=np.float64)

            with CudaExplicitTable.from_empqpsol(
                sol_path, precision=CudaPrecision.F64
            ) as exp_tbl, CudaParetoTable.from_files(sol_path, threads=2) as par_tbl:
                # 1. Fortran-order, strided slice, float32, int64, and 0-batch (0, p) in eval_numpy.
                z_ref, _, _, jac_ref, _ = par_tbl.eval_numpy(base, return_jacobian=True)
                for tbl in (exp_tbl, par_tbl):
                    z_f, _, _, jac_f, _ = tbl.eval_numpy(
                        np.asfortranarray(base), return_jacobian=True
                    )
                    np.testing.assert_allclose(z_f, z_ref, atol=1e-10)
                    np.testing.assert_allclose(jac_f, jac_ref, atol=1e-10)

                    z_s, _, _, _, _ = tbl.eval_numpy(base[::2], return_jacobian=True)
                    np.testing.assert_allclose(z_s, z_ref[::2], atol=1e-10)

                    z_32, _, _, _, _ = tbl.eval_numpy(base.astype(np.float32))
                    np.testing.assert_allclose(z_32, z_ref, atol=1e-5)

                    z_i64, _, _, _, _ = tbl.eval_numpy(np.array([[0, 0], [1, -1]], dtype=np.int64))
                    self.assertEqual(z_i64.shape, (2, 2))

                    for dt in (np.float64, np.float32, np.int64):
                        z0, r0, s0, j0, _ = tbl.eval_numpy(
                            np.empty((0, 2), dtype=dt), return_jacobian=True
                        )
                        self.assertEqual(z0.shape, (0, 2))
                        self.assertEqual(r0.shape, (0,))
                        self.assertEqual(s0.shape, (0,))
                        self.assertEqual(j0.shape, (0, 2, 2))

                # 2. 0-batch (0, p) & non-contiguous slice in eval_torch + eval_torch_differentiable.
                try:
                    import torch
                except ImportError:
                    torch = None  # type: ignore[assignment]
                if torch is not None and torch.cuda.is_available():
                    for tbl in (exp_tbl, par_tbl):
                        for policy in ("nan", "raise", "zero"):
                            th0 = torch.empty(
                                (0, 2), dtype=torch.float64, device="cuda", requires_grad=True
                            )
                            z0 = tbl.eval_torch_differentiable(th0, on_miss=policy)
                            self.assertEqual(tuple(z0.shape), (0, 2))
                            z0.sum().backward()
                            assert th0.grad is not None
                            self.assertEqual(tuple(th0.grad.shape), (0, 2))

                        # Non-contiguous strided CUDA tensor input.
                        th_full = torch.tensor(base, dtype=torch.float64, device="cuda")
                        th_strided = th_full[::2].detach().requires_grad_(True)
                        self.assertFalse(th_strided.is_contiguous())
                        z_str = tbl.eval_torch_differentiable(th_strided, on_miss="raise")
                        self.assertEqual(tuple(z_str.shape), (2, 2))
                        z_str.sum().backward()
                        assert th_strided.grad is not None
                        self.assertTrue(bool(torch.isfinite(th_strided.grad).all().item()))

            # 3. Context-manager exception exit, repeated close(), and GC __del__ safety.
            t_exc = CudaParetoTable.from_files(sol_path, threads=1)
            with self.assertRaises(RuntimeError):
                with t_exc:
                    _ = t_exc.eval_numpy(base)
                    raise RuntimeError("intentional cuda context exit")
            t_exc.close()
            t_exc.close()
            with self.assertRaises(RuntimeError):
                t_exc.eval_numpy(base)
            del t_exc
            gc.collect()

    def test_cuda_real_dtype_prev_regions_validation_and_warmstart_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sol_path = self._build_sol_file(Path(td))
            rng = np.random.default_rng(4242)
            clean = rng.uniform(-0.9, 0.9, size=(128, 2)).astype(np.float64)

            with CudaExplicitTable.from_empqpsol(
                sol_path, precision=CudaPrecision.F64
            ) as exp_tbl, CudaParetoTable.from_files(sol_path, threads=2) as par_tbl:
                # Reject complex, bool, and object arrays without silent truncation or NaN coercion.
                for tbl in (exp_tbl, par_tbl):
                    for bad_th in (
                        np.array([[0.1 + 2.0j, 0.0]], dtype=np.complex128),
                        np.array([[True, False]], dtype=np.bool_),
                        np.array([[None, 0.0]], dtype=object),
                    ):
                        with self.assertRaises(TypeError):
                            tbl.eval_numpy(bad_th)

                # Reject non-integer or out-of-range prev_regions in CudaParetoTable.eval_numpy.
                for bad_prev in (
                    np.array([0.7], dtype=np.float64),
                    np.array([True], dtype=np.bool_),
                    np.array([None], dtype=object),
                ):
                    with self.assertRaises(TypeError):
                        par_tbl.eval_numpy(np.array([[0.1, 0.0]]), prev_regions=bad_prev)
                with self.assertRaises(ValueError):
                    par_tbl.eval_numpy(
                        np.array([[0.1, 0.0]]), prev_regions=np.array([-1], dtype=np.int32)
                    )

                # Cross-batch state isolation: alternate toxic NaN/Inf/OOD/bogus-prev batches with clean batches.
                z_ref, reg_ref, _, jac_ref, _ = par_tbl.eval_numpy(clean, return_jacobian=True)
                bogus_prev = np.array(
                    [REGION_NONE, 0x80000000, par_tbl.n_regions + 50, 0] * 32,
                    dtype=np.uint32,
                )
                for _ in range(4):
                    _ = par_tbl.eval_numpy(np.full((16, 2), np.nan), return_jacobian=True)
                    _ = par_tbl.eval_numpy(np.array([[np.inf, -np.inf]] * 16), return_jacobian=True)
                    _ = par_tbl.eval_numpy(np.array([[99.0, -99.0]] * 16), prev_regions=bogus_prev[:16])
                    _ = exp_tbl.eval_numpy(np.full((16, 2), np.nan), return_jacobian=True)

                    z_p, r_p, st_p, j_p, _ = par_tbl.eval_numpy(
                        clean, prev_regions=bogus_prev, return_jacobian=True
                    )
                    self.assertTrue(np.all(st_p == STATUS_HIT_EXPLICIT))
                    np.testing.assert_allclose(z_p, z_ref, atol=1e-12)
                    np.testing.assert_allclose(j_p, jac_ref, atol=1e-12)
                    np.testing.assert_array_equal(r_p, reg_ref)

                    z_e, _, st_e, _, _ = exp_tbl.eval_numpy(clean)
                    self.assertTrue(np.all(st_e == STATUS_HIT_EXPLICIT))
                    np.testing.assert_allclose(z_e, z_ref, atol=1e-12)

    def test_qplayer_cuda_problem_online_fallback_parity(self) -> None:
        """QpLayer(sol, problem=prob) must match CPU FallbackPolicy.ONLINE on uncovered gaps on CUDA."""
        import empqp

        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("PyTorch CUDA not available")

        A = np.array([[1.0, 1.0], [0.0, 1.0]])
        B = np.array([[0.5], [1.0]])
        prob = empqp.from_linear_mpc(
            A,
            B,
            np.eye(2),
            np.array([[0.2]]),
            N=4,
            u_min=[-1.0],
            u_max=[1.0],
            x_min=[-3.0, -2.0],
            x_max=[3.0, 2.0],
            x_domain_min=[-4.0, -3.0],
            x_domain_max=[4.0, 3.0],
        ).to_problem()
        try:
            sol_full, _ = prob.solve(radius=1e-7, threads=1)
            assert sol_full is not None
            with sol_full:
                radii = sorted(
                    (
                        (sol_full.region_cheb_ball(i)[1], sol_full.region_cheb_ball(i)[0])
                        for i in range(sol_full.num_regions)
                    ),
                    key=lambda x: x[0],
                )
            cutoff = radii[len(radii) // 3][0] * 1.1
            sol_gap, _ = prob.solve(radius=cutoff, strict_radius_cut=True, threads=1)
            assert sol_gap is not None
            with sol_gap:
                with sol_gap.evaluator(fallback=empqp.FallbackPolicy.EXPLICIT_ONLY) as ev:
                    hit_pt = next(
                        c for _, c in reversed(radii)
                        if ev.eval_single(c).status == empqp.EvalStatus.HIT_EXPLICIT
                    )
                    gap_pt = next(
                        c for _, c in radii
                        if ev.eval_single(c).status != empqp.EvalStatus.HIT_EXPLICIT
                    )
                ood_pt = np.array([99.0, 99.0], dtype=np.float64)
                nan_pt = np.array([np.nan, 0.0], dtype=np.float64)

                # 1) 1D & 2D parity on [hit, gap] with on_miss="raise" (f64 and f32)
                for dtype in (torch.float64, torch.float32):
                    atol = 1e-11 if dtype == torch.float64 else 1e-5
                    with empqp.QpLayer(sol_gap, problem=prob, device="cpu", on_miss="raise", threads=1) as lc, \
                         empqp.QpLayer(sol_gap, problem=prob, device="cuda", on_miss="raise", threads=1) as lg:
                        # 1D gap point
                        t1_c = torch.tensor(gap_pt, dtype=dtype, requires_grad=True)
                        t1_g = torch.tensor(gap_pt, dtype=dtype, device="cuda", requires_grad=True)
                        z1_c, z1_g = lc(t1_c), lg(t1_g)
                        np.testing.assert_allclose(z1_g.detach().cpu().numpy(), z1_c.detach().numpy(), atol=atol)
                        z1_c.sum().backward()
                        z1_g.sum().backward()
                        np.testing.assert_allclose(t1_g.grad.cpu().numpy(), t1_c.grad.numpy(), atol=atol)

                        # 2D batch [hit, gap]
                        pts = np.stack([hit_pt, gap_pt], axis=0)
                        t2_c = torch.tensor(pts, dtype=dtype, requires_grad=True)
                        t2_g = torch.tensor(pts, dtype=dtype, device="cuda", requires_grad=True)
                        z2_c, z2_g = lc(t2_c), lg(t2_g)
                        np.testing.assert_allclose(z2_g.detach().cpu().numpy(), z2_c.detach().numpy(), atol=atol)
                        w = torch.linspace(1.0, 2.0, z2_c.numel(), dtype=dtype).reshape_as(z2_c)
                        (z2_c * w).sum().backward()
                        (z2_g * w.cuda()).sum().backward()
                        np.testing.assert_allclose(t2_g.grad.cpu().numpy(), t2_c.grad.numpy(), atol=atol)

                # 2) Mixed batch [hit, gap, ood, nan] with on_miss="nan" — gap recovers, OOD/NaN stay NaN, masked grad zero-poison
                mix = np.stack([hit_pt, gap_pt, ood_pt, nan_pt], axis=0)
                with empqp.QpLayer(sol_gap, problem=prob, device="cpu", on_miss="nan", threads=1) as lc, \
                     empqp.QpLayer(sol_gap, problem=prob, device="cuda", on_miss="nan", threads=1) as lg:
                    tm_c = torch.tensor(mix, dtype=torch.float64, requires_grad=True)
                    tm_g = torch.tensor(mix, dtype=torch.float64, device="cuda", requires_grad=True)
                    zm_c, zm_g = lc(tm_c), lg(tm_g)
                    z_c_np, z_g_np = zm_c.detach().numpy(), zm_g.detach().cpu().numpy()
                    np.testing.assert_allclose(z_g_np[:2], z_c_np[:2], atol=1e-11)
                    self.assertTrue(np.all(np.isnan(z_c_np[2:])) and np.all(np.isnan(z_g_np[2:])))
                    # Masked loss over valid rows must produce clean finite gradients (0 on rows 2,3)
                    valid_c = torch.isfinite(zm_c).all(dim=-1)
                    valid_g = torch.isfinite(zm_g).all(dim=-1)
                    zm_c[valid_c].sum().backward()
                    zm_g[valid_g].sum().backward()
                    np.testing.assert_allclose(tm_g.grad.cpu().numpy(), tm_c.grad.numpy(), atol=1e-11)
                    np.testing.assert_array_equal(tm_g.grad.cpu().numpy()[2:], np.zeros((2, 2)))

                # 3) OOD still raises under on_miss="raise" (even with problem=prob)
                with empqp.QpLayer(sol_gap, problem=prob, device="cuda", on_miss="raise", threads=1) as lg:
                    with self.assertRaises(ValueError):
                        _ = lg(torch.tensor(ood_pt[None, :], dtype=torch.float64, device="cuda"))

                # 4) Early close of parent sol/prob must not UAF CUDA fallback layer
                lg_owned = empqp.QpLayer(sol_gap, problem=prob, device="cuda", on_miss="raise", threads=1)
        finally:
            prob.close()
        with lg_owned:
            z_after = lg_owned(torch.tensor(gap_pt[None, :], dtype=torch.float64, device="cuda"))
            self.assertTrue(torch.isfinite(z_after).all().item())
            # Closing fallback evaluator must immediately reflect in `closed` and fail closed in forward().
            lg_owned._fallback_evaluator.close()
            self.assertTrue(lg_owned.closed)
            with self.assertRaises(RuntimeError):
                _ = lg_owned(torch.tensor(gap_pt[None, :], dtype=torch.float64, device="cuda"))


if __name__ == "__main__":
    unittest.main()
