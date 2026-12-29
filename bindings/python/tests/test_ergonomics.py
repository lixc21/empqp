"""Unit tests for pure-Python convenience wrappers in ``empqp``."""

from __future__ import annotations

import importlib.machinery
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402

import empqp  # noqa: E402
from empqp import cuda as empqp_cuda  # noqa: E402


def _make_2d_box_problem() -> empqp.Problem:
    return empqp.Problem.from_dense(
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
    )


class TestSolutionAndMpcErgonomics(unittest.TestCase):
    def test_solution_eval_1d_2d_and_lifecycle(self) -> None:
        with _make_2d_box_problem() as prob:
            sol, stats = prob.solve(threads=2, verify=True)
            assert sol is not None and stats.verify_passed
            with sol:
                r1 = sol.eval(np.array([0.05, -0.05]))
                self.assertIsInstance(r1, empqp.SingleEvalResult)
                self.assertEqual(r1.status, empqp.EvalStatus.HIT_EXPLICIT)

                pts = np.array([[0.05, -0.05], [0.85, 0.10], [-0.8, -0.8]], dtype=np.float64)
                rb = sol.eval(pts, return_jacobian=True, threads=2)
                self.assertIsInstance(rb, empqp.BatchEvalResult)
                self.assertEqual(rb.z.shape, (3, 2))
                self.assertEqual(rb.fz_jacobian.shape, (3, 2, 2))
                np.testing.assert_allclose(rb.z[0], r1.z, atol=1e-12)

                # Pure Python lists also auto-dispatch cleanly.
                r1_list = sol.eval([0.05, -0.05])
                self.assertIsInstance(r1_list, empqp.SingleEvalResult)
                np.testing.assert_allclose(r1_list.z, r1.z, atol=1e-12)

                rb_list = sol.eval([[0.05, -0.05], [0.85, 0.10]])
                self.assertIsInstance(rb_list, empqp.BatchEvalResult)
                self.assertEqual(rb_list.z.shape, (2, 2))

                # 1D with return_jacobian=True raises ValueError.
                with self.assertRaises(ValueError):
                    sol.eval(np.array([0.05, -0.05]), return_jacobian=True)

                # Cached evaluator exists and is cleaned up on close().
                cached_ev = sol._default_eval
                self.assertIsNotNone(cached_ev)
                assert cached_ev is not None
                self.assertFalse(cached_ev.closed)

            self.assertTrue(sol.closed)
            self.assertTrue(cached_ev.closed)
            with self.assertRaises(empqp.EmpqpError) as ctx:
                sol.eval([0.05, -0.05])
            self.assertEqual(ctx.exception.code, empqp.ErrorCode.NULL)

    def test_mpc_bounds_and_dare(self) -> None:
        A = np.array([[1.0, 0.5], [0.0, 1.0]])
        B = np.array([[0.125], [0.5]])
        Q = np.diag([4.0, 1.0])
        R = np.array([[0.2]])

        P = empqp.dare(A, B, Q, R)
        self.assertEqual(P.shape, (2, 2))
        np.testing.assert_allclose(P, P.T, atol=1e-13)
        # Verify discrete algebraic Riccati residual.
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        rhs = Q + A.T @ P @ (A - B @ K)
        np.testing.assert_allclose(P, rhs, atol=1e-11)
        # Accessible via empqp.mpc.dare too.
        np.testing.assert_array_equal(P, empqp.mpc.dare(A, B, Q, R))

        mpc = empqp.LinearMpc.from_state_space(
            A, B, Q, R, N=3, P=P, u_min=-1.0, u_max=1.0, x_min=[-4.0, -2.0], x_max=[4.0, 2.0]
        )
        lb, ub = mpc.bounds
        mats = mpc.condense()
        np.testing.assert_array_equal(lb, mats["lb_th"])
        np.testing.assert_array_equal(ub, mats["ub_th"])
        # Returned bounds are copies, not aliases.
        lb[0] = 999.0
        self.assertEqual(mpc.bounds[0][0], -4.0)

    def test_solution_plot_forwarding(self) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            self.skipTest("matplotlib not installed")

        with _make_2d_box_problem() as prob:
            sol, _ = prob.solve(threads=2, verify=True)
            assert sol is not None
            with sol:
                fig1, _ = sol.plot_regions()
                fig2, _ = sol.plot_control(output_index=0)
                fig3, _ = sol.plot_control(output_index=0, surface_3d=True)
                plt.close(fig1)
                plt.close(fig2)
                plt.close(fig3)

    def test_cuda_discovery_finds_companion_empqp_cuda_package(self) -> None:
        import types

        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "empqp_cuda"
            libs_dir = pkg_dir / "_libs"
            libs_dir.mkdir(parents=True)
            init_py = pkg_dir / "__init__.py"
            init_py.write_text(f'__version__ = "{empqp.__version__}"\n', encoding="utf-8")
            lib_name = empqp_cuda._platform_lib_names()[0]
            bundled = libs_dir / lib_name
            bundled.write_bytes(b"stub")

            fake_spec = importlib.machinery.ModuleSpec("empqp_cuda", loader=None, origin=str(init_py))
            fake_mod_ok = types.SimpleNamespace(__version__=empqp.__version__)
            fake_mod_bad = types.SimpleNamespace(__version__="0.9.0")
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("EMPQP_CUDA_LIB", "EMPQP_LIB_PATH", "EMPQP_LIB_DIR")
            }
            fake_here = Path(tmp) / "isolated" / "empqp" / "cuda.py"
            fake_here.parent.mkdir(parents=True)
            fake_here.write_text("", encoding="utf-8")

            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(empqp_cuda, "__file__", str(fake_here)), \
                 mock.patch.object(empqp_cuda.importlib.util, "find_spec", return_value=fake_spec), \
                 mock.patch.dict(sys.modules, {"empqp_cuda": fake_mod_ok}):
                found = empqp_cuda._find_library()
                self.assertEqual(Path(found).resolve(), bundled.resolve())

            # Version mismatch between empqp and empqp-cuda must fail loudly.
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(empqp_cuda, "__file__", str(fake_here)), \
                 mock.patch.object(empqp_cuda.importlib.util, "find_spec", return_value=fake_spec), \
                 mock.patch.dict(sys.modules, {"empqp_cuda": fake_mod_bad}):
                with self.assertRaises(ImportError):
                    empqp_cuda._find_library()


class TestTorchErgonomics(unittest.TestCase):
    def _require_torch(self):
        try:
            import torch

            return torch
        except ImportError:
            self.skipTest("PyTorch not installed")

    def test_torch_eval_and_qp_layer_cpu(self) -> None:
        torch = self._require_torch()
        with _make_2d_box_problem() as prob:
            sol, stats = prob.solve(threads=2, verify=True)
            assert sol is not None and stats.verify_passed
            with sol:
                th = torch.tensor(
                    [[0.05, -0.05], [0.85, 0.10], [0.55, 0.75]],
                    dtype=torch.float64,
                    requires_grad=True,
                )
                target = torch.tensor(
                    [[0.10, -0.20], [0.25, 0.05], [-0.10, 0.15]],
                    dtype=torch.float64,
                )
                z = empqp.torch_eval(sol, th, device="cpu", on_miss="raise")
                loss = 0.5 * ((z - target) ** 2).sum()
                loss.backward()
                assert th.grad is not None
                grad_analytic = th.grad.detach().clone()

                # Central finite-difference verification
                eps = 1e-6
                fd = torch.zeros_like(grad_analytic)
                with torch.no_grad():
                    for i in range(th.shape[0]):
                        for j in range(th.shape[1]):
                            tp = th.detach().clone()
                            tm = th.detach().clone()
                            tp[i, j] += eps
                            tm[i, j] -= eps
                            lp = 0.5 * ((empqp.torch_eval(sol, tp) - target) ** 2).sum()
                            lm = 0.5 * ((empqp.torch_eval(sol, tm) - target) ** 2).sum()
                            fd[i, j] = (lp - lm) / (2.0 * eps)
                torch.testing.assert_close(grad_analytic, fd, atol=1e-6, rtol=0.0)

                # 1D input and float32 support
                th_1d = torch.tensor([0.05, -0.05], dtype=torch.float32, requires_grad=True)
                z_1d = empqp.torch_eval(sol, th_1d)
                self.assertEqual(tuple(z_1d.shape), (2,))
                self.assertEqual(z_1d.dtype, torch.float32)
                z_1d.sum().backward()
                assert th_1d.grad is not None and th_1d.grad.shape == (2,)

                # on_miss policies on CPU
                th_ood = torch.tensor([[0.05, -0.05], [5.0, -5.0]], dtype=torch.float64)
                with self.assertRaises(ValueError):
                    empqp.torch_eval(sol, th_ood, on_miss="raise")
                z_nan = empqp.torch_eval(sol, th_ood, on_miss="nan")
                self.assertTrue(bool(torch.isnan(z_nan[1]).all().item()))
                z_zero = empqp.torch_eval(sol, th_ood, on_miss="zero")
                torch.testing.assert_close(z_zero[1], torch.zeros(2, dtype=torch.float64))

                # QpLayer is a real torch.nn.Module usable in nn.Sequential and outlives sol.close().
                layer = empqp.QpLayer(sol, device="cpu", on_miss="raise")
                self.assertIsInstance(layer, torch.nn.Module)
                self.assertEqual(layer.backend, "cpu")
                model = torch.nn.Sequential(
                    torch.nn.Linear(2, 2, dtype=torch.float64),
                    layer,
                )
                with torch.no_grad():
                    model[0].weight.copy_(torch.eye(2, dtype=torch.float64) * 0.5)
                    model[0].bias.zero_()
            # sol is now closed; layer must remain fully operational.
            self.assertTrue(sol.closed)
            x_in = torch.tensor([[0.1, -0.1], [0.4, 0.2]], dtype=torch.float64)
            out = model(x_in)
            out.sum().backward()
            self.assertIsNotNone(model[0].weight.grad)
            layer.close()
            self.assertTrue(layer.closed)

    def test_cuda_from_solution_and_qp_layer_gpu(self) -> None:
        torch = self._require_torch()
        if not (torch.cuda.is_available() and empqp.is_cuda_available()):
            self.skipTest("CUDA GPU or empqp-cuda not available")

        with _make_2d_box_problem() as prob:
            sol, stats = prob.solve(threads=2, verify=True)
            assert sol is not None and stats.verify_passed
            with sol:
                with empqp.CudaParetoTable.from_solution(sol, threads=2) as tbl:
                    self.assertEqual((tbl.n, tbl.p), (2, 2))
                    th_gpu = torch.tensor(
                        [[0.05, -0.05], [0.85, 0.10]],
                        dtype=torch.float64,
                        device="cuda",
                        requires_grad=True,
                    )
                    z_tbl = tbl.eval_torch_differentiable(th_gpu, on_miss="raise")
                    z_fn = empqp.torch_eval(sol, th_gpu, on_miss="raise")
                    torch.testing.assert_close(z_fn, z_tbl, atol=1e-12, rtol=0.0)
                    z_fn.sum().backward()
                    assert th_gpu.grad is not None
                    self.assertTrue(bool(torch.isfinite(th_gpu.grad).all().item()))

                with empqp.QpLayer(sol, device="cuda", on_miss="raise") as layer:
                    self.assertEqual(layer.backend, "cuda")
                    th_l = torch.tensor(
                        [[0.05, -0.05], [0.55, 0.75]],
                        dtype=torch.float64,
                        device="cuda",
                        requires_grad=True,
                    )
                    z_l = layer(th_l)
                    z_l.sum().backward()
                    assert th_l.grad is not None
                    self.assertTrue(bool(torch.isfinite(th_l.grad).all().item()))


if __name__ == "__main__":
    unittest.main()
