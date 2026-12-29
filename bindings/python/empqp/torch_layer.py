"""Unified CPU and CUDA differentiable PyTorch QP layers for ``empQP``.

Lazily imports PyTorch so ``import empqp`` works without PyTorch installed:
- :func:`torch_eval`: functional differentiable QP evaluation on CPU or CUDA.
- :class:`QpLayer`: ``torch.nn.Module`` wrapping an explicit :class:`empqp.Solution`
  with exact active-set analytical Jacobians ``F_z = dz*/dtheta`` on both CPU and GPU.
"""

from __future__ import annotations

import threading
from typing import Any, Optional, Tuple, Union

from ._ffi import EvalStatus, Evaluator, FallbackPolicy, Problem, Solution
from .cuda import CudaParetoTable, _validate_on_miss, is_cuda_available

_TORCH_LOCK = threading.Lock()
_CPU_AUTOGRAD_FN: Any = None
_QP_LAYER_CLS: Any = None


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "empqp PyTorch layers require PyTorch; install with `pip install \"empqp[torch]\"`."
        ) from exc
    return torch


def _require_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "empqp CPU PyTorch evaluation requires NumPy; install with `pip install numpy`."
        ) from exc
    return np


def _get_cpu_autograd_fn(torch_mod: Any) -> Any:
    global _CPU_AUTOGRAD_FN
    if _CPU_AUTOGRAD_FN is not None:
        return _CPU_AUTOGRAD_FN
    with _TORCH_LOCK:
        if _CPU_AUTOGRAD_FN is None:

            class _EmpqpCpuAutogradFn(torch_mod.autograd.Function):
                @staticmethod
                def forward(
                    ctx: Any,
                    theta: Any,
                    evaluator: Evaluator,
                    threads: int,
                    on_miss: str,
                ) -> Any:
                    np = _require_numpy()
                    th_det = theta.detach()
                    squeeze = th_det.ndim == 1
                    if squeeze:
                        if th_det.shape[0] != evaluator.p:
                            raise ValueError(
                                f"expected theta shape ({evaluator.p},), got {tuple(th_det.shape)}"
                            )
                        th_2d = th_det.unsqueeze(0)
                    elif th_det.ndim == 2 and th_det.shape[1] == evaluator.p:
                        th_2d = th_det
                    else:
                        raise ValueError(
                            f"expected theta shape (B, {evaluator.p}), got {tuple(th_det.shape)}"
                        )

                    th_np = np.ascontiguousarray(th_2d.cpu().numpy(), dtype=np.float64)
                    b = int(th_np.shape[0])
                    if b == 0:
                        z_empty = torch_mod.empty(
                            (0, evaluator.n), dtype=theta.dtype, device=theta.device
                        )
                        fz_empty = torch_mod.empty(
                            (0, evaluator.n, evaluator.p),
                            dtype=theta.dtype,
                            device=theta.device,
                        )
                        ctx.save_for_backward(fz_empty)
                        return z_empty

                    finite_rows = np.all(np.isfinite(th_np), axis=1)
                    if not bool(np.all(finite_rows)):
                        if on_miss == "raise":
                            n_bad = int(b - np.count_nonzero(finite_rows))
                            raise ValueError(
                                f"Differentiable QP layer encountered {n_bad} non-finite "
                                f"query(s) with on_miss='raise'"
                            )
                        safe_np = th_np.copy()
                        safe_np[~finite_rows] = 0.0
                    else:
                        safe_np = th_np

                    res = evaluator.eval_batch(
                        safe_np, threads=threads, return_jacobian=True
                    )
                    assert res.status is not None and res.fz_jacobian is not None
                    hit_mask = (
                        (res.status == int(EvalStatus.HIT_EXPLICIT))
                        | (res.status == int(EvalStatus.HIT_ONLINE_FALLBACK))
                    ) & finite_rows
                    miss_mask = ~hit_mask

                    z_np = res.z.copy()
                    fz_np = res.fz_jacobian.copy()
                    if bool(np.any(miss_mask)):
                        if on_miss == "raise":
                            n_miss = int(np.count_nonzero(miss_mask))
                            raise ValueError(
                                f"Differentiable QP layer encountered {n_miss} missed / "
                                f"out-of-domain query(s) with on_miss='raise'"
                            )
                        fill = float("nan") if on_miss == "nan" else 0.0
                        z_np[miss_mask] = fill
                        fz_np[miss_mask] = fill

                    z_t = torch_mod.from_numpy(z_np).to(dtype=theta.dtype, device=theta.device)
                    fz_t = torch_mod.from_numpy(fz_np).to(
                        dtype=theta.dtype, device=theta.device
                    )
                    if squeeze:
                        z_t = z_t.squeeze(0)
                        fz_t = fz_t.squeeze(0)
                    ctx.save_for_backward(fz_t)
                    return z_t

                @staticmethod
                def backward(ctx: Any, grad_z: Any) -> Tuple[Any, None, None, None]:
                    (fz,) = ctx.saved_tensors
                    if grad_z.ndim == 1:
                        grad_th = torch_mod.mv(fz.transpose(0, 1), grad_z)
                    else:
                        grad_th = torch_mod.bmm(grad_z.unsqueeze(1), fz).squeeze(1)
                    return grad_th, None, None, None

            _CPU_AUTOGRAD_FN = _EmpqpCpuAutogradFn
        return _CPU_AUTOGRAD_FN


def _resolve_device_str(torch_mod: Any, device: Union[str, Any]) -> Tuple[str, int]:
    """Normalize ``device`` ('auto', 'cpu', 'cuda', 'cuda:N', or torch.device) -> (type, index)."""
    if isinstance(device, torch_mod.device):
        dev_type = device.type
        if dev_type == "cpu":
            return "cpu", 0
        if dev_type == "cuda":
            idx = device.index if device.index is not None else torch_mod.cuda.current_device()
            return "cuda", int(idx)
        raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', or 'cuda'")

    if not isinstance(device, str):
        raise TypeError(f"`device` must be a str or torch.device, got {type(device).__name__}")
    norm = device.strip().lower()
    if norm == "auto":
        if torch_mod.cuda.is_available() and is_cuda_available():
            return "cuda", int(torch_mod.cuda.current_device())
        return "cpu", 0
    if norm == "cpu":
        return "cpu", 0
    if norm == "cuda" or norm.startswith("cuda:"):
        dev = torch_mod.device(norm)
        if not torch_mod.cuda.is_available() or not is_cuda_available():
            raise RuntimeError(
                f"CUDA device {device!r} requested, but torch.cuda.is_available()="
                f"{torch_mod.cuda.is_available()} and empqp.is_cuda_available()="
                f"{is_cuda_available()}. Install the GPU package with `pip install \"empqp[cuda]\"`."
            )
        idx = dev.index if dev.index is not None else torch_mod.cuda.current_device()
        return "cuda", int(idx)
    raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', or 'cuda'")


def torch_eval(
    sol: Solution,
    theta: Any,
    *,
    device: Union[str, Any] = "auto",
    on_miss: str = "raise",
    threads: int = 1,
    prev_regions: Optional[Any] = None,
) -> Any:
    """Differentiable PyTorch QP evaluation on CPU or CUDA with exact interior Jacobians.

    Returns the exact analytical Jacobian ``F_r = dz*/dtheta`` of the active critical
    region inside each region interior. The piecewise-affine optimizer may be
    non-differentiable on region boundaries; backward uses the region selected by the
    evaluator.

    Parameters
    ----------
    sol:
        Explicit :class:`empqp.Solution` produced by ``prob.solve(...)``.
    theta:
        PyTorch tensor of shape ``(p,)`` or ``(B, p)`` (``float32`` or ``float64``).
    device:
        ``"auto"`` (default — matches ``theta.device``), ``"cpu"``, or ``"cuda"`` / ``"cuda:N"``.
    on_miss:
        Handling for out-of-domain / non-finite queries: ``"raise"`` (default), ``"nan"``, or ``"zero"``.
    threads:
        CPU worker threads (used for CPU evaluation or GPU index build).
    prev_regions:
        Optional CUDA tensor of previous-step region IDs for warm-started GPU evaluation.
    """
    torch = _require_torch()
    policy = _validate_on_miss(on_miss)
    if not isinstance(theta, torch.Tensor):
        raise TypeError(f"`theta` must be a torch.Tensor, got {type(theta).__name__}")
    if theta.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"`theta` must have float32 or float64 dtype, got {theta.dtype}")

    if isinstance(device, str) and device.strip().lower() == "auto":
        if theta.is_cuda:
            if not is_cuda_available():
                raise RuntimeError(
                    "`theta` is on CUDA, but empqp CUDA support is unavailable. "
                    "Install `pip install \"empqp[cuda]\"` or move `theta` to CPU."
                )
            dev_type = "cuda"
            dev_idx = (
                int(theta.device.index)
                if theta.device.index is not None
                else int(torch.cuda.current_device())
            )
        else:
            dev_type = "cpu"
            dev_idx = 0
    else:
        dev_type, dev_idx = _resolve_device_str(torch, device)

    if dev_type == "cuda":
        if not theta.is_cuda:
            raise ValueError("`theta` must be a CUDA tensor when `device='cuda'`")
        table = sol._get_cached_cuda_table(device_id=dev_idx, threads=threads)
        return table.eval_torch_differentiable(
            theta, prev_regions=prev_regions, on_miss=policy
        )

    if theta.is_cuda:
        raise ValueError("`theta` must be a CPU tensor when `device='cpu'`")
    ev = sol._get_default_evaluator()
    fn = _get_cpu_autograd_fn(torch)
    return fn.apply(theta, ev, int(threads), policy)


def _get_qp_layer_cls() -> type:
    """Lazily construct and cache ``QpLayer(torch.nn.Module)``."""
    global _QP_LAYER_CLS
    if _QP_LAYER_CLS is not None:
        return _QP_LAYER_CLS
    torch = _require_torch()
    with _TORCH_LOCK:
        if _QP_LAYER_CLS is None:

            class QpLayer(torch.nn.Module):
                """Differentiable ``torch.nn.Module`` wrapping an explicit :class:`empqp.Solution`.

                Uses the exact analytical Jacobian ``F_r = dz*/dtheta`` of the selected affine
                critical region inside each region interior (on switching boundaries, backward
                uses the region selected by the evaluator). Automatically runs on CUDA when
                both PyTorch CUDA and ``empqp-cuda`` are available, or on CPU otherwise.
                """

                def __init__(
                    self,
                    sol: Solution,
                    *,
                    problem: Optional[Problem] = None,
                    device: Union[str, Any] = "auto",
                    on_miss: str = "raise",
                    threads: int = 1,
                ) -> None:
                    super().__init__()
                    self._on_miss = _validate_on_miss(on_miss)
                    self._threads = int(threads)
                    self._n = int(sol.n)
                    self._p = int(sol.p)
                    self._num_regions = int(sol.num_regions)
                    dev_type, dev_idx = _resolve_device_str(torch, device)
                    self._backend = dev_type
                    self._device = (
                        torch.device(f"cuda:{dev_idx}")
                        if dev_type == "cuda"
                        else torch.device("cpu")
                    )
                    self._evaluator: Optional[Evaluator] = None
                    self._cuda_table: Optional[CudaParetoTable] = None

                    if dev_type == "cuda":
                        self._cuda_table = CudaParetoTable.from_solution(
                            sol, prob=problem, device_id=dev_idx, threads=self._threads
                        )
                    else:
                        fb = (
                            FallbackPolicy.ONLINE
                            if problem is not None
                            else FallbackPolicy.EXPLICIT_ONLY
                        )
                        self._evaluator = Evaluator(sol, problem=problem, fallback=fb)

                @property
                def n(self) -> int:
                    return self._n

                @property
                def p(self) -> int:
                    return self._p

                @property
                def num_regions(self) -> int:
                    return self._num_regions

                @property
                def device(self) -> Any:
                    return self._device

                @property
                def backend(self) -> str:
                    return self._backend

                @property
                def on_miss(self) -> str:
                    return self._on_miss

                @property
                def closed(self) -> bool:
                    if self._backend == "cuda":
                        return self._cuda_table is None or self._cuda_table._handle is None
                    return self._evaluator is None or self._evaluator.closed

                def close(self) -> None:
                    ev = getattr(self, "_evaluator", None)
                    self._evaluator = None
                    if ev is not None:
                        ev.close()
                    tbl = getattr(self, "_cuda_table", None)
                    self._cuda_table = None
                    if tbl is not None:
                        tbl.close()

                def __enter__(self) -> "QpLayer":
                    return self

                def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                    self.close()

                def __del__(self) -> None:
                    self.close()

                def forward(
                    self, theta: Any, *, prev_regions: Optional[Any] = None
                ) -> Any:
                    if not isinstance(theta, torch.Tensor):
                        raise TypeError(
                            f"`theta` must be a torch.Tensor, got {type(theta).__name__}"
                        )
                    if theta.dtype not in (torch.float32, torch.float64):
                        raise TypeError(
                            f"`theta` must have float32 or float64 dtype, got {theta.dtype}"
                        )
                    if self._backend == "cuda":
                        if self._cuda_table is None:
                            raise RuntimeError("QpLayer has been closed")
                        if not theta.is_cuda:
                            raise ValueError(
                                f"QpLayer resides on {self._device}, but received a CPU tensor"
                            )
                        return self._cuda_table.eval_torch_differentiable(
                            theta, prev_regions=prev_regions, on_miss=self._on_miss
                        )
                    if self._evaluator is None:
                        raise RuntimeError("QpLayer has been closed")
                    if theta.is_cuda:
                        raise ValueError(
                            "QpLayer resides on CPU, but received a CUDA tensor; "
                            "create QpLayer(..., device='cuda') or move `theta` to CPU"
                        )
                    fn = _get_cpu_autograd_fn(torch)
                    return fn.apply(theta, self._evaluator, self._threads, self._on_miss)

                def extra_repr(self) -> str:
                    return (
                        f"p={self._p}, n={self._n}, regions={self._num_regions}, "
                        f"device={self._device}, on_miss={self._on_miss!r}"
                    )

            _QP_LAYER_CLS = QpLayer
        return _QP_LAYER_CLS


def __getattr__(name: str) -> Any:
    if name == "QpLayer":
        return _get_qp_layer_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["QpLayer", "torch_eval"]
