"""Unified CPU and CUDA differentiable PyTorch QP layers for ``empQP``.

Lazily imports PyTorch so ``import empqp`` works without PyTorch installed:
- :func:`torch_eval`: functional differentiable QP evaluation on CPU or CUDA.
- :class:`QpLayer`: ``torch.nn.Module`` wrapping an explicit :class:`empqp.Solution`
  with exact active-set analytical Jacobians ``F_z = dz*/dtheta`` on both CPU and GPU.
"""

from __future__ import annotations

import threading
from typing import Any, Optional, Tuple, Union

from ._ffi import (
    REGION_NONE,
    EvalStatus,
    Evaluator,
    FallbackPolicy,
    Problem,
    Solution,
    _check_u32,
)
from .cuda import (
    CudaParetoTable,
    _apply_autograd_miss_backward,
    _apply_autograd_miss_policy,
    _validate_on_miss,
    is_cuda_available,
)

_TORCH_LOCK = threading.Lock()
_CPU_AUTOGRAD_FN: Any = None
_CUDA_FALLBACK_AUTOGRAD_FN: Any = None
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
                        miss_empty = torch_mod.zeros(
                            (0,), dtype=torch_mod.bool, device=theta.device
                        )
                        ctx.on_miss = on_miss
                        ctx.save_for_backward(fz_empty, miss_empty)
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
                        if on_miss == "nan":
                            z_np[miss_mask] = float("nan")
                            # Keep saved Jacobian finite (0.0) on missed rows so masked-out
                            # losses (grad_z[miss] == 0) never trigger 0.0 * NaN = NaN gradient
                            # poisoning; unmasked non-zero grad_z[miss] still propagates NaN.
                            fz_np[miss_mask] = 0.0
                        else:
                            z_np[miss_mask] = 0.0
                            fz_np[miss_mask] = 0.0

                    z_t = torch_mod.from_numpy(z_np).to(dtype=theta.dtype, device=theta.device)
                    fz_t = torch_mod.from_numpy(fz_np).to(
                        dtype=theta.dtype, device=theta.device
                    )
                    miss_t = torch_mod.from_numpy(np.ascontiguousarray(miss_mask)).to(
                        dtype=torch_mod.bool, device=theta.device
                    )
                    if squeeze:
                        z_t = z_t.squeeze(0)
                        fz_t = fz_t.squeeze(0)
                        miss_t = miss_t.squeeze(0)
                    ctx.on_miss = on_miss
                    ctx.save_for_backward(fz_t, miss_t)
                    return z_t

                @staticmethod
                def backward(ctx: Any, grad_z: Any) -> Tuple[Any, None, None, None]:
                    fz, miss_mask = ctx.saved_tensors
                    if grad_z.ndim == 1:
                        grad_th = torch_mod.mv(fz.transpose(0, 1), grad_z)
                    else:
                        grad_th = torch_mod.bmm(grad_z.unsqueeze(1), fz).squeeze(1)
                    if ctx.on_miss == "nan":
                        nan_val = torch_mod.tensor(
                            float("nan"), dtype=grad_th.dtype, device=grad_th.device
                        )
                        if grad_z.ndim == 1:
                            poison = miss_mask & (grad_z != 0).any()
                            grad_th = torch_mod.where(poison, nan_val, grad_th)
                        else:
                            poison = miss_mask & (grad_z != 0).any(dim=-1)
                            grad_th = torch_mod.where(poison.unsqueeze(-1), nan_val, grad_th)
                    return grad_th, None, None, None

            _CPU_AUTOGRAD_FN = _EmpqpCpuAutogradFn
        return _CPU_AUTOGRAD_FN


def _get_cuda_fallback_autograd_fn(torch_mod: Any) -> Any:
    global _CUDA_FALLBACK_AUTOGRAD_FN
    if _CUDA_FALLBACK_AUTOGRAD_FN is not None:
        return _CUDA_FALLBACK_AUTOGRAD_FN
    with _TORCH_LOCK:
        if _CUDA_FALLBACK_AUTOGRAD_FN is None:

            class _EmpqpCudaFallbackFn(torch_mod.autograd.Function):
                @staticmethod
                def forward(
                    ctx: Any,
                    th: Any,
                    table: CudaParetoTable,
                    fallback_ev: Evaluator,
                    prev_regions: Optional[Any],
                    threads: int,
                    on_miss: str,
                ) -> Any:
                    th_det = th.detach()
                    z, reg, fz, _ = table.eval_torch(
                        th_det,
                        prev_regions=prev_regions,
                        return_jacobian=True,
                        return_regions=True,
                        record_timing=False,
                    )
                    squeeze = th_det.ndim == 1
                    if squeeze:
                        finite = torch_mod.isfinite(th_det).all()
                    else:
                        finite = torch_mod.isfinite(th_det).all(dim=-1)
                    reg_miss = (reg.to(torch_mod.int64) & 0xFFFFFFFF) == REGION_NONE
                    need_fb = reg_miss & finite
                    has_fb = (
                        bool(need_fb.item())
                        if squeeze
                        else (need_fb.numel() > 0 and bool(need_fb.any().item()))
                    )
                    if has_fb:
                        np = _require_numpy()
                        if squeeze:
                            th_fb_np = np.ascontiguousarray(
                                th_det.unsqueeze(0).cpu().numpy(), dtype=np.float64
                            )
                            fb_res = fallback_ev.eval_batch(
                                th_fb_np, threads=threads, return_jacobian=True
                            )
                            assert (
                                fb_res.status is not None
                                and fb_res.fz_jacobian is not None
                            )
                            hit0 = int(fb_res.status[0]) in (
                                int(EvalStatus.HIT_EXPLICIT),
                                int(EvalStatus.HIT_ONLINE_FALLBACK),
                            )
                            if hit0:
                                z = torch_mod.from_numpy(fb_res.z[0].copy()).to(
                                    dtype=z.dtype, device=z.device
                                )
                                fz = torch_mod.from_numpy(
                                    fb_res.fz_jacobian[0].copy()
                                ).to(dtype=fz.dtype, device=fz.device)
                                reg = torch_mod.zeros_like(reg)
                        else:
                            fb_idx = torch_mod.nonzero(need_fb, as_tuple=False).squeeze(
                                -1
                            )
                            th_fb_np = np.ascontiguousarray(
                                th_det.index_select(0, fb_idx).cpu().numpy(),
                                dtype=np.float64,
                            )
                            fb_res = fallback_ev.eval_batch(
                                th_fb_np, threads=threads, return_jacobian=True
                            )
                            assert (
                                fb_res.status is not None
                                and fb_res.fz_jacobian is not None
                            )
                            fb_hit = (
                                (fb_res.status == int(EvalStatus.HIT_EXPLICIT))
                                | (fb_res.status == int(EvalStatus.HIT_ONLINE_FALLBACK))
                            )
                            if bool(np.any(fb_hit)):
                                hit_local = torch_mod.from_numpy(
                                    np.flatnonzero(fb_hit).astype(np.int64)
                                ).to(device=th_det.device)
                                hit_rows = fb_idx.index_select(0, hit_local)
                                z = z.clone()
                                fz = fz.clone()
                                reg = (reg.to(torch_mod.int64) & 0xFFFFFFFF).clone()
                                z.index_copy_(
                                    0,
                                    hit_rows,
                                    torch_mod.from_numpy(
                                        np.ascontiguousarray(fb_res.z[fb_hit])
                                    ).to(dtype=z.dtype, device=z.device),
                                )
                                fz.index_copy_(
                                    0,
                                    hit_rows,
                                    torch_mod.from_numpy(
                                        np.ascontiguousarray(fb_res.fz_jacobian[fb_hit])
                                    ).to(dtype=fz.dtype, device=fz.device),
                                )
                                reg.index_fill_(0, hit_rows, 0)

                    z, fz, miss_mask = _apply_autograd_miss_policy(
                        torch_mod, th_det, z, fz, reg, on_miss
                    )
                    ctx.on_miss = on_miss
                    ctx.save_for_backward(fz, miss_mask)
                    return z

                @staticmethod
                def backward(
                    ctx: Any, grad_z: Any
                ) -> Tuple[Any, None, None, None, None, None]:
                    fz, miss_mask = ctx.saved_tensors
                    if grad_z.ndim == 1:
                        grad_th = torch_mod.mv(fz.transpose(0, 1), grad_z)
                    else:
                        grad_th = torch_mod.bmm(grad_z.unsqueeze(1), fz).squeeze(1)
                    grad_th = _apply_autograd_miss_backward(
                        torch_mod, grad_z, grad_th, miss_mask, ctx.on_miss
                    )
                    return grad_th, None, None, None, None, None

            _CUDA_FALLBACK_AUTOGRAD_FN = _EmpqpCudaFallbackFn
        return _CUDA_FALLBACK_AUTOGRAD_FN


def _resolve_device_str(torch_mod: Any, device: Union[str, Any]) -> Tuple[str, int]:
    """Normalize ``device`` ('auto', 'cpu', 'cuda', 'cuda:N', or torch.device) -> (type, index)."""
    if isinstance(device, torch_mod.device):
        dev_type = device.type
        if dev_type == "cpu":
            return "cpu", 0
        if dev_type == "cuda":
            if not torch_mod.cuda.is_available() or not is_cuda_available():
                raise RuntimeError(
                    f"CUDA device {device!r} requested, but torch.cuda.is_available()="
                    f"{torch_mod.cuda.is_available()} and empqp.is_cuda_available()="
                    f"{is_cuda_available()}. Install the GPU package with `pip install \"empqp[cuda]\"`."
                )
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
    if norm in ("cpu", "cpu:0"):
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
    if not isinstance(sol, Solution):
        raise TypeError(f"`sol` must be an empqp.Solution instance, got {type(sol).__name__}")
    threads_u32 = _check_u32(threads, "threads")
    policy = _validate_on_miss(on_miss)
    if not isinstance(theta, torch.Tensor):
        raise TypeError(f"`theta` must be a torch.Tensor, got {type(theta).__name__}")
    if theta.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"`theta` must have float32 or float64 dtype, got {theta.dtype}")

    if isinstance(device, str) and device.strip().lower() == "auto":
        if theta.device.type == "cuda":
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
        elif theta.device.type == "cpu":
            dev_type = "cpu"
            dev_idx = 0
        else:
            raise ValueError(
                f"Unsupported tensor device {theta.device!r}; expected a CPU or CUDA tensor"
            )
    else:
        dev_type, dev_idx = _resolve_device_str(torch, device)

    if dev_type == "cuda":
        if theta.device.type != "cuda":
            raise ValueError(
                f"`theta` must be a CUDA tensor when `device='cuda'`, got {theta.device}"
            )
        table = sol._get_cached_cuda_table(device_id=dev_idx, threads=threads_u32)
        return table.eval_torch_differentiable(
            theta, prev_regions=prev_regions, on_miss=policy
        )

    if theta.device.type != "cpu":
        raise ValueError(
            f"`theta` must be a CPU tensor when `device='cpu'`, got {theta.device}"
        )
    ev = sol._get_default_evaluator()
    fn = _get_cpu_autograd_fn(torch)
    return fn.apply(theta, ev, threads_u32, policy)


class _UnavailableQpLayer:
    """Placeholder exported as ``empqp.QpLayer`` when PyTorch is not installed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _require_torch()


_UnavailableQpLayer.__name__ = "QpLayer"
_UnavailableQpLayer.__qualname__ = "QpLayer"


def _get_qp_layer_cls() -> type:
    """Lazily construct and cache ``QpLayer(torch.nn.Module)``."""
    global _QP_LAYER_CLS
    if _QP_LAYER_CLS is not None:
        return _QP_LAYER_CLS
    try:
        torch = _require_torch()
    except ImportError:
        return _UnavailableQpLayer
    with _TORCH_LOCK:
        if _QP_LAYER_CLS is None:

            _object_setattr = object.__setattr__

            class QpLayer(torch.nn.Module):
                """Differentiable ``torch.nn.Module`` wrapping an explicit :class:`empqp.Solution`.

                Uses the exact analytical Jacobian ``F_r = dz*/dtheta`` of the selected affine
                critical region inside each region interior (on switching boundaries, backward
                uses the region selected by the evaluator). Automatically runs on CUDA when
                both PyTorch CUDA and ``empqp-cuda`` are available, or on CPU otherwise.
                Passing ``problem`` enables ``FallbackPolicy.ONLINE`` on interior explicit
                misses consistently on both CPU and CUDA backends (note: CPU tightens explicit
                hit slack to ``1e-12`` to catch sub-``1e-8`` skipped thin slits, whereas CUDA
                uses ``CudaParetoTable``'s default ``~1e-8`` explicit lookup tolerance).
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
                    if not isinstance(sol, Solution):
                        raise TypeError(
                            f"`sol` must be an empqp.Solution instance, got {type(sol).__name__}"
                        )
                    if problem is not None and not isinstance(problem, Problem):
                        raise TypeError(
                            f"`problem` must be an empqp.Problem instance or None, got {type(problem).__name__}"
                        )
                    self._on_miss = _validate_on_miss(on_miss)
                    self._threads = _check_u32(threads, "threads")
                    self._n = int(sol.n)
                    self._p = int(sol.p)
                    self._num_regions = int(sol.num_regions)
                    dev_type, dev_idx = _resolve_device_str(torch, device)
                    self._backend = dev_type
                    self._has_fallback = problem is not None
                    self._device = (
                        torch.device(f"cuda:{dev_idx}")
                        if dev_type == "cuda"
                        else torch.device("cpu")
                    )
                    _object_setattr(self, "_evaluator", None)
                    _object_setattr(self, "_cuda_table", None)
                    _object_setattr(self, "_fallback_evaluator", None)

                    if dev_type == "cuda":
                        tbl = CudaParetoTable.from_solution(
                            sol, prob=problem, device_id=dev_idx, threads=self._threads
                        )
                        _object_setattr(self, "_cuda_table", tbl)
                        if problem is not None:
                            try:
                                fb_ev = Evaluator(
                                    sol,
                                    problem=problem,
                                    fallback=FallbackPolicy.ONLINE,
                                    threads=self._threads,
                                )
                            except Exception:
                                _object_setattr(self, "_cuda_table", None)
                                tbl.close()
                                raise
                            _object_setattr(self, "_fallback_evaluator", fb_ev)
                    else:
                        fb = (
                            FallbackPolicy.ONLINE
                            if problem is not None
                            else FallbackPolicy.EXPLICIT_ONLY
                        )
                        _object_setattr(
                            self,
                            "_evaluator",
                            Evaluator(sol, problem=problem, fallback=fb, threads=self._threads),
                        )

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
                    d = self.__dict__
                    if d.get("_backend") == "cuda":
                        tbl = d.get("_cuda_table")
                        if tbl is None or tbl._handle is None:
                            return True
                        if d.get("_has_fallback"):
                            fb_ev = d.get("_fallback_evaluator")
                            return fb_ev is None or fb_ev.closed
                        return False
                    ev = d.get("_evaluator")
                    return ev is None or ev.closed

                def close(self) -> None:
                    # Bypass torch.nn.Module.__getattr__ / __setattr__ so cleanup never touches
                    # module globals in torch.nn.modules.module that may already be None during
                    # Python interpreter shutdown. Clear `_cuda_table` before `_fallback_evaluator`
                    # so concurrent `forward()` never observes a live table with a cleared fallback.
                    d = self.__dict__
                    tbl = d.get("_cuda_table")
                    if tbl is not None:
                        _object_setattr(self, "_cuda_table", None)
                        tbl.close()
                    fb_ev = d.get("_fallback_evaluator")
                    if fb_ev is not None:
                        _object_setattr(self, "_fallback_evaluator", None)
                        fb_ev.close()
                    ev = d.get("_evaluator")
                    if ev is not None:
                        _object_setattr(self, "_evaluator", None)
                        ev.close()

                def __enter__(self) -> "QpLayer":
                    if self.closed:
                        raise RuntimeError("QpLayer has been closed")
                    return self

                def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                    self.close()

                def __del__(self) -> None:
                    try:
                        self.close()
                    except Exception:
                        pass

                def _check_target_device(self, target_device: Any) -> None:
                    if target_device is None:
                        return
                    target = torch.device(target_device)
                    cur = self._device
                    if target.type not in ("cpu", "cuda"):
                        raise RuntimeError(
                            f"QpLayer only supports CPU and CUDA devices "
                            f"(currently {cur}; cannot move to {target})."
                        )
                    if target.type != cur.type:
                        raise RuntimeError(
                            f"QpLayer device is fixed at construction (currently {cur}); "
                            f"cannot move to {target}. Construct a new "
                            f"QpLayer(sol, device={str(target)!r}) instead."
                        )
                    if target.type == "cuda":
                        target_idx = (
                            int(target.index)
                            if target.index is not None
                            else int(torch.cuda.current_device())
                        )
                        cur_idx = int(cur.index) if cur.index is not None else 0
                        if target_idx != cur_idx:
                            raise RuntimeError(
                                f"QpLayer CUDA device is fixed at construction (currently {cur}); "
                                f"cannot move to cuda:{target_idx}. Construct a new "
                                f"QpLayer(sol, device='cuda:{target_idx}') instead."
                            )

                def _apply(self, fn: Any, recurse: bool = True) -> "QpLayer":
                    probe = torch.empty(0, dtype=torch.float64, device=self._device)
                    moved = fn(probe)
                    if isinstance(moved, torch.Tensor):
                        if moved.dtype not in (torch.float32, torch.float64):
                            raise TypeError(
                                f"QpLayer only supports torch.float32 and torch.float64, "
                                f"got {moved.dtype}"
                            )
                        self._check_target_device(moved.device)
                    return super()._apply(fn, recurse=recurse)

                def to(self, *args: Any, **kwargs: Any) -> "QpLayer":
                    target_dev: Any = kwargs.get("device")
                    target_dtype: Any = kwargs.get("dtype")
                    other = kwargs.get("other")
                    if isinstance(other, torch.Tensor):
                        target_dev = other.device
                        target_dtype = other.dtype
                    for arg in args:
                        if isinstance(arg, torch.Tensor):
                            target_dev = arg.device
                            target_dtype = arg.dtype
                        elif isinstance(arg, torch.dtype):
                            target_dtype = arg
                        elif isinstance(arg, (torch.device, str)):
                            target_dev = arg
                        elif isinstance(arg, int) and not isinstance(arg, bool):
                            target_dev = torch.device(f"cuda:{arg}")
                    if target_dtype is not None and target_dtype not in (
                        torch.float32,
                        torch.float64,
                    ):
                        raise TypeError(
                            f"QpLayer only supports torch.float32 and torch.float64, got {target_dtype}"
                        )
                    self._check_target_device(target_dev)
                    return super().to(*args, **kwargs)

                def cuda(self, device: Optional[Union[int, Any]] = None) -> "QpLayer":
                    if device is None:
                        target = torch.device("cuda")
                    elif isinstance(device, int) and not isinstance(device, bool):
                        target = torch.device(f"cuda:{device}")
                    else:
                        target = torch.device(device)
                    self._check_target_device(target)
                    return super().cuda(device)

                def cpu(self) -> "QpLayer":
                    self._check_target_device(torch.device("cpu"))
                    return super().cpu()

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
                        tbl = self._cuda_table
                        if tbl is None:
                            raise RuntimeError("QpLayer has been closed")
                        if theta.device.type != "cuda":
                            raise ValueError(
                                f"QpLayer resides on {self._device}, but received a tensor on "
                                f"{theta.device}"
                            )
                        if self._has_fallback:
                            fb_ev = self._fallback_evaluator
                            if fb_ev is None or fb_ev.closed:
                                raise RuntimeError("QpLayer has been closed")
                            fn_fb = _get_cuda_fallback_autograd_fn(torch)
                            return fn_fb.apply(
                                theta,
                                tbl,
                                fb_ev,
                                prev_regions,
                                self._threads,
                                self._on_miss,
                            )
                        return tbl.eval_torch_differentiable(
                            theta, prev_regions=prev_regions, on_miss=self._on_miss
                        )
                    ev = self._evaluator
                    if ev is None:
                        raise RuntimeError("QpLayer has been closed")
                    if theta.device.type != "cpu":
                        raise ValueError(
                            f"QpLayer resides on CPU, but received a tensor on {theta.device}; "
                            "create QpLayer(..., device='cuda') or move `theta` to CPU"
                        )
                    fn = _get_cpu_autograd_fn(torch)
                    return fn.apply(theta, ev, self._threads, self._on_miss)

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


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = ["QpLayer", "torch_eval"]
