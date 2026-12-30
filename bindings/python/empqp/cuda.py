"""Standalone CUDA Python wrapper for `empqp-cuda` (NumPy + zero-copy PyTorch GPU tensors).

Provides:
- `CudaExplicitTable`: loads `.empqpsol` explicit solutions onto NVIDIA GPUs via
  `libempqp_cuda` (`ctypes`, zero Python build dependencies).
- `CudaParetoTable`: zero-duplication `ExactSearchIndex` GPU engine supporting million-region
  exact FP64 certification, O(1) trajectory warm-start (`prev_regions`), FP32/FP64 zero-copy
  PyTorch CUDA tensors, and exact analytical Jacobians `F_z = dz*/dtheta`.
- `eval_numpy`: host-staged pinned DMA batch evaluation for NumPy arrays with timing breakdown.
- `eval_torch`: zero-copy GPU-resident evaluation directly on CUDA `torch.Tensor` pointers
  (`tensor.data_ptr()` on `torch.cuda.current_stream()`), with 0 PCIe transfers.
- `eval_torch_differentiable`: exact differentiable PyTorch autograd layer using active affine
  Jacobians `F_z = dz*/dtheta` exported directly from the GPU lookup kernel.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
from enum import IntEnum
import importlib.util
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, List, Optional, Tuple


class CudaPrecision(IntEnum):
    F32 = 0
    F64 = 1
    MIXED_F32_F64 = 2


class CudaKernelPath(IntEnum):
    SHARED_MEMORY_RESIDENT = 0
    GLOBAL_L2_FLAT_BVH = 1


REGION_NONE = 0xFFFFFFFF
STATUS_HIT_EXPLICIT = 0
STATUS_OUT_OF_DOMAIN = 3


class _CTiming(ctypes.Structure):
    _fields_ = [
        ("h2d_ms", ctypes.c_double),
        ("kernel_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("kernel_qps_per_sec", ctypes.c_double),
        ("qps_per_sec", ctypes.c_double),
    ]


class _CTableMeta(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_uint32),
        ("p", ctypes.c_uint32),
        ("n_regions", ctypes.c_uint32),
        ("n_bvh_nodes", ctypes.c_uint32),
        ("n_halfspaces", ctypes.c_uint32),
        ("precision", ctypes.c_uint32),
        ("kernel_path", ctypes.c_uint32),
        ("has_primal_laws", ctypes.c_uint32),
        ("vram_bytes", ctypes.c_uint64),
        ("smem_bytes", ctypes.c_uint64),
    ]


class _CParetoMeta(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_uint32),
        ("m", ctypes.c_uint32),
        ("p", ctypes.c_uint32),
        ("n_regions", ctypes.c_uint32),
        ("vram_bytes", ctypes.c_uint64),
        ("tree_bytes", ctypes.c_uint64),
        ("hot_hrep_bytes", ctypes.c_uint64),
        ("hot_law_bytes", ctypes.c_uint64),
        ("bvh_bytes", ctypes.c_uint64),
        ("cold_i8_bytes", ctypes.c_uint64),
        ("active_sets_bytes", ctypes.c_uint64),
        ("qp_core_bytes", ctypes.c_uint64),
        ("exact_hrep_bytes", ctypes.c_uint64),
    ]


class _CParetoTiming(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("mqps", ctypes.c_double),
        ("route_ms", ctypes.c_double),
        ("sort_ms", ctypes.c_double),
        ("leaf8_hot_ms", ctypes.c_double),
        ("extra_nbr_esc_ms", ctypes.c_double),
        ("p2_trav_ms", ctypes.c_double),
        ("p2_cert_ms", ctypes.c_double),
        ("p2_retry_ms", ctypes.c_double),
        ("n_miss1", ctypes.c_uint32),
        ("n_esc", ctypes.c_uint32),
        ("n_p2_miss", ctypes.c_uint32),
        ("n_p2_retry", ctypes.c_uint32),
        ("n_warm_hits", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class CudaTiming:
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    total_ms: float
    kernel_qps_per_sec: float
    qps_per_sec: float

    @classmethod
    def _from_c(cls, raw: _CTiming) -> "CudaTiming":
        return cls(
            h2d_ms=float(raw.h2d_ms),
            kernel_ms=float(raw.kernel_ms),
            d2h_ms=float(raw.d2h_ms),
            total_ms=float(raw.total_ms),
            kernel_qps_per_sec=float(raw.kernel_qps_per_sec),
            qps_per_sec=float(raw.qps_per_sec),
        )


@dataclass(frozen=True)
class CudaParetoTiming:
    total_ms: float
    mqps: float
    route_ms: float
    sort_ms: float
    leaf8_hot_ms: float
    extra_nbr_esc_ms: float
    p2_trav_ms: float
    p2_cert_ms: float
    p2_retry_ms: float
    n_miss1: int
    n_esc: int
    n_p2_miss: int
    n_p2_retry: int
    n_warm_hits: int

    @classmethod
    def _from_c(cls, raw: _CParetoTiming) -> "CudaParetoTiming":
        return cls(
            total_ms=float(raw.total_ms),
            mqps=float(raw.mqps),
            route_ms=float(raw.route_ms),
            sort_ms=float(raw.sort_ms),
            leaf8_hot_ms=float(raw.leaf8_hot_ms),
            extra_nbr_esc_ms=float(raw.extra_nbr_esc_ms),
            p2_trav_ms=float(raw.p2_trav_ms),
            p2_cert_ms=float(raw.p2_cert_ms),
            p2_retry_ms=float(raw.p2_retry_ms),
            n_miss1=int(raw.n_miss1),
            n_esc=int(raw.n_esc),
            n_p2_miss=int(raw.n_p2_miss),
            n_p2_retry=int(raw.n_p2_retry),
            n_warm_hits=int(raw.n_warm_hits),
        )


@dataclass(frozen=True)
class CudaIndexMemoryReport:
    tree_bytes: int
    hot_hrep_bytes: int
    hot_law_bytes: int
    bvh_bytes: int
    cold_i8_bytes: int
    active_sets_bytes: int
    qp_core_bytes: int
    exact_hrep_bytes: int
    total_vram_bytes: int


_DLL_DIR_HANDLES: List[Any] = []
_DLL_DIRS_ADDED: set[str] = set()
_DLL_LOCK = threading.Lock()


def _platform_lib_names() -> List[str]:
    if sys.platform == "win32":
        return ["empqp_cuda.dll"]
    if sys.platform == "darwin":
        return ["libempqp_cuda.dylib"]
    return ["libempqp_cuda.so"]


def _verify_companion_cuda_version() -> None:
    """Ensure the companion ``empqp_cuda`` package version matches ``empqp.__version__``."""
    from . import __version__ as empqp_version

    cuda_ver: Optional[str] = None
    try:
        import importlib

        mod = importlib.import_module("empqp_cuda")
        v = getattr(mod, "__version__", None)
        if isinstance(v, str) and v:
            cuda_ver = v
    except Exception:
        cuda_ver = None

    if cuda_ver is None:
        try:
            import importlib.metadata

            cuda_ver = importlib.metadata.version("empqp-cuda")
        except Exception:
            cuda_ver = None

    if cuda_ver is not None and cuda_ver != empqp_version:
        raise ImportError(
            f"empqp-cuda=={cuda_ver} does not match empqp=={empqp_version}; "
            f"install matching versions with `pip install empqp-cuda=={empqp_version}`."
        )


def _companion_cuda_lib_dirs() -> List[Path]:
    """Locate `_libs/` inside the optional companion `empqp-cuda` package (`empqp_cuda`)."""
    dirs: List[Path] = []
    try:
        spec = importlib.util.find_spec("empqp_cuda")
    except (ImportError, ValueError):
        return dirs
    if spec is None:
        return dirs
    if spec.origin:
        pkg_dir = Path(spec.origin).resolve().parent
        dirs.append(pkg_dir / "_libs")
        dirs.append(pkg_dir)
    elif spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc).resolve()
            dirs.append(p / "_libs")
            dirs.append(p)
    return dirs


def _register_windows_dll_dirs(lib_path: Optional[Path] = None) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dirs: List[Path] = []
    if lib_path is not None:
        dirs.append(lib_path.parent)
    dirs.append(Path(__file__).resolve().parent / "_libs")
    dirs.extend(_companion_cuda_lib_dirs())
    for var in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(var)
        if val:
            dirs.append(Path(val) / "bin")
    env_dir = os.environ.get("EMPQP_LIB_DIR")
    if env_dir:
        dirs.append(Path(env_dir))

    with _DLL_LOCK:
        for d in dirs:
            if not d.is_dir():
                continue
            key = str(d.resolve())
            if key in _DLL_DIRS_ADDED:
                continue
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(key))
                _DLL_DIRS_ADDED.add(key)
            except OSError:
                pass


def _find_library(lib_path: Optional[str | os.PathLike[str]] = None) -> Path | str:
    names = _platform_lib_names()

    if lib_path is not None:
        p = Path(lib_path)
        if not p.is_file():
            raise FileNotFoundError(f"empqp-cuda library not found at {p}")
        return p

    env_cuda = os.environ.get("EMPQP_CUDA_LIB")
    if env_cuda:
        p = Path(env_cuda)
        if not p.is_file():
            raise FileNotFoundError(f"EMPQP_CUDA_LIB points to missing file: {p}")
        return p

    env_lib_path = os.environ.get("EMPQP_LIB_PATH")
    if env_lib_path:
        p = Path(env_lib_path)
        if p.is_file() and p.name.lower() in {n.lower() for n in names}:
            return p
        if p.is_dir():
            for name in names:
                cand = p / name
                if cand.is_file():
                    return cand

    env_dir = os.environ.get("EMPQP_LIB_DIR")
    if env_dir:
        base = Path(env_dir)
        for name in names:
            cand = base / name
            if cand.is_file():
                return cand

    here = Path(__file__).resolve()
    companion_dirs = _companion_cuda_lib_dirs()
    companion_set = {str(d) for d in companion_dirs}
    search_roots: List[Path] = [here.parent / "_libs", *companion_dirs, here.parent]
    for parent in list(here.parents)[:5]:
        search_roots.append(parent / "target" / "release")
        search_roots.append(parent / "target" / "debug")
        search_roots.append(parent / "crates" / "empqp-cuda" / "target" / "release")
        search_roots.append(parent / "crates" / "empqp-cuda" / "target" / "debug")

    seen: set[str] = set()
    for root in search_roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        for name in names:
            cand = root / name
            if cand.is_file():
                if key in companion_set:
                    _verify_companion_cuda_version()
                return cand

    found = ctypes.util.find_library("empqp_cuda")
    if found:
        return found

    raise FileNotFoundError(
        f"Could not locate the empQP CUDA native library ({' / '.join(names)}). "
        "Install the companion CUDA package with `pip install \"empqp[cuda]\"`, "
        "or build locally with `EMPQP_CUDA_STATIC_CUDART=1 cargo build --release -p empqp-cuda --features cuda` "
        "and set EMPQP_CUDA_LIB or EMPQP_LIB_DIR."
    )


def _load_cdll(lib_path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
    resolved = _find_library(lib_path)
    if isinstance(resolved, Path):
        _register_windows_dll_dirs(resolved)
        lib = ctypes.CDLL(str(resolved))
    else:
        _register_windows_dll_dirs(None)
        lib = ctypes.CDLL(resolved)

    lib.empqp_cuda_rs_is_available.argtypes = []
    lib.empqp_cuda_rs_is_available.restype = ctypes.c_int32

    lib.empqp_cuda_rs_last_error.argtypes = []
    lib.empqp_cuda_rs_last_error.restype = ctypes.c_char_p

    lib.empqp_cuda_rs_table_from_empqpsol.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.empqp_cuda_rs_table_from_empqpsol.restype = ctypes.c_int32

    lib.empqp_cuda_rs_table_free.argtypes = [ctypes.c_void_p]
    lib.empqp_cuda_rs_table_free.restype = None

    lib.empqp_cuda_rs_table_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CTableMeta),
    ]
    lib.empqp_cuda_rs_table_meta.restype = ctypes.c_int32

    for fname in ("empqp_cuda_rs_eval_device_f32", "empqp_cuda_rs_eval_device_f64"):
        fn = getattr(lib, fname)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_CTiming),
        ]
        fn.restype = ctypes.c_int32

    for fname in ("empqp_cuda_rs_eval_host_f32", "empqp_cuda_rs_eval_host_f64"):
        fn = getattr(lib, fname)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_CTiming),
        ]
        fn.restype = ctypes.c_int32

    # Pareto-Slim C ABI bindings
    if hasattr(lib, "empqp_cuda_rs_pareto_from_files"):
        lib.empqp_cuda_rs_pareto_from_files.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.empqp_cuda_rs_pareto_from_files.restype = ctypes.c_int32

        lib.empqp_cuda_rs_pareto_free.argtypes = [ctypes.c_void_p]
        lib.empqp_cuda_rs_pareto_free.restype = None

        lib.empqp_cuda_rs_pareto_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_CParetoMeta),
        ]
        lib.empqp_cuda_rs_pareto_meta.restype = ctypes.c_int32

        for fname in (
            "empqp_cuda_rs_pareto_eval_device_f64",
            "empqp_cuda_rs_pareto_eval_device_f32",
        ):
            fn = getattr(lib, fname)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(_CParetoTiming),
            ]
            fn.restype = ctypes.c_int32

        for fname in (
            "empqp_cuda_rs_pareto_eval_host_f64",
            "empqp_cuda_rs_pareto_eval_host_f32_io",
        ):
            fn = getattr(lib, fname)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(_CTiming),
            ]
            fn.restype = ctypes.c_int32

    return lib


def is_cuda_available(lib_path: Optional[str | os.PathLike[str]] = None) -> bool:
    """Return True if `empqp_cuda` shared library is found and built with a visible CUDA GPU."""
    try:
        lib = _load_cdll(lib_path)
        return bool(lib.empqp_cuda_rs_is_available())
    except (FileNotFoundError, OSError):
        return False


_AUTOGRAD_FN_LOCK = threading.Lock()
_AUTOGRAD_FN: Any = None
_PARETO_AUTOGRAD_FN: Any = None


_VALID_ON_MISS = ("nan", "raise", "zero")


def _validate_on_miss(on_miss: str) -> str:
    if not isinstance(on_miss, str) or on_miss not in _VALID_ON_MISS:
        raise ValueError(
            f"on_miss must be one of {_VALID_ON_MISS!r}, got {on_miss!r}"
        )
    return on_miss


def _encode_path(path: str | os.PathLike[str]) -> bytes:
    raw = os.fsencode(os.fspath(path))
    if b"\x00" in raw:
        raise ValueError("path must not contain embedded NUL bytes")
    return raw


def _apply_autograd_miss_policy(
    torch_mod: Any,
    th_det: Any,
    z: Any,
    fz: Any,
    reg: Any,
    on_miss: str,
) -> Tuple[Any, Any, Any]:
    """Handle OOD / infeasible / non-finite queries explicitly in autograd forward."""
    if th_det.ndim == 1:
        nonfinite = ~torch_mod.isfinite(th_det).all()
    else:
        nonfinite = ~torch_mod.isfinite(th_det).all(dim=-1)
    reg_miss = (reg.to(torch_mod.int64) & 0xFFFFFFFF) == REGION_NONE
    miss_mask = reg_miss | nonfinite

    if on_miss == "raise":
        n_miss = int(miss_mask.sum().item()) if miss_mask.ndim > 0 else int(bool(miss_mask.item()))
        if n_miss > 0:
            raise ValueError(
                f"eval_torch_differentiable encountered {n_miss} missed / out-of-domain / "
                f"non-finite query(s) with on_miss='raise'"
            )
        return z, fz, miss_mask

    zero_val = torch_mod.tensor(0.0, dtype=z.dtype, device=z.device)
    if on_miss == "nan":
        nan_val = torch_mod.tensor(float("nan"), dtype=z.dtype, device=z.device)
        # Keep saved Jacobian finite (0.0) on missed rows so masked-out losses
        # (grad_z[miss] == 0) never produce 0.0 * NaN = NaN gradient poisoning;
        # unmasked non-zero grad_z[miss] still propagates NaN in backward().
        if th_det.ndim == 1:
            z = torch_mod.where(miss_mask, nan_val, z)
            fz = torch_mod.where(miss_mask, zero_val, fz)
        else:
            z = torch_mod.where(miss_mask.unsqueeze(-1), nan_val, z)
            fz = torch_mod.where(miss_mask.unsqueeze(-1).unsqueeze(-1), zero_val, fz)
        return z, fz, miss_mask

    # on_miss == "zero": explicit opt-in zeroing on miss / non-finite inputs.
    if th_det.ndim == 1:
        z = torch_mod.where(miss_mask, zero_val, z)
        fz = torch_mod.where(miss_mask, zero_val, fz)
    else:
        z = torch_mod.where(miss_mask.unsqueeze(-1), zero_val, z)
        fz = torch_mod.where(miss_mask.unsqueeze(-1).unsqueeze(-1), zero_val, fz)
    return z, fz, miss_mask


def _apply_autograd_miss_backward(
    torch_mod: Any,
    grad_z: Any,
    grad_th: Any,
    miss_mask: Any,
    on_miss: str,
) -> Any:
    """Propagate NaN only to missed rows with non-zero upstream gradient."""
    if on_miss != "nan":
        return grad_th
    nan_val = torch_mod.tensor(float("nan"), dtype=grad_th.dtype, device=grad_th.device)
    if grad_z.ndim == 1:
        poison = miss_mask & (grad_z != 0).any()
        return torch_mod.where(poison, nan_val, grad_th)
    poison = miss_mask & (grad_z != 0).any(dim=-1)
    return torch_mod.where(poison.unsqueeze(-1), nan_val, grad_th)


def _get_autograd_fn(torch_mod: Any) -> Any:
    global _AUTOGRAD_FN
    if _AUTOGRAD_FN is not None:
        return _AUTOGRAD_FN
    with _AUTOGRAD_FN_LOCK:
        if _AUTOGRAD_FN is None:

            class _EmpqpCudaFn(torch_mod.autograd.Function):
                @staticmethod
                def forward(
                    ctx: Any,
                    th: Any,
                    table: "CudaExplicitTable",
                    on_miss: str,
                ) -> Any:
                    if not table.has_primal_laws:
                        raise ValueError(
                            "CudaExplicitTable has no primal laws (has_primal_laws == False); "
                            "eval_torch_differentiable requires primal laws"
                        )
                    th_det = th.detach()
                    z, reg, _, fz, _ = table.eval_torch(
                        th_det,
                        return_jacobian=True,
                        return_regions=True,
                        return_status=False,
                        record_timing=False,
                    )
                    z, fz, miss_mask = _apply_autograd_miss_policy(
                        torch_mod, th_det, z, fz, reg, on_miss
                    )
                    ctx.on_miss = on_miss
                    ctx.save_for_backward(fz, miss_mask)
                    return z

                @staticmethod
                def backward(ctx: Any, grad_z: Any) -> Tuple[Any, None, None]:
                    fz, miss_mask = ctx.saved_tensors
                    if grad_z.ndim == 1:
                        grad_th = torch_mod.mv(fz.transpose(0, 1), grad_z)
                    else:
                        grad_th = torch_mod.bmm(grad_z.unsqueeze(1), fz).squeeze(1)
                    grad_th = _apply_autograd_miss_backward(
                        torch_mod, grad_z, grad_th, miss_mask, ctx.on_miss
                    )
                    return grad_th, None, None

            _AUTOGRAD_FN = _EmpqpCudaFn
        return _AUTOGRAD_FN


def _get_pareto_autograd_fn(torch_mod: Any) -> Any:
    global _PARETO_AUTOGRAD_FN
    if _PARETO_AUTOGRAD_FN is not None:
        return _PARETO_AUTOGRAD_FN
    with _AUTOGRAD_FN_LOCK:
        if _PARETO_AUTOGRAD_FN is None:

            class _EmpqpParetoCudaFn(torch_mod.autograd.Function):
                @staticmethod
                def forward(
                    ctx: Any,
                    th: Any,
                    table: "CudaParetoTable",
                    prev_regions: Optional[Any],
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
                    z, fz, miss_mask = _apply_autograd_miss_policy(
                        torch_mod, th_det, z, fz, reg, on_miss
                    )
                    ctx.on_miss = on_miss
                    ctx.save_for_backward(fz, miss_mask)
                    return z

                @staticmethod
                def backward(ctx: Any, grad_z: Any) -> Tuple[Any, None, None, None]:
                    fz, miss_mask = ctx.saved_tensors
                    if grad_z.ndim == 1:
                        grad_th = torch_mod.mv(fz.transpose(0, 1), grad_z)
                    else:
                        grad_th = torch_mod.bmm(grad_z.unsqueeze(1), fz).squeeze(1)
                    grad_th = _apply_autograd_miss_backward(
                        torch_mod, grad_z, grad_th, miss_mask, ctx.on_miss
                    )
                    return grad_th, None, None, None

            _PARETO_AUTOGRAD_FN = _EmpqpParetoCudaFn
        return _PARETO_AUTOGRAD_FN


def _validate_device_id(device_id: int) -> int:
    if (
        isinstance(device_id, bool)
        or not isinstance(device_id, int)
        or not (0 <= device_id <= 0x7FFFFFFF)
    ):
        raise ValueError(
            f"device_id must be a non-negative 32-bit int, got {device_id!r}"
        )
    return int(device_id)


def _validate_threads(threads: int) -> int:
    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or not (0 <= threads <= 0xFFFFFFFF)
    ):
        raise ValueError(f"threads must be a non-negative int, got {threads!r}")
    return int(threads)


def _check_bool_flag(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"`{name}` must be a bool, got {type(val).__name__}")
    return val


def _as_real_contiguous(np_mod: Any, obj: Any, dtype: Any, name: str) -> Any:
    """Validate real numeric dtype (no complex/bool/object) and return aligned C-contiguous array."""
    if isinstance(obj, np_mod.ndarray):
        if obj.dtype.kind not in ("f", "i", "u"):
            raise TypeError(
                f"`{name}` must have a real numeric dtype (float or int), got {obj.dtype}"
            )
        arr = (
            obj
            if (obj.dtype == dtype and obj.flags.c_contiguous and obj.flags.aligned)
            else np_mod.ascontiguousarray(obj, dtype=dtype)
        )
    else:
        raw = np_mod.asarray(obj)
        if raw.dtype.kind not in ("f", "i", "u"):
            raise TypeError(
                f"`{name}` must contain real numeric values (float or int), got dtype {raw.dtype}"
            )
        arr = np_mod.ascontiguousarray(raw, dtype=dtype)
    if not arr.flags.aligned:
        arr = np_mod.array(arr, dtype=dtype, order="C", copy=True)
    return arr


def _as_prev_regions_u32(np_mod: Any, prev_regions: Any, expected_b: int, squeeze: bool) -> Any:
    """Validate integer `prev_regions` array (rejecting floats/bools/complex/objects/out-of-range)."""
    raw = prev_regions if isinstance(prev_regions, np_mod.ndarray) else np_mod.asarray(prev_regions)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"`prev_regions` must have an integer dtype (uint32/int32/int64), got {raw.dtype}"
        )
    if squeeze and raw.ndim == 0:
        raw = raw.reshape(1)
    if raw.ndim != 1 or raw.shape[0] != expected_b:
        raise ValueError(f"expected prev_regions shape ({expected_b},), got {raw.shape}")
    if raw.size > 0:
        if raw.dtype.kind == "i":
            min_v = int(raw.min())
            max_v = int(raw.max())
            if min_v < 0 or max_v > 0xFFFFFFFF:
                raise ValueError(
                    f"`prev_regions` entries must be in [0, 0xFFFFFFFF], got range [{min_v}, {max_v}]"
                )
        elif raw.dtype.itemsize > 4:
            max_v = int(raw.max())
            if max_v > 0xFFFFFFFF:
                raise ValueError(
                    f"`prev_regions` entries must be in [0, 0xFFFFFFFF], got max {max_v}"
                )
    pa = np_mod.ascontiguousarray(raw, dtype=np_mod.uint32)
    if not pa.flags.aligned:
        pa = np_mod.array(pa, dtype=np_mod.uint32, order="C", copy=True)
    return pa


class CudaExplicitTable:
    """GPU-resident explicit mpQP/mpLP evaluator wrapping `empqp-cuda`."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        lib: ctypes.CDLL,
        meta: _CTableMeta,
        device_id: int,
    ) -> None:
        self._lock = threading.RLock()
        self._handle: Optional[ctypes.c_void_p] = handle
        self._lib = lib
        self._free_fn = lib.empqp_cuda_rs_table_free
        self.device_id = device_id
        self.n = int(meta.n)
        self.p = int(meta.p)
        self.n_regions = int(meta.n_regions)
        self.n_bvh_nodes = int(meta.n_bvh_nodes)
        self.n_halfspaces = int(meta.n_halfspaces)
        self.precision = CudaPrecision(int(meta.precision))
        self.kernel_path = CudaKernelPath(int(meta.kernel_path))
        self.has_primal_laws = bool(meta.has_primal_laws)
        self.vram_bytes = int(meta.vram_bytes)
        self.smem_bytes = int(meta.smem_bytes)

    @classmethod
    def from_empqpsol(
        cls,
        path: str | os.PathLike[str],
        precision: CudaPrecision = CudaPrecision.F32,
        tol: Optional[float] = None,
        device_id: int = 0,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> "CudaExplicitTable":
        if isinstance(precision, bool) or not isinstance(precision, (int, CudaPrecision)):
            raise ValueError(f"invalid precision: {precision!r}")
        try:
            prec_enum = CudaPrecision(precision)
        except ValueError as exc:
            raise ValueError(f"invalid precision: {precision!r}") from exc

        dev_id = _validate_device_id(device_id)

        if tol is None:
            eff_tol = -1.0
        else:
            if isinstance(tol, bool):
                raise ValueError(f"tol must be a finite non-negative float or None, got {tol!r}")
            eff_tol = float(tol)
            if not math.isfinite(eff_tol) or eff_tol < 0.0:
                raise ValueError(
                    f"tol must be finite and >= 0.0 (or None for default), got {tol!r}"
                )

        path_b = _encode_path(path)
        lib = _load_cdll(lib_path)
        handle = ctypes.c_void_p(0)
        rc = lib.empqp_cuda_rs_table_from_empqpsol(
            path_b,
            int(prec_enum),
            eff_tol,
            dev_id,
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            err = lib.empqp_cuda_rs_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"empqp-cuda table load failed (rc={rc}): {err}")
        meta = _CTableMeta()
        rc_m = lib.empqp_cuda_rs_table_meta(handle, ctypes.byref(meta))
        if rc_m != 0:
            lib.empqp_cuda_rs_table_free(handle)
            raise RuntimeError(f"empqp-cuda table_meta failed (rc={rc_m})")
        return cls(handle=handle, lib=lib, meta=meta, device_id=dev_id)

    def close(self) -> None:
        d = self.__dict__
        lock = d.get("_lock")
        if lock is not None:
            with lock:
                handle = d.get("_handle")
                self._handle = None
                if handle is not None and handle.value:
                    free_fn = d.get("_free_fn")
                    if free_fn is not None:
                        free_fn(handle)
        else:
            handle = d.get("_handle")
            self._handle = None
            if handle is not None and handle.value:
                free_fn = d.get("_free_fn")
                if free_fn is not None:
                    free_fn(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "CudaExplicitTable":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._handle is None or not self._handle.value:
            raise RuntimeError("CudaExplicitTable has been closed")

    def _raise_last_err(self, op: str, rc: int) -> None:
        msg = self._lib.empqp_cuda_rs_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"{op} failed (rc={rc}): {msg}")

    def eval_numpy(
        self,
        theta: Any,
        *,
        return_jacobian: bool = False,
        return_regions: bool = True,
        return_status: bool = True,
    ) -> Tuple[Any, Optional[Any], Optional[Any], Optional[Any], CudaTiming]:
        """Evaluate a NumPy batch `[B, p]` (or `[p]`) on GPU via pinned DMA staging.

        Returns `(z, regions, status, jacobian, timing)`.
        """
        import numpy as np

        ret_jac = _check_bool_flag(return_jacobian, "return_jacobian")
        ret_reg = _check_bool_flag(return_regions, "return_regions")
        ret_st = _check_bool_flag(return_status, "return_status")

        with self._lock:
            self._check_open()
            is_f32 = self.precision == CudaPrecision.F32
            dtype = np.float32 if is_f32 else np.float64

            arr = _as_real_contiguous(np, theta, dtype, "theta")
            squeeze = arr.ndim == 1
            if squeeze:
                if arr.shape[0] != self.p:
                    raise ValueError(f"expected theta shape ({self.p},), got {arr.shape}")
                arr2 = arr.reshape(1, self.p)
            elif arr.ndim == 2 and arr.shape[1] == self.p:
                arr2 = arr
            else:
                raise ValueError(f"expected theta shape (B, {self.p}), got {arr.shape}")

            b = int(arr2.shape[0])
            z_out = np.empty((b, self.n), dtype=dtype)
            reg_out = np.empty((b,), dtype=np.uint32) if ret_reg else None
            st_out = np.empty((b,), dtype=np.uint8) if ret_st else None
            fz_out = np.empty((b, self.n, self.p), dtype=dtype) if ret_jac else None

            if b == 0:
                return z_out, reg_out, st_out, fz_out, CudaTiming(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            timing_c = _CTiming()
            fn = (
                self._lib.empqp_cuda_rs_eval_host_f32
                if is_f32
                else self._lib.empqp_cuda_rs_eval_host_f64
            )
            rc = fn(
                self._handle,
                ctypes.c_void_p(arr2.ctypes.data),
                b,
                ctypes.c_void_p(z_out.ctypes.data),
                ctypes.c_void_p(reg_out.ctypes.data) if reg_out is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(st_out.ctypes.data) if st_out is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(fz_out.ctypes.data) if fz_out is not None else ctypes.c_void_p(0),
                ctypes.byref(timing_c),
            )
            if rc != 0:
                self._raise_last_err("eval_numpy", rc)

            if squeeze:
                z_out = z_out[0]
                if reg_out is not None:
                    reg_out = reg_out[0]
                if st_out is not None:
                    st_out = st_out[0]
                if fz_out is not None:
                    fz_out = fz_out[0]
            return z_out, reg_out, st_out, fz_out, CudaTiming._from_c(timing_c)

    def eval_torch(
        self,
        theta: Any,
        *,
        return_jacobian: bool = False,
        return_regions: bool = False,
        return_status: bool = False,
        record_timing: bool = False,
    ) -> Tuple[Any, Optional[Any], Optional[Any], Optional[Any], Optional[CudaTiming]]:
        """Zero-copy GPU-resident evaluation directly on CUDA `torch.Tensor` (`0` PCIe transfer)."""
        import torch

        return_jacobian = _check_bool_flag(return_jacobian, "return_jacobian")
        return_regions = _check_bool_flag(return_regions, "return_regions")
        return_status = _check_bool_flag(return_status, "return_status")
        record_timing = _check_bool_flag(record_timing, "record_timing")

        with self._lock:
            self._check_open()
            if not isinstance(theta, torch.Tensor):
                raise TypeError("theta must be a torch.Tensor")
            if not theta.is_cuda:
                raise ValueError("eval_torch requires a CUDA tensor (theta.is_cuda == False)")

            theta_dev_idx = (
                theta.device.index
                if theta.device.index is not None
                else torch.cuda.current_device()
            )
            if int(theta_dev_idx) != self.device_id:
                raise ValueError(
                    f"theta is on cuda:{theta_dev_idx}, but table resides on cuda:{self.device_id}"
                )

            is_f32 = self.precision == CudaPrecision.F32
            expected_dtype = torch.float32 if is_f32 else torch.float64
            if theta.dtype != expected_dtype:
                raise TypeError(
                    f"expected torch dtype {expected_dtype} for precision {self.precision.name}, "
                    f"got {theta.dtype}"
                )

            t_in = theta.contiguous()
            squeeze = t_in.ndim == 1
            if squeeze:
                if t_in.shape[0] != self.p:
                    raise ValueError(f"expected shape ({self.p},), got {tuple(t_in.shape)}")
                t2 = t_in.view(1, self.p)
            elif t_in.ndim == 2 and t_in.shape[1] == self.p:
                t2 = t_in
            else:
                raise ValueError(f"expected shape (B, {self.p}), got {tuple(t_in.shape)}")

            b = int(t2.shape[0])
            dev = t2.device
            z_out = torch.empty((b, self.n), dtype=expected_dtype, device=dev)
            use_uint32 = hasattr(torch, "uint32")
            reg_raw = (
                torch.empty((b,), dtype=(torch.uint32 if use_uint32 else torch.int32), device=dev)
                if return_regions
                else None
            )
            st_out = torch.empty((b,), dtype=torch.uint8, device=dev) if return_status else None
            fz_out = (
                torch.empty((b, self.n, self.p), dtype=expected_dtype, device=dev)
                if return_jacobian
                else None
            )

            if b == 0:
                reg_out = (
                    (reg_raw if use_uint32 else (reg_raw.to(torch.int64) & 0xFFFFFFFF))
                    if reg_raw is not None
                    else None
                )
                timing = CudaTiming(0.0, 0.0, 0.0, 0.0, 0.0, 0.0) if record_timing else None
                return z_out, reg_out, st_out, fz_out, timing

            stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
            timing_c = _CTiming()
            timing_ptr = ctypes.byref(timing_c) if record_timing else None

            fn = (
                self._lib.empqp_cuda_rs_eval_device_f32
                if is_f32
                else self._lib.empqp_cuda_rs_eval_device_f64
            )
            rc = fn(
                self._handle,
                ctypes.c_void_p(int(t2.data_ptr())),
                b,
                ctypes.c_void_p(int(z_out.data_ptr())),
                ctypes.c_void_p(int(reg_raw.data_ptr())) if reg_raw is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(int(st_out.data_ptr())) if st_out is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(int(fz_out.data_ptr())) if fz_out is not None else ctypes.c_void_p(0),
                stream_ptr,
                timing_ptr,
            )
            if rc != 0:
                self._raise_last_err("eval_torch", rc)

            reg_out = (
                (reg_raw if use_uint32 else (reg_raw.to(torch.int64) & 0xFFFFFFFF))
                if reg_raw is not None
                else None
            )

            if squeeze:
                z_out = z_out[0]
                if reg_out is not None:
                    reg_out = reg_out[0]
                if st_out is not None:
                    st_out = st_out[0]
                if fz_out is not None:
                    fz_out = fz_out[0]
            timing = CudaTiming._from_c(timing_c) if record_timing else None
            return z_out, reg_out, st_out, fz_out, timing

    def eval_torch_differentiable(self, theta: Any, *, on_miss: str = "nan") -> Any:
        """Differentiable Safe-RL / MPC PyTorch GPU QP layer with exact active Jacobian `F_z`.

        `on_miss`: `"nan"` (default; marks missed/OOD/non-finite outputs & Jacobians `NaN`),
        `"raise"` (raises `ValueError`), or `"zero"` (explicitly zeroes missed entries).
        """
        import torch

        policy = _validate_on_miss(on_miss)
        if not self.has_primal_laws:
            raise ValueError(
                "CudaExplicitTable has no primal laws (has_primal_laws == False); "
                "eval_torch_differentiable requires primal laws"
            )
        fn = _get_autograd_fn(torch)
        return fn.apply(theta, self, policy)


class CudaParetoTable:
    """Zero-duplication `ExactSearchIndex` GPU evaluator with O(1) warm-start and exact Jacobians."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        lib: ctypes.CDLL,
        meta: _CParetoMeta,
        device_id: int,
    ) -> None:
        self._lock = threading.RLock()
        self._handle: Optional[ctypes.c_void_p] = handle
        self._lib = lib
        self._free_fn = lib.empqp_cuda_rs_pareto_free
        self.device_id = device_id
        self.n = int(meta.n)
        self.m = int(meta.m)
        self.p = int(meta.p)
        self.n_regions = int(meta.n_regions)
        self.vram_bytes = int(meta.vram_bytes)
        self.memory_report = CudaIndexMemoryReport(
            tree_bytes=int(meta.tree_bytes),
            hot_hrep_bytes=int(meta.hot_hrep_bytes),
            hot_law_bytes=int(meta.hot_law_bytes),
            bvh_bytes=int(meta.bvh_bytes),
            cold_i8_bytes=int(meta.cold_i8_bytes),
            active_sets_bytes=int(meta.active_sets_bytes),
            qp_core_bytes=int(meta.qp_core_bytes),
            exact_hrep_bytes=int(meta.exact_hrep_bytes),
            total_vram_bytes=int(meta.vram_bytes),
        )

    @classmethod
    def from_files(
        cls,
        sol_path: str | os.PathLike[str],
        prob_path: Optional[str | os.PathLike[str]] = None,
        *,
        device_id: int = 0,
        threads: int = 0,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> "CudaParetoTable":
        """Build a GPU lookup index from `.empqpsol` (+ optional `.mpqpbin`) and upload to GPU."""
        dev_id = _validate_device_id(device_id)
        n_threads = _validate_threads(threads)
        sol_b = _encode_path(sol_path)
        prob_b = _encode_path(prob_path) if prob_path is not None else None
        lib = _load_cdll(lib_path)
        if not hasattr(lib, "empqp_cuda_rs_pareto_from_files"):
            raise RuntimeError(
                "loaded empqp_cuda shared library does not export CudaParetoTable C ABI"
            )
        handle = ctypes.c_void_p(0)
        rc = lib.empqp_cuda_rs_pareto_from_files(
            sol_b,
            prob_b,
            dev_id,
            n_threads,
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            err = lib.empqp_cuda_rs_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"empqp-cuda pareto load failed (rc={rc}): {err}")
        meta = _CParetoMeta()
        rc_m = lib.empqp_cuda_rs_pareto_meta(handle, ctypes.byref(meta))
        if rc_m != 0:
            lib.empqp_cuda_rs_pareto_free(handle)
            raise RuntimeError(f"empqp-cuda pareto_meta failed (rc={rc_m})")
        return cls(handle=handle, lib=lib, meta=meta, device_id=dev_id)

    @classmethod
    def from_solution(
        cls,
        sol: Any,
        prob: Optional[Any] = None,
        *,
        device_id: int = 0,
        threads: int = 0,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> "CudaParetoTable":
        """Upload an in-memory :class:`empqp.Solution` directly to an NVIDIA GPU.

        Serializes ``sol`` to a temporary ``.empqpsol`` file internally and removes it
        once uploaded. ``prob`` may optionally be a path to a matching ``.mpqpbin`` file.
        """
        if not hasattr(sol, "save"):
            raise TypeError(f"`sol` must be an empqp.Solution instance, got {type(sol).__name__}")
        prob_path: Optional[str | os.PathLike[str]] = None
        if prob is not None:
            if isinstance(prob, (str, os.PathLike)):
                prob_path = prob
            elif hasattr(prob, "dims"):
                # In-memory Problem handles are optional; sol carries full H-reps and laws.
                prob_path = None
            else:
                raise TypeError(
                    f"`prob` must be a path to `.mpqpbin`, an empqp.Problem, or None; "
                    f"got {type(prob).__name__}"
                )

        with tempfile.TemporaryDirectory(prefix="empqp_cuda_sol_") as tmpdir:
            sol_path = Path(tmpdir) / "solution.empqpsol"
            sol.save(sol_path)
            return cls.from_files(
                sol_path,
                prob_path=prob_path,
                device_id=device_id,
                threads=threads,
                lib_path=lib_path,
            )

    def close(self) -> None:
        d = self.__dict__
        lock = d.get("_lock")
        if lock is not None:
            with lock:
                handle = d.get("_handle")
                self._handle = None
                if handle is not None and handle.value:
                    free_fn = d.get("_free_fn")
                    if free_fn is not None:
                        free_fn(handle)
        else:
            handle = d.get("_handle")
            self._handle = None
            if handle is not None and handle.value:
                free_fn = d.get("_free_fn")
                if free_fn is not None:
                    free_fn(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "CudaParetoTable":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._handle is None or not self._handle.value:
            raise RuntimeError("CudaParetoTable has been closed")

    def _raise_last_err(self, op: str, rc: int) -> None:
        msg = self._lib.empqp_cuda_rs_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"{op} failed (rc={rc}): {msg}")

    def eval_numpy(
        self,
        theta: Any,
        *,
        prev_regions: Optional[Any] = None,
        precision: str | CudaPrecision = "f64",
        return_jacobian: bool = False,
        return_regions: bool = True,
        return_status: bool = True,
    ) -> Tuple[Any, Optional[Any], Optional[Any], Optional[Any], CudaTiming]:
        """Evaluate a NumPy batch `[B, p]` (or `[p]`) on GPU via 4-stream pinned async DMA.

        `precision`: `"f64"` (or `CudaPrecision.F64`/`MIXED_F32_F64`) for FP64 I/O, or
        `"f32"` (or `CudaPrecision.F32`) for FP32 I/O with exact internal FP64 certification.
        `prev_regions`: optional `[B]` (or scalar) uint32 array of previous-step region IDs for
        O(1) warm-start fast path.
        Returns `(z, regions, status, jacobian, timing)`.
        """
        import numpy as np

        ret_jac = _check_bool_flag(return_jacobian, "return_jacobian")
        ret_reg = _check_bool_flag(return_regions, "return_regions")
        ret_st = _check_bool_flag(return_status, "return_status")

        with self._lock:
            self._check_open()
            if isinstance(precision, str):
                p_low = precision.strip().lower()
                if p_low in ("f32", "float", "float32"):
                    use_f32 = True
                elif p_low in ("f64", "double", "float64", "mixed"):
                    use_f32 = False
                else:
                    raise ValueError(f"invalid precision {precision!r} (expected 'f32' or 'f64')")
            elif isinstance(precision, CudaPrecision):
                use_f32 = precision == CudaPrecision.F32
            else:
                raise ValueError(f"invalid precision {precision!r}")

            dtype = np.float32 if use_f32 else np.float64
            arr = _as_real_contiguous(np, theta, dtype, "theta")
            squeeze = arr.ndim == 1
            if squeeze:
                if arr.shape[0] != self.p:
                    raise ValueError(f"expected theta shape ({self.p},), got {arr.shape}")
                arr2 = arr.reshape(1, self.p)
            elif arr.ndim == 2 and arr.shape[1] == self.p:
                arr2 = arr
            else:
                raise ValueError(f"expected theta shape (B, {self.p}), got {arr.shape}")

            b = int(arr2.shape[0])
            prev_arr: Optional[Any] = (
                _as_prev_regions_u32(np, prev_regions, b, squeeze)
                if prev_regions is not None
                else None
            )

            z_out = np.empty((b, self.n), dtype=dtype)
            reg_out = np.empty((b,), dtype=np.uint32) if ret_reg else None
            st_out = np.empty((b,), dtype=np.uint8) if ret_st else None
            jac_out = np.empty((b, self.n, self.p), dtype=dtype) if ret_jac else None

            if b == 0:
                return z_out, reg_out, st_out, jac_out, CudaTiming(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            timing_c = _CTiming()
            fn = (
                self._lib.empqp_cuda_rs_pareto_eval_host_f32_io
                if use_f32
                else self._lib.empqp_cuda_rs_pareto_eval_host_f64
            )
            rc = fn(
                self._handle,
                ctypes.c_void_p(arr2.ctypes.data),
                b,
                ctypes.c_void_p(prev_arr.ctypes.data) if prev_arr is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(z_out.ctypes.data),
                ctypes.c_void_p(reg_out.ctypes.data) if reg_out is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(st_out.ctypes.data) if st_out is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(jac_out.ctypes.data) if jac_out is not None else ctypes.c_void_p(0),
                ctypes.byref(timing_c),
            )
            if rc != 0:
                self._raise_last_err("pareto.eval_numpy", rc)

            if squeeze:
                z_out = z_out[0]
                if reg_out is not None:
                    reg_out = reg_out[0]
                if st_out is not None:
                    st_out = st_out[0]
                if jac_out is not None:
                    jac_out = jac_out[0]
            return z_out, reg_out, st_out, jac_out, CudaTiming._from_c(timing_c)

    def eval_torch(
        self,
        theta: Any,
        *,
        prev_regions: Optional[Any] = None,
        return_jacobian: bool = False,
        return_regions: bool = False,
        record_timing: bool = False,
    ) -> Tuple[Any, Optional[Any], Optional[Any], Optional[CudaParetoTiming]]:
        """Zero-copy GPU-resident evaluation directly on CUDA `torch.Tensor` (`float64` or `float32`).

        Accepts optional CUDA `prev_regions` tensor (`uint32` or `int32` bit-pattern of previous
        region IDs) on the same CUDA device as `self` to activate the O(1) warm-start fast path.
        Returns `(z, regions, jacobian, timing)`.
        """
        import torch

        return_jacobian = _check_bool_flag(return_jacobian, "return_jacobian")
        return_regions = _check_bool_flag(return_regions, "return_regions")
        record_timing = _check_bool_flag(record_timing, "record_timing")

        with self._lock:
            self._check_open()
            if not isinstance(theta, torch.Tensor):
                raise TypeError("theta must be a torch.Tensor")
            if not theta.is_cuda:
                raise ValueError("eval_torch requires a CUDA tensor (theta.is_cuda == False)")

            theta_dev_idx = (
                theta.device.index
                if theta.device.index is not None
                else torch.cuda.current_device()
            )
            if int(theta_dev_idx) != self.device_id:
                raise ValueError(
                    f"theta is on cuda:{theta_dev_idx}, but table resides on cuda:{self.device_id}"
                )

            if theta.dtype == torch.float64:
                use_f32 = False
            elif theta.dtype == torch.float32:
                use_f32 = True
            else:
                raise TypeError(
                    f"CudaParetoTable.eval_torch supports torch.float64 or torch.float32, got {theta.dtype}"
                )

            t_in = theta.contiguous()
            squeeze = t_in.ndim == 1
            if squeeze:
                if t_in.shape[0] != self.p:
                    raise ValueError(f"expected shape ({self.p},), got {tuple(t_in.shape)}")
                t2 = t_in.view(1, self.p)
            elif t_in.ndim == 2 and t_in.shape[1] == self.p:
                t2 = t_in
            else:
                raise ValueError(f"expected shape (B, {self.p}), got {tuple(t_in.shape)}")

            b = int(t2.shape[0])
            dev = t2.device
            use_uint32 = hasattr(torch, "uint32")

            prev_t: Optional[Any] = None
            if prev_regions is not None:
                if not isinstance(prev_regions, torch.Tensor):
                    raise TypeError("prev_regions must be a torch.Tensor")
                if not prev_regions.is_cuda:
                    raise ValueError(
                        "prev_regions must be a CUDA torch.Tensor (prev_regions.is_cuda == False)"
                    )
                prev_dev_idx = (
                    prev_regions.device.index
                    if prev_regions.device.index is not None
                    else torch.cuda.current_device()
                )
                if int(prev_dev_idx) != self.device_id:
                    raise ValueError(
                        f"prev_regions is on cuda:{prev_dev_idx}, "
                        f"but table resides on cuda:{self.device_id}"
                    )
                pt = prev_regions.contiguous()
                if squeeze and pt.ndim == 0:
                    pt = pt.view(1)
                if pt.ndim != 1 or pt.shape[0] != b:
                    raise ValueError(f"expected prev_regions shape ({b},), got {tuple(pt.shape)}")
                if use_uint32 and pt.dtype == torch.uint32:
                    prev_t = pt
                elif pt.dtype == torch.int32:
                    prev_t = pt
                elif pt.dtype == torch.int64:
                    prev_t = pt.to(torch.uint32 if use_uint32 else torch.int32)
                else:
                    raise TypeError(
                        f"prev_regions must have uint32/int32/int64 dtype, got {pt.dtype}"
                    )

            z_out = torch.empty((b, self.n), dtype=t2.dtype, device=dev)
            reg_raw = (
                torch.empty((b,), dtype=(torch.uint32 if use_uint32 else torch.int32), device=dev)
                if return_regions
                else None
            )
            jac_out = (
                torch.empty((b, self.n, self.p), dtype=t2.dtype, device=dev)
                if return_jacobian
                else None
            )

            if b == 0:
                reg_out = (
                    (reg_raw if use_uint32 else (reg_raw.to(torch.int64) & 0xFFFFFFFF))
                    if reg_raw is not None
                    else None
                )
                timing = (
                    CudaParetoTiming(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0)
                    if record_timing
                    else None
                )
                return z_out, reg_out, jac_out, timing

            stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
            timing_c = _CParetoTiming()
            timing_ptr = ctypes.byref(timing_c) if record_timing else None

            fn = (
                self._lib.empqp_cuda_rs_pareto_eval_device_f32
                if use_f32
                else self._lib.empqp_cuda_rs_pareto_eval_device_f64
            )
            rc = fn(
                self._handle,
                ctypes.c_void_p(int(t2.data_ptr())),
                b,
                ctypes.c_void_p(int(prev_t.data_ptr())) if prev_t is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(int(z_out.data_ptr())),
                ctypes.c_void_p(int(reg_raw.data_ptr())) if reg_raw is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(int(jac_out.data_ptr())) if jac_out is not None else ctypes.c_void_p(0),
                stream_ptr,
                timing_ptr,
            )
            if rc != 0:
                self._raise_last_err("pareto.eval_torch", rc)

            reg_out = (
                (reg_raw if use_uint32 else (reg_raw.to(torch.int64) & 0xFFFFFFFF))
                if reg_raw is not None
                else None
            )

            if squeeze:
                z_out = z_out[0]
                if reg_out is not None:
                    reg_out = reg_out[0]
                if jac_out is not None:
                    jac_out = jac_out[0]
            timing = CudaParetoTiming._from_c(timing_c) if record_timing else None
            return z_out, reg_out, jac_out, timing

    def eval_torch_differentiable(
        self,
        theta: Any,
        *,
        prev_regions: Optional[Any] = None,
        on_miss: str = "nan",
    ) -> Any:
        """Differentiable GPU QP layer on `CudaParetoTable` with exact active Jacobian `F_z`.

        `on_miss`: `"nan"` (default; marks missed/OOD/non-finite outputs & Jacobians `NaN`),
        `"raise"` (raises `ValueError`), or `"zero"` (explicitly zeroes missed entries).
        """
        import torch

        policy = _validate_on_miss(on_miss)
        fn = _get_pareto_autograd_fn(torch)
        return fn.apply(theta, self, prev_regions, policy)


__all__ = [
    "CudaExplicitTable",
    "CudaIndexMemoryReport",
    "CudaKernelPath",
    "CudaParetoTable",
    "CudaParetoTiming",
    "CudaPrecision",
    "CudaTiming",
    "REGION_NONE",
    "STATUS_HIT_EXPLICIT",
    "STATUS_OUT_OF_DOMAIN",
    "is_cuda_available",
]
