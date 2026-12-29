"""Zero-dependency ctypes bindings and zero-copy NumPy wrappers for ``libempqp_ffi``."""

from __future__ import annotations

import array
import ctypes
import ctypes.util
from dataclasses import dataclass
from enum import IntEnum
import math
import operator
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional pure-stdlib fallback
    np = None  # type: ignore[assignment]

PathLike = Union[str, os.PathLike]

ABI_VERSION_1_0 = 0x0001_0000
REGION_NONE = 0xFFFF_FFFF

SOL_HAS_PRIMAL_LAWS = 1 << 0
SOL_HAS_DUALS = 1 << 1
SOL_HAS_VALUE_FN = 1 << 2
SOL_HAS_OUTPUT_MAP = 1 << 3


# =========================================================================
# Enumerations Matching `include/empqp.h`
# =========================================================================


class ErrorCode(IntEnum):
    OK = 0
    NULL = -1
    INVALID_ARG = -2
    SOLVE_FAILED = -3
    IO = -4
    PANIC = -5
    UNSUPPORTED = -6
    OUT_OF_MEMORY = -7


class SinkMode(IntEnum):
    FULL = 0
    COUNT_ONLY = 1


class ProblemClass(IntEnum):
    STRICT_CONVEX_QP = 0
    PSD_QP = 1
    LINEAR_PROGRAM = 2
    NON_CONVEX = 3
    INFEASIBLE = 4
    EMPTY_DOMAIN = 5
    UNBOUNDED = 6


class SolveStatus(IntEnum):
    SOLVED = 0
    INFEASIBLE = 1
    EMPTY_DOMAIN = 2
    NON_CONVEX = 3
    UNBOUNDED = 4
    INVALID_INPUT = 5
    TIME_LIMIT = 6
    REGION_LIMIT = 7
    MEMORY_LIMIT = 8
    NUMERICAL_ERROR = 9


class VerifyStatus(IntEnum):
    NOT_RUN = -1
    PASS = 0
    STRUCTURAL_ERROR = 1
    FAILED_KKT = 2
    OVERLAP = 3
    UNCOVERED_GAP = 4
    UNRESOLVED_COVERAGE = 5
    HREP_MISMATCH = 6
    INTERIOR_FAILURE = 7


class FallbackPolicy(IntEnum):
    EXPLICIT_ONLY = 0
    NEAREST_REGION = 1
    ONLINE = 2


class EvalPrecision(IntEnum):
    FAST_53 = 0
    ADAPTIVE_EFT_106 = 1
    EXACT_EFT_106 = 2


class EvalStatus(IntEnum):
    HIT_EXPLICIT = 0
    HIT_NEAREST_REGION = 1
    HIT_ONLINE_FALLBACK = 2
    OUT_OF_DOMAIN = 3
    INFEASIBLE = 4
    NUMERICAL_ERROR = 5


class OnlineStatus(IntEnum):
    OPTIMAL = 0
    INFEASIBLE = 1
    UNBOUNDED = 2
    NON_CONVEX = 3
    NUMERICAL_ERROR = 4


class CodegenIndexMode(IntEnum):
    BVH = 0
    TONDEL_OHDD = 1


class CodegenScalar(IntEnum):
    F64 = 0
    F32 = 1


class EmpqpError(RuntimeError):
    """Exception raised when a ``libempqp_ffi`` C API call returns a non-zero error code."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        stats: Optional["SolveStats"] = None,
    ) -> None:
        self.code = int(code)
        self.message = message
        self.stats = stats
        super().__init__(f"empQP error {self.code}: {message}")


# =========================================================================
# C99 `ctypes.Structure` Definitions (Exact 1:1 Layout with `include/empqp.h`)
# =========================================================================


class _EmpqpSolveConfig(ctypes.Structure):
    _fields_ = [
        ("radius", ctypes.c_double),
        ("timeout_s", ctypes.c_double),
        ("max_mem_bytes", ctypes.c_uint64),
        ("max_regions", ctypes.c_uint64),
        ("decomp_budget", ctypes.c_uint64),
        ("threads", ctypes.c_uint32),
        ("sink_mode", ctypes.c_uint32),
        ("verify_flag", ctypes.c_uint32),
        ("compute_duals", ctypes.c_uint32),
        ("compute_value_fn", ctypes.c_uint32),
        ("reserved_flags", ctypes.c_uint32),
    ]


class _EmpqpSolveStats(ctypes.Structure):
    _fields_ = [
        ("n_regions", ctypes.c_uint64),
        ("n_halfspaces", ctypes.c_uint64),
        ("n_candidates_checked", ctypes.c_uint64),
        ("n_lp_calls", ctypes.c_uint64),
        ("n_qr_protected", ctypes.c_uint64),
        ("n_ray_rescues", ctypes.c_uint64),
        ("inward_probes", ctypes.c_uint64),
        ("zero_vol_expanded", ctypes.c_uint64),
        ("max_kkt_residual", ctypes.c_double),
        ("solve_time_secs", ctypes.c_double),
        ("min_radius_norm", ctypes.c_double),
        ("max_radius_norm", ctypes.c_double),
        ("solve_status", ctypes.c_int32),
        ("problem_class", ctypes.c_int32),
        ("verify_status", ctypes.c_int32),
        ("verify_passed", ctypes.c_int32),
    ]


class _EmpqpVerifyReport(ctypes.Structure):
    _fields_ = [
        ("structural_errors", ctypes.c_uint64),
        ("kkt_failures", ctypes.c_uint64),
        ("interior_failures", ctypes.c_uint64),
        ("hrep_mismatches", ctypes.c_uint64),
        ("overlap_errors", ctypes.c_uint64),
        ("true_gaps", ctypes.c_uint64),
        ("unresolved_gaps", ctypes.c_uint64),
        ("max_kkt_err", ctypes.c_double),
        ("elapsed_secs", ctypes.c_double),
        ("passed", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


class _EmpqpCodegenOptions(ctypes.Structure):
    _fields_ = [
        ("tol_override", ctypes.c_double),
        ("ohdd_eps_frag", ctypes.c_double),
        ("index_mode", ctypes.c_uint32),
        ("scalar_type", ctypes.c_uint32),
        ("emit_static_asserts", ctypes.c_uint32),
        ("max_bvh_leaf_size", ctypes.c_uint32),
        ("ohdd_max_leaf", ctypes.c_uint32),
        ("ohdd_max_depth", ctypes.c_uint32),
        ("ohdd_max_nodes", ctypes.c_uint32),
        ("ohdd_enable_dag", ctypes.c_uint32),
        ("ohdd_max_dual", ctypes.c_uint32),
        ("reserved_flags", ctypes.c_uint32),
    ]


class _EmpqpCodegenWcet(ctypes.Structure):
    _fields_ = [
        ("flash_bytes_total", ctypes.c_uint64),
        ("flash_bytes_bvh", ctypes.c_uint64),
        ("flash_bytes_ohdd", ctypes.c_uint64),
        ("flash_bytes_halfspaces", ctypes.c_uint64),
        ("flash_bytes_laws", ctypes.c_uint64),
        ("stack_bytes_est", ctypes.c_uint64),
        ("worst_case_halfspace_dots", ctypes.c_uint64),
        ("worst_case_flops", ctypes.c_uint64),
        ("n_regions", ctypes.c_uint64),
        ("n_bvh_nodes", ctypes.c_uint64),
        ("n_halfspaces", ctypes.c_uint64),
        ("n_out", ctypes.c_uint64),
        ("index_mode", ctypes.c_uint32),
        ("max_bvh_depth", ctypes.c_uint32),
        ("ohdd_max_depth", ctypes.c_uint32),
        ("ohdd_n_internal", ctypes.c_uint32),
        ("ohdd_n_leaves", ctypes.c_uint32),
        ("ohdd_n_planes", ctypes.c_uint32),
        ("ohdd_max_leaf_regions", ctypes.c_uint32),
        ("ohdd_max_leaf_halfspaces", ctypes.c_uint32),
        ("ohdd_max_dual_branches", ctypes.c_uint32),
        ("ohdd_dag_merges", ctypes.c_uint32),
    ]


# =========================================================================
# Pythonic Result Dataclasses
# =========================================================================


@dataclass(frozen=True)
class SolveStats:
    n_regions: int
    n_halfspaces: int
    n_candidates_checked: int
    n_lp_calls: int
    n_qr_protected: int
    n_ray_rescues: int
    inward_probes: int
    zero_vol_expanded: int
    max_kkt_residual: float
    solve_time_secs: float
    min_radius_norm: float
    max_radius_norm: float
    solve_status: SolveStatus
    problem_class: ProblemClass
    verify_status: VerifyStatus
    verify_passed: Optional[bool]

    @classmethod
    def _from_c(cls, st: _EmpqpSolveStats) -> "SolveStats":
        vp: Optional[bool] = None if st.verify_passed < 0 else bool(st.verify_passed)
        return cls(
            n_regions=int(st.n_regions),
            n_halfspaces=int(st.n_halfspaces),
            n_candidates_checked=int(st.n_candidates_checked),
            n_lp_calls=int(st.n_lp_calls),
            n_qr_protected=int(st.n_qr_protected),
            n_ray_rescues=int(st.n_ray_rescues),
            inward_probes=int(st.inward_probes),
            zero_vol_expanded=int(st.zero_vol_expanded),
            max_kkt_residual=float(st.max_kkt_residual),
            solve_time_secs=float(st.solve_time_secs),
            min_radius_norm=float(st.min_radius_norm),
            max_radius_norm=float(st.max_radius_norm),
            solve_status=SolveStatus(int(st.solve_status)),
            problem_class=ProblemClass(int(st.problem_class)),
            verify_status=VerifyStatus(int(st.verify_status)),
            verify_passed=vp,
        )


@dataclass(frozen=True)
class VerifyReport:
    passed: bool
    status: VerifyStatus
    structural_errors: int
    kkt_failures: int
    interior_failures: int
    hrep_mismatches: int
    overlap_errors: int
    true_gaps: int
    unresolved_gaps: int
    max_kkt_err: float
    elapsed_secs: float

    @classmethod
    def _from_c(cls, rep: _EmpqpVerifyReport) -> "VerifyReport":
        return cls(
            passed=bool(rep.passed),
            status=VerifyStatus(int(rep.status)),
            structural_errors=int(rep.structural_errors),
            kkt_failures=int(rep.kkt_failures),
            interior_failures=int(rep.interior_failures),
            hrep_mismatches=int(rep.hrep_mismatches),
            overlap_errors=int(rep.overlap_errors),
            true_gaps=int(rep.true_gaps),
            unresolved_gaps=int(rep.unresolved_gaps),
            max_kkt_err=float(rep.max_kkt_err),
            elapsed_secs=float(rep.elapsed_secs),
        )


@dataclass(frozen=True)
class SingleEvalResult:
    z: Any  # np.ndarray[(n,), float64] when numpy is installed, else list[float]
    region_id: int
    status: EvalStatus


@dataclass(frozen=True)
class BatchEvalResult:
    z: Any  # np.ndarray[(n_batch, n), float64]
    region_ids: Any  # Optional[np.ndarray[(n_batch,), uint32]]
    status: Any  # Optional[np.ndarray[(n_batch,), int32]]
    fz_jacobian: Any  # Optional[np.ndarray[(n_batch, n, p), float64]]


@dataclass(frozen=True)
class OnlineSolveResult:
    z: Any  # np.ndarray[(n,), float64]
    objective: float
    status: OnlineStatus


@dataclass(frozen=True)
class CodegenReport:
    """Static Flash (`.rodata`), Stack RAM, and worst-case FLOP report for emitted C99."""

    index_mode: CodegenIndexMode
    flash_bytes_total: int
    flash_bytes_bvh: int
    flash_bytes_ohdd: int
    flash_bytes_halfspaces: int
    flash_bytes_laws: int
    stack_bytes_est: int
    worst_case_halfspace_dots: int
    worst_case_flops: int
    n_regions: int
    n_bvh_nodes: int
    n_halfspaces: int
    n_out: int
    max_bvh_depth: int
    ohdd_max_depth: int
    ohdd_n_internal: int
    ohdd_n_leaves: int
    ohdd_n_planes: int
    ohdd_max_leaf_regions: int
    ohdd_max_leaf_halfspaces: int
    ohdd_max_dual_branches: int
    ohdd_dag_merges: int

    @classmethod
    def _from_c(cls, w: _EmpqpCodegenWcet) -> "CodegenReport":
        return cls(
            index_mode=CodegenIndexMode(int(w.index_mode)),
            flash_bytes_total=int(w.flash_bytes_total),
            flash_bytes_bvh=int(w.flash_bytes_bvh),
            flash_bytes_ohdd=int(w.flash_bytes_ohdd),
            flash_bytes_halfspaces=int(w.flash_bytes_halfspaces),
            flash_bytes_laws=int(w.flash_bytes_laws),
            stack_bytes_est=int(w.stack_bytes_est),
            worst_case_halfspace_dots=int(w.worst_case_halfspace_dots),
            worst_case_flops=int(w.worst_case_flops),
            n_regions=int(w.n_regions),
            n_bvh_nodes=int(w.n_bvh_nodes),
            n_halfspaces=int(w.n_halfspaces),
            n_out=int(w.n_out),
            max_bvh_depth=int(w.max_bvh_depth),
            ohdd_max_depth=int(w.ohdd_max_depth),
            ohdd_n_internal=int(w.ohdd_n_internal),
            ohdd_n_leaves=int(w.ohdd_n_leaves),
            ohdd_n_planes=int(w.ohdd_n_planes),
            ohdd_max_leaf_regions=int(w.ohdd_max_leaf_regions),
            ohdd_max_leaf_halfspaces=int(w.ohdd_max_leaf_halfspaces),
            ohdd_max_dual_branches=int(w.ohdd_max_dual_branches),
            ohdd_dag_merges=int(w.ohdd_dag_merges),
        )


@dataclass(frozen=True)
class GeneratedC99:
    """Generated freestanding zero-heap ISO C99 controller (``.h`` / ``.c``) plus static WCET."""

    prefix: str
    header: str
    source: str
    wcet: CodegenReport

    def write(self, out_dir: PathLike) -> Tuple[Path, Path]:
        """Write ``<out_dir>/<prefix>.h`` and ``<out_dir>/<prefix>.c`` and return ``(h_path, c_path)``."""
        if not isinstance(self.prefix, str) or _C99_PREFIX_RE.fullmatch(self.prefix) is None:
            raise ValueError(
                f"invalid C99 prefix {self.prefix!r} (must match [A-Za-z][A-Za-z0-9_]*)"
            )
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        h_path = d / f"{self.prefix}.h"
        c_path = d / f"{self.prefix}.c"
        h_path.write_text(self.header, encoding="utf-8")
        c_path.write_text(self.source, encoding="utf-8")
        return h_path, c_path


# =========================================================================
# Library Discovery & Signature Registration
# =========================================================================

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()
_DLL_DIR_HANDLES: list[Any] = []
_ADDED_DLL_DIRS: set[Path] = set()
_C_SIZE_T_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1
_C99_PREFIX_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_UINT32_P = ctypes.POINTER(ctypes.c_uint32)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)
_C_SIZE_P = ctypes.POINTER(ctypes.c_size_t)
_C_VOID_PP = ctypes.POINTER(ctypes.c_void_p)
_F64_DTYPE = np.dtype(np.float64) if np is not None else None
_EVAL_STATUS_BY_CODE = tuple(EvalStatus)
_ONLINE_STATUS_BY_CODE = tuple(OnlineStatus)
_TLS_SCALAR_SCRATCH = threading.local()


def _get_scalar_scratch() -> Tuple[Any, Any, Any, int, int, int]:
    """Per-thread reusable scalar output cells for single-query FFI calls (100% thread-safe)."""
    sc = getattr(_TLS_SCALAR_SCRATCH, "cells", None)
    if sc is None:
        rid = ctypes.c_uint32()
        st = ctypes.c_int32()
        obj = ctypes.c_double()
        sc = (rid, st, obj, ctypes.addressof(rid), ctypes.addressof(st), ctypes.addressof(obj))
        _TLS_SCALAR_SCRATCH.cells = sc
    return sc


def _get_fast_fns(lib: ctypes.CDLL) -> Tuple[Any, Any, Any]:
    """Cache raw ``c_void_p``-typed callables directly on ``lib`` to bypass pointer wrapping."""
    cached = getattr(lib, "_empqp_fast_fns", None)
    if cached is not None:
        return cached
    with _LIB_LOCK:
        cached = getattr(lib, "_empqp_fast_fns", None)
        if cached is not None:
            return cached
        fn_single = ctypes.CFUNCTYPE(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(ctypes.cast(lib.empqp_evaluator_eval_single_f64, ctypes.c_void_p).value)
        fn_batch = ctypes.CFUNCTYPE(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(ctypes.cast(lib.empqp_evaluator_eval_batch_f64, ctypes.c_void_p).value)
        fn_online = ctypes.CFUNCTYPE(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(ctypes.cast(lib.empqp_online_solver_solve_f64, ctypes.c_void_p).value)
        cached = (fn_single, fn_batch, fn_online)
        setattr(lib, "_empqp_fast_fns", cached)
        return cached


def _register_dll_dir(directory: Path) -> None:
    """Register ``directory`` with Windows DLL search path and keep handle alive."""
    if not sys.platform.startswith("win") or not hasattr(os, "add_dll_directory"):
        return
    try:
        resolved = directory.resolve()
    except OSError:
        resolved = directory
    if resolved in _ADDED_DLL_DIRS or not resolved.is_dir():
        return
    try:
        handle = os.add_dll_directory(str(resolved))
        _DLL_DIR_HANDLES.append(handle)
        _ADDED_DLL_DIRS.add(resolved)
    except OSError:
        pass


def _platform_lib_names() -> Tuple[str, ...]:
    if sys.platform.startswith("win"):
        return ("empqp_ffi.dll", "libempqp_ffi.dll")
    if sys.platform == "darwin":
        return ("libempqp_ffi.dylib",)
    return ("libempqp_ffi.so",)


def _candidate_library_paths() -> list[Path]:
    names = _platform_lib_names()
    here = Path(__file__).resolve().parent
    # Layout: <repo>/bindings/python/empqp/_ffi.py
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        try:
            p = path.resolve()
        except OSError:
            p = path
        if p not in seen:
            seen.add(p)
            candidates.append(p)

    # 1) Bundled wheel shared libraries (`empqp/_libs/`) first.
    for name in names:
        _add(here / "_libs" / name)

    # 2) Workspace target/{release,debug} directories.
    roots = [here, here.parent, here.parent.parent, here.parent.parent.parent, Path.cwd()]
    rel_dirs = (
        Path("."),
        Path("target/release"),
        Path("crates/empqp-ffi/target/release"),
        Path("target/debug"),
        Path("crates/empqp-ffi/target/debug"),
    )
    for root in roots:
        for rel in rel_dirs:
            for name in names:
                _add(root / rel / name)
    return candidates


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.empqp_abi_version.argtypes = []
    lib.empqp_abi_version.restype = ctypes.c_uint32

    lib.empqp_last_error.argtypes = []
    lib.empqp_last_error.restype = ctypes.c_char_p

    lib.empqp_solve_config_default.argtypes = []
    lib.empqp_solve_config_default.restype = _EmpqpSolveConfig

    lib.empqp_problem_new_dense_f64.argtypes = [
        ctypes.c_size_t,  # n
        ctypes.c_size_t,  # m_ineq
        ctypes.c_size_t,  # p
        _C_DOUBLE_P,  # h
        _C_DOUBLE_P,  # c
        _C_DOUBLE_P,  # f
        _C_DOUBLE_P,  # a
        _C_DOUBLE_P,  # b
        _C_DOUBLE_P,  # s
        ctypes.c_size_t,  # m_eq
        _C_DOUBLE_P,  # a_eq
        _C_DOUBLE_P,  # b_eq
        _C_DOUBLE_P,  # s_eq
        _C_DOUBLE_P,  # lb_th
        _C_DOUBLE_P,  # ub_th
        ctypes.c_size_t,  # m_th
        _C_DOUBLE_P,  # g_th
        _C_DOUBLE_P,  # h_th
        ctypes.c_size_t,  # ny
        _C_DOUBLE_P,  # u_map_c
        _C_DOUBLE_P,  # u_map_d
        _C_VOID_PP,  # out_prob
    ]
    lib.empqp_problem_new_dense_f64.restype = ctypes.c_int32

    lib.empqp_problem_load_file.argtypes = [ctypes.c_char_p, _C_VOID_PP]
    lib.empqp_problem_load_file.restype = ctypes.c_int32

    lib.empqp_problem_dims.argtypes = [
        ctypes.c_void_p,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
    ]
    lib.empqp_problem_dims.restype = ctypes.c_int32

    lib.empqp_problem_set_output_map.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_problem_set_output_map.restype = ctypes.c_int32

    lib.empqp_problem_free.argtypes = [ctypes.c_void_p]
    lib.empqp_problem_free.restype = None

    lib.empqp_solve_offline.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpSolveConfig),
        ctypes.POINTER(_EmpqpSolveStats),
        _C_VOID_PP,
    ]
    lib.empqp_solve_offline.restype = ctypes.c_int32

    lib.empqp_solution_save_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.empqp_solution_save_file.restype = ctypes.c_int32

    lib.empqp_solution_load_file.argtypes = [ctypes.c_char_p, _C_VOID_PP]
    lib.empqp_solution_load_file.restype = ctypes.c_int32

    lib.empqp_solution_num_regions.argtypes = [ctypes.c_void_p, _C_UINT64_P]
    lib.empqp_solution_num_regions.restype = ctypes.c_int32

    lib.empqp_solution_dims.argtypes = [
        ctypes.c_void_p,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_UINT64_P,
    ]
    lib.empqp_solution_dims.restype = ctypes.c_int32

    lib.empqp_solution_get_region_law_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_get_region_law_f64.restype = ctypes.c_int32

    lib.empqp_solution_aux_flags.argtypes = [ctypes.c_void_p, _C_UINT32_P]
    lib.empqp_solution_aux_flags.restype = ctypes.c_int32

    lib.empqp_solution_get_region_output_law_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_get_region_output_law_f64.restype = ctypes.c_int32

    lib.empqp_solution_get_region_duals_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_SIZE_P,
        _C_UINT32_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_get_region_duals_f64.restype = ctypes.c_int32

    lib.empqp_solution_get_region_value_fn_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_get_region_value_fn_f64.restype = ctypes.c_int32

    lib.empqp_solution_free.argtypes = [ctypes.c_void_p]
    lib.empqp_solution_free.restype = None

    lib.empqp_verify_solution.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_EmpqpVerifyReport),
    ]
    lib.empqp_verify_solution.restype = ctypes.c_int32

    lib.empqp_evaluator_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        _C_VOID_PP,
    ]
    lib.empqp_evaluator_new.restype = ctypes.c_int32

    lib.empqp_evaluator_dims.argtypes = [ctypes.c_void_p, _C_SIZE_P, _C_SIZE_P]
    lib.empqp_evaluator_dims.restype = ctypes.c_int32

    lib.empqp_evaluator_eval_single_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_UINT32_P,
        _C_INT32_P,
    ]
    lib.empqp_evaluator_eval_single_f64.restype = ctypes.c_int32

    lib.empqp_evaluator_eval_batch_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_uint32,
        _C_DOUBLE_P,
        _C_UINT32_P,
        _C_INT32_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_evaluator_eval_batch_f64.restype = ctypes.c_int32

    lib.empqp_evaluator_free.argtypes = [ctypes.c_void_p]
    lib.empqp_evaluator_free.restype = None

    lib.empqp_online_solver_new.argtypes = [ctypes.c_void_p, _C_VOID_PP]
    lib.empqp_online_solver_new.restype = ctypes.c_int32

    lib.empqp_online_solver_dims.argtypes = [ctypes.c_void_p, _C_SIZE_P, _C_SIZE_P]
    lib.empqp_online_solver_dims.restype = ctypes.c_int32

    lib.empqp_online_solver_solve_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_INT32_P,
    ]
    lib.empqp_online_solver_solve_f64.restype = ctypes.c_int32

    lib.empqp_online_solver_free.argtypes = [ctypes.c_void_p]
    lib.empqp_online_solver_free.restype = None

    lib.empqp_codegen_options_default.argtypes = []
    lib.empqp_codegen_options_default.restype = _EmpqpCodegenOptions

    lib.empqp_solution_codegen_c99.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_EmpqpCodegenOptions),
        _C_SIZE_P,
        ctypes.c_size_t,
        _C_VOID_PP,
    ]
    lib.empqp_solution_codegen_c99.restype = ctypes.c_int32

    lib.empqp_codegen_output_header.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        _C_SIZE_P,
    ]
    lib.empqp_codegen_output_header.restype = ctypes.c_int32

    lib.empqp_codegen_output_source.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        _C_SIZE_P,
    ]
    lib.empqp_codegen_output_source.restype = ctypes.c_int32

    lib.empqp_codegen_output_wcet.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpCodegenWcet),
    ]
    lib.empqp_codegen_output_wcet.restype = ctypes.c_int32

    lib.empqp_codegen_output_write_files.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.empqp_codegen_output_write_files.restype = ctypes.c_int32

    lib.empqp_codegen_output_free.argtypes = [ctypes.c_void_p]
    lib.empqp_codegen_output_free.restype = None


def _load_cdll(path: Path) -> ctypes.CDLL:
    _register_dll_dir(path.parent)
    try:
        return ctypes.CDLL(str(path))
    except OSError as exc:
        raise OSError(
            f"Found empQP native library at {path}, but the OS dynamic loader failed to load it: {exc}\n"
            "Common causes: incompatible architecture, older system GLIBC than the wheel target, "
            "or missing system runtime library. Install a platform wheel matching this machine "
            "(`pip install --only-binary=:all: empqp`) or rebuild locally with "
            "`cargo build --release -p empqp-ffi`."
        ) from exc


def _missing_library_error(
    *,
    env_dir: Optional[str],
    last_exc: Optional[OSError],
) -> OSError:
    names = " / ".join(_platform_lib_names())
    bundled_dir = Path(__file__).resolve().parent / "_libs"
    details: list[str] = [
        f"Could not locate the empQP native shared library ({names}).",
        "",
        "empQP distributes pre-compiled platform wheels containing the native Rust library "
        f"under `{bundled_dir}`. If you installed from a source distribution (sdist) or a "
        "repository checkout without compiling the native library, the binary will be absent.",
    ]
    if env_dir:
        details.append(
            f"Note: EMPQP_LIB_DIR={env_dir!r} is set, but none of ({names}) was found there."
        )
    details.extend(
        [
            "",
            "How to fix:",
            "  1. Install a pre-built platform wheel for your OS/architecture:",
            "       pip install --only-binary=:all: empqp",
            "  2. Or build the native C99 FFI library from source (requires Rust >= 1.89):",
            "       cargo build --release -p empqp-ffi",
            f"     and point empqp to it via EMPQP_LIB_PATH=/path/to/{_platform_lib_names()[0]} "
            "or EMPQP_LIB_DIR=/path/to/target/release",
            "     (or build a self-contained wheel with `python bindings/python/scripts/build_wheel.py`).",
        ]
    )
    err = OSError("\n".join(details))
    if last_exc is not None:
        err.__cause__ = last_exc
    return err


def load_library(path: Optional[PathLike] = None) -> ctypes.CDLL:
    """Load and cache ``libempqp_ffi`` (auto-discovering if ``path`` is omitted).

    Discovery order when ``path`` is omitted:
    ``EMPQP_LIB_PATH`` -> ``EMPQP_FFI_LIB`` -> ``EMPQP_LIB_DIR`` -> bundled ``_libs/`` ->
    workspace ``target/{release,debug}`` -> ``ctypes.util.find_library``.
    """
    global _LIB
    if path is None and _LIB is not None:
        return _LIB

    with _LIB_LOCK:
        if path is None and _LIB is not None:
            return _LIB

        lib: Optional[ctypes.CDLL] = None
        env_dir: Optional[str] = None
        if path is not None:
            p = Path(path)
            if not p.is_file():
                raise OSError(
                    f"empqp_ffi shared library not found at explicit path {p}. "
                    "Verify the file exists or build it with `cargo build --release -p empqp-ffi`."
                )
            lib = _load_cdll(p)
        else:
            for env_key in ("EMPQP_LIB_PATH", "EMPQP_FFI_LIB"):
                env_path = os.environ.get(env_key)
                if env_path:
                    p = Path(env_path)
                    if not p.is_file():
                        raise OSError(
                            f"{env_key} points to missing file: {p}. "
                            "Build with `cargo build --release -p empqp-ffi` or unset the variable "
                            "to use the wheel's bundled native library."
                        )
                    lib = _load_cdll(p)
                    break

            if lib is None:
                env_dir = os.environ.get("EMPQP_LIB_DIR")
                if env_dir:
                    d = Path(env_dir)
                    _register_dll_dir(d)
                    for name in _platform_lib_names():
                        cand = d / name
                        if cand.is_file():
                            lib = _load_cdll(cand)
                            break

            if lib is None:
                for cand in _candidate_library_paths():
                    if cand.is_file():
                        lib = _load_cdll(cand)
                        break

            if lib is None:
                found = ctypes.util.find_library("empqp_ffi")
                if found:
                    p_found = Path(found)
                    if p_found.is_file():
                        lib = _load_cdll(p_found)
                    else:
                        try:
                            lib = ctypes.CDLL(found)
                        except OSError as exc:
                            raise _missing_library_error(env_dir=env_dir, last_exc=exc) from exc
                else:
                    last_exc: Optional[OSError] = None
                    for name in _platform_lib_names():
                        try:
                            lib = ctypes.CDLL(name)
                            break
                        except OSError as exc:
                            last_exc = exc
                    if lib is None:
                        raise _missing_library_error(env_dir=env_dir, last_exc=last_exc)

        _configure_signatures(lib)
        ver = int(lib.empqp_abi_version())
        if (ver >> 16) != (ABI_VERSION_1_0 >> 16):
            raise RuntimeError(
                f"Incompatible libempqp_ffi ABI version 0x{ver:08x} "
                f"(expected major {(ABI_VERSION_1_0 >> 16)})"
            )
        _LIB = lib
        return lib


def _get_lib() -> ctypes.CDLL:
    return load_library()


def _check_rc(lib: ctypes.CDLL, rc: int) -> None:
    if rc != ErrorCode.OK:
        raw = lib.empqp_last_error()
        msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
        raise EmpqpError(rc, msg)


def abi_version() -> int:
    """Return packed ABI version ``(major << 16 | minor)`` from ``libempqp_ffi``."""
    return int(_get_lib().empqp_abi_version())


# =========================================================================
# Zero-Copy Buffer Coercion Helpers
# =========================================================================


_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1


def _check_u32(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"`{name}` must be an integer, got {type(val).__name__}")
    if val < 0 or val > _U32_MAX:
        raise ValueError(f"`{name}` must be in [0, {_U32_MAX}], got {val}")
    return int(val)


def _check_u64(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"`{name}` must be an integer, got {type(val).__name__}")
    if val < 0 or val > _U64_MAX:
        raise ValueError(f"`{name}` must be in [0, {_U64_MAX}], got {val}")
    return int(val)


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"`{name}` must be a bool, got {type(val).__name__}")
    return val


def _check_enum_i32(val: Any, enum_cls: type[IntEnum], name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(
            f"`{name}` must be {enum_cls.__name__} or int, got {type(val).__name__}"
        )
    try:
        return int(enum_cls(val))
    except ValueError as exc:
        valid = [int(m) for m in enum_cls]
        raise ValueError(f"`{name}` must be one of {valid}, got {val}") from exc


def _check_real_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"`{name}` must be a real float or int, got {type(val).__name__}")
    return float(val)


def _to_real_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"`{name}` entries must be real numbers (float or int), got {type(val).__name__}"
        )
    return float(val)


def _ensure_real_numeric_ndarray(obj: Any, name: str) -> Any:
    """Validate real numeric dtype (float/int/uint) and return a NumPy ndarray (no complex/bool/object)."""
    if isinstance(obj, np.ndarray):
        if obj.dtype == _F64_DTYPE:
            return obj
        if obj.dtype.kind not in ("f", "i", "u"):
            raise TypeError(
                f"`{name}` must have a real numeric dtype (float or int), got {obj.dtype}"
            )
        return obj
    arr = np.asarray(obj)
    if arr.dtype.kind not in ("f", "i", "u"):
        raise TypeError(
            f"`{name}` must contain real numeric values (float or int), got dtype {arr.dtype}"
        )
    return np.ascontiguousarray(arr, dtype=_F64_DTYPE)


def _coerce_opt_array(obj: Optional[Any], name: str = "array") -> Optional[Any]:
    """Coerce optional non-ndarray inputs to C-contiguous float64 ndarray once."""
    if obj is None or np is None:
        return obj
    return _ensure_real_numeric_ndarray(obj, name)


def _infer_shape(obj: Any) -> Tuple[int, ...]:
    if np is not None:
        if isinstance(obj, np.ndarray):
            return obj.shape
        arr = _ensure_real_numeric_ndarray(obj, "array")
        return arr.shape
    if isinstance(obj, array.array):
        return (len(obj),)
    if isinstance(obj, (list, tuple)):
        shape: list[int] = []
        cur: Any = obj
        while isinstance(cur, (list, tuple)):
            shape.append(len(cur))
            if len(cur) == 0:
                break
            cur = cur[0]
        return tuple(shape)
    raise TypeError(f"Unsupported array type: {type(obj).__name__}")


def _as_f64_buf_addr(
    obj: Optional[Any],
    expected_shape: Tuple[int, ...],
    name: str,
) -> Tuple[Optional[Any], int]:
    """Return ``(backing_ref, raw_addr_int)`` with zero copy for aligned C-contiguous float64 ndarray."""
    if obj is None:
        return None, 0

    total = 1
    for dim in expected_shape:
        total *= dim

    if np is not None:
        if isinstance(obj, np.ndarray):
            if obj.shape != expected_shape:
                raise ValueError(
                    f"`{name}` expected shape {expected_shape}, got {obj.shape}"
                )
            if obj.dtype == _F64_DTYPE:
                flags = obj.flags
                if flags.c_contiguous and flags.aligned:
                    buf = obj  # Zero-copy borrow!
                elif flags.aligned:
                    buf = np.ascontiguousarray(obj, dtype=_F64_DTYPE)
                else:
                    buf = np.array(obj, dtype=_F64_DTYPE, order="C", copy=True)
            else:
                if obj.dtype.kind not in ("f", "i", "u"):
                    raise TypeError(
                        f"`{name}` must have a real numeric dtype (float or int), got {obj.dtype}"
                    )
                if obj.flags.aligned:
                    buf = np.ascontiguousarray(obj, dtype=_F64_DTYPE)
                else:
                    buf = np.array(obj, dtype=_F64_DTYPE, order="C", copy=True)
        else:
            buf = _ensure_real_numeric_ndarray(obj, name)
            if buf.shape != expected_shape:
                raise ValueError(
                    f"`{name}` expected shape {expected_shape}, got {buf.shape}"
                )
            if not buf.flags.aligned:
                buf = np.array(buf, dtype=_F64_DTYPE, order="C", copy=True)
        if total == 0:
            return buf, 0
        return buf, int(buf.ctypes.data)

    # Pure-stdlib fallback when NumPy is not installed.
    flat: list[float] = []
    if len(expected_shape) == 1:
        seq = list(obj)
        if len(seq) != expected_shape[0]:
            raise ValueError(f"`{name}` expected length {expected_shape[0]}, got {len(seq)}")
        flat = [_to_real_float(x, name) for x in seq]
    elif len(expected_shape) == 2:
        rows = list(obj)
        if len(rows) != expected_shape[0]:
            raise ValueError(
                f"`{name}` expected {expected_shape[0]} rows, got {len(rows)}"
            )
        for r in rows:
            if not isinstance(r, (list, tuple, array.array)):
                raise ValueError(f"`{name}` expected 2D sequence, got row of type {type(r).__name__}")
            row_seq = list(r)
            if len(row_seq) != expected_shape[1]:
                raise ValueError(
                    f"`{name}` expected {expected_shape[1]} cols, got {len(row_seq)}"
                )
            flat.extend(_to_real_float(x, name) for x in row_seq)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported expected_shape {expected_shape} without NumPy")
    if total == 0:
        return None, 0
    arr_buf = array.array("d", flat)
    return arr_buf, int(arr_buf.buffer_info()[0])


def _as_f64_c_ptr(
    obj: Optional[Any],
    expected_shape: Tuple[int, ...],
    name: str,
) -> Tuple[Optional[Any], Any]:
    """Return ``(backing_ref, POINTER(c_double))`` with zero copy for aligned C-contiguous float64 ndarray."""
    buf, addr = _as_f64_buf_addr(obj, expected_shape, name)
    if addr == 0:
        return buf, _C_DOUBLE_P()
    return buf, ctypes.cast(addr, _C_DOUBLE_P)


def _validate_out_ndarray(
    arr: Any,
    expected_shape: Tuple[int, ...],
    expected_dtype: Any,
    name: str,
) -> Any:
    if np is None or not isinstance(arr, np.ndarray):
        raise TypeError(f"`{name}` must be a C-contiguous writable numpy.ndarray")
    if arr.shape != expected_shape:
        raise ValueError(f"`{name}` expected shape {expected_shape}, got {arr.shape}")
    if arr.dtype != expected_dtype:
        raise ValueError(f"`{name}` expected dtype {expected_dtype}, got {arr.dtype}")
    flags = arr.flags
    if not flags.c_contiguous:
        raise ValueError(f"`{name}` must be C-contiguous")
    if not flags.aligned:
        raise ValueError(f"`{name}` must be aligned")
    if not flags.writeable:
        raise ValueError(f"`{name}` must be writeable")
    return arr


def _encode_path(path: PathLike) -> bytes:
    p = os.fspath(path)
    if isinstance(p, str):
        return p.encode("utf-8")
    return bytes(p)


# =========================================================================
# RAII Opaque Handle Base
# =========================================================================


class _BorrowGuard:
    """Zero-generator context manager for thread-safe opaque handle borrowing."""

    __slots__ = ("_handle",)

    def __init__(self, handle: "_HandleBase") -> None:
        self._handle = handle

    def __enter__(self) -> ctypes.c_void_p:
        return self._handle._acquire_c_ptr()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._handle._release_ptr()


class _HandleBase:
    _c_void_p = ctypes.c_void_p
    _ptr: Optional[int]
    _c_ptr: Optional[ctypes.c_void_p]
    _lib: ctypes.CDLL
    _free_fn: Any

    def __init__(self, ptr: int, lib: ctypes.CDLL, free_fn: Any) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_ops = 0
        self._closing = False
        self._ptr = int(ptr)
        self._c_ptr = self._c_void_p(self._ptr)
        self._lib = lib
        self._free_fn = free_fn

    @property
    def closed(self) -> bool:
        return getattr(self, "_closing", False) or not getattr(self, "_ptr", None)

    def _acquire_ptr_int(self) -> int:
        lock = getattr(self, "_lock", None)
        if lock is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        with lock:
            ptr = self._ptr
            if self._closing or not ptr:
                raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
            self._active_ops += 1
            return ptr

    def _acquire_c_ptr(self) -> ctypes.c_void_p:
        lock = getattr(self, "_lock", None)
        if lock is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        with lock:
            c_ptr = self._c_ptr
            if self._closing or not self._ptr or c_ptr is None:
                raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
            self._active_ops += 1
            return c_ptr

    def _release_ptr(self) -> None:
        with self._lock:
            self._active_ops -= 1
            if self._closing and self._active_ops == 0:
                self._cond.notify_all()

    def _borrow_ptr(self) -> _BorrowGuard:
        return _BorrowGuard(self)

    def close(self) -> None:
        cond = getattr(self, "_cond", None)
        if cond is None:
            ptr = getattr(self, "_ptr", None)
            if ptr:
                self._ptr = None
                self._c_ptr = None
                free_fn = getattr(self, "_free_fn", None)
                if free_fn is not None:
                    free_fn(self._c_void_p(ptr))
            return
        with cond:
            self._closing = True
            while self._active_ops > 0:
                cond.wait()
            ptr = getattr(self, "_ptr", None)
            if not ptr:
                return
            self._ptr = None
            self._c_ptr = None
            free_fn = getattr(self, "_free_fn", None)
        if free_fn is not None:
            free_fn(self._c_void_p(ptr))

    def __enter__(self) -> Any:
        lock = getattr(self, "_lock", None)
        if lock is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        with lock:
            ptr = getattr(self, "_ptr", None)
            if self._closing or not ptr:
                raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# =========================================================================
# Public Python API Classes
# =========================================================================


class Problem(_HandleBase):
    """Owned mpQP / mpLP problem handle (``EmpqpProblem``)."""

    def __init__(self, ptr: int, lib: ctypes.CDLL) -> None:
        super().__init__(ptr, lib, lib.empqp_problem_free)

    @classmethod
    def from_dense(
        cls,
        *,
        H: Optional[Any] = None,
        c: Optional[Any] = None,
        F: Optional[Any] = None,
        A: Optional[Any] = None,
        b: Optional[Any] = None,
        S: Optional[Any] = None,
        A_eq: Optional[Any] = None,
        b_eq: Optional[Any] = None,
        S_eq: Optional[Any] = None,
        lb_th: Any,
        ub_th: Any,
        G_th: Optional[Any] = None,
        h_th: Optional[Any] = None,
        u_map_C: Optional[Any] = None,
        u_map_d: Optional[Any] = None,
        n: Optional[int] = None,
    ) -> "Problem":
        """Construct a :class:`Problem` from dense row-major NumPy arrays or sequences.

        Zero-copy borrows C-contiguous ``float64`` NumPy arrays during validation.
        """
        lib = _get_lib()

        # Coerce non-ndarray inputs once so shape inference never discards a converted array.
        if np is not None:
            lb_th, ub_th = _coerce_opt_array(lb_th, "lb_th"), _coerce_opt_array(ub_th, "ub_th")
            H, c, F = (
                _coerce_opt_array(H, "H"),
                _coerce_opt_array(c, "c"),
                _coerce_opt_array(F, "F"),
            )
            A, b, S = (
                _coerce_opt_array(A, "A"),
                _coerce_opt_array(b, "b"),
                _coerce_opt_array(S, "S"),
            )
            A_eq, b_eq, S_eq = (
                _coerce_opt_array(A_eq, "A_eq"),
                _coerce_opt_array(b_eq, "b_eq"),
                _coerce_opt_array(S_eq, "S_eq"),
            )
            G_th, h_th = _coerce_opt_array(G_th, "G_th"), _coerce_opt_array(h_th, "h_th")
            u_map_C, u_map_d = (
                _coerce_opt_array(u_map_C, "u_map_C"),
                _coerce_opt_array(u_map_d, "u_map_d"),
            )

        lb_shape = _infer_shape(lb_th)
        if len(lb_shape) != 1 or lb_shape[0] <= 0:
            raise ValueError(f"`lb_th` must be a non-empty 1D array, got shape {lb_shape}")
        p = lb_shape[0]

        if n is not None:
            if isinstance(n, bool) or not isinstance(n, int):
                raise TypeError(f"`n` must be a positive integer or None, got {type(n).__name__}")
            if n <= 0:
                raise ValueError(f"`n` must be positive, got {n}")
        else:
            for arr, axis in ((H, 0), (c, 0), (F, 0), (A, 1), (A_eq, 1), (u_map_C, 1)):
                if arr is not None:
                    sh = _infer_shape(arr)
                    if len(sh) > axis and sh[axis] > 0:
                        n = sh[axis]
                        break
        if n is None or n <= 0:
            raise ValueError("Could not infer positive decision dimension `n`; pass `n=...`")

        if A is not None:
            a_shape = _infer_shape(A)
            if len(a_shape) != 2:
                raise ValueError(f"`A` must be 2D (m_ineq, n), got shape {a_shape}")
            m_ineq = a_shape[0]
        elif b is not None:
            b_shape = _infer_shape(b)
            if len(b_shape) != 1:
                raise ValueError(f"`b` must be 1D (m_ineq,), got shape {b_shape}")
            m_ineq = b_shape[0]
        else:
            m_ineq = 0

        if A_eq is not None:
            aeq_shape = _infer_shape(A_eq)
            if len(aeq_shape) != 2:
                raise ValueError(f"`A_eq` must be 2D (m_eq, n), got shape {aeq_shape}")
            m_eq = aeq_shape[0]
        elif b_eq is not None:
            beq_shape = _infer_shape(b_eq)
            if len(beq_shape) != 1:
                raise ValueError(f"`b_eq` must be 1D (m_eq,), got shape {beq_shape}")
            m_eq = beq_shape[0]
        else:
            m_eq = 0

        if G_th is not None:
            g_shape = _infer_shape(G_th)
            if len(g_shape) != 2:
                raise ValueError(f"`G_th` must be 2D (m_th, p), got shape {g_shape}")
            m_th = g_shape[0]
        elif h_th is not None:
            h_shape = _infer_shape(h_th)
            if len(h_shape) != 1:
                raise ValueError(f"`h_th` must be 1D (m_th,), got shape {h_shape}")
            m_th = h_shape[0]
        else:
            m_th = 0

        if u_map_C is not None:
            uc_shape = _infer_shape(u_map_C)
            if len(uc_shape) != 2:
                raise ValueError(f"`u_map_C` must be 2D (ny, n), got shape {uc_shape}")
            ny = uc_shape[0]
        else:
            ny = 0

        keepalive: list[Any] = []

        def bind(arr: Optional[Any], shape: Tuple[int, ...], label: str) -> Any:
            buf, ptr = _as_f64_c_ptr(arr, shape, label)
            if buf is not None:
                keepalive.append(buf)
            return ptr

        h_p = bind(H, (n, n), "H")
        c_p = bind(c, (n,), "c")
        f_p = bind(F, (n, p), "F")
        a_p = bind(A, (m_ineq, n), "A")
        b_p = bind(b, (m_ineq,), "b")
        s_p = bind(S, (m_ineq, p), "S")
        aeq_p = bind(A_eq, (m_eq, n), "A_eq")
        beq_p = bind(b_eq, (m_eq,), "b_eq")
        seq_p = bind(S_eq, (m_eq, p), "S_eq")
        lb_p = bind(lb_th, (p,), "lb_th")
        ub_p = bind(ub_th, (p,), "ub_th")
        gth_p = bind(G_th, (m_th, p), "G_th")
        hth_p = bind(h_th, (m_th,), "h_th")
        uc_p = bind(u_map_C, (ny, n), "u_map_C")
        ud_p = bind(u_map_d, (ny,), "u_map_d")

        out_prob = ctypes.c_void_p()
        rc = lib.empqp_problem_new_dense_f64(
            n,
            m_ineq,
            p,
            h_p,
            c_p,
            f_p,
            a_p,
            b_p,
            s_p,
            m_eq,
            aeq_p,
            beq_p,
            seq_p,
            lb_p,
            ub_p,
            m_th,
            gth_p,
            hth_p,
            ny,
            uc_p,
            ud_p,
            ctypes.byref(out_prob),
        )
        _check_rc(lib, rc)
        return cls(int(out_prob.value), lib)

    @classmethod
    def load(cls, path: PathLike) -> "Problem":
        """Load an ``.mpqpbin`` v1 problem file from disk."""
        lib = _get_lib()
        out_prob = ctypes.c_void_p()
        rc = lib.empqp_problem_load_file(_encode_path(path), ctypes.byref(out_prob))
        _check_rc(lib, rc)
        return cls(int(out_prob.value), lib)

    @property
    def dims(self) -> Tuple[int, int, int, int, int, int]:
        """Return ``(n, m, p, m_eq, m_th, ny)``."""
        n = ctypes.c_size_t()
        m = ctypes.c_size_t()
        p = ctypes.c_size_t()
        m_eq = ctypes.c_size_t()
        m_th = ctypes.c_size_t()
        ny = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_problem_dims(
                ptr,
                ctypes.byref(n),
                ctypes.byref(m),
                ctypes.byref(p),
                ctypes.byref(m_eq),
                ctypes.byref(m_th),
                ctypes.byref(ny),
            )
        _check_rc(self._lib, rc)
        return (int(n.value), int(m.value), int(p.value), int(m_eq.value), int(m_th.value), int(ny.value))

    @property
    def n(self) -> int:
        return self.dims[0]

    @property
    def m(self) -> int:
        return self.dims[1]

    @property
    def p(self) -> int:
        return self.dims[2]

    @property
    def m_eq(self) -> int:
        return self.dims[3]

    @property
    def m_th(self) -> int:
        return self.dims[4]

    @property
    def ny(self) -> int:
        return self.dims[5]

    def set_output_map(self, C: Optional[Any], d: Optional[Any] = None) -> None:
        """Attach or clear optional output projection ``y*(theta) = C z*(theta) + d``."""
        if C is None:
            if d is not None:
                raise ValueError("`d` cannot be provided when `C` is None")
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_problem_set_output_map(
                    ptr, 0, _C_DOUBLE_P(), _C_DOUBLE_P()
                )
            _check_rc(self._lib, rc)
            return
        n_dim = self.n
        c_shape = _infer_shape(C)
        if len(c_shape) != 2 or c_shape[1] != n_dim:
            raise ValueError(f"`C` must have shape (ny, {n_dim}), got {c_shape}")
        ny = c_shape[0]
        c_buf, c_ptr = _as_f64_c_ptr(C, (ny, n_dim), "C")
        d_buf, d_ptr = _as_f64_c_ptr(d, (ny,), "d")
        _keep = (c_buf, d_buf)
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_problem_set_output_map(ptr, ny, c_ptr, d_ptr)
        _check_rc(self._lib, rc)

    def solve(
        self,
        *,
        radius: float = 1e-7,
        threads: int = 1,
        max_mem_bytes: int = 0,
        max_regions: int = 0,
        timeout_s: float = 0.0,
        sink_mode: Union[SinkMode, int] = SinkMode.FULL,
        verify: bool = False,
        compute_duals: bool = False,
        compute_value_fn: bool = False,
        decomp_budget: int = 0,
        raise_on_status: bool = True,
    ) -> Tuple[Optional["Solution"], SolveStats]:
        """Solve this problem offline, returning ``(solution_or_None, stats)``.

        When the solver terminates with a non-``Solved`` status (e.g. ``Infeasible``,
        ``RegionLimitReached``, ``TimeLimitReached``, ``MemoryLimitReached``) or fails
        verification:
        - If ``raise_on_status=True`` (default), raises :class:`EmpqpError` with structured
          ``err.stats`` populated.
        - If ``raise_on_status=False``, returns ``(None, stats)``.
        """
        sink_u32 = _check_u32(sink_mode, "sink_mode")
        verify_b = _check_bool(verify, "verify")
        duals_b = _check_bool(compute_duals, "compute_duals")
        vfn_b = _check_bool(compute_value_fn, "compute_value_fn")
        raise_b = _check_bool(raise_on_status, "raise_on_status")
        cfg = _EmpqpSolveConfig(
            radius=_check_real_float(radius, "radius"),
            timeout_s=_check_real_float(timeout_s, "timeout_s"),
            max_mem_bytes=_check_u64(max_mem_bytes, "max_mem_bytes"),
            max_regions=_check_u64(max_regions, "max_regions"),
            decomp_budget=_check_u64(decomp_budget, "decomp_budget"),
            threads=_check_u32(threads, "threads"),
            sink_mode=sink_u32,
            verify_flag=1 if verify_b else 0,
            compute_duals=1 if duals_b else 0,
            compute_value_fn=1 if vfn_b else 0,
            reserved_flags=0,
        )
        c_stats = _EmpqpSolveStats()
        out_sol = ctypes.c_void_p()
        sol_ptr_arg = ctypes.byref(out_sol) if sink_u32 == int(SinkMode.FULL) else _C_VOID_PP()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solve_offline(
                ptr,
                ctypes.byref(cfg),
                ctypes.byref(c_stats),
                sol_ptr_arg,
            )
        if rc != ErrorCode.OK:
            if rc in (ErrorCode.SOLVE_FAILED, ErrorCode.OUT_OF_MEMORY):
                stats = SolveStats._from_c(c_stats)
                if not raise_b:
                    return None, stats
                raw = self._lib.empqp_last_error()
                msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
                raise EmpqpError(rc, msg, stats=stats)
            _check_rc(self._lib, rc)
        stats = SolveStats._from_c(c_stats)
        sol = Solution(int(out_sol.value), self._lib) if out_sol.value else None
        return sol, stats

    def verify(self, solution: "Solution", *, threads: int = 1) -> VerifyReport:
        """Run independent verification on ``solution`` against this problem."""
        c_rep = _EmpqpVerifyReport()
        with self._borrow_ptr() as p_ptr, solution._borrow_ptr() as s_ptr:
            rc = self._lib.empqp_verify_solution(
                p_ptr,
                s_ptr,
                _check_u32(threads, "threads"),
                ctypes.byref(c_rep),
            )
        _check_rc(self._lib, rc)
        return VerifyReport._from_c(c_rep)

    def online_solver(self) -> "OnlineSolver":
        """Create a direct fixed-parameter :class:`OnlineSolver` for this problem."""
        return OnlineSolver(self)


class Solution(_HandleBase):
    """Owned explicit critical-region partition handle (``EmpqpSolution``)."""

    def __init__(self, ptr: int, lib: ctypes.CDLL) -> None:
        super().__init__(ptr, lib, lib.empqp_solution_free)
        self._cache_lock = threading.Lock()
        self._default_eval: Optional["Evaluator"] = None
        self._cuda_tables: dict[int, Any] = {}

    def close(self) -> None:
        super().close()
        cache_lock = getattr(self, "_cache_lock", None)
        ev: Optional["Evaluator"] = None
        cuda_tbls: list[Any] = []
        if cache_lock is not None:
            with cache_lock:
                ev = getattr(self, "_default_eval", None)
                self._default_eval = None
                tbl_map = getattr(self, "_cuda_tables", None)
                if tbl_map:
                    cuda_tbls = list(tbl_map.values())
                    tbl_map.clear()
        if ev is not None:
            ev.close()
        for tbl in cuda_tbls:
            tbl.close()

    @classmethod
    def load(cls, path: PathLike) -> "Solution":
        """Load an official ``EMPQPSOL 1.0`` binary file from disk."""
        lib = _get_lib()
        out_sol = ctypes.c_void_p()
        rc = lib.empqp_solution_load_file(_encode_path(path), ctypes.byref(out_sol))
        _check_rc(lib, rc)
        return cls(int(out_sol.value), lib)

    def save(self, path: PathLike) -> None:
        """Serialize this solution to disk in ``EMPQPSOL 1.0`` binary format (with CRC32)."""
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_save_file(ptr, _encode_path(path))
        _check_rc(self._lib, rc)

    @property
    def num_regions(self) -> int:
        out = ctypes.c_uint64()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_num_regions(ptr, ctypes.byref(out))
        _check_rc(self._lib, rc)
        return int(out.value)

    @property
    def dims(self) -> Tuple[int, int, int, int, int]:
        """Return ``(n, m, p, ny, n_halfspaces)``."""
        n = ctypes.c_size_t()
        m = ctypes.c_size_t()
        p = ctypes.c_size_t()
        ny = ctypes.c_size_t()
        nh = ctypes.c_uint64()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_dims(
                ptr,
                ctypes.byref(n),
                ctypes.byref(m),
                ctypes.byref(p),
                ctypes.byref(ny),
                ctypes.byref(nh),
            )
        _check_rc(self._lib, rc)
        return (int(n.value), int(m.value), int(p.value), int(ny.value), int(nh.value))

    @property
    def n(self) -> int:
        return self.dims[0]

    @property
    def m(self) -> int:
        return self.dims[1]

    @property
    def p(self) -> int:
        return self.dims[2]

    @property
    def ny(self) -> int:
        return self.dims[3]

    @property
    def num_halfspaces(self) -> int:
        return self.dims[4]

    @property
    def aux_flags(self) -> int:
        """Return ``EMPQP_SOL_HAS_*`` payload availability bitmask."""
        out = ctypes.c_uint32()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_aux_flags(ptr, ctypes.byref(out))
        _check_rc(self._lib, rc)
        return int(out.value)

    @property
    def has_primal_laws(self) -> bool:
        return bool(self.aux_flags & SOL_HAS_PRIMAL_LAWS)

    @property
    def has_duals(self) -> bool:
        return bool(self.aux_flags & SOL_HAS_DUALS)

    @property
    def has_value_fn(self) -> bool:
        return bool(self.aux_flags & SOL_HAS_VALUE_FN)

    @property
    def has_output_map(self) -> bool:
        return bool(self.aux_flags & SOL_HAS_OUTPUT_MAP)

    def region_law(self, region_idx: int) -> Tuple[Any, Any]:
        """Return ``(F_z, g_z)`` with shapes ``(n, p)`` and ``(n,)`` for ``region_idx``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        n, _, p, _, _ = self.dims
        if np is not None:
            fz = np.empty((n, p), dtype=np.float64)
            gz = np.empty((n,), dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_solution_get_region_law_f64(
                    ptr,
                    reg_u64,
                    fz.ctypes.data_as(_C_DOUBLE_P),
                    gz.ctypes.data_as(_C_DOUBLE_P),
                )
            _check_rc(self._lib, rc)
            return fz, gz
        fz_buf = (ctypes.c_double * (n * p))()
        gz_buf = (ctypes.c_double * n)()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_law_f64(
                ptr, reg_u64, fz_buf, gz_buf
            )
        _check_rc(self._lib, rc)
        fz_rows = [[float(fz_buf[i * p + j]) for j in range(p)] for i in range(n)]
        gz_list = [float(gz_buf[i]) for i in range(n)]
        return fz_rows, gz_list

    def region_output_law(self, region_idx: int) -> Tuple[Any, Any]:
        """Return projected output law ``(F_y, g_y)`` with shapes ``(ny, p)`` and ``(ny,)``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        _, _, p, ny, _ = self.dims
        if not self.has_output_map or ny == 0:
            raise EmpqpError(ErrorCode.INVALID_ARG, "solution does not store output map laws")
        if np is not None:
            fy = np.empty((ny, p), dtype=np.float64)
            gy = np.empty((ny,), dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_solution_get_region_output_law_f64(
                    ptr,
                    reg_u64,
                    fy.ctypes.data_as(_C_DOUBLE_P),
                    gy.ctypes.data_as(_C_DOUBLE_P),
                )
            _check_rc(self._lib, rc)
            return fy, gy
        fy_buf = (ctypes.c_double * (ny * p))()
        gy_buf = (ctypes.c_double * ny)()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_output_law_f64(
                ptr, reg_u64, fy_buf, gy_buf
            )
        _check_rc(self._lib, rc)
        fy_rows = [[float(fy_buf[i * p + j]) for j in range(p)] for i in range(ny)]
        gy_list = [float(gy_buf[i]) for i in range(ny)]
        return fy_rows, gy_list

    def region_duals(self, region_idx: int) -> Tuple[Any, Any, Any]:
        """Return active duals ``(indices, F_lam, g_lam)`` with shapes ``(k,)``, ``(k, p)``, ``(k,)``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        _, _, p, _, _ = self.dims
        k_c = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_duals_f64(
                ptr,
                reg_u64,
                ctypes.byref(k_c),
                _C_UINT32_P(),
                _C_DOUBLE_P(),
                _C_DOUBLE_P(),
            )
            _check_rc(self._lib, rc)
            k = int(k_c.value)
            if np is not None:
                idxs = np.empty((k,), dtype=np.uint32)
                fl = np.empty((k, p), dtype=np.float64)
                gl = np.empty((k,), dtype=np.float64)
                if k > 0:
                    rc = self._lib.empqp_solution_get_region_duals_f64(
                        ptr,
                        reg_u64,
                        ctypes.byref(k_c),
                        idxs.ctypes.data_as(_C_UINT32_P),
                        fl.ctypes.data_as(_C_DOUBLE_P),
                        gl.ctypes.data_as(_C_DOUBLE_P),
                    )
                    _check_rc(self._lib, rc)
                return idxs, fl, gl
            if k == 0:
                return [], [], []
            idx_buf = (ctypes.c_uint32 * k)()
            fl_buf = (ctypes.c_double * (k * p))()
            gl_buf = (ctypes.c_double * k)()
            rc = self._lib.empqp_solution_get_region_duals_f64(
                ptr, reg_u64, ctypes.byref(k_c), idx_buf, fl_buf, gl_buf
            )
            _check_rc(self._lib, rc)
        idx_list = [int(idx_buf[i]) for i in range(k)]
        fl_rows = [[float(fl_buf[i * p + j]) for j in range(p)] for i in range(k)]
        gl_list = [float(gl_buf[i]) for i in range(k)]
        return idx_list, fl_rows, gl_list

    def region_value_fn(self, region_idx: int) -> Tuple[Any, Any, float]:
        """Return value function ``(Q, c, d)`` of shapes ``(p, p)``, ``(p,)``, and ``float``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        _, _, p, _, _ = self.dims
        d_c = ctypes.c_double()
        if np is not None:
            q = np.empty((p, p), dtype=np.float64)
            c = np.empty((p,), dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_solution_get_region_value_fn_f64(
                    ptr,
                    reg_u64,
                    q.ctypes.data_as(_C_DOUBLE_P),
                    c.ctypes.data_as(_C_DOUBLE_P),
                    ctypes.byref(d_c),
                )
            _check_rc(self._lib, rc)
            return q, c, float(d_c.value)
        q_buf = (ctypes.c_double * (p * p))()
        c_buf = (ctypes.c_double * p)()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_value_fn_f64(
                ptr, reg_u64, q_buf, c_buf, ctypes.byref(d_c)
            )
        _check_rc(self._lib, rc)
        q_rows = [[float(q_buf[i * p + j]) for j in range(p)] for i in range(p)]
        c_list = [float(c_buf[i]) for i in range(p)]
        return q_rows, c_list, float(d_c.value)

    def verify(self, problem: Problem, *, threads: int = 1) -> VerifyReport:
        """Run independent verification against ``problem``."""
        return problem.verify(self, threads=threads)

    def evaluator(
        self,
        problem: Optional[Problem] = None,
        *,
        fallback: Union[FallbackPolicy, int] = FallbackPolicy.EXPLICIT_ONLY,
        precision: Union[EvalPrecision, int] = EvalPrecision.ADAPTIVE_EFT_106,
    ) -> "Evaluator":
        """Construct an :class:`Evaluator` over this solution."""
        return Evaluator(self, problem=problem, fallback=fallback, precision=precision)

    def _get_default_evaluator(self) -> "Evaluator":
        with self._cache_lock:
            if self.closed:
                raise EmpqpError(ErrorCode.NULL, "Solution handle has been closed")
            ev = self._default_eval
            if ev is None or ev.closed:
                ev = Evaluator(self)
                self._default_eval = ev
            return ev

    def _get_cached_cuda_table(self, device_id: int = 0, threads: int = 0) -> Any:
        from .cuda import CudaParetoTable

        with self._cache_lock:
            if self.closed:
                raise EmpqpError(ErrorCode.NULL, "Solution handle has been closed")
            tbl = self._cuda_tables.get(device_id)
            if tbl is None or getattr(tbl, "_handle", None) is None:
                tbl = CudaParetoTable.from_solution(self, device_id=device_id, threads=threads)
                self._cuda_tables[device_id] = tbl
            return tbl

    def eval(
        self,
        theta: Any,
        *,
        return_jacobian: bool = False,
        threads: int = 1,
        return_region_ids: bool = True,
        return_status: bool = True,
    ) -> Union[SingleEvalResult, BatchEvalResult]:
        """Evaluate ``z*(theta)`` using a lazily cached default :class:`Evaluator`.

        Automatically dispatches:
        - 1D ``theta`` of shape ``(p,)`` -> :class:`SingleEvalResult`
        - 2D ``theta`` of shape ``(K, p)`` -> :class:`BatchEvalResult`

        The cached evaluator is released automatically when :meth:`close` runs.
        """
        want_jac = _check_bool(return_jacobian, "return_jacobian")
        ev = self._get_default_evaluator()

        is_batch: bool
        if np is not None and isinstance(theta, np.ndarray):
            if theta.ndim == 1:
                is_batch = False
            elif theta.ndim == 2:
                is_batch = True
            else:
                raise ValueError(
                    f"`theta` must be 1D ({ev.p},) or 2D (K, {ev.p}), got shape {theta.shape}"
                )
        elif isinstance(theta, (list, tuple)):
            if len(theta) == 0:
                is_batch = True
            elif isinstance(theta[0], (list, tuple, array.array)) or (
                np is not None and isinstance(theta[0], np.ndarray)
            ):
                is_batch = True
            else:
                is_batch = False
        else:
            sh = _infer_shape(theta)
            if len(sh) == 1:
                is_batch = False
            elif len(sh) == 2:
                is_batch = True
            else:
                raise ValueError(
                    f"`theta` must be 1D ({ev.p},) or 2D (K, {ev.p}), got shape {sh}"
                )

        if not is_batch:
            if want_jac:
                raise ValueError(
                    "`return_jacobian=True` requires a 2D batch `theta` of shape (K, p)"
                )
            return ev.eval_single(theta)
        return ev.eval_batch(
            theta,
            threads=threads,
            return_region_ids=return_region_ids,
            return_status=return_status,
            return_jacobian=want_jac,
        )

    def plot_regions(self, **kwargs: Any) -> Tuple[Any, Any]:
        """Plot critical regions for this solution via :func:`empqp.viz.plot_regions`."""
        from .viz import plot_regions

        return plot_regions(self, **kwargs)

    def plot_control(self, *, surface_3d: bool = False, **kwargs: Any) -> Tuple[Any, Any]:
        """Plot a control law (2D/1D via ``plot_control_law`` or 3D via ``plot_control_surface_3d``)."""
        if not isinstance(surface_3d, bool):
            raise TypeError(f"`surface_3d` must be a bool, got {type(surface_3d).__name__}")
        if surface_3d:
            from .viz import plot_control_surface_3d

            return plot_control_surface_3d(self, **kwargs)
        from .viz import plot_control_law

        return plot_control_law(self, **kwargs)

    def generate_c99(
        self,
        *,
        prefix: str = "empqp_ctrl",
        index: Union[str, CodegenIndexMode, int] = "tondel",
        scalar: Union[str, CodegenScalar, int] = "f64",
        u_indices: Optional[Sequence[int]] = None,
        out_dir: Optional[PathLike] = None,
        emit_static_asserts: bool = True,
        tol_override: Optional[float] = None,
        max_bvh_leaf_size: int = 0,
        ohdd_max_leaf: int = 0,
        ohdd_max_depth: int = 0,
        ohdd_max_nodes: int = 0,
        ohdd_enable_dag: bool = False,
        ohdd_max_dual: int = 0,
        ohdd_eps_frag: float = 0.0,
    ) -> GeneratedC99:
        """Compile this explicit solution into freestanding zero-heap ISO C99 (``.h`` / ``.c``).

        Parameters
        ----------
        prefix:
            C symbol namespace matching ``[A-Za-z][A-Za-z0-9_]*`` (default ``"empqp_ctrl"``).
        index:
            Point-location backend: ``"tondel"`` / ``CodegenIndexMode.TONDEL_OHDD`` (default)
            or ``"bvh"`` / ``CodegenIndexMode.BVH``.
        scalar:
            Emitted C floating-point type: ``"f64"`` / ``"double"`` / ``CodegenScalar.F64``
            (default) or ``"f32"`` / ``"float"`` / ``CodegenScalar.F32``.
        u_indices:
            Optional sequence of primal output indices to emit (e.g. ``[0]`` for first-step
            MPC action ``u_0*``). ``None`` emits all ``n`` primal decision rows ``z*``.
        out_dir:
            Optional output directory; when given, writes ``<out_dir>/<prefix>.h`` and
            ``<out_dir>/<prefix>.c`` automatically.
        """
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("`prefix` must be a non-empty string")
        prefix_bytes = prefix.encode("utf-8")
        if b"\x00" in prefix_bytes:
            raise ValueError("`prefix` must not contain NUL bytes")

        if isinstance(index, str):
            norm_idx = index.strip().lower()
            if norm_idx in ("tondel", "tondel_ohdd", "tondel-ohdd", "ohdd"):
                idx_u32 = int(CodegenIndexMode.TONDEL_OHDD)
            elif norm_idx == "bvh":
                idx_u32 = int(CodegenIndexMode.BVH)
            else:
                raise ValueError(
                    f"`index` must be 'tondel' or 'bvh' (or CodegenIndexMode), got {index!r}"
                )
        else:
            idx_u32 = _check_enum_i32(index, CodegenIndexMode, "index")

        if isinstance(scalar, str):
            norm_sc = scalar.strip().lower()
            if norm_sc in ("f64", "double", "float64"):
                sc_u32 = int(CodegenScalar.F64)
            elif norm_sc in ("f32", "float", "float32"):
                sc_u32 = int(CodegenScalar.F32)
            else:
                raise ValueError(
                    f"`scalar` must be 'f64' or 'f32' (or CodegenScalar), got {scalar!r}"
                )
        else:
            sc_u32 = _check_enum_i32(scalar, CodegenScalar, "scalar")

        emit_sa_b = _check_bool(emit_static_asserts, "emit_static_asserts")
        dag_b = _check_bool(ohdd_enable_dag, "ohdd_enable_dag")

        if tol_override is None:
            tol_c = -1.0
        else:
            if isinstance(tol_override, bool) or not isinstance(tol_override, (int, float)):
                raise TypeError("`tol_override` must be a float or None")
            tol_c = float(tol_override)
            if not math.isfinite(tol_c) or tol_c < 0.0:
                raise ValueError(
                    f"`tol_override` must be finite and >= 0.0 or None, got {tol_override!r}"
                )

        if isinstance(ohdd_eps_frag, bool) or not isinstance(ohdd_eps_frag, (int, float)):
            raise TypeError("`ohdd_eps_frag` must be a float")
        eps_frag_c = float(ohdd_eps_frag)
        if not math.isfinite(eps_frag_c) or eps_frag_c < 0.0:
            raise ValueError(
                f"`ohdd_eps_frag` must be finite and >= 0.0, got {ohdd_eps_frag!r}"
            )

        c_opts = _EmpqpCodegenOptions(
            tol_override=tol_c,
            ohdd_eps_frag=eps_frag_c,
            index_mode=idx_u32,
            scalar_type=sc_u32,
            emit_static_asserts=1 if emit_sa_b else 0,
            max_bvh_leaf_size=_check_u32(max_bvh_leaf_size, "max_bvh_leaf_size"),
            ohdd_max_leaf=_check_u32(ohdd_max_leaf, "ohdd_max_leaf"),
            ohdd_max_depth=_check_u32(ohdd_max_depth, "ohdd_max_depth"),
            ohdd_max_nodes=_check_u32(ohdd_max_nodes, "ohdd_max_nodes"),
            ohdd_enable_dag=1 if dag_b else 0,
            ohdd_max_dual=_check_u32(ohdd_max_dual, "ohdd_max_dual"),
            reserved_flags=0,
        )

        if u_indices is None:
            u_buf: Any = None
            u_ptr: Any = _C_SIZE_P()
            u_len = 0
        else:
            u_list = list(u_indices)
            if len(u_list) == 0:
                raise ValueError("`u_indices` must be non-empty or None")
            checked_u: list[int] = []
            for idx_val in u_list:
                if isinstance(idx_val, bool):
                    raise ValueError(
                        f"`u_indices` entries must be non-negative ints, got {idx_val!r}"
                    )
                try:
                    iv = operator.index(idx_val)
                except TypeError as exc:
                    raise ValueError(
                        f"`u_indices` entries must be non-negative ints, got {idx_val!r}"
                    ) from exc
                if iv < 0 or iv > _C_SIZE_T_MAX:
                    raise ValueError(
                        f"`u_indices` entry {iv} out of c_size_t range [0, {_C_SIZE_T_MAX}]"
                    )
                checked_u.append(iv)
            u_buf = (ctypes.c_size_t * len(checked_u))(*checked_u)
            u_ptr = u_buf
            u_len = len(checked_u)
        _keep_u = u_buf

        out_handle = ctypes.c_void_p()
        with self._borrow_ptr() as s_ptr:
            rc = self._lib.empqp_solution_codegen_c99(
                s_ptr,
                prefix_bytes,
                ctypes.byref(c_opts),
                u_ptr,
                u_len,
                ctypes.byref(out_handle),
            )
        _check_rc(self._lib, rc)
        try:
            h_ptr = ctypes.c_void_p()
            h_len = ctypes.c_size_t()
            rc = self._lib.empqp_codegen_output_header(
                out_handle, ctypes.byref(h_ptr), ctypes.byref(h_len)
            )
            _check_rc(self._lib, rc)
            header_str = ctypes.string_at(h_ptr.value, int(h_len.value)).decode("utf-8")

            c_ptr = ctypes.c_void_p()
            c_len = ctypes.c_size_t()
            rc = self._lib.empqp_codegen_output_source(
                out_handle, ctypes.byref(c_ptr), ctypes.byref(c_len)
            )
            _check_rc(self._lib, rc)
            source_str = ctypes.string_at(c_ptr.value, int(c_len.value)).decode("utf-8")

            c_wcet = _EmpqpCodegenWcet()
            rc = self._lib.empqp_codegen_output_wcet(out_handle, ctypes.byref(c_wcet))
            _check_rc(self._lib, rc)
            report = CodegenReport._from_c(c_wcet)

            if out_dir is not None:
                rc = self._lib.empqp_codegen_output_write_files(
                    out_handle, _encode_path(out_dir)
                )
                _check_rc(self._lib, rc)
        finally:
            self._lib.empqp_codegen_output_free(out_handle)

        return GeneratedC99(
            prefix=prefix,
            header=header_str,
            source=source_str,
            wcet=report,
        )


class Evaluator(_HandleBase):
    """BVH/SIMD explicit point-location evaluator with exact ``F_z`` Jacobian export."""

    def __init__(
        self,
        solution: Solution,
        *,
        problem: Optional[Problem] = None,
        fallback: Union[FallbackPolicy, int] = FallbackPolicy.EXPLICIT_ONLY,
        precision: Union[EvalPrecision, int] = EvalPrecision.ADAPTIVE_EFT_106,
    ) -> None:
        fallback_i32 = _check_enum_i32(fallback, FallbackPolicy, "fallback")
        precision_i32 = _check_enum_i32(precision, EvalPrecision, "precision")
        lib = solution._lib
        out_eval = ctypes.c_void_p()
        with solution._borrow_ptr() as s_ptr:
            if problem is not None:
                with problem._borrow_ptr() as p_ptr:
                    rc = lib.empqp_evaluator_new(
                        s_ptr,
                        p_ptr,
                        fallback_i32,
                        precision_i32,
                        ctypes.byref(out_eval),
                    )
            else:
                rc = lib.empqp_evaluator_new(
                    s_ptr,
                    ctypes.c_void_p(0),
                    fallback_i32,
                    precision_i32,
                    ctypes.byref(out_eval),
                )
        _check_rc(lib, rc)
        super().__init__(int(out_eval.value), lib, lib.empqp_evaluator_free)
        self._n, self._p = self._query_dims()
        self._n_shape = (self._n,)
        self._p_shape = (self._p,)
        self._fn_single, self._fn_batch, _ = _get_fast_fns(lib)

    def _query_dims(self) -> Tuple[int, int]:
        n = ctypes.c_size_t()
        p = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_evaluator_dims(
                ptr, ctypes.byref(n), ctypes.byref(p)
            )
        _check_rc(self._lib, rc)
        return int(n.value), int(p.value)

    @property
    def n(self) -> int:
        return self._n

    @property
    def p(self) -> int:
        return self._p

    def eval_single(self, theta: Any) -> SingleEvalResult:
        """Evaluate ``z*(theta)`` for a single parameter vector of shape ``(p,)``."""
        th_buf, th_addr = _as_f64_buf_addr(theta, self._p_shape, "theta")
        _keep = th_buf
        rid, st, _, rid_addr, st_addr, _ = _get_scalar_scratch()
        if np is not None:
            z_out = np.empty(self._n_shape, dtype=_F64_DTYPE)
            ptr = self._acquire_ptr_int()
            try:
                rc = self._fn_single(ptr, th_addr, int(z_out.ctypes.data), rid_addr, st_addr)
            finally:
                self._release_ptr()
            if rc != 0:
                _check_rc(self._lib, rc)
            return SingleEvalResult(
                z=z_out, region_id=rid.value, status=_EVAL_STATUS_BY_CODE[st.value]
            )

        z_buf = (ctypes.c_double * self._n)()
        ptr = self._acquire_ptr_int()
        try:
            rc = self._fn_single(ptr, th_addr, ctypes.addressof(z_buf), rid_addr, st_addr)
        finally:
            self._release_ptr()
        if rc != 0:
            _check_rc(self._lib, rc)
        return SingleEvalResult(
            z=[float(z_buf[i]) for i in range(self._n)],
            region_id=rid.value,
            status=_EVAL_STATUS_BY_CODE[st.value],
        )

    def eval_batch(
        self,
        thetas: Any,
        *,
        threads: int = 1,
        return_region_ids: bool = True,
        return_status: bool = True,
        return_jacobian: bool = False,
        z_out: Optional[Any] = None,
        region_ids_out: Optional[Any] = None,
        status_out: Optional[Any] = None,
        fz_out: Optional[Any] = None,
    ) -> BatchEvalResult:
        """Zero-copy batch evaluation over row-major ``thetas`` of shape ``(n_batch, p)``.

        When ``return_jacobian=True`` (or ``fz_out`` is supplied), writes the exact
        ``(n_batch, n, p)`` affine feedback Jacobian ``F_z = dz*/dtheta`` per query.
        """
        threads_u32 = _check_u32(threads, "threads")
        want_reg_b = _check_bool(return_region_ids, "return_region_ids")
        want_st_b = _check_bool(return_status, "return_status")
        want_fz_b = _check_bool(return_jacobian, "return_jacobian")

        if isinstance(thetas, (list, tuple)) and len(thetas) == 0:
            n_batch = 0
            th_buf: Optional[Any] = None
            th_addr = 0
        else:
            th_coerced = _coerce_opt_array(thetas)
            sh = _infer_shape(th_coerced)
            if len(sh) != 2 or sh[1] != self._p:
                raise ValueError(f"`thetas` must have shape (n_batch, {self._p}), got {sh}")
            n_batch = sh[0]
            th_buf, th_addr = _as_f64_buf_addr(th_coerced, (n_batch, self._p), "thetas")
        _keep = th_buf

        want_reg = want_reg_b or (region_ids_out is not None)
        want_st = want_st_b or (status_out is not None)
        want_fz = want_fz_b or (fz_out is not None)

        if np is not None:
            if z_out is None:
                z_arr = np.empty((n_batch, self._n), dtype=np.float64)
            else:
                z_arr = _validate_out_ndarray(z_out, (n_batch, self._n), np.float64, "z_out")
            z_addr = int(z_arr.ctypes.data) if n_batch > 0 else 0

            if want_reg:
                if region_ids_out is None:
                    reg_arr = np.empty((n_batch,), dtype=np.uint32)
                else:
                    reg_arr = _validate_out_ndarray(
                        region_ids_out, (n_batch,), np.uint32, "region_ids_out"
                    )
                reg_addr = int(reg_arr.ctypes.data) if n_batch > 0 else 0
            else:
                reg_arr = None
                reg_addr = 0

            if want_st:
                if status_out is None:
                    st_arr = np.empty((n_batch,), dtype=np.int32)
                else:
                    st_arr = _validate_out_ndarray(
                        status_out, (n_batch,), np.int32, "status_out"
                    )
                st_addr = int(st_arr.ctypes.data) if n_batch > 0 else 0
            else:
                st_arr = None
                st_addr = 0

            if want_fz:
                if fz_out is None:
                    fz_arr = np.empty((n_batch, self._n, self._p), dtype=np.float64)
                else:
                    fz_arr = _validate_out_ndarray(
                        fz_out, (n_batch, self._n, self._p), np.float64, "fz_out"
                    )
                fz_addr = int(fz_arr.ctypes.data) if n_batch > 0 else 0
            else:
                fz_arr = None
                fz_addr = 0

            ptr = self._acquire_ptr_int()
            try:
                rc = self._fn_batch(
                    ptr,
                    th_addr,
                    n_batch,
                    threads_u32,
                    z_addr,
                    reg_addr,
                    st_addr,
                    fz_addr,
                )
            finally:
                self._release_ptr()
            if rc != 0:
                _check_rc(self._lib, rc)
            return BatchEvalResult(
                z=z_arr, region_ids=reg_arr, status=st_arr, fz_jacobian=fz_arr
            )

        # Pure-stdlib fallback when NumPy is not installed.
        if (
            z_out is not None
            or region_ids_out is not None
            or status_out is not None
            or fz_out is not None
        ):
            raise TypeError(
                "Pre-allocated output buffers (`z_out`, `region_ids_out`, `status_out`, `fz_out`) "
                "require NumPy"
            )
        z_buf = (ctypes.c_double * (n_batch * self._n))()
        reg_buf = (ctypes.c_uint32 * n_batch)() if want_reg else None
        st_buf = (ctypes.c_int32 * n_batch)() if want_st else None
        fz_buf = (ctypes.c_double * (n_batch * self._n * self._p))() if want_fz else None
        ptr = self._acquire_ptr_int()
        try:
            rc = self._fn_batch(
                ptr,
                th_addr,
                n_batch,
                threads_u32,
                ctypes.addressof(z_buf) if n_batch > 0 else 0,
                ctypes.addressof(reg_buf) if (reg_buf is not None and n_batch > 0) else 0,
                ctypes.addressof(st_buf) if (st_buf is not None and n_batch > 0) else 0,
                ctypes.addressof(fz_buf) if (fz_buf is not None and n_batch > 0) else 0,
            )
        finally:
            self._release_ptr()
        if rc != 0:
            _check_rc(self._lib, rc)
        z_list = [
            [float(z_buf[q * self._n + i]) for i in range(self._n)] for q in range(n_batch)
        ]
        reg_list = [int(reg_buf[q]) for q in range(n_batch)] if reg_buf is not None else None
        st_list = [int(st_buf[q]) for q in range(n_batch)] if st_buf is not None else None
        if fz_buf is not None:
            np_sz = self._n * self._p
            fz_list: Optional[list[Any]] = [
                [
                    [float(fz_buf[q * np_sz + i * self._p + j]) for j in range(self._p)]
                    for i in range(self._n)
                ]
                for q in range(n_batch)
            ]
        else:
            fz_list = None
        return BatchEvalResult(
            z=z_list, region_ids=reg_list, status=st_list, fz_jacobian=fz_list
        )


class OnlineSolver(_HandleBase):
    """Direct fixed-parameter active-set QP/LP solver (``EmpqpOnlineSolver``)."""

    def __init__(self, problem: Problem) -> None:
        lib = problem._lib
        out_solver = ctypes.c_void_p()
        with problem._borrow_ptr() as p_ptr:
            rc = lib.empqp_online_solver_new(p_ptr, ctypes.byref(out_solver))
        _check_rc(lib, rc)
        super().__init__(int(out_solver.value), lib, lib.empqp_online_solver_free)
        n = ctypes.c_size_t()
        p = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = lib.empqp_online_solver_dims(ptr, ctypes.byref(n), ctypes.byref(p))
        _check_rc(lib, rc)
        self._n = int(n.value)
        self._p = int(p.value)
        self._n_shape = (self._n,)
        self._p_shape = (self._p,)
        _, _, self._fn_solve = _get_fast_fns(lib)

    @property
    def n(self) -> int:
        return self._n

    @property
    def p(self) -> int:
        return self._p

    def solve(self, theta: Any) -> OnlineSolveResult:
        """Solve the fixed-parameter QP/LP at ``theta`` (shape ``(p,)``)."""
        th_buf, th_addr = _as_f64_buf_addr(theta, self._p_shape, "theta")
        _keep = th_buf
        _, st, obj, _, st_addr, obj_addr = _get_scalar_scratch()
        if np is not None:
            z_out = np.empty(self._n_shape, dtype=_F64_DTYPE)
            ptr = self._acquire_ptr_int()
            try:
                rc = self._fn_solve(ptr, th_addr, int(z_out.ctypes.data), obj_addr, st_addr)
            finally:
                self._release_ptr()
            if rc != 0:
                _check_rc(self._lib, rc)
            return OnlineSolveResult(
                z=z_out, objective=obj.value, status=_ONLINE_STATUS_BY_CODE[st.value]
            )

        z_buf = (ctypes.c_double * self._n)()
        ptr = self._acquire_ptr_int()
        try:
            rc = self._fn_solve(ptr, th_addr, ctypes.addressof(z_buf), obj_addr, st_addr)
        finally:
            self._release_ptr()
        if rc != 0:
            _check_rc(self._lib, rc)
        return OnlineSolveResult(
            z=[float(z_buf[i]) for i in range(self._n)],
            objective=obj.value,
            status=_ONLINE_STATUS_BY_CODE[st.value],
        )
