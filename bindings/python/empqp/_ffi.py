"""Zero-dependency ctypes bindings and zero-copy NumPy wrappers for ``libempqp_ffi``."""

from __future__ import annotations

import array
import ctypes
import ctypes.util
from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag
import math
import operator
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional pure-stdlib fallback
    np = None  # type: ignore[assignment]

PathLike = Union[str, os.PathLike]

ABI_VERSION_1_0 = 0x0001_0000
ABI_VERSION_1_1 = 0x0001_0001
ABI_VERSION = ABI_VERSION_1_1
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
    BOUNDARY = 2
    LIPSCHITZ = 3


class RegionFlags(IntFlag):
    QR_PROTECTED = 1 << 0
    DEGENERATE_PRIMAL = 1 << 1
    DEGENERATE_DUAL = 1 << 2
    RADIUS_LOWER_BOUND = 1 << 3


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


class IndexMode(IntEnum):
    PARETO_SLIM = 0
    MAX_SPEED = 1
    TONDEL_OHDD = 2
    ULTRA_SLIM = 3


class TopKRanking(IntEnum):
    CROSS_EXACT = 0
    CROSS_ZERO_LP = 1
    EXACT_CHEB = 2
    STORED_RADIUS = 3


class HybridPath(IntEnum):
    EXPLICIT_HIT = 0
    WARM_START = 1
    COLD_FALLBACK = 2
    OUT_OF_DOMAIN = 3
    INFEASIBLE = 4
    NUMERICAL_ERROR = 5


class AuditStatus(IntEnum):
    PASS = 0
    FAIL = 1
    UNKNOWN = 2


class CodegenIndexMode(IntEnum):
    BVH = 0
    TONDEL_OHDD = 1
    FAST_BST = 2


class CodegenScalar(IntEnum):
    F64 = 0
    F32 = 1


class CodegenBoundaryPolicy(IntEnum):
    AUTO = 0
    STRICT = 1
    EXTRAPOLATE = 2
    CLAMP_DOMAIN = 3


class CodegenStorageScalar(IntEnum):
    SAME = 0
    F64 = 1
    F32 = 2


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
# ABI v1.1 Extended `ctypes.Structure` Definitions (Exact 1:1 with `empqp.h`)
# =========================================================================


class _EmpqpSolveConfigEx(ctypes.Structure):
    """72 bytes, 8-byte aligned."""

    _fields_ = [
        ("radius", ctypes.c_double),
        ("timeout_s", ctypes.c_double),
        ("max_mem_bytes", ctypes.c_uint64),
        ("max_regions", ctypes.c_uint64),
        ("decomp_budget", ctypes.c_uint64),
        ("threads", ctypes.c_uint32),
        ("sink_mode", ctypes.c_uint32),
        ("verify_flag", ctypes.c_uint32),
        ("compute_primal_laws", ctypes.c_uint32),
        ("compute_duals", ctypes.c_uint32),
        ("compute_value_fn", ctypes.c_uint32),
        ("strict_radius_cut", ctypes.c_uint32),
        ("reserved_flags", ctypes.c_uint32),
    ]


class _EmpqpSolveStatsEx(ctypes.Structure):
    """448 bytes, 8-byte aligned."""

    _fields_ = [
        ("n_regions", ctypes.c_uint64),
        ("n_halfspaces", ctypes.c_uint64),
        ("n_candidates_checked", ctypes.c_uint64),
        ("n_lp_calls", ctypes.c_uint64),
        ("n_qr_protected", ctypes.c_uint64),
        ("n_ray_rescues", ctypes.c_uint64),
        ("inward_probes", ctypes.c_uint64),
        ("zero_vol_expanded", ctypes.c_uint64),
        ("n_thin_traversed", ctypes.c_uint64),
        ("n_eft_ir_calls", ctypes.c_uint64),
        ("n_ambiguous_radius_kept", ctypes.c_uint64),
        ("n_ambiguous_radius_thin", ctypes.c_uint64),
        ("lipschitz_worst_region_idx", ctypes.c_uint64),
        ("sink_bytes", ctypes.c_uint64),
        ("max_kkt_residual", ctypes.c_double),
        ("solve_time_secs", ctypes.c_double),
        ("min_radius_norm", ctypes.c_double),
        ("max_radius_norm", ctypes.c_double),
        ("lipschitz_max_spectral_norm", ctypes.c_double),
        ("lipschitz_max_frobenius_norm", ctypes.c_double),
        ("lipschitz_max_l1_norm", ctypes.c_double),
        ("lipschitz_max_linf_norm", ctypes.c_double),
        ("solve_status", ctypes.c_int32),
        ("problem_class", ctypes.c_int32),
        ("verify_status", ctypes.c_int32),
        ("verify_passed", ctypes.c_int32),
        ("status_reason", ctypes.c_char * 256),
    ]


class _EmpqpRegionCallbackView(ctypes.Structure):
    """88 bytes on 64-bit platforms (56 bytes on 32-bit), 8-byte aligned."""

    _fields_ = [
        ("region_idx", ctypes.c_uint64),
        ("cheb_radius_norm", ctypes.c_double),
        ("n_facets", ctypes.c_size_t),
        ("n_active", ctypes.c_size_t),
        ("active_set", ctypes.POINTER(ctypes.c_uint32)),
        ("a_orig", ctypes.POINTER(ctypes.c_double)),
        ("b_orig", ctypes.POINTER(ctypes.c_double)),
        ("cheb_center_orig", ctypes.POINTER(ctypes.c_double)),
        ("f_z", ctypes.POINTER(ctypes.c_double)),
        ("g_z", ctypes.POINTER(ctypes.c_double)),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


_EMPQP_REGION_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(_EmpqpRegionCallbackView),
    ctypes.c_void_p,
)


class _EmpqpFairAuditReport(ctypes.Structure):
    """120 bytes, 8-byte aligned."""

    _fields_ = [
        ("n_emp_ge_1e7", ctypes.c_uint64),
        ("n_emp_gt_1e6", ctypes.c_uint64),
        ("n_certified_witnesses", ctypes.c_uint64),
        ("n_evaluated", ctypes.c_uint64),
        ("n_unresolved", ctypes.c_uint64),
        ("n_ext", ctypes.c_uint64),
        ("missed_uncovered", ctypes.c_uint64),
        ("missed_infeasible", ctypes.c_uint64),
        ("missed_suboptimal", ctypes.c_uint64),
        ("missed_total", ctypes.c_uint64),
        ("missed_upper_bound", ctypes.c_uint64),
        ("n_distinct_laws_gt_1e6", ctypes.c_uint64),
        ("runtime_secs", ctypes.c_double),
        ("strict_status", ctypes.c_int32),
        ("relaxed_status", ctypes.c_int32),
        ("has_tier_b", ctypes.c_int32),
        ("is_strictly_convex", ctypes.c_int32),
    ]


class _EmpqpEvaluatorMemoryReport(ctypes.Structure):
    """112 bytes, 8-byte aligned."""

    _fields_ = [
        ("super_tree_bytes", ctypes.c_uint64),
        ("hot_hrep_bytes", ctypes.c_uint64),
        ("hot_law_bytes", ctypes.c_uint64),
        ("cold_hrep_i8_bytes", ctypes.c_uint64),
        ("exact_cold_hrep_bytes", ctypes.c_uint64),
        ("full_hrep_bytes", ctypes.c_uint64),
        ("rank1_forest_bytes", ctypes.c_uint64),
        ("bvh_bytes", ctypes.c_uint64),
        ("ohdd_bytes", ctypes.c_uint64),
        ("active_sets_bytes", ctypes.c_uint64),
        ("qp_core_bytes", ctypes.c_uint64),
        ("exact_hrep_fallback_bytes", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("bytes_per_region", ctypes.c_double),
    ]


class _EmpqpEvaluatorWcetBounds(ctypes.Structure):
    """120 bytes, 8-byte aligned."""

    _fields_ = [
        ("n_regions", ctypes.c_uint64),
        ("p", ctypes.c_uint64),
        ("n", ctypes.c_uint64),
        ("m", ctypes.c_uint64),
        ("super_tree_max_depth", ctypes.c_uint64),
        ("bvh_max_depth", ctypes.c_uint64),
        ("bvh_leaf_size", ctypes.c_uint64),
        ("ohdd_max_depth", ctypes.c_uint64),
        ("ohdd_max_leaf_size", ctypes.c_uint64),
        ("ohdd_worst_case_dot_flops", ctypes.c_uint64),
        ("max_active_set_size", ctypes.c_uint64),
        ("hot_regions", ctypes.c_uint64),
        ("l3_hot_regions", ctypes.c_uint64),
        ("cold_regions", ctypes.c_uint64),
        ("index_mode", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class _EmpqpCertTreeConfig(ctypes.Structure):
    """48 bytes, 8-byte aligned."""

    _fields_ = [
        ("max_leaves", ctypes.c_uint64),
        ("max_memory_bytes", ctypes.c_uint64),
        ("max_cert_states_per_leaf", ctypes.c_uint64),
        ("target_max_iters", ctypes.c_uint32),
        ("max_depth", ctypes.c_uint32),
        ("allow_oblique_splits", ctypes.c_uint32),
        ("n_threads", ctypes.c_uint32),
        ("reserved_flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _EmpqpCertTreeReport(ctypes.Structure):
    """72 bytes, 8-byte aligned."""

    _fields_ = [
        ("certified_leaves", ctypes.c_uint64),
        ("total_leaves", ctypes.c_uint64),
        ("unique_factors", ctypes.c_uint64),
        ("certified_max_flops", ctypes.c_uint64),
        ("tree_traversal_flops", ctypes.c_uint64),
        ("memory_bytes", ctypes.c_uint64),
        ("build_secs", ctypes.c_double),
        ("max_depth", ctypes.c_uint32),
        ("certified_max_iters", ctypes.c_uint32),
        ("certified_max_k", ctypes.c_uint32),
        ("all_certified", ctypes.c_int32),
    ]


class _EmpqpCertQueryStats(ctypes.Structure):
    """48 bytes, 8-byte aligned."""

    _fields_ = [
        ("actual_flops", ctypes.c_uint64),
        ("kkt_res", ctypes.c_double),
        ("iters", ctypes.c_uint32),
        ("adds", ctypes.c_uint32),
        ("drops", ctypes.c_uint32),
        ("exchanges", ctypes.c_uint32),
        ("leaf_id", ctypes.c_uint32),
        ("used_fallback", ctypes.c_int32),
        ("certified_leaf", ctypes.c_int32),
        ("ok", ctypes.c_int32),
    ]


class _EmpqpCertBatchSummary(ctypes.Structure):
    """64 bytes, 8-byte aligned."""

    _fields_ = [
        ("n_queries", ctypes.c_uint64),
        ("n_ok", ctypes.c_uint64),
        ("n_fallbacks", ctypes.c_uint64),
        ("n_certified_leaf_hits", ctypes.c_uint64),
        ("max_actual_flops", ctypes.c_uint64),
        ("budget_violations", ctypes.c_uint64),
        ("max_kkt_res", ctypes.c_double),
        ("max_iters", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _EmpqpHybridMemoryReport(ctypes.Structure):
    """40 bytes, 8-byte aligned."""

    _fields_ = [
        ("top_k_regions", ctypes.c_uint64),
        ("explicit_solution_bytes", ctypes.c_uint64),
        ("bsp_index_bytes", ctypes.c_uint64),
        ("nn_hint_bytes", ctypes.c_uint64),
        ("total_table_bytes", ctypes.c_uint64),
    ]


class _EmpqpCodegenOptionsEx(ctypes.Structure):
    """88 bytes, 8-byte aligned."""

    _fields_ = [
        ("tol_override", ctypes.c_double),
        ("ohdd_eps_frag", ctypes.c_double),
        ("law_dedup_tol", ctypes.c_double),
        ("index_mode", ctypes.c_uint32),
        ("scalar_type", ctypes.c_uint32),
        ("storage_scalar", ctypes.c_uint32),
        ("boundary_policy", ctypes.c_uint32),
        ("emit_static_asserts", ctypes.c_uint32),
        ("single_header", ctypes.c_uint32),
        ("clip_prune_saturated", ctypes.c_uint32),
        ("inline_node_limit", ctypes.c_int32),
        ("fast_bst_max_nodes", ctypes.c_uint32),
        ("max_bvh_leaf_size", ctypes.c_uint32),
        ("ohdd_max_leaf", ctypes.c_uint32),
        ("ohdd_max_depth", ctypes.c_uint32),
        ("ohdd_max_nodes", ctypes.c_uint32),
        ("ohdd_enable_dag", ctypes.c_uint32),
        ("ohdd_max_dual", ctypes.c_uint32),
        ("reserved_flags", ctypes.c_uint32),
    ]


class _EmpqpCodegenWcetEx(ctypes.Structure):
    """160 bytes, 8-byte aligned."""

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
        ("fast_bst_n_unique_laws", ctypes.c_uint64),
        ("fast_bst_pruned_saturated", ctypes.c_uint64),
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
        ("fast_bst_is_inlined", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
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
    status_reason: str = ""
    n_thin_traversed: int = 0
    n_eft_ir_calls: int = 0
    n_ambiguous_radius_kept: int = 0
    n_ambiguous_radius_thin: int = 0
    lipschitz_spectral_norm: float = 0.0
    lipschitz_frobenius_norm: float = 0.0
    lipschitz_l1_norm: float = 0.0
    lipschitz_linf_norm: float = 0.0
    lipschitz_worst_region: Optional[int] = None
    lipschitz_worst_center: Optional[Any] = None
    lipschitz_worst_active_set: Optional[Any] = None
    sink_bytes: int = 0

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

    @classmethod
    def _from_c_ex(
        cls,
        st: _EmpqpSolveStatsEx,
        *,
        worst_center: Optional[Any] = None,
        worst_active: Optional[Any] = None,
    ) -> "SolveStats":
        vp: Optional[bool] = None if st.verify_passed < 0 else bool(st.verify_passed)
        raw_reason = bytes(st.status_reason).split(b"\x00", 1)[0]
        reason_str = raw_reason.decode("utf-8", errors="replace") if raw_reason else ""
        worst_reg_u64 = int(st.lipschitz_worst_region_idx)
        worst_reg: Optional[int] = None if worst_reg_u64 == _U64_MAX else worst_reg_u64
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
            status_reason=reason_str,
            n_thin_traversed=int(st.n_thin_traversed),
            n_eft_ir_calls=int(st.n_eft_ir_calls),
            n_ambiguous_radius_kept=int(st.n_ambiguous_radius_kept),
            n_ambiguous_radius_thin=int(st.n_ambiguous_radius_thin),
            lipschitz_spectral_norm=float(st.lipschitz_max_spectral_norm),
            lipschitz_frobenius_norm=float(st.lipschitz_max_frobenius_norm),
            lipschitz_l1_norm=float(st.lipschitz_max_l1_norm),
            lipschitz_linf_norm=float(st.lipschitz_max_linf_norm),
            lipschitz_worst_region=worst_reg,
            lipschitz_worst_center=worst_center,
            lipschitz_worst_active_set=worst_active,
            sink_bytes=int(st.sink_bytes),
        )


@dataclass(frozen=True)
class RegionView:
    """Owned snapshot of one critical region delivered to ``Problem.solve(on_region=...)``.

    All arrays are independent copies safe to retain after the callback returns.
    """

    region_idx: int
    active_set: Any  # np.ndarray[(n_active,), uint32] or list[int]
    a_orig: Any  # np.ndarray[(n_facets, p), float64] or list[list[float]]
    b_orig: Any  # np.ndarray[(n_facets,), float64] or list[float]
    cheb_center_orig: Any  # np.ndarray[(p,), float64] or list[float]
    cheb_radius_norm: float
    f_z: Any  # Optional[np.ndarray[(n, p), float64]] or Optional[list[list[float]]]
    g_z: Any  # Optional[np.ndarray[(n,), float64]] or Optional[list[float]]
    flags: RegionFlags


@dataclass(frozen=True)
class SolutionGeometry:
    """Bulk-copied CSR geometry and domain normalization of an explicit :class:`Solution`."""

    n: int
    m: int
    p: int
    ny: int
    n_regions: int
    n_halfspaces: int
    aux_flags: int
    min_norm_radius: float
    theta_center: Any  # (p,) float64
    theta_scale: Any  # (p,) float64
    lb_th: Any  # (p,) float64
    ub_th: Any  # (p,) float64
    offsets: Any  # (n_regions + 1,) uint64
    a_reg: Any  # (n_halfspaces, p) float64
    b_reg: Any  # (n_halfspaces,) float64
    cheb_centers: Any  # (n_regions, p) float64
    cheb_radii_norm: Any  # (n_regions,) float64
    region_flags: Any  # (n_regions,) uint32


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
    fail_reasons: Tuple[str, ...] = ()

    @classmethod
    def _from_c(
        cls, rep: _EmpqpVerifyReport, fail_reasons: Tuple[str, ...] = ()
    ) -> "VerifyReport":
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
            fail_reasons=fail_reasons,
        )


@dataclass(frozen=True)
class FairAuditReport:
    """Cross-solver Tier-A witness audit and optional Tier-B distinct-law audit report."""

    n_emp_ge_1e7: int
    n_emp_gt_1e6: int
    n_certified_witnesses: int
    n_evaluated: int
    n_unresolved: int
    n_ext: int
    missed_uncovered: int
    missed_infeasible: int
    missed_suboptimal: int
    missed_total: int
    missed_upper_bound: int
    n_distinct_laws_gt_1e6: int
    runtime_secs: float
    strict_status: AuditStatus
    relaxed_status: AuditStatus
    has_tier_b: bool
    is_strictly_convex: bool

    @classmethod
    def _from_c(cls, rep: _EmpqpFairAuditReport) -> "FairAuditReport":
        return cls(
            n_emp_ge_1e7=int(rep.n_emp_ge_1e7),
            n_emp_gt_1e6=int(rep.n_emp_gt_1e6),
            n_certified_witnesses=int(rep.n_certified_witnesses),
            n_evaluated=int(rep.n_evaluated),
            n_unresolved=int(rep.n_unresolved),
            n_ext=int(rep.n_ext),
            missed_uncovered=int(rep.missed_uncovered),
            missed_infeasible=int(rep.missed_infeasible),
            missed_suboptimal=int(rep.missed_suboptimal),
            missed_total=int(rep.missed_total),
            missed_upper_bound=int(rep.missed_upper_bound),
            n_distinct_laws_gt_1e6=int(rep.n_distinct_laws_gt_1e6),
            runtime_secs=float(rep.runtime_secs),
            strict_status=AuditStatus(int(rep.strict_status)),
            relaxed_status=AuditStatus(int(rep.relaxed_status)),
            has_tier_b=bool(rep.has_tier_b),
            is_strictly_convex=bool(rep.is_strictly_convex),
        )


@dataclass(frozen=True)
class EvaluatorMemoryReport:
    """Exact runtime memory breakdown of an :class:`Evaluator` search index."""

    super_tree_bytes: int
    hot_hrep_bytes: int
    hot_law_bytes: int
    cold_hrep_i8_bytes: int
    exact_cold_hrep_bytes: int
    full_hrep_bytes: int
    rank1_forest_bytes: int
    bvh_bytes: int
    ohdd_bytes: int
    active_sets_bytes: int
    qp_core_bytes: int
    exact_hrep_fallback_bytes: int
    total_bytes: int
    bytes_per_region: float

    @classmethod
    def _from_c(cls, r: _EmpqpEvaluatorMemoryReport) -> "EvaluatorMemoryReport":
        return cls(
            super_tree_bytes=int(r.super_tree_bytes),
            hot_hrep_bytes=int(r.hot_hrep_bytes),
            hot_law_bytes=int(r.hot_law_bytes),
            cold_hrep_i8_bytes=int(r.cold_hrep_i8_bytes),
            exact_cold_hrep_bytes=int(r.exact_cold_hrep_bytes),
            full_hrep_bytes=int(r.full_hrep_bytes),
            rank1_forest_bytes=int(r.rank1_forest_bytes),
            bvh_bytes=int(r.bvh_bytes),
            ohdd_bytes=int(r.ohdd_bytes),
            active_sets_bytes=int(r.active_sets_bytes),
            qp_core_bytes=int(r.qp_core_bytes),
            exact_hrep_fallback_bytes=int(r.exact_hrep_fallback_bytes),
            total_bytes=int(r.total_bytes),
            bytes_per_region=float(r.bytes_per_region),
        )


@dataclass(frozen=True)
class EvaluatorWcetBounds:
    """Static WCET and structural bounds of an :class:`Evaluator` search index."""

    n_regions: int
    p: int
    n: int
    m: int
    super_tree_max_depth: int
    bvh_max_depth: int
    bvh_leaf_size: int
    ohdd_max_depth: int
    ohdd_max_leaf_size: int
    ohdd_worst_case_dot_flops: int
    max_active_set_size: int
    hot_regions: int
    l3_hot_regions: int
    cold_regions: int
    index_mode: IndexMode

    @classmethod
    def _from_c(cls, b: _EmpqpEvaluatorWcetBounds) -> "EvaluatorWcetBounds":
        return cls(
            n_regions=int(b.n_regions),
            p=int(b.p),
            n=int(b.n),
            m=int(b.m),
            super_tree_max_depth=int(b.super_tree_max_depth),
            bvh_max_depth=int(b.bvh_max_depth),
            bvh_leaf_size=int(b.bvh_leaf_size),
            ohdd_max_depth=int(b.ohdd_max_depth),
            ohdd_max_leaf_size=int(b.ohdd_max_leaf_size),
            ohdd_worst_case_dot_flops=int(b.ohdd_worst_case_dot_flops),
            max_active_set_size=int(b.max_active_set_size),
            hot_regions=int(b.hot_regions),
            l3_hot_regions=int(b.l3_hot_regions),
            cold_regions=int(b.cold_regions),
            index_mode=IndexMode(int(b.index_mode)),
        )


@dataclass(frozen=True)
class CertTreeReport:
    """Build and offline complexity certification report for :class:`CertifiedActiveSetTree`."""

    certified_leaves: int
    total_leaves: int
    unique_factors: int
    certified_max_flops: int
    tree_traversal_flops: int
    memory_bytes: int
    build_secs: float
    max_depth: int
    certified_max_iters: int
    certified_max_k: int
    all_certified: bool

    @classmethod
    def _from_c(cls, r: _EmpqpCertTreeReport) -> "CertTreeReport":
        return cls(
            certified_leaves=int(r.certified_leaves),
            total_leaves=int(r.total_leaves),
            unique_factors=int(r.unique_factors),
            certified_max_flops=int(r.certified_max_flops),
            tree_traversal_flops=int(r.tree_traversal_flops),
            memory_bytes=int(r.memory_bytes),
            build_secs=float(r.build_secs),
            max_depth=int(r.max_depth),
            certified_max_iters=int(r.certified_max_iters),
            certified_max_k=int(r.certified_max_k),
            all_certified=bool(r.all_certified),
        )


@dataclass(frozen=True)
class CertSingleResult:
    """Single-query result from :meth:`CertifiedActiveSetTree.eval_single`."""

    z: Any
    ok: bool
    actual_flops: int
    kkt_res: float
    iters: int
    adds: int
    drops: int
    exchanges: int
    leaf_id: int
    used_fallback: bool
    certified_leaf: bool


@dataclass(frozen=True)
class CertBatchResult:
    """Batch-query result from :meth:`CertifiedActiveSetTree.eval_batch`."""

    z: Any
    n_queries: int
    n_ok: int
    n_fallbacks: int
    n_certified_leaf_hits: int
    max_actual_flops: int
    budget_violations: int
    max_kkt_res: float
    max_iters: int


@dataclass(frozen=True)
class HybridMemoryReport:
    """Transparent RAM accounting for :class:`HybridEvaluator`."""

    top_k_regions: int
    explicit_solution_bytes: int
    bsp_index_bytes: int
    nn_hint_bytes: int
    total_table_bytes: int

    @classmethod
    def _from_c(cls, r: _EmpqpHybridMemoryReport) -> "HybridMemoryReport":
        return cls(
            top_k_regions=int(r.top_k_regions),
            explicit_solution_bytes=int(r.explicit_solution_bytes),
            bsp_index_bytes=int(r.bsp_index_bytes),
            nn_hint_bytes=int(r.nn_hint_bytes),
            total_table_bytes=int(r.total_table_bytes),
        )


@dataclass(frozen=True)
class HybridSingleResult:
    """Single-query result from :meth:`HybridEvaluator.eval_single`."""

    z: Any
    path: HybridPath
    status: EvalStatus
    region_id: int
    iterations: int
    objective: float
    kkt_residual: float


@dataclass(frozen=True)
class HybridBatchResult:
    """Batch or trajectory evaluation result from :class:`HybridEvaluator`."""

    z: Any  # (K, n) float64
    paths: Any  # Optional[(K,) int32]
    status: Any  # Optional[(K,) int32]
    region_ids: Any  # Optional[(K,) uint32]
    iterations: Any  # Optional[(K,) uint32]

    @property
    def n_queries(self) -> int:
        return int(len(self.z))

    def _count_path(self, target: HybridPath) -> int:
        if self.paths is None:
            return 0
        code = int(target)
        if np is not None and isinstance(self.paths, np.ndarray):
            return int(np.count_nonzero(self.paths == code))
        return sum(1 for v in self.paths if int(v) == code)

    @property
    def n_explicit_hits(self) -> int:
        return self._count_path(HybridPath.EXPLICIT_HIT)

    @property
    def n_warm_starts(self) -> int:
        return self._count_path(HybridPath.WARM_START)

    @property
    def n_cold_fallbacks(self) -> int:
        return self._count_path(HybridPath.COLD_FALLBACK)

    @property
    def explicit_hit_rate(self) -> float:
        n = self.n_queries
        return (self.n_explicit_hits / n) if n > 0 else 0.0

    @property
    def mean_iterations(self) -> float:
        if self.iterations is None or self.n_queries == 0:
            return 0.0
        if np is not None and isinstance(self.iterations, np.ndarray):
            return float(np.mean(self.iterations))
        return float(sum(self.iterations)) / len(self.iterations)

    @property
    def max_iterations(self) -> int:
        if self.iterations is None or self.n_queries == 0:
            return 0
        if np is not None and isinstance(self.iterations, np.ndarray):
            return int(np.max(self.iterations))
        return int(max(self.iterations))


@dataclass(frozen=True)
class OnlineBatchResult:
    """Single-pass parallel batch result from :meth:`OnlineSolver.solve_batch`."""

    z: Any  # (K, n) float64
    objective: Any  # Optional[(K,) float64]
    status: Any  # Optional[(K,) int32]
    kkt_residual: Any  # Optional[(K,) float64]
    iterations: Any  # Optional[(K,) uint32]
    fz_jacobian: Any  # Optional[(K, n, p) float64]
    active_mask: Any  # Optional[(K, m) bool]

    @property
    def active_sets(self) -> Optional[list[Any]]:
        """Per-query active inequality constraint indices derived from ``active_mask``."""
        if self.active_mask is None:
            return None
        if np is not None and isinstance(self.active_mask, np.ndarray):
            return [
                np.flatnonzero(row).astype(np.uint32, copy=False)
                for row in self.active_mask
            ]
        return [
            [idx for idx, flag in enumerate(row) if flag]
            for row in self.active_mask
        ]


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
    """Table-payload Flash estimate (excluding compiler `.rodata` padding & `.text`), Stack RAM, and worst-case FLOP report for emitted C99."""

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
    fast_bst_n_unique_laws: int = 0
    fast_bst_is_inlined: bool = False
    fast_bst_pruned_saturated: int = 0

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

    @classmethod
    def _from_c_ex(cls, w: _EmpqpCodegenWcetEx) -> "CodegenReport":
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
            fast_bst_n_unique_laws=int(w.fast_bst_n_unique_laws),
            fast_bst_is_inlined=bool(w.fast_bst_is_inlined),
            fast_bst_pruned_saturated=int(w.fast_bst_pruned_saturated),
        )


@dataclass(frozen=True)
class GeneratedC99:
    """Generated freestanding zero-heap ISO C99 controller (``.h`` / ``.c``) plus static WCET."""

    prefix: str
    header: str
    source: str
    wcet: CodegenReport
    single_header: bool = False
    scalar: CodegenScalar = CodegenScalar.F64
    storage_scalar: CodegenStorageScalar = CodegenStorageScalar.SAME
    boundary_policy: CodegenBoundaryPolicy = CodegenBoundaryPolicy.AUTO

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
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_UINT32_P = ctypes.POINTER(ctypes.c_uint32)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)
_C_SIZE_P = ctypes.POINTER(ctypes.c_size_t)
_C_CHAR_P = ctypes.POINTER(ctypes.c_char)
_C_VOID_PP = ctypes.POINTER(ctypes.c_void_p)
_F64_DTYPE = np.dtype(np.float64) if np is not None else None
_EVAL_STATUS_BY_CODE = tuple(EvalStatus)
_ONLINE_STATUS_BY_CODE = tuple(OnlineStatus)
_HYBRID_PATH_BY_CODE = tuple(HybridPath)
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

    # ---- ABI v1.1 Extended Entry Points ----

    lib.empqp_solve_config_ex_default.argtypes = []
    lib.empqp_solve_config_ex_default.restype = _EmpqpSolveConfigEx

    lib.empqp_problem_save_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.empqp_problem_save_file.restype = ctypes.c_int32

    lib.empqp_solve_offline_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpSolveConfigEx),
        _C_SIZE_P,
        ctypes.c_size_t,
        ctypes.POINTER(_EmpqpSolveStatsEx),
        _C_VOID_PP,
        _C_DOUBLE_P,
        _C_UINT32_P,
        _C_SIZE_P,
    ]
    lib.empqp_solve_offline_ex.restype = ctypes.c_int32

    lib.empqp_solve_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpSolveConfigEx),
        _EMPQP_REGION_CALLBACK,
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpSolveStatsEx),
    ]
    lib.empqp_solve_stream.restype = ctypes.c_int32

    lib.empqp_solution_domain_normalization.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_domain_normalization.restype = ctypes.c_int32

    lib.empqp_solution_get_region_halfspaces_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_SIZE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_get_region_halfspaces_f64.restype = ctypes.c_int32

    lib.empqp_solution_get_region_cheb_ball_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_solution_get_region_cheb_ball_f64.restype = ctypes.c_int32

    lib.empqp_solution_get_region_active_set.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_SIZE_P,
        _C_UINT32_P,
    ]
    lib.empqp_solution_get_region_active_set.restype = ctypes.c_int32

    lib.empqp_solution_get_region_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        _C_UINT32_P,
    ]
    lib.empqp_solution_get_region_flags.restype = ctypes.c_int32

    lib.empqp_solution_copy_all_geometry_f64.argtypes = [
        ctypes.c_void_p,
        _C_UINT64_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_UINT32_P,
    ]
    lib.empqp_solution_copy_all_geometry_f64.restype = ctypes.c_int32

    lib.empqp_verify_solution_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.POINTER(_EmpqpVerifyReport),
        _C_CHAR_P,
        ctypes.c_size_t,
        _C_SIZE_P,
    ]
    lib.empqp_verify_solution_ex.restype = ctypes.c_int32

    lib.empqp_fair_audit.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_EmpqpFairAuditReport),
    ]
    lib.empqp_fair_audit.restype = ctypes.c_int32

    lib.empqp_evaluator_new_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_uint32,
        _C_VOID_PP,
    ]
    lib.empqp_evaluator_new_ex.restype = ctypes.c_int32

    lib.empqp_evaluator_memory_report.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpEvaluatorMemoryReport),
    ]
    lib.empqp_evaluator_memory_report.restype = ctypes.c_int32

    lib.empqp_evaluator_wcet_bounds.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpEvaluatorWcetBounds),
    ]
    lib.empqp_evaluator_wcet_bounds.restype = ctypes.c_int32

    lib.empqp_online_solver_solve_batch_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_uint32,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_INT32_P,
        _C_DOUBLE_P,
        _C_UINT32_P,
        _C_DOUBLE_P,
        _C_UINT8_P,
    ]
    lib.empqp_online_solver_solve_batch_f64.restype = ctypes.c_int32

    lib.empqp_cert_tree_config_default.argtypes = []
    lib.empqp_cert_tree_config_default.restype = _EmpqpCertTreeConfig

    lib.empqp_cert_tree_new.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpCertTreeConfig),
        _C_VOID_PP,
    ]
    lib.empqp_cert_tree_new.restype = ctypes.c_int32

    lib.empqp_cert_tree_dims.argtypes = [
        ctypes.c_void_p,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
    ]
    lib.empqp_cert_tree_dims.restype = ctypes.c_int32

    lib.empqp_cert_tree_report.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpCertTreeReport),
    ]
    lib.empqp_cert_tree_report.restype = ctypes.c_int32

    lib.empqp_cert_tree_eval_single_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_INT32_P,
        ctypes.POINTER(_EmpqpCertQueryStats),
    ]
    lib.empqp_cert_tree_eval_single_f64.restype = ctypes.c_int32

    lib.empqp_cert_tree_eval_batch_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_uint32,
        _C_DOUBLE_P,
        ctypes.POINTER(_EmpqpCertBatchSummary),
    ]
    lib.empqp_cert_tree_eval_batch_f64.restype = ctypes.c_int32

    lib.empqp_cert_tree_free.argtypes = [ctypes.c_void_p]
    lib.empqp_cert_tree_free.restype = None

    lib.empqp_hybrid_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        _C_VOID_PP,
    ]
    lib.empqp_hybrid_new.restype = ctypes.c_int32

    lib.empqp_hybrid_dims.argtypes = [
        ctypes.c_void_p,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
        _C_SIZE_P,
    ]
    lib.empqp_hybrid_dims.restype = ctypes.c_int32

    lib.empqp_hybrid_memory_report.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpHybridMemoryReport),
    ]
    lib.empqp_hybrid_memory_report.restype = ctypes.c_int32

    lib.empqp_hybrid_eval_single_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_INT32_P,
        _C_INT32_P,
        _C_UINT32_P,
        _C_UINT32_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.empqp_hybrid_eval_single_f64.restype = ctypes.c_int32

    lib.empqp_hybrid_eval_batch_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_uint32,
        _C_DOUBLE_P,
        _C_INT32_P,
        _C_INT32_P,
        _C_UINT32_P,
        _C_UINT32_P,
    ]
    lib.empqp_hybrid_eval_batch_f64.restype = ctypes.c_int32

    lib.empqp_hybrid_eval_trajectory_f64.argtypes = [
        ctypes.c_void_p,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_INT32_P,
        _C_INT32_P,
        _C_UINT32_P,
        _C_UINT32_P,
    ]
    lib.empqp_hybrid_eval_trajectory_f64.restype = ctypes.c_int32

    lib.empqp_hybrid_free.argtypes = [ctypes.c_void_p]
    lib.empqp_hybrid_free.restype = None

    lib.empqp_codegen_options_ex_default.argtypes = []
    lib.empqp_codegen_options_ex_default.restype = _EmpqpCodegenOptionsEx

    lib.empqp_solution_codegen_c99_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_EmpqpCodegenOptionsEx),
        _C_SIZE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_VOID_PP,
    ]
    lib.empqp_solution_codegen_c99_ex.restype = ctypes.c_int32

    lib.empqp_codegen_output_wcet_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EmpqpCodegenWcetEx),
    ]
    lib.empqp_codegen_output_wcet_ex.restype = ctypes.c_int32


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

        lib.empqp_abi_version.argtypes = []
        lib.empqp_abi_version.restype = ctypes.c_uint32
        ver = int(lib.empqp_abi_version())
        ver_major = ver >> 16
        ver_minor = ver & 0xFFFF
        req_major = ABI_VERSION_1_1 >> 16
        req_minor = ABI_VERSION_1_1 & 0xFFFF
        if ver_major != req_major or ver_minor < req_minor:
            raise RuntimeError(
                f"Incompatible libempqp_ffi ABI version 0x{ver:08x} "
                f"(v{ver_major}.{ver_minor}); empqp requires ABI >= 0x{ABI_VERSION_1_1:08x} "
                f"(v{req_major}.{req_minor}). Rebuild with `cargo build --release -p empqp-ffi` "
                "or upgrade your empqp wheel."
            )
        _configure_signatures(lib)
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
_VERIFY_REASONS_INIT_CAP = 65536


def _check_u32(val: Any, name: str) -> int:
    if isinstance(val, (bool, Enum)):
        raise TypeError(f"`{name}` must be an integer, got {type(val).__name__}")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise TypeError(f"`{name}` must be an integer, got {type(val).__name__}") from exc
    if iv < 0 or iv > _U32_MAX:
        raise ValueError(f"`{name}` must be in [0, {_U32_MAX}], got {iv}")
    return iv


def _check_u64(val: Any, name: str) -> int:
    if isinstance(val, (bool, Enum)):
        raise TypeError(f"`{name}` must be an integer, got {type(val).__name__}")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise TypeError(f"`{name}` must be an integer, got {type(val).__name__}") from exc
    if iv < 0 or iv > _U64_MAX:
        raise ValueError(f"`{name}` must be in [0, {_U64_MAX}], got {iv}")
    return iv


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"`{name}` must be a bool, got {type(val).__name__}")
    return val


def _check_enum_i32(val: Any, enum_cls: type[IntEnum], name: str) -> int:
    if isinstance(val, Enum) and not isinstance(val, enum_cls):
        raise TypeError(
            f"`{name}` expected {enum_cls.__name__} or int, got {type(val).__name__}.{val.name}"
        )
    if isinstance(val, bool):
        raise TypeError(
            f"`{name}` must be {enum_cls.__name__} or int, got {type(val).__name__}"
        )
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise TypeError(
            f"`{name}` must be {enum_cls.__name__} or int, got {type(val).__name__}"
        ) from exc
    try:
        return int(enum_cls(iv))
    except ValueError as exc:
        valid = [int(m) for m in enum_cls]
        raise ValueError(f"`{name}` must be one of {valid}, got {iv}") from exc


def _check_problem(obj: Any, name: str = "problem") -> "Problem":
    if not isinstance(obj, Problem):
        raise TypeError(
            f"`{name}` must be an empqp.Problem instance, got {type(obj).__name__}"
        )
    return obj


def _check_solution(obj: Any, name: str = "solution") -> "Solution":
    if not isinstance(obj, Solution):
        raise TypeError(
            f"`{name}` must be an empqp.Solution instance, got {type(obj).__name__}"
        )
    return obj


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
        while isinstance(cur, (list, tuple, array.array)):
            shape.append(len(cur))
            if isinstance(cur, array.array) or len(cur) == 0:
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
        if not isinstance(obj, (list, tuple, array.array)):
            raise TypeError(
                f"`{name}` must be a list, tuple, or array.array without NumPy, "
                f"got {type(obj).__name__}"
            )
        seq = list(obj)
        if len(seq) != expected_shape[0]:
            raise ValueError(f"`{name}` expected length {expected_shape[0]}, got {len(seq)}")
        flat = [_to_real_float(x, name) for x in seq]
    elif len(expected_shape) == 2:
        if not isinstance(obj, (list, tuple)):
            raise TypeError(
                f"`{name}` must be a 2D list or tuple without NumPy, "
                f"got {type(obj).__name__}"
            )
        rows = list(obj)
        if len(rows) != expected_shape[0]:
            raise ValueError(
                f"`{name}` expected {expected_shape[0]} rows, got {len(rows)}"
            )
        for r in rows:
            if not isinstance(r, (list, tuple, array.array)):
                raise TypeError(
                    f"`{name}` expected 2D sequence, got row of type {type(r).__name__}"
                )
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
    raw = p.encode("utf-8") if isinstance(p, str) else bytes(p)
    if b"\x00" in raw:
        raise ValueError("path must not contain embedded NUL bytes")
    return raw


def _parse_index_mode(index_mode: Union[str, IndexMode, int]) -> int:
    if isinstance(index_mode, str):
        norm = index_mode.strip().lower().replace("_", "-")
        mapping = {
            "pareto-slim": int(IndexMode.PARETO_SLIM),
            "pareto": int(IndexMode.PARETO_SLIM),
            "max-speed": int(IndexMode.MAX_SPEED),
            "speed": int(IndexMode.MAX_SPEED),
            "tondel-ohdd": int(IndexMode.TONDEL_OHDD),
            "tondel": int(IndexMode.TONDEL_OHDD),
            "ohdd": int(IndexMode.TONDEL_OHDD),
            "ultra-slim": int(IndexMode.ULTRA_SLIM),
            "ultra": int(IndexMode.ULTRA_SLIM),
        }
        if norm in mapping:
            return mapping[norm]
        raise ValueError(
            "`index_mode` must be one of 'pareto-slim', 'max-speed', 'tondel', 'ultra-slim' "
            f"(or IndexMode), got {index_mode!r}"
        )
    return _check_enum_i32(index_mode, IndexMode, "index_mode")


def _parse_topk_ranking(ranking: Union[str, TopKRanking, int]) -> int:
    if isinstance(ranking, str):
        norm = ranking.strip().lower().replace("_", "-")
        mapping = {
            "cross-exact": int(TopKRanking.CROSS_EXACT),
            "cross": int(TopKRanking.CROSS_EXACT),
            "cross-zero-lp": int(TopKRanking.CROSS_ZERO_LP),
            "cross-0lp": int(TopKRanking.CROSS_ZERO_LP),
            "zero-lp": int(TopKRanking.CROSS_ZERO_LP),
            "exact-cheb": int(TopKRanking.EXACT_CHEB),
            "cheb-exact": int(TopKRanking.EXACT_CHEB),
            "cheb": int(TopKRanking.EXACT_CHEB),
            "stored-radius": int(TopKRanking.STORED_RADIUS),
            "stored": int(TopKRanking.STORED_RADIUS),
            "radius": int(TopKRanking.STORED_RADIUS),
        }
        if norm in mapping:
            return mapping[norm]
        raise ValueError(
            "`ranking` must be one of 'cross-exact', 'cross-zero-lp' ('cross-0lp'), "
            "'exact-cheb' ('cheb-exact'), 'stored-radius' ('stored') "
            f"(or TopKRanking), got {ranking!r}"
        )
    return _check_enum_i32(ranking, TopKRanking, "ranking")


def _parse_codegen_index(index: Union[str, CodegenIndexMode, int]) -> int:
    if isinstance(index, str):
        norm = index.strip().lower().replace("_", "-")
        if norm in ("fast-bst", "fastbst", "fast"):
            return int(CodegenIndexMode.FAST_BST)
        if norm in ("tondel", "tondel-ohdd", "ohdd"):
            return int(CodegenIndexMode.TONDEL_OHDD)
        if norm == "bvh":
            return int(CodegenIndexMode.BVH)
        raise ValueError(
            f"`index` must be 'fast_bst', 'tondel', or 'bvh' (or CodegenIndexMode), got {index!r}"
        )
    return _check_enum_i32(index, CodegenIndexMode, "index")


def _parse_codegen_boundary(boundary: Union[str, CodegenBoundaryPolicy, int]) -> int:
    if isinstance(boundary, str):
        norm = boundary.strip().lower().replace("_", "-")
        mapping = {
            "auto": int(CodegenBoundaryPolicy.AUTO),
            "strict": int(CodegenBoundaryPolicy.STRICT),
            "extrapolate": int(CodegenBoundaryPolicy.EXTRAPOLATE),
            "clamp": int(CodegenBoundaryPolicy.CLAMP_DOMAIN),
            "clamp-domain": int(CodegenBoundaryPolicy.CLAMP_DOMAIN),
        }
        if norm in mapping:
            return mapping[norm]
        raise ValueError(
            "`boundary` must be 'auto', 'strict', 'extrapolate', or 'clamp_domain' "
            f"(or CodegenBoundaryPolicy), got {boundary!r}"
        )
    return _check_enum_i32(boundary, CodegenBoundaryPolicy, "boundary")


def _parse_codegen_storage_scalar(
    storage_scalar: Optional[Union[str, CodegenScalar, CodegenStorageScalar, int]],
) -> int:
    if storage_scalar is None:
        return int(CodegenStorageScalar.SAME)
    if isinstance(storage_scalar, str):
        norm = storage_scalar.strip().lower()
        if norm == "same":
            return int(CodegenStorageScalar.SAME)
        if norm in ("f64", "double", "float64"):
            return int(CodegenStorageScalar.F64)
        if norm in ("f32", "float", "float32"):
            return int(CodegenStorageScalar.F32)
        raise ValueError(
            "`storage_scalar` must be None, 'same', 'f64', or 'f32' "
            f"(or CodegenStorageScalar / CodegenScalar), got {storage_scalar!r}"
        )
    if isinstance(storage_scalar, CodegenScalar):
        return (
            int(CodegenStorageScalar.F64)
            if storage_scalar == CodegenScalar.F64
            else int(CodegenStorageScalar.F32)
        )
    return _check_enum_i32(storage_scalar, CodegenStorageScalar, "storage_scalar")


def _coerce_size_t_sequence(
    seq: Optional[Sequence[int]], name: str
) -> Tuple[Any, Any, int]:
    """Validate a non-empty sequence of non-negative ints into a ``c_size_t`` array."""
    if seq is None:
        return None, _C_SIZE_P(), 0
    items = list(seq)
    if len(items) == 0:
        raise ValueError(f"`{name}` must be non-empty or None")
    checked: list[int] = []
    for idx_val in items:
        if isinstance(idx_val, bool):
            raise ValueError(f"`{name}` entries must be non-negative ints, got {idx_val!r}")
        try:
            iv = operator.index(idx_val)
        except TypeError as exc:
            raise ValueError(
                f"`{name}` entries must be non-negative ints, got {idx_val!r}"
            ) from exc
        if iv < 0 or iv > _C_SIZE_T_MAX:
            raise ValueError(
                f"`{name}` entry {iv} out of c_size_t range [0, {_C_SIZE_T_MAX}]"
            )
        checked.append(iv)
    buf = (ctypes.c_size_t * len(checked))(*checked)
    return buf, buf, len(checked)


def _coerce_batch_thetas(
    thetas: Any, expected_p: int, name: str = "thetas"
) -> Tuple[int, Optional[Any], int]:
    """Validate 2D batch ``thetas`` of shape ``(n_batch, expected_p)`` -> ``(n_batch, buf, addr)``."""
    if isinstance(thetas, (list, tuple)) and len(thetas) == 0:
        return 0, None, 0
    th_coerced = _coerce_opt_array(thetas, name)
    sh = _infer_shape(th_coerced)
    if len(sh) != 2 or sh[1] != expected_p:
        raise ValueError(f"`{name}` must have shape (n_batch, {expected_p}), got {sh}")
    n_batch = sh[0]
    th_buf, th_addr = _as_f64_buf_addr(th_coerced, (n_batch, expected_p), name)
    return n_batch, th_buf, th_addr


def _check_size_t_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, Enum)):
        raise TypeError(f"`{name}` must be a non-negative integer, got {type(val).__name__}")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise TypeError(f"`{name}` must be a non-negative integer, got {type(val).__name__}") from exc
    if iv < 0 or iv > _C_SIZE_T_MAX:
        raise ValueError(f"`{name}` must be in [0, {_C_SIZE_T_MAX}], got {iv}")
    return iv


# =========================================================================
# RAII Opaque Handle Base
# =========================================================================


_TLS_BORROWS = threading.local()


def _tls_borrow_map() -> dict[int, int]:
    m = getattr(_TLS_BORROWS, "counts", None)
    if m is None:
        m = {}
        _TLS_BORROWS.counts = m
    return m


class _BorrowGuard:
    """Zero-generator context manager for thread-safe shared opaque handle borrowing."""

    __slots__ = ("_handle",)

    def __init__(self, handle: "_HandleBase") -> None:
        self._handle = handle

    def __enter__(self) -> ctypes.c_void_p:
        return self._handle._acquire_c_ptr()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._handle._release_ptr()


class _MutBorrowGuard:
    """Zero-generator context manager for exclusive mutable opaque handle borrowing."""

    __slots__ = ("_handle",)

    def __init__(self, handle: "_HandleBase") -> None:
        self._handle = handle

    def __enter__(self) -> ctypes.c_void_p:
        return self._handle._acquire_mut_c_ptr()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._handle._release_mut_ptr()


class _HandleBase:
    _c_void_p = ctypes.c_void_p
    _tls_borrows = _TLS_BORROWS
    _ptr: Optional[int]
    _c_ptr: Optional[ctypes.c_void_p]
    _lib: ctypes.CDLL
    _free_fn: Any

    def __init__(self, ptr: int, lib: ctypes.CDLL, free_fn: Any) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_ops = 0
        self._writers_waiting = 0
        self._writer_active = False
        self._writer_tid: Optional[int] = None
        self._closing = False
        self._ptr = int(ptr)
        self._c_ptr = self._c_void_p(self._ptr)
        self._lib = lib
        self._free_fn = free_fn

    @property
    def closed(self) -> bool:
        return getattr(self, "_closing", False) or not getattr(self, "_ptr", None)

    def _acquire_ptr_int(self) -> int:
        cond = getattr(self, "_cond", None)
        if cond is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        bm = _tls_borrow_map()
        key = id(self)
        reentrant = bm.get(key, 0) > 0
        with cond:
            if self._writer_active and self._writer_tid == threading.get_ident():
                raise RuntimeError(
                    f"cannot access {type(self).__name__} handle while an exclusive mutation "
                    "on the current thread is active"
                )
            while (
                self._writer_active or (self._writers_waiting > 0 and not reentrant)
            ) and not self._closing:
                cond.wait()
            ptr = self._ptr
            if self._closing or not ptr:
                raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
            self._active_ops += 1
        bm[key] = bm.get(key, 0) + 1
        return ptr

    def _acquire_c_ptr(self) -> ctypes.c_void_p:
        cond = getattr(self, "_cond", None)
        if cond is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        bm = _tls_borrow_map()
        key = id(self)
        reentrant = bm.get(key, 0) > 0
        with cond:
            if self._writer_active and self._writer_tid == threading.get_ident():
                raise RuntimeError(
                    f"cannot access {type(self).__name__} handle while an exclusive mutation "
                    "on the current thread is active"
                )
            while (
                self._writer_active or (self._writers_waiting > 0 and not reentrant)
            ) and not self._closing:
                cond.wait()
            c_ptr = self._c_ptr
            if self._closing or not self._ptr or c_ptr is None:
                raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
            self._active_ops += 1
        bm[key] = bm.get(key, 0) + 1
        return c_ptr

    def _release_ptr(self) -> None:
        bm = getattr(self._tls_borrows, "counts", None)
        if bm is not None:
            key = id(self)
            cnt = bm.get(key, 0)
            if cnt <= 1:
                bm.pop(key, None)
            else:
                bm[key] = cnt - 1
        with self._cond:
            self._active_ops -= 1
            if self._active_ops == 0 and (self._closing or self._writers_waiting > 0):
                self._cond.notify_all()

    def _acquire_mut_c_ptr(self) -> ctypes.c_void_p:
        bm = _tls_borrow_map()
        key = id(self)
        if bm.get(key, 0) > 0:
            raise RuntimeError(
                f"cannot mutate {type(self).__name__} handle while an active operation/callback "
                "on the current thread is using it"
            )
        cond = getattr(self, "_cond", None)
        if cond is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        with cond:
            self._writers_waiting += 1
            try:
                while (self._active_ops > 0 or self._writer_active) and not self._closing:
                    cond.wait()
                c_ptr = self._c_ptr
                if self._closing or not self._ptr or c_ptr is None:
                    raise EmpqpError(
                        ErrorCode.NULL, f"{type(self).__name__} handle has been closed"
                    )
                self._writer_active = True
                self._writer_tid = threading.get_ident()
            finally:
                self._writers_waiting -= 1
                if self._writers_waiting == 0 and not self._writer_active:
                    cond.notify_all()
        bm[key] = bm.get(key, 0) + 1
        return c_ptr

    def _release_mut_ptr(self) -> None:
        bm = getattr(self._tls_borrows, "counts", None)
        if bm is not None:
            key = id(self)
            cnt = bm.get(key, 0)
            if cnt <= 1:
                bm.pop(key, None)
            else:
                bm[key] = cnt - 1
        with self._cond:
            self._writer_active = False
            self._writer_tid = None
            self._cond.notify_all()

    def _borrow_ptr(self) -> _BorrowGuard:
        return _BorrowGuard(self)

    def _borrow_mut_ptr(self) -> _MutBorrowGuard:
        return _MutBorrowGuard(self)

    def close(self) -> None:
        bm = getattr(self._tls_borrows, "counts", None)
        if bm is not None and bm.get(id(self), 0) > 0:
            raise RuntimeError(
                f"cannot close {type(self).__name__} handle while an active operation/callback "
                "on the current thread is using it"
            )
        d = self.__dict__
        cond = d.get("_cond")
        if cond is None:
            ptr = d.get("_ptr")
            if ptr:
                self._ptr = None
                self._c_ptr = None
                free_fn = d.get("_free_fn")
                if free_fn is not None:
                    free_fn(self._c_void_p(ptr))
            return
        with cond:
            self._closing = True
            cond.notify_all()
            while self._active_ops > 0 or self._writer_active:
                cond.wait()
            ptr = d.get("_ptr")
            if not ptr:
                return
            self._ptr = None
            self._c_ptr = None
            free_fn = d.get("_free_fn")
        if free_fn is not None:
            free_fn(self._c_void_p(ptr))

    def __enter__(self) -> Any:
        lock = self.__dict__.get("_lock")
        if lock is None:
            raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        with lock:
            ptr = self.__dict__.get("_ptr")
            if self._closing or not ptr:
                raise EmpqpError(ErrorCode.NULL, f"{type(self).__name__} handle has been closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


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

        if lb_th is None:
            raise ValueError("`lb_th` is required and cannot be None")
        if ub_th is None:
            raise ValueError("`ub_th` is required and cannot be None")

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

        if m_ineq > 0:
            if A is None:
                raise ValueError("`A` must be provided when `b` is non-empty")
            if b is None:
                raise ValueError("`b` must be provided when `A` is non-empty")
        if m_eq > 0:
            if A_eq is None:
                raise ValueError("`A_eq` must be provided when `b_eq` is non-empty")
            if b_eq is None:
                raise ValueError("`b_eq` must be provided when `A_eq` is non-empty")
        if m_th > 0:
            if G_th is None:
                raise ValueError("`G_th` must be provided when `h_th` is non-empty")
            if h_th is None:
                raise ValueError("`h_th` must be provided when `G_th` is non-empty")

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

    def save(self, path: PathLike) -> None:
        """Save this problem to disk in ``.mpqpbin`` v1 binary format (with CRC32).

        Note: ``.mpqpbin`` v1 stores the mathematical problem only (``H, c, F, A, b, S``,
        equalities, and box/polyhedral parameter domain); optional ``output_map`` projections
        are not part of ``.mpqpbin`` v1 (re-apply :meth:`set_output_map` after load, or save
        the solved table via :meth:`Solution.save` as ``.empqpsol``).
        """
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_problem_save_file(ptr, _encode_path(path))
        _check_rc(self._lib, rc)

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
        bm = getattr(self._tls_borrows, "counts", None)
        if bm is not None and bm.get(id(self), 0) > 0:
            raise RuntimeError(
                "cannot mutate Problem handle while an active operation/callback "
                "on the current thread is using it"
            )
        if C is None:
            if d is not None:
                raise ValueError("`d` cannot be provided when `C` is None")
            with self._borrow_mut_ptr() as ptr:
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
        with self._borrow_mut_ptr() as ptr:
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
        compute_primal_laws: bool = True,
        compute_duals: bool = False,
        compute_value_fn: bool = False,
        strict_radius_cut: bool = False,
        decomp_budget: int = 0,
        lipschitz_rows: Optional[Sequence[int]] = None,
        on_region: Optional[Callable[[RegionView], Any]] = None,
        raise_on_status: bool = True,
    ) -> Tuple[Optional["Solution"], SolveStats]:
        """Solve this problem offline, returning ``(solution_or_None, stats)``.

        Supports all v1.1 sinks:
        - ``SinkMode.FULL``: materializes an owned :class:`Solution` (primal laws optional via
          ``compute_primal_laws``).
        - ``SinkMode.COUNT_ONLY``: O(1) memory region counter (returns ``None`` solution).
        - ``SinkMode.BOUNDARY``: stores region H-representations/Chebyshev balls without primal
          laws (returns a geometry-only :class:`Solution` with ``has_primal_laws == False``).
        - ``SinkMode.LIPSCHITZ``: O(1) memory exact global Lipschitz constant certification
          (``lipschitz_*`` fields populated on ``stats`` even on timeout / memory / region limit).
        - ``on_region``: streaming region callback via ``empqp_solve_stream`` (returns ``None``
          solution; returning ``False`` cleanly stops early; Python exceptions propagate).

        When the solver terminates with a non-``Solved`` status (e.g. ``Infeasible``,
        ``RegionLimitReached``, ``TimeLimitReached``, ``MemoryLimitReached``) or fails
        verification:
        - If ``raise_on_status=True`` (default), raises :class:`EmpqpError` with structured
          ``err.stats`` populated.
        - If ``raise_on_status=False``, returns ``(None, stats)``.
        """
        sink_u32 = _check_enum_i32(sink_mode, SinkMode, "sink_mode")
        verify_b = _check_bool(verify, "verify")
        primal_b = _check_bool(compute_primal_laws, "compute_primal_laws")
        duals_b = _check_bool(compute_duals, "compute_duals")
        vfn_b = _check_bool(compute_value_fn, "compute_value_fn")
        strict_b = _check_bool(strict_radius_cut, "strict_radius_cut")
        raise_b = _check_bool(raise_on_status, "raise_on_status")
        cfg = _EmpqpSolveConfigEx(
            radius=_check_real_float(radius, "radius"),
            timeout_s=_check_real_float(timeout_s, "timeout_s"),
            max_mem_bytes=_check_u64(max_mem_bytes, "max_mem_bytes"),
            max_regions=_check_u64(max_regions, "max_regions"),
            decomp_budget=_check_u64(decomp_budget, "decomp_budget"),
            threads=_check_u32(threads, "threads"),
            sink_mode=sink_u32,
            verify_flag=1 if verify_b else 0,
            compute_primal_laws=1 if primal_b else 0,
            compute_duals=1 if duals_b else 0,
            compute_value_fn=1 if vfn_b else 0,
            strict_radius_cut=1 if strict_b else 0,
            reserved_flags=0,
        )
        c_stats = _EmpqpSolveStatsEx()

        if on_region is not None:
            if not callable(on_region):
                raise TypeError(
                    f"`on_region` must be callable or None, got {type(on_region).__name__}"
                )
            if lipschitz_rows is not None:
                raise ValueError("`lipschitz_rows` cannot be combined with `on_region`")

            n_dim, _, p_dim, _, _, _ = self.dims
            cb_exc: list[Optional[BaseException]] = [None]

            def _stream_trampoline(view_ptr: Any, _ud: Any) -> int:
                try:
                    v = view_ptr.contents
                    n_facets = int(v.n_facets)
                    n_active = int(v.n_active)
                    if np is not None:
                        if n_active > 0 and v.active_set:
                            a_addr = ctypes.cast(v.active_set, ctypes.c_void_p).value
                            act_buf = (ctypes.c_uint32 * n_active).from_address(a_addr)
                            active_set: Any = np.frombuffer(act_buf, dtype=np.uint32).copy()
                        else:
                            active_set = np.empty((0,), dtype=np.uint32)

                        if n_facets > 0 and v.a_orig:
                            ao_addr = ctypes.cast(v.a_orig, ctypes.c_void_p).value
                            ao_buf = (ctypes.c_double * (n_facets * p_dim)).from_address(ao_addr)
                            a_orig: Any = (
                                np.frombuffer(ao_buf, dtype=np.float64)
                                .reshape((n_facets, p_dim))
                                .copy()
                            )
                        else:
                            a_orig = np.empty((0, p_dim), dtype=np.float64)

                        if n_facets > 0 and v.b_orig:
                            bo_addr = ctypes.cast(v.b_orig, ctypes.c_void_p).value
                            bo_buf = (ctypes.c_double * n_facets).from_address(bo_addr)
                            b_orig: Any = np.frombuffer(bo_buf, dtype=np.float64).copy()
                        else:
                            b_orig = np.empty((0,), dtype=np.float64)

                        if p_dim > 0 and v.cheb_center_orig:
                            cc_addr = ctypes.cast(v.cheb_center_orig, ctypes.c_void_p).value
                            cc_buf = (ctypes.c_double * p_dim).from_address(cc_addr)
                            cheb_center: Any = np.frombuffer(cc_buf, dtype=np.float64).copy()
                        else:
                            cheb_center = np.empty((p_dim,), dtype=np.float64)

                        if v.f_z:
                            fz_addr = ctypes.cast(v.f_z, ctypes.c_void_p).value
                            fz_buf = (ctypes.c_double * (n_dim * p_dim)).from_address(fz_addr)
                            f_z: Any = (
                                np.frombuffer(fz_buf, dtype=np.float64)
                                .reshape((n_dim, p_dim))
                                .copy()
                            )
                        else:
                            f_z = None

                        if v.g_z:
                            gz_addr = ctypes.cast(v.g_z, ctypes.c_void_p).value
                            gz_buf = (ctypes.c_double * n_dim).from_address(gz_addr)
                            g_z: Any = np.frombuffer(gz_buf, dtype=np.float64).copy()
                        else:
                            g_z = None
                    else:
                        active_set = (
                            [int(v.active_set[i]) for i in range(n_active)]
                            if (n_active > 0 and v.active_set)
                            else []
                        )
                        a_orig = (
                            [
                                [float(v.a_orig[i * p_dim + j]) for j in range(p_dim)]
                                for i in range(n_facets)
                            ]
                            if (n_facets > 0 and v.a_orig)
                            else []
                        )
                        b_orig = (
                            [float(v.b_orig[i]) for i in range(n_facets)]
                            if (n_facets > 0 and v.b_orig)
                            else []
                        )
                        cheb_center = (
                            [float(v.cheb_center_orig[j]) for j in range(p_dim)]
                            if (p_dim > 0 and v.cheb_center_orig)
                            else []
                        )
                        f_z = (
                            [
                                [float(v.f_z[i * p_dim + j]) for j in range(p_dim)]
                                for i in range(n_dim)
                            ]
                            if v.f_z
                            else None
                        )
                        g_z = (
                            [float(v.g_z[i]) for i in range(n_dim)] if v.g_z else None
                        )

                    rv = RegionView(
                        region_idx=int(v.region_idx),
                        active_set=active_set,
                        a_orig=a_orig,
                        b_orig=b_orig,
                        cheb_center_orig=cheb_center,
                        cheb_radius_norm=float(v.cheb_radius_norm),
                        f_z=f_z,
                        g_z=g_z,
                        flags=RegionFlags(int(v.flags)),
                    )
                    ret = on_region(rv)
                    stop = (ret is False) or (
                        np is not None and isinstance(ret, np.bool_) and not bool(ret)
                    )
                    return 1 if stop else 0
                except BaseException as exc:
                    cb_exc[0] = exc
                    return -1

            c_cb = _EMPQP_REGION_CALLBACK(_stream_trampoline)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_solve_stream(
                    ptr,
                    ctypes.byref(cfg),
                    c_cb,
                    ctypes.c_void_p(0),
                    ctypes.byref(c_stats),
                )
            if cb_exc[0] is not None:
                raise cb_exc[0]
            if rc != ErrorCode.OK:
                if rc in (ErrorCode.SOLVE_FAILED, ErrorCode.OUT_OF_MEMORY):
                    stats = SolveStats._from_c_ex(c_stats)
                    if not raise_b:
                        return None, stats
                    raw = self._lib.empqp_last_error()
                    msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
                    raise EmpqpError(rc, msg, stats=stats)
                _check_rc(self._lib, rc)
            return None, SolveStats._from_c_ex(c_stats)

        lip_rows_buf, lip_rows_ptr, n_lip_rows = _coerce_size_t_sequence(
            lipschitz_rows, "lipschitz_rows"
        )
        _keep_lip_rows = lip_rows_buf

        is_lip = sink_u32 == int(SinkMode.LIPSCHITZ)
        if is_lip:
            _, m_dim, p_dim, _, _, ny_dim = self.dims
            if n_lip_rows > 0 and ny_dim > 0:
                raise ValueError(
                    f"Cannot combine lipschitz_rows with a Problem that already has an output_map "
                    f"attached (ny={ny_dim}; note that LinearMpc.to_problem() attaches u0 as "
                    "output_map automatically). Pass lipschitz_rows=None to measure the attached "
                    "output_map, or construct a Problem without u_map_C to select raw primal rows."
                )
            act_cap = max(m_dim, 1)
            act_len_c = ctypes.c_size_t(act_cap)
            if np is not None:
                lip_center_buf: Any = np.full((p_dim,), np.nan, dtype=np.float64)
                lip_active_buf: Any = np.empty((act_cap,), dtype=np.uint32)
                lip_center_ptr: Any = lip_center_buf.ctypes.data_as(_C_DOUBLE_P)
                lip_active_ptr: Any = lip_active_buf.ctypes.data_as(_C_UINT32_P)
            else:
                lip_center_buf = (ctypes.c_double * p_dim)(*([float("nan")] * p_dim))
                lip_active_buf = (ctypes.c_uint32 * act_cap)()
                lip_center_ptr = lip_center_buf
                lip_active_ptr = lip_active_buf
            lip_len_ptr: Any = ctypes.byref(act_len_c)
        else:
            p_dim = 0
            act_cap = 0
            act_len_c = ctypes.c_size_t(0)
            lip_center_buf = None
            lip_active_buf = None
            lip_center_ptr = _C_DOUBLE_P()
            lip_active_ptr = _C_UINT32_P()
            lip_len_ptr = _C_SIZE_P()

        out_sol = ctypes.c_void_p()
        want_sol = sink_u32 in (int(SinkMode.FULL), int(SinkMode.BOUNDARY))
        sol_ptr_arg = ctypes.byref(out_sol) if want_sol else _C_VOID_PP()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solve_offline_ex(
                ptr,
                ctypes.byref(cfg),
                lip_rows_ptr,
                n_lip_rows,
                ctypes.byref(c_stats),
                sol_ptr_arg,
                lip_center_ptr,
                lip_active_ptr,
                lip_len_ptr,
            )

        worst_center_val: Optional[Any] = None
        worst_active_val: Optional[Any] = None
        if is_lip and p_dim > 0:
            if np is not None:
                has_witness = bool(np.all(np.isfinite(lip_center_buf)))
            else:
                has_witness = all(math.isfinite(lip_center_buf[i]) for i in range(p_dim))
            if has_witness:
                actual_act = min(int(act_len_c.value), act_cap)
                if np is not None:
                    worst_center_val = lip_center_buf
                    worst_active_val = lip_active_buf[:actual_act].copy()
                else:
                    worst_center_val = [float(lip_center_buf[i]) for i in range(p_dim)]
                    worst_active_val = [int(lip_active_buf[i]) for i in range(actual_act)]

        if rc != ErrorCode.OK:
            if rc in (ErrorCode.SOLVE_FAILED, ErrorCode.OUT_OF_MEMORY):
                stats = SolveStats._from_c_ex(
                    c_stats,
                    worst_center=worst_center_val,
                    worst_active=worst_active_val,
                )
                if not raise_b:
                    return None, stats
                raw = self._lib.empqp_last_error()
                msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
                raise EmpqpError(rc, msg, stats=stats)
            _check_rc(self._lib, rc)
        stats = SolveStats._from_c_ex(
            c_stats,
            worst_center=worst_center_val,
            worst_active=worst_active_val,
        )
        sol = Solution(int(out_sol.value), self._lib) if out_sol.value else None
        return sol, stats

    def verify(
        self,
        solution: "Solution",
        *,
        threads: int = 1,
        timeout_s: float = 0.0,
    ) -> VerifyReport:
        """Run independent verification on ``solution`` against this problem."""
        _check_solution(solution, "solution")
        threads_u32 = _check_u32(threads, "threads")
        timeout_f = _check_real_float(timeout_s, "timeout_s")
        c_rep = _EmpqpVerifyReport()
        buf_cap = _VERIFY_REASONS_INIT_CAP
        buf = ctypes.create_string_buffer(buf_cap)
        full_len_c = ctypes.c_size_t(0)
        with self._borrow_ptr() as p_ptr, solution._borrow_ptr() as s_ptr:
            rc = self._lib.empqp_verify_solution_ex(
                p_ptr,
                s_ptr,
                threads_u32,
                timeout_f,
                ctypes.byref(c_rep),
                buf,
                buf_cap,
                ctypes.byref(full_len_c),
            )
            _check_rc(self._lib, rc)
            full_len = int(full_len_c.value)
            if full_len >= buf_cap:
                buf_cap = full_len + 1
                buf = ctypes.create_string_buffer(buf_cap)
                rc = self._lib.empqp_verify_solution_ex(
                    p_ptr,
                    s_ptr,
                    threads_u32,
                    timeout_f,
                    ctypes.byref(c_rep),
                    buf,
                    buf_cap,
                    ctypes.byref(full_len_c),
                )
                _check_rc(self._lib, rc)
                full_len = int(full_len_c.value)
        if full_len > 0:
            joined = buf.value.decode("utf-8", errors="replace")
            reasons: Tuple[str, ...] = tuple(joined.split("\n")) if joined else ()
        else:
            reasons = ()
        return VerifyReport._from_c(c_rep, fail_reasons=reasons)

    def fair_audit(
        self,
        solution: "Solution",
        ext_solution: Optional["Solution"] = None,
        *,
        tier_b: bool = False,
    ) -> FairAuditReport:
        """Run Tier-A witness certification / cross-solver audit (and optional Tier-B).

        When ``ext_solution`` is ``None``, self-audits ``solution`` against its own certified
        witnesses (matching ``empqp-cli fair-audit``).
        """
        _check_solution(solution, "solution")
        if ext_solution is not None:
            _check_solution(ext_solution, "ext_solution")
        tier_b_flag = 1 if _check_bool(tier_b, "tier_b") else 0
        c_rep = _EmpqpFairAuditReport()
        with self._borrow_ptr() as p_ptr, solution._borrow_ptr() as s_ptr:
            if ext_solution is not None:
                with ext_solution._borrow_ptr() as e_ptr:
                    rc = self._lib.empqp_fair_audit(
                        p_ptr, s_ptr, e_ptr, tier_b_flag, ctypes.byref(c_rep)
                    )
            else:
                rc = self._lib.empqp_fair_audit(
                    p_ptr, s_ptr, ctypes.c_void_p(0), tier_b_flag, ctypes.byref(c_rep)
                )
        _check_rc(self._lib, rc)
        return FairAuditReport._from_c(c_rep)

    def build_cert_tree(
        self,
        *,
        target_max_iters: int = 6,
        max_depth: int = 16,
        max_leaves: int = 0,
        max_memory_bytes: int = 0,
        max_cert_states_per_leaf: int = 0,
        allow_oblique_splits: bool = True,
        threads: int = 0,
    ) -> "CertifiedActiveSetTree":
        """Build and certify a shallow :class:`CertifiedActiveSetTree` for this problem."""
        return CertifiedActiveSetTree(
            self,
            target_max_iters=target_max_iters,
            max_depth=max_depth,
            max_leaves=max_leaves,
            max_memory_bytes=max_memory_bytes,
            max_cert_states_per_leaf=max_cert_states_per_leaf,
            allow_oblique_splits=allow_oblique_splits,
            threads=threads,
        )

    def online_solver(self) -> "OnlineSolver":
        """Create a direct fixed-parameter :class:`OnlineSolver` for this problem."""
        return OnlineSolver(self)


class Solution(_HandleBase):
    """Owned explicit critical-region partition handle (``EmpqpSolution``)."""

    _base_close = _HandleBase.close

    def __init__(self, ptr: int, lib: ctypes.CDLL) -> None:
        super().__init__(ptr, lib, lib.empqp_solution_free)
        self._cache_lock = threading.Lock()
        self._default_eval: Optional["Evaluator"] = None
        self._cuda_tables: dict[int, Any] = {}

    def close(self) -> None:
        self._base_close()
        d = self.__dict__
        cache_lock = d.get("_cache_lock")
        ev: Optional["Evaluator"] = None
        cuda_tbls: list[Any] = []
        if cache_lock is not None:
            with cache_lock:
                ev = d.get("_default_eval")
                self._default_eval = None
                tbl_map = d.get("_cuda_tables")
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

    def domain_normalization(self) -> Tuple[Any, Any, float]:
        """Return ``(theta_center, theta_scale, min_norm_radius)`` stored on this solution."""
        _, _, p, _, _ = self.dims
        rmin_c = ctypes.c_double()
        if np is not None:
            tc = np.empty((p,), dtype=np.float64)
            ts = np.empty((p,), dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_solution_domain_normalization(
                    ptr,
                    tc.ctypes.data_as(_C_DOUBLE_P) if p > 0 else _C_DOUBLE_P(),
                    ts.ctypes.data_as(_C_DOUBLE_P) if p > 0 else _C_DOUBLE_P(),
                    ctypes.byref(rmin_c),
                )
            _check_rc(self._lib, rc)
            return tc, ts, float(rmin_c.value)
        tc_buf = (ctypes.c_double * p)()
        ts_buf = (ctypes.c_double * p)()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_domain_normalization(
                ptr,
                tc_buf if p > 0 else _C_DOUBLE_P(),
                ts_buf if p > 0 else _C_DOUBLE_P(),
                ctypes.byref(rmin_c),
            )
        _check_rc(self._lib, rc)
        return (
            [float(tc_buf[i]) for i in range(p)],
            [float(ts_buf[i]) for i in range(p)],
            float(rmin_c.value),
        )

    def region_halfspaces(self, region_idx: int) -> Tuple[Any, Any]:
        """Return original-coordinate halfspaces ``(A_orig, b_orig)`` for ``region_idx``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        _, _, p, _, _ = self.dims
        nf_c = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_halfspaces_f64(
                ptr, reg_u64, ctypes.byref(nf_c), _C_DOUBLE_P(), _C_DOUBLE_P()
            )
            _check_rc(self._lib, rc)
            nf = int(nf_c.value)
            if np is not None:
                a_orig = np.empty((nf, p), dtype=np.float64)
                b_orig = np.empty((nf,), dtype=np.float64)
                if nf > 0:
                    rc = self._lib.empqp_solution_get_region_halfspaces_f64(
                        ptr,
                        reg_u64,
                        ctypes.byref(nf_c),
                        a_orig.ctypes.data_as(_C_DOUBLE_P),
                        b_orig.ctypes.data_as(_C_DOUBLE_P),
                    )
                    _check_rc(self._lib, rc)
                return a_orig, b_orig
            if nf == 0:
                return [], []
            a_buf = (ctypes.c_double * (nf * p))()
            b_buf = (ctypes.c_double * nf)()
            rc = self._lib.empqp_solution_get_region_halfspaces_f64(
                ptr, reg_u64, ctypes.byref(nf_c), a_buf, b_buf
            )
            _check_rc(self._lib, rc)
        a_rows = [[float(a_buf[i * p + j]) for j in range(p)] for i in range(nf)]
        b_list = [float(b_buf[i]) for i in range(nf)]
        return a_rows, b_list

    def region_cheb_ball(self, region_idx: int) -> Tuple[Any, float]:
        """Return ``(center_orig, radius_norm)`` for ``region_idx``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        _, _, p, _, _ = self.dims
        rad_c = ctypes.c_double()
        if np is not None:
            center = np.empty((p,), dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_solution_get_region_cheb_ball_f64(
                    ptr,
                    reg_u64,
                    center.ctypes.data_as(_C_DOUBLE_P) if p > 0 else _C_DOUBLE_P(),
                    ctypes.byref(rad_c),
                )
            _check_rc(self._lib, rc)
            return center, float(rad_c.value)
        c_buf = (ctypes.c_double * p)()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_cheb_ball_f64(
                ptr,
                reg_u64,
                c_buf if p > 0 else _C_DOUBLE_P(),
                ctypes.byref(rad_c),
            )
        _check_rc(self._lib, rc)
        return [float(c_buf[i]) for i in range(p)], float(rad_c.value)

    def region_active_set(self, region_idx: int) -> Any:
        """Return 0-based active constraint indices for ``region_idx``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        k_c = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_active_set(
                ptr, reg_u64, ctypes.byref(k_c), _C_UINT32_P()
            )
            _check_rc(self._lib, rc)
            k = int(k_c.value)
            if np is not None:
                idxs = np.empty((k,), dtype=np.uint32)
                if k > 0:
                    rc = self._lib.empqp_solution_get_region_active_set(
                        ptr, reg_u64, ctypes.byref(k_c), idxs.ctypes.data_as(_C_UINT32_P)
                    )
                    _check_rc(self._lib, rc)
                return idxs
            if k == 0:
                return []
            idx_buf = (ctypes.c_uint32 * k)()
            rc = self._lib.empqp_solution_get_region_active_set(
                ptr, reg_u64, ctypes.byref(k_c), idx_buf
            )
            _check_rc(self._lib, rc)
        return [int(idx_buf[i]) for i in range(k)]

    def region_flags(self, region_idx: int) -> RegionFlags:
        """Return per-region :class:`RegionFlags` bitmask for ``region_idx``."""
        reg_u64 = _check_u64(region_idx, "region_idx")
        out = ctypes.c_uint32()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_get_region_flags(ptr, reg_u64, ctypes.byref(out))
        _check_rc(self._lib, rc)
        return RegionFlags(int(out.value))

    def geometry_arrays(self) -> SolutionGeometry:
        """Bulk-copy the entire CSR region geometry & domain normalization in one FFI pass."""
        n_c = ctypes.c_size_t()
        m_c = ctypes.c_size_t()
        p_c = ctypes.c_size_t()
        ny_c = ctypes.c_size_t()
        nh_c = ctypes.c_uint64()
        nr_c = ctypes.c_uint64()
        flags_c = ctypes.c_uint32()
        rmin_c = ctypes.c_double()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_solution_dims(
                ptr,
                ctypes.byref(n_c),
                ctypes.byref(m_c),
                ctypes.byref(p_c),
                ctypes.byref(ny_c),
                ctypes.byref(nh_c),
            )
            _check_rc(self._lib, rc)
            rc = self._lib.empqp_solution_num_regions(ptr, ctypes.byref(nr_c))
            _check_rc(self._lib, rc)
            rc = self._lib.empqp_solution_aux_flags(ptr, ctypes.byref(flags_c))
            _check_rc(self._lib, rc)

            n = int(n_c.value)
            m = int(m_c.value)
            p = int(p_c.value)
            ny = int(ny_c.value)
            nh = int(nh_c.value)
            nr = int(nr_c.value)
            aux_flags = int(flags_c.value)

            if np is not None:
                tc = np.empty((p,), dtype=np.float64)
                ts = np.empty((p,), dtype=np.float64)
                rc = self._lib.empqp_solution_domain_normalization(
                    ptr,
                    tc.ctypes.data_as(_C_DOUBLE_P) if p > 0 else _C_DOUBLE_P(),
                    ts.ctypes.data_as(_C_DOUBLE_P) if p > 0 else _C_DOUBLE_P(),
                    ctypes.byref(rmin_c),
                )
                _check_rc(self._lib, rc)

                offsets = np.empty((nr + 1,), dtype=np.uint64)
                a_reg = np.empty((nh, p), dtype=np.float64)
                b_reg = np.empty((nh,), dtype=np.float64)
                cheb_centers = np.empty((nr, p), dtype=np.float64)
                cheb_radii = np.empty((nr,), dtype=np.float64)
                reg_flags = np.empty((nr,), dtype=np.uint32)
                rc = self._lib.empqp_solution_copy_all_geometry_f64(
                    ptr,
                    offsets.ctypes.data_as(_C_UINT64_P),
                    a_reg.ctypes.data_as(_C_DOUBLE_P) if (nh * p) > 0 else _C_DOUBLE_P(),
                    b_reg.ctypes.data_as(_C_DOUBLE_P) if nh > 0 else _C_DOUBLE_P(),
                    cheb_centers.ctypes.data_as(_C_DOUBLE_P) if (nr * p) > 0 else _C_DOUBLE_P(),
                    cheb_radii.ctypes.data_as(_C_DOUBLE_P) if nr > 0 else _C_DOUBLE_P(),
                    reg_flags.ctypes.data_as(_C_UINT32_P) if nr > 0 else _C_UINT32_P(),
                )
                _check_rc(self._lib, rc)
                return SolutionGeometry(
                    n=n,
                    m=m,
                    p=p,
                    ny=ny,
                    n_regions=nr,
                    n_halfspaces=nh,
                    aux_flags=aux_flags,
                    min_norm_radius=float(rmin_c.value),
                    theta_center=tc,
                    theta_scale=ts,
                    lb_th=tc - ts,
                    ub_th=tc + ts,
                    offsets=offsets,
                    a_reg=a_reg,
                    b_reg=b_reg,
                    cheb_centers=cheb_centers,
                    cheb_radii_norm=cheb_radii,
                    region_flags=reg_flags,
                )

            tc_buf = (ctypes.c_double * p)()
            ts_buf = (ctypes.c_double * p)()
            rc = self._lib.empqp_solution_domain_normalization(
                ptr,
                tc_buf if p > 0 else _C_DOUBLE_P(),
                ts_buf if p > 0 else _C_DOUBLE_P(),
                ctypes.byref(rmin_c),
            )
            _check_rc(self._lib, rc)
            off_buf = (ctypes.c_uint64 * (nr + 1))()
            a_buf = (ctypes.c_double * (nh * p))()
            b_buf = (ctypes.c_double * nh)()
            cc_buf = (ctypes.c_double * (nr * p))()
            cr_buf = (ctypes.c_double * nr)()
            rf_buf = (ctypes.c_uint32 * nr)()
            rc = self._lib.empqp_solution_copy_all_geometry_f64(
                ptr,
                off_buf,
                a_buf if (nh * p) > 0 else _C_DOUBLE_P(),
                b_buf if nh > 0 else _C_DOUBLE_P(),
                cc_buf if (nr * p) > 0 else _C_DOUBLE_P(),
                cr_buf if nr > 0 else _C_DOUBLE_P(),
                rf_buf if nr > 0 else _C_UINT32_P(),
            )
            _check_rc(self._lib, rc)

        tc_l = [float(tc_buf[j]) for j in range(p)]
        ts_l = [float(ts_buf[j]) for j in range(p)]
        return SolutionGeometry(
            n=n,
            m=m,
            p=p,
            ny=ny,
            n_regions=nr,
            n_halfspaces=nh,
            aux_flags=aux_flags,
            min_norm_radius=float(rmin_c.value),
            theta_center=tc_l,
            theta_scale=ts_l,
            lb_th=[tc_l[j] - ts_l[j] for j in range(p)],
            ub_th=[tc_l[j] + ts_l[j] for j in range(p)],
            offsets=[int(off_buf[i]) for i in range(nr + 1)],
            a_reg=[[float(a_buf[i * p + j]) for j in range(p)] for i in range(nh)],
            b_reg=[float(b_buf[i]) for i in range(nh)],
            cheb_centers=[[float(cc_buf[i * p + j]) for j in range(p)] for i in range(nr)],
            cheb_radii_norm=[float(cr_buf[i]) for i in range(nr)],
            region_flags=[int(rf_buf[i]) for i in range(nr)],
        )

    def verify(
        self,
        problem: Problem,
        *,
        threads: int = 1,
        timeout_s: float = 0.0,
    ) -> VerifyReport:
        """Run independent verification against ``problem``."""
        _check_problem(problem, "problem")
        return problem.verify(self, threads=threads, timeout_s=timeout_s)

    def evaluator(
        self,
        problem: Optional[Problem] = None,
        *,
        fallback: Union[FallbackPolicy, int] = FallbackPolicy.EXPLICIT_ONLY,
        precision: Union[EvalPrecision, int] = EvalPrecision.ADAPTIVE_EFT_106,
        index_mode: Union[str, IndexMode, int] = IndexMode.PARETO_SLIM,
        tol: float = 1e-7,
        threads: int = 0,
    ) -> "Evaluator":
        """Construct an :class:`Evaluator` over this solution."""
        if problem is not None:
            _check_problem(problem, "problem")
        return Evaluator(
            self,
            problem=problem,
            fallback=fallback,
            precision=precision,
            index_mode=index_mode,
            tol=tol,
            threads=threads,
        )

    def hybrid_evaluator(
        self,
        problem: Problem,
        *,
        top_k: int,
        ranking: Union[str, TopKRanking, int] = TopKRanking.CROSS_EXACT,
        precision: Union[EvalPrecision, int] = EvalPrecision.ADAPTIVE_EFT_106,
    ) -> "HybridEvaluator":
        """Construct a semi-explicit Top-K :class:`HybridEvaluator` over this solution."""
        _check_problem(problem, "problem")
        return HybridEvaluator(
            self,
            problem,
            top_k=top_k,
            ranking=ranking,
            precision=precision,
        )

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
        index: Union[str, CodegenIndexMode, int] = "fast_bst",
        scalar: Union[str, CodegenScalar, int] = "f64",
        boundary: Union[str, CodegenBoundaryPolicy, int] = "auto",
        storage_scalar: Optional[Union[str, CodegenScalar, CodegenStorageScalar, int]] = None,
        u_indices: Optional[Sequence[int]] = None,
        output_clip_min: Optional[Any] = None,
        output_clip_max: Optional[Any] = None,
        clip_prune_saturated: bool = False,
        law_dedup_tol: Optional[float] = None,
        inline_node_limit: Optional[int] = None,
        fast_bst_max_nodes: int = 0,
        single_header: bool = False,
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
            C symbol namespace matching ``[A-Za-z][A-Za-z0-9_]*`` (default ``"empqp_ctrl"``),
            excluding ISO C99 §7.26 reserved library prefixes (e.g. ``is*``, ``to*``, ``str*``,
            ``mem*``, ``wcs*``, ``sig*``, ``E[A-Z0-9]*``).
        index:
            Point-location backend: ``"fast_bst"`` / ``CodegenIndexMode.FAST_BST`` (default),
            ``"tondel"`` / ``CodegenIndexMode.TONDEL_OHDD``, or ``"bvh"`` / ``CodegenIndexMode.BVH``.
        scalar:
            Emitted C compute floating-point type: ``"f64"`` / ``CodegenScalar.F64`` (default)
            or ``"f32"`` / ``CodegenScalar.F32``.
        boundary:
            Boundary handling policy: ``"auto"`` (default), ``"strict"``, ``"extrapolate"``,
            or ``"clamp_domain"`` / ``"clamp"``.
        storage_scalar:
            Optional Flash table storage precision: ``None`` / ``"same"`` (default), ``"f64"``,
            or ``"f32"`` (decoupled FP32 Flash tables with FP64 compute).
        u_indices:
            Optional sequence of primal output indices to emit (e.g. ``[0]`` for first-step
            MPC action ``u_0*``). ``None`` emits all ``n`` primal decision rows ``z*``.
        output_clip_min / output_clip_max:
            Optional per-output saturation clip bounds of length ``n_out`` (``-inf`` / ``+inf``
            allowed for one-sided bounds; ``NaN`` rejected).
        clip_prune_saturated:
            Enable verified saturated-region pruning in FastBST when clip bounds are active.
        law_dedup_tol:
            Optional FastBST law deduplication tolerance (``None`` => default ``1e-9``).
        inline_node_limit:
            FastBST inline branch-compiled threshold (``None`` => default ``128``, ``0`` =>
            force compact table-driven loop).
        fast_bst_max_nodes:
            Hard cap on FastBST internal DAG nodes (``0`` => default ``500_000``).
        single_header:
            Emit a standalone stb-style single header (``#ifdef <PREFIX>_IMPLEMENTATION``).
        out_dir:
            Optional output directory; when given, writes ``<out_dir>/<prefix>.h`` and
            ``<out_dir>/<prefix>.c`` automatically.
        ohdd_enable_dag:
            For ``index="tondel"``: ``False`` (default) keeps Stage-4 LP path-cut clipping
            plus exact bottom-up subtree DAG compaction (usually smallest Flash); ``True``
            switches to top-down Zobrist subset DAG merging.
        """
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("`prefix` must be a non-empty string")
        prefix_bytes = prefix.encode("utf-8")
        if b"\x00" in prefix_bytes:
            raise ValueError("`prefix` must not contain NUL bytes")
        out_dir_bytes = _encode_path(out_dir) if out_dir is not None else None

        idx_u32 = _parse_codegen_index(index)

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

        boundary_u32 = _parse_codegen_boundary(boundary)
        storage_u32 = _parse_codegen_storage_scalar(storage_scalar)
        emit_sa_b = _check_bool(emit_static_asserts, "emit_static_asserts")
        dag_b = _check_bool(ohdd_enable_dag, "ohdd_enable_dag")
        prune_b = _check_bool(clip_prune_saturated, "clip_prune_saturated")
        single_h_b = _check_bool(single_header, "single_header")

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

        if law_dedup_tol is None:
            dedup_c = -1.0
        else:
            if isinstance(law_dedup_tol, bool) or not isinstance(law_dedup_tol, (int, float)):
                raise TypeError("`law_dedup_tol` must be a float or None")
            dedup_c = float(law_dedup_tol)
            if not math.isfinite(dedup_c) or dedup_c < 0.0:
                raise ValueError(
                    f"`law_dedup_tol` must be finite and >= 0.0 or None, got {law_dedup_tol!r}"
                )

        if inline_node_limit is None:
            inline_i32 = -1
        else:
            if isinstance(inline_node_limit, (bool, Enum)):
                raise TypeError("`inline_node_limit` must be an int or None")
            try:
                iv_inl = operator.index(inline_node_limit)
            except TypeError as exc:
                raise TypeError("`inline_node_limit` must be an int or None") from exc
            if iv_inl < 0 or iv_inl > 0x7FFF_FFFF:
                raise ValueError(
                    f"`inline_node_limit` must be >= 0 (or None for default), got {inline_node_limit}"
                )
            inline_i32 = iv_inl

        c_opts = _EmpqpCodegenOptionsEx(
            tol_override=tol_c,
            ohdd_eps_frag=eps_frag_c,
            law_dedup_tol=dedup_c,
            index_mode=idx_u32,
            scalar_type=sc_u32,
            storage_scalar=storage_u32,
            boundary_policy=boundary_u32,
            emit_static_asserts=1 if emit_sa_b else 0,
            single_header=1 if single_h_b else 0,
            clip_prune_saturated=1 if prune_b else 0,
            inline_node_limit=inline_i32,
            fast_bst_max_nodes=_check_u32(fast_bst_max_nodes, "fast_bst_max_nodes"),
            max_bvh_leaf_size=_check_u32(max_bvh_leaf_size, "max_bvh_leaf_size"),
            ohdd_max_leaf=_check_u32(ohdd_max_leaf, "ohdd_max_leaf"),
            ohdd_max_depth=_check_u32(ohdd_max_depth, "ohdd_max_depth"),
            ohdd_max_nodes=_check_u32(ohdd_max_nodes, "ohdd_max_nodes"),
            ohdd_enable_dag=1 if dag_b else 0,
            ohdd_max_dual=_check_u32(ohdd_max_dual, "ohdd_max_dual"),
            reserved_flags=0,
        )

        u_buf, u_ptr, u_len = _coerce_size_t_sequence(u_indices, "u_indices")
        _keep_u = u_buf

        cmin_buf: Any = None
        cmax_buf: Any = None
        cmin_ptr: Any = _C_DOUBLE_P()
        cmax_ptr: Any = _C_DOUBLE_P()
        if output_clip_min is not None or output_clip_max is not None:
            n_out_clip = u_len if u_len > 0 else self.n

            def _coerce_clip(val: Any, label: str) -> Tuple[Any, Any]:
                if isinstance(val, bool):
                    raise TypeError(f"`{label}` must be a sequence of floats, got bool")
                if n_out_clip == 1 and isinstance(val, (int, float)):
                    val = [float(val)]
                elif (
                    np is not None
                    and isinstance(val, np.ndarray)
                    and val.ndim == 0
                    and n_out_clip == 1
                ):
                    val = val.reshape(1)
                return _as_f64_c_ptr(val, (n_out_clip,), label)

            if output_clip_min is not None:
                cmin_buf, cmin_ptr = _coerce_clip(output_clip_min, "output_clip_min")
            if output_clip_max is not None:
                cmax_buf, cmax_ptr = _coerce_clip(output_clip_max, "output_clip_max")
        _keep_clip = (cmin_buf, cmax_buf)

        out_handle = ctypes.c_void_p()
        with self._borrow_ptr() as s_ptr:
            rc = self._lib.empqp_solution_codegen_c99_ex(
                s_ptr,
                prefix_bytes,
                ctypes.byref(c_opts),
                u_ptr,
                u_len,
                cmin_ptr,
                cmax_ptr,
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

            c_wcet = _EmpqpCodegenWcetEx()
            rc = self._lib.empqp_codegen_output_wcet_ex(out_handle, ctypes.byref(c_wcet))
            _check_rc(self._lib, rc)
            report = CodegenReport._from_c_ex(c_wcet)

            if out_dir_bytes is not None:
                rc = self._lib.empqp_codegen_output_write_files(
                    out_handle, out_dir_bytes
                )
                _check_rc(self._lib, rc)
        finally:
            self._lib.empqp_codegen_output_free(out_handle)

        return GeneratedC99(
            prefix=prefix,
            header=header_str,
            source=source_str,
            wcet=report,
            single_header=single_h_b,
            scalar=CodegenScalar(sc_u32),
            storage_scalar=CodegenStorageScalar(storage_u32),
            boundary_policy=CodegenBoundaryPolicy(boundary_u32),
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
        index_mode: Union[str, IndexMode, int] = IndexMode.PARETO_SLIM,
        tol: float = 1e-7,
        threads: int = 0,
    ) -> None:
        _check_solution(solution, "solution")
        if problem is not None:
            _check_problem(problem, "problem")
        fallback_i32 = _check_enum_i32(fallback, FallbackPolicy, "fallback")
        precision_i32 = _check_enum_i32(precision, EvalPrecision, "precision")
        index_i32 = _parse_index_mode(index_mode)
        tol_f = _check_real_float(tol, "tol")
        if not math.isfinite(tol_f) or tol_f < 0.0:
            raise ValueError(f"`tol` must be finite and >= 0.0, got {tol!r}")
        threads_u32 = _check_u32(threads, "threads")
        lib = solution._lib
        out_eval = ctypes.c_void_p()
        with solution._borrow_ptr() as s_ptr:
            if problem is not None:
                with problem._borrow_ptr() as p_ptr:
                    rc = lib.empqp_evaluator_new_ex(
                        s_ptr,
                        p_ptr,
                        fallback_i32,
                        precision_i32,
                        index_i32,
                        tol_f,
                        threads_u32,
                        ctypes.byref(out_eval),
                    )
            else:
                rc = lib.empqp_evaluator_new_ex(
                    s_ptr,
                    ctypes.c_void_p(0),
                    fallback_i32,
                    precision_i32,
                    index_i32,
                    tol_f,
                    threads_u32,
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

    def memory_report(self) -> EvaluatorMemoryReport:
        """Return exact runtime RAM breakdown of this evaluator's search index."""
        c_rep = _EmpqpEvaluatorMemoryReport()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_evaluator_memory_report(ptr, ctypes.byref(c_rep))
        _check_rc(self._lib, rc)
        return EvaluatorMemoryReport._from_c(c_rep)

    def wcet_bounds(self) -> EvaluatorWcetBounds:
        """Return static WCET and structural bounds of this evaluator's search index."""
        c_bounds = _EmpqpEvaluatorWcetBounds()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_evaluator_wcet_bounds(ptr, ctypes.byref(c_bounds))
        _check_rc(self._lib, rc)
        return EvaluatorWcetBounds._from_c(c_bounds)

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
        _check_problem(problem, "problem")
        lib = problem._lib
        out_solver = ctypes.c_void_p()
        m_dim = problem.m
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
        self._m = int(m_dim)
        self._p = int(p.value)
        self._n_shape = (self._n,)
        self._p_shape = (self._p,)
        _, _, self._fn_solve = _get_fast_fns(lib)

    @property
    def n(self) -> int:
        return self._n

    @property
    def m(self) -> int:
        return self._m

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

    def solve_batch(
        self,
        thetas: Any,
        *,
        threads: int = 1,
        return_objective: bool = True,
        return_status: bool = True,
        return_kkt: bool = False,
        return_iters: bool = False,
        return_jacobian: bool = False,
        return_active_sets: bool = False,
        z_out: Optional[Any] = None,
    ) -> OnlineBatchResult:
        """Single-pass parallel fixed-parameter batch solve over ``thetas`` of shape ``(K, p)``."""
        threads_u32 = _check_u32(threads, "threads")
        want_obj = _check_bool(return_objective, "return_objective")
        want_st = _check_bool(return_status, "return_status")
        want_kkt = _check_bool(return_kkt, "return_kkt")
        want_iters = _check_bool(return_iters, "return_iters")
        want_jac = _check_bool(return_jacobian, "return_jacobian")
        want_act = _check_bool(return_active_sets, "return_active_sets")

        n_batch, th_buf, th_addr = _coerce_batch_thetas(thetas, self._p, "thetas")
        _keep = th_buf
        th_ptr = ctypes.cast(th_addr, _C_DOUBLE_P) if th_addr else _C_DOUBLE_P()

        if np is not None:
            if z_out is None:
                z_arr = np.empty((n_batch, self._n), dtype=np.float64)
            else:
                z_arr = _validate_out_ndarray(z_out, (n_batch, self._n), np.float64, "z_out")
            z_ptr = z_arr.ctypes.data_as(_C_DOUBLE_P) if n_batch > 0 else _C_DOUBLE_P()

            obj_arr = np.empty((n_batch,), dtype=np.float64) if want_obj else None
            st_arr = np.empty((n_batch,), dtype=np.int32) if want_st else None
            kkt_arr = np.empty((n_batch,), dtype=np.float64) if want_kkt else None
            it_arr = np.empty((n_batch,), dtype=np.uint32) if want_iters else None
            fz_arr = np.empty((n_batch, self._n, self._p), dtype=np.float64) if want_jac else None
            mask_u8 = (
                np.empty((n_batch, self._m), dtype=np.uint8) if want_act else None
            )

            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_online_solver_solve_batch_f64(
                    ptr,
                    th_ptr,
                    n_batch,
                    threads_u32,
                    z_ptr,
                    obj_arr.ctypes.data_as(_C_DOUBLE_P) if (obj_arr is not None and n_batch > 0) else _C_DOUBLE_P(),
                    st_arr.ctypes.data_as(_C_INT32_P) if (st_arr is not None and n_batch > 0) else _C_INT32_P(),
                    kkt_arr.ctypes.data_as(_C_DOUBLE_P) if (kkt_arr is not None and n_batch > 0) else _C_DOUBLE_P(),
                    it_arr.ctypes.data_as(_C_UINT32_P) if (it_arr is not None and n_batch > 0) else _C_UINT32_P(),
                    fz_arr.ctypes.data_as(_C_DOUBLE_P) if (fz_arr is not None and n_batch > 0) else _C_DOUBLE_P(),
                    mask_u8.ctypes.data_as(_C_UINT8_P) if (mask_u8 is not None and n_batch > 0 and self._m > 0) else _C_UINT8_P(),
                )
            _check_rc(self._lib, rc)
            mask_bool = mask_u8.view(np.bool_) if mask_u8 is not None else None
            return OnlineBatchResult(
                z=z_arr,
                objective=obj_arr,
                status=st_arr,
                kkt_residual=kkt_arr,
                iterations=it_arr,
                fz_jacobian=fz_arr,
                active_mask=mask_bool,
            )

        if z_out is not None:
            raise TypeError("Pre-allocated `z_out` requires NumPy")
        z_buf = (ctypes.c_double * (n_batch * self._n))()
        obj_buf = (ctypes.c_double * n_batch)() if want_obj else None
        st_buf = (ctypes.c_int32 * n_batch)() if want_st else None
        kkt_buf = (ctypes.c_double * n_batch)() if want_kkt else None
        it_buf = (ctypes.c_uint32 * n_batch)() if want_iters else None
        fz_buf = (ctypes.c_double * (n_batch * self._n * self._p))() if want_jac else None
        mask_buf = (ctypes.c_uint8 * (n_batch * self._m))() if want_act else None

        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_online_solver_solve_batch_f64(
                ptr,
                th_ptr,
                n_batch,
                threads_u32,
                z_buf if n_batch > 0 else _C_DOUBLE_P(),
                obj_buf if (obj_buf is not None and n_batch > 0) else _C_DOUBLE_P(),
                st_buf if (st_buf is not None and n_batch > 0) else _C_INT32_P(),
                kkt_buf if (kkt_buf is not None and n_batch > 0) else _C_DOUBLE_P(),
                it_buf if (it_buf is not None and n_batch > 0) else _C_UINT32_P(),
                fz_buf if (fz_buf is not None and n_batch > 0) else _C_DOUBLE_P(),
                mask_buf if (mask_buf is not None and n_batch > 0 and self._m > 0) else _C_UINT8_P(),
            )
        _check_rc(self._lib, rc)
        z_list = [
            [float(z_buf[q * self._n + i]) for i in range(self._n)] for q in range(n_batch)
        ]
        obj_list = [float(obj_buf[q]) for q in range(n_batch)] if obj_buf is not None else None
        st_list = [int(st_buf[q]) for q in range(n_batch)] if st_buf is not None else None
        kkt_list = [float(kkt_buf[q]) for q in range(n_batch)] if kkt_buf is not None else None
        it_list = [int(it_buf[q]) for q in range(n_batch)] if it_buf is not None else None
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
        if mask_buf is not None:
            mask_list: Optional[list[list[bool]]] = [
                [bool(mask_buf[q * self._m + j]) for j in range(self._m)]
                for q in range(n_batch)
            ]
        else:
            mask_list = None
        return OnlineBatchResult(
            z=z_list,
            objective=obj_list,
            status=st_list,
            kkt_residual=kkt_list,
            iterations=it_list,
            fz_jacobian=fz_list,
            active_mask=mask_list,
        )


class CertifiedActiveSetTree(_HandleBase):
    """Certified shallow hybrid active-set tree (``EmpqpCertTree``)."""

    def __init__(
        self,
        problem: Problem,
        *,
        target_max_iters: int = 6,
        max_depth: int = 16,
        max_leaves: int = 0,
        max_memory_bytes: int = 0,
        max_cert_states_per_leaf: int = 0,
        allow_oblique_splits: bool = True,
        threads: int = 0,
    ) -> None:
        _check_problem(problem, "problem")
        cfg = _EmpqpCertTreeConfig(
            max_leaves=_check_u64(max_leaves, "max_leaves"),
            max_memory_bytes=_check_u64(max_memory_bytes, "max_memory_bytes"),
            max_cert_states_per_leaf=_check_u64(
                max_cert_states_per_leaf, "max_cert_states_per_leaf"
            ),
            target_max_iters=_check_u32(target_max_iters, "target_max_iters"),
            max_depth=_check_u32(max_depth, "max_depth"),
            allow_oblique_splits=1 if _check_bool(allow_oblique_splits, "allow_oblique_splits") else 0,
            n_threads=_check_u32(threads, "threads"),
            reserved_flags=0,
            _pad=0,
        )
        lib = problem._lib
        out_tree = ctypes.c_void_p()
        with problem._borrow_ptr() as p_ptr:
            rc = lib.empqp_cert_tree_new(p_ptr, ctypes.byref(cfg), ctypes.byref(out_tree))
        _check_rc(lib, rc)
        super().__init__(int(out_tree.value), lib, lib.empqp_cert_tree_free)
        self._n, self._m, self._p = self._query_dims()
        self._n_shape = (self._n,)
        self._p_shape = (self._p,)

    def _query_dims(self) -> Tuple[int, int, int]:
        n = ctypes.c_size_t()
        m = ctypes.c_size_t()
        p = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_cert_tree_dims(
                ptr, ctypes.byref(n), ctypes.byref(m), ctypes.byref(p)
            )
        _check_rc(self._lib, rc)
        return int(n.value), int(m.value), int(p.value)

    @property
    def dims(self) -> Tuple[int, int, int]:
        """Return ``(n, m, p)``."""
        return self._query_dims()

    @property
    def n(self) -> int:
        return self._n

    @property
    def m(self) -> int:
        return self._m

    @property
    def p(self) -> int:
        return self._p

    def report(self) -> CertTreeReport:
        """Return offline build and certification telemetry."""
        c_rep = _EmpqpCertTreeReport()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_cert_tree_report(ptr, ctypes.byref(c_rep))
        _check_rc(self._lib, rc)
        return CertTreeReport._from_c(c_rep)

    def eval_single(self, theta: Any) -> CertSingleResult:
        """Evaluate a single parameter vector ``theta`` of shape ``(p,)``."""
        th_buf, th_ptr = _as_f64_c_ptr(theta, self._p_shape, "theta")
        _keep = th_buf
        ok_c = ctypes.c_int32()
        st_c = _EmpqpCertQueryStats()
        if np is not None:
            z_out = np.empty(self._n_shape, dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_cert_tree_eval_single_f64(
                    ptr,
                    th_ptr,
                    z_out.ctypes.data_as(_C_DOUBLE_P),
                    ctypes.byref(ok_c),
                    ctypes.byref(st_c),
                )
            _check_rc(self._lib, rc)
            z_val: Any = z_out
        else:
            z_buf = (ctypes.c_double * self._n)()
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_cert_tree_eval_single_f64(
                    ptr, th_ptr, z_buf, ctypes.byref(ok_c), ctypes.byref(st_c)
                )
            _check_rc(self._lib, rc)
            z_val = [float(z_buf[i]) for i in range(self._n)]
        return CertSingleResult(
            z=z_val,
            ok=bool(ok_c.value),
            actual_flops=int(st_c.actual_flops),
            kkt_res=float(st_c.kkt_res),
            iters=int(st_c.iters),
            adds=int(st_c.adds),
            drops=int(st_c.drops),
            exchanges=int(st_c.exchanges),
            leaf_id=int(st_c.leaf_id),
            used_fallback=bool(st_c.used_fallback),
            certified_leaf=bool(st_c.certified_leaf),
        )

    def eval_batch(
        self,
        thetas: Any,
        *,
        threads: int = 0,
        z_out: Optional[Any] = None,
    ) -> CertBatchResult:
        """Evaluate a batch of parameter vectors ``thetas`` of shape ``(K, p)``."""
        threads_u32 = _check_u32(threads, "threads")
        n_batch, th_buf, th_addr = _coerce_batch_thetas(thetas, self._p, "thetas")
        _keep = th_buf
        th_ptr = ctypes.cast(th_addr, _C_DOUBLE_P) if th_addr else _C_DOUBLE_P()
        sum_c = _EmpqpCertBatchSummary()

        if np is not None:
            if z_out is None:
                z_arr = np.empty((n_batch, self._n), dtype=np.float64)
            else:
                z_arr = _validate_out_ndarray(z_out, (n_batch, self._n), np.float64, "z_out")
            z_ptr = z_arr.ctypes.data_as(_C_DOUBLE_P) if n_batch > 0 else _C_DOUBLE_P()
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_cert_tree_eval_batch_f64(
                    ptr, th_ptr, n_batch, threads_u32, z_ptr, ctypes.byref(sum_c)
                )
            _check_rc(self._lib, rc)
            z_val: Any = z_arr
        else:
            if z_out is not None:
                raise TypeError("Pre-allocated `z_out` requires NumPy")
            z_buf = (ctypes.c_double * (n_batch * self._n))()
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_cert_tree_eval_batch_f64(
                    ptr,
                    th_ptr,
                    n_batch,
                    threads_u32,
                    z_buf if n_batch > 0 else _C_DOUBLE_P(),
                    ctypes.byref(sum_c),
                )
            _check_rc(self._lib, rc)
            z_val = [
                [float(z_buf[q * self._n + i]) for i in range(self._n)]
                for q in range(n_batch)
            ]

        return CertBatchResult(
            z=z_val,
            n_queries=int(sum_c.n_queries),
            n_ok=int(sum_c.n_ok),
            n_fallbacks=int(sum_c.n_fallbacks),
            n_certified_leaf_hits=int(sum_c.n_certified_leaf_hits),
            max_actual_flops=int(sum_c.max_actual_flops),
            budget_violations=int(sum_c.budget_violations),
            max_kkt_res=float(sum_c.max_kkt_res),
            max_iters=int(sum_c.max_iters),
        )


class HybridEvaluator(_HandleBase):
    """Semi-explicit Top-K hybrid evaluator (``EmpqpHybridEvaluator``)."""

    def __init__(
        self,
        solution: Solution,
        problem: Problem,
        *,
        top_k: int,
        ranking: Union[str, TopKRanking, int] = TopKRanking.CROSS_EXACT,
        precision: Union[EvalPrecision, int] = EvalPrecision.ADAPTIVE_EFT_106,
    ) -> None:
        _check_solution(solution, "solution")
        _check_problem(problem, "problem")
        top_k_sz = _check_size_t_int(top_k, "top_k")
        rank_i32 = _parse_topk_ranking(ranking)
        prec_i32 = _check_enum_i32(precision, EvalPrecision, "precision")
        lib = solution._lib
        out_hybrid = ctypes.c_void_p()
        with solution._borrow_ptr() as s_ptr, problem._borrow_ptr() as p_ptr:
            rc = lib.empqp_hybrid_new(
                s_ptr, p_ptr, top_k_sz, rank_i32, prec_i32, ctypes.byref(out_hybrid)
            )
        _check_rc(lib, rc)
        super().__init__(int(out_hybrid.value), lib, lib.empqp_hybrid_free)
        self._n, self._m, self._p, self._top_k = self._query_dims()
        self._n_shape = (self._n,)
        self._p_shape = (self._p,)

    def _query_dims(self) -> Tuple[int, int, int, int]:
        n = ctypes.c_size_t()
        m = ctypes.c_size_t()
        p = ctypes.c_size_t()
        tk = ctypes.c_size_t()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_hybrid_dims(
                ptr, ctypes.byref(n), ctypes.byref(m), ctypes.byref(p), ctypes.byref(tk)
            )
        _check_rc(self._lib, rc)
        return int(n.value), int(m.value), int(p.value), int(tk.value)

    @property
    def dims(self) -> Tuple[int, int, int, int]:
        """Return ``(n, m, p, top_k)``."""
        return self._query_dims()

    @property
    def n(self) -> int:
        return self._n

    @property
    def m(self) -> int:
        return self._m

    @property
    def p(self) -> int:
        return self._p

    @property
    def top_k(self) -> int:
        return self._top_k

    def memory_report(self) -> HybridMemoryReport:
        """Return transparent RAM accounting for this Top-K hybrid evaluator."""
        c_rep = _EmpqpHybridMemoryReport()
        with self._borrow_ptr() as ptr:
            rc = self._lib.empqp_hybrid_memory_report(ptr, ctypes.byref(c_rep))
        _check_rc(self._lib, rc)
        return HybridMemoryReport._from_c(c_rep)

    def eval_single(self, theta: Any) -> HybridSingleResult:
        """Evaluate a single parameter vector ``theta`` of shape ``(p,)``."""
        th_buf, th_ptr = _as_f64_c_ptr(theta, self._p_shape, "theta")
        _keep = th_buf
        path_c = ctypes.c_int32()
        st_c = ctypes.c_int32()
        rid_c = ctypes.c_uint32()
        it_c = ctypes.c_uint32()
        obj_c = ctypes.c_double()
        kkt_c = ctypes.c_double()
        if np is not None:
            z_out = np.empty(self._n_shape, dtype=np.float64)
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_hybrid_eval_single_f64(
                    ptr,
                    th_ptr,
                    z_out.ctypes.data_as(_C_DOUBLE_P),
                    ctypes.byref(path_c),
                    ctypes.byref(st_c),
                    ctypes.byref(rid_c),
                    ctypes.byref(it_c),
                    ctypes.byref(obj_c),
                    ctypes.byref(kkt_c),
                )
            _check_rc(self._lib, rc)
            z_val: Any = z_out
        else:
            z_buf = (ctypes.c_double * self._n)()
            with self._borrow_ptr() as ptr:
                rc = self._lib.empqp_hybrid_eval_single_f64(
                    ptr,
                    th_ptr,
                    z_buf,
                    ctypes.byref(path_c),
                    ctypes.byref(st_c),
                    ctypes.byref(rid_c),
                    ctypes.byref(it_c),
                    ctypes.byref(obj_c),
                    ctypes.byref(kkt_c),
                )
            _check_rc(self._lib, rc)
            z_val = [float(z_buf[i]) for i in range(self._n)]
        return HybridSingleResult(
            z=z_val,
            path=_HYBRID_PATH_BY_CODE[int(path_c.value)],
            status=_EVAL_STATUS_BY_CODE[int(st_c.value)],
            region_id=int(rid_c.value),
            iterations=int(it_c.value),
            objective=float(obj_c.value),
            kkt_residual=float(kkt_c.value),
        )

    def _eval_many(
        self,
        thetas: Any,
        *,
        trajectory: bool,
        threads: int,
        return_paths: bool,
        return_status: bool,
        return_region_ids: bool,
        return_iterations: bool,
        z_out: Optional[Any],
    ) -> HybridBatchResult:
        want_paths = _check_bool(return_paths, "return_paths")
        want_st = _check_bool(return_status, "return_status")
        want_reg = _check_bool(return_region_ids, "return_region_ids")
        want_it = _check_bool(return_iterations, "return_iterations")
        threads_u32 = 1 if trajectory else _check_u32(threads, "threads")

        n_batch, th_buf, th_addr = _coerce_batch_thetas(thetas, self._p, "thetas")
        _keep = th_buf
        th_ptr = ctypes.cast(th_addr, _C_DOUBLE_P) if th_addr else _C_DOUBLE_P()

        if np is not None:
            if z_out is None:
                z_arr = np.empty((n_batch, self._n), dtype=np.float64)
            else:
                z_arr = _validate_out_ndarray(z_out, (n_batch, self._n), np.float64, "z_out")
            z_ptr = z_arr.ctypes.data_as(_C_DOUBLE_P) if n_batch > 0 else _C_DOUBLE_P()
            p_arr = np.empty((n_batch,), dtype=np.int32) if want_paths else None
            s_arr = np.empty((n_batch,), dtype=np.int32) if want_st else None
            r_arr = np.empty((n_batch,), dtype=np.uint32) if want_reg else None
            i_arr = np.empty((n_batch,), dtype=np.uint32) if want_it else None

            p_ptr = p_arr.ctypes.data_as(_C_INT32_P) if (p_arr is not None and n_batch > 0) else _C_INT32_P()
            s_ptr = s_arr.ctypes.data_as(_C_INT32_P) if (s_arr is not None and n_batch > 0) else _C_INT32_P()
            r_ptr = r_arr.ctypes.data_as(_C_UINT32_P) if (r_arr is not None and n_batch > 0) else _C_UINT32_P()
            i_ptr = i_arr.ctypes.data_as(_C_UINT32_P) if (i_arr is not None and n_batch > 0) else _C_UINT32_P()

            with self._borrow_ptr() as ptr:
                if trajectory:
                    rc = self._lib.empqp_hybrid_eval_trajectory_f64(
                        ptr, th_ptr, n_batch, z_ptr, p_ptr, s_ptr, r_ptr, i_ptr
                    )
                else:
                    rc = self._lib.empqp_hybrid_eval_batch_f64(
                        ptr, th_ptr, n_batch, threads_u32, z_ptr, p_ptr, s_ptr, r_ptr, i_ptr
                    )
            _check_rc(self._lib, rc)
            return HybridBatchResult(
                z=z_arr,
                paths=p_arr,
                status=s_arr,
                region_ids=r_arr,
                iterations=i_arr,
            )

        if z_out is not None:
            raise TypeError("Pre-allocated `z_out` requires NumPy")
        z_buf = (ctypes.c_double * (n_batch * self._n))()
        p_buf = (ctypes.c_int32 * n_batch)() if want_paths else None
        s_buf = (ctypes.c_int32 * n_batch)() if want_st else None
        r_buf = (ctypes.c_uint32 * n_batch)() if want_reg else None
        i_buf = (ctypes.c_uint32 * n_batch)() if want_it else None

        z_ptr = z_buf if n_batch > 0 else _C_DOUBLE_P()
        p_ptr = p_buf if (p_buf is not None and n_batch > 0) else _C_INT32_P()
        s_ptr = s_buf if (s_buf is not None and n_batch > 0) else _C_INT32_P()
        r_ptr = r_buf if (r_buf is not None and n_batch > 0) else _C_UINT32_P()
        i_ptr = i_buf if (i_buf is not None and n_batch > 0) else _C_UINT32_P()

        with self._borrow_ptr() as ptr:
            if trajectory:
                rc = self._lib.empqp_hybrid_eval_trajectory_f64(
                    ptr, th_ptr, n_batch, z_ptr, p_ptr, s_ptr, r_ptr, i_ptr
                )
            else:
                rc = self._lib.empqp_hybrid_eval_batch_f64(
                    ptr, th_ptr, n_batch, threads_u32, z_ptr, p_ptr, s_ptr, r_ptr, i_ptr
                )
        _check_rc(self._lib, rc)
        return HybridBatchResult(
            z=[[float(z_buf[q * self._n + i]) for i in range(self._n)] for q in range(n_batch)],
            paths=[int(p_buf[q]) for q in range(n_batch)] if p_buf is not None else None,
            status=[int(s_buf[q]) for q in range(n_batch)] if s_buf is not None else None,
            region_ids=[int(r_buf[q]) for q in range(n_batch)] if r_buf is not None else None,
            iterations=[int(i_buf[q]) for q in range(n_batch)] if i_buf is not None else None,
        )

    def eval_batch(
        self,
        thetas: Any,
        *,
        threads: int = 1,
        return_paths: bool = True,
        return_status: bool = True,
        return_region_ids: bool = True,
        return_iterations: bool = True,
        z_out: Optional[Any] = None,
    ) -> HybridBatchResult:
        """Evaluate an independent batch of queries ``thetas`` of shape ``(K, p)``."""
        return self._eval_many(
            thetas,
            trajectory=False,
            threads=threads,
            return_paths=return_paths,
            return_status=return_status,
            return_region_ids=return_region_ids,
            return_iterations=return_iterations,
            z_out=z_out,
        )

    def eval_trajectory(
        self,
        thetas: Any,
        *,
        return_paths: bool = True,
        return_status: bool = True,
        return_region_ids: bool = True,
        return_iterations: bool = True,
        z_out: Optional[Any] = None,
    ) -> HybridBatchResult:
        """Evaluate a sequential MPC trajectory ``thetas`` of shape ``(T, p)`` with warm-start chaining."""
        return self._eval_many(
            thetas,
            trajectory=True,
            threads=1,
            return_paths=return_paths,
            return_status=return_status,
            return_region_ids=return_region_ids,
            return_iterations=return_iterations,
            z_out=z_out,
        )


def fair_audit(
    problem: Problem,
    solution: Solution,
    ext_solution: Optional[Solution] = None,
    *,
    tier_b: bool = False,
) -> FairAuditReport:
    """Run Tier-A witness certification / cross-solver audit (and optional Tier-B) on ``solution``.

    When ``ext_solution`` is ``None``, self-audits ``solution`` against its own certified
    witnesses (matching ``empqp-cli fair-audit``).
    """
    _check_problem(problem, "problem")
    _check_solution(solution, "solution")
    if ext_solution is not None:
        _check_solution(ext_solution, "ext_solution")
    return problem.fair_audit(solution, ext_solution, tier_b=tier_b)
