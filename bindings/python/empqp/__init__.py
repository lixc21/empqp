"""Zero-dependency Python/NumPy bindings for the ``empQP`` explicit mpQP/mpLP engine.

Provides RAII wrappers around the stable C99 ABI (`libempqp_ffi`):
- :class:`Problem` — Dense `f64` mpQP/mpLP problem builder and `.mpqpbin` loader.
- :class:`Solution` — Explicit critical-region partition with `.empqpsol` binary I/O.
- :class:`Evaluator` — BVH/SIMD explicit point-location with zero-copy batch evaluation
  and exact active Jacobian ``F_z = dz*/dtheta`` export for differentiable control/RL layers.
- :class:`OnlineSolver` — Direct fixed-parameter active-set QP/LP solver.
- :mod:`empqp.mpc` — Pure-NumPy discrete-time linear MPC condensing (:class:`LinearMpc`,
  :func:`build_linear_mpc`, :func:`condense_matrices`).
- :mod:`empqp.viz` — Publication-grade 1D/2D/3D critical-region, control-surface, and value-function
  visualization (:func:`region_polygons_2d`, :func:`color_polygons_2d`, :func:`plot_regions`,
  :func:`plot_control_law`, :func:`plot_control_surface_3d`, :func:`plot_value_surface_3d`,
  :func:`apply_publication_style`, :func:`save_figure`).
"""

from ._ffi import (
    ABI_VERSION_1_0,
    REGION_NONE,
    SOL_HAS_DUALS,
    SOL_HAS_OUTPUT_MAP,
    SOL_HAS_PRIMAL_LAWS,
    SOL_HAS_VALUE_FN,
    BatchEvalResult,
    CodegenIndexMode,
    CodegenReport,
    CodegenScalar,
    EmpqpError,
    ErrorCode,
    EvalPrecision,
    EvalStatus,
    Evaluator,
    FallbackPolicy,
    GeneratedC99,
    OnlineSolveResult,
    OnlineSolver,
    OnlineStatus,
    Problem,
    ProblemClass,
    SingleEvalResult,
    SinkMode,
    Solution,
    SolveStats,
    SolveStatus,
    VerifyReport,
    VerifyStatus,
    abi_version,
    load_library,
)
from . import cuda, mpc, torch_layer, viz
from .cuda import (
    CudaExplicitTable,
    CudaIndexMemoryReport,
    CudaKernelPath,
    CudaParetoTable,
    CudaParetoTiming,
    CudaPrecision,
    CudaTiming,
    is_cuda_available,
)
from .mpc import (
    LinearMpc,
    LinearMpcSpec,
    MpcModelMeta,
    ParamBlock,
    build_linear_mpc,
    condense_matrices,
    dare,
    from_linear_mpc,
)
from .torch_layer import torch_eval
from .viz import (
    PALETTES,
    apply_publication_style,
    color_polygons_2d,
    plot_control_law,
    plot_control_surface_3d,
    plot_regions,
    plot_value_surface_3d,
    region_intervals_1d,
    region_polygons_2d,
    save_figure,
)

__all__ = [
    "ABI_VERSION_1_0",
    "PALETTES",
    "REGION_NONE",
    "SOL_HAS_DUALS",
    "SOL_HAS_OUTPUT_MAP",
    "SOL_HAS_PRIMAL_LAWS",
    "SOL_HAS_VALUE_FN",
    "BatchEvalResult",
    "CodegenIndexMode",
    "CodegenReport",
    "CodegenScalar",
    "CudaExplicitTable",
    "CudaIndexMemoryReport",
    "CudaKernelPath",
    "CudaParetoTable",
    "CudaParetoTiming",
    "CudaPrecision",
    "CudaTiming",
    "EmpqpError",
    "ErrorCode",
    "EvalPrecision",
    "EvalStatus",
    "Evaluator",
    "FallbackPolicy",
    "GeneratedC99",
    "LinearMpc",
    "LinearMpcSpec",
    "MpcModelMeta",
    "OnlineSolveResult",
    "OnlineSolver",
    "OnlineStatus",
    "ParamBlock",
    "Problem",
    "ProblemClass",
    "QpLayer",
    "SingleEvalResult",
    "SinkMode",
    "Solution",
    "SolveStats",
    "SolveStatus",
    "VerifyReport",
    "VerifyStatus",
    "abi_version",
    "apply_publication_style",
    "build_linear_mpc",
    "color_polygons_2d",
    "condense_matrices",
    "cuda",
    "dare",
    "from_linear_mpc",
    "is_cuda_available",
    "load_library",
    "mpc",
    "plot_control_law",
    "plot_control_surface_3d",
    "plot_regions",
    "plot_value_surface_3d",
    "region_intervals_1d",
    "region_polygons_2d",
    "save_figure",
    "torch_eval",
    "torch_layer",
    "viz",
]


def __getattr__(name: str):
    if name == "QpLayer":
        return torch_layer._get_qp_layer_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "1.0.0"
