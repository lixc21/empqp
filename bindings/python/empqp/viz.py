"""Vector-grade critical-region, control-surface, and value-function visualization for ``empQP``.

Provides exact Sutherland-Hodgman convex polygon extraction for 1D, 2D, and
arbitrary 2D slices of higher-dimensional ($p > 2$) explicit mpQP/mpLP partitions,
planar adjacency graph coloring, publication-grade 2D/3D vector plotting, and
lazy optional imports of NumPy and Matplotlib so ``import empqp`` remains
zero-dependency in pure-stdlib environments.

Primary entry points
--------------------
- :func:`region_intervals_1d` — Exact 1D intervals ``[(region_id, lo, hi), ...]`` (NumPy only).
- :func:`region_polygons_2d` — Exact CCW convex polygons ``[(region_id, verts_kx2), ...]`` (NumPy only).
- :func:`color_polygons_2d` — Fast $O(K)$ edge-adjacency planar graph coloring (NumPy only).
- :func:`plot_regions` — Publication-grade 1D/2D vector ``PolyCollection`` partition plot with
  planar graph coloring, adaptive dense hairlines, infeasible hatching, polyhedral domain outlines,
  and open/unbounded viewport indicators (with automatic grid fallback above ``max_polygons``).
- :func:`plot_control_law` — Continuous piecewise-affine control-law curve (1D) or heatmap with
  infeasible masking and optional vector region-boundary overlay (2D / slices).
- :func:`plot_control_surface_3d` — Exact vector 3D piecewise-affine control-law surface lifted
  directly from convex polygon vertices (zero grid staircasing) with subtle Lambertian shading,
  crisp ridge seams, and optional 2D critical-region floor projection.
- :func:`plot_value_surface_3d` — Exact vector 3D piecewise-quadratic value-function surface
  $V^*(\\theta)$ with curvature-preserving polygon subdivision, exact 3D switching seam curves,
  and optional 2D critical-region floor projection.
- :func:`apply_publication_style` / :func:`save_figure` — Clean light-mode styling and SVG/PNG export.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Tuple, Union
import warnings
import zlib

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ._ffi import Solution

PathLike = Union[str, Path]
SolutionSource = Union["Solution", str, Path]

_EMPSOL10_MAGIC = b"EMPSOL10"
_EMPSOL10_VERSION = 1
_EMPSOL10_HEADER_SIZE = 80
_EMPSOL10_HEADER_FMT = "<8sIIBBHIIIIQQdQI8s"
_SOL_HAS_PRIMAL_LAWS = 1 << 0
_SOL_HAS_OUTPUT_MAP = 1 << 3


def _require_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "empqp.viz geometry helpers require NumPy; install with `pip install \"empqp[numpy]\"`."
        ) from exc
    return np


def _require_matplotlib() -> Tuple[Any, Any]:
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        from matplotlib.collections import PolyCollection  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            'empqp.viz plotting functions require Matplotlib; install with `pip install "empqp[viz]"`.'
        ) from exc
    return plt, PolyCollection


# =========================================================================
# Official EMPQPSOL 1.0 Geometry Parser (CRC32-Verified, Zero-Copy NumPy)
# =========================================================================


@dataclass(frozen=True)
class _SolGeometry:
    n: int
    m: int
    p: int
    ny: int
    sol_flags: int
    n_regions: int
    n_halfspaces: int
    theta_center: Any  # (p,) float64
    theta_scale: Any  # (p,) float64
    lb_th: Any  # (p,) float64
    ub_th: Any  # (p,) float64
    offsets: Any  # (n_regions + 1,) uint64
    a_reg: Any  # (n_halfspaces, p) float64
    b_reg: Any  # (n_halfspaces,) float64
    cheb_centers: Any  # (n_regions, p) float64


def _parse_empqpsol_geometry_bytes(raw: bytes) -> _SolGeometry:
    np = _require_numpy()
    if len(raw) < _EMPSOL10_HEADER_SIZE:
        raise ValueError(f"Truncated EMPQPSOL file: expected >= {_EMPSOL10_HEADER_SIZE} bytes, got {len(raw)}")
    (
        magic,
        version,
        header_size,
        _status,
        _prob_class,
        sol_flags,
        n,
        m,
        p,
        ny,
        n_regions,
        n_halfspaces,
        _min_rad,
        payload_len,
        stored_crc,
        _reserved,
    ) = struct.unpack_from(_EMPSOL10_HEADER_FMT, raw, 0)

    if magic != _EMPSOL10_MAGIC:
        raise ValueError(f"Invalid EMPQPSOL magic: {magic!r}")
    if version != _EMPSOL10_VERSION or header_size != _EMPSOL10_HEADER_SIZE:
        raise ValueError(f"Unsupported EMPQPSOL version={version}, header_size={header_size}")
    if _reserved != b"\x00" * 8:
        raise ValueError("Invalid EMPQPSOL header: non-zero reserved bytes")
    if (sol_flags & ~0x0F) != 0:
        raise ValueError(f"Invalid EMPQPSOL sol_flags: 0x{sol_flags:04x}")
    if _status > 9:
        raise ValueError(f"Invalid EMPQPSOL status code: {_status}")
    if _prob_class > 6:
        raise ValueError(f"Invalid EMPQPSOL problem_class code: {_prob_class}")
    if n <= 0 or p <= 0:
        raise ValueError(f"Invalid EMPQPSOL dimensions n={n}, p={p}")
    if (sol_flags & 0x08) != 0 and ny == 0:
        raise ValueError("Invalid EMPQPSOL header: output-map flag set with ny=0")
    if not math.isfinite(_min_rad) or _min_rad < 0.0:
        raise ValueError(f"Invalid EMPQPSOL min_norm_radius: {_min_rad}")
    expected_len = _EMPSOL10_HEADER_SIZE + payload_len
    if len(raw) != expected_len:
        raise ValueError(f"EMPQPSOL length mismatch: expected {expected_len}, got {len(raw)}")

    crc = zlib.crc32(raw[:68])
    crc = zlib.crc32(raw[72:], crc) & 0xFFFFFFFF
    if crc != stored_crc:
        raise ValueError(f"EMPQPSOL CRC32 mismatch: stored=0x{stored_crc:08x}, computed=0x{crc:08x}")

    mv = memoryview(raw)
    pos = _EMPSOL10_HEADER_SIZE

    def take_f64(count: int) -> Any:
        nonlocal pos
        nbytes = count * 8
        if pos + nbytes > len(raw):
            raise ValueError("Truncated EMPQPSOL payload")
        arr = np.frombuffer(mv[pos : pos + nbytes], dtype="<f8").copy()
        pos += nbytes
        return arr

    def take_u64(count: int) -> Any:
        nonlocal pos
        nbytes = count * 8
        if pos + nbytes > len(raw):
            raise ValueError("Truncated EMPQPSOL payload")
        arr = np.frombuffer(mv[pos : pos + nbytes], dtype="<u8").copy()
        pos += nbytes
        return arr

    theta_center = take_f64(p)
    theta_scale = take_f64(p)
    offsets = take_u64(n_regions + 1)
    a_reg = take_f64(n_halfspaces * p).reshape(n_halfspaces, p)
    b_reg = take_f64(n_halfspaces)
    cheb_centers = take_f64(n_regions * p).reshape(n_regions, p)

    if int(offsets[0]) != 0 or int(offsets[-1]) != n_halfspaces or not bool(np.all(offsets[1:] >= offsets[:-1])):
        raise ValueError("Corrupt EMPQPSOL CSR halfspace offsets")
    if (
        not bool(np.all(np.isfinite(theta_center)))
        or not bool(np.all(np.isfinite(theta_scale)))
        or not bool(np.all(theta_scale >= 0.0))
        or not bool(np.all(np.isfinite(a_reg)))
        or not bool(np.all(np.isfinite(b_reg)))
        or not bool(np.all(np.isfinite(cheb_centers)))
    ):
        raise ValueError("Corrupt EMPQPSOL geometry: non-finite floats or negative theta_scale")

    lb_th = theta_center - theta_scale
    ub_th = theta_center + theta_scale
    return _SolGeometry(
        n=int(n),
        m=int(m),
        p=int(p),
        ny=int(ny),
        sol_flags=int(sol_flags),
        n_regions=int(n_regions),
        n_halfspaces=int(n_halfspaces),
        theta_center=theta_center,
        theta_scale=theta_scale,
        lb_th=lb_th,
        ub_th=ub_th,
        offsets=offsets,
        a_reg=a_reg,
        b_reg=b_reg,
        cheb_centers=cheb_centers,
    )


def _read_empqpsol_header_bounds(path: Path) -> Tuple[int, int, int, int, int, Any, Any]:
    """Fast header + domain-box read without loading full halfspace arrays."""
    np = _require_numpy()
    with path.open("rb") as fh:
        hdr = fh.read(_EMPSOL10_HEADER_SIZE)
        if len(hdr) < _EMPSOL10_HEADER_SIZE:
            raise ValueError(f"Truncated EMPQPSOL header in {path}")
        (
            magic,
            version,
            header_size,
            _status,
            _prob_class,
            _sol_flags,
            n,
            m,
            p,
            ny,
            n_regions,
            _n_halfspaces,
            _min_rad,
            _payload_len,
            _stored_crc,
            _reserved,
        ) = struct.unpack_from(_EMPSOL10_HEADER_FMT, hdr, 0)
        if (
            magic != _EMPSOL10_MAGIC
            or version != _EMPSOL10_VERSION
            or header_size != _EMPSOL10_HEADER_SIZE
            or _reserved != b"\x00" * 8
            or (_sol_flags & ~0x0F) != 0
            or _status > 9
            or _prob_class > 6
            or n <= 0
            or p <= 0
            or ((_sol_flags & 0x08) != 0 and ny == 0)
            or not math.isfinite(_min_rad)
            or _min_rad < 0.0
        ):
            raise ValueError(f"Invalid EMPQPSOL file header in {path}")
        box_bytes = fh.read(p * 16)
        if len(box_bytes) != p * 16:
            raise ValueError(f"Truncated EMPQPSOL parameter box in {path}")
    tc = np.frombuffer(box_bytes[: p * 8], dtype="<f8").copy()
    ts = np.frombuffer(box_bytes[p * 8 :], dtype="<f8").copy()
    if not bool(np.all(np.isfinite(tc))) or not bool(np.all(np.isfinite(ts))) or not bool(np.all(ts >= 0.0)):
        raise ValueError(f"Corrupt EMPQPSOL parameter box in {path}")
    return int(n), int(m), int(p), int(ny), int(n_regions), tc - ts, tc + ts


def _load_geometry(sol: SolutionSource) -> _SolGeometry:
    """Load exact halfspace geometry from an in-memory :class:`Solution` or ``.empqpsol`` path.

    In-memory :class:`Solution` handles use ``sol.geometry_arrays()`` directly over FFI
    (zero disk I/O, zero temporary files). File paths parse the CRC32-verified ``EMPQPSOL 1.0``
    binary directly.
    """
    if isinstance(sol, (str, Path)):
        raw = Path(sol).read_bytes()
        return _parse_empqpsol_geometry_bytes(raw)
    if not hasattr(sol, "geometry_arrays"):
        raise TypeError(
            f"Expected an empqp.Solution handle or path to an .empqpsol file, got {type(sol).__name__}"
        )
    np = _require_numpy()
    g = sol.geometry_arrays()
    return _SolGeometry(
        n=int(g.n),
        m=int(g.m),
        p=int(g.p),
        ny=int(g.ny),
        sol_flags=int(g.aux_flags),
        n_regions=int(g.n_regions),
        n_halfspaces=int(g.n_halfspaces),
        theta_center=np.asarray(g.theta_center, dtype=np.float64),
        theta_scale=np.asarray(g.theta_scale, dtype=np.float64),
        lb_th=np.asarray(g.lb_th, dtype=np.float64),
        ub_th=np.asarray(g.ub_th, dtype=np.float64),
        offsets=np.asarray(g.offsets, dtype=np.uint64),
        a_reg=np.asarray(g.a_reg, dtype=np.float64),
        b_reg=np.asarray(g.b_reg, dtype=np.float64),
        cheb_centers=np.asarray(g.cheb_centers, dtype=np.float64),
    )


def _open_solution_handle(sol: SolutionSource) -> Tuple["Solution", bool]:
    """Return ``(solution_handle, should_close)``."""
    if isinstance(sol, (str, Path)):
        from ._ffi import Solution as SolCls

        return SolCls.load(sol), True
    return sol, False


# =========================================================================
# Slice Parameter & Bounds Validation
# =========================================================================


def _validate_dims(dims: Sequence[int], p: int) -> Tuple[int, int]:
    if p < 2:
        raise ValueError(f"2D slice requires parameter dimension p >= 2, got p={p}")
    try:
        items = list(dims)
    except TypeError as exc:
        raise TypeError("`dims` must be a 2-element sequence of distinct dimension indices") from exc
    if len(items) != 2:
        raise ValueError(f"`dims` must have exactly 2 indices, got {len(items)}: {items!r}")
    d0, d1 = items[0], items[1]
    if isinstance(d0, bool) or isinstance(d1, bool) or not isinstance(d0, int) or not isinstance(d1, int):
        raise TypeError(f"`dims` entries must be integers, got ({type(d0).__name__}, {type(d1).__name__})")
    if not (0 <= d0 < p) or not (0 <= d1 < p):
        raise ValueError(f"`dims` indices ({d0}, {d1}) out of range for p={p}")
    if d0 == d1:
        raise ValueError(f"`dims` indices must be distinct, got ({d0}, {d1})")
    return int(d0), int(d1)


def _has_complete_fixed(
    p: int,
    slice_dims: Tuple[int, ...],
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]],
) -> bool:
    if p <= len(slice_dims):
        return True
    if fixed is None:
        return False
    if isinstance(fixed, Mapping):
        slice_set = set(slice_dims)
        return all((j in fixed) for j in range(p) if j not in slice_set)
    return True


def _resolve_fixed_values(
    p: int,
    slice_dims: Tuple[int, ...],
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]],
    lb_th: Optional[Any],
    ub_th: Optional[Any],
) -> dict[int, float]:
    """Resolve values for all non-slice coordinates ``j not in slice_dims``.

    Default for omitted coordinates is ``0.0`` when ``0.0`` lies in ``[lb_th[j], ub_th[j]]``,
    otherwise the parameter-box midpoint ``0.5 * (lb_th[j] + ub_th[j])``.
    """
    np = _require_numpy()
    slice_set = set(slice_dims)

    def _default_for(j: int) -> float:
        if lb_th is None or ub_th is None:
            raise ValueError(
                f"Parameter-box bounds unavailable for non-slice dimension {j}; pass explicit `fixed` values."
            )
        lo = float(lb_th[j])
        hi = float(ub_th[j])
        return 0.0 if (lo <= 0.0 <= hi) else 0.5 * (lo + hi)

    if fixed is None:
        return {j: _default_for(j) for j in range(p) if j not in slice_set}

    if isinstance(fixed, Mapping):
        out: dict[int, float] = {}
        for k, v in fixed.items():
            if isinstance(k, bool) or not isinstance(k, int):
                raise TypeError(f"`fixed` key must be an int dimension index, got {k!r}")
            if not (0 <= k < p):
                raise ValueError(f"`fixed` index {k} out of range for p={p}")
            if k in slice_set:
                raise ValueError(
                    f"`fixed` specifies index {k}, which is already one of the active slice `dims` {slice_dims}"
                )
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"`fixed[{k}]` must be finite, got {v!r}")
            out[k] = fv
        for j in range(p):
            if j not in slice_set and j not in out:
                out[j] = _default_for(j)
        return out

    arr = np.asarray(fixed, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != p:
        raise ValueError(
            f"`fixed` as a vector must have length p={p}, got shape {arr.shape} "
            f"(or pass a dict like {{dim_idx: value}})"
        )
    out = {}
    for j in range(p):
        if j in slice_set:
            continue
        fv = float(arr[j])
        if not math.isfinite(fv):
            raise ValueError(f"`fixed[{j}]` must be finite, got {arr[j]!r}")
        out[j] = fv
    return out


def _resolve_2d_slice_context(
    sol: SolutionSource,
    p: int,
    n_regions: int,
    d0: int,
    d1: int,
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]],
    bounds: Optional[Any],
    lb_th: Optional[Any],
    ub_th: Optional[Any],
    geom_opt: Optional[_SolGeometry],
) -> Tuple[Tuple[float, float], Tuple[float, float], dict[int, float], Optional[_SolGeometry]]:
    """Validate ``bounds`` up front and resolve real parameter-box bounds without ever forging zeros."""
    # 1. Validate explicit bounds first so invalid formats raise ValueError immediately.
    if bounds is not None:
        xb, yb = _resolve_bounds_2d(bounds, None, None, d0, d1)
    else:
        xb = yb = None  # type: ignore[assignment]

    need_box = (bounds is None) or (not _has_complete_fixed(p, (d0, d1), fixed))
    if need_box and (lb_th is None or ub_th is None):
        if isinstance(sol, (str, Path)):
            _, _, _, _, _, lb_th, ub_th = _read_empqpsol_header_bounds(Path(sol))
        elif hasattr(sol, "domain_normalization"):
            np = _require_numpy()
            tc, ts, _ = sol.domain_normalization()
            tc_arr = np.asarray(tc, dtype=np.float64)
            ts_arr = np.asarray(ts, dtype=np.float64)
            lb_th, ub_th = tc_arr - ts_arr, tc_arr + ts_arr
        elif n_regions <= 50_000:
            geom_opt = _load_geometry(sol)
            lb_th, ub_th = geom_opt.lb_th, geom_opt.ub_th
        elif bounds is None:
            raise ValueError(
                f"Solution has {n_regions} regions (> 50,000) and no explicit `bounds`; "
                f"pass `bounds=((x_min, x_max), (y_min, y_max))`."
            )
        else:
            raise ValueError(
                f"Solution has {n_regions} regions (> 50,000) with p={p} > 2; "
                f"pass explicit `fixed` values for all non-slice dimensions."
            )

    fixed_map = _resolve_fixed_values(p, (d0, d1), fixed, lb_th, ub_th)
    if bounds is None:
        xb, yb = _resolve_bounds_2d(None, lb_th, ub_th, d0, d1)
    assert xb is not None and yb is not None
    return xb, yb, fixed_map, geom_opt


def _resolve_bounds_2d(
    bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
    lb_th: Optional[Any],
    ub_th: Optional[Any],
    d0: int,
    d1: int,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if bounds is None:
        if lb_th is None or ub_th is None:
            raise ValueError(
                "`bounds=((x_min, x_max), (y_min, y_max))` is required when parameter box bounds are unavailable"
            )
        x0, x1 = float(lb_th[d0]), float(ub_th[d0])
        y0, y1 = float(lb_th[d1]), float(ub_th[d1])
    else:
        try:
            b_list = list(bounds)
            if len(b_list) != 2:
                raise ValueError
            (x0, x1), (y0, y1) = (float(b_list[0][0]), float(b_list[0][1])), (
                float(b_list[1][0]),
                float(b_list[1][1]),
            )
        except Exception as exc:
            raise ValueError(
                "`bounds` for 2D plotting must be `((x_min, x_max), (y_min, y_max))`"
            ) from exc

    for name, lo, hi in (("x", x0, x1), ("y", y0, y1)):
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"`bounds` {name}-limits must be finite, got ({lo}, {hi})")
        if lo >= hi:
            raise ValueError(
                f"Cannot plot along degenerate {name}-range ({lo}, {hi}); lower bound must be strictly less than upper bound"
            )
    return (x0, x1), (y0, y1)


def _resolve_bounds_1d(
    bounds: Optional[Tuple[float, float]],
    lb_th: Any,
    ub_th: Any,
) -> Tuple[float, float]:
    if bounds is None:
        lo, hi = float(lb_th[0]), float(ub_th[0])
    else:
        try:
            b_list = list(bounds)
            if len(b_list) != 2:
                raise ValueError
            lo, hi = float(b_list[0]), float(b_list[1])
        except Exception as exc:
            raise ValueError("`bounds` for 1D plotting must be `(x_min, x_max)`") from exc
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        raise ValueError(f"Invalid 1D bounds ({lo}, {hi}); expected finite lo < hi")
    return lo, hi


# =========================================================================
# Exact 1D Interval & 2D Sutherland-Hodgman Convex Polygon Geometry
# =========================================================================


def _polygon_area_and_centroid(verts: Any) -> Tuple[float, float, float]:
    """Compute signed area and centroid ``(area, cx, cy)`` of a CCW polygon ``(k, 2)``."""
    x = verts[:, 0]
    y = verts[:, 1]
    x_next = x.take(range(1, len(x) + 1), mode="wrap")
    y_next = y.take(range(1, len(y) + 1), mode="wrap")
    cross = x * y_next - x_next * y
    area2 = float(cross.sum())
    area = 0.5 * area2
    if abs(area2) <= 1e-30:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(((x + x_next) * cross).sum()) / (3.0 * area2)
    cy = float(((y + y_next) * cross).sum()) / (3.0 * area2)
    return area, cx, cy


def _seg_starts_and_rows(offs: Any, lens: Any) -> Tuple[Any, Any]:
    """Build compacted segment start offsets and flat source row indices for ``reduceat``."""
    np = _require_numpy()
    seg_starts = np.empty(offs.size, dtype=np.intp)
    seg_starts[0] = 0
    if offs.size > 1:
        np.cumsum(lens[:-1], out=seg_starts[1:])
    tot = int(lens.sum())
    row_idx = np.repeat(offs - seg_starts, lens) + np.arange(tot, dtype=np.intp)
    return seg_starts, row_idx


def _extract_intervals_1d_from_geom(
    geom: _SolGeometry,
    bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[list[Tuple[int, float, float]], Tuple[float, float]]:
    np = _require_numpy()
    if geom.p != 1:
        raise ValueError(f"`region_intervals_1d` requires p == 1, got p={geom.p}")
    dom_lo, dom_hi = _resolve_bounds_1d(bounds, geom.lb_th, geom.ub_th)
    span = dom_hi - dom_lo
    min_len = 1e-12 * span
    rhs_scale = max(1e-30, span, abs(dom_lo), abs(dom_hi))
    if geom.n_regions == 0:
        return [], (dom_lo, dom_hi)

    offs = geom.offsets[:-1].astype(np.intp, copy=False)
    ends = geom.offsets[1:].astype(np.intp, copy=False)
    lens = ends - offs
    a = geom.a_reg[:, 0]
    b = geom.b_reg

    degen = np.abs(a) <= 1e-14
    dead_row = degen & (b < -1e-9 * rhs_scale)
    pref = np.empty(dead_row.size + 1, dtype=np.int64)
    pref[0] = 0
    np.cumsum(dead_row, out=pref[1:])
    alive = (pref[ends] - pref[offs]) == 0

    lo_arr = np.full(geom.n_regions, dom_lo, dtype=np.float64)
    hi_arr = np.full(geom.n_regions, dom_hi, dtype=np.float64)

    nonempty = lens > 0
    if np.any(nonempty):
        pos = (~degen) & (a > 0.0)
        neg = (~degen) & (a < 0.0)
        ratios = b / np.where(pos | neg, a, 1.0)
        ub_rows = np.where(pos, ratios, dom_hi)
        lb_rows = np.where(neg, ratios, dom_lo)
        if np.all(nonempty):
            hi_arr = np.minimum(hi_arr, np.minimum.reduceat(ub_rows, offs))
            lo_arr = np.maximum(lo_arr, np.maximum.reduceat(lb_rows, offs))
        else:
            seg_starts, row_idx = _seg_starts_and_rows(offs[nonempty], lens[nonempty])
            hi_arr[nonempty] = np.minimum(dom_hi, np.minimum.reduceat(ub_rows[row_idx], seg_starts))
            lo_arr[nonempty] = np.maximum(dom_lo, np.maximum.reduceat(lb_rows[row_idx], seg_starts))

    rids = np.nonzero(alive & ((hi_arr - lo_arr) > min_len))[0]
    if rids.size == 0:
        return [], (dom_lo, dom_hi)
    order = np.argsort(0.5 * (lo_arr[rids] + hi_arr[rids]), kind="mergesort")
    r_ord = rids[order]
    return [
        (int(r), float(lo), float(hi))
        for r, lo, hi in zip(r_ord.tolist(), lo_arr[r_ord].tolist(), hi_arr[r_ord].tolist())
    ], (dom_lo, dom_hi)


def region_intervals_1d(
    sol: SolutionSource,
    *,
    bounds: Optional[Tuple[float, float]] = None,
    max_regions: int = 5000,
) -> list[Tuple[int, float, float]]:
    """Extract exact non-empty 1D intervals ``[(region_id, lo, hi), ...]`` for a ``p == 1`` solution.

    Pure NumPy (does not require Matplotlib). Sorted in ascending interval order.
    """
    _require_numpy()
    if max_regions <= 0:
        raise ValueError(f"`max_regions` must be positive, got {max_regions}")
    geom = _load_geometry(sol)
    if geom.p != 1:
        raise ValueError(f"`region_intervals_1d` requires p == 1, got p={geom.p}")
    if geom.n_regions > max_regions:
        raise ValueError(
            f"Solution has {geom.n_regions} regions > max_regions={max_regions}; "
            f"increase `max_regions` if you want to extract all 1D intervals."
        )
    intervals, _ = _extract_intervals_1d_from_geom(geom, bounds=bounds)
    return intervals


def _fbbt_cull_2d_slice(
    alive_rids: Any,
    offs: Any,
    ends: Any,
    ax: Any,
    ay: Any,
    rhs_eff: Any,
    norm2d: Any,
    degen: Any,
    n_regions: int,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    clip_eps: float,
) -> Any:
    """Sound compacting 2D Gauss-Seidel FBBT relaxation to cull empty slice regions."""
    np = _require_numpy()
    c_offs = offs[alive_rids]
    c_lens = ends[alive_rids] - c_offs
    nonempty = c_lens > 0
    empty_rids = alive_rids[~nonempty]
    c_rids, c_offs, c_lens = alive_rids[nonempty], c_offs[nonempty], c_lens[nonempty]
    if c_rids.size < 64:
        return alive_rids

    if c_rids.size == n_regions and int(c_lens.sum()) == ax.size:
        r_ax, r_ay, r_rhs, r_n2, r_deg, seg_starts = ax, ay, rhs_eff, norm2d, degen, c_offs
    else:
        seg_starts, ri = _seg_starts_and_rows(c_offs, c_lens)
        r_ax, r_ay, r_rhs, r_n2, r_deg = ax[ri], ay[ri], rhs_eff[ri], norm2d[ri], degen[ri]

    with np.errstate(over="ignore", invalid="ignore"):
        inv_n = np.where(r_deg, 0.0, 1.0 / np.where(r_deg, 1.0, r_n2))
        ux, uy, ud = r_ax * inv_n, r_ay * inv_n, r_rhs * inv_n
    slack = 4.0 * clip_eps
    # Bound inputs well below f64_max / 1e6 so (ud - u*box + slack) * inv_u can never overflow or warn.
    if (
        not (bool(np.all(np.isfinite(ux))) and bool(np.all(np.isfinite(uy))) and bool(np.all(np.isfinite(ud))))
        or float(np.max(np.abs(ud))) > 1e290
        or max(abs(x0), abs(x1), abs(y0), abs(y1), slack) > 1e290
    ):
        return alive_rids

    act = ~r_deg
    px, nx_m = act & (ux > 1e-6), act & (ux < -1e-6)
    py, ny_m = act & (uy > 1e-6), act & (uy < -1e-6)
    inv_ux = np.where(px | nx_m, 1.0 / np.where(px | nx_m, ux, 1.0), 0.0)
    inv_uy = np.where(py | ny_m, 1.0 / np.where(py | ny_m, uy, 1.0), 0.0)

    rx0 = np.full(c_rids.size, x0, dtype=np.float64)
    rx1 = np.full(c_rids.size, x1, dtype=np.float64)
    ry0 = np.full(c_rids.size, y0, dtype=np.float64)
    ry1 = np.full(c_rids.size, y1, dtype=np.float64)
    reg_of: Optional[Any] = None

    for rnd in range(4):
        nr = c_rids.size
        if nr < 64:
            break
        uy_min = (
            np.minimum(uy * y0, uy * y1)
            if rnd == 0
            else np.minimum(uy * ry0[reg_of], uy * ry1[reg_of])
        )
        rhs_x = ud - uy_min + slack
        if not bool(np.all(np.isfinite(rhs_x))):
            return alive_rids
        vx = rhs_x * inv_ux
        if not bool(np.all(np.isfinite(vx))):
            return alive_rids
        rx1 = np.minimum(rx1, np.minimum.reduceat(np.where(px, vx, np.inf), seg_starts))
        rx0 = np.maximum(rx0, np.maximum.reduceat(np.where(nx_m, vx, -np.inf), seg_starts))

        if reg_of is None:
            reg_of = np.repeat(np.arange(nr, dtype=np.intp), c_lens)
        ux_min = np.minimum(ux * rx0[reg_of], ux * rx1[reg_of])
        rhs_y = ud - ux_min + slack
        if not bool(np.all(np.isfinite(rhs_y))):
            return alive_rids
        vy = rhs_y * inv_uy
        if not bool(np.all(np.isfinite(vy))):
            return alive_rids
        ry1 = np.minimum(ry1, np.minimum.reduceat(np.where(py, vy, np.inf), seg_starts))
        ry0 = np.maximum(ry0, np.maximum.reduceat(np.where(ny_m, vy, -np.inf), seg_starts))

        bad = act & ((ux_min + np.minimum(uy * ry0[reg_of], uy * ry1[reg_of]) - ud) > slack)
        pbad = np.empty(bad.size + 1, dtype=np.int64)
        pbad[0] = 0
        np.cumsum(bad, out=pbad[1:])
        keep = (
            (rx0 <= rx1 + slack)
            & (ry0 <= ry1 + slack)
            & ((pbad[seg_starts + c_lens] - pbad[seg_starts]) == 0)
        )
        nk = int(keep.sum())
        if nk == 0:
            c_rids = np.empty(0, dtype=np.intp)
            break
        if nk == nr:
            break
        c_rids = c_rids[keep]
        if nk < 64 or rnd == 3:
            break
        kr = keep[reg_of]
        c_lens = c_lens[keep]
        rx0, rx1, ry0, ry1 = rx0[keep], rx1[keep], ry0[keep], ry1[keep]
        ux, uy, ud, act = ux[kr], uy[kr], ud[kr], act[kr]
        px, nx_m, py, ny_m = px[kr], nx_m[kr], py[kr], ny_m[kr]
        inv_ux, inv_uy = inv_ux[kr], inv_uy[kr]
        seg_starts = np.empty(nk, dtype=np.intp)
        seg_starts[0] = 0
        if nk > 1:
            np.cumsum(c_lens[:-1], out=seg_starts[1:])
        reg_of = np.repeat(np.arange(nk, dtype=np.intp), c_lens)

    return np.sort(np.concatenate([empty_rids, c_rids])) if empty_rids.size > 0 else c_rids


def _clip_poly_2d_halfplane(
    poly: list[Tuple[float, float]],
    a_x: float,
    a_y: float,
    rhs: float,
    clip_eps: float,
) -> list[Tuple[float, float]]:
    """Sutherland-Hodgman clip of a 2D convex polygon by ``a_x * x + a_y * y <= rhs``."""
    out: list[Tuple[float, float]] = []
    prev_x, prev_y = poly[-1]
    dp = a_x * prev_x + a_y * prev_y - rhs
    prev_in = dp <= clip_eps
    for curr_x, curr_y in poly:
        dc = a_x * curr_x + a_y * curr_y - rhs
        curr_in = dc <= clip_eps
        if curr_in != prev_in:
            denom = dp - dc
            if abs(denom) <= 1e-30:
                out.append((prev_x, prev_y))
            else:
                t = dp / denom
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                out.append((prev_x + t * (curr_x - prev_x), prev_y + t * (curr_y - prev_y)))
        if curr_in:
            out.append((curr_x, curr_y))
        prev_x, prev_y, dp, prev_in = curr_x, curr_y, dc, curr_in
    return out


def _extract_polygons_2d_from_geom(
    geom: _SolGeometry,
    dims: Tuple[int, int],
    fixed_map: dict[int, float],
    xb: Tuple[float, float],
    yb: Tuple[float, float],
) -> list[Tuple[int, "NDArray[np.float64]"]]:
    np = _require_numpy()
    if geom.n_regions == 0:
        return []
    d0, d1 = dims
    (x0, x1), (y0, y1) = xb, yb
    span_2d = max(x1 - x0, y1 - y0)
    coord_scale = max(span_2d, abs(x0), abs(x1), abs(y0), abs(y1))
    clip_eps = 1e-12 * coord_scale
    dedup_tol2 = (1e-11 * span_2d) ** 2
    min_area = 1e-14 * (x1 - x0) * (y1 - y0)
    fixed_scale = max([1e-30, coord_scale] + [abs(v) for v in fixed_map.values()])

    a_reg = geom.a_reg
    # Vectorized pre-substitution of non-zero fixed coordinates without copying zero columns.
    if geom.p > 2 and fixed_map:
        nz_fixed = [(int(j), float(v)) for j, v in sorted(fixed_map.items()) if v != 0.0]
        if nz_fixed:
            rhs_eff = geom.b_reg.copy()
            for j, v in nz_fixed:
                rhs_eff -= a_reg[:, j] * v
        else:
            rhs_eff = geom.b_reg
    else:
        rhs_eff = geom.b_reg

    ax = a_reg[:, d0]
    ay = a_reg[:, d1]
    norm2d = np.hypot(ax, ay)
    if geom.p == 2:
        row_norms = np.maximum(norm2d, 1e-30)
    else:
        ss = ax * ax + ay * ay
        for j in range(geom.p):
            if j != d0 and j != d1:
                col = a_reg[:, j]
                ss += col * col
        row_norms = np.maximum(np.sqrt(ss), 1e-30)

    degen = norm2d <= 1e-14 * row_norms
    dead_row = degen & (rhs_eff < -1e-9 * row_norms * fixed_scale)
    min_box = np.minimum(ax * x0, ax * x1) + np.minimum(ay * y0, ay * y1)
    dead_row |= (~degen) & ((min_box - rhs_eff) > 2.0 * clip_eps * norm2d)

    offs = geom.offsets[:-1].astype(np.intp, copy=False)
    ends = geom.offsets[1:].astype(np.intp, copy=False)
    pref = np.empty(dead_row.size + 1, dtype=np.int64)
    pref[0] = 0
    np.cumsum(dead_row, out=pref[1:])
    alive_rids = np.nonzero((pref[ends] - pref[offs]) == 0)[0]
    if alive_rids.size == 0:
        return []

    is_zoomed = (
        x0 > float(geom.lb_th[d0]) + clip_eps
        or x1 < float(geom.ub_th[d0]) - clip_eps
        or y0 > float(geom.lb_th[d1]) + clip_eps
        or y1 < float(geom.ub_th[d1]) - clip_eps
    )
    if alive_rids.size >= 128 and (geom.p > 2 or is_zoomed):
        alive_rids = _fbbt_cull_2d_slice(
            alive_rids,
            offs,
            ends,
            ax,
            ay,
            rhs_eff,
            norm2d,
            degen,
            geom.n_regions,
            x0,
            x1,
            y0,
            y1,
            clip_eps,
        )
        if alive_rids.size == 0:
            return []

    # Compact only surviving regions' halfspaces, drop box-redundant rows, and normalize once.
    a_offs = offs[alive_rids]
    a_lens = ends[alive_rids] - a_offs
    tot_a = int(a_lens.sum())
    if tot_a > 0:
        if alive_rids.size == geom.n_regions and tot_a == ax.size:
            a_starts = a_offs
            s_ax, s_ay, s_rhs, s_n2, s_deg = ax, ay, rhs_eff, norm2d, degen
        else:
            a_starts, row_idx = _seg_starts_and_rows(a_offs, a_lens)
            s_ax, s_ay, s_rhs, s_n2, s_deg = (
                ax[row_idx],
                ay[row_idx],
                rhs_eff[row_idx],
                norm2d[row_idx],
                degen[row_idx],
            )
        s_max = np.maximum(s_ax * x0, s_ax * x1) + np.maximum(s_ay * y0, s_ay * y1)
        s_keep = (~s_deg) & ((s_max - s_rhs) > -2.0 * clip_eps * s_n2)
        s_inv = np.where(s_keep, 1.0 / np.where(s_keep, s_n2, 1.0), 0.0)
        ux_l, uy_l, ud_l = (s_ax * s_inv).tolist(), (s_ay * s_inv).tolist(), (s_rhs * s_inv).tolist()
        keep_l, starts_l, lens_l = s_keep.tolist(), a_starts.tolist(), a_lens.tolist()
    else:
        ux_l = uy_l = ud_l = keep_l = []
        starts_l = [0] * int(alive_rids.size)
        lens_l = [0] * int(alive_rids.size)

    init_box: list[Tuple[float, float]] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    polygons: list[Tuple[int, Any]] = []
    for idx_r, r in enumerate(alive_rids.tolist()):
        poly = init_box
        s = starts_l[idx_r]
        for k in range(s, s + lens_l[idx_r]):
            if not keep_l[k]:
                continue
            poly = _clip_poly_2d_halfplane(poly, ux_l[k], uy_l[k], ud_l[k], clip_eps)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue

        # Deduplicate near-coincident consecutive vertices (including wrap-around)
        cleaned: list[Tuple[float, float]] = [poly[0]]
        lx, ly = poly[0]
        for vx, vy in poly[1:]:
            dx = vx - lx
            dy = vy - ly
            if dx * dx + dy * dy > dedup_tol2:
                cleaned.append((vx, vy))
                lx, ly = vx, vy
        if len(cleaned) >= 2:
            dx = cleaned[0][0] - cleaned[-1][0]
            dy = cleaned[0][1] - cleaned[-1][1]
            if dx * dx + dy * dy <= dedup_tol2:
                cleaned.pop()
        if len(cleaned) < 3:
            continue

        px, py = cleaned[-1]
        area2 = 0.0
        for cx, cy in cleaned:
            area2 += px * cy - cx * py
            px, py = cx, cy
        if 0.5 * area2 >= min_area:
            polygons.append((int(r), np.asarray(cleaned, dtype=np.float64)))

    return polygons


def region_polygons_2d(
    sol: SolutionSource,
    dims: Tuple[int, int] = (0, 1),
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]] = None,
    bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    max_regions: int = 25000,
) -> list[Tuple[int, "NDArray[np.float64]"]]:
    """Extract exact CCW convex 2D polygons ``[(region_id, verts_kx2), ...]`` for a solution or 2D slice.

    Pure NumPy (does not require Matplotlib). Uses exact Sutherland-Hodgman half-plane
    clipping against each region's minimal H-representation ``A_r theta <= b_r`` with
    all non-slice dimensions substituted by ``fixed`` (defaulting to ``0.0`` when inside
    the parameter box, else box midpoint).
    """
    _require_numpy()
    if max_regions <= 0:
        raise ValueError(f"`max_regions` must be positive, got {max_regions}")
    geom = _load_geometry(sol)
    d0, d1 = _validate_dims(dims, geom.p)
    if geom.n_regions > max_regions:
        raise ValueError(
            f"Solution has {geom.n_regions} regions > max_regions={max_regions}; "
            f"increase `max_regions` or use `plot_regions` grid fallback."
        )
    fixed_map = _resolve_fixed_values(geom.p, (d0, d1), fixed, geom.lb_th, geom.ub_th)
    xb, yb = _resolve_bounds_2d(bounds, geom.lb_th, geom.ub_th, d0, d1)
    return _extract_polygons_2d_from_geom(geom, (d0, d1), fixed_map, xb, yb)


# =========================================================================
# Curated Palettes & O(K) Planar Adjacency Graph Coloring
# =========================================================================

_NORDIC_PALETTE: Tuple[str, ...] = (
    "#73A8D8",  # luminous sky blue
    "#6EC4B4",  # crisp mint teal
    "#A49FD6",  # soft periwinkle lavender
    "#F3D37A",  # warm butter yellow
    "#F2A184",  # soft apricot coral
    "#9FD8F0",  # airy ice blue
    "#EBA8C0",  # rose petal blush
    "#A9D49A",  # fresh celadon green
)

_OCEAN_PALETTE: Tuple[str, ...] = (
    "#4E89AE",  # deep coastal blue
    "#73A9C2",  # steel glacier
    "#9CC5D8",  # pale fjord blue
    "#C4DFE6",  # frost ice
    "#66B2A0",  # seafoam jade
    "#95CFC2",  # lagoon mint
    "#D9E8D4",  # mist sage
    "#E9DFC3",  # pale limestone sand
)

_VIK_SOFT_STOPS: Tuple[str, ...] = (
    "#3B6998",
    "#7DA7CA",
    "#D6E4EE",
    "#F6F4EF",
    "#EBC7B2",
    "#D98A6C",
    "#B85545",
)

PALETTES: dict[str, Tuple[str, ...]] = {
    # Paul Tol SRON Light — luminous, crisp, colorblind-safe publication standard
    "tol_light": (
        "#77AADD",  # clear sky
        "#99DDFF",  # light cyan
        "#44BB99",  # crisp mint
        "#97CC7E",  # fresh botanical green
        "#F2DD80",  # luminous butter yellow
        "#EE8E6E",  # warm peach coral
        "#F5A8BC",  # soft rose pink
        "#ABA8D6",  # cool periwinkle
    ),
    # Swiss / architectural airy palette (zero muddy brown)
    "nordic": _NORDIC_PALETTE,
    # Restrained coastal blue-teal-sand palette tailored for ultra-dense partitions
    "ocean": _OCEAN_PALETTE,
    # Colorblind-safe Okabe-Ito refined for light-mode polygons
    "okabe": (
        "#6FAED9",  # sky blue
        "#F2B679",  # soft orange
        "#69C2A3",  # bluish green
        "#ECE07E",  # muted yellow
        "#7C97CF",  # slate indigo
        "#E69074",  # soft vermilion
        "#D89EC8",  # reddish purple
        "#B4C2CF",  # cool silver mist
    ),
    # Backward-compatible aliases
    "paper": _NORDIC_PALETTE,
    "mineral": _OCEAN_PALETTE,
}


def color_polygons_2d(
    polygons: Sequence[Tuple[int, Any]],
    *,
    n_colors: int = 8,
) -> list[int]:
    """Assign color indices ``0..C-1`` to 2D polygons so edge-adjacent regions receive distinct colors.

    Shifts coordinates to the bounding-box origin (offset-invariant), buckets edges by continuous
    periodic normal angle ``theta in [0, pi)`` and offset with neighbor-bucket lookup + exact
    collinearity/overlap confirmation (handling both full shared edges and collinear T-junctions
    without boundary cliffs), then runs DSATUR greedy graph coloring. Pure NumPy / stdlib.
    """
    np = _require_numpy()
    k_polys = len(polygons)
    if n_colors <= 0:
        raise ValueError(f"`n_colors` must be positive, got {n_colors}")
    if k_polys == 0:
        return []

    arrs: list[Any] = []
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for _, verts in polygons:
        v = np.asarray(verts, dtype=np.float64)
        if v.size == 0:
            arrs.append(v)
            continue
        if v.ndim != 2 or v.shape[1] != 2 or not bool(np.all(np.isfinite(v))):
            raise ValueError("Polygon vertices must be finite 2D arrays of shape (k, 2)")
        arrs.append(v)
        x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
        y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
        xmin = min(xmin, x0)
        xmax = max(xmax, x1)
        ymin = min(ymin, y0)
        ymax = max(ymax, y1)
    if k_polys == 1 or not math.isfinite(xmin):
        return [0] * k_polys

    x_mid = 0.5 * xmin + 0.5 * xmax
    y_mid = 0.5 * ymin + 0.5 * ymax
    half_span = max(0.5 * xmax - 0.5 * xmin, 0.5 * ymax - 0.5 * ymin)
    if half_span <= 1e-300 or not math.isfinite(half_span):
        return [0] * k_polys
    span = 2.0
    n_ang = 31_416  # ~1e-4 rad per angle bin over [0, pi)
    ang_step = math.pi / n_ang
    dist_step = 2e-4 * span
    col_tol = 1e-5 * span
    overlap_eps = 1e-5 * span

    # Edge record: (t0, t1, rx0, ry0, rx1, ry1, nx, ny, ux, uy, elen, p_idx)
    buckets: dict[Tuple[int, int], list[Tuple[float, float, float, float, float, float, float, float, float, float, float, int]]] = {}
    for p_idx, v in enumerate(arrs):
        nv = v.shape[0]
        if nv < 2:
            continue
        xs = ((v[:, 0] - x_mid) / half_span).tolist()
        ys = ((v[:, 1] - y_mid) / half_span).tolist()
        for e in range(nv):
            rx0, ry0 = xs[e], ys[e]
            rx1, ry1 = xs[(e + 1) % nv], ys[(e + 1) % nv]
            dx, dy = rx1 - rx0, ry1 - ry0
            elen = math.hypot(dx, dy)
            if elen <= 1e-12 * span:
                continue
            ux, uy = dx / elen, dy / elen
            theta = math.atan2(ux, -uy) % math.pi
            nx, ny = math.cos(theta), math.sin(theta)
            d_val = nx * rx0 + ny * ry0
            tx, ty = -ny, nx
            t0 = tx * rx0 + ty * ry0
            t1 = tx * rx1 + ty * ry1
            if t0 > t1:
                t0, t1 = t1, t0
            ab = int(math.floor(theta / ang_step)) % n_ang
            db = int(math.floor(d_val / dist_step))
            buckets.setdefault((ab, db), []).append((t0, t1, rx0, ry0, rx1, ry1, nx, ny, ux, uy, elen, p_idx))

    adj: list[set[int]] = [set() for _ in range(k_polys)]

    def _maybe_link(
        e1: Tuple[float, float, float, float, float, float, float, float, float, float, float, int],
        e2: Tuple[float, float, float, float, float, float, float, float, float, float, float, int],
    ) -> None:
        pi, pj = e1[11], e2[11]
        if pi == pj or pj in adj[pi]:
            return
        if abs(e1[6] * e2[7] - e1[7] * e2[6]) > 2e-4:
            return
        nx1, ny1, a0x, a0y = e1[6], e1[7], e1[2], e1[3]
        b0x, b0y, b1x, b1y = e2[2], e2[3], e2[4], e2[5]
        if (
            abs(nx1 * (b0x - a0x) + ny1 * (b0y - a0y)) > col_tol
            or abs(nx1 * (b1x - a0x) + ny1 * (b1y - a0y)) > col_tol
        ):
            return
        ux1, uy1, len1 = e1[8], e1[9], e1[10]
        s0 = (b0x - a0x) * ux1 + (b0y - a0y) * uy1
        s1 = (b1x - a0x) * ux1 + (b1y - a0y) * uy1
        if s0 > s1:
            s0, s1 = s1, s0
        if min(len1, s1) - max(0.0, s0) > overlap_eps:
            adj[pi].add(pj)
            adj[pj].add(pi)

    for (ab, db), segs in buckets.items():
        m_s = len(segs)
        if m_s > 2:
            segs.sort(key=lambda item: item[0])
        for i in range(m_s):
            ei = segs[i]
            t1_i = ei[1]
            for j in range(i + 1, m_s):
                ej = segs[j]
                if ej[0] >= t1_i - overlap_eps:
                    break
                _maybe_link(ei, ej)

        neigh_keys: list[Tuple[int, int]] = [(ab, db + 1)]
        if ab + 1 < n_ang:
            neigh_keys.extend(((ab + 1, db - 1), (ab + 1, db), (ab + 1, db + 1)))
        else:
            neigh_keys.extend(((0, -db - 2), (0, -db - 1), (0, -db), (0, -db + 1)))
        for nkey in neigh_keys:
            other = buckets.get(nkey)
            if other is None:
                continue
            for ei in segs:
                for ej in other:
                    _maybe_link(ei, ej)

    import heapq

    colors = [-1] * k_polys
    neigh_colors: list[set[int]] = [set() for _ in range(k_polys)]
    deg = [len(a) for a in adj]
    usage = [0] * n_colors
    heap: list[Tuple[int, int, int]] = [(0, -deg[i], i) for i in range(k_polys)]
    heapq.heapify(heap)

    colored_count = 0
    while heap and colored_count < k_polys:
        neg_sat, _, u = heapq.heappop(heap)
        if colors[u] != -1 or -neg_sat != len(neigh_colors[u]):
            continue
        used = neigh_colors[u]
        best_c = -1
        best_use = 10**9
        for c in range(n_colors):
            if c not in used and usage[c] < best_use:
                best_use = usage[c]
                best_c = c
        if best_c == -1:
            best_c = int(min(range(n_colors), key=lambda c: (sum(1 for w in adj[u] if colors[w] == c), usage[c])))
        colors[u] = best_c
        usage[best_c] += 1
        colored_count += 1
        for w in adj[u]:
            if colors[w] == -1 and best_c not in neigh_colors[w]:
                neigh_colors[w].add(best_c)
                heapq.heappush(heap, (-len(neigh_colors[w]), -deg[w], w))

    return colors


# =========================================================================
# Publication Styling, Color Resolution, & Export Helpers
# =========================================================================


def _get_mpl_cmap(plt: Any, name: str) -> Any:
    import matplotlib as mpl  # type: ignore[import-not-found]
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # type: ignore[import-not-found]

    if name == "vik_soft":
        return LinearSegmentedColormap.from_list("empqp_vik_soft", list(_VIK_SOFT_STOPS), N=256)
    if name in PALETTES:
        return ListedColormap(list(PALETTES[name]), name=f"empqp_{name}")
    if hasattr(mpl, "colormaps") and name in mpl.colormaps:
        return mpl.colormaps[name]
    return plt.get_cmap(name)


def _palette_rgba_list(plt: Any, cmap: str) -> list[Tuple[float, float, float, float]]:
    from matplotlib.colors import to_rgba  # type: ignore[import-not-found]

    if cmap in PALETTES:
        return [to_rgba(c) for c in PALETTES[cmap]]
    cm = _get_mpl_cmap(plt, cmap)
    n_c = getattr(cm, "N", 20)
    if n_c <= 20:
        return [tuple(float(v) for v in cm(i)) for i in range(n_c)]
    return [tuple(float(v) for v in cm(i / 7.0)) for i in range(8)]


def _adaptive_edge_style(
    n_polys: int,
    show_edges: bool,
    linewidth: Optional[float],
    edge_color: Optional[str],
) -> Tuple[Any, float]:
    if not show_edges:
        return "none", 0.0
    if linewidth is not None and edge_color is not None:
        return edge_color, float(linewidth)
    if n_polys <= 80:
        auto_lw, auto_ec = 0.72, "#2B3642"
    elif n_polys <= 400:
        auto_lw, auto_ec = 0.42, "#2F3E4E"
    elif n_polys <= 1500:
        auto_lw, auto_ec = 0.24, "#FFFFFF"
    elif n_polys <= 6000:
        auto_lw, auto_ec = 0.14, "#FFFFFF"
    else:
        auto_lw, auto_ec = 0.08, "#FFFFFF"
    return (edge_color if edge_color is not None else auto_ec), (
        float(linewidth) if linewidth is not None else auto_lw
    )


def apply_publication_style(ax: Optional[Any] = None, *, is_3d: bool = False) -> dict[str, Any]:
    """Apply clean light-mode editorial styling to an Axes (or return rcParams dict if ``ax is None``).

    Does not mutate global ``matplotlib.rcParams`` when called with an Axes instance.
    """
    rc: dict[str, Any] = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.labelsize": 10.0,
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    }
    if ax is None:
        return rc
    if is_3d:
        ax.set_facecolor("#FFFFFF")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.986, 0.990, 0.995, 0.55))
            axis.pane.set_edgecolor("#E2E8F0")
            axis._axinfo["grid"]["color"] = (0.86, 0.89, 0.93, 0.65)
            axis._axinfo["grid"]["linewidth"] = 0.50
            axis.set_tick_params(labelsize=8.2, colors="#334155", pad=2)
        ax.xaxis.label.set_color("#1E293B")
        ax.yaxis.label.set_color("#1E293B")
        ax.zaxis.label.set_color("#1E293B")
        ax.title.set_color("#0F172A")
        ax.title.set_fontweight("bold")
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#475569")
            ax.spines[sp].set_linewidth(0.85)
        ax.tick_params(colors="#334155", labelsize=8.8, width=0.8, length=3.5)
        ax.xaxis.label.set_color("#1E293B")
        ax.yaxis.label.set_color("#1E293B")
        ax.title.set_color("#0F172A")
        ax.title.set_fontweight("bold")
    return rc


def save_figure(
    fig: Any,
    path: PathLike,
    *,
    dpi: int = 240,
    transparent: bool = False,
    svg_fonttype: str = "path",
    pad_inches: float = 0.10,
) -> Path:
    """Save a Matplotlib figure as crisp vector SVG/PDF or high-DPI PNG without polluting global rcParams."""
    import matplotlib as mpl  # type: ignore[import-not-found]

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Matplotlib's tight-bbox calculation can underestimate rotated Axes3D z-labels; include them explicitly.
    z_labels = [
        ax.zaxis.label
        for ax in fig.axes
        if getattr(ax, "name", None) == "3d" and ax.zaxis.label.get_text()
    ]
    extra_artists: list[Any] = []
    if z_labels:
        # Preserve figure-level artists (suptitle, annotations) alongside explicit 3D z-labels.
        extra_artists.extend(fig.texts)
        extra_artists.extend(fig.artists)
        extra_artists.extend(z_labels)
    ctx_params: dict[str, Any] = {"svg.fonttype": svg_fonttype}
    with mpl.rc_context(ctx_params):
        if z_labels:
            for art in z_labels:
                art.set_clip_on(False)
            fig.canvas.draw()
        fig.savefig(
            out,
            dpi=dpi,
            bbox_inches="tight",
            bbox_extra_artists=extra_artists or None,
            pad_inches=pad_inches,
            transparent=transparent,
            facecolor="none" if transparent else fig.get_facecolor(),
        )
    return out


def _draw_infeasible_backdrop(
    ax: Any,
    xb: Tuple[float, float],
    yb: Tuple[float, float],
    *,
    hatch: bool,
) -> None:
    """Render soft neutral infeasible-domain backdrop via an axes Patch (preserving ``ax.collections``)."""
    from matplotlib.patches import Rectangle  # type: ignore[import-not-found]

    ax.set_facecolor("#F4F6F8")
    if hatch:
        rect = Rectangle(
            (xb[0], yb[0]),
            xb[1] - xb[0],
            yb[1] - yb[0],
            facecolor="#F4F6F8",
            edgecolor="#DDE3EA",
            hatch="///",
            linewidth=0.0,
            zorder=0.2,
        )
        ax.add_patch(rect)


def _draw_domain_polytope_frame(
    ax: Any,
    domain_polytope: Tuple[Any, Any],
    xb: Tuple[float, float],
    yb: Tuple[float, float],
) -> None:
    """Clip the 2D box by ``G_th @ [x, y] <= h_th`` and draw a crisp dashed domain outline."""
    np = _require_numpy()
    from matplotlib.patches import Polygon  # type: ignore[import-not-found]

    G_raw, h_raw = domain_polytope
    G = np.asarray(G_raw, dtype=np.float64)
    h = np.asarray(h_raw, dtype=np.float64).ravel()
    if G.ndim != 2 or G.shape[1] != 2 or h.shape[0] != G.shape[0]:
        raise ValueError(
            f"`domain_polytope` must be (G_th (k, 2), h_th (k,)), got shapes {G.shape} and {h.shape}"
        )
    if not (bool(np.all(np.isfinite(G))) and bool(np.all(np.isfinite(h)))):
        raise ValueError("`domain_polytope` matrices G_th and h_th must contain only finite values")
    x0, x1 = xb
    y0, y1 = yb
    span = max(x1 - x0, y1 - y0, 1e-30)
    clip_eps = 1e-12 * max(span, abs(x0), abs(x1), abs(y0), abs(y1))
    poly: list[Tuple[float, float]] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for k in range(G.shape[0]):
        ax_k, ay_k = float(G[k, 0]), float(G[k, 1])
        nrm = math.hypot(ax_k, ay_k)
        if nrm <= 1e-14:
            continue
        poly = _clip_poly_2d_halfplane(poly, ax_k / nrm, ay_k / nrm, float(h[k]) / nrm, clip_eps)
        if len(poly) < 3:
            break
    if len(poly) >= 3:
        ax.add_patch(
            Polygon(
                poly,
                closed=True,
                facecolor="none",
                edgecolor="#1E293B",
                linewidth=1.4,
                linestyle=(0, (5, 3)),
                zorder=4.0,
            )
        )


def _validate_unbounded_sides(unbounded_sides: Sequence[str]) -> set[str]:
    valid = {"left", "right", "bottom", "top"}
    sides = {s.lower() for s in unbounded_sides}
    bad = sides - valid
    if bad:
        raise ValueError(f"Invalid `unbounded_sides` entries {sorted(bad)}; expected subset of {sorted(valid)}")
    return sides


def _point_on_side(px: float, py: float, side: str, xb: Tuple[float, float], yb: Tuple[float, float], tol: float) -> bool:
    if side == "right":
        return abs(px - xb[1]) <= tol
    if side == "left":
        return abs(px - xb[0]) <= tol
    if side == "top":
        return abs(py - yb[1]) <= tol
    return abs(py - yb[0]) <= tol


def _extract_finite_edges_and_open_rays(
    verts_list: Sequence[Any],
    open_sides: set[str],
    xb: Tuple[float, float],
    yb: Tuple[float, float],
) -> Tuple[list[Tuple[Tuple[float, float], Tuple[float, float]]], list[Tuple[float, float, float, float]]]:
    """Return deduplicated real polygon edges (omitting artificial open-box cuts) and open separating rays."""
    x0, x1 = xb
    y0, y1 = yb
    span = max(x1 - x0, y1 - y0, 1e-30)
    tol = 1e-5 * span
    q_scale = 1e5 / span
    seen: set[Tuple[int, int, int, int]] = set()
    finite_edges: list[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    open_rays: list[Tuple[float, float, float, float]] = []

    for verts in verts_list:
        nv = verts.shape[0]
        for e in range(nv):
            ax_e, ay_e = float(verts[e, 0]), float(verts[e, 1])
            bx_e, by_e = float(verts[(e + 1) % nv, 0]), float(verts[(e + 1) % nv, 1])
            # Skip artificial clipping segments lying entirely along an open boundary
            if any(
                _point_on_side(ax_e, ay_e, s, xb, yb, tol) and _point_on_side(bx_e, by_e, s, xb, yb, tol)
                for s in open_sides
            ):
                continue
            ka = (int(round((ax_e - x0) * q_scale)), int(round((ay_e - y0) * q_scale)))
            kb = (int(round((bx_e - x0) * q_scale)), int(round((by_e - y0) * q_scale)))
            ek = (ka[0], ka[1], kb[0], kb[1]) if ka <= kb else (kb[0], kb[1], ka[0], ka[1])
            if ek in seen:
                continue
            seen.add(ek)
            finite_edges.append(((ax_e, ay_e), (bx_e, by_e)))

            # Detect separating rays hitting an open boundary (skip edges lying on a closed frame wall)
            a_open = any(_point_on_side(ax_e, ay_e, s, xb, yb, tol) for s in open_sides)
            b_open = any(_point_on_side(bx_e, by_e, s, xb, yb, tol) for s in open_sides)
            if a_open != b_open:
                ox, oy = (ax_e, ay_e) if a_open else (bx_e, by_e)
                ix, iy = (bx_e, by_e) if a_open else (ax_e, ay_e)
                on_closed_wall = any(
                    _point_on_side(ox, oy, s, xb, yb, tol) and _point_on_side(ix, iy, s, xb, yb, tol)
                    for s in ({"left", "right", "bottom", "top"} - open_sides)
                )
                if not on_closed_wall:
                    dx, dy = ox - ix, oy - iy
                    elen = math.hypot(dx, dy)
                    if elen > 0.03 * span:
                        open_rays.append((ox, oy, dx / elen, dy / elen))
    return finite_edges, open_rays


def _draw_unbounded_indicators(
    ax: Any,
    open_sides: set[str],
    xb: Tuple[float, float],
    yb: Tuple[float, float],
    open_rays: Sequence[Tuple[float, float, float, float]] = (),
) -> None:
    """Style open/unbounded viewport boundaries with smooth multi-step mist fade and true separating-ray arrows."""
    from matplotlib.patches import Rectangle  # type: ignore[import-not-found]

    x0, x1 = xb
    y0, y1 = yb
    dx, dy = x1 - x0, y1 - y0
    span = max(dx, dy, 1e-30)

    # Hide spines on open sides and draw nested cumulative white veil anchored to the outer edge
    # (zero inter-strip gaps and zero double-overlap moire bands in both SVG and raster output).
    n_steps = 32
    fade_frac = 0.115
    for side in open_sides:
        ax.spines[side].set_visible(False)
        prev_c = 0.0
        for i in range(n_steps):
            u = (i + 1) / n_steps
            curr_c = 0.94 * (u ** 1.85)
            al = (curr_c - prev_c) / max(1.0 - prev_c, 1e-12)
            prev_c = curr_c
            depth = fade_frac * (1.0 - i / n_steps)
            if side == "right":
                rect = (x1 - depth * dx, y0, depth * dx, dy)
            elif side == "left":
                rect = (x0, y0, depth * dx, dy)
            elif side == "top":
                rect = (x0, y1 - depth * dy, dx, depth * dy)
            else:
                rect = (x0, y0, dx, depth * dy)
            ax.add_patch(
                Rectangle((rect[0], rect[1]), rect[2], rect[3], facecolor="#FFFFFF", edgecolor="none", alpha=al, zorder=3.5)
            )

    # Draw slender arrowheads along real separating rays exiting the open boundary
    ray_back = 0.065 * span
    ray_fwd = 0.022 * span
    drawn_tips: list[Tuple[float, float]] = []
    for ox, oy, ux, uy in open_rays:
        if any(math.hypot(ox - px, oy - py) < 0.055 * span for px, py in drawn_tips):
            continue
        drawn_tips.append((ox, oy))
        ax.annotate(
            "",
            xy=(ox + ray_fwd * ux, oy + ray_fwd * uy),
            xytext=(ox - ray_back * ux, oy - ray_back * uy),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#334155",
                "lw": 1.05,
                "mutation_scale": 9.5,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            annotation_clip=False,
            zorder=5.2,
        )

    # Subtle frameless italic infinity cue in the open direction (no boxy sticker)
    if "right" in open_sides and "top" in open_sides:
        ax.text(
            0.98, 0.97, r"$\to +\infty$", transform=ax.transAxes,
            ha="right", va="top", fontsize=9.2, style="italic", color="#475569", zorder=5.5,
        )
    elif "right" in open_sides:
        ax.text(
            0.985, 0.50, r"$\to +\infty$", transform=ax.transAxes,
            ha="right", va="center", fontsize=9.2, style="italic", color="#475569", zorder=5.5,
        )
    elif "top" in open_sides:
        ax.text(
            0.50, 0.985, r"$\to +\infty$", transform=ax.transAxes,
            ha="center", va="top", fontsize=9.2, style="italic", color="#475569", zorder=5.5,
        )
    elif "left" in open_sides:
        ax.text(
            0.015, 0.50, r"$-\infty \leftarrow$", transform=ax.transAxes,
            ha="left", va="center", fontsize=9.2, style="italic", color="#475569", zorder=5.5,
        )
    elif "bottom" in open_sides:
        ax.text(
            0.50, 0.015, r"$\to -\infty$", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=9.2, style="italic", color="#475569", zorder=5.5,
        )


# =========================================================================
# High-Level Matplotlib Plotting API (2D & Exact Vector 3D)
# =========================================================================


def _slice_suffix(fixed_map: dict[int, float]) -> str:
    if not fixed_map:
        return ""
    parts = [f"$\\theta_{{{j}}}$={v:g}" for j, v in sorted(fixed_map.items())]
    return " | slice: " + ", ".join(parts)


def plot_regions(
    sol: SolutionSource,
    *,
    dims: Tuple[int, int] = (0, 1),
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]] = None,
    bounds: Optional[Any] = None,
    ax: Optional[Any] = None,
    show_edges: bool = True,
    show_ids: bool = False,
    cmap: str = "tol_light",
    alpha: float = 1.0,
    max_polygons: int = 20000,
    grid_res: int = 250,
    labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    graph_coloring: bool = True,
    linewidth: Optional[float] = None,
    edge_color: Optional[str] = None,
    infeasible_hatch: bool = True,
    domain_polytope: Optional[Tuple[Any, Any]] = None,
    unbounded_sides: Optional[Sequence[str]] = None,
    publication_style: bool = True,
) -> Tuple[Any, Any]:
    """Plot exact critical regions for 1D, 2D, or arbitrary 2D slices of $p > 2$ solutions.

    - For ``p == 1``: draws crisp colored 1D intervals with boundary ticks.
    - For ``p >= 2`` and ``num_regions <= max_polygons``: renders exact vector convex polygons
      via ``matplotlib.collections.PolyCollection`` with $O(K)$ planar adjacency graph coloring
      (guaranteeing distinct colors on neighboring regions) and adaptive hairline strokes that
      scale smoothly from 10 to 20,000+ regions.
    - For ``num_regions > max_polygons``: automatically falls back to multi-threaded batch
      grid evaluation via :class:`empqp.Evaluator`.

    Returns ``(fig, ax)``.
    """
    np = _require_numpy()
    plt, PolyCollection = _require_matplotlib()

    if max_polygons <= 0:
        raise ValueError(f"`max_polygons` must be positive, got {max_polygons}")
    if grid_res < 2:
        raise ValueError(f"`grid_res` must be >= 2, got {grid_res}")

    if isinstance(sol, (str, Path)):
        _, _, p, _, n_regions, lb_th, ub_th = _read_empqpsol_header_bounds(Path(sol))
        geom: Optional[_SolGeometry] = None
    else:
        if not hasattr(sol, "dims") or not hasattr(sol, "num_regions"):
            raise TypeError(
                f"Expected an empqp.Solution handle or .empqpsol path, got {type(sol).__name__}"
            )
        p = int(sol.p)
        n_regions = int(sol.num_regions)
        lb_th = None
        ub_th = None
        geom = None

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    else:
        fig = ax.figure

    # --- 1D Case ---
    if p == 1:
        geom = _load_geometry(sol)
        intervals, (lo_dom, hi_dom) = _extract_intervals_1d_from_geom(geom, bounds=bounds)
        palette = _palette_rgba_list(plt, cmap)
        n_c = len(palette)
        ax.set_facecolor("#F4F6F8")
        for idx, (rid, lo, hi) in enumerate(intervals):
            color = palette[idx % n_c]
            ax.axvspan(lo, hi, facecolor=color, alpha=alpha, edgecolor="none")
            if show_edges:
                ax.axvline(lo, color="#2B3642", linewidth=0.8, alpha=0.75)
                ax.axvline(hi, color="#2B3642", linewidth=0.8, alpha=0.75)
            if show_ids:
                ax.text(
                    0.5 * (lo + hi),
                    0.5,
                    str(rid),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#1E293B",
                )
        ax.set_xlim(lo_dom, hi_dom)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        xlabel = labels[0] if labels and len(labels) >= 1 else r"$\theta_0$"
        ax.set_xlabel(xlabel)
        ax.set_title(title if title is not None else f"Critical Regions ({len(intervals)} intervals)")
        if publication_style:
            apply_publication_style(ax, is_3d=False)
        return fig, ax

    # --- 2D / Slice Case ---
    d0, d1 = _validate_dims(dims, p)
    xlabel = labels[0] if labels and len(labels) >= 1 else rf"$\theta_{{{d0}}}$"
    ylabel = labels[1] if labels and len(labels) >= 2 else rf"$\theta_{{{d1}}}$"

    if n_regions <= max_polygons:
        geom = _load_geometry(sol)
        fixed_map = _resolve_fixed_values(p, (d0, d1), fixed, geom.lb_th, geom.ub_th)
        xb, yb = _resolve_bounds_2d(bounds, geom.lb_th, geom.ub_th, d0, d1)
        polys = _extract_polygons_2d_from_geom(geom, (d0, d1), fixed_map, xb, yb)

        palette = _palette_rgba_list(plt, cmap)
        n_c = len(palette)
        if graph_coloring and len(polys) > 1:
            color_ids = color_polygons_2d(polys, n_colors=n_c)
            facecolors = [palette[c % n_c] for c in color_ids]
        else:
            facecolors = [palette[rid % n_c] for rid, _ in polys]
        verts_list = [verts for _, verts in polys]

        _draw_infeasible_backdrop(ax, xb, yb, hatch=infeasible_hatch)
        open_sides = _validate_unbounded_sides(unbounded_sides) if unbounded_sides else set()
        open_rays: list[Tuple[float, float, float, float]] = []
        if verts_list:
            ec, lw = _adaptive_edge_style(len(verts_list), show_edges, linewidth, edge_color)
            if open_sides:
                # Draw seamless polygon fills with zero artificial black strokes along open viewport walls
                ax.add_collection(
                    PolyCollection(
                        verts_list,
                        facecolors=facecolors,
                        edgecolors="none",
                        linewidths=0.0,
                        alpha=alpha,
                        zorder=2.0,
                    )
                )
                finite_edges, open_rays = _extract_finite_edges_and_open_rays(verts_list, open_sides, xb, yb)
                if show_edges and finite_edges:
                    from matplotlib.collections import LineCollection  # type: ignore[import-not-found]

                    ax.add_collection(
                        LineCollection(finite_edges, colors=ec, linewidths=lw, zorder=2.5)
                    )
            else:
                coll = PolyCollection(
                    verts_list,
                    facecolors=facecolors,
                    edgecolors=ec,
                    linewidths=lw,
                    alpha=alpha,
                    zorder=2.0,
                )
                ax.add_collection(coll)
            if show_ids:
                for rid, verts in polys:
                    _, cx, cy = _polygon_area_and_centroid(verts)
                    ax.text(
                        cx,
                        cy,
                        str(rid),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#1E293B",
                        zorder=3.0,
                    )

        if domain_polytope is not None:
            _draw_domain_polytope_frame(ax, domain_polytope, xb, yb)

        ax.set_xlim(xb[0], xb[1])
        ax.set_ylim(yb[0], yb[1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title is None:
            if p == 2:
                title = f"Critical Regions ({len(polys):,} regions)"
            else:
                title = f"Critical Regions ({len(polys):,}/{n_regions:,} on slice){_slice_suffix(fixed_map)}"
        ax.set_title(title)
        if publication_style:
            apply_publication_style(ax, is_3d=False)
        if open_sides:
            _draw_unbounded_indicators(ax, open_sides, xb, yb, open_rays=open_rays)
        return fig, ax

    # --- Large-Partition Automatic Grid Fallback (num_regions > max_polygons) ---
    xb, yb, fixed_map, geom = _resolve_2d_slice_context(
        sol, p, n_regions, d0, d1, fixed, bounds, lb_th, ub_th, geom
    )

    from ._ffi import EvalPrecision, EvalStatus, FallbackPolicy

    sol_h, owned = _open_solution_handle(sol)
    try:
        if not sol_h.has_primal_laws:
            raise ValueError(
                f"Cannot use grid fallback rendering for a geometry-only solution "
                f"(has_primal_laws == False, n_regions={n_regions} > max_polygons={max_polygons}). "
                f"Pass `max_polygons={n_regions}` (or larger) to use exact vector polygon rendering, "
                "or re-solve with `compute_primal_laws=True`."
            )
        warnings.warn(
            f"Solution has {n_regions} regions (> max_polygons={max_polygons}); "
            f"switching to {grid_res}x{grid_res} batch grid rendering.",
            UserWarning,
            stacklevel=2,
        )

        xs = np.linspace(xb[0], xb[1], grid_res)
        ys = np.linspace(yb[0], yb[1], grid_res)
        X, Y = np.meshgrid(xs, ys)
        thetas = np.empty((grid_res * grid_res, p), dtype=np.float64)
        for j, val in fixed_map.items():
            thetas[:, j] = val
        thetas[:, d0] = X.ravel()
        thetas[:, d1] = Y.ravel()

        with sol_h.evaluator(
            fallback=FallbackPolicy.EXPLICIT_ONLY,
            precision=EvalPrecision.ADAPTIVE_EFT_106,
        ) as ev:
            batch = ev.eval_batch(thetas, threads=0)
    finally:
        if owned:
            sol_h.close()

    cm = _get_mpl_cmap(plt, cmap)
    cm = cm.with_extremes(bad="#F4F6F8") if hasattr(cm, "with_extremes") else cm.copy()
    if not hasattr(cm, "with_extremes"):
        cm.set_bad(color="#F4F6F8")
    n_mod = max(1, min(20, getattr(cm, "N", 20)))
    hit = (batch.status == int(EvalStatus.HIT_EXPLICIT)).reshape(grid_res, grid_res)
    reg_grid = np.where(hit, batch.region_ids.reshape(grid_res, grid_res) % n_mod, np.nan)
    ax.imshow(
        reg_grid,
        origin="lower",
        extent=[xb[0], xb[1], yb[0], yb[1]],
        aspect="auto",
        cmap=cm,
        vmin=0,
        vmax=max(1, n_mod - 1),
        alpha=alpha,
        interpolation="nearest",
    )
    if domain_polytope is not None:
        _draw_domain_polytope_frame(ax, domain_polytope, xb, yb)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is None:
        title = f"Critical Regions (grid fallback, {n_regions:,} total){_slice_suffix(fixed_map)}"
    ax.set_title(title)
    if publication_style:
        apply_publication_style(ax, is_3d=False)
    if unbounded_sides:
        _draw_unbounded_indicators(ax, _validate_unbounded_sides(unbounded_sides), xb, yb)
    return fig, ax


def plot_control_law(
    sol: SolutionSource,
    *,
    output_index: int = 0,
    use_output_map: bool = False,
    dims: Tuple[int, int] = (0, 1),
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]] = None,
    bounds: Optional[Any] = None,
    ax: Optional[Any] = None,
    overlay_regions: bool = True,
    max_polygons: int = 20000,
    grid_res: int = 200,
    cmap: str = "coolwarm",
    colorbar: bool = True,
    labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    publication_style: bool = True,
    rasterized: bool = True,
) -> Tuple[Any, Any]:
    """Plot a piecewise-affine control law ``z*_i(theta)`` (or projected ``y*_i(theta)``).

    - For ``p == 1``: plots exact piecewise-linear segments with dashed vertical lines at
      critical-region switch points.
    - For ``p >= 2``: renders a smooth heatmap with infeasible points masked transparently
      over a light neutral background, plus optional crisp vector region-boundary overlay.

    Returns ``(fig, ax)``.
    """
    np = _require_numpy()
    plt, PolyCollection = _require_matplotlib()

    if isinstance(output_index, bool) or not isinstance(output_index, int):
        raise TypeError(f"`output_index` must be an integer, got {type(output_index).__name__}")
    if isinstance(max_polygons, bool) or not isinstance(max_polygons, int) or max_polygons <= 0:
        raise ValueError(f"`max_polygons` must be a positive integer, got {max_polygons!r}")
    if grid_res < 2:
        raise ValueError(f"`grid_res` must be >= 2, got {grid_res}")

    sol_h, owned = _open_solution_handle(sol)
    try:
        n, _, p, ny, _ = sol_h.dims
        n_regions = int(sol_h.num_regions)
        if use_output_map:
            if ny == 0 or (n_regions > 0 and not sol_h.has_output_map):
                raise ValueError("`use_output_map=True`, but this solution has no stored output map")
            target_dim = int(ny)
            sym_name = f"y_{{{output_index}}}^*"
        else:
            if n_regions > 0 and not sol_h.has_primal_laws:
                raise ValueError(
                    "Solution does not store primal control laws; pass `use_output_map=True` or re-solve with primal laws."
                )
            target_dim = int(n)
            sym_name = f"z_{{{output_index}}}^*"
        if not (0 <= output_index < target_dim):
            raise ValueError(
                f"`output_index`={output_index} out of range for dimension {target_dim}"
            )

        if ax is None:
            fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
        else:
            fig = ax.figure

        # --- 1D Exact Piecewise-Linear Curve ---
        if p == 1:
            geom = _load_geometry(sol)
            intervals, (lo_dom, hi_dom) = _extract_intervals_1d_from_geom(geom, bounds=bounds)
            span_1d = hi_dom - lo_dom
            switches: set[float] = set()
            for rid, lo, hi in intervals:
                if use_output_map:
                    F_r, g_r = sol_h.region_output_law(rid)
                else:
                    F_r, g_r = sol_h.region_law(rid)
                slope = float(F_r[output_index, 0])
                bias = float(g_r[output_index])
                ax.plot([lo, hi], [slope * lo + bias, slope * hi + bias], color="#2563EB", linewidth=2.1)
                if overlay_regions:
                    switches.add(lo)
                    switches.add(hi)
            if overlay_regions:
                for x_sw in sorted(switches):
                    if lo_dom + 1e-9 * span_1d < x_sw < hi_dom - 1e-9 * span_1d:
                        ax.axvline(x_sw, color="#64748B", linestyle="--", linewidth=0.8, alpha=0.65)
            ax.set_xlim(lo_dom, hi_dom)
            xlabel = labels[0] if labels and len(labels) >= 1 else r"$\theta_0$"
            ax.set_xlabel(xlabel)
            ax.set_ylabel(rf"${sym_name}(\theta)$")
            ax.set_title(title if title is not None else rf"Piecewise-Affine Control Law ${sym_name}(\theta)$")
            ax.grid(True, alpha=0.22, color="#94A3B8")
            if publication_style:
                apply_publication_style(ax, is_3d=False)
            return fig, ax

        # --- 2D / Slice Heatmap + Optional Vector Boundary Overlay ---
        d0, d1 = _validate_dims(dims, p)
        xlabel = labels[0] if labels and len(labels) >= 1 else rf"$\theta_{{{d0}}}$"
        ylabel = labels[1] if labels and len(labels) >= 2 else rf"$\theta_{{{d1}}}$"

        geom_opt: Optional[_SolGeometry] = None
        lb_th: Optional[Any] = None
        ub_th: Optional[Any] = None
        if n_regions <= max_polygons and overlay_regions:
            geom_opt = _load_geometry(sol)
            lb_th, ub_th = geom_opt.lb_th, geom_opt.ub_th
        xb, yb, fixed_map, geom_opt = _resolve_2d_slice_context(
            sol, p, n_regions, d0, d1, fixed, bounds, lb_th, ub_th, geom_opt
        )

        xs = np.linspace(xb[0], xb[1], grid_res)
        ys = np.linspace(yb[0], yb[1], grid_res)
        X, Y = np.meshgrid(xs, ys)
        thetas = np.empty((grid_res * grid_res, p), dtype=np.float64)
        for j, val in fixed_map.items():
            thetas[:, j] = val
        thetas[:, d0] = X.ravel()
        thetas[:, d1] = Y.ravel()

        from ._ffi import EvalPrecision, EvalStatus, FallbackPolicy

        vals_flat = np.full(thetas.shape[0], np.nan, dtype=np.float64)
        if n_regions > 0:
            with sol_h.evaluator(
                fallback=FallbackPolicy.EXPLICIT_ONLY,
                precision=EvalPrecision.ADAPTIVE_EFT_106,
            ) as ev:
                batch = ev.eval_batch(thetas, threads=0)

            hit_flat = batch.status == int(EvalStatus.HIT_EXPLICIT)
            if use_output_map:
                if np.any(hit_flat):
                    rids_hit = batch.region_ids[hit_flat]
                    uniq_rids, inv_idx = np.unique(rids_hit, return_inverse=True)
                    f_mat = np.empty((uniq_rids.size, p), dtype=np.float64)
                    g_vec = np.empty((uniq_rids.size,), dtype=np.float64)
                    for u_i, rid in enumerate(uniq_rids.tolist()):
                        Fy, gy = sol_h.region_output_law(int(rid))
                        f_mat[u_i] = Fy[output_index]
                        g_vec[u_i] = float(gy[output_index])
                    vals_flat[hit_flat] = (
                        np.einsum("ij,ij->i", f_mat[inv_idx], thetas[hit_flat]) + g_vec[inv_idx]
                    )
            else:
                vals_flat[hit_flat] = batch.z[hit_flat, output_index]

        val_grid = vals_flat.reshape(grid_res, grid_res)
        cm = _get_mpl_cmap(plt, cmap)
        if hasattr(cm, "with_extremes"):
            cm = cm.with_extremes(bad=(0.957, 0.965, 0.973, 0.0))
        else:
            cm = cm.copy()
            cm.set_bad(color="#F4F6F8", alpha=0.0)
        ax.set_facecolor("#F4F6F8")
        mesh = ax.pcolormesh(
            X, Y, np.ma.masked_invalid(val_grid), cmap=cm, shading="auto", rasterized=rasterized
        )
        if colorbar:
            cbar = fig.colorbar(mesh, ax=ax, label=rf"${sym_name}(\theta)$", fraction=0.046, pad=0.04)
            cbar.outline.set_linewidth(0.6)
            cbar.outline.set_edgecolor("#94A3B8")

        if overlay_regions and n_regions <= max_polygons:
            if geom_opt is None:
                geom_opt = _load_geometry(sol)
            polys = _extract_polygons_2d_from_geom(geom_opt, (d0, d1), fixed_map, xb, yb)
            if polys:
                ec, lw = _adaptive_edge_style(len(polys), True, None, "#263238" if len(polys) <= 400 else "#FFFFFF")
                coll = PolyCollection(
                    [verts for _, verts in polys],
                    facecolors="none",
                    edgecolors=ec,
                    linewidths=min(lw, 0.55),
                    alpha=0.68,
                )
                ax.add_collection(coll)

        ax.set_xlim(xb[0], xb[1])
        ax.set_ylim(yb[0], yb[1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title is None:
            title = rf"Optimal Control Law ${sym_name}(\theta)${_slice_suffix(fixed_map)}"
        ax.set_title(title)
        if publication_style:
            apply_publication_style(ax, is_3d=False)
        return fig, ax
    finally:
        if owned:
            sol_h.close()


def _shade_rgba_lambert(
    base_rgba: Tuple[float, float, float, float],
    nx: float,
    ny: float,
    nz: float,
    light_dir: Tuple[float, float, float],
    ambient: float = 0.72,
    diffuse: float = 0.28,
) -> Tuple[float, float, float, float]:
    nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nrm <= 1e-30:
        shade = 1.0
    else:
        dot = (nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]) / nrm
        shade = ambient + diffuse * max(0.0, dot)
    r = min(1.0, max(0.0, base_rgba[0] * shade))
    g = min(1.0, max(0.0, base_rgba[1] * shade))
    b = min(1.0, max(0.0, base_rgba[2] * shade))
    return (r, g, b, base_rgba[3])


def _add_collection3d(ax: Any, col: Any) -> Any:
    """Add a 3D collection while skipping Matplotlib 3.9.1+ ragged-face autolim."""
    try:
        params = inspect.signature(ax.add_collection3d).parameters
    except (AttributeError, TypeError, ValueError):
        params = {}
    if "autolim" in params:
        return ax.add_collection3d(col, autolim=False)
    return ax.add_collection3d(col)


def _add_floor_projection_3d(
    ax: Any,
    polys: Sequence[Tuple[int, Any]],
    xb: Tuple[float, float],
    yb: Tuple[float, float],
    z_floor: float,
    *,
    plt: Any,
    palette_name: str = "nordic",
    alpha: float = 0.84,
    color_ids: Optional[Sequence[int]] = None,
) -> None:
    """Project planar graph-colored 2D critical regions cleanly onto ``z = z_floor``."""
    np = _require_numpy()
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # type: ignore[import-not-found]

    if not polys:
        return
    palette = _palette_rgba_list(plt, palette_name)
    n_c = len(palette)
    cids = list(color_ids) if color_ids is not None else (color_polygons_2d(polys, n_colors=n_c) if len(polys) > 1 else [0])
    floor_faces = []
    floor_colors = []
    for (_, verts), cid in zip(polys, cids):
        v3 = np.empty((verts.shape[0], 3), dtype=np.float64)
        v3[:, :2] = verts
        v3[:, 2] = z_floor
        floor_faces.append(v3)
        c = palette[cid % n_c]
        floor_colors.append((c[0], c[1], c[2], alpha))

    ec, lw = _adaptive_edge_style(len(floor_faces), True, None, "#334155" if len(floor_faces) <= 400 else "#FFFFFF")
    _add_collection3d(
        ax,
        Poly3DCollection(floor_faces, facecolors=floor_colors, edgecolors=ec, linewidths=min(lw, 0.45), zsort="min"),
    )

    x0, x1 = xb
    y0, y1 = yb
    frame_segs = [
        [(x0, y0, z_floor), (x1, y0, z_floor)],
        [(x1, y0, z_floor), (x1, y1, z_floor)],
        [(x1, y1, z_floor), (x0, y1, z_floor)],
        [(x0, y1, z_floor), (x0, y0, z_floor)],
    ]
    _add_collection3d(
        ax,
        Line3DCollection(frame_segs, colors="#94A3B8", linewidths=0.7, linestyles="--", alpha=0.60),
    )


def _prepare_3d_axes(plt: Any, ax: Optional[Any]) -> Tuple[Any, Any]:
    if ax is None:
        fig = plt.figure(figsize=(8.2, 6.0))
        fig.subplots_adjust(left=0.04, right=0.86, bottom=0.06, top=0.90)
        return fig, fig.add_subplot(111, projection="3d")
    if getattr(ax, "name", None) != "3d":
        raise ValueError(f"`ax` must be a 3D Axes (projection='3d'), got {getattr(ax, 'name', type(ax).__name__)!r}")
    return ax.figure, ax


def _finalize_3d_axes(
    fig: Any,
    ax: Any,
    xb: Tuple[float, float],
    yb: Tuple[float, float],
    z_min: float,
    z_max: float,
    z_floor: float,
    *,
    project_regions: bool,
    elev: float,
    azim: float,
    xlabel: str,
    ylabel: str,
    zlabel: str,
    title: str,
    colorbar_spec: Optional[Tuple[Any, Any]] = None,
) -> None:
    """Apply unified limits, physical z-tick clipping, labels, styling, and clean colorbar to 3D axes."""
    from matplotlib.cm import ScalarMappable  # type: ignore[import-not-found]

    z_span = max(z_max - z_min, 1e-9)
    ax.set_xlim(xb[0], xb[1])
    ax.set_ylim(yb[0], yb[1])
    ax.set_zlim(z_floor if project_regions else z_min - 0.05 * z_span, z_max + 0.06 * z_span)
    if project_regions:
        valid_zt = [t for t in ax.get_zticks() if z_min - 1e-6 * z_span <= t <= z_max + 1e-6 * z_span]
        if len(valid_zt) >= 2:
            ax.set_zticks(valid_zt)
    ax.set_box_aspect((1.05, 1.05, 0.70), zoom=0.88)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_zlabel(zlabel, labelpad=10)
    if title:
        ax.set_title(title, pad=10)
    apply_publication_style(ax, is_3d=True)

    if colorbar_spec is not None:
        norm_obj, cm_obj = colorbar_spec
        sm = ScalarMappable(norm=norm_obj, cmap=cm_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.58, aspect=18, pad=0.13)
        cbar.ax.tick_params(labelsize=8.2, colors="#334155")
        cbar.outline.set_linewidth(0.6)
        cbar.outline.set_edgecolor("#94A3B8")


def plot_control_surface_3d(
    sol: SolutionSource,
    *,
    output_index: int = 0,
    use_output_map: bool = False,
    dims: Tuple[int, int] = (0, 1),
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]] = None,
    bounds: Optional[Any] = None,
    ax: Optional[Any] = None,
    color_by: str = "region",
    cmap: Optional[str] = None,
    floor_cmap: Optional[str] = None,
    project_regions: bool = False,
    floor_offset: float = 0.24,
    show_edges: bool = True,
    linewidth: Optional[float] = None,
    alpha: float = 1.0,
    elev: float = 28.0,
    azim: float = -50.0,
    max_polygons: int = 10000,
    colorbar: bool = True,
    labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Render an exact vector 3D piecewise-affine control surface ``(theta_d0, theta_d1) -> u*(theta)``.

    Each 2D convex critical region polygon is lifted directly to its exact 3D affine facet via
    ``Poly3DCollection`` (zero grid staircasing):

    - ``color_by="region"`` (default): colors every 3D critical-region facet using planar graph
      coloring from a luminous publication palette (default ``"nordic"``) + soft directional
      Lambertian relief + crisp dark switching ridges, with 1-to-1 color-matched 2D floor projection.
    - ``color_by="value"``: smooth continuous value shading using a low-glare diverging colormap
      (default ``"vik_soft"``) with edge-preserving gradient subdivision on steep ramp facets.
    """
    np = _require_numpy()
    plt, _ = _require_matplotlib()
    from matplotlib.colors import Normalize  # type: ignore[import-not-found]
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # type: ignore[import-not-found]

    if isinstance(output_index, bool) or not isinstance(output_index, int):
        raise TypeError(f"`output_index` must be an integer, got {type(output_index).__name__}")
    if color_by not in ("value", "region"):
        raise ValueError(f"`color_by` must be 'value' or 'region', got {color_by!r}")
    if max_polygons <= 0:
        raise ValueError(f"`max_polygons` must be positive, got {max_polygons}")
    if not math.isfinite(floor_offset) or floor_offset < 0.0:
        raise ValueError(f"`floor_offset` must be finite and >= 0, got {floor_offset}")

    sol_h, owned = _open_solution_handle(sol)
    try:
        n, _, p, ny, _ = sol_h.dims
        n_regions = int(sol_h.num_regions)
        if p < 2:
            raise ValueError(f"`plot_control_surface_3d` requires parameter dimension p >= 2, got p={p}")
        if n_regions > max_polygons:
            raise ValueError(
                f"Solution has {n_regions} regions > max_polygons={max_polygons}; "
                f"increase `max_polygons` to render all 3D polygons."
            )
        if use_output_map:
            if ny == 0 or (n_regions > 0 and not sol_h.has_output_map):
                raise ValueError("`use_output_map=True`, but this solution has no stored output map")
            target_dim = int(ny)
            sym_name = f"y_{{{output_index}}}^*"
        else:
            if n_regions > 0 and not sol_h.has_primal_laws:
                raise ValueError(
                    "Solution does not store primal control laws; pass `use_output_map=True` or re-solve with primal laws."
                )
            target_dim = int(n)
            sym_name = f"z_{{{output_index}}}^*"
        if not (0 <= output_index < target_dim):
            raise ValueError(f"`output_index`={output_index} out of range for dimension {target_dim}")

        d0, d1 = _validate_dims(dims, p)
        geom = _load_geometry(sol)
        fixed_map = _resolve_fixed_values(p, (d0, d1), fixed, geom.lb_th, geom.ub_th)
        xb, yb = _resolve_bounds_2d(bounds, geom.lb_th, geom.ub_th, d0, d1)
        polys = _extract_polygons_2d_from_geom(geom, (d0, d1), fixed_map, xb, yb)
        fig, ax = _prepare_3d_axes(plt, ax)

        raw_facets: list[Tuple[Any, float, float, float, float, float]] = []
        z_min, z_max = math.inf, -math.inf
        for rid, verts in polys:
            F_r, g_r = sol_h.region_output_law(rid) if use_output_map else sol_h.region_law(rid)
            f_row = np.asarray(F_r[output_index], dtype=np.float64)
            g_eff = float(g_r[output_index]) + sum(float(f_row[j]) * val for j, val in fixed_map.items())
            fx, fy = float(f_row[d0]), float(f_row[d1])
            z_vals = fx * verts[:, 0] + fy * verts[:, 1] + g_eff
            z_lo, z_hi = float(z_vals.min()), float(z_vals.max())
            z_min = min(z_min, z_lo)
            z_max = max(z_max, z_hi)
            raw_facets.append((verts, fx, fy, g_eff, z_lo, z_hi))

        if not raw_facets:
            z_min, z_max = -1.0, 1.0
        z_span = max(z_max - z_min, 1e-9)
        x_span = max(xb[1] - xb[0], 1e-9)
        y_span = max(yb[1] - yb[0], 1e-9)

        light = (-0.38, -0.55, 0.74)
        lnrm = math.sqrt(sum(v * v for v in light))
        light_dir = (light[0] / lnrm, light[1] / lnrm, light[2] / lnrm)

        facets_3d: list[Any] = []
        shaded_colors: list[Tuple[float, float, float, float]] = []
        ridge_segs: list[Any] = []
        seen_ridges: set[Tuple[int, int, int, int]] = set()
        ridge_q = 1e6 / max(x_span, y_span, 1e-30)
        shared_cids: Optional[list[int]] = None

        if color_by == "region":
            reg_cmap = cmap if cmap is not None else "nordic"
            eff_floor_cmap = floor_cmap if floor_cmap is not None else reg_cmap
            pal = _palette_rgba_list(plt, reg_cmap)
            shared_cids = color_polygons_2d(polys, n_colors=len(pal)) if len(polys) > 1 else [0]
            cbar_spec = None
            for (verts, fx, fy, g_eff, _, _), cid in zip(raw_facets, shared_cids):
                facets_3d.append(np.column_stack([verts, fx * verts[:, 0] + fy * verts[:, 1] + g_eff]))
                base_c = pal[cid % len(pal)]
                nx, ny = -fx * (x_span / z_span) * 0.65, -fy * (y_span / z_span) * 0.65
                shaded_colors.append(
                    _shade_rgba_lambert(
                        (base_c[0], base_c[1], base_c[2], alpha), nx, ny, 1.0, light_dir, ambient=0.80, diffuse=0.20
                    )
                )
        else:
            val_cmap = cmap if cmap is not None else "vik_soft"
            eff_floor_cmap = floor_cmap if floor_cmap is not None else "nordic"
            cm_obj = _get_mpl_cmap(plt, val_cmap)
            norm_obj = Normalize(vmin=z_min, vmax=z_max)
            cbar_spec = (norm_obj, cm_obj) if colorbar else None
            allow_grad_sub = len(raw_facets) <= 600
            for verts, fx, fy, g_eff, z_lo, z_hi in raw_facets:
                nx, ny = -fx * (x_span / z_span) * 0.65, -fy * (y_span / z_span) * 0.65
                nv = verts.shape[0]
                if allow_grad_sub and (z_hi - z_lo) > 0.06 * z_span:
                    n_sub = 4 if (z_hi - z_lo) > 0.25 * z_span else 2
                    _, cx, cy = _polygon_area_and_centroid(verts)
                    for e in range(nv):
                        p1 = (float(verts[e, 0]), float(verts[e, 1]))
                        p2 = (float(verts[(e + 1) % nv, 0]), float(verts[(e + 1) % nv, 1]))
                        for ta, tb, tc in _subdivide_triangle_barycentric((cx, cy), p1, p2, n_sub):
                            za = fx * ta[0] + fy * ta[1] + g_eff
                            zb = fx * tb[0] + fy * tb[1] + g_eff
                            zc = fx * tc[0] + fy * tc[1] + g_eff
                            facets_3d.append([(ta[0], ta[1], za), (tb[0], tb[1], zb), (tc[0], tc[1], zc)])
                            base_c = tuple(float(v) for v in cm_obj(norm_obj((za + zb + zc) / 3.0)))
                            shaded_colors.append(
                                _shade_rgba_lambert(
                                    (base_c[0], base_c[1], base_c[2], alpha), nx, ny, 1.0, light_dir, ambient=0.78, diffuse=0.22
                                )
                            )
                else:
                    facets_3d.append(np.column_stack([verts, fx * verts[:, 0] + fy * verts[:, 1] + g_eff]))
                    _, cx, cy = _polygon_area_and_centroid(verts)
                    base_c = tuple(float(v) for v in cm_obj(norm_obj(fx * cx + fy * cy + g_eff)))
                    shaded_colors.append(
                        _shade_rgba_lambert(
                            (base_c[0], base_c[1], base_c[2], alpha), nx, ny, 1.0, light_dir, ambient=0.78, diffuse=0.22
                        )
                    )
                if show_edges:
                    for e in range(nv):
                        p1 = (float(verts[e, 0]), float(verts[e, 1]))
                        p2 = (float(verts[(e + 1) % nv, 0]), float(verts[(e + 1) % nv, 1]))
                        ka = (int(round((p1[0] - xb[0]) * ridge_q)), int(round((p1[1] - yb[0]) * ridge_q)))
                        kb = (int(round((p2[0] - xb[0]) * ridge_q)), int(round((p2[1] - yb[0]) * ridge_q)))
                        ek = (ka[0], ka[1], kb[0], kb[1]) if ka <= kb else (kb[0], kb[1], ka[0], ka[1])
                        if ek not in seen_ridges:
                            seen_ridges.add(ek)
                            z1 = fx * p1[0] + fy * p1[1] + g_eff + 0.002 * z_span
                            z2 = fx * p2[0] + fy * p2[1] + g_eff + 0.002 * z_span
                            ridge_segs.append([(p1[0], p1[1], z1), (p2[0], p2[1], z2)])

        z_floor = z_min - floor_offset * z_span
        if project_regions and polys:
            _add_floor_projection_3d(
                ax, polys, xb, yb, z_floor, plt=plt, palette_name=eff_floor_cmap, alpha=0.84, color_ids=shared_cids
            )

        if facets_3d:
            ec, lw = _adaptive_edge_style(
                len(raw_facets), show_edges, linewidth, "#1E293B" if len(raw_facets) <= 400 else "#FFFFFF"
            )
            if color_by == "region":
                _add_collection3d(
                    ax,
                    Poly3DCollection(
                        facets_3d,
                        facecolors=shaded_colors,
                        edgecolors=ec,
                        linewidths=min(lw, 0.62) if linewidth is None else float(linewidth),
                        zsort="average",
                    ),
                )
            else:
                _add_collection3d(
                    ax,
                    Poly3DCollection(facets_3d, facecolors=shaded_colors, edgecolors=shaded_colors, linewidths=0.32, zsort="average"),
                )
                if show_edges and ridge_segs:
                    _add_collection3d(
                        ax,
                        Line3DCollection(
                            ridge_segs, colors=ec, linewidths=min(lw, 0.60) if linewidth is None else float(linewidth), alpha=0.82
                        ),
                    )

        _finalize_3d_axes(
            fig,
            ax,
            xb,
            yb,
            z_min,
            z_max,
            z_floor,
            project_regions=project_regions,
            elev=elev,
            azim=azim,
            xlabel=labels[0] if labels and len(labels) >= 1 else rf"$\theta_{{{d0}}}$",
            ylabel=labels[1] if labels and len(labels) >= 2 else rf"$\theta_{{{d1}}}$",
            zlabel=labels[2] if labels and len(labels) >= 3 else rf"${sym_name}(\theta)$",
            title=title if title is not None else rf"Exact 3D Piecewise-Affine Control Law ${sym_name}(\theta)${_slice_suffix(fixed_map)}",
            colorbar_spec=cbar_spec,
        )
        return fig, ax
    finally:
        if owned:
            sol_h.close()


def _subdivide_triangle_barycentric(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    n_sub: int,
) -> list[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Subdivide a 2D triangle into ``n_sub^2`` congruent sub-triangles keeping edges exact."""
    if n_sub <= 1:
        return [(p0, p1, p2)]
    inv = 1.0 / n_sub
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    grid: list[list[Tuple[float, float]]] = []
    for i in range(n_sub + 1):
        wi = i * inv
        grid.append(
            [
                ((1.0 - wi - j * inv) * x0 + wi * x1 + (j * inv) * x2, (1.0 - wi - j * inv) * y0 + wi * y1 + (j * inv) * y2)
                for j in range(n_sub - i + 1)
            ]
        )
    tris: list[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
    for i in range(n_sub):
        m_row = n_sub - i
        for j in range(m_row):
            a, b, c = grid[i][j], grid[i + 1][j], grid[i][j + 1]
            tris.append((a, b, c))
            if j + 1 < m_row:
                tris.append((b, grid[i + 1][j + 1], c))
    return tris


def plot_value_surface_3d(
    sol: SolutionSource,
    *,
    dims: Tuple[int, int] = (0, 1),
    fixed: Optional[Union[Mapping[int, float], Sequence[float], Any]] = None,
    bounds: Optional[Any] = None,
    ax: Optional[Any] = None,
    color_by: str = "value",
    cmap: Optional[str] = None,
    floor_cmap: Optional[str] = None,
    project_regions: bool = False,
    floor_offset: float = 0.24,
    show_seams: bool = True,
    seam_color: str = "#1E293B",
    seam_linewidth: float = 0.85,
    subdivide: int = 3,
    alpha: float = 0.95,
    elev: float = 28.0,
    azim: float = -54.0,
    max_polygons: int = 5000,
    colorbar: bool = True,
    labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Render an exact vector 3D piecewise-quadratic value function ``V*(theta)``.

    Requires stored value functions (solve with ``compute_value_fn=True``). Supports both
    continuous elevation shading (``color_by="value"``, default ``"YlGnBu"``) and per-region
    planar graph coloring (``color_by="region"``, default ``"nordic"``) with exact curved 3D
    switching seams and synchronized 2D floor projection.
    """
    np = _require_numpy()
    plt, _ = _require_matplotlib()
    from matplotlib.colors import Normalize  # type: ignore[import-not-found]
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # type: ignore[import-not-found]

    if color_by not in ("value", "region"):
        raise ValueError(f"`color_by` must be 'value' or 'region', got {color_by!r}")
    if max_polygons <= 0:
        raise ValueError(f"`max_polygons` must be positive, got {max_polygons}")
    if isinstance(subdivide, bool) or not isinstance(subdivide, int) or subdivide < 1 or subdivide > 12:
        raise ValueError(f"`subdivide` must be an integer in [1, 12], got {subdivide!r}")
    if not math.isfinite(floor_offset) or floor_offset < 0.0:
        raise ValueError(f"`floor_offset` must be finite and >= 0, got {floor_offset}")

    sol_h, owned = _open_solution_handle(sol)
    try:
        _, _, p, _, _ = sol_h.dims
        n_regions = int(sol_h.num_regions)
        if p < 2:
            raise ValueError(f"`plot_value_surface_3d` requires parameter dimension p >= 2, got p={p}")
        if not sol_h.has_value_fn:
            raise ValueError(
                "Solution does not store piecewise-quadratic value functions; "
                "re-solve with `compute_value_fn=True` (or `--value-fn` in CLI)."
            )
        if n_regions > max_polygons:
            raise ValueError(
                f"Solution has {n_regions} regions > max_polygons={max_polygons}; "
                f"increase `max_polygons` to render all value-function regions."
            )

        d0, d1 = _validate_dims(dims, p)
        geom = _load_geometry(sol)
        fixed_map = _resolve_fixed_values(p, (d0, d1), fixed, geom.lb_th, geom.ub_th)
        xb, yb = _resolve_bounds_2d(bounds, geom.lb_th, geom.ub_th, d0, d1)
        polys = _extract_polygons_2d_from_geom(geom, (d0, d1), fixed_map, xb, yb)
        fig, ax = _prepare_3d_axes(plt, ax)

        tri_verts_3d: list[Any] = []
        tri_vals: list[float] = []
        tri_poly_idx: list[int] = []
        tri_grads: list[Tuple[float, float]] = []
        seam_lines: list[Any] = []
        seen_seams: set[Tuple[int, int, int, int]] = set()
        seam_q = 1e6 / max(xb[1] - xb[0], yb[1] - yb[0], 1e-30)
        v_min, v_max = math.inf, -math.inf

        eff_sub = subdivide if len(polys) <= 120 else (min(subdivide, 2) if len(polys) <= 500 else 1)
        t_line = np.linspace(0.0, 1.0, max(6, eff_sub * 3))

        for p_idx, (rid, verts) in enumerate(polys):
            Q_full, c_full, d_full = sol_h.region_value_fn(rid)
            Q_arr = 0.5 * (np.asarray(Q_full, dtype=np.float64) + np.asarray(Q_full, dtype=np.float64).T)
            c_arr = np.asarray(c_full, dtype=np.float64)

            th_fixed = np.zeros(p, dtype=np.float64)
            for j, val in fixed_map.items():
                th_fixed[j] = val
            q00, q01, q11 = float(Q_arr[d0, d0]), float(Q_arr[d0, d1]), float(Q_arr[d1, d1])
            q_fix = Q_arr @ th_fixed
            c0, c1 = float(c_arr[d0] + q_fix[d0]), float(c_arr[d1] + q_fix[d1])
            d_eff = float(d_full + 0.5 * float(th_fixed @ q_fix) + float(c_arr @ th_fixed))

            def eval_v(x: float, y: float) -> float:
                return 0.5 * (q00 * x * x + 2.0 * q01 * x * y + q11 * y * y) + c0 * x + c1 * y + d_eff

            _, cx, cy = _polygon_area_and_centroid(verts)
            nv = verts.shape[0]
            for e in range(nv):
                p1 = (float(verts[e, 0]), float(verts[e, 1]))
                p2 = (float(verts[(e + 1) % nv, 0]), float(verts[(e + 1) % nv, 1]))
                for ta, tb, tc in _subdivide_triangle_barycentric((cx, cy), p1, p2, eff_sub):
                    za, zb, zc = eval_v(ta[0], ta[1]), eval_v(tb[0], tb[1]), eval_v(tc[0], tc[1])
                    v_min = min(v_min, za, zb, zc)
                    v_max = max(v_max, za, zb, zc)
                    tri_verts_3d.append([(ta[0], ta[1], za), (tb[0], tb[1], zb), (tc[0], tc[1], zc)])
                    mx, my = (ta[0] + tb[0] + tc[0]) / 3.0, (ta[1] + tb[1] + tc[1]) / 3.0
                    tri_vals.append(eval_v(mx, my))
                    tri_poly_idx.append(p_idx)
                    tri_grads.append((q00 * mx + q01 * my + c0, q01 * mx + q11 * my + c1))

                if show_seams:
                    ka = (int(round((p1[0] - xb[0]) * seam_q)), int(round((p1[1] - yb[0]) * seam_q)))
                    kb = (int(round((p2[0] - xb[0]) * seam_q)), int(round((p2[1] - yb[0]) * seam_q)))
                    edge_key = (ka[0], ka[1], kb[0], kb[1]) if ka <= kb else (kb[0], kb[1], ka[0], ka[1])
                    if edge_key not in seen_seams:
                        seen_seams.add(edge_key)
                        ex = p1[0] + t_line * (p2[0] - p1[0])
                        ey = p1[1] + t_line * (p2[1] - p1[1])
                        ez = 0.5 * (q00 * ex * ex + 2.0 * q01 * ex * ey + q11 * ey * ey) + c0 * ex + c1 * ey + d_eff
                        seam_lines.append(np.column_stack([ex, ey, ez]))

        if not tri_verts_3d:
            v_min, v_max = 0.0, 1.0
        v_span = max(v_max - v_min, 1e-9)
        x_span = max(xb[1] - xb[0], 1e-9)
        y_span = max(yb[1] - yb[0], 1e-9)

        light = (-0.38, -0.55, 0.74)
        lnrm = math.sqrt(sum(v * v for v in light))
        light_dir = (light[0] / lnrm, light[1] / lnrm, light[2] / lnrm)

        shared_cids: Optional[list[int]] = None
        if color_by == "region":
            reg_cmap = cmap if cmap is not None else "nordic"
            eff_floor_cmap = floor_cmap if floor_cmap is not None else reg_cmap
            pal = _palette_rgba_list(plt, reg_cmap)
            shared_cids = color_polygons_2d(polys, n_colors=len(pal)) if len(polys) > 1 else [0]
            cbar_spec = None
            tri_colors = []
            for p_idx, (gx, gy) in zip(tri_poly_idx, tri_grads):
                base_c = pal[shared_cids[p_idx] % len(pal)]
                nx, ny = -gx * (x_span / v_span) * 0.65, -gy * (y_span / v_span) * 0.65
                tri_colors.append(
                    _shade_rgba_lambert(
                        (base_c[0], base_c[1], base_c[2], alpha), nx, ny, 1.0, light_dir, ambient=0.78, diffuse=0.22
                    )
                )
        else:
            val_cmap = cmap if cmap is not None else "YlGnBu"
            eff_floor_cmap = floor_cmap if floor_cmap is not None else "nordic"
            cm_obj = _get_mpl_cmap(plt, val_cmap)
            norm_obj = Normalize(vmin=v_min, vmax=v_max)
            cbar_spec = (norm_obj, cm_obj) if colorbar else None
            tri_colors = []
            for val, (gx, gy) in zip(tri_vals, tri_grads):
                base_c = tuple(float(v) for v in cm_obj(norm_obj(val)))
                nx, ny = -gx * (x_span / v_span) * 0.65, -gy * (y_span / v_span) * 0.65
                tri_colors.append(
                    _shade_rgba_lambert(
                        (base_c[0], base_c[1], base_c[2], alpha), nx, ny, 1.0, light_dir, ambient=0.78, diffuse=0.22
                    )
                )

        z_floor = v_min - floor_offset * v_span
        if project_regions and polys:
            _add_floor_projection_3d(
                ax, polys, xb, yb, z_floor, plt=plt, palette_name=eff_floor_cmap, alpha=0.84, color_ids=shared_cids
            )

        if tri_verts_3d:
            _add_collection3d(
                ax,
                Poly3DCollection(tri_verts_3d, facecolors=tri_colors, edgecolors=tri_colors, linewidths=0.35, zsort="average"),
            )

        if show_seams and seam_lines:
            lift = 0.0025 * v_span
            _add_collection3d(
                ax,
                Line3DCollection(
                    [seg + np.array([0.0, 0.0, lift]) for seg in seam_lines],
                    colors=seam_color,
                    linewidths=seam_linewidth,
                    alpha=0.80,
                ),
            )

        _finalize_3d_axes(
            fig,
            ax,
            xb,
            yb,
            v_min,
            v_max,
            z_floor,
            project_regions=project_regions,
            elev=elev,
            azim=azim,
            xlabel=labels[0] if labels and len(labels) >= 1 else rf"$\theta_{{{d0}}}$",
            ylabel=labels[1] if labels and len(labels) >= 2 else rf"$\theta_{{{d1}}}$",
            zlabel=labels[2] if labels and len(labels) >= 3 else r"$V^*(\theta)$",
            title=title if title is not None else rf"Piecewise-Quadratic Value Function $V^*(\theta)${_slice_suffix(fixed_map)}",
            colorbar_spec=cbar_spec,
        )
        return fig, ax
    finally:
        if owned:
            sol_h.close()


__all__ = [
    "PALETTES",
    "apply_publication_style",
    "color_polygons_2d",
    "plot_control_law",
    "plot_control_surface_3d",
    "plot_regions",
    "plot_value_surface_3d",
    "region_intervals_1d",
    "region_polygons_2d",
    "save_figure",
]
