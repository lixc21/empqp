"""Generate documentation SVG figures for empQP.

Geometry and surface plots are computed live by ``empqp`` (with independent verification)
and rendered to vector SVG via ``empqp.viz``; the benchmark overview plot summarizes
recorded ``empqp-bench v1.0`` measurements.

Usage:
    python scripts/generate_doc_figures.py \\
        --svg-dir guide/assets/figures \\
        --png-dir /tmp/empqp_viz_preview
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

# Fallback to the source checkout only when empqp is not already installed.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_PKG = _REPO_ROOT / "bindings" / "python"
if _PY_PKG.is_dir() and str(_PY_PKG) not in sys.path:
    sys.path.append(str(_PY_PKG))

import empqp  # noqa: E402
from empqp.viz import (  # noqa: E402
    PALETTES,
    apply_publication_style,
    color_polygons_2d,
    plot_control_surface_3d,
    plot_regions,
    plot_value_surface_3d,
    region_polygons_2d,
    save_figure,
)


def _save_both(
    fig: plt.Figure,
    name: str,
    svg_dir: Path,
    png_dir: Path | None,
    dpi: int,
) -> tuple[Path, Path | None]:
    svg_path = save_figure(fig, svg_dir / f"{name}.svg", svg_fonttype="path", pad_inches=0.12)
    svg_bytes = svg_path.read_bytes()
    if b"\r\n" in svg_bytes:
        svg_path.write_bytes(svg_bytes.replace(b"\r\n", b"\n"))
    png_path = None
    if png_dir is not None:
        png_path = save_figure(fig, png_dir / f"{name}.png", dpi=dpi, pad_inches=0.12)
    plt.close(fig)
    return svg_path, png_path


# ---------------------------------------------------------------------------
# Figure 1: Hero Diptych — 2D Critical-Region Partition + Exact 3D Control Law
# ---------------------------------------------------------------------------


def make_hero_mpc_2d_3d(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """2D constrained double-integrator MPC: luminous nordic 2D partition + 1-to-1 region-colored 3D surface."""
    t0 = time.perf_counter()
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.125], [0.5]], dtype=np.float64)
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.06]], dtype=np.float64)
    P = np.array([[11.0, 2.8], [2.8, 4.6]], dtype=np.float64)

    prob, _ = empqp.build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=6,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-4.5, -2.2],
        x_max=[4.5, 2.2],
    )
    try:
        sol, stats = prob.solve(threads=4, verify=True)
        assert sol is not None and stats.verify_passed, f"Hero MPC failed verify: {stats}"
        with sol:
            fig = plt.figure(figsize=(13.2, 5.1), facecolor="#FFFFFF")
            gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.04)
            fig.subplots_adjust(left=0.06, right=0.92, bottom=0.12, top=0.91)

            ax2d = fig.add_subplot(gs[0, 0])
            ax3d = fig.add_subplot(gs[0, 1], projection="3d")

            plot_regions(
                sol,
                ax=ax2d,
                cmap="nordic",
                graph_coloring=True,
                infeasible_hatch=True,
                alpha=1.0,
                labels=[r"$x_1$", r"$x_2$"],
                title="2D Partition",
            )

            plot_control_surface_3d(
                sol,
                ax=ax3d,
                output_index=0,
                use_output_map=True,
                color_by="region",
                cmap="nordic",
                project_regions=False,
                elev=27.0,
                azim=-48.0,
                colorbar=False,
                labels=[r"$x_1$", r"$x_2$", r"$u_0^*(x_0)$"],
                title="3D Control Law",
            )
            ax3d.set_box_aspect((1.05, 1.05, 0.72), zoom=0.96)

            svg_p, png_p = _save_both(fig, "hero_mpc_2d_3d", svg_dir, png_dir, dpi)
            return {
                "name": "hero_mpc_2d_3d",
                "n_cr": sol.num_regions,
                "max_kkt": stats.max_kkt_residual,
                "elapsed_s": time.perf_counter() - t0,
                "svg": svg_p,
                "png": png_p,
            }
    finally:
        prob.close()


# ---------------------------------------------------------------------------
# Figure 1b: Standalone Pure 3D Region-Colored Piecewise-Affine Control Surface
# ---------------------------------------------------------------------------


def make_control_surface_3d_standalone(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Standalone large-format 3D vector control surface with per-region graph coloring."""
    t0 = time.perf_counter()
    Ad = np.array([[1.0, 0.55], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.15125], [0.55]], dtype=np.float64)
    Q = np.diag([3.5, 1.0])
    R = np.array([[0.08]], dtype=np.float64)
    P = np.array([[9.5, 2.4], [2.4, 4.2]], dtype=np.float64)

    prob, _ = empqp.build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=5,
        P=P,
        u_min=-1.0,
        u_max=1.0,
        x_min=[-4.0, -2.0],
        x_max=[4.0, 2.0],
    )
    try:
        sol, stats = prob.solve(threads=4, verify=True)
        assert sol is not None and stats.verify_passed, f"Standalone 3D failed verify: {stats}"
        with sol:
            fig = plt.figure(figsize=(8.6, 6.0), facecolor="#FFFFFF")
            fig.subplots_adjust(left=0.03, right=0.86, bottom=0.05, top=0.96)
            ax = fig.add_subplot(111, projection="3d")
            plot_control_surface_3d(
                sol,
                ax=ax,
                output_index=0,
                use_output_map=True,
                color_by="region",
                cmap="tol_light",
                project_regions=False,
                show_edges=True,
                linewidth=0.68,
                alpha=1.0,
                elev=29.0,
                azim=-46.0,
                colorbar=False,
                labels=[r"$x_1$", r"$x_2$", r"$u_0^*(x_0)$"],
                title="",
            )
            svg_p, png_p = _save_both(fig, "control_surface_3d_standalone", svg_dir, png_dir, dpi)
            return {
                "name": "control_surface_3d_standalone",
                "n_cr": sol.num_regions,
                "max_kkt": stats.max_kkt_residual,
                "elapsed_s": time.perf_counter() - t0,
                "svg": svg_p,
                "png": png_p,
            }
    finally:
        prob.close()


# ---------------------------------------------------------------------------
# Figure 2: Ultra-Dense Vector Mosaic (2,000+ Exact Regions + 5x Vector Zoom)
# ---------------------------------------------------------------------------


def make_dense_partition_2d(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Ultra-dense 2D explicit partition (~2,000-3,500 regions) with magnified vector zoom inset."""
    t0 = time.perf_counter()
    # Coupled damped 2-state, 2-input MPC over horizon N=10 with box + diamond stage constraints:
    # rich, intricate multi-scale facet structure directly in 2D parameter space (~2,000+ CRs).
    Ad = np.array([[0.94, 0.36], [-0.28, 0.92]], dtype=np.float64)
    Bd = np.array([[0.22, 0.08], [0.09, 0.25]], dtype=np.float64)
    Q = np.array([[3.2, 0.4], [0.4, 2.4]], dtype=np.float64)
    R = np.array([[0.12, 0.03], [0.03, 0.14]], dtype=np.float64)
    P = np.array([[7.5, 1.2], [1.2, 6.2]], dtype=np.float64)

    # Diagonal stage constraints on (u1 +/- u2) create rich octahedral switching facets
    G_x = np.zeros((4, 2), dtype=np.float64)
    G_u = np.array(
        [[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
        dtype=np.float64,
    )
    g_stage = np.array([1.25, 1.25, 1.25, 1.25], dtype=np.float64)

    prob, _ = empqp.build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=10,
        P=P,
        u_min=[-0.85, -0.85],
        u_max=[0.85, 0.85],
        x_min=[-3.5, -3.5],
        x_max=[3.5, 3.5],
        G_x=G_x,
        G_u=G_u,
        g_stage=g_stage,
    )
    try:
        sol, stats = prob.solve(threads=4, verify=True)
        assert sol is not None and stats.verify_passed, f"Dense 2D failed verify: {stats}"
        with sol:
            polys = region_polygons_2d(sol, max_regions=25000)
            palette = PALETTES["ocean"]
            n_c = len(palette)
            cids = color_polygons_2d(polys, n_colors=n_c)

            # Pick the highest-density 2D zoom window on the right half (x_1 > 0.4) so leader lines
            # travel cleanly across the gutter without crossing the main partition.
            xs_c = np.array([float(v[:, 0].mean()) for _, v in polys])
            ys_c = np.array([float(v[:, 1].mean()) for _, v in polys])
            zoom_w, zoom_h = 1.15, 1.15
            best_cnt = -1
            best_center = (1.35, -1.65)
            for cx in np.linspace(0.65, 2.25, 13):
                for cy in np.linspace(-2.1, 2.1, 17):
                    cnt = int(
                        np.sum(
                            (xs_c >= cx - 0.5 * zoom_w)
                            & (xs_c <= cx + 0.5 * zoom_w)
                            & (ys_c >= cy - 0.5 * zoom_h)
                            & (ys_c <= cy + 0.5 * zoom_h)
                        )
                    )
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_center = (float(cx), float(cy))

            zx0, zx1 = best_center[0] - 0.5 * zoom_w, best_center[0] + 0.5 * zoom_w
            zy0, zy1 = best_center[1] - 0.5 * zoom_h, best_center[1] + 0.5 * zoom_h

            fig = plt.figure(figsize=(13.2, 5.5), facecolor="#FFFFFF")
            gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.18)
            fig.subplots_adjust(left=0.055, right=0.97, bottom=0.11, top=0.91)
            ax_full = fig.add_subplot(gs[0, 0])
            ax_zoom = fig.add_subplot(gs[0, 1])

            # Left panel: full ultra-dense partition using precomputed graph colors
            from matplotlib.colors import to_rgba

            rgba_pal = [to_rgba(c) for c in palette]
            facecolors = [rgba_pal[c % n_c] for c in cids]
            ax_full.set_facecolor("#F4F6F8")
            ax_full.add_patch(
                Rectangle(
                    (-3.5, -3.5),
                    7.0,
                    7.0,
                    facecolor="#F4F6F8",
                    edgecolor="#DDE3EA",
                    hatch="///",
                    linewidth=0.0,
                    zorder=0.2,
                )
            )
            lw_full = 0.16 if len(polys) >= 1500 else 0.22
            ax_full.add_collection(
                PolyCollection(
                    [v for _, v in polys],
                    facecolors=facecolors,
                    edgecolors="#FFFFFF",
                    linewidths=lw_full,
                    alpha=1.0,
                    zorder=2.0,
                )
            )
            ax_full.set_xlim(-3.5, 3.5)
            ax_full.set_ylim(-3.5, 3.5)
            ax_full.set_aspect("equal", adjustable="box")
            ax_full.set_xlabel(r"$x_1$")
            ax_full.set_ylabel(r"$x_2$")
            ax_full.set_title(f"{len(polys):,} Regions")
            apply_publication_style(ax_full, is_3d=False)

            # Callout rectangle on left panel
            ax_full.add_patch(
                Rectangle(
                    (zx0, zy0),
                    zoom_w,
                    zoom_h,
                    facecolor="none",
                    edgecolor="#0F172A",
                    linewidth=1.55,
                    linestyle="-",
                    zorder=5.0,
                )
            )

            # Right panel: exact vector clipped polygons inside the zoom box with consistent colors
            rid_to_color = {rid: rgba_pal[c % n_c] for (rid, _), c in zip(polys, cids)}
            zoom_polys = region_polygons_2d(
                sol, bounds=((zx0, zx1), (zy0, zy1)), max_regions=25000
            )
            ax_zoom.set_facecolor("#F4F6F8")
            ax_zoom.add_collection(
                PolyCollection(
                    [v for _, v in zoom_polys],
                    facecolors=[rid_to_color.get(rid, rgba_pal[rid % n_c]) for rid, _ in zoom_polys],
                    edgecolors="#1E293B",
                    linewidths=0.45,
                    alpha=1.0,
                    zorder=2.0,
                )
            )
            ax_zoom.set_xlim(zx0, zx1)
            ax_zoom.set_ylim(zy0, zy1)
            ax_zoom.set_aspect("equal", adjustable="box")
            ax_zoom.set_xlabel(r"$x_1$")
            ax_zoom.set_ylabel(r"$x_2$")
            ax_zoom.set_title("6× Zoom")
            apply_publication_style(ax_zoom, is_3d=False)
            for sp in ("top", "right", "left", "bottom"):
                ax_zoom.spines[sp].set_visible(True)
                ax_zoom.spines[sp].set_color("#0F172A")
                ax_zoom.spines[sp].set_linewidth(1.1)

            # Clean dashed leader lines from zoom rectangle to magnified axes
            for xyA, xyB in [((zx1, zy1), (zx0, zy1)), ((zx1, zy0), (zx0, zy0))]:
                con = ConnectionPatch(
                    xyA=xyA,
                    xyB=xyB,
                    coordsA="data",
                    coordsB="data",
                    axesA=ax_full,
                    axesB=ax_zoom,
                    color="#475569",
                    linewidth=0.95,
                    linestyle="--",
                    alpha=0.80,
                )
                fig.add_artist(con)

            svg_p, png_p = _save_both(fig, "dense_partition_2d", svg_dir, png_dir, dpi)
            return {
                "name": "dense_partition_2d",
                "n_cr": len(polys),
                "zoom_n_cr": len(zoom_polys),
                "max_kkt": stats.max_kkt_residual,
                "elapsed_s": time.perf_counter() - t0,
                "svg": svg_p,
                "png": png_p,
            }
    finally:
        prob.close()


# ---------------------------------------------------------------------------
# Figure 3: Domain Geometry Triptych — Infeasible Corners | Polytope | Open View
# ---------------------------------------------------------------------------


def make_domain_geometry_showcase(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Triptych: (A) Bounded box with infeasible corners, (B) Octagonal polytope domain, (C) Semi-unbounded cone view."""
    t0 = time.perf_counter()
    fig = plt.figure(figsize=(15.0, 4.4), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, wspace=0.22)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.15, top=0.88)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # (A) Bounded box with large infeasible corners (strictly state-constrained double integrator)
    Ad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.5], [1.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.15]], dtype=np.float64)
    P = np.array([[2.5, 1.1], [1.1, 2.2]], dtype=np.float64)
    prob_a, _ = empqp.build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=5,
        P=P,
        u_min=-0.9,
        u_max=0.9,
        x_min=[-4.0, -2.0],
        x_max=[4.0, 2.0],
    )
    try:
        sol_a, st_a = prob_a.solve(threads=4, verify=True)
        assert sol_a is not None and st_a.verify_passed
        n_a = sol_a.num_regions
        with sol_a:
            plot_regions(
                sol_a,
                ax=ax_a,
                cmap="nordic",
                infeasible_hatch=True,
                labels=[r"$x_1$", r"$x_2$"],
                title="(a) Bounded",
            )
    finally:
        prob_a.close()

    # (B) Non-box octagonal polyhedral parameter domain G_th @ theta <= h_th
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False) + np.pi / 8.0
    G_th = np.column_stack([np.cos(angles), np.sin(angles)])
    h_th = np.full(8, 2.2, dtype=np.float64)
    H_b = np.array([[2.4, 0.6, -0.3], [0.6, 1.8, 0.4], [-0.3, 0.4, 1.5]], dtype=np.float64)
    F_b = np.array([[-1.4, -0.3], [0.2, -1.5], [-0.7, 0.9]], dtype=np.float64)
    A_b = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 0.5],
            [-1.0, -1.0, -0.5],
            [1.0, -0.8, 0.6],
            [-1.0, 0.8, -0.6],
        ],
        dtype=np.float64,
    )
    b_b = np.array([0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 1.1, 1.1, 1.0, 1.0], dtype=np.float64)
    with empqp.Problem.from_dense(
        H=H_b,
        c=np.zeros(3),
        F=F_b,
        A=A_b,
        b=b_b,
        lb_th=np.array([-2.6, -2.6]),
        ub_th=np.array([2.6, 2.6]),
        G_th=G_th,
        h_th=h_th,
    ) as prob_b:
        sol_b, st_b = prob_b.solve(threads=4, verify=True)
        assert sol_b is not None and st_b.verify_passed
        n_b = sol_b.num_regions
        with sol_b:
            plot_regions(
                sol_b,
                ax=ax_b,
                cmap="tol_light",
                infeasible_hatch=True,
                domain_polytope=(G_th, h_th),
                labels=[r"$\theta_1$", r"$\theta_2$"],
                title="(b) Polyhedral",
            )
            ax_b.set_aspect("equal", adjustable="box")

    # (C) Semi-unbounded cone-like partition extending cleanly toward +inf on right and top
    H_c = np.array(
        [
            [2.2, 0.45, -0.25, 0.15],
            [0.45, 1.7, 0.35, -0.20],
            [-0.25, 0.35, 1.5, 0.30],
            [0.15, -0.20, 0.30, 1.8],
        ],
        dtype=np.float64,
    )
    F_c = np.array([[-1.2, -0.2], [-0.2, -1.3], [0.5, -0.8], [-0.7, 0.6]], dtype=np.float64)
    A_c = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [1.0, 0.7, 0.4, -0.3],
            [0.5, 1.0, -0.6, 0.4],
            [-0.4, 0.8, 1.0, 0.5],
            [0.6, -0.5, 0.3, 1.0],
        ],
        dtype=np.float64,
    )
    # Parameter-dependent upper bounds generate rich unbounded polyhedral rays opening into (+inf, +inf)
    b_c = np.array([0.85, 0.85, 0.85, 0.85, 0.75, 0.75, 0.75, 0.75, 1.15, 1.10, 1.05, 1.00], dtype=np.float64)
    B_c = np.array(
        [
            [0.32, 0.0],
            [0.0, 0.32],
            [0.18, 0.14],
            [0.12, 0.22],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.38, 0.18],
            [0.12, 0.42],
            [0.24, 0.16],
            [0.28, 0.10],
        ],
        dtype=np.float64,
    )
    # Solve over an enlarged box [0, 8]^2 and render cropped open viewport [0, 4]^2
    with empqp.Problem.from_dense(
        H=H_c,
        c=np.zeros(4),
        F=F_c,
        A=A_c,
        b=b_c,
        S=B_c,
        lb_th=np.array([0.0, 0.0]),
        ub_th=np.array([8.0, 8.0]),
    ) as prob_c:
        sol_c, st_c = prob_c.solve(threads=4, verify=True)
        assert sol_c is not None and st_c.verify_passed
        with sol_c:
            polys_c = region_polygons_2d(sol_c, bounds=((0.0, 4.0), (0.0, 4.0)))
            n_c = len(polys_c)
            plot_regions(
                sol_c,
                ax=ax_c,
                bounds=((0.0, 4.0), (0.0, 4.0)),
                cmap="nordic",
                infeasible_hatch=False,
                unbounded_sides=("right", "top"),
                labels=[r"$\theta_1 \geq 0$", r"$\theta_2 \geq 0$"],
                title="(c) Unbounded",
            )
            ax_c.set_aspect("equal", adjustable="box")

    svg_p, png_p = _save_both(fig, "domain_geometry_showcase", svg_dir, png_dir, dpi)
    return {
        "name": "domain_geometry_showcase",
        "n_cr": (n_a, n_b, n_c),
        "elapsed_s": time.perf_counter() - t0,
        "svg": svg_p,
        "png": png_p,
    }


# ---------------------------------------------------------------------------
# Figure 4: Convex Piecewise-Quadratic Value Function V*(theta) — 3D + 2D Contours
# ---------------------------------------------------------------------------


def _build_uncondensed_mpc_for_convex_value_fn() -> empqp.Problem:
    """Build uncondensed equality-constrained linear MPC so V*(x_0) >= 0 is the exact convex Bellman cost.

    Decision vector z = [x_0, x_1, ..., x_N, u_0, ..., u_{N-1}] with H = blkdiag(Q, ..., P, R, ...) > 0,
    F = 0, c = 0, equality constraints x_0 = theta and x_{k+1} = A x_k + B u_k, so the mpQP optimal
    objective V*(theta) is strictly convex, non-negative, with V*(0) = 0.
    """
    Ad = np.array([[1.0, 0.6], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.18], [0.6]], dtype=np.float64)
    Q = np.diag([2.5, 1.0])
    R = np.array([[0.12]], dtype=np.float64)
    P = np.array([[6.0, 1.6], [1.6, 3.0]], dtype=np.float64)
    N = 5
    nx, nu = 2, 1
    n_x_tot = (N + 1) * nx
    n_u_tot = N * nu
    n_z = n_x_tot + n_u_tot

    H = np.zeros((n_z, n_z), dtype=np.float64)
    for k in range(N):
        H[k * nx : (k + 1) * nx, k * nx : (k + 1) * nx] = Q
    H[N * nx : (N + 1) * nx, N * nx : (N + 1) * nx] = P
    for k in range(N):
        iu = n_x_tot + k * nu
        H[iu : iu + nu, iu : iu + nu] = R

    # Equality constraints: x_0 = theta  and  x_{k+1} - A x_k - B u_k = 0  (k = 0..N-1)
    n_eq = (N + 1) * nx
    A_eq = np.zeros((n_eq, n_z), dtype=np.float64)
    b_eq = np.zeros(n_eq, dtype=np.float64)
    S_eq = np.zeros((n_eq, nx), dtype=np.float64)
    A_eq[0:nx, 0:nx] = np.eye(nx)
    S_eq[0:nx, :] = np.eye(nx)
    for k in range(N):
        r0 = (k + 1) * nx
        A_eq[r0 : r0 + nx, (k + 1) * nx : (k + 2) * nx] = np.eye(nx)
        A_eq[r0 : r0 + nx, k * nx : (k + 1) * nx] = -Ad
        iu = n_x_tot + k * nu
        A_eq[r0 : r0 + nx, iu : iu + nu] = -Bd

    # Inequality constraints: |u_k| <= 1.0 (k=0..N-1), |x_k| <= [3.5, 2.0] (k=1..N)
    A_rows = []
    b_rows = []
    for k in range(N):
        iu = n_x_tot + k * nu
        for sgn in (1.0, -1.0):
            row = np.zeros(n_z, dtype=np.float64)
            row[iu] = sgn
            A_rows.append(row)
            b_rows.append(1.0)
    x_lim = (3.5, 2.0)
    for k in range(1, N + 1):
        for j in range(nx):
            for sgn in (1.0, -1.0):
                row = np.zeros(n_z, dtype=np.float64)
                row[k * nx + j] = sgn
                A_rows.append(row)
                b_rows.append(x_lim[j])

    return empqp.Problem.from_dense(
        H=H,
        c=np.zeros(n_z, dtype=np.float64),
        F=np.zeros((n_z, nx), dtype=np.float64),
        A=np.vstack(A_rows),
        b=np.array(b_rows, dtype=np.float64),
        S=np.zeros((len(b_rows), nx), dtype=np.float64),
        A_eq=A_eq,
        b_eq=b_eq,
        S_eq=S_eq,
        lb_th=np.array([-3.5, -2.0], dtype=np.float64),
        ub_th=np.array([3.5, 2.0], dtype=np.float64),
    )


def make_value_surface_3d(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Diptych: exact 3D convex piecewise-quadratic V*(theta) >= 0 + 2D iso-cost contours with region boundaries."""
    t0 = time.perf_counter()
    prob = _build_uncondensed_mpc_for_convex_value_fn()
    try:
        sol, stats = prob.solve(threads=4, verify=True, compute_value_fn=True)
        assert sol is not None and stats.verify_passed and sol.has_value_fn
        with sol:
            fig = plt.figure(figsize=(13.2, 5.1), facecolor="#FFFFFF")
            gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.14)
            fig.subplots_adjust(left=0.04, right=0.94, bottom=0.12, top=0.91)

            ax3d = fig.add_subplot(gs[0, 0], projection="3d")
            ax2d = fig.add_subplot(gs[0, 1])

            plot_value_surface_3d(
                sol,
                ax=ax3d,
                cmap="YlGnBu",
                project_regions=False,
                show_seams=True,
                seam_color="#1E293B",
                seam_linewidth=0.72,
                subdivide=2,
                elev=27.0,
                azim=-52.0,
                colorbar=False,
                labels=[r"$x_1$", r"$x_2$", r"$V^*(x_0)$"],
                title="3D Value Surface",
            )
            ax3d.set_box_aspect((1.05, 1.05, 0.72), zoom=0.96)

            # Right panel: exact 2D filled contours of V*(x_0) overlaid with exact vector region boundaries
            grid_res = 220
            xs = np.linspace(-3.5, 3.5, grid_res)
            ys = np.linspace(-2.0, 2.0, grid_res)
            X, Y = np.meshgrid(xs, ys)
            pts = np.column_stack([X.ravel(), Y.ravel()])
            with sol.evaluator(fallback=empqp.FallbackPolicy.EXPLICIT_ONLY) as ev:
                batch = ev.eval_batch(pts, threads=4)

            hit = batch.status == int(empqp.EvalStatus.HIT_EXPLICIT)
            v_flat = np.full(pts.shape[0], np.nan, dtype=np.float64)
            if np.any(hit):
                rids_hit = batch.region_ids[hit]
                uniq_rids = np.unique(rids_hit)
                for rid in uniq_rids.tolist():
                    mask_r = hit & (batch.region_ids == rid)
                    Q_r, c_r, d_r = sol.region_value_fn(int(rid))
                    th_r = pts[mask_r]
                    v_flat[mask_r] = (
                        0.5 * np.einsum("ij,jk,ik->i", th_r, Q_r, th_r)
                        + th_r @ c_r
                        + float(d_r)
                    )
            V_grid = v_flat.reshape(grid_res, grid_res)

            ax2d.set_facecolor("#F4F6F8")
            ax2d.add_patch(
                Rectangle(
                    (-3.5, -2.0),
                    7.0,
                    4.0,
                    facecolor="#F4F6F8",
                    edgecolor="#DDE3EA",
                    hatch="///",
                    linewidth=0.0,
                    zorder=0.2,
                )
            )
            vmin = 0.0
            vmax = float(np.ceil(np.nanmax(V_grid) / 5.0) * 5.0)
            levels = np.linspace(vmin, vmax, 17)
            cf = ax2d.contourf(X, Y, V_grid, levels=levels, cmap="YlGnBu", alpha=0.94, zorder=1.5)
            ax2d.contour(X, Y, V_grid, levels=levels, colors="#FFFFFF", linewidths=0.55, alpha=0.55, zorder=2.0)

            polys = region_polygons_2d(sol)
            ax2d.add_collection(
                PolyCollection(
                    [v for _, v in polys],
                    facecolors="none",
                    edgecolors="#1E293B",
                    linewidths=0.58,
                    alpha=0.72,
                    zorder=3.0,
                )
            )
            cbar = fig.colorbar(cf, ax=ax2d, fraction=0.046, pad=0.04)
            cbar.set_ticks(np.arange(0.0, vmax + 1e-9, 10.0))
            cbar.set_label(r"$V^*(x_0)$", fontsize=9.5, color="#1E293B")
            cbar.ax.tick_params(labelsize=8.2, colors="#334155")
            cbar.outline.set_linewidth(0.6)
            cbar.outline.set_edgecolor("#94A3B8")

            ax2d.set_xlim(-3.5, 3.5)
            ax2d.set_ylim(-2.0, 2.0)
            ax2d.set_xlabel(r"$x_1$")
            ax2d.set_ylabel(r"$x_2$")
            ax2d.set_title("2D Contours")
            apply_publication_style(ax2d, is_3d=False)

            svg_p, png_p = _save_both(fig, "value_surface_3d", svg_dir, png_dir, dpi)
            return {
                "name": "value_surface_3d",
                "n_cr": sol.num_regions,
                "max_kkt": stats.max_kkt_residual,
                "elapsed_s": time.perf_counter() - t0,
                "svg": svg_p,
                "png": png_p,
            }
    finally:
        prob.close()


# ---------------------------------------------------------------------------
# Figure 5: Pure Multi-Parametric LP (H = 0) — 1-Norm Fuel-Optimal MPC
# ---------------------------------------------------------------------------


def _build_l1_fuel_optimal_mplp() -> empqp.Problem:
    """Build a pure mpLP (H = None) for 1-norm minimum-fuel double-integrator MPC (N = 4).

    Decision vector z = [u_0..u_{N-1}, t_0..t_{N-1}, s_{1,1..N,2}] (epigraph bounds |u_k| <= t_k,
    |x_k| <= s_k), parameter theta = x_0 in [-3, 3] x [-1.8, 1.8].
    """
    Ad = np.array([[1.0, 0.65], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.21125], [0.65]], dtype=np.float64)
    N = 4
    nx, nu = 2, 1
    # z layout: u (N) | t_u (N) | s_x (2*N)  -> total n = 4*N = 16
    n_u = N * nu
    n_t = N * nu
    n_s = N * nx
    n_z = n_u + n_t + n_s

    # Precompute prediction matrices x_k = A^k x_0 + sum_{j<k} A^{k-1-j} B u_j for k = 1..N
    Phi = np.zeros((N * nx, nx), dtype=np.float64)
    Gamma = np.zeros((N * nx, N * nu), dtype=np.float64)
    A_pow = np.eye(nx, dtype=np.float64)
    for k in range(1, N + 1):
        A_pow = A_pow @ Ad
        Phi[(k - 1) * nx : k * nx, :] = A_pow
        for j in range(k):
            Gamma[(k - 1) * nx : k * nx, j * nu : (j + 1) * nu] = (
                np.linalg.matrix_power(Ad, k - 1 - j) @ Bd
            )

    # Linear objective: sum w_u * t_k + sum w_x * s_k (higher terminal weight on x_N)
    c = np.zeros(n_z, dtype=np.float64)
    c[n_u : n_u + n_t] = 0.25  # fuel penalty |u_k|
    for k in range(N):
        w = np.array([2.2, 1.4]) if k == N - 1 else np.array([1.0, 0.55])
        c[n_u + n_t + 2 * k : n_u + n_t + 2 * k + 2] = w

    A_rows = []
    b_rows = []
    B_rows = []

    def add_row(a_vec: np.ndarray, b_val: float, B_vec: np.ndarray) -> None:
        A_rows.append(a_vec)
        b_rows.append(b_val)
        B_rows.append(B_vec)

    # 1) Input bounds |u_k| <= 1.0 and epigraph +/- u_k - t_k <= 0
    for k in range(N):
        a1 = np.zeros(n_z)
        a1[k] = 1.0
        add_row(a1, 1.0, np.zeros(2))
        a2 = np.zeros(n_z)
        a2[k] = -1.0
        add_row(a2, 1.0, np.zeros(2))

        e1 = np.zeros(n_z)
        e1[k] = 1.0
        e1[n_u + k] = -1.0
        add_row(e1, 0.0, np.zeros(2))
        e2 = np.zeros(n_z)
        e2[k] = -1.0
        e2[n_u + k] = -1.0
        add_row(e2, 0.0, np.zeros(2))

    # 2) State box bounds |x_k| <= [3.0, 1.8] and epigraph +/- x_k - s_k <= 0
    x_lim = np.array([3.0, 1.8], dtype=np.float64)
    for idx in range(N * nx):
        g_row = Gamma[idx, :]
        p_row = Phi[idx, :]
        lim = float(x_lim[idx % nx])

        # x_k <= lim  => Gamma u <= lim - Phi x_0  => A u <= b + B x_0 with B = -Phi
        a_hi = np.zeros(n_z)
        a_hi[:n_u] = g_row
        add_row(a_hi, lim, -p_row)

        a_lo = np.zeros(n_z)
        a_lo[:n_u] = -g_row
        add_row(a_lo, lim, p_row)

        # +x_k - s_k <= 0
        s_pos = np.zeros(n_z)
        s_pos[:n_u] = g_row
        s_pos[n_u + n_t + idx] = -1.0
        add_row(s_pos, 0.0, -p_row)

        # -x_k - s_k <= 0
        s_neg = np.zeros(n_z)
        s_neg[:n_u] = -g_row
        s_neg[n_u + n_t + idx] = -1.0
        add_row(s_neg, 0.0, p_row)

    return empqp.Problem.from_dense(
        H=None,  # pure mpLP!
        c=c,
        F=np.zeros((n_z, 2), dtype=np.float64),
        A=np.vstack(A_rows),
        b=np.array(b_rows, dtype=np.float64),
        S=np.vstack(B_rows),
        lb_th=np.array([-3.0, -1.8], dtype=np.float64),
        ub_th=np.array([3.0, 1.8], dtype=np.float64),
        u_map_C=np.eye(1, n_z, dtype=np.float64),
    )


def make_psd_mplp_showcase(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Diptych: pure mpLP (H = 0) 1-norm minimum-fuel MPC — 2D partition + exact 3D control surface."""
    t0 = time.perf_counter()
    with _build_l1_fuel_optimal_mplp() as prob:
        sol, stats = prob.solve(threads=4, verify=True)
        assert sol is not None and stats.verify_passed, f"mpLP failed verify: {stats}"
        with sol:
            fig = plt.figure(figsize=(13.2, 5.1), facecolor="#FFFFFF")
            gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.04)
            fig.subplots_adjust(left=0.06, right=0.92, bottom=0.12, top=0.91)

            ax2d = fig.add_subplot(gs[0, 0])
            ax3d = fig.add_subplot(gs[0, 1], projection="3d")

            plot_regions(
                sol,
                ax=ax2d,
                cmap="tol_light",
                graph_coloring=True,
                infeasible_hatch=True,
                alpha=1.0,
                labels=[r"$x_1$", r"$x_2$"],
                title="mpLP Partition",
            )

            plot_control_surface_3d(
                sol,
                ax=ax3d,
                output_index=0,
                use_output_map=True,
                color_by="region",
                cmap="tol_light",
                project_regions=False,
                elev=28.0,
                azim=-46.0,
                colorbar=False,
                labels=[r"$x_1$", r"$x_2$", r"$u_0^*(x_0)$"],
                title="3D Control Law",
            )
            ax3d.set_box_aspect((1.05, 1.05, 0.72), zoom=0.96)

            svg_p, png_p = _save_both(fig, "psd_mplp_showcase", svg_dir, png_dir, dpi)
            return {
                "name": "psd_mplp_showcase",
                "n_cr": sol.num_regions,
                "max_kkt": stats.max_kkt_residual,
                "elapsed_s": time.perf_counter() - t0,
                "svg": svg_p,
                "png": png_p,
            }


# ---------------------------------------------------------------------------
# Figure 6: Verified empqp-bench v1.0 Overview (192 Core + 15 Online + Frontier)
# ---------------------------------------------------------------------------


def make_benchmark_overview(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Minimalist diptych of real, reproducible empqp-bench v1.0 measurements."""
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
    from matplotlib.ticker import FixedLocator, NullFormatter

    t0 = time.perf_counter()

    def _add_inline_label(
        ax: plt.Axes,
        x: float,
        y: float,
        segments: list[tuple[str, float, str, str]],
        *,
        pad_pts: float = 6.0,
        sep: float = 3.5,
    ) -> None:
        areas = [
            TextArea(
                text,
                textprops=dict(
                    fontsize=fs,
                    fontweight=fw,
                    color=color,
                    family="sans-serif",
                ),
            )
            for text, fs, fw, color in segments
        ]
        pack = HPacker(children=areas, align="baseline", pad=0.0, sep=sep)
        ab = AnnotationBbox(
            pack,
            (x, y),
            xybox=(pad_pts, 0.0),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(0.0, 0.5),
            frameon=True,
            pad=0.10,
            bboxprops=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=4.0,
        )
        ax.add_artist(ab)

    fig = plt.figure(figsize=(12.2, 3.45), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.22], wspace=0.58)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.175, top=0.855)

    ax_cov = fig.add_subplot(gs[0, 0])
    ax_onl = fig.add_subplot(gs[0, 1])

    # --- Left Panel: Offline Solve Rate (192 Problems, 30 s) ---
    solvers = [
        "empQP (16T)",
        "empQP (1T)",
        "ParametricDAQP",
        "PPOPT",
    ]
    solve_pct = [90.10, 82.29, 45.83, 14.58]
    solve_labels: list[list[tuple[str, float, str, str]]] = [
        [("90.1%", 9.2, "bold", "#0F172A")],
        [("82.3%", 9.2, "bold", "#0F172A")],
        [("45.8%", 9.0, "bold", "#334155"), ("(12× slower)", 8.3, "normal", "#64748B")],
        [("14.6%", 9.0, "bold", "#334155"), ("(257× slower)", 8.3, "normal", "#64748B")],
    ]
    bar_colors = ["#1D4ED8", "#3B82F6", "#94A3B8", "#CBD5E1"]

    y_pos = np.array([3.0, 2.0, 1.0, 0.0], dtype=np.float64)
    ax_cov.barh(y_pos, solve_pct, height=0.52, color=bar_colors, edgecolor="none", zorder=2.5)
    for yi, pct, segs in zip(y_pos, solve_pct, solve_labels):
        _add_inline_label(ax_cov, pct, float(yi), segs)

    ax_cov.set_yticks(y_pos)
    ax_cov.set_yticklabels(solvers, fontsize=9.0)
    ax_cov.set_ylim(-0.62, 3.62)
    ax_cov.set_xlim(0.0, 108.0)
    ax_cov.set_xticks([0, 25, 50, 75, 100])
    ax_cov.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_cov.set_xlabel("Solved (%)", fontsize=9.1, labelpad=7)
    ax_cov.grid(axis="x", linestyle="-", linewidth=0.65, color="#E2E8F0", zorder=0)
    apply_publication_style(ax_cov, is_3d=False)
    ax_cov.set_title(
        "Offline Solve Rate (192 Problems, 30 s)",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    for sp in ("left", "bottom"):
        ax_cov.spines[sp].set_color("#CBD5E1")
        ax_cov.spines[sp].set_linewidth(0.85)
    ax_cov.tick_params(axis="y", length=0, pad=8)
    ax_cov.tick_params(axis="x", colors="#475569", labelsize=8.6, length=3.2, width=0.75)
    ax_cov.xaxis.label.set_color("#475569")
    for idx, lbl in enumerate(ax_cov.get_yticklabels()):
        if idx < 2:
            lbl.set_color("#0F172A")
            lbl.set_fontweight("bold")
        else:
            lbl.set_color("#475569")

    # --- Right Panel: Online Evaluation Speed (3 GPU + 2 CPU, Log Scale) ---
    onl_labels = [
        "Dense QP (29.7k regions)",
        "Pendulum MPC (1.6k regions)",
        "12D Power Flow (18.6k regions)",
        "Power Grid (1.4k regions)",
        "Microgrid MPC (157 regions)",
    ]
    mqps_vals = [3.42, 6.99, 29.43, 138.46, 964.67]
    onl_inline: list[list[tuple[str, float, str, str]]] = [
        [("3.4 M/s", 9.0, "bold", "#0F172A"), ("(220 ns)", 8.3, "normal", "#64748B"), ("· CPU", 8.3, "bold", "#0F766E")],
        [("7.0 M/s", 9.0, "bold", "#0F172A"), ("(160 ns)", 8.3, "normal", "#64748B"), ("· CPU", 8.3, "bold", "#0F766E")],
        [("29.4 M/s", 9.0, "bold", "#0F172A"), ("· GPU", 8.3, "bold", "#2563EB")],
        [("138 M/s", 9.0, "bold", "#0F172A"), ("· GPU", 8.3, "bold", "#2563EB")],
        [("965 M/s", 9.0, "bold", "#0F172A"), ("· GPU", 8.3, "bold", "#2563EB")],
    ]
    onl_colors = ["#14B8A6", "#0D9488", "#60A5FA", "#2563EB", "#1D4ED8"]

    y_o = np.array([0.0, 1.0, 2.28, 3.28, 4.28], dtype=np.float64)
    ax_onl.barh(y_o, mqps_vals, height=0.60, color=onl_colors, edgecolor="none", zorder=2.5)
    for yi, val, segs in zip(y_o, mqps_vals, onl_inline):
        _add_inline_label(ax_onl, val, float(yi), segs)

    ax_onl.set_xscale("log")
    ax_onl.set_xlim(1.0, 11500.0)
    ax_onl.set_ylim(-0.66, 4.94)
    ax_onl.set_xticks([1, 10, 100, 1000])
    ax_onl.set_xticklabels(["1 M/s", "10 M/s", "100 M/s", "1 G/s"])
    minor_ticks = [m * d for d in (1, 10, 100) for m in range(2, 10)]
    ax_onl.xaxis.set_minor_locator(FixedLocator(minor_ticks))
    ax_onl.xaxis.set_minor_formatter(NullFormatter())
    ax_onl.set_yticks(y_o)
    ax_onl.set_yticklabels(onl_labels, fontsize=8.9, color="#1E293B")
    ax_onl.set_xlabel("Evaluations / s (log scale)", fontsize=9.1, labelpad=7)
    ax_onl.grid(axis="x", which="major", linestyle="-", linewidth=0.65, color="#E2E8F0", zorder=0)
    apply_publication_style(ax_onl, is_3d=False)
    ax_onl.set_title(
        "Online Evaluation Speed",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    for sp in ("left", "bottom"):
        ax_onl.spines[sp].set_color("#CBD5E1")
        ax_onl.spines[sp].set_linewidth(0.85)
    ax_onl.tick_params(axis="y", length=0, pad=8)
    ax_onl.tick_params(axis="x", which="major", colors="#475569", labelsize=8.6, length=3.2, width=0.75)
    ax_onl.tick_params(axis="x", which="minor", colors="#CBD5E1", length=2.0, width=0.6)
    ax_onl.xaxis.label.set_color("#475569")

    svg_p, png_p = _save_both(fig, "benchmark_overview", svg_dir, png_dir, dpi)
    return {
        "name": "benchmark_overview",
        "elapsed_s": time.perf_counter() - t0,
        "svg": svg_p,
        "png": png_p,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 7 flagship empQP vector showcase figures.")
    parser.add_argument(
        "--svg-dir",
        type=Path,
        default=_REPO_ROOT / "guide" / "assets" / "figures",
        help="Output directory for vector SVG files.",
    )
    parser.add_argument(
        "--png-dir",
        type=Path,
        default=None,
        help="Optional output directory for high-DPI PNG previews.",
    )
    parser.add_argument("--dpi", type=int, default=240, help="DPI for optional PNG previews.")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of figure names to generate.",
    )
    args = parser.parse_args()

    builders = [
        ("hero_mpc_2d_3d", make_hero_mpc_2d_3d),
        ("control_surface_3d_standalone", make_control_surface_3d_standalone),
        ("dense_partition_2d", make_dense_partition_2d),
        ("domain_geometry_showcase", make_domain_geometry_showcase),
        ("value_surface_3d", make_value_surface_3d),
        ("psd_mplp_showcase", make_psd_mplp_showcase),
        ("benchmark_overview", make_benchmark_overview),
    ]
    selected = set(args.only) if args.only else None

    for name, fn in builders:
        if selected is not None and name not in selected:
            continue
        info = fn(args.svg_dir, args.png_dir, args.dpi)
        svg_sz = Path(info["svg"]).stat().st_size / 1024.0
        png_str = ""
        if info.get("png") is not None:
            png_sz = Path(info["png"]).stat().st_size / 1024.0
            png_str = f" | png={png_sz:.1f} KB"
        ncr_str = f" | n_cr={info['n_cr']}" if "n_cr" in info else ""
        kkt_str = f" | max_kkt={info['max_kkt']:.2e}" if "max_kkt" in info else ""
        print(f"[OK] {name:26s} ({info['elapsed_s']:.2f}s){ncr_str}{kkt_str} | svg={svg_sz:.1f} KB{png_str}")


if __name__ == "__main__":
    main()
