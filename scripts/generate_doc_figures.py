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
# Figure 6 & 7: Verified empqp-bench v1.0 Benchmark Visuals (1T Survival + C99 + Deep Dive)
# ---------------------------------------------------------------------------

# Exact 1T wall-clock solve times (seconds, <= 30 s) on empqp-bench v1.0 Core Track (192 problems,
# r_cut = 1e-7, pinned single-core Xeon Platinum 8368Q, Ubuntu 22.04):
#   - empQP v1.0.2 (1T, --sink full): 156/192 (81.2%), SGM 1.92 s
#   - ParametricDAQP 0.7.0 (1T):       88/192 (45.8%), SGM 8.24 s (11.3x slower on 88 shared)
#   - PPOPT 1.6.12 (1T, GLPK+quadprog):28/192 (14.6%), SGM 20.59 s (249x slower on 28 shared)
_SURVIVAL_1T_EMPQP_S: list[float] = [
    0.000292, 0.000356, 0.000359, 0.000366, 0.000578, 0.000581, 0.000607, 0.000648, 0.000876, 0.001022,
    0.001333, 0.001474, 0.001715, 0.002394, 0.002591, 0.002653, 0.002657, 0.002741, 0.002746, 0.002909,
    0.002999, 0.003078, 0.003215, 0.003404, 0.003435, 0.003471, 0.003784, 0.004494, 0.004756, 0.006068,
    0.006234, 0.006579, 0.008459, 0.009048, 0.009273, 0.012337, 0.013026, 0.013248, 0.015323, 0.015351,
    0.0226, 0.024427, 0.025553, 0.027046, 0.027717, 0.02774, 0.027812, 0.030998, 0.043912, 0.044448,
    0.050093, 0.055483, 0.058434, 0.058842, 0.06363, 0.066219, 0.07034, 0.078746, 0.086036, 0.093019,
    0.093423, 0.097575, 0.10435, 0.11006, 0.11246, 0.114, 0.11668, 0.11675, 0.1182, 0.11882,
    0.12124, 0.12465, 0.1274, 0.12832, 0.12949, 0.13466, 0.14909, 0.15796, 0.15832, 0.16725,
    0.17141, 0.17247, 0.17388, 0.17499, 0.18832, 0.19993, 0.20013, 0.20541, 0.20829, 0.20908,
    0.21709, 0.22052, 0.22135, 0.22596, 0.23692, 0.23952, 0.25936, 0.28019, 0.29183, 0.30864,
    0.31861, 0.3518, 0.35212, 0.35313, 0.38405, 0.45821, 0.46483, 0.48741, 0.52657, 0.53532,
    0.55076, 0.56107, 0.57685, 0.66865, 0.72748, 0.75862, 0.81332, 0.85549, 0.92395, 0.96973,
    1.0607, 1.2431, 1.3606, 1.4043, 1.4451, 1.6126, 1.7211, 1.7916, 1.8483, 2.0866,
    2.2808, 2.6232, 3.3148, 3.3338, 3.4542, 3.6431, 3.9363, 3.9727, 4.5102, 4.6403,
    4.7479, 4.8396, 6.8429, 6.8581, 7.2833, 8.0773, 8.3549, 8.5084, 12.862, 13.27,
    19.308, 20.271, 24.959, 25.03, 27.724, 29.76,
]

_SURVIVAL_1T_PDAQP_S: list[float] = [
    0.000195, 0.000248, 0.000367, 0.000891, 0.001084, 0.001107, 0.002537, 0.003172, 0.00386, 0.005089,
    0.009705, 0.009875, 0.011508, 0.01203, 0.015487, 0.015952, 0.017822, 0.018211, 0.020859, 0.020959,
    0.023244, 0.024936, 0.026164, 0.030376, 0.043082, 0.046445, 0.051411, 0.053561, 0.053647, 0.053824,
    0.10409, 0.11101, 0.14215, 0.14539, 0.18931, 0.23643, 0.24334, 0.24922, 0.26976, 0.3372,
    0.34249, 0.3706, 0.46801, 0.58189, 0.86017, 0.88725, 0.94374, 0.99861, 1.012, 1.024,
    1.0465, 1.1075, 1.117, 1.1482, 1.1696, 1.1722, 1.2267, 1.2491, 1.2769, 1.5238,
    1.625, 1.7166, 1.8014, 2.3743, 2.4007, 2.8169, 3.0849, 3.1429, 3.8225, 4.6107,
    5.2758, 5.511, 5.5113, 6.55, 6.7433, 6.7504, 7.5108, 7.5943, 7.7428, 7.7932,
    8.4717, 9.0676, 10.284, 11.923, 13.537, 14.016, 17.43, 17.594,
]

_SURVIVAL_1T_PPOPT_S: list[float] = [
    0.008298, 0.015269, 0.017604, 0.018822, 0.052353, 0.07122, 0.082898, 0.086562, 0.19812, 0.32515,
    0.32684, 0.45958, 0.69882, 0.94902, 1.2384, 1.7751, 1.9263, 2.1255, 2.6487, 3.2746,
    4.2692, 5.0297, 5.074, 6.7091, 10.205, 10.403, 11.534, 11.645,
]

# Exact Dolan-More performance ratios tau = max(1e-4, t_s) / t_best across the same 192 Core problems.
_DM_RATIO_1T_EMPQP: list[float] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1.3299, 1.4488, 1.8776, 1.913,
]

_DM_RATIO_1T_PDAQP: list[float] = [
    1, 1, 1, 1, 1.2554, 1.2636, 1.3742, 1.6531, 1.6989, 1.8744,
    1.9246, 2.1642, 2.4824, 2.6187, 2.6913, 2.8748, 2.9355, 3.1025, 3.153, 3.2371,
    3.3155, 3.5331, 4.0734, 4.3809, 4.5592, 5.4906, 5.6153, 5.8822, 5.9373, 5.952,
    6.0038, 6.3697, 6.9108, 7.1597, 7.2313, 7.614, 7.772, 7.9845, 8.0617, 8.378,
    8.3874, 8.7049, 8.8536, 8.9982, 9.0974, 9.2346, 9.3428, 10.929, 11.167, 11.355,
    11.45, 11.618, 11.655, 13.474, 13.937, 15.43, 15.959, 15.991, 16.151, 16.559,
    17.86, 18.442, 20.773, 20.994, 21.952, 22.467, 22.876, 26.894, 27.974, 30.651,
    36.363, 38.273, 42.637, 51.218, 62.792, 69.109, 78.357, 87.18, 111.66, 122.94,
    139.07, 198.16, 236.83, 248.55, 252.69, 303.43, 499.22, 715.28,
]

_DM_RATIO_1T_PPOPT: list[float] = [
    30.276, 37.252, 42.554, 61.569, 64.387, 92.349, 98.809, 102.51, 123.15, 127.86,
    147.24, 163.98, 172.54, 181.47, 193.86, 198.57, 221.74, 308.32, 323.07, 360.52,
    511.41, 684.82, 1151.8, 1192.5, 3235.7, 3938.8, 4382.7, 5033.1,
]


def _build_step_curve(
    values: list[float],
    *,
    n_total: int = 192,
    x_min: float = 1e-3,
    x_max: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[float] = [x_min]
    ys: list[float] = [0.0]
    cnt = 0
    for v in sorted(values):
        vc = max(x_min, min(x_max, float(v)))
        if vc > xs[-1]:
            xs.append(vc)
            ys.append(100.0 * cnt / n_total)
        cnt += 1
        xs.append(vc)
        ys.append(100.0 * cnt / n_total)
    if xs[-1] < x_max:
        xs.append(x_max)
        ys.append(100.0 * cnt / n_total)
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


def _style_bench_ax(ax: plt.Axes) -> None:
    apply_publication_style(ax, is_3d=False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#CBD5E1")
        ax.spines[sp].set_linewidth(0.85)
    ax.set_facecolor("#FFFFFF")


def make_benchmark_overview(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """Flagship 1x2 diptych: (A) 192-problem 1T offline survival curve, (B) C99 -O3 latency vs ParametricDAQP."""
    from matplotlib.ticker import FixedLocator, NullFormatter

    t0 = time.perf_counter()
    fig = plt.figure(figsize=(13.8, 4.9), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.04], wspace=0.38)
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.14, top=0.815)

    # --- Panel A: Offline 1T Survival Curve ---
    ax1 = fig.add_subplot(gs[0, 0])
    _style_bench_ax(ax1)

    x_eq, y_eq = _build_step_curve(_SURVIVAL_1T_EMPQP_S, n_total=192, x_min=1e-3, x_max=30.0)
    x_pd, y_pd = _build_step_curve(_SURVIVAL_1T_PDAQP_S, n_total=192, x_min=1e-3, x_max=30.0)
    x_pp, y_pp = _build_step_curve(_SURVIVAL_1T_PPOPT_S, n_total=192, x_min=1e-3, x_max=30.0)

    ax1.axhline(90.10, color="#312E81", linestyle=":", linewidth=1.15, alpha=0.65, zorder=1.5)
    ax1.text(
        1.18e-3,
        92.2,
        "empQP 16T (30 s, count): 90.1% (173 / 192)",
        fontsize=8.3,
        fontweight="bold",
        color="#312E81",
        va="bottom",
        ha="left",
    )

    ax1.fill_between(x_eq, 0, y_eq, color="#1D4ED8", alpha=0.075, zorder=1.2)
    ax1.plot(x_eq, y_eq, color="#1D4ED8", linewidth=2.6, zorder=4.0)
    ax1.plot(x_pd, y_pd, color="#64748B", linewidth=2.0, zorder=3.2)
    ax1.plot(x_pp, y_pp, color="#94A3B8", linewidth=1.8, linestyle="--", zorder=3.0)

    ax1.scatter([30.0], [100.0 * 156 / 192], color="#1D4ED8", s=34, zorder=5.0)
    ax1.scatter([30.0], [100.0 * 88 / 192], color="#64748B", s=28, zorder=5.0)
    ax1.scatter([30.0], [100.0 * 28 / 192], color="#94A3B8", s=26, zorder=5.0)

    t_cross_pd = _SURVIVAL_1T_EMPQP_S[87]   # 0.2054 s (88th solved)
    t_cross_pp = _SURVIVAL_1T_EMPQP_S[27]   # 0.00449 s (28th solved)
    y_pd_end = 100.0 * 88 / 192.0
    y_pp_end = 100.0 * 28 / 192.0

    ax1.scatter([t_cross_pd], [y_pd_end], color="#1D4ED8", edgecolor="#FFFFFF", linewidth=1.2, s=48, zorder=6.0)
    ax1.annotate(
        "",
        xy=(t_cross_pd * 1.15, y_pd_end),
        xytext=(27.0, y_pd_end),
        arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.25, ls="--", shrinkA=0, shrinkB=0),
        zorder=4.5,
    )
    ax1.text(
        2.35,
        y_pd_end + 4.0,
        "0.21 s vs 30 s  ·  11.3× faster (1T)",
        fontsize=8.1,
        fontweight="bold",
        color="#1D4ED8",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.27", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
        zorder=6.5,
    )

    ax1.scatter([t_cross_pp], [y_pp_end], color="#1D4ED8", edgecolor="#FFFFFF", linewidth=1.2, s=48, zorder=6.0)
    ax1.annotate(
        "",
        xy=(t_cross_pp * 1.25, y_pp_end),
        xytext=(27.0, y_pp_end),
        arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.1, ls=":", shrinkA=0, shrinkB=0),
        zorder=4.5,
    )
    ax1.text(
        2.35,
        y_pp_end + 3.6,
        "4.5 ms vs 30 s  ·  249× faster (1T)",
        fontsize=7.9,
        fontweight="bold",
        color="#334155",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6.5,
    )

    ax1.set_xscale("log")
    ax1.set_xlim(1e-3, 195.0)
    ax1.set_ylim(0.0, 102.0)
    ax1.set_xticks([1e-3, 1e-2, 1e-1, 1.0, 10.0, 30.0])
    ax1.set_xticklabels(["1 ms", "10 ms", "0.1 s", "1 s", "10 s", "30 s"], fontsize=8.6, color="#475569")
    ax1.xaxis.set_minor_locator(
        FixedLocator([m * d for d in (1e-3, 1e-2, 1e-1, 1, 10) for m in range(2, 10) if m * d < 30])
    )
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.6, color="#475569")
    ax1.grid(axis="both", which="major", color="#E2E8F0", linewidth=0.65, zorder=0)
    ax1.axvline(30.0, color="#CBD5E1", linewidth=0.9, linestyle="-", zorder=1.0)

    ax1.text(35.0, 81.25, "empQP (1T)\n81.2% (156)", fontsize=8.7, fontweight="bold", color="#1D4ED8", va="center", ha="left")
    ax1.text(35.0, 45.83, "ParametricDAQP\n45.8% (88)", fontsize=8.3, fontweight="bold", color="#475569", va="center", ha="left")
    ax1.text(35.0, 14.58, "PPOPT\n14.6% (28)", fontsize=8.3, fontweight="bold", color="#64748B", va="center", ha="left")

    ax1.set_xlabel("Wall-Clock Time (log scale, 30 s limit)", fontsize=9.2, color="#334155", labelpad=7)
    ax1.set_ylabel("Problems Solved (%)", fontsize=9.2, color="#334155", labelpad=6)
    ax1.set_title("Offline Solve Speed (192 Problems, Strict 1T)", loc="left", fontsize=11.3, fontweight="bold", color="#0F172A", pad=26)
    ax1.text(
        0.0,
        1.04,
        "empQP matches ParametricDAQP's 30 s count in 0.21 s and PPOPT's in 4.5 ms",
        transform=ax1.transAxes,
        fontsize=8.3,
        color="#64748B",
        ha="left",
        va="bottom",
    )

    # --- Panel B: Embedded C99 Latency (-O3, f32, u0*) ---
    ax2 = fig.add_subplot(gs[0, 1])
    _style_bench_ax(ax2)

    short_names = [
        "Double Integrator\n(2D, 27 CR)",
        "Bemporad Ex.2\n(2D, 33 CR)",
        "Cessna Aircraft\n(4D, 77 CR)",
        "Buck Converter\n(3D, 107 CR)",
        "2-Mass Spring\n(4D, 459 CR)",
    ]
    fb_ns = [3.74, 7.46, 11.41, 9.23, 129.18]
    pd_ns = [43.55, 27.36, 84.91, 92.21, 263.69]
    spds = [11.66, 3.67, 7.44, 9.99, 2.04]

    y = np.arange(len(short_names))[::-1] * 1.15
    h = 0.36
    ax2.barh(y + h / 2, fb_ns, height=h, color="#1D4ED8", edgecolor="none", zorder=3.0, label="empQP FastBst (0 B static RAM)")
    ax2.barh(y - h / 2, pd_ns, height=h, color="#94A3B8", edgecolor="none", zorder=2.8, label="ParametricDAQP 0.7.0")

    for yi, f_v, p_v, sp in zip(y, fb_ns, pd_ns, spds):
        ax2.text(f_v * 1.14, yi + h / 2, f"{f_v:.1f} ns", fontsize=8.3, fontweight="bold", color="#1D4ED8", va="center", ha="left")
        ax2.text(p_v * 1.14, yi - h / 2, f"{p_v:.1f} ns", fontsize=8.1, color="#475569", va="center", ha="left")
        ax2.text(
            2100.0,
            yi,
            f"{sp:.1f}× faster",
            fontsize=8.2,
            fontweight="bold",
            color="#0F766E",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
            zorder=5.0,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 5200.0)
    ax2.set_ylim(-0.70, y[0] + 1.05)
    ax2.set_xticks([1, 10, 100, 1000])
    ax2.set_xticklabels(["1 ns", "10 ns", "100 ns", "1 µs"], fontsize=8.6, color="#475569")
    ax2.xaxis.set_minor_locator(FixedLocator([m * d for d in (1, 10, 100) for m in range(2, 10)]))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_yticks(y)
    ax2.set_yticklabels(short_names, fontsize=8.4, color="#1E293B")
    ax2.tick_params(axis="y", length=0, pad=7)
    ax2.grid(axis="x", which="major", color="#E2E8F0", linewidth=0.65, zorder=0)
    ax2.set_xlabel("Median Evaluation Latency — lower is faster (log scale)", fontsize=9.2, color="#334155", labelpad=7)
    ax2.set_title("Embedded C99 Latency (-O3, f32, u0*)", loc="left", fontsize=11.3, fontweight="bold", color="#0F172A", pad=26)
    ax2.text(
        0.0,
        1.04,
        "5.8× geom-mean faster than ParametricDAQP · 0 B static RAM",
        transform=ax2.transAxes,
        fontsize=8.3,
        color="#64748B",
        ha="left",
        va="bottom",
    )
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=8.1, handlelength=1.2, columnspacing=1.2)

    svg_p, png_p = _save_both(fig, "benchmark_overview", svg_dir, png_dir, dpi)
    return {
        "name": "benchmark_overview",
        "elapsed_s": time.perf_counter() - t0,
        "svg": svg_p,
        "png": png_p,
    }


def make_benchmark_deep_dive(svg_dir: Path, png_dir: Path | None, dpi: int) -> dict[str, object]:
    """3-panel triptych: (A) Dolan-More profile, (B) Coverage by class & scale, (C) CPU/GPU throughput."""
    from matplotlib.ticker import FixedLocator, NullFormatter

    t0 = time.perf_counter()
    fig2 = plt.figure(figsize=(15.2, 4.45), facecolor="#FFFFFF")
    gs2 = fig2.add_gridspec(1, 3, width_ratios=[1.04, 1.18, 1.10], wspace=0.46)
    fig2.subplots_adjust(left=0.045, right=0.985, bottom=0.16, top=0.815)

    # --- Panel A: Dolan-More Performance Profile ---
    ax_dm = fig2.add_subplot(gs2[0, 0])
    _style_bench_ax(ax_dm)

    for vals_dm, color, lw, ls, fill in [
        (_DM_RATIO_1T_EMPQP, "#1D4ED8", 2.5, "-", True),
        (_DM_RATIO_1T_PDAQP, "#64748B", 1.9, "-", False),
        (_DM_RATIO_1T_PPOPT, "#94A3B8", 1.8, "--", False),
    ]:
        xs, ys = _build_step_curve(vals_dm, n_total=192, x_min=1.0, x_max=10000.0)
        if fill:
            ax_dm.fill_between(xs, 0, ys, color="#1D4ED8", alpha=0.07, zorder=1.1)
        ax_dm.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=3.5 if fill else 2.5)

    ax_dm.scatter([1.0], [100.0 * sum(1 for r in _DM_RATIO_1T_EMPQP if r <= 1.0) / 192], color="#1D4ED8", s=40, zorder=5.0)
    ax_dm.annotate(
        "Fastest on 79.2%\n(97.4% of solvable)",
        xy=(1.06, 79.2),
        xytext=(6.0, 62.0),
        fontsize=8.2,
        fontweight="bold",
        color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1, connectionstyle="arc3,rad=0.15"),
        zorder=6.0,
    )
    ax_dm.text(8500.0, 84.5, "empQP (81.2%)", fontsize=8.2, fontweight="bold", color="#1D4ED8", ha="right")
    ax_dm.text(8500.0, 49.0, "ParametricDAQP (45.8%)", fontsize=8.0, fontweight="bold", color="#475569", ha="right")
    ax_dm.text(8500.0, 17.8, "PPOPT (14.6%)", fontsize=8.0, fontweight="bold", color="#64748B", ha="right")

    ax_dm.set_xscale("log")
    ax_dm.set_xlim(1.0, 10000.0)
    ax_dm.set_ylim(0.0, 100.0)
    ax_dm.set_xticks([1, 10, 100, 1000, 10000])
    ax_dm.set_xticklabels(["1×", "10×", "100×", "10³×", "10⁴×"], fontsize=8.4, color="#475569")
    ax_dm.set_yticks([0, 20, 40, 60, 80, 100])
    ax_dm.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.4, color="#475569")
    ax_dm.grid(axis="both", which="major", color="#E2E8F0", linewidth=0.65, zorder=0)
    ax_dm.set_xlabel("Performance Ratio τ = t / t_best (log)", fontsize=8.9, color="#334155", labelpad=6)
    ax_dm.set_ylabel("Problems Solved ≤ τ × Best (%)", fontsize=8.9, color="#334155", labelpad=5)
    ax_dm.set_title("Dolan–Moré Profile (192 Problems)", loc="left", fontsize=10.8, fontweight="bold", color="#0F172A", pad=22)
    ax_dm.text(0.0, 1.035, "Strict 1T · higher & further left is better", transform=ax_dm.transAxes, fontsize=8.0, color="#64748B")

    # --- Panel B: Solve Rate by Problem Class & Scale ---
    ax_cls = fig2.add_subplot(gs2[0, 1])
    _style_bench_ax(ax_cls)

    groups = ["Strict mpQP\n(152)", "PSD-QP\n(20)", "Pure mpLP\n(20)", "Large-Scale\n(23)"]
    eq_16_pct = [133 / 152 * 100, 20 / 20 * 100, 20 / 20 * 100, 20 / 23 * 100]
    eq_1t_pct = [119 / 152 * 100, 20 / 20 * 100, 17 / 20 * 100, 13 / 23 * 100]
    pd_pct = [81 / 152 * 100, 7 / 20 * 100, 0 / 20 * 100, 4 / 23 * 100]
    pp_pct = [26 / 152 * 100, 2 / 20 * 100, 0 / 20 * 100, 0 / 23 * 100]

    x = np.arange(len(groups)) * 1.24
    w = 0.225
    b0 = ax_cls.bar(x - 1.5 * w, eq_16_pct, width=w, color="#312E81", label="empQP 16T", zorder=3.0)
    b1 = ax_cls.bar(x - 0.5 * w, eq_1t_pct, width=w, color="#1D4ED8", label="empQP 1T", zorder=3.0)
    b2 = ax_cls.bar(x + 0.5 * w, pd_pct, width=w, color="#94A3B8", label="PDAQP 1T", zorder=2.8)
    b3 = ax_cls.bar(x + 1.5 * w, pp_pct, width=w, color="#CBD5E1", label="PPOPT 1T", zorder=2.8)

    for bi, (bars, col, fw) in enumerate(
        [(b0, "#312E81", "bold"), (b1, "#1D4ED8", "bold"), (b2, "#475569", "normal"), (b3, "#64748B", "normal")]
    ):
        for gi, bar in enumerate(bars):
            v = bar.get_height()
            if gi == 1 and bi == 0:
                mid_x = (b0[1].get_x() + b1[1].get_x() + b1[1].get_width()) / 2.0
                ax_cls.text(mid_x, 102.0, "100% (both)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1D4ED8")
                continue
            if gi == 1 and bi == 1:
                continue
            if gi == 2 and bi == 2:
                mid_x = (b2[2].get_x() + b3[2].get_x() + b3[2].get_width()) / 2.0
                ax_cls.text(mid_x, 2.0, "0% (both)", ha="center", va="bottom", fontsize=6.9, color="#64748B")
                continue
            if gi == 2 and bi == 3:
                continue
            lbl = "0%" if v < 0.5 else f"{v:.0f}%"
            ax_cls.text(bar.get_x() + bar.get_width() / 2, v + 1.8, lbl, ha="center", va="bottom", fontsize=6.9, fontweight=fw, color=col)

    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels(groups, fontsize=8.3, color="#1E293B")
    ax_cls.set_ylim(0, 122)
    ax_cls.set_yticks([0, 25, 50, 75, 100])
    ax_cls.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.4, color="#475569")
    ax_cls.grid(axis="y", color="#E2E8F0", linewidth=0.65, zorder=0)
    ax_cls.set_ylabel("Solved in 30 s (%)", fontsize=8.9, color="#334155", labelpad=5)
    ax_cls.set_title("Coverage by Class & Scale (30 s)", loc="left", fontsize=10.8, fontweight="bold", color="#0F172A", pad=22)
    ax_cls.text(0.0, 1.035, "100% on PSD-QP & mpLP (16T) where baselines drop to 0–35%", transform=ax_cls.transAxes, fontsize=7.9, color="#64748B")
    ax_cls.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=4, frameon=False, fontsize=7.1, handlelength=0.95, columnspacing=0.75)

    # --- Panel C: CPU & RTX 4090 GPU Throughput ---
    ax_onl = fig2.add_subplot(gs2[0, 2])
    _style_bench_ax(ax_onl)

    onl_names = [
        "Dense QP\n(29.7k CR)",
        "Pendulum MPC\n(1.6k CR)",
        "12D Power Flow\n(18.6k CR)",
        "Power Grid\n(1.4k CR)",
        "Microgrid MPC\n(157 CR)",
    ]
    vals = [3.42, 6.99, 29.43, 138.46, 964.67]
    cols = ["#14B8A6", "#0D9488", "#60A5FA", "#2563EB", "#1D4ED8"]
    tags = [
        ("3.4 M/s", "220 ns · CPU", "#0F766E"),
        ("7.0 M/s", "160 ns · CPU", "#0F766E"),
        ("29.4 M/s", "GPU", "#1D4ED8"),
        ("138 M/s", "GPU", "#1D4ED8"),
        ("965 M/s", "GPU", "#1D4ED8"),
    ]
    yo = np.array([0.0, 1.08, 2.38, 3.46, 4.54])
    ax_onl.barh(yo, vals, height=0.62, color=cols, edgecolor="none", zorder=3.0)
    for yi, v, (main_t, sub_t, col) in zip(yo, vals, tags):
        ax_onl.text(v * 1.18, yi, f"{main_t}  ({sub_t})", fontsize=8.0, fontweight="bold", color=col, va="center", ha="left")

    ax_onl.set_xscale("log")
    ax_onl.set_xlim(1.0, 28000.0)
    ax_onl.set_ylim(-0.68, 5.25)
    ax_onl.set_xticks([1, 10, 100, 1000])
    ax_onl.set_xticklabels(["1 M/s", "10 M/s", "100 M/s", "1 G/s"], fontsize=8.4, color="#475569")
    ax_onl.xaxis.set_minor_locator(FixedLocator([m * d for d in (1, 10, 100) for m in range(2, 10)]))
    ax_onl.xaxis.set_minor_formatter(NullFormatter())
    ax_onl.set_yticks(yo)
    ax_onl.set_yticklabels(onl_names, fontsize=8.1, color="#1E293B")
    ax_onl.tick_params(axis="y", length=0, pad=6)
    ax_onl.grid(axis="x", which="major", color="#E2E8F0", linewidth=0.65, zorder=0)
    ax_onl.set_xlabel("Evaluations / s (log scale)", fontsize=8.9, color="#334155", labelpad=6)
    ax_onl.set_title("CPU & RTX 4090 GPU Throughput", loc="left", fontsize=10.8, fontweight="bold", color="#0F172A", pad=22)
    ax_onl.text(0.0, 1.035, "All 15 Online problems verified (0 KKT violations)", transform=ax_onl.transAxes, fontsize=8.0, color="#64748B")

    svg_p, png_p = _save_both(fig2, "benchmark_deep_dive", svg_dir, png_dir, dpi)
    return {
        "name": "benchmark_deep_dive",
        "elapsed_s": time.perf_counter() - t0,
        "svg": svg_p,
        "png": png_p,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 8 flagship empQP vector showcase figures.")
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
        ("benchmark_deep_dive", make_benchmark_deep_dive),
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
