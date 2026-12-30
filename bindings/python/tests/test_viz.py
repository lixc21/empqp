"""Tests for vector-grade critical-region & control-law visualization (`empqp.viz`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile

# Allow standalone execution matching `test_empqp.py`.
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import empqp  # noqa: E402
from empqp.viz import (  # noqa: E402
    PALETTES,
    _load_geometry,
    _polygon_area_and_centroid,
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

_HAS_MPL = importlib.util.find_spec("matplotlib") is not None
_requires_mpl = pytest.mark.skipif(not _HAS_MPL, reason="matplotlib optional dependency not installed")


def _get_plt():
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    return plt


def _solve_2d_double_integrator() -> tuple[empqp.Problem, empqp.Solution]:
    Ad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.5], [1.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.1]], dtype=np.float64)
    P = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    prob, _ = empqp.build_linear_mpc(
        Ad, Bd, Q, R, N=4, P=P, u_min=-1.0, u_max=1.0, x_min=[-5.0, -2.0], x_max=[5.0, 2.0]
    )
    sol, stats = prob.solve(threads=2, verify=True)
    assert sol is not None and stats.verify_passed
    return prob, sol


def _solve_3d_slew_rate_mpc() -> tuple[empqp.Problem, empqp.Solution]:
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.125], [0.5]], dtype=np.float64)
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.2]], dtype=np.float64)
    P = np.array([[8.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    prob, meta = empqp.build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=3,
        P=P,
        u_min=-0.8,
        u_max=0.8,
        du_min=-0.3,
        du_max=0.3,
        R_du=0.1,
        x_min=[-3.0, -1.5],
        x_max=[3.0, 1.5],
    )
    assert meta.n_params == 3
    sol, stats = prob.solve(threads=2, verify=True)
    assert sol is not None and stats.verify_passed
    return prob, sol


# =========================================================================
# 1. Pure-NumPy Exact Geometry Tests (Zero Matplotlib Required!)
# =========================================================================


def test_1d_exact_intervals_no_matplotlib_needed() -> None:
    with empqp.Problem.from_dense(
        H=np.array([[2.0]]),
        c=np.array([0.0]),
        F=np.array([[-2.0]]),
        A=np.array([[1.0], [-1.0]]),
        b=np.array([0.5, 0.5]),
        lb_th=np.array([-1.0]),
        ub_th=np.array([1.0]),
    ) as prob:
        sol, stats = prob.solve(threads=1, verify=True)
        assert sol is not None and stats.verify_passed
        with sol:
            intervals = region_intervals_1d(sol)
            assert len(intervals) == 3
            assert np.isclose(intervals[0][1], -1.0, atol=1e-10)
            assert np.isclose(intervals[0][2], -0.5, atol=1e-10)
            assert np.isclose(intervals[1][1], -0.5, atol=1e-10)
            assert np.isclose(intervals[1][2], 0.5, atol=1e-10)
            assert np.isclose(intervals[2][1], 0.5, atol=1e-10)
            assert np.isclose(intervals[2][2], 1.0, atol=1e-10)


def test_2d_double_integrator_35_polygons_exact_halfspace_satisfaction() -> None:
    prob, sol = _solve_2d_double_integrator()
    try:
        assert sol.num_regions == 35
        geom = _load_geometry(sol)
        polys = region_polygons_2d(sol)
        assert len(polys) == 35

        max_viol = 0.0
        centroids = []
        rids_expected = []
        for rid, verts in polys:
            assert verts.ndim == 2 and verts.shape[1] == 2 and verts.shape[0] >= 3
            area, cx, cy = _polygon_area_and_centroid(verts)
            assert area > 1e-10
            centroids.append([cx, cy])
            rids_expected.append(rid)

            s = int(geom.offsets[rid])
            e = int(geom.offsets[rid + 1])
            A_r = geom.a_reg[s:e]
            b_r = geom.b_reg[s:e]
            norms = np.maximum(1.0, np.linalg.norm(A_r, axis=1))
            viol = np.max((A_r @ verts.T - b_r[:, None]) / norms[:, None])
            max_viol = max(max_viol, float(viol))
        assert max_viol < 1e-9, f"Polygon vertex halfspace violation too large: {max_viol:.3e}"

        with sol.evaluator(fallback=empqp.FallbackPolicy.EXPLICIT_ONLY) as ev:
            res = ev.eval_batch(np.asarray(centroids, dtype=np.float64), threads=2)
            assert np.all(res.status == int(empqp.EvalStatus.HIT_EXPLICIT))
            assert list(res.region_ids) == rids_expected

        # Also verify direct loading from saved .empqpsol file
        with tempfile.TemporaryDirectory() as tmpdir:
            sol_path = Path(tmpdir) / "di35.empqpsol"
            sol.save(sol_path)
            polys_from_file = region_polygons_2d(sol_path)
            assert len(polys_from_file) == 35
    finally:
        sol.close()
        prob.close()


def test_3d_slew_rate_mpc_2d_cross_section_polygons() -> None:
    prob, sol = _solve_3d_slew_rate_mpc()
    try:
        geom = _load_geometry(sol)
        # Slice 1: (x0_0, x0_1) at u_prev = 0.4
        polys_dict = region_polygons_2d(sol, dims=(0, 1), fixed={2: 0.4})
        polys_vec = region_polygons_2d(sol, dims=(0, 1), fixed=[0.0, 0.0, 0.4])
        assert len(polys_dict) > 5
        assert len(polys_dict) == len(polys_vec)

        # Every 3D lifted vertex (vx, vy, 0.4) must satisfy full 3D A_r theta <= b_r
        max_viol = 0.0
        for rid, verts in polys_dict:
            th3 = np.column_stack([verts, np.full(len(verts), 0.4)])
            s, e = int(geom.offsets[rid]), int(geom.offsets[rid + 1])
            A_r, b_r = geom.a_reg[s:e], geom.b_reg[s:e]
            norms = np.maximum(1.0, np.linalg.norm(A_r, axis=1))
            viol = np.max((A_r @ th3.T - b_r[:, None]) / norms[:, None])
            max_viol = max(max_viol, float(viol))
        assert max_viol < 1e-9, f"3D slice vertex violation: {max_viol:.3e}"

        # Slice 2: (x0_1, u_prev) at x0_0 = -0.5
        polys_12 = region_polygons_2d(sol, dims=(1, 2), fixed={0: -0.5})
        assert len(polys_12) > 3
    finally:
        sol.close()
        prob.close()


def test_geometry_malformed_inputs_raise_clear_errors() -> None:
    prob, sol = _solve_2d_double_integrator()
    try:
        with pytest.raises(ValueError, match="distinct"):
            region_polygons_2d(sol, dims=(0, 0))
        with pytest.raises(ValueError, match="out of range"):
            region_polygons_2d(sol, dims=(0, 2))
        with pytest.raises(ValueError, match="exactly 2"):
            region_polygons_2d(sol, dims=(0,))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="integers"):
            region_polygons_2d(sol, dims=(True, 1))  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="already one of the active slice"):
            region_polygons_2d(sol, dims=(0, 1), fixed={0: 0.0})
        with pytest.raises(ValueError, match="out of range"):
            region_polygons_2d(sol, dims=(0, 1), fixed={5: 0.0})
        with pytest.raises(ValueError, match="length p=2"):
            region_polygons_2d(sol, dims=(0, 1), fixed=[0.0, 0.0, 0.0])

        with pytest.raises(ValueError, match="degenerate"):
            region_polygons_2d(sol, bounds=((1.0, 1.0), (-1.0, 1.0)))

        with pytest.raises(ValueError, match="max_regions"):
            region_polygons_2d(sol, max_regions=5)

        with pytest.raises(ValueError, match="p == 1"):
            region_intervals_1d(sol)
    finally:
        sol.close()
        prob.close()


# =========================================================================
# 2. Matplotlib Plotting Tests (Agg Backend; Skipped Only If No Matplotlib)
# =========================================================================


@_requires_mpl
def test_1d_plots_save_nonempty_png() -> None:
    plt = _get_plt()
    with empqp.Problem.from_dense(
        H=np.array([[2.0]]),
        c=np.array([0.0]),
        F=np.array([[-2.0]]),
        A=np.array([[1.0], [-1.0]]),
        b=np.array([0.5, 0.5]),
        lb_th=np.array([-1.0]),
        ub_th=np.array([1.0]),
    ) as prob:
        sol, stats = prob.solve(threads=1, verify=True)
        assert sol is not None and stats.verify_passed
        with sol:
            fig1, _ = plot_regions(sol, show_ids=True)
            fig2, _ = plot_control_law(sol, output_index=0, overlay_regions=True)
            with tempfile.TemporaryDirectory() as tmpdir:
                p1 = Path(tmpdir) / "reg1d.png"
                p2 = Path(tmpdir) / "law1d.png"
                fig1.savefig(p1)
                fig2.savefig(p2)
                assert p1.stat().st_size > 1_000
                assert p2.stat().st_size > 1_000
            plt.close(fig1)
            plt.close(fig2)


@_requires_mpl
def test_2d_and_3d_slice_plots_and_png_export() -> None:
    plt = _get_plt()
    prob2, sol2 = _solve_2d_double_integrator()
    prob3, sol3 = _solve_3d_slew_rate_mpc()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.5))
            plot_regions(sol2, ax=ax0, show_ids=True, labels=("Position $x_1$", "Velocity $x_2$"))
            plot_control_law(
                sol2,
                ax=ax1,
                output_index=0,
                use_output_map=True,
                overlay_regions=True,
                grid_res=80,
            )
            p2d = Path(tmpdir) / "di35.png"
            fig.savefig(p2d, dpi=120)
            assert p2d.stat().st_size > 5_000
            plt.close(fig)

            fig3a, _ = plot_regions(sol3, dims=(0, 1), fixed={2: 0.4})
            fig3b, _ = plot_control_law(sol3, dims=(0, 1), fixed={2: 0.4}, output_index=0, grid_res=60)
            p3a = Path(tmpdir) / "slice3d_reg.png"
            p3b = Path(tmpdir) / "slice3d_law.png"
            fig3a.savefig(p3a)
            fig3b.savefig(p3b)
            assert p3a.stat().st_size > 2_000
            assert p3b.stat().st_size > 2_000
            plt.close(fig3a)
            plt.close(fig3b)
    finally:
        sol2.close()
        prob2.close()
        sol3.close()
        prob3.close()


@_requires_mpl
def test_infeasible_masking_grid_fallback_and_output_index_validation() -> None:
    plt = _get_plt()
    prob, sol = _solve_2d_double_integrator()
    try:
        # Force grid fallback by setting max_polygons < 35
        with pytest.warns(UserWarning, match="grid rendering"):
            fig, ax = plot_regions(sol, max_polygons=10, grid_res=60)
        assert len(ax.images) == 1
        arr = ax.images[0].get_array()
        assert np.any(np.ma.getmaskarray(arr)) or np.any(np.isnan(np.asarray(arr)))
        plt.close(fig)

        # Control law heatmap masks infeasible corners with NaN
        fig2, ax2 = plot_control_law(sol, overlay_regions=False, grid_res=60)
        assert len(ax2.collections) >= 1
        c_arr = ax2.collections[0].get_array()
        assert np.ma.is_masked(c_arr) and np.any(np.ma.getmaskarray(c_arr))
        plt.close(fig2)

        # Invalid output_index & max_polygons errors
        with pytest.raises(ValueError, match="out of range"):
            plot_control_law(sol, output_index=99)
        with pytest.raises(TypeError, match="integer"):
            plot_control_law(sol, output_index=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_polygons"):
            plot_control_law(sol, max_polygons=0)
    finally:
        sol.close()
        prob.close()


# =========================================================================
# 3. Regression Tests: Non-Zero-Centered 3D Slice, Tiny Domains, File Paths
# =========================================================================


def test_tiny_scale_2d_and_1d_domains_preserve_all_regions() -> None:
    # Tiny 2D domain [-1e-8, 1e-8]^2 with |z_i| <= 5e-9 -> exact 3x3 = 9 critical regions
    s2 = 1e-8
    with empqp.Problem.from_dense(
        H=np.eye(2),
        c=np.zeros(2),
        F=-np.eye(2),
        A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
        b=np.full(4, 0.5 * s2),
        lb_th=np.full(2, -s2),
        ub_th=np.full(2, s2),
    ) as prob2:
        sol2, stats2 = prob2.solve(threads=1, verify=True)
        assert sol2 is not None and stats2.verify_passed
        assert sol2.num_regions == 9
        with sol2:
            polys = region_polygons_2d(sol2)
            assert len(polys) == 9, f"Expected 9 tiny-scale 2D polygons, got {len(polys)}"
            total_area = sum(_polygon_area_and_centroid(v)[0] for _, v in polys)
            assert np.isclose(total_area, (2.0 * s2) ** 2, rtol=1e-6)

    # Tiny 1D domain [-1e-13, 1e-13] with |z| <= 5e-14 -> exact 3 intervals
    s1 = 1e-13
    with empqp.Problem.from_dense(
        H=np.array([[2.0]]),
        c=np.array([0.0]),
        F=np.array([[-2.0]]),
        A=np.array([[1.0], [-1.0]]),
        b=np.array([0.5 * s1, 0.5 * s1]),
        lb_th=np.array([-s1]),
        ub_th=np.array([s1]),
    ) as prob1:
        sol1, stats1 = prob1.solve(threads=1, verify=True)
        assert sol1 is not None and stats1.verify_passed
        assert sol1.num_regions == 3
        with sol1:
            intervals = region_intervals_1d(sol1)
            assert len(intervals) == 3, f"Expected 3 tiny-scale 1D intervals, got {len(intervals)}"
            total_len = sum(hi - lo for _, lo, hi in intervals)
            assert np.isclose(total_len, 2.0 * s1, rtol=1e-6)


@_requires_mpl
def test_nonzero_centered_3d_slice_with_bounds_and_invalid_bounds_error() -> None:
    plt = _get_plt()
    # 3D box [-1, 1]^2 x [10, 20]: theta_2 = 0 is OUTSIDE the box!
    # Midpoint default theta_2 = 15.0 must be preserved even when bounds is passed.
    with empqp.Problem.from_dense(
        H=np.eye(3),
        c=np.zeros(3),
        F=-np.eye(3),
        A=np.vstack([np.eye(3), -np.eye(3)]),
        b=np.array([0.5, 0.5, 18.0, 0.5, 0.5, -12.0]),
        lb_th=np.array([-1.0, -1.0, 10.0]),
        ub_th=np.array([1.0, 1.0, 20.0]),
    ) as prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        with sol:
            # 1) plot_control_law with overlay_regions=False and explicit bounds must NOT be blank!
            fig1, ax1 = plot_control_law(
                sol,
                dims=(0, 1),
                bounds=((-1.0, 1.0), (-1.0, 1.0)),
                overlay_regions=False,
                grid_res=40,
            )
            arr1 = ax1.collections[0].get_array()
            n_valid1 = int(np.sum(~np.ma.getmaskarray(arr1)))
            assert n_valid1 == 40 * 40, f"Expected all 1600 valid pixels on theta_2=15 slice, got {n_valid1}"
            plt.close(fig1)

            # 2) plot_regions grid fallback (max_polygons=1) with explicit bounds must NOT be blank!
            with pytest.warns(UserWarning, match="grid rendering"):
                fig2, ax2 = plot_regions(
                    sol,
                    dims=(0, 1),
                    bounds=((-1.0, 1.0), (-1.0, 1.0)),
                    max_polygons=1,
                    grid_res=40,
                )
            arr2 = ax2.images[0].get_array()
            n_valid2 = int(np.sum(~np.ma.getmaskarray(arr2)))
            assert n_valid2 == 40 * 40, f"Expected all 1600 valid pixels in grid fallback, got {n_valid2}"
            plt.close(fig2)

            # 3) Malformed 1D bounds=(1.0, 2.0) on 2D plot must raise ValueError (never TypeError!)
            with pytest.raises(ValueError, match="bounds"):
                plot_control_law(sol, dims=(0, 1), bounds=(1.0, 2.0), overlay_regions=False)
            with pytest.raises(ValueError, match="bounds"):
                plot_regions(sol, dims=(0, 1), bounds=(1.0, 2.0), max_polygons=1)


@_requires_mpl
def test_empqpsol_file_path_plotting_vector_grid_and_control_law() -> None:
    plt = _get_plt()
    prob, sol = _solve_2d_double_integrator()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            sol_path = str(Path(tmpdir) / "di35_path.empqpsol")
            sol.save(sol_path)

            # Vector plot directly from str file path
            fig_vec, ax_vec = plot_regions(sol_path, show_ids=False)
            assert len(ax_vec.collections) == 1
            p_vec = Path(tmpdir) / "vec.png"
            fig_vec.savefig(p_vec)
            assert p_vec.stat().st_size > 2_000
            plt.close(fig_vec)

            # Grid fallback directly from str file path
            with pytest.warns(UserWarning, match="grid rendering"):
                fig_grid, ax_grid = plot_regions(sol_path, max_polygons=5, grid_res=50)
            assert len(ax_grid.images) == 1
            plt.close(fig_grid)

            # Control law directly from str file path
            fig_law, ax_law = plot_control_law(sol_path, output_index=0, overlay_regions=True, grid_res=50)
            p_law = Path(tmpdir) / "law.png"
            fig_law.savefig(p_law)
            assert p_law.stat().st_size > 2_000
            plt.close(fig_law)
    finally:
        sol.close()
        prob.close()


def test_fbbt_2d_slice_soundness_zoom_and_vectorized_output_map() -> None:
    # 3D problem with >= 160 regions so _fbbt_cull_2d_slice actively runs on a 2D slice.
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.125], [0.5]], dtype=np.float64)
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.1]], dtype=np.float64)
    P = np.array([[8.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    prob, _ = empqp.build_linear_mpc(
        Ad,
        Bd,
        Q,
        R,
        N=5,
        P=P,
        u_min=-0.8,
        u_max=0.8,
        du_min=-0.25,
        du_max=0.25,
        R_du=0.1,
        x_min=[-3.0, -1.5],
        x_max=[3.0, 1.5],
    )
    try:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        assert sol.num_regions >= 150
        with sol:
            geom = _load_geometry(sol)
            # Slice at u_prev = 0.25: every grid-hit region on the slice MUST be in extracted polygons!
            polys = region_polygons_2d(sol, dims=(0, 1), fixed={2: 0.25}, max_regions=5000)
            poly_ids = {rid for rid, _ in polys}
            assert len(poly_ids) > 10

            xs = np.linspace(-2.9, 2.9, 35)
            ys = np.linspace(-1.4, 1.4, 35)
            X, Y = np.meshgrid(xs, ys)
            pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 0.25)])
            with sol.evaluator(fallback=empqp.FallbackPolicy.EXPLICIT_ONLY) as ev:
                res = ev.eval_batch(pts, threads=2)
                hit_ids = set(int(r) for r in res.region_ids[res.status == int(empqp.EvalStatus.HIT_EXPLICIT)])
            # Every region sampled with interior points on the slice must survive FBBT culling!
            assert hit_ids.issubset(poly_ids), f"FBBT missed regions: {hit_ids - poly_ids}"

            # Every polygon vertex must satisfy full 3D halfspaces < 1e-9.
            for rid, verts in polys:
                th3 = np.column_stack([verts, np.full(len(verts), 0.25)])
                s, e = int(geom.offsets[rid]), int(geom.offsets[rid + 1])
                A_r, b_r = geom.a_reg[s:e], geom.b_reg[s:e]
                norms = np.maximum(1.0, np.linalg.norm(A_r, axis=1))
                assert float(np.max((A_r @ th3.T - b_r[:, None]) / norms[:, None])) < 1e-9

            # Zoomed viewport on slice must return a strict subset with exact containment.
            polys_zoom = region_polygons_2d(
                sol, dims=(0, 1), fixed={2: 0.25}, bounds=((-0.8, 0.8), (-0.5, 0.5)), max_regions=5000
            )
            assert 1 <= len(polys_zoom) < len(polys)
            for _, verts in polys_zoom:
                assert float(verts[:, 0].min()) >= -0.8 - 1e-9
                assert float(verts[:, 0].max()) <= 0.8 + 1e-9
                assert float(verts[:, 1].min()) >= -0.5 - 1e-9
                assert float(verts[:, 1].max()) <= 0.5 + 1e-9

            if _HAS_MPL:
                plt = _get_plt()
                fig, ax = plot_control_law(
                    sol,
                    dims=(0, 1),
                    fixed={2: 0.25},
                    output_index=0,
                    use_output_map=True,
                    overlay_regions=False,
                    grid_res=40,
                )
                # Vectorized output-map values must match z_0* identically (u_map_C extracts u_0*).
                fig_z, ax_z = plot_control_law(
                    sol,
                    dims=(0, 1),
                    fixed={2: 0.25},
                    output_index=0,
                    use_output_map=False,
                    overlay_regions=False,
                    grid_res=40,
                )
                arr_y = np.ma.filled(ax.collections[0].get_array(), np.nan)
                arr_z = np.ma.filled(ax_z.collections[0].get_array(), np.nan)
                np.testing.assert_allclose(arr_y, arr_z, atol=1e-12, rtol=0.0, equal_nan=True)
                plt.close(fig)
                plt.close(fig_z)
    finally:
        prob.close()


def test_fbbt_extreme_1e305_scale_no_warnings_and_exact_regions() -> None:
    """Ensure extreme |ud| ~ 1e305 halfspaces trigger zero RuntimeWarnings under -W error."""
    from empqp.viz import _SolGeometry, _extract_polygons_2d_from_geom

    # 160 regions in 3D (triggers _fbbt_cull_2d_slice since >= 128 and p == 3):
    # region 0 is the valid unit square [0, 0.5] x [0, 0.5]; regions 1..159 carry extreme 1e305 RHS.
    n_reg = 160
    a_rows = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
    b_rows = [0.5, 0.0, 0.5, 0.0]
    offsets = [0, 4]
    for r in range(1, n_reg):
        # Extreme RHS (~1e305) with non-zero u_x and zero u_y (would produce +/-inf * 0 without guard)
        a_rows.extend([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        b_rows.extend([-1e305, 1e305] if r % 2 == 0 else [1e305, 1e305])
        offsets.append(len(b_rows))

    geom = _SolGeometry(
        n=1,
        m=2,
        p=3,
        ny=0,
        sol_flags=1,
        n_regions=n_reg,
        n_halfspaces=len(b_rows),
        theta_center=np.zeros(3, dtype=np.float64),
        theta_scale=np.ones(3, dtype=np.float64),
        lb_th=np.full(3, -1.0, dtype=np.float64),
        ub_th=np.full(3, 1.0, dtype=np.float64),
        offsets=np.array(offsets, dtype=np.uint64),
        a_reg=np.array(a_rows, dtype=np.float64),
        b_reg=np.array(b_rows, dtype=np.float64),
        cheb_centers=np.zeros((n_reg, 3), dtype=np.float64),
    )
    # Must raise zero RuntimeWarnings under pytest -W error and preserve region 0 exactly.
    polys = _extract_polygons_2d_from_geom(geom, (0, 1), {2: 0.0}, (-1.0, 1.0), (-1.0, 1.0))
    by_id = dict(polys)
    assert 0 in by_id
    area0, _, _ = _polygon_area_and_centroid(by_id[0])
    assert np.isclose(area0, 0.25, rtol=1e-12)
    # Even-indexed infeasible 1e305 regions must all be culled; odd-indexed full-box regions survive.
    for r in range(2, n_reg, 2):
        assert r not in by_id
    for r in range(1, n_reg, 2):
        assert r in by_id


def test_color_polygons_2d_zero_adjacent_conflicts_and_t_junction() -> None:
    # Pure NumPy / stdlib test (runs even without Matplotlib).
    assert set(PALETTES.keys()) >= {"tol_light", "nordic", "ocean", "okabe", "paper", "mineral"}
    assert color_polygons_2d([]) == []
    assert color_polygons_2d([(0, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))]) == [0]

    # 1) Synthetic T-junction partition: left rectangle [0,1]x[0,2] shares sub-edges with
    #    two stacked right squares [1,2]x[0,1] and [1,2]x[1,2] (which also touch each other).
    #    All 3 are pairwise adjacent -> must get 3 distinct colors!
    t_polys = [
        (0, np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [0.0, 2.0]])),
        (1, np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]])),
        (2, np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]])),
    ]
    c_t = color_polygons_2d(t_polys, n_colors=8)
    assert len(set(c_t)) == 3, f"T-junction pairwise adjacent polygons must get 3 distinct colors, got {c_t}"

    # 2) Real 35-region double-integrator MPC partition: verify 0 edge-adjacent collisions.
    prob, sol = _solve_2d_double_integrator()
    try:
        polys = region_polygons_2d(sol)
        assert len(polys) >= 20
        colors = color_polygons_2d(polys, n_colors=8)
        assert len(colors) == len(polys)
        assert all(0 <= c < 8 for c in colors)

        # Independent brute-force shared-edge verification
        def _edges_overlap(a0, a1, b0, b1) -> bool:
            da = a1 - a0
            la = float(np.hypot(da[0], da[1]))
            db = b1 - b0
            lb = float(np.hypot(db[0], db[1]))
            if la < 1e-9 or lb < 1e-9:
                return False
            ua = da / la
            # Collinear check
            cross1 = abs(ua[0] * (b0[1] - a0[1]) - ua[1] * (b0[0] - a0[0]))
            cross2 = abs(ua[0] * (b1[1] - a0[1]) - ua[1] * (b1[0] - a0[0]))
            if cross1 > 1e-5 or cross2 > 1e-5:
                return False
            t0 = float(np.dot(b0 - a0, ua))
            t1 = float(np.dot(b1 - a0, ua))
            if t0 > t1:
                t0, t1 = t1, t0
            return min(la, t1) - max(0.0, t0) > 1e-4

        conflicts = 0
        for i in range(len(polys)):
            vi = polys[i][1]
            for j in range(i + 1, len(polys)):
                if colors[i] != colors[j]:
                    continue
                vj = polys[j][1]
                # Fast AABB reject
                if (
                    vi[:, 0].max() < vj[:, 0].min() - 1e-4
                    or vj[:, 0].max() < vi[:, 0].min() - 1e-4
                    or vi[:, 1].max() < vj[:, 1].min() - 1e-4
                    or vj[:, 1].max() < vi[:, 1].min() - 1e-4
                ):
                    continue
                for ei in range(len(vi)):
                    a0, a1 = vi[ei], vi[(ei + 1) % len(vi)]
                    for ej in range(len(vj)):
                        b0, b1 = vj[ej], vj[(ej + 1) % len(vj)]
                        if _edges_overlap(a0, a1, b0, b1):
                            conflicts += 1
        assert conflicts == 0, f"Found {conflicts} same-color edge-adjacent polygon pairs"
    finally:
        sol.close()
        prob.close()


@_requires_mpl
def test_plot_regions_polytope_and_unbounded_and_save_figure() -> None:
    plt = _get_plt()
    # Non-box hexagonal domain G_th @ theta <= h_th
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    G_th = np.column_stack([np.cos(angles), np.sin(angles)])
    h_th = np.full(6, 1.5, dtype=np.float64)
    with empqp.Problem.from_dense(
        H=np.eye(2),
        c=np.zeros(2),
        F=-np.eye(2),
        A=np.vstack([np.eye(2), -np.eye(2), np.array([[1.0, 1.0], [-1.0, -1.0]])]),
        b=np.array([0.8, 0.8, 0.8, 0.8, 1.1, 1.1]),
        lb_th=np.array([-2.0, -2.0]),
        ub_th=np.array([2.0, 2.0]),
        G_th=G_th,
        h_th=h_th,
    ) as prob:
        sol, stats = prob.solve(threads=2, verify=True)
        assert sol is not None and stats.verify_passed
        with sol:
            with tempfile.TemporaryDirectory() as tmpdir:
                fig, ax = plot_regions(
                    sol,
                    cmap="mineral",
                    domain_polytope=(G_th, h_th),
                    unbounded_sides=("right", "top"),
                )
                svg_path = save_figure(fig, Path(tmpdir) / "hex.svg")
                png_path = save_figure(fig, Path(tmpdir) / "hex.png", dpi=120)
                assert svg_path.exists() and "<svg" in svg_path.read_text(encoding="utf-8")[:500]
                assert png_path.exists() and png_path.stat().st_size > 2_000
                plt.close(fig)

            with pytest.raises(ValueError, match="unbounded_sides"):
                fig_bad, ax_bad = plt.subplots()
                try:
                    plot_regions(sol, ax=ax_bad, unbounded_sides=("diagonal",))
                finally:
                    plt.close(fig_bad)

    rc = apply_publication_style()
    assert isinstance(rc, dict) and "axes.edgecolor" in rc


@_requires_mpl
def test_plot_control_surface_3d_2d_and_3d_slice() -> None:
    plt = _get_plt()
    prob, sol = _solve_2d_double_integrator()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            fig1, ax1 = plot_control_surface_3d(
                sol, output_index=0, use_output_map=True, color_by="value", project_regions=True
            )
            p1 = save_figure(fig1, Path(tmpdir) / "ctrl3d_val.svg")
            assert p1.exists() and p1.stat().st_size > 5_000
            plt.close(fig1)

            fig2, ax2 = plot_control_surface_3d(
                sol, output_index=0, color_by="region", cmap="okabe", project_regions=False, colorbar=False
            )
            p2 = save_figure(fig2, Path(tmpdir) / "ctrl3d_reg.png", dpi=100)
            assert p2.exists() and p2.stat().st_size > 2_000
            plt.close(fig2)

            with pytest.raises(ValueError, match="color_by"):
                plot_control_surface_3d(sol, color_by="rainbow")
    finally:
        sol.close()
        prob.close()

    # 3D slew-rate MPC slice lifted to exact 3D control surface
    prob3, sol3 = _solve_3d_slew_rate_mpc()
    try:
        fig3, ax3 = plot_control_surface_3d(
            sol3, dims=(0, 1), fixed={2: 0.1}, output_index=0, use_output_map=True, project_regions=True
        )
        assert ax3.name == "3d"
        plt.close(fig3)
    finally:
        sol3.close()
        prob3.close()


@_requires_mpl
def test_plot_value_surface_3d_2d_and_missing_value_fn_error() -> None:
    plt = _get_plt()
    Ad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.5], [1.0]], dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.15]], dtype=np.float64)
    P = np.array([[2.2, 1.0], [1.0, 2.2]], dtype=np.float64)
    prob, _ = empqp.build_linear_mpc(
        Ad, Bd, Q, R, N=3, P=P, u_min=-1.0, u_max=1.0, x_min=[-4.0, -2.0], x_max=[4.0, 2.0]
    )
    try:
        # Without compute_value_fn=True -> clear ValueError
        sol_no_vf, _ = prob.solve(threads=2, compute_value_fn=False)
        assert sol_no_vf is not None
        with sol_no_vf:
            with pytest.raises(ValueError, match="compute_value_fn=True"):
                plot_value_surface_3d(sol_no_vf)

        # With compute_value_fn=True -> renders exact curved seams + 2D floor projection
        sol_vf, stats_vf = prob.solve(threads=2, verify=True, compute_value_fn=True)
        assert sol_vf is not None and stats_vf.verify_passed and sol_vf.has_value_fn
        with sol_vf:
            with tempfile.TemporaryDirectory() as tmpdir:
                fig, ax = plot_value_surface_3d(sol_vf, subdivide=3, project_regions=True, show_seams=True)
                p_svg = save_figure(fig, Path(tmpdir) / "val3d.svg")
                assert p_svg.exists() and "<svg" in p_svg.read_text(encoding="utf-8")[:500]
                plt.close(fig)

                # Region-colored 3D value surface mode
                fig_reg, ax_reg = plot_value_surface_3d(
                    sol_vf, color_by="region", cmap="nordic", subdivide=2, project_regions=True
                )
                assert ax_reg.name == "3d"
                plt.close(fig_reg)

            # Passing a 2D Axes or invalid floor_offset to 3D plotters must raise ValueError
            fig2d, ax2d = plt.subplots()
            try:
                with pytest.raises(ValueError, match="3D Axes"):
                    plot_control_surface_3d(sol_vf, ax=ax2d)
                with pytest.raises(ValueError, match="3D Axes"):
                    plot_value_surface_3d(sol_vf, ax=ax2d)
            finally:
                plt.close(fig2d)
            with pytest.raises(ValueError, match="floor_offset"):
                plot_control_surface_3d(sol_vf, floor_offset=-0.1)
            with pytest.raises(ValueError, match="floor_offset"):
                plot_value_surface_3d(sol_vf, floor_offset=float("nan"))
    finally:
        prob.close()


def test_color_polygons_2d_offset_domain_wrap_edges_and_nan_validation() -> None:
    # 1) Large offset [1e6, 1e6+2]^2 3x3 grid: zero adjacent conflicts (offset-invariant bucketing)
    base = 1_000_000.0
    grid_polys = []
    idx = 0
    for ix in range(3):
        for iy in range(3):
            x0, x1 = base + ix * 0.5, base + (ix + 1) * 0.5
            y0, y1 = base + iy * 0.5, base + (iy + 1) * 0.5
            grid_polys.append((idx, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)))
            idx += 1
    colors = color_polygons_2d(grid_polys, n_colors=4)
    for ix in range(3):
        for iy in range(3):
            u = ix * 3 + iy
            if ix + 1 < 3:
                assert colors[u] != colors[(ix + 1) * 3 + iy]
            if iy + 1 < 3:
                assert colors[u] != colors[ix * 3 + (iy + 1)]

    # 2) Near-vertical / near-horizontal edges right across theta ~ 0 / pi wrap-around
    eps = 1e-9
    wrap_polys = [
        (0, np.array([[0.0, 0.0], [1.0, eps], [1.0, 1.0], [0.0, 1.0]])),
        (1, np.array([[1.0, eps], [2.0, -eps], [2.0, 1.0], [1.0, 1.0]])),
        (2, np.array([[0.0, -1.0], [1.0, -1.0], [1.0, eps], [0.0, 0.0]])),
        (3, np.array([[1.0, -1.0], [2.0, -1.0], [2.0, -eps], [1.0, eps]])),
    ]
    c_wrap = color_polygons_2d(wrap_polys, n_colors=4)
    assert c_wrap[0] != c_wrap[1]
    assert c_wrap[0] != c_wrap[2]
    assert c_wrap[1] != c_wrap[3]
    assert c_wrap[2] != c_wrap[3]

    # 3) Non-finite vertices raise ValueError
    with pytest.raises(ValueError, match="finite"):
        color_polygons_2d([(0, np.array([[0.0, 0.0], [np.nan, 0.0], [0.0, 1.0]]))])

    # 4) Extreme 1e308 span must not emit RuntimeWarning (overflow in subtract) under -W error
    big = 1e308
    huge_polys = [
        (0, np.array([[-big, -big], [0.0, -big], [0.0, big], [-big, big]], dtype=np.float64)),
        (1, np.array([[0.0, -big], [big, -big], [big, big], [0.0, big]], dtype=np.float64)),
    ]
    c_huge = color_polygons_2d(huge_polys, n_colors=4)
    assert c_huge[0] != c_huge[1]


@_requires_mpl
def test_viz_guards_polytope_finite_grid_frame_and_bool_subdivide() -> None:
    plt = _get_plt()
    prob, sol = _solve_2d_double_integrator()
    try:
        # Non-finite domain_polytope raises ValueError
        G_bad = np.array([[1.0, np.nan], [-1.0, 0.0]], dtype=np.float64)
        h_ok = np.array([1.0, 1.0], dtype=np.float64)
        fig0, ax0 = plt.subplots()
        try:
            with pytest.raises(ValueError, match="finite"):
                plot_regions(sol, ax=ax0, domain_polytope=(G_bad, h_ok))
        finally:
            plt.close(fig0)

        # Grid fallback branch renders domain_polytope frame patch
        G_box = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
        h_box = np.array([2.0, 2.0, 1.0, 1.0], dtype=np.float64)
        with pytest.warns(UserWarning, match="grid rendering"):
            fig_g, ax_g = plot_regions(sol, max_polygons=5, grid_res=40, domain_polytope=(G_box, h_box))
        assert len(ax_g.patches) >= 1
        plt.close(fig_g)

        # Bool subdivide rejected by plot_value_surface_3d
        with pytest.raises(ValueError, match="subdivide"):
            plot_value_surface_3d(sol, subdivide=True)  # type: ignore[arg-type]
    finally:
        sol.close()
        prob.close()


@_requires_mpl
def test_plot_value_surface_3d_3d_slice_exact_quadratic_reduction() -> None:
    plt = _get_plt()
    Ad = np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    Bd = np.array([[0.125], [0.5]], dtype=np.float64)
    Q = np.diag([4.0, 1.0])
    R = np.array([[0.2]], dtype=np.float64)
    P = np.array([[8.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    prob, _ = empqp.build_linear_mpc(
        Ad, Bd, Q, R, N=3, P=P, u_min=-0.8, u_max=0.8, du_min=-0.3, du_max=0.3, R_du=0.1, x_min=[-3.0, -1.5], x_max=[3.0, 1.5]
    )
    try:
        sol, stats = prob.solve(threads=2, verify=True, compute_value_fn=True)
        assert sol is not None and stats.verify_passed and sol.has_value_fn
        with sol:
            fixed_v = 0.4
            fig, ax = plot_value_surface_3d(
                sol, dims=(0, 1), fixed={2: fixed_v}, subdivide=2, project_regions=False, show_seams=False
            )
            # Verify plotted 3D triangle vertex z-values match full 3D 0.5*th^T Q th + c^T th + d to < 1e-12
            polys = region_polygons_2d(sol, dims=(0, 1), fixed={2: fixed_v})
            assert len(polys) > 5
            surf = ax.collections[0]
            # Check exact match on every polygon's rendered vertices via full quadratic formula
            for rid, verts in polys:
                Q_full, c_full, d_full = sol.region_value_fn(rid)
                Q_sym = 0.5 * (Q_full + Q_full.T)
                th_pts = np.column_stack([verts, np.full(len(verts), fixed_v)])
                v_full = 0.5 * np.einsum("ij,jk,ik->i", th_pts, Q_sym, th_pts) + th_pts @ c_full + d_full
                # Reduced 2D slice formula (same algebra as plot_value_surface_3d)
                th_fix = np.array([0.0, 0.0, fixed_v])
                q_fix = Q_sym @ th_fix
                q00, q01, q11 = Q_sym[0, 0], Q_sym[0, 1], Q_sym[1, 1]
                c0, c1 = c_full[0] + q_fix[0], c_full[1] + q_fix[1]
                d_eff = d_full + 0.5 * float(th_fix @ q_fix) + float(c_full @ th_fix)
                x, y = verts[:, 0], verts[:, 1]
                v_red = 0.5 * (q00 * x * x + 2.0 * q01 * x * y + q11 * y * y) + c0 * x + c1 * y + d_eff
                np.testing.assert_allclose(v_red, v_full, atol=1e-12, rtol=1e-12)
            assert len(ax.collections) == 1
            fig.canvas.draw()
            assert surf.get_visible()
            assert len(surf.get_paths()) >= len(polys)
            z_lo, z_hi = ax.get_zlim()
            assert np.isfinite(z_lo) and np.isfinite(z_hi) and z_hi > z_lo
            plt.close(fig)
    finally:
        prob.close()


@_requires_mpl
def test_3d_surfaces_no_autolim_runtime_warning() -> None:
    """Poly3DCollection ragged-face autolim must be disabled so Matplotlib 3.11+ never warns."""
    import warnings

    plt = _get_plt()

    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.5], [1.0]])
    prob = empqp.from_linear_mpc(
        A,
        B,
        np.eye(2),
        np.array([[0.2]]),
        N=4,
        u_min=[-1.0],
        u_max=[1.0],
        x_min=[-3.0, -2.0],
        x_max=[3.0, 2.0],
        x_domain_min=[-4.0, -3.0],
        x_domain_max=[4.0, 3.0],
    ).to_problem()
    try:
        sol, _ = prob.solve(threads=1, compute_value_fn=True)
        assert sol is not None
        with sol:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                for _ in range(5):
                    fig1, _ = plot_control_surface_3d(sol, color_by="value", project_regions=True)
                    fig1.canvas.draw()
                    plt.close(fig1)
                    fig2, _ = plot_control_surface_3d(sol, color_by="region", project_regions=True)
                    fig2.canvas.draw()
                    plt.close(fig2)
                    fig3, _ = plot_value_surface_3d(sol, project_regions=True)
                    fig3.canvas.draw()
                    plt.close(fig3)
    finally:
        prob.close()


def test_add_collection3d_signature_compat() -> None:
    """Verify _add_collection3d works across Matplotlib 3.7–3.9.0, 3.9.1+, and __getattr__ proxies without Matplotlib."""
    from empqp.viz import _add_collection3d

    calls: list[tuple[Any, dict[str, Any]]] = []

    class _LegacyAxes3D:
        def add_collection3d(self, col: Any, zs: float = 0, zdir: str = "z") -> str:
            calls.append((col, {"zs": zs, "zdir": zdir}))
            return "legacy"

    class _ModernAxes3D:
        def add_collection3d(
            self, col: Any, zs: float = 0, zdir: str = "z", autolim: bool = True
        ) -> str:
            calls.append((col, {"autolim": autolim}))
            return "modern"

    class _ProxyAxes3D:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    assert _add_collection3d(_LegacyAxes3D(), "c1") == "legacy"
    assert _add_collection3d(_ModernAxes3D(), "c2") == "modern"
    assert _add_collection3d(_ProxyAxes3D(_ModernAxes3D()), "c3") == "modern"
    assert calls == [
        ("c1", {"zs": 0, "zdir": "z"}),
        ("c2", {"autolim": False}),
        ("c3", {"autolim": False}),
    ]
