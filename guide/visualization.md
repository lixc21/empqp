# Visualization Gallery (`empqp.viz`)

`empqp.viz` draws exact 2D critical-region partitions, 3D control surfaces, and 3D value functions as crisp vector graphics (no grid sampling). Install with `pip install "empqp[viz]"` ([example](https://github.com/lixc21/empqp/blob/main/examples/python/04_visualize_partitions.py) · [figure script](https://github.com/lixc21/empqp/blob/main/scripts/generate_doc_figures.py)).

## 1. 3D Piecewise-Affine Control Surface

Lift each 2D region into a colored 3D facet so saturated plateaus and switching seams stand out.

![3D region-colored piecewise-affine control surface](assets/figures/control_surface_3d_standalone.svg)

```python
fig, ax = empqp.plot_control_surface_3d(
    sol, output_index=0, use_output_map=True, color_by="region", cmap="tol_light",
)
empqp.save_figure(fig, "control_surface_3d.svg")
```

## 2. Dense 2D Partition & Vector Zoom

Graph coloring gives adjacent regions distinct colors, keeping dense partitions legible even under deep zoom.

![1,669-region 2D critical-region partition with 6x vector zoom](assets/figures/dense_partition_2d.svg)

```python
fig, ax = empqp.plot_regions(sol, cmap="ocean", graph_coloring=True)
zoom_polys = empqp.region_polygons_2d(sol, bounds=((0.75, 1.90), (-2.15, -1.00)))
```

## 3. Bounded, Polyhedral, and Open-Horizon Domains

Hatch infeasible regions, clip to a general polytope (`domain_polytope`), or plot unbounded directions (`unbounded_sides`).

![Parameter domain geometries: infeasible corners, octagonal polytope, and open-horizon view](assets/figures/domain_geometry_showcase.svg)

```python
empqp.plot_regions(sol_poly, cmap="tol_light", domain_polytope=(G_th, h_th))
empqp.plot_regions(
    sol_open, bounds=((0.0, 4.0), (0.0, 4.0)),
    cmap="nordic", infeasible_hatch=False, unbounded_sides=("right", "top"),
)
```

## 4. Piecewise-Quadratic Value Function $V^*(\theta)$

Enable `compute_value_fn=True` during solving to plot the 3D value surface and its switching seams.

![Piecewise-quadratic value function 3D surface and 2D contours](assets/figures/value_surface_3d.svg)

```python
sol, stats = prob.solve(threads=4, verify=True, compute_value_fn=True)
fig, ax = empqp.plot_value_surface_3d(sol, color_by="value", cmap="YlGnBu", show_seams=True)
```

## 5. Pure Multi-Parametric LP ($H = 0$)

Pass `H=None` for pure mpLP; matching `cmap` aligns 2D region colors 1-to-1 with the 3D control surface.

![Pure multi-parametric LP 2D partition and 3D minimum-norm control surface](assets/figures/psd_mplp_showcase.svg)

```python
with empqp.Problem.from_dense(H=None, c=c, F=F, A=A, b=b, S=S, lb_th=lb, ub_th=ub, u_map_C=C) as prob:
    sol, stats = prob.solve(threads=4, verify=True)
    empqp.plot_regions(sol, cmap="tol_light")
    empqp.plot_control_surface_3d(sol, use_output_map=True, color_by="region", cmap="tol_light")
```

Regenerate all figures: `python scripts/generate_doc_figures.py --svg-dir guide/assets/figures`.
