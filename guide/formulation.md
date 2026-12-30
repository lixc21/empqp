# Problem Formulation & Linear MPC

## 1. Standard Form

For parameter $\theta \in \mathbb{R}^p$ and decision variable $z \in \mathbb{R}^n$, empQP solves:

$$
\begin{aligned}
z^*(\theta) = \arg\min_{z \in \mathbb{R}^n} \quad & \frac{1}{2} z^\top H z + (c + F \theta)^\top z \\
\text{s.t.} \quad & A z \le b + S \theta, \quad A_{\text{eq}} z = b_{\text{eq}} + S_{\text{eq}} \theta, \\
& lb_\theta \le \theta \le ub_\theta, \quad G_\theta \theta \le h_\theta.
\end{aligned}
$$

- **Supported classes:** Strictly convex mpQP ($H \succ 0$), PSD mpQP ($H \succeq 0$), and pure mpLP (`H=None` / `NULL`). When optima are non-unique, empQP picks the minimum-norm solution.
- **Output projection:** Optionally attach $y^*(\theta) = C z^*(\theta) + d$ (e.g., extract only $u_0^*$ from an $N$-step MPC vector).

### Field Mapping Across Languages

| Math | Shape | Python (`Problem.from_dense`) / C99 (`empqp.h`) | Rust (`MpqpRaw`) / `.mpqpbin` |
|---|---|---|---|
| $H$ | $(n, n)$ | `H` / `h` (`None` / `NULL` for pure mpLP) | `h` (zeros for pure mpLP) |
| $c, F$ | $(n,), (n, p)$ | `c`, `F` / `f` (default zeros) | `f`, `f_th` |
| $A, b, S$ | $(m_{\text{ineq}}, n), (m_{\text{ineq}},), (m_{\text{ineq}}, p)$ | `A`, `b`, `S` | Stacked into `a`, `b`, `b_th` |
| $A_{\text{eq}}, b_{\text{eq}}, S_{\text{eq}}$ | $(m_{\text{eq}}, n), (m_{\text{eq}},), (m_{\text{eq}}, p)$ | `A_eq`, `b_eq`, `S_eq` | Included in `a`, `b`, `b_th`; ascending indices in `eq` |
| $lb_\theta, ub_\theta$ | $(p,), (p,)$ | `lb_th`, `ub_th` | `thmin`, `thmax` |
| $G_\theta, h_\theta$ | $(m_\theta, p), (m_\theta,)$ | `G_th`, `h_th` | `ath` (**transposed** $(p, k_\theta)$ row-major) and `bth` |
| $C, d$ | $(n_y, n), (n_y,)$ | `u_map_C`, `u_map_d` (or `set_output_map`) | `SolveSettings.output.output_map` |

!!! warning "Rust `MpqpRaw::ath` is transposed"
    Python (`G_th`) and C99 (`g_th`) take shape `(m_th, p)` and transpose automatically. Rust `MpqpRaw` and `.mpqpbin` store `ath` transposed as `(p, k_th)` row-major.

## 2. Linear MPC (`empqp.mpc`)

For $x_{k+1} = A_d x_k + B_d u_k$ ($k = 0, \dots, N-1$):

$$
\begin{aligned}
\min_{u_0, \dots, u_{N-1}} \quad & \frac{1}{2} e_N^\top P e_N + \frac{1}{2} \sum_{k=0}^{N-1} \left(e_k^\top Q e_k + u_k^\top R u_k + \Delta u_k^\top R_{\Delta u} \Delta u_k\right) \\
\text{s.t.} \quad & u_{\min} \le u_k \le u_{\max}, \quad \Delta u_{\min} \le u_k - u_{k-1} \le \Delta u_{\max}, \quad x_{\min} \le x_{k+1} \le x_{\max}.
\end{aligned}
$$

`empqp.LinearMpc.from_state_space(...)` condenses the horizon in pure NumPy, drops `±np.inf` bounds, and attaches the $u_0^*$ output map (`empqp.dare` computes LQR terminal weight $P$):

```python
import numpy as np
import empqp

A, B = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]])
Q, R = np.diag([4.0, 1.0]), np.array([[0.2]])
mpc = empqp.LinearMpc.from_state_space(
    A, B, Q=Q, R=R, N=4, P=empqp.dare(A, B, Q, R),
    u_min=-0.8, u_max=0.8, du_min=-0.25, du_max=0.25, R_du=0.1,
    x_min=[-3.0, -1.5], x_max=[3.0, 1.5],
)

sol, stats = mpc.solve(threads=2, verify=True)
with sol:
    theta = mpc.pack_theta(x0=[2.0, -0.5], u_prev=0.0)
    print(f"Regions: {sol.num_regions} | u0* = {mpc.extract_u0(sol.eval(theta).z)}")
```

**Common options** ([`02_linear_mpc.py`](https://github.com/lixc21/empqp/blob/main/examples/python/02_linear_mpc.py)):
- **Parameter vector order ($\theta$):** Always stacked as `[x0, ref, u_prev]` (`ref` is present when `track_reference=True`; `u_prev` is present when `du_min`/`du_max`/`R_du` is set; inspect `mpc.param_names` or build vectors via `mpc.pack_theta(...)`). Columns of `A_theta` follow this exact order.
- **Reference tracking:** `track_reference=True` (plus optional `C_ref` for $y_k = C_{\text{ref}} x_k$; when `C_ref` is supplied, `Q` and `P` have shape `(n_y, n_y)` matching the output dimension rather than `(n_x, n_x)`, and `ref_domain_min`/`ref_domain_max` must be provided to bound the output reference).
- **Slew-rate limits:** `du_min`, `du_max`, `R_du` (automatically appends `u_prev` to $\theta$).
- **Polytopic cuts:** `G_x`, `G_u`, `g_stage` (when `G_u` is given, $G_x x_k + G_u u_k \le g_{\text{stage}}$ starts at step $k = 0$; pure state cuts with `G_u=None` start at $k = 1$), terminal `G_f`/`g_f`, and parameter cuts `A_theta`/`b_theta`.
- **Inspect matrices:** Read `mpc.bounds` or call `empqp.condense_matrices(...)`.

## 3. Modeling Checklist

1. **Factor of $\frac{1}{2}$:** Objective is $\frac{1}{2} z^\top H z$ — multiply by `2.0` if your formula omits $\frac{1}{2}$.
2. **Convexity:** $H$ must be positive semidefinite on the equality nullspace (otherwise returns `NON_CONVEX`).
3. **Signs of $F$ and $S$:** Objective uses $+(c + F\theta)^\top z$; inequalities use $A z \le b + S \theta$.
4. **Tight parameter box:** Keep `lb_th`/`ub_th` finite and tight around $G_\theta \theta \le h_\theta$; fixed parameters (`lb == ub`) are eliminated automatically.
5. **Scaling:** Keep variables, parameters, and constraint rows near $O(1)$; rescale first if you see `NUMERICAL_ERROR`.
6. **Exact Bellman value function:** Condensed MPC drops the constant $x_0$ cost term; use an uncondensed equality formulation with $x_0 = \theta$ for exact non-negative $V^*(x_0)$ from `sol.region_value_fn(r)`.
