"""Pure-NumPy discrete-time linear MPC condensing for ``empQP``.

Converts discrete-time linear state-space MPC problems::

    x_{k+1} = A x_k + B u_k,   k = 0, ..., N - 1

into the exact dense multi-parametric quadratic program (mpQP) accepted by
:meth:`empqp.Problem.from_dense`, with zero additional external dependencies
beyond NumPy.

Supported MPC formulations
--------------------------
1. **State / output regulation** (``theta = x_0``):
   Minimize ``0.5 * (C_ref x_N)^T P (C_ref x_N) + 0.5 * sum_{k=0}^{N-1} [(C_ref x_k)^T Q (C_ref x_k) + u_k^T R u_k]``.
2. **Reference tracking** (``track_reference=True``, ``theta = [x_0; ref]``):
   Track a constant state reference ``x_ref`` (when ``C_ref is None``) or output
   reference ``y_ref`` (when ``C_ref`` is provided).
3. **Input slew-rate constraints & penalties** (``du_min`` / ``du_max`` / ``R_du``,
   appends ``u_{-1}`` to ``theta``):
   Constrain ``du_min <= u_k - u_{k-1} <= du_max`` and optionally penalize
   ``0.5 * sum_{k=0}^{N-1} du_k^T R_du du_k`` (combinable with reference tracking!).
4. **Rich constraints**:
   Box bounds on ``u_k``, ``x_k``, ``du_k`` (automatically omitting ``±inf`` rows),
   general stage polytopic constraints ``G_x x_k + G_u u_k <= g_stage``,
   terminal polytopic constraints ``G_f x_N <= g_f``, and optional polyhedral
   parameter domains ``A_theta theta <= b_theta``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator
from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

    from ._ffi import GeneratedC99, Problem, Solution, SolveStats


def _require_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "empqp.mpc requires NumPy; install it with `pip install \"empqp[numpy]\"`."
        ) from exc
    return np


# =========================================================================
# Validation & Coercion Helpers
# =========================================================================


def _as_real_f64(arr: Any, name: str) -> Any:
    """Convert ``arr`` to a float64 NumPy array, rejecting complex/bool/object/string dtypes."""
    np = _require_numpy()
    raw = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    if raw.dtype == np.float64:
        return raw
    if raw.dtype.kind not in ("f", "i", "u"):
        raise TypeError(
            f"`{name}` must contain real numeric values (float or int), got dtype {raw.dtype}"
        )
    return raw.astype(np.float64, copy=False)


def _as_2d_matrix(
    arr: Any,
    name: str,
    expected_rows: Optional[int] = None,
    expected_cols: Optional[int] = None,
    *,
    allow_scalar_1x1: bool = False,
    allow_1d_col: bool = False,
    allow_1d_row: bool = False,
) -> Any:
    np = _require_numpy()
    a = _as_real_f64(arr, name)
    if a.ndim == 0:
        if allow_scalar_1x1 and (expected_rows in (None, 1)) and (expected_cols in (None, 1)):
            a = a.reshape(1, 1)
        else:
            raise ValueError(
                f"`{name}` must be a 2D array"
                + (
                    f" of shape ({expected_rows}, {expected_cols})"
                    if expected_rows is not None and expected_cols is not None
                    else ""
                )
                + ", got a scalar"
            )
    elif a.ndim == 1:
        if allow_scalar_1x1 and a.shape == (1,) and (expected_rows in (None, 1)) and (expected_cols in (None, 1)):
            a = a.reshape(1, 1)
        elif allow_1d_col and (expected_rows is None or a.shape[0] == expected_rows) and (expected_cols in (None, 1)):
            a = a.reshape(a.shape[0], 1)
        elif allow_1d_row and (expected_cols is None or a.shape[0] == expected_cols) and (expected_rows in (None, 1)):
            a = a.reshape(1, a.shape[0])
        else:
            hint = ""
            if expected_rows is not None and expected_cols is not None:
                if expected_rows == expected_cols and a.shape[0] == expected_rows:
                    hint = f"; pass `np.diag({name})` if you meant a diagonal weight matrix"
                raise ValueError(
                    f"`{name}` expected shape ({expected_rows}, {expected_cols}), got {a.shape}{hint}"
                )
            raise ValueError(f"`{name}` must be a 2D matrix, got 1D shape {a.shape}")
    elif a.ndim != 2:
        raise ValueError(f"`{name}` must be a 2D matrix, got {a.ndim}D shape {a.shape}")

    if expected_rows is not None and a.shape[0] != expected_rows:
        raise ValueError(
            f"`{name}` expected {expected_rows} row(s), got shape {a.shape}"
        )
    if expected_cols is not None and a.shape[1] != expected_cols:
        raise ValueError(
            f"`{name}` expected {expected_cols} column(s), got shape {a.shape}"
        )
    if a.shape[0] <= 0 or a.shape[1] <= 0:
        raise ValueError(f"`{name}` must be non-empty, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"`{name}` must contain only finite values (no NaN or Inf)")
    return np.ascontiguousarray(a, dtype=np.float64)


def _as_1d_vector(
    arr: Any,
    name: str,
    expected_len: int,
    *,
    allow_inf: bool = False,
) -> Any:
    np = _require_numpy()
    v = _as_real_f64(arr, name)
    if v.ndim == 0:
        if expected_len == 1:
            v = v.reshape(1)
        else:
            raise ValueError(
                f"`{name}` expected 1D vector of length {expected_len}, got a scalar"
            )
    elif v.ndim != 1:
        raise ValueError(
            f"`{name}` expected 1D vector of length {expected_len}, got {v.ndim}D shape {v.shape}"
        )
    if v.shape[0] != expected_len:
        raise ValueError(
            f"`{name}` expected length {expected_len}, got {v.shape[0]}"
        )
    if np.any(np.isnan(v)):
        raise ValueError(f"`{name}` must not contain NaN")
    if not allow_inf and not np.all(np.isfinite(v)):
        raise ValueError(f"`{name}` must contain only finite values (got ±inf)")
    return np.ascontiguousarray(v, dtype=np.float64)


def _validate_sym_weight(
    mat: Any,
    name: str,
    dim: int,
    *,
    strictly_pd: bool,
) -> Any:
    np = _require_numpy()
    m = _as_2d_matrix(mat, name, dim, dim, allow_scalar_1x1=(dim == 1))
    scale = max(1.0, float(np.max(np.abs(m))))
    asym = float(np.max(np.abs(m - m.T)))
    if asym > 1e-10 * scale:
        raise ValueError(
            f"`{name}` must be symmetric (max |{name} - {name}^T| = {asym:.3e} > {1e-10 * scale:.3e})"
        )
    m_sym = 0.5 * (m + m.T)
    eigs = np.linalg.eigvalsh(m_sym)
    min_eig = float(eigs[0])
    eig_scale = float(np.max(np.abs(eigs)))
    if strictly_pd:
        if min_eig <= 0.0 or min_eig <= 1e-14 * eig_scale:
            raise ValueError(
                f"`{name}` must be strictly positive definite (min eigenvalue = {min_eig:.3e})"
            )
    else:
        if min_eig < -1e-10 * max(1e-30, eig_scale):
            raise ValueError(
                f"`{name}` must be positive semidefinite (min eigenvalue = {min_eig:.3e})"
            )
    return np.ascontiguousarray(m_sym, dtype=np.float64)


def _validate_box_pair(
    lb: Optional[Any],
    ub: Optional[Any],
    lb_name: str,
    ub_name: str,
    dim: int,
    *,
    allow_inf: bool = True,
) -> Tuple[Optional[Any], Optional[Any]]:
    np = _require_numpy()
    v_lb = _as_1d_vector(lb, lb_name, dim, allow_inf=allow_inf) if lb is not None else None
    v_ub = _as_1d_vector(ub, ub_name, dim, allow_inf=allow_inf) if ub is not None else None

    if v_lb is not None and np.any(np.isposinf(v_lb)):
        raise ValueError(f"`{lb_name}` cannot contain +inf (infeasible lower bound)")
    if v_ub is not None and np.any(np.isneginf(v_ub)):
        raise ValueError(f"`{ub_name}` cannot contain -inf (infeasible upper bound)")
    if v_lb is not None and v_ub is not None:
        bad = np.nonzero(v_lb > v_ub)[0]
        if bad.size > 0:
            idx = int(bad[0])
            raise ValueError(
                f"`{lb_name}[{idx}]` ({v_lb[idx]}) exceeds `{ub_name}[{idx}]` ({v_ub[idx]})"
            )
    return v_lb, v_ub


# =========================================================================
# Public Data Structures
# =========================================================================


@dataclass(frozen=True)
class ParamBlock:
    """Describes one contiguous slice inside the condensed parameter vector ``theta``."""

    name: str
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class MpcModelMeta:
    """Metadata and convenience helpers for a condensed discrete-time linear MPC."""

    n_states: int
    n_inputs: int
    horizon: int
    n_decisions: int
    n_params: int
    n_ineq: int
    n_theta_ineq: int
    track_reference: bool
    n_ref: int
    has_slew_rate: bool
    param_layout: Tuple[ParamBlock, ...]

    @property
    def param_names(self) -> Tuple[str, ...]:
        """Ordered block names in ``theta`` (e.g., ``('x0',)`` or ``('x0', 'ref', 'u_prev')``)."""
        return tuple(blk.name for blk in self.param_layout)

    def param_slice(self, name: str) -> slice:
        """Return the slice of ``theta`` corresponding to ``name`` (``'x0'``, ``'ref'``, ``'u_prev'``)."""
        for blk in self.param_layout:
            if blk.name == name:
                return blk.slice
        raise KeyError(
            f"Unknown parameter block {name!r}; available blocks: {self.param_names}"
        )

    def pack_theta(
        self,
        x0: ArrayLike,
        *,
        ref: Optional[ArrayLike] = None,
        u_prev: Optional[ArrayLike] = None,
    ) -> "NDArray[np.float64]":
        """Pack ``(x0, ref, u_prev)`` into a C-contiguous ``float64`` vector or batch matrix.

        Supports both single queries (1D ``x0`` of shape ``(n_states,)`` -> ``(n_params,)``)
        and batched queries (2D ``x0`` of shape ``(B, n_states)`` -> ``(B, n_params)``).
        """
        np = _require_numpy()
        x0_arr = _as_real_f64(x0, "x0")
        is_batch = x0_arr.ndim == 2
        if x0_arr.ndim == 0 and self.n_states == 1:
            x0_arr = x0_arr.reshape(1)
        elif x0_arr.ndim == 1:
            if x0_arr.shape[0] != self.n_states:
                raise ValueError(
                    f"`x0` expected length {self.n_states}, got {x0_arr.shape[0]}"
                )
        elif x0_arr.ndim == 2:
            if x0_arr.shape[1] != self.n_states:
                raise ValueError(
                    f"batched `x0` expected shape (B, {self.n_states}), got {x0_arr.shape}"
                )
        else:
            raise ValueError(
                f"`x0` must be 1D ({self.n_states},) or 2D (B, {self.n_states}), got {x0_arr.shape}"
            )

        batch_n = x0_arr.shape[0] if is_batch else None
        parts = [x0_arr]

        def _coerce_part(val: Optional[ArrayLike], dim: int, label: str) -> Any:
            if val is None:
                raise ValueError(
                    f"`{label}` is required for this MPC model (param_layout={self.param_names})"
                )
            arr = _as_real_f64(val, label)
            if not is_batch:
                return _as_1d_vector(arr, label, dim, allow_inf=False)
            if arr.ndim == 0 and dim == 1:
                return np.full((batch_n, 1), float(arr), dtype=np.float64)
            if arr.ndim == 1 and arr.shape[0] == dim:
                return np.broadcast_to(arr.reshape(1, dim), (batch_n, dim))
            if arr.ndim == 2 and arr.shape == (batch_n, dim):
                return arr
            raise ValueError(
                f"`{label}` expected shape ({batch_n}, {dim}) or ({dim},), got {arr.shape}"
            )

        if self.track_reference:
            parts.append(_coerce_part(ref, self.n_ref, "ref"))
        elif ref is not None:
            raise ValueError("`ref` was passed, but this MPC model has `track_reference=False`")

        if self.has_slew_rate:
            parts.append(_coerce_part(u_prev, self.n_inputs, "u_prev"))
        elif u_prev is not None:
            raise ValueError("`u_prev` was passed, but this MPC model has no slew-rate terms")

        axis = 1 if is_batch else 0
        out = np.ascontiguousarray(np.concatenate(parts, axis=axis), dtype=np.float64)
        if not np.all(np.isfinite(out)):
            raise ValueError("Packed `theta` must contain only finite values (no NaN or Inf)")
        return out

    def extract_u0(self, z: ArrayLike) -> "NDArray[np.float64]":
        """Extract the first-step control action ``u_0*`` from optimal decision vector(s) ``z``."""
        np = _require_numpy()
        arr = _as_real_f64(z, "z")
        if arr.ndim == 1:
            if arr.shape[0] != self.n_decisions:
                raise ValueError(
                    f"`z` expected length {self.n_decisions}, got {arr.shape[0]}"
                )
            return np.ascontiguousarray(arr[: self.n_inputs], dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[1] != self.n_decisions:
                raise ValueError(
                    f"batched `z` expected shape (B, {self.n_decisions}), got {arr.shape}"
                )
            return np.ascontiguousarray(arr[:, : self.n_inputs], dtype=np.float64)
        raise ValueError(
            f"`z` must be 1D ({self.n_decisions},) or 2D (B, {self.n_decisions}), got {arr.shape}"
        )

    def extract_u_sequence(self, z: ArrayLike) -> "NDArray[np.float64]":
        """Reshape optimal decision vector(s) ``z`` into ``(N, n_inputs)`` or ``(B, N, n_inputs)``."""
        np = _require_numpy()
        arr = _as_real_f64(z, "z")
        if arr.ndim == 1:
            if arr.shape[0] != self.n_decisions:
                raise ValueError(
                    f"`z` expected length {self.n_decisions}, got {arr.shape[0]}"
                )
            return np.ascontiguousarray(arr.reshape(self.horizon, self.n_inputs), dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[1] != self.n_decisions:
                raise ValueError(
                    f"batched `z` expected shape (B, {self.n_decisions}), got {arr.shape}"
                )
            return np.ascontiguousarray(
                arr.reshape(arr.shape[0], self.horizon, self.n_inputs), dtype=np.float64
            )
        raise ValueError(
            f"`z` must be 1D ({self.n_decisions},) or 2D (B, {self.n_decisions}), got {arr.shape}"
        )


@dataclass(frozen=True)
class LinearMpcSpec:
    """Validated specification of a discrete-time linear MPC problem.

    Dynamics: ``x_{k+1} = A x_k + B u_k``, for ``k = 0, ..., N - 1``.

    Objective:
    ``0.5 * e_N^T P e_N + 0.5 * sum_{k=0}^{N-1} [e_k^T Q e_k + u_k^T R u_k + du_k^T R_du du_k]``
    where ``e_k = C_ref x_k - ref`` (with ``C_ref = I`` if omitted and ``ref = 0`` unless
    ``track_reference=True``) and ``du_k = u_k - u_{k-1}``.
    """

    A: Any
    B: Any
    Q: Any
    R: Any
    N: int
    P: Optional[Any] = None
    u_min: Optional[Any] = None
    u_max: Optional[Any] = None
    x_min: Optional[Any] = None
    x_max: Optional[Any] = None
    constrain_terminal_state: bool = True
    du_min: Optional[Any] = None
    du_max: Optional[Any] = None
    R_du: Optional[Any] = None
    track_reference: bool = False
    C_ref: Optional[Any] = None
    G_x: Optional[Any] = None
    G_u: Optional[Any] = None
    g_stage: Optional[Any] = None
    G_f: Optional[Any] = None
    g_f: Optional[Any] = None
    x_domain_min: Optional[Any] = None
    x_domain_max: Optional[Any] = None
    ref_domain_min: Optional[Any] = None
    ref_domain_max: Optional[Any] = None
    u_prev_min: Optional[Any] = None
    u_prev_max: Optional[Any] = None
    theta_min: Optional[Any] = None
    theta_max: Optional[Any] = None
    A_theta: Optional[Any] = None
    b_theta: Optional[Any] = None


# =========================================================================
# Core Pure-NumPy Condensing Engine
# =========================================================================


def _condense_spec(
    spec: LinearMpcSpec,
) -> Tuple[dict[str, Any], MpcModelMeta, Any, Any]:
    np = _require_numpy()

    # 1. Validate horizon & dynamics
    if isinstance(spec.N, bool) or not isinstance(spec.N, int) or spec.N <= 0:
        raise ValueError(f"Horizon `N` must be a positive integer, got {spec.N!r}")
    N = int(spec.N)

    Ad = _as_2d_matrix(spec.A, "A", allow_scalar_1x1=True)
    if Ad.shape[0] != Ad.shape[1]:
        raise ValueError(f"`A` must be square (n_x, n_x), got shape {Ad.shape}")
    nx = int(Ad.shape[0])

    Bd = _as_2d_matrix(
        spec.B,
        "B",
        expected_rows=nx,
        allow_scalar_1x1=(nx == 1),
        allow_1d_col=True,
    )
    nu = int(Bd.shape[1])

    # 2. Output / reference matrix C_ref & cost weights (Q, P, R, R_du)
    if spec.C_ref is not None:
        C_ref = _as_2d_matrix(
            spec.C_ref,
            "C_ref",
            expected_cols=nx,
            allow_scalar_1x1=(nx == 1),
            allow_1d_row=True,
        )
        n_ref = int(C_ref.shape[0])
    else:
        C_ref = None
        n_ref = nx

    Q = _validate_sym_weight(spec.Q, "Q", n_ref, strictly_pd=False)
    P = (
        _validate_sym_weight(spec.P, "P", n_ref, strictly_pd=False)
        if spec.P is not None
        else Q.copy()
    )
    R = _validate_sym_weight(spec.R, "R", nu, strictly_pd=True)
    R_du = (
        _validate_sym_weight(spec.R_du, "R_du", nu, strictly_pd=False)
        if spec.R_du is not None
        else None
    )

    if not isinstance(spec.track_reference, bool):
        raise TypeError("`track_reference` must be a bool")
    if not isinstance(spec.constrain_terminal_state, bool):
        raise TypeError("`constrain_terminal_state` must be a bool")

    # 3. Validate box constraints
    u_min, u_max = _validate_box_pair(spec.u_min, spec.u_max, "u_min", "u_max", nu, allow_inf=True)
    x_min, x_max = _validate_box_pair(spec.x_min, spec.x_max, "x_min", "x_max", nx, allow_inf=True)
    du_min, du_max = _validate_box_pair(
        spec.du_min, spec.du_max, "du_min", "du_max", nu, allow_inf=True
    )

    has_slew_rate = (du_min is not None) or (du_max is not None) or (R_du is not None)
    track_ref = spec.track_reference

    # 4. Determine parameter vector layout: [x0, (ref), (u_prev)]
    blocks: list[ParamBlock] = []
    cursor = 0
    blk_x0 = ParamBlock("x0", cursor, cursor + nx)
    blocks.append(blk_x0)
    cursor += nx

    blk_ref: Optional[ParamBlock] = None
    if track_ref:
        blk_ref = ParamBlock("ref", cursor, cursor + n_ref)
        blocks.append(blk_ref)
        cursor += n_ref

    blk_uprev: Optional[ParamBlock] = None
    if has_slew_rate:
        blk_uprev = ParamBlock("u_prev", cursor, cursor + nu)
        blocks.append(blk_uprev)
        cursor += nu

    p = cursor
    n_dec = N * nu

    # 5. Build prediction matrices: X = [x_1; ...; x_N] = Phi @ x0 + Gamma @ U
    # Compute A^{k+1} and impulse blocks M[d] = A^d B in O(N) matmuls, then fill block-Toeplitz Gamma.
    A_pows = np.empty((N, nx, nx), dtype=np.float64)
    M_imp = np.empty((N, nx, nu), dtype=np.float64)
    A_pows[0] = Ad
    M_imp[0] = Bd
    for k in range(1, N):
        A_pows[k] = A_pows[k - 1] @ Ad
        M_imp[k] = Ad @ M_imp[k - 1]

    Phi = A_pows.reshape(N * nx, nx)
    G_blk = np.zeros((N, N, nx, nu), dtype=np.float64)
    G_flat = G_blk.reshape(N * N, nx, nu)
    step_n = N + 1
    nn_blk = N * N
    for d in range(N):
        G_flat[d * N : nn_blk - d : step_n] = M_imp[d]
    Gamma = np.ascontiguousarray(G_blk.transpose(0, 2, 1, 3)).reshape(N * nx, n_dec)

    # 6. Build quadratic objective: 0.5 * U^T H U + (c + F theta)^T U
    # State / output tracking term over k = 1..N (k = 0 is constant w.r.t. U)
    if C_ref is not None:
        C_Phi_3d = np.matmul(C_ref, A_pows)
        C_M = np.matmul(C_ref, M_imp)
        CG_blk = np.zeros((N, N, n_ref, nu), dtype=np.float64)
        CG_flat = CG_blk.reshape(N * N, n_ref, nu)
        for d in range(N):
            CG_flat[d * N : nn_blk - d : step_n] = C_M[d]
        C_Gamma = np.ascontiguousarray(CG_blk.transpose(0, 2, 1, 3)).reshape(N * n_ref, n_dec)
    else:
        C_Phi_3d = A_pows
        C_Gamma = Gamma

    # Apply block-diagonal Q_bar = diag(Q, ..., Q, P) without materializing dense (N*n_ref)^2 matrix.
    cg_3d = C_Gamma.reshape(N, n_ref, n_dec)
    qcg_3d = np.empty_like(cg_3d)
    qcp_3d = np.empty_like(C_Phi_3d)
    if N > 1:
        qcg_3d[:-1] = np.matmul(Q, cg_3d[:-1])
        qcp_3d[:-1] = np.matmul(Q, C_Phi_3d[:-1])
    qcg_3d[-1] = P @ cg_3d[-1]
    qcp_3d[-1] = P @ C_Phi_3d[-1]

    Q_C_Gamma = qcg_3d.reshape(N * n_ref, n_dec)
    H = C_Gamma.T @ Q_C_Gamma
    H_4d = H.reshape(N, nu, N, nu)
    diag_n = np.arange(N)
    H_4d[diag_n, :, diag_n, :] += R

    c = np.zeros(n_dec, dtype=np.float64)
    F = np.zeros((n_dec, p), dtype=np.float64)
    F[:, blk_x0.slice] = C_Gamma.T @ qcp_3d.reshape(N * n_ref, nx)

    if blk_ref is not None:
        # Stacked reference selector 1_r = [I; I; ...; I] -> -C_Gamma^T Q_bar 1_r
        F[:, blk_ref.slice] = -np.sum(qcg_3d, axis=0).T

    # Slew-rate penalty R_du (block-tridiagonal D_U^T R_du_bar D_U) & optional difference operator D_U
    if R_du is not None:
        assert blk_uprev is not None
        if N > 1:
            d_prev = np.arange(N - 1)
            H_4d[d_prev, :, d_prev, :] += 2.0 * R_du
            H_4d[N - 1, :, N - 1, :] += R_du
            H_4d[d_prev + 1, :, d_prev, :] -= R_du
            H_4d[d_prev, :, d_prev + 1, :] -= R_du
        else:
            H_4d[0, :, 0, :] += R_du
        F[:nu, blk_uprev.slice] -= R_du

    if du_max is not None or du_min is not None:
        D_U = np.eye(n_dec, dtype=np.float64)
        if N > 1:
            D_U_4d = D_U.reshape(N, nu, N, nu)
            off_n = np.arange(1, N)
            D_U_4d[off_n, :, off_n - 1, :] = -np.eye(nu, dtype=np.float64)
        D_prev = np.zeros((n_dec, nu), dtype=np.float64)
        D_prev[:nu, :] = -np.eye(nu, dtype=np.float64)
    else:
        D_U = None
        D_prev = None

    H = np.ascontiguousarray(0.5 * (H + H.T), dtype=np.float64)

    # 7. Assemble inequalities: A @ U <= b + S @ theta
    A_rows: list[Any] = []
    b_rows: list[Any] = []
    S_rows: list[Any] = []
    G_th_extra: list[Any] = []
    h_th_extra: list[Any] = []

    def _append_ineq(
        A_blk: Any, b_blk: Any, S_blk: Any, *, check_zero_rows: bool = True
    ) -> None:
        if A_blk.shape[0] == 0:
            return
        if not check_zero_rows:
            A_rows.append(A_blk)
            b_rows.append(b_blk)
            S_rows.append(S_blk)
            return
        nz_a = np.any(A_blk != 0.0, axis=1)
        if bool(nz_a.all()):
            A_rows.append(A_blk)
            b_rows.append(b_blk)
            S_rows.append(S_blk)
            return
        if bool(nz_a.any()):
            A_rows.append(A_blk[nz_a])
            b_rows.append(b_blk[nz_a])
            S_rows.append(S_blk[nz_a])
        for row_idx in np.nonzero(~nz_a)[0]:
            s_row = S_blk[row_idx]
            b_val = float(b_blk[row_idx])
            if np.any(s_row != 0.0):
                # 0 <= b_val + s_row @ theta  <=>  (-s_row) @ theta <= b_val
                G_th_extra.append((-s_row).reshape(1, p))
                h_th_extra.append(np.array([b_val], dtype=np.float64))
            elif b_val < 0.0:
                raise ValueError(
                    f"Condensed inequality row has zero decision and parameter coefficients "
                    f"with negative RHS ({b_val} < 0), making the MPC trivially infeasible"
                )
            # Else: 0 <= b_val (b_val >= 0) is trivially satisfied; drop it.

    # 7a. Input box bounds u_min <= u_k <= u_max (filter out ±inf)
    if u_max is not None:
        ub_tile = np.tile(u_max, N)
        cols = np.nonzero(np.isfinite(ub_tile))[0]
        if cols.size > 0:
            A_u = np.zeros((cols.size, n_dec), dtype=np.float64)
            A_u[np.arange(cols.size), cols] = 1.0
            _append_ineq(
                A_u, ub_tile[cols], np.zeros((cols.size, p), dtype=np.float64), check_zero_rows=False
            )
    if u_min is not None:
        lb_tile = np.tile(u_min, N)
        cols = np.nonzero(np.isfinite(lb_tile))[0]
        if cols.size > 0:
            A_u = np.zeros((cols.size, n_dec), dtype=np.float64)
            A_u[np.arange(cols.size), cols] = -1.0
            _append_ineq(
                A_u, -lb_tile[cols], np.zeros((cols.size, p), dtype=np.float64), check_zero_rows=False
            )

    # 7b. Predicted state box bounds x_min <= x_{k+1} <= x_max (filter out ±inf)
    n_state_steps = N if spec.constrain_terminal_state else (N - 1)
    if n_state_steps > 0 and (x_max is not None or x_min is not None):
        n_x_rows = n_state_steps * nx
        Gamma_s = Gamma[:n_x_rows, :]
        Phi_s = Phi[:n_x_rows, :]
        if x_max is not None:
            xm_tile = np.tile(x_max, n_state_steps)
            mask = np.isfinite(xm_tile)
            if bool(mask.all()):
                S_blk = np.zeros((n_x_rows, p), dtype=np.float64)
                S_blk[:, blk_x0.slice] = -Phi_s
                _append_ineq(Gamma_s, xm_tile, S_blk)
            elif bool(mask.any()):
                S_blk = np.zeros((int(mask.sum()), p), dtype=np.float64)
                S_blk[:, blk_x0.slice] = -Phi_s[mask]
                _append_ineq(Gamma_s[mask], xm_tile[mask], S_blk)
        if x_min is not None:
            xm_tile = np.tile(x_min, n_state_steps)
            mask = np.isfinite(xm_tile)
            if bool(mask.all()):
                S_blk = np.zeros((n_x_rows, p), dtype=np.float64)
                S_blk[:, blk_x0.slice] = Phi_s
                _append_ineq(-Gamma_s, -xm_tile, S_blk)
            elif bool(mask.any()):
                S_blk = np.zeros((int(mask.sum()), p), dtype=np.float64)
                S_blk[:, blk_x0.slice] = Phi_s[mask]
                _append_ineq(-Gamma_s[mask], -xm_tile[mask], S_blk)

    # 7c. Slew-rate box bounds du_min <= Delta u_k <= du_max (filter out ±inf)
    if has_slew_rate and (du_max is not None or du_min is not None):
        assert D_U is not None and D_prev is not None and blk_uprev is not None
        if du_max is not None:
            dum_tile = np.tile(du_max, N)
            mask = np.isfinite(dum_tile)
            if bool(mask.all()):
                S_blk = np.zeros((n_dec, p), dtype=np.float64)
                S_blk[:, blk_uprev.slice] = -D_prev
                _append_ineq(D_U, dum_tile, S_blk, check_zero_rows=False)
            elif bool(mask.any()):
                S_blk = np.zeros((int(mask.sum()), p), dtype=np.float64)
                S_blk[:, blk_uprev.slice] = -D_prev[mask]
                _append_ineq(D_U[mask], dum_tile[mask], S_blk, check_zero_rows=False)
        if du_min is not None:
            dum_tile = np.tile(du_min, N)
            mask = np.isfinite(dum_tile)
            if bool(mask.all()):
                S_blk = np.zeros((n_dec, p), dtype=np.float64)
                S_blk[:, blk_uprev.slice] = D_prev
                _append_ineq(-D_U, -dum_tile, S_blk, check_zero_rows=False)
            elif bool(mask.any()):
                S_blk = np.zeros((int(mask.sum()), p), dtype=np.float64)
                S_blk[:, blk_uprev.slice] = D_prev[mask]
                _append_ineq(-D_U[mask], -dum_tile[mask], S_blk, check_zero_rows=False)

    # 7d. General stage polytopic constraints: G_x x_k + G_u u_k <= g_stage
    if spec.G_x is not None or spec.G_u is not None or spec.g_stage is not None:
        if spec.g_stage is None:
            raise ValueError("`g_stage` must be provided whenever `G_x` or `G_u` is set")
        if spec.G_x is None and spec.G_u is None:
            raise ValueError("Provide at least one of `G_x` or `G_u` when `g_stage` is set")
        g_stage_raw = _as_real_f64(spec.g_stage, "g_stage")
        if g_stage_raw.ndim == 0:
            g_stage_raw = g_stage_raw.reshape(1)
        elif g_stage_raw.ndim != 1:
            raise ValueError(f"`g_stage` must be 1D, got shape {g_stage_raw.shape}")
        m_stage = int(g_stage_raw.shape[0])
        if m_stage <= 0:
            raise ValueError("`g_stage` must be non-empty")
        g_stage = _as_1d_vector(g_stage_raw, "g_stage", m_stage, allow_inf=True)
        if np.any(np.isneginf(g_stage)):
            raise ValueError("`g_stage` cannot contain -inf")

        Gx = (
            _as_2d_matrix(
                spec.G_x,
                "G_x",
                expected_rows=m_stage,
                expected_cols=nx,
                allow_scalar_1x1=(m_stage == 1 and nx == 1),
                allow_1d_row=(m_stage == 1),
            )
            if spec.G_x is not None
            else np.zeros((m_stage, nx), dtype=np.float64)
        )
        Gu = (
            _as_2d_matrix(
                spec.G_u,
                "G_u",
                expected_rows=m_stage,
                expected_cols=nu,
                allow_scalar_1x1=(m_stage == 1 and nu == 1),
                allow_1d_row=(m_stage == 1),
            )
            if spec.G_u is not None
            else None
        )

        fin_mask = np.isfinite(g_stage)
        if np.any(fin_mask):
            g_f_st = g_stage[fin_mask]
            m_f_st = int(g_f_st.shape[0])
            Gx_f = Gx[fin_mask]
            if Gu is None:
                # Pure state polytopic constraint applied to predicted states k = 1..N (or N-1)
                if n_state_steps > 0:
                    A_blk = np.matmul(
                        Gx_f, Gamma[: n_state_steps * nx, :].reshape(n_state_steps, nx, n_dec)
                    ).reshape(n_state_steps * m_f_st, n_dec)
                    S_blk = np.zeros((n_state_steps * m_f_st, p), dtype=np.float64)
                    S_blk[:, blk_x0.slice] = -np.matmul(
                        Gx_f, A_pows[:n_state_steps]
                    ).reshape(n_state_steps * m_f_st, nx)
                    _append_ineq(A_blk, np.tile(g_f_st, n_state_steps), S_blk)
            else:
                Gu_f = Gu[fin_mask]
                # k = 0: G_u u_0 <= g_stage - G_x x_0 (zero-G_u rows lifted to G_th by _append_ineq)
                A_k0 = np.zeros((m_f_st, n_dec), dtype=np.float64)
                A_k0[:, :nu] = Gu_f
                S_k0 = np.zeros((m_f_st, p), dtype=np.float64)
                S_k0[:, blk_x0.slice] = -Gx_f
                _append_ineq(A_k0, g_f_st.copy(), S_k0)
                # k = 1..N-1: (G_x Gamma_{k-1} + G_u E_k) U <= g_stage - G_x Phi_{k-1} x_0
                if N > 1:
                    n_rem = N - 1
                    A_rest = np.matmul(
                        Gx_f, Gamma[: n_rem * nx, :].reshape(n_rem, nx, n_dec)
                    )
                    A_rest_4d = A_rest.reshape(n_rem, m_f_st, N, nu)
                    idx_r = np.arange(n_rem)
                    A_rest_4d[idx_r, :, idx_r + 1, :] += Gu_f
                    S_rest = np.zeros((n_rem * m_f_st, p), dtype=np.float64)
                    S_rest[:, blk_x0.slice] = -np.matmul(
                        Gx_f, A_pows[:n_rem]
                    ).reshape(n_rem * m_f_st, nx)
                    _append_ineq(
                        A_rest.reshape(n_rem * m_f_st, n_dec),
                        np.tile(g_f_st, n_rem),
                        S_rest,
                    )

    # 7e. General terminal polytopic constraints: G_f x_N <= g_f
    if spec.G_f is not None or spec.g_f is not None:
        if spec.G_f is None or spec.g_f is None:
            raise ValueError("`G_f` and `g_f` must both be provided together")
        g_f_raw = _as_real_f64(spec.g_f, "g_f")
        if g_f_raw.ndim == 0:
            g_f_raw = g_f_raw.reshape(1)
        elif g_f_raw.ndim != 1:
            raise ValueError(f"`g_f` must be 1D, got shape {g_f_raw.shape}")
        m_f = int(g_f_raw.shape[0])
        if m_f <= 0:
            raise ValueError("`g_f` must be non-empty")
        g_f_vec = _as_1d_vector(g_f_raw, "g_f", m_f, allow_inf=True)
        if np.any(np.isneginf(g_f_vec)):
            raise ValueError("`g_f` cannot contain -inf")
        Gf = _as_2d_matrix(
            spec.G_f,
            "G_f",
            expected_rows=m_f,
            expected_cols=nx,
            allow_scalar_1x1=(m_f == 1 and nx == 1),
            allow_1d_row=(m_f == 1),
        )
        fin_mask = np.isfinite(g_f_vec)
        if np.any(fin_mask):
            Gf_f = Gf[fin_mask]
            gf_f = g_f_vec[fin_mask]
            Phi_N = Phi[(N - 1) * nx : N * nx, :]
            Gamma_N = Gamma[(N - 1) * nx : N * nx, :]
            S_blk = np.zeros((gf_f.shape[0], p), dtype=np.float64)
            S_blk[:, blk_x0.slice] = -(Gf_f @ Phi_N)
            _append_ineq(Gf_f @ Gamma_N, gf_f.copy(), S_blk)

    if len(A_rows) == 1:
        A_ineq = np.ascontiguousarray(A_rows[0], dtype=np.float64)
        b_ineq = np.ascontiguousarray(b_rows[0], dtype=np.float64)
        S_ineq = np.ascontiguousarray(S_rows[0], dtype=np.float64)
    elif A_rows:
        A_ineq = np.concatenate(A_rows, axis=0)
        b_ineq = np.concatenate(b_rows, axis=0)
        S_ineq = np.concatenate(S_rows, axis=0)
    else:
        A_ineq = np.zeros((0, n_dec), dtype=np.float64)
        b_ineq = np.zeros((0,), dtype=np.float64)
        S_ineq = np.zeros((0, p), dtype=np.float64)

    # 8. Assemble finite parameter box [lb_th, ub_th]
    if spec.theta_min is not None or spec.theta_max is not None:
        if spec.theta_min is None or spec.theta_max is None:
            raise ValueError("`theta_min` and `theta_max` must both be provided together")
        lb_th, ub_th = _validate_box_pair(
            spec.theta_min, spec.theta_max, "theta_min", "theta_max", p, allow_inf=False
        )
        assert lb_th is not None and ub_th is not None
    else:
        lb_parts: list[Any] = []
        ub_parts: list[Any] = []

        # x0 domain: explicit x_domain_* overrides finite x_min/x_max
        x0_lo_src = spec.x_domain_min if spec.x_domain_min is not None else spec.x_min
        x0_hi_src = spec.x_domain_max if spec.x_domain_max is not None else spec.x_max
        if x0_lo_src is None or x0_hi_src is None:
            raise ValueError(
                "Finite parameter box bounds for `x0` are required: pass "
                "`x_domain_min`/`x_domain_max` (or finite `x_min`/`x_max`, or `theta_min`/`theta_max`)."
            )
        try:
            x0_lo, x0_hi = _validate_box_pair(
                x0_lo_src, x0_hi_src, "x_domain_min", "x_domain_max", nx, allow_inf=False
            )
        except ValueError as exc:
            if spec.x_domain_min is None or spec.x_domain_max is None:
                raise ValueError(
                    f"State bounds contain ±inf so they cannot serve as the finite `x0` parameter box; "
                    f"pass explicit finite `x_domain_min` and `x_domain_max` ({exc})"
                ) from exc
            raise
        assert x0_lo is not None and x0_hi is not None
        lb_parts.append(x0_lo)
        ub_parts.append(x0_hi)

        # ref domain (when track_reference=True)
        if blk_ref is not None:
            if spec.ref_domain_min is not None or spec.ref_domain_max is not None:
                if spec.ref_domain_min is None or spec.ref_domain_max is None:
                    raise ValueError(
                        "`ref_domain_min` and `ref_domain_max` must both be provided together"
                    )
                r_lo, r_hi = _validate_box_pair(
                    spec.ref_domain_min,
                    spec.ref_domain_max,
                    "ref_domain_min",
                    "ref_domain_max",
                    n_ref,
                    allow_inf=False,
                )
            elif C_ref is None:
                # Sensible default for state tracking: track within x0 domain
                r_lo, r_hi = x0_lo, x0_hi
            else:
                raise ValueError(
                    "Output reference tracking (`C_ref` + `track_reference=True`) requires "
                    "`ref_domain_min` and `ref_domain_max` (or full `theta_min`/`theta_max`)."
                )
            assert r_lo is not None and r_hi is not None
            lb_parts.append(r_lo)
            ub_parts.append(r_hi)

        # u_prev domain (when slew-rate terms are active)
        if blk_uprev is not None:
            up_lo_src = spec.u_prev_min if spec.u_prev_min is not None else spec.u_min
            up_hi_src = spec.u_prev_max if spec.u_prev_max is not None else spec.u_max
            if up_lo_src is None or up_hi_src is None:
                raise ValueError(
                    "Slew-rate MPC (`du_min`/`du_max`/`R_du`) requires finite bounds for `u_prev`: "
                    "pass `u_prev_min`/`u_prev_max` (or finite `u_min`/`u_max`, or `theta_min`/`theta_max`)."
                )
            try:
                up_lo, up_hi = _validate_box_pair(
                    up_lo_src, up_hi_src, "u_prev_min", "u_prev_max", nu, allow_inf=False
                )
            except ValueError as exc:
                if spec.u_prev_min is None or spec.u_prev_max is None:
                    raise ValueError(
                        f"Input bounds contain ±inf so they cannot serve as the finite `u_prev` domain; "
                        f"pass explicit finite `u_prev_min` and `u_prev_max` ({exc})"
                    ) from exc
                raise
            assert up_lo is not None and up_hi is not None
            lb_parts.append(up_lo)
            ub_parts.append(up_hi)

        lb_th = np.ascontiguousarray(np.concatenate(lb_parts), dtype=np.float64)
        ub_th = np.ascontiguousarray(np.concatenate(ub_parts), dtype=np.float64)

    # 9. Optional polyhedral parameter domain A_theta @ theta <= b_theta
    if spec.A_theta is not None or spec.b_theta is not None:
        if spec.A_theta is None or spec.b_theta is None:
            raise ValueError("`A_theta` and `b_theta` must both be provided together")
        b_th_raw = _as_real_f64(spec.b_theta, "b_theta")
        if b_th_raw.ndim == 0:
            b_th_raw = b_th_raw.reshape(1)
        elif b_th_raw.ndim != 1:
            raise ValueError(f"`b_theta` must be 1D, got shape {b_th_raw.shape}")
        m_th_u = int(b_th_raw.shape[0])
        if m_th_u <= 0:
            raise ValueError("`b_theta` must be non-empty")
        b_th_vec = _as_1d_vector(b_th_raw, "b_theta", m_th_u, allow_inf=True)
        if np.any(np.isneginf(b_th_vec)):
            raise ValueError("`b_theta` cannot contain -inf")
        A_th_mat = _as_2d_matrix(
            spec.A_theta,
            "A_theta",
            expected_rows=m_th_u,
            expected_cols=p,
            allow_scalar_1x1=(m_th_u == 1 and p == 1),
            allow_1d_row=(m_th_u == 1),
        )
        fin_mask = np.isfinite(b_th_vec)
        if np.any(fin_mask):
            G_th_extra.append(A_th_mat[fin_mask])
            h_th_extra.append(b_th_vec[fin_mask])

    if G_th_extra:
        G_th: Optional[Any] = np.ascontiguousarray(np.vstack(G_th_extra), dtype=np.float64)
        h_th: Optional[Any] = np.ascontiguousarray(np.concatenate(h_th_extra), dtype=np.float64)
        n_theta_ineq = int(G_th.shape[0])
    else:
        G_th = None
        h_th = None
        n_theta_ineq = 0

    # 10. Output map extracting first-step control u_0* = [I_nu, 0, ...] @ U*
    u_map_C = np.zeros((nu, n_dec), dtype=np.float64)
    u_map_C[:, :nu] = np.eye(nu, dtype=np.float64)

    mats: dict[str, Any] = {
        "H": H,
        "c": c,
        "F": F,
        "A": A_ineq if A_ineq.shape[0] > 0 else None,
        "b": b_ineq if b_ineq.shape[0] > 0 else None,
        "S": S_ineq if S_ineq.shape[0] > 0 else None,
        "lb_th": lb_th,
        "ub_th": ub_th,
        "G_th": G_th,
        "h_th": h_th,
        "u_map_C": u_map_C,
    }
    meta = MpcModelMeta(
        n_states=nx,
        n_inputs=nu,
        horizon=N,
        n_decisions=n_dec,
        n_params=p,
        n_ineq=int(A_ineq.shape[0]),
        n_theta_ineq=n_theta_ineq,
        track_reference=track_ref,
        n_ref=n_ref,
        has_slew_rate=has_slew_rate,
        param_layout=tuple(blocks),
    )
    return mats, meta, Phi, Gamma


# =========================================================================
# High-Level Wrapper & Entrypoints
# =========================================================================


class LinearMpc:
    """Ergonomic discrete-time linear MPC builder backed by pure-NumPy condensing."""

    def __init__(self, spec: LinearMpcSpec) -> None:
        self._spec = spec
        self._mats, self._meta, self._phi, self._gamma = _condense_spec(spec)
        np = _require_numpy()
        nu = self._meta.n_inputs
        u_min, u_max = _validate_box_pair(
            spec.u_min, spec.u_max, "u_min", "u_max", nu, allow_inf=True
        )
        if u_min is None and u_max is None:
            self._u0_clip_bounds: Optional[
                Tuple["NDArray[np.float64]", "NDArray[np.float64]"]
            ] = None
        else:
            lo = (
                np.array(u_min, dtype=np.float64, copy=True)
                if u_min is not None
                else np.full((nu,), -np.inf, dtype=np.float64)
            )
            hi = (
                np.array(u_max, dtype=np.float64, copy=True)
                if u_max is not None
                else np.full((nu,), np.inf, dtype=np.float64)
            )
            if bool(np.any(np.isfinite(lo))) or bool(np.any(np.isfinite(hi))):
                self._u0_clip_bounds = (lo, hi)
            else:
                self._u0_clip_bounds = None

    @classmethod
    def from_state_space(
        cls,
        A: ArrayLike,
        B: ArrayLike,
        Q: ArrayLike,
        R: ArrayLike,
        N: int,
        *,
        P: Optional[ArrayLike] = None,
        u_min: Optional[ArrayLike] = None,
        u_max: Optional[ArrayLike] = None,
        x_min: Optional[ArrayLike] = None,
        x_max: Optional[ArrayLike] = None,
        constrain_terminal_state: bool = True,
        du_min: Optional[ArrayLike] = None,
        du_max: Optional[ArrayLike] = None,
        R_du: Optional[ArrayLike] = None,
        track_reference: bool = False,
        C_ref: Optional[ArrayLike] = None,
        G_x: Optional[ArrayLike] = None,
        G_u: Optional[ArrayLike] = None,
        g_stage: Optional[ArrayLike] = None,
        G_f: Optional[ArrayLike] = None,
        g_f: Optional[ArrayLike] = None,
        x_domain_min: Optional[ArrayLike] = None,
        x_domain_max: Optional[ArrayLike] = None,
        ref_domain_min: Optional[ArrayLike] = None,
        ref_domain_max: Optional[ArrayLike] = None,
        u_prev_min: Optional[ArrayLike] = None,
        u_prev_max: Optional[ArrayLike] = None,
        theta_min: Optional[ArrayLike] = None,
        theta_max: Optional[ArrayLike] = None,
        A_theta: Optional[ArrayLike] = None,
        b_theta: Optional[ArrayLike] = None,
    ) -> "LinearMpc":
        """Build a :class:`LinearMpc` directly from discrete state-space matrices ``(A, B, Q, R, N)``."""
        return cls(
            LinearMpcSpec(
                A=A,
                B=B,
                Q=Q,
                R=R,
                N=N,
                P=P,
                u_min=u_min,
                u_max=u_max,
                x_min=x_min,
                x_max=x_max,
                constrain_terminal_state=constrain_terminal_state,
                du_min=du_min,
                du_max=du_max,
                R_du=R_du,
                track_reference=track_reference,
                C_ref=C_ref,
                G_x=G_x,
                G_u=G_u,
                g_stage=g_stage,
                G_f=G_f,
                g_f=g_f,
                x_domain_min=x_domain_min,
                x_domain_max=x_domain_max,
                ref_domain_min=ref_domain_min,
                ref_domain_max=ref_domain_max,
                u_prev_min=u_prev_min,
                u_prev_max=u_prev_max,
                theta_min=theta_min,
                theta_max=theta_max,
                A_theta=A_theta,
                b_theta=b_theta,
            )
        )

    @property
    def spec(self) -> LinearMpcSpec:
        return self._spec

    @property
    def meta(self) -> MpcModelMeta:
        return self._meta

    @property
    def n_states(self) -> int:
        return self._meta.n_states

    @property
    def n_inputs(self) -> int:
        return self._meta.n_inputs

    @property
    def horizon(self) -> int:
        return self._meta.horizon

    @property
    def n_decisions(self) -> int:
        return self._meta.n_decisions

    @property
    def n_params(self) -> int:
        return self._meta.n_params

    @property
    def param_layout(self) -> Tuple[ParamBlock, ...]:
        return self._meta.param_layout

    @property
    def param_names(self) -> Tuple[str, ...]:
        return self._meta.param_names

    @property
    def bounds(self) -> Tuple["NDArray[np.float64]", "NDArray[np.float64]"]:
        """Return copies of ``(lb_th, ub_th)`` parameter box bounds."""
        return self._mats["lb_th"].copy(), self._mats["ub_th"].copy()

    def prediction_matrices(self) -> Tuple["NDArray[np.float64]", "NDArray[np.float64]"]:
        """Return copies of ``(Phi, Gamma)`` such that ``[x_1; ...; x_N] = Phi @ x_0 + Gamma @ U``."""
        return self._phi.copy(), self._gamma.copy()

    def condense(self) -> dict[str, Any]:
        """Return a fresh dict of condensed dense arrays compatible with ``Problem.from_dense(**mats)``."""
        return {
            k: (v.copy() if v is not None else None)
            for k, v in self._mats.items()
        }

    def to_problem(self) -> "Problem":
        """Construct an owned :class:`empqp.Problem` ready for offline solving or online evaluation."""
        from ._ffi import Problem

        return Problem.from_dense(**self._mats)

    def solve(self, **solve_kwargs: Any) -> Tuple[Optional["Solution"], "SolveStats"]:
        """Condense, build a temporary :class:`Problem`, and run ``prob.solve(**solve_kwargs)``."""
        with self.to_problem() as prob:
            return prob.solve(**solve_kwargs)

    def pack_theta(
        self,
        x0: ArrayLike,
        *,
        ref: Optional[ArrayLike] = None,
        u_prev: Optional[ArrayLike] = None,
    ) -> "NDArray[np.float64]":
        """Pack ``(x0, ref, u_prev)`` into ``theta`` matching ``self.param_layout``."""
        return self._meta.pack_theta(x0, ref=ref, u_prev=u_prev)

    def extract_u0(self, z: ArrayLike) -> "NDArray[np.float64]":
        """Extract first-step control action ``u_0*`` from optimal decision vector(s) ``z``."""
        return self._meta.extract_u0(z)

    def extract_u_sequence(self, z: ArrayLike) -> "NDArray[np.float64]":
        """Reshape optimal decision vector(s) ``z`` into ``(N, n_inputs)`` or ``(B, N, n_inputs)``."""
        return self._meta.extract_u_sequence(z)

    def u0_clip_bounds(
        self,
    ) -> Optional[Tuple["NDArray[np.float64]", "NDArray[np.float64]"]]:
        """Return ``(u0_min, u0_max)`` float64 arrays for first-step control clipping, or ``None``.

        Unbounded sides are represented by ``-inf`` / ``+inf`` so the returned pair can be passed
        directly to ``sol.generate_c99(u_indices=list(range(mpc.n_inputs)), output_clip_min=..., output_clip_max=...)``.
        Returns ``None`` when neither ``u_min`` nor ``u_max`` imposes any finite bound.
        """
        if self._u0_clip_bounds is None:
            return None
        lo, hi = self._u0_clip_bounds
        return lo.copy(), hi.copy()

    def generate_c99(
        self,
        sol: "Solution",
        *,
        auto_clip_u: bool = False,
        **kwargs: Any,
    ) -> "GeneratedC99":
        """Compile explicit MPC solution ``sol`` to freestanding ISO C99 projecting ``u_0*``.

        Defaults ``u_indices`` to ``list(range(self.n_inputs))`` (first-step control ``u_0*``)
        unless explicitly provided in ``kwargs``. When ``auto_clip_u=True`` and this MPC has
        finite input bounds, automatically populates ``output_clip_min`` / ``output_clip_max``
        (without overriding any explicit clip bounds already passed in ``kwargs``).
        """
        from ._ffi import Solution

        if not isinstance(sol, Solution):
            raise TypeError(
                f"`sol` must be an empqp.Solution instance, got {type(sol).__name__}"
            )
        sol_n, _, sol_p, _, _ = sol.dims
        if (sol_n, sol_p) != (self._meta.n_decisions, self._meta.n_params):
            raise ValueError(
                f"Solution dimensions (n={sol_n}, p={sol_p}) do not match this LinearMpc "
                f"(n_decisions={self._meta.n_decisions}, n_params={self._meta.n_params})"
            )
        if not isinstance(auto_clip_u, bool):
            raise TypeError(f"`auto_clip_u` must be a bool, got {type(auto_clip_u).__name__}")
        opts = dict(kwargs)
        if "u_indices" not in opts:
            opts["u_indices"] = list(range(self._meta.n_inputs))
        u_idx = opts["u_indices"]
        if u_idx is not None:
            eff_idx: list[int] = []
            for raw_i in u_idx:
                if isinstance(raw_i, bool):
                    raise ValueError(
                        f"`u_indices` entries must be integers in [0, {self._meta.n_decisions}), "
                        f"got {raw_i!r}"
                    )
                try:
                    iv = operator.index(raw_i)
                except TypeError as exc:
                    raise ValueError(
                        f"`u_indices` entries must be integers in [0, {self._meta.n_decisions}), "
                        f"got {raw_i!r}"
                    ) from exc
                if iv < 0 or iv >= self._meta.n_decisions:
                    raise ValueError(
                        f"`u_indices` entry {iv} out of range [0, {self._meta.n_decisions})"
                    )
                eff_idx.append(iv)
            if not eff_idx:
                raise ValueError("`u_indices` must be non-empty or None")
            opts["u_indices"] = eff_idx
        else:
            eff_idx = list(range(self._meta.n_decisions))

        if auto_clip_u:
            bounds = self.u0_clip_bounds()
            if bounds is not None:
                np = _require_numpy()
                lo_u, hi_u = bounds
                nu = self._meta.n_inputs
                if opts.get("output_clip_min") is None:
                    opts["output_clip_min"] = np.array(
                        [lo_u[i % nu] for i in eff_idx], dtype=np.float64
                    )
                if opts.get("output_clip_max") is None:
                    opts["output_clip_max"] = np.array(
                        [hi_u[i % nu] for i in eff_idx], dtype=np.float64
                    )
        return sol.generate_c99(**opts)


def dare(
    A: ArrayLike,
    B: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    *,
    max_iter: int = 500,
    tol: float = 1e-12,
) -> "NDArray[np.float64]":
    """Solve the discrete algebraic Riccati equation (DARE) in pure NumPy.

    Computes the unique symmetric positive semidefinite stabilizing solution ``P`` to::

        P = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A

    suitable as an infinite-horizon LQR terminal weight ``P`` for :class:`LinearMpc`.
    """
    np = _require_numpy()
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError(f"`max_iter` must be a positive integer, got {max_iter!r}")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not (math.isfinite(tol) and tol > 0.0)
    ):
        raise ValueError(f"`tol` must be a positive finite float, got {tol!r}")
    tol_f = float(tol)

    Ad = _as_2d_matrix(A, "A", allow_scalar_1x1=True)
    if Ad.shape[0] != Ad.shape[1]:
        raise ValueError(f"`A` must be square (n_x, n_x), got shape {Ad.shape}")
    nx = int(Ad.shape[0])
    Bd = _as_2d_matrix(
        B, "B", expected_rows=nx, allow_scalar_1x1=(nx == 1), allow_1d_col=True
    )
    nu = int(Bd.shape[1])
    Qm = _validate_sym_weight(Q, "Q", nx, strictly_pd=False)
    Rm = _validate_sym_weight(R, "R", nu, strictly_pd=True)

    P = Qm.copy()
    rel_diff = float("inf")
    for _ in range(max_iter):
        bt_p = Bd.T @ P
        s_mat = Rm + bt_p @ Bd
        k_gain = np.linalg.solve(s_mat, bt_p @ Ad)
        a_cl = Ad - Bd @ k_gain
        p_next = Qm + k_gain.T @ Rm @ k_gain + a_cl.T @ P @ a_cl
        p_next = 0.5 * (p_next + p_next.T)
        if not np.all(np.isfinite(p_next)):
            raise RuntimeError(
                "DARE iteration diverged with non-finite entries; check (A, B) stabilizability"
            )
        scale = max(1.0, float(np.linalg.norm(p_next, ord="fro")))
        rel_diff = float(np.linalg.norm(p_next - P, ord="fro")) / scale
        P = p_next
        if rel_diff <= tol_f:
            return np.ascontiguousarray(P, dtype=np.float64)

    raise RuntimeError(
        f"DARE did not converge within {max_iter} iterations (relative change = {rel_diff:.3e})"
    )


def condense_matrices(
    A: ArrayLike,
    B: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    N: int,
    **kwargs: Any,
) -> Tuple[dict[str, Any], MpcModelMeta]:
    """Pure-NumPy MPC condensing without loading ``libempqp_ffi``.

    Returns ``(mats, meta)`` where ``mats`` can be inspected directly or unpacked into
    :meth:`empqp.Problem.from_dense` via ``Problem.from_dense(**mats)``.
    """
    mats, meta, _, _ = _condense_spec(LinearMpcSpec(A=A, B=B, Q=Q, R=R, N=N, **kwargs))
    return mats, meta


def from_linear_mpc(
    A: ArrayLike,
    B: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    N: int,
    **kwargs: Any,
) -> LinearMpc:
    """Build a :class:`LinearMpc` from discrete state-space parameters ``(A, B, Q, R, N, ...)``."""
    return LinearMpc.from_state_space(A, B, Q, R, N, **kwargs)


def build_linear_mpc(
    A: ArrayLike,
    B: ArrayLike,
    Q: ArrayLike,
    R: ArrayLike,
    N: int,
    **kwargs: Any,
) -> Tuple["Problem", MpcModelMeta]:
    """Build and return ``(Problem, MpcModelMeta)`` directly from discrete state-space MPC inputs."""
    mpc = LinearMpc.from_state_space(A, B, Q, R, N, **kwargs)
    return mpc.to_problem(), mpc.meta


__all__ = [
    "LinearMpc",
    "LinearMpcSpec",
    "MpcModelMeta",
    "ParamBlock",
    "build_linear_mpc",
    "condense_matrices",
    "dare",
    "from_linear_mpc",
]
