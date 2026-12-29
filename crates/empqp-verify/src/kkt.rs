//! Independent original-coordinate pointwise and ball-wide (`<= 1e-9`) affine KKT verifier.
//!
//! # Architectural Boundary
//! Audits primal feasibility, dual feasibility, stationarity, and complementarity of each emitted
//! region directly in the unnormalized original coordinates of `&MpqpRaw` (without whitening or
//! equality elimination). Enforces the `ball_kkt_tol` (`1e-9`) contract across the entire Euclidean
//! ball `B_2(theta_c_norm, r_pos)` with zero boundary inset.
//!
//! # Key Types
//! - [`RegionKktAudit`]: Per-region KKT audit verdict (`passed`, `point_kkt`, `ball_primal_err`,
//!   `ball_dual_err`, `ball_stat_err`, `ball_comp_err`, `max_err`, and `fail_reason`).
//! - `EquilibratedAtSolver`: Column-equilibrated Householder QR / SVD solver with 106-bit EFT-IR
//!   reconstructing dual multipliers `(lambda_c, F_lam)` directly from `(H, f, F_th, A)` and `(F_z, g_z)`.
//!
//! # Core Functions & Data Flow
//! - [`compute_kkt_scales`]: Evaluates problem-scaled primal (`s_p`) and dual (`s_d`) normalization factors at `theta`.
//! - [`verify_region_kkt_and_ball`]: Reconstructs point/affine dual multipliers (`resolve_duals_and_affine_law`,
//!   falling back to `solve_nonneg_dual_lp` under dual degeneracy), checks [`verify_kkt_orig`] at `theta_c`,
//!   and bounds worst-case primal, dual, stationarity, and complementarity residuals over `B_2(theta_c_norm, r_pos)`.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{two_prod, two_sum};
use empqp_core::linalg::{
    cholesky_lower, cholesky_solve_in_place, jacobi_svd, pivoted_qr, qr_rank_and_rcond,
    qr_solve_ls, svd_solve_min_norm, verify_kkt_orig, verify_kkt_orig_ws, JacobiSvd, KktResiduals,
    PivotedQr, RowEquilibratedKktSolver,
};
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::lp_f32::ChebLpScratch;
use empqp_core::types::{ExplicitSolution, MpqpRaw};

use crate::geometry::l2_norm_safe;
use crate::structural::{eft_affine_eval, eft_affine_sub, eval_law_eft};

/// Precomputed immutable sparse problem representation shared read-only across all regions/threads.
/// Skipping exact `0.0` entries preserves 106-bit EFT sums bit-for-bit on finite inputs.
pub(crate) struct VerifyRawPrecomp {
    pub is_eq: Vec<bool>,
    pub h_inf: f64,
    pub h_is_zero: bool,
    pub fth_s_inf: f64,
    pub h_ptr: Vec<usize>,
    pub h_col: Vec<usize>,
    pub h_val: Vec<f64>,
    pub a_ptr: Vec<usize>,
    pub a_col: Vec<usize>,
    pub a_val: Vec<f64>,
    pub bth_ptr: Vec<usize>,
    pub bth_col: Vec<usize>,
    pub bth_val: Vec<f64>,
    pub fth_ptr: Vec<usize>,
    pub fth_col: Vec<usize>,
    pub fth_val: Vec<f64>,
    pub a_inv_norm: Vec<f64>,
    /// Precomputed symmetric `m x m` normalized Gram matrix `(A_i / ||A_i||) · (A_j / ||A_j||)` (`m <= 512`).
    pub gram_unit: Vec<f64>,
    pub gram_m: usize,
}

impl VerifyRawPrecomp {
    pub(crate) fn from_raw(raw: &MpqpRaw, s_raw: &[f64]) -> Self {
        let (n, m, p) = (raw.n, raw.m, raw.p);
        let is_eq = is_eq_flags(raw);

        let mut h_ptr = Vec::with_capacity(n + 1);
        let mut h_col = Vec::new();
        let mut h_val = Vec::new();
        let mut h_inf = 0.0f64;
        h_ptr.push(0);
        for i in 0..n {
            let mut row_s = 0.0f64;
            for j in 0..n {
                let v = raw.h_sym(i, j);
                row_s += v.abs();
                if v != 0.0 {
                    h_col.push(j);
                    h_val.push(v);
                }
            }
            h_inf = h_inf.max(row_s);
            h_ptr.push(h_col.len());
        }
        let h_is_zero = h_col.is_empty();

        let mut a_ptr = Vec::with_capacity(m + 1);
        let mut a_col = Vec::new();
        let mut a_val = Vec::new();
        let mut a_inv_norm = vec![0.0f64; m];
        a_ptr.push(0);
        for i in 0..m {
            let row = &raw.a[i * n..(i + 1) * n];
            let nrm = l2_norm_safe(row);
            if nrm > 0.0 && nrm.is_finite() {
                let inv = 1.0 / nrm;
                if inv > 0.0 && inv.is_finite() {
                    a_inv_norm[i] = inv;
                }
            }
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    a_col.push(j);
                    a_val.push(v);
                }
            }
            a_ptr.push(a_col.len());
        }

        let mut bth_ptr = Vec::with_capacity(m + 1);
        let mut bth_col = Vec::new();
        let mut bth_val = Vec::new();
        bth_ptr.push(0);
        for i in 0..m {
            let row = &raw.b_th[i * p..(i + 1) * p];
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    bth_col.push(j);
                    bth_val.push(v);
                }
            }
            bth_ptr.push(bth_col.len());
        }

        let mut fth_ptr = Vec::with_capacity(n + 1);
        let mut fth_col = Vec::new();
        let mut fth_val = Vec::new();
        let mut fth_s_inf = 0.0f64;
        fth_ptr.push(0);
        for i in 0..n {
            let row = &raw.f_th[i * p..(i + 1) * p];
            let mut row_s = 0.0f64;
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    fth_col.push(j);
                    fth_val.push(v);
                    if j < s_raw.len() {
                        row_s += (v * s_raw[j]).abs();
                    }
                }
            }
            fth_s_inf = fth_s_inf.max(row_s);
            fth_ptr.push(fth_col.len());
        }

        let (gram_unit, gram_m) = if m <= 512 && n > 0 {
            let mut g = vec![0.0f64; m * m];
            for i in 0..m {
                let inv_i = a_inv_norm[i];
                if inv_i == 0.0 {
                    continue;
                }
                let (si, ei) = (a_ptr[i], a_ptr[i + 1]);
                g[i * m + i] = 1.0;
                for j in (i + 1)..m {
                    let inv_j = a_inv_norm[j];
                    if inv_j == 0.0 {
                        continue;
                    }
                    let (mut pi, mut pj) = (si, a_ptr[j]);
                    let ej = a_ptr[j + 1];
                    let mut dot = 0.0f64;
                    while pi < ei && pj < ej {
                        let (ci, cj) = (a_col[pi], a_col[pj]);
                        if ci == cj {
                            dot = fmadd(a_val[pi] * inv_i, a_val[pj] * inv_j, dot);
                            pi += 1;
                            pj += 1;
                        } else if ci < cj {
                            pi += 1;
                        } else {
                            pj += 1;
                        }
                    }
                    g[i * m + j] = dot;
                    g[j * m + i] = dot;
                }
            }
            (g, m)
        } else {
            (Vec::new(), 0)
        };

        Self {
            is_eq,
            h_inf,
            h_is_zero,
            fth_s_inf,
            h_ptr,
            h_col,
            h_val,
            a_ptr,
            a_col,
            a_val,
            bth_ptr,
            bth_col,
            bth_val,
            fth_ptr,
            fth_col,
            fth_val,
            a_inv_norm,
            gram_unit,
            gram_m,
        }
    }
}

/// Per-thread reusable zero-allocation scratch workspace across Stage 2 (Cheb), Stage 3 (KKT),
/// and Stage 2c (H-rep/interior audit).
pub(crate) struct Stage23Scratch {
    // Stage 2: NormalizedRegion::build + Cheb LP
    pub combined_a: Vec<f64>,
    pub combined_b: Vec<f64>,
    pub a_proj: Vec<f64>,
    pub b_proj: Vec<f64>,
    pub cheb_scratch: ChebLpScratch,
    // Stage 3: KKT & affine dual reconstruction
    pub theta_c_norm: Vec<f64>,
    pub z_c: Vec<f64>,
    pub d_center: Vec<f64>,
    pub u_mat: Vec<f64>,
    pub u_norms: Vec<f64>,
    pub neg_g_c: Vec<f64>,
    pub m_norm: Vec<f64>,
    pub declared_active: Vec<usize>,
    pub tight_ball_rows: Vec<usize>,
    pub gram_sub: Vec<f64>,
    pub chol_l: Vec<f64>,
    pub rhs_k: Vec<f64>,
    pub lam_c_fast: Vec<f64>,
    pub f_norm_fast: Vec<f64>,
    pub col_a: Vec<f64>,
    pub col_f: Vec<f64>,
    pub slope_err_row: Vec<f64>,
    pub lam_eval_c: Vec<f64>,
    pub kkt_ws: Vec<f64>,
    // Stage 2c: H-rep / interior audit
    pub dir: Vec<f64>,
    pub hit: Vec<f64>,
    pub hit_orig: Vec<f64>,
    pub z_hit: Vec<f64>,
    pub anchor_slacks: Vec<f64>,
    pub dom_anchor_slacks: Vec<f64>,
}

impl Stage23Scratch {
    pub(crate) fn new(n: usize, m: usize, p: usize, n_ath: usize) -> Self {
        Self {
            combined_a: Vec::with_capacity((m + n_ath) * p),
            combined_b: Vec::with_capacity(m + n_ath),
            a_proj: Vec::with_capacity((m + n_ath) * p),
            b_proj: Vec::with_capacity(m + n_ath),
            cheb_scratch: ChebLpScratch::new(),
            theta_c_norm: vec![0.0; p],
            z_c: vec![0.0; n],
            d_center: vec![0.0; m],
            u_mat: vec![0.0; m * p],
            u_norms: vec![0.0; m],
            neg_g_c: vec![0.0; n],
            m_norm: vec![0.0; n * p],
            declared_active: Vec::with_capacity(n + 8),
            tight_ball_rows: Vec::with_capacity(n + 8),
            gram_sub: Vec::with_capacity(n * n),
            chol_l: Vec::with_capacity(n * n),
            rhs_k: Vec::with_capacity(n),
            lam_c_fast: Vec::with_capacity(n),
            f_norm_fast: Vec::with_capacity(n * p),
            col_a: Vec::with_capacity(n + 8),
            col_f: Vec::with_capacity(n + 8),
            slope_err_row: vec![0.0; p],
            lam_eval_c: Vec::with_capacity(n + 8),
            kkt_ws: vec![0.0; m + 2 * n],
            dir: vec![0.0; p],
            hit: vec![0.0; p],
            hit_orig: vec![0.0; p],
            z_hit: vec![0.0; n],
            anchor_slacks: Vec::with_capacity(m + 8),
            dom_anchor_slacks: vec![0.0; n_ath],
        }
    }
}

impl RegionKktAudit {
    pub(crate) fn empty_with_cap(n: usize, m: usize, p: usize) -> Self {
        Self {
            passed: false,
            point_kkt: KktResiduals {
                primal: 0.0,
                dual: 0.0,
                comp: 0.0,
                stationarity: 0.0,
                s_p: 1.0,
                s_d: 1.0,
                max_scaled: 0.0,
            },
            ball_primal_err: 0.0,
            ball_dual_err: 0.0,
            ball_stat_err: 0.0,
            ball_comp_err: 0.0,
            max_err: 0.0,
            lambda_center: vec![0.0; m],
            dual_rows: Vec::with_capacity(n + 8),
            dual_f_norm: Vec::with_capacity(n * p),
            dual_g_norm: Vec::with_capacity(n + 8),
            fail_reason: None,
        }
    }
}

#[inline]
fn sparse_eft_dot(cols: &[usize], vals: &[f64], x: &[f64]) -> (f64, f64) {
    let (mut p_sum, mut s_err) = (0.0f64, 0.0f64);
    for idx in 0..cols.len() {
        let (hi, lo) = two_prod(vals[idx], x[cols[idx]]);
        let (pn, q) = two_sum(p_sum, hi);
        p_sum = pn;
        s_err += q + lo;
    }
    (p_sum, s_err)
}

/// Fast certified error-bounded scaled sparse dot `(init + sum_k vals[k] * mat[cols[k] * stride + col_j]) * s_j`:
/// gates on the SCALED Higham error bound `err_ub * |s_j| <= 1e-13 * (1 + |scaled_sum|)` so large
/// box half-widths (`s_j = 1e20`) cannot amplify sub-ULP `fmadd` cancellation into macro errors.
#[inline]
fn sparse_affine_strided_cert(
    init: f64,
    cols: &[usize],
    vals: &[f64],
    mat: &[f64],
    stride: usize,
    col_j: usize,
    s_j: f64,
) -> f64 {
    let mut sum = init;
    let mut abs_sum = init.abs();
    for idx in 0..cols.len() {
        let a = vals[idx];
        let b = mat[cols[idx] * stride + col_j];
        sum = fmadd(a, b, sum);
        abs_sum = fmadd(a.abs(), b.abs(), abs_sum);
    }
    let scaled_sum = sum * s_j;
    let scaled_err = ((cols.len() + 2) as f64) * 2.5e-16 * abs_sum * s_j.abs();
    if scaled_sum.is_finite()
        && scaled_err.is_finite()
        && scaled_err <= 1e-13 * (1.0 + scaled_sum.abs())
    {
        return scaled_sum;
    }
    let (mut p_sum, mut s_err) = (init, 0.0f64);
    for idx in 0..cols.len() {
        let (hi, lo) = two_prod(vals[idx], mat[cols[idx] * stride + col_j]);
        let (pn, q) = two_sum(p_sum, hi);
        p_sum = pn;
        s_err += q + lo;
    }
    (p_sum + s_err) * s_j
}

/// Exact 106-bit EFT sparse primal residual `(rhs, a_row · z - rhs)`.
#[inline]
fn sparse_primal_resid_eft(
    b_i: f64,
    a_cols: &[usize],
    a_vals: &[f64],
    z: &[f64],
    bth_cols: &[usize],
    bth_vals: &[f64],
    theta: &[f64],
) -> (f64, f64) {
    let (az_hi, az_lo) = sparse_eft_dot(a_cols, a_vals, z);
    let (bt_hi, bt_lo) = sparse_eft_dot(bth_cols, bth_vals, theta);
    let (rhs_s, rhs_e) = two_sum(b_i, bt_hi);
    let (s1, e1) = two_sum(-b_i, -bt_hi);
    let (s2, e2) = two_sum(s1, az_hi);
    (rhs_s + (rhs_e + bt_lo), s2 + (e1 + e2 - bt_lo + az_lo))
}

/// Fast certified error-bounded sparse residual `a_row · z - (b_i + bth_row · theta)`:
/// returns `(rhs_val, residual)`, escalating to 106-bit EFT whenever cancellation exceeds `1e-13 * (1 + |rhs|)`.
#[inline]
fn sparse_primal_resid_cert(
    b_i: f64,
    a_cols: &[usize],
    a_vals: &[f64],
    z: &[f64],
    bth_cols: &[usize],
    bth_vals: &[f64],
    theta: &[f64],
) -> (f64, f64) {
    let mut rhs = b_i;
    let mut rhs_abs = b_i.abs();
    for idx in 0..bth_cols.len() {
        let a = bth_vals[idx];
        let b = theta[bth_cols[idx]];
        rhs = fmadd(a, b, rhs);
        rhs_abs = fmadd(a.abs(), b.abs(), rhs_abs);
    }
    let mut az = 0.0f64;
    let mut az_abs = 0.0f64;
    for idx in 0..a_cols.len() {
        let a = a_vals[idx];
        let b = z[a_cols[idx]];
        az = fmadd(a, b, az);
        az_abs = fmadd(a.abs(), b.abs(), az_abs);
    }
    let res = az - rhs;
    let err_ub = ((a_cols.len() + bth_cols.len() + 4) as f64) * 2.5e-16 * (az_abs + rhs_abs);
    if rhs.is_finite() && res.is_finite() && err_ub <= 1e-13 * (1.0 + rhs.abs()) {
        return (rhs, res);
    }
    sparse_primal_resid_eft(b_i, a_cols, a_vals, z, bth_cols, bth_vals, theta)
}

/// Fast certified error-bounded dense affine evaluation `init + a · b`, escalating to 106-bit
/// `eft_affine_eval` whenever cancellation exceeds `1e-13 * scale`.
#[inline]
fn affine_eval_cert(init: f64, a: &[f64], b: &[f64], scale: f64) -> f64 {
    let mut sum = init;
    let mut abs_sum = init.abs();
    for i in 0..a.len() {
        sum = fmadd(a[i], b[i], sum);
        abs_sum = fmadd(a[i].abs(), b[i].abs(), abs_sum);
    }
    let err_ub = ((a.len() + 2) as f64) * 2.5e-16 * abs_sum;
    if sum.is_finite() && err_ub <= 1e-13 * scale {
        sum
    } else {
        eft_affine_eval(init, a, b)
    }
}

/// Independent per-region KKT certification outcome, including affine dual laws in normalized coords.
#[derive(Clone, Debug)]
pub struct RegionKktAudit {
    pub passed: bool,
    pub point_kkt: KktResiduals,
    pub ball_primal_err: f64,
    pub ball_dual_err: f64,
    pub ball_stat_err: f64,
    pub ball_comp_err: f64,
    pub max_err: f64,
    pub lambda_center: Vec<f64>,
    pub dual_rows: Vec<usize>,
    pub dual_f_norm: Vec<f64>,
    pub dual_g_norm: Vec<f64>,
    pub fail_reason: Option<String>,
}

/// Independently compute original-coordinate scales `(s_p, s_d)` directly from `&MpqpRaw` at `theta`.
pub fn compute_kkt_scales(raw: &MpqpRaw, theta: &[f64]) -> (f64, f64) {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let mut rhs_inf = 0.0f64;
    for i in 0..m {
        rhs_inf =
            rhs_inf.max(eft_affine_eval(raw.b[i], &raw.b_th[i * p..(i + 1) * p], theta).abs());
    }
    let mut h_inf = 0.0f64;
    for i in 0..n {
        h_inf = h_inf.max((0..n).map(|j| raw.h_sym(i, j).abs()).sum::<f64>());
    }
    let mut lin_inf = 0.0f64;
    for i in 0..n {
        lin_inf =
            lin_inf.max(eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], theta).abs());
    }
    (1.0 + rhs_inf, 1.0 + h_inf + lin_inf)
}

fn collect_active_union_into(raw: &MpqpRaw, active_set: &[u32], rows: &mut Vec<usize>) {
    rows.clear();
    for &e in &raw.eq {
        rows.push(e as usize);
    }
    for &a in active_set {
        let idx = a as usize;
        if idx < raw.m {
            rows.push(idx);
        }
    }
    rows.sort_unstable();
    rows.dedup();
}

fn is_eq_flags(raw: &MpqpRaw) -> Vec<bool> {
    let mut flags = vec![false; raw.m];
    for &e in &raw.eq {
        flags[e as usize] = true;
    }
    flags
}

/// Pre-factored row-2-norm + column-2-norm equilibrated solver for `A_rows^T y = rhs` (`n x k`)
/// with 106-bit EFT iterative refinement.
struct EquilibratedAtSolver {
    n: usize,
    k: usize,
    orig_at: Vec<f64>,
    d_row: Vec<f64>,
    d_col: Vec<f64>,
    qr: PivotedQr,
    svd: Option<JacobiSvd>,
    use_svd: bool,
}

impl EquilibratedAtSolver {
    fn factor(raw: &MpqpRaw, rows: &[usize]) -> Self {
        let (n, k) = (raw.n, rows.len());
        let mut orig_at = vec![0.0f64; n * k];
        for (ci, &r_idx) in rows.iter().enumerate() {
            let a_row = &raw.a[r_idx * n..(r_idx + 1) * n];
            for i in 0..n {
                orig_at[i * k + ci] = a_row[i];
            }
        }
        // Equilibrate COLUMNS first (each column of `A_rows^T` is one constraint row of `A`)
        // using overflow/underflow-safe L2 norm so extreme cross-row scale ratios (e.g. `1e+115`
        // alongside `1e-115`) normalize to `O(1)` before row equilibration and never square-underflow.
        let mut d_col = vec![1.0f64; k];
        let mut col_buf = vec![0.0f64; n];
        for ci in 0..k {
            for i in 0..n {
                col_buf[i] = orig_at[i * k + ci];
            }
            let cn = l2_norm_safe(&col_buf);
            if cn > 0.0 && cn.is_finite() {
                let inv = 1.0 / cn;
                if inv > 0.0 && inv.is_finite() {
                    d_col[ci] = inv;
                }
            }
        }
        let mut d_row = vec![1.0f64; n];
        let mut row_buf = vec![0.0f64; k];
        for i in 0..n {
            for ci in 0..k {
                row_buf[ci] = orig_at[i * k + ci] * d_col[ci];
            }
            let rn = l2_norm_safe(&row_buf);
            if rn > 0.0 && rn.is_finite() {
                let inv = 1.0 / rn;
                if inv > 0.0 && inv.is_finite() {
                    d_row[i] = inv;
                }
            }
        }
        let mut scaled = vec![0.0f64; n * k];
        for i in 0..n {
            for ci in 0..k {
                scaled[i * k + ci] = d_row[i] * (orig_at[i * k + ci] * d_col[ci]);
            }
        }
        let qr = pivoted_qr(&scaled, n, k, 1e-13);
        let (rk, rcond) = qr_rank_and_rcond(&qr);
        let use_svd = rk < k || rcond < 1e-12;
        let svd = use_svd.then(|| jacobi_svd(&scaled, n, k));
        Self {
            n,
            k,
            orig_at,
            d_row,
            d_col,
            qr,
            svd,
            use_svd,
        }
    }

    fn solve_step(&self, rhs: &[f64], out_y: &mut [f64], scaled_rhs: &mut [f64]) -> bool {
        let (n, k) = (self.n, self.k);
        for i in 0..n {
            scaled_rhs[i] = rhs[i] * self.d_row[i];
        }
        if !self.use_svd && qr_solve_ls(&self.qr, scaled_rhs, out_y).is_ok() {
            for ci in 0..k {
                out_y[ci] *= self.d_col[ci];
            }
            if out_y.iter().all(|v| v.is_finite()) {
                return true;
            }
        }
        let Some(svd_ref) = &self.svd else {
            return false;
        };
        svd_solve_min_norm(svd_ref, scaled_rhs, 1e-14, out_y);
        for ci in 0..k {
            out_y[ci] *= self.d_col[ci];
        }
        out_y.iter().all(|v| v.is_finite())
    }

    fn compute_eft_res(&self, rhs: &[f64], y: &[f64], out_res: &mut [f64]) -> f64 {
        let (n, k) = (self.n, self.k);
        let mut max_sc = 0.0f64;
        for i in 0..n {
            let row = &self.orig_at[i * k..(i + 1) * k];
            let (mut p, mut s) = (rhs[i], 0.0f64);
            for ci in 0..k {
                let (hi, lo) = two_prod(-row[ci], y[ci]);
                let (pn, q) = two_sum(p, hi);
                p = pn;
                s += q + lo;
            }
            let r_i = p + s;
            out_res[i] = r_i;
            let sc = r_i.abs() / (1.0 + rhs[i].abs());
            if !sc.is_finite() {
                return f64::INFINITY;
            }
            max_sc = max_sc.max(sc);
        }
        max_sc
    }

    fn solve_eft_ir(&self, rhs: &[f64]) -> Vec<f64> {
        if self.k == 0 {
            return Vec::new();
        }
        let (n, k) = (self.n, self.k);
        let (mut y, mut scaled_rhs) = (vec![0.0f64; k], vec![0.0f64; n]);
        if !self.solve_step(rhs, &mut y, &mut scaled_rhs) {
            let svd = jacobi_svd(&self.orig_at, n, k);
            svd_solve_min_norm(&svd, rhs, 1e-14, &mut y);
            return y;
        }
        let (mut res, mut dy, mut y_cand) = (vec![0.0f64; n], vec![0.0f64; k], vec![0.0f64; k]);
        let mut best_sc = self.compute_eft_res(rhs, &y, &mut res);
        for _ in 0..4 {
            if best_sc <= 1e-15 || !self.solve_step(&res, &mut dy, &mut scaled_rhs) {
                break;
            }
            for ci in 0..k {
                y_cand[ci] = y[ci] + dy[ci];
            }
            let new_sc = self.compute_eft_res(rhs, &y_cand, &mut res);
            if new_sc < best_sc {
                y.copy_from_slice(&y_cand);
                best_sc = new_sc;
            } else {
                break;
            }
        }
        y
    }

    fn solve_slopes(&self, s_raw: &[f64], m_norm: &[f64], p: usize) -> Vec<f64> {
        let mut f_ls = vec![0.0f64; self.k * p];
        let mut neg_m_col = vec![0.0f64; self.n];
        for j in 0..p {
            if s_raw[j] == 0.0 {
                continue;
            }
            for i in 0..self.n {
                neg_m_col[i] = -m_norm[i * p + j];
            }
            let f_col = self.solve_eft_ir(&neg_m_col);
            for ci in 0..self.k {
                f_ls[ci * p + j] = f_col[ci];
            }
        }
        f_ls
    }
}

/// Non-finite-propagating maximum: returns `f64::INFINITY` if either operand is `NaN` or infinite
/// so IEEE `f64::max` can never silently swallow a `NaN` residual.
#[inline]
fn max_fail_closed(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a.max(b)
    } else {
        f64::INFINITY
    }
}

/// Evaluate exact ball-wide stationarity error `(max_ball_stat / s_d_ball).max(max_slope_stat_rel)`
/// using reusable scratch buffers (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn eval_ball_stat_err_ws(
    raw: &MpqpRaw,
    dual_rows: &[usize],
    dual_f_norm: &[f64],
    lam_c_compact: &[f64],
    neg_g_c: &[f64],
    m_norm: &[f64],
    r_pos: f64,
    s_d_ball: f64,
    col_a: &mut Vec<f64>,
    col_f: &mut Vec<f64>,
    slope_err_row: &mut [f64],
) -> f64 {
    let (n, p, k_dual) = (raw.n, raw.p, dual_rows.len());
    if !s_d_ball.is_finite() || s_d_ball <= 0.0 || !r_pos.is_finite() {
        return f64::INFINITY;
    }
    let (mut max_ball_stat, mut max_slope_stat_rel) = (0.0f64, 0.0f64);
    col_a.resize(k_dual, 0.0);
    col_f.resize(k_dual, 0.0);
    for i in 0..n {
        for (ci, &r_idx) in dual_rows.iter().enumerate() {
            col_a[ci] = raw.a[r_idx * n + i];
        }
        let e_c = affine_eval_cert(-neg_g_c[i], col_a, lam_c_compact, s_d_ball);
        if !e_c.is_finite() {
            return f64::INFINITY;
        }
        for j in 0..p {
            let mut abs_at_f = 0.0f64;
            for ci in 0..k_dual {
                let f_cij = dual_f_norm[ci * p + j];
                col_f[ci] = f_cij;
                abs_at_f = fmadd(col_a[ci].abs(), f_cij.abs(), abs_at_f);
            }
            let m_ij = m_norm[i * p + j];
            let sc_ij = s_d_ball + m_ij.abs() + abs_at_f;
            let e_ij = affine_eval_cert(m_ij, col_a, col_f, sc_ij);
            let slope_rel = e_ij.abs() / sc_ij;
            if !e_ij.is_finite() || !sc_ij.is_finite() || !slope_rel.is_finite() {
                return f64::INFINITY;
            }
            max_slope_stat_rel = max_fail_closed(max_slope_stat_rel, slope_rel);
            slope_err_row[j] = e_ij;
        }
        let row_stat = e_c.abs() + l2_norm_safe(&slope_err_row[..p]) * r_pos;
        max_ball_stat = max_fail_closed(max_ball_stat, row_stat);
    }
    max_fail_closed(max_ball_stat / s_d_ball, max_slope_stat_rel)
}

/// Evaluate exact original-coordinate pointwise KKT residuals directly from precomputed 106-bit
/// `d_center`, `neg_g_c`, `(s_p_c, s_d_c)`, and compact active multipliers `lam_c_compact`.
#[allow(clippy::too_many_arguments)]
fn eval_point_kkt_compact(
    raw: &MpqpRaw,
    is_eq: &[bool],
    d_center: &[f64],
    neg_g_c: &[f64],
    s_p_c: f64,
    s_d_c: f64,
    dual_rows: &[usize],
    lam_c_compact: &[f64],
    col_a: &mut Vec<f64>,
) -> KktResiduals {
    let (n, m, k) = (raw.n, raw.m, dual_rows.len());
    let s_pd = s_p_c * s_d_c;
    let nonfinite = || KktResiduals {
        primal: f64::INFINITY,
        dual: f64::INFINITY,
        comp: f64::INFINITY,
        stationarity: f64::INFINITY,
        s_p: f64::INFINITY,
        s_d: f64::INFINITY,
        max_scaled: f64::INFINITY,
    };
    if !s_p_c.is_finite()
        || !s_d_c.is_finite()
        || !s_pd.is_finite()
        || !lam_c_compact.iter().all(|v| v.is_finite())
    {
        return nonfinite();
    }
    let mut max_primal = 0.0f64;
    for i in 0..m {
        let r = d_center[i];
        if !r.is_finite() {
            return nonfinite();
        }
        max_primal = max_primal.max(if is_eq[i] { r.abs() } else { r.max(0.0) });
    }
    let (mut max_dual, mut max_comp) = (0.0f64, 0.0f64);
    for (ci, &r_idx) in dual_rows.iter().enumerate() {
        let lv = lam_c_compact[ci];
        if !is_eq[r_idx] {
            max_dual = max_dual.max((-lv).max(0.0));
        }
        let c_i = (lv * d_center[r_idx]).abs();
        if !c_i.is_finite() {
            return nonfinite();
        }
        max_comp = max_comp.max(c_i);
    }
    col_a.resize(k, 0.0);
    let mut max_stat = 0.0f64;
    for i in 0..n {
        if !neg_g_c[i].is_finite() {
            return nonfinite();
        }
        for (ci, &r_idx) in dual_rows.iter().enumerate() {
            col_a[ci] = raw.a[r_idx * n + i];
        }
        let s_i = affine_eval_cert(-neg_g_c[i], col_a, lam_c_compact, s_d_c).abs();
        if !s_i.is_finite() {
            return nonfinite();
        }
        max_stat = max_stat.max(s_i);
    }
    let primal = max_primal / s_p_c;
    let dual = max_dual / s_d_c;
    let comp = max_comp / s_pd;
    let stationarity = max_stat / s_d_c;
    if !primal.is_finite() || !dual.is_finite() || !comp.is_finite() || !stationarity.is_finite() {
        return nonfinite();
    }
    KktResiduals {
        primal,
        dual,
        comp,
        stationarity,
        s_p: s_p_c,
        s_d: s_d_c,
        max_scaled: primal.max(dual).max(comp).max(stationarity),
    }
}

/// Zero-alloc fast normal-equations Gram Cholesky dual reconstruction for full-row-rank `A_rows` (`1 <= k <= n`).
/// Strictly zero-trust: caller accepts outputs ONLY after full original-coordinate KKT and ball-wide
/// dual + stationarity verification (`<= 0.5 * kkt_tol` and `<= ball_kkt_tol`).
#[allow(clippy::too_many_arguments)]
fn try_fast_gram_duals(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    rows: &[usize],
    s_raw: &[f64],
    neg_g_c: &[f64],
    m_norm: &[f64],
    gram_sub: &mut Vec<f64>,
    chol_l: &mut Vec<f64>,
    rhs_k: &mut Vec<f64>,
    lam_c_out: &mut Vec<f64>,
    f_norm_out: &mut Vec<f64>,
) -> bool {
    let (n, p, k) = (raw.n, raw.p, rows.len());
    if k == 0 || k > n {
        return false;
    }
    for &r in rows {
        if pre.a_inv_norm[r] == 0.0 {
            return false;
        }
    }
    gram_sub.resize(k * k, 0.0);
    chol_l.resize(k * k, 0.0);
    if pre.gram_m > 0 {
        let gm = pre.gram_m;
        for a in 0..k {
            let ra = rows[a];
            let dst = a * k;
            let src = ra * gm;
            gram_sub[dst + a] = 1.0;
            for b in (a + 1)..k {
                let v = pre.gram_unit[src + rows[b]];
                gram_sub[dst + b] = v;
                gram_sub[b * k + a] = v;
            }
        }
    } else {
        for a in 0..k {
            let ra = rows[a];
            let inv_a = pre.a_inv_norm[ra];
            let (sa, ea) = (pre.a_ptr[ra], pre.a_ptr[ra + 1]);
            gram_sub[a * k + a] = 1.0;
            for b in (a + 1)..k {
                let rb = rows[b];
                let inv_b = pre.a_inv_norm[rb];
                let (mut pa, mut pb) = (sa, pre.a_ptr[rb]);
                let eb = pre.a_ptr[rb + 1];
                let mut dot = 0.0f64;
                while pa < ea && pb < eb {
                    let (ca, cb) = (pre.a_col[pa], pre.a_col[pb]);
                    if ca == cb {
                        dot = fmadd(pre.a_val[pa] * inv_a, pre.a_val[pb] * inv_b, dot);
                        pa += 1;
                        pb += 1;
                    } else if ca < cb {
                        pa += 1;
                    } else {
                        pb += 1;
                    }
                }
                gram_sub[a * k + b] = dot;
                gram_sub[b * k + a] = dot;
            }
        }
    }
    if cholesky_lower(&gram_sub[..k * k], k, &mut chol_l[..k * k]).is_err() {
        return false;
    }

    rhs_k.resize(k, 0.0);
    for a in 0..k {
        let ra = rows[a];
        let inv_a = pre.a_inv_norm[ra];
        let (sa, ea) = (pre.a_ptr[ra], pre.a_ptr[ra + 1]);
        let mut dot = 0.0f64;
        for idx in sa..ea {
            dot = fmadd(pre.a_val[idx], neg_g_c[pre.a_col[idx]], dot);
        }
        rhs_k[a] = dot * inv_a;
    }
    cholesky_solve_in_place(&chol_l[..k * k], k, &mut rhs_k[..k]);
    lam_c_out.resize(k, 0.0);
    for a in 0..k {
        let v = rhs_k[a] * pre.a_inv_norm[rows[a]];
        if !v.is_finite() {
            return false;
        }
        lam_c_out[a] = v;
    }

    f_norm_out.resize(k * p, 0.0);
    f_norm_out.fill(0.0);
    for j in 0..p {
        if s_raw[j] == 0.0 {
            continue;
        }
        for a in 0..k {
            let ra = rows[a];
            let inv_a = pre.a_inv_norm[ra];
            let (sa, ea) = (pre.a_ptr[ra], pre.a_ptr[ra + 1]);
            let mut dot = 0.0f64;
            for idx in sa..ea {
                dot = fmadd(pre.a_val[idx], -m_norm[pre.a_col[idx] * p + j], dot);
            }
            rhs_k[a] = dot * inv_a;
        }
        cholesky_solve_in_place(&chol_l[..k * k], k, &mut rhs_k[..k]);
        for a in 0..k {
            let v = rhs_k[a] * pre.a_inv_norm[rows[a]];
            if !v.is_finite() {
                return false;
            }
            f_norm_out[a * p + j] = v;
        }
    }
    true
}

fn solve_nonneg_dual_lp(
    raw: &MpqpRaw,
    is_eq: &[bool],
    rows: &[usize],
    rhs: &[f64],
    s_d: f64,
) -> Option<Vec<f64>> {
    let (n, k) = (raw.n, rows.len());
    if k == 0 {
        return Some(Vec::new());
    }
    let d = k + 1;
    let mut c = vec![0.0f64; d];
    c[k] = 1.0;
    let (mut lp_a, mut lp_b) = (Vec::with_capacity(2 * n * d), Vec::with_capacity(2 * n));
    for j in 0..n {
        for &sgn in &[1.0f64, -1.0] {
            for &r_idx in rows {
                lp_a.push(sgn * raw.a[r_idx * n + j]);
            }
            lp_a.push(-1.0);
            lp_b.push(sgn * rhs[j]);
        }
    }
    let big = (1e8 * s_d).min(1e12);
    let lb: Vec<f64> = (0..d)
        .map(|idx| {
            if idx < k && is_eq[rows[idx]] {
                -big
            } else {
                0.0
            }
        })
        .collect();
    let ub = vec![big; d];
    let mut lp = DualSimplexLp::with_box_bounds(d, &c, &lp_a, &lp_b, &lb, &ub);
    let cert = lp.solve();
    (cert.status == LpStatus::Optimal && cert.x.iter().all(|v| v.is_finite()))
        .then(|| cert.x[0..k].to_vec())
}

/// Independently verify both pointwise original-coordinate KKT at `theta_c_orig` (`<= kkt_tol`)
/// AND strict ball-wide affine KKT identities / primal feasibility / dual non-negativity across
/// the FULL ball `B_2(theta_c_norm, r_check)` (`<= ball_kkt_tol`, ZERO `r_inset`, ZERO `1e-8` slack!).
#[allow(clippy::too_many_arguments)]
pub fn verify_region_kkt_and_ball(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    region_idx: usize,
    c_raw: &[f64],
    s_raw: &[f64],
    theta_c_norm: &[f64],
    theta_c_orig: &[f64],
    r_check: f64,
    kkt_tol: f64,
    ball_kkt_tol: f64,
) -> RegionKktAudit {
    let pre = VerifyRawPrecomp::from_raw(raw, s_raw);
    let mut sc = Stage23Scratch::new(raw.n, raw.m, raw.p, 0);
    let mut kkt_out = RegionKktAudit::empty_with_cap(raw.n, raw.m, raw.p);
    let strict_convex = crate::geometry::is_strictly_convex_raw(raw);
    verify_region_kkt_and_ball_with_scratch(
        raw,
        &pre,
        sol,
        region_idx,
        c_raw,
        s_raw,
        theta_c_norm,
        theta_c_orig,
        r_check,
        kkt_tol,
        ball_kkt_tol,
        strict_convex,
        true,
        &mut sc,
        &mut kkt_out,
    );
    kkt_out
}

/// Zero-allocation precomputed Stage-3 KKT & ball-wide affine KKT verifier writing into `kkt_out`
/// and populating `sc.d_center`, `sc.u_mat`, `sc.u_norms` for reuse by Stage-2c H-rep audit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_region_kkt_and_ball_with_scratch(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    sol: &ExplicitSolution,
    region_idx: usize,
    c_raw: &[f64],
    s_raw: &[f64],
    theta_c_norm: &[f64],
    theta_c_orig: &[f64],
    r_check: f64,
    kkt_tol: f64,
    ball_kkt_tol: f64,
    strict_convex: bool,
    check_aux_data: bool,
    sc: &mut Stage23Scratch,
    kkt_out: &mut RegionKktAudit,
) {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let is_eq = &pre.is_eq;

    let Some((f_z, g_z)) = sol.region_law(region_idx) else {
        kkt_out.passed = false;
        kkt_out.point_kkt = KktResiduals {
            primal: f64::INFINITY,
            dual: f64::INFINITY,
            comp: f64::INFINITY,
            stationarity: f64::INFINITY,
            s_p: 1.0,
            s_d: 1.0,
            max_scaled: f64::INFINITY,
        };
        kkt_out.ball_primal_err = f64::INFINITY;
        kkt_out.ball_dual_err = f64::INFINITY;
        kkt_out.ball_stat_err = f64::INFINITY;
        kkt_out.ball_comp_err = f64::INFINITY;
        kkt_out.max_err = f64::INFINITY;
        kkt_out.lambda_center.resize(m, 0.0);
        kkt_out.lambda_center.fill(0.0);
        kkt_out.dual_rows.clear();
        kkt_out.dual_f_norm.clear();
        kkt_out.dual_g_norm.clear();
        kkt_out.fail_reason = Some(format!("region {region_idx} missing primal affine law"));
        return;
    };

    sc.z_c.resize(n, 0.0);
    eval_law_eft(f_z, g_z, n, p, theta_c_orig, &mut sc.z_c);

    // 1) Affine primal residual representation in normalized coords + `s_p_c` in one sparse EFT pass.
    sc.d_center.resize(m, 0.0);
    sc.u_mat.resize(m * p, 0.0);
    sc.u_norms.resize(m, 0.0);
    let mut rhs_inf = 0.0f64;
    for i in 0..m {
        let (sa, ea) = (pre.a_ptr[i], pre.a_ptr[i + 1]);
        let (sb, eb) = (pre.bth_ptr[i], pre.bth_ptr[i + 1]);
        let (rhs_i, resid_i) = sparse_primal_resid_cert(
            raw.b[i],
            &pre.a_col[sa..ea],
            &pre.a_val[sa..ea],
            &sc.z_c,
            &pre.bth_col[sb..eb],
            &pre.bth_val[sb..eb],
            theta_c_orig,
        );
        rhs_inf = rhs_inf.max(rhs_i.abs());
        sc.d_center[i] = resid_i;

        let u_row = &mut sc.u_mat[i * p..(i + 1) * p];
        let b_row = &raw.b_th[i * p..(i + 1) * p];
        for j in 0..p {
            u_row[j] = if s_raw[j] == 0.0 {
                0.0
            } else {
                sparse_affine_strided_cert(
                    -b_row[j],
                    &pre.a_col[sa..ea],
                    &pre.a_val[sa..ea],
                    f_z,
                    p,
                    j,
                    s_raw[j],
                )
            };
        }
        sc.u_norms[i] = l2_norm_safe(u_row);
    }

    // 2) Affine stationarity gradient in normalized coords + `s_d_c`, skipping `H` when `H == 0`.
    sc.neg_g_c.resize(n, 0.0);
    sc.m_norm.resize(n * p, 0.0);
    let mut lin_inf = 0.0f64;
    for i in 0..n {
        let (sf, ef) = (pre.fth_ptr[i], pre.fth_ptr[i + 1]);
        let mut lin_i = raw.f[i];
        let mut lin_abs = raw.f[i].abs();
        for idx in sf..ef {
            let a = pre.fth_val[idx];
            let b = theta_c_orig[pre.fth_col[idx]];
            lin_i = fmadd(a, b, lin_i);
            lin_abs = fmadd(a.abs(), b.abs(), lin_abs);
        }
        if pre.h_is_zero {
            let err_f = ((ef - sf + 2) as f64) * 2.5e-16 * lin_abs;
            if !lin_i.is_finite() || err_f > 1e-13 * (1.0 + pre.h_inf + lin_i.abs()) {
                let (ft_hi, ft_lo) =
                    sparse_eft_dot(&pre.fth_col[sf..ef], &pre.fth_val[sf..ef], theta_c_orig);
                let (s1, e1) = two_sum(raw.f[i], ft_hi);
                lin_i = s1 + (e1 + ft_lo);
            }
            lin_inf = lin_inf.max(lin_i.abs());
            sc.neg_g_c[i] = -lin_i;
            for j in 0..p {
                sc.m_norm[i * p + j] = raw.f_th[i * p + j] * s_raw[j];
            }
        } else {
            let (sh, eh) = (pre.h_ptr[i], pre.h_ptr[i + 1]);
            let mut hz = 0.0f64;
            let mut hz_abs = 0.0f64;
            for idx in sh..eh {
                let a = pre.h_val[idx];
                let b = sc.z_c[pre.h_col[idx]];
                hz = fmadd(a, b, hz);
                hz_abs = fmadd(a.abs(), b.abs(), hz_abs);
            }
            let g_val = lin_i + hz;
            let err_g = ((eh - sh + ef - sf + 4) as f64) * 2.5e-16 * (lin_abs + hz_abs);
            if lin_i.is_finite()
                && g_val.is_finite()
                && err_g <= 1e-13 * (1.0 + pre.h_inf + lin_i.abs())
            {
                lin_inf = lin_inf.max(lin_i.abs());
                sc.neg_g_c[i] = -g_val;
            } else {
                let (ft_hi, ft_lo) =
                    sparse_eft_dot(&pre.fth_col[sf..ef], &pre.fth_val[sf..ef], theta_c_orig);
                let (s1, e1) = two_sum(raw.f[i], ft_hi);
                lin_inf = lin_inf.max((s1 + (e1 + ft_lo)).abs());
                let (hz_hi, hz_lo) =
                    sparse_eft_dot(&pre.h_col[sh..eh], &pre.h_val[sh..eh], &sc.z_c);
                let (s2, e2) = two_sum(s1, hz_hi);
                sc.neg_g_c[i] = -(s2 + (e1 + e2 + ft_lo + hz_lo));
            }
            for j in 0..p {
                sc.m_norm[i * p + j] = if s_raw[j] == 0.0 {
                    0.0
                } else {
                    sparse_affine_strided_cert(
                        raw.f_th[i * p + j],
                        &pre.h_col[sh..eh],
                        &pre.h_val[sh..eh],
                        f_z,
                        p,
                        j,
                        s_raw[j],
                    )
                };
            }
        }
    }

    let s_p_c = 1.0 + rhs_inf;
    let s_d_c = 1.0 + pre.h_inf + lin_inf;
    let r_pos = if r_check.is_finite() {
        r_check.max(0.0)
    } else {
        f64::INFINITY
    };
    let s_d_ball = s_d_c + r_pos * pre.fth_s_inf;

    let (mut max_ball_eq, mut max_ball_ineq) = if r_pos.is_finite() {
        (0.0f64, 0.0f64)
    } else {
        (f64::INFINITY, f64::INFINITY)
    };
    if r_pos.is_finite() {
        for i in 0..m {
            let term = sc.u_norms[i] * r_pos;
            if !sc.d_center[i].is_finite() || !sc.u_norms[i].is_finite() || !term.is_finite() {
                if is_eq[i] {
                    max_ball_eq = f64::INFINITY;
                } else {
                    max_ball_ineq = f64::INFINITY;
                }
                continue;
            }
            if is_eq[i] {
                max_ball_eq = max_fail_closed(max_ball_eq, sc.d_center[i].abs() + term);
            } else {
                max_ball_ineq = max_fail_closed(max_ball_ineq, (sc.d_center[i] + term).max(0.0));
            }
        }
    }
    let ball_eq_err = if max_ball_eq.is_finite() && s_p_c.is_finite() && s_p_c > 0.0 {
        let v = max_ball_eq / s_p_c;
        if v.is_finite() {
            v
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let ball_ineq_err = if max_ball_ineq.is_finite() && s_p_c.is_finite() && s_p_c > 0.0 {
        let v = max_ball_ineq / s_p_c;
        if v.is_finite() {
            v
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let ball_primal_err = max_fail_closed(ball_eq_err, ball_ineq_err);

    // 3) Identify active rows and identically-tight constraints on the ball.
    collect_active_union_into(
        raw,
        sol.region_active_set(region_idx),
        &mut sc.declared_active,
    );
    sc.tight_ball_rows.clear();
    let tight_lim = 1e-7 * s_p_c;
    for i in 0..m {
        if is_eq[i] || (sc.d_center[i].abs() + sc.u_norms[i] * r_pos <= tight_lim) {
            sc.tight_ball_rows.push(i);
        }
    }

    // 4) Obtain certified multipliers at center + affine dual law (zero-alloc fast path -> full fallback).
    let (point_kkt, cached_ball_stat, aux_dual_failed) = resolve_duals_and_affine_law_ws(
        raw,
        pre,
        sol,
        region_idx,
        c_raw,
        s_raw,
        theta_c_norm,
        theta_c_orig,
        r_pos,
        s_p_c,
        s_d_c,
        s_d_ball,
        kkt_tol,
        ball_kkt_tol,
        check_aux_data,
        sc,
        kkt_out,
    );

    // 5) Strict ball-wide dual non-negativity, complementarity, and affine stationarity on full `r_pos`.
    let (mut max_ball_dual, mut max_ball_comp) = (0.0f64, 0.0f64);
    for (ci, &r_idx) in kkt_out.dual_rows.iter().enumerate() {
        let f_row = &kkt_out.dual_f_norm[ci * p..(ci + 1) * p];
        let lam_c = kkt_out.lambda_center[r_idx];
        let f_norm2 = l2_norm_safe(f_row);
        let lam_ball_bound = lam_c.abs() + f_norm2 * r_pos;
        if !is_eq[r_idx] {
            let dual_viol = -(lam_c - f_norm2 * r_pos);
            if !lam_c.is_finite() || !f_norm2.is_finite() || !dual_viol.is_finite() {
                max_ball_dual = f64::INFINITY;
            } else if dual_viol > 0.0 {
                max_ball_dual = max_fail_closed(max_ball_dual, dual_viol);
            }
        }
        // Large multipliers (`> 1e2 * s_d_ball`) can amplify `<= 1e-13 * s_p_c` rounding in
        // `sc.d_center[r_idx]` above `ball_kkt_tol`; recompute exact 106-bit residual only then.
        let d_abs = if !lam_ball_bound.is_finite() || lam_ball_bound > 1e2 * s_d_ball {
            let (sa, ea) = (pre.a_ptr[r_idx], pre.a_ptr[r_idx + 1]);
            let (sb, eb) = (pre.bth_ptr[r_idx], pre.bth_ptr[r_idx + 1]);
            let (_, d_exact) = sparse_primal_resid_eft(
                raw.b[r_idx],
                &pre.a_col[sa..ea],
                &pre.a_val[sa..ea],
                &sc.z_c,
                &pre.bth_col[sb..eb],
                &pre.bth_val[sb..eb],
                theta_c_orig,
            );
            d_exact.abs()
        } else {
            sc.d_center[r_idx].abs()
        };
        let slack_bound = d_abs + sc.u_norms[r_idx] * r_pos;
        let comp_term = lam_ball_bound * slack_bound;
        if !lam_ball_bound.is_finite()
            || !d_abs.is_finite()
            || !slack_bound.is_finite()
            || !comp_term.is_finite()
        {
            max_ball_comp = f64::INFINITY;
        } else {
            max_ball_comp = max_fail_closed(max_ball_comp, comp_term);
        }
    }
    let ball_dual_err = if max_ball_dual.is_finite() && s_d_ball.is_finite() && s_d_ball > 0.0 {
        let v = max_ball_dual / s_d_ball;
        if v.is_finite() {
            v
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let ball_comp_err = if max_ball_comp.is_finite()
        && s_p_c.is_finite()
        && s_d_ball.is_finite()
        && s_p_c * s_d_ball > 0.0
    {
        let v = max_ball_comp / (s_p_c * s_d_ball);
        if v.is_finite() {
            v
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let ball_stat_err = match cached_ball_stat {
        Some(bs) => bs,
        None => {
            sc.lam_eval_c.clear();
            for &r_idx in &kkt_out.dual_rows {
                sc.lam_eval_c.push(kkt_out.lambda_center[r_idx]);
            }
            eval_ball_stat_err_ws(
                raw,
                &kkt_out.dual_rows,
                &kkt_out.dual_f_norm,
                &sc.lam_eval_c,
                &sc.neg_g_c,
                &sc.m_norm,
                r_pos,
                s_d_ball,
                &mut sc.col_a,
                &mut sc.col_f,
                &mut sc.slope_err_row,
            )
        }
    };
    let max_err = max_fail_closed(
        max_fail_closed(
            max_fail_closed(point_kkt.max_scaled, ball_primal_err),
            max_fail_closed(ball_dual_err, ball_stat_err),
        ),
        ball_comp_err,
    );

    let mut passed = !aux_dual_failed
        && point_kkt.max_scaled.is_finite()
        && point_kkt.max_scaled <= kkt_tol
        && ball_eq_err <= ball_kkt_tol
        && ball_ineq_err <= ball_kkt_tol
        && ball_dual_err <= ball_kkt_tol
        && ball_stat_err <= ball_kkt_tol
        && ball_comp_err <= ball_kkt_tol;

    let mut min_norm_reason: Option<String> = None;
    if passed && !strict_convex {
        min_norm_reason = audit_canonical_min_norm_on_ball(
            raw,
            pre,
            f_z,
            g_z,
            c_raw,
            s_raw,
            theta_c_norm,
            theta_c_orig,
            &sc.z_c,
            r_pos,
            s_p_c,
            s_d_c,
            region_idx,
        );
        if min_norm_reason.is_some() {
            passed = false;
        }
    }

    kkt_out.passed = passed;
    kkt_out.point_kkt = point_kkt;
    kkt_out.ball_primal_err = ball_primal_err;
    kkt_out.ball_dual_err = ball_dual_err;
    kkt_out.ball_stat_err = ball_stat_err;
    kkt_out.ball_comp_err = ball_comp_err;
    kkt_out.max_err = max_err;
    kkt_out.fail_reason = if let Some(msg) = min_norm_reason {
        Some(msg)
    } else if aux_dual_failed {
        Some(format!(
            "[aux] region {region_idx} aux dual law failed KKT: point={:.3e} (p={:.2e}, d={:.2e}, c={:.2e}, s={:.2e}), ball=(p={:.2e}, d={:.2e}, s={:.2e}, c={:.2e})",
            point_kkt.max_scaled, point_kkt.primal, point_kkt.dual, point_kkt.comp, point_kkt.stationarity,
            ball_primal_err, ball_dual_err, ball_stat_err, ball_comp_err,
        ))
    } else {
        (!passed).then(|| format!(
            "region {region_idx} KKT failed: point={:.3e} (p={:.2e}, d={:.2e}, c={:.2e}, s={:.2e}), ball=(p={:.2e}, d={:.2e}, s={:.2e}, c={:.2e})",
            point_kkt.max_scaled, point_kkt.primal, point_kkt.dual, point_kkt.comp, point_kkt.stationarity,
            ball_primal_err, ball_dual_err, ball_stat_err, ball_comp_err,
        ))
    };
}

/// Witness-verified canonical minimum-Euclidean-norm check on the exact Phase-1 optimal face
/// `F*(theta) = { z : A z <= b + B theta, A_eq z = b_eq + B_eq theta, H(z - z_p) = 0, c(theta)^T(z - z_p) = 0 }`
/// for non-strictly-convex problems (PSD-QP and mpLP).
///
/// Only reports failure after constructing and independently 106-bit verifying a concrete feasible
/// Phase-1-optimal witness `z' = z_p + alpha * d` with strictly smaller Euclidean norm (`||z'||_2 < ||z_p||_2`),
/// guaranteeing zero false rejects across primal/dual degeneracy and extreme scaling.
#[allow(clippy::too_many_arguments)]
fn audit_canonical_min_norm_point(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    theta_orig: &[f64],
    z_pt: &[f64],
    _s_p: f64,
    _s_d: f64,
    region_idx: usize,
    label: &str,
) -> Option<String> {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let z_norm = l2_norm_safe(z_pt);
    if !z_norm.is_finite() || z_norm <= 1e-6 {
        return None;
    }

    // 1. Assemble row-normalized face-equality matrix M_face = [H_nz; c(theta)^T; A_eq].
    //    Keep every nonzero row of H (never drop small positive eigendirections against large H_inf).
    let mut m_face: Vec<f64> = Vec::with_capacity((n + 1 + raw.n_eq) * n);
    let mut m_rows = 0usize;
    let mut row_buf = vec![0.0f64; n];

    if !pre.h_is_zero {
        for i in 0..n {
            for j in 0..n {
                row_buf[j] = raw.h_sym(i, j);
            }
            let nrm = l2_norm_safe(&row_buf);
            if nrm.is_finite() && nrm > 0.0 {
                for &v in &row_buf {
                    m_face.push(v / nrm);
                }
                m_rows += 1;
            }
        }
    }

    for i in 0..n {
        row_buf[i] = eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], theta_orig);
    }
    let c_nrm = l2_norm_safe(&row_buf);
    if c_nrm.is_finite() && c_nrm > 0.0 {
        for &v in &row_buf {
            m_face.push(v / c_nrm);
        }
        m_rows += 1;
    }

    for &eq_u32 in &raw.eq {
        let r_idx = eq_u32 as usize;
        let a_row = &raw.a[r_idx * n..(r_idx + 1) * n];
        let nrm = l2_norm_safe(a_row);
        if nrm.is_finite() && nrm > 0.0 {
            for &v in a_row {
                m_face.push(v / nrm);
            }
            m_rows += 1;
        }
    }

    // 2. Orthonormal basis Q_face of ker(M_face) with tight singular-value floor (`1e-14 * s0`)
    //    so poorly scaled positive eigendirections are preserved in range(M_face).
    let (q_face, d_face) = if m_rows == 0 {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        (eye, n)
    } else {
        let svd = jacobi_svd(&m_face, m_rows, n);
        let s0 = svd.s.first().copied().unwrap_or(0.0);
        let rank = if s0 <= 1e-15 {
            0
        } else {
            svd.s.iter().filter(|&&sv| sv > 1e-14 * s0).count()
        };
        let df = n.saturating_sub(rank);
        if df == 0 {
            return None;
        }
        let mut qf = vec![0.0f64; n * df];
        for i in 0..n {
            for c in 0..df {
                qf[i * df + c] = svd.v[i * n + (rank + c)];
            }
        }
        (qf, df)
    };

    // 3. Projected gradient q_z = Q_face^T z_pt; quick exit if already orthogonal to flat face.
    let mut q_z = vec![0.0f64; d_face];
    for c in 0..d_face {
        let mut acc = 0.0f64;
        for i in 0..n {
            acc = fmadd(q_face[i * d_face + c], z_pt[i], acc);
        }
        q_z[c] = acc;
    }
    let qz_norm = l2_norm_safe(&q_z);
    let min_norm_tol = 5e-6 * (1.0 + z_norm);
    if !qz_norm.is_finite() || qz_norm <= min_norm_tol {
        return None;
    }

    // 4. Collect tight inequalities at (z_pt, theta_orig) and record per-row 106-bit scaled
    //    primal violations `v_pt_row` so the witness check cannot weaken ANY row (even under Big-M).
    let mut lp_a: Vec<f64> = Vec::new();
    let mut lp_b: Vec<f64> = Vec::new();
    let mut slack_all = vec![0.0f64; m];
    let mut v_pt_row = vec![0.0f64; m];
    let mut a_proj = vec![0.0f64; d_face];

    for i in 0..m {
        let (sa, ea) = (pre.a_ptr[i], pre.a_ptr[i + 1]);
        let (sb, eb) = (pre.bth_ptr[i], pre.bth_ptr[i + 1]);
        let (rhs_i, resid_i) = sparse_primal_resid_eft(
            raw.b[i],
            &pre.a_col[sa..ea],
            &pre.a_val[sa..ea],
            z_pt,
            &pre.bth_col[sb..eb],
            &pre.bth_val[sb..eb],
            theta_orig,
        );
        if !rhs_i.is_finite() || !resid_i.is_finite() {
            return None;
        }
        let sl = -resid_i;
        slack_all[i] = sl;
        let a_row = &raw.a[i * n..(i + 1) * n];
        let mut a_abs_z = 0.0f64;
        for j in 0..n {
            a_abs_z = fmadd(a_row[j].abs(), z_pt[j].abs(), a_abs_z);
        }
        let row_sc_pt = 1.0 + rhs_i.abs() + a_abs_z;
        if !row_sc_pt.is_finite() {
            return None;
        }
        let viol_pt = if pre.is_eq[i] {
            resid_i.abs()
        } else {
            resid_i.max(0.0)
        };
        v_pt_row[i] = viol_pt / row_sc_pt;
        if pre.is_eq[i] {
            continue;
        }
        let a_nrm = l2_norm_safe(a_row);
        if !a_nrm.is_finite() || a_nrm <= 0.0 {
            continue;
        }
        if sl <= 1e-6 * row_sc_pt {
            for c in 0..d_face {
                let mut acc = 0.0f64;
                for r in 0..n {
                    acc = fmadd(a_row[r], q_face[r * d_face + c], acc);
                }
                a_proj[c] = acc;
            }
            let pn = l2_norm_safe(&a_proj);
            // Keep EVERY nonzero projected normal (never drop tiny-slope walls like 1e-13!).
            if pn.is_finite() && pn > 0.0 {
                for &v in &a_proj {
                    lp_a.push(v / pn);
                }
                lp_b.push(0.0);
            }
        }
    }

    let c_obj: Vec<f64> = q_z.iter().map(|&v| v / qz_norm).collect();
    let u_dir: Vec<f64> = if lp_b.is_empty() {
        c_obj.iter().map(|&v| -v).collect()
    } else {
        let lb = vec![-1.0f64; d_face];
        let ub = vec![1.0f64; d_face];
        let mut lp = DualSimplexLp::with_box_bounds(d_face, &c_obj, &lp_a, &lp_b, &lb, &ub);
        let cert = lp.solve();
        if cert.status != LpStatus::Optimal
            || !cert.objective.is_finite()
            || cert.objective >= -5e-6
            || !cert.x.iter().all(|v| v.is_finite())
        {
            return None;
        }
        cert.x
    };

    // 5. Lift u_dir to unit descent direction d = Q_face u_dir / ||Q_face u_dir||_2 and verify witness z'.
    let mut d_vec = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for c in 0..d_face {
            acc = fmadd(q_face[i * d_face + c], u_dir[c], acc);
        }
        d_vec[i] = acc;
    }
    let d_nrm = l2_norm_safe(&d_vec);
    if !d_nrm.is_finite() || d_nrm <= 1e-12 {
        return None;
    }
    for v in &mut d_vec {
        *v /= d_nrm;
    }

    let slope = (0..n).fold(0.0f64, |acc, i| fmadd(z_pt[i], d_vec[i], acc));
    if !slope.is_finite() || slope >= -min_norm_tol {
        return None;
    }

    // Compute exact feasible step upper bound using 106-bit EFT `a_i^T d` with strict `ad > 0.0`
    // so tiny-angle active walls (`ad ~ 1e-13`) can never be stepped through.
    let mut alpha_max = -slope; // optimal unconstrained L2-norm minimizer step along unit d_vec
    for i in 0..m {
        if pre.is_eq[i] {
            continue;
        }
        let a_row = &raw.a[i * n..(i + 1) * n];
        let ad = empqp_core::eft::eft_dot_value(a_row, &d_vec);
        if !ad.is_finite() {
            return None;
        }
        if ad > 0.0 {
            let sl = slack_all[i].max(0.0);
            let step = sl / ad;
            if step < alpha_max {
                alpha_max = step;
            }
        }
    }
    if !alpha_max.is_finite() || alpha_max <= min_norm_tol {
        return None;
    }
    let alpha = alpha_max.min(-slope);
    let z_witness: Vec<f64> = (0..n).map(|i| fmadd(alpha, d_vec[i], z_pt[i])).collect();

    // Independent zero-trust 106-bit confirmation of witness `z_witness`:
    // (a) Row-wise 106-bit EFT primal feasibility `v_w_i <= 1e-12` AND `v_w_i <= v_pt_i + 1e-14`
    //     for every inequality & equality row (immune to Big-M masking and tiny-slope wall breach);
    let mut max_pv_row_w = 0.0f64;
    for i in 0..m {
        let (sa, ea) = (pre.a_ptr[i], pre.a_ptr[i + 1]);
        let (sb, eb) = (pre.bth_ptr[i], pre.bth_ptr[i + 1]);
        let (rhs_i, resid_w) = sparse_primal_resid_eft(
            raw.b[i],
            &pre.a_col[sa..ea],
            &pre.a_val[sa..ea],
            &z_witness,
            &pre.bth_col[sb..eb],
            &pre.bth_val[sb..eb],
            theta_orig,
        );
        if !rhs_i.is_finite() || !resid_w.is_finite() {
            return None;
        }
        let a_row = &raw.a[i * n..(i + 1) * n];
        let mut a_abs_w = 0.0f64;
        for j in 0..n {
            a_abs_w = fmadd(a_row[j].abs(), z_witness[j].abs(), a_abs_w);
        }
        let row_sc_w = 1.0 + rhs_i.abs() + a_abs_w;
        if !row_sc_w.is_finite() {
            return None;
        }
        let viol_w = if pre.is_eq[i] {
            resid_w.abs()
        } else {
            resid_w.max(0.0)
        };
        let v_w = viol_w / row_sc_w;
        if !v_w.is_finite() || v_w > 1e-12 || v_w > v_pt_row[i] + 1e-14 {
            return None;
        }
        max_pv_row_w = max_pv_row_w.max(v_w);
    }

    // (b) Cancellation-free 106-bit Phase-1 objective increment:
    //     dJ = alpha * (H z_pt + c)^T d + 0.5 * alpha^2 * d^T H d.
    //     Keep 106-bit `(hi, lo)` pairs per row so small positive curvature (e.g. `1e-6` next to `1e9`)
    //     is never swallowed by `|J(z_pt)|`.
    let (mut lin_hi, mut lin_lo, mut lin_abs) = (0.0f64, 0.0f64, 0.0f64);
    let (mut quad_hi, mut quad_lo, mut quad_abs) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let di = d_vec[i];
        let (mut gi_hi, mut gi_lo) = (raw.f[i], 0.0f64);
        let mut gi_abs = raw.f[i].abs();
        let (sf, ef) = (pre.fth_ptr[i], pre.fth_ptr[i + 1]);
        for idx in sf..ef {
            let v = pre.fth_val[idx];
            let thj = theta_orig[pre.fth_col[idx]];
            let (p_v, e_v) = two_prod(v, thj);
            let (s_v, q_v) = two_sum(gi_hi, p_v);
            gi_hi = s_v;
            gi_lo += q_v + e_v;
            gi_abs = fmadd(v.abs(), thj.abs(), gi_abs);
        }
        let (mut hdi_hi, mut hdi_lo, mut hdi_abs) = (0.0f64, 0.0f64, 0.0f64);
        let (sh, eh) = (pre.h_ptr[i], pre.h_ptr[i + 1]);
        for idx in sh..eh {
            let hij = pre.h_val[idx];
            let col = pre.h_col[idx];
            let (p_z, e_z) = two_prod(hij, z_pt[col]);
            let (s_z, q_z) = two_sum(gi_hi, p_z);
            gi_hi = s_z;
            gi_lo += q_z + e_z;
            gi_abs = fmadd(hij.abs(), z_pt[col].abs(), gi_abs);

            let (p_d, e_d) = two_prod(hij, d_vec[col]);
            let (s_d, q_d) = two_sum(hdi_hi, p_d);
            hdi_hi = s_d;
            hdi_lo += q_d + e_d;
            hdi_abs = fmadd(hij.abs(), d_vec[col].abs(), hdi_abs);
        }
        let (p_l, e_l) = two_prod(gi_hi, di);
        let (s_l, q_l) = two_sum(lin_hi, p_l);
        lin_hi = s_l;
        lin_lo += q_l + e_l + gi_lo * di;
        lin_abs = fmadd(gi_abs, di.abs(), lin_abs);

        let (p_q, e_q) = two_prod(hdi_hi, di);
        let (s_q, q_q) = two_sum(quad_hi, p_q);
        quad_hi = s_q;
        quad_lo += q_q + e_q + hdi_lo * di;
        quad_abs = fmadd(hdi_abs, di.abs(), quad_abs);
    }
    let lin_term = alpha * (lin_hi + lin_lo);
    let quad_term = 0.5 * alpha * alpha * (quad_hi + quad_lo);
    let lin_scale = alpha * lin_abs;
    let quad_scale = 0.5 * alpha * alpha * quad_abs;
    let delta_j = lin_term + quad_term;
    let quad_tol = 1e-14 * quad_scale + 1e-15;
    let dj_tol = 1e-14 * (lin_scale + quad_scale) + 1e-15;
    if !lin_term.is_finite()
        || !quad_term.is_finite()
        || !delta_j.is_finite()
        || !quad_tol.is_finite()
        || !dj_tol.is_finite()
        || quad_term > quad_tol
        || delta_j > dj_tol
    {
        return None;
    }

    // (c) Strictly smaller Euclidean norm (exact delta_norm_sq < -1e-12 * (1 + ||z_pt||^2)).
    let delta_norm_sq = alpha * (2.0 * slope + alpha);
    let z_w_norm = l2_norm_safe(&z_witness);
    if delta_norm_sq < -1e-12 * (1.0 + z_norm * z_norm) && z_w_norm.is_finite() && z_w_norm < z_norm
    {
        return Some(format!(
            "region {region_idx} violates canonical minimum-norm optimality at {label}: witness step alpha={alpha:.3e} preserves objective (dJ={delta_j:.2e}) & feasibility (pv_rel={max_pv_row_w:.2e}) while reducing ||z||_2 from {z_norm:.6e} to {z_w_norm:.6e}"
        ));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn audit_canonical_min_norm_on_ball(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    f_z: &[f64],
    g_z: &[f64],
    c_raw: &[f64],
    s_raw: &[f64],
    theta_c_norm: &[f64],
    theta_c_orig: &[f64],
    z_c: &[f64],
    r_pos: f64,
    s_p_c: f64,
    s_d_c: f64,
    region_idx: usize,
) -> Option<String> {
    if let Some(msg) = audit_canonical_min_norm_point(
        raw,
        pre,
        theta_c_orig,
        z_c,
        s_p_c,
        s_d_c,
        region_idx,
        "center",
    ) {
        return Some(msg);
    }
    if r_pos > 1e-12 {
        let p = raw.p;
        let mut th_off = vec![0.0f64; p];
        let mut z_off = vec![0.0f64; raw.n];
        for j in 0..p {
            if s_raw[j] <= 0.0 {
                continue;
            }
            for k in 0..p {
                let tn = if k == j {
                    theta_c_norm[k] + 0.5 * r_pos
                } else {
                    theta_c_norm[k]
                };
                th_off[k] = fmadd(s_raw[k], tn, c_raw[k]);
            }
            eval_law_eft(f_z, g_z, raw.n, p, &th_off, &mut z_off);
            let (s_p_o, s_d_o) = compute_kkt_scales(raw, &th_off);
            if let Some(msg) = audit_canonical_min_norm_point(
                raw,
                pre,
                &th_off,
                &z_off,
                s_p_o,
                s_d_o,
                region_idx,
                "ball_interior",
            ) {
                return Some(msg);
            }
        }
    }
    None
}

#[inline]
fn eval_ball_dual_err_compact(
    is_eq: &[bool],
    rows: &[usize],
    f_norm: &[f64],
    lam_c: &[f64],
    p: usize,
    r_pos: f64,
    s_d_ball: f64,
) -> f64 {
    if !s_d_ball.is_finite() || s_d_ball <= 0.0 || !r_pos.is_finite() {
        return f64::INFINITY;
    }
    let mut max_d = 0.0f64;
    for (ci, &r_idx) in rows.iter().enumerate() {
        if !is_eq[r_idx] {
            let f_row = &f_norm[ci * p..(ci + 1) * p];
            let fn2 = l2_norm_safe(f_row);
            let viol = -(lam_c[ci] - fn2 * r_pos);
            if !lam_c[ci].is_finite() || !fn2.is_finite() || !viol.is_finite() {
                return f64::INFINITY;
            }
            if viol > 0.0 {
                max_d = max_fail_closed(max_d, viol / s_d_ball);
            }
        }
    }
    max_d
}

/// Unified zero-trust verifier for any fast-path dual candidate already staged in
/// `(kkt_out.dual_rows, kkt_out.dual_f_norm, sc.lam_c_fast)` (`aux`, unconstrained `k == 0`,
/// or Gram-Cholesky). Always escalates to full 106-bit `verify_kkt_orig_ws` whenever near the
/// tolerance boundary OR any multiplier satisfies `|lam| > 1e2 * s_d_c`.
#[allow(clippy::too_many_arguments)]
fn verify_fast_dual_candidate(
    raw: &MpqpRaw,
    is_eq: &[bool],
    theta_c_orig: &[f64],
    r_pos: f64,
    s_p_c: f64,
    s_d_c: f64,
    s_d_ball: f64,
    kkt_tol: f64,
    ball_kkt_tol: f64,
    stat_tol: f64,
    sc: &mut Stage23Scratch,
    kkt_out: &mut RegionKktAudit,
) -> Option<(KktResiduals, f64)> {
    let rows = &kkt_out.dual_rows;
    let f_norm = &kkt_out.dual_f_norm;
    let lam_c = &sc.lam_c_fast;
    let mut kkt = eval_point_kkt_compact(
        raw,
        is_eq,
        &sc.d_center,
        &sc.neg_g_c,
        s_p_c,
        s_d_c,
        rows,
        lam_c,
        &mut sc.col_a,
    );
    if !(kkt.max_scaled <= kkt_tol && kkt.stationarity <= stat_tol) {
        return None;
    }
    let large_dual = lam_c
        .iter()
        .any(|&lv| !lv.is_finite() || lv.abs() > 1e2 * s_d_c);
    if large_dual || kkt.max_scaled > 0.5 * kkt_tol {
        kkt_out.lambda_center.fill(0.0);
        for (ci, &r_idx) in rows.iter().enumerate() {
            kkt_out.lambda_center[r_idx] = lam_c[ci];
        }
        kkt = verify_kkt_orig_ws(
            raw,
            theta_c_orig,
            &sc.z_c,
            &kkt_out.lambda_center,
            &mut sc.kkt_ws,
        );
        if !(kkt.max_scaled <= kkt_tol && kkt.stationarity <= stat_tol) {
            return None;
        }
    }
    if !rows.is_empty()
        && eval_ball_dual_err_compact(is_eq, rows, f_norm, lam_c, raw.p, r_pos, s_d_ball)
            > ball_kkt_tol
    {
        return None;
    }
    let b_stat = eval_ball_stat_err_ws(
        raw,
        rows,
        f_norm,
        lam_c,
        &sc.neg_g_c,
        &sc.m_norm,
        r_pos,
        s_d_ball,
        &mut sc.col_a,
        &mut sc.col_f,
        &mut sc.slope_err_row,
    );
    (b_stat <= stat_tol.min(ball_kkt_tol)).then_some((kkt, b_stat))
}

#[allow(clippy::too_many_arguments)]
fn resolve_duals_and_affine_law_ws(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    sol: &ExplicitSolution,
    region_idx: usize,
    c_raw: &[f64],
    s_raw: &[f64],
    theta_c_norm: &[f64],
    theta_c_orig: &[f64],
    r_pos: f64,
    s_p_c: f64,
    s_d_c: f64,
    s_d_ball: f64,
    kkt_tol: f64,
    ball_kkt_tol: f64,
    check_aux_data: bool,
    sc: &mut Stage23Scratch,
    kkt_out: &mut RegionKktAudit,
) -> (KktResiduals, Option<f64>, bool) {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let is_eq = &pre.is_eq;
    kkt_out.lambda_center.resize(m, 0.0);
    sc.kkt_ws.resize(m + 2 * n, 0.0);

    // Candidate 0: Aux dual laws if provided by solution (verified zero-trust against raw!).
    // When `check_aux_data` is enabled, corrupted aux dual laws MUST be rejected instead of
    // silently falling back to recomputed multipliers.
    if let Some(aux) = &sol.aux {
        if aux.has_duals && region_idx + 1 < aux.dual_offsets.len() {
            let (s, e) = (
                aux.dual_offsets[region_idx] as usize,
                aux.dual_offsets[region_idx + 1] as usize,
            );
            if e <= aux.dual_indices.len() && e * p <= aux.dual_f.len() && e <= aux.dual_g.len() {
                let k = e - s;
                kkt_out.dual_rows.clear();
                kkt_out.dual_f_norm.resize(k * p, 0.0);
                kkt_out.dual_g_norm.resize(k, 0.0);
                sc.lam_c_fast.resize(k, 0.0);
                kkt_out.lambda_center.fill(0.0);
                for ci in 0..k {
                    let r_idx = aux.dual_indices[s + ci] as usize;
                    kkt_out.dual_rows.push(r_idx);
                    let (f_orig, g_orig) = (
                        &aux.dual_f[(s + ci) * p..(s + ci + 1) * p],
                        aux.dual_g[s + ci],
                    );
                    for j in 0..p {
                        kkt_out.dual_f_norm[ci * p + j] = f_orig[j] * s_raw[j];
                    }
                    kkt_out.dual_g_norm[ci] = eft_affine_eval(g_orig, f_orig, c_raw);
                    let lv = eft_affine_eval(g_orig, f_orig, theta_c_orig);
                    sc.lam_c_fast[ci] = lv;
                    kkt_out.lambda_center[r_idx] = lv;
                }
                if let Some((kkt, b_stat)) = verify_fast_dual_candidate(
                    raw,
                    is_eq,
                    theta_c_orig,
                    r_pos,
                    s_p_c,
                    s_d_c,
                    s_d_ball,
                    kkt_tol,
                    ball_kkt_tol,
                    kkt_tol.max(ball_kkt_tol),
                    sc,
                    kkt_out,
                ) {
                    return (kkt, Some(b_stat), false);
                }
                if check_aux_data {
                    let kkt_exact = verify_kkt_orig_ws(
                        raw,
                        theta_c_orig,
                        &sc.z_c,
                        &kkt_out.lambda_center,
                        &mut sc.kkt_ws,
                    );
                    let b_dual = eval_ball_dual_err_compact(
                        is_eq,
                        &kkt_out.dual_rows,
                        &kkt_out.dual_f_norm,
                        &sc.lam_c_fast,
                        p,
                        r_pos,
                        s_d_ball,
                    );
                    let b_stat = eval_ball_stat_err_ws(
                        raw,
                        &kkt_out.dual_rows,
                        &kkt_out.dual_f_norm,
                        &sc.lam_c_fast,
                        &sc.neg_g_c,
                        &sc.m_norm,
                        r_pos,
                        s_d_ball,
                        &mut sc.col_a,
                        &mut sc.col_f,
                        &mut sc.slope_err_row,
                    );
                    let aux_ok = kkt_exact.max_scaled.is_finite()
                        && kkt_exact.max_scaled <= kkt_tol
                        && b_dual <= ball_kkt_tol
                        && b_stat <= ball_kkt_tol;
                    return (kkt_exact, Some(b_stat), !aux_ok);
                }
            }
        }
    }

    // Fast Path 1: Zero-alloc unconstrained (`k == 0`) or Gram-Cholesky (`1 <= k <= n`) on `declared_active`.
    let k_decl = sc.declared_active.len();
    if k_decl == 0 {
        kkt_out.dual_rows.clear();
        kkt_out.dual_f_norm.clear();
        kkt_out.dual_g_norm.clear();
        kkt_out.lambda_center.fill(0.0);
        sc.lam_c_fast.clear();
        if let Some((kkt, b_stat)) = verify_fast_dual_candidate(
            raw,
            is_eq,
            theta_c_orig,
            r_pos,
            s_p_c,
            s_d_c,
            s_d_ball,
            kkt_tol,
            ball_kkt_tol,
            kkt_tol.max(ball_kkt_tol),
            sc,
            kkt_out,
        ) {
            return (kkt, Some(b_stat), false);
        }
    } else if k_decl <= n
        && try_fast_gram_duals(
            raw,
            pre,
            &sc.declared_active,
            s_raw,
            &sc.neg_g_c,
            &sc.m_norm,
            &mut sc.gram_sub,
            &mut sc.chol_l,
            &mut sc.rhs_k,
            &mut sc.lam_c_fast,
            &mut sc.f_norm_fast,
        )
    {
        kkt_out.dual_rows.clear();
        kkt_out.dual_rows.extend_from_slice(&sc.declared_active);
        kkt_out.dual_f_norm.clear();
        kkt_out.dual_f_norm.extend_from_slice(&sc.f_norm_fast);
        let fast_stat_tol = kkt_tol.min(ball_kkt_tol).min(1e-11);
        if let Some((kkt, b_stat)) = verify_fast_dual_candidate(
            raw,
            is_eq,
            theta_c_orig,
            r_pos,
            s_p_c,
            s_d_c,
            s_d_ball,
            kkt_tol,
            ball_kkt_tol,
            fast_stat_tol,
            sc,
            kkt_out,
        ) {
            kkt_out.dual_g_norm.resize(k_decl, 0.0);
            kkt_out.lambda_center.fill(0.0);
            for (ci, &r_idx) in sc.declared_active.iter().enumerate() {
                let lc = sc.lam_c_fast[ci];
                kkt_out.lambda_center[r_idx] = lc;
                kkt_out.dual_g_norm[ci] =
                    eft_affine_sub(lc, &sc.f_norm_fast[ci * p..(ci + 1) * p], theta_c_norm);
            }
            return (kkt, Some(b_stat), false);
        }
    }

    // Slow Fallback Chain (ill-conditioned active set, rank deficiency, or primal/dual degeneracy):
    // EquilibratedAtSolver (n x k QR/SVD + EFT-IR) -> RowEquilibratedKktSolver ((n+k) saddle) -> nonneg dual LP.
    let (dual_rows, dual_f_norm, dual_g_norm, lambda_center, point_kkt) =
        resolve_duals_slow_fallback(
            raw,
            pre,
            s_raw,
            theta_c_norm,
            theta_c_orig,
            &sc.z_c,
            is_eq,
            &sc.declared_active,
            &sc.tight_ball_rows,
            &sc.d_center,
            &sc.u_norms,
            &sc.neg_g_c,
            &sc.m_norm,
            r_pos,
            s_p_c,
            s_d_c,
            s_d_ball,
            kkt_tol,
            ball_kkt_tol,
        );
    kkt_out.dual_rows = dual_rows;
    kkt_out.dual_f_norm = dual_f_norm;
    kkt_out.dual_g_norm = dual_g_norm;
    kkt_out.lambda_center = lambda_center;
    (point_kkt, None, false)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resolve_duals_slow_fallback(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    s_raw: &[f64],
    theta_c_norm: &[f64],
    theta_c_orig: &[f64],
    z_c: &[f64],
    is_eq: &[bool],
    declared_active: &[usize],
    tight_ball_rows: &[usize],
    d_center: &[f64],
    u_norms: &[f64],
    neg_g_c: &[f64],
    m_norm: &[f64],
    r_pos: f64,
    s_p_c: f64,
    s_d_c: f64,
    s_d_ball: f64,
    kkt_tol: f64,
    ball_kkt_tol: f64,
) -> (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, KktResiduals) {
    let (n, m, p) = (raw.n, raw.m, raw.p);

    let eval_ball_triple = |rows: &[usize], f_norm: &[f64], lam_full: &[f64]| -> (f64, f64, f64) {
        if !s_p_c.is_finite() || !s_d_ball.is_finite() || s_p_c <= 0.0 || s_d_ball <= 0.0 {
            return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        }
        let lam_c: Vec<f64> = rows.iter().map(|&r| lam_full[r]).collect();
        let bd = eval_ball_dual_err_compact(is_eq, rows, f_norm, &lam_c, p, r_pos, s_d_ball);
        let mut col_a = Vec::with_capacity(rows.len());
        let mut col_f = Vec::with_capacity(rows.len());
        let mut slope_err_row = vec![0.0f64; p];
        let bs = eval_ball_stat_err_ws(
            raw,
            rows,
            f_norm,
            &lam_c,
            neg_g_c,
            m_norm,
            r_pos,
            s_d_ball,
            &mut col_a,
            &mut col_f,
            &mut slope_err_row,
        );
        let mut max_bc = 0.0f64;
        for (ci, &r_idx) in rows.iter().enumerate() {
            let f_row = &f_norm[ci * p..(ci + 1) * p];
            let f_norm2 = l2_norm_safe(f_row);
            let lam_bound = lam_c[ci].abs() + f_norm2 * r_pos;
            let d_abs = if !lam_bound.is_finite() || lam_bound > 1e2 * s_d_ball {
                let (sa, ea) = (pre.a_ptr[r_idx], pre.a_ptr[r_idx + 1]);
                let (sb, eb) = (pre.bth_ptr[r_idx], pre.bth_ptr[r_idx + 1]);
                let (_, d_exact) = sparse_primal_resid_eft(
                    raw.b[r_idx],
                    &pre.a_col[sa..ea],
                    &pre.a_val[sa..ea],
                    z_c,
                    &pre.bth_col[sb..eb],
                    &pre.bth_val[sb..eb],
                    theta_c_orig,
                );
                d_exact.abs()
            } else {
                d_center[r_idx].abs()
            };
            let slack_bound = d_abs + u_norms[r_idx] * r_pos;
            let prod = lam_bound * slack_bound;
            if !lam_c[ci].is_finite()
                || !f_norm2.is_finite()
                || !lam_bound.is_finite()
                || !d_abs.is_finite()
                || !slack_bound.is_finite()
                || !prod.is_finite()
            {
                max_bc = f64::INFINITY;
                break;
            }
            max_bc = max_fail_closed(max_bc, prod);
        }
        let denom = s_p_c * s_d_ball;
        let bc = if max_bc.is_finite() && denom.is_finite() && denom > 0.0 {
            let v = max_bc / denom;
            if v.is_finite() {
                v
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        (bd, bs, bc)
    };

    let score_cand =
        |rows: &[usize], f_norm: &[f64], lam_full: &[f64], kkt: &KktResiduals| -> (f64, bool) {
            let (bd, bs, bc) = eval_ball_triple(rows, f_norm, lam_full);
            let total =
                max_fail_closed(max_fail_closed(kkt.max_scaled, bd), max_fail_closed(bs, bc));
            let ok = total.is_finite()
                && kkt.max_scaled <= kkt_tol
                && bd <= ball_kkt_tol
                && bs <= ball_kkt_tol
                && bc <= ball_kkt_tol;
            (total, ok)
        };

    let build_affine_for_rows = |rows: &[usize]| -> (Vec<f64>, Vec<f64>, Vec<f64>, KktResiduals) {
        let k = rows.len();
        if k == 0 {
            let lam_full = vec![0.0f64; m];
            let kkt = verify_kkt_orig(raw, theta_c_orig, z_c, &lam_full);
            return (Vec::new(), Vec::new(), lam_full, kkt);
        }

        // Try smaller `n x k` column+row-equilibrated QR/SVD + EFT-IR first (works for both SPD and H=0 mpLP!).
        let at_solver = EquilibratedAtSolver::factor(raw, rows);
        let lam_c_ls = at_solver.solve_eft_ir(neg_g_c);
        let f_ls = at_solver.solve_slopes(s_raw, m_norm, p);
        let mut lam_full_ls = vec![0.0f64; m];
        for (ci, &r_idx) in rows.iter().enumerate() {
            lam_full_ls[r_idx] = lam_c_ls[ci];
        }
        let kkt_ls = verify_kkt_orig(raw, theta_c_orig, z_c, &lam_full_ls);
        let (ls_dual, ls_stat, ls_comp) = eval_ball_triple(rows, &f_ls, &lam_full_ls);
        let tight_stat = kkt_tol.min(ball_kkt_tol).min(1e-11);
        if kkt_ls.max_scaled <= kkt_tol
            && kkt_ls.stationarity <= tight_stat
            && ls_dual <= ball_kkt_tol
            && ls_stat <= tight_stat
            && ls_comp <= ball_kkt_tol
        {
            let g_ls: Vec<f64> = (0..k)
                .map(|ci| eft_affine_sub(lam_c_ls[ci], &f_ls[ci * p..(ci + 1) * p], theta_c_norm))
                .collect();
            return (f_ls, g_ls, lam_full_ls, kkt_ls);
        }

        // Saddle `(n+k) x (n+k)` fallback when `EquilibratedAtSolver` alone did not certify.
        let mut saddle_cand: Option<(Vec<f64>, Vec<f64>, Vec<f64>, KktResiduals, f64)> = None;
        let d = n + k;
        let kkt_mat = raw.build_kkt_matrix(rows);
        if let Ok(solver) = RowEquilibratedKktSolver::factor(&kkt_mat, d) {
            let (mut rhs, mut x) = (vec![0.0f64; d], vec![0.0f64; d]);
            for i in 0..n {
                rhs[i] = -eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], theta_c_orig);
            }
            for (ci, &r_idx) in rows.iter().enumerate() {
                rhs[n + ci] = eft_affine_eval(
                    raw.b[r_idx],
                    &raw.b_th[r_idx * p..(r_idx + 1) * p],
                    theta_c_orig,
                );
            }
            if solver
                .solve_with_eft_ir(&rhs, &mut x, 4)
                .is_ok_and(|ir| ir.converged)
            {
                let lam_c = x[n..d].to_vec();
                let (mut f_norm, mut all_ok) = (vec![0.0f64; k * p], true);
                for j in 0..p {
                    if s_raw[j] == 0.0 {
                        continue;
                    }
                    for i in 0..n {
                        rhs[i] = -raw.f_th[i * p + j] * s_raw[j];
                    }
                    for (ci, &r_idx) in rows.iter().enumerate() {
                        rhs[n + ci] = raw.b_th[r_idx * p + j] * s_raw[j];
                    }
                    if solver
                        .solve_with_eft_ir(&rhs, &mut x, 4)
                        .is_ok_and(|ir| ir.converged)
                    {
                        for ci in 0..k {
                            f_norm[ci * p + j] = x[n + ci];
                        }
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let (mut g_norm, mut lam_full) = (vec![0.0f64; k], vec![0.0f64; m]);
                    for (ci, &r_idx) in rows.iter().enumerate() {
                        g_norm[ci] =
                            eft_affine_sub(lam_c[ci], &f_norm[ci * p..(ci + 1) * p], theta_c_norm);
                        lam_full[r_idx] = lam_c[ci];
                    }
                    let kkt = verify_kkt_orig(raw, theta_c_orig, z_c, &lam_full);
                    let (s_err, s_ok) = score_cand(rows, &f_norm, &lam_full, &kkt);
                    if s_ok {
                        return (f_norm, g_norm, lam_full, kkt);
                    }
                    saddle_cand = Some((f_norm, g_norm, lam_full, kkt, s_err));
                }
            }
        }

        let ls_err = max_fail_closed(
            max_fail_closed(kkt_ls.max_scaled, ls_dual),
            max_fail_closed(ls_stat, ls_comp),
        );
        if let Some((s_f, s_g, s_lam, s_kkt, s_err)) = saddle_cand {
            let hybrid_err = if s_kkt.max_scaled < kkt_ls.max_scaled {
                let (h_err, _) = score_cand(rows, &f_ls, &s_lam, &s_kkt);
                h_err
            } else {
                f64::INFINITY
            };
            if s_err.is_finite()
                && (!ls_err.is_finite() || s_err < ls_err)
                && (!hybrid_err.is_finite() || s_err <= hybrid_err)
            {
                return (s_f, s_g, s_lam, s_kkt);
            }
            if hybrid_err.is_finite() && (!ls_err.is_finite() || hybrid_err < ls_err) {
                let g_hyb: Vec<f64> = (0..k)
                    .map(|ci| {
                        eft_affine_sub(s_lam[rows[ci]], &f_ls[ci * p..(ci + 1) * p], theta_c_norm)
                    })
                    .collect();
                return (f_ls, g_hyb, s_lam, s_kkt);
            }
        }
        let g_ls: Vec<f64> = (0..k)
            .map(|ci| {
                eft_affine_sub(
                    lam_full_ls[rows[ci]],
                    &f_ls[ci * p..(ci + 1) * p],
                    theta_c_norm,
                )
            })
            .collect();
        (f_ls, g_ls, lam_full_ls, kkt_ls)
    };

    // Candidate 1: Declared active set (eq U active_set).
    let (mut best_f, mut best_g, mut best_lam, mut best_kkt) =
        build_affine_for_rows(declared_active);
    let mut best_rows = declared_active.to_vec();
    let (mut best_err, ok1) = score_cand(&best_rows, &best_f, &best_lam, &best_kkt);
    if ok1 {
        return (best_rows, best_f, best_g, best_lam, best_kkt);
    }

    // Candidate 2: All identically-tight rows on the ball.
    // Retain the candidate with strictly smaller full-ball KKT residual so rank-deficient
    // minimum-norm SVD slopes never overwrite a cleaner declared-active residual.
    if tight_ball_rows != declared_active {
        let (f2, g2, lam2, kkt2) = build_affine_for_rows(tight_ball_rows);
        let (err2, ok2) = score_cand(tight_ball_rows, &f2, &lam2, &kkt2);
        if ok2 || (err2.is_finite() && (!best_err.is_finite() || err2 < best_err)) {
            best_rows = tight_ball_rows.to_vec();
            best_f = f2;
            best_g = g2;
            best_lam = lam2;
            best_kkt = kkt2;
            best_err = err2;
            if ok2 {
                return (best_rows, best_f, best_g, best_lam, best_kkt);
            }
        }
    }

    // Candidate 3: Primal-degenerate non-negative dual LP on tight_ball_rows.
    if !tight_ball_rows.is_empty() {
        if let Some(lam_lp) = solve_nonneg_dual_lp(raw, is_eq, tight_ball_rows, neg_g_c, s_d_c) {
            let (mut lam_full, mut support_rows) = (vec![0.0f64; m], Vec::new());
            for (ci, &r_idx) in tight_ball_rows.iter().enumerate() {
                lam_full[r_idx] = lam_lp[ci];
                if is_eq[r_idx] || lam_lp[ci] > 1e-12 * s_d_c {
                    support_rows.push(r_idx);
                }
            }
            let kkt_lp = verify_kkt_orig(raw, theta_c_orig, z_c, &lam_full);
            if kkt_lp.max_scaled <= kkt_tol {
                let (f3, g3, lam3, kkt3) = build_affine_for_rows(&support_rows);
                let (err3, ok3) = score_cand(&support_rows, &f3, &lam3, &kkt3);
                if ok3 || (err3.is_finite() && (!best_err.is_finite() || err3 < best_err)) {
                    best_rows = support_rows;
                    best_f = f3;
                    best_g = g3;
                    best_lam = lam3;
                    best_kkt = kkt3;
                    best_err = err3;
                    if ok3 {
                        return (best_rows, best_f, best_g, best_lam, best_kkt);
                    }
                }
                let at_solver = EquilibratedAtSolver::factor(raw, tight_ball_rows);
                let f_norm = at_solver.solve_slopes(s_raw, m_norm, p);
                let (err3b, ok3b) = score_cand(tight_ball_rows, &f_norm, &lam_full, &kkt_lp);
                if ok3b || (err3b.is_finite() && (!best_err.is_finite() || err3b < best_err)) {
                    let g_norm: Vec<f64> = (0..tight_ball_rows.len())
                        .map(|ci| {
                            eft_affine_sub(lam_lp[ci], &f_norm[ci * p..(ci + 1) * p], theta_c_norm)
                        })
                        .collect();
                    best_rows = tight_ball_rows.to_vec();
                    best_f = f_norm;
                    best_g = g_norm;
                    best_lam = lam_full;
                    best_kkt = kkt_lp;
                    if ok3b {
                        return (best_rows, best_f, best_g, best_lam, best_kkt);
                    }
                }
            }
        }
    }

    (best_rows, best_f, best_g, best_lam, best_kkt)
}
