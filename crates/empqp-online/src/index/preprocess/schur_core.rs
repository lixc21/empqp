//! Equality-eliminated Schur complement KKT core, reusable per-query KKT cache,
//! deduplicated `LDL^T` solvers with BF16 Banach pre-certification hints, `f32` prefilter,
//! and exact saddle-point direct solvers.

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::{eft_affine_eval, eft_affine_sub, eft_dot, f64_to_f32_up};
use empqp_core::linalg::{pivoted_qr, qr_extract_q, RowEquilibratedKktSolver};
use empqp_core::problem::classify_problem_with_chol;
use empqp_core::types::{MpqpRaw, ProblemClass};

use crate::index::simd_index;

use super::active_sets::CompactActiveSets;
use super::lu_banach::{
    banach_certify_ldlt_bounds, invert_sym_pd, solve_kkt_affine_law_eft_ir, solve_linear_pivoted_ir,
};

/// Per-query reusable KKT RHS & factorization cache (zero per-call allocation/memset,
/// lazily sized on first cold/saddle call and reset once per query).
#[derive(Clone, Debug)]
pub struct QueryKktCache {
    pub fast_ready: bool,
    pub eft_ready: bool,
    pub s_p: f64,
    pub s_d: f64,
    pub s_p_eft: f64,
    pub s_d_eft: f64,
    pub b_abs_max: f64,
    pub c_abs_max: f64,
    pub b_val: [f64; 256],
    pub c_val: [f64; 64],
    pub b_abs: [f64; 256],
    pub c_abs: [f64; 64],
    pub b_eft: [f64; 256],
    pub c_eft: [f64; 64],
    pub kmat: Vec<f64>,
    pub lu: Vec<f64>,
    pub piv: Vec<usize>,
    pub ldlt_l: Vec<f64>,
}

impl Default for QueryKktCache {
    fn default() -> Self {
        Self {
            fast_ready: false,
            eft_ready: false,
            s_p: 1.0,
            s_d: 1.0,
            s_p_eft: 1.0,
            s_d_eft: 1.0,
            b_abs_max: 0.0,
            c_abs_max: 0.0,
            b_val: [0.0; 256],
            c_val: [0.0; 64],
            b_abs: [0.0; 256],
            c_abs: [0.0; 64],
            b_eft: [0.0; 256],
            c_eft: [0.0; 64],
            kmat: Vec::new(),
            lu: Vec::new(),
            piv: Vec::new(),
            ldlt_l: Vec::new(),
        }
    }
}

impl QueryKktCache {
    #[inline]
    pub fn reset(&mut self) {
        self.fast_ready = false;
        self.eft_ready = false;
    }
}

/// Equality-eliminated Schur complement KKT core for strictly convex mpQPs (`n_eq >= 0`).
///
/// Provides purely deterministic bounded-WCET active-set verification (ZERO iterative QP):
/// - Well-conditioned problems: fast Schur `LDL^T` + SIMD primal check.
/// - Ill-conditioned problems: direct `k == n` primal vertex LU, full pivoted-LU,
///   3-step 106-bit EFT-IR saddle-point solve, and `RowEquilibratedKktSolver` guard.
#[derive(Clone, Debug)]
pub struct SchurQpCore {
    pub raw: MpqpRaw,
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub n_eq: usize,
    pub m_pad: usize,
    pub m_pad8: usize,
    pub n_pad: usize,
    pub is_eq: Vec<bool>,
    pub h_inf_norm: f64,
    pub a_inf_norm: f64,
    pub max_m_abs: f64,
    pub max_ru_est: f64,
    pub h_cond_ratio: f64,
    pub well_conditioned_ru: bool,
    /// True iff Hessian `H` (and equality Schur `M_e` + coupled conditioning product when `n_eq > 0`)
    /// is Banach-certified well-conditioned (`>= 1e-4`) with finite domain/matrix norms.
    pub well_conditioned_h: bool,
    /// `max_{i,j} |G[i, j]|` for `n_eq == 0` (`0.0` when `n_eq > 0`; `+Inf` on non-finite entry).
    pub g_max_abs: f64,
    /// 106-bit EFT-certified upper bound on `max_{i,r} |(H * G_i^T - A_i^T)_r|` (`n_eq == 0`; `+Inf` when `n_eq > 0` or non-finite).
    pub g_stat_err: f64,
    /// 106-bit EFT-certified outward-rounded upper bound on `max_{theta in Theta} ||H * x_e(theta) + f + F_th * theta||_inf`
    /// (`n_eq == 0`; `+Inf` when `n_eq > 0` or non-finite).
    pub xe_stat_err: f64,

    pub h_inv: Vec<f64>,
    pub h_tilde: Vec<f64>,
    /// `m x m_pad` Schur dual Hessian (equality rows/cols zeroed).
    pub m_mat: Vec<f64>,
    /// `m x n` primal recovery matrix `A * H_tilde`.
    pub g_mat: Vec<f64>,
    pub xe0: Vec<f64>,
    pub xe: Vec<f64>,
    pub ru0: Vec<f64>,
    /// `p x m_pad` transposed parametric slack slope for SIMD evaluation.
    pub ru_t: Vec<f64>,
    pub lame0: Vec<f64>,
    pub lame: Vec<f64>,
    pub me_inv_ae_hinv_at: Vec<f64>,

    pub m_f32_pad8: Vec<f32>,
    pub ru0_f32_pad8: Vec<f32>,
    pub ru_t_f32_pad8: Vec<f32>,
    /// Row L1 norms `||a_j||_1` padded to `m_pad` (`f64`) and `m_pad8` (`f32`) for Schur
    /// matrix formation error bounds (`|Delta M_{ij}| <= g_err_ub[i] * a_row_l1[j]`).
    pub a_row_l1: Vec<f64>,
    pub a_row_l1_f32: Vec<f32>,
    /// Per-row upper bound on `||g_i - a_i^T H_tilde||_inf` plus `m_mat` dot-product rounding.
    pub g_err_ub: Vec<f64>,
    /// Scale-invariant Arnström DAQP steepest-ascent weights (`[1.0, 16.0]`) for Phase 1A
    /// (`s_j * daqp_p1_scale[j]`) and Phase 0 (`lam_r * daqp_p0_scale[act[r]]`), derived from
    /// `sqrt(M_{jj})`.
    pub daqp_p1_scale: Vec<f64>,
    pub daqp_p0_scale: Vec<f64>,
}

impl SchurQpCore {
    /// Try initializing the equality-eliminated Schur core from `raw`.
    /// Returns `None` cleanly for LPs, PSD-QPs, or singular equality systems.
    pub fn try_from_raw(raw: &MpqpRaw) -> Option<Self> {
        let (n, m, p, n_eq) = (raw.n, raw.m, raw.p, raw.n_eq);
        if n == 0 || p == 0 {
            return None;
        }
        let m_pad = (m + 3) & !3;
        let m_pad8 = (m + 7) & !7;
        let n_pad = (n + 3) & !3;

        let mut is_eq = vec![false; m];
        for &e in &raw.eq {
            if (e as usize) < m {
                is_eq[e as usize] = true;
            }
        }

        let mut h_sym = vec![0.0f64; n * n];
        let mut h_inf_norm = 0.0f64;
        for i in 0..n {
            let mut rs = 0.0f64;
            for j in 0..n {
                let v = raw.h_sym(i, j);
                h_sym[i * n + j] = v;
                if !v.is_finite() {
                    h_inf_norm = f64::INFINITY;
                } else {
                    rs += v.abs();
                }
            }
            if !rs.is_finite() {
                h_inf_norm = f64::INFINITY;
            } else if h_inf_norm.is_finite() {
                h_inf_norm = h_inf_norm.max(rs);
            }
        }
        let mut a_inf_norm = 0.0f64;
        let mut a_row_l1 = vec![0.0f64; m_pad];
        for i in 0..m {
            let mut rs = 0.0f64;
            for &v in &raw.a[i * n..(i + 1) * n] {
                if !v.is_finite() {
                    rs = f64::INFINITY;
                    a_inf_norm = f64::INFINITY;
                } else if rs.is_finite() {
                    rs += v.abs();
                }
            }
            a_row_l1[i] = if rs.is_finite() { rs } else { f64::INFINITY };
            if !rs.is_finite() {
                a_inf_norm = f64::INFINITY;
            } else if a_inf_norm.is_finite() {
                a_inf_norm = a_inf_norm.max(rs);
            }
        }
        let Some((h_inv, h_cond_ratio, h_inv_inf_ub, h_inv_err_inf_ub)) = invert_sym_pd(n, &h_sym)
        else {
            if n_eq > 0 {
                return Self::try_from_raw_eq_nullspace_spd(
                    raw, &is_eq, &h_sym, h_inf_norm, a_inf_norm, a_row_l1,
                );
            }
            return None;
        };

        #[inline]
        fn max_or_inf(a: f64, b: f64) -> f64 {
            if a.is_finite() && b.is_finite() {
                a.max(b)
            } else {
                f64::INFINITY
            }
        }

        let mut th_bounds_finite = raw.thmin.len() >= p && raw.thmax.len() >= p;
        let mut tmag = vec![f64::INFINITY; p];
        for j in 0..p {
            if j < raw.thmin.len() && j < raw.thmax.len() {
                let lo = raw.thmin[j];
                let hi = raw.thmax[j];
                if lo.is_finite() && hi.is_finite() && lo <= hi {
                    let s_raw = 0.5 * hi - 0.5 * lo;
                    let dom_pad = if s_raw.is_finite() && s_raw > 0.0 {
                        1e-3 * s_raw
                    } else {
                        1.0
                    };
                    let tm = lo.abs().max(hi.abs()) + dom_pad;
                    if tm.is_finite() {
                        tmag[j] = tm;
                    } else {
                        th_bounds_finite = false;
                    }
                } else {
                    th_bounds_finite = false;
                }
            } else {
                th_bounds_finite = false;
            }
        }

        let mut xu0 = vec![0.0f64; n];
        let mut xu = vec![0.0f64; n * p];
        for i in 0..n {
            for k in 0..n {
                let hik = h_inv[i * n + k];
                xu0[i] = fmadd(-hik, raw.f[k], xu0[i]);
                for j in 0..p {
                    xu[i * p + j] = fmadd(-hik, raw.f_th[k * p + j], xu[i * p + j]);
                }
            }
        }

        // One-step 106-bit EFT iterative refinement of `xu0` / `xu` plus certified Banach
        // forward error bound `dx_offline_ub >= sup_{theta in Theta} ||x_u_hat(th) - x_u*(th)||_inf`.
        let u64_unit = 0.5 * f64::EPSILON;
        let eft_u2_n = {
            let nf = (n + 2) as f64;
            4.0 * nf * nf * u64_unit * u64_unit
        };
        let mut xu_cols = vec![0.0f64; p * n];
        for j in 0..p {
            for k in 0..n {
                xu_cols[j * n + k] = xu[k * p + j];
            }
        }
        if h_inv_inf_ub.is_finite() {
            let mut res_buf = vec![0.0f64; n];
            let mut dx_buf = vec![0.0f64; n];
            // Refine xu0: H * xu0 = -f
            let mut ok0 = true;
            for i in 0..n {
                let r = eft_affine_sub(-raw.f[i], &h_sym[i * n..(i + 1) * n], &xu0);
                if !r.is_finite() {
                    ok0 = false;
                    break;
                }
                res_buf[i] = r;
            }
            if ok0 {
                let mut fin = true;
                for i in 0..n {
                    let mut dxi = 0.0f64;
                    for k in 0..n {
                        dxi = fmadd(h_inv[i * n + k], res_buf[k], dxi);
                    }
                    let cand = xu0[i] + dxi;
                    if !cand.is_finite() {
                        fin = false;
                        break;
                    }
                    dx_buf[i] = cand;
                }
                if fin {
                    xu0.copy_from_slice(&dx_buf);
                }
            }
            // Refine each column j of xu: H * xu[:, j] = -F_th[:, j]
            for j in 0..p {
                let col = &mut xu_cols[j * n..(j + 1) * n];
                let mut okj = true;
                for i in 0..n {
                    let r = eft_affine_sub(-raw.f_th[i * p + j], &h_sym[i * n..(i + 1) * n], col);
                    if !r.is_finite() {
                        okj = false;
                        break;
                    }
                    res_buf[i] = r;
                }
                if okj {
                    let mut fin = true;
                    for i in 0..n {
                        let mut dxi = 0.0f64;
                        for k in 0..n {
                            dxi = fmadd(h_inv[i * n + k], res_buf[k], dxi);
                        }
                        let cand = col[i] + dxi;
                        if !cand.is_finite() {
                            fin = false;
                            break;
                        }
                        dx_buf[i] = cand;
                    }
                    if fin {
                        col.copy_from_slice(&dx_buf);
                        for i in 0..n {
                            xu[i * p + j] = dx_buf[i];
                        }
                    }
                }
            }
        }
        let mut max_xu_stat_res = 0.0f64;
        if h_inv_inf_ub.is_finite() && th_bounds_finite {
            let p_outward = 1.0 + 2.0 * ((p + 2) as f64) * u64_unit;
            for i in 0..n {
                let h_row = &h_sym[i * n..(i + 1) * n];
                let r0 = eft_affine_sub(-raw.f[i], h_row, &xu0).abs();
                let mut h_xu0_abs = raw.f[i].abs();
                for k in 0..n {
                    h_xu0_abs = fmadd(h_row[k].abs(), xu0[k].abs(), h_xu0_abs);
                }
                let mut row_res = (1.0 + 2.0 * u64_unit) * r0 + eft_u2_n * h_xu0_abs;
                if !row_res.is_finite() {
                    max_xu_stat_res = f64::INFINITY;
                    break;
                }
                for j in 0..p {
                    let col = &xu_cols[j * n..(j + 1) * n];
                    let fj = raw.f_th[i * p + j];
                    let rj = eft_affine_sub(-fj, h_row, col).abs();
                    let mut h_xuj_abs = fj.abs();
                    for k in 0..n {
                        h_xuj_abs = fmadd(h_row[k].abs(), col[k].abs(), h_xuj_abs);
                    }
                    let drj = (1.0 + 2.0 * u64_unit) * rj + eft_u2_n * h_xuj_abs;
                    if !drj.is_finite() || !tmag[j].is_finite() {
                        row_res = f64::INFINITY;
                        break;
                    }
                    row_res = fmadd(drj, tmag[j], row_res);
                }
                row_res *= p_outward;
                max_xu_stat_res = max_or_inf(max_xu_stat_res, row_res);
            }
        } else {
            max_xu_stat_res = f64::INFINITY;
        }
        let dx_offline_ub = if h_inv_inf_ub.is_finite() && max_xu_stat_res.is_finite() {
            let v = h_inv_inf_ub * max_xu_stat_res;
            if v.is_finite() {
                v
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };

        let mut x_pre = vec![0.0f64; n];
        for i in 0..n {
            let mut xu_pre_i = 0.0f64;
            for k in 0..n {
                let hik = h_inv[i * n + k].abs();
                let fk = raw.f[k].abs();
                let mut rhs_k = if fk.is_finite() { fk } else { f64::INFINITY };
                for j in 0..p {
                    let ft = raw.f_th[k * p + j].abs();
                    if !ft.is_finite() || !tmag[j].is_finite() {
                        rhs_k = f64::INFINITY;
                    } else if rhs_k.is_finite() {
                        rhs_k = fmadd(ft, tmag[j], rhs_k);
                    }
                }
                if !hik.is_finite() || !rhs_k.is_finite() {
                    xu_pre_i = f64::INFINITY;
                } else if xu_pre_i.is_finite() {
                    xu_pre_i = fmadd(hik, rhs_k, xu_pre_i);
                }
            }
            let mut xu_online_i = xu0[i].abs();
            if !xu_online_i.is_finite() {
                xu_online_i = f64::INFINITY;
            }
            for j in 0..p {
                let xij = xu[i * p + j].abs();
                if !xij.is_finite() || !tmag[j].is_finite() {
                    xu_online_i = f64::INFINITY;
                } else if xu_online_i.is_finite() {
                    xu_online_i = fmadd(xij, tmag[j], xu_online_i);
                }
            }
            x_pre[i] = max_or_inf(xu_pre_i, xu_online_i);
        }

        let mut h_tilde_abs_inf = 0.0f64;
        for i in 0..n {
            let mut rs = 0.0f64;
            for j in 0..n {
                let v = h_inv[i * n + j].abs();
                if !v.is_finite() {
                    rs = f64::INFINITY;
                    break;
                }
                rs += v;
            }
            h_tilde_abs_inf = max_or_inf(h_tilde_abs_inf, rs);
        }

        let mut h_tilde = h_inv.clone();
        let mut xe0 = xu0.clone();
        let mut xe = xu.clone();
        let mut lame0 = Vec::new();
        let mut lame = Vec::new();
        let mut me_inv_ae_hinv_at = Vec::new();
        let mut me_cond_ratio = 1.0f64;
        let mut max_eq_re_pre_abs = 0.0f64;
        let mut eq_banach_err = 0.0f64;

        if n_eq > 0 {
            let mut hinv_ae_t = vec![0.0f64; n * n_eq];
            for i in 0..n {
                for e in 0..n_eq {
                    let row = raw.eq[e] as usize;
                    let mut s = 0.0f64;
                    for k in 0..n {
                        s = fmadd(h_inv[i * n + k], raw.a[row * n + k], s);
                    }
                    hinv_ae_t[i * n_eq + e] = s;
                }
            }
            let mut me = vec![0.0f64; n_eq * n_eq];
            for e1 in 0..n_eq {
                let r1 = raw.eq[e1] as usize;
                for e2 in 0..n_eq {
                    let mut s = 0.0f64;
                    for k in 0..n {
                        s = fmadd(raw.a[r1 * n + k], hinv_ae_t[k * n_eq + e2], s);
                    }
                    me[e1 * n_eq + e2] = s;
                }
            }
            let (me_inv, me_cr, me_inv_inf_ub, me_inv_err_inf_ub) = invert_sym_pd(n_eq, &me)?;
            me_cond_ratio = me_cr;

            let mut tmp = vec![0.0f64; n * n_eq];
            for i in 0..n {
                for e in 0..n_eq {
                    let mut s = 0.0f64;
                    for c in 0..n_eq {
                        s = fmadd(hinv_ae_t[i * n_eq + c], me_inv[c * n_eq + e], s);
                    }
                    tmp[i * n_eq + e] = s;
                }
            }
            let mut h_tilde_pre_inf = 0.0f64;
            for i in 0..n {
                let mut row_abs = 0.0f64;
                for j in 0..n {
                    let mut s = 0.0f64;
                    let mut s_abs = 0.0f64;
                    for e in 0..n_eq {
                        let t = tmp[i * n_eq + e];
                        let h = hinv_ae_t[j * n_eq + e];
                        s = fmadd(t, h, s);
                        s_abs = fmadd(t.abs(), h.abs(), s_abs);
                    }
                    h_tilde[i * n + j] = h_inv[i * n + j] - s;
                    let term = h_inv[i * n + j].abs() + s_abs;
                    if !term.is_finite() {
                        row_abs = f64::INFINITY;
                    } else if row_abs.is_finite() {
                        row_abs += term;
                    }
                }
                h_tilde_pre_inf = max_or_inf(h_tilde_pre_inf, row_abs);
            }
            h_tilde_abs_inf = max_or_inf(h_tilde_abs_inf, h_tilde_pre_inf);

            // Rigorous Banach perturbation bound on `||H_tilde_hat - H_tilde||_inf` incorporating
            // `h_inv_err_inf_ub`, `me_inv_err_inf_ub`, `M_e` formation perturbation, and projection
            // rounding (`W = H^{-1} A_E^T`). Any non-finite term or `alpha >= 0.5` fails closed to `+Inf`.
            fn rect_norms(
                rows: usize,
                cols: usize,
                at: impl Fn(usize, usize) -> f64,
            ) -> (f64, f64) {
                let mut r_inf = 0.0f64;
                let mut c_sums = vec![0.0f64; cols];
                for r in 0..rows {
                    let mut rs = 0.0f64;
                    for c in 0..cols {
                        let av = at(r, c).abs();
                        if !av.is_finite() {
                            rs = f64::INFINITY;
                            c_sums[c] = f64::INFINITY;
                        } else {
                            if rs.is_finite() {
                                rs += av;
                            }
                            if c_sums[c].is_finite() {
                                c_sums[c] += av;
                            }
                        }
                    }
                    r_inf = if r_inf.is_finite() && rs.is_finite() {
                        r_inf.max(rs)
                    } else {
                        f64::INFINITY
                    };
                }
                let c_inf = c_sums.into_iter().fold(0.0f64, |a, b| {
                    if a.is_finite() && b.is_finite() {
                        a.max(b)
                    } else {
                        f64::INFINITY
                    }
                });
                (r_inf, c_inf)
            }
            let (ae_inf, ae_t_inf) =
                rect_norms(n_eq, n, |e, k| raw.a[(raw.eq[e] as usize) * n + k]);
            let (w_inf, w_t_inf) = rect_norms(n, n_eq, |i, e| hinv_ae_t[i * n_eq + e]);
            eq_banach_err = if ae_inf.is_finite()
                && ae_t_inf.is_finite()
                && w_inf.is_finite()
                && w_t_inf.is_finite()
                && h_inv_inf_ub.is_finite()
                && h_inv_err_inf_ub.is_finite()
                && me_inv_inf_ub.is_finite()
                && me_inv_err_inf_ub.is_finite()
                && h_tilde_abs_inf.is_finite()
            {
                let n_round = 2.0 * ((n + 1) as f64) * u64_unit;
                let dw_scale = h_inv_err_inf_ub + n_round * h_inv_inf_ub;
                let dw_inf = dw_scale * ae_t_inf;
                let dw_t_inf = dw_scale * ae_inf;
                let dme_inf = ae_inf * (dw_inf + n_round * w_inf);
                let alpha = me_inv_inf_ub * dme_inf;
                if dw_scale.is_finite()
                    && dw_inf.is_finite()
                    && dw_t_inf.is_finite()
                    && dme_inf.is_finite()
                    && alpha.is_finite()
                    && alpha < 0.5
                {
                    let denom = 1.0 - alpha;
                    let me_inv_exact_ub = me_inv_inf_ub / denom;
                    let dme_inv_inf = me_inv_err_inf_ub + (me_inv_inf_ub * alpha) / denom;
                    let term_me_inv = w_inf * dme_inv_inf * w_t_inf;
                    let term_w =
                        (dw_inf * w_t_inf + w_inf * dw_t_inf + dw_inf * dw_t_inf) * me_inv_exact_ub;
                    let round_proj = 2.0
                        * ((n_eq + 2) as f64)
                        * u64_unit
                        * (w_inf * me_inv_inf_ub * w_t_inf + h_tilde_abs_inf);
                    let tot = h_inv_err_inf_ub + term_me_inv + term_w + round_proj;
                    if tot.is_finite() {
                        tot
                    } else {
                        f64::INFINITY
                    }
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            };

            lame0.resize(n_eq, 0.0);
            lame.resize(n_eq * p, 0.0);
            let mut re0 = vec![0.0f64; n_eq];
            let mut re = vec![0.0f64; n_eq * p];
            for e in 0..n_eq {
                let row = raw.eq[e] as usize;
                re0[e] = -raw.b[row];
                for k in 0..n {
                    re0[e] = fmadd(raw.a[row * n + k], xu0[k], re0[e]);
                }
                for j in 0..p {
                    let mut v = -raw.b_th[row * p + j];
                    for k in 0..n {
                        v = fmadd(raw.a[row * n + k], xu[k * p + j], v);
                    }
                    re[e * p + j] = v;
                }
            }
            for e in 0..n_eq {
                for c in 0..n_eq {
                    let mic = me_inv[e * n_eq + c];
                    lame0[e] = fmadd(mic, re0[c], lame0[e]);
                    for j in 0..p {
                        lame[e * p + j] = fmadd(mic, re[c * p + j], lame[e * p + j]);
                    }
                }
            }
            for i in 0..n {
                for e in 0..n_eq {
                    let ha = hinv_ae_t[i * n_eq + e];
                    xe0[i] = fmadd(-ha, lame0[e], xe0[i]);
                    for j in 0..p {
                        xe[i * p + j] = fmadd(-ha, lame[e * p + j], xe[i * p + j]);
                    }
                }
            }
            let mut re_pre = vec![0.0f64; n_eq];
            for e in 0..n_eq {
                let row = raw.eq[e] as usize;
                let br = raw.b[row].abs();
                let mut rp = if br.is_finite() { br } else { f64::INFINITY };
                for j in 0..p {
                    let bt = raw.b_th[row * p + j].abs();
                    if !bt.is_finite() || !tmag[j].is_finite() {
                        rp = f64::INFINITY;
                    } else if rp.is_finite() {
                        rp = fmadd(bt, tmag[j], rp);
                    }
                }
                for k in 0..n {
                    let ak = raw.a[row * n + k].abs();
                    if !ak.is_finite() || !x_pre[k].is_finite() {
                        rp = f64::INFINITY;
                    } else if rp.is_finite() {
                        rp = fmadd(ak, x_pre[k], rp);
                    }
                }
                let mut re_on = re0[e].abs();
                if !re_on.is_finite() {
                    re_on = f64::INFINITY;
                }
                for j in 0..p {
                    let rej = re[e * p + j].abs();
                    if !rej.is_finite() || !tmag[j].is_finite() {
                        re_on = f64::INFINITY;
                    } else if re_on.is_finite() {
                        re_on = fmadd(rej, tmag[j], re_on);
                    }
                }
                re_pre[e] = max_or_inf(rp, re_on);
                max_eq_re_pre_abs = max_or_inf(max_eq_re_pre_abs, re_pre[e]);
            }
            let mut lame_pre = vec![0.0f64; n_eq];
            for e in 0..n_eq {
                let mut lp = 0.0f64;
                for c in 0..n_eq {
                    let mic = me_inv[e * n_eq + c].abs();
                    if !mic.is_finite() || !re_pre[c].is_finite() {
                        lp = f64::INFINITY;
                    } else if lp.is_finite() {
                        lp = fmadd(mic, re_pre[c], lp);
                    }
                }
                let mut lam_on = lame0[e].abs();
                if !lam_on.is_finite() {
                    lam_on = f64::INFINITY;
                }
                for j in 0..p {
                    let lj = lame[e * p + j].abs();
                    if !lj.is_finite() || !tmag[j].is_finite() {
                        lam_on = f64::INFINITY;
                    } else if lam_on.is_finite() {
                        lam_on = fmadd(lj, tmag[j], lam_on);
                    }
                }
                lame_pre[e] = max_or_inf(lp, lam_on);
            }
            for i in 0..n {
                let mut xe_elim_i = x_pre[i];
                for e in 0..n_eq {
                    let ha = hinv_ae_t[i * n_eq + e].abs();
                    if !ha.is_finite() || !lame_pre[e].is_finite() {
                        xe_elim_i = f64::INFINITY;
                    } else if xe_elim_i.is_finite() {
                        xe_elim_i = fmadd(ha, lame_pre[e], xe_elim_i);
                    }
                }
                x_pre[i] = max_or_inf(x_pre[i], xe_elim_i);
            }
            me_inv_ae_hinv_at.resize(n_eq * m, 0.0);
            let mut ae_hinv_at = vec![0.0f64; n_eq * m];
            for e in 0..n_eq {
                for i in 0..m {
                    let mut s = 0.0f64;
                    for k in 0..n {
                        s = fmadd(hinv_ae_t[k * n_eq + e], raw.a[i * n + k], s);
                    }
                    ae_hinv_at[e * m + i] = s;
                }
            }
            for e in 0..n_eq {
                for i in 0..m {
                    let mut s = 0.0f64;
                    for c in 0..n_eq {
                        s = fmadd(me_inv[e * n_eq + c], ae_hinv_at[c * m + i], s);
                    }
                    me_inv_ae_hinv_at[e * m + i] = s;
                }
            }
        }

        let mut max_x_pre_abs = 0.0f64;
        let mut max_xe_online_abs = 0.0f64;
        let mut xe_online = vec![0.0f64; n];
        for i in 0..n {
            let mut xe_online_i = xe0[i].abs();
            if !xe_online_i.is_finite() {
                xe_online_i = f64::INFINITY;
            }
            for j in 0..p {
                let xej = xe[i * p + j].abs();
                if !xej.is_finite() || !tmag[j].is_finite() {
                    xe_online_i = f64::INFINITY;
                } else if xe_online_i.is_finite() {
                    xe_online_i = fmadd(xej, tmag[j], xe_online_i);
                }
            }
            xe_online[i] = xe_online_i;
            max_xe_online_abs = max_or_inf(max_xe_online_abs, xe_online_i);
            x_pre[i] = max_or_inf(x_pre[i], xe_online_i);
            max_x_pre_abs = max_or_inf(max_x_pre_abs, x_pre[i]);
        }

        let mut g_mat = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                for k in 0..n {
                    s = fmadd(raw.a[i * n + k], h_tilde[k * n + j], s);
                }
                g_mat[i * n + j] = s;
            }
        }
        let (g_max_abs, g_stat_err, xe_stat_err) = if n_eq == 0 {
            let mut g_max = 0.0f64;
            let mut g_err = 0.0f64;
            for i in 0..m {
                for &gij in &g_mat[i * n..(i + 1) * n] {
                    let ag = gij.abs();
                    if !ag.is_finite() {
                        g_max = f64::INFINITY;
                        g_err = f64::INFINITY;
                        break;
                    }
                    if ag > g_max {
                        g_max = ag;
                    }
                }
                if !g_max.is_finite() {
                    break;
                }
            }
            if g_max.is_finite() {
                for i in 0..m {
                    let g_row = &g_mat[i * n..(i + 1) * n];
                    for r in 0..n {
                        let h_row = &h_sym[r * n..(r + 1) * n];
                        let air = raw.a[i * n + r];
                        if !air.is_finite() {
                            g_err = f64::INFINITY;
                            break;
                        }
                        let res = eft_affine_sub(air, h_row, g_row).abs();
                        let mut abs_sum = air.abs();
                        for t in 0..n {
                            abs_sum = fmadd(h_row[t].abs(), g_row[t].abs(), abs_sum);
                        }
                        let err_ir = (1.0 + 2.0 * u64_unit) * res + eft_u2_n * abs_sum;
                        g_err = max_or_inf(g_err, err_ir);
                        if !g_err.is_finite() {
                            break;
                        }
                    }
                    if !g_err.is_finite() {
                        break;
                    }
                }
            }
            (
                g_max,
                g_err,
                if max_xu_stat_res.is_finite() {
                    max_xu_stat_res
                } else {
                    f64::INFINITY
                },
            )
        } else {
            (0.0, f64::INFINITY, f64::INFINITY)
        };

        let mut m_mat = vec![0.0f64; m * m_pad];
        let mut max_m_abs = 0.0f64;
        // Fill diagonal entries first (needed by `min_eq_proj_ratio` below); off-diagonal pairs are
        // filled symmetrically after `g_err_ub` so each `{i, j}` picks the tighter directional bound.
        for i in 0..m {
            if is_eq[i] {
                continue;
            }
            let mut s = 0.0f64;
            for k in 0..n {
                s = fmadd(g_mat[i * n + k], raw.a[i * n + k], s);
            }
            m_mat[i * m_pad + i] = s;
            let sa = s.abs();
            if !sa.is_finite() {
                max_m_abs = f64::INFINITY;
            } else if max_m_abs.is_finite() && sa > max_m_abs {
                max_m_abs = sa;
            }
        }
        let mut ru0 = vec![1.0f64; m_pad];
        let mut ru_t = vec![0.0f64; p * m_pad];
        let mut xe_cols = vec![0.0f64; p * n];
        for j in 0..p {
            for k in 0..n {
                xe_cols[j * n + k] = xe[k * p + j];
            }
        }
        let mut max_ru_pre_abs = max_eq_re_pre_abs;
        let mut max_ru_est = 0.0f64;
        let mut max_ru_err_exact = 0.0f64;
        let ru_online_factor = ((p + 3) as f64) * f64::EPSILON;
        for i in 0..m {
            if is_eq[i] {
                ru0[i] = 0.0;
                continue;
            }
            let a_row = &raw.a[i * n..(i + 1) * n];
            ru0[i] = eft_affine_sub(raw.b[i], a_row, &xe0);
            let bi = raw.b[i].abs();
            let mut pre_abs = if bi.is_finite() { bi } else { f64::INFINITY };
            let mut pre_abs_x = pre_abs;
            for k in 0..n {
                pre_abs = fmadd(a_row[k].abs(), xe0[k].abs(), pre_abs);
                if !a_row[k].is_finite() || !x_pre[k].is_finite() {
                    pre_abs_x = f64::INFINITY;
                } else if pre_abs_x.is_finite() {
                    pre_abs_x = fmadd(a_row[k].abs(), x_pre[k], pre_abs_x);
                }
            }
            let mut ru_online_i = ru0[i].abs();
            if !ru_online_i.is_finite() {
                ru_online_i = f64::INFINITY;
            }
            for j in 0..p {
                let xe_col = &xe_cols[j * n..(j + 1) * n];
                let rt = eft_affine_sub(raw.b_th[i * p + j], a_row, xe_col);
                ru_t[j * m_pad + i] = rt;
                if !rt.is_finite() || !tmag[j].is_finite() {
                    ru_online_i = f64::INFINITY;
                } else if ru_online_i.is_finite() {
                    ru_online_i = fmadd(rt.abs(), tmag[j], ru_online_i);
                }
                let bt = raw.b_th[i * p + j].abs();
                if !bt.is_finite() || !tmag[j].is_finite() {
                    pre_abs_x = f64::INFINITY;
                } else if pre_abs_x.is_finite() {
                    pre_abs_x = fmadd(bt, tmag[j], pre_abs_x);
                }
                let mut pre_j = bt;
                for k in 0..n {
                    pre_j = fmadd(a_row[k].abs(), xe_col[k].abs(), pre_j);
                }
                pre_abs = fmadd(pre_j, tmag[j], pre_abs);
            }
            let row_pre = max_or_inf(pre_abs, pre_abs_x);
            max_ru_pre_abs = max_or_inf(max_ru_pre_abs, row_pre);
            max_ru_est = max_or_inf(max_ru_est, ru_online_i);
            if n_eq == 0 {
                let mut a_xe_on_i = 0.0f64;
                for k in 0..n {
                    let ak = a_row[k].abs();
                    let xk = xe_online[k];
                    if !ak.is_finite() || !xk.is_finite() {
                        a_xe_on_i = f64::INFINITY;
                        break;
                    }
                    a_xe_on_i = fmadd(ak, xk, a_xe_on_i);
                }
                let term_x = a_row_l1[i] * dx_offline_ub;
                let term_x_on = ((p + 2) as f64) * f64::EPSILON * a_xe_on_i;
                let term_on = ru_online_factor * ru_online_i;
                let term_eft = eft_u2_n * pre_abs;
                let row_err = if term_x.is_finite()
                    && term_x_on.is_finite()
                    && term_on.is_finite()
                    && term_eft.is_finite()
                {
                    let s = (term_x + term_x_on + term_on + term_eft) * (1.0 + 4.0 * u64_unit);
                    if s.is_finite() {
                        s
                    } else {
                        f64::INFINITY
                    }
                } else {
                    f64::INFINITY
                };
                max_ru_err_exact = max_or_inf(max_ru_err_exact, row_err);
            }
        }
        let mut min_eq_proj_ratio = 1.0f64;
        if n_eq > 0 {
            for i in 0..m {
                if is_eq[i] {
                    continue;
                }
                let ai_row = &raw.a[i * n..(i + 1) * n];
                let mut m_unproj = 0.0f64;
                for r in 0..n {
                    let mut s = 0.0f64;
                    for c in 0..n {
                        s = fmadd(h_inv[r * n + c], ai_row[c], s);
                    }
                    m_unproj = fmadd(ai_row[r], s, m_unproj);
                }
                let mii = m_mat[i * m_pad + i];
                if !m_unproj.is_finite() || !mii.is_finite() {
                    min_eq_proj_ratio = 0.0;
                    break;
                }
                if m_unproj > 0.0 {
                    if mii <= 0.0 {
                        min_eq_proj_ratio = 0.0;
                        break;
                    }
                    let ratio = (mii / m_unproj).min(1.0);
                    if !ratio.is_finite() {
                        min_eq_proj_ratio = 0.0;
                        break;
                    }
                    if ratio < min_eq_proj_ratio {
                        min_eq_proj_ratio = ratio;
                    }
                }
            }
        }
        let mut lin_inf_lb = 0.0f64;
        let f_th_round_up = 1.0 + ((p + 2) as f64) * f64::EPSILON;
        for i in 0..n {
            let fi = raw.f[i].abs();
            if !fi.is_finite() {
                continue;
            }
            let mut ft_mag = 0.0f64;
            for j in 0..p {
                let ft = raw.f_th[i * p + j].abs();
                if !ft.is_finite() || !tmag[j].is_finite() {
                    ft_mag = f64::INFINITY;
                    break;
                }
                ft_mag = fmadd(ft, tmag[j], ft_mag);
            }
            let ft_ub = ft_mag * f_th_round_up;
            if ft_ub.is_finite() && fi > ft_ub {
                let row_lb = fi - ft_ub;
                if row_lb > lin_inf_lb {
                    lin_inf_lb = row_lb;
                }
            }
        }
        let s_d_lb = if h_inf_norm.is_finite() && lin_inf_lb.is_finite() {
            1.0 + h_inf_norm + lin_inf_lb
        } else {
            f64::INFINITY
        };
        let cond_prod = h_cond_ratio.min(1.0) * me_cond_ratio.min(1.0) * min_eq_proj_ratio;
        let ru_err_ub = if n_eq == 0 {
            max_ru_err_exact
        } else {
            max_ru_pre_abs * ((n + p + 4) as f64) * f64::EPSILON
        };
        let x_err_ub = if n_eq == 0 {
            let dx_online_ub = ((p + 2) as f64) * f64::EPSILON * max_xe_online_abs;
            if dx_offline_ub.is_finite()
                && dx_online_ub.is_finite()
                && h_inf_norm.is_finite()
                && s_d_lb.is_finite()
            {
                let v = (dx_offline_ub + dx_online_ub) * (h_inf_norm.max(1.0) / s_d_lb);
                if v.is_finite() {
                    v
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            }
        } else if max_x_pre_abs.is_finite() && h_inf_norm.is_finite() && s_d_lb.is_finite() {
            max_x_pre_abs * (h_inf_norm.max(1.0) / s_d_lb) * ((n + p + 4) as f64) * f64::EPSILON
        } else {
            f64::INFINITY
        };
        let h_tilde_err_factor = if n_eq == 0 {
            if h_tilde_abs_inf.is_finite() && h_inv_err_inf_ub.is_finite() {
                let v_n_eq0 =
                    (2.0 * ((n + 2) as f64) * u64_unit * h_tilde_abs_inf) + h_inv_err_inf_ub;
                if v_n_eq0.is_finite() {
                    v_n_eq0
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            }
        } else if h_tilde_abs_inf.is_finite() && cond_prod.is_finite() && cond_prod > 0.0 {
            let prod_dim = (n + n_eq + 2).max(n.saturating_mul(n_eq)) as f64;
            let v = 4.0 * prod_dim * u64_unit * (h_tilde_abs_inf / cond_prod);
            if v.is_finite() && eq_banach_err.is_finite() {
                let v_cert = (v + eq_banach_err) * (1.0 + 4.0 * u64_unit);
                if v_cert.is_finite() {
                    v_cert
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        let m_dot_err_factor = 4.0 * ((n + 2) as f64) * u64_unit;
        let mut g_err_ub = vec![0.0f64; m];
        for i in 0..m {
            if is_eq[i] {
                continue;
            }
            let mut g_inf_i = 0.0f64;
            for k in 0..n {
                let gv = g_mat[i * n + k].abs();
                if !gv.is_finite() {
                    g_inf_i = f64::INFINITY;
                    break;
                }
                if gv > g_inf_i {
                    g_inf_i = gv;
                }
            }
            let term_dot = m_dot_err_factor * g_inf_i;
            let term_inv = h_tilde_err_factor * a_row_l1[i];
            g_err_ub[i] = if term_dot.is_finite() && term_inv.is_finite() {
                let s = term_dot + term_inv;
                if s.is_finite() {
                    s
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            };
        }
        // Symmetrize off-diagonal `m_mat[i, j] = m_mat[j, i]` by picking whichever directional
        // dot product (`g_i · a_j` vs `g_j · a_i`) has the smaller certified error bound
        // `g_err_ub[src] * a_row_l1[dst]`, preserving `|Delta M[r, c]| <= g_err_ub[r] * a_row_l1[c]`
        // for both `(i, j)` and `(j, i)` while guaranteeing bit-exact symmetry (`asym_inf == 0.0`).
        for i in 0..m {
            if is_eq[i] {
                continue;
            }
            for j in (i + 1)..m {
                if is_eq[j] {
                    continue;
                }
                let b_ij = g_err_ub[i] * a_row_l1[j];
                let b_ji = g_err_ub[j] * a_row_l1[i];
                let use_ij = if b_ij.is_finite() && b_ji.is_finite() {
                    b_ij <= b_ji
                } else if b_ij.is_finite() {
                    true
                } else if b_ji.is_finite() {
                    false
                } else {
                    g_err_ub[i].is_finite() || !g_err_ub[j].is_finite()
                };
                let (src, dst) = if use_ij { (i, j) } else { (j, i) };
                let mut s = 0.0f64;
                for k in 0..n {
                    s = fmadd(g_mat[src * n + k], raw.a[dst * n + k], s);
                }
                m_mat[i * m_pad + j] = s;
                m_mat[j * m_pad + i] = s;
                let sa = s.abs();
                if !sa.is_finite() {
                    max_m_abs = f64::INFINITY;
                } else if max_m_abs.is_finite() && sa > max_m_abs {
                    max_m_abs = sa;
                }
            }
        }
        let well_conditioned_h = th_bounds_finite
            && h_inf_norm.is_finite()
            && a_inf_norm.is_finite()
            && h_cond_ratio.is_finite()
            && h_cond_ratio >= 1e-4
            && me_cond_ratio.is_finite()
            && me_cond_ratio >= 1e-4
            && cond_prod.is_finite()
            && cond_prod >= 1e-4;
        let well_conditioned_ru = well_conditioned_h
            && max_m_abs.is_finite()
            && max_ru_est.is_finite()
            && max_ru_est < 1e3
            && max_ru_pre_abs.is_finite()
            && max_ru_pre_abs < 1e4
            && ru_err_ub.is_finite()
            && ru_err_ub <= 1e-12
            && max_x_pre_abs.is_finite()
            && max_x_pre_abs < 1e4
            && x_err_ub.is_finite()
            && x_err_ub <= 1e-12
            && min_eq_proj_ratio >= 1e-2;
        let mut a_row_l1_f32 = vec![0.0f32; m_pad8];
        for i in 0..m {
            let v = a_row_l1[i];
            a_row_l1_f32[i] = if v.is_finite() && v >= 0.0 {
                f64_to_f32_up(v)
            } else {
                f32::INFINITY
            };
        }

        let mut m_f32_pad8 = vec![0.0f32; m * m_pad8];
        for i in 0..m {
            for j in 0..m {
                m_f32_pad8[i * m_pad8 + j] = m_mat[i * m_pad + j] as f32;
            }
        }
        let mut ru0_f32_pad8 = vec![1.0f32; m_pad8];
        let mut ru_t_f32_pad8 = vec![0.0f32; p * m_pad8];
        for i in 0..m {
            ru0_f32_pad8[i] = ru0[i] as f32;
        }
        for d in 0..p {
            for i in 0..m {
                ru_t_f32_pad8[d * m_pad8 + i] = ru_t[d * m_pad + i] as f32;
            }
        }

        let mut daqp_p1_scale = vec![1.0f64; m];
        let mut daqp_p0_scale = vec![1.0f64; m];
        let mut sqrt_m_min = f64::INFINITY;
        let mut sqrt_m_max = 0.0f64;
        for i in 0..m {
            if !is_eq[i] {
                let mii = m_mat[i * m_pad + i];
                if mii.is_finite() && mii > 1e-30 {
                    let sm = mii.sqrt();
                    if sm.is_finite() && sm > 0.0 {
                        sqrt_m_min = sqrt_m_min.min(sm);
                        sqrt_m_max = sqrt_m_max.max(sm);
                    }
                }
            }
        }
        if sqrt_m_min.is_finite()
            && sqrt_m_max.is_finite()
            && sqrt_m_min > 0.0
            && sqrt_m_max > sqrt_m_min
        {
            for i in 0..m {
                if !is_eq[i] {
                    let mii = m_mat[i * m_pad + i];
                    if mii.is_finite() && mii > 1e-30 {
                        let sm = mii.sqrt();
                        if sm.is_finite() && sm > 0.0 {
                            daqp_p1_scale[i] = (sqrt_m_max / sm).clamp(1.0, 16.0);
                            daqp_p0_scale[i] = (sm / sqrt_m_min).clamp(1.0, 16.0);
                        }
                    }
                }
            }
        }

        Some(Self {
            raw: raw.clone(),
            n,
            m,
            p,
            n_eq,
            m_pad,
            m_pad8,
            n_pad,
            is_eq,
            h_inf_norm,
            a_inf_norm,
            max_m_abs,
            max_ru_est,
            h_cond_ratio,
            well_conditioned_ru,
            well_conditioned_h,
            g_max_abs,
            g_stat_err,
            xe_stat_err,
            h_inv,
            h_tilde,
            m_mat,
            g_mat,
            xe0,
            xe,
            ru0,
            ru_t,
            lame0,
            lame,
            me_inv_ae_hinv_at,
            m_f32_pad8,
            ru0_f32_pad8,
            ru_t_f32_pad8,
            a_row_l1,
            a_row_l1_f32,
            g_err_ub,
            daqp_p1_scale,
            daqp_p0_scale,
        })
    }

    /// Equality-nullspace strictly convex (`Z^T H Z > 0` with full-row-rank `A_eq`) Schur core
    /// fallback when ambient `H` is singular/PSD/indefinite along `row(A_eq)`.
    ///
    /// Uses the exact saddle inverse identity
    /// `[H, A_E^T; A_E, 0]^{-1} = [H_tilde, P_E; P_E^T, -S_E]`, where
    /// `H_tilde = Q_2 (Q_2^T H Q_2)^{-1} Q_2^T` satisfies `A_E H_tilde = 0`,
    /// `(x_e(theta), lam_e(theta))` solves `[H, A_E^T; A_E, 0] [x_e; lam_e] = [-g(theta); b_E(theta)]`,
    /// and `me_inv_ae_hinv_at = P_E^T A^T` recovers exact equality multipliers
    /// `lam_E = lam_e(theta) - (P_E^T A_W^T) lam_W`.
    /// Sets `well_conditioned_h = false` and `well_conditioned_ru = false` so online queries
    /// always route through exact saddle-point polish and full original-space KKT verification.
    fn try_from_raw_eq_nullspace_spd(
        raw: &MpqpRaw,
        is_eq: &[bool],
        h_sym: &[f64],
        h_inf_norm: f64,
        a_inf_norm: f64,
        a_row_l1: Vec<f64>,
    ) -> Option<Self> {
        let (n, m, p, n_eq) = (raw.n, raw.m, raw.p, raw.n_eq);
        if n_eq == 0 || n_eq > n || raw.eq.len() != n_eq {
            return None;
        }
        let eq_count = is_eq.iter().filter(|&&f| f).count();
        if eq_count != n_eq {
            return None;
        }
        if !h_sym.iter().all(|v| v.is_finite()) {
            return None;
        }

        let safe_l2_norm = |slice: &[f64]| -> f64 {
            let mut mx = 0.0f64;
            for &v in slice {
                if !v.is_finite() {
                    return f64::NAN;
                }
                let av = v.abs();
                if av > mx {
                    mx = av;
                }
            }
            if mx == 0.0 {
                return 0.0;
            }
            let mut acc = 0.0f64;
            for &v in slice {
                let s = v / mx;
                acc = fmadd(s, s, acc);
            }
            mx * acc.sqrt()
        };

        let mut at_eq = vec![0.0f64; n * n_eq];
        for (e, &eq_idx) in raw.eq.iter().enumerate() {
            let r = eq_idx as usize;
            if r >= m {
                return None;
            }
            let row = &raw.a[r * n..(r + 1) * n];
            let nrm = safe_l2_norm(row);
            if !(nrm > 0.0 && nrm.is_finite()) {
                return None;
            }
            for i in 0..n {
                at_eq[i * n_eq + e] = row[i] / nrm;
            }
        }
        let qr = pivoted_qr(&at_eq, n, n_eq, 1e-12);
        if qr.rank != n_eq {
            return None;
        }
        let q_full = qr_extract_q(&qr);
        let n_red = n - n_eq;

        let (h_tilde, h_cond_ratio) = if n_red == 0 {
            (vec![0.0f64; n * n], 1.0f64)
        } else {
            let mut q_cols = vec![vec![0.0f64; n]; n_red];
            for j in 0..n_red {
                for i in 0..n {
                    q_cols[j][i] = q_full[i * n + (n_eq + j)];
                }
            }
            let mut hz_cols = vec![vec![0.0f64; n]; n_red];
            let mut abs_hz_cols = vec![vec![0.0f64; n]; n_red];
            for i in 0..n {
                let h_row = &h_sym[i * n..(i + 1) * n];
                for j in 0..n_red {
                    let (hi, lo) = eft_dot(h_row, &q_cols[j]);
                    hz_cols[j][i] = hi + lo;
                    let mut abs_acc = 0.0f64;
                    for k in 0..n {
                        abs_acc = fmadd(h_row[k].abs(), q_cols[j][k].abs(), abs_acc);
                    }
                    abs_hz_cols[j][i] = abs_acc;
                }
            }
            let mut h_red = vec![0.0f64; n_red * n_red];
            let mut proj_h_abs_max = 0.0f64;
            for i in 0..n_red {
                for j in 0..n_red {
                    let (hi, lo) = eft_dot(&q_cols[i], &hz_cols[j]);
                    h_red[i * n_red + j] = hi + lo;
                    let mut abs_acc = 0.0f64;
                    for k in 0..n {
                        abs_acc = fmadd(q_cols[i][k].abs(), abs_hz_cols[j][k], abs_acc);
                    }
                    proj_h_abs_max = proj_h_abs_max.max(abs_acc);
                }
            }
            for i in 0..n_red {
                for j in (i + 1)..n_red {
                    let a = h_red[i * n_red + j];
                    let b = h_red[j * n_red + i];
                    let avg = if a == b { a } else { 0.5 * a + 0.5 * b };
                    h_red[i * n_red + j] = avg;
                    h_red[j * n_red + i] = avg;
                }
            }
            if !h_red.iter().all(|v| v.is_finite()) {
                return None;
            }
            let tol_qr_1st = ((n as f64) * 64.0 * f64::EPSILON).clamp(1e-13, 1e-11);
            let h_red_max = h_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if h_red_max <= tol_qr_1st * proj_h_abs_max {
                return None;
            }
            let (red_class, _, _, _) = classify_problem_with_chol(&h_red, n_red);
            if red_class != ProblemClass::StrictConvexQp {
                return None;
            }
            let (h_red_inv, h_red_cr, _, _) = invert_sym_pd(n_red, &h_red)?;

            let mut tmp = vec![0.0f64; n_red * n];
            for r in 0..n_red {
                for j in 0..n {
                    let mut s = 0.0f64;
                    for c in 0..n_red {
                        s = fmadd(h_red_inv[r * n_red + c], q_cols[c][j], s);
                    }
                    if !s.is_finite() {
                        return None;
                    }
                    tmp[r * n + j] = s;
                }
            }
            let mut ht = vec![0.0f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let mut s = 0.0f64;
                    for r in 0..n_red {
                        s = fmadd(q_cols[r][i], tmp[r * n + j], s);
                    }
                    if !s.is_finite() {
                        return None;
                    }
                    ht[i * n + j] = s;
                    ht[j * n + i] = s;
                }
            }
            (ht, h_red_cr)
        };

        // Factor the equality saddle system `K_E = [H, A_E^T; A_E, 0]` (`d = n + n_eq`), which is
        // nonsingular whenever `A_E` has full row rank and `Q_2^T H Q_2 > 0`.
        let d = n + n_eq;
        let mut kmat = vec![0.0f64; d * d];
        for i in 0..n {
            for j in 0..n {
                kmat[i * d + j] = h_sym[i * n + j];
            }
        }
        for (e, &eq_idx) in raw.eq.iter().enumerate() {
            let row = &raw.a[(eq_idx as usize) * n..(eq_idx as usize + 1) * n];
            for j in 0..n {
                kmat[(n + e) * d + j] = row[j];
                kmat[j * d + (n + e)] = row[j];
            }
        }
        let kkt = RowEquilibratedKktSolver::factor(&kmat, d).ok()?;

        let mut rhs = vec![0.0f64; d];
        let mut sol = vec![0.0f64; d];
        let solve_ke = |rhs_in: &[f64], sol_out: &mut [f64]| -> Option<()> {
            if !rhs_in.iter().all(|v| v.is_finite()) {
                return None;
            }
            if rhs_in.iter().all(|&v| v == 0.0) {
                sol_out.fill(0.0);
                return Some(());
            }
            let res = kkt.solve_with_eft_ir(rhs_in, sol_out, 4).ok()?;
            if !res.converged || !sol_out.iter().all(|v| v.is_finite()) {
                return None;
            }
            Some(())
        };

        for i in 0..n {
            rhs[i] = -raw.f[i];
        }
        for (e, &eq_idx) in raw.eq.iter().enumerate() {
            rhs[n + e] = raw.b[eq_idx as usize];
        }
        solve_ke(&rhs, &mut sol)?;
        let xe0 = sol[..n].to_vec();
        let lame0 = sol[n..d].to_vec();

        let mut xe = vec![0.0f64; n * p];
        let mut lame = vec![0.0f64; n_eq * p];
        for j in 0..p {
            for i in 0..n {
                rhs[i] = -raw.f_th[i * p + j];
            }
            for (e, &eq_idx) in raw.eq.iter().enumerate() {
                rhs[n + e] = raw.b_th[(eq_idx as usize) * p + j];
            }
            solve_ke(&rhs, &mut sol)?;
            for i in 0..n {
                xe[i * p + j] = sol[i];
            }
            for e in 0..n_eq {
                lame[e * p + j] = sol[n + e];
            }
        }

        // Solve `K_E [P_E[:, e]; -S_E[:, e]] = [0; e_e]` to form `me_inv_ae_hinv_at = P_E^T A^T`.
        let mut me_inv_ae_hinv_at = vec![0.0f64; n_eq * m];
        for e in 0..n_eq {
            rhs.fill(0.0);
            rhs[n + e] = 1.0;
            solve_ke(&rhs, &mut sol)?;
            let pe_col = &sol[..n];
            for i in 0..m {
                let (hi, lo) = eft_dot(pe_col, &raw.a[i * n..(i + 1) * n]);
                let val = hi + lo;
                if !val.is_finite() {
                    return None;
                }
                me_inv_ae_hinv_at[e * m + i] = val;
            }
        }

        let m_pad = (m + 3) & !3;
        let m_pad8 = (m + 7) & !7;
        let n_pad = (n + 3) & !3;

        let mut g_mat = vec![0.0f64; m * n];
        for i in 0..m {
            if is_eq[i] {
                continue;
            }
            for j in 0..n {
                let mut s = 0.0f64;
                for k in 0..n {
                    s = fmadd(raw.a[i * n + k], h_tilde[k * n + j], s);
                }
                g_mat[i * n + j] = s;
            }
        }

        let mut m_mat = vec![0.0f64; m * m_pad];
        let mut max_m_abs = 0.0f64;
        for i in 0..m {
            if is_eq[i] {
                continue;
            }
            let mut s = 0.0f64;
            let mut abs_s = 0.0f64;
            for k in 0..n {
                let gik = g_mat[i * n + k];
                let aik = raw.a[i * n + k];
                s = fmadd(gik, aik, s);
                abs_s = fmadd(gik.abs(), aik.abs(), abs_s);
            }
            if s < 0.0 && s >= -1e-13 * abs_s.max(1.0) {
                s = 0.0;
            }
            m_mat[i * m_pad + i] = s;
            let sa = s.abs();
            if !sa.is_finite() {
                max_m_abs = f64::INFINITY;
            } else if max_m_abs.is_finite() && sa > max_m_abs {
                max_m_abs = sa;
            }
        }
        for i in 0..m {
            if is_eq[i] {
                continue;
            }
            for j in (i + 1)..m {
                if is_eq[j] {
                    continue;
                }
                let mut s_ij = 0.0f64;
                let mut s_ji = 0.0f64;
                for k in 0..n {
                    s_ij = fmadd(g_mat[i * n + k], raw.a[j * n + k], s_ij);
                    s_ji = fmadd(g_mat[j * n + k], raw.a[i * n + k], s_ji);
                }
                let s = if s_ij == s_ji {
                    s_ij
                } else {
                    0.5 * s_ij + 0.5 * s_ji
                };
                m_mat[i * m_pad + j] = s;
                m_mat[j * m_pad + i] = s;
                let sa = s.abs();
                if !sa.is_finite() {
                    max_m_abs = f64::INFINITY;
                } else if max_m_abs.is_finite() && sa > max_m_abs {
                    max_m_abs = sa;
                }
            }
        }

        let mut tmag = vec![f64::INFINITY; p];
        for j in 0..p {
            if j < raw.thmin.len() && j < raw.thmax.len() {
                let lo = raw.thmin[j];
                let hi = raw.thmax[j];
                if lo.is_finite() && hi.is_finite() && lo <= hi {
                    let s_raw = 0.5 * hi - 0.5 * lo;
                    let dom_pad = if s_raw.is_finite() && s_raw > 0.0 {
                        1e-3 * s_raw
                    } else {
                        1.0
                    };
                    let tm = lo.abs().max(hi.abs()) + dom_pad;
                    if tm.is_finite() {
                        tmag[j] = tm;
                    }
                }
            }
        }

        let mut ru0 = vec![1.0f64; m_pad];
        let mut ru_t = vec![0.0f64; p * m_pad];
        let mut xe_cols = vec![0.0f64; p * n];
        for j in 0..p {
            for k in 0..n {
                xe_cols[j * n + k] = xe[k * p + j];
            }
        }
        let mut max_ru_est = 0.0f64;
        for i in 0..m {
            if is_eq[i] {
                ru0[i] = 0.0;
                continue;
            }
            let a_row = &raw.a[i * n..(i + 1) * n];
            ru0[i] = eft_affine_sub(raw.b[i], a_row, &xe0);
            let mut ru_online_i = ru0[i].abs();
            if !ru_online_i.is_finite() {
                ru_online_i = f64::INFINITY;
            }
            for j in 0..p {
                let xe_col = &xe_cols[j * n..(j + 1) * n];
                let rt = eft_affine_sub(raw.b_th[i * p + j], a_row, xe_col);
                ru_t[j * m_pad + i] = rt;
                if !rt.is_finite() || !tmag[j].is_finite() {
                    ru_online_i = f64::INFINITY;
                } else if ru_online_i.is_finite() {
                    ru_online_i = fmadd(rt.abs(), tmag[j], ru_online_i);
                }
            }
            if !ru_online_i.is_finite() {
                max_ru_est = f64::INFINITY;
            } else if max_ru_est.is_finite() && ru_online_i > max_ru_est {
                max_ru_est = ru_online_i;
            }
        }

        let mut g_err_ub = vec![f64::INFINITY; m];
        for i in 0..m {
            if is_eq[i] {
                g_err_ub[i] = 0.0;
            }
        }
        let mut a_row_l1_f32 = vec![0.0f32; m_pad8];
        for i in 0..m {
            let v = a_row_l1[i];
            a_row_l1_f32[i] = if v.is_finite() && v >= 0.0 {
                f64_to_f32_up(v)
            } else {
                f32::INFINITY
            };
        }

        let mut m_f32_pad8 = vec![0.0f32; m * m_pad8];
        for i in 0..m {
            for j in 0..m {
                m_f32_pad8[i * m_pad8 + j] = m_mat[i * m_pad + j] as f32;
            }
        }
        let mut ru0_f32_pad8 = vec![1.0f32; m_pad8];
        let mut ru_t_f32_pad8 = vec![0.0f32; p * m_pad8];
        for i in 0..m {
            ru0_f32_pad8[i] = ru0[i] as f32;
        }
        for d_idx in 0..p {
            for i in 0..m {
                ru_t_f32_pad8[d_idx * m_pad8 + i] = ru_t[d_idx * m_pad + i] as f32;
            }
        }

        let mut daqp_p1_scale = vec![1.0f64; m];
        let mut daqp_p0_scale = vec![1.0f64; m];
        let mut sqrt_m_min = f64::INFINITY;
        let mut sqrt_m_max = 0.0f64;
        for i in 0..m {
            if !is_eq[i] {
                let mii = m_mat[i * m_pad + i];
                if mii.is_finite() && mii > 1e-30 {
                    let sm = mii.sqrt();
                    if sm.is_finite() && sm > 0.0 {
                        sqrt_m_min = sqrt_m_min.min(sm);
                        sqrt_m_max = sqrt_m_max.max(sm);
                    }
                }
            }
        }
        if sqrt_m_min.is_finite()
            && sqrt_m_max.is_finite()
            && sqrt_m_min > 0.0
            && sqrt_m_max > sqrt_m_min
        {
            for i in 0..m {
                if !is_eq[i] {
                    let mii = m_mat[i * m_pad + i];
                    if mii.is_finite() && mii > 1e-30 {
                        let sm = mii.sqrt();
                        if sm.is_finite() && sm > 0.0 {
                            daqp_p1_scale[i] = (sqrt_m_max / sm).clamp(1.0, 16.0);
                            daqp_p0_scale[i] = (sm / sqrt_m_min).clamp(1.0, 16.0);
                        }
                    }
                }
            }
        }

        Some(Self {
            raw: raw.clone(),
            n,
            m,
            p,
            n_eq,
            m_pad,
            m_pad8,
            n_pad,
            is_eq: is_eq.to_vec(),
            h_inf_norm,
            a_inf_norm,
            max_m_abs,
            max_ru_est,
            h_cond_ratio,
            well_conditioned_ru: false,
            well_conditioned_h: false,
            g_max_abs: 0.0,
            g_stat_err: f64::INFINITY,
            xe_stat_err: f64::INFINITY,
            h_inv: vec![0.0f64; n * n],
            h_tilde,
            m_mat,
            g_mat,
            xe0,
            xe,
            ru0,
            ru_t,
            lame0,
            lame,
            me_inv_ae_hinv_at,
            m_f32_pad8,
            ru0_f32_pad8,
            ru_t_f32_pad8,
            a_row_l1,
            a_row_l1_f32,
            g_err_ub,
            daqp_p1_scale,
            daqp_p0_scale,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        let f64_len = self.h_inv.len()
            + self.h_tilde.len()
            + self.m_mat.len()
            + self.g_mat.len()
            + self.xe0.len()
            + self.xe.len()
            + self.ru0.len()
            + self.ru_t.len()
            + self.lame0.len()
            + self.lame.len()
            + self.me_inv_ae_hinv_at.len()
            + self.a_row_l1.len()
            + self.g_err_ub.len()
            + self.daqp_p1_scale.len()
            + self.daqp_p0_scale.len();
        let f32_len = self.m_f32_pad8.len()
            + self.ru0_f32_pad8.len()
            + self.ru_t_f32_pad8.len()
            + self.a_row_l1_f32.len();
        f64_len * 8 + f32_len * 4 + self.is_eq.len()
    }

    /// Compute `O(k)` Schur matrix formation error scale `sum_{i in 0..k} g_err_ub[act[i]] * |lam[i]|`
    /// so `|Delta M[act[i], col] * lam[i]| <= m_form_err_scale * a_row_l1[col]`.
    #[inline]
    pub(super) fn m_form_err_scale_f64(&self, act: &[u32], lam: &[f64]) -> f64 {
        let mut acc = 0.0f64;
        for (i, &ci) in act.iter().enumerate() {
            let term = self.g_err_ub[ci as usize] * lam[i].abs();
            if !term.is_finite() {
                return f64::INFINITY;
            }
            acc += term;
            if !acc.is_finite() {
                return f64::INFINITY;
            }
        }
        acc
    }

    /// Upward-rounded `f32` counterpart of [`Self::m_form_err_scale_f64`].
    #[inline]
    pub(super) fn m_form_err_scale_f32(&self, act: &[u32], lam: &[f32]) -> f32 {
        let mut acc = 0.0f64;
        for (i, &ci) in act.iter().enumerate() {
            let term = self.g_err_ub[ci as usize] * (lam[i].abs() as f64);
            if !term.is_finite() {
                return f32::INFINITY;
            }
            acc += term;
            if !acc.is_finite() {
                return f32::INFINITY;
            }
        }
        if acc.is_finite() && acc >= 0.0 {
            f64_to_f32_up(acc)
        } else {
            f32::INFINITY
        }
    }

    /// Compute unconstrained Schur residual `ru`, optional `ru_f`, and 1-cycle violation bitmasks.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn compute_ru(
        &self,
        th: &[f64],
        ru_out: &mut [f64],
        ru_f_out: Option<&mut [f32]>,
        viol_loose: &mut [u64; 2],
        viol_strict: &mut [u64; 2],
        tier: CpuTier,
    ) {
        simd_index::compute_ru_and_viol_mask(
            &self.ru0,
            &self.ru_t,
            &self.is_eq,
            th,
            self.m,
            self.m_pad,
            self.m_pad8,
            ru_out,
            ru_f_out,
            viol_loose,
            viol_strict,
            tier,
        );
        if !self.well_conditioned_ru {
            *viol_loose = [!0u64; 2];
            *viol_strict = [0u64; 2];
        }
    }

    /// Reconstruct full length-`m` dual vector from inequality multipliers `lam_w[..k]`.
    #[inline]
    pub fn fill_full_lambda_from_schur(
        &self,
        theta: &[f64],
        act: &[u32],
        lam_w: &[f64],
        lam_full: &mut [f64],
    ) {
        lam_full[..self.m].fill(0.0);
        for (i, &c) in act.iter().enumerate() {
            lam_full[c as usize] = lam_w[i];
        }
        for e in 0..self.n_eq {
            let mut le = self.lame0[e];
            for (d, &td) in theta.iter().enumerate() {
                le = fmadd(self.lame[e * self.p + d], td, le);
            }
            for (i, &c) in act.iter().enumerate() {
                le = fmadd(
                    -self.me_inv_ae_hinv_at[e * self.m + (c as usize)],
                    lam_w[i],
                    le,
                );
            }
            lam_full[self.raw.eq[e] as usize] = le;
        }
    }

    /// Shared strict-lower-triangular `LDL^T` factorization (`l` is written/read ONLY for `j < i`,
    /// preserving the zero-memset `QueryKktCache::ldlt_l` contract) + optional forward solve `L y = -ru_W`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn factor_ldlt_f64_inner(
        &self,
        act: &[u32],
        ru: Option<&[f64]>,
        l: &mut [f64],
        d_inv: &mut [f64],
        v: &mut [f64],
        y: &mut [f64],
        v_inv: &mut [f64],
    ) -> Result<(f64, f64, f64), bool> {
        let k = act.len();
        let mut min_d = f64::INFINITY;
        let mut max_m_diag = 0.0f64;
        let mut l_inv_ub = 1.0f64;

        for i in 0..k {
            let ai = act[i] as usize;
            let mi = &self.m_mat[ai * self.m_pad..(ai + 1) * self.m_pad];
            let m_diag = mi[ai];
            let mut s_diag = m_diag;
            let mut vi = 1.0f64;
            for j in 0..i {
                let mut s = mi[act[j] as usize];
                for t in 0..j {
                    s = fmadd(-l[j * k + t], v[t], s);
                }
                v[j] = s;
                let lij = s * d_inv[j];
                l[i * k + j] = lij;
                s_diag = fmadd(-lij, s, s_diag);
                vi = fmadd(lij.abs(), v_inv[j], vi);
            }
            v_inv[i] = vi;
            if !vi.is_finite() {
                l_inv_ub = f64::INFINITY;
            } else if l_inv_ub.is_finite() && vi > l_inv_ub {
                l_inv_ub = vi;
            }
            if !(s_diag > 1e-13
                && s_diag.is_finite()
                && m_diag > 0.0
                && m_diag.is_finite()
                && l_inv_ub.is_finite())
            {
                return Err(true);
            }
            min_d = min_d.min(s_diag);
            max_m_diag = max_m_diag.max(m_diag);
            d_inv[i] = 1.0 / s_diag;
            if let Some(ru_s) = ru {
                let mut sy = -ru_s[ai];
                for j in 0..i {
                    sy = fmadd(-l[i * k + j], y[j], sy);
                }
                y[i] = sy;
            }
        }
        let cond_raw = (min_d / max_m_diag) / (l_inv_ub * l_inv_ub);
        let cond_ratio = if cond_raw.is_finite() { cond_raw } else { 0.0 };
        let inv_raw = (k as f64) * (l_inv_ub * l_inv_ub) / min_d.max(1e-13);
        let inv_norm_ub = if inv_raw.is_finite() {
            inv_raw
        } else {
            f64::INFINITY
        };
        Ok((cond_ratio, min_d, inv_norm_ub))
    }

    /// Deduplicated `LDL^T` solve core with optional 3-state offline BF16 Banach pre-certification.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn solve_ldlt_f64_core(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        l: &mut [f64],
        d_inv: &mut [f64],
        v: &mut [f64],
        y: &mut [f64],
        v_inv: &mut [f64],
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        let k = act.len();
        let (mut cond_ratio, min_d, mut inv_norm_ub) =
            self.factor_ldlt_f64_inner(act, Some(ru), l, d_inv, v, y, v_inv)?;
        if k <= 32 {
            match precert {
                Some(CompactActiveSets::BANACH_BF16_UNCERTIFIED) => {
                    // Offline Banach certification already failed: fail closed to force saddle
                    // escalation without spending an online `O(k^3)` retry.
                    cond_ratio = 0.0;
                    inv_norm_ub = f64::INFINITY;
                }
                Some(packed) if packed != CompactActiveSets::BANACH_BF16_NOT_COMPUTED => {
                    if let Some((b_cr, b_inv)) = CompactActiveSets::decode_ldlt_banach_bf16(packed)
                    {
                        cond_ratio = b_cr;
                        inv_norm_ub = inv_norm_ub.min(b_inv);
                    } else if cond_ratio < 1e-4 {
                        if let Some((b_cr, b_inv)) =
                            banach_certify_ldlt_bounds(&self.m_mat, self.m_pad, act, l, &d_inv[..k])
                        {
                            cond_ratio = b_cr;
                            inv_norm_ub = inv_norm_ub.min(b_inv);
                        }
                    }
                }
                _ => {
                    if cond_ratio < 1e-4 {
                        if let Some((b_cr, b_inv)) =
                            banach_certify_ldlt_bounds(&self.m_mat, self.m_pad, act, l, &d_inv[..k])
                        {
                            cond_ratio = b_cr;
                            inv_norm_ub = inv_norm_ub.min(b_inv);
                        }
                    }
                }
            }
        }
        let mut max_lam = 1.0f64;
        let mut min_lam = 0.0f64;
        for i in (0..k).rev() {
            let mut s = y[i] * d_inv[i];
            for t in (i + 1)..k {
                s = fmadd(-l[t * k + i], lam_out[t], s);
            }
            lam_out[i] = s;
            if !s.is_finite() {
                return Err(true);
            }
            let a = s.abs();
            if a > max_lam {
                max_lam = a;
            }
            if s < min_lam {
                min_lam = s;
            }
        }
        Ok((min_lam, max_lam, cond_ratio, min_d, inv_norm_ub))
    }

    /// Zero-memset cached `LDL^T` solve of `M_{WW} lam = -ru_W` reusing `cache.ldlt_l`.
    pub fn solve_ldlt_f64_cached(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        cache: &mut QueryKktCache,
    ) -> Result<(f64, f64, f64), bool> {
        self.solve_ldlt_f64_cached_with_min_d(act, ru, lam_out, cache)
            .map(|(mn, mx, cr, _, _)| (mn, mx, cr))
    }

    #[inline]
    pub(super) fn solve_ldlt_f64_cached_with_min_d(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        cache: &mut QueryKktCache,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        self.solve_ldlt_f64_cached_with_precert(act, ru, lam_out, cache, None)
    }

    /// Zero-memset cached `LDL^T` solve borrowing `&mut cache.ldlt_l[..k * k]` directly
    /// (NO stack `l_stack` array, preventing LLVM from emitting an 8 KiB stack memset!).
    pub(super) fn solve_ldlt_f64_cached_with_precert(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        cache: &mut QueryKktCache,
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        let k = act.len();
        if k == 0 {
            return Ok((0.0, 1.0, 1.0, 1.0, 0.0));
        }
        if k > 32 {
            return self.solve_ldlt_f64_heap_with_precert(act, ru, lam_out, precert);
        }
        if cache.ldlt_l.len() < k * k {
            cache.ldlt_l.resize(32 * 32, 0.0);
        }
        let mut d_inv = [0.0f64; 32];
        let mut v = [0.0f64; 32];
        let mut y = [0.0f64; 32];
        let mut v_inv = [0.0f64; 32];
        self.solve_ldlt_f64_core(
            act,
            ru,
            lam_out,
            &mut cache.ldlt_l[..k * k],
            &mut d_inv[..k],
            &mut v[..k],
            &mut y[..k],
            &mut v_inv[..k],
            precert,
        )
    }

    /// Exact `LDL^T` solve of `M_{WW} lam = -ru_W` in `f64` with condition ratio reporting.
    pub fn solve_ldlt_f64(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
    ) -> Result<(f64, f64, f64), bool> {
        self.solve_ldlt_f64_with_min_d(act, ru, lam_out)
            .map(|(mn, mx, cr, _, _)| (mn, mx, cr))
    }

    #[inline]
    pub(super) fn solve_ldlt_f64_with_min_d(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        self.solve_ldlt_f64_with_precert(act, ru, lam_out, None)
    }

    /// Stack/heap scratch allocator for uncached `LDL^T` helpers (never called by cached path!).
    #[inline(always)]
    fn with_uncached_ldlt_scratch<R>(
        k: usize,
        f: impl FnOnce(&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64]) -> R,
    ) -> R {
        if k <= 32 {
            let mut l_stack = [0.0f64; 32 * 32];
            let mut d_inv_stack = [0.0f64; 32];
            let mut v_stack = [0.0f64; 32];
            let mut y_stack = [0.0f64; 32];
            let mut v_inv_stack = [0.0f64; 32];
            f(
                &mut l_stack[..k * k],
                &mut d_inv_stack[..k],
                &mut v_stack[..k],
                &mut y_stack[..k],
                &mut v_inv_stack[..k],
            )
        } else {
            let mut l_heap = vec![0.0f64; k * k];
            let mut d_inv_heap = vec![0.0f64; k];
            let mut v_heap = vec![0.0f64; k];
            let mut y_heap = vec![0.0f64; k];
            let mut v_inv_heap = vec![0.0f64; k];
            f(
                &mut l_heap,
                &mut d_inv_heap,
                &mut v_heap,
                &mut y_heap,
                &mut v_inv_heap,
            )
        }
    }

    #[cold]
    #[inline(never)]
    fn solve_ldlt_f64_heap_with_precert(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        let k = act.len();
        let mut l_heap = vec![0.0f64; k * k];
        let mut d_inv_heap = vec![0.0f64; k];
        let mut v_heap = vec![0.0f64; k];
        let mut y_heap = vec![0.0f64; k];
        let mut v_inv_heap = vec![0.0f64; k];
        self.solve_ldlt_f64_core(
            act,
            ru,
            lam_out,
            &mut l_heap,
            &mut d_inv_heap,
            &mut v_heap,
            &mut y_heap,
            &mut v_inv_heap,
            precert,
        )
    }

    pub(super) fn solve_ldlt_f64_with_precert(
        &self,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        let k = act.len();
        if k == 0 {
            return Ok((0.0, 1.0, 1.0, 1.0, 0.0));
        }
        Self::with_uncached_ldlt_scratch(k, |l, d_inv, v, y, v_inv| {
            self.solve_ldlt_f64_core(act, ru, lam_out, l, d_inv, v, y, v_inv, precert)
        })
    }

    /// Single-pass offline `LDL^T` for [`super::audit_polish::RawLawAudit`]: performs ONE
    /// factorization (plus optional back-substitution when `ru.is_some()`), triggers Banach
    /// certification at most once when `precert_banach && k <= 32 && cond_raw < 2e-4` (or at
    /// `cond_raw < 1e-4` when `!precert_banach`), and returns `(cond_ratio, packed_bf16, triggered)`.
    pub(super) fn solve_ldlt_f64_for_audit(
        &self,
        act: &[u32],
        ru: Option<&[f64]>,
        lam_out: &mut [f64],
        precert_banach: bool,
    ) -> Result<(f64, u32, bool), bool> {
        let k = act.len();
        if k == 0 {
            return Ok((1.0, CompactActiveSets::BANACH_BF16_NOT_COMPUTED, false));
        }
        Self::with_uncached_ldlt_scratch(k, |l, d_inv, v, y, v_inv| {
            let (cond_raw, _min_d, _inv_raw) =
                self.factor_ldlt_f64_inner(act, ru, l, d_inv, v, y, v_inv)?;

            let mut cond_ratio = cond_raw;
            let mut packed = CompactActiveSets::BANACH_BF16_NOT_COMPUTED;
            let mut triggered = false;
            if k <= 32 {
                if precert_banach {
                    if cond_raw < 2e-4 {
                        triggered = true;
                        if let Some((b_cr, b_inv)) =
                            banach_certify_ldlt_bounds(&self.m_mat, self.m_pad, act, l, &d_inv[..k])
                        {
                            cond_ratio = b_cr;
                            packed = CompactActiveSets::encode_ldlt_banach_bf16(b_cr, b_inv);
                        } else {
                            packed = CompactActiveSets::BANACH_BF16_UNCERTIFIED;
                        }
                    }
                } else if cond_raw < 1e-4 {
                    if let Some((b_cr, _b_inv)) =
                        banach_certify_ldlt_bounds(&self.m_mat, self.m_pad, act, l, &d_inv[..k])
                    {
                        cond_ratio = b_cr;
                    }
                }
            }

            if ru.is_some() {
                for i in (0..k).rev() {
                    let mut s = y[i] * d_inv[i];
                    for t in (i + 1)..k {
                        s = fmadd(-l[t * k + i], lam_out[t], s);
                    }
                    lam_out[i] = s;
                    if !s.is_finite() {
                        return Err(true);
                    }
                }
            }
            Ok((cond_ratio, packed, triggered))
        })
    }

    pub(super) fn prefilter_kkt_f32(&self, act: &[u32], ru_f: &[f32], tier: CpuTier) -> bool {
        let k = act.len();
        let mut l = [0.0f32; 32 * 32];
        let mut d_inv = [0.0f32; 32];
        let mut v = [0.0f32; 32];
        let mut y = [0.0f32; 32];
        let mut v_inv = [0.0f32; 32];
        let mut lam = [0.0f32; 32];
        if k == 0 || k > 32 {
            return true;
        }
        let mut min_d = f32::INFINITY;
        let mut max_m_diag = 0.0f32;
        let mut l_inv_ub = 1.0f32;
        let mut max_abs_ru_f32 = 0.0f32;
        for i in 0..k {
            let ai = act[i] as usize;
            let mi = &self.m_f32_pad8[ai * self.m_pad8..(ai + 1) * self.m_pad8];
            let m_diag = mi[ai];
            if !(m_diag > 0.0f32 && m_diag.is_finite()) {
                return true;
            }
            if m_diag > max_m_diag {
                max_m_diag = m_diag;
            }
            let mut s_diag = m_diag;
            let mut vi = 1.0f32;
            for j in 0..i {
                let mut s = mi[act[j] as usize];
                for t in 0..j {
                    s -= l[j * k + t] * v[t];
                }
                v[j] = s;
                let lij = s * d_inv[j];
                l[i * k + j] = lij;
                s_diag -= lij * s;
                vi += lij.abs() * v_inv[j];
            }
            v_inv[i] = vi;
            if !vi.is_finite() {
                return true;
            }
            if vi > l_inv_ub {
                l_inv_ub = vi;
            }
            if !(s_diag > 1e-6f32
                && s_diag > 2e-3f32 * max_m_diag
                && l_inv_ub <= 16.0f32
                && s_diag.is_finite())
            {
                return true; // let exact f64 handle near-singular / ill-conditioned systems
            }
            if s_diag < min_d {
                min_d = s_diag;
            }
            d_inv[i] = 1.0f32 / s_diag;
            let rai = ru_f[ai].abs();
            if !rai.is_finite() {
                max_abs_ru_f32 = f32::INFINITY;
            } else if rai > max_abs_ru_f32 {
                max_abs_ru_f32 = rai;
            }
            let mut sy = -ru_f[ai];
            for j in 0..i {
                sy -= l[i * k + j] * y[j];
            }
            y[i] = sy;
        }
        let cond_f32 = (min_d / max_m_diag) / (l_inv_ub * l_inv_ub);
        if !(cond_f32 > 2e-3f32
            && cond_f32.is_finite()
            && min_d > 1e-6f32
            && l_inv_ub <= 16.0f32
            && min_d.is_finite()
            && max_m_diag.is_finite()
            && l_inv_ub.is_finite())
        {
            return true;
        }
        let mut max_lam = 1.0f32;
        for i in (0..k).rev() {
            let mut s = y[i] * d_inv[i];
            for t in (i + 1)..k {
                s -= l[t * k + i] * lam[t];
            }
            if !s.is_finite() {
                return true;
            }
            lam[i] = s;
            max_lam = max_lam.max(s.abs());
        }
        for &lv in &lam[..k] {
            if lv < -2e-2f32 * max_lam {
                return false;
            }
        }
        let max_ru_est_f32 = self.max_ru_est as f32;
        let max_ru_f32 = if max_abs_ru_f32.is_finite() && max_ru_est_f32.is_finite() {
            max_abs_ru_f32.max(max_ru_est_f32)
        } else {
            f32::INFINITY
        };
        let inv_norm_ub_f32 = (k as f32) * l_inv_ub * l_inv_ub / min_d;
        let lam_err_ub_raw =
            8.0f32 * ((k + 2) as f32) * f32::EPSILON * ((k as f32) / cond_f32) * max_lam
                + 1e-5f32 * inv_norm_ub_f32 * (1.0f32 + max_ru_f32);
        let lam_err_ub_f32 = if lam_err_ub_raw.is_finite() && lam_err_ub_raw >= 0.0 {
            lam_err_ub_raw
        } else {
            f32::INFINITY
        };
        let m_form_err_scale_f32 = self.m_form_err_scale_f32(act, &lam[..k]);
        simd_index::schur_primal_screen_f32(
            ru_f,
            &self.m_f32_pad8,
            self.m_pad8,
            act,
            &lam[..k],
            lam_err_ub_f32,
            m_form_err_scale_f32,
            &self.a_row_l1_f32,
            tier,
        )
    }

    #[inline]
    pub(crate) fn fill_saddle_kkt(&self, w_rows: &[usize], kmat: &mut [f64]) {
        let n = self.n;
        let d = n + w_rows.len();
        kmat[..d * d].fill(0.0);
        for i in 0..n {
            for j in 0..n {
                kmat[i * d + j] = self.raw.h_sym(i, j);
            }
        }
        for (a, &row) in w_rows.iter().enumerate() {
            let a_row = &self.raw.a[row * n..(row + 1) * n];
            for j in 0..n {
                kmat[(n + a) * d + j] = a_row[j];
                kmat[j * d + (n + a)] = a_row[j];
            }
        }
    }

    /// Exact deterministic saddle-point KKT solve `[H, A_W^T; A_W, 0] [z; lam_W] = [-c; b_W]`
    /// with pivoted LU + 2-step 106-bit EFT-IR (falling back to `RowEquilibratedKktSolver` on
    /// near-singular pivots).
    pub fn solve_saddle_exact(
        &self,
        theta: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        mut lam_ineq_out: Option<&mut [f64]>,
        mut lam_full_out: Option<&mut [f64]>,
    ) -> bool {
        let (n, m, p, n_eq) = (self.n, self.m, self.p, self.n_eq);
        let k = act.len();
        let ka = n_eq + k;
        let d = n + ka;
        let mut w_stack = [0usize; 48];
        let mut w_heap = Vec::new();
        let all_w: &[usize] = if ka <= 48 {
            for e in 0..n_eq {
                w_stack[e] = self.raw.eq[e] as usize;
            }
            for i in 0..k {
                w_stack[n_eq + i] = act[i] as usize;
            }
            &w_stack[..ka]
        } else {
            w_heap.reserve(ka);
            w_heap.extend(self.raw.eq.iter().map(|&e| e as usize));
            w_heap.extend(act.iter().map(|&c| c as usize));
            &w_heap
        };

        let mut kmat_stack = [0.0f64; 48 * 48];
        let mut rhs_stack = [0.0f64; 48];
        let mut sol_stack = [0.0f64; 48];
        let mut kmat_heap = Vec::new();
        let mut rhs_heap = Vec::new();
        let mut sol_heap = Vec::new();
        let (kmat, rhs, sol): (&mut [f64], &mut [f64], &mut [f64]) = if d <= 48 {
            (
                &mut kmat_stack[..d * d],
                &mut rhs_stack[..d],
                &mut sol_stack[..d],
            )
        } else {
            kmat_heap.resize(d * d, 0.0);
            rhs_heap.resize(d, 0.0);
            sol_heap.resize(d, 0.0);
            (&mut kmat_heap, &mut rhs_heap, &mut sol_heap)
        };
        self.fill_saddle_kkt(all_w, kmat);
        for i in 0..n {
            rhs[i] = -eft_affine_eval(self.raw.f[i], &self.raw.f_th[i * p..(i + 1) * p], theta);
        }
        for (a, &row) in all_w.iter().enumerate() {
            rhs[n + a] = eft_affine_eval(
                self.raw.b[row],
                &self.raw.b_th[row * p..(row + 1) * p],
                theta,
            );
        }

        let mut solved = solve_linear_pivoted_ir(kmat, rhs, d, sol);
        if !solved {
            if let Ok(eq_kkt) = RowEquilibratedKktSolver::factor(kmat, d) {
                if matches!(eq_kkt.solve_with_eft_ir(rhs, sol, 4), Ok(res) if res.converged)
                    && sol.iter().all(|v| v.is_finite())
                {
                    solved = true;
                }
            }
        }
        if !solved {
            return false;
        }
        z_out[..n].copy_from_slice(&sol[..n]);
        if let Some(ref mut li) = lam_ineq_out {
            for i in 0..k {
                li[i] = sol[n + n_eq + i];
            }
        }
        if let Some(ref mut lf) = lam_full_out {
            lf[..m].fill(0.0);
            for (a, &row) in all_w.iter().enumerate() {
                lf[row] = sol[n + a];
            }
        }
        true
    }

    /// Directly solve all `p + 1` columns `[F, g]` of the primal affine law `z*(theta) = F theta + g`
    /// from ONE single saddle factorization of `[H, A_W^T; A_W, 0]` (zero finite-difference subtraction!).
    pub fn solve_saddle_law_direct(&self, act: &[u32]) -> Option<Vec<f64>> {
        let mut all_w = Vec::with_capacity(self.n_eq + act.len());
        all_w.extend(self.raw.eq.iter().map(|&e| e as usize));
        all_w.extend(act.iter().map(|&c| c as usize));
        solve_kkt_affine_law_eft_ir(&self.raw, &all_w, false).map(|(fg, _)| fg)
    }
}
