//! Problem-level immutable KKT precomputation, whitening error certificates, and equality nullspace bounds.
//!
//! # Architectural Boundary
//! Pure numerical leaf module depending exclusively on `empqp-core`. Precomputes startup-certified
//! whitening inverse/forward error tables ([`WhitenErrorPrecomp`]), equality-elimination bounds
//! ([`EqPrecomp`]), and unit-normalized constraint tables ([`ProblemKktPrecomp`]) shared read-only
//! across all worker threads via `Arc`.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_prod, two_sum};
use empqp_core::linalg::{pivoted_qr, PivotedQr};
use empqp_core::problem::NormalizedProblem;

#[inline]
pub(crate) fn is_h_red_diag(prob: &NormalizedProblem<'_>) -> bool {
    let n = prob.n_red;
    for i in 0..n {
        for j in 0..i {
            if prob.h_red[i * n + j] != 0.0 {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
pub(crate) fn max_fail_closed(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a.max(b)
    } else {
        f64::INFINITY
    }
}

#[inline(always)]
pub(crate) fn pos_fail_closed(x: f64) -> f64 {
    if x.is_finite() {
        x.max(0.0)
    } else {
        f64::INFINITY
    }
}

#[inline]
pub(crate) fn overflow_safe_l2(row: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &v in row {
        let av = v.abs();
        if av.is_nan() || av > max_abs {
            max_abs = av;
        }
    }
    if max_abs > 0.0 && max_abs.is_finite() {
        let sum_sq = row.iter().fold(0.0f64, |acc, &v| {
            let s = v / max_abs;
            fmadd(s, s, acc)
        });
        max_abs * sum_sq.sqrt()
    } else {
        max_abs
    }
}

#[inline(always)]
pub(crate) fn higham_gamma_kkt(steps: usize) -> f64 {
    let nu = (steps as f64) * (0.5 * f64::EPSILON);
    if nu >= 0.5 {
        f64::INFINITY
    } else {
        nu / (1.0 - nu)
    }
}

#[inline(always)]
fn is_exact_normal_pow2(s: f64) -> bool {
    let bits = s.to_bits();
    let exp = (bits >> 52) & 0x7FF;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    // Positive normal power of 2 well away from underflow/overflow (`2^-500 ..= 2^500`).
    s > 0.0 && mant == 0 && (523..=1523).contains(&exp)
}

/// Compute 106-bit compensated residual `r_hat = fl(b - a . x)` together with a certified
/// Higham/Ogita-Rump-Oishi upper bound `err >= |r_hat - (b - a^T x)|`.
#[inline]
pub(crate) fn eft_residual_with_err(b: f64, a: &[f64], x: &[f64]) -> (f64, f64) {
    let n = a.len();
    debug_assert_eq!(n, x.len());
    if !b.is_finite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let mut abs_dot = 0.0f64;
    let mut any_nonzero_prod = false;
    let mut any_subnorm = b != 0.0 && b.abs() < 1e-290;
    for i in 0..n {
        let ai = a[i];
        let xi = x[i];
        if !ai.is_finite() || !xi.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if ai != 0.0 && xi != 0.0 {
            any_nonzero_prod = true;
            let prod = (ai * xi).abs();
            if prod < 1e-290 {
                any_subnorm = true;
            }
            abs_dot += prod;
        }
    }
    if !any_nonzero_prod {
        return (b, 0.0);
    }
    let (dot_hi, dot_lo) = eft_dot(a, x);
    let (s_hi, s_lo) = two_sum(b, -dot_hi);
    let r_hat = s_hi + (s_lo - dot_lo);
    let u = 0.5 * f64::EPSILON;
    let g = higham_gamma_kkt(2 * n + 8);
    let subnorm_pad = if any_subnorm {
        ((n + 4) as f64) * 1e-300
    } else {
        0.0
    };
    let err = 2.0 * u * r_hat.abs() + (2.0 * u * u) * b.abs() + (g * g) * abs_dot + subnorm_pad;
    if r_hat.is_finite() && err.is_finite() {
        (r_hat, err)
    } else {
        (f64::INFINITY, f64::INFINITY)
    }
}

/// Certified upper bound on `||L_H^{-1} r||_2` for a signed 106-bit residual vector `r = r_hat + delta`
/// (`|delta_j| <= r_err[j]`), using exact lower-triangular `inv_lh_lower` (`X_hat`) plus the Neumann
/// remainder `inv_lh_fro * inv_lh_rho * |||r_hat| + r_err||_2`.
#[allow(clippy::too_many_arguments)]
fn bound_inv_lh_signed(
    inv_lh_lower: &[f64],
    inv_lh_fro: f64,
    inv_lh_rho: f64,
    n: usize,
    r_hat: &[f64],
    r_err: &[f64],
    y_ub: &mut [f64],
    r_ub: &mut [f64],
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if inv_lh_lower.len() != n * n
        || !inv_lh_fro.is_finite()
        || inv_lh_fro < 0.0
        || !inv_lh_rho.is_finite()
        || inv_lh_rho < 0.0
        || inv_lh_rho >= 0.5
    {
        return f64::INFINITY;
    }
    let mut r_all_zero = true;
    for j in 0..n {
        let rh = r_hat[j];
        let re = r_err[j];
        if !rh.is_finite() || !re.is_finite() || re < 0.0 {
            return f64::INFINITY;
        }
        let ub = rh.abs() + re;
        if !ub.is_finite() {
            return f64::INFINITY;
        }
        if ub > 0.0 {
            r_all_zero = false;
        }
        r_ub[j] = ub;
    }
    if r_all_zero {
        return 0.0;
    }
    let r_l2 = overflow_safe_l2(&r_ub[..n]) * (1.0 + higham_gamma_kkt(n + 4));
    let op_bnd = inv_lh_fro * r_l2;
    if !r_l2.is_finite() || !op_bnd.is_finite() {
        return f64::INFINITY;
    }

    let u = 0.5 * f64::EPSILON;
    let g_eft = higham_gamma_kkt(2 * n + 8);
    let g_eft2 = g_eft * g_eft;
    let g_n2 = higham_gamma_kkt(n + 2);
    let subnorm_row = ((2 * n + 4) as f64) * 1e-300;
    for i in 0..n {
        let x_row = &inv_lh_lower[i * n..=i * n + i];
        let (yh, yl) = eft_dot(x_row, &r_hat[..=i]);
        let yi = yh + yl;
        let mut abs_xr = 0.0f64;
        let mut abs_xe = 0.0f64;
        for j in 0..=i {
            let ax = x_row[j].abs();
            abs_xr = fmadd(ax, r_hat[j].abs(), abs_xr);
            abs_xe = fmadd(ax, r_err[j], abs_xe);
        }
        let y_i_ub =
            yi.abs() * (1.0 + 2.0 * u) + g_eft2 * abs_xr + (1.0 + g_n2) * abs_xe + subnorm_row;
        if !y_i_ub.is_finite() {
            return op_bnd;
        }
        y_ub[i] = y_i_ub;
    }
    let y_l2 = overflow_safe_l2(&y_ub[..n]) * (1.0 + higham_gamma_kkt(n + 8));
    let neumann_rem = inv_lh_fro * inv_lh_rho * r_l2;
    let combined = (y_l2 + neumann_rem) * (1.0 + 4.0 * u);
    if combined.is_finite() {
        combined.min(op_bnd)
    } else {
        op_bnd
    }
}

/// Certified startup-measured whitening error bounds for dense Hessians (`!h_red_is_diag`).
#[derive(Clone, Debug)]
pub(crate) struct WhitenErrorPrecomp {
    /// True iff all startup residual measurements are finite, `inv_lh_rho < 0.5`, and errors `< 0.1`.
    pub(crate) valid: bool,
    /// Certified spectral-norm upper bound `||L_H^{-1} (H_red - L_H L_H^T) L_H^{-T}||_2 <= eps_h`.
    pub(crate) eps_h: f64,
    /// Certified Neumann perturbation `eta_h >= ||(I + E_H)^{-1} - I||_2 = eps_h / (1 - eps_h)`.
    pub(crate) eta_h: f64,
    /// Certified max unit-row whitening error `max_i ||L_H^{-1} a_i^T / s_i - a_{u,unit,i}||_2 <= eps_au_max`.
    pub(crate) eps_au_max: f64,
    /// Certified per-row unit whitening error `eps_au_row[i]`.
    pub(crate) eps_au_row: Vec<f64>,
    /// Certified constant shift error `||L_H^{-1} (-f_red) - u_shift_c||_2 <= eps_u_c`.
    pub(crate) eps_u_c: f64,
    /// Certified parametric shift Frobenius error `||L_H^{-1} (-F_th_red) - u_shift_th||_F <= eps_u_th_fro`.
    pub(crate) eps_u_th_fro: f64,
    /// Certified parametric shift column-sum error `sum_t ||L_H^{-1} (-F_th_red[:,t]) - u_shift_th[:,t]||_2`.
    pub(crate) eps_u_th_col_sum: f64,
    /// Certified max formation error `max_i |w_const[i] - (b_ineq[i] - a_u[i] . u_c)|`.
    pub(crate) max_w_const_form_err: f64,
    /// Certified max parametric formation L2 error `max_i ||w_th[i,:] - (b_th_ineq[i,:] - a_u[i] . u_th)||_2`.
    pub(crate) max_w_th_form_err_l2: f64,
    /// Certified pure-whitening entrywise Gram perturbation (excluding 53-bit `dot` rounding).
    pub(crate) eps_whiten_gram: f64,
    /// Certified entrywise Gram perturbation `|G_true[i,j] - G_hat[i,j]| <= eps_gram`.
    pub(crate) eps_gram: f64,
    /// Certified unit-RHS perturbation `|w_unit_true[i](theta) - w_unit_hat[i](theta)| <= eps_rhs * w_input_scale[i]`.
    pub(crate) eps_rhs: f64,
    /// Unified conservative dimensionless whitening constant `c_w_eff = max(eps_gram, eps_rhs, dim_fac * eps)`.
    pub(crate) c_w_eff: f64,
    /// Equivalent effective whitening scale `sqrt(c_w_eff / (dim_fac * eps)).max(1.0)`.
    pub(crate) whiten_cond_eff: f64,
    /// Certified Neumann spectral bound `rho = gamma_{n+2} * M_L * M_X_hat < 0.5` for `inv_lh_lower`.
    pub(crate) inv_lh_rho: f64,
}

impl WhitenErrorPrecomp {
    pub(crate) fn invalid() -> Self {
        Self {
            valid: false,
            eps_h: f64::INFINITY,
            eta_h: f64::INFINITY,
            eps_au_max: f64::INFINITY,
            eps_au_row: Vec::new(),
            eps_u_c: f64::INFINITY,
            eps_u_th_fro: f64::INFINITY,
            eps_u_th_col_sum: f64::INFINITY,
            max_w_const_form_err: f64::INFINITY,
            max_w_th_form_err_l2: f64::INFINITY,
            eps_whiten_gram: f64::INFINITY,
            eps_gram: f64::INFINITY,
            eps_rhs: f64::INFINITY,
            c_w_eff: f64::INFINITY,
            whiten_cond_eff: f64::INFINITY,
            inv_lh_rho: f64::INFINITY,
        }
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.eps_au_row.capacity() * 8
    }

    #[allow(clippy::too_many_arguments)]
    fn compute(
        prob: &NormalizedProblem<'_>,
        h_red_is_diag: bool,
        tier1_a_u_valid: bool,
        a_u_norms: &[f64],
        a_ineq_norms: &[f64],
        w_input_scale: &[f64],
        u_shift_mag: f64,
        inv_lh_fro: f64,
        inv_lh_lower: &[f64],
        inv_lh_rho: f64,
        inv_lh_m_x_hat: f64,
        exact_zero_center: bool,
        col_is_pow2: &[bool],
        u_raw_fc_shift_err_l2: f64,
        u_fth_col_errs: &[f64],
    ) -> Self {
        let (n, m, p) = (prob.n_red, prob.m_ineq, prob.p_eff);
        if h_red_is_diag
            || !tier1_a_u_valid
            || n == 0
            || !inv_lh_fro.is_finite()
            || !(inv_lh_fro > 0.0)
            || !inv_lh_rho.is_finite()
            || inv_lh_rho < 0.0
            || inv_lh_rho >= 0.5
            || !inv_lh_m_x_hat.is_finite()
            || inv_lh_m_x_hat < 0.0
            || inv_lh_lower.len() != n * n
            || a_u_norms.len() != m
            || a_ineq_norms.len() != m
            || w_input_scale.len() != m
        {
            return Self::invalid();
        }
        let (Some(lh), Some(a_u), Some(w_const), Some(w_th), Some(u_c), Some(u_th)) = (
            prob.l_h.as_deref(),
            prob.a_u.as_deref(),
            prob.w_const.as_deref(),
            prob.w_th.as_deref(),
            prob.u_shift_c.as_deref(),
            prob.u_shift_th.as_deref(),
        ) else {
            return Self::invalid();
        };
        if lh.len() != n * n
            || prob.h_red.len() != n * n
            || a_u.len() != m * n
            || w_const.len() != m
            || w_th.len() != m * p
            || u_c.len() != n
            || u_th.len() != n * p
        {
            return Self::invalid();
        }

        let u = 0.5 * f64::EPSILON;

        // 1. Cholesky metric residual Delta_H = H_red - L_H L_H^T -> certified ||E_H||_2 <= ||E_H||_F <= eps_h.
        let mut r_h = vec![0.0f64; n * n];
        let mut e_h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let hij_a = prob.h_red[i * n + j];
                let hij_b = prob.h_red[j * n + i];
                let (h_sym, asym_err) = if hij_a == hij_b {
                    (hij_a, 0.0)
                } else {
                    let s = 0.5 * (hij_a + hij_b);
                    (s, 0.5 * (hij_a - hij_b).abs() + u * s.abs())
                };
                let (r_ij, err_ij) =
                    eft_residual_with_err(h_sym, &lh[i * n..=i * n + j], &lh[j * n..=j * n + j]);
                let e_ij = err_ij + asym_err;
                if !r_ij.is_finite() || !e_ij.is_finite() {
                    return Self::invalid();
                }
                r_h[i * n + j] = r_ij;
                r_h[j * n + i] = r_ij;
                e_h[i * n + j] = e_ij;
                e_h[j * n + i] = e_ij;
            }
        }
        let mut t_mat = vec![0.0f64; n * n];
        for i in 0..n {
            let x_row = &inv_lh_lower[i * n..=i * n + i];
            for j in 0..n {
                let mut s = 0.0f64;
                for c in 0..=i {
                    s = fmadd(x_row[c], r_h[c * n + j], s);
                }
                if !s.is_finite() {
                    return Self::invalid();
                }
                t_mat[i * n + j] = s;
            }
        }
        let mut e_mat = vec![0.0f64; n * n];
        for i in 0..n {
            let t_row = &t_mat[i * n..(i + 1) * n];
            for j in 0..n {
                let x_row_j = &inv_lh_lower[j * n..=j * n + j];
                let mut s = 0.0f64;
                for c in 0..=j {
                    s = fmadd(t_row[c], x_row_j[c], s);
                }
                if !s.is_finite() {
                    return Self::invalid();
                }
                e_mat[i * n + j] = s;
            }
        }
        let pad_n2 = 1.0 + higham_gamma_kkt(n * n + 4);
        let e_mat_fro = overflow_safe_l2(&e_mat) * pad_n2;
        let t_mat_fro = overflow_safe_l2(&t_mat) * pad_n2;
        let r_h_fro = overflow_safe_l2(&r_h) * pad_n2;
        let e_h_fro = overflow_safe_l2(&e_h) * pad_n2;
        let g_n = higham_gamma_kkt(n + 2);
        let neumann_factor = inv_lh_rho * (2.0 - inv_lh_rho);
        let subnorm_h =
            ((n * n) as f64) * 1e-300 * (1.0 + inv_lh_m_x_hat + inv_lh_m_x_hat * inv_lh_m_x_hat);
        let eps_h = (e_mat_fro
            + g_n * inv_lh_m_x_hat * t_mat_fro
            + g_n * (inv_lh_m_x_hat * inv_lh_m_x_hat) * r_h_fro
            + (inv_lh_fro * inv_lh_fro) * (e_h_fro + neumann_factor * r_h_fro)
            + subnorm_h)
            * (1.0 + 8.0 * u);
        if !eps_h.is_finite() || eps_h < 0.0 || eps_h >= 0.1 {
            return Self::invalid();
        }
        let eta_h = (eps_h / (1.0 - eps_h)) * (1.0 + 4.0 * u);
        if !eta_h.is_finite() {
            return Self::invalid();
        }

        // 2. Per-row whitening residuals r_{A,i} = a_ineq[i]^T - L_H a_u[i]^T.
        let mut r_hat = vec![0.0f64; n];
        let mut r_err = vec![0.0f64; n];
        let mut y_ub = vec![0.0f64; n];
        let mut r_ub = vec![0.0f64; n];
        let mut eps_au_row = vec![0.0f64; m];
        let mut eps_au_max = 0.0f64;
        for i in 0..m {
            let s_i = a_u_norms[i];
            if s_i == 0.0 {
                if a_ineq_norms[i] != 0.0 {
                    return Self::invalid();
                }
                continue;
            }
            if !s_i.is_finite() || s_i < 0.0 {
                return Self::invalid();
            }
            let a_row = &prob.a_ineq[i * n..(i + 1) * n];
            let au_row = &a_u[i * n..(i + 1) * n];
            for d in 0..n {
                let (rh, re) =
                    eft_residual_with_err(a_row[d], &lh[d * n..=d * n + d], &au_row[..=d]);
                r_hat[d] = rh;
                r_err[d] = re;
            }
            let da_l2 = bound_inv_lh_signed(
                inv_lh_lower,
                inv_lh_fro,
                inv_lh_rho,
                n,
                &r_hat,
                &r_err,
                &mut y_ub,
                &mut r_ub,
            );
            let eps_i = (da_l2 / s_i) * (1.0 + 4.0 * u) + 4.0 * u;
            if !eps_i.is_finite() || eps_i < 0.0 || eps_i >= 0.1 {
                return Self::invalid();
            }
            eps_au_row[i] = eps_i;
            if eps_i > eps_au_max {
                eps_au_max = eps_i;
            }
        }

        // 3. u_shift residuals: -f_red - L_H u_c and -F_th_red[:,t] - L_H u_th[:,t],
        //    augmented with raw center-shift and non-power-of-2 `theta_scale` rounding errors
        //    pushed through `L_H^{-1}` (`u_raw_fc_shift_err_l2`, `u_fth_col_errs[t]`).
        if col_is_pow2.len() != p
            || u_fth_col_errs.len() != p
            || !u_raw_fc_shift_err_l2.is_finite()
            || u_raw_fc_shift_err_l2 < 0.0
        {
            return Self::invalid();
        }
        for d in 0..n {
            let (rh, re) =
                eft_residual_with_err(-prob.f_red[d], &lh[d * n..=d * n + d], &u_c[..=d]);
            r_hat[d] = rh;
            r_err[d] = re;
        }
        let eps_u_c_raw = bound_inv_lh_signed(
            inv_lh_lower,
            inv_lh_fro,
            inv_lh_rho,
            n,
            &r_hat,
            &r_err,
            &mut y_ub,
            &mut r_ub,
        );
        let eps_u_c = (eps_u_c_raw + u_raw_fc_shift_err_l2) * (1.0 + 4.0 * u);
        if !eps_u_c.is_finite() {
            return Self::invalid();
        }
        let mut u_th_cols = vec![0.0f64; p * n];
        let mut eps_ut_vec = vec![0.0f64; p];
        let mut eps_u_th_col_sum = 0.0f64;
        for t in 0..p {
            let col = &mut u_th_cols[t * n..(t + 1) * n];
            for j in 0..n {
                col[j] = u_th[j * p + t];
            }
            for d in 0..n {
                let (rh, re) = eft_residual_with_err(
                    -prob.f_th_red[d * p + t],
                    &lh[d * n..=d * n + d],
                    &col[..=d],
                );
                r_hat[d] = rh;
                r_err[d] = re;
            }
            let eut_raw = bound_inv_lh_signed(
                inv_lh_lower,
                inv_lh_fro,
                inv_lh_rho,
                n,
                &r_hat,
                &r_err,
                &mut y_ub,
                &mut r_ub,
            );
            let eut_scale = u_fth_col_errs[t];
            if !eut_raw.is_finite() || !eut_scale.is_finite() || eut_scale < 0.0 {
                return Self::invalid();
            }
            let eut = (eut_raw + eut_scale) * (1.0 + 4.0 * u);
            if !eut.is_finite() {
                return Self::invalid();
            }
            eps_ut_vec[t] = eut;
            eps_u_th_col_sum += eut;
        }
        let pad_p_col = 1.0 + higham_gamma_kkt(p + 4);
        let eps_u_th_col_sum = eps_u_th_col_sum * pad_p_col;
        let eps_u_th_fro = if p == 0 {
            0.0
        } else {
            overflow_safe_l2(&eps_ut_vec) * pad_p_col
        };
        if !eps_u_th_fro.is_finite() || !eps_u_th_col_sum.is_finite() {
            return Self::invalid();
        }

        // 4. Certified formation residual of w_const[i] = b_ineq[i] - a_u[i] . u_c and w_th[i,t],
        //    augmented with raw `b_ineq` center-shift and non-power-of-2 `b_th_ineq` scaling errors.
        let p_orig = prob.p_orig;
        let mut max_w_const_form_err = 0.0f64;
        let mut max_w_th_form_err_l2 = 0.0f64;
        let mut max_w_form_rel = 0.0f64;
        let mut wt_err_buf = vec![0.0f64; p];
        let pad_p = 1.0 + higham_gamma_kkt(p + 4);
        for i in 0..m {
            let au_row = &a_u[i * n..(i + 1) * n];
            let (rc_hat, rc_err) = eft_residual_with_err(prob.b_ineq[i], au_row, u_c);
            let bc_shift_err = if exact_zero_center {
                0.0
            } else {
                let oi = prob.ineq_orig_indices[i];
                let bth_o = &prob.raw.b_th[oi * p_orig..(oi + 1) * p_orig];
                let mut bth_c_abs = 0.0f64;
                for j in 0..p_orig {
                    bth_c_abs += (bth_o[j] * prob.theta_center[j]).abs();
                }
                f64::EPSILON * (prob.raw.b[oi].abs() + bth_c_abs)
            };
            let wc_err_i = (w_const[i] - rc_hat).abs() * (1.0 + 2.0 * u) + rc_err + bc_shift_err;
            if !wc_err_i.is_finite() {
                return Self::invalid();
            }
            max_w_const_form_err = max_w_const_form_err.max(wc_err_i);
            let mut wt_err_l1 = 0.0f64;
            for t in 0..p {
                let (rt_hat, rt_err) = eft_residual_with_err(
                    prob.b_th_ineq[i * p + t],
                    au_row,
                    &u_th_cols[t * n..(t + 1) * n],
                );
                let bt_scale_err = if col_is_pow2[t] {
                    0.0
                } else {
                    let v = prob.b_th_ineq[i * p + t].abs();
                    let sub = if v != 0.0 && v < 1e-290 { 1e-300 } else { 0.0 };
                    f64::EPSILON * v + sub
                };
                let we = (w_th[i * p + t] - rt_hat).abs() * (1.0 + 2.0 * u) + rt_err + bt_scale_err;
                if !we.is_finite() {
                    return Self::invalid();
                }
                wt_err_buf[t] = we;
                wt_err_l1 += we;
            }
            let wt_l2_i = if p == 0 {
                0.0
            } else {
                overflow_safe_l2(&wt_err_buf) * pad_p
            };
            if !wt_l2_i.is_finite() || !wt_err_l1.is_finite() {
                return Self::invalid();
            }
            max_w_th_form_err_l2 = max_w_th_form_err_l2.max(wt_l2_i);
            let denom_s = if a_u_norms[i] > 0.0 {
                a_u_norms[i]
            } else {
                1.0
            };
            let unit_form_err = (wc_err_i + wt_err_l1) / denom_s;
            let ws_i = w_input_scale[i];
            if unit_form_err > 0.0 {
                if ws_i <= 0.0 || !ws_i.is_finite() {
                    return Self::invalid();
                }
                let rel = unit_form_err / ws_i;
                if !rel.is_finite() {
                    return Self::invalid();
                }
                if rel > max_w_form_rel {
                    max_w_form_rel = rel;
                }
            }
        }

        // 5. Certified entrywise Gram and unit-RHS perturbation constants.
        let g_n4 = higham_gamma_kkt(n + 4);
        let one_p = 1.0 + g_n4;
        let inv_1me = 1.0 / (1.0 - eps_h);
        let eps_whiten_gram = (inv_1me
            * (eps_h * (one_p * one_p) + 2.0 * one_p * eps_au_max + eps_au_max * eps_au_max))
            * (1.0 + 8.0 * u);
        let eps_gram = (eps_whiten_gram + g_n4 * (one_p * one_p)) * (1.0 + 4.0 * u);

        let eps_u_shift = (eps_u_c + eps_u_th_col_sum) * (1.0 + 4.0 * u);
        let eps_u_shift_rel = if u_shift_mag == 0.0 {
            if eps_u_shift == 0.0 {
                0.0
            } else {
                return Self::invalid();
            }
        } else {
            eps_u_shift / u_shift_mag
        };
        let g_np8 = higham_gamma_kkt(n + p + 8);
        let pad_np = 1.0 + higham_gamma_kkt(n.saturating_mul(p) + 8);
        let eps_rhs = (inv_1me
            * (eps_h * one_p + eps_au_max + (one_p + eps_au_max) * eps_u_shift_rel)
            + max_w_form_rel
            + g_np8)
            * pad_np;

        let dim_fac = 16.0_f64.max((n + p) as f64);
        let base_eps = dim_fac * f64::EPSILON;
        let c_w_eff = eps_gram.max(eps_rhs).max(base_eps);
        let whiten_cond_eff = (c_w_eff / base_eps).sqrt().max(1.0);

        if !eps_whiten_gram.is_finite()
            || !eps_gram.is_finite()
            || eps_gram >= 0.1
            || !eps_rhs.is_finite()
            || eps_rhs >= 0.1
            || !c_w_eff.is_finite()
            || c_w_eff >= 0.1
            || !whiten_cond_eff.is_finite()
            || !max_w_const_form_err.is_finite()
            || !max_w_th_form_err_l2.is_finite()
        {
            return Self::invalid();
        }
        Self {
            valid: true,
            eps_h,
            eta_h,
            eps_au_max,
            eps_au_row,
            eps_u_c,
            eps_u_th_fro,
            eps_u_th_col_sum,
            max_w_const_form_err,
            max_w_th_form_err_l2,
            eps_whiten_gram,
            eps_gram,
            eps_rhs,
            c_w_eff,
            whiten_cond_eff,
            inv_lh_rho,
        }
    }
}

/// Certified startup-measured equality-elimination drift and pseudoinverse bounds (`prob.raw.n_eq > 0`).
#[derive(Clone, Debug)]
pub(crate) struct EqPrecomp {
    /// True iff `raw.n_eq == rank_eq`, `eq_qr` has full rank, Neumann `rho_eq < 0.5`,
    /// subspace angle `z_orth_err + z_leak_beta^2 < 0.5`, and all bounds are finite.
    pub(crate) valid: bool,
    pub(crate) eq_prim_c_inf: f64,
    pub(crate) eq_prim_th_inf: f64,
    pub(crate) eq_null_inf: f64,
    pub(crate) eq_null_fro_ub: f64,
    pub(crate) z_norm_op_ub: f64,
    pub(crate) z_fro_ub: f64,
    pub(crate) z_orth_err: f64,
    pub(crate) z_leak_beta: f64,
    pub(crate) z_subspace_amp: f64,
    pub(crate) z0_const_l2: f64,
    pub(crate) z0_th_fro: f64,
    pub(crate) eq_ineq_a_drift: f64,
    pub(crate) eq_ineq_b_drift_c: f64,
    pub(crate) eq_ineq_b_drift_th: f64,
    pub(crate) eq_stat_h_drift: f64,
    pub(crate) eq_stat_f_c_drift: f64,
    pub(crate) eq_stat_f_th_drift: f64,
    pub(crate) eq_stat_a_drift: f64,
    pub(crate) eq_pinv_fro: f64,
    pub(crate) r_eq_inv_op_ub: f64,
    pub(crate) eq_qr_rcond: f64,
    pub(crate) eq_qr_ls_fac: f64,
    pub(crate) eq_a_fro_ub: f64,
    pub(crate) eq_a_row_l2_max: f64,
    pub(crate) eq_orig_h_op_ub: f64,
    pub(crate) eq_orig_a_max_l2: f64,
    pub(crate) eq_orig_a_row_l2: Vec<f64>,
    pub(crate) eq_f_orig_c_l2: f64,
    pub(crate) eq_f_orig_th_col_l2_sum: f64,
    pub(crate) eq_center_over_scale_max: f64,
    pub(crate) eq_dz0_ub: f64,
    pub(crate) eq_farkas_drift: f64,
    pub(crate) eq_farkas_global_base: f64,
    pub(crate) eq_w_err: Vec<f64>,
    pub(crate) eq_a_err: Vec<f64>,
}

#[inline]
fn schur_op_ub(entries: &[f64], max_col_l1: f64, max_row_l1: f64, pad_steps: usize) -> f64 {
    let fro = overflow_safe_l2(entries);
    let schur = (max_col_l1 * max_row_l1).sqrt();
    let raw = if schur.is_finite() {
        fro.min(schur)
    } else {
        fro
    };
    raw * (1.0 + higham_gamma_kkt(pad_steps))
}

#[inline]
fn eft_dot_with_abs(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let (hi, lo) = eft_dot(a, b);
    let mut abs_s = 0.0f64;
    for i in 0..a.len() {
        abs_s += (a[i] * b[i]).abs();
    }
    (hi, lo, abs_s)
}

#[inline]
fn z_proj_two_word_diff(
    zi: &[f64],
    v_hi: &[f64],
    v_lo: &[f64],
    v_err: &[f64],
    target: f64,
    g_n: f64,
) -> f64 {
    let u = 0.5 * f64::EPSILON;
    let n = zi.len();
    let (dh, dl) = eft_dot(zi, v_hi);
    let (mut lo_dot, mut abs_d, mut prop_e) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let az = zi[k].abs();
        lo_dot = fmadd(zi[k], v_lo[k], lo_dot);
        abs_d += az * v_hi[k].abs();
        prop_e += az * (v_err[k] + g_n * v_lo[k].abs());
    }
    let (sh, sl) = two_sum(dh, -target);
    let diff = sh + (sl + dl + lo_dot);
    let err = 2.0 * u * diff.abs()
        + (2.0 * u * u) * target.abs()
        + (g_n * g_n) * abs_d
        + prop_e
        + ((n + 4) as f64) * 1e-300;
    diff.abs() + err
}

impl EqPrecomp {
    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        (self.eq_orig_a_row_l2.capacity() + self.eq_w_err.capacity() + self.eq_a_err.capacity()) * 8
    }

    #[allow(clippy::too_many_arguments)]
    fn compute(
        prob: &NormalizedProblem<'_>,
        eq_qr: Option<&(PivotedQr, Vec<f64>)>,
        raw_h_inf: f64,
        f_norm_orig: &[f64],
        f_th_norm_orig: &[f64],
        max_raw_f_shift_err: f64,
        exact_zero_center: bool,
        col_is_pow2: &[bool],
        inv_lh_fro: f64,
        tier1_a_u_valid: bool,
        a_u_norms: &[f64],
        w_input_scale: &[f64],
        u_shift_mag: f64,
    ) -> Self {
        let (k_eq, n, n_r, p, p_orig, m_ineq) = (
            prob.raw.n_eq,
            prob.n_orig,
            prob.n_red,
            prob.p_eff,
            prob.p_orig,
            prob.m_ineq,
        );
        let u = 0.5 * f64::EPSILON;
        let g_n = higham_gamma_kkt(2 * n + 8);
        let g_np = higham_gamma_kkt(2 * (n + p_orig) + 12);
        let pad_n = 1.0 + higham_gamma_kkt(n + 4);
        let pad_nr = 1.0 + higham_gamma_kkt(n_r + 4);
        let pad_p = 1.0 + higham_gamma_kkt(p + 4);

        // 1. Certified `eq_qr` pseudoinverse bound ||A_eq^+||_2 with Higham Neumann (1 - rho_eq)^{-1}.
        let (eq_qr_rcond, r_eq_inv_op_ub, eq_pinv_fro, eq_qr_ls_fac) =
            if let Some((qr, col_norms)) = eq_qr {
                if prob.raw.n_eq == prob.rank_eq
                    && k_eq > 0
                    && k_eq <= n
                    && qr.rank == k_eq
                    && col_norms.len() == k_eq
                    && col_norms.iter().all(|&d| d > 0.0 && d.is_finite())
                {
                    let (mut min_d, mut max_d, mut r_max_row_l1, mut ok) =
                        (f64::INFINITY, 0.0f64, 0.0f64, true);
                    let mut r_col_l1 = vec![0.0f64; k_eq];
                    let mut r_entries = Vec::with_capacity((k_eq * (k_eq + 1)) / 2);
                    for i in 0..k_eq {
                        let d = qr.qr[i * k_eq + i].abs();
                        if !d.is_finite() || d <= 0.0 {
                            ok = false;
                            break;
                        }
                        min_d = min_d.min(d);
                        max_d = max_d.max(d);
                        let mut rl1 = 0.0f64;
                        for j in i..k_eq {
                            let v = qr.qr[i * k_eq + j];
                            if !v.is_finite() {
                                ok = false;
                                break;
                            }
                            rl1 += v.abs();
                            r_col_l1[j] += v.abs();
                            r_entries.push(v);
                        }
                        if !ok {
                            break;
                        }
                        r_max_row_l1 = max_fail_closed(r_max_row_l1, rl1);
                    }
                    let rcond = if ok && max_d > 0.0 {
                        min_d / max_d
                    } else {
                        0.0
                    };
                    if ok && rcond > 0.0 {
                        let m_r = schur_op_ub(
                            &r_entries,
                            r_col_l1.into_iter().fold(0.0f64, max_fail_closed),
                            r_max_row_l1,
                            k_eq + 4,
                        );
                        let mut x_hat = vec![0.0f64; k_eq * k_eq];
                        let (mut x_row_l1, mut y_row_l1) = (vec![0.0f64; k_eq], vec![0.0f64; k_eq]);
                        let (mut x_max_col_l1, mut y_max_col_l1) = (0.0f64, 0.0f64);
                        let (mut x_entries, mut y_entries) = (
                            Vec::with_capacity((k_eq * (k_eq + 1)) / 2),
                            Vec::with_capacity((k_eq * (k_eq + 1)) / 2),
                        );
                        let d_inv: Vec<f64> = col_norms.iter().map(|&d| 1.0 / d).collect();
                        let d_inv_max = d_inv.iter().copied().fold(0.0f64, max_fail_closed);
                        for j in 0..k_eq {
                            let (mut cl1, mut ycl1) = (0.0f64, 0.0f64);
                            for i in (0..=j).rev() {
                                let v = if i == j {
                                    1.0 / qr.qr[j * k_eq + j]
                                } else {
                                    let mut s = 0.0f64;
                                    for c in (i + 1)..=j {
                                        s = fmadd(-qr.qr[i * k_eq + c], x_hat[c * k_eq + j], s);
                                    }
                                    s / qr.qr[i * k_eq + i]
                                };
                                if !v.is_finite() {
                                    ok = false;
                                    break;
                                }
                                x_hat[i * k_eq + j] = v;
                                cl1 += v.abs();
                                x_row_l1[i] += v.abs();
                                x_entries.push(v);
                                let yv = v * d_inv[qr.perm[i]];
                                ycl1 += yv.abs();
                                y_row_l1[i] += yv.abs();
                                y_entries.push(yv);
                            }
                            if !ok {
                                break;
                            }
                            x_max_col_l1 = max_fail_closed(x_max_col_l1, cl1);
                            y_max_col_l1 = max_fail_closed(y_max_col_l1, ycl1);
                        }
                        if ok {
                            let m_x = schur_op_ub(
                                &x_entries,
                                x_max_col_l1,
                                x_row_l1.into_iter().fold(0.0f64, max_fail_closed),
                                2 * k_eq + 8,
                            );
                            let m_y = schur_op_ub(
                                &y_entries,
                                y_max_col_l1,
                                y_row_l1.into_iter().fold(0.0f64, max_fail_closed),
                                2 * k_eq + 8,
                            );
                            let rho_tri = higham_gamma_kkt(k_eq + 2) * m_r * m_x;
                            let rho_qr = higham_gamma_kkt(4 * n.saturating_mul(k_eq) + 16)
                                * (k_eq as f64).sqrt()
                                * m_x;
                            let rho_eq = rho_tri + rho_qr;
                            if rho_eq.is_finite() && (0.0..0.5).contains(&rho_eq) {
                                let r_inv_ub = m_x / (1.0 - rho_eq);
                                let pinv_simple = (d_inv_max * m_x) / (1.0 - rho_eq);
                                let pinv_scaled = (m_y / (1.0 - rho_tri))
                                    + (2.0 * d_inv_max * rho_qr * m_x)
                                        / ((1.0 - rho_eq) * (1.0 - rho_eq));
                                let pinv_ub = if pinv_scaled.is_finite() {
                                    pinv_simple.min(pinv_scaled)
                                } else {
                                    pinv_simple
                                };
                                let ls_fac = higham_gamma_kkt(4 * n.saturating_mul(k_eq) + 16)
                                    * (2.0 + (k_eq as f64).sqrt() * r_inv_ub);
                                (rcond, r_inv_ub, pinv_ub, ls_fac)
                            } else {
                                (rcond, f64::INFINITY, f64::INFINITY, f64::INFINITY)
                            }
                        } else {
                            (rcond, f64::INFINITY, f64::INFINITY, f64::INFINITY)
                        }
                    } else {
                        (0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY)
                    }
                } else {
                    (0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY)
                }
            } else {
                (0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY)
            };

        // 2. Nullspace basis Z column layout, operator/Frobenius norm bounds, and ||Z^T Z - I||_F.
        let has_z = prob.rank_eq > 0 && n_r > 0 && prob.nullspace_z.len() == n * n_r;
        let mut z_cols = if has_z {
            vec![0.0f64; n_r * n]
        } else {
            Vec::new()
        };
        let (z_fro_ub, z_norm_op_ub, z_orth_err) = if has_z {
            let mut z_col_l1_max = 0.0f64;
            let mut z_row_l1 = vec![0.0f64; n];
            for j in 0..n_r {
                let mut cl1 = 0.0f64;
                for k in 0..n {
                    let v = prob.nullspace_z[k * n_r + j];
                    z_cols[j * n + k] = v;
                    cl1 += v.abs();
                    z_row_l1[k] += v.abs();
                }
                z_col_l1_max = max_fail_closed(z_col_l1_max, cl1);
            }
            let z_fro = overflow_safe_l2(&prob.nullspace_z)
                * (1.0 + higham_gamma_kkt(n.saturating_mul(n_r) + 4));
            let z_op = schur_op_ub(
                &prob.nullspace_z,
                z_col_l1_max,
                z_row_l1.into_iter().fold(0.0f64, max_fail_closed),
                n + n_r + 4,
            )
            .min(z_fro);
            let mut orth_entries = Vec::with_capacity(n_r * n_r);
            for i in 0..n_r {
                let zi = &z_cols[i * n..(i + 1) * n];
                for j in 0..=i {
                    let (rij, eij) = eft_residual_with_err(
                        if i == j { 1.0 } else { 0.0 },
                        zi,
                        &z_cols[j * n..(j + 1) * n],
                    );
                    let ub = rij.abs() + eij;
                    orth_entries.push(ub);
                    if i != j {
                        orth_entries.push(ub);
                    }
                }
            }
            let orth_err = overflow_safe_l2(&orth_entries)
                * (1.0 + higham_gamma_kkt(n_r.saturating_mul(n_r) + 4));
            (z_fro, z_op, orth_err)
        } else {
            (0.0, 0.0, 0.0)
        };

        let z0_const_l2 = overflow_safe_l2(&prob.z0_const) * pad_n;
        let z0_th_fro = if p == 0 {
            0.0
        } else {
            overflow_safe_l2(&prob.z0_th) * (1.0 + higham_gamma_kkt(n.saturating_mul(p) + 4))
        };
        let mut z0_th_cols = vec![0.0f64; p * n];
        for t in 0..p {
            for k in 0..n {
                z0_th_cols[t * n + k] = prob.z0_th[k * p + t];
            }
        }

        // 3. Equality primal residual bounds across ALL `raw.eq` (106-bit EFT + non-pow2 `theta_scale`).
        let (mut eq_prim_c_inf, mut eq_prim_th_inf, mut eq_null_inf, mut eq_a_row_l2_max) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut eq_a_row_l2s, mut eq_null_row_l2s) =
            (Vec::with_capacity(k_eq), Vec::with_capacity(k_eq));
        let mut tmp_nr = vec![0.0f64; n_r];
        for &row_u32 in prob.raw.eq {
            let r = row_u32 as usize;
            let a_row = &prob.raw.a[r * n..(r + 1) * n];
            let row_l2 = overflow_safe_l2(a_row) * pad_n;
            eq_a_row_l2_max = max_fail_closed(eq_a_row_l2_max, row_l2);
            eq_a_row_l2s.push(row_l2);

            let bth_raw = &prob.raw.b_th[r * p_orig..(r + 1) * p_orig];
            let (az_hi, az_lo, abs_az) = eft_dot_with_abs(a_row, &prob.z0_const);
            let (bt_hi, bt_lo, abs_bt) = eft_dot_with_abs(bth_raw, &prob.theta_center);
            let (b_hi, b_lo_0) = two_sum(prob.raw.b[r], bt_hi);
            let (d_hi, d_lo) = two_sum(az_hi, -b_hi);
            let diff_c = d_hi + (d_lo + az_lo - (b_lo_0 + bt_lo));
            let err_c = 2.0 * u * diff_c.abs()
                + (2.0 * u * u) * prob.raw.b[r].abs()
                + (g_np * g_np) * (abs_az + abs_bt)
                + if exact_zero_center {
                    0.0
                } else {
                    f64::EPSILON * abs_bt
                }
                + ((n + p_orig + 8) as f64) * 1e-300;
            eq_prim_c_inf = max_fail_closed(eq_prim_c_inf, diff_c.abs() + err_c);

            let mut row_th_l1 = 0.0f64;
            for (t, &orig_j) in prob.free_param_indices.iter().enumerate() {
                let (azt_hi, azt_lo, abs_az_t) =
                    eft_dot_with_abs(a_row, &z0_th_cols[t * n..(t + 1) * n]);
                let (btt_hi, btt_lo) = two_prod(bth_raw[orig_j], prob.theta_scale[orig_j]);
                let (dt_hi, dt_lo) = two_sum(azt_hi, -btt_hi);
                let diff_t = dt_hi + (dt_lo + azt_lo - btt_lo);
                let scale_err_t = if col_is_pow2[t] && exact_zero_center {
                    0.0
                } else {
                    let av = btt_hi.abs();
                    f64::EPSILON * av
                        + if av != 0.0 && av < 1e-290 {
                            1e-300
                        } else {
                            0.0
                        }
                };
                row_th_l1 += diff_t.abs()
                    + 2.0 * u * diff_t.abs()
                    + (2.0 * u * u) * btt_hi.abs()
                    + (g_n * g_n) * abs_az_t
                    + scale_err_t
                    + ((n + 4) as f64) * 1e-300;
            }
            eq_prim_th_inf = max_fail_closed(eq_prim_th_inf, row_th_l1 * pad_p);

            if has_z {
                for j in 0..n_r {
                    let (dh, dl, abs_d) = eft_dot_with_abs(a_row, &z_cols[j * n..(j + 1) * n]);
                    let val = dh + dl;
                    tmp_nr[j] = val.abs()
                        + 2.0 * u * val.abs()
                        + (g_n * g_n) * abs_d
                        + ((n + 4) as f64) * 1e-300;
                }
                let row_null_l2 = overflow_safe_l2(&tmp_nr) * pad_nr;
                eq_null_inf = max_fail_closed(eq_null_inf, row_null_l2);
                eq_null_row_l2s.push(row_null_l2);
            }
        }
        let pad_keq = 1.0 + higham_gamma_kkt(k_eq + 4);
        let eq_a_fro_ub = overflow_safe_l2(&eq_a_row_l2s) * pad_keq;
        let eq_null_fro_ub = if has_z {
            overflow_safe_l2(&eq_null_row_l2s) * pad_keq
        } else {
            0.0
        };
        let z_leak_beta = if has_z {
            eq_pinv_fro * eq_null_fro_ub
        } else {
            0.0
        };
        let subspace_defect = z_orth_err + z_leak_beta * z_leak_beta;
        let z_subspace_amp = if !has_z {
            1.0
        } else if subspace_defect.is_finite() && (0.0..0.5).contains(&subspace_defect) {
            (1.0 - subspace_defect).sqrt().recip() * (1.0 + 4.0 * f64::EPSILON)
        } else {
            f64::INFINITY
        };

        // 4. Inequality reduction drifts & original inequality row L2 norms.
        let (
            mut eq_ineq_a_drift,
            mut eq_ineq_b_drift_c,
            mut eq_ineq_b_drift_th,
            mut eq_orig_a_max_l2,
        ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut eq_orig_a_row_l2 = vec![0.0f64; m_ineq];
        let farkas_has_whiten = has_z
            && tier1_a_u_valid
            && inv_lh_fro.is_finite()
            && a_u_norms.len() == m_ineq
            && w_input_scale.len() == m_ineq;
        let mut farkas_eps_a = 0.0f64;
        let mut farkas_row_eps_a = if farkas_has_whiten {
            vec![0.0f64; m_ineq]
        } else {
            Vec::new()
        };
        let mut farkas_row_w_base = if farkas_has_whiten {
            vec![0.0f64; m_ineq]
        } else {
            Vec::new()
        };
        for i in 0..m_ineq {
            let orig_i = prob.ineq_orig_indices[i];
            let a_orig = &prob.raw.a[orig_i * n..(orig_i + 1) * n];
            let a_l2 = overflow_safe_l2(a_orig) * pad_n;
            eq_orig_a_row_l2[i] = a_l2;
            eq_orig_a_max_l2 = max_fail_closed(eq_orig_a_max_l2, a_l2);

            let row_a_drift = if has_z {
                for j in 0..n_r {
                    let (rij, eij) = eft_residual_with_err(
                        prob.a_ineq[i * n_r + j],
                        a_orig,
                        &z_cols[j * n..(j + 1) * n],
                    );
                    tmp_nr[j] = rij.abs() + eij;
                }
                overflow_safe_l2(&tmp_nr) * pad_nr
            } else {
                0.0
            };
            eq_ineq_a_drift = max_fail_closed(eq_ineq_a_drift, row_a_drift);

            let bth_raw = &prob.raw.b_th[orig_i * p_orig..(orig_i + 1) * p_orig];
            let (az_hi, az_lo, abs_az) = eft_dot_with_abs(a_orig, &prob.z0_const);
            let (bt_hi, bt_lo, abs_bt) = eft_dot_with_abs(bth_raw, &prob.theta_center);
            let (lhs_hi, lhs_lo_0) = two_sum(az_hi, prob.b_ineq[i]);
            let (rhs_hi, rhs_lo_0) = two_sum(prob.raw.b[orig_i], bt_hi);
            let (d_hi, d_lo) = two_sum(lhs_hi, -rhs_hi);
            let diff_c = d_hi + (d_lo + (lhs_lo_0 + az_lo) - (rhs_lo_0 + bt_lo));
            let row_b_c = diff_c.abs()
                + 2.0 * u * diff_c.abs()
                + (2.0 * u * u) * (prob.b_ineq[i].abs() + prob.raw.b[orig_i].abs())
                + (g_np * g_np) * (abs_az + abs_bt)
                + if exact_zero_center {
                    0.0
                } else {
                    f64::EPSILON * abs_bt
                }
                + ((n + p_orig + 8) as f64) * 1e-300;
            eq_ineq_b_drift_c = max_fail_closed(eq_ineq_b_drift_c, row_b_c);

            let mut row_b_th_l1 = 0.0f64;
            for (t, &orig_j) in prob.free_param_indices.iter().enumerate() {
                let (azt_hi, azt_lo, abs_az_t) =
                    eft_dot_with_abs(a_orig, &z0_th_cols[t * n..(t + 1) * n]);
                let (btt_hi, btt_lo) = two_prod(bth_raw[orig_j], prob.theta_scale[orig_j]);
                let bti_red = prob.b_th_ineq[i * p + t];
                let (lhs_hi, lhs_lo_0) = two_sum(azt_hi, bti_red);
                let (dt_hi, dt_lo) = two_sum(lhs_hi, -btt_hi);
                let diff_t = dt_hi + (dt_lo + (lhs_lo_0 + azt_lo) - btt_lo);
                let scale_err_t = if col_is_pow2[t] && exact_zero_center {
                    0.0
                } else {
                    let av = btt_hi.abs();
                    f64::EPSILON * av
                        + if av != 0.0 && av < 1e-290 {
                            1e-300
                        } else {
                            0.0
                        }
                };
                row_b_th_l1 += diff_t.abs()
                    + 2.0 * u * diff_t.abs()
                    + (2.0 * u * u) * (bti_red.abs() + btt_hi.abs())
                    + (g_n * g_n) * abs_az_t
                    + scale_err_t
                    + ((n + 4) as f64) * 1e-300;
            }
            let row_b_th = row_b_th_l1 * pad_p;
            eq_ineq_b_drift_th = max_fail_closed(eq_ineq_b_drift_th, row_b_th);

            if farkas_has_whiten {
                let s_i = a_u_norms[i];
                let row_eps_a = if s_i > 0.0 {
                    (inv_lh_fro * row_a_drift) / s_i
                } else if row_a_drift > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                farkas_row_eps_a[i] = row_eps_a;
                farkas_eps_a = max_fail_closed(farkas_eps_a, row_eps_a);
                farkas_row_w_base[i] = (row_b_c + row_b_th) / if s_i > 0.0 { s_i } else { 1.0 };
            }
        }
        let eq_stat_a_drift = eq_ineq_a_drift;

        // 5. Original H/f norms and stationarity reduction drifts (`Z^T H Z - H_red`, `f_red`, `F_th_red`).
        let mut h_sym_entries = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                h_sym_entries[i * n + j] = prob.raw.h_sym(i, j);
            }
        }
        let h_fro =
            overflow_safe_l2(&h_sym_entries) * (1.0 + higham_gamma_kkt(n.saturating_mul(n) + 4));
        let h_inf_pad = raw_h_inf * pad_n;
        let eq_orig_h_op_ub = if h_inf_pad.is_finite() {
            h_fro.min(h_inf_pad)
        } else {
            h_fro
        };
        let eq_f_orig_c_l2 =
            overflow_safe_l2(f_norm_orig) * pad_n + (n as f64).sqrt() * max_raw_f_shift_err;
        let mut f_col_buf = vec![0.0f64; n];
        let mut eq_f_orig_th_col_l2_sum = 0.0f64;
        for t in 0..p {
            for k in 0..n {
                f_col_buf[k] = f_th_norm_orig[k * p + t];
            }
            eq_f_orig_th_col_l2_sum += overflow_safe_l2(&f_col_buf);
        }
        eq_f_orig_th_col_l2_sum *= 1.0 + higham_gamma_kkt(n + p + 4);

        let (eq_stat_h_drift, eq_stat_f_c_drift, eq_stat_f_th_drift) = if has_z {
            let (mut hz_hi, mut hz_lo, mut hz_err) = (
                vec![0.0f64; n_r * n],
                vec![0.0f64; n_r * n],
                vec![0.0f64; n_r * n],
            );
            for k in 0..n {
                let h_row = &h_sym_entries[k * n..(k + 1) * n];
                for j in 0..n_r {
                    let (hi, lo, abs_d) = eft_dot_with_abs(h_row, &z_cols[j * n..(j + 1) * n]);
                    hz_hi[j * n + k] = hi;
                    hz_lo[j * n + k] = lo;
                    hz_err[j * n + k] = (g_n * g_n) * abs_d + ((n + 4) as f64) * 1e-300;
                }
            }
            let mut e_h_mat = vec![0.0f64; n_r * n_r];
            for i in 0..n_r {
                let zi = &z_cols[i * n..(i + 1) * n];
                for j in 0..n_r {
                    e_h_mat[i * n_r + j] = z_proj_two_word_diff(
                        zi,
                        &hz_hi[j * n..(j + 1) * n],
                        &hz_lo[j * n..(j + 1) * n],
                        &hz_err[j * n..(j + 1) * n],
                        prob.h_red[i * n_r + j],
                        g_n,
                    );
                }
            }
            let h_drift =
                overflow_safe_l2(&e_h_mat) * (1.0 + higham_gamma_kkt(n_r.saturating_mul(n_r) + 4));

            let (mut v_hi, mut v_lo, mut v_err) =
                (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
            for k in 0..n {
                let (hzh, hzl, abs_hz) =
                    eft_dot_with_abs(&h_sym_entries[k * n..(k + 1) * n], &prob.z0_const);
                let (fth_hi, fth_lo, abs_ft) = eft_dot_with_abs(
                    &prob.raw.f_th[k * p_orig..(k + 1) * p_orig],
                    &prob.theta_center,
                );
                let (fh, fl0) = two_sum(prob.raw.f[k], fth_hi);
                let (sh, sl0) = two_sum(hzh, fh);
                v_hi[k] = sh;
                v_lo[k] = sl0 + hzl + (fl0 + fth_lo);
                v_err[k] = (g_np * g_np) * (abs_hz + abs_ft)
                    + (2.0 * u * u) * prob.raw.f[k].abs()
                    + if exact_zero_center {
                        0.0
                    } else {
                        f64::EPSILON * abs_ft
                    }
                    + ((n + p_orig + 8) as f64) * 1e-300;
            }
            for i in 0..n_r {
                tmp_nr[i] = z_proj_two_word_diff(
                    &z_cols[i * n..(i + 1) * n],
                    &v_hi,
                    &v_lo,
                    &v_err,
                    prob.f_red[i],
                    g_n,
                );
            }
            let fc_drift = overflow_safe_l2(&tmp_nr) * pad_nr;

            let mut fth_drift_sum = 0.0f64;
            for (t, &orig_j) in prob.free_param_indices.iter().enumerate() {
                let z0_col = &z0_th_cols[t * n..(t + 1) * n];
                for k in 0..n {
                    let (hzh, hzl, abs_hz) =
                        eft_dot_with_abs(&h_sym_entries[k * n..(k + 1) * n], z0_col);
                    let (ft_hi, ft_lo) =
                        two_prod(prob.raw.f_th[k * p_orig + orig_j], prob.theta_scale[orig_j]);
                    let (sh, sl0) = two_sum(hzh, ft_hi);
                    v_hi[k] = sh;
                    v_lo[k] = sl0 + hzl + ft_lo;
                    let scale_err = if col_is_pow2[t] && exact_zero_center {
                        0.0
                    } else {
                        let av = ft_hi.abs();
                        f64::EPSILON * av
                            + if av != 0.0 && av < 1e-290 {
                                1e-300
                            } else {
                                0.0
                            }
                    };
                    v_err[k] = (g_n * g_n) * abs_hz
                        + (2.0 * u * u) * ft_hi.abs()
                        + scale_err
                        + ((n + 4) as f64) * 1e-300;
                }
                for i in 0..n_r {
                    tmp_nr[i] = z_proj_two_word_diff(
                        &z_cols[i * n..(i + 1) * n],
                        &v_hi,
                        &v_lo,
                        &v_err,
                        prob.f_th_red[i * p + t],
                        g_n,
                    );
                }
                fth_drift_sum += overflow_safe_l2(&tmp_nr) * pad_nr;
            }
            (h_drift, fc_drift, fth_drift_sum * pad_p)
        } else {
            (0.0, 0.0, 0.0)
        };

        let eq_center_over_scale_max = if prob.is_zero_theta_center {
            0.0
        } else {
            prob.free_param_indices.iter().fold(0.0f64, |acc, &orig_j| {
                max_fail_closed(
                    acc,
                    (prob.theta_center[orig_j] / prob.theta_scale[orig_j]).abs(),
                )
            })
        };

        let eq_dz0_ub = if prob.raw.n_eq == prob.rank_eq
            && eq_pinv_fro.is_finite()
            && eq_prim_c_inf.is_finite()
            && eq_prim_th_inf.is_finite()
        {
            eq_pinv_fro * (k_eq as f64).sqrt() * (eq_prim_c_inf + eq_prim_th_inf)
        } else {
            f64::INFINITY
        };

        let (eq_farkas_drift, eq_farkas_global_base, eq_w_err, eq_a_err) = if farkas_has_whiten
            && z_subspace_amp.is_finite()
            && eq_dz0_ub.is_finite()
            && eq_pinv_fro.is_finite()
            && eq_stat_h_drift.is_finite()
            && eq_stat_f_c_drift.is_finite()
            && eq_stat_f_th_drift.is_finite()
            && z_leak_beta.is_finite()
            && z_norm_op_ub.is_finite()
            && z_orth_err.is_finite()
            && eq_orig_h_op_ub.is_finite()
            && z0_const_l2.is_finite()
            && z0_th_fro.is_finite()
            && eq_f_orig_c_l2.is_finite()
            && eq_f_orig_th_col_l2_sum.is_finite()
            && u_shift_mag.is_finite()
        {
            let h_u_amp = inv_lh_fro * inv_lh_fro * eq_orig_h_op_ub;
            let eps_h_eq = (inv_lh_fro * inv_lh_fro) * eq_stat_h_drift;
            let eps_h_eff = eps_h_eq + z_leak_beta * (2.0 * z_norm_op_ub + z_leak_beta) * h_u_amp;
            if !(h_u_amp.is_finite() && eps_h_eff.is_finite() && (0.0..0.5).contains(&eps_h_eff)) {
                (f64::INFINITY, f64::INFINITY, Vec::new(), Vec::new())
            } else {
                let eps_h_term = eps_h_eff / (1.0 - eps_h_eff);
                let eps_u_eq = inv_lh_fro
                    * (eq_stat_f_c_drift
                        + eq_stat_f_th_drift
                        + (z_norm_op_ub + z_leak_beta) * eq_orig_h_op_ub * eq_dz0_ub
                        + z_leak_beta
                            * (eq_orig_h_op_ub
                                * (z0_const_l2 + z0_th_fro * (p.max(1) as f64).sqrt())
                                + eq_f_orig_c_l2
                                + eq_f_orig_th_col_l2_sum));
                if !eps_u_eq.is_finite() || eps_u_eq < 0.0 {
                    (f64::INFINITY, f64::INFINITY, Vec::new(), Vec::new())
                } else {
                    let global_base_raw =
                        (eps_h_term + z_orth_err + z_leak_beta * h_u_amp * z_norm_op_ub)
                            * (1.0 + 4.0 * u);
                    let global_base = if global_base_raw.is_finite() && global_base_raw >= 0.0 {
                        global_base_raw
                    } else {
                        f64::INFINITY
                    };
                    let mut a_over_s_max = 0.0f64;
                    let mut eps_w_eq = 0.0f64;
                    let mut row_w_err_vec = vec![f64::INFINITY; m_ineq];
                    let mut row_a_err_vec = vec![f64::INFINITY; m_ineq];
                    for i in 0..m_ineq {
                        let s_i = a_u_norms[i];
                        let a_l2 = eq_orig_a_row_l2[i];
                        let a_over_s = if s_i > 0.0 {
                            a_l2 / s_i
                        } else if a_l2 > 0.0 {
                            f64::INFINITY
                        } else {
                            0.0
                        };
                        a_over_s_max = max_fail_closed(a_over_s_max, a_over_s);

                        // Per-row equality drift bounds for Farkas clause certification:
                        // isolates a single near-nullspace row (`s_i ~ 0`) from disabling the
                        // entire problem while preserving exact per-row `eq_w_err[i]` & `eq_a_err[i]`.
                        let row_eps_a_proj = farkas_row_eps_a[i];
                        let row_a_leak = if s_i > 0.0 {
                            z_leak_beta * inv_lh_fro * a_over_s
                        } else if a_l2 > 0.0 && z_leak_beta > 0.0 {
                            f64::INFINITY
                        } else {
                            0.0
                        };
                        let row_a_err_i = (row_eps_a_proj + row_a_leak) * (1.0 + 4.0 * u);
                        row_a_err_vec[i] = if row_a_err_i.is_finite() && row_a_err_i >= 0.0 {
                            row_a_err_i
                        } else {
                            f64::INFINITY
                        };
                        let dz0_row_per = if s_i > 0.0 {
                            a_over_s * eq_dz0_ub
                        } else if a_l2 > 0.0 && eq_dz0_ub > 0.0 {
                            a_l2 * eq_dz0_ub
                        } else {
                            0.0
                        };
                        let row_w_err_i = if row_a_err_vec[i].is_finite() {
                            (farkas_row_w_base[i]
                                + dz0_row_per
                                + eps_u_eq
                                + (row_eps_a_proj + row_a_leak) * u_shift_mag)
                                * (1.0 + 4.0 * u)
                        } else {
                            f64::INFINITY
                        };
                        row_w_err_vec[i] = if row_w_err_i.is_finite() && row_w_err_i >= 0.0 {
                            row_w_err_i
                        } else {
                            f64::INFINITY
                        };

                        if farkas_eps_a.is_finite() && eps_w_eq.is_finite() {
                            let dz0_row = a_over_s * eq_dz0_ub;
                            let leak_u_shift_row = if a_over_s > 0.0 {
                                (z_leak_beta * inv_lh_fro * a_over_s) * u_shift_mag
                            } else {
                                0.0
                            };
                            let row_w = farkas_row_w_base[i]
                                + dz0_row
                                + eps_u_eq
                                + farkas_eps_a * u_shift_mag
                                + leak_u_shift_row;
                            if row_w > 0.0 {
                                let ws_i = w_input_scale[i];
                                if !(ws_i > 0.0 && ws_i.is_finite()) {
                                    eps_w_eq = f64::INFINITY;
                                } else {
                                    eps_w_eq = max_fail_closed(eps_w_eq, row_w / ws_i);
                                }
                            } else if !row_w.is_finite() {
                                eps_w_eq = f64::INFINITY;
                            }
                        }
                    }
                    let global_total = if farkas_eps_a.is_finite() {
                        let a_u_leak_amp = inv_lh_fro * a_over_s_max;
                        let eps_a_eff = farkas_eps_a + z_leak_beta * a_u_leak_amp;
                        let total = (eps_h_term
                            + 2.0 * eps_a_eff
                            + eps_w_eq
                            + z_orth_err
                            + z_leak_beta * h_u_amp * z_norm_op_ub)
                            * (1.0 + 4.0 * u);
                        if a_u_leak_amp.is_finite()
                            && eps_a_eff.is_finite()
                            && eps_w_eq.is_finite()
                            && total.is_finite()
                            && total >= 0.0
                        {
                            total
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        f64::INFINITY
                    };
                    (global_total, global_base, row_w_err_vec, row_a_err_vec)
                }
            }
        } else {
            (f64::INFINITY, f64::INFINITY, Vec::new(), Vec::new())
        };

        let valid = prob.raw.n_eq == prob.rank_eq
            && eq_qr_rcond > 0.0
            && eq_qr_rcond.is_finite()
            && eq_pinv_fro.is_finite()
            && eq_dz0_ub.is_finite()
            && r_eq_inv_op_ub.is_finite()
            && eq_qr_ls_fac.is_finite()
            && z_subspace_amp.is_finite()
            && z_leak_beta.is_finite()
            && z_orth_err.is_finite()
            && z_norm_op_ub.is_finite()
            && z_fro_ub.is_finite()
            && z0_const_l2.is_finite()
            && z0_th_fro.is_finite()
            && eq_prim_c_inf.is_finite()
            && eq_prim_th_inf.is_finite()
            && eq_null_inf.is_finite()
            && eq_null_fro_ub.is_finite()
            && eq_ineq_a_drift.is_finite()
            && eq_ineq_b_drift_c.is_finite()
            && eq_ineq_b_drift_th.is_finite()
            && eq_stat_h_drift.is_finite()
            && eq_stat_f_c_drift.is_finite()
            && eq_stat_f_th_drift.is_finite()
            && eq_stat_a_drift.is_finite()
            && eq_a_fro_ub.is_finite()
            && eq_a_row_l2_max.is_finite()
            && eq_orig_h_op_ub.is_finite()
            && eq_orig_a_max_l2.is_finite()
            && eq_f_orig_c_l2.is_finite()
            && eq_f_orig_th_col_l2_sum.is_finite()
            && eq_center_over_scale_max.is_finite();

        Self {
            valid,
            eq_prim_c_inf,
            eq_prim_th_inf,
            eq_null_inf,
            eq_null_fro_ub,
            z_norm_op_ub,
            z_fro_ub,
            z_orth_err,
            z_leak_beta,
            z_subspace_amp,
            z0_const_l2,
            z0_th_fro,
            eq_ineq_a_drift,
            eq_ineq_b_drift_c,
            eq_ineq_b_drift_th,
            eq_stat_h_drift,
            eq_stat_f_c_drift,
            eq_stat_f_th_drift,
            eq_stat_a_drift,
            eq_pinv_fro,
            r_eq_inv_op_ub,
            eq_qr_rcond,
            eq_qr_ls_fac,
            eq_a_fro_ub,
            eq_a_row_l2_max,
            eq_orig_h_op_ub,
            eq_orig_a_max_l2,
            eq_orig_a_row_l2,
            eq_f_orig_c_l2,
            eq_f_orig_th_col_l2_sum,
            eq_center_over_scale_max,
            eq_dz0_ub,
            eq_farkas_drift,
            eq_farkas_global_base,
            eq_w_err,
            eq_a_err,
        }
    }
}

/// Immutable problem-level KKT precomputed tables shared across all worker threads via `Arc`.
#[derive(Clone)]
pub(crate) struct ProblemKktPrecomp {
    pub(crate) inv_lh_diag: Vec<f64>,
    pub(crate) inv_lh_lower: Vec<f64>,
    pub(crate) whiten_err: WhitenErrorPrecomp,
    pub(crate) eq: Option<EqPrecomp>,
    pub(crate) eq_qr: Option<(PivotedQr, Vec<f64>)>,
    pub(crate) a_u_unit: Vec<f64>,
    pub(crate) m_pad8: usize,
    /// Row-blocked AoSoA-8 `[m_pad8 / 8][n_red + p_eff][8]` interleaving unit-normalized
    /// `a_u` columns `0..n_red` and `w_th` columns `n_red..n_red + p_eff` per 8-row tile.
    pub(crate) au_wt_aosoa8_f32: Vec<f32>,
    pub(crate) w_const_unit: Vec<f64>,
    pub(crate) w_const_unit_f32: Vec<f32>,
    pub(crate) w_th_unit: Vec<f64>,
    pub(crate) has_au_f32: Vec<f32>,
    pub(crate) w_th_norms_f32_hi: Vec<f32>,
    pub(crate) w_th_unit_l1_f32_hi: Vec<f32>,
    pub(crate) w_const_abs_f32_hi: Vec<f32>,
    pub(crate) w_input_scale_f32_hi: Vec<f32>,
    pub(crate) f32_soa_valid: bool,
    pub(crate) w_th_norms: Vec<f64>,
    pub(crate) w_th_unit_l1: Vec<f64>,
    pub(crate) a_u_norms: Vec<f64>,
    pub(crate) a_ineq_norms: Vec<f64>,
    pub(crate) b_th_ineq_norms: Vec<f64>,
    pub(crate) u_shift_mag: f64,
    pub(crate) w_input_scale: Vec<f64>,
    pub(crate) raw_h_inf: f64,
    pub(crate) h_red_inf: f64,
    pub(crate) f_norm_orig: Vec<f64>,
    pub(crate) f_th_norm_orig: Vec<f64>,
    pub(crate) fth_s_inf: f64,
    pub(crate) bth_s_inf: f64,
    pub(crate) nullspace_row_l1_max: f64,
    pub(crate) l_h_fro: f64,
    pub(crate) inv_lh_fro: f64,
    pub(crate) h_red_is_diag: bool,
    pub(crate) h_diag_safe: bool,
    pub(crate) h_diag_exact_ortho_safe: bool,
    pub(crate) tier1_a_u_valid: bool,
    pub(crate) z_shift_c_norm: f64,
    pub(crate) z_shift_th_fro: f64,
    pub(crate) f_red_norm: f64,
    pub(crate) f_th_red_fro: f64,
    pub(crate) f_th_red_col_l2: Vec<f64>,
    pub(crate) f_th_red_col_l2_sum: f64,
    pub(crate) u_shift_c_norm: f64,
    pub(crate) u_shift_th_fro: f64,
    pub(crate) max_a_ineq_norm: f64,
    pub(crate) max_a_u_norm: f64,
    pub(crate) max_b_th_ineq_norm: f64,
    pub(crate) max_b_ineq_abs: f64,
    pub(crate) max_w_const_abs: f64,
    pub(crate) max_w_th_raw_norm: f64,
    pub(crate) max_const_raw_b_abs: f64,
    pub(crate) max_raw_b_shift_err: f64,
    pub(crate) max_raw_b_th_scale_err: f64,
    pub(crate) max_raw_f_shift_err: f64,
    pub(crate) max_raw_f_th_scale_err: f64,
    pub(crate) u_raw_f_shift_err_l2: f64,
    pub(crate) u_raw_f_th_scale_err_l2: f64,
    /// Certified Cauchy-Schwarz strict-feasibility bounds `(a_l2_ub, b_th_l2_ub, b_lo)` for each
    /// original inequality row dropped by presolve (`raw.n_eq == 0 && m_ineq < raw.m`).
    pub(crate) dropped_ineq_cs: Vec<(f64, f64, f64)>,
    pub(crate) dropped_ineq_cs_valid: bool,
}

impl ProblemKktPrecomp {
    pub(crate) fn new(prob: &NormalizedProblem<'_>) -> Self {
        let eq_qr = if prob.raw.n_eq > 0 {
            let n = prob.n_orig;
            let k_eq = prob.raw.n_eq;
            let mut m_scaled = vec![0.0f64; n * k_eq];
            let mut col_norms = vec![0.0f64; k_eq];
            for (c, &row_u32) in prob.raw.eq.iter().enumerate() {
                let row = &prob.raw.a[(row_u32 as usize) * n..(row_u32 as usize + 1) * n];
                let nrm = overflow_safe_l2(row);
                col_norms[c] = nrm;
                if nrm > 0.0 && nrm.is_finite() {
                    let inv = 1.0 / nrm;
                    for i in 0..n {
                        m_scaled[i * k_eq + c] = row[i] * inv;
                    }
                }
            }
            Some((pivoted_qr(&m_scaled, n, k_eq, 1e-12), col_norms))
        } else {
            None
        };

        let (u_shift_c_norm, u_shift_th_fro) =
            match (prob.u_shift_c.as_deref(), prob.u_shift_th.as_deref()) {
                (Some(uc), Some(ut)) => (
                    uc.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt(),
                    ut.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt(),
                ),
                _ => (0.0, 0.0),
            };
        let p_sqrt = (prob.p_eff.max(1) as f64).sqrt();
        let u_shift_mag = u_shift_c_norm + p_sqrt * u_shift_th_fro;

        let m = prob.m_ineq;
        let n_r = prob.n_red;
        let p = prob.p_eff;
        let mut a_ineq_norms = vec![0.0f64; m];
        let mut b_th_ineq_norms = vec![0.0f64; m];
        let mut max_a_ineq_norm = 0.0f64;
        let mut max_b_th_ineq_norm = 0.0f64;
        let mut max_b_ineq_abs = 0.0f64;
        for i in 0..m {
            let an = overflow_safe_l2(&prob.a_ineq[i * n_r..(i + 1) * n_r]);
            let bn = overflow_safe_l2(&prob.b_th_ineq[i * p..(i + 1) * p]);
            a_ineq_norms[i] = an;
            b_th_ineq_norms[i] = bn;
            if an.is_nan() || an > max_a_ineq_norm {
                max_a_ineq_norm = an;
            }
            if bn.is_nan() || bn > max_b_th_ineq_norm {
                max_b_th_ineq_norm = bn;
            }
            let b_abs = prob.b_ineq[i].abs();
            if b_abs.is_nan() || b_abs > max_b_ineq_abs {
                max_b_ineq_abs = b_abs;
            }
        }

        let mut a_u_unit = Vec::new();
        let mut m_pad8 = 0usize;
        let mut au_wt_aosoa8_f32 = Vec::new();
        let mut w_const_unit = Vec::new();
        let mut w_const_unit_f32 = Vec::new();
        let mut w_th_unit = Vec::new();
        let mut has_au_f32 = Vec::new();
        let mut w_th_norms_f32_hi = Vec::new();
        let mut w_th_unit_l1_f32_hi = Vec::new();
        let mut w_const_abs_f32_hi = Vec::new();
        let mut w_input_scale_f32_hi = Vec::new();
        let mut f32_soa_valid = false;
        let mut w_th_norms = Vec::new();
        let mut w_th_unit_l1 = Vec::new();
        let mut a_u_norms = Vec::new();
        let mut w_input_scale = Vec::new();
        let mut max_a_u_norm = 0.0f64;
        let mut max_w_const_abs = 0.0f64;
        let mut max_w_th_raw_norm = 0.0f64;
        let mut tier1_a_u_valid = false;
        let mut a_u_unit_no_underflow = false;
        if let (Some(a_u), Some(wc), Some(wt)) = (
            prob.a_u.as_deref(),
            prob.w_const.as_deref(),
            prob.w_th.as_deref(),
        ) {
            tier1_a_u_valid = true;
            a_u_unit_no_underflow = true;
            f32_soa_valid = true;
            m_pad8 = (m + 7) & !7;
            let tile_stride = (n_r + p) * 8;
            a_u_unit = vec![0.0f64; m * n_r];
            au_wt_aosoa8_f32 = vec![0.0f32; m_pad8 * (n_r + p)];
            w_const_unit = vec![0.0f64; m];
            w_const_unit_f32 = vec![0.0f32; m_pad8];
            w_th_unit = vec![0.0f64; m * p];
            has_au_f32 = vec![0.0f32; m_pad8];
            w_th_norms_f32_hi = vec![0.0f32; m_pad8];
            w_th_unit_l1_f32_hi = vec![0.0f32; m_pad8];
            w_const_abs_f32_hi = vec![0.0f32; m_pad8];
            w_input_scale_f32_hi = vec![0.0f32; m_pad8];
            w_th_norms = vec![0.0f64; m];
            w_th_unit_l1 = vec![0.0f64; m];
            a_u_norms = vec![0.0f64; m];
            w_input_scale = vec![0.0f64; m];
            for i in 0..m {
                let row = &a_u[i * n_r..(i + 1) * n_r];
                let tile_row = (i >> 3) * tile_stride + (i & 7);
                let nrm = overflow_safe_l2(row);
                a_u_norms[i] = nrm;
                if nrm.is_nan() || nrm > max_a_u_norm {
                    max_a_u_norm = nrm;
                }
                let wc_abs = wc[i].abs();
                if wc_abs.is_nan() || wc_abs > max_w_const_abs {
                    max_w_const_abs = wc_abs;
                }
                let raw_wt_nrm = overflow_safe_l2(&wt[i * p..(i + 1) * p]);
                if raw_wt_nrm.is_nan() || raw_wt_nrm > max_w_th_raw_norm {
                    max_w_th_raw_norm = raw_wt_nrm;
                }
                if a_ineq_norms[i] > 0.0 && !(1e-250..=1e250).contains(&nrm) {
                    tier1_a_u_valid = false;
                }
                let has_nrm = nrm > 0.0 && nrm.is_finite();
                let inv = if has_nrm { 1.0 / nrm } else { 1.0 };
                if has_nrm {
                    for j in 0..n_r {
                        let v = row[j] * inv;
                        let vf = v as f32;
                        a_u_unit[i * n_r + j] = v;
                        au_wt_aosoa8_f32[tile_row + j * 8] = vf;
                        if !vf.is_finite() {
                            f32_soa_valid = false;
                        }
                        if prob.a_ineq[i * n_r + j] != 0.0 && !(v.is_finite() && v.abs() >= 1e-100)
                        {
                            a_u_unit_no_underflow = false;
                        }
                    }
                } else if (0..n_r).any(|j| prob.a_ineq[i * n_r + j] != 0.0) {
                    a_u_unit_no_underflow = false;
                }
                let wcu = wc[i] * inv;
                let wcu_f = wcu as f32;
                w_const_unit[i] = wcu;
                w_const_unit_f32[i] = wcu_f;
                if !wcu_f.is_finite() {
                    f32_soa_valid = false;
                }
                let mut wt_l1 = 0.0f64;
                for t in 0..p {
                    let v = wt[i * p + t] * inv;
                    let vf = v as f32;
                    w_th_unit[i * p + t] = v;
                    au_wt_aosoa8_f32[tile_row + (n_r + t) * 8] = vf;
                    if !vf.is_finite() {
                        f32_soa_valid = false;
                    }
                    wt_l1 += v.abs();
                }
                let wtn = overflow_safe_l2(&w_th_unit[i * p..(i + 1) * p]);
                w_th_norms[i] = wtn;
                w_th_unit_l1[i] = wt_l1;
                let b_in_mag = (prob.b_ineq[i].abs() + p_sqrt * b_th_ineq_norms[i]) * inv;
                w_input_scale[i] = (wcu.abs() + p_sqrt * wtn)
                    .max(b_in_mag + if has_nrm { u_shift_mag } else { 0.0 });
                let wtn_hi = f64_to_f32_nonneg_hi(wtn);
                let wtl1_hi = f64_to_f32_nonneg_hi(wt_l1);
                let wca_hi = f64_to_f32_nonneg_hi(wcu.abs());
                let win_hi = f64_to_f32_nonneg_hi(w_input_scale[i]);
                has_au_f32[i] = if has_nrm { 1.0f32 } else { 0.0f32 };
                w_th_norms_f32_hi[i] = wtn_hi;
                w_th_unit_l1_f32_hi[i] = wtl1_hi;
                w_const_abs_f32_hi[i] = wca_hi;
                w_input_scale_f32_hi[i] = win_hi;
                if !wtn_hi.is_finite()
                    || !wtl1_hi.is_finite()
                    || !wca_hi.is_finite()
                    || !win_hi.is_finite()
                {
                    f32_soa_valid = false;
                }
                if !wcu.is_finite() || !wtn.is_finite() || !w_input_scale[i].is_finite() {
                    tier1_a_u_valid = false;
                }
            }
            if !max_a_u_norm.is_finite()
                || max_a_u_norm > 1e250
                || !max_w_const_abs.is_finite()
                || !max_w_th_raw_norm.is_finite()
            {
                tier1_a_u_valid = false;
            }
            if !tier1_a_u_valid {
                f32_soa_valid = false;
            }
        }

        let n_orig = prob.n_orig;
        let p_orig = prob.p_orig;
        let raw_h_inf = (0..n_orig)
            .map(|i| (0..n_orig).map(|j| prob.raw.h_sym(i, j).abs()).sum::<f64>())
            .fold(0.0f64, max_fail_closed);
        let h_red_inf = if prob.rank_eq == 0 && n_r == n_orig {
            raw_h_inf
        } else {
            (0..n_r)
                .map(|i| (0..n_r).map(|j| prob.h_red[i * n_r + j].abs()).sum::<f64>())
                .fold(0.0f64, max_fail_closed)
        };
        let mut f_norm_orig = vec![0.0f64; n_orig];
        let mut f_th_norm_orig = vec![0.0f64; n_orig * p];
        let mut fth_s_inf = 0.0f64;
        let mut max_raw_f_shift_err = 0.0f64;
        let mut max_raw_f_th_scale_err = 0.0f64;
        let exact_zero_center = prob.is_zero_theta_center && p == p_orig;
        let col_is_pow2: Vec<bool> = prob
            .free_param_indices
            .iter()
            .map(|&orig_j| is_exact_normal_pow2(prob.theta_scale[orig_j]))
            .collect();
        let all_cols_pow2 = col_is_pow2.iter().all(|&b| b);
        for i in 0..n_orig {
            let fth_orig_row = &prob.raw.f_th[i * p_orig..(i + 1) * p_orig];
            let (ft_hi, ft_lo) = eft_dot(fth_orig_row, &prob.theta_center);
            let (s_hi, s_lo) = two_sum(prob.raw.f[i], ft_hi);
            let fn_val = s_hi + (s_lo + ft_lo);
            f_norm_orig[i] = fn_val;
            let mut row_f_err = if !exact_zero_center {
                let fth_c_abs: f64 = (0..p_orig)
                    .map(|j| (fth_orig_row[j] * prob.theta_center[j]).abs())
                    .sum();
                f64::EPSILON * (fn_val.abs() + prob.raw.f[i].abs() + fth_c_abs)
            } else {
                0.0
            };
            let mut row_s2 = 0.0f64;
            for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                let v = prob.raw.f_th[i * p_orig + orig_j] * prob.theta_scale[orig_j];
                f_th_norm_orig[i * p + fj] = v;
                row_s2 = fmadd(v, v, row_s2);
                if !col_is_pow2[fj] {
                    let av = v.abs();
                    let sub = if av != 0.0 && av < 1e-290 {
                        1e-300
                    } else {
                        0.0
                    };
                    let ef = f64::EPSILON * av + sub;
                    row_f_err += ef;
                    if ef > max_raw_f_th_scale_err || ef.is_nan() {
                        max_raw_f_th_scale_err = ef;
                    }
                }
            }
            if row_f_err > max_raw_f_shift_err || row_f_err.is_nan() {
                max_raw_f_shift_err = row_f_err;
            }
            fth_s_inf = fth_s_inf.max(row_s2.sqrt());
        }
        let mut bth_s_inf = 0.0f64;
        let mut max_const_raw_b_abs = 0.0f64;
        let mut max_raw_b_shift_err = 0.0f64;
        let mut max_raw_b_th_scale_err = 0.0f64;
        for i in 0..prob.raw.m {
            let bth_orig_row = &prob.raw.b_th[i * p_orig..(i + 1) * p_orig];
            if bth_orig_row.iter().all(|&v| v == 0.0) {
                max_const_raw_b_abs = max_const_raw_b_abs.max(prob.raw.b[i].abs());
            }
            let mut row_b_err = if !exact_zero_center {
                let bth_c_abs: f64 = (0..p_orig)
                    .map(|j| (bth_orig_row[j] * prob.theta_center[j]).abs())
                    .sum();
                f64::EPSILON * (prob.raw.b[i].abs() + bth_c_abs)
            } else {
                0.0
            };
            let mut row_s2 = 0.0f64;
            for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                let v = prob.raw.b_th[i * p_orig + orig_j] * prob.theta_scale[orig_j];
                row_s2 = fmadd(v, v, row_s2);
                if !col_is_pow2[fj] {
                    let av = v.abs();
                    let sub = if av != 0.0 && av < 1e-290 {
                        1e-300
                    } else {
                        0.0
                    };
                    let eb = f64::EPSILON * av + sub;
                    row_b_err += eb;
                    if eb > max_raw_b_th_scale_err || eb.is_nan() {
                        max_raw_b_th_scale_err = eb;
                    }
                }
            }
            if row_b_err > max_raw_b_shift_err || row_b_err.is_nan() {
                max_raw_b_shift_err = row_b_err;
            }
            bth_s_inf = bth_s_inf.max(row_s2.sqrt());
        }
        let l_h_fro = prob.l_h.as_deref().map_or(0.0, |lh| {
            lh.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt()
        });
        let f_red_norm = prob
            .f_red
            .iter()
            .fold(0.0f64, |s, &v| fmadd(v, v, s))
            .sqrt();
        let f_th_red_fro = prob
            .f_th_red
            .iter()
            .fold(0.0f64, |s, &v| fmadd(v, v, s))
            .sqrt();
        let nullspace_row_l1_max = if prob.rank_eq > 0 && n_r > 0 {
            (0..n_orig)
                .map(|i| {
                    prob.nullspace_z[i * n_r..(i + 1) * n_r]
                        .iter()
                        .map(|v| v.abs())
                        .sum::<f64>()
                })
                .fold(1.0f64, f64::max)
        } else {
            1.0
        };

        let inv_lh_diag = match prob.l_h.as_deref() {
            Some(lh) if lh.len() == n_r * n_r => (0..n_r)
                .map(|i| {
                    let d = lh[i * n_r + i];
                    if d != 0.0 && d.is_finite() {
                        1.0 / d
                    } else {
                        0.0
                    }
                })
                .collect(),
            _ => Vec::new(),
        };

        let mut f_th_red_col_l2 = vec![0.0f64; p];
        let mut f_th_red_col_l2_sum = 0.0f64;
        for (t, col_out) in f_th_red_col_l2.iter_mut().enumerate() {
            let mut sq = 0.0f64;
            for i in 0..n_r {
                let v = prob.f_th_red[i * p + t];
                sq = fmadd(v, v, sq);
            }
            let nrm = sq.sqrt();
            *col_out = nrm;
            f_th_red_col_l2_sum += nrm;
        }

        let h_red_is_diag = is_h_red_diag(prob);
        let h_diag_safe = h_red_is_diag
            && tier1_a_u_valid
            && prob.raw.n_eq == prob.rank_eq
            && n_r > 0
            && inv_lh_diag.len() == n_r
            && prob.l_h.as_deref().is_some_and(|lh| {
                lh.len() == n_r * n_r
                    && (0..n_r).all(|i| {
                        let d = lh[i * n_r + i];
                        let id = inv_lh_diag[i];
                        d.is_finite() && id.is_finite() && (1e-60..=1e60).contains(&d) && id > 0.0
                    })
            });
        let h_diag_exact_ortho_safe = h_diag_safe && prob.raw.n_eq == 0 && a_u_unit_no_underflow;

        let (inv_lh_fro, inv_lh_lower, inv_lh_rho, inv_lh_m_x_hat) = if n_r == 0 {
            (0.0, Vec::new(), 0.0, 0.0)
        } else if h_red_is_diag && inv_lh_diag.len() == n_r {
            let mut mx = 0.0f64;
            for &id in &inv_lh_diag {
                if !id.is_finite() || id <= 0.0 {
                    mx = f64::INFINITY;
                    break;
                }
                mx = mx.max(id.abs());
            }
            (mx * (1.0 + 2.0 * f64::EPSILON), Vec::new(), 0.0, mx)
        } else if let Some(lh) = prob.l_h.as_deref() {
            if lh.len() == n_r * n_r && inv_lh_diag.len() == n_r {
                let mut lh_col_l1 = vec![0.0f64; n_r];
                let mut lh_max_row_l1 = 0.0f64;
                let mut lh_fro_sq = 0.0f64;
                let mut ok = true;
                for i in 0..n_r {
                    let mut r_l1 = 0.0f64;
                    let mut r_sq = 0.0f64;
                    for c in 0..=i {
                        let a = lh[i * n_r + c].abs();
                        if !a.is_finite() {
                            ok = false;
                            break;
                        }
                        r_l1 += a;
                        lh_col_l1[c] += a;
                        r_sq = fmadd(a, a, r_sq);
                    }
                    if !ok {
                        break;
                    }
                    lh_max_row_l1 = lh_max_row_l1.max(r_l1);
                    lh_fro_sq += r_sq;
                }
                let mut inv_lower = vec![0.0f64; n_r * n_r];
                let mut col = vec![0.0f64; n_r];
                let mut row_l1 = vec![0.0f64; n_r];
                let mut max_col_l1 = 0.0f64;
                let mut sum_sq = 0.0f64;
                if ok {
                    for j in 0..n_r {
                        let id_j = inv_lh_diag[j];
                        if !id_j.is_finite() || id_j <= 0.0 {
                            ok = false;
                            break;
                        }
                        col[j] = id_j;
                        inv_lower[j * n_r + j] = id_j;
                        let mut col_l1 = id_j.abs();
                        row_l1[j] += id_j.abs();
                        let mut col_sq = id_j * id_j;
                        for i in (j + 1)..n_r {
                            let id_i = inv_lh_diag[i];
                            if !id_i.is_finite() || id_i <= 0.0 {
                                ok = false;
                                break;
                            }
                            let mut s = 0.0f64;
                            for c in j..i {
                                s = fmadd(-lh[i * n_r + c], col[c], s);
                            }
                            let v = s * id_i;
                            col[i] = v;
                            inv_lower[i * n_r + j] = v;
                            let av = v.abs();
                            col_l1 += av;
                            row_l1[i] += av;
                            col_sq = fmadd(v, v, col_sq);
                        }
                        if !ok {
                            break;
                        }
                        max_col_l1 = max_col_l1.max(col_l1);
                        sum_sq += col_sq;
                    }
                }
                if ok && sum_sq.is_finite() && lh_fro_sq.is_finite() {
                    let lh_fro = lh_fro_sq.sqrt();
                    let lh_max_col_l1 = lh_col_l1.into_iter().fold(0.0f64, f64::max);
                    let lh_schur = (lh_max_col_l1 * lh_max_row_l1).sqrt();
                    let m_l_raw = if lh_schur.is_finite() {
                        lh_fro.min(lh_schur)
                    } else {
                        lh_fro
                    };
                    let m_l = m_l_raw * (1.0 + ((n_r + 4) as f64) * f64::EPSILON);

                    let fro = sum_sq.sqrt();
                    let max_row_l1 = row_l1.into_iter().fold(0.0f64, f64::max);
                    let schur = (max_col_l1 * max_row_l1).sqrt();
                    let m_x_raw = if schur.is_finite() {
                        fro.min(schur)
                    } else {
                        fro
                    };
                    let m_x_hat = m_x_raw * (1.0 + ((2 * n_r + 8) as f64) * f64::EPSILON);

                    let nu = ((n_r + 2) as f64) * (0.5 * f64::EPSILON);
                    let gamma_n2 = if nu >= 0.5 {
                        f64::INFINITY
                    } else {
                        nu / (1.0 - nu)
                    };
                    let rho = gamma_n2 * m_l * m_x_hat;
                    if !rho.is_finite() || rho >= 0.5 {
                        (f64::INFINITY, Vec::new(), f64::INFINITY, f64::INFINITY)
                    } else {
                        let bnd = m_x_hat / (1.0 - rho);
                        if bnd.is_finite() {
                            (bnd, inv_lower, rho, m_x_hat)
                        } else {
                            (f64::INFINITY, Vec::new(), f64::INFINITY, f64::INFINITY)
                        }
                    }
                } else {
                    (f64::INFINITY, Vec::new(), f64::INFINITY, f64::INFINITY)
                }
            } else {
                (f64::INFINITY, Vec::new(), f64::INFINITY, f64::INFINITY)
            }
        } else {
            (f64::INFINITY, Vec::new(), f64::INFINITY, f64::INFINITY)
        };
        let u_raw_f_shift_err_l2 = if exact_zero_center {
            0.0
        } else if h_diag_safe && n_orig == n_r {
            let mut s2 = 0.0f64;
            for i in 0..n_r {
                let fth_orig_row = &prob.raw.f_th[i * p_orig..(i + 1) * p_orig];
                let mut fth_c_abs = 0.0f64;
                for j in 0..p_orig {
                    fth_c_abs += (fth_orig_row[j] * prob.theta_center[j]).abs();
                }
                let ei = f64::EPSILON * (f_norm_orig[i].abs() + prob.raw.f[i].abs() + fth_c_abs);
                let v = ei * inv_lh_diag[i];
                s2 = fmadd(v, v, s2);
            }
            if s2.is_finite() {
                s2.sqrt() * (1.0 + higham_gamma_kkt(n_r + 4))
            } else {
                f64::INFINITY
            }
        } else if !h_red_is_diag
            && n_orig == n_r
            && inv_lh_lower.len() == n_r * n_r
            && inv_lh_rho < 0.5
        {
            let mut f_err_vec = vec![0.0f64; n_r];
            for i in 0..n_r {
                let fth_orig_row = &prob.raw.f_th[i * p_orig..(i + 1) * p_orig];
                let mut fth_c_abs = 0.0f64;
                for j in 0..p_orig {
                    fth_c_abs += (fth_orig_row[j] * prob.theta_center[j]).abs();
                }
                f_err_vec[i] =
                    f64::EPSILON * (f_norm_orig[i].abs() + prob.raw.f[i].abs() + fth_c_abs);
            }
            bound_inv_lh_l2_raw(
                prob,
                false,
                &inv_lh_diag,
                inv_lh_fro,
                &inv_lh_lower,
                inv_lh_rho,
                &f_err_vec,
            )
        } else if inv_lh_fro.is_finite() {
            inv_lh_fro * (n_r as f64).sqrt() * max_raw_f_shift_err
        } else {
            f64::INFINITY
        };
        let mut u_fth_col_errs = vec![0.0f64; p];
        if !all_cols_pow2 && n_r > 0 {
            let mut f_col_err = vec![0.0f64; n_r];
            for (fj, &is_p2) in col_is_pow2.iter().enumerate() {
                if is_p2 {
                    continue;
                }
                for i in 0..n_r {
                    let av = prob.f_th_red[i * p + fj].abs();
                    let sub = if av != 0.0 && av < 1e-290 {
                        1e-300
                    } else {
                        0.0
                    };
                    f_col_err[i] = f64::EPSILON * av + sub;
                }
                u_fth_col_errs[fj] = bound_inv_lh_l2_raw(
                    prob,
                    h_red_is_diag,
                    &inv_lh_diag,
                    inv_lh_fro,
                    &inv_lh_lower,
                    inv_lh_rho,
                    &f_col_err,
                );
            }
        }
        let u_raw_f_th_scale_err_l2 = if all_cols_pow2 || p == 0 {
            0.0
        } else {
            overflow_safe_l2(&u_fth_col_errs) * (1.0 + higham_gamma_kkt(p + 4))
        };
        let whiten_err = WhitenErrorPrecomp::compute(
            prob,
            h_red_is_diag,
            tier1_a_u_valid,
            &a_u_norms,
            &a_ineq_norms,
            &w_input_scale,
            u_shift_mag,
            inv_lh_fro,
            &inv_lh_lower,
            inv_lh_rho,
            inv_lh_m_x_hat,
            exact_zero_center,
            &col_is_pow2,
            u_raw_f_shift_err_l2,
            &u_fth_col_errs,
        );
        let (z_shift_c_norm, z_shift_th_fro) = if h_diag_safe {
            match (prob.u_shift_c.as_deref(), prob.u_shift_th.as_deref()) {
                (Some(uc), Some(ut)) => {
                    let mut zc2 = 0.0f64;
                    let mut zt2 = 0.0f64;
                    for j in 0..n_r {
                        let id = inv_lh_diag[j];
                        let zcj = uc[j] * id;
                        zc2 = fmadd(zcj, zcj, zc2);
                        for t in 0..p {
                            let ztj = ut[j * p + t] * id;
                            zt2 = fmadd(ztj, ztj, zt2);
                        }
                    }
                    let pad_c = 1.0 + higham_gamma_kkt(n_r + 4);
                    let pad_t = 1.0 + higham_gamma_kkt(n_r * p + 4);
                    (zc2.sqrt() * pad_c, zt2.sqrt() * pad_t)
                }
                _ => (0.0, 0.0),
            }
        } else {
            (0.0, 0.0)
        };

        let eq = if prob.raw.n_eq > 0 {
            Some(EqPrecomp::compute(
                prob,
                eq_qr.as_ref(),
                raw_h_inf,
                &f_norm_orig,
                &f_th_norm_orig,
                max_raw_f_shift_err,
                exact_zero_center,
                &col_is_pow2,
                inv_lh_fro,
                tier1_a_u_valid,
                &a_u_norms,
                &w_input_scale,
                u_shift_mag,
            ))
        } else {
            None
        };

        let (dropped_ineq_cs, dropped_ineq_cs_valid) =
            if prob.raw.n_eq == 0 && prob.rank_eq == 0 && m < prob.raw.m && n_r == n_orig {
                let n_dropped = prob.raw.m - m;
                if n_dropped <= 64 {
                    let mut retained = vec![false; prob.raw.m];
                    for &oi in &prob.ineq_orig_indices {
                        if oi < prob.raw.m {
                            retained[oi] = true;
                        }
                    }
                    let u = 0.5 * f64::EPSILON;
                    let pad_n4 = 1.0 + higham_gamma_kkt(n_orig + 4);
                    let pad_p4 = 1.0 + higham_gamma_kkt(p + 4);
                    let mut out = Vec::with_capacity(n_dropped);
                    let mut ok = true;
                    for oi in 0..prob.raw.m {
                        if retained[oi] {
                            continue;
                        }
                        let a_l2 =
                            overflow_safe_l2(&prob.raw.a[oi * n_orig..(oi + 1) * n_orig]) * pad_n4;
                        let bth_orig_row = &prob.raw.b_th[oi * p_orig..(oi + 1) * p_orig];
                        let (bt_hi, bt_lo) = eft_dot(bth_orig_row, &prob.theta_center);
                        let (s_hi, s_lo) = two_sum(prob.raw.b[oi], bt_hi);
                        let b_norm = s_hi + (s_lo + bt_lo);
                        let mut row_b_err = if !exact_zero_center {
                            let bth_c_abs: f64 = (0..p_orig)
                                .map(|j| (bth_orig_row[j] * prob.theta_center[j]).abs())
                                .sum();
                            f64::EPSILON * (prob.raw.b[oi].abs() + bth_c_abs)
                        } else {
                            0.0
                        };
                        let mut bth_scaled_buf = [0.0f64; 32];
                        let mut bth_scaled_vec = Vec::new();
                        let bth_scaled: &mut [f64] = if p <= 32 {
                            &mut bth_scaled_buf[..p]
                        } else {
                            bth_scaled_vec.resize(p, 0.0);
                            &mut bth_scaled_vec[..]
                        };
                        for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                            let v = prob.raw.b_th[oi * p_orig + orig_j] * prob.theta_scale[orig_j];
                            bth_scaled[fj] = v;
                            if !col_is_pow2[fj] {
                                let av = v.abs();
                                let sub = if av != 0.0 && av < 1e-290 {
                                    1e-300
                                } else {
                                    0.0
                                };
                                row_b_err += f64::EPSILON * av + sub;
                            }
                        }
                        let b_th_l2 = overflow_safe_l2(bth_scaled) * pad_p4;
                        let b_lo = b_norm - 2.0 * row_b_err - 4.0 * u * b_norm.abs() - 1e-300;
                        if !a_l2.is_finite() || !b_th_l2.is_finite() || !b_lo.is_finite() {
                            ok = false;
                            break;
                        }
                        out.push((a_l2, b_th_l2, b_lo));
                    }
                    if ok {
                        (out, true)
                    } else {
                        (Vec::new(), false)
                    }
                } else {
                    (Vec::new(), false)
                }
            } else {
                (Vec::new(), prob.raw.n_eq == 0 && m == prob.raw.m)
            };

        Self {
            inv_lh_diag,
            inv_lh_lower,
            whiten_err,
            eq,
            eq_qr,
            a_u_unit,
            m_pad8,
            au_wt_aosoa8_f32,
            w_const_unit,
            w_const_unit_f32,
            w_th_unit,
            has_au_f32,
            w_th_norms_f32_hi,
            w_th_unit_l1_f32_hi,
            w_const_abs_f32_hi,
            w_input_scale_f32_hi,
            f32_soa_valid,
            w_th_norms,
            w_th_unit_l1,
            a_u_norms,
            a_ineq_norms,
            b_th_ineq_norms,
            u_shift_mag,
            w_input_scale,
            raw_h_inf,
            h_red_inf,
            f_norm_orig,
            f_th_norm_orig,
            fth_s_inf,
            bth_s_inf,
            nullspace_row_l1_max,
            l_h_fro,
            inv_lh_fro,
            h_red_is_diag,
            h_diag_safe,
            h_diag_exact_ortho_safe,
            tier1_a_u_valid,
            z_shift_c_norm,
            z_shift_th_fro,
            f_red_norm,
            f_th_red_fro,
            f_th_red_col_l2,
            f_th_red_col_l2_sum,
            u_shift_c_norm,
            u_shift_th_fro,
            max_a_ineq_norm,
            max_a_u_norm,
            max_b_th_ineq_norm,
            max_b_ineq_abs,
            max_w_const_abs,
            max_w_th_raw_norm,
            max_const_raw_b_abs,
            max_raw_b_shift_err,
            max_raw_b_th_scale_err,
            max_raw_f_shift_err,
            max_raw_f_th_scale_err,
            u_raw_f_shift_err_l2,
            u_raw_f_th_scale_err_l2,
            dropped_ineq_cs,
            dropped_ineq_cs_valid,
        }
    }

    #[inline]
    pub(crate) fn eff_cond_lh(&self, prob: &NormalizedProblem<'_>) -> f64 {
        if self.h_red_is_diag {
            1.0
        } else {
            prob.cond_l_h.max(1.0)
        }
    }

    /// Certified dimensionless whitening constant `c_w`:
    /// - Diagonal `H`: `dim_fac * eps`;
    /// - Dense `H` with valid startup-measured `WhitenErrorPrecomp`: `whiten_err.c_w_eff`;
    /// - Fail-closed fallback: `dim_fac * eps * cond_lh^2`.
    #[inline]
    pub(crate) fn whiten_c_w(&self, prob: &NormalizedProblem<'_>) -> f64 {
        let dim_fac = 16.0_f64.max((prob.n_red + prob.p_eff) as f64);
        if self.h_red_is_diag {
            dim_fac * f64::EPSILON
        } else if self.whiten_err.valid {
            self.whiten_err.c_w_eff
        } else {
            let c = prob.cond_l_h.max(1.0);
            dim_fac * f64::EPSILON * (c * c)
        }
    }

    /// Certified effective whitening scale (`1.0` on diagonal `H`, `whiten_err.whiten_cond_eff` on
    /// valid dense `H`, or conservative `prob.cond_l_h.max(1.0)` on fail-closed dense `H`).
    #[inline]
    pub(crate) fn whiten_cond_eff(&self, prob: &NormalizedProblem<'_>) -> f64 {
        if self.h_red_is_diag {
            1.0
        } else if self.whiten_err.valid {
            self.whiten_err.whiten_cond_eff
        } else {
            prob.cond_l_h.max(1.0)
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        (self.inv_lh_diag.capacity()
            + self.inv_lh_lower.capacity()
            + self.a_u_unit.capacity()
            + self.w_const_unit.capacity()
            + self.w_th_unit.capacity()
            + self.w_th_norms.capacity()
            + self.w_th_unit_l1.capacity()
            + self.a_u_norms.capacity()
            + self.a_ineq_norms.capacity()
            + self.b_th_ineq_norms.capacity()
            + self.w_input_scale.capacity()
            + self.f_norm_orig.capacity()
            + self.f_th_norm_orig.capacity()
            + self.f_th_red_col_l2.capacity())
            * 8
            + (self.au_wt_aosoa8_f32.capacity()
                + self.w_const_unit_f32.capacity()
                + self.has_au_f32.capacity()
                + self.w_th_norms_f32_hi.capacity()
                + self.w_th_unit_l1_f32_hi.capacity()
                + self.w_const_abs_f32_hi.capacity()
                + self.w_input_scale_f32_hi.capacity())
                * 4
            + self.whiten_err.memory_bytes()
            + self.eq.as_ref().map_or(0, EqPrecomp::memory_bytes)
            + self.eq_qr.as_ref().map_or(0, |(qr, norms)| {
                (qr.qr.capacity() + qr.tau.capacity() + norms.capacity()) * 8
                    + qr.perm.capacity() * std::mem::size_of::<usize>()
            })
            + self.dropped_ineq_cs.capacity() * std::mem::size_of::<(f64, f64, f64)>()
    }
}

/// Round a non-negative `f64` upward to the nearest `f32`, failing closed to `f32::INFINITY`
/// if the input is non-finite or overflows `f32`.
#[inline(always)]
pub(crate) fn f64_to_f32_nonneg_hi(v: f64) -> f32 {
    if !v.is_finite() {
        return f32::INFINITY;
    }
    if v <= 0.0 {
        return 0.0f32;
    }
    let f = v as f32;
    if !f.is_finite() {
        f32::INFINITY
    } else if (f as f64) < v {
        if f == 0.0 {
            f32::from_bits(1)
        } else {
            f32::from_bits(f.to_bits() + 1)
        }
    } else {
        f
    }
}

/// Sound upper bound on ||L_H^{-1} r||_2 given coordinatewise bounds |r_i| <= r_ub[i].
///
/// - On diagonal H, computes the exact weighted norm sqrt(sum_i (r_ub[i] / sqrt(h_ii))^2).
/// - On dense H, uses the certified startup lower-triangular inverse inv_lh_lower (X_hat) with
///   its proved Neumann spectral residual inv_lh_rho < 0.5:
///   ||L_H^{-1} r||_2 <= |||X_hat| r_ub||_2 * (1 + gamma_{2n+6}) + inv_lh_fro * inv_lh_rho * ||r_ub||_2,
///   clamped by inv_lh_fro * ||r_ub||_2. Completely eliminates the exponential M-matrix inverse blowup.
/// - Fails closed to `f64::INFINITY` if any entry or factor is non-finite or non-positive.
#[inline(never)]
pub(crate) fn bound_inv_lh_l2_raw(
    prob: &NormalizedProblem<'_>,
    h_red_is_diag: bool,
    inv_lh_diag: &[f64],
    inv_lh_fro: f64,
    inv_lh_lower: &[f64],
    inv_lh_rho: f64,
    r_ub: &[f64],
) -> f64 {
    let n_red = prob.n_red;
    if r_ub.len() != n_red {
        return f64::INFINITY;
    }
    if n_red == 0 {
        return 0.0;
    }
    if h_red_is_diag {
        if inv_lh_diag.len() != n_red {
            return f64::INFINITY;
        }
        let mut sum_sq = 0.0f64;
        for i in 0..n_red {
            let ri = r_ub[i];
            let id = inv_lh_diag[i];
            if !ri.is_finite() || ri < 0.0 || !id.is_finite() || id <= 0.0 {
                return f64::INFINITY;
            }
            let v = ri * id;
            sum_sq = fmadd(v, v, sum_sq);
        }
        if sum_sq.is_finite() {
            sum_sq.sqrt() * (1.0 + ((n_red + 4) as f64) * (0.5 * f64::EPSILON))
        } else {
            f64::INFINITY
        }
    } else {
        if !inv_lh_fro.is_finite() || inv_lh_fro < 0.0 {
            return f64::INFINITY;
        }
        let mut r_max = 0.0f64;
        for &ri in r_ub {
            if !ri.is_finite() || ri < 0.0 {
                return f64::INFINITY;
            }
            if ri > r_max {
                r_max = ri;
            }
        }
        if r_max == 0.0 {
            return 0.0;
        }
        let inv_rmax = 1.0 / r_max;
        let mut r_sq_sc = 0.0f64;
        for &ri in r_ub {
            let s = ri * inv_rmax;
            r_sq_sc = fmadd(s, s, r_sq_sc);
        }
        let r_l2 = r_max * r_sq_sc.sqrt() * (1.0 + higham_gamma_kkt(n_red + 4));
        let fro_bound = inv_lh_fro * r_l2;
        if !r_l2.is_finite() || !fro_bound.is_finite() {
            return f64::INFINITY;
        }
        if inv_lh_lower.len() == n_red * n_red
            && inv_lh_rho.is_finite()
            && (0.0..0.5).contains(&inv_lh_rho)
        {
            let mut stack_y = [0.0f64; 64];
            let mut heap_y = Vec::new();
            let y_abs: &mut [f64] = if n_red <= 64 {
                &mut stack_y[..n_red]
            } else {
                heap_y.resize(n_red, 0.0);
                &mut heap_y[..]
            };
            let mut y_max = 0.0f64;
            let mut ok = true;
            for i in 0..n_red {
                let x_row = &inv_lh_lower[i * n_red..=i * n_red + i];
                let mut s = 0.0f64;
                for j in 0..=i {
                    s = fmadd(x_row[j].abs(), r_ub[j] * inv_rmax, s);
                }
                if !s.is_finite() {
                    ok = false;
                    break;
                }
                y_abs[i] = s;
                if s > y_max {
                    y_max = s;
                }
            }
            if ok {
                let y_l2 = if y_max == 0.0 {
                    0.0
                } else {
                    let inv_ymax = 1.0 / y_max;
                    let mut y_sq_sc = 0.0f64;
                    for &yi in y_abs.iter() {
                        let s = yi * inv_ymax;
                        y_sq_sc = fmadd(s, s, y_sq_sc);
                    }
                    r_max * y_max * y_sq_sc.sqrt()
                };
                let tight = (y_l2 * (1.0 + higham_gamma_kkt(2 * n_red + 8))
                    + inv_lh_fro * inv_lh_rho * r_l2
                    + (n_red as f64) * 1e-300)
                    * (1.0 + 4.0 * f64::EPSILON);
                if tight.is_finite() {
                    return fro_bound.min(tight);
                }
            }
        }
        fro_bound
    }
}
