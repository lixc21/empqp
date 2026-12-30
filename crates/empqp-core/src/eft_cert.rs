//! Compensated `f64` dot products, dual Chebyshev upper-bound certification, and original-space KKT verification.
//!
//! # Architectural Boundary
//! Provides Neumaier compensated inner products (`neumaier_dot`, `neumaier_dot_with_err`), weak-duality
//! Chebyshev ball radius upper bounds (`cert_below_from_y_f64`), and zero-trust original-coordinate
//! scaled KKT residual verification (`verify_kkt_orig`).
//!
//! # Primary Types & Entry Points
//! - [`KktResiduals`]: Componentwise primal, dual, stationarity, and complementarity residuals.
//! - [`neumaier_dot`] & [`neumaier_dot_with_err`]: Inlined compensated dot products with running error bounds.
//! - [`cert_below_from_y_f64`] & [`verify_kkt_orig_ws`]: Rigorous dual-radius and KKT residual verifiers.

use crate::cpu::fmadd;
use crate::eft::{eft_affine_eval, eft_dot_value};
use crate::types::{MpqpRaw, MpqpRawView};

/// Neumaier compensated dot product `sum_i a[i] * b[i]`.
#[inline(always)]
pub fn neumaier_dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for i in 0..a.len() {
        let term = a[i] * b[i];
        let t = sum + term;
        if sum.abs() >= term.abs() {
            c += (sum - t) + term;
        } else {
            c += (term - t) + sum;
        }
        sum = t;
    }
    sum + c
}

/// Neumaier dot product returning `(value, certified_abs_error_bound)`.
#[inline(always)]
pub fn neumaier_dot_with_err(a: &[f64], b: &[f64]) -> (f64, f64) {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    let mut abs_sum = 0.0f64;
    for i in 0..a.len() {
        let term = a[i] * b[i];
        abs_sum += term.abs();
        let t = sum + term;
        if sum.abs() >= term.abs() {
            c += (sum - t) + term;
        } else {
            c += (term - t) + sum;
        }
        sum = t;
    }
    let val = sum + c;
    (val, 2.5e-16 * (val.abs() + abs_sum) + 1e-300)
}

/// Zero-allocation slice entrypoint for `cert_below_from_y_f64` (`ws.len() >= 3 * p`).
#[allow(clippy::too_many_arguments)]
pub fn cert_below_from_y_f64_ws(
    a_rows: &[f64],
    b: &[f64],
    row_norms: &[f64],
    row_err_norm: &[f64],
    q: usize,
    p: usize,
    y: &[f64],
    ws: &mut [f64],
) -> Option<f64> {
    debug_assert_eq!(a_rows.len(), q * p);
    debug_assert_eq!(b.len(), q);
    debug_assert_eq!(row_norms.len(), q);
    debug_assert_eq!(row_err_norm.len(), q);
    debug_assert_eq!(y.len(), q);
    assert!(
        ws.len() >= 3 * p,
        "cert_below_from_y_f64_ws requires ws.len() >= 3 * p"
    );

    let (mut s_norm, mut s_c) = (0.0f64, 0.0f64);
    for i in 0..q {
        let (yi, ni) = (y[i], row_norms[i]);
        if yi > 0.0 && ni > 0.0 {
            let term = yi * ni;
            let t = s_norm + term;
            if s_norm.abs() >= term.abs() {
                s_c += (s_norm - t) + term;
            } else {
                s_c += (term - t) + s_norm;
            }
            s_norm = t;
        }
    }
    s_norm += s_c;
    if !s_norm.is_finite() || s_norm <= 0.0 {
        return None;
    }

    ws[..3 * p].fill(0.0);
    let (g, rest) = ws[..3 * p].split_at_mut(p);
    let (g_c, g_abs) = rest.split_at_mut(p);
    let (mut sum_yb, mut sum_yb_c, mut abs_yb, mut sum_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for i in 0..q {
        let (yi, ni) = (y[i], row_norms[i]);
        if yi <= 0.0 || ni <= 0.0 {
            continue;
        }
        let yhat = yi / s_norm;
        if !yhat.is_finite() {
            return None;
        }
        let yb = yhat * b[i];
        abs_yb += yb.abs();
        let t = sum_yb + yb;
        if sum_yb.abs() >= yb.abs() {
            sum_yb_c += (sum_yb - t) + yb;
        } else {
            sum_yb_c += (yb - t) + sum_yb;
        }
        sum_yb = t;

        let w_norm = (yi * ni) / s_norm;
        sum_err = fmadd(w_norm, row_err_norm[i].max(0.0), sum_err);

        let row = &a_rows[i * p..(i + 1) * p];
        for j in 0..p {
            let term = yhat * row[j];
            g_abs[j] += term.abs();
            let tj = g[j] + term;
            if g[j].abs() >= term.abs() {
                g_c[j] += (g[j] - tj) + term;
            } else {
                g_c[j] += (term - tj) + g[j];
            }
            g[j] = tj;
        }
    }

    let yb_total = sum_yb + sum_yb_c;
    let (mut g_l1, mut g_abs_sum) = (0.0f64, 0.0f64);
    for j in 0..p {
        g_l1 += (g[j] + g_c[j]).abs();
        g_abs_sum += g_abs[j];
    }

    let eps_neumaier = ((p + q + 16) as f64)
        * 1.12e-16
        * (yb_total.abs() + abs_yb + g_l1 + g_abs_sum + sum_err + 1.0)
        + 1e-300;
    let r_upper = yb_total + g_l1 + sum_err + eps_neumaier;
    r_upper.is_finite().then_some(r_upper)
}

/// Certified dual upper bound `r_upper_64` on normalized Chebyshev radius over `theta in [-1, 1]^p`.
pub fn cert_below_from_y_f64(
    a_rows: &[f64],
    b: &[f64],
    row_norms: &[f64],
    row_err_norm: &[f64],
    q: usize,
    p: usize,
    y: &[f64],
) -> Option<f64> {
    let mut stack_ws = [0.0f64; 96];
    if p <= 32 {
        cert_below_from_y_f64_ws(
            a_rows,
            b,
            row_norms,
            row_err_norm,
            q,
            p,
            y,
            &mut stack_ws[..3 * p],
        )
    } else {
        let mut ws = vec![0.0f64; 3 * p];
        cert_below_from_y_f64_ws(a_rows, b, row_norms, row_err_norm, q, p, y, &mut ws)
    }
}

/// Componentwise scaled KKT residual breakdown in original problem coordinates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct KktResiduals {
    pub primal: f64,
    pub dual: f64,
    pub comp: f64,
    pub stationarity: f64,
    pub s_p: f64,
    pub s_d: f64,
    pub max_scaled: f64,
}

/// Zero-allocation original-coordinate KKT residual verifier on a borrowed [`MpqpRawView`]
/// (`ws.len() >= raw.m + 2 * raw.n`).
pub fn verify_kkt_orig_view_ws(
    raw: MpqpRawView<'_>,
    theta: &[f64],
    z: &[f64],
    lambda: &[f64],
    ws: &mut [f64],
) -> KktResiduals {
    assert_eq!(theta.len(), raw.p);
    assert_eq!(z.len(), raw.n);
    assert_eq!(lambda.len(), raw.m);
    let (n, m, p) = (raw.n, raw.m, raw.p);
    assert!(
        ws.len() >= m + 2 * n,
        "verify_kkt_orig_view_ws requires ws.len() >= m + 2*n"
    );
    let nonfinite_kkt = || KktResiduals {
        primal: f64::INFINITY,
        dual: f64::INFINITY,
        comp: f64::INFINITY,
        stationarity: f64::INFINITY,
        s_p: f64::INFINITY,
        s_d: f64::INFINITY,
        max_scaled: f64::INFINITY,
    };
    if !theta.iter().all(|v| v.is_finite())
        || !z.iter().all(|v| v.is_finite())
        || !lambda.iter().all(|v| v.is_finite())
    {
        return nonfinite_kkt();
    }

    let (m_buf, rest) = ws.split_at_mut(m);
    let (grad, h_row) = rest[..2 * n].split_at_mut(n);

    let mut rhs_inf = 0.0f64;
    for i in 0..m {
        let r = eft_affine_eval(raw.b[i], &raw.b_th[i * p..(i + 1) * p], theta);
        if !r.is_finite() {
            return nonfinite_kkt();
        }
        m_buf[i] = r;
        rhs_inf = rhs_inf.max(r.abs());
    }
    let s_p = 1.0 + rhs_inf;

    let mut h_inf = 0.0f64;
    for i in 0..n {
        let mut row_s = 0.0;
        for j in 0..n {
            row_s += raw.h_sym(i, j).abs();
        }
        if !row_s.is_finite() {
            return nonfinite_kkt();
        }
        h_inf = h_inf.max(row_s);
    }

    let mut lin_inf = 0.0f64;
    for i in 0..n {
        let c_i = eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], theta);
        if !c_i.is_finite() {
            return nonfinite_kkt();
        }
        lin_inf = lin_inf.max(c_i.abs());
        grad[i] = c_i;
    }
    let s_d = 1.0 + h_inf + lin_inf;
    let s_pd = s_p * s_d;
    if !s_p.is_finite() || !s_d.is_finite() || !s_pd.is_finite() {
        return nonfinite_kkt();
    }

    let (mut eq_ptr, mut max_primal, mut max_dual, mut max_comp) = (0usize, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..m {
        while eq_ptr < raw.eq.len() && (raw.eq[eq_ptr] as usize) < i {
            eq_ptr += 1;
        }
        let is_eq = eq_ptr < raw.eq.len() && (raw.eq[eq_ptr] as usize) == i;
        let az = eft_dot_value(&raw.a[i * n..(i + 1) * n], z);
        let resid = az - m_buf[i];
        let comp_i = (lambda[i] * resid).abs();
        if !resid.is_finite() || !comp_i.is_finite() {
            return nonfinite_kkt();
        }
        max_primal = max_primal.max(if is_eq { resid.abs() } else { resid.max(0.0) });
        if !is_eq {
            max_dual = max_dual.max((-lambda[i]).max(0.0));
        }
        max_comp = max_comp.max(comp_i);
    }

    let col_a = m_buf;
    let mut max_stat = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            h_row[j] = raw.h_sym(i, j);
        }
        let hz = eft_dot_value(h_row, z);
        for k in 0..m {
            col_a[k] = raw.a[k * n + i];
        }
        let atl = eft_dot_value(col_a, lambda);
        let stat_i = (hz + grad[i] + atl).abs();
        if !stat_i.is_finite() {
            return nonfinite_kkt();
        }
        max_stat = max_stat.max(stat_i);
    }

    let primal = max_primal / s_p;
    let dual = max_dual / s_d;
    let comp = max_comp / s_pd;
    let stationarity = max_stat / s_d;
    if !primal.is_finite() || !dual.is_finite() || !comp.is_finite() || !stationarity.is_finite() {
        return nonfinite_kkt();
    }
    let max_scaled = primal.max(dual).max(comp).max(stationarity);
    KktResiduals {
        primal,
        dual,
        comp,
        stationarity,
        s_p,
        s_d,
        max_scaled,
    }
}

/// Independently verify original-coordinate KKT residuals on a borrowed [`MpqpRawView`].
pub fn verify_kkt_orig_view(
    raw: MpqpRawView<'_>,
    theta: &[f64],
    z: &[f64],
    lambda: &[f64],
) -> KktResiduals {
    let needed = raw.m + 2 * raw.n;
    let mut stack_ws = [0.0f64; 192];
    if needed <= 192 {
        verify_kkt_orig_view_ws(raw, theta, z, lambda, &mut stack_ws[..needed])
    } else {
        let mut ws = vec![0.0f64; needed];
        verify_kkt_orig_view_ws(raw, theta, z, lambda, &mut ws)
    }
}

/// Zero-allocation original-coordinate KKT residual verifier (`ws.len() >= raw.m + 2 * raw.n`).
#[inline]
pub fn verify_kkt_orig_ws(
    raw: &MpqpRaw,
    theta: &[f64],
    z: &[f64],
    lambda: &[f64],
    ws: &mut [f64],
) -> KktResiduals {
    verify_kkt_orig_view_ws(raw.as_view(), theta, z, lambda, ws)
}

/// Independently verify original-coordinate KKT residuals directly on `&MpqpRaw`.
#[inline]
pub fn verify_kkt_orig(raw: &MpqpRaw, theta: &[f64], z: &[f64], lambda: &[f64]) -> KktResiduals {
    verify_kkt_orig_view(raw.as_view(), theta, z, lambda)
}
