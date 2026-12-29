//! Certified SPD Cholesky inversion, stack Banach LDLT conditioning bounds, partial-pivoted LU
//! with 106-bit EFT iterative refinement, Higham M-matrix certificates, and single-factorization
//! KKT affine-law solves.

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::{eft_affine_sub, eft_dot, two_sum};
use empqp_core::linalg::{cholesky_lower, cholesky_solve_in_place, RowEquilibratedKktSolver};
use empqp_core::types::MpqpRaw;

use crate::index::simd_index;

/// Exact stack-only (`1 <= k <= 32`) Banach-lemma certification of `||M_{WW}^{-1}||_inf`
/// and `cond_ratio <= min(1 / kappa_inf(M_{WW}), 1 / kappa_2(M_{WW}))` from `LDL^T` factors
/// when the `O(k^2)` M-matrix recursion overestimates conditioning on dense well-conditioned active sets.
///
/// Caches `M_{WW}` on stack, verifies symmetry consistency `||M_{WW} - M_{WW}^T||_inf * ||M_{WW}^{-1}||_inf <= 1e-12`,
/// forms unit lower-triangular `Y_hat ~ L^{-1}`, symmetric `X_hat = Y_hat^T D^{-1} Y_hat`, and
/// certifies `eta_cert = up * ||I - M_{WW} X_hat||_inf + 4*(k+1)*u * ||M_{WW}||_inf_ub * ||X_hat||_inf_ub < 0.5`.
/// Fails closed to `None` on any non-finite intermediate, excessive asymmetry, or `eta_cert >= 0.5`.
#[cold]
#[inline(never)]
pub(super) fn banach_certify_ldlt_bounds(
    m_mat: &[f64],
    m_pad: usize,
    act: &[u32],
    l: &[f64],
    d_inv: &[f64],
) -> Option<(f64, f64)> {
    let k = act.len();
    if k == 0 || k > 32 || l.len() < k * k || d_inv.len() < k {
        return None;
    }
    let mut m_sub = [0.0f64; 32 * 32];
    for i in 0..k {
        let row_base = (act[i] as usize).checked_mul(m_pad)?;
        let mi = m_mat.get(row_base..row_base.checked_add(m_pad)?)?;
        for j in 0..k {
            let v = *mi.get(act[j] as usize)?;
            if !v.is_finite() {
                return None;
            }
            m_sub[i * k + j] = v;
        }
    }
    let mut y_inv = [0.0f64; 32 * 32];
    for col in 0..k {
        y_inv[col * k + col] = 1.0;
        for i in (col + 1)..k {
            let mut s = 0.0f64;
            for t in col..i {
                s = fmadd(l[i * k + t], y_inv[t * k + col], s);
            }
            let val = -s;
            if !val.is_finite() {
                return None;
            }
            y_inv[i * k + col] = val;
        }
    }
    let mut x_inv = [0.0f64; 32 * 32];
    for i in 0..k {
        for j in i..k {
            let mut s = 0.0f64;
            for t in j..k {
                let prod = d_inv[t] * y_inv[t * k + j];
                s = fmadd(y_inv[t * k + i], prod, s);
            }
            if !s.is_finite() {
                return None;
            }
            x_inv[i * k + j] = s;
            x_inv[j * k + i] = s;
        }
    }
    let mut m_inf = 0.0f64;
    let mut x_inf = 0.0f64;
    let mut r_inf = 0.0f64;
    let mut asym_inf = 0.0f64;
    for i in 0..k {
        let m_row = &m_sub[i * k..(i + 1) * k];
        let mut rm = 0.0f64;
        let mut rx = 0.0f64;
        let mut rr = 0.0f64;
        let mut ra = 0.0f64;
        for j in 0..k {
            let mij = m_row[j];
            let mji = m_sub[j * k + i];
            let xij = x_inv[i * k + j];
            if !xij.is_finite() {
                return None;
            }
            rm += mij.abs();
            rx += xij.abs();
            let adiff = (mij - mji).abs();
            if !adiff.is_finite() {
                return None;
            }
            ra += adiff;
            let mut dot = 0.0f64;
            for t in 0..k {
                dot = fmadd(m_row[t], x_inv[t * k + j], dot);
            }
            let delta = if i == j { 1.0 } else { 0.0 };
            let diff = (delta - dot).abs();
            if !diff.is_finite() {
                return None;
            }
            rr += diff;
        }
        if !rm.is_finite() || !rx.is_finite() || !rr.is_finite() || !ra.is_finite() {
            return None;
        }
        m_inf = m_inf.max(rm);
        x_inf = x_inf.max(rx);
        r_inf = r_inf.max(rr);
        asym_inf = asym_inf.max(ra);
    }
    if !(m_inf > 0.0 && x_inf > 0.0) {
        return None;
    }
    let u = 0.5 * f64::EPSILON;
    let kf = (k + 1) as f64;
    let up = 1.0 + 4.0 * kf * u;
    let m_inf_ub = m_inf * up;
    let x_inf_ub = x_inf * up;
    let asym_ub = asym_inf * up;
    let prod_ub = m_inf_ub * x_inf_ub;
    if !(m_inf_ub.is_finite()
        && x_inf_ub.is_finite()
        && asym_ub.is_finite()
        && prod_ub.is_finite()
        && prod_ub > 0.0)
    {
        return None;
    }
    let eta_cert = up * r_inf + 4.0 * kf * u * prod_ub;
    if !(eta_cert.is_finite() && eta_cert < 0.5) {
        return None;
    }
    let denom_lb = (1.0 - eta_cert) - 2.0 * u;
    if !(denom_lb > 0.0) {
        return None;
    }
    let inv_norm_ub = (x_inf_ub / denom_lb) * (1.0 + 2.0 * u);
    let asym_prod = asym_ub * inv_norm_ub;
    if !(inv_norm_ub.is_finite()
        && inv_norm_ub > 0.0
        && asym_prod.is_finite()
        && asym_prod <= 1e-12)
    {
        return None;
    }
    // Bound both ||M||_1 <= ||M||_inf + ||M - M^T||_inf and
    // ||M^{-1}||_1 <= ||M^{-1}||_inf / (1 - ||M - M^T||_inf * ||M^{-1}||_inf),
    // certifying `cond_ratio <= min(1 / kappa_inf(M), 1 / kappa_2(M))` even under slight asymmetry.
    let m_1_ub = (m_inf_ub + asym_ub) * (1.0 + 2.0 * u);
    let inv_1_denom = (1.0 - asym_prod) - 2.0 * u;
    if !(m_1_ub.is_finite() && m_1_ub > 0.0 && inv_1_denom > 0.0) {
        return None;
    }
    let inv_1_ub = (inv_norm_ub / inv_1_denom) * (1.0 + 2.0 * u);
    let kappa_ub = m_1_ub * inv_1_ub;
    if !(inv_1_ub.is_finite() && kappa_ub.is_finite() && kappa_ub > 0.0) {
        return None;
    }
    let cond_ratio = ((1.0 - 2.0 * u) / kappa_ub).min(1.0);
    if cond_ratio.is_finite() && cond_ratio > 0.0 {
        Some((cond_ratio, inv_norm_ub))
    } else {
        None
    }
}

/// Cholesky inverse of a symmetric positive-definite `d x d` matrix with bit-exact
/// symmetrization, 1-step offline 106-bit EFT iterative refinement (`inv_new = inv + inv * R`),
/// and rigorous 106-bit EFT Banach-lemma certification (`R = I - S * X_hat`).
///
/// Returns `(inv, cond_ratio, inv_inf_ub, inv_err_inf_ub)` where:
/// - `inv` is bit-exact symmetric (`inv[i*d + j] == inv[j*d + i]`);
/// - `cond_ratio <= 1 / kappa_inf(S) <= 1 / kappa_2(S)` without exponential M-matrix inflation;
/// - `inv_inf_ub >= ||S^{-1}||_inf` and `inv_err_inf_ub >= ||inv - S^{-1}||_inf`;
/// - Fails closed to `(0.0, +Inf, +Inf)` whenever `eta_cert >= 0.5` or any term is non-finite.
pub(super) fn invert_sym_pd(d: usize, s: &[f64]) -> Option<(Vec<f64>, f64, f64, f64)> {
    if d == 0 {
        return Some((Vec::new(), 1.0, 0.0, 0.0));
    }
    let mut l = vec![0.0f64; d * d];
    cholesky_lower(s, d, &mut l).ok()?;
    for i in 0..d {
        let lii = l[i * d + i];
        let sii = s[i * d + i];
        if !(lii > 1e-7 && lii.is_finite() && sii > 0.0 && sii.is_finite()) {
            return None;
        }
    }
    let mut inv = vec![0.0f64; d * d];
    let mut inv_cols = vec![0.0f64; d * d];
    let mut rhs = vec![0.0f64; d];
    for col in 0..d {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        cholesky_solve_in_place(&l, d, &mut rhs);
        for i in 0..d {
            inv[i * d + col] = rhs[i];
        }
    }
    // Symmetrize `inv` BEFORE the 106-bit EFT Banach residual check so `h_inv` / `me_inv` is
    // bit-exact symmetric (`||inv||_1 == ||inv||_inf`) and `inv_err_inf_ub` certifies the exact
    // symmetrized inverse.
    for i in 0..d {
        inv_cols[i * d + i] = inv[i * d + i];
        for j in (i + 1)..d {
            let sym = 0.5 * (inv[i * d + j] + inv[j * d + i]);
            inv[i * d + j] = sym;
            inv[j * d + i] = sym;
            inv_cols[j * d + i] = sym;
            inv_cols[i * d + j] = sym;
        }
    }
    let s_inf = matrix_inf_norm(s, d);
    let mut r_cols = vec![0.0f64; d * d];
    let mut r_inf = 0.0f64;
    for i in 0..d {
        let s_row = &s[i * d..(i + 1) * d];
        let mut row_sum = 0.0f64;
        for j in 0..d {
            let delta = if i == j { 1.0 } else { 0.0 };
            let r_ij = eft_affine_sub(delta, s_row, &inv_cols[j * d..(j + 1) * d]);
            if !r_ij.is_finite() {
                row_sum = f64::INFINITY;
                break;
            }
            r_cols[j * d + i] = r_ij;
            row_sum += r_ij.abs();
        }
        if !row_sum.is_finite() {
            r_inf = f64::INFINITY;
            break;
        }
        if row_sum > r_inf {
            r_inf = row_sum;
        }
    }
    // One-step offline 106-bit EFT iterative refinement (`inv_new = inv + inv * R`,
    // `R = I - S * inv`), re-symmetrized and adopted ONLY when all entries are finite and the
    // refined 106-bit EFT residual norm `r_inf_new` is strictly smaller than `r_inf`.
    if r_inf.is_finite() && r_inf > 0.0 && inv.iter().all(|v| v.is_finite()) {
        let mut inv_new = vec![0.0f64; d * d];
        let mut ir_fin = true;
        for i in 0..d {
            let inv_row = &inv[i * d..(i + 1) * d];
            for j in 0..d {
                let r_col = &r_cols[j * d..(j + 1) * d];
                let mut corr = 0.0f64;
                for t in 0..d {
                    corr = fmadd(inv_row[t], r_col[t], corr);
                }
                let v = inv_row[j] + corr;
                if !v.is_finite() {
                    ir_fin = false;
                    break;
                }
                inv_new[i * d + j] = v;
            }
            if !ir_fin {
                break;
            }
        }
        if ir_fin {
            let mut inv_cols_new = vec![0.0f64; d * d];
            for i in 0..d {
                let diag = inv_new[i * d + i];
                if !diag.is_finite() {
                    ir_fin = false;
                    break;
                }
                inv_cols_new[i * d + i] = diag;
                for j in (i + 1)..d {
                    let sym = 0.5 * (inv_new[i * d + j] + inv_new[j * d + i]);
                    if !sym.is_finite() {
                        ir_fin = false;
                        break;
                    }
                    inv_new[i * d + j] = sym;
                    inv_new[j * d + i] = sym;
                    inv_cols_new[j * d + i] = sym;
                    inv_cols_new[i * d + j] = sym;
                }
                if !ir_fin {
                    break;
                }
            }
            if ir_fin {
                let mut r_inf_new = 0.0f64;
                for i in 0..d {
                    let s_row = &s[i * d..(i + 1) * d];
                    let mut row_sum = 0.0f64;
                    for j in 0..d {
                        let delta = if i == j { 1.0 } else { 0.0 };
                        let r_ij =
                            eft_affine_sub(delta, s_row, &inv_cols_new[j * d..(j + 1) * d]).abs();
                        if !r_ij.is_finite() {
                            row_sum = f64::INFINITY;
                            break;
                        }
                        row_sum += r_ij;
                    }
                    if !row_sum.is_finite() {
                        r_inf_new = f64::INFINITY;
                        break;
                    }
                    if row_sum > r_inf_new {
                        r_inf_new = row_sum;
                    }
                }
                let x_inf_new = matrix_inf_norm(&inv_new, d);
                if r_inf_new.is_finite() && x_inf_new.is_finite() && r_inf_new < r_inf {
                    inv = inv_new;
                    r_inf = r_inf_new;
                }
            }
        }
    }
    let x_inf = matrix_inf_norm(&inv, d);
    let u = 0.5 * f64::EPSILON;
    let df = (d + 1) as f64;
    let prod = s_inf * x_inf;
    let eta_cert =
        if s_inf.is_finite() && x_inf.is_finite() && prod.is_finite() && r_inf.is_finite() {
            let e = (1.0 + 4.0 * df * u) * r_inf + 4.0 * df * df * u * u * (1.0 + prod);
            if e.is_finite() {
                e
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
    let (cond_ratio, inv_inf_ub, inv_err_inf_ub) =
        if s_inf > 0.0 && x_inf > 0.0 && prod.is_finite() && prod > 0.0 && eta_cert < 0.5 {
            let up = 1.0 + 4.0 * df * u;
            let s_inf_ub = s_inf * up;
            let x_inf_ub = x_inf * up;
            let prod_ub = s_inf_ub * x_inf_ub;
            let denom_lb = (1.0 - eta_cert) - 2.0 * u;
            if denom_lb > 0.0 && prod_ub.is_finite() && prod_ub > 0.0 {
                let cr = denom_lb / prod_ub;
                let i_ub = (x_inf_ub / denom_lb) * (1.0 + 2.0 * u);
                let e_ub = ((eta_cert / denom_lb) * x_inf_ub) * (1.0 + 4.0 * u);
                if cr.is_finite() && cr > 0.0 && i_ub.is_finite() && e_ub.is_finite() {
                    (cr.min(1.0), i_ub, e_ub)
                } else {
                    (0.0, f64::INFINITY, f64::INFINITY)
                }
            } else {
                (0.0, f64::INFINITY, f64::INFINITY)
            }
        } else {
            (0.0, f64::INFINITY, f64::INFINITY)
        };
    Some((inv, cond_ratio, inv_inf_ub, inv_err_inf_ub))
}

/// Forward/backward triangular solve `P A = L U => L y = P rhs, U out = y` on packed `lu`.
#[inline]
pub(super) fn lu_solve_packed(
    lu: &[f64],
    piv: &[usize],
    d: usize,
    rhs: &[f64],
    y: &mut [f64],
    out: &mut [f64],
) {
    for i in 0..d {
        let mut s = rhs[piv[i]];
        for j in 0..i {
            s = fmadd(-lu[i * d + j], y[j], s);
        }
        y[i] = s;
    }
    for i in (0..d).rev() {
        let mut s = y[i];
        for j in (i + 1)..d {
            s = fmadd(-lu[i * d + j], out[j], s);
        }
        out[i] = s / lu[i * d + i];
    }
}

/// Unified stack-backed partial-pivoted LU factorization (`d <= N_STACK` uses zero heap allocations)
/// with forward/backsolve, transpose solve (`A^T x = rhs`), and 106-bit EFT iterative refinement.
pub(super) struct SmallPivotedLu<const N_STACK: usize, const N2: usize> {
    d: usize,
    lu_stack: [f64; N2],
    piv_stack: [usize; N_STACK],
    lu_heap: Vec<f64>,
    piv_heap: Vec<usize>,
}

impl<const N_STACK: usize, const N2: usize> SmallPivotedLu<N_STACK, N2> {
    #[inline]
    fn slices(&self) -> (&[f64], &[usize]) {
        if self.d <= N_STACK {
            (&self.lu_stack[..self.d * self.d], &self.piv_stack[..self.d])
        } else {
            (&self.lu_heap, &self.piv_heap)
        }
    }

    pub(super) fn factor(a: &[f64], d: usize, piv_tol: f64) -> Option<Self> {
        Self::factor_with_tier(a, d, piv_tol, CpuTier::Scalar)
    }

    pub(super) fn factor_with_tier(
        a: &[f64],
        d: usize,
        piv_tol: f64,
        tier: CpuTier,
    ) -> Option<Self> {
        let mut this = Self {
            d,
            lu_stack: [0.0; N2],
            piv_stack: [0; N_STACK],
            lu_heap: Vec::new(),
            piv_heap: Vec::new(),
        };
        if d == 0 {
            return Some(this);
        }
        let (lu, piv): (&mut [f64], &mut [usize]) = if d <= N_STACK {
            this.lu_stack[..d * d].copy_from_slice(&a[..d * d]);
            for i in 0..d {
                this.piv_stack[i] = i;
            }
            (&mut this.lu_stack[..d * d], &mut this.piv_stack[..d])
        } else {
            this.lu_heap.extend_from_slice(&a[..d * d]);
            this.piv_heap.extend(0..d);
            (&mut this.lu_heap, &mut this.piv_heap)
        };
        if !simd_index::pivoted_lu_factor_f64(lu, piv, d, piv_tol, tier) {
            return None;
        }
        Some(this)
    }

    pub(super) fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        let d = self.d;
        let (lu, piv) = self.slices();
        let mut y_stack = [0.0f64; N_STACK];
        let mut y_heap = Vec::new();
        let y: &mut [f64] = if d <= N_STACK {
            &mut y_stack[..d]
        } else {
            y_heap.resize(d, 0.0);
            &mut y_heap
        };
        lu_solve_packed(lu, piv, d, rhs, y, out);
    }

    /// Solve `A^T out = rhs` using `P A = L U => A^T = U^T L^T P`.
    pub(super) fn solve_t(&self, rhs: &[f64], out: &mut [f64]) {
        let d = self.d;
        let (lu, piv) = self.slices();
        let mut y_stack = [0.0f64; N_STACK];
        let mut x_stack = [0.0f64; N_STACK];
        let mut y_heap = Vec::new();
        let mut x_heap = Vec::new();
        let (y, x): (&mut [f64], &mut [f64]) = if d <= N_STACK {
            (&mut y_stack[..d], &mut x_stack[..d])
        } else {
            y_heap.resize(d, 0.0);
            x_heap.resize(d, 0.0);
            (&mut y_heap, &mut x_heap)
        };
        for i in 0..d {
            let mut s = rhs[i];
            for j in 0..i {
                s = fmadd(-lu[j * d + i], y[j], s);
            }
            y[i] = s / lu[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = y[i];
            for j in (i + 1)..d {
                s = fmadd(-lu[j * d + i], x[j], s);
            }
            x[i] = s;
        }
        for i in 0..d {
            out[piv[i]] = x[i];
        }
    }

    pub(super) fn refine_eft_ir(
        &self,
        orig_a: &[f64],
        rhs: &[f64],
        x: &mut [f64],
        iters: usize,
    ) -> bool {
        let d = self.d;
        if !x[..d].iter().all(|v| v.is_finite()) {
            return false;
        }
        let mut res_stack = [0.0f64; N_STACK];
        let mut dx_stack = [0.0f64; N_STACK];
        let mut res_heap = Vec::new();
        let mut dx_heap = Vec::new();
        let (res, dx): (&mut [f64], &mut [f64]) = if d <= N_STACK {
            (&mut res_stack[..d], &mut dx_stack[..d])
        } else {
            res_heap.resize(d, 0.0);
            dx_heap.resize(d, 0.0);
            (&mut res_heap, &mut dx_heap)
        };
        for _iter in 0..iters {
            let mut max_r = 0.0f64;
            for i in 0..d {
                let r = eft_affine_sub(rhs[i], &orig_a[i * d..(i + 1) * d], &x[..d]);
                if !r.is_finite() {
                    return false;
                }
                res[i] = r;
                max_r = max_r.max(r.abs());
            }
            if max_r == 0.0 {
                break;
            }
            self.solve(res, dx);
            let mut changed = false;
            for i in 0..d {
                let x_new = x[i] + dx[i];
                if !x_new.is_finite() {
                    return false;
                }
                if x_new != x[i] {
                    changed = true;
                }
                x[i] = x_new;
            }
            if !changed {
                break;
            }
        }
        true
    }

    #[inline]
    pub(super) fn inv_inf_norm_ub(&self) -> f64 {
        let (lu, _) = self.slices();
        lu_inv_inf_norm_ub(lu, self.d)
    }

    pub(super) fn refine_t_eft_ir(
        &self,
        orig_a: &[f64],
        rhs: &[f64],
        x: &mut [f64],
        iters: usize,
    ) -> bool {
        let d = self.d;
        if !x[..d].iter().all(|v| v.is_finite()) {
            return false;
        }
        let mut res_stack = [0.0f64; N_STACK];
        let mut dx_stack = [0.0f64; N_STACK];
        let mut col_stack = [0.0f64; N_STACK];
        let mut res_heap = Vec::new();
        let mut dx_heap = Vec::new();
        let mut col_heap = Vec::new();
        let (res, dx, col): (&mut [f64], &mut [f64], &mut [f64]) = if d <= N_STACK {
            (&mut res_stack[..d], &mut dx_stack[..d], &mut col_stack[..d])
        } else {
            res_heap.resize(d, 0.0);
            dx_heap.resize(d, 0.0);
            col_heap.resize(d, 0.0);
            (&mut res_heap, &mut dx_heap, &mut col_heap)
        };
        for _ in 0..iters {
            let mut max_r = 0.0f64;
            for i in 0..d {
                for j in 0..d {
                    col[j] = orig_a[j * d + i];
                }
                let r = eft_affine_sub(rhs[i], col, &x[..d]);
                if !r.is_finite() {
                    return false;
                }
                res[i] = r;
                max_r = max_r.max(r.abs());
            }
            if max_r == 0.0 {
                break;
            }
            self.solve_t(res, dx);
            for i in 0..d {
                x[i] += dx[i];
            }
            if !x[..d].iter().all(|v| v.is_finite()) {
                return false;
            }
        }
        true
    }

    fn scaled_residual(orig_a: &[f64], rhs: &[f64], x: &[f64], d: usize, a_inf: f64) -> f64 {
        if !a_inf.is_finite() {
            return f64::INFINITY;
        }
        let mut rhs_inf = 0.0f64;
        let mut x_inf = 0.0f64;
        let mut max_r = 0.0f64;
        for i in 0..d {
            if !rhs[i].is_finite() || !x[i].is_finite() {
                return f64::INFINITY;
            }
            let r = eft_affine_sub(rhs[i], &orig_a[i * d..(i + 1) * d], &x[..d]).abs();
            if !r.is_finite() {
                return f64::INFINITY;
            }
            rhs_inf = rhs_inf.max(rhs[i].abs());
            x_inf = x_inf.max(x[i].abs());
            max_r = max_r.max(r);
        }
        max_r / (1.0 + rhs_inf + a_inf * x_inf)
    }
}

/// Dimensionless LU + 3-step 106-bit EFT-IR contraction threshold (`rho_ir^4 <= 1e-16 < u = 2^-53`).
pub(crate) const LU_IR_CERT_RHO_MAX: f64 = 1e-4;

/// Offline Banach LU + 4-step 106-bit EFT-IR fast contraction threshold
/// (`rho_ir^4 <= 1e-20 << u = 2^-53`, paired with online EFT-RHS re-solve).
pub(crate) const LU_IR_BANACH_FAST_RHO_MAX: f64 = 1e-5;

/// Maximum 106-bit EFT-IR iterations executed online for fast Banach Tier-0+ active sets.
pub(crate) const LU_IR_BANACH_FAST_MAX_ITERS: usize = 4;

/// Offline Banach LU + 18-step 106-bit EFT-IR contraction threshold
/// (`rho_ir^18 = 1e-18 << u = 2^-53`, paired with online EFT-RHS re-solve).
pub(crate) const LU_IR_BANACH_RHO_MAX: f64 = 0.1;

/// Maximum 106-bit EFT-IR iterations executed online for slow Banach Tier-0+ active sets.
pub(crate) const LU_IR_BANACH_MAX_ITERS: usize = 18;

/// Full offline Banach-lemma LU + 106-bit EFT-IR certificate for packed partial-pivoted factors
/// `P K ~ L_hat U_hat`, supplying tight `||L_hat^{-1}||_inf` and `||U_hat^{-1}||_inf` bounds
/// for domain-wide non-overflow certification without Higham M-matrix `2^d` inflation.
#[derive(Copy, Clone, Debug)]
pub(crate) struct BanachLuCert {
    pub rho_ir: f64,
    pub inv_inf_ub: f64,
    pub l_inf_ub: f64,
    pub u_inf_ub: f64,
    pub l_inv_ub: f64,
    pub u_inv_ub: f64,
}

/// Deterministic upper bound on `DualSimplexLp` simplex iterations inside
/// `verify_primal_degenerate_active_set`'s cone-membership LP (`nv = ka + 1`).
#[inline]
pub(crate) fn degen_cone_lp_max_iters(nv: usize) -> usize {
    nv.saturating_mul(16).clamp(64, 512)
}

/// Higham M-matrix inverse-norm and EFT-IR contraction bounds derived from packed LU factors.
#[derive(Copy, Clone, Debug)]
pub(crate) struct LuCertBounds {
    pub inv_inf_ub: f64,
    pub rho_ir: f64,
    pub v_max: f64,
    pub l_inf: f64,
    pub u_inf: f64,
}

impl LuCertBounds {
    const INFINITE: Self = Self {
        inv_inf_ub: f64::INFINITY,
        rho_ir: f64::INFINITY,
        v_max: f64::INFINITY,
        l_inf: f64::INFINITY,
        u_inf: f64::INFINITY,
    };
}

/// Rigorous `O(d^2)` Higham M-matrix bounds on `||A^{-1}||_inf` and the 106-bit EFT-IR
/// contraction factor `rho_ir = eta_solve / (1 - eta_solve)` from packed partial-pivoted `L U`
/// factors (Higham, *Accuracy and Stability of Numerical Algorithms*, Thm 8.11).
///
/// Fails closed to `LuCertBounds::INFINITE` on any zero/non-finite diagonal, overflow, or
/// `eta_solve >= 0.5`.
pub(crate) fn lu_cert_bounds(lu: &[f64], d: usize) -> LuCertBounds {
    if d == 0 {
        return LuCertBounds {
            inv_inf_ub: 0.0,
            rho_ir: 0.0,
            v_max: 0.0,
            l_inf: 0.0,
            u_inf: 0.0,
        };
    }
    let step_up = 1.0 + 4.0 * (d as f64) * f64::EPSILON;
    let mut v_stack = [0.0f64; 64];
    let mut w_stack = [0.0f64; 64];
    let mut v_heap = Vec::new();
    let mut w_heap = Vec::new();
    let (v, w): (&mut [f64], &mut [f64]) = if d <= 64 {
        (&mut v_stack[..d], &mut w_stack[..d])
    } else {
        v_heap.resize(d, 0.0);
        w_heap.resize(d, 0.0);
        (&mut v_heap, &mut w_heap)
    };

    let mut v_max = 0.0f64;
    let mut l_inf = 1.0f64;
    for i in 0..d {
        let mut s = 1.0f64;
        let mut row_l = 1.0f64;
        for j in 0..i {
            let lij = lu[i * d + j].abs();
            if !lij.is_finite() {
                return LuCertBounds::INFINITE;
            }
            s = fmadd(lij, v[j], s);
            row_l += lij;
        }
        let vi = s * step_up;
        if !vi.is_finite() || !row_l.is_finite() {
            return LuCertBounds::INFINITE;
        }
        v[i] = vi;
        if vi > v_max {
            v_max = vi;
        }
        if row_l > l_inf {
            l_inf = row_l;
        }
    }

    let mut w_max = 0.0f64;
    let mut u_inf = 0.0f64;
    for i in (0..d).rev() {
        let diag = lu[i * d + i].abs();
        if !(diag > 0.0 && diag.is_finite()) {
            return LuCertBounds::INFINITE;
        }
        let mut s = 1.0f64;
        let mut row_u = diag;
        for j in (i + 1)..d {
            let uij = lu[i * d + j].abs();
            if !uij.is_finite() {
                return LuCertBounds::INFINITE;
            }
            s = fmadd(uij, w[j], s);
            row_u += uij;
        }
        let wi = (s / diag) * step_up;
        if !wi.is_finite() || !row_u.is_finite() {
            return LuCertBounds::INFINITE;
        }
        w[i] = wi;
        if wi > w_max {
            w_max = wi;
        }
        if row_u > u_inf {
            u_inf = row_u;
        }
    }

    let inv_hat = (v_max * w_max) * step_up;
    if !inv_hat.is_finite() {
        return LuCertBounds::INFINITE;
    }
    // Combined LU factorization + triangular-solve backward error:
    // `||Delta A_solve||_inf <= 4*d*eps * ||L||_inf * ||U||_inf`.
    let eta_solve = inv_hat * (4.0 * (d as f64) * f64::EPSILON * l_inf * u_inf);
    if !eta_solve.is_finite() || eta_solve >= 0.5 {
        return LuCertBounds::INFINITE;
    }
    let denom = 1.0 - eta_solve;
    let inv_inf_ub = inv_hat / denom;
    let rho_ir = eta_solve / denom;
    if inv_inf_ub.is_finite() && rho_ir.is_finite() {
        LuCertBounds {
            inv_inf_ub,
            rho_ir,
            v_max,
            l_inf,
            u_inf,
        }
    } else {
        LuCertBounds::INFINITE
    }
}

/// Rigorous `O(d^2)` Higham M-matrix upper bound on `||A^{-1}||_inf` from packed partial-pivoted
/// `L U` factors (Higham, *Accuracy and Stability of Numerical Algorithms*, Thm 8.11), including
/// outward rounding and Banach perturbation guard against LU pivot-growth backward error.
///
/// Fails closed to `f64::INFINITY` on any zero/non-finite diagonal, overflow, or excessive growth.
#[inline]
pub(crate) fn lu_inv_inf_norm_ub(lu: &[f64], d: usize) -> f64 {
    lu_cert_bounds(lu, d).inv_inf_ub
}

/// Offline Banach-lemma LU + 106-bit EFT-IR certification for packed partial-pivoted factors
/// `P K ~ L_hat U_hat` (`d <= 48`), eliminating Higham M-matrix `2^d` overestimation.
///
/// Explicitly forms unit lower-triangular `Y_hat ~ L_hat^{-1}` and upper-triangular
/// `Z_hat ~ U_hat^{-1}` to certify `||L_hat^{-1}||_inf <= l_inv_ub`,
/// `||U_hat^{-1}||_inf <= u_inv_ub`, exact 106-bit EFT factorization residual
/// `||P K - L_hat U_hat||_inf <= e_lu_ub`, and single-step EFT-IR contraction factor `rho_ir`.
///
/// When `rho_fast_target > 0.0` (finite) and the submultiplicative `U_hat^{-1} L_hat^{-1}` bound
/// already certifies `rho_lu <= rho_fast_target`, skips Step 5 (`X_hat = Z_hat * Y_hat` 106-bit
/// EFT product) to accelerate offline certification. Passing `rho_fast_target = 0.0` always runs Step 5
/// to obtain the tightest `inv_inf_ub` and `rho_ir`.
///
/// Fails closed to `None` on invalid/duplicate permutations, `d > 48`, zero/non-finite pivots,
/// non-finite intermediates, or Banach residual `>= 0.5`.
pub(crate) fn banach_certify_lu_ir_full(
    kmat: &[f64],
    lu: &[f64],
    piv: &[usize],
    d: usize,
    rho_fast_target: f64,
) -> Option<BanachLuCert> {
    if d == 0 {
        return Some(BanachLuCert {
            rho_ir: 0.0,
            inv_inf_ub: 0.0,
            l_inf_ub: 0.0,
            u_inf_ub: 0.0,
            l_inv_ub: 0.0,
            u_inv_ub: 0.0,
        });
    }
    if d > 48 || kmat.len() < d * d || lu.len() < d * d || piv.len() < d {
        return None;
    }
    let mut seen = [false; 48];
    for &p_i in &piv[..d] {
        if p_i >= d || seen[p_i] {
            return None;
        }
        seen[p_i] = true;
    }

    let u = 0.5 * f64::EPSILON;
    let omega0 = f64::MIN_POSITIVE;
    let df = (d + 1) as f64;
    let up = 1.0 + 4.0 * df * u;
    let du = (d as f64) * u;
    let g_d = du / (1.0 - du);
    let m_eft = ((2 * d + 2) as f64) * u;
    let g_eft = m_eft / (1.0 - m_eft);
    let eps_eft = (4.0 * g_eft * g_eft) * (1.0 + 4.0 * u);
    let uf_eft = 32.0 * df * omega0;

    // 1. Outward-rounded infinity norms of `L_hat` and `U_hat`, plus `l_row_l1` and `u_col_inf`.
    let mut l_row_l1 = [0.0f64; 48];
    let mut u_col_inf = [0.0f64; 48];
    let mut l_inf = 1.0f64;
    let mut u_inf = 0.0f64;
    for i in 0..d {
        let diag = lu[i * d + i];
        if !(diag != 0.0 && diag.is_finite()) {
            return None;
        }
        let mut rl = 1.0f64;
        for j in 0..i {
            let v = lu[i * d + j].abs();
            if !v.is_finite() {
                return None;
            }
            rl += v;
        }
        let mut ru = 0.0f64;
        for j in i..d {
            let v = lu[i * d + j].abs();
            if !v.is_finite() {
                return None;
            }
            ru += v;
            if v > u_col_inf[j] {
                u_col_inf[j] = v;
            }
        }
        if !(rl.is_finite() && ru.is_finite()) {
            return None;
        }
        l_row_l1[i] = rl;
        l_inf = l_inf.max(rl);
        u_inf = u_inf.max(ru);
    }
    let l_inf_ub = l_inf * up + (d as f64) * omega0;
    let u_inf_ub = u_inf * up + (d as f64) * omega0;
    if !(l_inf_ub > 0.0 && l_inf_ub.is_finite() && u_inf_ub > 0.0 && u_inf_ub.is_finite()) {
        return None;
    }

    // 2. Explicit unit lower-triangular inverse `Y_hat ~ L_hat^{-1}` + Banach certification.
    let mut y_inv = [0.0f64; 48 * 48];
    for col in 0..d {
        y_inv[col * d + col] = 1.0;
        for i in (col + 1)..d {
            let mut s = 0.0f64;
            for t in col..i {
                s = fmadd(lu[i * d + t], y_inv[t * d + col], s);
            }
            let val = -s;
            if !val.is_finite() {
                return None;
            }
            y_inv[i * d + col] = val;
        }
    }
    let mut y_inf = 0.0f64;
    let mut res_l = 0.0f64;
    for i in 0..d {
        let mut ry = 1.0f64;
        let mut rr = 0.0f64;
        for j in 0..i {
            ry += y_inv[i * d + j].abs();
            let mut dot = y_inv[i * d + j];
            for t in j..i {
                dot = fmadd(lu[i * d + t], y_inv[t * d + j], dot);
            }
            let diff = dot.abs();
            if !diff.is_finite() {
                return None;
            }
            rr += diff;
        }
        if !(ry.is_finite() && rr.is_finite()) {
            return None;
        }
        y_inf = y_inf.max(ry);
        res_l = res_l.max(rr);
    }
    let y_inf_ub = y_inf * up + (d as f64) * omega0;
    let eta_l = up * res_l + 4.0 * df * u * (l_inf_ub * y_inf_ub) + ((d * d) as f64) * omega0;
    let denom_l = (1.0 - eta_l) - 2.0 * u;
    if !(y_inf_ub.is_finite() && eta_l.is_finite() && eta_l < 0.25 && denom_l > 0.0) {
        return None;
    }
    let l_inv_ub = (y_inf_ub / denom_l) * (1.0 + 2.0 * u);
    if !(l_inv_ub > 0.0 && l_inv_ub.is_finite()) {
        return None;
    }

    // 3. Explicit upper-triangular inverse `Z_hat ~ U_hat^{-1}` + Banach certification.
    let mut z_inv = [0.0f64; 48 * 48];
    for col in 0..d {
        let inv_diag = 1.0 / lu[col * d + col];
        if !inv_diag.is_finite() {
            return None;
        }
        z_inv[col * d + col] = inv_diag;
        for i in (0..col).rev() {
            let mut s = 0.0f64;
            for t in (i + 1)..=col {
                s = fmadd(lu[i * d + t], z_inv[t * d + col], s);
            }
            let val = -s / lu[i * d + i];
            if !val.is_finite() {
                return None;
            }
            z_inv[i * d + col] = val;
        }
    }
    let mut z_inf = 0.0f64;
    let mut res_u = 0.0f64;
    for i in 0..d {
        let mut rz = 0.0f64;
        let mut rr = 0.0f64;
        for j in i..d {
            rz += z_inv[i * d + j].abs();
            let mut dot = 0.0f64;
            for t in i..=j {
                dot = fmadd(lu[i * d + t], z_inv[t * d + j], dot);
            }
            let delta = if i == j { 1.0 } else { 0.0 };
            let diff = (delta - dot).abs();
            if !diff.is_finite() {
                return None;
            }
            rr += diff;
        }
        if !(rz.is_finite() && rr.is_finite()) {
            return None;
        }
        z_inf = z_inf.max(rz);
        res_u = res_u.max(rr);
    }
    let z_inf_ub = z_inf * up + (d as f64) * omega0;
    let eta_u = up * res_u + 4.0 * df * u * (u_inf_ub * z_inf_ub) + ((d * d) as f64) * omega0;
    let denom_u = (1.0 - eta_u) - 2.0 * u;
    if !(z_inf_ub.is_finite() && eta_u.is_finite() && eta_u < 0.25 && denom_u > 0.0) {
        return None;
    }
    let u_inv_ub = (z_inf_ub / denom_u) * (1.0 + 2.0 * u);
    if !(u_inv_ub > 0.0 && u_inv_ub.is_finite()) {
        return None;
    }

    // 4. Exact 106-bit EFT factorization residual `e_lu_ub >= ||P K - L_hat U_hat||_inf`.
    let mut l_row_buf = [0.0f64; 48];
    let mut u_col_buf = [0.0f64; 48];
    let mut pk_row_l1 = [0.0f64; 48];
    let mut e_lu_inf = 0.0f64;
    for i in 0..d {
        for t in 0..i {
            l_row_buf[t] = lu[i * d + t];
        }
        l_row_buf[i] = 1.0;
        let l_l1_ub = l_row_l1[i] * up;
        if !l_l1_ub.is_finite() {
            return None;
        }
        let pk_row = &kmat[piv[i] * d..(piv[i] + 1) * d];
        let mut rpk = 0.0f64;
        let mut re = 0.0f64;
        for j in 0..d {
            let pk_ij = pk_row[j];
            if !pk_ij.is_finite() {
                return None;
            }
            rpk += pk_ij.abs();
            let len = i.min(j) + 1;
            for t in 0..len {
                u_col_buf[t] = lu[t * d + j];
            }
            let (dot_hi, dot_lo) = eft_dot(&l_row_buf[..len], &u_col_buf[..len]);
            if !(dot_hi.is_finite() && dot_lo.is_finite()) {
                return None;
            }
            let abs_dot_ub = l_l1_ub * u_col_inf[j];
            if !abs_dot_ub.is_finite() {
                return None;
            }
            let (s, e) = two_sum(pk_ij, -dot_hi);
            let diff = s + (e - dot_lo);
            if !diff.is_finite() {
                return None;
            }
            let err_ij = 2.0 * u * diff.abs() + eps_eft * (pk_ij.abs() + abs_dot_ub) + uf_eft;
            if !err_ij.is_finite() {
                return None;
            }
            re += diff.abs() + err_ij;
        }
        if !(rpk.is_finite() && re.is_finite()) {
            return None;
        }
        pk_row_l1[i] = rpk;
        e_lu_inf = e_lu_inf.max(re);
    }
    let e_lu_ub = e_lu_inf * up + (d as f64) * omega0;
    if !e_lu_ub.is_finite() {
        return None;
    }

    // Submultiplicative `U_hat^{-1} L_hat^{-1}` inverse bound and combined LU + triangular-solve
    // backward perturbation:
    // `Delta A_solve = (L_hat U_hat - P K) + Delta L U_hat + L_hat Delta U + Delta L Delta U`.
    let lu_inv_ub = (u_inv_ub * l_inv_ub) * (1.0 + 4.0 * u);
    let eta_fac = lu_inv_ub * e_lu_ub;
    let denom_fac = (1.0 - eta_fac) - 2.0 * u;
    let inv_from_lu =
        if lu_inv_ub.is_finite() && eta_fac.is_finite() && eta_fac < 0.5 && denom_fac > 0.0 {
            let ub = (lu_inv_ub / denom_fac) * (1.0 + 4.0 * u);
            (ub > 0.0 && ub.is_finite()).then_some(ub)
        } else {
            None
        };

    let tri_bw_ub = ((2.0 * g_d + g_d * g_d) * (l_inf_ub * u_inf_ub)) * (1.0 + 4.0 * u);
    let delta_a_solve_ub = (e_lu_ub + tri_bw_ub) * (1.0 + 4.0 * u);
    if !delta_a_solve_ub.is_finite() {
        return None;
    }

    let compute_rho_1 = |inv_ub: f64| -> Option<f64> {
        let eta_solve = inv_ub * delta_a_solve_ub;
        let denom_s = (1.0 - eta_solve) - 2.0 * u;
        if eta_solve.is_finite() && eta_solve < 0.5 && denom_s > 0.0 {
            let r = (eta_solve / denom_s) * (1.0 + 4.0 * u);
            (r >= 0.0 && r.is_finite()).then_some(r)
        } else {
            None
        }
    };

    let eta_l_sol = g_d * l_inv_ub * l_inf_ub;
    let eta_u_sol = g_d * u_inv_ub * u_inf_ub;
    let denom_ls = (1.0 - eta_l_sol) - 2.0 * u;
    let denom_us = (1.0 - eta_u_sol) - 2.0 * u;
    let rho_2 = if eta_l_sol.is_finite()
        && eta_u_sol.is_finite()
        && eta_l_sol < 0.25
        && eta_u_sol < 0.25
        && denom_ls > 0.0
        && denom_us > 0.0
    {
        let inv_pert = (u_inv_ub / denom_us) * (l_inv_ub / denom_ls) * (1.0 + 8.0 * u);
        let r = inv_pert * delta_a_solve_ub * (1.0 + 4.0 * u);
        (r >= 0.0 && r.is_finite()).then_some(r)
    } else {
        None
    };

    let min_opt = |a: Option<f64>, b: Option<f64>| -> Option<f64> {
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        }
    };

    let rho_lu = inv_from_lu.and_then(|inv_lu| min_opt(compute_rho_1(inv_lu), rho_2));

    // Step-5 fast skip: bypass `X_hat = Z_hat * Y_hat` 106-bit EFT multiplication whenever
    // `inv_from_lu` and `rho_lu` already satisfy `rho_lu <= rho_fast_target` (`> 0.0`).
    if rho_fast_target.is_finite() && rho_fast_target > 0.0 {
        if let (Some(inv_lu), Some(r_lu)) = (inv_from_lu, rho_lu) {
            if r_lu <= rho_fast_target {
                return Some(BanachLuCert {
                    rho_ir: r_lu,
                    inv_inf_ub: inv_lu,
                    l_inf_ub,
                    u_inf_ub,
                    l_inv_ub,
                    u_inv_ub,
                });
            }
        }
    }

    // 5. Direct `X_hat = Z_hat * Y_hat` (column-major) + 106-bit EFT Banach bound on `||K^{-1}||_inf`,
    //    paired with the submultiplicative `U_hat^{-1} L_hat^{-1}` bound (keep tighter).
    let mut x_cols = [0.0f64; 48 * 48];
    let mut x_col_inf = [0.0f64; 48];
    let mut x_ok = true;
    'build_x: for j in 0..d {
        let mut c_inf = 0.0f64;
        for i in 0..d {
            let mut s = 0.0f64;
            for t in i.max(j)..d {
                s = fmadd(z_inv[i * d + t], y_inv[t * d + j], s);
            }
            if !s.is_finite() {
                x_ok = false;
                break 'build_x;
            }
            x_cols[j * d + i] = s;
            c_inf = c_inf.max(s.abs());
        }
        x_col_inf[j] = c_inf;
    }
    let inv_from_x = if x_ok {
        let mut x_inf = 0.0f64;
        let mut ek_inf = 0.0f64;
        let mut ok = true;
        for i in 0..d {
            let pk_row = &kmat[piv[i] * d..(piv[i] + 1) * d];
            let pk_l1_ub = pk_row_l1[i] * up;
            if !pk_l1_ub.is_finite() {
                ok = false;
                break;
            }
            let mut rx = 0.0f64;
            let mut re = 0.0f64;
            for j in 0..d {
                let x_col = &x_cols[j * d..(j + 1) * d];
                rx += x_col[i].abs();
                let (dot_hi, dot_lo) = eft_dot(pk_row, x_col);
                if !(dot_hi.is_finite() && dot_lo.is_finite()) {
                    ok = false;
                    break;
                }
                let abs_dot_ub = pk_l1_ub * x_col_inf[j];
                if !abs_dot_ub.is_finite() {
                    ok = false;
                    break;
                }
                let delta = if i == j { 1.0 } else { 0.0 };
                let (s, e) = two_sum(delta, -dot_hi);
                let diff = s + (e - dot_lo);
                if !diff.is_finite() {
                    ok = false;
                    break;
                }
                let err_ij = 2.0 * u * diff.abs() + eps_eft * (delta + abs_dot_ub) + uf_eft;
                if !err_ij.is_finite() {
                    ok = false;
                    break;
                }
                re += diff.abs() + err_ij;
            }
            if !ok || !(rx.is_finite() && re.is_finite()) {
                ok = false;
                break;
            }
            x_inf = x_inf.max(rx);
            ek_inf = ek_inf.max(re);
        }
        if ok {
            let x_inf_ub = x_inf * up + (d as f64) * omega0;
            let ek_ub = ek_inf * up + (d as f64) * omega0;
            let denom_k = (1.0 - ek_ub) - 2.0 * u;
            if x_inf_ub.is_finite() && ek_ub.is_finite() && ek_ub < 0.5 && denom_k > 0.0 {
                let ub = (x_inf_ub / denom_k) * (1.0 + 4.0 * u);
                (ub > 0.0 && ub.is_finite()).then_some(ub)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let inv_inf_ub = min_opt(inv_from_x, inv_from_lu)?;
    let rho_ir = min_opt(compute_rho_1(inv_inf_ub), rho_2)?;
    Some(BanachLuCert {
        rho_ir,
        inv_inf_ub,
        l_inf_ub,
        u_inf_ub,
        l_inv_ub,
        u_inv_ub,
    })
}

/// Thin wrapper returning the tightest `(rho_ir, inv_inf_ub)` (`rho_fast_target = 0.0` always
/// executes Step 5 `X_hat = Z_hat * Y_hat`).
#[cfg(test)]
pub(crate) fn banach_certify_lu_ir(
    kmat: &[f64],
    lu: &[f64],
    piv: &[usize],
    d: usize,
) -> Option<(f64, f64)> {
    banach_certify_lu_ir_full(kmat, lu, piv, d, 0.0).map(|c| (c.rho_ir, c.inv_inf_ub))
}

#[inline]
pub(crate) fn matrix_inf_norm(a: &[f64], d: usize) -> f64 {
    let mut a_inf = 0.0f64;
    for i in 0..d {
        let mut rs = 0.0f64;
        for &v in &a[i * d..(i + 1) * d] {
            if !v.is_finite() {
                return f64::INFINITY;
            }
            rs += v.abs();
        }
        if !rs.is_finite() {
            return f64::INFINITY;
        }
        a_inf = a_inf.max(rs);
    }
    a_inf
}

/// Deterministic pivoted LU + 2-step 106-bit EFT iterative refinement for small dense systems.
/// Uses stack storage for `d <= 48` (zero heap allocation) and returns `false` when singular
/// or when post-IR scaled residual exceeds `1e-10` (triggering equilibrated QR/SVD fallback).
pub(crate) fn solve_linear_pivoted_ir(a: &[f64], rhs: &[f64], d: usize, x_out: &mut [f64]) -> bool {
    if d == 0 {
        return true;
    }
    let Some(lu) = SmallPivotedLu::<48, 2304>::factor(a, d, 1e-15) else {
        return false;
    };
    lu.solve(rhs, x_out);
    if !lu.refine_eft_ir(a, rhs, x_out, 2) {
        return false;
    }
    let rel = SmallPivotedLu::<48, 2304>::scaled_residual(a, rhs, x_out, d, matrix_inf_norm(a, d));
    rel.is_finite() && rel <= 1e-10
}

/// Shared single-factorization 106-bit EFT-IR solver for all `p + 1` columns of the primal
/// affine law `[F_z (n*p), g_z (n)]` and optional dual law `[F_lam (k*p), g_lam (k)]`.
pub(super) fn solve_kkt_affine_law_eft_ir(
    raw: &MpqpRaw,
    w_rows: &[usize],
    want_dual_law: bool,
) -> Option<(Vec<f64>, Option<(Vec<f64>, Vec<f64>)>)> {
    let (n, p, ka) = (raw.n, raw.p, w_rows.len());
    let d = n + ka;
    let kmat = raw.build_kkt_matrix(w_rows);
    let lu_opt = SmallPivotedLu::<48, 2304>::factor(&kmat, d, 1e-15);
    let a_inf = matrix_inf_norm(&kmat, d);
    let mut eq_solver: Option<RowEquilibratedKktSolver> = None;

    let mut fg = vec![0.0f64; n * (p + 1)];
    let g_off = n * p;
    let mut flam = if want_dual_law {
        vec![0.0f64; ka * p]
    } else {
        Vec::new()
    };
    let mut glam = if want_dual_law {
        vec![0.0f64; ka]
    } else {
        Vec::new()
    };
    let mut rhs = vec![0.0f64; d];
    let mut sol = vec![0.0f64; d];

    for col in 0..=p {
        if col == p {
            for i in 0..n {
                rhs[i] = -raw.f[i];
            }
            for (a, &row) in w_rows.iter().enumerate() {
                rhs[n + a] = raw.b[row];
            }
        } else {
            for i in 0..n {
                rhs[i] = -raw.f_th[i * p + col];
            }
            for (a, &row) in w_rows.iter().enumerate() {
                rhs[n + a] = raw.b_th[row * p + col];
            }
        }

        let mut col_ok = false;
        if let Some(ref lu) = lu_opt {
            lu.solve(&rhs, &mut sol);
            if lu.refine_eft_ir(&kmat, &rhs, &mut sol, 2) {
                let rel = SmallPivotedLu::<48, 2304>::scaled_residual(&kmat, &rhs, &sol, d, a_inf);
                if rel.is_finite() && rel <= 1e-11 {
                    col_ok = true;
                }
            }
        }
        if !col_ok {
            if eq_solver.is_none() {
                eq_solver = RowEquilibratedKktSolver::factor(&kmat, d).ok();
            }
            let eqs = eq_solver.as_ref()?;
            let ir = eqs.solve_with_eft_ir(&rhs, &mut sol, 4).ok()?;
            if !ir.converged || !sol.iter().all(|v| v.is_finite()) {
                return None;
            }
        }

        if col == p {
            fg[g_off..g_off + n].copy_from_slice(&sol[..n]);
            if want_dual_law {
                glam.copy_from_slice(&sol[n..d]);
            }
        } else {
            for i in 0..n {
                fg[i * p + col] = sol[i];
            }
            if want_dual_law {
                for a in 0..ka {
                    flam[a * p + col] = sol[n + a];
                }
            }
        }
    }
    let dual = want_dual_law.then_some((flam, glam));
    Some((fg, dual))
}
