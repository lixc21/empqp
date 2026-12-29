//! Problem validation, affine parameter normalization, equality elimination, and Cholesky whitening.
//!
//! # Architectural Boundary
//! Transforms a validated [`MpqpRaw`] instance into [`NormalizedProblem`] over the unit hypercube
//! `theta_norm in [-1, 1]^{p_eff}`: eliminates fixed parameters (`thmin[j] == thmax[j]`), removes linear
//! equality constraints via column-pivoted Householder QR (`z = z_0 + G_eq theta_norm + Q_2 z_red`),
//! classifies problem convexity (`StrictConvexQp`, `PositiveSemidefiniteQp`, `LinearProgram`), computes the reduced Hessian
//! Cholesky factor `L_H` and whitened LDP coordinates (`u = L_H^T z_red + u_shift`), and precomputes
//! exact `u128` dyadic antiparallel/collinear inequality cliques.
//!
//! # Key Types
//! - [`NormalizedProblem`]: Borrowed normalized problem view holding parameter center/scale maps,
//!   equality-elimination basis `Q_2`, reduced `(H_red, f_red, F_th_red, A_ineq, b_ineq, B_th_ineq)`,
//!   optional Cholesky factor `l_h`, `mutex_partner`, and `collinear_cliques`.
//!
//! # Core Functions & Data Flow
//! - [`NormalizedProblem::from_raw`] & [`NormalizedProblem::from_raw_unchecked`]: Validate `&MpqpRaw`,
//!   normalize free parameters, eliminate equalities, classify `H_red`, and build whitened/collinear metadata.
//! - [`classify_problem_with_chol`]: Shared Hessian classification and Cholesky helper used with `empqp-online`.
//! - [`NormalizedProblem::theta_norm_to_orig`], [`NormalizedProblem::z_red_to_orig`], & [`NormalizedProblem::law_red_to_orig`]:
//!   Map normalized points and reduced affine laws back into original problem coordinates with 106-bit EFT offsets.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::cpu::fmadd;
pub use crate::eft::{
    compute_mutex_partners, dyadic_mul_canonical, dyadic_sum_is_strictly_positive,
    exact_antiparallel_normals, exact_collinear_normals, f64_dyadic_parts,
};
use crate::eft::{eft_dot, quick_two_sum, two_prod, two_sum};
use crate::linalg::{
    cholesky_lower, estimate_cond2_l, pivoted_qr, qr_extract_q, solve_lower_in_place,
    symmetric_eig_minmax_scaled,
};
use crate::types::{MpqpRaw, MpqpRawView, ProblemClass};

// ---------------------------------------------------------------------------
// Zero-Copy `&MpqpRaw` Normalization & Shared-Cholesky Classification
// ---------------------------------------------------------------------------

static NEXT_PROB_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Return a strictly monotonic process-wide unique identifier for a [`NormalizedProblem`] instance
/// (non-zero, incremented on construction and on any in-place domain-cut mutation).
#[inline]
pub fn next_prob_instance_id() -> u64 {
    NEXT_PROB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Normalized mpQP / mpLP problem borrowing [`MpqpRawView<'a>`] (zero clone of raw input!).
///
/// Retains BOTH:
/// - **Unwhitened** normalized reduced matrices `(h_red, f_red, f_th_red, a_ineq, b_ineq, b_th_ineq)`
///   for Tier-2 unwhitened QR + EFT-IR;
/// - **Shared-Cholesky LDP whitening** `(l_h, a_u, w_const, w_th, cond_l_h, cond_h)` for Tier-1
///   fast `StrictConvexQp` enumeration (computed from the SAME Cholesky factorization used to classify!).
#[derive(Clone, Debug)]
pub struct NormalizedProblem<'a> {
    /// Monotonic unique instance ID (updated via [`Self::bump_instance_id`] whenever domain cuts change).
    pub instance_id: u64,
    pub raw: MpqpRawView<'a>,
    pub class: ProblemClass,

    // Parameter normalization: theta_orig[j] = theta_center[j] + theta_scale[j] * theta_norm[free_pos]
    pub p_orig: usize,
    pub p_eff: usize,
    pub theta_center: Vec<f64>,
    pub theta_scale: Vec<f64>,
    pub free_param_indices: Vec<usize>,
    /// True when `p_eff > 0` and every free parameter coordinate shares the exact same `theta_scale`.
    pub is_uniform_theta_scale: bool,
    /// Shared positive scale `theta_scale[j]` across free coordinates when `is_uniform_theta_scale` is true (`1.0` otherwise).
    pub uniform_theta_scale: f64,
    /// Exact reciprocal `1.0 / uniform_theta_scale` when `uniform_theta_scale` is an exact normal power of two.
    pub uniform_inv_theta_scale: Option<f64>,
    /// Per-coordinate exact reciprocal `1.0 / theta_scale[j]` when `theta_scale[j]` is an exact normal power of two (`0.0` otherwise).
    pub inv_theta_scale_exact: Vec<f64>,
    /// True when every free parameter coordinate has an exact power-of-two `theta_scale[j]`.
    pub all_free_theta_scale_pow2: bool,
    /// True when every free parameter coordinate has `theta_center[j] == 0.0`.
    pub is_zero_theta_center: bool,

    // Normalized parameter polytope `a_th_norm * theta_norm <= b_th_norm` (in addition to [-1, 1]^{p_eff})
    pub k_th_norm: usize,
    pub a_th_norm: Vec<f64>, // (k_th_norm, p_eff) row-major
    pub b_th_norm: Vec<f64>, // (k_th_norm,)
    /// Certified normalized RHS perturbation upper bound per row of `a_th_norm * theta_norm <= b_th_norm`
    /// covering 106-bit `theta_center` shift, non-power-of-2 `theta_scale`, and unit-normalization rounding.
    pub b_th_norm_err: Vec<f64>, // (k_th_norm,)
    /// True iff every row of `a_th_norm` has finite entries and L2 norm within `[1 - 1e-12, 1 + 1e-12]`
    /// (plus finite `b_th_norm` and `b_th_norm_err`).
    pub a_th_norm_is_unit: bool,

    // Equality elimination: z_orig = z0_const + z0_th * theta_norm + nullspace_z * z_red
    pub n_orig: usize,
    pub n_red: usize,
    pub rank_eq: usize,
    pub z0_const: Vec<f64>,    // (n_orig,)
    pub z0_th: Vec<f64>,       // (n_orig, p_eff) row-major
    pub nullspace_z: Vec<f64>, // (n_orig, n_red) row-major

    // Reduced unwhitened problem in `(z_red, theta_norm)`:
    // min 0.5 z_red^T h_red z_red + (f_red + f_th_red theta_norm)^T z_red
    // s.t. a_ineq z_red <= b_ineq + b_th_ineq theta_norm
    pub m_ineq: usize,
    pub ineq_orig_indices: Vec<usize>,
    pub h_red: Vec<f64>,     // (n_red, n_red)
    pub f_red: Vec<f64>,     // (n_red,)
    pub f_th_red: Vec<f64>,  // (n_red, p_eff)
    pub a_ineq: Vec<f64>,    // (m_ineq, n_red)
    pub b_ineq: Vec<f64>,    // (m_ineq,)
    pub b_th_ineq: Vec<f64>, // (m_ineq, p_eff)

    // Shared-Cholesky LDP whitening (`Some` iff `StrictConvexQp` && `n_red > 0`):
    // u = L_H^T z_red + L_H^{-1}(f_red + f_th_red theta_norm)
    // A_u u <= w_const + w_th theta_norm, where A_u = a_ineq L_H^{-T}
    pub l_h: Option<Vec<f64>>,        // (n_red, n_red)
    pub a_u: Option<Vec<f64>>,        // (m_ineq, n_red)
    pub w_const: Option<Vec<f64>>,    // (m_ineq,)
    pub w_th: Option<Vec<f64>>,       // (m_ineq, p_eff)
    pub u_shift_c: Option<Vec<f64>>,  // (n_red,) = -L_H^{-1} f_red
    pub u_shift_th: Option<Vec<f64>>, // (n_red, p_eff) = -L_H^{-1} f_th_red
    pub cond_l_h: f64,
    pub cond_h: f64,
    pub d_scale: f64,
    pub max_rhs_ratio: f64,

    /// Exact mutually exclusive inequality partners indexed by `0..m_ineq`.
    pub mutex_partner: Vec<Option<usize>>,
    /// Exact collinear inequality cliques indexed by `0..m_ineq`: `(j, +1 | -1)` where
    /// `+1` denotes strictly parallel (`a_j = +alpha a_i`) and `-1` strictly antiparallel (`a_j = -alpha a_i`).
    pub collinear_cliques: Vec<Vec<(usize, i8)>>,
}

/// Shared Cholesky classification returning `(ProblemClass, Option<L_H>, cond_l_h, cond_h)`.
pub fn classify_problem_with_chol(
    h_red: &[f64],
    n_red: usize,
) -> (ProblemClass, Option<Vec<f64>>, f64, f64) {
    if n_red == 0 {
        return (ProblemClass::StrictConvexQp, None, 1.0, 1.0);
    }
    let mut h_max = 0.0f64;
    for i in 0..n_red {
        for j in 0..=i {
            let a = h_red[i * n_red + j];
            let b = h_red[j * n_red + i];
            let v = if a == b { a } else { 0.5 * a + 0.5 * b };
            if !v.is_finite() {
                return (ProblemClass::NonConvex, None, f64::INFINITY, f64::INFINITY);
            }
            h_max = h_max.max(v.abs());
        }
    }
    if h_max == 0.0 {
        return (ProblemClass::LinearProgram, None, 1.0, 1.0);
    }

    // Attempt exact Cholesky factorization, using an exact even power-of-two rescaling when
    // `h_max` is outside `[1e-100, 1e100]` so tiny/huge positive-definite Hessians never underflow
    // or overflow intermediate sums. Compute `cond_2(L)` on the O(1) scaled factor before unscaling.
    let mut l_h = vec![0.0f64; n_red * n_red];
    let chol_cond_l = if h_max < 1e-100 || h_max > 1e100 {
        let exp_bits = ((h_max.to_bits() >> 52) & 0x7ff) as i32;
        let half_shift = if exp_bits == 0 {
            510
        } else {
            ((1023 - exp_bits) / 2).clamp(-510, 510)
        };
        let scale_h = f64::from_bits(((1023 + 2 * half_shift) as u64) << 52);
        let unscale_l = f64::from_bits(((1023 - half_shift) as u64) << 52);
        let h_scaled: Vec<f64> = h_red.iter().map(|&v| v * scale_h).collect();
        if cholesky_lower(&h_scaled, n_red, &mut l_h).is_ok() {
            let cond_l = estimate_cond2_l(&l_h, n_red);
            for v in &mut l_h {
                *v *= unscale_l;
            }
            if l_h.iter().all(|v| v.is_finite()) && (0..n_red).all(|i| l_h[i * n_red + i] > 0.0) {
                Some(cond_l)
            } else {
                None
            }
        } else {
            None
        }
    } else if cholesky_lower(h_red, n_red, &mut l_h).is_ok() {
        Some(estimate_cond2_l(&l_h, n_red))
    } else {
        None
    };
    // On architectures with single-rounding hardware FMA (e.g., AArch64 NEON or x86_64 AVX2+FMA),
    // an exact rank-deficient PSD matrix such as `v v^T` can leave tiny positive `O(eps * h_max)`
    // Schur-complement rounding residuals in `cholesky_lower`, producing a machine-singular factor
    // (`cond_h >= 1 / eps`, typically `>= 1e16`). Gate machine-singular Cholesky factors
    // (`cond_h >= 0.5 / f64::EPSILON`) through the Jacobi eigenvalue classifier so FMA and non-FMA
    // ISAs classify rank-deficient PSD matrices identically while preserving `StrictConvexQp` for
    // ill-conditioned PD Hessians below machine singularity (e.g., 11x11 Hilbert, `cond_h ~ 5e14`).
    let tol_sing = ((n_red as f64) * 16.0 * f64::EPSILON).clamp(1e-15, 1e-12);
    if let Some(cond_l) = chol_cond_l {
        let cond_h = cond_l * cond_l;
        if cond_h.is_finite() && cond_h < 0.5 / f64::EPSILON {
            return (ProblemClass::StrictConvexQp, Some(l_h), cond_l, cond_h);
        }
    }

    // Sylvester's Law of Inertia under exact power-of-two diagonal congruence `H_eq = D H D`:
    // separates genuinely strict-convex multiscale SPD Hessians (e.g. `diag(2^-50, ..., 2^50)`
    // where `H_eq = I` has `cond(H_eq) = 1`) from truly rank-deficient PSD matrices (`v v^T`,
    // which stay rank-1 under any positive diagonal congruence `D (v v^T) D = (D v)(D v)^T`)
    // with zero mantissa rounding and identical classification across FMA and scalar ISAs.
    if n_red >= 2 {
        let mut all_pos_diag = true;
        let mut min_half = i32::MAX;
        let mut max_half = i32::MIN;
        let mut half_shifts = Vec::with_capacity(n_red);
        for i in 0..n_red {
            let hii = h_red[i * n_red + i];
            if !(hii > 0.0 && hii.is_finite()) {
                all_pos_diag = false;
                break;
            }
            let (exp2, _) = split_f64_exp_mant(hii);
            let half = -(exp2 / 2);
            min_half = min_half.min(half);
            max_half = max_half.max(half);
            half_shifts.push(half);
        }
        if all_pos_diag && (max_half - min_half) >= 4 {
            let mut h_eq = vec![0.0f64; n_red * n_red];
            let mut eq_finite = true;
            for i in 0..n_red {
                let hi = half_shifts[i];
                for j in 0..=i {
                    let a = h_red[i * n_red + j];
                    let b = h_red[j * n_red + i];
                    let v = if a == b { a } else { 0.5 * a + 0.5 * b };
                    let sv = scale_pow2(v, hi + half_shifts[j]);
                    if !sv.is_finite() {
                        eq_finite = false;
                        break;
                    }
                    h_eq[i * n_red + j] = sv;
                    h_eq[j * n_red + i] = sv;
                }
                if !eq_finite {
                    break;
                }
            }
            if eq_finite {
                let mut l_eq = vec![0.0f64; n_red * n_red];
                if cholesky_lower(&h_eq, n_red, &mut l_eq).is_ok() {
                    let cond_l_eq = estimate_cond2_l(&l_eq, n_red);
                    let cond_h_eq = cond_l_eq * cond_l_eq;
                    if cond_h_eq.is_finite() && cond_h_eq < 0.5 / f64::EPSILON {
                        let mut l_unscaled = vec![0.0f64; n_red * n_red];
                        let mut unscaled_ok = true;
                        for i in 0..n_red {
                            let inv_shift = -half_shifts[i];
                            for j in 0..=i {
                                let lv = scale_pow2(l_eq[i * n_red + j], inv_shift);
                                if !lv.is_finite() || (i == j && lv <= 0.0) {
                                    unscaled_ok = false;
                                    break;
                                }
                                l_unscaled[i * n_red + j] = lv;
                            }
                            if !unscaled_ok {
                                break;
                            }
                        }
                        if unscaled_ok {
                            let cond_l_orig =
                                chol_cond_l.unwrap_or_else(|| estimate_cond2_l(&l_unscaled, n_red));
                            let cond_h_orig = cond_l_orig * cond_l_orig;
                            return (
                                ProblemClass::StrictConvexQp,
                                Some(l_unscaled),
                                cond_l_orig,
                                cond_h_orig,
                            );
                        }
                    }
                }
            }
        }
    }

    let (min_eig_s, max_eig_s, _scale_down) = symmetric_eig_minmax_scaled(h_red, n_red);
    if !min_eig_s.is_finite() || !max_eig_s.is_finite() {
        return (ProblemClass::NonConvex, None, f64::INFINITY, f64::INFINITY);
    }
    let max_abs_s = min_eig_s.abs().max(max_eig_s.abs());
    let tol_nc = ((n_red as f64) * 64.0 * f64::EPSILON).clamp(1e-12, 1e-10);
    if max_abs_s == 0.0 {
        (ProblemClass::LinearProgram, None, 1.0, 1.0)
    } else if min_eig_s < -tol_nc * max_abs_s {
        (ProblemClass::NonConvex, None, f64::INFINITY, f64::INFINITY)
    } else if min_eig_s <= tol_sing * max_abs_s {
        (
            ProblemClass::PositiveSemidefiniteQp,
            None,
            f64::INFINITY,
            f64::INFINITY,
        )
    } else if let Some(cond_l) = chol_cond_l {
        let cond_h = cond_l * cond_l;
        if cond_h.is_finite() {
            (ProblemClass::StrictConvexQp, Some(l_h), cond_l, cond_h)
        } else {
            (
                ProblemClass::PositiveSemidefiniteQp,
                None,
                f64::INFINITY,
                f64::INFINITY,
            )
        }
    } else {
        (
            ProblemClass::PositiveSemidefiniteQp,
            None,
            f64::INFINITY,
            f64::INFINITY,
        )
    }
}

impl<'a> NormalizedProblem<'a> {
    /// Validate `&MpqpRaw` without cloning it, normalize parameters, eliminate equalities
    /// via equilibrated pivoted QR + EFT-IR, classify with shared Cholesky, build fused LDP
    /// whitening, and precompute exact dyadic `mutex_partner` + `collinear_cliques`.
    #[inline]
    pub fn from_raw(raw: &'a MpqpRaw) -> Result<Self, String> {
        Self::from_view(raw.as_view())
    }

    /// Construct `NormalizedProblem` from an already structure-validated `&MpqpRaw`
    /// (skips duplicate `validate_structure()` scan when caller already validated `raw`).
    #[inline]
    pub fn from_raw_unchecked(raw: &'a MpqpRaw) -> Result<Self, String> {
        Self::from_view_unchecked(raw.as_view())
    }

    /// Validate a borrowed [`MpqpRawView`] without cloning it, normalize parameters, eliminate
    /// equalities via equilibrated pivoted QR + EFT-IR, classify with shared Cholesky, build fused
    /// LDP whitening, and precompute exact dyadic `mutex_partner` + `collinear_cliques`.
    pub fn from_view(raw: MpqpRawView<'a>) -> Result<Self, String> {
        raw.validate_structure()?;
        Self::from_view_unchecked(raw)
    }

    /// Construct `NormalizedProblem` from an already structure-validated [`MpqpRawView`]
    /// (skips duplicate `validate_structure()` scan when caller already validated `raw`).
    pub fn from_view_unchecked(raw: MpqpRawView<'a>) -> Result<Self, String> {
        debug_assert!(raw.validate_structure().is_ok());
        let n = raw.n;
        let m = raw.m;
        let p = raw.p;

        // 1. Parameter box validation & fixed-dimension elimination.
        let mut theta_center = vec![0.0f64; p];
        let mut theta_scale = vec![0.0f64; p];
        let mut free_param_indices = Vec::with_capacity(p);
        for j in 0..p {
            let lo = raw.thmin[j];
            let hi = raw.thmax[j];
            if lo > hi {
                return Ok(Self::empty_with_class(
                    raw,
                    ProblemClass::EmptyParameterDomain,
                ));
            }
            if lo == hi {
                theta_center[j] = lo;
                theta_scale[j] = 0.0;
            } else {
                theta_center[j] = 0.5 * lo + 0.5 * hi;
                theta_scale[j] = 0.5 * hi - 0.5 * lo;
                if theta_scale[j] <= 0.0 || !theta_scale[j].is_finite() {
                    return Err(format!("non-finite parameter range on dim {j}"));
                }
                free_param_indices.push(j);
            }
        }
        let p_eff = free_param_indices.len();
        let (is_uniform_theta_scale, uniform_theta_scale) =
            if let Some(&first_j) = free_param_indices.first() {
                let s0 = theta_scale[first_j];
                if s0 > 0.0
                    && s0.is_finite()
                    && (1.0 / s0).is_finite()
                    && free_param_indices
                        .iter()
                        .all(|&orig_j| theta_scale[orig_j] == s0)
                {
                    (true, s0)
                } else {
                    (false, 1.0)
                }
            } else {
                (false, 1.0)
            };
        let uniform_inv_theta_scale = if is_uniform_theta_scale {
            exact_pow2_recip(uniform_theta_scale)
        } else {
            None
        };
        let mut inv_theta_scale_exact = vec![0.0f64; p];
        let mut all_free_theta_scale_pow2 = !free_param_indices.is_empty();
        for &orig_j in &free_param_indices {
            if let Some(inv) = exact_pow2_recip(theta_scale[orig_j]) {
                inv_theta_scale_exact[orig_j] = inv;
            } else {
                all_free_theta_scale_pow2 = false;
            }
        }
        let is_zero_theta_center = free_param_indices
            .iter()
            .all(|&orig_j| theta_center[orig_j] == 0.0);

        // 2. Transform parameter polytope A_theta^T theta <= b_theta into normalized coords
        //    using exponent-separated overflow/underflow-safe L2 normalization and 106-bit EFT center shift.
        let mut a_th_norm = Vec::with_capacity(raw.k_th * p_eff);
        let mut b_th_norm = Vec::with_capacity(raw.k_th);
        let mut b_th_norm_err = Vec::with_capacity(raw.k_th);
        let mut a_scaled_row = if raw.k_th > 0 {
            vec![0.0f64; p]
        } else {
            Vec::new()
        };
        let mut tc_scaled_row = if raw.k_th > 0 {
            vec![0.0f64; p]
        } else {
            Vec::new()
        };
        let mut v_th_buf = if raw.k_th > 0 {
            vec![0.0f64; p_eff]
        } else {
            Vec::new()
        };
        let u_half_eps = 0.5 * f64::EPSILON;
        let g_p_eft = higham_gamma_prob(2 * p + 8);
        for c in 0..raw.k_th {
            let b_raw = raw.bth[c];
            let mut row_nonfinite = !b_raw.is_finite();
            let mut max_rhs_exp: Option<i32> = None;
            let mut any_nonzero_raw = b_raw != 0.0;
            if b_raw != 0.0 && b_raw.is_finite() {
                max_rhs_exp = Some(split_f64_exp_mant(b_raw).0);
            }
            for j in 0..p {
                let a_jc = raw.ath[j * raw.k_th + c];
                if !a_jc.is_finite() {
                    row_nonfinite = true;
                } else if a_jc != 0.0 {
                    any_nonzero_raw = true;
                    let tc_j = theta_center[j];
                    if !tc_j.is_finite() {
                        row_nonfinite = true;
                    } else if tc_j != 0.0 {
                        let pe = split_f64_exp_mant(a_jc).0 + split_f64_exp_mant(tc_j).0;
                        max_rhs_exp = Some(max_rhs_exp.map_or(pe, |m| m.max(pe)));
                    }
                }
            }
            if row_nonfinite {
                for _ in 0..p_eff {
                    a_th_norm.push(f64::NAN);
                }
                b_th_norm.push(f64::NAN);
                b_th_norm_err.push(f64::INFINITY);
                continue;
            }
            if !any_nonzero_raw {
                continue;
            }

            // Part A: Exponent-shifted 106-bit center-shift RHS `rhs_sc = (b_raw - a^T theta_center) * 2^{rhs_shift}`.
            let rhs_shift = -max_rhs_exp.unwrap_or(0);
            let b_c = if b_raw == 0.0 {
                0.0
            } else {
                let (eb, mb) = split_f64_exp_mant(b_raw);
                scale_pow2(mb, eb + rhs_shift)
            };
            let mut abs_dot = 0.0f64;
            let mut rhs_underflow_pad = 0.0f64;
            if b_raw != 0.0 && b_c.abs() < 1e-290 {
                rhs_underflow_pad += 1e-288;
            }
            for j in 0..p {
                let a_jc = raw.ath[j * raw.k_th + c];
                let tc_j = theta_center[j];
                if a_jc == 0.0 || tc_j == 0.0 {
                    a_scaled_row[j] = 0.0;
                    tc_scaled_row[j] = 0.0;
                } else {
                    let (ea, ma) = split_f64_exp_mant(a_jc);
                    let (et, mt) = split_f64_exp_mant(tc_j);
                    let de = ea + et + rhs_shift;
                    if de < -960 {
                        a_scaled_row[j] = 0.0;
                        tc_scaled_row[j] = 0.0;
                        rhs_underflow_pad += 1e-288;
                    } else {
                        let a_s = scale_pow2(ma, de);
                        a_scaled_row[j] = a_s;
                        tc_scaled_row[j] = mt;
                        abs_dot += (a_s * mt).abs();
                    }
                }
            }
            let (dot_hi, dot_lo) = eft_dot(&a_scaled_row, &tc_scaled_row);
            let (s_hi, s_lo) = two_sum(b_c, -dot_hi);
            let (rhs_hi, rhs_lo) = two_sum(s_hi, s_lo - dot_lo);
            let rhs_sc = rhs_hi + rhs_lo;
            let rhs_eft_err_sc = 2.0 * u_half_eps * rhs_sc.abs()
                + (2.0 * u_half_eps * u_half_eps) * b_c.abs()
                + (g_p_eft * g_p_eft) * abs_dot
                + rhs_underflow_pad;

            // Part B: Independent exponent-separated slope `v_th[fj] = a_jc * theta_scale[orig_j]`
            // (immune to `raw.bth` / `theta_center` pre-scaling underflow and `1e307` overflow).
            let mut v_max_exp: Option<i32> = None;
            for &orig_j in &free_param_indices {
                let a_jc = raw.ath[orig_j * raw.k_th + c];
                let ts = theta_scale[orig_j];
                if a_jc != 0.0 && ts != 0.0 {
                    let ve = split_f64_exp_mant(a_jc).0 + split_f64_exp_mant(ts).0;
                    v_max_exp = Some(v_max_exp.map_or(ve, |m| m.max(ve)));
                }
            }
            let Some(vmax_e) = v_max_exp else {
                let zero_scale = b_c.abs() + abs_dot + 1.0;
                if !rhs_sc.is_finite() || rhs_sc + rhs_eft_err_sc < -1e-12 * zero_scale {
                    return Ok(Self::empty_with_class(
                        raw,
                        ProblemClass::EmptyParameterDomain,
                    ));
                }
                continue;
            };
            let mut slope_underflow_fail = false;
            for (fj, &orig_j) in free_param_indices.iter().enumerate() {
                let a_jc = raw.ath[orig_j * raw.k_th + c];
                let ts = theta_scale[orig_j];
                if a_jc == 0.0 || ts == 0.0 {
                    v_th_buf[fj] = 0.0;
                } else {
                    let (ea, ma) = split_f64_exp_mant(a_jc);
                    let (es, ms) = split_f64_exp_mant(ts);
                    let de = (ea + es) - vmax_e;
                    if de < -960 {
                        v_th_buf[fj] = 0.0;
                        slope_underflow_fail = true;
                    } else {
                        let v_fj = scale_pow2(ma * ms, de);
                        if v_fj == 0.0 || v_fj.abs() < 1e-290 || !v_fj.is_finite() {
                            slope_underflow_fail = true;
                        }
                        v_th_buf[fj] = v_fj;
                    }
                }
            }
            let norm_sc = overflow_safe_l2(&v_th_buf);
            if !(norm_sc > 0.0 && norm_sc.is_finite()) {
                for &v in &v_th_buf {
                    a_th_norm.push(v);
                }
                b_th_norm.push(rhs_sc);
                b_th_norm_err.push(f64::INFINITY);
                continue;
            }
            let mut a_l1_norm = 0.0f64;
            let mut scale_err_sc = 0.0f64;
            for (fj, &orig_j) in free_param_indices.iter().enumerate() {
                let v_sc = v_th_buf[fj];
                let au = v_sc / norm_sc;
                a_th_norm.push(au);
                a_l1_norm += au.abs();
                if inv_theta_scale_exact[orig_j] == 0.0 {
                    let av = v_sc.abs();
                    let sub = if av != 0.0 && av < 1e-290 {
                        1e-300
                    } else {
                        0.0
                    };
                    scale_err_sc += f64::EPSILON * av + sub;
                }
            }
            // True `b_norm = ((rhs_hi + rhs_lo) / norm_sc) * 2^{-(rhs_shift + vmax_e)}`.
            let b_exp = -(rhs_shift + vmax_e);
            let b_norm = scale_pow2((rhs_hi / norm_sc) + (rhs_lo / norm_sc), b_exp);
            let rhs_eft_err_norm = scale_pow2(rhs_eft_err_sc / norm_sc, b_exp);
            let scale_err_norm = scale_err_sc / norm_sc;
            let norm_round_err =
                ((p_eff + 4) as f64) * u_half_eps * (a_l1_norm + b_norm.abs() + 1.0);
            let err_tot = if slope_underflow_fail || !b_norm.is_finite() {
                f64::INFINITY
            } else {
                (rhs_eft_err_norm + scale_err_norm + norm_round_err) * (1.0 + 8.0 * u_half_eps)
            };
            b_th_norm.push(b_norm);
            b_th_norm_err.push(if err_tot.is_finite() && err_tot >= 0.0 {
                err_tot
            } else {
                f64::INFINITY
            });
        }

        // 3. Transform objective linear term & constraints into theta_norm coordinates (106-bit center shift).
        let mut f_norm = vec![0.0f64; n];
        let mut f_norm_lo = if raw.n_eq > 0 {
            vec![0.0f64; n]
        } else {
            Vec::new()
        };
        let mut f_th_norm = vec![0.0f64; n * p_eff];
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&raw.f_th[i * p..(i + 1) * p], &theta_center);
            let (s_hi, s_lo) = two_sum(raw.f[i], ft_hi);
            let (hi, lo) = two_sum(s_hi, s_lo + ft_lo);
            f_norm[i] = hi;
            if raw.n_eq > 0 {
                f_norm_lo[i] = lo;
            }
            for (fj, &orig_j) in free_param_indices.iter().enumerate() {
                f_th_norm[i * p_eff + fj] = raw.f_th[i * p + orig_j] * theta_scale[orig_j];
            }
        }

        let mut is_eq = vec![false; m];
        for &idx in raw.eq {
            is_eq[idx as usize] = true;
        }
        let mut ineq_orig_indices = Vec::with_capacity(m - raw.n_eq);
        for i in 0..m {
            if !is_eq[i] {
                ineq_orig_indices.push(i);
            }
        }

        // Compute b_all and b_th_all for all m constraints (106-bit center shift).
        let mut b_all = vec![0.0f64; m];
        let mut b_all_lo = if raw.n_eq > 0 {
            vec![0.0f64; m]
        } else {
            Vec::new()
        };
        let mut b_th_all = vec![0.0f64; m * p_eff];
        for i in 0..m {
            let (bt_hi, bt_lo) = eft_dot(&raw.b_th[i * p..(i + 1) * p], &theta_center);
            let (s_hi, s_lo) = two_sum(raw.b[i], bt_hi);
            let (hi, lo) = two_sum(s_hi, s_lo + bt_lo);
            b_all[i] = hi;
            if raw.n_eq > 0 {
                b_all_lo[i] = lo;
            }
            for (fj, &orig_j) in free_param_indices.iter().enumerate() {
                b_th_all[i * p_eff + fj] = raw.b_th[i * p + orig_j] * theta_scale[orig_j];
            }
        }

        // 4. Equality elimination via power-of-2 row-equilibrated pivoted QR + 2-step 106-bit EFT-IR.
        let mut z0_const = vec![0.0f64; n];
        let mut z0_th = vec![0.0f64; n * p_eff];
        let (n_red, rank_eq, nullspace_z) = if raw.n_eq == 0 {
            (n, 0, Vec::new())
        } else {
            let n_eq = raw.n_eq;
            let mut row_scale = vec![1.0f64; n_eq];
            let mut aeq_t = vec![0.0f64; n * n_eq];
            for (c, &row_u32) in raw.eq.iter().enumerate() {
                let r = row_u32 as usize;
                let mut rmax = 0.0f64;
                for i in 0..n {
                    rmax = rmax.max(raw.a[r * n + i].abs());
                }
                let sc = if rmax > 0.0 && rmax.is_finite() {
                    let (_, m_dy, e_dy) = f64_dyadic_parts(rmax);
                    let msb = (e_dy + 63 - m_dy.leading_zeros() as i32).clamp(-960, 960);
                    f64::from_bits(((1023 - msb) as u64) << 52)
                } else {
                    1.0
                };
                row_scale[c] = sc;
                for i in 0..n {
                    aeq_t[i * n_eq + c] = raw.a[r * n + i] * sc;
                }
            }
            let qr = pivoted_qr(&aeq_t, n, n_eq, 1e-12);
            let r_eq = qr.rank;
            let q_full = qr_extract_q(&qr); // n x n

            let mut y_ws = vec![0.0f64; r_eq];
            let mut dy_ws = vec![0.0f64; r_eq];
            let mut dz_ws = vec![0.0f64; n];
            let mut solve_eq_particular =
                |rhs_eq: &[f64], out_z: &mut [f64]| -> Result<(), String> {
                    for i in 0..r_eq {
                        let pc = qr.perm[i];
                        let mut s = rhs_eq[pc] * row_scale[pc];
                        for k in 0..i {
                            s = fmadd(-qr.qr[k * n_eq + i], y_ws[k], s);
                        }
                        let diag = qr.qr[i * n_eq + i];
                        if !diag.is_finite() || diag.abs() <= 1e-15 {
                            return Err("singular R11 during equality elimination".to_string());
                        }
                        y_ws[i] = s / diag;
                    }
                    for j in 0..n {
                        let qrow = &q_full[j * n..j * n + r_eq];
                        let mut acc = 0.0;
                        for k in 0..r_eq {
                            acc = fmadd(qrow[k], y_ws[k], acc);
                        }
                        out_z[j] = acc;
                    }
                    if r_eq > 0 {
                        for _ir in 0..2 {
                            let mut max_sr = 0.0f64;
                            for i in 0..r_eq {
                                let pc = qr.perm[i];
                                let orig_r = raw.eq[pc] as usize;
                                let a_row = &raw.a[orig_r * n..(orig_r + 1) * n];
                                let (az_hi, az_lo) = eft_dot(a_row, out_z);
                                let (r_hi, r_lo) = two_sum(rhs_eq[pc], -az_hi);
                                let res_unscaled = r_hi + (r_lo - az_lo);
                                let mut s = res_unscaled * row_scale[pc];
                                max_sr = max_sr.max(s.abs());
                                for k in 0..i {
                                    s = fmadd(-qr.qr[k * n_eq + i], dy_ws[k], s);
                                }
                                dy_ws[i] = s / qr.qr[i * n_eq + i];
                            }
                            if max_sr == 0.0 || !max_sr.is_finite() {
                                break;
                            }
                            let mut finite_ok = true;
                            for j in 0..n {
                                let qrow = &q_full[j * n..j * n + r_eq];
                                let mut acc = 0.0;
                                for k in 0..r_eq {
                                    acc = fmadd(qrow[k], dy_ws[k], acc);
                                }
                                if !acc.is_finite() {
                                    finite_ok = false;
                                    break;
                                }
                                dz_ws[j] = acc;
                            }
                            if !finite_ok {
                                break;
                            }
                            for j in 0..n {
                                out_z[j] += dz_ws[j];
                            }
                        }
                    }
                    Ok(())
                };

            let mut rhs_c = vec![0.0f64; n_eq];
            for (c, &row_u32) in raw.eq.iter().enumerate() {
                rhs_c[c] = b_all[row_u32 as usize];
            }
            solve_eq_particular(&rhs_c, &mut z0_const)?;

            let mut rhs_col = vec![0.0f64; n_eq];
            let mut z_col = vec![0.0f64; n];
            for t in 0..p_eff {
                for (c, &row_u32) in raw.eq.iter().enumerate() {
                    rhs_col[c] = b_th_all[(row_u32 as usize) * p_eff + t];
                }
                solve_eq_particular(&rhs_col, &mut z_col)?;
                for i in 0..n {
                    z0_th[i * p_eff + t] = z_col[i];
                }
            }

            // Check dependent equalities (c in r_eq..n_eq) for consistency across theta_norm.
            let mut z0_th_col = if r_eq < n_eq {
                vec![0.0f64; n]
            } else {
                Vec::new()
            };
            let mut a_scaled = if r_eq < n_eq {
                vec![0.0f64; n]
            } else {
                Vec::new()
            };
            let mut z0_scaled = if r_eq < n_eq {
                vec![0.0f64; n]
            } else {
                Vec::new()
            };
            let scale_pow2 = |val: f64, shift_down: i32| -> f64 {
                if shift_down == 0 || val == 0.0 {
                    return val;
                }
                let mut cur = val;
                let mut rem = shift_down;
                while rem > 0 {
                    let step = rem.min(1000);
                    cur *= f64::from_bits(((1023 - step) as u64) << 52);
                    rem -= step;
                }
                while rem < 0 {
                    let step = (-rem).min(1000);
                    cur *= f64::from_bits(((1023 + step) as u64) << 52);
                    rem += step;
                }
                cur
            };
            let max_exp2 = |v: f64| -> i32 {
                if v > 0.0 && v.is_finite() {
                    let (_, m_dy, e_dy) = f64_dyadic_parts(v);
                    e_dy + 63 - m_dy.leading_zeros() as i32
                } else {
                    -1075
                }
            };
            for dep in r_eq..n_eq {
                let orig_r = raw.eq[qr.perm[dep]] as usize;
                let a_row = &raw.a[orig_r * n..(orig_r + 1) * n];
                let mut a_max = 0.0f64;
                let mut z_max = 0.0f64;
                let mut b_max = b_all[orig_r].abs();
                for i in 0..n {
                    let ai = a_row[i].abs();
                    let zi = z0_const[i].abs();
                    if !ai.is_finite() || !zi.is_finite() {
                        return Err("non-finite dependent equality data".to_string());
                    }
                    a_max = a_max.max(ai);
                    z_max = z_max.max(zi);
                }
                for t in 0..p_eff {
                    let bt = b_th_all[orig_r * p_eff + t].abs();
                    if !bt.is_finite() {
                        return Err("non-finite dependent equality RHS".to_string());
                    }
                    b_max = b_max.max(bt);
                    for i in 0..n {
                        let zv = z0_th[i * p_eff + t].abs();
                        if !zv.is_finite() {
                            return Err("non-finite dependent equality z0_th".to_string());
                        }
                        z_max = z_max.max(zv);
                    }
                }
                if !b_max.is_finite() {
                    return Err("non-finite dependent equality RHS".to_string());
                }
                // Pre-scale by exact powers of two whenever raw products/terms could approach f64 overflow.
                let (sa_shift, sz_shift) = if a_max > 1e100 || z_max > 1e100 || b_max > 1e100 {
                    let ea = max_exp2(a_max);
                    let ez = max_exp2(z_max);
                    let eb = max_exp2(b_max);
                    let sa = if ea > 300 { ea - 300 } else { 0 };
                    let sz = if ez > 300 { ez - 300 } else { 0 };
                    let rem_b = eb - (sa + sz);
                    let extra = if rem_b > 300 { rem_b - 300 } else { 0 };
                    (sa + extra, sz)
                } else {
                    (0, 0)
                };
                let sb_shift = sa_shift + sz_shift;
                for i in 0..n {
                    a_scaled[i] = scale_pow2(a_row[i], sa_shift);
                    z0_scaled[i] = scale_pow2(z0_const[i], sz_shift);
                }
                let b0_sc = scale_pow2(b_all[orig_r], sb_shift);

                let (az0_hi, az0_lo) = eft_dot(&a_scaled, &z0_scaled);
                let mut abs_az0 = 0.0f64;
                for i in 0..n {
                    abs_az0 += (a_scaled[i] * z0_scaled[i]).abs();
                }
                let (dc_hi, dc_lo) = two_sum(az0_hi, -b0_sc);
                let diff_c = dc_hi + (dc_lo + az0_lo);
                let mut diff_th = vec![0.0f64; p_eff];
                let mut abs_th_terms = 0.0f64;
                for t in 0..p_eff {
                    for i in 0..n {
                        let v = scale_pow2(z0_th[i * p_eff + t], sz_shift);
                        z0_th_col[i] = v;
                        abs_th_terms += (a_scaled[i] * v).abs();
                    }
                    let (azt_hi, azt_lo) = eft_dot(&a_scaled, &z0_th_col);
                    let bt = scale_pow2(b_th_all[orig_r * p_eff + t], sb_shift);
                    abs_th_terms += bt.abs();
                    let (dt_hi, dt_lo) = two_sum(azt_hi, -bt);
                    diff_th[t] = dt_hi + (dt_lo + azt_lo);
                }
                if !diff_c.is_finite() || diff_th.iter().any(|v| !v.is_finite()) {
                    return Err(
                        "numerical overflow in dependent equality consistency check".to_string()
                    );
                }
                let th_norm = overflow_safe_l2(&diff_th);
                let scale = 1.0 + b0_sc.abs() + (az0_hi + az0_lo).abs();
                let scale_dep = scale + abs_az0 + abs_th_terms;
                if !th_norm.is_finite() || !scale.is_finite() {
                    return Err("numerical overflow in dependent equality scale".to_string());
                }
                if th_norm <= 1e-12 * scale {
                    if diff_c.abs() > 1e-9 * scale {
                        return Ok(Self::empty_with_class(raw, ProblemClass::Infeasible));
                    }
                } else {
                    // Dependent equality constrains theta_norm: diff_th^T theta_norm + diff_c == 0 (unit-normalized).
                    let d_max = diff_th.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
                    let d_sc = if d_max > 1e100 || d_max < 1e-100 {
                        pow2_recip_scale(d_max)
                    } else {
                        1.0
                    };
                    if d_sc != 1.0 {
                        for v in &mut diff_th {
                            *v *= d_sc;
                        }
                    }
                    let norm_sc = overflow_safe_l2(&diff_th);
                    if !(norm_sc > 0.0 && norm_sc.is_finite()) {
                        return Err("non-finite dependent equality normal".to_string());
                    }
                    let b_neg = -(diff_c * d_sc) / norm_sc;
                    if !b_neg.is_finite() {
                        return Err("non-finite dependent equality offset".to_string());
                    }
                    let dep_err = if norm_sc > 0.0 && norm_sc.is_finite() && b_neg.is_finite() {
                        let e = (((n + p_eff + 8) as f64)
                            * f64::EPSILON
                            * ((scale_dep * d_sc) / norm_sc + b_neg.abs() + 1.0))
                            .max(4e-15);
                        if e.is_finite() {
                            e
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        f64::INFINITY
                    };
                    for &v in &diff_th {
                        let c = v / norm_sc;
                        if !c.is_finite() {
                            return Err("non-finite dependent equality coefficient".to_string());
                        }
                        a_th_norm.push(c);
                    }
                    b_th_norm.push(b_neg);
                    b_th_norm_err.push(dep_err);
                    for &v in &diff_th {
                        a_th_norm.push(-(v / norm_sc));
                    }
                    b_th_norm.push(-b_neg);
                    b_th_norm_err.push(dep_err);
                }
            }

            if r_eq == 0 {
                (n, 0, Vec::new())
            } else {
                let n_red = n - r_eq;
                let mut z_null = vec![0.0f64; n * n_red];
                for i in 0..n {
                    for j in 0..n_red {
                        z_null[i * n_red + j] = q_full[i * n + (r_eq + j)];
                    }
                }
                (n_red, r_eq, z_null)
            }
        };

        // 5. Build reduced unwhitened problem (direct O(n^2 + m*n) copy when rank_eq == 0!).
        let m_ineq = ineq_orig_indices.len();
        let (
            mut h_red,
            mut f_red,
            mut f_th_red,
            a_ineq,
            b_ineq,
            b_th_ineq,
            proj_h_abs_max,
            proj_f_abs_max,
            proj_f_th_abs_max,
        ) = if rank_eq == 0 {
            let mut h_red = vec![0.0f64; n * n];
            for i in 0..n {
                h_red[i * n + i] = raw.h[i * n + i];
                for j in (i + 1)..n {
                    let v = raw.h_sym(i, j);
                    h_red[i * n + j] = v;
                    h_red[j * n + i] = v;
                }
            }
            let (a_ineq, b_ineq, b_th_ineq) = if raw.n_eq == 0 {
                (raw.a.to_vec(), b_all, b_th_all)
            } else {
                let (mut ai, mut bi, mut bti) = (
                    vec![0.0; m_ineq * n],
                    vec![0.0; m_ineq],
                    vec![0.0; m_ineq * p_eff],
                );
                for (ii, &orig_r) in ineq_orig_indices.iter().enumerate() {
                    ai[ii * n..(ii + 1) * n].copy_from_slice(&raw.a[orig_r * n..(orig_r + 1) * n]);
                    bi[ii] = b_all[orig_r];
                    bti[ii * p_eff..(ii + 1) * p_eff]
                        .copy_from_slice(&b_th_all[orig_r * p_eff..(orig_r + 1) * p_eff]);
                }
                (ai, bi, bti)
            };
            (
                h_red,
                f_norm,
                f_th_norm,
                a_ineq,
                b_ineq,
                b_th_ineq,
                0.0,
                0.0,
                Vec::new(),
            )
        } else {
            let mut q_cols = vec![vec![0.0f64; n]; n_red];
            for j in 0..n_red {
                for k in 0..n {
                    q_cols[j][k] = nullspace_z[k * n_red + j];
                }
            }
            let mut h_row = vec![0.0f64; n];
            let mut hz_cols = vec![vec![0.0f64; n]; n_red];
            let mut abs_hz_cols = vec![vec![0.0f64; n]; n_red];
            for i in 0..n {
                for k in 0..n {
                    h_row[k] = raw.h_sym(i, k);
                }
                for j in 0..n_red {
                    let (hi, lo) = eft_dot(&h_row, &q_cols[j]);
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
            let mut hz0_plus_f_hi = vec![0.0f64; n];
            let mut hz0_plus_f_lo = vec![0.0f64; n];
            let mut abs_hz0_f = vec![0.0f64; n];
            for i in 0..n {
                let mut abs_hz = 0.0f64;
                for k in 0..n {
                    let hk = raw.h_sym(i, k);
                    h_row[k] = hk;
                    abs_hz = fmadd(hk.abs(), z0_const[k].abs(), abs_hz);
                }
                let (hz_hi, hz_lo) = eft_dot(&h_row, &z0_const);
                let (s_hi, s_lo) = two_sum(hz_hi, f_norm[i]);
                let (hi, lo) = two_sum(s_hi, s_lo + hz_lo + f_norm_lo[i]);
                hz0_plus_f_hi[i] = hi;
                hz0_plus_f_lo[i] = lo;
                let mut f_cancel_i = raw.f[i].abs();
                for j in 0..p {
                    f_cancel_i =
                        fmadd(raw.f_th[i * p + j].abs(), theta_center[j].abs(), f_cancel_i);
                }
                abs_hz0_f[i] = abs_hz + f_norm[i].abs().max(f_cancel_i);
            }
            let mut f_red = vec![0.0f64; n_red];
            let mut proj_f_abs_max = 0.0f64;
            for i in 0..n_red {
                let (hi, lo) = eft_dot(&q_cols[i], &hz0_plus_f_hi);
                let (lo2, _) = eft_dot(&q_cols[i], &hz0_plus_f_lo);
                f_red[i] = hi + (lo + lo2);
                let mut abs_acc = 0.0f64;
                for k in 0..n {
                    abs_acc = fmadd(q_cols[i][k].abs(), abs_hz0_f[k], abs_acc);
                }
                proj_f_abs_max = proj_f_abs_max.max(abs_acc);
            }
            let mut z0_th_cols = vec![vec![0.0f64; n]; p_eff];
            for t in 0..p_eff {
                for k in 0..n {
                    z0_th_cols[t][k] = z0_th[k * p_eff + t];
                }
            }
            let mut f_th_red = vec![0.0f64; n_red * p_eff];
            let mut proj_f_th_abs_max = vec![0.0f64; p_eff];
            let mut col_tmp_hi = vec![0.0f64; n];
            let mut col_tmp_lo = vec![0.0f64; n];
            let mut abs_col_tmp = vec![0.0f64; n];
            for t in 0..p_eff {
                for k in 0..n {
                    let mut abs_hz = 0.0f64;
                    for l in 0..n {
                        let hl = raw.h_sym(k, l);
                        h_row[l] = hl;
                        abs_hz = fmadd(hl.abs(), z0_th_cols[t][l].abs(), abs_hz);
                    }
                    let (hz_hi, hz_lo) = eft_dot(&h_row, &z0_th_cols[t]);
                    let ft_kt = f_th_norm[k * p_eff + t];
                    let (s_hi, s_lo) = two_sum(ft_kt, hz_hi);
                    let (hi, lo) = two_sum(s_hi, s_lo + hz_lo);
                    col_tmp_hi[k] = hi;
                    col_tmp_lo[k] = lo;
                    abs_col_tmp[k] = abs_hz + ft_kt.abs();
                }
                let mut col_abs_max = 0.0f64;
                for i in 0..n_red {
                    let (hi, lo) = eft_dot(&q_cols[i], &col_tmp_hi);
                    let (lo2, _) = eft_dot(&q_cols[i], &col_tmp_lo);
                    f_th_red[i * p_eff + t] = hi + (lo + lo2);
                    let mut abs_acc = 0.0f64;
                    for k in 0..n {
                        abs_acc = fmadd(q_cols[i][k].abs(), abs_col_tmp[k], abs_acc);
                    }
                    col_abs_max = col_abs_max.max(abs_acc);
                }
                proj_f_th_abs_max[t] = col_abs_max;
            }
            let (mut a_ineq, mut b_ineq, mut b_th_ineq) = (
                vec![0.0f64; m_ineq * n_red],
                vec![0.0f64; m_ineq],
                vec![0.0f64; m_ineq * p_eff],
            );
            for (ii, &orig_r) in ineq_orig_indices.iter().enumerate() {
                let a_row = &raw.a[orig_r * n..(orig_r + 1) * n];
                for j in 0..n_red {
                    let (hi, lo) = eft_dot(a_row, &q_cols[j]);
                    a_ineq[ii * n_red + j] = hi + lo;
                }
                let (az_hi, az_lo) = eft_dot(a_row, &z0_const);
                let (s_hi, s_lo) = two_sum(b_all[orig_r], -az_hi);
                b_ineq[ii] = s_hi + ((s_lo - az_lo) + b_all_lo[orig_r]);
                for t in 0..p_eff {
                    let (azt_hi, azt_lo) = eft_dot(a_row, &z0_th_cols[t]);
                    let (st_hi, st_lo) = two_sum(b_th_all[orig_r * p_eff + t], -azt_hi);
                    b_th_ineq[ii * p_eff + t] = st_hi + (st_lo - azt_lo);
                }
            }
            (
                h_red,
                f_red,
                f_th_red,
                a_ineq,
                b_ineq,
                b_th_ineq,
                proj_h_abs_max,
                proj_f_abs_max,
                proj_f_th_abs_max,
            )
        };

        // 6. Shared-Cholesky classification & fused LDP whitening.
        // When equality elimination projected `H` onto `ker(A_eq)` (`rank_eq > 0`), strip
        // first-order Householder projection noise `O(n * eps * |Q_2|^T |H| |Q_2|)` so a
        // mathematically zero reduced Hessian `Q_2^T H Q_2 == 0` classifies cleanly as
        // `LinearProgram` without affecting genuinely tiny axis-aligned blocks.
        let mut raw_h_max = 0.0f64;
        let tol_qr_1st = ((n as f64) * 64.0 * f64::EPSILON).clamp(1e-13, 1e-11);
        if rank_eq > 0 && n_red > 0 {
            for i in 0..n {
                for j in 0..=i {
                    raw_h_max = raw_h_max.max(raw.h_sym(i, j).abs());
                }
            }
            let h_red_max = h_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let qr_zero_tol = tol_qr_1st * proj_h_abs_max;
            if raw_h_max == 0.0 || h_red_max <= qr_zero_tol {
                h_red.fill(0.0);
            }
        }
        let (mut class, mut l_h_opt, mut cond_l_h, mut cond_h) =
            classify_problem_with_chol(&h_red, n_red);
        // Guard against tiny negative or tiny positive Householder projection rounding
        // eigenvalues when ambient `raw.h` is PSD: a PSD matrix restricted to `ker(A_eq)` cannot
        // become genuinely non-convex, nor can rank-deficient ambient PSD create a real tiny
        // positive eigenvalue below first-order projection noise.
        if rank_eq > 0
            && n_red > 0
            && raw_h_max > 0.0
            && raw_h_max.is_finite()
            && proj_h_abs_max > 0.0
            && proj_h_abs_max.is_finite()
            && (class == ProblemClass::NonConvex
                || (class == ProblemClass::StrictConvexQp && cond_h > 1e14))
        {
            let (min_red_s, _max_red_s, scale_red_down) =
                symmetric_eig_minmax_scaled(&h_red, n_red);
            let min_red = min_red_s * scale_red_down;
            let is_neg_noise = class == ProblemClass::NonConvex
                && min_red < 0.0
                && (-min_red) <= tol_qr_1st * proj_h_abs_max;
            let is_pos_noise = class == ProblemClass::StrictConvexQp
                && min_red >= 0.0
                && min_red <= tol_qr_1st * proj_h_abs_max;
            if min_red.is_finite() && (is_neg_noise || is_pos_noise) {
                let mut raw_h_sym = vec![0.0f64; n * n];
                for i in 0..n {
                    for j in 0..n {
                        raw_h_sym[i * n + j] = raw.h_sym(i, j);
                    }
                }
                let (raw_min_s, raw_max_s, _raw_sd) = symmetric_eig_minmax_scaled(&raw_h_sym, n);
                let raw_max_abs_s = raw_min_s.abs().max(raw_max_s.abs());
                let tol_raw_psd = ((n as f64) * 64.0 * f64::EPSILON).clamp(1e-12, 1e-10);
                let ambient_ok = raw_min_s.is_finite()
                    && raw_max_s.is_finite()
                    && if is_neg_noise {
                        raw_min_s >= -tol_raw_psd * raw_max_abs_s
                    } else {
                        raw_min_s.abs() <= tol_raw_psd * raw_max_abs_s
                    };
                if ambient_ok {
                    let h_red_max = h_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
                    if h_red_max <= tol_qr_1st * proj_h_abs_max {
                        h_red.fill(0.0);
                        class = ProblemClass::LinearProgram;
                        l_h_opt = None;
                        cond_l_h = 1.0;
                        cond_h = 1.0;
                    } else {
                        class = ProblemClass::PositiveSemidefiniteQp;
                        l_h_opt = None;
                        cond_l_h = f64::INFINITY;
                        cond_h = f64::INFINITY;
                    }
                }
            }
        }
        // When equality elimination reduced a PSD QP to a pure `LinearProgram`, strip first-order
        // projection noise in `f_red` / `f_th_red` (`Q_2^T (H z_0 + f)`) consistently with `h_red`.
        if rank_eq > 0 && n_red > 0 && class == ProblemClass::LinearProgram {
            let f_red_inf = f_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if f_red_inf <= tol_qr_1st * proj_f_abs_max {
                f_red.fill(0.0);
            }
            for (t, &col_scale) in proj_f_th_abs_max.iter().enumerate() {
                let mut col_inf = 0.0f64;
                for i in 0..n_red {
                    col_inf = col_inf.max(f_th_red[i * p_eff + t].abs());
                }
                if col_inf <= tol_qr_1st * col_scale {
                    for i in 0..n_red {
                        f_th_red[i * p_eff + t] = 0.0;
                    }
                }
            }
        }
        // Disable LDP whitening (falling back to unwhitened Tier-2 while preserving `StrictConvexQp`)
        // when `L_H` sits at extreme exponent scales where triangular inversions or Gram norms would overflow/underflow.
        let l_h_safe_for_whiten = l_h_opt.as_ref().is_some_and(|l_h| {
            let mut min_diag = f64::INFINITY;
            let mut max_abs = 0.0f64;
            for i in 0..n_red {
                let d = l_h[i * n_red + i];
                if !d.is_finite() || d <= 0.0 {
                    return false;
                }
                min_diag = min_diag.min(d);
                for j in 0..=i {
                    let av = l_h[i * n_red + j].abs();
                    if !av.is_finite() {
                        return false;
                    }
                    max_abs = max_abs.max(av);
                }
            }
            min_diag >= 1e-120 && max_abs <= 1e120
        });
        if !l_h_safe_for_whiten {
            l_h_opt = None;
        }
        let is_h_red_diag = (0..n_red).all(|i| (0..i).all(|j| h_red[i * n_red + j] == 0.0));
        // Startup 1-step 106-bit EFT whitening refinement for moderate/ill-conditioned or high-dim
        // dense Hessians; well-conditioned small/medium dense Hessians (`cond_l_h <= 8 && n_red <= 64`)
        // use plain forward substitution (~3x faster while preserving high precision on near-collinear sets).
        let use_eft_whiten =
            !is_h_red_diag && (cond_l_h > 8.0 || n_red > 64 || !cond_l_h.is_finite());
        let (a_u, w_const, w_th, u_shift_c, u_shift_th, d_scale, max_rhs_ratio) =
            if let Some(ref l_h) = l_h_opt {
                let mut res_buf = if use_eft_whiten {
                    vec![0.0f64; n_red]
                } else {
                    Vec::new()
                };
                let mut dx_buf = if use_eft_whiten {
                    vec![0.0f64; n_red]
                } else {
                    Vec::new()
                };
                let mut cand_buf = if use_eft_whiten {
                    vec![0.0f64; n_red]
                } else {
                    Vec::new()
                };

                // u_shift_c = -L_H^{-1} f_red
                let mut u_c = vec![0.0f64; n_red];
                if use_eft_whiten {
                    solve_lower_eft_refine_1step(
                        l_h,
                        n_red,
                        &f_red,
                        &mut u_c,
                        &mut res_buf,
                        &mut dx_buf,
                        &mut cand_buf,
                    );
                } else {
                    u_c.copy_from_slice(&f_red);
                    solve_lower_in_place(l_h, n_red, &mut u_c);
                }
                for v in &mut u_c {
                    *v = -*v;
                }
                // u_shift_th[:, t] = -L_H^{-1} f_th_red[:, t]
                let mut u_th = vec![0.0f64; n_red * p_eff];
                let mut u_th_cols = vec![0.0f64; p_eff * n_red];
                let mut col_rhs = if use_eft_whiten {
                    vec![0.0f64; n_red]
                } else {
                    Vec::new()
                };
                let mut col_buf = vec![0.0f64; n_red];
                for t in 0..p_eff {
                    if use_eft_whiten {
                        for i in 0..n_red {
                            col_rhs[i] = f_th_red[i * p_eff + t];
                        }
                        solve_lower_eft_refine_1step(
                            l_h,
                            n_red,
                            &col_rhs,
                            &mut col_buf,
                            &mut res_buf,
                            &mut dx_buf,
                            &mut cand_buf,
                        );
                    } else {
                        for i in 0..n_red {
                            col_buf[i] = f_th_red[i * p_eff + t];
                        }
                        solve_lower_in_place(l_h, n_red, &mut col_buf);
                    }
                    let col_dst = &mut u_th_cols[t * n_red..(t + 1) * n_red];
                    for i in 0..n_red {
                        let neg_v = -col_buf[i];
                        u_th[i * p_eff + t] = neg_v;
                        col_dst[i] = neg_v;
                    }
                }

                // Fused row pass: A_u[i, :] = L_H^{-1} a_ineq[i, :]^T (since A_u = A L_H^{-T})
                // and w_const[i] = b_ineq[i] - A_u[i, :] . u_c, w_th[i, t] = b_th_ineq[i, t] - A_u[i, :] . u_th[:, t]
                // using 106-bit `eft_dot` + `two_sum` unconditionally so 54-bit cancellation never flips signs.
                let mut au = vec![0.0f64; m_ineq * n_red];
                let mut wc = vec![0.0f64; m_ineq];
                let mut wt = vec![0.0f64; m_ineq * p_eff];
                let mut min_rhs_norm = f64::INFINITY;
                let mut max_rhs_norm = 0.0f64;
                let mut max_au_norm = 0.0f64;

                let mut row_buf = vec![0.0f64; n_red];
                for i in 0..m_ineq {
                    let a_row = &a_ineq[i * n_red..(i + 1) * n_red];
                    if use_eft_whiten {
                        solve_lower_eft_refine_1step(
                            l_h,
                            n_red,
                            a_row,
                            &mut row_buf,
                            &mut res_buf,
                            &mut dx_buf,
                            &mut cand_buf,
                        );
                    } else {
                        row_buf.copy_from_slice(a_row);
                        solve_lower_in_place(l_h, n_red, &mut row_buf);
                    }
                    au[i * n_red..(i + 1) * n_red].copy_from_slice(&row_buf);

                    let au_nrm = overflow_safe_l2(&row_buf);
                    let (du_hi, du_lo) = eft_dot(&row_buf, &u_c);
                    let (s_hi, s_lo) = two_sum(b_ineq[i], -du_hi);
                    let wci = s_hi + (s_lo - du_lo);
                    max_au_norm = max_au_norm.max(au_nrm);
                    wc[i] = wci;

                    let mut wt_l1 = 0.0;
                    for t in 0..p_eff {
                        let (dt_hi, dt_lo) =
                            eft_dot(&row_buf, &u_th_cols[t * n_red..(t + 1) * n_red]);
                        let (s_hi, s_lo) = two_sum(b_th_ineq[i * p_eff + t], -dt_hi);
                        let wti = s_hi + (s_lo - dt_lo);
                        wt[i * p_eff + t] = wti;
                        wt_l1 += wti.abs();
                    }
                    if au_nrm > 1e-14 && au_nrm.is_finite() {
                        let rhs_mag = (wci.abs() + wt_l1) / au_nrm;
                        if rhs_mag > 1e-12 && rhs_mag.is_finite() {
                            min_rhs_norm = min_rhs_norm.min(rhs_mag);
                            max_rhs_norm = max_rhs_norm.max(rhs_mag);
                        }
                    }
                }
                let ratio = if min_rhs_norm.is_finite() && min_rhs_norm > 0.0 {
                    max_rhs_norm / min_rhs_norm
                } else {
                    1.0
                };
                let whiten_finite = u_c.iter().all(|v| v.is_finite())
                    && u_th.iter().all(|v| v.is_finite())
                    && au.iter().all(|v| v.is_finite())
                    && wc.iter().all(|v| v.is_finite())
                    && wt.iter().all(|v| v.is_finite())
                    && max_au_norm.is_finite()
                    && ratio.is_finite();
                if whiten_finite {
                    (
                        Some(au),
                        Some(wc),
                        Some(wt),
                        Some(u_c),
                        Some(u_th),
                        max_au_norm.max(1.0),
                        ratio,
                    )
                } else {
                    l_h_opt = None;
                    (None, None, None, None, None, 1.0, 1.0)
                }
            } else {
                (None, None, None, None, None, 1.0, 1.0)
            };

        // 7. Exact canonical odd-mantissa `u128` dyadic `mutex_partner` & `collinear_cliques`.
        let full_mutex = compute_mutex_partners(
            raw.a, raw.b, raw.b_th, raw.thmin, raw.thmax, m, n, p, &is_eq,
        );
        let mut orig_to_ineq = vec![usize::MAX; m];
        for (ii, &orig_r) in ineq_orig_indices.iter().enumerate() {
            orig_to_ineq[orig_r] = ii;
        }
        let mut mutex_partner = vec![None; m_ineq];
        for (ii, &orig_r) in ineq_orig_indices.iter().enumerate() {
            if let Some(p_orig_idx) = full_mutex[orig_r] {
                let p_ii = orig_to_ineq[p_orig_idx];
                if p_ii != usize::MAX {
                    mutex_partner[ii] = Some(p_ii);
                }
            }
        }
        let collinear_cliques = compute_collinear_cliques(
            &a_ineq,
            m_ineq,
            n_red,
            raw.a,
            n,
            rank_eq,
            &ineq_orig_indices,
        );

        let k_th_norm = b_th_norm.len();
        debug_assert_eq!(b_th_norm_err.len(), k_th_norm);
        debug_assert_eq!(a_th_norm.len(), k_th_norm * p_eff);
        let a_th_norm_is_unit = (0..k_th_norm).all(|c| {
            let row = &a_th_norm[c * p_eff..(c + 1) * p_eff];
            if !b_th_norm[c].is_finite()
                || !b_th_norm_err[c].is_finite()
                || !row.iter().all(|v| v.is_finite())
            {
                return false;
            }
            let nrm = overflow_safe_l2(row);
            nrm.is_finite() && (nrm - 1.0).abs() <= 1e-12
        });
        Ok(Self {
            instance_id: next_prob_instance_id(),
            raw,
            class,
            p_orig: p,
            p_eff,
            theta_center,
            theta_scale,
            free_param_indices,
            is_uniform_theta_scale,
            uniform_theta_scale,
            uniform_inv_theta_scale,
            inv_theta_scale_exact,
            all_free_theta_scale_pow2,
            is_zero_theta_center,
            k_th_norm,
            a_th_norm,
            b_th_norm,
            b_th_norm_err,
            a_th_norm_is_unit,
            n_orig: n,
            n_red,
            rank_eq,
            z0_const,
            z0_th,
            nullspace_z,
            m_ineq,
            ineq_orig_indices,
            h_red,
            f_red,
            f_th_red,
            a_ineq,
            b_ineq,
            b_th_ineq,
            l_h: l_h_opt,
            a_u,
            w_const,
            w_th,
            u_shift_c,
            u_shift_th,
            cond_l_h,
            cond_h,
            d_scale,
            max_rhs_ratio,
            mutex_partner,
            collinear_cliques,
        })
    }

    fn empty_with_class(raw: MpqpRawView<'a>, class: ProblemClass) -> Self {
        Self {
            instance_id: next_prob_instance_id(),
            raw,
            class,
            p_orig: raw.p,
            p_eff: 0,
            theta_center: vec![0.0; raw.p],
            theta_scale: vec![0.0; raw.p],
            free_param_indices: Vec::new(),
            is_uniform_theta_scale: false,
            uniform_theta_scale: 1.0,
            uniform_inv_theta_scale: Some(1.0),
            inv_theta_scale_exact: vec![0.0; raw.p],
            all_free_theta_scale_pow2: false,
            is_zero_theta_center: true,
            k_th_norm: 0,
            a_th_norm: Vec::new(),
            b_th_norm: Vec::new(),
            b_th_norm_err: Vec::new(),
            a_th_norm_is_unit: true,
            n_orig: raw.n,
            n_red: 0,
            rank_eq: 0,
            z0_const: vec![0.0; raw.n],
            z0_th: Vec::new(),
            nullspace_z: Vec::new(),
            m_ineq: 0,
            ineq_orig_indices: Vec::new(),
            h_red: Vec::new(),
            f_red: Vec::new(),
            f_th_red: Vec::new(),
            a_ineq: Vec::new(),
            b_ineq: Vec::new(),
            b_th_ineq: Vec::new(),
            l_h: None,
            a_u: None,
            w_const: None,
            w_th: None,
            u_shift_c: None,
            u_shift_th: None,
            cond_l_h: 1.0,
            cond_h: 1.0,
            d_scale: 1.0,
            max_rhs_ratio: 1.0,
            mutex_partner: Vec::new(),
            collinear_cliques: Vec::new(),
        }
    }

    /// Assign a fresh unique [`Self::instance_id`] after any in-place mutation (e.g. sub-box cuts).
    #[inline]
    pub fn bump_instance_id(&mut self) {
        self.instance_id = next_prob_instance_id();
    }

    /// Map normalized `theta_norm` (len `p_eff`) to original `theta_orig` (len `p_orig`).
    pub fn theta_norm_to_orig(&self, theta_norm: &[f64], out_orig: &mut [f64]) {
        assert_eq!(theta_norm.len(), self.p_eff);
        assert_eq!(out_orig.len(), self.p_orig);
        out_orig.copy_from_slice(&self.theta_center);
        for (fj, &orig_j) in self.free_param_indices.iter().enumerate() {
            out_orig[orig_j] = fmadd(self.theta_scale[orig_j], theta_norm[fj], out_orig[orig_j]);
        }
    }

    /// Recover original decision vector `z_orig` from `(z_red, theta_norm)`.
    pub fn z_red_to_orig(&self, z_red: &[f64], theta_norm: &[f64], out_z: &mut [f64]) {
        assert_eq!(z_red.len(), self.n_red);
        assert_eq!(theta_norm.len(), self.p_eff);
        assert_eq!(out_z.len(), self.n_orig);
        if self.rank_eq == 0 {
            out_z.copy_from_slice(z_red);
            return;
        }
        for i in 0..self.n_orig {
            let mut val = self.z0_const[i];
            for t in 0..self.p_eff {
                val = fmadd(self.z0_th[i * self.p_eff + t], theta_norm[t], val);
            }
            for j in 0..self.n_red {
                val = fmadd(self.nullspace_z[i * self.n_red + j], z_red[j], val);
            }
            out_z[i] = val;
        }
    }

    /// Recover original-coordinate affine law `(F_orig, g_orig)` (`n_orig x p_orig`, `n_orig`)
    /// from reduced normalized-coordinate affine law `z_red = F_red * theta_norm + g_red`
    /// using 106-bit `two_prod` + `two_sum` double-word accumulation to eliminate `-F_orig * theta_center` cancellation.
    pub fn law_red_to_orig(
        &self,
        f_red_law: &[f64],
        g_red_law: &[f64],
        out_f_orig: &mut [f64],
        out_g_orig: &mut [f64],
    ) {
        assert_eq!(f_red_law.len(), self.n_red * self.p_eff);
        assert_eq!(g_red_law.len(), self.n_red);
        assert_eq!(out_f_orig.len(), self.n_orig * self.p_orig);
        assert_eq!(out_g_orig.len(), self.n_orig);

        if self.rank_eq == 0 {
            if self.is_zero_theta_center && self.p_eff == self.p_orig {
                out_g_orig.copy_from_slice(g_red_law);
                if self.is_uniform_theta_scale {
                    let scale = self.uniform_theta_scale;
                    if scale == 1.0 {
                        out_f_orig.copy_from_slice(f_red_law);
                    } else if let Some(inv) = self.uniform_inv_theta_scale {
                        for (dst, &src) in out_f_orig.iter_mut().zip(f_red_law.iter()) {
                            *dst = src * inv;
                        }
                    } else {
                        for (dst, &src) in out_f_orig.iter_mut().zip(f_red_law.iter()) {
                            *dst = src / scale;
                        }
                    }
                } else if self.all_free_theta_scale_pow2 {
                    let p = self.p_orig;
                    for i in 0..self.n_orig {
                        let src_row = &f_red_law[i * p..(i + 1) * p];
                        let dst_row = &mut out_f_orig[i * p..(i + 1) * p];
                        for j in 0..p {
                            dst_row[j] = src_row[j] * self.inv_theta_scale_exact[j];
                        }
                    }
                } else {
                    let p = self.p_orig;
                    for i in 0..self.n_orig {
                        let src_row = &f_red_law[i * p..(i + 1) * p];
                        let dst_row = &mut out_f_orig[i * p..(i + 1) * p];
                        for j in 0..p {
                            dst_row[j] = src_row[j] / self.theta_scale[j];
                        }
                    }
                }
                return;
            }
            out_f_orig.fill(0.0);
            for i in 0..self.n_orig {
                let (mut g_hi, mut g_lo) = (g_red_law[i], 0.0f64);
                for (fj, &orig_j) in self.free_param_indices.iter().enumerate() {
                    let inv = self.inv_theta_scale_exact[orig_j];
                    let f_orig_ij = if inv > 0.0 {
                        f_red_law[i * self.p_eff + fj] * inv
                    } else {
                        f_red_law[i * self.p_eff + fj] / self.theta_scale[orig_j]
                    };
                    out_f_orig[i * self.p_orig + orig_j] = f_orig_ij;
                    let tc = self.theta_center[orig_j];
                    if tc != 0.0 {
                        let (sh_p, sh_e) = two_prod(-f_orig_ij, tc);
                        let (nh, nl) = two_sum(g_hi, sh_p);
                        g_hi = nh;
                        g_lo += nl + sh_e;
                    }
                }
                out_g_orig[i] = g_hi + g_lo;
            }
            return;
        }
        out_f_orig.fill(0.0);
        for i in 0..self.n_orig {
            let z_row = &self.nullspace_z[i * self.n_red..(i + 1) * self.n_red];
            let (zg_hi, zg_lo) = eft_dot(z_row, g_red_law);
            let (mut g_hi, mut g_lo) = two_sum(self.z0_const[i], zg_hi);
            g_lo += zg_lo;

            for (fj, &orig_j) in self.free_param_indices.iter().enumerate() {
                let mut fn_hi = self.z0_th[i * self.p_eff + fj];
                let mut fn_lo = 0.0f64;
                for j in 0..self.n_red {
                    let (p_ij, e_ij) = two_prod(z_row[j], f_red_law[j * self.p_eff + fj]);
                    let (s_hi, s_lo) = two_sum(fn_hi, p_ij);
                    fn_hi = s_hi;
                    fn_lo += s_lo + e_ij;
                }
                let (fn_hi, fn_lo) = quick_two_sum(fn_hi, fn_lo);
                let scale = self.theta_scale[orig_j];
                let q_hi = fn_hi / scale;
                let f_orig_ij = if q_hi.is_finite() {
                    let (pq, eq) = two_prod(q_hi, scale);
                    let (rh, rl) = two_sum(fn_hi, -pq);
                    let rem = (rh - eq) + (rl + fn_lo);
                    q_hi + rem / scale
                } else {
                    q_hi
                };
                out_f_orig[i * self.p_orig + orig_j] = f_orig_ij;

                let (sh_p, sh_e) = two_prod(-f_orig_ij, self.theta_center[orig_j]);
                let (nh, nl) = two_sum(g_hi, sh_p);
                g_hi = nh;
                g_lo += nl + sh_e;
            }
            out_g_orig[i] = g_hi + g_lo;
        }
    }
}

#[inline]
fn overflow_safe_l2(row: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &v in row {
        let av = v.abs();
        if av.is_nan() || av > max_abs {
            max_abs = av;
        }
    }
    if max_abs > 0.0 && max_abs.is_finite() {
        let mut sum_sq = 0.0f64;
        for &v in row {
            let s = v / max_abs;
            sum_sq = fmadd(s, s, sum_sq);
        }
        max_abs * sum_sq.sqrt()
    } else {
        max_abs
    }
}

#[inline]
fn split_f64_exp_mant(x: f64) -> (i32, f64) {
    debug_assert!(x != 0.0 && x.is_finite());
    let (y, bias) = if x.abs() < f64::MIN_POSITIVE {
        (x * f64::from_bits((1023u64 + 64) << 52), 64i32)
    } else {
        (x, 0i32)
    };
    let bits = y.to_bits();
    let e = (((bits >> 52) & 0x7ff) as i32) - 1023 - bias;
    let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1023u64 << 52));
    (e, m)
}

#[inline]
fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    while exp > 512 {
        x *= f64::from_bits((1023u64 + 512) << 52);
        exp -= 512;
    }
    while exp < -512 {
        x *= f64::from_bits((1023u64 - 512) << 52);
        exp += 512;
    }
    if exp != 0 {
        x *= f64::from_bits(((1023 + exp) as u64) << 52);
    }
    x
}

#[inline]
fn pow2_recip_scale(x: f64) -> f64 {
    if x > 0.0 && x.is_finite() {
        let (_, m_dy, e_dy) = f64_dyadic_parts(x);
        let msb = (e_dy + 63 - m_dy.leading_zeros() as i32).clamp(-960, 960);
        f64::from_bits(((1023 - msb) as u64) << 52)
    } else {
        1.0
    }
}

#[inline(always)]
fn higham_gamma_prob(steps: usize) -> f64 {
    let nu = (steps as f64) * (0.5 * f64::EPSILON);
    if nu >= 0.5 {
        f64::INFINITY
    } else {
        nu / (1.0 - nu)
    }
}

#[inline]
fn exact_pow2_recip(s: f64) -> Option<f64> {
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let bits = s.to_bits();
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    let exp = (bits >> 52) & 0x7FF;
    if frac == 0 && (2..=2045).contains(&exp) {
        let inv = 1.0 / s;
        if inv.is_finite() && (inv.to_bits() & 0x000F_FFFF_FFFF_FFFF) == 0 {
            return Some(inv);
        }
    }
    None
}

/// Solve lower-triangular `L x = rhs` with one 106-bit EFT residual-refinement step.
///
/// Accepts the refined iterate only when all updated entries are finite and the overflow-safe
/// L2 residual norm strictly improves; otherwise keeps the initial forward-substitution result.
fn solve_lower_eft_refine_1step(
    l_h: &[f64],
    n: usize,
    rhs: &[f64],
    x: &mut [f64],
    res_buf: &mut [f64],
    dx_buf: &mut [f64],
    cand_buf: &mut [f64],
) {
    x[..n].copy_from_slice(&rhs[..n]);
    solve_lower_in_place(l_h, n, &mut x[..n]);
    if n == 0 || !x[..n].iter().all(|v| v.is_finite()) {
        return;
    }

    let mut r0_max = 0.0f64;
    for i in 0..n {
        let (lx_hi, lx_lo) = eft_dot(&l_h[i * n..=i * n + i], &x[..=i]);
        let (s_hi, s_lo) = two_sum(rhs[i], -lx_hi);
        let ri = s_hi + (s_lo - lx_lo);
        if !ri.is_finite() {
            return;
        }
        res_buf[i] = ri;
        r0_max = r0_max.max(ri.abs());
    }
    if r0_max == 0.0 {
        return;
    }
    let mut r0_sq = 0.0f64;
    for &ri in res_buf[..n].iter() {
        let s = ri / r0_max;
        r0_sq = fmadd(s, s, r0_sq);
    }
    let r0_l2 = r0_max * r0_sq.sqrt();
    if !r0_l2.is_finite() {
        return;
    }

    dx_buf[..n].copy_from_slice(&res_buf[..n]);
    solve_lower_in_place(l_h, n, &mut dx_buf[..n]);
    for i in 0..n {
        let dxi = dx_buf[i];
        let xi = x[i] + dxi;
        if !dxi.is_finite() || !xi.is_finite() {
            return;
        }
        cand_buf[i] = xi;
    }

    let mut r1_max = 0.0f64;
    for i in 0..n {
        let (lx_hi, lx_lo) = eft_dot(&l_h[i * n..=i * n + i], &cand_buf[..=i]);
        let (s_hi, s_lo) = two_sum(rhs[i], -lx_hi);
        let ri = s_hi + (s_lo - lx_lo);
        if !ri.is_finite() {
            return;
        }
        res_buf[i] = ri;
        r1_max = r1_max.max(ri.abs());
    }
    let r1_l2 = if r1_max == 0.0 {
        0.0
    } else {
        let mut r1_sq = 0.0f64;
        for &ri in res_buf[..n].iter() {
            let s = ri / r1_max;
            r1_sq = fmadd(s, s, r1_sq);
        }
        r1_max * r1_sq.sqrt()
    };
    if r1_l2.is_finite() && r1_l2 < r0_l2 {
        x[..n].copy_from_slice(&cand_buf[..n]);
    }
}

#[inline]
fn row_sparsity_sig(row: &[f64]) -> (usize, u32, u64, u64) {
    let (mut fnz, mut cnt, mut nz_mask, mut rel_neg_mask) = (usize::MAX, 0u32, 0u64, 0u64);
    let mut neg0 = false;
    for (k, &v) in row.iter().enumerate() {
        if v != 0.0 {
            let bit = 1u64 << (k & 63);
            if cnt == 0 {
                fnz = k;
                neg0 = v < 0.0;
            } else if (v < 0.0) != neg0 {
                rel_neg_mask ^= bit;
            }
            nz_mask ^= bit;
            cnt += 1;
        }
    }
    (fnz, cnt, nz_mask, rel_neg_mask)
}

fn compute_collinear_cliques(
    a_ineq: &[f64],
    m_ineq: usize,
    n_red: usize,
    raw_a: &[f64],
    n_orig: usize,
    rank_eq: usize,
    ineq_orig_indices: &[usize],
) -> Vec<Vec<(usize, i8)>> {
    const STACK_SIG_CAP: usize = 64;
    let mut cliques: Vec<Vec<(usize, i8)>> = vec![Vec::new(); m_ineq];
    if m_ineq < 2 || n_red == 0 {
        return cliques;
    }

    let mut sigs_stack = [(usize::MAX, 0u32, 0u64, 0u64); STACK_SIG_CAP];
    let mut sigs_heap: Vec<(usize, u32, u64, u64)> = Vec::new();
    let sigs: &mut [(usize, u32, u64, u64)] = if m_ineq <= STACK_SIG_CAP {
        &mut sigs_stack[..m_ineq]
    } else {
        sigs_heap.resize(m_ineq, (usize::MAX, 0, 0, 0));
        &mut sigs_heap
    };
    for i in 0..m_ineq {
        sigs[i] = row_sparsity_sig(&a_ineq[i * n_red..(i + 1) * n_red]);
    }
    for i in 0..m_ineq {
        if sigs[i].0 == usize::MAX {
            continue;
        }
        let sig_i = sigs[i];
        let row_i = &a_ineq[i * n_red..(i + 1) * n_red];
        for j in (i + 1)..m_ineq {
            if sigs[j] != sig_i {
                continue;
            }
            if let Some((sgn, ..)) =
                exact_collinear_normals(row_i, &a_ineq[j * n_red..(j + 1) * n_red])
            {
                cliques[i].push((j, sgn));
                cliques[j].push((i, sgn));
            }
        }
    }

    if rank_eq > 0 && n_orig > 0 {
        let mut raw_sigs_stack = [(usize::MAX, 0u32, 0u64, 0u64); STACK_SIG_CAP];
        let mut raw_sigs_heap: Vec<(usize, u32, u64, u64)> = Vec::new();
        let raw_sigs: &mut [(usize, u32, u64, u64)] = if m_ineq <= STACK_SIG_CAP {
            &mut raw_sigs_stack[..m_ineq]
        } else {
            raw_sigs_heap.resize(m_ineq, (usize::MAX, 0, 0, 0));
            &mut raw_sigs_heap
        };
        for ii in 0..m_ineq {
            raw_sigs[ii] = if sigs[ii].1 == 0 {
                (usize::MAX, 0, 0, 0)
            } else {
                row_sparsity_sig(
                    &raw_a[ineq_orig_indices[ii] * n_orig..(ineq_orig_indices[ii] + 1) * n_orig],
                )
            };
        }
        let mut added_extra = false;
        for i in 0..m_ineq {
            if raw_sigs[i].0 == usize::MAX {
                continue;
            }
            let rsig_i = raw_sigs[i];
            let rrow_i = &raw_a[ineq_orig_indices[i] * n_orig..(ineq_orig_indices[i] + 1) * n_orig];
            for j in (i + 1)..m_ineq {
                if raw_sigs[j] != rsig_i || cliques[i].iter().any(|&(idx, _)| idx == j) {
                    continue;
                }
                if let Some((sgn, ..)) = exact_collinear_normals(
                    rrow_i,
                    &raw_a[ineq_orig_indices[j] * n_orig..(ineq_orig_indices[j] + 1) * n_orig],
                ) {
                    cliques[i].push((j, sgn));
                    cliques[j].push((i, sgn));
                    added_extra = true;
                }
            }
        }
        if added_extra {
            for list in &mut cliques {
                list.sort_unstable_by_key(|&(idx, _)| idx);
            }
        }
    }
    cliques
}

#[cfg(test)]
mod classification_and_whitening_tests {
    use super::*;

    fn mk_box_problem(
        n: usize,
        h: Vec<f64>,
        f: Vec<f64>,
        a: Vec<f64>,
        b: Vec<f64>,
        eq: Vec<u32>,
    ) -> MpqpRaw {
        let m = b.len();
        MpqpRaw {
            n,
            m,
            p: 1,
            k_th: 0,
            n_eq: eq.len(),
            flags: 0,
            h,
            f,
            f_th: vec![0.0; n],
            a,
            b,
            b_th: vec![0.0; m],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq,
            meta_json: String::new(),
        }
    }

    #[test]
    fn extreme_scale_spd_and_psd_hessians_classify_without_nonfinite_pollution() {
        for (n, h) in [
            (2usize, vec![1e300, 0.0, 0.0, 1e300]),
            (2usize, vec![1e-310, 0.0, 0.0, 1e-310]),
            (1usize, vec![1e-310]),
            (2usize, vec![1e308, 0.0, 0.0, 1e308]),
        ] {
            let (cls, l_opt, cond_l, cond_h) = classify_problem_with_chol(&h, n);
            assert_eq!(cls, ProblemClass::StrictConvexQp);
            let lh = l_opt.expect("scaled Cholesky factor must succeed");
            assert!(lh.iter().all(|v| v.is_finite()));
            assert!(cond_l.is_finite() && cond_h.is_finite());

            let a = if n == 2 {
                vec![1.0, 0.0, 0.0, 1.0]
            } else {
                vec![1.0]
            };
            let b = vec![1.0; n];
            let raw = mk_box_problem(n, h, vec![1.0; n], a, b, vec![]);
            let prob = NormalizedProblem::from_raw(&raw).expect("normalization must succeed");
            assert_eq!(prob.class, ProblemClass::StrictConvexQp);
            assert!(prob.cond_l_h.is_finite() && prob.cond_h.is_finite());
            assert!(prob.d_scale.is_finite() && prob.max_rhs_ratio.is_finite());
            assert!(
                prob.l_h.is_none(),
                "extreme scale must disable LDP whitening safely"
            );
            assert!(prob.a_u.is_none() && prob.w_const.is_none() && prob.w_th.is_none());
            assert!(prob.u_shift_c.is_none() && prob.u_shift_th.is_none());
        }

        // Moderate L_H whose whitened products still overflow must also fall back cleanly.
        let raw_whiten_ovf = mk_box_problem(
            2,
            vec![1e-200, 0.0, 0.0, 1e-200],
            vec![1e250, 0.0],
            vec![1e250, 0.0, 0.0, 1.0],
            vec![1.0, 1.0],
            vec![],
        );
        let prob_ovf =
            NormalizedProblem::from_raw(&raw_whiten_ovf).expect("whitening overflow must fallback");
        assert_eq!(prob_ovf.class, ProblemClass::StrictConvexQp);
        assert!(prob_ovf.l_h.is_none() && prob_ovf.a_u.is_none() && prob_ovf.w_const.is_none());
        assert!(prob_ovf.d_scale.is_finite() && prob_ovf.max_rhs_ratio.is_finite());

        // f64::MAX-scale rank-1 PSD and indefinite matrices must not overflow symmetrization/Jacobi.
        let (cls_psd, _, _, _) = classify_problem_with_chol(&[1e308, 1e308, 1e308, 1e308], 2);
        assert_eq!(cls_psd, ProblemClass::PositiveSemidefiniteQp);
        let (cls_nc, _, _, _) = classify_problem_with_chol(&[-1e308, -1e308, -1e308, -1e308], 2);
        assert_eq!(cls_nc, ProblemClass::NonConvex);
    }

    #[test]
    fn equality_projected_rank1_psd_hessian_is_not_misclassified_nonconvex() {
        // H = a a^T with a = (1, 2, 3)^T and equality a^T z = 0 => Q_2^T H Q_2 = 0 (LinearProgram).
        let a_vec = [1.0f64, 2.0, 3.0];
        let mut h = vec![0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                h[i * 3 + j] = a_vec[i] * a_vec[j];
            }
        }
        let raw = mk_box_problem(
            3,
            h.clone(),
            vec![0.0, 1.0, -1.0],
            vec![1.0, 2.0, 3.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            vec![0.0, 1.0, 1.0],
            vec![0],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize rank-1 PSD with equality");
        assert_eq!(prob.class, ProblemClass::LinearProgram);
        assert!(prob.h_red.iter().all(|&v| v == 0.0));

        // Ambient H = diag(1, 0, 0) + a a^T with a^T z = 0 remains convex (PSD or StrictConvex), never NonConvex.
        let mut h_mixed = h;
        h_mixed[0] += 1.0;
        let raw_mixed = mk_box_problem(
            3,
            h_mixed,
            vec![0.0, 1.0, -1.0],
            vec![1.0, 2.0, 3.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            vec![0.0, 1.0, 1.0],
            vec![0],
        );
        let prob_mixed =
            NormalizedProblem::from_raw(&raw_mixed).expect("normalize mixed PSD with equality");
        assert_ne!(prob_mixed.class, ProblemClass::NonConvex);
    }

    #[test]
    fn multiscale_spd_classifies_strict_convex_while_multiscale_rank1_stays_psd() {
        // 1. Exact diagonal SPD spanning [2^-50, 2^50] (cond_H = 2^100 > 1/eps):
        //    Sylvester diagonal congruence proves StrictConvexQp with exact Cholesky factor.
        let n = 6usize;
        let exps = [-50i32, -30, -10, 10, 30, 50];
        let mut h_ms = vec![0.0f64; n * n];
        for i in 0..n {
            h_ms[i * n + i] = scale_pow2(1.0, exps[i]);
        }
        let (cls, l_opt, cond_l, cond_h) = classify_problem_with_chol(&h_ms, n);
        assert_eq!(cls, ProblemClass::StrictConvexQp);
        let l = l_opt.expect("multiscale diagonal SPD must return exact Cholesky factor");
        for i in 0..n {
            let expected_diag = scale_pow2(1.0, exps[i] / 2);
            assert!(
                (l[i * n + i] - expected_diag).abs() <= 1e-15 * expected_diag,
                "diag {i}: got {:e}, expected {:e}",
                l[i * n + i],
                expected_diag
            );
        }
        assert!(cond_l > 1e14 && cond_h > 1e28);

        // 2. Multiscale rank-1 PSD matrix v v^T with v = [2^25, 2^-25, 1.0]:
        //    Diagonal congruence preserves rank 1, so it MUST still classify as PSD (never SPD).
        let v = [scale_pow2(1.0, 25), scale_pow2(1.0, -25), 1.0];
        let mut h_r1 = vec![0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                h_r1[i * 3 + j] = v[i] * v[j];
            }
        }
        let (cls_r1, l_r1, _, _) = classify_problem_with_chol(&h_r1, 3);
        assert_eq!(cls_r1, ProblemClass::PositiveSemidefiniteQp);
        assert!(l_r1.is_none());
    }

    #[test]
    fn equality_elimination_and_whitening_preserve_54bit_eft_cancellation_sign() {
        // Exact 54-bit cancellation:
        // a_0 = 64 + 2^-21, z_0 = 64 - 2^-21 => exact a_0*z_0 = 4096 - 2^-42 (fl rounds UP to 4096).
        // With z_1 = 2^-43 and b = 4096:
        //   exact b - (a_0*z_0 + 1*z_1) = +2^-42 - 2^-43 = +2^-43 > 0 (feasible),
        //   while non-FMA 53-bit fmadd yields 4096 - 4096 - 2^-43 = -2^-43 < 0 (false infeasible).
        let a0 = 64.0 + scale_pow2(1.0, -21);
        let z0 = 64.0 - scale_pow2(1.0, -21);
        let z1 = scale_pow2(1.0, -43);
        let expected = scale_pow2(1.0, -43);

        // 1. Equality-elimination path (Step 5: `b_ineq`).
        let raw_eq = mk_box_problem(
            3,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![
                1.0, 0.0, 0.0, // eq 0: z_0 = z0
                0.0, 1.0, 0.0, // eq 1: z_1 = z1
                a0, 1.0, 0.0, // ineq 0: a0*z_0 + z_1 <= 4096
            ],
            vec![z0, z1, 4096.0],
            vec![0, 1],
        );
        let prob_eq = NormalizedProblem::from_raw(&raw_eq).expect("normalize 54-bit eq cancel");
        assert_eq!(prob_eq.class, ProblemClass::StrictConvexQp);
        assert!(
            (prob_eq.b_ineq[0] - expected).abs() <= 1e-15 * expected,
            "b_ineq[0] lost 54-bit cancellation sign: got {:e}, expected {:e}",
            prob_eq.b_ineq[0],
            expected
        );

        // 2. Whitening path (Step 6: `w_const` when `cond_l_h == 1`, `use_eft_whiten == false`).
        let raw_wh = mk_box_problem(
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![-z0, -z1],
            vec![a0, 1.0],
            vec![4096.0],
            vec![],
        );
        let prob_wh = NormalizedProblem::from_raw(&raw_wh).expect("normalize 54-bit whiten cancel");
        let wc = prob_wh.w_const.as_ref().expect("whitening active for H=I");
        assert!(
            (wc[0] - expected).abs() <= 1e-15 * expected,
            "w_const[0] lost 54-bit cancellation sign: got {:e}, expected {:e}",
            wc[0],
            expected
        );
    }
}
