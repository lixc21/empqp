//! Independent parameter-domain normalization, FBBT region geometry, H-rep audit, and Farkas certificates.
//!
//! # Architectural Boundary
//! Reconstructs the normalized parameter domain `K_norm` (`[-1, 1]^{free}` plus fixed-parameter equalities
//! and `A_th^T theta <= b_th`) and normalized critical-region polyhedra directly from `&MpqpRaw` and
//! `&ExplicitSolution`, with zero reliance on `empqp-offline` normalization or presolve structures.
//!
//! # Key Types
//! - [`RawNormDomain`]: Independent `(center, scale, free_dims)` map and normalized `K_norm` halfspaces.
//! - [`NormalizedRegion`]: Region halfspaces transformed into normalized coordinates with two-pass FBBT AABBs.
//! - [`PrimalFeasAudit`]: Pointwise primal feasibility or 106-bit certified Farkas infeasibility cut in `K_norm`.
//!
//! # Core Functions & Data Flow
//! - [`RawNormDomain::from_raw`] & [`NormalizedRegion::build_with_deadline`]: Build normalized domain and region geometry.
//! - [`audit_region_hrep_and_interior`]: Verify reported Chebyshev center containment (`InteriorFailure`)
//!   and compare reported `cheb_radii_norm` against an independent Chebyshev ball LP (`HrepMismatch`).
//! - [`audit_primal_feasibility_and_farkas`] & [`normalized_law_diff`]: Certify primal feasibility / Farkas
//!   infeasibility cuts via Phase-I `DualSimplexLp` and measure scale-normalized control-law separation.

use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, eft_dot_value, two_prod, two_sum};
use empqp_core::linalg::{jacobi_svd, neumaier_dot_with_err};
use empqp_core::lp::{CenterVec, ChebLpResult, ChebStatus, DualSimplexLp, LpStatus};
use empqp_core::problem::classify_problem_with_chol;
use empqp_core::types::{ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags};

use crate::kkt::{RegionKktAudit, Stage23Scratch, VerifyRawPrecomp};
use crate::structural::{eft_affine_eval, eft_affine_sub, eval_law_eft};
use crate::types::{VerifyConfig, VerifyReport};

/// Overflow- and subnormal-safe Euclidean norm `||v||_2` using direct division by `a_inf`
/// (never multiplying by `1.0 / a_inf`, which overflows for subnormal magnitudes).
#[inline]
pub(crate) fn l2_norm_safe(v: &[f64]) -> f64 {
    let mut a_inf = 0.0f64;
    for &x in v {
        let ax = x.abs();
        if ax.is_nan() || ax > a_inf {
            a_inf = ax;
        }
    }
    if a_inf == 0.0 || !a_inf.is_finite() {
        return a_inf;
    }
    let mut s = 0.0f64;
    for &x in v {
        let sx = x / a_inf;
        s = fmadd(sx, sx, s);
    }
    a_inf * s.sqrt()
}

#[inline]
fn split_f64_exp_mant(x: f64) -> Option<(i32, f64)> {
    if x == 0.0 || !x.is_finite() {
        return None;
    }
    let (y, bias) = if x.abs() < f64::MIN_POSITIVE {
        (x * f64::from_bits((1023u64 + 64) << 52), 64i32)
    } else {
        (x, 0i32)
    };
    let bits = y.to_bits();
    let e = (((bits >> 52) & 0x7ff) as i32) - 1023 - bias;
    let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1023u64 << 52));
    Some((e, m))
}

#[inline]
fn scale_f64_pow2(mut x: f64, mut shift: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || shift == 0 {
        return x;
    }
    while shift > 1000 {
        x *= f64::from_bits(((1023 + 1000) as u64) << 52);
        shift -= 1000;
    }
    while shift < -1000 {
        x *= f64::from_bits(((1023 - 1000) as u64) << 52);
        shift += 1000;
    }
    x * f64::from_bits(((1023 + shift) as u64) << 52)
}

/// Transform original halfspace `row_o^T theta_orig <= b_o` into normalized coordinates
/// `out_a^T theta_norm <= b_norm` (`theta_orig = c + s * theta_norm`) together with its pre-shift
/// row scale `orig_scale`. If any product `row_o[j] * s[j]` or `row_o[j] * c[j]` overflows or
/// underflows `f64`, uniformly rescales the entire row by an exact power of two in exponent space
/// so constraints never degenerate into `Inf <= Inf` or `0 <= 0` and get silently dropped.
fn transform_halfspace_row_to_norm(
    row_o: &[f64],
    b_o: f64,
    c: &[f64],
    s: &[f64],
    out_a: &mut [f64],
) -> (f64, f64, f64) {
    let p = row_o.len();
    let mut orig_scale = b_o.abs();
    let mut all_finite = b_o.is_finite();
    for j in 0..p {
        let aj = row_o[j];
        let prod_s = aj * s[j];
        out_a[j] = prod_s;
        orig_scale += aj.abs() * (c[j].abs() + s[j]);
        if !prod_s.is_finite()
            || (aj != 0.0 && s[j] != 0.0 && prod_s.abs() < f64::MIN_POSITIVE)
            || (aj != 0.0 && c[j] != 0.0 && (aj * c[j]).abs() < f64::MIN_POSITIVE)
        {
            all_finite = false;
        }
    }
    let b_n = b_o - eft_dot_value(row_o, c);
    if all_finite && b_n.is_finite() && orig_scale.is_finite() {
        let nrm = l2_norm_safe(out_a);
        if nrm.is_finite() {
            return (b_n, nrm, orig_scale);
        }
    }

    // Overflow fallback: if raw inputs themselves are non-finite, propagate non-finite immediately.
    if !b_o.is_finite()
        || !row_o.iter().all(|v| v.is_finite())
        || !c.iter().all(|v| v.is_finite())
        || !s.iter().all(|v| v.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let mut e_max: Option<i32> = split_f64_exp_mant(b_o).map(|(e, _)| e);
    for j in 0..p {
        if let Some((ea, _)) = split_f64_exp_mant(row_o[j]) {
            if let Some((es, _)) = split_f64_exp_mant(s[j]) {
                let eff = ea.saturating_add(es);
                e_max = Some(e_max.map_or(eff, |m| m.max(eff)));
            }
            if let Some((ec, _)) = split_f64_exp_mant(c[j]) {
                let eff = ea.saturating_add(ec);
                e_max = Some(e_max.map_or(eff, |m| m.max(eff)));
            }
        }
    }
    let shift = -e_max.unwrap_or(0);
    let b_scaled = scale_f64_pow2(b_o, shift);
    let mut scale_s = b_scaled.abs();
    let mut dot_c_s = 0.0f64;
    for j in 0..p {
        if let Some((ea, ma)) = split_f64_exp_mant(row_o[j]) {
            let as_val = if let Some((es, ms)) = split_f64_exp_mant(s[j]) {
                scale_f64_pow2(ma * ms, ea.saturating_add(es).saturating_add(shift))
            } else {
                0.0
            };
            let ac_val = if let Some((ec, mc)) = split_f64_exp_mant(c[j]) {
                scale_f64_pow2(ma * mc, ea.saturating_add(ec).saturating_add(shift))
            } else {
                0.0
            };
            out_a[j] = as_val;
            dot_c_s += ac_val;
            scale_s += ac_val.abs() + as_val.abs();
        } else {
            out_a[j] = 0.0;
        }
    }
    let b_n_s = b_scaled - dot_c_s;
    let nrm_s = l2_norm_safe(out_a);
    (b_n_s, nrm_s, scale_s)
}

#[inline]
fn pow2_scale_for_box(big_box: f64) -> f64 {
    let target = big_box / 1e8;
    if !target.is_finite() || target <= 1.0 {
        return 1.0;
    }
    let exp = target.log2().ceil() as i32;
    2.0f64.powi(exp.clamp(0, 400))
}

#[inline]
pub(crate) fn proj_dir_coord(j: usize) -> f64 {
    (((j + 1) as f64) * 1.618_033_988_749_895).sin()
}

/// Direct raw parameter-box normalization `(c, s)` and explicit `K_norm` halfspaces
/// computed strictly from `&MpqpRaw` (zero dependency on `NormalizedProblem`).
#[derive(Clone, Debug)]
pub struct RawNormDomain {
    pub p: usize,
    pub c: Vec<f64>,
    pub s: Vec<f64>,
    pub free_dims: Vec<usize>,
    pub empty_domain: bool,
    pub ath_norm: Vec<f64>,
    pub bth_norm: Vec<f64>,
    pub ath_norms: Vec<f64>,
    pub n_ath: usize,
}

impl RawNormDomain {
    pub fn from_raw(raw: &MpqpRaw) -> Self {
        let p = raw.p;
        let (mut c, mut s, mut free_dims) =
            (vec![0.0f64; p], vec![0.0f64; p], Vec::with_capacity(p));
        let mut empty_domain = false;
        for j in 0..p {
            if raw.thmin[j] > raw.thmax[j] {
                empty_domain = true;
            }
            if raw.thmin[j] == raw.thmax[j] {
                c[j] = raw.thmin[j];
            } else {
                c[j] = 0.5 * raw.thmin[j] + 0.5 * raw.thmax[j];
                s[j] = (0.5 * raw.thmax[j] - 0.5 * raw.thmin[j]).max(0.0);
                if s[j] > 0.0 {
                    free_dims.push(j);
                }
            }
        }

        let mut ath_norm = Vec::with_capacity(raw.k_th * p);
        let mut bth_norm = Vec::with_capacity(raw.k_th);
        let mut ath_norms = Vec::with_capacity(raw.k_th);
        let mut col_orig = vec![0.0f64; p];
        let mut row_norm = vec![0.0f64; p];
        for col in 0..raw.k_th {
            for j in 0..p {
                col_orig[j] = raw.ath[j * raw.k_th + col];
            }
            let (b_n, nrm, orig_scale) =
                transform_halfspace_row_to_norm(&col_orig, raw.bth[col], &c, &s, &mut row_norm);
            if !nrm.is_finite() || !b_n.is_finite() || !orig_scale.is_finite() {
                empty_domain = true;
                continue;
            }
            if !(nrm > 1e-14 * orig_scale) {
                let infeasible_zero = if orig_scale == 0.0 {
                    b_n < 0.0
                } else {
                    b_n < -1e-12 * orig_scale
                };
                if infeasible_zero {
                    empty_domain = true;
                }
            } else {
                let inv = 1.0 / nrm;
                if inv.is_finite() {
                    for &v in &row_norm {
                        ath_norm.push(v * inv);
                    }
                    bth_norm.push(b_n * inv);
                } else {
                    for &v in &row_norm {
                        ath_norm.push(v / nrm);
                    }
                    bth_norm.push(b_n / nrm);
                }
                ath_norms.push(1.0);
            }
        }
        let n_ath = bth_norm.len();
        Self {
            p,
            c,
            s,
            free_dims,
            empty_domain,
            ath_norm,
            bth_norm,
            ath_norms,
            n_ath,
        }
    }

    pub fn orig_to_norm(&self, theta_orig: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; self.p];
        self.orig_to_norm_into(theta_orig, &mut out);
        out
    }

    #[inline]
    pub(crate) fn orig_to_norm_into(&self, theta_orig: &[f64], out: &mut [f64]) {
        for j in 0..self.p {
            out[j] = if self.s[j] > 0.0 {
                (theta_orig[j] - self.c[j]) / self.s[j]
            } else {
                0.0
            };
        }
    }

    pub fn norm_to_orig(&self, theta_norm: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; self.p];
        self.norm_to_orig_into(theta_norm, &mut out);
        out
    }

    #[inline]
    pub(crate) fn norm_to_orig_into(&self, theta_norm: &[f64], out: &mut [f64]) {
        for j in 0..self.p {
            out[j] = self.c[j] + self.s[j] * theta_norm[j];
        }
    }

    #[inline]
    pub(crate) fn fill_anchor_slacks(&self, anchor: &[f64], out_slacks: &mut Vec<f64>) {
        let p = self.p;
        out_slacks.resize(self.n_ath, 0.0);
        for i in 0..self.n_ath {
            out_slacks[i] =
                self.bth_norm[i] - eft_dot_value(&self.ath_norm[i * p..(i + 1) * p], anchor);
        }
    }

    #[inline]
    pub(crate) fn ray_max_in_k_with_slacks(
        &self,
        anchor: &[f64],
        dom_slacks: &[f64],
        dir: &[f64],
    ) -> f64 {
        let p = self.p;
        let mut tmax = f64::INFINITY;
        for &j in &self.free_dims {
            let dj = dir[j];
            if dj > 1e-14 {
                tmax = tmax.min((1.0 - anchor[j]) / dj);
            } else if dj < -1e-14 {
                tmax = tmax.min((1.0 + anchor[j]) / (-dj));
            }
        }
        for (i, &sl) in dom_slacks.iter().enumerate() {
            let row = &self.ath_norm[i * p..(i + 1) * p];
            let ad = (0..p).fold(0.0f64, |acc, j| fmadd(row[j], dir[j], acc));
            if ad > 1e-14 * self.ath_norms[i] {
                tmax = tmax.min(sl / ad);
            }
        }
        tmax.max(0.0)
    }

    #[inline]
    pub(crate) fn ray_max_in_k_axis_with_slacks(
        &self,
        anchor: &[f64],
        dom_slacks: &[f64],
        axis_j: usize,
        sgn: f64,
    ) -> f64 {
        let p = self.p;
        let mut tmax = if sgn > 0.0 {
            1.0 - anchor[axis_j]
        } else {
            1.0 + anchor[axis_j]
        };
        for (i, &sl) in dom_slacks.iter().enumerate() {
            let ad = sgn * self.ath_norm[i * p + axis_j];
            if ad > 1e-14 * self.ath_norms[i] {
                tmax = tmax.min(sl / ad);
            }
        }
        tmax.max(0.0)
    }

    pub(crate) fn halfspaces_to_norm_with_scales(
        &self,
        a_orig: &[f64],
        b_orig: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (p, q) = (self.p, b_orig.len());
        let (mut a_norm, mut b_norm, mut norms, mut orig_scales) = (
            vec![0.0f64; q * p],
            vec![0.0f64; q],
            vec![0.0f64; q],
            vec![0.0f64; q],
        );
        for i in 0..q {
            let row_o = &a_orig[i * p..(i + 1) * p];
            let (bn, nrm, osc) = transform_halfspace_row_to_norm(
                row_o,
                b_orig[i],
                &self.c,
                &self.s,
                &mut a_norm[i * p..(i + 1) * p],
            );
            b_norm[i] = bn;
            norms[i] = nrm;
            orig_scales[i] = osc;
        }
        (a_norm, b_norm, norms, orig_scales)
    }

    pub fn halfspaces_to_norm(
        &self,
        a_orig: &[f64],
        b_orig: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (a_norm, b_norm, norms, _) = self.halfspaces_to_norm_with_scales(a_orig, b_orig);
        (a_norm, b_norm, norms)
    }

    pub fn k_norm_violation(&self, theta_norm: &[f64]) -> f64 {
        if self.empty_domain {
            return f64::INFINITY;
        }
        let mut max_v = f64::NEG_INFINITY;
        for &j in &self.free_dims {
            max_v = max_v.max(theta_norm[j] - 1.0).max(-theta_norm[j] - 1.0);
        }
        for i in 0..self.n_ath {
            let row = &self.ath_norm[i * self.p..(i + 1) * self.p];
            max_v =
                max_v.max((eft_dot_value(row, theta_norm) - self.bth_norm[i]) / self.ath_norms[i]);
        }
        if max_v == f64::NEG_INFINITY {
            0.0
        } else {
            max_v
        }
    }

    pub fn k_norm_margin(&self, theta_norm: &[f64]) -> f64 {
        if self.empty_domain {
            return -1.0;
        }
        if self.free_dims.is_empty() {
            return 0.0;
        }
        let mut min_m = f64::INFINITY;
        for &j in &self.free_dims {
            min_m = min_m.min(1.0 - theta_norm[j]).min(1.0 + theta_norm[j]);
        }
        for i in 0..self.n_ath {
            let row = &self.ath_norm[i * self.p..(i + 1) * self.p];
            let (dot, err) = neumaier_dot_with_err(row, theta_norm);
            min_m = min_m.min((self.bth_norm[i] - dot - err) / self.ath_norms[i]);
        }
        min_m
    }

    pub fn ray_max_in_k(&self, origin: &[f64], dir: &[f64]) -> f64 {
        if self.empty_domain {
            return 0.0;
        }
        let mut tmax = f64::INFINITY;
        for &j in &self.free_dims {
            let d = dir[j];
            if d > 1e-14 {
                tmax = tmax.min((1.0 - origin[j]) / d);
            } else if d < -1e-14 {
                tmax = tmax.min((-1.0 - origin[j]) / d);
            }
        }
        for i in 0..self.n_ath {
            let row = &self.ath_norm[i * self.p..(i + 1) * self.p];
            let ad = eft_dot_value(row, dir);
            if ad > 1e-14 * self.ath_norms[i] {
                tmax = tmax.min((self.bth_norm[i] - eft_dot_value(row, origin)) / ad);
            }
        }
        tmax.max(0.0)
    }

    pub fn is_on_k_boundary(&self, unit_a: &[f64], unit_b: f64) -> bool {
        for &j in &self.free_dims {
            if unit_a[j].abs() >= 1.0 - 1e-9 && (unit_b - 1.0).abs() <= 1e-7 {
                return true;
            }
        }
        for i in 0..self.n_ath {
            let nrm = self.ath_norms[i];
            let row = &self.ath_norm[i * self.p..(i + 1) * self.p];
            if eft_dot_value(unit_a, row) / nrm >= 1.0 - 1e-9
                && (unit_b - self.bth_norm[i] / nrm).abs() <= 1e-7
            {
                return true;
            }
        }
        false
    }
}

/// Independently check whether `&MpqpRaw` has a strictly positive definite Hessian `H > 0`.
pub fn is_strictly_convex_raw(raw: &MpqpRaw) -> bool {
    let n = raw.n;
    let mut h_sym = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            h_sym[i * n + j] = raw.h_sym(i, j);
        }
    }
    classify_problem_with_chol(&h_sym, n).0 == ProblemClass::StrictConvexQp
}

/// Outcome of the unified zero-trust Phase-I primal feasibility + Farkas cut audit.
pub enum PrimalFeasAudit {
    Feasible,
    Infeasible {
        farkas_cut_norm: Option<(Vec<f64>, f64)>,
    },
    Unknown,
}

/// Single shared zero-trust Phase-I primal feasibility & 106-bit Farkas separating-cut LP on `&MpqpRaw`
/// using true unit-2-norm scaling (`1.0 / nrm`, zero `nrm.max(1.0)` distortion!).
pub fn audit_primal_feasibility_and_farkas(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    a_row_norms: &[f64],
    is_eq: &[bool],
    theta_orig: &[f64],
    want_cut: bool,
    deadline: Option<Instant>,
) -> PrimalFeasAudit {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    if m == 0 {
        return PrimalFeasAudit::Feasible;
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return PrimalFeasAudit::Unknown;
    }

    let (mut rhs, mut rhs_scale, mut zero_feas) = (vec![0.0f64; m], 1.0f64, true);
    for i in 0..m {
        let r = raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], theta_orig);
        if !r.is_finite() {
            return PrimalFeasAudit::Unknown;
        }
        rhs[i] = r;
        let row_s = 1.0 + r.abs();
        rhs_scale = rhs_scale.max(row_s);
        let v0 = if is_eq[i] { r.abs() } else { (-r).max(0.0) };
        if v0 > 1e-12 * row_s {
            zero_feas = false;
        }
    }
    if zero_feas {
        return PrimalFeasAudit::Feasible;
    }

    let d = n + 1;
    let mut c = vec![0.0f64; d];
    c[n] = 1.0;
    let mut lp_a = Vec::with_capacity((m + raw.n_eq + 2 * n + 1) * d);
    let mut lp_b = Vec::with_capacity(m + raw.n_eq + 2 * n + 1);
    let mut row_map: Vec<(usize, f64, f64)> = Vec::with_capacity(m + raw.n_eq);
    let mut norm_rhs_scale = 1.0f64;

    for i in 0..m {
        let (row, nrm, row_s) = (
            &raw.a[i * n..(i + 1) * n],
            a_row_norms[i],
            1.0 + rhs[i].abs(),
        );
        if !nrm.is_finite() {
            return PrimalFeasAudit::Unknown;
        }
        if nrm == 0.0 {
            if (is_eq[i] && rhs[i].abs() > 1e-10 * row_s) || (!is_eq[i] && rhs[i] < -1e-10 * row_s)
            {
                let cut = want_cut
                    .then(|| {
                        build_farkas_cut_from_y(
                            raw,
                            dom,
                            {
                                let mut y = vec![0.0; m];
                                y[i] = if is_eq[i] && rhs[i] > 0.0 { -1.0 } else { 1.0 };
                                y
                            },
                            theta_orig,
                        )
                    })
                    .flatten();
                return PrimalFeasAudit::Infeasible {
                    farkas_cut_norm: cut,
                };
            }
            continue;
        }
        let inv_s = 1.0 / nrm;
        let rhs_scaled = if inv_s.is_finite() {
            rhs[i] * inv_s
        } else {
            rhs[i] / nrm
        };
        if !rhs_scaled.is_finite() {
            if !is_eq[i] && rhs[i] > 0.0 {
                continue;
            }
            return PrimalFeasAudit::Unknown;
        }
        if is_eq[i] || rhs[i] < 0.0 {
            norm_rhs_scale = norm_rhs_scale.max(rhs_scaled.abs());
        }
        for &sgn in if is_eq[i] {
            &[1.0f64, -1.0][..]
        } else {
            &[1.0f64][..]
        } {
            if inv_s.is_finite() {
                for &v in row {
                    lp_a.push(sgn * v * inv_s);
                }
            } else {
                for &v in row {
                    lp_a.push(sgn * (v / nrm));
                }
            }
            lp_a.push(-1.0);
            lp_b.push(sgn * rhs_scaled);
            row_map.push((i, sgn, nrm));
        }
    }
    lp_a.extend(std::iter::repeat_n(0.0, n));
    lp_a.push(-1.0);
    lp_b.push(1.0);
    let n_real = lp_b.len();
    let n_constr = row_map.len();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OrigFeasState {
        Feasible,
        Violated,
        NonFinite,
    }
    let check_orig_feas = |z_c: &[f64], tol_rel: f64| -> OrigFeasState {
        if !z_c.iter().all(|v| v.is_finite()) {
            return OrigFeasState::NonFinite;
        }
        let mut any_nonfinite = false;
        let mut any_violated = false;
        for i in 0..m {
            if !rhs[i].is_finite() {
                return OrigFeasState::NonFinite;
            }
            let a_row = &raw.a[i * n..(i + 1) * n];
            let az = eft_dot_value(a_row, z_c);
            let mut row_dot_abs = 0.0f64;
            for j in 0..n {
                row_dot_abs += a_row[j].abs() * z_c[j].abs();
            }
            if !az.is_finite() || !row_dot_abs.is_finite() {
                any_nonfinite = true;
                continue;
            }
            let tol_bound = tol_rel * (1.0 + rhs[i].abs() + row_dot_abs);
            if !tol_bound.is_finite() {
                any_nonfinite = true;
                continue;
            }
            let diff = az - rhs[i];
            if !diff.is_finite() {
                any_nonfinite = true;
                continue;
            }
            let viol = if is_eq[i] { diff.abs() } else { diff.max(0.0) };
            if !viol.is_finite() {
                any_nonfinite = true;
                continue;
            }
            if viol > tol_bound {
                any_violated = true;
            }
        }
        if any_nonfinite {
            OrigFeasState::NonFinite
        } else if any_violated {
            OrigFeasState::Violated
        } else {
            OrigFeasState::Feasible
        }
    };

    const MAX_Z_BOX: f64 = 1e100;
    let b0 = (1e5 * norm_rhs_scale).clamp(1e5, MAX_Z_BOX);
    let b1 = (1e9 * norm_rhs_scale.max(rhs_scale)).clamp(b0, MAX_Z_BOX);
    let mut boxes = vec![b0];
    if b1 > b0 * 1.5 {
        boxes.push(b1);
    }
    let mut lp = DualSimplexLp::empty();
    let mut attempt = 0usize;
    while attempt < boxes.len() {
        let big_box = boxes[attempt];
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return PrimalFeasAudit::Unknown;
        }
        let z_scale = if big_box > 1e12 {
            pow2_scale_for_box(big_box)
        } else {
            1.0
        };
        let box_scaled = big_box / z_scale;
        let (mut a_try, mut b_try) = (lp_a.clone(), lp_b.clone());
        // Consistent joint substitution `(z, s) = z_scale * (z_tilde, s_tilde)`:
        // keep slack column `-1.0` unchanged on all constraint rows and only scale `b_try[r] /= z_scale`,
        // leaving the lower-bound row `-s_tilde <= 1.0` at O(1).
        if z_scale > 1.0 {
            let inv_zs = 1.0 / z_scale;
            for r in 0..n_constr {
                b_try[r] *= inv_zs;
            }
        }
        for j in 0..n {
            for &sgn in &[1.0f64, -1.0] {
                for k in 0..d {
                    a_try.push(if k == j { sgn } else { 0.0 });
                }
                b_try.push(box_scaled);
            }
        }
        lp.reset_in_place(d, &c, &a_try, &b_try);
        lp.set_deadline(deadline);
        let cert = lp.solve();
        match cert.status {
            LpStatus::Optimal => {
                let z_cand: Vec<f64> = cert.x[0..n].iter().map(|&v| v * z_scale).collect();
                let eff_obj = cert.objective * z_scale;
                let feas_state = if eff_obj.is_finite() {
                    check_orig_feas(&z_cand, 1e-9)
                } else {
                    OrigFeasState::NonFinite
                };
                let feas_certified = if eff_obj <= 1e-9 {
                    feas_state == OrigFeasState::Feasible
                } else if cert.objective <= 1e-12 {
                    check_orig_feas(&z_cand, 1e-12) == OrigFeasState::Feasible
                } else {
                    false
                };
                if feas_certified {
                    return PrimalFeasAudit::Feasible;
                }
                let box_active = cert.y[n_real..]
                    .iter()
                    .any(|&yi| yi > 1e-15 || yi * box_scaled > 1e-12);
                let mut g_ok = false;
                let mut yb_val = f64::NAN;
                let mut s_ray_val = f64::INFINITY;
                if !box_active && eff_obj.is_finite() && eff_obj > 1e-11 {
                    let mut y_signed = vec![0.0f64; m];
                    for (lp_r, &(orig_i, sgn, nrm)) in row_map.iter().enumerate() {
                        let yk = cert.y[lp_r].max(0.0);
                        if yk > 0.0 {
                            y_signed[orig_i] += (sgn * yk) / nrm;
                        }
                    }
                    if let Some(ev) = eval_farkas_ray_orig_with_cols(
                        raw,
                        a_row_norms,
                        is_eq,
                        &rhs,
                        &y_signed,
                        None,
                        None,
                    ) {
                        let cert_ray = if ev.ok {
                            Some((ev.yb, ev.s_ray))
                        } else if !ev.cols_ok {
                            repair_farkas_ray_cold(
                                raw,
                                a_row_norms,
                                is_eq,
                                &rhs,
                                &mut y_signed,
                                ev.w_norm,
                            )
                        } else {
                            None
                        };
                        if let Some((yb_cert, s_ray_cert)) = cert_ray {
                            if s_ray_cert.is_finite() {
                                g_ok = true;
                                yb_val = yb_cert;
                                s_ray_val = s_ray_cert;
                                if yb_cert < -1e-11 * s_ray_cert {
                                    let cut = want_cut
                                        .then(|| {
                                            build_farkas_cut_from_y(raw, dom, y_signed, theta_orig)
                                        })
                                        .flatten();
                                    return PrimalFeasAudit::Infeasible {
                                        farkas_cut_norm: cut,
                                    };
                                }
                            }
                        }
                    }
                }
                if feas_state == OrigFeasState::NonFinite {
                    return PrimalFeasAudit::Unknown;
                }
                if box_active && attempt + 1 == boxes.len() && big_box < MAX_Z_BOX {
                    let next_box = (big_box * 1e6).min(MAX_Z_BOX);
                    if next_box > big_box {
                        boxes.push(next_box);
                    }
                }
                if !box_active
                    && g_ok
                    && yb_val < -1e-14 * s_ray_val
                    && (eff_obj > 1e-8 || attempt + 1 == boxes.len())
                {
                    return PrimalFeasAudit::Infeasible {
                        farkas_cut_norm: None,
                    };
                }
            }
            LpStatus::Infeasible => {
                return PrimalFeasAudit::Infeasible {
                    farkas_cut_norm: None,
                }
            }
            _ => return PrimalFeasAudit::Unknown,
        }
        attempt += 1;
    }
    PrimalFeasAudit::Unknown
}

struct FarkasRayEval {
    ok: bool,
    cols_ok: bool,
    yb: f64,
    s_ray: f64,
    w_norm: f64,
}

/// Independent zero-trust 106-bit Farkas ray verifier in original space:
/// checks dual-cone non-negativity (`y_i >= 0` on all inequality rows), per-column relative
/// stationarity `|(A^T y)_c| <= 1e-10 * sum_i |A_{i,c}| |y_i|`, and global stationarity
/// `||A^T y||_2 <= 1e-10 * sum_i ||A_i||_2 |y_i|`.
fn eval_farkas_ray_orig_with_cols(
    raw: &MpqpRaw,
    a_row_norms: &[f64],
    is_eq: &[bool],
    rhs: &[f64],
    y_cand: &[f64],
    out_g: Option<&mut Vec<f64>>,
    mut out_col_abs: Option<&mut Vec<f64>>,
) -> Option<FarkasRayEval> {
    let (n, m) = (raw.n, raw.m);
    let (mut w_norm, mut s_ray, mut y_nz, mut b_nz, mut idx_nz) =
        (0.0, 0.0, Vec::new(), Vec::new(), Vec::new());
    for i in 0..m {
        let yi = y_cand[i];
        if !yi.is_finite() || (!is_eq[i] && yi < 0.0) {
            return None;
        }
        if yi.abs() > 0.0 {
            w_norm += yi.abs() * a_row_norms[i];
            s_ray += yi.abs() * (1.0 + rhs[i].abs() + a_row_norms[i]);
            y_nz.push(yi);
            b_nz.push(rhs[i]);
            idx_nz.push(i);
        }
    }
    if !(w_norm > 0.0 && w_norm.is_finite()) {
        return None;
    }
    let mut g_vec = vec![0.0f64; n];
    if let Some(ca) = out_col_abs.as_deref_mut() {
        ca.clear();
        ca.resize(n, 0.0);
    }
    let mut cols_ok = true;
    let mut col_a = Vec::with_capacity(idx_nz.len());
    for col in 0..n {
        col_a.clear();
        let mut col_abs = 0.0f64;
        for (t, &i) in idx_nz.iter().enumerate() {
            let a_ic = raw.a[i * n + col];
            col_a.push(a_ic);
            col_abs = fmadd(a_ic.abs(), y_nz[t].abs(), col_abs);
        }
        let g_c = eft_dot_value(&col_a, &y_nz);
        g_vec[col] = g_c;
        if let Some(ca) = out_col_abs.as_deref_mut() {
            ca[col] = col_abs;
        }
        if !g_c.is_finite() || !col_abs.is_finite() || g_c.abs() > 1e-10 * col_abs {
            cols_ok = false;
        }
    }
    let g_norm = l2_norm_safe(&g_vec);
    let yb = eft_dot_value(&y_nz, &b_nz);
    let ok = cols_ok && g_norm.is_finite() && yb.is_finite() && g_norm <= 1e-10 * w_norm;
    if let Some(gv) = out_g {
        *gv = g_vec;
    }
    Some(FarkasRayEval {
        ok,
        cols_ok,
        yb,
        s_ray,
        w_norm,
    })
}

/// Cancel per-column Farkas residuals `g_c` using actual singleton or strongly
/// diagonally-dominant constraints of `raw` (`sum_{j != col} |A[r, j]| <= 1e-12 * |A[r, col]|`),
/// strictly preserving dual-cone membership (`y_i >= 0` for inequality rows).
#[cold]
#[inline(never)]
fn try_cancel_farkas_cols_with_raw_bounds(
    raw: &MpqpRaw,
    a_row_norms: &[f64],
    is_eq: &[bool],
    rhs: &[f64],
    y_cand: &mut [f64],
    g_vec: &[f64],
    col_abs_vec: &[f64],
) -> bool {
    let (n, m) = (raw.n, raw.m);
    let mut repaired_any = false;
    for col in 0..n {
        let g_c = g_vec[col];
        let col_abs = col_abs_vec[col];
        if !g_c.is_finite() || !col_abs.is_finite() {
            return false;
        }
        if g_c.abs() <= 1e-10 * col_abs {
            continue;
        }
        let mut best: Option<(usize, f64, f64)> = None;
        for r in 0..m {
            if !(a_row_norms[r] > 1e-15 && a_row_norms[r].is_finite()) {
                continue;
            }
            let row = &raw.a[r * n..(r + 1) * n];
            let a_rc = row[col];
            if a_rc == 0.0 || !a_rc.is_finite() {
                continue;
            }
            let delta_y = -g_c / a_rc;
            if !delta_y.is_finite() {
                continue;
            }
            let new_y = y_cand[r] + delta_y;
            if !new_y.is_finite() || (!is_eq[r] && new_y < 0.0) {
                continue;
            }
            let mut off_abs = 0.0f64;
            for (j, &v) in row.iter().enumerate() {
                if j != col {
                    off_abs += v.abs();
                }
            }
            if !off_abs.is_finite() || off_abs > 1e-12 * a_rc.abs() {
                continue;
            }
            let rhs_shift = delta_y * rhs[r];
            if !rhs_shift.is_finite() {
                continue;
            }
            if best.is_none_or(|(_, _, b_shift)| rhs_shift < b_shift) {
                best = Some((r, new_y, rhs_shift));
            }
        }
        let Some((best_r, new_y, _)) = best else {
            return false;
        };
        y_cand[best_r] = new_y;
        repaired_any = true;
    }
    repaired_any
}

/// Cold-path Farkas ray repair when simplex dual dust or tiny sparse column residuals fail
/// per-column relative balance:
/// 1. Prune sub-tolerance dual dust (`<= 1e-14 * w_norm`, then `<= 1e-12 * w_norm`);
/// 2. Cancel remaining column residuals against actual singleton / strongly diagonally-dominant
///    constraints of `raw` (preserving `y_i >= 0` for all inequalities).
///
/// Every candidate MUST pass full from-scratch `eval_farkas_ray_orig_with_cols` and strict
/// negativity `yb < -1e-14 * s_ray` before being accepted.
#[cold]
#[inline(never)]
pub(crate) fn repair_farkas_ray_cold(
    raw: &MpqpRaw,
    a_row_norms: &[f64],
    is_eq: &[bool],
    rhs: &[f64],
    y_signed: &mut [f64],
    w_norm_raw: f64,
) -> Option<(f64, f64)> {
    let m = raw.m;
    let mut g_vec = Vec::new();
    let mut col_abs_vec = Vec::new();
    let mut y_work = vec![0.0f64; m];

    // Stage 1: progressive sub-tolerance dual dust pruning only.
    for &rel_dust in &[1e-14_f64, 1e-12_f64] {
        let dust_thresh = rel_dust * w_norm_raw;
        y_work.copy_from_slice(y_signed);
        let mut any_pruned = false;
        for i in 0..m {
            let yi = y_work[i];
            if yi != 0.0 && yi.abs() * a_row_norms[i] <= dust_thresh {
                y_work[i] = 0.0;
                any_pruned = true;
            }
        }
        if any_pruned {
            if let Some(ev) =
                eval_farkas_ray_orig_with_cols(raw, a_row_norms, is_eq, rhs, &y_work, None, None)
            {
                if ev.ok && ev.s_ray.is_finite() && ev.yb < -1e-14 * ev.s_ray {
                    y_signed.copy_from_slice(&y_work);
                    return Some((ev.yb, ev.s_ray));
                }
            }
        }
    }

    // Stage 2: exact column-residual cancellation using actual raw bound constraints
    // (tried on unpruned ray first, then dust-pruned rays for combined dust + tiny-column cases).
    for &rel_dust in &[0.0_f64, 1e-14_f64, 1e-12_f64] {
        y_work.copy_from_slice(y_signed);
        if rel_dust > 0.0 {
            let dust_thresh = rel_dust * w_norm_raw;
            let mut any_pruned = false;
            for i in 0..m {
                let yi = y_work[i];
                if yi != 0.0 && yi.abs() * a_row_norms[i] <= dust_thresh {
                    y_work[i] = 0.0;
                    any_pruned = true;
                }
            }
            if !any_pruned {
                continue;
            }
        }
        let Some(ev0) = eval_farkas_ray_orig_with_cols(
            raw,
            a_row_norms,
            is_eq,
            rhs,
            &y_work,
            Some(&mut g_vec),
            Some(&mut col_abs_vec),
        ) else {
            continue;
        };
        if ev0.cols_ok {
            continue;
        }
        if !try_cancel_farkas_cols_with_raw_bounds(
            raw,
            a_row_norms,
            is_eq,
            rhs,
            &mut y_work,
            &g_vec,
            &col_abs_vec,
        ) {
            continue;
        }
        if let Some(ev1) =
            eval_farkas_ray_orig_with_cols(raw, a_row_norms, is_eq, rhs, &y_work, None, None)
        {
            if ev1.ok && ev1.s_ray.is_finite() && ev1.yb < -1e-14 * ev1.s_ray {
                y_signed.copy_from_slice(&y_work);
                return Some((ev1.yb, ev1.s_ray));
            }
        }
    }
    None
}

fn build_farkas_cut_from_y(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    y_signed: Vec<f64>,
    theta_orig: &[f64],
) -> Option<(Vec<f64>, f64)> {
    let (m, p) = (raw.m, dom.p);
    let mut a_cut = vec![0.0f64; p];
    for &j in &dom.free_dims {
        let bth_col: Vec<f64> = (0..m).map(|i| raw.b_th[i * p + j]).collect();
        a_cut[j] = -eft_dot_value(&y_signed, &bth_col) * dom.s[j];
    }
    let (mut rhs_c_vec, mut b_abs) = (Vec::with_capacity(m), 0.0f64);
    for i in 0..m {
        let rc = raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], &dom.c);
        b_abs += (y_signed[i] * rc).abs();
        rhs_c_vec.push(rc);
    }
    let b_cut = eft_dot_value(&y_signed, &rhs_c_vec);
    let cut_norm = l2_norm_safe(&a_cut);
    if !cut_norm.is_finite() || !(cut_norm > 1e-14) {
        return None;
    }
    let b_padded = b_cut + 1e-12 * (1.0 + b_abs + cut_norm);
    let theta_norm = dom.orig_to_norm(theta_orig);
    (eft_dot_value(&a_cut, &theta_norm) > b_padded + 1e-11 * cut_norm).then_some((a_cut, b_padded))
}

#[inline]
fn eft_rhs_hi_lo(b_i: f64, b_th_row: &[f64], theta: &[f64]) -> (f64, f64) {
    let (dot_hi, dot_lo) = eft_dot(b_th_row, theta);
    let (s, e) = two_sum(b_i, dot_hi);
    if !s.is_finite() {
        return (s, 0.0);
    }
    let lo_sum = e + dot_lo;
    if !lo_sum.is_finite() {
        return (lo_sum, 0.0);
    }
    two_sum(s, lo_sum)
}

#[inline]
fn eft_sub_az_hi_lo_pair(
    rhs_hi: f64,
    rhs_lo: f64,
    a_row: &[f64],
    z_hi: &[f64],
    z_lo: Option<&[f64]>,
) -> (f64, f64) {
    let (az_hi, az_lo) = eft_dot(a_row, z_hi);
    let (s, e) = two_sum(rhs_hi, -az_hi);
    if !s.is_finite() {
        return (s, 0.0);
    }
    let corr_lo = match z_lo {
        Some(zl) => {
            let (cl_hi, cl_lo) = eft_dot(a_row, zl);
            cl_hi + cl_lo
        }
        None => 0.0,
    };
    let tail = e + rhs_lo - az_lo - corr_lo;
    if !tail.is_finite() {
        return (tail, 0.0);
    }
    two_sum(s, tail)
}

#[inline]
fn eft_sub_az_hi_lo(
    rhs_hi: f64,
    rhs_lo: f64,
    a_row: &[f64],
    z_hi: &[f64],
    z_lo: Option<&[f64]>,
) -> f64 {
    let (hi, lo) = eft_sub_az_hi_lo_pair(rhs_hi, rhs_lo, a_row, z_hi, z_lo);
    hi + lo
}

#[inline]
fn eft_weighted_sum_hi_lo(weights: &[f64], vals_hi: &[f64], vals_lo: &[f64]) -> f64 {
    let (mut acc_hi, mut acc_lo) = (0.0f64, 0.0f64);
    for i in 0..weights.len() {
        let w = weights[i];
        if w == 0.0 {
            continue;
        }
        let (p_hi, p_lo) = two_prod(w, vals_hi[i]);
        let (s, q) = two_sum(acc_hi, p_hi);
        acc_hi = s;
        acc_lo += q + p_lo + w * vals_lo[i];
    }
    acc_hi + acc_lo
}

/// Independent row-wise & geometric primal feasibility check on an `OnlineSolver` candidate `z`
/// when `raw.n_eq > 0` without a constructed [`EqReduction`]. Returns `true` if any constraint
/// exhibits non-finite, row-relative (`> 1e-11`), or unit-normal geometric (`> 1e-11`) violation.
#[cold]
#[inline(never)]
pub(crate) fn online_z_violates_row_feas(
    raw: &MpqpRaw,
    a_row_norms: &[f64],
    is_eq: &[bool],
    theta_orig: &[f64],
    z_online: &[f64],
) -> bool {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    if z_online.len() != n || !z_online.iter().all(|v| v.is_finite()) {
        return true;
    }
    for i in 0..m {
        let a_row = &raw.a[i * n..(i + 1) * n];
        let (rhs_hi, rhs_lo) = eft_rhs_hi_lo(raw.b[i], &raw.b_th[i * p..(i + 1) * p], theta_orig);
        let slack = eft_sub_az_hi_lo(rhs_hi, rhs_lo, a_row, z_online, None);
        if !rhs_hi.is_finite() || !slack.is_finite() {
            return true;
        }
        let viol = if is_eq[i] {
            slack.abs()
        } else {
            (-slack).max(0.0)
        };
        let mut a_abs_z = 0.0f64;
        for j in 0..n {
            a_abs_z = fmadd(a_row[j].abs(), z_online[j].abs(), a_abs_z);
        }
        let row_sc = 1.0 + rhs_hi.abs() + a_abs_z;
        if !row_sc.is_finite() || viol > 1e-11 * row_sc {
            return true;
        }
        let nrm = a_row_norms[i];
        if !nrm.is_finite() || (nrm > 0.0 && viol > 1e-11 * nrm) || (nrm == 0.0 && viol > 1e-11) {
            return true;
        }
    }
    false
}

/// Independent zero-trust equality nullspace reduction (`A_eq z = b_eq(theta) <=> z = z_0(theta) + Z y`)
/// built directly from `&MpqpRaw` and `&RawNormDomain` for large-`||z_0||` primal feasibility and
/// cancellation-free Farkas infeasibility certification.
pub(crate) struct EqReduction {
    n: usize,
    p: usize,
    r_eq: usize,
    n_red: usize,
    zero_eq_rows: Vec<usize>,
    nz_eq_rows: Vec<usize>,
    eq_norms: Vec<f64>,
    u_r: Vec<f64>,    // m_eq_nz x r_eq row-major
    inv_s: Vec<f64>,  // r_eq
    q1: Vec<f64>,     // n x r_eq row-major
    z_null: Vec<f64>, // n x n_red row-major
    ineq_rows: Vec<usize>,
    ineq_pos: Vec<Option<usize>>, // len m -> index in ineq_rows
    a_red: Vec<f64>,              // m_ineq x n_red row-major
    a_red_norms: Vec<f64>,        // m_ineq
    a_orig_norms: Vec<f64>,       // m_ineq
    affine_eq_valid: bool,
    z0_max_norm: f64,
    b_red_c_hi: Vec<f64>,    // m_ineq
    b_red_c_lo: Vec<f64>,    // m_ineq
    b_red_s_hi: Vec<f64>,    // m_ineq x p row-major
    b_red_s_lo: Vec<f64>,    // m_ineq x p row-major
    b_red_row_err: Vec<f64>, // m_ineq conservative 106-bit construction error bound
}

impl EqReduction {
    #[cold]
    #[inline(never)]
    pub(crate) fn try_build(raw: &MpqpRaw, dom: &RawNormDomain) -> Option<Self> {
        let (n, m, p) = (raw.n, raw.m, raw.p);
        if raw.n_eq == 0 || n == 0 || m == 0 {
            return None;
        }
        let mut is_eq = vec![false; m];
        let mut zero_eq_rows = Vec::new();
        let mut nz_eq_rows = Vec::new();
        let mut eq_norms = Vec::new();
        for &e in &raw.eq {
            let r = e as usize;
            if r >= m || is_eq[r] {
                continue;
            }
            is_eq[r] = true;
            let nrm = l2_norm_safe(&raw.a[r * n..(r + 1) * n]);
            if !nrm.is_finite() {
                return None;
            }
            if nrm == 0.0 {
                zero_eq_rows.push(r);
            } else {
                nz_eq_rows.push(r);
                eq_norms.push(nrm);
            }
        }
        let m_eq_nz = nz_eq_rows.len();
        if m_eq_nz == 0 {
            return None;
        }

        let mut m_mat = vec![0.0f64; m_eq_nz * n];
        for (k, &r) in nz_eq_rows.iter().enumerate() {
            let nrm = eq_norms[k];
            let a_row = &raw.a[r * n..(r + 1) * n];
            for j in 0..n {
                let v = a_row[j] / nrm;
                if !v.is_finite() {
                    return None;
                }
                m_mat[k * n + j] = v;
            }
        }

        let svd = jacobi_svd(&m_mat, m_eq_nz, n);
        let s0 = svd.s.first().copied().unwrap_or(0.0);
        if !s0.is_finite() || s0 <= 1e-14 {
            return None;
        }
        let rank_tol = 1e-11 * s0;
        let ambig_lo = 1e-13 * s0;
        let r_eq = svd.s.iter().filter(|&&sv| sv > rank_tol).count();
        if r_eq == 0 || r_eq > m_eq_nz || r_eq > n {
            return None;
        }
        if svd
            .s
            .iter()
            .any(|&sv| !sv.is_finite() || (sv > ambig_lo && sv <= rank_tol))
        {
            return None;
        }
        let cond_eq = s0 / svd.s[r_eq - 1];
        if !cond_eq.is_finite() || cond_eq > 1e10 {
            return None;
        }

        let n_red = n - r_eq;
        let mut u_r = vec![0.0f64; m_eq_nz * r_eq];
        let mut inv_s = vec![0.0f64; r_eq];
        let mut q1 = vec![0.0f64; n * r_eq];
        let mut z_null = vec![0.0f64; n * n_red];
        for c in 0..r_eq {
            inv_s[c] = 1.0 / svd.s[c];
            if !inv_s[c].is_finite() {
                return None;
            }
            for k in 0..m_eq_nz {
                u_r[k * r_eq + c] = svd.u[k * n + c];
            }
            for i in 0..n {
                q1[i * r_eq + c] = svd.v[i * n + c];
            }
        }
        for c in 0..n_red {
            for i in 0..n {
                z_null[i * n_red + c] = svd.v[i * n + (r_eq + c)];
            }
        }

        // Self-verify orthogonality of U_r, [Q_1, Z] and exact nullspace property M Z = 0.
        for c1 in 0..r_eq {
            for c2 in c1..r_eq {
                let mut dot_u = 0.0f64;
                for k in 0..m_eq_nz {
                    dot_u = fmadd(u_r[k * r_eq + c1], u_r[k * r_eq + c2], dot_u);
                }
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                if !dot_u.is_finite() || (dot_u - target).abs() > 1e-11 {
                    return None;
                }
            }
        }
        for c1 in 0..n {
            for c2 in c1..n {
                let mut dot_v = 0.0f64;
                for i in 0..n {
                    dot_v = fmadd(svd.v[i * n + c1], svd.v[i * n + c2], dot_v);
                }
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                if !dot_v.is_finite() || (dot_v - target).abs() > 1e-11 {
                    return None;
                }
            }
        }
        let mut mz_entries = Vec::with_capacity(m_eq_nz * n_red);
        let mut z_col_chk = vec![0.0f64; n];
        for c in 0..n_red {
            for i in 0..n {
                z_col_chk[i] = z_null[i * n_red + c];
            }
            for k in 0..m_eq_nz {
                let m_row = &m_mat[k * n..(k + 1) * n];
                let dot = eft_dot_value(m_row, &z_col_chk);
                if !dot.is_finite() || dot.abs() > 1e-11 {
                    return None;
                }
                mz_entries.push(dot);
            }
        }
        let mz_frob = l2_norm_safe(&mz_entries);
        let angle_leak_bound = inv_s[r_eq - 1] * mz_frob;
        if !mz_frob.is_finite() || !angle_leak_bound.is_finite() || angle_leak_bound > 1e-11 {
            return None;
        }

        let mut ineq_rows = Vec::with_capacity(m.saturating_sub(raw.n_eq));
        let mut ineq_pos = vec![None; m];
        let mut a_red = Vec::new();
        let mut a_red_norms = Vec::new();
        let mut a_orig_norms = Vec::new();
        let mut z_col = vec![0.0f64; n];
        for r in 0..m {
            if is_eq[r] {
                continue;
            }
            let idx = ineq_rows.len();
            ineq_rows.push(r);
            ineq_pos[r] = Some(idx);
            let a_row = &raw.a[r * n..(r + 1) * n];
            let orig_nrm = l2_norm_safe(a_row);
            if !orig_nrm.is_finite() {
                return None;
            }
            a_orig_norms.push(orig_nrm);
            let start = a_red.len();
            for c in 0..n_red {
                for i in 0..n {
                    z_col[i] = z_null[i * n_red + c];
                }
                let val = eft_dot_value(a_row, &z_col);
                if !val.is_finite() {
                    return None;
                }
                a_red.push(val);
            }
            let red_nrm = l2_norm_safe(&a_red[start..start + n_red]);
            if !red_nrm.is_finite() {
                return None;
            }
            a_red_norms.push(red_nrm);
        }

        let m_ineq = ineq_rows.len();
        let mut red = Self {
            n,
            p,
            r_eq,
            n_red,
            zero_eq_rows,
            nz_eq_rows,
            eq_norms,
            u_r,
            inv_s,
            q1,
            z_null,
            ineq_rows,
            ineq_pos,
            a_red,
            a_red_norms,
            a_orig_norms,
            affine_eq_valid: false,
            z0_max_norm: f64::INFINITY,
            b_red_c_hi: vec![0.0; m_ineq],
            b_red_c_lo: vec![0.0; m_ineq],
            b_red_s_hi: vec![0.0; m_ineq * p],
            b_red_s_lo: vec![0.0; m_ineq * p],
            b_red_row_err: vec![0.0; m_ineq],
        };

        // Precompute globally valid 106-bit affine expansion `z_0(theta_norm) = z0_c + sum_j z0_s[j] theta_norm[j]`
        // when equalities are globally consistent on `K_norm`.
        let mut rhs_c_hi = vec![0.0f64; m_eq_nz];
        let mut rhs_c_lo = vec![0.0f64; m_eq_nz];
        for (k, &r) in red.nz_eq_rows.iter().enumerate() {
            let (hi, lo) = eft_rhs_hi_lo(raw.b[r], &raw.b_th[r * p..(r + 1) * p], &dom.c);
            rhs_c_hi[k] = hi;
            rhs_c_lo[k] = lo;
        }
        if let Some((z0_c_hi, z0_c_lo, _e_c, max_res_c)) =
            red.solve_eq_particular_eft(raw, &rhs_c_hi, &rhs_c_lo)
        {
            let dz_c = red.dz0_bound_from_res(max_res_c);
            let mut total_dz_bound = dz_c;
            let mut z0_max_nrm = l2_norm_safe(&z0_c_hi);
            let mut aff_ok =
                total_dz_bound.is_finite() && total_dz_bound <= 1e-10 && z0_max_nrm.is_finite();
            if aff_ok {
                for (idx, &r) in red.ineq_rows.iter().enumerate() {
                    let a_row = &raw.a[r * n..(r + 1) * n];
                    let b_th_row = &raw.b_th[r * p..(r + 1) * p];
                    let (hi, lo) = eft_rhs_hi_lo(raw.b[r], b_th_row, &dom.c);
                    let (bt_hi, bt_lo) =
                        eft_sub_az_hi_lo_pair(hi, lo, a_row, &z0_c_hi, Some(&z0_c_lo));
                    if !bt_hi.is_finite() || !bt_lo.is_finite() {
                        aff_ok = false;
                        break;
                    }
                    let mut orig_c_mag = raw.b[r].abs();
                    for j in 0..p {
                        orig_c_mag = fmadd(b_th_row[j].abs(), dom.c[j].abs(), orig_c_mag);
                    }
                    for i in 0..n {
                        orig_c_mag = fmadd(a_row[i].abs(), z0_c_hi[i].abs(), orig_c_mag);
                    }
                    let row_err =
                        red.a_orig_norms[idx] * dz_c + 1e-28 * orig_c_mag + 2e-15 * bt_lo.abs();
                    if !row_err.is_finite() {
                        aff_ok = false;
                        break;
                    }
                    red.b_red_c_hi[idx] = bt_hi;
                    red.b_red_c_lo[idx] = bt_lo;
                    red.b_red_row_err[idx] = row_err;
                }
            }
            if aff_ok {
                let mut rhs_j_hi = vec![0.0f64; m_eq_nz];
                let mut rhs_j_lo = vec![0.0f64; m_eq_nz];
                for &j in &dom.free_dims {
                    for (k, &r) in red.nz_eq_rows.iter().enumerate() {
                        let (p_hi, p_lo) = two_prod(raw.b_th[r * p + j], dom.s[j]);
                        rhs_j_hi[k] = p_hi;
                        rhs_j_lo[k] = p_lo;
                    }
                    let Some((z0_j_hi, z0_j_lo, _e_j, max_res_j)) =
                        red.solve_eq_particular_eft(raw, &rhs_j_hi, &rhs_j_lo)
                    else {
                        aff_ok = false;
                        break;
                    };
                    let dz_j = red.dz0_bound_from_res(max_res_j);
                    let z0_j_nrm = l2_norm_safe(&z0_j_hi);
                    total_dz_bound += dz_j;
                    z0_max_nrm += z0_j_nrm;
                    if !total_dz_bound.is_finite()
                        || total_dz_bound > 1e-10
                        || !z0_max_nrm.is_finite()
                    {
                        aff_ok = false;
                        break;
                    }
                    for (idx, &r) in red.ineq_rows.iter().enumerate() {
                        let a_row = &raw.a[r * n..(r + 1) * n];
                        let (b_hi, b_lo) = two_prod(raw.b_th[r * p + j], dom.s[j]);
                        let (bt_j_hi, bt_j_lo) =
                            eft_sub_az_hi_lo_pair(b_hi, b_lo, a_row, &z0_j_hi, Some(&z0_j_lo));
                        if !bt_j_hi.is_finite() || !bt_j_lo.is_finite() {
                            aff_ok = false;
                            break;
                        }
                        let mut orig_s_mag = b_hi.abs();
                        for i in 0..n {
                            orig_s_mag = fmadd(a_row[i].abs(), z0_j_hi[i].abs(), orig_s_mag);
                        }
                        let err_j = red.a_orig_norms[idx] * dz_j
                            + 1e-28 * orig_s_mag
                            + 2e-15 * bt_j_lo.abs();
                        red.b_red_row_err[idx] += err_j;
                        if !red.b_red_row_err[idx].is_finite() {
                            aff_ok = false;
                            break;
                        }
                        red.b_red_s_hi[idx * p + j] = bt_j_hi;
                        red.b_red_s_lo[idx * p + j] = bt_j_lo;
                    }
                    if !aff_ok {
                        break;
                    }
                }
            }
            if aff_ok {
                red.affine_eq_valid = true;
                red.z0_max_norm = z0_max_nrm;
            }
        }

        Some(red)
    }

    #[inline]
    fn dz0_bound_from_res(&self, max_res_scaled: f64) -> f64 {
        self.inv_s[self.r_eq - 1] * (self.nz_eq_rows.len() as f64).sqrt() * max_res_scaled
    }

    fn apply_pinv_scaled(&self, d_scaled: &[f64], out_z: &mut [f64]) {
        let m_eq_nz = self.nz_eq_rows.len();
        let mut w = vec![0.0f64; self.r_eq];
        for c in 0..self.r_eq {
            let mut acc = 0.0f64;
            for k in 0..m_eq_nz {
                acc = fmadd(self.u_r[k * self.r_eq + c], d_scaled[k], acc);
            }
            w[c] = acc * self.inv_s[c];
        }
        for i in 0..self.n {
            let mut acc = 0.0f64;
            for c in 0..self.r_eq {
                acc = fmadd(self.q1[i * self.r_eq + c], w[c], acc);
            }
            out_z[i] = acc;
        }
    }

    /// Solve `A_eq z_0 = rhs` in `range(A_eq^T)` using 2-step 106-bit EFT iterative refinement.
    /// Returns `(z0_hi, z0_lo, e_final, max_res_scaled)`.
    fn solve_eq_particular_eft(
        &self,
        raw: &MpqpRaw,
        rhs_hi: &[f64],
        rhs_lo: &[f64],
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> {
        let m_eq_nz = self.nz_eq_rows.len();
        let mut d_scaled = vec![0.0f64; m_eq_nz];
        for k in 0..m_eq_nz {
            let v = rhs_hi[k] / self.eq_norms[k];
            if !v.is_finite() {
                return None;
            }
            d_scaled[k] = v;
        }
        let mut z0_hi = vec![0.0f64; self.n];
        self.apply_pinv_scaled(&d_scaled, &mut z0_hi);
        if !z0_hi.iter().all(|v| v.is_finite()) {
            return None;
        }

        let mut z0_lo = vec![0.0f64; self.n];
        let mut dz = vec![0.0f64; self.n];
        let mut e_res = vec![0.0f64; m_eq_nz];

        for step in 0..2 {
            for (k, &r) in self.nz_eq_rows.iter().enumerate() {
                let a_row = &raw.a[r * self.n..(r + 1) * self.n];
                let e_k = eft_sub_az_hi_lo(
                    rhs_hi[k],
                    rhs_lo[k],
                    a_row,
                    &z0_hi,
                    if step == 0 { None } else { Some(&z0_lo) },
                );
                let ds = e_k / self.eq_norms[k];
                if !e_k.is_finite() || !ds.is_finite() {
                    return None;
                }
                e_res[k] = e_k;
                d_scaled[k] = ds;
            }
            self.apply_pinv_scaled(&d_scaled, &mut dz);
            if !dz.iter().all(|v| v.is_finite()) {
                return None;
            }
            for i in 0..self.n {
                let (hi, lo) = two_sum(z0_hi[i], z0_lo[i] + dz[i]);
                if !hi.is_finite() || !lo.is_finite() {
                    return None;
                }
                z0_hi[i] = hi;
                z0_lo[i] = lo;
            }
        }

        let mut max_res_scaled = 0.0f64;
        for (k, &r) in self.nz_eq_rows.iter().enumerate() {
            let a_row = &raw.a[r * self.n..(r + 1) * self.n];
            let e_k = eft_sub_az_hi_lo(rhs_hi[k], rhs_lo[k], a_row, &z0_hi, Some(&z0_lo));
            let rs = e_k.abs() / self.eq_norms[k];
            if !e_k.is_finite() || !rs.is_finite() {
                return None;
            }
            e_res[k] = e_k;
            max_res_scaled = max_res_scaled.max(rs);
        }

        Some((z0_hi, z0_lo, e_res, max_res_scaled))
    }

    /// Independent 106-bit row-wise + reduced-geometry check on an `OnlineSolver` candidate `z`.
    /// Returns `true` whenever `z` exhibits any violation (`> 1e-11` row-relative or geometric
    /// against `||A_i Z||_2` / `||A_i||_2`), triggering reduced feasibility/Farkas arbitration.
    #[cold]
    #[inline(never)]
    pub(crate) fn online_z_needs_audit(
        &self,
        raw: &MpqpRaw,
        a_row_norms: &[f64],
        is_eq: &[bool],
        theta_orig: &[f64],
        z_online: &[f64],
    ) -> bool {
        let (n, m, p) = (self.n, raw.m, self.p);
        if z_online.len() != n || !z_online.iter().all(|v| v.is_finite()) {
            return true;
        }
        for i in 0..m {
            let a_row = &raw.a[i * n..(i + 1) * n];
            let (rhs_hi, rhs_lo) =
                eft_rhs_hi_lo(raw.b[i], &raw.b_th[i * p..(i + 1) * p], theta_orig);
            let slack = eft_sub_az_hi_lo(rhs_hi, rhs_lo, a_row, z_online, None);
            if !rhs_hi.is_finite() || !slack.is_finite() {
                return true;
            }
            let viol = if is_eq[i] {
                slack.abs()
            } else {
                (-slack).max(0.0)
            };
            let mut a_abs_z = 0.0f64;
            for j in 0..n {
                a_abs_z = fmadd(a_row[j].abs(), z_online[j].abs(), a_abs_z);
            }
            let row_sc = 1.0 + rhs_hi.abs() + a_abs_z;
            if !row_sc.is_finite() || viol > 1e-11 * row_sc {
                return true;
            }
            let orig_nrm = a_row_norms[i];
            if !orig_nrm.is_finite() {
                return true;
            }
            if orig_nrm > 0.0 && viol > 1e-11 * orig_nrm {
                return true;
            }
            if orig_nrm == 0.0 && viol > 1e-11 {
                return true;
            }
            if let Some(idx) = self.ineq_pos[i] {
                let red_nrm = self.a_red_norms[idx];
                if red_nrm > 1e-14 * orig_nrm && viol > 1e-11 * red_nrm {
                    return true;
                }
            }
        }
        false
    }

    fn apply_pinv_transpose(&self, g_vec: &[f64], out_y_eq: &mut [f64]) {
        let m_eq_nz = self.nz_eq_rows.len();
        let mut q1_g = vec![0.0f64; self.r_eq];
        for c in 0..self.r_eq {
            let mut acc = 0.0f64;
            for i in 0..self.n {
                acc = fmadd(self.q1[i * self.r_eq + c], g_vec[i], acc);
            }
            q1_g[c] = acc * self.inv_s[c];
        }
        for k in 0..m_eq_nz {
            let mut acc = 0.0f64;
            for c in 0..self.r_eq {
                acc = fmadd(self.u_r[k * self.r_eq + c], q1_g[c], acc);
            }
            out_y_eq[k] = -acc / self.eq_norms[k];
        }
    }

    /// Lift reduced Farkas multipliers `u_ineq >= 0` back to the full original space by solving
    /// `A_eq^T y_eq = -A_ineq^T u_ineq` with 2-step 106-bit EFT iterative refinement, then
    /// independently verify `||A^T y_lifted||_2 <= 1e-10 * min(w_red, w_orig)` directly against
    /// `raw.a` using 106-bit EFT inner products. Returns `Some((y_lifted, g_orig_norm))` only when
    /// the original-space zero-trust certificate strictly holds.
    fn lift_and_verify_farkas(&self, raw: &MpqpRaw, u_ineq: &[f64]) -> Option<(Vec<f64>, f64)> {
        let m_eq_nz = self.nz_eq_rows.len();
        let mut idx_nz = Vec::new();
        let mut u_nz = Vec::new();
        let mut w_red = 0.0f64;
        for (idx, &ui) in u_ineq.iter().enumerate() {
            if !ui.is_finite() || ui < 0.0 {
                return None;
            }
            if ui > 0.0 {
                idx_nz.push(idx);
                u_nz.push(ui);
                w_red = fmadd(ui, self.a_red_norms[idx], w_red);
            }
        }
        if idx_nz.is_empty() || !w_red.is_finite() {
            return None;
        }

        let mut g_hi = vec![0.0f64; self.n];
        let mut g_lo = vec![0.0f64; self.n];
        let mut col_buf = vec![0.0f64; idx_nz.len()];
        for col in 0..self.n {
            for (t, &idx) in idx_nz.iter().enumerate() {
                col_buf[t] = raw.a[self.ineq_rows[idx] * self.n + col];
            }
            let (hi, lo) = eft_dot(&col_buf, &u_nz);
            if !hi.is_finite() || !lo.is_finite() {
                return None;
            }
            g_hi[col] = hi;
            g_lo[col] = lo;
        }

        let mut y_eq_hi = vec![0.0f64; m_eq_nz];
        self.apply_pinv_transpose(&g_hi, &mut y_eq_hi);
        if !y_eq_hi.iter().all(|v| v.is_finite()) {
            return None;
        }

        let mut y_eq_lo = vec![0.0f64; m_eq_nz];
        let mut dy_eq = vec![0.0f64; m_eq_nz];
        let mut res_g = vec![0.0f64; self.n];
        let mut eq_col = vec![0.0f64; m_eq_nz];
        for step in 0..2 {
            for col in 0..self.n {
                for (k, &r) in self.nz_eq_rows.iter().enumerate() {
                    eq_col[k] = raw.a[r * self.n + col];
                }
                let (ae_hi, ae_lo) = eft_dot(&eq_col, &y_eq_hi);
                let (s, e) = two_sum(g_hi[col], ae_hi);
                let lo_corr = if step == 0 {
                    0.0
                } else {
                    let (cl_hi, cl_lo) = eft_dot(&eq_col, &y_eq_lo);
                    cl_hi + cl_lo
                };
                let r_val = s + (e + g_lo[col] + ae_lo + lo_corr);
                if !r_val.is_finite() {
                    return None;
                }
                res_g[col] = r_val;
            }
            self.apply_pinv_transpose(&res_g, &mut dy_eq);
            if !dy_eq.iter().all(|v| v.is_finite()) {
                return None;
            }
            for k in 0..m_eq_nz {
                let (hi, lo) = two_sum(y_eq_hi[k], y_eq_lo[k] + dy_eq[k]);
                if !hi.is_finite() || !lo.is_finite() {
                    return None;
                }
                y_eq_hi[k] = hi;
                y_eq_lo[k] = lo;
            }
        }

        let mut y_signed = vec![0.0f64; raw.m];
        let mut w_orig = 0.0f64;
        for (t, &idx) in idx_nz.iter().enumerate() {
            let r = self.ineq_rows[idx];
            let ui = u_nz[t];
            y_signed[r] = ui;
            w_orig = fmadd(ui, self.a_orig_norms[idx], w_orig);
        }
        for (k, &r) in self.nz_eq_rows.iter().enumerate() {
            let yk = y_eq_hi[k] + y_eq_lo[k];
            if !yk.is_finite() {
                return None;
            }
            y_signed[r] = yk;
            if yk != 0.0 {
                w_orig = fmadd(yk.abs(), self.eq_norms[k], w_orig);
            }
        }
        if !w_orig.is_finite() || !(w_orig > 0.0) {
            return None;
        }

        let mut g_orig = vec![0.0f64; self.n];
        let mut ineq_col = vec![0.0f64; idx_nz.len()];
        let mut cols_ok = true;
        for col in 0..self.n {
            let mut col_abs = 0.0f64;
            for (t, &idx) in idx_nz.iter().enumerate() {
                let a_ic = raw.a[self.ineq_rows[idx] * self.n + col];
                ineq_col[t] = a_ic;
                col_abs = fmadd(a_ic.abs(), u_nz[t].abs(), col_abs);
            }
            let (gi_hi, gi_lo) = eft_dot(&ineq_col, &u_nz);
            for (k, &r) in self.nz_eq_rows.iter().enumerate() {
                let a_rc = raw.a[r * self.n + col];
                eq_col[k] = a_rc;
                let yk_abs = (y_eq_hi[k] + y_eq_lo[k]).abs();
                col_abs = fmadd(a_rc.abs(), yk_abs, col_abs);
            }
            let (ae_hi, ae_lo) = eft_dot(&eq_col, &y_eq_hi);
            let (al_hi, al_lo) = eft_dot(&eq_col, &y_eq_lo);
            let (s, e) = two_sum(gi_hi, ae_hi);
            let g_c = s + (e + gi_lo + ae_lo + al_hi + al_lo);
            g_orig[col] = g_c;
            if !g_c.is_finite() || !col_abs.is_finite() || g_c.abs() > 1e-10 * col_abs {
                cols_ok = false;
            }
        }
        let g_orig_norm = l2_norm_safe(&g_orig);
        let w_ref = if self.n_red > 0 && w_red > 0.0 {
            w_red.min(w_orig)
        } else {
            w_orig
        };
        if !cols_ok || !g_orig_norm.is_finite() || !w_ref.is_finite() || !(w_ref > 0.0) {
            return None;
        }
        if g_orig_norm <= 1e-10 * w_ref {
            Some((y_signed, g_orig_norm))
        } else {
            None
        }
    }

    fn build_reduced_farkas_cut(
        &self,
        dom: &RawNormDomain,
        u_ineq: &[f64],
        g_orig_norm: f64,
        theta_orig: &[f64],
    ) -> Option<(Vec<f64>, f64)> {
        if !self.affine_eq_valid {
            return None;
        }
        let m_ineq = self.ineq_rows.len();
        let mut a_cut = vec![0.0f64; self.p];
        let mut col_hi = vec![0.0f64; m_ineq];
        let mut col_lo = vec![0.0f64; m_ineq];
        let mut s_abs = 0.0f64;
        for &j in &dom.free_dims {
            for idx in 0..m_ineq {
                let hi = self.b_red_s_hi[idx * self.p + j];
                col_hi[idx] = hi;
                col_lo[idx] = self.b_red_s_lo[idx * self.p + j];
                let ui = u_ineq[idx];
                if ui > 0.0 {
                    s_abs = fmadd(ui, hi.abs(), s_abs);
                }
            }
            a_cut[j] = -eft_weighted_sum_hi_lo(u_ineq, &col_hi, &col_lo);
        }
        let mut b_abs = 0.0f64;
        let mut row_err_sum = 0.0f64;
        for idx in 0..m_ineq {
            let ui = u_ineq[idx];
            if ui > 0.0 {
                b_abs = fmadd(ui, self.b_red_c_hi[idx].abs(), b_abs);
                row_err_sum = fmadd(ui, self.b_red_row_err[idx], row_err_sum);
            }
        }
        let b_cut = eft_weighted_sum_hi_lo(u_ineq, &self.b_red_c_hi, &self.b_red_c_lo);
        let cut_norm = l2_norm_safe(&a_cut);
        let lifted_pert = g_orig_norm * (1.0 + self.z0_max_norm);
        if !b_cut.is_finite()
            || !cut_norm.is_finite()
            || !(cut_norm > 1e-14)
            || !b_abs.is_finite()
            || !s_abs.is_finite()
            || !row_err_sum.is_finite()
            || !lifted_pert.is_finite()
        {
            return None;
        }
        let b_padded = b_cut
            + 1e-14 * (b_abs + s_abs)
            + 1e-12 * (1.0 + cut_norm)
            + 10.0 * (row_err_sum + lifted_pert);
        if !b_padded.is_finite() {
            return None;
        }
        let theta_norm = dom.orig_to_norm(theta_orig);
        (eft_dot_value(&a_cut, &theta_norm) > b_padded + 1e-11 * cut_norm)
            .then_some((a_cut, b_padded))
    }

    /// Solve primal feasibility and certify Farkas infeasibility in the equality-eliminated
    /// nullspace `z = z_0(theta) + Z y`. Returns `None` if numerical conditioning does not allow
    /// an unambiguous zero-trust verdict (caller falls back to original-space audit).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn audit_point(
        &self,
        raw: &MpqpRaw,
        dom: &RawNormDomain,
        a_row_norms: &[f64],
        is_eq: &[bool],
        theta_orig: &[f64],
        want_cut: bool,
        deadline: Option<Instant>,
    ) -> Option<PrimalFeasAudit> {
        let (n, m, p) = (self.n, raw.m, self.p);
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Some(PrimalFeasAudit::Unknown);
        }

        // 1) Zero-normal equality rows `0^T z = rhs_r`.
        for &r in &self.zero_eq_rows {
            let (rhs_hi, rhs_lo) =
                eft_rhs_hi_lo(raw.b[r], &raw.b_th[r * p..(r + 1) * p], theta_orig);
            let rhs_v = rhs_hi + rhs_lo;
            if !rhs_v.is_finite() {
                return None;
            }
            let row_s = 1.0 + rhs_v.abs();
            if rhs_v.abs() > 1e-10 * row_s {
                let cut = want_cut
                    .then(|| {
                        let mut y = vec![0.0; m];
                        y[r] = if rhs_v > 0.0 { -1.0 } else { 1.0 };
                        build_farkas_cut_from_y(raw, dom, y, theta_orig)
                    })
                    .flatten();
                return Some(PrimalFeasAudit::Infeasible {
                    farkas_cut_norm: cut,
                });
            }
        }

        // 2) Compute 106-bit particular solution `z_0(theta) = z0_hi + z0_lo` and verify consistency.
        let m_eq_nz = self.nz_eq_rows.len();
        let mut rhs_eq_hi = vec![0.0f64; m_eq_nz];
        let mut rhs_eq_lo = vec![0.0f64; m_eq_nz];
        let mut eq_rhs_sc = 1.0f64;
        for (k, &r) in self.nz_eq_rows.iter().enumerate() {
            let (hi, lo) = eft_rhs_hi_lo(raw.b[r], &raw.b_th[r * p..(r + 1) * p], theta_orig);
            if !hi.is_finite() || !lo.is_finite() {
                return None;
            }
            rhs_eq_hi[k] = hi;
            rhs_eq_lo[k] = lo;
            eq_rhs_sc = eq_rhs_sc.max(1.0 + hi.abs() / self.eq_norms[k]);
        }
        let (z0_hi, z0_lo, e_final, max_eq_res_scaled) =
            self.solve_eq_particular_eft(raw, &rhs_eq_hi, &rhs_eq_lo)?;

        // Check rank-deficient equality inconsistency via left-nullspace residual `e_final`.
        if max_eq_res_scaled > 1e-10 * eq_rhs_sc {
            let mut y_signed = vec![0.0f64; m];
            let mut w_norm = 0.0f64;
            let mut s_ray = 0.0f64;
            let mut y_nz = Vec::new();
            let mut b_nz = Vec::new();
            let mut idx_nz = Vec::new();
            for (k, &r) in self.nz_eq_rows.iter().enumerate() {
                let nrm = self.eq_norms[k];
                let yi = (-e_final[k] / nrm) / nrm;
                if yi.is_finite() && yi.abs() > 0.0 {
                    y_signed[r] = yi;
                    w_norm += yi.abs() * nrm;
                    s_ray += yi.abs() * (1.0 + rhs_eq_hi[k].abs() + nrm);
                    y_nz.push(yi);
                    b_nz.push(rhs_eq_hi[k] + rhs_eq_lo[k]);
                    idx_nz.push(r);
                }
            }
            if w_norm > 0.0 && w_norm.is_finite() {
                let mut g_vec = vec![0.0f64; n];
                for col in 0..n {
                    let col_a: Vec<f64> = idx_nz.iter().map(|&r| raw.a[r * n + col]).collect();
                    g_vec[col] = eft_dot_value(&col_a, &y_nz);
                }
                let g_norm = l2_norm_safe(&g_vec);
                if g_norm.is_finite()
                    && g_norm <= 1e-10 * w_norm
                    && eft_dot_value(&y_nz, &b_nz) < -1e-11 * s_ray
                {
                    let cut = want_cut
                        .then(|| build_farkas_cut_from_y(raw, dom, y_signed, theta_orig))
                        .flatten();
                    return Some(PrimalFeasAudit::Infeasible {
                        farkas_cut_norm: cut,
                    });
                }
            }
            return None;
        }

        let delta_z0_bound = self.dz0_bound_from_res(max_eq_res_scaled);
        if !delta_z0_bound.is_finite() || delta_z0_bound > 1e-10 {
            return None;
        }

        // 3) Compute cancellation-free 106-bit reduced inequality RHS `b_tilde_i(theta) = rhs_i(theta) - A_i z_0(theta)`.
        let m_ineq = self.ineq_rows.len();
        let mut b_tilde = vec![0.0f64; m_ineq];
        let mut b_tilde_lo = vec![0.0f64; m_ineq];
        let mut orig_rhs = vec![0.0f64; m];
        for i in 0..m {
            let (hi, lo) = eft_rhs_hi_lo(raw.b[i], &raw.b_th[i * p..(i + 1) * p], theta_orig);
            if !hi.is_finite() || !lo.is_finite() {
                return None;
            }
            orig_rhs[i] = hi + lo;
        }
        let z0_norm = l2_norm_safe(&z0_hi);
        if !z0_norm.is_finite() {
            return None;
        }
        let mut zero_y_feas = true;
        for (idx, &r) in self.ineq_rows.iter().enumerate() {
            let (hi, lo) = eft_rhs_hi_lo(raw.b[r], &raw.b_th[r * p..(r + 1) * p], theta_orig);
            let (bt_hi, bt_lo) =
                eft_sub_az_hi_lo_pair(hi, lo, &raw.a[r * n..(r + 1) * n], &z0_hi, Some(&z0_lo));
            let bt = bt_hi + bt_lo;
            if !bt_hi.is_finite() || !bt_lo.is_finite() || !bt.is_finite() {
                return None;
            }
            b_tilde[idx] = bt_hi;
            b_tilde_lo[idx] = bt_lo;
            let nrm_red = self.a_red_norms[idx];
            let nrm_orig = self.a_orig_norms[idx];
            let err_i = nrm_orig * delta_z0_bound + 1e-13 * (1.0 + bt.abs());
            if nrm_red <= 1e-14 * nrm_orig {
                if self.n_red == 0 {
                    let infeas_thresh = (1e-11 * nrm_orig.max(1.0)).max(10.0 * err_i);
                    if bt < -infeas_thresh {
                        let mut u = vec![0.0f64; m_ineq];
                        u[idx] = 1.0;
                        let (y_lifted, g_orig_norm) = self.lift_and_verify_farkas(raw, &u)?;
                        let lifted_pert = g_orig_norm * (1.0 + z0_norm);
                        if !lifted_pert.is_finite() || bt >= -(infeas_thresh + 10.0 * lifted_pert) {
                            return None;
                        }
                        let cut = want_cut
                            .then(|| {
                                self.build_reduced_farkas_cut(dom, &u, g_orig_norm, theta_orig)
                                    .or_else(|| {
                                        build_farkas_cut_from_y(raw, dom, y_lifted, theta_orig)
                                    })
                            })
                            .flatten();
                        return Some(PrimalFeasAudit::Infeasible {
                            farkas_cut_norm: cut,
                        });
                    }
                    if bt < -1e-12 * (1.0 + nrm_orig) {
                        zero_y_feas = false;
                    }
                } else if bt < -1e-12 * (1.0 + nrm_orig) {
                    // When `n_red > 0`, a small projected norm `||A_i Z|| <= 1e-14 ||A_i||` can
                    // still be nonzero and satisfiable via large `y`; fail closed to the original LP.
                    return None;
                }
            } else if bt < -1e-12 * (nrm_red + bt.abs()) {
                zero_y_feas = false;
            }
        }

        let check_orig_feas = |z_c: &[f64], tol_rel: f64| -> bool {
            if !z_c.iter().all(|v| v.is_finite()) {
                return false;
            }
            for i in 0..m {
                let a_row = &raw.a[i * n..(i + 1) * n];
                let (hi, lo) = eft_rhs_hi_lo(raw.b[i], &raw.b_th[i * p..(i + 1) * p], theta_orig);
                let slack = eft_sub_az_hi_lo(hi, lo, a_row, z_c, None);
                if !slack.is_finite() {
                    return false;
                }
                let mut row_dot_abs = 0.0f64;
                for j in 0..n {
                    row_dot_abs = fmadd(a_row[j].abs(), z_c[j].abs(), row_dot_abs);
                }
                let tol_bound = tol_rel * (1.0 + orig_rhs[i].abs() + row_dot_abs);
                let viol = if is_eq[i] {
                    slack.abs()
                } else {
                    (-slack).max(0.0)
                };
                if !viol.is_finite() || !tol_bound.is_finite() || viol > tol_bound {
                    return false;
                }
            }
            true
        };

        if zero_y_feas && check_orig_feas(&z0_hi, 1e-9) {
            return Some(PrimalFeasAudit::Feasible);
        }
        if self.n_red == 0 {
            let all_ok = b_tilde
                .iter()
                .enumerate()
                .all(|(idx, &bt)| bt >= -1e-9 * self.a_orig_norms[idx].max(1.0));
            return if all_ok && check_orig_feas(&z0_hi, 1e-9) {
                Some(PrimalFeasAudit::Feasible)
            } else {
                None
            };
        }

        // 4) Reduced Phase-I LP: `min s  s.t. (a_red_i / ||a_red_i||)^T y - s <= b_tilde_i / ||a_red_i||`.
        let d = self.n_red + 1;
        let mut c = vec![0.0f64; d];
        c[self.n_red] = 1.0;
        let mut lp_a = Vec::with_capacity((m_ineq + 2 * self.n_red + 1) * d);
        let mut lp_b = Vec::with_capacity(m_ineq + 2 * self.n_red + 1);
        let mut row_map: Vec<(usize, f64)> = Vec::with_capacity(m_ineq);
        let mut norm_rhs_scale = 1.0f64;

        for idx in 0..m_ineq {
            let nrm = self.a_red_norms[idx];
            if !(nrm > 1e-14 * self.a_orig_norms[idx]) {
                continue;
            }
            let inv_s = 1.0 / nrm;
            let rhs_scaled = if inv_s.is_finite() {
                b_tilde[idx] * inv_s
            } else {
                b_tilde[idx] / nrm
            };
            if !rhs_scaled.is_finite() {
                if b_tilde[idx] > 0.0 {
                    continue;
                }
                return None;
            }
            if b_tilde[idx] < 0.0 {
                norm_rhs_scale = norm_rhs_scale.max(rhs_scaled.abs());
            }
            let row = &self.a_red[idx * self.n_red..(idx + 1) * self.n_red];
            if inv_s.is_finite() {
                for &v in row {
                    lp_a.push(v * inv_s);
                }
            } else {
                for &v in row {
                    lp_a.push(v / nrm);
                }
            }
            lp_a.push(-1.0);
            lp_b.push(rhs_scaled);
            row_map.push((idx, nrm));
        }
        if row_map.is_empty() {
            return if check_orig_feas(&z0_hi, 1e-9) {
                Some(PrimalFeasAudit::Feasible)
            } else {
                None
            };
        }
        lp_a.extend(std::iter::repeat_n(0.0, self.n_red));
        lp_a.push(-1.0);
        lp_b.push(1.0);
        let n_real = lp_b.len();
        let n_constr = row_map.len();

        const MAX_Y_BOX: f64 = 1e100;
        let b0 = (1e5 * norm_rhs_scale).clamp(1e5, MAX_Y_BOX);
        let b1 = (1e9 * norm_rhs_scale).clamp(b0, MAX_Y_BOX);
        let mut boxes = vec![b0];
        if b1 > b0 * 1.5 {
            boxes.push(b1);
        }
        let mut lp = DualSimplexLp::empty();
        let mut attempt = 0usize;
        while attempt < boxes.len() {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Some(PrimalFeasAudit::Unknown);
            }
            let big_box = boxes[attempt];
            let y_scale = if big_box > 1e12 {
                pow2_scale_for_box(big_box)
            } else {
                1.0
            };
            let box_scaled = big_box / y_scale;
            let (mut a_try, mut b_try) = (lp_a.clone(), lp_b.clone());
            if y_scale > 1.0 {
                let inv_ys = 1.0 / y_scale;
                for r in 0..n_constr {
                    b_try[r] *= inv_ys;
                }
            }
            for j in 0..self.n_red {
                for &sgn in &[1.0f64, -1.0] {
                    for k in 0..d {
                        a_try.push(if k == j { sgn } else { 0.0 });
                    }
                    b_try.push(box_scaled);
                }
            }
            lp.reset_in_place(d, &c, &a_try, &b_try);
            lp.set_deadline(deadline);
            let cert = lp.solve();
            match cert.status {
                LpStatus::Optimal => {
                    let y_cand: Vec<f64> =
                        cert.x[0..self.n_red].iter().map(|&v| v * y_scale).collect();
                    let eff_obj = cert.objective * y_scale;
                    if eff_obj.is_finite()
                        && (eff_obj <= 1e-10 || cert.objective <= 1e-10)
                        && y_cand.iter().all(|v| v.is_finite())
                    {
                        let mut red_ok = true;
                        for &(idx, nrm) in &row_map {
                            let row = &self.a_red[idx * self.n_red..(idx + 1) * self.n_red];
                            let ay = eft_dot_value(row, &y_cand);
                            let mut a_red_abs_y = 0.0f64;
                            for j in 0..self.n_red {
                                a_red_abs_y = fmadd(row[j].abs(), y_cand[j].abs(), a_red_abs_y);
                            }
                            let tol = 1e-9 * (nrm + b_tilde[idx].abs() + a_red_abs_y);
                            if !ay.is_finite() || !tol.is_finite() || ay - b_tilde[idx] > tol {
                                red_ok = false;
                                break;
                            }
                        }
                        if red_ok {
                            let mut z_cand = vec![0.0f64; n];
                            for i in 0..n {
                                let (zy_hi, zy_lo) = eft_dot(
                                    &self.z_null[i * self.n_red..(i + 1) * self.n_red],
                                    &y_cand,
                                );
                                let (s, e) = two_sum(z0_hi[i], zy_hi);
                                z_cand[i] = s + (e + z0_lo[i] + zy_lo);
                            }
                            if check_orig_feas(&z_cand, 1e-9) {
                                return Some(PrimalFeasAudit::Feasible);
                            }
                        }
                    }

                    let box_active = cert.y[n_real..]
                        .iter()
                        .any(|&yi| yi > 1e-15 || yi * box_scaled > 1e-12);
                    if !box_active && eff_obj.is_finite() && eff_obj > 1e-11 {
                        let mut u_ineq = vec![0.0f64; m_ineq];
                        for (lp_r, &(idx, nrm)) in row_map.iter().enumerate() {
                            let yk = cert.y[lp_r].max(0.0);
                            if yk > 0.0 {
                                u_ineq[idx] += yk / nrm;
                            }
                        }
                        let mut w_red = 0.0f64;
                        let mut s_ray_red = 0.0f64;
                        let mut u_orig_nrm = 0.0f64;
                        let mut u_nz = Vec::new();
                        let mut b_nz_hi = Vec::new();
                        let mut b_nz_lo = Vec::new();
                        let mut idx_nz = Vec::new();
                        for idx in 0..m_ineq {
                            let ui = u_ineq[idx];
                            if ui > 0.0 {
                                w_red += ui * self.a_red_norms[idx];
                                s_ray_red += ui * (b_tilde[idx].abs() + self.a_red_norms[idx]);
                                u_orig_nrm += ui * self.a_orig_norms[idx];
                                u_nz.push(ui);
                                b_nz_hi.push(b_tilde[idx]);
                                b_nz_lo.push(b_tilde_lo[idx]);
                                idx_nz.push(idx);
                            }
                        }
                        if w_red > 0.0 && w_red.is_finite() {
                            let mut g_red = vec![0.0f64; self.n_red];
                            for col in 0..self.n_red {
                                let col_a: Vec<f64> = idx_nz
                                    .iter()
                                    .map(|&idx| self.a_red[idx * self.n_red + col])
                                    .collect();
                                g_red[col] = eft_dot_value(&col_a, &u_nz);
                            }
                            let g_norm = l2_norm_safe(&g_red);
                            let eq_pert = delta_z0_bound * u_orig_nrm;
                            let ub_val = eft_weighted_sum_hi_lo(&u_nz, &b_nz_hi, &b_nz_lo);
                            let red_floor = 1e-14 * s_ray_red + 1e-11 * (1.0 + w_red);
                            if g_norm.is_finite()
                                && eq_pert.is_finite()
                                && ub_val.is_finite()
                                && red_floor.is_finite()
                                && g_norm <= 1e-10 * w_red
                                && ub_val < -(red_floor + 10.0 * eq_pert)
                            {
                                let (y_lifted, g_orig_norm) =
                                    self.lift_and_verify_farkas(raw, &u_ineq)?;
                                let lifted_pert = g_orig_norm * (1.0 + z0_norm);
                                if !lifted_pert.is_finite()
                                    || ub_val >= -(red_floor + 10.0 * eq_pert + 10.0 * lifted_pert)
                                {
                                    return None;
                                }
                                let cut = want_cut
                                    .then(|| {
                                        self.build_reduced_farkas_cut(
                                            dom,
                                            &u_ineq,
                                            g_orig_norm,
                                            theta_orig,
                                        )
                                        .or_else(|| {
                                            build_farkas_cut_from_y(raw, dom, y_lifted, theta_orig)
                                        })
                                    })
                                    .flatten();
                                return Some(PrimalFeasAudit::Infeasible {
                                    farkas_cut_norm: cut,
                                });
                            }
                        }
                    }

                    if box_active && attempt + 1 == boxes.len() && big_box < MAX_Y_BOX {
                        let next_box = (big_box * 1e6).min(MAX_Y_BOX);
                        if next_box > big_box {
                            boxes.push(next_box);
                        }
                    } else if !box_active {
                        break;
                    }
                }
                _ => return None,
            }
            attempt += 1;
        }
        let _ = a_row_norms;
        None
    }
}

/// Dispatch primal feasibility & Farkas audit through equality nullspace reduction when available,
/// falling back seamlessly to original-space [`audit_primal_feasibility_and_farkas`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_primal_feasibility_with_eq_reduction(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    a_row_norms: &[f64],
    is_eq: &[bool],
    eq_reduction: Option<&EqReduction>,
    theta_orig: &[f64],
    want_cut: bool,
    deadline: Option<Instant>,
) -> PrimalFeasAudit {
    if let Some(eq_red) = eq_reduction {
        if let Some(res) =
            eq_red.audit_point(raw, dom, a_row_norms, is_eq, theta_orig, want_cut, deadline)
        {
            return res;
        }
    }
    audit_primal_feasibility_and_farkas(
        raw,
        dom,
        a_row_norms,
        is_eq,
        theta_orig,
        want_cut,
        deadline,
    )
}

/// Cached normalized H-rep + certified exact Chebyshev ball + FBBT AABB + pre-unitized normals.
#[derive(Clone, Debug)]
pub struct NormalizedRegion {
    pub p: usize,
    pub q: usize,
    pub a_norm: Vec<f64>,
    pub b_norm: Vec<f64>,
    pub norms: Vec<f64>,
    pub row_scales: Vec<f64>,
    pub valid_row: Vec<bool>,
    pub infeasible_const_row: bool,
    pub unit_a: Vec<f64>,
    pub unit_b: Vec<f64>,
    pub(crate) sorted_pos_proj: Vec<(f64, usize)>,
    pub aabb_lo: Vec<f64>,
    pub aabb_hi: Vec<f64>,
    pub cheb_lp: ChebLpResult,
}

impl NormalizedRegion {
    pub fn build(dom: &RawNormDomain, a_orig: &[f64], b_orig: &[f64]) -> Self {
        Self::build_with_deadline(dom, a_orig, b_orig, None)
    }

    pub fn build_with_deadline(
        dom: &RawNormDomain,
        a_orig: &[f64],
        b_orig: &[f64],
        deadline: Option<Instant>,
    ) -> Self {
        let mut sc = Stage23Scratch::new(0, 0, dom.p, dom.n_ath);
        Self::build_with_scratch(dom, a_orig, b_orig, deadline, &mut sc)
    }

    pub(crate) fn build_with_scratch(
        dom: &RawNormDomain,
        a_orig: &[f64],
        b_orig: &[f64],
        deadline: Option<Instant>,
        sc: &mut Stage23Scratch,
    ) -> Self {
        let (p, q) = (dom.p, b_orig.len());
        let (a_norm, b_norm, norms, row_scales) =
            dom.halfspaces_to_norm_with_scales(a_orig, b_orig);
        let mut valid_row = vec![false; q];
        let mut infeasible_const_row = dom.empty_domain;
        let (mut unit_a, mut unit_b) = (vec![0.0f64; q * p], vec![0.0f64; q]);
        let mut sorted_pos_proj = Vec::with_capacity(q);

        for i in 0..q {
            let osc = row_scales[i];
            let nrm = norms[i];
            if !nrm.is_finite() || !osc.is_finite() || !b_norm[i].is_finite() {
                infeasible_const_row = true;
                continue;
            }
            if !(nrm > 1e-14 * osc) {
                let infeasible_zero = if osc == 0.0 {
                    b_norm[i] < 0.0
                } else {
                    b_norm[i] < -1e-12 * osc
                };
                if infeasible_zero {
                    infeasible_const_row = true;
                }
            } else {
                valid_row[i] = true;
                let (inv, mut pr) = (1.0 / nrm, 0.0f64);
                if inv.is_finite() {
                    for j in 0..p {
                        let u = a_norm[i * p + j] * inv;
                        unit_a[i * p + j] = u;
                        pr = fmadd(u, proj_dir_coord(j), pr);
                    }
                    unit_b[i] = b_norm[i] * inv;
                } else {
                    for j in 0..p {
                        let u = a_norm[i * p + j] / nrm;
                        unit_a[i * p + j] = u;
                        pr = fmadd(u, proj_dir_coord(j), pr);
                    }
                    unit_b[i] = b_norm[i] / nrm;
                }
                sorted_pos_proj.push((pr, i));
            }
        }
        sorted_pos_proj.sort_by(|a, b| a.0.total_cmp(&b.0));

        let cheb_lp = if infeasible_const_row {
            ChebLpResult {
                status: ChebStatus::Infeasible,
                center: CenterVec::zeros(p),
                radius: f64::NEG_INFINITY,
                r_lower_64: f64::NEG_INFINITY,
                r_upper_64: -1.0,
                dual_y: Vec::new(),
                active_rows: Vec::new(),
                iterations: 0,
            }
        } else {
            sc.combined_a.clear();
            sc.combined_b.clear();
            for i in 0..q {
                if valid_row[i] {
                    sc.combined_a.extend_from_slice(&unit_a[i * p..(i + 1) * p]);
                    sc.combined_b.push(unit_b[i]);
                }
            }
            sc.combined_a.extend_from_slice(&dom.ath_norm);
            sc.combined_b.extend_from_slice(&dom.bth_norm);
            crate::gap_audit::solve_cheb_free_dims_rcut_ws(
                dom,
                &sc.combined_a,
                &sc.combined_b,
                sc.combined_b.len(),
                -1e-12,
                deadline,
                &mut sc.a_proj,
                &mut sc.b_proj,
                &mut sc.cheb_scratch,
            )
        };

        // Fast microsecond 4-pass FBBT AABB ONLY (LP AABB tightening is lazily triggered in `bvh_overlap.rs`!).
        let (mut lo, mut hi) = (vec![-1.0f64; p], vec![1.0f64; p]);
        for j in 0..p {
            if dom.s[j] <= 0.0 {
                lo[j] = 0.0;
                hi[j] = 0.0;
            }
        }
        for _pass in 0..4 {
            let mut max_tighten = 0.0f64;
            for i in 0..q {
                if valid_row[i] {
                    max_tighten = max_tighten.max(fbbt_row_tighten(
                        &unit_a[i * p..(i + 1) * p],
                        unit_b[i],
                        &dom.free_dims,
                        &mut lo,
                        &mut hi,
                    ));
                }
            }
            for i in 0..dom.n_ath {
                max_tighten = max_tighten.max(fbbt_row_tighten(
                    &dom.ath_norm[i * p..(i + 1) * p],
                    dom.bth_norm[i],
                    &dom.free_dims,
                    &mut lo,
                    &mut hi,
                ));
            }
            if max_tighten < 1e-6 {
                break;
            }
        }

        Self {
            p,
            q,
            a_norm,
            b_norm,
            norms,
            row_scales,
            valid_row,
            infeasible_const_row,
            unit_a,
            unit_b,
            sorted_pos_proj,
            aabb_lo: lo,
            aabb_hi: hi,
            cheb_lp,
        }
    }

    pub fn max_norm_violation(&self, theta_norm: &[f64]) -> f64 {
        if self.infeasible_const_row {
            return f64::INFINITY;
        }
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..self.q {
            if self.valid_row[i] {
                max_v = max_v.max(
                    eft_dot_value(&self.unit_a[i * self.p..(i + 1) * self.p], theta_norm)
                        - self.unit_b[i],
                );
            }
        }
        if max_v == f64::NEG_INFINITY {
            0.0
        } else {
            max_v
        }
    }

    /// Exact zero-trust containment predicate (`self.max_norm_violation(theta_norm) <= tol`):
    /// fast `fmadd` early-rejection on the first clearly violated row, followed by exact 106-bit
    /// `eft_dot_value` confirmation across all valid rows.
    #[inline]
    pub(crate) fn contains_point_within(&self, theta_norm: &[f64], tol: f64) -> bool {
        if self.infeasible_const_row {
            return false;
        }
        let p = self.p;
        for i in 0..self.q {
            if self.valid_row[i] {
                let row = &self.unit_a[i * p..(i + 1) * p];
                let dot = (0..p).fold(0.0f64, |acc, j| fmadd(row[j], theta_norm[j], acc));
                let ub = self.unit_b[i];
                if dot - ub > tol + 1e-11 * (1.0 + ub.abs() + dot.abs()) {
                    return false;
                }
            }
        }
        for i in 0..self.q {
            if self.valid_row[i]
                && eft_dot_value(&self.unit_a[i * p..(i + 1) * p], theta_norm) - self.unit_b[i]
                    > tol
            {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn fill_anchor_slacks(&self, anchor: &[f64], out_slacks: &mut Vec<f64>) {
        let p = self.p;
        out_slacks.resize(self.q, 0.0);
        for i in 0..self.q {
            out_slacks[i] = if self.valid_row[i] {
                self.unit_b[i] - eft_dot_value(&self.unit_a[i * p..(i + 1) * p], anchor)
            } else {
                0.0
            };
        }
    }

    #[inline]
    pub(crate) fn ray_max_in_hrep_with_slacks(&self, slacks: &[f64], dir: &[f64]) -> f64 {
        if self.infeasible_const_row {
            return 0.0;
        }
        let p = self.p;
        let mut tmax = f64::INFINITY;
        for i in 0..self.q {
            if self.valid_row[i] {
                let row = &self.unit_a[i * p..(i + 1) * p];
                let ad = (0..p).fold(0.0f64, |acc, j| fmadd(row[j], dir[j], acc));
                if ad > 1e-14 {
                    tmax = tmax.min(slacks[i] / ad);
                }
            }
        }
        tmax
    }

    #[inline]
    pub(crate) fn ray_max_in_hrep_axis_with_slacks(
        &self,
        slacks: &[f64],
        axis_j: usize,
        sgn: f64,
    ) -> f64 {
        if self.infeasible_const_row {
            return 0.0;
        }
        let p = self.p;
        let mut tmax = f64::INFINITY;
        for i in 0..self.q {
            if self.valid_row[i] {
                let ad = sgn * self.unit_a[i * p + axis_j];
                if ad > 1e-14 {
                    tmax = tmax.min(slacks[i] / ad);
                }
            }
        }
        tmax
    }

    pub(crate) fn other_facets_min_slack(&self, skip_idx: usize, theta_norm: &[f64]) -> f64 {
        if self.infeasible_const_row {
            return -1.0;
        }
        let mut min_s = f64::INFINITY;
        for i in 0..self.q {
            if i != skip_idx && self.valid_row[i] {
                min_s = min_s.min(
                    self.unit_b[i]
                        - eft_dot_value(&self.unit_a[i * self.p..(i + 1) * self.p], theta_norm),
                );
            }
        }
        min_s
    }

    pub fn strict_margin(&self, theta_norm: &[f64]) -> f64 {
        if self.infeasible_const_row {
            return -1.0;
        }
        let (mut min_m, mut has_valid) = (f64::INFINITY, false);
        for i in 0..self.q {
            if self.valid_row[i] {
                has_valid = true;
                let (dot, err) =
                    neumaier_dot_with_err(&self.a_norm[i * self.p..(i + 1) * self.p], theta_norm);
                min_m = min_m.min((self.b_norm[i] - dot - err) / self.norms[i]);
            }
        }
        if has_valid {
            min_m
        } else {
            0.0
        }
    }

    pub fn ray_max_in_hrep(&self, origin: &[f64], dir: &[f64]) -> f64 {
        if self.infeasible_const_row {
            return 0.0;
        }
        let mut tmax = f64::INFINITY;
        for i in 0..self.q {
            if self.valid_row[i] {
                let row = &self.unit_a[i * self.p..(i + 1) * self.p];
                let ad = eft_dot_value(row, dir);
                if ad > 1e-14 {
                    tmax = tmax.min((self.unit_b[i] - eft_dot_value(row, origin)) / ad);
                }
            }
        }
        tmax
    }

    pub fn most_violated_facet(&self, theta_norm: &[f64]) -> Option<(usize, f64)> {
        let (mut best_i, mut best_v) = (None, f64::NEG_INFINITY);
        for i in 0..self.q {
            if self.valid_row[i] {
                let v = eft_dot_value(&self.unit_a[i * self.p..(i + 1) * self.p], theta_norm)
                    - self.unit_b[i];
                if v > best_v {
                    best_v = v;
                    best_i = Some(i);
                }
            }
        }
        best_i.map(|idx| (idx, best_v))
    }
}

#[inline]
fn fbbt_row_tighten(
    row: &[f64],
    bv: f64,
    free_dims: &[usize],
    lo: &mut [f64],
    hi: &mut [f64],
) -> f64 {
    let min_act: f64 = free_dims
        .iter()
        .map(|&k| {
            if row[k] >= 0.0 {
                row[k] * lo[k]
            } else {
                row[k] * hi[k]
            }
        })
        .sum();
    let mut best_delta = 0.0f64;
    for &j in free_dims {
        let aj = row[j];
        if aj.abs() <= 1e-14 {
            continue;
        }
        let contrib = if aj >= 0.0 { aj * lo[j] } else { aj * hi[j] };
        let bound = (bv - (min_act - contrib)) / aj;
        if !bound.is_finite() {
            continue;
        }
        if aj > 0.0 {
            let new_hi = bound + 1e-8 * (1.0 + bound.abs());
            if new_hi < hi[j] && new_hi >= lo[j] - 1e-8 {
                let clamped = new_hi.max(lo[j]);
                best_delta = best_delta.max(hi[j] - clamped);
                hi[j] = clamped;
            }
        } else {
            let new_lo = bound - 1e-8 * (1.0 + bound.abs());
            if new_lo > lo[j] && new_lo <= hi[j] + 1e-8 {
                let clamped = new_lo.min(hi[j]);
                best_delta = best_delta.max(clamped - lo[j]);
                lo[j] = clamped;
            }
        }
    }
    best_delta
}

/// Verify per-region center containment, exact independent Chebyshev radius, and H-rep consistency.
#[allow(clippy::too_many_arguments)]
pub fn audit_region_hrep_and_interior(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    reg: &NormalizedRegion,
    kkt_audit: &RegionKktAudit,
    region_idx: usize,
    config: &VerifyConfig,
    report: &mut VerifyReport,
) {
    let pre = VerifyRawPrecomp::from_raw(raw, &dom.s);
    let mut sc = Stage23Scratch::new(raw.n, raw.m, dom.p, dom.n_ath);
    audit_region_hrep_and_interior_with_scratch(
        raw, &pre, sol, dom, reg, kkt_audit, region_idx, config, false, &mut sc, report,
    );
}

/// Zero-allocation Stage-2c H-rep & interior auditor reusing `sc.u_mat`/`sc.u_norms`/`sc.d_center`
/// (when `has_precomp_u == true`), precomputed anchor slacks, O(q) axis rays, and rigorous outer-AABB
/// primal/dual slack screening before exact missing-facet rays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_region_hrep_and_interior_with_scratch(
    raw: &MpqpRaw,
    pre: &VerifyRawPrecomp,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    reg: &NormalizedRegion,
    kkt_audit: &RegionKktAudit,
    region_idx: usize,
    config: &VerifyConfig,
    has_precomp_u: bool,
    sc: &mut Stage23Scratch,
    report: &mut VerifyReport,
) {
    let (cap, p, n, m) = (config.max_fail_reasons, dom.p, raw.n, raw.m);
    let theta_c_orig = sol.region_cheb_center(region_idx);

    let mut fixed_dim_bad = false;
    for j in 0..p {
        if dom.s[j] == 0.0 {
            let diff = (theta_c_orig[j] - raw.thmin[j]).abs();
            if diff > 1e-12 * (1.0 + raw.thmin[j].abs()) {
                fixed_dim_bad = true;
                report.interior_failures += 1;
                report.push_reason(format!(
                    "[interior] region {region_idx} center violates fixed parameter dim {j}: center={:.6e} vs thmin={:.6e} (diff={diff:.3e})",
                    theta_c_orig[j], raw.thmin[j]
                ), cap);
            }
        }
    }

    sc.theta_c_norm.resize(p, 0.0);
    dom.orig_to_norm_into(theta_c_orig, &mut sc.theta_c_norm);
    let k_viol = dom.k_norm_violation(&sc.theta_c_norm);
    if k_viol > 1e-9 {
        report.interior_failures += 1;
        report.push_reason(
            format!("[interior] region {region_idx} center outside K_norm (viol={k_viol:.3e})"),
            cap,
        );
    }
    let r_viol = reg.max_norm_violation(&sc.theta_c_norm);
    if r_viol > 1e-9 {
        report.interior_failures += 1;
        report.push_reason(
            format!("[interior] region {region_idx} center violates own H-rep (viol={r_viol:.3e})"),
            cap,
        );
    }

    let rep_rad = sol.cheb_radii_norm[region_idx];
    let is_lb_flag =
        RegionFlags(sol.region_flags[region_idx]).contains(RegionFlags::IS_RADIUS_LOWER_BOUND);
    if reg.cheb_lp.status != ChebStatus::Optimal {
        report.hrep_mismatches += 1;
        report.push_reason(
            format!(
                "[hrep] region {region_idx} independent Chebyshev LP status={:?}",
                reg.cheb_lp.status
            ),
            cap,
        );
        return;
    }

    let (r_lo, r_hi) = (reg.cheb_lp.r_lower_64, reg.cheb_lp.r_upper_64);
    let r_tol = config.hrep_radius_tol * (1.0 + r_lo.abs());
    let r_cut_margin = 1e-8_f64.min(0.1 * sol.min_norm_radius);
    if !dom.free_dims.is_empty() && r_hi < sol.min_norm_radius - r_cut_margin {
        report.hrep_mismatches += 1;
        report.push_reason(
            format!(
                "[hrep] region {region_idx} certified r_upper={r_hi:.3e} < min_norm_radius={:.3e}",
                sol.min_norm_radius
            ),
            cap,
        );
    } else if is_lb_flag {
        if rep_rad > r_hi + r_tol {
            report.hrep_mismatches += 1;
            report.push_reason(format!("[hrep] region {region_idx} lower-bound radius {rep_rad:.6e} exceeds certified r_upper {r_hi:.6e}"), cap);
        }
    } else if rep_rad < r_lo - r_tol || rep_rad > r_hi + r_tol {
        report.hrep_mismatches += 1;
        report.push_reason(format!("[hrep] region {region_idx} reported radius {rep_rad:.6e} outside certified [{r_lo:.6e}, {r_hi:.6e}]"), cap);
    }

    let anchor_is_c = !fixed_dim_bad && r_viol <= 1e-9 && k_viol <= 1e-9;
    let anchor: &[f64] = if anchor_is_c {
        sc.theta_c_norm.as_slice()
    } else {
        reg.cheb_lp.center.as_slice()
    };
    reg.fill_anchor_slacks(anchor, &mut sc.anchor_slacks);
    dom.fill_anchor_slacks(anchor, &mut sc.dom_anchor_slacks);

    let mut hrep_bad = false;
    for &j in &dom.free_dims {
        for &sgn in &[1.0f64, -1.0f64] {
            let t_hrep = reg.ray_max_in_hrep_axis_with_slacks(&sc.anchor_slacks, j, sgn);
            let t_k = dom.ray_max_in_k_axis_with_slacks(anchor, &sc.dom_anchor_slacks, j, sgn);
            if !t_hrep.is_finite() || t_hrep > t_k + 1e-5 {
                report.hrep_mismatches += 1;
                report.push_reason(format!("[hrep] region {region_idx} H-rep extends outside K_norm along axis {j} ({sgn:+}): t_hrep={t_hrep:.3e} > t_k={t_k:.3e}"), cap);
                hrep_bad = true;
                break;
            }
        }
        if hrep_bad {
            break;
        }
    }
    if !hrep_bad && dom.n_ath > 0 && !dom.free_dims.is_empty() {
        sc.dir.resize(p, 0.0);
        for i in 0..dom.n_ath {
            let row = &dom.ath_norm[i * p..(i + 1) * p];
            sc.dir.fill(0.0);
            for &j in &dom.free_dims {
                sc.dir[j] = row[j];
            }
            let nrm = l2_norm_safe(&sc.dir);
            if !nrm.is_finite() || nrm <= 1e-14 {
                continue;
            }
            for &j in &dom.free_dims {
                sc.dir[j] /= nrm;
            }
            let t_hrep = reg.ray_max_in_hrep_with_slacks(&sc.anchor_slacks, &sc.dir);
            let t_k = dom.ray_max_in_k_with_slacks(anchor, &sc.dom_anchor_slacks, &sc.dir);
            if !t_hrep.is_finite() || t_hrep > t_k + 1e-5 {
                report.hrep_mismatches += 1;
                report.push_reason(format!(
                    "[hrep] region {region_idx} H-rep extends outside K_norm along polyhedral domain facet {i}: t_hrep={t_hrep:.3e} > t_k={t_k:.3e}"
                ), cap);
                hrep_bad = true;
                break;
            }
        }
    }

    if !hrep_bad && kkt_audit.passed {
        if let Some((f_z, g_z)) = sol.region_law(region_idx) {
            let is_eq = &pre.is_eq;
            let (s_p, s_d) = (kkt_audit.point_kkt.s_p, kkt_audit.point_kkt.s_d);
            let aabb_ok = anchor_is_c
                && reg.aabb_lo.iter().all(|v| v.is_finite())
                && reg.aabb_hi.iter().all(|v| v.is_finite());
            sc.dir.resize(p, 0.0);
            sc.hit.resize(p, 0.0);
            sc.hit_orig.resize(p, 0.0);
            sc.z_hit.resize(n, 0.0);

            if !has_precomp_u {
                // Standalone call fallback: compute `u_mat` and `u_norms` once.
                sc.u_mat.resize(m * p, 0.0);
                sc.u_norms.resize(m, 0.0);
                let mut tmp_n = vec![0.0f64; n];
                for i in 0..m {
                    let (a_row, b_row) =
                        (&raw.a[i * n..(i + 1) * n], &raw.b_th[i * p..(i + 1) * p]);
                    for j in 0..p {
                        for k in 0..n {
                            tmp_n[k] = f_z[k * p + j];
                        }
                        sc.u_mat[i * p + j] = eft_affine_eval(-b_row[j], a_row, &tmp_n) * dom.s[j];
                    }
                    sc.u_norms[i] = l2_norm_safe(&sc.u_mat[i * p..(i + 1) * p]);
                }
            }

            for i in 0..m {
                let u_row = &sc.u_mat[i * p..(i + 1) * p];
                let nrm = sc.u_norms[i];
                if !nrm.is_finite() || !(nrm > 1e-13 * s_p) {
                    continue;
                }
                let viol_tol = (1e-5 * s_p).max(1e-10 * nrm);
                // Rigorous outer-AABB bound: every `hit in R ∩ K_norm` satisfies `hit in [aabb_lo, aabb_hi]`.
                if has_precomp_u && aabb_ok {
                    let d0 = sc.d_center[i];
                    let (mut ub_del, mut lb_del, mut abs_u) = (0.0f64, 0.0f64, 0.0f64);
                    for &j in &dom.free_dims {
                        let uij = u_row[j];
                        let dl = reg.aabb_lo[j] - sc.theta_c_norm[j];
                        let dh = reg.aabb_hi[j] - sc.theta_c_norm[j];
                        let (p1, p2) = (uij * dl, uij * dh);
                        ub_del += p1.max(p2);
                        lb_del += p1.min(p2);
                        abs_u += uij.abs() * dl.abs().max(dh.abs());
                    }
                    let eps_aabb = ((p + 8) as f64) * 1e-12 * (1.0 + d0.abs() + abs_u);
                    if !is_eq[i] {
                        if (d0 + ub_del + eps_aabb) <= 0.0 {
                            continue;
                        }
                    } else if (d0 + ub_del).abs().max((d0 + lb_del).abs()) + eps_aabb
                        <= 0.5 * viol_tol
                    {
                        continue;
                    }
                }
                let inv_nrm = 1.0 / nrm;
                if inv_nrm.is_finite() {
                    for j in 0..p {
                        sc.dir[j] = u_row[j] * inv_nrm;
                    }
                } else {
                    for j in 0..p {
                        sc.dir[j] = u_row[j] / nrm;
                    }
                }
                let t = reg
                    .ray_max_in_hrep_with_slacks(&sc.anchor_slacks, &sc.dir)
                    .min(dom.ray_max_in_k_with_slacks(anchor, &sc.dom_anchor_slacks, &sc.dir));
                if t.is_finite() && t > 0.0 {
                    for j in 0..p {
                        sc.hit[j] = anchor[j] + t * sc.dir[j];
                    }
                    dom.norm_to_orig_into(&sc.hit, &mut sc.hit_orig);
                    eval_law_eft(f_z, g_z, n, p, &sc.hit_orig, &mut sc.z_hit);
                    let (a_row, b_row) =
                        (&raw.a[i * n..(i + 1) * n], &raw.b_th[i * p..(i + 1) * p]);
                    let rhs = eft_affine_eval(raw.b[i], b_row, &sc.hit_orig);
                    let viol_raw = -eft_affine_sub(rhs, a_row, &sc.z_hit);
                    let viol = if is_eq[i] { viol_raw.abs() } else { viol_raw };
                    if viol > viol_tol {
                        report.hrep_mismatches += 1;
                        report.push_reason(format!("[hrep] region {region_idx} H-rep allows primal violation {viol:.3e} on constraint {i} (missing facet)"), cap);
                        return;
                    }
                }
            }

            for (ci, &r_idx) in kkt_audit.dual_rows.iter().enumerate() {
                if is_eq[r_idx] {
                    continue;
                }
                let f_row = &kkt_audit.dual_f_norm[ci * p..(ci + 1) * p];
                let nrm = l2_norm_safe(f_row);
                if !nrm.is_finite() || !(nrm > 1e-13 * s_d) {
                    continue;
                }
                let lam_c = kkt_audit.lambda_center[r_idx];
                if aabb_ok {
                    let (mut lb_del, mut abs_f) = (0.0f64, 0.0f64);
                    for &j in &dom.free_dims {
                        let fij = f_row[j];
                        let dl = reg.aabb_lo[j] - sc.theta_c_norm[j];
                        let dh = reg.aabb_hi[j] - sc.theta_c_norm[j];
                        lb_del += (fij * dl).min(fij * dh);
                        abs_f += fij.abs() * dl.abs().max(dh.abs());
                    }
                    let eps_aabb = ((p + 8) as f64) * 1e-12 * (1.0 + lam_c.abs() + abs_f);
                    if lam_c + lb_del - eps_aabb >= 0.0 {
                        continue;
                    }
                }
                for j in 0..p {
                    sc.dir[j] = -f_row[j] / nrm;
                }
                let t = reg
                    .ray_max_in_hrep_with_slacks(&sc.anchor_slacks, &sc.dir)
                    .min(dom.ray_max_in_k_with_slacks(anchor, &sc.dom_anchor_slacks, &sc.dir));
                if t.is_finite() && t > 0.0 {
                    for j in 0..p {
                        sc.hit[j] = (anchor[j] - sc.theta_c_norm[j]) + t * sc.dir[j];
                    }
                    let lam_hit = eft_affine_eval(lam_c, f_row, &sc.hit);
                    if lam_hit < -(1e-5 * s_d).max(1e-10 * nrm) {
                        report.hrep_mismatches += 1;
                        report.push_reason(format!("[hrep] region {region_idx} H-rep allows negative dual {lam_hit:.3e} on row {r_idx} (missing facet)"), cap);
                        return;
                    }
                }
            }
        }
    }
}

/// Normalized affine-law separation `||F1_norm - F2_norm||_inf + ||g1_norm - g2_norm||_inf`
/// together with the translation-invariant normalized center scale
/// `z_center_scale = max(1.0, ||g1_norm||_inf, ||g2_norm||_inf)`.
pub fn normalized_law_diff_with_scale(
    f1: &[f64],
    g1: &[f64],
    f2: &[f64],
    g2: &[f64],
    dom: &RawNormDomain,
    n: usize,
) -> (f64, f64) {
    let p = dom.p;
    let (mut max_f, mut max_g, mut z_center_scale) = (0.0f64, 0.0f64, 1.0f64);
    for i in 0..n {
        let (r1, r2) = (&f1[i * p..(i + 1) * p], &f2[i * p..(i + 1) * p]);
        for j in 0..p {
            let df = ((r1[j] - r2[j]) * dom.s[j]).abs();
            if !df.is_finite() {
                return (f64::INFINITY, f64::NAN);
            }
            max_f = max_f.max(df);
        }
        let g1_n = eft_affine_eval(g1[i], r1, &dom.c);
        let g2_n = eft_affine_eval(g2[i], r2, &dom.c);
        let dg = (g1_n - g2_n).abs();
        if !g1_n.is_finite() || !g2_n.is_finite() || !dg.is_finite() {
            return (f64::INFINITY, f64::NAN);
        }
        max_g = max_g.max(dg);
        z_center_scale = z_center_scale.max(g1_n.abs()).max(g2_n.abs());
    }
    let diff = max_f + max_g;
    if !diff.is_finite() || !z_center_scale.is_finite() {
        return (f64::INFINITY, f64::NAN);
    }
    (diff, z_center_scale)
}

/// Normalized affine-law separation `||F1_norm - F2_norm||_inf + ||g1_norm - g2_norm||_inf`.
pub fn normalized_law_diff(
    f1: &[f64],
    g1: &[f64],
    f2: &[f64],
    g2: &[f64],
    dom: &RawNormDomain,
    n: usize,
) -> f64 {
    normalized_law_diff_with_scale(f1, g1, f2, g2, dom, n).0
}

#[cfg(test)]
mod geometry_scaling_tests {
    use super::*;

    #[test]
    fn subnormal_norm_and_domain_overflow_rescaling_preserve_constraints() {
        let n_sub2 = l2_norm_safe(&[1e-310, 0.0]);
        assert!(n_sub2.is_finite() && (n_sub2 - 1e-310).abs() <= 1e-324);
        let n_sub1 = l2_norm_safe(&[1e-310]);
        assert!(n_sub1.is_finite() && (n_sub1 - 1e-310).abs() <= 1e-324);

        // Overflowing product `col_orig[0] * s[0] = 1e200 * 1e200 = Inf` must rescale cleanly
        // rather than triggering `Inf <= Inf` and silently deleting the constraint.
        let raw_ovf = MpqpRaw {
            n: 1,
            m: 1,
            p: 1,
            k_th: 1,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![1.0],
            b: vec![1.0],
            b_th: vec![0.0],
            thmin: vec![-1e200],
            thmax: vec![1e200],
            ath: vec![1e200],
            bth: vec![0.0],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_ovf = RawNormDomain::from_raw(&raw_ovf);
        assert!(!dom_ovf.empty_domain);
        assert_eq!(
            dom_ovf.n_ath, 1,
            "overflowing domain halfspace must not be dropped"
        );
        assert!(dom_ovf.ath_norm.iter().all(|v| v.is_finite()));
        assert!((dom_ovf.ath_norm[0] - 1.0).abs() <= 1e-14);
        assert!(dom_ovf.bth_norm[0].is_finite() && dom_ovf.bth_norm[0].abs() <= 1e-14);

        // Subnormal domain halfspace `[1e-310, 0.0] * theta <= 0` must remain finite with unit normal.
        let raw_sub = MpqpRaw {
            n: 1,
            m: 1,
            p: 2,
            k_th: 1,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0],
            b: vec![1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: vec![1e-310, 0.0],
            bth: vec![0.0],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_sub = RawNormDomain::from_raw(&raw_sub);
        assert!(!dom_sub.empty_domain);
        assert_eq!(dom_sub.n_ath, 1);
        assert!(dom_sub.ath_norm.iter().all(|v| v.is_finite()));
        assert!((dom_sub.ath_norm[0] - 1.0).abs() <= 1e-14);
        assert!(dom_sub.ath_norm[1] == 0.0);
    }

    #[test]
    fn phase1_audit_handles_large_z_scale_feasible_and_farkas_infeasible() {
        let raw_feas = MpqpRaw {
            n: 1,
            m: 1,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![-1.0],
            b: vec![-1e30],
            b_th: vec![-1.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_f = RawNormDomain::from_raw(&raw_feas);
        assert!(matches!(
            audit_primal_feasibility_and_farkas(
                &raw_feas,
                &dom_f,
                &[1.0],
                &[false],
                &[0.5],
                true,
                None
            ),
            PrimalFeasAudit::Feasible
        ));

        // Infeasible parameterized slab at 1e30 scale: `z >= 1e30 + 1e25 * theta` and `z <= 1e30` at theta = 0.5.
        let raw_inf = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![-1.0, 1.0],
            b: vec![-1e30, 1e30],
            b_th: vec![-1e25, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_i = RawNormDomain::from_raw(&raw_inf);
        match audit_primal_feasibility_and_farkas(
            &raw_inf,
            &dom_i,
            &[1.0, 1.0],
            &[false, false],
            &[0.5],
            true,
            None,
        ) {
            PrimalFeasAudit::Infeasible { farkas_cut_norm } => {
                let (a_cut, b_cut) =
                    farkas_cut_norm.expect("large-scale infeasible slab must yield Farkas cut");
                assert!(a_cut.iter().all(|v| v.is_finite()) && b_cut.is_finite());
                assert!(a_cut[0] * 0.5 > b_cut);
            }
            _ => panic!("expected certified Infeasible with Farkas cut"),
        }
    }

    #[test]
    fn phase1_audit_uses_rowwise_zero_check_and_rejects_nonfinite_rhs() {
        // Big-M row `z <= 1e20` paired with infeasible constraints `z <= -1e5` and `-z <= -1e5`
        // must evaluate zero-point feasibility per row and certify Infeasible.
        let raw_bigm_inf = MpqpRaw {
            n: 1,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![1.0, 1.0, -1.0],
            b: vec![1e20, -1e5, -1e5],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom = RawNormDomain::from_raw(&raw_bigm_inf);
        assert!(matches!(
            audit_primal_feasibility_and_farkas(
                &raw_bigm_inf,
                &dom,
                &[1.0, 1.0, 1.0],
                &[false, false, false],
                &[0.0],
                true,
                None
            ),
            PrimalFeasAudit::Infeasible { .. }
        ));

        // Non-finite RHS (`NaN` or `+Inf` or `-Inf`) must fail closed with Unknown.
        for bad_b in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let raw_bad = MpqpRaw {
                n: 1,
                m: 1,
                p: 1,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: vec![1.0],
                f: vec![0.0],
                f_th: vec![0.0],
                a: vec![1.0],
                b: vec![bad_b],
                b_th: vec![0.0],
                thmin: vec![-1.0],
                thmax: vec![1.0],
                ath: vec![],
                bth: vec![],
                eq: vec![],
                meta_json: String::new(),
            };
            let dom_bad = RawNormDomain::from_raw(&raw_bad);
            assert!(matches!(
                audit_primal_feasibility_and_farkas(
                    &raw_bad,
                    &dom_bad,
                    &[1.0],
                    &[false],
                    &[0.0],
                    false,
                    None
                ),
                PrimalFeasAudit::Unknown
            ));
        }

        // Oblique wedge with tiny artificial-box dual (`eps = 2e-12`) must escalate and certify Feasible.
        let eps = 2e-12;
        let raw_wedge = MpqpRaw {
            n: 2,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, -1.0, -1.0, 1.0 - eps],
            b: vec![0.0, -1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_w = RawNormDomain::from_raw(&raw_wedge);
        let norms_w = [
            l2_norm_safe(&raw_wedge.a[0..2]),
            l2_norm_safe(&raw_wedge.a[2..4]),
        ];
        assert!(matches!(
            audit_primal_feasibility_and_farkas(
                &raw_wedge,
                &dom_w,
                &norms_w,
                &[false, false],
                &[0.0],
                false,
                None
            ),
            PrimalFeasAudit::Feasible
        ));
    }

    #[test]
    fn domain_underflow_product_rescaling_preserves_constraint() {
        // Underflowing product `row_o[0] * s[0] = 1e-200 * 1e-150 = 0.0` must fall back to
        // exponent-domain scaling and preserve the domain halfspace (`n_ath == 1`).
        let raw_und = MpqpRaw {
            n: 1,
            m: 1,
            p: 1,
            k_th: 1,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![1.0],
            b: vec![1.0],
            b_th: vec![0.0],
            thmin: vec![-1e-150],
            thmax: vec![1e-150],
            ath: vec![1e-200],
            bth: vec![0.0],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_und = RawNormDomain::from_raw(&raw_und);
        assert!(!dom_und.empty_domain);
        assert_eq!(
            dom_und.n_ath, 1,
            "underflowing domain halfspace product must not be dropped"
        );
        assert!(dom_und.ath_norm.iter().all(|v| v.is_finite()));
        assert!((dom_und.ath_norm[0] - 1.0).abs() <= 1e-14);
        assert!(dom_und.bth_norm[0].is_finite() && dom_und.bth_norm[0].abs() <= 1e-14);
    }

    #[test]
    fn phase1_audit_rowwise_dot_bound_and_overflow_fail_closed() {
        // 1) Decoupled large-scale variable `-z_1 <= -1e20` must not inflate tolerance on
        //    contradictory rows `z_0 <= -1e5` and `-z_0 <= -1e5`: must certify Infeasible.
        let raw_decoupled_inf = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![0.0, -1.0, 1.0, 0.0, -1.0, 0.0],
            b: vec![-1e20, -1e5, -1e5],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_d = RawNormDomain::from_raw(&raw_decoupled_inf);
        assert!(matches!(
            audit_primal_feasibility_and_farkas(
                &raw_decoupled_inf,
                &dom_d,
                &[1.0, 1.0, 1.0],
                &[false, false, false],
                &[0.0],
                true,
                None
            ),
            PrimalFeasAudit::Infeasible { .. }
        ));

        // 2) Overflowing dot product `Row 0: [1e250, -1e250] z <= -1e250`, `Row 1: [-1, 1] z <= 0`,
        //    `Row 2: [-1, 0] z <= -1e60` yields `Inf - Inf = NaN` at `z ~ [1e60, 1e60]` and must
        //    never be accepted as Feasible.
        let raw_overflow_inf = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1e250, -1e250, -1.0, 1.0, -1.0, 0.0],
            b: vec![-1e250, 0.0, -1e60],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let dom_o = RawNormDomain::from_raw(&raw_overflow_inf);
        let norms_o = [
            l2_norm_safe(&raw_overflow_inf.a[0..2]),
            l2_norm_safe(&raw_overflow_inf.a[2..4]),
            l2_norm_safe(&raw_overflow_inf.a[4..6]),
        ];
        let res_o = audit_primal_feasibility_and_farkas(
            &raw_overflow_inf,
            &dom_o,
            &norms_o,
            &[false, false, false],
            &[0.0],
            true,
            None,
        );
        assert!(
            !matches!(res_o, PrimalFeasAudit::Feasible),
            "overflowing infeasible system must never return Feasible"
        );

        // 3) Overflowing feasible system without a Farkas certificate must fail closed with Unknown.
        let mut raw_overflow_feas = raw_overflow_inf;
        raw_overflow_feas.b[0] = 1e250;
        let dom_of = RawNormDomain::from_raw(&raw_overflow_feas);
        let res_of = audit_primal_feasibility_and_farkas(
            &raw_overflow_feas,
            &dom_of,
            &norms_o,
            &[false, false, false],
            &[0.0],
            false,
            None,
        );
        assert!(
            matches!(res_of, PrimalFeasAudit::Unknown),
            "overflowing feasible system without finite row evaluation must fail closed as Unknown"
        );
    }
}
