//! 106-bit EFT affine centering, weak-duality-certified FBBT + LP-AABB tightening,
//! and canonical facet deduplication shared across CPU, C99 codegen, and CUDA backends.

use std::collections::HashMap;

use empqp_core::cpu::fmadd;
use empqp_core::eft::eft_affine_sub;
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::lp_stack::{
    StackDualSimplex32, StackDualSimplex64, StackLpOutcome, STACK_LP32_MAX_M, STACK_LP_MAX_D,
};
use empqp_core::types::{ExplicitSolution, MpqpRaw};

use crate::evaluator::{build_domain_polytope, resolve_parallel_batch_plan, run_scoped_batch};

// ---------------------------------------------------------------------------
// 1. Scale-Invariant 106-Bit EFT Affine Centering & Halfspace Normalization
// ---------------------------------------------------------------------------

/// Exact power-of-two coordinate scale `(s_pow2, 1.0 / s_pow2)` with `s_pow2 >= s_pos`
/// representable with `0 ULP` mantissa rounding in `f64` or `f32` (consumed by `empqp-codegen-c`).
pub fn exact_pow2_scale(s_pos: f64, is_f32: bool) -> Result<(f64, f64), String> {
    if !(s_pos.is_finite() && s_pos > 0.0) {
        return Err(format!("invalid theta_scale={s_pos}"));
    }
    let mut exp = s_pos.log2().ceil() as i32;
    let (min_exp, max_exp) = if is_f32 { (-100, 100) } else { (-900, 900) };
    if exp <= max_exp && 2.0_f64.powi(exp) < s_pos {
        exp += 1;
    }
    if exp < min_exp || exp > max_exp {
        return Err(format!("theta_scale={s_pos} out of exponent range"));
    }
    let s_pow2 = 2.0_f64.powi(exp);
    let inv_s_pow2 = 2.0_f64.powi(-exp);
    Ok((s_pow2, inv_s_pow2))
}

/// Normalize one original-coordinate halfspace `row^T theta <= b_val` into centered `[-1, 1]^p`
/// coordinates `a_hat^T q_hat <= b_hat` using overflow/underflow-proof double-scaled Euclidean
/// normalization and 106-bit EFT offset shift.
///
/// Returns `(inv_row_norm_box, b_hat)` while writing unit-norm `a_hat` into `out_a_hat[..p]`.
/// When `||row .* scale_eff||_2 <= 1e-30` or inputs are non-finite, zeros `out_a_hat` and
/// returns `(0.0, b_shifted)` (or `(0.0, -inf)` on non-finite row/scale/b).
#[inline]
pub fn normalize_halfspace_row_eft(
    row: &[f64],
    b_val: f64,
    theta_center: &[f64],
    scale_eff: &[f64],
    out_a_hat: &mut [f64],
) -> (f64, f64) {
    let p = row.len();
    debug_assert_eq!(theta_center.len(), p);
    debug_assert_eq!(scale_eff.len(), p);
    debug_assert_eq!(out_a_hat.len(), p);

    if !b_val.is_finite() {
        out_a_hat.fill(0.0);
        return (0.0, f64::NEG_INFINITY);
    }
    let mut max_a = 0.0f64;
    let mut max_s = 0.0f64;
    for j in 0..p {
        let aj = row[j].abs();
        let sj = scale_eff[j].abs();
        if !aj.is_finite() || !sj.is_finite() {
            out_a_hat.fill(0.0);
            return (0.0, f64::NEG_INFINITY);
        }
        if aj > max_a {
            max_a = aj;
        }
        if sj > max_s {
            max_s = sj;
        }
    }
    let b_shift = eft_affine_sub(b_val, row, theta_center);
    if !b_shift.is_finite() || max_a == 0.0 || max_s == 0.0 {
        out_a_hat.fill(0.0);
        return (0.0, b_shift);
    }

    let mut max_t = 0.0f64;
    for j in 0..p {
        let tj = (row[j] / max_a) * (scale_eff[j] / max_s);
        out_a_hat[j] = tj;
        let at = tj.abs();
        if at > max_t {
            max_t = at;
        }
    }
    if !(max_t > 0.0 && max_t.is_finite()) {
        out_a_hat.fill(0.0);
        return (0.0, b_shift);
    }
    let mut sum_sq = 0.0f64;
    for j in 0..p {
        let q = out_a_hat[j] / max_t;
        sum_sq = fmadd(q, q, sum_sq);
    }
    let nrm_t = max_t * sum_sq.sqrt();
    if !(nrm_t > 0.0 && nrm_t.is_finite()) {
        out_a_hat.fill(0.0);
        return (0.0, b_shift);
    }
    // Reject degenerate tiny norms `||row .* scale_eff||_2 <= 1e-30` without intermediate overflow.
    if max_a <= 1e100 && max_s <= 1e100 && (max_a * max_s) * nrm_t <= 1e-30 {
        out_a_hat.fill(0.0);
        return (0.0, b_shift);
    }
    let b_hat = ((b_shift / max_a) / max_s) / nrm_t;
    if !b_hat.is_finite() {
        out_a_hat.fill(0.0);
        return (0.0, b_shift);
    }
    for j in 0..p {
        out_a_hat[j] /= nrm_t;
    }
    let inv = ((1.0 / max_a) / max_s) / nrm_t;
    (if inv.is_finite() { inv } else { 0.0 }, b_hat)
}

/// Unified 106-bit EFT centered geometry shared across CPU, C99 codegen, and CUDA backends.
#[derive(Clone, Debug)]
pub struct CenteredHalfspaces {
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub n_regions: usize,
    /// Affine centering parameters `q_hat[j] = (theta[j] - theta_center[j]) * inv_scale[j]`.
    pub theta_center: Vec<f64>,
    pub theta_scale: Vec<f64>,
    pub scale_eff: Vec<f64>,
    pub inv_scale: Vec<f64>,
    /// Physical parameter domain bounds `[dom_lo, dom_hi]` (`[p]`).
    pub dom_lo: Vec<f64>,
    pub dom_hi: Vec<f64>,
    /// Normalized parameter domain bounds `[dom_norm_lo, dom_norm_hi]` (`[p]`).
    pub dom_norm_lo: Vec<f64>,
    pub dom_norm_hi: Vec<f64>,
    /// Optional polyhedral parameter domain cuts `A_th^T theta <= b_th` (`[k_th * p]`, `[k_th]`, `[k_th]`).
    pub ath_rows: Vec<f64>,
    pub bth_vals: Vec<f64>,
    pub ath_inv_norm_box: Vec<f64>,
    /// CSR halfspace offsets `[n_regions + 1]`.
    pub hs_offsets: Vec<u64>,
    /// Unit-norm centered normals `[n_halfspaces * p]` in `q_hat` coordinates.
    pub a_hat: Vec<f64>,
    /// 106-bit EFT shifted normalized RHS `[n_halfspaces]`.
    pub b_hat: Vec<f64>,
    /// Inverse `[-1, 1]^p` Euclidean row norm `1 / ||a_i .* scale_eff||_2` (`[n_halfspaces]`).
    pub inv_row_norm_box: Vec<f64>,
    /// Centered Chebyshev centers `[n_regions * p]` in `q_hat` space.
    pub norm_cheb_centers: Vec<f64>,
    /// Normalized Chebyshev radii `[n_regions]`.
    pub norm_cheb_radii: Vec<f64>,
}

impl CenteredHalfspaces {
    /// Build 106-bit EFT centered geometry from `sol` and optional `raw` domain polytope.
    pub fn build(
        sol: &ExplicitSolution,
        raw: Option<&MpqpRaw>,
        threads: usize,
    ) -> Result<Self, String> {
        Self::build_with_frame(sol, raw, None, None, threads)
    }

    /// Build 106-bit EFT centered geometry with optional explicit affine frame overrides
    /// (`center_override`, `coord_scale_override`) consumed by `empqp-codegen-c` and `empqp-cuda`.
    pub fn build_with_frame(
        sol: &ExplicitSolution,
        raw: Option<&MpqpRaw>,
        center_override: Option<&[f64]>,
        coord_scale_override: Option<&[f64]>,
        threads: usize,
    ) -> Result<Self, String> {
        let (n, m, p, nr) = (sol.n, sol.m, sol.p, sol.n_regions);
        let nh = sol.b_reg.len();
        if n == 0 || p == 0 {
            return Err(format!("invalid dimensions n={n}, p={p}"));
        }
        if sol.region_halfspace_offsets.len() != nr + 1 {
            return Err(format!(
                "region_halfspace_offsets len {} != n_regions + 1 ({})",
                sol.region_halfspace_offsets.len(),
                nr + 1
            ));
        }
        if sol.region_halfspace_offsets[0] != 0 {
            return Err(format!(
                "region_halfspace_offsets[0] = {} != 0",
                sol.region_halfspace_offsets[0]
            ));
        }
        for r in 0..nr {
            let h0 = sol.region_halfspace_offsets[r];
            let h1 = sol.region_halfspace_offsets[r + 1];
            if h1 < h0 || (h1 as usize) > nh || h1 > (usize::MAX as u64) {
                return Err(format!(
                    "malformed region_halfspace_offsets at region {r}: [{h0}, {h1}) (n_halfspaces={nh})"
                ));
            }
        }
        if sol.region_halfspace_offsets[nr] as usize != nh {
            return Err(format!(
                "region_halfspace_offsets[{nr}] = {} != n_halfspaces ({nh})",
                sol.region_halfspace_offsets[nr]
            ));
        }
        if sol.a_reg.len() != nh.saturating_mul(p) {
            return Err(format!(
                "a_reg len {} != n_halfspaces * p ({})",
                sol.a_reg.len(),
                nh.saturating_mul(p)
            ));
        }
        if sol.cheb_centers.len() != nr.saturating_mul(p) || sol.cheb_radii_norm.len() != nr {
            return Err("cheb_centers / cheb_radii_norm length mismatch".to_string());
        }
        if let Some(co) = center_override {
            if co.len() != p {
                return Err(format!("center_override len {} != p ({p})", co.len()));
            }
        }
        if let Some(so) = coord_scale_override {
            if so.len() != p {
                return Err(format!("coord_scale_override len {} != p ({p})", so.len()));
            }
        }

        let mut theta_center = Vec::with_capacity(p);
        let mut theta_scale = Vec::with_capacity(p);
        let mut scale_eff = Vec::with_capacity(p);
        let mut inv_scale = Vec::with_capacity(p);

        for j in 0..p {
            let c_raw = raw.map_or(0.0, |r| 0.5 * (r.thmin[j] + r.thmax[j]));
            let s_raw = raw.map_or(1.0, |r| 0.5 * (r.thmax[j] - r.thmin[j]));
            let c = center_override
                .and_then(|v| v.get(j).copied())
                .filter(|v| v.is_finite())
                .or_else(|| sol.theta_center.get(j).copied().filter(|v| v.is_finite()))
                .unwrap_or(c_raw);
            let s = coord_scale_override
                .and_then(|v| v.get(j).copied())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .or_else(|| {
                    sol.theta_scale
                        .get(j)
                        .copied()
                        .filter(|v| v.is_finite() && *v >= 0.0)
                })
                .unwrap_or(s_raw.max(0.0));
            let s_eff = if s > 0.0 { s } else { 1.0 };
            theta_center.push(c);
            theta_scale.push(s);
            scale_eff.push(s_eff);
            inv_scale.push(if s > 0.0 { 1.0 / s } else { 0.0 });
        }

        let (dom_lo, dom_hi, ath_rows, bth_vals, ath_inv_norm_box) = if let Some(r) = raw {
            let (rows, bth, inv_n) = build_domain_polytope(r, &scale_eff);
            (r.thmin.clone(), r.thmax.clone(), rows, bth, inv_n)
        } else {
            let mut lo = Vec::with_capacity(p);
            let mut hi = Vec::with_capacity(p);
            for j in 0..p {
                let c = theta_center[j];
                // Preserve exact single-point `[c, c]` bounds for genuine fixed parameters
                // (`theta_scale[j] == 0.0`, where all region halfspaces and centers are constant
                // along coordinate `j`), while falling back to `scale_eff[j] = 1.0` when a
                // hand-constructed table omits `theta_scale[j]` (`0.0`) despite active geometry
                // along coordinate `j`.
                let s = if theta_scale[j] > 0.0 {
                    theta_scale[j]
                } else {
                    let has_dim_geom = (0..nh).any(|h| sol.a_reg[h * p + j] != 0.0)
                        || (0..nr).any(|r| sol.cheb_centers[r * p + j] != c);
                    if has_dim_geom {
                        scale_eff[j]
                    } else {
                        0.0
                    }
                };
                let eps_pad = 4.0 * f64::EPSILON * (c.abs() + s);
                lo.push((c - s) - eps_pad);
                hi.push((c + s) + eps_pad);
            }
            (lo, hi, Vec::new(), Vec::new(), Vec::new())
        };

        let mut dom_norm_lo = Vec::with_capacity(p);
        let mut dom_norm_hi = Vec::with_capacity(p);
        for j in 0..p {
            if inv_scale[j] > 0.0 {
                let l = (dom_lo[j] - theta_center[j]) * inv_scale[j];
                let h = (dom_hi[j] - theta_center[j]) * inv_scale[j];
                let pad = 16.0 * f64::EPSILON * (1.0 + l.abs().max(h.abs()));
                dom_norm_lo.push(l - pad);
                dom_norm_hi.push(h + pad);
            } else {
                dom_norm_lo.push(-1.0);
                dom_norm_hi.push(1.0);
            }
        }

        let mut a_hat = vec![0.0f64; nh * p];
        let mut b_hat = vec![0.0f64; nh];
        let mut inv_row_norm_box = vec![0.0f64; nh];

        let (n_threads, chunk_h) = resolve_parallel_batch_plan(nh, threads);
        if n_threads <= 1 || nh < 4096 {
            for h in 0..nh {
                let row = &sol.a_reg[h * p..(h + 1) * p];
                let (inv, bh) = normalize_halfspace_row_eft(
                    row,
                    sol.b_reg[h],
                    &theta_center,
                    &scale_eff,
                    &mut a_hat[h * p..(h + 1) * p],
                );
                inv_row_norm_box[h] = inv;
                b_hat[h] = bh;
            }
        } else {
            let mut chunks = Vec::with_capacity(n_threads);
            let mut rem_a = a_hat.as_mut_slice();
            let mut rem_b = b_hat.as_mut_slice();
            let mut rem_inv = inv_row_norm_box.as_mut_slice();
            let mut h_off = 0usize;
            while !rem_b.is_empty() {
                let take = chunk_h.min(rem_b.len());
                let (ah, at) = rem_a.split_at_mut(take * p);
                let (bh, bt) = rem_b.split_at_mut(take);
                let (ih, it) = rem_inv.split_at_mut(take);
                chunks.push((h_off, ah, bh, ih));
                h_off += take;
                rem_a = at;
                rem_b = bt;
                rem_inv = it;
            }
            let a_reg = &sol.a_reg;
            let b_reg = &sol.b_reg;
            let tc = &theta_center;
            let se = &scale_eff;
            run_scoped_batch(chunks, |(base, dst_a, dst_b, dst_inv)| {
                for local in 0..dst_b.len() {
                    let h = base + local;
                    let row = &a_reg[h * p..(h + 1) * p];
                    let (inv, bh) = normalize_halfspace_row_eft(
                        row,
                        b_reg[h],
                        tc,
                        se,
                        &mut dst_a[local * p..(local + 1) * p],
                    );
                    dst_inv[local] = inv;
                    dst_b[local] = bh;
                }
            });
        }

        let mut norm_cheb_centers = vec![0.0f64; nr * p];
        for r in 0..nr {
            let c_orig = sol.region_cheb_center(r);
            for j in 0..p {
                norm_cheb_centers[r * p + j] = (c_orig[j] - theta_center[j]) * inv_scale[j];
            }
        }

        Ok(Self {
            n,
            m,
            p,
            n_regions: nr,
            theta_center,
            theta_scale,
            scale_eff,
            inv_scale,
            dom_lo,
            dom_hi,
            dom_norm_lo,
            dom_norm_hi,
            ath_rows,
            bth_vals,
            ath_inv_norm_box,
            hs_offsets: sol.region_halfspace_offsets.clone(),
            a_hat,
            b_hat,
            inv_row_norm_box,
            norm_cheb_centers,
            norm_cheb_radii: sol.cheb_radii_norm.clone(),
        })
    }

    /// Transform physical `theta` into centered normalized `q_hat` coordinates.
    #[inline]
    pub fn to_q_hat(&self, theta: &[f64], out_q_hat: &mut [f64]) {
        for j in 0..self.p {
            out_q_hat[j] = (theta[j] - self.theta_center[j]) * self.inv_scale[j];
        }
    }

    /// Borrow normalized `(a_hat, b_hat)` halfspaces for region `r`.
    #[inline]
    pub fn region_norm_halfspaces(&self, r: usize) -> (&[f64], &[f64]) {
        let s = self.hs_offsets[r] as usize;
        let e = self.hs_offsets[r + 1] as usize;
        (&self.a_hat[s * self.p..e * self.p], &self.b_hat[s..e])
    }
}

// ---------------------------------------------------------------------------
// 2. Weak-Duality-Certified FBBT + LP-AABB Tightening (Shared by All Backends)
// ---------------------------------------------------------------------------

/// Compute a 100% weak-duality-certified upper bound on `dir^T x` for any `x in [box_lo, box_hi]`
/// satisfying `lp_a * x <= lp_b`, given basis rows `basis[..d]` and multipliers `y_basis[..d] >= 0`.
#[allow(clippy::too_many_arguments)]
pub fn certified_dual_upper_bound(
    d: usize,
    dir: &[f64],
    basis: &[usize],
    y_basis: &[f64],
    lp_a: &[f64],
    lp_b: &[f64],
    box_lo: &[f64],
    box_hi: &[f64],
) -> Option<f64> {
    let mut rhs_sum = 0.0f64;
    let mut rhs_abs = 0.0f64;
    for s in 0..d {
        let ys = y_basis[s];
        if !(ys.is_finite() && ys >= 0.0) {
            return None;
        }
        let bs = lp_b[basis[s]];
        rhs_sum = fmadd(ys, bs, rhs_sum);
        rhs_abs = fmadd(ys, bs.abs(), rhs_abs);
    }
    let eps_scale = ((d + 4) as f64) * 4.0 * f64::EPSILON;
    let mut bound = rhs_sum + eps_scale * rhs_abs;

    for k in 0..d {
        let mut a_comb = 0.0f64;
        let mut a_abs = dir[k].abs();
        for s in 0..d {
            let ys = y_basis[s];
            let aik = lp_a[basis[s] * d + k];
            a_comb = fmadd(ys, aik, a_comb);
            a_abs = fmadd(ys, aik.abs(), a_abs);
        }
        let neg_res = dir[k] - a_comb;
        let max_term = (neg_res * box_lo[k]).max(neg_res * box_hi[k]);
        let max_abs_x = box_lo[k].abs().max(box_hi[k].abs());
        bound += max_term + eps_scale * a_abs * max_abs_x;
    }

    if bound.is_finite() {
        Some(bound)
    } else {
        None
    }
}

/// Sound 2-pass feasibility-based bound tightening (FBBT) in normalized `q_hat` space.
///
/// Accepts optional per-halfspace `rhs_pads` (overrides scalar `tol_rhs`) and target unit
/// roundoff `target_u` (`0.0` for `f64`, `f32::EPSILON * 0.5` for `f32` C99/CUDA targets).
#[allow(clippy::too_many_arguments)]
pub fn fbbt_tighten_norm(
    lo: &mut [f64],
    hi: &mut [f64],
    init_lo: &[f64],
    init_hi: &[f64],
    a_hat: &[f64],
    b_hat: &[f64],
    tol_rhs: f64,
    rhs_pads: Option<&[f64]>,
    target_u: f64,
) {
    let p = lo.len();
    lo.copy_from_slice(init_lo);
    hi.copy_from_slice(init_hi);
    let nh = b_hat.len();
    let round_factor = 1e-11_f64.max(8.0 * target_u);
    let rel_factor = 1e-9_f64.max(4.0 * target_u);
    for _pass in 0..2 {
        for h in 0..nh {
            let row = &a_hat[h * p..(h + 1) * p];
            let b_val = b_hat[h];
            if !b_val.is_finite() {
                continue;
            }
            let rpad = rhs_pads.map_or(tol_rhs, |pads| pads[h]);
            let b_eff = b_val + rpad;
            let mut min_act = 0.0f64;
            let mut abs_act = b_val.abs() + rpad.abs();
            for k in 0..p {
                let ak = row[k];
                min_act += if ak >= 0.0 { ak * lo[k] } else { ak * hi[k] };
                abs_act = fmadd(ak.abs(), lo[k].abs().max(hi[k].abs()), abs_act);
            }
            for j in 0..p {
                let aj = row[j];
                if aj.abs() <= 1e-14 {
                    continue;
                }
                let contrib_j = if aj >= 0.0 { aj * lo[j] } else { aj * hi[j] };
                let rem_min = min_act - contrib_j;
                let bound = (b_eff - rem_min) / aj;
                if !bound.is_finite() {
                    continue;
                }
                let round_pad = round_factor * (abs_act + min_act.abs()) / aj.abs();
                let pad = (rel_factor * 1.0f64.max(bound.abs())).max(round_pad);
                if aj > 0.0 {
                    let new_hi = bound + pad;
                    if new_hi < hi[j] && new_hi >= lo[j] - pad {
                        hi[j] = new_hi.max(lo[j]);
                    }
                } else {
                    let new_lo = bound - pad;
                    if new_lo > lo[j] && new_lo <= hi[j] + pad {
                        lo[j] = new_lo.min(hi[j]);
                    }
                }
            }
        }
    }
}

/// Reusable scratch workspace for weak-duality-certified directional LP support bounds.
pub struct SupportLpScratch {
    pub sim64: StackDualSimplex64,
    pub sim32: StackDualSimplex32,
    pub lp_fallback: DualSimplexLp,
    pub lp_a: Vec<f64>,
    pub lp_b: Vec<f64>,
    pub y_buf: [f64; STACK_LP_MAX_D],
    pub c_buf: Vec<f64>,
}

impl SupportLpScratch {
    pub fn new(p: usize) -> Self {
        Self {
            sim64: StackDualSimplex64::new(),
            sim32: StackDualSimplex32::new(),
            lp_fallback: DualSimplexLp::empty(),
            lp_a: Vec::with_capacity(64 * p.max(1)),
            lp_b: Vec::with_capacity(64),
            y_buf: [0.0; STACK_LP_MAX_D],
            c_buf: vec![0.0; p],
        }
    }
}

/// Weak-duality-certified upper bound on `max dir^T u` subject to `a_hat u <= b_hat + pad`
/// and `box_lo <= u <= box_hi`, with optional per-halfspace `rhs_pads` and primal maximizer `out_x`.
///
/// Uses `StackDualSimplex32` fast path certified in `f64` weak duality (falling back cleanly to
/// `StackDualSimplex64` and `DualSimplexLp` when `p > STACK_LP_MAX_D`).
#[allow(clippy::too_many_arguments)]
pub fn lp_certified_max_support(
    sc: &mut SupportLpScratch,
    p: usize,
    a_hat: &[f64],
    b_hat: &[f64],
    box_lo: &[f64],
    box_hi: &[f64],
    dir: &[f64],
    tol_lp: f64,
    rhs_pads: Option<&[f64]>,
    preloaded_f32: bool,
    mut out_x: Option<&mut [f64]>,
) -> f64 {
    let mut aabb_ub = 0.0f64;
    for j in 0..p {
        let dj = dir[j];
        let (lo_j, hi_j) = if box_lo[j] <= box_hi[j] {
            (box_lo[j], box_hi[j])
        } else {
            (box_hi[j], box_lo[j])
        };
        aabb_ub = fmadd(dj, if dj >= 0.0 { hi_j } else { lo_j }, aabb_ub);
    }
    let k = b_hat.len();
    if k == 0 || p == 0 {
        return aabb_ub;
    }

    let safe_clamp = |v: f64, lo: f64, hi: f64| -> f64 {
        if lo <= hi {
            v.clamp(lo, hi)
        } else {
            0.5 * (lo + hi)
        }
    };

    if p <= STACK_LP_MAX_D {
        let m_lp = k + 2 * p;
        if !preloaded_f32 {
            sc.lp_a.clear();
            sc.lp_b.clear();
            sc.lp_a.reserve(m_lp * p);
            sc.lp_b.reserve(m_lp);
            sc.lp_a.extend_from_slice(a_hat);
            for (i, &bv) in b_hat.iter().enumerate() {
                sc.lp_b.push(bv + rhs_pads.map_or(tol_lp, |pads| pads[i]));
            }
            for j in 0..p {
                let (lo_j, hi_j) = if box_lo[j] <= box_hi[j] {
                    (box_lo[j], box_hi[j])
                } else {
                    (box_hi[j], box_lo[j])
                };
                let off1 = sc.lp_a.len();
                sc.lp_a.resize(off1 + p, 0.0);
                sc.lp_a[off1 + j] = 1.0;
                sc.lp_b.push(hi_j);

                let off2 = sc.lp_a.len();
                sc.lp_a.resize(off2 + p, 0.0);
                sc.lp_a[off2 + j] = -1.0;
                sc.lp_b.push(-lo_j);
            }
            if m_lp <= STACK_LP32_MAX_M {
                sc.sim32.load_dir_problem(&sc.lp_a, &sc.lp_b, m_lp, p);
            }
        }

        // Fast path: f32 StackDualSimplex32 + exact f64 weak-duality certification.
        if m_lp <= STACK_LP32_MAX_M {
            if let Some(primal_f32) = sc.sim32.solve_dir_box_f32(k, dir, 48, &mut sc.y_buf) {
                if let Some(ub) = certified_dual_upper_bound(
                    p,
                    dir,
                    &sc.sim32.basis[..p],
                    &sc.y_buf[..p],
                    &sc.lp_a,
                    &sc.lp_b,
                    box_lo,
                    box_hi,
                ) {
                    if ub <= primal_f32 + 1e-3 * (1.0 + primal_f32.abs()) {
                        if let Some(ref mut x_dst) = out_x {
                            for j in 0..p {
                                x_dst[j] = safe_clamp(sc.sim32.x[j] as f64, box_lo[j], box_hi[j]);
                            }
                        }
                        return ub.min(aabb_ub);
                    }
                }
            }
        }

        // Exact f64 StackDualSimplex64 fallback.
        sc.sim64.init_dir_box(p, k, dir, &sc.lp_b);
        let st = sc.sim64.run_phase2(&sc.lp_a, &sc.lp_b, m_lp, 64, |_| false);
        if matches!(st, StackLpOutcome::Optimal | StackLpOutcome::MaxIters)
            && sc
                .sim64
                .extract_basis_dual_for_dir(dir, 1e-10, &mut sc.y_buf[..p])
        {
            if let Some(ub) = certified_dual_upper_bound(
                p,
                dir,
                sc.sim64.basis(),
                &sc.y_buf[..p],
                &sc.lp_a,
                &sc.lp_b,
                box_lo,
                box_hi,
            ) {
                if let Some(ref mut x_dst) = out_x {
                    let x = sc.sim64.x();
                    for j in 0..p {
                        x_dst[j] = safe_clamp(x[j], box_lo[j], box_hi[j]);
                    }
                }
                return ub.min(aabb_ub);
            }
        }
        return aabb_ub;
    }

    // Fallback for p > STACK_LP_MAX_D via DualSimplexLp (minimizes -dir^T u).
    sc.c_buf.resize(p, 0.0);
    for j in 0..p {
        sc.c_buf[j] = -dir[j];
    }
    sc.lp_b.clear();
    for (i, &bv) in b_hat.iter().enumerate() {
        sc.lp_b.push(bv + rhs_pads.map_or(tol_lp, |pads| pads[i]));
    }
    sc.lp_fallback
        .reset_with_box_bounds_in_place(p, &sc.c_buf, a_hat, &sc.lp_b, box_lo, box_hi);
    let cert = sc.lp_fallback.solve();
    if cert.status == LpStatus::Optimal && cert.objective.is_finite() {
        if let Some(ref mut x_dst) = out_x {
            if cert.x.len() == p {
                for j in 0..p {
                    x_dst[j] = safe_clamp(cert.x[j], box_lo[j], box_hi[j]);
                }
            }
        }
        (-cert.objective + 1e-8).min(aabb_ub)
    } else {
        aabb_ub
    }
}

/// Parallel weak-duality-certified per-region normalized AABBs (and optional `2 * p` extreme vertices).
#[derive(Clone, Debug)]
pub struct RegionAabbBounds {
    pub p: usize,
    pub n_regions: usize,
    /// Sound normalized AABB lower bounds `[n_regions * p]` in `q_hat` space.
    pub lo: Vec<f64>,
    /// Sound normalized AABB upper bounds `[n_regions * p]` in `q_hat` space.
    pub hi: Vec<f64>,
    /// Optional `2 * p` extreme feasible vertices per region `[n_regions * 2 * p * p]` (`f32`)
    /// for 0-LP Stage-2 strict-crossing checks in `TondelOhdd`.
    pub extreme_verts: Vec<f32>,
}

impl RegionAabbBounds {
    /// Compute parallel FBBT + weak-duality-certified LP AABBs for all regions in `centered`.
    pub fn build(
        centered: &CenteredHalfspaces,
        tol_pad: f64,
        collect_extreme_verts: bool,
        threads: usize,
    ) -> Self {
        let p = centered.p;
        let nr = centered.n_regions;
        let mut lo = vec![0.0f64; nr * p];
        let mut hi = vec![0.0f64; nr * p];
        let ev_stride = 2 * p * p;
        let mut extreme_verts = if collect_extreme_verts {
            vec![0.0f32; nr * ev_stride]
        } else {
            Vec::new()
        };

        let init_lo: Vec<f64> = (0..p).map(|j| centered.dom_norm_lo[j] - tol_pad).collect();
        let init_hi: Vec<f64> = (0..p).map(|j| centered.dom_norm_hi[j] + tol_pad).collect();

        let compute_one = |r: usize,
                           lo_r: &mut [f64],
                           hi_r: &mut [f64],
                           mut ev_r: Option<&mut [f32]>,
                           sc: &mut SupportLpScratch,
                           dir: &mut [f64],
                           x_tmp: &mut [f64]| {
            let (a_r, b_r) = centered.region_norm_halfspaces(r);
            fbbt_tighten_norm(lo_r, hi_r, &init_lo, &init_hi, a_r, b_r, tol_pad, None, 0.0);

            let c_r = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            let k = b_r.len();
            let valid_rows =
                k > 0 && b_r.iter().all(|v| v.is_finite()) && a_r.iter().all(|v| v.is_finite());

            if let Some(ev) = ev_r.as_deref_mut() {
                for v in 0..(2 * p) {
                    for j in 0..p {
                        ev[v * p + j] = c_r[j] as f32;
                    }
                }
            }

            if valid_rows {
                let mut preloaded = false;
                let m_lp = k + 2 * p;
                if p <= STACK_LP_MAX_D {
                    sc.lp_a.clear();
                    sc.lp_b.clear();
                    sc.lp_a.extend_from_slice(a_r);
                    for &bv in b_r {
                        sc.lp_b.push(bv + tol_pad);
                    }
                    for j in 0..p {
                        let off1 = sc.lp_a.len();
                        sc.lp_a.resize(off1 + p, 0.0);
                        sc.lp_a[off1 + j] = 1.0;
                        sc.lp_b.push(hi_r[j]);
                        let off2 = sc.lp_a.len();
                        sc.lp_a.resize(off2 + p, 0.0);
                        sc.lp_a[off2 + j] = -1.0;
                        sc.lp_b.push(-lo_r[j]);
                    }
                    if m_lp <= STACK_LP32_MAX_M {
                        sc.sim32.load_dir_problem(&sc.lp_a, &sc.lp_b, m_lp, p);
                    }
                    preloaded = true;
                }
                for j in 0..p {
                    dir.fill(0.0);
                    dir[j] = 1.0;
                    if ev_r.is_some() {
                        x_tmp.copy_from_slice(c_r);
                    }
                    let ub = lp_certified_max_support(
                        sc,
                        p,
                        a_r,
                        b_r,
                        lo_r,
                        hi_r,
                        dir,
                        tol_pad,
                        None,
                        preloaded,
                        if ev_r.is_some() { Some(x_tmp) } else { None },
                    );
                    if ub < hi_r[j] && ub >= lo_r[j] - 1e-6 {
                        hi_r[j] = ub.max(lo_r[j]);
                    }
                    if let Some(ev) = ev_r.as_deref_mut() {
                        for d in 0..p {
                            ev[(2 * j) * p + d] = x_tmp[d] as f32;
                        }
                    }

                    dir[j] = -1.0;
                    if ev_r.is_some() {
                        x_tmp.copy_from_slice(c_r);
                    }
                    let ub_neg = lp_certified_max_support(
                        sc,
                        p,
                        a_r,
                        b_r,
                        lo_r,
                        hi_r,
                        dir,
                        tol_pad,
                        None,
                        preloaded,
                        if ev_r.is_some() { Some(x_tmp) } else { None },
                    );
                    let lb = -ub_neg;
                    if lb > lo_r[j] && lb <= hi_r[j] + 1e-6 {
                        lo_r[j] = lb.min(hi_r[j]);
                    }
                    if let Some(ev) = ev_r.as_deref_mut() {
                        for d in 0..p {
                            ev[(2 * j + 1) * p + d] = x_tmp[d] as f32;
                        }
                    }
                }
            }

            // Tiny outward safety margin for numerical soundness.
            for j in 0..p {
                let pad = 16.0 * f64::EPSILON * (1.0 + lo_r[j].abs().max(hi_r[j].abs())) + 1e-12;
                lo_r[j] -= pad;
                hi_r[j] += pad;
            }
        };

        let (n_threads, chunk_r) = resolve_parallel_batch_plan(nr, threads);
        if n_threads <= 1 || nr < 256 {
            let mut sc = SupportLpScratch::new(p);
            let mut dir = vec![0.0f64; p];
            let mut x_tmp = vec![0.0f64; p];
            for r in 0..nr {
                let ev_opt = if collect_extreme_verts {
                    Some(&mut extreme_verts[r * ev_stride..(r + 1) * ev_stride])
                } else {
                    None
                };
                compute_one(
                    r,
                    &mut lo[r * p..(r + 1) * p],
                    &mut hi[r * p..(r + 1) * p],
                    ev_opt,
                    &mut sc,
                    &mut dir,
                    &mut x_tmp,
                );
            }
        } else {
            let mut chunks = Vec::with_capacity(n_threads);
            let mut rem_lo = lo.as_mut_slice();
            let mut rem_hi = hi.as_mut_slice();
            let mut rem_ev = extreme_verts.as_mut_slice();
            let mut r_off = 0usize;
            while !rem_lo.is_empty() {
                let take = chunk_r.min(rem_lo.len() / p);
                let (lh, lt) = rem_lo.split_at_mut(take * p);
                let (hh, ht) = rem_hi.split_at_mut(take * p);
                let (eh, et) = if collect_extreme_verts {
                    let (a, b) = rem_ev.split_at_mut(take * ev_stride);
                    (Some(a), b)
                } else {
                    (None, rem_ev)
                };
                chunks.push((r_off, lh, hh, eh));
                r_off += take;
                rem_lo = lt;
                rem_hi = ht;
                rem_ev = et;
            }
            run_scoped_batch(chunks, |(base, dst_lo, dst_hi, mut dst_ev)| {
                let mut sc = SupportLpScratch::new(p);
                let mut dir = vec![0.0f64; p];
                let mut x_tmp = vec![0.0f64; p];
                let count = dst_lo.len() / p;
                for local in 0..count {
                    let ev_opt = dst_ev
                        .as_deref_mut()
                        .map(|s| &mut s[local * ev_stride..(local + 1) * ev_stride]);
                    compute_one(
                        base + local,
                        &mut dst_lo[local * p..(local + 1) * p],
                        &mut dst_hi[local * p..(local + 1) * p],
                        ev_opt,
                        &mut sc,
                        &mut dir,
                        &mut x_tmp,
                    );
                }
            });
        }

        Self {
            p,
            n_regions: nr,
            lo,
            hi,
            extreme_verts,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Canonical Facet Deduplication & Global Plane Dictionary
// ---------------------------------------------------------------------------

/// Deduplicated unit-normal canonical hyperplane `a^T q_hat = b` in centered `q_hat` coordinates.
#[derive(Clone, Debug)]
pub struct CanonicalPlane {
    pub a: Vec<f64>,
    pub b: f64,
    /// Number of critical regions bounded on the negative side (`a^T q_hat <= b`).
    pub freq_neg: u32,
    /// Number of critical regions bounded on the positive side (`a^T q_hat >= b`).
    pub freq_pos: u32,
}

/// Per-region reference into [`CanonicalPartition::planes`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RegionFacetRef {
    pub plane_id: u32,
    /// `-1` means `a^T q_hat <= b`; `+1` means `a^T q_hat >= b`.
    pub sign: i8,
}

/// Global canonical plane dictionary & per-region facet index shared by `TondelOhdd` & `codegen-c`.
#[derive(Clone, Debug)]
pub struct CanonicalPartition {
    pub p: usize,
    pub n_regions: usize,
    pub dedup_tol: f64,
    pub planes: Vec<CanonicalPlane>,
    pub facet_offsets: Vec<u64>,
    pub region_facets: Vec<RegionFacetRef>,
    pub raw_halfspaces: usize,
}

impl CanonicalPartition {
    /// Deduplicate all region halfspaces in `centered` with exact `L_inf <= dedup_tol` verification.
    pub fn build(centered: &CenteredHalfspaces, dedup_tol: f64) -> Self {
        let p = centered.p;
        let nr = centered.n_regions;
        let nh = centered.b_hat.len();
        let qscale = (0.001 / dedup_tol.max(1e-12)).clamp(1e3, 1e6);
        let orient_thresh = 0.25 / (p as f64).sqrt();

        let mut planes: Vec<CanonicalPlane> = Vec::with_capacity(nh / 3 + 64);
        let mut hmap: HashMap<u64, Vec<u32>> = HashMap::with_capacity(nh / 2 + 128);
        let mut facet_offsets = Vec::with_capacity(nr + 1);
        let mut region_facets = Vec::with_capacity(nh);
        facet_offsets.push(0u64);

        let hash_q = |q: &[i64]| -> u64 {
            let mut h = 1469598103934665603u64;
            for &v in q {
                h ^= (v as u64)
                    .wrapping_add(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(h << 6)
                    .wrapping_add(h >> 2);
            }
            h
        };

        let mut ca = vec![0.0f64; p];
        let mut fa = vec![0.0f64; p];
        let mut q_key = vec![0i64; p + 1];
        let mut q2 = vec![0i64; p + 1];

        for r in 0..nr {
            let hs_s = centered.hs_offsets[r] as usize;
            let hs_e = centered.hs_offsets[r + 1] as usize;
            for h in hs_s..hs_e {
                if centered.inv_row_norm_box[h] <= 0.0 || !centered.b_hat[h].is_finite() {
                    continue;
                }
                let at = &centered.a_hat[h * p..(h + 1) * p];
                let bt = centered.b_hat[h];

                let mut piv_j = 0usize;
                for (j, &aj) in at.iter().enumerate() {
                    if aj.abs() > orient_thresh {
                        piv_j = j;
                        break;
                    }
                }
                let (sgn, cb) = if at[piv_j] < 0.0 {
                    for j in 0..p {
                        ca[j] = -at[j];
                    }
                    (1i8, -bt)
                } else {
                    ca.copy_from_slice(at);
                    (-1i8, bt)
                };

                let find_plane = |pa: &[f64],
                                  pb: f64,
                                  planes_ref: &[CanonicalPlane],
                                  hmap_ref: &HashMap<u64, Vec<u32>>,
                                  q_buf: &mut [i64],
                                  q2_buf: &mut [i64]|
                 -> Option<u32> {
                    let mut near_idx = [0usize; 4];
                    let mut n_near = 0usize;
                    for j in 0..p {
                        let v = pa[j] * qscale;
                        let r_v = v.round() as i64;
                        q_buf[j] = r_v;
                        if v.abs() < 4.0e18 && (v - (r_v as f64)).abs() > 0.49 && n_near < 4 {
                            near_idx[n_near] = j;
                            n_near += 1;
                        }
                    }
                    let vb = pb * qscale;
                    let rb = vb.round() as i64;
                    q_buf[p] = rb;
                    if vb.abs() < 4.0e18 && (vb - (rb as f64)).abs() > 0.49 && n_near < 4 {
                        near_idx[n_near] = p;
                        n_near += 1;
                    }
                    let n_masks = 1usize << n_near;
                    for mask in 0..n_masks {
                        q2_buf.copy_from_slice(q_buf);
                        for bi in 0..n_near {
                            if (mask & (1 << bi)) != 0 {
                                let idx = near_idx[bi];
                                let v = if idx < p { pa[idx] } else { pb } * qscale;
                                let delta = if v > q_buf[idx] as f64 { 1 } else { -1 };
                                q2_buf[idx] = q2_buf[idx].saturating_add(delta);
                            }
                        }
                        if let Some(bucket) = hmap_ref.get(&hash_q(q2_buf)) {
                            for &pid in bucket {
                                let pl = &planes_ref[pid as usize];
                                let mut dmax = (pl.b - pb).abs();
                                if dmax > dedup_tol {
                                    continue;
                                }
                                for j in 0..p {
                                    dmax = dmax.max((pl.a[j] - pa[j]).abs());
                                }
                                if dmax <= dedup_tol {
                                    return Some(pid);
                                }
                            }
                        }
                    }
                    None
                };

                let mut found =
                    find_plane(&ca, cb, &planes, &hmap, &mut q_key, &mut q2).map(|pid| (pid, sgn));

                if found.is_none() && (at[piv_j].abs() - orient_thresh).abs() < 1e-4 {
                    for j in 0..p {
                        fa[j] = -ca[j];
                    }
                    found = find_plane(&fa, -cb, &planes, &hmap, &mut q_key, &mut q2)
                        .map(|pid| (pid, -sgn));
                }

                let (pid, final_sgn) = match found {
                    Some(x) => x,
                    None => {
                        let new_pid = planes.len() as u32;
                        planes.push(CanonicalPlane {
                            a: ca.clone(),
                            b: cb,
                            freq_neg: 0,
                            freq_pos: 0,
                        });
                        for j in 0..p {
                            q_key[j] = (ca[j] * qscale).round() as i64;
                        }
                        q_key[p] = (cb * qscale).round() as i64;
                        hmap.entry(hash_q(&q_key)).or_default().push(new_pid);
                        (new_pid, sgn)
                    }
                };

                if final_sgn < 0 {
                    planes[pid as usize].freq_neg += 1;
                } else {
                    planes[pid as usize].freq_pos += 1;
                }
                region_facets.push(RegionFacetRef {
                    plane_id: pid,
                    sign: final_sgn,
                });
            }
            facet_offsets.push(region_facets.len() as u64);
        }

        Self {
            p,
            n_regions: nr,
            dedup_tol,
            planes,
            facet_offsets,
            region_facets,
            raw_halfspaces: nh,
        }
    }
}
