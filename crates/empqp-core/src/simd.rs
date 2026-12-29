//! Runtime-dispatched constraint-batch SIMD kernels and portable scalar fallbacks.
//!
//! # Architectural Boundary
//! Dispatches batch linear-algebra and geometric halfspace operations across [`CpuTier`] targets
//! (`Avx512`, `Avx2Fma`, `Neon`, and `Scalar`) without compile-time `-C target-cpu=native` flags.
//! All Structure-of-Arrays containers live in [`crate::simd_soa`] and are re-exported here.
//!
//! # Primary Types & Entry Points
//! - [`price_max_f32`] / [`price_max_f32_with_tier`]: Maximum constraint violation scan `max_i (a_i^T x - b_i)`.
//! - [`ray_shoot_certified_f32`] / [`ray_shoot_certified_f32_with_tier`]: Interval-certified `f32` reciprocal ray test.
//! - [`ray_shoot_f64`] / [`ray_shoot_f64_with_tier`]: Exact `f64` forward ray intersection against [`HalfspaceSoA<f64>`].
//! - [`build_kkt_rows_f64_batch_opts`]: Fused inactive-constraint halfspace assembly
//!   with uniform or componentwise Higham perturbation bounds, box filtering, and norm recording.

use crate::cpu::{fmadd, fmadd_f32, CpuTier};
pub use crate::simd_soa::{
    align_up, HalfspaceSoA, RayCertF32, RayShootResult, SimdFloat, LANE_ALIGN,
};

#[cfg(target_arch = "aarch64")]
use crate::simd_neon;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::simd_x86;

fn price_max_f32_scalar(soa: &HalfspaceSoA<f32>, x: &[f32]) -> (usize, f32) {
    let q = soa.q;
    let q_pad = soa.q_pad;
    let p = soa.p;
    let mut best_idx = usize::MAX;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..q {
        if soa.active_mask[i] == 0 {
            continue;
        }
        let mut acc = 0.0f32;
        for j in 0..p {
            acc = fmadd_f32(soa.a_cols[j * q_pad + i], x[j], acc);
        }
        let val = acc - soa.b[i];
        if val > best_val {
            best_val = val;
            best_idx = i;
        }
    }
    (best_idx, best_val)
}

#[inline]
fn price_max_f32_dispatch(soa: &HalfspaceSoA<f32>, x: &[f32], tier: CpuTier) -> (usize, f32) {
    assert!(x.len() >= soa.p, "price_max_f32 x len < p");
    soa.assert_layout_bounds();
    soa.debug_assert_padding_invariants();
    match tier {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuTier::Avx512 => unsafe { simd_x86::price_max_f32_avx512(soa, x) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuTier::Avx2Fma => unsafe { simd_x86::price_max_f32_avx2(soa, x) },
        #[cfg(target_arch = "aarch64")]
        CpuTier::Neon => unsafe { simd_neon::price_max_f32_neon(soa, x) },
        _ => price_max_f32_scalar(soa, x),
    }
}

/// Batch SIMD pricing over [`HalfspaceSoA<f32>`]: returns `(best_row, max (a_i^T x - b_i))`.
#[inline]
pub fn price_max_f32(soa: &HalfspaceSoA<f32>, x: &[f32]) -> (usize, f32) {
    price_max_f32_dispatch(soa, x, CpuTier::active())
}

/// Explicit-tier variant of [`price_max_f32`] (clamped safely to [`CpuTier::native`]).
pub fn price_max_f32_with_tier(soa: &HalfspaceSoA<f32>, x: &[f32], tier: CpuTier) -> (usize, f32) {
    price_max_f32_dispatch(soa, x, CpuTier::clamp_to_native(tier, CpuTier::native()))
}

fn ray_shoot_certified_f32_scalar(
    soa: &HalfspaceSoA<f32>,
    inv_s: &[f32],
    d: &[f32],
    d_norm: f32,
    skip_mask: &[u8],
) -> RayCertF32 {
    const U32_UNIT: f32 = 0.5 * f32::EPSILON;
    let q = soa.q;
    let q_pad = soa.q_pad;
    let p = soa.p;
    if q == 0 || !d_norm.is_finite() || d_norm <= 0.0 {
        return RayCertF32::uncertified();
    }
    let err_dot = ((p + 4) as f32) * f32::EPSILON * d_norm;
    let lo_guard = 1.0 - 4.0 * U32_UNIT;
    let hi_guard = 1.0 + 4.0 * U32_UNIT;
    let mut best_row = usize::MAX;
    let mut best_u_lo = 0.0f32;
    let mut hi1_row = usize::MAX;
    let mut hi1_val = 0.0f32;
    let mut hi2_val = 0.0f32;

    for i in 0..q {
        if soa.active_mask[i] == 0 || skip_mask[i] != 0 {
            continue;
        }
        let mut dot = 0.0f32;
        for j in 0..p {
            dot = fmadd_f32(soa.a_cols[j * q_pad + i], d[j], dot);
        }
        if !dot.is_finite() || !inv_s[i].is_finite() {
            return RayCertF32::uncertified();
        }
        let a_lo = (dot - err_dot).max(0.0);
        let a_hi = (dot + err_dot).max(0.0);
        if a_hi <= 0.0 {
            continue;
        }
        let u_lo = (a_lo * inv_s[i]) * lo_guard;
        let u_hi = (a_hi * inv_s[i]) * hi_guard;
        if !u_lo.is_finite() || !u_hi.is_finite() {
            return RayCertF32::uncertified();
        }
        if a_lo > 0.0 && u_lo > best_u_lo {
            best_u_lo = u_lo;
            best_row = i;
        }
        if u_hi > hi1_val {
            hi2_val = hi1_val;
            hi1_val = u_hi;
            hi1_row = i;
        } else if u_hi > hi2_val {
            hi2_val = u_hi;
        }
    }

    finalize_ray_cert(best_row, best_u_lo, hi1_row, hi1_val, hi2_val)
}

#[inline(always)]
pub(crate) fn finalize_ray_cert(
    best_row: usize,
    best_u_lo: f32,
    hi1_row: usize,
    hi1_val: f32,
    hi2_val: f32,
) -> RayCertF32 {
    let second_u = if hi1_row == best_row {
        hi2_val
    } else {
        hi1_val
    };
    RayCertF32 {
        certified: best_row != usize::MAX
            && best_u_lo > 0.0
            && best_u_lo > second_u
            && best_u_lo.is_finite()
            && second_u.is_finite(),
        best_row,
        best_u: best_u_lo,
        second_u,
    }
}

#[inline]
fn ray_shoot_certified_f32_dispatch(
    soa: &HalfspaceSoA<f32>,
    inv_s: &[f32],
    d: &[f32],
    d_norm: f32,
    skip_mask: &[u8],
    tier: CpuTier,
) -> RayCertF32 {
    assert!(d.len() >= soa.p, "ray_shoot_certified_f32 d len < p");
    assert!(
        inv_s.len() >= soa.q,
        "ray_shoot_certified_f32 inv_s len < q"
    );
    assert!(
        skip_mask.len() >= soa.q,
        "ray_shoot_certified_f32 skip_mask too short"
    );
    soa.assert_layout_bounds();
    soa.assert_inv_s_bounds(inv_s);
    soa.debug_assert_padding_invariants();
    match tier {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuTier::Avx512 => unsafe {
            simd_x86::ray_shoot_certified_f32_avx512(soa, inv_s, d, d_norm, skip_mask)
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuTier::Avx2Fma => unsafe {
            simd_x86::ray_shoot_certified_f32_avx2(soa, inv_s, d, d_norm, skip_mask)
        },
        #[cfg(target_arch = "aarch64")]
        CpuTier::Neon => unsafe {
            simd_neon::ray_shoot_certified_f32_neon(soa, inv_s, d, d_norm, skip_mask)
        },
        _ => ray_shoot_certified_f32_scalar(soa, inv_s, d, d_norm, skip_mask),
    }
}

/// Certified `f32` forward ray-shooting with strict floating-point interval bounds.
#[inline]
pub fn ray_shoot_certified_f32(
    soa: &HalfspaceSoA<f32>,
    inv_s: &[f32],
    d: &[f32],
    d_norm: f32,
    skip_mask: &[u8],
) -> RayCertF32 {
    ray_shoot_certified_f32_dispatch(soa, inv_s, d, d_norm, skip_mask, CpuTier::active())
}

/// Explicit-tier variant of [`ray_shoot_certified_f32`] (clamped safely to [`CpuTier::native`]).
pub fn ray_shoot_certified_f32_with_tier(
    soa: &HalfspaceSoA<f32>,
    inv_s: &[f32],
    d: &[f32],
    d_norm: f32,
    skip_mask: &[u8],
    tier: CpuTier,
) -> RayCertF32 {
    ray_shoot_certified_f32_dispatch(
        soa,
        inv_s,
        d,
        d_norm,
        skip_mask,
        CpuTier::clamp_to_native(tier, CpuTier::native()),
    )
}

/// Componentwise Higham perturbation parameters for Tier-1 inactive-row halfspace assembly.
#[derive(Copy, Clone, Debug)]
pub struct ComponentwiseRowErr<'a> {
    pub w_input_scale: &'a [f64],
    pub err_u_tot: &'a [f64],
    pub u_box_mag: &'a [f64],
    pub c_w: f64,
    pub c_self: f64,
    pub dense_u_err: f64,
}

/// Evaluate per-row KKT RHS, Higham perturbation bound, degenerate fallback bound, and validity flag.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kkt_row_err<const HAS_COMP: bool>(
    wci: f64,
    dot_gu: f64,
    norm: f64,
    wt_inf: f64,
    a_inf: f64,
    au_norm_val: f64,
    amp: f64,
    u_mag: f64,
    err_u_row: f64,
    u_row: f64,
    w_input_scale_i: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
) -> (f64, f64, f64, bool) {
    let b_val = wci - dot_gu;
    let au_nrm = if au_norm_val > 0.0 { 1.0 } else { 0.0 };
    let norm_u = au_nrm * u_mag;
    let normwise_err = amp * (norm_u + norm + b_val.abs());
    let (cancel_scale, raw_err) = if let (true, Some(ce)) = (HAS_COMP, comp) {
        let cs = u_row
            .min(norm_u)
            .max(wt_inf)
            .max(wci.abs())
            .max(a_inf)
            .max(1.0);
        let re = (ce.c_w * w_input_scale_i
            + err_u_row
            + ce.dense_u_err * au_nrm
            + ce.c_self * (norm + b_val.abs()))
        .min(normwise_err);
        (cs, re)
    } else {
        let cs = norm_u.max(wt_inf).max(wci.abs()).max(a_inf).max(1.0);
        (cs, normwise_err)
    };
    let ok =
        norm > 1e-14 * cancel_scale && norm.is_finite() && b_val.is_finite() && raw_err.is_finite();
    let deg_err =
        if norm.is_finite() && b_val.is_finite() && raw_err.is_finite() && cancel_scale.is_finite()
        {
            raw_err.max(1e-15 * cancel_scale)
        } else {
            f64::INFINITY
        };
    (b_val, raw_err, deg_err, ok)
}

/// Precomputed parameters for fused Tier-1 unit-box redundancy filtering and 0-LP box infeasibility
/// detection inside SIMD/scalar inactive-row KKT builders (zero extra `a_u_unit` passes).
#[derive(Copy, Clone, Debug)]
pub struct BoxFilterParams<'a> {
    pub w_th_unit_l1: &'a [f64],
    pub w_th_norms: &'a [f64],
    pub col2_ub: f64,
    pub g_u_ub: f64,
    pub a1_round_fac: f64,
    pub b_round_fac: f64,
    pub p_sqrt: f64,
    pub box_pad: f64,
    pub box_tol: f64,
    pub post_err_eps: f64,
}

/// Outcome of a box-filtered inactive-row KKT batch assembly.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum KktBatchOutcome {
    Ok {
        all_nonzero_finite: bool,
        skipped: u64,
    },
    BoxInfeasible {
        row_idx: usize,
        box_hi: f64,
        skipped: u64,
    },
}

/// Pre-AXPY box check reusing the already-computed `dot_gu` (and `comp` row bounds) for `p >= 9`.
/// Returns `(1, 0.0)` to skip the `O(n * p)` AXPY, `(-1, box_hi)` for 0-LP infeasibility, or `(0, 0.0)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn box_pre_axpy_check<const HAS_COMP: bool>(
    bf: &BoxFilterParams<'_>,
    idx: usize,
    wci: f64,
    dot_gu: f64,
    au_norm_val: f64,
    amp: f64,
    u_mag: f64,
    err_u_row: f64,
    u_row: f64,
    w_scale: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
) -> (i8, f64) {
    if !bf.col2_ub.is_finite() || !bf.g_u_ub.is_finite() {
        return (0, 0.0);
    }
    let wt_l1 = bf.w_th_unit_l1[idx];
    let b_raw = wci - dot_gu;
    // 2-cycle fast reject: since `a1_round_fac >= 1`, `box_pad >= 1`, `e_raw_ub >= 0`, `box_tol >= 0`,
    // neither skip nor 0-LP infeasibility is possible whenever `|b_raw| <= col2_ub + wt_l1`.
    if b_raw.abs() <= bf.col2_ub + wt_l1 {
        return (0, 0.0);
    }
    let wt_nrm = bf.w_th_norms[idx];
    if !(au_norm_val > 0.0
        && au_norm_val.is_finite()
        && wci.is_finite()
        && dot_gu.is_finite()
        && wt_l1.is_finite()
        && wt_nrm.is_finite())
    {
        return (0, 0.0);
    }
    let u_a1 = (bf.col2_ub + wt_l1) * bf.a1_round_fac;
    let b_round_err = bf.b_round_fac * (wci.abs() + bf.g_u_ub);
    let b_abs_ub = b_raw.abs() + b_round_err;
    let normwise_err_ub = amp * (u_mag + u_a1 + b_abs_ub);
    let raw_err_ub = if let (true, Some(ce)) = (HAS_COMP, comp) {
        let comp_ub = ce.c_w * w_scale + err_u_row + ce.dense_u_err + ce.c_self * (u_a1 + b_abs_ub);
        if comp_ub.is_finite() && normwise_err_ub.is_finite() {
            comp_ub.min(normwise_err_ub)
        } else {
            f64::INFINITY
        }
    } else {
        normwise_err_ub
    };
    let u_row_ub = if HAS_COMP { u_row.min(u_mag) } else { u_mag };
    let cancel_ub = u_row_ub.max(wt_nrm).max(wci.abs()).max(u_a1).max(1.0);
    let zero_grad_floor = 1.1e-14 * bf.p_sqrt * cancel_ub;
    let e_raw_ub = if raw_err_ub.is_finite() && zero_grad_floor.is_finite() {
        raw_err_ub.max(zero_grad_floor) + b_round_err
    } else {
        f64::INFINITY
    };
    if !b_raw.is_finite() || !u_a1.is_finite() || !e_raw_ub.is_finite() {
        return (0, 0.0);
    }
    let box_hi = b_raw + u_a1 + e_raw_ub;
    if box_hi < 0.0 {
        return (-1, box_hi);
    }
    if b_raw - bf.box_pad * u_a1 - e_raw_ub > bf.box_tol {
        return (1, 0.0);
    }
    (0, 0.0)
}

/// Post-AXPY exact-`||a_raw||_1` box check (requires `ok == true` from `eval_kkt_row_err`).
/// Returns `(1, 0.0)` to drop the redundant row before store/`minrep`, `(-1, box_hi)` for 0-LP kill, or `(0, 0.0)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn box_post_axpy_check<const HAS_COMP: bool>(
    bf: &BoxFilterParams<'_>,
    b_val: f64,
    norm: f64,
    a_l1: f64,
    raw_err: f64,
    amp: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
) -> (i8, f64) {
    let a_diff = (a_l1 - norm).max(0.0);
    let c_extra = if let (true, Some(ce)) = (HAS_COMP, comp) {
        amp.max(ce.c_self)
    } else {
        amp
    };
    let err_box = raw_err + c_extra * a_diff + bf.post_err_eps * (a_l1 + b_val.abs() + 1.0);
    if !err_box.is_finite() || !a_l1.is_finite() {
        return (0, 0.0);
    }
    let box_hi = b_val + (1.0 + 1e-12) * a_l1 + err_box;
    if box_hi < 0.0 {
        return (-1, box_hi);
    }
    if b_val - bf.box_pad * a_l1 - err_box > bf.box_tol {
        return (1, 0.0);
    }
    (0, 0.0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
pub(crate) unsafe fn pack_f_u_stride<const STRIDE: usize>(
    f_u: &[f64],
    n_red: usize,
    p_eff: usize,
    fu_stack: &mut [f64],
    fu_heap: &mut Vec<f64>,
) -> *const f64 {
    if p_eff == STRIDE {
        f_u.as_ptr()
    } else if n_red * STRIDE <= fu_stack.len() {
        for j in 0..n_red {
            core::ptr::copy_nonoverlapping(
                f_u.as_ptr().add(j * p_eff),
                fu_stack.as_mut_ptr().add(j * STRIDE),
                p_eff,
            );
        }
        fu_stack.as_ptr()
    } else {
        fu_heap.resize(n_red * STRIDE, 0.0);
        for j in 0..n_red {
            core::ptr::copy_nonoverlapping(
                f_u.as_ptr().add(j * p_eff),
                fu_heap.as_mut_ptr().add(j * STRIDE),
                p_eff,
            );
        }
        fu_heap.as_ptr()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_kkt_rows_f64_batch_scalar(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    inactive_ids: &mut Vec<usize>,
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_mag: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
    box_filter: Option<&BoxFilterParams<'_>>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    mut raw_grad_norm: Option<&mut Vec<f64>>,
) -> KktBatchOutcome {
    let n_inact = inactive_ids.len();
    if n_inact == 0 {
        return KktBatchOutcome::Ok {
            all_nonzero_finite: true,
            skipped: 0,
        };
    }
    let start_row = b_rhs.len();
    a_rows.reserve(n_inact * p_eff);
    b_rhs.reserve(n_inact);
    row_err_norm.reserve(n_inact);
    let mut row_tmp = [0.0f64; 24];
    let mut row_heap = Vec::new();
    let row_buf: &mut [f64] = if p_eff <= 24 {
        &mut row_tmp[..p_eff]
    } else {
        row_heap.resize(p_eff, 0.0);
        &mut row_heap[..]
    };
    let mut all_nonzero_finite = true;
    let mut w_out = 0usize;
    let mut skipped = 0u64;

    for c in 0..n_inact {
        let i = inactive_ids[c];
        let au_row = &a_u_unit[i * n_red..(i + 1) * n_red];
        let mut dot_gu = 0.0f64;
        let mut err_u_row = 0.0f64;
        let mut u_row = 0.0f64;
        if let Some(ce) = comp {
            for j in 0..n_red {
                let aij = au_row[j];
                let a_abs = aij.abs();
                dot_gu = fmadd(aij, g_u[j], dot_gu);
                err_u_row = fmadd(a_abs, ce.err_u_tot[j], err_u_row);
                u_row = fmadd(a_abs, ce.u_box_mag[j], u_row);
            }
        } else {
            for j in 0..n_red {
                dot_gu = fmadd(au_row[j], g_u[j], dot_gu);
            }
        }
        if let Some(bf) = box_filter {
            if p_eff >= 9 {
                let (act, box_hi) = if let Some(ce) = comp {
                    box_pre_axpy_check::<true>(
                        bf,
                        i,
                        w_const_unit[i],
                        dot_gu,
                        a_u_norms[i],
                        amp,
                        u_mag,
                        err_u_row,
                        u_row,
                        ce.w_input_scale[i],
                        comp,
                    )
                } else {
                    box_pre_axpy_check::<false>(
                        bf,
                        i,
                        w_const_unit[i],
                        dot_gu,
                        a_u_norms[i],
                        amp,
                        u_mag,
                        0.0,
                        0.0,
                        0.0,
                        None,
                    )
                };
                if act > 0 {
                    skipped += 1;
                    continue;
                }
                if act < 0 {
                    a_rows.truncate(start_row * p_eff);
                    b_rhs.truncate(start_row);
                    row_err_norm.truncate(start_row);
                    if let Some(gn) = raw_grad_norm.as_deref_mut() {
                        gn.truncate(start_row);
                    }
                    inactive_ids.clear();
                    return KktBatchOutcome::BoxInfeasible {
                        row_idx: i,
                        box_hi,
                        skipped,
                    };
                }
            }
        }
        let mut wt_inf = 0.0f64;
        for t in 0..p_eff {
            let wt_v = w_th_unit[i * p_eff + t];
            wt_inf = wt_inf.max(wt_v.abs());
            row_buf[t] = -wt_v;
        }
        for j in 0..n_red {
            let aij = au_row[j];
            if aij == 0.0 {
                continue;
            }
            let frow = &f_u[j * p_eff..(j + 1) * p_eff];
            for t in 0..p_eff {
                row_buf[t] = fmadd(aij, frow[t], row_buf[t]);
            }
        }
        let mut norm2 = 0.0f64;
        let mut a_inf = 0.0f64;
        let mut a_l1 = 0.0f64;
        for &v in row_buf.iter() {
            norm2 = fmadd(v, v, norm2);
            let av = v.abs();
            a_inf = a_inf.max(av);
            a_l1 += av;
        }
        let norm = norm2.sqrt();
        let (b_val, raw_err, deg_err, ok) = if let Some(ce) = comp {
            eval_kkt_row_err::<true>(
                w_const_unit[i],
                dot_gu,
                norm,
                wt_inf,
                a_inf,
                a_u_norms[i],
                amp,
                u_mag,
                err_u_row,
                u_row,
                ce.w_input_scale[i],
                comp,
            )
        } else {
            eval_kkt_row_err::<false>(
                w_const_unit[i],
                dot_gu,
                norm,
                wt_inf,
                a_inf,
                a_u_norms[i],
                amp,
                u_mag,
                0.0,
                0.0,
                0.0,
                None,
            )
        };
        if ok {
            if let Some(bf) = box_filter {
                let (act, box_hi) = if comp.is_some() {
                    box_post_axpy_check::<true>(bf, b_val, norm, a_l1, raw_err, amp, comp)
                } else {
                    box_post_axpy_check::<false>(bf, b_val, norm, a_l1, raw_err, amp, None)
                };
                if act > 0 {
                    skipped += 1;
                    continue;
                }
                if act < 0 {
                    a_rows.truncate(start_row * p_eff);
                    b_rhs.truncate(start_row);
                    row_err_norm.truncate(start_row);
                    if let Some(gn) = raw_grad_norm.as_deref_mut() {
                        gn.truncate(start_row);
                    }
                    inactive_ids.clear();
                    return KktBatchOutcome::BoxInfeasible {
                        row_idx: i,
                        box_hi,
                        skipped,
                    };
                }
            }
            let inv = 1.0 / norm;
            for &v in row_buf.iter() {
                a_rows.push(v * inv);
            }
            b_rhs.push(b_val * inv);
            row_err_norm.push(raw_err * inv);
            if let Some(gn) = raw_grad_norm.as_deref_mut() {
                gn.push(norm);
            }
        } else {
            for _ in 0..p_eff {
                a_rows.push(0.0);
            }
            b_rhs.push(b_val);
            row_err_norm.push(deg_err);
            if let Some(gn) = raw_grad_norm.as_deref_mut() {
                gn.push(0.0);
            }
            all_nonzero_finite = false;
        }
        inactive_ids[w_out] = i;
        w_out += 1;
    }
    inactive_ids.truncate(w_out);
    KktBatchOutcome::Ok {
        all_nonzero_finite,
        skipped,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn build_kkt_rows_f64_for_ids_dispatch(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    inactive_ids: &mut Vec<usize>,
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_mag: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
    box_filter: Option<&BoxFilterParams<'_>>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    raw_grad_norm: Option<&mut Vec<f64>>,
    tier: CpuTier,
) -> KktBatchOutcome {
    assert_eq!(a_u_unit.len(), m_ineq * n_red);
    assert_eq!(w_const_unit.len(), m_ineq);
    assert_eq!(w_th_unit.len(), m_ineq * p_eff);
    assert_eq!(a_u_norms.len(), m_ineq);
    assert_eq!(f_u.len(), n_red * p_eff);
    assert_eq!(g_u.len(), n_red);
    if let Some(ce) = comp {
        assert_eq!(ce.w_input_scale.len(), m_ineq);
        assert_eq!(ce.err_u_tot.len(), n_red);
        assert_eq!(ce.u_box_mag.len(), n_red);
    }
    if let Some(bf) = box_filter {
        assert_eq!(bf.w_th_unit_l1.len(), m_ineq);
        assert_eq!(bf.w_th_norms.len(), m_ineq);
    }
    let start_row = b_rhs.len();
    assert_eq!(a_rows.len(), start_row * p_eff);
    assert_eq!(row_err_norm.len(), start_row);
    if let Some(ref gn) = raw_grad_norm {
        assert_eq!(gn.len(), start_row);
    }
    if inactive_ids.is_empty() {
        return KktBatchOutcome::Ok {
            all_nonzero_finite: true,
            skipped: 0,
        };
    }
    assert!(
        inactive_ids.iter().all(|&i| i < m_ineq),
        "inactive_ids index out of bounds for m_ineq={m_ineq}"
    );

    #[allow(unused_macros)]
    macro_rules! dispatch_kkt {
        ($mod_name:ident :: $func:ident) => {
            return unsafe {
                if comp.is_some() {
                    $mod_name::$func::<true>(
                        a_u_unit,
                        w_const_unit,
                        w_th_unit,
                        a_u_norms,
                        f_u,
                        g_u,
                        inactive_ids,
                        n_red,
                        p_eff,
                        amp,
                        u_mag,
                        comp,
                        box_filter,
                        a_rows,
                        b_rhs,
                        row_err_norm,
                        raw_grad_norm,
                    )
                } else {
                    $mod_name::$func::<false>(
                        a_u_unit,
                        w_const_unit,
                        w_th_unit,
                        a_u_norms,
                        f_u,
                        g_u,
                        inactive_ids,
                        n_red,
                        p_eff,
                        amp,
                        u_mag,
                        None,
                        box_filter,
                        a_rows,
                        b_rhs,
                        row_err_norm,
                        raw_grad_norm,
                    )
                }
            };
        };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if matches!(tier, CpuTier::Avx2Fma | CpuTier::Avx512) {
        if (1..=4).contains(&p_eff) {
            if f_u.iter().all(|v| v.is_finite()) {
                dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_4x4_avx2);
            }
        } else if (5..=8).contains(&p_eff) {
            if f_u.iter().all(|v| v.is_finite()) {
                if tier == CpuTier::Avx512 {
                    dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_4x8_avx512);
                } else {
                    dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_4x8_avx2);
                }
            }
        } else if (9..=12).contains(&p_eff) {
            if f_u.iter().all(|v| v.is_finite()) {
                if tier == CpuTier::Avx512 {
                    dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_avx512);
                } else {
                    dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_2x12_avx2);
                }
            }
        } else if p_eff >= 9 {
            if tier == CpuTier::Avx512 {
                dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_avx512);
            } else {
                dispatch_kkt!(simd_x86::build_kkt_rows_f64_batch_avx2);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == CpuTier::Neon
        && (p_eff >= 5 || ((1..=4).contains(&p_eff) && f_u.iter().all(|v| v.is_finite())))
    {
        dispatch_kkt!(simd_neon::build_kkt_rows_f64_batch_neon);
    }
    let _ = tier;
    build_kkt_rows_f64_batch_scalar(
        a_u_unit,
        w_const_unit,
        w_th_unit,
        a_u_norms,
        f_u,
        g_u,
        inactive_ids,
        n_red,
        p_eff,
        amp,
        u_mag,
        comp,
        box_filter,
        a_rows,
        b_rhs,
        row_err_norm,
        raw_grad_norm,
    )
}

/// Optional componentwise error, unit-box filter, and raw gradient norm outputs for
/// [`build_kkt_rows_f64_batch_opts`].
pub struct KktRowOutOpts<'a> {
    pub comp: Option<ComponentwiseRowErr<'a>>,
    pub box_filter: Option<&'a BoxFilterParams<'a>>,
    pub raw_grad_norm: Option<&'a mut Vec<f64>>,
}

/// Fused inactive-row KKT builder (`A_{u_unit, I} F_u - W_{th_unit}` + Euclidean normalization +
/// error bound). When `is_active` is `Some`, populates `inactive_ids` from `!is_active[i]`;
/// otherwise operates on pre-populated `inactive_ids` with in-place compaction on box skips.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn build_kkt_rows_f64_batch_opts(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    is_active: Option<&[bool]>,
    inactive_ids: &mut Vec<usize>,
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_mag: f64,
    opts: KktRowOutOpts<'_>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
) -> KktBatchOutcome {
    if let Some(act_mask) = is_active {
        assert_eq!(act_mask.len(), m_ineq);
        inactive_ids.clear();
        inactive_ids.reserve(m_ineq);
        for (i, &act) in act_mask.iter().enumerate().take(m_ineq) {
            if !act {
                inactive_ids.push(i);
            }
        }
    }
    build_kkt_rows_f64_for_ids_dispatch(
        a_u_unit,
        w_const_unit,
        w_th_unit,
        a_u_norms,
        f_u,
        g_u,
        inactive_ids,
        m_ineq,
        n_red,
        p_eff,
        amp,
        u_mag,
        opts.comp,
        opts.box_filter,
        a_rows,
        b_rhs,
        row_err_norm,
        opts.raw_grad_norm,
        CpuTier::active(),
    )
}

pub(crate) fn ray_shoot_f64_scalar(
    hs: &HalfspaceSoA<f64>,
    origin: &[f64],
    dir: &[f64],
    skip_mask: Option<&[u8]>,
    eps_dir: f64,
) -> RayShootResult {
    let q = hs.q;
    let q_pad = hs.q_pad;
    let p = hs.p;
    let mut hit_idx = None;
    let mut t_min = f64::INFINITY;
    let mut second_idx = None;
    let mut t_second = f64::INFINITY;
    for i in 0..q {
        if hs.active_mask[i] == 0 {
            continue;
        }
        if let Some(skip) = skip_mask {
            if skip[i] != 0 {
                continue;
            }
        }
        let mut ad = 0.0f64;
        let mut ao = 0.0f64;
        for j in 0..p {
            let aij = hs.a_cols[j * q_pad + i];
            ad = fmadd(aij, dir[j], ad);
            ao = fmadd(aij, origin[j], ao);
        }
        if ad <= eps_dir {
            continue;
        }
        let t = (hs.b[i] - ao) / ad;
        if t < t_min {
            second_idx = hit_idx;
            t_second = t_min;
            hit_idx = Some(i);
            t_min = t;
        } else if t < t_second {
            second_idx = Some(i);
            t_second = t;
        }
    }
    RayShootResult {
        hit_idx,
        t_min,
        second_idx,
        t_second,
    }
}

#[inline]
fn ray_shoot_f64_dispatch(
    hs: &HalfspaceSoA<f64>,
    origin: &[f64],
    dir: &[f64],
    skip_mask: Option<&[u8]>,
    eps_dir: f64,
    tier: CpuTier,
) -> RayShootResult {
    assert!(origin.len() >= hs.p, "ray_shoot_f64 origin len < p");
    assert!(dir.len() >= hs.p, "ray_shoot_f64 dir len < p");
    if let Some(skip) = skip_mask {
        assert!(skip.len() >= hs.q, "ray_shoot_f64 skip_mask len < q");
    }
    hs.assert_layout_bounds();
    hs.debug_assert_padding_invariants();

    match tier {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuTier::Avx512 => unsafe {
            simd_x86::ray_shoot_f64_avx512(hs, origin, dir, skip_mask, eps_dir)
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuTier::Avx2Fma => unsafe {
            simd_x86::ray_shoot_f64_avx2(hs, origin, dir, skip_mask, eps_dir)
        },
        #[cfg(target_arch = "aarch64")]
        CpuTier::Neon => unsafe {
            simd_neon::ray_shoot_f64_neon(hs, origin, dir, skip_mask, eps_dir)
        },
        _ => ray_shoot_f64_scalar(hs, origin, dir, skip_mask, eps_dir),
    }
}

/// Batch forward ray-shooting: `min { (b_i - a_i^T origin) / (a_i^T dir) : a_i^T dir > eps_dir }`.
#[inline]
pub fn ray_shoot_f64(
    hs: &HalfspaceSoA<f64>,
    origin: &[f64],
    dir: &[f64],
    skip_mask: Option<&[u8]>,
    eps_dir: f64,
) -> RayShootResult {
    ray_shoot_f64_dispatch(hs, origin, dir, skip_mask, eps_dir, CpuTier::active())
}

/// Explicit-tier variant of [`ray_shoot_f64`] (clamped safely to [`CpuTier::native`]).
#[inline]
pub fn ray_shoot_f64_with_tier(
    hs: &HalfspaceSoA<f64>,
    origin: &[f64],
    dir: &[f64],
    skip_mask: Option<&[u8]>,
    eps_dir: f64,
    tier: CpuTier,
) -> RayShootResult {
    ray_shoot_f64_dispatch(
        hs,
        origin,
        dir,
        skip_mask,
        eps_dir,
        CpuTier::clamp_to_native(tier, CpuTier::native()),
    )
}

#[cfg(test)]
mod tests_simd_kernels {
    use super::*;

    struct Rng64(u64);

    impl Rng64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_f64(&mut self) -> f64 {
            let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            2.0 * u - 1.0
        }
    }

    fn active_simd_tiers() -> Vec<CpuTier> {
        match CpuTier::native() {
            CpuTier::Avx512 => vec![CpuTier::Avx2Fma, CpuTier::Avx512],
            CpuTier::Avx2Fma => vec![CpuTier::Avx2Fma],
            CpuTier::Neon => vec![CpuTier::Neon],
            CpuTier::Scalar => Vec::new(),
        }
    }

    fn approx_eq_f64(a: f64, b: f64, tol: f64) -> bool {
        if a.is_nan() && b.is_nan() {
            return true;
        }
        if a == b {
            return true;
        }
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    fn assert_ray_eq(got: RayShootResult, exp: RayShootResult, ctx: &str) {
        assert_eq!(got.hit_idx, exp.hit_idx, "hit_idx mismatch: {ctx}");
        assert_eq!(got.second_idx, exp.second_idx, "second_idx mismatch: {ctx}");
        assert!(
            approx_eq_f64(got.t_min, exp.t_min, 1e-13),
            "t_min mismatch ({} vs {}): {ctx}",
            got.t_min,
            exp.t_min
        );
        assert!(
            approx_eq_f64(got.t_second, exp.t_second, 1e-13),
            "t_second mismatch ({} vs {}): {ctx}",
            got.t_second,
            exp.t_second
        );
    }

    #[test]
    fn ray_shoot_f64_active_tiers_match_scalar() {
        let tiers = active_simd_tiers();
        let mut rng = Rng64(0x9e37_79b9_7f4a_7c15);
        for &p in &[2usize, 4, 7, 8, 12, 20] {
            for &q in &[0usize, 1, 3, 4, 7, 8, 9, 15, 17, 33] {
                let mut a = vec![0.0f64; q * p];
                let mut b = vec![0.0f64; q];
                for i in 0..q {
                    for j in 0..p {
                        a[i * p + j] = rng.next_f64();
                    }
                    // Space rhs values to avoid near-ties across FMA vs non-FMA rounding.
                    b[i] = 1.5 + 0.37 * (i as f64) + 0.1 * rng.next_f64();
                }
                let origin: Vec<f64> = (0..p).map(|_| 0.25 * rng.next_f64()).collect();
                let dir: Vec<f64> = (0..p).map(|_| rng.next_f64()).collect();

                let mut hs = HalfspaceSoA::<f64>::from_row_major(&a, &b, q, p);
                // Mix active blocks (including full 8-row disabled gaps to exercise block-skip paths).
                for i in 0..q {
                    if (8..16).contains(&i) || i % 7 == 3 {
                        hs.active_mask[i] = 0;
                    }
                }
                let skip: Vec<u8> = (0..q).map(|i| u8::from(i % 5 == 2)).collect();
                for skip_opt in [None, Some(skip.as_slice())] {
                    let ref_res = ray_shoot_f64_with_tier(
                        &hs,
                        &origin,
                        &dir,
                        skip_opt,
                        1e-12,
                        CpuTier::Scalar,
                    );
                    for &tier in &tiers {
                        let got =
                            ray_shoot_f64_with_tier(&hs, &origin, &dir, skip_opt, 1e-12, tier);
                        assert_ray_eq(
                            got,
                            ref_res,
                            &format!("tier={tier} p={p} q={q} skip={}", skip_opt.is_some()),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ray_shoot_f64_edge_slopes_masks_and_nan_match_scalar() {
        let tiers = active_simd_tiers();
        for &p in &[2usize, 4, 8, 12] {
            let q = 18usize;
            let mut a = vec![0.0f64; q * p];
            let mut b = vec![0.0f64; q];
            let mut origin = vec![0.0f64; p];
            let mut dir = vec![0.0f64; p];
            origin[0] = 0.1;
            dir[0] = 1.0;

            // Row 0: zero direction (skip)
            b[0] = 0.01;
            // Row 1: negative direction (skip)
            a[p] = -2.0;
            b[1] = -0.5;
            // Row 2: positive below eps_dir = 1e-12 (skip)
            a[2 * p] = 0.5e-12;
            b[2] = 1e-15;
            // Row 3: near-zero positive above eps_dir (hit, large t ~ 2e6)
            a[3 * p] = 2.0e-12;
            b[3] = 4.0e-6;
            // Row 4: extreme large slope (hit, tiny t = 0.05)
            a[4 * p] = 1.0e9;
            b[4] = 1.5e8;
            // Row 5: NaN in `a_cols` (must be ignored identically to scalar)
            a[5 * p] = f64::NAN;
            b[5] = 0.5;
            // Row 6: NaN in `b` (must be ignored identically to scalar)
            a[6 * p] = 1.0;
            b[6] = f64::NAN;
            // Row 7: +Inf in `b` (t = +Inf, ignored)
            a[7 * p] = 1.0;
            b[7] = f64::INFINITY;
            // Rows 8..16: all masked out (8-byte zero chunk), including a poisoned NaN row
            a[9 * p] = f64::NAN;
            b[9] = f64::NAN;
            // Row 16: normal second hit (t = 0.5)
            a[16 * p] = 4.0;
            b[16] = 2.4;
            // Row 17: normal third hit (t = 0.8)
            a[17 * p] = 2.0;
            b[17] = 1.8;

            let mut hs = HalfspaceSoA::<f64>::from_row_major(&a, &b, q, p);
            for i in 8..16 {
                hs.active_mask[i] = 0;
            }
            let ref_res = ray_shoot_f64_with_tier(&hs, &origin, &dir, None, 1e-12, CpuTier::Scalar);
            assert_eq!(ref_res.hit_idx, Some(4));
            assert_eq!(ref_res.second_idx, Some(16));
            for &tier in &tiers {
                let got = ray_shoot_f64_with_tier(&hs, &origin, &dir, None, 1e-12, tier);
                assert_ray_eq(got, ref_res, &format!("edge tier={tier} p={p}"));
            }

            // All-negative directions -> no hit.
            let neg_dir = vec![-1.0f64; p];
            let mut a_pos = vec![0.0f64; q * p];
            for i in 0..q {
                a_pos[i * p] = 1.0;
            }
            let hs_none = HalfspaceSoA::<f64>::from_row_major(&a_pos, &b, q, p);
            let ref_none =
                ray_shoot_f64_with_tier(&hs_none, &origin, &neg_dir, None, 1e-12, CpuTier::Scalar);
            assert_eq!(ref_none.hit_idx, None);
            assert_eq!(ref_none.second_idx, None);
            assert!(ref_none.t_min.is_infinite() && ref_none.t_min.is_sign_positive());
            for &tier in &tiers {
                let got = ray_shoot_f64_with_tier(&hs_none, &origin, &neg_dir, None, 1e-12, tier);
                assert_ray_eq(got, ref_none, &format!("all-neg tier={tier} p={p}"));
            }
        }
    }

    struct KktOut {
        all_ok: bool,
        a_rows: Vec<f64>,
        b_rhs: Vec<f64>,
        row_err_norm: Vec<f64>,
        raw_grad_norm: Option<Vec<f64>>,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_kkt_tier(
        a_u_unit: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        a_u_norms: &[f64],
        f_u: &[f64],
        g_u: &[f64],
        is_active: &[bool],
        m_ineq: usize,
        n_red: usize,
        p_eff: usize,
        amp: f64,
        u_mag: f64,
        comp: Option<ComponentwiseRowErr<'_>>,
        with_norms: bool,
        prefix_rows: usize,
        tier: CpuTier,
    ) -> KktOut {
        let mut a_rows = vec![0.25f64; prefix_rows * p_eff];
        let mut b_rhs = vec![0.5f64; prefix_rows];
        let mut row_err_norm = vec![0.125f64; prefix_rows];
        let mut raw_gn = with_norms.then(|| vec![1.0f64; prefix_rows]);
        let mut inactive_ids: Vec<usize> = (0..m_ineq).filter(|&i| !is_active[i]).collect();
        let all_ok = match build_kkt_rows_f64_for_ids_dispatch(
            a_u_unit,
            w_const_unit,
            w_th_unit,
            a_u_norms,
            f_u,
            g_u,
            &mut inactive_ids,
            m_ineq,
            n_red,
            p_eff,
            amp,
            u_mag,
            comp,
            None,
            &mut a_rows,
            &mut b_rhs,
            &mut row_err_norm,
            raw_gn.as_mut(),
            CpuTier::clamp_to_native(tier, CpuTier::native()),
        ) {
            KktBatchOutcome::Ok {
                all_nonzero_finite, ..
            } => all_nonzero_finite,
            KktBatchOutcome::BoxInfeasible { .. } => unreachable!(),
        };
        KktOut {
            all_ok,
            a_rows,
            b_rhs,
            row_err_norm,
            raw_grad_norm: raw_gn,
        }
    }

    fn assert_kkt_eq(got: &KktOut, exp: &KktOut, tol: f64, ctx: &str) {
        assert_eq!(got.all_ok, exp.all_ok, "all_ok mismatch: {ctx}");
        assert_eq!(got.a_rows.len(), exp.a_rows.len(), "a_rows len: {ctx}");
        assert_eq!(got.b_rhs.len(), exp.b_rhs.len(), "b_rhs len: {ctx}");
        assert_eq!(
            got.row_err_norm.len(),
            exp.row_err_norm.len(),
            "row_err_norm len: {ctx}"
        );
        for (k, (&g, &e)) in got.a_rows.iter().zip(exp.a_rows.iter()).enumerate() {
            assert!(
                approx_eq_f64(g, e, tol),
                "a_rows[{k}] mismatch ({g} vs {e}): {ctx}"
            );
        }
        for (k, (&g, &e)) in got.b_rhs.iter().zip(exp.b_rhs.iter()).enumerate() {
            assert!(
                approx_eq_f64(g, e, tol),
                "b_rhs[{k}] mismatch ({g} vs {e}): {ctx}"
            );
        }
        for (k, (&g, &e)) in got
            .row_err_norm
            .iter()
            .zip(exp.row_err_norm.iter())
            .enumerate()
        {
            assert!(
                approx_eq_f64(g, e, tol),
                "row_err_norm[{k}] mismatch ({g} vs {e}): {ctx}"
            );
        }
        match (&got.raw_grad_norm, &exp.raw_grad_norm) {
            (Some(gg), Some(ee)) => {
                assert_eq!(gg.len(), ee.len(), "raw_grad_norm len: {ctx}");
                for (k, (&g, &e)) in gg.iter().zip(ee.iter()).enumerate() {
                    assert!(
                        approx_eq_f64(g, e, tol),
                        "raw_grad_norm[{k}] mismatch ({g} vs {e}): {ctx}"
                    );
                }
            }
            (None, None) => {}
            _ => panic!("raw_grad_norm presence mismatch: {ctx}"),
        }
    }

    #[test]
    fn build_kkt_rows_f64_batch_active_tiers_match_scalar() {
        let tiers = active_simd_tiers();
        let mut rng = Rng64(0x1234_5678_9abc_def1);
        for &p_eff in &[2usize, 4, 5, 8, 9, 13, 20, 67] {
            for &n_red in &[0usize, 1, 5, 9] {
                let m_ineq = 15usize;
                let mut a_u_unit = vec![0.0f64; m_ineq * n_red];
                let mut w_const_unit = vec![0.0f64; m_ineq];
                let mut w_th_unit = vec![0.0f64; m_ineq * p_eff];
                let mut a_u_norms = vec![1.0f64; m_ineq];
                let mut f_u = vec![0.0f64; n_red * p_eff];
                let mut g_u = vec![0.0f64; n_red];
                let mut is_active = vec![false; m_ineq];
                let mut w_input_scale = vec![0.0f64; m_ineq];
                let mut err_u_tot = vec![0.0f64; n_red];
                let mut u_box_mag = vec![0.0f64; n_red];

                for j in 0..n_red {
                    g_u[j] = rng.next_f64() * 2.0;
                    err_u_tot[j] = 1e-12 * (1.0 + rng.next_f64().abs());
                    u_box_mag[j] = 3.0 + rng.next_f64().abs();
                    for t in 0..p_eff {
                        // Large column scaling spread (high condition number ~1e7).
                        let col_scale = if t == 0 {
                            1.0e5
                        } else if t == p_eff - 1 {
                            1.0e-2
                        } else {
                            1.0
                        };
                        f_u[j * p_eff + t] = rng.next_f64() * col_scale;
                    }
                }
                for i in 0..m_ineq {
                    is_active[i] = i % 5 == 0;
                    w_const_unit[i] = rng.next_f64() * 5.0;
                    w_input_scale[i] = 1.0 + rng.next_f64().abs();
                    if i == 3 {
                        // Explicit zero row (`norm == 0`) exercises degenerate branch.
                        a_u_norms[i] = 0.0;
                        continue;
                    }
                    for j in 0..n_red {
                        // Leave sparse zeros to exercise `aij == 0.0` paths.
                        a_u_unit[i * n_red + j] = if (i + j) % 4 == 0 {
                            0.0
                        } else {
                            rng.next_f64()
                        };
                    }
                    for t in 0..p_eff {
                        w_th_unit[i * p_eff + t] = rng.next_f64();
                    }
                }

                let ce = ComponentwiseRowErr {
                    w_input_scale: &w_input_scale,
                    err_u_tot: &err_u_tot,
                    u_box_mag: &u_box_mag,
                    c_w: 1e-13,
                    c_self: 2e-14,
                    dense_u_err: 5e-13,
                };
                for comp_opt in [None, Some(ce)] {
                    for with_norms in [false, true] {
                        let prefix = if with_norms { 2 } else { 0 };
                        let ref_out = run_kkt_tier(
                            &a_u_unit,
                            &w_const_unit,
                            &w_th_unit,
                            &a_u_norms,
                            &f_u,
                            &g_u,
                            &is_active,
                            m_ineq,
                            n_red,
                            p_eff,
                            1e-12,
                            4.0,
                            comp_opt,
                            with_norms,
                            prefix,
                            CpuTier::Scalar,
                        );
                        assert!(!ref_out.all_ok, "row 3 zero row must set all_ok=false");
                        for &tier in &tiers {
                            let got = run_kkt_tier(
                                &a_u_unit,
                                &w_const_unit,
                                &w_th_unit,
                                &a_u_norms,
                                &f_u,
                                &g_u,
                                &is_active,
                                m_ineq,
                                n_red,
                                p_eff,
                                1e-12,
                                4.0,
                                comp_opt,
                                with_norms,
                                prefix,
                                tier,
                            );
                            assert_kkt_eq(
                                &got,
                                &ref_out,
                                1e-13,
                                &format!(
                                    "tier={tier} p_eff={p_eff} n_red={n_red} comp={} norms={with_norms}",
                                    comp_opt.is_some()
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn build_kkt_rows_f64_batch_nan_and_inf_protection_matches_scalar() {
        let tiers = active_simd_tiers();
        for &p_eff in &[2usize, 4, 5, 8, 9, 13, 20] {
            let n_red = 4usize;
            let m_ineq = 10usize;
            let base_au: Vec<f64> = (0..m_ineq * n_red)
                .map(|k| ((k % 7) as f64 - 3.0) * 0.25)
                .collect();
            let base_wc: Vec<f64> = (0..m_ineq).map(|i| 1.0 + 0.2 * (i as f64)).collect();
            let base_wt: Vec<f64> = (0..m_ineq * p_eff)
                .map(|k| 0.3 + ((k % 5) as f64) * 0.1)
                .collect();
            let a_u_norms = vec![1.0f64; m_ineq];
            let base_fu: Vec<f64> = (0..n_red * p_eff)
                .map(|k| 0.5 + ((k % 9) as f64) * 0.15)
                .collect();
            let g_u = vec![0.4, -0.3, 0.2, 0.1];
            let is_active = vec![
                true, false, false, false, false, false, false, false, false, true,
            ];
            let w_input_scale = vec![1.5f64; m_ineq];
            let err_u_tot = vec![1e-12; n_red];
            let u_box_mag = vec![2.0; n_red];
            let ce = ComponentwiseRowErr {
                w_input_scale: &w_input_scale,
                err_u_tot: &err_u_tot,
                u_box_mag: &u_box_mag,
                c_w: 1e-13,
                c_self: 1e-14,
                dense_u_err: 1e-13,
            };

            // 0: NaN in w_th_unit (inactive), 1: NaN in w_const_unit (inactive),
            // 2: NaN in a_u_unit (inactive), 3: +Inf in a_u_unit (inactive),
            // 4: NaN in f_u with aij == 0.0 on row 2, 5: NaN in active row 0 only (must succeed).
            for case in 0..6 {
                let mut au = base_au.clone();
                let mut wc = base_wc.clone();
                let mut wt = base_wt.clone();
                let mut fu = base_fu.clone();
                match case {
                    0 => wt[2 * p_eff + (p_eff - 1)] = f64::NAN,
                    1 => wc[3] = f64::NAN,
                    2 => au[4 * n_red + 1] = f64::NAN,
                    3 => au[5 * n_red + 2] = f64::INFINITY,
                    4 => {
                        for j in 0..n_red {
                            au[2 * n_red + j] = 0.0;
                        }
                        fu[p_eff] = f64::NAN;
                    }
                    5 => {
                        wt[0] = f64::NAN;
                        wc[0] = f64::NAN;
                        au[0] = f64::NAN;
                    }
                    _ => unreachable!(),
                }
                for comp_opt in [None, Some(ce)] {
                    let ref_out = run_kkt_tier(
                        &au,
                        &wc,
                        &wt,
                        &a_u_norms,
                        &fu,
                        &g_u,
                        &is_active,
                        m_ineq,
                        n_red,
                        p_eff,
                        1e-12,
                        3.0,
                        comp_opt,
                        true,
                        0,
                        CpuTier::Scalar,
                    );
                    if case == 5 {
                        assert!(ref_out.all_ok, "active-row NaN must be ignored");
                    } else {
                        assert!(
                            !ref_out.all_ok,
                            "inactive-row NaN/Inf case={case} must fail"
                        );
                        if case == 4 {
                            assert!(
                                ref_out.row_err_norm[1].is_finite(),
                                "aij==0.0 row must stay finite despite NaN in f_u"
                            );
                        }
                    }
                    for &tier in &tiers {
                        let got = run_kkt_tier(
                            &au, &wc, &wt, &a_u_norms, &fu, &g_u, &is_active, m_ineq, n_red, p_eff,
                            1e-12, 3.0, comp_opt, true, 0, tier,
                        );
                        assert_kkt_eq(
                            &got,
                            &ref_out,
                            1e-13,
                            &format!(
                                "nan case={case} tier={tier} p_eff={p_eff} comp={}",
                                comp_opt.is_some()
                            ),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn f32_price_and_certified_ray_tiers_guard_nan_and_match_scalar() {
        let tiers = active_simd_tiers();
        let mut rng = Rng64(0xdead_beef_cafe_1234);
        let p = 7usize;
        let q = 21usize;
        let mut a = vec![0.0f32; q * p];
        let mut b = vec![0.0f32; q];
        let mut inv_s = vec![0.0f32; q];
        for i in 0..q {
            for j in 0..p {
                a[i * p + j] = rng.next_f64() as f32;
            }
            b[i] = rng.next_f64() as f32;
            inv_s[i] = 0.25 + 0.05 * (i as f32);
        }
        // Make row 11 clearly dominant for certified ray shooting.
        for j in 0..p {
            a[11 * p + j] = 0.0;
        }
        a[11 * p] = 1.0;
        inv_s[11] = 20.0;
        let x: Vec<f32> = (0..p).map(|_| rng.next_f64() as f32).collect();
        let mut d = vec![0.0f32; p];
        d[0] = 1.0;
        let skip = vec![0u8; q];

        let mut soa = HalfspaceSoA::<f32>::from_row_major(&a, &b, q, p);
        for i in 4..8 {
            soa.active_mask[i] = 0;
        }
        let ref_price = price_max_f32_with_tier(&soa, &x, CpuTier::Scalar);
        let ref_cert =
            ray_shoot_certified_f32_with_tier(&soa, &inv_s, &d, 1.0, &skip, CpuTier::Scalar);
        assert!(ref_cert.certified);
        assert_eq!(ref_cert.best_row, 11);

        for &tier in &tiers {
            let p_got = price_max_f32_with_tier(&soa, &x, tier);
            assert_eq!(p_got.0, ref_price.0, "price_max idx tier={tier}");
            assert!(
                (p_got.1 - ref_price.1).abs() <= 1e-5 * (1.0 + ref_price.1.abs()),
                "price_max val tier={tier}"
            );
            let c_got = ray_shoot_certified_f32_with_tier(&soa, &inv_s, &d, 1.0, &skip, tier);
            assert_eq!(c_got.certified, ref_cert.certified);
            assert_eq!(c_got.best_row, ref_cert.best_row);
        }

        // Poison an active row (main block and tail block) with NaN / -Inf: must NEVER false-certify.
        for &poison_idx in &[2usize, q - 1] {
            let mut inv_nan = inv_s.clone();
            inv_nan[poison_idx] = f32::NAN;
            for &tier in &tiers {
                let c_got = ray_shoot_certified_f32_with_tier(&soa, &inv_nan, &d, 1.0, &skip, tier);
                assert!(
                    !c_got.certified,
                    "NaN inv_s[{poison_idx}] must never certify on tier={tier}"
                );
            }
        }
        let mut a_inf = a.clone();
        a_inf[3 * p] = f32::NEG_INFINITY;
        let soa_inf = HalfspaceSoA::<f32>::from_row_major(&a_inf, &b, q, p);
        for &tier in &tiers {
            let c_got = ray_shoot_certified_f32_with_tier(&soa_inf, &inv_s, &d, 1.0, &skip, tier);
            assert!(
                !c_got.certified,
                "-Inf a_cols must never certify on tier={tier}"
            );
        }
    }

    #[test]
    fn test_build_kkt_2x12_and_wide_avx2_parity() {
        let mut rng = Rng64(0x6B21_2026_CAFE_BEEF);
        let tiers = active_simd_tiers();
        for &p_eff in &[9usize, 10, 11, 12, 13, 14, 15, 16, 25] {
            let n_red = 13usize;
            let m_ineq = 37usize;
            let mut a_u_unit = vec![0.0f64; m_ineq * n_red];
            let mut a_u_norms = vec![1.0f64; m_ineq];
            for i in 0..m_ineq {
                let mut sq = 0.0f64;
                for j in 0..n_red {
                    let v = rng.next_f64();
                    a_u_unit[i * n_red + j] = v;
                    sq += v * v;
                }
                let inv = 1.0 / sq.sqrt();
                for j in 0..n_red {
                    a_u_unit[i * n_red + j] *= inv;
                }
                if i == 11 {
                    a_u_unit[i * n_red..(i + 1) * n_red].fill(0.0);
                    a_u_norms[i] = 0.0;
                }
            }
            let mut w_const_unit: Vec<f64> = (0..m_ineq).map(|_| rng.next_f64()).collect();
            let mut w_th_unit: Vec<f64> = (0..m_ineq * p_eff).map(|_| rng.next_f64()).collect();
            // Force some skippable rows (`b >> ||a||_1`) and one zero-grad degenerate row (11).
            w_const_unit[3] = 200.0;
            w_const_unit[17] = 250.0;
            w_const_unit[29] = 300.0;
            w_th_unit[11 * p_eff..(11 + 1) * p_eff].fill(0.0);
            w_const_unit[11] = 1.5;

            let f_u: Vec<f64> = (0..n_red * p_eff).map(|_| rng.next_f64()).collect();
            let g_u: Vec<f64> = (0..n_red).map(|_| rng.next_f64()).collect();
            let w_th_unit_l1: Vec<f64> = (0..m_ineq)
                .map(|i| {
                    w_th_unit[i * p_eff..(i + 1) * p_eff]
                        .iter()
                        .map(|v| v.abs())
                        .sum()
                })
                .collect();
            let w_th_norms: Vec<f64> = (0..m_ineq)
                .map(|i| {
                    w_th_unit[i * p_eff..(i + 1) * p_eff]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let col2_ub = {
                let mut sum = 0.0f64;
                for t in 0..p_eff {
                    let mut sq = 0.0f64;
                    for j in 0..n_red {
                        let v = f_u[j * p_eff + t];
                        sq += v * v;
                    }
                    sum += sq.sqrt();
                }
                sum * 1.00001
            };
            let g_u_ub = g_u.iter().map(|v| v * v).sum::<f64>().sqrt() * 1.00001;
            let bf = BoxFilterParams {
                w_th_unit_l1: &w_th_unit_l1,
                w_th_norms: &w_th_norms,
                col2_ub,
                g_u_ub,
                a1_round_fac: 1.0 + 1e-12,
                b_round_fac: 1e-13,
                p_sqrt: (p_eff as f64).sqrt(),
                box_pad: 1.0 + 2e-6,
                box_tol: 1e-9,
                post_err_eps: ((n_red + p_eff + 8) as f64) * f64::EPSILON,
            };
            let w_in_scale = vec![2.5f64; m_ineq];
            let err_u_tot = vec![1e-12f64; n_red];
            let u_box_mag = vec![3.0f64; n_red];
            let comp_val = ComponentwiseRowErr {
                w_input_scale: &w_in_scale,
                err_u_tot: &err_u_tot,
                u_box_mag: &u_box_mag,
                c_w: 1e-13,
                c_self: 1e-13,
                dense_u_err: 1e-13,
            };
            let base_ids: Vec<usize> = (0..m_ineq).filter(|&i| i % 7 != 0).collect();

            for &use_comp in &[false, true] {
                for &use_box in &[false, true] {
                    let c_opt = use_comp.then_some(comp_val);
                    let b_opt = use_box.then_some(&bf);
                    let mut ids_sc = base_ids.clone();
                    let (mut a_sc, mut b_sc, mut e_sc, mut g_sc) =
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    let out_sc = build_kkt_rows_f64_for_ids_dispatch(
                        &a_u_unit,
                        &w_const_unit,
                        &w_th_unit,
                        &a_u_norms,
                        &f_u,
                        &g_u,
                        &mut ids_sc,
                        m_ineq,
                        n_red,
                        p_eff,
                        1e-12,
                        10.0,
                        c_opt,
                        b_opt,
                        &mut a_sc,
                        &mut b_sc,
                        &mut e_sc,
                        Some(&mut g_sc),
                        CpuTier::Scalar,
                    );
                    for &tier in &tiers {
                        let mut ids_t = base_ids.clone();
                        let (mut a_t, mut b_t, mut e_t, mut g_t) =
                            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                        let out_t = build_kkt_rows_f64_for_ids_dispatch(
                            &a_u_unit,
                            &w_const_unit,
                            &w_th_unit,
                            &a_u_norms,
                            &f_u,
                            &g_u,
                            &mut ids_t,
                            m_ineq,
                            n_red,
                            p_eff,
                            1e-12,
                            10.0,
                            c_opt,
                            b_opt,
                            &mut a_t,
                            &mut b_t,
                            &mut e_t,
                            Some(&mut g_t),
                            tier,
                        );
                        assert_eq!(
                            out_t, out_sc,
                            "outcome mismatch p={p_eff} comp={use_comp} box={use_box} tier={tier}"
                        );
                        assert_eq!(
                            ids_t, ids_sc,
                            "ids mismatch p={p_eff} comp={use_comp} box={use_box} tier={tier}"
                        );
                        assert_eq!(a_t.len(), a_sc.len());
                        assert_eq!(b_t.len(), b_sc.len());
                        assert_eq!(e_t.len(), e_sc.len());
                        assert_eq!(g_t.len(), g_sc.len());
                        for k in 0..a_sc.len() {
                            assert!(
                                (a_t[k] - a_sc[k]).abs() <= 1e-12 * (1.0 + a_sc[k].abs()),
                                "a mismatch p={p_eff} k={k}"
                            );
                        }
                        for k in 0..b_sc.len() {
                            assert!(
                                (b_t[k] - b_sc[k]).abs() <= 1e-12 * (1.0 + b_sc[k].abs()),
                                "b mismatch p={p_eff} k={k}"
                            );
                            assert!(
                                (e_t[k] - e_sc[k]).abs() <= 1e-12 * (1.0 + e_sc[k].abs()),
                                "e mismatch p={p_eff} k={k}"
                            );
                            assert!(
                                (g_t[k] - g_sc[k]).abs() <= 1e-12 * (1.0 + g_sc[k].abs()),
                                "g mismatch p={p_eff} k={k}"
                            );
                        }
                    }
                }
            }

            // BoxInfeasible early exit must leave pre-existing output prefixes intact with zero corrupt length.
            let mut wc_inf = w_const_unit.clone();
            wc_inf[19] = -500.0;
            for &tier in &tiers {
                let mut ids_t = base_ids.clone();
                let mut a_t = vec![42.0; p_eff];
                let mut b_t = vec![7.0];
                let mut e_t = vec![1e-9];
                let mut g_t = vec![1.0];
                let out_inf = build_kkt_rows_f64_for_ids_dispatch(
                    &a_u_unit,
                    &wc_inf,
                    &w_th_unit,
                    &a_u_norms,
                    &f_u,
                    &g_u,
                    &mut ids_t,
                    m_ineq,
                    n_red,
                    p_eff,
                    1e-12,
                    10.0,
                    None,
                    Some(&bf),
                    &mut a_t,
                    &mut b_t,
                    &mut e_t,
                    Some(&mut g_t),
                    tier,
                );
                assert!(matches!(
                    out_inf,
                    KktBatchOutcome::BoxInfeasible { row_idx: 19, .. }
                ));
                assert!(ids_t.is_empty());
                assert_eq!(a_t.len(), p_eff);
                assert_eq!(b_t.len(), 1);
                assert_eq!(e_t.len(), 1);
                assert_eq!(g_t.len(), 1);
            }
        }
    }
}
