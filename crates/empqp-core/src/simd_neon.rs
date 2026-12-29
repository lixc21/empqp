//! Runtime-gated `aarch64` NEON constraint-batch SIMD kernels (`CpuTier::Neon`).
//!
//! # Architectural Boundary
//! Implements 4-wide `float32x4_t` and 2-wide `float64x2_t` NEON inner loops invoked via runtime
//! [`crate::cpu::CpuTier`] dispatch from [`crate::simd`]. Operates over 16-lane-padded
//! [`HalfspaceSoA`] buffers whose inactive tail lanes carry `active_mask = 0` and finite zeros.
//!
//! # Primary Entry Points
//! - `price_max_f32_neon`: 4-wide `f32` maximum-violation pricing `max_i (a_i^T x - b_i)`.
//! - `ray_shoot_certified_f32_neon`: Interval-certified 4-wide `f32` reciprocal ray test with
//!   NaN-trapping early-skip matching x86 `_CMP_NLE_UQ` semantics.
//! - `ray_shoot_f64_neon`: 2-wide `f64` forward ray intersection over [`HalfspaceSoA<f64>`].
//! - `build_kkt_rows_f64_batch_neon`: Register-tiled `4x4` (`1 <= p_eff <= 4`) and 2-wide (`p_eff >= 5`)
//!   `f64` inactive-row KKT matrix-matrix assembly.

use core::arch::aarch64::*;

use crate::simd::{
    box_post_axpy_check, box_pre_axpy_check, eval_kkt_row_err, finalize_ray_cert, pack_f_u_stride,
    BoxFilterParams, ComponentwiseRowErr, HalfspaceSoA, KktBatchOutcome, RayCertF32,
    RayShootResult,
};

const U32_UNIT: f32 = 0.5 * f32::EPSILON;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn hw_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    vgetq_lane_f64::<0>(vfmaq_f64(vdupq_n_f64(c), vdupq_n_f64(a), vdupq_n_f64(b)))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot4_f32_neon(
    a: *const f32,
    q_pad: usize,
    base: usize,
    p: usize,
    x: &[f32],
) -> float32x4_t {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut j = 0usize;
    while j + 4 <= p {
        s0 = vfmaq_n_f32(s0, vld1q_f32(a.add(j * q_pad + base)), *x.get_unchecked(j));
        s1 = vfmaq_n_f32(
            s1,
            vld1q_f32(a.add((j + 1) * q_pad + base)),
            *x.get_unchecked(j + 1),
        );
        s0 = vfmaq_n_f32(
            s0,
            vld1q_f32(a.add((j + 2) * q_pad + base)),
            *x.get_unchecked(j + 2),
        );
        s1 = vfmaq_n_f32(
            s1,
            vld1q_f32(a.add((j + 3) * q_pad + base)),
            *x.get_unchecked(j + 3),
        );
        j += 4;
    }
    s0 = vaddq_f32(s0, s1);
    while j < p {
        s0 = vfmaq_n_f32(s0, vld1q_f32(a.add(j * q_pad + base)), *x.get_unchecked(j));
        j += 1;
    }
    s0
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn price_max_f32_neon(soa: &HalfspaceSoA<f32>, x: &[f32]) -> (usize, f32) {
    let q = soa.q;
    let q_pad = soa.q_pad;
    let p = soa.p;
    if q == 0 {
        return (usize::MAX, f32::NEG_INFINITY);
    }
    let a_ptr = soa.a_cols.as_ptr();
    let b_ptr = soa.b.as_ptr();
    let m_ptr = soa.active_mask.as_ptr();
    let mut best_idx = usize::MAX;
    let mut best_val = f32::NEG_INFINITY;
    let mut v_best = vdupq_n_f32(best_val);
    let mut tmp = [0.0f32; 4];
    let mut base = 0usize;

    while base < q {
        if (m_ptr.add(base) as *const u32).read_unaligned() != 0 {
            let v = vsubq_f32(
                dot4_f32_neon(a_ptr, q_pad, base, p, x),
                vld1q_f32(b_ptr.add(base)),
            );
            if vmaxvq_u32(vcgtq_f32(v, v_best)) != 0 {
                vst1q_f32(tmp.as_mut_ptr(), v);
                for l in 0..(q - base).min(4) {
                    let idx = base + l;
                    if *m_ptr.add(idx) != 0 && tmp[l] > best_val {
                        best_val = tmp[l];
                        best_idx = idx;
                    }
                }
                v_best = vdupq_n_f32(best_val);
            }
        }
        base += 4;
    }
    (best_idx, best_val)
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn ray_shoot_certified_f32_neon(
    soa: &HalfspaceSoA<f32>,
    inv_s: &[f32],
    d: &[f32],
    d_norm: f32,
    skip_mask: &[u8],
) -> RayCertF32 {
    let q = soa.q;
    let q_pad = soa.q_pad;
    let p = soa.p;
    if q == 0 || !d_norm.is_finite() || d_norm <= 0.0 {
        return RayCertF32::uncertified();
    }
    let v_err = vdupq_n_f32(((p + 4) as f32) * f32::EPSILON * d_norm);
    let v_zero = vdupq_n_f32(0.0);
    let v_lo_g = vdupq_n_f32(1.0 - 4.0 * U32_UNIT);
    let v_hi_g = vdupq_n_f32(1.0 + 4.0 * U32_UNIT);
    let a_ptr = soa.a_cols.as_ptr();
    let act_ptr = soa.active_mask.as_ptr();
    let inv_ptr = inv_s.as_ptr();
    let skip_ptr = skip_mask.as_ptr();

    let mut best_row = usize::MAX;
    let mut best_u_lo = 0.0f32;
    let mut hi1_row = usize::MAX;
    let mut hi1_val = 0.0f32;
    let mut hi2_val = 0.0f32;
    let mut v_best_lo = v_zero;
    let mut v_hi2 = v_zero;
    let mut buf_lo = [0.0f32; 4];
    let mut buf_hi = [0.0f32; 4];
    let mut base = 0usize;

    while base < q {
        if (act_ptr.add(base) as *const u32).read_unaligned() != 0 {
            let rem = (q - base).min(4);
            let v_inv = if rem == 4 {
                vld1q_f32(inv_ptr.add(base))
            } else {
                let mut inv_tail = [0.0f32; 4];
                core::ptr::copy_nonoverlapping(inv_ptr.add(base), inv_tail.as_mut_ptr(), rem);
                vld1q_f32(inv_tail.as_ptr())
            };
            let dot = dot4_f32_neon(a_ptr, q_pad, base, p, d);
            // `x - x` is `+0.0` iff finite, else `NaN`; added to `u_hi` so NaN/Inf is never masked by `vmaxq_f32`.
            let nf = vaddq_f32(vsubq_f32(dot, dot), vsubq_f32(v_inv, v_inv));
            let u_lo = vmulq_f32(
                vmulq_f32(vmaxq_f32(v_zero, vsubq_f32(dot, v_err)), v_inv),
                v_lo_g,
            );
            let u_hi = vaddq_f32(
                vmulq_f32(
                    vmulq_f32(vmaxq_f32(v_zero, vaddq_f32(dot, v_err)), v_inv),
                    v_hi_g,
                ),
                nf,
            );
            // `!(a <= b)` equals `a > b || a.is_nan() || b.is_nan()`, matching x86 `_CMP_NLE_UQ`.
            let cand = vorrq_u32(
                vmvnq_u32(vcleq_f32(u_lo, v_best_lo)),
                vmvnq_u32(vcleq_f32(u_hi, v_hi2)),
            );
            if vmaxvq_u32(cand) != 0 {
                vst1q_f32(buf_lo.as_mut_ptr(), u_lo);
                vst1q_f32(buf_hi.as_mut_ptr(), u_hi);
                for l in 0..rem {
                    let idx = base + l;
                    if *act_ptr.add(idx) == 0 || *skip_ptr.add(idx) != 0 {
                        continue;
                    }
                    let ul = buf_lo[l];
                    let uh = buf_hi[l];
                    if !ul.is_finite() || !uh.is_finite() {
                        return RayCertF32::uncertified();
                    }
                    if ul > best_u_lo {
                        best_u_lo = ul;
                        best_row = idx;
                    }
                    if uh > hi1_val {
                        hi2_val = hi1_val;
                        hi1_val = uh;
                        hi1_row = idx;
                    } else if uh > hi2_val {
                        hi2_val = uh;
                    }
                }
                v_best_lo = vdupq_n_f32(best_u_lo);
                v_hi2 = vdupq_n_f32(hi2_val);
            }
        }
        base += 4;
    }

    finalize_ray_cert(best_row, best_u_lo, hi1_row, hi1_val, hi2_val)
}

/// NEON 2-wide forward ray-shooting `min { (b_i - a_i^T origin) / (a_i^T dir) : a_i^T dir > eps_dir }`.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ray_shoot_f64_neon(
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
    if q == 0 {
        return RayShootResult {
            hit_idx,
            t_min,
            second_idx,
            t_second,
        };
    }

    let a_ptr = hs.a_cols.as_ptr();
    let b_ptr = hs.b.as_ptr();
    let m_ptr = hs.active_mask.as_ptr();
    let v_eps = vdupq_n_f64(eps_dir);
    let mut v_t_second = vdupq_n_f64(t_second);
    let mut t_buf = [0.0f64; 2];
    let mut c_buf = [0u64; 2];
    let mut base = 0usize;

    while base < q {
        if (m_ptr.add(base) as *const u16).read_unaligned() != 0 {
            let rem = (q - base).min(2);
            let all_skipped = if let Some(skip) = skip_mask {
                let mut any_active = false;
                for l in 0..rem {
                    if *m_ptr.add(base + l) != 0 && *skip.get_unchecked(base + l) == 0 {
                        any_active = true;
                        break;
                    }
                }
                !any_active
            } else {
                false
            };
            if !all_skipped {
                let mut ad0 = vdupq_n_f64(0.0);
                let mut ad1 = vdupq_n_f64(0.0);
                let mut ao0 = vdupq_n_f64(0.0);
                let mut ao1 = vdupq_n_f64(0.0);
                let mut j = 0usize;
                while j + 2 <= p {
                    let a_vec0 = vld1q_f64(a_ptr.add(j * q_pad + base));
                    let a_vec1 = vld1q_f64(a_ptr.add((j + 1) * q_pad + base));
                    ad0 = vfmaq_n_f64(ad0, a_vec0, *dir.get_unchecked(j));
                    ao0 = vfmaq_n_f64(ao0, a_vec0, *origin.get_unchecked(j));
                    ad1 = vfmaq_n_f64(ad1, a_vec1, *dir.get_unchecked(j + 1));
                    ao1 = vfmaq_n_f64(ao1, a_vec1, *origin.get_unchecked(j + 1));
                    j += 2;
                }
                let mut v_ad = vaddq_f64(ad0, ad1);
                let mut v_ao = vaddq_f64(ao0, ao1);
                if j < p {
                    let a_vec = vld1q_f64(a_ptr.add(j * q_pad + base));
                    v_ad = vfmaq_n_f64(v_ad, a_vec, *dir.get_unchecked(j));
                    v_ao = vfmaq_n_f64(v_ao, a_vec, *origin.get_unchecked(j));
                }

                let gt_dir = vcgtq_f64(v_ad, v_eps);
                if vmaxvq_u32(vreinterpretq_u32_u64(gt_dir)) != 0 {
                    let v_t = vdivq_f64(vsubq_f64(vld1q_f64(b_ptr.add(base)), v_ao), v_ad);
                    let cand = vandq_u64(gt_dir, vcltq_f64(v_t, v_t_second));
                    if vmaxvq_u32(vreinterpretq_u32_u64(cand)) != 0 {
                        vst1q_f64(t_buf.as_mut_ptr(), v_t);
                        vst1q_u64(c_buf.as_mut_ptr(), cand);
                        for l in 0..rem {
                            if c_buf[l] == 0 {
                                continue;
                            }
                            let idx = base + l;
                            if *m_ptr.add(idx) == 0 {
                                continue;
                            }
                            if let Some(skip) = skip_mask {
                                if *skip.get_unchecked(idx) != 0 {
                                    continue;
                                }
                            }
                            let t = t_buf[l];
                            if t < t_min {
                                second_idx = hit_idx;
                                t_second = t_min;
                                hit_idx = Some(idx);
                                t_min = t;
                            } else if t < t_second {
                                second_idx = Some(idx);
                                t_second = t;
                            }
                        }
                        v_t_second = vdupq_n_f64(t_second);
                    }
                }
            }
        }
        base += 2;
    }

    RayShootResult {
        hit_idx,
        t_min,
        second_idx,
        t_second,
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_neg_wt_4_neon(wt_ptr: *const f64, p_eff: usize) -> (float64x2_t, float64x2_t, f64) {
    let (w_lo, w_hi) = if p_eff == 4 {
        (vld1q_f64(wt_ptr), vld1q_f64(wt_ptr.add(2)))
    } else {
        let mut tmp = [0.0f64; 4];
        core::ptr::copy_nonoverlapping(wt_ptr, tmp.as_mut_ptr(), p_eff);
        (vld1q_f64(tmp.as_ptr()), vld1q_f64(tmp.as_ptr().add(2)))
    };
    let wt_inf = vmaxvq_f64(vmaxq_f64(vabsq_f64(w_lo), vabsq_f64(w_hi)));
    (vnegq_f64(w_lo), vnegq_f64(w_hi), wt_inf)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot_gu_nrows_neon<const R: usize, const HAS_COMP: bool>(
    aus: [*const f64; R],
    gu_ptr: *const f64,
    err_u_ptr: *const f64,
    umag_ptr: *const f64,
    n_red: usize,
) -> ([f64; R], [f64; R], [f64; R]) {
    let z = vdupq_n_f64(0.0);
    let (mut dg, mut eu, mut um) = ([z; R], [z; R], [z; R]);
    let mut j = 0usize;
    while j + 2 <= n_red {
        let g = vld1q_f64(gu_ptr.add(j));
        let veu = if HAS_COMP {
            vld1q_f64(err_u_ptr.add(j))
        } else {
            z
        };
        let vum = if HAS_COMP {
            vld1q_f64(umag_ptr.add(j))
        } else {
            z
        };
        for r in 0..R {
            let a = vld1q_f64(aus[r].add(j));
            dg[r] = vfmaq_f64(dg[r], a, g);
            if HAS_COMP {
                let aa = vabsq_f64(a);
                eu[r] = vfmaq_f64(eu[r], aa, veu);
                um[r] = vfmaq_f64(um[r], aa, vum);
            }
        }
        j += 2;
    }
    let (mut dots, mut errs, mut umags) = ([0.0f64; R], [0.0f64; R], [0.0f64; R]);
    for r in 0..R {
        dots[r] = vaddvq_f64(dg[r]);
        if HAS_COMP {
            errs[r] = vaddvq_f64(eu[r]);
            umags[r] = vaddvq_f64(um[r]);
        }
    }
    if j < n_red {
        let gj = *gu_ptr.add(j);
        let euj = if HAS_COMP { *err_u_ptr.add(j) } else { 0.0 };
        let umj = if HAS_COMP { *umag_ptr.add(j) } else { 0.0 };
        for r in 0..R {
            let a = *aus[r].add(j);
            dots[r] = hw_fma_f64(a, gj, dots[r]);
            if HAS_COMP {
                let aa = a.abs();
                errs[r] = hw_fma_f64(aa, euj, errs[r]);
                umags[r] = hw_fma_f64(aa, umj, umags[r]);
            }
        }
    }
    (dots, errs, umags)
}

struct NeonKktState<'a, const HAS_COMP: bool> {
    start_row: usize,
    p_eff: usize,
    a_out: *mut f64,
    b_out: *mut f64,
    e_out: *mut f64,
    gn_out: *mut f64,
    wc_base: *const f64,
    an_base: *const f64,
    ids_mut: *mut usize,
    amp: f64,
    u_mag: f64,
    comp: Option<ComponentwiseRowErr<'a>>,
    box_filter: Option<&'a BoxFilterParams<'a>>,
    w_out: usize,
    skipped: u64,
    all_nonzero_finite: bool,
}

impl<'a, const HAS_COMP: bool> NeonKktState<'a, HAS_COMP> {
    #[inline(always)]
    unsafe fn w_scale(&self, idx: usize) -> f64 {
        if let (true, Some(ce)) = (HAS_COMP, self.comp) {
            *ce.w_input_scale.get_unchecked(idx)
        } else {
            0.0
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_row(
        &self,
        idx: usize,
        dot_gu: f64,
        norm: f64,
        wt_inf: f64,
        a_inf: f64,
        err_u_row: f64,
        u_row: f64,
    ) -> (f64, f64, f64, bool) {
        eval_kkt_row_err::<HAS_COMP>(
            *self.wc_base.add(idx),
            dot_gu,
            norm,
            wt_inf,
            a_inf,
            *self.an_base.add(idx),
            self.amp,
            self.u_mag,
            err_u_row,
            u_row,
            self.w_scale(idx),
            self.comp,
        )
    }

    #[inline(always)]
    unsafe fn push_meta(&mut self, idx: usize, b: f64, err: f64, gn: f64) {
        let k = self.w_out;
        *self.b_out.add(k) = b;
        *self.e_out.add(k) = err;
        if !self.gn_out.is_null() {
            *self.gn_out.add(k) = gn;
        }
        *self.ids_mut.add(k) = idx;
        self.w_out = k + 1;
    }

    #[inline(always)]
    fn abort_infeasible(
        self,
        row_idx: usize,
        box_hi: f64,
        ids: &mut Vec<usize>,
    ) -> KktBatchOutcome {
        ids.clear();
        KktBatchOutcome::BoxInfeasible {
            row_idx,
            box_hi,
            skipped: self.skipped,
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_4x4_row(
        &mut self,
        idx: usize,
        r_lo: float64x2_t,
        r_hi: float64x2_t,
        wt_inf: f64,
        dot_gu: f64,
        norm: f64,
        inv: f64,
        err_u_row: f64,
        u_row: f64,
    ) -> Option<f64> {
        let (abs_lo, abs_hi) = (vabsq_f64(r_lo), vabsq_f64(r_hi));
        let a_inf = vmaxvq_f64(vmaxq_f64(abs_lo, abs_hi));
        let (b_val, raw_err, deg_err, ok) =
            self.eval_row(idx, dot_gu, norm, wt_inf, a_inf, err_u_row, u_row);
        let dst_a = self.a_out.add(self.w_out * self.p_eff);
        if ok {
            if let Some(bf) = self.box_filter {
                if b_val.abs() > norm * (1.0 - 1e-9) {
                    let a_l1 = vaddvq_f64(vaddq_f64(abs_lo, abs_hi));
                    let (act, box_hi) = box_post_axpy_check::<HAS_COMP>(
                        bf, b_val, norm, a_l1, raw_err, self.amp, self.comp,
                    );
                    if act > 0 {
                        self.skipped += 1;
                        return None;
                    }
                    if act < 0 {
                        return Some(box_hi);
                    }
                }
            }
            vst1q_f64(dst_a, vmulq_n_f64(r_lo, inv));
            vst1q_f64(dst_a.add(2), vmulq_n_f64(r_hi, inv));
            self.push_meta(idx, b_val * inv, raw_err * inv, norm);
        } else {
            let v_zero = vdupq_n_f64(0.0);
            vst1q_f64(dst_a, v_zero);
            vst1q_f64(dst_a.add(2), v_zero);
            self.push_meta(idx, b_val, deg_err, 0.0);
            self.all_nonzero_finite = false;
        }
        None
    }
}

/// NEON fused inactive-row KKT builder (`A_{u_unit, I} F_u - W_{th_unit}` + norm + bounds):
/// register-tiled `4x4` for `1 <= p_eff <= 4` and 2-wide vectorized for `p_eff >= 5`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn build_kkt_rows_f64_batch_neon<const HAS_COMP: bool>(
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
    a_rows.reserve(n_inact * p_eff + 4);
    b_rhs.reserve(n_inact);
    row_err_norm.reserve(n_inact);
    let gn_out = if let Some(gn) = raw_grad_norm.as_deref_mut() {
        gn.reserve(n_inact);
        gn.as_mut_ptr().add(start_row)
    } else {
        core::ptr::null_mut()
    };
    let mut st = NeonKktState::<HAS_COMP> {
        start_row,
        p_eff,
        a_out: a_rows.as_mut_ptr().add(start_row * p_eff),
        b_out: b_rhs.as_mut_ptr().add(start_row),
        e_out: row_err_norm.as_mut_ptr().add(start_row),
        gn_out,
        wc_base: w_const_unit.as_ptr(),
        an_base: a_u_norms.as_ptr(),
        ids_mut: inactive_ids.as_mut_ptr(),
        amp,
        u_mag,
        comp,
        box_filter,
        w_out: 0,
        skipped: 0,
        all_nonzero_finite: true,
    };
    let (au_base, wt_base, gu_ptr) = (a_u_unit.as_ptr(), w_th_unit.as_ptr(), g_u.as_ptr());
    let (eu_ptr, um_ptr) = if let (true, Some(ce)) = (HAS_COMP, comp) {
        (ce.err_u_tot.as_ptr(), ce.u_box_mag.as_ptr())
    } else {
        (core::ptr::null(), core::ptr::null())
    };

    if p_eff <= 4 {
        let mut fu_stack = [0.0f64; 4 * 64];
        let mut fu_heap = Vec::new();
        let fu_ptr = pack_f_u_stride::<4>(f_u, n_red, p_eff, &mut fu_stack, &mut fu_heap);
        let (v_one, v_zero) = (vdupq_n_f64(1.0), vdupq_n_f64(0.0));
        let mut c = 0usize;

        while c + 4 <= n_inact {
            let ids = [
                *st.ids_mut.add(c),
                *st.ids_mut.add(c + 1),
                *st.ids_mut.add(c + 2),
                *st.ids_mut.add(c + 3),
            ];
            let aus = [
                au_base.add(ids[0] * n_red),
                au_base.add(ids[1] * n_red),
                au_base.add(ids[2] * n_red),
                au_base.add(ids[3] * n_red),
            ];
            let (dots, err_u_rows, u_rows) =
                dot_gu_nrows_neon::<4, HAS_COMP>(aus, gu_ptr, eu_ptr, um_ptr, n_red);
            let (mut r_lo, mut r_hi, mut wt_infs) = ([v_zero; 4], [v_zero; 4], [0.0f64; 4]);
            for r in 0..4 {
                (r_lo[r], r_hi[r], wt_infs[r]) =
                    load_neg_wt_4_neon(wt_base.add(ids[r] * p_eff), p_eff);
            }
            for j in 0..n_red {
                let f_row = fu_ptr.add(j * 4);
                let (fu_lo, fu_hi) = (vld1q_f64(f_row), vld1q_f64(f_row.add(2)));
                for r in 0..4 {
                    let a = *aus[r].add(j);
                    r_lo[r] = vfmaq_n_f64(r_lo[r], fu_lo, a);
                    r_hi[r] = vfmaq_n_f64(r_hi[r], fu_hi, a);
                }
            }
            let n2_01 = vpaddq_f64(
                vfmaq_f64(vmulq_f64(r_lo[0], r_lo[0]), r_hi[0], r_hi[0]),
                vfmaq_f64(vmulq_f64(r_lo[1], r_lo[1]), r_hi[1], r_hi[1]),
            );
            let n2_23 = vpaddq_f64(
                vfmaq_f64(vmulq_f64(r_lo[2], r_lo[2]), r_hi[2], r_hi[2]),
                vfmaq_f64(vmulq_f64(r_lo[3], r_lo[3]), r_hi[3], r_hi[3]),
            );
            let (nrm_01, nrm_23) = (vsqrtq_f64(n2_01), vsqrtq_f64(n2_23));
            let (mut norms, mut invs) = ([0.0f64; 4], [0.0f64; 4]);
            vst1q_f64(norms.as_mut_ptr(), nrm_01);
            vst1q_f64(norms.as_mut_ptr().add(2), nrm_23);
            vst1q_f64(invs.as_mut_ptr(), vdivq_f64(v_one, nrm_01));
            vst1q_f64(invs.as_mut_ptr().add(2), vdivq_f64(v_one, nrm_23));

            for r in 0..4 {
                if let Some(box_hi) = st.emit_4x4_row(
                    ids[r],
                    r_lo[r],
                    r_hi[r],
                    wt_infs[r],
                    dots[r],
                    norms[r],
                    invs[r],
                    err_u_rows[r],
                    u_rows[r],
                ) {
                    return st.abort_infeasible(ids[r], box_hi, inactive_ids);
                }
            }
            c += 4;
        }

        while c < n_inact {
            let idx = *st.ids_mut.add(c);
            let au = au_base.add(idx * n_red);
            let ([dot_gu], [err_u_row], [u_row]) =
                dot_gu_nrows_neon::<1, HAS_COMP>([au], gu_ptr, eu_ptr, um_ptr, n_red);
            let (mut r_lo, mut r_hi, wt_inf) = load_neg_wt_4_neon(wt_base.add(idx * p_eff), p_eff);
            for j in 0..n_red {
                let f_row = fu_ptr.add(j * 4);
                let aij = *au.add(j);
                r_lo = vfmaq_n_f64(r_lo, vld1q_f64(f_row), aij);
                r_hi = vfmaq_n_f64(r_hi, vld1q_f64(f_row.add(2)), aij);
            }
            let norm = vaddvq_f64(vfmaq_f64(vmulq_f64(r_lo, r_lo), r_hi, r_hi)).sqrt();
            if let Some(box_hi) = st.emit_4x4_row(
                idx,
                r_lo,
                r_hi,
                wt_inf,
                dot_gu,
                norm,
                1.0 / norm,
                err_u_row,
                u_row,
            ) {
                return st.abort_infeasible(idx, box_hi, inactive_ids);
            }
            c += 1;
        }
    } else {
        let mut row_stack = [0.0f64; 64];
        let mut row_heap = if p_eff > 64 {
            vec![0.0f64; p_eff]
        } else {
            Vec::new()
        };
        let row_ptr = if p_eff <= 64 {
            row_stack.as_mut_ptr()
        } else {
            row_heap.as_mut_ptr()
        };
        let fu_ptr = f_u.as_ptr();

        for c in 0..n_inact {
            let i = *st.ids_mut.add(c);
            let au_ptr = au_base.add(i * n_red);
            let ([dot_gu], [err_u_row], [u_row]) =
                dot_gu_nrows_neon::<1, HAS_COMP>([au_ptr], gu_ptr, eu_ptr, um_ptr, n_red);
            if let Some(bf) = st.box_filter {
                if p_eff >= 9 {
                    let (act, box_hi) = box_pre_axpy_check::<HAS_COMP>(
                        bf,
                        i,
                        *st.wc_base.add(i),
                        dot_gu,
                        *st.an_base.add(i),
                        st.amp,
                        st.u_mag,
                        err_u_row,
                        u_row,
                        st.w_scale(i),
                        st.comp,
                    );
                    if act > 0 {
                        st.skipped += 1;
                        continue;
                    }
                    if act < 0 {
                        return st.abort_infeasible(i, box_hi, inactive_ids);
                    }
                }
            }

            let wt_ptr = wt_base.add(i * p_eff);
            let (mut v_wt_inf, mut t) = (vdupq_n_f64(0.0), 0usize);
            while t + 2 <= p_eff {
                let wv = vld1q_f64(wt_ptr.add(t));
                v_wt_inf = vmaxq_f64(v_wt_inf, vabsq_f64(wv));
                vst1q_f64(row_ptr.add(t), vnegq_f64(wv));
                t += 2;
            }
            let mut wt_inf = vmaxvq_f64(v_wt_inf);
            if t < p_eff {
                let wv = *wt_ptr.add(t);
                wt_inf = wt_inf.max(wv.abs());
                *row_ptr.add(t) = -wv;
            }

            for j in 0..n_red {
                let aij = *au_ptr.add(j);
                if aij == 0.0 {
                    continue;
                }
                let (frow, mut t) = (fu_ptr.add(j * p_eff), 0usize);
                while t + 2 <= p_eff {
                    let acc = vld1q_f64(row_ptr.add(t));
                    vst1q_f64(
                        row_ptr.add(t),
                        vfmaq_n_f64(acc, vld1q_f64(frow.add(t)), aij),
                    );
                    t += 2;
                }
                if t < p_eff {
                    *row_ptr.add(t) = hw_fma_f64(aij, *frow.add(t), *row_ptr.add(t));
                }
            }

            let (mut v_n2, mut v_ainf, mut v_al1, mut t) =
                (vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), 0usize);
            while t + 2 <= p_eff {
                let v = vld1q_f64(row_ptr.add(t));
                let va = vabsq_f64(v);
                v_n2 = vfmaq_f64(v_n2, v, v);
                v_ainf = vmaxq_f64(v_ainf, va);
                v_al1 = vaddq_f64(v_al1, va);
                t += 2;
            }
            let (mut norm2, mut a_inf, mut a_l1) =
                (vaddvq_f64(v_n2), vmaxvq_f64(v_ainf), vaddvq_f64(v_al1));
            if t < p_eff {
                let v = *row_ptr.add(t);
                let av = v.abs();
                norm2 = hw_fma_f64(v, v, norm2);
                a_inf = a_inf.max(av);
                a_l1 += av;
            }
            let norm = norm2.sqrt();
            let (b_val, raw_err, deg_err, ok) =
                st.eval_row(i, dot_gu, norm, wt_inf, a_inf, err_u_row, u_row);
            let dst_a = st.a_out.add(st.w_out * p_eff);
            if ok {
                if let Some(bf) = st.box_filter {
                    let (act, box_hi) = box_post_axpy_check::<HAS_COMP>(
                        bf, b_val, norm, a_l1, raw_err, st.amp, st.comp,
                    );
                    if act > 0 {
                        st.skipped += 1;
                        continue;
                    }
                    if act < 0 {
                        return st.abort_infeasible(i, box_hi, inactive_ids);
                    }
                }
                let (inv, mut t) = (1.0 / norm, 0usize);
                while t + 2 <= p_eff {
                    vst1q_f64(dst_a.add(t), vmulq_n_f64(vld1q_f64(row_ptr.add(t)), inv));
                    t += 2;
                }
                if t < p_eff {
                    *dst_a.add(t) = *row_ptr.add(t) * inv;
                }
                st.push_meta(i, b_val * inv, raw_err * inv, norm);
            } else {
                core::ptr::write_bytes(dst_a, 0, p_eff);
                st.push_meta(i, b_val, deg_err, 0.0);
                st.all_nonzero_finite = false;
            }
        }
    }

    let new_len = st.start_row + st.w_out;
    a_rows.set_len(new_len * p_eff);
    b_rhs.set_len(new_len);
    row_err_norm.set_len(new_len);
    if let Some(gn) = raw_grad_norm {
        gn.set_len(new_len);
    }
    inactive_ids.truncate(st.w_out);
    KktBatchOutcome::Ok {
        all_nonzero_finite: st.all_nonzero_finite,
        skipped: st.skipped,
    }
}
