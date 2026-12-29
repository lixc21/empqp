//! Pointwise `f32`/`f64` facet-coverage verification and cover-only KKT rebuilds (`kkt_cover`).
//!
//! # Architectural Boundary
//! Verifies whether an existing neighboring active set covers an outward facet witness `(theta_f, facet_normal)`
//! (and optional `r_cut`-step probe) without `O(m * n * p)` halfspace materialization. Uses `f32` SoA SIMD
//! scanning with fail-closed exact `f64` tight-row resolution and falls back to [`rebuild_kkt_for_cover`] on
//! any Tier-2 escalation, non-finite regime, or gray-band row.

use empqp_core::cpu::{fmadd, fmadd_f32};
use empqp_core::linalg::{neumaier_dot, neumaier_dot_with_err};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::kkt::{
    build_tier1_halfspaces, build_zero_dim_kkt_system, factor_and_solve_tier1_active,
    mark_active_flags, KktSystem, KktWorkspace, Tier1ActiveOutcome, Tier1BuildOutcome,
    Tier1LawMode, Tier1Scratch,
};
use crate::kkt_precomp::{higham_gamma_kkt, overflow_safe_l2, ProblemKktPrecomp};
use crate::kkt_tier2::build_tier2_system_only_ws;
use crate::kkt_witness::{cast_f64_to_f32_finite, higham_gamma_f32};

/// Outcome of pointwise `f32`/`f64` inactive-row cover verification (zero `m x p` materialization).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CoverScanOut {
    /// Every inactive row rigorously passed outward cover (`cov_out = true`).
    Pass { cov_rcut: bool },
    /// At least one inactive row rigorously failed outward cover (`cov_out = false`).
    FailOut,
    /// At least one row fell into a gray band or non-finite regime; caller must fall back to full rebuild.
    GrayBand,
    /// A constant inactive row had `|sf| <= 1e-9` (guaranteed `ConstRowOutcome::Ambiguous` in Tier-1),
    /// so the cover fallback can jump straight to Tier-2 without wasting a redundant Tier-1 build.
    ConstZeroGrayBand,
}

/// Detailed outcome of [`verify_key_covers_facet_pointwise_detail`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PointwiseCoverOut {
    Decided(bool, bool),
    Tier1AmbigConstZero,
    Fallback,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_cover_inactive_avx2_f32(
    is_active: &[bool],
    au_wt_aosoa8_f32: &[f32],
    w_const_unit_f32: &[f32],
    u_f: &[f32],
    u_d: &[f32],
    theta_f: &[f32],
    facet_normal: &[f32],
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    sf_out: &mut [f32],
    sd_out: &mut [f32],
) {
    use core::arch::x86_64::*;

    let act_ptr = is_active.as_ptr();
    let aosoa_ptr = au_wt_aosoa8_f32.as_ptr();
    let tile_stride = (n_red + p_eff) * 8;
    let wc_base = w_const_unit_f32.as_ptr();
    let uf_ptr = u_f.as_ptr();
    let ud_ptr = u_d.as_ptr();
    let th_ptr = theta_f.as_ptr();
    let fn_ptr = facet_normal.as_ptr();
    let sf_ptr = sf_out.as_mut_ptr();
    let sd_ptr = sd_out.as_mut_ptr();

    let v_zero = _mm256_setzero_ps();
    let v_zero_i = _mm_setzero_si128();
    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(8);
        let inact_m: u32 = if nl == 8 {
            let v_act = _mm_loadl_epi64(act_ptr.add(i) as *const __m128i);
            (_mm_movemask_epi8(_mm_cmpeq_epi8(v_act, v_zero_i)) as u32) & 0xFF
        } else {
            let mut m = 0u32;
            for l in 0..nl {
                if !*act_ptr.add(i + l) {
                    m |= 1u32 << l;
                }
            }
            m
        };
        if inact_m == 0 {
            i += 8;
            continue;
        }
        let blk_ptr = aosoa_ptr.add((i >> 3) * tile_stride);
        let au_ptr = blk_ptr;
        let wt_ptr = blk_ptr.add(n_red * 8);
        let mut v_uf_a = v_zero;
        let mut v_uf_b = v_zero;
        let mut v_ud_a = v_zero;
        let mut v_ud_b = v_zero;
        let mut j = 0usize;
        while j + 2 <= n_red {
            let av0 = _mm256_loadu_ps(au_ptr.add(j * 8));
            let av1 = _mm256_loadu_ps(au_ptr.add((j + 1) * 8));
            v_uf_a = _mm256_fmadd_ps(av0, _mm256_set1_ps(*uf_ptr.add(j)), v_uf_a);
            v_ud_a = _mm256_fmadd_ps(av0, _mm256_set1_ps(*ud_ptr.add(j)), v_ud_a);
            v_uf_b = _mm256_fmadd_ps(av1, _mm256_set1_ps(*uf_ptr.add(j + 1)), v_uf_b);
            v_ud_b = _mm256_fmadd_ps(av1, _mm256_set1_ps(*ud_ptr.add(j + 1)), v_ud_b);
            j += 2;
        }
        let mut v_uf = _mm256_add_ps(v_uf_a, v_uf_b);
        let mut v_ud = _mm256_add_ps(v_ud_a, v_ud_b);
        if j < n_red {
            let av = _mm256_loadu_ps(au_ptr.add(j * 8));
            v_uf = _mm256_fmadd_ps(av, _mm256_set1_ps(*uf_ptr.add(j)), v_uf);
            v_ud = _mm256_fmadd_ps(av, _mm256_set1_ps(*ud_ptr.add(j)), v_ud);
        }

        let mut v_wt_a = v_zero;
        let mut v_wt_b = v_zero;
        let mut v_wn_a = v_zero;
        let mut v_wn_b = v_zero;
        let mut t = 0usize;
        while t + 2 <= p_eff {
            let wv0 = _mm256_loadu_ps(wt_ptr.add(t * 8));
            let wv1 = _mm256_loadu_ps(wt_ptr.add((t + 1) * 8));
            v_wt_a = _mm256_fmadd_ps(wv0, _mm256_set1_ps(*th_ptr.add(t)), v_wt_a);
            v_wn_a = _mm256_fmadd_ps(wv0, _mm256_set1_ps(*fn_ptr.add(t)), v_wn_a);
            v_wt_b = _mm256_fmadd_ps(wv1, _mm256_set1_ps(*th_ptr.add(t + 1)), v_wt_b);
            v_wn_b = _mm256_fmadd_ps(wv1, _mm256_set1_ps(*fn_ptr.add(t + 1)), v_wn_b);
            t += 2;
        }
        let mut v_wt = _mm256_add_ps(v_wt_a, v_wt_b);
        let mut v_wn = _mm256_add_ps(v_wn_a, v_wn_b);
        if t < p_eff {
            let wv = _mm256_loadu_ps(wt_ptr.add(t * 8));
            v_wt = _mm256_fmadd_ps(wv, _mm256_set1_ps(*th_ptr.add(t)), v_wt);
            v_wn = _mm256_fmadd_ps(wv, _mm256_set1_ps(*fn_ptr.add(t)), v_wn);
        }

        let v_sf = _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(wc_base.add(i)), v_wt), v_uf);
        let v_sd = _mm256_sub_ps(v_wn, v_ud);
        _mm256_storeu_ps(sf_ptr.add(i), v_sf);
        _mm256_storeu_ps(sd_ptr.add(i), v_sd);
        i += 8;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_cover_inactive_scalar_f32(
    is_active: &[bool],
    au_wt_aosoa8_f32: &[f32],
    w_const_unit_f32: &[f32],
    u_f: &[f32],
    u_d: &[f32],
    theta_f: &[f32],
    facet_normal: &[f32],
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    sf_out: &mut [f32],
    sd_out: &mut [f32],
) {
    let tile_stride = (n_red + p_eff) * 8;
    let mut i = 0usize;
    while i < m_ineq {
        let nl = (m_ineq - i).min(4);
        let mut any_inact = false;
        for l in 0..nl {
            if !is_active[i + l] {
                any_inact = true;
                break;
            }
        }
        if !any_inact {
            i += 4;
            continue;
        }
        let tile_base = (i >> 3) * tile_stride + (i & 4);
        let mut duf = [0.0f32; 4];
        let mut dud = [0.0f32; 4];
        for j in 0..n_red {
            let base = tile_base + j * 8;
            let ufj = u_f[j];
            let udj = u_d[j];
            for l in 0..nl {
                let a = au_wt_aosoa8_f32[base + l];
                duf[l] = fmadd_f32(a, ufj, duf[l]);
                dud[l] = fmadd_f32(a, udj, dud[l]);
            }
        }
        let mut dwt = [0.0f32; 4];
        let mut dwn = [0.0f32; 4];
        for t in 0..p_eff {
            let base = tile_base + (n_red + t) * 8;
            let tht = theta_f[t];
            let fnt = facet_normal[t];
            for l in 0..nl {
                let w = au_wt_aosoa8_f32[base + l];
                dwt[l] = fmadd_f32(w, tht, dwt[l]);
                dwn[l] = fmadd_f32(w, fnt, dwn[l]);
            }
        }
        for l in 0..nl {
            let row_i = i + l;
            if !is_active[row_i] {
                sf_out[row_i] = (w_const_unit_f32[row_i] + dwt[l]) - duf[l];
                sd_out[row_i] = dwn[l] - dud[l];
            }
        }
        i += 4;
    }
}

/// Pointwise `f32` SIMD + exact `f64` tight-row cover check over all inactive constraints,
/// avoiding `O(m * n * p)` halfspace materialization in [`rebuild_kkt_for_cover`].
/// 100% fail-closed: any ambiguous/gray-band/non-finite row returns [`CoverScanOut::GrayBand`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_cover_inactive_f32(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    t1: &mut Tier1Scratch,
    is_mgs_qr: bool,
    theta_f: &[f64],
    facet_normal: &[f64],
    u_f_nrm: f64,
    u_d_nrm: f64,
    err_uf_vec: f64,
    err_ud_vec: f64,
    th_f_nrm: f64,
    fn_nrm: f64,
    u_f_fro_ub: f64,
    u_eff_mag_ub: f64,
    amp: f64,
    c_round: f64,
    r_cut: f64,
    step_out: f64,
    check_rcut: bool,
) -> CoverScanOut {
    let (n_red, m_ineq, p_eff, k) = (prob.n_red, prob.m_ineq, prob.p_eff, t1.active_idx.len());
    if m_ineq <= k {
        return CoverScanOut::Pass {
            cov_rcut: check_rcut,
        };
    }
    if !pre.f32_soa_valid
        || pre.m_pad8 < m_ineq
        || (pre.m_pad8 & 7) != 0
        || pre.au_wt_aosoa8_f32.len() < pre.m_pad8 * (n_red + p_eff)
        || pre.w_const_unit_f32.len() < pre.m_pad8
        || !u_f_nrm.is_finite()
        || !u_d_nrm.is_finite()
        || !err_uf_vec.is_finite()
        || !err_ud_vec.is_finite()
        || !u_f_fro_ub.is_finite()
        || !u_eff_mag_ub.is_finite()
        || !amp.is_finite()
    {
        return CoverScanOut::GrayBand;
    }

    crate::kkt_polish::stack_or_heap_buf!(u_buf, f32, 2 * n_red, 128, 0.0f32);
    let (uf_32, ud_32) = u_buf.split_at_mut(n_red);
    if !cast_f64_to_f32_finite(&t1.lazy.u0[..n_red], uf_32)
        || !cast_f64_to_f32_finite(&t1.lazy.ud[..n_red], ud_32)
    {
        return CoverScanOut::GrayBand;
    }
    crate::kkt_polish::stack_or_heap_buf!(p_buf, f32, 2 * p_eff, 64, 0.0f32);
    let (th_32, fn_32) = p_buf.split_at_mut(p_eff);
    if !cast_f64_to_f32_finite(&theta_f[..p_eff], th_32)
        || !cast_f64_to_f32_finite(&facet_normal[..p_eff], fn_32)
    {
        return CoverScanOut::GrayBand;
    }

    t1.lazy.chord_c0.resize(pre.m_pad8, 0.0);
    t1.lazy.chord_cp.resize(pre.m_pad8, 0.0);

    #[cfg(target_arch = "x86_64")]
    let used_avx2 = empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma;
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;

    if used_avx2 {
        #[cfg(target_arch = "x86_64")]
        {
            assert!(
                t1.is_active.len() >= m_ineq
                    && pre.m_pad8 >= m_ineq
                    && (pre.m_pad8 & 7) == 0
                    && pre.au_wt_aosoa8_f32.len() >= pre.m_pad8 * (n_red + p_eff)
                    && pre.w_const_unit_f32.len() >= pre.m_pad8
                    && uf_32.len() >= n_red
                    && ud_32.len() >= n_red
                    && th_32.len() >= p_eff
                    && fn_32.len() >= p_eff
                    && t1.lazy.chord_c0.len() >= pre.m_pad8
                    && t1.lazy.chord_cp.len() >= pre.m_pad8
            );
            // SAFETY: AVX2+FMA checked at runtime and slice bounds asserted above.
            unsafe {
                eval_cover_inactive_avx2_f32(
                    &t1.is_active,
                    &pre.au_wt_aosoa8_f32,
                    &pre.w_const_unit_f32,
                    uf_32,
                    ud_32,
                    th_32,
                    fn_32,
                    m_ineq,
                    n_red,
                    p_eff,
                    &mut t1.lazy.chord_c0,
                    &mut t1.lazy.chord_cp,
                );
            }
        }
    } else {
        eval_cover_inactive_scalar_f32(
            &t1.is_active,
            &pre.au_wt_aosoa8_f32,
            &pre.w_const_unit_f32,
            uf_32,
            ud_32,
            th_32,
            fn_32,
            m_ineq,
            n_red,
            p_eff,
            &mut t1.lazy.chord_c0,
            &mut t1.lazy.chord_cp,
        );
    }

    let u64_half = 0.5 * f64::EPSILON;
    let u32_half = 0.5 * (f32::EPSILON as f64);
    let pad_f32 = 1.0 + 8.0 * u32_half;
    let g32_n = higham_gamma_f32(n_red + 6);
    let g32_p = higham_gamma_f32(p_eff + 6);
    let au_sf_err_c = pad_f32 * (g32_n * u_f_nrm + err_uf_vec);
    let au_sd_err_c = pad_f32 * (g32_n * u_d_nrm + err_ud_vec);
    let wt_sf_err_c = pad_f32 * g32_p * th_f_nrm;
    let wt_sd_err_c = pad_f32 * g32_p * fn_nrm;
    let wc_sf_err_c = pad_f32 * 5.0 * u32_half;
    let sub_f32 = pad_f32 * ((2 * n_red + 2 * p_eff + 16) as f64) * (f32::MIN_POSITIVE as f64);

    crate::kkt_polish::stack_or_heap_f64!(a_raw_buf, p_eff, 32);

    let mut cov_rcut_alive = check_rcut;
    let mut rcut_gray = false;
    let p_sqrt = (p_eff as f64).sqrt();
    let au_amp_term = 2.0 * u_eff_mag_ub + u_f_fro_ub;
    for i in 0..m_ineq {
        if t1.is_active[i] {
            continue;
        }
        let sf = t1.lazy.chord_c0[i] as f64;
        let sd = t1.lazy.chord_cp[i] as f64;
        if !sf.is_finite() || !sd.is_finite() {
            return CoverScanOut::GrayBand;
        }
        let has_au = pre.a_u_norms[i] > 0.0;
        let wtn = pre.w_th_norms[i];
        let wci = pre.w_const_unit[i];
        let wci_abs = wci.abs();
        let gn_ub = (wtn + if has_au { u_f_fro_ub } else { 0.0 }) * (1.0 + c_round);
        let err_sf = (if has_au { au_sf_err_c } else { 0.0 })
            + wtn * wt_sf_err_c
            + wci_abs * wc_sf_err_c
            + sub_f32;
        let err_sd = (if has_au { au_sd_err_c } else { 0.0 }) + wtn * wt_sd_err_c + sub_f32;
        let row_raw_err_ub = amp
            * ((if has_au { au_amp_term } else { 0.0 }) + wci_abs + wtn + 1e-30)
            + c_round * (wci_abs + wtn + if has_au { u_eff_mag_ub } else { 0.0 });
        let cancel_ub = (if has_au { u_eff_mag_ub } else { 0.0 })
            .max(wtn)
            .max(wci_abs)
            .max(1.0);
        let const_err_ub = row_raw_err_ub.max(1.1e-14 * p_sqrt * cancel_ub);
        let maybe_const = has_au || wtn <= 1e-12 * wci_abs.max(1.0);

        // 1. Fast `f32` certification for `cov_out` (with strict constant-row unambiguous guard).
        let sf_lo = sf - err_sf;
        let sf_hi = sf + err_sf;
        let sd_lo = sd - err_sd;
        let const_safe_f32 =
            !maybe_const || (const_err_ub.is_finite() && sf_lo > const_err_ub + 1e-9);
        let fast_out_pass = gn_ub.is_finite()
            && const_safe_f32
            && (sf_lo >= step_out * gn_ub || (sf_lo >= 0.0 && sd_lo >= 0.0));
        let fast_out_fail = gn_ub.is_finite() && sf_hi < -1e-5 * gn_ub - 1e-9;
        if fast_out_fail {
            return CoverScanOut::FailOut;
        }

        // 2. Fast `f32` certification for `cov_rcut` (when still alive and `fast_out_pass`).
        let mut need_f64 = !fast_out_pass;
        if fast_out_pass && cov_rcut_alive {
            let sp = fmadd(r_cut, sd, sf);
            let err_sp = err_sf + r_cut * err_sd + 4.0 * u64_half * (sf.abs() + r_cut * sd.abs());
            if sp.is_finite()
                && err_sp.is_finite()
                && row_raw_err_ub.is_finite()
                && sp - err_sp > row_raw_err_ub + 1e-9 * gn_ub
            {
                continue;
            }
            if sp.is_finite() && err_sp.is_finite() && sp + err_sp <= 0.0 {
                cov_rcut_alive = false;
                continue;
            }
            need_f64 = true;
        }
        if !need_f64 {
            continue;
        }

        // 3. Exact `f64` single-row resolution for tight/boundary rows (typically 1-3 rows per facet).
        let au = &pre.a_u_unit[i * n_red..(i + 1) * n_red];
        let wt = &pre.w_th_unit[i * p_eff..(i + 1) * p_eff];
        let (dot_uf, e_uf) = neumaier_dot_with_err(au, &t1.lazy.u0[..n_red]);
        let (dot_wtf, e_wtf) = neumaier_dot_with_err(wt, theta_f);
        let sf64 = (wci + dot_wtf) - dot_uf;
        let err_sf64 = e_uf
            + e_wtf
            + (if has_au { err_uf_vec } else { 0.0 })
            + 4.0 * u64_half * (wci_abs + dot_wtf.abs() + dot_uf.abs())
            + 1e-300;
        let (dot_ud, e_ud) = neumaier_dot_with_err(au, &t1.lazy.ud[..n_red]);
        let (dot_wtd, e_wtd) = neumaier_dot_with_err(wt, facet_normal);
        let sd64 = dot_wtd - dot_ud;
        let err_sd64 = e_ud
            + e_wtd
            + (if has_au { err_ud_vec } else { 0.0 })
            + 4.0 * u64_half * (dot_wtd.abs() + dot_ud.abs())
            + 1e-300;
        if !sf64.is_finite() || !sd64.is_finite() || !err_sf64.is_finite() || !err_sd64.is_finite()
        {
            return CoverScanOut::GrayBand;
        }

        let mut exact_gn_opt: Option<f64> = None;
        if !fast_out_pass {
            let sf64_lo = sf64 - err_sf64;
            let sf64_hi = sf64 + err_sf64;
            let sd64_lo = sd64 - err_sd64;
            if sf64_hi < -1e-5 * gn_ub - 1e-9 {
                return CoverScanOut::FailOut;
            }
            let const_safe_f64 =
                !maybe_const || (const_err_ub.is_finite() && sf64_lo > const_err_ub + 1e-9);
            if !(const_safe_f64
                && (sf64_lo >= step_out * gn_ub || (sf64_lo >= 0.0 && sd64_lo >= 0.0)))
            {
                // Compute exact row gradient `a_raw` (`O(n_red*p_eff)` or `O(k*(n_red+p_eff))`) for this 1 row.
                for t in 0..p_eff {
                    a_raw_buf[t] = -wt[t];
                }
                if has_au {
                    if is_mgs_qr {
                        for j in 0..n_red {
                            let aij = au[j];
                            if aij == 0.0 {
                                continue;
                            }
                            let frow = &t1.f_u[j * p_eff..(j + 1) * p_eff];
                            for t in 0..p_eff {
                                a_raw_buf[t] = fmadd(aij, frow[t], a_raw_buf[t]);
                            }
                        }
                    } else {
                        for (r, &act_i) in t1.active_idx.iter().enumerate() {
                            let act_au = &pre.a_u_unit[act_i * n_red..(act_i + 1) * n_red];
                            let mut c_r = 0.0f64;
                            for j in 0..n_red {
                                c_r = fmadd(au[j], act_au[j], c_r);
                            }
                            if c_r == 0.0 {
                                continue;
                            }
                            let neg_cr = -c_r;
                            let fl_row = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
                            for t in 0..p_eff {
                                a_raw_buf[t] = fmadd(neg_cr, fl_row[t], a_raw_buf[t]);
                            }
                        }
                    }
                }
                let gn64 = overflow_safe_l2(a_raw_buf);
                if !gn64.is_finite() {
                    return CoverScanOut::GrayBand;
                }
                if gn64 <= 1e-12 * sf64.abs().max(1.0) {
                    if sf64_hi < -1e-9 {
                        return CoverScanOut::FailOut;
                    }
                    if !(const_err_ub.is_finite()
                        && sf64_lo > const_err_ub + 1e-9 + step_out * gn64)
                    {
                        if sf64.abs() <= 1e-9 {
                            return CoverScanOut::ConstZeroGrayBand;
                        }
                        return CoverScanOut::GrayBand;
                    }
                    exact_gn_opt = Some(gn64);
                } else {
                    exact_gn_opt = Some(gn64);
                    let inv_gn = 1.0 / gn64;
                    let viol_lo = (-sf64 - err_sf64) * inv_gn;
                    let viol_hi = (-sf64 + err_sf64) * inv_gn;
                    if viol_lo > 1e-5 {
                        return CoverScanOut::FailOut;
                    }
                    if viol_hi > 1e-5 {
                        return CoverScanOut::GrayBand;
                    }
                    let cos_n = (-sd64) * inv_gn;
                    let cos_err = err_sd64 * inv_gn + 1e-12;
                    if cos_n + cos_err > 0.999 {
                        if cos_n - cos_err <= 0.999 {
                            return CoverScanOut::GrayBand;
                        }
                        let sl_lo = sf64_lo * inv_gn;
                        let sl_hi = sf64_hi * inv_gn;
                        if sl_hi < step_out {
                            return CoverScanOut::FailOut;
                        }
                        if sl_lo < step_out {
                            return CoverScanOut::GrayBand;
                        }
                    }
                }
            }
        }

        if cov_rcut_alive {
            let sp64 = fmadd(r_cut, sd64, sf64);
            let err_sp64 =
                err_sf64 + r_cut * err_sd64 + 4.0 * u64_half * (sf64.abs() + r_cut * sd64.abs());
            let gn_ref = exact_gn_opt.unwrap_or(gn_ub);
            if sp64.is_finite()
                && err_sp64.is_finite()
                && row_raw_err_ub.is_finite()
                && sp64 - err_sp64 > row_raw_err_ub + 1e-9 * gn_ref
            {
                continue;
            }
            if sp64.is_finite() && err_sp64.is_finite() && sp64 + err_sp64 <= 0.0 {
                cov_rcut_alive = false;
                continue;
            }
            // Narrow `r_cut` gray band on this row: keep scanning remaining rows for `FailOut`,
            // then fall back to `rebuild_kkt_for_cover` if `cov_out` passes.
            rcut_gray = true;
        }
    }

    if cov_rcut_alive && rcut_gray {
        return CoverScanOut::GrayBand;
    }
    CoverScanOut::Pass {
        cov_rcut: cov_rcut_alive,
    }
}

/// Pointwise Tier-1 outward-facet (and optional `r_cut`-probe) coverage verification avoiding
/// `O(m * n * p)` halfspace matrix materialization in [`rebuild_kkt_for_cover`].
///
/// Computes `(lam_f, lam_d)` and `(u_f, u_d)` directly from [`factor_and_solve_tier1_active`]
/// (`O(k * n_red)` for Cholesky, zero `F_u` assembly!), checks domain box + domain polytope +
/// active duals in exact `f64`, and scans all `m_ineq` inactive constraints via `f32` SIMD +
/// exact `f64` tight-row resolution. 100% fail-closed: returns `None` on any Tier-2 escalation,
/// non-finite regime, or gray-band row so the caller falls back to [`rebuild_kkt_for_cover`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_key_covers_facet_pointwise(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    is_region: bool,
    theta_f: &[f64],
    facet_normal: &[f64],
    r_cut: f64,
    want_rcut_probe: bool,
    ws: &mut KktWorkspace,
) -> Option<(bool, bool)> {
    match verify_key_covers_facet_pointwise_detail(
        prob,
        key,
        is_region,
        theta_f,
        facet_normal,
        r_cut,
        want_rcut_probe,
        ws,
    ) {
        PointwiseCoverOut::Decided(co, cr) => Some((co, cr)),
        PointwiseCoverOut::Tier1AmbigConstZero | PointwiseCoverOut::Fallback => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_key_covers_facet_pointwise_detail(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    is_region: bool,
    theta_f: &[f64],
    facet_normal: &[f64],
    r_cut: f64,
    want_rcut_probe: bool,
    ws: &mut KktWorkspace,
) -> PointwiseCoverOut {
    let (n_red, m_ineq, p_eff) = (prob.n_red, prob.m_ineq, prob.p_eff);
    if n_red == 0
        || p_eff == 0
        || prob.l_h.is_none()
        || prob.cond_l_h > 1e4
        || !ws.pre.f32_soa_valid
        || theta_f.len() != p_eff
        || facet_normal.len() != p_eff
    {
        return PointwiseCoverOut::Fallback;
    }

    let step_out = (1e-3 * r_cut).clamp(1e-11, 1e-8);
    let mut cov_rcut_alive = want_rcut_probe && is_region;

    // 1. Domain box `[-1, 1]^p` exact check at `theta_f` and `theta_probe`.
    crate::kkt_polish::stack_or_heap_f64!(theta_probe, p_eff, 32);
    let (mut th_sq, mut fn_sq) = (0.0f64, 0.0f64);
    for j in 0..p_eff {
        let th = theta_f[j];
        let fnj = facet_normal[j];
        if !th.is_finite() || !fnj.is_finite() {
            return PointwiseCoverOut::Fallback;
        }
        th_sq = fmadd(th, th, th_sq);
        fn_sq = fmadd(fnj, fnj, fn_sq);
        if th - 1.0 > 1e-5 || (fnj > 0.999 && 1.0 - th < step_out) {
            return PointwiseCoverOut::Decided(false, false);
        }
        if -th - 1.0 > 1e-5 || (-fnj > 0.999 && 1.0 + th < step_out) {
            return PointwiseCoverOut::Decided(false, false);
        }
        let vp = fmadd(r_cut, fnj, th);
        theta_probe[j] = vp;
        if !vp.is_finite() || vp.abs() >= 1.0 - 1e-9 {
            cov_rcut_alive = false;
        }
    }

    // 2. Domain polytope `a_th_norm * theta <= b_th_norm` exact check.
    for c in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c * p_eff..(c + 1) * p_eff];
        let nrm = row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
        let rhs = prob.b_th_norm[c];
        if nrm <= 1e-14 * rhs.abs().max(1.0) {
            if rhs < -1e-9 {
                return PointwiseCoverOut::Decided(false, false);
            }
            continue;
        }
        let inv_n = 1.0 / nrm;
        let dot_f = neumaier_dot(row, theta_f);
        let viol = (dot_f - rhs) * inv_n;
        if !viol.is_finite() || viol > 1e-5 {
            return PointwiseCoverOut::Decided(false, false);
        }
        if neumaier_dot(row, facet_normal) * inv_n > 0.999 && (rhs - dot_f) * inv_n < step_out {
            return PointwiseCoverOut::Decided(false, false);
        }
        if cov_rcut_alive {
            let err_c = prob.b_th_norm_err.get(c).copied().unwrap_or(f64::INFINITY);
            let err = if err_c.is_finite() {
                err_c.max(4e-15)
            } else {
                f64::INFINITY
            };
            let sl_p = rhs - neumaier_dot(row, theta_probe);
            if !sl_p.is_finite() || !err.is_finite() || sl_p <= err + 1e-9 * nrm {
                cov_rcut_alive = false;
            }
        }
    }

    // 3. Tier-1 active-set factorization & dual law solve (`O(k^2)` via rank-1 or `O(k^3)` Gram/MGS).
    let solved = match factor_and_solve_tier1_active(prob, key, true, false, false, r_cut, ws, None)
    {
        Tier1ActiveOutcome::Solved(s) => s,
        Tier1ActiveOutcome::StructuralLicq(rec) => {
            ws.publish_local_licq(rec);
            return PointwiseCoverOut::Fallback;
        }
        Tier1ActiveOutcome::Escalate => return PointwiseCoverOut::Fallback,
    };

    let k = solved.k;
    let is_mgs = solved.is_mgs_qr();
    let pad_p4 = 1.0 + higham_gamma_kkt(p_eff + 4);
    let th_f_nrm = th_sq.sqrt() * pad_p4;
    let fn_nrm = fn_sq.sqrt() * pad_p4;
    let u64_half = 0.5 * f64::EPSILON;

    // 4. Active dual rows exact check + accumulate `(lam_f, lam_d)` and `u_f_fro_ub`.
    let mut stack_lam = [0.0f64; 192];
    let mut heap_lam = Vec::new();
    let lam_buf: &mut [f64] = if 2 * k <= 192 {
        &mut stack_lam[..2 * k]
    } else {
        heap_lam.resize(2 * k, 0.0);
        &mut heap_lam[..]
    };
    let (lam_f, lam_d) = lam_buf.split_at_mut(k);

    let mut dual_rcut_gray = false;
    let mut u_f_fro_ub = 0.0f64;
    let mut sum_g_lam_abs = 0.0f64;
    let mut sum_lam_f_abs = 0.0f64;
    let mut sum_lam_d_abs = 0.0f64;
    let mut sum_lam_f_mag = 0.0f64;
    let mut sum_lam_d_mag = 0.0f64;
    let d_fac_dw = if is_mgs {
        2.0 * ws.pre.whiten_c_w(prob)
    } else {
        0.0
    };
    let inv_r_fro = if is_mgs {
        if solved.inv_r_fro2.is_finite() {
            solved.inv_r_fro2.max(0.0).sqrt()
        } else {
            f64::INFINITY
        }
    } else {
        0.0
    };
    let k_sqrt = (k as f64).sqrt();

    {
        let t1 = &ws.tier1;
        let mgs = &ws.mgs;
        let pre = &*ws.pre;
        for r in 0..k {
            let fl_row = &t1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
            let gr = t1.g_lam_tilde[r];
            let gn = fl_row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
            if !gr.is_finite() || !gn.is_finite() {
                return PointwiseCoverOut::Fallback;
            }
            let dot_f = neumaier_dot(fl_row, theta_f);
            let dot_d = neumaier_dot(fl_row, facet_normal);
            let lf = gr + dot_f;
            if !lf.is_finite() || !dot_d.is_finite() {
                return PointwiseCoverOut::Fallback;
            }
            lam_f[r] = lf;
            lam_d[r] = dot_d;
            u_f_fro_ub += gn;
            sum_g_lam_abs += gr.abs();
            sum_lam_f_abs += lf.abs();
            sum_lam_d_abs += dot_d.abs();
            sum_lam_f_mag += gr.abs() + gn * th_f_nrm;
            sum_lam_d_mag += gn * fn_nrm;

            // Dual row is `(-fl_row) * theta <= gr`, so `a . theta_f - b = -lf` and `a . fn = -dot_d`.
            let dual_raw_err = || {
                if is_mgs {
                    let base = mgs.row_dual_base.get(r).copied().unwrap_or(f64::INFINITY);
                    let rinv_r = mgs.row_rinv_l2.get(r).copied().unwrap_or(f64::INFINITY);
                    base + d_fac_dw
                        * (1.0 + k_sqrt * rinv_r * inv_r_fro)
                        * (solved.active_w_input_scale + pre.u_shift_mag)
                        + 8.0 * ((p_eff + 4) as f64) * f64::EPSILON * (gn + gr.abs())
                } else {
                    solved.amp_dual
                        * (gn + gr.abs() + solved.active_w_input_scale + pre.u_shift_mag)
                }
            };
            if gn <= 1e-12 * gr.abs().max(1.0) {
                let raw_err = dual_raw_err();
                let lf_err = raw_err + 4.0 * u64_half * (gr.abs() + gn * th_f_nrm);
                if lf + lf_err < -1e-9 {
                    return PointwiseCoverOut::Decided(false, false);
                }
                let strict_pos =
                    raw_err.is_finite() && lf_err.is_finite() && lf - lf_err > step_out * gn + 1e-9;
                let exact_const_nonneg = gn <= 1e-14 * gr.abs().max(1.0)
                    && raw_err.is_finite()
                    && raw_err <= 1e-12
                    && gr >= -raw_err;
                if !(strict_pos || exact_const_nonneg) {
                    return PointwiseCoverOut::Fallback;
                }
                if cov_rcut_alive {
                    let sl_p = gr + neumaier_dot(fl_row, theta_probe);
                    if !sl_p.is_finite() || sl_p <= 1e-9 * gn {
                        cov_rcut_alive = false;
                    } else if !raw_err.is_finite() || sl_p <= raw_err + 1e-9 * gn {
                        dual_rcut_gray = true;
                    }
                }
                continue;
            }
            let inv_gn = 1.0 / gn;
            let viol = (-lf) * inv_gn;
            if !viol.is_finite() || viol > 1e-5 {
                return PointwiseCoverOut::Decided(false, false);
            }
            if (-dot_d) * inv_gn > 0.999 && lf * inv_gn < step_out {
                return PointwiseCoverOut::Decided(false, false);
            }
            if cov_rcut_alive {
                let sl_p = gr + neumaier_dot(fl_row, theta_probe);
                if !sl_p.is_finite() || sl_p <= 1e-9 * gn {
                    cov_rcut_alive = false;
                } else {
                    let raw_err = dual_raw_err();
                    if !raw_err.is_finite() || sl_p <= raw_err + 1e-9 * gn {
                        dual_rcut_gray = true;
                    }
                }
            }
        }
    }

    // 5. Compute `(u_f, u_d)` in `O(k * n_red)` (Cholesky, zero `F_u` build) or `O(n_red * p)` (MGS).
    let (u_f_nrm, u_d_nrm, err_uf_vec, err_ud_vec, u_fro_final, u_eff_ub) = {
        let pre = &*ws.pre;
        let t1 = &mut ws.tier1;
        t1.lazy.u0.resize(n_red, 0.0);
        t1.lazy.ud.resize(n_red, 0.0);
        let pad_n4 = 1.0 + higham_gamma_kkt(n_red + 4);
        if is_mgs {
            let (mut uf_sq, mut ud_sq, mut ef_sq, mut ed_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for j in 0..n_red {
                let row = &t1.f_u[j * p_eff..(j + 1) * p_eff];
                let (mut sf, mut sd) = (t1.g_u[j], 0.0f64);
                let (mut af, mut ad) = (t1.g_u[j].abs(), 0.0f64);
                for t in 0..p_eff {
                    let fv = row[t];
                    let fa = fv.abs();
                    sf = fmadd(fv, theta_f[t], sf);
                    sd = fmadd(fv, facet_normal[t], sd);
                    af = fmadd(fa, theta_f[t].abs(), af);
                    ad = fmadd(fa, facet_normal[t].abs(), ad);
                }
                t1.lazy.u0[j] = sf;
                t1.lazy.ud[j] = sd;
                uf_sq = fmadd(sf, sf, uf_sq);
                ud_sq = fmadd(sd, sd, ud_sq);
                ef_sq = fmadd(af, af, ef_sq);
                ed_sq = fmadd(ad, ad, ed_sq);
            }
            let g2p = higham_gamma_kkt(2 * p_eff + 4);
            (
                uf_sq.sqrt() * pad_n4,
                ud_sq.sqrt() * pad_n4,
                g2p * ef_sq.sqrt() * pad_n4,
                g2p * ed_sq.sqrt() * pad_n4,
                solved.u_f_fro,
                solved.u_eff_mag,
            )
        } else {
            t1.lazy.u0.fill(0.0);
            t1.lazy.ud.fill(0.0);
            for (r, &act_i) in t1.active_idx.iter().enumerate() {
                let neg_lf = -lam_f[r];
                let neg_ld = -lam_d[r];
                let au = &pre.a_u_unit[act_i * n_red..(act_i + 1) * n_red];
                for j in 0..n_red {
                    let a = au[j];
                    t1.lazy.u0[j] = fmadd(a, neg_lf, t1.lazy.u0[j]);
                    t1.lazy.ud[j] = fmadd(a, neg_ld, t1.lazy.ud[j]);
                }
            }
            let (mut uf_sq, mut ud_sq) = (0.0f64, 0.0f64);
            for j in 0..n_red {
                let sf = t1.lazy.u0[j];
                let sd = t1.lazy.ud[j];
                uf_sq = fmadd(sf, sf, uf_sq);
                ud_sq = fmadd(sd, sd, ud_sq);
            }
            let g_kp = higham_gamma_kkt(k + p_eff + 6);
            let u_fro_est = u_f_fro_ub * (1.0 + 4.0 * u64_half);
            let u_eff_est = u_fro_est * (p_eff as f64).sqrt()
                + sum_g_lam_abs
                + pre.u_shift_mag
                + solved.u_lam_contrib
                + solved.active_w_input_scale
                + 1e-30;
            (
                uf_sq.sqrt() * pad_n4,
                ud_sq.sqrt() * pad_n4,
                g_kp * (sum_lam_f_abs + sum_lam_f_mag),
                g_kp * (sum_lam_d_abs + sum_lam_d_mag),
                u_fro_est,
                u_eff_est,
            )
        }
    };

    // 6. Scan all inactive constraints via 8-wide `f32` SIMD + exact `f64` tight-row resolution.
    mark_active_flags(&mut ws.tier1.is_active, m_ineq, &ws.tier1.active_idx);
    let c_round = 4.0 * ((n_red + p_eff + 2) as f64) * f64::EPSILON;
    let out = scan_cover_inactive_f32(
        prob,
        &ws.pre,
        &mut ws.tier1,
        is_mgs,
        theta_f,
        facet_normal,
        u_f_nrm,
        u_d_nrm,
        err_uf_vec,
        err_ud_vec,
        th_f_nrm,
        fn_nrm,
        u_fro_final,
        u_eff_ub,
        solved.amp,
        c_round,
        r_cut,
        step_out,
        cov_rcut_alive && !dual_rcut_gray,
    );
    match out {
        CoverScanOut::Pass { cov_rcut } => {
            if cov_rcut_alive && dual_rcut_gray {
                PointwiseCoverOut::Fallback
            } else {
                PointwiseCoverOut::Decided(true, cov_rcut)
            }
        }
        CoverScanOut::FailOut => PointwiseCoverOut::Decided(false, false),
        CoverScanOut::ConstZeroGrayBand => PointwiseCoverOut::Tier1AmbigConstZero,
        CoverScanOut::GrayBand => PointwiseCoverOut::Fallback,
    }
}

pub(crate) fn rebuild_kkt_for_cover_opts(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    skip_tier1: bool,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    if let Some(sys) = ws.peek_cover_sys(prob, key) {
        return Some(sys.clone());
    }
    if prob.n_red == 0 {
        return Some(build_zero_dim_kkt_system(prob, key, false));
    }
    key.write_usize_indices(&mut ws.tier1.active_idx);
    if !skip_tier1 && prob.l_h.is_some() {
        match build_tier1_halfspaces(prob, key, ws, false, Tier1LawMode::CoverOnly, 1e-7, false) {
            Tier1BuildOutcome::Built(sys, _) => return Some(sys),
            Tier1BuildOutcome::StructuralLicq(rec) => ws.publish_local_licq(rec),
            Tier1BuildOutcome::BoxInfeasible(_, _) | Tier1BuildOutcome::Escalate => {}
        }
    }
    let prefer_ns = prob.cond_h < 1e13;
    build_tier2_system_only_ws(prob, key, prefer_ns, ws)
        .or_else(|| build_tier2_system_only_ws(prob, key, !prefer_ns, ws))
}

pub(crate) fn rebuild_kkt_for_cover(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    rebuild_kkt_for_cover_opts(prob, key, false, ws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::types::MpqpRaw;

    #[test]
    fn pointwise_cover_handles_constant_positive_and_negative_duals_without_fallback() {
        // min 0.5*(z0^2 + z1^2) - 2*z0 - theta*z1
        // s.t. z0 <= 0 (constant active dual lambda_0 = 2.0 > 0, zero theta-gradient!)
        //      z1 <= 0.5 (theta-dependent active dual lambda_1 = theta - 0.5)
        //      -z0 <= 5.0 (constant positive inactive slack = 5.0)
        let raw = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![-2.0, 0.0],
            f_th: vec![0.0, -1.0],
            a: vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
            b: vec![0.0, 0.5, 5.0],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-2.0],
            thmax: vec![2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut ws = KktWorkspace::new(&prob);

        // Active set {0, 1}: covers theta >= 0.5 (norm theta >= 0.25), with constant dual lam_0 = 2.0.
        let key_pos = ActiveSetKey::empty(prob.m_ineq)
            .with_inserted(0)
            .with_inserted(1);
        let res_pos = verify_key_covers_facet_pointwise(
            &prob,
            &key_pos,
            true,
            &[0.25],
            &[1.0],
            1e-6,
            true,
            &mut ws,
        );
        assert_eq!(res_pos, Some((true, true)));

        // Active set {2} (-z0 <= 5.0): constant negative dual lam_2 = -7.0 < 0 -> must reject cleanly.
        let key_neg = ActiveSetKey::empty(prob.m_ineq).with_inserted(2);
        let res_neg = verify_key_covers_facet_pointwise(
            &prob,
            &key_neg,
            true,
            &[0.0],
            &[1.0],
            1e-6,
            false,
            &mut ws,
        );
        assert_eq!(res_neg, Some((false, false)));
    }

    #[test]
    fn cover_cache_hits_invalidates_on_problem_change_and_evicts_cleanly() {
        let raw1 = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![1.0, -1.0],
            b: vec![0.5, 0.5],
            b_th: vec![0.0, 0.0],
            thmin: vec![-2.0],
            thmax: vec![2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let mut raw2 = raw1.clone();
        raw2.thmax = vec![3.0];
        let prob1 = NormalizedProblem::from_raw(&raw1).unwrap();
        let prob2 = NormalizedProblem::from_raw(&raw2).unwrap();
        let mut ws = KktWorkspace::new(&prob1);
        let key = ActiveSetKey::empty(prob1.m_ineq).with_inserted(0);
        let sys = rebuild_kkt_for_cover(&prob1, &key, &mut ws).unwrap();
        assert!(ws.peek_cover_sys(&prob1, &key).is_none());
        ws.stash_cover_sys(&prob1, sys);
        assert!(ws.peek_cover_sys(&prob1, &key).is_some());
        // Different problem domain must NOT hit stale cached halfspaces.
        assert!(ws.peek_cover_sys(&prob2, &key).is_none());
        // Memory-pressure eviction must clear cover_cache cleanly.
        ws.evict_optional_caches();
        assert!(ws.peek_cover_sys(&prob1, &key).is_none());
    }

    #[test]
    fn pointwise_cover_ill_cond_const_zero_dual_fails_closed_to_fallback() {
        // Regression: active dual with `gn == 0, gr == 0` under large `raw_err`
        // (`amp_dual * u_shift_mag >> 1e-12`) MUST return `Fallback`, never `Decided(true, ...)`.
        let raw = MpqpRaw {
            n: 3,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0, 1.0e8],
            f_th: vec![0.0, 0.0, 1.0],
            a: vec![1.0, 0.0, 0.0, 1.0, 1.0e-4, 0.0],
            b: vec![0.0, 0.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::empty(prob.m_ineq)
            .with_inserted(0)
            .with_inserted(1);
        let out = verify_key_covers_facet_pointwise_detail(
            &prob,
            &key,
            true,
            &[0.0],
            &[1.0],
            1e-6,
            false,
            &mut ws,
        );
        assert_eq!(
            out,
            PointwiseCoverOut::Fallback,
            "ill-conditioned gn==0, gr==0 active dual with raw_err >> 1e-12 must fail closed to Fallback, got {out:?}"
        );
    }
}
