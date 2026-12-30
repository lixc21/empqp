//! Cold-path 106-bit double-double (`Dd`) active-KKT affine law polish and halfspace assembly.
//!
//! # Architectural Boundary
//! Triggered exclusively on the cold path when `f64` Householder QR / saddle-point solvers with
//! 106-bit EFT iterative refinement leave a finite KKT residual above `1e-9` or facet cancellation
//! error above `0.25 * r_cut` due to `O(eps_mach / sigma_min(A_A))` nullspace angle drift or
//! intermediate 53-bit primal/dual truncation. Assembles the active KKT saddle system in 106-bit
//! `(hi, lo)` arithmetic using [`empqp_core::eft`] primitives, solves via power-of-2 equilibrated
//! complete-pivoted Gaussian elimination across `1 + p_eff` parameter columns (plus an optional
//! anchor column), evaluates and unit-normalizes active dual and inactive primal halfspaces
//! directly in 106-bit `Dd` without intermediate 53-bit truncation (in original coordinates when
//! `rank_eq == 0`, and in reduced coordinates when `rank_eq > 0`), rounds slopes to `f64`, and
//! aligns `(F, g)` intercepts in 106-bit precision (`align_anchored_row_f64`) so
//! `g + eft_dot(F, anchor)` cancels onto the 53-bit target without large-slope ULP loss.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, f64_dyadic_parts, quick_two_sum, two_prod, two_sum};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::kkt::{append_domain_rows, KktSystem, KktWorkspace, RowKind};
use crate::kkt_tier2_solve::Tier2Laws;

#[derive(Copy, Clone, Default)]
struct Dd(f64, f64);

impl Dd {
    #[inline(always)]
    fn from_f64(a: f64) -> Self {
        Self(a, 0.0)
    }

    #[inline(always)]
    fn mul_f64_pair(a: f64, b: f64) -> Self {
        let (p, e) = two_prod(a, b);
        Self(p, e)
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (s, e) = two_sum(self.0, rhs.0);
        let (s2, e2) = quick_two_sum(s, e + (self.1 + rhs.1));
        Self(s2, e2)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (p, e) = two_prod(self.0, rhs.0);
        let (s, l) = quick_two_sum(p, e + (self.0 * rhs.1 + self.1 * rhs.0));
        Self(s, l)
    }

    #[inline(always)]
    fn mul_pow2(self, sc: f64) -> Self {
        Self(self.0 * sc, self.1 * sc)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.0 / rhs.0;
        let r1 = self.sub(rhs.mul(Self(q1, 0.0)));
        let q2 = r1.0 / rhs.0;
        let r2 = r1.sub(rhs.mul(Self(q2, 0.0)));
        let q3 = r2.0 / rhs.0;
        let (s1, e1) = quick_two_sum(q1, q2);
        let (s2, e2) = two_sum(s1, q3);
        let (s3, e3) = quick_two_sum(s2, e1 + e2);
        Self(s3, e3)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        if self.0 <= 0.0 {
            return Self::default();
        }
        let x = self.0.sqrt();
        let x_dd = Self(x, 0.0);
        let diff = self.sub(x_dd.mul(x_dd));
        let (s, e) = quick_two_sum(x, diff.0 / (2.0 * x));
        let y = Self(s, e);
        let diff2 = self.sub(y.mul(y));
        y.add(Self(diff2.0 / (2.0 * s), 0.0))
    }

    #[inline(always)]
    fn abs_hi(self) -> f64 {
        self.0.abs()
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.0 + self.1
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite()
    }
}

#[inline(always)]
fn shift_f64_ulp(x: f64, delta: i32) -> f64 {
    if delta == 0 || !x.is_finite() || x.abs() <= 1e-290 {
        return x;
    }
    let shifted = if x > 0.0 {
        f64::from_bits((x.to_bits() as i64 + delta as i64) as u64)
    } else {
        -f64::from_bits(((-x).to_bits() as i64 - delta as i64) as u64)
    };
    if shifted.is_finite() {
        shifted
    } else {
        x
    }
}

#[inline(always)]
fn ulp_f64(x: f64) -> f64 {
    let ax = x.abs();
    if !ax.is_finite() || ax <= 1e-290 {
        return 0.0;
    }
    let up = f64::from_bits(ax.to_bits() + 1);
    if up.is_finite() {
        (up - ax).abs()
    } else {
        0.0
    }
}

#[inline(always)]
fn orig_f_terms(fn_val: f64, sc: f64, ctr: f64, tho: f64) -> (Dd, Dd) {
    if fn_val == 0.0 {
        return (Dd::default(), Dd::default());
    }
    // Match `NormalizedProblem::law_red_to_orig` exact `fn_val / sc`.
    let f_orig = fn_val / sc;
    (Dd::mul_f64_pair(f_orig, ctr), Dd::mul_f64_pair(f_orig, tho))
}

#[inline(always)]
fn coord_diff(fn_val: f64, apt_t: f64, sc_t: f64, ctr_t: f64, tho_t: f64) -> Dd {
    let sn_t = Dd::mul_f64_pair(fn_val, apt_t);
    let (tc_t, to_t) = orig_f_terms(fn_val, sc_t, ctr_t, tho_t);
    to_t.sub(tc_t).sub(sn_t)
}

fn detect_coord_period(f0: f64, apt_t: f64, sc_t: f64, ctr_t: f64, tho_t: f64, tol: f64) -> i32 {
    let d0 = coord_diff(f0, apt_t, sc_t, ctr_t, tho_t);
    let d_p1 = coord_diff(shift_f64_ulp(f0, 1), apt_t, sc_t, ctr_t, tho_t);
    let d_m1 = coord_diff(shift_f64_ulp(f0, -1), apt_t, sc_t, ctr_t, tho_t);
    let step_p1 = d_p1.sub(d0).abs_hi();
    let step_m1 = d_m1.sub(d0).abs_hi();
    if step_p1 <= 1e-3 * tol && step_m1 <= 1e-3 * tol {
        let d_p2 = coord_diff(shift_f64_ulp(f0, 2), apt_t, sc_t, ctr_t, tho_t);
        if d_p2.sub(d0).abs_hi() <= 2e-3 * tol {
            return 1;
        }
    }
    let d_scale = step_p1.max(step_m1).max(tol);
    let thresh = 1e-6 * d_scale;
    for p in 1..=12i32 {
        let dp = coord_diff(shift_f64_ulp(f0, p), apt_t, sc_t, ctr_t, tho_t);
        if dp.sub(d0).abs_hi() > thresh {
            continue;
        }
        let dm = coord_diff(shift_f64_ulp(f0, -p), apt_t, sc_t, ctr_t, tho_t);
        if dm.sub(d0).abs_hi() > thresh {
            continue;
        }
        let dp1 = coord_diff(shift_f64_ulp(f0, 1 + p), apt_t, sc_t, ctr_t, tho_t);
        if dp1.sub(d_p1).abs_hi() <= thresh {
            return p;
        }
    }
    0
}

fn spiral_offsets(r_lim: i32) -> Vec<i32> {
    let mut out = Vec::with_capacity((2 * r_lim + 1) as usize);
    out.push(0);
    for d in 1..=r_lim {
        out.push(d);
        out.push(-d);
    }
    out
}

#[derive(Clone, Copy)]
struct Stage1Entry {
    diff_f64: f64,
    diff_dd: Dd,
    shifts: [i8; 7],
    l1: u16,
}

#[cold]
#[inline(never)]
fn build_stage1_half(
    coords: &[(usize, i32)],
    work_f: &[f64],
    apt: &[f64],
    sc_v: &[f64],
    ctr_v: &[f64],
    tho_v: &[f64],
    init_diff: Dd,
) -> Vec<Stage1Entry> {
    let mut entries = vec![Stage1Entry {
        diff_f64: init_diff.to_f64(),
        diff_dd: init_diff,
        shifts: [0; 7],
        l1: 0,
    }];
    let mut pre = Vec::with_capacity(12);
    for (slot, &(t, p)) in coords.iter().enumerate() {
        pre.clear();
        let lo_m = -(p / 2);
        let hi_m = (p - 1) / 2;
        for m in lo_m..=hi_m {
            let ft = shift_f64_ulp(work_f[t], m);
            let cd = coord_diff(ft, apt[t], sc_v[t], ctr_v[t], tho_v[t]);
            pre.push((m, cd));
        }
        let mut next = Vec::with_capacity(entries.len() * pre.len());
        for &e in &entries {
            for &(m, cd) in &pre {
                let d = e.diff_dd.add(cd);
                let mut sh = e.shifts;
                sh[slot] = m as i8;
                next.push(Stage1Entry {
                    diff_f64: d.to_f64(),
                    diff_dd: d,
                    shifts: sh,
                    l1: e.l1 + m.unsigned_abs() as u16,
                });
            }
        }
        entries = next;
    }
    entries
}

#[derive(Clone, Copy)]
struct Stage2Entry {
    key_a: f64,
    bk: u32,
    sn: Dd,
    sc: Dd,
    so: Dd,
    df2: f64,
    shifts: [i16; 3],
    l1: u16,
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_stage2_half(
    coords: &[(usize, i32)],
    k_offs: &[i32],
    work_f: &[f64],
    orig_f: &[f64],
    apt: &[f64],
    sc_v: &[f64],
    ctr_v: &[f64],
    tho_v: &[f64],
    init_n: Dd,
    init_c: Dd,
    init_o: Dd,
    init_df2: f64,
) -> Vec<Stage2Entry> {
    let mut entries = vec![Stage2Entry {
        key_a: 0.0,
        bk: 0,
        sn: init_n,
        sc: init_c,
        so: init_o,
        df2: init_df2,
        shifts: [0; 3],
        l1: 0,
    }];
    let mut pre = Vec::with_capacity(k_offs.len());
    for (slot, &(t, p)) in coords.iter().enumerate() {
        pre.clear();
        for &k in k_offs {
            let m = k * p;
            let ft = shift_f64_ulp(work_f[t], m);
            let df = ft - orig_f[t];
            let sn_t = Dd::mul_f64_pair(ft, apt[t]);
            let (tc_t, to_t) = orig_f_terms(ft, sc_v[t], ctr_v[t], tho_v[t]);
            pre.push((m, sn_t, tc_t, to_t, df * df));
        }
        let mut next = Vec::with_capacity(entries.len() * pre.len());
        for &e in &entries {
            for &(m, sn_t, tc_t, to_t, d2_t) in &pre {
                let mut sh = e.shifts;
                sh[slot] = m as i16;
                next.push(Stage2Entry {
                    key_a: 0.0,
                    bk: 0,
                    sn: e.sn.add(sn_t),
                    sc: e.sc.add(tc_t),
                    so: e.so.add(to_t),
                    df2: e.df2 + d2_t,
                    shifts: sh,
                    l1: e.l1 + m.unsigned_abs() as u16,
                });
            }
        }
        entries = next;
    }
    entries
}

#[inline(always)]
fn g_from_target_and_dot(target_f64: f64, sn: Dd) -> f64 {
    let (s, e) = two_sum(target_f64, -sn.0);
    s + (e - sn.1)
}

#[inline(always)]
fn dd_rem_euclid_pow2(x: Dd, u_g: f64) -> f64 {
    if !x.0.is_finite() || !x.1.is_finite() || !u_g.is_finite() || u_g <= 0.0 {
        return 0.0;
    }
    // Exact signed `%` on both `Dd` components avoids losing remainder resolution near `-0`
    // when `|g| >= 2^52` (`u_g >= 1.0`).
    let mut r = (x.0 % u_g) + (x.1 % u_g);
    if r >= u_g {
        r -= u_g;
    } else if r <= -u_g {
        r += u_g;
    }
    if r < 0.0 {
        let wrapped = r + u_g;
        r = if wrapped >= u_g { 0.0 } else { wrapped };
    }
    r
}

fn build_bucket_offsets(nb: usize, bks: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut offsets = vec![0usize; nb + 1];
    for bk in bks {
        offsets[bk + 1] += 1;
    }
    for b in 0..nb {
        offsets[b + 1] += offsets[b];
    }
    offsets
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn update_best_tol_l1<T>(
    err: f64,
    tot_l1: u32,
    tol: f64,
    stop_err: f64,
    cand: T,
    best_err: &mut f64,
    best_l1: &mut u32,
    best: &mut Option<T>,
    hit_stop: &mut bool,
    skip_non_tol_if_hit: bool,
) {
    if err <= tol {
        if *best_err > tol || tot_l1 < *best_l1 || (tot_l1 == *best_l1 && err < *best_err) {
            *hit_stop = true;
            *best_l1 = tot_l1;
            *best_err = err;
            *best = Some(cand);
        }
    } else if (!skip_non_tol_if_hit || !*hit_stop) && err < *best_err {
        *best_err = err;
        *best_l1 = tot_l1;
        *best = Some(cand);
        if err <= stop_err {
            *hit_stop = true;
        }
    }
}

fn orig_ulp_pair(g_ref: f64, sc_ref: Dd, ctr_v: &[f64]) -> (f64, bool, f64, f64) {
    let has_nz = ctr_v.iter().any(|&c| c != 0.0);
    let g_orig = Dd::from_f64(g_ref).sub(sc_ref).to_f64();
    let u_go = if has_nz { ulp_f64(g_orig) } else { 0.0 };
    (ulp_f64(g_ref), has_nz, g_orig, u_go)
}

/// Compensate single-`f64` intercept quantization when `||F * apt|| >> |target|` by adjusting
/// active slope entries within a few ULPs so `g + eft_dot(F, apt)` cancels onto `target_f64`
/// to 53-bit precision in both normalized and original coordinates, optimizing
/// `pt_err(apt) + ball_radius * ||F - F_0||_2`.
pub(crate) fn align_anchored_row_f64_with_radius(
    row_f: &mut [f64],
    target_f64: f64,
    apt: &[f64],
    orig_ctx: Option<(&[f64], &[f64], &[f64])>,
    ball_radius: f64,
) -> f64 {
    let p_eff = apt.len();
    let r_b = if ball_radius.is_finite() && ball_radius > 0.0 {
        ball_radius
    } else {
        0.0
    };
    let orig_f = row_f.to_vec();
    let target_dd = Dd::from_f64(target_f64);
    let df2_slice = |rf: &[f64]| -> f64 {
        if r_b == 0.0 {
            return 0.0;
        }
        let mut s = 0.0f64;
        for t in 0..p_eff {
            let d = rf[t] - orig_f[t];
            s = fmadd(d, d, s);
        }
        s
    };
    let eval_full = |rf: &[f64]| -> (Dd, Dd, Dd) {
        let (fh, fl) = eft_dot(rf, apt);
        let sn = Dd(fh, fl);
        if let Some((sc_v, ctr_v, tho_v)) = orig_ctx {
            let mut sc = Dd::default();
            let mut so = Dd::default();
            for t in 0..p_eff {
                let (tc, to) = orig_f_terms(rf[t], sc_v[t], ctr_v[t], tho_v[t]);
                sc = sc.add(tc);
                so = so.add(to);
            }
            (sn, sc, so)
        } else {
            (sn, Dd::default(), Dd::default())
        }
    };
    let eval_err = |sn: Dd, sc: Dd, so: Dd, df2: f64| -> (f64, f64) {
        let g_cand = g_from_target_and_dot(target_f64, sn);
        if !g_cand.is_finite() {
            return (f64::INFINITY, g_cand);
        }
        let (sh, sl) = two_sum(g_cand, sn.0);
        let zn = sh + (sl + sn.1);
        let en = (zn - target_f64).abs();
        let pt_err = if orig_ctx.is_some() {
            let g_orig = Dd::from_f64(g_cand).sub(sc).to_f64();
            let (oh, ol) = two_sum(g_orig, so.0);
            let zo = oh + (ol + so.1);
            en.max((zo - target_f64).abs())
        } else {
            en
        };
        let err = if r_b > 0.0 {
            fmadd(r_b, df2.max(0.0).sqrt(), pt_err)
        } else {
            pt_err
        };
        if err.is_finite() {
            (err, g_cand)
        } else {
            (f64::INFINITY, g_cand)
        }
    };

    let (sn0, sc0, so0) = eval_full(row_f);
    let (mut best_err, mut best_g) = eval_err(sn0, sc0, so0, 0.0);
    let tol = 1e-15 * (target_f64.abs() + 1.0);
    if best_err <= tol || p_eff < 2 {
        return best_g;
    }

    let gate = 1.0;
    let mut elig: Vec<usize> = (0..p_eff)
        .filter(|&t| {
            let base_ok = row_f[t].is_finite()
                && row_f[t].abs() > gate
                && apt[t].is_finite()
                && apt[t].abs() > 1e-6;
            if !base_ok {
                return false;
            }
            if let Some((sc_v, ctr_v, tho_v)) = orig_ctx {
                sc_v[t].is_finite()
                    && sc_v[t] != 0.0
                    && ctr_v[t].is_finite()
                    && tho_v[t].is_finite()
            } else {
                true
            }
        })
        .collect();
    if elig.is_empty() {
        return best_g;
    }
    elig.sort_by(|&a, &b| {
        (row_f[b] * apt[b])
            .abs()
            .total_cmp(&(row_f[a] * apt[a]).abs())
    });

    let mut work_f = row_f.to_vec();

    let step_coord = |wf: &[f64], c: usize, m: i32, st: (Dd, Dd, Dd, f64)| -> (Dd, Dd, Dd, f64) {
        let f = shift_f64_ulp(wf[c], m);
        let d = f - orig_f[c];
        let (sc, so) = if let Some((sc_v, ctr_v, tho_v)) = orig_ctx {
            let (tc, to) = orig_f_terms(f, sc_v[c], ctr_v[c], tho_v[c]);
            (st.1.add(tc), st.2.add(to))
        } else {
            (st.1, st.2)
        };
        (
            st.0.add(Dd::mul_f64_pair(f, apt[c])),
            sc,
            so,
            fmadd(d, d, st.3),
        )
    };
    let accum_base_excl = |wf: &[f64], excl: &[usize]| -> (Dd, Dd, Dd, f64) {
        let mut acc = (Dd::default(), Dd::default(), Dd::default(), 0.0);
        for t in 0..p_eff {
            if !excl.contains(&t) {
                acc = step_coord(wf, t, 0, acc);
            }
        }
        acc
    };
    let build_spiral_pairs = |wf: &[f64],
                              offs: &[i32],
                              ca: usize,
                              cb: usize,
                              base: (Dd, Dd, Dd, f64),
                              sort_l1: bool|
     -> Vec<(Dd, Dd, Dd, f64, i32, i32, u16)> {
        let mut out = Vec::with_capacity(offs.len() * offs.len());
        for &ma in offs {
            let st_a = step_coord(wf, ca, ma, base);
            for &mb in offs {
                let (sn, sc, so, df2) = step_coord(wf, cb, mb, st_a);
                out.push((sn, sc, so, df2, ma, mb, (ma.abs() + mb.abs()) as u16));
            }
        }
        if sort_l1 {
            out.sort_unstable_by(|a, b| {
                a.6.cmp(&b.6)
                    .then_with(|| a.4.abs().max(a.5.abs()).cmp(&b.4.abs().max(b.5.abs())))
            });
        }
        out
    };
    let try_commit_cand =
        |cand_f: &[f64], row_f: &mut [f64], best_err: &mut f64, best_g: &mut f64| -> bool {
            let (sn_c, sc_c, so_c) = eval_full(cand_f);
            let (err_c, g_c) = eval_err(sn_c, sc_c, so_c, df2_slice(cand_f));
            if err_c < *best_err {
                row_f.copy_from_slice(cand_f);
                *best_err = err_c;
                *best_g = g_c;
                return *best_err <= tol;
            }
            false
        };
    let try_commit_quad = |wf: &[f64],
                           coords: [usize; 4],
                           quad: Option<(i32, i32, i32, i32)>,
                           row_f: &mut [f64],
                           best_err: &mut f64,
                           best_g: &mut f64| {
        if let Some((m0, m1, m2, m3)) = quad {
            let mut cand_f = wf.to_vec();
            for (c, m) in coords.into_iter().zip([m0, m1, m2, m3]) {
                cand_f[c] = shift_f64_ulp(cand_f[c], m);
            }
            let _ = try_commit_cand(&cand_f, row_f, best_err, best_g);
        }
    };
    let greedy_align_elig = |work_f: &mut [f64], sc_v: &[f64], ctr_v: &[f64], tho_v: &[f64]| {
        for &t in &elig {
            let (mut best_m, mut best_d) = (0i32, f64::INFINITY);
            for m in -4..=4 {
                let d = coord_diff(
                    shift_f64_ulp(row_f[t], m),
                    apt[t],
                    sc_v[t],
                    ctr_v[t],
                    tho_v[t],
                )
                .abs_hi();
                if d < best_d {
                    best_d = d;
                    best_m = m;
                }
            }
            work_f[t] = shift_f64_ulp(row_f[t], best_m);
        }
    };
    if elig.len() < 4 {
        if let Some((sc_v, ctr_v, tho_v)) = orig_ctx {
            greedy_align_elig(&mut work_f, sc_v, ctr_v, tho_v);
            if try_commit_cand(&work_f, row_f, &mut best_err, &mut best_g) {
                return best_g;
            }
        }
        let (c0, c1_opt) = (elig[0], elig.get(1).copied());
        let excl = [c0, c1_opt.unwrap_or(c0)];
        let base = accum_base_excl(&work_f, &excl);
        let offs0 = spiral_offsets(32);
        let offs1 = if c1_opt.is_some() {
            spiral_offsets(32)
        } else {
            vec![0]
        };
        let (mut best_pair, mut best_pair_err) = (None, best_err);
        'small_search: for &m0 in &offs0 {
            let st0 = step_coord(&work_f, c0, m0, base);
            for &m1 in &offs1 {
                let (sn_t, sc_t, so_t, df2_t) = match c1_opt {
                    Some(c1) => step_coord(&work_f, c1, m1, st0),
                    None => st0,
                };
                let (err, _) = eval_err(sn_t, sc_t, so_t, df2_t);
                if err < best_pair_err {
                    best_pair_err = err;
                    best_pair = Some((m0, m1));
                    if best_pair_err <= tol {
                        break 'small_search;
                    }
                }
            }
        }
        if let Some((m0, m1)) = best_pair {
            let mut cand_f = work_f;
            cand_f[c0] = shift_f64_ulp(cand_f[c0], m0);
            if let Some(c1) = c1_opt {
                cand_f[c1] = shift_f64_ulp(cand_f[c1], m1);
            }
            let _ = try_commit_cand(&cand_f, row_f, &mut best_err, &mut best_g);
        }
        return best_g;
    }

    if let Some((sc_v, ctr_v, tho_v)) = orig_ctx {
        // 1. Per-coordinate exact period detection for `coord_diff(t, f_t)`.
        let mut periodic_elig: Vec<(usize, i32)> = Vec::with_capacity(elig.len());
        for &t in &elig {
            let p = detect_coord_period(row_f[t], apt[t], sc_v[t], ctr_v[t], tho_v[t], tol);
            if (1..=12).contains(&p) {
                periodic_elig.push((t, p));
            }
        }

        // 2. Periodic Two-Stage Exact Decoupling when `>= 4` eligible coords have `1 <= P_t <= 12`.
        if periodic_elig.len() >= 4 {
            // Stage 1: Kill `diff = (so - sc) - sn` across up to 7 periodic coords (`P_t >= 2`).
            let (mut left_c, mut right_c) = (Vec::new(), Vec::new());
            let (mut prod_l, mut prod_r) = (1usize, 1usize);
            for &(t, p) in &periodic_elig {
                if p < 2 || left_c.len() + right_c.len() >= 7 {
                    continue;
                }
                let pu = p as usize;
                let (first, first_p, sec, sec_p) = if prod_l <= prod_r {
                    (&mut left_c, &mut prod_l, &mut right_c, &mut prod_r)
                } else {
                    (&mut right_c, &mut prod_r, &mut left_c, &mut prod_l)
                };
                if first_p.saturating_mul(pu) <= 2048 {
                    first.push((t, p));
                    *first_p *= pu;
                } else if sec_p.saturating_mul(pu) <= 2048 {
                    sec.push((t, p));
                    *sec_p *= pu;
                }
            }

            let mut in_stage1 = vec![false; p_eff];
            for &(t, _) in left_c.iter().chain(right_c.iter()) {
                in_stage1[t] = true;
            }
            for &t in &elig {
                if in_stage1[t] {
                    continue;
                }
                let best_m = (-4..=4)
                    .min_by(|&a, &b| {
                        let da = coord_diff(
                            shift_f64_ulp(row_f[t], a),
                            apt[t],
                            sc_v[t],
                            ctr_v[t],
                            tho_v[t],
                        )
                        .abs_hi();
                        let db = coord_diff(
                            shift_f64_ulp(row_f[t], b),
                            apt[t],
                            sc_v[t],
                            ctr_v[t],
                            tho_v[t],
                        )
                        .abs_hi();
                        da.total_cmp(&db)
                    })
                    .unwrap_or(0);
                work_f[t] = shift_f64_ulp(row_f[t], best_m);
            }

            if !left_c.is_empty() {
                let mut base_diff = Dd::default();
                for t in 0..p_eff {
                    if !in_stage1[t] {
                        base_diff = base_diff
                            .add(coord_diff(work_f[t], apt[t], sc_v[t], ctr_v[t], tho_v[t]));
                    }
                }
                let entries_l =
                    build_stage1_half(&left_c, &work_f, apt, sc_v, ctr_v, tho_v, Dd::default());
                let mut entries_r =
                    build_stage1_half(&right_c, &work_f, apt, sc_v, ctr_v, tho_v, base_diff);
                entries_r.sort_unstable_by(|a, b| a.diff_f64.total_cmp(&b.diff_f64));

                let (mut best_abs_diff, mut best_l1) = (f64::INFINITY, u32::MAX);
                let (mut best_l_sh, mut best_r_sh, mut found_s1) = ([0i8; 7], [0i8; 7], false);
                for el in &entries_l {
                    let idx = entries_r.partition_point(|er| er.diff_f64 < -el.diff_f64);
                    for er in &entries_r[idx.saturating_sub(2)..(idx + 2).min(entries_r.len())] {
                        let abs_d = el.diff_dd.add(er.diff_dd).abs_hi();
                        let l1 = el.l1 as u32 + er.l1 as u32;
                        let better = if abs_d <= 0.25 * tol && best_abs_diff <= 0.25 * tol {
                            l1 < best_l1 || (l1 == best_l1 && abs_d < best_abs_diff)
                        } else {
                            abs_d < best_abs_diff || (abs_d == best_abs_diff && l1 < best_l1)
                        };
                        if better {
                            best_abs_diff = abs_d;
                            best_l1 = l1;
                            best_l_sh = el.shifts;
                            best_r_sh = er.shifts;
                            found_s1 = true;
                        }
                    }
                }
                if found_s1 {
                    for (slot, &(t, _)) in left_c.iter().enumerate() {
                        work_f[t] = shift_f64_ulp(work_f[t], best_l_sh[slot] as i32);
                    }
                    for (slot, &(t, _)) in right_c.iter().enumerate() {
                        work_f[t] = shift_f64_ulp(work_f[t], best_r_sh[slot] as i32);
                    }
                }
            }

            let (sn_w, sc_w, so_w) = eval_full(&work_f);
            let (_, g_w) = eval_err(sn_w, sc_w, so_w, df2_slice(&work_f));
            if try_commit_cand(&work_f, row_f, &mut best_err, &mut best_g) {
                return best_g;
            }

            // Stage 2: Kill `en` and `eo` stepping ONLY in multiples of `P_t` (`diff` invariant).
            let (u_g, has_nonzero_ctr, g_orig_w, u_go) = orig_ulp_pair(g_w, sc_w, ctr_v);
            let need_n_mod = u_g > tol;
            let need_o_mod = has_nonzero_ctr && u_go > tol;
            if need_n_mod || need_o_mod {
                let diff_w = so_w.sub(sc_w).sub(sn_w).to_f64();
                let half_d = if need_n_mod {
                    (0.5 * diff_w).clamp(-0.49 * u_g, 0.49 * u_g)
                } else {
                    0.0
                };
                let tgt_n = target_dd.sub(Dd::from_f64(g_w)).sub(Dd::from_f64(half_d));
                let use_2d_o = need_n_mod && need_o_mod;
                let tgt_o = if need_o_mod {
                    let e_o = diff_w - half_d;
                    let r_o = e_o.clamp(-0.49 * u_go, 0.49 * u_go);
                    target_dd
                        .sub(Dd::from_f64(g_orig_w))
                        .add(Dd::from_f64(e_o - r_o))
                } else {
                    Dd::default()
                };
                let pre_s2_best = best_err;
                let stage2_stop = tol.max(0.55 * diff_w.abs()).min(pre_s2_best);

                let (h1_coords, h2_coords, k_lims): (Vec<(usize, i32)>, Vec<(usize, i32)>, &[i32]) =
                    if periodic_elig.len() >= 6 {
                        (
                            vec![periodic_elig[0], periodic_elig[2], periodic_elig[4]],
                            vec![periodic_elig[1], periodic_elig[3], periodic_elig[5]],
                            if use_2d_o { &[2, 4, 5] } else { &[2, 4] },
                        )
                    } else {
                        (
                            vec![periodic_elig[0], periodic_elig[2]],
                            vec![periodic_elig[1], periodic_elig[3]],
                            &[4, 8, 12],
                        )
                    };

                let s2_excl: Vec<usize> = h1_coords
                    .iter()
                    .chain(h2_coords.iter())
                    .map(|&(t, _)| t)
                    .collect();
                let (base_n, base_c, base_o, base_df2) = accum_base_excl(&work_f, &s2_excl);

                let mut best_s2: Option<([i16; 3], [i16; 3])> = None;
                let (mut best_s2_err, mut best_s2_l1) = (pre_s2_best, u32::MAX);
                for &k_lim in k_lims {
                    let k_offs = spiral_offsets(k_lim);
                    let mut h1 = build_stage2_half(
                        &h1_coords,
                        &k_offs,
                        &work_f,
                        &orig_f,
                        apt,
                        sc_v,
                        ctr_v,
                        tho_v,
                        Dd::default(),
                        Dd::default(),
                        Dd::default(),
                        0.0,
                    );
                    h1.sort_unstable_by(|a, b| {
                        a.l1.cmp(&b.l1).then_with(|| {
                            let max3 = |s: [i16; 3]| s[0].abs().max(s[1].abs()).max(s[2].abs());
                            max3(a.shifts).cmp(&max3(b.shifts))
                        })
                    });
                    let mut h2 = build_stage2_half(
                        &h2_coords, &k_offs, &work_f, &orig_f, apt, sc_v, ctr_v, tho_v, base_n,
                        base_c, base_o, base_df2,
                    );

                    let mut consider_pair =
                        |e1: &Stage2Entry, e2: &Stage2Entry, hit_stop: &mut bool| {
                            let (err, _) = eval_err(
                                e1.sn.add(e2.sn),
                                e1.sc.add(e2.sc),
                                e1.so.add(e2.so),
                                e1.df2 + e2.df2,
                            );
                            update_best_tol_l1(
                                err,
                                e1.l1 as u32 + e2.l1 as u32,
                                tol,
                                stage2_stop,
                                (e1.shifts, e2.shifts),
                                &mut best_s2_err,
                                &mut best_s2_l1,
                                &mut best_s2,
                                hit_stop,
                                false,
                            );
                        };
                    if !use_2d_o {
                        let (mod_u, tgt_1d) = if need_n_mod {
                            (u_g, tgt_n)
                        } else {
                            (u_go, tgt_o)
                        };
                        for e in &mut h2 {
                            e.key_a =
                                dd_rem_euclid_pow2(if need_n_mod { e.sn } else { e.so }, mod_u);
                        }
                        h2.sort_unstable_by(|a, b| {
                            a.key_a.total_cmp(&b.key_a).then_with(|| a.l1.cmp(&b.l1))
                        });
                        for e1 in &h1 {
                            let need = dd_rem_euclid_pow2(
                                tgt_1d.sub(if need_n_mod { e1.sn } else { e1.so }),
                                mod_u,
                            );
                            let idx = h2.partition_point(|x| x.key_a < need);
                            let mut hit_stop = false;
                            for e2 in h2[idx.saturating_sub(4)..(idx + 4).min(h2.len())]
                                .iter()
                                .chain(h2.iter().take(2))
                                .chain(h2.iter().rev().take(2))
                            {
                                consider_pair(e1, e2, &mut hit_stop);
                            }
                            if hit_stop {
                                break;
                            }
                        }
                    } else {
                        let n2 = h2.len();
                        let nb = ((n2 as f64) * (u_g / u_go))
                            .sqrt()
                            .round()
                            .clamp(1.0, (n2 / 2).max(1) as f64)
                            as usize;
                        for e in &mut h2 {
                            let rem_n = dd_rem_euclid_pow2(e.sn, u_g);
                            e.bk = ((rem_n / u_g) * nb as f64)
                                .floor()
                                .clamp(0.0, (nb - 1) as f64)
                                as u32;
                            e.key_a = dd_rem_euclid_pow2(e.so, u_go);
                        }
                        h2.sort_unstable_by(|a, b| {
                            a.bk.cmp(&b.bk)
                                .then_with(|| a.key_a.total_cmp(&b.key_a))
                                .then_with(|| a.l1.cmp(&b.l1))
                        });
                        let offsets = build_bucket_offsets(nb, h2.iter().map(|e| e.bk as usize));
                        let win = if nb == 1 { 4usize } else { 2usize };
                        for e1 in &h1 {
                            let need_n = dd_rem_euclid_pow2(tgt_n.sub(e1.sn), u_g);
                            let need_o = dd_rem_euclid_pow2(tgt_o.sub(e1.so), u_go);
                            let bk0 = ((need_n / u_g) * nb as f64)
                                .floor()
                                .clamp(0.0, (nb - 1) as f64)
                                as usize;
                            let (bks, n_bks) = if nb == 1 {
                                ([0, 0, 0], 1)
                            } else if nb == 2 {
                                ([0, 1, 0], 2)
                            } else {
                                ([(bk0 + nb - 1) % nb, bk0, (bk0 + 1) % nb], 3)
                            };
                            let mut hit_stop = false;
                            for &bk in &bks[..n_bks] {
                                let slice = &h2[offsets[bk]..offsets[bk + 1]];
                                if slice.is_empty() {
                                    continue;
                                }
                                let idx = slice.partition_point(|x| x.key_a < need_o);
                                for e2 in slice
                                    [idx.saturating_sub(win)..(idx + win).min(slice.len())]
                                    .iter()
                                    .chain(slice.first())
                                    .chain(slice.last())
                                {
                                    consider_pair(e1, e2, &mut hit_stop);
                                }
                            }
                            if hit_stop {
                                break;
                            }
                        }
                    }

                    if best_s2.is_some() && best_s2_err <= stage2_stop {
                        break;
                    }
                }

                if let Some((s1, s2)) = best_s2 {
                    let mut cand_f = work_f.clone();
                    for (slot, &(t, _)) in h1_coords.iter().enumerate() {
                        cand_f[t] = shift_f64_ulp(work_f[t], s1[slot] as i32);
                    }
                    for (slot, &(t, _)) in h2_coords.iter().enumerate() {
                        cand_f[t] = shift_f64_ulp(work_f[t], s2[slot] as i32);
                    }
                    if try_commit_cand(&cand_f, row_f, &mut best_err, &mut best_g) {
                        return best_g;
                    }
                }
            }
        } else {
            // Fewer than 4 periodic coords: greedily align each eligible coord before fallback.
            greedy_align_elig(&mut work_f, sc_v, ctr_v, tho_v);
            if try_commit_cand(&work_f, row_f, &mut best_err, &mut best_g) {
                return best_g;
            }
        }

        // 3. Aperiodic 2D-Bucketed Fallback on `(floor(diff / B_w), sn mod u_g or so mod u_go)`.
        let fallback_thresh = tol.max(1e-14 * (1.0 + target_f64.abs()));
        if best_err > fallback_thresh {
            work_f.copy_from_slice(row_f);
            let coords = [elig[0], elig[2], elig[1], elig[3]];
            let base = accum_base_excl(&work_f, &coords);
            let (sn_w, sc_w, _) = eval_full(&work_f);
            let g_ref = g_from_target_and_dot(target_f64, sn_w);
            let (u_g, has_nonzero_ctr, g_orig_ref, u_go) = orig_ulp_pair(g_ref, sc_w, ctr_v);
            let (mod_u, use_orig_mod, tgt_rem) = if u_g > tol {
                (u_g, false, target_dd.sub(Dd::from_f64(g_ref)))
            } else if u_go > tol {
                (u_go, true, target_dd.sub(Dd::from_f64(g_orig_ref)))
            } else {
                (0.0, false, Dd::default())
            };
            let use_mod = mod_u > tol;
            let mut best_quad: Option<(i32, i32, i32, i32)> = None;
            let mut best_s3_err = best_err;

            for r_lim in [8i32, 22i32] {
                let offs = spiral_offsets(r_lim);
                let h1 = build_spiral_pairs(
                    &work_f,
                    &offs,
                    coords[0],
                    coords[1],
                    (Dd::default(), Dd::default(), Dd::default(), 0.0),
                    true,
                );
                let raw_h2 = build_spiral_pairs(&work_f, &offs, coords[2], coords[3], base, false);
                let mut h2 = Vec::with_capacity(raw_h2.len());
                let (mut diff_min, mut diff_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for (sn, sc, so, df2, m2, m3, l1) in raw_h2 {
                    let diff = so.sub(sc).sub(sn).to_f64();
                    if diff.is_finite() {
                        diff_min = diff_min.min(diff);
                        diff_max = diff_max.max(diff);
                        let rem_key = if use_mod {
                            dd_rem_euclid_pow2(if use_orig_mod { so } else { sn }, mod_u)
                        } else {
                            diff
                        };
                        h2.push((0u32, rem_key, diff, sn, sc, so, df2, m2, m3, l1));
                    }
                }
                if h2.is_empty() {
                    continue;
                }
                let n2 = h2.len();
                let w_d = (diff_max - diff_min).max(0.0);
                let (nb, b_w) = if w_d <= tol {
                    (1usize, 1.0f64)
                } else if !use_mod {
                    let nb = (n2 / 2).max(1);
                    (nb, w_d / nb as f64)
                } else {
                    let nb = ((n2 as f64) * (w_d / mod_u))
                        .sqrt()
                        .round()
                        .clamp(1.0, (n2 / 2).max(1) as f64) as usize;
                    (nb, w_d / nb as f64)
                };
                if nb > 1 {
                    for e in &mut h2 {
                        e.0 = ((e.2 - diff_min) / b_w).floor().clamp(0.0, (nb - 1) as f64) as u32;
                    }
                }
                h2.sort_unstable_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.total_cmp(&b.1))
                        .then_with(|| a.9.cmp(&b.9))
                });
                let offsets = build_bucket_offsets(nb, h2.iter().map(|e| e.0 as usize));
                let win = if has_nonzero_ctr || nb == 1 { 4 } else { 2 };

                'aperiodic_2d: for &(sn1, sc1, so1, df2_1, m0, m1, _) in &h1 {
                    let d1 = so1.sub(sc1).sub(sn1).to_f64();
                    if !d1.is_finite() {
                        continue;
                    }
                    let tgt_d = -d1;
                    let need_key = if use_mod {
                        dd_rem_euclid_pow2(tgt_rem.sub(if use_orig_mod { so1 } else { sn1 }), mod_u)
                    } else {
                        tgt_d
                    };
                    let (b_lo, b_hi) = if nb == 1 {
                        (0usize, 0usize)
                    } else {
                        let raw = ((tgt_d - diff_min) / b_w).floor();
                        if !raw.is_finite() {
                            continue;
                        }
                        let bk0 = raw.clamp(-1.0, nb as f64) as isize;
                        (
                            (bk0 - 1).max(0) as usize,
                            (bk0 + 1).min(nb as isize - 1) as usize,
                        )
                    };
                    for bk in b_lo..=b_hi {
                        let slice = &h2[offsets[bk]..offsets[bk + 1]];
                        if slice.is_empty() {
                            continue;
                        }
                        let idx = slice.partition_point(|x| x.1 < need_key);
                        for &(.., sn2, sc2, so2, df2_2, m2, m3, _) in slice
                            [idx.saturating_sub(win)..(idx + win).min(slice.len())]
                            .iter()
                            .chain(slice.first().filter(|_| use_mod))
                            .chain(slice.last().filter(|_| use_mod))
                        {
                            let (err, _) =
                                eval_err(sn1.add(sn2), sc1.add(sc2), so1.add(so2), df2_1 + df2_2);
                            if err < best_s3_err {
                                best_s3_err = err;
                                best_quad = Some((m0, m1, m2, m3));
                                if best_s3_err <= tol {
                                    break 'aperiodic_2d;
                                }
                            }
                        }
                    }
                }
                if best_s3_err <= tol {
                    break;
                }
            }
            try_commit_quad(
                &work_f,
                coords,
                best_quad,
                row_f,
                &mut best_err,
                &mut best_g,
            );
        }
        return best_g;
    }

    // 4. Dual rows (`orig_ctx.is_none()`): spiral order escalating `r_lim in [4, 8, 16, 24]`.
    let u_g = ulp_f64(best_g);
    if u_g <= tol {
        return best_g;
    }
    let coords = [elig[0], elig[2], elig[1], elig[3]];
    let base = accum_base_excl(&work_f, &coords);
    let tgt_rem = target_dd.sub(Dd::from_f64(best_g));
    let mut best_quad: Option<(i32, i32, i32, i32)> = None;
    let (mut best_s4_err, mut best_s4_l1) = (best_err, u32::MAX);

    for r_lim in [4i32, 8i32, 16i32, 24i32] {
        let offs = spiral_offsets(r_lim);
        let h1 = build_spiral_pairs(
            &work_f,
            &offs,
            coords[0],
            coords[1],
            (Dd::default(), Dd::default(), Dd::default(), 0.0),
            true,
        );
        let mut h2: Vec<(f64, Dd, f64, i32, i32, u16)> =
            build_spiral_pairs(&work_f, &offs, coords[2], coords[3], base, false)
                .into_iter()
                .map(|(sn, _, _, df2, m2, m3, l1)| {
                    (dd_rem_euclid_pow2(sn, u_g), sn, df2, m2, m3, l1)
                })
                .collect();
        h2.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.5.cmp(&b.5)));

        for &(sn1, _, _, df2_1, m0, m1, l1_1) in &h1 {
            let need = dd_rem_euclid_pow2(tgt_rem.sub(sn1), u_g);
            let idx = h2.partition_point(|x| x.0 < need);
            let mut hit_tol = false;
            for &(_, sn2, df2_2, m2, m3, l1_2) in h2[idx.saturating_sub(6)..(idx + 6).min(h2.len())]
                .iter()
                .chain(h2.iter().take(2))
                .chain(h2.iter().rev().take(2))
            {
                let (err, _) = eval_err(sn1.add(sn2), Dd::default(), Dd::default(), df2_1 + df2_2);
                update_best_tol_l1(
                    err,
                    l1_1 as u32 + l1_2 as u32,
                    tol,
                    tol,
                    (m0, m1, m2, m3),
                    &mut best_s4_err,
                    &mut best_s4_l1,
                    &mut best_quad,
                    &mut hit_tol,
                    true,
                );
            }
            if hit_tol {
                break;
            }
        }
        if best_s4_err <= tol {
            break;
        }
    }

    try_commit_quad(
        &work_f,
        coords,
        best_quad,
        row_f,
        &mut best_err,
        &mut best_g,
    );
    best_g
}

#[inline]
fn pow2_recip_scale(v_max: f64) -> f64 {
    if !v_max.is_finite() || v_max <= 0.0 {
        return 1.0;
    }
    let (_, m_dy, e_dy) = f64_dyadic_parts(v_max.sqrt());
    let msb = (e_dy + 63 - m_dy.leading_zeros() as i32).clamp(-960, 960);
    f64::from_bits(((1023 - msb) as u64) << 52)
}

#[inline]
fn pow2_recip_vec(v_max: f64) -> (f64, f64) {
    if !v_max.is_finite() || v_max <= 0.0 {
        return (1.0, 1.0);
    }
    let (_, m_dy, e_dy) = f64_dyadic_parts(v_max);
    let msb = (e_dy + 63 - m_dy.leading_zeros() as i32).clamp(-960, 960);
    let inv = f64::from_bits(((1023 - msb) as u64) << 52);
    let fwd = f64::from_bits(((1023 + msb) as u64) << 52);
    (inv, fwd)
}

#[inline]
fn dd_vec_norm_scaled(row: &[Dd], max_abs: f64) -> (f64, f64, Dd, f64) {
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return (1.0, 1.0, Dd::default(), 0.0);
    }
    let (inv_sc, fwd_sc) = pow2_recip_vec(max_abs);
    let mut sum_sq = Dd::default();
    for &v in row {
        let vs = v.mul_pow2(inv_sc);
        sum_sq = sum_sq.add(vs.mul(vs));
    }
    let norm_sc = sum_sq.sqrt();
    let norm = norm_sc.to_f64() * fwd_sc;
    (inv_sc, fwd_sc, norm_sc, norm)
}

pub(crate) struct DdSaddleSolve {
    sol: Vec<Dd>,
    err_sol: Vec<f64>,
    n_rhs: usize,
    dd_rcond_est: f64,
    used_orig_aug: bool,
    n_z: usize,
    lam_offset: usize,
}

#[cold]
pub(crate) fn dd_solve_active_kkt_raw(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    anchor_pt: Option<&[f64]>,
    eq_pre: Option<&crate::kkt::EqPrecomp>,
) -> Option<DdSaddleSolve> {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = active_ineq.len();
    let use_orig_aug = prob.rank_eq > 0
        && prob.raw.n_eq == prob.rank_eq
        && prob.n_orig + prob.raw.n_eq + k <= 256
        && prob.nullspace_z.len() == prob.n_orig * n_red
        && prob.z0_const.len() == prob.n_orig
        && prob.z0_th.len() == prob.n_orig * p_eff
        && match eq_pre {
            None => true,
            Some(eq) => eq.z_leak_beta <= 1e-11 && eq.z_orth_err <= 1e-11,
        };
    let n_z = if use_orig_aug { prob.n_orig } else { n_red };
    let n_eq_aug = if use_orig_aug { prob.raw.n_eq } else { 0 };
    let lam_offset = n_z + n_eq_aug;
    let d = lam_offset + k;
    if n_red == 0 || d > 256 || k > n_red {
        return None;
    }
    if prob.rank_eq > 0 && !use_orig_aug {
        let eq = eq_pre?;
        if prob.raw.n_eq != prob.rank_eq
            || !eq.valid
            || !eq.eq_dz0_ub.is_finite()
            || !eq.eq_pinv_fro.is_finite()
        {
            return None;
        }
    }
    let eq_eff = if use_orig_aug { None } else { eq_pre };
    if let Some(apt) = anchor_pt {
        if apt.len() != p_eff {
            return None;
        }
    }

    let u_dd = 0.5 * f64::EPSILON * f64::EPSILON;
    let has_apt = anchor_pt.is_some();
    let n_rhs = 1 + p_eff + usize::from(has_apt);
    let mut mat = vec![Dd::default(); d * d];
    let mut rhs = vec![Dd::default(); d * n_rhs];
    let mut rhs_build_err = vec![0.0f64; d * n_rhs];

    if prob.rank_eq == 0 || use_orig_aug {
        let raw = prob.raw;
        let p_orig = prob.p_orig;
        let rhs_c = ((8 * p_orig + 8) as f64) * u_dd;
        for i in 0..n_z {
            for j in 0..n_z {
                mat[i * d + j] = Dd::from_f64(raw.h_sym(i, j));
            }
        }
        for e in 0..n_eq_aug {
            let orig_e = raw.eq[e] as usize;
            for j in 0..n_z {
                let a_val = Dd::from_f64(raw.a[orig_e * n_z + j]);
                mat[j * d + (n_z + e)] = a_val;
                mat[(n_z + e) * d + j] = a_val;
            }
        }
        for (r, &ii) in active_ineq.iter().enumerate() {
            let orig_r = prob.ineq_orig_indices[ii];
            for j in 0..n_z {
                let a_val = Dd::from_f64(raw.a[orig_r * n_z + j]);
                mat[j * d + (lam_offset + r)] = a_val;
                mat[(lam_offset + r) * d + j] = a_val;
            }
        }
        for i in 0..n_z {
            let mut fc = Dd::from_f64(raw.f[i]);
            let mut fc_abs = raw.f[i].abs();
            for j in 0..p_orig {
                let term = Dd::mul_f64_pair(raw.f_th[i * p_orig + j], prob.theta_center[j]);
                fc = fc.add(term);
                fc_abs += term.abs_hi();
            }
            rhs[i * n_rhs] = fc.neg();
            rhs_build_err[i * n_rhs] = rhs_c * fc_abs;
            for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                let ft = Dd::mul_f64_pair(raw.f_th[i * p_orig + orig_j], prob.theta_scale[orig_j]);
                rhs[i * n_rhs + 1 + fj] = ft.neg();
            }
        }
        for e in 0..n_eq_aug {
            let orig_e = raw.eq[e] as usize;
            let mut bc = Dd::from_f64(raw.b[orig_e]);
            let mut bc_abs = raw.b[orig_e].abs();
            for j in 0..p_orig {
                let term = Dd::mul_f64_pair(raw.b_th[orig_e * p_orig + j], prob.theta_center[j]);
                bc = bc.add(term);
                bc_abs += term.abs_hi();
            }
            rhs[(n_z + e) * n_rhs] = bc;
            rhs_build_err[(n_z + e) * n_rhs] = rhs_c * bc_abs;
            for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                rhs[(n_z + e) * n_rhs + 1 + fj] =
                    Dd::mul_f64_pair(raw.b_th[orig_e * p_orig + orig_j], prob.theta_scale[orig_j]);
            }
        }
        for (r, &ii) in active_ineq.iter().enumerate() {
            let orig_r = prob.ineq_orig_indices[ii];
            let mut bc = Dd::from_f64(raw.b[orig_r]);
            let mut bc_abs = raw.b[orig_r].abs();
            for j in 0..p_orig {
                let term = Dd::mul_f64_pair(raw.b_th[orig_r * p_orig + j], prob.theta_center[j]);
                bc = bc.add(term);
                bc_abs += term.abs_hi();
            }
            rhs[(lam_offset + r) * n_rhs] = bc;
            rhs_build_err[(lam_offset + r) * n_rhs] = rhs_c * bc_abs;
            for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                rhs[(lam_offset + r) * n_rhs + 1 + fj] =
                    Dd::mul_f64_pair(raw.b_th[orig_r * p_orig + orig_j], prob.theta_scale[orig_j]);
            }
        }
        if let Some(apt) = anchor_pt {
            let mut th_orig = vec![0.0f64; p_orig];
            prob.theta_norm_to_orig(apt, &mut th_orig);
            let col_a = 1 + p_eff;
            for i in 0..n_z {
                let mut fa = Dd::from_f64(raw.f[i]);
                let mut fa_abs = raw.f[i].abs();
                for j in 0..p_orig {
                    let term = Dd::mul_f64_pair(raw.f_th[i * p_orig + j], th_orig[j]);
                    fa = fa.add(term);
                    fa_abs += term.abs_hi();
                }
                rhs[i * n_rhs + col_a] = fa.neg();
                rhs_build_err[i * n_rhs + col_a] = rhs_c * fa_abs;
            }
            for e in 0..n_eq_aug {
                let orig_e = raw.eq[e] as usize;
                let mut ba = Dd::from_f64(raw.b[orig_e]);
                let mut ba_abs = raw.b[orig_e].abs();
                for j in 0..p_orig {
                    let term = Dd::mul_f64_pair(raw.b_th[orig_e * p_orig + j], th_orig[j]);
                    ba = ba.add(term);
                    ba_abs += term.abs_hi();
                }
                rhs[(n_z + e) * n_rhs + col_a] = ba;
                rhs_build_err[(n_z + e) * n_rhs + col_a] = rhs_c * ba_abs;
            }
            for (r, &ii) in active_ineq.iter().enumerate() {
                let orig_r = prob.ineq_orig_indices[ii];
                let mut ba = Dd::from_f64(raw.b[orig_r]);
                let mut ba_abs = raw.b[orig_r].abs();
                for j in 0..p_orig {
                    let term = Dd::mul_f64_pair(raw.b_th[orig_r * p_orig + j], th_orig[j]);
                    ba = ba.add(term);
                    ba_abs += term.abs_hi();
                }
                rhs[(lam_offset + r) * n_rhs + col_a] = ba;
                rhs_build_err[(lam_offset + r) * n_rhs + col_a] = rhs_c * ba_abs;
            }
        }
    } else {
        let rhs_c = ((8 * p_eff + 8) as f64) * u_dd;
        for i in 0..n_red {
            for j in 0..n_red {
                mat[i * d + j] = Dd::from_f64(prob.h_red[i * n_red + j]);
            }
            rhs[i * n_rhs] = Dd::from_f64(-prob.f_red[i]);
            for fj in 0..p_eff {
                rhs[i * n_rhs + 1 + fj] = Dd::from_f64(-prob.f_th_red[i * p_eff + fj]);
            }
        }
        for (r, &ii) in active_ineq.iter().enumerate() {
            for j in 0..n_red {
                let a_val = Dd::from_f64(prob.a_ineq[ii * n_red + j]);
                mat[j * d + (n_red + r)] = a_val;
                mat[(n_red + r) * d + j] = a_val;
            }
            rhs[(n_red + r) * n_rhs] = Dd::from_f64(prob.b_ineq[ii]);
            for fj in 0..p_eff {
                rhs[(n_red + r) * n_rhs + 1 + fj] = Dd::from_f64(prob.b_th_ineq[ii * p_eff + fj]);
            }
        }
        if let Some(apt) = anchor_pt {
            let col_a = 1 + p_eff;
            for r in 0..d {
                let mut acc = rhs[r * n_rhs];
                let mut abs_s = acc.abs_hi();
                for fj in 0..p_eff {
                    let term = rhs[r * n_rhs + 1 + fj].mul(Dd::from_f64(apt[fj]));
                    acc = acc.add(term);
                    abs_s += term.abs_hi();
                }
                rhs[r * n_rhs + col_a] = acc;
                rhs_build_err[r * n_rhs + col_a] = rhs_c * abs_s;
            }
        }
    }

    crate::kkt_polish::stack_or_heap_f64!(scale_slice, d, 96, 1.0);
    for i in 0..d {
        let row_max = (0..d).fold(0.0f64, |acc, j| acc.max(mat[i * d + j].abs_hi()));
        scale_slice[i] = pow2_recip_scale(row_max);
    }
    for i in 0..d {
        let si = scale_slice[i];
        for j in 0..d {
            mat[i * d + j] = mat[i * d + j].mul_pow2(si * scale_slice[j]);
        }
        for c in 0..n_rhs {
            rhs[i * n_rhs + c] = rhs[i * n_rhs + c].mul_pow2(si);
            rhs_build_err[i * n_rhs + c] *= si;
        }
    }
    let mat_scaled = mat.clone();
    let rhs_scaled = rhs.clone();

    crate::kkt_polish::stack_or_heap_buf!(row_perm, usize, d, 96, 0);
    crate::kkt_polish::stack_or_heap_buf!(col_perm, usize, d, 96, 0);
    for i in 0..d {
        row_perm[i] = i;
        col_perm[i] = i;
    }

    let mut max_piv = 0.0f64;
    let mut min_piv = f64::INFINITY;
    for step in 0..d {
        let mut best_val = 0.0f64;
        let mut best_r = step;
        let mut best_c = step;
        for r in step..d {
            for c in step..d {
                let v = mat[r * d + c].abs_hi();
                if v > best_val {
                    best_val = v;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        max_piv = max_piv.max(best_val);
        min_piv = min_piv.min(best_val);
        if !best_val.is_finite() || best_val <= 1e-28 * max_piv.max(1.0) {
            return None;
        }
        if best_r != step {
            row_perm.swap(step, best_r);
            for c in 0..d {
                mat.swap(step * d + c, best_r * d + c);
            }
            for c in 0..n_rhs {
                rhs.swap(step * n_rhs + c, best_r * n_rhs + c);
            }
        }
        if best_c != step {
            col_perm.swap(step, best_c);
            for r in 0..d {
                mat.swap(r * d + step, r * d + best_c);
            }
        }
        let piv = mat[step * d + step];
        for r in (step + 1)..d {
            let entry = mat[r * d + step];
            if entry.0 == 0.0 && entry.1 == 0.0 {
                continue;
            }
            let fac = entry.div(piv);
            mat[r * d + step] = fac;
            for c in (step + 1)..d {
                let piv_c = mat[step * d + c];
                if piv_c.0 == 0.0 && piv_c.1 == 0.0 {
                    continue;
                }
                let prod = fac.mul(piv_c);
                mat[r * d + c] = mat[r * d + c].sub(prod);
            }
            for c in 0..n_rhs {
                let rhs_c = rhs[step * n_rhs + c];
                if rhs_c.0 == 0.0 && rhs_c.1 == 0.0 {
                    continue;
                }
                let prod = fac.mul(rhs_c);
                rhs[r * n_rhs + c] = rhs[r * n_rhs + c].sub(prod);
            }
        }
    }

    let mut sol_perm = vec![Dd::default(); d * n_rhs];
    for step in (0..d).rev() {
        let piv = mat[step * d + step];
        for c in 0..n_rhs {
            let mut sum = rhs[step * n_rhs + c];
            for j in (step + 1)..d {
                let mj = mat[step * d + j];
                if mj.0 == 0.0 && mj.1 == 0.0 {
                    continue;
                }
                sum = sum.sub(mj.mul(sol_perm[j * n_rhs + c]));
            }
            let val = sum.div(piv);
            if !val.is_finite() {
                return None;
            }
            sol_perm[step * n_rhs + c] = val;
        }
    }

    let mut sol_scaled = vec![Dd::default(); d * n_rhs];
    for idx in 0..d {
        let orig_idx = col_perm[idx];
        for c in 0..n_rhs {
            sol_scaled[orig_idx * n_rhs + c] = sol_perm[idx * n_rhs + c];
        }
    }

    // One step of 106-bit `Dd` iterative refinement reusing saved `(L, U)` factors (`O(d^2 * n_rhs)`).
    // On well-conditioned systems (`min_piv >= 1e-10 * max_piv`), skip the solve + second residual
    // pass for any column whose componentwise residual is already at the 2-ULP `Dd` rounding floor.
    let res_gamma = ((8 * d + 32) as f64) * u_dd;
    let allow_ir_skip = min_piv >= 1e-10 * max_piv.max(1e-300);
    let mut res_dd_mat = vec![Dd::default(); d * n_rhs];
    crate::kkt_polish::stack_or_heap_buf!(x_col, Dd, d, 96, Dd::default());
    crate::kkt_polish::stack_or_heap_buf!(res_col, Dd, d, 96, Dd::default());
    crate::kkt_polish::stack_or_heap_buf!(ir_y, Dd, d, 96, Dd::default());
    crate::kkt_polish::stack_or_heap_buf!(ir_w, Dd, d, 96, Dd::default());
    crate::kkt_polish::stack_or_heap_buf!(cand_col, Dd, d, 96, Dd::default());
    crate::kkt_polish::stack_or_heap_buf!(cand_res, Dd, d, 96, Dd::default());

    for c in 0..n_rhs {
        for j in 0..d {
            x_col[j] = sol_scaled[j * n_rhs + c];
        }
        let mut r_inf0 = 0.0f64;
        let mut at_dd_floor = allow_ir_skip;
        for i in 0..d {
            let mut acc = rhs_scaled[i * n_rhs + c];
            let mut row_mag = acc.abs_hi();
            let m_row = &mat_scaled[i * d..(i + 1) * d];
            for j in 0..d {
                let mij = m_row[j];
                if mij.0 == 0.0 && mij.1 == 0.0 {
                    continue;
                }
                let xj = x_col[j];
                if xj.0 == 0.0 && xj.1 == 0.0 {
                    continue;
                }
                acc = acc.sub(mij.mul(xj));
                row_mag = fmadd(mij.abs_hi(), xj.abs_hi(), row_mag);
            }
            res_col[i] = acc;
            let ri = acc.abs_hi();
            r_inf0 = r_inf0.max(ri);
            if at_dd_floor && !(ri <= 2.0 * u_dd * row_mag) {
                at_dd_floor = false;
            }
        }
        if at_dd_floor {
            for i in 0..d {
                res_dd_mat[i * n_rhs + c] = res_col[i];
            }
            continue;
        }
        for i in 0..d {
            ir_y[i] = res_col[row_perm[i]];
        }
        for i in 1..d {
            let mut s = ir_y[i];
            let l_row = &mat[i * d..(i + 1) * d];
            for j in 0..i {
                let lij = l_row[j];
                if lij.0 == 0.0 && lij.1 == 0.0 {
                    continue;
                }
                s = s.sub(lij.mul(ir_y[j]));
            }
            ir_y[i] = s;
        }
        let mut ir_ok = true;
        for i in (0..d).rev() {
            let mut s = ir_y[i];
            let u_row = &mat[i * d..(i + 1) * d];
            for j in (i + 1)..d {
                let uij = u_row[j];
                if uij.0 == 0.0 && uij.1 == 0.0 {
                    continue;
                }
                s = s.sub(uij.mul(ir_w[j]));
            }
            let val = s.div(mat[i * d + i]);
            if !val.is_finite() {
                ir_ok = false;
                break;
            }
            ir_w[i] = val;
        }
        let mut accepted_ir = false;
        if ir_ok {
            for idx in 0..d {
                let orig_idx = col_perm[idx];
                let nv = x_col[orig_idx].add(ir_w[idx]);
                if !nv.is_finite() {
                    ir_ok = false;
                    break;
                }
                cand_col[orig_idx] = nv;
            }
            if ir_ok {
                let mut r_inf1 = 0.0f64;
                for i in 0..d {
                    let mut acc = rhs_scaled[i * n_rhs + c];
                    let m_row = &mat_scaled[i * d..(i + 1) * d];
                    for j in 0..d {
                        let mij = m_row[j];
                        if mij.0 == 0.0 && mij.1 == 0.0 {
                            continue;
                        }
                        let cj = cand_col[j];
                        if cj.0 == 0.0 && cj.1 == 0.0 {
                            continue;
                        }
                        acc = acc.sub(mij.mul(cj));
                    }
                    cand_res[i] = acc;
                    r_inf1 = r_inf1.max(acc.abs_hi());
                }
                if r_inf1.is_finite() && r_inf1 <= r_inf0 {
                    for i in 0..d {
                        sol_scaled[i * n_rhs + c] = cand_col[i];
                        res_dd_mat[i * n_rhs + c] = cand_res[i];
                    }
                    accepted_ir = true;
                }
            }
        }
        if !accepted_ir {
            for i in 0..d {
                res_dd_mat[i * n_rhs + c] = res_col[i];
            }
        }
    }

    let mut sol = vec![Dd::default(); d * n_rhs];
    for i in 0..d {
        let sc = scale_slice[i];
        for c in 0..n_rhs {
            sol[i * n_rhs + c] = sol_scaled[i * n_rhs + c].mul_pow2(sc);
        }
    }

    let dd_rcond_est = (min_piv / max_piv.max(1e-300)).clamp(1e-30, 1.0);
    if !dd_rcond_est.is_finite() {
        return None;
    }

    // Rigorous residual upper bound `r_bnd[l, c]` in scaled coordinates, explicitly injecting
    // 53-bit equality-reduction input perturbations when `prob.rank_eq > 0`.
    let mut r_bnd = vec![0.0f64; d * n_rhs];
    let apt_inf = anchor_pt
        .map(|a| a.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())))
        .unwrap_or(0.0);
    let mut eq_z_col_l2 = if eq_eff.is_some() {
        vec![0.0f64; n_rhs]
    } else {
        Vec::new()
    };
    let mut eq_lam_col_l1 = if eq_eff.is_some() {
        vec![0.0f64; n_rhs]
    } else {
        Vec::new()
    };
    let mut eq_lam_eq_col_ub = if eq_eff.is_some() {
        vec![0.0f64; n_rhs]
    } else {
        Vec::new()
    };
    if let Some(eq) = eq_eff {
        let mut z_col_tmp = vec![0.0f64; n_red];
        for c in 0..n_rhs {
            for j in 0..n_red {
                z_col_tmp[j] = sol[j * n_rhs + c].to_f64();
            }
            let z_l2 = crate::kkt::overflow_safe_l2(&z_col_tmp);
            let mut l_l1 = 0.0f64;
            let mut a_lam_sum = 0.0f64;
            for (r, &ii) in active_ineq.iter().enumerate() {
                let lv = sol[(n_red + r) * n_rhs + c].abs_hi();
                l_l1 += lv;
                a_lam_sum += eq.eq_orig_a_row_l2[ii] * lv;
            }
            let (z0_term, f_term) = if c == 0 {
                (eq.z0_const_l2, eq.eq_f_orig_c_l2)
            } else if c <= p_eff {
                (eq.z0_th_fro, eq.eq_f_orig_th_col_l2_sum)
            } else {
                (
                    eq.z0_const_l2 + eq.z0_th_fro * apt_inf,
                    eq.eq_f_orig_c_l2 + eq.eq_f_orig_th_col_l2_sum * apt_inf,
                )
            };
            let g_orig_c =
                eq.eq_orig_h_op_ub * (z0_term + eq.z_norm_op_ub * z_l2) + f_term + a_lam_sum;
            let lam_eq_c = eq.eq_pinv_fro * g_orig_c * (1.0 + 4.0 * eq.eq_qr_ls_fac);
            if !z_l2.is_finite() || !l_l1.is_finite() || !lam_eq_c.is_finite() {
                return None;
            }
            eq_z_col_l2[c] = z_l2;
            eq_lam_col_l1[c] = l_l1;
            eq_lam_eq_col_ub[c] = lam_eq_c;
        }
    }
    for l in 0..d {
        for c in 0..n_rhs {
            let mut abs_mx = 0.0f64;
            for j in 0..d {
                abs_mx = fmadd(
                    mat_scaled[l * d + j].abs_hi(),
                    sol_scaled[j * n_rhs + c].abs_hi(),
                    abs_mx,
                );
            }
            let eq_row_err = if let Some(eq) = eq_eff {
                let z_l2 = eq_z_col_l2[c];
                if l < n_red {
                    let f_drift = if c == 0 {
                        eq.eq_stat_f_c_drift
                    } else if c <= p_eff {
                        eq.eq_stat_f_th_drift
                    } else {
                        eq.eq_stat_f_c_drift + eq.eq_stat_f_th_drift * apt_inf
                    };
                    let dz_stat =
                        (eq.z_norm_op_ub + eq.z_leak_beta) * eq.eq_orig_h_op_ub * eq.eq_dz0_ub;
                    let dz_mult = if c <= p_eff { 1.0 } else { 1.0 + apt_inf };
                    eq.eq_stat_h_drift * z_l2
                        + (eq.z_norm_op_ub + eq.z_leak_beta)
                            * eq.eq_orig_h_op_ub
                            * eq.z_leak_beta
                            * z_l2
                        + eq.eq_stat_a_drift * eq_lam_col_l1[c]
                        + eq.eq_null_fro_ub * eq_lam_eq_col_ub[c]
                        + f_drift
                        + dz_stat * dz_mult
                } else {
                    let ii = active_ineq[l - n_red];
                    let b_drift = if c == 0 {
                        eq.eq_ineq_b_drift_c
                    } else if c <= p_eff {
                        eq.eq_ineq_b_drift_th
                    } else {
                        eq.eq_ineq_b_drift_c + eq.eq_ineq_b_drift_th * apt_inf
                    };
                    let dz_mult = if c <= p_eff { 1.0 } else { 1.0 + apt_inf };
                    eq.eq_ineq_a_drift * z_l2
                        + eq.eq_orig_a_row_l2[ii] * eq.z_leak_beta * z_l2
                        + b_drift
                        + eq.eq_orig_a_row_l2[ii] * eq.eq_dz0_ub * dz_mult
                }
            } else {
                0.0
            };
            let rb = res_dd_mat[l * n_rhs + c].to_f64().abs()
                + rhs_build_err[l * n_rhs + c]
                + scale_slice[l] * eq_row_err
                + res_gamma * (rhs_scaled[l * n_rhs + c].abs_hi() + abs_mx);
            if !rb.is_finite() {
                return None;
            }
            r_bnd[l * n_rhs + c] = rb;
        }
    }

    // Compute approximate `f64` inverse `M_inv` via triangular solves (`O(d^3)` in `f64`) and
    // verify `theta = ||I - M_inv M_s||_inf < 0.5` for rigorous entrywise forward error bounds.
    let mut lu_f64 = vec![0.0f64; d * d];
    for idx in 0..d * d {
        lu_f64[idx] = mat[idx].to_f64();
    }
    crate::kkt_polish::stack_or_heap_buf!(inv_row_perm, usize, d, 96, 0);
    for i in 0..d {
        inv_row_perm[row_perm[i]] = i;
    }
    crate::kkt_polish::stack_or_heap_f64!(z_f64, d, 96);
    crate::kkt_polish::stack_or_heap_f64!(w_f64, d, 96);
    let mut m_inv = vec![0.0f64; d * d];
    let mut m_inv_ok = true;
    for col in 0..d {
        let r_pos = inv_row_perm[col];
        z_f64[..r_pos].fill(0.0);
        z_f64[r_pos] = 1.0;
        for i in (r_pos + 1)..d {
            let mut s = 0.0f64;
            for j in r_pos..i {
                s = fmadd(-lu_f64[i * d + j], z_f64[j], s);
            }
            z_f64[i] = s;
        }
        for i in (0..d).rev() {
            let mut s = z_f64[i];
            for j in (i + 1)..d {
                s = fmadd(-lu_f64[i * d + j], w_f64[j], s);
            }
            let diag = lu_f64[i * d + i];
            let val = if diag != 0.0 { s / diag } else { f64::NAN };
            if !val.is_finite() {
                m_inv_ok = false;
                break;
            }
            w_f64[i] = val;
        }
        if !m_inv_ok {
            break;
        }
        for i in 0..d {
            m_inv[col_perm[i] * d + col] = w_f64[i];
        }
    }

    let mut err_sol = vec![0.0f64; d * n_rhs];
    let mut entrywise_ok = false;
    if m_inv_ok {
        let mut e_abs = vec![0.0f64; d * d];
        crate::kkt_polish::stack_or_heap_f64!(row_sum_e, d, 96);
        let gamma_f64 = ((d + 8) as f64) * 0.5 * f64::EPSILON;
        let mut theta = 0.0f64;
        for i in 0..d {
            let mut rs = 0.0f64;
            let inv_row = &m_inv[i * d..(i + 1) * d];
            for j in 0..d {
                let mut dot = 0.0f64;
                let mut abs_dot = 0.0f64;
                for l in 0..d {
                    let ml = mat_scaled[l * d + j].0;
                    dot = fmadd(inv_row[l], ml, dot);
                    abs_dot = fmadd(inv_row[l].abs(), ml.abs(), abs_dot);
                }
                let diag_one = if i == j { 1.0 } else { 0.0 };
                let diff = (diag_one - dot).abs();
                let e_ij = diff + gamma_f64 * (abs_dot + diag_one);
                e_abs[i * d + j] = e_ij;
                rs += e_ij;
            }
            row_sum_e[i] = rs;
            if rs.is_nan() || rs > theta {
                theta = rs;
            }
        }
        if !theta.is_finite() || theta >= 0.25 {
            // Refine `|I - M_inv M_s|` using 106-bit `eft_dot` plus `mat_scaled.1` for high-kappa systems.
            let mut m_hi_t = vec![0.0f64; d * d];
            let mut m_lo_t = vec![0.0f64; d * d];
            for l in 0..d {
                for j in 0..d {
                    let entry = mat_scaled[l * d + j];
                    m_hi_t[j * d + l] = entry.0;
                    m_lo_t[j * d + l] = entry.1;
                }
            }
            let gamma_dd = ((2 * d * d + 4 * d + 16) as f64) * u_dd;
            theta = 0.0;
            for i in 0..d {
                let mut rs = 0.0f64;
                let inv_row = &m_inv[i * d..(i + 1) * d];
                for j in 0..d {
                    let col_hi = &m_hi_t[j * d..(j + 1) * d];
                    let col_lo = &m_lo_t[j * d..(j + 1) * d];
                    let (s_hi, s_lo) = eft_dot(inv_row, col_hi);
                    let mut t_lo = 0.0f64;
                    let mut abs_dot = 0.0f64;
                    for l in 0..d {
                        t_lo = fmadd(inv_row[l], col_lo[l], t_lo);
                        abs_dot = fmadd(inv_row[l].abs(), col_hi[l].abs(), abs_dot);
                    }
                    let (dh, dl) = if i == j {
                        two_sum(1.0, -s_hi)
                    } else {
                        (-s_hi, 0.0)
                    };
                    let e_hat = dh + (dl - s_lo - t_lo);
                    let e_ij = e_hat.abs() * (1.0 + 4.0 * f64::EPSILON) + gamma_dd * abs_dot;
                    e_abs[i * d + j] = e_ij;
                    rs += e_ij;
                }
                row_sum_e[i] = rs;
                if rs.is_nan() || rs > theta {
                    theta = rs;
                }
            }
        }

        // When `eq_pre` is present (`rank_eq > 0`), include matrix reduction perturbation
        // `|M_inv| |Delta M_scaled| * 1 <= dm_row` in the Neumann contraction factor `theta_eff`.
        crate::kkt_polish::stack_or_heap_f64!(dm_row, d, 96);
        let mut theta_eff = theta;
        if let Some(eq) = eq_eff {
            let s_z_l2 = crate::kkt::overflow_safe_l2(&scale_slice[..n_red]);
            let s_a_l1: f64 = scale_slice[n_red..d].iter().sum();
            let dm_h_pert = eq.eq_stat_h_drift
                + eq.z_leak_beta * (2.0 * eq.z_norm_op_ub + eq.z_leak_beta) * eq.eq_orig_h_op_ub;
            let dm_z_fac = dm_h_pert * s_z_l2
                + (eq.eq_stat_a_drift + eq.z_leak_beta * eq.eq_orig_a_max_l2) * s_a_l1;
            let dm_a_fac = (eq.eq_ineq_a_drift + eq.z_leak_beta * eq.eq_orig_a_max_l2) * s_z_l2;
            theta_eff = 0.0;
            for i in 0..d {
                let inv_row = &m_inv[i * d..(i + 1) * d];
                let mut inv_z_sq = 0.0f64;
                for l in 0..n_red {
                    let v = inv_row[l].abs() * scale_slice[l];
                    inv_z_sq = fmadd(v, v, inv_z_sq);
                }
                let mut inv_a_l1 = 0.0f64;
                for l in n_red..d {
                    inv_a_l1 = fmadd(inv_row[l].abs(), scale_slice[l], inv_a_l1);
                }
                let dm_i = inv_z_sq.sqrt() * dm_z_fac + inv_a_l1 * dm_a_fac;
                dm_row[i] = dm_i;
                let tot_i = row_sum_e[i] + dm_i;
                if tot_i.is_nan() || tot_i > theta_eff {
                    theta_eff = tot_i;
                }
            }
        }

        if theta_eff.is_finite() && theta_eff < 0.5 {
            crate::kkt_polish::stack_or_heap_f64!(row_sum_e2, d, 96);
            for i in 0..d {
                let mut rs2 = dm_row[i] * theta_eff;
                for j in 0..d {
                    rs2 = fmadd(e_abs[i * d + j], row_sum_e[j] + dm_row[j], rs2);
                }
                row_sum_e2[i] = rs2;
            }
            let inv_one_minus = 1.0 / (1.0 - theta_eff);
            crate::kkt_polish::stack_or_heap_f64!(v0, d, 96);
            entrywise_ok = true;
            for c in 0..n_rhs {
                let mut v0_inf = 0.0f64;
                for i in 0..d {
                    let inv_row = &m_inv[i * d..(i + 1) * d];
                    let mut s = 0.0f64;
                    for l in 0..d {
                        s = fmadd(inv_row[l].abs(), r_bnd[l * n_rhs + c], s);
                    }
                    v0[i] = s;
                    if s.is_nan() || s > v0_inf {
                        v0_inf = s;
                    }
                }
                let e_inf = v0_inf * inv_one_minus;
                for i in 0..d {
                    let mut ev0 = dm_row[i] * v0_inf;
                    for j in 0..d {
                        ev0 = fmadd(e_abs[i * d + j], v0[j], ev0);
                    }
                    let err_ic = scale_slice[i] * 1.02 * (v0[i] + ev0 + row_sum_e2[i] * e_inf);
                    if !err_ic.is_finite() {
                        entrywise_ok = false;
                        break;
                    }
                    err_sol[i * n_rhs + c] = err_ic;
                }
                if !entrywise_ok {
                    break;
                }
            }
        }
    }

    if !entrywise_ok {
        if prob.rank_eq > 0 && !use_orig_aug {
            return None;
        }
        // Normwise fallback when `||I - M_inv M_s||_inf >= 0.5`.
        let mut y_col_l2 = vec![0.0f64; n_rhs];
        for c in 0..n_rhs {
            let mut max_y = 0.0f64;
            for j in 0..d {
                max_y = max_y.max(sol_scaled[j * n_rhs + c].abs_hi());
            }
            if max_y > 0.0 && max_y.is_finite() {
                let mut sq = 0.0f64;
                for j in 0..d {
                    let v = sol_scaled[j * n_rhs + c].to_f64() / max_y;
                    sq = fmadd(v, v, sq);
                }
                y_col_l2[c] = max_y * sq.sqrt();
            }
        }
        let mut mat_inf = 0.0f64;
        for i in 0..d {
            let mut row_l1 = 0.0f64;
            for j in 0..d {
                row_l1 += mat_scaled[i * d + j].abs_hi();
            }
            mat_inf = mat_inf.max(row_l1);
        }
        let mut res_dd = 0.0f64;
        for c in 0..n_rhs {
            let mut x_inf = 0.0f64;
            let mut b_inf = 0.0f64;
            let mut r_inf = 0.0f64;
            for j in 0..d {
                x_inf = x_inf.max(sol_scaled[j * n_rhs + c].abs_hi());
            }
            for i in 0..d {
                b_inf = b_inf.max(rhs_scaled[i * n_rhs + c].abs_hi());
                r_inf = r_inf.max(res_dd_mat[i * n_rhs + c].abs_hi());
            }
            let denom = fmadd(mat_inf, x_inf, b_inf);
            if denom > 0.0 {
                let r = r_inf / denom;
                if r.is_nan() || r > res_dd {
                    res_dd = r;
                }
            }
        }
        let c_dd = (64 * d * d + 128) as f64;
        let fwd_dd = ((c_dd * u_dd).max(4.0 * (d as f64) * res_dd) / dd_rcond_est).max(u_dd);
        if !res_dd.is_finite() || !fwd_dd.is_finite() {
            return None;
        }
        for i in 0..d {
            let sc = scale_slice[i];
            for c in 0..n_rhs {
                let err_ic = sc * fwd_dd * y_col_l2[c];
                if !err_ic.is_finite() {
                    return None;
                }
                err_sol[i * n_rhs + c] = err_ic;
            }
        }
    }

    Some(DdSaddleSolve {
        sol,
        err_sol,
        n_rhs,
        dd_rcond_est,
        used_orig_aug: use_orig_aug,
        n_z,
        lam_offset,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_dd_f64_laws(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    anchor_pt: Option<&[f64]>,
    ball_radius: f64,
    allow_slope_align: bool,
    raw_solve: &DdSaddleSolve,
    out_f_z_red: &mut [f64],
    out_g_z_red: &mut [f64],
    out_f_lam: &mut [f64],
    out_g_lam: &mut [f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = active_ineq.len();
    let n_rhs = raw_solve.n_rhs;
    let sol = &raw_solve.sol;
    let lam_offset = raw_solve.lam_offset;

    if raw_solve.used_orig_aug {
        let n_orig = raw_solve.n_z;
        for i in 0..n_red {
            for fj in 0..p_eff {
                let mut acc = Dd::default();
                for j in 0..n_orig {
                    let qji = prob.nullspace_z[j * n_red + i];
                    if qji == 0.0 {
                        continue;
                    }
                    let diff =
                        sol[j * n_rhs + 1 + fj].sub(Dd::from_f64(prob.z0_th[j * p_eff + fj]));
                    acc = acc.add(Dd::from_f64(qji).mul(diff));
                }
                out_f_z_red[i * p_eff + fj] = acc.to_f64();
            }
        }
    } else {
        for i in 0..n_red {
            for fj in 0..p_eff {
                out_f_z_red[i * p_eff + fj] = sol[i * n_rhs + 1 + fj].to_f64();
            }
        }
    }
    for r in 0..k {
        for fj in 0..p_eff {
            out_f_lam[r * p_eff + fj] = sol[(lam_offset + r) * n_rhs + 1 + fj].to_f64();
        }
    }

    let mut zc_out = vec![0.0f64; n_red];
    let mut lc_out = vec![0.0f64; k];
    if let Some(apt) = anchor_pt {
        let col_a = 1 + p_eff;
        let z_red_apt_aug = if raw_solve.used_orig_aug {
            let n_orig = raw_solve.n_z;
            let mut z0_apt = vec![Dd::default(); n_orig];
            for j in 0..n_orig {
                let mut z0j = Dd::from_f64(prob.z0_const[j]);
                for fj in 0..p_eff {
                    z0j = z0j.add(Dd::mul_f64_pair(prob.z0_th[j * p_eff + fj], apt[fj]));
                }
                z0_apt[j] = z0j;
            }
            let mut zr = vec![0.0f64; n_red];
            for i in 0..n_red {
                let mut acc = Dd::default();
                for j in 0..n_orig {
                    let qji = prob.nullspace_z[j * n_red + i];
                    if qji == 0.0 {
                        continue;
                    }
                    let diff = sol[j * n_rhs + col_a].sub(z0_apt[j]);
                    acc = acc.add(Dd::from_f64(qji).mul(diff));
                }
                zr[i] = acc.to_f64();
            }
            Some(zr)
        } else {
            None
        };
        if !allow_slope_align {
            for i in 0..n_red {
                let za_f64 = match z_red_apt_aug {
                    Some(ref zr) => zr[i],
                    None => sol[i * n_rhs + col_a].to_f64(),
                };
                zc_out[i] = za_f64;
                let (fh, fl) = eft_dot(&out_f_z_red[i * p_eff..(i + 1) * p_eff], apt);
                out_g_z_red[i] = g_from_target_and_dot(za_f64, Dd(fh, fl));
            }
            for r in 0..k {
                let la_f64 = sol[(lam_offset + r) * n_rhs + col_a].to_f64();
                lc_out[r] = la_f64;
                let (fh, fl) = eft_dot(&out_f_lam[r * p_eff..(r + 1) * p_eff], apt);
                out_g_lam[r] = g_from_target_and_dot(la_f64, Dd(fh, fl));
            }
        } else {
            let needs_orig_ctx = prob.rank_eq == 0
                && prob
                    .free_param_indices
                    .iter()
                    .any(|&oj| prob.theta_scale[oj] != 1.0 || prob.theta_center[oj] != 0.0);
            let orig_vecs = if needs_orig_ctx {
                let mut th_orig_full = vec![0.0f64; prob.p_orig];
                prob.theta_norm_to_orig(apt, &mut th_orig_full);
                let sc_eff: Vec<f64> = prob
                    .free_param_indices
                    .iter()
                    .map(|&oj| prob.theta_scale[oj])
                    .collect();
                let ctr_eff: Vec<f64> = prob
                    .free_param_indices
                    .iter()
                    .map(|&oj| prob.theta_center[oj])
                    .collect();
                let tho_eff: Vec<f64> = prob
                    .free_param_indices
                    .iter()
                    .map(|&oj| th_orig_full[oj])
                    .collect();
                Some((sc_eff, ctr_eff, tho_eff))
            } else {
                None
            };
            let orig_ref = orig_vecs
                .as_ref()
                .map(|(s, c, t)| (s.as_slice(), c.as_slice(), t.as_slice()));
            for i in 0..n_red {
                let za_f64 = match z_red_apt_aug {
                    Some(ref zr) => zr[i],
                    None => sol[i * n_rhs + col_a].to_f64(),
                };
                zc_out[i] = za_f64;
                out_g_z_red[i] = align_anchored_row_f64_with_radius(
                    &mut out_f_z_red[i * p_eff..(i + 1) * p_eff],
                    za_f64,
                    apt,
                    orig_ref,
                    ball_radius,
                );
            }
            for r in 0..k {
                let la_f64 = sol[(lam_offset + r) * n_rhs + col_a].to_f64();
                lc_out[r] = la_f64;
                out_g_lam[r] = align_anchored_row_f64_with_radius(
                    &mut out_f_lam[r * p_eff..(r + 1) * p_eff],
                    la_f64,
                    apt,
                    None,
                    ball_radius,
                );
            }
        }
    } else {
        if raw_solve.used_orig_aug {
            let n_orig = raw_solve.n_z;
            for i in 0..n_red {
                let mut acc = Dd::default();
                for j in 0..n_orig {
                    let qji = prob.nullspace_z[j * n_red + i];
                    if qji == 0.0 {
                        continue;
                    }
                    let diff = sol[j * n_rhs].sub(Dd::from_f64(prob.z0_const[j]));
                    acc = acc.add(Dd::from_f64(qji).mul(diff));
                }
                let z0 = acc.to_f64();
                out_g_z_red[i] = z0;
                zc_out[i] = z0;
            }
        } else {
            for i in 0..n_red {
                let z0 = sol[i * n_rhs].to_f64();
                out_g_z_red[i] = z0;
                zc_out[i] = z0;
            }
        }
        for r in 0..k {
            let l0 = sol[(lam_offset + r) * n_rhs].to_f64();
            out_g_lam[r] = l0;
            lc_out[r] = l0;
        }
    }

    if out_f_z_red.iter().all(|v| v.is_finite())
        && out_g_z_red.iter().all(|v| v.is_finite())
        && out_f_lam.iter().all(|v| v.is_finite())
        && out_g_lam.iter().all(|v| v.is_finite())
    {
        Some((zc_out, lc_out))
    } else {
        None
    }
}

/// Solve the active KKT system in 106-bit `Dd` (using `ws.active_idx_buf`) and assemble
/// unit-normalized active-dual and inactive-primal halfspaces directly in 106-bit `Dd`
/// (in original coordinates when `rank_eq == 0`, and in reduced coordinates when `rank_eq > 0`),
/// eliminating intermediate 53-bit `f64` primal/dual truncation and cancellation drift.
#[cold]
pub(crate) fn dd_solve_and_assemble_tier2_ws(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    a_svd_ratio: f64,
    anchor_pt: Option<&[f64]>,
    ws: &mut KktWorkspace,
) -> Option<(KktSystem, Tier2Laws, bool)> {
    dd_solve_and_assemble_tier2_with_opts(prob, key, a_svd_ratio, anchor_pt, 0.0, true, ws)
}

#[cold]
pub(crate) fn dd_solve_and_assemble_tier2_with_opts(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    a_svd_ratio: f64,
    anchor_pt: Option<&[f64]>,
    ball_radius: f64,
    allow_slope_align: bool,
    ws: &mut KktWorkspace,
) -> Option<(KktSystem, Tier2Laws, bool)> {
    let active_ineq = ws.tier1.active_idx.clone();
    let n_red = prob.n_red;
    let m_ineq = prob.m_ineq;
    let p_eff = prob.p_eff;
    let k = active_ineq.len();
    if n_red == 0 {
        return None;
    }
    let eq_pre = if prob.rank_eq > 0 {
        if prob.raw.n_eq != prob.rank_eq {
            return None;
        }
        let eq = ws.pre.eq.as_ref()?;
        if !eq.valid || !eq.eq_dz0_ub.is_finite() || !eq.eq_pinv_fro.is_finite() {
            return None;
        }
        Some(eq.clone())
    } else {
        None
    };
    let raw_solve = dd_solve_active_kkt_raw(prob, &active_ineq, anchor_pt, eq_pre.as_ref())?;

    let mut f_z_red = vec![0.0f64; n_red * p_eff];
    let mut g_z_red = vec![0.0f64; n_red];
    let mut f_lam = vec![0.0f64; k * p_eff];
    let mut g_lam = vec![0.0f64; k];
    let _ = write_dd_f64_laws(
        prob,
        &active_ineq,
        anchor_pt,
        ball_radius,
        allow_slope_align,
        &raw_solve,
        &mut f_z_red,
        &mut g_z_red,
        &mut f_lam,
        &mut g_lam,
    )?;

    let laws = Tier2Laws {
        g_z_red,
        g_lam,
        f_z_red,
        f_lam,
        fwd_c: 8.0 * f64::EPSILON,
        fwd_cols: vec![8.0 * f64::EPSILON; p_eff],
        z_fwd_c: 8.0 * f64::EPSILON,
        z_fwd_cols: vec![8.0 * f64::EPSILON; p_eff],
        diag_rcond: raw_solve.dd_rcond_est,
        a_svd_ratio,
        used_eft_ir: true,
        from_nullspace: false,
    };

    let u_dd = 0.5 * f64::EPSILON * f64::EPSILON;
    let n_rhs = raw_solve.n_rhs;
    let n_z = raw_solve.n_z;
    let lam_offset = raw_solve.lam_offset;
    let used_orig_aug = raw_solve.used_orig_aug;
    let sol = &raw_solve.sol;
    let err_sol = &raw_solve.err_sol;

    let mut hz_sum_l2 = 0.0f64;
    if k > 0 {
        for c in 0..=p_eff {
            let mut sq = 0.0f64;
            if used_orig_aug {
                let raw = prob.raw;
                for i in 0..n_z {
                    let mut row_s = 0.0f64;
                    for j in 0..n_z {
                        row_s = fmadd(raw.h_sym(i, j).abs(), sol[j * n_rhs + c].abs_hi(), row_s);
                    }
                    sq = fmadd(row_s, row_s, sq);
                }
            } else if ws.pre.h_red_is_diag {
                for i in 0..n_red {
                    let v = prob.h_red[i * n_red + i].abs() * sol[i * n_rhs + c].abs_hi();
                    sq = fmadd(v, v, sq);
                }
            } else {
                for i in 0..n_red {
                    let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
                    let mut row_s = 0.0f64;
                    for j in 0..n_red {
                        row_s = fmadd(h_row[j].abs(), sol[j * n_rhs + c].abs_hi(), row_s);
                    }
                    sq = fmadd(row_s, row_s, sq);
                }
            }
            hz_sum_l2 += sq.sqrt();
        }
    }

    let mut z_max = 0.0f64;
    for i in 0..n_z {
        for c in 0..=p_eff {
            z_max = z_max.max(sol[i * n_rhs + c].abs_hi());
        }
    }
    let z_mag = if z_max > 0.0 && z_max.is_finite() {
        let mut z_sq = 0.0f64;
        for i in 0..n_z {
            for c in 0..=p_eff {
                let s = sol[i * n_rhs + c].to_f64() / z_max;
                z_sq = fmadd(s, s, z_sq);
            }
        }
        z_max * z_sq.sqrt()
    } else {
        0.0
    };

    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);
    sys.active_ineq.extend_from_slice(&active_ineq);
    let cap = m_ineq + prob.k_th_norm + 2 * p_eff;
    sys.a_rows.reserve(cap * p_eff);
    sys.b_rhs.reserve(cap);
    sys.row_err_norm.reserve(cap);
    sys.row_raw_grad_norm.reserve(cap);
    sys.row_kinds.reserve(cap);

    let box_guard = 1.0 + ((p_eff + 8) as f64) * f64::EPSILON;
    let round_err_c = ((p_eff as f64).sqrt() + 8.0) * f64::EPSILON;
    let mut is_degen_dual = false;
    let mut is_degen_primal = false;
    let mut const_infeas = false;
    ws.tier2.last_const_infeas_kind = None;
    let mut row_dd = vec![Dd::default(); p_eff];
    let mut a_norm_buf = vec![0.0f64; p_eff];

    // Stage 1: `k` active dual rows directly in 106-bit `Dd` with entrywise solution bounds.
    let rhs_sum_l2 = if k > 0 {
        if used_orig_aug {
            let raw = prob.raw;
            let p_orig = prob.p_orig;
            let mut fc_sq = 0.0f64;
            for i in 0..n_z {
                let mut fc = raw.f[i];
                for j in 0..p_orig {
                    fc = fmadd(raw.f_th[i * p_orig + j], prob.theta_center[j], fc);
                }
                fc_sq = fmadd(fc, fc, fc_sq);
            }
            let mut s = fc_sq.sqrt();
            for &orig_j in &prob.free_param_indices {
                let sc = prob.theta_scale[orig_j];
                let mut sq = 0.0f64;
                for i in 0..n_z {
                    let v = raw.f_th[i * p_orig + orig_j] * sc;
                    sq = fmadd(v, v, sq);
                }
                s += sq.sqrt();
            }
            s
        } else {
            let mut s = prob
                .f_red
                .iter()
                .fold(0.0f64, |acc, &v| fmadd(v, v, acc))
                .sqrt();
            for t in 0..p_eff {
                let mut sq = 0.0f64;
                for i in 0..n_red {
                    let v = prob.f_th_red[i * p_eff + t];
                    sq = fmadd(v, v, sq);
                }
                s += sq.sqrt();
            }
            s
        }
    } else {
        0.0
    };
    let a_ineq_norms = &ws.pre.a_ineq_norms;
    let mut dual_basis_qr: Option<(empqp_core::linalg::PivotedQr, Vec<i32>, Vec<f64>, bool)> = None;
    let mut dd_z_f64_cache: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut h_inf_cache: Option<f64> = None;
    for (r, &act_r) in active_ineq.iter().enumerate() {
        let b_dd = sol[(lam_offset + r) * n_rhs];
        let mut max_abs = 0.0f64;
        let mut a_l1 = 0.0f64;
        let mut err_dual_r = err_sol[(lam_offset + r) * n_rhs];
        for t in 0..p_eff {
            let v = sol[(lam_offset + r) * n_rhs + 1 + t].neg();
            row_dd[t] = v;
            let av = v.abs_hi();
            max_abs = max_abs.max(av);
            a_l1 += av;
            err_dual_r += err_sol[(lam_offset + r) * n_rhs + 1 + t];
        }
        let (inv_sc, _, norm_sc, norm) = dd_vec_norm_scaled(&row_dd, max_abs);
        let b_val = b_dd.to_f64();
        let a_nrm_r = if used_orig_aug {
            eq_pre
                .as_ref()
                .map_or(a_ineq_norms[act_r], |e| e.eq_orig_a_row_l2[act_r])
                .max(1e-30)
        } else {
            a_ineq_norms[act_r].max(1e-30)
        };
        let row_mag = norm.max(b_val.abs());
        let dual_phys = (hz_sum_l2 + rhs_sum_l2) / a_nrm_r;
        let dual_scale_floor = if dual_phys > 0.0 && dual_phys.is_finite() {
            dual_phys.min(1.0)
        } else {
            (1.0 / a_nrm_r).min(1.0)
        };
        let mut cancel_scale = row_mag.max(dual_scale_floor);
        if !used_orig_aug && norm > 1e-28 * row_mag && norm <= 1e-28 * cancel_scale {
            let (z_c_f64, f_z_f64) = dd_z_f64_cache.get_or_insert_with(|| {
                let zc: Vec<f64> = (0..n_red).map(|j| sol[j * n_rhs].to_f64()).collect();
                let mut fz = vec![0.0f64; n_red * p_eff];
                for j in 0..n_red {
                    for t in 0..p_eff {
                        fz[j * p_eff + t] = sol[j * n_rhs + 1 + t].to_f64();
                    }
                }
                (zc, fz)
            });
            if let Some((dual_phys_r, hu_l2, u_r_l2, f_local_r)) =
                crate::kkt_tier2::compute_dual_row_local_scale(
                    prob,
                    ws.pre.h_red_is_diag,
                    &active_ineq,
                    a_ineq_norms,
                    r,
                    z_c_f64,
                    f_z_f64,
                    &mut dual_basis_qr,
                )
            {
                let h_inf = *h_inf_cache
                    .get_or_insert_with(|| prob.h_red.iter().fold(0.0f64, |a, &v| a.max(v.abs())));
                if hu_l2 < 1e-3 * h_inf * u_r_l2
                    && f_local_r <= 1e-3 * (hz_sum_l2 + rhs_sum_l2) * u_r_l2
                    && dual_phys_r < 1e-3 * dual_phys
                {
                    let dual_scale_floor_r = if dual_phys_r > 0.0 && dual_phys_r.is_finite() {
                        dual_phys_r.min(1.0)
                    } else {
                        dual_scale_floor
                    };
                    cancel_scale = row_mag.max(dual_scale_floor_r);
                }
            }
        }
        let raw_err = (err_dual_r + 64.0 * u_dd * (row_mag + a_l1)).max(64.0 * u_dd * row_mag);

        if !b_val.is_finite() || !a_l1.is_finite() || !raw_err.is_finite() {
            ws.recycle_sys(sys);
            return None;
        }
        if b_val + (a_l1 + raw_err) * box_guard < 0.0 {
            const_infeas = true;
            ws.tier2.last_const_infeas_kind = Some(RowKind::Dual(act_r as u32));
            break;
        }
        let is_const_noise = norm <= 1e-28 * cancel_scale
            || norm <= 1e-14 * b_val.abs()
            || (norm <= 2.0 * raw_err && (b_val > a_l1 + raw_err || norm <= 1e-12 * cancel_scale))
            || norm == 0.0
            || !norm.is_finite();
        if is_const_noise {
            if b_val + a_l1 < -raw_err {
                const_infeas = true;
                ws.tier2.last_const_infeas_kind = Some(RowKind::Dual(act_r as u32));
                break;
            }
            if b_val.abs() <= a_l1 + raw_err {
                is_degen_dual = true;
            }
            continue;
        }
        let inv_norm_sc = Dd::from_f64(1.0).div(norm_sc);
        let b_norm = b_dd.mul_pow2(inv_sc).mul(inv_norm_sc).to_f64();
        let mut l1_norm = 0.0f64;
        for t in 0..p_eff {
            let v_u = row_dd[t].mul_pow2(inv_sc).mul(inv_norm_sc).to_f64();
            a_norm_buf[t] = v_u;
            l1_norm += v_u.abs();
        }
        let err_norm = (raw_err / norm) + round_err_c * (1.0 + b_norm.abs());
        if b_norm.is_finite()
            && l1_norm.is_finite()
            && err_norm.is_finite()
            && b_norm + (l1_norm + err_norm) * box_guard < 0.0
        {
            const_infeas = true;
            ws.tier2.last_const_infeas_kind = Some(RowKind::Dual(act_r as u32));
            break;
        }
        if b_norm > l1_norm + 2.0 + err_norm {
            continue;
        }
        sys.a_rows.extend_from_slice(&a_norm_buf);
        sys.b_rhs.push(b_norm);
        sys.row_err_norm.push(err_norm);
        sys.row_raw_grad_norm.push(norm);
        sys.row_kinds.push(RowKind::Dual(act_r as u32));
    }

    // Stage 2: Inactive primal rows directly in 106-bit `Dd` with entrywise solution bounds.
    if !const_infeas {
        ws.tier2.is_active.resize(m_ineq, false);
        ws.tier2.is_active.fill(false);
        for &idx in &active_ineq {
            ws.tier2.is_active[idx] = true;
        }
        let mut err_z_sum_stack = [0.0f64; 96];
        let mut err_z_sum_heap = Vec::new();
        let err_z_sum: &mut [f64] = if n_z <= 96 {
            &mut err_z_sum_stack[..n_z]
        } else {
            err_z_sum_heap.resize(n_z, 0.0);
            &mut err_z_sum_heap[..n_z]
        };
        for j in 0..n_z {
            let mut s = 0.0f64;
            for c in 0..=p_eff {
                s += err_sol[j * n_rhs + c];
            }
            err_z_sum[j] = s;
        }
        let use_raw_orig = (prob.rank_eq == 0 && prob.n_red == prob.n_orig) || used_orig_aug;
        let z_box_l2 = if !used_orig_aug && eq_pre.is_some() {
            let mut z_col = vec![0.0f64; n_red];
            let mut sum_l2 = 0.0f64;
            for c in 0..=p_eff {
                for j in 0..n_red {
                    z_col[j] = sol[j * n_rhs + c].to_f64();
                }
                sum_l2 += crate::kkt::overflow_safe_l2(&z_col);
            }
            (sum_l2 + crate::kkt::overflow_safe_l2(err_z_sum)) * (1.0 + 4.0 * f64::EPSILON)
        } else {
            0.0
        };
        let raw = prob.raw;
        let p_orig = prob.p_orig;
        let c_eval = (8 * (n_z + if use_raw_orig { p_orig } else { p_eff }) + 32) as f64;
        for i in 0..m_ineq {
            if ws.tier2.is_active[i] {
                continue;
            }
            let orig_i = prob.ineq_orig_indices[i];
            let a_row = if use_raw_orig {
                &raw.a[orig_i * n_z..(orig_i + 1) * n_z]
            } else {
                &prob.a_ineq[i * n_red..(i + 1) * n_red]
            };

            let (bc_dd, bc_abs_sum) = if use_raw_orig {
                let mut acc = Dd::from_f64(raw.b[orig_i]);
                let mut abs_s = raw.b[orig_i].abs();
                for j in 0..p_orig {
                    let prod =
                        Dd::mul_f64_pair(raw.b_th[orig_i * p_orig + j], prob.theta_center[j]);
                    acc = acc.add(prod);
                    abs_s += prod.abs_hi();
                }
                (acc, abs_s)
            } else {
                (Dd::from_f64(prob.b_ineq[i]), prob.b_ineq[i].abs())
            };

            let mut az_g_dd = Dd::default();
            let mut dot_abs_gz = 0.0f64;
            let mut eq_z_err = 0.0f64;
            for j in 0..n_z {
                let aij = a_row[j];
                if aij == 0.0 {
                    continue;
                }
                let a_abs = aij.abs();
                eq_z_err = fmadd(a_abs, err_z_sum[j], eq_z_err);
                let zj = sol[j * n_rhs];
                az_g_dd = az_g_dd.add(Dd::from_f64(aij).mul(zj));
                dot_abs_gz = fmadd(a_abs, zj.abs_hi(), dot_abs_gz);
            }
            let b_dd = bc_dd.sub(az_g_dd);

            let mut max_abs = 0.0f64;
            let mut a_l1 = 0.0f64;
            let mut bth_inf = 0.0f64;
            let mut bth_abs_sum = 0.0f64;
            let mut dot_abs_fz_sum = 0.0f64;
            for fj in 0..p_eff {
                let bth_dd = if use_raw_orig {
                    let orig_j = prob.free_param_indices[fj];
                    Dd::mul_f64_pair(raw.b_th[orig_i * p_orig + orig_j], prob.theta_scale[orig_j])
                } else {
                    Dd::from_f64(prob.b_th_ineq[i * p_eff + fj])
                };
                let bth_abs = bth_dd.abs_hi();
                bth_inf = bth_inf.max(bth_abs);
                bth_abs_sum += bth_abs;
                let mut az_f_dd = Dd::default();
                for j in 0..n_z {
                    let aij = a_row[j];
                    if aij == 0.0 {
                        continue;
                    }
                    let fz = sol[j * n_rhs + 1 + fj];
                    az_f_dd = az_f_dd.add(Dd::from_f64(aij).mul(fz));
                    dot_abs_fz_sum = fmadd(aij.abs(), fz.abs_hi(), dot_abs_fz_sum);
                }
                let v = az_f_dd.sub(bth_dd);
                row_dd[fj] = v;
                let av = v.abs_hi();
                max_abs = max_abs.max(av);
                a_l1 += av;
            }

            let (inv_sc, _, norm_sc, norm) = dd_vec_norm_scaled(&row_dd, max_abs);
            let b_val = b_dd.to_f64();
            let a_nrm = if used_orig_aug {
                eq_pre
                    .as_ref()
                    .map_or(a_ineq_norms[i], |e| e.eq_orig_a_row_l2[i])
            } else {
                a_ineq_norms[i]
            };
            let raw_z_scale = (a_nrm * z_mag)
                .max(bth_inf)
                .max(bc_abs_sum)
                .max(max_abs)
                .max(1e-30);
            let eq_inact_drift = if !used_orig_aug {
                if let Some(ref eq) = eq_pre {
                    eq.eq_ineq_a_drift * z_box_l2
                        + eq.eq_orig_a_row_l2[i] * eq.z_leak_beta * z_box_l2
                        + eq.eq_ineq_b_drift_c
                        + eq.eq_ineq_b_drift_th
                        + eq.eq_orig_a_row_l2[i] * eq.eq_dz0_ub
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let raw_err = (eq_z_err
                + eq_inact_drift
                + c_eval * u_dd * (bc_abs_sum + bth_abs_sum + dot_abs_gz + dot_abs_fz_sum))
                .max(64.0 * u_dd * raw_z_scale);
            let cancel_scale = raw_z_scale.max(1.0);
            // Entrywise IEEE-754 `f64` input-matrix quantization floor: algebraic primal
            // degeneracies cancel to `O(f64::EPSILON)` in `(a_i^T F_z - b_th,i, b_i - a_i^T g_z)`;
            // dividing by such `<= 8 ULP` storage dust amplifies it by `> 1e15` into a spurious cut.
            // Cap slope floor by `1e-13 * data_scale` and keep `input_const_quant` strictly free
            // of `F_z`/`b_th` terms so ill-conditioned 106-bit `F_z ~ 1e10` never swallows real
            // small slopes (`1e-11..1e-5`) or passes infeasible constant rows.
            let data_scale = a_nrm.max(bth_inf).max(bc_abs_sum).max(1.0);
            let input_slope_quant =
                (8.0 * f64::EPSILON * (dot_abs_fz_sum + bth_abs_sum)).min(1e-13 * data_scale);
            let input_const_quant = 8.0 * f64::EPSILON * (bc_abs_sum + dot_abs_gz);
            let is_input_quant_slope = norm <= input_slope_quant;

            if !b_val.is_finite()
                || !a_l1.is_finite()
                || !raw_err.is_finite()
                || !eq_inact_drift.is_finite()
            {
                ws.recycle_sys(sys);
                return None;
            }
            if b_val + (a_l1 + raw_err) * box_guard < 0.0
                && !(is_input_quant_slope && b_val + a_l1 >= -input_const_quant)
            {
                const_infeas = true;
                ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
                break;
            }
            let is_const_noise = is_input_quant_slope
                || norm <= 1e-28 * cancel_scale
                || norm <= 1e-14 * b_val.abs()
                || (norm <= 2.0 * raw_err
                    && (b_val > a_l1 + raw_err || norm <= 1e-12 * cancel_scale))
                || norm == 0.0
                || !norm.is_finite();
            if is_const_noise {
                let eff_const_err = if is_input_quant_slope {
                    raw_err.max(input_const_quant)
                } else {
                    raw_err
                };
                if b_val + a_l1 < -eff_const_err {
                    const_infeas = true;
                    ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
                    break;
                }
                if b_val.abs() <= a_l1 + eff_const_err {
                    is_degen_primal = true;
                }
                continue;
            }
            let inv_norm_sc = Dd::from_f64(1.0).div(norm_sc);
            let b_norm = b_dd.mul_pow2(inv_sc).mul(inv_norm_sc).to_f64();
            let mut l1_norm = 0.0f64;
            for t in 0..p_eff {
                let v_u = row_dd[t].mul_pow2(inv_sc).mul(inv_norm_sc).to_f64();
                a_norm_buf[t] = v_u;
                l1_norm += v_u.abs();
            }
            let err_norm = (raw_err / norm) + round_err_c * (1.0 + b_norm.abs());
            if b_norm.is_finite()
                && l1_norm.is_finite()
                && err_norm.is_finite()
                && b_norm + (l1_norm + err_norm) * box_guard < 0.0
            {
                const_infeas = true;
                ws.tier2.last_const_infeas_kind = Some(RowKind::Inactive(i as u32));
                break;
            }
            if b_norm > l1_norm + 2.0 + err_norm {
                continue;
            }
            sys.a_rows.extend_from_slice(&a_norm_buf);
            sys.b_rhs.push(b_norm);
            sys.row_err_norm.push(err_norm);
            sys.row_raw_grad_norm.push(norm);
            sys.row_kinds.push(RowKind::Inactive(i as u32));
        }
    }

    sys.f_z_red.extend_from_slice(&laws.f_z_red);
    sys.g_z_red.extend_from_slice(&laws.g_z_red);
    sys.f_lam.extend_from_slice(&laws.f_lam);
    sys.g_lam.extend_from_slice(&laws.g_lam);
    sys.used_qr_protection = true;
    sys.used_eft_ir = true;
    sys.used_nullspace = false;
    sys.is_degen_dual = is_degen_dual;
    sys.is_degen_primal = is_degen_primal;

    if const_infeas {
        sys.q_rows = 0;
        sys.a_rows.clear();
        sys.b_rhs.clear();
        sys.row_err_norm.clear();
        sys.row_raw_grad_norm.clear();
        sys.row_kinds.clear();
        return Some((sys, laws, true));
    }

    append_domain_rows(
        prob,
        &mut sys.a_rows,
        &mut sys.b_rhs,
        &mut sys.row_err_norm,
        &mut sys.row_kinds,
    );
    sys.q_rows = sys.b_rhs.len();
    sys.row_raw_grad_norm.resize(sys.q_rows, 1.0);
    Some((sys, laws, false))
}
