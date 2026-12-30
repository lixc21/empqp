//! Structural presolve: unused-parameter elimination, independent block decomposition, and four-layer certified Big-M reduction.
//!
//! # Architectural Boundary
//! Simplifies [`MpqpRaw`] and [`NormalizedProblem`] instances prior to active-set graph exploration
//! while preserving exact primal laws, feasible parameter domain, and polyhedral partitions in original coordinates:
//! 1. Eliminates unused free parameter columns (`F_th[:, t] == 0`, `B_th[:, t] == 0`, `A_th[t, :] == 0`)
//!    and lifts lower-dimensional regions back to `[thmin, thmax]` via `ParamLiftSink`.
//! 2. Decomposes decoupled bipartite `(z, theta)` components via union-find and streams their Cartesian product.
//! 3. Eliminates duplicate and provably redundant inequalities via four strictly fail-closed layers:
//!    - Layer 0: `O(m(n + p))` exact collinear dedup/dominance, 4-round outward-rounded FBBT (with provenance pinning),
//!      and post-box near-collinear strict dominance.
//!    - Layer 1: `n`-dimensional `2n`-LP Neumann-contraction certified `z`-box with exact power-of-2 row scaling.
//!    - Layer 2: `0/1`-LP strict-convex LDP optimal-ball theorem supporting arbitrary dense SPD `H` via certified
//!      Cholesky spectral perturbation bounds.
//!    - Layer 3: Extended `p <= 32` cutting-plane `TightParamBox`, fast `p`-dim parameter polytope box tightening,
//!      and adaptive-fuse + basis-cone batch `(z, theta)` dual-Farkas certification.
//!
//! # Key Types
//! - [`PresolveMeta`]: Diagnostic counters (`sym_order`, `bigm_dropped`, `decomposed_blocks`, `unused_params`).
//! - [`TightParamBox`]: Certified global parameter bounding box (`lb`, `ub`, unreachable `far_box` walls) over `[-1, 1]^{p_eff}` (`p <= 32`).
//! - [`BlockPartition`] & `ParamLiftSink`: Connected `(z, theta)` block indices and streaming region lifter.
//!
//! # Core Functions & Data Flow
//! - [`detect_unused_params`] & [`solve_unused_param_reduced`]: Project out unused parameters and lift emitted regions.
//! - [`detect_independent_blocks`] & [`solve_block_decomposed`]: Solve decoupled subproblems and stream Cartesian products.
//! - [`presolve_dedup_identical_ineq`], [`presolve_bigm_box_fast`], [`presolve_certified_bigm`], &
//!   [`presolve_certified_bigm_with_deadline`]: Four-layer certified redundant inequality elimination.
//! - [`compute_certified_k_box`] & [`compute_certified_k_box_with_deadline`]: Unwhitened `(z_orig, theta_norm)`
//!   dual-Farkas parameter box tightening (`p <= 32`) with cutting-plane iteration for large `m`.

use std::time::{Duration, Instant};

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_prod, two_sum};
use empqp_core::linalg::{
    cholesky_lower, estimate_cond2_l, neumaier_dot, neumaier_dot_with_err, solve_lower_in_place,
    solve_upper_from_lower_t_in_place,
};
use empqp_core::lp::{
    solve_chebyshev_ball_lp_with_cert_deadline, ChebStatus, DualSimplexLp, LpStatus,
};
use empqp_core::problem::{exact_collinear_normals, NormalizedProblem};
use empqp_core::types::{
    ExplicitSolution, LipschitzSummary, MpqpRaw, MpqpRawView, OutputMap, ProblemClass, RegionFlags,
    RegionSink, RegionView, SolveDiagnostics, SolveSettings, SolveStatus,
};
use empqp_online::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use crate::engine::{find_feasible_seed_theta, solve_with_sink_inner};
use crate::prof::PhaseStats;
use crate::sinks::{CountOnlySink, FullExplicitSink, LipschitzSink};

/// Presolve summary metadata attached to `PhaseStats` for diagnostic visibility.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PresolveMeta {
    pub sym_order: usize,
    pub bigm_dropped: usize,
    pub decomposed_blocks: usize,
    pub unused_params: usize,
}

// ===========================================================================
// 1. Exact Unused-Parameter Elimination
// ===========================================================================

/// Detect unused free parameters (exact zero columns in `[F_th; B_th; A_th]`).
/// `MpqpRaw::ath` has `(p, k_th)` row-major layout (`t * raw.k_th + c`).
#[inline]
pub fn detect_unused_params(raw: &MpqpRaw) -> Option<Vec<usize>> {
    detect_unused_params_view(raw.as_view())
}

/// Zero-copy [`MpqpRawView`] variant of [`detect_unused_params`].
pub(crate) fn detect_unused_params_view(raw: MpqpRawView<'_>) -> Option<Vec<usize>> {
    if raw.p < 2
        || !raw
            .thmin
            .iter()
            .zip(raw.thmax)
            .all(|(&lo, &hi)| lo.is_finite() && hi.is_finite() && lo < hi)
    {
        return None;
    }
    let (n, m, p, kth) = (raw.n, raw.m, raw.p, raw.k_th);
    let mut used = Vec::with_capacity(p);
    for t in 0..p {
        let active = (0..n).any(|i| raw.f_th[i * p + t] != 0.0)
            || (0..m).any(|r| raw.b_th[r * p + t] != 0.0)
            || (0..kth).any(|c| raw.ath[t * kth + c] != 0.0);
        if active {
            used.push(t);
        }
    }
    (!used.is_empty() && used.len() < p).then_some(used)
}

/// Solve `raw` via exact unused-parameter reduction, streaming lifted full-dim regions into `sink`.
pub(crate) fn solve_unused_param_reduced(
    raw: MpqpRawView<'_>,
    used_cols: &[usize],
    settings: &SolveSettings,
    sink: &mut dyn RegionSink,
    t0: Instant,
) -> (
    SolveStatus,
    ProblemClass,
    Vec<f64>,
    Vec<f64>,
    SolveDiagnostics,
    usize,
    PhaseStats,
    f64,
) {
    let (n, m, p, kth, p_sub) = (raw.n, raw.m, raw.p, raw.k_th, used_cols.len());
    let mut is_used = vec![false; p];
    for &c in used_cols {
        is_used[c] = true;
    }
    let unused_cols: Vec<usize> = (0..p).filter(|&t| !is_used[t]).collect();

    let mut f_th_sub = Vec::with_capacity(n * p_sub);
    for i in 0..n {
        for &c in used_cols {
            f_th_sub.push(raw.f_th[i * p + c]);
        }
    }
    let mut b_th_sub = Vec::with_capacity(m * p_sub);
    for r in 0..m {
        for &c in used_cols {
            b_th_sub.push(raw.b_th[r * p + c]);
        }
    }
    // Preserve `(p_sub, k_th)` row-major layout of `MpqpRaw::ath`!
    let mut ath_sub = Vec::with_capacity(p_sub * kth);
    for &t in used_cols {
        ath_sub.extend_from_slice(&raw.ath[t * kth..(t + 1) * kth]);
    }
    let thmin_sub: Vec<f64> = used_cols.iter().map(|&c| raw.thmin[c]).collect();
    let thmax_sub: Vec<f64> = used_cols.iter().map(|&c| raw.thmax[c]).collect();

    let sub_raw = MpqpRaw {
        n,
        m,
        p: p_sub,
        k_th: kth,
        n_eq: raw.n_eq,
        flags: raw.flags,
        h: raw.h.to_vec(),
        f: raw.f.to_vec(),
        f_th: f_th_sub,
        a: raw.a.to_vec(),
        b: raw.b.to_vec(),
        b_th: b_th_sub,
        thmin: thmin_sub,
        thmax: thmax_sub,
        ath: ath_sub,
        bth: raw.bth.to_vec(),
        eq: raw.eq.to_vec(),
        meta_json: String::new(),
    };

    let th_center: Vec<f64> = (0..p)
        .map(|j| 0.5 * raw.thmin[j] + 0.5 * raw.thmax[j])
        .collect();
    let th_scale: Vec<f64> = (0..p)
        .map(|j| 0.5 * raw.thmax[j] - 0.5 * raw.thmin[j])
        .collect();

    struct ParamLiftSink<'a> {
        inner: &'a mut dyn RegionSink,
        raw: MpqpRawView<'a>,
        used_cols: &'a [usize],
        unused_cols: &'a [usize],
        th_center: &'a [f64],
        emitted_bytes: usize,
    }

    impl ParamLiftSink<'_> {
        fn lift_lipschitz_summary(&self, s: &LipschitzSummary) -> LipschitzSummary {
            let mut out = s.clone();
            if s.worst_cheb_center_orig.len() == self.used_cols.len() {
                let mut c_orig = self.th_center.to_vec();
                for (sj, &gj) in self.used_cols.iter().enumerate() {
                    c_orig[gj] = s.worst_cheb_center_orig[sj];
                }
                out.worst_cheb_center_orig = c_orig;
            }
            out
        }
    }

    impl RegionSink for ParamLiftSink<'_> {
        fn on_region(&mut self, v: &RegionView<'_>) -> Result<(), SolveStatus> {
            let (p_orig, p_sub, n) = (self.raw.p, self.used_cols.len(), self.raw.n);
            let n_facets = v.n_facets + 2 * self.unused_cols.len();
            self.emitted_bytes = self
                .emitted_bytes
                .saturating_add(self.inner.extra_bytes_per_region(n, p_orig, n_facets));

            let (mut a_norm, mut b_norm) = (
                vec![0.0f64; n_facets * p_orig],
                Vec::with_capacity(n_facets),
            );
            let (mut a_orig, mut b_orig) = (
                vec![0.0f64; n_facets * p_orig],
                Vec::with_capacity(n_facets),
            );
            for fi in 0..v.n_facets {
                for (sj, &gj) in self.used_cols.iter().enumerate() {
                    a_norm[fi * p_orig + gj] = v.a_norm[fi * p_sub + sj];
                    a_orig[fi * p_orig + gj] = v.a_orig[fi * p_sub + sj];
                }
                b_norm.push(v.b_norm[fi]);
                b_orig.push(v.b_orig[fi]);
            }
            let mut row_i = v.n_facets;
            for &u in self.unused_cols {
                a_norm[row_i * p_orig + u] = 1.0;
                b_norm.push(1.0);
                a_orig[row_i * p_orig + u] = 1.0;
                b_orig.push(self.raw.thmax[u]);
                row_i += 1;
                a_norm[row_i * p_orig + u] = -1.0;
                b_norm.push(1.0);
                a_orig[row_i * p_orig + u] = -1.0;
                b_orig.push(-self.raw.thmin[u]);
                row_i += 1;
            }

            let (mut c_norm, mut c_orig) = (vec![0.0f64; p_orig], self.th_center.to_vec());
            for (sj, &gj) in self.used_cols.iter().enumerate() {
                c_norm[gj] = v.cheb_center_norm[sj];
                c_orig[gj] = v.cheb_center_orig[sj];
            }
            let f_z_opt = v.f_z.map(|fz| {
                let mut out = vec![0.0f64; n * p_orig];
                for i in 0..n {
                    for (sj, &gj) in self.used_cols.iter().enumerate() {
                        out[i * p_orig + gj] = fz[i * p_sub + sj];
                    }
                }
                out
            });
            let lifted = RegionView {
                region_idx: v.region_idx,
                active_set: v.active_set,
                n_facets,
                a_norm: &a_norm,
                b_norm: &b_norm,
                a_orig: &a_orig,
                b_orig: &b_orig,
                cheb_center_norm: &c_norm,
                cheb_center_orig: &c_orig,
                cheb_radius_norm: v.cheb_radius_norm.min(1.0),
                f_z: f_z_opt.as_deref(),
                g_z: v.g_z,
                flags: v.flags,
            };
            self.inner.on_region(&lifted)
        }

        fn current_bytes(&self) -> usize {
            self.inner.current_bytes().max(self.emitted_bytes)
        }

        fn extra_bytes_per_region(&self, _n: usize, _p: usize, n_facets: usize) -> usize {
            self.inner.extra_bytes_per_region(
                self.raw.n,
                self.raw.p,
                n_facets + 2 * self.unused_cols.len(),
            )
        }

        fn is_lipschitz_only(&self) -> bool {
            self.inner.is_lipschitz_only()
        }

        fn supports_lipschitz_summary(&self) -> bool {
            self.inner.supports_lipschitz_summary()
        }

        fn lipschitz_output_map(&self) -> Option<&OutputMap> {
            self.inner.lipschitz_output_map()
        }

        fn lipschitz_row_indices(&self) -> Option<&[usize]> {
            self.inner.lipschitz_row_indices()
        }

        fn accept_lipschitz_summary(
            &mut self,
            n_regions: usize,
            max_spectral_norm: f64,
            max_frobenius_norm: f64,
            worst_region_idx: Option<usize>,
        ) -> bool {
            self.inner.accept_lipschitz_summary(
                n_regions,
                max_spectral_norm,
                max_frobenius_norm,
                worst_region_idx,
            )
        }

        fn accept_lipschitz_summary_ex(&mut self, summary: &LipschitzSummary) -> bool {
            let lifted = self.lift_lipschitz_summary(summary);
            self.inner.accept_lipschitz_summary_ex(&lifted)
        }

        fn observe_lipschitz_bound(&mut self, max_spectral_norm: f64, max_frobenius_norm: f64) {
            self.inner
                .observe_lipschitz_bound(max_spectral_norm, max_frobenius_norm);
        }

        fn observe_lipschitz_bound_ex(&mut self, summary: &LipschitzSummary) {
            let lifted = self.lift_lipschitz_summary(summary);
            self.inner.observe_lipschitz_bound_ex(&lifted);
        }

        fn live_max_l2(&self) -> Option<f64> {
            self.inner.live_max_l2()
        }
    }

    let sink_bytes_snapshot = sink.current_bytes();
    let mut lift = ParamLiftSink {
        inner: sink,
        raw,
        used_cols,
        unused_cols: &unused_cols,
        th_center: &th_center,
        emitted_bytes: sink_bytes_snapshot,
    };
    let (status, class, _, _, diag, scratch, mut pstats, prep_s) =
        solve_with_sink_inner(sub_raw.as_view(), settings, &mut lift, t0);
    pstats.presolve.unused_params = unused_cols.len();
    (
        status, class, th_center, th_scale, diag, scratch, pstats, prep_s,
    )
}

// ===========================================================================
// 1b. Exact Power-of-Two Diagonal Primal Equilibration (Multiscale SPD)
// ===========================================================================

#[inline]
pub(crate) fn exact_pow2_shift(mut x: f64, mut shift: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || shift == 0 {
        return x;
    }
    while shift > 512 {
        x *= f64::from_bits((1023u64 + 512) << 52);
        shift -= 512;
    }
    while shift < -512 {
        x *= f64::from_bits((1023u64 - 512) << 52);
        shift += 512;
    }
    if shift != 0 {
        x *= f64::from_bits(((1023 + shift) as u64) << 52);
    }
    x
}

#[inline]
pub(crate) fn f64_unbiased_exp2(x: f64) -> i32 {
    debug_assert!(x > 0.0 && x.is_finite());
    let (y, bias) = if x < f64::MIN_POSITIVE {
        (x * f64::from_bits((1023u64 + 64) << 52), 64i32)
    } else {
        (x, 0i32)
    };
    (((y.to_bits() >> 52) & 0x7ff) as i32) - 1023 - bias
}

/// Detect extreme multiscale strictly-positive-definite Hessians (`max(H_ii) / min(H_ii) > 1e12`)
/// whose exact power-of-two diagonal congruence `H_eq = S H S` (`z = S z_eq`, `S_ii = 2^{shift_i}`)
/// is well-conditioned SPD (`cond(H_eq) < 0.5 / eps`) and leaves `(H_eq, S f, S f_th, A S)`
/// strictly finite, overflow-safe (`<= 1e140`), and zero-underflow reversible.
pub(crate) fn detect_primal_equilibration_view(raw: MpqpRawView<'_>) -> Option<Vec<i32>> {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    if n < 2 {
        return None;
    }
    let (mut min_diag, mut max_diag) = (f64::INFINITY, 0.0f64);
    for i in 0..n {
        let hii = raw.h[i * n + i];
        if !(hii > 0.0 && hii.is_finite()) {
            return None;
        }
        min_diag = min_diag.min(hii);
        max_diag = max_diag.max(hii);
    }
    let ratio = max_diag / min_diag;
    if !(ratio > 1e12) {
        return None;
    }

    let mut half_exps = Vec::with_capacity(n);
    let mut min_half_exp = i32::MAX;
    for i in 0..n {
        let half = f64_unbiased_exp2(raw.h[i * n + i]) / 2;
        min_half_exp = min_half_exp.min(half);
        half_exps.push(half);
    }
    // Choose a uniform isotropic target exponent `target_half = min(0, min_half_exp).clamp(-180, 0)`
    // so `shifts[i] = target_half - half_exps[i] <= 0` whenever `min_half_exp >= -180`:
    // this equilibrates `H_eq = S H S` to isotropic `~2^{2*target_half}` (`cond(H_eq) = cond(D H D)`)
    // without inflating `||A S||` or `||S f||` above original scale (preventing `||A_eq|| * ulp(lam) / s_d`
    // amplification when `f_eq(theta)` crosses zero on a dual boundary).
    let target_half = min_half_exp.clamp(-180, 0);
    let mut shifts = Vec::with_capacity(n);
    for &half in &half_exps {
        let s = (target_half - half).clamp(-480, 480);
        // Guard against silent stationarity KKT gate relaxation when `max_diag << 1` (e.g.
        // `diag(2^-80, 2^-20)` or `diag(2^-200, 1.0)`): `sub_raw`'s `+ 1.0` floor in `s_d`
        // stays `>= 1.0`, so shrinking coordinate `i` by `2^s` would relax original-coordinate
        // stationarity by `s_d(sub_raw) / (2^s * s_d(raw))` unless `2^s * (1 + max_diag) >= 1`.
        if !(exact_pow2_shift(1.0 + max_diag, s) >= 1.0) {
            return None;
        }
        shifts.push(s);
    }
    if shifts.iter().all(|&s| s == 0) {
        return None;
    }

    let mut h_eq = vec![0.0f64; n * n];
    let (mut min_eq_diag, mut max_eq_diag) = (f64::INFINITY, 0.0f64);
    for i in 0..n {
        let si = shifts[i];
        for j in 0..=i {
            let v = raw.h_sym(i, j);
            let sv = exact_pow2_shift(v, si + shifts[j]);
            if !sv.is_finite() || sv.abs() > 1e140 || (v != 0.0 && sv == 0.0) {
                return None;
            }
            h_eq[i * n + j] = sv;
            h_eq[j * n + i] = sv;
        }
        let d_eq = h_eq[i * n + i];
        if !(d_eq > 0.0 && d_eq.is_finite()) {
            return None;
        }
        min_eq_diag = min_eq_diag.min(d_eq);
        max_eq_diag = max_eq_diag.max(d_eq);
    }
    // Guarantee equilibrated diagonal spread stays `<= 1e12` so `solve_primal_equilibrated`
    // can never re-trigger `detect_primal_equilibration_view` recursively on clamped extremes.
    let eq_ratio = max_eq_diag / min_eq_diag;
    if !(eq_ratio.is_finite() && eq_ratio <= 1e12) {
        return None;
    }
    let mut l_eq = vec![0.0f64; n * n];
    if cholesky_lower(&h_eq, n, &mut l_eq).is_err() {
        return None;
    }
    let cond_l_eq = estimate_cond2_l(&l_eq, n);
    let cond_h_eq = cond_l_eq * cond_l_eq;
    if !(cond_h_eq.is_finite() && cond_h_eq < 0.5 / f64::EPSILON) {
        return None;
    }

    for i in 0..n {
        let si = shifts[i];
        let fv = raw.f[i];
        let sf = exact_pow2_shift(fv, si);
        if !sf.is_finite() || sf.abs() > 1e140 || (fv != 0.0 && sf == 0.0) {
            return None;
        }
        for t in 0..p {
            let ft = raw.f_th[i * p + t];
            let sft = exact_pow2_shift(ft, si);
            if !sft.is_finite() || sft.abs() > 1e140 || (ft != 0.0 && sft == 0.0) {
                return None;
            }
        }
    }
    for r in 0..m {
        for j in 0..n {
            let av = raw.a[r * n + j];
            let sa = exact_pow2_shift(av, shifts[j]);
            if !sa.is_finite() || sa.abs() > 1e140 || (av != 0.0 && sa == 0.0) {
                return None;
            }
        }
    }
    Some(shifts)
}

/// Solve `raw` under exact power-of-two diagonal primal equilibration `z = S z_eq`
/// (`S_ii = 2^{shifts[i]}`), preserving exact active sets, critical-region geometry, duals,
/// and value function while unscaling emitted primal laws `F_z, g_z` with 0-ULP exponent shifts.
pub(crate) fn solve_primal_equilibrated(
    raw: MpqpRawView<'_>,
    shifts: &[i32],
    settings: &SolveSettings,
    sink: &mut dyn RegionSink,
    t0: Instant,
) -> (
    SolveStatus,
    ProblemClass,
    Vec<f64>,
    Vec<f64>,
    SolveDiagnostics,
    usize,
    PhaseStats,
    f64,
) {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let mut h_eq = vec![0.0f64; n * n];
    let mut f_eq = vec![0.0f64; n];
    let mut f_th_eq = vec![0.0f64; n * p];
    let mut a_eq = vec![0.0f64; m * n];
    for i in 0..n {
        let si = shifts[i];
        for j in 0..n {
            h_eq[i * n + j] = exact_pow2_shift(raw.h_sym(i, j), si + shifts[j]);
        }
        f_eq[i] = exact_pow2_shift(raw.f[i], si);
        for t in 0..p {
            f_th_eq[i * p + t] = exact_pow2_shift(raw.f_th[i * p + t], si);
        }
    }
    for r in 0..m {
        for j in 0..n {
            a_eq[r * n + j] = exact_pow2_shift(raw.a[r * n + j], shifts[j]);
        }
    }
    let sub_raw = MpqpRaw {
        n,
        m,
        p,
        k_th: raw.k_th,
        n_eq: raw.n_eq,
        flags: raw.flags,
        h: h_eq,
        f: f_eq,
        f_th: f_th_eq,
        a: a_eq,
        b: raw.b.to_vec(),
        b_th: raw.b_th.to_vec(),
        thmin: raw.thmin.to_vec(),
        thmax: raw.thmax.to_vec(),
        ath: raw.ath.to_vec(),
        bth: raw.bth.to_vec(),
        eq: raw.eq.to_vec(),
        meta_json: String::new(),
    };

    struct PrimalUnscaleSink<'a> {
        inner: &'a mut dyn RegionSink,
        n: usize,
        p: usize,
        shifts: &'a [i32],
        scaled_output_map: Option<OutputMap>,
        f_z_buf: Vec<f64>,
        g_z_buf: Vec<f64>,
    }

    impl RegionSink for PrimalUnscaleSink<'_> {
        fn on_region(&mut self, v: &RegionView<'_>) -> Result<(), SolveStatus> {
            if v.f_z.is_none() && v.g_z.is_none() {
                return self.inner.on_region(v);
            }
            let f_z_opt = if let Some(fz) = v.f_z {
                self.f_z_buf.resize(self.n * self.p, 0.0);
                for i in 0..self.n {
                    let si = self.shifts[i];
                    for t in 0..self.p {
                        let val = exact_pow2_shift(fz[i * self.p + t], si);
                        if !val.is_finite() {
                            return Err(SolveStatus::NumericalError {
                                reason: "primal equilibration unscaling overflowed f64 in F_z"
                                    .to_string(),
                            });
                        }
                        self.f_z_buf[i * self.p + t] = val;
                    }
                }
                Some(self.f_z_buf.as_slice())
            } else {
                None
            };
            let g_z_opt = if let Some(gz) = v.g_z {
                self.g_z_buf.resize(self.n, 0.0);
                for i in 0..self.n {
                    let val = exact_pow2_shift(gz[i], self.shifts[i]);
                    if !val.is_finite() {
                        return Err(SolveStatus::NumericalError {
                            reason: "primal equilibration unscaling overflowed f64 in g_z"
                                .to_string(),
                        });
                    }
                    self.g_z_buf[i] = val;
                }
                Some(self.g_z_buf.as_slice())
            } else {
                None
            };
            let unscaled = RegionView {
                region_idx: v.region_idx,
                active_set: v.active_set,
                n_facets: v.n_facets,
                a_norm: v.a_norm,
                b_norm: v.b_norm,
                a_orig: v.a_orig,
                b_orig: v.b_orig,
                cheb_center_norm: v.cheb_center_norm,
                cheb_center_orig: v.cheb_center_orig,
                cheb_radius_norm: v.cheb_radius_norm,
                f_z: f_z_opt,
                g_z: g_z_opt,
                flags: v.flags,
            };
            self.inner.on_region(&unscaled)
        }

        fn current_bytes(&self) -> usize {
            self.inner.current_bytes()
        }

        fn extra_bytes_per_region(&self, n: usize, p: usize, n_facets: usize) -> usize {
            self.inner.extra_bytes_per_region(n, p, n_facets)
        }

        fn is_count_only(&self) -> bool {
            self.inner.is_count_only()
        }

        fn supports_count_summary(&self) -> bool {
            self.inner.supports_count_summary()
        }

        fn accept_count_summary(
            &mut self,
            n_regions: usize,
            total_halfspaces: usize,
            total_active: usize,
            min_radius_norm: f64,
            max_radius_norm: f64,
            n_qr_protected: usize,
        ) -> bool {
            self.inner.accept_count_summary(
                n_regions,
                total_halfspaces,
                total_active,
                min_radius_norm,
                max_radius_norm,
                n_qr_protected,
            )
        }

        fn is_lipschitz_only(&self) -> bool {
            self.inner.is_lipschitz_only()
        }

        fn supports_lipschitz_summary(&self) -> bool {
            self.scaled_output_map.is_some() && self.inner.supports_lipschitz_summary()
        }

        fn lipschitz_output_map(&self) -> Option<&OutputMap> {
            self.scaled_output_map.as_ref()
        }

        fn accept_lipschitz_summary(
            &mut self,
            n_regions: usize,
            max_spectral_norm: f64,
            max_frobenius_norm: f64,
            worst_region_idx: Option<usize>,
        ) -> bool {
            if self.scaled_output_map.is_none() {
                return false;
            }
            self.inner.accept_lipschitz_summary(
                n_regions,
                max_spectral_norm,
                max_frobenius_norm,
                worst_region_idx,
            )
        }

        fn accept_lipschitz_summary_ex(&mut self, summary: &LipschitzSummary) -> bool {
            if self.scaled_output_map.is_none() {
                return false;
            }
            self.inner.accept_lipschitz_summary_ex(summary)
        }

        fn observe_lipschitz_bound(&mut self, max_spectral_norm: f64, max_frobenius_norm: f64) {
            if self.scaled_output_map.is_some() {
                self.inner
                    .observe_lipschitz_bound(max_spectral_norm, max_frobenius_norm);
            }
        }

        fn observe_lipschitz_bound_ex(&mut self, summary: &LipschitzSummary) {
            if self.scaled_output_map.is_some() {
                self.inner.observe_lipschitz_bound_ex(summary);
            }
        }

        fn live_max_l2(&self) -> Option<f64> {
            self.inner.live_max_l2()
        }
    }

    // Fold `diag(2^{shifts})` into an equivalent `OutputMap` (`C_eff = C * D` / `I[rows] * D` / `D`)
    // so `PrimalUnscaleSink` preserves true O(1) streaming Lipschitz reduction + 75%/80% leaf cap
    // in `domain_decomp` even on stiff multiscale problems where primal equilibration triggers.
    let scaled_output_map = if sink.is_lipschitz_only() && sink.supports_lipschitz_summary() {
        const MAX_OM_ELEMS: usize = 1_048_576;
        if let Some(om) = sink.lipschitz_output_map() {
            if om.ny > 0 && om.c.len() == om.ny.saturating_mul(n) {
                let mut c = vec![0.0f64; om.c.len()];
                let mut ok = true;
                for i in 0..om.ny {
                    for k in 0..n {
                        let orig = om.c[i * n + k];
                        let v = exact_pow2_shift(orig, shifts[k]);
                        if !v.is_finite() || (orig != 0.0 && v == 0.0) {
                            ok = false;
                            break;
                        }
                        c[i * n + k] = v;
                    }
                    if !ok {
                        break;
                    }
                }
                ok.then_some(OutputMap {
                    ny: om.ny,
                    c,
                    d: vec![0.0; om.ny],
                })
            } else {
                None
            }
        } else if let Some(rows) = sink.lipschitz_row_indices() {
            let valid_rows: Vec<usize> = rows.iter().copied().filter(|&r| r < n).collect();
            let ny = valid_rows.len();
            if ny > 0 && ny.saturating_mul(n) <= MAX_OM_ELEMS {
                let mut c = vec![0.0f64; ny * n];
                let mut ok = true;
                for (out_i, &r) in valid_rows.iter().enumerate() {
                    let v = exact_pow2_shift(1.0, shifts[r]);
                    if !v.is_finite() || v == 0.0 {
                        ok = false;
                        break;
                    }
                    c[out_i * n + r] = v;
                }
                ok.then_some(OutputMap {
                    ny,
                    c,
                    d: vec![0.0; ny],
                })
            } else {
                None
            }
        } else if n > 0 && n.saturating_mul(n) <= MAX_OM_ELEMS {
            let mut c = vec![0.0f64; n * n];
            let mut ok = true;
            for i in 0..n {
                let v = exact_pow2_shift(1.0, shifts[i]);
                if !v.is_finite() || v == 0.0 {
                    ok = false;
                    break;
                }
                c[i * n + i] = v;
            }
            ok.then_some(OutputMap {
                ny: n,
                c,
                d: vec![0.0; n],
            })
        } else {
            None
        }
    } else {
        None
    };

    let mut unscale = PrimalUnscaleSink {
        inner: sink,
        n,
        p,
        shifts,
        scaled_output_map,
        f_z_buf: Vec::new(),
        g_z_buf: Vec::new(),
    };
    solve_with_sink_inner(sub_raw.as_view(), settings, &mut unscale, t0)
}

// ===========================================================================
// 2. Independent Bipartite Block Decomposition
// ===========================================================================

#[derive(Clone, Debug)]
pub struct BlockPartition {
    pub z_cols: Vec<usize>,
    pub p_cols: Vec<usize>,
    pub m_rows: Vec<usize>,
    pub k_rows: Vec<usize>,
}

/// Detect `>= 2` independent bipartite `(z, theta)` blocks on `&MpqpRaw`.
#[inline]
pub fn detect_independent_blocks(raw: &MpqpRaw) -> Option<Vec<BlockPartition>> {
    detect_independent_blocks_view(raw.as_view())
}

/// Zero-copy [`MpqpRawView`] variant of [`detect_independent_blocks`].
pub(crate) fn detect_independent_blocks_view(raw: MpqpRawView<'_>) -> Option<Vec<BlockPartition>> {
    let (n, m, p, kth) = (raw.n, raw.m, raw.p, raw.k_th);
    if n < 2
        || p < 2
        || !raw
            .thmin
            .iter()
            .zip(raw.thmax)
            .all(|(&lo, &hi)| lo.is_finite() && hi.is_finite() && lo < hi)
    {
        return None;
    }

    let total = n + p;
    let mut parent: Vec<usize> = (0..total).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let unite = |parent: &mut [usize], a: usize, b: usize| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[rb] = ra;
        }
    };

    for i in 0..n {
        for j in (i + 1)..n {
            if raw.h_sym(i, j) != 0.0 {
                unite(&mut parent, i, j);
            }
        }
        for t in 0..p {
            if raw.f_th[i * p + t] != 0.0 {
                unite(&mut parent, i, n + t);
            }
        }
    }
    for r in 0..m {
        let mut first = None;
        for i in 0..n {
            if raw.a[r * n + i] != 0.0 {
                if let Some(f) = first {
                    unite(&mut parent, f, i);
                } else {
                    first = Some(i);
                }
            }
        }
        for t in 0..p {
            if raw.b_th[r * p + t] != 0.0 {
                if let Some(f) = first {
                    unite(&mut parent, f, n + t);
                } else {
                    first = Some(n + t);
                }
            }
        }
        first?;
    }
    for c in 0..kth {
        let mut first = None;
        for t in 0..p {
            if raw.ath[t * kth + c] != 0.0 {
                if let Some(f) = first {
                    unite(&mut parent, f, n + t);
                } else {
                    first = Some(n + t);
                }
            }
        }
        first?;
    }

    let mut root_to_blk = vec![usize::MAX; total];
    let mut blocks: Vec<BlockPartition> = Vec::new();
    for i in 0..n {
        let rt = find(&mut parent, i);
        if root_to_blk[rt] == usize::MAX {
            root_to_blk[rt] = blocks.len();
            blocks.push(BlockPartition {
                z_cols: Vec::new(),
                p_cols: Vec::new(),
                m_rows: Vec::new(),
                k_rows: Vec::new(),
            });
        }
        blocks[root_to_blk[rt]].z_cols.push(i);
    }
    for t in 0..p {
        let rt = find(&mut parent, n + t);
        if root_to_blk[rt] == usize::MAX {
            return None;
        }
        blocks[root_to_blk[rt]].p_cols.push(t);
    }
    if blocks.len() < 2
        || blocks
            .iter()
            .any(|b| b.z_cols.is_empty() || b.p_cols.is_empty())
    {
        return None;
    }

    for r in 0..m {
        let node = (0..n)
            .find(|&i| raw.a[r * n + i] != 0.0)
            .or_else(|| (0..p).find(|&t| raw.b_th[r * p + t] != 0.0).map(|t| n + t))?;
        blocks[root_to_blk[find(&mut parent, node)]].m_rows.push(r);
    }
    for c in 0..kth {
        let node = (0..p)
            .find(|&t| raw.ath[t * kth + c] != 0.0)
            .map(|t| n + t)?;
        blocks[root_to_blk[find(&mut parent, node)]].k_rows.push(c);
    }
    Some(blocks)
}

fn extract_block_raw(raw: MpqpRawView<'_>, blk: &BlockPartition) -> MpqpRaw {
    let (nb, mb, pb, kb) = (
        blk.z_cols.len(),
        blk.m_rows.len(),
        blk.p_cols.len(),
        blk.k_rows.len(),
    );
    let mut h = vec![0.0f64; nb * nb];
    for (li, &gi) in blk.z_cols.iter().enumerate() {
        for (lj, &gj) in blk.z_cols.iter().enumerate() {
            h[li * nb + lj] = raw.h_sym(gi, gj);
        }
    }
    let f: Vec<f64> = blk.z_cols.iter().map(|&gi| raw.f[gi]).collect();
    let mut f_th = Vec::with_capacity(nb * pb);
    for &gi in &blk.z_cols {
        for &gt in &blk.p_cols {
            f_th.push(raw.f_th[gi * raw.p + gt]);
        }
    }
    let (mut a, mut b, mut b_th, mut eq) = (
        Vec::with_capacity(mb * nb),
        Vec::with_capacity(mb),
        Vec::with_capacity(mb * pb),
        Vec::new(),
    );
    for (lr, &gr) in blk.m_rows.iter().enumerate() {
        for &gi in &blk.z_cols {
            a.push(raw.a[gr * raw.n + gi]);
        }
        b.push(raw.b[gr]);
        for &gt in &blk.p_cols {
            b_th.push(raw.b_th[gr * raw.p + gt]);
        }
        if raw.eq.binary_search(&(gr as u32)).is_ok() {
            eq.push(lr as u32);
        }
    }
    let thmin: Vec<f64> = blk.p_cols.iter().map(|&gt| raw.thmin[gt]).collect();
    let thmax: Vec<f64> = blk.p_cols.iter().map(|&gt| raw.thmax[gt]).collect();
    // Preserve `(pb, kb)` row-major layout of `MpqpRaw::ath`!
    let mut ath = Vec::with_capacity(pb * kb);
    for &gt in &blk.p_cols {
        for &gc in &blk.k_rows {
            ath.push(raw.ath[gt * raw.k_th + gc]);
        }
    }
    let bth: Vec<f64> = blk.k_rows.iter().map(|&gc| raw.bth[gc]).collect();
    MpqpRaw {
        n: nb,
        m: mb,
        p: pb,
        k_th: kb,
        n_eq: eq.len(),
        flags: raw.flags,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin,
        thmax,
        ath,
        bth,
        eq,
        meta_json: String::new(),
    }
}

/// Merge per-block solver diagnostics and presolve metadata into aggregate counters.
fn merge_block_diag(
    agg_diag: &mut SolveDiagnostics,
    agg_pstats: &mut PhaseStats,
    sdiag: &SolveDiagnostics,
    spstats: &PhaseStats,
) {
    agg_diag.n_candidates_checked += sdiag.n_candidates_checked;
    agg_diag.n_lp_calls += sdiag.n_lp_calls;
    agg_diag.n_licq += sdiag.n_licq;
    agg_diag.n_qr_protected += sdiag.n_qr_protected;
    agg_diag.n_eft_ir_calls += sdiag.n_eft_ir_calls;
    agg_diag.n_thin_traversed += sdiag.n_thin_traversed;
    agg_diag.n_zero_vol_skipped += sdiag.n_zero_vol_skipped;
    agg_diag.n_ambiguous_radius_kept += sdiag.n_ambiguous_radius_kept;
    agg_diag.n_ambiguous_radius_thin += sdiag.n_ambiguous_radius_thin;
    agg_diag.n_ray_rescues += sdiag.n_ray_rescues;
    agg_diag.n_ray_probes += sdiag.n_ray_probes;
    agg_diag.inward_probes += sdiag.inward_probes;
    agg_diag.facet_anchor_lp_fallbacks += sdiag.facet_anchor_lp_fallbacks;
    agg_diag.max_kkt_residual = agg_diag.max_kkt_residual.max(sdiag.max_kkt_residual);
    agg_diag.cpu_tier_used = sdiag.cpu_tier_used.clone();
    agg_pstats.presolve.sym_order = agg_pstats
        .presolve
        .sym_order
        .max(spstats.presolve.sym_order);
    agg_pstats.presolve.bigm_dropped += spstats.presolve.bigm_dropped;
}

/// Explicit precedence rank for global multi-block terminal status selection:
/// `EmptyParameterDomain > NonConvex > Infeasible > Unbounded > InvalidInput > NumericalError > limits`.
#[inline]
fn block_status_precedence(st: &SolveStatus) -> u8 {
    match st {
        SolveStatus::EmptyParameterDomain => 6,
        SolveStatus::NonConvex => 5,
        SolveStatus::Infeasible => 4,
        SolveStatus::Unbounded => 3,
        SolveStatus::InvalidInput => 2,
        SolveStatus::NumericalError { .. } => 1,
        _ => 0,
    }
}

/// Map a terminal `SolveStatus` onto the matching `ProblemClass` when applicable.
#[inline]
fn class_for_terminal_status(st: &SolveStatus, agg_class: ProblemClass) -> ProblemClass {
    match st {
        SolveStatus::EmptyParameterDomain => ProblemClass::EmptyParameterDomain,
        SolveStatus::NonConvex => ProblemClass::NonConvex,
        SolveStatus::Infeasible => ProblemClass::Infeasible,
        _ => agg_class,
    }
}

/// Per-block summary collector for the `CountOnlySink` fast path; records lightweight per-region
/// metadata `(n_facets, k_active, radius_norm, is_qr)` only when `max_regions` is set so truncated
/// Cartesian prefixes match materialized streaming counts exactly.
struct BlockCountCollector {
    summary: CountOnlySink,
    record_limit: usize,
    regions: Vec<(u32, u32, f64, bool)>,
}

impl BlockCountCollector {
    fn new(record_limit: usize) -> Self {
        Self {
            summary: CountOnlySink::new(),
            record_limit,
            regions: Vec::new(),
        }
    }
}

impl RegionSink for BlockCountCollector {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        self.summary.on_region(view)?;
        if self.regions.len() < self.record_limit {
            self.regions.push((
                view.n_facets.min(u32::MAX as usize) as u32,
                view.active_set.len().min(u32::MAX as usize) as u32,
                view.cheb_radius_norm,
                view.flags.contains(RegionFlags::USED_QR_PROTECTION),
            ));
        }
        Ok(())
    }

    fn is_count_only(&self) -> bool {
        self.record_limit == 0
    }

    fn supports_count_summary(&self) -> bool {
        self.record_limit == 0
    }

    fn accept_count_summary(
        &mut self,
        n_regions: usize,
        total_halfspaces: usize,
        total_active: usize,
        min_radius_norm: f64,
        max_radius_norm: f64,
        n_qr_protected: usize,
    ) -> bool {
        if self.record_limit > 0 {
            return false;
        }
        self.summary.accept_count_summary(
            n_regions,
            total_halfspaces,
            total_active,
            min_radius_norm,
            max_radius_norm,
            n_qr_protected,
        )
    }
}

/// Exact power-of-2 row equilibration for equality constraints (`raw.eq`) prior to
/// `NormalizedProblem::from_view_unchecked`, ensuring `empqp-core`'s dependent-equality
/// consistency tolerance (`1e-9 * scale`) is invariant under extreme row scaling (e.g. `1e-12` or `1e+12`).
///
/// Uses pure IEEE-754 exponent shifts (zero mantissa rounding error) and preserves primal/parameter
/// coordinates and feasible sets identically. Returns `None` with zero allocations when `raw.n_eq == 0`
/// or every equality row is already well-scaled (`row_max in [0.25, 4.0]`).
pub(crate) fn equilibrate_equality_rows_view(raw: MpqpRawView<'_>) -> Option<MpqpRaw> {
    if raw.n_eq == 0 {
        return None;
    }
    let (n, p) = (raw.n, raw.p);
    let mut tc = [0.0f64; 32];
    let mut ts = [0.0f64; 32];
    let mut tc_heap = Vec::new();
    let mut ts_heap = Vec::new();
    let (theta_center, theta_scale): (&mut [f64], &mut [f64]) = if p <= 32 {
        (&mut tc[..p], &mut ts[..p])
    } else {
        tc_heap.resize(p, 0.0);
        ts_heap.resize(p, 0.0);
        (&mut tc_heap[..], &mut ts_heap[..])
    };
    for j in 0..p {
        let lo = raw.thmin[j];
        let hi = raw.thmax[j];
        if !(lo.is_finite() && hi.is_finite()) || lo > hi {
            return None;
        }
        theta_center[j] = 0.5 * lo + 0.5 * hi;
        theta_scale[j] = 0.5 * hi - 0.5 * lo;
    }

    let bin_exp = |x: f64| -> Option<i32> {
        if x == 0.0 || !x.is_finite() {
            return None;
        }
        let ax = x.abs();
        let (y, bias) = if ax < f64::MIN_POSITIVE {
            (ax * f64::from_bits((1023u64 + 64) << 52), 64i32)
        } else {
            (ax, 0i32)
        };
        let e = (((y.to_bits() >> 52) & 0x7ff) as i32) - 1023 - bias;
        Some(e)
    };

    let mut shifts = vec![0i32; raw.n_eq];
    let mut any_shift = false;
    for (ci, &row_u32) in raw.eq.iter().enumerate() {
        let r = row_u32 as usize;
        if r >= raw.m {
            return None;
        }
        let a_row = &raw.a[r * n..(r + 1) * n];
        let bth_row = &raw.b_th[r * p..(r + 1) * p];
        let b_r = raw.b[r];
        let mut a_max = 0.0f64;
        let mut raw_max = b_r.abs();
        let mut raw_min_nz = if b_r != 0.0 { b_r.abs() } else { f64::INFINITY };
        for &v in a_row {
            let av = v.abs();
            if !av.is_finite() {
                return None;
            }
            if av > a_max {
                a_max = av;
            }
            if av > raw_max {
                raw_max = av;
            }
            if av > 0.0 && av < raw_min_nz {
                raw_min_nz = av;
            }
        }
        let mut bth_scaled_max = 0.0f64;
        for j in 0..p {
            let v = bth_row[j];
            let av = v.abs();
            if !av.is_finite() {
                return None;
            }
            if av > raw_max {
                raw_max = av;
            }
            if av > 0.0 && av < raw_min_nz {
                raw_min_nz = av;
            }
            let sc = (v * theta_scale[j]).abs();
            if sc.is_finite() && sc > bth_scaled_max {
                bth_scaled_max = sc;
            }
        }
        if !b_r.is_finite() {
            return None;
        }
        let (bt_hi, bt_lo) = eft_dot(bth_row, theta_center);
        let (s_hi, s_lo) = two_sum(b_r, bt_hi);
        let b_shifted_abs = (s_hi + (s_lo + bt_lo)).abs();
        let row_metric = if b_shifted_abs.is_finite() {
            a_max.max(b_shifted_abs).max(bth_scaled_max)
        } else {
            raw_max
        };
        if !(row_metric > 0.0 && row_metric.is_finite()) {
            continue;
        }
        if (0.25..=4.0).contains(&row_metric) {
            continue;
        }
        let Some(e_row) = bin_exp(row_metric) else {
            continue;
        };
        let mut k = -e_row;
        if let Some(e_max) = bin_exp(raw_max) {
            // Keep `raw_max * 2^k <= 2^830` (~1e250) to avoid f64 overflow.
            k = k.min(830 - e_max);
        }
        if raw_min_nz.is_finite() {
            if let Some(e_min) = bin_exp(raw_min_nz) {
                // Keep `raw_min_nz * 2^k >= 2^-830` (~1e-250) to avoid subnormal underflow.
                k = k.max(-830 - e_min);
            }
        }
        k = k.clamp(-900, 900);
        if k != 0 {
            shifts[ci] = k;
            any_shift = true;
        }
    }

    if !any_shift {
        return None;
    }

    let mut scaled = MpqpRaw {
        n: raw.n,
        m: raw.m,
        p: raw.p,
        k_th: raw.k_th,
        n_eq: raw.n_eq,
        flags: raw.flags,
        h: raw.h.to_vec(),
        f: raw.f.to_vec(),
        f_th: raw.f_th.to_vec(),
        a: raw.a.to_vec(),
        b: raw.b.to_vec(),
        b_th: raw.b_th.to_vec(),
        thmin: raw.thmin.to_vec(),
        thmax: raw.thmax.to_vec(),
        ath: raw.ath.to_vec(),
        bth: raw.bth.to_vec(),
        eq: raw.eq.to_vec(),
        meta_json: String::new(),
    };
    for (ci, &row_u32) in raw.eq.iter().enumerate() {
        let k = shifts[ci];
        if k == 0 {
            continue;
        }
        let r = row_u32 as usize;
        let sc = f64::from_bits(((1023 + k) as u64) << 52);
        for v in &mut scaled.a[r * n..(r + 1) * n] {
            *v *= sc;
        }
        scaled.b[r] *= sc;
        for v in &mut scaled.b_th[r * p..(r + 1) * p] {
            *v *= sc;
        }
    }
    Some(scaled)
}

/// Extract a single certified feasible witness `(theta_orig, active_orig_u32)` for an unsolved
/// independent block when an earlier block hits `MemoryLimitReached` or `TimeLimitReached`,
/// ensuring observed `LipschitzSink` lower bounds retain a valid full-dimensional witness point.
fn extract_block_feasible_witness(
    sub_raw: &MpqpRaw,
    deadline: Option<Instant>,
    online_ws: &mut OnlineWorkspace,
) -> Option<(Vec<f64>, Vec<u32>)> {
    let prob = NormalizedProblem::from_view_unchecked(sub_raw.as_view()).ok()?;
    if matches!(
        prob.class,
        ProblemClass::EmptyParameterDomain
            | ProblemClass::NonConvex
            | ProblemClass::Infeasible
            | ProblemClass::Unbounded
    ) {
        return None;
    }
    // O(1) zero-LP fast path when unconstrained `theta_norm = 0` is strictly primal-feasible.
    if prob.class == ProblemClass::StrictConvexQp
        && prob.k_th_norm == 0
        && prob.b_th_norm.iter().all(|&b| b >= 0.0)
        && prob
            .w_const
            .as_deref()
            .is_some_and(|wc| wc.iter().all(|&w| w >= 0.0))
    {
        return Some((prob.theta_center.clone(), Vec::new()));
    }
    let k_center = if prob.k_th_norm == 0 {
        vec![0.0f64; prob.p_eff]
    } else {
        let k_cheb = solve_chebyshev_ball_lp_with_cert_deadline(
            &prob.a_th_norm,
            &prob.b_th_norm,
            None,
            prob.k_th_norm,
            prob.p_eff,
            true,
            None,
            None,
            deadline,
        );
        if k_cheb.status != ChebStatus::Optimal {
            return None;
        }
        k_cheb.center.into_vec()
    };
    let online = OnlineSolver::from_normalized(&prob).ok()?;
    let th_norm =
        find_feasible_seed_theta(&prob, &online, &k_center, online_ws, deadline).ok()??;
    let mut th_orig = vec![0.0f64; prob.p_orig];
    prob.theta_norm_to_orig(&th_norm, &mut th_orig);
    online_ws.set_deadline(deadline);
    let sol = online.solve_at_into(&th_orig, online_ws);
    if sol.status != OnlineStatus::Optimal {
        return None;
    }
    let mut act: Vec<u32> = sol.active_set.iter().map(|&i| i as u32).collect();
    act.sort_unstable();
    act.dedup();
    Some((th_orig, act))
}

/// Screen remaining unsolved blocks for higher-precedence terminal conditions
/// (`EmptyParameterDomain > NonConvex > Infeasible > Unbounded > ...`) without enumerating
/// their critical regions. Only `EmptyParameterDomain` returns immediately; all other statuses
/// scan remaining blocks and keep the highest-precedence status.
fn refine_block_terminal_status(
    sub_raws: &[MpqpRaw],
    start_idx: usize,
    mut best_status: SolveStatus,
    deadline: Option<Instant>,
) -> SolveStatus {
    let needs_screen = matches!(
        best_status,
        SolveStatus::Infeasible
            | SolveStatus::Unbounded
            | SolveStatus::RegionLimitReached
            | SolveStatus::MemoryLimitReached
            | SolveStatus::TimeLimitReached
            | SolveStatus::NumericalError { .. }
    );
    if !needs_screen {
        return best_status;
    }
    let update_best = |best: &mut SolveStatus, cand: SolveStatus| {
        if block_status_precedence(&cand) > block_status_precedence(best) {
            *best = cand;
        }
    };
    let mut online_ws = OnlineWorkspace::default();
    online_ws.set_deadline(deadline);
    for sub_raw in &sub_raws[start_idx..] {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        let Ok(prob) = NormalizedProblem::from_view_unchecked(sub_raw.as_view()) else {
            update_best(&mut best_status, SolveStatus::InvalidInput);
            continue;
        };
        if prob.class == ProblemClass::EmptyParameterDomain {
            return SolveStatus::EmptyParameterDomain;
        }
        // Always screen polytope parameter domain first so an empty `A_th theta <= b_th` on any
        // block takes global precedence over `NonConvex` / `Infeasible` / `Unbounded`.
        let k_center_opt = if prob.k_th_norm == 0 {
            Some(vec![0.0f64; prob.p_eff])
        } else {
            let k_cheb = solve_chebyshev_ball_lp_with_cert_deadline(
                &prob.a_th_norm,
                &prob.b_th_norm,
                None,
                prob.k_th_norm,
                prob.p_eff,
                true,
                None,
                None,
                deadline,
            );
            if k_cheb.status == ChebStatus::Infeasible || k_cheb.r_upper_64 < 0.0 {
                return SolveStatus::EmptyParameterDomain;
            }
            (k_cheb.status == ChebStatus::Optimal).then(|| k_cheb.center.into_vec())
        };
        match prob.class {
            ProblemClass::NonConvex => {
                update_best(&mut best_status, SolveStatus::NonConvex);
                continue;
            }
            ProblemClass::Infeasible => {
                update_best(&mut best_status, SolveStatus::Infeasible);
                continue;
            }
            ProblemClass::Unbounded => {
                update_best(&mut best_status, SolveStatus::Unbounded);
                continue;
            }
            _ => {}
        }
        // Skip seed feasibility search once `best_status` already outranks `Infeasible`/`Unbounded`.
        if block_status_precedence(&best_status)
            >= block_status_precedence(&SolveStatus::Infeasible)
        {
            continue;
        }
        let Some(k_center) = k_center_opt else {
            continue;
        };
        if let Ok(online) = OnlineSolver::from_normalized(&prob) {
            match find_feasible_seed_theta(&prob, &online, &k_center, &mut online_ws, deadline) {
                Ok(Some(_)) => {}
                Ok(None) => update_best(&mut best_status, SolveStatus::Infeasible),
                Err(SolveStatus::NonConvex) => {
                    update_best(&mut best_status, SolveStatus::NonConvex)
                }
                Err(SolveStatus::Unbounded) => {
                    update_best(&mut best_status, SolveStatus::Unbounded)
                }
                Err(_) => {}
            }
        }
    }
    best_status
}

/// Solve `raw` via independent block decomposition and stream Cartesian product into `sink`.
pub(crate) fn solve_block_decomposed(
    raw: MpqpRawView<'_>,
    blocks: &[BlockPartition],
    settings: &SolveSettings,
    sink: &mut dyn RegionSink,
    t0: Instant,
) -> (
    SolveStatus,
    ProblemClass,
    Vec<f64>,
    Vec<f64>,
    SolveDiagnostics,
    usize,
    PhaseStats,
    f64,
) {
    let deadline = settings.limits.max_time_secs.and_then(|s| {
        Duration::try_from_secs_f64(s.max(0.0))
            .ok()
            .and_then(|d| t0.checked_add(d))
    });
    let th_center: Vec<f64> = (0..raw.p)
        .map(|j| 0.5 * raw.thmin[j] + 0.5 * raw.thmax[j])
        .collect();
    let th_scale: Vec<f64> = (0..raw.p)
        .map(|j| 0.5 * raw.thmax[j] - 0.5 * raw.thmin[j])
        .collect();

    let mut agg_diag = SolveDiagnostics::default();
    let mut agg_pstats = PhaseStats::default();
    agg_pstats.presolve.decomposed_blocks = blocks.len();

    // Extract and pre-classify ALL blocks first so global status precedence
    // (`EmptyParameterDomain` > `NonConvex` > `Infeasible`) matches monolithic normalization.
    let sub_raws: Vec<MpqpRaw> = blocks
        .iter()
        .map(|blk| extract_block_raw(raw, blk))
        .collect();
    let (mut all_lp, mut all_sc) = (true, true);
    let (mut any_empty_dom, mut any_nonconvex, mut any_infeas) = (false, false, false);
    for sub_raw in &sub_raws {
        let prob = match NormalizedProblem::from_view_unchecked(sub_raw.as_view()) {
            Ok(p) => p,
            Err(_) => {
                agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
                return (
                    SolveStatus::InvalidInput,
                    ProblemClass::StrictConvexQp,
                    th_center,
                    th_scale,
                    agg_diag,
                    0,
                    agg_pstats,
                    0.0,
                );
            }
        };
        match prob.class {
            ProblemClass::EmptyParameterDomain => any_empty_dom = true,
            ProblemClass::NonConvex => any_nonconvex = true,
            ProblemClass::Infeasible => any_infeas = true,
            ProblemClass::LinearProgram => {
                all_sc = false;
            }
            ProblemClass::StrictConvexQp => {
                all_lp = false;
            }
            ProblemClass::PositiveSemidefiniteQp | ProblemClass::Unbounded => {
                all_lp = false;
                all_sc = false;
            }
        }
    }
    if any_empty_dom {
        agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
        return (
            SolveStatus::EmptyParameterDomain,
            ProblemClass::EmptyParameterDomain,
            th_center,
            th_scale,
            agg_diag,
            0,
            agg_pstats,
            0.0,
        );
    }
    if any_nonconvex {
        agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
        return (
            SolveStatus::NonConvex,
            ProblemClass::NonConvex,
            th_center,
            th_scale,
            agg_diag,
            0,
            agg_pstats,
            0.0,
        );
    }
    if any_infeas {
        agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
        return (
            SolveStatus::Infeasible,
            ProblemClass::Infeasible,
            th_center,
            th_scale,
            agg_diag,
            0,
            agg_pstats,
            0.0,
        );
    }
    let agg_class = if all_lp {
        ProblemClass::LinearProgram
    } else if all_sc {
        ProblemClass::StrictConvexQp
    } else {
        ProblemClass::PositiveSemidefiniteQp
    };

    // Constant-memory `CountOnlySink` fast path: solve every block with zero table materialization
    // and synthesize exact Cartesian counts (with exact prefix counts when `max_regions` truncates
    // and clean fallback to regular materialization if `accept_count_summary` returns `false`).
    if sink.is_count_only() && sink.supports_count_summary() {
        let record_limit = settings
            .limits
            .max_regions
            .map_or(0, |mr| mr.min(1_000_000));
        let mut block_cols: Vec<BlockCountCollector> = Vec::with_capacity(sub_raws.len());
        let mut any_block_region_limit = false;
        let mut any_block_solved_zero = false;
        for (b_idx, sub_raw) in sub_raws.iter().enumerate() {
            let mut sub_col = BlockCountCollector::new(record_limit);
            let (st, _cls, _sc, _ss, sdiag, _, spstats, _) =
                solve_with_sink_inner(sub_raw.as_view(), settings, &mut sub_col, t0);
            merge_block_diag(&mut agg_diag, &mut agg_pstats, &sdiag, &spstats);
            match st {
                SolveStatus::Solved => {
                    if sub_col.summary.n_regions == 0 {
                        any_block_solved_zero = true;
                    }
                    block_cols.push(sub_col);
                }
                SolveStatus::RegionLimitReached if settings.limits.max_regions.is_some() => {
                    // Continue scanning remaining blocks so any higher-precedence terminal status
                    // or bounded 0-region block (`prod == 0 => Solved, 0`) overrides truncation.
                    any_block_region_limit = true;
                    block_cols.push(sub_col);
                }
                _ => {
                    let final_st = refine_block_terminal_status(&sub_raws, b_idx + 1, st, deadline);
                    let final_cls = class_for_terminal_status(&final_st, agg_class);
                    agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
                    return (
                        final_st, final_cls, th_center, th_scale, agg_diag, 0, agg_pstats, 0.0,
                    );
                }
            }
        }

        if any_block_solved_zero {
            agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
            return (
                SolveStatus::Solved,
                agg_class,
                th_center,
                th_scale,
                agg_diag,
                0,
                agg_pstats,
                0.0,
            );
        }

        let mut total_prod: u128 = 1;
        let mut total_non_qr: u128 = 1;
        let mut min_r = f64::INFINITY;
        let mut max_r = f64::INFINITY;
        for bc in &block_cols {
            total_prod = total_prod.saturating_mul(bc.summary.n_regions as u128);
            let non_qr = bc
                .summary
                .n_regions
                .saturating_sub(bc.summary.n_qr_protected) as u128;
            total_non_qr = total_non_qr.saturating_mul(non_qr);
            if bc.summary.n_regions > 0 {
                min_r = min_r.min(bc.summary.min_radius_norm);
                max_r = max_r.min(bc.summary.max_radius_norm);
            }
        }

        let (emit_n, emit_status) = if let Some(max_r_lim) = settings.limits.max_regions {
            if any_block_region_limit || total_prod > max_r_lim as u128 {
                (max_r_lim, SolveStatus::RegionLimitReached)
            } else {
                (total_prod as usize, SolveStatus::Solved)
            }
        } else if total_prod > usize::MAX as u128 {
            (usize::MAX, SolveStatus::RegionLimitReached)
        } else {
            (total_prod as usize, SolveStatus::Solved)
        };

        if emit_n == 0 {
            agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
            return (
                emit_status,
                agg_class,
                th_center,
                th_scale,
                agg_diag,
                0,
                agg_pstats,
                0.0,
            );
        }

        let (hs_out, act_out, min_r_out, max_r_out, qr_out) = if emit_status == SolveStatus::Solved
            && !any_block_region_limit
        {
            let mut total_hs_u128: u128 = 0;
            let mut total_act_u128: u128 = 0;
            for bc in &block_cols {
                let other = total_prod / (bc.summary.n_regions as u128);
                total_hs_u128 = total_hs_u128
                    .saturating_add((bc.summary.total_halfspaces as u128).saturating_mul(other));
                total_act_u128 = total_act_u128
                    .saturating_add((bc.summary.total_active as u128).saturating_mul(other));
            }
            let n_qr_u128 = total_prod.saturating_sub(total_non_qr);
            (
                total_hs_u128.min(usize::MAX as u128) as usize,
                total_act_u128.min(usize::MAX as u128) as usize,
                min_r,
                max_r,
                n_qr_u128.min(emit_n as u128) as usize,
            )
        } else if emit_n <= record_limit
            && block_cols
                .iter()
                .all(|bc| !bc.regions.is_empty() && bc.regions.len() == bc.summary.n_regions)
        {
            let mut chosen = vec![0usize; block_cols.len()];
            let (mut hs_acc, mut act_acc, mut qr_acc) = (0usize, 0usize, 0usize);
            let (mut r_lo, mut r_hi) = (f64::INFINITY, 0.0f64);
            for _ in 0..emit_n {
                let mut r_tuple = f64::INFINITY;
                let mut tuple_qr = false;
                for (b, bc) in block_cols.iter().enumerate() {
                    let (nf, na, rad, is_qr) = bc.regions[chosen[b]];
                    hs_acc = hs_acc.saturating_add(nf as usize);
                    act_acc = act_acc.saturating_add(na as usize);
                    r_tuple = r_tuple.min(rad);
                    tuple_qr |= is_qr;
                }
                r_lo = r_lo.min(r_tuple);
                r_hi = r_hi.max(r_tuple);
                if tuple_qr {
                    qr_acc += 1;
                }
                let mut carry = true;
                for b in (0..block_cols.len()).rev() {
                    if carry {
                        chosen[b] += 1;
                        if chosen[b] < block_cols[b].regions.len() {
                            carry = false;
                        } else {
                            chosen[b] = 0;
                        }
                    }
                }
                if carry {
                    break;
                }
            }
            (hs_acc, act_acc, r_lo, r_hi, qr_acc)
        } else {
            // Large truncation cap (> 1M regions): report consistent scaled per-region counts
            // bounded by `emit_n`, never raw untruncated full-product sums.
            let mut hs_per_emit: u128 = 0;
            let mut act_per_emit: u128 = 0;
            for bc in &block_cols {
                let nr = (bc.summary.n_regions as u128).max(1);
                let avg_hs = (bc.summary.total_halfspaces as u128).div_ceil(nr);
                let avg_act = (bc.summary.total_active as u128).div_ceil(nr);
                hs_per_emit = hs_per_emit.saturating_add(avg_hs);
                act_per_emit = act_per_emit.saturating_add(avg_act);
            }
            let emit_u = emit_n as u128;
            let n_qr_u128 = total_prod.saturating_sub(total_non_qr);
            (
                hs_per_emit.saturating_mul(emit_u).min(usize::MAX as u128) as usize,
                act_per_emit.saturating_mul(emit_u).min(usize::MAX as u128) as usize,
                min_r,
                max_r,
                n_qr_u128.min(emit_u) as usize,
            )
        };

        if sink.accept_count_summary(emit_n, hs_out, act_out, min_r_out, max_r_out, qr_out) {
            agg_diag.n_regions = emit_n;
            agg_diag.n_ambiguous_radius_kept = agg_diag.n_ambiguous_radius_kept.min(emit_n);
            agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
            return (
                emit_status,
                agg_class,
                th_center,
                th_scale,
                agg_diag,
                0,
                agg_pstats,
                0.0,
            );
        }
        // Sink declined summary aggregation: reset counters and fall back to regular materialization.
        agg_diag = SolveDiagnostics::default();
        agg_pstats = PhaseStats::default();
        agg_pstats.presolve.decomposed_blocks = blocks.len();
    }

    // Constant-memory `LipschitzSink` fast path for independent block-diagonal problems
    // (`M = block_diag(M_1, ..., M_B)` preserves exact `L2 = max_b L2_b`, `L1 = max_b L1_b`,
    // `Linf = max_b Linf_b`, and `Fro = sqrt(sum_b Fro_b^2)` whenever `output_map.is_none()`).
    if sink.is_lipschitz_only()
        && sink.supports_lipschitz_summary()
        && sink.lipschitz_output_map().is_none()
        && settings.limits.max_regions.is_none()
    {
        let row_filter = sink.lipschitz_row_indices().map(|r| r.to_vec());
        let mut block_lips: Vec<LipschitzSink> = Vec::with_capacity(sub_raws.len());
        let mut any_block_solved_zero = false;
        for (b_idx, (sub_raw, blk)) in sub_raws.iter().zip(blocks.iter()).enumerate() {
            let mut sub_lip = if let Some(ref rows) = row_filter {
                let mut sub_rows = Vec::new();
                for &gr in rows {
                    if let Some(li) = blk.z_cols.iter().position(|&z| z == gr) {
                        sub_rows.push(li);
                    }
                }
                LipschitzSink::with_row_indices(sub_raw.n, sub_raw.p, sub_rows)
            } else {
                LipschitzSink::new(sub_raw.n, sub_raw.p)
            };
            let (st, _cls, _sc, _ss, sdiag, _, spstats, _) =
                solve_with_sink_inner(sub_raw.as_view(), settings, &mut sub_lip, t0);
            merge_block_diag(&mut agg_diag, &mut agg_pstats, &sdiag, &spstats);
            match st {
                SolveStatus::Solved => {
                    if sub_lip.n_regions == 0 {
                        any_block_solved_zero = true;
                    }
                    block_lips.push(sub_lip);
                }
                _ => {
                    let final_st = refine_block_terminal_status(&sub_raws, b_idx + 1, st, deadline);
                    if matches!(
                        final_st,
                        SolveStatus::TimeLimitReached | SolveStatus::MemoryLimitReached
                    ) {
                        let mut partial_l2 = sub_lip.max_spectral_norm;
                        let mut partial_l1 = sub_lip.max_l1_norm;
                        let mut partial_linf = sub_lip.max_linf_norm;
                        let mut fro_parts = vec![sub_lip.max_frobenius_norm];
                        let mut any_obs = sub_lip.n_regions > 0
                            || sub_lip.max_spectral_norm > 0.0
                            || sub_lip.max_frobenius_norm > 0.0
                            || sub_lip.max_l1_norm > 0.0
                            || sub_lip.max_linf_norm > 0.0;
                        for bl in &block_lips {
                            any_obs |= bl.n_regions > 0
                                || bl.max_spectral_norm > 0.0
                                || bl.max_frobenius_norm > 0.0
                                || bl.max_l1_norm > 0.0
                                || bl.max_linf_norm > 0.0;
                            partial_l2 =
                                crate::sinks::max_propagate_nan(partial_l2, bl.max_spectral_norm);
                            partial_l1 =
                                crate::sinks::max_propagate_nan(partial_l1, bl.max_l1_norm);
                            partial_linf =
                                crate::sinks::max_propagate_nan(partial_linf, bl.max_linf_norm);
                            fro_parts.push(bl.max_frobenius_norm);
                        }
                        if any_obs {
                            let mut worst_c = vec![0.0f64; raw.p];
                            let mut worst_act = Vec::new();
                            let mut all_centers_ok = true;
                            let mut wit_ws = OnlineWorkspace::default();
                            for (k, blk) in blocks.iter().enumerate() {
                                let known_bl = if k < block_lips.len() {
                                    Some(&block_lips[k])
                                } else if k == b_idx {
                                    Some(&sub_lip)
                                } else {
                                    None
                                };
                                if let Some(bl) = known_bl.filter(|bl| {
                                    bl.worst_cheb_center_orig.len() == blk.p_cols.len()
                                }) {
                                    for (sj, &gj) in blk.p_cols.iter().enumerate() {
                                        worst_c[gj] = bl.worst_cheb_center_orig[sj];
                                    }
                                    for &lr in &bl.worst_active_set {
                                        if let Some(&gr) = blk.m_rows.get(lr as usize) {
                                            worst_act.push(gr as u32);
                                        }
                                    }
                                } else if let Some((th_b, act_b)) = extract_block_feasible_witness(
                                    &sub_raws[k],
                                    deadline,
                                    &mut wit_ws,
                                ) {
                                    if th_b.len() == blk.p_cols.len() {
                                        for (sj, &gj) in blk.p_cols.iter().enumerate() {
                                            worst_c[gj] = th_b[sj];
                                        }
                                        for lr in act_b {
                                            if let Some(&gr) = blk.m_rows.get(lr as usize) {
                                                worst_act.push(gr as u32);
                                            }
                                        }
                                    } else {
                                        all_centers_ok = false;
                                    }
                                } else {
                                    all_centers_ok = false;
                                }
                            }
                            if all_centers_ok {
                                worst_act.sort_unstable();
                            }
                            let partial_summary = LipschitzSummary {
                                n_regions: 0,
                                max_spectral_norm: partial_l2,
                                max_frobenius_norm: crate::kkt::overflow_safe_l2(&fro_parts),
                                max_l1_norm: partial_l1,
                                max_linf_norm: partial_linf,
                                worst_region_idx: None,
                                worst_cheb_center_orig: if all_centers_ok {
                                    worst_c
                                } else {
                                    Vec::new()
                                },
                                worst_active_set: if all_centers_ok {
                                    worst_act
                                } else {
                                    Vec::new()
                                },
                            };
                            sink.observe_lipschitz_bound_ex(&partial_summary);
                        }
                    }
                    let final_cls = class_for_terminal_status(&final_st, agg_class);
                    agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
                    return (
                        final_st, final_cls, th_center, th_scale, agg_diag, 0, agg_pstats, 0.0,
                    );
                }
            }
        }

        if any_block_solved_zero {
            agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
            return (
                SolveStatus::Solved,
                agg_class,
                th_center,
                th_scale,
                agg_diag,
                0,
                agg_pstats,
                0.0,
            );
        }

        let mut total_prod: u128 = 1;
        let mut max_l2 = 0.0f64;
        let mut max_l1 = 0.0f64;
        let mut max_linf = 0.0f64;
        let mut fro_parts = Vec::with_capacity(block_lips.len());
        for bl in &block_lips {
            total_prod = total_prod.saturating_mul(bl.n_regions as u128);
            max_l2 = max_l2.max(bl.max_spectral_norm);
            max_l1 = max_l1.max(bl.max_l1_norm);
            max_linf = max_linf.max(bl.max_linf_norm);
            fro_parts.push(bl.max_frobenius_norm);
        }
        let max_fro = crate::kkt::overflow_safe_l2(&fro_parts);

        let (emit_n, emit_status) = if total_prod > usize::MAX as u128 {
            (usize::MAX, SolveStatus::RegionLimitReached)
        } else {
            (total_prod as usize, SolveStatus::Solved)
        };

        let mut worst_c = vec![0.0f64; raw.p];
        let mut worst_act = Vec::new();
        let mut all_centers_ok = true;
        let mut worst_idx_u128: Option<u128> = Some(0);
        for (bl, blk) in block_lips.iter().zip(blocks.iter()) {
            if bl.worst_cheb_center_orig.len() == blk.p_cols.len() {
                for (sj, &gj) in blk.p_cols.iter().enumerate() {
                    worst_c[gj] = bl.worst_cheb_center_orig[sj];
                }
            } else {
                all_centers_ok = false;
            }
            for &lr in &bl.worst_active_set {
                if let Some(&gr) = blk.m_rows.get(lr as usize) {
                    worst_act.push(gr as u32);
                }
            }
            worst_idx_u128 = worst_idx_u128.and_then(|acc| {
                let wi = bl.worst_region_idx? as u128;
                acc.checked_mul(bl.n_regions as u128)?.checked_add(wi)
            });
        }
        worst_act.sort_unstable();
        let worst_region_idx = worst_idx_u128.and_then(|v| usize::try_from(v).ok());

        let summary = LipschitzSummary {
            n_regions: emit_n,
            max_spectral_norm: max_l2,
            max_frobenius_norm: max_fro,
            max_l1_norm: max_l1,
            max_linf_norm: max_linf,
            worst_region_idx,
            worst_cheb_center_orig: if all_centers_ok { worst_c } else { Vec::new() },
            worst_active_set: if all_centers_ok {
                worst_act
            } else {
                Vec::new()
            },
        };
        if sink.accept_lipschitz_summary_ex(&summary) {
            agg_diag.n_regions = emit_n;
            agg_diag.n_ambiguous_radius_kept = agg_diag.n_ambiguous_radius_kept.min(emit_n);
            agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
            return (
                emit_status,
                agg_class,
                th_center,
                th_scale,
                agg_diag,
                0,
                agg_pstats,
                0.0,
            );
        }
        agg_diag = SolveDiagnostics::default();
        agg_pstats = PhaseStats::default();
        agg_pstats.presolve.decomposed_blocks = blocks.len();
    }

    let mut block_sols: Vec<ExplicitSolution> = Vec::with_capacity(blocks.len());
    let mut accumulated_block_bytes: usize = 0;
    let mut any_block_region_limit = false;
    let mut any_block_solved_zero = false;

    for (b_idx, sub_raw) in sub_raws.iter().enumerate() {
        let mut sub_settings = settings.clone();
        if let Some(max_mem) = settings.limits.max_memory_bytes {
            if accumulated_block_bytes >= max_mem {
                let final_st = refine_block_terminal_status(
                    &sub_raws,
                    b_idx,
                    SolveStatus::MemoryLimitReached,
                    deadline,
                );
                let final_cls = class_for_terminal_status(&final_st, agg_class);
                agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
                return (
                    final_st, final_cls, th_center, th_scale, agg_diag, 0, agg_pstats, 0.0,
                );
            }
            sub_settings.limits.max_memory_bytes = Some(max_mem - accumulated_block_bytes);
        }
        let mut sub_sink = FullExplicitSink::new(
            sub_raw.n,
            sub_raw.m,
            sub_raw.p,
            sub_settings.output.compute_primal_laws,
            sub_settings.limits.max_memory_bytes,
        );
        let (st, cls, sc, ss, sdiag, _, spstats, _) =
            solve_with_sink_inner(sub_raw.as_view(), &sub_settings, &mut sub_sink, t0);
        merge_block_diag(&mut agg_diag, &mut agg_pstats, &sdiag, &spstats);

        match st {
            SolveStatus::Solved => {
                if sub_sink.n_regions == 0 {
                    any_block_solved_zero = true;
                }
            }
            SolveStatus::RegionLimitReached if settings.limits.max_regions.is_some() => {
                any_block_region_limit = true;
            }
            _ => {
                let final_st = refine_block_terminal_status(&sub_raws, b_idx + 1, st, deadline);
                let final_cls = class_for_terminal_status(&final_st, agg_class);
                agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
                return (
                    final_st, final_cls, th_center, th_scale, agg_diag, 0, agg_pstats, 0.0,
                );
            }
        }
        accumulated_block_bytes = accumulated_block_bytes.saturating_add(sub_sink.current_bytes());
        if settings
            .limits
            .max_memory_bytes
            .is_some_and(|max_mem| accumulated_block_bytes > max_mem)
        {
            let final_st = refine_block_terminal_status(
                &sub_raws,
                b_idx + 1,
                SolveStatus::MemoryLimitReached,
                deadline,
            );
            let final_cls = class_for_terminal_status(&final_st, agg_class);
            agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
            return (
                final_st, final_cls, th_center, th_scale, agg_diag, 0, agg_pstats, 0.0,
            );
        }
        block_sols.push(sub_sink.into_solution(
            st,
            cls,
            settings.min_norm_radius,
            sc,
            ss,
            None,
            sdiag,
        ));
    }

    if any_block_solved_zero {
        agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
        return (
            SolveStatus::Solved,
            agg_class,
            th_center,
            th_scale,
            agg_diag,
            0,
            agg_pstats,
            0.0,
        );
    }

    let (mut chosen, mut emit_status) = (
        vec![0usize; blocks.len()],
        if any_block_region_limit {
            SolveStatus::RegionLimitReached
        } else {
            SolveStatus::Solved
        },
    );
    let total_prod: usize = block_sols
        .iter()
        .try_fold(1usize, |acc, s| acc.checked_mul(s.n_regions))
        .unwrap_or(usize::MAX);
    if total_prod > 0 {
        loop {
            if settings
                .limits
                .max_regions
                .is_some_and(|mr| agg_diag.n_regions >= mr)
            {
                emit_status = SolveStatus::RegionLimitReached;
                break;
            }
            if settings
                .limits
                .max_time_secs
                .is_some_and(|mt| t0.elapsed().as_secs_f64() >= mt)
            {
                emit_status = SolveStatus::TimeLimitReached;
                break;
            }
            let n_facets: usize = (0..blocks.len())
                .map(|b| block_sols[b].region_halfspaces(chosen[b]).1.len())
                .sum();
            if let Some(max_mem) = settings.limits.max_memory_bytes {
                if accumulated_block_bytes
                    .saturating_add(sink.current_bytes())
                    .saturating_add(sink.extra_bytes_per_region(raw.n, raw.p, n_facets))
                    > max_mem
                {
                    emit_status = SolveStatus::MemoryLimitReached;
                    break;
                }
            }

            let (n, p) = (raw.n, raw.p);
            let mut active_set = Vec::new();
            let (mut a_norm, mut b_norm) =
                (vec![0.0f64; n_facets * p], Vec::with_capacity(n_facets));
            let (mut a_orig, mut b_orig) =
                (vec![0.0f64; n_facets * p], Vec::with_capacity(n_facets));
            let (mut c_norm, mut c_orig, mut r_norm) =
                (vec![0.0f64; p], vec![0.0f64; p], f64::INFINITY);
            let mut f_z = settings
                .output
                .compute_primal_laws
                .then(|| vec![0.0f64; n * p]);
            let mut g_z = settings.output.compute_primal_laws.then(|| vec![0.0f64; n]);
            let (mut flags, mut f_off) = (RegionFlags::empty(), 0usize);

            for (b_idx, blk) in blocks.iter().enumerate() {
                let (sol, r_idx, pb) = (&block_sols[b_idx], chosen[b_idx], blk.p_cols.len());
                for &lr in sol.region_active_set(r_idx) {
                    active_set.push(blk.m_rows[lr as usize] as u32);
                }
                let (ao_b, bo_b) = sol.region_halfspaces(r_idx);
                let nf_b = bo_b.len();
                for fi in 0..nf_b {
                    let (mut rhs_n, mut nrm2_n) = (bo_b[fi], 0.0f64);
                    for (sj, &gj) in blk.p_cols.iter().enumerate() {
                        let a_o = ao_b[fi * pb + sj];
                        a_orig[(f_off + fi) * p + gj] = a_o;
                        let a_n = a_o * th_scale[gj];
                        a_norm[(f_off + fi) * p + gj] = a_n;
                        rhs_n = fmadd(-a_o, th_center[gj], rhs_n);
                        nrm2_n = fmadd(a_n, a_n, nrm2_n);
                    }
                    let nrm_n = nrm2_n.sqrt();
                    if nrm_n > 0.0 && nrm_n.is_finite() {
                        let inv = 1.0 / nrm_n;
                        for &gj in &blk.p_cols {
                            a_norm[(f_off + fi) * p + gj] *= inv;
                        }
                        rhs_n *= inv;
                    }
                    b_norm.push(rhs_n);
                    b_orig.push(bo_b[fi]);
                }
                f_off += nf_b;

                let co_b = sol.region_cheb_center(r_idx);
                for (sj, &gj) in blk.p_cols.iter().enumerate() {
                    c_orig[gj] = co_b[sj];
                    c_norm[gj] = (co_b[sj] - th_center[gj]) / th_scale[gj];
                }
                r_norm = r_norm.min(sol.cheb_radii_norm[r_idx]);
                flags = RegionFlags(flags.0 | sol.region_flags[r_idx]);
                if let (Some(ref mut fz_out), Some(ref mut gz_out), Some((fz_b, gz_b))) =
                    (&mut f_z, &mut g_z, sol.region_law(r_idx))
                {
                    for (li, &gi) in blk.z_cols.iter().enumerate() {
                        gz_out[gi] = gz_b[li];
                        for (sj, &gj) in blk.p_cols.iter().enumerate() {
                            fz_out[gi * p + gj] = fz_b[li * pb + sj];
                        }
                    }
                }
            }
            active_set.sort_unstable();
            let view = RegionView {
                region_idx: agg_diag.n_regions,
                active_set: &active_set,
                n_facets,
                a_norm: &a_norm,
                b_norm: &b_norm,
                a_orig: &a_orig,
                b_orig: &b_orig,
                cheb_center_norm: &c_norm,
                cheb_center_orig: &c_orig,
                cheb_radius_norm: r_norm,
                f_z: f_z.as_deref(),
                g_z: g_z.as_deref(),
                flags,
            };
            if let Err(st) = sink.on_region(&view) {
                emit_status = st;
                break;
            }
            agg_diag.n_regions += 1;

            let mut carry = true;
            for b in (0..blocks.len()).rev() {
                if carry {
                    chosen[b] += 1;
                    if chosen[b] < block_sols[b].n_regions {
                        carry = false;
                    } else {
                        chosen[b] = 0;
                    }
                }
            }
            if carry {
                break;
            }
        }
    }

    agg_diag.n_ambiguous_radius_kept = agg_diag.n_ambiguous_radius_kept.min(agg_diag.n_regions);
    agg_diag.solve_time_secs = t0.elapsed().as_secs_f64();
    (
        emit_status,
        agg_class,
        th_center,
        th_scale,
        agg_diag,
        0,
        agg_pstats,
        0.0,
    )
}

// ===========================================================================
// 3. Certified Four-Layer Big-M Redundant Inequality Presolve
// ===========================================================================

/// Higham's rounding-error factor `gamma_k = k u / (1 - k u)` with `u = 0.5 * f64::EPSILON`.
pub(crate) use crate::kkt_precomp::higham_gamma_kkt as higham_gamma;

/// Exact power-of-2 reciprocal scaling `2^{-e}` mapping `nrm` into `[1.0, 2.0)` with zero mantissa rounding.
#[inline]
fn pow2_inv_scale(nrm: f64) -> f64 {
    if !nrm.is_finite() || nrm <= 1e-280 || nrm >= 1e280 {
        return 1.0;
    }
    let exp_bits = ((nrm.to_bits() >> 52) & 0x7ff) as i32;
    if exp_bits <= 30 || exp_bits >= 2016 {
        return 1.0;
    }
    let inv_exp = (2046 - exp_bits) as u64;
    f64::from_bits(inv_exp << 52)
}

/// Safe exact power-of-2 row scale: returns `1.0` if scaling any nonzero entry would overflow or hit subnormals.
fn safe_pow2_row_scale(a_row: &[f64], b: f64, bt_row: &[f64], nrm: f64) -> f64 {
    let inv_s = pow2_inv_scale(nrm);
    if inv_s == 1.0 {
        return 1.0;
    }
    let check = |v: f64| -> bool {
        if v == 0.0 {
            return true;
        }
        let sv = v * inv_s;
        sv.is_finite() && sv.abs() >= 1e-290
    };
    if check(b) && a_row.iter().all(|&v| check(v)) && bt_row.iter().all(|&v| check(v)) {
        inv_s
    } else {
        1.0
    }
}

/// Certified outward `(b_min, b_max, bt_l2_sq)` for `b + bt^T theta` over `th_box` (or `[-1, 1]^p` if `None`).
#[inline]
fn row_rhs_bounds(
    b: f64,
    bt_row: &[f64],
    th_box: Option<(&[f64], &[f64])>,
    row_err: f64,
) -> (f64, f64, f64) {
    let p = bt_row.len();
    if let Some((th_lb, th_ub)) = th_box {
        let (mut bt_min, mut bt_max, mut bt_abs, mut bt_l2_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for t in 0..p {
            let v = bt_row[t];
            if v == 0.0 {
                continue;
            }
            bt_l2_sq = fmadd(v, v, bt_l2_sq);
            let p1 = v * th_lb[t];
            let p2 = v * th_ub[t];
            bt_min += p1.min(p2);
            bt_max += p1.max(p2);
            bt_abs += v.abs() * th_lb[t].abs().max(th_ub[t].abs());
        }
        let err = higham_gamma(p + 3) * (b.abs() + bt_abs) + row_err + 1e-300;
        (b + bt_min - err, b + bt_max + err, bt_l2_sq)
    } else {
        let (mut bt_l1, mut bt_l2_sq) = (0.0f64, 0.0f64);
        for &v in bt_row {
            bt_l1 += v.abs();
            bt_l2_sq = fmadd(v, v, bt_l2_sq);
        }
        let err = higham_gamma(p + 2) * (b.abs() + bt_l1) + row_err + 1e-300;
        (b - bt_l1 - err, b + bt_l1 + err, bt_l2_sq)
    }
}

/// Presolve wall-clock budget: `min(500 ms, 2% of remaining user deadline)`.
#[inline]
fn compute_presolve_deadline(deadline: Option<Instant>) -> Instant {
    let now = Instant::now();
    let cap = Duration::from_millis(500);
    match deadline {
        Some(dl) => {
            let rem = dl.saturating_duration_since(now);
            let share = rem.mul_f64(0.02);
            now + share.min(cap)
        }
        None => now + cap,
    }
}

/// Scale-invariant dimensionless Big-M outlier detector:
/// true iff some row's normalized lower bound `b_min / ||a||_2` exceeds `100x` the reference scale
/// (handles shifted-origin / `z = 0`-infeasible problems where tight rows have `b_max <= 0` as well as
/// `> 50%` Big-M mixes).
fn has_bigm_outlier(prob: &NormalizedProblem<'_>, th_box: Option<(&[f64], &[f64])>) -> bool {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    if m < 2 || n == 0 {
        return false;
    }
    let mut pos_mags: Vec<f64> = Vec::with_capacity(m);
    let mut pos_bmax: Vec<f64> = Vec::with_capacity(m);
    let mut max_bmin_hat = f64::NEG_INFINITY;
    for i in 0..m {
        let a_row = &prob.a_ineq[i * n..(i + 1) * n];
        let mut nrm2 = 0.0f64;
        for &v in a_row {
            nrm2 = fmadd(v, v, nrm2);
        }
        let a_nrm = nrm2.sqrt();
        if !a_nrm.is_finite() || a_nrm <= 1e-30 {
            continue;
        }
        let bt_row = &prob.b_th_ineq[i * p..(i + 1) * p];
        let (b_min, b_max, _) = row_rhs_bounds(prob.b_ineq[i], bt_row, th_box, 0.0);
        let b_max_hat = b_max / a_nrm;
        let b_min_hat = b_min / a_nrm;
        let bt_l1: f64 = bt_row.iter().map(|v| v.abs()).sum();
        let mag_hat = (prob.b_ineq[i].abs() + bt_l1) / a_nrm;
        if mag_hat.is_finite() && mag_hat > 1e-12 {
            pos_mags.push(mag_hat);
        }
        if b_max_hat.is_finite() && b_max_hat > 1e-12 {
            pos_bmax.push(b_max_hat);
        }
        if b_min_hat.is_finite() && b_min_hat > max_bmin_hat {
            max_bmin_hat = b_min_hat;
        }
    }
    if pos_mags.is_empty() || !max_bmin_hat.is_finite() {
        return false;
    }
    pos_mags.sort_unstable_by(f64::total_cmp);
    let ref_idx = n.saturating_sub(1).min(pos_mags.len() / 2);
    let mut ref_scale = pos_mags[ref_idx];
    if !pos_bmax.is_empty() {
        pos_bmax.sort_unstable_by(f64::total_cmp);
        ref_scale = ref_scale.min(pos_bmax[pos_bmax.len() / 2]);
    }
    ref_scale.is_finite() && ref_scale > 0.0 && max_bmin_hat > 100.0 * ref_scale
}

fn collect_axis_rows(
    prob: &NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
) -> (Vec<(usize, usize, bool, f64)>, Vec<bool>) {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let (mut axis_rows, mut is_axis) = (Vec::new(), vec![false; m]);
    for r in 0..m {
        let a_row = &prob.a_ineq[r * n..(r + 1) * n];
        let (mut nz_col, mut multi) = (None, false);
        for (j, &v) in a_row.iter().enumerate() {
            if v != 0.0 {
                if nz_col.is_some() {
                    multi = true;
                    break;
                }
                nz_col = Some((j, v));
            }
        }
        if multi {
            continue;
        }
        if let Some((j, coeff)) = nz_col {
            if !coeff.is_finite() || coeff.abs() <= 1e-30 {
                continue;
            }
            let (_, rhs_up, _) = row_rhs_bounds(
                prob.b_ineq[r],
                &prob.b_th_ineq[r * p..(r + 1) * p],
                th_box,
                0.0,
            );
            let raw_val = rhs_up / coeff;
            if !raw_val.is_finite() {
                continue;
            }
            let pad = 8.0 * f64::EPSILON * (1.0 + raw_val.abs());
            let is_ub = coeff > 0.0;
            axis_rows.push((
                r,
                j,
                is_ub,
                if is_ub { raw_val + pad } else { raw_val - pad },
            ));
            is_axis[r] = true;
        }
    }
    (axis_rows, is_axis)
}

/// Compact `d x d` partial-pivoting Doolittle LU (`P A = L U`) for basis-cone batch candidate generation.
fn lu_factor_small(d: usize, a: &mut [f64], piv: &mut [usize]) -> bool {
    for (i, slot) in piv.iter_mut().enumerate().take(d) {
        *slot = i;
    }
    for k in 0..d {
        let (mut p_row, mut max_abs) = (k, a[k * d + k].abs());
        for r in (k + 1)..d {
            let v = a[r * d + k].abs();
            if v > max_abs {
                max_abs = v;
                p_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-15 {
            return false;
        }
        if p_row != k {
            piv.swap(k, p_row);
            for j in 0..d {
                a.swap(k * d + j, p_row * d + j);
            }
        }
        let diag = a[k * d + k];
        for i in (k + 1)..d {
            let mult = a[i * d + k] / diag;
            if !mult.is_finite() {
                return false;
            }
            a[i * d + k] = mult;
            for j in (k + 1)..d {
                let ukj = a[k * d + j];
                a[i * d + j] = fmadd(-mult, ukj, a[i * d + j]);
            }
        }
    }
    true
}

/// Solve `A x = rhs` using a factored `PA = LU` from `lu_factor_small`.
fn lu_solve_small(d: usize, lu: &[f64], piv: &[usize], rhs: &[f64], out: &mut [f64]) -> bool {
    for i in 0..d {
        let mut s = rhs[piv[i]];
        for j in 0..i {
            s = fmadd(-lu[i * d + j], out[j], s);
        }
        out[i] = s;
    }
    for i in (0..d).rev() {
        let mut s = out[i];
        for j in (i + 1)..d {
            s = fmadd(-lu[i * d + j], out[j], s);
        }
        let x = s / lu[i * d + i];
        if !x.is_finite() {
            return false;
        }
        out[i] = x;
    }
    true
}

fn compact_prob_ineq(prob: &mut NormalizedProblem<'_>, kept: &[bool], n_dropped: usize) {
    let (m, n, p, m_new) = (prob.m_ineq, prob.n_red, prob.p_eff, prob.m_ineq - n_dropped);
    let (mut old_to_new, mut cur_new) = (vec![usize::MAX; m], 0usize);
    for (i, &k) in kept.iter().enumerate() {
        if k {
            old_to_new[i] = cur_new;
            cur_new += 1;
        }
    }

    let mut new_orig = Vec::with_capacity(m_new);
    let (mut new_a, mut new_b, mut new_bt) = (
        Vec::with_capacity(m_new * n),
        Vec::with_capacity(m_new),
        Vec::with_capacity(m_new * p),
    );
    let has_ldp = prob.a_u.is_some();
    let mut new_au = Vec::with_capacity(if has_ldp { m_new * n } else { 0 });
    let mut new_wc = Vec::with_capacity(if has_ldp { m_new } else { 0 });
    let mut new_wt = Vec::with_capacity(if has_ldp { m_new * p } else { 0 });
    let (mut min_rhs_norm, mut max_rhs_norm, mut max_au_norm) = (f64::INFINITY, 0.0f64, 0.0f64);

    for i in 0..m {
        if !kept[i] {
            continue;
        }
        new_orig.push(prob.ineq_orig_indices[i]);
        new_a.extend_from_slice(&prob.a_ineq[i * n..(i + 1) * n]);
        new_b.push(prob.b_ineq[i]);
        new_bt.extend_from_slice(&prob.b_th_ineq[i * p..(i + 1) * p]);
        if has_ldp {
            let au_row = &prob.a_u.as_ref().unwrap()[i * n..(i + 1) * n];
            let wci = prob.w_const.as_ref().unwrap()[i];
            let wt_row = &prob.w_th.as_ref().unwrap()[i * p..(i + 1) * p];
            new_au.extend_from_slice(au_row);
            new_wc.push(wci);
            new_wt.extend_from_slice(wt_row);

            let au_nrm = au_row.iter().map(|v| v * v).sum::<f64>().sqrt();
            max_au_norm = max_au_norm.max(au_nrm);
            if au_nrm > 1e-14 {
                let rhs_mag = (wci.abs() + wt_row.iter().map(|v| v.abs()).sum::<f64>()) / au_nrm;
                if rhs_mag > 1e-12 {
                    min_rhs_norm = min_rhs_norm.min(rhs_mag);
                    max_rhs_norm = max_rhs_norm.max(rhs_mag);
                }
            }
        }
    }

    let new_mutex: Vec<Option<usize>> = (0..m)
        .filter(|&i| kept[i])
        .map(|i| {
            prob.mutex_partner[i]
                .and_then(|po| (old_to_new[po] != usize::MAX).then_some(old_to_new[po]))
        })
        .collect();
    if prob.collinear_cliques.len() == m {
        prob.collinear_cliques = (0..m)
            .filter(|&i| kept[i])
            .map(|i| {
                prob.collinear_cliques[i]
                    .iter()
                    .filter_map(|&(jo, sgn)| {
                        (old_to_new[jo] != usize::MAX).then_some((old_to_new[jo], sgn))
                    })
                    .collect()
            })
            .collect();
    }
    prob.m_ineq = m_new;
    prob.ineq_orig_indices = new_orig;
    prob.a_ineq = new_a;
    prob.b_ineq = new_b;
    prob.b_th_ineq = new_bt;
    if has_ldp {
        prob.a_u = Some(new_au);
        prob.w_const = Some(new_wc);
        prob.w_th = Some(new_wt);
        prob.d_scale = max_au_norm.max(1.0);
        prob.max_rhs_ratio = if min_rhs_norm.is_finite() && min_rhs_norm > 0.0 {
            max_rhs_norm / min_rhs_norm
        } else {
            1.0
        };
    }
    prob.mutex_partner = new_mutex;
}

/// `O(m log m)` deduplication of identical (or positive-scalar-identical) inequality halfspaces,
/// keeping the lowest original index `i < j` to prevent duplicate overlapping active-set regions.
///
/// - Compares in raw input coordinates (`prob.raw.{a, b, b_th}`) whenever available to eliminate
///   equality-elimination (`rank_eq > 0`) and `theta_center`-shift rounding pollution.
/// - Exact power-of-2 scales (`alpha == 2^k`, including `1.0`) require bit-exact `v_hi == alpha * v_lo`.
/// - Non-power-of-2 positive scales preserve exact zeros (`u == 0 <=> v == 0`):
///   - `StrictConvexQp`: `<= 2 ULP` entrywise relative match on raw input rows;
///   - `PositiveSemidefiniteQp` / `LinearProgram`: strict same-sign check, `>= 16 ULP` separation
///     from any power of two (preserving adversarial `1 + O(eps)` tilts), and exact 106-bit ratio
///     span `<= 2.5 ULP` across all nonzero entries of `(a, b, b_th)`.
/// - Decoupled from `prob.collinear_cliques` so `collinear_cliques` remains strictly exact dyadic
///   rational for Farkas/exchange pruning in `graph_expand`.
pub fn presolve_dedup_identical_ineq(prob: &mut NormalizedProblem<'_>) -> usize {
    presolve_dedup_identical_ineq_with_aliases(prob).0
}

/// Deduplicate positively scaled equivalent inequalities and return `(n_dropped, aliases)` where
/// each `(orig_dropped, orig_rep)` maps a dropped original inequality index to the original index
/// of its surviving equivalent representative (transitively resolved across chained drops).
pub(crate) fn presolve_dedup_identical_ineq_with_aliases(
    prob: &mut NormalizedProblem<'_>,
) -> (usize, Vec<(usize, usize)>) {
    let (m, n, p) = (prob.m_ineq, prob.n_red, prob.p_eff);
    if m < 2 || n == 0 {
        return (0, Vec::new());
    }

    let proj_w: Vec<f64> = (0..n)
        .map(|k| 1.0 + 0.618_033_988_749_894_9 * ((k + 1) as f64).sin())
        .collect();

    let mut valid_rows: Vec<usize> = Vec::with_capacity(m);
    let mut proj = vec![0.0f64; m];
    let mut best_k_arr = vec![0usize; m];

    for i in 0..m {
        let row = &prob.a_ineq[i * n..(i + 1) * n];
        let mut nrm2 = 0.0f64;
        let mut best_k = 0usize;
        let mut best_abs = 0.0f64;
        for (k, &v) in row.iter().enumerate() {
            nrm2 = fmadd(v, v, nrm2);
            let av = v.abs();
            if av > best_abs {
                best_abs = av;
                best_k = k;
            }
        }
        let nrm = nrm2.sqrt();
        if !nrm.is_finite() || nrm <= 1e-30 || best_abs == 0.0 || !best_abs.is_finite() {
            continue;
        }
        let inv = 1.0 / nrm;
        if !inv.is_finite() {
            continue;
        }
        let mut pr = 0.0f64;
        for k in 0..n {
            pr = fmadd(proj_w[k], row[k] * inv, pr);
        }
        if !pr.is_finite() {
            continue;
        }
        proj[i] = pr;
        best_k_arr[i] = best_k;
        valid_rows.push(i);
    }

    if valid_rows.len() < 2 {
        return (0, Vec::new());
    }
    valid_rows.sort_unstable_by(|&a, &b| proj[a].total_cmp(&proj[b]).then_with(|| a.cmp(&b)));

    let strict_convex = prob.class == ProblemClass::StrictConvexQp;
    let (n_raw, m_raw, p_raw) = (prob.raw.n, prob.raw.m, prob.raw.p);
    let use_raw = prob.ineq_orig_indices.len() == m
        && n_raw > 0
        && prob.raw.a.len() == m_raw * n_raw
        && prob.raw.b.len() == m_raw
        && prob.raw.b_th.len() == m_raw * p_raw
        && prob.ineq_orig_indices.iter().all(|&oi| oi < m_raw);

    let proj_tol = 128.0 * f64::EPSILON * (n as f64).sqrt().max(1.0) + 1.0e-12;
    let is_exact_pow2 = |alpha: f64| -> bool {
        alpha.is_finite()
            && alpha >= f64::MIN_POSITIVE
            && (alpha.to_bits() & ((1u64 << 52) - 1)) == 0
    };
    let is_near_pow2 = |alpha: f64| -> bool {
        let e = f64_unbiased_exp2(alpha);
        let lo_p2 = exact_pow2_shift(1.0, e);
        let hi_p2 = exact_pow2_shift(1.0, e + 1);
        let nearest = if (alpha - lo_p2).abs() <= (hi_p2 - alpha).abs() {
            lo_p2
        } else {
            hi_p2
        };
        (alpha - nearest).abs() <= 16.0 * f64::EPSILON * nearest
    };
    let eq_scaled = |v_lo: f64, v_hi: f64, alpha: f64, exact_only: bool| -> bool {
        if exact_only {
            v_hi == alpha * v_lo
        } else if v_lo == 0.0 || v_hi == 0.0 {
            v_lo == 0.0 && v_hi == 0.0
        } else {
            (v_hi - alpha * v_lo).abs() <= 2.0 * f64::EPSILON * v_hi.abs()
        }
    };

    let s_p_lo = if use_raw {
        let mut max_lo = 0.0f64;
        for oi in 0..m_raw {
            let bt = &prob.raw.b_th[oi * p_raw..(oi + 1) * p_raw];
            let (bt_hi, bt_lo) = eft_dot(bt, &prob.theta_center);
            let (s_hi, s_lo) = two_sum(prob.raw.b[oi], bt_hi);
            let rhs_c = (s_hi + (s_lo + bt_lo)).abs();
            let mut th_rad = 0.0f64;
            for j in 0..p_raw {
                th_rad += (bt[j] * prob.theta_scale[j]).abs();
            }
            if rhs_c.is_finite() && th_rad.is_finite() {
                max_lo = max_lo.max((rhs_c - th_rad).max(0.0));
            }
        }
        1.0 + max_lo
    } else {
        1.0
    };

    let rows_match_raw = |lo: usize, hi: usize| -> Option<usize> {
        let oi_lo = prob.ineq_orig_indices[lo];
        let oi_hi = prob.ineq_orig_indices[hi];
        let a_lo = &prob.raw.a[oi_lo * n_raw..(oi_lo + 1) * n_raw];
        let a_hi = &prob.raw.a[oi_hi * n_raw..(oi_hi + 1) * n_raw];
        let mut bk = 0usize;
        let mut best_abs = 0.0f64;
        for (k, &v) in a_lo.iter().enumerate() {
            let av = v.abs();
            if av > best_abs {
                best_abs = av;
                bk = k;
            }
        }
        if best_abs == 0.0 || !best_abs.is_finite() {
            return None;
        }
        let denom = a_lo[bk];
        let numer = a_hi[bk];
        if denom == 0.0 || numer == 0.0 {
            return None;
        }
        let alpha = numer / denom;
        if !alpha.is_finite() || alpha < f64::MIN_POSITIVE {
            return None;
        }
        let pow2 = is_exact_pow2(alpha);
        let bt_lo = &prob.raw.b_th[oi_lo * p_raw..(oi_lo + 1) * p_raw];
        let bt_hi = &prob.raw.b_th[oi_hi * p_raw..(oi_hi + 1) * p_raw];
        let shifted_rhs_dedup_drop = || -> Option<usize> {
            let exact_b_shift = |oi: usize| -> (f64, f64) {
                let bt = &prob.raw.b_th[oi * p_raw..(oi + 1) * p_raw];
                let (bt_hi, bt_lo) = eft_dot(bt, &prob.theta_center);
                let (s1, e1) = two_sum(prob.raw.b[oi], bt_hi);
                let mut hi_w = s1;
                let mut lo_w = e1 + bt_lo;
                if prob.rank_eq > 0 && prob.z0_const.len() == n_raw {
                    let a_r = &prob.raw.a[oi * n_raw..(oi + 1) * n_raw];
                    let (az_hi, az_lo) = eft_dot(a_r, &prob.z0_const);
                    let (s2, e2) = two_sum(hi_w, -az_hi);
                    hi_w = s2;
                    lo_w += e2 - az_lo;
                }
                two_sum(hi_w, lo_w)
            };
            let (bl_hi, bl_lo) = exact_b_shift(oi_lo);
            let (bh_hi, bh_lo) = exact_b_shift(oi_hi);
            let (p_hi, p_lo) = two_prod(alpha, bl_hi);
            let (d_hi, d_lo) = two_sum(bh_hi, -p_hi);
            let diff_b = d_hi + (d_lo + bh_lo - p_lo - alpha * bl_lo);

            let bti_lo = &prob.b_th_ineq[lo * p..(lo + 1) * p];
            let bti_hi = &prob.b_th_ineq[hi * p..(hi + 1) * p];
            let mut delta_bth = 0.0f64;
            for t in 0..p {
                let (tp_hi, tp_lo) = two_prod(alpha, bti_lo[t]);
                delta_bth += ((bti_hi[t] - tp_hi) - tp_lo).abs();
            }

            // Always drop the looser halfspace so any IEEE-754 shifted rounding can never
            // create a positive primal violation on the eliminated constraint.
            let (drop_idx, drop_scale, b_drop_ref) = if diff_b >= 0.0 {
                (hi, 1.0, bh_hi.abs().max(p_hi.abs()))
            } else {
                (lo, 1.0 / alpha, bl_hi.abs().max((bh_hi / alpha).abs()))
            };
            let a_drop_l2 = crate::kkt_precomp::overflow_safe_l2(
                &prob.a_ineq[drop_idx * n..(drop_idx + 1) * n],
            );
            let gap_drop = (diff_b.abs() + delta_bth) * drop_scale;
            let viol_drop = delta_bth * drop_scale;
            let local_ref = (1.0 + b_drop_ref).max(a_drop_l2);
            if !diff_b.is_finite()
                || !delta_bth.is_finite()
                || !drop_scale.is_finite()
                || !a_drop_l2.is_finite()
                || !gap_drop.is_finite()
                || !viol_drop.is_finite()
                || viol_drop > 1e-10 * s_p_lo
                || gap_drop > 5e-10 * s_p_lo
                || gap_drop > 1e-8 * local_ref
            {
                return None;
            }
            Some(drop_idx)
        };
        if pow2 || strict_convex {
            let exact_only = pow2;
            if !eq_scaled(prob.raw.b[oi_lo], prob.raw.b[oi_hi], alpha, exact_only) {
                return None;
            }
            if !(0..n_raw).all(|k| eq_scaled(a_lo[k], a_hi[k], alpha, exact_only)) {
                return None;
            }
            if !(0..p_raw).all(|t| eq_scaled(bt_lo[t], bt_hi[t], alpha, exact_only)) {
                return None;
            }
            return if pow2 {
                Some(hi)
            } else {
                shifted_rhs_dedup_drop()
            };
        }

        // PSD / mpLP non-power-of-2 positive scaling: reject near-pow2 tilts, verify exact
        // 106-bit ratio consistency across all nonzero entries of `(a, b, b_th)`, and verify
        // shifted reduced RHS consistency so eccentric-box / equality-substitution cancellation
        // never drops a tighter constraint.
        if is_near_pow2(alpha) {
            return None;
        }
        let mut min_rel = f64::INFINITY;
        let mut max_rel = f64::NEG_INFINITY;
        let mut check_pair = |v_lo: f64, v_hi: f64| -> bool {
            if v_lo == 0.0 || v_hi == 0.0 {
                return v_lo == 0.0 && v_hi == 0.0;
            }
            if (v_lo > 0.0) != (v_hi > 0.0) {
                return false;
            }
            let (p_hi, p_lo) = two_prod(alpha, v_lo);
            let rel = ((v_hi - p_hi) - p_lo) / v_hi;
            if !rel.is_finite() || rel.abs() > 2.5 * f64::EPSILON {
                return false;
            }
            if rel < min_rel {
                min_rel = rel;
            }
            if rel > max_rel {
                max_rel = rel;
            }
            true
        };
        if !check_pair(prob.raw.b[oi_lo], prob.raw.b[oi_hi]) {
            return None;
        }
        for k in 0..n_raw {
            if !check_pair(a_lo[k], a_hi[k]) {
                return None;
            }
        }
        for t in 0..p_raw {
            if !check_pair(bt_lo[t], bt_hi[t]) {
                return None;
            }
        }
        if min_rel.is_finite() && max_rel.is_finite() && (max_rel - min_rel) <= 2.5 * f64::EPSILON {
            shifted_rhs_dedup_drop()
        } else {
            None
        }
    };

    let rows_match_reduced_exact_pow2 = |lo: usize, hi: usize| -> bool {
        let row_lo = &prob.a_ineq[lo * n..(lo + 1) * n];
        let row_hi = &prob.a_ineq[hi * n..(hi + 1) * n];
        let bk = best_k_arr[lo];
        let denom = row_lo[bk];
        let numer = row_hi[bk];
        if denom == 0.0 || numer == 0.0 {
            return false;
        }
        let alpha = numer / denom;
        if !is_exact_pow2(alpha) {
            return false;
        }
        if prob.b_ineq[hi] != alpha * prob.b_ineq[lo] {
            return false;
        }
        if !(0..n).all(|k| row_hi[k] == alpha * row_lo[k]) {
            return false;
        }
        let bt_lo = &prob.b_th_ineq[lo * p..(lo + 1) * p];
        let bt_hi = &prob.b_th_ineq[hi * p..(hi + 1) * p];
        (0..p).all(|t| bt_hi[t] == alpha * bt_lo[t])
    };

    let mut kept = vec![true; m];
    let mut replaced_by = vec![usize::MAX; m];
    let mut n_dropped = 0usize;
    let nv = valid_rows.len();
    for pos_a in 0..nv {
        let ra = valid_rows[pos_a];
        if !kept[ra] {
            continue;
        }
        let pa = proj[ra];
        for pos_b in (pos_a + 1)..nv {
            let rb = valid_rows[pos_b];
            if proj[rb] - pa > proj_tol {
                break;
            }
            if !kept[rb] || !kept[ra] {
                continue;
            }
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            let drop_idx = if use_raw {
                rows_match_raw(lo, hi)
                    .or_else(|| rows_match_reduced_exact_pow2(lo, hi).then_some(hi))
            } else {
                rows_match_reduced_exact_pow2(lo, hi).then_some(hi)
            };
            if let Some(di) = drop_idx {
                let rep = if di == lo { hi } else { lo };
                kept[di] = false;
                replaced_by[di] = rep;
                n_dropped += 1;
                if di == ra {
                    break;
                }
            }
        }
    }

    let mut aliases = Vec::new();
    if n_dropped > 0 {
        if prob.ineq_orig_indices.len() == m {
            aliases.reserve(n_dropped);
            for i in 0..m {
                if !kept[i] {
                    let mut r = replaced_by[i];
                    while r < m && !kept[r] {
                        r = replaced_by[r];
                    }
                    if r < m && kept[r] {
                        aliases.push((prob.ineq_orig_indices[i], prob.ineq_orig_indices[r]));
                    }
                }
            }
        }
        compact_prob_ineq(prob, &kept, n_dropped);
    }
    (n_dropped, aliases)
}

/// Layer-0 unboxed exact-collinear strict dominance (`a_j == +alpha * a_i` exact dyadically).
///
/// Safe even when `z` is completely unbounded; near-parallel rows are NEVER touched here.
fn presolve_exact_collinear_dominance_unboxed(
    prob: &mut NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
) -> usize {
    let (m, n, p) = (prob.m_ineq, prob.n_red, prob.p_eff);
    if m < 2 || n == 0 || prob.collinear_cliques.len() != m {
        return 0;
    }
    if prob.collinear_cliques.iter().all(|c| c.is_empty()) {
        return 0;
    }

    let g_p = higham_gamma(p + 4);
    let mut kept = vec![true; m];
    let mut n_dropped = 0usize;
    for i in 0..m {
        if !kept[i] || prob.collinear_cliques[i].is_empty() {
            continue;
        }
        let row_i = &prob.a_ineq[i * n..(i + 1) * n];
        let mut best_k = 0usize;
        let mut best_abs = 0.0f64;
        for (k, &v) in row_i.iter().enumerate() {
            let av = v.abs();
            if av > best_abs {
                best_abs = av;
                best_k = k;
            }
        }
        if best_abs == 0.0 || !best_abs.is_finite() {
            continue;
        }
        let bi = prob.b_ineq[i];
        let bti = &prob.b_th_ineq[i * p..(i + 1) * p];

        for &(j, sgn) in &prob.collinear_cliques[i] {
            if j == i || sgn != 1 || !kept[j] {
                continue;
            }
            let row_j = &prob.a_ineq[j * n..(j + 1) * n];
            if prob.rank_eq > 0
                && !exact_collinear_normals(row_i, row_j).is_some_and(|(s, ..)| s == 1)
            {
                continue;
            }
            let alpha = row_j[best_k] / row_i[best_k];
            if !alpha.is_finite() || alpha < f64::MIN_POSITIVE {
                continue;
            }
            let a_ok = (0..n).all(|k| {
                let ajk = row_j[k];
                (ajk - alpha * row_i[k]).abs() <= 2e-15 * ajk.abs()
            });
            if !a_ok {
                continue;
            }
            let bj = prob.b_ineq[j];
            let btj = &prob.b_th_ineq[j * p..(j + 1) * p];
            let diff_b = bj - alpha * bi;
            let mut row_nrm2_j = 0.0f64;
            for &v in row_j {
                row_nrm2_j = fmadd(v, v, row_nrm2_j);
            }
            let (min_th_diff, bt_abs_sum) = if let Some((tl, tu)) = th_box {
                let (mut s_min, mut s_abs) = (0.0f64, 0.0f64);
                for t in 0..p {
                    let btjt = btj[t];
                    let a_btit = alpha * bti[t];
                    row_nrm2_j = fmadd(btjt, btjt, row_nrm2_j);
                    let dt = btjt - a_btit;
                    s_min += (dt * tl[t]).min(dt * tu[t]);
                    s_abs += (btjt.abs() + a_btit.abs()) * tl[t].abs().max(tu[t].abs());
                }
                (s_min, s_abs)
            } else {
                let (mut diff_bt_l1, mut s_abs) = (0.0f64, 0.0f64);
                for t in 0..p {
                    let btjt = btj[t];
                    let a_btit = alpha * bti[t];
                    row_nrm2_j = fmadd(btjt, btjt, row_nrm2_j);
                    diff_bt_l1 += (btjt - a_btit).abs();
                    s_abs += btjt.abs() + a_btit.abs();
                }
                (-diff_bt_l1, s_abs)
            };
            let row_nrm_j = row_nrm2_j.sqrt().max(1e-12);
            let err_gap = g_p * (bj.abs() + (alpha * bi).abs() + bt_abs_sum)
                + 8.0 * f64::EPSILON * (1.0 + bj.abs() + (alpha * bi).abs() + min_th_diff.abs());
            let margin = diff_b + min_th_diff;
            if margin.is_finite()
                && err_gap.is_finite()
                && row_nrm_j.is_finite()
                && margin > err_gap + 1e-6 * row_nrm_j
            {
                kept[j] = false;
                n_dropped += 1;
            }
        }
    }

    if n_dropped > 0 {
        compact_prob_ineq(prob, &kept, n_dropped);
    }
    n_dropped
}

/// Certified post-box near-collinear strict dominance (`||a_hat_i - a_hat_j||_inf <= 1e-12`).
///
/// MUST ONLY be called with a certified finite box `[lb, ub]` (`lb[k] <= ub[k]` finite for all `k`).
/// Never drops any row marked in `pinned`.
fn screen_near_collinear_with_box(
    prob: &NormalizedProblem<'_>,
    lb: &[f64],
    ub: &[f64],
    th_box: Option<(&[f64], &[f64])>,
    pinned: &[bool],
    kept: &mut [bool],
) -> usize {
    let (m, n, p) = (prob.m_ineq, prob.n_red, prob.p_eff);
    if m < 2
        || n == 0
        || lb.len() != n
        || ub.len() != n
        || !(0..n).all(|k| lb[k].is_finite() && ub[k].is_finite() && lb[k] <= ub[k])
    {
        return 0;
    }

    let z_abs_max: Vec<f64> = (0..n).map(|k| lb[k].abs().max(ub[k].abs())).collect();
    let proj_w: Vec<f64> = (0..n)
        .map(|k| 1.0 + 0.618_033_988_749_894_9 * ((k + 1) as f64).sin())
        .collect();

    let mut valid_rows: Vec<usize> = Vec::with_capacity(m);
    let mut a_hat = vec![0.0f64; m * n];
    let mut b_hat = vec![0.0f64; m];
    let mut bt_hat = vec![0.0f64; m * p];
    let mut bt_hat_l1 = vec![0.0f64; m];
    let mut bt_hat_l2 = vec![0.0f64; m];
    let mut a_z_abs = vec![0.0f64; m];
    let mut proj = vec![0.0f64; m];

    for i in 0..m {
        if !kept[i] {
            continue;
        }
        let a_row = &prob.a_ineq[i * n..(i + 1) * n];
        let mut nrm2 = 0.0f64;
        for &v in a_row {
            nrm2 = fmadd(v, v, nrm2);
        }
        let nrm = nrm2.sqrt();
        if !nrm.is_finite() || nrm <= 1e-30 {
            continue;
        }
        let inv = 1.0 / nrm;
        let bh = prob.b_ineq[i] * inv;
        if !inv.is_finite() || !bh.is_finite() {
            continue;
        }
        let (mut pr, mut aza, mut ok) = (0.0f64, 0.0f64, true);
        for k in 0..n {
            let ah = a_row[k] * inv;
            if !ah.is_finite() {
                ok = false;
                break;
            }
            a_hat[i * n + k] = ah;
            pr = fmadd(proj_w[k], ah, pr);
            aza = fmadd(ah.abs(), z_abs_max[k], aza);
        }
        if !ok || !pr.is_finite() || !aza.is_finite() {
            continue;
        }
        let (mut btl1, mut btl2_sq) = (0.0f64, 0.0f64);
        for t in 0..p {
            let bth = prob.b_th_ineq[i * p + t] * inv;
            if !bth.is_finite() {
                ok = false;
                break;
            }
            bt_hat[i * p + t] = bth;
            btl1 += bth.abs();
            btl2_sq = fmadd(bth, bth, btl2_sq);
        }
        if !ok || !btl1.is_finite() || !btl2_sq.is_finite() {
            continue;
        }
        b_hat[i] = bh;
        bt_hat_l1[i] = btl1;
        bt_hat_l2[i] = btl2_sq.sqrt();
        a_z_abs[i] = aza;
        proj[i] = pr;
        valid_rows.push(i);
    }

    if valid_rows.len() < 2 {
        return 0;
    }
    valid_rows.sort_unstable_by(|&a, &b| proj[a].total_cmp(&proj[b]));

    let g_n = higham_gamma(n + 6);
    let g_p = higham_gamma(p + 6);
    let proj_tol = 4.0e-12 * (n as f64) + 1.0e-11;

    let strictly_dominates = |dom: usize, vic: usize| -> bool {
        let mut a_inf_diff = 0.0f64;
        let mut diff_z = 0.0f64;
        let row_d = &a_hat[dom * n..(dom + 1) * n];
        let row_v = &a_hat[vic * n..(vic + 1) * n];
        for k in 0..n {
            let dk = (row_v[k] - row_d[k]).abs();
            if dk > a_inf_diff {
                a_inf_diff = dk;
            }
            diff_z = fmadd(dk, z_abs_max[k], diff_z);
        }
        if !a_inf_diff.is_finite() || a_inf_diff > 1e-12 || !diff_z.is_finite() {
            return false;
        }
        let bt_d = &bt_hat[dom * p..(dom + 1) * p];
        let bt_v = &bt_hat[vic * p..(vic + 1) * p];
        let min_th_diff = if let Some((tl, tu)) = th_box {
            let mut s = 0.0f64;
            for t in 0..p {
                let d = bt_v[t] - bt_d[t];
                s += (d * tl[t]).min(d * tu[t]);
            }
            s
        } else {
            let mut l1 = 0.0f64;
            for t in 0..p {
                l1 += (bt_v[t] - bt_d[t]).abs();
            }
            -l1
        };
        let err_guard = g_n * (a_z_abs[dom] + a_z_abs[vic])
            + g_p * (b_hat[dom].abs() + b_hat[vic].abs() + bt_hat_l1[dom] + bt_hat_l1[vic])
            + 8.0 * f64::EPSILON * (1.0 + b_hat[dom].abs() + b_hat[vic].abs() + diff_z);
        let margin = (b_hat[vic] - b_hat[dom]) + min_th_diff - diff_z;
        let scale = 1.0 + bt_hat_l2[vic];
        margin.is_finite() && err_guard.is_finite() && margin > err_guard + 1e-6 * scale
    };

    let mut n_dropped = 0usize;
    let mut cluster: Vec<usize> = Vec::with_capacity(64);
    for &cur in &valid_rows {
        if !kept[cur] {
            continue;
        }
        let p_cur = proj[cur];
        cluster.retain(|&prev| kept[prev] && (p_cur - proj[prev]) <= proj_tol);
        let mut cur_killed = false;
        for &prev in &cluster {
            if !kept[prev] {
                continue;
            }
            if !pinned[cur] && strictly_dominates(prev, cur) {
                kept[cur] = false;
                n_dropped += 1;
                cur_killed = true;
                break;
            }
            if !pinned[prev] && strictly_dominates(cur, prev) {
                kept[prev] = false;
                n_dropped += 1;
            }
        }
        if !cur_killed && cluster.len() < 64 {
            cluster.push(cur);
        }
    }
    n_dropped
}

/// Core 4-round outward-rounded FBBT with provenance pinning (100% sound even when `P(theta) = empty`).
///
/// Prefix rows `0..n_prefix_fixed` are un-droppable constraints (e.g. original equality halfspaces);
/// rows `n_prefix_fixed..n_prefix_fixed + m_ineq` map to inequality indices `0..m_ineq`.
/// Returns `(kept, n_dropped, Option<(lb, ub, pinned_ineq)>)` where `Some` indicates at least one coord has a finite bound (`any_finite`).
fn fbbt_propagate_and_screen(
    n: usize,
    m_ineq: usize,
    n_prefix_fixed: usize,
    a_flat: &[f64],
    b_min: &[f64],
    b_max: &[f64],
    row_nrm: &[f64],
) -> (Vec<bool>, usize, Option<(Vec<f64>, Vec<f64>, Vec<bool>)>) {
    let m_tot = n_prefix_fixed + m_ineq;
    let mut kept = vec![true; m_ineq];
    if n == 0 || m_tot == 0 {
        return (kept, 0, None);
    }

    // Build compact CSR of sparse rows (`1 <= nnz <= 16`).
    let mut sparse_rows: Vec<usize> = Vec::new();
    let mut row_start: Vec<usize> = Vec::new();
    let mut nz_cols: Vec<usize> = Vec::new();
    let mut nz_vals: Vec<f64> = Vec::new();
    let mut axis_entries: Vec<(usize, usize, f64)> = Vec::new();

    for r in 0..m_tot {
        let row = &a_flat[r * n..(r + 1) * n];
        let mut cnt = 0usize;
        let mut first_col = 0usize;
        let mut first_val = 0.0f64;
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                if cnt == 0 {
                    first_col = j;
                    first_val = v;
                }
                cnt += 1;
                if cnt > 16 {
                    break;
                }
            }
        }
        if cnt == 1 {
            axis_entries.push((r, first_col, first_val));
        } else if (2..=16).contains(&cnt) {
            sparse_rows.push(r);
            row_start.push(nz_cols.len());
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    nz_cols.push(j);
                    nz_vals.push(v);
                }
            }
        }
    }
    row_start.push(nz_cols.len());

    if axis_entries.is_empty() {
        return (kept, 0, None);
    }

    let mut lb = vec![f64::NEG_INFINITY; n];
    let mut ub = vec![f64::INFINITY; n];
    let mut prov_lb = vec![usize::MAX; n];
    let mut prov_ub = vec![usize::MAX; n];
    let mut pinned_ineq = vec![false; m_ineq];

    // Round 0: tightest axis bounds (`nnz == 1`).
    for &(r, j, coeff) in &axis_entries {
        let bm = b_max[r];
        if !coeff.is_finite() || coeff.abs() <= 1e-30 || !bm.is_finite() {
            continue;
        }
        let raw_val = bm / coeff;
        if !raw_val.is_finite() {
            continue;
        }
        let pad = 8.0 * f64::EPSILON * (1.0 + raw_val.abs());
        if coeff > 0.0 {
            let cand = raw_val + pad;
            if cand.is_finite() && cand < ub[j] {
                ub[j] = cand;
                prov_ub[j] = r;
            }
        } else {
            let cand = raw_val - pad;
            if cand.is_finite() && cand > lb[j] {
                lb[j] = cand;
                prov_lb[j] = r;
            }
        }
    }
    if (0..n).any(|j| lb[j] > ub[j]) {
        return (kept, 0, None);
    }

    // Rounds 1..=4: sparse-row FBBT (`2 <= nnz <= 16`) with conservative outward rounding & provenance pinning.
    let g_n = higham_gamma(n + 2);
    for _round in 0..4 {
        let mut improved = false;
        for (si, &r) in sparse_rows.iter().enumerate() {
            let bm = b_max[r];
            if !bm.is_finite() {
                continue;
            }
            let (s0, s1) = (row_start[si], row_start[si + 1]);
            let mut n_inf = 0usize;
            let mut inf_idx = 0usize;
            for pos in s0..s1 {
                let (k, ak) = (nz_cols[pos], nz_vals[pos]);
                let tmin = if ak > 0.0 { ak * lb[k] } else { ak * ub[k] };
                if !tmin.is_finite() {
                    n_inf += 1;
                    inf_idx = pos;
                    if n_inf >= 2 {
                        break;
                    }
                }
            }
            if n_inf >= 2 {
                continue;
            }
            let target_range = if n_inf == 1 {
                inf_idx..(inf_idx + 1)
            } else {
                s0..s1
            };
            for tpos in target_range {
                let (j, aj) = (nz_cols[tpos], nz_vals[tpos]);
                if !aj.is_finite() || aj.abs() <= 1e-30 {
                    continue;
                }
                let (mut r_min_raw, mut r_abs, mut all_ok) = (0.0f64, 0.0f64, true);
                for pos in s0..s1 {
                    if pos == tpos {
                        continue;
                    }
                    let (k, ak) = (nz_cols[pos], nz_vals[pos]);
                    let tk = if ak > 0.0 { ak * lb[k] } else { ak * ub[k] };
                    if !tk.is_finite() {
                        all_ok = false;
                        break;
                    }
                    r_min_raw += tk;
                    r_abs += tk.abs();
                }
                if !all_ok || !r_min_raw.is_finite() || !r_abs.is_finite() {
                    continue;
                }
                let r_min = r_min_raw - g_n * r_abs;
                if !r_min.is_finite() {
                    continue;
                }
                let num_up = (bm - r_min) + 2.0 * f64::EPSILON * (bm.abs() + r_min.abs());
                let raw_val = num_up / aj;
                if !raw_val.is_finite() {
                    continue;
                }
                let pad = 8.0 * f64::EPSILON * (1.0 + raw_val.abs());
                if aj > 0.0 {
                    let cand = raw_val + pad;
                    if !cand.is_finite() {
                        continue;
                    }
                    if cand < lb[j] {
                        return (kept, 0, None);
                    }
                    let tol = 1e-12 * (1.0 + cand.abs());
                    if cand + tol < ub[j] {
                        if r >= n_prefix_fixed {
                            pinned_ineq[r - n_prefix_fixed] = true;
                        }
                        for pos in s0..s1 {
                            if pos == tpos {
                                continue;
                            }
                            let (k, ak) = (nz_cols[pos], nz_vals[pos]);
                            let src = if ak > 0.0 { prov_lb[k] } else { prov_ub[k] };
                            if src != usize::MAX && src >= n_prefix_fixed {
                                pinned_ineq[src - n_prefix_fixed] = true;
                            }
                        }
                        ub[j] = cand;
                        prov_ub[j] = r;
                        improved = true;
                    }
                } else {
                    let cand = raw_val - pad;
                    if !cand.is_finite() {
                        continue;
                    }
                    if cand > ub[j] {
                        return (kept, 0, None);
                    }
                    let tol = 1e-12 * (1.0 + cand.abs());
                    if cand - tol > lb[j] {
                        if r >= n_prefix_fixed {
                            pinned_ineq[r - n_prefix_fixed] = true;
                        }
                        for pos in s0..s1 {
                            if pos == tpos {
                                continue;
                            }
                            let (k, ak) = (nz_cols[pos], nz_vals[pos]);
                            let src = if ak > 0.0 { prov_lb[k] } else { prov_ub[k] };
                            if src != usize::MAX && src >= n_prefix_fixed {
                                pinned_ineq[src - n_prefix_fixed] = true;
                            }
                        }
                        lb[j] = cand;
                        prov_lb[j] = r;
                        improved = true;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }

    if (0..n).any(|j| lb[j] > ub[j]) {
        return (kept, 0, None);
    }
    for j in 0..n {
        if prov_ub[j] != usize::MAX && prov_ub[j] >= n_prefix_fixed {
            pinned_ineq[prov_ub[j] - n_prefix_fixed] = true;
        }
        if prov_lb[j] != usize::MAX && prov_lb[j] >= n_prefix_fixed {
            pinned_ineq[prov_lb[j] - n_prefix_fixed] = true;
        }
    }

    // Screen all non-pinned inequalities against the certified box `[lb, ub]`.
    let mut n_dropped = 0usize;
    for i in 0..m_ineq {
        if pinned_ineq[i] {
            continue;
        }
        let r = n_prefix_fixed + i;
        let bmin_r = b_min[r];
        if !bmin_r.is_finite() {
            continue;
        }
        let a_row = &a_flat[r * n..(r + 1) * n];
        let (mut sup_az, mut az_abs, mut bounded) = (0.0f64, 0.0f64, true);
        for (j, &aij) in a_row.iter().enumerate() {
            if aij == 0.0 {
                continue;
            }
            let term = if aij > 0.0 { aij * ub[j] } else { aij * lb[j] };
            if !term.is_finite() {
                bounded = false;
                break;
            }
            sup_az += term;
            az_abs += term.abs();
        }
        if !bounded || !sup_az.is_finite() || !az_abs.is_finite() {
            continue;
        }
        let err_guard = g_n * az_abs + 8.0 * f64::EPSILON * (sup_az.abs() + bmin_r.abs() + 1.0);
        if err_guard.is_finite() && bmin_r > sup_az + err_guard + 1e-6 * row_nrm[r] {
            kept[i] = false;
            n_dropped += 1;
        }
    }

    let any_finite = (0..n).any(|j| lb[j].is_finite() || ub[j].is_finite());
    (kept, n_dropped, any_finite.then_some((lb, ub, pinned_ineq)))
}

/// Remap a `pinned` mask after `compact_prob_ineq(prob, kept, n_dropped)`.
fn remap_pinned_after_compact(kept: &[bool], pinned: &[bool]) -> Vec<bool> {
    let mut out = Vec::with_capacity(kept.iter().filter(|&&k| k).count());
    for (&k, &p) in kept.iter().zip(pinned.iter()) {
        if k {
            out.push(p);
        }
    }
    out
}

/// Layer-0 exact-collinear dominance + FBBT + post-box near-collinear screening pass over an optional certified `th_box`.
fn presolve_fbbt_box_pass(
    prob: &mut NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
) -> (usize, Option<(Vec<f64>, Vec<f64>, Vec<bool>)>) {
    let mut total_dropped = presolve_exact_collinear_dominance_unboxed(prob, th_box);

    // Sub-pass A: when `rank_eq > 0`, run FBBT in original `z_orig` coordinates (equalities + sparse inequalities).
    if prob.rank_eq > 0 && !prob.raw.eq.is_empty() && prob.m_ineq >= 2 && prob.n_orig >= 1 {
        let (raw, n_orig, p) = (prob.raw, prob.n_orig, prob.p_eff);
        let n_eq2 = 2 * raw.eq.len();
        let m_ineq = prob.m_ineq;
        let m_tot = n_eq2 + m_ineq;
        let mut a_orig = Vec::with_capacity(m_tot * n_orig);
        let mut b_min_o = Vec::with_capacity(m_tot);
        let mut b_max_o = Vec::with_capacity(m_tot);
        let mut row_nrm_o = Vec::with_capacity(m_tot);
        let mut bt_scaled = vec![0.0f64; p];
        let mut build_ok = true;

        let mut push_raw_row = |orig_r: usize, sgn: f64| -> bool {
            let bth_raw = &raw.b_th[orig_r * raw.p..(orig_r + 1) * raw.p];
            let (bt_hi, bt_lo) = eft_dot(bth_raw, &prob.theta_center);
            let (s_hi, s_lo) = two_sum(raw.b[orig_r], bt_hi);
            let b_c = sgn * (s_hi + (s_lo + bt_lo));
            if !b_c.is_finite() {
                return false;
            }
            let bt_center_abs: f64 = bth_raw
                .iter()
                .zip(&prob.theta_center)
                .map(|(&a, &b)| (a * b).abs())
                .sum();
            let mut a_nrm2 = 0.0f64;
            for col in 0..n_orig {
                let v = sgn * raw.a[orig_r * n_orig + col];
                a_orig.push(v);
                a_nrm2 = fmadd(v, v, a_nrm2);
            }
            let mut bth_scaled_l1 = 0.0f64;
            for (fj, &oj) in prob.free_param_indices.iter().enumerate() {
                let v = sgn * (bth_raw[oj] * prob.theta_scale[oj]);
                bt_scaled[fj] = v;
                bth_scaled_l1 += v.abs();
            }
            let r_err = 2.0
                * f64::EPSILON
                * (raw.b[orig_r].abs() + bt_center_abs + (p as f64) * bth_scaled_l1);
            let (bmin, bmax, bt_l2_sq) = row_rhs_bounds(b_c, &bt_scaled, th_box, r_err);
            b_min_o.push(bmin);
            b_max_o.push(bmax);
            row_nrm_o.push((a_nrm2 + bt_l2_sq).sqrt().max(1e-12));
            true
        };

        for &eq_u32 in raw.eq {
            let eq_r = eq_u32 as usize;
            if !push_raw_row(eq_r, 1.0) || !push_raw_row(eq_r, -1.0) {
                build_ok = false;
                break;
            }
        }
        if build_ok {
            for &orig_r in &prob.ineq_orig_indices {
                if !push_raw_row(orig_r, 1.0) {
                    build_ok = false;
                    break;
                }
            }
        }
        if build_ok {
            let (kept_o, n_drop_o, _) = fbbt_propagate_and_screen(
                n_orig, m_ineq, n_eq2, &a_orig, &b_min_o, &b_max_o, &row_nrm_o,
            );
            if n_drop_o > 0 {
                compact_prob_ineq(prob, &kept_o, n_drop_o);
                total_dropped += n_drop_o;
            }
        }
    }

    // Sub-pass B: FBBT in reduced `z_red` coordinates (+ post-box near-collinear strict dominance).
    if prob.m_ineq < 2 || prob.n_red < 1 {
        return (total_dropped, None);
    }
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let mut b_min = Vec::with_capacity(m);
    let mut b_max = Vec::with_capacity(m);
    let mut row_nrm = Vec::with_capacity(m);
    for i in 0..m {
        let a_row = &prob.a_ineq[i * n..(i + 1) * n];
        let mut a_nrm2 = 0.0f64;
        for &v in a_row {
            a_nrm2 = fmadd(v, v, a_nrm2);
        }
        let (bmin, bmax, bt_l2_sq) = row_rhs_bounds(
            prob.b_ineq[i],
            &prob.b_th_ineq[i * p..(i + 1) * p],
            th_box,
            0.0,
        );
        b_min.push(bmin);
        b_max.push(bmax);
        row_nrm.push((a_nrm2 + bt_l2_sq).sqrt().max(1e-12));
    }

    let (mut kept, mut n_drop, mut box_opt) =
        fbbt_propagate_and_screen(n, m, 0, &prob.a_ineq, &b_min, &b_max, &row_nrm);
    if let Some((ref lb, ref ub, ref pinned)) = box_opt {
        n_drop += screen_near_collinear_with_box(prob, lb, ub, th_box, pinned, &mut kept);
    }
    if n_drop > 0 {
        if let Some((lb, ub, pinned)) = box_opt.take() {
            let new_pinned = remap_pinned_after_compact(&kept, &pinned);
            box_opt = Some((lb, ub, new_pinned));
        }
        compact_prob_ineq(prob, &kept, n_drop);
        total_dropped += n_drop;
    }
    (total_dropped, box_opt)
}

/// Layer-0 pure `O(m(n + p))` 0-LP multi-round FBBT + post-box near-collinear redundant inequality elimination.
pub fn presolve_bigm_box_fast(prob: &mut NormalizedProblem<'_>) -> usize {
    if !matches!(
        prob.class,
        ProblemClass::StrictConvexQp
            | ProblemClass::PositiveSemidefiniteQp
            | ProblemClass::LinearProgram
    ) || prob.m_ineq < 2
        || prob.n_red < 1
    {
        return 0;
    }
    presolve_fbbt_box_pass(prob, None).0
}

/// Layer 1: `n_red`-dim `2 * n_red`-LP Neumann-contraction certified `z`-box elimination.
///
/// Uses exact power-of-2 row scaling (`0` rounding error on `A_K`), a single reusable `DualSimplexLp`,
/// `neumaier_dot_with_err` dual residual certification (`eta < 0.25`), and provenance pinning of all
/// positive-dual support rows (100% sound even on infeasible/unbounded inputs).
fn presolve_layer1_neumann_zbox(
    prob: &mut NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
    deadline: Option<Instant>,
) -> (usize, Option<(Vec<f64>, Vec<f64>, Vec<bool>)>) {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    if !(1..=48).contains(&n)
        || !(2..=4096).contains(&m)
        || deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return (0, None);
    }

    // Precompute row norms, `(b_min, b_max)` over `th_box`, and rank by normalized `b_max / ||a||_2`.
    let mut b_min = vec![0.0f64; m];
    let mut b_max = vec![0.0f64; m];
    let mut row_nrm = vec![1.0f64; m];
    let mut a_nrm = vec![0.0f64; m];
    let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(m);
    for i in 0..m {
        let a_row = &prob.a_ineq[i * n..(i + 1) * n];
        let mut an2 = 0.0f64;
        for &v in a_row {
            an2 = fmadd(v, v, an2);
        }
        let an = an2.sqrt();
        a_nrm[i] = an;
        let (bmin, bmax, bt_l2_sq) = row_rhs_bounds(
            prob.b_ineq[i],
            &prob.b_th_ineq[i * p..(i + 1) * p],
            th_box,
            0.0,
        );
        b_min[i] = bmin;
        b_max[i] = bmax;
        row_nrm[i] = (an2 + bt_l2_sq).sqrt().max(1e-12);
        if an.is_finite() && an > 1e-30 && bmax.is_finite() {
            ranked.push((bmax / an, i));
        }
    }
    if ranked.len() <= n {
        return (0, None);
    }
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    // Build `K`: tightest `min(m, max(6*n, 256))` rows + axis rows (all if <= 128, else top-2 per `(col, sign)`).
    let k_cap = m.min((6 * n).max(256));
    let mut in_k = vec![false; m];
    let mut k_rows: Vec<usize> = Vec::with_capacity(k_cap + 2 * n);
    for &(_, idx) in ranked.iter().take(k_cap) {
        if !in_k[idx] {
            in_k[idx] = true;
            k_rows.push(idx);
        }
    }
    let (axis_rows, _) = collect_axis_rows(prob, th_box);
    if axis_rows.len() <= 128 {
        for &(r, _, _, _) in &axis_rows {
            if !in_k[r] && a_nrm[r].is_finite() && a_nrm[r] > 1e-30 && b_max[r].is_finite() {
                in_k[r] = true;
                k_rows.push(r);
            }
        }
    } else {
        // Keep tightest 2 upper & 2 lower axis rows per variable.
        let mut best_ub: Vec<[(f64, usize); 2]> = vec![[(f64::INFINITY, usize::MAX); 2]; n];
        let mut best_lb: Vec<[(f64, usize); 2]> = vec![[(f64::NEG_INFINITY, usize::MAX); 2]; n];
        for &(r, j, is_ub, val) in &axis_rows {
            if is_ub {
                if val < best_ub[j][0].0 {
                    best_ub[j][1] = best_ub[j][0];
                    best_ub[j][0] = (val, r);
                } else if val < best_ub[j][1].0 {
                    best_ub[j][1] = (val, r);
                }
            } else if val > best_lb[j][0].0 {
                best_lb[j][1] = best_lb[j][0];
                best_lb[j][0] = (val, r);
            } else if val > best_lb[j][1].0 {
                best_lb[j][1] = (val, r);
            }
        }
        for j in 0..n {
            for &(_, r) in best_ub[j].iter().chain(best_lb[j].iter()) {
                if r != usize::MAX
                    && !in_k[r]
                    && a_nrm[r].is_finite()
                    && a_nrm[r] > 1e-30
                    && b_max[r].is_finite()
                {
                    in_k[r] = true;
                    k_rows.push(r);
                }
            }
        }
    }

    let m_k = k_rows.len();
    if m_k <= n {
        return (0, None);
    }

    // Build exact power-of-2 equilibrated `P_K: A_K z <= b_{K, max}` (zero rounding error on `A_K`!).
    let mut lp_a = Vec::with_capacity(m_k * n);
    let mut lp_b = Vec::with_capacity(m_k);
    for &orig_i in &k_rows {
        let a_row = &prob.a_ineq[orig_i * n..(orig_i + 1) * n];
        let bt_row = &prob.b_th_ineq[orig_i * p..(orig_i + 1) * p];
        let inv_s = safe_pow2_row_scale(a_row, b_max[orig_i], bt_row, a_nrm[orig_i]);
        for &v in a_row {
            lp_a.push(v * inv_s);
        }
        let b_scaled = b_max[orig_i] * inv_s;
        if !b_scaled.is_finite() {
            return (0, None);
        }
        lp_b.push(b_scaled);
    }

    let g_n = higham_gamma(n + 2);
    let g_eta = higham_gamma(n + 6);
    let mut lp = DualSimplexLp::empty();
    let mut c = vec![0.0f64; n];
    let mut supp_r: Vec<usize> = Vec::with_capacity(n + 4);
    let mut supp_y: Vec<f64> = Vec::with_capacity(n + 4);
    let mut supp_col: Vec<f64> = Vec::with_capacity(n + 4);
    let mut c_pos = vec![0.0f64; n];
    let mut c_neg = vec![0.0f64; n];
    let mut eta_pos = vec![0.0f64; n];
    let mut eta_neg = vec![0.0f64; n];
    let mut pinned = vec![false; m];
    let mut max_c = 0.0f64;
    let mut max_eta = 0.0f64;

    for dir in 0..(2 * n) {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return (0, None);
        }
        let t = dir >> 1;
        let sgn = if (dir & 1) == 0 { 1.0 } else { -1.0 };
        c.fill(0.0);
        c[t] = -sgn;
        let cert = if dir == 0 {
            lp.reset_in_place(n, &c, &lp_a, &lp_b);
            lp.set_deadline(deadline);
            lp.solve()
        } else {
            lp.reoptimize_objective(&c)
        };
        if cert.status != LpStatus::Optimal || cert.y.len() != m_k {
            return (0, None);
        }
        supp_r.clear();
        supp_y.clear();
        for (r, &yr) in cert.y.iter().enumerate() {
            if !yr.is_finite() || yr < -1e-12 {
                return (0, None);
            }
            if yr > 0.0 {
                supp_r.push(r);
                supp_y.push(yr);
            }
        }
        if supp_r.is_empty() {
            return (0, None);
        }
        supp_col.resize(supp_r.len(), 0.0);
        let mut eta_raw = 0.0f64;
        for j in 0..n {
            for (si, &r) in supp_r.iter().enumerate() {
                supp_col[si] = lp_a[r * n + j];
            }
            let (dot, err) = neumaier_dot_with_err(&supp_col, &supp_y);
            let res = (dot + c[j]).abs() + err + 0.5 * f64::EPSILON * (dot.abs() + c[j].abs());
            if !dot.is_finite() || !res.is_finite() {
                return (0, None);
            }
            eta_raw += res;
        }
        let eta_dir = eta_raw * (1.0 + g_eta);
        if !eta_dir.is_finite() || eta_dir >= 0.25 {
            return (0, None);
        }
        for (si, &r) in supp_r.iter().enumerate() {
            supp_col[si] = lp_b[r];
            pinned[k_rows[r]] = true;
        }
        let (yb, yb_err) = neumaier_dot_with_err(&supp_col, &supp_y);
        let c_dir = yb + yb_err + 4.0 * f64::EPSILON * (yb.abs() + yb_err.abs() + 1.0);
        if !c_dir.is_finite() {
            return (0, None);
        }
        if (dir & 1) == 0 {
            c_pos[t] = c_dir;
            eta_pos[t] = eta_dir;
        } else {
            c_neg[t] = c_dir;
            eta_neg[t] = eta_dir;
        }
        if c_dir > max_c {
            max_c = c_dir;
        }
        if eta_dir > max_eta {
            max_eta = eta_dir;
        }
    }

    if !max_eta.is_finite() || max_eta >= 0.25 || !max_c.is_finite() {
        return (0, None);
    }
    let z_max = (max_c.max(0.0) / (1.0 - max_eta)) * (1.0 + 8.0 * f64::EPSILON);
    if !z_max.is_finite() || z_max < 0.0 {
        return (0, None);
    }
    let mut lb = vec![0.0f64; n];
    let mut ub = vec![0.0f64; n];
    for t in 0..n {
        let u_raw = c_pos[t] + eta_pos[t] * z_max;
        let l_raw = -(c_neg[t] + eta_neg[t] * z_max);
        let u_pad = 8.0 * f64::EPSILON * (1.0 + c_pos[t].abs() + (eta_pos[t] * z_max).abs());
        let l_pad = 8.0 * f64::EPSILON * (1.0 + c_neg[t].abs() + (eta_neg[t] * z_max).abs());
        ub[t] = u_raw + u_pad;
        lb[t] = l_raw - l_pad;
        if !lb[t].is_finite() || !ub[t].is_finite() || lb[t] > ub[t] {
            return (0, None);
        }
    }

    // One-pass `O(m * n)` scan over all `m` inequalities (never dropping `pinned` dual-support rows).
    let mut kept = vec![true; m];
    let mut n_dropped = 0usize;
    for i in 0..m {
        if pinned[i] || !b_min[i].is_finite() {
            continue;
        }
        let a_row = &prob.a_ineq[i * n..(i + 1) * n];
        let (mut sup_az, mut az_abs) = (0.0f64, 0.0f64);
        for (t, &ait) in a_row.iter().enumerate() {
            if ait == 0.0 {
                continue;
            }
            let term = if ait > 0.0 { ait * ub[t] } else { ait * lb[t] };
            sup_az += term;
            az_abs += term.abs();
        }
        let err_guard = g_n * az_abs + 8.0 * f64::EPSILON * (sup_az.abs() + b_min[i].abs() + 1.0);
        if sup_az.is_finite()
            && err_guard.is_finite()
            && b_min[i] > sup_az + err_guard + 1e-6 * row_nrm[i]
        {
            kept[i] = false;
            n_dropped += 1;
        }
    }
    // Also run post-box near-collinear strict dominance using the certified `[lb, ub]`.
    n_dropped += screen_near_collinear_with_box(prob, &lb, &ub, th_box, &pinned, &mut kept);

    let new_pinned = if n_dropped > 0 {
        let np = remap_pinned_after_compact(&kept, &pinned);
        compact_prob_ineq(prob, &kept, n_dropped);
        np
    } else {
        pinned
    };
    (n_dropped, Some((lb, ub, new_pinned)))
}

/// Certified Cholesky whitening spectral bounds for Layer 2 (`StrictConvexQp`, `rank_eq == 0`).
pub(crate) struct CertifiedLdpBounds {
    pub(crate) nu_l: f64,       // Certified upper bound on `||L_H^{-1}||_F`
    pub(crate) kappa_h: f64,    // `sqrt((1 + eps_H) / (1 - eps_H))`
    pub(crate) delta_unc: f64,  // Certified upper bound on `||w_unc(theta) - s(theta)||_2`
    pub(crate) s_max: f64,      // Certified upper bound on `max_theta ||s(theta)||_2`
    pub(crate) is_l_diag: bool, // True iff `L_H` is strictly diagonal (`O(n)` residual `d_{a,i}` path)
    pub(crate) u_th_cols: Vec<f64>,
}

/// Compute certified whitening error bounds `(nu_l, eps_H < 0.05, delta_unc, s_max)` using pure `f64` + `neumaier_dot_with_err`.
pub(crate) fn certify_cholesky_ldp_bounds(
    prob: &NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
) -> Option<CertifiedLdpBounds> {
    let (Some(l_h), Some(u_c), Some(u_th)) = (
        prob.l_h.as_ref(),
        prob.u_shift_c.as_ref(),
        prob.u_shift_th.as_ref(),
    ) else {
        return None;
    };
    let (n, p) = (prob.n_red, prob.p_eff);
    if n == 0 {
        return None;
    }

    let is_l_diag = (0..n).all(|r| (0..r).all(|c| l_h[r * n + c] == 0.0));
    let g_n = higham_gamma(n + 4);
    let g_fro = higham_gamma(n * (n + 1) / 2 + 4);

    // 1) Compute approximate lower-triangular inverse `X ~= L_H^{-1}` and certify `rho_L >= ||I - L_H X||_F`.
    let mut x_inv = vec![0.0f64; n * n];
    let mut col = vec![0.0f64; n];
    let mut x_fro2 = 0.0f64;
    for j in 0..n {
        col.fill(0.0);
        col[j] = 1.0;
        solve_lower_in_place(l_h, n, &mut col);
        for i in j..n {
            let v = col[i];
            if !v.is_finite() {
                return None;
            }
            x_inv[j * n + i] = v; // Column-major storage: col `j` at `x_inv[j*n .. j*n + n]`.
            x_fro2 = fmadd(v, v, x_fro2);
        }
    }
    let mut rho_l_sq = 0.0f64;
    for j in 0..n {
        let x_col = &x_inv[j * n..(j + 1) * n];
        for i in j..n {
            let (dot, err) = neumaier_dot_with_err(&l_h[i * n + j..=i * n + i], &x_col[j..=i]);
            let target = if i == j { 1.0 } else { 0.0 };
            let r_ij = (target - dot).abs() + err + 0.5 * f64::EPSILON * (target + dot.abs());
            if !r_ij.is_finite() {
                return None;
            }
            rho_l_sq = fmadd(r_ij, r_ij, rho_l_sq);
        }
    }
    let rho_l = rho_l_sq.sqrt() * (1.0 + g_fro);
    if !rho_l.is_finite() || rho_l >= 0.05 {
        return None;
    }
    let nu_l = (x_fro2.sqrt() * (1.0 + g_fro)) / (1.0 - rho_l);
    if !nu_l.is_finite() || nu_l <= 0.0 {
        return None;
    }

    // 2) Certify `delta_H >= ||H_red - L_H L_H^T||_F` and `eps_H = nu_L^2 * delta_H >= ||I - L_H^{-1} H_red L_H^{-T}||_2`.
    let mut dh_fro2 = 0.0f64;
    for i in 0..n {
        let li = &l_h[i * n..=i * n + i];
        for j in i..n {
            let lj = &l_h[j * n..=j * n + i];
            let (dot, err) = neumaier_dot_with_err(li, lj);
            let hij = 0.5 * (prob.h_red[i * n + j] + prob.h_red[j * n + i]);
            let diff = (hij - dot).abs() + err + f64::EPSILON * (hij.abs() + dot.abs());
            if !diff.is_finite() {
                return None;
            }
            let mult = if i == j { 1.0 } else { 2.0 };
            dh_fro2 = fmadd(mult * diff, diff, dh_fro2);
        }
    }
    let delta_h = dh_fro2.sqrt() * (1.0 + g_fro);
    let eps_h = (nu_l * nu_l) * delta_h * (1.0 + 8.0 * f64::EPSILON);
    if !eps_h.is_finite() || eps_h >= 0.05 {
        return None;
    }
    let kappa_h = (((1.0 + eps_h) / (1.0 - eps_h)).sqrt()) * (1.0 + 4.0 * f64::EPSILON);
    if !kappa_h.is_finite() {
        return None;
    }

    // 3) Transpose `u_shift_th` to `(p, n)` columns and certify `S_max` and `Delta_{f, max}`.
    let mut u_th_cols = vec![0.0f64; p * n];
    for j in 0..n {
        for t in 0..p {
            u_th_cols[t * n + j] = u_th[j * p + t];
        }
    }

    let vec_norm_up = |v: &[f64]| -> f64 {
        let mut s2 = 0.0f64;
        for &x in v {
            s2 = fmadd(x, x, s2);
        }
        s2.sqrt() * (1.0 + g_n)
    };
    let mut s_max = vec_norm_up(u_c);
    for t in 0..p {
        let th_abs = th_box.map_or(1.0, |(tl, tu)| tl[t].abs().max(tu[t].abs()));
        s_max = fmadd(th_abs, vec_norm_up(&u_th_cols[t * n..(t + 1) * n]), s_max);
    }
    s_max *= 1.0 + higham_gamma(p + 2);
    if !s_max.is_finite() {
        return None;
    }

    let residual_l_vec = |u_vec: &[f64], f_vec: &[f64]| -> f64 {
        let mut r2 = 0.0f64;
        for k in 0..n {
            let (dot, err) = if is_l_diag {
                let prod = l_h[k * n + k] * u_vec[k];
                (prod, 0.5 * f64::EPSILON * prod.abs() + 1e-300)
            } else {
                neumaier_dot_with_err(&l_h[k * n..=k * n + k], &u_vec[0..=k])
            };
            let rk =
                (dot + f_vec[k]).abs() + err + 0.5 * f64::EPSILON * (dot.abs() + f_vec[k].abs());
            r2 = fmadd(rk, rk, r2);
        }
        r2.sqrt() * (1.0 + g_n)
    };

    let mut delta_f_max = residual_l_vec(u_c, &prob.f_red);
    let mut f_col = vec![0.0f64; n];
    for t in 0..p {
        for k in 0..n {
            f_col[k] = prob.f_th_red[k * p + t];
        }
        let th_abs = th_box.map_or(1.0, |(tl, tu)| tl[t].abs().max(tu[t].abs()));
        delta_f_max = fmadd(
            th_abs,
            residual_l_vec(&u_th_cols[t * n..(t + 1) * n], &f_col),
            delta_f_max,
        );
    }
    delta_f_max *= 1.0 + higham_gamma(p + 2);
    let delta_unc =
        ((eps_h * s_max + nu_l * delta_f_max) / (1.0 - eps_h)) * (1.0 + 8.0 * f64::EPSILON);
    if !delta_unc.is_finite() || delta_unc < 0.0 {
        return None;
    }

    Some(CertifiedLdpBounds {
        nu_l,
        kappa_h,
        delta_unc,
        s_max,
        is_l_diag,
        u_th_cols,
    })
}

/// Certified residual `d_{a, i} >= ||a_i - L_H a_{u, i}||_2` for row `i`.
#[inline]
fn certified_row_whiten_residual(
    l_h: &[f64],
    a_row: &[f64],
    au_row: &[f64],
    n: usize,
    is_l_diag: bool,
    g_n: f64,
) -> f64 {
    let mut r2 = 0.0f64;
    for k in 0..n {
        let (dot, err) = if is_l_diag {
            let prod = l_h[k * n + k] * au_row[k];
            (prod, 0.5 * f64::EPSILON * prod.abs() + 1e-300)
        } else {
            neumaier_dot_with_err(&l_h[k * n..=k * n + k], &au_row[0..=k])
        };
        let rk = (a_row[k] - dot).abs() + err + 0.5 * f64::EPSILON * (a_row[k].abs() + dot.abs());
        r2 = fmadd(rk, rk, r2);
    }
    r2.sqrt() * (1.0 + g_n)
}

/// Certified lower bound on `min_{theta in th_box} (b_i + b_{th, i}^T theta - a_{u, i}^T s(theta))`
/// using exact `neumaier_dot_with_err` in original reduced coordinates.
fn certified_w_min_for_row(
    b_i: f64,
    bt_row: &[f64],
    au_row: &[f64],
    u_c: &[f64],
    u_th_cols: &[f64],
    n: usize,
    p: usize,
    th_box: Option<(&[f64], &[f64])>,
) -> f64 {
    let (au_uc, err_uc) = neumaier_dot_with_err(au_row, u_c);
    let c0 = b_i - au_uc;
    let e0 = err_uc + 0.5 * f64::EPSILON * (b_i.abs() + au_uc.abs());
    let (th_min, th_abs) = if let Some((tl, tu)) = th_box {
        let (mut s_min, mut s_abs) = (0.0f64, 0.0f64);
        for t in 0..p {
            let (au_ut, err_ut) = neumaier_dot_with_err(au_row, &u_th_cols[t * n..(t + 1) * n]);
            let ct = bt_row[t] - au_ut;
            let et = err_ut + 0.5 * f64::EPSILON * (bt_row[t].abs() + au_ut.abs());
            let th_mag = tl[t].abs().max(tu[t].abs());
            s_min += (ct * tl[t]).min(ct * tu[t]) - et * th_mag;
            s_abs += (ct.abs() + et) * th_mag;
        }
        (s_min - higham_gamma(p + 3) * s_abs, s_abs)
    } else {
        let mut s_l1 = 0.0f64;
        for t in 0..p {
            let (au_ut, err_ut) = neumaier_dot_with_err(au_row, &u_th_cols[t * n..(t + 1) * n]);
            let ct = bt_row[t] - au_ut;
            let et = err_ut + 0.5 * f64::EPSILON * (bt_row[t].abs() + au_ut.abs());
            s_l1 += ct.abs() + et;
        }
        (-s_l1 * (1.0 + higham_gamma(p + 3)), s_l1)
    };
    c0 - e0 + th_min - 4.0 * f64::EPSILON * (c0.abs() + th_abs + 1.0)
}

/// Layer 2: `0/1`-LP strict-convex LDP optimal-ball elimination (dense & diagonal SPD `H`, `rank_eq == 0`).
///
/// Certifies a globally feasible policy `z_pol(theta) in P(theta)` for all `theta in th_box` (`=> Theta_feas == Theta`),
/// derives an exact certified ball `||u*(theta)||_2 <= R_u`, `||w*(theta)||_2 <= R_w` incorporating Cholesky spectral
/// perturbation `sqrt((1+eps_H)/(1-eps_H))`, and drops all rows strictly inactive on that ball simultaneously.
fn presolve_layer2_ldp_opt_ball(
    prob: &mut NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
    allow_1lp: bool,
    deadline: Option<Instant>,
) -> usize {
    if prob.class != ProblemClass::StrictConvexQp
        || prob.rank_eq != 0
        || prob.n_red < 1
        || prob.n_red > 48
        || prob.m_ineq < 2
        || prob.m_ineq > 4096
        || deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return 0;
    }
    if prob.l_h.is_none()
        || prob.a_u.is_none()
        || prob.w_const.is_none()
        || prob.w_th.is_none()
        || prob.u_shift_c.is_none()
        || prob.u_shift_th.is_none()
    {
        return 0;
    }

    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);

    // Quick `O(m * p)` feasibility pre-check for `z_red = 0` and `u = 0` to avoid `O(n^3)` work when unneeded.
    let mut z0_feasible_exact = true;
    for i in 0..m {
        let (bmin, _, _) = row_rhs_bounds(
            prob.b_ineq[i],
            &prob.b_th_ineq[i * p..(i + 1) * p],
            th_box,
            0.0,
        );
        if !bmin.is_finite() || bmin < 0.0 {
            z0_feasible_exact = false;
            break;
        }
    }
    let mut u0_candidate = true;
    {
        let wc = prob.w_const.as_ref().unwrap();
        let wt = prob.w_th.as_ref().unwrap();
        for i in 0..m {
            let (wmin_approx, _, _) = row_rhs_bounds(wc[i], &wt[i * p..(i + 1) * p], th_box, 0.0);
            if !wmin_approx.is_finite() || wmin_approx < -1e-9 {
                u0_candidate = false;
                break;
            }
        }
    }
    if !z0_feasible_exact && !u0_candidate && !allow_1lp {
        return 0;
    }

    let Some(ldp) = certify_cholesky_ldp_bounds(prob, th_box) else {
        return 0;
    };

    let g_n = higham_gamma(n + 2);
    let mut total_dropped = 0usize;

    // Helper: given certified `(r_u, r_w)` (valid for all `theta` under a certified globally feasible policy),
    // screen all rows and compact `prob`.
    let screen_with_opt_ball = |prob: &mut NormalizedProblem<'_>,
                                ldp: &CertifiedLdpBounds,
                                r_u: f64,
                                r_w: f64,
                                cached_w_min: Option<&[f64]>,
                                cached_da: Option<&[f64]>|
     -> usize {
        if !r_u.is_finite() || !r_w.is_finite() || r_u < 0.0 || r_w < 0.0 {
            return 0;
        }
        let m_cur = prob.m_ineq;
        let l_h = prob.l_h.as_ref().unwrap();
        let a_u = prob.a_u.as_ref().unwrap();
        let wc = prob.w_const.as_ref().unwrap();
        let wt = prob.w_th.as_ref().unwrap();
        let u_c = prob.u_shift_c.as_ref().unwrap();
        let mut kept = vec![true; m_cur];
        let mut n_drop = 0usize;

        for i in 0..m_cur {
            let au_row = &a_u[i * n..(i + 1) * n];
            let mut au_nrm2 = 0.0f64;
            for &v in au_row {
                au_nrm2 = fmadd(v, v, au_nrm2);
            }
            let au_nrm = au_nrm2.sqrt();
            let au_nrm_up = au_nrm * (1.0 + g_n);
            if !au_nrm_up.is_finite() {
                continue;
            }
            // Fast approximate filter before exact `O(n^2 + np)` certification of candidate rows.
            if cached_w_min.is_none() {
                let (w_fast, _, _) = row_rhs_bounds(wc[i], &wt[i * p..(i + 1) * p], th_box, 0.0);
                if !w_fast.is_finite() || w_fast <= au_nrm_up * r_u {
                    continue;
                }
            }
            let a_row = &prob.a_ineq[i * n..(i + 1) * n];
            let bt_row = &prob.b_th_ineq[i * p..(i + 1) * p];
            let w_min_i = match cached_w_min {
                Some(arr) => arr[i],
                None => certified_w_min_for_row(
                    prob.b_ineq[i],
                    bt_row,
                    au_row,
                    u_c,
                    &ldp.u_th_cols,
                    n,
                    p,
                    th_box,
                ),
            };
            if !w_min_i.is_finite() || w_min_i <= au_nrm_up * r_u {
                continue;
            }
            let da_i = match cached_da {
                Some(arr) => arr[i],
                None => certified_row_whiten_residual(l_h, a_row, au_row, n, ldp.is_l_diag, g_n),
            };
            let mut rn2 = 0.0f64;
            for &v in a_row {
                rn2 = fmadd(v, v, rn2);
            }
            for &v in bt_row {
                rn2 = fmadd(v, v, rn2);
            }
            let row_nrm_i = rn2.sqrt().max(1e-12);
            let rhs_need = fmadd(da_i * ldp.nu_l, r_w, au_nrm_up * r_u);
            let err_drop = 8.0 * f64::EPSILON * (1.0 + w_min_i.abs() + rhs_need.abs());
            if rhs_need.is_finite()
                && err_drop.is_finite()
                && w_min_i > rhs_need + err_drop + 1e-6 * (au_nrm_up + row_nrm_i)
            {
                kept[i] = false;
                n_drop += 1;
            }
        }
        if n_drop > 0 {
            compact_prob_ineq(prob, &kept, n_drop);
        }
        n_drop
    };

    // Step 2.0: 0-LP `u_pol = 0` check (strictest possible ball `R_u ~ delta_unc`!).
    let mut u0_certified = false;
    if u0_candidate {
        let l_h = prob.l_h.as_ref().unwrap();
        let a_u = prob.a_u.as_ref().unwrap();
        let u_c = prob.u_shift_c.as_ref().unwrap();
        let mut w_min_all = Vec::with_capacity(m);
        let mut da_all = Vec::with_capacity(m);
        let mut all_ok = true;
        for i in 0..m {
            let a_row = &prob.a_ineq[i * n..(i + 1) * n];
            let au_row = &a_u[i * n..(i + 1) * n];
            let bt_row = &prob.b_th_ineq[i * p..(i + 1) * p];
            let wmin = certified_w_min_for_row(
                prob.b_ineq[i],
                bt_row,
                au_row,
                u_c,
                &ldp.u_th_cols,
                n,
                p,
                th_box,
            );
            let da = certified_row_whiten_residual(l_h, a_row, au_row, n, ldp.is_l_diag, g_n);
            let whiten_err = da * ldp.nu_l * ldp.s_max * (1.0 + 4.0 * f64::EPSILON);
            let feas_ub =
                whiten_err - wmin + 4.0 * f64::EPSILON * (wmin.abs() + whiten_err.abs() + 1.0);
            if !feas_ub.is_finite() || feas_ub > 0.0 {
                all_ok = false;
                break;
            }
            w_min_all.push(wmin);
            da_all.push(da);
        }
        if all_ok {
            u0_certified = true;
            let r_u = ((ldp.kappa_h + 1.0) * ldp.delta_unc) * (1.0 + 4.0 * f64::EPSILON);
            let r_w = (r_u + ldp.s_max) * (1.0 + 4.0 * f64::EPSILON);
            total_dropped +=
                screen_with_opt_ball(prob, &ldp, r_u, r_w, Some(&w_min_all), Some(&da_all));
        }
    }

    // Step 2.1: 0-LP `z_red = 0` check (if `u = 0` wasn't certified).
    if !u0_certified && z0_feasible_exact && prob.m_ineq >= 2 {
        let r_u = (ldp.kappa_h * (ldp.s_max + ldp.delta_unc) + ldp.delta_unc)
            * (1.0 + 4.0 * f64::EPSILON);
        let r_w = (r_u + ldp.s_max) * (1.0 + 4.0 * f64::EPSILON);
        total_dropped += screen_with_opt_ball(prob, &ldp, r_u, r_w, None, None);
    }

    // Step 2.2: 1-LP constant feasible policy `u_pol` (when Big-M outlier remains & `u = 0` wasn't certified).
    if u0_certified
        || !allow_1lp
        || prob.m_ineq < 2
        || deadline.is_some_and(|dl| Instant::now() >= dl)
        || (total_dropped > 0 && !has_bigm_outlier(prob, th_box))
    {
        return total_dropped;
    }

    let m_cur = prob.m_ineq;
    let d_lp = n + 1; // `(u_0..u_{n-1}, tau)`
    let a_u = prob.a_u.as_ref().unwrap();
    let wc = prob.w_const.as_ref().unwrap();
    let wt = prob.w_th.as_ref().unwrap();

    // Prepare unit-normalized `(a_u_hat, w_min_hat)` rows for the 1-LP.
    let mut au_nrm = vec![0.0f64; m_cur];
    let mut w_min_hat = vec![0.0f64; m_cur];
    let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(m_cur);
    for i in 0..m_cur {
        let au_row = &a_u[i * n..(i + 1) * n];
        let mut n2 = 0.0f64;
        for &v in au_row {
            n2 = fmadd(v, v, n2);
        }
        let nrm = n2.sqrt();
        au_nrm[i] = nrm;
        let (wm, _, _) = row_rhs_bounds(wc[i], &wt[i * p..(i + 1) * p], th_box, 0.0);
        if nrm.is_finite() && nrm > 1e-30 && wm.is_finite() {
            let wmh = wm / nrm;
            if wmh.is_finite() {
                w_min_hat[i] = wmh;
                ranked.push((wmh, i));
            }
        }
    }
    if ranked.is_empty() {
        return total_dropped;
    }

    const EPS_PAD: f64 = 1e-8;
    let use_cuts = m_cur > 384;
    if use_cuts {
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }
    let init_cnt = if use_cuts {
        ranked.len().min((8 * n).max(256))
    } else {
        ranked.len()
    };

    let mut lp_a = Vec::with_capacity((init_cnt + 2 * n + 1) * d_lp);
    let mut lp_b = Vec::with_capacity(init_cnt + 2 * n + 1);
    let mut in_lp = vec![false; m_cur];

    // `-tau <= u_j <= tau`, `tau >= 0`
    for j in 0..n {
        let base = lp_a.len();
        lp_a.resize(base + d_lp, 0.0);
        lp_a[base + j] = 1.0;
        lp_a[base + n] = -1.0;
        lp_b.push(0.0);

        let base2 = lp_a.len();
        lp_a.resize(base2 + d_lp, 0.0);
        lp_a[base2 + j] = -1.0;
        lp_a[base2 + n] = -1.0;
        lp_b.push(0.0);
    }
    {
        let base = lp_a.len();
        lp_a.resize(base + d_lp, 0.0);
        lp_a[base + n] = -1.0;
        lp_b.push(0.0);
    }
    for &(_, i) in ranked.iter().take(init_cnt) {
        let inv = 1.0 / au_nrm[i];
        let au_row = &a_u[i * n..(i + 1) * n];
        for &v in au_row {
            lp_a.push(v * inv);
        }
        lp_a.push(0.0);
        lp_b.push(w_min_hat[i] - EPS_PAD);
        in_lp[i] = true;
    }

    let mut c_lp = vec![0.0f64; d_lp];
    c_lp[n] = 1.0; // min tau
    let mut lp = DualSimplexLp::new(d_lp, &c_lp, &lp_a, &lp_b);
    lp.set_deadline(deadline);
    let mut cert = lp.solve();

    if use_cuts {
        let mut viols: Vec<(f64, usize)> = Vec::new();
        let mut cut_a: Vec<f64> = Vec::new();
        let mut cut_b: Vec<f64> = Vec::new();
        for _round in 0..12 {
            if cert.status != LpStatus::Optimal
                || cert.x.len() != d_lp
                || deadline.is_some_and(|dl| Instant::now() >= dl)
            {
                break;
            }
            let u_cand = &cert.x[..n];
            viols.clear();
            for &(_, i) in &ranked {
                if in_lp[i] {
                    continue;
                }
                let inv = 1.0 / au_nrm[i];
                let lhs = neumaier_dot(&a_u[i * n..(i + 1) * n], u_cand) * inv;
                let v = lhs - (w_min_hat[i] - EPS_PAD);
                if v > 1e-10 {
                    viols.push((v, i));
                }
            }
            if viols.is_empty() {
                break;
            }
            viols.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            cut_a.clear();
            cut_b.clear();
            for &(_, i) in viols.iter().take(16) {
                let inv = 1.0 / au_nrm[i];
                for &v in &a_u[i * n..(i + 1) * n] {
                    cut_a.push(v * inv);
                }
                cut_a.push(0.0);
                cut_b.push(w_min_hat[i] - EPS_PAD);
                in_lp[i] = true;
            }
            lp.push_cut_rows(&cut_a, &cut_b);
            cert = lp.solve();
        }
    }

    if cert.status != LpStatus::Optimal || cert.x.len() != d_lp {
        return total_dropped;
    }
    let u_pol = &cert.x[..n];
    let mut upol_nrm2 = 0.0f64;
    for &v in u_pol {
        if !v.is_finite() {
            return total_dropped;
        }
        upol_nrm2 = fmadd(v, v, upol_nrm2);
    }
    let u_pol_norm = upol_nrm2.sqrt() * (1.0 + g_n);
    if !u_pol_norm.is_finite() {
        return total_dropped;
    }

    // Zero-trust verification of `z_pol(theta) = L_H^{-T}(u_pol + s(theta))` across ALL `m_cur` rows!
    let l_h = prob.l_h.as_ref().unwrap();
    let u_c = prob.u_shift_c.as_ref().unwrap();
    let mut w_min_all = Vec::with_capacity(m_cur);
    let mut da_all = Vec::with_capacity(m_cur);
    let w_pol_norm_ub = (u_pol_norm + ldp.s_max) * (1.0 + 4.0 * f64::EPSILON);
    if !w_pol_norm_ub.is_finite() {
        return total_dropped;
    }
    for i in 0..m_cur {
        let a_row = &prob.a_ineq[i * n..(i + 1) * n];
        let au_row = &a_u[i * n..(i + 1) * n];
        let bt_row = &prob.b_th_ineq[i * p..(i + 1) * p];
        let (au_upol, err_upol) = neumaier_dot_with_err(au_row, u_pol);
        let wmin = certified_w_min_for_row(
            prob.b_ineq[i],
            bt_row,
            au_row,
            u_c,
            &ldp.u_th_cols,
            n,
            p,
            th_box,
        );
        let da = certified_row_whiten_residual(l_h, a_row, au_row, n, ldp.is_l_diag, g_n);
        let whiten_err = da * ldp.nu_l * w_pol_norm_ub;
        let feas_ub = au_upol + err_upol + whiten_err - wmin
            + 4.0 * f64::EPSILON * (au_upol.abs() + wmin.abs() + whiten_err.abs() + 1.0);
        if !feas_ub.is_finite() || feas_ub > 0.0 {
            return total_dropped;
        }
        w_min_all.push(wmin);
        da_all.push(da);
    }

    let r_u =
        (ldp.kappa_h * (u_pol_norm + ldp.delta_unc) + ldp.delta_unc) * (1.0 + 4.0 * f64::EPSILON);
    let r_w = (r_u + ldp.s_max) * (1.0 + 4.0 * f64::EPSILON);
    total_dropped + screen_with_opt_ball(prob, &ldp, r_u, r_w, Some(&w_min_all), Some(&da_all))
}

/// Certified four-layer Big-M redundant inequality elimination (Layer 0 + Layers 1-3).
pub fn presolve_certified_bigm(prob: &mut NormalizedProblem<'_>) -> usize {
    let fast_dropped = presolve_bigm_box_fast(prob);
    fast_dropped + presolve_certified_bigm_with_deadline(prob, None)
}

/// Layers 1-3 certified Big-M presolve (invoked AFTER `presolve_bigm_box_fast`; no duplicate Layer-0 box pass).
pub fn presolve_certified_bigm_with_deadline(
    prob: &mut NormalizedProblem<'_>,
    deadline: Option<Instant>,
) -> usize {
    if !matches!(
        prob.class,
        ProblemClass::StrictConvexQp
            | ProblemClass::PositiveSemidefiniteQp
            | ProblemClass::LinearProgram
    ) || prob.m_ineq < 2
        || prob.n_red < 1
        || deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return 0;
    }

    let presolve_dl = compute_presolve_deadline(deadline);
    if Instant::now() >= presolve_dl {
        return 0;
    }

    let mut total_dropped = 0usize;
    let mut cert_z_box: Option<(Vec<f64>, Vec<f64>, Vec<bool>)> = None;

    // Layer-3 fast `p`-dim parameter polytope pre-box (`k_th_norm > 0`), followed by immediate Layer-0 FBBT on tight `Theta`.
    let mut th_box_storage: Option<TightParamBox> = None;
    let mut outlier = has_bigm_outlier(prob, None);
    if prob.k_th_norm > 0
        && (1..=32).contains(&prob.p_eff)
        && (outlier || prob.m_ineq >= 64)
        && Instant::now() < presolve_dl
    {
        if let Some(tb) = compute_certified_polytope_theta_box(prob, Some(presolve_dl)) {
            if tb.any_tight {
                let p = prob.p_eff;
                let (d0, zb) = presolve_fbbt_box_pass(prob, Some((&tb.lb[..p], &tb.ub[..p])));
                total_dropped += d0;
                cert_z_box = zb;
                th_box_storage = Some(tb);
                if prob.m_ineq < 2 {
                    return total_dropped;
                }
                outlier = has_bigm_outlier(prob, Some((&tb.lb[..p], &tb.ub[..p])));
            }
        }
    }
    let th_slice: Option<(&[f64], &[f64])> = th_box_storage
        .as_ref()
        .map(|tb| (&tb.lb[..prob.p_eff], &tb.ub[..prob.p_eff]));

    // Layer 2: `0/1`-LP strict-convex LDP optimal-ball theorem (supports dense SPD `H`, `rank_eq == 0`).
    // Run BEFORE Layer 1 (`2 * n_red` Neumann-contraction LPs) so cheap `0/1`-LP ball screening
    // clears Big-M outliers first; invalidate any Layer-0 FBBT `cert_z_box` pin mask on compaction.
    if prob.class == ProblemClass::StrictConvexQp
        && prob.rank_eq == 0
        && prob.n_red <= 48
        && prob.m_ineq >= 2
        && prob.m_ineq <= 4096
        && (outlier || prob.m_ineq >= 128)
        && Instant::now() < presolve_dl
    {
        let d2 = presolve_layer2_ldp_opt_ball(prob, th_slice, outlier, Some(presolve_dl));
        total_dropped += d2;
        if d2 > 0 {
            cert_z_box = None;
            if prob.m_ineq < 2 {
                return total_dropped;
            }
            outlier = has_bigm_outlier(prob, th_slice);
        }
    }

    // Layer 1: `n_red`-dim `2 * n_red`-LP Neumann-contraction certified `z`-box.
    // Runs after Layer 2 so its certified `zb1` pin mask is preserved directly for Layer 3B.
    if prob.n_red <= 48
        && prob.m_ineq >= 2
        && prob.m_ineq <= 4096
        && (outlier || prob.m_ineq >= 128)
        && Instant::now() < presolve_dl
    {
        let l1_dl = if outlier {
            presolve_dl
        } else {
            presolve_dl.min(Instant::now() + Duration::from_millis(15))
        };
        let (d1, zb1) = presolve_layer1_neumann_zbox(prob, th_slice, Some(l1_dl));
        total_dropped += d1;
        if zb1.is_some() {
            cert_z_box = zb1;
        }
        if prob.m_ineq < 2 {
            return total_dropped;
        }
        if d1 > 0 {
            outlier = has_bigm_outlier(prob, th_slice);
        }
    }

    // Layer 3B: adaptive-fuse + basis-cone batch `(z, theta)` dual-Farkas LP certification.
    if prob.m_ineq >= 2
        && prob.n_red >= 1
        && prob.p_eff >= 1
        && prob.n_red + prob.p_eff <= 64
        && prob.m_ineq <= 4096
        && (outlier || prob.m_ineq >= 64)
        && Instant::now() < presolve_dl
    {
        total_dropped += presolve_certified_redundant_lp(
            prob,
            th_slice,
            cert_z_box.as_ref(),
            Some(presolve_dl),
            !outlier,
        );
    }

    total_dropped
}

/// Zero-trust sparse dual verifier on arbitrary support `(supp_rows, supp_y)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_sparse_dual_cert(
    n: usize,
    p: usize,
    b_target: f64,
    row_norm: f64,
    c_vec: &[f64],
    supp_rows: &[usize],
    supp_y: &[f64],
    lp_a: &[f64],
    lp_b: &[f64],
    lp_row_err: &[f64],
    z_bound: &[f64],
    supp_col: &mut Vec<f64>,
) -> bool {
    let d = n + p;
    if supp_rows.is_empty()
        || supp_rows.len() != supp_y.len()
        || c_vec.len() < d
        || z_bound.len() < n
        || !b_target.is_finite()
        || !row_norm.is_finite()
        || row_norm < 0.0
    {
        return false;
    }
    if supp_y.iter().any(|&y| !y.is_finite() || y < 0.0) {
        return false;
    }
    supp_col.resize(supp_rows.len(), 0.0);
    let th_tol = 1e-10 * row_norm;
    let (mut g_z_bound_term, mut g_theta_l1) = (0.0f64, 0.0f64);
    for j in 0..d {
        for (si, &r) in supp_rows.iter().enumerate() {
            supp_col[si] = lp_a[r * d + j];
        }
        let (dot, err) = neumaier_dot_with_err(supp_col, supp_y);
        let res = (dot + c_vec[j]).abs() + err + 0.5 * f64::EPSILON * (dot.abs() + c_vec[j].abs());
        if !dot.is_finite() || !res.is_finite() {
            return false;
        }
        if j < n {
            if z_bound[j].is_finite() {
                if z_bound[j] < 0.0 {
                    return false;
                }
                g_z_bound_term = fmadd(res, z_bound[j], g_z_bound_term);
            } else if res > 0.0 {
                return false;
            }
        } else if res > th_tol {
            return false;
        } else {
            g_theta_l1 += res;
        }
    }
    g_z_bound_term *= 1.0 + higham_gamma(n + 2);
    g_theta_l1 *= 1.0 + higham_gamma(p + 2);
    if !g_z_bound_term.is_finite() || !g_theta_l1.is_finite() {
        return false;
    }
    let mut r_err_sum = 0.0f64;
    for (si, &r) in supp_rows.iter().enumerate() {
        let re = lp_row_err[r];
        if !re.is_finite() || re < 0.0 {
            return false;
        }
        supp_col[si] = lp_b[r];
        r_err_sum = fmadd(supp_y[si], re, r_err_sum);
    }
    r_err_sum *= 1.0 + higham_gamma(supp_rows.len().max(d) + 2);
    if !r_err_sum.is_finite() {
        return false;
    }
    let (yb, yb_err) = neumaier_dot_with_err(supp_col, supp_y);
    let upper_viol = yb
        + yb_err
        + r_err_sum
        + g_theta_l1
        + g_z_bound_term
        + 8.0
            * f64::EPSILON
            * (yb.abs()
                + yb_err.abs()
                + r_err_sum
                + g_theta_l1
                + g_z_bound_term
                + b_target.abs()
                + 1.0)
        - b_target;
    upper_viol.is_finite() && upper_viol < -1e-6 * row_norm
}

/// Layer 3B: adaptive 12-probe early-stop + basis-cone batch `(z, theta)` dual-Farkas elimination.
fn presolve_certified_redundant_lp(
    prob: &mut NormalizedProblem<'_>,
    th_box: Option<(&[f64], &[f64])>,
    cert_z_box: Option<&(Vec<f64>, Vec<f64>, Vec<bool>)>,
    deadline: Option<Instant>,
    tight_probe_cap: bool,
) -> usize {
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return 0;
    }
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let d = n + p;
    if m < 2 || n < 1 || p < 1 || d > 64 || m > 4096 {
        return 0;
    }

    // Compute a reference interior point `z0` for slack ranking (unconstrained optimum if available, else box center or 0).
    let z0 = if let (Some(l_h), Some(u_shift_c)) = (prob.l_h.as_ref(), prob.u_shift_c.as_ref()) {
        let mut z = u_shift_c.to_vec();
        solve_upper_from_lower_t_in_place(l_h, n, &mut z);
        if z.iter().all(|v| v.is_finite()) {
            z
        } else {
            vec![0.0f64; n]
        }
    } else if let Some((ref lb, ref ub, _)) = cert_z_box {
        (0..n)
            .map(|j| {
                if lb[j].is_finite() && ub[j].is_finite() {
                    0.5 * (lb[j] + ub[j])
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec![0.0f64; n]
    };
    let th0: Vec<f64> = if let Some((tl, tu)) = th_box {
        (0..p).map(|t| 0.5 * (tl[t] + tu[t])).collect()
    } else {
        vec![0.0f64; p]
    };

    let (mut cands, mut row_norms, mut slacks0) =
        (Vec::with_capacity(m), vec![1.0f64; m], vec![0.0f64; m]);
    let mut z0_all_feas = (0..prob.k_th_norm).all(|kc| {
        neumaier_dot(&prob.a_th_norm[kc * p..(kc + 1) * p], &th0) <= prob.b_th_norm[kc] + 1e-10
    });
    for i in 0..m {
        let (a_row, bt_row) = (
            &prob.a_ineq[i * n..(i + 1) * n],
            &prob.b_th_ineq[i * p..(i + 1) * p],
        );
        let nrm = (a_row.iter().map(|v| v * v).sum::<f64>()
            + bt_row.iter().map(|v| v * v).sum::<f64>())
        .sqrt();
        row_norms[i] = nrm.max(1e-12);
        let rhs0 = prob.b_ineq[i] + neumaier_dot(bt_row, &th0);
        let slack0 = (rhs0 - neumaier_dot(a_row, &z0)) / row_norms[i];
        slacks0[i] = slack0;
        if !slack0.is_finite() || slack0 < -1e-10 {
            z0_all_feas = false;
        }
    }

    let mut known_active = vec![false; m];
    for i in 0..m {
        if z0_all_feas && slacks0[i] <= 1e-4 {
            known_active[i] = true;
        } else if slacks0[i].is_finite() && slacks0[i] > 1e-3 {
            cands.push((slacks0[i], i));
        }
    }
    if cands.is_empty() {
        return 0;
    }
    cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let (axis_rows, is_axis) = collect_axis_rows(prob, th_box);
    let mut asc_order: Vec<usize> = (0..m).collect();
    asc_order.sort_unstable_by(|&i, &j| slacks0[i].total_cmp(&slacks0[j]));
    let core_limit = (2 * d + 16).min(m);

    // Optional certified `z_bound` from Layer 0/1 (valid for any candidate `i` not in `cert_pinned`).
    let mut cert_z_valid = cert_z_box.is_some();
    let cert_z_abs: Vec<f64> = if let Some((ref lb, ref ub, _)) = cert_z_box {
        (0..n)
            .map(|j| {
                if lb[j].is_finite() && ub[j].is_finite() && lb[j] <= ub[j] {
                    lb[j].abs().max(ub[j].abs())
                } else {
                    f64::INFINITY
                }
            })
            .collect()
    } else {
        vec![f64::INFINITY; n]
    };
    let cert_z_pinned: Vec<bool> = if let Some((_, _, ref pin)) = cert_z_box {
        pin.clone()
    } else {
        vec![false; m]
    };

    let mut z_ub = vec![f64::INFINITY; n];
    let mut z_lb = vec![f64::NEG_INFINITY; n];
    let mut z_bound = vec![f64::INFINITY; n];

    let compute_z_bound_for = |target: usize,
                               kept: &[bool],
                               cert_valid: bool,
                               z_lb: &mut [f64],
                               z_ub: &mut [f64],
                               z_bound: &mut [f64]| {
        z_ub.fill(f64::INFINITY);
        z_lb.fill(f64::NEG_INFINITY);
        for &(r, j, is_ub, val) in &axis_rows {
            if r != target && kept[r] {
                if is_ub {
                    z_ub[j] = z_ub[j].min(val);
                } else {
                    z_lb[j] = z_lb[j].max(val);
                }
            }
        }
        let can_use_cert = cert_valid && !cert_z_pinned[target];
        for j in 0..n {
            let ax_b = if z_lb[j].is_finite() && z_ub[j].is_finite() && z_lb[j] <= z_ub[j] {
                z_lb[j].abs().max(z_ub[j].abs())
            } else {
                f64::INFINITY
            };
            z_bound[j] = if can_use_cert {
                ax_b.min(cert_z_abs[j])
            } else {
                ax_b
            };
        }
    };

    let th_lb_arr: Vec<f64> = th_box.map_or_else(|| vec![-1.0; p], |(tl, _)| tl.to_vec());
    let th_ub_arr: Vec<f64> = th_box.map_or_else(|| vec![1.0; p], |(_, tu)| tu.to_vec());

    // Shared LP matrix buffers (reused across candidates without rebuilding when `!in_lp[i]`).
    let mut lp_a: Vec<f64> = Vec::with_capacity((core_limit + prob.k_th_norm + 2 * p + 64) * d);
    let mut lp_b: Vec<f64> = Vec::with_capacity(core_limit + prob.k_th_norm + 2 * p + 64);
    let mut lp_row_err: Vec<f64> = Vec::with_capacity(core_limit + prob.k_th_norm + 2 * p + 64);
    let mut lp_src_row: Vec<usize> = Vec::with_capacity(core_limit + prob.k_th_norm + 2 * p + 64);
    let mut in_lp = vec![false; m];
    let mut lp_built = false;
    let mut lp_needs_rebuild = false;

    let build_shared_lp_matrix = |exclude: usize,
                                  kept: &[bool],
                                  lp_a: &mut Vec<f64>,
                                  lp_b: &mut Vec<f64>,
                                  lp_row_err: &mut Vec<f64>,
                                  lp_src_row: &mut Vec<usize>,
                                  in_lp: &mut [bool]| {
        lp_a.clear();
        lp_b.clear();
        lp_row_err.clear();
        lp_src_row.clear();
        in_lp.fill(false);
        let mut added_core = 0usize;
        for &k in &asc_order {
            if k == exclude || !kept[k] {
                continue;
            }
            if added_core < core_limit || is_axis[k] {
                lp_a.extend_from_slice(&prob.a_ineq[k * n..(k + 1) * n]);
                for t in 0..p {
                    lp_a.push(-prob.b_th_ineq[k * p + t]);
                }
                lp_b.push(prob.b_ineq[k]);
                lp_row_err.push(0.0);
                lp_src_row.push(k);
                in_lp[k] = true;
                added_core += 1;
            }
        }
        for kc in 0..prob.k_th_norm {
            lp_a.resize(lp_a.len() + n, 0.0);
            lp_a.extend_from_slice(&prob.a_th_norm[kc * p..(kc + 1) * p]);
            lp_b.push(prob.b_th_norm[kc]);
            let rerr = prob.b_th_norm_err.get(kc).copied().unwrap_or(f64::INFINITY);
            lp_row_err.push(if rerr.is_finite() && rerr >= 0.0 {
                rerr
            } else {
                f64::INFINITY
            });
            lp_src_row.push(usize::MAX);
        }
        for t in 0..p {
            let base = lp_a.len();
            lp_a.resize(base + d, 0.0);
            lp_a[base + n + t] = 1.0;
            lp_b.push(th_ub_arr[t]);
            lp_row_err.push(0.0);
            lp_src_row.push(usize::MAX);

            let base2 = lp_a.len();
            lp_a.resize(base2 + d, 0.0);
            lp_a[base2 + n + t] = -1.0;
            lp_b.push(-th_lb_arr[t]);
            lp_row_err.push(0.0);
            lp_src_row.push(usize::MAX);
        }
    };

    // Zero-trust sparse dual verifier on arbitrary support `(supp_rows, supp_y)`.
    let verify_sparse_dual = |target: usize,
                              c_vec: &[f64],
                              supp_rows: &[usize],
                              supp_y: &[f64],
                              lp_a: &[f64],
                              lp_b: &[f64],
                              lp_row_err: &[f64],
                              z_bound: &[f64],
                              supp_col: &mut Vec<f64>|
     -> bool {
        verify_sparse_dual_cert(
            n,
            p,
            prob.b_ineq[target],
            row_norms[target],
            c_vec,
            supp_rows,
            supp_y,
            lp_a,
            lp_b,
            lp_row_err,
            z_bound,
            supp_col,
        )
    };

    let mut lp = DualSimplexLp::empty();
    let mut c = vec![0.0f64; d];
    let mut c_k = vec![0.0f64; d];
    let mut rhs_k = vec![0.0f64; d];
    let mut y_b = vec![0.0f64; d];
    let mut lu_mat = vec![0.0f64; d * d];
    let mut lu_piv = vec![0usize; d];
    let mut cut_a = Vec::with_capacity(8 * d);
    let mut cut_b = Vec::with_capacity(8);
    let mut viol_cands = Vec::with_capacity(m);
    let mut supp_r = Vec::with_capacity(d + 4);
    let mut supp_y = Vec::with_capacity(d + 4);
    let mut supp_col = Vec::with_capacity(d + 4);
    let mut basis_src = Vec::with_capacity(d);

    let mut kept = vec![true; m];
    let mut n_dropped = 0usize;
    let mut consec_fail = 0usize;
    let mut probes_tested = 0usize;
    let probe_t0 = Instant::now();
    let probe_cap_dur = Duration::from_millis(2);

    for idx in 0..cands.len() {
        let (_, i) = cands[idx];
        if !kept[i] || known_active[i] {
            continue;
        }
        // Adaptive 12-probe (and 2 ms when `!has_bigm_outlier`) early-stop fuse!
        if n_dropped == 0
            && (probes_tested >= 12 || (tight_probe_cap && probe_t0.elapsed() >= probe_cap_dur))
        {
            break;
        }
        if consec_fail >= 8 || deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        probes_tested += 1;

        for j in 0..n {
            c[j] = -prob.a_ineq[i * n + j];
        }
        for t in 0..p {
            c[n + t] = prob.b_th_ineq[i * p + t];
        }

        if !lp_built
            || lp_needs_rebuild
            || in_lp[i]
            || lp_b.len() > core_limit + prob.k_th_norm + 2 * p + 256
        {
            build_shared_lp_matrix(
                i,
                &kept,
                &mut lp_a,
                &mut lp_b,
                &mut lp_row_err,
                &mut lp_src_row,
                &mut in_lp,
            );
            lp_built = true;
            lp_needs_rebuild = false;
        }

        lp.reset_in_place(d, &c, &lp_a, &lp_b);
        lp.set_deadline(deadline);
        let mut cert = lp.solve();
        let mut all_other_feas = false;
        for _round in 0..16 {
            if cert.status == LpStatus::IterationLimit
                || deadline.is_some_and(|dl| Instant::now() >= dl)
            {
                break;
            }
            if cert.status != LpStatus::Optimal || cert.x.len() != d {
                break;
            }
            if -cert.objective - prob.b_ineq[i] < -1e-6 * row_norms[i] {
                break;
            }
            viol_cands.clear();
            let (x_z, x_th) = (&cert.x[..n], &cert.x[n..d]);
            for k in 0..m {
                if k == i || !kept[k] || in_lp[k] {
                    continue;
                }
                let lhs = neumaier_dot(&prob.a_ineq[k * n..(k + 1) * n], x_z)
                    - neumaier_dot(&prob.b_th_ineq[k * p..(k + 1) * p], x_th);
                let v = lhs - prob.b_ineq[k];
                if v > 1e-9 * row_norms[k] {
                    viol_cands.push((v / row_norms[k], k));
                }
            }
            if viol_cands.is_empty() {
                all_other_feas = true;
                break;
            }
            viol_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            cut_a.clear();
            cut_b.clear();
            for &(_, k) in viol_cands.iter().take(8) {
                cut_a.extend_from_slice(&prob.a_ineq[k * n..(k + 1) * n]);
                for t in 0..p {
                    cut_a.push(-prob.b_th_ineq[k * p + t]);
                }
                cut_b.push(prob.b_ineq[k]);
                lp_a.extend_from_slice(&cut_a[cut_a.len() - d..]);
                lp_b.push(prob.b_ineq[k]);
                lp_row_err.push(0.0);
                lp_src_row.push(k);
                in_lp[k] = true;
            }
            lp.push_cut_rows(&cut_a, &cut_b);
            cert = lp.solve();
        }

        if cert.status == LpStatus::IterationLimit {
            break;
        }

        // Clarkson witness filter: if `cert.x` is feasible for ALL kept constraints (including `i`!),
        // any remaining candidate tight at `cert.x` cannot be strictly redundant.
        if all_other_feas && cert.status == LpStatus::Optimal && cert.x.len() == d {
            let (x_z, x_th) = (&cert.x[..n], &cert.x[n..d]);
            let lhs_i = neumaier_dot(&prob.a_ineq[i * n..(i + 1) * n], x_z)
                - neumaier_dot(&prob.b_th_ineq[i * p..(i + 1) * p], x_th);
            if lhs_i.is_finite() && lhs_i <= prob.b_ineq[i] + 1e-9 * row_norms[i] {
                for &(_, k) in &cands[idx + 1..] {
                    if !kept[k] || known_active[k] {
                        continue;
                    }
                    let lhs_k = neumaier_dot(&prob.a_ineq[k * n..(k + 1) * n], x_z)
                        - neumaier_dot(&prob.b_th_ineq[k * p..(k + 1) * p], x_th);
                    if lhs_k.is_finite() && prob.b_ineq[k] - lhs_k <= 1e-4 * row_norms[k] {
                        known_active[k] = true;
                    }
                }
            }
        }

        let certified = if cert.status == LpStatus::Optimal && cert.y.len() == lp_b.len() {
            supp_r.clear();
            supp_y.clear();
            let mut y_ok = true;
            for (r, &yr) in cert.y.iter().enumerate() {
                if !yr.is_finite() || yr < -1e-12 {
                    y_ok = false;
                    break;
                }
                if yr > 0.0 {
                    supp_r.push(r);
                    supp_y.push(yr);
                }
            }
            if y_ok && !supp_r.is_empty() {
                compute_z_bound_for(i, &kept, cert_z_valid, &mut z_lb, &mut z_ub, &mut z_bound);
                verify_sparse_dual(
                    i,
                    &c,
                    &supp_r,
                    &supp_y,
                    &lp_a,
                    &lp_b,
                    &lp_row_err,
                    &z_bound,
                    &mut supp_col,
                )
            } else {
                false
            }
        } else {
            false
        };

        if certified {
            kept[i] = false;
            n_dropped += 1;
            consec_fail = 0;
            if cert_z_pinned[i] {
                cert_z_valid = false;
            }
            if in_lp[i] {
                lp_needs_rebuild = true;
            }

            // Basis-cone 0-LP batch certification: factor optimal basis `B` (`B y_B = -c_k`) and sweep remaining candidates!
            if cert.basis_rows.len() == d
                && idx + 1 < cands.len()
                && cert.basis_rows.iter().all(|&r| {
                    r < lp_b.len() && (lp_src_row[r] == usize::MAX || kept[lp_src_row[r]])
                })
            {
                for (col, &r) in cert.basis_rows.iter().enumerate() {
                    for row_j in 0..d {
                        lu_mat[row_j * d + col] = lp_a[r * d + row_j];
                    }
                }
                if lu_factor_small(d, &mut lu_mat, &mut lu_piv) {
                    basis_src.clear();
                    for &r in &cert.basis_rows {
                        let s = lp_src_row[r];
                        if s != usize::MAX {
                            basis_src.push(s);
                        }
                    }
                    let mut misses = 0usize;
                    for (step, &(_, k)) in cands[idx + 1..].iter().enumerate() {
                        if (step & 63) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                            break;
                        }
                        if !kept[k] || known_active[k] || basis_src.contains(&k) {
                            continue;
                        }
                        for j in 0..n {
                            let a_kj = prob.a_ineq[k * n + j];
                            c_k[j] = -a_kj;
                            rhs_k[j] = a_kj;
                        }
                        for t in 0..p {
                            let bt_kt = prob.b_th_ineq[k * p + t];
                            c_k[n + t] = bt_kt;
                            rhs_k[n + t] = -bt_kt;
                        }
                        if !lu_solve_small(d, &lu_mat, &lu_piv, &rhs_k, &mut y_b)
                            || y_b.iter().any(|&v| !v.is_finite() || v < -1e-12)
                        {
                            misses += 1;
                            if misses >= 128 {
                                break;
                            }
                            continue;
                        }
                        supp_r.clear();
                        supp_y.clear();
                        for (s_idx, &yv) in y_b.iter().enumerate() {
                            if yv > 0.0 {
                                supp_r.push(cert.basis_rows[s_idx]);
                                supp_y.push(yv);
                            }
                        }
                        compute_z_bound_for(
                            k,
                            &kept,
                            cert_z_valid,
                            &mut z_lb,
                            &mut z_ub,
                            &mut z_bound,
                        );
                        if verify_sparse_dual(
                            k,
                            &c_k,
                            &supp_r,
                            &supp_y,
                            &lp_a,
                            &lp_b,
                            &lp_row_err,
                            &z_bound,
                            &mut supp_col,
                        ) {
                            kept[k] = false;
                            n_dropped += 1;
                            misses = 0;
                            if cert_z_pinned[k] {
                                cert_z_valid = false;
                            }
                            if in_lp[k] {
                                lp_needs_rebuild = true;
                            }
                        } else {
                            misses += 1;
                            if misses >= 128 {
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            consec_fail += 1;
        }
    }

    if n_dropped > 0 {
        compact_prob_ineq(prob, &kept, n_dropped);
    }
    n_dropped
}

// ===========================================================================
// 4. Certified Global Parameter Box (`KBox`) in Unwhitened `(z_orig, theta_norm)`
// ===========================================================================

/// Certified global parameter box `[lb, ub] \subseteq [-1, 1]^p` and unreachable unit-box wall flags (`p <= 32`).
#[derive(Copy, Clone, Debug)]
pub struct TightParamBox {
    pub p: usize,
    pub lb: [f64; 32],
    pub ub: [f64; 32],
    pub far_box: [bool; 64],
    pub any_tight: bool,
}

/// Fast `p`-dimensional certified parameter polytope bounding box from `a_th_norm * theta <= b_th_norm` and `[-1, 1]^p`.
fn compute_certified_polytope_theta_box(
    prob: &NormalizedProblem<'_>,
    deadline: Option<Instant>,
) -> Option<TightParamBox> {
    let p = prob.p_eff;
    if prob.k_th_norm == 0
        || !(1..=32).contains(&p)
        || prob.k_th_norm > 4096
        || deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return None;
    }

    let total_rows = prob.k_th_norm + 2 * p;
    let mut lp_a = Vec::with_capacity(total_rows * p);
    let mut lp_b = Vec::with_capacity(total_rows);
    let mut row_err = Vec::with_capacity(total_rows);

    for kc in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[kc * p..(kc + 1) * p];
        let bk = prob.b_th_norm[kc];
        if !bk.is_finite() || !row.iter().all(|v| v.is_finite()) {
            return None;
        }
        lp_a.extend_from_slice(row);
        lp_b.push(bk);
        let rerr = prob.b_th_norm_err.get(kc).copied().unwrap_or(f64::INFINITY);
        row_err.push(if rerr.is_finite() && rerr >= 0.0 {
            rerr.max(4e-15 * (1.0 + bk.abs()))
        } else {
            f64::INFINITY
        });
    }
    let box_row_start = lp_b.len();
    for j in 0..p {
        for sgn in [1.0f64, -1.0f64] {
            let base = lp_a.len();
            lp_a.resize(base + p, 0.0);
            lp_a[base + j] = sgn;
            lp_b.push(1.0);
            row_err.push(0.0);
        }
    }

    let mut lb = [-1.0f64; 32];
    let mut ub = [1.0f64; 32];
    let mut far_box = [false; 64];
    let mut any_tight = false;
    let mut lp = DualSimplexLp::empty();
    let mut c = vec![0.0f64; p];
    let mut supp_r = Vec::with_capacity(p + 4);
    let mut supp_y = Vec::with_capacity(p + 4);
    let mut supp_col = Vec::with_capacity(p + 4);

    for f in 0..(2 * p) {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        let j = f >> 1;
        let sgn = if (f & 1) == 0 { 1.0 } else { -1.0 };
        c.fill(0.0);
        c[j] = -sgn;
        lp.reset_in_place(p, &c, &lp_a, &lp_b);
        lp.set_deadline(deadline);
        let cert = lp.solve();
        if cert.status != LpStatus::Optimal || cert.y.len() != lp_b.len() {
            continue;
        }
        if -cert.objective >= 1.0 - 2e-7 {
            continue;
        }
        supp_r.clear();
        supp_y.clear();
        let mut y_ok = true;
        for (r, &yr) in cert.y.iter().enumerate() {
            if !yr.is_finite() || yr < -1e-12 {
                y_ok = false;
                break;
            }
            if yr > 0.0 {
                supp_r.push(r);
                supp_y.push(yr);
            }
        }
        if !y_ok || supp_r.is_empty() {
            continue;
        }
        supp_col.resize(supp_r.len(), 0.0);
        let mut col_ok = true;
        let mut err_bnd = 0.0f64;
        for col in 0..p {
            for (si, &r) in supp_r.iter().enumerate() {
                supp_col[si] = lp_a[r * p + col];
            }
            let (dot, err) = neumaier_dot_with_err(&supp_col, &supp_y);
            let res = (dot + c[col]).abs() + err + 0.5 * f64::EPSILON * (dot.abs() + c[col].abs());
            if !dot.is_finite() || !res.is_finite() || res > 1e-9 {
                col_ok = false;
                break;
            }
            err_bnd += res;
        }
        if !col_ok || !err_bnd.is_finite() {
            continue;
        }
        let mut yb_abs = 0.0f64;
        let mut r_err_sum = 0.0f64;
        for (si, &r) in supp_r.iter().enumerate() {
            let br = lp_b[r];
            let yr = supp_y[si];
            supp_col[si] = br;
            yb_abs += (br * yr).abs();
            r_err_sum = fmadd(yr, row_err[r], r_err_sum);
        }
        let (yb, yb_err) = neumaier_dot_with_err(&supp_col, &supp_y);
        let safe_ub = yb + yb_err + r_err_sum + err_bnd + 1e-12 * (1.0 + yb_abs + err_bnd);
        if !safe_ub.is_finite() {
            continue;
        }
        let padded = (safe_ub + 1e-7).min(1.0);
        if safe_ub < 1.0 - 1e-5 {
            far_box[f] = true;
            lp_b[box_row_start + f] = padded;
        }
        if padded < 1.0 - 1e-7 {
            any_tight = true;
            if (f & 1) == 0 {
                ub[j] = padded;
            } else {
                lb[j] = (-padded).max(-1.0);
            }
        }
    }

    if !any_tight || (0..p).any(|j| lb[j] > ub[j]) {
        return None;
    }
    Some(TightParamBox {
        p,
        lb,
        ub,
        far_box,
        any_tight,
    })
}

/// Compute certified global parameter bounds in unwhitened `(z_orig, theta_norm)` coordinates (`p <= 32`).
pub fn compute_certified_k_box(prob: &NormalizedProblem<'_>) -> Option<TightParamBox> {
    compute_certified_k_box_with_deadline(prob, None)
}

/// Deadline-aware certified global parameter box computation (`p <= 32`, `n + p <= 200`, `total_rows <= 4096`).
/// Uses cutting-plane iteration when `m_ineq > 128` while preserving exact dual-Farkas outer-box certification.
pub fn compute_certified_k_box_with_deadline(
    prob: &NormalizedProblem<'_>,
    deadline: Option<Instant>,
) -> Option<TightParamBox> {
    let (raw, n, p) = (prob.raw, prob.n_orig, prob.p_eff);
    let total_rows = 2 * raw.eq.len() + prob.m_ineq + prob.k_th_norm + 2 * p;
    if !(3..=32).contains(&p)
        || !matches!(
            prob.class,
            ProblemClass::StrictConvexQp
                | ProblemClass::PositiveSemidefiniteQp
                | ProblemClass::LinearProgram
        )
        || (prob.class == ProblemClass::StrictConvexQp && prob.cond_h > 1e10)
        || prob.n_red + p > 200
        || n + p > 200
        || total_rows > 4096
        || deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return None;
    }

    let d = n + p;
    // Internal sub-deadline guard for large `(d > 48 || m_ineq > 128)` so `KBox` never stalls fast solves
    // (100 ms in release; relaxed in unoptimized debug builds so debug tests do not spuriously truncate).
    let sub_dl = if d > 48 || prob.m_ineq > 128 {
        let cap_ms = if cfg!(debug_assertions) { 2000 } else { 100 };
        let cap = Instant::now() + Duration::from_millis(cap_ms);
        Some(deadline.map_or(cap, |dl| dl.min(cap)))
    } else {
        deadline
    };

    let mut lb = [-1.0f64; 32];
    let mut ub = [1.0f64; 32];
    let mut far_box = [false; 64];
    let mut any_tight = false;

    // 1) Fast `p`-dim `a_th_norm * theta <= b_th_norm` pre-box tightening when `k_th_norm > 0`.
    if prob.k_th_norm > 0 {
        if let Some(tb) = compute_certified_polytope_theta_box(prob, sub_dl) {
            lb = tb.lb;
            ub = tb.ub;
            far_box = tb.far_box;
            any_tight = tb.any_tight;
        }
    }

    let push_orig_row_into = |orig_r: usize,
                              sgn: f64,
                              dst_a: &mut Vec<f64>,
                              dst_b: &mut Vec<f64>,
                              dst_err: &mut Vec<f64>|
     -> bool {
        let bth_row = &raw.b_th[orig_r * raw.p..(orig_r + 1) * raw.p];
        let (bt_hi, bt_lo) = eft_dot(bth_row, &prob.theta_center);
        let (s_hi, s_lo) = two_sum(raw.b[orig_r], bt_hi);
        let b_c = sgn * (s_hi + (s_lo + bt_lo));
        if !b_c.is_finite() {
            return false;
        }
        let bt_center_abs: f64 = bth_row
            .iter()
            .zip(&prob.theta_center)
            .map(|(&a, &b)| (a * b).abs())
            .sum();
        for col in 0..n {
            dst_a.push(sgn * raw.a[orig_r * n + col]);
        }
        let mut bth_scaled_l1 = 0.0f64;
        for &oj in &prob.free_param_indices {
            let v = -sgn * (bth_row[oj] * prob.theta_scale[oj]);
            bth_scaled_l1 += v.abs();
            dst_a.push(v);
        }
        dst_b.push(b_c);
        dst_err.push(
            2.0 * f64::EPSILON * (raw.b[orig_r].abs() + bt_center_abs + (p as f64) * bth_scaled_l1),
        );
        true
    };

    // Build all original inequality rows once (used for FBBT `z_bound` + direct or cutting-plane LP).
    let m_ineq = prob.m_ineq;
    let mut ineq_a = Vec::with_capacity(m_ineq * d);
    let mut ineq_b = Vec::with_capacity(m_ineq);
    let mut ineq_err = Vec::with_capacity(m_ineq);
    for &orig_r in &prob.ineq_orig_indices {
        if !push_orig_row_into(orig_r, 1.0, &mut ineq_a, &mut ineq_b, &mut ineq_err) {
            return None;
        }
    }

    // Build prefix working LP rows: equalities + `k_th_norm` + `2*p` box rows (fixed `box_row_start`!).
    let use_cuts = m_ineq > 128;
    let init_cap = if use_cuts {
        2 * raw.eq.len() + prob.k_th_norm + 2 * p + (2 * d + 64).min(m_ineq)
    } else {
        total_rows
    };
    let mut lp_a = Vec::with_capacity(init_cap * d);
    let mut lp_b = Vec::with_capacity(init_cap);
    let mut row_err = Vec::with_capacity(init_cap);

    for &eq_u32 in raw.eq {
        let eq_r = eq_u32 as usize;
        if !push_orig_row_into(eq_r, 1.0, &mut lp_a, &mut lp_b, &mut row_err)
            || !push_orig_row_into(eq_r, -1.0, &mut lp_a, &mut lp_b, &mut row_err)
        {
            return None;
        }
    }
    let eq_row_end = lp_b.len();
    for kc in 0..prob.k_th_norm {
        lp_a.resize(lp_a.len() + n, 0.0);
        lp_a.extend_from_slice(&prob.a_th_norm[kc * p..(kc + 1) * p]);
        let bk = prob.b_th_norm[kc];
        lp_b.push(bk);
        let rerr = prob.b_th_norm_err.get(kc).copied().unwrap_or(f64::INFINITY);
        row_err.push(if rerr.is_finite() && rerr >= 0.0 {
            rerr.max(4e-15 * (1.0 + bk.abs()))
        } else {
            f64::INFINITY
        });
    }
    let box_row_start = lp_b.len();
    for j in 0..p {
        let base = lp_a.len();
        lp_a.resize(base + d, 0.0);
        lp_a[base + n + j] = 1.0;
        lp_b.push(ub[j]);
        row_err.push(0.0);

        let base2 = lp_a.len();
        lp_a.resize(base2 + d, 0.0);
        lp_a[base2 + n + j] = -1.0;
        lp_b.push(-lb[j]);
        row_err.push(0.0);
    }

    // 2) Fast 0-LP `z_orig` FBBT across ALL equalities & inequalities to certify `z_bound` without extra LPs!
    let mut z_bound = vec![f64::INFINITY; n];
    let mut ineq_is_axis = vec![false; m_ineq];
    let mut ineq_bmax_hat = vec![f64::INFINITY; m_ineq];
    let mut ineq_row_nrm = vec![1.0f64; m_ineq];

    if n == 0 {
        for i in 0..m_ineq {
            let mut tn2 = 0.0f64;
            for t in 0..p {
                let v = ineq_a[i * d + t];
                tn2 = fmadd(v, v, tn2);
            }
            ineq_row_nrm[i] = tn2.sqrt().max(1e-12);
        }
    } else {
        let n_all_z = eq_row_end + m_ineq;
        let mut z_a_all = Vec::with_capacity(n_all_z * n);
        let mut z_bmax_all = Vec::with_capacity(n_all_z);
        let mut z_bmin_all = Vec::with_capacity(n_all_z);
        let mut z_nrm_all = Vec::with_capacity(n_all_z);
        let mut bt_tmp = vec![0.0f64; p];

        for r in 0..eq_row_end {
            z_a_all.extend_from_slice(&lp_a[r * d..r * d + n]);
            for t in 0..p {
                bt_tmp[t] = -lp_a[r * d + n + t];
            }
            let (bmin, bmax, _) =
                row_rhs_bounds(lp_b[r], &bt_tmp, Some((&lb[..p], &ub[..p])), row_err[r]);
            z_bmin_all.push(bmin);
            z_bmax_all.push(bmax);
            z_nrm_all.push(1.0);
        }
        for i in 0..m_ineq {
            let z_part = &ineq_a[i * d..i * d + n];
            z_a_all.extend_from_slice(z_part);
            let mut nnz = 0usize;
            let mut zn2 = 0.0f64;
            for &v in z_part {
                if v != 0.0 {
                    nnz += 1;
                    zn2 = fmadd(v, v, zn2);
                }
            }
            if nnz == 1 {
                ineq_is_axis[i] = true;
            }
            let mut tn2 = 0.0f64;
            for t in 0..p {
                let v = -ineq_a[i * d + n + t];
                bt_tmp[t] = v;
                tn2 = fmadd(v, v, tn2);
            }
            ineq_row_nrm[i] = (zn2 + tn2).sqrt().max(1e-12);
            let (bmin, bmax, _) =
                row_rhs_bounds(ineq_b[i], &bt_tmp, Some((&lb[..p], &ub[..p])), ineq_err[i]);
            z_bmin_all.push(bmin);
            z_bmax_all.push(bmax);
            z_nrm_all.push(1.0);
            let z_nrm = zn2.sqrt();
            if z_nrm.is_finite() && z_nrm > 1e-30 && bmax.is_finite() {
                ineq_bmax_hat[i] = bmax / z_nrm;
            }
        }

        // Run 4-round FBBT solely to certify `z_bound` (all rows kept as fixed prefix!).
        if let (_, _, Some((flb, fub, _))) = fbbt_propagate_and_screen(
            n,
            0,
            n_all_z,
            &z_a_all,
            &z_bmin_all,
            &z_bmax_all,
            &z_nrm_all,
        ) {
            for col in 0..n {
                if flb[col].is_finite() && fub[col].is_finite() && flb[col] <= fub[col] {
                    z_bound[col] = flb[col].abs().max(fub[col].abs());
                }
            }
        }
    }

    // 3) Populate inequality rows into working LP (all rows if `m_ineq <= 128`, else axis + tightest `2 * d` for cuts).
    let mut in_work = vec![false; m_ineq];
    if !use_cuts {
        lp_a.extend_from_slice(&ineq_a);
        lp_b.extend_from_slice(&ineq_b);
        row_err.extend_from_slice(&ineq_err);
        in_work.fill(true);
    } else {
        let mut order: Vec<usize> = (0..m_ineq).collect();
        order.sort_unstable_by(|&a, &b| ineq_bmax_hat[a].total_cmp(&ineq_bmax_hat[b]));
        let mut added_non_axis = 0usize;
        let non_axis_cap = 2 * d;
        for &i in &order {
            if ineq_is_axis[i] || added_non_axis < non_axis_cap {
                lp_a.extend_from_slice(&ineq_a[i * d..(i + 1) * d]);
                lp_b.push(ineq_b[i]);
                row_err.push(ineq_err[i]);
                in_work[i] = true;
                if !ineq_is_axis[i] {
                    added_non_axis += 1;
                }
            }
        }
    }

    let mut lp = DualSimplexLp::empty();
    let mut c = vec![0.0f64; d];
    let mut supp_r = Vec::with_capacity(d + 4);
    let mut supp_y = Vec::with_capacity(d + 4);
    let mut supp_col = Vec::with_capacity(d + 4);

    // 4) Optional `2 * n` Neumann contraction `z_bound` fallback when `n <= 24` and some `z_bound` is infinite.
    if n > 0 && n <= 24 && (0..n).any(|col| !z_bound[col].is_finite()) {
        let art_start = lp_b.len();
        for col in 0..n {
            for sgn in [1.0f64, -1.0f64] {
                let base = lp_a.len();
                lp_a.resize(base + d, 0.0);
                lp_a[base + col] = sgn;
                lp_b.push(1.0e6);
                row_err.push(0.0);
            }
        }
        let mut max_beta = 0.0f64;
        let mut max_eps = 0.0f64;
        let mut all_bounded = true;
        for dir in 0..(2 * n) {
            if sub_dl.is_some_and(|dl| Instant::now() >= dl) {
                all_bounded = false;
                break;
            }
            let col_t = dir >> 1;
            let sgn = if (dir & 1) == 0 { 1.0 } else { -1.0 };
            c.fill(0.0);
            c[col_t] = -sgn;
            lp.reset_in_place(d, &c, &lp_a, &lp_b);
            lp.set_deadline(sub_dl);
            let cert = lp.solve();
            if cert.status != LpStatus::Optimal || cert.y.len() != lp_b.len() {
                all_bounded = false;
                break;
            }
            supp_r.clear();
            supp_y.clear();
            let mut y_ok = true;
            for (r, &yr) in cert.y.iter().enumerate() {
                if !yr.is_finite() || (r >= art_start && yr > 1e-14) {
                    y_ok = false;
                    break;
                }
                if r < art_start && yr > 0.0 {
                    supp_r.push(r);
                    supp_y.push(yr);
                }
            }
            if !y_ok || supp_r.is_empty() {
                all_bounded = false;
                break;
            }
            supp_col.resize(supp_r.len(), 0.0);
            let mut eps_dir = 0.0f64;
            let mut th_err = 0.0f64;
            let mut dir_ok = true;
            for col in 0..d {
                for (si, &r) in supp_r.iter().enumerate() {
                    supp_col[si] = lp_a[r * d + col];
                }
                let (dot, err) = neumaier_dot_with_err(&supp_col, &supp_y);
                let res =
                    (dot + c[col]).abs() + err + 0.5 * f64::EPSILON * (dot.abs() + c[col].abs());
                if !dot.is_finite() || !res.is_finite() {
                    dir_ok = false;
                    break;
                }
                if col < n {
                    eps_dir += res;
                } else if res > 1e-6 {
                    dir_ok = false;
                    break;
                } else {
                    th_err += res;
                }
            }
            eps_dir *= 1.0 + 1e-12;
            if !dir_ok || !eps_dir.is_finite() || eps_dir >= 0.5 {
                all_bounded = false;
                break;
            }
            let mut yb_abs = 0.0f64;
            let mut r_err_sum = 0.0f64;
            for (si, &r) in supp_r.iter().enumerate() {
                let br = lp_b[r];
                let yr = supp_y[si];
                supp_col[si] = br;
                yb_abs += (br * yr).abs();
                r_err_sum = fmadd(yr, row_err[r], r_err_sum);
            }
            let (yb, yb_err) = neumaier_dot_with_err(&supp_col, &supp_y);
            let beta_dir =
                (yb + yb_err + r_err_sum + th_err + 1e-12 * (1.0 + yb_abs + th_err)).max(0.0);
            if !beta_dir.is_finite() {
                all_bounded = false;
                break;
            }
            max_beta = max_beta.max(beta_dir);
            max_eps = max_eps.max(eps_dir);
        }
        lp_a.truncate(art_start * d);
        lp_b.truncate(art_start);
        row_err.truncate(art_start);
        if all_bounded && max_eps < 0.5 {
            let z_inf = (max_beta / (1.0 - max_eps)) * (1.0 + 1e-12);
            if z_inf.is_finite() && z_inf >= 0.0 {
                for col in 0..n {
                    z_bound[col] = z_bound[col].min(z_inf);
                }
            }
        }
    }

    // 5) Solve `2 * p` directions `max ±theta_j` (with cutting-plane refinement when `m_ineq > 128`).
    let mut viol_cands: Vec<(f64, usize)> = Vec::new();
    let mut cut_a: Vec<f64> = Vec::new();
    let mut cut_b: Vec<f64> = Vec::new();

    for f in 0..(2 * p) {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return None;
        }
        if sub_dl.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        let j = f >> 1;
        let sgn = if (f & 1) == 0 { 1.0 } else { -1.0 };
        c.fill(0.0);
        c[n + j] = -sgn;
        lp.reset_in_place(d, &c, &lp_a, &lp_b);
        lp.set_deadline(sub_dl);
        let mut cert = lp.solve();

        if use_cuts {
            for _round in 0..8 {
                if cert.status != LpStatus::Optimal
                    || cert.x.len() != d
                    || sub_dl.is_some_and(|dl| Instant::now() >= dl)
                {
                    break;
                }
                viol_cands.clear();
                for k in 0..m_ineq {
                    if in_work[k] {
                        continue;
                    }
                    let lhs = neumaier_dot(&ineq_a[k * d..(k + 1) * d], &cert.x);
                    let v = lhs - ineq_b[k];
                    if v > 1e-8 * ineq_row_nrm[k] {
                        viol_cands.push((v / ineq_row_nrm[k], k));
                    }
                }
                if viol_cands.is_empty() {
                    break;
                }
                viol_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                cut_a.clear();
                cut_b.clear();
                for &(_, k) in viol_cands.iter().take(16) {
                    let row_slice = &ineq_a[k * d..(k + 1) * d];
                    cut_a.extend_from_slice(row_slice);
                    cut_b.push(ineq_b[k]);
                    lp_a.extend_from_slice(row_slice);
                    lp_b.push(ineq_b[k]);
                    row_err.push(ineq_err[k]);
                    in_work[k] = true;
                }
                lp.push_cut_rows(&cut_a, &cut_b);
                cert = lp.solve();
            }
        }

        if cert.status != LpStatus::Optimal || cert.y.len() != lp_b.len() {
            continue;
        }
        let cur_bound = if (f & 1) == 0 { ub[j] } else { -lb[j] };
        if -cert.objective >= cur_bound - 2e-7 {
            continue;
        }

        supp_r.clear();
        supp_y.clear();
        let mut y_ok = true;
        for (r, &yr) in cert.y.iter().enumerate() {
            if !yr.is_finite() || yr < -1e-12 {
                y_ok = false;
                break;
            }
            if yr > 0.0 {
                supp_r.push(r);
                supp_y.push(yr);
            }
        }
        if !y_ok || supp_r.is_empty() {
            continue;
        }

        supp_col.resize(supp_r.len(), 0.0);
        let mut col_ok = true;
        let mut err_bnd = 0.0f64;
        for col in 0..d {
            for (si, &r) in supp_r.iter().enumerate() {
                supp_col[si] = lp_a[r * d + col];
            }
            let (dot, err) = neumaier_dot_with_err(&supp_col, &supp_y);
            let res = (dot + c[col]).abs() + err + 0.5 * f64::EPSILON * (dot.abs() + c[col].abs());
            if !dot.is_finite() || !res.is_finite() {
                col_ok = false;
                break;
            }
            if col < n {
                if res == 0.0 {
                    continue;
                } else if z_bound[col].is_finite() {
                    err_bnd = fmadd(res, z_bound[col], err_bnd);
                } else {
                    col_ok = false;
                    break;
                }
            } else if res > 1e-9 {
                col_ok = false;
                break;
            } else {
                err_bnd += res;
            }
        }
        if !col_ok || !err_bnd.is_finite() {
            continue;
        }

        let mut yb_abs = 0.0f64;
        let mut r_err_sum = 0.0f64;
        for (si, &r) in supp_r.iter().enumerate() {
            let br = lp_b[r];
            let yr = supp_y[si];
            supp_col[si] = br;
            yb_abs += (br * yr).abs();
            r_err_sum = fmadd(yr, row_err[r], r_err_sum);
        }
        let (yb, yb_err) = neumaier_dot_with_err(&supp_col, &supp_y);
        let safe_ub = yb + yb_err + r_err_sum + err_bnd + 1e-12 * (1.0 + yb_abs + err_bnd);
        if !safe_ub.is_finite() {
            continue;
        }

        let padded = (safe_ub + 1e-7).min(cur_bound);
        if safe_ub < 1.0 - 1e-5 {
            far_box[f] = true;
            lp_b[box_row_start + f] = padded;
        }
        if padded < 1.0 - 1e-7 && padded < cur_bound - 1e-9 {
            any_tight = true;
            if (f & 1) == 0 {
                ub[j] = padded;
            } else {
                lb[j] = (-padded).max(-1.0);
            }
        }
    }

    if !any_tight || (0..p).any(|j| lb[j] > ub[j]) {
        return None;
    }
    Some(TightParamBox {
        p,
        lb,
        ub,
        far_box,
        any_tight,
    })
}
