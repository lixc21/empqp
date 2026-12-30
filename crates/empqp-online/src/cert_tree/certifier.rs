//! Sound offline linear complexity certifier (Arnström exact parametric DAQP certification)
//! for [`super::tree::ShallowHybridTree`].
//!
//! # Mathematical Soundness Guarantees
//! 1. **Zero false pruning**: No branch is ever pruned on `StackLpOutcome::DualUnbounded` or
//!    unverified simplex status alone. Every prune is backed either by strict outward-rounded
//!    `O(p)` box interval arithmetic or by an independently verified outward-rounded Farkas
//!    certificate (`verify_farkas_terms`) evaluated on the original unscaled inequalities.
//! 2. **Dynamic error envelopes**: Every affine multiplier `lam_cur[r](theta)`, pending multiplier
//!    `lam_pending(theta)`, slack `s_j(theta)`, blocking ratio `w_r(theta)`, and full step
//!    `t_full(theta)` carries a conservative propagated `f64` error moat `(e_lam, e_s)`.
//! 3. **Exact isomorphism with [`super::ldlt_daqp::solve_from_prefactored`]**: Mirrors Phase 0
//!    dual repair, Phase 1 inactive scan, `(pending_add, lam_pending)` partial/exchange updates,
//!    degenerate pending-reset checks, and full-step re-solves, retaining both sides of every
//!    tie/borderline and failing closed on non-finite or unblocked dependent edges.

#![forbid(unsafe_code)]

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::eft_affine_sub;
use empqp_core::lp::{DualSimplexLp, LpStatus, StackDualSimplex64, StackLpOutcome, STACK_LP_MAX_D};
use empqp_core::types::MpqpRaw;

use crate::index::preprocess::SchurQpCore;

use super::eval_ru_with_inf;
use super::ldlt_daqp::{
    solve_from_prefactored_with_cert_ws, verify_primal_infeasible_dependent_step, DaqpSolveOutcome,
    PreFactoredLdlt, StackLdltState, BLOCKING_DIR_TOL, CERT_MAX_K, CERT_PIVOT_DIAG_TOL,
    CERT_ZERO_TOL,
};

/// Machine unit roundoff `u = 2^-53` (`0.5 * f64::EPSILON`).
const UNIT_ROUND: f64 = 0.5 * f64::EPSILON;

/// Strict subnormal underflow moat (`4 * f64::MIN_POSITIVE ~= 8.9e-308`), replacing ad-hoc `1e-13`
/// / `1e-14` noise floors while rigorously covering IEEE-754 gradual underflow.
const SUBNORMAL_MOAT: f64 = 4.0 * f64::MIN_POSITIVE;

/// Maximum `StackDualSimplex64` iterations per feasibility query before falling back.
const STACK_LP_MAX_ITERS: usize = 256;

/// Maximum `DualSimplexLp` iterations when falling back after `StackDualSimplex64`
/// on small-dimension polytopes (`d <= STACK_LP_MAX_D`).
const STACK_FALLBACK_LP_MAX_ITERS: usize = 512;

/// Maximum `DualSimplexLp` iterations per fallback feasibility query (`d > STACK_LP_MAX_D`).
const FALLBACK_LP_MAX_ITERS: usize = 2_000;

/// Select conservative `DualSimplexLp` fallback iteration cap by LP dimension `d`.
#[inline]
fn fallback_lp_max_iters(d: usize) -> usize {
    if d <= STACK_LP_MAX_D {
        STACK_FALLBACK_LP_MAX_ITERS
    } else {
        FALLBACK_LP_MAX_ITERS
    }
}

/// Conservative Higham constant strictly upper-bounding `k * u / (1 - k * u)`.
/// Returns `None` (fail-closed) when `k * u >= 0.01`.
#[inline]
pub(crate) fn gamma_safe(k: usize) -> Option<f64> {
    let ku = (k as f64) * UNIT_ROUND;
    if !(ku.is_finite() && ku < 0.01) {
        return None;
    }
    let g = 1.02 * ku / (1.0 - ku);
    g.is_finite().then_some(g)
}

/// Parameter-space polytope `P = { theta in R^p : lo <= theta <= hi, A theta <= b }`.
#[derive(Clone, Debug)]
pub struct ParamPolytope {
    pub p: usize,
    /// Sound coordinate lower bounds `lo[j] <= theta[j]`.
    pub lo: Vec<f64>,
    /// Sound coordinate upper bounds `theta[j] <= hi[j]`.
    pub hi: Vec<f64>,
    /// Row-major cut normals (`n_cuts * p`) for `a_i^T theta <= b_i`.
    pub a_rows: Vec<f64>,
    /// Cut right-hand sides (`n_cuts`).
    pub b_rhs: Vec<f64>,
}

impl ParamPolytope {
    /// Construct the root parameter domain `Theta = [thmin, thmax] cap { A_th^T theta <= b_th }`.
    pub fn from_raw(raw: &MpqpRaw) -> Result<Self, String> {
        let p = raw.p;
        if p == 0 || raw.thmin.len() != p || raw.thmax.len() != p {
            return Err(format!("invalid parameter box dimensions for p={p}"));
        }
        for j in 0..p {
            if !(raw.thmin[j].is_finite() && raw.thmax[j].is_finite()) {
                return Err(format!("non-finite parameter box bound at dim {j}"));
            }
            if raw.thmin[j] > raw.thmax[j] {
                return Err(format!(
                    "empty parameter box at dim {j}: {} > {}",
                    raw.thmin[j], raw.thmax[j]
                ));
            }
        }
        let k_th = raw.k_th;
        if raw.ath.len() != p.saturating_mul(k_th) || raw.bth.len() != k_th {
            return Err("inconsistent A_th / b_th dimensions".to_string());
        }
        let mut a_rows = Vec::with_capacity(k_th * p);
        let mut b_rhs = Vec::with_capacity(k_th);
        for c in 0..k_th {
            let mut row_norm2 = 0.0f64;
            let start = a_rows.len();
            for j in 0..p {
                let v = raw.ath[j * k_th + c];
                if !v.is_finite() {
                    return Err(format!("non-finite A_th entry at ({j}, {c})"));
                }
                a_rows.push(v);
                row_norm2 = fmadd(v, v, row_norm2);
            }
            let bv = raw.bth[c];
            if !bv.is_finite() {
                return Err(format!("non-finite b_th[{c}]"));
            }
            if row_norm2 == 0.0 {
                a_rows.truncate(start);
                if bv < 0.0 {
                    return Err(format!("infeasible constant domain cut 0 <= {bv}"));
                }
            } else {
                b_rhs.push(bv);
            }
        }
        Ok(Self {
            p,
            lo: raw.thmin.clone(),
            hi: raw.thmax.clone(),
            a_rows,
            b_rhs,
        })
    }

    #[inline]
    pub fn num_cuts(&self) -> usize {
        self.b_rhs.len()
    }

    /// Coordinate-wise maximum absolute value `max(|lo[j]|, |hi[j]|)`.
    pub fn th_abs_max(&self) -> Vec<f64> {
        (0..self.p)
            .map(|j| self.lo[j].abs().max(self.hi[j].abs()))
            .collect()
    }

    /// Midpoint of the outer bounding box `[lo, hi]`.
    pub fn box_center(&self) -> Vec<f64> {
        (0..self.p)
            .map(|j| 0.5 * self.lo[j] + 0.5 * self.hi[j])
            .collect()
    }

    /// Append a linear cut `a^T theta <= b` if it is not already redundant on `[lo, hi]`.
    pub fn push_cut_if_nonredundant(&mut self, a: &[f64], b: f64) {
        debug_assert_eq!(a.len(), self.p);
        if !b.is_finite() || !a.iter().all(|v| v.is_finite()) {
            return;
        }
        if let Some(ub) = box_affine_upper_bound(a, &self.lo, &self.hi) {
            if ub <= b {
                return;
            }
        }
        self.a_rows.extend_from_slice(a);
        self.b_rhs.push(b);
    }

    /// Split into sound left/right children along `theta[axis] <= thresh` vs `theta[axis] >= thresh`.
    /// Returns `None` if `axis >= p` or `thresh` lies strictly outside `[lo[axis], hi[axis]]`.
    pub fn split_axis(&self, axis: usize, thresh: f64) -> Option<(Self, Self)> {
        if axis >= self.p || !thresh.is_finite() {
            return None;
        }
        if thresh <= self.lo[axis] || thresh >= self.hi[axis] {
            return None;
        }
        let mut left = self.clone();
        left.hi[axis] = thresh;
        let mut right = self.clone();
        right.lo[axis] = thresh;
        if !self.b_rhs.is_empty() {
            left.tighten_box_fbbt_outward();
            left.prune_box_redundant_cuts();
            right.tighten_box_fbbt_outward();
            right.prune_box_redundant_cuts();
        }
        Some((left, right))
    }

    /// Delete every stored linear cut `a_i^T theta <= b_i` that is strictly redundant over the
    /// current outer bounding box `[self.lo, self.hi]` (i.e., `box_affine_upper_bound <= b_i`).
    pub(crate) fn prune_box_redundant_cuts(&mut self) {
        let p = self.p;
        let n_cuts = self.b_rhs.len();
        if p == 0 || n_cuts == 0 {
            return;
        }
        for j in 0..p {
            if !(self.lo[j].is_finite() && self.hi[j].is_finite()) || self.lo[j] > self.hi[j] {
                return;
            }
        }
        let mut write = 0usize;
        for read in 0..n_cuts {
            let b = self.b_rhs[read];
            let src = read * p;
            let keep = if !b.is_finite() {
                true
            } else if let Some(ub) =
                box_affine_upper_bound(&self.a_rows[src..src + p], &self.lo, &self.hi)
            {
                ub > b
            } else {
                true
            };
            if keep {
                if write != read {
                    let dst = write * p;
                    self.a_rows.copy_within(src..src + p, dst);
                    self.b_rhs[write] = b;
                }
                write += 1;
            }
        }
        if write < n_cuts {
            self.a_rows.truncate(write * p);
            self.b_rhs.truncate(write);
        }
    }

    /// One pass of rigorous outward-rounded feasibility-based bound tightening (FBBT),
    /// shrinking `self.lo` / `self.hi` using all stored cuts `a_i^T theta <= b_i`.
    /// Returns `true` iff at least one coordinate bound strictly tightened.
    pub(crate) fn tighten_box_fbbt_outward(&mut self) -> bool {
        let p = self.p;
        let n_cuts = self.b_rhs.len();
        if p == 0 || n_cuts == 0 {
            return false;
        }
        for j in 0..p {
            if !(self.lo[j].is_finite() && self.hi[j].is_finite()) || self.lo[j] > self.hi[j] {
                return false;
            }
        }
        let Some(g) = gamma_safe(p + 8) else {
            return false;
        };
        let mut changed = false;

        for h in 0..n_cuts {
            let b = self.b_rhs[h];
            if !b.is_finite() {
                continue;
            }
            let row = &self.a_rows[h * p..(h + 1) * p];
            let mut row_inf = 0.0f64;
            let mut min_act = 0.0f64;
            let mut abs_act = 0.0f64;
            let mut ok = true;
            for k in 0..p {
                let ak = row[k];
                if !ak.is_finite() {
                    ok = false;
                    break;
                }
                let a_abs = ak.abs();
                if a_abs > row_inf {
                    row_inf = a_abs;
                }
                if ak == 0.0 {
                    continue;
                }
                let xk = if ak > 0.0 { self.lo[k] } else { self.hi[k] };
                if !xk.is_finite() {
                    ok = false;
                    break;
                }
                let prod = ak * xk;
                if !prod.is_finite() {
                    ok = false;
                    break;
                }
                min_act += prod;
                abs_act += prod.abs();
            }
            if !(ok && row_inf > 0.0 && min_act.is_finite() && abs_act.is_finite()) {
                continue;
            }
            let tiny_a = 1e-30 * row_inf;
            for j in 0..p {
                let aj = row[j];
                if aj.abs() <= tiny_a {
                    continue;
                }
                let xj = if aj > 0.0 { self.lo[j] } else { self.hi[j] };
                let term_j = aj * xj;
                let rem_raw = min_act - term_j;
                let num_raw = b - rem_raw;
                if !(rem_raw.is_finite() && num_raw.is_finite()) {
                    continue;
                }
                let num_err = g * (abs_act + b.abs() + num_raw.abs()) + 1e-300;
                let num_hi = num_raw + num_err;
                if !num_hi.is_finite() {
                    continue;
                }
                let q = num_hi / aj;
                if !q.is_finite() {
                    continue;
                }
                let q_pad = 4.0 * UNIT_ROUND * q.abs() + 1e-300;
                if aj > 0.0 {
                    let new_hi = q + q_pad;
                    if new_hi.is_finite() && new_hi < self.hi[j] {
                        let span = (self.hi[j] - self.lo[j]).max(0.0);
                        if self.hi[j] - new_hi > 1e-6 * span || new_hi < self.lo[j] {
                            changed = true;
                        }
                        self.hi[j] = new_hi;
                        if self.hi[j] < self.lo[j] {
                            return true;
                        }
                    }
                } else {
                    let new_lo = q - q_pad;
                    if new_lo.is_finite() && new_lo > self.lo[j] {
                        let span = (self.hi[j] - self.lo[j]).max(0.0);
                        if new_lo - self.lo[j] > 1e-6 * span || new_lo > self.hi[j] {
                            changed = true;
                        }
                        self.lo[j] = new_lo;
                        if self.lo[j] > self.hi[j] {
                            return true;
                        }
                    }
                }
            }
        }
        changed
    }

    /// Split into sound left/right children along oblique hyperplane `a^T theta <= b`, expanding
    /// BOTH halfspaces outward by the rigorous dot-product rounding bound
    /// `eps_split = gamma_{p+2} * (|b| + sum_j |a_j| * max(|lo_j|, |hi_j|))` so online
    /// `locate_leaf` rounding drift can never escape the certified child polytopes, followed by
    /// one outward-rounded FBBT pass tightening each child's bounding box `[lo, hi]`.
    pub fn split_oblique_outward(&self, a: &[f64], b: f64) -> Option<(Self, Self)> {
        if a.len() != self.p || !b.is_finite() || !a.iter().all(|v| v.is_finite()) {
            return None;
        }
        let g = gamma_safe(self.p + 4)?;
        let mut abs_dot_ub = b.abs();
        let mut norm2 = 0.0f64;
        for j in 0..self.p {
            let aj = a[j];
            norm2 = fmadd(aj, aj, norm2);
            let th_j = self.lo[j].abs().max(self.hi[j].abs());
            abs_dot_ub = fmadd(aj.abs(), th_j, abs_dot_ub);
        }
        if !(norm2 > 0.0 && norm2.is_finite() && abs_dot_ub.is_finite()) {
            return None;
        }
        let eps_split = g * abs_dot_ub + 4.0 * UNIT_ROUND * abs_dot_ub + 1e-300;
        if !eps_split.is_finite() {
            return None;
        }
        let mut left = self.clone();
        left.a_rows.extend_from_slice(a);
        left.b_rhs.push(b + eps_split);
        left.tighten_box_fbbt_outward();
        left.prune_box_redundant_cuts();

        let mut right = self.clone();
        for &aj in a {
            right.a_rows.push(-aj);
        }
        right.b_rhs.push(-b + eps_split);
        right.tighten_box_fbbt_outward();
        right.prune_box_redundant_cuts();
        Some((left, right))
    }

    /// Check whether `theta` satisfies all box bounds and cuts within tolerance `tol`.
    pub fn contains_point(&self, theta: &[f64], tol: f64) -> bool {
        if theta.len() < self.p {
            return false;
        }
        for j in 0..self.p {
            let v = theta[j];
            if !v.is_finite() || v < self.lo[j] - tol || v > self.hi[j] + tol {
                return false;
            }
        }
        for i in 0..self.b_rhs.len() {
            let row = &self.a_rows[i * self.p..(i + 1) * self.p];
            let mut dot = 0.0f64;
            for j in 0..self.p {
                dot = fmadd(row[j], theta[j], dot);
            }
            if !dot.is_finite() || dot > self.b_rhs[i] + tol {
                return false;
            }
        }
        true
    }
}

/// Offline complexity certification outcome for one leaf polytope.
#[derive(Clone, Debug, PartialEq)]
pub enum CertOutcome {
    /// Mathematically proven upper bounds valid for ALL `theta in P`.
    Certified {
        max_iters: u32,
        max_k: u16,
        states_explored: usize,
        /// `true` iff every reachable terminal state is offline-proven to satisfy the `O(k)`
        /// online fast-accept guard (zero EFT/saddle overhead required on this leaf).
        fast_accept_guaranteed: bool,
    },
    /// A reachable branch exceeded `iter_budget`; provides a hard witness, split suggestion,
    /// and up to 6 deduplicated `iters == 0` critical hyperplanes for balanced split ranking.
    BudgetExceeded {
        witness_theta: Vec<f64>,
        split_normal: Vec<f64>,
        split_rhs: f64,
        extra_hints: Vec<(Vec<f64>, f64)>,
    },
    /// DFS state cap exceeded before exhausting all branches; carries an active witness,
    /// optional critical hyperplane hint (`split_normal.len() == p`), and up to 6 deduplicated
    /// `iters == 0` critical hyperplanes for guided tree splitting.
    StatesExceeded {
        witness_theta: Vec<f64>,
        split_normal: Vec<f64>,
        split_rhs: f64,
        extra_hints: Vec<(Vec<f64>, f64)>,
    },
    /// Conservative fail-closed exit (numerical guard, near-singular dependent edge, or `k > CERT_MAX_K`).
    Uncertified { reason: &'static str },
}

/// Reusable LP scratch buffers avoiding repeated heap allocation during certification.
#[derive(Clone, Debug, Default)]
pub struct CertWorkspace {
    stack_lp: StackDualSimplex64,
    dual_lp: DualSimplexLp,
    lp_a: Vec<f64>,
    lp_b: Vec<f64>,
    lp_b_scaled: Vec<f64>,
    row_map: Vec<LpRowOrigin>,
    // Intra-state normalized Chebyshev row cache (`d = p + 1`, box rows at `0..2*p`, stored
    // directly in the prefix `0..base_m` of `lp_a`/`lp_b`/`row_map` for zero-copy reuse) plus
    // lazy warm-started dual-simplex basis for `st.poly`.
    base_gen: u64,
    base_valid: bool,
    base_poly_infeasible: bool,
    base_stack_ready: bool,
    want_warm_base: bool,
    base_m: usize,
    base_pre_scale: f64,
    base_stack_lp: StackDualSimplex64,
    // Dedicated scratch buffers for `d = p` 1-LP weak-duality bounds (never aliases `lp_*`).
    dir_lp_a: Vec<f64>,
    dir_lp_b: Vec<f64>,
    dir_row_map: Vec<LpRowOrigin>,
    farkas_terms_y: Vec<f64>,
    farkas_terms_kind: Vec<LpRowOrigin>,
    farkas_g: Vec<f64>,
    farkas_g_c: Vec<f64>,
    farkas_g_abs: Vec<f64>,
    pub(super) last_budget_act: Vec<u16>,
    pub(super) last_touched_c: Vec<u16>,
    // Zero-allocation scratch for 100%-sound online witness `BudgetExceeded` early exit.
    wit_ru: Vec<f64>,
    wit_slacks: Vec<f64>,
    wit_z: Vec<f64>,
    wit_act: Vec<u16>,
    wit_ldlt: Option<Box<StackLdltState>>,
}

impl CertWorkspace {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-build the normalized `d = p + 1` Chebyshev LP rows (box bounds at `0..2*p` followed
    /// by non-redundant normalized cuts of `poly`, scaled by an exact power-of-two `pre_scale`
    /// so `StackDualSimplex64`'s `1e-9` tolerance resolves `~1e-14` gaps in Pass 1) directly into
    /// the prefix `0..base_m` of `self.lp_a`/`self.lp_b`/`self.row_map` for zero-copy sibling reuse.
    fn prepare_base_poly(&mut self, poly: &ParamPolytope) {
        let p = poly.p;
        self.base_gen = self.base_gen.wrapping_add(1);
        if self.base_gen == 0 {
            self.base_gen = 1;
        }
        self.lp_a.clear();
        self.lp_b.clear();
        self.row_map.clear();
        self.base_poly_infeasible = false;
        self.base_valid = false;
        self.base_stack_ready = false;
        self.base_m = 0;

        let mut max_th_abs = 0.0f64;
        for j in 0..p {
            max_th_abs = max_th_abs.max(poly.lo[j].abs().max(poly.hi[j].abs()));
        }
        let pre_scale = choose_lp_pre_scale(max_th_abs);
        self.base_pre_scale = pre_scale;

        // Place `2 * p` coordinate box rows at `0..2*p` (`box_base = 0`).
        for j in 0..p {
            for k in 0..p {
                self.lp_a.push(if k == j { 1.0 } else { 0.0 });
            }
            self.lp_a.push(1.0);
            self.lp_b.push(poly.hi[j] * pre_scale);
            self.row_map.push(LpRowOrigin::BoxHi { axis: j });

            for k in 0..p {
                self.lp_a.push(if k == j { -1.0 } else { 0.0 });
            }
            self.lp_a.push(1.0);
            self.lp_b.push((-poly.lo[j]) * pre_scale);
            self.row_map.push(LpRowOrigin::BoxLo { axis: j });
        }

        for i in 0..poly.b_rhs.len() {
            let row = &poly.a_rows[i * p..(i + 1) * p];
            match append_normalized_cheb_row(
                row,
                poly.b_rhs[i],
                &poly.lo,
                &poly.hi,
                pre_scale,
                true,
                |idx, inv_norm| LpRowOrigin::PolyCut { idx, inv_norm },
                i,
                &mut self.lp_a,
                &mut self.lp_b,
                &mut self.row_map,
            ) {
                Some(true) => {
                    self.base_poly_infeasible = true;
                    self.base_valid = true;
                    return;
                }
                Some(false) => {}
                None => {
                    self.base_valid = false;
                    return;
                }
            }
        }
        self.base_m = self.lp_b.len();
        self.base_valid = true;
        if self.want_warm_base && p < STACK_LP_MAX_D && self.base_m > 2 * p + 1 {
            let mut k0 = 0usize;
            let mut min_span = poly.hi[0] - poly.lo[0];
            for j in 1..p {
                let sp = poly.hi[j] - poly.lo[j];
                if sp < min_span {
                    min_span = sp;
                    k0 = j;
                }
            }
            self.base_stack_lp.init_cheb_box(p, 0, k0, &self.lp_b);
            let out_b = self.base_stack_lp.run_phase2(
                &self.lp_a,
                &self.lp_b,
                self.base_m,
                STACK_LP_MAX_ITERS,
                |_| false,
            );
            if out_b == StackLpOutcome::Optimal {
                self.base_stack_ready = true;
            }
        }
    }
}

/// Exact power-of-two RHS pre-scale (`1.0 ..= 2^12`) keeping `pre_scale * max(|theta|) <= 2^12`,
/// so `StackDualSimplex64`'s `1e-9` tolerance resolves `~2.4e-13` gaps directly in Pass 1 with
/// zero mantissa rounding and zero cycling.
#[inline]
fn choose_lp_pre_scale(max_th_abs: f64) -> f64 {
    if !max_th_abs.is_finite() {
        return 1.0;
    }
    let scale_ref = max_th_abs.max(1.0);
    let mut s = 4_096.0f64;
    while s > 1.0 && s * scale_ref > 4_096.0 {
        s *= 0.5;
    }
    s
}

#[derive(Copy, Clone, Debug)]
enum LpRowOrigin {
    PolyCut { idx: usize, inv_norm: f64 },
    ExtraCut { idx: usize, inv_norm: f64 },
    BoxHi { axis: usize },
    BoxLo { axis: usize },
}

/// Strict outward-rounded lower bound on exact `a^T theta` over `theta in [lo, hi]`.
#[inline]
pub(crate) fn box_affine_lower_bound(a: &[f64], lo: &[f64], hi: &[f64]) -> Option<f64> {
    let p = a.len();
    let g = gamma_safe(p + 4)?;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for j in 0..p {
        let aj = a[j];
        if !aj.is_finite() {
            return None;
        }
        if aj == 0.0 {
            continue;
        }
        let xj = if aj > 0.0 { lo[j] } else { hi[j] };
        if !xj.is_finite() {
            return None;
        }
        let prod = aj * xj;
        if !prod.is_finite() {
            return None;
        }
        sum += prod;
        abs_sum += prod.abs();
    }
    if !(sum.is_finite() && abs_sum.is_finite()) {
        return None;
    }
    let lb = sum - g * abs_sum - 2.0 * UNIT_ROUND * sum.abs() - 1e-300;
    lb.is_finite().then_some(lb)
}

/// Strict outward-rounded upper bound on exact `a^T theta` over `theta in [lo, hi]`.
#[inline]
pub(crate) fn box_affine_upper_bound(a: &[f64], lo: &[f64], hi: &[f64]) -> Option<f64> {
    let p = a.len();
    let g = gamma_safe(p + 4)?;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for j in 0..p {
        let aj = a[j];
        if !aj.is_finite() {
            return None;
        }
        if aj == 0.0 {
            continue;
        }
        let xj = if aj > 0.0 { hi[j] } else { lo[j] };
        if !xj.is_finite() {
            return None;
        }
        let prod = aj * xj;
        if !prod.is_finite() {
            return None;
        }
        sum += prod;
        abs_sum += prod.abs();
    }
    if !(sum.is_finite() && abs_sum.is_finite()) {
        return None;
    }
    let ub = sum + g * abs_sum + 2.0 * UNIT_ROUND * sum.abs() + 1e-300;
    ub.is_finite().then_some(ub)
}

/// Outward-rounded upper bound on `max_{theta in [lo, hi]} |c0 + cth^T theta|`.
#[inline]
fn affine_box_abs_ub(c0: f64, cth: &[f64], lo: &[f64], hi: &[f64]) -> Option<f64> {
    if !c0.is_finite() {
        return None;
    }
    let lb = box_affine_lower_bound(cth, lo, hi)?;
    let ub = box_affine_upper_bound(cth, lo, hi)?;
    let lo_val = c0 + lb;
    let hi_val = c0 + ub;
    if !(lo_val.is_finite() && hi_val.is_finite()) {
        return None;
    }
    let m = lo_val.abs().max(hi_val.abs());
    let out = m * (1.0 + 4.0 * UNIT_ROUND) + 4.0 * UNIT_ROUND * c0.abs();
    out.is_finite().then_some(out)
}

/// Strict outward-rounded `(lb, ub)` bounds on `c0 + cth^T theta` over `[lo, hi]` in one pass.
#[inline]
fn affine_box_bounds(c0: f64, cth: &[f64], lo: &[f64], hi: &[f64]) -> (f64, f64) {
    if !c0.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let p = cth.len();
    let Some(g) = gamma_safe(p + 4) else {
        return (f64::NEG_INFINITY, f64::INFINITY);
    };
    let mut sum_lo = 0.0f64;
    let mut abs_lo = 0.0f64;
    let mut sum_hi = 0.0f64;
    let mut abs_hi = 0.0f64;
    for j in 0..p {
        let aj = cth[j];
        if !aj.is_finite() {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        if aj == 0.0 {
            continue;
        }
        let lj = lo[j];
        let hj = hi[j];
        if !(lj.is_finite() && hj.is_finite()) {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let (x_lo, x_hi) = if aj > 0.0 { (lj, hj) } else { (hj, lj) };
        let p_lo = aj * x_lo;
        let p_hi = aj * x_hi;
        if !(p_lo.is_finite() && p_hi.is_finite()) {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        sum_lo += p_lo;
        abs_lo += p_lo.abs();
        sum_hi += p_hi;
        abs_hi += p_hi.abs();
    }
    let lb = if sum_lo.is_finite() && abs_lo.is_finite() {
        let lb_dot = sum_lo - g * abs_lo - 2.0 * UNIT_ROUND * sum_lo.abs() - 1e-300;
        let v = c0 + lb_dot;
        let out = v - 2.0 * UNIT_ROUND * (c0.abs() + lb_dot.abs()) - SUBNORMAL_MOAT;
        if out.is_finite() {
            out
        } else {
            f64::NEG_INFINITY
        }
    } else {
        f64::NEG_INFINITY
    };
    let ub = if sum_hi.is_finite() && abs_hi.is_finite() {
        let ub_dot = sum_hi + g * abs_hi + 2.0 * UNIT_ROUND * sum_hi.abs() + 1e-300;
        let v = c0 + ub_dot;
        let out = v + 2.0 * UNIT_ROUND * (c0.abs() + ub_dot.abs()) + SUBNORMAL_MOAT;
        if out.is_finite() {
            out
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    (lb, ub)
}

/// Strict outward-rounded lower bound on `c0 + cth^T theta` over `[lo, hi]`.
#[inline]
fn affine_box_lower_bound(c0: f64, cth: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    if !c0.is_finite() {
        return f64::NEG_INFINITY;
    }
    box_affine_lower_bound(cth, lo, hi)
        .map(|lb| {
            let v = c0 + lb;
            v - 2.0 * UNIT_ROUND * (c0.abs() + lb.abs()) - SUBNORMAL_MOAT
        })
        .filter(|v| v.is_finite())
        .unwrap_or(f64::NEG_INFINITY)
}

/// Strict outward-rounded upper bound on `c0 + cth^T theta` over `[lo, hi]`.
#[inline]
fn affine_box_upper_bound(c0: f64, cth: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    if !c0.is_finite() {
        return f64::INFINITY;
    }
    box_affine_upper_bound(cth, lo, hi)
        .map(|ub| {
            let v = c0 + ub;
            v + 2.0 * UNIT_ROUND * (c0.abs() + ub.abs()) + SUBNORMAL_MOAT
        })
        .filter(|v| v.is_finite())
        .unwrap_or(f64::INFINITY)
}

/// Run up to two passes of outward-rounded FBBT on `poly`, returning `false` iff the outer box
/// became strictly empty (`lo[j] > hi[j]`, mathematically proving `poly` infeasible), skipping
/// pass 2 and redundant-cut pruning whenever pass 1 tightened zero bounds.
#[inline]
fn tighten_and_check_nonempty(poly: &mut ParamPolytope) -> bool {
    if !poly.tighten_box_fbbt_outward() {
        return (0..poly.p).all(|j| poly.lo[j] <= poly.hi[j]);
    }
    if !(0..poly.p).all(|j| poly.lo[j] <= poly.hi[j]) {
        return false;
    }
    let _ = poly.tighten_box_fbbt_outward();
    if !(0..poly.p).all(|j| poly.lo[j] <= poly.hi[j]) {
        return false;
    }
    poly.prune_box_redundant_cuts();
    true
}

/// Strict outward-rounded (upward) 2-term sum `a + b` for single-constraint cut RHS values.
/// Returns `None` (fail-closed) on any non-finite input or intermediate.
#[inline]
fn sum2_rhs_up(a: f64, b: f64) -> Option<f64> {
    if !(a.is_finite() && b.is_finite()) {
        return None;
    }
    let raw = a + b;
    if !raw.is_finite() {
        return None;
    }
    let mag = a.abs() + b.abs() + raw.abs();
    if !mag.is_finite() {
        return None;
    }
    let up = raw + 2.0 * UNIT_ROUND * mag + SUBNORMAL_MOAT;
    up.is_finite().then_some(up)
}

/// Strict outward-rounded (upward) 3-term sum `(a + b) + c` for single-constraint cut RHS values.
/// Returns `None` (fail-closed) on any non-finite input or intermediate.
#[inline]
fn sum3_rhs_up(a: f64, b: f64, c: f64) -> Option<f64> {
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return None;
    }
    let raw = (a + b) + c;
    if !raw.is_finite() {
        return None;
    }
    let mag = a.abs() + b.abs() + c.abs() + raw.abs();
    if !mag.is_finite() {
        return None;
    }
    let up = raw + 4.0 * UNIT_ROUND * mag + 2.0 * SUBNORMAL_MOAT;
    up.is_finite().then_some(up)
}

/// Strict outward-rounded (upward) RHS for a pairwise affine inequality
/// `diff_row^T theta <= (c_b - c_a) + (e_a + e_b)` where `diff_row[d] = fl(row_a[d] - row_b[d])`.
///
/// Accounts for rounding in `c_b - c_a`, `e_a + e_b`, their sum, the final outward addition, and
/// coefficient subtraction drift `|(fl(row_a - row_b) - (row_a - row_b))^T theta| <= u * |diff_row|^T th_abs_max`.
/// Returns `None` (fail-closed) on any non-finite input or intermediate (preventing `-inf` false prunes).
#[inline]
fn diff_rhs_up(
    c_b: f64,
    c_a: f64,
    e_a: f64,
    e_b: f64,
    diff_row: &[f64],
    th_abs_max: &[f64],
) -> Option<f64> {
    if !(c_b.is_finite()
        && c_a.is_finite()
        && e_a.is_finite()
        && e_b.is_finite()
        && e_a >= 0.0
        && e_b >= 0.0)
    {
        return None;
    }
    let mut diff_abs_dot = 0.0f64;
    for d in 0..diff_row.len() {
        let vd = diff_row[d];
        let td = th_abs_max[d];
        if !(vd.is_finite() && td.is_finite()) {
            return None;
        }
        diff_abs_dot = fmadd(vd.abs(), td, diff_abs_dot);
    }
    if !diff_abs_dot.is_finite() {
        return None;
    }
    let rhs_raw = (c_b - c_a) + (e_a + e_b);
    if !rhs_raw.is_finite() {
        return None;
    }
    let mag = c_b.abs() + c_a.abs() + e_a + e_b + rhs_raw.abs() + diff_abs_dot;
    if !mag.is_finite() {
        return None;
    }
    let rhs_up = rhs_raw + 6.0 * UNIT_ROUND * mag + 2.0 * SUBNORMAL_MOAT;
    rhs_up.is_finite().then_some(rhs_up)
}

/// Outward-rounded absolute-coefficient magnitude `|c0| + sum_j |cth[j]| * th_abs_max[j]`.
#[inline]
fn affine_abs_sum_ub(c0: f64, cth: &[f64], th_abs_max: &[f64]) -> Option<f64> {
    if !c0.is_finite() {
        return None;
    }
    let g = gamma_safe(2 * cth.len() + 4)?;
    let mut s = c0.abs();
    for j in 0..cth.len() {
        let cj = cth[j].abs();
        let tj = th_abs_max[j];
        if !(cj.is_finite() && tj.is_finite()) {
            return None;
        }
        s = fmadd(cj, tj, s);
    }
    let out = s * (1.0 + g);
    out.is_finite().then_some(out)
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let t = *sum + term;
    if sum.abs() >= term.abs() {
        *comp += (*sum - t) + term;
    } else {
        *comp += (term - t) + *sum;
    }
    *sum = t;
}

/// Independent outward-rounded Farkas certificate verifier on original unscaled inequalities.
///
/// Proves in exact real arithmetic that NO `theta in [poly.lo, poly.hi]` satisfies all rows of
/// `poly` and `(extra_a, extra_b)` by checking:
///   `y_i >= 0` (finite, non-zero) AND
///   `s_b + sum_j |g_j| * th_abs_max[j] + gamma * (s_b_abs + sum_j g_abs[j] * th_abs_max[j]) < 0`,
/// where `g = A_all^T y` and `s_b = b_all^T y`.
///
/// Returns `false` (fail-closed) on any non-finite intermediate, insufficient margin, or invalid
/// multiplier `y`.
fn verify_farkas_terms(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    ws: &mut CertWorkspace,
) -> bool {
    let p = poly.p;
    let n_terms = ws.farkas_terms_y.len();
    if n_terms == 0 {
        return false;
    }
    let Some(gamma_row) = gamma_safe(n_terms + p + 12) else {
        return false;
    };
    let Some(gamma_fin) = gamma_safe(p + 8) else {
        return false;
    };

    ws.farkas_g.resize(p, 0.0);
    ws.farkas_g_c.resize(p, 0.0);
    ws.farkas_g_abs.resize(p, 0.0);
    ws.farkas_g[..p].fill(0.0);
    ws.farkas_g_c[..p].fill(0.0);
    ws.farkas_g_abs[..p].fill(0.0);

    let mut s_b = 0.0f64;
    let mut s_b_c = 0.0f64;
    let mut s_b_abs = 0.0f64;
    let mut any_pos = false;

    for t in 0..n_terms {
        let y_raw = ws.farkas_terms_y[t];
        if !y_raw.is_finite() || y_raw < 0.0 {
            return false;
        }
        if y_raw == 0.0 {
            continue;
        }
        any_pos = true;
        match ws.farkas_terms_kind[t] {
            LpRowOrigin::PolyCut { idx, inv_norm } => {
                let y = y_raw * inv_norm;
                if !(y.is_finite() && y >= 0.0) {
                    return false;
                }
                let bi = poly.b_rhs[idx];
                let yb = y * bi;
                if !yb.is_finite() {
                    return false;
                }
                neumaier_add(&mut s_b, &mut s_b_c, yb);
                s_b_abs += yb.abs();
                let row = &poly.a_rows[idx * p..(idx + 1) * p];
                for j in 0..p {
                    let ya = y * row[j];
                    if !ya.is_finite() {
                        return false;
                    }
                    neumaier_add(&mut ws.farkas_g[j], &mut ws.farkas_g_c[j], ya);
                    ws.farkas_g_abs[j] += ya.abs();
                }
            }
            LpRowOrigin::ExtraCut { idx, inv_norm } => {
                let y = y_raw * inv_norm;
                if !(y.is_finite() && y >= 0.0) {
                    return false;
                }
                let bi = extra_b[idx];
                let yb = y * bi;
                if !yb.is_finite() {
                    return false;
                }
                neumaier_add(&mut s_b, &mut s_b_c, yb);
                s_b_abs += yb.abs();
                let row = &extra_a[idx * p..(idx + 1) * p];
                for j in 0..p {
                    let ya = y * row[j];
                    if !ya.is_finite() {
                        return false;
                    }
                    neumaier_add(&mut ws.farkas_g[j], &mut ws.farkas_g_c[j], ya);
                    ws.farkas_g_abs[j] += ya.abs();
                }
            }
            LpRowOrigin::BoxHi { axis } => {
                let yb = y_raw * poly.hi[axis];
                if !yb.is_finite() {
                    return false;
                }
                neumaier_add(&mut s_b, &mut s_b_c, yb);
                s_b_abs += yb.abs();
                neumaier_add(&mut ws.farkas_g[axis], &mut ws.farkas_g_c[axis], y_raw);
                ws.farkas_g_abs[axis] += y_raw;
            }
            LpRowOrigin::BoxLo { axis } => {
                let yb = y_raw * (-poly.lo[axis]);
                if !yb.is_finite() {
                    return false;
                }
                neumaier_add(&mut s_b, &mut s_b_c, yb);
                s_b_abs += yb.abs();
                neumaier_add(&mut ws.farkas_g[axis], &mut ws.farkas_g_c[axis], -y_raw);
                ws.farkas_g_abs[axis] += y_raw;
            }
        }
    }

    if !any_pos {
        return false;
    }

    let sb_val = s_b + s_b_c;
    if !(sb_val.is_finite() && s_b_abs.is_finite()) {
        return false;
    }

    let mut term_g = 0.0f64;
    let mut term_abs = s_b_abs;
    let mut max_th = 0.0f64;
    for j in 0..p {
        let th_j = poly.lo[j].abs().max(poly.hi[j].abs());
        let gj = (ws.farkas_g[j] + ws.farkas_g_c[j]).abs();
        let ga = ws.farkas_g_abs[j];
        if !(th_j.is_finite() && gj.is_finite() && ga.is_finite()) {
            return false;
        }
        if th_j > max_th {
            max_th = th_j;
        }
        term_g = fmadd(gj, th_j, term_g);
        term_abs = fmadd(ga, th_j, term_abs);
    }
    if !(term_g.is_finite() && term_abs.is_finite()) {
        return false;
    }

    let ub = sb_val
        + term_g
        + gamma_row * term_abs
        + gamma_fin * (sb_val.abs() + term_g)
        + 1e-300 * (1.0 + max_th);
    ub.is_finite() && ub < 0.0
}

#[derive(Clone, Debug)]
enum FeasResult {
    ProvenInfeasible,
    PossiblyFeasible { witness: Vec<f64> },
}

/// Fast 1D interval infeasibility/feasibility check backed by `verify_farkas_terms`.
fn check_feas_1d(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    ws: &mut CertWorkspace,
) -> Option<FeasResult> {
    let mut lb = poly.lo[0];
    let mut ub = poly.hi[0];
    let mut lb_src = LpRowOrigin::BoxLo { axis: 0 };
    let mut ub_src = LpRowOrigin::BoxHi { axis: 0 };
    let mut lb_a = 1.0f64;
    let mut ub_a = 1.0f64;

    let mut process = |a0: f64, b0: f64, origin: LpRowOrigin| -> Option<bool> {
        if !(a0.is_finite() && b0.is_finite()) {
            return None;
        }
        if a0 == 0.0 {
            return Some(b0 < 0.0);
        }
        let val = b0 / a0;
        if !val.is_finite() {
            return None;
        }
        if a0 > 0.0 {
            if val < ub {
                ub = val;
                ub_src = origin;
                ub_a = a0;
            }
        } else if val > lb {
            lb = val;
            lb_src = origin;
            lb_a = -a0;
        }
        Some(false)
    };

    for i in 0..poly.b_rhs.len() {
        let a0 = poly.a_rows[i];
        let origin = LpRowOrigin::PolyCut {
            idx: i,
            inv_norm: 1.0,
        };
        if process(a0, poly.b_rhs[i], origin)? {
            ws.farkas_terms_y.clear();
            ws.farkas_terms_kind.clear();
            ws.farkas_terms_y.push(1.0);
            ws.farkas_terms_kind.push(origin);
            if verify_farkas_terms(poly, extra_a, extra_b, ws) {
                return Some(FeasResult::ProvenInfeasible);
            }
            return None;
        }
    }
    for i in 0..extra_b.len() {
        let a0 = extra_a[i];
        let origin = LpRowOrigin::ExtraCut {
            idx: i,
            inv_norm: 1.0,
        };
        if process(a0, extra_b[i], origin)? {
            ws.farkas_terms_y.clear();
            ws.farkas_terms_kind.clear();
            ws.farkas_terms_y.push(1.0);
            ws.farkas_terms_kind.push(origin);
            if verify_farkas_terms(poly, extra_a, extra_b, ws) {
                return Some(FeasResult::ProvenInfeasible);
            }
            return None;
        }
    }

    if lb > ub {
        ws.farkas_terms_y.clear();
        ws.farkas_terms_kind.clear();
        ws.farkas_terms_y.push(1.0 / lb_a);
        ws.farkas_terms_kind.push(lb_src);
        ws.farkas_terms_y.push(1.0 / ub_a);
        ws.farkas_terms_kind.push(ub_src);
        if verify_farkas_terms(poly, extra_a, extra_b, ws) {
            return Some(FeasResult::ProvenInfeasible);
        }
        return None;
    }

    let mid = (0.5 * lb + 0.5 * ub).clamp(poly.lo[0], poly.hi[0]);
    Some(FeasResult::PossiblyFeasible { witness: vec![mid] })
}

/// Fast exact 106-bit EFT predicate equivalent to `max_raw_violation_eft(poly, extra_a, extra_b, x) <= 0.0`,
/// checking box bounds and `extra` cuts before `poly` cuts so misses fail fast in `O(p)`.
#[inline]
fn satisfies_poly_and_extra_eft(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    x: &[f64],
) -> bool {
    let p = poly.p;
    if x.len() < p {
        return false;
    }
    let xp = &x[..p];
    for j in 0..p {
        let xj = xp[j];
        if !xj.is_finite() || xj < poly.lo[j] || xj > poly.hi[j] {
            return false;
        }
    }
    for k in 0..extra_b.len() {
        let row = &extra_a[k * p..(k + 1) * p];
        let res = eft_affine_sub(extra_b[k], row, xp);
        if !res.is_finite() || res < 0.0 {
            return false;
        }
    }
    for i in 0..poly.b_rhs.len() {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let res = eft_affine_sub(poly.b_rhs[i], row, xp);
        if !res.is_finite() || res < 0.0 {
            return false;
        }
    }
    true
}

/// Fast exact 106-bit EFT check of `(extra_a, extra_b)` alone on a point `x` already proven
/// inside `poly` (`satisfies_poly_and_extra_eft(poly, &[], &[], x) == true`).
#[inline]
fn satisfies_extra_only_eft(p: usize, extra_a: &[f64], extra_b: &[f64], x: &[f64]) -> bool {
    let xp = &x[..p];
    for k in 0..extra_b.len() {
        let row = &extra_a[k * p..(k + 1) * p];
        let res = eft_affine_sub(extra_b[k], row, xp);
        if !res.is_finite() || res < 0.0 {
            return false;
        }
    }
    true
}

/// 100%-sound online witness counterexample check: verifies exact 106-bit membership
/// `w in leaf_poly` and executes the exact online solver from `pf` at `w`. Returns `true`
/// ONLY when the real online solver exceeds `iter_budget` (or fails) at `w`, proving `leaf_poly`
/// cannot be certified within `iter_budget` without exploring hundreds of doomed DFS states.
fn check_online_witness_exceeds(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    leaf_poly: &ParamPolytope,
    w: &[f64],
    iter_budget: u32,
    ws: &mut CertWorkspace,
) -> bool {
    let p = leaf_poly.p;
    if w.len() < p || !satisfies_poly_and_extra_eft(leaf_poly, &[], &[], w) {
        return false;
    }
    let m_pad = qp.m_pad.max(qp.raw.m);
    let n = qp.raw.n;
    if ws.wit_ru.len() < m_pad {
        ws.wit_ru.resize(m_pad, 0.0);
    }
    if ws.wit_slacks.len() < m_pad {
        ws.wit_slacks.resize(m_pad, 0.0);
    }
    if ws.wit_z.len() < n {
        ws.wit_z.resize(n, 0.0);
    }
    let tier = CpuTier::active();
    let Some(ru_inf) = eval_ru_with_inf(qp, &w[..p], &mut ws.wit_ru, tier) else {
        return false;
    };
    let ldlt = ws
        .wit_ldlt
        .get_or_insert_with(|| Box::new(StackLdltState::new()));
    let mut lam_act = [0.0f64; CERT_MAX_K];
    ws.wit_act.clear();
    let exceeded = match solve_from_prefactored_with_cert_ws(
        qp,
        pf,
        &w[..p],
        &ws.wit_ru,
        ru_inf,
        iter_budget,
        true,
        tier,
        ldlt,
        &mut ws.wit_slacks,
        &mut ws.wit_z[..n],
        &mut lam_act,
        &mut ws.wit_act,
    ) {
        DaqpSolveOutcome::Optimal(stats, _) | DaqpSolveOutcome::PrimalInfeasible(stats) => {
            stats.iters > iter_budget
        }
        DaqpSolveOutcome::Failed(_) => true,
    };
    if exceeded {
        ws.last_budget_act.clear();
        ws.last_budget_act.extend_from_slice(&ws.wit_act);
        ws.last_budget_act.sort_unstable();
        ws.last_budget_act.dedup();
    }
    exceeded
}

/// Compute exact 106-bit maximum violation of `x[..p]` across the original unscaled box,
/// `poly` cuts, and `(extra_a, extra_b)` cuts at strict `tol = 0.0`.
fn max_raw_violation_eft(poly: &ParamPolytope, extra_a: &[f64], extra_b: &[f64], x: &[f64]) -> f64 {
    let p = poly.p;
    if x.len() < p {
        return f64::INFINITY;
    }
    let xp = &x[..p];
    let mut max_viol = 0.0f64;
    for j in 0..p {
        let xj = xp[j];
        if !xj.is_finite() {
            return f64::INFINITY;
        }
        max_viol = max_viol.max(poly.lo[j] - xj).max(xj - poly.hi[j]);
    }
    for i in 0..poly.b_rhs.len() {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let res = eft_affine_sub(poly.b_rhs[i], row, xp);
        if !res.is_finite() {
            return f64::INFINITY;
        }
        if res < 0.0 {
            max_viol = max_viol.max(-res);
        }
    }
    for k in 0..extra_b.len() {
        let row = &extra_a[k * p..(k + 1) * p];
        let res = eft_affine_sub(extra_b[k], row, xp);
        if !res.is_finite() {
            return f64::INFINITY;
        }
        if res < 0.0 {
            max_viol = max_viol.max(-res);
        }
    }
    max_viol
}

/// Build shifted and scaled RHS `lp_b_scaled[i] = S * (b_i - a_i^T cand) * inv_norm_i` using
/// 106-bit `eft_affine_sub`, magnifying tiny (`~1e-12`) infeasibility gaps to `~1e-4` while
/// reusing `ws.lp_a` verbatim so extracted dual multipliers remain exact for the original system.
fn build_scaled_shifted_rhs(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    cand: &[f64],
    ws: &mut CertWorkspace,
) -> Option<f64> {
    let p = poly.p;
    let m_lp = ws.row_map.len();
    ws.lp_b_scaled.clear();
    ws.lp_b_scaled.reserve(m_lp);

    let mut max_norm_viol = 0.0f64;
    for &origin in &ws.row_map {
        let res = match origin {
            LpRowOrigin::PolyCut { idx, inv_norm } => {
                let row = &poly.a_rows[idx * p..(idx + 1) * p];
                eft_affine_sub(poly.b_rhs[idx], row, cand) * inv_norm
            }
            LpRowOrigin::ExtraCut { idx, inv_norm } => {
                let row = &extra_a[idx * p..(idx + 1) * p];
                eft_affine_sub(extra_b[idx], row, cand) * inv_norm
            }
            LpRowOrigin::BoxHi { axis } => poly.hi[axis] - cand[axis],
            LpRowOrigin::BoxLo { axis } => cand[axis] - poly.lo[axis],
        };
        if !res.is_finite() {
            return None;
        }
        if res < 0.0 {
            max_norm_viol = max_norm_viol.max(-res);
        }
        ws.lp_b_scaled.push(res);
    }

    let viol_for_scale = if max_norm_viol > 0.0 {
        max_norm_viol
    } else {
        1e-12
    };
    let scale = (1e-4 / viol_for_scale).clamp(1e2, 1e8);
    for v in &mut ws.lp_b_scaled {
        let sv = *v * scale;
        if !(sv.is_finite() && sv.abs() < 1e100) {
            return None;
        }
        *v = sv;
    }
    Some(scale)
}

/// Extract non-negative basis dual multipliers from `ws.stack_lp` for `dir = e_{d-1}` and
/// independently certify infeasibility on the original unscaled inequalities.
fn extract_and_verify_stack_farkas(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    d: usize,
    m_lp: usize,
    ws: &mut CertWorkspace,
) -> bool {
    let mut dir = [0.0f64; STACK_LP_MAX_D];
    dir[d - 1] = 1.0;
    let mut y_bas = [0.0f64; STACK_LP_MAX_D];
    if !ws
        .stack_lp
        .extract_basis_dual_for_dir(&dir[..d], 1e-12, &mut y_bas[..d])
    {
        return false;
    }
    ws.farkas_terms_y.clear();
    ws.farkas_terms_kind.clear();
    let basis = ws.stack_lp.basis();
    for (&bi, &yv) in basis[..d].iter().zip(&y_bas[..d]) {
        if bi >= m_lp {
            return false;
        }
        if yv > 0.0 {
            ws.farkas_terms_y.push(yv);
            ws.farkas_terms_kind.push(ws.row_map[bi]);
        }
    }
    verify_farkas_terms(poly, extra_a, extra_b, ws)
}

/// Independently verify dual multipliers `y[..m_lp]` exported by `DualSimplexLp` on the original
/// unscaled inequalities.
fn verify_dual_lp_farkas(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    y: &[f64],
    m_lp: usize,
    ws: &mut CertWorkspace,
) -> bool {
    if y.len() != m_lp {
        return false;
    }
    ws.farkas_terms_y.clear();
    ws.farkas_terms_kind.clear();
    for (row_i, &yi) in y.iter().enumerate() {
        if yi > 0.0 {
            ws.farkas_terms_y.push(yi);
            ws.farkas_terms_kind.push(ws.row_map[row_i]);
        }
    }
    verify_farkas_terms(poly, extra_a, extra_b, ws)
}

/// Normalize a linear inequality `row^T theta <= rhs` and append it as a Chebyshev row
/// `(row / ||row||_2)^T theta + r <= rhs / ||row||_2`.
///
/// Returns:
/// - `Some(true)` if the cut is `0 <= rhs < 0` (immediately proving infeasibility),
/// - `Some(false)` if the cut was skipped as box-redundant or appended cleanly,
/// - `None` on any non-finite input or intermediate (caller must fail closed).
#[allow(clippy::too_many_arguments)]
fn append_normalized_cheb_row(
    row: &[f64],
    rhs: f64,
    lo: &[f64],
    hi: &[f64],
    pre_scale: f64,
    skip_box_check: bool,
    origin_fn: fn(usize, f64) -> LpRowOrigin,
    idx: usize,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
    row_map: &mut Vec<LpRowOrigin>,
) -> Option<bool> {
    if !rhs.is_finite() {
        return None;
    }
    if !skip_box_check {
        if let Some(ub) = box_affine_upper_bound(row, lo, hi) {
            if ub <= rhs {
                return Some(false);
            }
        }
    }
    let mut a_inf = 0.0f64;
    for &v in row {
        if !v.is_finite() {
            return None;
        }
        a_inf = a_inf.max(v.abs());
    }
    if a_inf == 0.0 {
        if rhs < 0.0 {
            return Some(true);
        }
        return Some(false);
    }
    let mut s2 = 0.0f64;
    for &v in row {
        let sv = v / a_inf;
        s2 = fmadd(sv, sv, s2);
    }
    let nrm = a_inf * s2.sqrt();
    if !(nrm.is_finite() && nrm > 0.0) {
        return None;
    }
    let inv_n = 1.0 / nrm;
    if !inv_n.is_finite() {
        return None;
    }
    let bn = (rhs * inv_n) * pre_scale;
    if !bn.is_finite() {
        return None;
    }
    let start = lp_a.len();
    for &v in row {
        let vn = v * inv_n;
        if !vn.is_finite() {
            lp_a.truncate(start);
            return None;
        }
        lp_a.push(vn);
    }
    lp_a.push(1.0);
    lp_b.push(bn);
    row_map.push(origin_fn(idx, inv_n));
    Some(false)
}

/// Rigorous 1-LP weak-duality lower bound `lb <= min_{theta in poly} (c0 + a^T theta)`.
///
/// Solves a single `d = p` LP `max (-a / ||a||_inf)^T theta  s.t.  theta in poly` via
/// [`StackDualSimplex64::init_dir_box`] (falling back safely to [`DualSimplexLp`] whenever
/// `p > STACK_LP_MAX_D` or `StackDualSimplex64` does not reach `Optimal`), extracts `y >= 0`,
/// and evaluates the exact weak-duality identity on the ORIGINAL unscaled inequalities of `poly`
/// with Neumaier compensated summation and strict outward (downward) IEEE-754 rounding:
///
/// ```text
///   a^T theta = g^T theta - y^T (A theta) >= -y^T b - sum_j |g_j| * th_abs_max[j],
///   where g = A^T y + a,  y >= 0.
/// ```
///
/// Returns `None` (fail-closed) only if both LP solvers fail to reach `Optimal` or any
/// intermediate is non-finite.
fn proven_affine_min_bound_1lp(
    poly: &ParamPolytope,
    a: &[f64],
    c0: f64,
    ws: &mut CertWorkspace,
) -> Option<f64> {
    let p = poly.p;
    if p == 0 || a.len() != p || !c0.is_finite() {
        return None;
    }
    for j in 0..p {
        if !(poly.lo[j].is_finite() && poly.hi[j].is_finite()) || poly.lo[j] > poly.hi[j] {
            return None;
        }
    }

    let box_lb = affine_box_lower_bound(c0, a, &poly.lo, &poly.hi);
    if poly.b_rhs.is_empty() {
        return box_lb.is_finite().then_some(box_lb);
    }

    let mut a_scale = 0.0f64;
    for &aj in a {
        if !aj.is_finite() {
            return None;
        }
        let av = aj.abs();
        if av > a_scale {
            a_scale = av;
        }
    }
    if a_scale == 0.0 {
        return box_lb.is_finite().then_some(box_lb);
    }

    ws.dir_lp_a.clear();
    ws.dir_lp_b.clear();
    ws.dir_row_map.clear();

    for i in 0..poly.b_rhs.len() {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let rhs = poly.b_rhs[i];
        if !rhs.is_finite() {
            return None;
        }
        if let Some(ub) = box_affine_upper_bound(row, &poly.lo, &poly.hi) {
            if ub <= rhs {
                continue;
            }
        }
        let mut r_inf = 0.0f64;
        for &v in row {
            if !v.is_finite() {
                return None;
            }
            r_inf = r_inf.max(v.abs());
        }
        if r_inf == 0.0 {
            if rhs < 0.0 {
                return None;
            }
            continue;
        }
        let mut s2 = 0.0f64;
        for &v in row {
            let sv = v / r_inf;
            s2 = fmadd(sv, sv, s2);
        }
        let nrm = r_inf * s2.sqrt();
        if !(nrm.is_finite() && nrm > 0.0) {
            return None;
        }
        let inv_n = 1.0 / nrm;
        let bn = rhs * inv_n;
        if !(inv_n.is_finite() && bn.is_finite()) {
            return None;
        }
        for &v in row {
            let vn = v * inv_n;
            if !vn.is_finite() {
                return None;
            }
            ws.dir_lp_a.push(vn);
        }
        ws.dir_lp_b.push(bn);
        ws.dir_row_map.push(LpRowOrigin::PolyCut {
            idx: i,
            inv_norm: inv_n,
        });
    }

    if ws.dir_lp_b.is_empty() {
        return box_lb.is_finite().then_some(box_lb);
    }

    let box_base = ws.dir_lp_b.len();
    for j in 0..p {
        for k in 0..p {
            ws.dir_lp_a.push(if k == j { 1.0 } else { 0.0 });
        }
        ws.dir_lp_b.push(poly.hi[j]);
        ws.dir_row_map.push(LpRowOrigin::BoxHi { axis: j });

        for k in 0..p {
            ws.dir_lp_a.push(if k == j { -1.0 } else { 0.0 });
        }
        ws.dir_lp_b.push(-poly.lo[j]);
        ws.dir_row_map.push(LpRowOrigin::BoxLo { axis: j });
    }
    let m_lp = ws.dir_lp_b.len();

    let eval_weak_duality = |ws: &mut CertWorkspace| -> Option<(f64, f64, f64)> {
        let n_terms = ws.farkas_terms_y.len();
        let gamma_row = gamma_safe(n_terms + 2 * p + 16)?;
        let gamma_fin = gamma_safe(p + 12)?;

        ws.farkas_g.resize(p, 0.0);
        ws.farkas_g_c.resize(p, 0.0);
        ws.farkas_g_abs.resize(p, 0.0);
        for j in 0..p {
            ws.farkas_g[j] = a[j];
            ws.farkas_g_c[j] = 0.0;
            ws.farkas_g_abs[j] = a[j].abs();
        }

        let mut s_b = 0.0f64;
        let mut s_b_c = 0.0f64;
        let mut s_b_abs = 0.0f64;

        for t in 0..n_terms {
            let y_raw = ws.farkas_terms_y[t];
            if !(y_raw.is_finite() && y_raw >= 0.0) {
                return None;
            }
            match ws.farkas_terms_kind[t] {
                LpRowOrigin::PolyCut { idx, inv_norm } => {
                    let y = y_raw * inv_norm;
                    if !(y.is_finite() && y >= 0.0) {
                        return None;
                    }
                    let yb = y * poly.b_rhs[idx];
                    if !yb.is_finite() {
                        return None;
                    }
                    neumaier_add(&mut s_b, &mut s_b_c, yb);
                    s_b_abs += yb.abs();
                    let row = &poly.a_rows[idx * p..(idx + 1) * p];
                    for j in 0..p {
                        let ya = y * row[j];
                        if !ya.is_finite() {
                            return None;
                        }
                        neumaier_add(&mut ws.farkas_g[j], &mut ws.farkas_g_c[j], ya);
                        ws.farkas_g_abs[j] += ya.abs();
                    }
                }
                LpRowOrigin::ExtraCut { .. } => return None,
                LpRowOrigin::BoxHi { axis } => {
                    let yb = y_raw * poly.hi[axis];
                    if !yb.is_finite() {
                        return None;
                    }
                    neumaier_add(&mut s_b, &mut s_b_c, yb);
                    s_b_abs += yb.abs();
                    neumaier_add(&mut ws.farkas_g[axis], &mut ws.farkas_g_c[axis], y_raw);
                    ws.farkas_g_abs[axis] += y_raw;
                }
                LpRowOrigin::BoxLo { axis } => {
                    let yb = y_raw * (-poly.lo[axis]);
                    if !yb.is_finite() {
                        return None;
                    }
                    neumaier_add(&mut s_b, &mut s_b_c, yb);
                    s_b_abs += yb.abs();
                    neumaier_add(&mut ws.farkas_g[axis], &mut ws.farkas_g_c[axis], -y_raw);
                    ws.farkas_g_abs[axis] += y_raw;
                }
            }
        }

        let sb_val = s_b + s_b_c;
        if !(sb_val.is_finite() && s_b_abs.is_finite()) {
            return None;
        }

        let mut term_g = 0.0f64;
        let mut term_abs = s_b_abs;
        let mut max_th = 0.0f64;
        for j in 0..p {
            let th_j = poly.lo[j].abs().max(poly.hi[j].abs());
            let gj = (ws.farkas_g[j] + ws.farkas_g_c[j]).abs();
            let ga = ws.farkas_g_abs[j];
            if !(th_j.is_finite() && gj.is_finite() && ga.is_finite()) {
                return None;
            }
            if th_j > max_th {
                max_th = th_j;
            }
            term_g = fmadd(gj, th_j, term_g);
            term_abs = fmadd(ga, th_j, term_abs);
        }
        if !(term_g.is_finite() && term_abs.is_finite()) {
            return None;
        }

        let raw = (c0 - sb_val) - term_g;
        if !raw.is_finite() {
            return None;
        }
        let sub_moat = (((n_terms + 2) * (p + 2)) as f64) * SUBNORMAL_MOAT * (1.0 + max_th);
        let err_duality = gamma_row * term_abs + gamma_fin * (sb_val.abs() + term_g) + sub_moat;
        if !err_duality.is_finite() {
            return None;
        }
        let total_pad = (err_duality
            + 4.0 * UNIT_ROUND * (c0.abs() + sb_val.abs() + term_g + raw.abs() + err_duality)
            + 2.0 * SUBNORMAL_MOAT)
            * (1.0 + 4.0 * UNIT_ROUND);
        let lb = raw - total_pad;
        if !(total_pad.is_finite() && lb.is_finite()) {
            return None;
        }
        Some((lb, term_g, max_th))
    };

    let mut best_lb: Option<f64> = None;
    let mut need_dual_fallback = true;
    if p <= STACK_LP_MAX_D {
        let mut dir_scaled = [0.0f64; STACK_LP_MAX_D];
        let mut dir_ok = true;
        for j in 0..p {
            let v = -a[j] / a_scale;
            if !v.is_finite() {
                dir_ok = false;
                break;
            }
            dir_scaled[j] = v;
        }
        if dir_ok {
            ws.stack_lp
                .init_dir_box(p, box_base, &dir_scaled[..p], &ws.dir_lp_b);
            let outcome = ws.stack_lp.run_phase2(
                &ws.dir_lp_a,
                &ws.dir_lp_b,
                m_lp,
                STACK_LP_MAX_ITERS,
                |_| false,
            );
            let mut y_bas = [0.0f64; STACK_LP_MAX_D];
            if outcome == StackLpOutcome::Optimal
                && ws
                    .stack_lp
                    .extract_basis_dual_for_dir(&dir_scaled[..p], 1e-12, &mut y_bas[..p])
            {
                ws.farkas_terms_y.clear();
                ws.farkas_terms_kind.clear();
                let basis = ws.stack_lp.basis();
                let mut ok = true;
                for (&bi, &yv_scaled) in basis[..p].iter().zip(&y_bas[..p]) {
                    if bi >= m_lp || !yv_scaled.is_finite() || yv_scaled < 0.0 {
                        ok = false;
                        break;
                    }
                    if yv_scaled > 0.0 {
                        let y_raw = yv_scaled * a_scale;
                        if !y_raw.is_finite() || y_raw < 0.0 {
                            ok = false;
                            break;
                        }
                        ws.farkas_terms_y.push(y_raw);
                        ws.farkas_terms_kind.push(ws.dir_row_map[bi]);
                    }
                }
                if ok {
                    if let Some((lb_s, term_g_s, max_th_s)) = eval_weak_duality(ws) {
                        best_lb = Some(lb_s);
                        if term_g_s <= 1e-11 * a_scale * (1.0 + max_th_s) && lb_s >= -1e-12 {
                            need_dual_fallback = false;
                        }
                    }
                }
            }
        }
    }

    // Refine with `DualSimplexLp` when `p > STACK_LP_MAX_D`, `StackDualSimplex64` did not reach
    // `Optimal`, or its dual gradient residual left a loose weak-duality lower bound. Every
    // non-negative dual certificate produces a rigorous weak-duality lower bound, so taking the
    // maximum of verified lower bounds is 100% sound.
    if need_dual_fallback {
        let mut c_obj = Vec::with_capacity(p);
        for &aj in a {
            let v = aj / a_scale;
            if !v.is_finite() {
                return best_lb.map(|lb| {
                    if box_lb.is_finite() {
                        lb.max(box_lb)
                    } else {
                        lb
                    }
                });
            }
            c_obj.push(v);
        }
        ws.dual_lp
            .reset_in_place(p, &c_obj, &ws.dir_lp_a, &ws.dir_lp_b);
        ws.dual_lp.set_max_iters(fallback_lp_max_iters(p));
        let cert = ws.dual_lp.solve();
        if cert.status == LpStatus::Optimal && cert.y.len() == m_lp {
            ws.farkas_terms_y.clear();
            ws.farkas_terms_kind.clear();
            let mut ok = true;
            for (row_i, &yv_scaled) in cert.y.iter().enumerate() {
                if !yv_scaled.is_finite() || yv_scaled < 0.0 {
                    ok = false;
                    break;
                }
                if yv_scaled > 0.0 {
                    let y_raw = yv_scaled * a_scale;
                    if !y_raw.is_finite() || y_raw < 0.0 {
                        ok = false;
                        break;
                    }
                    ws.farkas_terms_y.push(y_raw);
                    ws.farkas_terms_kind.push(ws.dir_row_map[row_i]);
                }
            }
            if ok {
                if let Some((lb_d, _, _)) = eval_weak_duality(ws) {
                    best_lb = Some(best_lb.map_or(lb_d, |prev| prev.max(lb_d)));
                }
            }
        }
    }

    let lb = best_lb?;
    Some(if box_lb.is_finite() {
        lb.max(box_lb)
    } else {
        lb
    })
}

/// Rigorous 1-LP weak-duality upper bound `ub >= max_{theta in poly} (c0 + a^T theta)`,
/// computed via bit-exact IEEE-754 negation of [`proven_affine_min_bound_1lp`].
fn proven_affine_max_bound_1lp(
    poly: &ParamPolytope,
    a: &[f64],
    c0: f64,
    ws: &mut CertWorkspace,
) -> Option<f64> {
    let p = poly.p;
    if p == 0 || a.len() != p || !c0.is_finite() {
        return None;
    }
    if poly.b_rhs.is_empty() {
        let box_ub = affine_box_upper_bound(c0, a, &poly.lo, &poly.hi);
        return box_ub.is_finite().then_some(box_ub);
    }
    if p <= STACK_LP_MAX_D {
        let mut neg_a = [0.0f64; STACK_LP_MAX_D];
        for j in 0..p {
            if !a[j].is_finite() {
                return None;
            }
            neg_a[j] = -a[j];
        }
        return proven_affine_min_bound_1lp(poly, &neg_a[..p], -c0, ws).map(|lb| -lb);
    }
    let mut neg_a = Vec::with_capacity(p);
    for &aj in a {
        if !aj.is_finite() {
            return None;
        }
        neg_a.push(-aj);
    }
    proven_affine_min_bound_1lp(poly, &neg_a, -c0, ws).map(|lb| -lb)
}

/// Check feasibility of `poly cap { extra_a * theta <= extra_b }` (uncached standalone entry).
///
/// Soundness invariant: returns `FeasResult::ProvenInfeasible` ONLY when proven by strict
/// outward-rounded box arithmetic or by an independently verified Farkas certificate evaluated on
/// the original unscaled inequalities. Never prunes on `StackLpOutcome::DualUnbounded`,
/// `LpStatus::NumericalError`, or `IterationLimit`.
fn check_polytope_feasibility(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    hint_witness: Option<&[f64]>,
    ws: &mut CertWorkspace,
) -> FeasResult {
    check_polytope_feasibility_inner(poly, extra_a, extra_b, hint_witness, None, ws)
}

/// Check feasibility of `poly cap { extra_a * theta <= extra_b }` while lazily caching and
/// reusing `poly`'s normalized Chebyshev rows across sibling queries in the same DFS state.
fn check_state_feasibility(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    hint_witness: Option<&[f64]>,
    poly_cache_gen: &mut u64,
    ws: &mut CertWorkspace,
) -> FeasResult {
    check_polytope_feasibility_inner(
        poly,
        extra_a,
        extra_b,
        hint_witness,
        Some(poly_cache_gen),
        ws,
    )
}

fn check_polytope_feasibility_inner(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    hint_witness: Option<&[f64]>,
    poly_cache_gen: Option<&mut u64>,
    ws: &mut CertWorkspace,
) -> FeasResult {
    let p = poly.p;
    let n_extra = extra_b.len();
    debug_assert_eq!(extra_a.len(), n_extra * p);

    // 0. Check outer box consistency.
    for j in 0..p {
        if !(poly.lo[j].is_finite() && poly.hi[j].is_finite()) {
            return FeasResult::PossiblyFeasible {
                witness: poly.box_center(),
            };
        }
        if poly.lo[j] > poly.hi[j] {
            return FeasResult::ProvenInfeasible;
        }
    }

    // 1. O(p) outward-rounded box screen on every extra cut.
    for k in 0..n_extra {
        let row = &extra_a[k * p..(k + 1) * p];
        let bk = extra_b[k];
        if !bk.is_finite() {
            return FeasResult::PossiblyFeasible {
                witness: poly.box_center(),
            };
        }
        if let Some(lb) = box_affine_lower_bound(row, &poly.lo, &poly.hi) {
            if lb > bk {
                return FeasResult::ProvenInfeasible;
            }
        }
    }

    // 2. O(m * p) exact 106-bit witness primal shortcut (0 LP calls when hint satisfies all cuts).
    if let Some(w) = hint_witness {
        if satisfies_poly_and_extra_eft(poly, extra_a, extra_b, w) {
            return FeasResult::PossiblyFeasible {
                witness: w[..p].to_vec(),
            };
        }
    }

    // (Removed slow 20-pair `screen_one_cut_farkas`: warm-started `StackDualSimplex64` is faster.)

    // 3. Exact 1D fast path (Farkas-verified).
    if p == 1 {
        if let Some(res) = check_feas_1d(poly, extra_a, extra_b, ws) {
            return res;
        }
    }

    // 4. Build normalized Chebyshev ball LP in `d = p + 1` dimensions with `2 * p` box rows at
    //    `box_base = 0`, scaled by exact power-of-two `pre_scale`, reusing the `0..ws.base_m`
    //    prefix in place with zero copy when called from the same DFS state.
    let d = p + 1;
    let box_base = 0usize;
    let use_cached_base = poly_cache_gen.is_some();
    let pre_scale = if let Some(gen_slot) = poly_cache_gen {
        if *gen_slot == 0 || *gen_slot != ws.base_gen {
            ws.prepare_base_poly(poly);
            *gen_slot = ws.base_gen;
        }
        if ws.base_poly_infeasible {
            return FeasResult::ProvenInfeasible;
        }
        if !ws.base_valid {
            return FeasResult::PossiblyFeasible {
                witness: poly.box_center(),
            };
        }
        ws.lp_a.truncate(ws.base_m * d);
        ws.lp_b.truncate(ws.base_m);
        ws.row_map.truncate(ws.base_m);
        ws.base_pre_scale
    } else {
        ws.base_gen = 0;
        ws.base_valid = false;
        ws.base_stack_ready = false;
        ws.lp_a.clear();
        ws.lp_b.clear();
        ws.row_map.clear();
        let mut max_th = 0.0f64;
        for j in 0..p {
            max_th = max_th.max(poly.lo[j].abs().max(poly.hi[j].abs()));
        }
        let ps = choose_lp_pre_scale(max_th);
        for j in 0..p {
            for k in 0..p {
                ws.lp_a.push(if k == j { 1.0 } else { 0.0 });
            }
            ws.lp_a.push(1.0);
            ws.lp_b.push(poly.hi[j] * ps);
            ws.row_map.push(LpRowOrigin::BoxHi { axis: j });

            for k in 0..p {
                ws.lp_a.push(if k == j { -1.0 } else { 0.0 });
            }
            ws.lp_a.push(1.0);
            ws.lp_b.push((-poly.lo[j]) * ps);
            ws.row_map.push(LpRowOrigin::BoxLo { axis: j });
        }
        for i in 0..poly.b_rhs.len() {
            let row = &poly.a_rows[i * p..(i + 1) * p];
            match append_normalized_cheb_row(
                row,
                poly.b_rhs[i],
                &poly.lo,
                &poly.hi,
                ps,
                false,
                |idx, inv_norm| LpRowOrigin::PolyCut { idx, inv_norm },
                i,
                &mut ws.lp_a,
                &mut ws.lp_b,
                &mut ws.row_map,
            ) {
                Some(true) => return FeasResult::ProvenInfeasible,
                Some(false) => {}
                None => {
                    return FeasResult::PossiblyFeasible {
                        witness: poly.box_center(),
                    };
                }
            }
        }
        ps
    };
    let inv_pre_scale = 1.0 / pre_scale;

    for k in 0..n_extra {
        let row = &extra_a[k * p..(k + 1) * p];
        match append_normalized_cheb_row(
            row,
            extra_b[k],
            &poly.lo,
            &poly.hi,
            pre_scale,
            false,
            |idx, inv_norm| LpRowOrigin::ExtraCut { idx, inv_norm },
            k,
            &mut ws.lp_a,
            &mut ws.lp_b,
            &mut ws.row_map,
        ) {
            Some(true) => return FeasResult::ProvenInfeasible,
            Some(false) => {}
            None => {
                return FeasResult::PossiblyFeasible {
                    witness: poly.box_center(),
                };
            }
        }
    }

    // If only the `2 * p` box rows remain, all cuts were strictly box-redundant (`lo <= hi`).
    if ws.row_map.len() == 2 * p {
        return FeasResult::PossiblyFeasible {
            witness: poly.box_center(),
        };
    }
    let m_lp = ws.lp_b.len();

    // 5. Fast zero-heap `StackDualSimplex64` path when `d = p + 1 <= STACK_LP_MAX_D` (`p <= 31`),
    //    with exact power-of-two `pre_scale`, lazy intra-state dual-simplex warm-start, early-stop
    //    resume-to-optimal, and Step 5B shifted+scaled refinement.
    if d <= STACK_LP_MAX_D {
        let mut k0 = 0usize;
        let mut min_span = poly.hi[0] - poly.lo[0];
        let mut max_th_abs = poly.lo[0].abs().max(poly.hi[0].abs());
        for j in 1..p {
            let sp = poly.hi[j] - poly.lo[j];
            if sp < min_span {
                min_span = sp;
                k0 = j;
            }
            let mj = poly.lo[j].abs().max(poly.hi[j].abs());
            if mj > max_th_abs {
                max_th_abs = mj;
            }
        }
        let r_early_stop = -1e-5 * (1.0 + max_th_abs) * pre_scale;
        let used_warm = if use_cached_base && ws.base_stack_ready {
            ws.stack_lp = ws.base_stack_lp.clone();
            true
        } else {
            ws.stack_lp.init_cheb_box(p, box_base, k0, &ws.lp_b);
            false
        };
        let mut outcome =
            ws.stack_lp
                .run_phase2(&ws.lp_a, &ws.lp_b, m_lp, STACK_LP_MAX_ITERS, |s| {
                    s.x()[p] < r_early_stop
                });
        if used_warm
            && matches!(
                outcome,
                StackLpOutcome::DualUnbounded | StackLpOutcome::MaxIters
            )
        {
            ws.stack_lp.init_cheb_box(p, box_base, k0, &ws.lp_b);
            outcome = ws
                .stack_lp
                .run_phase2(&ws.lp_a, &ws.lp_b, m_lp, STACK_LP_MAX_ITERS, |s| {
                    s.x()[p] < r_early_stop
                });
        }

        if outcome == StackLpOutcome::EarlyStopped {
            let r_val = ws.stack_lp.x()[p];
            if r_val.is_finite()
                && r_val < 0.0
                && extract_and_verify_stack_farkas(poly, extra_a, extra_b, d, m_lp, ws)
            {
                return FeasResult::ProvenInfeasible;
            }
            // Resume from the current dual-feasible basis to `Optimal` before any heap fallback.
            outcome = ws
                .stack_lp
                .run_phase2(&ws.lp_a, &ws.lp_b, m_lp, STACK_LP_MAX_ITERS, |_| false);
        }

        if matches!(outcome, StackLpOutcome::Optimal | StackLpOutcome::MaxIters) {
            let r_val = ws.stack_lp.x()[p];
            if r_val.is_finite()
                && r_val < 0.0
                && extract_and_verify_stack_farkas(poly, extra_a, extra_b, d, m_lp, ws)
            {
                return FeasResult::ProvenInfeasible;
            }

            if outcome == StackLpOutcome::Optimal
                && ws.stack_lp.x()[..p].iter().all(|v| v.is_finite())
            {
                let mut cand_arr = [0.0f64; STACK_LP_MAX_D];
                for j in 0..p {
                    cand_arr[j] =
                        (ws.stack_lp.x()[j] * inv_pre_scale).clamp(poly.lo[j], poly.hi[j]);
                }
                let cand = &cand_arr[..p];
                let raw_viol = max_raw_violation_eft(poly, extra_a, extra_b, cand);
                if raw_viol <= 0.0 {
                    return FeasResult::PossiblyFeasible {
                        witness: cand.to_vec(),
                    };
                }
                // Even when FP64 `r_val` rounded to `>= 0` on a `~1e-12`-infeasible face, the
                // optimal dual basis `y_b >= 0` often already forms an exact 106-bit EFT Farkas
                // certificate — verify in ~0.1 us before paying for a cold shifted+scaled LP.
                if extract_and_verify_stack_farkas(poly, extra_a, extra_b, d, m_lp, ws) {
                    return FeasResult::ProvenInfeasible;
                }

                // Step 5B: Local shifted + scaled LP refinement (`theta = cand + delta / S`,
                // `r = rho / S`), magnifying tiny (`~1e-12`) infeasibility gaps to `~1e-4` while
                // verifying every extracted dual multiplier on the original unscaled inequalities.
                let mut best_cand_arr = cand_arr;
                let mut best_viol = raw_viol;
                if let Some(scale) = build_scaled_shifted_rhs(poly, extra_a, extra_b, cand, ws) {
                    ws.stack_lp.init_cheb_box(p, box_base, k0, &ws.lp_b_scaled);
                    let mut outcome2 = ws.stack_lp.run_phase2(
                        &ws.lp_a,
                        &ws.lp_b_scaled,
                        m_lp,
                        STACK_LP_MAX_ITERS,
                        |s| s.x()[p] < -1e-2,
                    );
                    if outcome2 == StackLpOutcome::EarlyStopped {
                        let rho = ws.stack_lp.x()[p];
                        if rho.is_finite()
                            && rho < 0.0
                            && extract_and_verify_stack_farkas(poly, extra_a, extra_b, d, m_lp, ws)
                        {
                            return FeasResult::ProvenInfeasible;
                        }
                        outcome2 = ws.stack_lp.run_phase2(
                            &ws.lp_a,
                            &ws.lp_b_scaled,
                            m_lp,
                            STACK_LP_MAX_ITERS,
                            |_| false,
                        );
                    }
                    if matches!(outcome2, StackLpOutcome::Optimal | StackLpOutcome::MaxIters) {
                        let rho = ws.stack_lp.x()[p];
                        if rho.is_finite()
                            && rho < 0.0
                            && extract_and_verify_stack_farkas(poly, extra_a, extra_b, d, m_lp, ws)
                        {
                            return FeasResult::ProvenInfeasible;
                        }
                        if outcome2 == StackLpOutcome::Optimal
                            && ws.stack_lp.x()[..p].iter().all(|v| v.is_finite())
                        {
                            let mut cand2_arr = [0.0f64; STACK_LP_MAX_D];
                            for j in 0..p {
                                cand2_arr[j] = (cand[j] + ws.stack_lp.x()[j] / scale)
                                    .clamp(poly.lo[j], poly.hi[j]);
                            }
                            let viol2 =
                                max_raw_violation_eft(poly, extra_a, extra_b, &cand2_arr[..p]);
                            if viol2 <= 0.0 {
                                return FeasResult::PossiblyFeasible {
                                    witness: cand2_arr[..p].to_vec(),
                                };
                            }
                            if viol2 < best_viol {
                                best_viol = viol2;
                                best_cand_arr = cand2_arr;
                            }
                            // Borderline/tangent scaled radius `rho >= -1e-7`: keep branch
                            // conservatively without paying for a 512-iter heap `DualSimplexLp`.
                            if rho.is_finite() && rho >= -1e-7 {
                                return FeasResult::PossiblyFeasible {
                                    witness: best_cand_arr[..p].to_vec(),
                                };
                            }
                        }
                    }

                    // Step 6 (scaled): Full `DualSimplexLp` on the same shifted+scaled RHS when
                    // `StackDualSimplex64` did not certify infeasibility on a clearly negative
                    // scaled radius or failed to converge.
                    let mut c_obj = [0.0f64; STACK_LP_MAX_D];
                    c_obj[p] = -1.0;
                    ws.dual_lp
                        .reset_in_place(d, &c_obj[..d], &ws.lp_a, &ws.lp_b_scaled);
                    ws.dual_lp.set_max_iters(STACK_FALLBACK_LP_MAX_ITERS);
                    let cert = ws.dual_lp.solve();
                    match cert.status {
                        LpStatus::Optimal => {
                            let rho = cert.x.get(p).copied().unwrap_or(0.0);
                            if rho.is_finite()
                                && rho < 0.0
                                && verify_dual_lp_farkas(poly, extra_a, extra_b, &cert.y, m_lp, ws)
                            {
                                return FeasResult::ProvenInfeasible;
                            }
                            if cert.x.len() >= p && cert.x[..p].iter().all(|v| v.is_finite()) {
                                let mut cand3_arr = [0.0f64; STACK_LP_MAX_D];
                                for j in 0..p {
                                    cand3_arr[j] =
                                        (cand[j] + cert.x[j] / scale).clamp(poly.lo[j], poly.hi[j]);
                                }
                                let viol3 =
                                    max_raw_violation_eft(poly, extra_a, extra_b, &cand3_arr[..p]);
                                if viol3 <= 0.0 {
                                    return FeasResult::PossiblyFeasible {
                                        witness: cand3_arr[..p].to_vec(),
                                    };
                                }
                                if viol3 < best_viol {
                                    best_cand_arr = cand3_arr;
                                }
                            }
                        }
                        LpStatus::Infeasible => {
                            if verify_dual_lp_farkas(poly, extra_a, extra_b, &cert.y, m_lp, ws) {
                                return FeasResult::ProvenInfeasible;
                            }
                        }
                        LpStatus::Unbounded
                        | LpStatus::IterationLimit
                        | LpStatus::NumericalError => {}
                    }
                }
                return FeasResult::PossiblyFeasible {
                    witness: best_cand_arr[..p].to_vec(),
                };
            }
        }
    }

    // 6. Full `DualSimplexLp` fallback (for `p >= 32`, `StackLpOutcome::DualUnbounded`,
    //    `MaxIters`, or unverified negative `r`): still REQUIRES `verify_farkas_terms` to prune!
    let fallback_iters = fallback_lp_max_iters(d);
    let mut c_obj = vec![0.0f64; d];
    c_obj[p] = -1.0;
    ws.dual_lp.reset_in_place(d, &c_obj, &ws.lp_a, &ws.lp_b);
    ws.dual_lp.set_max_iters(fallback_iters);
    let cert = ws.dual_lp.solve();

    match cert.status {
        LpStatus::Optimal => {
            let r_val = cert.x.get(p).copied().unwrap_or(0.0);
            if r_val.is_finite()
                && r_val < 0.0
                && verify_dual_lp_farkas(poly, extra_a, extra_b, &cert.y, m_lp, ws)
            {
                return FeasResult::ProvenInfeasible;
            }
            if cert.x.len() >= p && cert.x[..p].iter().all(|v| v.is_finite()) {
                let cand: Vec<f64> = (0..p)
                    .map(|j| (cert.x[j] * inv_pre_scale).clamp(poly.lo[j], poly.hi[j]))
                    .collect();
                let raw_viol = max_raw_violation_eft(poly, extra_a, extra_b, &cand);
                if raw_viol <= 0.0 {
                    return FeasResult::PossiblyFeasible { witness: cand };
                }
                let mut best_cand = cand.clone();
                if let Some(scale) = build_scaled_shifted_rhs(poly, extra_a, extra_b, &cand, ws) {
                    ws.dual_lp
                        .reset_in_place(d, &c_obj, &ws.lp_a, &ws.lp_b_scaled);
                    ws.dual_lp.set_max_iters(fallback_iters);
                    let cert2 = ws.dual_lp.solve();
                    match cert2.status {
                        LpStatus::Optimal => {
                            let rho = cert2.x.get(p).copied().unwrap_or(0.0);
                            if rho.is_finite()
                                && rho < 0.0
                                && verify_dual_lp_farkas(poly, extra_a, extra_b, &cert2.y, m_lp, ws)
                            {
                                return FeasResult::ProvenInfeasible;
                            }
                            if cert2.x.len() >= p && cert2.x[..p].iter().all(|v| v.is_finite()) {
                                let mut cand2 = vec![0.0f64; p];
                                for j in 0..p {
                                    cand2[j] = (cand[j] + cert2.x[j] / scale)
                                        .clamp(poly.lo[j], poly.hi[j]);
                                }
                                if max_raw_violation_eft(poly, extra_a, extra_b, &cand2) < raw_viol
                                {
                                    best_cand = cand2;
                                }
                            }
                        }
                        LpStatus::Infeasible => {
                            if verify_dual_lp_farkas(poly, extra_a, extra_b, &cert2.y, m_lp, ws) {
                                return FeasResult::ProvenInfeasible;
                            }
                        }
                        LpStatus::Unbounded
                        | LpStatus::IterationLimit
                        | LpStatus::NumericalError => {}
                    }
                }
                FeasResult::PossiblyFeasible { witness: best_cand }
            } else {
                FeasResult::PossiblyFeasible {
                    witness: poly.box_center(),
                }
            }
        }
        LpStatus::Infeasible => {
            if verify_dual_lp_farkas(poly, extra_a, extra_b, &cert.y, m_lp, ws) {
                return FeasResult::ProvenInfeasible;
            }
            // Unverified infeasibility -> conservative fail-closed (never drop a branch!).
            FeasResult::PossiblyFeasible {
                witness: poly.box_center(),
            }
        }
        LpStatus::Unbounded | LpStatus::IterationLimit | LpStatus::NumericalError => {
            FeasResult::PossiblyFeasible {
                witness: poly.box_center(),
            }
        }
    }
}

/// Returns `true` ONLY when `poly` is mathematically proven empty by outward-rounded box bounds
/// or an independently verified Farkas certificate.
pub(crate) fn is_polytope_proven_empty(poly: &ParamPolytope, ws: &mut CertWorkspace) -> bool {
    matches!(
        check_polytope_feasibility(poly, &[], &[], None, ws),
        FeasResult::ProvenInfeasible
    )
}

/// Find an interior Chebyshev center `(theta_c, radius)` of `poly` (used by `builder.rs`).
/// Returns `None` if `poly` is proven infeasible or fails to yield a finite point.
pub fn find_polytope_center(
    poly: &ParamPolytope,
    ws: &mut CertWorkspace,
) -> Option<(Vec<f64>, f64)> {
    let p = poly.p;
    if p == 0 {
        return None;
    }
    for j in 0..p {
        if !(poly.lo[j].is_finite() && poly.hi[j].is_finite()) || poly.lo[j] > poly.hi[j] {
            return None;
        }
    }
    if poly.b_rhs.is_empty() {
        let mut r = f64::INFINITY;
        let mut c = Vec::with_capacity(p);
        for j in 0..p {
            c.push(0.5 * poly.lo[j] + 0.5 * poly.hi[j]);
            r = r.min(0.5 * (poly.hi[j] - poly.lo[j]));
        }
        return Some((c, r));
    }
    if p == 1 {
        let mut lb = poly.lo[0];
        let mut ub = poly.hi[0];
        for i in 0..poly.b_rhs.len() {
            let a0 = poly.a_rows[i];
            let b0 = poly.b_rhs[i];
            if a0 == 0.0 {
                if b0 < 0.0 {
                    return None;
                }
                continue;
            }
            let bound = b0 / a0;
            if !bound.is_finite() {
                return None;
            }
            if a0 > 0.0 {
                ub = ub.min(bound);
            } else {
                lb = lb.max(bound);
            }
        }
        if lb > ub + 1e-12 {
            return None;
        }
        let r = (0.5 * (ub - lb)).max(0.0);
        let c = (0.5 * lb + 0.5 * ub).clamp(poly.lo[0], poly.hi[0]);
        return Some((vec![c], r));
    }

    let d = p + 1;
    ws.lp_a.clear();
    ws.lp_b.clear();
    for i in 0..poly.b_rhs.len() {
        let row = &poly.a_rows[i * p..(i + 1) * p];
        let rhs = poly.b_rhs[i];
        if !rhs.is_finite() {
            return None;
        }
        let mut a_inf = 0.0f64;
        for &v in row {
            if !v.is_finite() {
                return None;
            }
            a_inf = a_inf.max(v.abs());
        }
        if a_inf == 0.0 {
            if rhs < 0.0 {
                return None;
            }
            continue;
        }
        let mut s2 = 0.0f64;
        for &v in row {
            let sv = v / a_inf;
            s2 = fmadd(sv, sv, s2);
        }
        let nrm = a_inf * s2.sqrt();
        if !(nrm.is_finite() && nrm > 0.0) {
            return None;
        }
        let inv_n = 1.0 / nrm;
        let bn = rhs * inv_n;
        if !(inv_n.is_finite() && bn.is_finite()) {
            return None;
        }
        for &v in row {
            let vn = v * inv_n;
            if !vn.is_finite() {
                return None;
            }
            ws.lp_a.push(vn);
        }
        ws.lp_a.push(1.0);
        ws.lp_b.push(bn);
    }
    let box_base = ws.lp_b.len();
    for j in 0..p {
        for k in 0..p {
            ws.lp_a.push(if k == j { 1.0 } else { 0.0 });
        }
        ws.lp_a.push(1.0);
        ws.lp_b.push(poly.hi[j]);
        for k in 0..p {
            ws.lp_a.push(if k == j { -1.0 } else { 0.0 });
        }
        ws.lp_a.push(1.0);
        ws.lp_b.push(-poly.lo[j]);
    }
    let m_lp = ws.lp_b.len();

    if d <= STACK_LP_MAX_D {
        let mut k0 = 0usize;
        let mut min_span = poly.hi[0] - poly.lo[0];
        for j in 1..p {
            let sp = poly.hi[j] - poly.lo[j];
            if sp < min_span {
                min_span = sp;
                k0 = j;
            }
        }
        ws.stack_lp.init_cheb_box(p, box_base, k0, &ws.lp_b);
        let out = ws
            .stack_lp
            .run_phase2(&ws.lp_a, &ws.lp_b, m_lp, STACK_LP_MAX_ITERS, |_| false);
        if out == StackLpOutcome::Optimal {
            let r = ws.stack_lp.x()[p];
            if r.is_finite() && r >= -1e-11 {
                let c: Vec<f64> = (0..p)
                    .map(|j| ws.stack_lp.x()[j].clamp(poly.lo[j], poly.hi[j]))
                    .collect();
                return Some((c, r.max(0.0)));
            }
            if r.is_finite() && r < -1e-9 {
                return None;
            }
        }
    }

    let mut c_obj = vec![0.0f64; d];
    c_obj[p] = -1.0;
    ws.dual_lp.reset_in_place(d, &c_obj, &ws.lp_a, &ws.lp_b);
    ws.dual_lp.set_max_iters(fallback_lp_max_iters(d));
    let cert = ws.dual_lp.solve();
    if cert.status == LpStatus::Optimal && cert.x.len() >= d {
        let r = cert.x[p];
        if r.is_finite() && r >= -1e-11 {
            let c: Vec<f64> = (0..p)
                .map(|j| cert.x[j].clamp(poly.lo[j], poly.hi[j]))
                .collect();
            return Some((c, r.max(0.0)));
        }
    }
    None
}

/// Triangular forward/backward solve `L D L^T x = rhs` mirroring `StackLdltState::solve_neg_ru`
/// identically while exporting intermediate forward vector `y = L^{-1} rhs` for componentwise
/// Higham forward-error bounds.
fn solve_rhs_with_y(
    st: &StackLdltState,
    rhs: &[f64],
    y_out: &mut [f64],
    x_out: &mut [f64],
) -> bool {
    let k = st.k;
    for i in 0..k {
        let mut s = rhs[i];
        let row = i * CERT_MAX_K;
        for j in 0..i {
            s = fmadd(-st.l[row + j], y_out[j], s);
        }
        if !s.is_finite() {
            return false;
        }
        y_out[i] = s;
    }
    for i in (0..k).rev() {
        let mut s = y_out[i] * st.d_inv[i];
        for t in (i + 1)..k {
            s = fmadd(-st.l[t * CERT_MAX_K + i], x_out[t], s);
        }
        if !s.is_finite() {
            return false;
        }
        x_out[i] = s;
    }
    true
}

/// Solve `L D L^T lam(theta) = -r_{u, W}(theta)` for affine `(lam_c0, lam_cth)` and componentwise
/// Higham triangular forward/backward error envelope `lam_err` valid across `poly`.
///
/// Componentwise propagation is diagonally scale-invariant (critical for ill-conditioned Hessians
/// such as `kappa(H) >= 1e5`), bounding both offline column-superposition rounding and online
/// `StackLdltState::solve_neg_ru` rounding on the identical bit-exact `(L, D^{-1})` factors.
fn solve_affine_lam_from_ru(
    qp: &SchurQpCore,
    st: &StackLdltState,
    poly: &ParamPolytope,
    th_abs_max: &[f64],
    ru_err: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let k = st.k;
    let p = poly.p;
    let m_pad = qp.m_pad;
    if k == 0 {
        return Some((Vec::new(), Vec::new(), Vec::new()));
    }
    for i in 0..k {
        if !(st.d[i].is_finite() && st.d[i] > CERT_PIVOT_DIAG_TOL && st.d_inv[i].is_finite()) {
            return None;
        }
        let row = i * CERT_MAX_K;
        for j in 0..i {
            if !st.l[row + j].is_finite() {
                return None;
            }
        }
    }

    let g_tri = gamma_safe(2 * k + 8)?;
    let g_p = gamma_safe(2 * p + 4)?;
    let up_tri = 1.0 + g_tri;

    let mut rhs = [0.0f64; CERT_MAX_K];
    let mut y_col = [0.0f64; CERT_MAX_K];
    let mut sol = [0.0f64; CERT_MAX_K];
    let mut y_asum = [0.0f64; CERT_MAX_K];

    // Constant column `lam_c0`.
    for r in 0..k {
        rhs[r] = -qp.ru0[st.act[r] as usize];
    }
    if !solve_rhs_with_y(st, &rhs[..k], &mut y_col[..k], &mut sol[..k]) {
        return None;
    }
    for r in 0..k {
        y_asum[r] = y_col[r].abs();
    }
    let lam_c0 = sol[..k].to_vec();

    // Parameter columns `lam_cth[r * p + d]`.
    let mut lam_cth = vec![0.0f64; k * p];
    for d in 0..p {
        let td_max = th_abs_max[d];
        if !td_max.is_finite() {
            return None;
        }
        for r in 0..k {
            rhs[r] = -qp.ru_t[d * m_pad + st.act[r] as usize];
        }
        if !solve_rhs_with_y(st, &rhs[..k], &mut y_col[..k], &mut sol[..k]) {
            return None;
        }
        for r in 0..k {
            lam_cth[r * p + d] = sol[r];
            y_asum[r] = fmadd(y_col[r].abs(), td_max, y_asum[r]);
        }
    }
    for r in 0..k {
        let ya = y_asum[r] * (1.0 + g_p);
        if !ya.is_finite() {
            return None;
        }
        y_asum[r] = ya;
    }

    let mut ru_asum = [0.0f64; CERT_MAX_K];
    let mut lam_asum = [0.0f64; CERT_MAX_K];
    let mut ru_row = vec![0.0f64; p];
    for r in 0..k {
        let ar = st.act[r] as usize;
        for d in 0..p {
            ru_row[d] = qp.ru_t[d * m_pad + ar];
        }
        ru_asum[r] = affine_abs_sum_ub(qp.ru0[ar], &ru_row, th_abs_max)?;
        let l_row = &lam_cth[r * p..(r + 1) * p];
        lam_asum[r] = affine_abs_sum_ub(lam_c0[r], l_row, th_abs_max)?;
    }

    let max_th_abs = th_abs_max.iter().copied().fold(0.0f64, f64::max);
    let tiny_eta = (((k + 2) * (p + 2)) as f64) * f64::MIN_POSITIVE * (1.0 + max_th_abs);
    if !tiny_eta.is_finite() {
        return None;
    }

    // Pass 1: Componentwise offline column-superposition error `|(lam_aff - lam_exact)_i|`.
    let mut ey_off = [0.0f64; CERT_MAX_K];
    let mut el_off = [0.0f64; CERT_MAX_K];
    for i in 0..k {
        let mut sum_le = 0.0f64;
        let mut sum_ly = 0.0f64;
        let row = i * CERT_MAX_K;
        for j in 0..i {
            let al = st.l[row + j].abs();
            sum_le = fmadd(al, ey_off[j], sum_le);
            sum_ly = fmadd(al, y_asum[j], sum_ly);
        }
        let v = (sum_le + g_tri * (ru_asum[i] + sum_ly) + tiny_eta) * up_tri;
        if !v.is_finite() {
            return None;
        }
        ey_off[i] = v;
    }
    for i in (0..k).rev() {
        let di_abs = st.d_inv[i].abs();
        let mut sum_le = 0.0f64;
        let mut sum_ll = 0.0f64;
        for t in (i + 1)..k {
            let al = st.l[t * CERT_MAX_K + i].abs();
            sum_le = fmadd(al, el_off[t], sum_le);
            sum_ll = fmadd(al, lam_asum[t], sum_ll);
        }
        let v = (fmadd(di_abs, ey_off[i], sum_le)
            + g_tri * fmadd(di_abs, y_asum[i], sum_ll)
            + tiny_eta)
            * up_tri;
        if !v.is_finite() {
            return None;
        }
        el_off[i] = v;
    }

    // Pass 2: Componentwise online `solve_neg_ru` error `|(lam_online - lam_exact)_i|`.
    let mut ey_on = [0.0f64; CERT_MAX_K];
    let mut el_on = [0.0f64; CERT_MAX_K];
    for i in 0..k {
        let ar = st.act[i] as usize;
        let mut sum_le = 0.0f64;
        let mut sum_ly = 0.0f64;
        let row = i * CERT_MAX_K;
        for j in 0..i {
            let al = st.l[row + j].abs();
            sum_le = fmadd(al, ey_on[j], sum_le);
            sum_ly = fmadd(al, y_asum[j] + ey_off[j] + ey_on[j], sum_ly);
        }
        let ru_hi = ru_asum[i] + ru_err[ar];
        let v = (ru_err[ar] + sum_le + g_tri * (ru_hi + sum_ly) + tiny_eta) * up_tri;
        if !v.is_finite() {
            return None;
        }
        ey_on[i] = v;
    }
    for i in (0..k).rev() {
        let di_abs = st.d_inv[i].abs();
        let mut sum_le = 0.0f64;
        let mut sum_ll = 0.0f64;
        for t in (i + 1)..k {
            let al = st.l[t * CERT_MAX_K + i].abs();
            sum_le = fmadd(al, el_on[t], sum_le);
            sum_ll = fmadd(al, lam_asum[t] + el_off[t] + el_on[t], sum_ll);
        }
        let yi_hi = y_asum[i] + ey_off[i] + ey_on[i];
        let v = (fmadd(di_abs, ey_on[i], sum_le) + g_tri * fmadd(di_abs, yi_hi, sum_ll) + tiny_eta)
            * up_tri;
        if !v.is_finite() {
            return None;
        }
        el_on[i] = v;
    }

    let mut lam_err = Vec::with_capacity(k);
    for i in 0..k {
        let er = (el_off[i] + el_on[i]) * (1.0 + 4.0 * UNIT_ROUND) + SUBNORMAL_MOAT;
        if !er.is_finite() {
            return None;
        }
        lam_err.push(er);
    }
    Some((lam_c0, lam_cth, lam_err))
}

/// Compute affine slack `s_j(theta) = r_{u, j}(theta) + sum_r M[act[r], j] lam_r(theta)
/// + M[j, j] lam_pending(theta)` and its conservative dynamic error envelope `e_s`.
#[allow(clippy::too_many_arguments)]
fn compute_affine_slack(
    qp: &SchurQpCore,
    st: &StackLdltState,
    j: usize,
    lam_c0: &[f64],
    lam_cth: &[f64],
    lam_err: &[f64],
    lam_pend_c0: f64,
    lam_pend_cth: &[f64],
    lam_pend_err: f64,
    has_pending: bool,
    th_abs_max: &[f64],
    ru_err_j: f64,
    out_cth: &mut [f64],
) -> Option<(f64, f64)> {
    let k = st.k;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;
    let g_s = gamma_safe(2 * k + 2 * p + 12)?;

    let mut s_c0 = qp.ru0[j];
    for d in 0..p {
        out_cth[d] = qp.ru_t[d * m_pad + j];
    }
    let mut abs_accum = affine_abs_sum_ub(s_c0, &out_cth[..p], th_abs_max)?;
    let mut err_prop = ru_err_j;

    for r in 0..k {
        let ar = st.act[r] as usize;
        let mij = qp.m_mat[ar * m_pad + j];
        let amij = mij.abs();
        s_c0 = fmadd(mij, lam_c0[r], s_c0);
        let lrow = &lam_cth[r * p..(r + 1) * p];
        for d in 0..p {
            out_cth[d] = fmadd(mij, lrow[d], out_cth[d]);
        }
        let l_abs = affine_abs_sum_ub(lam_c0[r], lrow, th_abs_max)?;
        abs_accum = fmadd(amij, l_abs, abs_accum);
        err_prop = fmadd(amij, lam_err[r], err_prop);
    }

    if has_pending {
        let mjj = qp.m_mat[j * m_pad + j];
        let amjj = mjj.abs();
        s_c0 = fmadd(mjj, lam_pend_c0, s_c0);
        for d in 0..p {
            out_cth[d] = fmadd(mjj, lam_pend_cth[d], out_cth[d]);
        }
        let lp_abs = affine_abs_sum_ub(lam_pend_c0, &lam_pend_cth[..p], th_abs_max)?;
        abs_accum = fmadd(amjj, lp_abs, abs_accum);
        err_prop = fmadd(amjj, lam_pend_err, err_prop);
    }

    let max_th = th_abs_max.iter().copied().fold(0.0f64, f64::max);
    let sub_s = (((k + 2) * (p + 2)) as f64) * SUBNORMAL_MOAT * (1.0 + max_th);
    if !(s_c0.is_finite() && out_cth[..p].iter().all(|v| v.is_finite()) && sub_s.is_finite()) {
        return None;
    }
    let s_err = (err_prop + g_s * abs_accum) * (1.0 + g_s) + sub_s;
    s_err.is_finite().then_some((s_c0, s_err))
}

/// Normalize `(a, b)` to unit L2 normal for split suggestions; returns `None` if degenerate.
fn normalize_hyperplane(a: &[f64], b: f64) -> Option<(Vec<f64>, f64)> {
    let mut n2 = 0.0f64;
    for &v in a {
        if !v.is_finite() {
            return None;
        }
        n2 = fmadd(v, v, n2);
    }
    if !(n2 > 1e-24 && n2.is_finite() && b.is_finite()) {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    let norm_a: Vec<f64> = a.iter().map(|&v| v * inv).collect();
    let norm_b = b * inv;
    if norm_a.iter().all(|v| v.is_finite()) && norm_b.is_finite() {
        Some((norm_a, norm_b))
    } else {
        None
    }
}

/// Build a fallback perpendicular-bisector split separating `center` and `witness`.
fn bisector_hyperplane(center: &[f64], witness: &[f64]) -> (Vec<f64>, f64) {
    let p = center.len();
    let mut diff = vec![0.0f64; p];
    let mut n2 = 0.0f64;
    for j in 0..p {
        let d = witness[j] - center[j];
        diff[j] = d;
        n2 = fmadd(d, d, n2);
    }
    if n2 > 1e-24 && n2.is_finite() {
        let inv = 1.0 / n2.sqrt();
        let mut rhs = 0.0f64;
        for j in 0..p {
            diff[j] *= inv;
            rhs = fmadd(diff[j], 0.5 * center[j] + 0.5 * witness[j], rhs);
        }
        if rhs.is_finite() {
            return (diff, rhs);
        }
    }
    let mut fallback = vec![0.0f64; p];
    if p > 0 {
        fallback[0] = 1.0;
    }
    (fallback, center.first().copied().unwrap_or(0.0))
}

/// Maximum deduplicated `iters == 0` critical hyperplanes retained for balanced split ranking.
const MAX_TOP_HINTS: usize = 6;

/// Record a triggered `iters == 0` critical hyperplane into the deduplicated Top-K pool
/// ranked by exact Euclidean distance `|na^T leaf_center - nb|` for unit normal `na`.
fn record_top_hint(
    top_hints: &mut Vec<(Vec<f64>, f64, f64)>,
    leaf_center: &[f64],
    raw_a: &[f64],
    raw_b: f64,
) {
    let Some((na, nb)) = normalize_hyperplane(raw_a, raw_b) else {
        return;
    };
    let mut dist = -nb;
    for j in 0..na.len() {
        dist = fmadd(na[j], leaf_center[j], dist);
    }
    let adist = dist.abs();
    if !adist.is_finite() {
        return;
    }
    for (ea, eb, _) in top_hints.iter() {
        let mut dot = 0.0f64;
        for j in 0..na.len() {
            dot = fmadd(na[j], ea[j], dot);
        }
        if dot.abs() > 0.9999 {
            let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
            if (nb - sgn * *eb).abs() <= 1e-6 * (1.0 + nb.abs() + eb.abs()) {
                return;
            }
        }
    }
    if top_hints.len() < MAX_TOP_HINTS {
        top_hints.push((na, nb, adist));
    } else if let Some((worst_idx, worst_d)) = top_hints
        .iter()
        .enumerate()
        .max_by(|(_, (_, _, da)), (_, (_, _, db))| da.total_cmp(db))
        .map(|(i, (_, _, d))| (i, *d))
    {
        if adist < worst_d {
            top_hints[worst_idx] = (na, nb, adist);
        }
    }
}

/// Borrow the closest `iters == 0` critical hyperplane from `top_hints`.
#[inline]
fn best_hint_from_top(top_hints: &[(Vec<f64>, f64, f64)]) -> Option<(&[f64], f64)> {
    top_hints
        .iter()
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(a, b, _)| (a.as_slice(), *b))
}

/// Export up to `MAX_TOP_HINTS` deduplicated unit critical hyperplanes ordered by distance to center.
fn push_path_hint(hints: &mut Vec<(Vec<f64>, f64)>, raw_a: &[f64], raw_b: f64) {
    if hints.len() >= 6 {
        return;
    }
    let Some((na, nb)) = normalize_hyperplane(raw_a, raw_b) else {
        return;
    };
    for (ea, eb) in hints.iter() {
        let mut dot = 0.0f64;
        for j in 0..na.len() {
            dot = fmadd(na[j], ea[j], dot);
        }
        if dot.abs() > 0.9999 {
            let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
            if (nb - sgn * *eb).abs() <= 1e-6 * (1.0 + nb.abs() + eb.abs()) {
                return;
            }
        }
    }
    hints.push((na, nb));
}

fn export_combined_hints(
    path_hints: &[(Vec<f64>, f64)],
    top_hints: &[(Vec<f64>, f64, f64)],
) -> Vec<(Vec<f64>, f64)> {
    let mut out: Vec<(Vec<f64>, f64)> = Vec::with_capacity(path_hints.len() + top_hints.len());
    for (a, b) in path_hints {
        out.push((a.clone(), *b));
    }
    for (a, b) in export_extra_hints(top_hints) {
        if out.len() >= 10 {
            break;
        }
        out.push((a, b));
    }
    out
}

fn export_extra_hints(top_hints: &[(Vec<f64>, f64, f64)]) -> Vec<(Vec<f64>, f64)> {
    let mut sorted: Vec<&(Vec<f64>, f64, f64)> = top_hints.iter().collect();
    sorted.sort_by(|a, b| a.2.total_cmp(&b.2));
    sorted
        .into_iter()
        .map(|(a, b, _)| (a.clone(), *b))
        .collect()
}

/// Choose the most informative split suggestion when `BudgetExceeded` fires.
fn choose_split_suggestion(
    leaf_center: &[f64],
    witness: &[f64],
    cand_a: &[f64],
    cand_b: f64,
    prev_hint: Option<(&[f64], f64)>,
    center_hint: Option<(&[f64], f64)>,
) -> (Vec<f64>, f64) {
    // Prefer a true critical hyperplane that strictly separates `leaf_center` from `witness`,
    // choosing the one closest to `leaf_center` for balanced partitioning.
    let hints = [
        normalize_hyperplane(cand_a, cand_b),
        prev_hint.and_then(|(a, b)| normalize_hyperplane(a, b)),
        center_hint.and_then(|(a, b)| normalize_hyperplane(a, b)),
    ];
    let mut best_sep: Option<(Vec<f64>, f64, f64)> = None;
    for (na, nb) in hints.into_iter().flatten() {
        let mut dc = -nb;
        let mut dw = -nb;
        for j in 0..na.len() {
            dc = fmadd(na[j], leaf_center[j], dc);
            dw = fmadd(na[j], witness[j], dw);
        }
        if dc.is_finite() && dw.is_finite() && (dc * dw <= 0.0) && (dc - dw).abs() > 1e-9 {
            let adc = dc.abs();
            if best_sep.as_ref().is_none_or(|(_, _, prev)| adc < *prev) {
                best_sep = Some((na, nb, adc));
            }
        }
    }
    if let Some((na, nb, _)) = best_sep {
        return (na, nb);
    }
    if let Some((na, nb)) = center_hint.and_then(|(a, b)| normalize_hyperplane(a, b)) {
        return (na, nb);
    }
    if let Some((na, nb)) = normalize_hyperplane(cand_a, cand_b) {
        return (na, nb);
    }
    bisector_hyperplane(leaf_center, witness)
}

enum BudgetActUpdate {
    KeepExisting,
    DropPos(usize),
    AddConstraint(u16),
}

#[inline]
fn phase0_crit_rhs(qp: &SchurQpCore, st: &CertState, r: usize) -> f64 {
    let ar = st.ldlt.act[r] as usize;
    let m_rr = qp.m_mat[ar * qp.m_pad + ar].max(1e-6);
    -st.lam_c0[r] + (0.5 * CERT_ZERO_TOL / m_rr).clamp(2e-13, 1e-11)
}

#[allow(clippy::too_many_arguments)]
fn build_budget_exceeded(
    ws: &mut CertWorkspace,
    st: &CertState,
    leaf_center: &[f64],
    witness: Vec<f64>,
    cand_a: &[f64],
    cand_b: f64,
    top_hints: &[(Vec<f64>, f64, f64)],
    act_update: BudgetActUpdate,
) -> CertOutcome {
    match act_update {
        BudgetActUpdate::KeepExisting => {}
        BudgetActUpdate::DropPos(r) => {
            ws.last_budget_act.clear();
            for (idx_a, &a_id) in st.ldlt.act[..st.ldlt.k].iter().enumerate() {
                if idx_a != r {
                    ws.last_budget_act.push(a_id);
                }
            }
            ws.last_budget_act.sort_unstable();
            ws.last_budget_act.dedup();
        }
        BudgetActUpdate::AddConstraint(add_j) => {
            ws.last_budget_act.clear();
            ws.last_budget_act
                .extend_from_slice(&st.ldlt.act[..st.ldlt.k]);
            if !ws.last_budget_act.contains(&add_j) {
                ws.last_budget_act.push(add_j);
            }
            ws.last_budget_act.sort_unstable();
            ws.last_budget_act.dedup();
        }
    }
    ws.last_touched_c = st.touched.clone();
    for &x in &ws.last_budget_act {
        if !ws.last_touched_c.contains(&x) {
            ws.last_touched_c.push(x);
        }
    }
    ws.last_touched_c.sort_unstable();
    let (sn, sr) = choose_split_suggestion(
        leaf_center,
        &witness,
        cand_a,
        cand_b,
        st.split_hint.as_ref().map(|(a, b)| (a.as_slice(), *b)),
        best_hint_from_top(top_hints),
    );
    CertOutcome::BudgetExceeded {
        witness_theta: witness,
        split_normal: sn,
        split_rhs: sr,
        extra_hints: export_combined_hints(&st.path_hints, top_hints),
    }
}

#[derive(Clone, Debug)]
struct CertState {
    poly: ParamPolytope,
    ldlt: Box<StackLdltState>,
    lam_c0: Vec<f64>,
    lam_cth: Vec<f64>,
    lam_err: Vec<f64>,
    in_phase0: bool,
    pending_add: Option<u16>,
    lam_pend_c0: f64,
    lam_pend_cth: Vec<f64>,
    lam_pend_err: f64,
    pending_s_aff_ub: f64,
    just_partial: bool,
    reset_lam_c0: Vec<f64>,
    reset_lam_cth: Vec<f64>,
    reset_lam_err: Vec<f64>,
    reset_zero_a: Vec<f64>,
    reset_zero_b: Vec<f64>,
    res_diff: Vec<f64>,
    iters: u32,
    witness: Vec<f64>,
    wit_checked: bool,
    split_hint: Option<(Vec<f64>, f64)>,
    path_hints: Vec<(Vec<f64>, f64)>,
    touched: Vec<u16>,
}

/// Offline proof that a reachable terminal state `st` unconditionally satisfies the online `O(k)`
/// fast-accept guard in [`super::CertifiedActiveSetTree::eval_with_ws`] for ALL `theta in st.poly`.
fn terminal_state_fast_accept_certified(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    st: &CertState,
    th_abs_max: &[f64],
    ru_err: &[f64],
) -> bool {
    if qp.n_eq != 0 || !qp.well_conditioned_ru {
        return false;
    }
    let h_cr_eff = if qp.h_cond_ratio.is_finite() {
        qp.h_cond_ratio.max(1e-12)
    } else {
        return false;
    };
    if h_cr_eff <= 0.0 {
        return false;
    }
    let k = st.ldlt.k;
    if k == 0 {
        return true;
    }
    let cond_r = if st.iters == 0 {
        pf.cond_ratio_lb
    } else {
        st.ldlt.cond_ratio_lb_fast(qp)
    };
    if !(cond_r.is_finite() && cond_r >= 1e-4) {
        return false;
    }

    let n = qp.raw.n;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;

    let mut max_lam_ub = 1.0f64;
    let mut lam_l1_ub = 0.0f64;
    let mut m_form_err_scale = 0.0f64;
    let mut max_act_ru_ub = 0.0f64;
    let mut max_act_res_ub = 0.0f64;
    let mut ru_row = vec![0.0f64; p];
    let mut s_cth_tmp = vec![0.0f64; p];

    for r in 0..k {
        let ar = st.ldlt.act[r] as usize;
        let lrow = &st.lam_cth[r * p..(r + 1) * p];
        let Some(l_mag) = affine_box_abs_ub(st.lam_c0[r], lrow, &st.poly.lo, &st.poly.hi) else {
            return false;
        };
        let l_ub = (l_mag + st.lam_err[r]) * (1.0 + 4.0 * UNIT_ROUND);
        if !l_ub.is_finite() {
            return false;
        }
        if l_ub > max_lam_ub {
            max_lam_ub = l_ub;
        }
        lam_l1_ub += l_ub;
        m_form_err_scale = fmadd(qp.g_err_ub[ar], l_ub, m_form_err_scale);

        for d in 0..p {
            ru_row[d] = qp.ru_t[d * m_pad + ar];
        }
        let Some(ru_mag) = affine_box_abs_ub(qp.ru0[ar], &ru_row, &st.poly.lo, &st.poly.hi) else {
            return false;
        };
        let ru_ub = (ru_mag + ru_err[ar]) * (1.0 + 4.0 * UNIT_ROUND);
        if !ru_ub.is_finite() {
            return false;
        }
        if ru_ub > max_act_ru_ub {
            max_act_ru_ub = ru_ub;
        }

        let Some((sc0, serr)) = compute_affine_slack(
            qp,
            &st.ldlt,
            ar,
            &st.lam_c0,
            &st.lam_cth,
            &st.lam_err,
            0.0,
            &st.lam_pend_cth,
            0.0,
            false,
            th_abs_max,
            ru_err[ar],
            &mut s_cth_tmp,
        ) else {
            return false;
        };
        let Some(s_mag) = affine_box_abs_ub(sc0, &s_cth_tmp[..p], &st.poly.lo, &st.poly.hi) else {
            return false;
        };
        let sr_ub = (s_mag + serr) * (1.0 + 4.0 * UNIT_ROUND);
        if !sr_ub.is_finite() {
            return false;
        }
        if sr_ub > max_act_res_ub {
            max_act_res_ub = sr_ub;
        }
    }

    let up = 1.0 + ((k + 2) as f64) * f64::EPSILON;
    lam_l1_ub *= up;
    m_form_err_scale *= up;
    if !(max_lam_ub < 1e4 && lam_l1_ub.is_finite() && m_form_err_scale.is_finite()) {
        return false;
    }
    let ru_scale = if qp.max_ru_est.is_finite() {
        max_act_ru_ub.max(qp.max_ru_est)
    } else {
        return false;
    };

    let m_cancel_ub = ((k + 2) as f64) * f64::EPSILON * (qp.max_m_abs * lam_l1_ub);
    let stat_backsub_ub =
        ((n + k + 2) as f64) * f64::EPSILON * (qp.a_inf_norm.max(1.0) * lam_l1_ub) / h_cr_eff;
    let act_comp_ub = ((k + 2) as f64)
        * f64::EPSILON
        * ((k as f64) / cond_r)
        * (1.0 + ru_scale)
        * (1.0 + max_lam_ub);
    let m_form_ub = m_form_err_scale * qp.a_inf_norm * (1.0 + max_lam_ub);
    let act_res_comp_ub = max_act_res_ub * (1.0 + max_lam_ub);

    max_act_res_ub <= 1e-11
        && act_res_comp_ub.is_finite()
        && act_res_comp_ub <= 1e-10
        && m_cancel_ub.is_finite()
        && m_cancel_ub <= 1e-12
        && stat_backsub_ub.is_finite()
        && stat_backsub_ub <= 1e-12
        && act_comp_ub.is_finite()
        && act_comp_ub <= 1e-12
        && m_form_ub.is_finite()
        && m_form_ub <= 1e-12
}

struct CertCtx<'a> {
    qp: &'a SchurQpCore,
    ru_err: &'a [f64],
    p: usize,
    iter_budget: u32,
    leaf_center: &'a [f64],
}

struct PendingStepInput<'a> {
    poly: &'a ParamPolytope,
    ldlt: &'a StackLdltState,
    lam_c0: &'a [f64],
    lam_cth: &'a [f64],
    lam_err: &'a [f64],
    j_star: u16,
    s_c0: f64,
    s_cth: &'a [f64],
    s_err: f64,
    lam_pend_c0: f64,
    lam_pend_cth: &'a [f64],
    lam_pend_err: f64,
    pending_s_aff_ub: f64,
    just_partial: bool,
    reset_lam_c0: &'a [f64],
    reset_lam_cth: &'a [f64],
    reset_lam_err: &'a [f64],
    reset_zero_a: &'a [f64],
    reset_zero_b: &'a [f64],
    res_diff: &'a [f64],
    cur_iters: u32,
    witness: &'a [f64],
    split_hint: Option<&'a (Vec<f64>, f64)>,
    path_hints: &'a [(Vec<f64>, f64)],
    touched: &'a [u16],
}

/// Soundly compute an outward-rounded componentwise upper bound on `|M_W^{-1}| * v` for
/// nonnegative `v[..k]` using the already-factored `L D L^T` in `ldlt`, where `M_W` is the exact
/// Schur Gram submatrix on `ldlt.act[..k]`.
///
/// Computes exact `k` columns `col_j = solve(L D L^T, e_j)` and bounds `E_R = I - M_W X` so
/// `M_W^{-1} = X (I - E_R)^{-1}` yields a rigorous Neumann-series upper bound.
fn bound_m_inv_abs_mul(
    qp: &SchurQpCore,
    ldlt: &StackLdltState,
    v: &[f64],
    out: &mut [f64; CERT_MAX_K],
) -> bool {
    let k = ldlt.k;
    if k == 0 {
        return true;
    }
    let m_pad = qp.m_pad;
    let Some(g_k) = gamma_safe(k + 8) else {
        return false;
    };
    let mut x_mat = [0.0f64; CERT_MAX_K * CERT_MAX_K];
    let mut rhs = [0.0f64; CERT_MAX_K];
    let mut y = [0.0f64; CERT_MAX_K];
    let mut sol = [0.0f64; CERT_MAX_K];
    for j in 0..k {
        rhs[..k].fill(0.0);
        rhs[j] = 1.0;
        if !solve_rhs_with_y(ldlt, &rhs[..k], &mut y[..k], &mut sol[..k]) {
            return false;
        }
        for i in 0..k {
            if !sol[i].is_finite() {
                return false;
            }
            x_mat[i * CERT_MAX_K + j] = sol[i];
        }
    }

    let mut rho = 0.0f64;
    for i in 0..k {
        let ai = ldlt.act[i] as usize;
        let mut row_err_sum = 0.0f64;
        for j in 0..k {
            let mut dot = 0.0f64;
            let mut adot = 0.0f64;
            for t in 0..k {
                let at = ldlt.act[t] as usize;
                let mij = qp.m_mat[ai * m_pad + at];
                let xtj = x_mat[t * CERT_MAX_K + j];
                dot = fmadd(mij, xtj, dot);
                adot = fmadd(mij.abs(), xtj.abs(), adot);
            }
            let target = if i == j { 1.0 } else { 0.0 };
            let entry_ub = (dot - target).abs() + g_k * (adot + target) + SUBNORMAL_MOAT;
            if !entry_ub.is_finite() {
                return false;
            }
            row_err_sum += entry_ub;
        }
        let row_err_ub = row_err_sum * (1.0 + g_k) + SUBNORMAL_MOAT;
        if !row_err_ub.is_finite() {
            return false;
        }
        if row_err_ub > rho {
            rho = row_err_ub;
        }
    }
    if !(rho.is_finite() && rho < 0.25) {
        return false;
    }
    let neumann = (rho / (1.0 - rho)) * (1.0 + 4.0 * UNIT_ROUND);
    if !neumann.is_finite() {
        return false;
    }
    let mut v_inf = 0.0f64;
    for &vj in &v[..k] {
        if !(vj.is_finite() && vj >= 0.0) {
            return false;
        }
        if vj > v_inf {
            v_inf = vj;
        }
    }
    for i in 0..k {
        let mut s = 0.0f64;
        let mut row_x1 = 0.0f64;
        for (j, &vj) in v[..k].iter().enumerate() {
            let ax = x_mat[i * CERT_MAX_K + j].abs();
            s = fmadd(ax, vj, s);
            row_x1 += ax;
        }
        let tot = (s + neumann * row_x1 * v_inf) * (1.0 + g_k) + SUBNORMAL_MOAT;
        if !tot.is_finite() {
            return false;
        }
        out[i] = tot;
    }
    true
}

struct StepScratch<'a> {
    stack: &'a mut Vec<CertState>,
    max_iters_seen: &'a mut u32,
    max_k_seen: &'a mut u16,
    all_fast_accept: &'a mut bool,
    top_hints: &'a [(Vec<f64>, f64, f64)],
    ws: &'a mut CertWorkspace,
    extra_a: &'a mut Vec<f64>,
    extra_b: &'a mut Vec<f64>,
    p_dir: &'a mut [f64; CERT_MAX_K],
    y_buf: &'a mut [f64; CERT_MAX_K],
}

/// Expand a Phase 1B pending constraint step (`full_step` + `partial / degenerate-exchange`
/// branches) for `inp.j_star` on `inp.poly`, pushing all reachable next-iteration states onto
/// `sc.stack`.
///
/// Called both inline from Phase 1A (`just_partial == false`, reusing the already-computed affine
/// slack `(s_c0, s_cth, s_err)` with zero intermediate `CertState` push/pop/clone) and from
/// Phase 1B (`just_partial == true`).
fn expand_pending_step(
    ctx: &CertCtx<'_>,
    inp: &PendingStepInput<'_>,
    poly_cache_gen: &mut u64,
    sc: &mut StepScratch<'_>,
) -> Result<(), CertOutcome> {
    let qp = ctx.qp;
    let p = ctx.p;
    let k = inp.ldlt.k;
    let th_abs_max = inp.poly.th_abs_max();

    // Compute theta-independent dual direction `p = -M_{WW}^{-1} m_{W, j*}` and pivot `d_new`.
    // Because `StackLdltState` and `solve_add_direction` use static `empqp_core::cpu::fmadd`
    // with zero dependence on `theta`, `(d_new, p_dir)` are bit-exact identical between online
    // and offline execution (no theta-dependent gray band exists on `d_new` or `p_dir`).
    let Some(d_new) = inp
        .ldlt
        .solve_add_direction(qp, inp.j_star, sc.p_dir, sc.y_buf)
    else {
        return Err(CertOutcome::Uncertified {
            reason: "solve_add_direction_failed",
        });
    };
    if !d_new.is_finite() || !sc.p_dir[..k].iter().all(|v| v.is_finite()) {
        return Err(CertOutcome::Uncertified {
            reason: "nonfinite_add_direction",
        });
    }
    let Some(g_upd) = gamma_safe(2 * p + 12) else {
        return Err(CertOutcome::Uncertified {
            reason: "p_too_large_for_gamma",
        });
    };
    let max_th = th_abs_max.iter().copied().fold(0.0f64, f64::max);
    let sub_th = ((p + 2) as f64) * SUBNORMAL_MOAT * (1.0 + max_th);
    if !sub_th.is_finite() {
        return Err(CertOutcome::Uncertified {
            reason: "nonfinite_theta_moat",
        });
    }

    let is_indep = d_new > CERT_PIVOT_DIAG_TOL;
    let mut blocking_r: Vec<usize> = Vec::with_capacity(k);
    for (r, &pr) in sc.p_dir[..k].iter().enumerate() {
        if pr < -BLOCKING_DIR_TOL {
            blocking_r.push(r);
        }
    }

    if !is_indep && blocking_r.is_empty() {
        if inp.cur_iters + 1 > ctx.iter_budget {
            sc.ws.last_budget_act.clear();
            sc.ws
                .last_budget_act
                .extend_from_slice(&inp.ldlt.act[..inp.ldlt.k]);
            if !sc.ws.last_budget_act.contains(&inp.j_star) {
                sc.ws.last_budget_act.push(inp.j_star);
            }
            sc.ws.last_budget_act.sort_unstable();
            sc.ws.last_budget_act.dedup();
            sc.ws.last_touched_c = inp.touched.to_vec();
            for &x in &sc.ws.last_budget_act {
                if !sc.ws.last_touched_c.contains(&x) {
                    sc.ws.last_touched_c.push(x);
                }
            }
            sc.ws.last_touched_c.sort_unstable();
            let (sn, sr) = choose_split_suggestion(
                ctx.leaf_center,
                inp.witness,
                inp.s_cth,
                -inp.s_c0 - 0.5 * CERT_ZERO_TOL,
                inp.split_hint.map(|(a, b)| (a.as_slice(), *b)),
                best_hint_from_top(sc.top_hints),
            );
            return Err(CertOutcome::BudgetExceeded {
                witness_theta: inp.witness.to_vec(),
                split_normal: sn,
                split_rhs: sr,
                extra_hints: export_combined_hints(inp.path_hints, sc.top_hints),
            });
        }
        // Dual-verified Farkas primal-infeasibility terminal state: must match BOTH online
        // `verify_primal_infeasible_dependent_step` AND `verify_farkas_infeasible_at_theta_eft`
        // (including `s_j < -CERT_ZERO_TOL` when `inp.just_partial`), guaranteeing 100% online
        // determinism with 0 fallbacks and 0 budget violations.
        if !verify_primal_infeasible_dependent_step(qp, inp.ldlt, inp.j_star, d_new, sc.p_dir) {
            return Err(CertOutcome::Uncertified {
                reason: "near_singular_dependent_step",
            });
        }

        let Some(g_form) = gamma_safe(2 * k + 2 * p + 12) else {
            return Err(CertOutcome::Uncertified {
                reason: "infeasible_farkas_margin_uncertified",
            });
        };
        let j_idx = inp.j_star as usize;
        let m_pad = qp.m_pad;

        // Build exact affine Farkas RHS `g_ray(theta) = g_c0 + g_cth^T theta`, conservative
        // coefficient-formation error `g_form_err`, and box upper bound `ray_abs_ub >= ray_abs(theta)`.
        let mut g_c0: f64;
        let mut g_cth = vec![0.0f64; p];
        let mut ray_abs_ub: f64;
        let mut g_term_abs_ub: f64;
        let mut row_tmp = vec![0.0f64; p];

        if qp.n_eq == 0 {
            let bj = qp.raw.b[j_idx];
            let bth_j = &qp.raw.b_th[j_idx * p..(j_idx + 1) * p];
            g_c0 = bj;
            g_cth.copy_from_slice(bth_j);
            let Some(aj_ub) = affine_box_abs_ub(bj, bth_j, &inp.poly.lo, &inp.poly.hi) else {
                return Err(CertOutcome::Uncertified {
                    reason: "infeasible_farkas_margin_uncertified",
                });
            };
            let Some(aj_sum) = affine_abs_sum_ub(bj, bth_j, &th_abs_max) else {
                return Err(CertOutcome::Uncertified {
                    reason: "infeasible_farkas_margin_uncertified",
                });
            };
            ray_abs_ub = aj_ub;
            g_term_abs_ub = aj_sum;
            for r in 0..k {
                let pr = sc.p_dir[r].max(0.0);
                if pr == 0.0 {
                    continue;
                }
                let ar = inp.ldlt.act[r] as usize;
                let br = qp.raw.b[ar];
                let bth_r = &qp.raw.b_th[ar * p..(ar + 1) * p];
                g_c0 = fmadd(pr, br, g_c0);
                for d in 0..p {
                    g_cth[d] = fmadd(pr, bth_r[d], g_cth[d]);
                }
                let Some(ar_ub) = affine_box_abs_ub(br, bth_r, &inp.poly.lo, &inp.poly.hi) else {
                    return Err(CertOutcome::Uncertified {
                        reason: "infeasible_farkas_margin_uncertified",
                    });
                };
                let Some(ar_sum) = affine_abs_sum_ub(br, bth_r, &th_abs_max) else {
                    return Err(CertOutcome::Uncertified {
                        reason: "infeasible_farkas_margin_uncertified",
                    });
                };
                ray_abs_ub = fmadd(pr, ar_ub, ray_abs_ub);
                g_term_abs_ub = fmadd(pr, ar_sum, g_term_abs_ub);
            }
        } else {
            let ruj = qp.ru0[j_idx];
            for d in 0..p {
                row_tmp[d] = qp.ru_t[d * m_pad + j_idx];
            }
            g_c0 = ruj;
            g_cth.copy_from_slice(&row_tmp);
            let Some(aj_ub) = affine_box_abs_ub(ruj, &row_tmp, &inp.poly.lo, &inp.poly.hi) else {
                return Err(CertOutcome::Uncertified {
                    reason: "infeasible_farkas_margin_uncertified",
                });
            };
            let Some(aj_sum) = affine_abs_sum_ub(ruj, &row_tmp, &th_abs_max) else {
                return Err(CertOutcome::Uncertified {
                    reason: "infeasible_farkas_margin_uncertified",
                });
            };
            ray_abs_ub = aj_ub;
            g_term_abs_ub = aj_sum;
            for r in 0..k {
                let pr = sc.p_dir[r].max(0.0);
                if pr == 0.0 {
                    continue;
                }
                let ar = inp.ldlt.act[r] as usize;
                let rur = qp.ru0[ar];
                for d in 0..p {
                    row_tmp[d] = qp.ru_t[d * m_pad + ar];
                }
                g_c0 = fmadd(pr, rur, g_c0);
                for d in 0..p {
                    g_cth[d] = fmadd(pr, row_tmp[d], g_cth[d]);
                }
                let Some(ar_ub) = affine_box_abs_ub(rur, &row_tmp, &inp.poly.lo, &inp.poly.hi)
                else {
                    return Err(CertOutcome::Uncertified {
                        reason: "infeasible_farkas_margin_uncertified",
                    });
                };
                let Some(ar_sum) = affine_abs_sum_ub(rur, &row_tmp, &th_abs_max) else {
                    return Err(CertOutcome::Uncertified {
                        reason: "infeasible_farkas_margin_uncertified",
                    });
                };
                ray_abs_ub = fmadd(pr, ar_ub, ray_abs_ub);
                g_term_abs_ub = fmadd(pr, ar_sum, g_term_abs_ub);
            }
        }

        ray_abs_ub *= 1.0 + g_form;
        let g_form_err = g_form * g_term_abs_ub + ((k + 2) as f64) * sub_th;
        let farkas_err_ub = ((2.0 * ((k + 2) as f64)) * f64::EPSILON * ray_abs_ub
            + 4.0 * f64::MIN_POSITIVE)
            * (1.0 + 4.0 * UNIT_ROUND);
        if !(g_c0.is_finite()
            && g_cth.iter().all(|v| v.is_finite())
            && ray_abs_ub.is_finite()
            && g_form_err.is_finite()
            && farkas_err_ub.is_finite())
        {
            return Err(CertOutcome::Uncertified {
                reason: "infeasible_farkas_margin_uncertified",
            });
        }

        let p1_s = qp.daqp_p1_scale[j_idx];
        let j_tol_lo = (CERT_ZERO_TOL / p1_s) * (1.0 - 4.0 * UNIT_ROUND);
        let j_tol_hi = (CERT_ZERO_TOL / p1_s) * (1.0 + 4.0 * UNIT_ROUND);
        let req_margin = (0.5 * j_tol_hi).max(4.0 * farkas_err_ub);

        // Condition A (0 LP): when `!inp.just_partial`, online enters only on
        // `s_j_online * p1_s < -CERT_ZERO_TOL` (so `s_j_online < -j_tol_lo`), hence
        // `g_ray_online <= s_j_online + s_err + delta_ub + farkas_err_ub` strictly certifies
        // `g_ray_online < -req_margin` whenever
        // `s_err + delta_ub + farkas_err_ub + req_margin <= j_tol_lo` (even on Benders boundaries).
        let mut farkas_certified = false;
        if !inp.just_partial {
            let delta_c0 = g_c0 - inp.s_c0;
            let mut delta_mag = g_c0.abs() + inp.s_c0.abs();
            for d in 0..p {
                row_tmp[d] = g_cth[d] - inp.s_cth[d];
                delta_mag = fmadd(
                    g_cth[d].abs() + inp.s_cth[d].abs(),
                    th_abs_max[d],
                    delta_mag,
                );
            }
            let delta_box_ub =
                affine_box_upper_bound(delta_c0, &row_tmp, &inp.poly.lo, &inp.poly.hi);
            let delta_ub = delta_box_ub + g_form_err + 4.0 * UNIT_ROUND * delta_mag + sub_th;
            let total_need = inp.s_err + delta_ub.max(0.0) + farkas_err_ub + req_margin;
            if delta_ub.is_finite()
                && total_need.is_finite()
                && total_need <= j_tol_lo * (1.0 - 8.0 * UNIT_ROUND)
            {
                farkas_certified = true;
            }
        }

        // Condition B (box / 1-LP fallback for `inp.just_partial` or large-scale / ill-conditioned
        // cells): prove BOTH `s_j_online * p1_s < -CERT_ZERO_TOL` (when `inp.just_partial`) AND
        // `g_ray_online < -req_margin` uniformly over `inp.poly`.
        if !farkas_certified {
            let slack_ok = if !inp.just_partial {
                true
            } else {
                let s_box_ub =
                    affine_box_upper_bound(inp.s_c0, &inp.s_cth[..p], &inp.poly.lo, &inp.poly.hi);
                let s_lim = -j_tol_hi - inp.s_err;
                let s_pad = 4.0 * UNIT_ROUND * (j_tol_hi + inp.s_err) + SUBNORMAL_MOAT;
                if s_box_ub.is_finite() && s_box_ub < s_lim - s_pad {
                    true
                } else {
                    proven_affine_max_bound_1lp(inp.poly, &inp.s_cth[..p], inp.s_c0, sc.ws)
                        .is_some_and(|s_max| s_max.is_finite() && s_max < s_lim - s_pad)
                }
            };
            if slack_ok {
                let g_box_ub = affine_box_upper_bound(g_c0, &g_cth, &inp.poly.lo, &inp.poly.hi);
                let g_lim = -req_margin - g_form_err - farkas_err_ub;
                let g_pad =
                    4.0 * UNIT_ROUND * (req_margin + g_form_err + farkas_err_ub) + SUBNORMAL_MOAT;
                if (g_box_ub.is_finite() && g_box_ub < g_lim - g_pad)
                    || proven_affine_max_bound_1lp(inp.poly, &g_cth, g_c0, sc.ws)
                        .is_some_and(|g_max| g_max.is_finite() && g_max < g_lim - g_pad)
                {
                    farkas_certified = true;
                }
            }
        }

        if farkas_certified {
            *sc.max_iters_seen = (*sc.max_iters_seen).max(inp.cur_iters + 1);
            *sc.max_k_seen = (*sc.max_k_seen).max(k as u16);
            *sc.all_fast_accept = false;
            return Ok(());
        }
        return Err(CertOutcome::Uncertified {
            reason: "infeasible_farkas_margin_uncertified",
        });
    }

    // Precompute affine blocking ratios `w_r(theta) = lam_cur[r](theta) / (-p_r)` and moats.
    let n_blk = blocking_r.len();
    let mut w_c0 = Vec::with_capacity(n_blk);
    let mut w_cth = Vec::with_capacity(n_blk * p);
    let mut w_err = Vec::with_capacity(n_blk);
    let mut w_abs_ub = Vec::with_capacity(n_blk);
    let mut w_abs_sum = Vec::with_capacity(n_blk);

    for &r in &blocking_r {
        let neg_pr = -sc.p_dir[r];
        let inv_np = 1.0 / neg_pr;
        let wc0 = inp.lam_c0[r] * inv_np;
        let lrow = &inp.lam_cth[r * p..(r + 1) * p];
        let w_start = w_cth.len();
        for &lv in lrow {
            w_cth.push(lv * inv_np);
        }
        let Some(w_asum) = affine_abs_sum_ub(wc0, &w_cth[w_start..w_start + p], &th_abs_max) else {
            return Err(CertOutcome::Uncertified {
                reason: "nonfinite_w_abs",
            });
        };
        let Some(w_mag) = affine_box_abs_ub(
            wc0,
            &w_cth[w_start..w_start + p],
            &inp.poly.lo,
            &inp.poly.hi,
        ) else {
            return Err(CertOutcome::Uncertified {
                reason: "nonfinite_w_mag",
            });
        };
        let base_w_err = inp.lam_err[r] / neg_pr;
        let ew =
            base_w_err * (1.0 + 8.0 * UNIT_ROUND) + (4.0 * UNIT_ROUND + g_upd) * w_asum + sub_th;
        if !(wc0.is_finite() && ew.is_finite()) {
            return Err(CertOutcome::Uncertified {
                reason: "nonfinite_blocking_ratio",
            });
        }
        w_c0.push(wc0);
        w_err.push(ew);
        w_abs_ub.push(w_mag);
        w_abs_sum.push(w_asum);
    }

    // Precompute affine full-step length `t_full(theta) = -s_j(theta) / d_new` + error moat.
    let mut tf_c0 = 0.0f64;
    let mut tf_cth = vec![0.0f64; p];
    let mut tf_err = 0.0f64;

    if is_indep {
        // Rigorously bound any positive slack drift `s_j(theta) > 0` before using
        // `t_full_aff(theta) = -s_j(theta) / d_new` to model `(-s_j).max(0.0) / d_new`.
        let clamp_pad = if !inp.just_partial {
            (inp.pending_s_aff_ub + inp.s_err).max(0.0)
        } else {
            let cand_ub = (inp.pending_s_aff_ub.max(0.0) + 4.0 * inp.s_err).max(0.0);
            let s_ub =
                affine_box_upper_bound(inp.s_c0, &inp.s_cth[..p], &inp.poly.lo, &inp.poly.hi);
            if s_ub <= cand_ub {
                s_ub.max(0.0)
            } else {
                let Some(s_mag) =
                    affine_box_abs_ub(inp.s_c0, &inp.s_cth[..p], &inp.poly.lo, &inp.poly.hi)
                else {
                    return Err(CertOutcome::Uncertified {
                        reason: "nonfinite_s_mag",
                    });
                };
                let max_allowed = 1e-4 * (1.0 + s_mag);
                let proven_pad = if let Some(max_ub) =
                    proven_affine_max_bound_1lp(inp.poly, &inp.s_cth[..p], inp.s_c0, sc.ws)
                {
                    (max_ub.is_finite() && max_ub <= max_allowed).then_some(max_ub.max(0.0))
                } else {
                    // Safe fallback when `p > STACK_LP_MAX_D` or simplex did not reach `Optimal`.
                    sc.extra_a.clear();
                    sc.extra_b.clear();
                    for d in 0..p {
                        sc.extra_a.push(-inp.s_cth[d]);
                    }
                    sc.extra_b.push(0.0);
                    let ladder = [
                        0.0,
                        cand_ub,
                        16.0 * cand_ub,
                        1e-11,
                        1e-9,
                        1e-6 * (1.0 + s_mag),
                        max_allowed,
                    ];
                    let mut found: Option<f64> = None;
                    let mut prev_t = -1.0f64;
                    for &thresh in &ladder {
                        if !thresh.is_finite() || thresh <= prev_t {
                            continue;
                        }
                        prev_t = thresh;
                        let rhs_up = (inp.s_c0 - thresh)
                            + 2.0 * UNIT_ROUND * (inp.s_c0.abs() + thresh)
                            + SUBNORMAL_MOAT;
                        if !rhs_up.is_finite() {
                            continue;
                        }
                        sc.extra_b[0] = rhs_up;
                        if matches!(
                            check_state_feasibility(
                                inp.poly,
                                sc.extra_a,
                                sc.extra_b,
                                Some(inp.witness),
                                poly_cache_gen,
                                sc.ws,
                            ),
                            FeasResult::ProvenInfeasible
                        ) {
                            found = Some(thresh);
                            break;
                        }
                    }
                    found
                };
                let Some(pad) = proven_pad else {
                    return Err(CertOutcome::Uncertified {
                        reason: "positive_pending_slack_drift",
                    });
                };
                pad
            }
        };

        let inv_dn = 1.0 / d_new;
        tf_c0 = -inp.s_c0 * inv_dn;
        for d in 0..p {
            tf_cth[d] = -inp.s_cth[d] * inv_dn;
        }
        let Some(t_asum) = affine_abs_sum_ub(tf_c0, &tf_cth, &th_abs_max) else {
            return Err(CertOutcome::Uncertified {
                reason: "nonfinite_tfull_abs",
            });
        };
        let base_tf_err = (inp.s_err + clamp_pad) / d_new;
        tf_err =
            base_tf_err * (1.0 + 8.0 * UNIT_ROUND) + (4.0 * UNIT_ROUND + g_upd) * t_asum + sub_th;
        if !(tf_c0.is_finite() && tf_err.is_finite()) {
            return Err(CertOutcome::Uncertified {
                reason: "nonfinite_tfull",
            });
        }
    }

    // (a) Full-step branch (`is_indep && t_full(theta) <= w_r(theta) + tf_err + w_err[r]`).
    //     Uses O(p) box screening to skip redundant/infeasible cuts and bypass LP when empty.
    sc.ws.want_warm_base = n_blk >= 2;
    if is_indep {
        sc.extra_a.clear();
        sc.extra_b.clear();
        let mut full_box_pruned = false;
        for bi in 0..n_blk {
            let wrow = &w_cth[bi * p..(bi + 1) * p];
            let row_start = sc.extra_a.len();
            for d in 0..p {
                sc.extra_a.push(tf_cth[d] - wrow[d]);
            }
            let diff_row = &sc.extra_a[row_start..row_start + p];
            let Some(rhs) = diff_rhs_up(w_c0[bi], tf_c0, tf_err, w_err[bi], diff_row, &th_abs_max)
            else {
                return Err(CertOutcome::Uncertified {
                    reason: "nonfinite_pair_rhs",
                });
            };
            if let Some(lb) = box_affine_lower_bound(diff_row, &inp.poly.lo, &inp.poly.hi) {
                if lb > rhs {
                    full_box_pruned = true;
                    break;
                }
            }
            if let Some(ub) = box_affine_upper_bound(diff_row, &inp.poly.lo, &inp.poly.hi) {
                if ub <= rhs {
                    sc.extra_a.truncate(row_start);
                    continue;
                }
            }
            sc.extra_b.push(rhs);
        }

        if !full_box_pruned {
            let full_feas = if sc.extra_b.is_empty() {
                FeasResult::PossiblyFeasible {
                    witness: inp.witness.to_vec(),
                }
            } else {
                check_state_feasibility(
                    inp.poly,
                    sc.extra_a,
                    sc.extra_b,
                    Some(inp.witness),
                    poly_cache_gen,
                    sc.ws,
                )
            };
            if let FeasResult::PossiblyFeasible { witness } = full_feas {
                if k >= CERT_MAX_K {
                    return Err(CertOutcome::Uncertified {
                        reason: "max_k_exceeded",
                    });
                }
                let mut child_poly = inp.poly.clone();
                let child_ok = if sc.extra_b.is_empty() {
                    true
                } else {
                    for ci in 0..sc.extra_b.len() {
                        child_poly.push_cut_if_nonredundant(
                            &sc.extra_a[ci * p..(ci + 1) * p],
                            sc.extra_b[ci],
                        );
                    }
                    tighten_and_check_nonempty(&mut child_poly)
                };
                if child_ok {
                    let mut next_ldlt = Box::new(inp.ldlt.clone());
                    if !next_ldlt.append_from_cached_y(inp.j_star, sc.y_buf, d_new) {
                        return Err(CertOutcome::Uncertified {
                            reason: "append_from_cached_y_failed",
                        });
                    }
                    let new_k = next_ldlt.k;
                    if (new_k as u16) > *sc.max_k_seen {
                        *sc.max_k_seen = new_k as u16;
                    }

                    let child_th_abs = child_poly.th_abs_max();
                    let Some((nc0, ncth, mut nerr)) = solve_affine_lam_from_ru(
                        qp,
                        &next_ldlt,
                        &child_poly,
                        &child_th_abs,
                        ctx.ru_err,
                    ) else {
                        return Err(CertOutcome::Uncertified {
                            reason: "full_step_resolve_failed",
                        });
                    };
                    let base_err = nerr.clone();

                    // Soundly account for online `lam_cur[r] = lam_raw[r].max(0.0)` clamp via:
                    // 1. O(p) box lower bound on `nc_aff[r]`,
                    // 2. Zero-LP outward-rounded algebraic lower bound using the exact online
                    //    full-step multiplier identity `est_k = lam_pend + t_full` (`r == k`) and
                    //    `est_r = lam_cur[r] + p[r] * t_full` (`r < k`) over the cancellation
                    //    residual `delta_r = nc_aff[r] - est_r`, and
                    // 3. Single-LP weak-duality fallback (`proven_affine_min_bound_1lp` + ladder).
                    // Each yields a sound bound on `(-nc_aff[r](theta)).max(0.0)` so
                    // `|lam_raw[r].max(0.0) - nc_aff[r](theta)| <= max(nerr[r], proven_neg_ub)`.
                    let mut delta_cth: Vec<f64> = Vec::new();
                    let mut tf_abs_ub_cache: Option<Option<f64>> = None;
                    let mut child_th_l1_cache: Option<f64> = None;
                    for r in 0..new_k {
                        let er = nerr[r];
                        let nrow = &ncth[r * p..(r + 1) * p];
                        let lb =
                            affine_box_lower_bound(nc0[r], nrow, &child_poly.lo, &child_poly.hi);
                        if lb >= -er {
                            continue;
                        }
                        let neg_lb = -lb;
                        if delta_cth.is_empty() {
                            delta_cth.resize(p, 0.0);
                        }
                        let child_th_l1 = *child_th_l1_cache.get_or_insert_with(|| {
                            let mut s = 1.0f64;
                            for &t in &child_th_abs {
                                s += t;
                            }
                            s * (1.0 + g_upd)
                        });

                        let alg_neg_ub_opt: Option<f64> = if child_th_l1.is_finite() && r == k {
                            let est_c0 = inp.lam_pend_c0 + tf_c0;
                            let dc0 = nc0[r] - est_c0;
                            let mut coeff_mag = dc0.abs() + est_c0.abs();
                            let mut ok =
                                est_c0.is_finite() && dc0.is_finite() && coeff_mag.is_finite();
                            if ok {
                                for d in 0..p {
                                    let est_d = inp.lam_pend_cth[d] + tf_cth[d];
                                    let dd = nrow[d] - est_d;
                                    delta_cth[d] = dd;
                                    coeff_mag =
                                        fmadd(dd.abs() + est_d.abs(), child_th_abs[d], coeff_mag);
                                    if !(est_d.is_finite()
                                        && dd.is_finite()
                                        && coeff_mag.is_finite())
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                let diff_lb = affine_box_lower_bound(
                                    dc0,
                                    &delta_cth,
                                    &child_poly.lo,
                                    &child_poly.hi,
                                );
                                let coeff_err = (2.0 * UNIT_ROUND * coeff_mag) * (1.0 + g_upd)
                                    + SUBNORMAL_MOAT * child_th_l1;
                                sum2_rhs_up(inp.lam_pend_err, tf_err)
                                    .and_then(|est_neg_ub| {
                                        sum3_rhs_up(est_neg_ub, coeff_err, -diff_lb)
                                    })
                                    .map(|u| u.max(0.0).min(neg_lb))
                            } else {
                                None
                            }
                        } else if child_th_l1.is_finite() && r < k {
                            let pr = sc.p_dir[r];
                            let apr = pr.abs();
                            let lrow = &inp.lam_cth[r * p..(r + 1) * p];
                            let est_neg_ub_opt = if pr >= 0.0 {
                                let term_tf =
                                    (pr * tf_err) * (1.0 + 4.0 * UNIT_ROUND) + SUBNORMAL_MOAT;
                                sum2_rhs_up(inp.lam_err[r], term_tf)
                            } else if pr < -BLOCKING_DIR_TOL {
                                affine_box_abs_ub(
                                    inp.lam_c0[r],
                                    lrow,
                                    &child_poly.lo,
                                    &child_poly.hi,
                                )
                                .and_then(|lam_mag_r| {
                                    let term_tf =
                                        (apr * tf_err) * (1.0 + 4.0 * UNIT_ROUND) + SUBNORMAL_MOAT;
                                    let term_div =
                                        (2.0 * UNIT_ROUND * (lam_mag_r + inp.lam_err[r]))
                                            * (1.0 + 4.0 * UNIT_ROUND)
                                            + SUBNORMAL_MOAT * (1.0 + apr);
                                    sum3_rhs_up(inp.lam_err[r], term_tf, term_div)
                                })
                            } else {
                                let tf_abs_opt = *tf_abs_ub_cache.get_or_insert_with(|| {
                                    affine_box_abs_ub(
                                        tf_c0,
                                        &tf_cth,
                                        &child_poly.lo,
                                        &child_poly.hi,
                                    )
                                });
                                tf_abs_opt.and_then(|tf_abs_ub| {
                                    let tf_tot_ub = sum2_rhs_up(tf_abs_ub, tf_err)?;
                                    let term_tf = (apr * tf_tot_ub) * (1.0 + 4.0 * UNIT_ROUND)
                                        + SUBNORMAL_MOAT;
                                    sum2_rhs_up(inp.lam_err[r], term_tf)
                                })
                            };

                            est_neg_ub_opt.and_then(|est_neg_ub| {
                                let est_c0 = fmadd(pr, tf_c0, inp.lam_c0[r]);
                                let dc0 = nc0[r] - est_c0;
                                let mut coeff_mag =
                                    dc0.abs() + apr * tf_c0.abs() + inp.lam_c0[r].abs();
                                if !(est_c0.is_finite() && dc0.is_finite() && coeff_mag.is_finite())
                                {
                                    return None;
                                }
                                for d in 0..p {
                                    let est_d = fmadd(pr, tf_cth[d], lrow[d]);
                                    let dd = nrow[d] - est_d;
                                    delta_cth[d] = dd;
                                    let mag_d = dd.abs() + apr * tf_cth[d].abs() + lrow[d].abs();
                                    coeff_mag = fmadd(mag_d, child_th_abs[d], coeff_mag);
                                    if !(est_d.is_finite()
                                        && dd.is_finite()
                                        && coeff_mag.is_finite())
                                    {
                                        return None;
                                    }
                                }
                                let diff_lb = affine_box_lower_bound(
                                    dc0,
                                    &delta_cth,
                                    &child_poly.lo,
                                    &child_poly.hi,
                                );
                                let coeff_err = (4.0 * UNIT_ROUND * coeff_mag) * (1.0 + g_upd)
                                    + SUBNORMAL_MOAT * child_th_l1;
                                sum3_rhs_up(est_neg_ub, coeff_err, -diff_lb)
                                    .map(|u| u.max(0.0).min(neg_lb))
                            })
                        } else {
                            None
                        };

                        let alg_thresh = (2.0 * er).min(1e-13);
                        let proven_neg_ub = if let Some(alg_ub) =
                            alg_neg_ub_opt.filter(|&u| u.is_finite() && u <= alg_thresh)
                        {
                            alg_ub
                        } else {
                            let cap_ub = alg_neg_ub_opt
                                .filter(|u| u.is_finite())
                                .map_or(neg_lb, |u| u.min(neg_lb));
                            if let Some(min_lb) =
                                proven_affine_min_bound_1lp(&child_poly, nrow, nc0[r], sc.ws)
                            {
                                (-min_lb).max(0.0).min(cap_ub)
                            } else {
                                let mut best_ub = cap_ub;
                                let clamp_ladder = [
                                    er,
                                    16.0 * er,
                                    256.0 * er,
                                    1e-11,
                                    1e-9,
                                    1e-6,
                                    1e-5,
                                    1e-4,
                                    1e-3,
                                    1e-2,
                                ];
                                let mut prev_c = -1.0f64;
                                for &thresh in &clamp_ladder {
                                    if !thresh.is_finite() || thresh <= prev_c || thresh >= best_ub
                                    {
                                        continue;
                                    }
                                    prev_c = thresh;
                                    let rhs_up = (-nc0[r] - thresh)
                                        + 2.0 * UNIT_ROUND * (nc0[r].abs() + thresh)
                                        + SUBNORMAL_MOAT;
                                    if !rhs_up.is_finite() {
                                        continue;
                                    }
                                    if matches!(
                                        check_polytope_feasibility(
                                            &child_poly,
                                            nrow,
                                            &[rhs_up],
                                            Some(&witness),
                                            sc.ws,
                                        ),
                                        FeasResult::ProvenInfeasible
                                    ) {
                                        best_ub = thresh;
                                        break;
                                    }
                                }
                                best_ub
                            }
                        };
                        if !proven_neg_ub.is_finite() {
                            return Err(CertOutcome::Uncertified {
                                reason: "nonfinite_full_clamp_bound",
                            });
                        }
                        if proven_neg_ub > nerr[r] {
                            nerr[r] = proven_neg_ub;
                        }
                    }

                    // Exact zero-inflation clamp decomposition: when online `.max(0.0)` clamping
                    // inflates `nerr[r]` past `2e-13`, partition `child_poly` along the exact
                    // threshold `nc0[r] + ncth[r]^T theta = -base_err[r]` into an unclamped side
                    // (`>= -base_err[r]`, retaining `base_err[r]`) and a zero-clamped side
                    // (`<= -base_err[r]`, setting the affine multiplier identically to `0`).
                    type FullBranch = (ParamPolytope, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
                    let mut full_branches: Vec<FullBranch> =
                        vec![(child_poly, nc0, ncth, nerr, witness)];
                    if full_branches[0].3.iter().any(|&e| e > 2e-13) {
                        for (r, &er0) in base_err.iter().enumerate().take(new_k) {
                            let thresh_r = (2.0 * er0).max(2e-13);
                            if full_branches.iter().all(|b| b.3[r] <= thresh_r) {
                                continue;
                            }
                            let mut next_branches = Vec::with_capacity(full_branches.len() * 2);
                            for (b_poly, b_c0, b_cth, b_err, b_wit) in full_branches {
                                if b_err[r] <= thresh_r || next_branches.len() >= 8 {
                                    next_branches.push((b_poly, b_c0, b_cth, b_err, b_wit));
                                    continue;
                                }
                                let c0_r = b_c0[r];
                                let row_r = &b_cth[r * p..(r + 1) * p];
                                let Some(pos_rhs) = sum2_rhs_up(c0_r, er0) else {
                                    next_branches.push((b_poly, b_c0, b_cth, b_err, b_wit));
                                    continue;
                                };
                                let Some(neg_rhs) = sum2_rhs_up(-c0_r, -er0) else {
                                    next_branches.push((b_poly, b_c0, b_cth, b_err, b_wit));
                                    continue;
                                };
                                let eps_cut = (8.0 * UNIT_ROUND * (c0_r.abs() + er0)
                                    + 4.0 * SUBNORMAL_MOAT)
                                    .max(0.0);
                                let er_pos = er0 + eps_cut;
                                let er_zero = eps_cut.max(SUBNORMAL_MOAT);
                                if !(er_pos.is_finite() && er_zero.is_finite()) {
                                    next_branches.push((b_poly, b_c0, b_cth, b_err, b_wit));
                                    continue;
                                }
                                let neg_row: Vec<f64> = row_r.iter().map(|&v| -v).collect();
                                if let FeasResult::PossiblyFeasible { witness: w_pos } =
                                    check_polytope_feasibility(
                                        &b_poly,
                                        &neg_row,
                                        &[pos_rhs],
                                        Some(&b_wit),
                                        sc.ws,
                                    )
                                {
                                    let mut p_pos = b_poly.clone();
                                    p_pos.push_cut_if_nonredundant(&neg_row, pos_rhs);
                                    if tighten_and_check_nonempty(&mut p_pos) {
                                        let mut e_pos = b_err.clone();
                                        e_pos[r] = er_pos.min(e_pos[r]);
                                        next_branches.push((
                                            p_pos,
                                            b_c0.clone(),
                                            b_cth.clone(),
                                            e_pos,
                                            w_pos,
                                        ));
                                    }
                                }
                                if let FeasResult::PossiblyFeasible { witness: w_zero } =
                                    check_polytope_feasibility(
                                        &b_poly,
                                        row_r,
                                        &[neg_rhs],
                                        Some(&b_wit),
                                        sc.ws,
                                    )
                                {
                                    let mut p_zero = b_poly;
                                    p_zero.push_cut_if_nonredundant(row_r, neg_rhs);
                                    if tighten_and_check_nonempty(&mut p_zero) {
                                        let mut c0_z = b_c0;
                                        let mut cth_z = b_cth;
                                        let mut e_z = b_err;
                                        c0_z[r] = 0.0;
                                        cth_z[r * p..(r + 1) * p].fill(0.0);
                                        e_z[r] = er_zero;
                                        next_branches.push((p_zero, c0_z, cth_z, e_z, w_zero));
                                    }
                                }
                            }
                            full_branches = next_branches;
                        }
                    }

                    for (b_poly, b_c0, b_cth, b_err, b_wit) in full_branches {
                        sc.stack.push(CertState {
                            poly: b_poly,
                            ldlt: next_ldlt.clone(),
                            lam_c0: b_c0,
                            lam_cth: b_cth,
                            lam_err: b_err,
                            in_phase0: false,
                            pending_add: None,
                            lam_pend_c0: 0.0,
                            lam_pend_cth: vec![0.0; p],
                            lam_pend_err: 0.0,
                            pending_s_aff_ub: 0.0,
                            just_partial: false,
                            reset_lam_c0: Vec::new(),
                            reset_lam_cth: Vec::new(),
                            reset_lam_err: Vec::new(),
                            reset_zero_a: Vec::new(),
                            reset_zero_b: Vec::new(),
                            res_diff: Vec::new(),
                            iters: inp.cur_iters + 1,
                            witness: b_wit,
                            wit_checked: false,
                            split_hint: inp.split_hint.cloned(),
                            path_hints: inp.path_hints.to_vec(),
                            touched: {
                                let mut t = inp.touched.to_vec();
                                if !t.contains(&inp.j_star) {
                                    t.push(inp.j_star);
                                }
                                t
                            },
                        });
                    }
                }
            }
        }
    }

    // (b) Partial / degenerate-exchange branches (for each blocking `r_blk`), with O(p) box
    //     screening to prune infeasible cuts and bypass LP when all cuts are box-redundant.
    for (bi, &r_blk) in blocking_r.iter().enumerate() {
        sc.extra_a.clear();
        sc.extra_b.clear();
        let wb_row = &w_cth[bi * p..(bi + 1) * p];
        let wb_c0 = w_c0[bi];
        let wb_err = w_err[bi];
        let mut part_box_pruned = false;

        for q_bi in 0..n_blk {
            if q_bi == bi {
                continue;
            }
            let wq_row = &w_cth[q_bi * p..(q_bi + 1) * p];
            let row_start = sc.extra_a.len();
            for d in 0..p {
                sc.extra_a.push(wb_row[d] - wq_row[d]);
            }
            let diff_row = &sc.extra_a[row_start..row_start + p];
            let Some(rhs) = diff_rhs_up(
                w_c0[q_bi],
                wb_c0,
                wb_err,
                w_err[q_bi],
                diff_row,
                &th_abs_max,
            ) else {
                return Err(CertOutcome::Uncertified {
                    reason: "nonfinite_pair_rhs",
                });
            };
            if let Some(lb) = box_affine_lower_bound(diff_row, &inp.poly.lo, &inp.poly.hi) {
                if lb > rhs {
                    part_box_pruned = true;
                    break;
                }
            }
            if let Some(ub) = box_affine_upper_bound(diff_row, &inp.poly.lo, &inp.poly.hi) {
                if ub <= rhs {
                    sc.extra_a.truncate(row_start);
                    continue;
                }
            }
            sc.extra_b.push(rhs);
        }
        if !part_box_pruned && is_indep {
            let row_start = sc.extra_a.len();
            for d in 0..p {
                sc.extra_a.push(wb_row[d] - tf_cth[d]);
            }
            let diff_row = &sc.extra_a[row_start..row_start + p];
            let Some(rhs) = diff_rhs_up(tf_c0, wb_c0, wb_err, tf_err, diff_row, &th_abs_max) else {
                return Err(CertOutcome::Uncertified {
                    reason: "nonfinite_pair_rhs",
                });
            };
            if let Some(lb) = box_affine_lower_bound(diff_row, &inp.poly.lo, &inp.poly.hi) {
                if lb > rhs {
                    part_box_pruned = true;
                }
            }
            if !part_box_pruned {
                if let Some(ub) = box_affine_upper_bound(diff_row, &inp.poly.lo, &inp.poly.hi) {
                    if ub <= rhs {
                        sc.extra_a.truncate(row_start);
                    } else {
                        sc.extra_b.push(rhs);
                    }
                } else {
                    sc.extra_b.push(rhs);
                }
            }
        }
        if part_box_pruned {
            continue;
        }

        let part_feas = if sc.extra_b.is_empty() {
            FeasResult::PossiblyFeasible {
                witness: inp.witness.to_vec(),
            }
        } else {
            check_state_feasibility(
                inp.poly,
                sc.extra_a,
                sc.extra_b,
                Some(inp.witness),
                poly_cache_gen,
                sc.ws,
            )
        };
        if let FeasResult::PossiblyFeasible { witness } = part_feas {
            let mut child_poly = inp.poly.clone();
            let child_ok = if sc.extra_b.is_empty() {
                true
            } else {
                for ci in 0..sc.extra_b.len() {
                    child_poly.push_cut_if_nonredundant(
                        &sc.extra_a[ci * p..(ci + 1) * p],
                        sc.extra_b[ci],
                    );
                }
                tighten_and_check_nonempty(&mut child_poly)
            };
            if !child_ok {
                continue;
            }

            let mut next_ldlt = Box::new(inp.ldlt.clone());
            if !next_ldlt.drop_at(r_blk) {
                return Err(CertOutcome::Uncertified {
                    reason: "partial_drop_failed",
                });
            }

            let new_k = next_ldlt.k;
            let mut nc0 = Vec::with_capacity(new_k);
            let mut ncth = Vec::with_capacity(new_k * p);
            let mut nerr = Vec::with_capacity(new_k);

            for r in 0..k {
                if r == r_blk {
                    continue;
                }
                let pr = sc.p_dir[r];
                let apr = pr.abs();
                let lrow = &inp.lam_cth[r * p..(r + 1) * p];
                let Some(l_asum) = affine_abs_sum_ub(inp.lam_c0[r], lrow, &th_abs_max) else {
                    return Err(CertOutcome::Uncertified {
                        reason: "nonfinite_partial_update",
                    });
                };
                nc0.push(fmadd(pr, wb_c0, inp.lam_c0[r]));
                for d in 0..p {
                    ncth.push(fmadd(pr, wb_row[d], lrow[d]));
                }
                let wb_tot_ub = w_abs_ub[bi] + wb_err;
                let tiny_neg_pad = if (-BLOCKING_DIR_TOL..0.0).contains(&pr) {
                    apr * wb_tot_ub
                } else {
                    0.0
                };
                let er = (inp.lam_err[r] + apr * wb_err + tiny_neg_pad) * (1.0 + g_upd)
                    + (4.0 * UNIT_ROUND + g_upd) * (l_asum + apr * w_abs_sum[bi])
                    + sub_th * (1.0 + apr);
                if !er.is_finite() {
                    return Err(CertOutcome::Uncertified {
                        reason: "nonfinite_partial_err",
                    });
                }
                nerr.push(er);
            }

            // Exact affine `lam_pending' = lam_pending + w_{r_blk}`.
            let Some(lp_asum) =
                affine_abs_sum_ub(inp.lam_pend_c0, &inp.lam_pend_cth[..p], &th_abs_max)
            else {
                return Err(CertOutcome::Uncertified {
                    reason: "nonfinite_partial_lp_asum",
                });
            };
            let new_lp_c0 = inp.lam_pend_c0 + wb_c0;
            let mut new_lp_cth = Vec::with_capacity(p);
            for d in 0..p {
                new_lp_cth.push(inp.lam_pend_cth[d] + wb_row[d]);
            }
            let mut new_lp_err = (inp.lam_pend_err + wb_err) * (1.0 + 8.0 * UNIT_ROUND)
                + (4.0 * UNIT_ROUND + g_upd) * (lp_asum + w_abs_sum[bi])
                + sub_th;
            if !(new_lp_c0.is_finite() && new_lp_err.is_finite()) {
                return Err(CertOutcome::Uncertified {
                    reason: "nonfinite_partial_lp",
                });
            }

            // Exact Multi-Partial Residual Cancellation Bound (100% sound in IEEE-754 f64):
            // Track `res_diff[i] >= |M[i,W]*(lam_on - lam_aff) + M[i,j*]*(lp_on - lp_aff)|`.
            // Because `M[i,W]*p_dir + M[i,j*] = r_p[i] ~ 1e-15`, the large step-length error
            // cancels identically in the residual, and inverting `M_W` collapses error back to
            // `~O(1e-14 / |p_dir[r_blk]|)`.
            let mut next_res_diff = Vec::new();
            if k <= CERT_MAX_K {
                let m_pad = qp.m_pad;
                let j_idx_p = inp.j_star as usize;
                let mut res_in = [0.0f64; CERT_MAX_K];
                let Some(g_k) = gamma_safe(k + 8) else {
                    return Err(CertOutcome::Uncertified {
                        reason: "k_too_large_for_gamma",
                    });
                };
                let mut res_ok = true;
                if inp.res_diff.len() == k {
                    res_in[..k].copy_from_slice(inp.res_diff);
                } else if !inp.just_partial {
                    for (i, res_slot) in res_in.iter_mut().enumerate().take(k) {
                        let ai = inp.ldlt.act[i] as usize;
                        let mut s = 0.0f64;
                        for r in 0..k {
                            let ar = inp.ldlt.act[r] as usize;
                            s = fmadd(qp.m_mat[ai * m_pad + ar].abs(), inp.lam_err[r], s);
                        }
                        s = s * (1.0 + g_k) + ((k + 2) as f64) * SUBNORMAL_MOAT;
                        if !s.is_finite() {
                            res_ok = false;
                            break;
                        }
                        *res_slot = s;
                    }
                } else {
                    res_ok = false;
                }

                if res_ok {
                    let mut r_p = [0.0f64; CERT_MAX_K];
                    for (i, rp_slot) in r_p.iter_mut().enumerate().take(k) {
                        let ai = inp.ldlt.act[i] as usize;
                        let mut dot = qp.m_mat[ai * m_pad + j_idx_p];
                        let mut adot = dot.abs();
                        for r in 0..k {
                            let ar = inp.ldlt.act[r] as usize;
                            let m_ir = qp.m_mat[ai * m_pad + ar];
                            dot = fmadd(m_ir, sc.p_dir[r], dot);
                            adot = fmadd(m_ir.abs(), sc.p_dir[r].abs(), adot);
                        }
                        let rp_i = dot.abs() + g_k * adot + ((k + 2) as f64) * SUBNORMAL_MOAT;
                        if !rp_i.is_finite() {
                            res_ok = false;
                            break;
                        }
                        *rp_slot = rp_i;
                    }

                    let mut eta = [0.0f64; CERT_MAX_K];
                    let wb_tot_ub = w_abs_ub[bi] + wb_err;
                    for (r, eta_slot) in eta.iter_mut().enumerate().take(k) {
                        let lrow = &inp.lam_cth[r * p..(r + 1) * p];
                        let Some(l_asum) = affine_abs_sum_ub(inp.lam_c0[r], lrow, &th_abs_max)
                        else {
                            res_ok = false;
                            break;
                        };
                        let Some(l_mag) =
                            affine_box_abs_ub(inp.lam_c0[r], lrow, &inp.poly.lo, &inp.poly.hi)
                        else {
                            res_ok = false;
                            break;
                        };
                        let lam_on_ub = l_mag + inp.lam_err[r];
                        let pr = sc.p_dir[r];
                        let apr = pr.abs();
                        let e_r = if r == r_blk {
                            (2.0 * UNIT_ROUND * lam_on_ub
                                + (4.0 * UNIT_ROUND + g_upd) * (l_asum + apr * w_abs_sum[bi]))
                                * (1.0 + g_upd)
                                + sub_th * (1.0 + apr)
                        } else {
                            let fma_on =
                                UNIT_ROUND * (lam_on_ub + apr * wb_tot_ub) + SUBNORMAL_MOAT;
                            let clamp_ub = if pr >= 0.0 {
                                0.0
                            } else if pr < -BLOCKING_DIR_TOL {
                                2.0 * UNIT_ROUND * lam_on_ub + fma_on + SUBNORMAL_MOAT * apr
                            } else {
                                apr * wb_tot_ub + fma_on
                            };
                            let off_err = (4.0 * UNIT_ROUND + g_upd)
                                * (l_asum + apr * w_abs_sum[bi])
                                + sub_th * (1.0 + apr);
                            (fma_on + clamp_ub + off_err) * (1.0 + g_upd) + SUBNORMAL_MOAT
                        };
                        if !e_r.is_finite() {
                            res_ok = false;
                            break;
                        }
                        *eta_slot = e_r;
                    }

                    let lp_mag_opt = affine_box_abs_ub(
                        inp.lam_pend_c0,
                        &inp.lam_pend_cth[..p],
                        &inp.poly.lo,
                        &inp.poly.hi,
                    );
                    let lp_on_ub = lp_mag_opt
                        .map(|m| m + inp.lam_pend_err)
                        .unwrap_or(f64::INFINITY);
                    let eta_lp = (UNIT_ROUND * (lp_on_ub + wb_tot_ub)
                        + (4.0 * UNIT_ROUND + g_upd) * (lp_asum + w_abs_sum[bi]))
                        * (1.0 + g_upd)
                        + sub_th;
                    if !eta_lp.is_finite() {
                        res_ok = false;
                    }

                    if res_ok {
                        let mut res_out = [0.0f64; CERT_MAX_K];
                        for (i, ro_slot) in res_out.iter_mut().enumerate().take(k) {
                            let ai = inp.ldlt.act[i] as usize;
                            let mut s = res_in[i]
                                + r_p[i] * wb_err
                                + qp.m_mat[ai * m_pad + j_idx_p].abs() * eta_lp;
                            for (r, &er_val) in eta.iter().enumerate().take(k) {
                                let ar = inp.ldlt.act[r] as usize;
                                s = fmadd(qp.m_mat[ai * m_pad + ar].abs(), er_val, s);
                            }
                            s = s * (1.0 + g_k) + ((k + 2) as f64) * SUBNORMAL_MOAT;
                            if !s.is_finite() {
                                res_ok = false;
                                break;
                            }
                            *ro_slot = s;
                        }

                        if res_ok {
                            next_res_diff.reserve(new_k);
                            for (r, &ro_val) in res_out.iter().enumerate().take(k) {
                                if r != r_blk {
                                    next_res_diff.push(ro_val);
                                }
                            }
                            let mut rhs_v = [0.0f64; CERT_MAX_K];
                            for i in 0..k {
                                rhs_v[i] = (res_out[i] + r_p[i] * new_lp_err)
                                    * (1.0 + 4.0 * UNIT_ROUND)
                                    + SUBNORMAL_MOAT;
                            }
                            let mut inv_v = [0.0f64; CERT_MAX_K];
                            if bound_m_inv_abs_mul(qp, inp.ldlt, &rhs_v, &mut inv_v) {
                                let neg_pr_b = -sc.p_dir[r_blk];
                                let reset_lp_err = (inv_v[r_blk] / neg_pr_b)
                                    * (1.0 + 8.0 * UNIT_ROUND)
                                    + SUBNORMAL_MOAT;
                                if reset_lp_err.is_finite() && reset_lp_err < new_lp_err {
                                    new_lp_err = reset_lp_err;
                                }
                                let mut ni = 0usize;
                                for (r, &inv_r) in inv_v.iter().enumerate().take(k) {
                                    if r == r_blk {
                                        continue;
                                    }
                                    let reset_er = (inv_r + sc.p_dir[r].abs() * new_lp_err)
                                        * (1.0 + 8.0 * UNIT_ROUND)
                                        + SUBNORMAL_MOAT;
                                    if reset_er.is_finite() && reset_er < nerr[ni] {
                                        nerr[ni] = reset_er;
                                    }
                                    ni += 1;
                                }
                            }
                        }
                    }
                }
            }

            let next_pending_s_aff_ub = if is_indep {
                (d_new * (wb_err + tf_err)).max(0.0)
            } else {
                inp.pending_s_aff_ub + d_new.max(0.0) * (w_abs_ub[bi] + wb_err)
            };

            let mut next_rl_c0 = Vec::with_capacity(new_k);
            let mut next_rl_cth = Vec::with_capacity(new_k * p);
            let mut next_rl_err = Vec::with_capacity(new_k);
            let mut next_rz_a = inp.reset_zero_a.to_vec();
            let mut next_rz_b = inp.reset_zero_b.to_vec();
            if inp.reset_lam_c0.len() == k {
                let underflow_pad = (-sc.p_dir[r_blk]).max(1.0) * f64::MIN_POSITIVE;
                for r in 0..k {
                    if r == r_blk {
                        let rc0 = inp.reset_lam_c0[r];
                        let rerr = inp.reset_lam_err[r] + underflow_pad;
                        let rrow = &inp.reset_lam_cth[r * p..(r + 1) * p];
                        if let (Some(hi_rhs), Some(lo_rhs)) =
                            (sum2_rhs_up(-rc0, rerr), sum2_rhs_up(rc0, rerr))
                        {
                            next_rz_a.extend_from_slice(rrow);
                            next_rz_b.push(hi_rhs);
                            for &v in rrow {
                                next_rz_a.push(-v);
                            }
                            next_rz_b.push(lo_rhs);
                        }
                    } else {
                        next_rl_c0.push(inp.reset_lam_c0[r]);
                        next_rl_cth.extend_from_slice(&inp.reset_lam_cth[r * p..(r + 1) * p]);
                        next_rl_err.push(inp.reset_lam_err[r]);
                    }
                }
            }

            sc.stack.push(CertState {
                poly: child_poly,
                ldlt: next_ldlt,
                lam_c0: nc0,
                lam_cth: ncth,
                lam_err: nerr,
                in_phase0: false,
                pending_add: Some(inp.j_star),
                lam_pend_c0: new_lp_c0,
                lam_pend_cth: new_lp_cth,
                lam_pend_err: new_lp_err,
                pending_s_aff_ub: next_pending_s_aff_ub,
                just_partial: true,
                reset_lam_c0: next_rl_c0,
                reset_lam_cth: next_rl_cth,
                reset_lam_err: next_rl_err,
                reset_zero_a: next_rz_a,
                reset_zero_b: next_rz_b,
                res_diff: next_res_diff,
                iters: inp.cur_iters + 1,
                witness,
                wit_checked: false,
                split_hint: inp.split_hint.cloned(),
                path_hints: {
                    let mut ph = inp.path_hints.to_vec();
                    if is_indep {
                        let mut diff_h = Vec::with_capacity(p);
                        for d in 0..p {
                            diff_h.push(wb_row[d] - tf_cth[d]);
                        }
                        push_path_hint(&mut ph, &diff_h, tf_c0 - wb_c0);
                    }
                    ph
                },
                touched: {
                    let mut t = inp.touched.to_vec();
                    if !t.contains(&inp.j_star) {
                        t.push(inp.j_star);
                    }
                    t
                },
            });
        }
    }

    Ok(())
}

/// Certify universal worst-case DAQP iteration and working-set complexity across `leaf_poly`
/// starting from pre-factored seed `pf`.
///
/// Guarantees 100% soundness: every reachable online branch of
/// [`super::ldlt_daqp::solve_from_prefactored`] (including floating-point boundary ties and
/// dynamic rounding envelopes) is covered, and any uncertifiable numerical edge fails closed
/// with [`CertOutcome::Uncertified`].
pub fn certify_leaf_polytope(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    leaf_poly: &ParamPolytope,
    iter_budget: u32,
    max_cert_states: usize,
    ws: &mut CertWorkspace,
) -> CertOutcome {
    ws.last_budget_act.clear();
    ws.last_touched_c.clear();
    let m = qp.raw.m;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;

    if p == 0 || leaf_poly.p != p || m > u16::MAX as usize || pf.act.len() > CERT_MAX_K {
        return CertOutcome::Uncertified {
            reason: "invalid_dimensions_or_max_k",
        };
    }
    if max_cert_states == 0 {
        return CertOutcome::Uncertified {
            reason: "zero_state_budget",
        };
    }

    // Only certify empty polytopes when mathematically proven empty by box/Farkas checks!
    let leaf_center = match find_polytope_center(leaf_poly, ws) {
        Some((c, _)) => c,
        None => match check_polytope_feasibility(leaf_poly, &[], &[], None, ws) {
            FeasResult::ProvenInfeasible => {
                return CertOutcome::Certified {
                    max_iters: 0,
                    max_k: pf.act.len() as u16,
                    states_explored: 0,
                    fast_accept_guaranteed: qp.n_eq == 0 && qp.well_conditioned_ru,
                };
            }
            FeasResult::PossiblyFeasible { witness } => witness,
        },
    };

    // Precompute conservative `ru_j` evaluation error across `leaf_poly`.
    let root_th_abs = leaf_poly.th_abs_max();
    let Some(g_ru) = gamma_safe(2 * p + 8) else {
        return CertOutcome::Uncertified {
            reason: "p_too_large_for_gamma",
        };
    };
    let max_root_th = root_th_abs.iter().copied().fold(0.0f64, f64::max);
    let ru_eta = ((p + 4) as f64) * f64::MIN_POSITIVE * (1.0 + max_root_th);
    let mut ru_err = vec![0.0f64; m];
    for j in 0..m {
        if qp.is_eq[j] {
            continue;
        }
        let mut abs_s = qp.ru0[j].abs();
        for d in 0..p {
            abs_s = fmadd(qp.ru_t[d * m_pad + j].abs(), root_th_abs[d], abs_s);
        }
        let ej = g_ru * abs_s * (1.0 + g_ru) + ru_eta;
        if !ej.is_finite() {
            return CertOutcome::Uncertified {
                reason: "nonfinite_ru_error",
            };
        }
        ru_err[j] = ej;
    }

    let mut init_ldlt = StackLdltState::new();
    init_ldlt.load_prefactored(pf);
    let Some((init_c0, init_cth, init_err)) =
        solve_affine_lam_from_ru(qp, &init_ldlt, leaf_poly, &root_th_abs, &ru_err)
    else {
        return CertOutcome::Uncertified {
            reason: "initial_ldlt_solve_failed",
        };
    };

    let init_k = init_ldlt.k as u16;
    let mut stack = Vec::with_capacity(64);
    stack.push(CertState {
        poly: leaf_poly.clone(),
        ldlt: Box::new(init_ldlt),
        lam_c0: init_c0,
        lam_cth: init_cth,
        lam_err: init_err,
        in_phase0: init_k > 0,
        pending_add: None,
        lam_pend_c0: 0.0,
        lam_pend_cth: vec![0.0; p],
        lam_pend_err: 0.0,
        pending_s_aff_ub: 0.0,
        just_partial: false,
        reset_lam_c0: Vec::new(),
        reset_lam_cth: Vec::new(),
        reset_lam_err: Vec::new(),
        reset_zero_a: Vec::new(),
        reset_zero_b: Vec::new(),
        res_diff: Vec::new(),
        iters: 0,
        witness: leaf_center.clone(),
        wit_checked: true,
        split_hint: None,
        path_hints: Vec::new(),
        touched: pf.act.clone(),
    });

    let ctx = CertCtx {
        qp,
        ru_err: &ru_err,
        p,
        iter_budget,
        leaf_center: &leaf_center,
    };

    let mut states_explored = 0usize;
    let mut max_iters_seen = 0u32;
    let mut max_k_seen = init_k;
    let mut all_fast_accept = qp.n_eq == 0 && qp.well_conditioned_ru;
    let mut first_split_hint: Option<(Vec<f64>, f64)> = None;
    let mut top_hints: Vec<(Vec<f64>, f64, f64)> = Vec::with_capacity(MAX_TOP_HINTS);

    let mut extra_a: Vec<f64> = Vec::new();
    let mut extra_b: Vec<f64> = Vec::new();
    let mut p_dir = [0.0f64; CERT_MAX_K];
    let mut y_buf = [0.0f64; CERT_MAX_K];
    let mut s_cth_tmp = vec![0.0f64; p];
    let mut ns_cth_tmp = vec![0.0f64; p];
    let zero_pend = vec![0.0f64; p];
    // Hoisted reusable Phase 0 / Phase 1A scratch buffers (eliminates heap allocs per DFS state).
    let mut p0_c0: Vec<f64> = Vec::with_capacity(CERT_MAX_K);
    let mut p0_cth: Vec<f64> = Vec::with_capacity(CERT_MAX_K * p);
    let mut p0_err: Vec<f64> = Vec::with_capacity(CERT_MAX_K);
    let mut inact_ids: Vec<u16> = Vec::with_capacity(m);
    let mut s_c0_all: Vec<f64> = Vec::with_capacity(m);
    let mut s_cth_all: Vec<f64> = Vec::with_capacity(m * p);
    let mut s_err_all: Vec<f64> = Vec::with_capacity(m);
    let mut ns_c0_all: Vec<f64> = Vec::with_capacity(m);
    let mut ns_cth_all: Vec<f64> = Vec::with_capacity(m * p);
    let mut ns_err_all: Vec<f64> = Vec::with_capacity(m);
    let mut s_lb_all: Vec<f64> = Vec::with_capacity(m);
    let mut s_ub_all: Vec<f64> = Vec::with_capacity(m);
    let mut lam_abs_cache = [0.0f64; CERT_MAX_K];

    while let Some(mut st) = stack.pop() {
        states_explored += 1;
        if states_explored > max_cert_states {
            let (split_normal, split_rhs) = best_hint_from_top(&top_hints)
                .map(|(a, b)| (a.to_vec(), b))
                .or(st.split_hint)
                .or(first_split_hint)
                .unwrap_or_else(|| (Vec::new(), 0.0));
            return CertOutcome::StatesExceeded {
                witness_theta: st.witness,
                split_normal,
                split_rhs,
                extra_hints: export_combined_hints(&st.path_hints, &top_hints),
            };
        }
        // Sound ~0.8 us online witness early exit on popped DFS states (`iters > 0`) with an
        // unchecked witness: if this LP-discovered point in `st.poly <= leaf_poly` already
        // exceeds `iter_budget` online, terminate immediately without exploring doomed descendants.
        if st.iters > 0
            && !st.wit_checked
            && check_online_witness_exceeds(qp, pf, leaf_poly, &st.witness, iter_budget, ws)
        {
            let (sn, sr) = st
                .split_hint
                .as_ref()
                .map(|(a, b)| (a.clone(), *b))
                .or_else(|| best_hint_from_top(&top_hints).map(|(a, b)| (a.to_vec(), b)))
                .unwrap_or_else(|| bisector_hyperplane(&leaf_center, &st.witness));
            ws.last_touched_c = st.touched.clone();
            for &x in &ws.last_budget_act {
                if !ws.last_touched_c.contains(&x) {
                    ws.last_touched_c.push(x);
                }
            }
            ws.last_touched_c.sort_unstable();
            return CertOutcome::BudgetExceeded {
                witness_theta: st.witness[..p].to_vec(),
                split_normal: sn,
                split_rhs: sr,
                extra_hints: export_combined_hints(&st.path_hints, &top_hints),
            };
        }
        let k = st.ldlt.k;
        if (k as u16) > max_k_seen {
            max_k_seen = k as u16;
        }
        let mut th_abs_max = st.poly.th_abs_max();
        let mut st_cache_gen = 0u64;

        // -------------------------------------------------------------------
        // Phase 0: Dual repair (exact mirror of scaled `< 0.0` in `solve_from_prefactored`),
        // accelerated by mathematically equivalent single-cut `neg_lam_cands` pre-screening.
        // -------------------------------------------------------------------
        if st.in_phase0 {
            let max_th_p0 = th_abs_max.iter().copied().fold(0.0f64, f64::max);
            let sub_p0 = ((p + 4) as f64) * SUBNORMAL_MOAT * (1.0 + max_th_p0);
            if !sub_p0.is_finite() {
                return CertOutcome::Uncertified {
                    reason: "nonfinite_phase0_rhs",
                };
            }
            p0_c0.clear();
            p0_cth.clear();
            p0_err.clear();
            let mut lam_lb = Vec::with_capacity(k);
            let mut lam_ub = Vec::with_capacity(k);
            for r in 0..k {
                let p0_s = qp.daqp_p0_scale[st.ldlt.act[r] as usize];
                let lrow = &st.lam_cth[r * p..(r + 1) * p];
                let (sc0, serr) = if p0_s == 1.0 {
                    p0_cth.extend_from_slice(lrow);
                    (st.lam_c0[r], st.lam_err[r])
                } else {
                    let Some(l_asum) = affine_abs_sum_ub(st.lam_c0[r], lrow, &th_abs_max) else {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_phase0_rhs",
                        };
                    };
                    let c0_s = st.lam_c0[r] * p0_s;
                    let row_start = p0_cth.len();
                    for &lv in lrow {
                        p0_cth.push(lv * p0_s);
                    }
                    let err_s = (p0_s * st.lam_err[r]
                        + 2.0 * UNIT_ROUND * p0_s * (l_asum + st.lam_err[r]))
                        * (1.0 + 8.0 * UNIT_ROUND)
                        + sub_p0;
                    if !(c0_s.is_finite()
                        && err_s.is_finite()
                        && p0_cth[row_start..row_start + p]
                            .iter()
                            .all(|v| v.is_finite()))
                    {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_phase0_rhs",
                        };
                    }
                    (c0_s, err_s)
                };
                p0_c0.push(sc0);
                p0_err.push(serr);
                let (lb, ub) =
                    affine_box_bounds(sc0, &p0_cth[r * p..(r + 1) * p], &st.poly.lo, &st.poly.hi);
                lam_lb.push(lb);
                lam_ub.push(ub);
            }

            // Single-cut pre-screen: every `q` proven infeasible for `p0_q(theta) <= p0_err[q]`
            // satisfies `p0_q(theta) > p0_err[q] >= -p0_err[q]` on all of `st.poly`.
            // At `st.iters >= iter_budget`, the existence of ANY feasible single-cut `r` is
            // mathematically equivalent to a reachable `BudgetExceeded` drop branch, so exit
            // immediately on the first hit (0-LP check first, then single-cut LP with no warm base).
            let mut p0_wpool: Vec<Vec<f64>> = Vec::with_capacity(6);
            let p0_has_st_wit = satisfies_poly_and_extra_eft(&st.poly, &[], &[], &st.witness);
            if p0_has_st_wit {
                p0_wpool.push(st.witness[..p].to_vec());
            }
            let p0_hint = (!p0_has_st_wit).then_some(st.witness.as_slice());
            ws.want_warm_base = st.iters < iter_budget && k >= 2;
            let mut neg_lam_cands: Vec<(usize, f64, bool, Vec<f64>)> = Vec::new();
            for r in 0..k {
                if lam_lb[r] > p0_err[r] {
                    continue;
                }
                let r_row = &st.lam_cth[r * p..(r + 1) * p];
                if lam_ub[r] <= p0_err[r] {
                    if st.iters >= iter_budget {
                        let crit_rhs = phase0_crit_rhs(qp, &st, r);
                        if st.iters == 0 {
                            record_top_hint(&mut top_hints, &leaf_center, r_row, crit_rhs);
                        }
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            st.witness[..p].to_vec(),
                            r_row,
                            crit_rhs,
                            &top_hints,
                            BudgetActUpdate::DropPos(r),
                        );
                    }
                    neg_lam_cands.push((r, 0.0, false, st.witness.clone()));
                    continue;
                }
                let Some(rhs) = sum2_rhs_up(-p0_c0[r], p0_err[r]) else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_phase0_rhs",
                    };
                };
                let p0_row = &p0_cth[r * p..(r + 1) * p];
                let mut fresh_lp_wit = false;
                let feas = if let Some(w) = p0_wpool
                    .iter()
                    .find(|w| satisfies_extra_only_eft(p, p0_row, &[rhs], w))
                {
                    FeasResult::PossiblyFeasible { witness: w.clone() }
                } else {
                    let res = check_state_feasibility(
                        &st.poly,
                        p0_row,
                        &[rhs],
                        p0_hint,
                        &mut st_cache_gen,
                        ws,
                    );
                    if let FeasResult::PossiblyFeasible { ref witness } = res {
                        fresh_lp_wit = true;
                        if p0_wpool.len() < 6
                            && satisfies_poly_and_extra_eft(&st.poly, &[], &[], witness)
                        {
                            p0_wpool.push(witness[..p].to_vec());
                        }
                    }
                    res
                };
                if let FeasResult::PossiblyFeasible { witness } = feas {
                    if st.iters == 0 {
                        record_top_hint(
                            &mut top_hints,
                            &leaf_center,
                            r_row,
                            phase0_crit_rhs(qp, &st, r),
                        );
                    }
                    if st.iters >= iter_budget {
                        let crit_rhs = phase0_crit_rhs(qp, &st, r);
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            witness,
                            r_row,
                            crit_rhs,
                            &top_hints,
                            BudgetActUpdate::DropPos(r),
                        );
                    }
                    if fresh_lp_wit
                        && st.iters < iter_budget
                        && check_online_witness_exceeds(
                            qp,
                            pf,
                            leaf_poly,
                            &witness,
                            iter_budget,
                            ws,
                        )
                    {
                        let crit_rhs = phase0_crit_rhs(qp, &st, r);
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            witness[..p].to_vec(),
                            r_row,
                            crit_rhs,
                            &top_hints,
                            BudgetActUpdate::KeepExisting,
                        );
                    }
                    neg_lam_cands.push((r, rhs, true, witness));
                }
            }

            let mut inline_exit_direct = false;
            if neg_lam_cands.is_empty() {
                st.in_phase0 = false;
                inline_exit_direct = true;
            }

            // (a) Exit Phase 0: `p0_r(theta) >= -p0_err[r]` only for `r in neg_lam_cands`.
            //     Fused inline into Phase 1A after pushing Phase-0 drops so zero-iteration
            //     Phase-0 -> Optimal transitions do not double-count states or clone `CertState`.
            let mut fused_exit: Option<(ParamPolytope, Vec<f64>)> = None;
            if !inline_exit_direct {
                let exit_box_impossible = neg_lam_cands
                    .iter()
                    .any(|(r, _, _, _)| lam_ub[*r] < -p0_err[*r]);
                if !exit_box_impossible {
                    extra_a.clear();
                    extra_b.clear();
                    for (r_ref, _, _, _) in &neg_lam_cands {
                        let r = *r_ref;
                        if lam_lb[r] >= -p0_err[r] {
                            continue;
                        }
                        let Some(rhs) = sum2_rhs_up(p0_c0[r], p0_err[r]) else {
                            return CertOutcome::Uncertified {
                                reason: "nonfinite_phase0_rhs",
                            };
                        };
                        let p0_row = &p0_cth[r * p..(r + 1) * p];
                        for &v in p0_row {
                            extra_a.push(-v);
                        }
                        extra_b.push(rhs);
                    }
                    if extra_b.is_empty() {
                        fused_exit = Some((st.poly.clone(), st.witness.clone()));
                    } else if let Some(w) = p0_wpool
                        .iter()
                        .find(|w| satisfies_extra_only_eft(p, &extra_a, &extra_b, w))
                    {
                        let mut child_poly = st.poly.clone();
                        for ci in 0..extra_b.len() {
                            child_poly.push_cut_if_nonredundant(
                                &extra_a[ci * p..(ci + 1) * p],
                                extra_b[ci],
                            );
                        }
                        if tighten_and_check_nonempty(&mut child_poly) {
                            fused_exit = Some((child_poly, w.clone()));
                        }
                    } else if let FeasResult::PossiblyFeasible { witness } = check_state_feasibility(
                        &st.poly,
                        &extra_a,
                        &extra_b,
                        p0_hint,
                        &mut st_cache_gen,
                        ws,
                    ) {
                        let mut child_poly = st.poly.clone();
                        for ci in 0..extra_b.len() {
                            child_poly.push_cut_if_nonredundant(
                                &extra_a[ci * p..(ci + 1) * p],
                                extra_b[ci],
                            );
                        }
                        if tighten_and_check_nonempty(&mut child_poly) {
                            fused_exit = Some((child_poly, witness));
                        }
                    }
                }

                // (b) Drop most-negative scaled `r in neg_lam_cands`, comparing pairwise ONLY inside
                //     `neg_lam_cands` (every `q notin neg_lam_cands` satisfies `p0_q > p0_err[q]`,
                //     so `p0_r - p0_q < p0_err[r] - p0_err[q] <= p0_err[r] + p0_err[q]` holds).
                let mut drop_cands: Vec<(
                    usize,
                    f64,
                    ParamPolytope,
                    Vec<f64>,
                    Option<(Vec<f64>, f64)>,
                )> = Vec::new();
                for (ci_r, (r_ref, single_rhs_ref, need_single_cut_ref, single_w)) in
                    neg_lam_cands.iter().enumerate()
                {
                    let r = *r_ref;
                    let single_rhs = *single_rhs_ref;
                    let need_single_cut = *need_single_cut_ref;
                    extra_a.clear();
                    extra_b.clear();
                    let p0_row = &p0_cth[r * p..(r + 1) * p];
                    let r_row = &st.lam_cth[r * p..(r + 1) * p];
                    if need_single_cut {
                        extra_a.extend_from_slice(p0_row);
                        extra_b.push(single_rhs);
                    }

                    let mut box_pruned = false;
                    let mut added_pair_cut = false;
                    for (ci_q, (q_ref, _, _, _)) in neg_lam_cands.iter().enumerate() {
                        if ci_q == ci_r {
                            continue;
                        }
                        let q = *q_ref;
                        let q_red_thr = p0_err[r] - p0_err[q];
                        let q_red_pad = 2.0 * UNIT_ROUND * (p0_err[r] + p0_err[q]) + SUBNORMAL_MOAT;
                        if q_red_thr.is_finite()
                            && q_red_pad.is_finite()
                            && lam_lb[q] >= q_red_thr + q_red_pad
                        {
                            continue;
                        }
                        let rhs_diff_lb = lam_lb[r] - p0_err[r] - p0_err[q];
                        let cmp_pad = 4.0
                            * UNIT_ROUND
                            * (lam_lb[r].abs() + lam_ub[q].abs() + p0_err[r] + p0_err[q])
                            + SUBNORMAL_MOAT;
                        if rhs_diff_lb.is_finite()
                            && cmp_pad.is_finite()
                            && lam_ub[q] < rhs_diff_lb - cmp_pad
                        {
                            box_pruned = true;
                            break;
                        }
                        let q_row = &p0_cth[q * p..(q + 1) * p];
                        let row_start = extra_a.len();
                        for d in 0..p {
                            extra_a.push(p0_row[d] - q_row[d]);
                        }
                        let diff_row = &extra_a[row_start..row_start + p];
                        let Some(rhs_rq) = diff_rhs_up(
                            p0_c0[q],
                            p0_c0[r],
                            p0_err[r],
                            p0_err[q],
                            diff_row,
                            &th_abs_max,
                        ) else {
                            return CertOutcome::Uncertified {
                                reason: "nonfinite_pair_rhs",
                            };
                        };
                        if let Some(lb) = box_affine_lower_bound(diff_row, &st.poly.lo, &st.poly.hi)
                        {
                            if lb > rhs_rq {
                                box_pruned = true;
                                break;
                            }
                        }
                        if let Some(ub) = box_affine_upper_bound(diff_row, &st.poly.lo, &st.poly.hi)
                        {
                            if ub <= rhs_rq {
                                extra_a.truncate(row_start);
                                continue;
                            }
                        }
                        extra_b.push(rhs_rq);
                        added_pair_cut = true;
                    }
                    if box_pruned {
                        continue;
                    }

                    let drop_feas = if !added_pair_cut {
                        FeasResult::PossiblyFeasible {
                            witness: single_w.clone(),
                        }
                    } else if let Some(w) = p0_wpool
                        .iter()
                        .find(|w| satisfies_extra_only_eft(p, &extra_a, &extra_b, w))
                    {
                        FeasResult::PossiblyFeasible { witness: w.clone() }
                    } else {
                        check_state_feasibility(
                            &st.poly,
                            &extra_a,
                            &extra_b,
                            Some(single_w),
                            &mut st_cache_gen,
                            ws,
                        )
                    };
                    if let FeasResult::PossiblyFeasible { witness } = drop_feas {
                        let crit_rhs = phase0_crit_rhs(qp, &st, r);
                        if st.iters == 0 {
                            record_top_hint(&mut top_hints, &leaf_center, r_row, crit_rhs);
                        }
                        if st.iters + 1 > iter_budget {
                            return build_budget_exceeded(
                                ws,
                                &st,
                                &leaf_center,
                                witness,
                                r_row,
                                crit_rhs,
                                &top_hints,
                                BudgetActUpdate::DropPos(r),
                            );
                        }

                        let mut child_poly = st.poly.clone();
                        let child_ok = if extra_b.is_empty() {
                            true
                        } else {
                            for ci in 0..extra_b.len() {
                                child_poly.push_cut_if_nonredundant(
                                    &extra_a[ci * p..(ci + 1) * p],
                                    extra_b[ci],
                                );
                            }
                            tighten_and_check_nonempty(&mut child_poly)
                        };
                        if !child_ok {
                            continue;
                        }

                        let mut lam_at_w = p0_c0[r];
                        for d in 0..p {
                            lam_at_w = fmadd(p0_row[d], witness[d], lam_at_w);
                        }
                        let viol_depth = if lam_at_w.is_finite() {
                            (-lam_at_w).max(0.0)
                        } else {
                            0.0
                        };
                        let next_hint = st
                            .split_hint
                            .clone()
                            .or_else(|| normalize_hyperplane(r_row, crit_rhs));
                        if first_split_hint.is_none() {
                            first_split_hint = next_hint.clone();
                        }
                        drop_cands.push((r, viol_depth, child_poly, witness, next_hint));
                    }
                }

                // Ascending violation depth -> deepest violation pushed last, popped first (fail-fast).
                drop_cands.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
                for (r, _depth, child_poly, witness, next_hint) in drop_cands {
                    let mut next_ldlt = st.ldlt.clone();
                    if !next_ldlt.drop_at(r) {
                        return CertOutcome::Uncertified {
                            reason: "phase0_drop_failed",
                        };
                    }
                    let child_th_abs = child_poly.th_abs_max();
                    let Some((nc0, ncth, nerr)) = solve_affine_lam_from_ru(
                        qp,
                        &next_ldlt,
                        &child_poly,
                        &child_th_abs,
                        &ru_err,
                    ) else {
                        return CertOutcome::Uncertified {
                            reason: "phase0_resolve_failed",
                        };
                    };
                    let next_k = next_ldlt.k;
                    stack.push(CertState {
                        poly: child_poly,
                        ldlt: next_ldlt,
                        lam_c0: nc0,
                        lam_cth: ncth,
                        lam_err: nerr,
                        in_phase0: next_k > 0,
                        pending_add: None,
                        lam_pend_c0: 0.0,
                        lam_pend_cth: vec![0.0; p],
                        lam_pend_err: 0.0,
                        pending_s_aff_ub: 0.0,
                        just_partial: false,
                        reset_lam_c0: Vec::new(),
                        reset_lam_cth: Vec::new(),
                        reset_lam_err: Vec::new(),
                        reset_zero_a: Vec::new(),
                        reset_zero_b: Vec::new(),
                        res_diff: Vec::new(),
                        iters: st.iters + 1,
                        witness,
                        wit_checked: st.iters <= 2,
                        split_hint: next_hint,
                        path_hints: {
                            let mut ph = st.path_hints.clone();
                            let rr = &st.lam_cth[r * p..(r + 1) * p];
                            let m_rr = qp.m_mat
                                [(st.ldlt.act[r] as usize) * m_pad + (st.ldlt.act[r] as usize)]
                                .max(1e-6);
                            let lam_db = (0.5 * CERT_ZERO_TOL / m_rr).clamp(2e-13, 1e-11);
                            push_path_hint(&mut ph, rr, -st.lam_c0[r] + lam_db);
                            ph
                        },
                        touched: st.touched.clone(),
                    });
                }
            }
            if inline_exit_direct {
                // Fall straight through to Phase 1A with unchanged `st.poly` and `st_cache_gen`.
            } else if let Some((ep, ew)) = fused_exit {
                st.poly = ep;
                st.witness = ew;
                st.in_phase0 = false;
                th_abs_max = st.poly.th_abs_max();
                st_cache_gen = 0;
            } else {
                continue;
            }
        }

        // -------------------------------------------------------------------
        // Phase 1A: Inactive primal scan (`pending_add == None`), accelerated by mathematically
        // equivalent single-cut `neg_cands` pre-screening and fused inline into Phase 1B.
        // -------------------------------------------------------------------
        let Some(j_star) = st.pending_add else {
            inact_ids.clear();
            s_c0_all.clear();
            s_cth_all.clear();
            s_err_all.clear();
            ns_c0_all.clear();
            ns_cth_all.clear();
            ns_err_all.clear();
            s_lb_all.clear();
            s_ub_all.clear();

            // Hoist per-state constants and `lam_abs_sum[0..k]` outside the `0..m` loop.
            let Some(g_s) = gamma_safe(2 * k + 2 * p + 12) else {
                return CertOutcome::Uncertified {
                    reason: "nonfinite_inactive_slack",
                };
            };
            let Some(g_abs) = gamma_safe(2 * p + 4) else {
                return CertOutcome::Uncertified {
                    reason: "nonfinite_inactive_slack",
                };
            };
            let Some(g_box) = gamma_safe(p + 4) else {
                return CertOutcome::Uncertified {
                    reason: "nonfinite_inactive_slack",
                };
            };
            let max_th = th_abs_max.iter().copied().fold(0.0f64, f64::max);
            let sub_s = (((k + 2) * (p + 2)) as f64) * SUBNORMAL_MOAT * (1.0 + max_th);
            let sub_p1 = ((p + 4) as f64) * SUBNORMAL_MOAT * (1.0 + max_th);
            if !(sub_s.is_finite() && sub_p1.is_finite()) {
                return CertOutcome::Uncertified {
                    reason: "nonfinite_inactive_slack",
                };
            }
            for r in 0..k {
                let Some(l_abs) =
                    affine_abs_sum_ub(st.lam_c0[r], &st.lam_cth[r * p..(r + 1) * p], &th_abs_max)
                else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_inactive_slack",
                    };
                };
                lam_abs_cache[r] = l_abs;
            }

            let lo_s = &st.poly.lo;
            let hi_s = &st.poly.hi;
            let mut n_box_lp_cands = 0usize;
            for j in 0..m {
                if qp.is_eq[j] || st.ldlt.contains(j as u16) {
                    continue;
                }
                let mut sc0 = qp.ru0[j];
                let mut ru_abs = sc0.abs();
                for d in 0..p {
                    let rt = qp.ru_t[d * m_pad + j];
                    s_cth_tmp[d] = rt;
                    ru_abs = fmadd(rt.abs(), th_abs_max[d], ru_abs);
                }
                let mut abs_accum = ru_abs * (1.0 + g_abs);
                if !abs_accum.is_finite() {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_inactive_slack",
                    };
                }
                let mut err_prop = ru_err[j];
                for r in 0..k {
                    let ar = st.ldlt.act[r] as usize;
                    let mij = qp.m_mat[ar * m_pad + j];
                    if mij == 0.0 {
                        continue;
                    }
                    let amij = mij.abs();
                    sc0 = fmadd(mij, st.lam_c0[r], sc0);
                    let lrow = &st.lam_cth[r * p..(r + 1) * p];
                    for d in 0..p {
                        s_cth_tmp[d] = fmadd(mij, lrow[d], s_cth_tmp[d]);
                    }
                    abs_accum = fmadd(amij, lam_abs_cache[r], abs_accum);
                    err_prop = fmadd(amij, st.lam_err[r], err_prop);
                }
                let serr = (err_prop + g_s * abs_accum) * (1.0 + g_s) + sub_s;
                if !(sc0.is_finite() && serr.is_finite()) {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_inactive_slack",
                    };
                }
                let p1_s = qp.daqp_p1_scale[j];
                let (nsc0, nserr) = if p1_s == 1.0 {
                    (sc0, serr)
                } else {
                    let c0_s = sc0 * p1_s;
                    let s_asum = abs_accum * (1.0 + g_s) + sub_s;
                    let err_s = (p1_s * serr + 2.0 * UNIT_ROUND * p1_s * (s_asum + serr))
                        * (1.0 + 8.0 * UNIT_ROUND)
                        + sub_p1;
                    if !(c0_s.is_finite() && err_s.is_finite()) {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_inactive_slack",
                        };
                    }
                    (c0_s, err_s)
                };
                // Fused scaling + outward-rounded box (lb, ub) in a single `0..p` pass.
                let mut sum_lo = 0.0f64;
                let mut abs_lo = 0.0f64;
                let mut sum_hi = 0.0f64;
                let mut abs_hi = 0.0f64;
                for d in 0..p {
                    let sv = s_cth_tmp[d];
                    let aj = if p1_s == 1.0 { sv } else { sv * p1_s };
                    if !(sv.is_finite() && aj.is_finite()) {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_inactive_slack",
                        };
                    }
                    ns_cth_tmp[d] = aj;
                    if aj == 0.0 {
                        continue;
                    }
                    let (x_lo, x_hi) = if aj > 0.0 {
                        (lo_s[d], hi_s[d])
                    } else {
                        (hi_s[d], lo_s[d])
                    };
                    let p_lo = aj * x_lo;
                    let p_hi = aj * x_hi;
                    sum_lo += p_lo;
                    abs_lo += p_lo.abs();
                    sum_hi += p_hi;
                    abs_hi += p_hi.abs();
                }
                let nslb = if sum_lo.is_finite() && abs_lo.is_finite() {
                    let lb_dot = sum_lo - g_box * abs_lo - 2.0 * UNIT_ROUND * sum_lo.abs() - 1e-300;
                    let v = nsc0 + lb_dot;
                    let out = v - 2.0 * UNIT_ROUND * (nsc0.abs() + lb_dot.abs()) - SUBNORMAL_MOAT;
                    if out.is_finite() {
                        out
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    f64::NEG_INFINITY
                };
                // Skip strictly box-satisfied inactive constraints (`ns_j > -CERT_ZERO_TOL + nserr`
                // everywhere on `st.poly`) without pushing into scratch vectors.
                let viol_thr = -CERT_ZERO_TOL + nserr;
                let viol_lb_pad =
                    4.0 * UNIT_ROUND * (CERT_ZERO_TOL + nserr + nslb.abs()) + SUBNORMAL_MOAT;
                if viol_thr.is_finite() && viol_lb_pad.is_finite() && nslb > viol_thr + viol_lb_pad
                {
                    continue;
                }
                let nsub = if sum_hi.is_finite() && abs_hi.is_finite() {
                    let ub_dot = sum_hi + g_box * abs_hi + 2.0 * UNIT_ROUND * sum_hi.abs() + 1e-300;
                    let v = nsc0 + ub_dot;
                    let out = v + 2.0 * UNIT_ROUND * (nsc0.abs() + ub_dot.abs()) + SUBNORMAL_MOAT;
                    if out.is_finite() {
                        out
                    } else {
                        f64::INFINITY
                    }
                } else {
                    f64::INFINITY
                };
                let viol_ub_pad =
                    4.0 * UNIT_ROUND * (CERT_ZERO_TOL + nserr + nsub.abs()) + SUBNORMAL_MOAT;
                if !(viol_thr.is_finite()
                    && viol_ub_pad.is_finite()
                    && nsub <= viol_thr - viol_ub_pad)
                {
                    n_box_lp_cands += 1;
                }
                inact_ids.push(j as u16);
                s_c0_all.push(sc0);
                s_cth_all.extend_from_slice(&s_cth_tmp[..p]);
                s_err_all.push(serr);
                ns_c0_all.push(nsc0);
                ns_cth_all.extend_from_slice(&ns_cth_tmp[..p]);
                ns_err_all.push(nserr);
                s_lb_all.push(nslb);
                s_ub_all.push(nsub);
            }

            let n_inact = inact_ids.len();
            if n_inact == 0 {
                max_iters_seen = max_iters_seen.max(st.iters);
                max_k_seen = max_k_seen.max(k as u16);
                if all_fast_accept
                    && !terminal_state_fast_accept_certified(qp, pf, &st, &th_abs_max, &ru_err)
                {
                    all_fast_accept = false;
                }
                continue;
            }

            // Single-cut pre-screen: find every inactive `idx` where `ns_idx(theta) <= -CERT_ZERO_TOL + ns_err[idx]`
            // is actually reachable on `st.poly` (reusing `st.poly` cached Chebyshev rows and a small
            // EFT-verified intra-state witness pool to prove feasibility in `O(p)` without LP calls).
            // At `st.iters >= iter_budget`, the existence of ANY feasible single-cut `idx` is
            // mathematically equivalent to a reachable `BudgetExceeded` add branch, so check all
            // 0-LP hits first, then probe box-passing candidates deepest-first and exit on hit #1.
            let mut p1_wpool: Vec<Vec<f64>> = Vec::with_capacity(6);
            let p1_has_st_wit = satisfies_poly_and_extra_eft(&st.poly, &[], &[], &st.witness);
            if p1_has_st_wit {
                p1_wpool.push(st.witness[..p].to_vec());
            }
            let p1_hint = (!p1_has_st_wit).then_some(st.witness.as_slice());

            if st.iters >= iter_budget {
                let mut bud_lp_cands: Vec<(usize, f64, f64)> = Vec::new();
                for idx in 0..n_inact {
                    let j_row = &ns_cth_all[idx * p..(idx + 1) * p];
                    let j_c0 = ns_c0_all[idx];
                    let j_err = ns_err_all[idx];
                    let viol_thr = -CERT_ZERO_TOL + j_err;
                    let viol_lb_pad =
                        4.0 * UNIT_ROUND * (CERT_ZERO_TOL + j_err + s_lb_all[idx].abs())
                            + SUBNORMAL_MOAT;
                    if viol_thr.is_finite()
                        && viol_lb_pad.is_finite()
                        && s_lb_all[idx] > viol_thr + viol_lb_pad
                    {
                        continue;
                    }
                    let viol_ub_pad =
                        4.0 * UNIT_ROUND * (CERT_ZERO_TOL + j_err + s_ub_all[idx].abs())
                            + SUBNORMAL_MOAT;
                    let box_forced = viol_thr.is_finite()
                        && viol_ub_pad.is_finite()
                        && s_ub_all[idx] <= viol_thr - viol_ub_pad;
                    let Some(viol_rhs) = sum3_rhs_up(-j_c0, -CERT_ZERO_TOL, j_err) else {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_viol_rhs",
                        };
                    };
                    if box_forced
                        || (p1_has_st_wit
                            && satisfies_extra_only_eft(p, j_row, &[viol_rhs], &st.witness))
                    {
                        let crit_rhs = -j_c0 - 0.5 * CERT_ZERO_TOL;
                        if st.iters == 0 {
                            record_top_hint(&mut top_hints, &leaf_center, j_row, crit_rhs);
                        }
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            st.witness[..p].to_vec(),
                            j_row,
                            crit_rhs,
                            &top_hints,
                            BudgetActUpdate::AddConstraint(inact_ids[idx]),
                        );
                    }
                    bud_lp_cands.push((idx, s_lb_all[idx], viol_rhs));
                }
                if bud_lp_cands.is_empty() {
                    max_iters_seen = max_iters_seen.max(st.iters);
                    max_k_seen = max_k_seen.max(k as u16);
                    if all_fast_accept
                        && !terminal_state_fast_accept_certified(qp, pf, &st, &th_abs_max, &ru_err)
                    {
                        all_fast_accept = false;
                    }
                    continue;
                }
                bud_lp_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
                ws.want_warm_base = bud_lp_cands.len() >= 3;
                for (idx, _, viol_rhs) in bud_lp_cands {
                    let j_row = &ns_cth_all[idx * p..(idx + 1) * p];
                    let j_c0 = ns_c0_all[idx];
                    if let FeasResult::PossiblyFeasible { witness } = check_state_feasibility(
                        &st.poly,
                        j_row,
                        &[viol_rhs],
                        p1_hint,
                        &mut st_cache_gen,
                        ws,
                    ) {
                        let crit_rhs = -j_c0 - 0.5 * CERT_ZERO_TOL;
                        if st.iters == 0 {
                            record_top_hint(&mut top_hints, &leaf_center, j_row, crit_rhs);
                        }
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            witness,
                            j_row,
                            crit_rhs,
                            &top_hints,
                            BudgetActUpdate::AddConstraint(inact_ids[idx]),
                        );
                    }
                }
                max_iters_seen = max_iters_seen.max(st.iters);
                max_k_seen = max_k_seen.max(k as u16);
                if all_fast_accept
                    && !terminal_state_fast_accept_certified(qp, pf, &st, &th_abs_max, &ru_err)
                {
                    all_fast_accept = false;
                }
                continue;
            }

            ws.want_warm_base = n_box_lp_cands >= 5;
            let mut neg_cands: Vec<(usize, f64, bool, Vec<f64>)> = Vec::new();
            for idx in 0..n_inact {
                let j_row = &ns_cth_all[idx * p..(idx + 1) * p];
                let j_c0 = ns_c0_all[idx];
                let j_err = ns_err_all[idx];

                let viol_thr = -CERT_ZERO_TOL + j_err;
                let viol_lb_pad = 4.0 * UNIT_ROUND * (CERT_ZERO_TOL + j_err + s_lb_all[idx].abs())
                    + SUBNORMAL_MOAT;
                if viol_thr.is_finite()
                    && viol_lb_pad.is_finite()
                    && s_lb_all[idx] > viol_thr + viol_lb_pad
                {
                    continue;
                }

                let viol_ub_pad = 4.0 * UNIT_ROUND * (CERT_ZERO_TOL + j_err + s_ub_all[idx].abs())
                    + SUBNORMAL_MOAT;
                if viol_thr.is_finite()
                    && viol_ub_pad.is_finite()
                    && s_ub_all[idx] <= viol_thr - viol_ub_pad
                {
                    neg_cands.push((idx, 0.0, false, st.witness.clone()));
                    continue;
                }

                let Some(viol_rhs) = sum3_rhs_up(-j_c0, -CERT_ZERO_TOL, j_err) else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_viol_rhs",
                    };
                };
                let mut fresh_lp_wit = false;
                let feas = if let Some(w) = p1_wpool
                    .iter()
                    .find(|w| satisfies_extra_only_eft(p, j_row, &[viol_rhs], w))
                {
                    FeasResult::PossiblyFeasible { witness: w.clone() }
                } else {
                    let res = check_state_feasibility(
                        &st.poly,
                        j_row,
                        &[viol_rhs],
                        p1_hint,
                        &mut st_cache_gen,
                        ws,
                    );
                    if let FeasResult::PossiblyFeasible { ref witness } = res {
                        fresh_lp_wit = true;
                        if p1_wpool.len() < 6
                            && satisfies_poly_and_extra_eft(&st.poly, &[], &[], witness)
                        {
                            p1_wpool.push(witness[..p].to_vec());
                        }
                    }
                    res
                };
                if let FeasResult::PossiblyFeasible { witness } = feas {
                    if st.iters == 0 {
                        record_top_hint(
                            &mut top_hints,
                            &leaf_center,
                            j_row,
                            -j_c0 - 0.5 * CERT_ZERO_TOL,
                        );
                    }
                    if fresh_lp_wit
                        && st.iters < iter_budget
                        && check_online_witness_exceeds(
                            qp,
                            pf,
                            leaf_poly,
                            &witness,
                            iter_budget,
                            ws,
                        )
                    {
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            witness[..p].to_vec(),
                            j_row,
                            -j_c0 - 0.5 * CERT_ZERO_TOL,
                            &top_hints,
                            BudgetActUpdate::KeepExisting,
                        );
                    }
                    neg_cands.push((idx, viol_rhs, true, witness));
                }
            }

            // If no inactive constraint can violate anywhere on `st.poly`, every `theta in st.poly`
            // terminates Optimal at `st.iters` (skips the `opt_reachable` LP completely).
            if neg_cands.is_empty() {
                max_iters_seen = max_iters_seen.max(st.iters);
                max_k_seen = max_k_seen.max(k as u16);
                if all_fast_accept
                    && !terminal_state_fast_accept_certified(qp, pf, &st, &th_abs_max, &ru_err)
                {
                    all_fast_accept = false;
                }
                continue;
            }

            // (a) Optimal termination branch: `ns_idx(theta) >= -CERT_ZERO_TOL - ns_err[idx]`
            //     for all `idx in neg_cands` (every `q notin neg_cands` already satisfies
            //     `ns_q(theta) > -CERT_ZERO_TOL + e_q >= -CERT_ZERO_TOL - e_q`).
            let opt_box_impossible = neg_cands.iter().any(|(idx_ref, _, _, _)| {
                let idx = *idx_ref;
                let err_i = ns_err_all[idx];
                let thr = -CERT_ZERO_TOL - err_i;
                let pad = 4.0 * UNIT_ROUND * (CERT_ZERO_TOL + err_i + s_ub_all[idx].abs())
                    + SUBNORMAL_MOAT;
                thr.is_finite() && pad.is_finite() && s_ub_all[idx] < thr - pad
            });
            if !opt_box_impossible {
                extra_a.clear();
                extra_b.clear();
                for (idx_ref, _, _, _) in &neg_cands {
                    let idx = *idx_ref;
                    let err_i = ns_err_all[idx];
                    let thr = -CERT_ZERO_TOL - err_i;
                    let pad = 4.0 * UNIT_ROUND * (CERT_ZERO_TOL + err_i + s_lb_all[idx].abs())
                        + SUBNORMAL_MOAT;
                    if thr.is_finite() && pad.is_finite() && s_lb_all[idx] >= thr + pad {
                        continue;
                    }
                    let Some(rhs) = sum3_rhs_up(ns_c0_all[idx], CERT_ZERO_TOL, err_i) else {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_opt_rhs",
                        };
                    };
                    let srow = &ns_cth_all[idx * p..(idx + 1) * p];
                    for &v in srow {
                        extra_a.push(-v);
                    }
                    extra_b.push(rhs);
                }
                let opt_reachable = extra_b.is_empty()
                    || p1_wpool
                        .iter()
                        .any(|w| satisfies_extra_only_eft(p, &extra_a, &extra_b, w))
                    || matches!(
                        check_state_feasibility(
                            &st.poly,
                            &extra_a,
                            &extra_b,
                            p1_hint,
                            &mut st_cache_gen,
                            ws,
                        ),
                        FeasResult::PossiblyFeasible { .. }
                    );
                if opt_reachable {
                    max_iters_seen = max_iters_seen.max(st.iters);
                    max_k_seen = max_k_seen.max(k as u16);
                    if all_fast_accept
                        && !terminal_state_fast_accept_certified(qp, pf, &st, &th_abs_max, &ru_err)
                    {
                        all_fast_accept = false;
                    }
                }
            }

            // (b) Most-violated scaled inactive constraint `idx in neg_cands` branches:
            //     pairwise cuts ONLY inside `neg_cands` (for any `q notin neg_cands`, single-cut
            //     infeasibility proved `ns_q > -CERT_ZERO_TOL + e_q`, which with `ns_i <= -CERT_ZERO_TOL + e_i`
            //     strictly implies `ns_i - ns_q < e_i - e_q <= e_i + e_q`, 100% mathematically equivalent).
            let mut add_cands: Vec<(usize, f64, ParamPolytope, Vec<f64>, Option<(Vec<f64>, f64)>)> =
                Vec::new();
            for (ci_i, (idx_ref, viol_rhs_ref, need_single_cut_ref, single_w)) in
                neg_cands.iter().enumerate()
            {
                let idx = *idx_ref;
                let viol_rhs = *viol_rhs_ref;
                let need_single_cut = *need_single_cut_ref;
                let j_row = &ns_cth_all[idx * p..(idx + 1) * p];
                let j_c0 = ns_c0_all[idx];
                let j_err = ns_err_all[idx];

                extra_a.clear();
                extra_b.clear();
                if need_single_cut {
                    extra_a.extend_from_slice(j_row);
                    extra_b.push(viol_rhs);
                }

                let mut box_pruned = false;
                let mut added_pair_cut = false;
                for (ci_q, (q_idx_ref, _, _, _)) in neg_cands.iter().enumerate() {
                    if ci_q == ci_i {
                        continue;
                    }
                    let q_idx = *q_idx_ref;
                    let q_red_thr = (-CERT_ZERO_TOL + j_err) - ns_err_all[q_idx];
                    let q_red_pad = 4.0 * UNIT_ROUND * (CERT_ZERO_TOL + j_err + ns_err_all[q_idx])
                        + SUBNORMAL_MOAT;
                    if q_red_thr.is_finite()
                        && q_red_pad.is_finite()
                        && s_lb_all[q_idx] >= q_red_thr + q_red_pad
                    {
                        continue;
                    }
                    let rhs_diff_lb = s_lb_all[idx] - j_err - ns_err_all[q_idx];
                    let cmp_pad = 4.0
                        * UNIT_ROUND
                        * (s_lb_all[idx].abs() + s_ub_all[q_idx].abs() + j_err + ns_err_all[q_idx])
                        + SUBNORMAL_MOAT;
                    if rhs_diff_lb.is_finite()
                        && cmp_pad.is_finite()
                        && s_ub_all[q_idx] < rhs_diff_lb - cmp_pad
                    {
                        box_pruned = true;
                        break;
                    }
                    let q_row = &ns_cth_all[q_idx * p..(q_idx + 1) * p];
                    let row_start = extra_a.len();
                    for d in 0..p {
                        extra_a.push(j_row[d] - q_row[d]);
                    }
                    let diff_row = &extra_a[row_start..row_start + p];
                    let Some(rhs_jq) = diff_rhs_up(
                        ns_c0_all[q_idx],
                        j_c0,
                        j_err,
                        ns_err_all[q_idx],
                        diff_row,
                        &th_abs_max,
                    ) else {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_pair_rhs",
                        };
                    };
                    if let Some(lb) = box_affine_lower_bound(diff_row, &st.poly.lo, &st.poly.hi) {
                        if lb > rhs_jq {
                            box_pruned = true;
                            break;
                        }
                    }
                    if let Some(ub) = box_affine_upper_bound(diff_row, &st.poly.lo, &st.poly.hi) {
                        if ub <= rhs_jq {
                            extra_a.truncate(row_start);
                            continue;
                        }
                    }
                    extra_b.push(rhs_jq);
                    added_pair_cut = true;
                }
                if box_pruned {
                    continue;
                }

                let add_feas = if !added_pair_cut {
                    FeasResult::PossiblyFeasible {
                        witness: single_w.clone(),
                    }
                } else if let Some(w) = p1_wpool
                    .iter()
                    .find(|w| satisfies_extra_only_eft(p, &extra_a, &extra_b, w))
                {
                    FeasResult::PossiblyFeasible { witness: w.clone() }
                } else {
                    check_state_feasibility(
                        &st.poly,
                        &extra_a,
                        &extra_b,
                        Some(single_w),
                        &mut st_cache_gen,
                        ws,
                    )
                };
                if let FeasResult::PossiblyFeasible { witness } = add_feas {
                    let crit_rhs = -j_c0 - 0.5 * CERT_ZERO_TOL;
                    if st.iters == 0 {
                        record_top_hint(&mut top_hints, &leaf_center, j_row, crit_rhs);
                    }
                    if st.iters + 1 > iter_budget {
                        return build_budget_exceeded(
                            ws,
                            &st,
                            &leaf_center,
                            witness,
                            j_row,
                            crit_rhs,
                            &top_hints,
                            BudgetActUpdate::AddConstraint(inact_ids[idx]),
                        );
                    }
                    let mut child_poly = st.poly.clone();
                    let child_ok = if extra_b.is_empty() {
                        true
                    } else {
                        for ci in 0..extra_b.len() {
                            child_poly.push_cut_if_nonredundant(
                                &extra_a[ci * p..(ci + 1) * p],
                                extra_b[ci],
                            );
                        }
                        tighten_and_check_nonempty(&mut child_poly)
                    };
                    if !child_ok {
                        continue;
                    }

                    let mut s_at_w = j_c0;
                    for d in 0..p {
                        s_at_w = fmadd(j_row[d], witness[d], s_at_w);
                    }
                    let viol_depth = if s_at_w.is_finite() {
                        (-s_at_w).max(0.0)
                    } else {
                        0.0
                    };
                    let next_hint = st
                        .split_hint
                        .clone()
                        .or_else(|| normalize_hyperplane(j_row, crit_rhs));
                    if first_split_hint.is_none() {
                        first_split_hint = next_hint.clone();
                    }
                    add_cands.push((idx, viol_depth, child_poly, witness, next_hint));
                }
            }

            // Ascending violation depth -> deepest violation expanded last, popped first (fail-fast).
            add_cands.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            for (idx, _depth, child_poly, witness, next_hint) in add_cands {
                let raw_j_row = &s_cth_all[idx * p..(idx + 1) * p];
                let raw_j_c0 = s_c0_all[idx];
                let raw_j_err = s_err_all[idx];
                let ns_j_row = &ns_cth_all[idx * p..(idx + 1) * p];
                let ns_j_c0 = ns_c0_all[idx];
                let ns_j_err = ns_err_all[idx];
                let add_j = inact_ids[idx];
                let p1_s = qp.daqp_p1_scale[add_j as usize];
                let pending_s_aff_ub = if p1_s == 1.0 {
                    -CERT_ZERO_TOL + raw_j_err
                } else {
                    let j_tol = CERT_ZERO_TOL / p1_s;
                    (-j_tol + 2.0 * (ns_j_err / p1_s))
                        + 4.0 * UNIT_ROUND * (j_tol + ns_j_err)
                        + SUBNORMAL_MOAT
                };
                let mut child_cache_gen = 0u64;
                let mut next_path_hints = st.path_hints.clone();
                push_path_hint(
                    &mut next_path_hints,
                    ns_j_row,
                    -ns_j_c0 - 0.5 * CERT_ZERO_TOL,
                );
                let step_inp = PendingStepInput {
                    poly: &child_poly,
                    ldlt: &st.ldlt,
                    lam_c0: &st.lam_c0,
                    lam_cth: &st.lam_cth,
                    lam_err: &st.lam_err,
                    j_star: add_j,
                    s_c0: raw_j_c0,
                    s_cth: raw_j_row,
                    s_err: raw_j_err,
                    lam_pend_c0: 0.0,
                    lam_pend_cth: &zero_pend,
                    lam_pend_err: 0.0,
                    pending_s_aff_ub,
                    just_partial: false,
                    reset_lam_c0: &st.lam_c0,
                    reset_lam_cth: &st.lam_cth,
                    reset_lam_err: &st.lam_err,
                    reset_zero_a: &[],
                    reset_zero_b: &[],
                    res_diff: &[],
                    cur_iters: st.iters,
                    witness: &witness,
                    split_hint: next_hint.as_ref(),
                    path_hints: &next_path_hints,
                    touched: &st.touched,
                };
                let mut sc = StepScratch {
                    stack: &mut stack,
                    max_iters_seen: &mut max_iters_seen,
                    max_k_seen: &mut max_k_seen,
                    all_fast_accept: &mut all_fast_accept,
                    top_hints: &top_hints,
                    ws: &mut *ws,
                    extra_a: &mut extra_a,
                    extra_b: &mut extra_b,
                    p_dir: &mut p_dir,
                    y_buf: &mut y_buf,
                };
                if let Err(outcome) =
                    expand_pending_step(&ctx, &step_inp, &mut child_cache_gen, &mut sc)
                {
                    return outcome;
                }
            }
            continue;
        };

        // -------------------------------------------------------------------
        // Phase 1B: Pending constraint step arriving from a partial step (`just_partial == true`).
        // -------------------------------------------------------------------
        ws.want_warm_base = false;
        let j_idx = j_star as usize;
        let Some((s_c0, s_err)) = compute_affine_slack(
            qp,
            &st.ldlt,
            j_idx,
            &st.lam_c0,
            &st.lam_cth,
            &st.lam_err,
            st.lam_pend_c0,
            &st.lam_pend_cth,
            st.lam_pend_err,
            st.just_partial,
            &th_abs_max,
            ru_err[j_idx],
            &mut s_cth_tmp,
        ) else {
            return CertOutcome::Uncertified {
                reason: "nonfinite_pending_slack",
            };
        };

        // Mirror `ldlt_daqp.rs` top-of-loop degenerate pending reset when arriving from partial step:
        // `if s_val >= -CERT_ZERO_TOL && lam_pending <= 0.0 { pending_add = None; ... }`
        let mut step_witness = st.witness.clone();
        if st.just_partial {
            let use_exact_reset = st.reset_lam_c0.len() == k;
            let (rl_c0, rl_cth, rl_err): (&[f64], &[f64], &[f64]) = if use_exact_reset {
                (&st.reset_lam_c0, &st.reset_lam_cth, &st.reset_lam_err)
            } else {
                (&st.lam_c0, &st.lam_cth, &st.lam_err)
            };
            let mut reset_s_cth = vec![0.0f64; p];
            let Some((reset_s_c0, reset_s_err)) = compute_affine_slack(
                qp,
                &st.ldlt,
                j_idx,
                rl_c0,
                rl_cth,
                rl_err,
                0.0,
                &zero_pend,
                0.0,
                false,
                &th_abs_max,
                ru_err[j_idx],
                &mut reset_s_cth,
            ) else {
                return CertOutcome::Uncertified {
                    reason: "nonfinite_pending_slack",
                };
            };
            let lam_pend_lb = affine_box_lower_bound(
                st.lam_pend_c0,
                &st.lam_pend_cth[..p],
                &st.poly.lo,
                &st.poly.hi,
            );
            let s_pend_ub =
                affine_box_upper_bound(reset_s_c0, &reset_s_cth[..p], &st.poly.lo, &st.poly.hi);
            let s_thr = -CERT_ZERO_TOL - reset_s_err;
            let s_pad =
                4.0 * UNIT_ROUND * (CERT_ZERO_TOL + reset_s_err + s_pend_ub.abs()) + SUBNORMAL_MOAT;
            let strictly_continue = lam_pend_lb > st.lam_pend_err
                || (s_thr.is_finite() && s_pad.is_finite() && s_pend_ub < s_thr - s_pad);

            if !strictly_continue {
                let Some(reset_s_rhs) = sum3_rhs_up(reset_s_c0, CERT_ZERO_TOL, reset_s_err) else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_reset_rhs",
                    };
                };
                let Some(reset_lp_rhs) = sum2_rhs_up(-st.lam_pend_c0, st.lam_pend_err) else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_reset_rhs",
                    };
                };
                let Some(reset_lp_lb_rhs) = sum2_rhs_up(st.lam_pend_c0, st.lam_pend_err) else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_reset_rhs",
                    };
                };
                extra_a.clear();
                extra_b.clear();
                for &v in &reset_s_cth[..p] {
                    extra_a.push(-v);
                }
                extra_b.push(reset_s_rhs);
                extra_a.extend_from_slice(&st.lam_pend_cth[..p]);
                extra_b.push(reset_lp_rhs);
                for d in 0..p {
                    extra_a.push(-st.lam_pend_cth[d]);
                }
                extra_b.push(reset_lp_lb_rhs);
                if use_exact_reset && !st.reset_zero_b.is_empty() {
                    extra_a.extend_from_slice(&st.reset_zero_a);
                    extra_b.extend_from_slice(&st.reset_zero_b);
                }
                if let FeasResult::PossiblyFeasible { witness } = check_state_feasibility(
                    &st.poly,
                    &extra_a,
                    &extra_b,
                    Some(&st.witness),
                    &mut st_cache_gen,
                    ws,
                ) {
                    let mut reset_poly = st.poly.clone();
                    for ci in 0..extra_b.len() {
                        reset_poly
                            .push_cut_if_nonredundant(&extra_a[ci * p..(ci + 1) * p], extra_b[ci]);
                    }
                    if tighten_and_check_nonempty(&mut reset_poly) {
                        stack.push(CertState {
                            poly: reset_poly,
                            ldlt: st.ldlt.clone(),
                            lam_c0: rl_c0.to_vec(),
                            lam_cth: rl_cth.to_vec(),
                            lam_err: rl_err.to_vec(),
                            in_phase0: false,
                            pending_add: None,
                            lam_pend_c0: 0.0,
                            lam_pend_cth: vec![0.0; p],
                            lam_pend_err: 0.0,
                            pending_s_aff_ub: 0.0,
                            just_partial: false,
                            reset_lam_c0: Vec::new(),
                            reset_lam_cth: Vec::new(),
                            reset_lam_err: Vec::new(),
                            reset_zero_a: Vec::new(),
                            reset_zero_b: Vec::new(),
                            res_diff: Vec::new(),
                            iters: st.iters,
                            witness,
                            wit_checked: false,
                            split_hint: st.split_hint.clone(),
                            path_hints: st.path_hints.clone(),
                            touched: st.touched.clone(),
                        });
                    }
                }

                // Check whether ANY point in `st.poly` actually continues to the DAQP step
                // (i.e. `s_j < -CERT_ZERO_TOL` OR `lam_pending > 0.0`).
                let Some(cont_s_rhs) = sum3_rhs_up(-s_c0, -CERT_ZERO_TOL, s_err) else {
                    return CertOutcome::Uncertified {
                        reason: "nonfinite_cont_rhs",
                    };
                };
                let mut cont_witness: Option<Vec<f64>> = None;
                extra_a.clear();
                extra_b.clear();
                extra_a.extend_from_slice(&s_cth_tmp[..p]);
                extra_b.push(cont_s_rhs);
                if let FeasResult::PossiblyFeasible { witness } = check_state_feasibility(
                    &st.poly,
                    &extra_a,
                    &extra_b,
                    Some(&st.witness),
                    &mut st_cache_gen,
                    ws,
                ) {
                    cont_witness = Some(witness);
                } else {
                    let Some(cont_lp_rhs) = sum2_rhs_up(st.lam_pend_c0, st.lam_pend_err) else {
                        return CertOutcome::Uncertified {
                            reason: "nonfinite_cont_rhs",
                        };
                    };
                    extra_a.clear();
                    extra_b.clear();
                    for d in 0..p {
                        extra_a.push(-st.lam_pend_cth[d]);
                    }
                    extra_b.push(cont_lp_rhs);
                    if let FeasResult::PossiblyFeasible { witness } = check_state_feasibility(
                        &st.poly,
                        &extra_a,
                        &extra_b,
                        Some(&st.witness),
                        &mut st_cache_gen,
                        ws,
                    ) {
                        cont_witness = Some(witness);
                    }
                }
                let Some(cw) = cont_witness else {
                    continue;
                };
                step_witness = cw;
            }

            if st.iters + 1 > iter_budget {
                return build_budget_exceeded(
                    ws,
                    &st,
                    &leaf_center,
                    step_witness,
                    &s_cth_tmp[..p],
                    -s_c0 - 0.5 * CERT_ZERO_TOL,
                    &top_hints,
                    BudgetActUpdate::AddConstraint(j_star),
                );
            }
        }

        let step_inp = PendingStepInput {
            poly: &st.poly,
            ldlt: &st.ldlt,
            lam_c0: &st.lam_c0,
            lam_cth: &st.lam_cth,
            lam_err: &st.lam_err,
            j_star,
            s_c0,
            s_cth: &s_cth_tmp[..p],
            s_err,
            lam_pend_c0: st.lam_pend_c0,
            lam_pend_cth: &st.lam_pend_cth,
            lam_pend_err: st.lam_pend_err,
            pending_s_aff_ub: st.pending_s_aff_ub,
            just_partial: st.just_partial,
            reset_lam_c0: &st.reset_lam_c0,
            reset_lam_cth: &st.reset_lam_cth,
            reset_lam_err: &st.reset_lam_err,
            reset_zero_a: &st.reset_zero_a,
            reset_zero_b: &st.reset_zero_b,
            res_diff: &st.res_diff,
            cur_iters: st.iters,
            witness: &step_witness,
            split_hint: st.split_hint.as_ref(),
            path_hints: &st.path_hints,
            touched: &st.touched,
        };
        let mut sc = StepScratch {
            stack: &mut stack,
            max_iters_seen: &mut max_iters_seen,
            max_k_seen: &mut max_k_seen,
            all_fast_accept: &mut all_fast_accept,
            top_hints: &top_hints,
            ws: &mut *ws,
            extra_a: &mut extra_a,
            extra_b: &mut extra_b,
            p_dir: &mut p_dir,
            y_buf: &mut y_buf,
        };
        if let Err(outcome) = expand_pending_step(&ctx, &step_inp, &mut st_cache_gen, &mut sc) {
            return outcome;
        }
    }

    CertOutcome::Certified {
        max_iters: max_iters_seen,
        max_k: max_k_seen,
        states_explored,
        fast_accept_guaranteed: all_fast_accept,
    }
}

#[cfg(test)]
pub(crate) fn verify_farkas_for_test(
    poly: &ParamPolytope,
    extra_a: &[f64],
    extra_b: &[f64],
    y_poly: &[f64],
    y_extra: &[f64],
    y_box_hi: &[f64],
    y_box_lo: &[f64],
) -> bool {
    let mut ws = CertWorkspace::new();
    for (idx, &y) in y_poly.iter().enumerate() {
        if y != 0.0 {
            ws.farkas_terms_y.push(y);
            ws.farkas_terms_kind
                .push(LpRowOrigin::PolyCut { idx, inv_norm: 1.0 });
        }
    }
    for (idx, &y) in y_extra.iter().enumerate() {
        if y != 0.0 {
            ws.farkas_terms_y.push(y);
            ws.farkas_terms_kind
                .push(LpRowOrigin::ExtraCut { idx, inv_norm: 1.0 });
        }
    }
    for (axis, &y) in y_box_hi.iter().enumerate() {
        if y != 0.0 {
            ws.farkas_terms_y.push(y);
            ws.farkas_terms_kind.push(LpRowOrigin::BoxHi { axis });
        }
    }
    for (axis, &y) in y_box_lo.iter().enumerate() {
        if y != 0.0 {
            ws.farkas_terms_y.push(y);
            ws.farkas_terms_kind.push(LpRowOrigin::BoxLo { axis });
        }
    }
    verify_farkas_terms(poly, extra_a, extra_b, &mut ws)
}
