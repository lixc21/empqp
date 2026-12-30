//! Witness-level uncovered-point classifier and local thin critical-region certifier.
//!
//! # Architectural Boundary
//! Determines whether a candidate uncovered normalized parameter point `theta_w` belongs to an
//! infeasible region of `&MpqpRaw`, a legal sub-cutoff (`< r_cut`) critical region, or a genuine
//! `>= r_cut` uncovered gap (`VerifyStatus::UncoveredGap`). Never trusts solver internals: local
//! active-set critical regions are independently constructed and KKT-certified from `&MpqpRaw`.
//!
//! # Key Types
//! - `WitnessOutcome`: Classification of an uncovered candidate (`Infeasible`, `Covered`,
//!   or `CoveredByThin(usize)`).
//! - `CachedThinPoly`: Certified sub-cutoff polyhedral critical region (`is_exact_cr`)
//!   with free-dimension AABB and ray-exit stepping (`ray_exit_step_free`) consumed by [`crate::gap_audit`]
//!   during [`crate::verify_solution`].
//!
//! # Core Functions & Data Flow
//! - `audit_uncovered_witness`: Checks primal feasibility via [`crate::geometry::audit_primal_feasibility_and_farkas`],
//!   attempts local active-set KKT + Chebyshev ball certification (`try_certify_thin_cr_at`), and
//!   otherwise runs lazy separating-hyperplane cutting planes over emitted regions and certified thin CRs.
//! - `CachedThinPoly::ray_exit_step_free`: Computes exact ray exit distances so outward facet probes step across thin seams.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::linalg::{
    cert_below_from_y_f64, neumaier_dot_with_err, verify_kkt_orig, RowEquilibratedKktSolver,
};
use empqp_core::lp::{ChebStatus, DualSimplexLp, LpStatus};
use empqp_core::types::MpqpRaw;
use empqp_online::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use crate::bvh_overlap::OverlapBvh;
use crate::gap_audit::{
    find_covering_region, solve_cheb_free_dims_with_deadline, CachedFarkasCut, GapAuditCaches,
    GapWorkerAcc, SharedGapHub,
};
use crate::geometry::{
    audit_primal_feasibility_with_eq_reduction, online_z_violates_row_feas, NormalizedRegion,
    PrimalFeasAudit, RawNormDomain,
};
use crate::structural::{eft_affine_eval, eft_affine_sub};

#[derive(Clone, Debug)]
pub(crate) enum WitnessOutcome {
    Infeasible,
    Covered,
    CoveredByThin(usize),
    CoveredByThinUncached(Box<CachedThinPoly>),
}

/// Certified `< r_cut` thin-cell polyhedron (`is_exact_cr == true` for zero-trust KKT-certified
/// critical regions `R(A_0) ∩ K_norm` with `r_hi < r_cut`, or `false` for Step-B local hole cells).
#[derive(Clone, Debug)]
pub(crate) struct CachedThinPoly {
    pub p_eff: usize,
    pub unit_a_free: Vec<f64>,
    pub unit_b: Vec<f64>,
    pub q: usize,
    pub aabb_lo_free: Vec<f64>,
    pub aabb_hi_free: Vec<f64>,
    pub is_exact_cr: bool,
    pub separators: Vec<(usize, usize)>,
}

impl CachedThinPoly {
    pub(crate) fn build(
        p_eff: usize,
        unit_a_free: Vec<f64>,
        unit_b: Vec<f64>,
        is_exact_cr: bool,
        separators: Vec<(usize, usize)>,
    ) -> Self {
        let q = unit_b.len();
        let (mut lo, mut hi) = (vec![-1.0f64; p_eff], vec![1.0f64; p_eff]);
        for _pass in 0..3 {
            for i in 0..q {
                let (row, bv) = (&unit_a_free[i * p_eff..(i + 1) * p_eff], unit_b[i]);
                let min_act: f64 = (0..p_eff)
                    .map(|k| {
                        if row[k] >= 0.0 {
                            row[k] * lo[k]
                        } else {
                            row[k] * hi[k]
                        }
                    })
                    .sum();
                for j in 0..p_eff {
                    let aj = row[j];
                    if aj.abs() <= 1e-14 {
                        continue;
                    }
                    let bnd =
                        (bv - (min_act - if aj >= 0.0 { aj * lo[j] } else { aj * hi[j] })) / aj;
                    if !bnd.is_finite() {
                        continue;
                    }
                    if aj > 0.0 {
                        let nh = bnd + 1e-8 * (1.0 + bnd.abs());
                        if nh < hi[j] && nh >= lo[j] - 1e-8 {
                            hi[j] = nh.max(lo[j]);
                        }
                    } else {
                        let nl = bnd - 1e-8 * (1.0 + bnd.abs());
                        if nl > lo[j] && nl <= hi[j] + 1e-8 {
                            lo[j] = nl.min(hi[j]);
                        }
                    }
                }
            }
        }
        Self {
            p_eff,
            unit_a_free,
            unit_b,
            q,
            aabb_lo_free: lo,
            aabb_hi_free: hi,
            is_exact_cr,
            separators,
        }
    }

    #[inline]
    pub(crate) fn in_aabb_free(&self, theta_norm: &[f64], free_dims: &[usize], tol: f64) -> bool {
        free_dims.iter().enumerate().all(|(fj, &oj)| {
            theta_norm[oj] >= self.aabb_lo_free[fj] - tol
                && theta_norm[oj] <= self.aabb_hi_free[fj] + tol
        })
    }

    pub(crate) fn max_violation_free(&self, theta_norm: &[f64], free_dims: &[usize]) -> f64 {
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..self.q {
            let row = &self.unit_a_free[i * self.p_eff..(i + 1) * self.p_eff];
            max_v = max_v.max(
                free_dims
                    .iter()
                    .enumerate()
                    .fold(0.0f64, |s, (fj, &oj)| fmadd(row[fj], theta_norm[oj], s))
                    - self.unit_b[i],
            );
        }
        if max_v == f64::NEG_INFINITY {
            0.0
        } else {
            max_v
        }
    }

    pub(crate) fn most_violated_facet_free(
        &self,
        theta_norm: &[f64],
        free_dims: &[usize],
    ) -> Option<(usize, f64)> {
        let (mut best_i, mut best_v) = (None, f64::NEG_INFINITY);
        for i in 0..self.q {
            let row = &self.unit_a_free[i * self.p_eff..(i + 1) * self.p_eff];
            let v = free_dims
                .iter()
                .enumerate()
                .fold(0.0f64, |s, (fj, &oj)| fmadd(row[fj], theta_norm[oj], s))
                - self.unit_b[i];
            if v > best_v {
                best_v = v;
                best_i = Some(i);
            }
        }
        best_i.map(|idx| (idx, best_v))
    }

    pub(crate) fn ray_exit_step_free(
        &self,
        origin: &[f64],
        dir: &[f64],
        free_dims: &[usize],
    ) -> f64 {
        let mut tmax = f64::INFINITY;
        for i in 0..self.q {
            let row = &self.unit_a_free[i * self.p_eff..(i + 1) * self.p_eff];
            let ad = free_dims
                .iter()
                .enumerate()
                .fold(0.0f64, |s, (fj, &oj)| fmadd(row[fj], dir[oj], s));
            if ad > 1e-14 {
                let ao = free_dims
                    .iter()
                    .enumerate()
                    .fold(0.0f64, |s, (fj, &oj)| fmadd(row[fj], origin[oj], s));
                tmax = tmax.min((self.unit_b[i] - ao) / ad);
            }
        }
        if tmax.is_finite() {
            tmax.clamp(0.0, 2.0)
        } else {
            0.0
        }
    }
}

struct LocalCrBall {
    center: Vec<f64>,
    r_lo: f64,
    r_hi: f64,
    unit_a_free: Vec<f64>,
    unit_b: Vec<f64>,
    kkt_verified: bool,
}

enum PointFeas {
    Feasible(Option<Vec<usize>>),
    Infeasible(Option<CachedFarkasCut>),
    Unknown,
}

#[inline]
fn cache_and_return_farkas(
    caches: &mut GapAuditCaches<'_>,
    hub: Option<&SharedGapHub>,
    farkas_cut_norm: Option<(Vec<f64>, f64)>,
) -> Option<CachedFarkasCut> {
    let (ca, cb) = farkas_cut_norm?;
    let cut = CachedFarkasCut::from_raw(&ca, cb)?;
    if caches.try_cache_farkas_cut(&cut) {
        if let Some(h) = hub {
            h.publish_farkas_cut(&cut);
        }
    }
    Some(cut)
}

/// Evaluate primal feasibility of `theta_orig` using `OnlineSolver` first; whenever `OnlineSolver`
/// reports `Infeasible` or `NumericalError`, or when `raw.n_eq > 0` and its returned primal `z`
/// violates any constraint row beyond `1e-11` (row-relative or reduced-normal geometric scale,
/// guarding against large particular-solution `s_p` masking), always run the independent zero-trust
/// equality-reduced / original-space primal feasibility & Farkas certifier. When
/// `require_farkas_cut` is `true`, always extracts and returns the certified cut even when
/// `caches.farkas_cuts` is at its 256-cut cap or deduplicates a near-parallel cut.
#[allow(clippy::too_many_arguments)]
fn classify_point_feasibility(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    solver: &OnlineSolver,
    ws: &mut OnlineWorkspace,
    caches: &mut GapAuditCaches<'_>,
    hub: Option<&SharedGapHub>,
    strict_convex: bool,
    theta_orig: &[f64],
    require_farkas_cut: bool,
    deadline: Option<Instant>,
) -> PointFeas {
    let online_sol = solver.solve_at_into(theta_orig, ws);
    match online_sol.status {
        OnlineStatus::Optimal => {
            if raw.n_eq == 0 {
                return PointFeas::Feasible(Some(online_sol.active_set));
            }
            let eq_red = caches.meta.get_eq_reduction(raw, dom);
            let needs_audit = eq_red.map_or_else(
                || {
                    online_z_violates_row_feas(
                        raw,
                        &caches.meta.a_row_norms,
                        &caches.meta.is_eq,
                        theta_orig,
                        &online_sol.z,
                    )
                },
                |er| {
                    er.online_z_needs_audit(
                        raw,
                        &caches.meta.a_row_norms,
                        &caches.meta.is_eq,
                        theta_orig,
                        &online_sol.z,
                    )
                },
            );
            if !needs_audit {
                return PointFeas::Feasible(Some(online_sol.active_set));
            }
            let want_cut = require_farkas_cut || caches.farkas_cuts.len() < 256;
            match audit_primal_feasibility_with_eq_reduction(
                raw,
                dom,
                &caches.meta.a_row_norms,
                &caches.meta.is_eq,
                eq_red,
                theta_orig,
                want_cut,
                deadline,
            ) {
                PrimalFeasAudit::Infeasible { farkas_cut_norm } => {
                    let cut = cache_and_return_farkas(caches, hub, farkas_cut_norm);
                    PointFeas::Infeasible(cut)
                }
                PrimalFeasAudit::Feasible => PointFeas::Feasible(Some(online_sol.active_set)),
                PrimalFeasAudit::Unknown => PointFeas::Unknown,
            }
        }
        OnlineStatus::Infeasible | OnlineStatus::NumericalError => {
            let want_cut = require_farkas_cut || caches.farkas_cuts.len() < 256;
            let eq_red = caches.meta.get_eq_reduction(raw, dom);
            match audit_primal_feasibility_with_eq_reduction(
                raw,
                dom,
                &caches.meta.a_row_norms,
                &caches.meta.is_eq,
                eq_red,
                theta_orig,
                want_cut,
                deadline,
            ) {
                PrimalFeasAudit::Infeasible { farkas_cut_norm } => {
                    let cut = cache_and_return_farkas(caches, hub, farkas_cut_norm);
                    PointFeas::Infeasible(cut)
                }
                PrimalFeasAudit::Feasible if strict_convex => PointFeas::Feasible(None),
                _ => PointFeas::Unknown,
            }
        }
        _ => PointFeas::Unknown,
    }
}

#[inline]
pub(crate) fn eval_hrep_row_slack_err(s_hrep: f64, s_dir: f64, nrm: f64, box_diam: f64) -> f64 {
    if !s_hrep.is_finite() || !s_dir.is_finite() || !nrm.is_finite() {
        f64::INFINITY
    } else if s_hrep > box_diam * nrm
        && s_dir > box_diam * nrm
        && (s_hrep - s_dir).abs() <= 1e-10 * (1.0 + s_dir.abs())
    {
        // Strictly redundant across the entire [-1, 1]^{p_eff} box under both H-rep and direct KKT.
        0.0
    } else if nrm > 1e-14 {
        (s_hrep - s_dir).abs() / nrm
    } else if (s_hrep - s_dir).abs() > 1e-10 * (1.0 + s_dir.abs()) {
        f64::INFINITY
    } else {
        0.0
    }
}

/// Build exact local critical region `R(A_0) ∩ K_norm` directly from `&MpqpRaw` via unwhitened
/// `RowEquilibratedKktSolver` + EFT-IR, including free-dim unit-box rows and zero-trust `verify_kkt_orig <= 1e-9`!
fn local_active_set_cheb_ball(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    active_ineq: &[usize],
    deadline: Option<Instant>,
) -> Option<LocalCrBall> {
    let (n, m, p, p_eff) = (raw.n, raw.m, dom.p, dom.free_dims.len());
    if p_eff == 0 {
        return None;
    }
    let (mut is_eq, mut is_active) = (vec![false; m], vec![false; m]);
    let mut rows = Vec::with_capacity(raw.eq.len() + active_ineq.len());
    for &e in &raw.eq {
        let r = e as usize;
        is_eq[r] = true;
        is_active[r] = true;
        rows.push(r);
    }
    for &a in active_ineq {
        if a < m && !is_active[a] {
            is_active[a] = true;
            rows.push(a);
        }
    }
    rows.sort_unstable();
    let (k, d) = (rows.len(), n + rows.len());
    let kkt_mat = raw.build_kkt_matrix(&rows);
    let solver = RowEquilibratedKktSolver::factor(&kkt_mat, d).ok()?;

    let (mut rhs, mut x0) = (vec![0.0f64; d], vec![0.0f64; d]);
    for i in 0..n {
        rhs[i] = -eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], &dom.c);
    }
    for (ci, &r_idx) in rows.iter().enumerate() {
        rhs[n + ci] = eft_affine_eval(raw.b[r_idx], &raw.b_th[r_idx * p..(r_idx + 1) * p], &dom.c);
    }
    if !solver.solve_with_eft_ir(&rhs, &mut x0, 4).ok()?.converged {
        return None;
    }
    let (g_z, g_lam) = (&x0[0..n], &x0[n..d]);

    let (mut f_z, mut f_lam, mut xj) = (vec![0.0f64; n * p], vec![0.0f64; k * p], vec![0.0f64; d]);
    for &j in &dom.free_dims {
        for i in 0..n {
            rhs[i] = -raw.f_th[i * p + j] * dom.s[j];
        }
        for (ci, &r_idx) in rows.iter().enumerate() {
            rhs[n + ci] = raw.b_th[r_idx * p + j] * dom.s[j];
        }
        if !solver.solve_with_eft_ir(&rhs, &mut xj, 4).ok()?.converged {
            return None;
        }
        for i in 0..n {
            f_z[i * p + j] = xj[i];
        }
        for ci in 0..k {
            f_lam[ci * p + j] = xj[n + ci];
        }
    }

    let (mut a_rows, mut b_rhs, mut tmp_n) =
        (dom.ath_norm.clone(), dom.bth_norm.clone(), vec![0.0f64; n]);
    for i in 0..m {
        if is_active[i] {
            continue;
        }
        let (a_i, b_i_row) = (&raw.a[i * n..(i + 1) * n], &raw.b_th[i * p..(i + 1) * p]);
        for j in 0..p {
            if dom.s[j] == 0.0 {
                a_rows.push(0.0);
            } else {
                for r in 0..n {
                    tmp_n[r] = f_z[r * p + j];
                }
                a_rows.push(eft_affine_eval(-b_i_row[j] * dom.s[j], a_i, &tmp_n));
            }
        }
        let rhs_c = eft_affine_eval(raw.b[i], b_i_row, &dom.c);
        b_rhs.push(eft_affine_sub(rhs_c, a_i, g_z));
    }
    for (ci, &r_idx) in rows.iter().enumerate() {
        if !is_eq[r_idx] {
            for j in 0..p {
                a_rows.push(-f_lam[ci * p + j]);
            }
            b_rhs.push(g_lam[ci]);
        }
    }

    let q = b_rhs.len();
    let cheb = solve_cheb_free_dims_with_deadline(dom, &a_rows, &b_rhs, q, deadline);
    if cheb.status != ChebStatus::Optimal {
        return None;
    }

    // Zero-trust `verify_kkt_orig <= 1e-9` at `cheb.center`!
    let c_orig = dom.norm_to_orig(&cheb.center);
    let mut z_c = vec![0.0f64; n];
    for i in 0..n {
        z_c[i] = eft_affine_eval(g_z[i], &f_z[i * p..(i + 1) * p], &cheb.center);
    }
    let mut lam_full = vec![0.0f64; m];
    for (ci, &r_idx) in rows.iter().enumerate() {
        let lv = eft_affine_eval(g_lam[ci], &f_lam[ci * p..(ci + 1) * p], &cheb.center);
        lam_full[r_idx] = if !is_eq[r_idx] && lv < 0.0 && lv > -1e-11 {
            0.0
        } else {
            lv
        };
    }
    let mut kkt_verified = verify_kkt_orig(raw, &c_orig, &z_c, &lam_full).max_scaled <= 1e-9;
    let mut r_lo = cheb.r_lower_64;
    let mut r_hi = cheb.r_upper_64;

    // Fallback when evaluating the `dom.c`-expanded affine law at `cheb.center` suffers severe
    // cancellation: solve the already-factored KKT system directly at `c_orig` with EFT-IR and
    // require BOTH zero-trust `verify_kkt_orig <= 1e-9` AND H-rep unit-slack consistency
    // `max_slack_err <= 1e-10` across every inactive primal and active inequality dual row,
    // fail-closing `(r_lo, r_hi)` by `max_slack_err`.
    if !kkt_verified {
        let (mut rhs_c, mut x_c) = (vec![0.0f64; d], vec![0.0f64; d]);
        for i in 0..n {
            rhs_c[i] = -eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], &c_orig);
        }
        for (ci, &r_idx) in rows.iter().enumerate() {
            rhs_c[n + ci] =
                eft_affine_eval(raw.b[r_idx], &raw.b_th[r_idx * p..(r_idx + 1) * p], &c_orig);
        }
        if solver
            .solve_with_eft_ir(&rhs_c, &mut x_c, 4)
            .is_ok_and(|res| res.converged)
        {
            let z_dir = &x_c[0..n];
            let mut lam_dir = vec![0.0f64; m];
            for (ci, &r_idx) in rows.iter().enumerate() {
                let lv = x_c[n + ci];
                lam_dir[r_idx] = if !is_eq[r_idx] && lv < 0.0 && lv > -1e-11 {
                    0.0
                } else {
                    lv
                };
            }
            if verify_kkt_orig(raw, &c_orig, z_dir, &lam_dir).max_scaled <= 1e-9 {
                let box_diam = 2.0 * (p_eff as f64).sqrt() + 1.0;
                let mut max_slack_err = 0.0f64;
                let mut h_idx = dom.bth_norm.len();
                for i in 0..m {
                    if is_active[i] {
                        continue;
                    }
                    let row_p = &a_rows[h_idx * p..(h_idx + 1) * p];
                    let s_hrep = eft_affine_sub(b_rhs[h_idx], row_p, &cheb.center);
                    let rhs_i = eft_affine_eval(raw.b[i], &raw.b_th[i * p..(i + 1) * p], &c_orig);
                    let s_dir = eft_affine_sub(rhs_i, &raw.a[i * n..(i + 1) * n], z_dir);
                    let nrm = dom
                        .free_dims
                        .iter()
                        .fold(0.0f64, |acc, &fj| fmadd(row_p[fj], row_p[fj], acc))
                        .sqrt();
                    max_slack_err =
                        max_slack_err.max(eval_hrep_row_slack_err(s_hrep, s_dir, nrm, box_diam));
                    h_idx += 1;
                }
                for (ci, &r_idx) in rows.iter().enumerate() {
                    if !is_eq[r_idx] {
                        let row_p = &a_rows[h_idx * p..(h_idx + 1) * p];
                        let s_hrep = eft_affine_sub(b_rhs[h_idx], row_p, &cheb.center);
                        let s_dir = x_c[n + ci];
                        let nrm = dom
                            .free_dims
                            .iter()
                            .fold(0.0f64, |acc, &fj| fmadd(row_p[fj], row_p[fj], acc))
                            .sqrt();
                        max_slack_err = max_slack_err
                            .max(eval_hrep_row_slack_err(s_hrep, s_dir, nrm, box_diam));
                        h_idx += 1;
                    }
                }
                debug_assert_eq!(h_idx, q);
                if max_slack_err.is_finite() && max_slack_err <= 1e-10 {
                    kkt_verified = true;
                    r_lo = cheb.r_lower_64 - max_slack_err;
                    r_hi = cheb.r_upper_64 + max_slack_err;
                }
            }
        }
    }

    // Build unit-normalized free-dim H-rep INCLUDING the `2 * p_eff` free-dim unit-box rows!
    let mut unit_a_free = Vec::with_capacity((q + 2 * p_eff) * p_eff);
    let mut unit_b = Vec::with_capacity(q + 2 * p_eff);
    for i in 0..q {
        let row = &a_rows[i * p..(i + 1) * p];
        let nrm = dom
            .free_dims
            .iter()
            .fold(0.0f64, |acc, &fj| fmadd(row[fj], row[fj], acc))
            .sqrt();
        if nrm > 1e-14 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for &fj in &dom.free_dims {
                unit_a_free.push(row[fj] * inv);
            }
            unit_b.push(b_rhs[i] * inv);
        }
    }
    for fj in 0..p_eff {
        for &sgn in &[1.0f64, -1.0] {
            for col in 0..p_eff {
                unit_a_free.push(if col == fj { sgn } else { 0.0 });
            }
            unit_b.push(1.0);
        }
    }

    Some(LocalCrBall {
        center: cheb.center.into_vec(),
        r_lo,
        r_hi,
        unit_a_free,
        unit_b,
        kkt_verified,
    })
}

#[inline]
fn push_unit_free_row(
    dom: &RawNormDomain,
    row_p: &[f64],
    rhs_val: f64,
    hole_a_free: &mut Vec<f64>,
    hole_b: &mut Vec<f64>,
    hole_norms: &mut Vec<f64>,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
) -> bool {
    let nrm = dom
        .free_dims
        .iter()
        .fold(0.0f64, |acc, &fj| fmadd(row_p[fj], row_p[fj], acc))
        .sqrt();
    if nrm <= 1e-14 || !nrm.is_finite() {
        return false;
    }
    let (inv, ub) = (1.0 / nrm, rhs_val / nrm);
    for &fj in &dom.free_dims {
        let u = row_p[fj] * inv;
        hole_a_free.push(u);
        lp_a.push(u);
    }
    hole_b.push(ub);
    hole_norms.push(1.0);
    lp_a.push(1.0);
    lp_b.push(ub);
    true
}

#[inline]
fn push_negated_free_facet(
    u_free: &[f64],
    b_unit: f64,
    hole_a_free: &mut Vec<f64>,
    hole_b: &mut Vec<f64>,
    hole_norms: &mut Vec<f64>,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
) {
    for &u in u_free {
        hole_a_free.push(-u);
        lp_a.push(-u);
    }
    hole_b.push(-b_unit);
    hole_norms.push(1.0);
    lp_a.push(1.0);
    lp_b.push(-b_unit);
}

/// Zero-trust validation and insertion of a certified Farkas cut `fc` into the Step-B hole LP.
/// Returns `true` iff `fc` strictly separates `infeas_pt_norm` (`unit_a^T x > unit_b + 1e-12`),
/// is not already dominated by an existing hole constraint (preventing no-op split loops),
/// and is appended to `hole_*` and `cut_lp_*`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_push_separating_farkas_cut(
    dom: &RawNormDomain,
    fc: &CachedFarkasCut,
    infeas_pt_norm: &[f64],
    hole_a_free: &mut Vec<f64>,
    hole_b: &mut Vec<f64>,
    hole_norms: &mut Vec<f64>,
    cut_lp_a: &mut Vec<f64>,
    cut_lp_b: &mut Vec<f64>,
) -> bool {
    if !fc.strictly_separates(infeas_pt_norm, 1e-12) {
        return false;
    }
    let p_eff = dom.free_dims.len();
    let nrm = dom
        .free_dims
        .iter()
        .fold(0.0f64, |acc, &fj| fmadd(fc.unit_a[fj], fc.unit_a[fj], acc))
        .sqrt();
    if nrm <= 1e-14 || !nrm.is_finite() {
        return false;
    }
    let (inv, ub) = (1.0 / nrm, fc.unit_b / nrm);
    if !ub.is_finite() {
        return false;
    }
    // Guard against re-inserting an identical/dominated cut that cannot shrink the hole LP.
    // On `[-1, 1]^p_eff`, `||u_new - u_old||_1 + max(0, b_old - b_new) <= 1e-12` guarantees
    // `u_new^T x - b_new <= u_old^T x - b_old + 1e-12` everywhere in `K_norm`.
    let q_cur = hole_b.len();
    for row_i in 0..q_cur {
        let existing_a = &hole_a_free[row_i * p_eff..(row_i + 1) * p_eff];
        let mut l1_diff = (hole_b[row_i] - ub).max(0.0);
        if l1_diff > 1e-12 {
            continue;
        }
        for (fj, &oj) in dom.free_dims.iter().enumerate() {
            l1_diff += (fc.unit_a[oj] * inv - existing_a[fj]).abs();
            if l1_diff > 1e-12 {
                break;
            }
        }
        if l1_diff <= 1e-12 {
            return false;
        }
    }
    cut_lp_a.clear();
    cut_lp_b.clear();
    push_unit_free_row(
        dom,
        &fc.unit_a,
        fc.unit_b,
        hole_a_free,
        hole_b,
        hole_norms,
        cut_lp_a,
        cut_lp_b,
    )
}

/// Select the separating facet of `tp` (`is_exact_cr`) violated by `theta_0_norm` (or on seam with
/// `center_full` penetrating `tp` across that facet).
fn select_thin_poly_sep_facet(
    tp: &CachedThinPoly,
    free_dims: &[usize],
    theta_0_norm: &[f64],
    center_opt: Option<&[f64]>,
) -> Option<(usize, bool)> {
    if let Some((fi, viol)) = tp.most_violated_facet_free(theta_0_norm, free_dims) {
        if viol > 1e-12 {
            return Some((fi, false));
        }
    }
    let c_pt = center_opt?;
    let (mut best_f, mut deepest_pen) = (None, -1e-12_f64);
    for i in 0..tp.q {
        let row = &tp.unit_a_free[i * tp.p_eff..(i + 1) * tp.p_eff];
        let v0 = free_dims.iter().enumerate().fold(0.0f64, |acc, (fj, &oj)| {
            fmadd(row[fj], theta_0_norm[oj], acc)
        }) - tp.unit_b[i];
        if v0 >= -1e-11 {
            let vc = free_dims
                .iter()
                .enumerate()
                .fold(0.0f64, |acc, (fj, &oj)| fmadd(row[fj], c_pt[oj], acc))
                - tp.unit_b[i];
            if vc < deepest_pen {
                deepest_pen = vc;
                best_f = Some(i);
            }
        }
    }
    best_f.map(|fi| (fi, true))
}

/// Audit a single uncovered point `theta_0_norm` in `K_norm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_uncovered_witness(
    raw: &MpqpRaw,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    bvh_hits: &mut Vec<usize>,
    solver_cell: &OnceLock<Result<OnlineSolver, String>>,
    ws: &mut OnlineWorkspace,
    caches: &mut GapAuditCaches<'_>,
    hub: Option<&SharedGapHub>,
    strict_convex: bool,
    theta_0_norm: &[f64],
    key: (usize, usize),
    r_cut: f64,
    cover_tol: f64,
    deadline: Option<Instant>,
    timed_out_flag: Option<&AtomicBool>,
    remaining_cap: usize,
    worker_acc: &mut GapWorkerAcc,
) -> WitnessOutcome {
    if caches.is_farkas_infeasible(theta_0_norm) {
        return WitnessOutcome::Infeasible;
    }
    if let Some(thin_hit) = caches.check_thin_poly_hit(dom, regions, theta_0_norm, r_cut) {
        return match thin_hit {
            Some(tp_idx) => WitnessOutcome::CoveredByThin(tp_idx),
            None => WitnessOutcome::Covered,
        };
    }
    if worker_acc.is_covered_by_local_gap(theta_0_norm, r_cut) {
        return WitnessOutcome::Covered;
    }
    if timed_out_flag.is_some_and(|f| f.load(Ordering::Relaxed))
        || deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        worker_acc.timed_out = true;
        if let Some(flag) = timed_out_flag {
            flag.store(true, Ordering::Relaxed);
        }
        return WitnessOutcome::Covered;
    }

    let solver = match solver_cell.get_or_init(|| OnlineSolver::from_raw(raw)) {
        Ok(s) => s,
        Err(e) => {
            worker_acc.record_unresolved(
                key,
                format!("[gap] OnlineSolver init failed: {e}"),
                remaining_cap,
            );
            return WitnessOutcome::Covered;
        }
    };

    let theta_0_orig = dom.norm_to_orig(theta_0_norm);
    let active_opt = match classify_point_feasibility(
        raw,
        dom,
        solver,
        ws,
        caches,
        hub,
        strict_convex,
        &theta_0_orig,
        false,
        deadline,
    ) {
        PointFeas::Infeasible(_) => {
            return WitnessOutcome::Infeasible;
        }
        PointFeas::Feasible(act) => act,
        PointFeas::Unknown => {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                worker_acc.timed_out = true;
                if let Some(flag) = timed_out_flag {
                    flag.store(true, Ordering::Relaxed);
                }
                return WitnessOutcome::Covered;
            }
            worker_acc.record_unresolved(
                key,
                format!("[gap] unresolved point feasibility at uncovered point {theta_0_norm:?}"),
                remaining_cap,
            );
            return WitnessOutcome::Covered;
        }
    };

    if dom.free_dims.is_empty() {
        worker_acc.record_gap(
            key,
            theta_0_norm,
            theta_0_norm.to_vec(),
            r_cut,
            r_cut,
            true,
            format!("[gap] uncovered feasible 0D fixed-parameter point {theta_0_orig:?}"),
        );
        return WitnessOutcome::Covered;
    }

    // Step A: Direct local critical-region KKT + Chebyshev ball when `OnlineSolver` supplied an active set.
    if let Some(ref act_set) = active_opt {
        if let Some(loc) = local_active_set_cheb_ball(raw, dom, act_set, deadline) {
            if loc.r_lo >= r_cut
                && find_covering_region(
                    regions,
                    bvh,
                    &loc.center,
                    cover_tol,
                    &mut caches.last_hit_region,
                )
                .is_none()
            {
                let c_orig = dom.norm_to_orig(&loc.center);
                if matches!(
                    classify_point_feasibility(
                        raw,
                        dom,
                        solver,
                        ws,
                        caches,
                        hub,
                        strict_convex,
                        &c_orig,
                        false,
                        deadline
                    ),
                    PointFeas::Feasible(_)
                ) {
                    let reason = format!(
                        "[gap] missed critical region with certified r_norm={:.3e} >= r_cut={r_cut:.3e} at center {:?}",
                        loc.r_lo, loc.center
                    );
                    worker_acc.record_gap(
                        key,
                        theta_0_norm,
                        loc.center,
                        loc.r_lo,
                        r_cut,
                        true,
                        reason,
                    );
                    return WitnessOutcome::Covered;
                }
            } else if loc.kkt_verified && loc.r_hi < r_cut {
                let tp = CachedThinPoly::build(
                    dom.free_dims.len(),
                    loc.unit_a_free,
                    loc.unit_b,
                    true,
                    Vec::new(),
                );
                let strict_in = tp.max_violation_free(theta_0_norm, &dom.free_dims) < -1e-11;
                match caches.push_thin_poly(tp) {
                    Ok(tp_idx) => {
                        if let Some(h) = hub {
                            h.publish_thin_poly(&caches.thin_polys[tp_idx]);
                        }
                        if strict_in {
                            return WitnessOutcome::CoveredByThin(tp_idx);
                        }
                    }
                    Err(tp_uncached) => {
                        if strict_in {
                            return WitnessOutcome::CoveredByThinUncached(Box::new(tp_uncached));
                        }
                    }
                }
            }
        }
    }

    // Step B: Warm-started separating hole-ball LP (`P_hole = K_norm \ union int(R) \ union int(T_exact)`).
    // Lazily allocate `reg_stamp` ONLY when Step B cutting planes actually run (prevents O(T * N_cr) memory bloat).
    if caches.reg_stamp.len() < regions.len() {
        caches.reg_stamp.resize(regions.len(), 0);
    }
    if caches.thin_stamp.len() < caches.thin_polys.len() {
        caches.thin_stamp.resize(caches.thin_polys.len(), 0);
    }
    let (p, p_eff) = (dom.p, dom.free_dims.len());
    let d = p_eff + 1;
    let mut c_lp = vec![0.0f64; d];
    c_lp[p_eff] = -1.0;

    let (mut hole_a_free, mut hole_b, mut hole_norms) = (Vec::new(), Vec::new(), Vec::new());
    let (mut lp_a, mut lp_b) = (Vec::new(), Vec::new());
    let mut used_separators: Vec<(usize, usize)> = Vec::new();
    let mut used_exact_thin = false;
    let stamp = caches.next_stamp();

    for i in 0..dom.n_ath {
        push_unit_free_row(
            dom,
            &dom.ath_norm[i * p..(i + 1) * p],
            dom.bth_norm[i],
            &mut hole_a_free,
            &mut hole_b,
            &mut hole_norms,
            &mut lp_a,
            &mut lp_b,
        );
    }
    for fc in &caches.farkas_cuts {
        push_unit_free_row(
            dom,
            &fc.unit_a,
            fc.unit_b,
            &mut hole_a_free,
            &mut hole_b,
            &mut hole_norms,
            &mut lp_a,
            &mut lp_b,
        );
    }

    let init_rad = (8.0 * r_cut).clamp(0.02, 0.2);
    bvh.query_point(theta_0_norm, init_rad, bvh_hits);
    let mut scored: Vec<(f64, usize)> = bvh_hits
        .iter()
        .copied()
        .filter_map(|r_idx| {
            let v = regions[r_idx].max_norm_violation(theta_0_norm);
            (v.is_finite() && v >= 0.0).then_some((v, r_idx))
        })
        .collect();
    if scored.len() > 16 {
        scored.select_nth_unstable_by(16, |a, b| a.0.total_cmp(&b.0));
        scored.truncate(16);
    }
    let mut neg_row = vec![0.0f64; p];
    for &(_, r_idx) in &scored {
        if caches.reg_stamp[r_idx] != stamp {
            if let Some((fi, viol)) = regions[r_idx].most_violated_facet(theta_0_norm) {
                if viol > -1e-12 {
                    let u = &regions[r_idx].unit_a[fi * p..(fi + 1) * p];
                    for j in 0..p {
                        neg_row[j] = -u[j];
                    }
                    if push_unit_free_row(
                        dom,
                        &neg_row,
                        -regions[r_idx].unit_b[fi],
                        &mut hole_a_free,
                        &mut hole_b,
                        &mut hole_norms,
                        &mut lp_a,
                        &mut lp_b,
                    ) {
                        used_separators.push((r_idx, fi));
                        caches.reg_stamp[r_idx] = stamp;
                    }
                }
            }
        }
    }
    for (ti, tp) in caches.thin_polys.iter().enumerate() {
        if tp.is_exact_cr
            && tp.p_eff == p_eff
            && tp.in_aabb_free(theta_0_norm, &dom.free_dims, init_rad)
        {
            if let Some((fi, false)) =
                select_thin_poly_sep_facet(tp, &dom.free_dims, theta_0_norm, None)
            {
                push_negated_free_facet(
                    &tp.unit_a_free[fi * p_eff..(fi + 1) * p_eff],
                    tp.unit_b[fi],
                    &mut hole_a_free,
                    &mut hole_b,
                    &mut hole_norms,
                    &mut lp_a,
                    &mut lp_b,
                );
                caches.thin_stamp[ti] = stamp;
                used_exact_thin = true;
            }
        }
    }
    for fj in 0..p_eff {
        for &sgn in &[1.0f64, -1.0] {
            for k in 0..p_eff {
                let v = if k == fj { sgn } else { 0.0 };
                hole_a_free.push(v);
                lp_a.push(v);
            }
            hole_b.push(1.0);
            hole_norms.push(1.0);
            lp_a.push(1.0);
            lp_b.push(1.0);
        }
    }

    let mut lp = DualSimplexLp::new(d, &c_lp, &lp_a, &lp_b);
    lp.set_deadline(deadline);
    let (mut cut_lp_a, mut cut_lp_b, mut center_full) = (Vec::new(), Vec::new(), vec![0.0f64; p]);

    for _iter in 0..48 {
        if timed_out_flag.is_some_and(|f| f.load(Ordering::Relaxed))
            || deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            worker_acc.timed_out = true;
            if let Some(flag) = timed_out_flag {
                flag.store(true, Ordering::Relaxed);
            }
            return WitnessOutcome::Covered;
        }
        let cert = lp.solve();
        if cert.status == LpStatus::Infeasible {
            return WitnessOutcome::Covered;
        }
        if cert.status != LpStatus::Optimal {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                worker_acc.timed_out = true;
                if let Some(flag) = timed_out_flag {
                    flag.store(true, Ordering::Relaxed);
                }
                return WitnessOutcome::Covered;
            }
            worker_acc.record_unresolved(
                key,
                format!(
                    "[gap] hole Chebyshev LP returned {:?} near {theta_0_norm:?}",
                    cert.status
                ),
                remaining_cap,
            );
            return WitnessOutcome::Covered;
        }

        let (q_cur, center_free) = (hole_b.len(), &cert.x[0..p_eff]);
        let mut r_lower = f64::INFINITY;
        for i in 0..q_cur {
            let (dot, dot_err) =
                neumaier_dot_with_err(&hole_a_free[i * p_eff..(i + 1) * p_eff], center_free);
            let slack = hole_b[i] - dot;
            r_lower = r_lower
                .min((slack - (dot_err + 2.5e-16 * (hole_b[i].abs() + dot.abs()))) / hole_norms[i]);
        }
        let zero_errs = vec![0.0f64; q_cur];
        let r_upper = cert_below_from_y_f64(
            &hole_a_free,
            &hole_b,
            &hole_norms,
            &zero_errs,
            q_cur,
            p_eff,
            &cert.y,
        )
        .unwrap_or(f64::INFINITY);

        if r_upper < r_cut {
            if !used_exact_thin && caches.thin_polys.len() < 512 {
                if let Ok(tp_idx) = caches.push_thin_poly(CachedThinPoly::build(
                    p_eff,
                    hole_a_free,
                    hole_b,
                    false,
                    used_separators,
                )) {
                    if let Some(h) = hub {
                        h.publish_thin_poly(&caches.thin_polys[tp_idx]);
                    }
                }
            }
            return WitnessOutcome::Covered;
        }

        center_full.fill(0.0);
        for (fj, &orig_j) in dom.free_dims.iter().enumerate() {
            center_full[orig_j] = center_free[fj];
        }

        // Lazy separator cuts for emitted `regions` AND cached `is_exact_cr` `thin_polys`!
        cut_lp_a.clear();
        cut_lp_b.clear();
        bvh.query_point(&center_full, r_cut, bvh_hits);
        for &r_idx in bvh_hits.iter() {
            if caches.reg_stamp[r_idx] != stamp
                && regions[r_idx].max_norm_violation(&center_full)
                    < r_cut - 1e-10_f64.min(0.01 * r_cut)
            {
                if let Some((fi, viol)) = regions[r_idx].most_violated_facet(theta_0_norm) {
                    if viol > -1e-12 {
                        let u = &regions[r_idx].unit_a[fi * p..(fi + 1) * p];
                        for j in 0..p {
                            neg_row[j] = -u[j];
                        }
                        if push_unit_free_row(
                            dom,
                            &neg_row,
                            -regions[r_idx].unit_b[fi],
                            &mut hole_a_free,
                            &mut hole_b,
                            &mut hole_norms,
                            &mut cut_lp_a,
                            &mut cut_lp_b,
                        ) {
                            used_separators.push((r_idx, fi));
                            caches.reg_stamp[r_idx] = stamp;
                        }
                    }
                }
            }
        }
        let mut pushed_seam_thin = false;
        for (ti, tp) in caches.thin_polys.iter().enumerate() {
            if tp.is_exact_cr
                && tp.p_eff == p_eff
                && caches.thin_stamp[ti] != stamp
                && tp.in_aabb_free(&center_full, &dom.free_dims, r_cut)
                && tp.max_violation_free(&center_full, &dom.free_dims)
                    < r_cut - 1e-10_f64.min(0.01 * r_cut)
            {
                if let Some((fi, is_seam)) =
                    select_thin_poly_sep_facet(tp, &dom.free_dims, theta_0_norm, Some(&center_full))
                {
                    if is_seam && pushed_seam_thin {
                        continue;
                    }
                    push_negated_free_facet(
                        &tp.unit_a_free[fi * p_eff..(fi + 1) * p_eff],
                        tp.unit_b[fi],
                        &mut hole_a_free,
                        &mut hole_b,
                        &mut hole_norms,
                        &mut cut_lp_a,
                        &mut cut_lp_b,
                    );
                    caches.thin_stamp[ti] = stamp;
                    used_exact_thin = true;
                    if is_seam {
                        pushed_seam_thin = true;
                    }
                }
            }
        }
        if !cut_lp_b.is_empty() {
            lp.push_cut_rows(&cut_lp_a, &cut_lp_b);
            continue;
        }

        // Ball-center feasibility + active-set introspection!
        let c_orig = dom.norm_to_orig(&center_full);
        match classify_point_feasibility(
            raw,
            dom,
            solver,
            ws,
            caches,
            hub,
            strict_convex,
            &c_orig,
            true,
            deadline,
        ) {
            PointFeas::Infeasible(c_farkas) => {
                if let Some(fc) = c_farkas {
                    if try_push_separating_farkas_cut(
                        dom,
                        &fc,
                        &center_full,
                        &mut hole_a_free,
                        &mut hole_b,
                        &mut hole_norms,
                        &mut cut_lp_a,
                        &mut cut_lp_b,
                    ) {
                        lp.push_cut_rows(&cut_lp_a, &cut_lp_b);
                        continue;
                    }
                }
                worker_acc.record_unresolved(
                    key,
                    format!(
                        "[gap] infeasible hole center without Farkas cut at theta_norm={center_full:?}"
                    ),
                    remaining_cap,
                );
                return WitnessOutcome::Covered;
            }
            PointFeas::Feasible(c_act) => {
                if let Some(ref act_c) = c_act {
                    if let Some(loc) = local_active_set_cheb_ball(raw, dom, act_c, deadline) {
                        if loc.r_lo >= r_cut
                            && find_covering_region(
                                regions,
                                bvh,
                                &loc.center,
                                cover_tol,
                                &mut caches.last_hit_region,
                            )
                            .is_none()
                        {
                            let reason = format!(
                                "[gap] missed critical region with certified r_norm={:.3e} >= r_cut={r_cut:.3e} at center {:?}",
                                loc.r_lo, loc.center
                            );
                            worker_acc.record_gap(
                                key,
                                theta_0_norm,
                                loc.center,
                                loc.r_lo,
                                r_cut,
                                true,
                                reason,
                            );
                            return WitnessOutcome::Covered;
                        } else if loc.kkt_verified && loc.r_hi < r_cut {
                            let tp = CachedThinPoly::build(
                                p_eff,
                                loc.unit_a_free,
                                loc.unit_b,
                                true,
                                Vec::new(),
                            );
                            let strict_in_0 =
                                tp.max_violation_free(theta_0_norm, &dom.free_dims) < -1e-11;
                            let sep_f = select_thin_poly_sep_facet(
                                &tp,
                                &dom.free_dims,
                                theta_0_norm,
                                Some(&center_full),
                            );
                            let u_slice = sep_f.map(|(fi, _)| {
                                (
                                    tp.unit_a_free[fi * p_eff..(fi + 1) * p_eff].to_vec(),
                                    tp.unit_b[fi],
                                )
                            });
                            let tp_idx = match caches.push_thin_poly(tp) {
                                Ok(ti) => {
                                    if let Some(h) = hub {
                                        h.publish_thin_poly(&caches.thin_polys[ti]);
                                    }
                                    if strict_in_0 {
                                        return WitnessOutcome::CoveredByThin(ti);
                                    }
                                    Some(ti)
                                }
                                Err(tp_uncached) => {
                                    if strict_in_0 {
                                        return WitnessOutcome::CoveredByThinUncached(Box::new(
                                            tp_uncached,
                                        ));
                                    }
                                    None
                                }
                            };
                            if let Some((uf, ub)) = u_slice {
                                if let Some(ti) = tp_idx {
                                    caches.thin_stamp[ti] = stamp;
                                }
                                used_exact_thin = true;
                                cut_lp_a.clear();
                                cut_lp_b.clear();
                                push_negated_free_facet(
                                    &uf,
                                    ub,
                                    &mut hole_a_free,
                                    &mut hole_b,
                                    &mut hole_norms,
                                    &mut cut_lp_a,
                                    &mut cut_lp_b,
                                );
                                lp.push_cut_rows(&cut_lp_a, &cut_lp_b);
                                continue;
                            }
                        }
                    }
                }
            }
            PointFeas::Unknown => {
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    worker_acc.timed_out = true;
                    if let Some(flag) = timed_out_flag {
                        flag.store(true, Ordering::Relaxed);
                    }
                    return WitnessOutcome::Covered;
                }
                worker_acc.record_unresolved(
                    key,
                    format!("[gap] unresolved feasibility at hole center {center_full:?}"),
                    remaining_cap,
                );
                return WitnessOutcome::Covered;
            }
        }

        // Check `2 * p_eff` extremal ball points `center +- (0.999 * r_cut) e_j` with Farkas & thin-CR introspection!
        let (mut boundary_cut, step) = (false, 0.999 * r_cut);
        let mut b_pt = center_full.clone();
        for &j in &dom.free_dims {
            for &sgn in &[1.0f64, -1.0f64] {
                b_pt[j] = center_full[j] + sgn * step;
                let b_orig = dom.norm_to_orig(&b_pt);
                match classify_point_feasibility(
                    raw,
                    dom,
                    solver,
                    ws,
                    caches,
                    hub,
                    strict_convex,
                    &b_orig,
                    true,
                    deadline,
                ) {
                    PointFeas::Feasible(b_act) => {
                        if let Some(ref act_b) = b_act {
                            if caches
                                .check_thin_poly_hit(dom, regions, &b_pt, r_cut)
                                .is_none()
                            {
                                if let Some(loc) =
                                    local_active_set_cheb_ball(raw, dom, act_b, deadline)
                                {
                                    if loc.r_lo >= r_cut
                                        && find_covering_region(
                                            regions,
                                            bvh,
                                            &loc.center,
                                            cover_tol,
                                            &mut caches.last_hit_region,
                                        )
                                        .is_none()
                                    {
                                        let reason = format!(
                                            "[gap] missed critical region with certified r_norm={:.3e} >= r_cut={r_cut:.3e} at center {:?}",
                                            loc.r_lo, loc.center
                                        );
                                        worker_acc.record_gap(
                                            key,
                                            theta_0_norm,
                                            loc.center,
                                            loc.r_lo,
                                            r_cut,
                                            true,
                                            reason,
                                        );
                                        return WitnessOutcome::Covered;
                                    } else if loc.kkt_verified && loc.r_hi < r_cut {
                                        let tp = CachedThinPoly::build(
                                            p_eff,
                                            loc.unit_a_free,
                                            loc.unit_b,
                                            true,
                                            Vec::new(),
                                        );
                                        let strict_in_0 = tp
                                            .max_violation_free(theta_0_norm, &dom.free_dims)
                                            < -1e-11;
                                        let sep_f = select_thin_poly_sep_facet(
                                            &tp,
                                            &dom.free_dims,
                                            theta_0_norm,
                                            Some(&b_pt),
                                        );
                                        let u_slice = sep_f.map(|(fi, _)| {
                                            (
                                                tp.unit_a_free[fi * p_eff..(fi + 1) * p_eff]
                                                    .to_vec(),
                                                tp.unit_b[fi],
                                            )
                                        });
                                        let tp_idx = match caches.push_thin_poly(tp) {
                                            Ok(ti) => {
                                                if let Some(h) = hub {
                                                    h.publish_thin_poly(&caches.thin_polys[ti]);
                                                }
                                                if strict_in_0 {
                                                    return WitnessOutcome::CoveredByThin(ti);
                                                }
                                                Some(ti)
                                            }
                                            Err(tp_uncached) => {
                                                if strict_in_0 {
                                                    return WitnessOutcome::CoveredByThinUncached(
                                                        Box::new(tp_uncached),
                                                    );
                                                }
                                                None
                                            }
                                        };
                                        if let Some((uf, ub)) = u_slice {
                                            if let Some(ti) = tp_idx {
                                                caches.thin_stamp[ti] = stamp;
                                            }
                                            used_exact_thin = true;
                                            cut_lp_a.clear();
                                            cut_lp_b.clear();
                                            push_negated_free_facet(
                                                &uf,
                                                ub,
                                                &mut hole_a_free,
                                                &mut hole_b,
                                                &mut hole_norms,
                                                &mut cut_lp_a,
                                                &mut cut_lp_b,
                                            );
                                            lp.push_cut_rows(&cut_lp_a, &cut_lp_b);
                                            boundary_cut = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    PointFeas::Infeasible(b_farkas) => {
                        if let Some(fc) = b_farkas {
                            if try_push_separating_farkas_cut(
                                dom,
                                &fc,
                                &b_pt,
                                &mut hole_a_free,
                                &mut hole_b,
                                &mut hole_norms,
                                &mut cut_lp_a,
                                &mut cut_lp_b,
                            ) {
                                lp.push_cut_rows(&cut_lp_a, &cut_lp_b);
                                boundary_cut = true;
                                break;
                            }
                        }
                        worker_acc.record_unresolved(
                            key,
                            format!("[gap] unresolved boundary feasibility at theta_norm={b_pt:?}"),
                            remaining_cap,
                        );
                        return WitnessOutcome::Covered;
                    }
                    PointFeas::Unknown => {
                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                            worker_acc.timed_out = true;
                            if let Some(flag) = timed_out_flag {
                                flag.store(true, Ordering::Relaxed);
                            }
                            return WitnessOutcome::Covered;
                        }
                        worker_acc.record_unresolved(
                            key,
                            format!("[gap] unresolved feasibility at hole boundary {b_pt:?}"),
                            remaining_cap,
                        );
                        return WitnessOutcome::Covered;
                    }
                }
            }
            b_pt[j] = center_full[j];
            if boundary_cut {
                break;
            }
        }
        if boundary_cut {
            continue;
        }

        let (is_true_gap, reason) = if r_lower >= r_cut {
            (
                true,
                format!(
                    "[gap] certified uncovered feasible hole r_norm={r_lower:.3e} >= r_cut={r_cut:.3e} at theta_norm={center_full:?}"
                ),
            )
        } else {
            (
                false,
                format!(
                    "[gap] uncovered feasible hole straddles r_cut={r_cut:.3e}: r_lower={r_lower:.3e}, r_upper={r_upper:.3e} at theta_norm={center_full:?}"
                ),
            )
        };
        worker_acc.record_gap(
            key,
            theta_0_norm,
            center_full,
            r_lower.max(r_cut),
            r_cut,
            is_true_gap,
            reason,
        );
        return WitnessOutcome::Covered;
    }

    worker_acc.record_unresolved(
        key,
        format!("[gap] hole cutting-plane did not resolve within 48 iters near {theta_0_norm:?}"),
        remaining_cap,
    );
    WitnessOutcome::Covered
}
