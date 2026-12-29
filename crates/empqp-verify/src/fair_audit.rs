//! Cross-solver completeness and accuracy fair-audit protocol (`Tier-A` and `Tier-B`).
//!
//! # Architectural Boundary
//! Evaluates external explicit mpQP/mpLP lookup tables ([`ExternalTable`]) against certified
//! large-region witnesses (`r_norm > 1e-6`) derived directly from `&MpqpRaw` without random sampling
//! and without trusting uncertified solver-reported radii. Unaudited or ambiguous cases always map
//! to [`AuditStatus::Unknown`], never [`AuditStatus::Pass`].
//!
//! # Key Types
//! - [`CertifiedWitness`] & [`WitnessCertificationSummary`]: Regions independently certified to have
//!   exact normalized Chebyshev radius `> 1e-6` and scaled ball-wide KKT residual `<= 1e-9`.
//! - [`TierAResult`], [`TierAMiss`], & [`TierAMissKind`]: Point-level containment, primal-feasibility,
//!   and objective-optimality audit outcomes against an external table.
//! - [`TierBResult`] & [`FairAuditRow`]: Strictly-convex-only distinct-law pre-filter and summary table row.
//!
//! # Core Functions & Data Flow
//! - [`certify_large_witnesses`]: Solves exact Chebyshev ball LPs in `K_norm` and region halfspaces
//!   and runs [`crate::kkt::verify_region_kkt_and_ball`] across `B_2(theta_c_norm, 1e-6)`.
//! - [`audit_external_tier_a`]: Audits external region containment (`<= 1e-7`), degenerate zero-normal
//!   rows, EFT primal violations, and minimum feasible objective values across overlapping candidates.
//! - [`compute_tier_b_distinct_laws`] & [`build_fair_audit_row`]: Deduplicate normalized control laws
//!   on strictly convex instances and assemble transparent dual-table benchmark rows.

use empqp_core::eft::eft_dot_value;
use empqp_core::lp::ChebStatus;
use empqp_core::types::{ExplicitSolution, MpqpRaw, SolveStatus, BENCHMARK_RADIUS, R_MIN};

use crate::geometry::{
    is_strictly_convex_raw, normalized_law_diff, NormalizedRegion, RawNormDomain,
};
use crate::kkt::verify_region_kkt_and_ball;
use crate::structural::eval_law_eft;
use crate::types::{
    AuditStatus, CertifiedWitness, ExternalTable, FairAuditRow, TierAMiss, TierAMissKind,
    TierAResult, TierBResult, WitnessCertificationSummary,
};

const TIER_A_COVER_SLACK_NORM: f64 = 1e-7;
const TIER_A_PRIMAL_TOL: f64 = 1e-6;
const TIER_A_OBJ_TOL: f64 = 1e-6;
const STEP2_KKT_TOL: f64 = 1e-9;
const TIER_B_LAW_SEP: f64 = 1e-6;

/// Stage 1 & 2: Certify 100% of `r_norm > 1e-6` regions directly against `&MpqpRaw`.
///
/// Computes exact normalized Chebyshev balls via `solve_chebyshev_ball_lp` (never trusting
/// `sol.cheb_radii_norm` alone), checks strict `> 1e-6` margin inside `K_norm` and all region
/// halfspaces, verifies componentwise scaled KKT `<= 1e-9` at `theta_c`, and certifies
/// ball-wide affine KKT validity across `B_2(theta_c_norm, 1e-6)`.
pub fn certify_large_witnesses(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
) -> WitnessCertificationSummary {
    let mut summary = WitnessCertificationSummary {
        certified: Vec::new(),
        n_emp_ge_rmin: 0,
        n_emp_gt_1e6: 0,
        n_uncertified_gt_1e6: 0,
        notes: Vec::new(),
    };

    if let Err(e) = raw.validate_structure() {
        summary.notes.push(format!("invalid MpqpRaw: {e}"));
        summary.n_uncertified_gt_1e6 = sol.n_regions.max(1);
        return summary;
    }
    if sol.status != SolveStatus::Solved {
        summary.notes.push(format!(
            "ExplicitSolution status is {:?} (expected Solved)",
            sol.status
        ));
        summary.n_uncertified_gt_1e6 = sol.n_regions.max(1);
        return summary;
    }
    if sol.n != raw.n
        || sol.m != raw.m
        || sol.p != raw.p
        || (sol.n_regions > 0 && !sol.has_primal_laws())
    {
        summary
            .notes
            .push("ExplicitSolution dimensions mismatch or missing primal laws".to_string());
        summary.n_uncertified_gt_1e6 = sol.n_regions.max(1);
        return summary;
    }

    let dom = RawNormDomain::from_raw(raw);
    let n = raw.n;
    let p = raw.p;
    let mut z_star = vec![0.0f64; n];

    for r in 0..sol.n_regions {
        let (a_orig, b_orig) = sol.region_halfspaces(r);
        let reg = NormalizedRegion::build(&dom, a_orig, b_orig);
        if reg.cheb_lp.status != ChebStatus::Optimal {
            if sol.cheb_radii_norm.get(r).copied().unwrap_or(0.0) > BENCHMARK_RADIUS {
                summary.n_uncertified_gt_1e6 += 1;
                summary.notes.push(format!(
                    "region {r} Chebyshev LP failed ({:?})",
                    reg.cheb_lp.status
                ));
            }
            continue;
        }

        let r_exact = reg.cheb_lp.r_lower_64;
        if r_exact >= R_MIN {
            summary.n_emp_ge_rmin += 1;
        }
        if r_exact <= BENCHMARK_RADIUS {
            // Check whether upper bound straddles `1e-6` ambiguously.
            if reg.cheb_lp.r_upper_64 > BENCHMARK_RADIUS + 1e-9
                && sol.cheb_radii_norm.get(r).copied().unwrap_or(0.0) > BENCHMARK_RADIUS
            {
                summary.n_emp_gt_1e6 += 1;
                summary.n_uncertified_gt_1e6 += 1;
                summary.notes.push(format!(
                    "region {r} exact radius straddles 1e-6: [{:.3e}, {:.3e}]",
                    r_exact, reg.cheb_lp.r_upper_64
                ));
            }
            continue;
        }

        summary.n_emp_gt_1e6 += 1;

        // Step 1: Verify strict `> 1e-6` margin at `theta_c_norm` in both `K_norm` and region H-rep.
        let theta_c_norm = reg.cheb_lp.center.to_vec();
        let k_margin = dom.k_norm_margin(&theta_c_norm);
        let r_margin = reg.strict_margin(&theta_c_norm);
        if k_margin <= BENCHMARK_RADIUS || r_margin <= BENCHMARK_RADIUS {
            summary.n_uncertified_gt_1e6 += 1;
            summary.notes.push(format!(
                "region {r} failed Step-1 strict margin > 1e-6 (k_margin={k_margin:.3e}, r_margin={r_margin:.3e})"
            ));
            continue;
        }

        let theta_c_orig = dom.norm_to_orig(&theta_c_norm);

        // Step 2: Independent original-coordinate KKT <= 1e-9 + ball-wide affine KKT on B_2(theta_c_norm, 1e-6).
        let audit = verify_region_kkt_and_ball(
            raw,
            sol,
            r,
            &dom.c,
            &dom.s,
            &theta_c_norm,
            &theta_c_orig,
            BENCHMARK_RADIUS,
            STEP2_KKT_TOL,
            STEP2_KKT_TOL,
        );
        if !audit.passed {
            summary.n_uncertified_gt_1e6 += 1;
            if let Some(reason) = audit.fail_reason {
                summary.notes.push(format!("Step-2 failed: {reason}"));
            }
            continue;
        }

        let Some((f_z, g_z)) = sol.region_law(r) else {
            summary.n_uncertified_gt_1e6 += 1;
            continue;
        };
        eval_law_eft(f_z, g_z, n, p, &theta_c_orig, &mut z_star);
        let j_star = raw.eval_objective(&z_star, &theta_c_orig);

        summary.certified.push(CertifiedWitness {
            region_idx: r,
            theta_c_norm,
            theta_c_orig,
            r_norm_exact: r_exact,
            z_star: z_star.clone(),
            j_star,
            s_p: audit.point_kkt.s_p,
            s_d: audit.point_kkt.s_d,
            kkt_err: audit.max_err,
            f_z: f_z.to_vec(),
            g_z: g_z.to_vec(),
        });
    }

    summary
}

/// Pre-transformed normalized external region for Tier-A evaluation.
struct NormExternalRegion {
    q: usize,
    a_norm: Vec<f64>,
    b_norm: Vec<f64>,
    norms: Vec<f64>,
    orig_scales: Vec<f64>,
    valid: bool,
}

impl NormExternalRegion {
    fn from_external(
        dom: &RawNormDomain,
        ext_reg: &crate::types::ExternalRegion,
        n: usize,
    ) -> Self {
        let p = dom.p;
        let q = ext_reg.b_orig.len();
        let valid_dims = ext_reg.a_orig.len() == q * p
            && ext_reg.f_z.len() == n * p
            && ext_reg.g_z.len() == n
            && ext_reg.a_orig.iter().all(|v| v.is_finite())
            && ext_reg.b_orig.iter().all(|v| v.is_finite())
            && ext_reg.f_z.iter().all(|v| v.is_finite())
            && ext_reg.g_z.iter().all(|v| v.is_finite());
        if !valid_dims {
            return Self {
                q: 0,
                a_norm: Vec::new(),
                b_norm: Vec::new(),
                norms: Vec::new(),
                orig_scales: Vec::new(),
                valid: false,
            };
        }
        let (a_norm, b_norm, norms, orig_scales) =
            dom.halfspaces_to_norm_with_scales(&ext_reg.a_orig, &ext_reg.b_orig);
        Self {
            q,
            a_norm,
            b_norm,
            norms,
            orig_scales,
            valid: true,
        }
    }

    /// Check normalized containment with scale-invariant zero-normal row handling:
    /// - If `||a_norm||_2 <= 1e-15 * orig_scale`:
    ///   - `b_norm < -1e-12 * orig_scale` (or `< 0.0` when `orig_scale == 0.0`) -> non-containing (`f64::INFINITY`),
    ///   - otherwise -> tautologically satisfied (`0.0`).
    /// - Any non-finite or `NaN` slack immediately returns `f64::INFINITY`.
    fn max_norm_slack_violation(&self, theta_norm: &[f64], p: usize) -> f64 {
        if !self.valid {
            return f64::INFINITY;
        }
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..self.q {
            let nrm = self.norms[i];
            let sc = self.orig_scales[i];
            if !nrm.is_finite() || !sc.is_finite() || !self.b_norm[i].is_finite() {
                return f64::INFINITY;
            }
            let v = if !(nrm > 1e-15 * sc) {
                let infeasible_zero = if sc == 0.0 {
                    self.b_norm[i] < 0.0
                } else {
                    self.b_norm[i] < -1e-12 * sc
                };
                if infeasible_zero {
                    return f64::INFINITY;
                } else {
                    0.0
                }
            } else {
                let row = &self.a_norm[i * p..(i + 1) * p];
                (eft_dot_value(row, theta_norm) - self.b_norm[i]) / nrm
            };
            if v.is_nan() {
                return f64::INFINITY;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if max_v == f64::NEG_INFINITY {
            0.0
        } else {
            max_v
        }
    }
}

/// Exact original-coordinate primal violation using 106-bit EFT dot products.
fn max_primal_violation_eft(raw: &MpqpRaw, z: &[f64], theta: &[f64]) -> f64 {
    let n = raw.n;
    let p = raw.p;
    let mut eq_ptr = 0usize;
    let mut max_v = 0.0f64;
    for i in 0..raw.m {
        while eq_ptr < raw.eq.len() && (raw.eq[eq_ptr] as usize) < i {
            eq_ptr += 1;
        }
        let is_eq = eq_ptr < raw.eq.len() && (raw.eq[eq_ptr] as usize) == i;
        let az = eft_dot_value(&raw.a[i * n..(i + 1) * n], z);
        let rhs = raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], theta);
        let viol = if is_eq {
            (az - rhs).abs()
        } else {
            (az - rhs).max(0.0)
        };
        if !az.is_finite() || !rhs.is_finite() || viol.is_nan() {
            return f64::INFINITY;
        }
        if viol > max_v {
            max_v = viol;
        }
    }
    max_v
}

/// Tier-A: Point-level normalized-coordinate external-table audit.
pub fn audit_external_tier_a(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    ext: &ExternalTable,
) -> TierAResult {
    let mut notes = Vec::new();
    let summary = certify_large_witnesses(raw, sol);
    notes.extend(summary.notes.iter().cloned());

    // Validate raw problem and solution status before evaluating external table.
    let mut precheck_ok = true;
    if raw.validate_structure().is_err() || sol.status != SolveStatus::Solved {
        precheck_ok = false;
    }
    if sol.n != raw.n
        || sol.m != raw.m
        || sol.p != raw.p
        || (sol.n_regions > 0 && !sol.has_primal_laws())
    {
        precheck_ok = false;
    }

    // Pre-check input/domain metadata equivalence.
    let mut meta_ok = precheck_ok && ext.n == raw.n && ext.p == raw.p;
    if precheck_ok && (ext.n != raw.n || ext.p != raw.p) {
        notes.push(format!(
            "metadata dimension mismatch: ext=({}, {}) vs raw=({}, {})",
            ext.n, ext.p, raw.n, raw.p
        ));
    }
    if precheck_ok {
        if let Some(ref thmin) = ext.thmin {
            if thmin.len() != raw.p
                || thmin
                    .iter()
                    .zip(raw.thmin.iter())
                    .any(|(&a, &b)| (a - b).abs() > 1e-11 * (1.0 + b.abs()))
            {
                meta_ok = false;
                notes
                    .push("metadata thmin mismatch between external table and MpqpRaw".to_string());
            }
        }
        if let Some(ref thmax) = ext.thmax {
            if thmax.len() != raw.p
                || thmax
                    .iter()
                    .zip(raw.thmax.iter())
                    .any(|(&a, &b)| (a - b).abs() > 1e-11 * (1.0 + b.abs()))
            {
                meta_ok = false;
                notes
                    .push("metadata thmax mismatch between external table and MpqpRaw".to_string());
            }
        }
        if let Some(ext_eq) = ext.n_eq {
            if ext_eq != raw.n_eq {
                meta_ok = false;
                notes.push(format!(
                    "metadata n_eq mismatch: ext={ext_eq} vs raw={}",
                    raw.n_eq
                ));
            }
        }
    }

    if !meta_ok {
        let unresolved = summary
            .n_emp_gt_1e6
            .max(summary.certified.len())
            .max(summary.n_uncertified_gt_1e6)
            .max(1);
        return TierAResult {
            n_emp_ge_rmin: summary.n_emp_ge_rmin,
            n_emp_gt_1e6: summary.n_emp_gt_1e6,
            n_certified_witnesses: summary.certified.len(),
            n_evaluated: 0,
            n_unresolved: unresolved,
            missed_uncovered: 0,
            missed_infeasible: 0,
            missed_suboptimal: 0,
            missed_total: 0,
            missed_upper_bound: unresolved,
            strict_status: AuditStatus::Unknown,
            relaxed_status: AuditStatus::Unknown,
            misses: Vec::new(),
            notes,
        };
    }

    let dom = RawNormDomain::from_raw(raw);
    let n = raw.n;
    let p = raw.p;
    let norm_ext: Vec<NormExternalRegion> = ext
        .regions
        .iter()
        .map(|er| NormExternalRegion::from_external(&dom, er, n))
        .collect();

    let mut missed_uncovered = 0usize;
    let mut missed_infeasible = 0usize;
    let mut missed_suboptimal = 0usize;
    let mut misses = Vec::new();
    let mut z_ext = vec![0.0f64; n];

    for w in &summary.certified {
        let mut containing = Vec::new();
        let mut min_slack = f64::INFINITY;
        for (er_idx, ner) in norm_ext.iter().enumerate() {
            let v = ner.max_norm_slack_violation(&w.theta_c_norm, p);
            if v < min_slack {
                min_slack = v;
            }
            if v <= TIER_A_COVER_SLACK_NORM {
                containing.push(er_idx);
            }
        }

        if containing.is_empty() {
            missed_uncovered += 1;
            misses.push(TierAMiss {
                region_idx: w.region_idx,
                kind: TierAMissKind::UncoveredHole,
                theta_c_orig: w.theta_c_orig.clone(),
                detail: format!(
                    "uncovered hole: min normalized slack {min_slack:.3e} > {TIER_A_COVER_SLACK_NORM:.1e}"
                ),
            });
            continue;
        }

        // Overlapping external regions rule: evaluate ALL containing external regions and accept
        // the deterministic minimum-objective primal-feasible law.
        let mut best_feas_obj = f64::INFINITY;
        let mut best_primal_viol = f64::INFINITY;
        let mut any_feasible = false;
        let primal_limit = TIER_A_PRIMAL_TOL * w.s_p;

        for &er_idx in &containing {
            let er = &ext.regions[er_idx];
            eval_law_eft(&er.f_z, &er.g_z, n, p, &w.theta_c_orig, &mut z_ext);
            if z_ext.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let p_viol = max_primal_violation_eft(raw, &z_ext, &w.theta_c_orig);
            if p_viol < best_primal_viol {
                best_primal_viol = p_viol;
            }
            if p_viol <= primal_limit {
                let obj = raw.eval_objective(&z_ext, &w.theta_c_orig);
                if obj.is_finite() {
                    if !any_feasible || obj < best_feas_obj {
                        best_feas_obj = obj;
                    }
                    any_feasible = true;
                }
            }
        }

        if !any_feasible {
            missed_infeasible += 1;
            misses.push(TierAMiss {
                region_idx: w.region_idx,
                kind: TierAMissKind::InfeasibleControl,
                theta_c_orig: w.theta_c_orig.clone(),
                detail: format!(
                    "infeasible control across {} containing external region(s): best primal_viol={best_primal_viol:.3e} > {primal_limit:.3e}",
                    containing.len()
                ),
            });
            continue;
        }

        let obj_gap = best_feas_obj - w.j_star;
        let obj_limit = TIER_A_OBJ_TOL * 1.0_f64.max(w.j_star.abs());
        if obj_gap > obj_limit {
            missed_suboptimal += 1;
            misses.push(TierAMiss {
                region_idx: w.region_idx,
                kind: TierAMissKind::SuboptimalControl,
                theta_c_orig: w.theta_c_orig.clone(),
                detail: format!(
                    "suboptimal control: J_ext={best_feas_obj:.6e}, J*={:.6e}, gap={obj_gap:.3e} > {obj_limit:.3e}",
                    w.j_star
                ),
            });
        }
    }

    let n_evaluated = summary.certified.len();
    let n_unresolved = summary.n_uncertified_gt_1e6;
    let missed_total = missed_uncovered + missed_infeasible + missed_suboptimal;
    let missed_upper_bound = missed_total + n_unresolved;

    let strict_status = if missed_total > 0 {
        AuditStatus::Fail
    } else if n_unresolved > 0 {
        AuditStatus::Unknown
    } else {
        AuditStatus::Pass
    };

    let denom = summary.n_emp_gt_1e6.max(1) as f64;
    let relaxed_status = if (missed_total as f64) / denom > 0.01 {
        AuditStatus::Fail
    } else if (missed_upper_bound as f64) / denom <= 0.01 {
        AuditStatus::Pass
    } else {
        AuditStatus::Unknown
    };

    TierAResult {
        n_emp_ge_rmin: summary.n_emp_ge_rmin,
        n_emp_gt_1e6: summary.n_emp_gt_1e6,
        n_certified_witnesses: summary.certified.len(),
        n_evaluated,
        n_unresolved,
        missed_uncovered,
        missed_infeasible,
        missed_suboptimal,
        missed_total,
        missed_upper_bound,
        strict_status,
        relaxed_status,
        misses,
        notes,
    }
}

/// Tier-B: Exact-law deduplication pre-filter (STRICTLY CONVEX ONLY).
///
/// Prohibited on PSD/mpLP problems (`Err` returned immediately). Deduplicates 100%-certified
/// Step-1 & Step-2 `> 1e-6` witnesses via normalized slope+offset separation
/// `||F_a_norm - F_b_norm||_inf + ||g_a_norm - g_b_norm||_inf > 1e-6`.
pub fn compute_tier_b_distinct_laws(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
) -> Result<TierBResult, String> {
    raw.validate_structure()?;
    if sol.status != SolveStatus::Solved {
        return Err(format!(
            "Tier-B requires SolveStatus::Solved (got {:?})",
            sol.status
        ));
    }
    if !is_strictly_convex_raw(raw) {
        return Err(
            "Tier-B exact-law bound is strictly prohibited on non-strictly-convex (PSD / mpLP) problems"
                .to_string(),
        );
    }

    let dom = RawNormDomain::from_raw(raw);
    let summary = certify_large_witnesses(raw, sol);
    let mut reps: Vec<usize> = Vec::new();
    for (idx, w) in summary.certified.iter().enumerate() {
        let mut is_dup = false;
        for &rep_idx in &reps {
            let rw = &summary.certified[rep_idx];
            if normalized_law_diff(&w.f_z, &w.g_z, &rw.f_z, &rw.g_z, &dom, raw.n) <= TIER_B_LAW_SEP
            {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            reps.push(idx);
        }
    }

    Ok(TierBResult {
        is_strictly_convex: true,
        n_emp_ge_rmin: summary.n_emp_ge_rmin,
        n_emp_gt_1e6: summary.n_emp_gt_1e6,
        n_certified_gt_1e6: summary.certified.len(),
        n_distinct_laws_gt_1e6: reps.len(),
        n_uncertified_gt_1e6: summary.n_uncertified_gt_1e6,
        pre_filter_only: true,
    })
}

/// Assemble a per-problem transparent dual-table fair-audit summary row.
pub fn build_fair_audit_row(
    problem_name: impl Into<String>,
    tier_a: &TierAResult,
    tier_b: Option<&TierBResult>,
    n_ext: usize,
    runtime_secs: f64,
) -> FairAuditRow {
    FairAuditRow {
        problem_name: problem_name.into(),
        n_emp_ge_1e7: tier_a.n_emp_ge_rmin,
        n_emp_gt_1e6: tier_a.n_emp_gt_1e6,
        n_laws_gt_1e6: tier_b.map(|b| b.n_distinct_laws_gt_1e6),
        n_ext,
        missed_tier_a_gt_1e6: tier_a.missed_total,
        missed_upper_bound_gt_1e6: tier_a.missed_upper_bound,
        strict_status: tier_a.strict_status,
        relaxed_status: tier_a.relaxed_status,
        runtime_secs,
    }
}

#[cfg(test)]
mod zero_row_and_subnormal_tests {
    use super::*;
    use crate::types::ExternalRegion;

    fn mk_raw_domain(thmin: Vec<f64>, thmax: Vec<f64>) -> RawNormDomain {
        let p = thmin.len();
        let raw = MpqpRaw {
            n: 1,
            m: 1,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0; p],
            a: vec![1.0],
            b: vec![1.0],
            b_th: vec![0.0; p],
            thmin,
            thmax,
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        RawNormDomain::from_raw(&raw)
    }

    #[test]
    fn external_zero_row_uses_scale_invariant_infeasibility_and_rejects_nan() {
        let dom = mk_raw_domain(vec![-1.0], vec![1.0]);
        // Small genuinely infeasible zero row `0 * theta <= -1e-10` must return +Inf (non-containing).
        let ext_infeas = ExternalRegion {
            a_orig: vec![0.0],
            b_orig: vec![-1e-10],
            f_z: vec![0.0],
            g_z: vec![0.0],
        };
        let ner_infeas = NormExternalRegion::from_external(&dom, &ext_infeas, 1);
        assert_eq!(
            ner_infeas.max_norm_slack_violation(&[0.0], 1),
            f64::INFINITY
        );

        // Large-scale numerical zero `1.0 * theta <= 1e10 - 1e-6` on fixed dim `theta == 1e10`
        // (`b_norm = -1e-6`, `orig_scale ~ 2e10`) must be treated as numerical zero (0.0).
        let dom_big = mk_raw_domain(vec![1e10], vec![1e10]);
        let ext_num_zero = ExternalRegion {
            a_orig: vec![1.0],
            b_orig: vec![1e10 - 1e-6],
            f_z: vec![0.0],
            g_z: vec![0.0],
        };
        let ner_num_zero = NormExternalRegion::from_external(&dom_big, &ext_num_zero, 1);
        assert_eq!(ner_num_zero.max_norm_slack_violation(&[0.0], 1), 0.0);

        // Subnormal halfspace `[1e-310, 0.0] * theta <= 0` must evaluate cleanly with zero NaN.
        let dom_2d = mk_raw_domain(vec![-1.0, -1.0], vec![1.0, 1.0]);
        let ext_sub = ExternalRegion {
            a_orig: vec![1e-310, 0.0],
            b_orig: vec![0.0],
            f_z: vec![0.0, 0.0],
            g_z: vec![0.0],
        };
        let ner_sub = NormExternalRegion::from_external(&dom_2d, &ext_sub, 1);
        let viol = ner_sub.max_norm_slack_violation(&[0.5, 0.0], 2);
        assert!(viol.is_finite() && (viol - 0.5).abs() <= 1e-12);
        assert_eq!(
            ner_sub.max_norm_slack_violation(&[f64::NAN, 0.0], 2),
            f64::INFINITY
        );
    }

    #[test]
    fn max_primal_violation_eft_rejects_nonfinite_inputs() {
        let raw = MpqpRaw {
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
            b: vec![1.0],
            b_th: vec![0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        assert_eq!(
            max_primal_violation_eft(&raw, &[f64::NAN], &[0.0]),
            f64::INFINITY
        );
        assert_eq!(
            max_primal_violation_eft(&raw, &[f64::NEG_INFINITY], &[0.0]),
            f64::INFINITY
        );
        let mut raw_inf_rhs = raw;
        raw_inf_rhs.b[0] = f64::INFINITY;
        assert_eq!(
            max_primal_violation_eft(&raw_inf_rhs, &[0.0], &[0.0]),
            f64::INFINITY
        );
    }
}
