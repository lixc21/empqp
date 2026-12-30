//! Configuration, verification report, and cross-solver fair-audit types for `empqp-verify`.
//!
//! # Architectural Boundary
//! Defines all public input configurations, terminal status enums, failure counters, and external
//! solver comparison schemas shared across [`crate::structural`], [`crate::geometry`], [`crate::kkt`],
//! [`crate::bvh_overlap`], [`crate::gap_audit`], and [`crate::fair_audit`].
//!
//! # Key Types
//! - [`VerifyConfig`], [`VerifyStatus`], & [`VerifyReport`]: Independent verification tolerances (`kkt_tol = 1e-9`,
//!   `ball_kkt_tol = 1e-9`), terminal verdict enum, and error-counter report (`VerifyReport::finalize`
//!   enforces `passed == false` whenever any counter, including `unresolved_gaps`, is nonzero).
//! - [`ExternalTable`] & [`ExternalRegion`]: Original-coordinate region and control-law schema for external solvers.
//! - [`CertifiedWitness`], [`WitnessCertificationSummary`], [`AuditStatus`], [`TierAResult`], [`TierBResult`],
//!   [`TierAMiss`], [`TierAMissKind`], & [`FairAuditRow`]: Cross-solver `Tier-A` and `Tier-B` audit structures.

use empqp_core::types::OutputMap;

/// Terminal high-level verdict from `verify_solution`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VerifyStatus {
    Pass,
    StructuralError,
    FailedKkt,
    Overlap,
    UncoveredGap,
    UnresolvedCoverage,
    HrepMismatch,
    InteriorFailure,
}

/// Configuration knobs for `verify_solution_with_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyConfig {
    /// Componentwise scaled original-coordinate KKT residual tolerance (default `1e-9`).
    pub kkt_tol: f64,
    /// Ball-wide affine KKT identity & non-negativity tolerance (default `1e-9`).
    pub ball_kkt_tol: f64,
    /// Maximum affine-law discrepancy permitted on overlapping strict-convex regions (`1e-7`).
    pub overlap_law_tol: f64,
    /// Relative/absolute tolerance comparing reported vs independently computed normalized Chebyshev radius.
    pub hrep_radius_tol: f64,
    /// Enable global uncovered-domain gap audit (`>= min_norm_radius`).
    pub gap_audit_enabled: bool,
    /// Number of deterministic Halton/quasi-random interior domain probes for global gap coverage.
    pub quasi_random_probes: usize,
    /// Verify `ExplicitAuxData` (duals, value function, output map) if present.
    pub check_aux_data: bool,
    /// Maximum number of human-readable failure diagnostics collected in `VerifyReport::fail_reasons`.
    pub max_fail_reasons: usize,
    /// Optional wall-clock time budget in seconds (`None` = unlimited).
    /// Note: exceeding `max_time_secs` marks `unresolved_gaps > 0` (`passed == false`).
    pub max_time_secs: Option<f64>,
    /// Number of worker threads (`1` = sequential default; `0` = auto-detect available parallelism, clamped to `[1, 64]`).
    pub threads: usize,
    /// Optional expected linear output map `y*(theta) = C z*(theta) + d` to check against
    /// `sol.aux` when both are present and `check_aux_data` is enabled.
    pub expected_output_map: Option<OutputMap>,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            kkt_tol: 1e-9,
            ball_kkt_tol: 1e-9,
            overlap_law_tol: 1e-7,
            hrep_radius_tol: 1e-6,
            gap_audit_enabled: true,
            quasi_random_probes: 256,
            check_aux_data: true,
            max_fail_reasons: 64,
            max_time_secs: None,
            threads: 1,
            expected_output_map: None,
        }
    }
}

impl VerifyConfig {
    /// Resolve effective worker thread count (`0` => `available_parallelism`, clamped to `[1, 64]`).
    #[inline]
    pub fn effective_threads(&self) -> usize {
        if self.threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 64)
        } else {
            self.threads.clamp(1, 64)
        }
    }
}

/// Complete independent verification report returned by `verify_solution`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyReport {
    pub passed: bool,
    pub status: VerifyStatus,
    pub structural_errors: usize,
    pub kkt_failures: usize,
    pub interior_failures: usize,
    pub hrep_mismatches: usize,
    pub overlap_errors: usize,
    pub true_gaps: usize,
    pub unresolved_gaps: usize,
    pub max_kkt_err: f64,
    pub elapsed_secs: f64,
    pub fail_reasons: Vec<String>,
}

impl Default for VerifyReport {
    fn default() -> Self {
        Self {
            passed: false,
            status: VerifyStatus::UnresolvedCoverage,
            structural_errors: 0,
            kkt_failures: 0,
            interior_failures: 0,
            hrep_mismatches: 0,
            overlap_errors: 0,
            true_gaps: 0,
            unresolved_gaps: 0,
            max_kkt_err: 0.0,
            elapsed_secs: 0.0,
            fail_reasons: Vec::new(),
        }
    }
}

impl VerifyReport {
    #[inline]
    pub fn push_reason(&mut self, msg: String, cap: usize) {
        if self.fail_reasons.len() < cap {
            self.fail_reasons.push(msg);
        }
    }

    /// Recompute `passed` and `status` deterministically from error counters.
    ///
    /// Hard invariant: `passed` is strictly `false` whenever ANY error counter is non-zero,
    /// including `true_gaps > 0` OR `unresolved_gaps > 0`.
    pub fn finalize(&mut self, elapsed_secs: f64) {
        self.elapsed_secs = elapsed_secs;
        self.passed = self.structural_errors == 0
            && self.kkt_failures == 0
            && self.interior_failures == 0
            && self.hrep_mismatches == 0
            && self.overlap_errors == 0
            && self.true_gaps == 0
            && self.unresolved_gaps == 0;

        self.status = if self.passed {
            VerifyStatus::Pass
        } else if self.structural_errors > 0 {
            VerifyStatus::StructuralError
        } else if self.kkt_failures > 0 {
            VerifyStatus::FailedKkt
        } else if self.overlap_errors > 0 {
            VerifyStatus::Overlap
        } else if self.true_gaps > 0 {
            VerifyStatus::UncoveredGap
        } else if self.unresolved_gaps > 0 {
            VerifyStatus::UnresolvedCoverage
        } else if self.hrep_mismatches > 0 {
            VerifyStatus::HrepMismatch
        } else {
            VerifyStatus::InteriorFailure
        };
    }
}

/// Strictly NaN-propagating maximum for KKT error reduction (associative & commutative across threads).
#[inline]
pub(crate) fn max_kkt_err_nan_safe(cur: f64, cand: f64) -> f64 {
    if cur.is_nan() || cand.is_nan() {
        f64::NAN
    } else if cand > cur {
        cand
    } else {
        cur
    }
}

/// Per-worker deterministic accumulator for parallel verification stages.
#[derive(Clone, Debug, Default)]
pub(crate) struct LocalVerifyAcc {
    pub structural_errors: usize,
    pub kkt_failures: usize,
    pub interior_failures: usize,
    pub hrep_mismatches: usize,
    pub overlap_errors: usize,
    pub true_gaps: usize,
    pub unresolved_gaps: usize,
    pub max_kkt_err: f64,
    pub tagged_reasons: Vec<((usize, usize), String)>,
}

impl LocalVerifyAcc {
    #[inline]
    pub(crate) fn record_kkt_err(&mut self, err: f64) {
        self.max_kkt_err = max_kkt_err_nan_safe(self.max_kkt_err, err);
    }

    /// Record a keyed failure reason, maintaining the globally smallest `cap` entries by `(key, msg)`
    /// even when keys arrive out of order (e.g., Dual-Tree parallel overlap traversal).
    #[inline]
    pub(crate) fn push_tagged_reason(&mut self, key: (usize, usize), msg: String, cap: usize) {
        if cap == 0 {
            return;
        }
        if self.tagged_reasons.len() < cap {
            self.tagged_reasons.push((key, msg));
            return;
        }
        let mut worst_idx = 0usize;
        for i in 1..self.tagged_reasons.len() {
            let (wk, wm) = &self.tagged_reasons[worst_idx];
            let (ik, im) = &self.tagged_reasons[i];
            if (ik, im) > (wk, wm) {
                worst_idx = i;
            }
        }
        let (wk, wm) = &self.tagged_reasons[worst_idx];
        if (&key, &msg) < (wk, wm) {
            self.tagged_reasons[worst_idx] = (key, msg);
        }
    }
}

/// Deterministically merge per-worker accumulators into `report`:
/// exact counter summation, NaN-propagating `max_kkt_err`, and stable key-sorted reason truncation.
pub(crate) fn merge_accs_into_report(
    accs: Vec<LocalVerifyAcc>,
    report: &mut VerifyReport,
    cap: usize,
) {
    let mut all_reasons: Vec<((usize, usize), String)> = Vec::new();
    for acc in accs {
        report.structural_errors += acc.structural_errors;
        report.kkt_failures += acc.kkt_failures;
        report.interior_failures += acc.interior_failures;
        report.hrep_mismatches += acc.hrep_mismatches;
        report.overlap_errors += acc.overlap_errors;
        report.true_gaps += acc.true_gaps;
        report.unresolved_gaps += acc.unresolved_gaps;
        report.max_kkt_err = max_kkt_err_nan_safe(report.max_kkt_err, acc.max_kkt_err);
        all_reasons.extend(acc.tagged_reasons);
    }
    all_reasons.sort_by(|(k1, m1), (k2, m2)| k1.cmp(k2).then_with(|| m1.cmp(m2)));
    for (_, msg) in all_reasons {
        if report.fail_reasons.len() >= cap {
            break;
        }
        report.fail_reasons.push(msg);
    }
}

/// One exported polyhedral region + primal affine law from an external solver
/// in original problem coordinates (`A_orig theta <= b_orig`, `z = F_z theta + g_z`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalRegion {
    /// Row-major `(n_facets, p)` halfspace normals in original parameter coordinates.
    pub a_orig: Vec<f64>,
    /// Length `n_facets` halfspace RHS in original parameter coordinates.
    pub b_orig: Vec<f64>,
    /// Row-major `(n, p)` primal affine law gain `F_z` in original coordinates.
    pub f_z: Vec<f64>,
    /// Length `n` primal affine law offset `g_z` in original coordinates.
    pub g_z: Vec<f64>,
}

/// Exported explicit solution table from an external solver for Tier-A fair auditing.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalTable {
    pub n: usize,
    pub p: usize,
    pub regions: Vec<ExternalRegion>,
    /// Optional metadata for input/domain equivalence verification.
    pub thmin: Option<Vec<f64>>,
    pub thmax: Option<Vec<f64>>,
    pub n_eq: Option<usize>,
}

impl ExternalTable {
    pub fn new(n: usize, p: usize, regions: Vec<ExternalRegion>) -> Self {
        Self {
            n,
            p,
            regions,
            thmin: None,
            thmax: None,
            n_eq: None,
        }
    }
}

/// Step-1 & Step-2 certified large-region witness (`r_norm > 1e-6`, scaled KKT `<= 1e-9`,
/// ball-wide affine KKT certified on `B_2(theta_c_norm, 1e-6)`).
#[derive(Clone, Debug, PartialEq)]
pub struct CertifiedWitness {
    pub region_idx: usize,
    pub theta_c_norm: Vec<f64>,
    pub theta_c_orig: Vec<f64>,
    pub r_norm_exact: f64,
    pub z_star: Vec<f64>,
    pub j_star: f64,
    pub s_p: f64,
    pub s_d: f64,
    pub kkt_err: f64,
    pub f_z: Vec<f64>,
    pub g_z: Vec<f64>,
}

/// Summary of 100% Step-1 & Step-2 certification across an `ExplicitSolution`.
#[derive(Clone, Debug, PartialEq)]
pub struct WitnessCertificationSummary {
    pub certified: Vec<CertifiedWitness>,
    pub n_emp_ge_rmin: usize,
    pub n_emp_gt_1e6: usize,
    pub n_uncertified_gt_1e6: usize,
    pub notes: Vec<String>,
}

/// Category of a certified Tier-A `> 1e-6` external solver failure.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TierAMissKind {
    /// No external region contains `theta_c_norm` within normalized slack `1e-7`.
    UncoveredHole,
    /// Containing external region(s) violate original-coord primal feasibility by `> 1e-6 * s_p`.
    InfeasibleControl,
    /// Best feasible containing external region exceeds optimal objective by `> 1e-6 * max(1, |J*|)`.
    SuboptimalControl,
}

/// Detailed witness record for one Tier-A certified failure.
#[derive(Clone, Debug, PartialEq)]
pub struct TierAMiss {
    pub region_idx: usize,
    pub kind: TierAMissKind,
    pub theta_c_orig: Vec<f64>,
    pub detail: String,
}

/// Three-valued fair-audit verdict (unaudited or unresolved coverage is `Unknown`, NEVER `Pass`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AuditStatus {
    Pass,
    Fail,
    Unknown,
}

/// Result of Tier-A point-level normalized-coordinate external-table verification.
#[derive(Clone, Debug, PartialEq)]
pub struct TierAResult {
    pub n_emp_ge_rmin: usize,
    pub n_emp_gt_1e6: usize,
    pub n_certified_witnesses: usize,
    pub n_evaluated: usize,
    pub n_unresolved: usize,
    pub missed_uncovered: usize,
    pub missed_infeasible: usize,
    pub missed_suboptimal: usize,
    pub missed_total: usize,
    /// Certified upper bound on missed `> 1e-6` regions (`missed_total + n_unresolved`).
    pub missed_upper_bound: usize,
    pub strict_status: AuditStatus,
    pub relaxed_status: AuditStatus,
    pub misses: Vec<TierAMiss>,
    pub notes: Vec<String>,
}

/// Result of Tier-B exact-law deduplication (strictly convex mpQP ONLY, pre-filter only).
#[derive(Clone, Debug, PartialEq)]
pub struct TierBResult {
    pub is_strictly_convex: bool,
    pub n_emp_ge_rmin: usize,
    pub n_emp_gt_1e6: usize,
    pub n_certified_gt_1e6: usize,
    pub n_distinct_laws_gt_1e6: usize,
    pub n_uncertified_gt_1e6: usize,
    /// Always `true`: Tier-B is a fast triage pre-filter only, never a final failure verdict.
    pub pre_filter_only: bool,
}

/// Per-problem dual-table fair-audit summary row.
#[derive(Clone, Debug, PartialEq)]
pub struct FairAuditRow {
    pub problem_name: String,
    pub n_emp_ge_1e7: usize,
    pub n_emp_gt_1e6: usize,
    pub n_laws_gt_1e6: Option<usize>,
    pub n_ext: usize,
    pub missed_tier_a_gt_1e6: usize,
    pub missed_upper_bound_gt_1e6: usize,
    pub strict_status: AuditStatus,
    pub relaxed_status: AuditStatus,
    pub runtime_secs: f64,
}
