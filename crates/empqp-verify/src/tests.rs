//! Positive, adversarial mutation, degenerate-geometry, and fair-audit test suite for `empqp-verify`.
//!
//! # Architectural Role
//! Verifies that `empqp-verify` accepts valid partitions (including legal `< R_MIN` sliver omissions,
//! dual degeneracy, and fixed-parameter point/line domains) while deterministically catching every
//! category of corrupted solution without false positives or false negatives.
//!
//! # Core Test Suites
//! - Adversarial Mutation Suites: Deleted `>= R_MIN` regions (`UncoveredGap`), overlapping strict-convex
//!   laws (`Overlap`), `5e-9` center/ball-boundary KKT corruptions (`FailedKkt`), corrupted radii (`HrepMismatch`),
//!   out-of-bounds centers (`InteriorFailure`), and structural/diagnostic violations (`StructuralError`).
//! - Thin-Seam & Fair-Audit Suites: Adjacent `< R_MIN` slivers whose union exceeds `R_MIN`, missing large
//!   regions behind thin seams, extreme-scaled PSD `Tier-A` 5-case audits, and `Tier-B` split-region law merging.

use empqp_core::types::{
    ExplicitAuxData, ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags, SolveDiagnostics,
    SolveStatus, R_MIN,
};

use crate::{
    audit_external_tier_a, build_fair_audit_row, compute_tier_b_distinct_laws, verify_solution,
    AuditStatus, ExternalRegion, ExternalTable, TierAMissKind, VerifyStatus,
};

/// Helper: build 1D strict-convex mpQP `min 0.5 z^2 - theta * z  s.t.  z <= cap, -z <= cap`
/// on `theta in [-1, 1]`. Exact partition: `[-1, -cap]`, `[-cap, cap]`, `[cap, 1]`.
fn make_1d_box_qp(cap: f64) -> (MpqpRaw, ExplicitSolution) {
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![cap, cap],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 3,
        region_halfspace_offsets: vec![0, 2, 4, 6],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        b_reg: vec![1.0, -cap, cap, cap, -cap, 1.0],
        cheb_centers: vec![-0.5 * (1.0 + cap), 0.0, 0.5 * (1.0 + cap)],
        cheb_radii_norm: vec![0.5 * (1.0 - cap), cap, 0.5 * (1.0 - cap)],
        region_flags: vec![0, 0, 0],
        active_offsets: vec![0, 1, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 1.0, 0.0],
        g_z: vec![-cap, 0.0, cap],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (raw, sol)
}

/// Helper: build 2D strict-convex mpQP `min 0.5(z1^2 + z2^2) - th1*z1 - th2*z2`
/// s.t. `z1 <= 0.4, z2 <= 0.4` on `theta in [-1, 1]^2` (4 exact quadrant regions).
fn make_2d_quadrant_qp() -> (MpqpRaw, ExplicitSolution) {
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![0.4, 0.4],
        b_th: vec![0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };

    let specs: [([f64; 2], [f64; 2], Vec<u32>, [f64; 4], [f64; 2]); 4] = [
        (
            [-1.0, -1.0],
            [0.4, 0.4],
            vec![],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0],
        ),
        (
            [0.4, -1.0],
            [1.0, 0.4],
            vec![0],
            [0.0, 0.0, 0.0, 1.0],
            [0.4, 0.0],
        ),
        (
            [-1.0, 0.4],
            [0.4, 1.0],
            vec![1],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.4],
        ),
        (
            [0.4, 0.4],
            [1.0, 1.0],
            vec![0, 1],
            [0.0, 0.0, 0.0, 0.0],
            [0.4, 0.4],
        ),
    ];

    let mut hs_off = vec![0u64];
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::new();
    let mut cheb_radii_norm = Vec::new();
    let mut act_off = vec![0u64];
    let mut act_idx = Vec::new();
    let mut f_z = Vec::new();
    let mut g_z = Vec::new();

    for (lo, hi, act, f, g) in specs {
        a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
        b_reg.extend_from_slice(&[-lo[0], hi[0], -lo[1], hi[1]]);
        hs_off.push(b_reg.len() as u64);
        cheb_centers.push(0.5 * (lo[0] + hi[0]));
        cheb_centers.push(0.5 * (lo[1] + hi[1]));
        let rad = (0.5 * (hi[0] - lo[0])).min(0.5 * (hi[1] - lo[1]));
        cheb_radii_norm.push(rad);
        act_idx.extend_from_slice(&act);
        act_off.push(act_idx.len() as u64);
        f_z.extend_from_slice(&f);
        g_z.extend_from_slice(&g);
    }

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 4,
        region_halfspace_offsets: hs_off,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0; 4],
        active_offsets: act_off,
        active_indices: act_idx,
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (raw, sol)
}

#[test]
fn valid_1d_and_2d_exact_partitions_pass() {
    let (raw1, mut sol1) = make_1d_box_qp(0.5);
    sol1.aux = Some(ExplicitAuxData {
        has_duals: true,
        dual_offsets: vec![0, 1, 1, 2],
        dual_indices: vec![1, 0],
        dual_f: vec![-1.0, 1.0],
        dual_g: vec![-0.5, -0.5],
        has_value_fn: true,
        val_q: vec![0.0, -1.0, 0.0],
        val_c: vec![0.5, 0.0, -0.5],
        val_d: vec![0.125, 0.0, 0.125],
        has_output_map: true,
        ny: 1,
        out_f: vec![0.0, 2.0, 0.0],
        out_g: vec![-1.0, 0.0, 1.0],
    });
    let rep1 = verify_solution(&raw1, &sol1);
    assert!(rep1.passed, "1D valid failed: {:?}", rep1.fail_reasons);
    assert_eq!(rep1.status, VerifyStatus::Pass);
    assert_eq!(rep1.true_gaps, 0);
    assert_eq!(rep1.unresolved_gaps, 0);
    assert_eq!(rep1.overlap_errors, 0);
    assert_eq!(rep1.kkt_failures, 0);
    assert!(rep1.max_kkt_err <= 1e-12);

    let (raw2, sol2) = make_2d_quadrant_qp();
    let rep2 = verify_solution(&raw2, &sol2);
    assert!(rep2.passed, "2D valid failed: {:?}", rep2.fail_reasons);
    assert_eq!(rep2.status, VerifyStatus::Pass);
    assert_eq!(rep2.true_gaps, 0);
    assert_eq!(rep2.unresolved_gaps, 0);
    assert_eq!(rep2.overlap_errors, 0);
    assert_eq!(rep2.kkt_failures, 0);
}

#[test]
fn valid_permitted_thin_sliver_and_dual_degeneracy_pass() {
    let cap = 4e-8;
    let (raw_thin, _) = make_1d_box_qp(cap);
    let sol_thin = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 2, 4],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0],
        b_reg: vec![1.0, -cap, -cap, 1.0],
        cheb_centers: vec![-0.5 * (1.0 + cap), 0.5 * (1.0 + cap)],
        cheb_radii_norm: vec![0.5 * (1.0 - cap), 0.5 * (1.0 - cap)],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 0.0],
        g_z: vec![-cap, cap],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_thin = verify_solution(&raw_thin, &sol_thin);
    assert!(
        rep_thin.passed,
        "permitted <1e-7 thin sliver should pass: {:?}",
        rep_thin.fail_reasons
    );

    let raw_deg = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, 1.0],
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_deg = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.5],
        theta_scale: vec![0.5],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![-1.0, 1.0],
        b_reg: vec![0.0, 1.0],
        cheb_centers: vec![0.5],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![RegionFlags::IS_DEGENERATE_PRIMAL | RegionFlags::IS_DEGENERATE_DUAL],
        active_offsets: vec![0, 2],
        active_indices: vec![0, 1],
        f_z: vec![0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_deg = verify_solution(&raw_deg, &sol_deg);
    assert!(
        rep_deg.passed,
        "dual-degenerate region should pass: {:?}",
        rep_deg.fail_reasons
    );
}

#[test]
fn mutation_1_deleted_2e7_region_is_caught() {
    let cap = 2e-7;
    let (raw, full_sol) = make_1d_box_qp(cap);
    let rep_full = verify_solution(&raw, &full_sol);
    assert!(
        rep_full.passed,
        "complete 2e-7 partition must pass: {:?}",
        rep_full.fail_reasons
    );

    let mutated = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 2, 4],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0],
        b_reg: vec![1.0, -cap, -cap, 1.0],
        cheb_centers: vec![-0.5 * (1.0 + cap), 0.5 * (1.0 + cap)],
        cheb_radii_norm: vec![0.5 * (1.0 - cap), 0.5 * (1.0 - cap)],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 0.0],
        g_z: vec![-cap, cap],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep = verify_solution(&raw, &mutated);
    assert!(!rep.passed, "deleting a 2e-7 region MUST fail");
    assert!(rep.true_gaps >= 1, "expected true_gaps >= 1, got {rep:?}");
    assert_eq!(rep.status, VerifyStatus::UncoveredGap);
}

#[test]
fn mutation_2_overlapping_strict_convex_regions_caught() {
    let (mut raw, mut sol) = make_2d_quadrant_qp();
    raw.b[1] = -0.2;
    sol.b_reg[3] = -0.2;
    sol.b_reg[7] = -0.2;
    sol.b_reg[10] = 0.2;
    sol.b_reg[14] = 0.2;
    sol.cheb_centers = vec![-0.3, -0.6, 0.7, -0.6, -0.3, 0.4, 0.7, 0.4];
    sol.cheb_radii_norm = vec![0.4, 0.3, 0.6, 0.3];
    sol.g_z = vec![0.0, 0.0, 0.4, 0.0, 0.0, -0.2, 0.4, -0.2];
    let rep_clean = verify_solution(&raw, &sol);
    assert!(
        rep_clean.passed,
        "clean shifted 2D partition must pass: {:?}",
        rep_clean.fail_reasons
    );

    sol.b_reg[1] = 0.5;
    sol.cheb_centers[0] = -0.25;
    let rep = verify_solution(&raw, &sol);
    assert!(!rep.passed, "strict-convex overlap MUST fail");
    assert_eq!(rep.kkt_failures, 0, "ball KKT stays valid in interior");
    assert!(
        rep.overlap_errors >= 1,
        "expected overlap_errors >= 1, got {rep:?}"
    );
    assert_eq!(rep.status, VerifyStatus::Overlap);
}

#[test]
fn mutation_3_corrupted_kkt_5e9_is_caught() {
    let (raw, mut sol) = make_1d_box_qp(0.5);
    sol.g_z[1] += 1.0e-8;
    let rep = verify_solution(&raw, &sol);
    assert!(!rep.passed, "5e-9 KKT violation MUST fail");
    assert!(
        rep.kkt_failures >= 1,
        "expected kkt_failures >= 1, got {rep:?}"
    );
    assert_eq!(rep.status, VerifyStatus::FailedKkt);
    assert!(
        rep.max_kkt_err >= 5.0e-9 && rep.max_kkt_err <= 7.0e-9,
        "expected max_kkt_err in [5e-9, 7e-9], got {:.3e}",
        rep.max_kkt_err
    );
}

#[test]
fn mutation_4_missing_permuted_facet_and_oob_center_caught() {
    let (raw, sol) = make_1d_box_qp(0.5);
    let mut sol_missing = sol.clone();
    sol_missing.a_reg.remove(3);
    sol_missing.b_reg.remove(3);
    sol_missing.region_halfspace_offsets = vec![0, 2, 3, 5];
    let rep_missing = verify_solution(&raw, &sol_missing);
    assert!(!rep_missing.passed, "missing H-rep facet MUST fail");
    assert!(
        rep_missing.hrep_mismatches >= 1 || rep_missing.overlap_errors >= 1,
        "expected H-rep mismatch or overlap, got {rep_missing:?}"
    );

    let (raw2, mut sol_perm) = make_2d_quadrant_qp();
    sol_perm.a_reg[2] = 0.0;
    sol_perm.a_reg[3] = 1.0;
    let rep_perm = verify_solution(&raw2, &sol_perm);
    assert!(!rep_perm.passed, "permuted H-rep facet MUST fail");
    assert!(
        rep_perm.hrep_mismatches >= 1 || rep_perm.overlap_errors >= 1,
        "expected H-rep mismatch or overlap on permuted facet, got {rep_perm:?}"
    );

    let mut sol_oob = sol.clone();
    sol_oob.cheb_centers[2] = 1.5;
    let rep_oob = verify_solution(&raw, &sol_oob);
    assert!(!rep_oob.passed, "out-of-domain center MUST fail");
    assert!(
        rep_oob.interior_failures >= 1,
        "expected interior_failures >= 1, got {rep_oob:?}"
    );
}

#[test]
fn structural_and_diagnostic_invariants_caught() {
    let (raw, mut sol) = make_1d_box_qp(0.5);
    sol.min_norm_radius = 1e-11;
    sol.diagnostics.inward_probes = 1;
    let rep = verify_solution(&raw, &sol);
    assert!(!rep.passed);
    assert_eq!(rep.status, VerifyStatus::StructuralError);
    assert!(rep.structural_errors >= 2);
}

fn make_extreme_scaled_psd_problem() -> (MpqpRaw, ExplicitSolution, Vec<ExternalRegion>) {
    let raw = MpqpRaw {
        n: 3,
        m: 6,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![-1e-4, 0.0, 0.0, -1e4, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, -1.0, 0.0, //
            0.0, 0.0, 1.0, //
            0.0, 0.0, -1.0, //
        ],
        b: vec![0.2, 0.2, 0.2, 0.2, 1.0, 1.0],
        b_th: vec![0.0; 12],
        thmin: vec![-1e4, -1e-4],
        thmax: vec![1e4, 1e-4],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };

    let x_intervals: [(f64, f64, i32); 4] = [
        (-1e4, -4e3, -1),
        (-4e3, 0.0, 0),
        (0.0, 4e3, 0),
        (4e3, 1e4, 1),
    ];
    let y_intervals: [(f64, f64, i32); 3] = [(-1e-4, -4e-5, -1), (-4e-5, 4e-5, 0), (4e-5, 1e-4, 1)];

    let mut hs_off = vec![0u64];
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::new();
    let mut cheb_radii_norm = Vec::new();
    let mut act_off = vec![0u64];
    let mut act_idx = Vec::new();
    let mut f_z = Vec::new();
    let mut g_z = Vec::new();

    for &(xlo, xhi, xmode) in &x_intervals {
        for &(ylo, yhi, ymode) in &y_intervals {
            a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
            b_reg.extend_from_slice(&[-xlo, xhi, -ylo, yhi]);
            hs_off.push(b_reg.len() as u64);

            cheb_centers.push(0.5 * (xlo + xhi));
            cheb_centers.push(0.5 * (ylo + yhi));
            let rx = 0.5 * (xhi - xlo) / 1e4;
            let ry = 0.5 * (yhi - ylo) / 1e-4;
            cheb_radii_norm.push(rx.min(ry));

            if xmode == 1 {
                act_idx.push(0);
            } else if xmode == -1 {
                act_idx.push(1);
            }
            if ymode == 1 {
                act_idx.push(2);
            } else if ymode == -1 {
                act_idx.push(3);
            }
            act_off.push(act_idx.len() as u64);

            let (f11, g1) = match xmode {
                -1 => (0.0, -0.2),
                1 => (0.0, 0.2),
                _ => (0.5e-4, 0.0),
            };
            let (f22, g2) = match ymode {
                -1 => (0.0, -0.2),
                1 => (0.0, 0.2),
                _ => (0.5e4, 0.0),
            };
            f_z.extend_from_slice(&[f11, 0.0, 0.0, f22, 0.0, 0.0]);
            g_z.extend_from_slice(&[g1, g2, 0.0]);
        }
    }

    let n_regions = cheb_radii_norm.len();
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::PositiveSemidefiniteQp,
        n: 3,
        m: 6,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1e4, 1e-4],
        n_regions,
        region_halfspace_offsets: hs_off,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0; n_regions],
        active_offsets: act_off,
        active_indices: act_idx,
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let ext_x: [(f64, f64, i32); 3] = [(-1e4, -4e3, -1), (-4e3, 4e3, 0), (4e3, 1e4, 1)];
    let mut ext_regions = Vec::new();
    for &(xlo, xhi, xmode) in &ext_x {
        for &(ylo, yhi, ymode) in &y_intervals {
            let (f11, g1) = match xmode {
                -1 => (0.0, -0.2),
                1 => (0.0, 0.2),
                _ => (0.5e-4, 0.0),
            };
            let (f22, g2) = match ymode {
                -1 => (0.0, -0.2),
                1 => (0.0, 0.2),
                _ => (0.5e4, 0.0),
            };
            ext_regions.push(ExternalRegion {
                a_orig: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
                b_orig: vec![-xlo, xhi, -ylo, yhi, 0.0],
                f_z: vec![f11, 0.0, 0.0, f22, 0.0, 0.0],
                g_z: vec![g1, g2, 0.0],
            });
        }
    }

    (raw, sol, ext_regions)
}

#[test]
fn tier_a_five_case_extreme_scaling_and_tier_b_audit() {
    let (raw, sol, base_ext) = make_extreme_scaled_psd_problem();

    let vrep = verify_solution(&raw, &sol);
    assert!(
        vrep.passed,
        "extreme-scaled PSD reference solution failed verify: {:?}",
        vrep.fail_reasons
    );

    assert!(
        compute_tier_b_distinct_laws(&raw, &sol).is_err(),
        "Tier-B must be prohibited on PSD problems"
    );

    let mut table_a = ExternalTable::new(3, 2, base_ext.clone());
    table_a.thmin = Some(raw.thmin.clone());
    table_a.thmax = Some(raw.thmax.clone());
    table_a.n_eq = Some(0);
    let res_a = audit_external_tier_a(&raw, &sol, &table_a);
    assert_eq!(res_a.n_certified_witnesses, 12);
    assert_eq!(
        res_a.missed_total, 0,
        "Case A merged should have 0 misses: {:?}",
        res_a.misses
    );
    assert_eq!(res_a.strict_status, AuditStatus::Pass);
    assert_eq!(res_a.relaxed_status, AuditStatus::Pass);

    let mut regs_b = base_ext.clone();
    for er in &mut regs_b {
        er.g_z[2] = 0.75;
    }
    regs_b.push(ExternalRegion {
        a_orig: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        b_orig: vec![1e4, 1e4, 1e-4, 1e-4],
        f_z: vec![0.0; 6],
        g_z: vec![0.0, 0.0, 0.0],
    });
    let table_b = ExternalTable::new(3, 2, regs_b);
    let res_b = audit_external_tier_a(&raw, &sol, &table_b);
    assert_eq!(
        res_b.missed_total, 0,
        "Case B PSD alt opt should pass: {:?}",
        res_b.misses
    );
    assert_eq!(res_b.strict_status, AuditStatus::Pass);

    let mut regs_c = base_ext.clone();
    regs_c.pop();
    let table_c = ExternalTable::new(3, 2, regs_c);
    let res_c = audit_external_tier_a(&raw, &sol, &table_c);
    assert_eq!(res_c.missed_uncovered, 1);
    assert_eq!(res_c.missed_total, 1);
    assert_eq!(res_c.misses[0].kind, TierAMissKind::UncoveredHole);
    assert_eq!(res_c.strict_status, AuditStatus::Fail);
    assert_eq!(res_c.relaxed_status, AuditStatus::Fail);

    let mut regs_d = base_ext.clone();
    regs_d.last_mut().unwrap().g_z[0] = 0.2 + 1e-4;
    let table_d = ExternalTable::new(3, 2, regs_d);
    let res_d = audit_external_tier_a(&raw, &sol, &table_d);
    assert_eq!(res_d.missed_infeasible, 1);
    assert_eq!(res_d.missed_total, 1);
    assert_eq!(res_d.misses[0].kind, TierAMissKind::InfeasibleControl);
    assert_eq!(res_d.strict_status, AuditStatus::Fail);

    let mut regs_e = base_ext.clone();
    regs_e.last_mut().unwrap().g_z[0] = 0.0;
    let table_e = ExternalTable::new(3, 2, regs_e);
    let res_e = audit_external_tier_a(&raw, &sol, &table_e);
    assert_eq!(res_e.missed_suboptimal, 1);
    assert_eq!(res_e.missed_total, 1);
    assert_eq!(res_e.misses[0].kind, TierAMissKind::SuboptimalControl);
    assert_eq!(res_e.strict_status, AuditStatus::Fail);

    let mut table_bad_meta = ExternalTable::new(3, 2, base_ext.clone());
    table_bad_meta.thmax = Some(vec![2e4, 1e-4]);
    let res_meta = audit_external_tier_a(&raw, &sol, &table_bad_meta);
    assert_eq!(res_meta.strict_status, AuditStatus::Unknown);
    assert_eq!(res_meta.relaxed_status, AuditStatus::Unknown);
    assert!(res_meta.n_unresolved >= 1);
    assert_eq!(res_meta.missed_upper_bound, res_meta.n_unresolved);

    let mut sol_unsolved = sol.clone();
    sol_unsolved.status = SolveStatus::TimeLimitReached;
    let res_unsolved = audit_external_tier_a(&raw, &sol_unsolved, &table_a);
    assert_eq!(res_unsolved.strict_status, AuditStatus::Unknown);
    assert_eq!(res_unsolved.relaxed_status, AuditStatus::Unknown);
    assert!(res_unsolved.n_unresolved >= 1);

    let mut raw_invalid = raw.clone();
    raw_invalid.h.pop();
    let res_invalid = audit_external_tier_a(&raw_invalid, &sol, &table_a);
    assert_eq!(res_invalid.strict_status, AuditStatus::Unknown);
    assert_eq!(res_invalid.relaxed_status, AuditStatus::Unknown);
    assert!(res_invalid.n_unresolved >= 1);

    let (raw_sc, sol_sc) = make_2d_quadrant_qp();
    let tb =
        compute_tier_b_distinct_laws(&raw_sc, &sol_sc).expect("Tier-B should succeed on SC QP");
    assert!(tb.is_strictly_convex);
    assert!(tb.pre_filter_only);
    assert_eq!(tb.n_certified_gt_1e6, 4);
    assert_eq!(tb.n_distinct_laws_gt_1e6, 4);

    let row = build_fair_audit_row(
        "extreme_psd_case_a",
        &res_a,
        None,
        table_a.regions.len(),
        0.01,
    );
    assert_eq!(row.n_emp_gt_1e6, 12);
    assert_eq!(row.n_ext, 9);
    assert_eq!(row.missed_tier_a_gt_1e6, 0);
    assert_eq!(row.strict_status, AuditStatus::Pass);
}

#[test]
fn test_fixed_param_verifier_point_and_line() {
    let raw_pt = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0, 0.0],
        a: vec![1.0, -1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![0.5, -0.25],
        thmax: vec![0.5, -0.25],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_pt = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        n_regions: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.5, -0.25],
        theta_scale: vec![0.0, 0.0],
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.5, -0.25],
        cheb_radii_norm: vec![0.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0, 0.0],
        g_z: vec![0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_pt = verify_solution(&raw_pt, &sol_pt);
    assert_eq!(
        rep_pt.status,
        VerifyStatus::Pass,
        "0D point failed: {:?}",
        rep_pt.fail_reasons
    );

    let raw_line = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0, -1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0; 4],
        thmin: vec![0.3, -1.0],
        thmax: vec![0.3, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_line = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        n_regions: 3,
        min_norm_radius: R_MIN,
        theta_center: vec![0.3, 0.0],
        theta_scale: vec![0.0, 1.0],
        region_halfspace_offsets: vec![0, 2, 4, 6],
        a_reg: vec![
            0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0,
        ],
        b_reg: vec![1.0, -0.5, 0.5, 0.5, -0.5, 1.0],
        cheb_centers: vec![0.3, -0.75, 0.3, 0.0, 0.3, 0.75],
        cheb_radii_norm: vec![0.25, 0.5, 0.25],
        region_flags: vec![0, 0, 0],
        active_offsets: vec![0, 1, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        g_z: vec![-0.5, 0.0, 0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_line = verify_solution(&raw_line, &sol_line);
    assert_eq!(
        rep_line.status,
        VerifyStatus::Pass,
        "1D line failed: {:?}",
        rep_line.fail_reasons
    );
}

#[test]
fn test_fixed_param_oob_center_tight_ath_and_overlaps() {
    // Base 1D line in 2D (`th0 == 0.3` fixed, `th1 in [-1, 1]` free)
    let mut raw_line = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0, -1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0; 4],
        thmin: vec![0.3, -1.0],
        thmax: vec![0.3, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_line = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        n_regions: 3,
        min_norm_radius: R_MIN,
        theta_center: vec![0.3, 0.0],
        theta_scale: vec![0.0, 1.0],
        region_halfspace_offsets: vec![0, 2, 4, 6],
        a_reg: vec![
            0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0,
        ],
        b_reg: vec![1.0, -0.5, 0.5, 0.5, -0.5, 1.0],
        cheb_centers: vec![0.3, -0.75, 0.3, 0.0, 0.3, 0.75],
        cheb_radii_norm: vec![0.25, 0.5, 0.25],
        region_flags: vec![0, 0, 0],
        active_offsets: vec![0, 1, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        g_z: vec![-0.5, 0.0, 0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // 1) Out-of-bounds center on fixed parameter dim `j = 0` (`0.35 != 0.3`) MUST fail with InteriorFailure!
    let mut sol_bad_fix = sol_line.clone();
    sol_bad_fix.cheb_centers[0] = 0.35; // f_z[:, 0] == 0 so KKT stays 0, isolating InteriorFailure!
    let rep_bad_fix = verify_solution(&raw_line, &sol_bad_fix);
    assert!(!rep_bad_fix.passed);
    assert_eq!(rep_bad_fix.interior_failures, 1);
    assert_eq!(rep_bad_fix.status, VerifyStatus::InteriorFailure);

    // 2) Tight constant rows in `Ath` on fixed dim (`+th0 <= 0.3` and `-th0 <= -0.3`) MUST NOT trigger AmbiguousConstantRow!
    raw_line.k_th = 2;
    raw_line.ath = vec![
        1.0, -1.0, // row 0 (dim 0): +1, -1
        0.0, 0.0, // row 1 (dim 1): 0, 0
    ];
    raw_line.bth = vec![0.3, -0.3];
    let rep_tight_ath = verify_solution(&raw_line, &sol_line);
    assert!(
        rep_tight_ath.passed,
        "tight fixed-dim Ath row falsely failed: {:?}",
        rep_tight_ath.fail_reasons
    );

    // 3) Overlapping regions on `free_dims` when a fixed dim (`lo == hi == 0`) is present MUST be caught!
    let mut sol_ov_fix = sol_line.clone();
    sol_ov_fix.b_reg[1] = -0.3; // expand R0 [-1, -0.5] -> [-1, -0.3] into R1 [-0.5, 0.5], keeping ball inside [-1, -0.5]
    sol_ov_fix.cheb_centers[1] = -0.75; // keep R0 reported center at -0.75, adjust radius flag to LB so H-rep passes
    sol_ov_fix.region_flags[0] = RegionFlags::IS_RADIUS_LOWER_BOUND;
    let rep_ov_fix = verify_solution(&raw_line, &sol_ov_fix);
    assert!(!rep_ov_fix.passed);
    assert!(rep_ov_fix.overlap_errors >= 1 || rep_ov_fix.hrep_mismatches >= 1);

    // 4) Duplicate feasible regions covering a 0D fixed-parameter point MUST report VerifyStatus::Overlap!
    let raw_0d = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![1.0, -1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.25],
        thmax: vec![0.25],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_0d_dup = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        n_regions: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.25],
        theta_scale: vec![0.0],
        region_halfspace_offsets: vec![0, 1, 2],
        a_reg: vec![1.0, 1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.25, 0.25],
        cheb_radii_norm: vec![0.0, 0.0],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![0.0, 0.0],
        g_z: vec![0.25, 0.25],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_0d_dup = verify_solution(&raw_0d, &sol_0d_dup);
    assert!(!rep_0d_dup.passed);
    assert_eq!(rep_0d_dup.overlap_errors, 1);
    assert_eq!(rep_0d_dup.status, VerifyStatus::Overlap);
}

#[test]
fn test_independent_interior_failure_and_hrep_mismatch_terminal_statuses() {
    // 1) Isolated `VerifyStatus::InteriorFailure`:
    // Unconstrained on [-1, 1] (`cap = 2.0`), split into R0 = [-1, 0] and R1 = [0, 1], both with optimal `z = theta`.
    // Shift R1's reported center to `-0.4` (inside [-1, 1] so KKT at `-0.4` is 0, no overlap, no gap, exact radius 0.5,
    // ONLY violates R1's own H-rep `theta >= 0`!).
    let (raw_uncon, _) = make_1d_box_qp(2.0);
    let sol_inter = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 2, 4],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0],
        b_reg: vec![1.0, 0.0, 0.0, 1.0],
        cheb_centers: vec![-0.5, -0.4], // R1 center `-0.4` violates R1 `theta >= 0`!
        cheb_radii_norm: vec![0.5, 0.5],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 1.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_inter = verify_solution(&raw_uncon, &sol_inter);
    assert!(!rep_inter.passed);
    assert_eq!(rep_inter.structural_errors, 0);
    assert_eq!(rep_inter.kkt_failures, 0);
    assert_eq!(rep_inter.overlap_errors, 0);
    assert_eq!(rep_inter.true_gaps, 0);
    assert_eq!(rep_inter.unresolved_gaps, 0);
    assert_eq!(rep_inter.hrep_mismatches, 0);
    assert_eq!(rep_inter.interior_failures, 1);
    assert_eq!(rep_inter.status, VerifyStatus::InteriorFailure);

    // 2) Isolated `VerifyStatus::HrepMismatch`:
    // Valid 3-region partition on `cap = 0.5`, corrupt ONLY `cheb_radii_norm[1]` from `0.5` to `0.2` (without LB flag).
    let (raw_box, mut sol_hrep) = make_1d_box_qp(0.5);
    sol_hrep.cheb_radii_norm[1] = 0.2;
    let rep_hrep = verify_solution(&raw_box, &sol_hrep);
    assert!(!rep_hrep.passed);
    assert_eq!(rep_hrep.structural_errors, 0);
    assert_eq!(rep_hrep.kkt_failures, 0);
    assert_eq!(rep_hrep.overlap_errors, 0);
    assert_eq!(rep_hrep.true_gaps, 0);
    assert_eq!(rep_hrep.unresolved_gaps, 0);
    assert_eq!(rep_hrep.interior_failures, 0);
    assert_eq!(rep_hrep.hrep_mismatches, 1);
    assert_eq!(rep_hrep.status, VerifyStatus::HrepMismatch);
}

#[test]
fn test_tier_b_merges_duplicate_control_laws_on_split_region() {
    // Split middle unconstrained region [-0.5, 0.5] into [-0.5, 0.0] and [0.0, 0.5] sharing identical law `z = theta`.
    let (raw, _) = make_1d_box_qp(0.5);
    let sol_split = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 4,
        region_halfspace_offsets: vec![0, 2, 4, 6, 8],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        b_reg: vec![1.0, -0.5, 0.5, 0.0, 0.0, 0.5, -0.5, 1.0],
        cheb_centers: vec![-0.75, -0.25, 0.25, 0.75],
        cheb_radii_norm: vec![0.25, 0.25, 0.25, 0.25],
        region_flags: vec![0; 4],
        active_offsets: vec![0, 1, 1, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 1.0, 1.0, 0.0],
        g_z: vec![-0.5, 0.0, 0.0, 0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep = verify_solution(&raw, &sol_split);
    assert!(
        rep.passed,
        "split 4-region solution must pass verify: {:?}",
        rep.fail_reasons
    );

    let tb = compute_tier_b_distinct_laws(&raw, &sol_split).unwrap();
    assert!(tb.is_strictly_convex);
    assert_eq!(tb.n_emp_gt_1e6, 4);
    assert_eq!(tb.n_certified_gt_1e6, 4);
    assert_eq!(
        tb.n_distinct_laws_gt_1e6, 3,
        "Tier-B must merge the two split regions sharing law z = theta into 1 distinct law"
    );
}

/// Helper building a 2D strictly-convex mpQP (`n=2, m=4, p=2`) on `[-1, 1]^2` (`r_cut = 1e-7`)
/// with two adjacent true `< r_cut` critical regions `T_1 = [0, 1.4e-7] x [-1, 1]` (`r = 7e-8`) and
/// `T_2 = [1.4e-7, 2.8e-7] x [-1, 1]` (`r = 7e-8`) whose union has radius `1.4e-7 > r_cut`!
fn make_two_adjacent_thin_slivers_2d() -> (MpqpRaw, ExplicitSolution) {
    let d1 = 1.4e-7_f64;
    let d2 = 2.8e-7_f64;
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, -1.0, 0.0],
        a: vec![
            -1.0, 0.0, // z1 >= 0
            1.0, 0.0, // z1 <= d1
            0.0, -1.0, // z2 >= d1
            0.0, 1.0, // z2 <= d2
        ],
        b: vec![0.0, d1, -d1, d2],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };

    // Emit ONLY R_left = [-1, 0] x [-1, 1] (active {0, 2}) and R_right = [d2, 1] x [-1, 1] (active {1, 3});
    // T_1 and T_2 each have exact Chebyshev radius 7e-8 < R_MIN = 1e-7 so omitting both is 100% legal!
    let r_right_rad = 0.5 * (1.0 - d2);
    let r_right_c = 0.5 * (1.0 + d2);
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R_left: [-1, 0] x [-1, 1]
            -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R_right: [d2, 1] x [-1, 1]
        ],
        b_reg: vec![1.0, 0.0, 1.0, 1.0, -d2, 1.0, 1.0, 1.0],
        cheb_centers: vec![-0.5, 0.0, r_right_c, 0.0],
        cheb_radii_norm: vec![0.5, r_right_rad],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 2, 4],
        active_indices: vec![0, 2, 1, 3],
        f_z: vec![
            0.0, 0.0, 0.0, 0.0, // R_left: z = [0, d1]
            0.0, 0.0, 0.0, 0.0, // R_right: z = [d1, d2]
        ],
        g_z: vec![0.0, d1, d1, d2],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (raw, sol)
}

#[test]
fn test_adjacent_thin_regions_union_gt_rcut_no_false_gap() {
    let (raw, sol) = make_two_adjacent_thin_slivers_2d();
    let rep = verify_solution(&raw, &sol);
    assert!(
        rep.passed,
        "adjacent < r_cut true thin CRs (union width 2.8e-7 > r_cut) falsely flagged as gap: {:?}",
        rep.fail_reasons
    );
    assert_eq!(rep.true_gaps, 0);
    assert_eq!(rep.unresolved_gaps, 0);
    assert_eq!(rep.status, VerifyStatus::Pass);
}

#[test]
fn test_thin_seam_adjacent_to_missing_big_region_caught() {
    use crate::{verify_solution_with_config, VerifyConfig};

    let (raw, mut sol) = make_two_adjacent_thin_slivers_2d();
    // Drop R_right = [2.8e-7, 1] x [-1, 1] (`r = 0.5 > r_cut`), leaving ONLY R_left followed by
    // T_1 (`r=7e-8`) + T_2 (`r=7e-8`) + missing R_right! Even with `quasi_random_probes = 0`,
    // Source 1 outward facet ray MUST step across T_1 and T_2 via `ray_exit_step_free` and catch R_right!
    sol.n_regions = 1;
    sol.region_halfspace_offsets.truncate(2);
    sol.a_reg.truncate(8);
    sol.b_reg.truncate(4);
    sol.cheb_centers.truncate(2);
    sol.cheb_radii_norm.truncate(1);
    sol.region_flags.truncate(1);
    sol.active_offsets.truncate(2);
    sol.active_indices.truncate(2);
    sol.f_z.truncate(4);
    sol.g_z.truncate(2);

    let cfg_ray_only = VerifyConfig {
        quasi_random_probes: 0,
        ..VerifyConfig::default()
    };
    let rep = verify_solution_with_config(&raw, &sol, &cfg_ray_only);
    assert!(
        !rep.passed,
        "missing big region behind thin slivers was missed!"
    );
    assert!(rep.true_gaps >= 1, "expected true_gaps >= 1, got {rep:?}");
    assert_eq!(rep.status, VerifyStatus::UncoveredGap);
}

#[test]
fn test_strict_ball_wide_kkt_boundary_catches_5e9_violation() {
    // Case A: Region with r_pos = 0.5 + 7.5e-9 where center KKT == 0, stationarity == 0,
    // and ball boundary primal violation is 5.0e-9 (`> 1e-9`, `< 1e-8`), which must be strictly rejected.
    let (raw_a, mut sol_a) = make_1d_box_qp(0.5);
    let eps = 7.5e-9_f64;
    let hi1 = 0.5 + eps;
    sol_a.b_reg = vec![1.0, -0.5, 0.5, hi1, -hi1, 1.0];
    sol_a.cheb_centers = vec![-0.75, 0.5 * (-0.5 + hi1), 0.5 * (hi1 + 1.0)];
    sol_a.cheb_radii_norm = vec![0.25, 0.5 * (0.5 + hi1), 0.5 * (1.0 - hi1)];
    let rep_a = verify_solution(&raw_a, &sol_a);
    assert!(
        !rep_a.passed,
        "5e-9 ball boundary violation was not caught!"
    );
    assert!(
        rep_a.kkt_failures >= 1,
        "expected kkt_failures >= 1, got {rep_a:?}"
    );
    assert_eq!(rep_a.status, VerifyStatus::FailedKkt);

    // Case B: Region with `r_pos = 1.0e-7` (`== R_MIN`) where an inset ball `r_pos - 1e-9` stays
    // strictly feasible (`d_center + u_norm * (r_pos - 1e-9) = -2e-9 <= 0`), whereas at full `r_pos = 1.0e-7`
    // the right ball edge violates `5 * z <= 0` by `+3.0e-9 > 1e-9`.
    let raw_b = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![5.0],
        b: vec![0.0],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let c_mid = -1.0e-7 + 6.0e-10; // -9.94e-8
    let l_edge = c_mid - 1.0e-7;
    let r_edge = c_mid + 1.0e-7; // +6.0e-10 -> 5 * 6.0e-10 = +3.0e-9 > 1e-9!
    let sol_b = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 3,
        region_halfspace_offsets: vec![0, 2, 4, 6],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        b_reg: vec![1.0, l_edge, -l_edge, r_edge, -r_edge, 1.0],
        cheb_centers: vec![0.5 * (-1.0 + l_edge), c_mid, 0.5 * (r_edge + 1.0)],
        cheb_radii_norm: vec![0.5 * (1.0 + l_edge), 1.0e-7, 0.5 * (1.0 - r_edge)],
        region_flags: vec![0, 0, 0],
        active_offsets: vec![0, 0, 0, 1],
        active_indices: vec![0],
        f_z: vec![1.0, 1.0, 0.0],
        g_z: vec![0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_b = verify_solution(&raw_b, &sol_b);
    assert!(
        !rep_b.passed,
        "r_inset = r_pos - 1e-9 boundary violation escaped!"
    );
    assert!(
        rep_b.kkt_failures >= 1,
        "expected kkt_failures >= 1, got {rep_b:?}"
    );
    assert_eq!(rep_b.status, VerifyStatus::FailedKkt);
}

#[test]
fn test_4d_radius_1e6_full_solve_and_fast_verify_pass() {
    use crate::{verify_solution_with_config, VerifyConfig};
    use empqp_core::types::SolveSettings;

    // Self-contained synthetic multi-region 4D solve + fast/full independent verify.
    let (n, m, p) = (4usize, 8usize, 4usize);
    let mut h = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * p];
    let mut a = vec![0.0; m * n];
    for j in 0..n {
        h[j * n + j] = 2.0 + 0.3 * (j as f64);
        if j + 1 < n {
            h[j * n + (j + 1)] = 0.25;
            h[(j + 1) * n + j] = 0.25;
        }
        f_th[j * p + j] = -2.0;
        a[(2 * j) * n + j] = 1.0;
        a[(2 * j + 1) * n + j] = -1.0;
    }
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b: vec![0.45; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let settings = SolveSettings {
        min_norm_radius: 1e-6,
        threads: 4,
        ..SolveSettings::default()
    };
    let sol = empqp_offline::solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 25);
    assert_eq!(sol.diagnostics.inward_probes, 0);
    let fast_cfg = VerifyConfig {
        gap_audit_enabled: false,
        ..VerifyConfig::default()
    };
    let rep = verify_solution_with_config(&raw, &sol, &fast_cfg);
    assert!(
        rep.passed,
        "synthetic 4D fast verify failed: status={:?}, max_kkt={:.3e}, reasons={:?}",
        rep.status, rep.max_kkt_err, rep.fail_reasons
    );
    assert!(rep.max_kkt_err <= 1e-9);
}

#[test]
fn test_verify_high_dim_overlap_and_slab_cert_pf12_pf20() {
    use crate::bvh_overlap::OverlapBvh;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig};
    use empqp_core::lp::DualSimplexLp;

    // Synthetic strict-convex 2-region partition in p = 12 and p = 20:
    // min 0.5 z^2 - (theta_0 + 0.25*theta_1) * z  s.t.  z <= 0,  theta in [-1, 1]^p.
    // Region 0 (active: z = 0) on -(theta_0 + 0.25*theta_1) <= 0;
    // Region 1 (inactive: z = theta_0 + 0.25*theta_1) on +(theta_0 + 0.25*theta_1) <= 0.
    // Exercises OverlapBvh, slab_cert (`MAX_AXIS_D = 31`), and `StackDualSimplex64` at pf = 12 & 20.
    for &p in &[12usize, 20usize] {
        let mut f_th = vec![0.0f64; p];
        f_th[0] = -1.0;
        f_th[1] = -0.25;
        let raw = MpqpRaw {
            n: 1,
            m: 1,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th,
            a: vec![1.0],
            b: vec![0.0],
            b_th: vec![0.0; p],
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let push_box = |ar: &mut Vec<f64>, br: &mut Vec<f64>| {
            for j in 0..p {
                for sgn in [1.0f64, -1.0f64] {
                    for k in 0..p {
                        ar.push(if k == j { sgn } else { 0.0 });
                    }
                    br.push(1.0);
                }
            }
        };
        // Region 0: -(theta_0 + 0.25*theta_1) <= 0 plus unit box
        let mut r0 = vec![0.0f64; p];
        r0[0] = -1.0;
        r0[1] = -0.25;
        a_reg.extend_from_slice(&r0);
        b_reg.push(0.0);
        push_box(&mut a_reg, &mut b_reg);
        let off1 = b_reg.len();
        // Region 1: +(theta_0 + 0.25*theta_1) <= 0 plus unit box
        let mut r1 = vec![0.0f64; p];
        r1[0] = 1.0;
        r1[1] = 0.25;
        a_reg.extend_from_slice(&r1);
        b_reg.push(0.0);
        push_box(&mut a_reg, &mut b_reg);
        let off2 = b_reg.len();

        let nrm_sep = (1.0f64 + 0.25 * 0.25).sqrt();
        let r_sep = 1.25 / (1.25 + nrm_sep);
        let mut centers = vec![0.0f64; 2 * p];
        centers[0] = 1.0 - r_sep;
        centers[1] = 1.0 - r_sep;
        centers[p] = -(1.0 - r_sep);
        centers[p + 1] = -(1.0 - r_sep);
        let mut f_z = vec![0.0f64; 2 * p];
        f_z[p] = 1.0;
        f_z[p + 1] = 0.25;
        let sol_clean = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: 2,
            region_halfspace_offsets: vec![0, off1 as u64, off2 as u64],
            a_reg,
            b_reg,
            cheb_centers: centers,
            cheb_radii_norm: vec![r_sep, r_sep],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 1, 1],
            active_indices: vec![0],
            f_z,
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let cfg = VerifyConfig {
            gap_audit_enabled: false,
            ..VerifyConfig::default()
        };
        let rep = verify_solution_with_config(&raw, &sol_clean, &cfg);
        assert!(
            rep.passed,
            "disjoint p={p} partition failed verify: status={:?}, reasons={:?}",
            rep.status, rep.fail_reasons
        );
        assert_eq!(rep.overlap_errors, 0);

        // Explicitly exercise certified slab tightening (`StackDualSimplex64::init_dir_box`) at pf = p.
        let dom = RawNormDomain::from_raw(&raw);
        let mut norm_regs: Vec<NormalizedRegion> = (0..sol_clean.n_regions)
            .map(|r| {
                let (ar, br) = sol_clean.region_halfspaces(r);
                NormalizedRegion::build(&dom, ar, br)
            })
            .collect();
        let mut tightened = vec![false; norm_regs.len()];
        let mut lp_fb = DualSimplexLp::empty();
        let _bvh = OverlapBvh::build_with_certified_slabs(
            &dom,
            &mut norm_regs,
            &mut tightened,
            None,
            &mut lp_fb,
        );
        assert!(tightened.iter().all(|&t| t));
        assert!(norm_regs[0].aabb_lo[0] >= -0.25 - 1e-6);
        assert!(norm_regs[1].aabb_hi[0] <= 0.25 + 1e-6);

        // Corrupt Region 1 to overlap Region 0 on theta_0 + 0.25*theta_1 in [0, 0.2] -> must catch overlap!
        let mut sol_ov = sol_clean.clone();
        sol_ov.b_reg[off1] = 0.2;
        sol_ov.cheb_centers[p] = -0.4;
        let rep_ov = verify_solution_with_config(&raw, &sol_ov, &cfg);
        assert!(
            !rep_ov.passed && rep_ov.overlap_errors >= 1,
            "overlapping p={p} partition was not caught: {rep_ov:?}"
        );
    }
}

/// Helper: build separable 4D strict-convex box mpQP (`n=4, m=8, p=4`) with `3^4 = 81 >= 64`
/// exact regions so parallel Stage 3, Stage 4, and Stage 5 paths are all exercised.
fn make_4d_box_81_regions_qp() -> (MpqpRaw, ExplicitSolution) {
    let (n, m, p, cap) = (4usize, 8usize, 4usize, 0.4f64);
    let mut h = vec![0.0f64; n * n];
    let mut f_th = vec![0.0f64; n * p];
    let mut a = vec![0.0f64; m * n];
    for j in 0..n {
        h[j * n + j] = 1.0;
        f_th[j * p + j] = -1.0;
        a[(2 * j) * n + j] = 1.0;
        a[(2 * j + 1) * n + j] = -1.0;
    }
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b: vec![cap; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };

    let mut hs_off = vec![0u64];
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::new();
    let mut cheb_radii_norm = Vec::new();
    let mut act_off = vec![0u64];
    let mut act_idx = Vec::new();
    let mut f_z = Vec::new();
    let mut g_z = Vec::new();

    for idx in 0..81usize {
        let digits = [(idx / 27) % 3, (idx / 9) % 3, (idx / 3) % 3, idx % 3];
        let mut rad = f64::INFINITY;
        let mut f_mat = vec![0.0f64; n * p];
        let mut g_vec = vec![0.0f64; n];
        for j in 0..p {
            let (lo, hi) = match digits[j] {
                0 => {
                    act_idx.push((2 * j + 1) as u32);
                    g_vec[j] = -cap;
                    (-1.0, -cap)
                }
                1 => {
                    f_mat[j * p + j] = 1.0;
                    (-cap, cap)
                }
                _ => {
                    act_idx.push((2 * j) as u32);
                    g_vec[j] = cap;
                    (cap, 1.0)
                }
            };
            for &sgn in &[-1.0f64, 1.0f64] {
                for col in 0..p {
                    a_reg.push(if col == j { sgn } else { 0.0 });
                }
                b_reg.push(if sgn < 0.0 { -lo } else { hi });
            }
            cheb_centers.push(0.5 * (lo + hi));
            rad = rad.min(0.5 * (hi - lo));
        }
        hs_off.push(b_reg.len() as u64);
        cheb_radii_norm.push(rad);
        act_off.push(act_idx.len() as u64);
        f_z.extend_from_slice(&f_mat);
        g_z.extend_from_slice(&g_vec);
    }

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n,
        m,
        p,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0; p],
        theta_scale: vec![1.0; p],
        n_regions: 81,
        region_halfspace_offsets: hs_off,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0; 81],
        active_offsets: act_off,
        active_indices: act_idx,
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (raw, sol)
}

fn drop_regions_from_solution(sol: &ExplicitSolution, drop_ids: &[usize]) -> ExplicitSolution {
    let (n, p) = (sol.n, sol.p);
    let mut hs_off = vec![0u64];
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::new();
    let mut cheb_radii_norm = Vec::new();
    let mut region_flags = Vec::new();
    let mut act_off = vec![0u64];
    let mut act_idx = Vec::new();
    let mut f_z = Vec::new();
    let mut g_z = Vec::new();

    for r in 0..sol.n_regions {
        if drop_ids.contains(&r) {
            continue;
        }
        let (ar, br) = sol.region_halfspaces(r);
        a_reg.extend_from_slice(ar);
        b_reg.extend_from_slice(br);
        hs_off.push(b_reg.len() as u64);
        cheb_centers.extend_from_slice(sol.region_cheb_center(r));
        cheb_radii_norm.push(sol.cheb_radii_norm[r]);
        region_flags.push(sol.region_flags[r]);
        act_idx.extend_from_slice(sol.region_active_set(r));
        act_off.push(act_idx.len() as u64);
        if let Some((fz, gz)) = sol.region_law(r) {
            f_z.extend_from_slice(fz);
            g_z.extend_from_slice(gz);
        }
    }

    ExplicitSolution {
        status: sol.status.clone(),
        problem_class: sol.problem_class,
        n,
        m: sol.m,
        p,
        min_norm_radius: sol.min_norm_radius,
        theta_center: sol.theta_center.clone(),
        theta_scale: sol.theta_scale.clone(),
        n_regions: cheb_radii_norm.len(),
        region_halfspace_offsets: hs_off,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags,
        active_offsets: act_off,
        active_indices: act_idx,
        f_z,
        g_z,
        aux: None,
        diagnostics: sol.diagnostics.clone(),
    }
}

fn assert_reports_equivalent(a: &crate::VerifyReport, b: &crate::VerifyReport, label: &str) {
    assert_eq!(a.passed, b.passed, "{label}: passed mismatch");
    assert_eq!(a.status, b.status, "{label}: status mismatch");
    assert_eq!(
        a.structural_errors, b.structural_errors,
        "{label}: structural_errors mismatch"
    );
    assert_eq!(
        a.kkt_failures, b.kkt_failures,
        "{label}: kkt_failures mismatch"
    );
    assert_eq!(
        a.interior_failures, b.interior_failures,
        "{label}: interior_failures mismatch"
    );
    assert_eq!(
        a.hrep_mismatches, b.hrep_mismatches,
        "{label}: hrep_mismatches mismatch"
    );
    assert_eq!(
        a.overlap_errors, b.overlap_errors,
        "{label}: overlap_errors mismatch"
    );
    assert_eq!(a.true_gaps, b.true_gaps, "{label}: true_gaps mismatch");
    assert_eq!(
        a.unresolved_gaps, b.unresolved_gaps,
        "{label}: unresolved_gaps mismatch"
    );
    assert_eq!(
        a.max_kkt_err.to_bits(),
        b.max_kkt_err.to_bits(),
        "{label}: max_kkt_err mismatch ({:.16e} vs {:.16e})",
        a.max_kkt_err,
        b.max_kkt_err
    );
    assert_eq!(
        a.fail_reasons, b.fail_reasons,
        "{label}: fail_reasons mismatch"
    );
}

#[test]
fn test_parallel_1t_vs_4t_and_auto_report_equivalence() {
    use crate::bvh_overlap::OverlapBvh;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig};
    use empqp_core::lp::DualSimplexLp;

    // 0) Verify default thread count and effective_threads clamping.
    let cfg_def = VerifyConfig::default();
    assert_eq!(cfg_def.threads, 1);
    assert_eq!(cfg_def.effective_threads(), 1);
    let cfg_1t = VerifyConfig {
        threads: 1,
        ..VerifyConfig::default()
    };
    let cfg_4t = VerifyConfig {
        threads: 4,
        ..VerifyConfig::default()
    };
    let cfg_auto = VerifyConfig {
        threads: 0,
        ..VerifyConfig::default()
    };
    let cfg_cap = VerifyConfig {
        threads: 128,
        ..VerifyConfig::default()
    };
    assert!((1..=64).contains(&cfg_auto.effective_threads()));
    assert_eq!(cfg_cap.effective_threads(), 64);

    // 1) Valid 81-region solution: 1T vs 4T vs threads=0 (auto).
    let (raw, sol_valid) = make_4d_box_81_regions_qp();
    let rep_valid_1t = verify_solution_with_config(&raw, &sol_valid, &cfg_1t);
    let rep_valid_4t = verify_solution_with_config(&raw, &sol_valid, &cfg_4t);
    let rep_valid_auto = verify_solution_with_config(&raw, &sol_valid, &cfg_auto);
    assert!(
        rep_valid_1t.passed,
        "valid 81-region 1T failed: {:?}",
        rep_valid_1t.fail_reasons
    );
    assert_eq!(rep_valid_1t.status, VerifyStatus::Pass);
    assert_reports_equivalent(&rep_valid_1t, &rep_valid_4t, "valid_1t_vs_4t");
    assert_reports_equivalent(&rep_valid_1t, &rep_valid_auto, "valid_1t_vs_auto");

    // 2) Parallel certified slab tightening parity (1T vs 4T) on 81 regions.
    let dom = RawNormDomain::from_raw(&raw);
    let mut regs_1t: Vec<NormalizedRegion> = (0..sol_valid.n_regions)
        .map(|r| {
            let (ar, br) = sol_valid.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();
    let mut regs_4t = regs_1t.clone();
    let mut tight_1t = vec![false; regs_1t.len()];
    let mut tight_4t = vec![false; regs_4t.len()];
    let mut lp_fb = DualSimplexLp::empty();
    let _bvh_1t =
        OverlapBvh::build_with_certified_slabs(&dom, &mut regs_1t, &mut tight_1t, None, &mut lp_fb);
    let (_bvh_4t, panicked_4t) =
        OverlapBvh::build_with_certified_slabs_par(&dom, &mut regs_4t, &mut tight_4t, 4, None);
    assert!(!panicked_4t);
    assert_eq!(tight_1t, tight_4t);
    assert!(tight_4t.iter().all(|&t| t));
    for r in 0..regs_1t.len() {
        assert_eq!(regs_1t[r].aabb_lo, regs_4t[r].aabb_lo);
        assert_eq!(regs_1t[r].aabb_hi, regs_4t[r].aabb_hi);
    }

    // 3) Artificial overlaps at opposite ends `(0, 1)` and `(79, 80)`: 1T vs 4T vs auto.
    let mut sol_ov = sol_valid.clone();
    sol_ov.b_reg[7] = -0.2; // expand region 0 (+th3 <= -0.2) into region 1
    sol_ov.b_reg[80 * 8 + 6] = -0.2; // expand region 80 (-th3 <= -0.2) into region 79
    let rep_ov_1t = verify_solution_with_config(&raw, &sol_ov, &cfg_1t);
    let rep_ov_4t = verify_solution_with_config(&raw, &sol_ov, &cfg_4t);
    let rep_ov_auto = verify_solution_with_config(&raw, &sol_ov, &cfg_auto);
    assert!(!rep_ov_1t.passed);
    assert_eq!(rep_ov_1t.status, VerifyStatus::Overlap);
    assert_eq!(rep_ov_1t.overlap_errors, 2);
    assert_reports_equivalent(&rep_ov_1t, &rep_ov_4t, "overlap_1t_vs_4t");
    assert_reports_equivalent(&rep_ov_1t, &rep_ov_auto, "overlap_1t_vs_auto");

    // 4) Artificial deleted regions (drop 10 and 70 -> 79 regions >= 64): 1T vs 4T vs auto.
    let sol_gap = drop_regions_from_solution(&sol_valid, &[10, 70]);
    assert_eq!(sol_gap.n_regions, 79);
    let rep_gap_1t = verify_solution_with_config(&raw, &sol_gap, &cfg_1t);
    let rep_gap_4t = verify_solution_with_config(&raw, &sol_gap, &cfg_4t);
    let rep_gap_auto = verify_solution_with_config(&raw, &sol_gap, &cfg_auto);
    assert!(!rep_gap_1t.passed);
    assert_eq!(rep_gap_1t.status, VerifyStatus::UncoveredGap);
    assert_eq!(rep_gap_1t.true_gaps, 2);
    assert_eq!(rep_gap_1t.unresolved_gaps, 0);
    assert_reports_equivalent(&rep_gap_1t, &rep_gap_4t, "gap_1t_vs_4t");
    assert_reports_equivalent(&rep_gap_1t, &rep_gap_auto, "gap_1t_vs_auto");

    // 5) Artificial KKT failures across multiple regions (3, 40, 77): 1T vs 4T.
    let mut sol_kkt = sol_valid.clone();
    sol_kkt.g_z[3 * 4] += 1.0e-8;
    sol_kkt.g_z[40 * 4] += 1.5e-8;
    sol_kkt.g_z[77 * 4] += 2.0e-8;
    let rep_kkt_1t = verify_solution_with_config(&raw, &sol_kkt, &cfg_1t);
    let rep_kkt_4t = verify_solution_with_config(&raw, &sol_kkt, &cfg_4t);
    assert!(!rep_kkt_1t.passed);
    assert_eq!(rep_kkt_1t.status, VerifyStatus::FailedKkt);
    assert_eq!(rep_kkt_1t.kkt_failures, 3);
    assert_reports_equivalent(&rep_kkt_1t, &rep_kkt_4t, "kkt_1t_vs_4t");

    // 6) Ultra-short `max_time_secs` timeout: both 1T and 4T MUST abort with UnresolvedCoverage.
    for &budget in &[0.0f64, 1e-9f64] {
        let cfg_to_1t = VerifyConfig {
            threads: 1,
            max_time_secs: Some(budget),
            ..VerifyConfig::default()
        };
        let cfg_to_4t = VerifyConfig {
            threads: 4,
            max_time_secs: Some(budget),
            ..VerifyConfig::default()
        };
        let rep_to_1t = verify_solution_with_config(&raw, &sol_valid, &cfg_to_1t);
        let rep_to_4t = verify_solution_with_config(&raw, &sol_valid, &cfg_to_4t);
        assert!(!rep_to_1t.passed && rep_to_1t.unresolved_gaps >= 1);
        assert_eq!(rep_to_1t.status, VerifyStatus::UnresolvedCoverage);
        assert!(!rep_to_4t.passed && rep_to_4t.unresolved_gaps >= 1);
        assert_eq!(rep_to_4t.status, VerifyStatus::UnresolvedCoverage);
    }
}

/// Build a 2D regular 36-gon Euclidean projection mpQP (`n=2, m=36, p=2`):
/// `min 0.5 ||z - theta||^2 s.t. cos(phi_k) z0 + sin(phi_k) z1 <= 0.35` (`phi_k = 2*pi*k/36`).
/// Produces 73 oblique/wedge regions (`>= 64`) with > 100 non-antiparallel AABB-overlapping pairs
/// guaranteed to exceed `unsep_total >= 32` and trigger Stage 4 Phase 1 -> Phase 2 slab rebuild!
fn make_oblique_36gon_projection_qp() -> (MpqpRaw, ExplicitSolution) {
    use empqp_core::types::SolveSettings;

    let m = 36usize;
    let r0 = 0.35f64;
    let mut a = Vec::with_capacity(m * 2);
    for k in 0..m {
        let phi = 2.0 * std::f64::consts::PI * (k as f64) / (m as f64);
        a.push(phi.cos());
        a.push(phi.sin());
    }
    let raw = MpqpRaw {
        n: 2,
        m,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a,
        b: vec![r0; m],
        b_th: vec![0.0; m * 2],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol = empqp_offline::solve_with_settings(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 64,
        "expected >= 64 oblique 36-gon regions, got {}",
        sol.n_regions
    );
    (raw, sol)
}

#[test]
fn test_parallel_stage4_phase1_to_phase2_rebuild_oblique_36gon() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig, VerifyReport};

    let (raw, sol) = make_oblique_36gon_projection_qp();
    let dom = RawNormDomain::from_raw(&raw);
    let base_regs: Vec<NormalizedRegion> = (0..sol.n_regions)
        .map(|r| {
            let (ar, br) = sol.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();

    // 1) Directly verify BOTH 1T and 4T hit `unsep_total >= 32` and execute Phase 2 certified slab rebuild!
    let cfg_1t = VerifyConfig {
        threads: 1,
        ..VerifyConfig::default()
    };
    let cfg_4t = VerifyConfig {
        threads: 4,
        ..VerifyConfig::default()
    };
    let (mut regs_1t, mut regs_4t) = (base_regs.clone(), base_regs);
    let (mut ov_rep_1t, mut ov_rep_4t) = (VerifyReport::default(), VerifyReport::default());
    let bvh_1t = audit_strict_convex_overlaps_mut(
        &raw,
        &sol,
        &dom,
        &mut regs_1t,
        &cfg_1t,
        1,
        None,
        &mut ov_rep_1t,
    )
    .expect("strict convex overlap audit must return BVH");
    let bvh_4t = audit_strict_convex_overlaps_mut(
        &raw,
        &sol,
        &dom,
        &mut regs_4t,
        &cfg_4t,
        4,
        None,
        &mut ov_rep_4t,
    )
    .expect("strict convex overlap audit must return BVH");
    assert!(
        bvh_1t.num_slab_dirs() > 0 && bvh_4t.num_slab_dirs() > 0,
        "expected Phase 1 -> Phase 2 slab rebuild (`num_slab_dirs > 0`), got 1T={} 4T={}",
        bvh_1t.num_slab_dirs(),
        bvh_4t.num_slab_dirs()
    );
    assert_eq!(bvh_1t.num_slab_dirs(), bvh_4t.num_slab_dirs());
    assert_eq!(ov_rep_1t.overlap_errors, 0);
    assert_eq!(ov_rep_4t.overlap_errors, 0);

    // 2) Full end-to-end verify parity on clean 73-region oblique partition.
    let rep_clean_1t = verify_solution_with_config(&raw, &sol, &cfg_1t);
    let rep_clean_4t = verify_solution_with_config(&raw, &sol, &cfg_4t);
    assert!(
        rep_clean_1t.passed,
        "clean 36-gon 1T failed: {:?}",
        rep_clean_1t.fail_reasons
    );
    assert_reports_equivalent(&rep_clean_1t, &rep_clean_4t, "oblique_36gon_clean");

    // 3) Inject an overlap into the interior 36-gon region (relax its first halfspace by +0.15):
    //    both 1T and 4T must trigger Phase 2 AND catch the exact same overlap set!
    let r_int = (0..sol.n_regions)
        .find(|&r| sol.region_active_set(r).is_empty())
        .expect("36-gon must have an interior unconstrained region");
    let hs_start = sol.region_halfspace_offsets[r_int] as usize;
    let mut sol_ov = sol.clone();
    sol_ov.b_reg[hs_start] += 0.15;
    let rep_ov_1t = verify_solution_with_config(&raw, &sol_ov, &cfg_1t);
    let rep_ov_4t = verify_solution_with_config(&raw, &sol_ov, &cfg_4t);
    assert!(!rep_ov_1t.passed && rep_ov_1t.overlap_errors >= 1);
    assert_eq!(rep_ov_1t.status, VerifyStatus::Overlap);
    assert_reports_equivalent(&rep_ov_1t, &rep_ov_4t, "oblique_36gon_overlap");
}

#[test]
fn test_parallel_gap_hub_lazy_stepb_and_full_thin_cache_step() {
    use std::sync::OnceLock;

    use crate::bvh_overlap::OverlapBvh;
    use crate::gap_audit::{
        audit_source1_region, CachedFarkasCut, FacetAnchorScratch, GapAuditCaches, GapProblemMeta,
        GapWorkerAcc, SharedGapHub,
    };
    use crate::gap_witness::{audit_uncovered_witness, CachedThinPoly};
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig};
    use empqp_core::types::SolveSettings;
    use empqp_online::{OnlineSolver, OnlineWorkspace};

    // Part A (thin-cache overflow): R_left=[-1, 0] -> thin T_1=[0, 1.4e-7] (r=7e-8 < r_cut)
    // -> MISSING R_mid=[1.4e-7, 4.4e-7] (r=1.5e-7 >= r_cut) -> emitted R_right=[4.4e-7, 1].
    // Pre-fill `caches.thin_polys` to capacity 512 so `push_thin_poly` overflows and must return
    // `CoveredByThinUncached` to step `delta += t_exit + r_cut` rather than skipping R_mid.
    let (d1, d2) = (1.4e-7_f64, 4.4e-7_f64);
    let raw_sand = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, -1.0, 0.0],
        a: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        b: vec![0.0, d1, -d1, d2],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_sand = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R_left: [-1, 0] x [-1, 1]
            -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R_right: [d2, 1] x [-1, 1]
        ],
        b_reg: vec![1.0, 0.0, 1.0, 1.0, -d2, 1.0, 1.0, 1.0],
        cheb_centers: vec![-0.5, 0.0, 0.5 * (1.0 + d2), 0.0],
        cheb_radii_norm: vec![0.5, 0.5 * (1.0 - d2)],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 2, 4],
        active_indices: vec![0, 2, 1, 3],
        f_z: vec![0.0; 8],
        g_z: vec![0.0, d1, d1, d2],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let dom_s = RawNormDomain::from_raw(&raw_sand);
    let regs_s: Vec<NormalizedRegion> = (0..sol_sand.n_regions)
        .map(|r| {
            let (ar, br) = sol_sand.region_halfspaces(r);
            NormalizedRegion::build(&dom_s, ar, br)
        })
        .collect();
    let bvh_s = OverlapBvh::build(&dom_s, &regs_s);
    let meta_s = GapProblemMeta::from_raw(&raw_sand);
    let mut caches_s = GapAuditCaches::new(&meta_s);
    assert!(caches_s.reg_stamp.is_empty());
    assert!(caches_s.thin_stamp.is_empty());

    // Fill `caches_s.thin_polys` to hard cap 512 with dummy remote exact thin polys in `[-0.99, -0.98]^2`.
    for idx in 0..512usize {
        let eps = 1e-6 * ((idx % 100) as f64);
        let dummy = CachedThinPoly::build(
            2,
            vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            vec![0.99, -0.98 - eps, 0.99, -0.98 - eps],
            true,
            Vec::new(),
        );
        assert!(caches_s.push_thin_poly(dummy).is_ok());
    }
    assert_eq!(caches_s.thin_polys.len(), 512);
    assert!(caches_s.reg_stamp.is_empty());

    let solver_cell: OnceLock<Result<OnlineSolver, String>> = OnceLock::new();
    let mut ws = OnlineWorkspace::default();
    let mut bvh_hits = Vec::new();
    let (mut probe, mut theta_f) = (vec![0.0; 2], vec![0.0; 2]);
    let mut f_scratch = FacetAnchorScratch::new(2);
    let mut w_acc = GapWorkerAcc::default();
    audit_source1_region(
        0,
        &raw_sand,
        &dom_s,
        &regs_s,
        &bvh_s,
        &mut bvh_hits,
        &solver_cell,
        &mut ws,
        &mut caches_s,
        None,
        true,
        R_MIN,
        1e-9,
        None,
        None,
        64,
        &mut probe,
        &mut theta_f,
        &mut f_scratch,
        &mut w_acc,
    );
    assert!(
        w_acc.witnesses.iter().any(|w| w.is_true_gap),
        "thin-cache overflow: missing sandwiched R_mid was skipped when thin_polys cache was full at 512"
    );

    // Part B: Verify `SharedGapHub` Farkas/thin publishing, Step-B 256 cap, and lazy Step-B `reg_stamp` allocation.
    let hub = SharedGapHub::new();
    hub.publish_farkas_cut(&CachedFarkasCut {
        unit_a: vec![-1.0, 0.0],
        unit_b: 0.5,
    });
    for idx in 0..300usize {
        let off = 1e-4 * (idx as f64);
        let stepb_tp = CachedThinPoly::build(
            2,
            vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            vec![0.95 - off, -0.90 + off, 0.95, -0.90],
            false,
            Vec::new(),
        );
        hub.publish_thin_poly(&stepb_tp);
    }
    let mut worker_caches = GapAuditCaches::new(&meta_s);
    assert!(worker_caches.reg_stamp.is_empty());
    hub.sync_into(&mut worker_caches);
    assert_eq!(worker_caches.farkas_cuts.len(), 1);
    assert!(worker_caches.is_farkas_infeasible(&[-0.6, 0.0]));
    assert_eq!(
        worker_caches.n_stepb_thin, 256,
        "Step-B non-exact thin cache must be capped at 256 so exact thin CR slots remain free"
    );
    let exact_tp = CachedThinPoly::build(
        2,
        vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        vec![0.5, -0.49, 0.5, -0.49],
        true,
        Vec::new(),
    );
    assert!(worker_caches.push_thin_poly(exact_tp).is_ok());

    // Trigger Step B directly on a 2D PSD problem (`strict_convex = false` / Step A inactive) with an uncovered hole
    // so `reg_stamp` lazily grows from `0` to `regions.len()`.
    let (raw_psd, sol_psd, _) = make_extreme_scaled_psd_problem();
    let sol_psd_gap = drop_regions_from_solution(&sol_psd, &[0]);
    let dom_p = RawNormDomain::from_raw(&raw_psd);
    let regs_p: Vec<NormalizedRegion> = (0..sol_psd_gap.n_regions)
        .map(|r| {
            let (ar, br) = sol_psd_gap.region_halfspaces(r);
            NormalizedRegion::build(&dom_p, ar, br)
        })
        .collect();
    let bvh_p = OverlapBvh::build(&dom_p, &regs_p);
    let meta_p = GapProblemMeta::from_raw(&raw_psd);
    let mut caches_p = GapAuditCaches::new(&meta_p);
    assert_eq!(caches_p.reg_stamp.len(), 0);
    let solver_p: OnceLock<Result<OnlineSolver, String>> = OnceLock::new();
    let mut ws_p = OnlineWorkspace::default();
    let mut hits_p = Vec::new();
    let mut acc_p = GapWorkerAcc::default();
    let _ = audit_uncovered_witness(
        &raw_psd,
        &dom_p,
        &regs_p,
        &bvh_p,
        &mut hits_p,
        &solver_p,
        &mut ws_p,
        &mut caches_p,
        None,
        false,
        &[-0.7, -0.7],
        (0, 0),
        R_MIN,
        1e-9,
        None,
        None,
        64,
        &mut acc_p,
    );
    assert_eq!(
        caches_p.reg_stamp.len(),
        regs_p.len(),
        "Step B must lazily allocate reg_stamp on demand"
    );
    assert!(acc_p.witnesses.iter().any(|w| w.is_true_gap));

    // Part C: Parallel 1T vs 4T on a >= 64 region problem with an infeasible subdomain (exercises live SharedGapHub Farkas sharing!).
    let (mut raw_infeas, _) = make_4d_box_81_regions_qp();
    // Add `z0 <= theta_0 + 0.4` (`z0 - theta_0 <= 0.4`): since `z0 >= -0.4`, `theta_0 < -0.8` is primal-infeasible!
    raw_infeas.m += 1;
    raw_infeas.a.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    raw_infeas.b.push(0.4);
    raw_infeas.b_th.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    let sol_infeas = empqp_offline::solve_with_settings(&raw_infeas, &SolveSettings::default());
    assert_eq!(sol_infeas.status, SolveStatus::Solved);
    assert!(sol_infeas.n_regions >= 64);
    let rep_inf_1t = verify_solution_with_config(
        &raw_infeas,
        &sol_infeas,
        &VerifyConfig {
            threads: 1,
            ..VerifyConfig::default()
        },
    );
    let rep_inf_4t = verify_solution_with_config(
        &raw_infeas,
        &sol_infeas,
        &VerifyConfig {
            threads: 4,
            ..VerifyConfig::default()
        },
    );
    assert!(
        rep_inf_1t.passed,
        "infeasible-subdomain 4D 1T failed: {:?}",
        rep_inf_1t.fail_reasons
    );
    assert_reports_equivalent(&rep_inf_1t, &rep_inf_4t, "shared_gap_hub_infeas_1t_vs_4t");
}

#[test]
fn test_parallel_mid_execution_timeout_cancellation_stages_3_4_5() {
    use std::time::{Duration, Instant};

    use crate::bvh_overlap::{audit_strict_convex_overlaps_mut, OverlapBvh};
    use crate::gap_audit::audit_uncovered_gaps_with_bvh;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig, VerifyReport};

    let (raw, sol) = make_oblique_36gon_projection_qp();
    let dom = RawNormDomain::from_raw(&raw);
    let base_regs: Vec<NormalizedRegion> = (0..sol.n_regions)
        .map(|r| {
            let (ar, br) = sol.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();
    let cfg_4t = VerifyConfig {
        threads: 4,
        ..VerifyConfig::default()
    };

    // 1) Stage 3 parallel worker timeout cancellation (near-zero budget after Stage 1/2).
    let rep_s3 = verify_solution_with_config(
        &raw,
        &sol,
        &VerifyConfig {
            threads: 4,
            max_time_secs: Some(1e-7),
            ..VerifyConfig::default()
        },
    );
    assert!(!rep_s3.passed && rep_s3.unresolved_gaps >= 1);
    assert_eq!(rep_s3.status, VerifyStatus::UnresolvedCoverage);

    // 2) Stage 4 parallel overlap worker cancellation (both expired & immediate mid-loop deadline).
    for offset in [Duration::from_nanos(0), Duration::from_micros(5)] {
        let mut regs = base_regs.clone();
        let mut rep_s4 = VerifyReport::default();
        let dl = Some(Instant::now() + offset);
        let _ = audit_strict_convex_overlaps_mut(
            &raw,
            &sol,
            &dom,
            &mut regs,
            &cfg_4t,
            4,
            dl,
            &mut rep_s4,
        );
        rep_s4.finalize(0.0);
        assert!(
            !rep_s4.passed && rep_s4.unresolved_gaps >= 1,
            "Stage 4 parallel timeout failed to abort cleanly for offset={offset:?}: {rep_s4:?}"
        );
        assert_eq!(rep_s4.status, VerifyStatus::UnresolvedCoverage);
    }

    // 3) Parallel `build_with_certified_slabs_par` under expired deadline still populates valid FBBT enclosures.
    let mut regs_slab = base_regs.clone();
    let mut tight_slab = vec![false; regs_slab.len()];
    let (bvh_to, panicked_to) = OverlapBvh::build_with_certified_slabs_par(
        &dom,
        &mut regs_slab,
        &mut tight_slab,
        4,
        Some(Instant::now()),
    );
    assert!(!panicked_to);
    let mut hits = Vec::new();
    for (r_idx, reg) in regs_slab.iter().enumerate() {
        bvh_to.query_point(reg.cheb_lp.center.as_slice(), 1e-6, &mut hits);
        assert!(
            hits.contains(&r_idx),
            "expired-deadline BVH dropped conservative enclosure for region {r_idx}"
        );
    }

    // 4) Stage 5 parallel gap-audit worker cancellation (both expired & immediate mid-loop deadline).
    for offset in [Duration::from_nanos(0), Duration::from_micros(5)] {
        let mut rep_s5 = VerifyReport::default();
        let dl = Some(Instant::now() + offset);
        audit_uncovered_gaps_with_bvh(
            &raw,
            &sol,
            &dom,
            &base_regs,
            None,
            true,
            &cfg_4t,
            4,
            dl,
            &mut rep_s5,
        );
        rep_s5.finalize(0.0);
        assert!(
            !rep_s5.passed && rep_s5.unresolved_gaps >= 1,
            "Stage 5 parallel timeout failed to abort cleanly for offset={offset:?}: {rep_s5:?}"
        );
        assert_eq!(rep_s5.status, VerifyStatus::UnresolvedCoverage);
    }
}

#[test]
fn test_parallel_nan_propagation_and_reason_cap_truncation_determinism() {
    use crate::types::{max_kkt_err_nan_safe, merge_accs_into_report, LocalVerifyAcc};
    use crate::{verify_solution_with_config, VerifyConfig, VerifyReport};

    // 1) Strict NaN propagation in `max_kkt_err_nan_safe` and `merge_accs_into_report` (order-independent).
    assert!(max_kkt_err_nan_safe(0.0, f64::NAN).is_nan());
    assert!(max_kkt_err_nan_safe(f64::NAN, 1e-12).is_nan());
    assert!(max_kkt_err_nan_safe(f64::NAN, f64::INFINITY).is_nan());
    assert_eq!(max_kkt_err_nan_safe(1e-12, 5e-9), 5e-9);
    assert_eq!(max_kkt_err_nan_safe(5e-9, 1e-12), 5e-9);

    let mk_acc = |err: f64, k: usize, msg: &str| {
        let mut a = LocalVerifyAcc::default();
        a.record_kkt_err(err);
        a.kkt_failures = 1;
        a.push_tagged_reason((k, 0), msg.to_string(), 2);
        a
    };
    let accs_fwd = vec![
        mk_acc(1e-12, 10, "r10"),
        mk_acc(f64::NAN, 2, "r2"),
        mk_acc(3e-9, 50, "r50"),
        mk_acc(1e-10, 5, "r5"),
    ];
    let mut accs_rev = accs_fwd.clone();
    accs_rev.reverse();

    let (mut rep_fwd, mut rep_rev) = (VerifyReport::default(), VerifyReport::default());
    merge_accs_into_report(accs_fwd, &mut rep_fwd, 2);
    merge_accs_into_report(accs_rev, &mut rep_rev, 2);
    assert!(rep_fwd.max_kkt_err.is_nan() && rep_rev.max_kkt_err.is_nan());
    assert_eq!(rep_fwd.kkt_failures, 4);
    assert_eq!(rep_rev.kkt_failures, 4);
    assert_eq!(rep_fwd.fail_reasons, vec!["r2", "r5"]);
    assert_eq!(rep_rev.fail_reasons, vec!["r2", "r5"]);

    // 2) End-to-end 1T vs 4T cross-thread truncation with `max_fail_reasons = 2` across 5 KKT failures.
    let (raw, mut sol) = make_4d_box_81_regions_qp();
    for &r in &[2usize, 19, 41, 63, 79] {
        sol.g_z[r * 4] += 1.0e-8;
    }
    let cfg_cap_1t = VerifyConfig {
        threads: 1,
        max_fail_reasons: 2,
        ..VerifyConfig::default()
    };
    let cfg_cap_4t = VerifyConfig {
        threads: 4,
        max_fail_reasons: 2,
        ..VerifyConfig::default()
    };
    let rep_1t = verify_solution_with_config(&raw, &sol, &cfg_cap_1t);
    let rep_4t = verify_solution_with_config(&raw, &sol, &cfg_cap_4t);
    assert!(!rep_1t.passed && rep_1t.status == VerifyStatus::FailedKkt);
    assert_eq!(rep_1t.kkt_failures, 5);
    assert_eq!(rep_1t.fail_reasons.len(), 2);
    assert_reports_equivalent(&rep_1t, &rep_4t, "max_fail_reasons_2_truncation");
}

#[test]
fn test_eval_law_eft_compensated_sum_preserves_high_cancel_dot_lo() {
    use crate::kkt::verify_region_kkt_and_ball;
    use crate::structural::eval_law_eft;
    use empqp_core::eft::{eft_dot, eft_dot_value, two_sum};

    // High-cancellation affine law (`|g_z| ~ 5.69e5`, `||z|| ~ O(1)`, `lam ~ 3.2e6`): `g_z` and
    // `eft_dot_value(F_z, theta)` both lie on the `2^-33 = 1.164e-10` lattice, so naive
    // `g_z[i] + eft_dot_value(row, theta)` drops `dot_lo` (`~4.8e-11`), whereas true 106-bit
    // `two_sum(g_z[i], hi) + lo` preserves full precision.
    let alpha = 2.0_f64.powi(-20);
    let theta_c = [0.7_f64, -0.3_f64];
    let f10 = -813_486.578_9_f64;
    let f11 = 1.125_f64;
    let f_z = vec![-f10, 0.0, f10, f11];
    let g_z = vec![-569_442.25_f64, 569_442.25_f64];

    let mut z_eft = [0.0_f64; 2];
    eval_law_eft(&f_z, &g_z, 2, 2, &theta_c, &mut z_eft);

    let mut z_naive = [0.0_f64; 2];
    let mut z_ref = [0.0_f64; 2];
    for i in 0..2 {
        let row = &f_z[i * 2..(i + 1) * 2];
        let (hi, lo) = eft_dot(row, &theta_c);
        assert!(lo.abs() > 1e-12, "row {i} must carry non-zero dot_lo");
        let (s, e) = two_sum(g_z[i], hi);
        z_ref[i] = s + (e + lo);
        z_naive[i] = g_z[i] + eft_dot_value(row, &theta_c);
        assert!(
            (z_eft[i] - z_ref[i]).abs() <= 1e-15,
            "eval_law_eft lost dot_lo on row {i}: got {:.16e} vs {:.16e}",
            z_eft[i],
            z_ref[i]
        );
    }
    assert!(
        (z_naive[0] - z_ref[0]).abs() > 1e-11,
        "naive g_z + eft_dot_value must exhibit 2^-33 lattice truncation"
    );

    // Embed into a bit-exact active-set mpQP (`A * F_z == B_th` and `A * g_z == b` with 0 ULP error):
    // `a0 = [1, 1]`, `a1 = [-1, -1 + 2^-20]`, `H = I_2`, `f = [6, 0]` -> `lam_c ~ [3.2e6, 3.2e6]`.
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![6.0, 0.0],
        f_th: vec![0.0; 4],
        a: vec![1.0, 1.0, -1.0, -1.0 + alpha],
        b: vec![0.0, alpha * g_z[1]],
        b_th: vec![0.0, f11, alpha * f10, (-1.0 + alpha) * f11],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let r_check = 1e-6_f64;
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        b_reg: vec![
            r_check - theta_c[0],
            r_check + theta_c[0],
            r_check - theta_c[1],
            r_check + theta_c[1],
        ],
        cheb_centers: theta_c.to_vec(),
        cheb_radii_norm: vec![r_check],
        region_flags: vec![0],
        active_offsets: vec![0, 2],
        active_indices: vec![0, 1],
        f_z: f_z.clone(),
        g_z: g_z.clone(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // Confirm naive `g_z + eft_dot_value` produces a huge false complementarity violation (`>> 1e-9`),
    // while `verify_region_kkt_and_ball` with true 106-bit `eval_law_eft` passes at `<= 1e-12`!
    let c_raw = [0.0, 0.0];
    let s_raw = [1.0, 1.0];
    let audit = verify_region_kkt_and_ball(
        &raw, &sol, 0, &c_raw, &s_raw, &theta_c, &theta_c, r_check, 1e-9, 1e-9,
    );
    let naive_kkt =
        empqp_core::linalg::verify_kkt_orig(&raw, &theta_c, &z_naive, &audit.lambda_center);
    assert!(
        naive_kkt.comp > 1e-6,
        "expected naive 53-bit truncation comp > 1e-6, got {:.3e}",
        naive_kkt.comp
    );
    assert!(
        audit.passed
            && audit.point_kkt.primal <= 1e-15
            && audit.point_kkt.comp <= 1e-10
            && audit.ball_comp_err <= 1e-10
            && audit.max_err <= 1e-10,
        "106-bit eval_law_eft must certify high-cancel exact law (primal <= 1e-15, max_err <= 1e-10): {audit:?}"
    );

    // Genuine `1e-9` primal law tamper must still be strictly rejected!
    let mut bad_sol = sol;
    bad_sol.g_z[0] += 1e-9;
    let bad_audit = verify_region_kkt_and_ball(
        &raw, &bad_sol, 0, &c_raw, &s_raw, &theta_c, &theta_c, r_check, 1e-9, 1e-9,
    );
    assert!(
        !bad_audit.passed && bad_audit.max_err > 1e-5,
        "genuine 1e-9 primal tamper must be rejected: {bad_audit:?}"
    );
}

#[test]
fn test_f64_to_f32_outward_rounding_extremes() {
    use crate::bvh_overlap::{f64_to_f32_down, f64_to_f32_up};

    // 1) NaN -> maximally conservative [-inf, +inf].
    assert_eq!(f64_to_f32_down(f64::NAN), f32::NEG_INFINITY);
    assert_eq!(f64_to_f32_up(f64::NAN), f32::INFINITY);

    // 2) Infinities, signed zeros, subnormals, extreme magnitudes, and dense ULP neighbors.
    let sub_min = f32::from_bits(1) as f64;
    let f32_max = f32::MAX as f64;
    let f32_min_pos = f32::MIN_POSITIVE as f64;
    let mut vals = vec![
        f64::NEG_INFINITY,
        f64::INFINITY,
        0.0_f64,
        -0.0_f64,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1e-50,
        -1e-50,
        0.5 * sub_min,
        -0.5 * sub_min,
        sub_min,
        -sub_min,
        1.5 * sub_min,
        -1.5 * sub_min,
        f32_min_pos * (1.0 - 1e-9),
        -f32_min_pos * (1.0 - 1e-9),
        f32_min_pos,
        -f32_min_pos,
        f32_min_pos * (1.0 + 1e-9),
        -f32_min_pos * (1.0 + 1e-9),
        f32_max * (1.0 - 1e-7),
        -f32_max * (1.0 - 1e-7),
        f32_max,
        -f32_max,
        f32_max * (1.0 + 1e-7),
        -f32_max * (1.0 + 1e-7),
        f64::MAX,
        -f64::MAX,
        f64::MIN,
    ];
    for &base in &[-1.0_f64, -0.3, -1e-7, 1e-7, 0.3, 1.0, std::f64::consts::PI] {
        for k in -4i32..=4 {
            vals.push(base + (k as f64) * 1e-16);
            vals.push(base + (k as f64) * 1e-8);
        }
    }
    for x in vals {
        let lo = f64_to_f32_down(x);
        let hi = f64_to_f32_up(x);
        assert!(
            (lo as f64) <= x,
            "f64_to_f32_down violated outer bound: x={x:.17e}, lo={lo:.9e}"
        );
        assert!(
            (hi as f64) >= x,
            "f64_to_f32_up violated outer bound: x={x:.17e}, hi={hi:.9e}"
        );
        // Tightness: for finite values in f32 range with non-zero same sign, lo and hi differ by at most 1 ULP.
        if x.is_finite() && x.abs() >= f32_min_pos && x.abs() <= f32_max {
            let diff = lo.to_bits().abs_diff(hi.to_bits());
            assert!(
                diff <= 1,
                "outward rounding not tight (ULP diff={diff}) for x={x:.17e}: lo={lo:.9e}, hi={hi:.9e}"
            );
        }
    }
    // Check specific extreme clamping: f64::MAX down -> f32::MAX, up -> +inf; -f64::MAX down -> -inf, up -> -f32::MAX.
    assert_eq!(f64_to_f32_down(f64::MAX), f32::MAX);
    assert_eq!(f64_to_f32_up(f64::MAX), f32::INFINITY);
    assert_eq!(f64_to_f32_down(-f64::MAX), f32::NEG_INFINITY);
    assert_eq!(f64_to_f32_up(-f64::MAX), -f32::MAX);
}

#[test]
fn test_three_way_bvh_cross_plane_micro_overlap_and_touching() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{VerifyConfig, VerifyReport};

    // Build a 2D strict-convex raw problem and 20 vertical strips in [-1, 1]^2 where strips 9 and 10
    // have radius 5e-6 (`r_thresh = max(1e-7, 1e-2 * 5e-6) = 1e-7`) meeting at the split plane `x = 0.0`.
    let raw = MpqpRaw {
        n: 1,
        m: 1,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0],
        b: vec![1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let dom = RawNormDomain::from_raw(&raw);

    let make_strip_sol = |x_intervals: &[(f64, f64)]| -> (ExplicitSolution, Vec<NormalizedRegion>) {
        let nr = x_intervals.len();
        let mut hs_off = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut centers = Vec::new();
        let mut radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        for (i, &(xlo, xhi)) in x_intervals.iter().enumerate() {
            a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
            b_reg.extend_from_slice(&[-xlo, xhi, 1.0, 1.0]);
            hs_off.push(b_reg.len() as u64);
            centers.push(0.5 * (xlo + xhi));
            centers.push(0.0);
            radii.push((0.5 * (xhi - xlo)).min(1.0));
            f_z.extend_from_slice(&[0.0, 0.0]);
            // Distinct control law per strip so any overlap > r_thresh MUST be reported.
            g_z.push(0.1 * (i as f64));
        }
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: nr,
            region_halfspace_offsets: hs_off,
            a_reg,
            b_reg,
            cheb_centers: centers,
            cheb_radii_norm: radii,
            region_flags: vec![0; nr],
            active_offsets: vec![0; nr + 1],
            active_indices: vec![],
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let regs: Vec<NormalizedRegion> = (0..nr)
            .map(|r| {
                let (ar, br) = sol.region_halfspaces(r);
                NormalizedRegion::build(&dom, ar, br)
            })
            .collect();
        (sol, regs)
    };

    // Base 20 disjoint touching strips with narrow strips 9 = [-1e-5, 0.0] and 10 = [0.0, 1e-5].
    let mut base_iv = Vec::with_capacity(20);
    for i in 0..9usize {
        let lo = -1.0 + (i as f64) * 0.1;
        let hi = if i == 8 {
            -1e-5
        } else {
            -1.0 + ((i + 1) as f64) * 0.1
        };
        base_iv.push((lo, hi));
    }
    base_iv.push((-1e-5, 0.0)); // strip 9 (`r = 5e-6`, `r_thresh = 1e-7`)
    base_iv.push((0.0, 1e-5)); // strip 10 (`r = 5e-6`, `r_thresh = 1e-7`)
    for i in 0..9usize {
        let lo = if i == 0 { 1e-5 } else { 0.1 * (i as f64) };
        let hi = 0.1 * ((i + 1) as f64);
        base_iv.push((lo, hi));
    }

    // A) Exact touching at split plane `b = 0.0`: 0 overlaps and 3-way nodes active + query_point covers all centers.
    let (sol_touch, mut regs_touch) = make_strip_sol(&base_iv);
    let mut rep_touch = VerifyReport::default();
    let bvh_touch = audit_strict_convex_overlaps_mut(
        &raw,
        &sol_touch,
        &dom,
        &mut regs_touch,
        &VerifyConfig::default(),
        4,
        None,
        &mut rep_touch,
    )
    .expect("must return BVH");
    assert!(
        bvh_touch.has_three_way_nodes(),
        "expected 3-way disjoint split nodes on 20-strip partition"
    );
    assert_eq!(
        rep_touch.overlap_errors, 0,
        "exact touching falsely flagged"
    );
    let mut hits = Vec::new();
    for (r, reg) in regs_touch.iter().enumerate() {
        bvh_touch.query_point(reg.cheb_lp.center.as_slice(), 1e-8, &mut hits);
        assert!(hits.contains(&r), "3-way BVH query_point missed region {r}");
    }

    // B) Symmetric micro-overlap across `b = 0.0`: `[-1.2e-7, +1.2e-7]` -> exact `r = 1.2e-7 = r_thresh + 2e-8`.
    let mut iv_sym = base_iv.clone();
    iv_sym[9] = (-1e-5, 1.2e-7);
    iv_sym[10] = (-1.2e-7, 1e-5);
    let (sol_sym, regs_sym) = make_strip_sol(&iv_sym);
    for &th in &[1usize, 4usize] {
        let mut regs = regs_sym.clone();
        let mut rep = VerifyReport::default();
        let _ = audit_strict_convex_overlaps_mut(
            &raw,
            &sol_sym,
            &dom,
            &mut regs,
            &VerifyConfig {
                threads: th,
                ..VerifyConfig::default()
            },
            th,
            None,
            &mut rep,
        );
        assert_eq!(
            rep.overlap_errors, 1,
            "symmetric cross-plane micro-overlap (r = r_thresh + 2e-8) missed on {th}T: {rep:?}"
        );
    }

    // C) Asymmetric micro-overlap where strip 9 enters `S_-` (`hi = +1.5e-8 <= 2e-8`) while strip 10 enters `S_0`
    // (`lo = -2.25e-7 < -2e-8`): intersection `[-2.25e-7, +1.5e-8]` has exact radius `1.2e-7 = r_thresh + 2e-8`!
    let mut iv_asym = base_iv;
    iv_asym[9] = (-1e-5, 1.5e-8);
    iv_asym[10] = (-2.25e-7, 1e-5);
    let (sol_asym, regs_asym) = make_strip_sol(&iv_asym);
    for &th in &[1usize, 4usize] {
        let mut regs = regs_asym.clone();
        let mut rep = VerifyReport::default();
        let _ = audit_strict_convex_overlaps_mut(
            &raw,
            &sol_asym,
            &dom,
            &mut regs,
            &VerifyConfig {
                threads: th,
                ..VerifyConfig::default()
            },
            th,
            None,
            &mut rep,
        );
        assert_eq!(
            rep.overlap_errors, 1,
            "asymmetric (S_-, S_0) micro-overlap (r = r_thresh + 2e-8) missed on {th}T: {rep:?}"
        );
    }
}

#[test]
fn test_oblique_wedge_micro_overlap_zero_fn_fbbt_opt_lambda() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{VerifyConfig, VerifyReport};
    use empqp_core::lp::solve_chebyshev_ball_lp;

    // Two oblique non-antiparallel triangles/wedges in 2D (`u1 · u2 = -cos(40 deg) ≈ -0.766 > -0.99`,
    // bypassing Layer 1a antiparallel and exercising Layer 1b opt-lambda, Layer 2 Point+Center FBBT,
    // and Layer 4 StackDualSimplex64 unperturbed dual!).
    // Each wedge has radius ~5e-6 (`r_thresh = max(1e-7, 1e-2 * 5e-6) = 1e-7`).
    let raw = MpqpRaw {
        n: 1,
        m: 1,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0],
        b: vec![1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let dom = RawNormDomain::from_raw(&raw);

    let ang = 20.0_f64.to_radians();
    let (ca, sa) = (ang.cos(), ang.sin());
    // Symmetric oblique diamond intersection:
    // R0:  ca*x + sa*y <= d,   ca*x - sa*y <= d,  -x <= 4e-5
    // R1: -ca*x + sa*y <= d,  -ca*x - sa*y <= d,   x <= 4e-5
    // For any `d >= 0`, every one of the 4 oblique normals has exact unit 2-norm (`ca^2 + sa^2 = 1`),
    // so the inscribed ball of `R0 ∩ R1` centered at `(0, 0)` has EXACT radius `r* = d`!
    // Note pairwise dot products between R0 and R1 oblique normals are `-ca^2 + sa^2 = -cos(40 deg) = -0.766 > -0.99`
    // and `-ca^2 - sa^2 = -1.0`? Wait: `(ca, sa) · (-ca, -sa) = -1` IS antiparallel!
    // To prevent ANY antiparallel pair (forcing optimal-lambda + FBBT + LP!), tilt R1's normals by +15 deg:
    // R0 oblique normals: `(ca, sa)` and `(ca, -sa)` with RHS `d`
    // R1 oblique normals: `(-cb, sb)` and `(-cb, -sb)` with `b = 35 deg`, RHS `d`
    // Dot products: `-ca*cb ± sa*sb = -cos(55 deg) ≈ -0.574` and `-cos(15 deg) ≈ -0.966 > -0.99` -> ZERO antiparallel pairs!
    // And for all 4 facets `u_i^T (0, 0) + r <= d` with `||u_i||_2 = 1`, exact Chebyshev radius of `R0 ∩ R1` is `r* = d`!
    let ang_b = 35.0_f64.to_radians();
    let (cb, sb) = (ang_b.cos(), ang_b.sin());
    assert!((-ca * cb + sa * sb) > -0.99 && (-ca * cb - sa * sb) > -0.99);

    let run_wedge_case = |d_overlap: f64| -> (f64, usize, usize) {
        let a0 = vec![
            ca, sa, //
            ca, -sa, //
            -1.0, 0.0, // x >= -1.5e-5
            0.0, 1.0, // y <= 1e-4
            0.0, -1.0, // y >= -1e-4
        ];
        let b0 = vec![d_overlap, d_overlap, 1.5e-5, 1e-4, 1e-4];
        let a1 = vec![
            -cb, sb, //
            -cb, -sb, //
            1.0, 0.0, // x <= 1.5e-5
            0.0, 1.0, // y <= 1e-4
            0.0, -1.0, // y >= -1e-4
        ];
        let b1 = vec![d_overlap, d_overlap, 1.5e-5, 1e-4, 1e-4];

        let mut a_comb = a0.clone();
        a_comb.extend_from_slice(&a1);
        let mut b_comb = b0.clone();
        b_comb.extend_from_slice(&b1);
        let exact_cheb = solve_chebyshev_ball_lp(&a_comb, &b_comb, None, b_comb.len(), 2, true);

        let mut a_reg = a0.clone();
        a_reg.extend_from_slice(&a1);
        let mut b_reg = b0.clone();
        b_reg.extend_from_slice(&b1);
        let reg0 = NormalizedRegion::build(&dom, &a0, &b0);
        let reg1 = NormalizedRegion::build(&dom, &a1, &b1);
        let r0 = reg0.cheb_lp.r_lower_64;
        let r1 = reg1.cheb_lp.r_lower_64;
        assert!(
            r0 > 1e-6 && r0 < 1e-5 && r1 > 1e-6 && r1 < 1e-5,
            "expected wedge radii in (1e-6, 1e-5) so r_thresh = 1e-7, got r0={r0:.3e}, r1={r1:.3e}"
        );
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 5, 10],
            a_reg,
            b_reg,
            cheb_centers: vec![
                reg0.cheb_lp.center[0],
                reg0.cheb_lp.center[1],
                reg1.cheb_lp.center[0],
                reg1.cheb_lp.center[1],
            ],
            cheb_radii_norm: vec![r0, r1],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: vec![],
            f_z: vec![0.0, 0.0, 0.0, 0.0],
            g_z: vec![0.0, 1.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut errs = [0usize; 2];
        for (ti, &th) in [1usize, 4usize].iter().enumerate() {
            let mut regs = vec![reg0.clone(), reg1.clone()];
            let mut rep = VerifyReport::default();
            let _ = audit_strict_convex_overlaps_mut(
                &raw,
                &sol,
                &dom,
                &mut regs,
                &VerifyConfig {
                    threads: th,
                    ..VerifyConfig::default()
                },
                th,
                None,
                &mut rep,
            );
            errs[ti] = rep.overlap_errors;
        }
        (exact_cheb.r_lower_64, errs[0], errs[1])
    };

    // Case A: Exact touching apex `r* = 0.0` -> 0 false positives.
    let (_r_zero, e0_1t, e0_4t) = run_wedge_case(0.0);
    assert_eq!((e0_1t, e0_4t), (0, 0), "touching wedge falsely flagged");

    // Case B: Micro-overlap `r* = 1.2e-7 = r_thresh + 2e-8` -> MUST catch on both 1T & 4T (zero false negatives!).
    let (r_over, eo_1t, eo_4t) = run_wedge_case(1.2e-7);
    assert!(
        r_over > 1.15e-7,
        "expected exact intersection radius ~1.2e-7, got {r_over:.3e}"
    );
    assert_eq!(
        (eo_1t, eo_4t),
        (1, 1),
        "oblique wedge micro-overlap (r = r_thresh + 2e-8) was falsely pruned!"
    );

    // Case C: Sub-threshold micro-overlap `r* = 0.8e-7 = r_thresh - 2e-8` -> 0 false positives.
    let (r_under, eu_1t, eu_4t) = run_wedge_case(0.8e-7);
    assert!(r_under < 0.85e-7);
    assert_eq!(
        (eu_1t, eu_4t),
        (0, 0),
        "sub-threshold oblique wedge falsely flagged"
    );
}

#[test]
fn test_dual_tree_1t_vs_4t_bit_exact_multi_micro_overlaps() {
    use crate::{verify_solution_with_config, VerifyConfig};

    // Use the 73-region oblique 36-gon partition (exercises Phase 2 certified slabs + 3-way BVH + LPT Dual-Tree)
    // and inject 6 distinct overlaps across non-contiguous regions to stress out-of-order `push_tagged_reason`
    // under both truncated (`max_fail_reasons = 3`) and full (`max_fail_reasons = 64`) reason caps!
    let (raw, base_sol) = make_oblique_36gon_projection_qp();
    let mut sol = base_sol.clone();
    let mut mutated = 0usize;
    for r in (0..sol.n_regions).step_by(11) {
        if mutated >= 6 {
            break;
        }
        let hs_s = sol.region_halfspace_offsets[r] as usize;
        let hs_e = sol.region_halfspace_offsets[r + 1] as usize;
        if hs_s < hs_e {
            sol.b_reg[hs_s] += 0.12;
            mutated += 1;
        }
    }
    assert_eq!(mutated, 6);

    for &cap in &[3usize, 64usize] {
        let cfg_1t = VerifyConfig {
            threads: 1,
            gap_audit_enabled: false,
            max_fail_reasons: cap,
            ..VerifyConfig::default()
        };
        let cfg_4t = VerifyConfig {
            threads: 4,
            gap_audit_enabled: false,
            max_fail_reasons: cap,
            ..VerifyConfig::default()
        };
        let cfg_8t = VerifyConfig {
            threads: 8,
            gap_audit_enabled: false,
            max_fail_reasons: cap,
            ..VerifyConfig::default()
        };
        let rep_1t = verify_solution_with_config(&raw, &sol, &cfg_1t);
        let rep_4t = verify_solution_with_config(&raw, &sol, &cfg_4t);
        let rep_8t = verify_solution_with_config(&raw, &sol, &cfg_8t);
        assert!(
            rep_1t.overlap_errors >= 6,
            "expected >= 6 injected overlaps, got {}",
            rep_1t.overlap_errors
        );
        assert_eq!(
            rep_1t.fail_reasons.len(),
            rep_1t.fail_reasons.len().min(cap)
        );
        assert_reports_equivalent(&rep_1t, &rep_4t, &format!("dual_tree_cap{cap}_1t_vs_4t"));
        assert_reports_equivalent(&rep_1t, &rep_8t, &format!("dual_tree_cap{cap}_1t_vs_8t"));
    }
}

#[test]
fn test_pf32_with_fixed_dim_overlap_caught() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{VerifyConfig, VerifyReport};

    // p = 33, pf = 32 with 1 fixed dim `thmin[32] = thmax[32] = 0.0`.
    // `OverlapBvh::build` must project onto the 32 free dimensions rather than pruning overlapping
    // pairs via the zero-width fixed dimension.
    let p = 33usize;
    let pf = 32usize;
    let mut thmin = vec![-1.0f64; p];
    let mut thmax = vec![1.0f64; p];
    thmin[pf] = 0.0;
    thmax[pf] = 0.0;
    let mut f_th = vec![0.0f64; p];
    f_th[0] = -1.0;

    let raw = MpqpRaw {
        n: 1,
        m: 1,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th,
        a: vec![1.0],
        b: vec![100.0],
        b_th: vec![0.0; p],
        thmin,
        thmax,
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let dom = RawNormDomain::from_raw(&raw);
    assert_eq!(dom.free_dims.len(), pf);

    // Two identical overlapping regions R0 = R1 = [-1, 1]^32 x {0} with distinct control laws z = 0 vs z = 10.
    let mut a_reg = Vec::with_capacity(2 * 2 * pf * p);
    let mut b_reg = Vec::with_capacity(2 * 2 * pf);
    let mut hs_off = vec![0u64];
    for _ in 0..2 {
        for j in 0..pf {
            for sgn in [1.0f64, -1.0f64] {
                for k in 0..p {
                    a_reg.push(if k == j { sgn } else { 0.0 });
                }
                b_reg.push(1.0);
            }
        }
        hs_off.push(b_reg.len() as u64);
    }

    let mut theta_scale = vec![1.0f64; p];
    theta_scale[pf] = 0.0;
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0; p],
        theta_scale,
        n_regions: 2,
        region_halfspace_offsets: hs_off,
        a_reg,
        b_reg,
        cheb_centers: vec![0.0; 2 * p],
        cheb_radii_norm: vec![1.0, 1.0],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![0.0; 2 * p],
        g_z: vec![0.0, 10.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let base_regs: Vec<NormalizedRegion> = (0..2)
        .map(|r| {
            let (ar, br) = sol.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();

    for &th in &[1usize, 4usize] {
        let mut regs = base_regs.clone();
        let mut rep = VerifyReport::default();
        let bvh = audit_strict_convex_overlaps_mut(
            &raw,
            &sol,
            &dom,
            &mut regs,
            &VerifyConfig {
                threads: th,
                ..VerifyConfig::default()
            },
            th,
            None,
            &mut rep,
        )
        .expect("must return BVH");
        assert!(
            rep.overlap_errors >= 1,
            "pf=32 with fixed dim overlap was missed on {th}T: {rep:?}"
        );
        let mut hits = Vec::new();
        bvh.query_point(&vec![0.0; p], 1e-8, &mut hits);
        assert!(hits.contains(&0) && hits.contains(&1));
    }
}

#[test]
fn test_shifted_box_high_cancel_diff_law_overlap_caught() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{normalized_law_diff_with_scale, NormalizedRegion, RawNormDomain};
    use crate::{VerifyConfig, VerifyReport};

    // Shifted box Theta = [999, 1001]^2 where z1(theta) = 1000*(theta_0 - 1000) and
    // z2(theta) = 1000*(theta_0 - 1000) + 0.01: |z1 - z2| = 0.01 on Theta while |g_z| ~ 1e6.
    // Layer 3 must scale `overlap_law_tol` by actual domain law magnitude rather than raw `|g_z| = 1e6`.
    let raw = MpqpRaw {
        n: 1,
        m: 1,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0],
        b: vec![2000.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![999.0, 999.0],
        thmax: vec![1001.0, 1001.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let dom = RawNormDomain::from_raw(&raw);

    let f1 = [1000.0, 0.0];
    let g1 = [-1_000_000.0];
    let f2 = [1000.0, 0.0];
    let g2 = [-1_000_000.0 + 0.01];
    let (law_diff, z_scale) = normalized_law_diff_with_scale(&f1, &g1, &f2, &g2, &dom, 1);
    assert!(
        (law_diff - 0.01).abs() < 1e-8,
        "unexpected law_diff={law_diff:.6e}"
    );
    assert!(
        (z_scale - 1.0).abs() < 1e-8,
        "z_center_scale must be translation-invariant (~1.0), got {z_scale:.6e}"
    );

    let a_box = [-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0];
    let b_box = [-999.0, 1001.0, -999.0, 1001.0];
    let mut a_reg = Vec::with_capacity(16);
    let mut b_reg = Vec::with_capacity(8);
    for _ in 0..2 {
        a_reg.extend_from_slice(&a_box);
        b_reg.extend_from_slice(&b_box);
    }

    let sol_diff = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![1000.0, 1000.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg,
        b_reg,
        cheb_centers: vec![1000.0, 1000.0, 1000.0, 1000.0],
        cheb_radii_norm: vec![1.0, 1.0],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![f1[0], f1[1], f2[0], f2[1]],
        g_z: vec![g1[0], g2[0]],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let base_regs: Vec<NormalizedRegion> = (0..2)
        .map(|r| {
            let (ar, br) = sol_diff.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();

    for &th in &[1usize, 4usize] {
        let mut regs = base_regs.clone();
        let mut rep = VerifyReport::default();
        let _ = audit_strict_convex_overlaps_mut(
            &raw,
            &sol_diff,
            &dom,
            &mut regs,
            &VerifyConfig {
                threads: th,
                ..VerifyConfig::default()
            },
            th,
            None,
            &mut rep,
        );
        assert!(
            rep.overlap_errors >= 1,
            "shifted-box high-cancellation overlap missed on {th}T: {rep:?}"
        );
    }

    // Control: truly identical shifted laws must still produce 0 overlap errors.
    let mut sol_same = sol_diff;
    sol_same.g_z[1] = g1[0];
    let mut regs_same = base_regs;
    let mut rep_same = VerifyReport::default();
    let _ = audit_strict_convex_overlaps_mut(
        &raw,
        &sol_same,
        &dom,
        &mut regs_same,
        &VerifyConfig::default(),
        1,
        None,
        &mut rep_same,
    );
    assert_eq!(rep_same.overlap_errors, 0);
}

#[test]
fn test_stack_dual_simplex32_tiled_and_inf_nan_parity() {
    use empqp_core::lp_stack::{DualSimplex32Out, StackDualSimplex32, STACK_LP_MAX_D};

    let mut lp = StackDualSimplex32::new();
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    // 1) Tiled Chebyshev solve (`IS_CHEB = true`) across all 4 tile counts: TILES = 1, 2, 3, 4.
    // Single unit cut `(x0 + x1) / sqrt(2) <= 0` on `[-1, 1]^pf` has exact r* = 2 - sqrt(2).
    let r_exact = 2.0 - std::f64::consts::SQRT_2;
    for &pf in &[4usize, 7, 15, 20, 23, 30, 31] {
        for j in 0..pf {
            lp.a_cols[j].0[0] = if j < 2 { inv_s2 as f32 } else { 0.0 };
        }
        lp.b_col.0[0] = 0.0;
        let lo = vec![-1.0f64; pf];
        let hi = vec![1.0f64; pf];
        let out = lp.solve_cheb_box_preloaded_f32(1, pf, &lo, &hi, -1.0, 64);
        assert_eq!(out, DualSimplex32Out::Optimal, "cheb pf={pf} failed");
        assert!(
            ((lp.x[pf] as f64) - r_exact).abs() < 1e-4,
            "cheb pf={pf}: got r={}, expected {r_exact}",
            lp.x[pf]
        );
    }

    // 2) Tiled directional solve (`IS_CHEB = false`) across TILES = 1, 2, 3, 4 (up to d = 32).
    for &d in &[6usize, 8, 12, 16, 20, 24, 31, 32] {
        let has_cut = d <= 31;
        let box_base = usize::from(has_cut);
        let m_lp = box_base + 2 * d;
        let mut lp_a = vec![0.0f64; m_lp * d];
        let mut lp_b = vec![0.0f64; m_lp];
        if has_cut {
            lp_a[0] = 1.0;
            lp_a[1] = 1.0;
            lp_b[0] = 0.5;
        }
        for k in 0..d {
            let r_hi = box_base + 2 * k;
            let r_lo = r_hi + 1;
            lp_a[r_hi * d + k] = 1.0;
            lp_b[r_hi] = 1.0;
            lp_a[r_lo * d + k] = -1.0;
            lp_b[r_lo] = 1.0;
        }
        let mut dir = vec![0.0f64; d];
        dir[0] = 1.0;
        dir[1] = 1.0;
        lp.load_dir_problem(&lp_a, &lp_b, m_lp, d);
        let mut y_out = [0.0f64; STACK_LP_MAX_D];
        let obj = lp
            .solve_dir_box_f32(box_base, &dir, 64, &mut y_out)
            .unwrap_or_else(|| panic!("dir d={d} failed"));
        let expected = if has_cut { 0.5 } else { 2.0 };
        assert!(
            (obj - expected).abs() < 1e-4,
            "dir d={d}: got obj={obj}, expected {expected}"
        );
    }

    // 3) NaN in active row MUST return `DualSimplex32Out::Failed` (never `Optimal`).
    for &pf in &[4usize, 12, 20] {
        for j in 0..pf {
            lp.a_cols[j].0[0] = if j == 0 { f32::NAN } else { 0.0 };
        }
        lp.b_col.0[0] = 0.0;
        let lo = vec![-1.0f64; pf];
        let hi = vec![1.0f64; pf];
        let out = lp.solve_cheb_box_preloaded_f32(1, pf, &lo, &hi, -1.0, 32);
        assert_eq!(
            out,
            DualSimplex32Out::Failed,
            "NaN row did not fail at pf={pf}"
        );
    }
}

#[test]
fn test_farkas_cut_full_cache_256_and_dedup_separates_infeasible_hole() {
    use std::sync::OnceLock;

    use crate::bvh_overlap::OverlapBvh;
    use crate::gap_audit::{CachedFarkasCut, GapAuditCaches, GapProblemMeta, GapWorkerAcc};
    use crate::gap_witness::{audit_uncovered_witness, try_push_separating_farkas_cut};
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig};
    use empqp_online::{OnlineSolver, OnlineWorkspace};

    // 2D strict-convex mpQP: min 0.5 z^2  s.t.  -z <= 0, z <= 0.5 - theta_0  on [-1, 1]^2.
    // Feasible domain is theta_0 <= 0.5; exact unit Farkas cut is [1, 0]^T theta <= 0.5.
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0, 0.0],
        a: vec![-1.0, 1.0],
        b: vec![0.0, 0.5],
        b_th: vec![0.0, 0.0, -1.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let make_sol = |right_x: f64| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: 1e-6,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        b_reg: vec![1.0, right_x, 1.0, 1.0],
        cheb_centers: vec![0.5 * (-1.0 + right_x), 0.0],
        cheb_radii_norm: vec![0.5 * (right_x + 1.0)],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0, 0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let r_cut = 1e-6;
    let dom = RawNormDomain::from_raw(&raw);
    let meta = GapProblemMeta::from_raw(&raw);
    let solver_cell: OnceLock<Result<OnlineSolver, String>> = OnceLock::new();

    // Emitted R_0 = [-1, 0.5 - 1e-7] x [-1, 1]: leaves a legal < r_cut feasible sliver [0.5 - 1e-7, 0.5]
    // adjacent to infeasible [0.5, 1.0]. Step A's full CR center (-0.25, 0) is covered by R_0 so Step B
    // runs and places its hole center at ~[0.75, 0] (infeasible), requiring the Farkas cut theta_0 <= 0.5!
    let sol_sliver = make_sol(0.5 - 1e-7);
    let regs_sliver: Vec<NormalizedRegion> = (0..sol_sliver.n_regions)
        .map(|r| {
            let (ar, br) = sol_sliver.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();
    let bvh_sliver = OverlapBvh::build(&dom, &regs_sliver);

    // Case 1: Worker `farkas_cuts` cache is ALREADY full at 256 remote cuts.
    let mut caches_full = GapAuditCaches::new(&meta);
    for k in 0..256usize {
        let ang = (k as f64) * 0.02;
        assert!(caches_full.try_cache_farkas_cut(&CachedFarkasCut {
            unit_a: vec![ang.cos(), ang.sin()],
            unit_b: 2.0,
        }));
    }
    assert_eq!(caches_full.farkas_cuts.len(), 256);

    let mut ws = OnlineWorkspace::default();
    let mut bvh_hits = Vec::new();
    let mut acc_full = GapWorkerAcc::default();
    let _ = audit_uncovered_witness(
        &raw,
        &dom,
        &regs_sliver,
        &bvh_sliver,
        &mut bvh_hits,
        &solver_cell,
        &mut ws,
        &mut caches_full,
        None,
        true,
        &[0.5 - 0.5e-7, 0.0],
        (0, 0),
        r_cut,
        1e-9,
        None,
        None,
        64,
        &mut acc_full,
    );
    assert_eq!(
        acc_full.acc.unresolved_gaps, 0,
        "full 256-cut Farkas cache must still certify & slice infeasible hole center: {:?}",
        acc_full.acc.tagged_reasons
    );
    assert!(
        acc_full.witnesses.is_empty(),
        "sub-cutoff sliver should have 0 gaps, got {}",
        acc_full.witnesses.len()
    );
    assert_eq!(
        caches_full.farkas_cuts.len(),
        256,
        "worker Farkas cache must remain strictly bounded at 256"
    );

    // Case 2: Worker `farkas_cuts` cache contains a slightly tilted cut (`alpha = 3e-4 rad`,
    // `dot > 1 - 1e-7`, `|db| <= 1e-7`) that triggers `try_cache_farkas_cut` deduplication against
    // the exact cut `[1, 0], 0.5`, yet still leaves an infeasible `~3e-4` wedge near `theta_1 = -1`.
    let alpha = 3e-4_f64;
    let mut caches_dedup = GapAuditCaches::new(&meta);
    assert!(caches_dedup.try_cache_farkas_cut(&CachedFarkasCut {
        unit_a: vec![alpha.cos(), alpha.sin()],
        unit_b: 0.5 + 5e-8,
    }));
    // Confirm the exact cut IS deduplicated by the cache:
    assert!(!caches_dedup.try_cache_farkas_cut(&CachedFarkasCut {
        unit_a: vec![1.0, 0.0],
        unit_b: 0.5,
    }));
    let mut acc_dedup = GapWorkerAcc::default();
    let _ = audit_uncovered_witness(
        &raw,
        &dom,
        &regs_sliver,
        &bvh_sliver,
        &mut bvh_hits,
        &solver_cell,
        &mut ws,
        &mut caches_dedup,
        None,
        true,
        &[0.5 - 0.5e-7, -0.9],
        (0, 0),
        r_cut,
        1e-9,
        None,
        None,
        64,
        &mut acc_dedup,
    );
    assert_eq!(
        acc_dedup.acc.unresolved_gaps, 0,
        "deduplicated near-parallel Farkas cut must still slice infeasible hole center: {:?}",
        acc_dedup.acc.tagged_reasons
    );
    assert!(
        acc_dedup.witnesses.is_empty(),
        "dedup case should certify 0 gaps, got {}",
        acc_dedup.witnesses.len()
    );
    assert_eq!(caches_dedup.farkas_cuts.len(), 1);

    // Case 3 (Zero-trust negative test): With full 256-cut cache AND a genuine `>= r_cut` uncovered
    // feasible strip `[0.5 - 5e-6, 0.5]` (r = 2.5e-6 >= 1e-6), slicing off infeasible `[0.5, 1.0]`
    // MUST still leave and certify the true uncovered feasible gap!
    let sol_gap = make_sol(0.5 - 5e-6);
    let regs_gap: Vec<NormalizedRegion> = (0..sol_gap.n_regions)
        .map(|r| {
            let (ar, br) = sol_gap.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();
    let bvh_gap = OverlapBvh::build(&dom, &regs_gap);
    let mut acc_gap = GapWorkerAcc::default();
    let _ = audit_uncovered_witness(
        &raw,
        &dom,
        &regs_gap,
        &bvh_gap,
        &mut bvh_hits,
        &solver_cell,
        &mut ws,
        &mut caches_full,
        None,
        true,
        &[0.5 - 2.5e-6, 0.0],
        (0, 0),
        r_cut,
        1e-9,
        None,
        None,
        64,
        &mut acc_gap,
    );
    assert_eq!(acc_gap.acc.unresolved_gaps, 0);
    assert!(
        acc_gap.witnesses.iter().any(|w| w.is_true_gap),
        "zero-trust check failed: genuine feasible gap adjacent to infeasible region was missed!"
    );

    // Case 4 (Zero-trust strict-separation & duplicate-cut loop guard):
    let (mut ha, mut hb, mut hn, mut la, mut lb) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let exact_cut = CachedFarkasCut {
        unit_a: vec![1.0, 0.0],
        unit_b: 0.5,
    };
    // Must reject non-separating cut (point 0.4 <= 0.5 is NOT strictly separated):
    assert!(!try_push_separating_farkas_cut(
        &dom,
        &exact_cut,
        &[0.4, 0.0],
        &mut ha,
        &mut hb,
        &mut hn,
        &mut la,
        &mut lb
    ));
    // Must accept strictly separating cut (point 0.75 > 0.5):
    assert!(try_push_separating_farkas_cut(
        &dom,
        &exact_cut,
        &[0.75, 0.0],
        &mut ha,
        &mut hb,
        &mut hn,
        &mut la,
        &mut lb
    ));
    // Must reject exact duplicate cut already present in hole LP (prevents infinite split loop):
    assert!(!try_push_separating_farkas_cut(
        &dom,
        &exact_cut,
        &[0.75, 0.0],
        &mut ha,
        &mut hb,
        &mut hn,
        &mut la,
        &mut lb
    ));

    // Case 5 (End-to-end verification): `sol_sliver` certifies `gaps=0, unres=0, passed=true`.
    let rep = verify_solution_with_config(
        &raw,
        &sol_sliver,
        &VerifyConfig {
            threads: 1,
            ..VerifyConfig::default()
        },
    );
    assert!(
        rep.passed && rep.true_gaps == 0 && rep.unresolved_gaps == 0,
        "end-to-end verification failed: {rep:?}"
    );
}

#[test]
fn test_gap_witness_box_redundancy_and_fail_closed() {
    use crate::gap_witness::eval_hrep_row_slack_err;

    let box_diam = 2.0 * (4.0_f64).sqrt() + 1.0; // p_eff = 4 => box_diam = 5.0

    // 1. Strictly redundant zero-slope noise row (`nrm = 1e-13`, `s_hrep = 1.0`, `s_dir = 1.0 + 1e-12`):
    //    both slacks strictly exceed `box_diam * nrm = 5e-13` and agree within `1e-10 * (1 + |s_dir|)`.
    //    Must skip dividing by `nrm` (no `10x` noise amplification) and return `0.0`.
    let err_red = eval_hrep_row_slack_err(1.0, 1.0 + 1e-12, 1e-13, box_diam);
    assert_eq!(err_red, 0.0, "strictly box-redundant row must return 0.0");

    // 2. Non-redundant tight row (`s_hrep = 0.0`, `s_dir = 1e-12`, `nrm = 1e-13`):
    //    MUST NOT skip; returns `|s_hrep - s_dir| / nrm = 10.0 >> 1e-10` (fail closed!).
    let err_tight = eval_hrep_row_slack_err(0.0, 1e-12, 1e-13, box_diam);
    assert!(
        err_tight > 1.0,
        "non-redundant tight row must fail closed, got {err_tight}"
    );

    // 3. Redundant slacks that disagree by `1e-6 > 1e-10 * (1 + |s_dir|)` must NOT skip!
    let err_disagree = eval_hrep_row_slack_err(1.0, 1.0 + 1e-6, 1e-13, box_diam);
    assert!(
        err_disagree > 1e6,
        "disagreeing redundant slacks must not be masked, got {err_disagree}"
    );

    // 4. Non-finite `nrm`, `s_hrep`, or `s_dir` MUST fail closed to `+inf`.
    assert!(!eval_hrep_row_slack_err(1.0, 1.0, f64::NAN, box_diam).is_finite());
    assert!(!eval_hrep_row_slack_err(1.0, 1.0, f64::INFINITY, box_diam).is_finite());
    assert!(!eval_hrep_row_slack_err(f64::NAN, 1.0, 1.0, box_diam).is_finite());
    assert!(!eval_hrep_row_slack_err(1.0, f64::NEG_INFINITY, 1.0, box_diam).is_finite());

    // 5. Degenerate `nrm <= 1e-14` with mismatch `> 1e-10 * (1 + |s_dir|)` fails closed to `+inf`.
    assert!(!eval_hrep_row_slack_err(0.0, 1e-8, 1e-16, box_diam).is_finite());
}

#[test]
fn test_verify_extreme_max_time_secs_does_not_panic() {
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        n_eq: 0,
        k_th: 0,
        flags: 0,
        h: vec![2.0],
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
    let sol = empqp_offline::solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    let cfg = crate::VerifyConfig {
        max_time_secs: Some(1e20),
        ..crate::VerifyConfig::default()
    };
    let rep = crate::verify_solution_with_config(&raw, &sol, &cfg);
    assert!(
        rep.passed,
        "verify with max_time_secs=1e20 should pass without panicking: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_verify_rejects_forged_zero_region_solved_and_malformed_csr() {
    // 1. Off-center feasible problem: feasible ONLY on theta in [-2.0, -0.5] (center 0.0 is INFEASIBLE!).
    //    `z0 <= -0.5 - theta` and `-z0 <= 0.0` (so `0 <= z0 <= -0.5 - theta` => feasible iff `theta <= -0.5`).
    let raw_off_center = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        n_eq: 0,
        k_th: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![0.0],
        a: vec![1.0, -1.0],
        b: vec![-0.5, 0.0],
        b_th: vec![-1.0, 0.0],
        thmin: vec![-2.0],
        thmax: vec![2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let forged_empty = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![2.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // Even with off-center feasible subset, default verify MUST NOT false-PASS!
    let rep_default = crate::verify_solution(&raw_off_center, &forged_empty);
    assert!(
        !rep_default.passed,
        "forged 0-region Solved solution with off-center feasible region must NOT pass"
    );
    assert!(rep_default.true_gaps >= 1);

    // Even with gap_audit disabled, 0-region Solved solution MUST NOT false-PASS!
    let cfg_no_gap = crate::VerifyConfig {
        gap_audit_enabled: false,
        ..crate::VerifyConfig::default()
    };
    let rep_no_gap =
        crate::verify_solution_with_config(&raw_off_center, &forged_empty, &cfg_no_gap);
    assert!(
        !rep_no_gap.passed,
        "forged 0-region Solved solution with gap_audit_enabled=false must NOT pass"
    );
    assert!(rep_no_gap.unresolved_gaps >= 1);

    // 2. Malformed CSR offsets (non-zero start, inverted offsets, NaN payload) fail structurally with 0 panics.
    let mut sol_ok = empqp_offline::solve_explicit(&raw_off_center);
    assert_eq!(sol_ok.status, SolveStatus::Solved);
    assert!(sol_ok.n_regions >= 1);

    let mut bad_hs = sol_ok.clone();
    bad_hs.region_halfspace_offsets[0] = 5;
    let rep_hs = crate::verify_solution(&raw_off_center, &bad_hs);
    assert!(!rep_hs.passed && rep_hs.structural_errors >= 1);

    let mut bad_act = sol_ok.clone();
    bad_act.active_offsets[0] = 3;
    let rep_act = crate::verify_solution(&raw_off_center, &bad_act);
    assert!(!rep_act.passed && rep_act.structural_errors >= 1);

    sol_ok.f_z[0] = f64::NAN;
    let rep_nan = crate::verify_solution(&raw_off_center, &sol_ok);
    assert!(!rep_nan.passed && rep_nan.structural_errors >= 1);

    // 3. Overflow-safe CSR length check when n_regions == usize::MAX (must fail structurally, never panic).
    let mut bad_max = sol_ok.clone();
    bad_max.n_regions = usize::MAX;
    bad_max.aux = Some(empqp_core::types::ExplicitAuxData {
        has_duals: true,
        dual_offsets: vec![0],
        ..empqp_core::types::ExplicitAuxData::default()
    });
    let rep_max = crate::verify_solution(&raw_off_center, &bad_max);
    assert!(!rep_max.passed && rep_max.structural_errors >= 3);
}

#[test]
fn test_verify_zero_region_exact_geometry_thin_multiregion_and_corner_feasible() {
    // (a) Legal 1D thin multi-region partition:
    //     min_{z in [-0.1, 0.1]} z^2 - 2*theta*z  over theta in [-1, 1], with r_cut = 0.5.
    //     The 3 exact critical regions are [-1.0, -0.1] (r=0.45), [-0.1, 0.1] (r=0.10),
    //     and [0.1, 1.0] (r=0.45) -- every region has radius < 0.5, so a Solved 0-region
    //     solution MUST pass exact geometric verification with zero false positives.
    let raw_thin = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        n_eq: 0,
        k_th: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![1.0, -1.0],
        b: vec![0.1, 0.1],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let make_empty_sol = |m: usize, min_norm_radius: f64| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m,
        p: 1,
        min_norm_radius,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let sol_thin_legal = make_empty_sol(2, 0.5);
    let rep_thin = crate::verify_solution(&raw_thin, &sol_thin_legal);
    assert!(
        rep_thin.passed && rep_thin.true_gaps == 0 && rep_thin.unresolved_gaps == 0,
        "legal 0-region thin multi-region solution (radii 0.45, 0.10, 0.45 < 0.5) must PASS: {:?}",
        rep_thin.fail_reasons
    );

    // Control: when r_cut = 0.40, [-1.0, -0.1] and [0.1, 1.0] have r = 0.45 >= 0.40 even though
    // the center CR [-0.1, 0.1] is thin (r = 0.10 < 0.40). Exact splitting MUST catch the gap!
    let sol_thin_forged = make_empty_sol(2, 0.40);
    let rep_thin_forged = crate::verify_solution(&raw_thin, &sol_thin_forged);
    assert!(
        !rep_thin_forged.passed && rep_thin_forged.true_gaps >= 1,
        "forged 0-region solution with large off-center regions (r=0.45 >= 0.40) behind thin center must FAIL: {rep_thin_forged:?}"
    );

    // (b) Off-center feasible corner missed by 32-point base-2 Halton probes (max probe = 0.9375):
    //     theta in [-1, 1], z in [0, 1], z <= theta - shift  for shift in {0.90, 0.95}.
    //     Feasible only on [shift, 1.0] with exact Chebyshev radius r = (1 - shift) / 2 >> R_MIN.
    for &shift in &[0.90_f64, 0.95_f64] {
        let raw_corner = MpqpRaw {
            n: 1,
            m: 3,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![-1.0, 1.0, 1.0],
            b: vec![0.0, 1.0, -shift],
            b_th: vec![0.0, 0.0, 1.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_corner_forged = make_empty_sol(3, R_MIN);
        let rep_corner = crate::verify_solution(&raw_corner, &sol_corner_forged);
        assert!(
            !rep_corner.passed && rep_corner.true_gaps >= 1,
            "forged 0-region solution with off-center feasible interval [{shift}, 1.0] must FAIL with true_gaps >= 1: {rep_corner:?}"
        );
    }
}

#[test]
fn test_dual_clash_1e230_row_norm_ratio_verifies_and_catches_tamper() {
    // Regression for extreme 1e230 row-norm ratio across equality constraints:
    // Equality rows scaled at `1e+115` and `1e-115` (`1e230` row-norm ratio) alongside an O(1)
    // active inequality: column-first overflow/underflow-safe equilibration in `EquilibratedAtSolver`
    // must verify the exact analytical law to `<= 1e-12` while still rejecting tampered laws.
    // Problem: min 0.5 ||z||^2 + f_th(theta)^T z
    //   eq 0: 1e+115 * z_0 = 0        => z_0 = 0, lam_0 = -f_th_0(theta) * 1e-115
    //   eq 1: 1e-115 * z_1 = 0        => z_1 = 0, lam_1 = -f_th_1(theta) * 1e+115
    //   ineq 2: z_2 <= 0              (active since f_2 = -2 - 0.5*theta_0 < 0 => z_2 = 0, lam_2 = 2 + 0.5*theta_0 > 0)
    //   z_3 free                      => z_3 = -0.5 * theta_1
    let raw = MpqpRaw {
        n: 4,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
        f: vec![1.0, -1.0, -2.0, 0.0],
        f_th: vec![
            0.25, -0.5, // z_0
            -0.5, 0.25, // z_1
            -0.5, 0.0, // z_2
            0.0, 0.5, // z_3
        ],
        a: vec![
            1e115, 1e115, 0.0, 0.0, // eq 0 (huge row; shares z_0, z_1 with eq 1!)
            1e-115, -1e-115, 0.0, 0.0, // eq 1 (tiny row; 1e230 ratio on shared columns!)
            0.0, 0.0, 1.0, 0.0, // ineq 2 (O(1) active row)
        ],
        b: vec![0.0, 0.0, 0.0],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 4,
        m: 3,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0, 1.0, 1.0, 1.0],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 1],
        active_indices: vec![2],
        f_z: vec![
            0.0, 0.0, // z_0 = 0
            0.0, 0.0, // z_1 = 0
            0.0, 0.0, // z_2 = 0
            0.0, -0.5, // z_3 = -0.5 * theta_1
        ],
        g_z: vec![0.0, 0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let rep = crate::verify_solution(&raw, &sol);
    assert!(
        rep.passed
            && rep.status == VerifyStatus::Pass
            && rep.kkt_failures == 0
            && rep.max_kkt_err <= 1e-12,
        "1e230 dual-clash exact law must PASS with <= 1e-12 KKT error: {rep:?}"
    );

    // Soundness control: tampering z_3's constant term by 1e-5 MUST still fail KKT!
    let mut bad_sol = sol;
    bad_sol.g_z[3] += 1e-5;
    let bad_rep = crate::verify_solution(&raw, &bad_sol);
    assert!(
        !bad_rep.passed && bad_rep.status == VerifyStatus::FailedKkt && bad_rep.kkt_failures == 1,
        "tampered 1e230 dual-clash law must strictly fail KKT: {bad_rep:?}"
    );
}

#[test]
fn test_fast_gram_kkt_and_certified_dot_catches_subtle_tamper() {
    use crate::kkt::{verify_region_kkt_and_ball_with_scratch, Stage23Scratch, VerifyRawPrecomp};

    // High-cancellation strict-convex QP (`H = I_2`, `f = [0, 0]`, `z_0 <= 1e8 + theta_0`,
    // `z_0 >= 1e8 + theta_0 - 1e-4`, active upper bound `z_0 = 1e8 + theta_0`, `z_1 = -theta_1`):
    // exercises CSR precomp + Gram-Cholesky fast path + error-bounded `fmadd` -> 106-bit EFT escalation.
    let big = 1.0e8_f64;
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-(big + 2.0), 0.0],
        f_th: vec![-1.0, 0.0, 0.0, 1.0],
        a: vec![1.0, 0.0, -1.0, 0.0],
        b: vec![big, -(big - 1.0)],
        b_th: vec![1.0, 0.0, -1.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0, 1.0, 1.0, 1.0],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 1],
        active_indices: vec![0],
        f_z: vec![1.0, 0.0, 0.0, -1.0],
        g_z: vec![big, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let pre = VerifyRawPrecomp::from_raw(&raw, &[1.0, 1.0]);
    let mut sc = Stage23Scratch::new(raw.n, raw.m, raw.p, 0);
    let mut out = crate::kkt::RegionKktAudit::empty_with_cap(raw.n, raw.m, raw.p);
    let th = [0.0, 0.0];
    verify_region_kkt_and_ball_with_scratch(
        &raw,
        &pre,
        &sol,
        0,
        &[0.0, 0.0],
        &[1.0, 1.0],
        &th,
        &th,
        1.0,
        1e-9,
        1e-9,
        true,
        true,
        &mut sc,
        &mut out,
    );
    assert!(
        out.passed && out.max_err <= 1e-12,
        "exact high-cancel law must pass fast Gram-Cholesky + EFT path: {out:?}"
    );

    // Subtle `5e-9 * big` primal violation and `5e-9` stationarity tamper on `z_1` MUST both fail!
    let mut bad_p = sol.clone();
    bad_p.g_z[0] += 5.0e-9 * big;
    let rep_p = crate::verify_solution(&raw, &bad_p);
    assert!(
        !rep_p.passed && rep_p.status == VerifyStatus::FailedKkt,
        "high-cancel primal tamper must fail KKT: {rep_p:?}"
    );

    let mut bad_s = sol;
    bad_s.f_z[3] += 5.0e-9 * big;
    let rep_s = crate::verify_solution(&raw, &bad_s);
    assert!(
        !rep_s.passed && rep_s.status == VerifyStatus::FailedKkt,
        "ball stationarity tamper must fail KKT: {rep_s:?}"
    );
}

#[test]
fn test_aabb_slack_filter_catches_missing_facet_hrep_mismatch() {
    use crate::{verify_solution_with_config, VerifyConfig};

    // Take an exact 4D 81-region partition and strip one genuine non-box separating facet from
    // an interior region while keeping its Chebyshev center inside: certified-AABB slack pre-filter
    // in `audit_region_hrep_and_interior_with_scratch` must NEVER skip catching this `HrepMismatch`.
    let (raw, mut sol) = make_4d_box_81_regions_qp();
    let target_r = (0..sol.n_regions)
        .find(|&r| {
            let (a, b) = sol.region_halfspaces(r);
            b.len() >= 5 && a.len() == b.len() * raw.p
        })
        .expect("expected region with >= 5 facets");
    let s0 = sol.region_halfspace_offsets[target_r] as usize;
    let s1 = sol.region_halfspace_offsets[target_r + 1] as usize;
    // Drop a non-redundant interior facet (pick first facet with `b_reg[i] < 0.99`).
    let drop_i = (s0..s1).find(|&i| sol.b_reg[i].abs() < 0.99).unwrap_or(s0);
    sol.a_reg.drain(drop_i * raw.p..(drop_i + 1) * raw.p);
    sol.b_reg.remove(drop_i);
    for off in &mut sol.region_halfspace_offsets[(target_r + 1)..] {
        *off -= 1;
    }

    let rep_1t = verify_solution_with_config(
        &raw,
        &sol,
        &VerifyConfig {
            threads: 1,
            ..VerifyConfig::default()
        },
    );
    let rep_4t = verify_solution_with_config(
        &raw,
        &sol,
        &VerifyConfig {
            threads: 4,
            ..VerifyConfig::default()
        },
    );
    assert!(
        !rep_1t.passed && (rep_1t.hrep_mismatches >= 1 || rep_1t.overlap_errors >= 1),
        "stripped interior facet must be caught on 1T: {rep_1t:?}"
    );
    assert_reports_equivalent(&rep_1t, &rep_4t, "aabb_slack_filter_missing_facet_1t_vs_4t");
}

#[test]
fn test_implicit_box_fast_lp32_highdim_pf25_micro_overlap_caught() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{VerifyConfig, VerifyReport};

    // High-dimensional `pf = 25` (`m_lp = 2*q_nonbox + 50 > 64`) stress test directly exercising
    // `FastChebSimplex32` implicit-box pricing (`n_active <= 128`), axis-aligned row absorption
    // in `slab_cert.rs`, and redundant axis stripping in `OverlapHrepArena::build`.
    let p = 25usize;
    let raw = MpqpRaw {
        n: 1,
        m: 0,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![0.0; p],
        a: Vec::new(),
        b: Vec::new(),
        b_th: Vec::new(),
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let dom = RawNormDomain::from_raw(&raw);
    let build_box_plus_oblique = |u_oblique: &[f64], b_oblique: f64, extra_oblique: usize| {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for j in 0..p {
            let mut r_hi = vec![0.0; p];
            r_hi[j] = 1.0;
            a.extend_from_slice(&r_hi);
            b.push(1.0);
            let mut r_lo = vec![0.0; p];
            r_lo[j] = -1.0;
            a.extend_from_slice(&r_lo);
            b.push(1.0);
        }
        // Add `extra_oblique` weak oblique facets so `n_active > 14` (`m_lp > 64`) per pair!
        for k in 0..extra_oblique {
            let mut row = vec![0.0; p];
            row[k % p] = 0.6;
            row[(k + 1) % p] = 0.8;
            a.extend_from_slice(&row);
            b.push(1.39);
        }
        a.extend_from_slice(u_oblique);
        b.push(b_oblique);
        (a, b)
    };

    let mut u_sep = vec![0.0; p];
    for v in &mut u_sep[..4] {
        *v = 0.5;
    }
    let u_neg: Vec<f64> = u_sep.iter().map(|&v| -v).collect();

    // Case 1: Touching along oblique hyperplane `u_sep^T theta = 0` (`r* = 0` -> 0 overlaps).
    // Case 2: Injected `2e-6` overlap (`u_sep^T theta <= 2e-6` and `-u_sep^T theta <= 2e-6` -> `r* = 2e-6 > 1e-7`!).
    for &(eps, expect_overlap) in &[(0.0_f64, false), (2.0e-6_f64, true)] {
        let (a0, b0) = build_box_plus_oblique(&u_sep, eps, 10);
        let (a1, b1) = build_box_plus_oblique(&u_neg, eps, 10);
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let offs = vec![0u64, b0.len() as u64, (b0.len() + b1.len()) as u64];
        a_reg.extend_from_slice(&a0);
        a_reg.extend_from_slice(&a1);
        b_reg.extend_from_slice(&b0);
        b_reg.extend_from_slice(&b1);
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: 2,
            region_halfspace_offsets: offs,
            a_reg,
            b_reg,
            cheb_centers: vec![0.0; 2 * p],
            cheb_radii_norm: vec![1e-5, 1e-5],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0; 2 * p],
            g_z: vec![0.0, 1.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut regs: Vec<NormalizedRegion> = (0..2)
            .map(|r| {
                let (ar, br) = sol.region_halfspaces(r);
                let mut reg = NormalizedRegion::build(&dom, ar, br);
                reg.cheb_lp.r_lower_64 = 1e-5;
                reg
            })
            .collect();
        let mut rep = VerifyReport::default();
        let _ = audit_strict_convex_overlaps_mut(
            &raw,
            &sol,
            &dom,
            &mut regs,
            &VerifyConfig::default(),
            1,
            None,
            &mut rep,
        );
        if expect_overlap {
            assert_eq!(
                rep.overlap_errors, 1,
                "pf=25 2e-6 micro-overlap MUST be caught by FastChebSimplex32 + full verify: {rep:?}"
            );
        } else {
            assert_eq!(
                rep.overlap_errors, 0,
                "pf=25 touching oblique hyperplane must have 0 overlaps: {rep:?}"
            );
        }
    }
}

#[test]
fn test_early_exit_bvh_cover_and_deleted_region_gap_caught() {
    use crate::bvh_overlap::OverlapBvh;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{verify_solution_with_config, VerifyConfig};

    let (raw, sol) = make_4d_box_81_regions_qp();
    let dom = RawNormDomain::from_raw(&raw);
    let regs: Vec<NormalizedRegion> = (0..sol.n_regions)
        .map(|r| {
            let (ar, br) = sol.region_halfspaces(r);
            NormalizedRegion::build(&dom, ar, br)
        })
        .collect();
    let bvh = OverlapBvh::build(&dom, &regs);
    // Early-exit `find_covering_region` must match full `query_point` coverage on every region center.
    let mut hits = Vec::new();
    for (r_idx, reg) in regs.iter().enumerate() {
        let c = reg.cheb_lp.center.as_slice();
        let fast = bvh.find_covering_region(&regs, c, 1e-8, None);
        bvh.query_point(c, 1e-8, &mut hits);
        assert!(
            fast.is_some() && hits.contains(&fast.unwrap()),
            "early-exit BVH cover diverged at region {r_idx}: fast={fast:?} hits={hits:?}"
        );
    }

    // Delete one full interior region from `sol`: early-exit Stage 5 MUST strictly catch `UncoveredGap`
    // identically on 1T and 4T.
    let drop_r = sol.n_regions / 2;
    let mut bad = sol.clone();
    let h0 = bad.region_halfspace_offsets[drop_r] as usize;
    let h1 = bad.region_halfspace_offsets[drop_r + 1] as usize;
    let dh = (h1 - h0) as u64;
    bad.a_reg.drain(h0 * raw.p..h1 * raw.p);
    bad.b_reg.drain(h0..h1);
    bad.region_halfspace_offsets.remove(drop_r);
    for off in &mut bad.region_halfspace_offsets[drop_r..] {
        *off -= dh;
    }
    let a0 = bad.active_offsets[drop_r] as usize;
    let a1 = bad.active_offsets[drop_r + 1] as usize;
    let da = (a1 - a0) as u64;
    bad.active_indices.drain(a0..a1);
    bad.active_offsets.remove(drop_r);
    for off in &mut bad.active_offsets[drop_r..] {
        *off -= da;
    }
    bad.cheb_centers.drain(drop_r * raw.p..(drop_r + 1) * raw.p);
    bad.cheb_radii_norm.remove(drop_r);
    bad.region_flags.remove(drop_r);
    bad.f_z
        .drain(drop_r * raw.n * raw.p..(drop_r + 1) * raw.n * raw.p);
    bad.g_z.drain(drop_r * raw.n..(drop_r + 1) * raw.n);
    bad.n_regions -= 1;

    let rep_1t = verify_solution_with_config(
        &raw,
        &bad,
        &VerifyConfig {
            threads: 1,
            ..VerifyConfig::default()
        },
    );
    let rep_4t = verify_solution_with_config(
        &raw,
        &bad,
        &VerifyConfig {
            threads: 4,
            ..VerifyConfig::default()
        },
    );
    assert!(
        !rep_1t.passed && rep_1t.status == VerifyStatus::UncoveredGap && rep_1t.true_gaps >= 1,
        "deleted region must be caught as UncoveredGap: {rep_1t:?}"
    );
    assert_reports_equivalent(&rep_1t, &rep_4t, "early_exit_bvh_deleted_region_1t_vs_4t");
}

#[test]
fn test_large_s_raw_1e20_affine_strided_tamper_caught() {
    // Extreme scale counterexample: theta in [-1e20, 1e20] (`s_raw = [1e20]`), `H = I_3`,
    // `f = [0, 0, 0]`, `f_th = [-1, 0, 1]`, inactive inequality `a_0 = [1, 1, 1]`, `b_0 = 1.0`.
    // Exact optimal law on the whole domain is unconstrained `z*(theta) = [theta, 0, -theta]`,
    // where `a_0 · z* = 0 <= 1.0`. Tampering `f_z = [1.0, 1e-16, -1.0]` cancels `1.0 + 1e-16 - 1.0`
    // to `0.0` in plain `fmadd`, which would vanish unscaled but scales to `u_norm = 1e-16 * 1e20 = 1e4`!
    // Scaled error gating MUST escalate to 106-bit EFT and catch BOTH `FailedKkt` AND Stage-2c `HrepMismatch`.
    let raw = MpqpRaw {
        n: 3,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0,
        ],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![-1.0, 0.0, 1.0],
        a: vec![1.0, 1.0, 1.0],
        b: vec![1.0],
        b_th: vec![0.0],
        thmin: vec![-1.0e20],
        thmax: vec![1.0e20],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let make_sol = |f1: f64| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 3,
        m: 1,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0e20],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0e20, 1.0e20],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: Vec::new(),
        f_z: vec![1.0, f1, -1.0],
        g_z: vec![0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let rep_ok = crate::verify_solution(&raw, &make_sol(0.0));
    assert!(
        rep_ok.passed && rep_ok.status == VerifyStatus::Pass,
        "exact law on s_raw=1e20 must PASS: {rep_ok:?}"
    );

    let rep_bad = crate::verify_solution(&raw, &make_sol(1.0e-16));
    assert!(
        !rep_bad.passed
            && rep_bad.status == VerifyStatus::FailedKkt
            && rep_bad.kkt_failures == 1
            && rep_bad.max_kkt_err > 1e3,
        "s_raw=1e20 sub-ULP tamper MUST fail Stage-3 ball KKT with ~5e3 error: {rep_bad:?}"
    );

    // Case B: Elongated 2D strip `[-1e20, 1e20] x [-0.1, 0.1]` (`r_cheb = 0.1`, `b_0 = 2e3`):
    // on the inscribed ball (`r = 0.1`), `a_0 · z <= 1e4 * 0.1 = 1e3 < 2e3` so Stage-3 KKT passes,
    // while at the region corner `theta_0 = +1e20`, `a_0 · z = 1e4 > 2e3` -> Stage-2c MUST NOT skip
    // via AABB pre-filter and MUST catch `HrepMismatch`!
    let raw_2d = MpqpRaw {
        n: 3,
        m: 1,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        a: vec![1.0, 1.0, 1.0],
        b: vec![2.0e3],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0e20, -1.0],
        thmax: vec![1.0e20, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_2d = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 3,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0e20, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0e20, 1.0e20, 0.1, 0.1],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![0.1],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: Vec::new(),
        f_z: vec![1.0, 0.0, 1.0e-16, 0.0, -1.0, 0.0],
        g_z: vec![0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_2d = crate::verify_solution_with_config(
        &raw_2d,
        &sol_2d,
        &crate::VerifyConfig {
            gap_audit_enabled: false,
            ..crate::VerifyConfig::default()
        },
    );
    assert!(
        !rep_2d.passed
            && rep_2d.kkt_failures == 0
            && rep_2d.hrep_mismatches == 1
            && rep_2d.status == VerifyStatus::HrepMismatch,
        "Stage-2c AABB filter on s_raw=1e20 strip MUST catch missing facet HrepMismatch: {rep_2d:?}"
    );
}

#[test]
fn test_large_multiplier_comp_cancellation_caught() {
    // Near-antiparallel active constraints `a_0 = [1, 1, 1]` and
    // `a_1 = [-1, -1 + 1e-8, -1]` produce `lam_0 = lam_1 = 1e8 >> s_d_c = 3.0`.
    // Exact optimal law on `[-1, 1]` is `z* = [1, 0, -1]`. Tampering `g_z[1] = -1e-16` makes
    // `a_0 · z = 1.0 + (-1e-16) + (-1.0)` cancel to `0.0` in plain `fmadd`, hiding a true
    // complementarity violation `|lam_0 * (-1e-16)| / (s_p_c * s_d_c) = 3.33e-9 > 1e-9`!
    // Large-dual 106-bit escalation MUST catch `FailedKkt`.
    let eps_a = 1.0e-8_f64;
    let raw = MpqpRaw {
        n: 3,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0,
        ],
        f: vec![-1.0, -1.0, 1.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![1.0, 1.0, 1.0, -1.0, -1.0 + eps_a, -1.0],
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let make_sol = |g1: f64| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 3,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 2],
        active_indices: vec![0, 1],
        f_z: vec![0.0, 0.0, 0.0],
        g_z: vec![1.0, g1, -1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let rep_ok = crate::verify_solution(&raw, &make_sol(0.0));
    assert!(
        rep_ok.passed && rep_ok.status == VerifyStatus::Pass,
        "exact large-multiplier law must PASS: {rep_ok:?}"
    );

    let rep_bad = crate::verify_solution(&raw, &make_sol(-1.0e-16));
    assert!(
        !rep_bad.passed && rep_bad.status == VerifyStatus::FailedKkt && rep_bad.kkt_failures == 1,
        "large-multiplier `1e8 * 1e-16` complementarity tamper MUST fail KKT: {rep_bad:?}"
    );
}

#[test]
fn test_near_parallel_0p5deg_micro_overlap_caught() {
    use crate::bvh_overlap::audit_strict_convex_overlaps_mut;
    use crate::geometry::{NormalizedRegion, RawNormDomain};
    use crate::{VerifyConfig, VerifyReport};

    // Two 3D regions separated by near-parallel oblique facets tilted by `0.5 deg`
    // (`cos(0.5 deg) = 0.999962 > 0.9999`, directly exercising `slab_cert.rs` 1D-projected
    // bucket clustering AND `FastChebSimplex32` implicit-box separation) with a `5e-6` overlap
    // (`r_int >= 5e-6 > 1e-7`) and distinct laws, embedded alongside 64 filler regions so the
    // full `build_with_certified_slabs_par` + 3-way BVH path executes on both 1T and 4T.
    let p = 3usize;
    let raw = MpqpRaw {
        n: 1,
        m: 0,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![0.0; p],
        a: Vec::new(),
        b: Vec::new(),
        b_th: Vec::new(),
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let dom = RawNormDomain::from_raw(&raw);
    let ang0 = 0.7_f64;
    let ang1 = ang0 + 0.5_f64.to_radians();
    assert!((ang0.cos() * ang1.cos() + ang0.sin() * ang1.sin()) > 0.9999);
    let u0 = [ang0.cos(), ang0.sin(), 0.0];
    let u1_neg = [-ang1.cos(), -ang1.sin(), 0.0];

    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut offs = vec![0u64];
    let mut push_box_with_cut = |lo: [f64; 3], hi: [f64; 3], cut: Option<([f64; 3], f64)>| {
        for k in 0..3 {
            let mut rh = [0.0; 3];
            rh[k] = 1.0;
            a_reg.extend_from_slice(&rh);
            b_reg.push(hi[k]);
            let mut rl = [0.0; 3];
            rl[k] = -1.0;
            a_reg.extend_from_slice(&rl);
            b_reg.push(-lo[k]);
        }
        if let Some((u, bv)) = cut {
            a_reg.extend_from_slice(&u);
            b_reg.push(bv);
        }
        offs.push(b_reg.len() as u64);
    };

    // Region 0 & Region 1: 0.5 deg near-parallel oblique facets overlapping by `5e-6` near origin.
    push_box_with_cut([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2], Some((u0, 5.0e-6)));
    push_box_with_cut([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2], Some((u1_neg, 5.0e-6)));
    // 64 disjoint oblique filler regions in `z in [0.3, 0.9]` to trigger Phase 2 certified slabs.
    for i in 0..64usize {
        let x0 = -0.9 + 0.025 * (i as f64);
        let x1 = x0 + 0.02;
        push_box_with_cut([x0, -0.2, 0.3], [x1, 0.2, 0.8], Some((u0, 0.9)));
    }
    let nr = offs.len() - 1;
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0; p],
        theta_scale: vec![1.0; p],
        n_regions: nr,
        region_halfspace_offsets: offs,
        a_reg,
        b_reg,
        cheb_centers: vec![0.0; nr * p],
        cheb_radii_norm: vec![1e-5; nr],
        region_flags: vec![0; nr],
        active_offsets: vec![0; nr + 1],
        active_indices: Vec::new(),
        f_z: vec![0.0; nr * p],
        g_z: (0..nr).map(|i| i as f64).collect(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let base_regs: Vec<NormalizedRegion> = (0..nr)
        .map(|r| {
            let (ar, br) = sol.region_halfspaces(r);
            let mut reg = NormalizedRegion::build(&dom, ar, br);
            reg.cheb_lp.r_lower_64 = 1e-5;
            reg
        })
        .collect();

    for &threads in &[1usize, 4usize] {
        let mut regs = base_regs.clone();
        let mut rep = VerifyReport::default();
        let _ = audit_strict_convex_overlaps_mut(
            &raw,
            &sol,
            &dom,
            &mut regs,
            &VerifyConfig {
                threads,
                ..VerifyConfig::default()
            },
            threads,
            None,
            &mut rep,
        );
        assert_eq!(
            rep.overlap_errors, 1,
            "0.5-deg near-parallel 5e-6 micro-overlap MUST be caught ({threads}T): {rep:?}"
        );
    }
}

#[test]
fn test_polyhedral_domain_oblique_hrep_protrusion_rejected() {
    // Unconstrained 1-variable QP over 2D polyhedral domain `[-1, 1]^2` cut by `theta_0 + theta_1 <= 0.5`.
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 1,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-1.0, -0.5],
        a: vec![1.0, -1.0],
        b: vec![10.0, 10.0],
        b_th: vec![0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![1.0, 1.0], // column-major p x k_th: theta_0 + theta_1 <= 0.5
        bth: vec![0.5],
        eq: vec![],
        meta_json: String::new(),
    };
    let cfg = empqp_core::types::SolveSettings {
        threads: 1,
        ..empqp_core::types::SolveSettings::default()
    };
    let clean = empqp_offline::solve_with_settings(&raw, &cfg);
    assert_eq!(clean.status, SolveStatus::Solved);
    let rep_clean = verify_solution(&raw, &clean);
    assert!(
        rep_clean.passed,
        "valid polyhedral partition must pass: {rep_clean:?}"
    );

    // Replace region 0 H-rep with the unclipped box `[-1, 1]^2` (protruding past `theta_0 + theta_1 <= 0.5`
    // while keeping the Chebyshev center inside the polyhedral domain).
    let mut protruded = clean.clone();
    protruded.a_reg = vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
    protruded.b_reg = vec![1.0, 1.0, 1.0, 1.0];
    protruded.region_halfspace_offsets = vec![0, 4];
    protruded.cheb_centers = vec![-0.25, -0.25];
    protruded.cheb_radii_norm = vec![0.75];
    let rep_bad = verify_solution(&raw, &protruded);
    assert!(
        !rep_bad.passed && rep_bad.hrep_mismatches > 0,
        "H-rep protruding past oblique polyhedral domain cut must be rejected: {rep_bad:?}"
    );
}

#[test]
fn test_micro_outward_overlap_and_nonstrict_distinct_law_overlap_rejected() {
    // Part A: Strict-convex 2D QP with a 1e-4 outward facet push into a different-law neighbor
    // (smaller than 1e-2 * min_r yet far above 1e-5 * min_r).
    let raw_sc = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.4, 0.4, 1.5],
        f: vec![0.0, 0.0],
        f_th: vec![-1.5, 0.2, 0.1, -1.4],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        b: vec![0.5, 0.5, 0.5, 0.5, 0.7],
        b_th: vec![0.0; 10],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sc_cfg = empqp_core::types::SolveSettings {
        threads: 1,
        ..empqp_core::types::SolveSettings::default()
    };
    let sol_sc = empqp_offline::solve_with_settings(&raw_sc, &sc_cfg);
    assert_eq!(sol_sc.status, SolveStatus::Solved);
    assert!(verify_solution(&raw_sc, &sol_sc).passed);

    // Push a non-domain facet of the largest region outward by 1e-4 so it penetrates a neighbor.
    let r_big = (0..sol_sc.n_regions)
        .max_by(|&a, &b| sol_sc.cheb_radii_norm[a].total_cmp(&sol_sc.cheb_radii_norm[b]))
        .unwrap();
    let s0 = sol_sc.region_halfspace_offsets[r_big] as usize;
    let e0 = sol_sc.region_halfspace_offsets[r_big + 1] as usize;
    let mut pushed = false;
    for h_idx in s0..e0 {
        let a_row = &sol_sc.a_reg[h_idx * 2..(h_idx + 1) * 2];
        let b_val = sol_sc.b_reg[h_idx];
        let nrm = (a_row[0] * a_row[0] + a_row[1] * a_row[1]).sqrt();
        if nrm <= 1e-12 {
            continue;
        }
        // Skip outer box facets `|theta_j| <= 1`.
        let is_box = ((a_row[0].abs() - nrm).abs() < 1e-9 || (a_row[1].abs() - nrm).abs() < 1e-9)
            && (b_val / nrm - 1.0).abs() < 1e-6;
        if is_box {
            continue;
        }
        let mut tamp = sol_sc.clone();
        tamp.aux = None;
        tamp.b_reg[h_idx] += 1.0e-4 * nrm;
        let rep = verify_solution(&raw_sc, &tamp);
        assert!(
            !rep.passed && (rep.overlap_errors > 0 || rep.kkt_failures > 0),
            "1e-4 outward facet push into neighbor must be rejected: {rep:?}"
        );
        pushed = true;
        break;
    }
    assert!(pushed, "expected at least one interior facet on r_big");

    // Part B: Non-strict-convex PSD-QP (`H = diag(2, 0)`) and pure mpLP (`H = 0`) with distinct-law
    // overlapping regions must report `overlap_errors > 0`.
    for (cls, h_mat, f_vec, f_th_vec, gz0, gz1) in [
        (
            ProblemClass::PositiveSemidefiniteQp,
            vec![2.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0],
            vec![-2.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.25],
        ),
        (
            ProblemClass::LinearProgram,
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![0.5, 0.5],
            vec![0.8, 0.2],
        ),
    ] {
        let raw_ns = MpqpRaw {
            n: 2,
            m: 5,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: h_mat,
            f: f_vec,
            f_th: f_th_vec,
            a: vec![
                -1.0, -1.0, // z0 + z1 >= 1.0 (for LP) or >= -10
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
            ],
            b: if cls == ProblemClass::LinearProgram {
                vec![-1.0, 2.0, 2.0, 2.0, 2.0]
            } else {
                vec![10.0, 2.0, 2.0, 2.0, 2.0]
            },
            b_th: vec![0.0; 5],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let sol_ns = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: cls,
            n: 2,
            m: 5,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 2, 4],
            a_reg: vec![1.0, -1.0, 1.0, -1.0],
            b_reg: vec![1.0, 1.0, 1.0, 1.0],
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0, 1.0],
            region_flags: vec![0, 0],
            active_offsets: if cls == ProblemClass::LinearProgram {
                vec![0, 1, 2]
            } else {
                vec![0, 0, 0]
            },
            active_indices: if cls == ProblemClass::LinearProgram {
                vec![0, 0]
            } else {
                vec![]
            },
            f_z: if cls == ProblemClass::LinearProgram {
                vec![0.0, 0.0, 0.0, 0.0]
            } else {
                vec![1.0, 0.0, 1.0, 0.0]
            },
            g_z: vec![gz0[0], gz0[1], gz1[0], gz1[1]],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let rep_ns = verify_solution(&raw_ns, &sol_ns);
        assert!(
            !rep_ns.passed && rep_ns.overlap_errors > 0,
            "distinct-law overlap on {cls:?} must report overlap_errors > 0: {rep_ns:?}"
        );
    }
}

#[test]
fn test_canonical_minimum_norm_verified_on_psd_qp_and_mplp() {
    let sc_cfg = empqp_core::types::SolveSettings {
        threads: 1,
        ..empqp_core::types::SolveSettings::default()
    };

    // 1. Diagonal rank-1 PSD-QP (`H = diag(2, 0)`): z_1 lies in `ker(H)`.
    let raw_psd = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        b: vec![0.8, 0.8, 1.0, 1.0, 0.2],
        b_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_psd = empqp_offline::solve_with_settings(&raw_psd, &sc_cfg);
    assert_eq!(sol_psd.status, SolveStatus::Solved);
    assert!(
        verify_solution(&raw_psd, &sol_psd).passed,
        "canonical min-norm PSD-QP solution must pass"
    );
    let r_free = (0..sol_psd.n_regions)
        .find(|&r| {
            let act = sol_psd.region_active_set(r);
            !act.contains(&2) && !act.contains(&3) && !act.contains(&4)
        })
        .expect("expected PSD region with free z_1");

    // Constant nullspace shift `d = 1e-4` and `1e-2` preserves Phase-1 objective & feasibility
    // while breaking canonical minimum L2 norm -> must fail KKT.
    for &eps in &[1.0e-4, 1.0e-2] {
        let mut tamp = sol_psd.clone();
        tamp.aux = None;
        tamp.g_z[r_free * 2 + 1] -= eps;
        let rep = verify_solution(&raw_psd, &tamp);
        assert!(
            !rep.passed && rep.status == VerifyStatus::FailedKkt,
            "PSD-QP nullspace shift {eps:.1e} breaking min-L2-norm must fail KKT: {rep:?}"
        );
    }
    // Center-preserving affine slope drift along `ker(H)`: canonical at `theta_c`, non-minimal on ball.
    let th_c = sol_psd.region_cheb_center(r_free);
    let mut tamp_slope = sol_psd.clone();
    tamp_slope.aux = None;
    tamp_slope.f_z[r_free * 4 + 2] = 0.05;
    tamp_slope.g_z[r_free * 2 + 1] -= 0.05 * th_c[0];
    let rep_slope = verify_solution(&raw_psd, &tamp_slope);
    assert!(
        !rep_slope.passed && rep_slope.status == VerifyStatus::FailedKkt,
        "center-preserving PSD-QP nullspace slope drift must fail KKT on ball interior: {rep_slope:?}"
    );

    // 2. Pure mpLP with a flat optimal face `z_0 + z_1 = 0.5 + 0.25 theta_0`: shifting `[+eps, -eps]`
    // preserves exact LP objective and feasibility while increasing ||z||_2.
    let raw_lp = MpqpRaw {
        n: 2,
        m: 5,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0; 4],
        f: vec![1.0, 1.0],
        f_th: vec![0.0, 0.0],
        a: vec![-1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![-0.5, 2.0, 2.0, 2.0, 2.0],
        b_th: vec![-0.25, 0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_lp = empqp_offline::solve_with_settings(&raw_lp, &sc_cfg);
    assert_eq!(sol_lp.status, SolveStatus::Solved);
    assert!(
        verify_solution(&raw_lp, &sol_lp).passed,
        "canonical min-norm mpLP solution must pass"
    );
    let mut tamp_lp = sol_lp.clone();
    tamp_lp.aux = None;
    tamp_lp.g_z[0] += 1.0e-3;
    tamp_lp.g_z[1] -= 1.0e-3;
    let rep_lp = verify_solution(&raw_lp, &tamp_lp);
    assert!(
        !rep_lp.passed && rep_lp.status == VerifyStatus::FailedKkt,
        "mpLP flat-face non-min-norm shift must fail KKT: {rep_lp:?}"
    );
}

#[test]
fn test_aux_value_fn_hessian_and_dual_laws_verified_zero_trust() {
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.5, 0.5, 0.5, 0.5],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let cfg = empqp_core::types::SolveSettings {
        threads: 1,
        output: empqp_core::types::OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: None,
        },
        ..empqp_core::types::SolveSettings::default()
    };
    let sol = empqp_offline::solve_with_settings(&raw, &cfg);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol
        .aux
        .as_ref()
        .is_some_and(|a| a.has_duals && a.has_value_fn));

    let v_cfg_aux = crate::VerifyConfig {
        threads: 1,
        check_aux_data: true,
        ..crate::VerifyConfig::default()
    };
    let rep_ok = crate::verify_solution_with_config(&raw, &sol, &v_cfg_aux);
    assert!(rep_ok.passed, "valid aux data must pass: {rep_ok:?}");

    // 1. Center-value-preserving corruption of `val_q` (Hessian) + compensating `val_c`.
    let mut bad_val = sol.clone();
    {
        let c0 = bad_val.region_cheb_center(0).to_vec();
        let aux = bad_val.aux.as_mut().unwrap();
        let delta_q = 0.25;
        aux.val_q[0] += delta_q;
        aux.val_c[0] -= 0.5 * delta_q * c0[0] * c0[0];
    }
    let rep_val = crate::verify_solution_with_config(&raw, &bad_val, &v_cfg_aux);
    assert!(
        !rep_val.passed && rep_val.kkt_failures > 0,
        "center-preserving val_q Hessian corruption must be rejected under check_aux_data=true: {rep_val:?}"
    );

    // 2. Corrupted stored dual constant `dual_g` must be rejected under `check_aux_data=true`
    //    (never silently overridden by recomputed multipliers), while passing if `check_aux_data=false`.
    let mut bad_dual = sol.clone();
    {
        let aux = bad_dual.aux.as_mut().unwrap();
        assert!(!aux.dual_g.is_empty(), "expected active dual rows");
        aux.dual_g[0] += 0.5;
    }
    let rep_dual_strict = crate::verify_solution_with_config(&raw, &bad_dual, &v_cfg_aux);
    assert!(
        !rep_dual_strict.passed && rep_dual_strict.kkt_failures > 0,
        "corrupted aux dual_g must be rejected under check_aux_data=true: {rep_dual_strict:?}"
    );
    let v_cfg_no_aux = crate::VerifyConfig {
        threads: 1,
        check_aux_data: false,
        ..crate::VerifyConfig::default()
    };
    let rep_dual_ignore = crate::verify_solution_with_config(&raw, &bad_dual, &v_cfg_no_aux);
    assert!(
        rep_dual_ignore.passed,
        "check_aux_data=false should fall back to recomputed duals when primal law is valid: {rep_dual_ignore:?}"
    );

    // 3. Large off-center parameter box (`theta in [1e5, 1e5 + 1]`) with exact aux value_fn must
    //    pass without false rejection from gradient cancellation (`Q theta_c + c`).
    let raw_off = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![1.0, -1.0],
        b: vec![1.0e5 + 0.5, -1.0e5 + 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![1.0e5],
        thmax: vec![1.0e5 + 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_off = empqp_offline::solve_with_settings(&raw_off, &cfg);
    assert_eq!(sol_off.status, SolveStatus::Solved);
    let rep_off = crate::verify_solution_with_config(&raw_off, &sol_off, &v_cfg_aux);
    assert!(
        rep_off.passed,
        "large off-center box with valid aux value_fn must pass: {rep_off:?}"
    );
}

#[test]
fn test_canonical_min_norm_no_false_reject_on_extreme_cond_psd_and_extreme_ratio_mplp() {
    // Case 1: Diagonal extreme-spread PSD-QP `H = diag(1e9, 1e-6, 0)`:
    // unique optimal `z* = [1, 1, 0]` must pass (small positive curvature `1e-6` must not be
    // truncated into nullspace), while genuine nullspace drift along `z_2` must still fail.
    let raw_diag = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            1.0e9, 0.0, 0.0, //
            0.0, 1.0e-6, 0.0, //
            0.0, 0.0, 0.0,
        ],
        f: vec![-1.0e9, -1.0e-6, 0.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        ],
        b: vec![2.0; 6],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_diag = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::PositiveSemidefiniteQp,
        n: 3,
        m: 6,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0; 3],
        g_z: vec![1.0, 1.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_diag = verify_solution(&raw_diag, &sol_diag);
    assert!(
        rep_diag.passed,
        "valid diagonal 1e15-spread PSD-QP must not false-reject: {rep_diag:?}"
    );
    let mut bad_diag = sol_diag.clone();
    bad_diag.g_z[2] = 1.0e-3;
    let rep_bad_diag = verify_solution(&raw_diag, &bad_diag);
    assert!(
        !rep_bad_diag.passed && rep_bad_diag.status == VerifyStatus::FailedKkt,
        "true ker(H) drift on extreme-spread PSD-QP must still fail KKT: {rep_bad_diag:?}"
    );

    // Case 2: Rotated rank-2 PSD-QP `H = Q diag(1e8, 1e-3.5, 0) Q^T` (`cond+ ~ 3.16e11`):
    // unique canonical `z* = Q [1, 1, 0]^T` must pass; drift along `Q[:, 2]` must fail.
    let (c1, s1) = (0.6f64, 0.8f64);
    let (c2, s2) = (0.8f64, 0.6f64);
    let q = [
        [c1, -s1 * c2, s1 * s2],
        [s1, c1 * c2, -c1 * s2],
        [0.0, s2, c2],
    ];
    let d_eig = [1.0e8_f64, 10.0_f64.powf(-3.5), 0.0];
    let mut h_rot = vec![0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                h_rot[i * 3 + j] += q[i][k] * d_eig[k] * q[j][k];
            }
        }
    }
    let z_rot: Vec<f64> = (0..3).map(|i| q[i][0] + q[i][1]).collect();
    let f_rot: Vec<f64> = (0..3)
        .map(|i| -(0..3).map(|j| h_rot[i * 3 + j] * z_rot[j]).sum::<f64>())
        .collect();
    let raw_rot = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h_rot,
        f: f_rot,
        f_th: vec![0.0; 3],
        a: raw_diag.a.clone(),
        b: vec![3.0; 6],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let mut sol_rot = sol_diag.clone();
    sol_rot.g_z = z_rot.clone();
    let rep_rot = verify_solution(&raw_rot, &sol_rot);
    assert!(
        rep_rot.passed,
        "valid rotated rank-2 1e11.5-spread PSD-QP must not false-reject: {rep_rot:?}"
    );
    let mut bad_rot = sol_rot.clone();
    for i in 0..3 {
        bad_rot.g_z[i] += 1.0e-3 * q[i][2];
    }
    let rep_bad_rot = verify_solution(&raw_rot, &bad_rot);
    assert!(
        !rep_bad_rot.passed && rep_bad_rot.status == VerifyStatus::FailedKkt,
        "true ker(H) drift on rotated PSD-QP must still fail KKT: {rep_bad_rot:?}"
    );

    // Case 3: Extreme cost-ratio unique-vertex mpLP `min 1e13 z_0 + z_1` on `[-1, 1]^2`
    // with a redundant Big-M row (`b = 1e7`): unique vertex `[-1, -1]` must pass (never step
    // through tiny-angle wall `a_0^T d = 1e-13` or hide violation under Big-M global `s_p`).
    let raw_lp = MpqpRaw {
        n: 2,
        m: 5,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0; 4],
        f: vec![1.0e13, 1.0],
        f_th: vec![0.0, 0.0],
        a: vec![
            -1.0, 0.0, // -z0 <= 1 (active)
            0.0, -1.0, // -z1 <= 1 (active)
            1.0, 0.0, // z0 <= 1
            0.0, 1.0, // z1 <= 1
            1.0, 1.0, // Big-M redundant z0 + z1 <= 1e7
        ],
        b: vec![1.0, 1.0, 1.0, 1.0, 1.0e7],
        b_th: vec![0.0; 5],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_lp = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::LinearProgram,
        n: 2,
        m: 5,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 2],
        active_indices: vec![0, 1],
        f_z: vec![0.0, 0.0],
        g_z: vec![-1.0, -1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_lp = verify_solution(&raw_lp, &sol_lp);
    assert!(
        rep_lp.passed,
        "unique-vertex 1e13-ratio Big-M mpLP must not false-reject: {rep_lp:?}"
    );
}

#[test]
fn test_verify_ambient_nonconvex_equality_reduced_convex_end_to_end() {
    use empqp_online::hybrid::{HybridEvaluator, HybridPath};
    use empqp_online::{EvalStatus, OnlineSolver, OnlineStatus};

    // H = diag(-1, 2), z_0 = theta, -0.5 <= z_1 <= 0.5, -z_1 <= 0.5 - 2*theta, theta in [-1, 1].
    // Ambient H is nonconvex, reduced H_red = [2] on ker(A_eq) is strictly convex.
    // Feasible region is [-1, 0.5] (2 critical regions); (0.5, 1] is strictly infeasible.
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![-1.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![
            1.0, 0.0, // z_0 = theta
            0.0, 1.0, // z_1 <= 0.5
            0.0, -1.0, // -z_1 <= 0.5
            0.0, -1.0, // -z_1 <= 0.5 - 2*theta
        ],
        b: vec![0.0, 0.5, 0.5, 0.5],
        b_th: vec![1.0, 0.0, 0.0, -2.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };

    let sol = empqp_offline::solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.problem_class, ProblemClass::StrictConvexQp);
    assert_eq!(sol.n_regions, 2);

    let online = OnlineSolver::from_raw(&raw).expect("OnlineSolver::from_raw on eq-reduced QP");
    assert_eq!(online.problem_class(), ProblemClass::StrictConvexQp);
    let s_feas = online.solve_at(&[0.4]);
    assert_eq!(s_feas.status, OnlineStatus::Optimal);
    assert!((s_feas.z[0] - 0.4).abs() <= 1e-12 && (s_feas.z[1] - 0.3).abs() <= 1e-12);
    assert_eq!(online.solve_at(&[0.8]).status, OnlineStatus::Infeasible);

    for top_k in [0usize, 1, 2] {
        let hybrid = HybridEvaluator::from_top_k_solution(&sol, &raw, top_k)
            .expect("build HybridEvaluator for eq-reduced convex QP");
        for &th in &[-0.5, 0.0, 0.25, 0.4] {
            let res = hybrid.eval_single(&[th]);
            assert!(
                matches!(
                    res.status,
                    EvalStatus::HitExplicit | EvalStatus::HitOnlineFallback
                ),
                "top_k={top_k} theta={th}: unexpected {:?}",
                res.status
            );
            let z1_exp = (2.0 * th - 0.5).max(0.0);
            assert!(
                (res.z[0] - th).abs() <= 1e-11 && (res.z[1] - z1_exp).abs() <= 1e-11,
                "top_k={top_k} theta={th}: got {:?}, expected [{th}, {z1_exp}]",
                res.z
            );
        }
        let inf = hybrid.eval_single(&[0.8]);
        assert_eq!(inf.path, HybridPath::Infeasible, "top_k={top_k}");
        assert_eq!(inf.status, EvalStatus::Infeasible, "top_k={top_k}");
    }

    let rep = verify_solution(&raw, &sol);
    assert!(
        rep.passed
            && rep.status == VerifyStatus::Pass
            && rep.unresolved_gaps == 0
            && rep.true_gaps == 0
            && rep.overlap_errors == 0
            && rep.kkt_failures == 0,
        "eq-reduced convex QP failed verification: {rep:?}"
    );
}

#[test]
fn test_fixed_parameter_roundtrip_empqpsol_exact_search_index_all_modes() {
    use empqp_online::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};
    use empqp_online::{EvalStatus, ExplicitEvaluator};

    let raw_sc = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 8],
        thmin: vec![0.4, -0.6],
        thmax: vec![0.4, -0.6],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let mut raw_psd = raw_sc.clone();
    raw_psd.h = vec![2.0, 0.0, 0.0, 0.0];
    let mut raw_lp = raw_sc.clone();
    raw_lp.h = vec![0.0; 4];

    let modes = [
        IndexMode::ParetoSlim,
        IndexMode::MaxSpeed,
        IndexMode::UltraSlim,
        IndexMode::TondelOhdd,
    ];
    let th_pt = [0.4, -0.6];
    let th_outs = [[0.4 + 1e-3, -0.6], [0.4 + 0.5, -0.6], [0.4, -0.6 + 1e-3]];

    for raw in [&raw_sc, &raw_psd, &raw_lp] {
        let sol = empqp_offline::solve_explicit(raw);
        assert_eq!(sol.status, SolveStatus::Solved);
        assert_eq!(sol.n_regions, 1);
        let bytes = sol.to_empqpsol_bytes().expect("serialize fixed-param sol");
        let loaded =
            ExplicitSolution::from_empqpsol_bytes(&bytes).expect("deserialize fixed-param sol");

        let ev = ExplicitEvaluator::from_table(loaded.clone(), None);
        let res_ev = ev.evaluate(&th_pt);
        assert_eq!(res_ev.status, EvalStatus::HitExplicit);
        let z_ev = &res_ev.z;
        for &th_out in &th_outs {
            assert_eq!(
                ev.evaluate(&th_out).status,
                EvalStatus::OutOfDomain,
                "class={:?} th_out={th_out:?}",
                loaded.problem_class
            );
        }

        for mode in modes {
            let idx = ExactSearchIndex::build(&loaded, None, &IndexBuildConfig::for_mode(mode))
                .expect("build ExactSearchIndex from deserialized fixed-param sol");
            let mut ws = idx.make_workspace();
            let mut z_idx = [0.0f64; 2];
            let res_idx = idx.eval_into(&th_pt, &mut z_idx, &mut ws);
            assert_eq!(
                res_idx.region_idx,
                Some(0),
                "class={:?} mode={mode:?} missed fixed-parameter query",
                loaded.problem_class
            );
            assert!(
                (z_idx[0] - z_ev[0]).abs() <= 1e-14 && (z_idx[1] - z_ev[1]).abs() <= 1e-14,
                "class={:?} mode={mode:?}: z_idx={z_idx:?} vs z_ev={z_ev:?}",
                loaded.problem_class
            );
            for &th_out in &th_outs {
                let res_out = idx.eval_into(&th_out, &mut z_idx, &mut ws);
                assert_eq!(
                    res_out.region_idx, None,
                    "class={:?} mode={mode:?} accepted near out-of-domain {th_out:?}",
                    loaded.problem_class
                );
            }
        }
    }

    // Partial fixed parameter (`thmin=[0.4, -1.0], thmax=[0.4, 1.0]`) round-tripped through `.empqpsol`.
    let mut raw_partial = raw_sc;
    raw_partial.thmin = vec![0.4, -1.0];
    raw_partial.thmax = vec![0.4, 1.0];
    let sol_p = empqp_offline::solve_explicit(&raw_partial);
    assert_eq!(sol_p.status, SolveStatus::Solved);
    let loaded_p = ExplicitSolution::from_empqpsol_bytes(
        &sol_p.to_empqpsol_bytes().expect("serialize partial fixed"),
    )
    .expect("deserialize partial fixed");
    let ev_p = ExplicitEvaluator::from_table(loaded_p.clone(), None);
    let hit_p = ev_p.evaluate(&[0.4, 0.2]);
    assert_eq!(hit_p.status, EvalStatus::HitExplicit);
    for &th_bad in &[[0.4 + 1e-3, 0.2], [0.4 - 0.5, 0.2]] {
        assert_eq!(
            ev_p.evaluate(&th_bad).status,
            EvalStatus::OutOfDomain,
            "partial fixed dim deviation {th_bad:?} must be OutOfDomain"
        );
    }
    for mode in modes {
        let idx = ExactSearchIndex::build(&loaded_p, None, &IndexBuildConfig::for_mode(mode))
            .expect("build partial fixed ExactSearchIndex");
        let mut ws = idx.make_workspace();
        let mut z_idx = [0.0f64; 2];
        assert!(idx
            .eval_into(&[0.4, 0.2], &mut z_idx, &mut ws)
            .region_idx
            .is_some());
        for &th_bad in &[[0.4 + 1e-3, 0.2], [0.4 - 0.5, 0.2]] {
            assert_eq!(
                idx.eval_into(&th_bad, &mut z_idx, &mut ws).region_idx,
                None,
                "mode={mode:?} accepted partial fixed deviation {th_bad:?}"
            );
        }
    }
}

#[test]
fn test_verify_rejects_in_memory_output_map_with_zero_ny() {
    let (raw, mut sol) = make_1d_box_qp(0.5);
    assert!(verify_solution(&raw, &sol).passed);
    sol.aux = Some(ExplicitAuxData {
        has_output_map: true,
        ny: 0,
        out_f: Vec::new(),
        out_g: Vec::new(),
        ..ExplicitAuxData::default()
    });
    let rep = verify_solution(&raw, &sol);
    assert!(
        !rep.passed && rep.status == VerifyStatus::StructuralError && rep.structural_errors >= 1,
        "in-memory ExplicitAuxData with has_output_map=true and ny=0 must be rejected, got {rep:?}"
    );
}

#[test]
fn equality_reduced_large_particular_solution_infeasible_strip_and_missing_region() {
    use empqp_online::{OnlineSolver, OnlineStatus};

    // Rank-deficient equality z_0 = 5e5 + theta (duplicated with factor 2.5) with large particular
    // solution ||z_0|| ~ 5e5, combined with mixed row scales (1e3) that inflate unreduced s_p ~ 1e8.
    // Reduced inequalities on y = (z_1, z_2):
    //   z_1 <= 0.5 - theta  and  -z_1 <= 0.5 - 2.5e-7
    // yield exact feasible parameter interval [-1.0, 1.0 - 2.5e-7], leaving an external strictly
    // infeasible strip (1.0 - 2.5e-7, 1.0] of inscribed radius 1.25e-7 >= R_MIN.
    let z0 = 5.0e5_f64;
    let strip_w = 2.5e-7_f64;
    let big_scale = 1.0e3_f64;
    let raw = MpqpRaw {
        n: 3,
        m: 7,
        p: 1,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![
            0.0, 0.0, 0.0, // zero along equality direction
            0.0, 2.0, 0.0, // strictly convex on ker(A_eq)
            0.0, 0.0, 2.0,
        ],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![0.0, -2.5, -1.5],
        a: vec![
            1.0,
            0.0,
            0.0, // eq 0: z_0 = z0 + theta
            2.5,
            0.0,
            0.0, // eq 1: rank-deficient duplicate 2.5*z_0 = 2.5*(z0 + theta)
            0.3,
            1.0,
            0.0, // ineq 2: z_1 <= 0.5 - theta
            -0.3,
            -1.0,
            0.0, // ineq 3: -z_1 <= 0.5 - strip_w
            0.0,
            0.0,
            1.0, // ineq 4: z_2 <= 0.4
            0.0,
            0.0,
            -1.0, // ineq 5: -z_2 <= 0.4
            big_scale * 0.5,
            0.0,
            big_scale, // ineq 6: scaled box bound inflating global s_p
        ],
        b: vec![
            z0,
            2.5 * z0,
            0.3 * z0 + 0.5,
            -0.3 * z0 + (0.5 - strip_w),
            0.4,
            0.4,
            big_scale * (0.5 * z0 + 3.0),
        ],
        b_th: vec![
            1.0,
            2.5,
            -0.7, // 0.3*theta + z_1 <= 0.5 - 0.7*theta => z_1 <= 0.5 - theta
            -0.3, // -0.3*theta - z_1 <= 0.5 - strip_w - 0.3*theta => -z_1 <= 0.5 - strip_w
            0.0,
            0.0,
            big_scale * 0.5,
        ],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };

    // Confirm the equality-reduced online solver now cleanly detects infeasibility on the strip
    // midpoint (instead of being fooled by large s_p in the ambient space).
    let online = OnlineSolver::from_raw(&raw).expect("OnlineSolver::from_raw");
    let strip_mid = 1.0 - 0.5 * strip_w;
    assert_eq!(
        online.solve_at(&[strip_mid]).status,
        OnlineStatus::Infeasible,
        "equality-reduced OnlineSolver must detect Infeasible on the external infeasible strip"
    );

    let sol = empqp_offline::solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 2,
        "expected >= 2 critical regions, got {}",
        sol.n_regions
    );

    let rep_full = verify_solution(&raw, &sol);
    assert!(
        rep_full.passed
            && rep_full.status == VerifyStatus::Pass
            && rep_full.true_gaps == 0
            && rep_full.unresolved_gaps == 0
            && rep_full.kkt_failures == 0
            && rep_full.overlap_errors == 0,
        "complete equality-reduced solution must pass without false UncoveredGap: {rep_full:?}"
    );

    // Deleting 1 genuine feasible critical region must still be caught with 100% precision.
    let keep = sol.n_regions - 1;
    let hs_end = sol.region_halfspace_offsets[keep] as usize;
    let act_end = sol.active_offsets[keep] as usize;
    let mut mutated = sol.clone();
    mutated.n_regions = keep;
    mutated.region_halfspace_offsets.truncate(keep + 1);
    mutated.a_reg.truncate(hs_end * sol.p);
    mutated.b_reg.truncate(hs_end);
    mutated.cheb_centers.truncate(keep * sol.p);
    mutated.cheb_radii_norm.truncate(keep);
    mutated.region_flags.truncate(keep);
    mutated.active_offsets.truncate(keep + 1);
    mutated.active_indices.truncate(act_end);
    mutated.f_z.truncate(keep * sol.n * sol.p);
    mutated.g_z.truncate(keep * sol.n);
    mutated.aux = None;

    let rep_mut = verify_solution(&raw, &mutated);
    assert!(
        !rep_mut.passed && rep_mut.status == VerifyStatus::UncoveredGap && rep_mut.true_gaps >= 1,
        "deleting a real feasible region must still trigger UncoveredGap: {rep_mut:?}"
    );
}

#[test]
fn rank_deficient_tight_ball_rows_preserves_true_ball_dual_violation() {
    // 2D mpLP with 1 region on [-1, 1]^2, optimal vertex z*(theta) = [0, 0], declared active rows
    // [0, 1] (identity), plus 14 collinear/positive-combination redundant rows all identically tight
    // at z* = 0 across the entire ball. Objective gradient gives exact point KKT = 0 at center
    // theta_c = [0, 0] and true ball dual violation ~ 3e-8 > 1e-9 on row 1.
    let mut a = vec![1.0, 0.0, 0.0, 1.0];
    let n_extra = 14usize;
    for k in 0..n_extra {
        let t = (k + 1) as f64 / (n_extra + 1) as f64;
        a.push(1.0 + 0.5 * t);
        a.push(0.25 + 0.75 * t);
    }
    let m = 2 + n_extra;
    let raw = MpqpRaw {
        n: 2,
        m,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0; 4],
        f: vec![-1.0, -(1.0 - 9.0e-8)],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a,
        b: vec![0.0; m],
        b_th: vec![0.0; m * 2],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::LinearProgram,
        n: 2,
        m,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        b_reg: vec![1.0, 1.0, 1.0, 1.0],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![RegionFlags::IS_DEGENERATE_PRIMAL],
        active_offsets: vec![0, 2],
        active_indices: vec![0, 1],
        f_z: vec![0.0; 4],
        g_z: vec![0.0; 2],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let rep = verify_solution(&raw, &sol);
    assert!(
        !rep.passed && rep.status == VerifyStatus::FailedKkt && rep.kkt_failures == 1,
        "true 3e-8 ball dual violation must still fail KKT: {rep:?}"
    );
    assert!(
        rep.max_kkt_err > 1e-9 && rep.max_kkt_err < 1e-6,
        "rank-deficient tight_ball_rows fallback must not inflate true ~3e-8 violation to ~5e-2: max_kkt_err={:.3e}, reasons={:?}",
        rep.max_kkt_err,
        rep.fail_reasons
    );
}

#[test]
fn equality_reduced_tiny_nullspace_projection_feasible_region_must_catch_gap() {
    use crate::geometry::{
        audit_primal_feasibility_with_eq_reduction, EqReduction, PrimalFeasAudit, RawNormDomain,
    };

    // z_0 = 0, inequality 1e15 * z_0 + z_1 <= -1e5 * (1 + theta), -1e6 <= z_1 <= 1e6 on [-1, 1].
    // Although ||A_1 Z||_2 = 1 <= 1e-14 * ||A_1||_2 = 10, the problem is 100% feasible on [-1, 1]
    // with z = [0, -1e5 * (1 + theta)].
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0e15, 1.0, 0.0, -1.0, 0.0, 1.0],
        b: vec![0.0, -1.0e5, 1.0e6, 1.0e6],
        b_th: vec![0.0, -1.0e5, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };

    let dom = RawNormDomain::from_raw(&raw);
    let a_norms = vec![1.0, (1.0e30_f64 + 1.0).sqrt(), 1.0, 1.0];
    let is_eq = vec![true, false, false, false];
    let eq_red = EqReduction::try_build(&raw, &dom).expect("well-conditioned eq reduction");

    for &th in &[-0.9, 0.0, 0.9] {
        assert!(
            eq_red
                .audit_point(&raw, &dom, &a_norms, &is_eq, &[th], true, None)
                .is_none(),
            "n_red > 0 row with tiny projected norm and negative RHS must fail closed to original LP at theta={th}"
        );
        let audit = audit_primal_feasibility_with_eq_reduction(
            &raw,
            &dom,
            &a_norms,
            &is_eq,
            Some(&eq_red),
            &[th],
            true,
            None,
        );
        assert!(
            !matches!(audit, PrimalFeasAudit::Infeasible { .. }),
            "theta={th} is strictly feasible and must never be marked Infeasible"
        );
    }

    let forged_empty = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 4,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep = verify_solution(&raw, &forged_empty);
    assert!(
        !rep.passed
            && matches!(
                rep.status,
                VerifyStatus::UncoveredGap | VerifyStatus::UnresolvedCoverage
            ),
        "forged 0-region solution on 100% feasible tiny-projection problem must never pass: {rep:?}"
    );
}

#[test]
fn ill_conditioned_equality_nullspace_angle_leak_must_not_false_infeasible() {
    use crate::geometry::{
        audit_primal_feasibility_with_eq_reduction, EqReduction, PrimalFeasAudit, RawNormDomain,
    };

    // Ill-conditioned 2x3 equality matrix (cond ~ 5e9):
    //   z_0 + z_1 = 0
    //   z_0 + (1 + eps) z_1 + eps z_2 = 0   (eps = 4e-10)
    // Exact nullspace is span([1, -1, 1]).
    // Inequalities 1e9*(z_0 + z_1) + z_2 <= -1 and -1e9*(z_0 + z_1) - z_2 <= 5 are strictly
    // feasible along t * [1, -1, 1] for all t in [-5, -1], while any ~1e-9 angle leak in Z
    // reverses the projected inequality normals.
    let eps = 4.0e-10_f64;
    let raw = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0; 3],
        f_th: vec![0.0; 3],
        a: vec![
            1.0,
            1.0,
            0.0,
            1.0,
            1.0 + eps,
            eps,
            1.0e9,
            1.0e9,
            1.0,
            -1.0e9,
            -1.0e9,
            -1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            -1.0,
        ],
        b: vec![0.0, 0.0, -1.0, 5.0, 10.0, 10.0],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };

    let dom = RawNormDomain::from_raw(&raw);
    let a_norms: Vec<f64> = (0..raw.m)
        .map(|i| {
            let r = &raw.a[i * 3..(i + 1) * 3];
            (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
        })
        .collect();
    let is_eq = vec![true, true, false, false, false, false];
    let eq_red = EqReduction::try_build(&raw, &dom);
    if let Some(ref er) = eq_red {
        let reduced_verdict = er.audit_point(&raw, &dom, &a_norms, &is_eq, &[0.0], true, None);
        assert!(
            !matches!(reduced_verdict, Some(PrimalFeasAudit::Infeasible { .. })),
            "ill-conditioned equality nullspace must never produce false Infeasible"
        );
    }

    let audit = audit_primal_feasibility_with_eq_reduction(
        &raw,
        &dom,
        &a_norms,
        &is_eq,
        eq_red.as_ref(),
        &[0.0],
        true,
        None,
    );
    assert!(
        !matches!(audit, PrimalFeasAudit::Infeasible { .. }),
        "strictly feasible point under ill-conditioned equalities must never audit as Infeasible"
    );

    let forged_empty = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 3,
        m: 6,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep = verify_solution(&raw, &forged_empty);
    assert!(
        !rep.passed,
        "forged 0-region solution on feasible ill-conditioned equality problem must never pass: {rep:?}"
    );
}

#[test]
fn non_pow2_parameter_scale_large_bth_reduced_farkas_cut_preserves_feasible_domain() {
    use crate::geometry::{EqReduction, PrimalFeasAudit, RawNormDomain};

    // Non-power-of-two parameter half-width s = 0.3 on [0.0, 0.6] with large B_th = 1e13:
    //   z_0 = 1e13 * theta
    //   z_0 + z_1 <= 0.3 + (1e13 - 1) * theta  =>  z_1 <= 0.3 - theta
    //  -z_0 - z_1 <= -1e13 * theta             => -z_1 <= 0
    // Exact feasible parameter interval is [0.0, 0.3] (theta_norm in [-1.0, 0.0]);
    // (0.3, 0.6] (theta_norm in (0.0, 1.0]) is strictly infeasible.
    let big_bth = 1.0e13_f64;
    let raw = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![0.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, -1.0],
        a: vec![1.0, 0.0, 1.0, 1.0, -1.0, -1.0],
        b: vec![0.0, 0.3, 0.0],
        b_th: vec![big_bth, big_bth - 1.0, -big_bth],
        thmin: vec![0.0],
        thmax: vec![0.6],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };

    let dom = RawNormDomain::from_raw(&raw);
    let a_norms = vec![1.0, 2.0_f64.sqrt(), 2.0_f64.sqrt()];
    let is_eq = vec![true, false, false];
    let eq_red = EqReduction::try_build(&raw, &dom).expect("EqReduction for s=0.3, B_th=1e13");

    let verdict = eq_red.audit_point(&raw, &dom, &a_norms, &is_eq, &[0.45], true, None);
    let cut = match verdict {
        Some(PrimalFeasAudit::Infeasible { farkas_cut_norm }) => {
            farkas_cut_norm.expect("expected certified reduced Farkas cut at theta=0.45")
        }
        _ => panic!("expected Infeasible with cut at theta=0.45"),
    };
    let (a_cut, b_cut) = cut;
    assert!(
        a_cut[0] * 0.5 > b_cut,
        "cut must separate infeasible theta=0.45 (theta_norm=0.5): a={a_cut:?}, b={b_cut}"
    );
    for &th_feas_norm in &[-1.0, -0.5, -1.0e-7, 0.0] {
        assert!(
            a_cut[0] * th_feas_norm <= b_cut,
            "cut must never erode feasible point theta_norm={th_feas_norm}: a*th={} > b={b_cut}",
            a_cut[0] * th_feas_norm
        );
    }

    // Exact 2-region analytical solution covering [0.0, 0.3]:
    //   Region 0: theta in [0.0, 0.2], z = [1e13*theta, 0.5*theta], active = []
    //   Region 1: theta in [0.2, 0.3], z = [1e13*theta, 0.3 - theta], active = [1]
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 3,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.3],
        theta_scale: vec![0.3],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 2, 4],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0],
        b_reg: vec![0.0, 0.2, -0.2, 0.3],
        cheb_centers: vec![0.1, 0.25],
        cheb_radii_norm: vec![0.1 / 0.3, 0.05 / 0.3],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 1],
        active_indices: vec![1],
        f_z: vec![big_bth, 0.5, big_bth, -1.0],
        g_z: vec![0.0, 0.0, 0.0, 0.3],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_ok = verify_solution(&raw, &sol);
    assert!(
        rep_ok.passed && rep_ok.status == VerifyStatus::Pass,
        "complete non-pow2 large-B_th solution must pass: {rep_ok:?}"
    );

    // Omitting Region 1 ([0.2, 0.3], adjacent to the 0.3 infeasibility boundary) must be caught.
    let mut missing = sol.clone();
    missing.n_regions = 1;
    missing.region_halfspace_offsets.truncate(2);
    missing.a_reg.truncate(2);
    missing.b_reg.truncate(2);
    missing.cheb_centers.truncate(1);
    missing.cheb_radii_norm.truncate(1);
    missing.region_flags.truncate(1);
    missing.active_offsets.truncate(2);
    missing.active_indices.clear();
    missing.f_z.truncate(2);
    missing.g_z.truncate(2);
    let rep_gap = verify_solution(&raw, &missing);
    assert!(
        !rep_gap.passed && rep_gap.status == VerifyStatus::UncoveredGap && rep_gap.true_gaps >= 1,
        "omitting a feasible region near the large-B_th boundary must be caught: {rep_gap:?}"
    );

    // Also test non-cancelling large B_th surviving into `b_red_s` (s_abs ~ 6e12):
    // conservative `s_abs` padding guarantees any emitted cut never erodes feasible theta_norm <= 0.
    let raw_sabs = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![0.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, -1.0],
        a: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.0, 0.3, 0.0],
        b_th: vec![0.0, big_bth - 1.0, -big_bth],
        thmin: vec![0.0],
        thmax: vec![0.6],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let dom2 = RawNormDomain::from_raw(&raw_sabs);
    let a_norms2 = vec![1.0, 1.0, 1.0];
    let eq_red2 = EqReduction::try_build(&raw_sabs, &dom2).expect("EqReduction for s_abs test");
    if let Some(PrimalFeasAudit::Infeasible {
        farkas_cut_norm: Some((ac, bc)),
    }) = eq_red2.audit_point(&raw_sabs, &dom2, &a_norms2, &is_eq, &[0.45], true, None)
    {
        for &th_feas_norm in &[-1.0, -1.0e-7, 0.0] {
            assert!(
                ac[0] * th_feas_norm <= bc,
                "high-s_abs cut eroded feasible point theta_norm={th_feas_norm}: {} > {bc}",
                ac[0] * th_feas_norm
            );
        }
    }
}

#[test]
fn nonfinite_dual_candidate_never_swallowed_in_ball_kkt_audit() {
    use crate::kkt::verify_region_kkt_and_ball;

    let (raw, mut sol) = make_1d_box_qp(0.5);
    // Inject non-finite dual slope (`NaN`) and `Inf` multiplied by `0.0` slack into aux dual law.
    sol.aux = Some(ExplicitAuxData {
        has_duals: true,
        dual_offsets: vec![0, 1, 1, 2],
        dual_indices: vec![1, 0],
        dual_f: vec![f64::NAN, f64::INFINITY],
        dual_g: vec![-0.5, -0.5],
        has_value_fn: false,
        val_q: Vec::new(),
        val_c: Vec::new(),
        val_d: Vec::new(),
        has_output_map: false,
        ny: 0,
        out_f: Vec::new(),
        out_g: Vec::new(),
    });

    let audit_nan = verify_region_kkt_and_ball(
        &raw,
        &sol,
        0,
        &[0.0],
        &[1.0],
        &[-0.75],
        &[-0.75],
        0.25,
        1e-9,
        1e-9,
    );
    assert!(
        !audit_nan.passed && !audit_nan.max_err.is_finite(),
        "NaN dual slope must never be swallowed into a finite max_err: {audit_nan:?}"
    );

    let audit_inf_zero = verify_region_kkt_and_ball(
        &raw,
        &sol,
        2,
        &[0.0],
        &[1.0],
        &[0.75],
        &[0.75],
        0.25,
        1e-9,
        1e-9,
    );
    assert!(
        !audit_inf_zero.passed && !audit_inf_zero.max_err.is_finite(),
        "Inf * 0.0 complementarity NaN must propagate as non-finite max_err: {audit_inf_zero:?}"
    );

    // Also verify non-finite radius propagation without aux duals (slow fallback path included).
    sol.aux = None;
    let audit_nan_r = verify_region_kkt_and_ball(
        &raw,
        &sol,
        0,
        &[0.0],
        &[1.0],
        &[-0.75],
        &[-0.75],
        f64::NAN,
        1e-9,
        1e-9,
    );
    assert!(
        !audit_nan_r.passed && !audit_nan_r.max_err.is_finite(),
        "NaN radius must fail closed with non-finite max_err: {audit_nan_r:?}"
    );

    let audit_inf_r = verify_region_kkt_and_ball(
        &raw,
        &sol,
        0,
        &[0.0],
        &[1.0],
        &[-0.75],
        &[-0.75],
        f64::INFINITY,
        1e-9,
        1e-9,
    );
    assert!(
        !audit_inf_r.passed && !audit_inf_r.max_err.is_finite(),
        "Infinite radius multiplied by zero residual must never swallow NaN: {audit_inf_r:?}"
    );
}

#[test]
fn column_imbalance_large_rhs_feasible_never_misclassified_infeasible() {
    use crate::geometry::{
        audit_primal_feasibility_and_farkas, audit_primal_feasibility_with_eq_reduction,
        EqReduction, PrimalFeasAudit, RawNormDomain,
    };

    let empty_sol = |n: usize, m: usize| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n,
        m,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // (1a) Bounded large-RHS column-imbalance problem (100% feasible: z = [0, -5e6*(1+theta)]):
    //   z_0 = 0
    //   1e15 * z_0 + z_1 <= -5e6 * (1 + theta)
    //   -2e7 <= z_1 <= 2e7
    let raw_2d_boxed = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0e15, 1.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.0, -5.0e6, 2.0e7, 2.0e7],
        b_th: vec![0.0, -5.0e6, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let dom_2d = RawNormDomain::from_raw(&raw_2d_boxed);
    let a_norms_2d: Vec<f64> = (0..raw_2d_boxed.m)
        .map(|i| {
            let r = &raw_2d_boxed.a[i * 2..(i + 1) * 2];
            r[0].hypot(r[1])
        })
        .collect();
    let is_eq_2d = vec![true, false, false, false];
    let audit_orig = audit_primal_feasibility_and_farkas(
        &raw_2d_boxed,
        &dom_2d,
        &a_norms_2d,
        &is_eq_2d,
        &[0.0],
        true,
        None,
    );
    assert!(
        !matches!(audit_orig, PrimalFeasAudit::Infeasible { .. }),
        "boxed large-RHS column-imbalance feasible point must not audit Infeasible"
    );
    let rep_2d = verify_solution(&raw_2d_boxed, &empty_sol(2, 4));
    assert!(
        !rep_2d.passed
            && matches!(
                rep_2d.status,
                VerifyStatus::UncoveredGap | VerifyStatus::UnresolvedCoverage
            ),
        "empty partition on 100% feasible boxed large-RHS problem must never pass: {rep_2d:?}"
    );

    // (1b) Unboxed large-RHS variant (where b0 = 1e5 < 5e6): per-column balance must still reject
    // any unbalanced Farkas ray in original space without relying on box magnitude.
    let raw_2d_unboxed = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0e15, 1.0],
        b: vec![0.0, -5.0e6],
        b_th: vec![0.0, -5.0e6],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let dom_2d_u = RawNormDomain::from_raw(&raw_2d_unboxed);
    let a_norms_2d_u = vec![1.0, (1.0e15_f64).hypot(1.0)];
    let is_eq_2d_u = vec![true, false];
    let audit_unboxed = audit_primal_feasibility_and_farkas(
        &raw_2d_unboxed,
        &dom_2d_u,
        &a_norms_2d_u,
        &is_eq_2d_u,
        &[0.0],
        true,
        None,
    );
    assert!(
        !matches!(audit_unboxed, PrimalFeasAudit::Infeasible { .. }),
        "unboxed large-RHS column-imbalance feasible point must not audit Infeasible"
    );
    let rep_2d_u = verify_solution(&raw_2d_unboxed, &empty_sol(2, 2));
    assert!(
        !rep_2d_u.passed
            && matches!(
                rep_2d_u.status,
                VerifyStatus::UncoveredGap | VerifyStatus::UnresolvedCoverage
            ),
        "empty partition on 100% feasible unboxed large-RHS problem must never pass: {rep_2d_u:?}"
    );

    // (2) 3D equality-reduced column-imbalance problem (100% feasible: z = [0, 0, -5e6]):
    //   z_0 = 0
    //   z_1 <= 0, -z_1 <= 0
    //   1e15 * z_1 + z_2 <= -5e6
    //   -2e7 <= z_2 <= 2e7
    let raw_3d = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0; 3],
        f_th: vec![0.0; 3],
        a: vec![
            1.0, 0.0, 0.0, // z_0 = 0
            0.0, 1.0, 0.0, // z_1 <= 0
            0.0, -1.0, 0.0, // -z_1 <= 0
            0.0, 1.0e15, 1.0, // 1e15 * z_1 + z_2 <= -5e6
            0.0, 0.0, 1.0, // z_2 <= 2e7
            0.0, 0.0, -1.0, // -z_2 <= 2e7
        ],
        b: vec![0.0, 0.0, 0.0, -5.0e6, 2.0e7, 2.0e7],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let dom_3d = RawNormDomain::from_raw(&raw_3d);
    let a_norms_3d: Vec<f64> = (0..raw_3d.m)
        .map(|i| {
            let r = &raw_3d.a[i * 3..(i + 1) * 3];
            r[0].hypot(r[1].hypot(r[2]))
        })
        .collect();
    let is_eq_3d = vec![true, false, false, false, false, false];
    let eq_red = EqReduction::try_build(&raw_3d, &dom_3d)
        .expect("well-conditioned single equality z_0 = 0 builds EqReduction");
    let red_verdict =
        eq_red.audit_point(&raw_3d, &dom_3d, &a_norms_3d, &is_eq_3d, &[0.0], true, None);
    assert!(
        !matches!(red_verdict, Some(PrimalFeasAudit::Infeasible { .. })),
        "EqReduction::audit_point must never certify Infeasible on feasible 3D column-imbalance problem"
    );
    let full_verdict = audit_primal_feasibility_with_eq_reduction(
        &raw_3d,
        &dom_3d,
        &a_norms_3d,
        &is_eq_3d,
        Some(&eq_red),
        &[0.0],
        true,
        None,
    );
    assert!(
        !matches!(full_verdict, PrimalFeasAudit::Infeasible { .. }),
        "audit_primal_feasibility_with_eq_reduction must never certify Infeasible on feasible 3D problem"
    );
    let rep_3d = verify_solution(&raw_3d, &empty_sol(3, 6));
    assert!(
        !rep_3d.passed
            && matches!(
                rep_3d.status,
                VerifyStatus::UncoveredGap | VerifyStatus::UnresolvedCoverage
            ),
        "empty partition on 100% feasible 3D column-imbalance problem must never pass: {rep_3d:?}"
    );
}

#[test]
fn non_axis_aligned_narrow_infeasible_triangles_certify_infeasible() {
    use crate::geometry::{audit_primal_feasibility_and_farkas, PrimalFeasAudit, RawNormDomain};

    let cases = [
        ("scale_1e4_gap_1e-7", 1.0e4_f64, 1.0e-7_f64),
        ("scale_1e12_gap_1", 1.0e12_f64, 1.0_f64),
    ];

    for (label, rhs_scale, gap) in cases {
        // Well-conditioned 2D infeasible triangle:
        //   z_0 <= R, z_1 <= R, -0.3 * z_0 - 0.7 * z_1 <= -R - gap
        // Exact Farkas ray y = [0.3, 0.7, 1.0] gives A^T y = 0 and y^T b = -gap < 0.
        let raw = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0, 0.0, 1.0, -0.3, -0.7],
            b: vec![rhs_scale, rhs_scale, -(rhs_scale + gap)],
            b_th: vec![0.0; 3],
            thmin: vec![0.0],
            thmax: vec![0.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let dom = RawNormDomain::from_raw(&raw);
        let a_norms: Vec<f64> = (0..raw.m)
            .map(|i| {
                let r = &raw.a[i * 2..(i + 1) * 2];
                r[0].hypot(r[1])
            })
            .collect();
        let is_eq = vec![false; 3];
        let audit =
            audit_primal_feasibility_and_farkas(&raw, &dom, &a_norms, &is_eq, &[0.0], true, None);
        assert!(
            matches!(audit, PrimalFeasAudit::Infeasible { .. }),
            "{label}: well-conditioned narrow infeasible triangle must certify Infeasible"
        );

        let empty_sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 3,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![0.0],
            n_regions: 0,
            region_halfspace_offsets: vec![0],
            a_reg: Vec::new(),
            b_reg: Vec::new(),
            cheb_centers: Vec::new(),
            cheb_radii_norm: Vec::new(),
            region_flags: Vec::new(),
            active_offsets: vec![0],
            active_indices: Vec::new(),
            f_z: Vec::new(),
            g_z: Vec::new(),
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let rep = verify_solution(&raw, &empty_sol);
        assert!(
            rep.passed && rep.status == VerifyStatus::Pass,
            "{label}: empty partition on strictly infeasible triangle must verify Pass (not UnresolvedCoverage): {rep:?}"
        );
    }

    // Parameter-varying 1D non-axis-aligned infeasible triangle over theta in [0.0, 1.0]:
    //   z_0 <= 1e4, z_1 <= 1e4, -0.3 * z_0 - 0.7 * z_1 <= -1e4 - 1e-3 - 1e-2 * theta
    // Must emit a valid separating Farkas cut and pass 0-region domain verification.
    let raw_1d = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0, -0.3, -0.7],
        b: vec![1.0e4, 1.0e4, -(1.0e4 + 1.0e-3)],
        b_th: vec![0.0, 0.0, -1.0e-2],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let dom_1d = RawNormDomain::from_raw(&raw_1d);
    let a_norms_1d: Vec<f64> = (0..raw_1d.m)
        .map(|i| {
            let r = &raw_1d.a[i * 2..(i + 1) * 2];
            r[0].hypot(r[1])
        })
        .collect();
    let audit_1d = audit_primal_feasibility_and_farkas(
        &raw_1d,
        &dom_1d,
        &a_norms_1d,
        &[false; 3],
        &[0.5],
        true,
        None,
    );
    assert!(
        matches!(
            audit_1d,
            PrimalFeasAudit::Infeasible {
                farkas_cut_norm: Some(_)
            }
        ),
        "1D parameter-varying non-axis-aligned triangle must certify Infeasible with Farkas cut"
    );
    let empty_1d = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 3,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.5],
        theta_scale: vec![0.5],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let rep_1d = verify_solution(&raw_1d, &empty_1d);
    assert!(
        rep_1d.passed && rep_1d.status == VerifyStatus::Pass,
        "1D parameter-varying infeasible triangle must verify Pass on empty partition: {rep_1d:?}"
    );

    // Feasible control at scale 1e12 (gap = 0, exact vertex z = (1e12, 1e12)):
    // must NOT be falsely classified Infeasible by rounding noise.
    let raw_feas_1e12 = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0, -0.3, -0.7],
        b: vec![1.0e12, 1.0e12, -1.0e12],
        b_th: vec![0.0; 3],
        thmin: vec![0.0],
        thmax: vec![0.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let dom_f = RawNormDomain::from_raw(&raw_feas_1e12);
    let audit_f = audit_primal_feasibility_and_farkas(
        &raw_feas_1e12,
        &dom_f,
        &a_norms_1d,
        &[false; 3],
        &[0.0],
        true,
        None,
    );
    assert!(
        matches!(audit_f, PrimalFeasAudit::Feasible),
        "exact feasible vertex at scale 1e12 must certify Feasible (never false Infeasible)"
    );
}

#[test]
fn sparse_tiny_column_bounded_farkas_ray_and_tight_bound_guard() {
    use crate::geometry::{
        audit_primal_feasibility_and_farkas, repair_farkas_ray_cold, PrimalFeasAudit, RawNormDomain,
    };

    let make_empty_sol = |n: usize, m: usize, c: f64, s: f64| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n,
        m,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![c],
        theta_scale: vec![s],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // (1) Sparse tiny-entry bounded column (both exact singleton bounds and rotated near-singleton
    // octagon bounds with ~1e-16 trigonometric off-diagonal entries):
    //   z_0 <= 1, z_1 <= 1
    //   -0.3 * z_0 - 0.7 * z_1 + 1e-7 * z_2 <= -1 - 1e-6 - 1e-2 * theta
    //   -0.3 * z_0 - 0.7 * z_1 - 1e-7 * z_2 <= -1 - 1e-6 - 1e-2 * theta
    //   +6.123e-17 * z_1 + 1.0 * z_2 <= 1,  -6.123e-17 * z_1 - 1.0 * z_2 <= 1
    // Strictly infeasible for all theta in [0.0, 1.0]; tiny O(1e-16) simplex cancellation error on
    // column 2 has |g_2|/col_abs ~ 1e-9 > 1e-10, yet adding dy >= 0 on the actual bound row for z_2
    // produces an exact dual-cone Farkas certificate.
    let trig_eps = std::f64::consts::FRAC_PI_2.cos();
    let raw_sparse = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0; 3],
        f_th: vec![0.0; 3],
        a: vec![
            1.0, 0.0, 0.0, // z_0 <= 1
            0.0, 1.0, 0.0, // z_1 <= 1
            -0.3, -0.7, 1.0e-7, // coupled row +1e-7 z_2
            -0.3, -0.7, -1.0e-7, // coupled row -1e-7 z_2
            0.0, trig_eps, 1.0, // near-singleton upper bound on z_2
            0.0, -trig_eps, -1.0, // near-singleton lower bound on z_2
        ],
        b: vec![1.0, 1.0, -1.0 - 1.0e-6, -1.0 - 1.0e-6, 1.0, 1.0],
        b_th: vec![0.0, 0.0, -1.0e-2, -1.0e-2, 0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let dom_sp = RawNormDomain::from_raw(&raw_sparse);
    let a_norms_sp: Vec<f64> = (0..raw_sparse.m)
        .map(|i| {
            let r = &raw_sparse.a[i * 3..(i + 1) * 3];
            r[0].hypot(r[1].hypot(r[2]))
        })
        .collect();
    let audit_sp = audit_primal_feasibility_and_farkas(
        &raw_sparse,
        &dom_sp,
        &a_norms_sp,
        &[false; 6],
        &[0.5],
        true,
        None,
    );
    assert!(
        matches!(
            audit_sp,
            PrimalFeasAudit::Infeasible {
                farkas_cut_norm: Some(_)
            }
        ),
        "sparse tiny-entry bounded-column infeasible problem must certify Infeasible with Farkas cut"
    );
    let rep_sp = verify_solution(&raw_sparse, &make_empty_sol(3, 6, 0.5, 0.5));
    assert!(
        rep_sp.passed && rep_sp.status == VerifyStatus::Pass,
        "empty partition on sparse tiny-entry bounded-column infeasible problem must verify Pass: {rep_sp:?}"
    );

    // (2) Tight large-bound feasible counterexample:
    //   z_0 = 0
    //   1e15 * z_0 + z_1 <= -5e6
    //   -5_000_001.0 <= z_1 <= 5_000_001.0
    // Strictly feasible at z = (0, -5e6) with only 1.0 slack to the lower bound!
    // Cancelling g_1 = 1e-15 against `-z_1 <= 5_000_001` shifts y^T b from -5e-9 to +1e-15 > 0,
    // so bound-row repair MUST NEVER certify false Infeasible.
    let raw_tight_feas = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0e15, 1.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.0, -5.0e6, 5_000_001.0, 5_000_001.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let dom_tf = RawNormDomain::from_raw(&raw_tight_feas);
    let a_norms_tf: Vec<f64> = (0..raw_tight_feas.m)
        .map(|i| {
            let r = &raw_tight_feas.a[i * 2..(i + 1) * 2];
            r[0].hypot(r[1])
        })
        .collect();
    let is_eq_tf = vec![true, false, false, false];
    let audit_tf = audit_primal_feasibility_and_farkas(
        &raw_tight_feas,
        &dom_tf,
        &a_norms_tf,
        &is_eq_tf,
        &[0.0],
        true,
        None,
    );
    assert!(
        !matches!(audit_tf, PrimalFeasAudit::Infeasible { .. }),
        "tight large-bound feasible counterexample must NEVER be misclassified Infeasible"
    );
    let rep_tf = verify_solution(&raw_tight_feas, &make_empty_sol(2, 4, 0.0, 1.0));
    assert!(
        !rep_tf.passed
            && matches!(
                rep_tf.status,
                VerifyStatus::UncoveredGap | VerifyStatus::UnresolvedCoverage
            ),
        "forged empty partition on tight large-bound feasible problem must NEVER pass: {rep_tf:?}"
    );

    // (3) Twin genuinely infeasible control where lower bound tightens to `-4_999_999.0`:
    //   z_0 = 0, 1e15 * z_0 + z_1 <= -5e6, -z_1 <= 4_999_999.0 (infeasible by 1.0).
    // Bound-row repair adds dy = 1e-15 on `-z_1 <= 4_999_999.0` giving y^T b = -1e-15;
    // with a 1e3 infeasibility gap (`-z_1 <= 4_999_000.0`), y^T b = -1e-12 < -1e-14 * s_ray
    // cleanly certifies exact Infeasible!
    let mut raw_tight_infeas = raw_tight_feas.clone();
    raw_tight_infeas.b[3] = 4_999_000.0;
    raw_tight_infeas.thmin = vec![0.0];
    raw_tight_infeas.thmax = vec![0.0];
    let dom_ti = RawNormDomain::from_raw(&raw_tight_infeas);
    let audit_ti = audit_primal_feasibility_and_farkas(
        &raw_tight_infeas,
        &dom_ti,
        &a_norms_tf,
        &is_eq_tf,
        &[0.0],
        true,
        None,
    );
    assert!(
        matches!(audit_ti, PrimalFeasAudit::Infeasible { .. }),
        "tightly conflicting bounded-column infeasible control must certify Infeasible"
    );
    let rep_ti = verify_solution(&raw_tight_infeas, &make_empty_sol(2, 4, 0.0, 0.0));
    assert!(
        rep_ti.passed && rep_ti.status == VerifyStatus::Pass,
        "empty partition on strictly infeasible bounded-column control must verify Pass: {rep_ti:?}"
    );

    // (4) Direct unit check on `repair_farkas_ray_cold`:
    // (4a) Perturbed ray on `raw_sparse` with `g_2 = +1.2e-16, col_abs_2 = 1e-7` (`ratio = 1.2e-9 > 1e-10`)
    //      must be repaired via near-singleton bound row 5 into an exact dual-cone certificate.
    let rhs_sp: Vec<f64> = (0..6)
        .map(|i| raw_sparse.b[i] + raw_sparse.b_th[i] * 0.5)
        .collect();
    let mut y_pert = vec![0.3_f64, 0.7, 0.5 + 1.2e-9, 0.5 - 1.2e-9, 0.0, 0.0];
    let w_pert: f64 = y_pert
        .iter()
        .zip(&a_norms_sp)
        .map(|(y, a)| y.abs() * a)
        .sum();
    let repaired = repair_farkas_ray_cold(
        &raw_sparse,
        &a_norms_sp,
        &[false; 6],
        &rhs_sp,
        &mut y_pert,
        w_pert,
    );
    assert!(
        repaired.is_some_and(|(yb, _)| yb < -1.0e-3)
            && y_pert[5] > 0.0
            && y_pert.iter().all(|&v| v >= 0.0),
        "near-singleton bound cancellation must repair O(1e-16) tiny-column residual into nonnegative ray"
    );

    // (4b) Fake column-imbalance ray `y = [-1.0, 1e-15, 0.0, 0.0]` on `raw_tight_feas`
    //      must be rejected (`None`) because cancelling `g_1` against `-z_1 <= 5_000_001` flips `y^T b > 0`.
    let mut y_fake = vec![-1.0_f64, 1.0e-15, 0.0, 0.0];
    let w_fake: f64 = y_fake
        .iter()
        .zip(&a_norms_tf)
        .map(|(y, a)| y.abs() * a)
        .sum();
    let rejected = repair_farkas_ray_cold(
        &raw_tight_feas,
        &a_norms_tf,
        &is_eq_tf,
        &raw_tight_feas.b,
        &mut y_fake,
        w_fake,
    );
    assert!(
        rejected.is_none(),
        "bound-row repair must reject fake ray on tight large-bound feasible problem"
    );
}

#[test]
fn test_verify_checks_expected_output_map_strictly() {
    let raw = empqp_core::types::MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 8],
        thmin: vec![-2.0, -2.0],
        thmax: vec![2.0, 2.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let om_true = empqp_core::types::OutputMap {
        ny: 1,
        c: vec![1.0, 2.0],
        d: vec![0.5],
    };
    let settings = empqp_core::types::SolveSettings {
        output: empqp_core::types::OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: Some(om_true.clone()),
        },
        ..empqp_core::types::SolveSettings::default()
    };
    let sol = empqp_offline::solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, empqp_core::types::SolveStatus::Solved);

    // Matching expected_output_map passes.
    let rep_ok = crate::verify_solution_with_config(
        &raw,
        &sol,
        &crate::VerifyConfig {
            expected_output_map: Some(om_true),
            ..crate::VerifyConfig::default()
        },
    );
    assert!(rep_ok.passed, "matching output_map must pass: {rep_ok:?}");

    // None expected_output_map (e.g. .mpqpbin reload) remains accepted.
    assert!(verify_solution(&raw, &sol).passed);

    // Wrong C, wrong d, and wrong ny must all fail.
    for (tag, bad_om) in [
        (
            "wrong_c",
            empqp_core::types::OutputMap {
                ny: 1,
                c: vec![99.0, -50.0],
                d: vec![0.5],
            },
        ),
        (
            "wrong_d",
            empqp_core::types::OutputMap {
                ny: 1,
                c: vec![1.0, 2.0],
                d: vec![999.0],
            },
        ),
        (
            "wrong_ny",
            empqp_core::types::OutputMap {
                ny: 2,
                c: vec![1.0, 0.0, 0.0, 1.0],
                d: vec![0.0, 0.0],
            },
        ),
    ] {
        let rep_bad = crate::verify_solution_with_config(
            &raw,
            &sol,
            &crate::VerifyConfig {
                expected_output_map: Some(bad_om),
                ..crate::VerifyConfig::default()
            },
        );
        assert!(
            !rep_bad.passed,
            "mismatched output_map ({tag}) must fail verify, got {rep_bad:?}"
        );
    }
}

#[test]
fn test_verify_extreme_off_center_domain_aux_duals_and_value_fn() {
    for offset in [1.0e6_f64, 1.0e6_f64 + 0.3] {
        let raw = empqp_core::types::MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![200.0 * offset],
            f_th: vec![-200.0],
            a: vec![1.0, -1.0],
            b: vec![1.0, 1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![offset],
            thmax: vec![offset + 1.0e-2],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let om = empqp_core::types::OutputMap {
            ny: 1,
            c: vec![3.0],
            d: vec![-0.25],
        };
        let settings = empqp_core::types::SolveSettings {
            output: empqp_core::types::OutputOptions {
                compute_primal_laws: true,
                compute_duals: true,
                compute_value_fn: true,
                output_map: Some(om.clone()),
            },
            ..empqp_core::types::SolveSettings::default()
        };
        let sol = empqp_offline::solve_with_settings(&raw, &settings);
        assert_eq!(sol.status, empqp_core::types::SolveStatus::Solved);
        assert_eq!(sol.n_regions, 2);
        let rep = crate::verify_solution_with_config(
            &raw,
            &sol,
            &crate::VerifyConfig {
                expected_output_map: Some(om),
                ..crate::VerifyConfig::default()
            },
        );
        assert!(
            rep.passed,
            "off-center domain (offset={offset}) aux duals/value_fn/output_map must verify: {rep:?}"
        );
        assert!(
            rep.max_kkt_err < 1e-11,
            "max_kkt_err={:.3e}",
            rep.max_kkt_err
        );
    }

    // 2D off-center high-cancellation test (verifies 106-bit EFT `eval_primal` in aux synthesis & verify).
    let off = 1.0e6_f64 + 0.3;
    let raw2 = empqp_core::types::MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-500.0, 500.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 8],
        thmin: vec![off, off],
        thmax: vec![off + 1.0e-2, off + 1.0e-2],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let settings2 = empqp_core::types::SolveSettings {
        output: empqp_core::types::OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: Some(empqp_core::types::OutputMap {
                ny: 1,
                c: vec![1.0, -0.5],
                d: vec![0.25],
            }),
        },
        ..empqp_core::types::SolveSettings::default()
    };
    let sol2 = empqp_offline::solve_with_settings(&raw2, &settings2);
    assert_eq!(sol2.status, empqp_core::types::SolveStatus::Solved);
    let rep2 = crate::verify_solution_with_config(
        &raw2,
        &sol2,
        &crate::VerifyConfig {
            expected_output_map: settings2.output.output_map.clone(),
            ..crate::VerifyConfig::default()
        },
    );
    assert!(
        rep2.passed,
        "2D off-center 1e7+0.3 aux duals/value_fn/output_map must verify: {rep2:?}"
    );
    assert!(
        rep2.max_kkt_err < 1e-11,
        "2D max_kkt_err={:.3e}",
        rep2.max_kkt_err
    );

    // Fixed-dimension tolerance inflation guard: huge cancelling fixed-dim aux tamper must be rejected.
    let raw_fix = empqp_core::types::MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0, 1.0],
        thmax: vec![1.0, 1.0], // dim 1 fixed at 1.0
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let om_fix = empqp_core::types::OutputMap {
        ny: 1,
        c: vec![1.0],
        d: vec![0.0],
    };
    let sol_fix = empqp_offline::solve_with_settings(
        &raw_fix,
        &empqp_core::types::SolveSettings {
            output: empqp_core::types::OutputOptions {
                compute_primal_laws: true,
                compute_duals: false,
                compute_value_fn: true,
                output_map: Some(om_fix.clone()),
            },
            ..empqp_core::types::SolveSettings::default()
        },
    );
    assert_eq!(sol_fix.status, empqp_core::types::SolveStatus::Solved);
    let mut bad_omap_sol = sol_fix.clone();
    {
        let aux = bad_omap_sol.aux.as_mut().unwrap();
        aux.out_f[1] = 1e18; // unchecked fixed dim 1 (1 ULP = 128)
        aux.out_g[0] = -1e18 + 256.0; // exact +256 offset; would slip past uncapped 4*eps*2e18 ~ 1776
    }
    let rep_bad_omap = crate::verify_solution_with_config(
        &raw_fix,
        &bad_omap_sol,
        &crate::VerifyConfig {
            expected_output_map: Some(om_fix),
            ..crate::VerifyConfig::default()
        },
    );
    assert!(
        !rep_bad_omap.passed,
        "fixed-dim 1e18 cancelling tamper on output_map must be rejected: {rep_bad_omap:?}"
    );
    let mut bad_val_sol = sol_fix.clone();
    {
        let aux = bad_val_sol.aux.as_mut().unwrap();
        aux.val_c[1] = 1e18; // unchecked fixed dim 1
        aux.val_d[0] = -1e18 + 256.0; // exact +256 offset; would slip past uncapped 4*eps*2e18 ~ 1776
    }
    let rep_bad_val = crate::verify_solution(&raw_fix, &bad_val_sol);
    assert!(
        !rep_bad_val.passed,
        "fixed-dim 1e18 cancelling tamper on value_fn must be rejected: {rep_bad_val:?}"
    );

    // Fixed-dim gradient tamper on `val_q[0,1]` + `val_c[0]` must also be rejected!
    let mut bad_grad_sol = sol_fix;
    {
        let aux = bad_grad_sol.aux.as_mut().unwrap();
        aux.val_q[1] = 1e16;
        aux.val_q[2] = 1e16;
        aux.val_c[0] = -1e16 + 100.0;
    }
    let rep_bad_grad = crate::verify_solution(&raw_fix, &bad_grad_sol);
    assert!(
        !rep_bad_grad.passed,
        "fixed-dim 1e16 cancelling tamper on value_fn gradient must be rejected: {rep_bad_grad:?}"
    );

    // Legitimate large fixed-dim parameter (`1e9` / `1e12`) with non-zero `F_th[:, fixed]` must
    // fold cleanly into constants and pass both `duals` and `value_fn` verification!
    for big_fixed in [1.0e9_f64, 1.0e12_f64] {
        let raw_big_fix = empqp_core::types::MpqpRaw {
            n: 1,
            m: 2,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0],
            f: vec![-big_fixed - 0.6],
            f_th: vec![-1.0, 1.0],
            a: vec![1.0, -1.0],
            b: vec![0.4, 10.0],
            b_th: vec![0.0; 4],
            thmin: vec![-1.0, big_fixed],
            thmax: vec![1.0, big_fixed],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let sol_big_fix = empqp_offline::solve_with_settings(
            &raw_big_fix,
            &empqp_core::types::SolveSettings {
                output: empqp_core::types::OutputOptions {
                    compute_primal_laws: true,
                    compute_duals: true,
                    compute_value_fn: true,
                    output_map: None,
                },
                ..empqp_core::types::SolveSettings::default()
            },
        );
        assert_eq!(sol_big_fix.status, empqp_core::types::SolveStatus::Solved);
        let rep_bf = crate::verify_solution(&raw_big_fix, &sol_big_fix);
        assert!(
            rep_bf.passed,
            "large fixed-dim {big_fixed:e} with duals+value_fn must pass: {rep_bf:?}"
        );
    }

    // `r_check` quantization clamp must NEVER collapse a small positive radius to 0 and let a
    // corrupted slope (`F_z = -1e6`) slip through when `cheb_center` is forged onto a boundary!
    let raw_small_r = empqp_core::types::MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![1.0e6],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![5.0e-10, 10.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![1.0e6],
        thmax: vec![1.0e6 + 1.0e-2],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let mut sol_sr = empqp_offline::solve_with_settings(
        &raw_small_r,
        &empqp_core::types::SolveSettings {
            min_norm_radius: 1.0e-8,
            ..empqp_core::types::SolveSettings::default()
        },
    );
    assert_eq!(sol_sr.status, empqp_core::types::SolveStatus::Solved);
    assert!(sol_sr.n_regions >= 2);
    // Find the small region near theta=1e6, move cheb_center onto left wall, and corrupt its slope.
    let small_idx = (0..sol_sr.n_regions)
        .min_by(|&a, &b| {
            sol_sr.cheb_radii_norm[a]
                .partial_cmp(&sol_sr.cheb_radii_norm[b])
                .unwrap()
        })
        .unwrap();
    sol_sr.cheb_centers[small_idx] = 1.0e6;
    sol_sr.f_z[small_idx] = -1.0e6;
    sol_sr.g_z[small_idx] = 1.0e12;
    let rep_forged = crate::verify_solution(&raw_small_r, &sol_sr);
    assert!(
        !rep_forged.passed,
        "forged boundary center + corrupted slope must NEVER collapse r_check to 0 and pass: {rep_forged:?}"
    );

    // `eval_objective` must not swallow `+Inf` in `sum_lo` as `0.0` under exact binary-power H*z cancellation.
    let big = 2.0_f64.powi(460);
    let mid = 2.0_f64.powi(130);
    let zbig = 2.0_f64.powi(530);
    let raw_inf = empqp_core::types::MpqpRaw {
        n: 3,
        m: 0,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![big, mid, -big, mid, big, -big, -big, -big, 2.0 * big],
        f: vec![0.0; 3],
        f_th: vec![0.0; 3],
        a: vec![],
        b: vec![],
        b_th: vec![],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let obj_inf = raw_inf.eval_objective(&[zbig, zbig, zbig], &[0.5]);
    assert!(
        obj_inf.is_infinite() && obj_inf.is_sign_positive(),
        "eval_objective must return +Inf (not 0.0), got {obj_inf:e}"
    );

    // Round 3 security/numerical regressions:
    // (a) Anti-symmetric `val_q` on free 2D box must NEVER inflate center tolerance to hide `val_d` tamper.
    let raw_free2 = empqp_core::types::MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 8],
        thmin: vec![0.1, 0.1],
        thmax: vec![2.0, 2.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let mut sol_asym = empqp_offline::solve_with_settings(
        &raw_free2,
        &empqp_core::types::SolveSettings {
            output: empqp_core::types::OutputOptions {
                compute_primal_laws: true,
                compute_duals: false,
                compute_value_fn: true,
                output_map: None,
            },
            ..empqp_core::types::SolveSettings::default()
        },
    );
    assert_eq!(sol_asym.status, empqp_core::types::SolveStatus::Solved);
    {
        let aux = sol_asym.aux.as_mut().unwrap();
        let big_m = 2.0_f64.powi(100);
        aux.val_q[1] += big_m;
        aux.val_q[2] -= big_m;
        aux.val_d[0] += 1.0e10;
    }
    let rep_asym = crate::verify_solution(&raw_free2, &sol_asym);
    assert!(
        !rep_asym.passed,
        "anti-symmetric val_q + val_d tamper must be rejected: {rep_asym:?}"
    );

    // (b) Coordinated symmetric `val_q[free, fixed]` + `val_c[free]` must NEVER inflate center tolerance.
    let raw_coord_fix = empqp_core::types::MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0; 4],
        thmin: vec![0.0, 1.0],
        thmax: vec![2.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let mut sol_cf = empqp_offline::solve_with_settings(
        &raw_coord_fix,
        &empqp_core::types::SolveSettings {
            output: empqp_core::types::OutputOptions {
                compute_primal_laws: true,
                compute_duals: false,
                compute_value_fn: true,
                output_map: None,
            },
            ..empqp_core::types::SolveSettings::default()
        },
    );
    assert_eq!(sol_cf.status, empqp_core::types::SolveStatus::Solved);
    {
        let aux = sol_cf.aux.as_mut().unwrap();
        let big_m = 2.0_f64.powi(80);
        aux.val_q[1] += big_m;
        aux.val_q[2] += big_m;
        aux.val_c[0] -= big_m;
        aux.val_d[0] += 50_000.0;
    }
    let rep_cf = crate::verify_solution(&raw_coord_fix, &sol_cf);
    assert!(
        !rep_cf.passed,
        "coordinated symmetric val_q[free,fixed] + val_c[free] + val_d tamper must be rejected: {rep_cf:?}"
    );

    // (c) High-gain small-box `F = -1e154, th in [-1e-100, 1e-100]`: genuine Q=-1e308 passes,
    //     zeroed `val_q = 0.0` must be rejected (no `+Inf` `q_tol` bypass).
    let raw_huge_f = empqp_core::types::MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0e154],
        a: vec![1.0, -1.0],
        b: vec![1.0e100, 1.0e100],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0e-100],
        thmax: vec![1.0e-100],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let mut sol_hf = empqp_offline::solve_with_settings(
        &raw_huge_f,
        &empqp_core::types::SolveSettings {
            output: empqp_core::types::OutputOptions {
                compute_primal_laws: true,
                compute_duals: false,
                compute_value_fn: true,
                output_map: None,
            },
            ..empqp_core::types::SolveSettings::default()
        },
    );
    assert_eq!(sol_hf.status, empqp_core::types::SolveStatus::Solved);
    assert!(
        crate::verify_solution(&raw_huge_f, &sol_hf).passed,
        "legitimate huge-F small-box value_fn must pass"
    );
    sol_hf.aux.as_mut().unwrap().val_q[0] = 0.0;
    let rep_hf_bad = crate::verify_solution(&raw_huge_f, &sol_hf);
    assert!(
        !rep_hf_bad.passed,
        "zeroed val_q on huge-F problem must be rejected: {rep_hf_bad:?}"
    );

    // (d) High-cancellation Hessian `H = [[1e11+0.3, 1e11+0.3], [1e11+0.3, 1e11+1.3]]` must pass
    //     `verify` with `compute_value_fn=true` (106-bit EFT `g_z_c`/`hf`/`grad_ref`/`q_ref`).
    let hb = 1.0e11_f64 + 0.3;
    let raw_hc = empqp_core::types::MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![hb, hb, hb, hb + 1.0],
        f: vec![0.0, 1.3],
        f_th: vec![0.0, 1.0],
        a: vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
        b: vec![5.0; 4],
        b_th: vec![0.0; 4],
        thmin: vec![-0.5],
        thmax: vec![0.5],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_hc = empqp_offline::solve_with_settings(
        &raw_hc,
        &empqp_core::types::SolveSettings {
            output: empqp_core::types::OutputOptions {
                compute_primal_laws: true,
                compute_duals: true,
                compute_value_fn: true,
                output_map: None,
            },
            ..empqp_core::types::SolveSettings::default()
        },
    );
    assert_eq!(sol_hc.status, empqp_core::types::SolveStatus::Solved);
    let rep_hc = crate::verify_solution(&raw_hc, &sol_hc);
    assert!(
        rep_hc.passed,
        "high-cancellation Hessian 1e11+0.3 with duals+value_fn must pass verify: {rep_hc:?}"
    );
}
