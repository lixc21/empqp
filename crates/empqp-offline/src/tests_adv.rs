//! Adversarial completeness, thin-sliver traversal, degeneracy, symmetry, and PSD/mpLP test suite.
//!
//! # Architectural Boundary
//! Stress-tests exact active-set graph completeness across sub-cutoff (`Thin` / `ZeroOrSubEps`) slivers,
//! primal and dual degeneracies, Caratheodory ray rescue, outer-halfspace Chebyshev boundary certificates,
//! variable/parameter presolve decompositions, signed-permutation symmetry orbits, and multi-threaded
//! PSD / mpLP equivalence.
//!
//! # Primary Coverage Areas
//! - Sandwiched 1D/2D/3D thin-sliver chains and saturated active-set barriers.
//! - Facet Chebyshev anchors and lifted outer-halfspace boundary certifications (`ray_rescue`).
//! - Multi-dimensional PSD and pure mpLP single-thread vs multi-thread determinism.

use empqp_core::linalg::neumaier_dot;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{ProblemClass, ResourceLimits, SolveStatus, R_MIN};
use empqp_online::OnlineSolver;

use crate::engine::solve_explicit;
use crate::graph::ExplorationCtx;
use crate::kkt::RowKind;
use crate::minrep::compute_minrep_f64;
use crate::tests::{make_raw, verify_solution_kkt_and_online};

// ---------------------------------------------------------------------------
// 1D 5-Interval Sandwiched Slivers, 2-Sliver Chain,
//       and Saturated `|S| == n` `ST_THIN` Barrier
// ---------------------------------------------------------------------------

#[test]
fn test_1d_five_interval_sandwiched_slivers() {
    let n = 4;
    let mut h = vec![0.0; n * n];
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
        a[i * n + i] = 1.0;
    }
    let raw = make_raw(
        n,
        n,
        1,
        h,
        vec![0.0; n],
        vec![-1.0; n],
        a,
        vec![0.5 - 3e-7, 0.5 - 2e-7, 0.5 + 2e-7, 0.5 + 3e-7],
        vec![0.0; n],
        vec![-1.0],
        vec![1.0],
    );

    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(
        sol.n_regions, 3,
        "must emit exact 3 kept regions R1, R2, R3 and omit both ST_THIN slivers"
    );
    assert!(
        sol.diagnostics.n_thin_traversed >= 2,
        "must traverse both ST_THIN slivers via Layer-1 (got {})",
        sol.diagnostics.n_thin_traversed
    );

    let mut active_sets: Vec<Vec<u32>> = (0..sol.n_regions)
        .map(|r| sol.region_active_set(r).to_vec())
        .collect();
    active_sets.sort();
    assert_eq!(
        active_sets,
        vec![vec![], vec![0, 1], vec![0, 1, 2, 3]],
        "exact R1={{}}, R2={{0,1}}, R3={{0,1,2,3}} must be discovered"
    );
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

#[test]
fn test_1d_two_consecutive_sliver_chain() {
    let n = 3;
    let mut h = vec![0.0; n * n];
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
        a[i * n + i] = 1.0;
    }
    let raw = make_raw(
        n,
        n,
        1,
        h,
        vec![0.0; n],
        vec![-1.0; n],
        a,
        vec![0.4 - 1e-7, 0.4, 0.4 + 1e-7],
        vec![0.0; n],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(
        sol.n_regions, 2,
        "must discover R1 and R2 across 2-sliver chain"
    );
    assert_eq!(sol.diagnostics.n_thin_traversed, 2);
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

#[test]
fn test_1d_saturated_thin_barrier_and_zero_vol_face() {
    let raw = make_raw(
        1,
        4,
        1,
        vec![1.0],
        vec![-10.0],
        vec![0.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![-(0.5 - 5e-8), 0.0, 0.5 + 5e-8, -0.5 * (0.5 - 5e-8)],
        vec![1.0, 0.0, -1.0, 0.5],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 2, "R1={{0}} and R2={{2}} must both be found");
    assert_eq!(sol.diagnostics.zero_vol_expanded, 0);
    assert_eq!(sol.diagnostics.inward_probes, 0);

    let mut sets: Vec<Vec<u32>> = (0..sol.n_regions)
        .map(|r| sol.region_active_set(r).to_vec())
        .collect();
    sets.sort();
    assert_eq!(sets, vec![vec![0], vec![2]]);
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

// ---------------------------------------------------------------------------
// 2D Oblique-Sliver, ST_LICQ + r=0 Face, and Terminal Boundary Probe
// ---------------------------------------------------------------------------

#[test]
fn test_2d_oblique_sliver_sandwich() {
    let n = 4;
    let mut h = vec![0.0; n * n];
    let mut a = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * 2];
    for i in 0..n {
        h[i * n + i] = 1.0;
        a[i * n + i] = 1.0;
        f_th[i * 2] = -0.6;
        f_th[i * 2 + 1] = -0.8;
    }
    let raw = make_raw(
        n,
        n,
        2,
        h,
        vec![0.0; n],
        f_th,
        a,
        vec![0.3 - 3.3e-7, 0.3 - 2.5e-7, 0.3 + 2.5e-7, 0.3 + 3.3e-7],
        vec![0.0; n * 2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(
        sol.n_regions, 3,
        "must discover R1, R2 (oblique sandwiched), R3"
    );
    assert!(sol.diagnostics.n_thin_traversed >= 2);
    assert_eq!(sol.diagnostics.inward_probes, 0);
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

#[test]
fn test_2d_oblique_licq_and_zero_vol_ray_rescue() {
    let raw = make_raw(
        1,
        4,
        2,
        vec![1.0],
        vec![-10.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![-0.3, 0.3, 0.3, 0.0],
        vec![0.6, 0.8, -0.6, -0.8, -0.6, -0.8, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(
        sol.n_regions, 2,
        "both sides of oblique degenerate/LICQ ridge discovered"
    );
    assert_eq!(sol.diagnostics.zero_vol_expanded, 0);
    assert_eq!(sol.diagnostics.inward_probes, 0);
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

#[test]
fn test_terminal_boundary_probe_and_domain_bisection() {
    let t_split = 0.5;
    let t_end = 0.5 + 4.05e-5;
    let t_r2_start = 0.5 + 4.0e-5;
    let raw = make_raw(
        2,
        4,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![t_split, t_r2_start, t_end, 0.0],
        vec![0.0, 0.0, 0.0, -1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 2);
    assert_eq!(sol.diagnostics.inward_probes, 0);
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

// ---------------------------------------------------------------------------
// Obtuse-Facet Zero-LP `minrep`-Witness Anchor Test
// ---------------------------------------------------------------------------

#[test]
fn test_obtuse_facet_witness_anchor() {
    let a = vec![0.0, -1.0, 1.0, -5.0, -1.0, 4.0, 1.0, 0.0];
    let b = vec![0.0, 0.0, 0.1, 0.9];
    let kinds = vec![
        RowKind::Inactive(0),
        RowKind::Inactive(1),
        RowKind::Inactive(2),
        RowKind::DomainBox(0, 1),
    ];

    let cheb = empqp_core::lp::solve_chebyshev_ball_lp(&a, &b, None, 4, 2, true);
    assert_eq!(cheb.status, empqp_core::lp::ChebStatus::Optimal);
    assert!(cheb.radius > 1e-3);

    let mr = compute_minrep_f64(&a, &b, &kinds, 4, 2, &cheb.center, cheb.radius);
    assert_eq!(mr.facets.len(), 4);

    let mut found_obtuse = false;
    let dummy_raw = make_raw(
        1,
        1,
        2,
        vec![1.0],
        vec![0.0],
        vec![0.0, 0.0],
        vec![1.0],
        vec![1.0],
        vec![0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&dummy_raw).unwrap();
    let online = OnlineSolver::from_raw(&dummy_raw).unwrap();
    let limits = ResourceLimits::default();
    let mut ctx = ExplorationCtx::new(
        &prob,
        &online,
        R_MIN,
        true,
        &limits,
        std::time::Instant::now(),
        0,
        None,
    );

    for (f_idx, f) in mr.facets.iter().enumerate() {
        assert!(
            f.witness.is_some(),
            "every kept facet must export strict witness"
        );
        let dist = f.rhs - neumaier_dot(&f.normal, &cheb.center);
        let p_proj = vec![
            cheb.center[0] + dist * f.normal[0],
            cheb.center[1] + dist * f.normal[1],
        ];
        let proj_outside = mr
            .facets
            .iter()
            .enumerate()
            .any(|(k, fk)| k != f_idx && neumaier_dot(&fk.normal, &p_proj) >= fk.rhs - 1e-10);
        if proj_outside {
            found_obtuse = true;
        }
        let anchor = ctx
            .compute_facet_anchor(&cheb.center, cheb.radius, &mr.facets, f_idx)
            .expect("must find interior facet anchor");
        assert!((neumaier_dot(&f.normal, &anchor) - f.rhs).abs() <= 1e-11);
        for (k, fk) in mr.facets.iter().enumerate() {
            if k != f_idx {
                assert!(neumaier_dot(&fk.normal, &anchor) < fk.rhs - 1e-12);
            }
        }
    }
    assert!(
        found_obtuse,
        "test wedge must actually trigger obtuse projection"
    );
    assert_eq!(
        ctx.diag.facet_anchor_lp_fallbacks, 0,
        "obtuse facet anchor must use 0-LP minrep witness intersection"
    );
}

// ---------------------------------------------------------------------------
// Split-Facet Multi-Piece Coverage + Primal/Dual Degeneracy
// ---------------------------------------------------------------------------

#[test]
fn test_split_facet_multi_piece_coverage() {
    let raw = make_raw(
        2,
        3,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 4,
        "expected all split regions (got {})",
        sol.n_regions
    );
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    for &(t0, t1) in &[
        (-0.5, -0.5),
        (0.5, -0.5),
        (-0.5, 0.5),
        (0.5, 0.5),
        (0.5, -0.1),
        (0.5, 0.1),
    ] {
        let res = eval.evaluate(&[t0, t1]);
        assert_eq!(
            res.status,
            empqp_core::types::EvalStatus::HitExplicit,
            "point ({t0}, {t1}) uncovered in split-facet trap"
        );
    }
}

#[test]
fn test_dual_degeneracy_zero_multiplier_on_region() {
    let raw = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 2);
    verify_solution_kkt_and_online(&raw, &sol, 1e-9);
}

// ---------------------------------------------------------------------------
// `m > 64` (`ActiveSetKey::U128` tier)
// ---------------------------------------------------------------------------

#[test]
fn test_m_gt_64_u128_active_set_tier() {
    let m = 80;
    let mut a = Vec::with_capacity(m * 2);
    let mut b = Vec::with_capacity(m);
    for i in 0..m {
        let ang = 2.0 * std::f64::consts::PI * (i as f64) / (m as f64);
        a.push(ang.cos());
        a.push(ang.sin());
        b.push(0.5);
    }
    let raw = make_raw(
        2,
        m,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        a,
        b,
        vec![0.0; m * 2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 81,
        "expected >= 81 regions for 80-gon, got {}",
        sol.n_regions
    );
    verify_solution_kkt_and_online(&raw, &sol, 1e-8);
}

// ---------------------------------------------------------------------------
// PSD mpQP & Pure mpLP Canonical Minimum-Euclidean-Norm Suite
// ---------------------------------------------------------------------------

#[test]
fn test_psd_qp_and_pure_mplp_canonical_min_norm() {
    let raw_psd = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1.0, 0.0, 0.0, -1.0],
        vec![0.2, -0.5],
        vec![0.5, -1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol_psd = solve_explicit(&raw_psd);
    assert_eq!(sol_psd.status, SolveStatus::Solved);
    assert_eq!(sol_psd.problem_class, ProblemClass::PositiveSemidefiniteQp);
    assert!(sol_psd.n_regions >= 2);
    let online_psd = OnlineSolver::from_raw(&raw_psd).unwrap();
    let eval_psd = empqp_online::ExplicitEvaluator::new(sol_psd);
    for &th in &[-0.8, -0.2, 0.0, 0.6, 0.9] {
        let ev = eval_psd.evaluate(&[th]);
        assert_eq!(ev.status, empqp_core::types::EvalStatus::HitExplicit);
        let on = online_psd.solve_at(&[th]);
        assert_eq!(on.status, empqp_online::OnlineStatus::Optimal);
        for j in 0..2 {
            assert!(
                (ev.z[j] - on.z[j]).abs() <= 1e-8,
                "PSD min-norm mismatch at th={th}, dim={j}: exp={} vs on={}",
                ev.z[j],
                on.z[j]
            );
        }
    }

    let raw_lp = make_raw(
        2,
        4,
        1,
        vec![0.0; 4],
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        vec![1.0, 1.0, -0.5, 2.0],
        vec![0.0, 0.0, -1.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol_lp = solve_explicit(&raw_lp);
    assert_eq!(sol_lp.status, SolveStatus::Solved);
    assert_eq!(sol_lp.problem_class, ProblemClass::LinearProgram);
    assert_eq!(sol_lp.n_regions, 3, "expected [-1,-0.5], [-0.5,0], [0,1]");
    let online_lp = OnlineSolver::from_raw(&raw_lp).unwrap();
    let eval_lp = empqp_online::ExplicitEvaluator::new(sol_lp);
    for &th in &[-0.75, -0.25, 0.5] {
        let ev = eval_lp.evaluate(&[th]);
        assert_eq!(ev.status, empqp_core::types::EvalStatus::HitExplicit);
        let on = online_lp.solve_at(&[th]);
        assert_eq!(on.status, empqp_online::OnlineStatus::Optimal);
        for j in 0..2 {
            assert!(
                (ev.z[j] - on.z[j]).abs() <= 1e-8,
                "mpLP min-norm mismatch at th={th}, dim={j}: exp={} vs on={}",
                ev.z[j],
                on.z[j]
            );
        }
    }
}

#[test]
fn test_symmetry_z2_and_s3_orbit_exact() {
    use crate::engine::solve_with_settings_prof;
    use crate::symmetry::SymmetryGroup;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{EvalStatus, SolveSettings};

    // Coupled 3-agent symmetric mpQP (`S_3 x Z_2`, order 12):
    // H = 2*I + 0.25*(11^T - I), F_th = -I, -0.4 <= z_i <= 0.4, theta in [-1, 1]^3.
    let (n, m, p) = (3, 6, 3);
    let h = vec![2.0, 0.25, 0.25, 0.25, 2.0, 0.25, 0.25, 0.25, 2.0];
    let f = vec![0.0; n];
    let f_th = vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0];
    let a = vec![
        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
    ];
    let b = vec![0.3; m];
    let b_th = vec![0.0; m * p];
    let raw = make_raw(n, m, p, h, f, f_th, a, b, b_th, vec![-1.0; p], vec![1.0; p]);

    let prob = NormalizedProblem::from_raw(&raw).unwrap();
    let sym = SymmetryGroup::detect(&prob).expect("must detect S_3 x Z_2 symmetry");
    assert_eq!(
        sym.order(),
        12,
        "expected |S_3 x Z_2| = 12, got {}",
        sym.order()
    );

    let (sol, pstats, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(pstats.presolve.sym_order, 12);
    assert_eq!(sol.n_regions, 27, "3^3 = 27 regions expected");
    assert_eq!(sol.diagnostics.inward_probes, 0);

    let online = OnlineSolver::from_raw(&raw).unwrap();
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    for &t0 in &[-0.9, -0.3, 0.0, 0.3, 0.9] {
        for &t1 in &[-0.9, 0.0, 0.9] {
            for &t2 in &[-0.9, 0.3, 0.9] {
                let th = [t0, t1, t2];
                let ev = eval.evaluate(&th);
                assert_eq!(
                    ev.status,
                    EvalStatus::HitExplicit,
                    "missing coverage at {th:?}"
                );
                let on = online.solve_at(&th);
                for j in 0..n {
                    assert!(
                        (ev.z[j] - on.z[j]).abs() < 1e-9,
                        "mismatch at {th:?} dim {j}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_presolve_unused_param_and_block_decomposition() {
    use crate::engine::solve_with_settings_prof;
    use crate::presolve::{detect_independent_blocks, detect_unused_params};
    use empqp_core::types::{EvalStatus, SolveSettings};

    // 1) Unused-parameter reduction: 3 params where col 1 is completely unused (`F_th[:,1] == 0, B_th[:,1] == 0`).
    let raw_unused = make_raw(
        1,
        2,
        3,
        vec![1.0],
        vec![0.0],
        vec![-1.0, 0.0, -0.5],
        vec![1.0, -1.0],
        vec![0.4, 0.4],
        vec![0.0; 6],
        vec![-1.0, -2.0, -1.0],
        vec![1.0, 3.0, 1.0],
    );
    assert_eq!(detect_unused_params(&raw_unused), Some(vec![0, 2]));
    let (sol_unused, ps_unused, _) =
        solve_with_settings_prof(&raw_unused, &SolveSettings::default());
    assert_eq!(sol_unused.status, SolveStatus::Solved);
    assert_eq!(ps_unused.presolve.unused_params, 1);
    assert_eq!(sol_unused.n_regions, 3);
    let online2 = OnlineSolver::from_raw(&raw_unused).unwrap();
    let eval2 = empqp_online::ExplicitEvaluator::new(sol_unused);
    for &t0 in &[-0.9, 0.0, 0.9] {
        for &t1 in &[-1.8, 0.5, 2.8] {
            for &t2 in &[-0.8, 0.8] {
                let th = [t0, t1, t2];
                let ev = eval2.evaluate(&th);
                assert_eq!(ev.status, EvalStatus::HitExplicit);
                let on = online2.solve_at(&th);
                assert!(
                    (ev.z[0] - on.z[0]).abs() < 1e-9,
                    "presolve block z[0] mismatch at th={th:?}: ev={ev:?} on={on:?}"
                );
            }
        }
    }

    // 2) Independent block decomposition: 2 completely independent 1D mpQPs (each has 3 regions => 3 x 3 = 9 regions).
    let raw_decomp = make_raw(
        2,
        4,
        2,
        vec![1.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -2.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.4, 0.4, 0.3, 0.3],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let blks = detect_independent_blocks(&raw_decomp).expect("must detect 2 independent blocks");
    assert_eq!(blks.len(), 2);
    let (sol_decomp, ps_decomp, _) =
        solve_with_settings_prof(&raw_decomp, &SolveSettings::default());
    assert_eq!(sol_decomp.status, SolveStatus::Solved);
    assert_eq!(ps_decomp.presolve.decomposed_blocks, 2);
    assert_eq!(sol_decomp.n_regions, 9);
    let online1 = OnlineSolver::from_raw(&raw_decomp).unwrap();
    let eval1 = empqp_online::ExplicitEvaluator::new(sol_decomp);
    for &t0 in &[-0.9, 0.0, 0.9] {
        for &t1 in &[-0.9, 0.0, 0.9] {
            let th = [t0, t1];
            let ev = eval1.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit);
            let on = online1.solve_at(&th);
            for j in 0..2 {
                assert!((ev.z[j] - on.z[j]).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn test_presolve_bigm_certified_elimination() {
    use crate::engine::solve_with_settings_prof;
    use empqp_core::types::{EvalStatus, SolveSettings};

    // n=2, p=2, m=28: 4 tight box rows |z_i| <= 0.5, 2 identical duplicate tight rows z_0 <= 0.3,
    // and 22 strictly redundant Big-M rows (rhs = 500..700 => max_rhs_ratio > 20).
    let (n, p) = (2, 2);
    let mut a = vec![
        1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // tight box |z_i| <= 0.5
        1.0, 0.0, 1.0, 0.0, // duplicate tight row z_0 <= 0.3 (MUST NOT drop both!)
    ];
    let mut b = vec![0.5, 0.5, 0.5, 0.5, 0.3, 0.3];
    let mut b_th = vec![0.0; 6 * p];
    for k in 0..22 {
        let ang = (k as f64) * 0.29;
        a.push(ang.cos());
        a.push(ang.sin());
        b.push(500.0 + 10.0 * (k as f64));
        b_th.push(0.2);
        b_th.push(-0.1);
    }
    let m = b.len();
    let raw = make_raw(
        n,
        m,
        p,
        vec![2.0, 0.3, 0.3, 2.0],
        vec![0.1, -0.1],
        vec![-1.5, 0.2, -0.2, -1.5],
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let (sol, ps, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        ps.presolve.bigm_dropped >= 22,
        "expected >= 22 Big-M rows dropped, got {}",
        ps.presolve.bigm_dropped
    );
    assert_eq!(sol.diagnostics.inward_probes, 0);

    let online = OnlineSolver::from_raw(&raw).unwrap();
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    for &t0 in &[-0.9, -0.2, 0.2, 0.9] {
        for &t1 in &[-0.9, 0.0, 0.9] {
            let th = [t0, t1];
            let ev = eval.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit);
            let on = online.solve_at(&th);
            for j in 0..n {
                assert!(
                    (ev.z[j] - on.z[j]).abs() < 1e-9,
                    "Big-M mismatch at {th:?} dim {j}"
                );
            }
        }
    }
}

#[test]
fn test_multithread_vs_singlethread_exact_equivalence_and_limits() {
    use crate::engine::solve_with_settings;
    use crate::visited::{CellState, ClaimResult, LocalVisited, SharedVisited};
    use empqp_core::types::{ActiveSetKey, SolveSettings};

    // 1) Unit test `SharedVisited` Pending -> finalize + `from_local` migration.
    let mut lv = LocalVisited::new();
    let k0 = ActiveSetKey::from_indices(32, &[0, 3]);
    let k1 = ActiveSetKey::from_indices(32, &[1, 5, 9]);
    lv.insert_if_absent(k0.clone(), CellState::Region);
    let sv = SharedVisited::from_local(lv);
    assert_eq!(sv.total_entries(), 1);
    assert_eq!(sv.get(&k0), Some(CellState::Region));
    assert_eq!(
        sv.try_claim(k0.clone()),
        ClaimResult::Existing(CellState::Region)
    );
    assert_eq!(sv.try_claim(k1.clone()), ClaimResult::Claimed);
    assert_eq!(
        sv.try_claim(k1.clone()),
        ClaimResult::Existing(CellState::Pending)
    );
    sv.finalize(k1.clone(), CellState::Thin);
    assert_eq!(sv.get(&k1), Some(CellState::Thin));
    assert_eq!(sv.total_entries(), 2);

    let sorted_sets = |sol: &empqp_core::types::ExplicitSolution| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..sol.n_regions)
            .map(|r| sol.region_active_set(r).to_vec())
            .collect();
        v.sort();
        v
    };

    // 2) Tiny problem (< 16 pops): stays on 1T path cleanly even when `threads = 4`.
    let raw_tiny = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![0.3, 0.3],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let s1 = solve_with_settings(
        &raw_tiny,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let s4 = solve_with_settings(
        &raw_tiny,
        &SolveSettings {
            threads: 4,
            ..SolveSettings::default()
        },
    );
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, 3);
    assert_eq!(sorted_sets(&s1), sorted_sets(&s4));

    // 3) Asymmetric coupled 4D QP (~81 regions, > 16 pops, stack >= 4): triggers full lazy 1T -> 4T escalation!
    let (n, m, p) = (4, 8, 4);
    let mut h = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * p];
    let mut a = vec![0.0; m * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.17 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.21;
            h[(i + 1) * n + i] = 0.21;
        }
        f_th[i * p + i] = -(1.5 + 0.13 * (i as f64));
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
    }
    let raw_4d = make_raw(
        n,
        m,
        p,
        h,
        vec![0.05, -0.07, 0.09, -0.04],
        f_th,
        a,
        vec![0.35, 0.30, 0.32, 0.28, 0.36, 0.31, 0.33, 0.29],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );
    let sol1 = solve_with_settings(
        &raw_4d,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let sol4 = solve_with_settings(
        &raw_4d,
        &SolveSettings {
            threads: 4,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol1.status, SolveStatus::Solved);
    assert_eq!(sol4.status, SolveStatus::Solved);
    assert_eq!(sol1.n_regions, 81);
    assert_eq!(sol4.n_regions, 81);
    assert_eq!(sol4.diagnostics.inward_probes, 0);
    assert_eq!(
        sorted_sets(&sol1),
        sorted_sets(&sol4),
        "1T vs 4T active-set multisets must match exactly"
    );
    verify_solution_kkt_and_online(&raw_4d, &sol4, 1e-9);

    // 4) Strict `max_regions` enforcement under 4T (no overshoot, no deadlock).
    let mut lim_settings = SolveSettings {
        threads: 4,
        ..SolveSettings::default()
    };
    lim_settings.limits.max_regions = Some(25);
    let sol_lim = solve_with_settings(&raw_4d, &lim_settings);
    assert_eq!(sol_lim.status, SolveStatus::RegionLimitReached);
    assert_eq!(sol_lim.n_regions, 25);
}

#[test]
fn test_tier2_eft_ir_non_contracting_and_h22_projection() {
    use crate::kkt_tier2::build_tier2_system_only;
    use empqp_core::linalg::RowEquilibratedKktSolver;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // 1) Single-iteration `max_iters=1` must NOT claim Demmel contraction (`iters < 2`).
    let eps = 1e-11_f64;
    let mat = vec![1.0, 1.0 - eps, 1.0 - eps, 1.0];
    let solver = RowEquilibratedKktSolver::factor(&mat, 2).expect("2x2 factor");
    let rhs = vec![1.0, 1.0 + 1e-5];
    let mut x = vec![0.0; 2];
    let ir1 = solver
        .solve_with_eft_ir(&rhs, &mut x, 1)
        .expect("1-iter IR");
    let expected_skeel = (ir1.scaled_residual / solver.rcond.max(1e-15)).max(0.0);
    assert!(
        ir1.forward_error_bound + 1e-18 >= expected_skeel,
        "1-iter IR must fall back to Skeel/Higham bound (got {:.3e} < {:.3e})",
        ir1.forward_error_bound,
        expected_skeel
    );

    // 2) Ill-conditioned 2x2 counterexample: `H = [[1, 1-1e-12], [1-1e-12, 1]]`, active `z0 + z1 = th`,
    //    so `Q_2 = [1, -1]/sqrt(2)` yields `H_22 = [1e-12]` (`rcond(H_22) = 1.0`, `||H||/||H_22|| = 2e12`).
    let h_off = 1.0 - 1e-12;
    let raw = make_raw(
        2,
        2,
        1,
        vec![1.0, h_off, h_off, 1.0],
        vec![0.0, 0.0],
        vec![1.0, -1.0],
        vec![1.0, 1.0, 1.0, -1.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize");
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0]);

    // 2a) Un-upgraded f64 QR-nullspace solver must bound `H_22` projection cancellation honestly.
    {
        let mut ws = crate::kkt::KktWorkspace::new(&prob);
        ws.tier1.active_idx.clear();
        ws.tier1.active_idx.push(0);
        let a_svd = crate::kkt_tier2_solve::factor_tier2_qr_a_ws(
            &prob,
            &ws.tier1.active_idx,
            false,
            1e-13,
            &mut ws.tier2,
        )
        .expect("factor QR_A");
        let laws = crate::kkt_tier2_solve::solve_kkt_qr_nullspace_ws(&prob, a_svd, &mut ws)
            .expect("f64 QR-nullspace solve");
        let (sys_ns, _) =
            crate::kkt_tier2::assemble_tier2_system_ws(&prob, &key, &laws, None, &mut ws);
        let max_row_err_ns = sys_ns.row_err_norm.iter().copied().fold(0.0f64, f64::max);
        assert!(
            max_row_err_ns >= 1e-5,
            "f64 H_22 projection cancellation must be bounded honestly (got max_row_err_ns={max_row_err_ns:.3e})"
        );
    }

    // 2b) `build_tier2_system_only` detects high `H_22` cancellation error and upgrades cleanly
    //     to 106-bit `Dd` saddle LU, matching the exact halfspaces within `row_err_norm`.
    let sys = build_tier2_system_only(&prob, &key, &[0], true).expect("upgraded tier2 sys");
    assert!(
        !sys.used_nullspace && sys.used_eft_ir,
        "high-error QR-nullspace system should upgrade to 106-bit Dd saddle solve"
    );
    let max_row_err_dd = sys.row_err_norm.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_row_err_dd <= 1e-12,
        "106-bit Dd upgrade should tighten row error dramatically (got {max_row_err_dd:.3e})"
    );
    let exact_b_inact = 0.5 * (1.0 - h_off);
    let pos_dual = sys
        .row_kinds
        .iter()
        .position(|&rk| rk == crate::kkt::RowKind::Dual(0))
        .expect("dual row 0");
    let pos_inact = sys
        .row_kinds
        .iter()
        .position(|&rk| rk == crate::kkt::RowKind::Inactive(1))
        .expect("inactive row 1");
    let err_dual = (sys.a_rows[pos_dual] - 1.0).abs() + sys.b_rhs[pos_dual].abs();
    let err_inact =
        (sys.a_rows[pos_inact] - (-1.0)).abs() + (sys.b_rhs[pos_inact] - exact_b_inact).abs();
    assert!(
        err_dual <= sys.row_err_norm[pos_dual] && err_inact <= sys.row_err_norm[pos_inact],
        "Dd row_err_norm must bound actual halfspace error (dual: {err_dual:.3e} vs {:.3e}, inact: {err_inact:.3e} vs {:.3e})",
        sys.row_err_norm[pos_dual],
        sys.row_err_norm[pos_inact]
    );
}

#[test]
fn test_presolve_bigm_unbounded_direction_safety() {
    use crate::presolve::presolve_certified_bigm;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::MpqpRaw;

    // Helper building a 26-row (`m > 24`, `p = 2`, `max_rhs_ratio > 20`) problem where row 24 is
    // `z_0 <= 100.0` and row 25 is `z_0 + 1e-12 * z_1 <= 100.0`.
    let build_case = |bound_z1: bool| -> MpqpRaw {
        let (n, m, p) = (2, 26, 2);
        let mut a = vec![0.0; m * n];
        let mut b = vec![2.0; m];
        let mut b_th = vec![0.0; m * p];
        a[0] = 1.0;
        b[0] = 1.0;
        a[n] = -1.0;
        b[1] = 1.0;
        if bound_z1 {
            a[2 * n + 1] = 1.0;
            b[2] = 1.0;
            a[3 * n + 1] = -1.0;
            b[3] = 1.0;
        } else {
            // Leave `z_1` genuinely unbounded above (`z_1 -> +inf`, only lower-bounded by `-z_0 - z_1 <= 10`)
            // and drive the unconstrained QP optimum to `z_1* = +1e15` so row 25 (`z_0 + 1e-12 * z_1 <= 100`)
            // is genuinely active at optimum and MUST survive every presolve layer (zero tolerance escape hatch!).
            a[2 * n] = 1.0;
            b[2] = 10.0;
            a[3 * n] = -1.0;
            a[3 * n + 1] = -1.0;
            b[3] = 10.0;
        }
        for r in 4..24 {
            let ang = (r as f64) * 0.27;
            a[r * n] = if r % 2 == 0 { 1.0 } else { -1.0 };
            b[r] = 1.5;
            b_th[r * p] = 0.2 * ang.cos();
            b_th[r * p + 1] = 0.2 * ang.sin();
        }
        a[24 * n] = 1.0;
        b[24] = 100.0;
        a[25 * n] = 1.0;
        a[25 * n + 1] = 1e-12;
        b[25] = 100.0;
        let f_vec = if bound_z1 {
            vec![0.0, 0.0]
        } else {
            vec![0.0, -2.0e15]
        };
        make_raw(
            n,
            m,
            p,
            vec![2.0, 0.0, 0.0, 2.0],
            f_vec,
            vec![1.0, 0.0, 0.0, 1.0],
            a,
            b,
            b_th,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        )
    };

    // 1) Control: when `z_1` IS axis-bounded, the Big-M presolve gate fires and drops rows 24 & 25.
    let raw_bounded = build_case(true);
    let mut prob_bounded = NormalizedProblem::from_raw(&raw_bounded).expect("normalize bounded");
    assert_eq!(prob_bounded.m_ineq, 26);
    let dropped_bounded = presolve_certified_bigm(&mut prob_bounded);
    assert!(
        dropped_bounded >= 2,
        "control case must drop bounded Big-M rows (got {dropped_bounded})"
    );

    // 2) Unbounded `z_1`: row 25 (`z_0 + 1e-12 * z_1 <= 100.0`) MUST survive (zero tolerance escape hatch!).
    let raw_unb = build_case(false);
    let mut prob_unb = NormalizedProblem::from_raw(&raw_unb).expect("normalize unbounded");
    assert_eq!(prob_unb.m_ineq, 26);
    let _dropped_unb = presolve_certified_bigm(&mut prob_unb);
    assert!(
        prob_unb.ineq_orig_indices.contains(&25),
        "unbounded z_1 row 25 with 1e-12 coeff MUST survive (zero escape hatch)"
    );
}

#[test]
fn test_unused_param_and_block_decomp_with_polytope_domain() {
    use crate::engine::solve_with_settings_prof;
    use crate::presolve::{detect_independent_blocks, detect_unused_params};
    use empqp_core::types::{EvalStatus, SolveSettings};

    // 1) Unused-parameter reduction with `p = 3, k_th = 2` (`p != k_th` verifies `(p, k_th)` row-major `raw.ath` indexing!):
    //    `theta_1` is unused; `K` imposes `theta_0 + theta_2 <= 0.8` (c=0) and `-theta_0 + 0.5*theta_2 <= 0.7` (c=1).
    let mut raw_unused = make_raw(
        1,
        2,
        3,
        vec![1.0],
        vec![0.0],
        vec![-1.2, 0.0, -0.6],
        vec![1.0, -1.0],
        vec![0.35, 0.35],
        vec![0.0; 6],
        vec![-1.0, -2.0, -1.0],
        vec![1.0, 3.0, 1.0],
    );
    raw_unused.k_th = 2;
    // `(p = 3, k_th = 2)` row-major: t=0 -> [1.0, -1.0], t=1 -> [0.0, 0.0], t=2 -> [1.0, 0.5].
    raw_unused.ath = vec![1.0, -1.0, 0.0, 0.0, 1.0, 0.5];
    raw_unused.bth = vec![0.8, 0.7];
    assert_eq!(detect_unused_params(&raw_unused), Some(vec![0, 2]));

    let (sol_unused, ps_unused, _) =
        solve_with_settings_prof(&raw_unused, &SolveSettings::default());
    assert_eq!(sol_unused.status, SolveStatus::Solved);
    assert_eq!(ps_unused.presolve.unused_params, 1);
    let online_unused = OnlineSolver::from_raw(&raw_unused).unwrap();
    let eval_unused = empqp_online::ExplicitEvaluator::new(sol_unused);
    for &th in &[[-0.2, -1.5, 0.3], [0.3, 2.7, 0.4], [0.0, 0.0, -0.8]] {
        let ev = eval_unused.evaluate(&th);
        assert_eq!(
            ev.status,
            EvalStatus::HitExplicit,
            "expected HitExplicit at {th:?}"
        );
        let on = online_unused.solve_at(&th);
        assert!((ev.z[0] - on.z[0]).abs() < 1e-9);
    }
    // Outside `K` (`0.6 + 0.6 = 1.2 > 0.8`):
    assert_eq!(
        eval_unused.evaluate(&[0.6, 0.5, 0.6]).status,
        EvalStatus::OutOfDomain
    );

    // 2) Independent block decomposition with `n = 2, m = 4, p = 3, k_th = 2` (`p != k_th`!):
    //    Block 0: `z_0`, `theta_0`, `k_th` col 0 (`theta_0 <= 0.75`).
    //    Block 1: `z_1`, `(theta_1, theta_2)`, `k_th` col 1 (`theta_1 + theta_2 <= 0.85`).
    let mut raw_decomp = make_raw(
        2,
        4,
        3,
        vec![1.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, 0.0, -1.5, -1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.35, 0.35, 0.30, 0.30],
        vec![0.0; 12],
        vec![-1.0, -1.0, -1.0],
        vec![1.0, 1.0, 1.0],
    );
    raw_decomp.k_th = 2;
    // `(p = 3, k_th = 2)` row-major: t=0 -> [1.0, 0.0], t=1 -> [0.0, 1.0], t=2 -> [0.0, 1.0].
    raw_decomp.ath = vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
    raw_decomp.bth = vec![0.75, 0.85];

    let blks = detect_independent_blocks(&raw_decomp)
        .expect("must detect 2 independent blocks with k_th=2");
    assert_eq!(blks.len(), 2);
    let (sol_decomp, ps_decomp, _) =
        solve_with_settings_prof(&raw_decomp, &SolveSettings::default());
    assert_eq!(sol_decomp.status, SolveStatus::Solved);
    assert_eq!(ps_decomp.presolve.decomposed_blocks, 2);
    let online_decomp = OnlineSolver::from_raw(&raw_decomp).unwrap();
    let eval_decomp = empqp_online::ExplicitEvaluator::new(sol_decomp);
    for &th in &[[-0.6, -0.5, -0.5], [0.5, 0.2, 0.3], [0.0, 0.4, 0.3]] {
        let ev = eval_decomp.evaluate(&th);
        assert_eq!(
            ev.status,
            EvalStatus::HitExplicit,
            "expected HitExplicit at {th:?}"
        );
        let on = online_decomp.solve_at(&th);
        for j in 0..2 {
            assert!((ev.z[j] - on.z[j]).abs() < 1e-9);
        }
    }
    assert_eq!(
        eval_decomp.evaluate(&[0.9, 0.0, 0.0]).status,
        EvalStatus::OutOfDomain
    );
    assert_eq!(
        eval_decomp.evaluate(&[0.0, 0.6, 0.6]).status,
        EvalStatus::OutOfDomain
    );
}

#[test]
fn test_symmetry_with_equality_and_condensed_perturbed_tier2_orbit() {
    use crate::engine::solve_with_settings_prof;
    use crate::symmetry::SymmetryGroup;
    use empqp_core::types::{EvalStatus, SolveSettings};

    // 1) Symmetric 4-var, 2-param QP with equality constraint `z_0 + z_1 + z_2 + z_3 = 0` (`n_eq = 1`):
    let (n, m, p) = (4, 9, 2);
    let mut raw_eq_sym = make_raw(
        n,
        m,
        p,
        vec![
            2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0,
        ],
        vec![0.0; n],
        vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        vec![
            1.0, 1.0, 1.0, 1.0, // row 0: equality z_0 + z_1 + z_2 + z_3 = 0
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
        ],
        vec![0.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
        vec![0.0; m * p],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_eq_sym.n_eq = 1;
    raw_eq_sym.eq = vec![0];

    let prob_eq = NormalizedProblem::from_raw(&raw_eq_sym).unwrap();
    assert_eq!(prob_eq.rank_eq, 1);
    let sym_eq =
        SymmetryGroup::detect(&prob_eq).expect("must detect symmetry after equality elimination");
    assert!(sym_eq.order() >= 4);

    let (sol_eq, ps_eq, _) = solve_with_settings_prof(&raw_eq_sym, &SolveSettings::default());
    assert_eq!(sol_eq.status, SolveStatus::Solved);
    assert!(ps_eq.presolve.sym_order >= 4);
    verify_solution_kkt_and_online(&raw_eq_sym, &sol_eq, 1e-9);
    let online_eq = OnlineSolver::from_raw(&raw_eq_sym).unwrap();
    let eval_eq = empqp_online::ExplicitEvaluator::new(sol_eq);
    for &t0 in &[-0.85, -0.3, 0.0, 0.3, 0.85] {
        for &t1 in &[-0.85, -0.3, 0.0, 0.3, 0.85] {
            let th = [t0, t1];
            let ev = eval_eq.evaluate(&th);
            assert_eq!(
                ev.status,
                EvalStatus::HitExplicit,
                "missing coverage at {th:?}"
            );
            let on = online_eq.solve_at(&th);
            for j in 0..n {
                assert!((ev.z[j] - on.z[j]).abs() < 1e-9);
            }
        }
    }

    // 2) Condensed approximate symmetry (`g.max_rel_err > 0`, `cond_l_h > 30`):
    //    exercises `polish_region_law_ball` + `build_tier2_system_only` exact orbit law rebuild!
    let eps_sym = 1.5e-15_f64;
    let raw_cond_sym = make_raw(
        2,
        4,
        2,
        vec![2500.0, 2499.0, 2499.0, 2500.0 * (1.0 + eps_sym)],
        vec![0.0, 0.0],
        vec![-100.0, 0.0, 0.0, -100.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.25, 0.25, 0.25, 0.25],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob_cs = NormalizedProblem::from_raw(&raw_cond_sym).unwrap();
    assert!(
        prob_cs.cond_l_h > 30.0,
        "expected cond_l_h > 30, got {}",
        prob_cs.cond_l_h
    );
    let sym_cs = SymmetryGroup::detect(&prob_cs).expect("must detect 1.5e-15 perturbed symmetry");
    assert!(
        sym_cs.max_rel_err() > 0.0,
        "expected non-zero max_rel_err on perturbed symmetry"
    );

    let (sol_cs, _, _) = solve_with_settings_prof(&raw_cond_sym, &SolveSettings::default());
    assert_eq!(sol_cs.status, SolveStatus::Solved);
    verify_solution_kkt_and_online(&raw_cond_sym, &sol_cs, 1e-9);
    let online_cs = OnlineSolver::from_raw(&raw_cond_sym).unwrap();
    let eval_cs = empqp_online::ExplicitEvaluator::new(sol_cs);
    for &t0 in &[-0.9, -0.2, 0.0, 0.2, 0.9] {
        for &t1 in &[-0.9, -0.2, 0.0, 0.2, 0.9] {
            let th = [t0, t1];
            let ev = eval_cs.evaluate(&th);
            assert_eq!(
                ev.status,
                EvalStatus::HitExplicit,
                "missing coverage at {th:?}"
            );
            let on = online_cs.solve_at(&th);
            for j in 0..2 {
                assert!(
                    (ev.z[j] - on.z[j]).abs() < 1e-9,
                    "perturbed symmetry law mismatch at {th:?} dim {j}: {} vs {}",
                    ev.z[j],
                    on.z[j]
                );
            }
        }
    }
}

#[test]
fn test_multidim_psd_and_mplp_1t_vs_mt_equivalence() {
    use crate::engine::solve_with_settings;
    use crate::mt::run_exploration_mt;
    use crate::sinks::FullExplicitSink;
    use empqp_core::types::{ActiveSetKey, EvalStatus, SolveSettings};

    let sorted_sets = |sol: &empqp_core::types::ExplicitSolution| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..sol.n_regions)
            .map(|r| sol.region_active_set(r).to_vec())
            .collect();
        v.sort();
        v
    };

    // Helper forcing direct multi-threaded execution from the seeded root so the MT PSD/mpLP
    // worker path is guaranteed to execute even on fast machines (< 3 ms)!
    let solve_forced_mt = |raw: &empqp_core::types::MpqpRaw, seed_indices: &[usize]| {
        let prob = NormalizedProblem::from_raw(raw).unwrap();
        let online = OnlineSolver::from_normalized(&prob).unwrap();
        let limits = ResourceLimits::default();
        let mut ctx = ExplorationCtx::new(
            &prob,
            &online,
            R_MIN,
            true,
            &limits,
            std::time::Instant::now(),
            0,
            None,
        );
        let seed_key = ActiveSetKey::from_indices(prob.m_ineq, seed_indices);
        assert!(ctx.classify_seed_key(seed_key).unwrap().is_expandable());
        let mut sink = FullExplicitSink::new(raw.n, raw.m, raw.p, true, None);
        let (res, diag, _, _) = run_exploration_mt(ctx, 4, &mut sink);
        assert!(res.is_ok(), "direct MT PSD/mpLP failed: {res:?}");
        sink.into_solution(
            SolveStatus::Solved,
            prob.class,
            R_MIN,
            prob.theta_center,
            prob.theta_scale,
            None,
            diag,
        )
    };

    // 1) 3-param PSD mpQP (`n = 3, m = 6, p = 3`, `rank(H) = 2 < 3`):
    let raw_psd = make_raw(
        3,
        6,
        3,
        vec![2.0, 0.3, 0.0, 0.3, 1.5, 0.0, 0.0, 0.0, 0.0],
        vec![0.05, -0.04, 0.0],
        vec![-1.4, 0.2, 0.0, 0.1, -1.3, 0.0, 0.0, 0.0, -1.0],
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        vec![0.35, 0.35, 0.32, 0.32, 0.40, 0.40],
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1,
            0.0,
        ],
        vec![-1.0; 3],
        vec![1.0; 3],
    );
    let sol_psd_1t = solve_with_settings(
        &raw_psd,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let sol_psd_4t = solve_with_settings(
        &raw_psd,
        &SolveSettings {
            threads: 4,
            ..SolveSettings::default()
        },
    );
    let sol_psd_mt_direct = solve_forced_mt(&raw_psd, &[4]);
    assert_eq!(sol_psd_1t.status, SolveStatus::Solved);
    assert_eq!(
        sol_psd_1t.problem_class,
        ProblemClass::PositiveSemidefiniteQp
    );
    assert!(sol_psd_1t.n_regions >= 18);
    assert_eq!(sorted_sets(&sol_psd_1t), sorted_sets(&sol_psd_4t));
    assert_eq!(sorted_sets(&sol_psd_1t), sorted_sets(&sol_psd_mt_direct));
    assert_eq!(sol_psd_mt_direct.diagnostics.inward_probes, 0);

    let online_psd = OnlineSolver::from_raw(&raw_psd).unwrap();
    let eval_psd = empqp_online::ExplicitEvaluator::new(sol_psd_mt_direct);
    for &t0 in &[-0.8, 0.0, 0.8] {
        for &t1 in &[-0.8, 0.0, 0.8] {
            for &t2 in &[-0.7, 0.7] {
                let th = [t0, t1, t2];
                let ev = eval_psd.evaluate(&th);
                assert_eq!(
                    ev.status,
                    EvalStatus::HitExplicit,
                    "PSD missing coverage at {th:?}"
                );
                let on = online_psd.solve_at(&th);
                for j in 0..3 {
                    assert!(
                        (ev.z[j] - on.z[j]).abs() <= 1e-8,
                        "PSD min-norm mismatch at {th:?} dim {j}: {} vs {}",
                        ev.z[j],
                        on.z[j]
                    );
                }
            }
        }
    }

    // 2) 3-param pure mpLP (`n = 3, m = 6, p = 3`, `H = 0`):
    let raw_lp = make_raw(
        3,
        6,
        3,
        vec![0.0; 9],
        vec![0.1, -0.15, 0.05],
        vec![1.0, 0.2, 0.0, 0.0, 1.0, -0.2, -0.2, 0.0, 1.0],
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        vec![0.5; 6],
        vec![0.0; 18],
        vec![-1.0; 3],
        vec![1.0; 3],
    );
    let sol_lp_1t = solve_with_settings(
        &raw_lp,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let sol_lp_4t = solve_with_settings(
        &raw_lp,
        &SolveSettings {
            threads: 4,
            ..SolveSettings::default()
        },
    );
    let sol_lp_mt_direct = solve_forced_mt(&raw_lp, &[1, 2, 5]);
    assert_eq!(sol_lp_1t.status, SolveStatus::Solved);
    assert_eq!(sol_lp_1t.problem_class, ProblemClass::LinearProgram);
    assert_eq!(sol_lp_1t.n_regions, 8);
    assert_eq!(sorted_sets(&sol_lp_1t), sorted_sets(&sol_lp_4t));
    assert_eq!(sorted_sets(&sol_lp_1t), sorted_sets(&sol_lp_mt_direct));

    let online_lp = OnlineSolver::from_raw(&raw_lp).unwrap();
    let eval_lp = empqp_online::ExplicitEvaluator::new(sol_lp_mt_direct);
    for &t0 in &[-0.8, 0.7] {
        for &t1 in &[-0.7, 0.8] {
            for &t2 in &[-0.8, 0.8] {
                let th = [t0, t1, t2];
                let ev = eval_lp.evaluate(&th);
                assert_eq!(
                    ev.status,
                    EvalStatus::HitExplicit,
                    "mpLP missing coverage at {th:?}"
                );
                let on = online_lp.solve_at(&th);
                for j in 0..3 {
                    assert!(
                        (ev.z[j] - on.z[j]).abs() <= 1e-8,
                        "mpLP min-norm mismatch at {th:?} dim {j}: {} vs {}",
                        ev.z[j],
                        on.z[j]
                    );
                }
            }
        }
    }
}

#[test]
fn test_facet_anchor_respects_domain_polytope_and_oblique_wedge_cert() {
    use crate::kkt::{KktWorkspace, RowKind};
    use crate::minrep::{FacetBatch, MinimalFacet};
    use crate::ray_rescue::{
        is_strictly_interior_on_facet, solve_facet_chebyshev_anchor_lp,
        solve_outer_halfspace_cheb_lp, OuterHalfspaceCert, RescueWorkspace,
    };
    use empqp_core::linalg::neumaier_dot;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{EvalStatus, SolveSettings};

    // Part A: Facet `theta_0 = 0.0` on `[-1, 1]^2` sliced by polyhedral `K` constraint `theta_1 <= -0.2`
    // (so `(0.0, 0.5)` is inside box & other facets, yet OUTSIDE `prob.a_th_norm`!).
    let mut raw_kth = make_raw(
        1,
        2,
        2,
        vec![1.0],
        vec![0.0],
        vec![-1.0, 0.0],
        vec![1.0, -1.0],
        vec![1.0, 1.0],
        vec![0.0; 4],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_kth.k_th = 1;
    // `(p = 2, k_th = 1)` row-major: t=0 -> [0.0], t=1 -> [1.0], bth = [-0.2] => theta_1 <= -0.2.
    raw_kth.ath = vec![0.0, 1.0];
    raw_kth.bth = vec![-0.2];
    let prob_kth = NormalizedProblem::from_raw(&raw_kth).expect("normalize kth");
    assert_eq!(prob_kth.k_th_norm, 1);

    let facets = vec![
        MinimalFacet {
            orig_row: 0,
            kind: RowKind::Inactive(0),
            copy_kinds: vec![],
            touches_domain_boundary: false,
            normal: vec![1.0, 0.0],
            rhs: 0.0,
            witness: None,
        },
        MinimalFacet {
            orig_row: 1,
            kind: RowKind::DomainBox(0, -1),
            copy_kinds: vec![],
            touches_domain_boundary: true,
            normal: vec![-1.0, 0.0],
            rhs: 1.0,
            witness: None,
        },
        MinimalFacet {
            orig_row: 2,
            kind: RowKind::DomainBox(1, -1),
            copy_kinds: vec![],
            touches_domain_boundary: true,
            normal: vec![0.0, -1.0],
            rhs: 1.0,
            witness: None,
        },
        // Deliberately omit `theta_1 <= -0.2` from `facets` (e.g. if outer box bound was passed) so ONLY
        // `prob.a_th_norm` enforces `theta_1 <= -0.2` inside `solve_facet_chebyshev_anchor_lp`!
        MinimalFacet {
            orig_row: 3,
            kind: RowKind::DomainBox(1, 1),
            copy_kinds: vec![],
            touches_domain_boundary: true,
            normal: vec![0.0, 1.0],
            rhs: 1.0,
            witness: None,
        },
    ];
    let mut rws = RescueWorkspace::default();
    let batch = FacetBatch::from_facets(&facets, 2);
    assert!(!is_strictly_interior_on_facet(
        &prob_kth,
        &batch,
        0,
        &[0.0, 0.5],
        1e-12
    ));
    let pt = solve_facet_chebyshev_anchor_lp(&prob_kth, &batch, 0, None, &mut rws)
        .expect("anchor LP status")
        .expect("must find interior anchor in [-1, -0.2]");
    assert!(
        (pt[0] - 0.0).abs() <= 1e-12,
        "anchor must lie on facet theta_0 = 0, got {pt:?}"
    );
    assert!(
        pt[1] < -0.2 - 1e-3,
        "anchor must strictly satisfy K_th theta_1 < -0.2, got {pt:?}"
    );
    assert!(is_strictly_interior_on_facet(
        &prob_kth, &batch, 0, &pt, 1e-9
    ));

    // Part B: 2D oblique wedge in `{theta_0 >= 0}` where the 1D normal ray from `(0, -0.8)` along `+e_0`
    // exits `Theta_feas` immediately (`theta_0 - 0.1 * (theta_1 + 0.8) <= 0` -> at `theta_1 = -0.8`, `theta_0 <= 0`!),
    // YET for `theta_1 = +0.8` the oblique wedge `0 <= theta_0 <= 0.16` has Chebyshev radius `r >= 0.05 >> r_cut`!
    let mut raw_wedge = make_raw(
        1,
        2,
        2,
        vec![1.0],
        vec![0.0],
        vec![-1.0, -0.5],
        vec![1.0, -1.0],
        vec![0.25, 0.25],
        vec![0.0; 4],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_wedge.k_th = 1;
    // `theta_0 - 0.1 * theta_1 <= 0.08`: at `(0, -0.85)`, `+e_0` ray exits before `delta = 0` (`<= 2*r_cut`),
    // while at `theta_1 in [0, 1]`, `theta_0 in [0, 0.08 + 0.1*theta_1]` is a wide feasible wedge!
    raw_wedge.ath = vec![1.0, -0.1];
    raw_wedge.bth = vec![0.08];
    let prob_wedge = NormalizedProblem::from_raw(&raw_wedge).expect("normalize wedge");
    let ws_wedge = KktWorkspace::new(&prob_wedge);
    let r_cut = 1e-6;
    match solve_outer_halfspace_cheb_lp(
        &prob_wedge,
        &ws_wedge.pre.a_ineq_norms,
        &ws_wedge.pre.b_th_ineq_norms,
        &[1.0, 0.0],
        0.0,
        r_cut,
        None,
        &mut rws,
    )
    .expect("outer LP")
    {
        OuterHalfspaceCert::Witness { theta_w, r_opt } => {
            assert!(
                r_opt >= 0.05,
                "oblique wedge must yield large r_opt >= 0.05, got {r_opt}"
            );
            assert!(
                theta_w[0] >= r_cut,
                "witness must lie strictly in outer halfspace >= r_cut: {theta_w:?}"
            );
            let poly_lhs = neumaier_dot(&prob_wedge.a_th_norm[0..2], &theta_w);
            assert!(poly_lhs < prob_wedge.b_th_norm[0]);
        }
        other => panic!("expected Witness on feasible 2D oblique wedge, got {other:?}"),
    }

    // Conversely, when `K` caps `theta_0 - 1e-8 * theta_1 <= 5e-8`, the entire `{theta_0 >= 0}` wedge has
    // exact max step `< 1e-6 == r_cut`, so `solve_outer_halfspace_cheb_lp` MUST certify `CertifiedBelowCut`!
    let mut raw_pinch = raw_wedge.clone();
    raw_pinch.ath = vec![1.0, -1e-8];
    raw_pinch.bth = vec![5e-8];
    let prob_pinch = NormalizedProblem::from_raw(&raw_pinch).expect("normalize pinch");
    let ws_pinch = KktWorkspace::new(&prob_pinch);
    assert!(matches!(
        solve_outer_halfspace_cheb_lp(
            &prob_pinch,
            &ws_pinch.pre.a_ineq_norms,
            &ws_pinch.pre.b_th_ineq_norms,
            &[1.0, 0.0],
            0.0,
            r_cut,
            None,
            &mut rws,
        )
        .expect("pinch LP"),
        OuterHalfspaceCert::CertifiedBelowCut
    ));

    // Full offline solve on `raw_wedge` must recover all regions in the oblique wedge with 0 inward probes.
    let sol_w = crate::solve_with_settings(
        &raw_wedge,
        &SolveSettings {
            min_norm_radius: r_cut,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_w.status, SolveStatus::Solved);
    assert_eq!(sol_w.diagnostics.inward_probes, 0);
    let eval_w = empqp_online::ExplicitEvaluator::new(sol_w);
    let online_w = OnlineSolver::from_raw(&raw_wedge).unwrap();
    for &th in &[[0.06, 0.8], [0.12, 0.9], [-0.5, -0.8]] {
        let ev = eval_w.evaluate(&th);
        assert_eq!(
            ev.status,
            EvalStatus::HitExplicit,
            "missing wedge coverage at {th:?}"
        );
        assert!((ev.z[0] - online_w.solve_at(&th).z[0]).abs() <= 1e-9);
    }
}

// ---------------------------------------------------------------------------
// High-Core-Count MT Engine (`Small128`, Dynamic Shards, `steal_cursor`,
// Dekker 1T/4T/16T Equivalence, `--max-mem` Red-Line, & `SharedClauseHub`)
// ---------------------------------------------------------------------------

#[test]
fn test_visited_small128_upgrade_drain_and_memory_budget() {
    use crate::visited::{hash_active_set_key, CellState, LocalVisited, SharedVisited};
    use empqp_core::types::ActiveSetKey;

    // 1) Tier selection & `m_hint()` across 64 / 128 / >128 boundaries.
    let lv64 = LocalVisited::for_m_ineq(64);
    assert!(lv64.is_small64() && !lv64.is_small128());
    assert_eq!(lv64.m_hint(), 64);

    let lv65 = LocalVisited::for_m_ineq(65);
    assert!(!lv65.is_small64() && lv65.is_small128());
    assert_eq!(lv65.m_hint(), 128);

    let lv128 = LocalVisited::for_m_ineq(128);
    assert!(!lv128.is_small64() && lv128.is_small128());
    assert_eq!(lv128.m_hint(), 128);

    let lv129 = LocalVisited::for_m_ineq(129);
    assert!(!lv129.is_small64() && !lv129.is_small128());
    assert_eq!(lv129.m_hint(), 256);

    // 2) `Small128` insert, rehash, duplicate, upsert, `<= 20 B/slot` memory budget, and exact drain.
    let mut s128 = LocalVisited::for_m_ineq(100);
    let n_keys = 1000usize;
    let states_cycle = [
        CellState::Region,
        CellState::Thin,
        CellState::ZeroOrSubEps,
        CellState::Infeas,
        CellState::Licq,
    ];
    let make_u128_key = |i: usize| -> ActiveSetKey {
        let lo = (i as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15u128) & (u64::MAX as u128);
        let hi = (((i as u128) + 17) << 64) | (1u128 << (64 + (i % 64)));
        ActiveSetKey::from_u128(lo | hi)
    };
    for i in 0..n_keys {
        let k = make_u128_key(i);
        let st = states_cycle[i % states_cycle.len()];
        assert_eq!(s128.insert_if_absent(k.clone(), st), None);
        assert_eq!(s128.insert_if_absent(k, CellState::Infeas), Some(st));
    }
    assert!(s128.is_small128());
    assert_eq!(s128.len(), n_keys);
    // 1,000 entries at load factor <= 0.875 => 2,048 slots; exact `18 B/slot <= 20 B/slot` (32B SwissMetaGroup, 0 mirror).
    let expected_slots = 2048usize;
    assert_eq!(s128.memory_bytes(), expected_slots * 18);
    assert!(
        s128.memory_bytes() <= expected_slots * 20,
        "Small128 exceeded 20 B/slot: {} bytes for {} slots",
        s128.memory_bytes(),
        expected_slots
    );
    // Verify lookup & upsert.
    for i in 0..n_keys {
        let k = make_u128_key(i);
        let expected_st = states_cycle[i % states_cycle.len()];
        assert_eq!(s128.get(&k), Some(expected_st));
        if i % 10 == 0 {
            let h = hash_active_set_key(&k);
            assert_eq!(
                s128.upsert_with_hash(k.clone(), h, CellState::Region),
                Some(expected_st)
            );
            assert_eq!(s128.get(&k), Some(CellState::Region));
        }
    }
    // Cross-variant lookup on `Small128` must return `None` without upgrading.
    assert_eq!(s128.get(&ActiveSetKey::U64(0)), None);
    assert!(s128.is_small128());

    let drained_128: Vec<(ActiveSetKey, CellState)> = s128.drain_entries().collect();
    assert_eq!(drained_128.len(), n_keys);
    for (k, _) in &drained_128 {
        assert!(matches!(k, ActiveSetKey::U128(_)));
    }

    // 3) Transparent upgrade chain: empty `Small64 -> Small128 -> General`, preserving all entries & hashes.
    let mut chain = LocalVisited::new();
    assert!(chain.is_small64());
    let k_u128_a = ActiveSetKey::from_u128((1u128 << 70) | 0x1234);
    let k_u128_b = ActiveSetKey::from_u128((1u128 << 127) | 0x5678);
    assert_eq!(
        chain.insert_if_absent(k_u128_a.clone(), CellState::Region),
        None
    );
    assert!(
        chain.is_small128(),
        "empty Small64 receiving U128 must upgrade to Small128"
    );
    assert_eq!(
        chain.insert_if_absent(k_u128_b.clone(), CellState::Thin),
        None
    );
    assert!(chain.is_small128());
    assert!(chain.memory_bytes() <= chain.capacity_slots() * 20);

    let k_u256 = ActiveSetKey::U256([1, 2, 3, 4]);
    let k_dyn = ActiveSetKey::Dyn(vec![0xAA, 0, 0, 0, 0xBB].into_boxed_slice());
    assert_eq!(
        chain.insert_if_absent(k_u256.clone(), CellState::Infeas),
        None
    );
    assert!(!chain.is_small64() && !chain.is_small128() && !chain.is_small256());
    assert_eq!(chain.m_hint(), 65_535);
    assert_eq!(chain.insert_if_absent(k_dyn.clone(), CellState::Licq), None);
    assert_eq!(chain.len(), 4);
    assert_eq!(chain.get(&k_u128_a), Some(CellState::Region));
    assert_eq!(chain.get(&k_u128_b), Some(CellState::Thin));
    assert_eq!(chain.get(&k_u256), Some(CellState::Infeas));
    assert_eq!(chain.get(&k_dyn), Some(CellState::Licq));

    // Migrate General `LocalVisited` via `SharedVisited::from_local` and verify all keys survive intact.
    let sv_gen = SharedVisited::from_local(chain);
    assert_eq!(sv_gen.total_entries(), 4);
    assert_eq!(sv_gen.get(&k_u128_a), Some(CellState::Region));
    assert_eq!(sv_gen.get(&k_u128_b), Some(CellState::Thin));
    assert_eq!(sv_gen.get(&k_u256), Some(CellState::Infeas));
    assert_eq!(sv_gen.get(&k_dyn), Some(CellState::Licq));

    // 4) Non-empty `Small64` receiving a `U128` key must upgrade to `General` keeping both variants distinct.
    let mut mixed = LocalVisited::new();
    let k64 = ActiveSetKey::U64(42);
    let k128 = ActiveSetKey::from_u128(42);
    assert_eq!(mixed.insert_if_absent(k64.clone(), CellState::Region), None);
    assert_eq!(mixed.insert_if_absent(k128.clone(), CellState::Thin), None);
    assert!(!mixed.is_small64() && !mixed.is_small128());
    assert_eq!(mixed.len(), 2);
    assert_eq!(mixed.get(&k64), Some(CellState::Region));
    assert_eq!(mixed.get(&k128), Some(CellState::Thin));
}

#[test]
fn test_shared_visited_dynamic_shards_mem_clamp_and_concurrency() {
    use crate::visited::{
        hash_active_set_key, CellState, ClaimResult, LocalVisited, SharedVisited,
    };
    use empqp_core::types::ActiveSetKey;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // 1) Dynamic shard scaling (256 / 1024 / 4096) and tight `--max-mem` clamps.
    let sv_4 = SharedVisited::from_local_for_threads(LocalVisited::for_m_ineq(64), 4, None);
    assert_eq!(sv_4.num_shards(), 256);

    let sv_16 = SharedVisited::from_local_for_threads(LocalVisited::for_m_ineq(64), 16, None);
    assert_eq!(sv_16.num_shards(), 1024);

    let sv_64_u128 = SharedVisited::from_local_for_threads(LocalVisited::for_m_ineq(100), 64, None);
    assert_eq!(sv_64_u128.num_shards(), 4096);
    // 4096 shards * (16 initial slots * 18 B/slot (`Small128` SwissMetaGroup)) = 1,179,648 B.
    assert_eq!(sv_64_u128.estimated_bytes(), 4096 * 16 * 18);

    let sv_clamp_256 = SharedVisited::from_local_for_threads(
        LocalVisited::for_m_ineq(64),
        64,
        Some(16 * 1024 * 1024),
    );
    assert_eq!(sv_clamp_256.num_shards(), 256);

    let sv_clamp_64 =
        SharedVisited::from_local_for_threads(LocalVisited::for_m_ineq(64), 64, Some(1024 * 1024));
    assert_eq!(sv_clamp_64.num_shards(), 64);

    // 2) High-concurrency claim / wait_if_pending / finalize stress across 1024 and 4096 shards.
    for &(n_cfg_threads, use_u128) in &[(16usize, false), (64usize, true)] {
        let m_hint = if use_u128 { 100 } else { 64 };
        let mut seed_lv = LocalVisited::for_m_ineq(m_hint);
        let seed_key = if use_u128 {
            ActiveSetKey::from_u128(1u128 << 80)
        } else {
            ActiveSetKey::U64(1u64 << 40)
        };
        seed_lv.insert_if_absent(seed_key.clone(), CellState::Region);

        let sv = SharedVisited::from_local_for_threads(seed_lv, n_cfg_threads, None);
        let expected_shards = (n_cfg_threads * 64).next_power_of_two().clamp(256, 4096);
        assert_eq!(sv.num_shards(), expected_shards);
        assert_eq!(sv.total_entries(), 1);
        assert_eq!(sv.get(&seed_key), Some(CellState::Region));

        let n_unique = 1200usize;
        let n_workers = 8usize;
        let stop_flag = AtomicBool::new(false);
        let claimed_total = AtomicUsize::new(0);

        std::thread::scope(|scope| {
            for tid in 0..n_workers {
                let sv_ref = &sv;
                let stop_ref = &stop_flag;
                let claimed_ref = &claimed_total;
                scope.spawn(move || {
                    for idx in 0..n_unique {
                        let k_id = (idx.wrapping_mul(13) + tid * 7) % n_unique;
                        let key = if use_u128 {
                            ActiveSetKey::from_u128(((k_id as u128 + 1) << 65) | (k_id as u128))
                        } else {
                            ActiveSetKey::U64((k_id as u64) + 1)
                        };
                        let h = hash_active_set_key(&key);
                        let target_st = if k_id.is_multiple_of(3) {
                            CellState::Region
                        } else if k_id % 3 == 1 {
                            CellState::Thin
                        } else {
                            CellState::Infeas
                        };
                        match sv_ref.try_claim_with_hash(key.clone(), h) {
                            ClaimResult::Claimed => {
                                claimed_ref.fetch_add(1, Ordering::Relaxed);
                                sv_ref.finalize_with_hash(key, h, target_st);
                            }
                            ClaimResult::Existing(CellState::Pending) => {
                                let resolved =
                                    sv_ref.wait_if_pending_with_hash(&key, h, stop_ref, None);
                                assert_eq!(resolved, target_st);
                            }
                            ClaimResult::Existing(st) => {
                                assert_eq!(st, target_st);
                            }
                        }
                    }
                });
            }
        });

        assert_eq!(claimed_total.load(Ordering::Relaxed), n_unique);
        assert_eq!(sv.total_entries(), n_unique + 1);
        assert!(sv.estimated_bytes() > 0);
        for k_id in 0..n_unique {
            let key = if use_u128 {
                ActiveSetKey::from_u128(((k_id as u128 + 1) << 65) | (k_id as u128))
            } else {
                ActiveSetKey::U64((k_id as u64) + 1)
            };
            let expected_st = if k_id.is_multiple_of(3) {
                CellState::Region
            } else if k_id % 3 == 1 {
                CellState::Thin
            } else {
                CellState::Infeas
            };
            assert_eq!(sv.get(&key), Some(expected_st));
        }
    }

    // 3) Load-threshold invariant: duplicate `try_claim` / `finalize` right at the 70% `Bucket64` load
    //    threshold must never trigger spurious rehash, and `estimated_bytes()` must remain exact.
    {
        let sv = SharedVisited::from_local_for_threads(LocalVisited::for_m_ineq(64), 16, None);
        assert_eq!(sv.num_shards(), 1024);
        let init_bytes = sv.estimated_bytes();
        // 1024 shards * 4 `Bucket64` buckets (`16.div_ceil(7).next_power_of_two() = 4`, 28 slots) * 64 B.
        assert_eq!(init_bytes, 1024 * 4 * 64);

        // Find 20 distinct `U64` keys that all route to shard 0 (`(h >> 54) == 0`).
        let mut shard0_keys = Vec::with_capacity(20);
        let mut raw_w = 1u64;
        while shard0_keys.len() < 20 {
            let k = ActiveSetKey::U64(raw_w);
            if (hash_active_set_key(&k) >> 54) == 0 {
                shard0_keys.push(k);
            }
            raw_w += 1;
        }
        // Insert 19 keys into shard 0 (`19 * 10 <= 28 * 7 = 196`, next insert `20 * 10 > 196`).
        for k in &shard0_keys[..19] {
            assert_eq!(sv.try_claim(k.clone()), ClaimResult::Claimed);
            sv.finalize(k.clone(), CellState::Region);
        }
        assert_eq!(sv.total_entries(), 19);
        assert_eq!(sv.estimated_bytes(), init_bytes);

        // Duplicate claims and finalizes at the exact 70% threshold must NOT rehash shard 0!
        for _ in 0..3 {
            for k in &shard0_keys[..19] {
                assert_eq!(
                    sv.try_claim(k.clone()),
                    ClaimResult::Existing(CellState::Region)
                );
                sv.finalize(k.clone(), CellState::Region);
            }
        }
        assert_eq!(sv.total_entries(), 19);
        assert_eq!(
            sv.estimated_bytes(),
            init_bytes,
            "duplicate claim/finalize at 70% threshold must not trigger rehash"
        );

        // Claiming a 20th distinct key in shard 0 grows shard 0 cleanly from 4 -> 8 buckets (+4 * 64 B).
        assert_eq!(sv.try_claim(shard0_keys[19].clone()), ClaimResult::Claimed);
        sv.finalize(shard0_keys[19].clone(), CellState::Thin);
        assert_eq!(sv.total_entries(), 20);
        assert_eq!(sv.estimated_bytes(), init_bytes + 4 * 64);
    }
}

#[test]
fn test_mt_steal_cursor_full_victim_coverage() {
    use crate::mt::{initial_steal_cursor, steal_victim_at_step};

    for &n_workers in &[2usize, 3, 4, 7, 8, 14, 16, 21, 35, 64, 105] {
        for worker_id in 0..n_workers {
            for cursor in 0..n_workers {
                let mut visited: Vec<usize> = (0..n_workers)
                    .filter_map(|step| steal_victim_at_step(worker_id, cursor, step, n_workers))
                    .collect();
                assert_eq!(
                    visited.len(),
                    n_workers - 1,
                    "n={n_workers}, worker={worker_id}, cursor={cursor}: wrong victim count"
                );
                assert!(
                    !visited.contains(&worker_id),
                    "steal sequence must never target self"
                );
                visited.sort_unstable();
                let expected: Vec<usize> = (0..n_workers).filter(|&v| v != worker_id).collect();
                assert_eq!(
                    visited, expected,
                    "n={n_workers}, worker={worker_id}, cursor={cursor}: skipped or duplicated victim"
                );
            }
        }
        let mut starts: Vec<usize> = (0..n_workers)
            .map(|w| initial_steal_cursor(w, n_workers))
            .collect();
        starts.sort_unstable();
        let expected: Vec<usize> = (0..n_workers).collect();
        assert_eq!(
            starts, expected,
            "initial_steal_cursor must form a bijection across all n={n_workers}"
        );
    }
}

#[test]
fn test_mt_dekker_1t_4t_16t_equivalence_and_max_mem_redline() {
    use crate::engine::solve_with_settings;
    use crate::farkas_clause::{ClauseMask, ClauseRecord, FarkasClauseCache, SharedClauseHub};
    use crate::mt::run_exploration_mt;
    use crate::sinks::FullExplicitSink;
    use empqp_core::types::{ActiveSetKey, SolveSettings};

    let sorted_sets = |sol: &empqp_core::types::ExplicitSolution| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..sol.n_regions)
            .map(|r| sol.region_active_set(r).to_vec())
            .collect();
        v.sort();
        v
    };

    // 1) Synthetic asymmetric coupled 4D mpQP (`81` regions) under 1T vs 4T vs 16T.
    let (n, m, p) = (4, 8, 4);
    let mut h = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * p];
    let mut a = vec![0.0; m * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.17 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.21;
            h[(i + 1) * n + i] = 0.21;
        }
        f_th[i * p + i] = -(1.5 + 0.13 * (i as f64));
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
    }
    let raw_4d = make_raw(
        n,
        m,
        p,
        h,
        vec![0.05, -0.07, 0.09, -0.04],
        f_th,
        a,
        vec![0.35, 0.30, 0.32, 0.28, 0.36, 0.31, 0.33, 0.29],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );
    let sol_1t = solve_with_settings(
        &raw_4d,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let sol_4t = solve_with_settings(
        &raw_4d,
        &SolveSettings {
            threads: 4,
            ..SolveSettings::default()
        },
    );
    let sol_16t = solve_with_settings(
        &raw_4d,
        &SolveSettings {
            threads: 16,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_1t.status, SolveStatus::Solved);
    assert_eq!(sol_4t.status, SolveStatus::Solved);
    assert_eq!(sol_16t.status, SolveStatus::Solved);
    assert_eq!(sol_1t.n_regions, 81);
    assert_eq!(sorted_sets(&sol_1t), sorted_sets(&sol_4t));
    assert_eq!(sorted_sets(&sol_1t), sorted_sets(&sol_16t));
    assert_eq!(sol_16t.diagnostics.inward_probes, 0);
    assert_eq!(sol_16t.diagnostics.zero_vol_expanded, 0);

    // 2) Repeated direct `run_exploration_mt` at 16T to stress Dekker sleep/wakeup/termination
    //    under heavy thread oversubscription (zero deadlock, zero premature termination).
    let prob_4d = NormalizedProblem::from_raw(&raw_4d).unwrap();
    let online_4d = OnlineSolver::from_normalized(&prob_4d).unwrap();
    let default_limits = ResourceLimits::default();
    for round in 0..3usize {
        let mut ctx = ExplorationCtx::new(
            &prob_4d,
            &online_4d,
            R_MIN,
            true,
            &default_limits,
            std::time::Instant::now(),
            0,
            None,
        );
        let seed_key = ActiveSetKey::empty(prob_4d.m_ineq);
        assert!(ctx.classify_seed_key(seed_key).unwrap().is_expandable());
        let mut sink = FullExplicitSink::new(raw_4d.n, raw_4d.m, raw_4d.p, true, None);
        let (res, diag, _, _) = run_exploration_mt(ctx, 16, &mut sink);
        assert!(res.is_ok(), "16T direct MT round {round} failed: {res:?}");
        let sol_direct = sink.into_solution(
            SolveStatus::Solved,
            prob_4d.class,
            R_MIN,
            prob_4d.theta_center.clone(),
            prob_4d.theta_scale.clone(),
            None,
            diag,
        );
        assert_eq!(sol_direct.n_regions, 81);
        assert_eq!(sorted_sets(&sol_1t), sorted_sets(&sol_direct));
    }

    // 3) `m = 80` (`Small128` + `U128`) 1T vs 4T vs 16T exact equivalence.
    let m80 = 80usize;
    let mut a80 = Vec::with_capacity(m80 * 2);
    let mut b80 = Vec::with_capacity(m80);
    for i in 0..m80 {
        let ang = 2.0 * std::f64::consts::PI * (i as f64) / (m80 as f64);
        a80.push(ang.cos());
        a80.push(ang.sin());
        b80.push(0.5);
    }
    let raw_80 = make_raw(
        2,
        m80,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        a80,
        b80,
        vec![0.0; m80 * 2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let s80_1t = solve_with_settings(
        &raw_80,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let s80_16t = solve_with_settings(
        &raw_80,
        &SolveSettings {
            threads: 16,
            ..SolveSettings::default()
        },
    );
    assert_eq!(s80_1t.status, SolveStatus::Solved);
    assert_eq!(s80_16t.status, SolveStatus::Solved);
    assert!(s80_1t.n_regions >= 81);
    assert_eq!(sorted_sets(&s80_1t), sorted_sets(&s80_16t));

    // 4) Self-contained synthetic dense-H coupled 3D mpQP 1T vs 4T vs 16T exact equivalence.
    let raw_syn = make_raw(
        3,
        8,
        3,
        vec![2.2, 0.3, -0.1, 0.3, 2.0, 0.25, -0.1, 0.25, 1.8],
        vec![0.0; 3],
        vec![-1.5, 0.2, 0.0, 0.1, -1.4, 0.2, 0.0, 0.1, -1.6],
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, 1.0, 1.0, 0.5, -1.0, 0.5, -1.0,
        ],
        vec![0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.7, 0.7],
        vec![0.0; 24],
        vec![-1.0; 3],
        vec![1.0; 3],
    );
    let p1 = solve_with_settings(
        &raw_syn,
        &SolveSettings {
            threads: 1,
            ..SolveSettings::benchmark()
        },
    );
    let p4 = solve_with_settings(
        &raw_syn,
        &SolveSettings {
            threads: 4,
            ..SolveSettings::benchmark()
        },
    );
    let p16 = solve_with_settings(
        &raw_syn,
        &SolveSettings {
            threads: 16,
            ..SolveSettings::benchmark()
        },
    );
    assert_eq!(p1.status, SolveStatus::Solved);
    assert_eq!(p4.status, SolveStatus::Solved);
    assert_eq!(p16.status, SolveStatus::Solved);
    assert!(p1.n_regions >= 15);
    assert_eq!(sorted_sets(&p1), sorted_sets(&p4));
    assert_eq!(sorted_sets(&p1), sorted_sets(&p16));

    // 5) Strict `--max-mem` red-line enforcement under 4T and 16T (including tight `< 16 MiB` clamp).
    for &threads in &[4usize, 16usize] {
        let mut tight_s = SolveSettings {
            threads,
            ..SolveSettings::default()
        };
        tight_s.limits.max_memory_bytes = Some(32 * 1024);
        let sol_tight = solve_with_settings(&raw_4d, &tight_s);
        assert_eq!(
            sol_tight.status,
            SolveStatus::MemoryLimitReached,
            "threads={threads} must honor 32 KiB max_memory_bytes strictly"
        );

        let mut mod_s = SolveSettings {
            threads,
            ..SolveSettings::default()
        };
        mod_s.limits.max_memory_bytes = Some(8 * 1024 * 1024);
        let sol_mod = solve_with_settings(&raw_4d, &mod_s);
        assert_eq!(
            sol_mod.status,
            SolveStatus::Solved,
            "threads={threads} with 8 MiB budget should solve 81-region 4D QP cleanly"
        );
        assert_eq!(sorted_sets(&sol_1t), sorted_sets(&sol_mod));
    }
    // Direct `run_exploration_mt` tight-memory test (`32 KiB` at 16T) guaranteeing MT memory-abort path coverage.
    {
        let tight_limits = ResourceLimits {
            max_memory_bytes: Some(32 * 1024),
            ..ResourceLimits::default()
        };
        let mut ctx = ExplorationCtx::new(
            &prob_4d,
            &online_4d,
            R_MIN,
            true,
            &tight_limits,
            std::time::Instant::now(),
            0,
            None,
        );
        let seed_key = ActiveSetKey::empty(prob_4d.m_ineq);
        assert!(ctx.classify_seed_key(seed_key).unwrap().is_expandable());
        let mut sink = FullExplicitSink::new(raw_4d.n, raw_4d.m, raw_4d.p, true, Some(32 * 1024));
        let (res, _, _, _) = run_exploration_mt(ctx, 16, &mut sink);
        assert_eq!(
            res,
            Err(SolveStatus::MemoryLimitReached),
            "direct 16T MT path must abort cleanly with MemoryLimitReached under 32 KiB cap"
        );
    }

    // 6) `SharedClauseHub` non-blocking concurrent `publish` / `sync_into` & `O(1)` `heap_bytes()`.
    let base_cache = FarkasClauseCache::new(&prob_4d);
    assert!(base_cache.is_enabled());
    let hub = SharedClauseHub::from_local(&base_cache);
    assert_eq!(hub.len_hint(), 0);
    assert_eq!(hub.heap_bytes(), 0);

    std::thread::scope(|scope| {
        for tid in 0..8usize {
            let hub_ref = &hub;
            let prob_ref = &prob_4d;
            scope.spawn(move || {
                let mut local = FarkasClauseCache::new(prob_ref);
                let mut synced = 0usize;
                for i in 0..32usize {
                    let bit_a = (tid + i) % 8;
                    let bit_b = (tid + i + 1) % 8;
                    let nm = (1u64 << bit_a) | (1u64 << bit_b);
                    let _ = hub_ref.publish(ClauseRecord {
                        mask: ClauseMask::W1([nm], [0]),
                        s_mu: 0.25,
                        s_lam: 0.0,
                    });
                    hub_ref.sync_into(&mut synced, &mut local);
                    let _ = hub_ref.heap_bytes();
                }
                hub_ref.sync_into(&mut synced, &mut local);
            });
        }
    });
    assert!(hub.len_hint() > 0);
    assert!(
        hub.heap_bytes() >= hub.len_hint() * std::mem::size_of::<ClauseRecord>(),
        "O(1) cached heap_bytes ({}) must bound stored clause records ({})",
        hub.heap_bytes(),
        hub.len_hint() * std::mem::size_of::<ClauseRecord>()
    );
}

#[test]
fn test_mt_max_mem_out_batch_and_sink_panic_unwind() {
    use crate::engine::solve_with_sink;
    use crate::mt::run_exploration_mt;
    use crate::sinks::CountOnlySink;
    use empqp_core::types::{ActiveSetKey, RegionSink, RegionView, SolveSettings};

    // Asymmetric coupled 4D mpQP (`81` regions).
    let (n, m, p) = (4, 8, 4);
    let mut h = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * p];
    let mut a = vec![0.0; m * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.17 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.21;
            h[(i + 1) * n + i] = 0.21;
        }
        f_th[i * p + i] = -(1.5 + 0.13 * (i as f64));
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
    }
    let raw_4d = make_raw(
        n,
        m,
        p,
        h,
        vec![0.05, -0.07, 0.09, -0.04],
        f_th,
        a,
        vec![0.35, 0.30, 0.32, 0.28, 0.36, 0.31, 0.33, 0.29],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );
    let prob_4d = NormalizedProblem::from_raw(&raw_4d).unwrap();
    let online_4d = OnlineSolver::from_normalized(&prob_4d).unwrap();

    // 1) Mid-run `--max-mem` accounting for worker `out_batch` even with a zero-byte `CountOnlySink`:
    //    16 workers * 64-slot `out_batch` + worker workspaces + 64-shard visited exceed 220 KiB
    //    once regions populate `out_batch`, so MT must abort cleanly with `MemoryLimitReached`.
    {
        let mid_limits = ResourceLimits {
            max_memory_bytes: Some(220 * 1024),
            ..ResourceLimits::default()
        };
        let mut ctx = ExplorationCtx::new(
            &prob_4d,
            &online_4d,
            R_MIN,
            true,
            &mid_limits,
            std::time::Instant::now(),
            0,
            None,
        );
        let seed_key = ActiveSetKey::empty(prob_4d.m_ineq);
        assert!(ctx.classify_seed_key(seed_key).unwrap().is_expandable());
        let mut count_sink = CountOnlySink::new();
        let (res, _, _, _) = run_exploration_mt(ctx, 16, &mut count_sink);
        assert_eq!(
            res,
            Err(SolveStatus::MemoryLimitReached),
            "16T with 220 KiB cap must include worker out_batch bytes and return MemoryLimitReached"
        );
    }

    // 2) Custom `RegionSink::on_region` deliberate panic must unwind cleanly without deadlocking
    //    `std::thread::scope` (both via direct `run_exploration_mt` and `solve_with_sink` MT escalation).
    struct PanickingSink {
        panic_at: usize,
        seen: usize,
    }
    impl RegionSink for PanickingSink {
        fn on_region(&mut self, _view: &RegionView<'_>) -> Result<(), SolveStatus> {
            self.seen += 1;
            if self.seen == self.panic_at {
                panic!("deliberate RegionSink panic for MT unwind regression");
            }
            Ok(())
        }
    }

    let direct_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let default_limits = ResourceLimits::default();
        let mut ctx = ExplorationCtx::new(
            &prob_4d,
            &online_4d,
            R_MIN,
            true,
            &default_limits,
            std::time::Instant::now(),
            0,
            None,
        );
        let seed_key = ActiveSetKey::empty(prob_4d.m_ineq);
        assert!(ctx.classify_seed_key(seed_key).unwrap().is_expandable());
        let mut sink = PanickingSink {
            panic_at: 3,
            seen: 0,
        };
        let _ = run_exploration_mt(ctx, 8, &mut sink);
    }));
    assert!(
        direct_panic.is_err(),
        "direct MT must propagate RegionSink panic without deadlocking workers"
    );

    let full_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut sink = PanickingSink {
            panic_at: 35,
            seen: 0,
        };
        let settings = SolveSettings {
            threads: 8,
            ..SolveSettings::default()
        };
        let _ = solve_with_sink(&raw_4d, &settings, &mut sink);
    }));
    assert!(
        full_panic.is_err(),
        "solve_with_sink MT escalation must propagate RegionSink panic without deadlocking workers"
    );
}

// ===========================================================================
// Four-Layer Strictly Certified Big-M Presolve & Extended KBox Tests
// ===========================================================================

#[test]
fn test_presolve_layer0_fbbt_and_safe_collinear_dominance() {
    use crate::presolve::{presolve_bigm_box_fast, presolve_dedup_identical_ineq};
    use empqp_core::types::MpqpRaw;

    // 1) Unboxed anti-false-drop counterexample: `z_1` is UNBOUNDED, row 0 is `z_0 <= 1.0`,
    //    row 2 is exact-collinear `z_0 <= 10.0` (MUST be dropped), while row 3 is near-parallel
    //    `z_0 + 1e-12 * z_1 <= 10.0` (MUST SURVIVE both dedup and FBBT!).
    {
        let raw_unb = make_raw(
            2,
            4,
            2,
            vec![2.0, 0.0, 0.0, 0.0], // PSD (H_11 = 0)
            vec![0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![
                1.0, 0.0, // row 0: z_0 <= 1.0
                -1.0, 0.0, // row 1: -z_0 <= 1.0
                1.0, 0.0, // row 2: exact collinear z_0 <= 10.0 (strictly dominated)
                1.0, 1e-12, // row 3: near-parallel with unbounded z_1 (MUST survive!)
            ],
            vec![1.0, 1.0, 10.0, 10.0],
            vec![0.0; 8],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let mut prob = NormalizedProblem::from_raw(&raw_unb).expect("normalize unb");
        let d_dedup = presolve_dedup_identical_ineq(&mut prob);
        assert_eq!(
            d_dedup, 0,
            "non-identical rows must not be dropped by exact dedup"
        );
        let d_l0 = presolve_bigm_box_fast(&mut prob);
        assert_eq!(
            d_l0, 1,
            "Layer-0 unboxed exact collinear dominance must drop ONLY exact collinear row 2"
        );
        assert!(
            !prob.ineq_orig_indices.contains(&2),
            "exact collinear row 2 must be removed"
        );
        assert!(
            prob.ineq_orig_indices.contains(&3),
            "near-parallel row 3 on unbounded z_1 MUST survive unboxed collinear dominance & FBBT"
        );
    }

    // 2) Multi-round FBBT chain (`z_0 -> z_1 -> z_2 -> z_3`) + post-box near-parallel dominance + Big-M drop (0-LP!).
    {
        let (n, p) = (4usize, 2usize);
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut b_th = Vec::new();
        let mut push_row = |row: [f64; 4], rhs: f64, bt: [f64; 2]| {
            a.extend_from_slice(&row);
            b.push(rhs);
            b_th.extend_from_slice(&bt);
        };
        // Only z_0 has axis bounds: |z_0| <= 1.0
        push_row([1.0, 0.0, 0.0, 0.0], 1.0, [0.0, 0.0]);
        push_row([-1.0, 0.0, 0.0, 0.0], 1.0, [0.0, 0.0]);
        // Chain |z_1 - z_0| <= 1, |z_2 - z_1| <= 1, |z_3 - z_2| <= 1 => |z_3| <= 4 in 3 FBBT rounds
        push_row([-1.0, 1.0, 0.0, 0.0], 1.0, [0.0, 0.0]);
        push_row([1.0, -1.0, 0.0, 0.0], 1.0, [0.0, 0.0]);
        push_row([0.0, -1.0, 1.0, 0.0], 1.0, [0.0, 0.0]);
        push_row([0.0, 1.0, -1.0, 0.0], 1.0, [0.0, 0.0]);
        push_row([0.0, 0.0, -1.0, 1.0], 1.0, [0.0, 0.0]);
        push_row([0.0, 0.0, 1.0, -1.0], 1.0, [0.0, 0.0]);
        // Near-parallel pair where post-box dominance drops row 9 (using certified |z_3| <= 4)
        push_row([1.0, 0.0, 0.0, 1.0], 3.0, [0.0, 0.0]); // row 8 (tighter, inside max 5)
        push_row([1.0, 0.0, 0.0, 1.0 + 1e-13], 3.5, [0.0, 0.0]); // row 9 (near-parallel dominated!)
                                                                 // 12 Big-M rows on z_0..z_3
        for k in 0..12 {
            let ang = (k as f64) * 0.41;
            push_row(
                [ang.cos(), ang.sin(), 0.5 * ang.cos(), -0.5 * ang.sin()],
                100.0 + 5.0 * (k as f64),
                [0.2, -0.1],
            );
        }
        let m = b.len();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let raw_chain = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![-1.0, 0.0, 0.0, -1.0, 0.2, -0.3, -0.1, 0.4],
            a,
            b,
            b_th,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let mut prob = NormalizedProblem::from_raw(&raw_chain).expect("normalize chain");
        let dropped = presolve_bigm_box_fast(&mut prob);
        assert!(
            dropped >= 13,
            "3-round FBBT + post-box near-parallel dominance must drop >= 13 rows in 0 LPs (got {dropped})"
        );
        assert!(
            !prob.ineq_orig_indices.contains(&9),
            "post-box near-parallel row 9 must be eliminated once FBBT certifies finite box"
        );
        let sol = solve_explicit(&raw_chain);
        assert_eq!(sol.status, SolveStatus::Solved);
        let rep = empqp_verify::verify_solution(&raw_chain, &sol);
        assert!(
            rep.passed && rep.max_kkt_err <= 1e-9,
            "Layer-0 FBBT chain verify failed: {:?}",
            rep.fail_reasons
        );
    }

    // 3) Empty/infeasible polytope fail-closed: `z_0 <= -1` & `-z_0 <= -1` (non-collinear row `z_0 + z_1 <= 100`)
    //    must trigger empty-box FBBT abort and drop ZERO rows.
    {
        let raw_inf: MpqpRaw = make_raw(
            2,
            5,
            1,
            vec![2.0, 0.0, 0.0, 2.0],
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
            vec![-1.0, -1.0, 1.0, 1.0, 100.0],
            vec![0.0; 5],
            vec![-1.0],
            vec![1.0],
        );
        let mut prob_inf = NormalizedProblem::from_raw(&raw_inf).expect("normalize infeasible");
        assert_eq!(
            presolve_bigm_box_fast(&mut prob_inf),
            0,
            "infeasible box must fail-closed and drop 0 rows"
        );
    }
}

#[test]
fn test_presolve_layer1_neumann_zbox_large_m_and_unbounded_abort() {
    use crate::presolve::{
        presolve_bigm_box_fast, presolve_certified_bigm, presolve_certified_bigm_with_deadline,
    };

    // 1) Large `m = 400 > 256` rotated bounded polytope with ZERO axis bounds (so Layer 0 drops 0,
    //    forcing Layer 1 `2n`-LP Neumann contraction to certify the `z`-box and drop all 392 Big-M rows).
    {
        let (n, p) = (3usize, 2usize);
        let mut a = Vec::with_capacity(400 * n);
        let mut b = Vec::with_capacity(400);
        let mut b_th = Vec::with_capacity(400 * p);
        for &s0 in &[-1.0f64, 1.0] {
            for &s1 in &[-1.0f64, 1.0] {
                for &s2 in &[-1.0f64, 1.0] {
                    a.extend_from_slice(&[s0, s1, s2]);
                    b.push(1.5);
                    b_th.extend_from_slice(&[0.15 * s0, 0.1 * s1]);
                }
            }
        }
        for k in 0..392usize {
            let t = (k as f64) * 0.37 + 0.11;
            let (v0, v1, v2) = (t.cos(), (1.7 * t).sin(), (0.6 * t).cos());
            let inv = 1.0 / (v0 * v0 + v1 * v1 + v2 * v2).sqrt();
            a.extend_from_slice(&[v0 * inv, v1 * inv, v2 * inv]);
            b.push(500.0 + (k as f64));
            b_th.extend_from_slice(&[0.2, -0.1]);
        }
        let m = b.len();
        assert_eq!(m, 400);
        let raw = make_raw(
            n,
            m,
            p,
            vec![2.0, 0.2, 0.1, 0.2, 2.0, -0.15, 0.1, -0.15, 2.0],
            vec![0.1, -0.2, 0.05],
            vec![-1.2, 0.3, 0.4, -1.1, -0.5, 0.7],
            a,
            b,
            b_th,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let mut prob = NormalizedProblem::from_raw(&raw).expect("normalize m=400");
        assert_eq!(
            presolve_bigm_box_fast(&mut prob),
            0,
            "rotated octahedron has no axis bounds so Layer-0 FBBT must drop 0"
        );
        let d_l1 = presolve_certified_bigm_with_deadline(&mut prob, None);
        assert!(
            d_l1 >= 392,
            "Layer-1 Neumann box must drop all 392 Big-M rows on m=400 (got {d_l1})"
        );
        assert!(prob.m_ineq <= 8);

        let sol = solve_explicit(&raw);
        assert_eq!(sol.status, SolveStatus::Solved);
        let rep = empqp_verify::verify_solution(&raw, &sol);
        assert!(
            rep.passed && rep.max_kkt_err <= 1e-9,
            "Layer-1 m=400 verify failed: {:?}",
            rep.fail_reasons
        );
    }

    // 2) Unbounded `z_2` direction counterexample (pure LP, so Layer 2 does not apply):
    //    `z_0, z_1` bounded by rotated diamond (0 axis rows -> Layer 0 drops 0), `z_2` UNBOUNDED below,
    //    plus 20 Big-M rows on `z_0 + z_1` (`has_bigm_outlier == true`) and row 24 `z_0 + 1e-12*z_2 <= 200`.
    //    Layer 1 `max -z_2` is unbounded -> must fail-closed, and row 24 MUST survive all layers!
    {
        let (n, p) = (3usize, 2usize);
        let mut a = vec![
            1.0, 1.0, 0.0, // rotated diamond |z_0| + |z_1| <= 1.5 (no axis rows)
            1.0, -1.0, 0.0, //
            -1.0, 1.0, 0.0, //
            -1.0, -1.0, 0.0, //
        ];
        let mut b = vec![1.5, 1.5, 1.5, 1.5];
        let mut b_th = vec![0.0; 4 * p];
        for k in 0..20usize {
            a.extend_from_slice(&[1.0, 1.0, 0.0]);
            b.push(200.0 + (k as f64) * 5.0);
            b_th.extend_from_slice(&[0.0, 0.0]);
        }
        // Row 24: `z_0 + 1e-12 * z_2 <= 200.0` (only upper bound on `z_2`; `z_2 -> -inf` unbounded!).
        let critical_row = b.len();
        a.extend_from_slice(&[1.0, 0.0, 1e-12]);
        b.push(200.0);
        b_th.extend_from_slice(&[0.0, 0.0]);
        let m = b.len();
        let raw_unb = make_raw(
            n,
            m,
            p,
            vec![0.0; n * n], // LinearProgram
            vec![0.0, 0.0, -1.0],
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            a,
            b,
            b_th,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let mut prob_unb = NormalizedProblem::from_raw(&raw_unb).expect("normalize unb lp");
        let _ = presolve_certified_bigm(&mut prob_unb);
        assert!(
            prob_unb.ineq_orig_indices.contains(&critical_row),
            "unbounded z_2 row {critical_row} (`z_0 + 1e-12*z_2 <= 200`) MUST survive all presolve layers!"
        );
    }
}

#[test]
fn test_presolve_layer2_ldp_opt_ball_dense_h_unbounded_bigm() {
    use crate::engine::solve_with_settings_prof;
    use crate::presolve::presolve_certified_bigm;
    use empqp_core::types::SolveSettings;

    // 1) Dense SPD `H` (`!is_h_red_diag`) + UNBOUNDED feasible domain (recession ray `d = (0, 0, +1)`!)
    //    + `z = 0` INFEASIBLE (exercises 1-LP constant `u_pol` + dense-H Cholesky spectral bound `eps_H`)
    //    + 30 Big-M rows!
    let (n, p) = (3usize, 2usize);
    let h_dense = vec![
        4.0, 1.5, 0.7, //
        1.5, 3.5, -0.8, //
        0.7, -0.8, 3.0,
    ];
    let f = vec![0.4, -0.3, 0.2];
    let f_th = vec![-2.5, 0.6, 0.5, -2.2, -0.7, 1.4];

    let core_a = vec![
        -1.0, -1.0, 0.0, // row 0: z_0 + z_1 >= 0.5 - 0.2*th_0 (z=0 infeasible!)
        0.0, -1.0, -1.0, // row 1: z_1 + z_2 >= 0.4 - 0.2*th_1 (z=0 infeasible!)
        -1.0, 0.0, 0.0, // row 2: z_0 >= 0.2 - 0.1*th_0
    ];
    let core_b = vec![-0.5, -0.4, -0.2];
    let core_bt = vec![0.2, 0.0, 0.0, 0.2, 0.1, 0.0];

    let mut full_a = core_a.clone();
    let mut full_b = core_b.clone();
    let mut full_bt = core_bt.clone();
    for k in 0..30usize {
        let ang = 0.2 + 0.04 * (k as f64);
        // `a_2 = -0.1 < 0` guarantees `d = (0, 0, +1)` remains a recession ray of the FULL polytope!
        full_a.extend_from_slice(&[ang.cos().abs() + 0.2, ang.sin().abs() + 0.2, -0.1]);
        full_b.push(500.0 + 10.0 * (k as f64));
        full_bt.extend_from_slice(&[0.15, -0.1]);
    }

    let raw_core = make_raw(
        n,
        core_b.len(),
        p,
        h_dense.clone(),
        f.clone(),
        f_th.clone(),
        core_a,
        core_b,
        core_bt,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let raw_full = make_raw(
        n,
        full_b.len(),
        p,
        h_dense.clone(),
        f,
        f_th.clone(),
        full_a,
        full_b,
        full_bt,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );

    // Direct presolve check: all 30 Big-M rows MUST be eliminated by Layer 2 despite unbounded `P(theta)`!
    let mut prob_full = NormalizedProblem::from_raw(&raw_full).expect("normalize dense H full");
    let dropped = presolve_certified_bigm(&mut prob_full);
    assert_eq!(
        dropped, 30,
        "Layer-2 1-LP dense-H optimal ball must drop all 30 Big-M rows (got {dropped})"
    );
    assert_eq!(prob_full.ineq_orig_indices, vec![0, 1, 2]);

    // End-to-end equivalence: `raw_full` (with Layer-2 presolve) MUST match `raw_core` (100% same `n_regions` & active sets)
    // AND pass independent zero-trust `empqp-verify` on the original `raw_full`!
    let sol_core = solve_explicit(&raw_core);
    let (sol_full, ps_full, _) = solve_with_settings_prof(&raw_full, &SolveSettings::default());
    assert_eq!(sol_core.status, SolveStatus::Solved);
    assert_eq!(sol_full.status, SolveStatus::Solved);
    assert_eq!(ps_full.presolve.bigm_dropped, 30);
    assert_eq!(
        sol_full.n_regions, sol_core.n_regions,
        "Layer-2 presolve must preserve exact region count ({} vs {})",
        sol_full.n_regions, sol_core.n_regions
    );
    assert!(sol_full.n_regions >= 2);
    let mut as_core: Vec<Vec<u32>> = (0..sol_core.n_regions)
        .map(|r| sol_core.region_active_set(r).to_vec())
        .collect();
    let mut as_full: Vec<Vec<u32>> = (0..sol_full.n_regions)
        .map(|r| sol_full.region_active_set(r).to_vec())
        .collect();
    as_core.sort();
    as_full.sort();
    assert_eq!(
        as_full, as_core,
        "Layer-2 presolve must preserve 100% identical active-set partition"
    );
    let rep = empqp_verify::verify_solution(&raw_full, &sol_full);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "Layer-2 dense-H verify_solution failed: {:?}",
        rep.fail_reasons
    );

    // 2) Anti-false-drop check: when large `f` drives `z*(theta)` into a distant constraint (`rhs = 50`),
    //    Layer 2 MUST NOT drop that active distant constraint!
    let raw_active_far = make_raw(
        n,
        4,
        p,
        h_dense,
        vec![-300.0, -300.0, 0.0], // Unconstrained optimum has `z_0 + z_1 > 100 > 50`!
        f_th,
        vec![
            -1.0, -1.0, 0.0, //
            0.0, -1.0, -1.0, //
            -1.0, 0.0, 0.0, //
            1.0, 1.0, -0.1, // row 3: distant but ACTIVE at optimum!
        ],
        vec![-0.5, -0.4, -0.2, 50.0],
        vec![0.2, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mut prob_far = NormalizedProblem::from_raw(&raw_active_far).expect("normalize active far");
    let _ = presolve_certified_bigm(&mut prob_far);
    assert!(
        prob_far.ineq_orig_indices.contains(&3),
        "Layer-2 MUST NOT drop an active distant constraint on an unbounded dense-H QP"
    );
    let sol_far = solve_explicit(&raw_active_far);
    assert_eq!(sol_far.status, SolveStatus::Solved);
    let rep_far = empqp_verify::verify_solution(&raw_active_far, &sol_far);
    assert!(
        rep_far.passed && rep_far.max_kkt_err <= 1e-9,
        "active-far verify_solution failed: {:?}",
        rep_far.fail_reasons
    );
}

#[test]
fn test_presolve_layer3_kbox_p20_cutting_plane_and_adaptive_probe_fuse() {
    use crate::presolve::{compute_certified_k_box, presolve_certified_bigm};

    // 1) `p = 20`, `m = 160 > 128` cutting-plane `KBox` + `k_th = 2` parameter polytope tightening.
    {
        let (n, p, m) = (4usize, 20usize, 160usize);
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![0.0f64; m];
        let mut b_th = vec![0.0f64; m * p];
        // Rows 0..8: axis box `|z_j| <= 1.0`
        for j in 0..n {
            a[(2 * j) * n + j] = 1.0;
            b[2 * j] = 1.0;
            a[(2 * j + 1) * n + j] = -1.0;
            b[2 * j + 1] = 1.0;
        }
        // Rows 8..159: 151 non-axis filler rows on `(z_2, z_3)` with `b_max_hat = 1.1` so `m = 160 > 128`
        // activates cutting-plane mode and row 159 (`b_max_hat = 1.342 > 1.1`) starts OUTSIDE the initial working set!
        for r in 8..159 {
            let ang = (r as f64) * 0.23;
            a[r * n + 2] = ang.cos();
            a[r * n + 3] = ang.sin();
            b[r] = 1.1;
        }
        // Row 159 (non-axis tail row added via cutting plane!):
        // `z_0 + 0.5*z_1 <= -0.5 - 2.0*th_19` with `|z_0|, |z_1| <= 1` => `2*th_19 <= -0.5 + 1.5 = 1.0 => th_19 <= 0.5`!
        a[159 * n] = 1.0;
        a[159 * n + 1] = 0.5;
        b[159] = -0.5;
        b_th[159 * p + 19] = -2.0;

        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let mut raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            b_th,
            vec![-1.0; p],
            vec![1.0; p],
        );
        // Add `k_th = 2` polytope cuts: `th_0 + th_1 <= 0.6` and `th_0 - th_1 <= 0.6` => `th_0 <= 0.6`!
        raw.k_th = 2;
        raw.ath = vec![0.0f64; p * 2];
        raw.ath[0] = 1.0;
        raw.ath[2] = 1.0;
        raw.ath[1] = 1.0;
        raw.ath[3] = -1.0;
        raw.bth = vec![0.6, 0.6];

        let prob = NormalizedProblem::from_raw(&raw).expect("normalize p=20 kbox");
        let kb = compute_certified_k_box(&prob)
            .expect("p=20, m=160 cutting-plane KBox must return Some(TightParamBox)");
        assert_eq!(kb.p, 20);
        assert!(kb.any_tight);
        assert!(
            kb.ub[0] <= 0.6 + 1e-4 && kb.far_box[0],
            "k_th polytope pre-box must tighten th_0 <= 0.6 (got ub[0]={})",
            kb.ub[0]
        );
        assert!(
            kb.ub[19] <= 0.5 + 1e-4 && kb.far_box[2 * 19],
            "cutting-plane KBox at p=20 must tighten th_19 <= 0.5 (got ub[19]={})",
            kb.ub[19]
        );
        // Verify outer-box soundness at feasible points `th = (0.6, 0, ..., 0, 0.5)` and `(-1, 0, ..., -1)`.
        assert!(kb.ub[0] >= 0.6 - 1e-7 && kb.lb[0] <= -1.0 + 1e-7);
        assert!(kb.ub[19] >= 0.5 - 1e-7 && kb.lb[19] <= -1.0 + 1e-7);
    }

    // 2) Adaptive 12-probe / 2ms early-stop fuse on tight non-redundant `m = 100` problem.
    {
        let (n, p, m) = (4usize, 4usize, 100usize);
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![1.0f64; m];
        let mut b_th = vec![0.0f64; m * p];
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_u = || -> f64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            2.0 * ((seed >> 11) as f64 / ((1u64 << 53) as f64)) - 1.0
        };
        for r in 0..m {
            let mut n2 = 0.0f64;
            for j in 0..n {
                let v = next_u();
                a[r * n + j] = v;
                n2 += v * v;
            }
            let inv = 1.0 / n2.sqrt();
            for j in 0..n {
                a[r * n + j] *= inv;
            }
            b[r] = 1.0;
            b_th[r * p + (r % p)] = 0.1;
        }
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let raw_tight = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![-1.0; n * p],
            a,
            b,
            b_th,
            vec![-1.0; p],
            vec![1.0; p],
        );
        let mut prob_tight =
            NormalizedProblem::from_raw(&raw_tight).expect("normalize tight m=100");
        let t0 = std::time::Instant::now();
        let dropped = presolve_certified_bigm(&mut prob_tight);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(dropped, 0, "irredundant sphere facets must drop 0 rows");
        assert!(
            elapsed_ms < 200.0,
            "adaptive probe early-stop fuse must exit fast on tight m=100 (took {elapsed_ms:.2} ms)"
        );
    }

    // 3) Basis-cone batch `(z, theta)` dual-Farkas elimination on coupled pure-LP rows
    //    (cannot be dropped by Layer 0/1 box bounds or Layer 2 strict-convex ball!).
    {
        let (n, p) = (2usize, 2usize);
        let mut a = vec![
            1.0, 0.0, // |z_0| <= 1
            -1.0, 0.0, //
            0.0, 1.0, // |z_1| <= 1
            0.0, -1.0, //
            1.0, 1.0, // row 4: z_0 + z_1 <= 0.4 + 0.5 * th_0 (coupled tight cut!)
        ];
        let mut b = vec![1.0, 1.0, 1.0, 1.0, 0.4];
        let mut b_th = vec![
            0.0, 0.0, //
            0.0, 0.0, //
            0.0, 0.0, //
            0.0, 0.0, //
            0.5, 0.0, //
        ];
        // 65 `(z, theta)`-coupled redundant rows with STRICTLY DISTINCT non-collinear slopes in the same basis cone:
        // strictly implied by row 4 + box (`z_0 + z_1 <= 0.4 + 0.5*th_0`), yet NOT implied by Layer-0/1 `z`-box
        // (`max(z_0 + z_1) = 2.0 > 1.1 - 0.5 = 0.6`) and NOT collinear (`delta_eps = 5e-4 >> 1e-12`),
        // so Layer 0 drops 0, Layer 1 drops 0, Layer 2 is skipped (`H = 0`), and ONLY Layer 3B drops all 65!
        for k in 0..65usize {
            let eps = 0.0005 * ((k + 1) as f64);
            a.extend_from_slice(&[1.0 + eps, 1.0 - eps]);
            b.push(1.1 + 0.01 * (k as f64));
            b_th.extend_from_slice(&[0.5, 0.0]);
        }
        let m = b.len();
        let raw_coupled = make_raw(
            n,
            m,
            p,
            vec![0.0; n * n], // LinearProgram -> Layer 2 does not apply!
            vec![-1.0, -0.8],
            vec![0.3, -0.2, -0.1, 0.4],
            a,
            b,
            b_th,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let mut prob_c = NormalizedProblem::from_raw(&raw_coupled).expect("normalize coupled lp");
        assert_eq!(
            crate::presolve::presolve_bigm_box_fast(&mut prob_c),
            0,
            "distinct non-collinear coupled rows must not be dropped by Layer 0"
        );
        let dropped = crate::presolve::presolve_certified_bigm_with_deadline(&mut prob_c, None);
        assert!(
            dropped >= 60,
            "Layer-3B basis-cone batch certification must eliminate coupled redundant rows (got {dropped})"
        );
        let sol = solve_explicit(&raw_coupled);
        assert_eq!(sol.status, SolveStatus::Solved);
        let rep = empqp_verify::verify_solution(&raw_coupled, &sol);
        assert!(
            rep.passed && rep.max_kkt_err <= 1e-9,
            "Layer-3B coupled LP verify_solution failed: {:?}",
            rep.fail_reasons
        );
    }
}

#[test]
fn test_presolve_verify_sparse_dual_swallow_and_cholesky_fro_bound() {
    use crate::presolve::{certify_cholesky_ldp_bounds, higham_gamma, verify_sparse_dual_cert};

    // 1) Swallowed-tail counterexample for `verify_sparse_dual` (`n = 16`, `p = 1`, `d = 17`):
    //    `j = 0` contributes a large `g_z_bound_term` (`~1.1e12 > 2^40`, half-ulp = `1.2207e-4`) and
    //    `j = 1..16` contribute 15 tail terms of `1.088e-4`, EVERY ONE of which is completely swallowed
    //    by IEEE-754 f64 addition (`big + 1.088e-4 == big`). A genuine feasible point `z_wit` violates
    //    the target constraint by `+4.88e-4` (non-redundant), where an unpadded sum would falsely
    //    return `true`. `verify_sparse_dual_cert` must strictly return `false`.
    {
        let (n, p) = (16usize, 1usize);
        let d = n + p;
        let big = 1.1e12_f64;
        let tail = 1.088e-4_f64;
        assert_eq!(
            big + tail,
            big,
            "precondition: tail 1.088e-4 must be swallowed by big 1.1e12 in f64"
        );

        let mut c_vec = vec![0.0f64; d];
        c_vec[0] = -1.0; // target normal: a_target = e_0, ||a_target||_2 = 1.0
        let mut lp_a = vec![0.0f64; d];
        for j in 1..n {
            lp_a[j] = -tail;
        }
        let lp_b = vec![-15.0 * tail];
        let lp_row_err = vec![0.0f64];
        let mut z_bound = vec![1.0f64; n];
        z_bound[0] = big;
        let b_target = big - 4.8828125e-4; // exact f64 (`big - 2 * ulp(big)`), violated by z_wit!

        // Explicit primal witness `z_wit = (big, 1, ..., 1)` is feasible for `lp_a * z <= lp_b` and `|z| <= z_bound`,
        // while strictly violating `a_target^T z <= b_target`.
        let mut lhs_support = 0.0f64;
        for j in 1..n {
            lhs_support += lp_a[j] * 1.0;
        }
        assert!(lhs_support <= lp_b[0] + 1e-18);
        assert!(
            big - b_target > 4e-4,
            "target constraint must be genuinely non-redundant"
        );

        // Confirm an unpadded floating-point sum would falsely accept this non-redundant constraint.
        let old_upper_viol =
            lp_b[0] + big + 4.0 * f64::EPSILON * (lp_b[0].abs() + b_target.abs() + 1.0) - b_target;
        assert!(
            old_upper_viol < -1e-6,
            "counterexample must break the unpadded formula (old_upper_viol={old_upper_viol:e})"
        );

        let mut supp_col = Vec::new();
        assert!(
            !verify_sparse_dual_cert(
                n,
                p,
                b_target,
                1.0,
                &c_vec,
                &[0],
                &[1.0],
                &lp_a,
                &lp_b,
                &lp_row_err,
                &z_bound,
                &mut supp_col,
            ),
            "hardened verify_sparse_dual_cert MUST return false on n=16 swallowed-tail counterexample"
        );

        // Also check the `1e12` binade variant (`half-ulp = 6.1035e-5`, 15 swallowed terms of `6.0e-5`).
        let big_1e12 = 1.0e12_f64;
        let tail_1e12 = 6.0e-5_f64;
        assert_eq!(big_1e12 + tail_1e12, big_1e12);
        let mut lp_a2 = vec![0.0f64; d];
        for j in 1..n {
            lp_a2[j] = -tail_1e12;
        }
        let lp_b2 = vec![-15.0 * tail_1e12];
        let mut z_bound2 = vec![1.0f64; n];
        z_bound2[0] = big_1e12;
        let b_target2 = big_1e12 - 1.220703125e-4; // exact `1e12 - 1 ulp`, violated by z_wit!
        assert!(
            !verify_sparse_dual_cert(
                n,
                p,
                b_target2,
                1.0,
                &c_vec,
                &[0],
                &[1.0],
                &lp_a2,
                &lp_b2,
                &lp_row_err,
                &z_bound2,
                &mut supp_col,
            ),
            "hardened verify_sparse_dual_cert MUST return false on 1e12 binade swallowed-tail case"
        );

        // Sanity positive case: a genuinely strictly redundant RHS (`big + 1.0`) is still certified `true`.
        assert!(
            verify_sparse_dual_cert(
                n,
                p,
                big + 1.0,
                1.0,
                &c_vec,
                &[0],
                &[1.0],
                &lp_a,
                &lp_b,
                &lp_row_err,
                &z_bound,
                &mut supp_col,
            ),
            "genuinely strictly redundant RHS must still pass verify_sparse_dual_cert"
        );
    }

    // 2) Verify `n = 16` `certify_cholesky_ldp_bounds` applies the `M = n(n+1)/2` Frobenius bound
    //    `g_fro = higham_gamma(n * (n + 1) / 2 + 4)` (140) rather than `g_n = higham_gamma(n + 4)` (20).
    {
        let (n, p, m) = (16usize, 2usize, 32usize);
        let mut h_id = vec![0.0f64; n * n];
        let mut a = vec![0.0f64; m * n];
        let b = vec![1.0f64; m];
        for i in 0..n {
            h_id[i * n + i] = 1.0;
            a[(2 * i) * n + i] = 1.0;
            a[(2 * i + 1) * n + i] = -1.0;
        }
        let raw_id = make_raw(
            n,
            m,
            p,
            h_id,
            vec![0.0; n],
            vec![0.0; n * p],
            a.clone(),
            b.clone(),
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob_id = NormalizedProblem::from_raw(&raw_id).expect("normalize n=16 identity H");
        let bd_id = certify_cholesky_ldp_bounds(&prob_id, None)
            .expect("certify_cholesky_ldp_bounds must succeed for n=16 H=I");
        let g_n = higham_gamma(n + 4);
        let g_fro = higham_gamma(n * (n + 1) / 2 + 4);
        assert!(g_fro > 6.0 * g_n);
        let exact_fro = (n as f64).sqrt(); // ||I_16||_F = 4.0
        assert!(
            bd_id.nu_l >= exact_fro * (1.0 + g_fro) - 1e-15,
            "n=16 nu_l ({:.17e}) must include M=n(n+1)/2 factor g_fro ({:.17e})",
            bd_id.nu_l,
            exact_fro * (1.0 + g_fro)
        );
        assert!(
            bd_id.nu_l > exact_fro * (1.0 + g_n),
            "n=16 nu_l ({:.17e}) must strictly exceed old g_n bound ({:.17e})",
            bd_id.nu_l,
            exact_fro * (1.0 + g_n)
        );

        // Also check a dense SPD `n = 16` matrix (`!is_l_diag`).
        let mut h_dense = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                h_dense[i * n + j] = if i == j {
                    4.0
                } else {
                    0.15 / ((1 + i.abs_diff(j)) as f64)
                };
            }
        }
        let raw_dense = make_raw(
            n,
            m,
            p,
            h_dense,
            vec![0.1; n],
            vec![0.05; n * p],
            a,
            b,
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob_dense =
            NormalizedProblem::from_raw(&raw_dense).expect("normalize n=16 dense SPD H");
        let bd_dense = certify_cholesky_ldp_bounds(&prob_dense, None)
            .expect("certify_cholesky_ldp_bounds must succeed for n=16 dense SPD H");
        assert!(!bd_dense.is_l_diag);
        assert!(bd_dense.nu_l.is_finite() && bd_dense.nu_l > 0.0);
        assert!(bd_dense.kappa_h.is_finite() && bd_dense.kappa_h >= 1.0);
    }
}

#[test]
fn test_zero_copy_view_parity_and_sink_current_bytes() {
    use crate::engine::{
        solve_explicit, solve_explicit_view, solve_with_settings, solve_with_settings_prof,
        solve_with_settings_prof_view, solve_with_settings_view, solve_with_sink,
        solve_with_sink_prof, solve_with_sink_prof_view, solve_with_sink_view,
    };
    use crate::sinks::{BoundaryOnlySink, CountOnlySink, FullExplicitSink, LipschitzSink};
    use empqp_core::types::{
        MpqpRawView, OutputOptions, RegionSink, ResourceLimits, SolveSettings, SolveStatus,
    };
    use empqp_online::OnlineSolver;
    use empqp_verify::{verify_solution, verify_solution_view};

    // 1) Coupled dense SPD mpQP with an equality constraint constructed strictly from stack slices.
    let h = [3.0, 0.5, 0.2, 0.5, 2.5, -0.3, 0.2, -0.3, 2.0];
    let f = [0.1, -0.15, 0.05];
    let f_th = [-1.4, 0.3, 0.2, -1.2, -0.4, 0.9];
    let a = [
        1.0, 1.0, 0.5, // row 0 (eq): z0 + z1 + 0.5*z2 = 0.2 + 0.3*th0
        1.0, 0.0, 0.0, // |z0| <= 0.45
        -1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, // |z1| <= 0.45
        0.0, -1.0, 0.0, //
        0.0, 0.0, 1.0, // |z2| <= 0.55
        0.0, 0.0, -1.0, //
    ];
    let b = [0.2, 0.45, 0.45, 0.45, 0.45, 0.55, 0.55];
    let b_th = [
        0.3, 0.0, //
        0.0, 0.0, //
        0.0, 0.0, //
        0.0, 0.0, //
        0.0, 0.0, //
        0.0, 0.0, //
        0.0, 0.0, //
    ];
    let thmin = [-1.0, -1.0];
    let thmax = [1.0, 1.0];
    let eq = [0u32];

    let view = MpqpRawView {
        n: 3,
        m: 7,
        p: 2,
        k_th: 0,
        n_eq: 1,
        flags: 1,
        h: &h,
        f: &f,
        f_th: &f_th,
        a: &a,
        b: &b,
        b_th: &b_th,
        thmin: &thmin,
        thmax: &thmax,
        ath: &[],
        bth: &[],
        eq: &eq,
    };
    let raw = view.to_owned_raw();

    // `solve_explicit_view` vs `solve_explicit` bit-for-bit parity.
    let sol_v = solve_explicit_view(view);
    let sol_r = solve_explicit(&raw);
    assert_eq!(sol_v.status, SolveStatus::Solved);
    assert_eq!(sol_v.status, sol_r.status);
    assert_eq!(sol_v.n_regions, sol_r.n_regions);
    assert!(sol_v.n_regions >= 4);
    assert_eq!(sol_v.a_reg, sol_r.a_reg);
    assert_eq!(sol_v.b_reg, sol_r.b_reg);
    assert_eq!(sol_v.cheb_centers, sol_r.cheb_centers);
    assert_eq!(sol_v.cheb_radii_norm, sol_r.cheb_radii_norm);
    assert_eq!(sol_v.active_indices, sol_r.active_indices);
    assert_eq!(sol_v.f_z, sol_r.f_z);
    assert_eq!(sol_v.g_z, sol_r.g_z);

    // `solve_with_settings_view` & `solve_with_settings_prof_view` with aux (duals + value_fn).
    let settings_aux = SolveSettings {
        output: OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: None,
        },
        ..SolveSettings::default()
    };
    let sol_aux_v = solve_with_settings_view(view, &settings_aux);
    let sol_aux_r = solve_with_settings(&raw, &settings_aux);
    assert_eq!(sol_aux_v.status, SolveStatus::Solved);
    assert_eq!(sol_aux_v.aux, sol_aux_r.aux);
    let (sol_prof_v, _, _) = solve_with_settings_prof_view(view, &settings_aux);
    let (sol_prof_r, _, _) = solve_with_settings_prof(&raw, &settings_aux);
    assert_eq!(sol_prof_v.n_regions, sol_prof_r.n_regions);
    assert_eq!(sol_prof_v.aux, sol_prof_r.aux);

    // `solve_with_sink_view` & `solve_with_sink_prof_view` parity across `CountOnlySink` & `LipschitzSink`.
    let mut cnt_v = CountOnlySink::new();
    let mut cnt_r = CountOnlySink::new();
    let (st_cv, cls_cv, _) = solve_with_sink_view(view, &SolveSettings::default(), &mut cnt_v);
    let (st_cr, cls_cr, _) = solve_with_sink(&raw, &SolveSettings::default(), &mut cnt_r);
    assert_eq!((st_cv, cls_cv), (SolveStatus::Solved, cls_cr));
    assert_eq!(st_cr, SolveStatus::Solved);
    assert_eq!(cnt_v.n_regions, cnt_r.n_regions);
    assert_eq!(cnt_v.total_halfspaces, cnt_r.total_halfspaces);
    assert_eq!(
        cnt_v.min_radius_norm.to_bits(),
        cnt_r.min_radius_norm.to_bits()
    );
    assert_eq!(
        cnt_v.max_radius_norm.to_bits(),
        cnt_r.max_radius_norm.to_bits()
    );

    let mut lip_v = LipschitzSink::new(view.n, view.p);
    let mut lip_r = LipschitzSink::new(raw.n, raw.p);
    let (st_lv, _, _, _, _) =
        solve_with_sink_prof_view(view, &SolveSettings::default(), &mut lip_v);
    let (st_lr, _, _, _, _) = solve_with_sink_prof(&raw, &SolveSettings::default(), &mut lip_r);
    assert_eq!(st_lv, SolveStatus::Solved);
    assert_eq!(st_lr, SolveStatus::Solved);
    assert_eq!(lip_v.n_regions, lip_r.n_regions);
    assert_eq!(
        lip_v.max_spectral_norm.to_bits(),
        lip_r.max_spectral_norm.to_bits()
    );
    assert_eq!(
        lip_v.max_frobenius_norm.to_bits(),
        lip_r.max_frobenius_norm.to_bits()
    );
    assert_eq!(lip_v.worst_region_idx, lip_r.worst_region_idx);

    // `OnlineSolver::from_view` vs `OnlineSolver::from_raw` bit-exact parity.
    let online_v = OnlineSolver::from_view(view).expect("OnlineSolver::from_view");
    let online_r = OnlineSolver::from_raw(&raw).expect("OnlineSolver::from_raw");
    for th in [[-0.6, 0.4], [0.0, 0.0], [0.7, -0.8]] {
        let ov = online_v.solve_at(&th);
        let or = online_r.solve_at(&th);
        assert_eq!(ov.status, or.status);
        assert_eq!(ov.z, or.z);
        assert_eq!(ov.lambda, or.lambda);
        assert_eq!(ov.active_set, or.active_set);
    }

    // `verify_solution_view` vs `verify_solution` parity.
    let rep_v = verify_solution_view(view, &sol_v);
    let rep_r = verify_solution(&raw, &sol_r);
    assert!(
        rep_v.passed && rep_r.passed,
        "verify_solution_view failed: {:?}",
        rep_v.fail_reasons
    );
    assert_eq!(rep_v.max_kkt_err.to_bits(), rep_r.max_kkt_err.to_bits());

    // 2) `RegionSink::current_bytes` override & memory-limit enforcement on `BoundaryOnlySink` & `FullExplicitSink`.
    // Build a 4D decoupled box QP (`81` regions) to verify both trait dispatch and engine-level `max_memory_bytes`
    // enforcement even when `BoundaryOnlySink` has its own `max_memory_bytes == None` (the `solve_with_sink` fix!).
    let (n4, m4, p4) = (4usize, 8usize, 4usize);
    let (mut h4, mut fth4, mut a4) = (vec![0.0; n4 * n4], vec![0.0; n4 * p4], vec![0.0; m4 * n4]);
    for j in 0..n4 {
        h4[j * n4 + j] = 1.0;
        fth4[j * p4 + j] = -1.0;
        a4[(2 * j) * n4 + j] = 1.0;
        a4[(2 * j + 1) * n4 + j] = -1.0;
    }
    let raw4 = make_raw(
        n4,
        m4,
        p4,
        h4,
        vec![0.0; n4],
        fth4,
        a4,
        vec![0.4; m4],
        vec![0.0; m4 * p4],
        vec![-1.0; p4],
        vec![1.0; p4],
    );

    let mut bnd_unlim = BoundaryOnlySink::new(p4, None);
    let (st_bu, _, _) =
        solve_with_sink_view(raw4.as_view(), &SolveSettings::default(), &mut bnd_unlim);
    assert_eq!(st_bu, SolveStatus::Solved);
    assert_eq!(bnd_unlim.n_regions, 81);
    let bnd_bytes = <BoundaryOnlySink as RegionSink>::current_bytes(&bnd_unlim);
    assert_eq!(bnd_bytes, bnd_unlim.current_bytes());
    assert!(
        bnd_bytes > 2048,
        "expected BoundaryOnlySink bytes > 2048, got {bnd_bytes}"
    );

    let mut full_unlim = FullExplicitSink::new(n4, m4, p4, true, None);
    let (st_fu, _, _) =
        solve_with_sink_view(raw4.as_view(), &SolveSettings::default(), &mut full_unlim);
    assert_eq!(st_fu, SolveStatus::Solved);
    let full_bytes = <FullExplicitSink as RegionSink>::current_bytes(&full_unlim);
    assert_eq!(full_bytes, full_unlim.current_bytes());
    assert!(
        full_bytes > bnd_bytes,
        "FullExplicitSink ({full_bytes}) with primal laws must exceed BoundaryOnlySink ({bnd_bytes})"
    );

    // Verify `solve_with_sink` accounts for sink memory via `&|s| s.current_bytes()`:
    // give `BoundaryOnlySink` no internal limit (`None`), and set `settings.limits.max_memory_bytes`
    // to half of `bnd_bytes`. Both `solve_block_decomposed` and `ExplorationCtx` must include
    // accumulated `BoundaryOnlySink` bytes and stop at the memory limit.
    let cap_settings = SolveSettings {
        limits: ResourceLimits {
            max_memory_bytes: Some(bnd_bytes / 2),
            ..ResourceLimits::default()
        },
        output: OutputOptions {
            compute_primal_laws: false,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let mut bnd_capped = BoundaryOnlySink::new(p4, None);
    let (st_bc, _, _) = solve_with_sink_view(raw4.as_view(), &cap_settings, &mut bnd_capped);
    assert_eq!(
        st_bc,
        SolveStatus::MemoryLimitReached,
        "solve_with_sink_view must enforce max_memory_bytes via RegionSink::current_bytes"
    );
    assert!(bnd_capped.n_regions < 81);
    assert!(bnd_capped.current_bytes() <= bnd_bytes / 2);

    // Also test non-decomposed coupled 4D QP so `ExplorationCtx` (not just block decomp) enforces `BoundaryOnlySink::current_bytes`.
    let mut raw4_coupled = raw4.clone();
    raw4_coupled.h[1] = 0.2;
    raw4_coupled.h[n4] = 0.2;
    raw4_coupled.h[n4 + 2] = 0.2;
    raw4_coupled.h[2 * n4 + 1] = 0.2;
    raw4_coupled.h[2 * n4 + 3] = 0.2;
    raw4_coupled.h[3 * n4 + 2] = 0.2;
    let mut bnd_coupled_full = BoundaryOnlySink::new(p4, None);
    let (st_cf, _, _) = solve_with_sink_view(
        raw4_coupled.as_view(),
        &SolveSettings::default(),
        &mut bnd_coupled_full,
    );
    assert_eq!(st_cf, SolveStatus::Solved);
    let coupled_bytes = bnd_coupled_full.current_bytes();
    assert!(coupled_bytes > 2048);
    let mut bnd_coupled_cap = BoundaryOnlySink::new(p4, None);
    let cap_coupled = SolveSettings {
        limits: ResourceLimits {
            max_memory_bytes: Some(coupled_bytes / 2),
            ..ResourceLimits::default()
        },
        output: OutputOptions {
            compute_primal_laws: false,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let (st_cc, _, _) =
        solve_with_sink_view(raw4_coupled.as_view(), &cap_coupled, &mut bnd_coupled_cap);
    assert_eq!(
        st_cc,
        SolveStatus::MemoryLimitReached,
        "coupled ExplorationCtx must enforce max_memory_bytes via BoundaryOnlySink::current_bytes"
    );

    // Also verify `FullExplicitSink` hits `MemoryLimitReached` under tight `max_memory_bytes`.
    let mut full_capped = FullExplicitSink::new(n4, m4, p4, true, None);
    let cap_full = SolveSettings {
        limits: ResourceLimits {
            max_memory_bytes: Some(full_bytes / 2),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let (st_fc, _, _) = solve_with_sink_view(raw4.as_view(), &cap_full, &mut full_capped);
    assert_eq!(st_fc, SolveStatus::MemoryLimitReached);
    assert!(full_capped.n_regions < 81);
}

#[test]
fn test_mgs_qr_parent_cache_and_chord_gate() {
    use crate::kkt::{
        factor_and_solve_tier1_active, mark_active_flags, KktWorkspace, RowKind, Tier1ActiveOutcome,
    };
    use crate::kkt_rank1::{
        prepare_dual_drop_screen, prune_dominated_drops_by_ratio_with_whiten,
        screen_inactive_add_for_parent, try_rank1_from_parent_ws_with_cond, InactiveAddScreen,
        Rank1WsOutcome, SmallDrops,
    };
    use crate::kkt_witness::{try_chord_midpoint_witness, ChordWitnessOut, FacetHint};
    use crate::minrep::{FacetBatch, MinimalFacet};
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // 1) Near-collinear 2x2 active set (`eps = 3e-4` -> `inv_r_fro2 ~ 2.22e7 > 1e5`):
    //    - MGS-QR caches upper-triangular `R` in `parent_cache` (`factor_is_upper == true`);
    //    - `screen_inactive_add_for_parent` tightens `eps_v >= 1e-2` via `square_v_err_bound`
    //      with `factor_is_upper = true` and proves Farkas primal infeasibility on row 2;
    //    - `try_rank1_from_parent_ws` refuses MGS upper-R cache (`Fallback`);
    //    - `try_chord_midpoint_witness` accepts `mgs_qr` with `inv_r_fro2 > 1e5` and `orig_kkt <= 5e-10`.
    {
        let eps = 3e-4_f64;
        let c = (1.0 - eps * eps).sqrt();
        let (n, m, p) = (2usize, 4usize, 2usize);
        let h = vec![1.0, 0.0, 0.0, 1.0];
        let a = vec![1.0, 0.0, c, eps, -(1.0 + c), -eps, 0.0, 1.0];
        // Construct exact `lam(theta) = [1 + 0.2*th0, 1 + 0.2*th1] > 0` across `[-1, 1]^2`.
        let b = vec![-(1.0 + c), -(1.0 + c), 10.0, 10.0];
        let b_th = vec![-0.2, -0.2 * c, -0.2 * c, -0.2, 0.0, 0.0, 0.0, 0.0];
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            b_th,
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize mgs qr test");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        let Tier1ActiveOutcome::Solved(mut solved) =
            factor_and_solve_tier1_active(&prob, &key, false, true, false, 1e-6, &mut ws, None)
        else {
            panic!("forced MGS-QR must solve near-collinear 2x2 active set");
        };
        assert!(solved.is_mgs_qr());
        assert!(
            solved.inv_r_fro2 > 1e6,
            "expected inv_r_fro2 > 1e6, got {}",
            solved.inv_r_fro2
        );
        solved.refresh_parent_cache(&prob, &key, &mut ws);
        assert!(
            ws.parent_cache.valid && ws.parent_cache.factor_is_upper,
            "MGS-QR R factor must be cached in parent_cache when inv_r_fro2 <= 1e10"
        );
        assert_eq!(
            screen_inactive_add_for_parent(&prob, &ws, &key, 2),
            InactiveAddScreen::FarkasPrimalInfeasible,
            "square_v_err_bound(factor_is_upper=true) must tighten eps_v and certify Farkas"
        );
        // Rank-1 must refuse MGS upper-R cache.
        let mut act_out = Vec::new();
        let mut fl_out = Vec::new();
        let mut gl_out = Vec::new();
        let cand_add = key.with_inserted(3);
        let r1 = try_rank1_from_parent_ws_with_cond(
            &prob,
            prob.cond_l_h.max(1.0),
            &ws.pre.a_u_unit,
            &ws.pre.w_const_unit,
            &ws.pre.w_th_unit,
            &ws.pre.a_u_norms,
            &ws.pre.a_ineq_norms,
            &mut ws.parent_cache,
            &mut ws.cache.licq_circuits64,
            &mut ws.cache.licq_circuits_compact,
            &cand_add,
            &mut act_out,
            &mut fl_out,
            &mut gl_out,
        );
        assert!(matches!(r1, Rank1WsOutcome::Fallback));

        // MGS-QR chord witness must accept `inv_r_fro2 > 1e5` with `orig_kkt <= 5e-10`.
        solved.ensure_u_law_and_comp_parts(&prob, &ws.pre, &mut ws.tier1);
        mark_active_flags(&mut ws.tier1.is_active, prob.m_ineq, &ws.tier1.active_idx);
        let chord_out = try_chord_midpoint_witness(
            &prob,
            &mut ws,
            solved.u_f_fro,
            solved.u_eff_mag,
            solved.amp,
            solved.amp_dual,
            solved.active_w_input_scale,
            solved.inv_r_fro2,
            solved.comp_inact_params,
            solved.is_mgs_qr(),
            1e-6,
            FacetHint {
                theta_f: &[-1.0, 0.0],
                normal: &[1.0, 0.0],
            },
            None,
            true,
            0.0,
        );
        match chord_out {
            ChordWitnessOut::Accepted { r_lb, kkt_res, .. } => {
                assert!(r_lb >= 1e-6, "expected r_lb >= 1e-6, got {r_lb}");
                assert!(
                    kkt_res.is_finite() && kkt_res <= 5e-10,
                    "MGS-QR chord witness must enforce orig_kkt <= 5e-10, got {kkt_res:.3e}"
                );
            }
            ChordWitnessOut::Rejected { t_mid } => {
                panic!(
                    "expected Accepted on MGS-QR inv_r_fro2 > 1e5, got Rejected(t_mid={t_mid:?})"
                )
            }
            ChordWitnessOut::MarginBlocked {
                t_mid,
                gate,
                raw_r_lb,
                kkt_failed,
            } => {
                panic!("expected Accepted on MGS-QR inv_r_fro2 > 1e5, got MarginBlocked(t_mid={t_mid}, gate={gate}, raw_r_lb={raw_r_lb}, kkt_failed={kkt_failed})")
            }
        }
    }

    // 2) `eps_v.max(1e-4)` Farkas guard: when `v_r = -5e-4` lies inside `(-eps_v, -1e-4)`
    //    with `eps_v ~ 2e-3 < 1e-2`, `screen_inactive_add_for_parent` MUST NOT falsely certify Farkas!
    {
        let (n, m, p) = (2usize, 3usize, 2usize);
        let h = vec![1.0, 0.0, 0.0, 1.0];
        let a = vec![1.0, 0.0, 0.0, 1.0, -1.0, -5e-4];
        let b = vec![-1.0, -1.0, 5.0];
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize farkas guard");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        crate::kkt_rank1::refresh_parent_cache_from_key(&prob, &key, &mut ws);
        assert!(ws.parent_cache.valid);
        // Raise `inv_r_fro2` to `2e6` (accepted by `max_chol_inv_r_fro2(1.0) = 1e7`), giving
        // `eps_v = 2e-3 < 1e-2`, so `v[1] ~ -5e-4` satisfies `v[1] < -1e-4` yet NOT `< -eps_v`.
        ws.parent_cache.inv_r_fro2 = 2e6;
        match screen_inactive_add_for_parent(&prob, &ws, &key, 2) {
            InactiveAddScreen::FarkasPrimalInfeasible => {
                panic!("v[1] = -5e-4 within eps_v = 2e-3 must NOT falsely certify Farkas");
            }
            InactiveAddScreen::KeepDrops { survivors, .. } => {
                assert!(
                    survivors.contains(&1),
                    "ambiguous row 1 must survive screening: {survivors:?}"
                );
            }
            InactiveAddScreen::None => {}
        }
    }

    // 3) Neumann `< 0.05` guard in `prepare_dual_drop_screen` & `prune_dominated_drops_by_ratio_with_whiten`:
    //    `cond_l_h = 1e4` + MGS upper-R cache (`inv_r_fro2 = 1e6 <= 1e10`) gives
    //    `c_g_op * gen_scale * inv_r_fro2 >= 0.05` -> both MUST fail closed (`None` / `0`).
    {
        let (n, m, p) = (3usize, 3usize, 2usize);
        let mut h = vec![0.0f64; n * n];
        h[0] = 1.0;
        h[4] = 1e-8;
        h[8] = 1.0;
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0;
        a[4] = 1e-4;
        a[6] = 1.0;
        a[7] = 1e-4;
        let b = vec![-0.1, -10.0, 0.5];
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize neumann guard");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        crate::kkt_rank1::refresh_parent_cache_from_key(&prob, &key, &mut ws);
        assert!(ws.parent_cache.valid);
        ws.parent_cache.factor_is_upper = true;
        ws.parent_cache.inv_r_fro2 = 1e6;
        ws.parent_cache.g_lam_tilde[0] = 0.1;
        ws.parent_cache.g_lam_tilde[1] = 10.0;
        assert!(
            prepare_dual_drop_screen(&prob, &ws, &key, 0).is_none(),
            "prepare_dual_drop_screen must fail closed when c_g_op * inv_r_fro2 >= 0.05"
        );
        let f0 = MinimalFacet {
            orig_row: 0,
            kind: RowKind::Inactive(2),
            copy_kinds: Vec::new(),
            touches_domain_boundary: false,
            normal: vec![1.0, 0.0],
            rhs: 0.0,
            witness: None,
        };
        let facets = FacetBatch::from_facets(&[f0], p);
        let mut drops = SmallDrops::from_slice(&[0usize, 1usize]);
        let pruned = prune_dominated_drops_by_ratio_with_whiten(
            &prob,
            Some(&ws.pre),
            &ws.pre.a_u_unit,
            &ws.parent_cache,
            &key,
            2,
            &mut drops,
            &[1.0, 0.0],
            0.0,
            &[0.0, 0.0],
            Some(&[0.0, 0.0]),
            &facets,
            0,
            None,
            None,
            Some(&[0.0]),
            None,
        );
        assert_eq!(
            pruned, 0,
            "prune_dominated_drops_by_ratio_with_whiten must fail closed when c_g_op * inv_r_fro2 >= 0.05"
        );
    }
}

#[test]
fn test_presolve_layer2_first_and_p2_no_kbox() {
    use crate::presolve::{compute_certified_k_box, presolve_certified_bigm};

    // 1) Big-M presolve with `k_th > 0` Layer-0 FBBT (`cert_z_box`) + Layer-2 LDP dropping
    //    Big-M rows (`d2 > 0`), invalidating stale `cert_z_box` before Layer 1 / Layer 3B.
    {
        let (n, p) = (3usize, 2usize);
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut b_th = Vec::new();
        // Axis box `|z_j| <= 1.0` (6 rows) so Layer-0 FBBT builds a tight pinned `cert_z_box`.
        for j in 0..n {
            let mut row_p = vec![0.0; n];
            row_p[j] = 1.0;
            a.extend_from_slice(&row_p);
            b.push(1.0);
            b_th.extend_from_slice(&[0.0, 0.0]);

            let mut row_n = vec![0.0; n];
            row_n[j] = -1.0;
            a.extend_from_slice(&row_n);
            b.push(1.0);
            b_th.extend_from_slice(&[0.0, 0.0]);
        }
        // Non-trivial parameter-coupled active constraints (create multiple critical regions).
        a.extend_from_slice(&[1.0, 0.5, 0.0]);
        b.push(0.2);
        b_th.extend_from_slice(&[0.6, -0.3]);
        a.extend_from_slice(&[0.0, 1.0, -0.5]);
        b.push(0.25);
        b_th.extend_from_slice(&[-0.4, 0.7]);
        // Big-M outlier rows (dropped by Layer 2 LDP optimal-ball theorem!).
        for r in 0..8 {
            let ang = (r as f64) * 0.7;
            a.extend_from_slice(&[ang.cos(), ang.sin(), 0.5]);
            b.push(1e6 + (r as f64) * 1e5);
            b_th.extend_from_slice(&[0.1, -0.1]);
        }
        // Extra redundant & non-redundant rows so `m >= 64` also exercises Layer 3B post-compaction.
        for r in 0..56 {
            let ang = (r as f64) * 0.11;
            a.extend_from_slice(&[ang.cos(), ang.sin(), 0.25]);
            b.push(3.5 + (r as f64) * 0.05);
            b_th.extend_from_slice(&[0.05, 0.05]);
        }
        let m = b.len();
        let h = vec![2.0, 0.2, 0.0, 0.2, 2.0, 0.1, 0.0, 0.1, 2.0];
        let mut raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![1.0, 0.0, 0.0, 1.0, 0.3, -0.4],
            a,
            b,
            b_th,
            vec![-1.0; p],
            vec![1.0; p],
        );
        // `k_th = 2` cuts so Layer-0 FBBT runs on tightened `Theta` and populates `cert_z_box`.
        raw.k_th = 2;
        raw.ath = vec![1.0, 1.0, 1.0, -1.0];
        raw.bth = vec![0.6, 0.6];

        let mut prob = NormalizedProblem::from_raw(&raw).expect("normalize bigm presolve test");
        let m_before = prob.m_ineq;
        let dropped = presolve_certified_bigm(&mut prob);
        assert!(
            dropped >= 8 && prob.m_ineq < m_before,
            "Layer 2 + Layer 3B must eliminate Big-M/redundant rows (dropped={dropped})"
        );

        let sol = solve_explicit(&raw);
        assert_eq!(sol.status, SolveStatus::Solved);
        assert!(sol.n_regions >= 2);
        assert!(sol.diagnostics.max_kkt_residual <= 1e-9);
        verify_solution_kkt_and_online(&raw, &sol, 1e-9);
    }

    // 2) `compute_certified_k_box` must return `None` for `p <= 2` and `Some` for `p == 3`.
    for (p, expect_some) in [(1usize, false), (2usize, false), (3usize, true)] {
        let n = 2usize;
        let mut a = vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0];
        let b = vec![1.0, 1.0, 1.0, 1.0, -0.5];
        let mut b_th = vec![0.0; 5 * p];
        // Row 4: `z_0 <= -0.5 - 2.0 * th_0` with `z_0 >= -1.0` => `2 * th_0 <= 0.5 => th_0 <= 0.25`.
        b_th[4 * p] = -2.0;
        let h = vec![2.0, 0.0, 0.0, 2.0];
        let raw = make_raw(
            n,
            5,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            std::mem::take(&mut a),
            b,
            b_th,
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize kbox p gate");
        let kb = compute_certified_k_box(&prob);
        assert_eq!(
            kb.is_some(),
            expect_some,
            "compute_certified_k_box mismatch at p={p}: got {kb:?}"
        );
        if let Some(tb) = kb {
            assert!(tb.any_tight && tb.ub[0] <= 0.25 + 1e-4);
        }
    }
}

#[test]
fn test_hessian_classification_nonconvex_and_tiny_spd_end_to_end() {
    use empqp_core::types::{ProblemClass, SolveStatus};
    use empqp_verify::verify_solution;

    // 1. Micro-negative eigenvalue H = diag(1.0, -5e-10) must return SolveStatus::NonConvex.
    let raw_nc = make_raw(
        2,
        4,
        1,
        vec![1.0, 0.0, 0.0, -5e-10],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    let sol_nc = solve_explicit(&raw_nc);
    assert_eq!(sol_nc.status, SolveStatus::NonConvex);
    assert_eq!(sol_nc.problem_class, ProblemClass::NonConvex);

    // 2. Tiny positive-definite H = 1e-15 * I_2, F_th = -I_2 must remain StrictConvexQp and produce
    //    exact interior + saturated regions (9 regions for box [-5, 5]^2 over [-1e-14, 1e-14]^2).
    let raw_tiny_spd = make_raw(
        2,
        4,
        2,
        vec![1e-15, 0.0, 0.0, 1e-15],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![5.0, 5.0, 5.0, 5.0],
        vec![0.0; 8],
        vec![-1e-14, -1e-14],
        vec![1e-14, 1e-14],
    );
    let sol_spd = solve_explicit(&raw_tiny_spd);
    assert_eq!(sol_spd.status, SolveStatus::Solved);
    assert_eq!(sol_spd.problem_class, ProblemClass::StrictConvexQp);
    assert_eq!(sol_spd.n_regions, 9);
    let rep = verify_solution(&raw_tiny_spd, &sol_spd);
    assert!(
        rep.passed && rep.true_gaps == 0 && rep.kkt_failures == 0,
        "tiny SPD verify failed: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_large_scale_primal_seed_feasibility_beyond_1e12() {
    use crate::engine::solve_with_settings;
    use empqp_core::types::{SolveSettings, SolveStatus};
    use empqp_verify::verify_solution;

    // 1. k_center=0 infeasible (requires theta >= 0.5), primal coordinate z >= 2e12 + theta.
    let raw_direct = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![-2e12],
        vec![0.0],
        vec![-1.0, 0.0],
        vec![-2e12, -0.5],
        vec![-1.0, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol_direct = solve_explicit(&raw_direct);
    assert_eq!(sol_direct.status, SolveStatus::Solved);
    assert!(sol_direct.n_regions >= 1);
    let rep_d = verify_solution(&raw_direct, &sol_direct);
    assert!(
        rep_d.passed && rep_d.true_gaps == 0 && rep_d.kkt_failures == 0,
        "z>=2e12 direct verify failed: {:?}",
        rep_d.fail_reasons
    );

    // 2. Row-scaled equivalent: 1e-12 * z >= 2 + 1e-12 * theta and theta >= 0.5.
    let raw_scaled = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![-2e12],
        vec![0.0],
        vec![-1e-12, 0.0],
        vec![-2.0, -0.5],
        vec![-1e-12, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol_scaled = solve_explicit(&raw_scaled);
    assert_eq!(sol_scaled.status, SolveStatus::Solved);
    assert_eq!(sol_scaled.n_regions, sol_direct.n_regions);
    let rep_s = verify_solution(&raw_scaled, &sol_scaled);
    assert!(
        rep_s.passed && rep_s.true_gaps == 0 && rep_s.kkt_failures == 0,
        "1e-12*z>=2 scaled verify failed: {:?}",
        rep_s.fail_reasons
    );

    // 3. Even larger feasible primal coordinate z >= 2e14 + theta with k_center=0 infeasible,
    //    verified under both monolithic and domain decomposition.
    let raw_huge = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![-2e14],
        vec![0.0],
        vec![-1.0, 0.0],
        vec![-2e14, -0.5],
        vec![-1.0, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol_huge = solve_explicit(&raw_huge);
    assert_eq!(sol_huge.status, SolveStatus::Solved);
    assert!(sol_huge.n_regions >= 1);
    let sol_huge_dec = solve_with_settings(
        &raw_huge,
        &SolveSettings {
            decomp_budget: 2,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_huge_dec.status, SolveStatus::Solved);
    assert_eq!(sol_huge_dec.n_regions, sol_huge.n_regions);
    let rep_h = verify_solution(&raw_huge, &sol_huge);
    assert!(
        rep_h.passed && rep_h.true_gaps == 0 && rep_h.kkt_failures == 0,
        "z>=2e14 verify failed: {:?}",
        rep_h.fail_reasons
    );

    // 4. Truly infeasible large-scale problem must still certify SolveStatus::Infeasible.
    let raw_infeas = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![-2e12],
        vec![0.0],
        vec![-1.0, 1.0],
        vec![-2e12, 2e12 - 1e6],
        vec![-1.0, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    assert_eq!(solve_explicit(&raw_infeas).status, SolveStatus::Infeasible);
}

#[test]
fn test_partial_unbounded_mplp_and_psd_qp_variants() {
    use crate::engine::solve_with_settings;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
    use empqp_verify::verify_solution;

    let mk = |n, m, p, h, f, f_th, a, b, b_th, eq: Vec<u32>| MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: eq.len(),
        flags: 0,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: vec![],
        bth: vec![],
        eq,
        meta_json: String::new(),
    };

    // (a) Pure mpLP partially unbounded across half-space, including tiny slopes 1e-10 and 1e-12.
    for &slope in &[1.0_f64, 1e-6, 1e-10, 1e-12] {
        let raw_lp = mk(
            1,
            1,
            1,
            vec![0.0],
            vec![0.0],
            vec![slope],
            vec![-1.0],
            vec![0.0],
            vec![0.0],
            vec![],
        );
        assert_eq!(
            solve_explicit(&raw_lp).status,
            SolveStatus::Unbounded,
            "pure mpLP with slope={slope:e} must be Unbounded"
        );
    }

    // (b) PSD QP partially unbounded along ker(H), including shifted and tiny slopes 1e-10 / 1e-12.
    for &(f1, slope) in &[
        (0.0_f64, 1.0_f64),
        (0.5, 1.0),
        (0.0, 1e-3),
        (0.0, 1e-10),
        (0.0, 1e-12),
    ] {
        let raw_psd = mk(
            2,
            1,
            1,
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, f1],
            vec![0.0, slope],
            vec![0.0, -1.0],
            vec![0.0],
            vec![0.0],
            vec![],
        );
        assert_eq!(
            solve_explicit(&raw_psd).status,
            SolveStatus::Unbounded,
            "PSD QP (f1={f1}, slope={slope:e}) must be Unbounded"
        );
    }

    // (c) Unconstrained m == 0 pure mpLP and PSD QP.
    let raw_m0_lp = mk(
        1,
        0,
        1,
        vec![0.0],
        vec![0.0],
        vec![1.0],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(solve_explicit(&raw_m0_lp).status, SolveStatus::Unbounded);

    let raw_m0_psd_const = mk(
        2,
        0,
        1,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, 0.0],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        solve_explicit(&raw_m0_psd_const).status,
        SolveStatus::Unbounded
    );

    let raw_m0_psd_param = mk(
        2,
        0,
        1,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        solve_explicit(&raw_m0_psd_param).status,
        SolveStatus::Unbounded
    );

    // (d) Equality-constrained PSD QP & mpLP partially unbounded along nullspace, plus bounded control.
    let raw_eq_psd_unb = mk(
        3,
        2,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.5],
        vec![0.0, 0.0, 1.0],
        vec![1.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![0],
    );
    assert_eq!(
        solve_explicit(&raw_eq_psd_unb).status,
        SolveStatus::Unbounded
    );

    let raw_eq_lp_unb = mk(
        2,
        2,
        1,
        vec![0.0; 4],
        vec![0.5, 0.0],
        vec![1.0, 0.0],
        vec![1.0, -1.0, -1.0, 0.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![0],
    );
    assert_eq!(
        solve_explicit(&raw_eq_lp_unb).status,
        SolveStatus::Unbounded
    );

    // Bounded equality-projected LP (`raw.h = diag(1, 0)`, eq `z0 = 1 + theta`, `-1 <= z1 <= 1`) must solve & verify.
    let raw_eq_bdd = mk(
        2,
        3,
        1,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0],
        vec![1.0, 0.0, 0.0],
        vec![0],
    );
    let sol_eq_bdd = solve_explicit(&raw_eq_bdd);
    assert_eq!(sol_eq_bdd.status, SolveStatus::Solved);
    assert_eq!(sol_eq_bdd.n_regions, 2);
    let rep_eq = verify_solution(&raw_eq_bdd, &sol_eq_bdd);
    assert!(
        rep_eq.passed && rep_eq.true_gaps == 0 && rep_eq.kkt_failures == 0,
        "bounded eq-projected LP verify failed: {:?}",
        rep_eq.fail_reasons
    );

    // 2D corner-unbounded PSD QP under both monolithic and domain decomposition.
    let raw_2d_corner = mk(
        2,
        1,
        2,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.5],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, -1.0],
        vec![0.0],
        vec![0.0, 0.0],
        vec![],
    );
    assert_eq!(
        solve_explicit(&raw_2d_corner).status,
        SolveStatus::Unbounded
    );
    let sol_dec = solve_with_settings(
        &raw_2d_corner,
        &SolveSettings {
            decomp_budget: 2,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_dec.status, SolveStatus::Unbounded);
}

#[test]
fn test_block_decomposition_budget_and_mixed_status_precedence() {
    use crate::engine::{solve_with_settings, solve_with_sink};
    use crate::sinks::CountOnlySink;
    use empqp_core::types::{MpqpRaw, ProblemClass, ResourceLimits, SolveSettings, SolveStatus};
    use empqp_verify::verify_solution;

    // 1. Three independent 2D blocks (9^3 = 729 Cartesian regions):
    //    CountOnlySink synthesizes exact product in O(B) without materializing block tables,
    //    while FullExplicitSink enforces cumulative block + emission memory limits.
    let n_blk = 3usize;
    let (n, p, m) = (2 * n_blk, 2 * n_blk, 4 * n_blk);
    let mut h = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * p];
    let mut a = vec![0.0; m * n];
    for k in 0..n_blk {
        let (i0, i1) = (2 * k, 2 * k + 1);
        h[i0 * n + i0] = 2.0;
        h[i1 * n + i1] = 2.0;
        h[i0 * n + i1] = 0.5;
        h[i1 * n + i0] = 0.5;
        f_th[i0 * p + i0] = -2.0;
        f_th[i1 * p + i1] = -2.0;
        a[(4 * k) * n + i0] = 1.0;
        a[(4 * k + 1) * n + i0] = -1.0;
        a[(4 * k + 2) * n + i1] = 1.0;
        a[(4 * k + 3) * n + i1] = -1.0;
    }
    let raw_3blk = make_raw(
        n,
        m,
        p,
        h,
        vec![0.0; n],
        f_th,
        a,
        vec![0.4; m],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );

    // Exact CountOnlySink parity vs FullExplicitSink on full solve.
    let sol_full = solve_explicit(&raw_3blk);
    assert_eq!(sol_full.status, SolveStatus::Solved);
    assert_eq!(sol_full.n_regions, 729);
    let mut cs_full = CountOnlySink::new();
    let (st_cf, _, diag_cf) = solve_with_sink(&raw_3blk, &SolveSettings::default(), &mut cs_full);
    assert_eq!(st_cf, SolveStatus::Solved);
    assert_eq!(cs_full.n_regions, 729);
    assert_eq!(diag_cf.n_regions, 729);
    assert_eq!(cs_full.total_halfspaces, sol_full.b_reg.len());
    assert_eq!(cs_full.total_active, sol_full.active_indices.len());

    // max_regions = 50 respected cleanly by both CountOnlySink and FullExplicitSink.
    let s_mr = SolveSettings {
        limits: ResourceLimits {
            max_regions: Some(50),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let mut cs_mr = CountOnlySink::new();
    let (st_cmr, _, diag_cmr) = solve_with_sink(&raw_3blk, &s_mr, &mut cs_mr);
    assert_eq!(st_cmr, SolveStatus::RegionLimitReached);
    assert_eq!(cs_mr.n_regions, 50);
    assert_eq!(diag_cmr.n_regions, 50);
    let sol_fmr = solve_with_settings(&raw_3blk, &s_mr);
    assert_eq!(sol_fmr.status, SolveStatus::RegionLimitReached);
    assert_eq!(sol_fmr.n_regions, 50);

    // Tight max_memory_bytes: FullExplicitSink stops cleanly within budget; CountOnlySink succeeds in O(1) sink memory.
    let s_mem = SolveSettings {
        limits: ResourceLimits {
            max_memory_bytes: Some(24 * 1024),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let sol_fmem = solve_with_settings(&raw_3blk, &s_mem);
    assert_eq!(sol_fmem.status, SolveStatus::MemoryLimitReached);
    assert!(sol_fmem.n_regions < 729);
    let mut cs_mem = CountOnlySink::new();
    let (st_cmem, _, _) = solve_with_sink(&raw_3blk, &s_mem, &mut cs_mem);
    assert_eq!(st_cmem, SolveStatus::Solved);
    assert_eq!(cs_mem.n_regions, 729);

    // 2. Mixed block status precedence:
    // (a) Unbounded + Infeasible => Infeasible (never Unbounded!)
    let raw_unb_inf = make_raw(
        2,
        3,
        2,
        vec![0.0; 4],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![-1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.0, -1.0, 0.0],
        vec![0.0; 6],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    assert_eq!(solve_explicit(&raw_unb_inf).status, SolveStatus::Infeasible);

    // (b) Infeasible + NonConvex => NonConvex
    let raw_inf_nc = make_raw(
        2,
        2,
        2,
        vec![1.0, 0.0, 0.0, -1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0, 0.0],
        vec![-1.0, 0.0],
        vec![0.0; 4],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol_inc = solve_explicit(&raw_inf_nc);
    assert_eq!(sol_inc.status, SolveStatus::NonConvex);
    assert_eq!(sol_inc.problem_class, ProblemClass::NonConvex);

    // (c) Block 0 hitting max_regions + Block 1 Infeasible => Infeasible
    let raw_sc_inf = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-2.0, 0.0, 0.0, -2.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.5, 0.5, -1.0, 0.0],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let s_mr2 = SolveSettings {
        limits: ResourceLimits {
            max_regions: Some(2),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    assert_eq!(
        solve_with_settings(&raw_sc_inf, &s_mr2).status,
        SolveStatus::Infeasible
    );

    // (d) SC + Unbounded => Unbounded
    let raw_sc_unb = make_raw(
        2,
        3,
        2,
        vec![2.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![-2.0, 0.0, 0.0, 1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, -1.0],
        vec![0.5, 0.5, 0.0],
        vec![0.0; 6],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    assert_eq!(solve_explicit(&raw_sc_unb).status, SolveStatus::Unbounded);

    // (e) SC + n_eq==n, SC + m==0, SC + frozen param, SC + LP => all Solved & empqp-verify clean.
    let raw_sc_eq = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        b: vec![0.5, 0.5, 0.0],
        b_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![2],
        meta_json: String::new(),
    };
    let sol_seq = solve_explicit(&raw_sc_eq);
    assert_eq!(sol_seq.status, SolveStatus::Solved);
    assert!(verify_solution(&raw_sc_eq, &sol_seq).passed);

    let raw_sc_m0 = make_raw(
        2,
        2,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-2.0, 0.0, 0.0, -2.0],
        vec![1.0, 0.0, -1.0, 0.0],
        vec![0.5, 0.5],
        vec![0.0; 4],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol_sm0 = solve_explicit(&raw_sc_m0);
    assert_eq!(sol_sm0.status, SolveStatus::Solved);
    assert!(verify_solution(&raw_sc_m0, &sol_sm0).passed);

    let raw_sc_frozen = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-2.0, 0.0, 0.0, -2.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.5, 0.5, 0.5, 0.5],
        vec![0.0; 8],
        vec![-1.0, 0.25],
        vec![1.0, 0.25],
    );
    let sol_sf = solve_explicit(&raw_sc_frozen);
    assert_eq!(sol_sf.status, SolveStatus::Solved);
    assert!(verify_solution(&raw_sc_frozen, &sol_sf).passed);

    let raw_sc_lp = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![-2.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.5, 0.5, 1.0, 1.0],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol_slp = solve_explicit(&raw_sc_lp);
    assert_eq!(sol_slp.status, SolveStatus::Solved);
    assert_eq!(sol_slp.problem_class, ProblemClass::PositiveSemidefiniteQp);
    assert_eq!(sol_slp.n_regions, 6);
    assert!(verify_solution(&raw_sc_lp, &sol_slp).passed);
}

#[test]
fn test_domain_decomp_narrow_corner_spike_and_mplp_mt_parity() {
    use crate::engine::{solve_with_settings, solve_with_sink};
    use crate::sinks::CountOnlySink;
    use empqp_core::types::{ResourceLimits, SolveSettings, SolveStatus};
    use empqp_verify::verify_solution;

    // 1. Asymmetric narrow-corner spike with 12 cuts clustered in [0.99, 1.0]^2.
    let n_cuts = 12usize;
    let mut a = Vec::new();
    let mut b = Vec::new();
    for k in 0..n_cuts {
        let ang = (k as f64) * std::f64::consts::FRAC_PI_2 / ((n_cuts - 1) as f64);
        let (c, s) = (ang.cos(), ang.sin());
        a.push(c);
        a.push(s);
        b.push(0.995 * c + 0.995 * s + 0.002);
    }
    a.extend_from_slice(&[-1.0, 0.0, 0.0, -1.0]);
    b.extend_from_slice(&[1.0, 1.0]);
    let m = b.len();
    let raw_spike = make_raw(
        2,
        m,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        a,
        b,
        vec![0.0; m * 2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mono = solve_explicit(&raw_spike);
    assert_eq!(mono.status, SolveStatus::Solved);
    assert!(mono.n_regions >= 15);
    for threads in [1usize, 4] {
        for budget in [4usize, 8] {
            let cfg = SolveSettings {
                threads,
                decomp_budget: budget,
                ..SolveSettings::default()
            };
            let sol = solve_with_settings(&raw_spike, &cfg);
            assert_eq!(sol.status, SolveStatus::Solved);
            assert_eq!(sol.n_regions, mono.n_regions);
            let mut cs = CountOnlySink::new();
            let (st_c, _, _) = solve_with_sink(&raw_spike, &cfg, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_eq!(cs.n_regions, mono.n_regions);
            let rep = verify_solution(&raw_spike, &sol);
            assert!(
                rep.passed
                    && rep.true_gaps == 0
                    && rep.overlap_errors == 0
                    && rep.kkt_failures == 0,
                "spike t={threads} b={budget} verify failed: {:?}",
                rep.fail_reasons
            );
        }
    }

    // 2. Z_2 symmetric twin narrow spikes under tight memory cap + 1T/4T + CountOnlySink/FullExplicitSink.
    let mut a_z2 = Vec::new();
    let mut b_z2 = Vec::new();
    for k in 0..8usize {
        let ang = (k as f64) * std::f64::consts::FRAC_PI_2 / 7.0;
        let (c, s) = (ang.cos(), ang.sin());
        let rhs = 0.995 * c + 0.995 * s + 0.002;
        a_z2.extend_from_slice(&[c, s, -c, -s]);
        b_z2.extend_from_slice(&[rhs, rhs]);
    }
    let m_z2 = b_z2.len();
    let raw_z2 = make_raw(
        2,
        m_z2,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        a_z2,
        b_z2,
        vec![0.0; m_z2 * 2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mono_z2 = solve_explicit(&raw_z2);
    assert_eq!(mono_z2.status, SolveStatus::Solved);
    for threads in [1usize, 4] {
        let cfg = SolveSettings {
            threads,
            decomp_budget: 4,
            limits: ResourceLimits {
                max_memory_bytes: Some(256 * 1024),
                ..ResourceLimits::default()
            },
            ..SolveSettings::default()
        };
        let sol = solve_with_settings(&raw_z2, &cfg);
        assert_eq!(sol.status, SolveStatus::Solved);
        assert_eq!(sol.n_regions, mono_z2.n_regions);
        let mut cs = CountOnlySink::new();
        let (st_c, _, _) = solve_with_sink(&raw_z2, &cfg, &mut cs);
        assert_eq!(st_c, SolveStatus::Solved);
        assert_eq!(cs.n_regions, mono_z2.n_regions);
        assert!(verify_solution(&raw_z2, &sol).passed);
    }

    // 3. Pure mpLP under domain decomposition (1T and 4T).
    let raw_lp = make_raw(
        2,
        6,
        2,
        vec![0.0; 4],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0,
        ],
        vec![1.0, 1.0, 1.0, 1.0, 1.5, 1.5],
        vec![0.0; 12],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mono_lp = solve_explicit(&raw_lp);
    assert_eq!(mono_lp.status, SolveStatus::Solved);
    for threads in [1usize, 4] {
        let cfg = SolveSettings {
            threads,
            decomp_budget: 2,
            ..SolveSettings::default()
        };
        let sol = solve_with_settings(&raw_lp, &cfg);
        assert_eq!(sol.status, SolveStatus::Solved);
        assert_eq!(sol.n_regions, mono_lp.n_regions);
        let mut cs = CountOnlySink::new();
        let (st_c, _, _) = solve_with_sink(&raw_lp, &cfg, &mut cs);
        assert_eq!(st_c, SolveStatus::Solved);
        assert_eq!(cs.n_regions, mono_lp.n_regions);
        assert!(verify_solution(&raw_lp, &sol).passed);
    }
}

#[test]
fn test_high_param_dim_above_32_and_large_constraint_count_above_16383() {
    use crate::presolve::{presolve_bigm_box_fast, presolve_certified_bigm};
    use empqp_core::cpu::CpuTier;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{FallbackPolicy, SolveStatus};
    use empqp_online::{
        EvalStatus, ExplicitEvaluator, IndexBuildConfig, IndexMode, OnlineSolver, OnlineWorkspace,
    };
    use empqp_verify::verify_solution;

    // 1. High parameter dimensions p = 33 and p = 36 with >= 9 regions end-to-end across
    //    offline -> empqp-verify -> ExplicitEvaluator + ExactSearchIndex (all 4 index modes).
    for p in [33usize, 36] {
        let (n, m) = (2usize, 4usize);
        let mut f_th = vec![0.0; n * p];
        for j in 0..p {
            f_th[j] = -0.15 / ((j + 1) as f64);
            f_th[p + j] = if j.is_multiple_of(2) { 0.14 } else { -0.13 } / ((j + 1) as f64);
        }
        let raw_p = make_raw(
            n,
            m,
            p,
            vec![2.0, 0.25, 0.25, 2.0],
            vec![0.0, 0.0],
            f_th,
            vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            vec![0.03, 0.03, 0.03, 0.03],
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let sol = solve_explicit(&raw_p);
        assert_eq!(sol.status, SolveStatus::Solved, "p={p} solve failed");
        assert!(
            sol.n_regions >= 5,
            "p={p} expected multi-region partition, got {}",
            sol.n_regions
        );
        let rep = verify_solution(&raw_p, &sol);
        assert!(
            rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.kkt_failures == 0,
            "p={p} verify failed: {:?}",
            rep.fail_reasons
        );

        let online = OnlineSolver::from_raw(&raw_p).expect("online p>32");
        let mut on_ws = OnlineWorkspace::new(n, m);
        let mut eval_ws = OnlineWorkspace::new(n, m);
        let probe: Vec<f64> = (0..p)
            .map(|j| if j % 3 == 0 { 0.45 } else { -0.35 })
            .collect();
        let on_sol = online.solve_at_into(&probe, &mut on_ws);
        assert_eq!(on_sol.status, empqp_online::OnlineStatus::Optimal);

        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::MaxSpeed,
            IndexMode::TondelOhdd,
            IndexMode::UltraSlim,
        ] {
            let mut cfg = IndexBuildConfig::for_mode(mode);
            cfg.threads = 1;
            let ev = ExplicitEvaluator::try_with_config(
                sol.clone(),
                FallbackPolicy::ExplicitOnly,
                Some(online.clone()),
                1e-7,
                0.0,
                cfg,
            )
            .expect("build p>32 ExplicitEvaluator");
            let mut z = [0.0f64; 2];
            let out = ev.evaluate_into(&probe, &mut z, &mut eval_ws);
            assert_eq!(
                out.status,
                EvalStatus::HitExplicit,
                "p={p} mode={mode:?} missed in-domain probe"
            );
            assert!((z[0] - on_sol.z[0]).abs() <= 1e-10 && (z[1] - on_sol.z[1]).abs() <= 1e-10);

            let idx = ev.index();
            let mut idx_ws = idx.make_workspace();
            for tier in [CpuTier::active(), CpuTier::Scalar] {
                let mut z_i = [0.0f64; 2];
                let res = idx.eval_into_with_tier(&probe, &mut z_i, &mut idx_ws, tier);
                assert!(
                    res.region_idx.is_some(),
                    "p={p} mode={mode:?} tier={tier} index missed probe"
                );
                assert!(
                    (z_i[0] - on_sol.z[0]).abs() <= 1e-10 && (z_i[1] - on_sol.z[1]).abs() <= 1e-10
                );
            }
        }
    }

    // 2. Large constraint count m = 16,500 (> PACKED_CHEB_BASIS_MAX_IDX = 16,383) surviving all
    //    Big-M presolve layers with binding box constraints placed at indices 16,496..16,500.
    let (n, m, p) = (2usize, 16_500usize, 3usize);
    let mut a = Vec::with_capacity(m * n);
    let mut b = Vec::with_capacity(m);
    let mut b_th = vec![0.0; m * p];
    for i in 0..(m - 4) {
        let quad = (i % 4) as f64;
        let frac = ((i / 4) as f64) / (((m - 4) / 4) as f64);
        let ang = quad * std::f64::consts::FRAC_PI_2 + 0.55 + 0.47 * frac;
        let (c, s) = (ang.cos(), ang.sin());
        a.push(c);
        a.push(s);
        b.push(1.2729);
        b_th[i * p] = 0.05 * c;
        b_th[i * p + 1] = 0.05 * s;
        b_th[i * p + 2] = 0.001;
    }
    a.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
    b.extend_from_slice(&[0.9, 0.9, 0.9, 0.9]);
    let raw_bigm = make_raw(
        n,
        m,
        p,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, -0.05, 0.0, -1.0, 0.05],
        a,
        b,
        b_th,
        vec![-1.0; p],
        vec![1.0; p],
    );
    let mut prob_chk = NormalizedProblem::from_raw(&raw_bigm).expect("normalize m=16500");
    let _ = presolve_bigm_box_fast(&mut prob_chk);
    let _ = presolve_certified_bigm(&mut prob_chk);
    assert!(
        prob_chk.m_ineq > 16_383,
        "test fixture must retain m_ineq > 16383 after presolve (got {})",
        prob_chk.m_ineq
    );
    let sol_m = solve_explicit(&raw_bigm);
    assert_eq!(sol_m.status, SolveStatus::Solved);
    assert_eq!(sol_m.n_regions, 9);
    let rep_m = verify_solution(&raw_bigm, &sol_m);
    assert!(
        rep_m.passed
            && rep_m.true_gaps == 0
            && rep_m.overlap_errors == 0
            && rep_m.kkt_failures == 0,
        "m=16500 verify failed: {:?}",
        rep_m.fail_reasons
    );
}

#[test]
fn test_joint_feasibility_exponent_scaling_and_oblique_large_solution_leaf_retention() {
    use crate::engine::{solve_joint_feasibility_cheb_ball_adaptive, solve_with_settings};
    use empqp_core::lp::LpStatus;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{SolveSettings, SolveStatus};

    // 1. Extreme RHS/coefficient ratio `1e-200 * z <= 1e150` alongside normal box constraints.
    let raw_ratio = make_raw(
        1,
        3,
        1,
        vec![2.0],
        vec![0.0],
        vec![-2.0],
        vec![1e-200, 1.0, -1.0],
        vec![1e150, 0.5, 0.5],
        vec![0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_ratio = NormalizedProblem::from_raw(&raw_ratio).expect("normalize extreme ratio");
    let res_ratio = solve_joint_feasibility_cheb_ball_adaptive(&prob_ratio, None);
    assert!(matches!(res_ratio, Some((LpStatus::Optimal, _, r)) if r > 0.5));
    let sol_ratio = solve_explicit(&raw_ratio);
    assert_eq!(sol_ratio.status, SolveStatus::Solved);
    assert!(sol_ratio.n_regions >= 1);
    let sol_ratio_dd = solve_with_settings(
        &raw_ratio,
        &SolveSettings {
            decomp_budget: 2,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_ratio_dd.status, SolveStatus::Solved);
    assert_eq!(sol_ratio_dd.n_regions, sol_ratio.n_regions);

    // 2. Large constraint coefficient `a = 1e220` with `z_box` escalation (`b = 1e220`) must never overflow.
    let raw_big_a = make_raw(
        1,
        3,
        1,
        vec![2.0],
        vec![0.0],
        vec![-2.0],
        vec![1e220, -1.0, 1.0],
        vec![1e220, -1e13, 1e14],
        vec![0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_big_a = NormalizedProblem::from_raw(&raw_big_a).expect("normalize huge-coeff");
    let res_big_a = solve_joint_feasibility_cheb_ball_adaptive(&prob_big_a, None);
    assert!(
        res_big_a.is_some(),
        "exponent-domain row scaling must not abort on a=1e220 with large z_scale"
    );

    // 3. Oblique large primal solution `||z|| = 2^44 (~1.76e13)` where row-wise `|b_i|/||a_i||`
    //    is `2^28 (~2.68e8)` (`hint_box ~ 2.68e11 << 1e12 << 1.76e13`):
    //    `z_0 - z_1 <= 0` and `-z_0 + (1 - 2^-16) z_1 <= -2^28` => `z_1 >= 2^44`, `z_0 >= 2^44`.
    //    Must remain feasible and solve cleanly under both monolithic and domain decomposition.
    let eps_wedge = f64::from_bits(((1023 - 16) as u64) << 52);
    let rhs_wedge = -f64::from_bits(((1023 + 28) as u64) << 52);
    let h_diag = f64::from_bits(((1023 - 42) as u64) << 52);
    let raw_oblique = make_raw(
        2,
        2,
        1,
        vec![h_diag, 0.0, 0.0, h_diag],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1.0, -1.0, -1.0, 1.0 - eps_wedge],
        vec![0.0, rhs_wedge],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_oblique = NormalizedProblem::from_raw(&raw_oblique).expect("normalize oblique 1e13");
    let res_oblique = solve_joint_feasibility_cheb_ball_adaptive(&prob_oblique, None);
    assert!(
        matches!(res_oblique, Some((LpStatus::Optimal, _, r)) if r > 0.5),
        "oblique ||z||~1e13 feasible set must not be declared Infeasible: {res_oblique:?}"
    );
    let sol_oblique = solve_explicit(&raw_oblique);
    assert_eq!(sol_oblique.status, SolveStatus::Solved);
    assert!(sol_oblique.n_regions >= 1);
    let sol_oblique_dd = solve_with_settings(
        &raw_oblique,
        &SolveSettings {
            decomp_budget: 2,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_oblique_dd.status, SolveStatus::Solved);
    assert!(sol_oblique_dd.n_regions >= 1);
}

#[test]
fn test_psd_subnormal_constraint_row_no_nan() {
    // 1. PSD QP with inactive subnormal constraint row `1e-310 * z_0 <= 1e-309`:
    //    exercises subnormal row-norm and normalization in `psd.rs` with zero NaN.
    let raw_inact = make_raw(
        2,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1e-310, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        vec![1e-309, 0.5, 0.5, 1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    let sol_inact = solve_explicit(&raw_inact);
    assert_eq!(sol_inact.status, SolveStatus::Solved);
    assert!(sol_inact.a_reg.iter().all(|v| v.is_finite()));
    assert!(sol_inact.b_reg.iter().all(|v| v.is_finite()));
    assert!(sol_inact.f_z.iter().all(|v| v.is_finite()));
    assert!(sol_inact.g_z.iter().all(|v| v.is_finite()));

    // 2. Active subnormal row with O(1) cost (`lambda ~ 1e310 > f64::MAX`) fails closed cleanly
    //    with `NumericalError` and never leaks `NaN` or bogus `Solved` output.
    let raw_active_ovf = make_raw(
        2,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![1e-310, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.5, 0.5, 1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    let sol_ovf = solve_explicit(&raw_active_ovf);
    assert!(matches!(sol_ovf.status, SolveStatus::NumericalError { .. }));
    assert!(sol_ovf.a_reg.iter().all(|v| v.is_finite()));
    assert!(sol_ovf.b_reg.iter().all(|v| v.is_finite()));
}

#[test]
fn test_block_decomposition_terminal_precedence_and_count_sink_edge_cases() {
    use crate::engine::{solve_with_settings, solve_with_sink};
    use crate::sinks::CountOnlySink;
    use empqp_core::types::{
        MpqpRaw, ProblemClass, RegionSink, RegionView, ResourceLimits, SolveSettings, SolveStatus,
    };

    // 1. Block 0 Infeasible + Block 1 EmptyParameterDomain (polytope ath/bth empty) => EmptyParameterDomain.
    let raw_inf_empty = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 2,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        b: vec![-1.0, 0.0, 1.0],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        // Column-major (p x k_th): col 0 is theta_1 <= -0.5, col 1 is -theta_1 <= -0.5 (empty!).
        ath: vec![0.0, 0.0, 1.0, -1.0],
        bth: vec![-0.5, -0.5],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_ie = solve_explicit(&raw_inf_empty);
    assert_eq!(sol_ie.status, SolveStatus::EmptyParameterDomain);
    assert_eq!(sol_ie.problem_class, ProblemClass::EmptyParameterDomain);

    // 2. Block 0 Unbounded + Block 1 Infeasible + Block 2 EmptyParameterDomain (polytope) => EmptyParameterDomain.
    let raw_unb_inf_empty = MpqpRaw {
        n: 3,
        m: 4,
        p: 3,
        k_th: 2,
        n_eq: 0,
        flags: 0,
        h: vec![0.0; 9],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        a: vec![
            -1.0, 0.0, 0.0, // blk 0: z_0 >= 0 (unbounded above when theta_0 < 0)
            0.0, 1.0, 0.0, // blk 1: z_1 <= -1
            0.0, -1.0, 0.0, // blk 1: z_1 >= 0 (infeasible)
            0.0, 0.0, 1.0, // blk 2: z_2 <= 1
        ],
        b: vec![0.0, -1.0, 0.0, 1.0],
        b_th: vec![0.0; 12],
        thmin: vec![-1.0, -1.0, -1.0],
        thmax: vec![1.0, 1.0, 1.0],
        // Empty domain on theta_2: theta_2 <= -0.2 and -theta_2 <= -0.2.
        ath: vec![0.0, 0.0, 0.0, 0.0, 1.0, -1.0],
        bth: vec![-0.2, -0.2],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_uie = solve_explicit(&raw_unb_inf_empty);
    assert_eq!(sol_uie.status, SolveStatus::EmptyParameterDomain);
    assert_eq!(sol_uie.problem_class, ProblemClass::EmptyParameterDomain);

    // 3. CountOnlySink + max_regions truncation parity: hs_out & act_out must match FullExplicitSink
    //    exactly (never untruncated full-product sums), both when max_regions < product and < single block.
    let raw_2blk = make_raw(
        4,
        8,
        4,
        vec![
            2.0, 0.5, 0.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.0, 0.0, 0.5, 2.0,
        ],
        vec![0.0; 4],
        vec![
            -2.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, -2.0,
        ],
        vec![
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
        ],
        vec![0.4; 8],
        vec![0.0; 32],
        vec![-1.0; 4],
        vec![1.0; 4],
    );
    for limit in [5usize, 17usize] {
        let s_lim = SolveSettings {
            limits: ResourceLimits {
                max_regions: Some(limit),
                ..ResourceLimits::default()
            },
            ..SolveSettings::default()
        };
        let sol_full = solve_with_settings(&raw_2blk, &s_lim);
        assert_eq!(sol_full.status, SolveStatus::RegionLimitReached);
        assert_eq!(sol_full.n_regions, limit);
        let mut cs = CountOnlySink::new();
        let (st_c, _, diag_c) = solve_with_sink(&raw_2blk, &s_lim, &mut cs);
        assert_eq!(st_c, SolveStatus::RegionLimitReached);
        assert_eq!(cs.n_regions, limit);
        assert_eq!(diag_c.n_regions, limit);
        assert_eq!(cs.total_halfspaces, sol_full.b_reg.len());
        assert_eq!(cs.total_active, sol_full.active_indices.len());
    }

    // 4. Block 0 exceeds max_regions (9 > 2) while Block 1 is bounded with 0 regions
    //    (thin feasible domain with radius < min_norm_radius) => Cartesian product is 0 => Solved, 0!
    let raw_hit_and_zero = MpqpRaw {
        n: 3,
        m: 6,
        p: 3,
        k_th: 2,
        n_eq: 0,
        flags: 0,
        h: vec![
            2.0, 0.5, 0.0, // blk 0 (9 regions)
            0.5, 2.0, 0.0, // blk 0
            0.0, 0.0, 2.0, // blk 1 (thin strip < min_norm_radius => 0 regions)
        ],
        f: vec![0.0; 3],
        f_th: vec![-2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, -2.0],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        b: vec![0.4, 0.4, 0.4, 0.4, 1.0, 1.0],
        b_th: vec![0.0; 18],
        thmin: vec![-1.0, -1.0, -1.0],
        thmax: vec![1.0, 1.0, 1.0],
        // Block 1 theta_2 restricted to [0, 1e-8] => feasible point exists, radius = 5e-9 < R_MIN => 0 regions.
        ath: vec![0.0, 0.0, 0.0, 0.0, 1.0, -1.0],
        bth: vec![1e-8, 0.0],
        eq: vec![],
        meta_json: String::new(),
    };
    let s_mr2 = SolveSettings {
        limits: ResourceLimits {
            max_regions: Some(2),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let mut cs_zero = CountOnlySink::new();
    let (st_cz, _, diag_cz) = solve_with_sink(&raw_hit_and_zero, &s_mr2, &mut cs_zero);
    assert_eq!(st_cz, SolveStatus::Solved);
    assert_eq!(cs_zero.n_regions, 0);
    assert_eq!(diag_cz.n_regions, 0);
    let sol_fz = solve_with_settings(&raw_hit_and_zero, &s_mr2);
    assert_eq!(sol_fz.status, SolveStatus::Solved);
    assert_eq!(sol_fz.n_regions, 0);

    // 5. Custom RegionSink advertising `is_count_only() == true` but declining `accept_count_summary`
    //    must fall back cleanly to regular materialization and receive every region via `on_region`.
    struct DecliningCountSink {
        seen: usize,
    }
    impl RegionSink for DecliningCountSink {
        fn on_region(&mut self, _view: &RegionView<'_>) -> Result<(), SolveStatus> {
            self.seen += 1;
            Ok(())
        }
        fn is_count_only(&self) -> bool {
            true
        }
        fn accept_count_summary(
            &mut self,
            _: usize,
            _: usize,
            _: usize,
            _: f64,
            _: f64,
            _: usize,
        ) -> bool {
            false
        }
    }
    let mut d_sink = DecliningCountSink { seen: 0 };
    let (st_d, _, diag_d) = solve_with_sink(&raw_2blk, &SolveSettings::default(), &mut d_sink);
    assert_eq!(st_d, SolveStatus::Solved);
    assert_eq!(d_sink.seen, 81);
    assert_eq!(diag_d.n_regions, 81);
}

#[test]
fn test_offline_extreme_primal_box_limit_fails_closed_as_numerical_error() {
    use crate::engine::solve_joint_feasibility_cheb_ball_adaptive;
    use empqp_core::lp::LpStatus;
    use empqp_core::problem::NormalizedProblem;

    // 1. Direct constraint `1e-100 * z <= -1e10` (feasible for `z <= -1e110`, exceeding artificial
    //    box cap `1e100`): end-to-end `solve_explicit` must return NumericalError, never Infeasible.
    let raw_direct = make_raw(
        1,
        1,
        1,
        vec![2.0],
        vec![0.0],
        vec![0.0],
        vec![1e-100],
        vec![-1e10],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_direct = NormalizedProblem::from_raw(&raw_direct).expect("normalize direct cap");
    assert!(matches!(
        solve_joint_feasibility_cheb_ball_adaptive(&prob_direct, None),
        Some((LpStatus::NumericalError, _, _))
    ));
    let sol_direct = solve_explicit(&raw_direct);
    assert!(
        matches!(sol_direct.status, SolveStatus::NumericalError { .. }),
        "feasible set beyond artificial z-box cap must fail closed with NumericalError, got {:?}",
        sol_direct.status
    );

    // 2. Center theta = 0 is strictly infeasible on z_1 (`0 <= z_1 <= theta - 0.5`), forcing
    //    `find_feasible_seed_theta` into `solve_joint_feasibility_cheb_ball_adaptive`, where
    //    `1e-100 * z_0 <= -1e10` hits the artificial box cap and must return NumericalError.
    let raw_shifted = make_raw(
        2,
        3,
        1,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![
            1e-100, 0.0, // z_0 <= -1e110
            0.0, 1.0, // z_1 <= theta - 0.5
            0.0, -1.0, // -z_1 <= 0
        ],
        vec![-1e10, -0.5, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_shifted = NormalizedProblem::from_raw(&raw_shifted).expect("normalize shifted cap");
    assert!(matches!(
        solve_joint_feasibility_cheb_ball_adaptive(&prob_shifted, None),
        Some((LpStatus::NumericalError, _, _))
    ));
    let sol_shifted = solve_explicit(&raw_shifted);
    assert!(
        matches!(sol_shifted.status, SolveStatus::NumericalError { .. }),
        "adaptive seed search hitting artificial z-box cap must fail closed with NumericalError, got {:?}",
        sol_shifted.status
    );
}

#[test]
fn test_fma_cancellation_eq_elimination_solves_and_verifies() {
    use empqp_core::types::MpqpRaw;
    // Pure in-memory 54-bit cancellation equality-elimination feasibility regression:
    // Equalities pin `z_0 = 64 - 2^-21`, `z_1 = 2^-43`, and inequality `(64 + 2^-21) z_0 + z_1 <= 4096`
    // has exact slack `+2^-43 > 0` (feasible across all theta), whereas non-FMA 53-bit substitution
    // flips slack to `-2^-43 < 0` and falsely yields `Solved(n_cr = 0)`.
    let a0 = 64.0 + f64::from_bits(((1023 - 21) as u64) << 52);
    let z0 = 64.0 - f64::from_bits(((1023 - 21) as u64) << 52);
    let z1 = f64::from_bits(((1023 - 43) as u64) << 52);
    let raw = MpqpRaw {
        n: 3,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![0.0, 0.0, 0.0, 0.0, -0.5, 0.25],
        a: vec![
            1.0, 0.0, 0.0, // eq 0: z_0 = z0
            0.0, 1.0, 0.0, // eq 1: z_1 = z1
            a0, 1.0, 0.0, // ineq 0: 54-bit cancellation feasible slack +2^-43
            0.0, 0.0, 1.0, // z_2 <= 2
            0.0, 0.0, -1.0, // -z_2 <= 2
        ],
        b: vec![z0, z1, 4096.0, 2.0, 2.0],
        b_th: vec![0.0; 10],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 1);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.true_gaps == 0 && rep.kkt_failures == 0,
        "54-bit cancellation eq-elim problem must verify cleanly: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_multiscale_2p100_spd_primal_equilibration_solves_and_verifies() {
    use crate::sinks::LipschitzSink;
    use crate::{solve_with_settings, solve_with_sink, CountOnlySink};
    use empqp_core::types::{MpqpRaw, OutputMap, OutputOptions, SolveSettings};
    // Pure in-memory multiscale `cond_H = 2^100` SPD primal equilibration regression:
    // Exact diagonal SPD Hessian spanning [2^-50, 2^50] (`cond_H = 2^100`) with box + coupled
    // oblique inequalities must solve completely under exact power-of-two primal equilibration,
    // pass original-coordinate verification with 0 gaps / 0 KKT failures, and agree across
    // `CountOnlySink`, `LipschitzSink`, and `compute_duals + OutputMap` auxiliary synthesis.
    let n = 6usize;
    let p = 2usize;
    let exps = [-50i32, -30, -10, 10, 30, 50];
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = f64::from_bits(((1023 + exps[i]) as u64) << 52);
    }
    let f = vec![0.25, -0.2, -0.05, -0.4, 0.3, 0.15];
    let f_th = vec![
        -0.9, -0.8, -0.3, 0.6, 0.4, -0.4, -0.1, -0.1, 0.35, 0.95, -0.2, 0.6,
    ];
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut b_th = Vec::new();
    for i in 0..n {
        for sgn in [1.0f64, -1.0f64] {
            for j in 0..n {
                a.push(if i == j { sgn } else { 0.0 });
            }
            b.push(3.0);
            b_th.push(0.1 * sgn);
            b_th.push(-0.05 * sgn);
        }
    }
    // 3 coupled oblique inequalities mixing all 6 scales
    a.extend_from_slice(&[-0.3, -0.5, -0.15, 0.25, -0.45, -0.1]);
    b.push(3.2);
    b_th.extend_from_slice(&[0.12, -0.09]);
    a.extend_from_slice(&[0.6, -0.25, 0.3, -0.6, -0.05, -0.2]);
    b.push(3.3);
    b_th.extend_from_slice(&[0.1, 0.15]);
    a.extend_from_slice(&[-0.25, -0.35, 0.05, 0.25, 0.75, -0.3]);
    b.push(3.25);
    b_th.extend_from_slice(&[-0.14, 0.1]);

    let raw = MpqpRaw {
        n,
        m: b.len(),
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let settings = SolveSettings {
        min_norm_radius: 1e-6,
        ..SolveSettings::default()
    };
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 1,
        "multiscale 2^100 SPD must emit regions, got {}",
        sol.n_regions
    );
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.true_gaps == 0 && rep.kkt_failures == 0,
        "multiscale 2^100 SPD original-coords verify failed: {:?}",
        rep.fail_reasons
    );

    let mut cnt = CountOnlySink::new();
    let (st_c, _, diag_c) = solve_with_sink(&raw, &settings, &mut cnt);
    assert_eq!(st_c, SolveStatus::Solved);
    assert_eq!(diag_c.n_regions, sol.n_regions);

    // Verify `LipschitzSink` receives original-coordinate unscaled primal slopes `F_z`.
    let mut lip = LipschitzSink::new(n, p);
    let (st_l, _, diag_l) = solve_with_sink(&raw, &settings, &mut lip);
    assert_eq!(st_l, SolveStatus::Solved);
    assert_eq!(diag_l.n_regions, sol.n_regions);
    assert_eq!(lip.n_regions, sol.n_regions);
    let expected_lip = (0..sol.n_regions)
        .map(|r| LipschitzSink::spectral_norm(sol.region_law(r).unwrap().0, n, p))
        .fold(0.0f64, f64::max);
    assert!(
        (lip.max_spectral_norm - expected_lip).abs() <= 1e-12 * (1.0 + expected_lip),
        "LipschitzSink original-coords spectral norm mismatch: got {:e} vs expected {:e}",
        lip.max_spectral_norm,
        expected_lip
    );

    // Verify `compute_duals + OutputMap` auxiliary laws synthesize accurately in original coordinates.
    let out_c = vec![1.0, 0.0, 0.5, 0.0, -0.25, 1.0];
    let out_d = vec![2.5];
    let aux_settings = SolveSettings {
        min_norm_radius: 1e-6,
        output: OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: false,
            output_map: Some(OutputMap {
                ny: 1,
                c: out_c.clone(),
                d: out_d.clone(),
            }),
        },
        ..SolveSettings::default()
    };
    let sol_aux = solve_with_settings(&raw, &aux_settings);
    assert_eq!(sol_aux.status, SolveStatus::Solved);
    assert_eq!(sol_aux.n_regions, sol.n_regions);
    let aux = sol_aux
        .aux
        .as_ref()
        .expect("aux duals + output_map must be present");
    assert!(aux.has_duals && aux.has_output_map && aux.ny == 1);
    for r in 0..sol_aux.n_regions {
        let (fz, gz) = sol_aux.region_law(r).unwrap();
        let ref_gy = out_d[0] + (0..n).map(|i| out_c[i] * gz[i]).sum::<f64>();
        assert!(
            (aux.out_g[r] - ref_gy).abs() <= 1e-12 * (1.0 + ref_gy.abs()),
            "region {r} output_map g_y mismatch: got {:e} vs {:e}",
            aux.out_g[r],
            ref_gy
        );
        for t in 0..p {
            let ref_fy: f64 = (0..n).map(|i| out_c[i] * fz[i * p + t]).sum();
            assert!(
                (aux.out_f[r * p + t] - ref_fy).abs() <= 1e-12 * (1.0 + ref_fy.abs()),
                "region {r} output_map f_y[{t}] mismatch: got {:e} vs {:e}",
                aux.out_f[r * p + t],
                ref_fy
            );
        }
    }
    let rep_aux = empqp_verify::verify_solution(&raw, &sol_aux);
    assert!(
        rep_aux.passed && rep_aux.true_gaps == 0 && rep_aux.kkt_failures == 0,
        "multiscale 2^100 SPD with aux duals+OutputMap failed verify: {:?}",
        rep_aux.fail_reasons
    );
}

#[test]
fn test_small_diag_multiscale_spd_rejects_kkt_relaxing_equilibration() {
    use crate::presolve::detect_primal_equilibration_view;
    use empqp_core::types::MpqpRaw;

    // 1. Small-diagonal multiscale SPD `H = diag(2^-80, 2^-20), f = [0, -1], |z| <= 1`:
    //    shrinking `z_1` by `2^-30` would relax `sub_raw`'s `+1.0`-floored KKT stationarity gate
    //    relative to `raw` (`2^-30 * (1 + 2^-20) < 1.0`), so `detect_primal_equilibration_view`
    //    MUST return `None`, and the direct solve must still verify cleanly in original coords.
    let h_small = vec![
        f64::from_bits(((1023 - 80) as u64) << 52),
        0.0,
        0.0,
        f64::from_bits(((1023 - 20) as u64) << 52),
    ];
    let raw_small = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h_small,
        f: vec![0.0, -1.0],
        f_th: vec![1e-12, 0.1],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    assert!(
        detect_primal_equilibration_view(raw_small.as_view()).is_none(),
        "small-diagonal diag(2^-80, 2^-20) must reject KKT-gate-relaxing equilibration"
    );
    let sol_small = solve_explicit(&raw_small);
    assert_eq!(sol_small.status, SolveStatus::Solved);
    assert!(sol_small.n_regions >= 1);
    let rep_small = empqp_verify::verify_solution(&raw_small, &sol_small);
    assert!(
        rep_small.passed && rep_small.true_gaps == 0 && rep_small.kkt_failures == 0,
        "diag(2^-80, 2^-20) direct solve must verify cleanly: {:?}",
        rep_small.fail_reasons
    );

    // 2. `H = diag(2^-200, 1.0)` also violates `2^s * (1 + max_diag) >= 1.0` -> MUST return `None`.
    let mut raw_200 = raw_small.clone();
    raw_200.h = vec![f64::from_bits(((1023 - 200) as u64) << 52), 0.0, 0.0, 1.0];
    assert!(
        detect_primal_equilibration_view(raw_200.as_view()).is_none(),
        "diag(2^-200, 1.0) must reject KKT-gate-relaxing equilibration"
    );

    // 3. Extreme clamped spread `H = diag(2^-400, 2^650)` cannot equilibrate within `<= 1e12`
    //    in one pass -> MUST return `None` (no multi-layer recursive PrimalUnscaleSink).
    let mut raw_extreme = raw_small;
    raw_extreme.h = vec![
        f64::from_bits(((1023 - 400) as u64) << 52),
        0.0,
        0.0,
        f64::from_bits(((1023 + 650) as u64) << 52),
    ];
    assert!(
        detect_primal_equilibration_view(raw_extreme.as_view()).is_none(),
        "extreme clamped diag(2^-400, 2^650) must reject to prevent recursive equilibration"
    );
}

#[test]
fn test_theta_farkas_and_eq_ineq_conflict_return_infeasible_not_solved_zero() {
    use empqp_core::types::MpqpRaw;
    // 1. Theta-Farkas: feasible outside [-1, 1]^2 (at theta_0 = 2.0), strictly infeasible on [-1, 1]^2.
    let raw_farkas = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![0.0; 4],
        vec![
            1.0, 0.0, // z_0 <= theta_0 - 1.5
            -1.0, 0.0, // -z_0 <= 0  (z_0 >= 0) => requires theta_0 >= 1.5
            0.0, 1.0, // z_1 <= 1
            0.0, -1.0, // -z_1 <= 1
        ],
        vec![-1.5, 0.0, 1.0, 1.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol_farkas = solve_explicit(&raw_farkas);
    assert_eq!(
        sol_farkas.status,
        SolveStatus::Infeasible,
        "theta-Farkas infeasible on [-1,1]^2 must return Infeasible, got {:?}",
        sol_farkas.status
    );

    // 2. Equality-inequality conflict over [-1, 1]^2 (feasible only at theta_0 <= -2):
    let raw_eq_conf = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0; 4],
        a: vec![
            1.0, 1.0, // eq: z_0 + z_1 = 2 + 0.5*theta_0
            1.0, 0.0, // z_0 <= 0.5
            0.0, 1.0, // z_1 <= 0.5 => z_0 + z_1 <= 1, conflict on [-1, 1]^2
        ],
        b: vec![2.0, 0.5, 0.5],
        b_th: vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let sol_eq_conf = solve_explicit(&raw_eq_conf);
    assert_eq!(
        sol_eq_conf.status,
        SolveStatus::Infeasible,
        "eq-ineq conflict over [-1,1]^2 must return Infeasible, got {:?}",
        sol_eq_conf.status
    );

    // 3. Control: implicit zero-measure hyperplane `theta_0 + theta_1 == 0` is non-empty with
    //    0 full-dimensional regions and MUST remain `Solved(n_regions == 0)` (not NumericalError).
    let raw_zero_meas = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![0.0; 4],
        vec![
            1.0, 0.0, // z_0 <= theta_0 + theta_1
            -1.0, 0.0, // -z_0 <= -(theta_0 + theta_1) => z_0 == theta_0 + theta_1
            1.0, 0.0, // z_0 <= 0
            -1.0, 0.0, // -z_0 <= 0 => z_0 == 0 => theta_0 + theta_1 == 0
        ],
        vec![0.0; 4],
        vec![1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol_zm = solve_explicit(&raw_zero_meas);
    assert_eq!(sol_zm.status, SolveStatus::Solved);
    assert_eq!(sol_zm.n_regions, 0);
}

#[test]
fn test_fail_closed_seeding_on_certified_feasible_ball_pascal24() {
    use empqp_core::types::MpqpRaw;
    // 24x24 Pascal SPD matrix (`H[i,j] = C(i+j, i)`, `cond_H ~ 1e26`) over a certified
    // full-dimensional feasible ball `[-1, 1]^2`: must never return silent `Solved(n_cr=0)`.
    let n = 24usize;
    let p = 2usize;
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = if i == 0 || j == 0 {
                1.0
            } else {
                h[(i - 1) * n + j] + h[i * n + (j - 1)]
            };
        }
    }
    let mut a = Vec::with_capacity(2 * n * n);
    let mut b = Vec::with_capacity(2 * n);
    for i in 0..n {
        for sgn in [1.0f64, -1.0f64] {
            for j in 0..n {
                a.push(if i == j { sgn } else { 0.0 });
            }
            b.push(1.0);
        }
    }
    let mut f_th = vec![0.0f64; n * p];
    for i in 0..n {
        f_th[i * p] = if i % 2 == 0 { 1.0 } else { -0.5 };
        f_th[i * p + 1] = if i % 3 == 0 { -0.75 } else { 0.25 };
    }
    let raw = MpqpRaw {
        n,
        m: 2 * n,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f: vec![0.1; n],
        f_th,
        a,
        b,
        b_th: vec![0.0; 2 * n * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol = solve_explicit(&raw);
    assert!(
        matches!(sol.status, SolveStatus::NumericalError { .. })
            || (sol.status == SolveStatus::Solved && sol.n_regions > 0),
        "Pascal-24 with full-dim feasible ball must fail closed as NumericalError (never silent Solved(0)), got {:?} (n_cr={})",
        sol.status,
        sol.n_regions
    );
}

// ---------------------------------------------------------------------------
// PSD-QP / Pure mpLP Two-Phase Minimum-L2-Norm & Determinism Regression Suite
// ---------------------------------------------------------------------------

#[test]
fn test_mplp_primal_degenerate_w_canonical_unique_partition() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Primal-degenerate 2D pure mpLP (`H == 0`): 3 variables with 4 coincident faces at `z = 0`
    // and coupled parametric RHS `b(theta)`. Naïve active-set enumeration creates overlapping bases;
    // the `w`-canonical filter must yield a compact disjoint partition covering `[-1, 1]^2`.
    let raw = make_raw(
        3,
        10,
        2,
        vec![0.0; 9],
        vec![1.0, 0.5, 0.25],
        vec![0.0; 6],
        vec![
            -1.0, 0.0, 0.0, // z0 >= th0
            0.0, -1.0, 0.0, // z1 >= th1
            0.0, 0.0, -1.0, // z2 >= 0
            -1.0, -1.0, 0.0, // z0 + z1 >= th0 + th1 (coincident!)
            -1.0, 0.0, -1.0, // z0 + z2 >= th0 (coincident!)
            0.0, -1.0, -1.0, // z1 + z2 >= th1 (coincident!)
            -1.0, -1.0, -1.0, // z0 + z1 + z2 >= 0.5*(th0 + th1)
            1.0, 0.0, 0.0, // z0 <= 2
            0.0, 1.0, 0.0, // z1 <= 2
            0.0, 0.0, 1.0, // z2 <= 2
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        vec![
            -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0, -1.0, -0.5, -0.5, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let make_s = |threads| SolveSettings {
        threads,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let sol_1t = solve_with_settings(&raw, &make_s(1));
    let sol_4t = solve_with_settings(&raw, &make_s(4));
    assert_eq!(sol_1t.status, SolveStatus::Solved);
    assert_eq!(sol_4t.status, SolveStatus::Solved);
    assert!(sol_1t.n_regions >= 2 && sol_1t.n_regions <= 16);
    let rep = empqp_verify::verify_solution(&raw, &sol_1t);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "primal-degenerate mpLP verify failed: {:?}",
        rep.fail_reasons
    );
    let mut s1: Vec<Vec<u32>> = (0..sol_1t.n_regions)
        .map(|r| sol_1t.region_active_set(r).to_vec())
        .collect();
    let mut s4: Vec<Vec<u32>> = (0..sol_4t.n_regions)
        .map(|r| sol_4t.region_active_set(r).to_vec())
        .collect();
    s1.sort();
    s4.sort();
    assert_eq!(s1, s4, "primal-degenerate mpLP 1T vs 4T mismatch");

    let eval = empqp_online::ExplicitEvaluator::new(sol_1t);
    let online = OnlineSolver::from_raw(&raw).unwrap();
    for i in -5..=5 {
        for j in -5..=5 {
            let th = [i as f64 * 0.17, j as f64 * 0.19];
            let ev = eval.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit, "missed point {th:?}");
            let on = online.solve_at(&th);
            let obj_ev: f64 = raw.f.iter().zip(&ev.z).map(|(a, b)| a * b).sum();
            let obj_on: f64 = raw.f.iter().zip(&on.z).map(|(a, b)| a * b).sum();
            assert!((obj_ev - obj_on).abs() <= 1e-8, "obj mismatch at {th:?}");
        }
    }
}

#[test]
fn test_psd_eq_secondary_min_norm_duals_and_exact_cheb_radius() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Dual-degenerate PSD-QP with `n_eq = 1`: `z0` is strictly convex (`H00 = 2`), `z1, z2` are
    // flat (`H11 = H22 = 0`, `f = 0`) coupled via equality `z0 + z1 + z2 = theta0` and box bounds.
    // Phase 2 min-L2-norm selects `z1, z2` uniquely with genuine `mu_{A_0}(theta) >= 0` facets.
    let mut raw = make_raw(
        3,
        6,
        2,
        vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0; 3],
        vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![
            1.0, 1.0, 1.0, // equality: z0 + z1 + z2 == th0
            1.0, 0.0, 0.0, // z0 <= 0.6
            -1.0, 0.0, 0.0, // -z0 <= 0.6
            0.0, 1.0, 0.0, // z1 <= 0.3 + 0.5*th1
            0.0, -1.0, 0.0, // -z1 <= 0.4
            0.0, 0.0, 1.0, // z2 <= 0.5
        ],
        vec![0.0, 0.6, 0.6, 0.3, 0.4, 0.5],
        vec![
            1.0, 0.0, // eq rhs = th0
            0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0,
        ],
        vec![-0.8, -0.8],
        vec![0.8, 0.8],
    );
    raw.n_eq = 1;
    raw.eq = vec![0];

    let sol = solve_with_settings(
        &raw,
        &SolveSettings {
            threads: 1,
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 2,
        "expected multi-region secondary-dual partition"
    );
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "n_eq>0 PSD verify failed (HrepMismatch/gap guard): {:?}",
        rep.fail_reasons
    );

    let eval = empqp_online::ExplicitEvaluator::new(sol);
    let online = OnlineSolver::from_raw(&raw).unwrap();
    for i in -4..=4 {
        for j in -4..=4 {
            let th = [i as f64 * 0.18, j as f64 * 0.18];
            let ev = eval.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit, "gap at {th:?}");
            let on = online.solve_at(&th);
            for d in 0..3 {
                assert!(
                    (ev.z[d] - on.z[d]).abs() <= 1e-7,
                    "min-norm z mismatch at {th:?} dim {d}: {} vs {}",
                    ev.z[d],
                    on.z[d]
                );
            }
        }
    }
}

#[test]
fn test_multiscale_psd_unregularized_primal_active_set_seed() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Extreme multiscale rank-2 PSD-QP (`n=4`, `H ~ 1e12` on `V_H`, `0` on `N_H`, `f = 60` on `N_H`)
    // coupled via dense orthogonal rotation so every constraint spans both `V_H` and `N_H`.
    // Exercises `polish_psd_primal_active_set` + actual `lam_force` scaling.
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let e0 = 1.0e12_f64;
    let e1 = 2.0e11_f64;
    let mut h = vec![0.0; 16];
    for i in 0..2 {
        for j in 0..2 {
            h[i * 4 + j] = 0.5 * e0;
            h[(i + 2) * 4 + (j + 2)] = 0.5 * e1;
        }
    }
    let raw = make_raw(
        4,
        10,
        2,
        h,
        vec![60.0, -60.0, 60.0, -60.0], // pure `N_H` linear cost `O(60)`!
        vec![
            -0.5 * e0,
            0.0,
            -0.5 * e0,
            0.0,
            0.0,
            -0.5 * e1,
            0.0,
            -0.5 * e1,
        ], // pure `V_H` parametric cost `O(1e12)`!
        vec![
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, s, -s, s,
            -s, -s, s, -s, s,
        ],
        vec![0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 2.5, 2.5],
        vec![0.0; 20],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );

    let sol = solve_with_settings(
        &raw,
        &SolveSettings {
            threads: 1,
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 4,
        "expected >=4 regions, got {}",
        sol.n_regions
    );
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "multiscale PSD verify failed: {:?}",
        rep.fail_reasons
    );
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    for i in -4..=4 {
        for j in -4..=4 {
            let th = [i as f64 * 0.22, j as f64 * 0.22];
            assert_eq!(
                eval.evaluate(&th).status,
                EvalStatus::HitExplicit,
                "gap at {th:?}"
            );
        }
    }
}

#[test]
fn test_psd_coupled_zero_nh_cost_flat_face_and_mt_determinism() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Coupled `V_H / N_H` PSD-QP with `N_H^T f == 0` and flat-face `Dual(d)` edge-ray jumps,
    // exercising parallel determinism and `find_psd_dual_drop_entering`.
    let raw = make_raw(
        4,
        10,
        2,
        vec![
            2.0, 0.4, 0.0, 0.0, 0.4, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        vec![0.1, -0.1, 0.0, 0.0],
        vec![-2.0, 0.3, 0.2, -2.0, 0.0, 0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0,
            0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, -1.0,
            -1.0, 0.5, 0.5, 1.0, -1.0, 0.5, -0.5,
        ],
        vec![0.5, 0.5, 0.5, 0.5, 0.6, 0.6, 0.7, 0.8, 0.8, 0.6],
        vec![
            0.3, 0.0, -0.2, 0.1, 0.0, 0.3, 0.1, -0.2, 0.0, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let make_s = |threads| SolveSettings {
        threads,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let s1 = solve_with_settings(&raw, &make_s(1));
    let s4 = solve_with_settings(&raw, &make_s(4));
    let s8 = solve_with_settings(&raw, &make_s(8));
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s8.status, SolveStatus::Solved);
    assert!(s1.n_regions >= 4);
    let rep = empqp_verify::verify_solution(&raw, &s1);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "coupled PSD verify failed: {:?}",
        rep.fail_reasons
    );
    let sorted = |sol: &empqp_core::types::ExplicitSolution| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..sol.n_regions)
            .map(|r| sol.region_active_set(r).to_vec())
            .collect();
        v.sort();
        v
    };
    assert_eq!(sorted(&s1), sorted(&s4), "PSD 1T vs 4T non-determinism");
    assert_eq!(sorted(&s1), sorted(&s8), "PSD 1T vs 8T non-determinism");

    let eval = empqp_online::ExplicitEvaluator::new(s1);
    for i in -4..=4 {
        for j in -4..=4 {
            let th = [i as f64 * 0.21, j as f64 * 0.21];
            assert_eq!(
                eval.evaluate(&th).status,
                EvalStatus::HitExplicit,
                "gap at {th:?}"
            );
        }
    }
}

#[test]
fn test_mplp_farkas_outer_boundary_and_zero_volume_guard() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Constant-cost (`F_th == 0`) mpLP with partial feasible parameter domain (outer Farkas
    // boundaries) plus a thin/zero-volume pinch (`1e-13` slice) that must be pruned cleanly without
    // inflating `cheb_radii_norm` or throwing spurious `NumericalError`.
    let raw = make_raw(
        2,
        6,
        2,
        vec![0.0; 4],
        vec![1.0, 2.0],
        vec![0.0; 4],
        vec![
            -1.0, 0.0, // z0 >= th0
            0.0, -1.0, // z1 >= th1
            1.0,
            1.0, // z0 + z1 <= 0.5 (infeasible for th0 + th1 > 0.5 -> Farkas outer boundary!)
            1.0, 0.0, // z0 <= 0.6
            0.0, 1.0, // z1 <= 0.6
            -1.0, -1.0, // z0 + z1 >= 0.5 - 1e-13 (creates ultra-thin/pinched facet!)
        ],
        vec![0.0, 0.0, 0.5, 0.6, 0.6, -0.5 + 1e-13],
        vec![-1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let r_cut = 1e-6;
    let sol = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: r_cut,
            threads: 1,
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "Farkas outer boundary + zero-volume pinch verify failed: {:?}",
        rep.fail_reasons
    );
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    let online = OnlineSolver::from_raw(&raw).unwrap();
    for i in -4..=4 {
        for j in -4..=4 {
            let th = [i as f64 * 0.2, j as f64 * 0.2];
            if th[0] <= 0.55 && th[1] <= 0.55 && th[0] + th[1] < 0.45 {
                let ev = eval.evaluate(&th);
                assert_eq!(ev.status, EvalStatus::HitExplicit, "gap at feasible {th:?}");
                let on = online.solve_at(&th);
                let obj_ev = ev.z[0] + 2.0 * ev.z[1];
                let obj_on = on.z[0] + 2.0 * on.z[1];
                assert!((obj_ev - obj_on).abs() <= 1e-8);
            }
        }
    }
}

#[test]
fn test_multiscale_mplp_column_stationarity() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Multiscale mpLP: `n=2, p=1`, `min 1e10 * z0 + theta * z1` s.t. `|z0|, |z1| <= 1`,
    // `theta in [-1, 1]`. Global `f_max`-scaled stationarity would admit the suboptimal
    // `z1 = 0` active set `{z0 = -1}`; column-wise stationarity must reject `{z0 = -1}`
    // and produce the exact 2 optimal regions.
    let raw = make_raw(
        2,
        4,
        1,
        vec![0.0; 4],
        vec![1.0e10, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_with_settings(
        &raw,
        &SolveSettings {
            threads: 1,
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(
        sol.n_regions, 2,
        "must split into exactly 2 regions at theta=0"
    );
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "multiscale mpLP verify failed: {:?}",
        rep.fail_reasons
    );
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    for &(th, expected_z1) in &[(-0.75, 1.0), (-0.1, 1.0), (0.1, -1.0), (0.75, -1.0)] {
        let ev = eval.evaluate(&[th]);
        assert_eq!(ev.status, EvalStatus::HitExplicit);
        assert!(
            (ev.z[0] + 1.0).abs() <= 1e-10,
            "z0 must be -1 at th={th}, got {}",
            ev.z[0]
        );
        assert!(
            (ev.z[1] - expected_z1).abs() <= 1e-10,
            "suboptimal z1 at th={th}: expected {expected_z1}, got {}",
            ev.z[1]
        );
    }
}

#[test]
fn test_almost_collinear_mplp_no_false_farkas() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Near-collinear mpLP regression: 2D pure mpLP (`n=2, p=1`) where `a_0 = [-1, 0]` (`z0 >= th`)
    // is active at `th > 0`, and `a_2 = [1, 1e-10]` (`z0 + 1e-10*z1 <= 0`, `orth_norm = 1e-10` in the
    // `(1e-13, 1e-9]` gray zone!) meets it at `th = 0`. For `th > 0`, `z1` can go negative up to
    // `-1e12` (so `z0 = th, z1 = -1e10*th` IS strictly feasible across the entire `th > 0` half-domain!).
    // `screen_psd_inactive_drops` must NOT emit a false `FarkasOuterBoundary` and must cover `[-1, 1]`.
    let raw = make_raw(
        2,
        5,
        1,
        vec![0.0; 4],
        vec![1.0, 0.0],
        vec![0.0, 0.0],
        vec![
            -1.0, 0.0, // row 0: z0 >= th
            1.0, 1.0e-10, // row 1: z0 + 1e-10*z1 <= 0 (almost opposite to row 0!)
            0.0, 1.0, // row 2: z1 <= 1
            0.0, -1.0, // row 3: z1 >= -1e12 (keeps th in [0, 1] strictly feasible!)
            1.0, 0.0, // row 4: z0 <= 2
        ],
        vec![0.0, 0.0, 1.0, 1.0e12, 2.0],
        vec![-1.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_with_settings(
        &raw,
        &SolveSettings {
            threads: 1,
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 2,
        "must cover both th<0 and th>0, got {} regions",
        sol.n_regions
    );
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9 && rep.true_gaps == 0,
        "almost-collinear mpLP verify failed: {:?}",
        rep.fail_reasons
    );
    let eval = empqp_online::ExplicitEvaluator::new(sol);
    for &th in &[-0.8, -0.2, 0.2, 0.8] {
        let ev = eval.evaluate(&[th]);
        assert_eq!(
            ev.status,
            EvalStatus::HitExplicit,
            "missed feasible point th={th}"
        );
        assert!(
            (ev.z[0] - th).abs() <= 1e-8,
            "z0 mismatch at th={th}: got {}",
            ev.z[0]
        );
    }
}

#[test]
fn test_primal_and_secondary_double_degen_zero_overlap() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Double-degenerate mpLP regression: 2D pure mpLP (`n=3, p=2`) with BOTH primal degeneracy in `A_+`
    // (`z0 >= th0` with coincident faces) AND secondary min-norm degeneracy in `A_0` (`z1, z2` have
    // zero Phase-1 cost `f_1 = f_2 = 0` with 3 coincident constraints at the Phase-2 min-norm vertex).
    // Unified primary + secondary `w`-canonical filtering must yield 0 overlapping regions and `Pass`.
    let raw = make_raw(
        3,
        10,
        2,
        vec![0.0; 9],
        vec![1.0, 0.0, 0.0],
        vec![0.0; 6],
        vec![
            -1.0, 0.0, 0.0, // z0 >= th0 (primary A_+)
            -1.0, 0.0, 0.0, // duplicate primal-degenerate row on z0 >= th0
            0.0, -1.0, 0.0, // z1 >= th1 (secondary A_0 candidate)
            0.0, 0.0, -1.0, // z2 >= th1 (secondary A_0 candidate)
            0.0, -1.0, -1.0, // z1 + z2 >= 2*th1 (coincident at z1 = z2 = th1!)
            0.0, -2.0, -1.0, // 2*z1 + z2 >= 3*th1 (coincident at z1 = z2 = th1!)
            1.0, 0.0, 0.0, // z0 <= 2
            0.0, 1.0, 0.0, // z1 <= 2
            0.0, 0.0, 1.0, // z2 <= 2
            -1.0, -1.0, 0.0, // z0 + z1 >= th0 + th1 (coincident coupling!)
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0],
        vec![
            -1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -2.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -1.0, -1.0,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let make_s = |threads| SolveSettings {
        threads,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let s1 = solve_with_settings(&raw, &make_s(1));
    let s4 = solve_with_settings(&raw, &make_s(4));
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    let rep = empqp_verify::verify_solution(&raw, &s1);
    assert!(
        rep.passed && rep.overlap_errors == 0 && rep.true_gaps == 0 && rep.max_kkt_err <= 1e-9,
        "double-degenerate verify failed (overlap={} gaps={}): {:?}",
        rep.overlap_errors,
        rep.true_gaps,
        rep.fail_reasons
    );
    let sorted = |sol: &empqp_core::types::ExplicitSolution| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..sol.n_regions)
            .map(|r| sol.region_active_set(r).to_vec())
            .collect();
        v.sort();
        v
    };
    assert_eq!(
        sorted(&s1),
        sorted(&s4),
        "double-degenerate 1T vs 4T mismatch"
    );

    let eval = empqp_online::ExplicitEvaluator::new(s1);
    for i in -3..=3 {
        for j in -3..=3 {
            let th = [i as f64 * 0.25, j as f64 * 0.25];
            let ev = eval.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit, "gap at {th:?}");
            let exp_z12 = th[1].max(0.0);
            assert!((ev.z[0] - th[0]).abs() <= 1e-8);
            assert!((ev.z[1] - exp_z12).abs() <= 1e-8);
            assert!((ev.z[2] - exp_z12).abs() <= 1e-8);
        }
    }
}

#[test]
fn test_tiny_hessian_saddle_eft_ir_no_overlap() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_tier2_solve::solve_tier2_saddle_ws;
    use crate::solve_with_settings;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{ActiveSetKey, EvalStatus, OutputOptions, SolveSettings};

    let h_scale = 2.0_f64.powi(-60);
    // 1) Minimal 1D tiny-Hessian SPD QP: exact regions [-1, -1/3], [-1/3, 1/3], [1/3, 1].
    let raw1 = make_raw(
        1,
        2,
        1,
        vec![h_scale],
        vec![0.0],
        vec![-1.5 * h_scale],
        vec![1.0, -1.0],
        vec![0.5, 0.5],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    // Direct unit check on `solve_tier2_saddle_ws`: must recover `g_lam = -0.5 * 2^-60` (not 0.0).
    {
        let prob1 = NormalizedProblem::from_raw(&raw1).expect("normalize 1D tiny Hessian");
        let mut ws = KktWorkspace::new(&prob1);
        let key = ActiveSetKey::from_indices(prob1.m_ineq, &[0]);
        key.write_usize_indices(&mut ws.tier1.active_idx);
        let laws = solve_tier2_saddle_ws(&prob1, 1.0, &mut ws).expect("saddle solve 1D");
        let expected_g_lam = -0.5 * h_scale;
        let expected_f_lam = 1.5 * h_scale;
        assert!(
            (laws.g_lam[0] - expected_g_lam).abs() <= 1e-14 * expected_g_lam.abs(),
            "g_lam mismatch: got {:e}, expected {:e}",
            laws.g_lam[0],
            expected_g_lam
        );
        assert!(
            (laws.f_lam[0] - expected_f_lam).abs() <= 1e-14 * expected_f_lam.abs(),
            "f_lam mismatch: got {:e}, expected {:e}",
            laws.f_lam[0],
            expected_f_lam
        );
    }
    let sol1 = solve_with_settings(
        &raw1,
        &SolveSettings {
            threads: 1,
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol1.status, SolveStatus::Solved);
    assert_eq!(sol1.n_regions, 3);
    let rep1 = empqp_verify::verify_solution(&raw1, &sol1);
    assert!(
        rep1.passed && rep1.overlap_errors == 0 && rep1.true_gaps == 0 && rep1.max_kkt_err <= 1e-9,
        "1D tiny-Hessian verify failed: {:?}",
        rep1.fail_reasons
    );
    let eval1 = empqp_online::ExplicitEvaluator::new(sol1);
    for &(th, exp_z) in &[(-0.8, -0.5), (-0.2, -0.3), (0.2, 0.3), (0.8, 0.5)] {
        let ev = eval1.evaluate(&[th]);
        assert_eq!(ev.status, EvalStatus::HitExplicit);
        assert!((ev.z[0] - exp_z).abs() <= 1e-12);
    }

    // 2) Coupled 2D tiny-Hessian SPD QP (`H = 2^-60 * [[1, 0.2], [0.2, 1]]`).
    let raw2 = make_raw(
        2,
        4,
        2,
        vec![h_scale, 0.2 * h_scale, 0.2 * h_scale, h_scale],
        vec![0.0, 0.0],
        vec![-1.5 * h_scale, 0.0, 0.0, -1.5 * h_scale],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.5, 0.5, 0.5, 0.5],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol2 = solve_with_settings(&raw2, &SolveSettings::default());
    assert_eq!(sol2.status, SolveStatus::Solved);
    let rep2 = empqp_verify::verify_solution(&raw2, &sol2);
    assert!(
        rep2.passed && rep2.overlap_errors == 0 && rep2.true_gaps == 0 && rep2.max_kkt_err <= 1e-9,
        "2D coupled tiny-Hessian verify failed: {:?}",
        rep2.fail_reasons
    );

    // 3) Coupled multiscale diagonal SPD (`diag(2^-60, 1.0)` with coupling constraint `z0 + z1 <= 10`).
    let raw3 = make_raw(
        2,
        5,
        2,
        vec![h_scale, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.5 * h_scale, 0.0, 0.0, -1.5],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, 10.0],
        vec![0.0; 10],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol3 = solve_with_settings(&raw3, &SolveSettings::default());
    assert_eq!(sol3.status, SolveStatus::Solved);
    assert_eq!(sol3.n_regions, 9);
    let rep3 = empqp_verify::verify_solution(&raw3, &sol3);
    assert!(
        rep3.passed && rep3.overlap_errors == 0 && rep3.true_gaps == 0 && rep3.max_kkt_err <= 1e-9,
        "2D coupled multiscale tiny-Hessian verify failed: {:?}",
        rep3.fail_reasons
    );
}

#[test]
fn test_psd_zero_nullspace_cost_hz_cancellation_no_gap() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Build deterministic orthonormal `Q` via Givens rotations so `A_act * N_H` has high
    // condition number (~200) while `f, F_th` lie strictly in `col(H)`.
    let mut q = [
        [1.0f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let givens: [(usize, usize, f64); 6] = [
        (0, 1, 0.73),
        (2, 3, 1.19),
        (0, 2, 0.41),
        (1, 3, 1.565), // near pi/2 -> ill-conditioned `A_act * N_H` (~200)
        (0, 3, 0.62),
        (1, 2, 0.27),
    ];
    for &(i, j, ang) in &givens {
        let (c, s) = (ang.cos(), ang.sin());
        for row in &mut q {
            let (a, b) = (row[i], row[j]);
            row[i] = c * a - s * b;
            row[j] = s * a + c * b;
        }
    }
    let eigs = [1.0f64, 2.5, 0.0, 0.0];
    let mut h = vec![0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            h[r * 4 + c] = eigs[0] * q[r][0] * q[c][0] + eigs[1] * q[r][1] * q[c][1];
        }
    }
    // `f` and `F_th` strictly in `span(q[:, 0], q[:, 1]) = col(H)`.
    let f: Vec<f64> = (0..4).map(|r| 0.4 * q[r][0] - 0.7 * q[r][1]).collect();
    let f_th: Vec<f64> = (0..4)
        .flat_map(|r| {
            [
                -1.2 * q[r][0] + 0.5 * q[r][1],
                0.6 * q[r][0] - 1.1 * q[r][1],
            ]
        })
        .collect();
    let a = vec![
        1.0, 0.0, 0.0, 0.0, // z0 <= 0.8 + ...
        0.0, 1.0, 0.0, 0.0, // z1 <= 0.8 + ...
        0.0, 0.0, 1.0, 0.0, // z2 <= 0.8 + ...
        0.0, 0.0, 0.0, 1.0, // z3 <= 0.8 + ...
        -1.0, 0.0, 0.0, 0.0, // -z0 <= 0.35 + ...
        0.0, -1.0, 0.0, 0.0, // -z1 <= 0.35 + ...
        0.0, 0.0, -1.0, 0.0, // -z2 <= 0.35 + ...
        0.0, 0.0, 0.0, -1.0, // -z3 <= 0.35 + ...
    ];
    let b = vec![0.8, 0.8, 0.8, 0.8, 0.35, 0.35, 0.35, 0.35];
    let b_th = vec![
        0.25, -0.15, -0.2, 0.3, 0.15, 0.2, -0.25, -0.1, 0.15, 0.2, 0.25, -0.15, -0.2, 0.1, 0.1,
        -0.25,
    ];
    let raw = make_raw(
        4,
        8,
        2,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mk = |threads| SolveSettings {
        threads,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let s1 = solve_with_settings(&raw, &mk(1));
    let s4 = solve_with_settings(&raw, &mk(4));
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, s4.n_regions);
    let rep = empqp_verify::verify_solution(&raw, &s1);
    assert!(
        rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.max_kkt_err <= 1e-9,
        "rotated zero-nullspace-cost PSD verify failed (gaps={}, overlap={}): {:?}",
        rep.true_gaps,
        rep.overlap_errors,
        rep.fail_reasons
    );
    let eval = empqp_online::ExplicitEvaluator::new(s1);
    for i in -4..=4 {
        for j in -4..=4 {
            let th = [i as f64 * 0.22, j as f64 * 0.22];
            let ev = eval.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit, "uncovered point {th:?}");
            // Verify minimum-L2-norm optimality on `ker(H)` via first-order condition:
            // any feasible perturbation along `N_H` must not strictly decrease `0.5 ||z||^2`.
            let n0 = [q[0][2], q[1][2], q[2][2], q[3][2]];
            let n1 = [q[0][3], q[1][3], q[2][3], q[3][3]];
            for nvec in [n0, n1] {
                let nz: f64 = (0..4).map(|k| nvec[k] * ev.z[k]).sum();
                let step = if nz > 0.0 { -1e-5 } else { 1e-5 };
                if nz.abs() > 1e-5 {
                    let mut feas = true;
                    for r in 0..8 {
                        let az: f64 = (0..4)
                            .map(|k| raw.a[r * 4 + k] * (ev.z[k] + step * nvec[k]))
                            .sum();
                        let rhs = raw.b[r] + raw.b_th[r * 2] * th[0] + raw.b_th[r * 2 + 1] * th[1];
                        if az > rhs + 1e-9 {
                            feas = false;
                            break;
                        }
                    }
                    assert!(
                        !feas,
                        "non-minimum-L2-norm law along ker(H) at th={th:?} (nz={nz:.3e})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_symmetric_octagon_mplp_irrational_seeding() {
    use crate::solve_with_settings;
    use empqp_core::types::{OutputOptions, SolveSettings};

    // 1) Regular octagon symmetric pure mpLP (`f = 0`, normal fan rays at all multiples of 45 deg).
    let raw_oct = make_raw(
        2,
        8,
        2,
        vec![0.0; 4],
        vec![0.0, 0.0],
        vec![-1.5, 0.0, 0.0, -1.5],
        vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0,
        ],
        vec![0.5, 0.5, 0.5, 0.5, 0.75, 0.75, 0.75, 0.75],
        vec![0.0; 16],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let make_s = |threads, min_norm_radius| SolveSettings {
        threads,
        min_norm_radius,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let s1 = solve_with_settings(&raw_oct, &make_s(1, 1e-6));
    let s1_tight = solve_with_settings(&raw_oct, &make_s(1, 1e-7));
    let s_mt = solve_with_settings(&raw_oct, &make_s(4, 1e-6));
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s1_tight.status, SolveStatus::Solved);
    assert_eq!(s_mt.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, 8);
    assert_eq!(s1_tight.n_regions, 8);
    assert_eq!(s_mt.n_regions, 8);
    let rep_oct = empqp_verify::verify_solution(&raw_oct, &s1);
    assert!(
        rep_oct.passed && rep_oct.true_gaps == 0 && rep_oct.overlap_errors == 0,
        "octagon symmetric mpLP verify failed: {:?}",
        rep_oct.fail_reasons
    );

    // 2) Regular dodecagon (12-gon) symmetric pure mpLP (`f = 0`, normal fan rays at multiples of 30 deg).
    let mut a12 = Vec::with_capacity(24);
    for k in 0..12 {
        let ang = (k as f64) * std::f64::consts::PI / 6.0;
        a12.push(ang.cos());
        a12.push(ang.sin());
    }
    let raw_dod = make_raw(
        2,
        12,
        2,
        vec![0.0; 4],
        vec![0.0, 0.0],
        vec![-1.5, 0.0, 0.0, -1.5],
        a12,
        vec![0.5; 12],
        vec![0.0; 24],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let s_dod = solve_with_settings(&raw_dod, &make_s(1, 1e-6));
    assert_eq!(s_dod.status, SolveStatus::Solved);
    assert_eq!(s_dod.n_regions, 12);
    let rep_dod = empqp_verify::verify_solution(&raw_dod, &s_dod);
    assert!(
        rep_dod.passed && rep_dod.true_gaps == 0 && rep_dod.overlap_errors == 0,
        "dodecagon symmetric mpLP verify failed: {:?}",
        rep_dod.fail_reasons
    );
}

#[test]
fn test_coupled_active_multiscale_saddle_no_cond_blowup() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_tier2_solve::solve_tier2_saddle_ws;
    use crate::solve_with_settings;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{ActiveSetKey, OutputOptions, SolveSettings};

    // 1) Coupled active rows (`z0 <= 0.5` and `z0 + z1 <= 0.6`) on `H = diag(2^-60, 1.0)`:
    // per-variable primal scaling would square the saddle condition number to ~2^61, while
    // connected-component uniform primal equilibration preserves `rcond ~ 0.13` and 53-bit EFT-IR.
    let h60 = 2.0_f64.powi(-60);
    let raw1 = make_raw(
        2,
        5,
        2,
        vec![h60, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.5 * h60, 0.0, 0.0, -1.5],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, 0.6],
        vec![0.0; 10],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    {
        let prob1 = NormalizedProblem::from_raw(&raw1).expect("normalize diag(2^-60, 1.0) coupled");
        let mut ws = KktWorkspace::new(&prob1);
        let key = ActiveSetKey::from_indices(prob1.m_ineq, &[0, 4]);
        key.write_usize_indices(&mut ws.tier1.active_idx);
        let laws = solve_tier2_saddle_ws(&prob1, 1.0, &mut ws)
            .expect("coupled active saddle must not turn singular");
        assert!(
            laws.diag_rcond > 1e-3,
            "coupled active saddle suffered condition blowup: rcond={:.3e}",
            laws.diag_rcond
        );
        assert!((laws.g_z_red[0] - 0.5).abs() <= 1e-13);
        assert!((laws.g_z_red[1] - 0.1).abs() <= 1e-13);
        assert!((laws.g_lam[1] + 0.1).abs() <= 1e-13);
        assert!((laws.g_lam[0] - (0.1 - 0.5 * h60)).abs() <= 1e-13);
        assert!((laws.f_lam[0] - 1.5 * h60).abs() <= 1e-13 * (1.5 * h60));
        assert!((laws.f_lam[1] + 1.5).abs() <= 1e-13);
        assert!((laws.f_lam[2] - 0.0).abs() <= 1e-13);
        assert!((laws.f_lam[3] - 1.5).abs() <= 1e-13);
    }
    let mk = |threads| SolveSettings {
        threads,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let s1 = solve_with_settings(&raw1, &mk(1));
    let s4 = solve_with_settings(&raw1, &mk(4));
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, s4.n_regions);
    let rep1 = empqp_verify::verify_solution(&raw1, &s1);
    assert!(
        rep1.passed && rep1.overlap_errors == 0 && rep1.true_gaps == 0 && rep1.max_kkt_err <= 1e-9,
        "coupled active diag(2^-60, 1.0) verify failed: {:?}",
        rep1.fail_reasons
    );

    // 2) 3D multiscale `diag(2^-44, 1.0, 2^-44)` with active coupling on `(z0, z1)` and uncoupled `z2`.
    let h44 = 2.0_f64.powi(-44);
    let raw2 = make_raw(
        3,
        7,
        3,
        vec![h44, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, h44],
        vec![0.0, 0.0, 0.0],
        vec![-1.5 * h44, 0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, -1.5 * h44],
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, 1.0, 1.0, 0.0,
        ],
        vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6],
        vec![0.0; 21],
        vec![-1.0, -1.0, -1.0],
        vec![1.0, 1.0, 1.0],
    );
    {
        let prob2 = NormalizedProblem::from_raw(&raw2).expect("normalize 3D multiscale coupled");
        let mut ws = KktWorkspace::new(&prob2);
        let key = ActiveSetKey::from_indices(prob2.m_ineq, &[0, 6]);
        key.write_usize_indices(&mut ws.tier1.active_idx);
        let laws = solve_tier2_saddle_ws(&prob2, 1.0, &mut ws).expect("3D coupled active saddle");
        assert!(
            laws.diag_rcond > 1e-3,
            "3D coupled active saddle suffered condition blowup: rcond={:.3e}",
            laws.diag_rcond
        );
        // Uncoupled `z2` component remains balanced to O(1) and achieves 14-digit primal slope.
        assert!((laws.f_z_red[2 * 3 + 2] - 1.5).abs() <= 1e-13);
    }
    let s2 = solve_with_settings(&raw2, &mk(1));
    assert_eq!(s2.status, SolveStatus::Solved);
    let rep2 = empqp_verify::verify_solution(&raw2, &s2);
    assert!(
        rep2.passed && rep2.overlap_errors == 0 && rep2.true_gaps == 0 && rep2.max_kkt_err <= 1e-9,
        "3D diag(2^-44, 1.0, 2^-44) verify failed: {:?}",
        rep2.fail_reasons
    );
}

#[test]
fn test_rotated_large_hessian_illcond_nullspace_psd_preserves_primary_dual() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Rotated `H = Q diag(1e9, 2.5e9, 0, 0) Q^T` with pure `ker(H)` O(1) linear cost and a pair
    // of rotated constraints (`a_vh_norm > 0.5`) whose `A_act * N_H` has `cond ~ 1e5` and drives
    // `||y_N|| ~ 2.5e4` (`|H||z| ~ 1e13` in raw coordinates) while true primary duals are `O(1)`.
    let mut q = [
        [1.0f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for &(i, j, ang) in &[
        (0usize, 1usize, 0.61f64),
        (2, 3, 1.07),
        (0, 2, 0.83),
        (1, 3, 0.49),
        (0, 3, 0.37),
        (1, 2, 0.71),
    ] {
        let (c, s) = (ang.cos(), ang.sin());
        for row in &mut q {
            let (a, b) = (row[i], row[j]);
            row[i] = c * a - s * b;
            row[j] = s * a + c * b;
        }
    }
    let eigs = [1.0e9_f64, 2.5e9_f64, 0.0, 0.0];
    let mut h = vec![0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            h[r * 4 + c] = eigs[0] * q[r][0] * q[c][0] + eigs[1] * q[r][1] * q[c][1];
        }
    }

    let alpha = 1.0e-5_f64;
    let (ca, sa) = (alpha.cos(), alpha.sin());
    // Rows 0, 1: rotated constraints touching both `V_H` (`0.6`) and `N_H` (`0.8`) with `cond(A_act N_H) ~ 2e5`.
    // Exact duals when `[0, 1]` are active: `lam_0(th) = 1.0 + 2.0 * th_0`, `lam_1(th) = 1.0 + 2.0 * th_1`.
    let mut a = Vec::with_capacity(10 * 4);
    let push_comb = |buf: &mut Vec<f64>, c0: f64, c1: f64, c2: f64, c3: f64| {
        for r in 0..4 {
            buf.push(c0 * q[r][0] + c1 * q[r][1] + c2 * q[r][2] + c3 * q[r][3]);
        }
    };
    push_comb(&mut a, 0.6, 0.0, 0.8, 0.0); // row 0: a0^T z <= 1.0
    push_comb(&mut a, 0.0, 0.6, 0.8 * ca, 0.8 * sa); // row 1: a1^T z <= 1.2 (forces q3^T z ~ 2.5e4)
    push_comb(&mut a, 0.0, 0.0, -1.0, 0.0); // -q2^T z <= 5.0
    push_comb(&mut a, 0.0, 0.0, 0.0, -1.0); // -q3^T z <= 5.0e4
    push_comb(&mut a, 0.0, 0.0, 1.0, 0.0); //  q2^T z <= 5.0
    push_comb(&mut a, 0.0, 0.0, 0.0, 1.0); //  q3^T z <= 5.0e4
    push_comb(&mut a, 1.0, 0.0, 0.0, 0.0); //  q0^T z <= 5.0
    push_comb(&mut a, -1.0, 0.0, 0.0, 0.0); // -q0^T z <= 5.0
    push_comb(&mut a, 0.0, 1.0, 0.0, 0.0); //  q1^T z <= 5.0
    push_comb(&mut a, 0.0, -1.0, 0.0, 0.0); // -q1^T z <= 5.0
    let b = vec![1.0, 1.2, 5.0, 5.0e4, 5.0, 5.0e4, 5.0, 5.0, 5.0, 5.0];

    // Pure `ker(H)` linear cost: `N_H^T (f + F_th th) = -lam_0(th) * [0.8, 0] - lam_1(th) * [0.8*ca, 0.8*sa]`.
    let f: Vec<f64> = (0..4)
        .map(|r| -(0.8 + 0.8 * ca) * q[r][2] - (0.8 * sa) * q[r][3])
        .collect();
    let f_th: Vec<f64> = (0..4)
        .flat_map(|r| [-1.6 * q[r][2], -(1.6 * ca) * q[r][2] - (1.6 * sa) * q[r][3]])
        .collect();

    let raw = make_raw(
        4,
        10,
        2,
        h,
        f,
        f_th,
        a,
        b,
        vec![0.0; 20],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mk = |threads| SolveSettings {
        threads,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };
    let s1 = solve_with_settings(&raw, &mk(1));
    let s4 = solve_with_settings(&raw, &mk(4));
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, s4.n_regions);
    assert!(
        s1.n_regions >= 4,
        "expected >= 4 regions separating O(1) primary dual boundaries, got {}",
        s1.n_regions
    );
    let rep = empqp_verify::verify_solution(&raw, &s1);
    assert!(
        rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.max_kkt_err <= 1e-8,
        "rotated large-H ill-conditioned nullspace PSD verify failed: {:?}",
        rep.fail_reasons
    );
    // At `th = [0.5, 0.5]`, `lam_0 = 2.0 > 0` and `lam_1 = 2.0 > 0`: rows 0 & 1 must both be tight
    // (`q3^T z ~ 2.5e4`), whereas at `th = [-0.8, 0.5]`, `lam_0 < 0` so row 0 must drop and objective
    // must strictly improve relative to keeping row 0 active.
    let eval = empqp_online::ExplicitEvaluator::new(s1);
    let ev_pos = eval.evaluate(&[0.5, 0.5]);
    assert_eq!(ev_pos.status, EvalStatus::HitExplicit);
    let a0_z: f64 = (0..4).map(|k| raw.a[k] * ev_pos.z[k]).sum();
    let a1_z: f64 = (0..4).map(|k| raw.a[4 + k] * ev_pos.z[k]).sum();
    assert!(
        (a0_z - 1.0).abs() <= 1e-7,
        "row 0 not tight at [0.5, 0.5]: {a0_z}"
    );
    assert!(
        (a1_z - 1.2).abs() <= 1e-7,
        "row 1 not tight at [0.5, 0.5]: {a1_z}"
    );

    let ev_neg = eval.evaluate(&[-0.8, 0.5]);
    assert_eq!(ev_neg.status, EvalStatus::HitExplicit);
    let a0_z_neg: f64 = (0..4).map(|k| raw.a[k] * ev_neg.z[k]).sum();
    assert!(
        a0_z_neg < 0.9,
        "row 0 primary dual boundary was swallowed at [-0.8, 0.5]: a0^T z = {a0_z_neg}"
    );
}

#[test]
fn test_weakly_active_zero_dual_multiscale_no_spurious_facet() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, OutputOptions, SolveSettings};

    // Multiscale `H = diag(1e-8, 1.0)` where `z0 <= 0` is weakly active with identically zero
    // true dual (`z0 == 0`, `f0 = 0`, `F_th[0, :] = 0`, tiny `1e-16` perturbation in `a_0`),
    // ensuring local dual scaling never collapses to noise level and emits a fake cutting plane.
    for &eps_c in &[0.0f64, 1.0e-16_f64, -1.0e-16_f64] {
        let raw = make_raw(
            2,
            5,
            2,
            vec![1.0e-8, 0.0, 0.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0, 0.0, -1.5],
            vec![1.0, eps_c, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
            vec![0.0, 0.5, 0.5, 0.5, 1.0],
            vec![0.0; 10],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let sol = solve_with_settings(
            &raw,
            &SolveSettings {
                threads: 1,
                output: OutputOptions {
                    compute_duals: true,
                    ..OutputOptions::default()
                },
                ..SolveSettings::default()
            },
        );
        assert_eq!(sol.status, SolveStatus::Solved);
        let rep = empqp_verify::verify_solution(&raw, &sol);
        assert!(
            rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.max_kkt_err <= 1e-9,
            "weakly active zero-dual multiscale (eps={eps_c:e}) verify failed: {:?}",
            rep.fail_reasons
        );
        let eval = empqp_online::ExplicitEvaluator::new(sol);
        for i in -4..=4 {
            for j in -4..=4 {
                let th = [i as f64 * 0.24, j as f64 * 0.24];
                let ev = eval.evaluate(&th);
                assert_eq!(ev.status, EvalStatus::HitExplicit, "uncovered point {th:?}");
                assert!(ev.z[0].abs() <= 1e-8);
                let exp_z1 = (1.5 * th[1]).clamp(-0.5, 0.5);
                assert!((ev.z[1] - exp_z1).abs() <= 1e-8);
            }
        }
    }
}

#[test]
fn test_diamond_and_highdim_crosspolytope_symmetric_mplp_seeding() {
    use crate::solve_with_settings;
    use empqp_core::types::{OutputOptions, SolveSettings};

    let oct_a = vec![
        1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0,
    ];
    let oct_b = vec![0.5, 0.5, 0.5, 0.5, 0.75, 0.75, 0.75, 0.75];
    let settings = SolveSettings {
        threads: 1,
        output: OutputOptions {
            compute_duals: true,
            ..OutputOptions::default()
        },
        ..SolveSettings::default()
    };

    // 1) 2D diamond parameter domain `|th0| + |th1| <= 0.30` on symmetric octagon pure mpLP.
    let mut raw_dia = make_raw(
        2,
        8,
        2,
        vec![0.0; 4],
        vec![0.0, 0.0],
        vec![-1.5, 0.0, 0.0, -1.5],
        oct_a.clone(),
        oct_b.clone(),
        vec![0.0; 16],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_dia.k_th = 4;
    raw_dia.ath = vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0];
    raw_dia.bth = vec![0.30, 0.30, 0.30, 0.30];
    let s_dia = solve_with_settings(&raw_dia, &settings);
    assert_eq!(s_dia.status, SolveStatus::Solved);
    assert_eq!(s_dia.n_regions, 8);
    let rep_dia = empqp_verify::verify_solution(&raw_dia, &s_dia);
    assert!(
        rep_dia.passed && rep_dia.true_gaps == 0 && rep_dia.overlap_errors == 0,
        "diamond symmetric mpLP verify failed: {:?}",
        rep_dia.fail_reasons
    );

    // 2) 8D cross-polytope domain `sum_{j=0}^7 |th_j| <= 0.40` (inscribed L2 radius `0.40 / sqrt(8)`)
    // with symmetric octagon cost where all axis and alternating-diagonal probes land on 1D rays.
    let p8 = 8usize;
    let mut f_th8 = vec![0.0f64; 2 * p8];
    for j in 0..p8 {
        if j % 2 == 0 {
            f_th8[j] = -1.5;
        } else {
            f_th8[p8 + j] = -1.5;
        }
    }
    let mut raw_cp8 = make_raw(
        2,
        8,
        p8,
        vec![0.0; 4],
        vec![0.0, 0.0],
        f_th8,
        oct_a,
        oct_b,
        vec![0.0; 8 * p8],
        vec![-1.0; p8],
        vec![1.0; p8],
    );
    let k_cp = 1usize << p8;
    let mut a_th8 = Vec::with_capacity(k_cp * p8);
    for mask in 0..k_cp {
        for j in 0..p8 {
            a_th8.push(if ((mask >> j) & 1) == 0 { 1.0 } else { -1.0 });
        }
    }
    raw_cp8.k_th = k_cp;
    raw_cp8.ath = a_th8;
    raw_cp8.bth = vec![0.40; k_cp];
    let s_cp8 = solve_with_settings(&raw_cp8, &settings);
    assert_eq!(s_cp8.status, SolveStatus::Solved);
    assert_eq!(s_cp8.n_regions, 8);
    let rep_cp8 = empqp_verify::verify_solution(&raw_cp8, &s_cp8);
    assert!(
        rep_cp8.passed && rep_cp8.true_gaps == 0 && rep_cp8.overlap_errors == 0,
        "8D cross-polytope symmetric mpLP verify failed: {:?}",
        rep_cp8.fail_reasons
    );

    // 3) Joint-feasibility diamond (`k_th == 0`, `|th0| + |th1| <= 0.30` induced strictly by
    // auxiliary primal variable constraints `+/- z2 <= 0.30 +/- th0 +/- th1`).
    let mut a_jd = Vec::with_capacity(16 * 3);
    let mut b_jd = Vec::with_capacity(16);
    let mut s_jd = Vec::with_capacity(16 * 2);
    let oct_rows: [([f64; 2], f64); 8] = [
        ([1.0, 0.0], 0.5),
        ([-1.0, 0.0], 0.5),
        ([0.0, 1.0], 0.5),
        ([0.0, -1.0], 0.5),
        ([1.0, 1.0], 0.75),
        ([1.0, -1.0], 0.75),
        ([-1.0, 1.0], 0.75),
        ([-1.0, -1.0], 0.75),
    ];
    for &(r2, bv) in &oct_rows {
        a_jd.extend_from_slice(&[r2[0], r2[1], 0.0]);
        b_jd.push(bv);
        s_jd.extend_from_slice(&[0.0, 0.0]);
    }
    for &(s0, s1) in &[(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        for &sz in &[1.0, -1.0] {
            a_jd.extend_from_slice(&[0.0, 0.0, sz]);
            b_jd.push(0.30);
            s_jd.extend_from_slice(&[s0, s1]);
        }
    }
    let raw_jd = make_raw(
        3,
        16,
        2,
        vec![0.0; 9],
        vec![0.0, 0.0, 0.0],
        vec![-1.5, 0.0, 0.0, -1.5, 0.0, 0.0],
        a_jd,
        b_jd,
        s_jd,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let s_jd_sol = solve_with_settings(&raw_jd, &settings);
    assert_eq!(s_jd_sol.status, SolveStatus::Solved);
    assert_eq!(s_jd_sol.n_regions, 8);
    let rep_jd = empqp_verify::verify_solution(&raw_jd, &s_jd_sol);
    assert!(
        rep_jd.passed && rep_jd.true_gaps == 0 && rep_jd.overlap_errors == 0,
        "joint-feasibility diamond symmetric mpLP verify failed: {:?}",
        rep_jd.fail_reasons
    );
}

#[test]
fn test_coupled_zero_rhs_extreme_multiscale_saddle_eft_ir() {
    use crate::kkt::KktWorkspace;
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;
    // Coupled active constraints `z0 <= 0.5, z0 + z1 <= 0.5` on `H = diag(2^-60, 2^44)` produce a
    // connected-component scaled block `H_tilde_00 = 2^-104` with exact zero RHS on row 0 in the
    // constant column. Componentwise EFT-IR must still trigger on row 0 and recover exact `g_lam[0]`.
    let h0 = (-60.0_f64).exp2();
    let h1 = (44.0_f64).exp2();
    let raw = make_raw(
        2,
        5,
        2,
        vec![h0, 0.0, 0.0, h1],
        vec![0.0, 0.0],
        vec![-1.5 * h0, 0.0, 0.0, -1.5 * h1],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, 0.5],
        vec![0.0; 10],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("from_raw");
    let mut ws = KktWorkspace::new(&prob);
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(&[0, 4]);
    let laws = crate::kkt_tier2_solve::solve_tier2_saddle_ws(&prob, 1.0, &mut ws)
        .expect("coupled zero-RHS extreme multiscale saddle solve");
    assert!(
        (laws.g_lam[0] + 0.5 * h0).abs() <= 1e-12 * h0,
        "expected exact g_lam[0] = -0.5 * 2^-60, got {:.3e}",
        laws.g_lam[0]
    );
    assert!(laws.used_eft_ir);

    let settings = SolveSettings::with_min_radius(1e-6);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.overlap_errors == 0 && rep.true_gaps == 0,
        "coupled diag(2^-60, 2^44) verify failed: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_tight_mem_count_sink_decomp_no_livelock() {
    use crate::engine::solve_with_sink;
    use crate::sinks::CountOnlySink;
    use empqp_core::types::SolveSettings;

    // Build a coupled 5D rotated PSD-QP whose full count exceeds 500 regions so tight `--max-mem`
    // in the fixed-overhead dead band exercises automatic count-sink domain decomposition.
    let (n, p) = (6usize, 4usize);
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for &(i, j, ang) in &[
        (0usize, 1usize, 0.63_f64),
        (2, 3, 1.11),
        (4, 5, 0.77),
        (0, 4, 0.48),
        (1, 5, 0.92),
        (2, 5, 0.35),
    ] {
        let (c, s) = (ang.cos(), ang.sin());
        for r in 0..n {
            let qi = q[r * n + i];
            let qj = q[r * n + j];
            q[r * n + i] = c * qi - s * qj;
            q[r * n + j] = s * qi + c * qj;
        }
    }
    let eigs = [1.0, 2.2, 3.5, 1.7, 0.0, 0.0];
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for l in 0..n {
                s += q[i * n + l] * eigs[l] * q[j * n + l];
            }
            h[i * n + j] = s;
        }
    }
    let m = 2 * n + 6;
    let mut a = vec![0.0f64; m * n];
    let mut b = vec![0.0f64; m];
    let mut b_th = vec![0.0f64; m * p];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i] = 0.7;
        b[2 * i + 1] = 0.6;
        b_th[(2 * i) * p + (i % p)] = 0.35;
        b_th[(2 * i + 1) * p + ((i + 1) % p)] = -0.30;
    }
    for r in 0..6 {
        let row_idx = 2 * n + r;
        for j in 0..n {
            a[row_idx * n + j] = ((r * 3 + j + 1) as f64 * 0.71).sin();
        }
        b[row_idx] = 0.85;
        b_th[row_idx * p + (r % p)] = 0.25;
        b_th[row_idx * p + ((r + 2) % p)] = -0.20;
    }
    let mut f = vec![0.0f64; n];
    let mut f_th = vec![0.0f64; n * p];
    for i in 0..n {
        f[i] = ((i + 1) as f64 * 0.53).cos() * 0.4;
        for t in 0..p {
            f_th[i * p + t] = ((i * p + t + 1) as f64 * 0.89).sin() * 0.9;
        }
    }
    let raw = make_raw(n, m, p, h, f, f_th, a, b, b_th, vec![-1.0; p], vec![1.0; p]);

    for &threads in &[1usize, 4usize] {
        for &mem_cap in &[64 * 1024usize, 256 * 1024usize] {
            let mut settings = SolveSettings::with_min_radius(1e-6);
            settings.threads = threads;
            settings.limits.max_memory_bytes = Some(mem_cap);
            settings.limits.max_time_secs = Some(3.0);
            let t0 = std::time::Instant::now();
            let mut sink = CountOnlySink::new();
            let (st, _, _) = solve_with_sink(&raw, &settings, &mut sink);
            let dt = t0.elapsed().as_secs_f64();
            assert!(
                matches!(st, SolveStatus::MemoryLimitReached | SolveStatus::Solved),
                "tight count-sink max_mem={mem_cap} threads={threads} must exit cleanly (got {st:?} in {dt:.3}s)"
            );
            assert!(
                dt < 1.5,
                "tight count-sink max_mem={mem_cap} threads={threads} took too long ({dt:.3}s, status={st:?})"
            );
        }
    }
}

#[test]
fn test_oblique_multiscale_spd_h_energy_dual_scale() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;
    let settings = SolveSettings::with_min_radius(1e-6);

    // 1a) Extreme diagonal multiscale `H = diag(2^-75, 2^33)` with oblique `10^15` row-scaled
    //     constraints (`0.8e12, 0.6e12` and `0.5e-3, -0.9e-3`), plus eccentric-box variant.
    let h0 = (-75.0_f64).exp2();
    let h1 = (33.0_f64).exp2();
    let sc_big = 1e12_f64;
    let sc_sm = 1e-3_f64;
    let f_th = vec![
        -1.2 * h0,
        0.4 * h0,
        -0.3 * h0,
        0.2 * h1,
        -1.3 * h1,
        0.5 * h1,
    ];
    let a_obl = vec![
        1.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -1.0,
        0.8 * sc_big,
        0.6 * sc_big,
        0.5 * sc_sm,
        -0.9 * sc_sm,
    ];
    let b_obl = vec![0.5, 0.5, 0.5, 0.5, 0.45 * sc_big, 0.40 * sc_sm];
    let raw_diag_obl = make_raw(
        2,
        6,
        3,
        vec![h0, 0.0, 0.0, h1],
        vec![0.0, 0.0],
        f_th.clone(),
        a_obl.clone(),
        b_obl.clone(),
        vec![0.0; 18],
        vec![-1.0, -1.0, -1.0],
        vec![1.0, 1.0, 1.0],
    );
    let sol1 = solve_with_settings(&raw_diag_obl, &settings);
    assert_eq!(sol1.status, SolveStatus::Solved);
    let rep1 = empqp_verify::verify_solution(&raw_diag_obl, &sol1);
    assert!(
        rep1.passed && rep1.overlap_errors == 0 && rep1.true_gaps == 0,
        "extreme oblique diagonal multiscale verify failed: {:?}",
        rep1.fail_reasons
    );

    // 1b) Eccentric parameter box (`[-70933, -13377, -71449]`) with `10^12` oblique row scaling
    //     (`1e12` vs `1.0`, within f64 exported-law KKT contract).
    let c_th = [-70933.0_f64, -13377.0, -71449.0];
    let f_orig_ecc = vec![
        -(f_th[0] * c_th[0] + f_th[1] * c_th[1] + f_th[2] * c_th[2]),
        -(f_th[3] * c_th[0] + f_th[4] * c_th[1] + f_th[5] * c_th[2]),
    ];
    let raw_diag_obl_ecc = make_raw(
        2,
        6,
        3,
        vec![h0, 0.0, 0.0, h1],
        f_orig_ecc,
        f_th,
        vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.8e12, 0.6e12, 0.5, -0.9,
        ],
        vec![0.5, 0.5, 0.5, 0.5, 0.45e12, 0.40],
        vec![0.0; 18],
        vec![c_th[0] - 1.0, c_th[1] - 1.0, c_th[2] - 1.0],
        vec![c_th[0] + 1.0, c_th[1] + 1.0, c_th[2] + 1.0],
    );
    let sol1b = solve_with_settings(&raw_diag_obl_ecc, &settings);
    assert_eq!(sol1b.status, SolveStatus::Solved);
    let rep1b = empqp_verify::verify_solution(&raw_diag_obl_ecc, &sol1b);
    assert!(
        rep1b.passed && rep1b.overlap_errors == 0 && rep1b.true_gaps == 0,
        "eccentric oblique diagonal multiscale verify failed: {:?}",
        rep1b.fail_reasons
    );

    // 2) Soft-mode-only linear cost (`f_1 = F_th_1 = 0`) with oblique constraint on `diag(2^-60, 2^30)`.
    let hs0 = (-60.0_f64).exp2();
    let hs1 = (30.0_f64).exp2();
    let raw_soft_only = make_raw(
        2,
        5,
        2,
        vec![hs0, 0.0, 0.0, hs1],
        vec![0.0, 0.0],
        vec![-1.5 * hs0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.7, 0.7],
        vec![0.5, 0.5, 0.5, 0.5, 0.45],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, -0.3, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol2 = solve_with_settings(&raw_soft_only, &settings);
    assert_eq!(sol2.status, SolveStatus::Solved);
    let rep2 = empqp_verify::verify_solution(&raw_soft_only, &sol2);
    assert!(
        rep2.passed && rep2.overlap_errors == 0 && rep2.true_gaps == 0,
        "soft-only oblique multiscale verify failed: {:?}",
        rep2.fail_reasons
    );

    // 3) Rotated multiscale SPD `H = Q diag(1e-11, 1.0) Q^T` with oblique active constraints.
    let ang = 0.67_f64;
    let (c, s) = (ang.cos(), ang.sin());
    let l0 = 1e-11_f64;
    let l1 = 1.0_f64;
    let h_rot = vec![
        c * c * l0 + s * s * l1,
        c * s * (l0 - l1),
        c * s * (l0 - l1),
        s * s * l0 + c * c * l1,
    ];
    let raw_rot = make_raw(
        2,
        5,
        2,
        h_rot,
        vec![0.0, 0.0],
        vec![-1.5 * c * l0, 1.5 * s * l1, -1.5 * s * l0, -1.5 * c * l1],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.8, 0.6],
        vec![0.5, 0.5, 0.5, 0.5, 0.55],
        vec![0.0; 10],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol3 = solve_with_settings(&raw_rot, &settings);
    assert_eq!(sol3.status, SolveStatus::Solved);
    let rep3 = empqp_verify::verify_solution(&raw_rot, &sol3);
    assert!(
        rep3.passed && rep3.overlap_errors == 0 && rep3.true_gaps == 0,
        "rotated multiscale oblique verify failed: {:?}",
        rep3.fail_reasons
    );
}

#[test]
fn test_psd_eccentric_and_micro_broken_nullspace_cost_consistency() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;
    let settings = SolveSettings::with_min_radius(1e-6);

    // 1) Well-conditioned rotated PSD (`n=6, rank=4, cond~1366`) with pure `col(H)` linear cost on
    //    an eccentric parameter box (`|c| ~ 6000`) whose raw `f + F_th c` cancellation leaves
    //    `O(1e-11)` floating-point noise in `N_H^T f_red`. Must classify consistently as zero
    //    nullspace cost across all regions (0 overlap, 0 gap, exact min-norm).
    let (n, p) = (6usize, 3usize);
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for &(i, j, ang) in &[
        (0usize, 1usize, 0.71_f64),
        (2, 3, 1.13),
        (4, 5, 0.59),
        (0, 4, 0.43),
        (1, 5, 0.87),
        (2, 4, 0.31),
        (3, 5, 0.67),
    ] {
        let (c, s) = (ang.cos(), ang.sin());
        for r in 0..n {
            let qi = q[r * n + i];
            let qj = q[r * n + j];
            q[r * n + i] = c * qi - s * qj;
            q[r * n + j] = s * qi + c * qj;
        }
    }
    let eigs = [66.26, 0.407, 0.137, 0.0485, 0.0, 0.0];
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for l in 0..n {
                acc += q[i * n + l] * eigs[l] * q[j * n + l];
            }
            h[i * n + j] = acc;
        }
    }
    let c_th = [6123.5_f64, -5841.25, 4912.75];
    let mut f_th = vec![0.0f64; n * p];
    let mut f_norm_target = vec![0.0f64; n];
    for l in 0..4 {
        let w0 = (l as f64 + 1.0) * 3.5;
        for i in 0..n {
            f_norm_target[i] += w0 * q[i * n + l];
            for t in 0..p {
                let wt = ((l * p + t + 1) as f64 * 0.91).sin() * 25.0;
                f_th[i * p + t] += wt * q[i * n + l];
            }
        }
    }
    let mut f_orig = vec![0.0f64; n];
    for i in 0..n {
        let mut shift = 0.0;
        for t in 0..p {
            shift += f_th[i * p + t] * c_th[t];
        }
        f_orig[i] = f_norm_target[i] - shift;
    }
    let m = 2 * n;
    let mut a = vec![0.0f64; m * n];
    let mut b = vec![0.0f64; m];
    let mut b_th = vec![0.0f64; m * p];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
        let s0 = 0.18 * ((i + 1) as f64 * 0.7).sin();
        let s1 = 0.15 * ((i + 2) as f64 * 0.9).cos();
        b_th[(2 * i) * p + (i % p)] = s0;
        b_th[(2 * i + 1) * p + ((i + 1) % p)] = s1;
        b[2 * i] = 0.8 - s0 * c_th[i % p];
        b[2 * i + 1] = 0.6 - s1 * c_th[(i + 1) % p];
    }
    let raw_ecc = make_raw(
        n,
        m,
        p,
        h,
        f_orig,
        f_th,
        a,
        b,
        b_th,
        vec![c_th[0] - 1.0, c_th[1] - 1.0, c_th[2] - 1.0],
        vec![c_th[0] + 1.0, c_th[1] + 1.0, c_th[2] + 1.0],
    );
    let sol_ecc = solve_with_settings(&raw_ecc, &settings);
    assert_eq!(sol_ecc.status, SolveStatus::Solved);
    let rep_ecc = empqp_verify::verify_solution(&raw_ecc, &sol_ecc);
    assert!(
        rep_ecc.passed && rep_ecc.overlap_errors == 0 && rep_ecc.true_gaps == 0,
        "eccentric rotated PSD nullspace consistency verify failed: {:?}",
        rep_ecc.fail_reasons
    );

    // 2) Symmetric rotated PSD (`n=4, eigs=[2, 2, 0, 0], ||F_th||=1.4`) with `1e-13` perturbation
    //    injected in `f[0]`. Must seed and solve cleanly instead of contradicting Phase-1 / Phase-2.
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let h_sym = vec![
        1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
    ];
    let f_brk = vec![1e-13, 0.0, 0.0, 0.0];
    let f_th_sym = vec![
        -1.4 * inv_s2,
        0.0,
        0.0,
        -1.4 * inv_s2,
        -1.4 * inv_s2,
        0.0,
        0.0,
        -1.4 * inv_s2,
    ];
    let mut a_d6 = Vec::with_capacity(20 * 4);
    let mut b_d6 = Vec::with_capacity(20);
    for i in 0..4 {
        let mut rp = [0.0; 4];
        let mut rn = [0.0; 4];
        rp[i] = 1.0;
        rn[i] = -1.0;
        a_d6.extend_from_slice(&rp);
        b_d6.push(0.6);
        a_d6.extend_from_slice(&rn);
        b_d6.push(0.6);
    }
    for k in 0..6 {
        let ang = (k as f64) * std::f64::consts::PI / 3.0;
        let (ca, sa) = (ang.cos(), ang.sin());
        a_d6.extend_from_slice(&[ca, sa, 0.0, 0.0]);
        b_d6.push(0.55);
        a_d6.extend_from_slice(&[0.0, 0.0, ca, sa]);
        b_d6.push(0.55);
    }
    let raw_brk = make_raw(
        4,
        20,
        2,
        h_sym,
        f_brk,
        f_th_sym,
        a_d6,
        b_d6,
        vec![0.0; 40],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol_brk = solve_with_settings(&raw_brk, &settings);
    assert_eq!(sol_brk.status, SolveStatus::Solved);
    let rep_brk = empqp_verify::verify_solution(&raw_brk, &sol_brk);
    assert!(
        rep_brk.passed && rep_brk.overlap_errors == 0 && rep_brk.true_gaps == 0,
        "micro-broken symmetric PSD verify failed: {:?}",
        rep_brk.fail_reasons
    );
}

#[test]
fn test_eq_eliminated_psd_to_mplp_projection_noise_cleanup() {
    use crate::solve_with_settings;
    use empqp_core::types::{ProblemClass, SolveSettings};
    let settings = SolveSettings::with_min_radius(1e-6);

    // 1) Rotated rank-1 PSD (`n=3`, `||H|| ~ 11`) with 1 equality fixing `u^T z = b_eq + s_eq theta`
    //    so `Q_2^T H Q_2 == 0` and `Q_2^T (H z_0 + f) == 0` up to O(1e-15) Householder noise.
    let u = [1.9_f64, -2.3, 1.4];
    let mut h = vec![0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            h[i * 3 + j] = u[i] * u[j];
        }
    }
    let f = vec![0.7 * u[0], 0.7 * u[1], 0.7 * u[2]];
    let f_th = vec![
        -0.9 * u[0],
        0.5 * u[0],
        -0.9 * u[1],
        0.5 * u[1],
        -0.9 * u[2],
        0.5 * u[2],
    ];
    let mut a = vec![
        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
    ];
    a.extend_from_slice(&u);
    let b = vec![0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.15];
    let b_th = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, -0.20,
    ];
    let mut raw_lp = make_raw(
        3,
        7,
        2,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_lp.n_eq = 1;
    raw_lp.eq = vec![6];
    let prob_lp = NormalizedProblem::from_raw(&raw_lp).expect("from_raw");
    assert_eq!(prob_lp.class, ProblemClass::LinearProgram);
    let sol_lp = solve_with_settings(&raw_lp, &settings);
    assert_eq!(sol_lp.status, SolveStatus::Solved);
    let rep_lp = empqp_verify::verify_solution(&raw_lp, &sol_lp);
    assert!(
        rep_lp.passed && rep_lp.overlap_errors == 0 && rep_lp.true_gaps == 0,
        "equality-reduced PSD->mpLP verify failed: {:?}",
        rep_lp.fail_reasons
    );

    // 2) Rotated rank-1 PSD (`n=4`) with 1 equality oblique to `u` leaving `n_red=3` with rank-1
    //    reduced PSD + potential tiny positive O(1e-17) projection eigenvalues -> must classify as
    //    `PositiveSemidefiniteQp` and solve cleanly.
    let u4 = [1.3_f64, -1.7, 0.9, 1.1];
    let mut h4 = vec![0.0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            h4[i * 4 + j] = u4[i] * u4[j];
        }
    }
    let f4 = vec![0.3 * u4[0], 0.3 * u4[1], 0.3 * u4[2], 0.3 * u4[3]];
    let f_th4 = vec![
        -0.8 * u4[0],
        0.4 * u4[0],
        -0.8 * u4[1],
        0.4 * u4[1],
        -0.8 * u4[2],
        0.4 * u4[2],
        -0.8 * u4[3],
        0.4 * u4[3],
    ];
    let mut a4 = vec![
        1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
    ];
    a4.extend_from_slice(&[0.5, 0.7, -0.3, 0.4]);
    let mut b4 = vec![0.7; 8];
    b4.push(0.1);
    let mut b_th4 = vec![0.0; 16];
    b_th4.extend_from_slice(&[0.2, -0.15]);
    let mut raw_psd = make_raw(
        4,
        9,
        2,
        h4,
        f4,
        f_th4,
        a4,
        b4,
        b_th4,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_psd.n_eq = 1;
    raw_psd.eq = vec![8];
    let prob_psd = NormalizedProblem::from_raw(&raw_psd).expect("from_raw");
    assert_eq!(prob_psd.class, ProblemClass::PositiveSemidefiniteQp);
    let sol_psd = solve_with_settings(&raw_psd, &settings);
    assert_eq!(sol_psd.status, SolveStatus::Solved);
    let rep_psd = empqp_verify::verify_solution(&raw_psd, &sol_psd);
    assert!(
        rep_psd.passed && rep_psd.overlap_errors == 0 && rep_psd.true_gaps == 0,
        "equality-reduced rank-1 PSD verify failed: {:?}",
        rep_psd.fail_reasons
    );

    // 3) Axis-aligned guard: `H = diag(1.0, 1e-16)` with `z0 == 0` must remain `StrictConvexQp`.
    let mut raw_guard = make_raw(
        2,
        3,
        1,
        vec![1.0, 0.0, 0.0, 1e-16],
        vec![0.0, 0.0],
        vec![0.0, -1.5e-16],
        vec![0.0, 1.0, 0.0, -1.0, 1.0, 0.0],
        vec![0.5, 0.5, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    raw_guard.n_eq = 1;
    raw_guard.eq = vec![2];
    let prob_guard = NormalizedProblem::from_raw(&raw_guard).expect("from_raw");
    assert_eq!(prob_guard.class, ProblemClass::StrictConvexQp);
}

#[test]
fn test_eccentric_high_aspect_box_exported_law_kkt_gate() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;
    let settings = SolveSettings::with_min_radius(1e-6);

    // 1) High-aspect (1e7) + eccentric parameter box PSD-QP: every region accepted as `Solved`
    //    must satisfy exported original-coordinate `eval_primal` KKT `<= 1e-9` (never fake Solved).
    let (c0, c1) = (3553.0_f64, -2147.0_f64);
    let (s0, s1) = (1.0_f64, 1e-7_f64);
    let f_th = vec![-1.2, 0.7 / s1, 0.0, 0.0, 0.0, 0.0];
    let f_orig = vec![-(f_th[0] * c0 + f_th[1] * c1), 0.0, 0.0];
    let raw_psd = make_raw(
        3,
        6,
        2,
        vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        f_orig,
        f_th,
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        vec![
            0.6 - 0.15 * c0,
            0.6 + 0.15 * c0,
            0.5 - (0.2 / s1) * c1,
            0.5 + (0.2 / s1) * c1,
            0.7,
            0.7,
        ],
        vec![
            0.15,
            0.0,
            -0.15,
            0.0,
            0.0,
            0.2 / s1,
            0.0,
            -0.2 / s1,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        vec![c0 - s0, c1 - s1],
        vec![c0 + s0, c1 + s1],
    );
    let sol_psd = solve_with_settings(&raw_psd, &settings);
    if sol_psd.status == SolveStatus::Solved {
        let rep = empqp_verify::verify_solution(&raw_psd, &sol_psd);
        assert!(
            rep.passed && rep.max_kkt_err <= 1e-9,
            "high-aspect eccentric PSD returned Solved but failed verify: {:?}",
            rep.fail_reasons
        );
    } else {
        assert!(matches!(sol_psd.status, SolveStatus::NumericalError { .. }));
    }

    // 2) Highly eccentric (`offset = 3.39e5`) StrictQP with equality (`n_eq = 1`): must either
    //    pass verify with `max_kkt_err <= 1e-9` or fail closed with `NumericalError`.
    let (ce0, ce1) = (3.39e5_f64, -2.71e5_f64);
    let mut raw_eq = make_raw(
        3,
        7,
        2,
        vec![3.0, 0.5, -0.2, 0.5, 2.5, 0.3, -0.2, 0.3, 4.0],
        vec![
            -(250.0 * ce0 - 180.0 * ce1),
            -(-140.0 * ce0 + 210.0 * ce1),
            -(95.0 * ce0 + 165.0 * ce1),
        ],
        vec![250.0, -180.0, -140.0, 210.0, 95.0, 165.0],
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, 1.0, 1.0, 1.0,
        ],
        vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.1 - (0.2 * ce0 - 0.15 * ce1)],
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, -0.15,
        ],
        vec![ce0 - 1e-3, ce1 - 1e-3],
        vec![ce0 + 1e-3, ce1 + 1e-3],
    );
    raw_eq.n_eq = 1;
    raw_eq.eq = vec![6];
    let sol_eq = solve_with_settings(&raw_eq, &settings);
    if sol_eq.status == SolveStatus::Solved {
        let rep = empqp_verify::verify_solution(&raw_eq, &sol_eq);
        assert!(
            rep.passed && rep.max_kkt_err <= 1e-9,
            "eccentric StrictQP+eq returned Solved but failed verify: {:?}",
            rep.fail_reasons
        );
    } else {
        assert!(matches!(sol_eq.status, SolveStatus::NumericalError { .. }));
    }
}

#[test]
fn test_high_cond_eccentric_corner_dd_and_hrep_radius_consistency() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;
    let settings = SolveSettings::with_min_radius(1e-6);

    // High-condition-number rotated SPD (`n=4, cond(H) ~ 5e10`) on eccentric box where an
    // unconstrained region with `~5e-10` KKT residual would otherwise suffer `~1e-6` primal drift
    // and open corner gaps unless upgraded via 106-bit DD.
    let (n, p) = (4usize, 3usize);
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for &(i, j, ang) in &[
        (0usize, 1usize, 0.57_f64),
        (2, 3, 1.09),
        (0, 2, 0.81),
        (1, 3, 0.44),
        (0, 3, 0.29),
    ] {
        let (c, s) = (ang.cos(), ang.sin());
        for r in 0..n {
            let qi = q[r * n + i];
            let qj = q[r * n + j];
            q[r * n + i] = c * qi - s * qj;
            q[r * n + j] = s * qi + c * qj;
        }
    }
    let eigs = [3.76e-7_f64, 1.5e-3, 12.0, 2.07e4];
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for l in 0..n {
                acc += q[i * n + l] * eigs[l] * q[j * n + l];
            }
            h[i * n + j] = acc;
        }
    }
    let c_th = [125.0_f64, -84.0, 63.0];
    let mut f_th = vec![0.0f64; n * p];
    let mut f_orig = vec![0.0f64; n];
    for l in 0..n {
        for i in 0..n {
            for t in 0..p {
                f_th[i * p + t] +=
                    ((l * p + t + 1) as f64 * 0.77).sin() * 0.8 * eigs[l] * q[i * n + l];
            }
        }
    }
    for i in 0..n {
        let mut sh = 0.0;
        for t in 0..p {
            sh += f_th[i * p + t] * c_th[t];
        }
        f_orig[i] = -sh;
    }
    let m = 2 * n;
    let mut a = vec![0.0f64; m * n];
    let mut b = vec![0.0f64; m];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i] = 0.55;
        b[2 * i + 1] = 0.55;
    }
    let raw = make_raw(
        n,
        m,
        p,
        h,
        f_orig,
        f_th,
        a,
        b,
        vec![0.0; m * p],
        vec![c_th[0] - 1.0, c_th[1] - 1.0, c_th[2] - 1.0],
        vec![c_th[0] + 1.0, c_th[1] + 1.0, c_th[2] + 1.0],
    );
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.hrep_mismatches == 0 && rep.overlap_errors == 0 && rep.true_gaps == 0,
        "high-cond eccentric corner DD verify failed: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_mplp_eccentric_narrow_box_preserves_independent_param_columns() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;

    // 2D pure mpLP with large constant-column cancellation on `z_0` (`f_orig = [-1e12, 0]`,
    // `th_0 in [1e6 - 1e-6, 1e6 + 1e-6]`) and an independent `O(1)` linear cost on `(z_0, z_1)`:
    // per-column cancellation scales must preserve both `F_th` columns and produce 4 exact regions.
    let raw = make_raw(
        2,
        4,
        2,
        vec![0.0; 4],
        vec![-1.0e12, 0.0],
        vec![1.0e6, 0.0, 0.0, -0.5],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![0.0; 8],
        vec![1.0e6 - 1.0e-6, -1.0],
        vec![1.0e6 + 1.0e-6, 1.0],
    );
    let sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 4);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.overlap_errors == 0 && rep.true_gaps == 0 && rep.kkt_failures == 0,
        "eccentric narrow-box pure mpLP verify failed: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_psd_eq_reduced_orthogonal_block_preserves_nullspace_linear_cost() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;
    let settings = SolveSettings::with_min_radius(1e-6);

    // 1) 2D PSD `H = diag(1e12, 0)` with equality `z_0 = 1` reduces to a 1D mpLP on `z_1 in [-1, 1]`
    //    with `F_th = [0, -0.5]^T`: orthogonal `1e12` block must not zero `z_1`'s objective (2 regions).
    let mut raw_2d = make_raw(
        2,
        3,
        1,
        vec![1.0e12, 0.0, 0.0, 0.0],
        vec![0.0, 0.0],
        vec![0.0, -0.5],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    raw_2d.n_eq = 1;
    raw_2d.eq = vec![0];
    let sol_2d = solve_with_settings(&raw_2d, &settings);
    assert_eq!(sol_2d.status, SolveStatus::Solved);
    assert_eq!(sol_2d.n_regions, 2);
    let rep_2d = empqp_verify::verify_solution(&raw_2d, &sol_2d);
    assert!(
        rep_2d.passed && rep_2d.overlap_errors == 0 && rep_2d.true_gaps == 0,
        "2D eq-reduced PSD->mpLP verify failed: {:?}",
        rep_2d.fail_reasons
    );

    // 2) 3D PSD `H = diag(1e12, 1, 0)` with parametric equality `z_0 = 1 + theta` and `F_th_2 = -0.5`:
    //    reduced 2D PSD (`diag(1, 0)`) must preserve `z_2`'s `ker(H)` linear objective (2 regions).
    let mut raw_3d = make_raw(
        3,
        5,
        1,
        vec![1.0e12, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, -0.5],
        vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        ],
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    raw_3d.n_eq = 1;
    raw_3d.eq = vec![0];
    let sol_3d = solve_with_settings(&raw_3d, &settings);
    assert_eq!(sol_3d.status, SolveStatus::Solved);
    assert_eq!(sol_3d.n_regions, 2);
    let rep_3d = empqp_verify::verify_solution(&raw_3d, &sol_3d);
    assert!(
        rep_3d.passed && rep_3d.overlap_errors == 0 && rep_3d.true_gaps == 0,
        "3D eq-reduced PSD verify failed: {:?}",
        rep_3d.fail_reasons
    );
}

#[test]
fn test_axis_aligned_psd_large_range_cost_preserves_small_nullspace_cost() {
    use crate::solve_with_settings;
    use empqp_core::types::SolveSettings;

    // Axis-aligned 2D PSD-QP `H = diag(1e6, 0)`, `f = [1e6, 0]`, `F_th = [0, -1e-7]^T`:
    // large range-space cost `1e6` is orthogonal to `ker(H)` and must not mask `ker(H)` cost `1e-7`.
    let raw = make_raw(
        2,
        4,
        1,
        vec![1.0e6, 0.0, 0.0, 0.0],
        vec![1.0e6, 0.0],
        vec![0.0, -1.0e-7],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 2);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.overlap_errors == 0 && rep.true_gaps == 0 && rep.kkt_failures == 0,
        "axis-aligned PSD small ker(H) cost verify failed: {:?}",
        rep.fail_reasons
    );
}

#[test]
fn test_fixed_parameter_respects_max_regions_zero() {
    use crate::solve_with_settings;
    use empqp_core::types::{ResourceLimits, SolveSettings};

    // Feasible fixed-parameter problem (`thmin == thmax`).
    let raw_feas = make_raw(
        1,
        2,
        1,
        vec![2.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![0.5],
        vec![0.5],
    );
    let s_zero = SolveSettings {
        limits: ResourceLimits {
            max_regions: Some(0),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let sol_zero = solve_with_settings(&raw_feas, &s_zero);
    assert_eq!(sol_zero.status, SolveStatus::RegionLimitReached);
    assert_eq!(sol_zero.n_regions, 0);

    let s_one = SolveSettings {
        limits: ResourceLimits {
            max_regions: Some(1),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let sol_one = solve_with_settings(&raw_feas, &s_one);
    assert_eq!(sol_one.status, SolveStatus::Solved);
    assert_eq!(sol_one.n_regions, 1);

    // Infeasible fixed-parameter problem must still report Infeasible ahead of RegionLimitReached.
    let raw_infeas = make_raw(
        1,
        2,
        1,
        vec![2.0],
        vec![0.0],
        vec![0.0],
        vec![1.0, -1.0],
        vec![-1.0, -1.0],
        vec![0.0, 0.0],
        vec![0.5],
        vec![0.5],
    );
    let sol_inf = solve_with_settings(&raw_infeas, &s_zero);
    assert_eq!(sol_inf.status, SolveStatus::Infeasible);
    assert_eq!(sol_inf.n_regions, 0);
}

#[test]
fn test_domain_decomp_custom_count_only_sink_declining_summary() {
    use crate::{solve_explicit, solve_with_sink};
    use empqp_core::types::{RegionSink, RegionView, ResourceLimits, SolveSettings};

    struct CountOnlyWithoutSummarySink {
        seen: usize,
        summary_calls: usize,
    }
    impl RegionSink for CountOnlyWithoutSummarySink {
        fn on_region(&mut self, _view: &RegionView<'_>) -> Result<(), SolveStatus> {
            self.seen += 1;
            Ok(())
        }
        fn is_count_only(&self) -> bool {
            true
        }
        fn accept_count_summary(
            &mut self,
            _: usize,
            _: usize,
            _: usize,
            _: f64,
            _: f64,
            _: usize,
        ) -> bool {
            self.summary_calls += 1;
            false
        }
    }

    // 2D coupled mpQP producing multiple critical regions so domain decomposition splits leaves.
    let raw = make_raw(
        2,
        5,
        2,
        vec![2.0, 0.4, 0.4, 2.0],
        vec![0.0, 0.0],
        vec![-2.0, 0.0, 0.0, -2.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        vec![0.6, 0.6, 0.6, 0.6, 0.9],
        vec![0.0; 10],
        vec![-1.5, -1.5],
        vec![1.5, 1.5],
    );
    let ref_sol = solve_explicit(&raw);
    assert_eq!(ref_sol.status, SolveStatus::Solved);
    assert!(ref_sol.n_regions >= 5);

    // 1T & 2T forced domain decomposition (`decomp_budget > 0`).
    for threads in [1usize, 2usize] {
        let mut sink = CountOnlyWithoutSummarySink {
            seen: 0,
            summary_calls: 0,
        };
        let settings = SolveSettings {
            threads,
            decomp_budget: 2,
            ..SolveSettings::default()
        };
        let (st, _, diag) = solve_with_sink(&raw, &settings, &mut sink);
        assert_eq!(st, SolveStatus::Solved, "threads={threads}");
        assert_eq!(
            sink.seen, ref_sol.n_regions,
            "threads={threads}: custom count-only sink dropped regions"
        );
        assert_eq!(
            sink.summary_calls, 0,
            "threads={threads}: custom count-only sink must not receive spurious summary probe calls"
        );
        assert_eq!(diag.n_regions, ref_sol.n_regions, "threads={threads}");
    }

    // Auto domain decomposition triggered by `max_memory_bytes > 0 && sink.is_count_only()`.
    let mut auto_sink = CountOnlyWithoutSummarySink {
        seen: 0,
        summary_calls: 0,
    };
    let auto_settings = SolveSettings {
        threads: 2,
        limits: ResourceLimits {
            max_memory_bytes: Some(16 * 1024 * 1024),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let (st_auto, _, diag_auto) = solve_with_sink(&raw, &auto_settings, &mut auto_sink);
    assert_eq!(st_auto, SolveStatus::Solved);
    assert_eq!(auto_sink.seen, ref_sol.n_regions);
    assert_eq!(auto_sink.summary_calls, 0);
    assert_eq!(diag_auto.n_regions, ref_sol.n_regions);
}

#[test]
fn test_ill_conditioned_continuous_spectrum_psd_ball_stationarity_gate() {
    use crate::kkt::{KktEvalResult, KktWorkspace, PolishExportOutcome};
    use crate::psd::{certify_psd_region_for_export, evaluate_psd_active_set};
    use crate::solve_with_settings;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // 1) Direct unit check on `certify_psd_region_for_export`: a rank-deficient PSD region whose
    //    primal slope `f_z_red` is perturbed while shifting `g_z_red` to keep the center exact
    //    (and `r_lower_64 = 0.0` so pole checks do not fire) MUST be rejected by the analytical
    //    ball-wide + slope stationarity gate.
    let raw_psd = MpqpRaw {
        n: 3,
        m: 6,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.1, -0.2, 0.3],
        f_th: vec![-1.0, 0.2, 0.1, -1.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        b: vec![0.5, 0.5, 0.5, 0.5, 0.4, 0.4],
        b_th: vec![0.0; 12],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_psd = NormalizedProblem::from_raw(&raw_psd).expect("normalize rank-deficient PSD");
    assert_eq!(prob_psd.class, ProblemClass::PositiveSemidefiniteQp);
    let mut ws = KktWorkspace::new(&prob_psd);
    let key = ActiveSetKey::from_indices(prob_psd.m_ineq, &[5]);
    let mut prof = crate::prof::PhaseProfiler::new();
    let (mut sys, mut center, mut radius, mut r_lo) =
        match evaluate_psd_active_set(&prob_psd, &key, 1e-6, &mut ws, &mut prof) {
            KktEvalResult::Evaluated { sys, cheb, .. } => {
                (sys, cheb.center, cheb.radius, cheb.r_lower_64)
            }
            other => panic!("expected evaluated PSD region, got {other:?}"),
        };
    let mut is_lb = false;
    let ok_res = certify_psd_region_for_export(
        &prob_psd,
        &mut sys,
        &mut center,
        &mut radius,
        &mut r_lo,
        &mut is_lb,
        1e-6,
        &mut ws,
    );
    assert!(
        matches!(ok_res, Ok(PolishExportOutcome::KeepRegion(r)) if r <= 1e-9),
        "clean PSD region must pass export certification, got {ok_res:?}"
    );
    // Perturb slope `f_z_red[0, 0]` (in `range(H)` with `H_00 = 100`) by `1e-5` and cancel it
    // exactly at `center`, then set `r_lower_64 = 0.0` so only the ball/slope gate catches it.
    let delta = 1e-5_f64;
    sys.f_z_red[0] += delta;
    sys.g_z_red[0] -= delta * center[0];
    let mut r_lo_zero = 0.0_f64;
    let mut is_lb_false = false;
    let bad_res = certify_psd_region_for_export(
        &prob_psd,
        &mut sys,
        &mut center,
        &mut radius,
        &mut r_lo_zero,
        &mut is_lb_false,
        1e-6,
        &mut ws,
    );
    assert!(
        bad_res.is_err(),
        "slope-corrupted PSD region must be rejected fail-closed even when center is exact, got {bad_res:?}"
    );

    // 2) Continuous-spectrum ill-conditioned Hilbert (n=11) with equality constraint & Vandermonde
    //    Gram (n=9) QPs classified as PSD: must NEVER emit a FailedKkt solution (either exact
    //    Solved + verify Pass <= 1e-9, or honest NumericalError).
    let make_hilbert_eq = |n: usize| -> MpqpRaw {
        let p = 2usize;
        let m = 2 * n + 1;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = 1.0 / ((i + j + 1) as f64);
            }
        }
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![0.0f64; m];
        let mut b_th = vec![0.0f64; m * p];
        for i in 0..n {
            a[(2 * i) * n + i] = 1.0;
            a[(2 * i + 1) * n + i] = -1.0;
            b[2 * i] = 0.35;
            b[2 * i + 1] = 0.35;
        }
        // Equality constraint: sum_i z_i = 0.1 * theta_0 - 0.05 * theta_1.
        for i in 0..n {
            a[(2 * n) * n + i] = 1.0;
        }
        b_th[(2 * n) * p] = 0.1;
        b_th[(2 * n) * p + 1] = -0.05;
        let mut f_th = vec![0.0f64; n * p];
        for i in 0..n {
            f_th[i * p] = -0.25 / ((i + 1) as f64);
            f_th[i * p + 1] = if i % 2 == 0 { 0.15 } else { -0.15 } / ((i + 1) as f64);
        }
        MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 1,
            flags: 0,
            h,
            f: vec![0.0; n],
            f_th,
            a,
            b,
            b_th,
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![(2 * n) as u32],
            meta_json: String::new(),
        }
    };

    let make_vandermonde = |n: usize| -> MpqpRaw {
        let p = 2usize;
        let m = 2 * n;
        let mut v = vec![0.0f64; n * n];
        for i in 0..n {
            let x = (i as f64) / ((n - 1).max(1) as f64);
            let mut pow = 1.0f64;
            for j in 0..n {
                v[i * n + j] = pow;
                pow *= x;
            }
        }
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f64;
                for r in 0..n {
                    s += v[r * n + i] * v[r * n + j];
                }
                h[i * n + j] = s;
            }
        }
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![0.0f64; m];
        for i in 0..n {
            a[(2 * i) * n + i] = 1.0;
            a[(2 * i + 1) * n + i] = -1.0;
            b[2 * i] = 0.4;
            b[2 * i + 1] = 0.4;
        }
        let mut f_th = vec![0.0f64; n * p];
        f_th[0] = -1.0;
        f_th[p + 1] = -1.0;
        MpqpRaw {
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
            b,
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        }
    };

    for (label, raw) in [
        ("hilbert11_eq", make_hilbert_eq(11)),
        ("vandermonde9", make_vandermonde(9)),
    ] {
        let mut settings = SolveSettings::with_min_radius(1e-6);
        settings.threads = 2;
        settings.limits.max_time_secs = Some(10.0);
        let sol = solve_with_settings(&raw, &settings);
        match sol.status {
            SolveStatus::Solved => {
                let rep = verify_solution_with_config(&raw, &sol, &VerifyConfig::default());
                assert_eq!(
                    rep.status,
                    VerifyStatus::Pass,
                    "{label}: Solved must pass zero-trust verify, got {:?} (kkt_fail={}, max_kkt={:.3e})",
                    rep.status,
                    rep.kkt_failures,
                    rep.max_kkt_err
                );
                assert!(
                    rep.max_kkt_err <= 1e-9,
                    "{label}: max_kkt {:.3e} > 1e-9",
                    rep.max_kkt_err
                );
            }
            SolveStatus::NumericalError { .. } => {
                // Honest fail-closed rejection is acceptable on extreme continuous-spectrum matrices.
            }
            other => panic!("{label}: unexpected status {other:?}"),
        }
    }
}

#[test]
fn test_domain_decomp_uncut_root_infeasible_and_zero_measure_parity() {
    use crate::{solve_with_settings, solve_with_sink, CountOnlySink};
    use empqp_core::types::{MpqpRaw, ResourceLimits, SolveSettings, SolveStatus};

    // (a) Globally infeasible QP where reduced `w_const` cannot rescue feasibility:
    //     both monolithic and `--sink count --max-mem > 0` (`1T` and `4T`) must return `Infeasible`.
    let raw_infeas = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        b: vec![-0.5, -0.5, 1.0],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let s_mono = SolveSettings::with_min_radius(1e-6);
    let mono_inf = solve_with_settings(&raw_infeas, &s_mono);
    assert_eq!(mono_inf.status, SolveStatus::Infeasible);
    for threads in [1usize, 4usize] {
        let mut s_dec = SolveSettings::with_min_radius(1e-6);
        s_dec.threads = threads;
        s_dec.limits = ResourceLimits {
            max_memory_bytes: Some(64 * 1024 * 1024),
            ..ResourceLimits::default()
        };
        let mut sink = CountOnlySink::new();
        let (st, _, _) = solve_with_sink(&raw_infeas, &s_dec, &mut sink);
        assert_eq!(
            st,
            SolveStatus::Infeasible,
            "threads={threads}: domain_decomp must return Infeasible, never Solved(0)"
        );
    }

    // (b) Well-conditioned zero-measure parameter domain (`theta_0 + theta_1 == 0`) with `w_const >= 0`:
    //     both monolithic and `domain_decomp` (`1T`/`4T`) must return `Solved(0)` cleanly.
    let raw_zm = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 2,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.5, 0.5, 0.5, 0.5],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        // `ath` is `p x k_th` (column `c` is constraint `c`): `theta_0 + theta_1 <= 0` & `-theta_0 - theta_1 <= 0`.
        ath: vec![1.0, -1.0, 1.0, -1.0],
        bth: vec![0.0, 0.0],
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let mono_zm = solve_with_settings(&raw_zm, &s_mono);
    assert_eq!(mono_zm.status, SolveStatus::Solved);
    assert_eq!(mono_zm.n_regions, 0);
    for threads in [1usize, 4usize] {
        let mut s_dec = SolveSettings::with_min_radius(1e-6);
        s_dec.threads = threads;
        s_dec.limits = ResourceLimits {
            max_memory_bytes: Some(64 * 1024 * 1024),
            ..ResourceLimits::default()
        };
        let mut sink = CountOnlySink::new();
        let (st, _, _) = solve_with_sink(&raw_zm, &s_dec, &mut sink);
        assert_eq!(st, SolveStatus::Solved, "threads={threads}");
        assert_eq!(sink.n_regions, 0, "threads={threads}");
    }

    // (c) Extremely ill-conditioned equality system (`A_eq = Q_L * diag(10^0..10^-16) * Q_R`,
    //     `b_eq == 0`, `w_const >= 0`) with BOTH a numerically dependent row (`r_upper_64(K_norm) < r_cut`)
    //     AND a residual `1e14`-conditioned active equality block: `domain_decomp` must propagate
    //     the exact same non-Solved error status as monolithic (never silent `Solved(0)`).
    let n_eq = 16usize;
    let n = 18usize;
    let p = 2usize;
    let m = n_eq + 2 * n;
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0 + 0.1 * (i as f64);
    }
    let mut f = vec![0.0f64; n];
    let mut f_th = vec![0.0f64; n * p];
    for i in 0..n {
        f[i] = if i % 2 == 0 { 0.3 } else { -0.25 };
        f_th[i * p] = 0.2;
        f_th[i * p + 1] = -0.15;
    }
    // Build `A_eq = Q_L * [diag(sigma_0..sigma_{n_eq-1}) | 0] * Q_R` via deterministic
    // Householder reflections so singular values span `1.0` down to `1e-16` with `s_{n_eq-2} = 1e-14`.
    let mut a_eq_mid = vec![0.0f64; n_eq * n];
    for i in 0..n_eq {
        let exp = if i + 1 == n_eq { -16 } else { -(i as i32) };
        a_eq_mid[i * n + i] = 10.0_f64.powi(exp);
    }
    // Right Householder reflection `Q_R = I - 2 u u^T` over all `n` columns (couples all variables).
    let inv_n = 2.0 / (n as f64);
    for i in 0..n_eq {
        let mut row_sum = 0.0f64;
        for j in 0..n {
            row_sum += a_eq_mid[i * n + j];
        }
        let shift = inv_n * row_sum;
        for j in 0..n {
            a_eq_mid[i * n + j] -= shift;
        }
    }
    // Left Householder reflection `Q_L = I - 2 v v^T` over `n_eq` rows.
    let mut a = vec![0.0f64; m * n];
    let inv_eq = 2.0 / (n_eq as f64);
    for j in 0..n {
        let mut col_sum = 0.0f64;
        for i in 0..n_eq {
            col_sum += a_eq_mid[i * n + j];
        }
        let shift = inv_eq * col_sum;
        for i in 0..n_eq {
            a[i * n + j] = a_eq_mid[i * n + j] - shift;
        }
    }
    let mut b = vec![0.0f64; m];
    let mut b_th = vec![0.0f64; m * p];
    for i in 0..n_eq {
        b_th[i * p] = if i % 2 == 0 { 0.4 } else { -0.3 };
        b_th[i * p + 1] = 0.2;
    }
    for i in 0..n {
        let r0 = n_eq + 2 * i;
        let r1 = r0 + 1;
        a[r0 * n + i] = 1.0;
        a[r1 * n + i] = -1.0;
        b[r0] = 3.0;
        b[r1] = 3.0;
    }
    let raw_ill_eq = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq,
        flags: 0,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: (0..n_eq as u32).collect(),
        meta_json: String::new(),
    };
    let mono_ill = solve_with_settings(&raw_ill_eq, &s_mono);
    assert!(
        matches!(
            mono_ill.status,
            SolveStatus::NumericalError { .. } | SolveStatus::Infeasible
        ),
        "expected monolithic NumericalError or Infeasible on ill-conditioned equality system, got {:?} (n_regions={})",
        mono_ill.status,
        mono_ill.n_regions
    );
    for threads in [1usize, 4usize] {
        let mut s_dec = SolveSettings::with_min_radius(1e-6);
        s_dec.threads = threads;
        s_dec.limits = ResourceLimits {
            max_memory_bytes: Some(64 * 1024 * 1024),
            ..ResourceLimits::default()
        };
        let mut sink = CountOnlySink::new();
        let (st, _, _) = solve_with_sink(&raw_ill_eq, &s_dec, &mut sink);
        assert_eq!(
            std::mem::discriminant(&st),
            std::mem::discriminant(&mono_ill.status),
            "threads={threads}: domain_decomp status {st:?} must match monolithic {:?}",
            mono_ill.status
        );
    }
}

#[test]
fn test_domain_decomp_z2_depth0_uncut_determinism_and_split_fallback() {
    use crate::symmetry::SymmetryGroup;
    use crate::{solve_with_settings, solve_with_sink, CountOnlySink};
    use empqp_core::types::{MpqpRaw, ResourceLimits, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Point-symmetric (`|G| == 2`) 3D mpQP with a central region straddling `theta[0] == 0`
    // plus symmetric outer slabs including narrow marginal-radius pairs (`r ~ 2 * r_cut`).
    let r_cut = 1e-6_f64;
    let raw = MpqpRaw {
        n: 3,
        m: 12,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.15, -0.05, 0.15, 2.2, 0.1, -0.05, 0.1, 3.7],
        f: vec![0.0; 3],
        f_th: vec![-1.0, 0.0, 0.0, 0.0, -2.2, 0.0, 0.0, 0.0, -3.7],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, 1.0, 1.5, 0.0, -1.0, -1.5, 0.0, 0.0, 1.0, -2.0, 0.0, -1.0, 2.0, 1.0, 0.0, 0.5,
            -1.0, 0.0, -0.5,
        ],
        b: vec![
            0.30,
            0.30,
            0.40,
            0.40,
            0.50,
            0.50,
            0.55,
            0.55,
            0.65,
            0.65,
            0.55 - 4.0 * r_cut,
            0.55 - 4.0 * r_cut,
        ],
        b_th: vec![0.0; 12 * 3],
        thmin: vec![-1.0; 3],
        thmax: vec![1.0; 3],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize Z_2 problem");
    let sym = SymmetryGroup::detect(&prob).expect("must detect Z_2 symmetry");
    assert_eq!(sym.order(), 2);

    let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(r_cut));
    assert_eq!(mono.status, SolveStatus::Solved);
    let rep = verify_solution_with_config(&raw, &mono, &VerifyConfig::default());
    assert_eq!(rep.status, VerifyStatus::Pass);

    // Depth-0 auto domain_decomp (`--sink count --max-mem 64M`): 1T and 4T x3 must match exact `n_cr`.
    for (threads, reps) in [(1usize, 1usize), (4usize, 3usize)] {
        for rep_i in 0..reps {
            let mut s = SolveSettings::with_min_radius(r_cut);
            s.threads = threads;
            s.limits = ResourceLimits {
                max_memory_bytes: Some(64 * 1024 * 1024),
                ..ResourceLimits::default()
            };
            let mut sink = CountOnlySink::new();
            let (st, _, _) = solve_with_sink(&raw, &s, &mut sink);
            assert_eq!(st, SolveStatus::Solved, "threads={threads} rep={rep_i}");
            assert_eq!(
                sink.n_regions, mono.n_regions,
                "threads={threads} rep={rep_i}: Z_2 depth-0 count must match monolithic"
            );
        }
    }

    // Forced split (`decomp_budget = 6`): must smoothly fall back to `Z_2` half-box and match parity.
    for threads in [1usize, 4usize] {
        let mut s = SolveSettings::with_min_radius(r_cut);
        s.threads = threads;
        s.decomp_budget = 6;
        let dec = solve_with_settings(&raw, &s);
        assert_eq!(dec.status, SolveStatus::Solved, "split threads={threads}");
        assert_eq!(dec.n_regions, mono.n_regions, "split threads={threads}");
        let v = verify_solution_with_config(&raw, &dec, &VerifyConfig::default());
        assert_eq!(v.status, VerifyStatus::Pass, "split threads={threads}");
    }
}

#[test]
fn test_psd_eq_large_particular_solution_ball_dual_and_recovery_gate() {
    use crate::kkt::{KktEvalResult, KktWorkspace, PolishExportOutcome};
    use crate::kkt_polish::check_orig_kkt_detail_ws_with_recovery;
    use crate::psd::{certify_psd_region_for_export, evaluate_psd_active_set};
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass};

    // (a) `rank_eq > 0` PSD with large particular solution `z_0 = 1e6`:
    //     `H = [[2, 1, 0], [1, 2, 0], [0, 0, 0]]`, `z_0 = 1e6`, `f = [0, 0, -2.3e-7]`,
    //     `f_th = [[0, 0], [0, 0], [-1e-6, -1e-6]]`.
    //     Reduced-space linear cost has `||f_red|| ~ 1e6` (`s_d_red ~ 1e6`), whereas original
    //     `s_d_orig ~ 4.0`. On active constraint `z_2 <= 0.5`, exact dual is
    //     `lam(theta) = 2.3e-7 + 1e-6 * theta_0 + 1e-6 * theta_1`, which is strictly positive at
    //     `center = (0, 0)` and all 4 axis poles `(+-0.2, 0), (0, +-0.2)`, yet dips to `-5.28e-8`
    //     at the ball diagonal (`ball_dual_orig ~ 1.3e-8 > 1e-9` vs `ball_dual_red ~ 5.3e-14`).
    //     Export certification must bypass reduced-space scaling and reject (`Err`).
    let raw_eq = MpqpRaw {
        n: 3,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0, -2.3e-7],
        f_th: vec![0.0, 0.0, 0.0, 0.0, -1.0e-6, -1.0e-6],
        a: vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        ],
        b: vec![1.0e6, 1.0e7, 1.0e7, 0.5, 0.5],
        b_th: vec![0.0; 10],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let prob_eq = NormalizedProblem::from_raw(&raw_eq).expect("normalize large-z0 eq PSD");
    assert_eq!(prob_eq.class, ProblemClass::PositiveSemidefiniteQp);
    assert_eq!(prob_eq.rank_eq, 1);
    let mut ws_eq = KktWorkspace::new(&prob_eq);
    assert!(
        ws_eq
            .pre
            .eq
            .as_ref()
            .is_some_and(|eq| eq.valid && eq.z0_const_l2 > 1.0e4),
        "expected large particular-solution z0_const_l2 > 1e4"
    );
    let key_eq = ActiveSetKey::from_indices(prob_eq.m_ineq, &[2]);
    let mut prof = crate::prof::PhaseProfiler::new();
    let mut sys_eq = match evaluate_psd_active_set(&prob_eq, &key_eq, 1e-6, &mut ws_eq, &mut prof) {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated large-z0 eq PSD region, got {other:?}"),
    };
    sys_eq.q_rows = 0;
    let mut center_eq = CenterVec::from_slice(&[0.0, 0.0]);
    let mut radius_eq = 0.2_f64;
    let mut r_lo_eq = 0.2_f64;
    let mut is_lb_eq = false;
    let cert_eq = certify_psd_region_for_export(
        &prob_eq,
        &mut sys_eq,
        &mut center_eq,
        &mut radius_eq,
        &mut r_lo_eq,
        &mut is_lb_eq,
        1e-6,
        &mut ws_eq,
    );
    assert!(
        cert_eq.is_err(),
        "rank_eq > 0 large-z0 PSD diagonal ball-dual violation (~1.3e-8) must be rejected, got {cert_eq:?}"
    );

    // (b) `check_orig_kkt_detail_ws_with_recovery` flags dual substitution cleanly:
    //     clean affine duals report `used_dual_recovery == false`, whereas corrupted `g_lam`
    //     that triggers `recover_point_duals_at` reports `used_dual_recovery == true`.
    let raw_psd = MpqpRaw {
        n: 3,
        m: 6,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.1, -0.2, 0.3],
        f_th: vec![-1.0, 0.2, 0.1, -1.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        b: vec![0.5, 0.5, 0.5, 0.5, 0.4, 0.4],
        b_th: vec![0.0; 12],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_psd = NormalizedProblem::from_raw(&raw_psd).expect("normalize PSD");
    let mut ws_psd = KktWorkspace::new(&prob_psd);
    let key_psd = ActiveSetKey::from_indices(prob_psd.m_ineq, &[5]);
    let (mut sys_psd, mut c_psd, mut r_psd, mut rlo_psd) =
        match evaluate_psd_active_set(&prob_psd, &key_psd, 1e-6, &mut ws_psd, &mut prof) {
            KktEvalResult::Evaluated { sys, cheb, .. } => {
                (sys, cheb.center, cheb.radius, cheb.r_lower_64)
            }
            other => panic!("expected evaluated PSD region, got {other:?}"),
        };
    let (res_clean, rec_clean) =
        check_orig_kkt_detail_ws_with_recovery(&ws_psd.pre.eq_qr, &prob_psd, &sys_psd, &c_psd);
    assert!(res_clean.max_scaled <= 1e-12 && !rec_clean);

    sys_psd.g_lam[0] += 50.0;
    let (res_rec, rec_used) =
        check_orig_kkt_detail_ws_with_recovery(&ws_psd.pre.eq_qr, &prob_psd, &sys_psd, &c_psd);
    assert!(
        res_rec.max_scaled <= 1e-12 && rec_used,
        "corrupted stored dual must flag used_dual_recovery=true"
    );

    // Restoring valid duals keeps certification green; corrupting primal slope alongside
    // dual substitution must still escalate out of the pole fast-pass and reject.
    sys_psd.g_lam[0] -= 50.0;
    let mut is_lb_psd = false;
    assert!(matches!(
        certify_psd_region_for_export(
            &prob_psd,
            &mut sys_psd,
            &mut c_psd,
            &mut r_psd,
            &mut rlo_psd,
            &mut is_lb_psd,
            1e-6,
            &mut ws_psd,
        ),
        Ok(PolishExportOutcome::KeepRegion(r)) if r <= 1e-9
    ));

    sys_psd.g_lam[0] += 50.0;
    sys_psd.f_z_red[0] += 1.0e-5;
    sys_psd.g_z_red[0] -= 1.0e-5 * c_psd[0];
    rlo_psd = 1.0e-6;
    sys_psd.q_rows = 0;
    let cert_bad = certify_psd_region_for_export(
        &prob_psd,
        &mut sys_psd,
        &mut c_psd,
        &mut r_psd,
        &mut rlo_psd,
        &mut is_lb_psd,
        1e-6,
        &mut ws_psd,
    );
    assert!(
        cert_bad.is_err(),
        "dual-recovery-masked slope error must escalate and be rejected, got {cert_bad:?}"
    );
}

#[test]
fn test_psd_ball_dual_fast_ok_cancellation_and_radius_bounds() {
    use crate::kkt::{KktEvalResult, KktSystem, KktWorkspace};
    use crate::psd::{
        certify_psd_region_for_export, evaluate_psd_active_set, psd_ball_dual_fast_ok,
    };
    use empqp_core::cpu::fmadd;
    use empqp_core::eft::{eft_dot, two_sum};
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass};

    // (a) Direct unit assertions on `psd_ball_dual_fast_ok`:
    //     1) Out-of-domain / invalid `r_ball` rejected;
    //     2) Benign O(1) positive dual passes;
    //     3) 53-bit catastrophic cancellation (`1e8 - 5e8 * 0.1 - 2.5e8 * 0.2 == 0.0` in 53-bit
    //        vs `-5.551e-9` exact 106-bit) must return `false` to force 106-bit escalation.
    let mut sys = KktSystem::empty(ActiveSetKey::empty(1), 2);
    sys.active_ineq = vec![0];
    sys.g_lam = vec![1.0];
    sys.f_lam = vec![0.2, -0.3];
    let center = [0.1_f64, 0.2_f64];
    assert!(psd_ball_dual_fast_ok(&sys, &center, 0.2, 2));
    assert!(!psd_ball_dual_fast_ok(&sys, &center, 1.0 + 1e-6, 2));
    assert!(!psd_ball_dual_fast_ok(&sys, &center, -1e-12, 2));
    assert!(!psd_ball_dual_fast_ok(&sys, &center, f64::NAN, 2));
    assert!(!psd_ball_dual_fast_ok(&sys, &center, f64::INFINITY, 2));

    sys.g_lam = vec![1.0e8];
    sys.f_lam = vec![-5.0e8, -2.5e8];
    let lam_53_nofma = (sys.g_lam[0] + sys.f_lam[0] * center[0]) + sys.f_lam[1] * center[1];
    let lam_53 = fmadd(
        sys.f_lam[1],
        center[1],
        fmadd(sys.f_lam[0], center[0], sys.g_lam[0]),
    );
    let (hi, lo) = eft_dot(&sys.f_lam, &center);
    let (s, e) = two_sum(sys.g_lam[0], hi);
    let lam_106 = s + (e + lo);
    // Two-step non-FMA rounding (e.g., baseline x86_64) cancels both products to `0.0`.
    // Single-rounding hardware FMA (e.g., aarch64 NEON) still rounds the first `fmadd` to
    // `5e7` (losing `-2.776e-9`), yielding `lam_53 == -2.776e-9` vs exact `lam_106 == -5.551e-9`.
    assert_eq!(
        lam_53_nofma, 0.0,
        "expected exact non-FMA 53-bit cancellation to 0.0"
    );
    assert!(
        lam_53 > -3.0e-9 && (lam_53 - lam_106).abs() > 2.0e-9,
        "expected 53-bit fmadd cancellation error > 2e-9 vs 106-bit (lam_53={lam_53:.3e}, lam_106={lam_106:.3e})"
    );
    assert!(
        lam_106 < -5.0e-9,
        "expected exact 106-bit dual < -5e-9, got {lam_106:.3e}"
    );
    assert!(
        !psd_ball_dual_fast_ok(&sys, &center, 1.0e-12, 2),
        "53-bit cancelling multiplier must fail fast check and escalate to 106-bit path"
    );

    // (b) End-to-end PSD with tiny active constraint norm (`1e-7 * z_1 <= 0.5e-7`) yielding
    //     `O(1)` `s_d_ball` yet `O(1e7)` cancelling multipliers: `lam` stays strictly positive
    //     at `center = [0.1, 0.1]` and all 4 axis poles `(+-9e-16)`, while dipping to `-1.4e-8`
    //     at the Euclidean ball diagonal (`ball_dual ~ 4.7e-9 > 1e-9`). Must escalate out of
    //     `psd_ball_dual_fast_ok` and be rejected (`Err`).
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, -(1.0 + 5.0e-15)],
        f_th: vec![0.0, 0.0, 5.0, 5.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0e-7, 0.0, -1.0e-7],
        b: vec![1.0, 1.0, 0.5e-7, 0.5e-7],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize cancelling-dual PSD");
    assert_eq!(prob.class, ProblemClass::PositiveSemidefiniteQp);
    let mut ws = KktWorkspace::new(&prob);
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[2]);
    let mut prof = crate::prof::PhaseProfiler::new();
    let mut sys_p = match evaluate_psd_active_set(&prob, &key, 1e-12, &mut ws, &mut prof) {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated cancelling-dual PSD region, got {other:?}"),
    };
    sys_p.q_rows = 0;
    let mut c_p = CenterVec::from_slice(&[0.1, 0.1]);
    let mut r_p = 9.0e-16_f64;
    let mut rlo_p = 9.0e-16_f64;
    let mut is_lb_p = false;
    assert!(
        !psd_ball_dual_fast_ok(&sys_p, &c_p, r_p, 2),
        "O(1e7) cancelling multiplier must fail psd_ball_dual_fast_ok"
    );
    let cert_p = certify_psd_region_for_export(
        &prob,
        &mut sys_p,
        &mut c_p,
        &mut r_p,
        &mut rlo_p,
        &mut is_lb_p,
        1e-18,
        &mut ws,
    );
    assert!(
        cert_p.is_err(),
        "cancelling O(1e7) dual with exact 106-bit ball violation must escalate and be rejected, got {cert_p:?}"
    );
}

#[test]
fn test_psd_mplp_non_pow2_positive_scaled_duplicate_dedup_and_collinear_screen() {
    use crate::solve_with_settings;
    use empqp_core::types::{EvalStatus, MpqpRaw, ProblemClass, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Part A: 2D mpLP with 20 non-power-of-2 positive-scaled duplicate copies of active/entering
    // rows plus distinct parallel rows (distinct RHS so they survive dedup and exercise
    // collinear-aware entering candidate filtering beyond the 8/16 shortlist cap).
    let scales = [
        3.0, 7.5, 0.3, 11.0, 5.25, 0.6, 13.0, 17.5, 0.15, 23.0, 9.0, 0.7, 19.0, 31.0, 0.9, 6.0,
        14.0, 0.45, 29.0, 37.0,
    ];
    let mut a = vec![
        1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0,
    ];
    let mut b = vec![0.4, 0.4, 0.4, 0.4, 0.6, 0.6];
    let mut b_th = vec![
        0.2, 0.0, -0.1, 0.1, 0.0, 0.2, 0.1, -0.1, 0.15, 0.15, -0.15, -0.15,
    ];
    for &s in &scales {
        // Exact non-pow2 positive-scaled duplicate of row 0 (`z_0 <= 0.4 + 0.2 * theta_0`).
        a.extend_from_slice(&[s * 1.0, 0.0]);
        b.push(s * 0.4);
        b_th.extend_from_slice(&[s * 0.2, 0.0]);
    }
    // Also add 18 slightly looser parallel rows (`z_0 <= 0.4 + k * 1e-9 + 0.2 * theta_0`) so
    // non-identical parallel copies survive presolve and test collinear-aware entering screening.
    for k in 1..=18 {
        let s = 1.0 + 0.17 * (k as f64);
        let shift = (k as f64) * 1.0e-8;
        a.extend_from_slice(&[s, 0.0]);
        b.push(s * (0.4 + shift));
        b_th.extend_from_slice(&[s * 0.2, 0.0]);
    }
    let m_lp = b.len();
    let raw_lp = MpqpRaw {
        n: 2,
        m: m_lp,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0; 4],
        f: vec![0.05, -0.07],
        f_th: vec![-1.0, 0.25, 0.3, -1.0],
        a,
        b,
        b_th,
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_lp = solve_with_settings(&raw_lp, &SolveSettings::default());
    assert_eq!(sol_lp.status, SolveStatus::Solved);
    assert_eq!(sol_lp.problem_class, ProblemClass::LinearProgram);
    let rep_lp = verify_solution_with_config(&raw_lp, &sol_lp, &VerifyConfig::default());
    assert_eq!(
        rep_lp.status,
        VerifyStatus::Pass,
        "mpLP with non-pow2 scaled duplicates must verify Pass: {rep_lp:?}"
    );

    // Part B: Rank-1 PSD mpQP with non-pow2 positive-scaled duplicate constraints.
    let mut a_psd = vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0];
    let mut b_psd = vec![0.35, 0.35, 0.40, 0.40, 0.55];
    let mut b_th_psd = vec![0.1, 0.0, -0.1, 0.0, 0.0, 0.15, 0.0, -0.15, 0.1, 0.1];
    for &s in &scales[..12] {
        a_psd.extend_from_slice(&[s * 1.0, s * 1.0]);
        b_psd.push(s * 0.55);
        b_th_psd.extend_from_slice(&[s * 0.1, s * 0.1]);
    }
    let raw_psd = MpqpRaw {
        n: 2,
        m: b_psd.len(),
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.02, -0.08],
        f_th: vec![-1.2, 0.15, 0.2, -1.0],
        a: a_psd,
        b: b_psd,
        b_th: b_th_psd,
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_psd = solve_with_settings(&raw_psd, &SolveSettings::default());
    assert_eq!(sol_psd.status, SolveStatus::Solved);
    assert_eq!(sol_psd.problem_class, ProblemClass::PositiveSemidefiniteQp);
    let rep_psd = verify_solution_with_config(&raw_psd, &sol_psd, &VerifyConfig::default());
    assert_eq!(
        rep_psd.status,
        VerifyStatus::Pass,
        "PSD with non-pow2 scaled duplicates must verify Pass: {rep_psd:?}"
    );
    let online_psd = OnlineSolver::from_raw(&raw_psd).expect("online PSD");
    let eval_psd = empqp_online::ExplicitEvaluator::new(sol_psd);
    for &t0 in &[-0.9, -0.3, 0.25, 0.85] {
        for &t1 in &[-0.85, -0.2, 0.35, 0.9] {
            let th = [t0, t1];
            let ev = eval_psd.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit);
            let on = online_psd.solve_at(&th);
            for j in 0..2 {
                assert!((ev.z[j] - on.z[j]).abs() <= 1e-8);
            }
        }
    }
}

#[test]
fn test_multiscale_oblique_spd_full_rank_vertex_column_balanced_qr_and_saddle() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_tier2_solve::{
        compute_tier2_directional_dual_shifts, factor_tier2_qr_a_with_circuits_ws,
        solve_tier2_saddle_ws,
    };
    use crate::solve_with_settings;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Exact Sylvester congruence `H = D^{-1} H_0 D^{-1}`, `A = A_0 D^{-1}` with
    // `D = diag(2^8, 2^{-14}, 2^{27})` (`cond(H) ~ 1e24`, `cond(H_0) < 10`).
    // Every active `k == n == 3` vertex has unscaled `sigma_min / sigma_max ~ 1e-13` yet
    // exact column-balanced `sigma_min / sigma_max > 0.2`.
    let d_sc = [2.0f64.powi(8), 2.0f64.powi(-14), 2.0f64.powi(27)];
    let d_inv = [1.0 / d_sc[0], 1.0 / d_sc[1], 1.0 / d_sc[2]];
    let h0 = [[2.2, 0.5, 0.3], [0.5, 1.8, -0.4], [0.3, -0.4, 2.5]];
    let mut h = vec![0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            h[i * 3 + j] = d_inv[i] * h0[i][j] * d_inv[j];
        }
    }
    let f0 = [-0.2, 0.35, -0.45];
    let f_th0 = [-1.4, -1.2, -1.6];
    let f: Vec<f64> = (0..3).map(|i| d_inv[i] * f0[i]).collect();
    let f_th: Vec<f64> = (0..3).map(|i| d_inv[i] * f_th0[i]).collect();

    let a0: [[f64; 3]; 10] = [
        [1.0, 0.7, -0.5],
        [-0.6, 1.0, 0.8],
        [0.5, -0.7, 1.0],
        [-1.0, -0.6, 0.4],
        [0.8, 0.9, 0.6],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut a = vec![0.0; 10 * 3];
    for r in 0..10 {
        for j in 0..3 {
            a[r * 3 + j] = a0[r][j] * d_inv[j];
        }
    }
    let b = vec![0.25, 0.20, 0.30, 0.35, 0.28, 0.6, 0.6, 0.6, 0.6, 0.6];
    let b_th = vec![-0.15, 0.12, -0.10, 0.18, -0.12, 0.0, 0.0, 0.0, 0.0, 0.0];

    let raw = MpqpRaw {
        n: 3,
        m: 10,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize multiscale oblique SPD");
    let mut ws = KktWorkspace::new(&prob);
    let vertex = [0usize, 1, 2];
    let mut licq64 = Vec::new();
    let mut licq_compact = Vec::new();
    let qr_res = factor_tier2_qr_a_with_circuits_ws(
        &prob,
        Some(&ws.pre.a_ineq_norms),
        &vertex,
        true,
        1e-10,
        &mut ws.tier2,
        Some((&mut licq64, &mut licq_compact)),
    );
    assert!(
        qr_res.as_ref().is_ok_and(|&r| r > 0.1),
        "column-balanced full-rank k=n vertex must not be misclassified as LICQ, got {qr_res:?}"
    );
    assert!(
        licq64.is_empty() && licq_compact.is_empty(),
        "full-rank vertex must not emit spurious LICQ circuits"
    );

    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(&vertex);
    let laws = solve_tier2_saddle_ws(&prob, qr_res.unwrap(), &mut ws)
        .expect("diagonal congruence saddle solve must succeed");
    assert!(laws.g_z_red.iter().all(|v| v.is_finite()));
    assert!(laws.g_lam.iter().all(|v| v.is_finite()));

    let r_c = [1e-15 * d_inv[0], 1e-15 * d_inv[1], 1e-15 * d_inv[2]];
    let r_m = [1e-16 * d_inv[0], 1e-16 * d_inv[1], 1e-16 * d_inv[2]];
    let eta = [1e-16 * d_inv[0], 1e-16 * d_inv[1], 1e-16 * d_inv[2]];
    let mut shifts = vec![f64::INFINITY; 3];
    let dir_base = compute_tier2_directional_dual_shifts(
        &prob,
        &vertex,
        &ws.pre.a_ineq_norms,
        &r_c,
        &r_m,
        &eta,
        0.2,
        &mut shifts,
    )
    .expect("column-balanced directional dual shifts must succeed");
    assert!(
        dir_base < 1e-8 && shifts.iter().all(|&s| s.is_finite() && s < 1e-10),
        "column-balanced k=n directional shift must stay tight: base={dir_base:.3e}, shifts={shifts:?}"
    );

    let sol = solve_with_settings(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    let rep = verify_solution_with_config(&raw, &sol, &VerifyConfig::default());
    assert_eq!(
        rep.status,
        VerifyStatus::Pass,
        "multiscale oblique SPD must solve and verify Pass: {rep:?}"
    );
}

#[test]
fn test_psd_export_ball_primal_and_eccentric_dual_clamp_certification() {
    use crate::kkt::{KktEvalResult, KktWorkspace, PolishExportOutcome};
    use crate::psd::{certify_psd_region_for_export, evaluate_psd_active_set};
    use crate::solve_with_settings;
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Part A: `ball_primal` export certification gate.
    // A PSD region whose primal law satisfies center KKT (`<= 1e-12`) yet violates an inequality
    // on the ball boundary (`ball_primal ~ 4e-9 > 1e-9`) must be rejected fail-closed (`Err`).
    let raw_p = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, -1.0],
        f_th: vec![-1.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![2.0, 2.0, 0.5, 0.5],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_p = NormalizedProblem::from_raw(&raw_p).expect("normalize ball_primal PSD");
    assert_eq!(prob_p.class, ProblemClass::PositiveSemidefiniteQp);
    let mut ws_p = KktWorkspace::new(&prob_p);
    let key_p = ActiveSetKey::from_indices(prob_p.m_ineq, &[2]);
    let mut prof = crate::prof::PhaseProfiler::new();
    let (mut sys_p, mut c_p) =
        match evaluate_psd_active_set(&prob_p, &key_p, 1e-6, &mut ws_p, &mut prof) {
            KktEvalResult::Evaluated { sys, cheb, .. } => (sys, cheb.center),
            other => panic!("expected evaluated PSD region, got {other:?}"),
        };
    // Perturb `f_z_red` on active `z_1 <= 0.5` by `2e-8` while offsetting `g_z_red` at `c_p`:
    // center primal residual stays 0.0, stationarity stays 0.0 (`H[:,1] == 0`), yet `ball_primal`
    // over `r_p = 0.5` reaches `~ 4e-9 > 1e-9`.
    let delta_slope = 2.0e-8;
    sys_p.f_z_red[2] += delta_slope;
    sys_p.g_z_red[1] -= delta_slope * c_p[0];
    sys_p.q_rows = 0;
    let mut r_p = 0.5;
    let mut rlo_p = 0.5;
    let mut is_lb_p = false;
    let cert_p = certify_psd_region_for_export(
        &prob_p,
        &mut sys_p,
        &mut c_p,
        &mut r_p,
        &mut rlo_p,
        &mut is_lb_p,
        1e-6,
        &mut ws_p,
    );
    assert!(
        cert_p.is_err(),
        "PSD export ball_primal > 1e-9 must be rejected fail-closed, got {cert_p:?}"
    );

    // Part B: Eccentric box (`|c|/s ~ 1e7`) PSD with small-norm active constraint row
    // (`||a_act|| ~ 5e-3`): end-to-end solve + verify must never produce a KKT failure, and
    // tiny diagonal dual-overhang radius clamping (`r_safe <= r_ball`) must set `is_radius_lower_bound`.
    let raw_ecc = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![-1.0e7, -5.1e6],
        f_th: vec![1.0, 0.0, 0.5, 0.5],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 5.0e-3, 0.0, -5.0e-3],
        b: vec![1.5, 1.5, 2.5e-3, 2.5e-3],
        b_th: vec![0.0; 8],
        thmin: vec![1.0e7 - 1.0, 2.0e5 - 1.0],
        thmax: vec![1.0e7 + 1.0, 2.0e5 + 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_ecc = solve_with_settings(&raw_ecc, &SolveSettings::default());
    assert_eq!(sol_ecc.status, SolveStatus::Solved);
    let rep_ecc = verify_solution_with_config(&raw_ecc, &sol_ecc, &VerifyConfig::default());
    assert_eq!(
        rep_ecc.status,
        VerifyStatus::Pass,
        "eccentric-box small-norm PSD must verify Pass: {rep_ecc:?}"
    );

    // Direct certified radius lower-bound clamp check: active `z_1 <= 0.5` (`5e-3 * z_1 <= 2.5e-3`)
    // has `lam = -100 * (theta_0_norm + theta_1_norm)`. At `c_cl = (-0.5, -0.5)` the exact dual-safe
    // Euclidean radius is `r_safe = 1 / sqrt(2) ~ 0.707106781`, where all 4 axis poles stay strictly
    // positive (`lam >= 29`), while `r_cl = r_safe + 1e-10` dips slightly negative on the diagonal
    // (`ball_dual ~ 3.5e-9 > 1e-9`) within the `5e-7` clamp budget and must be repaired with
    // `is_radius_lower_bound = true`.
    let prob_ecc = NormalizedProblem::from_raw(&raw_ecc).expect("normalize eccentric PSD");
    let mut ws_ecc = KktWorkspace::new(&prob_ecc);
    let key_ecc = ActiveSetKey::from_indices(prob_ecc.m_ineq, &[2]);
    let mut sys_ecc =
        match evaluate_psd_active_set(&prob_ecc, &key_ecc, 1e-6, &mut ws_ecc, &mut prof) {
            KktEvalResult::Evaluated { sys, .. } => sys,
            other => panic!("expected evaluated eccentric PSD region, got {other:?}"),
        };
    sys_ecc.q_rows = 0;
    let r_exact = std::f64::consts::FRAC_1_SQRT_2;
    let mut c_cl = CenterVec::from_slice(&[-0.5, -0.5]);
    let mut r_cl = r_exact + 1.0e-10;
    let mut rlo_cl = r_exact + 1.0e-10;
    let mut is_lb_cl = false;
    let cert_cl = certify_psd_region_for_export(
        &prob_ecc,
        &mut sys_ecc,
        &mut c_cl,
        &mut r_cl,
        &mut rlo_cl,
        &mut is_lb_cl,
        1e-6,
        &mut ws_ecc,
    );
    assert!(
        matches!(cert_cl, Ok(PolishExportOutcome::KeepRegion(r)) if r <= 1e-9),
        "tiny dual overhang within clamp budget must be repaired and kept, got {cert_cl:?}"
    );
    assert!(is_lb_cl && r_cl <= r_exact);
}

#[test]
fn test_high_cond_eq_ball_slope_gate_and_nonconvex_eq_mplp_reduced_gradient() {
    use crate::kkt::{KktWorkspace, PolishExportOutcome};
    use crate::kkt_polish::polish_region_for_export;
    use crate::kkt_tier2::build_tier2_system_only_ws;
    use crate::psd::extract_canonical_psd_keys_from_online;
    use crate::solve_with_settings;
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass, SolveSettings, SolveStatus};
    use empqp_online::OnlineWorkspace;
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Part A: Equality-reduced `StrictConvexQp` on canonical `[-1, 1]^2` (`is_zero_theta_center`,
    // `all_free_theta_scale_pow2`). A slope error in `f_z_red` that keeps center KKT exact (`0.0`)
    // yet breaks original-coordinate `m_slope_rel > 1e-9` must be caught by `polish_region_for_export`
    // (either repaired to `<= 1e-9` or rejected fail-closed).
    let raw_eq_sc = MpqpRaw {
        n: 3,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0e8, 0.0, 0.0, 0.0, 2.0, 0.2, 0.0, 0.2, 1.5],
        f: vec![0.0, 0.1, -0.1],
        f_th: vec![0.0, 0.0, -1.0, 0.2, 0.1, -1.0],
        a: vec![
            1.0, 0.5, 0.5, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        ],
        b: vec![0.2, 0.8, 0.8, 0.8, 0.8],
        b_th: vec![0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let prob_eq_sc = NormalizedProblem::from_raw(&raw_eq_sc).expect("normalize eq StrictConvex");
    assert_eq!(prob_eq_sc.class, ProblemClass::StrictConvexQp);
    assert_eq!(prob_eq_sc.rank_eq, 1);
    let mut ws_eq = KktWorkspace::new(&prob_eq_sc);
    let key_empty = ActiveSetKey::empty(prob_eq_sc.m_ineq);
    ws_eq.tier1.active_idx.clear();
    let mut sys_eq = build_tier2_system_only_ws(&prob_eq_sc, &key_empty, true, &mut ws_eq)
        .expect("build unconstrained eq KKT system");
    let mut c_eq = CenterVec::from_slice(&[0.0, 0.0]);
    let mut r_eq = 0.15_f64;
    let mut rlo_eq = 0.15_f64;
    let mut is_lb_eq = false;
    // Inject a small slope perturbation (`5e-8`) at `c_eq = (0, 0)` so center residual is 0.0
    // while `m_slope_rel` violates `1e-9` on the canonical `[-1, 1]^2` box.
    sys_eq.f_z_red[0] += 5.0e-8;
    sys_eq.q_rows = 0;
    let orig_f0 = sys_eq.f_z_red[0];
    match polish_region_for_export(
        &prob_eq_sc,
        &mut sys_eq,
        &mut c_eq,
        &mut r_eq,
        &mut rlo_eq,
        &mut is_lb_eq,
        1e-6,
        &mut ws_eq,
    ) {
        Ok(PolishExportOutcome::KeepRegion(res)) => {
            assert!(res <= 1e-9);
            assert!(
                (sys_eq.f_z_red[0] - orig_f0).abs() >= 4.0e-8,
                "canonical rank_eq>0 slope defect must be repaired, not silently accepted"
            );
        }
        Err(_) => {}
        other => panic!("unexpected polish outcome on eq slope defect: {other:?}"),
    }

    // Part B: Ambient-nonconvex equality-reduced mpLP (`H_orig` indefinite with `Q_2^T H_orig Q_2 = 0`
    // yet cross-term `Q_2^T H_orig Q_1 != 0`).
    // Equality: `z_0 = 2.0 + theta_0`. Objective: `0.5 * (-4 z_0^2 + 4 z_0 z_1) = -2 z_0^2 + 2 z_0 z_1`.
    // On `z_1 in [-1, 1], z_2 in [-1, 1]` with `z_0 = 2 + theta_0 > 0`, exact reduced linear cost is
    // `2*(2 + theta_0)*z_1 + 0.5*theta_1*z_2`, so `z_1* = -1` (ineq `z_1 >= -1`, i.e. row 2, active!).
    // Dropping `Q_2^T H_orig z_0` would yield zero gradient in `z_1` and miss active row 2.
    let raw_ncvx_lp = MpqpRaw {
        n: 3,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![-4.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        a: vec![
            1.0, 0.0, 0.0, // eq 0: z_0 = 2 + theta_0
            0.0, 1.0, 0.0, // ineq 0 (orig 1): z_1 <= 1
            0.0, -1.0, 0.0, // ineq 1 (orig 2): -z_1 <= 1 (i.e. z_1 >= -1)
            0.0, 0.0, 1.0, // ineq 2 (orig 3): z_2 <= 1
            0.0, 0.0, -1.0, // ineq 3 (orig 4): -z_2 <= 1
        ],
        b: vec![2.0, 1.0, 1.0, 1.0, 1.0],
        b_th: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let prob_ncvx_lp = NormalizedProblem::from_raw(&raw_ncvx_lp).expect("normalize ncvx-eq mpLP");
    assert_eq!(prob_ncvx_lp.class, ProblemClass::LinearProgram);
    assert_eq!(prob_ncvx_lp.rank_eq, 1);

    let online = OnlineSolver::from_normalized(&prob_ncvx_lp).expect("online ncvx-eq mpLP");
    let ws_lp = KktWorkspace::new(&prob_ncvx_lp);
    let mut online_ws = OnlineWorkspace::new(raw_ncvx_lp.n, raw_ncvx_lp.m);
    let th_probe = [0.25_f64, 0.4_f64];
    let st = online.solve_at_into(&th_probe, &mut online_ws);
    assert_eq!(st.status, empqp_online::OnlineStatus::Optimal);
    let mut orig_to_ineq = vec![usize::MAX; raw_ncvx_lp.m];
    for (ii, &oi) in prob_ncvx_lp.ineq_orig_indices.iter().enumerate() {
        orig_to_ineq[oi] = ii;
    }
    let expected_key = ActiveSetKey::from_indices(prob_ncvx_lp.m_ineq, &[1, 3]);
    let keys_with_th = extract_canonical_psd_keys_from_online(
        &prob_ncvx_lp,
        &orig_to_ineq,
        &online_ws,
        &ws_lp,
        Some(&th_probe),
    );
    let keys_no_th = extract_canonical_psd_keys_from_online(
        &prob_ncvx_lp,
        &orig_to_ineq,
        &online_ws,
        &ws_lp,
        None,
    );
    assert!(
        keys_with_th.contains(&expected_key),
        "theta_norm branch must preserve Q_2^T H_orig z_0 cross-term: {keys_with_th:?}"
    );
    assert!(
        keys_no_th.contains(&expected_key),
        "fallback branch must preserve Q_2^T H_orig z_0 cross-term: {keys_no_th:?}"
    );

    let sol_ncvx_lp = solve_with_settings(&raw_ncvx_lp, &SolveSettings::default());
    assert_eq!(sol_ncvx_lp.status, SolveStatus::Solved);
    let rep_ncvx_lp =
        verify_solution_with_config(&raw_ncvx_lp, &sol_ncvx_lp, &VerifyConfig::default());
    assert_eq!(
        rep_ncvx_lp.status,
        VerifyStatus::Pass,
        "ambient-nonconvex equality-reduced mpLP must verify Pass: {rep_ncvx_lp:?}"
    );
}

#[test]
fn test_eccentric_narrow_box_and_poly_domain_exact_facet_unnormalization() {
    use crate::solve_with_settings;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Part A: Single-region (`n_cr == 1`) eccentric narrow box (`|c|/s ~ 1e10`).
    let thmin_1 = [1.0e6 - 5.0e-5, 2.0e5 - 2.0e-5];
    let thmax_1 = [1.0e6 + 5.0e-5, 2.0e5 + 2.0e-5];
    let raw_1 = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![-1.0e6, -2.0e5],
        f_th: vec![1.0, 0.0, 0.0, 1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![10.0; 4],
        b_th: vec![0.0; 8],
        thmin: thmin_1.to_vec(),
        thmax: thmax_1.to_vec(),
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_1 = solve_with_settings(&raw_1, &SolveSettings::default());
    assert_eq!(sol_1.status, SolveStatus::Solved);
    assert_eq!(sol_1.n_regions, 1);
    let (a_reg1, b_reg1) = sol_1.region_halfspaces(0);
    for fi in 0..b_reg1.len() {
        let row = &a_reg1[fi * 2..(fi + 1) * 2];
        if row[0] == 1.0 && row[1] == 0.0 {
            assert_eq!(
                b_reg1[fi], thmax_1[0],
                "upper box facet must equal raw.thmax[0]"
            );
        } else if row[0] == -1.0 && row[1] == 0.0 {
            assert_eq!(
                b_reg1[fi], -thmin_1[0],
                "lower box facet must equal -raw.thmin[0]"
            );
        } else if row[0] == 0.0 && row[1] == 1.0 {
            assert_eq!(
                b_reg1[fi], thmax_1[1],
                "upper box facet must equal raw.thmax[1]"
            );
        } else if row[0] == 0.0 && row[1] == -1.0 {
            assert_eq!(
                b_reg1[fi], -thmin_1[1],
                "lower box facet must equal -raw.thmin[1]"
            );
        }
    }
    let rep_1 = verify_solution_with_config(&raw_1, &sol_1, &VerifyConfig::default());
    assert_eq!(
        rep_1.status,
        VerifyStatus::Pass,
        "single-region eccentric narrow box must verify Pass: {rep_1:?}"
    );

    // Part B: Multi-region eccentric narrow box (`|c|/s ~ 2e9`) sliced by a polyhedral domain
    // inequality `ath^T theta <= bth` with `bth ~ 1e8` active near the box corner.
    let thmin_2 = [2.5e3 - 1.0e-2, 9.95e4 - 5.0e-5];
    let thmax_2 = [2.5e3 + 1.0e-2, 9.95e4 + 5.0e-5];
    let ak = [-0.85_f64, 1005.0_f64];
    let bk = ak[0] * 2.5e3 + ak[1] * (9.95e4 + 2.0e-5);
    let ak_nrm = (ak[0] * ak[0] + ak[1] * ak[1]).sqrt();
    let expected_poly_rhs = bk / ak_nrm;

    let raw_2 = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 1,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.3, 0.3, 2.0],
        f: vec![-2.5e3, -9.95e4],
        f_th: vec![1.0, 0.0, 0.0, 1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![3.0e-3, 3.0e-3, 1.5e-5, 1.5e-5],
        b_th: vec![0.0; 8],
        thmin: thmin_2.to_vec(),
        thmax: thmax_2.to_vec(),
        ath: vec![ak[0], ak[1]],
        bth: vec![bk],
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_2 = solve_with_settings(&raw_2, &SolveSettings::default());
    assert_eq!(sol_2.status, SolveStatus::Solved);
    assert!(sol_2.n_regions >= 2);
    let mut saw_exact_poly = false;
    for r in 0..sol_2.n_regions {
        let (ar, br) = sol_2.region_halfspaces(r);
        for fi in 0..br.len() {
            let row = &ar[fi * 2..(fi + 1) * 2];
            let dot = (row[0] * ak[0] + row[1] * ak[1]) / ak_nrm;
            if (dot - 1.0).abs() <= 1e-12 {
                assert!(
                    (br[fi] - expected_poly_rhs).abs() <= 2.0 * f64::EPSILON * expected_poly_rhs.abs(),
                    "DomainPoly RHS must avoid theta_center round-trip drift: got {:.16e} vs {:.16e}",
                    br[fi],
                    expected_poly_rhs
                );
                saw_exact_poly = true;
            }
        }
    }
    assert!(
        saw_exact_poly,
        "expected exported DomainPoly facet on active polyhedral cut"
    );
    let rep_2 = verify_solution_with_config(&raw_2, &sol_2, &VerifyConfig::default());
    assert_eq!(
        rep_2.status,
        VerifyStatus::Pass,
        "multi-region eccentric narrow box + DomainPoly must verify Pass: {rep_2:?}"
    );
}

#[test]
fn test_directional_dual_shifts_overdetermined_multiscale_h_no_underestimate() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_tier2_solve::{
        compute_tier2_directional_dual_shifts, factor_tier2_qr_a_with_circuits_ws,
    };
    use empqp_core::types::MpqpRaw;

    // Part A: Overdetermined (`k = 2 < n_red = 3`) with multiscale `H = diag(1, 2^-40, 2^-40)`
    // and isotropic tiny-norm `A_act^T = 1e-5 * [[1, 1], [1, 0], [0, 1]]`.
    // The unweighted minimum-norm least-squares dual shift for `r_c = [1e-10, 0, 0]` is
    // `[1e-5 / 3, 1e-5 / 3] ~ 3.333e-6`. Applying `diag(H)^{-1/2}` weighting to `k < n_red`
    // alters the pseudoinverse and underestimates by ~1e11x; `k < n_red` must keep unweighted LS.
    let h_tiny = 2.0_f64.powi(-40);
    let raw_over = MpqpRaw {
        n: 3,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, h_tiny, 0.0, 0.0, 0.0, h_tiny],
        f: vec![0.0; 3],
        f_th: vec![1.0, 0.0, 0.0],
        a: vec![1.0e-5, 1.0e-5, 0.0, 1.0e-5, 0.0, 1.0e-5],
        b: vec![1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_over = NormalizedProblem::from_raw(&raw_over).expect("normalize overdetermined H");
    let ws_over = KktWorkspace::new(&prob_over);
    let active_over = [0usize, 1];
    let r_c = [1.0e-10, 0.0, 0.0];
    let zeros = [0.0; 3];
    let mut shifts_over = vec![f64::INFINITY; 2];
    let dir_base = compute_tier2_directional_dual_shifts(
        &prob_over,
        &active_over,
        &ws_over.pre.a_ineq_norms,
        &r_c,
        &zeros,
        &zeros,
        0.0,
        &mut shifts_over,
    )
    .expect("overdetermined unweighted directional dual shifts must succeed");
    assert!(
        dir_base.is_finite() && shifts_over[0] >= 3.0e-6 && shifts_over[1] >= 3.0e-6,
        "k < n_red must match unweighted pseudoinverse (~3.33e-6) without D_z underestimate: base={dir_base:.3e}, shifts={shifts_over:?}"
    );

    // Part B: Square (`k == n_red == 3`) multiscale vertex (`H_ii = 2^-80`, `s1 = 2^-40 < 1e-10`)
    // triggers the column-balanced `D_z` QR fallback and uses exact algebraic identity
    // `(D_z A_act^T)^{-1} D_z == (A_act^T)^{-1}` cleanly without loss of precision.
    let h_sq_tiny = 2.0_f64.powi(-80);
    let s1 = 2.0_f64.powi(-40);
    let raw_sq = MpqpRaw {
        n: 3,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, h_sq_tiny, 0.0, 0.0, 0.0, h_sq_tiny],
        f: vec![0.0; 3],
        f_th: vec![1.0, 0.0, 0.0],
        a: vec![1.0, s1, 0.0, 1.0, 0.0, s1, 0.0, s1, s1],
        b: vec![1.0; 3],
        b_th: vec![0.0; 3],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_sq = NormalizedProblem::from_raw(&raw_sq).expect("normalize square multiscale H");
    let mut ws_sq = KktWorkspace::new(&prob_sq);
    let active_sq = [0usize, 1, 2];
    let qr_sq = factor_tier2_qr_a_with_circuits_ws(
        &prob_sq,
        Some(&ws_sq.pre.a_ineq_norms),
        &active_sq,
        true,
        1e-10,
        &mut ws_sq.tier2,
        None,
    );
    assert!(
        qr_sq.as_ref().is_ok_and(|&r| r > 0.1),
        "square k == n_red multiscale vertex must factor cleanly, got {qr_sq:?}"
    );
    let r_c_sq = [1.0e-15, 1.0e-15 * s1, 1.0e-15 * s1];
    let mut shifts_sq = vec![f64::INFINITY; 3];
    let base_sq = compute_tier2_directional_dual_shifts(
        &prob_sq,
        &active_sq,
        &ws_sq.pre.a_ineq_norms,
        &r_c_sq,
        &zeros,
        &zeros,
        0.0,
        &mut shifts_sq,
    )
    .expect("square k == n_red column-balanced directional dual shifts must succeed");
    assert!(
        base_sq < 1.0e-12 && shifts_sq.iter().all(|&v| v.is_finite() && v < 1.0e-12),
        "square k == n_red D_z shift must remain tight: base={base_sq:.3e}, shifts={shifts_sq:?}"
    );
}

#[test]
fn test_psd_export_diagonal_weakly_active_ball_primal_and_canonical_small_row_dual_risk() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::psd::{certify_psd_region_for_export, evaluate_psd_active_set};
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass};

    let mut prof = crate::prof::PhaseProfiler::new();

    // Part A: Weakly active (`lambda_r == 0`) constraint on canonical `[-1, 1]^2` with
    // `sys.q_rows > 0` intact. With `z_1 in [0.5, 1.5]`, Row 3 (`-z_1 <= -0.5`) is the unique
    // minimum-norm `w`-canonical secondary cone (`z_1 = 0.5, lambda_3 == 0`). Primal violation
    // `d_3(theta) = -1e-8 + 2e-8 * (theta_0 + theta_1)` is `<= 0` at center `(0, 0)` and all
    // 4 axial poles `(+-0.5, 0), (0, +-0.5)`, yet reaches `+4.142e-9` (`ball_primal = 1.66e-9
    // > 1e-9`) at diagonal `(0.5/sqrt(2), 0.5/sqrt(2))`.
    let raw_wa = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.8, 0.8, 1.5, -0.5],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_wa = NormalizedProblem::from_raw(&raw_wa).expect("normalize weakly active PSD");
    assert_eq!(prob_wa.class, ProblemClass::PositiveSemidefiniteQp);
    let mut ws_wa = KktWorkspace::new(&prob_wa);
    let key_wa = ActiveSetKey::from_indices(prob_wa.m_ineq, &[3]);
    let mut sys_wa = match evaluate_psd_active_set(&prob_wa, &key_wa, 1e-6, &mut ws_wa, &mut prof) {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated weakly active PSD region, got {other:?}"),
    };
    assert!(sys_wa.q_rows > 0, "must keep non-empty sys.a_rows");
    sys_wa.g_z_red[1] = 0.5 + 1.0e-8;
    sys_wa.f_z_red[2] = -2.0e-8;
    sys_wa.f_z_red[3] = -2.0e-8;
    let mut c_wa = CenterVec::from_slice(&[0.0, 0.0]);
    let mut r_wa = 0.5;
    let mut rlo_wa = 0.5;
    let mut is_lb_wa = false;
    let cert_wa = certify_psd_region_for_export(
        &prob_wa,
        &mut sys_wa,
        &mut c_wa,
        &mut r_wa,
        &mut rlo_wa,
        &mut is_lb_wa,
        1e-6,
        &mut ws_wa,
    );
    assert!(
        cert_wa.is_err(),
        "diagonal ball_primal violation on weakly active row must be rejected, got {cert_wa:?}"
    );

    // Part B: Inactive constraint with diagonal violation (`<= 0` at center & all 4 axial poles,
    // `+4.142e-9` on diagonal) while active row 3 has exact `d_3(theta) == 0`. Both when
    // flagged as dropped-near-const (`psd_inact_dropped_near_const = true`) and when large
    // `||u_i||_2` amplifies unit slack margin error (`max_err * ||u_i||_2 > 2e-10`),
    // `certify_psd_region_for_export` must not bypass `ball_primal` and must reject (`Err`).
    let raw_in = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0],
        b: vec![0.8, 0.8, 1.5, -0.5, -0.5 + 1.0e-8],
        b_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0e-8, -2.0e-8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_in = NormalizedProblem::from_raw(&raw_in).expect("normalize inactive-skip PSD");
    let mut ws_in = KktWorkspace::new(&prob_in);
    let sys_base_in = match evaluate_psd_active_set(&prob_wa, &key_wa, 1e-6, &mut ws_wa, &mut prof)
    {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated base PSD region, got {other:?}"),
    };
    for case in 0..3usize {
        let mut sys_in = sys_base_in.clone();
        sys_in.active_ineq = vec![3];
        assert!(sys_in.q_rows > 0);
        if case == 0 {
            sys_in.psd_inact_dropped_near_const = true;
        } else if case == 1 {
            // Tight slack (`s_nom == r_in == 0.5`) with large `||u_i||_2 = 1e5` amplifies unit
            // rounding margin (`pad_s * 1e5 ~ 2.1e-9 > 2e-10`), forbidding primal fast-skip.
            sys_in.psd_inact_dropped_near_const = false;
            sys_in.b_rhs[0] = 0.5;
            sys_in.psd_max_inact_u_norm = 1.0e5;
            sys_in.psd_max_inact_raw_err = 0.0;
        } else {
            // Large unnormalized forward error (`raw_err = 1e-6 > 2e-10`) forbids primal fast-skip.
            sys_in.psd_inact_dropped_near_const = false;
            sys_in.psd_max_inact_u_norm = 1.0;
            sys_in.psd_max_inact_raw_err = 1.0e-6;
        }
        let mut c_in = CenterVec::from_slice(&[0.0, 0.0]);
        let mut r_in = 0.5;
        let mut rlo_in = 0.5;
        let mut is_lb_in = false;
        let cert_in = certify_psd_region_for_export(
            &prob_in,
            &mut sys_in,
            &mut c_in,
            &mut r_in,
            &mut rlo_in,
            &mut is_lb_in,
            1e-6,
            &mut ws_in,
        );
        assert!(
            cert_in.is_err(),
            "inactive diagonal ball_primal violation (case {case}) must not be bypassed, got {cert_in:?}"
        );
    }

    // Part C: Canonical box `[-1, 1]^2` (`is_zero_theta_center && all_free_theta_scale_pow2`)
    // with tiny-norm active row `||a_3||_2 = 1e-6`. Stored `lam == 0` satisfies center/pole
    // stationarity to `5.7e-15`, yet primal-reconstructed dual is `-2.0e-8` (`ball_dual = 5.7e-9
    // > 1e-9`). Canonical-box `small_row_dual_risk` must escalate and reject fail-closed.
    let raw_sr_zero = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0e-6, 0.0, -1.0e-6],
        b: vec![0.8, 0.8, 1.5e-6, -0.5e-6],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_sr_zero =
        NormalizedProblem::from_raw(&raw_sr_zero).expect("normalize zero-grad tiny-row PSD");
    let mut ws_sr_zero = KktWorkspace::new(&prob_sr_zero);
    let key_sr = ActiveSetKey::from_indices(prob_sr_zero.m_ineq, &[3]);
    let mut sys_sr =
        match evaluate_psd_active_set(&prob_sr_zero, &key_sr, 1e-6, &mut ws_sr_zero, &mut prof) {
            KktEvalResult::Evaluated { sys, .. } => sys,
            other => panic!("expected evaluated canonical tiny-row PSD region, got {other:?}"),
        };
    assert!(
        sys_sr.q_rows > 0,
        "canonical tiny-row region must have non-empty sys.a_rows"
    );
    let mut raw_sr = raw_sr_zero;
    raw_sr.f[1] = -2.0e-14;
    let prob_sr = NormalizedProblem::from_raw(&raw_sr).expect("normalize canonical tiny-row PSD");
    assert!(prob_sr.is_zero_theta_center && prob_sr.all_free_theta_scale_pow2);
    let mut ws_sr = KktWorkspace::new(&prob_sr);
    sys_sr.g_lam[0] = 0.0;
    sys_sr.f_lam.fill(0.0);
    let mut c_sr = CenterVec::from_slice(&[0.0, 0.0]);
    let mut r_sr = 0.5;
    let mut rlo_sr = 0.5;
    let mut is_lb_sr = false;
    let cert_sr = certify_psd_region_for_export(
        &prob_sr,
        &mut sys_sr,
        &mut c_sr,
        &mut r_sr,
        &mut rlo_sr,
        &mut is_lb_sr,
        1e-6,
        &mut ws_sr,
    );
    assert!(
        cert_sr.is_err(),
        "canonical-box tiny-norm active row with negative reconstructed dual must be rejected, got {cert_sr:?}"
    );
}

#[test]
fn test_presolve_non_pow2_dedup_preserves_tighter_eccentric_shifted_rhs() {
    use crate::presolve::presolve_dedup_identical_ineq;
    use crate::solve_with_settings;
    use empqp_core::types::{MpqpRaw, ProblemClass, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Eccentric box `theta in [1e10, 1e10 + 1]`:
    // Row 0: `3 z - 3 theta <= -3e10 + 2 * 2^-18` (shifted `b_ineq ~ 1.5 + 7.63e-6`, looser)
    // Row 1: `z - theta <= -1e10`                 (shifted `b_ineq = 0.5`, tighter by ~2.54e-6)
    // Unshifted `raw.b` differs by only ~2.5e-16 relative to `3e10`, yet shifted `prob.b_ineq`
    // differs by `7.63e-6`. Non-pow2 dedup must NOT drop tighter Row 1 (both mpLP and SPD).
    let eps_rhs = 2.0 * 2.0_f64.powi(-18);
    for &is_lp in &[true, false] {
        let raw = MpqpRaw {
            n: 1,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![if is_lp { 0.0 } else { 2.0 }],
            f: vec![if is_lp { -1.0 } else { -2.0 }],
            f_th: vec![0.0],
            a: vec![3.0, 1.0, -1.0],
            b: vec![-3.0e10 + eps_rhs, -1.0e10, 10.0],
            b_th: vec![3.0, 1.0, 0.0],
            thmin: vec![1.0e10],
            thmax: vec![1.0e10 + 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let mut prob = NormalizedProblem::from_raw(&raw).expect("normalize eccentric dedup");
        assert_eq!(
            prob.class,
            if is_lp {
                ProblemClass::LinearProgram
            } else {
                ProblemClass::StrictConvexQp
            }
        );
        let dropped = presolve_dedup_identical_ineq(&mut prob);
        assert_eq!(
            dropped, 0,
            "is_lp={is_lp}: eccentric shifted-RHS non-pow2 pair must not drop tighter row 1"
        );
        assert_eq!(prob.m_ineq, 3);
        let sol = solve_with_settings(&raw, &SolveSettings::default());
        assert_eq!(sol.status, SolveStatus::Solved);
        let rep = verify_solution_with_config(&raw, &sol, &VerifyConfig::default());
        assert_eq!(
            rep.status,
            VerifyStatus::Pass,
            "is_lp={is_lp}: eccentric non-pow2 shifted-RHS problem must verify Pass: {rep:?}"
        );
    }

    // Control: genuinely identical non-pow2 scaled pair on the same eccentric box (zero shifted
    // discrepancy `prob.b_ineq[0] == 3 * prob.b_ineq[1]`) must still deduplicate cleanly.
    let raw_exact = MpqpRaw {
        n: 1,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0],
        f: vec![-1.0],
        f_th: vec![0.0],
        a: vec![3.0, 1.0, -1.0],
        b: vec![-3.0e10, -1.0e10, 10.0],
        b_th: vec![3.0, 1.0, 0.0],
        thmin: vec![1.0e10],
        thmax: vec![1.0e10 + 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let mut prob_exact =
        NormalizedProblem::from_raw(&raw_exact).expect("normalize exact eccentric");
    assert_eq!(
        presolve_dedup_identical_ineq(&mut prob_exact),
        1,
        "exact non-pow2 scaled duplicate on eccentric box must still deduplicate"
    );
}

#[test]
fn test_psd_export_centered_non_pow2_box_primal_and_stat_dual_drift() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::psd::{certify_psd_region_for_export, evaluate_psd_active_set};
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass};

    let mut prof = crate::prof::PhaseProfiler::new();

    // Part A: Centered non-pow2 box `[-3, 3]` (`is_zero_theta_center == true`,
    // `all_free_theta_scale_pow2 == false`) mpLP with `b_th ~ 1.29e10` whose reduced-space law
    // satisfies `d_red(theta_norm) == 0` identically, yet exporting `f_orig = fl(f_z_red / 3.0)`
    // introduces a 5.72e-6 quantization drift (`ball_primal = 1.43e-6 >> 1e-9` at `center = [0.0]`,
    // `s_p_c = 2.0`). Must escalate via `non_canonical_box` to 106-bit original-space check
    // and reject fail-closed (`Err`).
    let bth0 = 1.5 * 2.0_f64.powi(33) + 2.0 * 2.0_f64.powi(-19);
    let raw_lp = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0],
        f: vec![-1.0],
        f_th: vec![0.0],
        a: vec![1.0, -1.0],
        b: vec![0.0, 1.0],
        b_th: vec![bth0, -bth0],
        thmin: vec![-3.0],
        thmax: vec![3.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_lp = NormalizedProblem::from_raw(&raw_lp).expect("normalize centered non-pow2 mpLP");
    assert_eq!(prob_lp.class, ProblemClass::LinearProgram);
    assert!(prob_lp.is_zero_theta_center && !prob_lp.all_free_theta_scale_pow2);
    let mut ws_lp = KktWorkspace::new(&prob_lp);
    let key_lp = ActiveSetKey::from_indices(prob_lp.m_ineq, &[0]);
    let mut sys_lp = match evaluate_psd_active_set(&prob_lp, &key_lp, 1e-6, &mut ws_lp, &mut prof) {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated centered non-pow2 mpLP, got {other:?}"),
    };
    assert!(sys_lp.q_rows > 0);
    let err_orig = ((prob_lp.b_th_ineq[0] / 3.0_f64) - bth0).abs() * 3.0_f64;
    assert!(
        err_orig > 1.0e-6,
        "expected measurable /3.0 quantization drift, got err_orig={err_orig:.3e}"
    );
    let mut c_lp = CenterVec::from_slice(&[0.0]);
    let mut r_lp = 0.5;
    let mut rlo_lp = 0.5;
    let mut is_lb_lp = false;
    let cert_lp = certify_psd_region_for_export(
        &prob_lp,
        &mut sys_lp,
        &mut c_lp,
        &mut r_lp,
        &mut rlo_lp,
        &mut is_lb_lp,
        1e-6,
        &mut ws_lp,
    );
    assert!(
        cert_lp.is_err(),
        "centered non-pow2 box mpLP with /3 quantization ball_primal >> 1e-9 must fail closed, got {cert_lp:?}"
    );

    // Part B: Centered non-pow2 box `[-3, 3]` PSD (`H = diag(2, 0)`, `f = 0`, `f_th = 0`,
    // `s_d_ball = 3.0`) with tiny-norm active row `||a_0||_2 = 2^-15 ~ 3.05e-5` and
    // `sys.q_rows > 0` intact. At `x_b = 1.5 * 2^30 + 2^-22`, `f_orig = fl(fl(3*x_b)/3) == x_b`
    // has ZERO primal drift (`ball_primal == 0`), and reduced-space center/pole KKT residual is
    // zero (`exported_law == None`), yet exact 106-bit `H * (z_exp - z_red)` creates
    // `ball_stat = 1.27e-7 >> 1e-9` (`ball_dual` shift `~ 4.17e-3 >> 1e-9`). Must NOT pass
    // `pole_ball_certified` and must reject fail-closed (`Err`).
    let a0 = 2.0_f64.powi(-15);
    let x_b = 1.5 * 2.0_f64.powi(30) + 2.0_f64.powi(-22);
    let raw_psd_unit = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![-a0, 0.0, a0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.0, a0 * 10.0, 1.5, -0.5],
        b_th: vec![-a0, a0, 0.0, 0.0],
        thmin: vec![-3.0],
        thmax: vec![3.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_psd_unit =
        NormalizedProblem::from_raw(&raw_psd_unit).expect("normalize unit centered non-pow2 PSD");
    let mut ws_psd_unit = KktWorkspace::new(&prob_psd_unit);
    let key_psd = ActiveSetKey::from_indices(prob_psd_unit.m_ineq, &[0, 3]);
    let mut sys_psd = match evaluate_psd_active_set(
        &prob_psd_unit,
        &key_psd,
        1e-6,
        &mut ws_psd_unit,
        &mut prof,
    ) {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated unit centered non-pow2 PSD, got {other:?}"),
    };
    assert!(sys_psd.q_rows > 0);
    let raw_psd = MpqpRaw {
        b: vec![0.0, a0 * 1.0e10, 1.5, -0.5],
        b_th: vec![-a0 * x_b, a0 * x_b, 0.0, 0.0],
        ..raw_psd_unit
    };
    let prob_psd = NormalizedProblem::from_raw(&raw_psd).expect("normalize centered non-pow2 PSD");
    assert_eq!(prob_psd.class, ProblemClass::PositiveSemidefiniteQp);
    assert!(prob_psd.is_zero_theta_center && !prob_psd.all_free_theta_scale_pow2);
    let mut ws_psd = KktWorkspace::new(&prob_psd);
    // Exact reduced KKT law for `raw_psd` (0.0 residual at reduced center & poles since `a0 = 2^-15`),
    // while exported `f_orig[0] = fl((3 * x_b) / 3)` incurs exact 106-bit `H * (z_exp - z_red)`
    // stationarity drift `ball_stat = 1.59e-7 >> 1e-9`.
    let fz0 = 3.0_f64 * x_b;
    sys_psd.g_z_red = vec![0.0, 0.5];
    sys_psd.f_z_red = vec![fz0, 0.0];
    sys_psd.g_lam = vec![0.0, 0.0];
    sys_psd.f_lam = vec![2.0 * fz0 / a0, 0.0];
    let mut c_psd = CenterVec::from_slice(&[0.5]);
    let mut r_psd = 0.5;
    let mut rlo_psd = 0.5;
    let mut is_lb_psd = false;
    let cert_psd = certify_psd_region_for_export(
        &prob_psd,
        &mut sys_psd,
        &mut c_psd,
        &mut r_psd,
        &mut rlo_psd,
        &mut is_lb_psd,
        1e-6,
        &mut ws_psd,
    );
    assert!(
        cert_psd.is_err(),
        "centered non-pow2 box PSD with H*(z_exp-z_red) export drift must fail closed, got {cert_psd:?}"
    );
}

#[test]
fn test_psd_reduced_fallback_checks_active_ball_complementarity() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::psd::{certify_psd_region_for_export, evaluate_psd_active_set};
    use empqp_core::lp::CenterVec;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, ProblemClass};

    // Canonical box `[-1, 1]^8` mpLP (`n = 1, m = 2, p = 8, n_eq = 0`):
    // Active row 0: `1e-3 * z <= 0.5e-3` (`z* = 0.5`, `lam_0 = 2000.0`, `s_p_c = 1.5`, `s_d_ball = 3.0`).
    // Perturb `f_z_red` so `d_0(theta) = sum_{t=0..7} 3e-12 * theta_t`:
    //   - Center (`0`): `d_0 = 0`, `comp = 0`
    //   - All 16 axial poles (`+-0.5 e_t`): `comp = 2000 * 1.5e-12 / 4.5 = 6.67e-10 <= 1e-9`
    //   - Ball primal: `sqrt(8) * 3e-12 * 0.5 / 1.5 = 2.83e-12 << 2e-10`
    //   - Ball complementarity on diagonal: `2000 * sqrt(8) * 3e-12 * 0.5 / 4.5 = 1.89e-9 > 1e-9`.
    // When `psd_primal_ball_fast_certified` escalates into `psd_reduced_ball_stat_dual_fast`,
    // `ball_comp` must NOT be omitted and `certify_psd_region_for_export` must reject (`Err`).
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 8,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![0.0],
        f: vec![-2.0],
        f_th: vec![0.0; 8],
        a: vec![1.0e-3, -1.0],
        b: vec![0.5e-3, 0.5],
        b_th: vec![0.0; 16],
        thmin: vec![-1.0; 8],
        thmax: vec![1.0; 8],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize 8D complementarity mpLP");
    assert_eq!(prob.class, ProblemClass::LinearProgram);
    assert!(prob.is_zero_theta_center && prob.all_free_theta_scale_pow2);
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = crate::prof::PhaseProfiler::new();
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0]);
    let mut sys = match evaluate_psd_active_set(&prob, &key, 1e-6, &mut ws, &mut prof) {
        KktEvalResult::Evaluated { sys, .. } => sys,
        other => panic!("expected evaluated 8D mpLP region, got {other:?}"),
    };
    assert!(sys.q_rows > 0);
    sys.g_z_red[0] = 0.5;
    for v in &mut sys.f_z_red[..8] {
        *v = 3.0e-9;
    }
    let mut c = CenterVec::from_slice(&[0.0; 8]);
    let mut r = 0.5;
    let mut rlo = 0.5;
    let mut is_lb = false;
    let cert = certify_psd_region_for_export(
        &prob, &mut sys, &mut c, &mut r, &mut rlo, &mut is_lb, 1e-6, &mut ws,
    );
    assert!(
        cert.is_err(),
        "8D diagonal active complementarity violation (1.89e-9 > 1e-9) must be rejected fail-closed, got {cert:?}"
    );
}

#[test]
fn test_presolve_dedup_alias_resolves_dropped_low_index_with_zero_slack_comb() {
    use crate::engine::{solve_explicit, solve_with_settings};
    use crate::graph::build_orig_to_ineq;
    use crate::presolve::presolve_dedup_identical_ineq_with_aliases;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{EvalStatus, MpqpRaw, SolveSettings, SolveStatus};
    use empqp_online::{ExplicitEvaluator, OnlineSolver, OnlineStatus, OnlineWorkspace};

    // Row 0 (`orig_lo`) and Row 2 (`orig_hi`, alpha = 3.0) are positively scaled duplicates whose
    // shifted RHS is 1 ULP tighter on Row 2 (`diff_b < 0`), so presolve drops Row 0 and retains Row 2.
    // Rows 3 and 4 are exact zero-slack nonnegative combinations of Rows 0 and 1, causing raw tight-set
    // fallback to fail LICQ if `orig_to_ineq[0]` is not aliased to Row 2's surviving presolved index.
    let b2_tighter = -3.0 - 3.0 * f64::EPSILON;
    let raw = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![100.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0; 4],
        a: vec![
            1.0, 1.0, // row 0: z0 + z1 <= -1 + 0.3 th0
            1.0, -1.0, // row 1: z0 - z1 <= -1 + 0.3 th1
            3.0, 3.0, // row 2: 3 * row 0 (1 ULP tighter)
            3.0, 1.0, // row 3: 2 * row 0 + row 1 (exact zero-slack comb)
            3.0, -1.0, // row 4: row 0 + 2 * row 1 (exact zero-slack comb)
        ],
        b: vec![-1.0, -1.0, b2_tighter, -3.0, -3.0],
        b_th: vec![
            0.3, 0.0, // row 0
            0.0, 0.3, // row 1
            0.9, 0.0, // row 2
            0.6, 0.3, // row 3
            0.3, 0.6, // row 4
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let mut prob = NormalizedProblem::from_raw(&raw).expect("normalize scaled-dup comb QP");
    let (n_dropped, aliases) = presolve_dedup_identical_ineq_with_aliases(&mut prob);
    assert_eq!(n_dropped, 1, "must drop exactly the looser low-index row 0");
    assert_eq!(
        aliases,
        vec![(0, 2)],
        "alias must map dropped row 0 -> surviving row 2"
    );
    assert!(!prob.ineq_orig_indices.contains(&0));
    assert!(prob.ineq_orig_indices.contains(&2));
    let orig_to_ineq = build_orig_to_ineq(&prob, &aliases);
    assert_ne!(orig_to_ineq[0], usize::MAX);
    assert_eq!(orig_to_ineq[0], orig_to_ineq[2]);

    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    let n_cr = sol.n_regions;
    assert!(n_cr >= 1, "must solve cleanly with >= 1 regions");

    let eval = ExplicitEvaluator::new(sol);
    let online = OnlineSolver::from_raw(&raw).expect("build online solver");
    let mut ows = OnlineWorkspace::default();
    for th in [[0.0, 0.0], [-0.5, 0.5], [0.7, -0.4]] {
        let onl = online.solve_at_into(&th, &mut ows);
        assert_eq!(onl.status, OnlineStatus::Optimal);
        let ev = eval.evaluate(&th);
        assert_eq!(ev.status, EvalStatus::HitExplicit);
        for j in 0..2 {
            assert!(
                (ev.z[j] - onl.z[j]).abs() <= 1e-9,
                "explicit vs online mismatch at {th:?}: {:?} vs {:?}",
                ev.z,
                onl.z
            );
        }
    }

    let settings_dd = SolveSettings {
        decomp_budget: 4,
        ..SolveSettings::default()
    };
    let sol_dd = solve_with_settings(&raw, &settings_dd);
    assert_eq!(sol_dd.status, SolveStatus::Solved);
    assert_eq!(sol_dd.n_regions, n_cr);
}

#[test]
fn test_zero_a_parameter_cut_slit_cheb_ball_and_no_silent_empty_solved() {
    use crate::engine::{solve_explicit, solve_joint_feasibility_cheb_ball_adaptive};
    use empqp_core::lp::LpStatus;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{EvalStatus, MpqpRaw, SolveStatus};
    use empqp_online::{ExplicitEvaluator, OnlineSolver, OnlineStatus, OnlineWorkspace};

    let build_slit = |half_width: f64| -> MpqpRaw {
        let delta = half_width * 2.0_f64.sqrt();
        let b4_tighter = -3.0 - 3.0 * f64::EPSILON;
        MpqpRaw {
            n: 2,
            m: 7,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![100.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0; 4],
            a: vec![
                0.0, 0.0, // row 0: zero-A cut: th0 + th1 <= 0.5 + delta
                0.0, 0.0, // row 1: zero-A cut: -th0 - th1 <= -0.5 + delta
                1.0, 1.0, // row 2: z0 + z1 <= -1 + 0.3 th0
                1.0, -1.0, // row 3: z0 - z1 <= -1 + 0.3 th1
                3.0, 3.0, // row 4: 3 * row 2 (1 ULP tighter, drops row 2)
                3.0, 1.0, // row 5: 2 * row 2 + row 3 (zero-slack comb)
                3.0, -1.0, // row 6: row 2 + 2 * row 3 (zero-slack comb)
            ],
            b: vec![
                0.5 + delta,
                -0.5 + delta,
                -1.0,
                -1.0,
                b4_tighter,
                -3.0,
                -3.0,
            ],
            b_th: vec![
                -1.0, -1.0, // row 0: -(-1,-1).th = th0 + th1 <= 0.5 + delta
                1.0, 1.0, // row 1: -(1,1).th = -th0 - th1 <= -0.5 + delta
                0.3, 0.0, // row 2
                0.0, 0.3, // row 3
                0.9, 0.0, // row 4
                0.6, 0.3, // row 5
                0.3, 0.6, // row 6
            ],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        }
    };

    // Part A: full-dimensional narrow oblique slit (`half_width = 2e-4 >> r_cut`) bounded by
    // zero-`A` parameter cuts with `k_center = (0, 0)` infeasible.
    let w = 2.0e-4;
    let raw = build_slit(w);
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize narrow zero-A slit");
    let (st, th_ball, r_ball) =
        solve_joint_feasibility_cheb_ball_adaptive(&prob, None).expect("joint cheb LP result");
    assert_eq!(st, LpStatus::Optimal);
    assert!(
        ((th_ball[0] + th_ball[1]) - 0.5).abs() <= 1e-6,
        "zero-A slit Chebyshev center must sit strictly inside slit, got {th_ball:?}"
    );
    assert!(
        (r_ball - w).abs() <= 1e-5,
        "zero-A slit Chebyshev radius must reflect slit half-width {w:.3e}, got {r_ball:.3e}"
    );

    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 1,
        "full-dimensional zero-A slit must never silently return Solved(0)"
    );
    let eval = ExplicitEvaluator::new(sol);
    let online = OnlineSolver::from_raw(&raw).expect("build slit online solver");
    let mut ows = OnlineWorkspace::default();
    for th in [[0.25, 0.25], [0.6, -0.1], [-0.1, 0.6]] {
        let onl = online.solve_at_into(&th, &mut ows);
        assert_eq!(onl.status, OnlineStatus::Optimal);
        let ev = eval.evaluate(&th);
        assert_eq!(ev.status, EvalStatus::HitExplicit);
        for j in 0..2 {
            assert!(
                (ev.z[j] - onl.z[j]).abs() <= 1e-9,
                "slit explicit vs online mismatch at {th:?}: {:?} vs {:?}",
                ev.z,
                onl.z
            );
        }
    }

    // Part B: genuine zero-measure slit (`half_width = 0.0`) must still cleanly certify `Solved(0)`.
    let raw_zm = build_slit(0.0);
    let sol_zm = solve_explicit(&raw_zm);
    assert_eq!(
        sol_zm.status,
        SolveStatus::Solved,
        "zero-measure slit must remain Solved(0), got {:?}",
        sol_zm.status
    );
    assert_eq!(sol_zm.n_regions, 0);
}

#[test]
fn test_v101_straddling_rcut_strict_vs_safe_continuation() {
    use crate::{solve_with_settings, solve_with_sink, CountOnlySink};
    use empqp_core::types::{MpqpRaw, RegionFlags, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // Construct an oblique SPD mpQP (`H` rotated so diagonal primal equilibration does NOT fire)
    // with `cond(H) = 1e12..1e13` (`lam_big`, `lam_small = 1.0`, so `f64` seeding succeeds while
    // `v1^T z*(th) = (1/lam_big) (v1^T th)` has tiny gradient `1/lam_big >> input_slope_quant`),
    // causing `err_norm = raw_err / norm` to inflate `[r_lower_64, r_upper_64]` across `r_cut = 1e-6`.
    let build_straddle = |lam_big: f64, half_w: f64, add_infeas_shadow_row: bool| -> MpqpRaw {
        let (c, s) = (0.6_f64, 0.8_f64);
        let lam_small = 1.0_f64;
        let h00 = lam_big * c * c + lam_small * s * s;
        let h01 = (lam_big - lam_small) * c * s;
        let h11 = lam_big * s * s + lam_small * c * c;
        // `-F_th = v1 v1^T + v2 v2^T = I` => unconstrained `z*(th) = (1/lam_big)(v1^T th) v1 + (v2^T th) v2`.
        let ft00 = -1.0_f64;
        let ft01 = 0.0_f64;
        let ft11 = -1.0_f64;
        let inv_l = 1.0 / lam_big;
        let mut a = vec![c, s, -c, -s, -s, c, s, -c];
        let mut b = vec![(0.2 + half_w) * inv_l, (-0.2 + half_w) * inv_l, 0.5, 0.5];
        let mut b_th = vec![0.0; 8];
        if add_infeas_shadow_row {
            // A feasible-domain shadow constraint slightly behind row 0 (`1e-7` deeper in theta,
            // with tiny `b_th` tilt so presolve does not dedup it as identical) whose singleton
            // active set `{4}` is nominally infeasible (`r_nom < 0`) while error inflation pushes
            // `r_upper >= r_cut`.
            a.extend_from_slice(&[c, s]);
            b.push((0.2 + half_w + 1e-7) * inv_l);
            b_th.extend_from_slice(&[0.0, 1e-21]);
        }
        MpqpRaw {
            n: 2,
            m: b.len(),
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![h00, h01, h01, h11],
            f: vec![0.0, 0.0],
            f_th: vec![ft00, ft01, ft01, ft11],
            a,
            b,
            b_th,
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        }
    };

    let r_cut = 1e-6_f64;
    let mut s_strict = SolveSettings::with_min_radius(r_cut);
    s_strict.strict_radius_cut = true;

    // Pick a stiffness in `[1e12, 5e13]` that hits `renders r_cut=` on strict mode.
    let mut lam_hit = None;
    for &lam in &[1e12_f64, 3e12, 1e13, 3e13, 5e13] {
        let probe = build_straddle(lam, 2.0 * r_cut, false);
        let sol = solve_with_settings(&probe, &s_strict);
        if matches!(
            &sol.status,
            SolveStatus::NumericalError { reason } if reason.contains("renders r_cut=")
        ) {
            lam_hit = Some(lam);
            break;
        }
    }
    let lam_big = lam_hit.expect("must find stiffness hitting 'renders r_cut=' in strict mode");

    // Case A: nominal feasible slab of half-width `2e-6 >= r_cut`, straddling `[r_lo, r_hi]`.
    let raw_ca = build_straddle(lam_big, 2.0 * r_cut, false);
    let sol_ca_strict = solve_with_settings(&raw_ca, &s_strict);
    assert!(
        matches!(
            &sol_ca_strict.status,
            SolveStatus::NumericalError { reason } if reason.contains("renders r_cut=")
        ),
        "strict_radius_cut=true must fail closed with 'renders r_cut=' NumericalError, got {:?}",
        sol_ca_strict.status
    );

    // Default `strict_radius_cut = false` must succeed across 1T, MT, and domain_decomp!
    let mut ref_kept_count: Option<usize> = None;
    for (threads, decomp_budget) in [(1usize, 0usize), (4, 0), (1, 2), (4, 2)] {
        let mut s_safe = SolveSettings::with_min_radius(r_cut);
        s_safe.strict_radius_cut = false;
        s_safe.threads = threads;
        s_safe.decomp_budget = decomp_budget;
        let sol_safe = solve_with_settings(&raw_ca, &s_safe);
        assert_eq!(
            sol_safe.status,
            SolveStatus::Solved,
            "Case A (threads={threads}, budget={decomp_budget}) must solve cleanly, got {:?}",
            sol_safe.status
        );
        assert!(
            sol_safe.diagnostics.n_ambiguous_radius_kept > 0
                && sol_safe.diagnostics.n_ambiguous_radius_kept <= sol_safe.n_regions,
            "Case A (threads={threads}, budget={decomp_budget}) must have 0 < n_ambiguous_radius_kept <= n_regions, got {:?}",
            sol_safe.diagnostics
        );
        if let Some(expected_kept) = ref_kept_count {
            assert_eq!(
                sol_safe.diagnostics.n_ambiguous_radius_kept, expected_kept,
                "Case A (threads={threads}, budget={decomp_budget}) transactional n_ambiguous_radius_kept must match 1T baseline without rollback inflation"
            );
        } else {
            ref_kept_count = Some(sol_safe.diagnostics.n_ambiguous_radius_kept);
        }
        assert!(
            sol_safe.diagnostics.max_kkt_residual <= 1e-9,
            "max_kkt_residual={:e}",
            sol_safe.diagnostics.max_kkt_residual
        );
        assert!(
            sol_safe
                .region_flags
                .iter()
                .any(|&f| RegionFlags(f).contains(RegionFlags::IS_RADIUS_LOWER_BOUND)),
            "keep-biased ambiguous region must carry IS_RADIUS_LOWER_BOUND"
        );
        let rep = verify_solution_with_config(&raw_ca, &sol_safe, &VerifyConfig::default());
        assert_eq!(
            rep.status,
            VerifyStatus::Pass,
            "Case A (threads={threads}, budget={decomp_budget}) verify failed: {:?}",
            rep.fail_reasons
        );
        assert!(rep.max_kkt_err <= 1e-9);

        // Also check CountOnlySink & LipschitzSink transactional diagnostic propagation.
        let mut cs = CountOnlySink::new();
        let (st_c, _, diag_c) = solve_with_sink(&raw_ca, &s_safe, &mut cs);
        assert_eq!(st_c, SolveStatus::Solved);
        assert_eq!(cs.n_regions, sol_safe.n_regions);
        assert_eq!(
            diag_c.n_ambiguous_radius_kept,
            sol_safe.diagnostics.n_ambiguous_radius_kept
        );
        assert!(diag_c.n_ambiguous_radius_kept <= cs.n_regions);

        let mut ls = crate::sinks::LipschitzSink::new(2, 2);
        let (st_l, _, diag_l) = solve_with_sink(&raw_ca, &s_safe, &mut ls);
        assert_eq!(st_l, SolveStatus::Solved);
        assert_eq!(ls.n_regions, sol_safe.n_regions);
        assert_eq!(
            diag_l.n_ambiguous_radius_kept,
            sol_safe.diagnostics.n_ambiguous_radius_kept
        );
        assert!(diag_l.n_ambiguous_radius_kept <= ls.n_regions);
    }

    // Case B: genuinely feasible QP with a thin sandwiched unconstrained sliver (`half_w = 2e-7 < r_cut`)
    // whose error-inflated `r_upper >= r_cut` straddles `r_cut` (plus infeasible shadow row for Case B2).
    let raw_cb = build_straddle(lam_big, 2.0e-7, true);
    let sol_cb_strict = solve_with_settings(&raw_cb, &s_strict);
    assert!(
        matches!(
            &sol_cb_strict.status,
            SolveStatus::NumericalError { reason } if reason.contains("renders r_cut=")
        ),
        "Case B strict_radius_cut=true must fail closed, got {:?}",
        sol_cb_strict.status
    );
    for (threads, decomp_budget) in [(1usize, 0usize), (4, 0), (1, 2)] {
        let mut s_safe_b = SolveSettings::with_min_radius(r_cut);
        s_safe_b.strict_radius_cut = false;
        s_safe_b.threads = threads;
        s_safe_b.decomp_budget = decomp_budget;
        let sol_cb_safe = solve_with_settings(&raw_cb, &s_safe_b);
        assert_eq!(
            sol_cb_safe.status,
            SolveStatus::Solved,
            "Case B (threads={threads}, budget={decomp_budget}) must solve cleanly, got {:?}",
            sol_cb_safe.status
        );
        assert_eq!(
            sol_cb_safe.diagnostics.n_ambiguous_radius_kept, 0,
            "Case B (threads={threads}, budget={decomp_budget}) must not double-count pruned slivers as kept"
        );
        assert!(
            sol_cb_safe.diagnostics.n_ambiguous_radius_thin > 0,
            "Case B (threads={threads}, budget={decomp_budget}) must increment n_ambiguous_radius_thin, got {:?}",
            sol_cb_safe.diagnostics
        );
        assert!(sol_cb_safe.diagnostics.max_kkt_residual <= 1e-9);
        let rep_b = verify_solution_with_config(&raw_cb, &sol_cb_safe, &VerifyConfig::default());
        assert_eq!(
            rep_b.status,
            VerifyStatus::Pass,
            "Case B (threads={threads}, budget={decomp_budget}) verify failed: {:?}",
            rep_b.fail_reasons
        );
        assert!(rep_b.max_kkt_err <= 1e-9);
    }
}

#[test]
fn test_v101_lipschitz_sink_output_map_row_indices_witness_and_decomp_parity() {
    use crate::domain_decomp::compute_leaf_mem_cap;
    use crate::sinks::LipschitzSink;
    use crate::{solve_with_settings, solve_with_sink};
    use empqp_core::types::{
        LipschitzSummary, MpqpRaw, OutputMap, RegionSink, ResourceLimits, SolveSettings,
        SolveStatus,
    };

    // 1. Verify `compute_leaf_mem_cap` uses 75% / 80% for streaming O(1) MT sinks (`count_only || lipschitz_only`)
    //    vs 55% for non-streaming sinks.
    let gib = 1024usize * 1024 * 1024;
    assert_eq!(compute_leaf_mem_cap(100 * gib, true, 4, 300), 75 * gib);
    assert_eq!(compute_leaf_mem_cap(100 * gib, true, 4, 128), 80 * gib);
    assert_eq!(compute_leaf_mem_cap(100 * gib, false, 4, 300), 55 * gib);

    // 2. Non-trivial 4-decision, 3-parameter mpQP (asymmetric, non-zero center, non-uniform scale)
    //    PLUS a Z_2-symmetric variant to exercise both orbit-invariant and projected-orbit paths.
    let raw_asym = MpqpRaw {
        n: 4,
        m: 12,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            2.4, 0.3, -0.2, 0.1, //
            0.3, 1.8, 0.25, -0.15, //
            -0.2, 0.25, 3.1, 0.4, //
            0.1, -0.15, 0.4, 1.5,
        ],
        f: vec![0.15, -0.25, 0.1, -0.05],
        f_th: vec![
            -1.2, 0.3, -0.1, //
            0.2, -1.7, 0.4, //
            -0.3, 0.25, -2.1, //
            0.5, -0.4, 0.6,
        ],
        a: vec![
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, //
            1.0, 1.0, 0.0, 0.0, -1.0, 0.5, 0.5, 0.0, //
            0.0, 1.0, -1.0, 0.5, 0.5, 0.0, 0.5, -1.0,
        ],
        b: vec![
            0.35, 0.45, 0.40, 0.30, 0.38, 0.42, 0.50, 0.45, 0.55, 0.60, 0.58, 0.65,
        ],
        b_th: vec![
            0.1, 0.0, 0.0, -0.05, 0.05, 0.0, //
            0.0, 0.1, 0.0, 0.0, -0.1, 0.05, //
            0.0, 0.0, 0.1, 0.05, 0.0, -0.08, //
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
            0.05, -0.05, 0.0, 0.0, 0.05, 0.05, //
            0.0, 0.0, -0.05, 0.05, 0.0, 0.0,
        ],
        thmin: vec![-0.8, -1.5, -0.5],
        thmax: vec![1.6, 0.9, 1.9],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let raw_sym = MpqpRaw {
        n: 3,
        m: 10,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.5, 0.2, 0.0, 0.2, 2.3, 0.0, 0.0, 0.0, 3.7],
        f: vec![0.0; 3],
        f_th: vec![-1.2, 0.0, 0.0, 0.0, -2.3, 0.0, 0.0, 0.0, -3.7],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, 0.0, -1.0, //
            1.0, 1.5, 0.0, -1.0, -1.5, 0.0, //
            0.0, 1.0, -2.0, 0.0, -1.0, 2.0,
        ],
        b: vec![0.25, 0.25, 0.35, 0.35, 0.45, 0.45, 0.55, 0.55, 0.65, 0.65],
        b_th: vec![0.0; 30],
        thmin: vec![-1.0; 3],
        thmax: vec![1.0; 3],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let compute_ref = |sol: &empqp_core::types::ExplicitSolution,
                       om: Option<&OutputMap>,
                       rows: Option<&[usize]>|
     -> (f64, f64, f64, f64) {
        let (mut ml2, mut mfro, mut ml1, mut mlinf) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for r in 0..sol.n_regions {
            let (fz, _) = sol.region_law(r).expect("primal laws present");
            let (l2, fro, l1, linf) = if let Some(o) = om {
                LipschitzSink::matrix_norms_projected(fz, sol.n, sol.p, o)
            } else if let Some(ri) = rows {
                LipschitzSink::matrix_norms_rows(fz, sol.n, sol.p, ri)
            } else {
                LipschitzSink::matrix_norms(fz, sol.n, sol.p)
            };
            ml2 = ml2.max(l2);
            mfro = mfro.max(fro);
            ml1 = ml1.max(l1);
            mlinf = mlinf.max(linf);
        }
        (ml2, mfro, ml1, mlinf)
    };

    let om_asym = OutputMap {
        ny: 2,
        c: vec![1.5, -0.7, 0.2, 0.9, -0.4, 1.1, -1.3, 0.3],
        d: vec![0.1, -0.2],
    };
    let rows_asym = vec![0usize, 1usize];
    let om_sym = OutputMap {
        ny: 2,
        c: vec![2.0, -0.5, 0.3, 0.1, 1.7, -1.2],
        d: vec![0.0, 0.0],
    };
    let rows_sym = vec![0usize, 2usize];

    for (label, raw, om, rows) in [
        ("asym", &raw_asym, &om_asym, &rows_asym),
        ("z2_sym", &raw_sym, &om_sym, &rows_sym),
    ] {
        let sol_ref = solve_with_settings(raw, &SolveSettings::with_min_radius(1e-6));
        assert_eq!(sol_ref.status, SolveStatus::Solved, "{label}");
        assert!(sol_ref.n_regions >= 10, "{label}");

        let ref_full = compute_ref(&sol_ref, None, None);
        let ref_om = compute_ref(&sol_ref, Some(om), None);
        let ref_rows = compute_ref(&sol_ref, None, Some(rows));

        // Test 1T monolithic, 4T monolithic, 1T forced decomp, 4T forced decomp,
        // and auto-decomp triggered by `max_memory_bytes > 0 && decomp_budget == 0`!
        let configs = [
            ("1t_mono", 1usize, 0usize, None),
            ("4t_mono", 4, 0, None),
            ("1t_decomp", 1, 4, None),
            ("4t_decomp", 4, 4, None),
            ("4t_auto_mem", 4, 0, Some(64 * 1024 * 1024)),
        ];
        for &(cname, threads, budget, max_mem) in &configs {
            let mut settings = SolveSettings::with_min_radius(1e-6);
            settings.threads = threads;
            settings.decomp_budget = budget;
            settings.limits = ResourceLimits {
                max_memory_bytes: max_mem,
                ..ResourceLimits::default()
            };

            // (a) Full F_z
            let mut s_full = LipschitzSink::new(raw.n, raw.p);
            let (st, _, _) = solve_with_sink(raw, &settings, &mut s_full);
            assert_eq!(st, SolveStatus::Solved, "{label}/{cname}/full");
            assert_eq!(
                s_full.n_regions, sol_ref.n_regions,
                "{label}/{cname}/full n"
            );
            assert!(
                (s_full.max_spectral_norm - ref_full.0).abs() <= 1e-10,
                "{label}/{cname}/full L2"
            );
            assert!(
                (s_full.max_frobenius_norm - ref_full.1).abs() <= 1e-10,
                "{label}/{cname}/full Fro"
            );
            assert!(
                (s_full.max_l1_norm - ref_full.2).abs() <= 1e-10,
                "{label}/{cname}/full L1"
            );
            assert!(
                (s_full.max_linf_norm - ref_full.3).abs() <= 1e-10,
                "{label}/{cname}/full Linf"
            );
            assert_eq!(
                s_full.worst_cheb_center_orig.len(),
                raw.p,
                "{label}/{cname}/full witness center"
            );
            assert!(s_full
                .worst_region_idx
                .is_some_and(|idx| idx < s_full.n_regions));
            // Verify worst witness active set matches a real region achieving `max_spectral_norm`!
            let matched_witness = (0..sol_ref.n_regions).any(|r| {
                let mut a_ref = sol_ref.region_active_set(r).to_vec();
                a_ref.sort_unstable();
                if a_ref != s_full.worst_active_set {
                    return false;
                }
                let l2_r =
                    LipschitzSink::spectral_norm(sol_ref.region_law(r).unwrap().0, raw.n, raw.p);
                (l2_r - s_full.max_spectral_norm).abs() <= 1e-9
            });
            assert!(
                matched_witness,
                "{label}/{cname}/full worst_active_set {:?} did not achieve max_L2={:.6e}",
                s_full.worst_active_set, s_full.max_spectral_norm
            );

            // (b) OutputMap projection `||C F_z||`
            let mut s_om = LipschitzSink::with_output_map(raw.n, raw.p, om.clone());
            let (st_om, _, _) = solve_with_sink(raw, &settings, &mut s_om);
            assert_eq!(st_om, SolveStatus::Solved, "{label}/{cname}/om");
            assert_eq!(s_om.n_regions, sol_ref.n_regions);
            assert!(
                (s_om.max_spectral_norm - ref_om.0).abs() <= 1e-10,
                "{label}/{cname}/om L2"
            );
            assert!(
                (s_om.max_frobenius_norm - ref_om.1).abs() <= 1e-10,
                "{label}/{cname}/om Fro"
            );
            assert!(
                (s_om.max_l1_norm - ref_om.2).abs() <= 1e-10,
                "{label}/{cname}/om L1"
            );
            assert!(
                (s_om.max_linf_norm - ref_om.3).abs() <= 1e-10,
                "{label}/{cname}/om Linf"
            );
            assert_eq!(s_om.worst_cheb_center_orig.len(), raw.p);

            // (c) Row sub-slice `F_z[rows, :]` (`u0` slice)
            let mut s_rows = LipschitzSink::with_row_indices(raw.n, raw.p, rows.clone());
            let (st_r, _, _) = solve_with_sink(raw, &settings, &mut s_rows);
            assert_eq!(st_r, SolveStatus::Solved, "{label}/{cname}/rows");
            assert_eq!(s_rows.n_regions, sol_ref.n_regions);
            assert!(
                (s_rows.max_spectral_norm - ref_rows.0).abs() <= 1e-10,
                "{label}/{cname}/rows L2"
            );
            assert!(
                (s_rows.max_frobenius_norm - ref_rows.1).abs() <= 1e-10,
                "{label}/{cname}/rows Fro"
            );
            assert!(
                (s_rows.max_l1_norm - ref_rows.2).abs() <= 1e-10,
                "{label}/{cname}/rows L1"
            );
            assert!(
                (s_rows.max_linf_norm - ref_rows.3).abs() <= 1e-10,
                "{label}/{cname}/rows Linf"
            );
            assert_eq!(s_rows.worst_cheb_center_orig.len(), raw.p);
            let matched_row_witness = (0..sol_ref.n_regions).any(|r| {
                let mut a_ref = sol_ref.region_active_set(r).to_vec();
                a_ref.sort_unstable();
                if a_ref != s_rows.worst_active_set {
                    return false;
                }
                let (l2_r, _, _, _) = LipschitzSink::matrix_norms_rows(
                    sol_ref.region_law(r).unwrap().0,
                    raw.n,
                    raw.p,
                    rows,
                );
                (l2_r - s_rows.max_spectral_norm).abs() <= 1e-9
            });
            assert!(
                matched_row_witness,
                "{label}/{cname}/rows worst_active_set {:?} did not achieve max_L2={:.6e}",
                s_rows.worst_active_set, s_rows.max_spectral_norm
            );
        }
    }

    // 3. Verify `ParamLiftSink` (unused parameter), independent block decomposition, and
    //    `LipschitzSink` monotonicity when `observe_lipschitz_bound_ex` precedes weaker commits.
    let raw_unused = MpqpRaw {
        n: 2,
        m: 4,
        p: 3, // theta[2] is unused!
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.3, 0.3, 1.5],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 12],
        thmin: vec![-1.0, -1.0, 2.0],
        thmax: vec![1.0, 1.0, 4.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_u = solve_with_settings(&raw_unused, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol_u.status, SolveStatus::Solved);
    let ref_u = compute_ref(&sol_u, None, Some(&[0]));
    let mut lip_u = LipschitzSink::with_row_indices(2, 3, vec![0]);
    let mut s_u = SolveSettings::with_min_radius(1e-6);
    s_u.decomp_budget = 2;
    let (st_u, _, _) = solve_with_sink(&raw_unused, &s_u, &mut lip_u);
    assert_eq!(st_u, SolveStatus::Solved);
    assert!((lip_u.max_spectral_norm - ref_u.0).abs() <= 1e-10);
    assert_eq!(lip_u.worst_cheb_center_orig.len(), 3);
    assert!((lip_u.worst_cheb_center_orig[2] - 3.0).abs() <= 1e-12);

    // Block-decomposable 2x2 independent blocks with `LipschitzSink` + `row_indices` + `--max-mem`.
    let raw_blk = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 0.5],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.3, 0.3, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_blk = solve_with_settings(&raw_blk, &SolveSettings::with_min_radius(1e-6));
    let ref_blk = compute_ref(&sol_blk, None, None);
    let mut lip_blk = LipschitzSink::new(2, 2);
    let mut s_blk = SolveSettings::with_min_radius(1e-6);
    s_blk.limits.max_memory_bytes = Some(64 * 1024 * 1024);
    let (st_blk, _, _) = solve_with_sink(&raw_blk, &s_blk, &mut lip_blk);
    assert_eq!(st_blk, SolveStatus::Solved);
    assert_eq!(lip_blk.n_regions, sol_blk.n_regions);
    assert!((lip_blk.max_spectral_norm - ref_blk.0).abs() <= 1e-10);
    assert!((lip_blk.max_frobenius_norm - ref_blk.1).abs() <= 1e-10);
    assert!((lip_blk.max_l1_norm - ref_blk.2).abs() <= 1e-10);
    assert!((lip_blk.max_linf_norm - ref_blk.3).abs() <= 1e-10);
    assert_eq!(lip_blk.worst_cheb_center_orig.len(), 2);

    // Primal-equilibrated multiscale problem (triggers `PrimalUnscaleSink` in `presolve.rs`):
    // verify O(1) `scaled_output_map` forwarding matches brute-force full explicit norms across
    // default, `row_indices`, and `output_map` modes in `domain_decomp`.
    let raw_ms = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1e8, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1e4, -5e3, -0.4, -1.2],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![5e-5, 5e-5, 0.6, 0.6],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_ms = solve_with_settings(&raw_ms, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol_ms.status, SolveStatus::Solved);
    let om_ms = OutputMap {
        ny: 1,
        c: vec![2e3, -0.7],
        d: vec![0.0],
    };
    let rows_ms = vec![0usize];
    let ref_ms_full = compute_ref(&sol_ms, None, None);
    let ref_ms_om = compute_ref(&sol_ms, Some(&om_ms), None);
    let ref_ms_rows = compute_ref(&sol_ms, None, Some(&rows_ms));
    let mut s_ms = SolveSettings::with_min_radius(1e-6);
    s_ms.decomp_budget = 2;
    s_ms.threads = 2;
    let mut lip_ms_full = LipschitzSink::new(2, 2);
    let (st_mf, _, _) = solve_with_sink(&raw_ms, &s_ms, &mut lip_ms_full);
    assert_eq!(st_mf, SolveStatus::Solved);
    assert_eq!(lip_ms_full.n_regions, sol_ms.n_regions);
    assert!((lip_ms_full.max_spectral_norm - ref_ms_full.0).abs() <= 1e-10 * (1.0 + ref_ms_full.0));
    assert!(
        (lip_ms_full.max_frobenius_norm - ref_ms_full.1).abs() <= 1e-10 * (1.0 + ref_ms_full.1)
    );
    let mut lip_ms_om = LipschitzSink::with_output_map(2, 2, om_ms);
    let (st_mo, _, _) = solve_with_sink(&raw_ms, &s_ms, &mut lip_ms_om);
    assert_eq!(st_mo, SolveStatus::Solved);
    assert!((lip_ms_om.max_spectral_norm - ref_ms_om.0).abs() <= 1e-10 * (1.0 + ref_ms_om.0));
    let mut lip_ms_rows = LipschitzSink::with_row_indices(2, 2, rows_ms);
    let (st_mr, _, _) = solve_with_sink(&raw_ms, &s_ms, &mut lip_ms_rows);
    assert_eq!(st_mr, SolveStatus::Solved);
    assert!((lip_ms_rows.max_spectral_norm - ref_ms_rows.0).abs() <= 1e-10 * (1.0 + ref_ms_rows.0));

    // Monotonicity check: observing a split bound of `7.5` must NEVER be overwritten by a weaker `2.0` commit.
    let mut mono_lip = LipschitzSink::new(2, 2);
    mono_lip.observe_lipschitz_bound_ex(&LipschitzSummary {
        n_regions: 5,
        max_spectral_norm: 7.5,
        max_frobenius_norm: 8.0,
        max_l1_norm: 9.0,
        max_linf_norm: 10.0,
        worst_region_idx: Some(2),
        worst_cheb_center_orig: vec![0.125, -0.25],
        worst_active_set: vec![1, 3],
    });
    assert_eq!(mono_lip.live_max_l2(), Some(7.5));
    assert!(mono_lip.accept_lipschitz_summary_ex(&LipschitzSummary {
        n_regions: 3,
        max_spectral_norm: 2.0,
        max_frobenius_norm: 2.5,
        max_l1_norm: 3.0,
        max_linf_norm: 3.5,
        worst_region_idx: Some(0),
        worst_cheb_center_orig: vec![0.5, 0.5],
        worst_active_set: vec![0],
    }));
    assert_eq!(mono_lip.n_regions, 3);
    assert_eq!(mono_lip.max_spectral_norm, 7.5);
    assert_eq!(mono_lip.max_frobenius_norm, 8.0);
    assert_eq!(mono_lip.max_l1_norm, 9.0);
    assert_eq!(mono_lip.max_linf_norm, 10.0);
    assert_eq!(mono_lip.worst_cheb_center_orig, vec![0.125, -0.25]);
    assert_eq!(mono_lip.worst_active_set, vec![1, 3]);
}

#[test]
fn test_v101_lipschitz_decomp_preserves_bound_on_split_and_timeout() {
    use crate::sinks::LipschitzSink;
    use crate::{solve_with_settings, solve_with_sink};
    use empqp_core::types::{MpqpRaw, RegionSink, ResourceLimits, SolveSettings, SolveStatus};

    // Dense coupled 5D mpQP with hundreds of critical regions so forced small `decomp_budget`
    // triggers multiple splits and a tight timeout reliably fires after >= 1 split.
    let n = 5usize;
    let p = 5usize;
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.3 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.45;
            h[(i + 1) * n + i] = 0.45;
        }
    }
    let mut f_th = vec![0.0; n * p];
    for i in 0..n {
        f_th[i * p + i] = -(1.5 + 0.2 * (i as f64));
        if i + 1 < p {
            f_th[i * p + (i + 1)] = 0.25;
        }
    }
    let m = 2 * n + 4;
    let mut a = vec![0.0; m * n];
    let mut b = vec![0.0; m];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        b[2 * i] = 0.25 + 0.03 * (i as f64);
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i + 1] = 0.28 + 0.02 * (i as f64);
    }
    // Coupled cross inequalities to break symmetry and multiply partitions.
    for k in 0..4 {
        let row = 2 * n + k;
        a[row * n + k] = 1.0;
        a[row * n + (k + 1)] = if k % 2 == 0 { 0.8 } else { -0.8 };
        b[row] = 0.38;
    }
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f: vec![0.05, -0.04, 0.03, -0.02, 0.01],
        f_th,
        a,
        b,
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    // Reference exact `max_L2` via full solve (or Lipschitz without timeout).
    let mut ref_lip = LipschitzSink::new(n, p);
    let mut s_ref = SolveSettings::with_min_radius(1e-6);
    s_ref.threads = 4;
    let (st_ref, _, _) = solve_with_sink(&raw, &s_ref, &mut ref_lip);
    assert_eq!(st_ref, SolveStatus::Solved);
    assert!(
        ref_lip.n_regions >= 100,
        "expected >= 100 regions, got {}",
        ref_lip.n_regions
    );
    assert!(ref_lip.max_spectral_norm > 0.0);

    // Run with tiny `decomp_budget = 6` and tight `max_time_secs` (adaptive ladder to guarantee
    // catching `TimeLimitReached` mid-decomp) in both 1T and 4T modes!
    for threads in [1usize, 4usize] {
        let mut saw_timeout_with_bound = false;
        for &t_lim in &[0.002_f64, 0.005, 0.01, 0.02, 0.05] {
            let mut lip = LipschitzSink::new(n, p);
            let mut s = SolveSettings::with_min_radius(1e-6);
            s.threads = threads;
            s.decomp_budget = 6;
            s.limits = ResourceLimits {
                max_time_secs: Some(t_lim),
                ..ResourceLimits::default()
            };
            let (st, _, _) = solve_with_sink(&raw, &s, &mut lip);
            if st == SolveStatus::TimeLimitReached && lip.max_spectral_norm > 0.0 {
                assert!(
                    lip.max_spectral_norm <= ref_lip.max_spectral_norm + 1e-9,
                    "partial max_L2 {:e} must not exceed exact {:e}",
                    lip.max_spectral_norm,
                    ref_lip.max_spectral_norm
                );
                assert!(lip.max_frobenius_norm > 0.0);
                assert!(lip.max_l1_norm > 0.0);
                assert!(lip.max_linf_norm > 0.0);
                assert_eq!(lip.worst_cheb_center_orig.len(), p);
                assert_eq!(lip.live_max_l2(), Some(lip.max_spectral_norm));
                saw_timeout_with_bound = true;
                break;
            }
        }
        // Fallback check using deterministic `max_regions` cap right after splits in case machine
        // is fast enough to finish in < 2ms.
        let mut lip_mr = LipschitzSink::new(n, p);
        let mut s_mr = SolveSettings::with_min_radius(1e-6);
        s_mr.threads = threads;
        s_mr.decomp_budget = 6;
        s_mr.limits = ResourceLimits {
            max_regions: Some(15),
            ..ResourceLimits::default()
        };
        let (st_mr, _, _) = solve_with_sink(&raw, &s_mr, &mut lip_mr);
        assert_eq!(st_mr, SolveStatus::RegionLimitReached);
        assert!(lip_mr.max_spectral_norm > 0.0);
        assert!(lip_mr.max_spectral_norm <= ref_lip.max_spectral_norm + 1e-9);
        assert_eq!(lip_mr.worst_cheb_center_orig.len(), p);
        assert!(
            saw_timeout_with_bound || lip_mr.max_spectral_norm > 0.0,
            "threads={threads}: must preserve valid lower bound on abort"
        );
    }

    // Also verify `solve_with_settings` stays unaffected when `decomp_budget == 0`.
    let sol_check = solve_with_settings(&raw, &s_ref);
    assert_eq!(sol_check.status, SolveStatus::Solved);
    assert_eq!(sol_check.n_regions, ref_lip.n_regions);
}

#[test]
fn test_v101_non_monomial_hadamard_symmetry_lipschitz_l1_linf_exact_parity() {
    use crate::domain_decomp::find_z2_axis_flip_dim;
    use crate::sinks::LipschitzSink;
    use crate::symmetry::SymmetryGroup;
    use crate::{solve_with_settings, solve_with_sink};
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{MpqpRaw, ResourceLimits, SolveSettings, SolveStatus};

    // Exact 4D Hadamard reflection `Q4 = 0.5 * H_4` (all entries dyadic ±0.5 => `max_rel_err == 0.0`,
    // `!g.is_signed_perm()`) combined with commuting 5th-axis flip `R5 = diag(1,1,1,1,-1)` so the
    // full symmetry group `<Q5, R5>` has order 4, `find_z2_axis_flip_dim` is `Some(4)`, and
    // `domain_decomp` runs with full `|G| = 4` symmetry at `depth = 0`!
    // Crucially, `L1` and `Linf` of `F_z = I - (a a^T)/(a^T a)` are NOT invariant under `0.5 * H_4`,
    // catching any broken `orbit_norms_invariant` shortcut that omits `g.is_signed_perm()`.
    let h4: [[f64; 4]; 4] = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let apply_q5 = |v: &[f64; 5]| -> [f64; 5] {
        let mut out = [0.0; 5];
        for i in 0..4 {
            for j in 0..4 {
                out[i] += h4[i][j] * v[j];
            }
        }
        out[4] = v[4];
        out
    };
    let apply_r5 = |v: &[f64; 5]| -> [f64; 5] { [v[0], v[1], v[2], v[3], -v[4]] };

    // Asymmetric seed normal whose Hadamard image has strictly different `L1` / `Linf` norms.
    let a0 = [1.0, 0.25, 0.0, 0.0, 0.5];
    let a1 = apply_q5(&a0);
    let a2 = apply_r5(&a0);
    let a3 = apply_r5(&a1);
    let mut a = Vec::with_capacity(4 * 5);
    for row in [a0, a1, a2, a3] {
        a.extend_from_slice(&row);
    }

    // Domain polytope strictly inside `[-1.5, 1.5]^5` and exactly invariant under `<Q5, R5>`:
    // `±e_i^T th <= r_i` and `±(Q4 e_i)^T th_{0..4} <= r_i` (distinct `r_i` per orbit keep the
    // orthogonal frame DFS tiny while preserving exact `Q5` & `R5` invariance).
    // Note `MpqpRaw::ath` is `(p, k_th)` row-major (`A_theta^T`, column `c` = normal `a_{th,c}`).
    let orbit_rhs = [1.0_f64, 0.95, 0.90, 0.85, 0.80];
    let mut normals_th: Vec<[f64; 5]> = Vec::with_capacity(18);
    let mut bth: Vec<f64> = Vec::with_capacity(18);
    for i in 0..5 {
        let mut r_pos = [0.0; 5];
        let mut r_neg = [0.0; 5];
        r_pos[i] = 1.0;
        r_neg[i] = -1.0;
        normals_th.push(r_pos);
        bth.push(orbit_rhs[i]);
        normals_th.push(r_neg);
        bth.push(orbit_rhs[i]);
    }
    for (i, row) in h4.iter().enumerate() {
        normals_th.push([row[0], row[1], row[2], row[3], 0.0]);
        bth.push(orbit_rhs[i]);
        normals_th.push([-row[0], -row[1], -row[2], -row[3], 0.0]);
        bth.push(orbit_rhs[i]);
    }
    let k_th = normals_th.len();
    let mut ath = vec![0.0; 5 * k_th];
    for (c, nrm) in normals_th.iter().enumerate() {
        for d in 0..5 {
            ath[d * k_th + c] = nrm[d];
        }
    }
    let mut h = vec![0.0; 25];
    let mut f_th = vec![0.0; 25];
    for i in 0..5 {
        h[i * 5 + i] = 2.0;
        f_th[i * 5 + i] = -2.0;
    }

    let raw = MpqpRaw {
        n: 5,
        m: 4,
        p: 5,
        k_th,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; 5],
        f_th,
        a,
        b: vec![0.45; 4],
        b_th: vec![0.0; 20],
        thmin: vec![-1.5; 5],
        thmax: vec![1.5; 5],
        ath,
        bth,
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let prob = NormalizedProblem::from_raw(&raw).expect("valid Hadamard mpQP");
    let sym = SymmetryGroup::detect(&prob).expect("must detect <Q5, R5> symmetry");
    assert!(
        sym.elements
            .iter()
            .any(|g| g.max_rel_err == 0.0 && !g.is_signed_perm()),
        "symmetry group must contain exact non-signed-perm element 0.5*H_4 (got order {})",
        sym.order()
    );
    assert!(
        find_z2_axis_flip_dim(&sym).is_some(),
        "symmetry group must contain a Z_2 axis-flip subgroup for domain_decomp"
    );

    let sol_full = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol_full.status, SolveStatus::Solved);
    assert!(sol_full.n_regions >= 4);

    // Brute-force reference norms over all explicit regions.
    let (mut ref_l2, mut ref_fro, mut ref_l1, mut ref_linf) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for r in 0..sol_full.n_regions {
        let (fz, _) = sol_full.region_law(r).expect("primal law");
        let (s, f, l1, li) = LipschitzSink::matrix_norms(fz, 5, 5);
        ref_l2 = ref_l2.max(s);
        ref_fro = ref_fro.max(f);
        ref_l1 = ref_l1.max(l1);
        ref_linf = ref_linf.max(li);
    }

    // Verify exact parity across auto-decomp (`max_memory_bytes`, runs full `|G|` at `depth=0`)
    // and forced-split `domain_decomp` in both 1T and 2T!
    for (threads, max_mem, budget) in [
        (1usize, Some(64 * 1024 * 1024), 0usize),
        (2, Some(64 * 1024 * 1024), 0),
        (1, None, 2),
        (2, None, 2),
    ] {
        let mut lip = LipschitzSink::new(5, 5);
        let mut s = SolveSettings::with_min_radius(1e-6);
        s.threads = threads;
        s.decomp_budget = budget;
        s.limits = ResourceLimits {
            max_memory_bytes: max_mem,
            ..ResourceLimits::default()
        };
        let (st, _, _) = solve_with_sink(&raw, &s, &mut lip);
        assert_eq!(st, SolveStatus::Solved);
        assert_eq!(lip.n_regions, sol_full.n_regions);
        assert!((lip.max_spectral_norm - ref_l2).abs() <= 1e-11);
        assert!((lip.max_frobenius_norm - ref_fro).abs() <= 1e-11);
        assert!(
            (lip.max_l1_norm - ref_l1).abs() <= 1e-11,
            "L1 mismatch under 0.5*H_4 (threads={threads}, budget={budget}): got {}, ref {}",
            lip.max_l1_norm,
            ref_l1
        );
        assert!(
            (lip.max_linf_norm - ref_linf).abs() <= 1e-11,
            "Linf mismatch under 0.5*H_4 (threads={threads}, budget={budget}): got {}, ref {}",
            lip.max_linf_norm,
            ref_linf
        );
    }
}

#[test]
fn test_v101_lipschitz_sink_resets_stale_worst_idx_and_witness_on_strict_improvement() {
    use crate::sinks::LipschitzSink;
    use crate::solve_with_sink;
    use empqp_core::types::{
        LipschitzSummary, MpqpRaw, RegionSink, ResourceLimits, SolveSettings, SolveStatus,
    };

    // 1. Direct unit tests for all 4 summary/observe hooks when `strictly_better` arrives with
    //    `worst_region_idx = None` (e.g., `max_regions` truncation filtered out the local idx)
    //    or empty witness: MUST unconditionally reset stale `worst_region_idx` and witness.
    let mut s_ex = LipschitzSink::new(2, 2);
    assert!(s_ex.accept_lipschitz_summary_ex(&LipschitzSummary {
        n_regions: 2,
        max_spectral_norm: 2.0,
        max_frobenius_norm: 2.5,
        max_l1_norm: 3.0,
        max_linf_norm: 3.5,
        worst_region_idx: Some(1),
        worst_cheb_center_orig: vec![0.1, -0.2],
        worst_active_set: vec![0],
    }));
    assert_eq!(s_ex.worst_region_idx, Some(1));
    assert_eq!(s_ex.worst_cheb_center_orig, vec![0.1, -0.2]);

    // Strictly larger L2 with `worst_region_idx = None` and new witness -> old `Some(1)` MUST become `None`.
    assert!(s_ex.accept_lipschitz_summary_ex(&LipschitzSummary {
        n_regions: 1,
        max_spectral_norm: 5.0,
        max_frobenius_norm: 5.5,
        max_l1_norm: 6.0,
        max_linf_norm: 6.5,
        worst_region_idx: None,
        worst_cheb_center_orig: vec![0.8, 0.9],
        worst_active_set: vec![2, 3],
    }));
    assert_eq!(s_ex.max_spectral_norm, 5.0);
    assert_eq!(s_ex.worst_region_idx, None);
    assert_eq!(s_ex.worst_cheb_center_orig, vec![0.8, 0.9]);
    assert_eq!(s_ex.worst_active_set, vec![2, 3]);

    // Strictly larger L2 with empty witness -> old witness MUST also be cleared (not left stale!).
    assert!(s_ex.accept_lipschitz_summary_ex(&LipschitzSummary {
        n_regions: 1,
        max_spectral_norm: 9.0,
        max_frobenius_norm: 9.5,
        max_l1_norm: 10.0,
        max_linf_norm: 10.5,
        worst_region_idx: None,
        worst_cheb_center_orig: Vec::new(),
        worst_active_set: Vec::new(),
    }));
    assert_eq!(s_ex.worst_region_idx, None);
    assert!(s_ex.worst_cheb_center_orig.is_empty());
    assert!(s_ex.worst_active_set.is_empty());

    // Legacy `accept_lipschitz_summary` and `observe_lipschitz_bound` / `_ex` also clear stale fields.
    let mut s_leg = LipschitzSink::new(2, 2);
    assert!(s_leg.accept_lipschitz_summary_ex(&LipschitzSummary {
        n_regions: 3,
        max_spectral_norm: 3.0,
        max_frobenius_norm: 3.0,
        max_l1_norm: 3.0,
        max_linf_norm: 3.0,
        worst_region_idx: Some(2),
        worst_cheb_center_orig: vec![0.25, 0.25],
        worst_active_set: vec![1],
    }));
    assert!(s_leg.accept_lipschitz_summary(2, 6.0, 6.0, None));
    assert_eq!(s_leg.worst_region_idx, None);
    assert!(s_leg.worst_cheb_center_orig.is_empty());
    assert!(s_leg.worst_active_set.is_empty());

    assert!(s_leg.accept_lipschitz_summary_ex(&LipschitzSummary {
        n_regions: 1,
        max_spectral_norm: 7.0,
        max_frobenius_norm: 7.0,
        max_l1_norm: 7.0,
        max_linf_norm: 7.0,
        worst_region_idx: Some(0),
        worst_cheb_center_orig: vec![-0.5, 0.5],
        worst_active_set: vec![0],
    }));
    assert_eq!(s_leg.worst_region_idx, Some(5));
    s_leg.observe_lipschitz_bound(12.0, 12.0);
    assert_eq!(s_leg.worst_region_idx, None);
    assert!(s_leg.worst_cheb_center_orig.is_empty());
    assert!(s_leg.worst_active_set.is_empty());

    // 2. End-to-end `domain_decomp` `max_regions` truncation test: even if a leaf commit is
    //    truncated by `max_regions`, `worst_region_idx` must either be `None` or `< n_regions`.
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.2, 0.2, 1.5],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, -0.3, -0.2, -3.5],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.3, 0.3, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let mut lip_cap = LipschitzSink::new(2, 2);
    let mut s_cap = SolveSettings::with_min_radius(1e-6);
    s_cap.decomp_budget = 100;
    s_cap.limits = ResourceLimits {
        max_regions: Some(2),
        ..ResourceLimits::default()
    };
    let (st_cap, _, _) = solve_with_sink(&raw, &s_cap, &mut lip_cap);
    assert_eq!(st_cap, SolveStatus::RegionLimitReached);
    assert_eq!(lip_cap.n_regions, 2);
    assert!(lip_cap
        .worst_region_idx
        .is_none_or(|i| i < lip_cap.n_regions));
}

#[test]
fn test_v101_lipschitz_norms_scale_nan_bounds_and_row_indices_validation() {
    use crate::sinks::LipschitzSink;
    use empqp_core::types::{LipschitzSummary, RegionSink};

    // 1. Extreme large scale `1e200` (must NOT overflow to `inf` inside Jacobi SVD).
    let big = [3e200, 0.0, 0.0, 4e200];
    let (s_big, f_big, l1_big, li_big) = LipschitzSink::matrix_norms(&big, 2, 2);
    assert!((s_big - 4e200).abs() <= 1e188, "s_big={s_big:e}");
    assert!((f_big - 5e200).abs() <= 1e188, "f_big={f_big:e}");
    assert!((l1_big - 4e200).abs() <= 1e188);
    assert!((li_big - 4e200).abs() <= 1e188);

    // 2. Extreme tiny scale `1e-200` (must NOT underflow to `0.0` inside Jacobi SVD).
    let tiny = [3e-200, 0.0, 0.0, 4e-200];
    let (s_tiny, f_tiny, l1_tiny, li_tiny) = LipschitzSink::matrix_norms(&tiny, 2, 2);
    assert!((s_tiny - 4e-200).abs() <= 1e-212, "s_tiny={s_tiny:e}");
    assert!((f_tiny - 5e-200).abs() <= 1e-212, "f_tiny={f_tiny:e}");
    assert!((l1_tiny - 4e-200).abs() <= 1e-212);
    assert!((li_tiny - 4e-200).abs() <= 1e-212);

    // 3. Wide matrix `2 x 3` at `1e200` exercises the transpose branch in `spectral_norm`.
    let wide_big = [3e200, 4e200, 0.0, 0.0, 0.0, 2e200];
    let s_wb = LipschitzSink::spectral_norm(&wide_big, 2, 3);
    assert!((s_wb - 5e200).abs() <= 1e188, "s_wb={s_wb:e}");

    // 4. `NaN` propagation: neither `spectral_norm`, `matrix_norms`, nor `LipschitzSink` may swallow `NaN`.
    let with_nan = [1.0, f64::NAN, 2.0, 3.0];
    assert!(LipschitzSink::spectral_norm(&with_nan, 2, 2).is_nan());
    let (sn, fnm, l1n, lin) = LipschitzSink::matrix_norms(&with_nan, 2, 2);
    assert!(sn.is_nan() && fnm.is_nan() && l1n.is_nan() && lin.is_nan());
    let mut lip_nan = LipschitzSink::new(2, 2);
    lip_nan.observe_lipschitz_bound(2.0, 2.0);
    lip_nan.observe_lipschitz_bound_ex(&LipschitzSummary {
        n_regions: 1,
        max_spectral_norm: f64::NAN,
        max_frobenius_norm: 1.0,
        max_l1_norm: f64::NAN,
        max_linf_norm: 1.0,
        worst_region_idx: None,
        worst_cheb_center_orig: Vec::new(),
        worst_active_set: Vec::new(),
    });
    assert!(lip_nan.max_spectral_norm.is_nan());
    assert!(lip_nan.max_l1_norm.is_nan());

    // 5. Short slice, `rows * cols` overflow, and `1 x N` extra trailing elements.
    assert_eq!(LipschitzSink::spectral_norm(&[1.0, 2.0], 2, 2), 0.0);
    assert_eq!(LipschitzSink::spectral_norm(&[1.0], usize::MAX, 2), 0.0);
    assert_eq!(
        LipschitzSink::matrix_norms(&[1.0, 2.0], 2, 2),
        (0.0, 0.0, 0.0, 0.0)
    );
    let extra_tail = [3.0, 4.0, 100.0, 200.0];
    assert!((LipschitzSink::spectral_norm(&extra_tail, 1, 2) - 5.0).abs() <= 1e-14);
    assert!((LipschitzSink::spectral_norm(&extra_tail, 2, 1) - 5.0).abs() <= 1e-14);
    assert!((LipschitzSink::matrix_norms(&extra_tail, 1, 2).0 - 5.0).abs() <= 1e-14);

    // 6. `try_with_row_indices` validation.
    assert!(LipschitzSink::try_with_row_indices(4, 3, vec![]).is_err());
    assert!(LipschitzSink::try_with_row_indices(4, 3, vec![0, 4]).is_err());
    let ok_sink = LipschitzSink::try_with_row_indices(4, 3, vec![0, 2]).expect("valid indices");
    assert_eq!(ok_sink.lipschitz_row_indices(), Some(&[0usize, 2][..]));
}

#[test]
fn test_v101_kkt_polish_below_rcut_dd_recal_and_nominal_ball_failed_fail_closed() {
    use crate::kkt::{
        polish_region_for_export, KktSystem, KktWorkspace, PolishExportOutcome, RowKind,
    };
    use crate::kkt_tier2::{compute_nominal_ball_on_sys, NominalBall};
    use empqp_core::cheb_lp::{CenterVec, ChebLpResult, ChebStatus};
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{ActiveSetKey, MpqpRaw};

    // 1. Direct unit test of `compute_nominal_ball_on_sys`:
    //    - A system with a `NaN` RHS causes `solve_chebyshev_ball_lp` to return `NumericalError`,
    //      which MUST map to `NominalBall::Failed` (NEVER `NominalBall::Infeasible`!).
    let mut sys_nan = KktSystem::empty(ActiveSetKey::empty(1), 1);
    sys_nan.q_rows = 2;
    sys_nan.a_rows = vec![1.0, -1.0];
    sys_nan.b_rhs = vec![f64::NAN, 1.0];
    sys_nan.row_err_norm = vec![0.0, 0.0];
    sys_nan.row_raw_grad_norm = vec![1.0, 1.0];
    sys_nan.row_kinds = vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)];
    let dummy_cheb = ChebLpResult {
        status: ChebStatus::Optimal,
        center: CenterVec::from_slice(&[0.0]),
        radius: 0.5,
        r_lower_64: -1.0,
        r_upper_64: 1.0,
        dual_y: Vec::new(),
        active_rows: Vec::new(),
        iterations: 0,
    };
    assert!(
        matches!(
            compute_nominal_ball_on_sys(&sys_nan, &dummy_cheb, 1),
            NominalBall::Failed
        ),
        "NaN/NumericalError nominal LP must map to NominalBall::Failed, not Infeasible"
    );

    //    - An optimal nominal slab `[-0.5, 0.5]` with an off-center `cheb.center = [0.4]` must keep
    //      certified `r_hi >= 0.5`, never fabricating `r_hi` from the smaller single-point slack `0.1`.
    let mut sys_ok = KktSystem::empty(ActiveSetKey::empty(1), 1);
    sys_ok.q_rows = 2;
    sys_ok.a_rows = vec![1.0, -1.0];
    sys_ok.b_rhs = vec![0.5, 0.5];
    sys_ok.row_err_norm = vec![0.0, 0.0];
    sys_ok.row_raw_grad_norm = vec![1.0, 1.0];
    sys_ok.row_kinds = vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)];
    let off_cheb = ChebLpResult {
        status: ChebStatus::Optimal,
        center: CenterVec::from_slice(&[0.4]),
        radius: 0.1,
        r_lower_64: 0.1,
        r_upper_64: 0.1,
        dual_y: Vec::new(),
        active_rows: Vec::new(),
        iterations: 0,
    };
    match compute_nominal_ball_on_sys(&sys_ok, &off_cheb, 1) {
        NominalBall::Optimal { r_nom, r_hi, .. } => {
            assert!((r_nom - 0.5).abs() <= 1e-12);
            assert!(r_hi >= 0.5 - 1e-12);
        }
        other => panic!("expected NominalBall::Optimal, got {other:?}"),
    }

    // 2. `polish_region_for_export` Step 2 -> Step 6 (`*radius < r_cut`) after 106-bit DD:
    //    Construct a 1D QP whose unconstrained region is a genuinely thin slab `[-2e-7, 2e-7]`
    //    (`r_nom = 2e-7 < r_cut = 1e-6`), inject a clean initial center with `*radius = 1e-7 < r_cut`
    //    and bloated `row_err_norm = 1e-3` so `cheb.r_upper_64 >= r_cut` while nominal `r_upper < r_cut - 5e-9`.
    //    Step 6 MUST trigger `recalibrate_export_ball(..., ran_dd = true)` and cleanly `Prune`
    //    rather than skipping recal and exporting a `< r_cut` region!
    let raw_thin = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![1.0, -1.0],
        b: vec![2e-7, 2e-7],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob_thin = NormalizedProblem::from_raw(&raw_thin).expect("valid 1D thin QP");
    let mut ws = KktWorkspace::new(&prob_thin);
    ws.set_strict_radius_cut(false);
    let mut sys_thin = KktSystem::empty(ActiveSetKey::empty(2), 1);
    sys_thin.q_rows = 4;
    sys_thin.a_rows = vec![1.0, -1.0, 1.0, -1.0];
    sys_thin.b_rhs = vec![2e-7, 2e-7, 1.0, 1.0];
    sys_thin.row_err_norm = vec![1e-3, 1e-3, 0.0, 0.0];
    sys_thin.row_raw_grad_norm = vec![1.0, 1.0, 1.0, 1.0];
    sys_thin.row_kinds = vec![
        RowKind::Inactive(0),
        RowKind::Inactive(1),
        RowKind::DomainBox(0, 1),
        RowKind::DomainBox(0, -1),
    ];
    sys_thin.f_z_red = vec![1.0];
    sys_thin.g_z_red = vec![0.0];
    sys_thin.used_qr_protection = true;
    sys_thin.used_eft_ir = true;

    let mut center = CenterVec::from_slice(&[0.0]);
    let mut radius = 1e-7_f64; // `< r_cut = 1e-6`, forcing Step 6 -> post-DD recal!
    let mut r_lo = -1e-3_f64;
    let mut is_lb = true;
    let out = polish_region_for_export(
        &prob_thin,
        &mut sys_thin,
        &mut center,
        &mut radius,
        &mut r_lo,
        &mut is_lb,
        1e-6,
        &mut ws,
    )
    .expect("post-DD thin slab must not error in non-strict mode");
    assert!(
        matches!(
            out,
            PolishExportOutcome::Prune | PolishExportOutcome::DemoteThin
        ),
        "Step 6 post-DD recal MUST demote/prune nominal r_upper=2e-7 < r_cut=1e-6, got {out:?}"
    );
}

#[test]
fn test_v101_strict_radius_cut_fail_closed_near_parallel_and_ulp() {
    use crate::solve_with_settings;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};

    // Part A: Exact near-parallel constraints from `r8_strict_radius_cut` — default
    // (`strict_radius_cut=false`) keeps/demotes ambiguous radii near `r0`, whereas
    // `strict_radius_cut=true` MUST fail closed on every radius where `strict=false`
    // flags `n_ambiguous_radius_kept + n_ambiguous_radius_thin > 0` and MUST NEVER
    // return `Solved` with `min_radius_norm < r_cut`.
    let (n, p, m) = (3usize, 2usize, 11usize);
    let a = vec![
        0.1257302210933933,
        -0.1321048632913019,
        0.6404226504432821,
        0.1258606210979063,
        -0.13201015519498896,
        0.6403522769197013,
        0.1254771367991841,
        -0.13222951818380935,
        0.6404309156391516,
        0.12340519031875447,
        -0.13232365495523443,
        0.639176739496029,
        0.11840754754635878,
        -0.13754745311987499,
        0.6372596488795905,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        -1.0,
    ];
    let f_th = vec![
        0.4116305363741328,
        1.0425133694426776,
        -0.12853466294403426,
        1.3664634705496859,
        -0.6651946734866135,
        0.3515100700930197,
    ];
    let b_th = vec![
        0.27104105449554255,
        0.02820368932826237,
        -0.22304977480614252,
        -0.2765176128775258,
        -0.13731774770020175,
        0.06605853704101482,
        -0.30288545506162073,
        -0.06275267246151392,
        -0.04776750297434331,
        0.1622536754057423,
        0.06439773675190226,
        0.10661181271197642,
        -0.19614858282550182,
        -0.03888409010783084,
        0.23519264101839885,
        0.4480293435662282,
        -0.37771965963123605,
        0.45417713242171875,
        0.40376262713469135,
        0.23439342021012824,
        0.07933668909879106,
        -0.09417684436092834,
    ];
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
    let raw_np = MpqpRaw {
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
        b: vec![1.0; m],
        b_th,
        thmin: vec![-2.0; p],
        thmax: vec![2.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol0 = solve_with_settings(&raw_np, &SolveSettings::default());
    assert_eq!(sol0.status, SolveStatus::Solved);
    let r0 = sol0
        .cheb_radii_norm
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(r0.is_finite() && r0 > 1e-7);

    let mut saw_ambig_default = false;
    let mut saw_strict_num_err = false;
    for step in 0..=16usize {
        let f = 1.00000005 + (step as f64) * (1.00000013 - 1.00000005) / 16.0;
        let rc = r0 * f;
        let sf = SolveSettings {
            min_norm_radius: rc,
            strict_radius_cut: false,
            ..SolveSettings::default()
        };
        let res_f = solve_with_settings(&raw_np, &sf);

        let st = SolveSettings {
            strict_radius_cut: true,
            ..sf
        };
        let res_t = solve_with_settings(&raw_np, &st);

        let amb_f =
            res_f.diagnostics.n_ambiguous_radius_kept + res_f.diagnostics.n_ambiguous_radius_thin;
        let min_r_t = res_t
            .cheb_radii_norm
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if amb_f > 0 {
            saw_ambig_default = true;
            assert!(
                matches!(res_t.status, SolveStatus::NumericalError { .. }),
                "strict_radius_cut=true MUST fail closed when strict=false flagged amb={amb_f} at r_cut={rc:.15e}, got {:?}",
                res_t.status
            );
        }
        if matches!(res_t.status, SolveStatus::NumericalError { .. }) {
            saw_strict_num_err = true;
        }
        if res_t.status == SolveStatus::Solved {
            assert!(
                min_r_t >= rc,
                "strict_radius_cut=true returned SOLVED with min_r={min_r_t:.15e} < r_cut={rc:.15e}"
            );
        }
    }
    assert!(
        saw_ambig_default && saw_strict_num_err,
        "Part A r8 scan around r0={r0:.15e} must observe both default ambiguous flags ({saw_ambig_default}) and strict fail-closed NumericalError ({saw_strict_num_err})"
    );

    // Part B: Fine ULP scan around a true region boundary `r*` on a coupled 2D box-constrained QP.
    let raw_ulp = MpqpRaw {
        n: 2,
        m: 6,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.7, 0.7, 1.5],
        f: vec![0.1, -0.2],
        f_th: vec![1.0, 0.3, -0.4, 1.1],
        a: vec![
            1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 1.0, -1.0, 0.6,
        ],
        b: vec![1.0, 1.0, 1.0, 1.0, 1.2, 0.9],
        b_th: vec![0.0; 12],
        thmin: vec![-3.0, -3.0],
        thmax: vec![3.0, 3.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol_u0 = solve_with_settings(&raw_ulp, &SolveSettings::default());
    assert_eq!(sol_u0.status, SolveStatus::Solved);
    let r_star = sol_u0
        .cheb_radii_norm
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(r_star > 1e-4 && r_star.is_finite());

    // Binary search the exact `strict=true` boundary around `r_star` to hit the ULP straddle band.
    let mut lo = r_star * 0.5;
    let mut hi = r_star * 2.0;
    let mut hit_strict_err_b = false;
    let n_full = sol_u0.n_regions;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let s = SolveSettings {
            min_norm_radius: mid,
            strict_radius_cut: true,
            ..SolveSettings::default()
        };
        let sol = solve_with_settings(&raw_ulp, &s);
        match sol.status {
            SolveStatus::NumericalError { .. } => {
                hit_strict_err_b = true;
                break;
            }
            SolveStatus::Solved => {
                let min_r = sol
                    .cheb_radii_norm
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    min_r >= mid,
                    "strict=true returned SOLVED with min_r={min_r:.15e} < r_cut={mid:.15e}"
                );
                if sol.n_regions == n_full {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            other => panic!("unexpected status in ULP scan: {other:?}"),
        }
    }
    assert!(
        hit_strict_err_b,
        "Part B fine ULP binary search around r_star={r_star:.15e} MUST hit strict_radius_cut NumericalError"
    );
}

#[test]
fn test_v101_max_mem_adaptive_threads_and_tight_decomp() {
    use crate::domain_decomp::{compute_effective_decomp_threads, compute_leaf_mem_cap};
    use crate::sinks::{CountOnlySink, LipschitzSink};
    use crate::solve_with_sink;
    use empqp_core::types::{MpqpRaw, ResourceLimits, SolveSettings, SolveStatus};

    // 1) Unit check of adaptive thread selection:
    //    - Tight budgets (`512 KiB`, `1 MiB`) scale 8 threads down cleanly so fixed workspace
    //      stays `<= 50%` of `leaf_mem_cap`.
    //    - Large budgets (`64 MiB`, `145 GiB`) keep requested threads & 75%/80% cap intact.
    let per_worker = 250 * 1024;
    let precomp = 16 * 1024;
    assert_eq!(
        compute_effective_decomp_threads(8, Some(512 * 1024), true, 40, precomp, per_worker),
        1
    );
    assert_eq!(
        compute_effective_decomp_threads(8, Some(1024 * 1024), true, 40, precomp, per_worker),
        1
    );
    assert_eq!(
        compute_effective_decomp_threads(8, Some(64 * 1024 * 1024), true, 40, precomp, per_worker),
        8
    );
    assert_eq!(
        compute_effective_decomp_threads(
            32,
            Some(145usize * 1024 * 1024 * 1024),
            true,
            400,
            precomp,
            1024 * 1024
        ),
        32
    );
    assert_eq!(
        compute_leaf_mem_cap(1000 * 1024 * 1024, true, 8, 256),
        800 * 1024 * 1024
    );
    assert_eq!(
        compute_leaf_mem_cap(1000 * 1024 * 1024, true, 8, 300),
        750 * 1024 * 1024
    );

    // 2) End-to-end tight `max_memory_bytes` consistency across `threads = 1, 2, 4, 8`
    //    in both `LipschitzSink` and `CountOnlySink`.
    let (n, p) = (6usize, 3usize);
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.3 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.4;
            h[(i + 1) * n + i] = 0.4;
        }
    }
    let mut f_th = vec![0.0; n * p];
    for i in 0..n {
        for j in 0..p {
            f_th[i * p + j] = ((i + 1) as f64 * 0.7 - (j + 1) as f64 * 0.45).sin() * 1.8;
        }
    }
    let m = 2 * n + 4;
    let mut a = vec![0.0; m * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
        a[(n + i) * n + i] = -1.0;
    }
    // 4 coupled oblique inequalities to produce rich multi-region geometry
    let extra_rows: [[f64; 6]; 4] = [
        [1.0, 0.5, -0.3, 0.4, 0.2, -0.1],
        [-0.4, 1.0, 0.6, -0.2, 0.5, 0.3],
        [0.3, -0.5, 1.0, 0.7, -0.4, 0.2],
        [0.2, 0.3, -0.4, 1.0, 0.6, -0.5],
    ];
    for (r, row) in extra_rows.iter().enumerate() {
        a[(2 * n + r) * n..(2 * n + r + 1) * n].copy_from_slice(row);
    }
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f: vec![0.05; n],
        f_th,
        a,
        b: vec![1.0; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-2.5; p],
        thmax: vec![2.5; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let mut ref_lip = LipschitzSink::new(n, p);
    let (st_ref, _, _) = solve_with_sink(&raw, &SolveSettings::default(), &mut ref_lip);
    assert_eq!(st_ref, SolveStatus::Solved);
    assert!(
        ref_lip.n_regions >= 50,
        "expected rich partition, got {}",
        ref_lip.n_regions
    );

    for &mem_cap in &[512 * 1024usize, 1024 * 1024] {
        for &threads in &[1usize, 2, 4, 8] {
            let s = SolveSettings {
                threads,
                limits: ResourceLimits {
                    max_memory_bytes: Some(mem_cap),
                    ..ResourceLimits::default()
                },
                ..SolveSettings::default()
            };

            let mut lip = LipschitzSink::new(n, p);
            let (st_l, _, _) = solve_with_sink(&raw, &s, &mut lip);
            assert_eq!(
                st_l,
                SolveStatus::Solved,
                "LipschitzSink max_mem={mem_cap} threads={threads} failed: {st_l:?}"
            );
            assert_eq!(lip.n_regions, ref_lip.n_regions);
            assert!(
                (lip.max_spectral_norm - ref_lip.max_spectral_norm).abs()
                    <= 1e-10 * (1.0 + ref_lip.max_spectral_norm),
                "max_L2 mismatch at max_mem={mem_cap} threads={threads}: {} vs {}",
                lip.max_spectral_norm,
                ref_lip.max_spectral_norm
            );

            let mut cnt = CountOnlySink::default();
            let (st_c, _, _) = solve_with_sink(&raw, &s, &mut cnt);
            assert_eq!(
                st_c,
                SolveStatus::Solved,
                "CountOnlySink max_mem={mem_cap} threads={threads} failed: {st_c:?}"
            );
            assert_eq!(cnt.n_regions, ref_lip.n_regions);
        }
    }
}

#[test]
fn test_v101_illcond_rotated_hessian_1e12_1e14_no_overlap() {
    use crate::solve_with_settings;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    for &kappa in &[1e12_f64, 1e14_f64] {
        let ang = 0.7_f64;
        let (c, s) = (ang.cos(), ang.sin());
        let h00 = c * c + kappa * s * s;
        let h01 = (1.0 - kappa) * c * s;
        let h11 = s * s + kappa * c * c;
        let sk = kappa.sqrt();
        let raw = MpqpRaw {
            n: 2,
            m: 4,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![h00, h01, h01, h11],
            f: vec![0.0, 0.0],
            f_th: vec![c, -s * sk, s, c * sk],
            a: vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
            b: vec![1.0; 4],
            b_th: vec![0.0; 8],
            thmin: vec![-2.0, -2.0],
            thmax: vec![2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        for &threads in &[1usize, 4] {
            let settings = SolveSettings {
                threads,
                ..SolveSettings::default()
            };
            let sol = solve_with_settings(&raw, &settings);
            assert_eq!(
                sol.status,
                SolveStatus::Solved,
                "H_cond={kappa:.0e} threads={threads} failed: {:?}",
                sol.status
            );
            assert_eq!(sol.n_regions, 3);
            assert!(
                sol.diagnostics.max_kkt_residual <= 1e-9,
                "H_cond={kappa:.0e} kkt={:.3e}",
                sol.diagnostics.max_kkt_residual
            );
            let rep = verify_solution_with_config(&raw, &sol, &VerifyConfig::default());
            assert_eq!(
                rep.status,
                VerifyStatus::Pass,
                "H_cond={kappa:.0e} threads={threads} failed verify: {:?}",
                rep.fail_reasons
            );
        }
    }
}

#[test]
fn test_v101_shifted_narrow_param_box_quantization_guard() {
    use crate::solve_with_settings;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // 1) Extreme shifted narrow box `[1e6, 1e6 + 1e-6]` (`shift_ratio = 2e12`) with interior
    //    cuts that cannot survive IEEE-754 `f64` original-coordinate export: MUST fail closed
    //    across 1T, MT, and domain_decomp (NEVER return `Solved` with `HrepMismatch`).
    let raw_bad = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-1e6, -1e6],
        f_th: vec![1.0, 0.0, 0.0, 1.0],
        a: vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
        b: vec![1e-6; 4],
        b_th: vec![0.0; 8],
        thmin: vec![1e6, 1e6],
        thmax: vec![1e6 + 1e-6, 1e6 + 1e-6],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    for &(threads, decomp_budget) in &[(1usize, 0usize), (4, 0), (1, 2)] {
        let s = SolveSettings {
            threads,
            decomp_budget,
            ..SolveSettings::default()
        };
        let sol = solve_with_settings(&raw_bad, &s);
        assert!(
            matches!(
                sol.status,
                SolveStatus::NumericalError { ref reason } if reason.contains("shift quantization")
            ),
            "shifted narrow box (threads={threads}, budget={decomp_budget}) must fail closed, got {:?}",
            sol.status
        );
    }

    // 2) Control A: Unconstrained `[1e6, 1e6 + 1e-6]` (only exact box facets, zero quantization
    //    error) MUST still solve & pass `empqp-verify`.
    let raw_uncon = MpqpRaw {
        b: vec![1.0; 4],
        ..raw_bad.clone()
    };
    let sol_u = solve_with_settings(&raw_uncon, &SolveSettings::default());
    assert_eq!(sol_u.status, SolveStatus::Solved);
    assert_eq!(sol_u.n_regions, 1);
    let rep_u = verify_solution_with_config(&raw_uncon, &sol_u, &VerifyConfig::default());
    assert_eq!(rep_u.status, VerifyStatus::Pass, "{:?}", rep_u.fail_reasons);

    // 3) Control B: Moderately shifted `[100, 101]` with active cuts MUST solve & pass `verify`.
    let raw_mod = MpqpRaw {
        f: vec![-100.5, -100.5],
        b: vec![0.3; 4],
        thmin: vec![100.0, 100.0],
        thmax: vec![101.0, 101.0],
        ..raw_bad.clone()
    };
    let sol_m = solve_with_settings(&raw_mod, &SolveSettings::default());
    assert_eq!(sol_m.status, SolveStatus::Solved);
    assert!(sol_m.n_regions > 1);
    let rep_m = verify_solution_with_config(&raw_mod, &sol_m, &VerifyConfig::default());
    assert_eq!(rep_m.status, VerifyStatus::Pass, "{:?}", rep_m.fail_reasons);

    // 4) Control C: High shift ratio (`[1e6, 1e6 + 1e-1]`, `shift_ratio = 2e7 > 1e7`) where
    //    `f64` round-trip shift (`~2e-9`) is well within tolerance MUST solve & pass `verify`.
    let raw_hi_ok = MpqpRaw {
        f: vec![-1e6 - 0.05, -1e6 - 0.05],
        b: vec![0.03; 4],
        thmin: vec![1e6, 1e6],
        thmax: vec![1e6 + 0.1, 1e6 + 0.1],
        ..raw_bad
    };
    let sol_h = solve_with_settings(&raw_hi_ok, &SolveSettings::default());
    assert_eq!(sol_h.status, SolveStatus::Solved);
    assert!(sol_h.n_regions > 1);
    let rep_h = verify_solution_with_config(&raw_hi_ok, &sol_h, &VerifyConfig::default());
    assert_eq!(rep_h.status, VerifyStatus::Pass, "{:?}", rep_h.fail_reasons);
}

#[test]
fn test_v101_r2_scaled_contradictory_equalities_infeasible() {
    use crate::sinks::{BoundaryOnlySink, CountOnlySink, FullExplicitSink, LipschitzSink};
    use crate::{solve_with_settings, solve_with_sink};
    use empqp_core::types::{MpqpRaw, OutputOptions, SolveSettings, SolveStatus};
    use empqp_verify::{verify_solution_with_config, VerifyConfig, VerifyStatus};

    // 1) Exact repro (`repro_scaled_infeasible.py`) across extreme scales and all 4 sinks:
    //    `scale * z = 0` AND `scale * z = scale` (`z = 0` AND `z = 1` -> strictly Infeasible!).
    for &scale in &[1.0_f64, 1e-12, 1e-24, 1e12, 1e24] {
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 2,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![scale, scale],
            b: vec![0.0, scale],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0, 1],
            meta_json: String::new(),
        };
        let s = SolveSettings::default();
        let mut full = FullExplicitSink::new(1, 2, 1, true, None);
        let (st_f, _, _) = solve_with_sink(&raw, &s, &mut full);
        assert_eq!(st_f, SolveStatus::Infeasible, "Full scale={scale:.1e}");

        let mut bnd = BoundaryOnlySink::new(1, None);
        let (st_b, _, _) = solve_with_sink(&raw, &s, &mut bnd);
        assert_eq!(st_b, SolveStatus::Infeasible, "Boundary scale={scale:.1e}");

        let mut cnt = CountOnlySink::default();
        let (st_c, _, _) = solve_with_sink(&raw, &s, &mut cnt);
        assert_eq!(st_c, SolveStatus::Infeasible, "Count scale={scale:.1e}");

        let mut lip = LipschitzSink::new(1, 1);
        let (st_l, _, _) = solve_with_sink(&raw, &s, &mut lip);
        assert_eq!(st_l, SolveStatus::Infeasible, "Lipschitz scale={scale:.1e}");
    }

    // 2) Zero-`A` tiny RHS equality `0 * z = 1e-12` MUST also return Infeasible.
    let raw_zero_a = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![0.0],
        b: vec![1e-12],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    assert_eq!(
        solve_with_settings(&raw_zero_a, &SolveSettings::default()).status,
        SolveStatus::Infeasible
    );

    // 3) Consistent `1e-12`-scaled & `1e+12`-scaled equalities (`scale * z = scale` -> `z = 1.0`)
    //    MUST still solve & pass `empqp-verify` (including `compute_duals = true`).
    for &scale in &[1e-12_f64, 1e12_f64] {
        let raw_ok = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 1,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, -1.0],
            a: vec![scale, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![scale, 0.5, 0.5],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };
        let s = SolveSettings {
            output: OutputOptions {
                compute_duals: true,
                ..OutputOptions::default()
            },
            ..SolveSettings::default()
        };
        let sol = solve_with_settings(&raw_ok, &s);
        assert_eq!(
            sol.status,
            SolveStatus::Solved,
            "consistent scale={scale:.1e}"
        );
        let rep = verify_solution_with_config(&raw_ok, &sol, &VerifyConfig::default());
        assert_eq!(
            rep.status,
            VerifyStatus::Pass,
            "consistent scale={scale:.1e} verify failed: {:?}",
            rep.fail_reasons
        );
    }
}

#[test]
fn test_v101_r2_lipschitz_witness_preserved_on_mem_limit_separable_and_coupled() {
    use crate::sinks::LipschitzSink;
    use crate::solve_with_sink;
    use empqp_core::types::{MpqpRaw, ResourceLimits, SolveSettings, SolveStatus};

    // 1) Exact `repro_missing_witness.py`: 3-block separable `H=I_3, F=-I_3, A=[I;-I], b=1`
    //    under `threads=1, max_mem_bytes=2048, decomp_budget=1, LIPSCHITZ`.
    let raw = MpqpRaw {
        n: 3,
        m: 6,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0; 3],
        f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
        a: vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            -1.0,
        ],
        b: vec![1.0; 6],
        b_th: vec![0.0; 18],
        thmin: vec![-2.0; 3],
        thmax: vec![2.0; 3],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let s = SolveSettings {
        threads: 1,
        decomp_budget: 1,
        limits: ResourceLimits {
            max_memory_bytes: Some(2048),
            ..ResourceLimits::default()
        },
        ..SolveSettings::default()
    };
    let mut lip = LipschitzSink::new(3, 3);
    let (st, _, _) = solve_with_sink(&raw, &s, &mut lip);
    assert_eq!(st, SolveStatus::MemoryLimitReached);
    assert!(
        (lip.max_spectral_norm - 1.0).abs() <= 1e-12,
        "expected observed L2=1.0, got {}",
        lip.max_spectral_norm
    );
    assert_eq!(
        lip.worst_cheb_center_orig.len(),
        3,
        "observed nonzero Lipschitz norm must preserve full-dim witness center!"
    );
    for (j, &v) in lip.worst_cheb_center_orig.iter().enumerate() {
        assert!(
            v.is_finite() && (-2.0..=2.0).contains(&v),
            "witness coord {j}={v} out of domain [-2, 2]"
        );
    }

    // 2) Non-trivially shifted 2-block separable QP where block 1's origin `theta_1 = 0` is
    //    infeasible (requires online seed discovery `theta_1 >= 1.5`)!
    let raw_shift = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        // Block 0: |z_0| <= 1; Block 1: z_1 <= -1 + theta_1 and -z_1 <= -0.5 => feasible iff theta_1 >= 1.5
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, -1.0, -0.5],
        b_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        thmin: vec![-2.0, -2.0],
        thmax: vec![2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let mut lip2 = LipschitzSink::new(2, 2);
    let (st2, _, _) = solve_with_sink(&raw_shift, &s, &mut lip2);
    assert_eq!(st2, SolveStatus::MemoryLimitReached);
    assert!(lip2.max_spectral_norm > 0.0);
    assert_eq!(lip2.worst_cheb_center_orig.len(), 2);
    assert!(
        lip2.worst_cheb_center_orig[1] >= 1.5 - 1e-6,
        "block 1 witness coord must lie in feasible half-space theta_1 >= 1.5, got {:?}",
        lip2.worst_cheb_center_orig
    );

    // 3) Verify `LipschitzSink::min_radius_norm` is tracked on non-separable monolithic `on_region`.
    let raw_coupled = MpqpRaw {
        h: vec![2.0, 0.5, 0.5, 2.0],
        ..raw_shift
    };
    let mut lip_full = LipschitzSink::new(2, 2);
    let (st3, _, _) = solve_with_sink(&raw_coupled, &SolveSettings::default(), &mut lip_full);
    assert_eq!(st3, SolveStatus::Solved);
    assert!(lip_full.min_radius_norm.is_finite() && lip_full.min_radius_norm > 0.0);
}

#[test]
fn test_v101_r2_canonical_tier2_bit_exact_determinism_across_coarse_history() {
    use crate::kkt::{evaluate_canonical_full_domain, KktEvalResult, KktWorkspace};
    use crate::prof::PhaseProfiler;
    use crate::sinks::CountOnlySink;
    use crate::solve_with_sink;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::{ActiveSetKey, MpqpRaw, SolveSettings, SolveStatus};

    // Build a coupled QP with `m_ineq = 88 >= 64` (exercising both Tier-2 coarse screen & lazy
    // Stage-B paths!) and moderately ill-conditioned `H` (`cond_h = 2e9 > 1e8`, forcing Tier-2).
    let (n, p) = (4usize, 3usize);
    let mut h = vec![0.0; n * n];
    h[0] = 1.0;
    h[5] = 1e3;
    h[10] = 1e6;
    h[15] = 2e9;
    // Rotate slightly in (0, 3) plane so `H` is dense ill-conditioned SPD (`cond_h ~ 2e9`).
    let ang = 0.25_f64;
    let (c, s) = (ang.cos(), ang.sin());
    let (d0, d3) = (1.0_f64, 2e9_f64);
    h[0] = c * c * d0 + s * s * d3;
    h[3] = c * s * (d3 - d0);
    h[12] = h[3];
    h[15] = s * s * d0 + c * c * d3;

    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut b_th = Vec::new();
    // 8 box bounds on z
    for i in 0..n {
        for sgn in [1.0_f64, -1.0] {
            for j in 0..n {
                a.push(if i == j { sgn } else { 0.0 });
            }
            b.push(1.0);
            b_th.extend_from_slice(&[0.0; 3]);
        }
    }
    // 80 extra tilted inequalities (total m = 88 >= 64)
    for k in 0..80usize {
        let t = (k as f64 + 1.0) * 0.17;
        let row = [t.sin(), (1.3 * t).cos(), (0.7 * t).sin(), (0.5 * t).cos()];
        let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        for &v in &row {
            a.push(v / nrm);
        }
        b.push(0.25 + 0.02 * ((k % 7) as f64));
        b_th.extend_from_slice(&[0.25 * (t * 0.3).cos(), 0.25 * (t * 0.5).sin(), 0.15]);
    }
    let m = b.len();
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f: vec![0.0; n],
        f_th: vec![
            5.0, 1.5, -2.0, -2.0, 120.0, 30.0, 30.0, -20.0, 2500.0, 5e5, -8e5, 9e5,
        ],
        a,
        b,
        b_th,
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let prob = NormalizedProblem::from_raw(&raw).expect("valid ill-cond m=88 problem");
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 2]);
    let mut prof = PhaseProfiler::new();

    // Call 1: fresh workspace (`coarse_attempts = 0`).
    let mut ws1 = KktWorkspace::new(&prob);
    let r1 = evaluate_canonical_full_domain(&prob, &key, 1e-7, &mut ws1, &mut prof);

    // Call 2: polluted workspace with tripped coarse-screen circuit breaker (`coarse_attempts = 100`).
    let mut ws2 = KktWorkspace::new(&prob);
    ws2.tier2.coarse_attempts = 100;
    ws2.tier2.coarse_hits = 0;
    ws2.tier2.coarse_skips = 7;
    let r2 = evaluate_canonical_full_domain(&prob, &key, 1e-7, &mut ws2, &mut prof);

    match (r1, r2) {
        (
            KktEvalResult::Evaluated {
                sys: s1, cheb: c1, ..
            },
            KktEvalResult::Evaluated {
                sys: s2, cheb: c2, ..
            },
        ) => {
            assert!(
                s1.used_qr_protection && s2.used_qr_protection,
                "test must exercise Tier-2 canonical path"
            );
            assert_eq!(c1.status, c2.status);
            assert_eq!(c1.radius.to_bits(), c2.radius.to_bits());
            assert_eq!(c1.center.len(), c2.center.len());
            for (a_v, b_v) in c1.center.iter().zip(c2.center.iter()) {
                assert_eq!(
                    a_v.to_bits(),
                    b_v.to_bits(),
                    "canonical full-domain center MUST be bit-exact regardless of coarse_attempts history"
                );
            }
        }
        (a, b) => panic!("expected matching Evaluated results, got {a:?} vs {b:?}"),
    }

    // Also verify `domain_decomp` COUNT_ONLY parity across 1T & 4T with small budget splits.
    let mut ref_cnt = CountOnlySink::default();
    let (st_ref, _, _) = solve_with_sink(&raw, &SolveSettings::default(), &mut ref_cnt);
    assert_eq!(st_ref, SolveStatus::Solved);
    assert!(ref_cnt.n_regions >= 10);
    for &(threads, budget) in &[(1usize, 8usize), (4, 8), (4, 16)] {
        let mut cnt = CountOnlySink::default();
        let s = SolveSettings {
            threads,
            decomp_budget: budget,
            ..SolveSettings::default()
        };
        let (st, _, _) = solve_with_sink(&raw, &s, &mut cnt);
        assert_eq!(st, SolveStatus::Solved);
        assert_eq!(
            cnt.n_regions, ref_cnt.n_regions,
            "domain_decomp COUNT_ONLY parity mismatch at threads={threads} budget={budget}"
        );
    }
}
