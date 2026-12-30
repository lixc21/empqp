//! Unit and regression tests for `empqp-online` (`OnlineSolver` and `ExplicitEvaluator`).
//!
//! # Architectural Role
//! Validates fixed-parameter active-set solving across strictly convex QPs, degenerate/Haar vertices,
//! antiparallel zero-width slabs, canonical minimum-norm LPs and PSD-QPs, and BVH-accelerated explicit
//! table evaluation under anisotropic parameter scaling and all three [`FallbackPolicy`] modes.
//!
//! # Core Test Suites
//! - `OnlineSolver` suites: Warm-start accuracy, equality/degenerate active sets, non-cycling blocking swaps,
//!   Farkas infeasibility rejection, and `<= 1e-9` KKT accuracy across benchmark boundary sweeps.
//! - `ExplicitEvaluator` suites: Scale-invariant normalized boundary tolerances, overlap tie-breaking,
//!   out-of-domain polytope rejection, `NearestRegion` primal-feasibility guards, and `AllowOnlineFallback`.

use std::time::{Duration, Instant};

use empqp_core::cpu::CpuTier;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{
    ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveStatus, R_MIN,
};

use crate::{
    evaluator_simd, EvalPrecision, EvalStatus, ExplicitEvaluator, FallbackPolicy, OnlineSolver,
    OnlineStatus, OnlineWorkspace, REGION_NONE,
};

fn make_2d_strict_convex_qp() -> MpqpRaw {
    MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![
            1.0, 0.0, // z0 <= 1
            -1.0, 0.0, // -z0 <= 1
            0.0, 1.0, // z1 <= 1
            0.0, -1.0, // -z1 <= 1
            1.0, 1.0, // z0 + z1 <= 1.5
        ],
        b: vec![1.0, 1.0, 1.0, 1.0, 1.5],
        b_th: vec![0.0; 10],
        thmin: vec![-2.0, -2.0],
        thmax: vec![2.0, 2.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

#[test]
fn test_online_strict_convex_qp_accuracy_and_warmstart() {
    let raw = make_2d_strict_convex_qp();
    let solver = OnlineSolver::from_raw(&raw).unwrap();
    assert_eq!(solver.problem_class(), ProblemClass::StrictConvexQp);
    let mut ws = OnlineWorkspace::new(raw.n, raw.m);

    // 1. Interior unconstrained: theta = (0.3, -0.4) -> z* = (0.3, -0.4)
    let sol1 = solver.solve_at_into(&[0.3, -0.4], &mut ws);
    assert_eq!(sol1.status, OnlineStatus::Optimal);
    assert!((sol1.z[0] - 0.3).abs() < 1e-12 && (sol1.z[1] + 0.4).abs() < 1e-12);
    assert!(sol1.kkt_residual <= 1e-12);

    // 2. Active diagonal constraint z0 + z1 = 1.5: theta = (0.9, 0.9) -> z* = (0.75, 0.75)
    let sol2 = solver.solve_at_into(&[0.9, 0.9], &mut ws);
    assert_eq!(sol2.status, OnlineStatus::Optimal);
    assert!((sol2.z[0] - 0.75).abs() < 1e-11 && (sol2.z[1] - 0.75).abs() < 1e-11);
    assert_eq!(sol2.active_set, vec![4]);
    assert!(sol2.kkt_residual <= 1e-11);

    // 3. Warm-start with active_set = [4] at nearby theta = (0.95, 0.85) -> z* = (0.8, 0.7)
    let sol3 = solver.solve_at_warm(&[0.95, 0.85], Some(&[4]), &mut ws);
    assert_eq!(sol3.status, OnlineStatus::Optimal);
    assert!((sol3.z[0] - 0.8).abs() < 1e-11 && (sol3.z[1] - 0.7).abs() < 1e-11);
    assert!(sol3.kkt_residual <= 1e-11);
    assert!(sol3.iterations <= 2);

    // 4. Corner active set (z0 = 1, z0 + z1 = 1.5): theta = (1.8, 0.8) -> z* = (1.0, 0.5)
    let sol4 = solver.solve_at_into(&[1.8, 0.8], &mut ws);
    assert_eq!(sol4.status, OnlineStatus::Optimal);
    assert!((sol4.z[0] - 1.0).abs() < 1e-11 && (sol4.z[1] - 0.5).abs() < 1e-11);
    assert_eq!(sol4.active_set, vec![0, 4]);
    assert!(sol4.kkt_residual <= 1e-11);
}

#[test]
fn test_online_degenerate_active_set_and_equality() {
    let raw = MpqpRaw {
        n: 3,
        m: 5,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0x13,
        h: vec![
            2.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, 0.0, 2.0, //
        ],
        f: vec![-4.0, -4.0, 0.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, // z0 <= 1
            0.0, 1.0, 0.0, // z1 <= 1
            1.0, 1.0, 0.0, // z0 + z1 <= 2 (redundant degenerate at (1, 1))
            0.0, 0.0, 1.0, // eq: z2 == theta0
            -1.0, -1.0, 0.0, // -z0 - z1 <= 0
        ],
        b: vec![1.0, 1.0, 2.0, 0.0, 0.0],
        b_th: vec![0.0, 0.0, 0.0, 1.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![3],
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw).unwrap();
    let sol = solver.solve_at(&[0.6]);
    assert_eq!(sol.status, OnlineStatus::Optimal);
    assert!((sol.z[0] - 1.0).abs() < 1e-10);
    assert!((sol.z[1] - 1.0).abs() < 1e-10);
    assert!((sol.z[2] - 0.6).abs() < 1e-10);
    assert!(sol.kkt_residual <= 1e-10);
}

#[test]
fn test_online_lp_and_psd_min_norm() {
    let raw_lp = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x01,
        h: vec![0.0; 4],
        f: vec![-1.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 0.0, 1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let lp_solver = OnlineSolver::from_raw(&raw_lp).unwrap();
    assert_eq!(lp_solver.problem_class(), ProblemClass::LinearProgram);
    let sol_lp = lp_solver.solve_at(&[0.0]);
    assert_eq!(sol_lp.status, OnlineStatus::Optimal);
    assert!((sol_lp.z[0] - 1.0).abs() < 1e-10);
    assert!(
        sol_lp.z[1].abs() < 1e-10,
        "min-norm LP expected z1=0, got {}",
        sol_lp.z[1]
    );
    assert!(sol_lp.kkt_residual <= 1e-10);

    let mut raw_psd = raw_lp.clone();
    raw_psd.h = vec![2.0, 0.0, 0.0, 0.0];
    raw_psd.f = vec![0.0, 0.0];
    raw_psd.f_th = vec![-2.0, 0.0];
    let psd_solver = OnlineSolver::from_raw(&raw_psd).unwrap();
    assert_eq!(
        psd_solver.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    let sol_psd = psd_solver.solve_at(&[0.4]);
    assert_eq!(sol_psd.status, OnlineStatus::Optimal);
    assert!((sol_psd.z[0] - 0.4).abs() < 1e-10);
    assert!(sol_psd.z[1].abs() < 1e-10);
    assert!(sol_psd.kkt_residual <= 1e-10);
}

#[test]
fn test_explicit_evaluator_hit_ood_overlap_and_fallback() {
    let raw = make_2d_strict_convex_qp();
    let online = OnlineSolver::from_raw(&raw).unwrap();

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R0
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R1
        ],
        b_reg: vec![0.2, 1.0, 0.2, 1.0, 0.5, 0.0, 0.5, 0.0],
        cheb_centers: vec![-0.4, -0.4, 0.25, 0.25],
        cheb_radii_norm: vec![0.3, 0.125],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![
            1.0, 0.0, 0.0, 1.0, // R0: z = theta
            0.0, 0.0, 0.0, 0.0, // R1: z = 0 (suboptimal)
        ],
        g_z: vec![0.0, 0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let eval_only = ExplicitEvaluator::new(sol.clone());
    assert_eq!(eval_only.fallback_policy(), FallbackPolicy::ExplicitOnly);
    let r_hit = eval_only.evaluate(&[-0.5, -0.25]);
    assert_eq!(r_hit.status, EvalStatus::HitExplicit);
    assert_eq!(r_hit.region_idx, Some(0));
    assert!((r_hit.z[0] + 0.5).abs() < 1e-12 && (r_hit.z[1] + 0.25).abs() < 1e-12);

    let r_ood = eval_only.evaluate(&[1.5, 1.5]);
    assert_eq!(r_ood.status, EvalStatus::OutOfDomain);

    let eval_fb = ExplicitEvaluator::with_online_fallback(sol, online);
    assert_eq!(
        eval_fb.fallback_policy(),
        FallbackPolicy::AllowOnlineFallback
    );
    let r_ov = eval_fb.evaluate(&[0.1, 0.1]);
    assert_eq!(r_ov.status, EvalStatus::HitExplicit);
    assert_eq!(
        r_ov.region_idx,
        Some(0),
        "overlap must deterministically pick minimum-objective region R0"
    );

    let r_fb = eval_fb.evaluate(&[1.8, 0.8]);
    assert_eq!(r_fb.status, EvalStatus::HitOnlineFallback);
    assert_eq!(r_fb.region_idx, None);
    assert!((r_fb.z[0] - 1.0).abs() < 1e-10 && (r_fb.z[1] - 0.5).abs() < 1e-10);
}

#[test]
fn test_evaluator_out_of_domain_box_and_polytope_with_online_fallback() {
    // Parameter domain: [-2, 2]^2 intersected with polyhedral cut `theta_0 + theta_1 <= 2.2`.
    let mut raw = make_2d_strict_convex_qp();
    raw.k_th = 1;
    raw.ath = vec![1.0, 1.0]; // p x k_th = 2 x 1
    raw.bth = vec![2.2];
    let online = OnlineSolver::from_raw(&raw).unwrap();

    // Explicit table covers only [-0.5, 0.5]^2.
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![0.5, 0.5, 0.5, 0.5],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![0.25],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let eval_fb = ExplicitEvaluator::with_online_fallback(sol, online);

    // 1) Outside parameter box [thmin, thmax] = [-2, 2]^2 -> MUST return OutOfDomain, NOT HitOnlineFallback!
    let r_box_ood = eval_fb.evaluate(&[2.5, 0.0]);
    assert_eq!(r_box_ood.status, EvalStatus::OutOfDomain);

    // 2) Inside [-2, 2]^2, QP-feasible, but violates `theta_0 + theta_1 <= 2.2` (1.5 + 1.5 = 3.0) -> OutOfDomain!
    let r_poly_ood = eval_fb.evaluate(&[1.5, 1.5]);
    assert_eq!(r_poly_ood.status, EvalStatus::OutOfDomain);

    // 3) Inside [-2, 2]^2 AND satisfies `theta_0 + theta_1 = 2.0 <= 2.2` -> HitOnlineFallback!
    let r_in_fb = eval_fb.evaluate(&[1.4, 0.6]);
    assert_eq!(r_in_fb.status, EvalStatus::HitOnlineFallback);
    assert!((r_in_fb.z[0] - 1.0).abs() < 1e-10 && (r_in_fb.z[1] - 0.5).abs() < 1e-10);
}

#[test]
fn test_online_large_gradient_tent_bigm_and_ill_schur() {
    // Tent / Big-M QP where `||g||_inf = 2e7` cancels against active constraint multipliers `lam ~ 2e7`,
    // while `z*` is O(1) AND two nearly parallel active inequalities create `schur_l` diag ratio < 1e-4!
    // min 0.5 z^T H z + [-2e7, -2e7, -2.0]^T z
    // s.t.
    //   0: z0 + z1 <= theta_0                 (active! sum pinned to theta_0)
    //   1: (1 + 1e-5) z0 + (1 - 1e-5) z1 <= theta_0 + 1e-5 * 0.4  (active when z0 - z1 >= 0.4 -> ill-cond Schur!)
    //   2: z0 - z1 <= 0.4                     (also tight / active)
    //   3: z2 <= 1.0
    //   4: -z2 <= 1.0
    //   5: z0 + 0.5*z1 + 0.2*z2 <= 1e6        (Big-M inactive row)
    let raw = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![
            2.1, 0.3, 0.05, //
            0.3, 1.9, -0.05, //
            0.05, -0.05, 2.0, //
        ],
        f: vec![-2.0e7, -2.0e7 + 10.0, -1.5],
        f_th: vec![0.0, 0.0, -0.5],
        a: vec![
            1.0,
            1.0,
            0.0, //
            1.0 + 1e-5,
            1.0 - 1e-5,
            0.0, //
            1.0,
            -1.0,
            0.0, //
            0.0,
            0.0,
            1.0, //
            0.0,
            0.0,
            -1.0, //
            1.0,
            0.5,
            0.2, //
        ],
        b: vec![0.0, 4.0e-6, 0.4, 1.0, 1.0, 1.0e6],
        b_th: vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw).unwrap();
    let mut ws = OnlineWorkspace::default();
    assert_eq!(
        ws.g_th.capacity(),
        0,
        "OnlineWorkspace::default() must be lazy zero-alloc"
    );

    for &th in &[-0.6, 0.0, 0.5] {
        let sol = solver.solve_at_into(&[th], &mut ws);
        assert_eq!(sol.status, OnlineStatus::Optimal, "failed at th={th}");
        assert!(
            sol.iterations < 30,
            "spun for {} iters at th={th}",
            sol.iterations
        );
        assert!(
            sol.kkt_residual <= 1e-11,
            "kkt_residual={:.3e} > 1e-11 at th={th}",
            sol.kkt_residual
        );
        // Expected: z0 + z1 = th, and since f1 = -2e7 + 10 > f0 = -2e7, z0 wants to be as large as possible -> z0 - z1 = 0.4!
        let z0_exp = 0.5 * (th + 0.4);
        let z1_exp = 0.5 * (th - 0.4);
        assert!((sol.z[0] - z0_exp).abs() < 1e-9);
        assert!((sol.z[1] - z1_exp).abs() < 1e-9);
    }

    // Self-contained synthetic Big-M tent & symmetric coupled QP sweep.
    let syn_raw = MpqpRaw {
        n: 3,
        m: 7,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.2, 0.0, 0.2, 2.0, 0.2, 0.0, 0.2, 2.0],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![-1.5, 0.3, 0.3, -1.5, -0.5, 0.5],
        a: vec![
            1.0, 0.0, 0.0, // z0 <= 0.5 + 0.4 th0
            -1.0, 0.0, 0.0, // -z0 <= 0.5 - 0.4 th0
            0.0, 1.0, 0.0, // z1 <= 0.5 + 0.4 th1
            0.0, -1.0, 0.0, // -z1 <= 0.5 - 0.4 th1
            1.0, 1.0, 1.0, // Big-M tent cap
            -1.0, 1.0, -1.0, // Big-M tent cap
            0.0, 0.0, 1.0, // z2 <= 0.6
        ],
        b: vec![0.5, 0.5, 0.5, 0.5, 1e6, 1e6, 0.6],
        b_th: vec![
            0.4, 0.0, -0.4, 0.0, 0.0, 0.4, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.2, -0.2,
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let norm = NormalizedProblem::from_raw(&syn_raw).unwrap();
    let b_sol = OnlineSolver::from_normalized(&norm).unwrap();
    let mut b_ws = OnlineWorkspace::default();
    let mut th_orig = vec![0.0; syn_raw.p];
    for step in [-0.7, -0.2, 0.2, 0.7] {
        let th_n = vec![step; norm.p_eff];
        norm.theta_norm_to_orig(&th_n, &mut th_orig);
        let res = b_sol.solve_at_into(&th_orig, &mut b_ws);
        assert!(
            matches!(res.status, OnlineStatus::Optimal | OnlineStatus::Infeasible),
            "synthetic Big-M sweep at {step} returned {:?}",
            res.status
        );
        if res.status == OnlineStatus::Optimal {
            assert!(res.kkt_residual <= 1e-9);
        }
    }
}

#[test]
fn test_online_degenerate_blocking_swap_no_2cycle_and_deadline() {
    // Degenerate vertex at z = (1, 0) with anti-parallel inequality pair (z0 <= 1 and -z0 <= -1)
    // plus fan of redundant tight inequalities at (1, 0) and multi-scale row norms (1e-4 to 1e4).
    let raw = MpqpRaw {
        n: 2,
        m: 7,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.2, 0.2, 2.0],
        f: vec![5.0, -3.0],
        f_th: vec![0.0, -1.0],
        a: vec![
            1.0e4, 0.0, // 0: z0 <= 1 (scaled 1e4)
            -1.0e-4, 0.0, // 1: -z0 <= -1 (anti-parallel tight inequality! pins z0 == 1)
            1.0, 1.0, // 2: z0 + z1 <= 1   -> z1 <= 0 at z0=1
            2.0, 1.0, // 3: 2*z0 + z1 <= 2 -> z1 <= 0 at z0=1 (degenerate!)
            3.0, 1.0, // 4: 3*z0 + z1 <= 3 -> z1 <= 0 at z0=1 (degenerate!)
            0.0, 1.0, // 5: z1 <= 0        (degenerate!)
            0.0, -1.0, // 6: -z1 <= 2
        ],
        b: vec![1.0e4, -1.0e-4, 1.0, 2.0, 3.0, 0.0, 2.0],
        b_th: vec![0.0; 7],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw).unwrap();
    let mut ws = OnlineWorkspace::new(raw.n, raw.m);

    // Cold start + warm start from opposite-normal row [0] (where objective wants z0 < 1, blocked by row 1!)
    let s_cold = solver.solve_at_into(&[0.5], &mut ws);
    assert_eq!(s_cold.status, OnlineStatus::Optimal);
    assert!((s_cold.z[0] - 1.0).abs() < 1e-10 && s_cold.z[1].abs() < 1e-10);
    assert!(s_cold.kkt_residual <= 1e-10);

    let s_warm = solver.solve_at_warm(&[0.5], Some(&[0, 2]), &mut ws);
    assert_eq!(s_warm.status, OnlineStatus::Optimal);
    assert!((s_warm.z[0] - 1.0).abs() < 1e-10 && s_warm.z[1].abs() < 1e-10);
    assert!(s_warm.kkt_residual <= 1e-10);

    // Expired deadline must return NumericalError immediately without hanging
    ws.set_deadline(Some(Instant::now() - Duration::from_millis(5)));
    let s_exp = solver.solve_at_warm(&[0.5], Some(&[0, 2]), &mut ws);
    assert_eq!(s_exp.status, OnlineStatus::NumericalError);
    ws.set_deadline(None);
}

#[test]
fn test_infeasible_fast_termination() {
    // Self-contained fast-infeasibility regression.
    let raw_inf = MpqpRaw {
        n: 3,
        m: 7,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.2, 0.0, 0.2, 2.0, 0.2, 0.0, 0.2, 2.0],
        f: vec![0.0; 3],
        f_th: vec![-1.0, 0.0, 0.0, -1.0, 0.5, -0.5],
        a: vec![
            1.0, 0.0, 0.0, // z0 <= 0.5
            -1.0, 0.0, 0.0, // -z0 <= 0.5
            0.0, 1.0, 0.0, // z1 <= 0.5
            0.0, -1.0, 0.0, // -z1 <= 0.5
            0.0, 0.0, 1.0, // z2 <= 0.5
            1.0, 1.0, 1.0, // z0 + z1 + z2 <= 1.2 - 1.0 * th0
            -1.0, -1.0, -1.0, // -(z0 + z1 + z2) <= -1.6 + 0.5 * th1
        ],
        b: vec![0.5, 0.5, 0.5, 0.5, 0.5, 1.2, -1.6],
        b_th: vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.5,
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw_inf).unwrap();
    let t0 = Instant::now();
    let sol = solver.solve_at(&[0.5, -0.5]);
    let dt = t0.elapsed();
    assert_eq!(sol.status, OnlineStatus::Infeasible);
    assert!(
        sol.iterations <= 16 && dt.as_millis() < 200,
        "synthetic infeasible solve too slow: iters={}, dt={dt:?}",
        sol.iterations
    );

    let raw_unb_psd = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x01,
        h: vec![2.0, 0.0, 0.0, 0.0],
        f: vec![0.0, -1.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 0.0],
        b_th: vec![0.0; 3],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let unb_solver = OnlineSolver::from_raw(&raw_unb_psd).unwrap();
    assert_eq!(
        unb_solver.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    let sol_unb = unb_solver.solve_at(&[0.0]);
    assert_eq!(sol_unb.status, OnlineStatus::Unbounded);
}

#[test]
fn test_online_haar_n_plus_1_support_strict_1e9_no_cancel_sd() {
    use empqp_core::linalg::verify_kkt_orig;

    // 3D strictly convex QP with Haar (n + 1 = 4) general-position active constraints at z* = (1, 1, 1)
    // and massive gradient cancellation (||f|| ~ 3e8 vs ||H z*|| ~ 2):
    // Normals a_0..a_3 in R^3 satisfy Haar condition (every 3x3 minor non-singular) and
    // positive weights w = [1e8, 1e8, 1e8, 1e8] create -f = H z* + sum_i w_i a_i + [0, 0, 0].
    let a = vec![
        1.0, 0.2, -0.1, // a0 . (1,1,1) = 1.1
        -0.1, 1.0, 0.3, // a1 . (1,1,1) = 1.2
        0.25, -0.15, 1.0, // a2 . (1,1,1) = 1.1
        0.7, 0.8, 0.9, // a3 . (1,1,1) = 2.4 (4th Haar active constraint at (1,1,1)!)
        -1.0, 0.0, 0.0, // box lower
        0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
    ];
    let b = [1.1, 1.2, 1.1, 2.4, 2.0, 2.0, 2.0];
    let h = vec![2.0, 0.3, -0.1, 0.3, 2.5, 0.2, -0.1, 0.2, 1.8];
    // Set f small O(1), wait: to make standard s_d = O(1) while ||A^T lambda|| ~ 1e8 cancels against ||H z*|| ~ 1e8,
    // place z* = (1e7, 1e7, 1e7) so ||f|| = O(1) -> s_d = O(1), while ||H z*|| ~ 2e7 cancels ||A^T lam|| ~ 2e7!
    let scale_z = 1.0e7_f64;
    let b_big: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(i, &bi)| if i < 4 { bi * scale_z } else { bi })
        .collect();
    // Choose positive Haar weights on all 4 rows so -H z* - f lies strictly inside the 4-ray cone where 4 rays can be active in LP:
    let w = [0.8e7_f64, 0.9e7, 0.7e7, 1.1e7];
    let hz = [
        (2.0 + 0.3 - 0.1) * scale_z,
        (0.3 + 2.5 + 0.2) * scale_z,
        (-0.1 + 0.2 + 1.8) * scale_z,
    ];
    let mut f = vec![0.0f64; 3];
    for j in 0..3 {
        let atl: f64 = (0..4).map(|i| a[i * 3 + j] * w[i]).sum();
        f[j] = -(hz[j] + atl);
    }
    // Also test small O(1) f by absorbing the integer part into H diagonal so s_d = O(10) while z* = 1e7!
    let mut h2 = h.clone();
    let mut f2 = vec![0.25, -0.5, 0.125];
    // Adjust w slightly so H2 z* + f2 + sum_{i=0..4} w2_i a_i == 0 with f2 = O(1) (so s_d ~ 10, zero cancel_s_d!)
    h2[0] =
        (-(f2[0] + (0..4).map(|i| a[i * 3] * w[i]).sum::<f64>()) - (0.3 - 0.1) * scale_z) / scale_z;
    // Wait: h2[0] must be > 0; instead choose w < 0? No, w must be > 0, so H z* + A^T w = -f2 requires z* < 0!
    // At z* = (-1e7, -1e7, -1e7), H z* ~ -2e7 and A^T w ~ +2e7 cancel to -f2 = O(1), so s_d = 1 + ||H|| + ||f|| ~ 10!
    let b_neg_z = vec![
        -1.1 * scale_z,
        -1.2 * scale_z,
        -1.1 * scale_z,
        -2.4 * scale_z,
        2.0 * scale_z,
        2.0 * scale_z,
        2.0 * scale_z,
    ];
    let w_cancel = [6.5e6_f64, 9.2e6, 5.8e6, 1.0e7];
    // Solve for positive diagonal H_diag > 0 so H z* + f2 + A_{0..4}^T w_cancel == 0 at z* = (-1e7, -1e7, -1e7):
    let mut h_cancel = vec![0.0f64; 9];
    for j in 0..3 {
        let atl: f64 = (0..4).map(|i| a[i * 3 + j] * w_cancel[i]).sum();
        assert!(atl > 1.0e6);
        h_cancel[j * 3 + j] = (atl + f2[j]) / scale_z;
        assert!(h_cancel[j * 3 + j] > 0.1);
    }
    f2[0] = 0.25;
    let raw = MpqpRaw {
        n: 3,
        m: 7,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: h_cancel,
        f: f2,
        f_th: vec![0.0; 3],
        a,
        b: b_neg_z,
        b_th: vec![0.0; 7],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw).unwrap();
    // Warm-start on a badly skewed subset so rescue LP + Haar Carathéodory + EFT-IR must certify standard s_d <= 1e-9!
    let mut ws = OnlineWorkspace::default();
    for warm in [None, Some(&[0usize, 1][..]), Some(&[2usize, 3][..])] {
        let sol = solver.solve_at_warm(&[0.0], warm, &mut ws);
        assert_eq!(
            sol.status,
            OnlineStatus::Optimal,
            "failed for warm={warm:?}"
        );
        let kkt = verify_kkt_orig(&raw, &[0.0], &sol.z, &sol.lambda);
        assert!(
            kkt.s_d < 20.0,
            "s_d must be O(1) without cancel_s_d inflation, got {}",
            kkt.s_d
        );
        assert!(
            kkt.max_scaled <= 1e-12,
            "strict standard KKT must be <= 1e-12 (<< 1e-9), got {kkt:?}"
        );
    }
    let _ = f;
    let _ = b_big;
}

#[test]
fn test_online_antiparallel_zero_slab_and_4e10_infeasible_rejected() {
    use empqp_core::linalg::verify_kkt_orig;

    // 1. Exact zero-width antiparallel inequality slab (`1e3*(z0 + 2*z1) <= 1e3*th` and `-1e-3*(z0 + 2*z1) <= -1e-3*th`)
    //    with objective pulling strongly across BOTH walls + extra active constraint `z0 - z1 <= -0.5`:
    let raw_slab = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.2, 0.2, 3.0],
        f: vec![-50.0, 40.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0e3, 2.0e3, -1.0e-3, -2.0e-3, 1.0, -1.0, -1.0, 0.0],
        b: vec![0.0, 0.0, -0.5, 5.0],
        b_th: vec![1.0e3, -1.0e-3, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_slab = OnlineSolver::from_raw(&raw_slab).unwrap();
    let mut ws = OnlineWorkspace::default();
    for warm in [
        None,
        Some(&[0usize][..]),
        Some(&[1usize][..]),
        Some(&[0usize, 2][..]),
    ] {
        let sol = solver_slab.solve_at_warm(&[0.6], warm, &mut ws);
        assert_eq!(
            sol.status,
            OnlineStatus::Optimal,
            "zero-slab failed for warm={warm:?}"
        );
        assert!(
            sol.iterations < 25,
            "zero-slab cycled ({} iters)",
            sol.iterations
        );
        assert!(
            sol.lambda.iter().all(|&l| l >= 0.0),
            "negative dual on inequality: {:?}",
            sol.lambda
        );
        let kkt = verify_kkt_orig(&raw_slab, &[0.6], &sol.z, &sol.lambda);
        assert!(kkt.max_scaled <= 1e-12, "zero-slab KKT={kkt:?}");
    }

    // 2. Mathematically infeasible `-4e-10` antiparallel gap (plus Big-M inactive row `1e6`)
    //    must strictly return `OnlineStatus::Infeasible`.
    for &(b0, b1) in &[(0.0_f64, -4.0e-10_f64), (10.0, -10.0 - 4.0e-10)] {
        let raw_inf = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: vec![2.0, 0.0, 0.0, 2.0],
            f: vec![-4.0, -2.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
            b: vec![b0, b1, 1.0e6],
            b_th: vec![0.0; 3],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let s_inf = OnlineSolver::from_raw(&raw_inf).unwrap();
        assert_eq!(
            s_inf.solve_at_warm(&[0.0], None, &mut ws).status,
            OnlineStatus::Infeasible
        );
        assert_eq!(
            s_inf.solve_at_warm(&[0.0], Some(&[0]), &mut ws).status,
            OnlineStatus::Infeasible
        );
        assert_eq!(
            s_inf.solve_at_warm(&[0.0], Some(&[1]), &mut ws).status,
            OnlineStatus::Infeasible
        );
    }
}

#[test]
fn test_online_synthetic_boundary_sweeps_strict_1e9() {
    use empqp_core::linalg::verify_kkt_orig;

    let run_boundary_sweep = |label: &str, raw: &MpqpRaw| {
        let norm = NormalizedProblem::from_raw(raw).unwrap();
        let solver = OnlineSolver::from_normalized(&norm).unwrap();
        let mut ws = OnlineWorkspace::default();
        let p = norm.p_eff;
        let mut th_orig = vec![0.0; raw.p];

        let mut check_pt = |th_n: &[f64]| -> OnlineStatus {
            norm.theta_norm_to_orig(th_n, &mut th_orig);
            let sol = solver.solve_at_into(&th_orig, &mut ws);
            assert!(
                matches!(sol.status, OnlineStatus::Optimal | OnlineStatus::Infeasible),
                "{label} returned {:?} (kkt={:.3e}) at th_n={th_n:?}",
                sol.status,
                sol.kkt_residual
            );
            if sol.status == OnlineStatus::Optimal {
                let kkt = verify_kkt_orig(raw, &th_orig, &sol.z, &sol.lambda);
                assert!(
                    kkt.max_scaled <= 1e-9,
                    "{label} violated strict 1e-9 KKT: {kkt:?} at th_n={th_n:?}"
                );
            }
            sol.status
        };

        // Sweep origin, corners, axis faces, and bisect 24 rays onto exact feasibility boundaries!
        let mut anchor_feas: Option<Vec<f64>> = None;
        for s in [0.0, -0.5, 0.5, -1.0, 1.0] {
            let pt = vec![s; p];
            if check_pt(&pt) == OnlineStatus::Optimal && anchor_feas.is_none() {
                anchor_feas = Some(pt);
            }
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        for ray_id in 0..24usize {
            let mut target = vec![0.0; p];
            for j in 0..p {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                target[j] = if ray_id < 2 * p {
                    if j == ray_id / 2 {
                        if ray_id.is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    2.0 * u - 1.0
                };
            }
            let st_end = check_pt(&target);
            if st_end == OnlineStatus::Optimal && anchor_feas.is_none() {
                anchor_feas = Some(target.clone());
            }
            if let Some(ref anc) = anchor_feas {
                if st_end == OnlineStatus::Infeasible {
                    let (mut lo, mut hi) = (0.0f64, 1.0f64);
                    let mut mid_pt = vec![0.0; p];
                    for _ in 0..42 {
                        let mid = 0.5 * (lo + hi);
                        for j in 0..p {
                            mid_pt[j] = anc[j] + mid * (target[j] - anc[j]);
                        }
                        if check_pt(&mid_pt) == OnlineStatus::Optimal {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                }
            }
        }
    };

    // Self-contained synthetic coupled QP with a non-trivial feasibility boundary in [-1, 1]^4.
    let syn_raw = MpqpRaw {
        n: 3,
        m: 8,
        p: 4,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![3.0, 0.4, -0.2, 0.4, 2.5, 0.3, -0.2, 0.3, 2.2],
        f: vec![0.1, -0.2, 0.05],
        f_th: vec![
            -1.2, 0.3, -0.1, 0.2, 0.2, -1.1, 0.25, -0.15, -0.1, 0.2, -1.3, 0.3,
        ],
        a: vec![
            1.0, 0.0, 0.0, // z0 <= 0.6 + 0.2 th0
            -1.0, 0.0, 0.0, // -z0 <= 0.6 - 0.2 th0
            0.0, 1.0, 0.0, // z1 <= 0.6 + 0.2 th1
            0.0, -1.0, 0.0, // -z1 <= 0.6 - 0.2 th1
            0.0, 0.0, 1.0, // z2 <= 0.6 + 0.2 th2
            0.0, 0.0, -1.0, // -z2 <= 0.6 - 0.2 th2
            1.0, 1.0, 1.0, // upper sum bound shifting with theta
            -1.0, -1.0, -1.0, // lower sum bound creating infeasible corners
        ],
        b: vec![0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.8, 0.8],
        b_th: vec![
            0.2, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0,
            0.0, 0.2, 0.0, 0.0, 0.0, -0.2, 0.0, -0.9, -0.8, -0.7, -0.6, -0.9, -0.8, -0.7, -0.6,
        ],
        thmin: vec![-1.0; 4],
        thmax: vec![1.0; 4],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    run_boundary_sweep("synthetic_boundary_sweep_4d", &syn_raw);
}

#[test]
fn test_evaluator_anisotropic_theta_scale_normalized_boundary_tolerance() {
    // Extreme anisotropic physical box: theta_0 in [-1e-3, 1e-3] (scale = 1e-3),
    // theta_1 in [-1e3, 1e3] (scale = 1e3).
    // Region R0: theta_0 <= 0.0 and theta_1 <= 0.0 inside the box.
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0e-3, 1.0e3],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![
            1.0, 0.0, // theta_0 <= 0
            -1.0, 0.0, // -theta_0 <= 1e-3
            0.0, 1.0, // theta_1 <= 0
            0.0, -1.0, // -theta_1 <= 1e3
        ],
        b_reg: vec![0.0, 1.0e-3, 0.0, 1.0e3],
        cheb_centers: vec![-5.0e-4, -5.0e2],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let eval = ExplicitEvaluator::new(sol); // default normalized tol = 1e-7

    // 1) Physical +5e-8 on axis 0 is +5e-5 in normalized [-1, 1]^2 (>> 1e-7) -> MUST miss!
    let r_miss_small_axis = eval.evaluate(&[5.0e-8, -100.0]);
    assert_eq!(
        r_miss_small_axis.status,
        EvalStatus::OutOfDomain,
        "5e-8 physical == 5e-5 normalized on 1e-3 axis must exceed 1e-7 tol"
    );

    // 2) Physical +5e-11 on axis 0 is +5e-8 in normalized [-1, 1]^2 (<= 1e-7) -> MUST hit!
    let r_hit_small_axis = eval.evaluate(&[5.0e-11, -100.0]);
    assert_eq!(r_hit_small_axis.status, EvalStatus::HitExplicit);
    assert_eq!(r_hit_small_axis.region_idx, Some(0));

    // 3) Physical +5e-5 on axis 1 is +5e-8 in normalized [-1, 1]^2 (<= 1e-7) -> MUST hit!
    let r_hit_large_axis = eval.evaluate(&[-5.0e-4, 5.0e-5]);
    assert_eq!(
        r_hit_large_axis.status,
        EvalStatus::HitExplicit,
        "5e-5 physical == 5e-8 normalized on 1e3 axis must be accepted within 1e-7 tol"
    );

    // 4) Physical +5e-4 on axis 1 is +5e-7 in normalized [-1, 1]^2 (> 1e-7) -> MUST miss!
    let r_miss_large_axis = eval.evaluate(&[-5.0e-4, 5.0e-4]);
    assert_eq!(r_miss_large_axis.status, EvalStatus::OutOfDomain);
}

#[test]
fn test_evaluator_nearest_region_sliver_gap_and_primal_feasibility_guard() {
    // 1D parameter theta in [-1, 1], decision z in R^1:
    // min 0.5 z^2 - theta * z  s.t.  z <= 0.5  and  z >= theta - 0.8 (i.e. -z <= 0.8 - theta)
    // Wait: let's also add constraint `z <= 1.0 - theta` and `-z <= -0.9`? Better yet:
    // Make QP feasible for theta <= 0.6 and primal-INFEASIBLE for theta > 0.6 via:
    //   0:  z <= 0.6
    //   1: -z <= -theta   (i.e. z >= theta -> infeasible when theta > 0.6!)
    // Explicit table has two regions separated by a 1e-6 sliver gap around theta = -0.1:
    //   R0: [-1.0, -0.1 - 5e-7], law z = 0.0 (feasible whenever theta <= 0.0 <= 0.6!)
    //   R1: [-0.1 + 5e-7, 0.6],  law z = theta.max(0.0) -> let R1 cover [0.0 + 5e-7, 0.6] with z = theta,
    //       and R0 cover [-1.0, -5e-7] with z = 0.0!
    //   - At theta = 0.0 (inside the [-5e-7, +5e-7] sub-r_cut sliver gap!):
    //     normalized distance to R0 and R1 is 5e-7 > 1e-7 (missed by ExplicitOnly),
    //     and R0's law z = 0.0 satisfies z <= 0.6 and -z <= 0.0 (primal violation == 0.0 <= 1e-7)
    //     -> NearestRegion returns `HitNearestRegion`!
    //   - At theta = 0.6000004 (4e-7 past R1's right boundary theta <= 0.6, still inside max_snap_tol = 1e-5
    //     and inside parameter box [-1, 1], where the QP itself is infeasible because z <= 0.6 & z >= 0.6000004):
    //     R1's affine law z = theta = 0.6000004 violates `z <= 0.6` by `4e-7 > 1e-7`!
    //     -> Primal feasibility guard rejects R1 and falls through to `OnlineSolver` -> `EvalStatus::Infeasible`!
    //   - At theta = 0.55 if R1 were truncated at 0.5 (say R1 covers [5e-7, 0.5] with suboptimal/clamped law z = 0.5):
    //     at theta = 0.500005 (`5e-6` outside R1, within `max_snap_tol = 1e-4`), R1's law `z = 0.5` violates
    //     `-z <= -theta` (`-0.5 <= -0.500005` -> viol = `5e-6 > 1e-7`), while QP IS feasible (`z* = 0.500005 <= 0.6`)!
    //     -> NearestRegion rejects primal-infeasible `z = 0.5` and falls through to `OnlineSolver` -> `HitOnlineFallback`!
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![1.0, -1.0],
        b: vec![0.6, 0.0],
        b_th: vec![0.0, -1.0], // z <= 0.6 and -z <= -theta (z >= theta)
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let online = OnlineSolver::from_raw(&raw).unwrap();

    let sol = ExplicitSolution {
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
        a_reg: vec![
            1.0, -1.0, // R0: theta <= -5e-7, -theta <= 1.0
            1.0, -1.0, // R1: theta <= 0.5,   -theta <= -5e-7
        ],
        b_reg: vec![-5.0e-7, 1.0, 0.5, -5.0e-7],
        cheb_centers: vec![-0.5, 0.25],
        cheb_radii_norm: vec![0.49, 0.24],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        // R0 law: z = 0.0; R1 law: constant z = 0.5 (clamped so theta > 0.5 violates z >= theta!)
        f_z: vec![0.0, 0.0],
        g_z: vec![0.0, 0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let eval_only = ExplicitEvaluator::new(sol.clone());
    assert_eq!(eval_only.evaluate(&[0.0]).status, EvalStatus::OutOfDomain);

    let eval_near = ExplicitEvaluator::with_nearest_region(sol.clone(), Some(online), 1.0e-4);
    assert_eq!(eval_near.fallback_policy(), FallbackPolicy::NearestRegion);

    // (a) Sliver gap at theta = 0.0 (5e-7 violation <= 1e-4, z = 0.0 is primal-feasible): HitNearestRegion!
    let r_gap = eval_near.evaluate(&[0.0]);
    assert_eq!(r_gap.status, EvalStatus::HitNearestRegion);
    assert_eq!(r_gap.region_idx, Some(0));
    assert!(r_gap.z[0].abs() < 1e-12);
    assert!((r_gap.max_violation - 5.0e-7).abs() < 1e-12);

    // (b) At theta = 0.50001 (1e-5 outside R1 <= 1e-4 snap tol), R1's law z = 0.5 violates z >= 0.50001 by 1e-5 > 1e-7,
    //     so primal guard rejects R1 and falls through to OnlineSolver -> HitOnlineFallback with z* = 0.50001!
    let r_prim_guard_fb = eval_near.evaluate(&[0.50001]);
    assert_eq!(r_prim_guard_fb.status, EvalStatus::HitOnlineFallback);
    assert!((r_prim_guard_fb.z[0] - 0.50001).abs() < 1e-10);

    // (c) Beyond max_snap_tol (theta = 0.65, dist to R1 is 0.15 > 1e-4) where QP is infeasible: Infeasible!
    let r_infeas = eval_near.evaluate(&[0.65]);
    assert_eq!(r_infeas.status, EvalStatus::Infeasible);

    // (d) Without OnlineSolver attached, beyond max_snap_tol returns OutOfDomain cleanly.
    let eval_near_no_solver = ExplicitEvaluator::with_nearest_region(sol, None, 1.0e-4);
    assert_eq!(
        eval_near_no_solver.evaluate(&[0.0]).status,
        EvalStatus::HitNearestRegion
    );
    assert_eq!(
        eval_near_no_solver.evaluate(&[0.501]).status,
        EvalStatus::OutOfDomain
    );
}

#[test]
fn test_evaluator_high_offset_1e8_eft106_primal_law_and_halfspace_boundary() {
    // Part A: High-offset `theta_center = 1e8` catastrophic cancellation in `z = g_z + F_z * theta`.
    // At theta = [1e8, 1e8, 1e8, 1e8 + 0.125] (exact IEEE-754 floats):
    //   z0 = -3e8 + (1*th0 + 1*th1 + 1*th2 + 2e-16*th3) = 2e-16 * (1e8 + 0.125) ~= 2.0e-8
    //   z1 = -3e8 + (1*th0 + 1*th1 + 1*th2 + 1e-12*th3) = 1e-12 * (1e8 + 0.125) ~= 1.00000000125e-4
    // Because 1 ULP(3e8) = 2^-24 ~= 5.96e-8, 53-bit Fast53 swallows z0 completely to 0.0 (err 2e-8)
    // and distorts z1 by ~1.66e-8, while AdaptiveEft106 and ExactEft106 achieve <= 1e-12 accuracy.
    let center = 1.0e8_f64;
    let theta_q = [center, center, center, center + 0.125];
    let z0_expected = 2.0e-16_f64 * (center + 0.125);
    let z1_expected = 1.0e-12_f64 * (center + 0.125);

    let box_a = vec![
        1.0, 0.0, 0.0, 0.0, //
        -1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, -1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 0.0, -1.0, //
    ];
    let box_b = vec![
        center + 1.0,
        -(center - 1.0),
        center + 1.0,
        -(center - 1.0),
        center + 1.0,
        -(center - 1.0),
        center + 1.0,
        -(center - 1.0),
    ];

    let sol_law = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 2,
        p: 4,
        min_norm_radius: R_MIN,
        theta_center: vec![center; 4],
        theta_scale: vec![1.0; 4],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 8],
        a_reg: box_a.clone(),
        b_reg: box_b.clone(),
        cheb_centers: vec![center; 4],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![
            1.0, 1.0, 1.0, 2.0e-16, //
            1.0, 1.0, 1.0, 1.0e-12, //
        ],
        g_z: vec![-3.0 * center, -3.0 * center],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let eval_fast = ExplicitEvaluator::new(sol_law.clone()).with_precision(EvalPrecision::Fast53);
    let eval_adapt = ExplicitEvaluator::new(sol_law.clone());
    assert_eq!(eval_adapt.precision(), EvalPrecision::AdaptiveEft106);
    let eval_exact = ExplicitEvaluator::new(sol_law).with_precision(EvalPrecision::ExactEft106);

    for tier in [CpuTier::active(), CpuTier::Scalar] {
        let mut ws = OnlineWorkspace::default();
        let mut z_fast = [0.0f64; 2];
        let mut z_adapt = [0.0f64; 2];
        let mut z_exact = [0.0f64; 2];

        let o_fast = eval_fast.evaluate_into_with_tier(&theta_q, &mut z_fast, &mut ws, tier);
        let o_adapt = eval_adapt.evaluate_into_with_tier(&theta_q, &mut z_adapt, &mut ws, tier);
        let o_exact = eval_exact.evaluate_into_with_tier(&theta_q, &mut z_exact, &mut ws, tier);

        assert_eq!(o_fast.status, EvalStatus::HitExplicit);
        assert_eq!(o_adapt.status, EvalStatus::HitExplicit);
        assert_eq!(o_exact.status, EvalStatus::HitExplicit);

        // Fast53 suffers > 1e-8 catastrophic cancellation error on both components.
        assert!(
            (z_fast[0] - z0_expected).abs() > 1.0e-8,
            "tier={tier}: expected Fast53 z0 cancellation error > 1e-8, got {:.3e}",
            (z_fast[0] - z0_expected).abs()
        );
        assert!(
            (z_fast[1] - z1_expected).abs() > 1.0e-8,
            "tier={tier}: expected Fast53 z1 cancellation error > 1e-8, got {:.3e}",
            (z_fast[1] - z1_expected).abs()
        );

        // AdaptiveEft106 and ExactEft106 achieve <= 1e-12 accuracy and match bit-for-bit.
        assert!(
            (z_adapt[0] - z0_expected).abs() <= 1.0e-12,
            "tier={tier}: AdaptiveEft106 z0 err={:.3e}",
            (z_adapt[0] - z0_expected).abs()
        );
        assert!(
            (z_adapt[1] - z1_expected).abs() <= 1.0e-12,
            "tier={tier}: AdaptiveEft106 z1 err={:.3e}",
            (z_adapt[1] - z1_expected).abs()
        );
        assert!((z_exact[0] - z0_expected).abs() <= 1.0e-12);
        assert!((z_exact[1] - z1_expected).abs() <= 1.0e-12);
        assert_eq!(z_adapt, z_exact);
    }

    // Part B: High-offset `theta_center = 1e8` halfspace boundary 106-bit precision test (9 halfspaces
    // exercising 3 SoA 4-row blocks with 1 valid lane in the tail block).
    // Case B1: `a = [1, 1, 1, 2.5e-16]`, `b = 3e8`, `theta = [1e8; 4]` -> exact viol = 2.5e-8 / sqrt(3) ~= 1.4434e-8.
    //   Fast53 rounds `3e8 + 2.5e-8` down to `3e8` (viol_53 = 0.0), falsely accepting at `tol = 1e-8`.
    //   AdaptiveEft106 & ExactEft106 reject at `tol = 1e-8` and accept with exact violation at `tol = 2e-8`.
    let theta_b = [center; 4];
    let mut a_b1 = box_a.clone();
    a_b1.extend_from_slice(&[1.0, 1.0, 1.0, 2.5e-16]);
    let mut b_b1 = box_b.clone();
    b_b1.push(3.0 * center);
    let sol_b1 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 4,
        min_norm_radius: R_MIN,
        theta_center: vec![center; 4],
        theta_scale: vec![1.0; 4],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 9],
        a_reg: a_b1,
        b_reg: b_b1,
        cheb_centers: vec![center - 0.5; 4],
        cheb_radii_norm: vec![0.25],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0; 4],
        g_z: vec![1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let mut eb1_fast = ExplicitEvaluator::new(sol_b1.clone()).with_precision(EvalPrecision::Fast53);
    let mut eb1_adapt = ExplicitEvaluator::new(sol_b1.clone());
    let mut eb1_exact = ExplicitEvaluator::new(sol_b1).with_precision(EvalPrecision::ExactEft106);
    eb1_fast.set_tolerance(1.0e-8);
    eb1_adapt.set_tolerance(1.0e-8);
    eb1_exact.set_tolerance(1.0e-8);

    let viol_b1_expected = 2.5e-8_f64 / 3.0_f64.sqrt();
    for tier in [CpuTier::active(), CpuTier::Scalar] {
        let mut ws = OnlineWorkspace::default();
        let mut z = [0.0f64; 1];
        assert_eq!(
            eb1_fast
                .evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier)
                .status,
            EvalStatus::HitExplicit,
            "Fast53 is expected to falsely accept rounded-down 2.5e-8 residual"
        );
        assert_eq!(
            eb1_adapt
                .evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier)
                .status,
            EvalStatus::OutOfDomain,
            "tier={tier}: AdaptiveEft106 must reject true viol 1.44e-8 > tol 1e-8"
        );
        assert_eq!(
            eb1_exact
                .evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier)
                .status,
            EvalStatus::OutOfDomain
        );
    }

    eb1_adapt.set_tolerance(2.0e-8);
    eb1_exact.set_tolerance(2.0e-8);
    for tier in [CpuTier::active(), CpuTier::Scalar] {
        let mut ws = OnlineWorkspace::default();
        let mut z = [0.0f64; 1];
        let o_ad = eb1_adapt.evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier);
        let o_ex = eb1_exact.evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier);
        assert_eq!(o_ad.status, EvalStatus::HitExplicit);
        assert_eq!(o_ex.status, EvalStatus::HitExplicit);
        assert!((o_ad.max_violation - viol_b1_expected).abs() <= 1.0e-14);
        assert_eq!(o_ad.max_violation, o_ex.max_violation);
    }

    // Case B2: `a = [1, 1, 1, 4.0e-16]`, `b = 3e8`, `theta = [1e8; 4]` -> exact viol = 4.0e-8 / sqrt(3) ~= 2.3094e-8.
    //   Fast53 rounds `3e8 + 4.0e-8` up to `3e8 + 5.96e-8` (viol_53 ~= 3.44e-8 > 2.5e-8), falsely rejecting.
    //   AdaptiveEft106 & ExactEft106 accurately accept at `tol = 2.5e-8`.
    let mut a_b2 = box_a;
    a_b2.extend_from_slice(&[1.0, 1.0, 1.0, 4.0e-16]);
    let mut b_b2 = box_b;
    b_b2.push(3.0 * center);
    let sol_b2 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 4,
        min_norm_radius: R_MIN,
        theta_center: vec![center; 4],
        theta_scale: vec![1.0; 4],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 9],
        a_reg: a_b2,
        b_reg: b_b2,
        cheb_centers: vec![center - 0.5; 4],
        cheb_radii_norm: vec![0.25],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0; 4],
        g_z: vec![2.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let mut eb2_fast = ExplicitEvaluator::new(sol_b2.clone()).with_precision(EvalPrecision::Fast53);
    let mut eb2_adapt = ExplicitEvaluator::new(sol_b2.clone());
    let mut eb2_exact = ExplicitEvaluator::new(sol_b2).with_precision(EvalPrecision::ExactEft106);
    eb2_fast.set_tolerance(2.5e-8);
    eb2_adapt.set_tolerance(2.5e-8);
    eb2_exact.set_tolerance(2.5e-8);

    let viol_b2_expected = 4.0e-8_f64 / 3.0_f64.sqrt();
    for tier in [CpuTier::active(), CpuTier::Scalar] {
        let mut ws = OnlineWorkspace::default();
        let mut z = [0.0f64; 1];
        assert_eq!(
            eb2_fast
                .evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier)
                .status,
            EvalStatus::OutOfDomain,
            "Fast53 is expected to falsely reject rounded-up 4.0e-8 residual"
        );
        let o_ad = eb2_adapt.evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier);
        let o_ex = eb2_exact.evaluate_into_with_tier(&theta_b, &mut z, &mut ws, tier);
        assert_eq!(o_ad.status, EvalStatus::HitExplicit);
        assert_eq!(o_ex.status, EvalStatus::HitExplicit);
        assert!((o_ad.max_violation - viol_b2_expected).abs() <= 1.0e-14);
        assert_eq!(o_ad.max_violation, o_ex.max_violation);
    }
}

/// Build a 15-region non-overlapping 2D explicit partition over `[-1.5, 1.5]^2 \ (0.75, 1.5]^2`
/// with varied halfspace counts (4, 5, 6, 7 rows) to exercise multi-level BVH + partial 4-wide SoA blocks.
fn make_15_region_grid_solution_and_raw() -> (MpqpRaw, ExplicitSolution) {
    let mut raw = make_2d_strict_convex_qp();
    raw.k_th = 1;
    raw.ath = vec![1.0, 1.0];
    raw.bth = vec![3.2];

    let edges = [-1.5_f64, -0.75, 0.0, 0.75, 1.5];
    let mut region_halfspace_offsets = vec![0u64];
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::new();
    let mut cheb_radii_norm = Vec::new();
    let mut region_flags = Vec::new();
    let mut active_offsets = vec![0u64];
    let mut f_z = Vec::new();
    let mut g_z = Vec::new();

    let mut reg_id = 0usize;
    for ix in 0..4usize {
        for iy in 0..4usize {
            // Leave top-right cell (0.75..1.5, 0.75..1.5) uncovered to test fallback & NearestRegion.
            if ix == 3 && iy == 3 {
                continue;
            }
            let (x0, x1) = (edges[ix], edges[ix + 1]);
            let (y0, y1) = (edges[iy], edges[iy + 1]);
            // Core 4 box facets:
            a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            b_reg.extend_from_slice(&[x1, -x0, y1, -y0]);
            let mut n_hs = 4usize;

            // Add 0..3 non-binding redundant outer cuts so regions span 4, 5, 6, 7 halfspaces.
            let extra = reg_id % 4;
            if extra >= 1 {
                a_reg.extend_from_slice(&[1.0, 1.0]);
                b_reg.push(x1 + y1 + 0.5);
                n_hs += 1;
            }
            if extra >= 2 {
                a_reg.extend_from_slice(&[-1.0, 1.0]);
                b_reg.push(-x0 + y1 + 0.5);
                n_hs += 1;
            }
            if extra >= 3 {
                a_reg.extend_from_slice(&[1.0, -1.0]);
                b_reg.push(x1 - y0 + 0.5);
                n_hs += 1;
            }

            let prev = *region_halfspace_offsets.last().unwrap();
            region_halfspace_offsets.push(prev + n_hs as u64);
            cheb_centers.extend_from_slice(&[0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
            cheb_radii_norm.push(0.375 / 2.0);
            region_flags.push(0);
            active_offsets.push(0);

            // Distinct primal affine law per cell (feasible inside [-1, 1]^2, z0 + z1 <= 1.5).
            let scale = 0.25 + 0.02 * (reg_id as f64);
            let bias0 = 0.01 * ((ix as f64) - 1.5);
            let bias1 = 0.01 * ((iy as f64) - 1.5);
            f_z.extend_from_slice(&[scale, 0.05, -0.05, scale]);
            g_z.extend_from_slice(&[bias0, bias1]);
            reg_id += 1;
        }
    }

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: reg_id,
        region_halfspace_offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags,
        active_offsets,
        active_indices: vec![],
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (raw, sol)
}

fn make_mixed_2d_query_batch() -> Vec<f64> {
    let mut thetas = Vec::with_capacity(192 * 2);

    // 1. 72 smooth continuous trajectory points crossing multiple cells + facet transitions.
    for i in 0..72usize {
        let t = (i as f64) / 71.0;
        let x = -1.45 + 2.90 * t;
        let y = -1.40 + 2.75 * (0.5 + 0.5 * (t * 9.0).sin());
        thetas.extend_from_slice(&[x, y]);
    }

    // 2. 40 exact facet, corner, and +-5e-8 boundary-crossing trajectory points.
    let boundary_pts: &[(f64, f64)] = &[
        (-0.75, -0.3),
        (-0.75 - 5.0e-8, -0.3),
        (-0.75 + 5.0e-8, -0.3),
        (0.0, 0.0),
        (0.0 - 5.0e-8, 0.0 + 5.0e-8),
        (0.0 + 5.0e-8, 0.0 - 5.0e-8),
        (0.75, -0.75),
        (0.75 + 5.0e-8, 0.3),
        (0.75 - 5.0e-8, 0.3),
        (0.3, 0.75 + 5.0e-8),
        (0.3, 0.75 - 5.0e-8),
        (1.5, -1.5),
        (-1.5, 1.5),
        (0.75, 0.75),
        (0.75 + 1.0e-4, 0.75 + 1.0e-4),
        (0.75 + 1.0e-5, 0.85),
    ];
    for &(x, y) in boundary_pts {
        thetas.extend_from_slice(&[x, y]);
    }
    // Repeat a smooth crossing right across x = 0.0 from negative to positive in 1e-8 steps.
    for k in -12i32..12i32 {
        thetas.extend_from_slice(&[(k as f64) * 2.0e-8, 0.25]);
    }

    // 3. 40 deterministic pseudo-random interior points across [-1.5, 1.5]^2.
    let mut rng = 0xD1B5_4A32_D192_ED03_u64;
    for _ in 0..40 {
        let mut next_u = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        let x = -1.5 + 3.0 * next_u();
        let y = -1.5 + 3.0 * next_u();
        thetas.extend_from_slice(&[x, y]);
    }

    // 4. 24 online-fallback points inside uncovered hole (0.8..1.6, 0.8..1.5) & x + y <= 3.2.
    for i in 0..24usize {
        let a = (i % 6) as f64;
        let b = (i / 6) as f64;
        let x = 0.85 + 0.12 * a;
        let y = 0.85 + 0.14 * b;
        thetas.extend_from_slice(&[x, y]);
    }

    // 5. 16 out-of-domain points (outside box [-2, 2]^2 or violating x + y <= 3.2).
    for i in 0..8usize {
        let off = 2.05 + 0.1 * (i as f64);
        thetas.extend_from_slice(&[off, 0.2]);
        thetas.extend_from_slice(&[1.75 + 0.02 * (i as f64), 1.75]);
    }

    assert_eq!(thetas.len(), 192 * 2);
    thetas
}

#[test]
fn test_evaluator_zero_alloc_batch_and_parallel_strict_equivalence() {
    let (raw, sol) = make_15_region_grid_solution_and_raw();
    let online = OnlineSolver::from_raw(&raw).unwrap();
    let thetas = make_mixed_2d_query_batch();
    let n_queries = thetas.len() / 2;
    let n = sol.n;

    let evaluators = [
        ExplicitEvaluator::new(sol.clone()),
        ExplicitEvaluator::with_online_fallback(sol.clone(), online.clone()),
        ExplicitEvaluator::with_nearest_region(sol.clone(), Some(online), 5.0e-4),
    ];

    for eval in &evaluators {
        // 1. Reference single-point `evaluate`.
        let refs: Vec<_> = (0..n_queries)
            .map(|q| eval.evaluate(&thetas[q * 2..(q + 1) * 2]))
            .collect();

        // 2. Zero-alloc `evaluate_into` with warmed workspace (verify zero capacity growth on pass 2).
        let mut ws = OnlineWorkspace::default();
        let mut z_buf = vec![0.0f64; n];
        for q in 0..n_queries {
            let out = eval.evaluate_into(&thetas[q * 2..(q + 1) * 2], &mut z_buf, &mut ws);
            assert_eq!(out.status, refs[q].status);
            assert_eq!(out.region_idx, refs[q].region_idx);
            assert_eq!(z_buf, refs[q].z);
            let out_obj = if out.objective.is_finite() {
                Some(out.objective)
            } else {
                None
            };
            assert_eq!(out_obj, refs[q].objective);
            assert_eq!(out.max_violation, refs[q].max_violation);
        }
        let cap_cands = ws.eval_candidates.capacity();
        let cap_trial = ws.eval_trial_z.capacity();
        for q in 0..n_queries {
            z_buf.fill(777.0);
            let out = eval.evaluate_into(&thetas[q * 2..(q + 1) * 2], &mut z_buf, &mut ws);
            assert_eq!(out.status, refs[q].status);
            assert_eq!(out.region_idx, refs[q].region_idx);
            assert_eq!(z_buf, refs[q].z);
        }
        assert_eq!(ws.eval_candidates.capacity(), cap_cands);
        assert_eq!(ws.eval_trial_z.capacity(), cap_trial);

        // 3. `evaluate_batch` and `evaluate_batch_into` (both with `Some` and `None` out_regions).
        let batch = eval.evaluate_batch(&thetas);
        let mut z_no_reg = vec![999.0f64; n_queries * n];
        let mut st_no_reg = vec![EvalStatus::NumericalError; n_queries];
        eval.evaluate_batch_into(&thetas, &mut z_no_reg, &mut st_no_reg, None, &mut ws);

        // 4. `evaluate_batch_parallel` (1T, 4T, and auto=0T) + small-batch (< 64) 1T fast path.
        let par_1 = eval.evaluate_batch_parallel(&thetas, 1);
        let par_4 = eval.evaluate_batch_parallel(&thetas, 4);
        let par_auto = eval.evaluate_batch_parallel(&thetas, 0);

        for q in 0..n_queries {
            let exp_reg = refs[q].region_idx.map_or(REGION_NONE, |r| r as u32);
            let exp_z = &refs[q].z[..];

            assert_eq!(
                batch.status[q],
                refs[q].status,
                "policy={:?} q={q} batch status mismatch",
                eval.fallback_policy()
            );
            assert_eq!(
                batch.regions[q],
                exp_reg,
                "policy={:?} q={q} batch region mismatch",
                eval.fallback_policy()
            );
            assert_eq!(&batch.z[q * n..(q + 1) * n], exp_z);

            assert_eq!(st_no_reg[q], refs[q].status);
            assert_eq!(&z_no_reg[q * n..(q + 1) * n], exp_z);

            for (label, par) in [("1T", &par_1), ("4T", &par_4), ("auto", &par_auto)] {
                assert_eq!(
                    par.status[q],
                    refs[q].status,
                    "policy={:?} {label} q={q} status mismatch",
                    eval.fallback_policy()
                );
                assert_eq!(
                    par.regions[q],
                    exp_reg,
                    "policy={:?} {label} q={q} region mismatch",
                    eval.fallback_policy()
                );
                assert_eq!(&par.z[q * n..(q + 1) * n], exp_z);
            }
        }

        // Small batch (< 64) and empty batch sanity check.
        let small = eval.evaluate_batch_parallel(&thetas[..17 * 2], 4);
        for q in 0..17 {
            assert_eq!(small.status[q], refs[q].status);
            assert_eq!(&small.z[q * n..(q + 1) * n], &refs[q].z[..]);
        }
        let empty = eval.evaluate_batch_parallel(&[], 4);
        assert!(empty.z.is_empty() && empty.status.is_empty() && empty.regions.is_empty());
    }

    // 5. Verify `set_tolerance` refreshes `bvh_lo_pad` / `leaf_aabb_lo_soa` consistently.
    let mut eval_tol = ExplicitEvaluator::new(sol);
    let edge_pt = [1.5 + 2.0e-5, 0.25];
    eval_tol.set_tolerance(1.0e-3);
    assert_eq!(eval_tol.evaluate(&edge_pt).status, EvalStatus::HitExplicit);
    eval_tol.set_tolerance(1.0e-9);
    assert_eq!(eval_tol.evaluate(&edge_pt).status, EvalStatus::OutOfDomain);
}

#[test]
fn test_evaluator_simd_scalar_dual_path_equivalence_and_nan_fail_closed() {
    let active_tier = CpuTier::active();
    let scalar_tier = CpuTier::Scalar;

    // 1. Direct kernel dual-path verification: `region_max_violation_soa` (varying n_hs, degenerate inv_norm=0, NaN).
    for &p in &[1usize, 3, 4, 5, 9] {
        let theta: Vec<f64> = (0..p).map(|j| 0.25 * (j as f64) - 0.5).collect();
        for &n_hs in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9] {
            let n_blocks = n_hs.div_ceil(4);
            let mut a_orig = vec![0.0f64; n_hs * p];
            let mut b_orig = vec![0.0f64; n_hs];
            let mut inv_orig = vec![0.0f64; n_hs];
            let mut soa_a = vec![0.0f64; n_blocks * p * 4];
            let mut soa_b = vec![0.0f64; n_blocks * 4];
            let mut soa_inv = vec![0.0f64; n_blocks * 4];
            for h in 0..n_hs {
                let blk = h / 4;
                let lane = h % 4;
                let mut n2 = 0.0f64;
                for j in 0..p {
                    let v = if h == n_hs.saturating_sub(1) && n_hs >= 5 {
                        0.0 // exercise degenerate zero-norm row
                    } else {
                        ((h + 1) as f64) * 0.17 - ((j + 1) as f64) * 0.13
                    };
                    a_orig[h * p + j] = v;
                    soa_a[blk * p * 4 + j * 4 + lane] = v;
                    n2 += v * v;
                }
                let inv = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 0.0 };
                let b = 0.5 + 0.1 * (h as f64);
                b_orig[h] = b;
                inv_orig[h] = inv;
                soa_b[blk * 4 + lane] = b;
                soa_inv[blk * 4 + lane] = inv;
            }
            for prec in [
                EvalPrecision::Fast53,
                EvalPrecision::AdaptiveEft106,
                EvalPrecision::ExactEft106,
            ] {
                for &cutoff in &[-1.0e-7_f64, 0.0, 1.0e-7, 10.0] {
                    let v_act = evaluator_simd::region_max_violation_soa(
                        &soa_a,
                        &soa_b,
                        &soa_inv,
                        &a_orig,
                        &b_orig,
                        &inv_orig,
                        n_hs,
                        &theta,
                        cutoff,
                        prec,
                        active_tier,
                    );
                    let v_sca = evaluator_simd::region_max_violation_soa(
                        &soa_a,
                        &soa_b,
                        &soa_inv,
                        &a_orig,
                        &b_orig,
                        &inv_orig,
                        n_hs,
                        &theta,
                        cutoff,
                        prec,
                        scalar_tier,
                    );
                    assert_eq!(v_act <= cutoff, v_sca <= cutoff);
                    if v_act <= cutoff && v_sca <= cutoff {
                        assert!(
                            (v_act - v_sca).abs() <= 1.0e-14,
                            "p={p} n_hs={n_hs} prec={prec:?} v_act={v_act} v_sca={v_sca}"
                        );
                    }
                }
            }
            if n_hs > 0 {
                let theta_nan = vec![f64::NAN; p];
                let v_nan_act = evaluator_simd::region_max_violation_soa(
                    &soa_a,
                    &soa_b,
                    &soa_inv,
                    &a_orig,
                    &b_orig,
                    &inv_orig,
                    n_hs,
                    &theta_nan,
                    1.0e-7,
                    EvalPrecision::AdaptiveEft106,
                    active_tier,
                );
                let v_nan_sca = evaluator_simd::region_max_violation_soa(
                    &soa_a,
                    &soa_b,
                    &soa_inv,
                    &a_orig,
                    &b_orig,
                    &inv_orig,
                    n_hs,
                    &theta_nan,
                    1.0e-7,
                    EvalPrecision::AdaptiveEft106,
                    scalar_tier,
                );
                assert!(v_nan_act > 1.0e-7 && v_nan_act.is_infinite());
                assert!(v_nan_sca > 1.0e-7 && v_nan_sca.is_infinite());
            }
        }
    }

    // 3. Direct kernel dual-path verification: `eval_primal_law_simd`.
    for &p in &[1usize, 2, 3, 4, 5, 8, 11] {
        let n = 5usize;
        let f_z: Vec<f64> = (0..n * p).map(|k| ((k % 7) as f64 - 3.0) * 0.37).collect();
        let g_z: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 0.5).collect();
        let theta: Vec<f64> = (0..p).map(|j| 0.4 * (j as f64) - 1.1).collect();
        for prec in [
            EvalPrecision::Fast53,
            EvalPrecision::AdaptiveEft106,
            EvalPrecision::ExactEft106,
        ] {
            let mut z_act = vec![0.0f64; n];
            let mut z_sca = vec![0.0f64; n];
            evaluator_simd::eval_primal_law_simd(
                &f_z,
                &g_z,
                &theta,
                n,
                p,
                &mut z_act,
                prec,
                active_tier,
            );
            evaluator_simd::eval_primal_law_simd(
                &f_z,
                &g_z,
                &theta,
                n,
                p,
                &mut z_sca,
                prec,
                scalar_tier,
            );
            for i in 0..n {
                if prec == EvalPrecision::ExactEft106 {
                    assert_eq!(z_act[i], z_sca[i]);
                } else {
                    assert!(
                        (z_act[i] - z_sca[i]).abs() <= 1.0e-13,
                        "p={p} i={i} prec={prec:?}: act={} sca={}",
                        z_act[i],
                        z_sca[i]
                    );
                }
            }
        }
    }

    // 4. End-to-end dual-path equivalence (`active` vs `Scalar`) over all 192 queries.
    let (raw, sol) = make_15_region_grid_solution_and_raw();
    let online = OnlineSolver::from_raw(&raw).unwrap();
    let thetas = make_mixed_2d_query_batch();
    let n_queries = thetas.len() / 2;
    let n = sol.n;

    for prec in [EvalPrecision::AdaptiveEft106, EvalPrecision::ExactEft106] {
        let eval = ExplicitEvaluator::with_online_fallback(sol.clone(), online.clone())
            .with_precision(prec);
        let mut ws_a = OnlineWorkspace::default();
        let mut ws_s = OnlineWorkspace::default();
        let mut z_a = vec![0.0f64; n_queries * n];
        let mut z_s = vec![0.0f64; n_queries * n];
        let mut st_a = vec![EvalStatus::OutOfDomain; n_queries];
        let mut st_s = vec![EvalStatus::OutOfDomain; n_queries];
        let mut reg_a = vec![REGION_NONE; n_queries];
        let mut reg_s = vec![REGION_NONE; n_queries];

        eval.evaluate_batch_into_with_tier(
            &thetas,
            &mut z_a,
            &mut st_a,
            Some(&mut reg_a),
            &mut ws_a,
            active_tier,
        );
        eval.evaluate_batch_into_with_tier(
            &thetas,
            &mut z_s,
            &mut st_s,
            Some(&mut reg_s),
            &mut ws_s,
            scalar_tier,
        );

        assert_eq!(st_a, st_s, "dual-path status mismatch under {prec:?}");
        assert_eq!(reg_a, reg_s, "dual-path region mismatch under {prec:?}");
        for i in 0..z_a.len() {
            assert!(
                (z_a[i] - z_s[i]).abs() <= 1.0e-13,
                "dual-path z[{i}] mismatch under {prec:?}: act={} sca={}",
                z_a[i],
                z_s[i]
            );
        }
    }

    // 5. NaN / +Inf / -Inf fail-closed verification across all policies and single/batch/parallel APIs.
    let nan_evals = [
        ExplicitEvaluator::new(sol.clone()),
        ExplicitEvaluator::with_online_fallback(sol.clone(), online.clone()),
        ExplicitEvaluator::with_nearest_region(sol, Some(online), 1.0e-3),
    ];
    let bad_pts: &[[f64; 2]] = &[
        [f64::NAN, 0.0],
        [0.0, f64::NAN],
        [f64::NAN, f64::NAN],
        [f64::INFINITY, 0.0],
        [0.0, f64::NEG_INFINITY],
    ];
    for eval in &nan_evals {
        let mut ws = OnlineWorkspace::default();
        for pt in bad_pts {
            let res = eval.evaluate(pt);
            assert_eq!(res.status, EvalStatus::OutOfDomain);
            assert_eq!(res.region_idx, None);
            assert_eq!(res.z, vec![0.0, 0.0]);
            assert!(res.max_violation.is_infinite());

            let mut out_z = [999.0f64; 2];
            let out = eval.evaluate_into(pt, &mut out_z, &mut ws);
            assert_eq!(out.status, EvalStatus::OutOfDomain);
            assert_eq!(out.region_idx, None);
            assert_eq!(out_z, [0.0, 0.0]);
            assert!(out.max_violation.is_infinite());
        }

        // Mix valid hits right before and after NaN/Inf queries (so `last_r` is primed!) in a >= 64 batch.
        let mut mixed = Vec::with_capacity(80 * 2);
        for i in 0..80usize {
            if i % 16 == 5 {
                mixed.extend_from_slice(&bad_pts[(i / 16) % bad_pts.len()]);
            } else {
                mixed.extend_from_slice(&[-0.3, -0.3]);
            }
        }
        let b1 = eval.evaluate_batch(&mixed);
        let b4 = eval.evaluate_batch_parallel(&mixed, 4);
        assert_eq!(b1, b4);
        for i in 0..80usize {
            if i % 16 == 5 {
                assert_eq!(b1.status[i], EvalStatus::OutOfDomain);
                assert_eq!(b1.regions[i], REGION_NONE);
                assert_eq!(&b1.z[i * 2..(i + 1) * 2], &[0.0, 0.0]);
            } else {
                assert_eq!(b1.status[i], EvalStatus::HitExplicit);
                assert_ne!(b1.regions[i], REGION_NONE);
            }
        }
    }
}

#[test]
fn test_evaluator_overlap_batch_and_parallel_equivalence() {
    // Reuse overlapping R0 = [-1, 0.2]^2 (z = theta, optimal) and R1 = [0, 0.5]^2 (z = 0, suboptimal).
    let raw = make_2d_strict_convex_qp();
    let online = OnlineSolver::from_raw(&raw).unwrap();
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R0: [-1.0, 0.2]^2
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R1: [0.0, 0.5]^2
        ],
        b_reg: vec![0.2, 1.0, 0.2, 1.0, 0.5, 0.0, 0.5, 0.0],
        cheb_centers: vec![-0.4, -0.4, 0.25, 0.25],
        cheb_radii_norm: vec![0.3, 0.125],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![
            1.0, 0.0, 0.0, 1.0, // R0: z = theta
            0.0, 0.0, 0.0, 0.0, // R1: z = 0 (suboptimal)
        ],
        g_z: vec![0.0, 0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // 1. Overlapping regions must be marked non-isolated; disjoint 15-region grid stays isolated.
    let mut eval_fb = ExplicitEvaluator::with_online_fallback(sol.clone(), online);
    let eval_only = ExplicitEvaluator::new(sol);
    assert_eq!(eval_fb.region_isolated(), &[false, false]);
    assert_eq!(eval_only.region_isolated(), &[false, false]);

    let (_raw_grid, sol_grid) = make_15_region_grid_solution_and_raw();
    let eval_grid = ExplicitEvaluator::new(sol_grid);
    assert!(
        eval_grid.region_isolated().iter().all(|&iso| iso),
        "regular disjoint partition must keep trajectory fast path enabled"
    );

    // 2. Minimal 2-point counterexample: [0.35, 0.35] primes R1, then [0.1, 0.1] lies in int(R1) cap R0.
    let pair = [0.35_f64, 0.35, 0.1, 0.1];
    // 3. 128-point mixed batch crossing R1 -> overlap -> R0 -> fallback -> OOD to exercise 1T vs 4T.
    let pattern: &[[f64; 2]] = &[
        [0.35, 0.35],
        [0.1, 0.1],
        [0.4, 0.4],
        [0.05, 0.15],
        [-0.5, -0.25],
        [0.19, 0.02],
        [1.8, 0.8],
        [2.5, 0.0],
    ];
    let mut batch_128 = Vec::with_capacity(128 * 2);
    for i in 0..128usize {
        batch_128.extend_from_slice(&pattern[i % pattern.len()]);
    }

    for eval in [&eval_fb, &eval_only] {
        // Check minimal pair against single-point `evaluate`.
        let ref0 = eval.evaluate(&[0.35, 0.35]);
        let ref1 = eval.evaluate(&[0.1, 0.1]);
        assert_eq!(ref0.region_idx, Some(1));
        assert_eq!(ref1.region_idx, Some(0));

        let b_pair = eval.evaluate_batch(&pair);
        assert_eq!(b_pair.status, vec![ref0.status, ref1.status]);
        assert_eq!(b_pair.regions, vec![1u32, 0u32]);
        assert_eq!(&b_pair.z[0..2], &ref0.z[..]);
        assert_eq!(&b_pair.z[2..4], &ref1.z[..]);

        // Check 128-point batch across single-point, `evaluate_batch_into`, 1T, and 4T parallel.
        let mut refs = Vec::with_capacity(128);
        for q in 0..128usize {
            refs.push(eval.evaluate(&batch_128[q * 2..(q + 1) * 2]));
        }

        let mut ws = OnlineWorkspace::default();
        let mut z_seq = vec![0.0f64; 128 * 2];
        let mut st_seq = vec![EvalStatus::OutOfDomain; 128];
        let mut reg_seq = vec![REGION_NONE; 128];
        eval.evaluate_batch_into(
            &batch_128,
            &mut z_seq,
            &mut st_seq,
            Some(&mut reg_seq),
            &mut ws,
        );

        let mut z_p1 = vec![0.0f64; 128 * 2];
        let mut st_p1 = vec![EvalStatus::OutOfDomain; 128];
        let mut reg_p1 = vec![REGION_NONE; 128];
        eval.evaluate_batch_parallel_into(&batch_128, &mut z_p1, &mut st_p1, Some(&mut reg_p1), 1);

        let mut z_p4 = vec![0.0f64; 128 * 2];
        let mut st_p4 = vec![EvalStatus::OutOfDomain; 128];
        let mut reg_p4 = vec![REGION_NONE; 128];
        eval.evaluate_batch_parallel_into(&batch_128, &mut z_p4, &mut st_p4, Some(&mut reg_p4), 4);

        for q in 0..128usize {
            let exp_reg = refs[q].region_idx.map_or(REGION_NONE, |r| r as u32);
            let exp_z = &refs[q].z[..];
            assert_eq!(st_seq[q], refs[q].status, "seq status mismatch q={q}");
            assert_eq!(reg_seq[q], exp_reg, "seq region mismatch q={q}");
            assert_eq!(&z_seq[q * 2..(q + 1) * 2], exp_z, "seq z mismatch q={q}");

            assert_eq!(st_p1[q], refs[q].status, "1T status mismatch q={q}");
            assert_eq!(reg_p1[q], exp_reg, "1T region mismatch q={q}");
            assert_eq!(&z_p1[q * 2..(q + 1) * 2], exp_z, "1T z mismatch q={q}");

            assert_eq!(st_p4[q], refs[q].status, "4T status mismatch q={q}");
            assert_eq!(reg_p4[q], exp_reg, "4T region mismatch q={q}");
            assert_eq!(&z_p4[q * 2..(q + 1) * 2], exp_z, "4T z mismatch q={q}");
        }
    }

    // 4. Verify `set_tolerance` refreshes `region_isolated` and preserves overlap equivalence.
    eval_fb.set_tolerance(1.0e-5);
    assert_eq!(eval_fb.region_isolated(), &[false, false]);
    let b_after = eval_fb.evaluate_batch(&pair);
    assert_eq!(b_after.regions, vec![1u32, 0u32]);
}

#[test]
fn test_evaluator_adaptive_eft106_cutoff_gating_equivalence() {
    let center = 1.0e8_f64;
    let theta = [center; 4];
    let ulp24 = 1.0 / ((1u64 << 24) as f64); // exact 1 ULP for floats in [2^28, 2^29) (includes 3e8 and 4e8)

    // Part A: `theta = [1e8; 4], scale = [1e5; 4]`, default `tol = 1e-7`.
    // Here `diff ~ 0.01732 > diff_band ~ 0.006` (and `0.02449 > 0.008`), so gating only on
    // `|diff| <= diff_band` bypassed EFT around `cutoff = tol`.
    let scale = 1.0e5_f64;
    let diff_a1 = 290590.0 * ulp24;
    let diff_a2 = 410956.0 * ulp24;
    assert!(diff_a1 > 1.0e-11 * 6.0 * center);
    assert!(diff_a2 > 1.0e-11 * 8.0 * center);

    let box_a = vec![
        1.0, 0.0, 0.0, 0.0, //
        -1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, -1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 0.0, -1.0, //
    ];
    let box_b = vec![
        center + scale,
        -(center - scale),
        center + scale,
        -(center - scale),
        center + scale,
        -(center - scale),
        center + scale,
        -(center - scale),
    ];

    // Case A1 (false early-exit / false reject in Fast53 at default tol = 1e-7):
    // `a = [1, 1, 1, -2.5e-16]`, `b = 3e8 - 290590 * 2^-24`.
    let mut a_a1 = box_a.clone();
    a_a1.extend_from_slice(&[1.0, 1.0, 1.0, -2.5e-16]);
    let mut b_a1 = box_b.clone();
    b_a1.push(3.0 * center - diff_a1);
    let sol_a1 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 4,
        min_norm_radius: R_MIN,
        theta_center: vec![center; 4],
        theta_scale: vec![scale; 4],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 9],
        a_reg: a_a1,
        b_reg: b_a1,
        cheb_centers: vec![center; 4],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0; 4],
        g_z: vec![1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // Case A2 (false accept in Fast53 at default tol = 1e-7):
    // `a = [1, 1, 2, 2.5e-16]`, `b = 4e8 - 410956 * 2^-24`.
    let mut a_a2 = box_a;
    a_a2.extend_from_slice(&[1.0, 1.0, 2.0, 2.5e-16]);
    let mut b_a2 = box_b;
    b_a2.push(4.0 * center - diff_a2);
    let sol_a2 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 4,
        min_norm_radius: R_MIN,
        theta_center: vec![center; 4],
        theta_scale: vec![scale; 4],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 9],
        a_reg: a_a2,
        b_reg: b_a2,
        cheb_centers: vec![center; 4],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0; 4],
        g_z: vec![2.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let ea1_fast = ExplicitEvaluator::new(sol_a1.clone()).with_precision(EvalPrecision::Fast53);
    let ea1_adapt = ExplicitEvaluator::new(sol_a1.clone());
    let ea1_exact = ExplicitEvaluator::new(sol_a1).with_precision(EvalPrecision::ExactEft106);

    let ea2_fast = ExplicitEvaluator::new(sol_a2.clone()).with_precision(EvalPrecision::Fast53);
    let ea2_adapt = ExplicitEvaluator::new(sol_a2.clone());
    let ea2_exact = ExplicitEvaluator::new(sol_a2).with_precision(EvalPrecision::ExactEft106);

    for tier in [CpuTier::active(), CpuTier::Scalar] {
        let mut ws = OnlineWorkspace::default();
        let mut z = [0.0f64; 1];

        let o1_fast = ea1_fast.evaluate_into_with_tier(&theta, &mut z, &mut ws, tier);
        let o1_adapt = ea1_adapt.evaluate_into_with_tier(&theta, &mut z, &mut ws, tier);
        let o1_exact = ea1_exact.evaluate_into_with_tier(&theta, &mut z, &mut ws, tier);
        assert_eq!(o1_fast.status, EvalStatus::OutOfDomain);
        assert_eq!(o1_adapt.status, EvalStatus::HitExplicit);
        assert_eq!(o1_exact.status, EvalStatus::HitExplicit);
        assert_eq!(o1_adapt.max_violation, o1_exact.max_violation);

        let o2_fast = ea2_fast.evaluate_into_with_tier(&theta, &mut z, &mut ws, tier);
        let o2_adapt = ea2_adapt.evaluate_into_with_tier(&theta, &mut z, &mut ws, tier);
        let o2_exact = ea2_exact.evaluate_into_with_tier(&theta, &mut z, &mut ws, tier);
        assert_eq!(o2_fast.status, EvalStatus::HitExplicit);
        assert_eq!(o2_adapt.status, EvalStatus::OutOfDomain);
        assert_eq!(o2_exact.status, EvalStatus::OutOfDomain);
    }

    // Case A3: `is_in_parameter_domain` union gating + degenerate `ath` row alignment.
    let raw_dom = MpqpRaw {
        n: 1,
        m: 2,
        p: 4,
        k_th: 1,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![0.0; 4],
        a: vec![1.0, -1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0; 8],
        thmin: vec![center - scale; 4],
        thmax: vec![center + scale; 4],
        ath: vec![1.0, 1.0, 2.0, 2.5e-16],
        bth: vec![4.0 * center - diff_a2],
        eq: vec![],
        meta_json: String::new(),
    };
    let online_dom = OnlineSolver::from_raw(&raw_dom).unwrap();
    let sol_empty = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 4,
        min_norm_radius: R_MIN,
        theta_center: vec![center; 4],
        theta_scale: vec![scale; 4],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![],
        cheb_radii_norm: vec![],
        region_flags: vec![],
        active_offsets: vec![0],
        active_indices: vec![],
        f_z: vec![],
        g_z: vec![],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let edom_fast = ExplicitEvaluator::with_online_fallback(sol_empty.clone(), online_dom.clone())
        .with_precision(EvalPrecision::Fast53);
    let edom_adapt = ExplicitEvaluator::with_online_fallback(sol_empty.clone(), online_dom.clone());
    let edom_exact = ExplicitEvaluator::with_online_fallback(sol_empty.clone(), online_dom)
        .with_precision(EvalPrecision::ExactEft106);
    assert_eq!(
        edom_fast.evaluate(&theta).status,
        EvalStatus::HitOnlineFallback
    );
    assert_eq!(edom_adapt.evaluate(&theta).status, EvalStatus::OutOfDomain);
    assert_eq!(edom_exact.evaluate(&theta).status, EvalStatus::OutOfDomain);

    let mut raw_deg = raw_dom;
    raw_deg.ath = vec![0.0; 4];
    raw_deg.bth = vec![-1.0e-9]; // degenerate row: 0 <= -1e-9 is violated even though 1e-9 < tol = 1e-7
    let online_deg = OnlineSolver::from_raw(&raw_deg).unwrap();
    for prec in [
        EvalPrecision::Fast53,
        EvalPrecision::AdaptiveEft106,
        EvalPrecision::ExactEft106,
    ] {
        let edeg = ExplicitEvaluator::with_online_fallback(sol_empty.clone(), online_deg.clone())
            .with_precision(prec);
        assert_eq!(
            edeg.evaluate(&theta).status,
            EvalStatus::OutOfDomain,
            "degenerate ath row must reject under {prec:?}"
        );
    }

    // Part B: `cutoff = 0.02` (direct `region_max_violation_soa` across active/Scalar tiers).
    let cutoff = 0.02_f64;
    let diff_b1 = 581180.0 * ulp24; // ~0.034641 >> diff_band = 0.006
    let diff_b2 = 821912.0 * ulp24; // ~0.048990 >> diff_band = 0.008
    assert!(diff_b1 > 1.0e-11 * 6.0 * center);
    assert!(diff_b2 > 1.0e-11 * 8.0 * center);

    let cases: [([f64; 4], f64, f64, bool); 2] = [
        // (row, b, inv_nrm, exact_accepts_le_cutoff)
        (
            [1.0, 1.0, 1.0, -2.5e-16],
            3.0 * center - diff_b1,
            1.0 / 3.0_f64.sqrt(),
            true,
        ),
        (
            [1.0, 1.0, 2.0, 2.8e-16],
            4.0 * center - diff_b2,
            1.0 / 6.0_f64.sqrt(),
            false,
        ),
    ];

    for (row, b_val, inv_nrm, exact_accepts) in cases {
        let mut soa_a = vec![0.0f64; 4 * 4];
        for j in 0..4 {
            soa_a[j * 4] = row[j];
        }
        let soa_b = [b_val, 0.0, 0.0, 0.0];
        let soa_inv = [inv_nrm, 0.0, 0.0, 0.0];
        let b_orig = [b_val];
        let inv_orig = [inv_nrm];

        for tier in [CpuTier::active(), CpuTier::Scalar] {
            let v_fast = evaluator_simd::region_max_violation_soa(
                &soa_a,
                &soa_b,
                &soa_inv,
                &row,
                &b_orig,
                &inv_orig,
                1,
                &theta,
                cutoff,
                EvalPrecision::Fast53,
                tier,
            );
            let v_adapt = evaluator_simd::region_max_violation_soa(
                &soa_a,
                &soa_b,
                &soa_inv,
                &row,
                &b_orig,
                &inv_orig,
                1,
                &theta,
                cutoff,
                EvalPrecision::AdaptiveEft106,
                tier,
            );
            let v_exact = evaluator_simd::region_max_violation_soa(
                &soa_a,
                &soa_b,
                &soa_inv,
                &row,
                &b_orig,
                &inv_orig,
                1,
                &theta,
                cutoff,
                EvalPrecision::ExactEft106,
                tier,
            );

            assert_eq!(
                v_fast <= cutoff,
                !exact_accepts,
                "tier={tier}: Fast53 counterexample must disagree with ExactEft106 at cutoff=0.02"
            );
            assert_eq!(v_adapt <= cutoff, exact_accepts);
            assert_eq!(v_exact <= cutoff, exact_accepts);
            assert_eq!(v_adapt, v_exact);
        }
    }
}

#[test]
fn test_evaluator_thread_clamp_wedge_aabb_tiebreak_and_nan_rhs() {
    // 1. Thread count clamp: `threads = 512` must clamp cleanly to `[1, 64]` without panic and match single-thread.
    let (_raw_grid, sol_grid) = make_15_region_grid_solution_and_raw();
    let eval_grid = ExplicitEvaluator::new(sol_grid);
    let base_batch = make_mixed_2d_query_batch();
    let mut big_batch = Vec::with_capacity(base_batch.len() * 11);
    for _ in 0..11 {
        big_batch.extend_from_slice(&base_batch);
    }
    let res_seq = eval_grid.evaluate_batch(&big_batch);
    let res_512 = eval_grid.evaluate_batch_parallel(&big_batch, 512);
    assert_eq!(res_512, res_seq);

    // 2. Acute wedge `h1: -0.01*x + y <= 0, h2: -y <= 0` must NOT be falsely rejected by
    //    BVH/Leaf AABB at `(-50*tol, -0.5*tol)`, and sanitized `scale_eff` must protect `dom_lo/hi`.
    let sol_wedge = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 3],
        a_reg: vec![
            -0.01, 1.0, // h1: -0.01*x + y <= 0
            0.0, -1.0, // h2: -y <= 0
            1.0, 0.0, // h3: x <= 1.0
        ],
        b_reg: vec![0.0, 0.0, 1.0],
        cheb_centers: vec![0.5, 0.0025],
        cheb_radii_norm: vec![0.0025],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let mut eval_wedge = ExplicitEvaluator::new(sol_wedge);
    let tol_default = 1.0e-7_f64;
    let r_w1 = eval_wedge.evaluate(&[-50.0 * tol_default, -0.5 * tol_default]);
    assert_eq!(
        r_w1.status,
        EvalStatus::HitExplicit,
        "acute wedge point (-50*tol, -0.5*tol) must not be falsely rejected by AABB"
    );
    assert_eq!(r_w1.region_idx, Some(0));
    assert!(r_w1.max_violation <= tol_default);

    eval_wedge.set_tolerance(1.0e-5);
    let r_w2 = eval_wedge.evaluate(&[-50.0 * 1.0e-5, -0.5 * 1.0e-5]);
    assert_eq!(r_w2.status, EvalStatus::HitExplicit);
    assert_eq!(r_w2.region_idx, Some(0));
    let r_w_out = eval_wedge.evaluate(&[-300.0 * 1.0e-5, -0.5 * 1.0e-5]);
    assert_eq!(r_w_out.status, EvalStatus::OutOfDomain);

    // Sanitized `theta_scale` (0.0 / NaN) must fall back to `scale_eff = 1.0` for `dom_lo/hi`.
    let sol_bad_scale = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![0.0, f64::NAN],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![0.5, 0.5, 0.5, 0.5],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let eval_bad_scale = ExplicitEvaluator::new(sol_bad_scale);
    assert_eq!(
        eval_bad_scale.evaluate(&[0.2, -0.2]).status,
        EvalStatus::HitExplicit
    );

    // 3. Overlap tie-breaking must prefer finite objective over `None` (NaN law) in either
    //    region order and never leave a stale finite `best_obj` when switching to a `None` region.
    let raw = make_2d_strict_convex_qp();
    let online = OnlineSolver::from_raw(&raw).unwrap();
    for swap_order in [false, true] {
        // One region is narrower [-0.2, 0.2]^2 with valid optimal law z = theta (obj = -0.02 at [0.1, 0.1]);
        // the other is wider [-1.0, 1.0]^2 (strictly smaller violation at [0.1, 0.1]) but has NaN law -> obj = None.
        let (b_reg, f_z, g_z, expected_idx) = if !swap_order {
            (
                vec![0.2, 0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0],
                vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, f64::NAN, 0.0],
                0usize,
            )
        } else {
            (
                vec![1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2],
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                vec![f64::NAN, 0.0, 0.0, 0.0],
                1usize,
            )
        };
        let sol_tie = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 5,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.0, 2.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 4, 8],
            a_reg: vec![
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, //
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, //
            ],
            b_reg,
            cheb_centers: vec![0.0, 0.0, 0.0, 0.0],
            cheb_radii_norm: vec![0.1, 0.5],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: vec![],
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let eval_tie = ExplicitEvaluator::with_online_fallback(sol_tie, online.clone());
        let res = eval_tie.evaluate(&[0.1, 0.1]);
        assert_eq!(res.status, EvalStatus::HitExplicit);
        assert_eq!(
            res.region_idx,
            Some(expected_idx),
            "finite-objective region must beat None-objective region (swap_order={swap_order})"
        );
        assert!(res.z.iter().all(|v| v.is_finite()));
        let obj = res.objective.expect("expected finite objective");
        assert!((obj + 0.02).abs() <= 1.0e-12);
    }

    // Also verify switching between two `None`-objective overlapping regions leaves `objective == None`.
    let sol_both_none = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R0: [-0.2, 0.2]^2
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R1: [-1.0, 1.0]^2 (deeper interior)
        ],
        b_reg: vec![0.2, 0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0],
        cheb_centers: vec![0.0, 0.0, 0.0, 0.0],
        cheb_radii_norm: vec![0.1, 0.5],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5],
        g_z: vec![0.0, 0.0, 0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let eval_both_none = ExplicitEvaluator::new(sol_both_none);
    let r_none = eval_both_none.evaluate(&[0.1, 0.1]);
    assert_eq!(r_none.status, EvalStatus::HitExplicit);
    assert_eq!(r_none.region_idx, Some(1));
    assert_eq!(r_none.objective, None);

    // 4. Non-finite RHS handling: `eft_halfspace_violation` and `ExplicitEvaluator` must fail closed on `b = NaN` / `-inf`.
    assert_eq!(
        evaluator_simd::eft_halfspace_violation(&[1.0, 0.0], f64::NAN, 1.0, &[0.0, 0.0]),
        f64::INFINITY
    );
    assert_eq!(
        evaluator_simd::eft_halfspace_violation(
            &[1.0, 0.0],
            f64::NAN,
            1.0,
            &[f64::NEG_INFINITY, 0.0],
        ),
        f64::INFINITY
    );
    assert_eq!(
        evaluator_simd::eft_halfspace_violation(&[1.0, 0.0], f64::NEG_INFINITY, 1.0, &[0.0, 0.0]),
        f64::INFINITY
    );
    assert_eq!(
        evaluator_simd::eft_halfspace_violation(
            &[1.0, 0.0],
            f64::NEG_INFINITY,
            1.0,
            &[f64::NEG_INFINITY, 0.0],
        ),
        f64::INFINITY
    );
    assert_eq!(
        evaluator_simd::eft_halfspace_violation(&[1.0, 0.0], f64::NAN, 0.0, &[0.0, 0.0]),
        f64::INFINITY
    );

    let sol_b_nan = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![f64::NAN, 1.0, 1.0, 1.0],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0, 0.0],
        g_z: vec![1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    for prec in [
        EvalPrecision::Fast53,
        EvalPrecision::AdaptiveEft106,
        EvalPrecision::ExactEft106,
    ] {
        let eb = ExplicitEvaluator::new(sol_b_nan.clone()).with_precision(prec);
        for tier in [CpuTier::active(), CpuTier::Scalar] {
            let mut ws = OnlineWorkspace::default();
            let mut z = [0.0f64; 1];
            let out = eb.evaluate_into_with_tier(&[0.0, 0.0], &mut z, &mut ws, tier);
            assert_eq!(
                out.status,
                EvalStatus::OutOfDomain,
                "b=NaN must fail closed under prec={prec:?}, tier={tier}"
            );
        }
    }
}

#[test]
fn test_no_laws_and_malformed_csr_rejected_without_panic() {
    use crate::{ExactSearchIndex, IndexBuildConfig, IndexMode};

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
    let good_sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![2.0],
        n_regions: 3,
        region_halfspace_offsets: vec![0, 2, 4, 6],
        a_reg: vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        b_reg: vec![2.0, -1.0, 1.0, 1.0, -1.0, 2.0],
        cheb_centers: vec![-1.5, 0.0, 1.5],
        cheb_radii_norm: vec![0.25, 0.5, 0.25],
        region_flags: vec![0, 0, 0],
        active_offsets: vec![0, 1, 1, 2],
        active_indices: vec![1, 0],
        f_z: vec![0.0, 0.5, 0.0],
        g_z: vec![-0.5, 0.0, 0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let mut sol_no_laws = good_sol.clone();
    sol_no_laws.f_z.clear();
    sol_no_laws.g_z.clear();
    assert!(sol_no_laws.n_regions > 0 && !sol_no_laws.has_primal_laws());

    // 1. ExplicitEvaluator::try_* must reject lawless non-empty solutions without panicking.
    assert!(ExplicitEvaluator::try_new(sol_no_laws.clone()).is_err());
    assert!(ExplicitEvaluator::try_from_table(sol_no_laws.clone(), None).is_err());
    let online = OnlineSolver::from_raw(&raw).unwrap();
    assert!(ExplicitEvaluator::try_with_online_fallback(sol_no_laws.clone(), online).is_err());

    // 2. ExactSearchIndex::build must reject lawless solutions when raw MpqpRaw is absent,
    //    but accept them when a strictly convex MpqpRaw is provided (active-set certification).
    let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    assert!(ExactSearchIndex::build(&sol_no_laws, None, &cfg).is_err());
    let idx_with_raw = ExactSearchIndex::build(&sol_no_laws, Some(&raw), &cfg)
        .expect("lawless solution with strictly convex raw problem must build");
    let mut ws = idx_with_raw.make_workspace();
    let mut z = [99.0f64; 1];
    let hit = idx_with_raw.eval_into(&[0.0], &mut z, &mut ws);
    assert!(hit.region_idx.is_some());
    assert!(z[0].abs() <= 1e-12);

    // 3. Miss / out-of-domain MUST zero z_out on both Scalar and active tiers (single & batch).
    for tier in [CpuTier::active(), CpuTier::Scalar] {
        let mut z_miss = [42.0f64; 1];
        let miss = idx_with_raw.eval_into_with_tier(&[10.0], &mut z_miss, &mut ws, tier);
        assert!(miss.region_idx.is_none());
        assert_eq!(z_miss[0], 0.0, "Miss must zero z_out on tier={tier}");

        let mut z_batch = [77.0f64; 2];
        let mut regs = [0u32; 2];
        idx_with_raw.eval_batch_amac_with_tier(&[0.0, 10.0], &mut z_batch, Some(&mut regs), tier);
        assert_ne!(regs[0], u32::MAX);
        assert_eq!(regs[1], u32::MAX);
        assert_eq!(z_batch[1], 0.0, "Batch miss must zero z_out on tier={tier}");
    }

    // 4. Malformed CSR offsets (non-monotonic or bad tail) must return Err, never panic.
    let mut bad_hs = good_sol.clone();
    bad_hs.region_halfspace_offsets[1] = 100;
    assert!(ExplicitEvaluator::try_new(bad_hs).is_err());

    let mut bad_act = good_sol.clone();
    bad_act.active_offsets[1] = 999;
    assert!(ExplicitEvaluator::try_new(bad_act).is_err());

    // 5. Negative / NaN tolerance rejected cleanly via try_with_config.
    assert!(ExplicitEvaluator::try_with_config(
        good_sol.clone(),
        FallbackPolicy::ExplicitOnly,
        None,
        -1.0,
        0.0,
        IndexBuildConfig::default(),
    )
    .is_err());
    assert!(ExplicitEvaluator::try_with_nearest_region(good_sol, None, f64::NAN).is_err());
}

#[test]
fn test_pure_mplp_online_solver_honors_deadline() {
    // Pure mpLP: min -theta * z s.t. -1 <= z <= 1.
    let raw_lp = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        n_eq: 0,
        k_th: 0,
        flags: 0,
        h: vec![0.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-2.0],
        thmax: vec![2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw_lp).expect("LP online solver");
    let mut ws = OnlineWorkspace::new(raw_lp.n, raw_lp.m);

    // Without deadline -> Optimal z* = 1.0 at theta = 1.0.
    let ok = solver.solve_at_into(&[1.0], &mut ws);
    assert_eq!(ok.status, OnlineStatus::Optimal);
    assert!((ok.z[0] - 1.0).abs() <= 1e-12);

    // With already-expired deadline -> aborts cleanly instead of solving.
    ws.set_deadline(Some(std::time::Instant::now()));
    let expired = solver.solve_at_into(&[1.0], &mut ws);
    assert_eq!(expired.status, OnlineStatus::NumericalError);
    assert_eq!(expired.iterations, 0);
}

#[test]
fn test_primal_degenerate_active_set_k_gt_n_red_certified_on_cpu() {
    use crate::{ExactSearchIndex, IndexBuildConfig, IndexMode};
    // Primal-degenerate 2D QP (n = 2, n_red = 2) with 3 active constraints meeting at z* = (1, 1):
    //   c0: z0 <= 1, c1: z1 <= 1, c2: z0 + z1 <= 2, c3: -z0 <= 2, c4: -z1 <= 2.
    // For theta in [1.1, 2.0]^2, z*(theta) = (1, 1) with active set {0, 1, 2} (k = 3 > n_red = 2).
    let raw = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        n_eq: 0,
        k_th: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![
            1.0, 0.0, // c0
            0.0, 1.0, // c1
            1.0, 1.0, // c2 (primal-degenerate at (1, 1))
            -1.0, 0.0, // c3
            0.0, -1.0, // c4
        ],
        b: vec![1.0, 1.0, 2.0, 2.0, 2.0],
        b_th: vec![0.0; 10],
        thmin: vec![1.1, 1.1],
        thmax: vec![2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![1.55, 1.55],
        theta_scale: vec![0.45, 0.45],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        b_reg: vec![-1.1, 2.0, -1.1, 2.0],
        cheb_centers: vec![1.55, 1.55],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 3],
        active_indices: vec![0, 1, 2],
        f_z: vec![0.0, 0.0, 0.0, 0.0],
        g_z: vec![1.0, 1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    cfg.hot_k = Some(0); // force exact active-set QP certification (no hot law shortcut)
    cfg.threads = 1;
    let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build degen index");
    let online = OnlineSolver::from_raw(&raw).expect("online solver");
    let mut online_ws = OnlineWorkspace::new(raw.n, raw.m);
    let mut idx_ws = idx.make_workspace();

    for th in [[1.2, 1.8], [1.9, 1.2], [1.5, 1.5], [1.99, 1.99]] {
        let on_res = online.solve_at_into(&th, &mut online_ws);
        assert_eq!(on_res.status, OnlineStatus::Optimal);
        for tier in [CpuTier::active(), CpuTier::Scalar] {
            let mut z = [0.0f64; 2];
            let res = idx.eval_into_with_tier(&th, &mut z, &mut idx_ws, tier);
            assert_eq!(
                res.region_idx,
                Some(0),
                "CPU ExactSearchIndex missed primal-degenerate k>n_red at th={th:?} on tier={tier}"
            );
            assert!((z[0] - on_res.z[0]).abs() <= 1e-11);
            assert!((z[1] - on_res.z[1]).abs() <= 1e-11);
        }
    }
}

#[test]
fn test_online_solver_nonfinite_and_extreme_magnitude_inputs() {
    let mk = |n, m, h, f, f_th, a, b, b_th, eq: Vec<u32>| MpqpRaw {
        n,
        m,
        p: 1,
        k_th: 0,
        n_eq: eq.len(),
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
        eq,
        meta_json: String::new(),
    };
    let suite: Vec<(&str, MpqpRaw)> = vec![
        (
            "sc_qp",
            mk(
                1,
                2,
                vec![2.0],
                vec![0.0],
                vec![-1.0],
                vec![1.0, -1.0],
                vec![1.0, 1.0],
                vec![0.0, 0.0],
                vec![],
            ),
        ),
        (
            "sc_qp_unconstrained",
            mk(
                1,
                0,
                vec![2.0],
                vec![0.0],
                vec![-1.0],
                vec![],
                vec![],
                vec![],
                vec![],
            ),
        ),
        (
            "sc_qp_full_eq",
            mk(
                1,
                1,
                vec![2.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![0.0],
                vec![1.0],
                vec![0],
            ),
        ),
        (
            "psd_qp",
            mk(
                2,
                2,
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0],
                vec![-1.0, -1.0],
                vec![0.0, 1.0, 0.0, -1.0],
                vec![1.0, 1.0],
                vec![0.0, 0.0],
                vec![],
            ),
        ),
        (
            "psd_qp_unconstrained",
            mk(
                2,
                0,
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0],
                vec![-1.0, 0.0],
                vec![],
                vec![],
                vec![],
                vec![],
            ),
        ),
        (
            "mplp",
            mk(
                1,
                2,
                vec![0.0],
                vec![0.0],
                vec![-1.0],
                vec![1.0, -1.0],
                vec![1.0, 1.0],
                vec![0.0, 0.0],
                vec![],
            ),
        ),
        (
            "mplp_unconstrained",
            mk(
                1,
                0,
                vec![0.0],
                vec![0.0],
                vec![-1.0],
                vec![],
                vec![],
                vec![],
                vec![],
            ),
        ),
        (
            "mplp_full_eq",
            mk(
                1,
                1,
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![0.0],
                vec![1.0],
                vec![0],
            ),
        ),
    ];

    for (name, raw) in &suite {
        let solver = OnlineSolver::from_raw(raw).expect("build online solver");
        let mut ws = OnlineWorkspace::new(raw.n, raw.m);
        for &th in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e308, -1e308] {
            let sol = solver.solve_at(&[th]);
            assert_ne!(
                sol.status,
                OnlineStatus::Optimal,
                "{name}: solve_at({th:e}) must never return Optimal"
            );
            let (st, _, _, _) = solver.solve_at_warm_noalloc(&[th], None, &mut ws);
            assert_ne!(
                st,
                OnlineStatus::Optimal,
                "{name}: solve_at_warm_noalloc({th:e}) must never return Optimal"
            );
            assert!(ws.z.iter().all(|&v| v == 0.0));
        }
    }
}

#[test]
fn test_evaluator_try_build_validates_status_dimensions_and_empty_tables() {
    let raw = make_2d_strict_convex_qp();
    let online_2d = OnlineSolver::from_raw(&raw).expect("2d online solver");
    let sol_valid = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![0.5, 0.5, 0.5, 0.5],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![0.25],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // 1. Non-evaluable SolveStatus variants must return Err cleanly.
    for bad_st in [
        SolveStatus::Infeasible,
        SolveStatus::EmptyParameterDomain,
        SolveStatus::NonConvex,
        SolveStatus::Unbounded,
        SolveStatus::InvalidInput,
        SolveStatus::NumericalError {
            reason: "synthetic".to_string(),
        },
    ] {
        let mut bad_sol = sol_valid.clone();
        bad_sol.status = bad_st.clone();
        assert!(
            ExplicitEvaluator::try_new(bad_sol).is_err(),
            "try_new must reject status {bad_st}"
        );
    }

    // 2. Dimension mismatch between ExplicitSolution and OnlineSolver must return Err (no panic on evaluate).
    let raw_1d = MpqpRaw {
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
        b: vec![1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let online_1d = OnlineSolver::from_raw(&raw_1d).expect("1d online solver");
    assert!(ExplicitEvaluator::try_with_online_fallback(sol_valid.clone(), online_1d).is_err());

    // 3. Zero dimensions, mismatched parameter vector lengths, and non-finite theta_center return Err cleanly.
    let mut bad_dim = sol_valid.clone();
    bad_dim.n = 0;
    assert!(ExplicitEvaluator::try_new(bad_dim).is_err());

    let mut bad_p = sol_valid.clone();
    bad_p.p = 0;
    assert!(ExplicitEvaluator::try_new(bad_p).is_err());

    let mut bad_len = sol_valid.clone();
    bad_len.theta_center.pop();
    assert!(ExplicitEvaluator::try_new(bad_len).is_err());

    let mut bad_center = sol_valid.clone();
    bad_center.theta_center[0] = f64::NAN;
    assert!(ExplicitEvaluator::try_new(bad_center).is_err());

    // 4. Zero-region Solved table evaluates safely (single, batch, parallel) and rejects abnormal floats.
    let empty_solved = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 5,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![2.0, 2.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![],
        cheb_radii_norm: vec![],
        region_flags: vec![],
        active_offsets: vec![0],
        active_indices: vec![],
        f_z: vec![],
        g_z: vec![],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let ev_empty = ExplicitEvaluator::try_new(empty_solved.clone()).expect("0-region Solved table");
    for th in [
        [0.0, 0.0],
        [f64::NAN, 0.0],
        [f64::INFINITY, 0.0],
        [f64::NEG_INFINITY, 0.0],
        [1e308, -1e308],
    ] {
        let r = ev_empty.evaluate(&th);
        assert_eq!(r.status, EvalStatus::OutOfDomain);
        assert!(r.z.iter().all(|&v| v == 0.0));
    }
    let batch = ev_empty.evaluate_batch_parallel(&[0.0, 0.0, f64::NAN, 0.0], 2);
    assert_eq!(batch.status, vec![EvalStatus::OutOfDomain; 2]);
    assert_eq!(batch.regions, vec![REGION_NONE; 2]);

    // 5. 0-region table with matching OnlineSolver serves in-domain queries via fallback and rejects abnormal floats.
    let ev_fb = ExplicitEvaluator::try_with_online_fallback(empty_solved, online_2d)
        .expect("0-region Solved table with online fallback");
    assert_eq!(
        ev_fb.evaluate(&[0.3, -0.4]).status,
        EvalStatus::HitOnlineFallback
    );
    assert_eq!(
        ev_fb.evaluate(&[f64::NAN, 0.0]).status,
        EvalStatus::OutOfDomain
    );
    assert_eq!(
        ev_fb.evaluate(&[1e308, 0.0]).status,
        EvalStatus::OutOfDomain
    );
}

#[test]
fn test_online_solver_micro_negative_nonconvex_and_tiny_spd_hessians() {
    // Micro-negative eigenvalue must return NonConvex, never Optimal.
    let raw_nc = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, -5e-10],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_nc = OnlineSolver::from_raw(&raw_nc).expect("build nonconvex online solver");
    assert_eq!(solver_nc.problem_class(), ProblemClass::NonConvex);
    assert_eq!(solver_nc.solve_at(&[0.2]).status, OnlineStatus::NonConvex);

    // Tiny SPD H = 1e-15 * I_2 with F_th = -I_2 must produce exact interior z* = [1.0, 2.0] at theta = [1e-15, 2e-15].
    let raw_spd = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1e-15, 0.0, 0.0, 1e-15],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![10.0, 10.0, 10.0, 10.0],
        b_th: vec![0.0; 8],
        thmin: vec![-1e-14, -1e-14],
        thmax: vec![1e-14, 1e-14],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_spd = OnlineSolver::from_raw(&raw_spd).expect("build tiny SPD online solver");
    assert_eq!(solver_spd.problem_class(), ProblemClass::StrictConvexQp);
    let sol = solver_spd.solve_at(&[1e-15, 2e-15]);
    assert_eq!(sol.status, OnlineStatus::Optimal);
    assert!((sol.z[0] - 1.0).abs() <= 1e-10 && (sol.z[1] - 2.0).abs() <= 1e-10);
    assert!(sol.kkt_residual <= 1e-10);
}

#[test]
fn test_online_phase1_large_scale_joint_rescaling_and_farkas_certification() {
    // Feasible huge-offset constraint `z >= 1e30 + theta` requires z_scale > 1e18 in Phase-I.
    let raw_feas = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0],
        a: vec![-1.0],
        b: vec![-1e30],
        b_th: vec![-1.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_feas = OnlineSolver::from_raw(&raw_feas).expect("build huge-box feasible solver");
    let (st_f, z_opt) = solver_feas.find_feasible_point_ws(&[-1e30 - 0.5], None);
    assert_eq!(st_f, OnlineStatus::Optimal);
    let z = z_opt.expect("feasible witness must exist at 1e30 scale");
    assert!(z[0].is_finite() && z[0] >= 1e30 - 1e20);

    // Genuinely infeasible huge-scale slab `z >= 1e30` and `z <= 1e30 - 1e20` must certify Infeasible.
    let raw_infeas = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0],
        a: vec![-1.0, 1.0],
        b: vec![-1e30, 1e30 - 1e20],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_infeas =
        OnlineSolver::from_raw(&raw_infeas).expect("build huge-box infeasible solver");
    let (st_i, z_none) = solver_infeas.find_feasible_point_ws(&[-1e30, 1e30 - 1e20], None);
    assert_eq!(st_i, OnlineStatus::Infeasible);
    assert!(z_none.is_none());
}

#[test]
fn test_online_psd_small_positive_curvature_not_misclassified_unbounded() {
    // H = diag(1e-12, 0), g = [1e-12, 0], |z_1| <= 1 => finite optimal z* = [-1, 0], never Unbounded.
    let raw_small = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1e-12, 0.0, 0.0, 0.0],
        f: vec![1e-12, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, -1.0, 0.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_small = OnlineSolver::from_raw(&raw_small).expect("small PSD solver");
    assert_eq!(
        solver_small.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    let sol_small = solver_small.solve_at(&[0.0]);
    assert_eq!(sol_small.status, OnlineStatus::Optimal);
    assert!(sol_small.kkt_residual <= 1e-9);

    // H = diag(1, 1e-11, 0), g = [0, 1e-12, 0], |z_2| <= 1 => finite optimal z* = [0, -0.1, 0], never Unbounded.
    let raw_aniso = MpqpRaw {
        n: 3,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1e-11, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 1e-12, 0.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![0.0, 1.0, 0.0, 0.0, -1.0, 0.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_aniso = OnlineSolver::from_raw(&raw_aniso).expect("anisotropic PSD solver");
    assert_eq!(
        solver_aniso.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    let sol_aniso = solver_aniso.solve_at(&[0.0]);
    assert_eq!(sol_aniso.status, OnlineStatus::Optimal);
    assert!(sol_aniso.kkt_residual <= 1e-9);

    // True recession ray in ker(H) (z_3 unconstrained with linear slope g_3 = 1e-6) still certifies Unbounded.
    let mut raw_unb = raw_aniso;
    raw_unb.f = vec![0.0, 1e-12, 1e-6];
    let solver_unb = OnlineSolver::from_raw(&raw_unb).expect("unbounded PSD solver");
    assert_eq!(solver_unb.solve_at(&[0.0]).status, OnlineStatus::Unbounded);
}

#[test]
fn test_online_from_normalized_ambient_nonconvex_equality_subspace_convex() {
    use empqp_core::problem::NormalizedProblem;

    // 1. H = diag(-1, 0, 1), equality z_0 = 0 => reduced H_red = diag(0, 1) (PSD).
    let raw_psd_eq = MpqpRaw {
        n: 3,
        m: 5,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![1.0, 0.0, -1.0],
        f_th: vec![0.0, 0.0, -1.0],
        a: vec![
            1.0, 0.0, 0.0, // z_0 = 0
            0.0, 1.0, 0.0, // z_1 <= 1
            0.0, -1.0, 0.0, // -z_1 <= 1
            0.0, 0.0, 1.0, // z_2 <= 5
            0.0, 0.0, -1.0, // -z_2 <= 5
        ],
        b: vec![0.0, 1.0, 1.0, 5.0, 5.0],
        b_th: vec![0.0; 5],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![0],
        meta_json: String::new(),
    };
    let prob_psd = NormalizedProblem::from_raw(&raw_psd_eq).expect("normalize PSD eq");
    assert_eq!(prob_psd.class, ProblemClass::PositiveSemidefiniteQp);
    let solver_psd = OnlineSolver::from_normalized(&prob_psd).expect("build reduced PSD online");
    let sol_psd = solver_psd.solve_at(&[0.5]);
    assert_eq!(sol_psd.status, OnlineStatus::Optimal);
    assert!(sol_psd.z[0].abs() <= 1e-12);
    assert!((sol_psd.z[2] - 1.5).abs() <= 1e-9);
    assert!(sol_psd.kkt_residual <= 1e-10);

    // 2. H = [[-1, 1], [1, 0]], equality z_0 = 1 => reduced H_red = [0] (LP) with cross term H_{1,0} z_0 = 1.
    let raw_lp_eq = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![-1.0, 1.0, 1.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![
            1.0, 0.0, // z_0 = 1
            0.0, 1.0, // z_1 <= 2
            0.0, -1.0, // -z_1 <= 2
        ],
        b: vec![1.0, 2.0, 2.0],
        b_th: vec![0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![0],
        meta_json: String::new(),
    };
    let prob_lp = NormalizedProblem::from_raw(&raw_lp_eq).expect("normalize LP eq");
    assert_eq!(prob_lp.class, ProblemClass::LinearProgram);
    let solver_lp = OnlineSolver::from_normalized(&prob_lp).expect("build reduced LP online");
    let sol_lp = solver_lp.solve_at(&[0.0]);
    assert_eq!(sol_lp.status, OnlineStatus::Optimal);
    assert!((sol_lp.z[0] - 1.0).abs() <= 1e-12);
    assert!((sol_lp.z[1] + 2.0).abs() <= 1e-10);
    assert!(sol_lp.kkt_residual <= 1e-10);
}

#[test]
fn test_online_magnitude_guard_allows_large_theta_small_coeff_and_blocks_extreme_h_a() {
    // Legitimate large-parameter small-coefficient problem: theta = 1e200, f_th = -1e-200 => g = -1.0.
    let raw_ok = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1e-200],
        a: vec![1.0, -1.0],
        b: vec![5.0, 5.0],
        b_th: vec![1e-200, 1e-200],
        thmin: vec![-1e200],
        thmax: vec![1e200],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_ok = OnlineSolver::from_raw(&raw_ok).expect("large-theta small-coeff solver");
    let sol_ok = solver_ok.solve_at(&[1e200]);
    assert_eq!(sol_ok.status, OnlineStatus::Optimal);
    assert!((sol_ok.z[0] - 1.0).abs() <= 1e-10);
    assert!(sol_ok.kkt_residual <= 1e-10);

    // Extreme H / A scale must fail closed with NumericalError rather than overflowing s_p * s_d.
    let raw_huge_ha = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1e200],
        f: vec![1.0],
        f_th: vec![0.0],
        a: vec![1e200],
        b: vec![1.0],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_huge = OnlineSolver::from_raw(&raw_huge_ha).expect("huge H/A solver");
    assert_eq!(
        solver_huge.solve_at(&[0.0]).status,
        OnlineStatus::NumericalError
    );

    // Subnormal constraint row `[1e-310, 0.0]` must produce finite norms and zero NaNs.
    let raw_sub = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-0.5, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1e-310, 0.0, 1.0, 0.0, -1.0, 0.0],
        b: vec![0.0, 1.0, 1.0],
        b_th: vec![0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_sub = OnlineSolver::from_raw(&raw_sub).expect("subnormal row solver");
    let sol_sub = solver_sub.solve_at(&[0.0]);
    assert_eq!(sol_sub.status, OnlineStatus::Optimal);
    assert!(sol_sub.z.iter().all(|v| v.is_finite()));
    assert!(sol_sub.lambda.iter().all(|v| v.is_finite()));
}

#[test]
fn test_online_psd_unbounded_ray_quadratic_zero_scale_invariance() {
    // 1. Huge rank-1 PSD Hessian `H = 1e20 * [[1, 3], [3, 9]]`, `g = [1, 0]`, unconstrained:
    //    recession ray `d ~ [-3, 1]` lies in ker(H) with `g^T d < 0` and must certify Unbounded.
    let raw_huge_rank1 = MpqpRaw {
        n: 2,
        m: 0,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1e20, 3e20, 3e20, 9e20],
        f: vec![1.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![],
        b: vec![],
        b_th: vec![],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_huge_rank1 =
        OnlineSolver::from_raw(&raw_huge_rank1).expect("build huge rank-1 PSD solver");
    assert_eq!(
        solver_huge_rank1.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    assert_eq!(
        solver_huge_rank1.solve_at(&[0.0]).status,
        OnlineStatus::Unbounded
    );

    // 2. Small positive curvature `H = diag(1, 1e-14, 0)` with large linear term `g = [0, -1e6, 0]`
    //    and `|z_0| <= 1, |z_2| <= 1` has finite optimum `z* = [0, 1e20, 0]` and must certify Optimal.
    let raw_small_curv = MpqpRaw {
        n: 3,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0, 1e-14, 0.0, 0.0, 0.0, 0.0],
        f: vec![0.0, -1e6, 0.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, // z_0 <= 1
            -1.0, 0.0, 0.0, // -z_0 <= 1
            0.0, 0.0, 1.0, // z_2 <= 1
            0.0, 0.0, -1.0, // -z_2 <= 1
        ],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_small_curv =
        OnlineSolver::from_raw(&raw_small_curv).expect("build small-curvature PSD solver");
    assert_eq!(
        solver_small_curv.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    let sol_small_curv = solver_small_curv.solve_at(&[0.0]);
    assert_eq!(
        sol_small_curv.status,
        OnlineStatus::Optimal,
        "positive curvature 1e-14 must not be misclassified as Unbounded"
    );
    assert!(sol_small_curv.kkt_residual <= 1e-9);
    assert!((sol_small_curv.z[1] - 1e20).abs() <= 1e11);
}

#[test]
fn test_online_phase1_oblique_wedge_escalation_and_box_limit_fail_closed() {
    // 1. Oblique wedge `z_0 - z_1 <= 0`, `-z_0 + (1 - 2e-12) z_1 <= -1` needs `z_1 >= 5e11`
    //    with artificial-box dual ~1e-12: must detect box activity, escalate, and find feasible point.
    let eps = 2e-12;
    let raw_wedge = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, -1.0, -1.0, 1.0 - eps],
        b: vec![0.0, -1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_wedge = OnlineSolver::from_raw(&raw_wedge).expect("build oblique wedge solver");
    let (st_w, z_w) = solver_wedge.find_feasible_point_ws(&[0.0, -1.0], None);
    assert_eq!(st_w, OnlineStatus::Optimal);
    let z_w = z_w.expect("oblique wedge must yield feasible witness");
    assert!(z_w[0].is_finite() && z_w[1].is_finite() && z_w[1] >= 4.9e11);

    // 2. Feasible constraint requiring `z <= -1e110` beyond artificial box cap `1e100`:
    //    must fail closed with NumericalError (never Infeasible).
    let raw_beyond_cap = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0],
        a: vec![1e-100],
        b: vec![-1e10],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_cap = OnlineSolver::from_raw(&raw_beyond_cap).expect("build beyond-cap solver");
    let (st_c, z_c) = solver_cap.find_feasible_point_ws(&[-1e10], None);
    assert_eq!(st_c, OnlineStatus::NumericalError);
    assert!(z_c.is_none());
    assert_eq!(
        solver_cap.solve_at(&[0.0]).status,
        OnlineStatus::NumericalError
    );
}

#[test]
fn test_online_eq_reduced_dependent_equality_infeasible_and_rank_alignment() {
    use empqp_core::problem::NormalizedProblem;

    // Ambient nonconvex `H = diag(-1, 0, 1)` with dependent equalities `z_0 = 0` and `2 z_0 = theta`.
    // At theta = 0 the dependent row is consistent (Optimal); at theta = 1 it is inconsistent (Infeasible).
    let raw_dep_eq = MpqpRaw {
        n: 3,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0, -1.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, // z_0 = 0
            2.0, 0.0, 0.0, // 2 z_0 = theta
            0.0, 1.0, 0.0, // z_1 <= 1
            0.0, -1.0, 0.0, // -z_1 <= 1
            0.0, 0.0, 1.0, // z_2 <= 5
            0.0, 0.0, -1.0, // -z_2 <= 5
        ],
        b: vec![0.0, 0.0, 1.0, 1.0, 5.0, 5.0],
        b_th: vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let prob = NormalizedProblem::from_raw(&raw_dep_eq).expect("normalize dependent eq");
    assert_eq!(prob.rank_eq, 1);
    assert_eq!(prob.class, ProblemClass::PositiveSemidefiniteQp);
    let solver = OnlineSolver::from_normalized(&prob).expect("build reduced solver");
    let sol_ok = solver.solve_at(&[0.0]);
    assert_eq!(sol_ok.status, OnlineStatus::Optimal);
    assert!(sol_ok.z[0].abs() <= 1e-12);
    assert!((sol_ok.z[2] - 1.0).abs() <= 1e-9);
    assert_eq!(solver.solve_at(&[1.0]).status, OnlineStatus::Infeasible);
}

#[test]
fn test_online_phase1_rowwise_dot_infeasible_and_overflow_fail_closed() {
    // 1. Decoupled large-scale variable `-z_1 <= -1e20` paired with contradictory constraints
    //    `z_0 <= -1e5` and `-z_0 <= -1e5` must be certified Infeasible (never Optimal).
    let raw_decoupled_inf = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![0.0, -1.0, 1.0, 0.0, -1.0, 0.0],
        b: vec![-1e20, -1e5, -1e5],
        b_th: vec![0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_dec =
        OnlineSolver::from_raw(&raw_decoupled_inf).expect("build decoupled infeasible solver");
    let sol_dec = solver_dec.solve_at(&[0.0]);
    assert_eq!(
        sol_dec.status,
        OnlineStatus::Infeasible,
        "decoupled infeasible system must certify Infeasible"
    );

    // 2. Overflowing dot-product system (`[1e250, -1e250] z <= -1e250`, `[-1, 1] z <= 0`, `-z_0 <= -1e60`)
    //    must never certify Optimal (must return Infeasible or fail closed with NumericalError).
    let raw_overflow_inf = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1e250, -1e250, -1.0, 1.0, -1.0, 0.0],
        b: vec![-1e250, 0.0, -1e60],
        b_th: vec![0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_ovf =
        OnlineSolver::from_raw(&raw_overflow_inf).expect("build overflow infeasible solver");
    let sol_ovf = solver_ovf.solve_at(&[0.0]);
    assert!(
        matches!(
            sol_ovf.status,
            OnlineStatus::Infeasible | OnlineStatus::NumericalError
        ),
        "overflowing infeasible system must not return Optimal, got {:?}",
        sol_ovf.status
    );

    // Direct Phase-I calls bypassing `solve_at`'s `MAX_SAFE_ONLINE_MAG` guard:
    let (st_direct_inf, z_direct_inf) =
        solver_ovf.find_feasible_point_ws(&[-1e250, 0.0, -1e60], None);
    assert!(
        matches!(
            st_direct_inf,
            OnlineStatus::Infeasible | OnlineStatus::NumericalError
        ) && z_direct_inf.is_none(),
        "direct Phase-I on overflowing infeasible RHS must not return Optimal, got ({:?}, {:?})",
        st_direct_inf,
        z_direct_inf
    );

    let res_direct_ovf_feas = solver_ovf.find_feasible_point_ws(&[1e250, 0.0, -1e60], None);
    assert_eq!(
        res_direct_ovf_feas,
        (OnlineStatus::NumericalError, None),
        "direct Phase-I on overflowing feasible RHS must fail closed with NumericalError"
    );
}

#[test]
fn test_online_psd_reduced_kkt_polish_not_short_circuited() {
    // PSD-QP with small positive curvature `1e-14` alongside exact zero nullspace direction:
    // H = diag(1.0, 1.0, 1e-14, 0.0), f = [-2.0, 0.0, -1e6, 0.0], constraints |z_0| <= 1, |z_3| <= 1.
    // Active set at optimum is k = 1 (`z_0 <= 1`), with exact canonical optimum z* = [1, 0, 1e20, 0].
    let raw_psd = MpqpRaw {
        n: 4,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1e-14, 0.0, //
            0.0, 0.0, 0.0, 0.0, //
        ],
        f: vec![-2.0, 0.0, -1e6, 0.0],
        f_th: vec![0.0; 4],
        a: vec![
            1.0, 0.0, 0.0, 0.0, // z_0 <= 1
            -1.0, 0.0, 0.0, 0.0, // -z_0 <= 1
            0.0, 0.0, 0.0, 1.0, // z_3 <= 1
            0.0, 0.0, 0.0, -1.0, // -z_3 <= 1
        ],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver = OnlineSolver::from_raw(&raw_psd).expect("build PSD reduced-KKT solver");
    assert_eq!(solver.problem_class(), ProblemClass::PositiveSemidefiniteQp);
    let sol = solver.solve_at(&[0.0]);
    assert_eq!(
        sol.status,
        OnlineStatus::Optimal,
        "PSD-QP reduced KKT polish must certify Optimal (got {:?}, kkt={:.3e})",
        sol.status,
        sol.kkt_residual
    );
    assert!(
        sol.kkt_residual <= 1e-9,
        "expected kkt_residual <= 1e-9, got {:.3e}",
        sol.kkt_residual
    );
    assert!(
        (sol.z[0] - 1.0).abs() <= 1e-9,
        "expected z[0] ~= 1.0, got {}",
        sol.z[0]
    );
    assert!(
        sol.z[1].abs() <= 1e-9,
        "expected z[1] ~= 0.0, got {}",
        sol.z[1]
    );
    assert!(
        (sol.z[2] - 1e20).abs() <= 1e11,
        "expected z[2] ~= 1e20, got {}",
        sol.z[2]
    );
    assert!(
        sol.z[3].abs() <= 1e-9,
        "expected z[3] ~= 0.0, got {}",
        sol.z[3]
    );
}

#[test]
fn test_online_active_set_qp_nonfinite_residual_fail_closed() {
    // Case 1 (working-set residual overflow): H = 1e-100 * I_5,
    // f = [-1e68, -1e68, -1e68, -1e68, -1e-90], a_0 = [1e140, -1e140, 1e140, -1e140, 1.0], b_0 = 0.
    // All inputs pass `MAX_SAFE_ONLINE_MAG`, yet `row_feas_scale` overflows on the active-set iterate.
    let mut h = vec![0.0; 25];
    for i in 0..5 {
        h[i * 5 + i] = 1e-100;
    }
    let f = vec![-1e68, -1e68, -1e68, -1e68, -1e-90];
    let raw_ws = MpqpRaw {
        n: 5,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h.clone(),
        f: f.clone(),
        f_th: vec![0.0; 5],
        a: vec![1e140, -1e140, 1e140, -1e140, 1.0],
        b: vec![0.0],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_ws =
        OnlineSolver::from_raw(&raw_ws).expect("build 5D overflow solver (working-set)");
    let sol_ws = solver_ws.solve_at(&[0.0]);
    assert_ne!(
        sol_ws.status,
        OnlineStatus::Optimal,
        "5D working-set overflow system must never certify Optimal, got {:?}",
        sol_ws.status
    );
    let mut ws = OnlineWorkspace::new(5, 1);
    let direct_ws = solver_ws.run_active_set_qp(
        &solver_ws.h_sym,
        None,
        1.0,
        &raw_ws.f,
        &raw_ws.b,
        None,
        &mut ws,
    );
    assert!(
        direct_ws.is_err(),
        "run_active_set_qp must fail closed with Err on non-finite working-set residual, got {:?}",
        direct_ws
    );

    // Case 2 (non-working-set violation scan overflow): keep `a_0` outside the working set
    // (`b_0 = 1.0`) while `z_4 <= 0.0` is active at `z = 0`, reaching the pre-exit non-working-set
    // violation scan with `z ~ [1e168, 1e168, 1e168, 1e168, 0]` where `row_s(a_0) = +inf`.
    let raw_nonws = MpqpRaw {
        n: 5,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th: vec![0.0; 5],
        a: vec![
            1e140, -1e140, 1e140, -1e140, 1.0, // row 0 (stays outside working set)
            0.0, 0.0, 0.0, 0.0, 1.0, // row 1 (tight at z = 0)
        ],
        b: vec![1.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let solver_nonws =
        OnlineSolver::from_raw(&raw_nonws).expect("build 5D overflow solver (non-working-set)");
    let sol_nonws = solver_nonws.solve_at(&[0.0]);
    assert_ne!(
        sol_nonws.status,
        OnlineStatus::Optimal,
        "5D non-working-set overflow system must never certify Optimal, got {:?}",
        sol_nonws.status
    );
    let mut ws2 = OnlineWorkspace::new(5, 2);
    let direct_nonws = solver_nonws.run_active_set_qp(
        &solver_nonws.h_sym,
        None,
        1.0,
        &raw_nonws.f,
        &raw_nonws.b,
        None,
        &mut ws2,
    );
    assert!(
        direct_nonws.is_err(),
        "run_active_set_qp must return Err on non-finite non-working-set residual, got {:?}",
        direct_nonws
    );
}

#[test]
fn test_schur_index_rowwise_primal_guard_with_bigm_constraint() {
    // 2D strict convex QP with O(1) active box bounds plus a redundant Big-M row (`b = 1e7`)
    // that inflates global `s_p` to `1e7`. Row-wise primal feasibility must reject wrong-region
    // candidates violating an O(1) constraint by `O(1e-3)` even though `1e-3 / 1e7 = 1e-10`.
    let raw = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![
            1.0, 0.0, // row 0: z0 <= 0.5
            -1.0, 0.0, // row 1: -z0 <= 0.5
            1.0, 1.0, // row 2: redundant Big-M z0 + z1 <= 1e7
        ],
        b: vec![0.5, 0.5, 1.0e7],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    // Exact 3-region partition: R0 `theta0 in [-0.5, 0.5]` (active=[]), R1 `theta0 in [0.5, 1]`
    // (active=[0]), R2 `theta0 in [-1, -0.5]` (active=[1]).
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 3,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 3,
        region_halfspace_offsets: vec![0, 4, 8, 12],
        a_reg: vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R0
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R1
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R2
        ],
        b_reg: vec![
            0.5, 0.5, 1.0, 1.0, // R0: [-0.5, 0.5] x [-1, 1]
            1.0, -0.5, 1.0, 1.0, // R1: [0.5, 1.0] x [-1, 1]
            -0.5, 1.0, 1.0, 1.0, // R2: [-1.0, -0.5] x [-1, 1]
        ],
        cheb_centers: vec![0.0, 0.0, 0.75, 0.0, -0.75, 0.0],
        cheb_radii_norm: vec![0.5, 0.25, 0.25],
        region_flags: vec![0, 0, 0],
        active_offsets: vec![0, 0, 1, 2],
        active_indices: vec![0, 1],
        f_z: vec![
            1.0, 0.0, 0.0, 1.0, // R0: z = theta
            0.0, 0.0, 0.0, 1.0, // R1: z0 = 0.5, z1 = theta1
            0.0, 0.0, 0.0, 1.0, // R2: z0 = -0.5, z1 = theta1
        ],
        g_z: vec![0.0, 0.0, 0.5, 0.0, -0.5, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let os = OnlineSolver::from_raw(&raw).expect("build Big-M OnlineSolver");
    let mut ows = OnlineWorkspace::new(raw.n, raw.m);
    let queries = [
        [0.5035, 0.2],
        [-0.5035, -0.3],
        [0.5005, 0.0],
        [0.75, 0.1],
        [-0.75, -0.4],
    ];
    for mode in [
        crate::IndexMode::ParetoSlim,
        crate::IndexMode::MaxSpeed,
        crate::IndexMode::TondelOhdd,
        crate::IndexMode::UltraSlim,
    ] {
        let mut cfg = crate::IndexBuildConfig::for_mode(mode);
        cfg.threads = 1;
        let idx = crate::ExactSearchIndex::build(&sol, Some(&raw), &cfg)
            .expect("build Big-M ExactSearchIndex");
        let mut iws = idx.make_workspace();
        let mut z_a = [0.0; 2];
        let mut z_s = [0.0; 2];
        for th in &queries {
            let ores = os.solve_at_into(th, &mut ows);
            assert_eq!(ores.status, OnlineStatus::Optimal);
            let ea = idx.eval_into_with_tier(th, &mut z_a, &mut iws, CpuTier::active());
            let es = idx.eval_into_with_tier(th, &mut z_s, &mut iws, CpuTier::Scalar);
            assert!(ea.region_idx.is_some() && es.region_idx.is_some());
            for i in 0..2 {
                assert!(
                    (z_a[i] - ores.z[i]).abs() <= 1e-12 && (z_s[i] - ores.z[i]).abs() <= 1e-12,
                    "{mode:?} at {th:?}: z_a={z_a:?} z_s={z_s:?} ref={:?}",
                    ores.z
                );
            }
        }
    }
}

#[test]
fn test_explicit_evaluator_boundary_arbitration_prefers_primal_feasible_law() {
    // At `theta = [0.5 + 5e-8]`, both the unconstrained region `theta <= 0.5` (slightly outside
    // within `tol = 1e-7`, violating `z <= 0.5` with a lower objective) and the active region
    // `theta >= 0.5` (primal feasible) satisfy halfspace tolerance. Arbitration must pick the
    // primal-feasible region instead of the infeasible lower-objective law.
    let raw = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2000.0],
        a: vec![1.0],
        b: vec![500.0],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    // Exact regions: R0 `[-1, 0.5]` (`z = 1000 * theta`, violates `z <= 500` by `5e-5` at `0.5 + 5e-8`),
    // R1 `[0.5, 1.0]` (`z = 500`, strictly primal-feasible).
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 2, 4],
        a_reg: vec![1.0, -1.0, 1.0, -1.0],
        b_reg: vec![0.5, 1.0, 1.0, -0.5],
        cheb_centers: vec![-0.25, 0.75],
        cheb_radii_norm: vec![0.75, 0.25],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 1],
        active_indices: vec![0],
        f_z: vec![1000.0, 0.0],
        g_z: vec![0.0, 500.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let os = OnlineSolver::from_raw(&raw).expect("build OnlineSolver");
    let ee = ExplicitEvaluator::from_table(sol, Some(os.clone()));
    let mut ows = OnlineWorkspace::new(1, 1);
    let th = [0.5 + 5.0e-8];
    let mut z_ee = [0.0];
    let out = ee.evaluate_into(&th, &mut z_ee, &mut ows);
    assert_eq!(out.status, EvalStatus::HitExplicit);
    assert_eq!(
        out.region_idx,
        Some(1),
        "must choose primal-feasible region 1 over infeasible lower-objective region 0: {out:?}"
    );
    assert!(
        (z_ee[0] - 500.0).abs() <= 1e-12,
        "expected z = 500.0, got {}",
        z_ee[0]
    );
}

#[test]
fn test_online_solver_high_cond_hessian_cold_matches_warm_and_cert_tree() {
    // 3D strict convex QP with `kappa(H) ~ 1.72e8`: cold start must drop a constraint whose
    // genuine negative multiplier `~ -7e-5` is smaller than `1e-10 * g_scale ~ 1e-4`.
    let raw = MpqpRaw {
        n: 3,
        m: 6,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            1.0e6, 0.0, 0.0, //
            0.0, 2.66e-2, 0.0, //
            0.0, 0.0, 5.82e-3,
        ],
        f: vec![0.0, 0.0, 0.0],
        f_th: vec![-1.0e6, 0.0, 0.0, -1.32e-2, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, // z0 in [-1, 1]
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, // z1 in [-0.5, 0.5]
            0.0, 0.0, 1.0, 0.0, 0.0, -1.0, // z2 in [-0.5, 0.5]
        ],
        b: vec![1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
        b_th: vec![0.0; 12],
        thmin: vec![-1.5, -1.5],
        thmax: vec![1.5, 1.5],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let os = OnlineSolver::from_raw(&raw).expect("build ill-conditioned OnlineSolver");
    let mut ws = OnlineWorkspace::new(3, 6);
    // At theta = [1.0, 1.0], exact unconstrained z1 = 1.32e-2 / 2.66e-2 = 0.4962406... < 0.5.
    // Force a wrong warm hint `[2]` (z1 <= 0.5) where multiplier is `-1.0e-4`, then compare cold
    // and hinted solves against exact analytical optimum `[1.0, 1.32/2.66, 0.0]`.
    let th = [1.0, 1.0];
    let z1_exact = 1.32e-2 / 2.66e-2;
    let cold = os.solve_at_into(&th, &mut ws);
    let hinted = os.solve_with_hint_into(&th, &[2], &mut ws);
    assert_eq!(cold.status, OnlineStatus::Optimal);
    assert_eq!(hinted.status, OnlineStatus::Optimal);
    assert!(cold.kkt_residual <= 1e-12 && hinted.kkt_residual <= 1e-12);
    assert!(
        (cold.z[1] - z1_exact).abs() <= 1e-11 && (hinted.z[1] - z1_exact).abs() <= 1e-11,
        "cold={:?} hinted={:?} expected z1={z1_exact}",
        cold.z,
        hinted.z
    );
}

#[test]
fn test_online_solver_rotated_psd_two_stage_canonical_jacobian_fd() {
    // 3D rotated rank-2 PSD-QP (`H = Q diag(2.0, 1.2, 0.0) Q^T`): two-stage canonical polish must
    // yield 15-digit accuracy in both `range(H)` and `ker(H)` so central finite-difference
    // Jacobians match analytical KKT sensitivity well within `< 1e-8`.
    let (c1, s1) = (0.6f64, 0.8f64);
    let (c2, s2) = (0.8f64, 0.6f64);
    let q = [
        [c1, -s1 * c2, s1 * s2],
        [s1, c1 * c2, -c1 * s2],
        [0.0, s2, c2],
    ];
    let d = [2.0f64, 1.2, 0.0];
    let mut h_mat = vec![0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                h_mat[i * 3 + j] += q[i][k] * d[k] * q[j][k];
            }
        }
    }
    let mut f_th = vec![0.0f64; 6];
    for i in 0..3 {
        f_th[i * 2] = -1.5 * q[i][0];
        f_th[i * 2 + 1] = -1.3 * q[i][1];
    }
    let raw = MpqpRaw {
        n: 3,
        m: 7,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h_mat,
        f: vec![0.0; 3],
        f_th,
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, 1.0, 1.0, 1.0,
        ],
        b: vec![0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.4],
        b_th: vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.3,
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let os = OnlineSolver::from_raw(&raw).expect("build rotated PSD OnlineSolver");
    let mut ws = OnlineWorkspace::new(3, 7);

    // Check both an unconstrained interior point (`ker(H)` component must be identically zero)
    // and a constrained interior point (`z0 + z1 + z2 <= 0.4 + 0.2 th0 + 0.3 th1` active).
    for th in [[-0.17, 0.01], [0.55, 0.45]] {
        let s0 = os.solve_at_into(&th, &mut ws);
        assert_eq!(s0.status, OnlineStatus::Optimal);
        assert!(s0.kkt_residual <= 1e-12, "kkt={:.3e}", s0.kkt_residual);
        let mut jac = vec![0.0; 6];
        crate::sensitivity::compute_online_kkt_jacobian_from_active(
            &raw,
            &th,
            &s0.z,
            &s0.active_set,
            &mut jac,
        );
        let step = 1.0e-6;
        let mut max_fd_err = 0.0f64;
        for j in 0..2 {
            let mut tp = th;
            let mut tm = th;
            tp[j] += step;
            tm[j] -= step;
            let sp = os.solve_at_into(&tp, &mut ws);
            let sm = os.solve_at_into(&tm, &mut ws);
            assert_eq!(sp.status, OnlineStatus::Optimal);
            assert_eq!(sm.status, OnlineStatus::Optimal);
            for i in 0..3 {
                let fd = (sp.z[i] - sm.z[i]) / (2.0 * step);
                max_fd_err = max_fd_err.max((fd - jac[i * 2 + j]).abs());
            }
        }
        assert!(
            max_fd_err <= 1e-8,
            "rotated PSD-QP Jacobian vs central-FD mismatch at {th:?}: {max_fd_err:.3e}"
        );
    }
}

#[test]
fn test_bigm_ill_conditioned_vertex_saddle_verify_no_false_fast_reject() {
    // 2D strict convex QP combining a redundant Big-M constraint (`b = 1e7`, inflating `s_p_lo`)
    // with an ill-conditioned 2-constraint vertex `A_W = [[1, 0], [1, 1e-6]]` (`cond(A_W) ~ 2e6`).
    // Higham fast-rejection in `fast_saddle_verify_vertex_cached` must use row-wise primal error
    // bounds so the true optimal vertex escalates to EFT-IR instead of being falsely fast-rejected.
    let eps_w = 1.0e-6;
    let raw = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![-1.0, -0.4 - 1.0e-5],
        f_th: vec![-20.0, 0.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, // row 0: z0 <= 0.5
            1.0, eps_w, // row 1: z0 + 1e-6 z1 <= 0.5 + 0.2e-6  =>  z1 <= 0.2
            1.0, 1.0, // row 2: redundant Big-M z0 + z1 <= 1e7
        ],
        b: vec![0.5, 0.5 + 0.2 * eps_w, 1.0e7],
        b_th: vec![0.0; 6],
        thmin: vec![0.5, 0.5],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    // On `theta in [0.5, 1.0]^2`, `-(H z* + g) = [20 * theta_0, 1e-5]` lies strictly inside the
    // positive cone `span_+{[1, 0], [1, 1e-6]}` with `lam_1 = 10`, `lam_0 = 20 * theta_0 - 10 > 0`
    // for `theta_0 > 0.5`, so both rows are strictly active at the unique vertex `z* = [0.5, 0.2]`.
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 3,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.75, 0.75],
        theta_scale: vec![0.25, 0.25],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0, -0.5, 1.0, -0.5],
        cheb_centers: vec![0.75, 0.75],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 2],
        active_indices: vec![0, 1],
        f_z: vec![0.0; 4],
        g_z: vec![0.5, 0.2],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let os = OnlineSolver::from_raw(&raw).expect("build Big-M vertex OnlineSolver");
    let mut ows = OnlineWorkspace::new(2, 3);
    let th = [0.75, 0.85];
    let ores = os.solve_at_into(&th, &mut ows);
    assert_eq!(ores.status, OnlineStatus::Optimal);
    for mode in [
        crate::IndexMode::ParetoSlim,
        crate::IndexMode::MaxSpeed,
        crate::IndexMode::TondelOhdd,
        crate::IndexMode::UltraSlim,
    ] {
        let mut cfg = crate::IndexBuildConfig::for_mode(mode);
        cfg.threads = 1;
        let idx = crate::ExactSearchIndex::build(&sol, Some(&raw), &cfg)
            .expect("build Big-M vertex ExactSearchIndex");
        let mut iws = idx.make_workspace();
        let mut z_a = [0.0; 2];
        let mut z_s = [0.0; 2];
        let ea = idx.eval_into_with_tier(&th, &mut z_a, &mut iws, CpuTier::active());
        let es = idx.eval_into_with_tier(&th, &mut z_s, &mut iws, CpuTier::Scalar);
        assert_eq!(
            ea.region_idx,
            Some(0),
            "{mode:?} AVX2 falsely rejected optimal vertex"
        );
        assert_eq!(
            es.region_idx,
            Some(0),
            "{mode:?} Scalar falsely rejected optimal vertex"
        );
        assert!(
            (z_a[0] - 0.5).abs() <= 1e-11
                && (z_a[1] - 0.2).abs() <= 1e-11
                && (z_s[0] - 0.5).abs() <= 1e-11
                && (z_s[1] - 0.2).abs() <= 1e-11,
            "{mode:?}: z_a={z_a:?} z_s={z_s:?} ref={:?}",
            ores.z
        );
    }
}

#[test]
fn test_online_active_set_degenerate_weak_multiplier_no_cycling() {
    // Degenerate primal corner with duplicate/near-parallel constraints and extreme Hessian ratio
    // (`kappa(H) = 1e13`) where small numerical multiplier noise near `-1e-13 * g_scale` could
    // trigger repeated weak drops unless anti-cycling escalation fires cleanly.
    let raw = MpqpRaw {
        n: 2,
        m: 6,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0e9, 0.0, 0.0, 1.0e-4],
        f: vec![-1.0e9, 0.0],
        f_th: vec![0.0, -1.0e-4],
        a: vec![
            1.0,
            0.0, // z0 <= 1.0
            0.0,
            1.0, // z1 <= 0.0
            0.0,
            1.0 + 1.0e-12, // nearly parallel duplicate
            1.0,
            1.0, // z0 + z1 <= 1.0 (degenerate at [1, 0])
            1.0,
            -1.0, // z0 - z1 <= 1.0 (degenerate at [1, 0])
            -1.0,
            0.0, // -z0 <= 1.0
        ],
        b: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let os = OnlineSolver::from_raw(&raw).expect("build degenerate OnlineSolver");
    let mut ws = OnlineWorkspace::new(2, 6);
    for th in [0.0, 1.0e-11, -1.0e-11, 0.5, -0.5] {
        let sol = os.solve_at_warm(&[th], Some(&[0, 1]), &mut ws);
        assert_eq!(sol.status, OnlineStatus::Optimal, "theta={th}: {sol:?}");
        assert!(
            sol.iterations < 64,
            "theta={th}: degenerate active-set cycled ({} iters)",
            sol.iterations
        );
        assert!(
            sol.kkt_residual <= 1e-10,
            "theta={th}: kkt={:.3e}",
            sol.kkt_residual
        );
    }
}

#[test]
fn test_standalone_index_workspace_avoids_metadata_m_n_overallocation() {
    // Case A: zero-region standalone solution with extreme metadata `n = u32::MAX` (equivalent to
    // a 120-byte valid `.empqpsol`). Building, workspace creation, single query, and AMAC batch
    // must succeed with zero Schur/primal workspace allocation and clean miss results.
    let empty_sol = ExplicitSolution {
        status: SolveStatus::Infeasible,
        problem_class: ProblemClass::StrictConvexQp,
        n: u32::MAX as usize,
        m: 1,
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
    for mode in [
        crate::IndexMode::ParetoSlim,
        crate::IndexMode::MaxSpeed,
        crate::IndexMode::TondelOhdd,
        crate::IndexMode::UltraSlim,
    ] {
        let mut cfg = crate::IndexBuildConfig::for_mode(mode);
        cfg.threads = 1;
        let idx = crate::ExactSearchIndex::build(&empty_sol, None, &cfg)
            .expect("zero-region index build must not allocate from metadata n");
        let mut ws = idx.make_workspace();
        assert!(
            ws.ru.is_empty() && ws.ru_f.is_empty() && ws.act.is_empty() && ws.best_z.is_empty()
        );
        let mut z = Vec::new();
        let ea = idx.eval_into_with_tier(&[0.0], &mut z, &mut ws, CpuTier::active());
        let es = idx.eval_into_with_tier(&[0.0], &mut z, &mut ws, CpuTier::Scalar);
        assert!(ea.region_idx.is_none() && es.region_idx.is_none());
        let (single_res, single_z) = idx.eval_single(&[0.0]);
        assert!(single_res.region_idx.is_none() && single_z.is_empty());
        let mut reg_out = [0u32; 2];
        let mut z_batch = Vec::new();
        idx.eval_batch_amac(&[0.0, 0.5], &mut z_batch, Some(&mut reg_out));
        assert_eq!(reg_out, [u32::MAX, u32::MAX]);
        assert!(
            ws.ru.is_empty() && ws.ru_f.is_empty() && ws.act.is_empty() && ws.best_z.is_empty()
        );
    }

    // Case B: single-region standalone solution (`raw = None`) with extreme metadata `m = u32::MAX`
    // (equivalent to an 800-byte valid `.empqpsol`). Schur buffers must stay unallocated while
    // exact H-rep lookup and primal evaluation remain bit-accurate on AVX2 and Scalar.
    let huge_m_sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: u32::MAX as usize,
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
        active_offsets: vec![0, 0],
        active_indices: Vec::new(),
        f_z: vec![1.5, -0.5, 0.25, 2.0],
        g_z: vec![0.1, -0.2],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let th = [0.4, -0.3];
    let z_ref = [
        1.5 * 0.4 - 0.5 * (-0.3) + 0.1,
        0.25 * 0.4 + 2.0 * (-0.3) - 0.2,
    ];
    for mode in [
        crate::IndexMode::ParetoSlim,
        crate::IndexMode::MaxSpeed,
        crate::IndexMode::TondelOhdd,
        crate::IndexMode::UltraSlim,
    ] {
        let mut cfg = crate::IndexBuildConfig::for_mode(mode);
        cfg.threads = 1;
        let idx = crate::ExactSearchIndex::build(&huge_m_sol, None, &cfg)
            .expect("standalone index build must not allocate from metadata m");
        let mut ws = idx.make_workspace();
        assert!(
            ws.ru.is_empty() && ws.ru_f.is_empty() && ws.act.is_empty() && ws.best_z.is_empty()
        );
        let mut z_a = [0.0; 2];
        let mut z_s = [0.0; 2];
        let ea = idx.eval_into_with_tier(&th, &mut z_a, &mut ws, CpuTier::active());
        let es = idx.eval_into_with_tier(&th, &mut z_s, &mut ws, CpuTier::Scalar);
        assert_eq!(ea.region_idx, Some(0), "{mode:?} AVX2 miss");
        assert_eq!(es.region_idx, Some(0), "{mode:?} Scalar miss");
        for i in 0..2 {
            assert!((z_a[i] - z_ref[i]).abs() <= 1e-13);
            assert!((z_s[i] - z_ref[i]).abs() <= 1e-13);
        }
        let mut reg_out = [u32::MAX; 2];
        let mut z_batch = [0.0f64; 4];
        idx.eval_batch_amac(&[0.4, -0.3, -0.2, 0.6], &mut z_batch, Some(&mut reg_out));
        assert_eq!(reg_out, [0, 0]);
        assert!(
            ws.ru.is_empty() && ws.ru_f.is_empty() && ws.act.is_empty() && ws.best_z.is_empty()
        );
    }
}

#[test]
fn test_online_psd_rotated_col_h_exact_two_stage_min_norm() {
    // Rotated rank-1 3D PSD-QP where `f` and `f_th` lie strictly in `col(H)` while active
    // inequality constraints couple `range(H)` and `ker(H)`. Proximal outer iterations alone can
    // retain `O(1e-5)` tangential drift along `ker(H)`; exact two-stage canonical polish must
    // recover the true minimum-Euclidean-norm solution on the Phase-1 optimal face to `< 1e-11`.
    let q0 = [
        1.0 / 3.0_f64.sqrt(),
        1.0 / 3.0_f64.sqrt(),
        1.0 / 3.0_f64.sqrt(),
    ];
    let mut h = vec![0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            h[i * 3 + j] = 3.0 * q0[i] * q0[j];
        }
    }
    let f = vec![0.6 * q0[0], 0.6 * q0[1], 0.6 * q0[2]];
    let f_th = vec![
        1.2 * q0[0],
        -0.9 * q0[0],
        1.2 * q0[1],
        -0.9 * q0[1],
        1.2 * q0[2],
        -0.9 * q0[2],
    ];
    // Constraints: box `[-1, 1]^3` plus two rotated oblique cuts that couple `range(H)` and `ker(H)`.
    let a = vec![
        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        -1.0, 1.0, 0.4, -0.7, -0.5, 1.0, 0.6,
    ];
    let b = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.35, 0.45];
    let b_th = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, -0.15, -0.1, 0.25,
    ];
    let raw = MpqpRaw {
        n: 3,
        m: 8,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th,
        a: a.clone(),
        b: b.clone(),
        b_th: b_th.clone(),
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let os = OnlineSolver::from_raw(&raw).expect("build rotated rank-1 PSD OnlineSolver");
    let mut ws = OnlineWorkspace::new(3, 8);
    // Construct an orthonormal basis `(v1, v2)` of `ker(H) = q0^\perp` for direct independent
    // verification of Stage-2 minimum-L2-norm optimality.
    let v1 = [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt(), 0.0];
    let v2 = [
        1.0 / 6.0_f64.sqrt(),
        1.0 / 6.0_f64.sqrt(),
        -2.0 / 6.0_f64.sqrt(),
    ];
    let test_thetas = [
        [0.95637856, -0.95105267],
        [-0.85, 0.90],
        [0.60, 0.75],
        [-0.40, -0.80],
    ];
    for th in test_thetas {
        let sol = os.solve_at_into(&th, &mut ws);
        assert_eq!(sol.status, OnlineStatus::Optimal, "theta={th:?}: {sol:?}");
        assert!(
            sol.kkt_residual <= 1e-12,
            "theta={th:?}: kkt={:.3e}",
            sol.kkt_residual
        );
        // Solve the exact Phase-2 minimum-norm QP on the fixed `q0^T z = s*` affine hyperplane
        // `z(w) = s* q0 + w_0 v1 + w_1 v2` independently and verify `OnlineSolver` matches to `< 1e-11`.
        let s_star = q0[0] * sol.z[0] + q0[1] * sol.z[1] + q0[2] * sol.z[2];
        let mut a_sub = Vec::with_capacity(16);
        let mut b_sub = Vec::with_capacity(8);
        for r in 0..8 {
            let row = &a[r * 3..(r + 1) * 3];
            let rhs = b[r] + b_th[r * 2] * th[0] + b_th[r * 2 + 1] * th[1];
            let aq = row[0] * q0[0] + row[1] * q0[1] + row[2] * q0[2];
            a_sub.push(row[0] * v1[0] + row[1] * v1[1] + row[2] * v1[2]);
            a_sub.push(row[0] * v2[0] + row[1] * v2[1] + row[2] * v2[2]);
            b_sub.push(rhs - aq * s_star);
        }
        let sub_raw = MpqpRaw {
            n: 2,
            m: 8,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: a_sub,
            b: b_sub,
            b_th: vec![0.0; 8],
            thmin: vec![0.0],
            thmax: vec![0.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sub_os = OnlineSolver::from_raw(&sub_raw).expect("build Stage-2 verification QP");
        let mut sub_ws = OnlineWorkspace::new(2, 8);
        let sub_sol = sub_os.solve_at_into(&[0.0], &mut sub_ws);
        assert_eq!(sub_sol.status, OnlineStatus::Optimal);
        for i in 0..3 {
            let z_exact = s_star * q0[i] + sub_sol.z[0] * v1[i] + sub_sol.z[1] * v2[i];
            assert!(
                (sol.z[i] - z_exact).abs() <= 1e-11,
                "theta={th:?} i={i}: online={:.12} exact_min_norm={:.12} diff={:.3e}",
                sol.z[i],
                z_exact,
                (sol.z[i] - z_exact).abs()
            );
        }
    }
}

#[test]
fn test_online_from_raw_ambient_nonconvex_equality_reduced_convex() {
    use crate::hybrid::{HybridEvaluator, HybridPath};

    // Strict-convex on ker(A_eq): H = diag(-1, 2), z_0 = theta, -0.5 <= z_1 <= 0.5,
    // -z_1 <= 0.5 - 2*theta on theta in [-1, 1] (feasible on [-1, 0.5], infeasible on (0.5, 1]).
    let raw_eq_sc = MpqpRaw {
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
    let solver = OnlineSolver::from_raw(&raw_eq_sc).expect("build eq-reduced online solver");
    assert_eq!(solver.problem_class(), ProblemClass::StrictConvexQp);

    for &th in &[-1.0, -0.5, 0.0, 0.25, 0.4, 0.5] {
        let sol = solver.solve_at(&[th]);
        assert_eq!(sol.status, OnlineStatus::Optimal, "theta={th}");
        let z1_expected = (2.0 * th - 0.5).max(0.0);
        assert!(
            (sol.z[0] - th).abs() <= 1e-12 && (sol.z[1] - z1_expected).abs() <= 1e-12,
            "theta={th}: got {:?}, expected [{th}, {z1_expected}]",
            sol.z
        );
        assert!(
            sol.kkt_residual <= 1e-12,
            "theta={th}: kkt={}",
            sol.kkt_residual
        );
    }
    for &th in &[0.55, 0.75, 1.0] {
        let sol = solver.solve_at(&[th]);
        assert_eq!(sol.status, OnlineStatus::Infeasible, "theta={th}");
    }

    // HybridEvaluator initialized directly from raw must also solve feasible & infeasible points.
    let empty_sol = ExplicitSolution {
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
    let hybrid = HybridEvaluator::from_top_k_solution(&empty_sol, &raw_eq_sc, 0)
        .expect("build HybridEvaluator for eq-reduced convex QP");
    let r_feas = hybrid.eval_single(&[0.4]);
    assert_eq!(r_feas.path, HybridPath::ColdFallback);
    assert_eq!(r_feas.status, EvalStatus::HitOnlineFallback);
    assert!((r_feas.z[0] - 0.4).abs() <= 1e-12 && (r_feas.z[1] - 0.3).abs() <= 1e-12);
    let r_inf = hybrid.eval_single(&[0.8]);
    assert_eq!(r_inf.path, HybridPath::Infeasible);
    assert_eq!(r_inf.status, EvalStatus::Infeasible);

    // PSD on ker(A_eq): H = diag(-1, 0, 1), z_0 = 0 => reduced PSD.
    let raw_eq_psd = MpqpRaw {
        n: 3,
        m: 5,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        f: vec![1.0, 0.0, -1.0],
        f_th: vec![0.0, 0.0, -1.0],
        a: vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        ],
        b: vec![0.0, 1.0, 1.0, 5.0, 5.0],
        b_th: vec![0.0; 5],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let solver_psd = OnlineSolver::from_raw(&raw_eq_psd).expect("build eq-reduced PSD solver");
    assert_eq!(
        solver_psd.problem_class(),
        ProblemClass::PositiveSemidefiniteQp
    );
    let sol_psd = solver_psd.solve_at(&[0.5]);
    assert_eq!(sol_psd.status, OnlineStatus::Optimal);
    assert!(sol_psd.z[0].abs() <= 1e-12 && (sol_psd.z[2] - 1.5).abs() <= 1e-9);

    // Genuine nonconvex on ker(A_eq): H = diag(-1, -2), z_0 = theta => remains NonConvex.
    let mut raw_true_nc = raw_eq_sc;
    raw_true_nc.h = vec![-1.0, 0.0, 0.0, -2.0];
    let solver_nc = OnlineSolver::from_raw(&raw_true_nc).expect("build nonconvex solver");
    assert_eq!(solver_nc.problem_class(), ProblemClass::NonConvex);
    assert_eq!(solver_nc.solve_at(&[0.0]).status, OnlineStatus::NonConvex);
}

#[test]
fn test_exact_search_index_fixed_parameter_zero_scale_all_modes() {
    use crate::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};

    let make_fixed_sol = |class: ProblemClass, z_val: [f64; 2]| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: class,
        n: 2,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![2.5, -1.25],
        theta_scale: vec![0.0, 0.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: vec![2.5, -1.25],
        cheb_radii_norm: vec![0.0],
        region_flags: vec![0],
        active_offsets: vec![0, 1],
        active_indices: vec![0],
        f_z: vec![0.0; 4],
        g_z: z_val.to_vec(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let cases = [
        (ProblemClass::StrictConvexQp, [0.75, -0.25]),
        (ProblemClass::PositiveSemidefiniteQp, [1.0, 0.0]),
        (ProblemClass::LinearProgram, [-1.0, 1.0]),
    ];
    let modes = [
        IndexMode::ParetoSlim,
        IndexMode::MaxSpeed,
        IndexMode::UltraSlim,
        IndexMode::TondelOhdd,
    ];
    let th_in = [2.5, -1.25];
    let th_outs = [
        [2.5 + 1e-3, -1.25],
        [2.5 + 0.5, -1.25],
        [2.5, -1.25 - 1e-3],
        [4.0, -1.25],
    ];

    for (class, z_ref) in cases {
        let sol = make_fixed_sol(class, z_ref);
        let ev = ExplicitEvaluator::from_table(sol.clone(), None);
        let st_ev = ev.evaluate(&th_in);
        assert_eq!(st_ev.status, EvalStatus::HitExplicit, "class={class:?}");
        assert_eq!(st_ev.region_idx, Some(0));
        let z_ev = &st_ev.z;
        for &th_out in &th_outs {
            assert_eq!(
                ev.evaluate(&th_out).status,
                EvalStatus::OutOfDomain,
                "class={class:?} th_out={th_out:?}"
            );
        }

        for mode in modes {
            let cfg = IndexBuildConfig::for_mode(mode);
            let idx = ExactSearchIndex::build(&sol, None, &cfg)
                .expect("build standalone ExactSearchIndex for fixed-parameter solution");
            let mut ws = idx.make_workspace();
            let mut z_idx = [0.0f64; 2];
            let res_in = idx.eval_into(&th_in, &mut z_idx, &mut ws);
            assert_eq!(
                res_in.region_idx,
                Some(0),
                "fixed-parameter table missed in mode={mode:?} class={class:?}"
            );
            assert!(
                (z_idx[0] - z_ev[0]).abs() <= 1e-14 && (z_idx[1] - z_ev[1]).abs() <= 1e-14,
                "mode={mode:?} class={class:?}: got {z_idx:?}, expected {z_ev:?}"
            );

            for &th_out in &th_outs {
                let res_out = idx.eval_into(&th_out, &mut z_idx, &mut ws);
                assert_eq!(
                    res_out.region_idx, None,
                    "out-of-domain point {th_out:?} must miss in mode={mode:?} class={class:?}"
                );
            }
        }
    }

    // Partial fixed parameter (`theta_scale = [0.0, 1.0]`): dim 0 fixed at 2.5, dim 1 free in [-1, 1].
    let partial_fixed_sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![2.5, 0.0],
        theta_scale: vec![0.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![2.5, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: Vec::new(),
        f_z: vec![0.0, 1.0],
        g_z: vec![0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let ev_partial = ExplicitEvaluator::from_table(partial_fixed_sol.clone(), None);
    let st_pin = ev_partial.evaluate(&[2.5, 0.3]);
    assert_eq!(st_pin.status, EvalStatus::HitExplicit);
    assert!((st_pin.z[0] - 0.8).abs() <= 1e-14);
    for &th_bad in &[[2.5 + 1e-3, 0.3], [2.5 - 0.5, 0.3]] {
        assert_eq!(
            ev_partial.evaluate(&th_bad).status,
            EvalStatus::OutOfDomain,
            "partial fixed dim deviation {th_bad:?} must be OutOfDomain"
        );
    }
    for mode in modes {
        let idx =
            ExactSearchIndex::build(&partial_fixed_sol, None, &IndexBuildConfig::for_mode(mode))
                .expect("build partial fixed-parameter ExactSearchIndex");
        let mut ws = idx.make_workspace();
        let mut z_idx = [0.0f64; 1];
        let hit = idx.eval_into(&[2.5, 0.3], &mut z_idx, &mut ws);
        assert_eq!(hit.region_idx, Some(0), "mode={mode:?}");
        assert!((z_idx[0] - 0.8).abs() <= 1e-14, "mode={mode:?}");
        for &th_bad in &[[2.5 + 1e-3, 0.3], [2.5 - 0.5, 0.3]] {
            let miss = idx.eval_into(&th_bad, &mut z_idx, &mut ws);
            assert_eq!(
                miss.region_idx, None,
                "partial fixed dim deviation {th_bad:?} must miss in mode={mode:?}"
            );
        }
    }
}

#[test]
fn test_exact_hrep_thin_region_not_hijacked_by_borderline_neighbor() {
    use crate::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};

    // Build a 2D PSD-QP explicit table (`qp_core == None` -> `exact_hrep` verification path):
    // - Region 0 (first in table): large neighbor `[-1.0, 0.0] x [-1.0, 1.0]`, law `z = -10.0`.
    // - Regions 1..nr-2: disjoint vertical strips covering `[thin_hi, 1.0] x [-1.0, 1.0]`.
    // - Region nr-1 (last in table): valid thin region `[gap, thin_hi] x [-1.0, 1.0]`, law `z = 42.0`.
    let make_strip_table = |nr: usize, gap: f64, thin_width: f64| -> ExplicitSolution {
        assert!(nr >= 3);
        let thin_lo = gap;
        let thin_hi = gap + thin_width;
        let mut region_halfspace_offsets = Vec::with_capacity(nr + 1);
        let mut a_reg = Vec::with_capacity(nr * 8);
        let mut b_reg = Vec::with_capacity(nr * 4);
        let mut cheb_centers = Vec::with_capacity(nr * 2);
        let mut cheb_radii_norm = Vec::with_capacity(nr);
        let mut f_z = Vec::with_capacity(nr * 2);
        let mut g_z = Vec::with_capacity(nr);

        let mut push_rect = |x0: f64, x1: f64, z_const: f64| {
            region_halfspace_offsets.push((b_reg.len()) as u64);
            // x <= x1, -x <= -x0, y <= 1, -y <= 1
            a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            b_reg.extend_from_slice(&[x1, -x0, 1.0, 1.0]);
            let cx = 0.5 * (x0 + x1);
            let rx = 0.5 * (x1 - x0);
            cheb_centers.extend_from_slice(&[cx, 0.0]);
            cheb_radii_norm.push(rx.min(1.0));
            f_z.extend_from_slice(&[0.0, 0.0]);
            g_z.push(z_const);
        };

        push_rect(-1.0, 0.0, -10.0);
        let n_mid = nr - 2;
        let span = 1.0 - thin_hi;
        for i in 0..n_mid {
            let x0 = thin_hi + span * (i as f64) / (n_mid as f64);
            let x1 = thin_hi + span * ((i + 1) as f64) / (n_mid as f64);
            push_rect(x0, x1, 1.0 + (i as f64) * 1e-4);
        }
        push_rect(thin_lo, thin_hi, 42.0);
        region_halfspace_offsets.push(b_reg.len() as u64);

        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::PositiveSemidefiniteQp,
            n: 1,
            m: 1,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: nr,
            region_halfspace_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm,
            region_flags: vec![0; nr],
            active_offsets: vec![0; nr + 1],
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    };

    let modes = [
        IndexMode::ParetoSlim,
        IndexMode::MaxSpeed,
        IndexMode::UltraSlim,
        IndexMode::TondelOhdd,
    ];
    let tiers: &[CpuTier] = if CpuTier::active() >= CpuTier::Avx2Fma {
        &[CpuTier::active(), CpuTier::Scalar]
    } else {
        &[CpuTier::Scalar]
    };

    // Part 1: Adjacent thin region `[0, 2e-7]` (nr = 540 > 512 so 12-way AMAC pipeline is active).
    // Query `[5e-8, 0]` has `max_v = +5e-8 <= 1e-7` for Region 0 and `max_v = -5e-8 < 0` for thin region;
    // Query `[5e-9, 0]` has `max_v = +5e-9 <= 1e-8` for Region 0 and `max_v = -5e-9 < 0` for thin region.
    let nr_med = 540usize;
    let thin_idx_med = nr_med - 1;
    let sol_adj = make_strip_table(nr_med, 0.0, 2.0e-7);
    for &mode in &modes {
        for &(tol, q_test, hot_k) in &[
            (1.0e-7, [5.0e-8, 0.0], None),
            (1.0e-7, [5.0e-8, 0.0], Some(0)),
            (1.0e-8, [5.0e-9, 0.0], None),
            (1.0e-8, [5.0e-9, 0.0], Some(0)),
        ] {
            let mut cfg = IndexBuildConfig::for_mode(mode);
            cfg.tol = tol;
            cfg.hot_k = hot_k;
            cfg.n_offline_probes = 8_192;
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol_adj, None, &cfg)
                .expect("build standalone ExactSearchIndex");
            assert!(idx.qp_core().is_none());

            for &tier in tiers {
                let mut ws = idx.make_workspace();
                let mut z_out = [0.0f64; 1];
                let res = idx.eval_into_with_tier(&q_test, &mut z_out, &mut ws, tier);
                assert_eq!(
                    res.region_idx,
                    Some(thin_idx_med),
                    "mode={mode:?} tol={tol:e} hot_k={hot_k:?} tier={tier}: thin region hijacked by {:?}",
                    res.region_idx
                );
                assert!((z_out[0] - 42.0).abs() <= 1e-14);

                // 24-query AMAC batch mixing thin-region points, neighbor interior, and OOD points.
                let mut batch_th = Vec::with_capacity(24 * 2);
                for q in 0..24 {
                    match q % 3 {
                        0 => batch_th.extend_from_slice(&q_test),
                        1 => batch_th.extend_from_slice(&[-0.5, 0.0]),
                        _ => batch_th.extend_from_slice(&[1.5, 0.0]),
                    }
                }
                let mut batch_z = vec![0.0f64; 24];
                let mut batch_r = vec![u32::MAX; 24];
                idx.eval_batch_amac_with_tier(&batch_th, &mut batch_z, Some(&mut batch_r), tier);
                for q in 0..24 {
                    match q % 3 {
                        0 => {
                            assert_eq!(
                                batch_r[q], thin_idx_med as u32,
                                "AMAC mode={mode:?} tol={tol:e} hot_k={hot_k:?} tier={tier} q={q}"
                            );
                            assert!((batch_z[q] - 42.0).abs() <= 1e-14);
                        }
                        1 => {
                            assert_eq!(batch_r[q], 0);
                            assert!((batch_z[q] - (-10.0)).abs() <= 1e-14);
                        }
                        _ => {
                            assert_eq!(batch_r[q], u32::MAX);
                            assert_eq!(batch_z[q], 0.0);
                        }
                    }
                }
            }
        }
    }

    // Part 2: Borderline minimum-violation arbitration when no strictly interior region exists
    // (preserves boundary hit semantics with zero false misses and selects strictly closer region).
    let sol_gap = make_strip_table(nr_med, 2.0e-8, 2.0e-7);
    for &mode in &modes {
        let mut cfg = IndexBuildConfig::for_mode(mode);
        cfg.tol = 1.0e-7;
        cfg.hot_k = Some(0);
        cfg.n_offline_probes = 8_192;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol_gap, None, &cfg)
            .expect("build ExactSearchIndex for gap arbitration");
        for &tier in tiers {
            let mut ws = idx.make_workspace();
            let mut z_out = [0.0f64; 1];
            // Closer to Region 0 (+0.4e-8) than thin region (+1.6e-8):
            let r_near0 = idx.eval_into_with_tier(&[0.4e-8, 0.0], &mut z_out, &mut ws, tier);
            assert_eq!(r_near0.region_idx, Some(0), "mode={mode:?} tier={tier}");
            assert!((z_out[0] - (-10.0)).abs() <= 1e-14);
            // Closer to thin region (+0.4e-8) than Region 0 (+1.6e-8), despite Region 0 appearing first:
            let r_near_thin = idx.eval_into_with_tier(&[1.6e-8, 0.0], &mut z_out, &mut ws, tier);
            assert_eq!(
                r_near_thin.region_idx,
                Some(thin_idx_med),
                "mode={mode:?} tier={tier}"
            );
            assert!((z_out[0] - 42.0).abs() <= 1e-14);
        }
    }

    // Part 3: Large-table `ExplicitEvaluator` (`nr = 8,196 > 8,192`, `qp_core == None`):
    // verifies `try_build` propagates `tol` consistently with `set_tolerance(tol)` (matching
    // `with_config(..., tol = 1e-4)` and `set_tolerance(1e-4)` across both medium & large tables)
    // while thin-region centers strictly win over borderline neighbors under any `tol`.
    let nr_big = 8_196usize;
    let thin_idx_big = nr_big - 1;
    let sol_big = make_strip_table(nr_big, 0.0, 2.0e-7);
    let cfg_big = IndexBuildConfig {
        n_offline_probes: 16_384,
        threads: 1,
        ..IndexBuildConfig::default()
    };
    let mut ev_big = ExplicitEvaluator::try_with_config(
        sol_big.clone(),
        FallbackPolicy::ExplicitOnly,
        None,
        1e-7,
        0.0,
        cfg_big.clone(),
    )
    .expect("build large-table ExplicitEvaluator");
    assert_eq!(
        ev_big.index().tol(),
        1e-7,
        "ExplicitEvaluator::try_build must propagate tol consistently to ExactSearchIndex"
    );
    for &q in &[[1.0e-7, 0.0], [5.0e-8, 0.0], [5.0e-9, 0.0]] {
        let out = ev_big.evaluate(&q);
        assert_eq!(out.status, EvalStatus::HitExplicit, "q={q:?}");
        assert_eq!(out.region_idx, Some(thin_idx_big), "q={q:?}");
        assert!((out.z[0] - 42.0).abs() <= 1e-14, "q={q:?}");
    }
    let mut big_batch_th = Vec::with_capacity(24 * 2);
    for q in 0..24 {
        big_batch_th.extend_from_slice(if q % 2 == 0 {
            &[5.0e-9, 0.0]
        } else {
            &[1.0e-7, 0.0]
        });
    }
    let big_batch = ev_big.evaluate_batch(&big_batch_th);
    for q in 0..24 {
        assert_eq!(big_batch.status[q], EvalStatus::HitExplicit, "q={q}");
        assert_eq!(big_batch.regions[q], thin_idx_big as u32, "q={q}");
        assert!((big_batch.z[q] - 42.0).abs() <= 1e-14, "q={q}");
    }

    // Consistency between `try_with_config(..., tol = 1e-4)` and `set_tolerance(1e-4)`:
    // both accept a `+5e-5` domain-edge query and still select the thin region at `[5e-8, 0]`.
    let ev_big_1e4 = ExplicitEvaluator::try_with_config(
        sol_big,
        FallbackPolicy::ExplicitOnly,
        None,
        1e-4,
        0.0,
        cfg_big,
    )
    .expect("build large-table ExplicitEvaluator with tol=1e-4");
    ev_big.set_tolerance(1e-4);
    assert_eq!(ev_big_1e4.index().tol(), 1e-4);
    assert_eq!(ev_big.index().tol(), 1e-4);
    for &(label, ev) in &[
        ("with_config(1e-4)", &ev_big_1e4),
        ("set_tolerance(1e-4)", &ev_big),
    ] {
        let out_edge = ev.evaluate(&[-1.0 - 5.0e-5, 0.0]);
        assert_eq!(out_edge.status, EvalStatus::HitExplicit, "{label} edge");
        assert_eq!(out_edge.region_idx, Some(0), "{label} edge");
        let out_thin = ev.evaluate(&[5.0e-8, 0.0]);
        assert_eq!(out_thin.status, EvalStatus::HitExplicit, "{label} thin");
        assert_eq!(out_thin.region_idx, Some(thin_idx_big), "{label} thin");
        assert!((out_thin.z[0] - 42.0).abs() <= 1e-14, "{label} thin");
    }

    // Same `with_config(1e-4)` vs `set_tolerance(1e-4)` parity on medium (`65 <= nr <= 8192`) MaxSpeed table.
    let cfg_med_max = IndexBuildConfig {
        n_offline_probes: 8_192,
        threads: 1,
        ..IndexBuildConfig::for_mode(IndexMode::MaxSpeed)
    };
    let ev_med_1e4 = ExplicitEvaluator::try_with_config(
        sol_adj.clone(),
        FallbackPolicy::ExplicitOnly,
        None,
        1e-4,
        0.0,
        cfg_med_max.clone(),
    )
    .expect("build medium MaxSpeed ExplicitEvaluator with tol=1e-4");
    let mut ev_med_set = ExplicitEvaluator::try_with_config(
        sol_adj,
        FallbackPolicy::ExplicitOnly,
        None,
        1e-7,
        0.0,
        cfg_med_max,
    )
    .expect("build medium MaxSpeed ExplicitEvaluator with tol=1e-7");
    ev_med_set.set_tolerance(1e-4);
    assert_eq!(ev_med_1e4.index().tol(), 1e-4);
    assert_eq!(ev_med_set.index().tol(), 1e-4);
    for &(label, ev) in &[
        ("med with_config(1e-4)", &ev_med_1e4),
        ("med set_tolerance(1e-4)", &ev_med_set),
    ] {
        let out_edge = ev.evaluate(&[-1.0 - 5.0e-5, 0.0]);
        assert_eq!(out_edge.status, EvalStatus::HitExplicit, "{label} edge");
        assert_eq!(out_edge.region_idx, Some(0), "{label} edge");
        let out_thin = ev.evaluate(&[5.0e-8, 0.0]);
        assert_eq!(out_thin.status, EvalStatus::HitExplicit, "{label} thin");
        assert_eq!(out_thin.region_idx, Some(thin_idx_med), "{label} thin");
        assert!((out_thin.z[0] - 42.0).abs() <= 1e-14, "{label} thin");
    }
}

/// Build an exact 0-gap, 0-overlap `p`-dimensional oblique-faceted partition of `[-1, 1]^p`
/// with EXACTLY `nr` regions (split by rotated hyperplanes so every region has realistic oblique
/// facets, exact interior Chebyshev balls, and unique affine control laws).
fn make_oblique_partition_exact(nr: usize, p: usize, n: usize) -> ExplicitSolution {
    assert!(nr >= 1 && p >= 2 && n >= 1);
    // Start with `n_boxes = (nr + 1) / 2` boxes tiling `[-1, 1]^p` along axes 0..p, then split
    // `nr - n_boxes` boxes along a rotated oblique hyperplane through their center.
    let n_boxes = nr.div_ceil(2);
    let n_split = nr - n_boxes;

    // Factor `n_boxes` across dimensions into a balanced grid `dims[0..p]`, leaving remainder
    // slices on axis 0 for the final row so the box count equals `n_boxes` exactly.
    let mut dims = vec![1usize; p];
    let mut prod = 1usize;
    let base_side = (n_boxes as f64).powf(1.0 / (p as f64)).floor().max(1.0) as usize;
    for d in dims.iter_mut().take(p - 1) {
        *d = base_side;
        prod *= *d;
    }
    let full_rows = n_boxes / prod;
    let rem_cells = n_boxes % prod;
    let total_rows = full_rows + usize::from(rem_cells > 0);
    dims[p - 1] = total_rows.max(1);

    // Collect exact axis-aligned boxes `[lo[0..p], hi[0..p]]` tiling `[-1, 1]^p`.
    let mut boxes: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(n_boxes);
    let mut idx = vec![0usize; p - 1];
    for row in 0..total_rows {
        let r_lo = -1.0 + 2.0 * (row as f64) / (total_rows as f64);
        let r_hi = -1.0 + 2.0 * ((row + 1) as f64) / (total_rows as f64);
        let is_last_partial = rem_cells > 0 && row + 1 == total_rows;
        if is_last_partial {
            // Partition the last slab along axis 0 into `rem_cells` equal boxes.
            for c in 0..rem_cells {
                let mut lo = vec![-1.0f64; p];
                let mut hi = vec![1.0f64; p];
                lo[0] = -1.0 + 2.0 * (c as f64) / (rem_cells as f64);
                hi[0] = -1.0 + 2.0 * ((c + 1) as f64) / (rem_cells as f64);
                lo[p - 1] = r_lo;
                hi[p - 1] = r_hi;
                boxes.push((lo, hi));
            }
        } else {
            idx.fill(0);
            for _ in 0..prod {
                let mut lo = vec![0.0f64; p];
                let mut hi = vec![0.0f64; p];
                for j in 0..(p - 1) {
                    let g = dims[j] as f64;
                    lo[j] = -1.0 + 2.0 * (idx[j] as f64) / g;
                    hi[j] = -1.0 + 2.0 * ((idx[j] + 1) as f64) / g;
                }
                lo[p - 1] = r_lo;
                hi[p - 1] = r_hi;
                boxes.push((lo, hi));
                for j in 0..(p - 1) {
                    idx[j] += 1;
                    if idx[j] < dims[j] {
                        break;
                    }
                    idx[j] = 0;
                }
            }
        }
    }
    assert_eq!(boxes.len(), n_boxes);

    let mut region_halfspace_offsets = Vec::with_capacity(nr + 1);
    region_halfspace_offsets.push(0u64);
    let mut a_reg = Vec::with_capacity(nr * (2 * p + 1) * p);
    let mut b_reg = Vec::with_capacity(nr * (2 * p + 1));
    let mut cheb_centers = Vec::with_capacity(nr * p);
    let mut cheb_radii_norm = Vec::with_capacity(nr);
    let mut f_z = Vec::with_capacity(nr * n * p);
    let mut g_z = Vec::with_capacity(nr * n);

    let mut reg_id = 0usize;
    let push_region = |lo: &[f64],
                       hi: &[f64],
                       oblique: Option<(&[f64], f64)>,
                       center: &[f64],
                       radius: f64,
                       r_idx: usize,
                       region_halfspace_offsets: &mut Vec<u64>,
                       a_reg: &mut Vec<f64>,
                       b_reg: &mut Vec<f64>,
                       cheb_centers: &mut Vec<f64>,
                       cheb_radii_norm: &mut Vec<f64>,
                       f_z: &mut Vec<f64>,
                       g_z: &mut Vec<f64>| {
        for j in 0..p {
            for k in 0..p {
                a_reg.push(if k == j { 1.0 } else { 0.0 });
            }
            b_reg.push(hi[j]);
            for k in 0..p {
                a_reg.push(if k == j { -1.0 } else { 0.0 });
            }
            b_reg.push(-lo[j]);
        }
        if let Some((normal, rhs)) = oblique {
            a_reg.extend_from_slice(normal);
            b_reg.push(rhs);
        }
        region_halfspace_offsets.push(b_reg.len() as u64);
        cheb_centers.extend_from_slice(center);
        cheb_radii_norm.push(radius);
        for i in 0..n {
            for j in 0..p {
                f_z.push(if i % p == j {
                    0.5 + 0.01 * ((r_idx % 17) as f64)
                } else {
                    0.02 * (((r_idx + i + j) % 7) as f64 - 3.0)
                });
            }
            g_z.push((r_idx as f64) * 0.1 + (i as f64) * 0.01);
        }
    };

    for (bi, (lo, hi)) in boxes.iter().enumerate() {
        let mut mid = vec![0.0f64; p];
        let mut half = vec![0.0f64; p];
        let mut min_half = f64::INFINITY;
        for j in 0..p {
            mid[j] = 0.5 * (lo[j] + hi[j]);
            half[j] = 0.5 * (hi[j] - lo[j]);
            min_half = min_half.min(half[j]);
        }
        if bi < n_split {
            // Varied oblique normal per cell in the (0, 1) plane (scaled to cell aspect).
            let angle = 0.35 + 0.9 * (((bi * 7 + 3) % 19) as f64 / 19.0);
            let mut nrm = vec![0.0f64; p];
            nrm[0] = angle.cos() / half[0].max(1e-9);
            nrm[1] = angle.sin() / half[1].max(1e-9);
            let l2 = (nrm[0] * nrm[0] + nrm[1] * nrm[1]).sqrt();
            nrm[0] /= l2;
            nrm[1] /= l2;
            let rhs = nrm[0] * mid[0] + nrm[1] * mid[1];

            // Compute exact inscribed center on each side of the oblique plane.
            let step = 0.35 * min_half;
            let mut c_neg = mid.clone();
            let mut c_pos = mid.clone();
            c_neg[0] -= step * nrm[0];
            c_neg[1] -= step * nrm[1];
            c_pos[0] += step * nrm[0];
            c_pos[1] += step * nrm[1];
            let rad = 0.25 * min_half;

            push_region(
                lo,
                hi,
                Some((&nrm, rhs)),
                &c_neg,
                rad,
                reg_id,
                &mut region_halfspace_offsets,
                &mut a_reg,
                &mut b_reg,
                &mut cheb_centers,
                &mut cheb_radii_norm,
                &mut f_z,
                &mut g_z,
            );
            reg_id += 1;

            let neg_nrm: Vec<f64> = nrm.iter().map(|&v| -v).collect();
            push_region(
                lo,
                hi,
                Some((&neg_nrm, -rhs)),
                &c_pos,
                rad,
                reg_id,
                &mut region_halfspace_offsets,
                &mut a_reg,
                &mut b_reg,
                &mut cheb_centers,
                &mut cheb_radii_norm,
                &mut f_z,
                &mut g_z,
            );
            reg_id += 1;
        } else {
            push_region(
                lo,
                hi,
                None,
                &mid,
                min_half,
                reg_id,
                &mut region_halfspace_offsets,
                &mut a_reg,
                &mut b_reg,
                &mut cheb_centers,
                &mut cheb_radii_norm,
                &mut f_z,
                &mut g_z,
            );
            reg_id += 1;
        }
    }
    assert_eq!(reg_id, nr);

    ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n,
        m: 0,
        p,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0; p],
        theta_scale: vec![1.0; p],
        n_regions: nr,
        region_halfspace_offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0u32; nr],
        active_offsets: vec![0u64; nr + 1],
        active_indices: Vec::new(),
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    }
}

/// Build an exact regular `k_sides`-gon projection mpQP (`n = 2, p = 2, m = k_sides`) whose
/// analytical KKT explicit partition has EXACTLY `nr = 2 * k_sides + 1` critical regions
/// (1 interior polygon, `k_sides` edge-projection strips, `k_sides` vertex normal cones),
/// verifiable directly against `OnlineSolver::from_raw(&raw)`.
fn make_polygon_projection_mpqp(k_sides: usize) -> (MpqpRaw, ExplicitSolution) {
    assert!(k_sides >= 4);
    let r0 = 0.5f64;
    let dom = 2.0f64;
    let mut normals = Vec::with_capacity(k_sides);
    for i in 0..k_sides {
        let ang = 2.0 * std::f64::consts::PI * (i as f64) / (k_sides as f64);
        normals.push([ang.cos(), ang.sin()]);
    }
    // Vertices: intersection of `a_i^T z = r0` and `a_{i+1}^T z = r0`.
    let half_ang = std::f64::consts::PI / (k_sides as f64);
    let r_vert = r0 / half_ang.cos();
    let mut verts = Vec::with_capacity(k_sides);
    for i in 0..k_sides {
        let ang = 2.0 * std::f64::consts::PI * ((i as f64) + 0.5) / (k_sides as f64);
        verts.push([r_vert * ang.cos(), r_vert * ang.sin()]);
    }

    let mut a = Vec::with_capacity(k_sides * 2);
    for nrm in &normals {
        a.push(nrm[0]);
        a.push(nrm[1]);
    }
    let raw = MpqpRaw {
        n: 2,
        m: k_sides,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a,
        b: vec![r0; k_sides],
        b_th: vec![0.0; k_sides * 2],
        thmin: vec![-dom, -dom],
        thmax: vec![dom, dom],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let nr = 2 * k_sides + 1;
    let mut region_halfspace_offsets = Vec::with_capacity(nr + 1);
    region_halfspace_offsets.push(0u64);
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::with_capacity(nr * 2);
    let mut cheb_radii_norm = Vec::with_capacity(nr);
    let mut active_offsets = Vec::with_capacity(nr + 1);
    active_offsets.push(0u64);
    let mut active_indices = Vec::new();
    let mut f_z = Vec::with_capacity(nr * 4);
    let mut g_z = Vec::with_capacity(nr * 2);

    let push_box = |a_reg: &mut Vec<f64>, b_reg: &mut Vec<f64>| {
        a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
        b_reg.extend_from_slice(&[dom, dom, dom, dom]);
    };

    // Region 0: interior polygon `a_i^T theta <= r0`, `z*(theta) = theta`, active = [].
    for nrm in &normals {
        a_reg.push(nrm[0]);
        a_reg.push(nrm[1]);
        b_reg.push(r0);
    }
    region_halfspace_offsets.push(b_reg.len() as u64);
    cheb_centers.extend_from_slice(&[0.0, 0.0]);
    cheb_radii_norm.push(r0 / dom);
    active_offsets.push(active_indices.len() as u64);
    f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    g_z.extend_from_slice(&[0.0, 0.0]);

    // Edge-projection regions `1..=k_sides`: active = [i].
    // Edge tangent `t_i = (-a_i[1], a_i[0])`, half-length `L = r0 * tan(pi / K)`.
    // Region: `a_i^T theta >= r0`, `|t_i^T theta| <= L`, plus domain box.
    // Law: `z*(theta) = (I - a_i a_i^T) theta + r0 * a_i`.
    let edge_half = r0 * half_ang.tan();
    for i in 0..k_sides {
        let ai = normals[i];
        let ti = [-ai[1], ai[0]];
        // -a_i^T theta <= -r0
        a_reg.extend_from_slice(&[-ai[0], -ai[1]]);
        b_reg.push(-r0);
        // t_i^T theta <= edge_half
        a_reg.extend_from_slice(&[ti[0], ti[1]]);
        b_reg.push(edge_half);
        // -t_i^T theta <= edge_half
        a_reg.extend_from_slice(&[-ti[0], -ti[1]]);
        b_reg.push(edge_half);
        push_box(&mut a_reg, &mut b_reg);
        region_halfspace_offsets.push(b_reg.len() as u64);

        let mid_r = 0.5 * (r0 + 1.5);
        cheb_centers.extend_from_slice(&[mid_r * ai[0], mid_r * ai[1]]);
        cheb_radii_norm.push((edge_half / dom).min(0.25));
        active_indices.push(i as u32);
        active_offsets.push(active_indices.len() as u64);
        f_z.extend_from_slice(&[
            1.0 - ai[0] * ai[0],
            -ai[0] * ai[1],
            -ai[1] * ai[0],
            1.0 - ai[1] * ai[1],
        ]);
        g_z.extend_from_slice(&[r0 * ai[0], r0 * ai[1]]);
    }

    // Vertex normal-cone regions `k_sides+1..2*k_sides+1`: active = [i, (i+1)%K].
    // Normal cone at `v_i`: `theta - v_i = lam_0 a_i + lam_1 a_{i+1}`, `lam_0, lam_1 >= 0`.
    // Equivalent halfspaces:
    //   `(-t_i)^T (theta - v_i) <= 0`  (since `t_i = (-a_i[1], a_i[0])`, `t_i · a_{i+1} = sin(2pi/K) > 0`)
    //   `t_{i+1}^T (theta - v_i) <= 0` (since `t_{i+1} · a_i = -sin(2pi/K) < 0`)
    for i in 0..k_sides {
        let j = (i + 1) % k_sides;
        let vi = verts[i];
        let ti = [-normals[i][1], normals[i][0]];
        let tj = [-normals[j][1], normals[j][0]];
        // -ti^T theta <= -ti^T vi
        a_reg.extend_from_slice(&[-ti[0], -ti[1]]);
        b_reg.push(-(ti[0] * vi[0] + ti[1] * vi[1]));
        // tj^T theta <= tj^T vi
        a_reg.extend_from_slice(&[tj[0], tj[1]]);
        b_reg.push(tj[0] * vi[0] + tj[1] * vi[1]);
        push_box(&mut a_reg, &mut b_reg);
        region_halfspace_offsets.push(b_reg.len() as u64);

        let dir_len = (vi[0] * vi[0] + vi[1] * vi[1]).sqrt();
        let ux = vi[0] / dir_len;
        let uy = vi[1] / dir_len;
        let c_r = 1.4f64;
        cheb_centers.extend_from_slice(&[c_r * ux, c_r * uy]);
        let cone_half = ((c_r - r_vert) * half_ang.sin()).max(1e-4);
        cheb_radii_norm.push((cone_half / dom).min(0.2));
        let (a0, a1) = if i < j { (i, j) } else { (j, i) };
        active_indices.push(a0 as u32);
        active_indices.push(a1 as u32);
        active_offsets.push(active_indices.len() as u64);
        f_z.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
        g_z.extend_from_slice(&[vi[0], vi[1]]);
    }

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: k_sides,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![dom, dom],
        n_regions: nr,
        region_halfspace_offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0u32; nr],
        active_offsets,
        active_indices,
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (raw, sol)
}

/// Build a pure axis-aligned grid partition (`n_pool == 0` in `select_kdop_directions`) tiling
/// `[-1, 1]^p` with `nr` regions along axis 0 (`p >= 2`).
fn make_axis_grid_partition(nr: usize, p: usize) -> ExplicitSolution {
    assert!(nr >= 1 && p >= 2);
    let mut region_halfspace_offsets = Vec::with_capacity(nr + 1);
    region_halfspace_offsets.push(0u64);
    let mut a_reg = Vec::with_capacity(nr * 2 * p * p);
    let mut b_reg = Vec::with_capacity(nr * 2 * p);
    let mut cheb_centers = Vec::with_capacity(nr * p);
    let mut cheb_radii_norm = Vec::with_capacity(nr);
    let mut f_z = Vec::with_capacity(nr * 2 * p);
    let mut g_z = Vec::with_capacity(nr * 2);

    let dx = 2.0 / (nr as f64);
    for r in 0..nr {
        let lo0 = -1.0 + (r as f64) * dx;
        let hi0 = lo0 + dx;
        for j in 0..p {
            let (lo, hi) = if j == 0 { (lo0, hi0) } else { (-1.0, 1.0) };
            for k in 0..p {
                a_reg.push(if k == j { 1.0 } else { 0.0 });
            }
            b_reg.push(hi);
            for k in 0..p {
                a_reg.push(if k == j { -1.0 } else { 0.0 });
            }
            b_reg.push(-lo);
        }
        region_halfspace_offsets.push(b_reg.len() as u64);
        for j in 0..p {
            cheb_centers.push(if j == 0 { 0.5 * (lo0 + hi0) } else { 0.0 });
        }
        cheb_radii_norm.push(0.5 * dx);
        for i in 0..2 {
            for j in 0..p {
                f_z.push(if i == j { 1.0 } else { 0.0 });
            }
            g_z.push((r as f64) * 0.01 + (i as f64));
        }
    }

    ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0; p],
        theta_scale: vec![1.0; p],
        n_regions: nr,
        region_halfspace_offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0u32; nr],
        active_offsets: vec![0u64; nr + 1],
        active_indices: Vec::new(),
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    }
}

/// Build an orthonormal rotation matrix `Q` (`p x p` row-major, rows `q_0..q_{p-1}`) by composing
/// dense Givens rotations across all coordinate pairs so every rotated axis is strongly oblique.
fn make_dense_rotation(p: usize) -> Vec<f64> {
    let mut q = vec![0.0f64; p * p];
    for i in 0..p {
        q[i * p + i] = 1.0;
    }
    let mut step = 0usize;
    for pass in 0..2 {
        for i in 0..(p - 1) {
            let j = i + 1;
            let ang = 0.52 + 0.11 * (((step + pass * 3) % 5) as f64); // ~30..55 deg
            step += 1;
            let c = ang.cos();
            let s = ang.sin();
            for col in 0..p {
                let a = q[i * p + col];
                let b = q[j * p + col];
                q[i * p + col] = c * a - s * b;
                q[j * p + col] = s * a + c * b;
            }
        }
    }
    q
}

/// Build an exact disjoint rotated `p`-dimensional box-grid partition whose rotated cube
/// `Q theta in [-cube_half, cube_half]^p` lies strictly inside `[-1, 1]^p` (`cube_half = 0.9 / sqrt(p)`).
/// Every cell has `2 * p` strongly oblique facets (`±q_j^T theta <= b`), creating heavy AABB
/// overlap that exposes `AxesOnly` vs `AntipodalKmeans` k-DOP query & WCET behavior.
/// Returns `(solution, rotation_q, cube_half)`.
fn make_rotated_grid_partition(p: usize, sides: &[usize]) -> (ExplicitSolution, Vec<f64>, f64) {
    assert_eq!(sides.len(), p);
    let nr: usize = sides.iter().product();
    assert!(nr >= 1 && p >= 2);
    let q = make_dense_rotation(p);
    let cube_half = 0.9 / (p as f64).sqrt();

    let mut region_halfspace_offsets = Vec::with_capacity(nr + 1);
    region_halfspace_offsets.push(0u64);
    let mut a_reg = Vec::with_capacity(nr * 2 * p * p);
    let mut b_reg = Vec::with_capacity(nr * 2 * p);
    let mut cheb_centers = Vec::with_capacity(nr * p);
    let mut cheb_radii_norm = Vec::with_capacity(nr);
    let mut f_z = Vec::with_capacity(nr * 2 * p);
    let mut g_z = Vec::with_capacity(nr * 2);

    let mut idx = vec![0usize; p];
    let mut mid_u = vec![0.0f64; p];
    let mut c_th = vec![0.0f64; p];
    for r in 0..nr {
        let mut min_half = f64::INFINITY;
        for j in 0..p {
            let gj = sides[j] as f64;
            let lo = -cube_half + 2.0 * cube_half * (idx[j] as f64) / gj;
            let hi = -cube_half + 2.0 * cube_half * ((idx[j] + 1) as f64) / gj;
            mid_u[j] = 0.5 * (lo + hi);
            min_half = min_half.min(0.5 * (hi - lo));

            let row = &q[j * p..(j + 1) * p];
            a_reg.extend_from_slice(row);
            b_reg.push(hi);
            for &v in row {
                a_reg.push(-v);
            }
            b_reg.push(-lo);
        }
        region_halfspace_offsets.push(b_reg.len() as u64);

        // `c_th = Q^T mid_u` since `Q` is orthogonal (`Q * c_th = mid_u`).
        c_th.fill(0.0);
        for j in 0..p {
            let mj = mid_u[j];
            for col in 0..p {
                c_th[col] += q[j * p + col] * mj;
            }
        }
        cheb_centers.extend_from_slice(&c_th);
        cheb_radii_norm.push(min_half);

        for i in 0..2 {
            for col in 0..p {
                f_z.push(q[(i % p) * p + col]);
            }
            g_z.push((r as f64) * 0.05 + (i as f64) * 0.1);
        }

        for j in 0..p {
            idx[j] += 1;
            if idx[j] < sides[j] {
                break;
            }
            idx[j] = 0;
        }
    }

    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0; p],
        theta_scale: vec![1.0; p],
        n_regions: nr,
        region_halfspace_offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0u32; nr],
        active_offsets: vec![0u64; nr + 1],
        active_indices: Vec::new(),
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    (sol, q, cube_half)
}

#[test]
fn test_evaluator_smooth_small_medium_init_thresholds_and_parity() {
    use crate::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};

    // 1. Decoupled k-DOP & SuperTree thresholds on oblique MPC-like partitions (`nr = 50, 75, 143, 256, 300`).
    for &(nr, exp_k) in &[(50usize, 2usize), (75, 8), (143, 8), (256, 8), (300, 12)] {
        let sol = make_oblique_partition_exact(nr, 2, 6);

        let ev_ps = ExplicitEvaluator::new(sol.clone());
        assert_eq!(ev_ps.index_mode(), IndexMode::ParetoSlim);
        assert_eq!(ev_ps.tolerance(), 1e-7);
        assert!(
            ev_ps.index().super_tree().is_none(),
            "ParetoSlim nr={nr} <= 512 must skip SuperTree by default"
        );
        assert_eq!(
            ev_ps.index().kdop_bvh().unwrap().k,
            exp_k,
            "ParetoSlim nr={nr} expected k={exp_k}"
        );

        // Verify ParetoHotAtlas orders slots by non-increasing Chebyshev radius when probe_regs is empty.
        let hot = ev_ps.index().hot_atlas();
        assert_eq!(hot.k_hot, nr);
        for s in 1..hot.k_hot {
            let r_prev = hot.orig_reg[s - 1] as usize;
            let r_cur = hot.orig_reg[s] as usize;
            assert!(
                sol.cheb_radii_norm[r_prev] >= sol.cheb_radii_norm[r_cur] - 1e-15,
                "HotAtlas ordering violated at slot {s} (nr={nr})"
            );
        }

        let ev_us = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            IndexBuildConfig::for_mode(IndexMode::UltraSlim),
        );
        assert_eq!(ev_us.index_mode(), IndexMode::UltraSlim);
        assert!(ev_us.index().super_tree().is_none());
        assert_eq!(ev_us.index().kdop_bvh().unwrap().k, exp_k);

        let mut cfg_ms = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        if nr > 256 {
            // Keep debug unit test fast while still testing MaxSpeed > 256 SuperTree path.
            cfg_ms.n_offline_probes = 2_048;
        }
        let ev_ms = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            cfg_ms,
        );
        assert_eq!(ev_ms.index_mode(), IndexMode::MaxSpeed);
        assert_eq!(ev_ms.index().kdop_bvh().unwrap().k, exp_k);
        if nr <= 256 {
            assert!(ev_ms.index().super_tree().is_none());
        } else {
            assert!(ev_ms.index().super_tree().is_some());
        }

        // Brute-force halfspace parity across 64 deterministic interior points for all 3 modes
        // and both active + Scalar CPU tiers.
        let mut seed = 0x51A7_0000_0000_0001u64 ^ (nr as u64);
        let mut z_ev = vec![0.0f64; 6];
        let mut z_idx = vec![0.0f64; 6];
        let mut z_sca = vec![0.0f64; 6];
        let mut ws = OnlineWorkspace::new(6, 0);
        let mut iws_ps = ev_ps.index().make_workspace();
        let mut iws_ms = ev_ms.index().make_workspace();
        let mut iws_us = ev_us.index().make_workspace();
        for _ in 0..64 {
            let mut th = [0.0f64; 2];
            for tj in &mut th {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                *tj = -0.998 + 1.996 * u;
            }
            let out = ev_ps.evaluate_into(&th, &mut z_ev, &mut ws);
            assert_eq!(out.status, EvalStatus::HitExplicit);
            let r_ev = out.region_idx.unwrap();
            let (a_ev, b_ev) = sol.region_halfspaces(r_ev);
            for h in 0..b_ev.len() {
                assert!(a_ev[h * 2] * th[0] + a_ev[h * 2 + 1] * th[1] - b_ev[h] <= 1e-6);
            }

            for (idx, iws) in [
                (ev_ps.index(), &mut iws_ps),
                (ev_ms.index(), &mut iws_ms),
                (ev_us.index(), &mut iws_us),
            ] {
                let res = idx.eval_into(&th, &mut z_idx, iws);
                let res_s = idx.eval_into_with_tier(&th, &mut z_sca, iws, CpuTier::Scalar);
                let r_got = res.region_idx.expect("ExactSearchIndex must hit");
                assert_eq!(res_s.region_idx, Some(r_got));
                let (a_g, b_g) = sol.region_halfspaces(r_got);
                for h in 0..b_g.len() {
                    assert!(a_g[h * 2] * th[0] + a_g[h * 2 + 1] * th[1] - b_g[h] <= 1e-6);
                }
                for i in 0..6 {
                    assert!((z_idx[i] - z_sca[i]).abs() < 1e-12);
                }
            }
        }
    }

    // 2. Pure axis-aligned partition (`n_pool == 0`): zero extra LP directions even for `nr > 64`.
    let sol_axis = make_axis_grid_partition(120, 4);
    let idx_axis = ExactSearchIndex::build(&sol_axis, None, &IndexBuildConfig::default())
        .expect("build axis partition");
    assert!(idx_axis.super_tree().is_none());
    assert_eq!(
        idx_axis.kdop_bvh().unwrap().k,
        4,
        "pure axis-aligned partition must collapse to AxesOnly (k == p) with 0 extra LPs"
    );

    // 3. Explicit overrides: `n_offline_probes > 0` MUST NOT implicitly alter unspecified `k_dirs`,
    //    and `kdop_k > 0` is honored independently of `use_supertree`.
    let sol50 = make_oblique_partition_exact(50, 2, 4);
    let mut cfg_p50 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    cfg_p50.n_offline_probes = 512;
    cfg_p50.threads = 1;
    let idx_p50 = ExactSearchIndex::build(&sol50, None, &cfg_p50).expect("build nr=50 probes");
    assert!(idx_p50.super_tree().is_some());
    assert_eq!(
        idx_p50.kdop_bvh().unwrap().k,
        2,
        "n_offline_probes > 0 at nr <= 64 must not implicitly change k_dirs"
    );

    let sol75 = make_oblique_partition_exact(75, 2, 4);
    let mut cfg_k16 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    cfg_k16.kdop_k = 16;
    cfg_k16.threads = 1;
    let idx_k16 = ExactSearchIndex::build(&sol75, None, &cfg_k16).expect("build explicit kdop_k");
    assert!(idx_k16.super_tree().is_none());
    assert_eq!(idx_k16.kdop_bvh().unwrap().k, 16);

    let mut cfg_k2 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    cfg_k2.kdop_k = 2;
    cfg_k2.n_offline_probes = 512;
    cfg_k2.threads = 1;
    let idx_k2 = ExactSearchIndex::build(&sol75, None, &cfg_k2).expect("build explicit kdop_k=p");
    assert!(idx_k2.super_tree().is_some());
    assert_eq!(idx_k2.kdop_bvh().unwrap().k, 2);

    // 4. Exact OnlineSolver parity across polygon projection QPs (`nr = 51, 75, 103, 143, 301`)
    //    AND smooth initialization time check (no 50ms cliff between nr=51 and nr=143).
    let mut t_51 = Duration::ZERO;
    let mut t_75 = Duration::ZERO;
    let mut t_143 = Duration::ZERO;
    for &(k_sides, exp_k) in &[(25usize, 2usize), (37, 8), (51, 8), (71, 8), (150, 12)] {
        let (raw, sol) = make_polygon_projection_mpqp(k_sides);
        let nr = sol.n_regions;
        let online = OnlineSolver::from_raw(&raw).expect("valid polygon QP");

        // Take min of 5 builds so a single OS scheduler preemption on loaded CI VMs
        // cannot trip the latency cliff guard (a real 50 ms SuperTree cliff hits every call).
        let mut dt = Duration::MAX;
        let mut ev = ExplicitEvaluator::from_table(sol.clone(), Some(online.clone()));
        for _ in 0..5 {
            let t0 = Instant::now();
            ev = ExplicitEvaluator::from_table(sol.clone(), Some(online.clone()));
            dt = dt.min(t0.elapsed());
        }
        if nr == 51 {
            t_51 = dt;
        } else if nr == 75 {
            t_75 = dt;
        } else if nr == 143 {
            t_143 = dt;
        }

        assert!(ev.index().super_tree().is_none());
        assert_eq!(ev.index().kdop_bvh().unwrap().k, exp_k);

        let mut ws = OnlineWorkspace::new(2, k_sides);
        let mut iws = ev.index().make_workspace();
        let mut z_ev = [0.0f64; 2];
        let mut z_idx = [0.0f64; 2];
        let mut seed = 0xD0B1_E107_0000_0000u64 ^ (nr as u64);
        for _ in 0..64 {
            let mut th = [0.0f64; 2];
            for tj in &mut th {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                *tj = -1.98 + 3.96 * u;
            }
            let ref_sol = online.solve_at_into(&th, &mut ws);
            assert_eq!(ref_sol.status, OnlineStatus::Optimal);

            let out = ev.evaluate_into(&th, &mut z_ev, &mut ws);
            assert_eq!(out.status, EvalStatus::HitExplicit, "nr={nr} th={th:?}");
            let idx_res = ev.index().eval_into(&th, &mut z_idx, &mut iws);
            assert!(idx_res.region_idx.is_some(), "nr={nr} th={th:?}");
            for i in 0..2 {
                assert!(
                    (z_ev[i] - ref_sol.z[i]).abs() < 1e-9,
                    "ExplicitEvaluator mismatch nr={nr}: {} vs {}",
                    z_ev[i],
                    ref_sol.z[i]
                );
                assert!(
                    (z_idx[i] - ref_sol.z[i]).abs() < 1e-9,
                    "ExactSearchIndex mismatch nr={nr}: {} vs {}",
                    z_idx[i],
                    ref_sol.z[i]
                );
            }
        }
    }

    #[cfg(not(debug_assertions))]
    {
        assert!(
            t_75 < Duration::from_millis(35),
            "nr=75 init cliff detected: {t_75:?} (nr=51 was {t_51:?})"
        );
        assert!(
            t_143 < Duration::from_millis(35),
            "nr=143 init cliff detected: {t_143:?} (nr=51 was {t_51:?})"
        );
    }
    #[cfg(debug_assertions)]
    {
        let cap = (t_51.saturating_mul(25)).max(Duration::from_millis(250));
        assert!(
            t_75 <= cap && t_143 <= cap,
            "debug init cliff detected: nr=51 {t_51:?}, nr=75 {t_75:?}, nr=143 {t_143:?} (cap {cap:?})"
        );
    }
}

#[test]
fn test_index_boundaries_rotated_high_dim_and_nan_radii() {
    use crate::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};

    // 1. Rotated 4D (`nr = 81`) and 6D (`nr = 144`) oblique partitions: decoupled k-DOP MUST
    //    strictly tighten WCET candidate counts vs AxesOnly and match across active + Scalar tiers!
    for &(p, sides, exp_k) in &[
        (4usize, &[3usize, 3, 3, 3][..], 8usize),
        (6usize, &[3usize, 3, 2, 2, 2, 2][..], 12usize),
    ] {
        let (sol, q, cube_half) = make_rotated_grid_partition(p, sides);
        let nr = sol.n_regions;
        let mut cfg_auto = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg_auto.threads = 1;
        let idx_auto = ExactSearchIndex::build(&sol, None, &cfg_auto).expect("build rotated auto");
        assert!(idx_auto.super_tree().is_none());
        assert_eq!(idx_auto.kdop_bvh().unwrap().k, exp_k);

        let mut cfg_ax = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg_ax.kdop_k = p;
        cfg_ax.threads = 1;
        let idx_ax = ExactSearchIndex::build(&sol, None, &cfg_ax).expect("build rotated axes");
        assert_eq!(idx_ax.kdop_bvh().unwrap().k, p);

        let cert_auto = idx_auto.certify_static_wcet(64);
        let cert_ax = idx_ax.certify_static_wcet(64);
        assert!(
            cert_auto.cert_max_bvh_cands < cert_ax.cert_max_bvh_cands,
            "p={p} nr={nr}: decoupled k-DOP must strictly tighten WCET cands ({} < {})",
            cert_auto.cert_max_bvh_cands,
            cert_ax.cert_max_bvh_cands
        );

        let ev = ExplicitEvaluator::try_with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            cfg_auto,
        )
        .expect("build rotated evaluator");
        let rep = ev.memory_report();
        assert!(rep.total_bytes > 0 && rep.bvh_bytes > 0);
        let wb = ev.wcet_bounds();
        assert_eq!(wb.n_regions, nr);
        assert_eq!(wb.p, p);

        // Query 32 interior points generated in rotated cube coordinates `theta = Q^T u`.
        let mut ws_ev = OnlineWorkspace::new(2, 0);
        let mut iws = idx_auto.make_workspace();
        let mut z_ev = [0.0f64; 2];
        let mut z_act = [0.0f64; 2];
        let mut z_sca = [0.0f64; 2];
        let mut u = vec![0.0f64; p];
        let mut th = vec![0.0f64; p];
        let mut seed = 0x4D6D_0000_0001u64 ^ (p as u64);
        for _ in 0..32 {
            for uj in &mut u {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let rnd = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                *uj = (-0.98 + 1.96 * rnd) * cube_half;
            }
            th.fill(0.0);
            for j in 0..p {
                for col in 0..p {
                    th[col] += q[j * p + col] * u[j];
                }
            }
            let out = ev.evaluate_into(&th, &mut z_ev, &mut ws_ev);
            assert_eq!(out.status, EvalStatus::HitExplicit);
            let r_act = idx_auto.eval_into(&th, &mut z_act, &mut iws);
            let r_sca = idx_auto.eval_into_with_tier(&th, &mut z_sca, &mut iws, CpuTier::Scalar);
            assert_eq!(r_act.region_idx, out.region_idx);
            assert_eq!(r_sca.region_idx, out.region_idx);
            for i in 0..2 {
                assert!((z_act[i] - z_ev[i]).abs() < 1e-11);
                assert!((z_sca[i] - z_ev[i]).abs() < 1e-11);
            }
        }
    }

    // 2. Exact boundary region counts `nr = 0, 1, 2, 64, 65, 256, 257, 512, 513` across all 4 modes,
    //    verifying SuperTree activation, k-DOP k, memory_report, wcet_bounds, AMAC-12, and Scalar parity.
    let make_empty_sol = || ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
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
    for mode in [
        IndexMode::ParetoSlim,
        IndexMode::MaxSpeed,
        IndexMode::UltraSlim,
        IndexMode::TondelOhdd,
    ] {
        let idx0 =
            ExactSearchIndex::build(&make_empty_sol(), None, &IndexBuildConfig::for_mode(mode))
                .expect("nr=0 build");
        assert!(idx0.super_tree().is_none());
        assert_eq!(idx0.wcet_bounds().n_regions, 0);
        let (res0, _) = idx0.eval_single(&[0.0, 0.0]);
        assert_eq!(res0.region_idx, None);
    }

    for &nr in &[1usize, 2, 64, 65, 256, 257, 512, 513] {
        let sol = make_oblique_partition_exact(nr, 2, 2);
        // Build 16 query points inside `[-1, 1]^2` to exercise `eval_batch_amac` (`n_queries >= 12`).
        let mut batch_th = Vec::with_capacity(16 * 2);
        for q in 0..16 {
            let r = (q * nr) / 16;
            let c = sol.region_cheb_center(r);
            batch_th.extend_from_slice(c);
        }

        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::MaxSpeed,
            IndexMode::UltraSlim,
            IndexMode::TondelOhdd,
        ] {
            // Skip duplicate default heavy 12k-probe build in debug mode for UltraSlim@513 while
            // still verifying ParetoSlim@513 and MaxSpeed@257 with real default auto probes!
            let mut cfg = IndexBuildConfig::for_mode(mode);
            if cfg!(debug_assertions) && mode == IndexMode::UltraSlim && nr == 513 {
                cfg.n_offline_probes = 1_024;
            }
            if cfg!(debug_assertions) && mode == IndexMode::MaxSpeed && nr >= 512 {
                cfg.n_offline_probes = 1_024;
            }
            let idx = ExactSearchIndex::build(&sol, None, &cfg)
                .unwrap_or_else(|e| panic!("mode={mode:?} nr={nr}: {e}"));

            let expect_st = match mode {
                IndexMode::ParetoSlim | IndexMode::UltraSlim => nr > 512,
                IndexMode::MaxSpeed => nr > 256,
                IndexMode::TondelOhdd => false,
            };
            assert_eq!(
                idx.super_tree().is_some(),
                expect_st,
                "mode={mode:?} nr={nr} super_tree mismatch"
            );

            let exp_k = if mode == IndexMode::TondelOhdd || nr <= 64 {
                2
            } else if nr <= 256 {
                8
            } else if nr <= 512 {
                12
            } else {
                16
            };
            assert_eq!(
                idx.kdop_bvh().unwrap().k,
                exp_k,
                "mode={mode:?} nr={nr} k mismatch"
            );

            let mem = idx.memory_report();
            let wb = idx.wcet_bounds();
            assert_eq!(wb.n_regions, nr);
            assert_eq!(wb.mode, mode);
            if expect_st {
                assert!(mem.super_tree_bytes > 0);
            } else {
                assert_eq!(mem.super_tree_bytes, 0);
            }

            // Minor #2: `MaxSpeed` must NOT pre-allocate `t1_seen`/`t1_rejected` (8 KiB) when
            // `super_tree` is absent (`nr <= 256`), and MUST allocate them once `super_tree` is built.
            if mode == IndexMode::MaxSpeed {
                let ws_chk = idx.make_workspace();
                assert_eq!(ws_chk.t1_seen.is_allocated(), expect_st);
                assert_eq!(ws_chk.t1_rejected.is_allocated(), expect_st);
            }

            // AMAC-12 active vs Scalar parity (exercises live AMAC on MaxSpeed nr=257 & ParetoSlim nr=513).
            let mut z_a = vec![0.0f64; 16 * 2];
            let mut r_a = vec![u32::MAX; 16];
            let mut z_s = vec![0.0f64; 16 * 2];
            let mut r_s = vec![u32::MAX; 16];
            idx.eval_batch_amac(&batch_th, &mut z_a, Some(&mut r_a));
            idx.eval_batch_amac_with_tier(&batch_th, &mut z_s, Some(&mut r_s), CpuTier::Scalar);
            assert_eq!(
                r_a, r_s,
                "AMAC Scalar parity mismatch mode={mode:?} nr={nr}"
            );
            for q in 0..16 {
                let want_r = ((q * nr) / 16) as u32;
                assert_eq!(
                    r_a[q], want_r,
                    "AMAC center miss mode={mode:?} nr={nr} q={q}"
                );
                for i in 0..2 {
                    assert!((z_a[q * 2 + i] - z_s[q * 2 + i]).abs() < 1e-12);
                }
            }
        }
    }

    // 3. `NaN`, `+Inf`, and `-Inf` Chebyshev radii MUST sink to the bottom in `ParetoHotAtlas`
    //    (both `k_hot == nr` and `k_hot < nr`) and NEVER hijack L3-Hot slot 0!
    let mut sol_nan = make_oblique_partition_exact(20, 2, 2);
    for r in 0..20 {
        sol_nan.cheb_radii_norm[r] = 0.01 * ((r + 1) as f64);
    }
    sol_nan.cheb_radii_norm[0] = f64::NAN;
    sol_nan.cheb_radii_norm[1] = f64::INFINITY;
    sol_nan.cheb_radii_norm[2] = f64::NEG_INFINITY;
    // Largest finite radius is region 19 (`0.20`).
    let idx_all = ExactSearchIndex::build(&sol_nan, None, &IndexBuildConfig::default())
        .expect("build NaN-radii full hot");
    let hot_all = idx_all.hot_atlas();
    assert_eq!(
        hot_all.orig_reg[0], 19,
        "largest finite region must take L3-Hot slot 0"
    );
    assert_eq!(hot_all.orig_reg[1], 18);
    // All three non-finite regions (0, 1, 2) must be at the tail in ascending index order!
    assert_eq!(&hot_all.orig_reg[17..20], &[0u32, 1, 2]);

    let mut cfg_sub = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    cfg_sub.hot_k = Some(5);
    cfg_sub.threads = 1;
    let idx_sub = ExactSearchIndex::build(&sol_nan, None, &cfg_sub).expect("build NaN-radii top-5");
    let hot_sub = idx_sub.hot_atlas();
    assert_eq!(&hot_sub.orig_reg[..5], &[19u32, 18, 17, 16, 15]);
    for &bad_r in &[0usize, 1, 2] {
        assert_eq!(
            hot_sub.orig_to_slot[bad_r],
            u32::MAX,
            "non-finite radius region {bad_r} must be excluded from Top-5 HotAtlas"
        );
    }
}

#[test]
#[ignore]
fn bench_v101_init_and_query_matrix() {
    use crate::index::{IndexBuildConfig, IndexMode};

    println!(
        "\n=== BENCH 1: 2D Polygon Projection QP (AxesOnly vs Decoupled k-DOP vs MaxSpeed) ==="
    );
    println!(
        "{:>5} | {:>4} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7}",
        "nr",
        "k_PS",
        "ax_ev_ns",
        "PS_ev_ns",
        "ax_ix_ns",
        "PS_ix_ns",
        "MS_ix_ns",
        "PS_ms",
        "wc_ax",
        "wc_PS"
    );
    for &k_sides in &[25usize, 37, 51, 71, 150, 250, 300] {
        let (raw, sol) = make_polygon_projection_mpqp(k_sides);
        let nr = sol.n_regions;
        let online = OnlineSolver::from_raw(&raw).unwrap();

        let mut cfg_ax = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg_ax.kdop_k = 2;
        let ev_ax = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::AllowOnlineFallback,
            Some(online.clone()),
            1e-7,
            0.0,
            cfg_ax,
        );

        let t0 = Instant::now();
        let ev_ps = ExplicitEvaluator::from_table(sol.clone(), Some(online.clone()));
        let ps_ms = t0.elapsed().as_secs_f64() * 1e3;

        let ev_ms = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::AllowOnlineFallback,
            Some(online.clone()),
            1e-7,
            0.0,
            IndexBuildConfig::for_mode(IndexMode::MaxSpeed),
        );

        let nq = 2048usize;
        let mut pts = Vec::with_capacity(nq * 2);
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..nq {
            for _ in 0..2 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                pts.push(-1.98 + 3.96 * u);
            }
        }
        let mut z = [0.0f64; 2];
        let mut ws = OnlineWorkspace::new(2, k_sides);

        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ax.evaluate_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut ws);
        }
        let ax_ev_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ps.evaluate_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut ws);
        }
        let ps_ev_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_ax.index().make_workspace();
        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ax
                .index()
                .eval_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut iws);
        }
        let ax_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_ps.index().make_workspace();
        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ps
                .index()
                .eval_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut iws);
        }
        let ps_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_ms.index().make_workspace();
        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ms
                .index()
                .eval_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut iws);
        }
        let ms_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let wc_ax = ev_ax.index().certify_static_wcet(64).cert_max_bvh_cands;
        let wc_ps = ev_ps.index().certify_static_wcet(64).cert_max_bvh_cands;

        println!(
            "{:>5} | {:>4} | {:>8.1} | {:>8.1} | {:>8.1} | {:>8.1} | {:>8.1} | {:>8.3} | {:>7} | {:>7}",
            nr,
            ev_ps.index().kdop_bvh().unwrap().k,
            ax_ev_ns,
            ps_ev_ns,
            ax_ix_ns,
            ps_ix_ns,
            ms_ix_ns,
            ps_ms,
            wc_ax,
            wc_ps
        );
    }

    println!("\n=== BENCH 2: 4D / 6D / 8D Rotated Partitions (AxesOnly vs Decoupled k-DOP) ===");
    println!(
        "{:>4} | {:>4} | {:>4} | {:>8} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9} | {:>6} | {:>6}",
        "dim",
        "nr",
        "k_PS",
        "ax_ms",
        "PS_ms",
        "ax_ev_ns",
        "PS_ev_ns",
        "ax_ix_ns",
        "PS_ix_ns",
        "wc_ax",
        "wc_PS"
    );
    let cases: &[(usize, &[usize])] = &[
        (4, &[3, 3, 3, 3]),             // 81
        (4, &[4, 3, 3, 4]),             // 144
        (4, &[4, 4, 4, 4]),             // 256
        (4, &[5, 5, 5, 4]),             // 500
        (6, &[3, 2, 2, 2, 2, 2]),       // 96
        (6, &[3, 3, 2, 2, 2, 2]),       // 144
        (6, &[3, 3, 3, 3, 3, 2]),       // 486
        (8, &[3, 2, 2, 2, 2, 2, 1, 1]), // 96
        (8, &[2, 2, 2, 2, 2, 2, 2, 2]), // 256
        (8, &[4, 2, 2, 2, 2, 2, 2, 2]), // 512
    ];
    for &(p, sides) in cases {
        let (sol, q, cube_half) = make_rotated_grid_partition(p, sides);
        let nr = sol.n_regions;

        let mut cfg_ax = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg_ax.kdop_k = p;
        let t0 = Instant::now();
        let ev_ax = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            cfg_ax,
        );
        let ax_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let ev_ps = ExplicitEvaluator::new(sol.clone());
        let ps_ms = t1.elapsed().as_secs_f64() * 1e3;

        let nq = 1024usize;
        let mut pts = vec![0.0f64; nq * p];
        let mut u = vec![0.0f64; p];
        let mut seed = 0x8888_7777_6666_5555u64 ^ (nr as u64);
        for qi in 0..nq {
            for uj in &mut u {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let rnd = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                *uj = (-0.98 + 1.96 * rnd) * cube_half;
            }
            for j in 0..p {
                for col in 0..p {
                    pts[qi * p + col] += q[j * p + col] * u[j];
                }
            }
        }
        let mut z = [0.0f64; 2];
        let mut ws = OnlineWorkspace::new(2, 0);

        let t = Instant::now();
        for qi in 0..nq {
            let out = ev_ax.evaluate_into(&pts[qi * p..(qi + 1) * p], &mut z, &mut ws);
            assert_eq!(out.status, EvalStatus::HitExplicit);
        }
        let ax_ev_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let t = Instant::now();
        for qi in 0..nq {
            let out = ev_ps.evaluate_into(&pts[qi * p..(qi + 1) * p], &mut z, &mut ws);
            assert_eq!(out.status, EvalStatus::HitExplicit);
        }
        let ps_ev_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_ax.index().make_workspace();
        let t = Instant::now();
        for qi in 0..nq {
            let res = ev_ax
                .index()
                .eval_into(&pts[qi * p..(qi + 1) * p], &mut z, &mut iws);
            assert!(res.region_idx.is_some());
        }
        let ax_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_ps.index().make_workspace();
        let t = Instant::now();
        for qi in 0..nq {
            let res = ev_ps
                .index()
                .eval_into(&pts[qi * p..(qi + 1) * p], &mut z, &mut iws);
            assert!(res.region_idx.is_some());
        }
        let ps_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let wc_ax = ev_ax.index().certify_static_wcet(64).cert_max_bvh_cands;
        let wc_ps = ev_ps.index().certify_static_wcet(64).cert_max_bvh_cands;

        println!(
            "{:>4} | {:>4} | {:>4} | {:>8.3} | {:>8.3} | {:>9.1} | {:>9.1} | {:>9.1} | {:>9.1} | {:>6} | {:>6}",
            p,
            nr,
            ev_ps.index().kdop_bvh().unwrap().k,
            ax_ms,
            ps_ms,
            ax_ev_ns,
            ps_ev_ns,
            ax_ix_ns,
            ps_ix_ns,
            wc_ax,
            wc_ps
        );
    }

    println!("\n=== BENCH 3: Smoothness Sweep (nr = 51..3000 across ParetoSlim / MaxSpeed / UltraSlim) ===");
    println!(
        "{:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>9}",
        "nr", "PS_ms", "MS_ms", "US_ms", "PS_ix_ns", "MS_ix_ns", "US_ix_ns", "MS_amac_ns"
    );
    for &nr in &[
        51usize, 64, 65, 75, 103, 143, 256, 257, 300, 500, 512, 513, 600, 1000, 1024, 1025, 2000,
        3000,
    ] {
        let sol = make_oblique_partition_exact(nr, 2, 6);

        let t0 = Instant::now();
        let ev_ps = ExplicitEvaluator::new(sol.clone());
        let ps_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let ev_ms = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            IndexBuildConfig::for_mode(IndexMode::MaxSpeed),
        );
        let ms_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        let ev_us = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            IndexBuildConfig::for_mode(IndexMode::UltraSlim),
        );
        let us_ms = t2.elapsed().as_secs_f64() * 1e3;

        let nq = 2048usize;
        let mut pts = Vec::with_capacity(nq * 2);
        let mut seed = 0x1111_2222_3333_4444u64 ^ (nr as u64);
        for _ in 0..nq {
            for _ in 0..2 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                pts.push(-0.998 + 1.996 * u);
            }
        }
        let mut z = [0.0f64; 6];

        let mut iws = ev_ps.index().make_workspace();
        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ps
                .index()
                .eval_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut iws);
        }
        let ps_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_ms.index().make_workspace();
        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_ms
                .index()
                .eval_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut iws);
        }
        let ms_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut iws = ev_us.index().make_workspace();
        let t = Instant::now();
        for q in 0..nq {
            let _ = ev_us
                .index()
                .eval_into(&pts[q * 2..(q + 1) * 2], &mut z, &mut iws);
        }
        let us_ix_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);

        let mut z_all = vec![0.0f64; nq * 6];
        let mut r_all = vec![u32::MAX; nq];
        let t = Instant::now();
        ev_ms
            .index()
            .eval_batch_amac(&pts, &mut z_all, Some(&mut r_all));
        let ms_amac_ns = t.elapsed().as_secs_f64() * 1e9 / (nq as f64);
        assert!(r_all.iter().all(|&r| (r as usize) < nr));

        println!(
            "{:>5} | {:>8.3} | {:>8.3} | {:>8.3} | {:>8.1} | {:>8.1} | {:>8.1} | {:>9.1}",
            nr, ps_ms, ms_ms, us_ms, ps_ix_ns, ms_ix_ns, us_ix_ns, ms_amac_ns
        );
    }
}
