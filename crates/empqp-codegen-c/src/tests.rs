//! Unit tests for `empqp-codegen-c` validation, formatting, BVH/FBBT geometry, and WCET accounting.

use empqp_core::types::{
    ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveSettings, SolveStatus, R_MIN,
};
use empqp_offline::solve_with_settings;

use empqp_online::{EvalStatus, ExplicitEvaluator, OnlineWorkspace};

use crate::{
    generate_c99, validate_prefix, write_c99_files, CodegenBoundaryPolicy, CodegenError,
    CodegenIndexMode, CodegenOptions, OhddCodegenConfig, ScalarType, BVH_STACK_CAP,
    META_STRUCT_BYTES, OHDD_MAX_DEPTH_LIMIT, OHDD_MAX_DUAL_BRANCHES_LIMIT,
};

fn make_simple_2d_qp() -> MpqpRaw {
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

fn solve_simple() -> ExplicitSolution {
    let raw = make_simple_2d_qp();
    let sol = solve_with_settings(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 5);
    sol
}

#[test]
fn test_prefix_validation() {
    assert!(validate_prefix("empqp_ctrl").is_ok());
    assert!(validate_prefix("A0_ctrl_99").is_ok());
    assert!(validate_prefix("X").is_ok());

    for bad in [
        "",
        "0ctrl",
        "bad-name",
        "bad space",
        "_A0_ctrl_99",
        "_",
        "__ctrl",
        "a__b",
        "a_",
        "int",
        "return",
        "double",
        "float",
        "_Bool",
        "empqp_cg",
        "EMPQP_CG",
        "Empqp_Cg",
    ] {
        assert!(
            matches!(validate_prefix(bad), Err(CodegenError::InvalidPrefix(_))),
            "expected InvalidPrefix for '{bad}'"
        );
    }
    assert!(matches!(
        validate_prefix(&"a".repeat(65)),
        Err(CodegenError::InvalidPrefix(_))
    ));
}

#[test]
fn test_option_and_solution_validation() {
    let sol = solve_simple();

    // Invalid leaf size & tol.
    let err_leaf = generate_c99(&sol, &CodegenOptions::default().with_max_bvh_leaf_size(0));
    assert!(matches!(err_leaf, Err(CodegenError::InvalidOption(_))));

    let err_tol = generate_c99(&sol, &CodegenOptions::default().with_tol_override(-1.0));
    assert!(matches!(err_tol, Err(CodegenError::InvalidOption(_))));

    let err_nan_tol = generate_c99(&sol, &CodegenOptions::default().with_tol_override(f64::NAN));
    assert!(matches!(err_nan_tol, Err(CodegenError::InvalidOption(_))));

    // Invalid output_indices.
    let err_empty_out = generate_c99(&sol, &CodegenOptions::default().with_output_indices(vec![]));
    assert!(matches!(
        err_empty_out,
        Err(CodegenError::InvalidOutputIndices(_))
    ));

    let err_oob_out = generate_c99(
        &sol,
        &CodegenOptions::default().with_output_indices(vec![0, sol.n]),
    );
    assert!(matches!(
        err_oob_out,
        Err(CodegenError::InvalidOutputIndices(_))
    ));

    // Empty solution.
    let mut empty = sol.clone();
    empty.n_regions = 0;
    assert!(matches!(
        generate_c99(&empty, &CodegenOptions::default()),
        Err(CodegenError::EmptySolution)
    ));

    // Missing primal laws.
    let mut no_laws = sol.clone();
    no_laws.f_z.clear();
    assert!(matches!(
        generate_c99(&no_laws, &CodegenOptions::default()),
        Err(CodegenError::MissingPrimalLaws)
    ));

    // Non-finite halfspace rejected.
    let mut bad_nan = sol.clone();
    bad_nan.b_reg[0] = f64::NAN;
    assert!(matches!(
        generate_c99(&bad_nan, &CodegenOptions::default()),
        Err(CodegenError::NonFiniteValue {
            field: "b_reg",
            index: 0
        })
    ));

    // Non-finite primal law rejected.
    let mut bad_law = sol.clone();
    bad_law.g_z[0] = f64::INFINITY;
    assert!(matches!(
        generate_c99(&bad_law, &CodegenOptions::default()),
        Err(CodegenError::NonFiniteValue {
            field: "primal_law",
            index: 0
        })
    ));

    // F32 overflow rejected.
    let mut big_law = sol.clone();
    big_law.g_z[0] = 1.0e100;
    assert!(matches!(
        generate_c99(
            &big_law,
            &CodegenOptions::default()
                .with_index_mode(CodegenIndexMode::Bvh)
                .with_scalar(ScalarType::F32)
        ),
        Err(CodegenError::ScalarOverflow { field: "g_hat", .. })
    ));
}

#[test]
fn test_misra_zero_heap_zero_libm_contracts() {
    let sol = solve_simple();

    for scalar in [ScalarType::F64, ScalarType::F32] {
        let opts = CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("ecu_mpc")
            .with_scalar(scalar)
            .with_output_indices(vec![0]);
        let gen = generate_c99(&sol, &opts).unwrap();

        // Only <stddef.h> and <stdint.h> allowed; zero <stdlib.h>/<math.h>/malloc/fma.
        for src in [&gen.header_h, &gen.source_c] {
            assert!(!src.contains("<stdlib.h>"));
            assert!(!src.contains("<math.h>"));
            assert!(!src.contains("<string.h>"));
            assert!(!src.contains("<stdio.h>"));
            assert!(!src.contains("malloc"));
            assert!(!src.contains("free("));
            assert!(!src.contains("fma("));
            assert!(!src.contains("fmaf("));
            assert!(!src.contains("NaN"));
            assert!(!src.contains("inf"));
            assert!(!src.contains("INFINITY"));
        }

        assert!(gen.header_h.contains("#include <stddef.h>"));
        assert!(gen.header_h.contains("#include <stdint.h>"));
        assert!(gen.header_h.contains("EMPQP_CG_OK            = 0"));
        assert!(gen.header_h.contains("EMPQP_CG_THIN          = 1"));
        assert!(gen.header_h.contains("EMPQP_CG_OUT_OF_DOMAIN = 2"));
        assert!(gen.header_h.contains("EMPQP_CG_NOT_FOUND     = 3"));
        assert!(gen.header_h.contains("EMPQP_CG_ERR_NULL      = -1"));
        assert!(gen.header_h.contains("ecu_mpc_eval_with_jacobian"));
        assert!(gen.header_h.contains("ecu_mpc_locate"));
        assert!(gen.header_h.contains("ecu_mpc_sa_scalar_size"));

        // Verify WCET report consistency.
        let w = &gen.wcet;
        assert_eq!(w.n_regions, sol.n_regions);
        assert_eq!(w.n_halfspaces, sol.n_halfspaces());
        assert_eq!(w.n_out, 1);
        assert!(w.max_bvh_depth >= 1 && w.max_bvh_depth < BVH_STACK_CAP);
        assert!(w.worst_case_halfspace_dots <= w.n_halfspaces);
        assert!(
            w.flash_bytes_total > w.flash_bytes_bvh + w.flash_bytes_halfspaces + w.flash_bytes_laws
        );
        let expected_domain = 4 * sol.p * scalar.size_bytes() + META_STRUCT_BYTES;
        assert_eq!(
            w.flash_bytes_total,
            expected_domain + w.flash_bytes_bvh + w.flash_bytes_halfspaces + w.flash_bytes_laws
        );
    }
}

#[test]
fn test_output_projection_saves_law_flash() {
    let sol = solve_simple();
    let full = generate_c99(
        &sol,
        &CodegenOptions::default().with_index_mode(CodegenIndexMode::Bvh),
    )
    .unwrap();
    let proj = generate_c99(
        &sol,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_output_indices(vec![0]),
    )
    .unwrap();

    assert_eq!(full.wcet.n_out, 2);
    assert_eq!(proj.wcet.n_out, 1);
    assert_eq!(full.wcet.flash_bytes_laws, 2 * proj.wcet.flash_bytes_laws);
    assert!(proj.wcet.flash_bytes_total < full.wcet.flash_bytes_total);
}

#[test]
fn test_zero_halfspace_unconstrained_region() {
    // Edge case: single unconstrained region with 0 halfspaces must still emit valid non-zero C99 arrays.
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.5, -0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let gen = generate_c99(
        &sol,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("uncon"),
    )
    .unwrap();
    assert_eq!(gen.wcet.n_regions, 1);
    assert_eq!(gen.wcet.n_halfspaces, 0);
    assert_eq!(gen.wcet.max_bvh_depth, 1);
    assert!(!gen.source_c.contains("[0U] ="));
    assert!(gen.source_c.contains("s_uncon_a_hat[2U] ="));
    assert!(gen.source_c.contains("s_uncon_b_hat[1U] ="));
}

#[test]
fn test_write_c99_files_roundtrip() {
    let sol = solve_simple();
    let dir = std::env::temp_dir().join(format!("empqp_codegen_unit_{}", std::process::id()));
    let opts = CodegenOptions::default().with_prefix("disk_ctrl");
    let gen = write_c99_files(&sol, &opts, &dir).unwrap();
    let h_disk = std::fs::read_to_string(dir.join("disk_ctrl.h")).unwrap();
    let c_disk = std::fs::read_to_string(dir.join("disk_ctrl.c")).unwrap();
    assert_eq!(h_disk, gen.header_h);
    assert_eq!(c_disk, gen.source_c);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_wcet_worst_case_flops_adversarial_counterexamples() {
    // Counterexample 1: 1 unconstrained F64 region (p=2, n=2) -> must bound adaptive 106-bit EFT path (>= 68 FLOPs).
    let sol1 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let g1 = generate_c99(
        &sol1,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("wcet_f64"),
    )
    .unwrap();
    assert!(
        g1.wcet.worst_case_flops >= 68,
        "F64 unconstrained WCET FLOPs {} < 68",
        g1.wcet.worst_case_flops
    );
    assert!(
        g1.wcet.stack_bytes_est >= 256 + 16 + 384,
        "stack_bytes_est {} too low",
        g1.wcet.stack_bytes_est
    );

    // Counterexample 2: 4 overlapping F32 regions (p=2, n=1, leaf_cap=1 -> 3 overlapping internal nodes + 4 overlapping regions).
    let sol4 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 4,
        region_halfspace_offsets: vec![0, 1, 2, 3, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0, 1.0, 1.0, 1.0],
        cheb_centers: vec![0.0; 8],
        cheb_radii_norm: vec![1.0; 4],
        region_flags: vec![0; 4],
        active_offsets: vec![0, 0, 0, 0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        g_z: vec![0.0; 4],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let g4 = generate_c99(
        &sol4,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("wcet_f32")
            .with_scalar(ScalarType::F32)
            .with_max_bvh_leaf_size(1),
    )
    .unwrap();
    assert!(
        g4.wcet.worst_case_flops >= 96,
        "4 overlapping F32 regions WCET FLOPs {} < 96",
        g4.wcet.worst_case_flops
    );
}

#[test]
fn test_f32_fbbt_lp_counterexamples_a_and_b() {
    // Counterexample A: p=1, theta_center=[1e5], theta_scale=[0.012], F32, 0-halfspace region
    // queried at exact f32-rounded corner 100_000.015625f -> leaf_bounds must contain its t_hat!
    let sol_a = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![100_000.0],
        theta_scale: vec![0.012],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![100_000.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0],
        g_z: vec![-100_000.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let opts_a = CodegenOptions::default()
        .with_index_mode(CodegenIndexMode::Bvh)
        .with_prefix("ce_a")
        .with_scalar(ScalarType::F32);
    let prep_a = crate::bvh::PreparedController::build(&sol_a, &opts_a).unwrap();
    let corner: f32 = 100_000.0_f32 + 1.0_f32 / 64.0_f32;
    assert!(corner as f64 >= prep_a.dom_lo_pad[0] && corner as f64 <= prep_a.dom_hi_pad[0]);
    let t_hat = (corner - prep_a.theta_center[0] as f32) * (prep_a.theta_inv_scale[0] as f32);
    assert!(
        (t_hat as f64) >= prep_a.leaf_bounds()[0] && (t_hat as f64) <= prep_a.leaf_bounds()[1],
        "Counterexample A failed: t_hat={t_hat} not in [{}, {}]",
        prep_a.leaf_bounds()[0],
        prep_a.leaf_bounds()[1]
    );

    // Counterexample B: oblique F32 halfspace with small a_0 = 1e-5 must not over-tighten th0.
    let sol_b = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0e-5, 1.0, 0.0, -1.0],
        b_reg: vec![0.0, 0.0],
        cheb_centers: vec![-0.5, 0.0],
        cheb_radii_norm: vec![1.0e-5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 1.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let opts_b = CodegenOptions::default()
        .with_index_mode(CodegenIndexMode::Bvh)
        .with_prefix("ce_b")
        .with_scalar(ScalarType::F32);
    let prep_b = crate::bvh::PreparedController::build(&sol_b, &opts_b).unwrap();
    // At (th0 = 0.9f, th1 = 0.0f), a_hat dot t_hat - b_hat = 1e-5 * 0.9 = 9e-6 <= tol (1e-5).
    // So leaf_bounds along axis 0 must include 0.9!
    assert!(
        prep_b.leaf_bounds()[0] <= -0.9 && prep_b.leaf_bounds()[1] >= 0.9,
        "Counterexample B over-tightened axis 0: [{}, {}]",
        prep_b.leaf_bounds()[0],
        prep_b.leaf_bounds()[1]
    );
}

#[test]
fn test_full_106bit_g_hat_eft_centering() {
    // Huge parameter offset c_eff = [1e10, 0.0] (exact integer < 2^34) and f_z = [1 + 2^-45, 0]
    // (exact binary float), g_z = -1e10 (exact). Exact g_z + f_z * c_eff = 1e10 * 2^-45 requires
    // 79 bits of intermediate precision (naive 53-bit loses ~26 bits -> ~1e-6 error), while full
    // 106-bit EFT recovers exact g_local = (1e10 * 2^-45) + f_z * mid0 to < 1e-15.
    let c0 = 1.0e10_f64;
    let delta_f = 2.0_f64.powi(-45);
    let f0 = 1.0_f64 + delta_f;
    let sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![c0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        // Restrict th0 to [c0, c0 + 1.0] so mid_hat[0] ≈ 0.5 != 0.0.
        a_reg: vec![1.0, 0.0, -1.0, 0.0],
        b_reg: vec![c0 + 1.0, -c0],
        cheb_centers: vec![c0 + 0.5, 0.0],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![f0, 0.0],
        g_z: vec![-c0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let opts = CodegenOptions::default()
        .with_index_mode(CodegenIndexMode::Bvh)
        .with_prefix("eft_ctr");
    let prep = crate::bvh::PreparedController::build(&sol, &opts).unwrap();
    let mid0 = 0.5 * (prep.leaf_bounds()[0] + prep.leaf_bounds()[1]);
    let expected = (c0 * delta_f) + (f0 * mid0);
    let g_hat_0 = prep.laws[prep.p];
    assert!(
        (g_hat_0 - expected).abs() <= 1.0e-15,
        "106-bit g_hat centering error: got {}, expected {}, diff={:.3e}",
        g_hat_0,
        expected,
        (g_hat_0 - expected).abs()
    );
}

#[test]
fn test_domain_overflow_and_hypot_norm_bounds() {
    // 1. Domain pad overflow near f64::MAX must return ScalarOverflow cleanly.
    let sol_ovf = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![1.0e308],
        theta_scale: vec![1.0e308],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![1.0e308],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    assert!(matches!(
        generate_c99(&sol_ovf, &CodegenOptions::default().with_prefix("ovf_dom")),
        Err(CodegenError::ScalarOverflow { .. })
    ));

    // 2. Huge halfspace normal (1e200, where squaring overflows f64::MAX) must normalize cleanly via max_abs hypot!
    let sol_hypot = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 1,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 1],
        a_reg: vec![3.0e200, 4.0e200],
        b_reg: vec![5.0e200],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let prep = crate::bvh::PreparedController::build(
        &sol_hypot,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("hypot_ok"),
    )
    .unwrap();
    match &prep.halfspaces {
        crate::bvh::HalfspaceStorage::Flat { a_hat, b_hat } => {
            assert!((a_hat[0] - 0.6).abs() < 1e-14);
            assert!((a_hat[1] - 0.8).abs() < 1e-14);
            assert!((b_hat[0] - 1.0).abs() < 1e-14);
        }
        crate::bvh::HalfspaceStorage::Indexed { planes, .. } => {
            assert!((planes[0].abs() - 0.6).abs() < 1e-14);
            assert!((planes[1].abs() - 0.8).abs() < 1e-14);
            assert!((planes[2].abs() - 1.0).abs() < 1e-14);
        }
    }
}

fn make_box_qp_9cr() -> MpqpRaw {
    // 2D separable box QP -> exact 9 critical regions (interior, 4 edges, 4 corners).
    MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![1.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; 8],
        thmin: vec![-2.0, -2.0],
        thmax: vec![2.0, 2.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

fn make_4d_multiregion_qp() -> MpqpRaw {
    let n = 5usize;
    let p = 4usize;
    let m = 14usize;
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.6 + 0.15 * (i as f64);
        for j in (i + 1)..n {
            let v = if (i + j).is_multiple_of(2) {
                0.25
            } else {
                -0.2
            };
            h[i * n + j] = v;
            h[j * n + i] = v;
        }
    }
    let f_th = vec![
        -1.6, 0.4, -0.2, 0.1, 0.3, -1.7, 0.5, -0.2, -0.2, 0.4, -1.8, 0.3, 0.1, -0.3, 0.4, -1.6,
        -0.5, -0.4, 0.6, 0.5,
    ];
    let mut a = vec![0.0; m * n];
    let mut b = vec![0.0; m];
    let mut b_th = vec![0.0; m * p];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        b[2 * i] = 0.75;
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i + 1] = 0.75;
    }
    let extra: [([f64; 5], f64, [f64; 4]); 4] = [
        ([1.0, 1.0, 0.0, 0.0, 0.5], 1.0, [0.15, -0.1, 0.05, 0.0]),
        ([0.0, 1.0, 1.0, 0.0, -0.5], 1.0, [-0.1, 0.15, 0.0, 0.05]),
        ([0.0, 0.0, 1.0, 1.0, 0.5], 1.0, [0.0, -0.1, 0.15, -0.05]),
        ([1.0, -1.0, 1.0, -1.0, 0.0], 1.1, [0.05, 0.05, -0.05, -0.05]),
    ];
    for (k, (row, rhs, bt)) in extra.iter().enumerate() {
        let r = 2 * n + k;
        a[r * n..(r + 1) * n].copy_from_slice(row);
        b[r] = *rhs;
        b_th[r * p..(r + 1) * p].copy_from_slice(bt);
    }
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h,
        f: vec![0.05, -0.04, 0.02, -0.03, 0.01],
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.2; p],
        thmax: vec![1.2; p],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

fn simulate_leaf_violation(
    prep: &crate::bvh::PreparedController,
    pos: usize,
    t_hat: &[f64],
    cutoff: f64,
    q: &impl Fn(f64) -> f64,
) -> Option<f64> {
    let p = prep.p;
    let hs_s = prep.hs_offsets[pos] as usize;
    let hs_e = prep.hs_offsets[pos + 1] as usize;
    if hs_s == hs_e {
        return if 0.0 <= cutoff { Some(0.0) } else { None };
    }
    let mut max_v = 0.0;
    for h in hs_s..hs_e {
        let v = match &prep.halfspaces {
            crate::bvh::HalfspaceStorage::Indexed {
                planes,
                hs_refs,
                ref_u16,
            } => {
                let (mask, sign) = if *ref_u16 {
                    (0x7FFFu32, 0x8000u32)
                } else {
                    (0x7FFF_FFFFu32, 0x8000_0000u32)
                };
                let href = hs_refs[h];
                let pid = (href & mask) as usize;
                let pl = &planes[pid * (p + 1)..(pid + 1) * (p + 1)];
                let mut dot = 0.0;
                for j in 0..p {
                    dot = q(dot + q(pl[j] * t_hat[j]));
                }
                if (href & sign) != 0 {
                    q(pl[p] - dot)
                } else {
                    q(dot - pl[p])
                }
            }
            crate::bvh::HalfspaceStorage::Flat { a_hat, b_hat } => {
                let mut dot = 0.0;
                for j in 0..p {
                    dot = q(dot + q(a_hat[h * p + j] * t_hat[j]));
                }
                q(dot - b_hat[h])
            }
        };
        if !(v <= cutoff) {
            return None;
        }
        if h == hs_s || v > max_v {
            max_v = v;
        }
    }
    Some(max_v)
}

/// Pure-Rust mirror of the emitted C99 `TondelOhdd` runtime (exact `f64` or `f32` arithmetic)
/// so local Windows unit tests verify numerical parity even when `gcc` is absent.
fn simulate_ohdd_c99(
    prep: &crate::bvh::PreparedController,
    theta: &[f64],
) -> (i32, Option<usize>, Vec<f64>) {
    use crate::bvh::{HalfspaceStorage, PreparedIndex};
    let PreparedIndex::TondelOhdd(ohdd) = &prep.index else {
        panic!("expected TondelOhdd");
    };
    let p = prep.p;
    let is_f32 = prep.scalar == ScalarType::F32;
    let q = |x: f64| -> f64 {
        if is_f32 {
            (x as f32) as f64
        } else {
            x
        }
    };

    let mut t_hat = vec![0.0; p];
    for j in 0..p {
        let tj = q(theta[j]);
        if !(tj >= prep.dom_lo_pad[j] && tj <= prep.dom_hi_pad[j]) {
            return (2, None, vec![0.0; prep.n_out]); // OUT_OF_DOMAIN
        }
        t_hat[j] = q(q(tj - prep.theta_center[j]) * prep.theta_inv_scale[j]);
    }

    let mut found = false;
    let mut best_r = usize::MAX;
    let mut best_viol = 0.0;

    let scan_leaf =
        |leaf_idx: usize, found: &mut bool, best_r: &mut usize, best_viol: &mut f64| -> bool {
            let off = ohdd.leaf_offs[leaf_idx] as usize;
            let end = ohdd.leaf_offs[leaf_idx + 1] as usize;
            for &ru in &ohdd.leaf_regs[off..end] {
                let r = ru as usize;
                let cutoff = if !*found {
                    prep.tol
                } else {
                    q(*best_viol + prep.tie_eps).min(prep.tol)
                };
                let Some(v) = simulate_leaf_violation(prep, r, &t_hat, cutoff, &q) else {
                    continue;
                };
                if !*found {
                    *found = true;
                    *best_r = r;
                    *best_viol = v;
                } else {
                    let dv = q(v - *best_viol);
                    if dv < -prep.tie_eps
                        || (dv <= prep.tie_eps && dv >= -prep.tie_eps && r < *best_r)
                    {
                        *best_r = r;
                        *best_viol = v;
                    }
                }
                if *best_viol < prep.strict_cutoff {
                    let iso_b = prep.region_isolated_bits[*best_r >> 3];
                    if (iso_b & (1u8 << (*best_r & 7))) != 0 {
                        return true;
                    }
                }
            }
            false
        };

    let leaf_bit = ohdd.leaf_bit();
    let idx_mask = ohdd.idx_mask();
    let planes: &[f64] = match &prep.halfspaces {
        HalfspaceStorage::Indexed { planes, .. } => planes,
        HalfspaceStorage::Flat { .. } => &[],
    };

    if ohdd.max_depth == 0 {
        scan_leaf(
            (ohdd.root & idx_mask) as usize,
            &mut found,
            &mut best_r,
            &mut best_viol,
        );
    } else if ohdd.max_dual_branches == 0 {
        let mut cur = ohdd.root;
        for _ in 0..ohdd.max_depth {
            if (cur & leaf_bit) != 0 {
                break;
            }
            let nd = ohdd.nodes[cur as usize];
            let pid = nd.plane_id as usize;
            let pl = &planes[pid * (p + 1)..(pid + 1) * (p + 1)];
            let mut dot = 0.0;
            for j in 0..p {
                dot = q(dot + q(pl[j] * t_hat[j]));
            }
            cur = if prep.provably_finite_dots {
                if dot <= pl[p] {
                    nd.left
                } else {
                    nd.right
                }
            } else {
                let s = q(dot - pl[p]);
                if s <= 0.0 {
                    nd.left
                } else {
                    nd.right
                }
            };
        }
        if (cur & leaf_bit) != 0 {
            scan_leaf(
                (cur & idx_mask) as usize,
                &mut found,
                &mut best_r,
                &mut best_viol,
            );
        }
    } else {
        let mut alt_stack = Vec::with_capacity(ohdd.max_depth + 1);
        let mut visited = Vec::with_capacity(1 + ohdd.max_dual_branches);
        alt_stack.push(ohdd.root);
        for _ in 0..ohdd.max_visits {
            if alt_stack.is_empty() || visited.len() > ohdd.max_dual_branches {
                break;
            }
            let mut cur = alt_stack.pop().unwrap();
            for _ in 0..ohdd.max_depth {
                if (cur & leaf_bit) != 0 {
                    break;
                }
                let nd = ohdd.nodes[cur as usize];
                let pid = nd.plane_id as usize;
                let pl = &planes[pid * (p + 1)..(pid + 1) * (p + 1)];
                let mut dot = 0.0;
                for j in 0..p {
                    dot = q(dot + q(pl[j] * t_hat[j]));
                }
                let s = q(dot - pl[p]);
                let (primary, alt, s_abs) = if s <= 0.0 {
                    (nd.left, nd.right, q(-s))
                } else {
                    (nd.right, nd.left, s)
                };
                if s_abs <= ohdd.eps_frag && alt_stack.len() < ohdd.max_depth + 1 {
                    let alt_seen =
                        (alt & leaf_bit) != 0 && visited.contains(&((alt & idx_mask) as usize));
                    if !alt_seen {
                        alt_stack.push(alt);
                    }
                }
                cur = primary;
            }
            if (cur & leaf_bit) == 0 {
                continue;
            }
            let lid = (cur & idx_mask) as usize;
            if visited.contains(&lid) {
                continue;
            }
            visited.push(lid);
            if scan_leaf(lid, &mut found, &mut best_r, &mut best_viol) {
                break;
            }
        }
    }

    if !found {
        return (3, None, vec![0.0; prep.n_out]); // NOT_FOUND
    }
    let mut z = vec![0.0; prep.n_out];
    let mut dt = t_hat.clone();
    if ohdd.emit_region_mid() {
        for j in 0..p {
            dt[j] = q(t_hat[j] - ohdd.region_mid[best_r * p + j]);
        }
    }
    let stride = p + 1;
    let law_base = best_r * prep.n_out * stride;
    for i in 0..prep.n_out {
        let row = &prep.laws[law_base + i * stride..law_base + (i + 1) * stride];
        let mut acc = row[p];
        for j in 0..p {
            acc = q(acc + q(row[j] * dt[j]));
        }
        z[i] = acc;
    }
    let status = if best_viol <= 0.0 { 0 } else { 1 };
    (status, Some(best_r), z)
}

#[test]
fn test_ohdd_option_validation() {
    let sol = solve_simple();
    let bad_cases = [
        OhddCodegenConfig::default().with_max_leaf(0),
        OhddCodegenConfig::default().with_max_nodes(0),
        OhddCodegenConfig::default().with_max_depth(OHDD_MAX_DEPTH_LIMIT + 1),
        OhddCodegenConfig::default().with_max_dual_branches(OHDD_MAX_DUAL_BRANCHES_LIMIT + 1),
        OhddCodegenConfig::default().with_eps_frag(-1.0e-5),
        OhddCodegenConfig::default().with_eps_frag(f64::NAN),
    ];
    for ocfg in bad_cases {
        let opts = CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(ocfg);
        assert!(matches!(
            generate_c99(&sol, &opts),
            Err(CodegenError::InvalidOption(_))
        ));
    }
}

#[test]
fn test_ohdd_misra_contracts_wcet_and_single_leaf() {
    // 1. Single-leaf degenerate 0-halfspace solution must emit 0 `[0U]` arrays and zero unused nodes.
    let sol1 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.5, -0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let g1 = generate_c99(
        &sol1,
        &CodegenOptions::default()
            .with_prefix("ohdd_one")
            .with_index_mode(CodegenIndexMode::TondelOhdd),
    )
    .unwrap();
    assert_eq!(g1.wcet.index_mode, CodegenIndexMode::TondelOhdd);
    assert_eq!(g1.wcet.ohdd_max_depth, 0);
    assert_eq!(g1.wcet.ohdd_n_internal, 0);
    assert_eq!(g1.wcet.ohdd_n_leaves, 1);
    assert!(!g1.source_c.contains("[0U] ="));
    assert!(!g1.source_c.contains("s_ohdd_one_ohdd_nodes"));

    // 2. Multi-CR 4D QP (`nr >= 50`): check F64 & F32, strict zero-backtrack & bounded dual-branch, DAG on/off.
    let sol = solve_with_settings(&make_4d_multiregion_qp(), &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 50,
        "expected >= 50 CRs, got {}",
        sol.n_regions
    );

    for scalar in [ScalarType::F64, ScalarType::F32] {
        let gen_bvh = generate_c99(
            &sol,
            &CodegenOptions::default()
                .with_index_mode(CodegenIndexMode::Bvh)
                .with_prefix("cmp_bvh")
                .with_scalar(scalar),
        )
        .unwrap();

        for (dual, dag) in [(0usize, true), (0usize, false), (4usize, true)] {
            let opts = CodegenOptions::default()
                .with_prefix("ecu_ohdd")
                .with_scalar(scalar)
                .with_index_mode(CodegenIndexMode::TondelOhdd)
                .with_ohdd_config(
                    OhddCodegenConfig::default()
                        .with_max_dual_branches(dual)
                        .with_enable_dag(dag),
                );
            let gen = generate_c99(&sol, &opts).unwrap();

            for src in [&gen.header_h, &gen.source_c] {
                assert!(!src.contains("<stdlib.h>"));
                assert!(!src.contains("<math.h>"));
                assert!(!src.contains("<string.h>"));
                assert!(!src.contains("<stdio.h>"));
                assert!(!src.contains("malloc"));
                assert!(!src.contains("free("));
                assert!(!src.contains("fma("));
                assert!(!src.contains("fmaf("));
                assert!(!src.contains("NaN"));
                assert!(!src.contains("INFINITY"));
                assert!(!src.contains("[0U] = {"));
            }

            if dual == 0 {
                // Strict zero-backtrack: NO traversal stack array, bounded depth loop!
                assert!(!gen.source_c.contains("alt_stack["));
                assert!(!gen.source_c.contains("uint32_t stack["));
                assert!(gen
                    .source_c
                    .contains("for (depth = 0U; depth < ECU_OHDD_OHDD_MAX_DEPTH; ++depth)"));
                assert!(gen.wcet.stack_bytes_est < gen_bvh.wcet.stack_bytes_est);
            } else {
                assert!(gen
                    .source_c
                    .contains("alt_stack[ECU_OHDD_OHDD_MAX_DEPTH + 1U]"));
                assert!(gen
                    .source_c
                    .contains("visited[1U + ECU_OHDD_OHDD_MAX_DUAL]"));
            }

            // Exact WcetReport Flash identity.
            let w = &gen.wcet;
            assert_eq!(w.index_mode, CodegenIndexMode::TondelOhdd);
            assert_eq!(w.flash_bytes_bvh, 0);
            assert!(w.flash_bytes_ohdd > 0);
            assert!(w.ohdd_max_depth >= 1 && w.ohdd_max_depth <= OHDD_MAX_DEPTH_LIMIT);
            assert!(w.ohdd_max_leaf_regions >= 1);
            assert!(w.ohdd_max_leaf_halfspaces >= 1);
            assert_eq!(
                w.worst_case_halfspace_dots,
                (1 + dual) * w.ohdd_max_leaf_halfspaces
            );
            let expected_domain = 4 * sol.p * scalar.size_bytes() + META_STRUCT_BYTES;
            assert_eq!(
                w.flash_bytes_total,
                expected_domain
                    + w.flash_bytes_ohdd
                    + w.flash_bytes_halfspaces
                    + w.flash_bytes_laws
            );
        }
    }
}

#[test]
fn test_ohdd_eval_parity_nr9_and_nr50plus_f64_f32() {
    let sol9 = solve_with_settings(&make_box_qp_9cr(), &SolveSettings::default());
    assert_eq!(sol9.n_regions, 9);
    let sol_big = solve_with_settings(&make_4d_multiregion_qp(), &SolveSettings::default());
    assert!(sol_big.n_regions >= 50);

    for (tag, sol) in [("nr9", &sol9), ("nr50plus", &sol_big)] {
        let p = sol.p;
        let nr = sol.n_regions;
        let eval_f64 = ExplicitEvaluator::new(sol.clone());
        let mut eval_f32 = ExplicitEvaluator::new(sol.clone());
        eval_f32.set_tolerance(crate::DEFAULT_TOL_F32);
        let mut ws = OnlineWorkspace::default();
        let mut z_rust = vec![0.0; sol.n];

        // Build diverse probe set: NaN/+Inf/-Inf, OOD, corners, Chebyshev centers, boundary points, random.
        let mut probes: Vec<Vec<f64>> = Vec::new();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut pt = sol.theta_center.clone();
            pt[0] = bad;
            probes.push(pt);
        }
        // OOD probes
        for axis in 0..p {
            for sign in [-1.0, 1.0] {
                let mut pt = sol.theta_center.clone();
                pt[axis] += sign * 1.25 * sol.theta_scale[axis];
                probes.push(pt);
            }
        }
        // Exact box corners
        for mask in 0..(1usize << p) {
            let mut pt = vec![0.0; p];
            for j in 0..p {
                let sign = if ((mask >> j) & 1) == 0 { -1.0 } else { 1.0 };
                pt[j] = sol.theta_center[j] + sign * sol.theta_scale[j];
            }
            probes.push(pt);
        }
        // All Chebyshev centers + exact midpoint boundary probes between adjacent regions
        for r in 0..nr {
            probes.push(sol.region_cheb_center(r).to_vec());
        }
        if tag == "nr9" {
            // Exact facet boundaries x = ±1.0, y = ±1.0, and triple/quad corners (±1, ±1)
            for &x in &[
                -1.0,
                -1.0 - 1e-12,
                -1.0 + 1e-12,
                0.0,
                1.0 - 1e-12,
                1.0,
                1.0 + 1e-12,
            ] {
                for &y in &[-1.0, 0.0, 1.0] {
                    probes.push(vec![x, y]);
                }
            }
        }
        // Deterministic pseudo-random interior & boundary queries
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..1500 {
            let mut pt = vec![0.0; p];
            for j in 0..p {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = 2.0 * (((rng >> 11) as f64) / ((1u64 << 53) as f64)) - 1.0;
                pt[j] = sol.theta_center[j] + u * sol.theta_scale[j];
            }
            probes.push(pt);
        }

        for scalar in [ScalarType::F64, ScalarType::F32] {
            for dual in [0usize, 4usize] {
                let opts = CodegenOptions::default()
                    .with_prefix(format!("sim_{tag}_d{dual}"))
                    .with_scalar(scalar)
                    .with_index_mode(CodegenIndexMode::TondelOhdd)
                    .with_ohdd_config(OhddCodegenConfig::default().with_max_dual_branches(dual));
                let prep = crate::bvh::PreparedController::build(sol, &opts).unwrap();
                let (eval_ref, z_tol) = match scalar {
                    ScalarType::F64 => (&eval_f64, 1.0e-12),
                    ScalarType::F32 => (&eval_f32, 1.0e-4),
                };

                let mut hits = 0usize;
                let mut max_err = 0.0_f64;
                for pt in &probes {
                    let th_eval: Vec<f64> = match scalar {
                        ScalarType::F64 => pt.clone(),
                        ScalarType::F32 => pt.iter().map(|&v| (v as f32) as f64).collect(),
                    };
                    let (c_st, _c_reg, z_c) = simulate_ohdd_c99(&prep, &th_eval);
                    let r_out = eval_ref.evaluate_into(&th_eval, &mut z_rust, &mut ws);
                    let c_hit = c_st == 0 || c_st == 1;
                    let r_hit = r_out.status == EvalStatus::HitExplicit;
                    assert_eq!(
                        c_hit, r_hit,
                        "{tag} ({scalar:?}, dual={dual}): status mismatch at pt={th_eval:?} (c_st={c_st}, rust={:?})",
                        r_out.status
                    );
                    if c_hit {
                        hits += 1;
                        for i in 0..sol.n {
                            max_err = max_err.max((z_c[i] - z_rust[i]).abs());
                        }
                    } else {
                        assert!(z_c.iter().all(|&v| v == 0.0));
                    }
                }
                assert!(hits > 100);
                assert!(
                    max_err <= z_tol,
                    "{tag} ({scalar:?}, dual={dual}): max_err={max_err:.3e} > {z_tol:.3e}"
                );
            }
        }
    }

    // 3. Infeasible-corner polyhedral theta problem (`k_th = 4`, `n_eq = 2`): verify OOD & NOT_FOUND parity!
    let raw_infeas = MpqpRaw {
        n: 5,
        m: 10,
        p: 3,
        k_th: 4,
        n_eq: 2,
        flags: 0x13,
        h: vec![
            3.0, 0.4, 0.0, 0.0, 0.0, 0.4, 2.5, 0.2, 0.0, 0.0, 0.0, 0.2, 2.2, 0.3, 0.0, 0.0, 0.0,
            0.3, 2.0, 0.1, 0.0, 0.0, 0.0, 0.1, 1.8,
        ],
        f: vec![0.1, -0.2, 0.3, 0.0, -0.1],
        f_th: vec![
            -1.5, 0.2, 0.0, 0.0, -1.4, 0.3, 0.3, 0.0, -1.6, -0.5, 0.5, 0.0, 0.0, -0.4, 0.6,
        ],
        a: vec![
            1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
        ],
        b: vec![0.2, 0.0, 1.1, 1.1, 1.1, 1.1, 1.0, 1.0, 1.5, 1.6],
        b_th: vec![
            0.5, 0.0, 0.0, 0.0, 0.4, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, 0.2, 0.2,
        ],
        thmin: vec![-1.5, -1.5, -1.5],
        thmax: vec![1.5, 1.5, 1.5],
        ath: vec![
            1.0, -1.0, 0.5, -0.5, 1.0, 1.0, -0.5, 0.5, 0.5, -0.5, 1.0, -1.0,
        ],
        bth: vec![1.8, 1.8, 1.6, 1.6],
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let sol_infeas = solve_with_settings(&raw_infeas, &SolveSettings::default());
    assert_eq!(sol_infeas.status, SolveStatus::Solved);
    let eval_inf_f64 = ExplicitEvaluator::new(sol_infeas.clone());
    let mut eval_inf_f32 = ExplicitEvaluator::new(sol_infeas.clone());
    eval_inf_f32.set_tolerance(crate::DEFAULT_TOL_F32);
    let mut ws = OnlineWorkspace::default();
    let mut z_rust = vec![0.0; sol_infeas.n];

    let mut inf_probes = Vec::new();
    // All 8 box corners (several lie outside `A_th theta <= b_th` -> infeasible NOT_FOUND!)
    for mask in 0..8usize {
        inf_probes.push(vec![
            if (mask & 1) == 0 { -1.5 } else { 1.5 },
            if (mask & 2) == 0 { -1.5 } else { 1.5 },
            if (mask & 4) == 0 { -1.5 } else { 1.5 },
        ]);
    }
    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    for _ in 0..1000 {
        let mut pt = vec![0.0; 3];
        for j in 0..3 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = 2.0 * (((rng >> 11) as f64) / ((1u64 << 53) as f64)) - 1.0;
            pt[j] = 1.5 * u;
        }
        inf_probes.push(pt);
    }
    for scalar in [ScalarType::F64, ScalarType::F32] {
        let opts = CodegenOptions::default()
            .with_prefix("sim_infeas")
            .with_scalar(scalar)
            .with_index_mode(CodegenIndexMode::TondelOhdd);
        let prep = crate::bvh::PreparedController::build(&sol_infeas, &opts).unwrap();
        let (eval_ref, z_tol) = match scalar {
            ScalarType::F64 => (&eval_inf_f64, 1.0e-12),
            ScalarType::F32 => (&eval_inf_f32, 1.0e-4),
        };
        let mut n_hits = 0usize;
        let mut n_misses = 0usize;
        for pt in &inf_probes {
            let th_eval: Vec<f64> = match scalar {
                ScalarType::F64 => pt.clone(),
                ScalarType::F32 => pt.iter().map(|&v| (v as f32) as f64).collect(),
            };
            let (c_st, _c_reg, z_c) = simulate_ohdd_c99(&prep, &th_eval);
            let r_out = eval_ref.evaluate_into(&th_eval, &mut z_rust, &mut ws);
            let c_hit = c_st == 0 || c_st == 1;
            let r_hit = r_out.status == EvalStatus::HitExplicit;
            assert_eq!(c_hit, r_hit, "infeas ({scalar:?}): mismatch at {th_eval:?}");
            if c_hit {
                n_hits += 1;
                for i in 0..sol_infeas.n {
                    assert!((z_c[i] - z_rust[i]).abs() <= z_tol);
                }
            } else {
                n_misses += 1;
                assert!(z_c.iter().all(|&v| v == 0.0));
            }
        }
        assert!(
            n_hits > 100 && n_misses > 10,
            "expected both hits ({n_hits}) and infeasible misses ({n_misses})"
        );
    }
}

/// Pure-Rust mirror of the emitted C99 `Bvh` runtime for exact tie-break & status comparison.
fn simulate_bvh_c99(
    prep: &crate::bvh::PreparedController,
    theta: &[f64],
) -> (i32, Option<usize>, Vec<f64>) {
    use crate::bvh::PreparedIndex;
    let PreparedIndex::Bvh(bvh) = &prep.index else {
        panic!("expected Bvh");
    };
    let p = prep.p;
    let is_f32 = prep.scalar == ScalarType::F32;
    let q = |x: f64| -> f64 {
        if is_f32 {
            (x as f32) as f64
        } else {
            x
        }
    };
    let mut t_hat = vec![0.0; p];
    for j in 0..p {
        let tj = q(theta[j]);
        if !(tj >= prep.dom_lo_pad[j] && tj <= prep.dom_hi_pad[j]) {
            return (2, None, vec![0.0; prep.n_out]);
        }
        t_hat[j] = q(q(tj - prep.theta_center[j]) * prep.theta_inv_scale[j]);
    }
    let mut found = false;
    let mut best_pos = usize::MAX;
    let mut best_r = usize::MAX;
    let mut best_viol = 0.0;
    for pos in 0..bvh.bvh_order.len() {
        let mut in_box = true;
        for j in 0..p {
            let lo = bvh.leaf_bounds[pos * 2 * p + 2 * j];
            let hi = bvh.leaf_bounds[pos * 2 * p + 2 * j + 1];
            if !(t_hat[j] >= lo && t_hat[j] <= hi) {
                in_box = false;
                break;
            }
        }
        if !in_box {
            continue;
        }
        let cutoff = if !found {
            prep.tol
        } else {
            q(best_viol + prep.tie_eps).min(prep.tol)
        };
        let Some(v) = simulate_leaf_violation(prep, pos, &t_hat, cutoff, &q) else {
            continue;
        };
        let orig_r = bvh.bvh_order[pos] as usize;
        if !found {
            found = true;
            best_pos = pos;
            best_r = orig_r;
            best_viol = v;
        } else {
            let dv = q(v - best_viol);
            if dv < -prep.tie_eps || (dv <= prep.tie_eps && dv >= -prep.tie_eps && orig_r < best_r)
            {
                best_pos = pos;
                best_r = orig_r;
                best_viol = v;
            }
        }
    }
    if !found {
        return (3, None, vec![0.0; prep.n_out]);
    }
    let mut z = vec![0.0; prep.n_out];
    let mut dt = vec![0.0; p];
    for j in 0..p {
        let mid_j = q(q(0.5)
            * q(bvh.leaf_bounds[best_pos * 2 * p + 2 * j]
                + bvh.leaf_bounds[best_pos * 2 * p + 2 * j + 1]));
        dt[j] = q(t_hat[j] - mid_j);
    }
    let stride = p + 1;
    let law_base = best_pos * prep.n_out * stride;
    for i in 0..prep.n_out {
        let row = &prep.laws[law_base + i * stride..law_base + (i + 1) * stride];
        let mut acc = row[p];
        for j in 0..p {
            acc = q(acc + q(row[j] * dt[j]));
        }
        z[i] = acc;
    }
    let status = if best_viol <= 0.0 { 0 } else { 1 };
    (status, Some(best_r), z)
}

fn make_manual_2d_solution(
    regions: &[(Vec<([f64; 2], f64)>, [f64; 2], f64, f64)],
) -> ExplicitSolution {
    let nr = regions.len();
    let mut offsets = Vec::with_capacity(nr + 1);
    let mut a_reg = Vec::new();
    let mut b_reg = Vec::new();
    let mut cheb_centers = Vec::with_capacity(nr * 2);
    let mut cheb_radii_norm = Vec::with_capacity(nr);
    let mut f_z = Vec::with_capacity(nr * 2);
    let mut g_z = Vec::with_capacity(nr);
    offsets.push(0u64);
    for (hs, ctr, rad, g_val) in regions {
        for (a, b) in hs {
            a_reg.extend_from_slice(a);
            b_reg.push(*b);
        }
        offsets.push(b_reg.len() as u64);
        cheb_centers.extend_from_slice(ctr);
        cheb_radii_norm.push(*rad);
        f_z.extend_from_slice(&[1.0, 0.5]);
        g_z.push(*g_val);
    }
    ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: nr,
        region_halfspace_offsets: offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0; nr],
        active_offsets: vec![0; nr + 1],
        active_indices: vec![],
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    }
}

#[test]
fn test_ohdd_non_associative_sign_flip_oblique_split() {
    // Case 1: plane `[0.8, 0.6], b = 0.8` queried at `[1.0, 2^-54]` (F64)
    // and `[1.0, 2^-25]` (F32). Under `dot = 0; dot += a*t; s = dot - b`, `viol == 0` exactly,
    // whereas `-b + a0*t0 + a1*t1 > 0` flipped sign and routed to the infeasible right side!
    let sol = make_manual_2d_solution(&[
        // R0: touches 0.8x + 0.6y <= 0.8 and y <= 0.15 (ONLY region feasible at [1.0, eps])
        (
            vec![
                ([0.8, 0.6], 0.8),
                ([0.0, 1.0], 0.15),
                ([-1.0, 0.0], 0.2),
                ([0.0, -1.0], 0.5),
            ],
            [0.3, -0.1],
            0.1,
            10.0,
        ),
        // R1: opposite side 0.8x + 0.6y >= 0.8, restricted to y >= 0.35 (infeasible at y = eps!)
        (
            vec![
                ([-0.8, -0.6], -0.8),
                ([0.0, -1.0], -0.35),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
            ],
            [0.8, 0.6],
            0.1,
            20.0,
        ),
        // R2: strictly left of 0.8x + 0.6y = 0.8 so plane splits cleanly even with conservative_margin
        (
            vec![
                ([0.8, 0.6], 0.1),
                ([-1.0, 0.0], 1.0),
                ([0.0, -1.0], 1.0),
                ([0.0, 1.0], 1.0),
            ],
            [-0.5, -0.5],
            0.2,
            30.0,
        ),
        // R3: strictly right of 0.8x + 0.6y = 0.8
        (
            vec![([-0.8, -0.6], -1.1), ([1.0, 0.0], 1.0), ([0.0, 1.0], 1.0)],
            [0.9, 0.9],
            0.05,
            40.0,
        ),
    ]);

    for (scalar, eps_y) in [
        (ScalarType::F64, 2.0_f64.powi(-54)),
        (ScalarType::F32, (2.0_f32.powi(-25)) as f64),
    ] {
        let pt = [1.0_f64, eps_y];
        let bvh_prep = crate::bvh::PreparedController::build(
            &sol,
            &CodegenOptions::default()
                .with_index_mode(CodegenIndexMode::Bvh)
                .with_prefix("rt1_bvh")
                .with_scalar(scalar),
        )
        .unwrap();
        let (bvh_st, bvh_r, _) = simulate_bvh_c99(&bvh_prep, &pt);
        assert_eq!(bvh_st, 0, "BVH must return OK at exact viol==0 point");
        assert_eq!(bvh_r, Some(0));

        for dual in [0usize, 4usize] {
            let opts = CodegenOptions::default()
                .with_prefix("rt1_ohdd")
                .with_scalar(scalar)
                .with_index_mode(CodegenIndexMode::TondelOhdd)
                .with_ohdd_config(
                    OhddCodegenConfig::default()
                        .with_max_leaf(1)
                        .with_max_dual_branches(dual),
                );
            let prep = crate::bvh::PreparedController::build(&sol, &opts).unwrap();
            assert!(
                prep.wcet.ohdd_n_internal >= 1,
                "OHDD ({scalar:?}, dual={dual}) must actually split"
            );
            let (st, reg, _) = simulate_ohdd_c99(&prep, &pt);
            assert_eq!(
                (st, reg),
                (0, Some(0)),
                "non-associative oblique split case failed ({scalar:?}, dual={dual}): got st={st}, reg={reg:?}"
            );
        }
    }
}

#[test]
fn test_ohdd_strictly_interior_near_split_and_low_tol_override() {
    // Case 2: strictly interior point at x = 2.5e-8 (F64) / 2.5e-7 (F32)
    // inside R0 (`x <= 5e-8` / `x <= 5e-7`) against canonical split `x = 0` with `tol_override`
    // smaller than default `class_eps` and infeasible space immediately to the right.
    for (scalar, r0_xmax, qx, tol_ov) in [
        (ScalarType::F64, 5.0e-8_f64, 2.5e-8_f64, 1.0e-10_f64),
        (
            ScalarType::F32,
            (5.0e-7_f32) as f64,
            (2.5e-7_f32) as f64,
            1.0e-8_f64,
        ),
        (ScalarType::F64, 5.0e-8_f64, 2.5e-8_f64, 0.0_f64),
    ] {
        let sol = make_manual_2d_solution(&[
            // R0: extends to +r0_xmax (strictly positive!), y in [-0.4, 0.2]
            (
                vec![
                    ([1.0, 0.0], r0_xmax),
                    ([-1.0, 0.0], 0.4),
                    ([0.0, 1.0], 0.2),
                    ([0.0, -1.0], 0.4),
                ],
                [-0.2, -0.1],
                0.15,
                1.0,
            ),
            // R1 & R2 share canonical split plane x = 0 at y in [0.5, 1.0]
            (
                vec![
                    ([1.0, 0.0], 0.0),
                    ([-1.0, 0.0], 1.0),
                    ([0.0, -1.0], -0.5),
                    ([0.0, 1.0], 1.0),
                ],
                [-0.5, 0.75],
                0.2,
                2.0,
            ),
            (
                vec![
                    ([-1.0, 0.0], 0.0),
                    ([1.0, 0.0], 1.0),
                    ([0.0, -1.0], -0.5),
                    ([0.0, 1.0], 1.0),
                ],
                [0.5, 0.75],
                0.2,
                3.0,
            ),
            // R3 & R4 strictly separated from x = 0 so x = 0 splits even under conservative_margin
            (
                vec![
                    ([1.0, 0.0], -0.6),
                    ([-1.0, 0.0], 1.0),
                    ([0.0, -1.0], 0.4),
                    ([0.0, 1.0], 0.2),
                ],
                [-0.8, -0.1],
                0.15,
                4.0,
            ),
            (
                vec![
                    ([-1.0, 0.0], -0.6),
                    ([1.0, 0.0], 1.0),
                    ([0.0, -1.0], 0.4),
                    ([0.0, 1.0], 0.2),
                ],
                [0.8, -0.1],
                0.15,
                5.0,
            ),
        ]);

        let pt = [qx, 0.0];
        for dual in [0usize, 4usize] {
            let opts = CodegenOptions::default()
                .with_prefix("rt2_ohdd")
                .with_scalar(scalar)
                .with_tol_override(tol_ov)
                .with_index_mode(CodegenIndexMode::TondelOhdd)
                .with_ohdd_config(
                    OhddCodegenConfig::default()
                        .with_max_leaf(1)
                        .with_max_dual_branches(dual),
                );
            let prep = crate::bvh::PreparedController::build(&sol, &opts).unwrap();
            assert!(prep.wcet.ohdd_n_internal >= 1);
            let (st, reg, _) = simulate_ohdd_c99(&prep, &pt);
            assert_eq!(
                (st, reg),
                (0, Some(0)),
                "strictly interior near-split case failed ({scalar:?}, tol={tol_ov:e}, dual={dual}): got st={st}, reg={reg:?}"
            );
        }
    }
}

#[test]
fn test_ohdd_f32_quantized_split_and_thin_boundary_infeasible_neighbor() {
    // Case 3:
    // (a) EMPQP_CG_THIN (`0 < v <= tol`) on an F32 split plane bordering an infeasible region;
    // (b) Synthetic axis-median F32 quantization boundary near 1/3;
    // (c) `max_abs_b >= 1e30` F32 guard does NOT silently downgrade `eps_frag` to 1e-9.
    let b_raw = 0.3_f64;
    let b_f32 = (b_raw as f32) as f64;
    let sol = make_manual_2d_solution(&[
        // R0: x <= 0.3, y in [-1.0, 0.0] (infeasible space directly to the right x > 0.3, y <= 0!)
        (
            vec![
                ([1.0, 0.0], b_raw),
                ([-1.0, 0.0], 0.4),
                ([0.0, 1.0], 0.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.0, -0.5],
            0.25,
            1.0,
        ),
        // R1 & R2 share x = 0.3 at y >= 0.5
        (
            vec![
                ([1.0, 0.0], b_raw),
                ([-1.0, 0.0], 1.0),
                ([0.0, -1.0], -0.5),
                ([0.0, 1.0], 1.0),
            ],
            [-0.2, 0.75],
            0.2,
            2.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -b_raw),
                ([1.0, 0.0], 1.0),
                ([0.0, -1.0], -0.5),
                ([0.0, 1.0], 1.0),
            ],
            [0.65, 0.75],
            0.2,
            3.0,
        ),
        // R3 & R4 strictly separated from x = 0.3
        (
            vec![
                ([1.0, 0.0], -0.5),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 0.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.75, -0.5],
            0.2,
            4.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -0.7),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 0.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.85, -0.5],
            0.1,
            5.0,
        ),
    ]);

    let q_thin_f32 = ((b_f32 as f32) + 0.5e-5_f32) as f64;
    let pt_thin = [q_thin_f32, -0.5];
    let bvh_prep = crate::bvh::PreparedController::build(
        &sol,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("rt3_bvh")
            .with_scalar(ScalarType::F32),
    )
    .unwrap();
    assert_eq!(simulate_bvh_c99(&bvh_prep, &pt_thin).0, 1);

    for dual in [0usize, 4usize] {
        let opts = CodegenOptions::default()
            .with_prefix("rt3_ohdd")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(
                OhddCodegenConfig::default()
                    .with_max_leaf(1)
                    .with_max_dual_branches(dual),
            );
        let prep = crate::bvh::PreparedController::build(&sol, &opts).unwrap();
        let (st, reg, _) = simulate_ohdd_c99(&prep, &pt_thin);
        assert_eq!(
            (st, reg),
            (1, Some(0)),
            "F32 THIN boundary case failed (dual={dual}): got st={st}, reg={reg:?}"
        );
    }

    // (b) Disjoint regions forcing synthetic axis-median around 1/3 (inexact in f32).
    let third = 1.0_f64 / 3.0_f64;
    let third_f32 = (third as f32) as f64;
    let sol_med = make_manual_2d_solution(&[
        (
            vec![
                ([1.0, 0.0], -0.2),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.6, 0.0],
            0.3,
            1.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -third),
                ([1.0, 0.0], 0.9),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [third + 0.25, 0.0],
            0.2,
            2.0,
        ),
        (
            vec![
                ([1.0, 0.0], third),
                ([-1.0, 0.0], 0.1),
                ([0.0, 1.0], 0.8),
                ([0.0, -1.0], 0.8),
            ],
            [third - 0.15, 0.0],
            0.1,
            3.0,
        ),
    ]);
    for dual in [0usize, 4usize] {
        let opts = CodegenOptions::default()
            .with_prefix("rt3_med")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(
                OhddCodegenConfig::default()
                    .with_max_leaf(1)
                    .with_max_dual_branches(dual),
            );
        let prep = crate::bvh::PreparedController::build(&sol_med, &opts).unwrap();
        for qx in [
            third_f32,
            (third_f32 as f32 - f32::EPSILON) as f64,
            (third_f32 as f32 + f32::EPSILON) as f64,
        ] {
            let (st, reg, _) = simulate_ohdd_c99(&prep, &[qx, 0.0]);
            assert!(
                (st == 0 || st == 1) && reg.is_some(),
                "F32 median quantization case missed at qx={qx} (dual={dual}): st={st}"
            );
        }
    }

    // (c) `max_abs_b >= 1e30` F32 guard: must NEVER silently inherit `tondel_ohdd`'s `1e-9` F64 downgrade!
    let huge_b = 2.0e30_f64;
    let sol_huge = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 2, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        b_reg: vec![huge_b, 1.0, -huge_b, 2.0 * huge_b],
        cheb_centers: vec![0.0, 0.0, huge_b + 1.0, 0.0],
        cheb_radii_norm: vec![1.0, 1.0],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 1.0, 0.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let opts_huge = CodegenOptions::default()
        .with_prefix("rt3_huge")
        .with_scalar(ScalarType::F32)
        .with_index_mode(CodegenIndexMode::TondelOhdd)
        .with_ohdd_config(
            OhddCodegenConfig::default()
                .with_max_leaf(1)
                .with_max_dual_branches(4),
        );
    match crate::bvh::PreparedController::build(&sol_huge, &opts_huge) {
        Ok(prep_huge) => {
            if let crate::bvh::PreparedIndex::TondelOhdd(ohdd) = &prep_huge.index {
                assert!(
                    ohdd.eps_frag >= 1.0e20,
                    "F32 huge-b eps_frag was unsafely shrunk to {:e}!",
                    ohdd.eps_frag
                );
            }
        }
        Err(CodegenError::ScalarOverflow { .. }) => {
            // Fail-closed ScalarOverflow is also sound.
        }
        Err(other) => panic!("unexpected error for huge_b F32 OHDD: {other}"),
    }
}

#[test]
fn test_ohdd_bit_determinism_nr50plus() {
    let sol = solve_with_settings(&make_4d_multiregion_qp(), &SolveSettings::default());
    assert!(sol.n_regions >= 50);

    for scalar in [ScalarType::F64, ScalarType::F32] {
        for (dual, dag) in [(0usize, false), (4usize, false), (0usize, true)] {
            let opts = CodegenOptions::default()
                .with_prefix("det_ohdd")
                .with_scalar(scalar)
                .with_index_mode(CodegenIndexMode::TondelOhdd)
                .with_ohdd_config(
                    OhddCodegenConfig::default()
                        .with_max_dual_branches(dual)
                        .with_enable_dag(dag),
                );
            let first = generate_c99(&sol, &opts).unwrap();
            for run in 1..4 {
                let again = generate_c99(&sol, &opts).unwrap();
                assert_eq!(
                    first.header_h, again.header_h,
                    "header_h nondeterministic on run {run} ({scalar:?}, dual={dual}, dag={dag})"
                );
                assert_eq!(
                    first.source_c, again.source_c,
                    "source_c nondeterministic on run {run} ({scalar:?}, dual={dual}, dag={dag})"
                );
                assert_eq!(
                    first.wcet, again.wcet,
                    "wcet nondeterministic on run {run} ({scalar:?}, dual={dual}, dag={dag})"
                );
            }
        }
    }
}

#[test]
fn test_ohdd_dual_branch_tiebreak_parity_shared_facet_and_overlap() {
    // 1. Shared facet x = 0: R0 is on the RIGHT (`x >= 0`, smaller ID = 0), R1 is on the LEFT (`x <= 0`, ID = 1).
    // At x = 0, split routes `s = 0 <= 0` to LEFT (R1, viol = 0) FIRST!
    // Without deterministic tie-break ordering, dual-branch could exit early on `best_viol <= 0.0` and wrongly return R1 instead of R0!
    let sol_shared = make_manual_2d_solution(&[
        (
            vec![
                ([-1.0, 0.0], 0.0),
                ([1.0, 0.0], 0.4),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.2, 0.0],
            0.18,
            100.0,
        ),
        (
            vec![
                ([1.0, 0.0], 0.0),
                ([-1.0, 0.0], 0.4),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.2, 0.0],
            0.18,
            200.0,
        ),
        (
            vec![
                ([1.0, 0.0], -0.5),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.75, 0.0],
            0.2,
            300.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -0.5),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.75, 0.0],
            0.2,
            400.0,
        ),
    ]);

    // 2. Overlapping regions: R0 (`x in [-0.5, 0.5]`, deep viol = -0.5 at x = 0) and
    // R1 (`x in [-1.0, 0.0]`, viol = 0 at x = 0) — BOTH feasible at x = 0, R0 wins strictly on violation!
    let sol_overlap = make_manual_2d_solution(&[
        (
            vec![
                ([1.0, 0.0], 0.5),
                ([-1.0, 0.0], 0.5),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.0, 0.0],
            0.45,
            10.0,
        ),
        (
            vec![
                ([1.0, 0.0], 0.0),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.5, 0.0],
            0.45,
            20.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -0.6),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.8, 0.0],
            0.15,
            30.0,
        ),
    ]);

    for (tag, sol) in [("shared_facet", &sol_shared), ("overlap", &sol_overlap)] {
        for scalar in [ScalarType::F64, ScalarType::F32] {
            let bvh_prep = crate::bvh::PreparedController::build(
                sol,
                &CodegenOptions::default()
                    .with_index_mode(CodegenIndexMode::Bvh)
                    .with_prefix("tie_bvh")
                    .with_scalar(scalar),
            )
            .unwrap();
            let bvh_res = simulate_bvh_c99(&bvh_prep, &[0.0, 0.0]);
            assert_eq!(bvh_res.0, 0);
            assert_eq!(bvh_res.1, Some(0));

            for dual in [0usize, 4usize] {
                let opts = CodegenOptions::default()
                    .with_prefix("tie_ohdd")
                    .with_scalar(scalar)
                    .with_index_mode(CodegenIndexMode::TondelOhdd)
                    .with_ohdd_config(
                        OhddCodegenConfig::default()
                            .with_max_leaf(1)
                            .with_max_dual_branches(dual),
                    );
                let ohdd_prep = crate::bvh::PreparedController::build(sol, &opts).unwrap();
                let ohdd_res = simulate_ohdd_c99(&ohdd_prep, &[0.0, 0.0]);
                assert_eq!(
                    (ohdd_res.0, ohdd_res.1),
                    (bvh_res.0, bvh_res.1),
                    "OHDD tie-break mismatch on {tag} ({scalar:?}, dual={dual}): ohdd={ohdd_res:?} vs bvh={bvh_res:?}"
                );
            }
        }
    }
}

#[test]
fn test_ohdd_wcet_exact_eft_flops_and_index_bounds() {
    // 1. Exact F64 EFT FLOPs formula: 32 * p + 5 per output row (including output finiteness guard).
    // Single unconstrained region (p=2, n_out=2, nh=0):
    // - BVH: norm+finiteness (3*2=6) + shift (4*2=8) + law (2 * (32*2 + 5) = 138) = 152.
    // - OHDD (depth=0, elided region_mid): norm+finiteness (3*2=6) + shift (0) + law (138) = 144.
    let sol1 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let g_bvh = generate_c99(
        &sol1,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("eft_bvh"),
    )
    .unwrap();
    assert_eq!(g_bvh.wcet.worst_case_flops, 152);

    let g_ohdd = generate_c99(
        &sol1,
        &CodegenOptions::default()
            .with_prefix("eft_ohdd")
            .with_index_mode(CodegenIndexMode::TondelOhdd),
    )
    .unwrap();
    assert_eq!(g_ohdd.wcet.worst_case_flops, 144);
    assert!(!g_ohdd.source_c.contains("s_eft_ohdd_region_mid"));

    // 1b. Exact F32 FLOPs for 1 region, 0 halfspaces, p=2, n_out=1:
    // - BVH: norm+finiteness (3*2=6) + shift (4*2=8) + law (1 * (2*2 + 1) = 5) = 19.
    // - OHDD (depth=0, elided region_mid): norm+finiteness (3*2=6) + shift (0) + law (5) = 11.
    let sol_f32 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let g_f32_bvh = generate_c99(
        &sol_f32,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("f32_bvh")
            .with_scalar(ScalarType::F32),
    )
    .unwrap();
    assert_eq!(g_f32_bvh.wcet.worst_case_flops, 19);

    let g_f32_ohdd = generate_c99(
        &sol_f32,
        &CodegenOptions::default()
            .with_prefix("f32_ohdd")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd),
    )
    .unwrap();
    assert_eq!(g_f32_ohdd.wcet.worst_case_flops, 11);
    assert!(!g_f32_ohdd.source_c.contains("s_f32_ohdd_region_mid"));

    // 2. OHDD dual-branch accounts for `s_abs = -s` (+1 FLOP per internal node step).
    let w_d0 = crate::wcet::WcetReport::compute_ohdd(
        3,
        1,
        10,
        40,
        8,
        9,
        6,
        10,
        4,
        2,
        8,
        0,
        0,
        ScalarType::F64,
    )
    .unwrap();
    let w_d2 = crate::wcet::WcetReport::compute_ohdd(
        3,
        1,
        10,
        40,
        8,
        9,
        6,
        10,
        4,
        2,
        8,
        2,
        0,
        ScalarType::F64,
    )
    .unwrap();
    // d0: norm(9) + shift(3) + trav(1*4*7=28) + hs(1*8*7=56) + tie(1*2=2) + law(32*3+5=101) = 199
    assert_eq!(w_d0.worst_case_flops, 199);
    // d2: norm(9) + shift(3) + trav(3*4*8=96) + hs(3*8*7=168) + tie(5*2=10) + law(101) = 387
    assert_eq!(w_d2.worst_case_flops, 387);

    // 3. 31-bit OHDD index bounds & u32 overflow cleanly rejected (64-bit targets).
    #[cfg(target_pointer_width = "64")]
    {
        let err_nodes = crate::wcet::WcetReport::compute_ohdd(
            2,
            1,
            1,
            1,
            crate::wcet::OHDD_MAX_INDEX_COUNT,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            ScalarType::F32,
        );
        assert!(matches!(err_nodes, Err(CodegenError::InvalidDimensions(_))));

        let err_leaves = crate::wcet::WcetReport::compute_ohdd(
            2,
            1,
            1,
            1,
            1,
            crate::wcet::OHDD_MAX_INDEX_COUNT,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            ScalarType::F32,
        );
        assert!(matches!(
            err_leaves,
            Err(CodegenError::InvalidDimensions(_))
        ));

        let err_u32 = crate::wcet::WcetReport::compute_ohdd(
            2,
            1,
            1,
            1,
            1,
            1,
            (u32::MAX as usize) + 1,
            1,
            1,
            1,
            1,
            0,
            0,
            ScalarType::F32,
        );
        assert!(matches!(err_u32, Err(CodegenError::InvalidDimensions(_))));
    }
}

#[test]
fn test_codegen_c99_prefix_theta_scale_size_t_pragma_and_ohdd_dag() {
    // 1. ISO C99 §7.26 reserved prefixes rejected while standard user prefixes stay accepted.
    for bad in [
        "E0ctrl",
        "E2_ctrl",
        "e0_ctrl",
        "e1_ctrl",
        "EAGAIN",
        "EA_ctrl",
        "eA_ctrl",
        "errno",
        "ERRNO",
        "str_ctrl",
        "strcmp_x",
        "mem_buf",
        "is_valid",
        "to_lower",
        "SIG_ctrl",
        "SIGABRT",
        "sig_ctrl",
        "signal_mpc",
        "int_ctrl",
        "int32_ctrl",
        "uint_ctrl",
        "uint8_mpc",
    ] {
        assert!(
            validate_prefix(bad).is_err(),
            "reserved C99 §7.26 prefix '{bad}' must be rejected"
        );
    }
    for ok in [
        "empqp_ctrl",
        "ecu_mpc",
        "eft_ctr",
        "coupled_4d_f64_z",
        "mpc_v1",
        "ctrl_a",
    ] {
        assert!(
            validate_prefix(ok).is_ok(),
            "valid prefix '{ok}' must be accepted"
        );
    }

    // 2. Negative `theta_scale` rejected; zero (frozen) `theta_scale` preserves exact thin interval.
    let mut sol_neg = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 5.0],
        theta_scale: vec![1.0, -2.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, 0.0, -1.0, 0.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0, 5.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 0.0],
        g_z: vec![0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    assert!(matches!(
        generate_c99(&sol_neg, &CodegenOptions::default().with_prefix("neg_sc")),
        Err(CodegenError::InvalidDimensions(_))
    ));

    // Frozen dim j=1 (theta_scale[1] == 0.0, center=5.0): dom_lo_pad[1] and dom_hi_pad[1] must hug 5.0 +- tol,
    // NOT fabricate [4.0, 6.0].
    sol_neg.theta_scale[1] = 0.0;
    let prep_frozen = crate::bvh::PreparedController::build(
        &sol_neg,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("froz_ok"),
    )
    .expect("frozen dim must succeed");
    assert!(
        (prep_frozen.dom_lo_pad[1] - 5.0).abs() <= 1e-5
            && (prep_frozen.dom_hi_pad[1] - 5.0).abs() <= 1e-5,
        "frozen dim must not fabricate [-1, 1] box: lo={}, hi={}",
        prep_frozen.dom_lo_pad[1],
        prep_frozen.dom_hi_pad[1]
    );

    // 3. Emitted C99 guards `#pragma STDC FP_CONTRACT OFF` for Clang/non-GCC (so GCC `-Wall -Werror`
    //    never triggers `-Wunknown-pragmas`) and emits `t_hat` finiteness guards in both
    //    `normalize_and_check_domain` and `eval_region`.
    let g_froz = generate_c99(
        &sol_neg,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("froz_ok"),
    )
    .unwrap();
    assert!(g_froz
        .source_c
        .contains("#elif defined(__clang__) || !defined(__GNUC__)\n#pragma STDC FP_CONTRACT OFF"));
    assert!(!g_froz
        .source_c
        .contains("#else\n#pragma STDC FP_CONTRACT OFF"));
    assert_eq!(
        g_froz
            .source_c
            .matches("if (s_froz_ok_is_finite(t_hat[j]) == 0U)")
            .count(),
        2,
        "both normalize_and_check_domain and eval_region must check t_hat finiteness"
    );

    // 4. 32-bit `size_t` product overflow rejected cleanly on 64-bit hosts (both BVH & OHDD).
    #[cfg(target_pointer_width = "64")]
    {
        // Individual dims fit in u32 (`n_regions = 1_000_000`, `p = 5_000`), but `n_regions * 2 * p` > u32::MAX!
        let ovf_bvh = crate::wcet::WcetReport::compute(
            5_000,
            1,
            1_000_000,
            1_000_000,
            1_000_000,
            20,
            100,
            1,
            10,
            ScalarType::F32,
            crate::wcet::BvhWcetLayout {
                bvh_idx_u16: false,
                hs_off_u16: false,
                hs_payload_bytes: 1_000_000 * 5_001 * 4,
                provably_finite_dots: true,
                storage_scalar: ScalarType::F32,
                boundary_policy: CodegenBoundaryPolicy::Strict,
                extra_domain_bytes: 0,
                extra_clip_bytes: 0,
            },
        );
        assert!(matches!(ovf_bvh, Err(CodegenError::InvalidDimensions(_))));

        let ovf_ohdd = crate::wcet::WcetReport::compute_ohdd(
            5_000,
            1,
            1_000_000,
            1_000_000,
            100,
            100,
            1_000_000,
            1_000_000,
            10,
            2,
            8,
            0,
            0,
            ScalarType::F32,
        );
        assert!(matches!(ovf_ohdd, Err(CodegenError::InvalidDimensions(_))));
    }

    // 5. Dual-branch OHDD with DAG emits `OHDD_MAX_VISITS`, `OHDD_DAG_MERGES`, and `n_vis >= (1U + MAX_DUAL)` guard.
    let sol_grid = empqp_offline::solve_explicit(&make_box_qp_9cr());
    let g_ohdd_dag = generate_c99(
        &sol_grid,
        &CodegenOptions::default()
            .with_prefix("dag_dual")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(
                OhddCodegenConfig::default()
                    .with_max_dual_branches(4)
                    .with_enable_dag(true),
            ),
    )
    .expect("dual-branch DAG OHDD codegen");
    assert!(g_ohdd_dag.header_h.contains("DAG_DUAL_OHDD_MAX_VISITS"));
    assert!(g_ohdd_dag.header_h.contains("DAG_DUAL_OHDD_DAG_MERGES"));
    assert!(g_ohdd_dag
        .source_c
        .contains("for (visit = 0U; visit < DAG_DUAL_OHDD_MAX_VISITS; ++visit)"));
    assert!(g_ohdd_dag
        .source_c
        .contains("if ((sp == 0U) || (n_vis >= (1U + DAG_DUAL_OHDD_MAX_DUAL)))"));
}

#[test]
fn test_codegen_high_param_dim_33_and_36_multi_region_bvh_and_ohdd() {
    for p in [33usize, 36] {
        let (n, m) = (2usize, 4usize);
        let mut f_th = vec![0.0; n * p];
        for j in 0..p {
            f_th[j] = -0.15 / ((j + 1) as f64);
            f_th[p + j] = if j.is_multiple_of(2) { 0.14 } else { -0.13 } / ((j + 1) as f64);
        }
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0, 0.25, 0.25, 2.0],
            f: vec![0.0, 0.0],
            f_th,
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![0.03, 0.03, 0.03, 0.03],
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let sol = solve_with_settings(&raw, &SolveSettings::default());
        assert_eq!(sol.status, empqp_core::types::SolveStatus::Solved);
        assert!(
            sol.n_regions >= 5,
            "p={p}: expected multi-region partition, got {}",
            sol.n_regions
        );
        let eval_f64 = ExplicitEvaluator::new(sol.clone());
        let mut ws = OnlineWorkspace::new(n, m);
        let mut z_rust = vec![0.0; n];

        let mut probes: Vec<Vec<f64>> = (0..sol.n_regions)
            .map(|r| sol.region_cheb_center(r).to_vec())
            .collect();
        probes.push(vec![0.0; p]);
        probes.push(
            (0..p)
                .map(|j| if j.is_multiple_of(2) { 0.7 } else { -0.6 })
                .collect(),
        );

        for mode in [CodegenIndexMode::Bvh, CodegenIndexMode::TondelOhdd] {
            for scalar in [ScalarType::F64, ScalarType::F32] {
                let opts = CodegenOptions::default()
                    .with_prefix(format!("highp_{p}"))
                    .with_index_mode(mode)
                    .with_scalar(scalar)
                    .with_max_bvh_leaf_size(2)
                    .with_ohdd_config(OhddCodegenConfig::default().with_max_leaf(2));
                let gen = generate_c99(&sol, &opts).expect("generate C99 for p>32");
                assert_eq!(gen.wcet.n_regions, sol.n_regions);
                assert!(gen.wcet.flash_bytes_total > 0);
                if scalar == ScalarType::F64 {
                    let prep = crate::bvh::PreparedController::build(&sol, &opts).unwrap();
                    for pt in &probes {
                        let r_out = eval_f64.evaluate_into(pt, &mut z_rust, &mut ws);
                        assert_eq!(r_out.status, EvalStatus::HitExplicit);
                        let (c_st, _c_reg, z_c) = match mode {
                            CodegenIndexMode::Bvh => simulate_bvh_c99(&prep, pt),
                            CodegenIndexMode::TondelOhdd => simulate_ohdd_c99(&prep, pt),
                            CodegenIndexMode::FastBst => unreachable!(),
                        };
                        assert!(c_st == 0 || c_st == 1, "p={p} {mode:?} missed probe");
                        for i in 0..n {
                            assert!((z_c[i] - z_rust[i]).abs() <= 1e-11);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_compact_u16_unified_planes_and_adaptive_region_mid() {
    // 1. Multi-CR 4D QP: verify compact 6 B OHDD nodes / 4 B BVH nodes, unified deduplicated
    //    `s_<prefix>_planes` + `s_<prefix>_hs_refs`, CSR `ohdd_leaf_offs`, and branchless traversal.
    let sol = solve_with_settings(&make_4d_multiregion_qp(), &SolveSettings::default());
    assert!(sol.n_regions >= 50);

    let g_ohdd = generate_c99(
        &sol,
        &CodegenOptions::default()
            .with_prefix("opt_ohdd")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd),
    )
    .unwrap();
    assert!(g_ohdd
        .source_c
        .contains("sizeof(opt_ohdd_ohdd_node_t) == 6U"));
    assert!(g_ohdd
        .source_c
        .contains("static const uint16_t s_opt_ohdd_ohdd_leaf_offs["));
    assert!(g_ohdd
        .source_c
        .contains("static const uint16_t s_opt_ohdd_ohdd_leaf_regs["));
    assert!(g_ohdd.source_c.contains("s_opt_ohdd_planes["));
    assert!(g_ohdd
        .source_c
        .contains("static const uint16_t s_opt_ohdd_hs_refs["));
    assert!(g_ohdd.source_c.contains("s_opt_ohdd_laws["));
    assert!(g_ohdd
        .source_c
        .contains("if (dot <= pl[OPT_OHDD_N_PARAMS])"));

    let g_bvh = generate_c99(
        &sol,
        &CodegenOptions::default()
            .with_prefix("opt_bvh")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::Bvh),
    )
    .unwrap();
    assert!(g_bvh.source_c.contains("sizeof(opt_bvh_bvh_node_t) == 4U"));
    assert!(g_bvh
        .source_c
        .contains("static const uint16_t s_opt_bvh_bvh_order["));
    assert!(g_bvh.source_c.contains("s_opt_bvh_planes["));

    // 2. High-cancellation F32 affine law MUST retain `region_mid` to preserve 24-bit accuracy.
    let sol_cancel = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        // Narrow region [0.99, 1.0]: f*t + g = 1000*t - 995 has amp_orig ~ 1995 vs amp_loc ~ 5!
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, -0.99],
        cheb_centers: vec![0.995],
        cheb_radii_norm: vec![0.005],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1000.0],
        g_z: vec![-995.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let g_cancel = generate_c99(
        &sol_cancel,
        &CodegenOptions::default()
            .with_prefix("keep_mid")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd),
    )
    .unwrap();
    assert!(
        g_cancel.source_c.contains("s_keep_mid_region_mid["),
        "high-cancellation F32 law must retain region_mid"
    );
    let prep_cancel = crate::bvh::PreparedController::build(
        &sol_cancel,
        &CodegenOptions::default()
            .with_prefix("keep_mid")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd),
    )
    .unwrap();
    let (st, reg, z) = simulate_ohdd_c99(&prep_cancel, &[0.995_f32 as f64]);
    assert_eq!((st, reg), (0, Some(0)));
    assert!(
        z[0].abs() < 1.0e-4,
        "retained region_mid must avoid cancellation error (got {})",
        z[0]
    );

    // 3. Scale-invariant tiny-amplitude F32 counterexample:
    //    z = 4e-6 * t - 3.99e-6 on narrow [0.99, 1.0] (amp_orig ~ 8e-6 vs amp_loc ~ 2e-8).
    //    Must NOT elide `region_mid` due to any absolute floor, preserving full f32 precision.
    let sol_tiny_f32 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, -0.99],
        cheb_centers: vec![0.995],
        cheb_radii_norm: vec![0.005],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![4.0e-6],
        g_z: vec![-3.99e-6],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let opts_tiny = CodegenOptions::default()
        .with_prefix("tiny_f32")
        .with_scalar(ScalarType::F32)
        .with_index_mode(CodegenIndexMode::TondelOhdd);
    let g_tiny = generate_c99(&sol_tiny_f32, &opts_tiny).unwrap();
    assert!(
        g_tiny.source_c.contains("s_tiny_f32_region_mid["),
        "tiny-amplitude F32 law must retain region_mid (scale-invariant guard)"
    );
    let prep_tiny = crate::bvh::PreparedController::build(&sol_tiny_f32, &opts_tiny).unwrap();
    let t_q = 0.9975_f32 as f64;
    let z_ref = 4.0e-6 * t_q - 3.99e-6;
    let (st_t, reg_t, z_t) = simulate_ohdd_c99(&prep_tiny, &[t_q]);
    assert_eq!((st_t, reg_t), (0, Some(0)));
    assert!(
        (z_t[0] - z_ref).abs() < 1.0e-11,
        "tiny-amplitude F32 law lost accuracy: got {:e}, ref {:e}",
        z_t[0],
        z_ref
    );

    // 4. Narrow high-offset F64 counterexample:
    //    z = 2e5 * t + g_z on [0.999996, 1.0] (amp_orig ~ 4e5 vs amp_loc ~ 0.4, ratio ~ 1e6 > 64).
    //    Must retain `region_mid` so F64 evaluation matches exact 106-bit `f_z * t + g_z` to < 1e-12.
    let f_narrow = 2.0e5_f64;
    let g_narrow_val = -199_999.6_f64;
    let sol_narrow_f64 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, -0.999996],
        cheb_centers: vec![0.999998],
        cheb_radii_norm: vec![2.0e-6],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![f_narrow],
        g_z: vec![g_narrow_val],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let opts_narrow = CodegenOptions::default()
        .with_prefix("narrow_f64")
        .with_scalar(ScalarType::F64)
        .with_index_mode(CodegenIndexMode::TondelOhdd);
    let g_narrow = generate_c99(&sol_narrow_f64, &opts_narrow).unwrap();
    assert!(
        g_narrow.source_c.contains("s_narrow_f64_region_mid["),
        "narrow high-offset F64 law must retain region_mid (64x guard)"
    );
    let prep_narrow = crate::bvh::PreparedController::build(&sol_narrow_f64, &opts_narrow).unwrap();
    let t_narrow = 0.999998_f64;
    let (p_hi, p_lo) = empqp_core::eft::eft_dot(&[f_narrow], &[t_narrow]);
    let (s_hi, s_lo) = empqp_core::eft::two_sum(g_narrow_val, p_hi);
    let z_exact_narrow = s_hi + (s_lo + p_lo);
    let (st_n, reg_n, z_n) = simulate_ohdd_c99(&prep_narrow, &[t_narrow]);
    assert_eq!((st_n, reg_n), (0, Some(0)));
    assert!(
        (z_n[0] - z_exact_narrow).abs() < 1.0e-12,
        "narrow F64 law exceeded 1e-12 accuracy bound: got {:e}, exact {:e}, diff {:e}",
        z_n[0],
        z_exact_narrow,
        (z_n[0] - z_exact_narrow).abs()
    );
}

#[test]
fn test_output_indices_duplicates_permutations_and_u32_promotion() {
    let sol = solve_simple();

    // Duplicate output indices must be rejected cleanly.
    let err_dup = generate_c99(
        &sol,
        &CodegenOptions::default().with_output_indices(vec![0, 0]),
    );
    assert!(matches!(
        err_dup,
        Err(CodegenError::InvalidOutputIndices(_))
    ));

    // Reverse-order permutation must succeed and match permuted primal outputs.
    let perm = vec![1, 0];
    let eval_ref = ExplicitEvaluator::new(sol.clone());
    let mut ws = OnlineWorkspace::default();
    let mut z_ref = vec![0.0; sol.n];
    let probe = sol.region_cheb_center(0);
    let r_out = eval_ref.evaluate_into(probe, &mut z_ref, &mut ws);
    assert_eq!(r_out.status, EvalStatus::HitExplicit);

    for mode in [CodegenIndexMode::Bvh, CodegenIndexMode::TondelOhdd] {
        let opts = CodegenOptions::default()
            .with_prefix("perm_ctrl")
            .with_index_mode(mode)
            .with_output_indices(perm.clone());
        let prep = crate::bvh::PreparedController::build(&sol, &opts).unwrap();
        let (st, _reg, z_c) = match mode {
            CodegenIndexMode::Bvh => simulate_bvh_c99(&prep, probe),
            CodegenIndexMode::TondelOhdd => simulate_ohdd_c99(&prep, probe),
            CodegenIndexMode::FastBst => unreachable!(),
        };
        assert_eq!(st, 0);
        assert_eq!(z_c.len(), 2);
        assert!((z_c[0] - z_ref[1]).abs() < 1e-12);
        assert!((z_c[1] - z_ref[0]).abs() < 1e-12);
    }

    // Partition with `nr = 65_536` (> u16::MAX) must cleanly promote BVH & OHDD index tables to uint32_t.
    let nr = 65_536usize;
    let mut offsets = Vec::with_capacity(nr + 1);
    let mut a_reg = Vec::with_capacity(nr * 2);
    let mut b_reg = Vec::with_capacity(nr * 2);
    let mut cheb_centers = Vec::with_capacity(nr);
    let mut cheb_radii_norm = Vec::with_capacity(nr);
    let mut f_z = Vec::with_capacity(nr);
    let mut g_z = Vec::with_capacity(nr);
    offsets.push(0u64);
    let w = 2.0 / (nr as f64);
    for r in 0..nr {
        let lo = -1.0 + (r as f64) * w;
        let hi = if r + 1 == nr {
            1.0
        } else {
            -1.0 + ((r + 1) as f64) * w
        };
        a_reg.push(1.0);
        b_reg.push(hi);
        a_reg.push(-1.0);
        b_reg.push(-lo);
        offsets.push(b_reg.len() as u64);
        cheb_centers.push(0.5 * (lo + hi));
        cheb_radii_norm.push(0.5 * (hi - lo));
        f_z.push(1.0);
        g_z.push((r as f64) * 1e-4);
    }
    let big_sol = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: nr,
        region_halfspace_offsets: offsets,
        a_reg,
        b_reg,
        cheb_centers,
        cheb_radii_norm,
        region_flags: vec![0; nr],
        active_offsets: vec![0; nr + 1],
        active_indices: vec![],
        f_z,
        g_z,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let gen_bvh = generate_c99(
        &big_sol,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("big_u32_bvh")
            .with_scalar(ScalarType::F32),
    )
    .expect("65536-region BVH codegen");
    assert!(gen_bvh
        .source_c
        .contains("sizeof(big_u32_bvh_bvh_node_t) == 8U"));
    assert!(gen_bvh
        .source_c
        .contains("static const uint32_t s_big_u32_bvh_bvh_order[65536U]"));
    assert!(gen_bvh
        .source_c
        .contains("static const uint32_t s_big_u32_bvh_hs_offsets[65537U]"));

    let gen_ohdd = generate_c99(
        &big_sol,
        &CodegenOptions::default()
            .with_prefix("big_u32_ohdd")
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(OhddCodegenConfig::default().with_max_leaf(65_536)),
    )
    .expect("65536-region single-leaf OHDD codegen");
    assert!(gen_ohdd
        .source_c
        .contains("static const uint32_t s_big_u32_ohdd_ohdd_leaf_regs[65536U]"));
    assert!(gen_ohdd
        .source_c
        .contains("static const uint32_t s_big_u32_ohdd_hs_offsets[65537U]"));
}

#[test]
fn test_ohdd_multi_node_u16_to_u32_leaf_bit_boundary() {
    let make_1d = |nr: usize| -> ExplicitSolution {
        let mut offsets = Vec::with_capacity(nr + 1);
        let mut a_reg = Vec::with_capacity(nr * 2);
        let mut b_reg = Vec::with_capacity(nr * 2);
        let mut cheb_centers = Vec::with_capacity(nr);
        let mut cheb_radii_norm = Vec::with_capacity(nr);
        let mut f_z = Vec::with_capacity(nr);
        let mut g_z = Vec::with_capacity(nr);
        offsets.push(0u64);
        let w = 2.0 / (nr as f64);
        for r in 0..nr {
            let lo = -1.0 + (r as f64) * w;
            let hi = if r + 1 == nr {
                1.0
            } else {
                -1.0 + ((r + 1) as f64) * w
            };
            a_reg.push(1.0);
            b_reg.push(hi);
            a_reg.push(-1.0);
            b_reg.push(-lo);
            offsets.push(b_reg.len() as u64);
            cheb_centers.push(0.5 * (lo + hi));
            cheb_radii_norm.push(0.5 * (hi - lo));
            f_z.push(1.0);
            g_z.push((r as f64) * 1e-4);
        }
        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 2,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: nr,
            region_halfspace_offsets: offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm,
            region_flags: vec![0; nr],
            active_offsets: vec![0; nr + 1],
            active_indices: vec![],
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    };

    // Multi-node OHDD 15-bit node/leaf promotion boundary:
    // - `nr = 32_767` yields < 32,768 internal nodes & leaves -> compact 6 B uint16_t nodes and 0x8000U LEAF_BIT.
    // - `nr = 33_000` crosses >= 32,768 internal nodes / leaves -> promotes cleanly to 12 B uint32_t nodes and 0x80000000U LEAF_BIT.
    let sol_u16 = make_1d(32_767);
    let gen_u16 = generate_c99(
        &sol_u16,
        &CodegenOptions::default()
            .with_prefix("ohdd_u16_edge")
            .with_scalar(ScalarType::F64)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(OhddCodegenConfig::default().with_max_leaf(1)),
    )
    .expect("32767-region OHDD codegen");
    assert!(gen_u16.wcet.ohdd_n_internal < 32_768 && gen_u16.wcet.ohdd_n_leaves < 32_768);
    assert!(gen_u16.wcet.ohdd_n_internal >= 32_000 && gen_u16.wcet.ohdd_n_leaves >= 32_000);
    assert!(gen_u16
        .header_h
        .contains("OHDD_U16_EDGE_OHDD_LEAF_BIT      ((uint32_t)0x8000U)"));
    assert!(gen_u16
        .header_h
        .contains("OHDD_U16_EDGE_OHDD_IDX_MASK      ((uint32_t)0x7FFFU)"));
    assert!(gen_u16
        .source_c
        .contains("sizeof(ohdd_u16_edge_ohdd_node_t) == 6U"));

    let sol_u32 = make_1d(33_000);
    let gen_u32 = generate_c99(
        &sol_u32,
        &CodegenOptions::default()
            .with_prefix("ohdd_u32_edge")
            .with_scalar(ScalarType::F64)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(OhddCodegenConfig::default().with_max_leaf(1)),
    )
    .expect("33000-region OHDD codegen");
    assert!(gen_u32.wcet.ohdd_n_leaves >= 32_768 || gen_u32.wcet.ohdd_n_internal >= 32_768);
    assert!(gen_u32
        .header_h
        .contains("OHDD_U32_EDGE_OHDD_LEAF_BIT      ((uint32_t)0x80000000U)"));
    assert!(gen_u32
        .header_h
        .contains("OHDD_U32_EDGE_OHDD_IDX_MASK      ((uint32_t)0x7FFFFFFFU)"));
    assert!(gen_u32
        .source_c
        .contains("sizeof(ohdd_u32_edge_ohdd_node_t) == 12U"));
}

/// Classic discrete double-integrator MPC (`x_{k+1} = [1 1; 0 1] x_k + [0.5; 1] u_k`, `|u_k| <= 1`).
fn make_double_integrator_mpc(horizon: usize, r_weight: f64, theta_box: [f64; 2]) -> MpqpRaw {
    let n = horizon;
    let p = 2usize;
    let m = 2 * n;
    // Compute A^k and A^{k-1-j} B for k = 1..=n
    let mut sx = vec![0.0_f64; 2 * n * 2]; // (2n x 2)
    let mut su = vec![0.0_f64; 2 * n * n]; // (2n x n)
    for k in 1..=n {
        let kf = k as f64;
        // A^k = [1, k; 0, 1]
        let row0 = 2 * (k - 1);
        let row1 = row0 + 1;
        sx[row0 * 2] = 1.0;
        sx[row0 * 2 + 1] = kf;
        sx[row1 * 2] = 0.0;
        sx[row1 * 2 + 1] = 1.0;
        for j in 0..k {
            let d = (k - 1 - j) as f64;
            // A^d * [0.5; 1.0] = [0.5 + d; 1.0]
            su[row0 * n + j] = 0.5 + d;
            su[row1 * n + j] = 1.0;
        }
    }
    // Q = I_2 (terminal weight 2.0 * I_2 for nice multi-region conditioning), R = r_weight * I_n
    let mut h = vec![0.0_f64; n * n];
    let mut f_th = vec![0.0_f64; n * p];
    for r_row in 0..(2 * n) {
        let q_w = if r_row >= 2 * (n - 1) { 2.0 } else { 1.0 };
        for i in 0..n {
            let sui = su[r_row * n + i];
            for j in 0..n {
                h[i * n + j] += q_w * sui * su[r_row * n + j];
            }
            for t in 0..p {
                f_th[i * p + t] += q_w * sui * sx[r_row * p + t];
            }
        }
    }
    for i in 0..n {
        h[i * n + i] += r_weight;
    }
    let mut a = vec![0.0_f64; m * n];
    let b = vec![1.0_f64; m];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
    }
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b,
        b_th: vec![0.0; m * p],
        thmin: vec![-theta_box[0], -theta_box[1]],
        thmax: vec![theta_box[0], theta_box[1]],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

#[test]
fn test_fast_bst_default_mode_options_and_contracts() {
    let opts_def = CodegenOptions::default();
    assert_eq!(opts_def.index_mode, CodegenIndexMode::FastBst);
    assert_eq!(opts_def.boundary_policy, CodegenBoundaryPolicy::Auto);
    assert_eq!(
        opts_def.effective_boundary_policy(),
        CodegenBoundaryPolicy::Extrapolate
    );
    assert_eq!(
        CodegenBoundaryPolicy::Auto.resolve(CodegenIndexMode::TondelOhdd),
        CodegenBoundaryPolicy::Strict
    );
    assert_eq!(
        CodegenBoundaryPolicy::Auto.resolve(CodegenIndexMode::Bvh),
        CodegenBoundaryPolicy::Strict
    );

    let sol = solve_simple();

    // Blocker-2: FastBst + Strict MUST be rejected fail-closed!
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_boundary_policy(CodegenBoundaryPolicy::Strict)
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    // Blocker-1: fast_bst_max_nodes == 0 MUST be rejected!
    assert!(matches!(
        generate_c99(&sol, &CodegenOptions::default().with_fast_bst_max_nodes(0)),
        Err(CodegenError::InvalidOption(_))
    ));
    // Minor-3: raw f64 min > max must be rejected BEFORE f32 quantization collapses them!
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default()
                .with_scalar(ScalarType::F32)
                .with_output_clip(vec![1.0 + 1.0e-8, -1.0], vec![1.0, 1.0])
        ),
        Err(CodegenError::InvalidOption(_))
    ));

    // Invalid option checks for new v1.0.1 options.
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default()
                .with_scalar(ScalarType::F32)
                .with_storage_scalar(ScalarType::F64)
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(&sol, &CodegenOptions::default().with_law_dedup_tol(-1.0e-5)),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_law_dedup_tol(f64::NAN)
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_output_clip_min(vec![-1.0]) // wrong len != 2
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_output_clip_min(vec![f64::INFINITY, -1.0])
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_output_clip_max(vec![f64::NEG_INFINITY, 1.0])
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_output_clip(vec![2.0, -1.0], vec![1.0, 1.0])
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default().with_clip_prune_saturated(true) // missing clip bounds
        ),
        Err(CodegenError::InvalidOption(_))
    ));
    assert!(matches!(
        generate_c99(
            &sol,
            &CodegenOptions::default()
                .with_index_mode(CodegenIndexMode::Bvh)
                .with_output_clip(vec![-1.0, -1.0], vec![1.0, 1.0])
                .with_clip_prune_saturated(true)
        ),
        Err(CodegenError::InvalidOption(_))
    ));

    // Check FastBst Mode A (inline) and Mode B (table) C99 contracts + determinism.
    for (inline_lim, expect_inlined) in [(128usize, true), (0usize, false)] {
        for scalar in [ScalarType::F64, ScalarType::F32] {
            let opts = CodegenOptions::default()
                .with_prefix("fbst_ctrl")
                .with_scalar(scalar)
                .with_inline_node_limit(inline_lim);
            let gen1 = generate_c99(&sol, &opts).unwrap();
            let gen2 = generate_c99(&sol, &opts).unwrap();
            assert_eq!(gen1, gen2, "FastBst must be bit-deterministic");

            assert_eq!(gen1.wcet.index_mode, CodegenIndexMode::FastBst);
            assert_eq!(gen1.wcet.fast_bst_is_inlined, expect_inlined);
            assert!(gen1.wcet.fast_bst_n_unique_laws >= 1);
            assert!(gen1.wcet.fast_bst_n_unique_laws <= sol.n_regions);
            assert_eq!(gen1.wcet.worst_case_halfspace_dots, 0);
            assert_eq!(gen1.wcet.flash_bytes_bvh, 0);
            assert_eq!(gen1.wcet.flash_bytes_halfspaces, 0);

            // FastBst MUST NOT emit FP_CONTRACT OFF (allow native FMA!).
            assert!(!gen1.source_c.contains("FP_CONTRACT OFF"));
            assert!(!gen1.source_c.contains("fp_contract(off)"));
            assert!(gen1.header_h.contains("EMPQP_CG_EXTRAPOLATED  = 4"));
            assert!(gen1.header_h.contains("fbst_ctrl_eval_fast"));
            assert!(gen1.header_h.contains("EMPQP_CG_RESTRICT"));

            for src in [&gen1.header_h, &gen1.source_c] {
                assert!(!src.contains("<stdlib.h>"));
                assert!(!src.contains("<math.h>"));
                assert!(!src.contains("malloc"));
                assert!(!src.contains("NaN"));
                assert!(!src.contains("INFINITY"));
                assert!(!src.contains("[0U] = {"));
            }
        }
    }
}

#[test]
fn test_fast_bst_eval_parity_inline_table_and_mixed_precision() {
    let sol9 = solve_with_settings(&make_box_qp_9cr(), &SolveSettings::default());
    let sol4d = solve_with_settings(&make_4d_multiregion_qp(), &SolveSettings::default());

    for (tag, sol) in [("nr9", &sol9), ("nr50plus", &sol4d)] {
        let eval_ref = ExplicitEvaluator::new(sol.clone());
        let mut ws = OnlineWorkspace::default();
        let mut z_rust = vec![0.0; sol.n];
        let mut probes: Vec<Vec<f64>> = (0..sol.n_regions)
            .map(|r| sol.region_cheb_center(r).to_vec())
            .collect();
        let mut rng = 0x517C_C1B7_2722_0A95_u64;
        for _ in 0..800 {
            let mut pt = vec![0.0; sol.p];
            for j in 0..sol.p {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = 2.0 * (((rng >> 11) as f64) / ((1u64 << 53) as f64)) - 1.0;
                pt[j] = sol.theta_center[j] + u * sol.theta_scale[j];
            }
            probes.push(pt);
        }

        // Inline F64, Table F64, and Mixed F64-compute + F32-storage!
        for (cfg_name, opts, z_tol) in [
            (
                "inline_f64",
                CodegenOptions::default()
                    .with_prefix("fb_in")
                    .with_inline_node_limit(256),
                1.0e-10,
            ),
            (
                "table_f64",
                CodegenOptions::default()
                    .with_prefix("fb_tb")
                    .with_inline_node_limit(0),
                1.0e-10,
            ),
            (
                "mixed_f64_f32store",
                CodegenOptions::default()
                    .with_prefix("fb_mx")
                    .with_scalar(ScalarType::F64)
                    .with_storage_scalar(ScalarType::F32)
                    .with_inline_node_limit(0),
                1.0e-4,
            ),
        ] {
            let prep = crate::bvh::PreparedController::build(sol, &opts).unwrap();
            let crate::bvh::PreparedIndex::FastBst(ref fbst) = prep.index else {
                panic!("expected FastBst");
            };
            let mut max_err = 0.0_f64;
            for pt in &probes {
                let r_out = eval_ref.evaluate_into(pt, &mut z_rust, &mut ws);
                assert_eq!(r_out.status, EvalStatus::HitExplicit);
                let (_lid, z_fb) = fbst.eval_point(pt, &prep.dom_lo, &prep.dom_hi, None);
                for i in 0..sol.n {
                    max_err = max_err.max((z_fb[i] - z_rust[i]).abs());
                }
            }
            assert!(
                max_err <= z_tol,
                "{tag} ({cfg_name}): max_err={max_err:.3e} > {z_tol:.3e}"
            );
        }

        // Verify mixed precision strictly reduces table Flash vs full F64 storage.
        let g_f64 = generate_c99(
            sol,
            &CodegenOptions::default()
                .with_prefix("fl_f64")
                .with_inline_node_limit(0),
        )
        .unwrap();
        let g_mix = generate_c99(
            sol,
            &CodegenOptions::default()
                .with_prefix("fl_mix")
                .with_scalar(ScalarType::F64)
                .with_storage_scalar(ScalarType::F32)
                .with_inline_node_limit(0),
        )
        .unwrap();
        assert!(
            g_mix.wcet.flash_bytes_laws < g_f64.wcet.flash_bytes_laws,
            "{tag}: mixed F32 storage must shrink law Flash ({} vs {})",
            g_mix.wcet.flash_bytes_laws,
            g_f64.wcet.flash_bytes_laws
        );
        assert!(g_mix.wcet.flash_bytes_total < g_f64.wcet.flash_bytes_total);
    }
}

#[test]
fn test_fast_bst_clip_prune_saturated_accept_and_reject() {
    // 1. Accept case: 1D-input double-integrator MPC (N=5, u0 in [-1, 1], output_indices=[0]).
    //    Unsaturated laws extrapolate cleanly past ±1 so clipping recovers exact control everywhere!
    let raw_mpc = make_double_integrator_mpc(5, 0.2, [6.0, 4.0]);
    let sol_mpc = solve_with_settings(&raw_mpc, &SolveSettings::default());
    assert_eq!(sol_mpc.status, SolveStatus::Solved);
    assert!(sol_mpc.n_regions >= 15);

    let g_unpruned = generate_c99(
        &sol_mpc,
        &CodegenOptions::default()
            .with_prefix("mpc_unp")
            .with_output_indices(vec![0]),
    )
    .unwrap();
    let opts_pruned = CodegenOptions::default()
        .with_prefix("mpc_pru")
        .with_output_indices(vec![0])
        .with_output_clip(vec![-1.0], vec![1.0])
        .with_clip_prune_saturated(true);
    let g_pruned = generate_c99(&sol_mpc, &opts_pruned)
        .expect("1D-input double integrator MPC clip_prune_saturated must verify and succeed");
    assert!(
        g_pruned.wcet.fast_bst_pruned_saturated >= 2,
        "expected >= 2 saturated regions pruned, got {}",
        g_pruned.wcet.fast_bst_pruned_saturated
    );
    assert!(
        g_pruned.wcet.fast_bst_n_unique_laws < g_unpruned.wcet.fast_bst_n_unique_laws,
        "pruning must reduce unique laws ({} vs {})",
        g_pruned.wcet.fast_bst_n_unique_laws,
        g_unpruned.wcet.fast_bst_n_unique_laws
    );

    // 2. Coupled 2-output QP with non-box constraint `z0 + z1 <= 1.2` and box clip `[-1, 1]^2`:
    //    Major-2's finite-clip-bound filter MUST keep the `(1.0, 0.2)` / `(0.2, 1.0)` vertices
    //    unpruned, while pruning ONLY the 3 box corners `(-1,-1),(1,-1),(-1,1)` whose equivalence
    //    is strictly LP-certified! Verify 100% parity against Exact ExplicitEvaluator!
    let raw_coupled = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.0, 1.5, 1.5, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![
            1.0, 0.0, // z0 <= 1
            -1.0, 0.0, // -z0 <= 1
            0.0, 1.0, // z1 <= 1
            0.0, -1.0, // -z1 <= 1
            1.0, 1.0, // z0 + z1 <= 1.2
        ],
        b: vec![1.0, 1.0, 1.0, 1.0, 1.2],
        b_th: vec![0.0; 10],
        thmin: vec![-3.0, -3.0],
        thmax: vec![3.0, 3.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_coupled = solve_with_settings(&raw_coupled, &SolveSettings::default());
    assert_eq!(sol_coupled.status, SolveStatus::Solved);
    let opts_coupled = CodegenOptions::default()
        .with_prefix("cpl_prune")
        .with_output_clip(vec![-1.0, -1.0], vec![1.0, 1.0])
        .with_clip_prune_saturated(true);
    let prep_coupled = crate::bvh::PreparedController::build(&sol_coupled, &opts_coupled)
        .expect("LP-certified box-corner pruning on raw_coupled must succeed");
    assert_eq!(prep_coupled.wcet.fast_bst_pruned_saturated, 3);
    let crate::bvh::PreparedIndex::FastBst(ref fbst_cpl) = prep_coupled.index else {
        panic!("expected FastBst");
    };
    let eval_cpl = ExplicitEvaluator::new(sol_coupled.clone());
    let mut ws_cpl = OnlineWorkspace::default();
    let mut z_cpl = vec![0.0; 2];
    let mut rng_cpl = 0xCAFE_BABE_1234_5678_u64;
    for _ in 0..1000 {
        let mut pt = [0.0; 2];
        for v in &mut pt {
            rng_cpl = rng_cpl
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = 3.0 * (2.0 * (((rng_cpl >> 11) as f64) / ((1u64 << 53) as f64)) - 1.0);
        }
        let st = eval_cpl.evaluate_into(&pt, &mut z_cpl, &mut ws_cpl);
        assert_eq!(st.status, EvalStatus::HitExplicit);
        let (_, z_b) = fbst_cpl.eval_point(
            &pt,
            &prep_coupled.dom_lo,
            &prep_coupled.dom_hi,
            prep_coupled.output_clip.as_ref(),
        );
        assert!(
            (z_b[0] - z_cpl[0]).abs() <= 1.0e-9 && (z_b[1] - z_cpl[1]).abs() <= 1.0e-9,
            "LP-certified coupled pruning mismatch at {pt:?}: got {z_b:?}, expected {z_cpl:?}"
        );
    }

    // 3. Reject case: saturated region touching finite `clip_max = 1.0` where the extrapolating
    //    neighbor agrees at the Chebyshev center (`2.5 >= 1.0`), YET violates `clip_max` at the
    //    bottom-left corner `(0, -1)` (`1.0 - 0.4 = 0.6 < 1.0`)! Exact LP polyhedral coverage
    //    proof MUST catch the corner violation and reject with `InvalidOption`!
    let sol_corner_fail = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            // R0: x in [-1, 0], y in [-1, 1] -> u = 1.0 + 3.0*x + 0.4*y
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
            // R1: x in [0, 1], y in [-1, 1] -> saturated constant u = 1.0 (touches clip_max = 1.0!)
            -1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
        ],
        b_reg: vec![0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        cheb_centers: vec![-0.5, 0.0, 0.5, 0.0],
        cheb_radii_norm: vec![0.5, 0.5],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![3.0, 0.4, 0.0, 0.0],
        g_z: vec![1.0, 1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let err_corner = generate_c99(
        &sol_corner_fail,
        &CodegenOptions::default()
            .with_prefix("bad_corner")
            .with_output_clip(vec![-1.0], vec![1.0])
            .with_clip_prune_saturated(true),
    );
    assert!(
        matches!(err_corner, Err(CodegenError::InvalidOption(_))),
        "corner-violating clip_prune_saturated MUST be rejected by LP proof (got {:?})",
        err_corner.map(|g| g.wcet)
    );
}

#[test]
fn test_fast_bst_review_regression_blockers_and_majors() {
    // -----------------------------------------------------------------------
    // 1. Blocker-1: Overlapping regions with distinct laws MUST fail closed
    //    with `FastBstSeparationFailed` (NEVER silently pick `dominant_law`),
    //    and `fast_bst_max_nodes` hard cap MUST fail closed!
    // -----------------------------------------------------------------------
    let sol_overlap = make_manual_2d_solution(&[
        (
            vec![
                ([1.0, 0.0], 0.5),
                ([-1.0, 0.0], 0.5),
                ([0.0, 1.0], 0.5),
                ([0.0, -1.0], 0.5),
            ],
            [0.0, 0.0],
            0.5,
            1.0, // law g = 1.0
        ),
        (
            vec![
                ([1.0, 0.0], 0.5),
                ([-1.0, 0.0], 0.5),
                ([0.0, 1.0], 0.5),
                ([0.0, -1.0], 0.5),
            ],
            [0.0, 0.0],
            0.4,
            5.0, // identical polytope, DIFFERENT law g = 5.0 -> inseparable!
        ),
    ]);
    let err_sep = generate_c99(
        &sol_overlap,
        &CodegenOptions::default().with_prefix("ov_fb"),
    );
    assert!(
        matches!(err_sep, Err(CodegenError::FastBstSeparationFailed(_))),
        "overlapping distinct-law regions must fail with FastBstSeparationFailed, got {:?}",
        err_sep.map(|g| g.wcet)
    );

    let sol9 = solve_with_settings(&make_box_qp_9cr(), &SolveSettings::default());
    let err_cap = generate_c99(
        &sol9,
        &CodegenOptions::default()
            .with_prefix("cap_fb")
            .with_fast_bst_max_nodes(1),
    );
    assert!(
        matches!(err_cap, Err(CodegenError::FastBstSeparationFailed(_))),
        "exceeding fast_bst_max_nodes must fail with FastBstSeparationFailed, got {:?}",
        err_cap.map(|g| g.wcet)
    );

    // -----------------------------------------------------------------------
    // 2. Blocker-3: Non-shifted (`use_shift == false`) coordinate offset (`c_eff = [500, 500]`)
    //    with a tiny `5e-14` normal perturbation MUST snap `a_phys` BEFORE computing `b_phys_raw`
    //    so there is ZERO `a_j * c_eff[j]` (= `2.5e-11`) shift bias!
    // -----------------------------------------------------------------------
    let cx = 500.0_f64;
    let cy = 500.0_f64;
    let eps_n = 5.0e-14_f64;
    let b_left = cx + eps_n * cy; // plane `1*x + 5e-14*y <= cx + 5e-14*cy` passes through `(cx, cy)`!
    let sol_shift = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![cx, cy],
        theta_scale: vec![1.0, 1.0],
        n_regions: 2,
        region_halfspace_offsets: vec![0, 4, 8],
        a_reg: vec![
            // R0: x + 5e-14*y <= b_left, x >= cx-1, y in [cy-1, cy+1]
            1.0, eps_n, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
            // R1: -x - 5e-14*y <= -b_left, x <= cx+1, y in [cy-1, cy+1]
            -1.0, -eps_n, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
        ],
        b_reg: vec![
            b_left,
            -(cx - 1.0),
            cy + 1.0,
            -(cy - 1.0),
            -b_left,
            cx + 1.0,
            cy + 1.0,
            -(cy - 1.0),
        ],
        cheb_centers: vec![cx - 0.5, cy, cx + 0.5, cy],
        cheb_radii_norm: vec![0.5, 0.5],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![0.0, 0.0, 0.0, 0.0],
        g_z: vec![-1.0, 1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let prep_shift = crate::bvh::PreparedController::build(
        &sol_shift,
        &CodegenOptions::default().with_prefix("sh_fb"),
    )
    .unwrap();
    let crate::bvh::PreparedIndex::FastBst(ref fbst_shift) = prep_shift.index else {
        panic!("expected FastBst");
    };
    assert!(
        !fbst_shift.use_shift,
        "test must exercise !use_shift denormalize_plane_eft path"
    );
    // Points just `1e-11` (< 2.5e-11 old bias!) to either side of `x = cx` MUST classify cleanly!
    let (_, zl) = fbst_shift.eval_point(
        &[cx - 1.0e-11, cy],
        &prep_shift.dom_lo,
        &prep_shift.dom_hi,
        None,
    );
    let (_, zr) = fbst_shift.eval_point(
        &[cx + 1.0e-11, cy],
        &prep_shift.dom_lo,
        &prep_shift.dom_hi,
        None,
    );
    assert_eq!(zl[0], -1.0, "left of shifted snapped plane failed");
    assert_eq!(zr[0], 1.0, "right of shifted snapped plane failed");

    // -----------------------------------------------------------------------
    // 3. Major-1: Scale-invariant normalized `law_dedup_tol` and `reg_is_saturated`
    //    under extreme theta scales (`1e6` and `1e-6`) and large coefficients (`1e12`).
    // -----------------------------------------------------------------------
    for &(scale_th, slope_diff_norm, expect_merged) in &[
        // Normalized slope difference `|df_hat| = 1e-10 <= 1e-9` even though physical slope is `1e-4` (scale=1e-6)!
        (1.0e-6_f64, 1.0e-10_f64, true),
        // Normalized slope difference `|df_hat| = 1e-3 > 1e-9` even though physical slope is `1e-9` (scale=1e6)!
        (1.0e6_f64, 1.0e-3_f64, false),
    ] {
        let phys_slope = slope_diff_norm / scale_th;
        let sol_sc = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 2,
            p: 1,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![scale_th],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 2, 4],
            a_reg: vec![1.0, -1.0, -1.0, 1.0],
            b_reg: vec![0.0, scale_th, 0.0, scale_th],
            cheb_centers: vec![-0.5 * scale_th, 0.5 * scale_th],
            cheb_radii_norm: vec![0.5, 0.5],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: vec![],
            f_z: vec![0.0, phys_slope],
            g_z: vec![1.0, 1.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let gen = generate_c99(&sol_sc, &CodegenOptions::default().with_prefix("sc_fb")).unwrap();
        if expect_merged {
            assert_eq!(
                gen.wcet.fast_bst_n_unique_laws, 1,
                "scale={scale_th:e}: normalized diff={slope_diff_norm:e} should deduplicate to 1 law"
            );
        } else {
            assert_eq!(
                gen.wcet.fast_bst_n_unique_laws, 2,
                "scale={scale_th:e}: normalized diff={slope_diff_norm:e} must keep 2 distinct laws"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 4. Major-2:
    //    (a) Single-sided clip (`u_max = [1.0]`, `u_min = [-inf]`) prunes ONLY
    //        the `+1.0` saturated regions and preserves `-1.0` regions accurately!
    //    (b) Tiny-output scaled problem (`u ~ 1e-7`) where absolute `1e-6` would
    //        falsely accept a wrong law -> relative tolerance rejects!
    // -----------------------------------------------------------------------
    let raw_mpc = make_double_integrator_mpc(5, 0.2, [6.0, 4.0]);
    let sol_mpc = solve_with_settings(&raw_mpc, &SolveSettings::default());
    let opts_one_sided = CodegenOptions::default()
        .with_prefix("one_side")
        .with_output_indices(vec![0])
        .with_output_clip(vec![f64::NEG_INFINITY], vec![1.0])
        .with_clip_prune_saturated(true);
    let prep_one = crate::bvh::PreparedController::build(&sol_mpc, &opts_one_sided)
        .expect("single-sided clip_prune_saturated must succeed cleanly");
    assert!(prep_one.wcet.fast_bst_pruned_saturated >= 1);
    let crate::bvh::PreparedIndex::FastBst(ref fbst_one) = prep_one.index else {
        panic!("expected FastBst");
    };
    let eval_mpc = ExplicitEvaluator::new(sol_mpc.clone());
    let mut ws = OnlineWorkspace::default();
    let mut z_ref = vec![0.0; sol_mpc.n];
    // Verify BOTH +1.0 and -1.0 saturated regions match exact solution to `< 1e-9`!
    for r in 0..sol_mpc.n_regions {
        let ctr = sol_mpc.region_cheb_center(r);
        let st = eval_mpc.evaluate_into(ctr, &mut z_ref, &mut ws);
        assert_eq!(st.status, EvalStatus::HitExplicit);
        let (_, z_bst) = fbst_one.eval_point(
            ctr,
            &prep_one.dom_lo,
            &prep_one.dom_hi,
            prep_one.output_clip.as_ref(),
        );
        assert!(
            (z_bst[0] - z_ref[0]).abs() <= 1.0e-9,
            "single-sided clip mismatch on region {r}: got {}, expected {}",
            z_bst[0],
            z_ref[0]
        );
    }

    // Tiny-output (`1e-7`) non-equivalent saturated region: R0 has u = 1e-7 (linear slope `1e-7 * x`),
    // R1 (`x in [0, 1]`) has saturated constant u = 1e-7, EXCEPT on `x in [0, 1]` the neighbor R0
    // extrapolates `u = -1e-7 * x` (< 0 << 1e-7)! An absolute `1e-6` tol would pass, but relative tol MUST reject!
    let sol_tiny = ExplicitSolution {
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
        a_reg: vec![1.0, -1.0, -1.0, 1.0],
        b_reg: vec![0.0, 1.0, 0.0, 1.0],
        cheb_centers: vec![-0.5, 0.5],
        cheb_radii_norm: vec![0.5, 0.5],
        region_flags: vec![0, 0],
        active_offsets: vec![0, 0, 0],
        active_indices: vec![],
        f_z: vec![-1.0e-7, 0.0],
        g_z: vec![0.0, 1.0e-7],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let err_tiny = generate_c99(
        &sol_tiny,
        &CodegenOptions::default()
            .with_prefix("tiny_pru")
            .with_law_dedup_tol(1.0e-12)
            .with_output_clip(vec![-1.0e-7], vec![1.0e-7])
            .with_clip_prune_saturated(true),
    );
    assert!(
        matches!(err_tiny, Err(CodegenError::InvalidOption(_))),
        "tiny-output non-equivalent pruning must be rejected by relative LP proof, got {:?}",
        err_tiny.map(|g| g.wcet)
    );

    // -----------------------------------------------------------------------
    // 5. Major-4: Sound WCET bounds under `Bvh + Extrapolate`, `TondelOhdd + Extrapolate`,
    //    and `FastBst` finiteness-check FLOP accounting.
    // -----------------------------------------------------------------------
    let w_bvh_s = generate_c99(
        &sol9,
        &CodegenOptions::default()
            .with_prefix("wb_s")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_boundary_policy(CodegenBoundaryPolicy::Strict),
    )
    .unwrap()
    .wcet;
    let w_bvh_e = generate_c99(
        &sol9,
        &CodegenOptions::default()
            .with_prefix("wb_e")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate),
    )
    .unwrap()
    .wcet;
    assert!(w_bvh_e.worst_case_halfspace_dots > w_bvh_s.worst_case_halfspace_dots);
    assert!(w_bvh_e.worst_case_flops > w_bvh_s.worst_case_flops);

    let w_oh_s = generate_c99(
        &sol9,
        &CodegenOptions::default()
            .with_prefix("wo_s")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_boundary_policy(CodegenBoundaryPolicy::Strict),
    )
    .unwrap()
    .wcet;
    let w_oh_e = generate_c99(
        &sol9,
        &CodegenOptions::default()
            .with_prefix("wo_e")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate),
    )
    .unwrap()
    .wcet;
    assert!(w_oh_e.worst_case_halfspace_dots > w_oh_s.worst_case_halfspace_dots);
    assert!(w_oh_e.worst_case_flops > w_oh_s.worst_case_flops);

    // FastBst single-constant-law controller still accounts for `p + n_out` finiteness FLOPs in `_eval`.
    let w_fb_1 = generate_c99(
        &make_manual_2d_solution(&[(
            vec![
                ([1.0, 0.0], 1.0),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.0, 0.0],
            1.0,
            2.0,
        )]),
        &CodegenOptions::default().with_prefix("wfb_1"),
    )
    .unwrap()
    .wcet;
    assert!(
        w_fb_1.worst_case_flops >= 3, // p=2 + n_out=1 finiteness subtractions
        "FastBst WCET must include p + n_out finiteness checks, got {}",
        w_fb_1.worst_case_flops
    );
}

#[test]
fn test_round2_codegen_contract_invariants() {
    let raw = make_box_qp_9cr();
    let sol = solve_with_settings(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    // Verify across FastBst (inline + table), TondelOhdd, and Bvh that:
    // 1. `theta == NULL` zero-fills `z_out`/`fz_out` and resets `*region_id_out = REGION_NONE`;
    // 2. `output_clip` runs strictly AFTER `vec_all_finite(z_out)` in `_eval`, `_eval_fast`,
    //    `_eval_with_jacobian`, and `_eval_region` (never clamping intermediate `±Inf` to `OK`).
    for (tag, opts) in [
        (
            "fb_inl",
            CodegenOptions::default()
                .with_prefix("r2_fb_inl")
                .with_output_clip(vec![-0.5, -0.5], vec![0.5, 0.5]),
        ),
        (
            "fb_tbl",
            CodegenOptions::default()
                .with_prefix("r2_fb_tbl")
                .with_inline_node_limit(0)
                .with_output_clip(vec![-0.5, -0.5], vec![0.5, 0.5]),
        ),
        (
            "ohdd",
            CodegenOptions::default()
                .with_prefix("r2_ohdd")
                .with_index_mode(CodegenIndexMode::TondelOhdd)
                .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
                .with_output_clip(vec![-0.5, -0.5], vec![0.5, 0.5]),
        ),
        (
            "bvh",
            CodegenOptions::default()
                .with_prefix("r2_bvh")
                .with_index_mode(CodegenIndexMode::Bvh)
                .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
                .with_output_clip(vec![-0.5, -0.5], vec![0.5, 0.5]),
        ),
    ] {
        let g = generate_c99(&sol, &opts).unwrap_or_else(|e| panic!("{tag}: {e}"));
        let pfx = &opts.prefix;
        let eval_fn = g
            .source_c
            .split(&format!("empqp_cg_status_t {pfx}_eval("))
            .nth(1)
            .expect("missing _eval");
        let eval_body = eval_fn
            .split(&format!("\nempqp_cg_status_t {pfx}_"))
            .next()
            .expect("eval body");
        let fin_pos = eval_body
            .find(&format!("s_{pfx}_vec_all_finite(z_out"))
            .expect("eval must check z_out finiteness");
        let clip_pos = eval_body
            .find(&format!("s_{pfx}_clip_out(z_out)"))
            .expect("eval must call clip_out");
        assert!(
            fin_pos < clip_pos,
            "{tag}: _eval must check finiteness BEFORE clipping"
        );
        assert!(
            eval_body.contains("if (z_out != NULL)"),
            "{tag}: _eval must zero-fill z_out when theta == NULL"
        );
        if tag.starts_with("fb_") {
            // FastBst eval_core must NOT clip internally (so overflow cannot hide behind clip!).
            let core_fn = g
                .source_c
                .split(&format!("s_{pfx}_eval_core("))
                .nth(1)
                .expect("missing eval_core");
            let core_body = core_fn.split("static ").next().unwrap_or(core_fn);
            assert!(
                !core_body.contains(&format!("s_{pfx}_clip_out")),
                "{tag}: eval_core must return raw unclipped outputs"
            );
        }
    }
}

#[test]
fn test_round3_eval_region_clamps_domain_and_tondel_stack_est() {
    let raw = make_box_qp_9cr();
    let sol = solve_with_settings(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    for (tag, opts) in [
        (
            "fb_clamp",
            CodegenOptions::default()
                .with_prefix("fb_rc")
                .with_index_mode(CodegenIndexMode::FastBst)
                .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain),
        ),
        (
            "ohdd_clamp",
            CodegenOptions::default()
                .with_prefix("oh_rc")
                .with_index_mode(CodegenIndexMode::TondelOhdd)
                .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain),
        ),
        (
            "bvh_clamp",
            CodegenOptions::default()
                .with_prefix("bv_rc")
                .with_index_mode(CodegenIndexMode::Bvh)
                .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain),
        ),
    ] {
        let g = generate_c99(&sol, &opts).unwrap_or_else(|e| panic!("{tag}: {e}"));
        let pfx = &opts.prefix;
        let er_fn = g
            .source_c
            .split(&format!("empqp_cg_status_t {pfx}_eval_region("))
            .nth(1)
            .expect("missing _eval_region");
        assert!(
            er_fn.contains(&format!("s_{pfx}_dom_lo["))
                && er_fn.contains(&format!("s_{pfx}_dom_hi["))
                && er_fn.contains("EMPQP_CG_EXTRAPOLATED : EMPQP_CG_OK"),
            "{tag}: _eval_region must clamp theta under ClampDomain and report EXTRAPOLATED"
        );
        if tag == "ohdd_clamp" {
            assert!(
                g.wcet.stack_bytes_est >= 512,
                "tondel stack_bytes_est ({}) should conservatively cover -O0 call chain",
                g.wcet.stack_bytes_est
            );
        }
    }
}
