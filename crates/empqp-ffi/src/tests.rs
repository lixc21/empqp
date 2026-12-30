//! Rust-side FFI integration and ABI layout tests for `empqp-ffi`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

use crate::*;

fn last_err_string() -> String {
    let p = empqp_last_error();
    assert!(!p.is_null());
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Build a dense strictly convex mpQP with polyhedral parameter constraint and optional output map.
unsafe fn build_test_problem(with_output_map: bool) -> *mut EmpqpProblem {
    // min 0.5 z^T H z + (c + F theta)^T z
    // H = [[2.5, 0.5], [0.5, 2.0]] (dense SPD)
    let h = [2.5, 0.5, 0.5, 2.0];
    let c = [0.1, -0.2];
    let f = [-2.0, 0.25, 0.15, -2.0];
    // Constraints: box [-1, 1]^2 + z0 + z1 <= 1.2 + 0.1*theta0
    let a = [
        1.0, 0.0, // z0 <= 1
        -1.0, 0.0, // -z0 <= 1
        0.0, 1.0, // z1 <= 1
        0.0, -1.0, // -z1 <= 1
        1.0, 1.0, // z0 + z1 <= 1.2 + 0.1*theta0
    ];
    let b = [1.0, 1.0, 1.0, 1.0, 1.2];
    let s = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0];
    let lb_th = [-1.5, -1.5];
    let ub_th = [1.5, 1.5];
    // Polyhedral parameter domain: theta0 + theta1 <= 2.2
    let g_th = [1.0, 1.0];
    let h_th = [2.2];
    let u_c = [1.0, 0.0];
    let u_d = [0.5];

    let mut prob: *mut EmpqpProblem = ptr::null_mut();
    let rc = unsafe {
        empqp_problem_new_dense_f64(
            2,
            5,
            2,
            h.as_ptr(),
            c.as_ptr(),
            f.as_ptr(),
            a.as_ptr(),
            b.as_ptr(),
            s.as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            lb_th.as_ptr(),
            ub_th.as_ptr(),
            1,
            g_th.as_ptr(),
            h_th.as_ptr(),
            usize::from(with_output_map),
            if with_output_map {
                u_c.as_ptr()
            } else {
                ptr::null()
            },
            if with_output_map {
                u_d.as_ptr()
            } else {
                ptr::null()
            },
            &mut prob,
        )
    };
    assert_eq!(
        rc,
        EMPQP_OK,
        "problem creation failed: {}",
        last_err_string()
    );
    assert!(!prob.is_null());
    prob
}

#[test]
fn test_abi_version_and_struct_layouts() {
    assert_eq!(EMPQP_ABI_VERSION_1_0, 0x0001_0000);
    assert_eq!(EMPQP_ABI_VERSION_1_1, 0x0001_0001);
    assert_eq!(EMPQP_ABI_VERSION, EMPQP_ABI_VERSION_1_1);
    assert_eq!(empqp_abi_version(), 0x0001_0001);

    // v1.0.0 structs: 100% binary backward compatibility frozen forever.
    assert_eq!(size_of::<EmpqpSolveConfig>(), 64);
    assert_eq!(align_of::<EmpqpSolveConfig>(), 8);
    assert_eq!(size_of::<EmpqpSolveStats>(), 112);
    assert_eq!(align_of::<EmpqpSolveStats>(), 8);
    assert_eq!(size_of::<EmpqpVerifyReport>(), 80);
    assert_eq!(align_of::<EmpqpVerifyReport>(), 8);
    assert_eq!(size_of::<EmpqpCodegenOptions>(), 56);
    assert_eq!(align_of::<EmpqpCodegenOptions>(), 8);
    assert_eq!(size_of::<EmpqpCodegenWcet>(), 136);
    assert_eq!(align_of::<EmpqpCodegenWcet>(), 8);

    // v1.1.0 structs: strict descending alignment, zero implicit padding, exact offsets.
    assert_eq!(size_of::<EmpqpSolveConfigEx>(), 72);
    assert_eq!(align_of::<EmpqpSolveConfigEx>(), 8);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, radius), 0);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, timeout_s), 8);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, max_mem_bytes), 16);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, max_regions), 24);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, decomp_budget), 32);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, threads), 40);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, sink_mode), 44);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, verify_flag), 48);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, compute_primal_laws), 52);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, compute_duals), 56);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, compute_value_fn), 60);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, strict_radius_cut), 64);
    assert_eq!(offset_of!(EmpqpSolveConfigEx, reserved_flags), 68);

    assert_eq!(size_of::<EmpqpSolveStatsEx>(), 448);
    assert_eq!(align_of::<EmpqpSolveStatsEx>(), 8);
    assert_eq!(offset_of!(EmpqpSolveStatsEx, n_regions), 0);
    assert_eq!(offset_of!(EmpqpSolveStatsEx, n_thin_traversed), 64);
    assert_eq!(
        offset_of!(EmpqpSolveStatsEx, lipschitz_worst_region_idx),
        96
    );
    assert_eq!(offset_of!(EmpqpSolveStatsEx, sink_bytes), 104);
    assert_eq!(offset_of!(EmpqpSolveStatsEx, max_kkt_residual), 112);
    assert_eq!(
        offset_of!(EmpqpSolveStatsEx, lipschitz_max_spectral_norm),
        144
    );
    assert_eq!(offset_of!(EmpqpSolveStatsEx, lipschitz_max_linf_norm), 168);
    assert_eq!(offset_of!(EmpqpSolveStatsEx, solve_status), 176);
    assert_eq!(offset_of!(EmpqpSolveStatsEx, verify_passed), 188);
    assert_eq!(offset_of!(EmpqpSolveStatsEx, status_reason), 192);

    let ptr_sz = size_of::<usize>();
    assert_eq!(size_of::<EmpqpRegionCallbackView>(), 16 + 8 * ptr_sz + 8);
    assert_eq!(align_of::<EmpqpRegionCallbackView>(), 8);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, region_idx), 0);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, cheb_radius_norm), 8);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, n_facets), 16);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, n_active), 16 + ptr_sz);
    assert_eq!(
        offset_of!(EmpqpRegionCallbackView, active_set),
        16 + 2 * ptr_sz
    );
    assert_eq!(offset_of!(EmpqpRegionCallbackView, a_orig), 16 + 3 * ptr_sz);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, b_orig), 16 + 4 * ptr_sz);
    assert_eq!(
        offset_of!(EmpqpRegionCallbackView, cheb_center_orig),
        16 + 5 * ptr_sz
    );
    assert_eq!(offset_of!(EmpqpRegionCallbackView, f_z), 16 + 6 * ptr_sz);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, g_z), 16 + 7 * ptr_sz);
    assert_eq!(offset_of!(EmpqpRegionCallbackView, flags), 16 + 8 * ptr_sz);
    assert_eq!(
        offset_of!(EmpqpRegionCallbackView, _pad),
        16 + 8 * ptr_sz + 4
    );

    assert_eq!(size_of::<EmpqpFairAuditReport>(), 120);
    assert_eq!(align_of::<EmpqpFairAuditReport>(), 8);
    assert_eq!(offset_of!(EmpqpFairAuditReport, n_emp_ge_1e7), 0);
    assert_eq!(offset_of!(EmpqpFairAuditReport, n_distinct_laws_gt_1e6), 88);
    assert_eq!(offset_of!(EmpqpFairAuditReport, runtime_secs), 96);
    assert_eq!(offset_of!(EmpqpFairAuditReport, strict_status), 104);
    assert_eq!(offset_of!(EmpqpFairAuditReport, relaxed_status), 108);
    assert_eq!(offset_of!(EmpqpFairAuditReport, has_tier_b), 112);
    assert_eq!(offset_of!(EmpqpFairAuditReport, is_strictly_convex), 116);

    assert_eq!(size_of::<EmpqpEvaluatorMemoryReport>(), 112);
    assert_eq!(align_of::<EmpqpEvaluatorMemoryReport>(), 8);
    assert_eq!(offset_of!(EmpqpEvaluatorMemoryReport, super_tree_bytes), 0);
    assert_eq!(offset_of!(EmpqpEvaluatorMemoryReport, total_bytes), 96);
    assert_eq!(
        offset_of!(EmpqpEvaluatorMemoryReport, bytes_per_region),
        104
    );

    assert_eq!(size_of::<EmpqpEvaluatorWcetBounds>(), 120);
    assert_eq!(align_of::<EmpqpEvaluatorWcetBounds>(), 8);
    assert_eq!(offset_of!(EmpqpEvaluatorWcetBounds, n_regions), 0);
    assert_eq!(offset_of!(EmpqpEvaluatorWcetBounds, cold_regions), 104);
    assert_eq!(offset_of!(EmpqpEvaluatorWcetBounds, index_mode), 112);
    assert_eq!(offset_of!(EmpqpEvaluatorWcetBounds, _pad), 116);

    assert_eq!(size_of::<EmpqpCertTreeConfig>(), 48);
    assert_eq!(align_of::<EmpqpCertTreeConfig>(), 8);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, max_leaves), 0);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, max_memory_bytes), 8);
    assert_eq!(
        offset_of!(EmpqpCertTreeConfig, max_cert_states_per_leaf),
        16
    );
    assert_eq!(offset_of!(EmpqpCertTreeConfig, target_max_iters), 24);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, max_depth), 28);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, allow_oblique_splits), 32);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, n_threads), 36);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, reserved_flags), 40);
    assert_eq!(offset_of!(EmpqpCertTreeConfig, _pad), 44);

    assert_eq!(size_of::<EmpqpCertTreeReport>(), 72);
    assert_eq!(align_of::<EmpqpCertTreeReport>(), 8);
    assert_eq!(offset_of!(EmpqpCertTreeReport, certified_leaves), 0);
    assert_eq!(offset_of!(EmpqpCertTreeReport, build_secs), 48);
    assert_eq!(offset_of!(EmpqpCertTreeReport, max_depth), 56);
    assert_eq!(offset_of!(EmpqpCertTreeReport, certified_max_iters), 60);
    assert_eq!(offset_of!(EmpqpCertTreeReport, certified_max_k), 64);
    assert_eq!(offset_of!(EmpqpCertTreeReport, all_certified), 68);

    assert_eq!(size_of::<EmpqpCertQueryStats>(), 48);
    assert_eq!(align_of::<EmpqpCertQueryStats>(), 8);
    assert_eq!(offset_of!(EmpqpCertQueryStats, actual_flops), 0);
    assert_eq!(offset_of!(EmpqpCertQueryStats, kkt_res), 8);
    assert_eq!(offset_of!(EmpqpCertQueryStats, iters), 16);
    assert_eq!(offset_of!(EmpqpCertQueryStats, adds), 20);
    assert_eq!(offset_of!(EmpqpCertQueryStats, drops), 24);
    assert_eq!(offset_of!(EmpqpCertQueryStats, exchanges), 28);
    assert_eq!(offset_of!(EmpqpCertQueryStats, leaf_id), 32);
    assert_eq!(offset_of!(EmpqpCertQueryStats, used_fallback), 36);
    assert_eq!(offset_of!(EmpqpCertQueryStats, certified_leaf), 40);
    assert_eq!(offset_of!(EmpqpCertQueryStats, ok), 44);

    assert_eq!(size_of::<EmpqpCertBatchSummary>(), 64);
    assert_eq!(align_of::<EmpqpCertBatchSummary>(), 8);
    assert_eq!(offset_of!(EmpqpCertBatchSummary, n_queries), 0);
    assert_eq!(offset_of!(EmpqpCertBatchSummary, budget_violations), 40);
    assert_eq!(offset_of!(EmpqpCertBatchSummary, max_kkt_res), 48);
    assert_eq!(offset_of!(EmpqpCertBatchSummary, max_iters), 56);
    assert_eq!(offset_of!(EmpqpCertBatchSummary, _pad), 60);

    assert_eq!(size_of::<EmpqpHybridMemoryReport>(), 40);
    assert_eq!(align_of::<EmpqpHybridMemoryReport>(), 8);
    assert_eq!(offset_of!(EmpqpHybridMemoryReport, top_k_regions), 0);
    assert_eq!(offset_of!(EmpqpHybridMemoryReport, total_table_bytes), 32);

    assert_eq!(size_of::<EmpqpCodegenOptionsEx>(), 88);
    assert_eq!(align_of::<EmpqpCodegenOptionsEx>(), 8);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, tol_override), 0);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, ohdd_eps_frag), 8);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, law_dedup_tol), 16);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, index_mode), 24);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, scalar_type), 28);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, storage_scalar), 32);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, boundary_policy), 36);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, emit_static_asserts), 40);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, single_header), 44);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, clip_prune_saturated), 48);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, inline_node_limit), 52);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, fast_bst_max_nodes), 56);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, max_bvh_leaf_size), 60);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, ohdd_max_leaf), 64);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, ohdd_max_depth), 68);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, ohdd_max_nodes), 72);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, ohdd_enable_dag), 76);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, ohdd_max_dual), 80);
    assert_eq!(offset_of!(EmpqpCodegenOptionsEx, reserved_flags), 84);

    assert_eq!(size_of::<EmpqpCodegenWcetEx>(), 160);
    assert_eq!(align_of::<EmpqpCodegenWcetEx>(), 8);
    assert_eq!(offset_of!(EmpqpCodegenWcetEx, flash_bytes_total), 0);
    assert_eq!(offset_of!(EmpqpCodegenWcetEx, fast_bst_n_unique_laws), 96);
    assert_eq!(
        offset_of!(EmpqpCodegenWcetEx, fast_bst_pruned_saturated),
        104
    );
    assert_eq!(offset_of!(EmpqpCodegenWcetEx, index_mode), 112);
    assert_eq!(offset_of!(EmpqpCodegenWcetEx, ohdd_dag_merges), 148);
    assert_eq!(offset_of!(EmpqpCodegenWcetEx, fast_bst_is_inlined), 152);
    assert_eq!(offset_of!(EmpqpCodegenWcetEx, _pad), 156);
}

#[test]
fn test_full_pipeline_solve_verify_io_eval_jacobian_and_online_parity() {
    unsafe {
        let prob = build_test_problem(true);

        let mut n = 0usize;
        let mut m = 0usize;
        let mut p = 0usize;
        let mut m_eq = 0usize;
        let mut m_th = 0usize;
        let mut ny = 0usize;
        assert_eq!(
            empqp_problem_dims(prob, &mut n, &mut m, &mut p, &mut m_eq, &mut m_th, &mut ny),
            EMPQP_OK
        );
        assert_eq!((n, m, p, m_eq, m_th, ny), (2, 5, 2, 0, 1, 1));

        // 1. Offline full solve with integrated verification + duals + value_fn.
        let mut cfg = empqp_solve_config_default();
        cfg.verify_flag = 1;
        cfg.compute_duals = 1;
        cfg.compute_value_fn = 1;
        cfg.threads = 2;
        let mut stats = EmpqpSolveStats::default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, &mut stats, &mut sol),
            EMPQP_OK,
            "solve failed: {}",
            last_err_string()
        );
        assert!(!sol.is_null());
        assert!(stats.n_regions >= 5);
        assert_eq!(stats.solve_status, EMPQP_SOLVE_STATUS_SOLVED);
        assert_eq!(stats.problem_class, EMPQP_CLASS_STRICT_CONVEX_QP);
        assert_eq!(stats.verify_passed, 1);
        assert_eq!(stats.verify_status, EMPQP_VERIFY_PASS);
        assert_eq!(stats.inward_probes, 0);
        assert_eq!(stats.zero_vol_expanded, 0);

        // 2. Count-only sink mode parity.
        let mut count_cfg = empqp_solve_config_default();
        count_cfg.sink_mode = EMPQP_SINK_COUNT_ONLY;
        let mut count_stats = EmpqpSolveStats::default();
        assert_eq!(
            empqp_solve_offline(prob, &count_cfg, &mut count_stats, ptr::null_mut()),
            EMPQP_OK
        );
        assert_eq!(count_stats.n_regions, stats.n_regions);

        // 3. Standalone verify.
        let mut report = EmpqpVerifyReport {
            structural_errors: 0,
            kkt_failures: 0,
            interior_failures: 0,
            hrep_mismatches: 0,
            overlap_errors: 0,
            true_gaps: 0,
            unresolved_gaps: 0,
            max_kkt_err: 0.0,
            elapsed_secs: 0.0,
            passed: 0,
            status: -1,
        };
        assert_eq!(empqp_verify_solution(prob, sol, 2, &mut report), EMPQP_OK);
        assert_eq!(report.passed, 1);
        assert_eq!(report.status, EMPQP_VERIFY_PASS);
        assert!(report.max_kkt_err <= 1e-9);

        // 4. Save and reload .empsol round-trip.
        let tmp_path =
            std::env::temp_dir().join(format!("empqp_ffi_test_{}.empsol", std::process::id()));
        let path_c = CString::new(tmp_path.to_string_lossy().as_ref()).unwrap();
        assert_eq!(empqp_solution_save_file(sol, path_c.as_ptr()), EMPQP_OK);

        let mut sol2: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solution_load_file(path_c.as_ptr(), &mut sol2),
            EMPQP_OK
        );
        let _ = std::fs::remove_file(&tmp_path);

        let mut nr1 = 0u64;
        let mut nr2 = 0u64;
        assert_eq!(empqp_solution_num_regions(sol, &mut nr1), EMPQP_OK);
        assert_eq!(empqp_solution_num_regions(sol2, &mut nr2), EMPQP_OK);
        assert_eq!(nr1, nr2);

        let mut sn = 0usize;
        let mut sm = 0usize;
        let mut sp = 0usize;
        let mut sny = 0usize;
        let mut snh = 0u64;
        assert_eq!(
            empqp_solution_dims(sol2, &mut sn, &mut sm, &mut sp, &mut sny, &mut snh),
            EMPQP_OK
        );
        assert_eq!((sn, sm, sp, sny), (2, 5, 2, 1));
        assert!(snh > 0);

        // 5. Evaluator (single + parallel batch + F_z Jacobian) vs OnlineSolver parity.
        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol2,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval,
            ),
            EMPQP_OK
        );
        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

        let mut thetas = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                let t0 = -1.4 + 2.8 * (ix as f64) / 19.0;
                let t1 = -1.4 + 2.8 * (iy as f64) / 19.0;
                if t0 + t1 <= 2.15 {
                    thetas.push(t0);
                    thetas.push(t1);
                }
            }
        }
        let n_batch = thetas.len() / 2;
        assert!(n_batch >= 200);

        let mut z_batch = vec![0.0f64; n_batch * 2];
        let mut reg_batch = vec![0u32; n_batch];
        let mut st_batch = vec![-1i32; n_batch];
        let mut fz_batch = vec![0.0f64; n_batch * 4];
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval,
                thetas.as_ptr(),
                n_batch,
                2,
                z_batch.as_mut_ptr(),
                reg_batch.as_mut_ptr(),
                st_batch.as_mut_ptr(),
                fz_batch.as_mut_ptr(),
            ),
            EMPQP_OK
        );

        let mut max_err = 0.0f64;
        for q in 0..n_batch {
            assert_eq!(st_batch[q], EMPQP_EVAL_HIT_EXPLICIT);
            assert_ne!(reg_batch[q], EMPQP_REGION_NONE);
            let mut z_on = [0.0f64; 2];
            let mut obj_on = 0.0f64;
            let mut st_on = -1i32;
            assert_eq!(
                empqp_online_solver_solve_f64(
                    online,
                    thetas[2 * q..].as_ptr(),
                    z_on.as_mut_ptr(),
                    &mut obj_on,
                    &mut st_on,
                ),
                EMPQP_OK
            );
            assert_eq!(st_on, EMPQP_ONLINE_OPTIMAL);
            assert!(obj_on.is_finite());
            for i in 0..2 {
                max_err = max_err.max((z_batch[2 * q + i] - z_on[i]).abs());
            }
        }
        assert!(max_err < 1e-10, "explicit vs online mismatch: {max_err}");

        // 6. Finite-difference verification of exported F_z = dz*/dtheta on interior queries.
        let eps = 1e-6;
        let mut checked_fd = 0usize;
        for q in 0..n_batch {
            let th = [thetas[2 * q], thetas[2 * q + 1]];
            let mut ok_interior = true;
            let mut fd = [0.0f64; 4];
            for j in 0..2 {
                let mut th_p = th;
                let mut th_m = th;
                th_p[j] += eps;
                th_m[j] -= eps;
                let (mut zp, mut zm) = ([0.0; 2], [0.0; 2]);
                let (mut rp, mut rm) = (0u32, 0u32);
                let (mut sp_q, mut sm_q) = (0i32, 0i32);
                assert_eq!(
                    empqp_evaluator_eval_single_f64(
                        eval,
                        th_p.as_ptr(),
                        zp.as_mut_ptr(),
                        &mut rp,
                        &mut sp_q
                    ),
                    EMPQP_OK
                );
                assert_eq!(
                    empqp_evaluator_eval_single_f64(
                        eval,
                        th_m.as_ptr(),
                        zm.as_mut_ptr(),
                        &mut rm,
                        &mut sm_q
                    ),
                    EMPQP_OK
                );
                if rp != reg_batch[q] || rm != reg_batch[q] {
                    ok_interior = false;
                    break;
                }
                for i in 0..2 {
                    fd[i * 2 + j] = (zp[i] - zm[i]) / (2.0 * eps);
                }
            }
            if ok_interior {
                checked_fd += 1;
                for k in 0..4 {
                    let diff = (fz_batch[4 * q + k] - fd[k]).abs();
                    assert!(
                        diff < 1e-8,
                        "F_z Jacobian FD mismatch at q={q}, k={k}: got {}, fd {}",
                        fz_batch[4 * q + k],
                        fd[k]
                    );
                }
            }
        }
        assert!(
            checked_fd >= 100,
            "too few interior FD points: {checked_fd}"
        );

        empqp_online_solver_free(online);
        empqp_evaluator_free(eval);
        empqp_solution_free(sol2);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_null_nan_overlap_and_error_paths() {
    unsafe {
        // Freeing NULL is a safe no-op.
        empqp_problem_free(ptr::null_mut());
        empqp_solution_free(ptr::null_mut());
        empqp_evaluator_free(ptr::null_mut());
        empqp_online_solver_free(ptr::null_mut());

        // Null pointer rejection.
        let mut prob: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_load_file(ptr::null(), &mut prob),
            EMPQP_ERR_NULL
        );
        assert!(!last_err_string().is_empty());

        let lb = [-1.0];
        let ub = [1.0];
        assert_eq!(
            empqp_problem_new_dense_f64(
                1,
                1,
                1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(), // a is NULL with m_ineq=1
                lb.as_ptr(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb.as_ptr(),
                ub.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut prob,
            ),
            EMPQP_ERR_NULL
        );

        // NaN rejection in H.
        let h_nan = [f64::NAN];
        let a_ok = [1.0];
        let b_ok = [1.0];
        assert_eq!(
            empqp_problem_new_dense_f64(
                1,
                1,
                1,
                h_nan.as_ptr(),
                ptr::null(),
                ptr::null(),
                a_ok.as_ptr(),
                b_ok.as_ptr(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb.as_ptr(),
                ub.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut prob,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("non-finite"));

        // Invalid solve config (radius < R_MIN_FLOOR=1e-10 and huge timeout_s > 1e12).
        let valid_prob = build_test_problem(false);
        let mut bad_cfg = empqp_solve_config_default();
        bad_cfg.radius = 1e-11;
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(valid_prob, &bad_cfg, ptr::null_mut(), &mut sol),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(sol.is_null());

        let mut huge_timeout_cfg = empqp_solve_config_default();
        huge_timeout_cfg.timeout_s = 1e30;
        assert_eq!(
            empqp_solve_offline(valid_prob, &huge_timeout_cfg, ptr::null_mut(), &mut sol),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(sol.is_null());

        // Overlapping input/output buffer rejection in online solver.
        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(valid_prob, &mut online), EMPQP_OK);
        let mut buf = [0.0f64; 2];
        assert_eq!(
            empqp_online_solver_solve_f64(
                online,
                buf.as_ptr(),
                buf.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("overlap"));

        // NaN theta rejection in online solver.
        let bad_th = [f64::NAN, 0.0];
        let mut z_out = [0.0f64; 2];
        assert_eq!(
            empqp_online_solver_solve_f64(
                online,
                bad_th.as_ptr(),
                z_out.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        empqp_online_solver_free(online);
        empqp_problem_free(valid_prob);
    }
}

#[test]
fn test_equality_constraints_and_pure_mplp() {
    unsafe {
        // Pure mpLP (H = NULL) with 1 equality constraint: z0 + z1 == theta0, 0 <= z0, z1 <= 1.
        // min -z0 - 2*z1 s.t. z0 <= 1, -z0 <= 0, z1 <= 1, -z1 <= 0, z0 + z1 == theta0, theta0 in [0.1, 1.9].
        let c = [-1.0, -2.0];
        let a = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
        let b = [1.0, 0.0, 1.0, 0.0];
        let a_eq = [1.0, 1.0];
        let b_eq = [0.0];
        let s_eq = [1.0];
        let lb_th = [0.1];
        let ub_th = [1.9];

        let mut prob: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                2,
                4,
                1,
                ptr::null(), // pure mpLP!
                c.as_ptr(),
                ptr::null(),
                a.as_ptr(),
                b.as_ptr(),
                ptr::null(),
                1,
                a_eq.as_ptr(),
                b_eq.as_ptr(),
                s_eq.as_ptr(),
                lb_th.as_ptr(),
                ub_th.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut prob,
            ),
            EMPQP_OK,
            "mpLP creation failed: {}",
            last_err_string()
        );

        let mut cfg = empqp_solve_config_default();
        cfg.verify_flag = 1;
        let mut stats = EmpqpSolveStats::default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, &mut stats, &mut sol),
            EMPQP_OK,
            "mpLP solve failed: {}",
            last_err_string()
        );
        assert_eq!(stats.problem_class, EMPQP_CLASS_LINEAR_PROGRAM);
        assert_eq!(stats.verify_passed, 1);

        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol,
                ptr::null(),
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_EXACT_EFT_106,
                &mut eval,
            ),
            EMPQP_OK
        );

        // At theta0 = 0.6: maximize z1 -> z* = (0.0, 0.6)
        let mut z = [0.0; 2];
        let mut rid = 0u32;
        let mut st = -1i32;
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval,
                [0.6].as_ptr(),
                z.as_mut_ptr(),
                &mut rid,
                &mut st
            ),
            EMPQP_OK
        );
        assert_eq!(st, EMPQP_EVAL_HIT_EXPLICIT);
        assert!((z[0] - 0.0).abs() < 1e-10 && (z[1] - 0.6).abs() < 1e-10);

        // At theta0 = 1.4: z1 = 1.0, z0 = 0.4
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval,
                [1.4].as_ptr(),
                z.as_mut_ptr(),
                &mut rid,
                &mut st
            ),
            EMPQP_OK
        );
        assert_eq!(st, EMPQP_EVAL_HIT_EXPLICIT);
        assert!((z[0] - 0.4).abs() < 1e-10 && (z[1] - 1.0).abs() < 1e-10);

        empqp_evaluator_free(eval);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_aux_getters_reserved_flags_and_parallel_fallback_jacobians() {
    unsafe {
        let prob = build_test_problem(true);

        // 1. Non-zero `reserved_flags` must be rejected cleanly with `EMPQP_ERR_INVALID_ARG`.
        let mut bad_cfg = empqp_solve_config_default();
        bad_cfg.reserved_flags = 1;
        let mut stats = EmpqpSolveStats::default();
        let mut bad_sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &bad_cfg, &mut stats, &mut bad_sol),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(bad_sol.is_null());

        // 2. Full solve with duals + value_fn + output_map: verify all 4 aux getters.
        let mut cfg = empqp_solve_config_default();
        cfg.compute_duals = 1;
        cfg.compute_value_fn = 1;
        cfg.threads = 2;
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, &mut stats, &mut sol),
            EMPQP_OK,
            "solve failed: {}",
            last_err_string()
        );
        let mut flags = 0u32;
        assert_eq!(empqp_solution_aux_flags(sol, &mut flags), EMPQP_OK);
        assert_eq!(
            flags,
            EMPQP_SOL_HAS_PRIMAL_LAWS
                | EMPQP_SOL_HAS_DUALS
                | EMPQP_SOL_HAS_VALUE_FN
                | EMPQP_SOL_HAS_OUTPUT_MAP
        );

        let nr = stats.n_regions;
        assert!(nr >= 5);
        let mut saw_active_dual = false;
        for r in 0..nr {
            let mut fz = [0.0f64; 4];
            let mut gz = [0.0f64; 2];
            assert_eq!(
                empqp_solution_get_region_law_f64(sol, r, fz.as_mut_ptr(), gz.as_mut_ptr()),
                EMPQP_OK
            );
            // Output map is y = [1, 0] z + 0.5 => fy = fz[0..2], gy = gz[0] + 0.5.
            let mut fy = [0.0f64; 2];
            let mut gy = [0.0f64; 1];
            assert_eq!(
                empqp_solution_get_region_output_law_f64(sol, r, fy.as_mut_ptr(), gy.as_mut_ptr()),
                EMPQP_OK
            );
            assert!((fy[0] - fz[0]).abs() <= 1e-12 && (fy[1] - fz[1]).abs() <= 1e-12);
            assert!((gy[0] - (gz[0] + 0.5)).abs() <= 1e-12);

            // Value function buffers match finite quadratic form.
            let mut q = [0.0f64; 4];
            let mut c = [0.0f64; 2];
            let mut d = 0.0f64;
            assert_eq!(
                empqp_solution_get_region_value_fn_f64(
                    sol,
                    r,
                    q.as_mut_ptr(),
                    c.as_mut_ptr(),
                    &mut d
                ),
                EMPQP_OK
            );
            assert!(
                q.iter().all(|v| v.is_finite()) && c.iter().all(|v| v.is_finite()) && d.is_finite()
            );

            // Active dual count + buffers.
            let mut nd = 0usize;
            assert_eq!(
                empqp_solution_get_region_duals_f64(
                    sol,
                    r,
                    &mut nd,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                EMPQP_OK
            );
            if nd > 0 {
                saw_active_dual = true;
                let mut idxs = vec![0u32; nd];
                let mut fl = vec![0.0f64; nd * 2];
                let mut gl = vec![0.0f64; nd];
                assert_eq!(
                    empqp_solution_get_region_duals_f64(
                        sol,
                        r,
                        &mut nd,
                        idxs.as_mut_ptr(),
                        fl.as_mut_ptr(),
                        gl.as_mut_ptr()
                    ),
                    EMPQP_OK
                );
                assert!(fl.iter().all(|v| v.is_finite()) && gl.iter().all(|v| v.is_finite()));
            }
        }
        assert!(
            saw_active_dual,
            "expected at least one region with active duals"
        );

        // 3. Parallel fused batch evaluation + Jacobian on coarse solution triggering online fallback.
        let mut coarse_cfg = empqp_solve_config_default();
        coarse_cfg.radius = 0.7;
        let mut coarse_sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &coarse_cfg, &mut stats, &mut coarse_sol),
            EMPQP_OK
        );
        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                coarse_sol,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval,
            ),
            EMPQP_OK
        );
        let mut thetas = Vec::new();
        for ix in 0..12 {
            for iy in 0..12 {
                let t0 = -1.4 + 2.8 * (ix as f64) / 11.0;
                let t1 = -1.4 + 2.8 * (iy as f64) / 11.0;
                if t0 + t1 <= 2.1 {
                    thetas.push(t0);
                    thetas.push(t1);
                }
            }
        }
        let nb = thetas.len() / 2;
        assert!(nb >= 64);
        let mut z1 = vec![0.0f64; nb * 2];
        let mut r1 = vec![0u32; nb];
        let mut s1 = vec![0i32; nb];
        let mut fz1 = vec![0.0f64; nb * 4];
        let mut z2 = vec![0.0f64; nb * 2];
        let mut r2 = vec![0u32; nb];
        let mut s2 = vec![0i32; nb];
        let mut fz2 = vec![0.0f64; nb * 4];
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval,
                thetas.as_ptr(),
                nb,
                1,
                z1.as_mut_ptr(),
                r1.as_mut_ptr(),
                s1.as_mut_ptr(),
                fz1.as_mut_ptr(),
            ),
            EMPQP_OK
        );
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval,
                thetas.as_ptr(),
                nb,
                2,
                z2.as_mut_ptr(),
                r2.as_mut_ptr(),
                s2.as_mut_ptr(),
                fz2.as_mut_ptr(),
            ),
            EMPQP_OK
        );
        assert_eq!(r1, r2);
        assert_eq!(s1, s2);
        assert_eq!(z1, z2);
        assert_eq!(fz1, fz2);

        empqp_evaluator_free(eval);
        empqp_solution_free(coarse_sol);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_degenerate_psd_and_mplp_online_fallback_jacobian_finite_diff() {
    unsafe {
        // 1. Degenerate PSD QP (`H = diag(1, 0, 0)`) with flat optimal face:
        //    min 0.5 z0^2 - th0 * z0
        //    s.t. z0 + z1 <= -1.0 + th1   (secondary min-norm active with primary lambda == 0 when th1 - th0 < 1)
        //         z1 + z2 == 0.5 + th1    (Wait: keep z2 coupled so we test both interior nullspace N and A_0!)
        //
        //    Concretely, 3D PSD QP (`n=3, p=2`, `H = diag(1, 0, 0)`):
        //      - z0 + z1 <= -1.0 + th1    (row 0: secondary min-norm active with lambda_0 == 0 when th1 - th0 < 1)
        //      - -10 <= z0, z1, z2 <= 10  (rows 1..7)
        //      - z2 + z0 == 0.0 -> no, test 2 separate sub-problems:
        //        (1a) PSD QP with secondary active constraint A_0 (`z0 + z1 <= -1.0 + th1`, `z2` free on `[-10, 10]` -> `z2*=0`),
        //             exact canonical minimum-norm solution for `th1 - th0 < 1`:
        //             `z0* = th0`, `z1* = -1 + th1 - th0`, `z2* = 0`, `F_z = [[1, 0], [-1, 1], [0, 0]]`.
        //        (1b) Pure mpLP (`H = 0`) with 1D optimal face `z0 + z1 <= 1 + th1`, `min -z0 - z1`:
        //             - when `th0 = -0.5, th1 = 0.0` (interior of optimal face, `-z0 <= -(0.8 + th0)` inactive):
        //               `z* = [0.5 + 0.5*th1, 0.5 + 0.5*th1]`, `F_z = [[0, 0.5], [0, 0.5]]`.
        //             - when `th0 = 0.1, th1 = 0.0` (secondary constraint `-z0 <= -(0.8 + th0)` active with primary lambda == 0):
        //               `z* = [0.8 + th0, 0.2 + th1 - th0]`, `F_z = [[1, 0], [-1, 1]]`.
        let make_empty_sol_for_fallback =
            |n: usize, m: usize, p: usize, lb: &[f64], ub: &[f64]| -> *mut EmpqpSolution {
                let mut tc = vec![0.0; p];
                let mut ts = vec![0.0; p];
                for j in 0..p {
                    tc[j] = 0.5 * (lb[j] + ub[j]);
                    ts[j] = 0.5 * (ub[j] - lb[j]);
                }
                let sol = empqp_core::types::ExplicitSolution {
                    status: empqp_core::types::SolveStatus::Solved,
                    problem_class: empqp_core::types::ProblemClass::PositiveSemidefiniteQp,
                    n,
                    m,
                    p,
                    min_norm_radius: empqp_core::types::R_MIN,
                    theta_center: tc,
                    theta_scale: ts,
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
                    diagnostics: empqp_core::types::SolveDiagnostics::default(),
                };
                Box::into_raw(Box::new(EmpqpSolution { inner: sol }))
            };

        // --- (1a) Degenerate PSD QP (`H = diag(1, 0, 0)`) ---
        {
            let h = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let f = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let a = [
                1.0, 1.0, 0.0, // z0 + z1 <= -1 + th1
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0,
            ];
            let b = [-1.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
            let s = [
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ];
            let lb = [-2.0, -2.0];
            let ub = [2.0, 2.0];
            let mut prob: *mut EmpqpProblem = ptr::null_mut();
            assert_eq!(
                empqp_problem_new_dense_f64(
                    3,
                    7,
                    2,
                    h.as_ptr(),
                    ptr::null(),
                    f.as_ptr(),
                    a.as_ptr(),
                    b.as_ptr(),
                    s.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    lb.as_ptr(),
                    ub.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    &mut prob,
                ),
                EMPQP_OK
            );
            let empty_sol = make_empty_sol_for_fallback(3, 7, 2, &lb, &ub);
            let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
            assert_eq!(
                empqp_evaluator_new(
                    empty_sol,
                    prob,
                    EMPQP_FALLBACK_ONLINE,
                    EMPQP_PRECISION_ADAPTIVE_EFT_106,
                    &mut eval,
                ),
                EMPQP_OK
            );
            let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
            assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

            // Query 0: `th = [0.2, -0.3]` => `z0* = 0.2`, `z1* = -1.5` (secondary A_0 tight), `z2* = 0`.
            // Query 1: `th = [-0.8, 0.8]` => `z0* = -0.8`, `z1* = 0.0` (interior of flat face), `z2* = 0`.
            let thetas = [0.2, -0.3, -0.8, 0.8];
            let mut z_out = [0.0f64; 6];
            let mut st_out = [-1i32; 2];
            let mut fz_out = [0.0f64; 12];
            assert_eq!(
                empqp_evaluator_eval_batch_f64(
                    eval,
                    thetas.as_ptr(),
                    2,
                    1,
                    z_out.as_mut_ptr(),
                    ptr::null_mut(),
                    st_out.as_mut_ptr(),
                    fz_out.as_mut_ptr(),
                ),
                EMPQP_OK
            );
            assert_eq!(
                st_out,
                [
                    EMPQP_EVAL_HIT_ONLINE_FALLBACK,
                    EMPQP_EVAL_HIT_ONLINE_FALLBACK
                ]
            );

            let eps = 1e-6;
            for q in 0..2 {
                let th = [thetas[2 * q], thetas[2 * q + 1]];
                let mut fd = [0.0f64; 6];
                for j in 0..2 {
                    let mut tp = th;
                    let mut tm = th;
                    tp[j] += eps;
                    tm[j] -= eps;
                    let (mut zp, mut zm) = ([0.0; 3], [0.0; 3]);
                    let (mut sp, mut sm) = (-1, -1);
                    assert_eq!(
                        empqp_online_solver_solve_f64(
                            online,
                            tp.as_ptr(),
                            zp.as_mut_ptr(),
                            ptr::null_mut(),
                            &mut sp
                        ),
                        EMPQP_OK
                    );
                    assert_eq!(
                        empqp_online_solver_solve_f64(
                            online,
                            tm.as_ptr(),
                            zm.as_mut_ptr(),
                            ptr::null_mut(),
                            &mut sm
                        ),
                        EMPQP_OK
                    );
                    assert_eq!((sp, sm), (EMPQP_ONLINE_OPTIMAL, EMPQP_ONLINE_OPTIMAL));
                    for i in 0..3 {
                        fd[i * 2 + j] = (zp[i] - zm[i]) / (2.0 * eps);
                    }
                }
                for idx in 0..6 {
                    let diff = (fz_out[q * 6 + idx] - fd[idx]).abs();
                    assert!(
                        diff < 1e-7,
                        "PSD fallback Jacobian mismatch at q={q}, idx={idx}: got {}, fd {}",
                        fz_out[q * 6 + idx],
                        fd[idx]
                    );
                }
            }

            empqp_online_solver_free(online);
            empqp_evaluator_free(eval);
            empqp_solution_free(empty_sol);
            empqp_problem_free(prob);
        }

        // --- (1b) Pure mpLP (`H = NULL`) with both interior nullspace and secondary A_0 face ---
        {
            let c = [-1.0, -1.0];
            let a = [
                1.0, 1.0, // z0 + z1 <= 1.0 + th1 (primary active, lambda = 1)
                -1.0,
                0.0, // -z0 <= -0.8 - th0 (secondary active when 0.8 + th0 > 0.5 + 0.5*th1)
                0.0, -1.0, // -z1 <= 5.0
                1.0, 0.0, // z0 <= 5.0
                0.0, 1.0, // z1 <= 5.0
            ];
            let b = [1.0, -0.8, 5.0, 5.0, 5.0];
            let s = [0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let lb = [-1.0, -0.5];
            let ub = [1.0, 1.0];
            let mut prob: *mut EmpqpProblem = ptr::null_mut();
            assert_eq!(
                empqp_problem_new_dense_f64(
                    2,
                    5,
                    2,
                    ptr::null(),
                    c.as_ptr(),
                    ptr::null(),
                    a.as_ptr(),
                    b.as_ptr(),
                    s.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    lb.as_ptr(),
                    ub.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    &mut prob,
                ),
                EMPQP_OK
            );
            let empty_sol = make_empty_sol_for_fallback(2, 5, 2, &lb, &ub);
            let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
            assert_eq!(
                empqp_evaluator_new(
                    empty_sol,
                    prob,
                    EMPQP_FALLBACK_ONLINE,
                    EMPQP_PRECISION_ADAPTIVE_EFT_106,
                    &mut eval,
                ),
                EMPQP_OK
            );
            let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
            assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

            // Query 0: `[-0.5, 0.2]` => interior of optimal face (`F_z = [[0, 0.5], [0, 0.5]]`).
            // Query 1: `[0.1, 0.0]` => pinned by secondary constraint `-z0 <= -0.8 - th0` (`F_z = [[1, 0], [-1, 1]]`).
            let thetas = [-0.5, 0.2, 0.1, 0.0];
            let mut z_out = [0.0f64; 4];
            let mut st_out = [-1i32; 2];
            let mut fz_out = [0.0f64; 8];
            assert_eq!(
                empqp_evaluator_eval_batch_f64(
                    eval,
                    thetas.as_ptr(),
                    2,
                    1,
                    z_out.as_mut_ptr(),
                    ptr::null_mut(),
                    st_out.as_mut_ptr(),
                    fz_out.as_mut_ptr(),
                ),
                EMPQP_OK
            );
            assert_eq!(
                st_out,
                [
                    EMPQP_EVAL_HIT_ONLINE_FALLBACK,
                    EMPQP_EVAL_HIT_ONLINE_FALLBACK
                ]
            );

            let eps = 1e-6;
            for q in 0..2 {
                let th = [thetas[2 * q], thetas[2 * q + 1]];
                let mut fd = [0.0f64; 4];
                for j in 0..2 {
                    let mut tp = th;
                    let mut tm = th;
                    tp[j] += eps;
                    tm[j] -= eps;
                    let (mut zp, mut zm) = ([0.0; 2], [0.0; 2]);
                    let (mut sp, mut sm) = (-1, -1);
                    assert_eq!(
                        empqp_online_solver_solve_f64(
                            online,
                            tp.as_ptr(),
                            zp.as_mut_ptr(),
                            ptr::null_mut(),
                            &mut sp
                        ),
                        EMPQP_OK
                    );
                    assert_eq!(
                        empqp_online_solver_solve_f64(
                            online,
                            tm.as_ptr(),
                            zm.as_mut_ptr(),
                            ptr::null_mut(),
                            &mut sm
                        ),
                        EMPQP_OK
                    );
                    assert_eq!((sp, sm), (EMPQP_ONLINE_OPTIMAL, EMPQP_ONLINE_OPTIMAL));
                    for i in 0..2 {
                        fd[i * 2 + j] = (zp[i] - zm[i]) / (2.0 * eps);
                    }
                }
                for idx in 0..4 {
                    let diff = (fz_out[q * 4 + idx] - fd[idx]).abs();
                    assert!(
                        diff < 1e-7,
                        "mpLP fallback Jacobian mismatch at q={q}, idx={idx}: got {}, fd {}",
                        fz_out[q * 4 + idx],
                        fd[idx]
                    );
                }
            }

            empqp_online_solver_free(online);
            empqp_evaluator_free(eval);
            empqp_solution_free(empty_sol);
            empqp_problem_free(prob);
        }
    }
}

#[test]
fn test_batch_thread_clamping_sizes_overlap_and_concurrent_handles() {
    unsafe {
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut stats = EmpqpSolveStats::default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, &mut stats, &mut sol),
            EMPQP_OK
        );

        // Invalid enum codes rejected cleanly.
        let mut bad_eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(sol, ptr::null(), 99, EMPQP_PRECISION_FAST_53, &mut bad_eval),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(bad_eval.is_null());
        assert_eq!(
            empqp_evaluator_new(
                sol,
                ptr::null(),
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                -1,
                &mut bad_eval
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(bad_eval.is_null());

        // Overlapping stats_out & sol_out rejected in empqp_solve_offline.
        let mut raw_overlap = [0u64; 16];
        let stats_ptr = raw_overlap.as_mut_ptr() as *mut EmpqpSolveStats;
        let sol_ptr = raw_overlap.as_mut_ptr() as *mut *mut EmpqpSolution;
        assert_eq!(
            empqp_solve_offline(prob, &cfg, stats_ptr, sol_ptr),
            EMPQP_ERR_INVALID_ARG
        );

        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol,
                ptr::null(),
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval,
            ),
            EMPQP_OK
        );
        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

        // Exercise n_batch in {0, 1, 63, 64, 128} x threads in {0, 1, 2, u32::MAX} (both with and without F_z).
        for &nb in &[0usize, 1, 63, 64, 128] {
            let mut thetas = Vec::with_capacity(nb * 2);
            for q in 0..nb {
                let u = -0.8 + 1.6 * (q as f64) / ((nb.max(2) - 1) as f64);
                thetas.push(u);
                thetas.push(-0.5 * u);
            }
            let mut z_ref = vec![0.0f64; nb * 2];
            let mut fz_ref = vec![0.0f64; nb * 4];
            if nb > 0 {
                assert_eq!(
                    empqp_evaluator_eval_batch_f64(
                        eval,
                        thetas.as_ptr(),
                        nb,
                        1,
                        z_ref.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        fz_ref.as_mut_ptr(),
                    ),
                    EMPQP_OK
                );
            }
            for &th_req in &[0u32, 1, 2, u32::MAX] {
                let mut z_out = vec![0.0f64; nb * 2];
                let mut fz_out = vec![0.0f64; nb * 4];
                assert_eq!(
                    empqp_evaluator_eval_batch_f64(
                        eval,
                        if nb == 0 {
                            ptr::null()
                        } else {
                            thetas.as_ptr()
                        },
                        nb,
                        th_req,
                        if nb == 0 {
                            ptr::null_mut()
                        } else {
                            z_out.as_mut_ptr()
                        },
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ),
                    EMPQP_OK
                );
                assert_eq!(z_out, z_ref);

                assert_eq!(
                    empqp_evaluator_eval_batch_f64(
                        eval,
                        if nb == 0 {
                            ptr::null()
                        } else {
                            thetas.as_ptr()
                        },
                        nb,
                        th_req,
                        if nb == 0 {
                            ptr::null_mut()
                        } else {
                            z_out.as_mut_ptr()
                        },
                        ptr::null_mut(),
                        ptr::null_mut(),
                        if nb == 0 {
                            ptr::null_mut()
                        } else {
                            fz_out.as_mut_ptr()
                        },
                    ),
                    EMPQP_OK
                );
                assert_eq!(z_out, z_ref);
                assert_eq!(fz_out, fz_ref);
            }
        }

        // Overlapping input/output slice in eval_batch rejected cleanly.
        let mut shared_buf = vec![0.1f64; 16 * 2];
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval,
                shared_buf.as_ptr(),
                8,
                1,
                shared_buf[8..].as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        // Multi-threaded concurrent reads of shared EmpqpEvaluator and EmpqpOnlineSolver handles.
        let eval_addr = eval as usize;
        let online_addr = online as usize;
        std::thread::scope(|s| {
            for tid in 0..4usize {
                s.spawn(move || {
                    let ev_p = eval_addr as *const EmpqpEvaluator;
                    let on_p = online_addr as *const EmpqpOnlineSolver;
                    for step in 0..64usize {
                        let t0 = -0.9 + 0.025 * ((tid * 13 + step) % 64) as f64;
                        let t1 = 0.8 - 0.02 * ((tid * 7 + step) % 64) as f64;
                        let th = [t0, t1];
                        let (mut ze, mut zo) = ([0.0; 2], [0.0; 2]);
                        let (mut rid, mut ste, mut sto) = (0u32, -1i32, -1i32);
                        let mut obj = 0.0f64;
                        assert_eq!(
                            empqp_evaluator_eval_single_f64(
                                ev_p,
                                th.as_ptr(),
                                ze.as_mut_ptr(),
                                &mut rid,
                                &mut ste
                            ),
                            EMPQP_OK
                        );
                        assert_eq!(
                            empqp_online_solver_solve_f64(
                                on_p,
                                th.as_ptr(),
                                zo.as_mut_ptr(),
                                &mut obj,
                                &mut sto
                            ),
                            EMPQP_OK
                        );
                        assert_eq!(ste, EMPQP_EVAL_HIT_EXPLICIT);
                        assert_eq!(sto, EMPQP_ONLINE_OPTIMAL);
                        for i in 0..2 {
                            assert!((ze[i] - zo[i]).abs() < 1e-10);
                        }
                    }
                });
            }
        });

        empqp_online_solver_free(online);
        empqp_evaluator_free(eval);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_online_fallback_large_scale_psd_secondary_jacobian_finite_diff() {
    unsafe {
        // Degenerate rank-1 PSD QP (`H = diag(2, 0)`): `z1` lies in `ker(H)` and is pinned
        // onto a secondary minimum-norm optimal face at magnitude `q_z_norm = 1e15`:
        //   min z0^2 - 2*theta_0*z0  s.t.  -z1 <= -1e15 - 1e10*theta_1,  z1 <= 2e15,
        //   plus a duplicate collinear constraint `-2*z1 <= -2e15 - 2e10*theta_1` to exercise
        //   collinear candidate deduplication.
        // Exact canonical optimum: `z0*(theta) = theta_0`, `z1*(theta) = 1e15 + 1e10*theta_1`,
        // exact Jacobian: `F_z = [[1.0, 0.0], [0.0, 1e10]]`.
        let h = [2.0, 0.0, 0.0, 0.0];
        let c = [0.0, 0.0];
        let f = [-2.0, 0.0, 0.0, 0.0];
        let a = [
            0.0,
            -1.0, // -z1 <= -1e15 - 1e10 * th1  (secondary active at z1 = 1e15 + 1e10*th1)
            0.0, -2.0, // duplicate positive-collinear secondary constraint
            0.0, 1.0, // z1 <= 2e15
            1.0, 0.0, // z0 <= 1e6
            -1.0, 0.0, // -z0 <= 1e6
        ];
        let b = [-1e15, -2e15, 2e15, 1e6, 1e6];
        let s = [0.0, -1e10, 0.0, -2e10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lb = [-1.0, -1.0];
        let ub = [1.0, 1.0];

        let mut prob: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                2,
                5,
                2,
                h.as_ptr(),
                c.as_ptr(),
                f.as_ptr(),
                a.as_ptr(),
                b.as_ptr(),
                s.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb.as_ptr(),
                ub.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut prob,
            ),
            EMPQP_OK
        );

        let empty_sol = Box::into_raw(Box::new(EmpqpSolution {
            inner: empqp_core::types::ExplicitSolution {
                status: empqp_core::types::SolveStatus::Solved,
                problem_class: empqp_core::types::ProblemClass::PositiveSemidefiniteQp,
                n: 2,
                m: 5,
                p: 2,
                min_norm_radius: empqp_core::types::R_MIN,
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
                diagnostics: empqp_core::types::SolveDiagnostics::default(),
            },
        }));
        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                empty_sol,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval,
            ),
            EMPQP_OK
        );
        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

        let thetas = [0.25, 0.1, -0.4, -0.2];
        let mut z_out = [0.0f64; 4];
        let mut st_out = [-1i32; 2];
        let mut fz_out = [0.0f64; 8];
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval,
                thetas.as_ptr(),
                2,
                1,
                z_out.as_mut_ptr(),
                ptr::null_mut(),
                st_out.as_mut_ptr(),
                fz_out.as_mut_ptr(),
            ),
            EMPQP_OK
        );
        assert_eq!(
            st_out,
            [
                EMPQP_EVAL_HIT_ONLINE_FALLBACK,
                EMPQP_EVAL_HIT_ONLINE_FALLBACK
            ]
        );

        let expected_fz: [f64; 4] = [1.0, 0.0, 0.0, 1e10];
        let eps = 1e-2;
        for q in 0..2 {
            let th = [thetas[2 * q], thetas[2 * q + 1]];
            let mut fd = [0.0f64; 4];
            for j in 0..2 {
                let mut tp = th;
                let mut tm = th;
                tp[j] += eps;
                tm[j] -= eps;
                let (mut zp, mut zm) = ([0.0; 2], [0.0; 2]);
                let (mut sp, mut sm) = (-1, -1);
                assert_eq!(
                    empqp_online_solver_solve_f64(
                        online,
                        tp.as_ptr(),
                        zp.as_mut_ptr(),
                        ptr::null_mut(),
                        &mut sp
                    ),
                    EMPQP_OK
                );
                assert_eq!(
                    empqp_online_solver_solve_f64(
                        online,
                        tm.as_ptr(),
                        zm.as_mut_ptr(),
                        ptr::null_mut(),
                        &mut sm
                    ),
                    EMPQP_OK
                );
                assert_eq!((sp, sm), (EMPQP_ONLINE_OPTIMAL, EMPQP_ONLINE_OPTIMAL));
                for i in 0..2 {
                    fd[i * 2 + j] = (zp[i] - zm[i]) / (2.0 * eps);
                }
            }
            for idx in 0..4 {
                let got = fz_out[q * 4 + idx];
                let exact = expected_fz[idx];
                let scale = 1.0 + exact.abs();
                assert!(
                    (got - exact).abs() <= 1e-9 * scale,
                    "large-scale PSD Jacobian analytical mismatch q={q}, idx={idx}: got {got:.6e}, exact {exact:.6e}"
                );
                assert!(
                    (got - fd[idx]).abs() <= 1e-5 * scale,
                    "large-scale PSD Jacobian finite-diff mismatch q={q}, idx={idx}: got {got:.6e}, fd {:.6e}",
                    fd[idx]
                );
            }
        }

        empqp_online_solver_free(online);
        empqp_evaluator_free(eval);
        empqp_solution_free(empty_sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_solution_codegen_c99_ffi_contract_and_write_roundtrip() {
    unsafe {
        // NULL frees must be safe no-ops.
        empqp_codegen_output_free(ptr::null_mut());

        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut stats = EmpqpSolveStats::default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, &mut stats, &mut sol),
            EMPQP_OK
        );

        // Error checks: NULL sol, invalid prefix, invalid enums, reserved_flags, non-NULL u_indices with len=0.
        let mut cg: *mut EmpqpCodegenOutput = ptr::null_mut();
        assert_eq!(
            empqp_solution_codegen_c99(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                &mut cg
            ),
            EMPQP_ERR_NULL
        );
        assert!(cg.is_null());

        let bad_prefix = CString::new("0bad_prefix").unwrap();
        assert_eq!(
            empqp_solution_codegen_c99(
                sol,
                bad_prefix.as_ptr(),
                ptr::null(),
                ptr::null(),
                0,
                &mut cg
            ),
            EMPQP_ERR_INVALID_ARG
        );

        let mut bad_opts = empqp_codegen_options_default();
        bad_opts.index_mode = 99;
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), &bad_opts, ptr::null(), 0, &mut cg),
            EMPQP_ERR_INVALID_ARG
        );

        let mut bad_opts2 = empqp_codegen_options_default();
        bad_opts2.reserved_flags = 1;
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), &bad_opts2, ptr::null(), 0, &mut cg),
            EMPQP_ERR_INVALID_ARG
        );

        let mut bad_opts3 = empqp_codegen_options_default();
        bad_opts3.tol_override = -2.0;
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), &bad_opts3, ptr::null(), 0, &mut cg),
            EMPQP_ERR_INVALID_ARG
        );

        let u0 = [0usize];
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), ptr::null(), u0.as_ptr(), 0, &mut cg),
            EMPQP_ERR_INVALID_ARG
        );
        let u_oob = [99usize];
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), ptr::null(), u_oob.as_ptr(), 1, &mut cg),
            EMPQP_ERR_INVALID_ARG
        );

        // Pointer aliasing / overlap rejection must fail BEFORE overwriting output slot.
        let mut aliased_slot: *mut EmpqpCodegenOutput = 0x10usize as *mut EmpqpCodegenOutput;
        assert_eq!(
            empqp_solution_codegen_c99(
                sol,
                ptr::null(),
                ptr::null(),
                (&aliased_slot as *const *mut EmpqpCodegenOutput).cast::<usize>(),
                1,
                &mut aliased_slot,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(aliased_slot as usize, 0x10usize);
        assert_eq!(
            empqp_solution_codegen_c99(
                sol,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                sol as *mut EmpqpCodegenOutput as *mut *mut EmpqpCodegenOutput,
            ),
            EMPQP_ERR_INVALID_ARG
        );

        // Happy path: TondelOhdd + F32 + u_indices=[0] + disk write roundtrip.
        let mut opts = empqp_codegen_options_default();
        opts.index_mode = EMPQP_CODEGEN_INDEX_TONDEL_OHDD;
        opts.scalar_type = EMPQP_CODEGEN_SCALAR_F32;
        let prefix = CString::new("ffi_ohdd_ctrl").unwrap();
        assert_eq!(
            empqp_solution_codegen_c99(sol, prefix.as_ptr(), &opts, u0.as_ptr(), 1, &mut cg),
            EMPQP_OK,
            "codegen failed: {}",
            last_err_string()
        );
        assert!(!cg.is_null());

        let mut h_ptr: *const std::ffi::c_char = ptr::null();
        let mut h_len = 0usize;
        assert_eq!(
            empqp_codegen_output_header(cg, &mut h_ptr, &mut h_len),
            EMPQP_OK
        );
        assert!(!h_ptr.is_null() && h_len > 100);
        let h_str = CStr::from_ptr(h_ptr).to_str().unwrap();
        assert_eq!(h_str.len(), h_len);
        assert!(h_str.contains("ffi_ohdd_ctrl_eval"));

        let mut c_ptr: *const std::ffi::c_char = ptr::null();
        let mut c_len = 0usize;
        assert_eq!(
            empqp_codegen_output_source(cg, &mut c_ptr, &mut c_len),
            EMPQP_OK
        );
        assert!(!c_ptr.is_null() && c_len > 200);
        let c_str = CStr::from_ptr(c_ptr).to_str().unwrap();
        assert_eq!(c_str.len(), c_len);
        assert!(c_str.contains("#include \"ffi_ohdd_ctrl.h\""));

        let mut wcet = EmpqpCodegenWcet::default();
        assert_eq!(empqp_codegen_output_wcet(cg, &mut wcet), EMPQP_OK);
        assert_eq!(wcet.index_mode, EMPQP_CODEGEN_INDEX_TONDEL_OHDD);
        assert_eq!(wcet.n_regions, stats.n_regions);
        assert_eq!(wcet.n_out, 1);
        assert!(wcet.flash_bytes_total > 0 && wcet.worst_case_flops > 0);

        let empty_dir = CString::new("").unwrap();
        assert_eq!(
            empqp_codegen_output_write_files(cg, empty_dir.as_ptr()),
            EMPQP_ERR_INVALID_ARG
        );

        let dir = std::env::temp_dir().join(format!("empqp_ffi_cg_{}", std::process::id()));
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        assert_eq!(
            empqp_codegen_output_write_files(cg, dir_c.as_ptr()),
            EMPQP_OK
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("ffi_ohdd_ctrl.h")).unwrap(),
            h_str
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("ffi_ohdd_ctrl.c")).unwrap(),
            c_str
        );
        let _ = std::fs::remove_dir_all(&dir);

        empqp_codegen_output_free(cg);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_eval_batch_tiled_multi_tile_parity_and_nonfinite_fail_before_write() {
    unsafe {
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );
        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval,
            ),
            EMPQP_OK
        );

        // 2,507 queries: crosses multiple BATCH_TILE=512 boundaries, non-multiple of 8 for
        // check_all_finite remainder, and triggers multi-threaded batch dispatch.
        let n_batch = 2507usize;
        let mut thetas = Vec::with_capacity(n_batch * 2);
        for q in 0..n_batch {
            let a = -1.45 + 2.9 * ((q * 37 % n_batch) as f64) / (n_batch as f64);
            let b = -1.45 + 2.9 * ((q * 73 % n_batch) as f64) / (n_batch as f64);
            thetas.push(a);
            thetas.push(b);
        }

        let mut z1 = vec![0.0f64; n_batch * 2];
        let mut r1 = vec![0u32; n_batch];
        let mut s1 = vec![-1i32; n_batch];
        let mut f1 = vec![0.0f64; n_batch * 4];
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval,
                thetas.as_ptr(),
                n_batch,
                1,
                z1.as_mut_ptr(),
                r1.as_mut_ptr(),
                s1.as_mut_ptr(),
                f1.as_mut_ptr(),
            ),
            EMPQP_OK
        );

        // Multi-threaded (threads=4 and threads=0) must match 1T bit-for-bit, including NULL optional outputs.
        for &threads in &[4u32, 0u32] {
            let mut zt = vec![0.0f64; n_batch * 2];
            let mut rt = vec![0u32; n_batch];
            let mut st = vec![-1i32; n_batch];
            let mut ft = vec![0.0f64; n_batch * 4];
            assert_eq!(
                empqp_evaluator_eval_batch_f64(
                    eval,
                    thetas.as_ptr(),
                    n_batch,
                    threads,
                    zt.as_mut_ptr(),
                    rt.as_mut_ptr(),
                    st.as_mut_ptr(),
                    ft.as_mut_ptr(),
                ),
                EMPQP_OK
            );
            assert_eq!(z1, zt);
            assert_eq!(r1, rt);
            assert_eq!(s1, st);
            assert_eq!(f1, ft);

            // NULL reg_out & st_out with non-NULL fz_out (exercises stack reg_tile path).
            let mut z_only = vec![0.0f64; n_batch * 2];
            let mut f_only = vec![0.0f64; n_batch * 4];
            assert_eq!(
                empqp_evaluator_eval_batch_f64(
                    eval,
                    thetas.as_ptr(),
                    n_batch,
                    threads,
                    z_only.as_mut_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    f_only.as_mut_ptr(),
                ),
                EMPQP_OK
            );
            assert_eq!(z1, z_only);
            assert_eq!(f1, f_only);
        }

        // Inject non-finite value at the very last remainder element: must fail BEFORE writing outputs.
        for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_th = thetas.clone();
            let last_idx = bad_th.len() - 1;
            bad_th[last_idx] = bad_val;
            let mut z_sent = vec![42.0f64; n_batch * 2];
            let mut r_sent = vec![77u32; n_batch];
            let mut s_sent = vec![-99i32; n_batch];
            let mut f_sent = vec![-13.0f64; n_batch * 4];
            assert_eq!(
                empqp_evaluator_eval_batch_f64(
                    eval,
                    bad_th.as_ptr(),
                    n_batch,
                    4,
                    z_sent.as_mut_ptr(),
                    r_sent.as_mut_ptr(),
                    s_sent.as_mut_ptr(),
                    f_sent.as_mut_ptr(),
                ),
                EMPQP_ERR_INVALID_ARG
            );
            assert!(last_err_string().contains(&format!("index {last_idx}")));
            assert!(z_sent.iter().all(|&v| v == 42.0));
            assert!(r_sent.iter().all(|&v| v == 77));
            assert!(s_sent.iter().all(|&v| v == -99));
            assert!(f_sent.iter().all(|&v| v == -13.0));
        }

        empqp_evaluator_free(eval);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_fallible_oom_duplicate_u_indices_and_alias_guards() {
    unsafe {
        // 1. Huge legal pure-mpLP dimension (n = 1_000_000_000, h = NULL => 8 EB zero Hessian,
        //    which fits within u32::MAX and isize::MAX byte checks yet exceeds 64-bit virtual
        //    address space even under macOS ARM64 Mach VM overcommit) must return
        //    EMPQP_ERR_OUT_OF_MEMORY cleanly instead of aborting or faulting physical RAM.
        let lb = [-1.0f64];
        let ub = [1.0f64];
        let mut oom_prob: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                1_000_000_000,
                0,
                1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb.as_ptr(),
                ub.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut oom_prob,
            ),
            EMPQP_ERR_OUT_OF_MEMORY
        );
        assert!(oom_prob.is_null());
        assert!(last_err_string().contains("out of memory"));

        // 2. Output aliasing in *_dims, early NULL check on get_region_duals_f64,
        //    and duplicate / oversized u_indices guards in empqp_solution_codegen_c99.
        let prob = build_test_problem(false);
        let mut alias_sz = 0usize;
        assert_eq!(
            empqp_problem_dims(
                prob,
                &mut alias_sz,
                &mut alias_sz,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );
        assert_eq!(
            empqp_solution_dims(
                sol,
                &mut alias_sz,
                &mut alias_sz,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        // Required n_duals_out == NULL must return EMPQP_ERR_NULL even when solution lacks duals.
        assert_eq!(
            empqp_solution_get_region_duals_f64(
                sol,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_NULL
        );

        let mut eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol,
                ptr::null(),
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_FAST_53,
                &mut eval,
            ),
            EMPQP_OK
        );
        assert_eq!(
            empqp_evaluator_dims(eval, &mut alias_sz, &mut alias_sz),
            EMPQP_ERR_INVALID_ARG
        );

        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);
        assert_eq!(
            empqp_online_solver_dims(online, &mut alias_sz, &mut alias_sz),
            EMPQP_ERR_INVALID_ARG
        );

        // Codegen duplicate u_indices, NULL u_indices with len > 0, and oversized n_u_indices > sol.n.
        let mut cg: *mut EmpqpCodegenOutput = ptr::null_mut();
        let u_dup = [0usize, 0usize];
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), ptr::null(), u_dup.as_ptr(), 2, &mut cg),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(cg.is_null());
        assert_eq!(
            empqp_solution_codegen_c99(sol, ptr::null(), ptr::null(), ptr::null(), 1, &mut cg),
            EMPQP_ERR_NULL
        );
        assert!(cg.is_null());
        // Single-element pointer with oversized n_u_indices must fail BEFORE reading past sol.n,
        // clear the non-null sentinel *out_codegen to NULL, and report dimension mismatch.
        let u_one = [0usize];
        cg = 0x10usize as *mut EmpqpCodegenOutput;
        assert_eq!(
            empqp_solution_codegen_c99(
                sol,
                ptr::null(),
                ptr::null(),
                u_one.as_ptr(),
                1_000_000,
                &mut cg,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(cg.is_null());
        assert!(last_err_string().contains("exceeds solution dimension"));

        // Prefix pointer overlapping out_codegen must fail BEFORE clobbering out_codegen.
        #[repr(align(8))]
        struct AlignedPrefix([u8; 8]);
        let mut prefix_slot = AlignedPrefix(*b"overlap\0");
        let prefix_as_out = prefix_slot.0.as_mut_ptr().cast::<*mut EmpqpCodegenOutput>();
        assert_eq!(
            empqp_solution_codegen_c99(
                sol,
                prefix_slot.0.as_ptr().cast::<std::ffi::c_char>(),
                ptr::null(),
                ptr::null(),
                0,
                prefix_as_out,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("must not overlap"));
        assert_eq!(&prefix_slot.0, b"overlap\0");

        // 3. Handle-vs-output overlap guards across non-hot-path constructors & solution getters.
        assert_eq!(
            empqp_evaluator_new(
                sol,
                ptr::null(),
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_FAST_53,
                sol.cast::<*mut EmpqpEvaluator>(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_evaluator_new(
                sol,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_FAST_53,
                prob.cast::<*mut EmpqpEvaluator>(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_online_solver_new(prob, prob.cast::<*mut EmpqpOnlineSolver>(),),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_num_regions(sol, sol.cast::<u64>()),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_aux_flags(sol, sol.cast::<u32>()),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_get_region_law_f64(sol, 0, sol.cast::<f64>(), ptr::null_mut(),),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_get_region_law_f64(sol, 0, ptr::null_mut(), sol.cast::<f64>(),),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_verify_solution(prob, sol, 1, sol.cast::<EmpqpVerifyReport>(),),
            EMPQP_ERR_INVALID_ARG
        );

        // Full auxiliary-payload solution to verify handle-vs-output overlap on output_law, duals, value_fn.
        let prob_aux = build_test_problem(true);
        let mut aux_cfg = empqp_solve_config_default();
        aux_cfg.compute_duals = 1;
        aux_cfg.compute_value_fn = 1;
        let mut sol_aux: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob_aux, &aux_cfg, ptr::null_mut(), &mut sol_aux),
            EMPQP_OK
        );
        assert_eq!(
            empqp_solution_get_region_output_law_f64(
                sol_aux,
                0,
                sol_aux.cast::<f64>(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_get_region_value_fn_f64(
                sol_aux,
                0,
                sol_aux.cast::<f64>(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        // Pick a region with active duals (k > 0) to verify sol vs indices/f_lam/g_lam overlap.
        let mut nr_aux = 0u64;
        assert_eq!(empqp_solution_num_regions(sol_aux, &mut nr_aux), EMPQP_OK);
        let mut dual_reg = None;
        for r in 0..nr_aux {
            let mut k = 0usize;
            assert_eq!(
                empqp_solution_get_region_duals_f64(
                    sol_aux,
                    r,
                    &mut k,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                EMPQP_OK
            );
            if k > 0 {
                dual_reg = Some(r);
                break;
            }
        }
        let dr = dual_reg.expect("expected a region with active duals");
        let mut nd_tmp = 0usize;
        assert_eq!(
            empqp_solution_get_region_duals_f64(
                sol_aux,
                dr,
                &mut nd_tmp,
                sol_aux.cast::<u32>(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_get_region_duals_f64(
                sol_aux,
                dr,
                &mut nd_tmp,
                ptr::null_mut(),
                sol_aux.cast::<f64>(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_get_region_duals_f64(
                sol_aux,
                dr,
                &mut nd_tmp,
                ptr::null_mut(),
                ptr::null_mut(),
                sol_aux.cast::<f64>(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        // 4. NULL prob takes precedence over oversized ny in set_output_map,
        //    and check_no_overlap rejects address-space wraparound cleanly.
        assert_eq!(
            empqp_problem_set_output_map(ptr::null_mut(), usize::MAX, ptr::null(), ptr::null()),
            EMPQP_ERR_NULL
        );
        let mut z_dummy = [0.0f64; 2];
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval,
                (usize::MAX - 7) as *const f64,
                z_dummy.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("overflows address space"));

        empqp_solution_free(sol_aux);
        empqp_problem_free(prob_aux);
        empqp_online_solver_free(online);
        empqp_evaluator_free(eval);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_ffi_evaluator_explicit_only_retains_problem_without_online_fallback() {
    unsafe {
        // 1D strictly convex QP: min 0.5 * z^2 - theta * z  s.t.  0 <= z <= 2e-7,  theta in [-1, 1].
        // Exact critical partition:
        // - [-1.0, 0.0]:   active = [0] (`-z <= 0`),    z = 0.0
        // - [0.0, 2e-7]:   active = []  (unconstrained), z = theta (genuine thin region!)
        // - [2e-7, 1.0]:   active = [1] (`z <= 2e-7`),   z = 2e-7
        let h = [1.0f64];
        let c = [0.0f64];
        let f = [-1.0f64];
        let a = [-1.0f64, 1.0];
        let b = [0.0f64, 2.0e-7];
        let s = [0.0f64, 0.0];
        let lb_th = [-1.0f64];
        let ub_th = [1.0f64];

        let mut prob: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                1,
                2,
                1,
                h.as_ptr(),
                c.as_ptr(),
                f.as_ptr(),
                a.as_ptr(),
                b.as_ptr(),
                s.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb_th.as_ptr(),
                ub_th.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut prob,
            ),
            EMPQP_OK
        );

        // Large table (`nr = 8,195 > 8,192`) with an intentional uncovered feasible gap on
        // `(2e-7, 0.5)` to prove ExplicitOnly NEVER invokes online fallback even when `prob`
        // is passed for `SchurQpCore` indexing.
        let nr = 8_195usize;
        let thin_idx = nr - 1;
        let mut offsets = Vec::with_capacity(nr + 1);
        let mut a_reg = Vec::with_capacity(nr * 2);
        let mut b_reg = Vec::with_capacity(nr * 2);
        let mut cheb_c = Vec::with_capacity(nr);
        let mut cheb_r = Vec::with_capacity(nr);
        let mut active_offsets = Vec::with_capacity(nr + 1);
        let mut active_indices = Vec::with_capacity(nr);
        let mut f_z = Vec::with_capacity(nr);
        let mut g_z = Vec::with_capacity(nr);

        let mut push_seg = |lo: f64, hi: f64, act: Option<u32>, fz: f64, gz: f64| {
            offsets.push(b_reg.len() as u64);
            a_reg.extend_from_slice(&[1.0, -1.0]);
            b_reg.extend_from_slice(&[hi, -lo]);
            cheb_c.push(0.5 * (lo + hi));
            cheb_r.push(0.5 * (hi - lo));
            active_offsets.push(active_indices.len() as u64);
            if let Some(ai) = act {
                active_indices.push(ai);
            }
            f_z.push(fz);
            g_z.push(gz);
        };
        push_seg(-1.0, 0.0, Some(0), 0.0, 0.0);
        let n_hi = nr - 2;
        for i in 0..n_hi {
            let lo = 0.5 + 0.5 * (i as f64) / (n_hi as f64);
            let hi = 0.5 + 0.5 * ((i + 1) as f64) / (n_hi as f64);
            push_seg(lo, hi, Some(1), 0.0, 2.0e-7);
        }
        push_seg(0.0, 2.0e-7, None, 1.0, 0.0);
        offsets.push(b_reg.len() as u64);
        active_offsets.push(active_indices.len() as u64);

        let sol_raw = Box::into_raw(Box::new(EmpqpSolution {
            inner: empqp_core::types::ExplicitSolution {
                status: empqp_core::types::SolveStatus::Solved,
                problem_class: empqp_core::types::ProblemClass::StrictConvexQp,
                n: 1,
                m: 2,
                p: 1,
                min_norm_radius: empqp_core::types::R_MIN,
                theta_center: vec![0.0],
                theta_scale: vec![1.0],
                n_regions: nr,
                region_halfspace_offsets: offsets,
                a_reg,
                b_reg,
                cheb_centers: cheb_c,
                cheb_radii_norm: cheb_r,
                region_flags: vec![0; nr],
                active_offsets,
                active_indices,
                f_z,
                g_z,
                aux: None,
                diagnostics: empqp_core::types::SolveDiagnostics::default(),
            },
        }));

        let mut eval_exp: *mut EmpqpEvaluator = ptr::null_mut();
        let mut eval_onl: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol_raw,
                prob,
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval_exp,
            ),
            EMPQP_OK,
            "ExplicitOnly evaluator build failed: {}",
            last_err_string()
        );
        assert_eq!(
            empqp_evaluator_new(
                sol_raw,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval_onl,
            ),
            EMPQP_OK
        );

        // Verify `prob_opt` was forwarded to build the index's `SchurQpCore` and `tol` propagated.
        assert!(
            (*eval_exp).inner.index().qp_core().is_some(),
            "ExplicitOnly with non-null prob_opt must retain SchurQpCore for exact index checks"
        );
        assert_eq!((*eval_exp).inner.index().tol(), 1e-7);

        // 1. Thin region center `[1e-7]` must hit explicitly (matching ONLINE evaluator).
        let th_thin = [1.0e-7f64];
        let mut z_exp = [0.0f64; 1];
        let mut z_onl = [0.0f64; 1];
        let mut rid_exp = EMPQP_REGION_NONE;
        let mut rid_onl = EMPQP_REGION_NONE;
        let mut st_exp = -1i32;
        let mut st_onl = -1i32;
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_exp,
                th_thin.as_ptr(),
                z_exp.as_mut_ptr(),
                &mut rid_exp,
                &mut st_exp,
            ),
            EMPQP_OK
        );
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_onl,
                th_thin.as_ptr(),
                z_onl.as_mut_ptr(),
                &mut rid_onl,
                &mut st_onl,
            ),
            EMPQP_OK
        );
        assert_eq!(st_exp, EMPQP_EVAL_HIT_EXPLICIT);
        assert_eq!(st_onl, EMPQP_EVAL_HIT_EXPLICIT);
        assert_eq!(rid_exp, thin_idx as u32);
        assert_eq!(rid_onl, thin_idx as u32);
        assert!((z_exp[0] - 1.0e-7).abs() <= 1e-14);
        assert!((z_exp[0] - z_onl[0]).abs() <= 1e-14);

        // 2. Feasible uncovered gap point `[0.25]`: ExplicitOnly MUST NOT fall back online!
        let th_gap = [0.25f64];
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_exp,
                th_gap.as_ptr(),
                z_exp.as_mut_ptr(),
                &mut rid_exp,
                &mut st_exp,
            ),
            EMPQP_OK
        );
        assert_eq!(st_exp, EMPQP_EVAL_OUT_OF_DOMAIN);
        assert_eq!(rid_exp, EMPQP_REGION_NONE);
        assert_eq!(z_exp[0], 0.0);

        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_onl,
                th_gap.as_ptr(),
                z_onl.as_mut_ptr(),
                &mut rid_onl,
                &mut st_onl,
            ),
            EMPQP_OK
        );
        assert_eq!(st_onl, EMPQP_EVAL_HIT_ONLINE_FALLBACK);
        assert_eq!(rid_onl, EMPQP_REGION_NONE);
        assert!((z_onl[0] - 2.0e-7).abs() <= 1e-14);

        // 3. Batch evaluation over `[thin_center, gap, interior]` confirms strict ExplicitOnly semantics.
        let batch_th = [1.0e-7f64, 0.25, -0.5, 0.75];
        let mut bz = [0.0f64; 4];
        let mut br = [0u32; 4];
        let mut bs = [-1i32; 4];
        assert_eq!(
            empqp_evaluator_eval_batch_f64(
                eval_exp,
                batch_th.as_ptr(),
                4,
                1,
                bz.as_mut_ptr(),
                br.as_mut_ptr(),
                bs.as_mut_ptr(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert_eq!(bs[0], EMPQP_EVAL_HIT_EXPLICIT);
        assert_eq!(br[0], thin_idx as u32);
        assert!((bz[0] - 1.0e-7).abs() <= 1e-14);
        assert_eq!(bs[1], EMPQP_EVAL_OUT_OF_DOMAIN);
        assert_eq!(br[1], EMPQP_REGION_NONE);
        assert_eq!(bz[1], 0.0);
        assert_eq!(bs[2], EMPQP_EVAL_HIT_EXPLICIT);
        assert_eq!(br[2], 0);
        assert_eq!(bz[2], 0.0);
        assert_eq!(bs[3], EMPQP_EVAL_HIT_EXPLICIT);
        assert!((bz[3] - 2.0e-7).abs() <= 1e-14);

        // 4. ExplicitOnly with `prob_opt == NULL` (`exact_hrep` path, `qp_core == None`):
        //    thin region center still hits cleanly without neighbor hijacking and gap stays OOD.
        let mut eval_null: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol_raw,
                ptr::null(),
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval_null,
            ),
            EMPQP_OK
        );
        assert!((*eval_null).inner.index().qp_core().is_none());
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_null,
                th_thin.as_ptr(),
                z_exp.as_mut_ptr(),
                &mut rid_exp,
                &mut st_exp,
            ),
            EMPQP_OK
        );
        assert_eq!(st_exp, EMPQP_EVAL_HIT_EXPLICIT);
        assert_eq!(rid_exp, thin_idx as u32);
        assert!((z_exp[0] - 1.0e-7).abs() <= 1e-14);
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_null,
                th_gap.as_ptr(),
                z_exp.as_mut_ptr(),
                &mut rid_exp,
                &mut st_exp,
            ),
            EMPQP_OK
        );
        assert_eq!(st_exp, EMPQP_EVAL_OUT_OF_DOMAIN);
        assert_eq!(rid_exp, EMPQP_REGION_NONE);
        empqp_evaluator_free(eval_null);

        // 5. ExplicitOnly with a PSD `prob_opt` (`H = 0`, `qp_core == None` -> `exact_hrep` path):
        //    thin region center hits cleanly and uncovered feasible gap never falls back online.
        let h_psd = [0.0f64];
        let mut prob_psd: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                1,
                2,
                1,
                h_psd.as_ptr(),
                c.as_ptr(),
                f.as_ptr(),
                a.as_ptr(),
                b.as_ptr(),
                s.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb_th.as_ptr(),
                ub_th.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut prob_psd,
            ),
            EMPQP_OK
        );
        let mut eval_psd: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new(
                sol_raw,
                prob_psd,
                EMPQP_FALLBACK_EXPLICIT_ONLY,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut eval_psd,
            ),
            EMPQP_OK
        );
        assert!((*eval_psd).inner.index().qp_core().is_none());
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_psd,
                th_thin.as_ptr(),
                z_exp.as_mut_ptr(),
                &mut rid_exp,
                &mut st_exp,
            ),
            EMPQP_OK
        );
        assert_eq!(st_exp, EMPQP_EVAL_HIT_EXPLICIT);
        assert_eq!(rid_exp, thin_idx as u32);
        assert!((z_exp[0] - 1.0e-7).abs() <= 1e-14);
        assert_eq!(
            empqp_evaluator_eval_single_f64(
                eval_psd,
                th_gap.as_ptr(),
                z_exp.as_mut_ptr(),
                &mut rid_exp,
                &mut st_exp,
            ),
            EMPQP_OK
        );
        assert_eq!(st_exp, EMPQP_EVAL_OUT_OF_DOMAIN);
        assert_eq!(rid_exp, EMPQP_REGION_NONE);
        empqp_evaluator_free(eval_psd);
        empqp_problem_free(prob_psd);

        empqp_evaluator_free(eval_onl);
        empqp_evaluator_free(eval_exp);
        empqp_solution_free(sol_raw);
        empqp_problem_free(prob);
    }
}

// ===========================================================================
// ABI v1.1 Comprehensive Unit & Integration Tests
// ===========================================================================

#[test]
fn test_v11_problem_save_load_roundtrip() {
    unsafe {
        let prob = build_test_problem(false);
        assert_eq!(
            empqp_problem_save_file(ptr::null(), CString::new("x.mpqpbin").unwrap().as_ptr()),
            EMPQP_ERR_NULL
        );
        assert_eq!(empqp_problem_save_file(prob, ptr::null()), EMPQP_ERR_NULL);

        let path =
            std::env::temp_dir().join(format!("empqp_ffi_v11_prob_{}.mpqpbin", std::process::id()));
        let path_c = CString::new(path.to_str().unwrap()).unwrap();
        assert_eq!(
            empqp_problem_save_file(prob, path_c.as_ptr()),
            EMPQP_OK,
            "save_file failed: {}",
            last_err_string()
        );

        let mut prob2: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_load_file(path_c.as_ptr(), &mut prob2),
            EMPQP_OK,
            "load_file failed: {}",
            last_err_string()
        );
        let _ = std::fs::remove_file(&path);
        assert!(!prob2.is_null());

        let (mut n1, mut m1, mut p1, mut eq1, mut th1, mut ny1) = (0, 0, 0, 0, 0, 0);
        let (mut n2, mut m2, mut p2, mut eq2, mut th2, mut ny2) = (0, 0, 0, 0, 0, 0);
        assert_eq!(
            empqp_problem_dims(prob, &mut n1, &mut m1, &mut p1, &mut eq1, &mut th1, &mut ny1),
            EMPQP_OK
        );
        assert_eq!(
            empqp_problem_dims(prob2, &mut n2, &mut m2, &mut p2, &mut eq2, &mut th2, &mut ny2),
            EMPQP_OK
        );
        assert_eq!((n1, m1, p1, eq1, th1, ny1), (n2, m2, p2, eq2, th2, ny2));
        assert_eq!((*prob).raw, (*prob2).raw);

        empqp_problem_free(prob2);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_solve_offline_ex_all_sinks_lipschitz_and_partial_retention() {
    unsafe {
        let prob_plain = build_test_problem(false);
        let prob_mapped = build_test_problem(true);

        // 1. FULL mode with primal laws + verify + strict_radius_cut=1.
        let mut cfg = empqp_solve_config_ex_default();
        assert_eq!(cfg.compute_primal_laws, 1);
        assert_eq!(cfg.strict_radius_cut, 0);
        cfg.verify_flag = 1;
        cfg.strict_radius_cut = 1;
        cfg.threads = 2;
        let mut stats_full = EmpqpSolveStatsEx::default();
        let mut sol_full: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg,
                ptr::null(),
                0,
                &mut stats_full,
                &mut sol_full,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK,
            "solve_offline_ex full failed: {}",
            last_err_string()
        );
        assert!(stats_full.n_regions >= 5);
        assert!(stats_full.sink_bytes > 0);
        assert_eq!(stats_full.verify_passed, 1);
        assert_eq!(stats_full.lipschitz_worst_region_idx, u64::MAX);

        // 2. FULL mode with compute_primal_laws = 0.
        let mut cfg_noprim = empqp_solve_config_ex_default();
        cfg_noprim.compute_primal_laws = 0;
        let mut stats_np = EmpqpSolveStatsEx::default();
        let mut sol_np: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_noprim,
                ptr::null(),
                0,
                &mut stats_np,
                &mut sol_np,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert_eq!(stats_np.n_regions, stats_full.n_regions);
        let mut flags_np = 99u32;
        assert_eq!(empqp_solution_aux_flags(sol_np, &mut flags_np), EMPQP_OK);
        assert_eq!(flags_np & EMPQP_SOL_HAS_PRIMAL_LAWS, 0);
        empqp_solution_free(sol_np);

        // Reject compute_primal_laws=0 combined with verify_flag=1 or compute_duals=1.
        cfg_noprim.verify_flag = 1;
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_noprim,
                ptr::null(),
                0,
                &mut stats_np,
                &mut sol_np,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(sol_np.is_null());

        // 3. COUNT_ONLY and BOUNDARY (both sol_out==NULL and sol_out!=NULL).
        let mut cfg_cnt = empqp_solve_config_ex_default();
        cfg_cnt.sink_mode = EMPQP_SINK_COUNT_ONLY;
        let mut stats_cnt = EmpqpSolveStatsEx::default();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_cnt,
                ptr::null(),
                0,
                &mut stats_cnt,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert_eq!(stats_cnt.n_regions, stats_full.n_regions);

        let mut cfg_bnd = empqp_solve_config_ex_default();
        cfg_bnd.sink_mode = EMPQP_SINK_BOUNDARY;
        let mut stats_bnd = EmpqpSolveStatsEx::default();
        let mut sol_bnd: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_bnd,
                ptr::null(),
                0,
                &mut stats_bnd,
                &mut sol_bnd,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert_eq!(stats_bnd.n_regions, stats_full.n_regions);
        assert!(stats_bnd.sink_bytes > 0 && stats_bnd.sink_bytes < stats_full.sink_bytes);
        assert!(!sol_bnd.is_null());
        let mut flags_bnd = 99u32;
        assert_eq!(empqp_solution_aux_flags(sol_bnd, &mut flags_bnd), EMPQP_OK);
        assert_eq!(flags_bnd, 0);
        empqp_solution_free(sol_bnd);

        // 4. LIPSCHITZ mode: full F_z, output_map, row_indices, mutual exclusion, truncation guard.
        let mut cfg_lip = empqp_solve_config_ex_default();
        cfg_lip.sink_mode = EMPQP_SINK_LIPSCHITZ;
        let mut stats_lip = EmpqpSolveStatsEx::default();
        let mut worst_c = [0.0f64; 2];
        let mut act_len = 0usize;
        // First query active set length with active_out == NULL.
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip,
                ptr::null(),
                0,
                &mut stats_lip,
                ptr::null_mut(),
                worst_c.as_mut_ptr(),
                ptr::null_mut(),
                &mut act_len,
            ),
            EMPQP_OK
        );
        assert_eq!(stats_lip.n_regions, stats_full.n_regions);
        assert!(stats_lip.lipschitz_max_spectral_norm > 0.0);
        assert!(
            stats_lip.lipschitz_max_frobenius_norm >= stats_lip.lipschitz_max_spectral_norm - 1e-12
        );
        assert!(stats_lip.lipschitz_max_l1_norm > 0.0 && stats_lip.lipschitz_max_linf_norm > 0.0);
        assert!(stats_lip.lipschitz_worst_region_idx < stats_full.n_regions);
        assert!(worst_c.iter().all(|v| v.is_finite()));

        // Now copy with capacity buffer (plus test sentinel against overflow when cap=0).
        let mut sentinel_buf = [0xDEAD_BEEFu32; 4];
        let mut cap_zero = 0usize;
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip,
                ptr::null(),
                0,
                &mut stats_lip,
                ptr::null_mut(),
                ptr::null_mut(),
                sentinel_buf.as_mut_ptr(),
                &mut cap_zero,
            ),
            EMPQP_OK
        );
        assert_eq!(cap_zero, act_len);
        assert_eq!(sentinel_buf, [0xDEAD_BEEFu32; 4]);

        // output_map automatic projection vs row_indices=[0] must match!
        let mut stats_lip_om = EmpqpSolveStatsEx::default();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_mapped,
                &cfg_lip,
                ptr::null(),
                0,
                &mut stats_lip_om,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        let row0 = [0usize];
        let mut stats_lip_row0 = EmpqpSolveStatsEx::default();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip,
                row0.as_ptr(),
                1,
                &mut stats_lip_row0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert!(
            (stats_lip_om.lipschitz_max_spectral_norm - stats_lip_row0.lipschitz_max_spectral_norm)
                .abs()
                < 1e-12
        );

        // Both output_map AND lip_row_indices_opt set => EMPQP_ERR_INVALID_ARG!
        assert_eq!(
            empqp_solve_offline_ex(
                prob_mapped,
                &cfg_lip,
                row0.as_ptr(),
                1,
                &mut stats_lip_om,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        // n_lip_rows > n must fail cleanly before reading past row0, clearing *sol_out.
        let mut sol_guard = 0x10usize as *mut EmpqpSolution;
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip,
                row0.as_ptr(),
                1_000_000,
                &mut stats_lip,
                &mut sol_guard,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(sol_guard.is_null());
        assert!(last_err_string().contains("exceeds problem dimension"));

        // sol_out overlapping lip_worst_center_out_opt[1] must fail BEFORE clobbering memory!
        let mut overlap_center = [123.5f64, 456.25f64];
        let aliased_sol_out = (&mut overlap_center[1] as *mut f64).cast::<*mut EmpqpSolution>();
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip,
                ptr::null(),
                0,
                &mut stats_lip,
                aliased_sol_out,
                overlap_center.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(overlap_center, [123.5f64, 456.25f64]);

        // Outside LIPSCHITZ mode (FULL / COUNT_ONLY / BOUNDARY), non-NULL lip_worst_* buffers
        // are deterministically zeroed and *lip_worst_active_len_inout_opt is set to 0.
        for &sink_m in &[EMPQP_SINK_COUNT_ONLY, EMPQP_SINK_BOUNDARY, EMPQP_SINK_FULL] {
            let mut cfg_m = empqp_solve_config_ex_default();
            cfg_m.sink_mode = sink_m;
            let mut c_buf = [99.0f64; 2];
            let mut a_buf = [77u32; 4];
            let mut a_len = 4usize;
            let mut s_tmp: *mut EmpqpSolution = ptr::null_mut();
            let sol_ptr = if sink_m == EMPQP_SINK_FULL {
                &mut s_tmp as *mut *mut EmpqpSolution
            } else {
                ptr::null_mut()
            };
            assert_eq!(
                empqp_solve_offline_ex(
                    prob_plain,
                    &cfg_m,
                    ptr::null(),
                    0,
                    &mut stats_lip,
                    sol_ptr,
                    c_buf.as_mut_ptr(),
                    a_buf.as_mut_ptr(),
                    &mut a_len,
                ),
                EMPQP_OK
            );
            assert_eq!(c_buf, [0.0, 0.0]);
            assert_eq!(a_buf, [0, 0, 0, 0]);
            assert_eq!(a_len, 0);
            empqp_solution_free(s_tmp);
        }

        // active_out != NULL without len_inout => EMPQP_ERR_NULL.
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip,
                ptr::null(),
                0,
                &mut stats_lip,
                ptr::null_mut(),
                ptr::null_mut(),
                sentinel_buf.as_mut_ptr(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_NULL
        );

        // 5. Partial Lipschitz retention on early stop (max_regions = 2 < full).
        let mut cfg_lip_cap = cfg_lip;
        cfg_lip_cap.max_regions = 2;
        let mut stats_partial = EmpqpSolveStatsEx::default();
        let mut partial_center = [f64::NAN; 2];
        let mut partial_act_len = 0usize;
        let rc_partial = empqp_solve_offline_ex(
            prob_plain,
            &cfg_lip_cap,
            ptr::null(),
            0,
            &mut stats_partial,
            ptr::null_mut(),
            partial_center.as_mut_ptr(),
            ptr::null_mut(),
            &mut partial_act_len,
        );
        assert_eq!(rc_partial, EMPQP_ERR_SOLVE_FAILED);
        assert_eq!(stats_partial.solve_status, EMPQP_SOLVE_STATUS_REGION_LIMIT);
        assert!(stats_partial.n_regions >= 1);
        assert!(stats_partial.lipschitz_max_spectral_norm > 0.0);
        assert!(stats_partial.lipschitz_max_frobenius_norm > 0.0);
        assert!(stats_partial.lipschitz_max_l1_norm > 0.0);
        assert!(stats_partial.lipschitz_max_linf_norm > 0.0);
        assert!(partial_center.iter().all(|v| v.is_finite()));

        // 6. LIPSCHITZ witness presence indicator:
        //    - When 0 regions are observed (e.g. radius > 1.0 or immediate MEMORY_LIMIT),
        //      lip_worst_center_out_opt is filled with NaN and *lip_worst_active_len_inout_opt = 0
        //      so callers can distinguish "no witness" from a valid witness at theta=[0, 0] with
        //      empty active set even when lipschitz_worst_region_idx == UINT64_MAX.
        let mut cfg_lip_zero = cfg_lip;
        cfg_lip_zero.radius = 2.0; // > normalized domain radius 1.0 => 0 regions visited
        let mut stats_zero = EmpqpSolveStatsEx::default();
        let mut zero_center = [42.0f64, -7.0];
        let mut zero_act_len = 99usize;
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip_zero,
                ptr::null(),
                0,
                &mut stats_zero,
                ptr::null_mut(),
                zero_center.as_mut_ptr(),
                ptr::null_mut(),
                &mut zero_act_len,
            ),
            EMPQP_OK
        );
        assert_eq!(stats_zero.n_regions, 0);
        assert_eq!(stats_zero.lipschitz_worst_region_idx, u64::MAX);
        assert!(zero_center.iter().all(|v| v.is_nan()));
        assert_eq!(zero_act_len, 0);

        // domain_decomp MEMORY_LIMIT in LIPSCHITZ mode: even when lipschitz_worst_region_idx ==
        // u64::MAX (and n_regions == 0 before leaf merge), retained worst-case witness is written
        // with finite in-domain coordinates (overwriting out-of-domain sentinel [11.0, 22.0])!
        let mut cfg_lip_mem = cfg_lip;
        cfg_lip_mem.max_mem_bytes = 1;
        cfg_lip_mem.decomp_budget = 1;
        cfg_lip_mem.threads = 2;
        let mut stats_mem = EmpqpSolveStatsEx::default();
        let mut mem_center = [11.0f64, 22.0];
        let mut mem_act_len = 55usize;
        let rc_mem = empqp_solve_offline_ex(
            prob_plain,
            &cfg_lip_mem,
            ptr::null(),
            0,
            &mut stats_mem,
            ptr::null_mut(),
            mem_center.as_mut_ptr(),
            ptr::null_mut(),
            &mut mem_act_len,
        );
        assert!(rc_mem == EMPQP_ERR_OUT_OF_MEMORY || rc_mem == EMPQP_ERR_SOLVE_FAILED);
        assert_eq!(stats_mem.lipschitz_worst_region_idx, u64::MAX);
        if stats_mem.lipschitz_max_spectral_norm > 0.0 {
            assert!(
                mem_center
                    .iter()
                    .all(|v| v.is_finite() && v.abs() <= 1.5 + 1e-9),
                "expected finite in-domain retained witness, got {mem_center:?}"
            );
        } else {
            assert!(mem_center.iter().all(|v| v.is_nan()));
            assert_eq!(mem_act_len, 0);
        }

        // domain_decomp LIPSCHITZ with finite witness retained even if worst_region_idx == u64::MAX.
        let mut cfg_lip_dd = cfg_lip;
        cfg_lip_dd.decomp_budget = 1;
        cfg_lip_dd.threads = 2;
        let mut stats_dd = EmpqpSolveStatsEx::default();
        let mut dd_center = [f64::NAN; 2];
        let mut dd_act_len = 0usize;
        assert_eq!(
            empqp_solve_offline_ex(
                prob_plain,
                &cfg_lip_dd,
                ptr::null(),
                0,
                &mut stats_dd,
                ptr::null_mut(),
                dd_center.as_mut_ptr(),
                ptr::null_mut(),
                &mut dd_act_len,
            ),
            EMPQP_OK
        );
        assert!(stats_dd.n_regions >= 1);
        assert!(dd_center.iter().all(|v| v.is_finite()));

        empqp_solution_free(sol_full);
        empqp_problem_free(prob_mapped);
        empqp_problem_free(prob_plain);
    }
}

#[test]
fn test_v11_solve_stream_callbacks() {
    struct StreamAcc {
        count: u64,
        stop_after: u64,
        fail_at: u64,
        saw_null_fz: bool,
        saw_nonnull_fz: bool,
        trigger_reentrant_err: bool,
    }

    unsafe extern "C" fn stream_cb(
        view: *const EmpqpRegionCallbackView,
        user_data: *mut c_void,
    ) -> i32 {
        let v = unsafe { &*view };
        let acc = unsafe { &mut *(user_data as *mut StreamAcc) };
        acc.count += 1;
        assert_eq!(v._pad, 0);
        assert!(!v.cheb_center_orig.is_null());
        if v.f_z.is_null() {
            acc.saw_null_fz = true;
        } else {
            acc.saw_nonnull_fz = true;
        }
        if acc.trigger_reentrant_err {
            let mut dummy = 0usize;
            let rc = unsafe {
                empqp_problem_dims(
                    ptr::null(),
                    &mut dummy,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            assert_eq!(rc, EMPQP_ERR_NULL);
        }
        if acc.fail_at > 0 && acc.count >= acc.fail_at {
            return -7;
        }
        if acc.stop_after > 0 && acc.count >= acc.stop_after {
            return 1;
        }
        0
    }

    unsafe {
        let prob = build_test_problem(false);

        // NULL callback rejected.
        assert_eq!(
            empqp_solve_stream(prob, ptr::null(), None, ptr::null_mut(), ptr::null_mut()),
            EMPQP_ERR_NULL
        );

        // Full stream with primal laws (+ re-entrant FFI error inside callback must NOT leak
        // into empqp_last_error() once empqp_solve_stream returns EMPQP_OK).
        let mut acc = StreamAcc {
            count: 0,
            stop_after: 0,
            fail_at: 0,
            saw_null_fz: false,
            saw_nonnull_fz: false,
            trigger_reentrant_err: true,
        };
        let mut stats = EmpqpSolveStatsEx::default();
        assert_eq!(
            empqp_solve_stream(
                prob,
                ptr::null(),
                Some(stream_cb),
                (&mut acc as *mut StreamAcc).cast::<c_void>(),
                &mut stats,
            ),
            EMPQP_OK
        );
        assert_eq!(last_err_string(), "");
        assert!(acc.count >= 5);
        assert_eq!(stats.n_regions, acc.count);
        assert_eq!(stats.solve_status, EMPQP_SOLVE_STATUS_SOLVED);
        assert!(acc.saw_nonnull_fz && !acc.saw_null_fz);

        // Stream with compute_primal_laws = 0.
        let mut cfg_np = empqp_solve_config_ex_default();
        cfg_np.compute_primal_laws = 0;
        let mut acc_np = StreamAcc {
            count: 0,
            stop_after: 0,
            fail_at: 0,
            saw_null_fz: false,
            saw_nonnull_fz: false,
            trigger_reentrant_err: false,
        };
        assert_eq!(
            empqp_solve_stream(
                prob,
                &cfg_np,
                Some(stream_cb),
                (&mut acc_np as *mut StreamAcc).cast::<c_void>(),
                &mut stats,
            ),
            EMPQP_OK
        );
        assert_eq!(acc_np.count, acc.count);
        assert!(acc_np.saw_null_fz && !acc_np.saw_nonnull_fz);

        // Clean early stop (callback returns > 0 => EMPQP_OK + "stopped by callback").
        let mut acc_stop = StreamAcc {
            count: 0,
            stop_after: 2,
            fail_at: 0,
            saw_null_fz: false,
            saw_nonnull_fz: false,
            trigger_reentrant_err: true,
        };
        assert_eq!(
            empqp_solve_stream(
                prob,
                ptr::null(),
                Some(stream_cb),
                (&mut acc_stop as *mut StreamAcc).cast::<c_void>(),
                &mut stats,
            ),
            EMPQP_OK
        );
        assert_eq!(last_err_string(), "");
        assert_eq!(acc_stop.count, 2);
        assert_eq!(stats.n_regions, 2);
        assert_eq!(stats.solve_status, EMPQP_SOLVE_STATUS_REGION_LIMIT);
        let reason = CStr::from_ptr(stats.status_reason.as_ptr())
            .to_str()
            .unwrap();
        assert_eq!(reason, "stopped by callback");

        // Error abort (callback returns < 0 => EMPQP_ERR_SOLVE_FAILED).
        let mut acc_err = StreamAcc {
            count: 0,
            stop_after: 0,
            fail_at: 2,
            saw_null_fz: false,
            saw_nonnull_fz: false,
            trigger_reentrant_err: false,
        };
        assert_eq!(
            empqp_solve_stream(
                prob,
                ptr::null(),
                Some(stream_cb),
                (&mut acc_err as *mut StreamAcc).cast::<c_void>(),
                &mut stats,
            ),
            EMPQP_ERR_SOLVE_FAILED
        );
        assert_eq!(stats.solve_status, EMPQP_SOLVE_STATUS_NUMERICAL_ERROR);
        let err_reason = CStr::from_ptr(stats.status_reason.as_ptr())
            .to_str()
            .unwrap();
        assert!(err_reason.contains("-7"));

        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_solution_geometry_and_bulk_copy_parity() {
    unsafe {
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );

        let mut nr = 0u64;
        let (mut n, mut m, mut p, mut ny, mut nh) = (0, 0, 0, 0, 0u64);
        assert_eq!(empqp_solution_num_regions(sol, &mut nr), EMPQP_OK);
        assert_eq!(
            empqp_solution_dims(sol, &mut n, &mut m, &mut p, &mut ny, &mut nh),
            EMPQP_OK
        );
        assert!(nr >= 5 && nh > 0);

        let mut tc = [0.0f64; 2];
        let mut ts = [0.0f64; 2];
        let mut rmin = 0.0f64;
        assert_eq!(
            empqp_solution_domain_normalization(sol, tc.as_mut_ptr(), ts.as_mut_ptr(), &mut rmin),
            EMPQP_OK
        );
        assert_eq!(tc, [0.0, 0.0]);
        assert_eq!(ts, [1.5, 1.5]);
        assert!((rmin - 1e-7).abs() < 1e-15);

        let mut offsets = vec![0u64; (nr as usize) + 1];
        let mut a_all = vec![0.0f64; (nh as usize) * p];
        let mut b_all = vec![0.0f64; nh as usize];
        let mut c_all = vec![0.0f64; (nr as usize) * p];
        let mut r_all = vec![0.0f64; nr as usize];
        let mut fl_all = vec![0u32; nr as usize];
        assert_eq!(
            empqp_solution_copy_all_geometry_f64(
                sol,
                offsets.as_mut_ptr(),
                a_all.as_mut_ptr(),
                b_all.as_mut_ptr(),
                c_all.as_mut_ptr(),
                r_all.as_mut_ptr(),
                fl_all.as_mut_ptr(),
            ),
            EMPQP_OK
        );

        // Compare bulk copy bit-for-bit against per-region direct readers.
        for r in 0..nr {
            let ru = r as usize;
            let mut nf = 0usize;
            assert_eq!(
                empqp_solution_get_region_halfspaces_f64(
                    sol,
                    r,
                    &mut nf,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                EMPQP_OK
            );
            let h0 = offsets[ru] as usize;
            let h1 = offsets[ru + 1] as usize;
            assert_eq!(nf, h1 - h0);
            let mut a_r = vec![0.0f64; nf * p];
            let mut b_r = vec![0.0f64; nf];
            assert_eq!(
                empqp_solution_get_region_halfspaces_f64(
                    sol,
                    r,
                    &mut nf,
                    a_r.as_mut_ptr(),
                    b_r.as_mut_ptr()
                ),
                EMPQP_OK
            );
            assert_eq!(a_r, &a_all[h0 * p..h1 * p]);
            assert_eq!(b_r, &b_all[h0..h1]);

            let mut c_r = [0.0f64; 2];
            let mut rad_r = 0.0f64;
            assert_eq!(
                empqp_solution_get_region_cheb_ball_f64(sol, r, c_r.as_mut_ptr(), &mut rad_r),
                EMPQP_OK
            );
            assert_eq!(c_r, &c_all[ru * p..(ru + 1) * p]);
            assert_eq!(rad_r, r_all[ru]);

            let mut fl_r = 999u32;
            assert_eq!(empqp_solution_get_region_flags(sol, r, &mut fl_r), EMPQP_OK);
            assert_eq!(fl_r, fl_all[ru]);

            let mut na = 0usize;
            assert_eq!(
                empqp_solution_get_region_active_set(sol, r, &mut na, ptr::null_mut()),
                EMPQP_OK
            );
            let mut act_r = vec![0u32; na];
            assert_eq!(
                empqp_solution_get_region_active_set(sol, r, &mut na, act_r.as_mut_ptr()),
                EMPQP_OK
            );
            assert!(act_r.iter().all(|&idx| (idx as usize) < m));
        }

        // Overlap and OOB defenses.
        assert_eq!(
            empqp_solution_get_region_flags(sol, nr, fl_all.as_mut_ptr()),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_solution_copy_all_geometry_f64(
                sol,
                offsets.as_mut_ptr(),
                a_all.as_mut_ptr(),
                a_all.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_verify_ex_utf8_truncation_and_fair_audit() {
    // Direct UTF-8 character boundary truncation check on multibyte Chinese text.
    let mut small_buf = [0xAAu8; 6]; // max 5 content bytes + NUL
    let msg = "错误ABC"; // "错" (3B) + "误" (3B) + "ABC" (3B) = 9B
    let full_len = crate::error::write_utf8_cstr_truncated(&mut small_buf, msg);
    assert_eq!(full_len, 9);
    // Must cut cleanly at 3 bytes ("错") + NUL, never splitting "误" across bytes 3..5!
    let cstr = unsafe { CStr::from_ptr(small_buf.as_ptr().cast::<c_char>()) };
    assert_eq!(cstr.to_str().unwrap(), "错");

    unsafe {
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );

        // 1. verify_solution_ex pass path.
        let mut rep = EmpqpVerifyReport {
            structural_errors: 0,
            kkt_failures: 0,
            interior_failures: 0,
            hrep_mismatches: 0,
            overlap_errors: 0,
            true_gaps: 0,
            unresolved_gaps: 0,
            max_kkt_err: 0.0,
            elapsed_secs: 0.0,
            passed: 0,
            status: -1,
        };
        let mut buf = [0x55 as c_char; 64];
        let mut rlen = 999usize;
        assert_eq!(
            empqp_verify_solution_ex(
                prob,
                sol,
                2,
                10.0,
                &mut rep,
                buf.as_mut_ptr(),
                64,
                &mut rlen
            ),
            EMPQP_OK
        );
        assert_eq!(rep.passed, 1);
        assert_eq!(rlen, 0);
        assert_eq!(buf[0], 0);

        // Invalid timeout_s & NULL buffer with nonzero cap.
        assert_eq!(
            empqp_verify_solution_ex(
                prob,
                sol,
                1,
                -1.0,
                &mut rep,
                ptr::null_mut(),
                0,
                ptr::null_mut()
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert_eq!(
            empqp_verify_solution_ex(
                prob,
                sol,
                1,
                0.0,
                &mut rep,
                ptr::null_mut(),
                16,
                ptr::null_mut()
            ),
            EMPQP_ERR_NULL
        );

        // 2. Corrupt solution -> fail_reasons populated & cleanly truncated on small buffer.
        let mut bad_inner = (*sol).inner.clone();
        bad_inner.g_z[0] += 10.0;
        let bad_sol = Box::into_raw(Box::new(EmpqpSolution { inner: bad_inner }));
        let mut tiny_buf = [0x7F as c_char; 12];
        let mut full_reason_len = 0usize;
        assert_eq!(
            empqp_verify_solution_ex(
                prob,
                bad_sol,
                1,
                0.0,
                &mut rep,
                tiny_buf.as_mut_ptr(),
                tiny_buf.len(),
                &mut full_reason_len,
            ),
            EMPQP_OK
        );
        assert_eq!(rep.passed, 0);
        assert!(full_reason_len > 11);
        let trunc_s = CStr::from_ptr(tiny_buf.as_ptr()).to_str().unwrap();
        assert!(trunc_s.len() <= 11 && !trunc_s.is_empty());

        // 3. Fair audit: explicit self-audit PASS + Tier-B, NULL ext self-audits emp_sol
        //    (matching CLI `empqp-cli fair-audit prob sol`), coarse ext FAIL, and no-laws error.
        let mut fa = EmpqpFairAuditReport::default();
        assert_eq!(empqp_fair_audit(prob, sol, sol, 1, &mut fa), EMPQP_OK);
        assert_eq!(fa.strict_status, EMPQP_AUDIT_PASS);
        assert_eq!(fa.relaxed_status, EMPQP_AUDIT_PASS);
        assert_eq!(fa.missed_total, 0);
        assert_eq!(fa.has_tier_b, 1);
        assert_eq!(fa.is_strictly_convex, 1);
        assert!(fa.n_distinct_laws_gt_1e6 >= 1);

        let mut fa_none = EmpqpFairAuditReport::default();
        assert_eq!(
            empqp_fair_audit(prob, sol, ptr::null(), 1, &mut fa_none),
            EMPQP_OK
        );
        assert_eq!(fa_none.strict_status, EMPQP_AUDIT_PASS);
        assert_eq!(fa_none.relaxed_status, EMPQP_AUDIT_PASS);
        assert_eq!(fa_none.n_ext, fa.n_ext);
        assert_eq!(fa_none.n_emp_ge_1e7, fa.n_emp_ge_1e7);
        assert_eq!(fa_none.n_evaluated, fa.n_evaluated);
        assert_eq!(fa_none.missed_total, 0);
        assert_eq!(fa_none.has_tier_b, 1);
        assert_eq!(fa_none.is_strictly_convex, 1);
        assert_eq!(fa_none.n_distinct_laws_gt_1e6, fa.n_distinct_laws_gt_1e6);

        // Solution without primal laws (compute_primal_laws = 0) rejected on NULL self-audit too.
        let mut cfg_no_laws = empqp_solve_config_ex_default();
        cfg_no_laws.compute_primal_laws = 0;
        let mut sol_no_laws: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline_ex(
                prob,
                &cfg_no_laws,
                ptr::null(),
                0,
                ptr::null_mut(),
                &mut sol_no_laws,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        let mut fa_nolaw = EmpqpFairAuditReport::default();
        assert_eq!(
            empqp_fair_audit(prob, sol_no_laws, ptr::null(), 0, &mut fa_nolaw),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("primal laws"));
        assert_eq!(
            empqp_fair_audit(prob, sol_no_laws, sol, 0, &mut fa_nolaw),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("emp_sol") && last_err_string().contains("primal laws"));
        assert_eq!(
            empqp_fair_audit(prob, sol, sol_no_laws, 0, &mut fa_nolaw),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(
            last_err_string().contains("ext_sol_opt") && last_err_string().contains("primal laws")
        );
        empqp_solution_free(sol_no_laws);

        let mut fa_bad = EmpqpFairAuditReport::default();
        assert_eq!(
            empqp_fair_audit(prob, sol, bad_sol, 0, &mut fa_bad),
            EMPQP_OK
        );
        assert_eq!(fa_bad.strict_status, EMPQP_AUDIT_FAIL);
        assert!(fa_bad.missed_total > 0);
        assert_eq!(fa_bad.has_tier_b, 0);

        // 4. Fair audit on non-strictly-convex pure mpLP with compute_tier_b=1 gracefully skips Tier-B.
        let c_lp = [-1.0, -2.0];
        let a_lp = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
        let b_lp = [1.0, 0.0, 1.0, 0.0];
        let a_eq_lp = [1.0, 1.0];
        let b_eq_lp = [0.0];
        let s_eq_lp = [1.0];
        let lb_lp = [0.1];
        let ub_lp = [1.9];
        let mut p_lp: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                2,
                4,
                1,
                ptr::null(),
                c_lp.as_ptr(),
                ptr::null(),
                a_lp.as_ptr(),
                b_lp.as_ptr(),
                ptr::null(),
                1,
                a_eq_lp.as_ptr(),
                b_eq_lp.as_ptr(),
                s_eq_lp.as_ptr(),
                lb_lp.as_ptr(),
                ub_lp.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut p_lp,
            ),
            EMPQP_OK
        );
        let mut s_lp: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(p_lp, &cfg, ptr::null_mut(), &mut s_lp),
            EMPQP_OK
        );
        let mut fa_lp = EmpqpFairAuditReport::default();
        assert_eq!(empqp_fair_audit(p_lp, s_lp, s_lp, 1, &mut fa_lp), EMPQP_OK);
        assert_eq!(fa_lp.strict_status, EMPQP_AUDIT_PASS);
        assert_eq!(fa_lp.has_tier_b, 0);
        assert_eq!(fa_lp.is_strictly_convex, 0);

        // 5. Fair audit rejects (n, p) dimension mismatches on emp_sol and ext_sol_opt.
        //    Here prob/sol have (n=2, p=2) while p_lp/s_lp have (n=2, p=1).
        let mut fa_dim = EmpqpFairAuditReport::default();
        assert_eq!(
            empqp_fair_audit(prob, s_lp, ptr::null(), 0, &mut fa_dim),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("emp_sol dims"));
        assert_eq!(
            empqp_fair_audit(prob, s_lp, sol, 0, &mut fa_dim),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("emp_sol dims"));
        assert_eq!(
            empqp_fair_audit(prob, sol, s_lp, 0, &mut fa_dim),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("ext_sol_opt dims"));

        // Also check n mismatch (n=3 != prob.n=2).
        let mut wrong_n_inner = (*sol).inner.clone();
        wrong_n_inner.n = 3;
        let wrong_n_sol = Box::into_raw(Box::new(EmpqpSolution {
            inner: wrong_n_inner,
        }));
        assert_eq!(
            empqp_fair_audit(prob, wrong_n_sol, ptr::null(), 0, &mut fa_dim),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("emp_sol dims"));
        assert_eq!(
            empqp_fair_audit(prob, sol, wrong_n_sol, 0, &mut fa_dim),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(last_err_string().contains("ext_sol_opt dims"));
        empqp_solution_free(wrong_n_sol);

        empqp_solution_free(s_lp);
        empqp_problem_free(p_lp);

        empqp_solution_free(bad_sol);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_evaluator_ex_memory_report_and_wcet_bounds() {
    unsafe {
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );
        let mut nr = 0u64;
        assert_eq!(empqp_solution_num_regions(sol, &mut nr), EMPQP_OK);

        // Reject invalid index_mode and non-finite tol.
        let mut bad_eval: *mut EmpqpEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_evaluator_new_ex(
                sol,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                99,
                0.0,
                1,
                &mut bad_eval,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(bad_eval.is_null());
        assert_eq!(
            empqp_evaluator_new_ex(
                sol,
                prob,
                EMPQP_FALLBACK_ONLINE,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                EMPQP_INDEX_PARETO_SLIM,
                f64::NAN,
                1,
                &mut bad_eval,
            ),
            EMPQP_ERR_INVALID_ARG
        );

        let th = [0.3, -0.2];
        let mut z_ref = [0.0f64; 2];
        for (i, &mode) in [
            EMPQP_INDEX_PARETO_SLIM,
            EMPQP_INDEX_MAX_SPEED,
            EMPQP_INDEX_TONDEL_OHDD,
            EMPQP_INDEX_ULTRA_SLIM,
        ]
        .iter()
        .enumerate()
        {
            let mut ev: *mut EmpqpEvaluator = ptr::null_mut();
            assert_eq!(
                empqp_evaluator_new_ex(
                    sol,
                    prob,
                    EMPQP_FALLBACK_ONLINE,
                    EMPQP_PRECISION_ADAPTIVE_EFT_106,
                    mode,
                    -1.0, // <= 0.0 => default 1e-7
                    2,
                    &mut ev,
                ),
                EMPQP_OK,
                "evaluator_new_ex failed for mode {mode}: {}",
                last_err_string()
            );
            let mut mem = EmpqpEvaluatorMemoryReport::default();
            let mut wcet = EmpqpEvaluatorWcetBounds::default();
            assert_eq!(empqp_evaluator_memory_report(ev, &mut mem), EMPQP_OK);
            assert_eq!(empqp_evaluator_wcet_bounds(ev, &mut wcet), EMPQP_OK);
            assert!(mem.total_bytes > 0);
            assert_eq!(wcet.index_mode, mode);
            assert_eq!(wcet._pad, 0);
            assert_eq!(wcet.n_regions, nr);
            assert_eq!((wcet.n, wcet.m, wcet.p), (2, 5, 2));

            let mut z = [0.0f64; 2];
            let mut st = -1i32;
            assert_eq!(
                empqp_evaluator_eval_single_f64(
                    ev,
                    th.as_ptr(),
                    z.as_mut_ptr(),
                    ptr::null_mut(),
                    &mut st
                ),
                EMPQP_OK
            );
            assert_eq!(st, EMPQP_EVAL_HIT_EXPLICIT);
            if i == 0 {
                z_ref = z;
            } else {
                for k in 0..2 {
                    assert!((z[k] - z_ref[k]).abs() < 1e-11);
                }
            }
            empqp_evaluator_free(ev);
        }

        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_cert_tree_end_to_end() {
    unsafe {
        empqp_cert_tree_free(ptr::null_mut());
        let prob = build_test_problem(false);

        let mut cfg = empqp_cert_tree_config_default();
        cfg.target_max_iters = 6;
        cfg.max_depth = 12;
        cfg.max_leaves = 2048;
        cfg.n_threads = 1;

        // Invalid reserved_flags, target_max_iters, and max_depth bounds rejected.
        let mut bad_cfg = cfg;
        bad_cfg.reserved_flags = 1;
        let mut tree: *mut EmpqpCertTree = 0x10usize as *mut EmpqpCertTree;
        assert_eq!(
            empqp_cert_tree_new(prob, &bad_cfg, &mut tree),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(tree.is_null());

        for &bad_iters in &[10_001u32, u32::MAX] {
            let mut c_hi = cfg;
            c_hi.target_max_iters = bad_iters;
            tree = 0x10usize as *mut EmpqpCertTree;
            assert_eq!(
                empqp_cert_tree_new(prob, &c_hi, &mut tree),
                EMPQP_ERR_INVALID_ARG
            );
            assert!(tree.is_null());
            assert!(last_err_string().contains("target_max_iters"));
        }
        for &bad_depth in &[65u32, u32::MAX] {
            let mut c_hi = cfg;
            c_hi.max_depth = bad_depth;
            tree = 0x10usize as *mut EmpqpCertTree;
            assert_eq!(
                empqp_cert_tree_new(prob, &c_hi, &mut tree),
                EMPQP_ERR_INVALID_ARG
            );
            assert!(tree.is_null());
            assert!(last_err_string().contains("max_depth"));
        }

        assert_eq!(
            empqp_cert_tree_new(prob, &cfg, &mut tree),
            EMPQP_OK,
            "cert_tree_new failed: {}",
            last_err_string()
        );
        assert!(!tree.is_null());

        let (mut n, mut m, mut p) = (0, 0, 0);
        assert_eq!(empqp_cert_tree_dims(tree, &mut n, &mut m, &mut p), EMPQP_OK);
        assert_eq!((n, m, p), (2, 5, 2));

        let mut rep = EmpqpCertTreeReport::default();
        assert_eq!(empqp_cert_tree_report(tree, &mut rep), EMPQP_OK);
        assert_eq!(rep.all_certified, 1);
        assert!(rep.total_leaves >= 1 && rep.certified_leaves == rep.total_leaves);
        assert!(rep.memory_bytes > 0);

        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

        // Single query + parity with OnlineSolver.
        let th = [0.4, -0.5];
        let mut z_ct = [0.0f64; 2];
        let mut z_on = [0.0f64; 2];
        let mut ok = 0i32;
        let mut qstats = EmpqpCertQueryStats::default();
        assert_eq!(
            empqp_cert_tree_eval_single_f64(
                tree,
                th.as_ptr(),
                z_ct.as_mut_ptr(),
                &mut ok,
                &mut qstats
            ),
            EMPQP_OK
        );
        assert_eq!(ok, 1);
        assert_eq!(qstats.ok, 1);
        assert_eq!(qstats.used_fallback, 0);
        assert!(qstats.kkt_res <= 1e-9);
        assert_eq!(
            empqp_online_solver_solve_f64(
                online,
                th.as_ptr(),
                z_on.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            EMPQP_OK
        );
        for k in 0..2 {
            assert!((z_ct[k] - z_on[k]).abs() < 1e-9);
        }

        // Batch eval (including n_batch=0 and parallel threads=2).
        let mut zero_sum = EmpqpCertBatchSummary::default();
        assert_eq!(
            empqp_cert_tree_eval_batch_f64(tree, ptr::null(), 0, 2, ptr::null_mut(), &mut zero_sum),
            EMPQP_OK
        );
        assert_eq!(zero_sum.n_queries, 0);

        let mut thetas = Vec::new();
        for ix in 0..10 {
            for iy in 0..10 {
                let t0 = -1.2 + 2.4 * (ix as f64) / 9.0;
                let t1 = -1.2 + 2.4 * (iy as f64) / 9.0;
                if t0 + t1 <= 2.1 {
                    thetas.push(t0);
                    thetas.push(t1);
                }
            }
        }
        let nb = thetas.len() / 2;
        let mut zb = vec![0.0f64; nb * 2];
        let mut bsum = EmpqpCertBatchSummary::default();
        assert_eq!(
            empqp_cert_tree_eval_batch_f64(
                tree,
                thetas.as_ptr(),
                nb,
                2,
                zb.as_mut_ptr(),
                &mut bsum
            ),
            EMPQP_OK
        );
        assert_eq!(bsum.n_queries, nb as u64);
        assert_eq!(bsum.n_ok, nb as u64);
        assert_eq!(bsum.budget_violations, 0);
        assert!(bsum.max_kkt_res <= 1e-9);

        // NaN and overlap guards.
        let bad_th = [f64::NAN, 0.0];
        assert_eq!(
            empqp_cert_tree_eval_single_f64(
                tree,
                bad_th.as_ptr(),
                z_ct.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            EMPQP_ERR_INVALID_ARG
        );
        let mut shared = [0.0f64; 2];
        assert_eq!(
            empqp_cert_tree_eval_single_f64(
                tree,
                shared.as_ptr(),
                shared.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            EMPQP_ERR_INVALID_ARG
        );

        empqp_online_solver_free(online);
        empqp_cert_tree_free(tree);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_hybrid_evaluator_and_online_batch() {
    unsafe {
        empqp_hybrid_free(ptr::null_mut());
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );

        // Test all 4 TopKRanking modes + invalid ranking rejected.
        let mut bad_hyb: *mut EmpqpHybridEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_hybrid_new(
                sol,
                prob,
                2,
                99,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut bad_hyb
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(bad_hyb.is_null());

        for &rk in &[
            EMPQP_TOPK_CROSS_EXACT,
            EMPQP_TOPK_CROSS_ZERO_LP,
            EMPQP_TOPK_EXACT_CHEB,
            EMPQP_TOPK_STORED_RADIUS,
        ] {
            let mut h: *mut EmpqpHybridEvaluator = ptr::null_mut();
            assert_eq!(
                empqp_hybrid_new(sol, prob, 3, rk, EMPQP_PRECISION_ADAPTIVE_EFT_106, &mut h),
                EMPQP_OK,
                "hybrid_new failed for ranking {rk}: {}",
                last_err_string()
            );
            let (mut n, mut m, mut p, mut tk) = (0, 0, 0, 0);
            assert_eq!(
                empqp_hybrid_dims(h, &mut n, &mut m, &mut p, &mut tk),
                EMPQP_OK
            );
            assert_eq!((n, m, p, tk), (2, 5, 2, 3));
            let mut mr = EmpqpHybridMemoryReport::default();
            assert_eq!(empqp_hybrid_memory_report(h, &mut mr), EMPQP_OK);
            assert_eq!(mr.top_k_regions, 3);
            assert!(mr.total_table_bytes > 0);
            empqp_hybrid_free(h);
        }

        let mut hybrid: *mut EmpqpHybridEvaluator = ptr::null_mut();
        assert_eq!(
            empqp_hybrid_new(
                sol,
                prob,
                3,
                EMPQP_TOPK_CROSS_EXACT,
                EMPQP_PRECISION_ADAPTIVE_EFT_106,
                &mut hybrid,
            ),
            EMPQP_OK
        );
        let mut online: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(prob, &mut online), EMPQP_OK);

        // Single query (in-domain + out-of-domain).
        let th_in = [0.2, -0.1];
        let mut z_h = [0.0f64; 2];
        let (mut path, mut st, mut rid, mut iters) = (-1i32, -1i32, 0u32, 0u32);
        let (mut obj, mut kkt) = (0.0f64, 0.0f64);
        assert_eq!(
            empqp_hybrid_eval_single_f64(
                hybrid,
                th_in.as_ptr(),
                z_h.as_mut_ptr(),
                &mut path,
                &mut st,
                &mut rid,
                &mut iters,
                &mut obj,
                &mut kkt,
            ),
            EMPQP_OK
        );
        assert!(
            path == EMPQP_HYBRID_EXPLICIT_HIT
                || path == EMPQP_HYBRID_WARM_START
                || path == EMPQP_HYBRID_COLD_FALLBACK
        );

        let th_ood = [5.0, 5.0];
        assert_eq!(
            empqp_hybrid_eval_single_f64(
                hybrid,
                th_ood.as_ptr(),
                z_h.as_mut_ptr(),
                &mut path,
                &mut st,
                &mut rid,
                &mut iters,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert_eq!(path, EMPQP_HYBRID_OUT_OF_DOMAIN);
        assert_eq!(st, EMPQP_EVAL_OUT_OF_DOMAIN);
        assert_eq!(rid, EMPQP_REGION_NONE);

        // Build smooth trajectory inside domain for hybrid batch, hybrid trajectory, and online batch.
        let n_steps = 160usize;
        let mut traj = Vec::with_capacity(n_steps * 2);
        for s in 0..n_steps {
            let t = (s as f64) / ((n_steps - 1) as f64);
            traj.push(-1.3 + 2.4 * t);
            traj.push(0.9 - 2.1 * t + 0.2 * (t * 6.0).sin());
        }

        let mut zh_b1 = vec![0.0f64; n_steps * 2];
        let mut ph_b1 = vec![-1i32; n_steps];
        let mut sh_b1 = vec![-1i32; n_steps];
        let mut rh_b1 = vec![0u32; n_steps];
        let mut ih_b1 = vec![0u32; n_steps];
        assert_eq!(
            empqp_hybrid_eval_batch_f64(
                hybrid,
                traj.as_ptr(),
                n_steps,
                1,
                zh_b1.as_mut_ptr(),
                ph_b1.as_mut_ptr(),
                sh_b1.as_mut_ptr(),
                rh_b1.as_mut_ptr(),
                ih_b1.as_mut_ptr(),
            ),
            EMPQP_OK
        );

        let mut zh_b2 = vec![0.0f64; n_steps * 2];
        let mut ph_b2 = vec![-1i32; n_steps];
        assert_eq!(
            empqp_hybrid_eval_batch_f64(
                hybrid,
                traj.as_ptr(),
                n_steps,
                2,
                zh_b2.as_mut_ptr(),
                ph_b2.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );
        assert_eq!(zh_b1, zh_b2);
        assert_eq!(ph_b1, ph_b2);

        let mut zh_tr = vec![0.0f64; n_steps * 2];
        let mut ph_tr = vec![-1i32; n_steps];
        assert_eq!(
            empqp_hybrid_eval_trajectory_f64(
                hybrid,
                traj.as_ptr(),
                n_steps,
                zh_tr.as_mut_ptr(),
                ph_tr.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_OK
        );

        // OnlineSolver single-pass parallel batch with obj, status, kkt, iters, F_z, active_mask!
        let mut zo_1 = vec![0.0f64; n_steps * 2];
        let mut obj_1 = vec![0.0f64; n_steps];
        let mut st_1 = vec![-1i32; n_steps];
        let mut kkt_1 = vec![0.0f64; n_steps];
        let mut it_1 = vec![0u32; n_steps];
        let mut fz_1 = vec![0.0f64; n_steps * 4];
        let mut mask_1 = vec![0u8; n_steps * 5];
        assert_eq!(
            empqp_online_solver_solve_batch_f64(
                online,
                traj.as_ptr(),
                n_steps,
                1,
                zo_1.as_mut_ptr(),
                obj_1.as_mut_ptr(),
                st_1.as_mut_ptr(),
                kkt_1.as_mut_ptr(),
                it_1.as_mut_ptr(),
                fz_1.as_mut_ptr(),
                mask_1.as_mut_ptr(),
            ),
            EMPQP_OK
        );

        let mut zo_2 = vec![0.0f64; n_steps * 2];
        let mut fz_2 = vec![0.0f64; n_steps * 4];
        let mut mask_2 = vec![0u8; n_steps * 5];
        assert_eq!(
            empqp_online_solver_solve_batch_f64(
                online,
                traj.as_ptr(),
                n_steps,
                2,
                zo_2.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                fz_2.as_mut_ptr(),
                mask_2.as_mut_ptr(),
            ),
            EMPQP_OK
        );
        assert_eq!(zo_1, zo_2);
        assert_eq!(fz_1, fz_2);
        assert_eq!(mask_1, mask_2);

        for q in 0..n_steps {
            assert_eq!(st_1[q], EMPQP_ONLINE_OPTIMAL);
            assert!(kkt_1[q] <= 1e-9);
            assert!(obj_1[q].is_finite());
            for i in 0..2 {
                assert!((zh_b1[2 * q + i] - zo_1[2 * q + i]).abs() < 1e-9);
                assert!((zh_tr[2 * q + i] - zo_1[2 * q + i]).abs() < 1e-9);
            }
            assert!(mask_1[q * 5..(q + 1) * 5].iter().all(|&b| b == 0 || b == 1));
        }

        // Verify online batch active_mask matches OnlineSolver::solve_at and F_z matches FD.
        let mut saw_active = false;
        let eps = 1e-6;
        for q in (0..n_steps).step_by(8) {
            let th = [traj[2 * q], traj[2 * q + 1]];
            let ref_sol = (*online).inner.solve_at(&th);
            let mut exp_mask = [0u8; 5];
            for &idx in &ref_sol.active_set {
                exp_mask[idx] = 1;
                saw_active = true;
            }
            assert_eq!(&mask_1[q * 5..(q + 1) * 5], &exp_mask);

            // Check central FD Jacobian if active set stays constant in +/- eps neighborhood.
            let mut same_act = true;
            let mut fd = [0.0f64; 4];
            for j in 0..2 {
                let mut tp = th;
                let mut tm = th;
                tp[j] += eps;
                tm[j] -= eps;
                let sp = (*online).inner.solve_at(&tp);
                let sm = (*online).inner.solve_at(&tm);
                if sp.active_set != ref_sol.active_set || sm.active_set != ref_sol.active_set {
                    same_act = false;
                    break;
                }
                for i in 0..2 {
                    fd[i * 2 + j] = (sp.z[i] - sm.z[i]) / (2.0 * eps);
                }
            }
            if same_act {
                for k in 0..4 {
                    assert!(
                        (fz_1[q * 4 + k] - fd[k]).abs() < 1e-7,
                        "online batch F_z mismatch at q={q}, k={k}: got {}, fd {}",
                        fz_1[q * 4 + k],
                        fd[k]
                    );
                }
            }
        }
        assert!(saw_active, "expected active constraints along trajectory");

        // Overlap rejection on online_solver_solve_batch_f64.
        assert_eq!(
            empqp_online_solver_solve_batch_f64(
                online,
                zo_1.as_ptr(),
                2,
                1,
                zo_1.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            EMPQP_ERR_INVALID_ARG
        );

        // Mixed Optimal -> Infeasible -> Optimal batch must strictly zero z_out, fz_jacobian,
        // and active_mask on the Infeasible slot without leaking workspace state from prior Optimal.
        let h_m = [1.0f64];
        let c_m = [0.0f64];
        let f_m = [-1.0f64];
        // Constraints: -z <= 0 (z >= 0) and z <= theta => infeasible whenever theta < 0.
        let a_m = [-1.0f64, 1.0];
        let b_m = [0.0f64, 0.0];
        let s_m = [0.0f64, 1.0];
        let lb_m = [-2.0f64];
        let ub_m = [2.0f64];
        let mut p_mix: *mut EmpqpProblem = ptr::null_mut();
        assert_eq!(
            empqp_problem_new_dense_f64(
                1,
                2,
                1,
                h_m.as_ptr(),
                c_m.as_ptr(),
                f_m.as_ptr(),
                a_m.as_ptr(),
                b_m.as_ptr(),
                s_m.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                lb_m.as_ptr(),
                ub_m.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut p_mix,
            ),
            EMPQP_OK
        );
        let mut on_mix: *mut EmpqpOnlineSolver = ptr::null_mut();
        assert_eq!(empqp_online_solver_new(p_mix, &mut on_mix), EMPQP_OK);
        let th_mix = [1.0f64, -1.0, 0.5];
        let mut z_mix = [99.0f64; 3];
        let mut st_mix = [-1i32; 3];
        let mut fz_mix = [88.0f64; 3];
        let mut mask_mix = [7u8; 6];
        assert_eq!(
            empqp_online_solver_solve_batch_f64(
                on_mix,
                th_mix.as_ptr(),
                3,
                1,
                z_mix.as_mut_ptr(),
                ptr::null_mut(),
                st_mix.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                fz_mix.as_mut_ptr(),
                mask_mix.as_mut_ptr(),
            ),
            EMPQP_OK
        );
        assert_eq!(st_mix[0], EMPQP_ONLINE_OPTIMAL);
        assert!((z_mix[0] - 1.0).abs() < 1e-12);
        assert_eq!(st_mix[1], EMPQP_ONLINE_INFEASIBLE);
        assert_eq!(z_mix[1], 0.0);
        assert_eq!(fz_mix[1], 0.0);
        assert_eq!(&mask_mix[2..4], &[0, 0]);
        assert_eq!(st_mix[2], EMPQP_ONLINE_OPTIMAL);
        assert!((z_mix[2] - 0.5).abs() < 1e-12);

        // Single-query infeasible solve also strictly zeros z_out.
        let mut z_inf = [42.0f64];
        let mut st_inf = -1i32;
        assert_eq!(
            empqp_online_solver_solve_f64(
                on_mix,
                (&th_mix[1]) as *const f64,
                z_inf.as_mut_ptr(),
                ptr::null_mut(),
                &mut st_inf,
            ),
            EMPQP_OK
        );
        assert_eq!(st_inf, EMPQP_ONLINE_INFEASIBLE);
        assert_eq!(z_inf[0], 0.0);

        empqp_online_solver_free(on_mix);
        empqp_problem_free(p_mix);

        empqp_online_solver_free(online);
        empqp_hybrid_free(hybrid);
        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}

#[test]
fn test_v11_codegen_ex_fast_bst_clip_storage_single_header() {
    unsafe {
        let prob = build_test_problem(false);
        let cfg = empqp_solve_config_default();
        let mut sol: *mut EmpqpSolution = ptr::null_mut();
        assert_eq!(
            empqp_solve_offline(prob, &cfg, ptr::null_mut(), &mut sol),
            EMPQP_OK
        );

        // 1. v1.0 default stays BVH (0), while v1.0 function also accepts FAST_BST (2).
        let v10_def = empqp_codegen_options_default();
        assert_eq!(v10_def.index_mode, EMPQP_CODEGEN_INDEX_BVH);
        let mut v10_fb = v10_def;
        v10_fb.index_mode = EMPQP_CODEGEN_INDEX_FAST_BST;
        let mut cg: *mut EmpqpCodegenOutput = ptr::null_mut();
        assert_eq!(
            empqp_solution_codegen_c99(
                sol,
                CString::new("v10_fastbst").unwrap().as_ptr(),
                &v10_fb,
                ptr::null(),
                0,
                &mut cg,
            ),
            EMPQP_OK,
            "v1.0 FastBst failed: {}",
            last_err_string()
        );
        let mut w10 = EmpqpCodegenWcet::default();
        assert_eq!(empqp_codegen_output_wcet(cg, &mut w10), EMPQP_OK);
        assert_eq!(w10.index_mode, EMPQP_CODEGEN_INDEX_FAST_BST);
        empqp_codegen_output_free(cg);
        cg = ptr::null_mut();

        // 2. v1.1 defaults check.
        let ex_def = empqp_codegen_options_ex_default();
        assert_eq!(ex_def.index_mode, EMPQP_CODEGEN_INDEX_FAST_BST);
        assert_eq!(ex_def.boundary_policy, EMPQP_CODEGEN_BOUNDARY_AUTO);
        assert_eq!(ex_def.storage_scalar, EMPQP_CODEGEN_STORAGE_SAME);
        assert_eq!(ex_def.inline_node_limit, -1);
        assert_eq!(ex_def.law_dedup_tol, -1.0);
        assert_eq!(ex_def.fast_bst_max_nodes, 0);

        // 3. FastBst + F32 storage + ClampDomain + clip with +/-Inf + single_header + write_files parity.
        let mut opts_ex = empqp_codegen_options_ex_default();
        opts_ex.storage_scalar = EMPQP_CODEGEN_STORAGE_F32;
        opts_ex.boundary_policy = EMPQP_CODEGEN_BOUNDARY_CLAMP_DOMAIN;
        opts_ex.clip_prune_saturated = 1;
        opts_ex.single_header = 1;
        let clip_min = [-0.5f64, f64::NEG_INFINITY];
        let clip_max = [f64::INFINITY, 0.5f64];
        let prefix = CString::new("v11_fast_ctrl").unwrap();
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                sol,
                prefix.as_ptr(),
                &opts_ex,
                ptr::null(),
                0,
                clip_min.as_ptr(),
                clip_max.as_ptr(),
                &mut cg,
            ),
            EMPQP_OK,
            "codegen_c99_ex failed: {}",
            last_err_string()
        );
        let mut wex = EmpqpCodegenWcetEx::default();
        assert_eq!(empqp_codegen_output_wcet_ex(cg, &mut wex), EMPQP_OK);
        assert_eq!(wex.index_mode, EMPQP_CODEGEN_INDEX_FAST_BST);
        assert_eq!(wex._pad, 0);
        assert!(wex.fast_bst_n_unique_laws >= 1);
        assert_eq!(wex.fast_bst_is_inlined, 1);

        let mut h_ptr: *const c_char = ptr::null();
        let mut c_ptr: *const c_char = ptr::null();
        assert_eq!(
            empqp_codegen_output_header(cg, &mut h_ptr, ptr::null_mut()),
            EMPQP_OK
        );
        assert_eq!(
            empqp_codegen_output_source(cg, &mut c_ptr, ptr::null_mut()),
            EMPQP_OK
        );
        let h_str = CStr::from_ptr(h_ptr).to_str().unwrap();
        let c_str = CStr::from_ptr(c_ptr).to_str().unwrap();
        assert!(h_str.contains("V11_FAST_CTRL_IMPLEMENTATION"));
        assert!(c_str.contains("#define V11_FAST_CTRL_IMPLEMENTATION"));

        // Verify write_files matches empqp_codegen_c::write_c99_files under single_header.
        let dir_ffi = std::env::temp_dir().join(format!("empqp_v11_cg_ffi_{}", std::process::id()));
        let dir_ref = std::env::temp_dir().join(format!("empqp_v11_cg_ref_{}", std::process::id()));
        let dir_ffi_c = CString::new(dir_ffi.to_str().unwrap()).unwrap();
        assert_eq!(
            empqp_codegen_output_write_files(cg, dir_ffi_c.as_ptr()),
            EMPQP_OK
        );
        let ref_opts = empqp_codegen_c::CodegenOptions::default()
            .with_prefix("v11_fast_ctrl")
            .with_index_mode(empqp_codegen_c::CodegenIndexMode::FastBst)
            .with_storage_scalar(empqp_codegen_c::ScalarType::F32)
            .with_boundary_policy(empqp_codegen_c::CodegenBoundaryPolicy::ClampDomain)
            .with_output_clip(clip_min.to_vec(), clip_max.to_vec())
            .with_clip_prune_saturated(true)
            .with_single_header(true);
        empqp_codegen_c::write_c99_files(&(*sol).inner, &ref_opts, &dir_ref).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir_ffi.join("v11_fast_ctrl.h")).unwrap(),
            std::fs::read_to_string(dir_ref.join("v11_fast_ctrl.h")).unwrap()
        );
        assert_eq!(
            std::fs::read_to_string(dir_ffi.join("v11_fast_ctrl.c")).unwrap(),
            std::fs::read_to_string(dir_ref.join("v11_fast_ctrl.c")).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir_ffi);
        let _ = std::fs::remove_dir_all(&dir_ref);
        empqp_codegen_output_free(cg);
        cg = ptr::null_mut();

        // 4. inline_node_limit = 0 forces table-driven loop (fast_bst_is_inlined == 0).
        let mut opts_tbl = empqp_codegen_options_ex_default();
        opts_tbl.inline_node_limit = 0;
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                sol,
                CString::new("v11_tbl_ctrl").unwrap().as_ptr(),
                &opts_tbl,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut cg,
            ),
            EMPQP_OK
        );
        assert_eq!(empqp_codegen_output_wcet_ex(cg, &mut wex), EMPQP_OK);
        assert_eq!(wex.fast_bst_is_inlined, 0);
        empqp_codegen_output_free(cg);
        cg = ptr::null_mut();

        // 5. Validation errors: NaN clip, inverted clip, FastBst+Strict, inline_node_limit < -1.
        let bad_nan = [f64::NAN, 0.0];
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                sol,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                bad_nan.as_ptr(),
                ptr::null(),
                &mut cg,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(cg.is_null());

        let inv_min = [1.0, 0.0];
        let inv_max = [-1.0, 1.0];
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                sol,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                inv_min.as_ptr(),
                inv_max.as_ptr(),
                &mut cg,
            ),
            EMPQP_ERR_INVALID_ARG
        );

        let mut bad_strict = empqp_codegen_options_ex_default();
        bad_strict.boundary_policy = EMPQP_CODEGEN_BOUNDARY_STRICT;
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                sol,
                ptr::null(),
                &bad_strict,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut cg,
            ),
            EMPQP_ERR_INVALID_ARG
        );

        let mut bad_inl = empqp_codegen_options_ex_default();
        bad_inl.inline_node_limit = -2;
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                sol,
                ptr::null(),
                &bad_inl,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut cg,
            ),
            EMPQP_ERR_INVALID_ARG
        );

        // Non-null misaligned sol must still clear *out_codegen = NULL in both v1.0 and v1.1.
        let bad_sol_ptr = ptr::without_provenance::<EmpqpSolution>(3);
        cg = ptr::without_provenance_mut::<EmpqpCodegenOutput>(0x10);
        assert_eq!(
            empqp_solution_codegen_c99(
                bad_sol_ptr,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                &mut cg
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(cg.is_null());
        cg = 0x10usize as *mut EmpqpCodegenOutput;
        assert_eq!(
            empqp_solution_codegen_c99_ex(
                bad_sol_ptr,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut cg,
            ),
            EMPQP_ERR_INVALID_ARG
        );
        assert!(cg.is_null());

        empqp_solution_free(sol);
        empqp_problem_free(prob);
    }
}
