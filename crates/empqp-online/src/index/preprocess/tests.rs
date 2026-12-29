//! Unit and adversarial regression tests for shared preprocessing, Schur KKT verification,
//! Banach conditioning certificates, and BF16 offline LDLT pre-certification.

use empqp_core::cpu::CpuTier;
use empqp_core::eft::{eft_affine_eval, eft_dot_value};
use empqp_core::linalg::verify_kkt_orig;
use empqp_core::types::{ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveStatus};

use crate::index::simd_index;

use super::lu_banach::{
    banach_certify_ldlt_bounds, invert_sym_pd, solve_linear_pivoted_ir, SmallPivotedLu,
};
use super::{
    degen_cone_lp_max_iters, matrix_inf_norm, CompactActiveSets, PreprocessedPartition,
    QueryKktCache, SchurQpCore,
};

#[test]
fn test_kkt_rhs_cancellation_sound_higham() {
    // Counterexample 1: catastrophic cancellation in b_th*th must NEVER cause a false accept!
    // n=1, m=1, p=3, b=[0], b_th=[1e10, 1e-6, -1e10], th=[1,1,1], x=[1.9073486e-6].
    // Exact b = 1e-6, while 53-bit f64 b_val = 1.9073486328125e-6 (~1.9073486e-6).
    let raw = MpqpRaw {
        n: 1,
        m: 1,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![1.0],
        b: vec![0.0],
        b_th: vec![1.0e10, 1.0e-6, -1.0e10],
        thmin: vec![0.0, 0.0, 0.0],
        thmax: vec![2.0, 2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore");
    let th = [1.0, 1.0, 1.0];
    let x_bad = [1.9073486e-6];
    let mut cache = QueryKktCache::default();
    let (kr_no_act, _) = qp.verify_kkt_fast_then_eft_ex(&th, &x_bad, &[], &[], &mut cache);
    let ref_kr = verify_kkt_orig(&raw, &th, &x_bad, &[0.0]);
    assert!(
        kr_no_act > 5.0e-7,
        "cancelling RHS must NOT falsely accept x={x_bad:?} (got kr={kr_no_act:e})"
    );
    assert!(
        (kr_no_act - ref_kr.max_scaled).abs() <= 1e-14,
        "must match exact EFT verify_kkt_orig: got {kr_no_act:e} vs {:e}",
        ref_kr.max_scaled
    );

    // Also check active-equality residual `lin_eq_err` returns exact EFT (not 53-bit ~0)!
    let (kr_act, lin_act) = qp.verify_kkt_fast_then_eft_ex(&th, &x_bad, &[0], &[0.0], &mut cache);
    assert!(
        kr_act > 5.0e-7 && lin_act > 5.0e-7,
        "active eq residual must use EFT e_act_eq/s_pe (got kr={kr_act:e}, lin={lin_act:e})"
    );

    // Counterexample 2: cancelling RHS must NOT falsely early-reject a genuinely feasible x!
    // ulp(1e13) = 2^-9 = 0.001953125, so 1e13 + 0.0009 - 1e13 rounds to 0.0 in f64 while exact is 0.0009.
    let raw_feas = MpqpRaw {
        n: 1,
        m: 1,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![-0.0009],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![1.0],
        b: vec![0.0],
        b_th: vec![1.0e13, 0.0009, -1.0e13],
        thmin: vec![0.0, 0.0, 0.0],
        thmax: vec![2.0, 2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_feas = SchurQpCore::try_from_raw(&raw_feas).expect("SchurQpCore feas");
    let mut cache2 = QueryKktCache::default();
    let (kr_ok, _) = qp_feas.verify_kkt_fast_then_eft_ex(&th, &[0.0009], &[], &[], &mut cache2);
    assert!(
        kr_ok <= 1e-12,
        "cancelling RHS must NOT falsely early-reject feasible x (got kr={kr_ok:e})"
    );

    // Counterexample 3: Step-4 `slack_safe` skip must NOT skip a violated non-active row whose
    // 53-bit residual looks deeply negative due to cancelling b_th!
    // ulp(1e14) = 0.015625 => 1e14 + 0.008 - 1e14 rounds UP to 0.015625 in f64 (exact = 0.008).
    // At x = 0.012: exact resid = +0.004 (VIOLATED!), while 53-bit resid = -0.003625 < -1e-4*(s_p + xnorm).
    let raw_slack = MpqpRaw {
        n: 1,
        m: 2,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![-0.012],
        f_th: vec![0.0, 0.0, 0.0],
        a: vec![1.0, 1.0],
        b: vec![0.012, 0.0],
        b_th: vec![
            1.0e10, 0.0,
            -1.0e10, // row 0: active with large b_abs so fast accept escalates to Step 4
            1.0e14, 0.008,
            -1.0e14, // row 1: non-active, violated by +0.004 in exact arithmetic!
        ],
        thmin: vec![0.0, 0.0, 0.0],
        thmax: vec![2.0, 2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_slack = SchurQpCore::try_from_raw(&raw_slack).expect("SchurQpCore slack");
    let mut cache3 = QueryKktCache::default();
    let (kr_viol, _) =
        qp_slack.verify_kkt_fast_then_eft_ex(&th, &[0.012], &[0], &[0.0], &mut cache3);
    assert!(
        kr_viol > 3.0e-3,
        "Step-4 slack_safe must NOT skip cancelling violated row (got kr={kr_viol:e})"
    );
}

#[test]
fn test_ill_cond_vertex_and_saddle_no_false_reject() {
    // Ill-conditioned vertex & general saddle regression case:
    // A_W = [[1, 1], [1, 1 + 1e-6]], H = 100 * I.
    // With cancelling b_th on row 1, the unrefined 53-bit solve produces a huge negative multiplier
    // (min_lam ~ -1e3) despite tiny backward residual (< 1e-12)!
    // Exact b = [2.0, 2.0 + 1e-6 + 1e-11] => exact x* = [1.0 - 1e-5, 1.0 + 1e-5].
    // Choose f = -(H x* + A_W^T [1.0, 1.0]) so exact lam* = [1.0, 1.0] > 0 is strictly optimal!
    let eps = 1.0e-6;
    let x_star = [1.0 - 1.0e-5, 1.0 + 1.0e-5];
    let lam_star = [1.0, 1.0];
    let f0 = -(100.0 * x_star[0] + 1.0 * lam_star[0] + 1.0 * lam_star[1]);
    let f1 = -(100.0 * x_star[1] + 1.0 * lam_star[0] + (1.0 + eps) * lam_star[1]);
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![100.0, 0.0, 0.0, 100.0],
        f: vec![f0, f1],
        f_th: vec![0.0; 6],
        a: vec![1.0, 1.0, 1.0, 1.0 + eps],
        b: vec![2.0, 2.0 + eps],
        b_th: vec![1.0e6, 0.0, -1.0e6, 1.0e6, 1.0e-11, -1.0e6],
        thmin: vec![0.0, 0.0, 0.0],
        thmax: vec![2.0, 2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore ill-cond vertex");
    let th = [1.0, 1.0, 1.0];
    let act = [0u32, 1u32];

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        // 1. fast_saddle_verify_vertex_cached MUST NOT return false `Some(false)`!
        let mut cache = QueryKktCache::default();
        let mut z = [0.0f64; 2];
        let v_ans = qp.fast_saddle_verify_vertex_cached(
            &th, &act, &mut z, None, None, None, 0, &mut cache, tier,
        );
        assert_ne!(
            v_ans,
            Some(false),
            "ill-conditioned A_W must NEVER return Some(false) on tier={tier:?}"
        );

        // 2. fast_saddle_verify_general_cached MUST NOT pre-IR reject on ill-cond K!
        cache.reset();
        z = [0.0; 2];
        let g_ok = qp.fast_saddle_verify_general_cached(
            &th, &act, &mut z, None, None, None, 0, &mut cache, tier,
        );
        assert!(
            g_ok,
            "fast_saddle_verify_general_cached must certify ill-cond K on tier={tier:?}"
        );
        let kr = verify_kkt_orig(&raw, &th, &z, &lam_star);
        assert!(
            kr.max_scaled <= 1e-9,
            "certified z KKT must be <= 1e-9 (got {:e})",
            kr.max_scaled
        );

        // 3. Full fast_saddle_verify_cached end-to-end MUST succeed!
        cache.reset();
        z = [0.0; 2];
        assert!(
            qp.fast_saddle_verify_cached(&th, &act, &mut z, None, None, None, 0, &mut cache, tier)
        );
        assert!((z[0] - x_star[0]).abs() <= 1e-9 && (z[1] - x_star[1]).abs() <= 1e-9);
    }
}

#[test]
fn test_schur_ill_cond_escalates_unconditionally() {
    // well_conditioned_ru == true, Schur M_{WW} cond_ratio ~ 4e-8 in [1e-10, 1e-6).
    // Make row 0 and row 1 nearly parallel (delta = 2e-4) with a 3rd active-boundary-adjacent
    // constraint, and verify verify_active_set_candidate_cached escalates to saddle instead of
    // trusting ill-conditioned LDLT + 1e-5-tolerance schur_primal_screen_f64.
    let delta = 2.0e-4;
    // Exact active set [0, 1] with x* = [1.0, 0.0], lam* = [1.0, 1.0]:
    // A_0 = [1, 0], b_0 = 1.0; A_1 = [1, delta], b_1 = 1.0; A_2 = [0, -1], b_2 = 0.0 (just tight at x*!)
    // M = A H^{-1} A^T with H = I => M_00 = 1, M_01 = 1, M_11 = 1 + delta^2 => d_1 = 4e-8 => cond_ratio = 4e-8!
    let f0 = -(1.0 + 1.0 + 1.0); // -(x0 + lam0 + lam1) = -3.0
    let f1 = -(0.0 + delta * 1.0); // -(x1 + delta*lam1) = -delta
    let raw = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![f0, f1],
        f_th: vec![0.0; 4],
        a: vec![1.0, 0.0, 1.0, delta, 0.0, -1.0],
        b: vec![1.0, 1.0, 0.0],
        b_th: vec![0.0; 6],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore moderate-cond");
    assert!(qp.well_conditioned_ru);
    let th = [0.0, 0.0];
    let act = [0u32, 1u32];
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);

    // Perturb ru[1] by -5e-9 (simulating 53-bit parametric ru error on ill-conditioned Schur).
    // Because cond_ratio = 4e-8, this perturbs LDLT lam_1 by +0.125 -> M_{2,1}*dlam_1 = -2.5e-5 < -1e-5,
    // tripping schur_primal_screen_f64 == 0 on tight constraint 2 (`-x1 <= 0`), yet exact saddle
    // proves x* is strictly feasible!
    let mut ru_pert = ru.clone();
    ru_pert[1] -= 5.0e-9;
    let mut lam_chk = [0.0f64; 2];
    let mut cache = QueryKktCache::default();
    let (_, _, cond_ratio) = qp
        .solve_ldlt_f64_cached(&act, &ru_pert, &mut lam_chk, &mut cache)
        .expect("ldlt ok");
    assert!(
        (1e-10..1e-6).contains(&cond_ratio),
        "expected cond_ratio in [1e-10, 1e-6), got {cond_ratio:e}"
    );
    // Confirm schur_primal_screen_f64 returns 0 on the perturbed ill-conditioned LDLT multipliers!
    let p_st = simd_index::schur_primal_screen_f64(
        &ru_pert,
        &qp.m_mat,
        qp.m_pad,
        &act,
        &lam_chk,
        0.0,
        0.0,
        &qp.a_row_l1,
        CpuTier::Scalar,
    );
    assert_eq!(
        p_st, 0,
        "perturbed ill-cond LDLT must trip schur_primal_screen_f64 == 0 to exercise escalation"
    );

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        cache.reset();
        let mut z = [0.0f64; 2];
        let ok = qp.verify_active_set_candidate_cached(
            &th, &ru_pert, None, &act, &mut z, false, None, None, None, 0, tier, &mut cache,
        );
        assert!(
            ok,
            "cond_ratio < 1e-6 must escalate unconditionally to saddle on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-10 && z[1].abs() <= 1e-10);
    }
}

#[test]
fn test_scaled_identity_cancellation_no_false_reject() {
    // Case 1: A_W = 1e-8 * I_2 has dimensionless cond = 1.0, yet ||A_W^{-1}||_inf = 1e8.
    // Cancelling b_th[1] = [1e6, 6e-11, -1e6] perturbs 53-bit b_val[1] by ~5.6e-11, causing
    // x_hat[1] ~ 1.00564 (violating row 2: x[1] <= 1.0 by ~5.6e-3). A dimensionless `u_cond`
    // bound would miss this perturbation; the exact Higham inv_inf_norm_ub() bound
    // recognizes dx_ub ~ 0.53 and certifies exact x* = [1, 1].
    let raw = MpqpRaw {
        n: 2,
        m: 3,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-2.0, -2.0],
        f_th: vec![0.0; 6],
        a: vec![1e-8, 0.0, 0.0, 1e-8, 0.0, 1.0],
        b: vec![1e-8, 1e-8 - 6e-11, 1.0],
        b_th: vec![0.0, 0.0, 0.0, 1e6, 6e-11, -1e6, 0.0, 0.0, 0.0],
        thmin: vec![0.0, 0.0, 0.0],
        thmax: vec![2.0, 2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore scaled-identity");
    let th = [1.0, 1.0, 1.0];
    let act = [0u32, 1u32];

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        // 1. Vertex verifier MUST NOT falsely reject (must certify x* = [1, 1] or fall through).
        let mut cache = QueryKktCache::default();
        let mut z = [0.0f64; 2];
        let v_ans = qp.fast_saddle_verify_vertex_cached(
            &th, &act, &mut z, None, None, None, 0, &mut cache, tier,
        );
        assert_ne!(
            v_ans,
            Some(false),
            "scaled 1e-8*I_2 + cancelling RHS must NEVER return Some(false) on tier={tier:?}"
        );

        // 2. General cached verifier (where unscaled LU fails at -1e-16 < 1e-15!) must rescue & certify!
        cache.reset();
        z = [0.0; 2];
        assert!(
            qp.fast_saddle_verify_general_cached(
                &th, &act, &mut z, None, None, None, 0, &mut cache, tier
            ),
            "scaled-identity: fast_saddle_verify_general_cached must certify x*=[1,1] on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-12 && (z[1] - 1.0).abs() <= 1e-12);

        // 3. Full fast_saddle_verify_cached end-to-end MUST certify x* = [1, 1]!
        cache.reset();
        z = [0.0; 2];
        assert!(
            qp.fast_saddle_verify_cached(&th, &act, &mut z, None, None, None, 0, &mut cache, tier),
            "scaled-identity: fast_saddle_verify_cached must certify x*=[1,1] on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-12 && (z[1] - 1.0).abs() <= 1e-12);
    }

    // 4. Uncached fast_saddle_verify_general MUST also certify x* = [1, 1]!
    let mut z_unc = [0.0f64; 2];
    assert!(
        qp.fast_saddle_verify_general(&th, &act, &mut z_unc, None, None, None, 0),
        "scaled-identity: uncached fast_saddle_verify_general must certify x*=[1,1]"
    );
    assert!((z_unc[0] - 1.0).abs() <= 1e-12 && (z_unc[1] - 1.0).abs() <= 1e-12);
}

#[test]
fn test_upper_tri_higham_inv_norm_ub() {
    // Case 2: n=4 upper-triangular U with U_{ii} = 2^-9, U_{i,i+1} = -1.
    // Diagonal ratio alone gives u_min/u_max = 2^-9 > 1e-3, while
    // exact Higham M-matrix inv_inf_norm_ub() proves ||U^{-1}||_inf >= 6.8e10.
    let d_val = 2.0_f64.powi(-9);
    let a_u = vec![
        d_val, -1.0, 0.0, 0.0, // row 0
        0.0, d_val, -1.0, 0.0, // row 1
        0.0, 0.0, d_val, -1.0, // row 2
        0.0, 0.0, 0.0, d_val, // row 3
    ];
    let lu = SmallPivotedLu::<24, 576>::factor(&a_u, 4, 1e-15).expect("LU factor U");
    let inv_ub = lu.inv_inf_norm_ub();
    assert!(
        inv_ub >= 6.8e10,
        "upper-tri U: expected Higham inv_inf_norm_ub >= 6.8e10, got {inv_ub:e}"
    );
    let cond_ub = inv_ub * matrix_inf_norm(&a_u, 4);
    assert!(
        cond_ub > 1e4,
        "upper-tri U: cond_ub must reject vertex_well_cond (got {cond_ub:e})"
    );

    // Build exact QP with A_W = U, H = I_4, x* = [1, 1, 1, 1], lam* = [1, 1, 1, 1],
    // and cancelling b_th on row 3 so 53-bit solve has massive spurious error!
    let f = vec![-(1.0 + d_val), -d_val, -d_val, -d_val];
    let b = vec![d_val - 1.0, d_val - 1.0, d_val - 1.0, d_val - 1e-12];
    let b_th = vec![
        0.0, 0.0, 0.0, // row 0
        0.0, 0.0, 0.0, // row 1
        0.0, 0.0, 0.0, // row 2
        1e5, 1e-12, -1e5, // row 3: exact sum = 1e-12, 53-bit f64 sum = 0.0!
    ];
    let raw = MpqpRaw {
        n: 4,
        m: 4,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        f,
        f_th: vec![0.0; 12],
        a: a_u,
        b,
        b_th,
        thmin: vec![0.0; 3],
        thmax: vec![2.0; 3],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore upper-tri U");
    let th = [1.0, 1.0, 1.0];
    let act = [0u32, 1u32, 2u32, 3u32];

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache = QueryKktCache::default();
        let mut z = [0.0f64; 4];
        let v_ans = qp.fast_saddle_verify_vertex_cached(
            &th, &act, &mut z, None, None, None, 0, &mut cache, tier,
        );
        assert_eq!(
            v_ans,
            Some(true),
            "upper-tri U must NOT falsely reject and must certify via vertex EFT-IR on tier={tier:?}"
        );
        for j in 0..4 {
            assert!(
                (z[j] - 1.0).abs() <= 1e-10,
                "upper-tri U: expected z[{j}]=1.0, got {}",
                z[j]
            );
        }
        cache.reset();
        z = [0.0; 4];
        assert!(
            qp.fast_saddle_verify_cached(&th, &act, &mut z, None, None, None, 0, &mut cache, tier)
        );
    }
}

#[test]
fn test_nan_ir_and_row_scaled_saddle_rescue() {
    // refine_eft_ir & refine_t_eft_ir MUST return false on NaN / Inf RHS (never break
    // early with max_r == 0.0 due to Rust 0.0f64.max(NaN) == 0.0)!
    let id2 = [1.0, 0.0, 0.0, 1.0];
    let lu = SmallPivotedLu::<24, 576>::factor(&id2, 2, 1e-15).expect("LU I_2");
    let mut x = [1.0, 1.0];
    assert!(
        !lu.refine_eft_ir(&id2, &[f64::NAN, 1.0], &mut x, 2),
        "refine_eft_ir must return false on NaN RHS"
    );
    x = [1.0, 1.0];
    assert!(
        !lu.refine_t_eft_ir(&id2, &[1.0, f64::NAN], &mut x, 2),
        "refine_t_eft_ir must return false on NaN RHS"
    );
    x = [1.0, 1.0];
    assert!(
        !lu.refine_eft_ir(&id2, &[f64::INFINITY, 1.0], &mut x, 2),
        "refine_eft_ir must return false on Inf RHS"
    );
    x = [1.0, 1.0];
    assert!(
        !lu.refine_t_eft_ir(&id2, &[1.0, f64::NEG_INFINITY], &mut x, 2),
        "refine_t_eft_ir must return false on -Inf RHS"
    );

    // Badly row-scaled saddle (1e16 and 1e-16 rows) causes unscaled pivoted_lu_factor_f64
    // to fail (pivot -1e-48 < 1e-15), yet RowEquilibratedKktSolver MUST rescue and certify x* = [1, 1]!
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1e16, 0.0, 0.0, 1.0],
        f: vec![-2e16, -2.0],
        f_th: vec![0.0, 0.0],
        a: vec![1e-16, 0.0, 0.0, 1e-16],
        b: vec![1e-16, 1e-16],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore row-scaled saddle");
    let th = [0.5];
    let act = [0u32, 1u32];

    // Prove unscaled pivoted LU genuinely fails on this saddle matrix (exercising the rescue path!).
    let mut kmat = [0.0f64; 16];
    qp.fill_saddle_kkt(&[0usize, 1usize], &mut kmat);
    let mut piv = [0usize, 1, 2, 3];
    assert!(
        !simd_index::pivoted_lu_factor_f64(&mut kmat, &mut piv, 4, 1e-15, CpuTier::Scalar),
        "row-scaled setup: unscaled LU must fail on 1e16/1e-16 saddle so rescue path is exercised"
    );

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache = QueryKktCache::default();
        let mut z = [0.0f64; 2];
        assert!(
            qp.fast_saddle_verify_general_cached(
                &th, &act, &mut z, None, None, None, 0, &mut cache, tier
            ),
            "fast_saddle_verify_general_cached must rescue 1e16/1e-16 saddle on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-12 && (z[1] - 1.0).abs() <= 1e-12);
    }
    let mut z_unc = [0.0f64; 2];
    assert!(
        qp.fast_saddle_verify_general(&th, &act, &mut z_unc, None, None, None, 0),
        "uncached fast_saddle_verify_general must rescue 1e16/1e-16 saddle"
    );
    assert!((z_unc[0] - 1.0).abs() <= 1e-12 && (z_unc[1] - 1.0).abs() <= 1e-12);
}

#[test]
fn test_eq_multiplier_comp_err_ub_no_false_reject() {
    // Huge equality multiplier case: n=2, m=2, p=3, n_eq=1, eq=[0], act=[1], H=I_2, A=1e-5*I_2,
    // f=[-1e11, -2.0], b=[1e-5 - 5e-11, 1e-5], b_th=[1e6, 5e-11, -1e6, 0, 0, 0], th=[1, 1, 1].
    // Exact solution: x* = [1, 1], lam_eq* ~ 1e16, lam_ineq* = 1e5 >= 0.
    // Because equality row 0 has cancelling b_th and |lam_eq*| >> |lam_ineq*|, 53-bit KKT
    // complementarity residual is dominated by |lam_eq * resid_0|; comp_err_ub MUST use
    // max_lam_all over ALL 0..n / 0..ka multipliers (including equalities) so the fast path
    // does NOT falsely return Some(false) and certifies exact x* = [1, 1]!
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 3,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-1e11, -2.0],
        f_th: vec![0.0; 6],
        a: vec![1e-5, 0.0, 0.0, 1e-5],
        b: vec![1e-5 - 5e-11, 1e-5],
        b_th: vec![1e6, 5e-11, -1e6, 0.0, 0.0, 0.0],
        thmin: vec![0.0, 0.0, 0.0],
        thmax: vec![2.0, 2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore huge-eq-mul");
    let th = [1.0, 1.0, 1.0];
    let act = [1u32];

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        // 1. fast_saddle_verify_vertex_cached MUST NOT falsely return Some(false).
        let mut cache = QueryKktCache::default();
        let mut z = [0.0f64; 2];
        let v_ans = qp.fast_saddle_verify_vertex_cached(
            &th, &act, &mut z, None, None, None, 0, &mut cache, tier,
        );
        assert_ne!(
            v_ans,
            Some(false),
            "n_eq=1 with huge equality multiplier must NEVER return Some(false) on tier={tier:?}"
        );
        if v_ans == Some(true) {
            assert!((z[0] - 1.0).abs() <= 1e-10 && (z[1] - 1.0).abs() <= 1e-10);
        }

        // 2. fast_saddle_verify_general_cached MUST certify x* = [1, 1].
        cache.reset();
        z = [0.0; 2];
        assert!(
            qp.fast_saddle_verify_general_cached(
                &th, &act, &mut z, None, None, None, 0, &mut cache, tier
            ),
            "huge-eq-mul: fast_saddle_verify_general_cached must certify x*=[1,1] on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-10 && (z[1] - 1.0).abs() <= 1e-10);

        // 3. verify_active_set_candidate_cached MUST certify x* = [1, 1].
        let mut ru = vec![0.0f64; qp.m_pad];
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
        cache.reset();
        z = [0.0; 2];
        assert!(
            qp.verify_active_set_candidate_cached(
                &th, &ru, None, &act, &mut z, false, None, None, None, 0, tier, &mut cache,
            ),
            "huge-eq-mul: verify_active_set_candidate_cached must certify x*=[1,1] on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-10 && (z[1] - 1.0).abs() <= 1e-10);
    }

    // 4. Uncached fast_saddle_verify_general MUST also certify x* = [1, 1].
    let mut z_unc = [0.0f64; 2];
    assert!(
        qp.fast_saddle_verify_general(&th, &act, &mut z_unc, None, None, None, 0),
        "huge-eq-mul: uncached fast_saddle_verify_general must certify x*=[1,1]"
    );
    assert!((z_unc[0] - 1.0).abs() <= 1e-10 && (z_unc[1] - 1.0).abs() <= 1e-10);
}

#[test]
fn test_eft_ir_large_row_and_eq_cached_kkt_and_degen_cap() {
    // 1. Deterministic bounded iteration cap for degenerate cone LP.
    assert_eq!(degen_cone_lp_max_iters(1), 64);
    assert_eq!(degen_cone_lp_max_iters(4), 64);
    assert_eq!(degen_cone_lp_max_iters(10), 160);
    assert_eq!(degen_cone_lp_max_iters(64), 512);

    // 2. 3-step EFT-IR must NOT prematurely break at `max_dx <= 1e-13 * max_x`
    //    when a constraint row has huge scale (~2e10).
    //    QP: min 0.5*(z0^2 + z1^2) - 10*z0 - 10*z1
    //        s.t. 2e10 * z0 + 1.0 * z1 <= 2e10 + 1.0 (active, z* ~ [1, 1])
    //             z1 <= 1.0 (active)
    //    With exact b_0 = 2e10 + 1.0, z* = [1.0, 1.0]. Even with an initial perturbation
    //    of 5e-14 (below 1e-13 * |x|), |a_0^T z - b_0| ~ 1e-3, so EFT-IR must continue
    //    until fixed point / full 3 steps.
    let raw_big = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-10.0, -10.0],
        f_th: vec![0.0, 0.0],
        a: vec![2e10, 1.0, 0.0, 1.0],
        b: vec![2e10 + 1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_big = SchurQpCore::try_from_raw(&raw_big).expect("SchurQpCore huge-row");
    let th_big = [0.5];
    let act_big = [0u32, 1u32];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache = QueryKktCache::default();
        let mut z = [0.0f64; 2];
        assert!(
            qp_big.fast_saddle_verify_general_cached(
                &th_big, &act_big, &mut z, None, None, None, 0, &mut cache, tier
            ),
            "huge-row active set must be certified by full EFT-IR on tier={tier:?}"
        );
        assert!((z[0] - 1.0).abs() <= 1e-14 && (z[1] - 1.0).abs() <= 1e-14);
    }
    // Directly test SmallPivotedLu::refine_eft_ir does not exit early at dx = 5e-14.
    let a_mat = [2e10, 1.0, 0.0, 1.0];
    let rhs = [2e10 + 1.0, 1.0];
    let lu = SmallPivotedLu::<24, 576>::factor(&a_mat, 2, 1e-15).unwrap();
    let mut x = [1.0 + 5e-14, 1.0];
    assert!(lu.refine_eft_ir(&a_mat, &rhs, &mut x, 3));
    assert!(
        (x[0] - 1.0).abs() <= 1e-15 && (x[1] - 1.0).abs() <= 1e-15,
        "refine_eft_ir must converge past 1e-13 to machine precision, got {x:?}"
    );

    // 3. `n_eq > 0 && ka <= 64 && m <= 256 && n <= 64` routes through
    //    `verify_kkt_fast_then_eft` (populating `cache.fast_ready == true`) in
    //    `verify_active_set_candidate_cached`.
    let raw_eq = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![-4.0, -4.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 1.0, 1.0, 0.0],
        b: vec![1.0, 0.4],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let mut qp_eq = SchurQpCore::try_from_raw(&raw_eq).expect("SchurQpCore eq-fast-kkt");
    // Force the KKT verification branch inside `verify_active_set_candidate_cached`
    // (skipping the early `p_state == 1` shortcut) while keeping Schur LDLT active.
    qp_eq.well_conditioned_ru = true;
    let th_eq = [0.0];
    let act_eq = [1u32]; // z0 <= 0.4 active + eq z0 + z1 = 1.0 => z* = [0.4, 0.6]
    let mut ru = vec![0.0f64; qp_eq.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp_eq.compute_ru(&th_eq, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);
    // Set ru[1] slightly close to boundary or disable fast shortcut via high `max_lam`:
    // Calling with an infeasible perturbed constraint or checking verify_active_set_candidate_cached
    // with `well_conditioned_ru = true` still exercises fast_kkt when `p_state == 2` (borderline).
    // Make `act_eq` exact and verify the KKT path directly with `verify_kkt_fast_then_eft`:
    let mut cache_eq = QueryKktCache::default();
    let mut z_eq = [0.0f64; 2];
    assert!(qp_eq.verify_active_set_candidate_cached(
        &th_eq,
        &ru,
        None,
        &act_eq,
        &mut z_eq,
        false,
        None,
        None,
        None,
        0,
        CpuTier::Scalar,
        &mut cache_eq,
    ));
    assert!((z_eq[0] - 0.4).abs() <= 1e-12 && (z_eq[1] - 0.6).abs() <= 1e-12);
    // When `k = 0` (`act = []`), `verify_active_set_candidate_cached` always enters the Schur
    // branch; with `well_conditioned_ru == false` it must escalate to `verify_kkt_fast_then_eft`
    // (`n_eq = 1`, `ka = 1`) and certify the equality-constrained optimum.
    qp_eq.well_conditioned_ru = false;
    // Adjust constraint 1 so unconstrained-on-equality `z* = [0.5, 0.5]` is strictly feasible (z0 <= 0.8).
    let mut raw_eq_unact = raw_eq.clone();
    raw_eq_unact.b[1] = 0.8;
    let mut qp_eq_u = SchurQpCore::try_from_raw(&raw_eq_unact).expect("SchurQpCore eq-unact");
    qp_eq_u.well_conditioned_ru = false;
    let mut ru_u = vec![0.0f64; qp_eq_u.m_pad];
    qp_eq_u.compute_ru(&th_eq, &mut ru_u, None, &mut vl, &mut vs, CpuTier::Scalar);
    let mut cache_eq_u = QueryKktCache::default();
    let mut z_eq_u = [0.0f64; 2];
    assert!(qp_eq_u.verify_active_set_candidate_cached(
        &th_eq,
        &ru_u,
        None,
        &[],
        &mut z_eq_u,
        false,
        None,
        None,
        None,
        0,
        CpuTier::Scalar,
        &mut cache_eq_u,
    ));
    assert!(
        cache_eq_u.fast_ready,
        "n_eq > 0 && ka <= 64 && m <= 256 && n <= 64 must route through verify_kkt_fast_then_eft"
    );
    assert!((z_eq_u[0] - 0.5).abs() <= 1e-12 && (z_eq_u[1] - 0.5).abs() <= 1e-12);
}

#[test]
fn test_schur_ldlt_higham_cond_and_no_early_reject() {
    // (a) Ill-conditioned Schur LDL^T case A:
    // n=2, m=2, p=1, H=I_2, A=[[1,0], [-7e7, 1.25]], b=0, B=0, f0=0, F=[-1e-6, -1.2e-4], theta=1.
    // Without Higham M-matrix + max_m_diag, M[1,1]=4.9e15+1.5625 rounds to 4.9e15+2.0 -> s_diag=2.0,
    // which would leave a naive cond_ratio=0.5 and accept z=[0, 2.625e-5] (KKT err ~3.3e-5 >> 1e-9).
    let raw_a = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1e-6, -1.2e-4],
        a: vec![1.0, 0.0, -7e7, 1.25],
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_a = SchurQpCore::try_from_raw(&raw_a).expect("SchurQpCore ldlt-case-a");
    let th = [1.0];
    let act = [0u32, 1u32];
    let mut ru = vec![0.0f64; qp_a.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp_a.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);

    let mut lam_unc = [0.0f64; 2];
    let mut lam_cac = [0.0f64; 2];
    let mut cache = QueryKktCache::default();
    let (_, _, cr_unc) = qp_a
        .solve_ldlt_f64(&act, &ru, &mut lam_unc)
        .expect("solve_ldlt_f64 ok");
    let (_, _, cr_cac) = qp_a
        .solve_ldlt_f64_cached(&act, &ru, &mut lam_cac, &mut cache)
        .expect("solve_ldlt_f64_cached ok");
    assert!(
        cr_unc < 1e-18 && cr_cac < 1e-18,
        "Higham cond_ratio must detect severe ill-conditioning: unc={cr_unc:.3e} cac={cr_cac:.3e}"
    );
    assert_eq!(cr_unc.to_bits(), cr_cac.to_bits());

    let lam_true = [6720.000001f64, 9.6e-5];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z1 = [123.0f64; 2];
        assert!(
            qp_a.verify_active_set_candidate(
                &th, &ru, None, &act, &mut z1, false, None, None, None, 0, tier
            ),
            "ldlt-case-a uncached must certify exact optimum on tier={tier:?}"
        );
        let kr1 = verify_kkt_orig(&raw_a, &th, &z1, &lam_true);
        assert!(
            kr1.max_scaled <= 1e-9 && z1[0].abs() <= 1e-12 && z1[1].abs() <= 1e-12,
            "ldlt-case-a uncached KKT failed: z={z1:?} kr={:.3e}",
            kr1.max_scaled
        );

        cache.reset();
        let mut z2 = [123.0f64; 2];
        assert!(
            qp_a.verify_active_set_candidate_cached(
                &th, &ru, None, &act, &mut z2, false, None, None, None, 0, tier, &mut cache
            ),
            "ldlt-case-a cached must certify exact optimum on tier={tier:?}"
        );
        let kr2 = verify_kkt_orig(&raw_a, &th, &z2, &lam_true);
        assert!(
            kr2.max_scaled <= 1e-9 && z2[0].abs() <= 1e-12 && z2[1].abs() <= 1e-12,
            "ldlt-case-a cached KKT failed: z={z2:?} kr={:.3e}",
            kr2.max_scaled
        );
    }

    // (b) Ill-conditioned Schur LDL^T case B: append feasible constraint z1 <= 0 to case A.
    // Higham cond_ratio detects the corrupted Schur factor (s_2 = -2.625e-5) and upgrades
    // directly to the saddle-point solver to certify the optimal active set [0, 1].
    let mut raw_b = raw_a.clone();
    raw_b.m = 3;
    raw_b.a.extend_from_slice(&[0.0, 1.0]);
    raw_b.b.push(0.0);
    raw_b.b_th.push(0.0);
    let qp_b = SchurQpCore::try_from_raw(&raw_b).expect("SchurQpCore ldlt-case-b");
    let mut ru_b = vec![0.0f64; qp_b.m_pad];
    qp_b.compute_ru(&th, &mut ru_b, None, &mut vl, &mut vs, CpuTier::Scalar);
    let lam_true_b = [6720.000001f64, 9.6e-5, 0.0];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z1 = [123.0f64; 2];
        assert!(
            qp_b.verify_active_set_candidate(
                &th, &ru_b, None, &act, &mut z1, false, None, None, None, 0, tier
            ),
            "ldlt-case-b uncached must NOT falsely reject optimal active set [0,1] on tier={tier:?}"
        );
        let kr1 = verify_kkt_orig(&raw_b, &th, &z1, &lam_true_b);
        assert!(
            kr1.max_scaled <= 1e-9,
            "ldlt-case-b uncached KKT failed: {:.3e}",
            kr1.max_scaled
        );

        let mut cache_b = QueryKktCache::default();
        let mut z2 = [123.0f64; 2];
        assert!(
            qp_b.verify_active_set_candidate_cached(
                &th,
                &ru_b,
                None,
                &act,
                &mut z2,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache_b
            ),
            "ldlt-case-b cached must NOT falsely reject optimal active set [0,1] on tier={tier:?}"
        );
        let kr2 = verify_kkt_orig(&raw_b, &th, &z2, &lam_true_b);
        assert!(
            kr2.max_scaled <= 1e-9,
            "ldlt-case-b cached KKT failed: {:.3e}",
            kr2.max_scaled
        );
    }

    // Also confirm `solve_ldlt_f64` never hard-rejects with `Err(false)` on negative multiplier
    // (matching `solve_ldlt_f64_cached` so ill-conditioned systems always check `cond_ratio` first).
    let ru_neg = [1.0f64, 1.0, 0.0, 0.0];
    let res_unc = qp_a.solve_ldlt_f64(&act, &ru_neg, &mut lam_unc);
    cache.reset();
    let res_cac = qp_a.solve_ldlt_f64_cached(&act, &ru_neg, &mut lam_cac, &mut cache);
    assert!(
        res_unc.is_ok() && res_cac.is_ok(),
        "solve_ldlt_f64 must match solve_ldlt_f64_cached without early Err(false): unc={res_unc:?} cac={res_cac:?}"
    );
    let (mn_u, mx_u, cr_u) = res_unc.unwrap();
    let (mn_c, mx_c, cr_c) = res_cac.unwrap();
    assert_eq!(mn_u.to_bits(), mn_c.to_bits());
    assert_eq!(mx_u.to_bits(), mx_c.to_bits());
    assert_eq!(cr_u.to_bits(), cr_c.to_bits());
    assert!(cr_u < 1e-18);

    // (c) 10D bidiagonal L_{i,i-1} = -10, D = I_10 => M = L * L^T has min_d == max_d == 1.0
    // and max_m_diag == 101, yet ||L^{-1}||_inf ~ 1.11e9 => Higham cond_ratio < 1e-18!
    let n10 = 10usize;
    let mut h10 = vec![0.0f64; n10 * n10];
    let mut a10 = vec![0.0f64; n10 * n10];
    for i in 0..n10 {
        h10[i * n10 + i] = 1.0;
        a10[i * n10 + i] = 1.0;
        if i > 0 {
            a10[i * n10 + (i - 1)] = -10.0;
        }
    }
    let raw_10 = MpqpRaw {
        n: n10,
        m: n10,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h10,
        f: vec![-1.0; n10],
        f_th: vec![0.0; n10],
        a: a10,
        b: vec![0.0; n10],
        b_th: vec![0.0; n10],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_10 = SchurQpCore::try_from_raw(&raw_10).expect("SchurQpCore 10D bidiag");
    let act10: Vec<u32> = (0..n10 as u32).collect();
    let mut ru10 = vec![0.0f64; qp_10.m_pad];
    qp_10.compute_ru(&[0.0], &mut ru10, None, &mut vl, &mut vs, CpuTier::Scalar);
    let mut lam10_u = vec![0.0f64; n10];
    let mut lam10_c = vec![0.0f64; n10];
    let mut cache10 = QueryKktCache::default();
    let (_, _, cr10_u) = qp_10
        .solve_ldlt_f64(&act10, &ru10, &mut lam10_u)
        .expect("10D bidiag ldlt unc");
    let (_, _, cr10_c) = qp_10
        .solve_ldlt_f64_cached(&act10, &ru10, &mut lam10_c, &mut cache10)
        .expect("10D bidiag ldlt cac");
    assert!(
        cr10_u < 1e-18 && cr10_c < 1e-18,
        "10D bidiagonal L_{{i,i-1}}=-10, D=I_10 must be flagged ill-conditioned: unc={cr10_u:.3e} cac={cr10_c:.3e}"
    );
}

#[test]
fn test_ill_cond_k0_me_h_and_bitmask_gating() {
    // Ill-conditioned M_e regression case:
    // n=2, n_eq=2, m=2, k=0, H=I_2, A_eq=[[1e3, 0], [1e3, 1e-4]], b_eq=[0, 1e-2], f=0.
    // Exact solution: z* = [0.0, 100.0], lam_eq = [1e10, -1e6].
    // M_e = [[1e6, 1e6], [1e6, 1e6 + 1e-8]] suffers severe cancellation in f64 Cholesky,
    // so `xe0` has ~1% error (~1e-4 equality residual) even though `max_ru_est == 0`;
    // conditioning checks must mark `!well_conditioned_ru` and run exact KKT verification.
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1e3, 0.0, 1e3, 1e-4],
        b: vec![0.0, 1e-2],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore ill-cond M_e");
    assert!(
        !qp.well_conditioned_ru,
        "ill-conditioned M_e must force well_conditioned_ru == false"
    );
    let th = [0.0];
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);
    assert_eq!(
        vl, [!0u64; 2],
        "compute_ru must disable viol_loose filter when !well_conditioned_ru"
    );
    assert_eq!(
        vs, [0u64; 2],
        "compute_ru must disable viol_strict filter when !well_conditioned_ru"
    );

    let lam_true = [1e6f64, -1e6f64]; // A_eq^T lam = [1e9 - 1e9, -100] = -H z* = [0, -100]
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z1 = [0.0f64; 2];
        assert!(
            qp.verify_active_set_candidate(
                &th,
                &ru,
                None,
                &[],
                &mut z1,
                false,
                None,
                None,
                None,
                0,
                tier
            ),
            "uncached k=0 must upgrade to saddle and certify exact z* on tier={tier:?}"
        );
        let eq_res1 = (1e3 * z1[0])
            .abs()
            .max((1e3 * z1[0] + 1e-4 * z1[1] - 1e-2).abs());
        let kr1 = verify_kkt_orig(&raw, &th, &z1, &lam_true);
        assert!(
            eq_res1 <= 1e-9 && kr1.max_scaled <= 1e-9,
            "uncached k=0 failed: z={z1:?} eq_res={eq_res1:.3e} kr={:.3e}",
            kr1.max_scaled
        );

        let mut cache = QueryKktCache::default();
        let mut z2 = [0.0f64; 2];
        assert!(
            qp.verify_active_set_candidate_cached(
                &th,
                &ru,
                None,
                &[],
                &mut z2,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache
            ),
            "cached k=0 must upgrade to saddle and certify exact z* on tier={tier:?}"
        );
        let eq_res2 = (1e3 * z2[0])
            .abs()
            .max((1e3 * z2[0] + 1e-4 * z2[1] - 1e-2).abs());
        let kr2 = verify_kkt_orig(&raw, &th, &z2, &lam_true);
        assert!(
            eq_res2 <= 1e-9 && kr2.max_scaled <= 1e-9,
            "cached k=0 failed: z={z2:?} eq_res={eq_res2:.3e} kr={:.3e}",
            kr2.max_scaled
        );
    }

    // Also test ill-conditioned H with an inequality constraint so `p_state == 0` under
    // corrupted `xe0` does NOT falsely return false when `!well_conditioned_ru`.
    let mut raw_eq_ineq = raw.clone();
    raw_eq_ineq.m = 3;
    raw_eq_ineq.a.extend_from_slice(&[0.0, 1.0]); // z1 <= 100.0 (tight at exact z* = [0, 100])
    raw_eq_ineq.b.push(100.0);
    raw_eq_ineq.b_th.push(0.0);
    let qp_ei = SchurQpCore::try_from_raw(&raw_eq_ineq).expect("SchurQpCore ill-cond eq+ineq");
    assert!(!qp_ei.well_conditioned_ru);
    let mut ru_ei = vec![0.0f64; qp_ei.m_pad];
    qp_ei.compute_ru(&th, &mut ru_ei, None, &mut vl, &mut vs, CpuTier::Scalar);
    // Even if corrupted `xe0` produces `ru_ei[2] < -1e-5` (making `p_state == 0`), k=0 must
    // upgrade to saddle rather than returning false!
    ru_ei[2] = -1.0;
    let mut z_ei = [0.0f64; 2];
    let mut cache_ei = QueryKktCache::default();
    assert!(
        qp_ei.verify_active_set_candidate_cached(
            &th,
            &ru_ei,
            None,
            &[],
            &mut z_ei,
            false,
            None,
            None,
            None,
            0,
            CpuTier::Scalar,
            &mut cache_ei
        ),
        "p_state == 0 with !well_conditioned_ru must upgrade to saddle and certify"
    );
    assert!((z_ei[0]).abs() <= 1e-9 && (z_ei[1] - 100.0).abs() <= 1e-9);

    // Incremental equality-constrained regression (n_eq > 0, cond(H) = cond(M_e) = 1):
    // Non-dyadic unit equality a_e0 = [1/sqrt(3), sqrt(2/3)], a_e0^T z = 0;
    // nearly-parallel inequality a_1 = 1e5 * a_e0 + 1e-4 * a_e0^perp <= 0.
    // True nullspace norm^2 is 1e-8, whereas H_tilde ULP error contaminates m_mat[1,1] by
    // ~2.2e-6 (223x error!). Must force `well_conditioned_ru == false` AND never bypass KKT!
    let e0x = 1.0f64 / 3.0f64.sqrt();
    let e0y = (2.0f64 / 3.0f64).sqrt();
    let px = -e0y;
    let py = e0x;
    let a1x = 1e5 * e0x + 1e-4 * px;
    let a1y = 1e5 * e0y + 1e-4 * py;
    // Choose f = -1e-4 * a_e0^perp so unconstrained-on-eq solution is z_e = +1e-4 * a_e0^perp,
    // violating a_1^T z <= 0 by 1e-8 (with corrupted m_mat[1,1] ~ 2.2e-6 giving 99.5% error!).
    // Exact optimum with act=[1] is z* = [0, 0] with lam_1 ~ 1.0, lam_0 ~ -1e5 (f64-certifiable).
    let raw_par = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-1e-4 * px, -1e-4 * py],
        f_th: vec![0.0, 0.0],
        a: vec![e0x, e0y, a1x, a1y],
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let qp_par = SchurQpCore::try_from_raw(&raw_par).expect("SchurQpCore n_eq parallel CE");
    assert!(
        !qp_par.well_conditioned_ru,
        "n_eq > 0 with >100x nullspace cancellation in m_mat must force well_conditioned_ru == false"
    );
    let mut ru_par = vec![0.0f64; qp_par.m_pad];
    qp_par.compute_ru(&[0.0], &mut ru_par, None, &mut vl, &mut vs, CpuTier::Scalar);
    let mut z_ref = [0.0f64; 2];
    let mut lam_par_true = [0.0f64; 2];
    assert!(qp_par.solve_saddle_exact(&[0.0], &[1u32], &mut z_ref, None, Some(&mut lam_par_true)));
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z1 = [5.0f64; 2];
        assert!(
            qp_par.verify_active_set_candidate(
                &[0.0],
                &ru_par,
                None,
                &[1u32],
                &mut z1,
                false,
                None,
                None,
                None,
                0,
                tier
            ),
            "n_eq parallel CE uncached must certify z*=[0,0] on tier={tier:?}"
        );
        let kr1 = verify_kkt_orig(&raw_par, &[0.0], &z1, &lam_par_true);
        assert!(
            kr1.max_scaled <= 1e-9 && z1[0].abs() <= 1e-9 && z1[1].abs() <= 1e-9,
            "n_eq parallel CE uncached failed: z={z1:?} kr={:.3e}",
            kr1.max_scaled
        );

        let mut cache_p = QueryKktCache::default();
        let mut z2 = [5.0f64; 2];
        assert!(
            qp_par.verify_active_set_candidate_cached(
                &[0.0],
                &ru_par,
                None,
                &[1u32],
                &mut z2,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache_p
            ),
            "n_eq parallel CE cached must certify z*=[0,0] on tier={tier:?}"
        );
        let kr2 = verify_kkt_orig(&raw_par, &[0.0], &z2, &lam_par_true);
        assert!(
            kr2.max_scaled <= 1e-9 && z2[0].abs() <= 1e-9 && z2[1].abs() <= 1e-9,
            "n_eq parallel CE cached failed: z={z2:?} kr={:.3e}",
            kr2.max_scaled
        );
    }

    // Product condition check: cond(H) = 1e3 (h_cond_ratio = 1e-3 >= 1e-4) AND
    // cond(M_e) = 1e3 (me_cond_ratio = 1e-3 >= 1e-4) => product = 1e-6 < 1e-4 => false!
    let raw_prod = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1e3],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0], // M_e = diag(1, 1e-3) => me_cond_ratio = 1e-3
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let qp_prod = SchurQpCore::try_from_raw(&raw_prod).expect("SchurQpCore prod cond");
    assert!(
        !qp_prod.well_conditioned_ru,
        "product condition h_cond_ratio * me_cond_ratio = 1e-6 < 1e-4 must force well_conditioned_ru == false"
    );
}

#[test]
fn test_prefilter_f32_ill_cond_pass_through() {
    // 10D system (k = 10 > 8 so prefilter_kkt_f32 is invoked on well_conditioned_ru):
    // A = L where L_{ii} = 1, L_{i,i-1} = -3 (bidiagonal, cond(L) ~ 3^9 ~ 2e4,
    // M = L*L^T has exact D = I_10 and max_m_diag = 10 (passing naive `s_diag > 2e-3*max_d`,
    // while f32 rounding in L^{-T} L^{-1} can flip multiplier signs).
    // With Higham l_inv_ub > 16.0, prefilter_kkt_f32 MUST return true (defer to f64).
    let n = 10usize;
    let mut h = vec![0.0f64; n * n];
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
        a[i * n + i] = 1.0;
        if i > 0 {
            a[i * n + (i - 1)] = -3.0;
        }
    }
    // Choose tiny positive true multipliers lam* = [1e-4, ..., 1e-4] at z* = 0 => f = -A^T lam*.
    let lam_true = vec![1e-4f64; n];
    let mut f = vec![0.0f64; n];
    for i in 0..n {
        for j in 0..n {
            f[j] -= a[i * n + j] * lam_true[i];
        }
    }
    let raw = MpqpRaw {
        n,
        m: n,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th: vec![0.0; n],
        a,
        b: vec![0.0; n],
        b_th: vec![0.0; n],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore f32-prefilter");
    assert!(qp.well_conditioned_ru, "expected well_conditioned_ru=true");
    let act: Vec<u32> = (0..n as u32).collect();
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut ru_f = vec![0.0f32; qp.m_pad8];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(
        &[0.0],
        &mut ru,
        Some(&mut ru_f),
        &mut vl,
        &mut vs,
        CpuTier::Scalar,
    );
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        assert!(
            qp.prefilter_kkt_f32(&act, &ru_f, tier),
            "ill-conditioned f32 prefilter (l_inv_ub > 16) must pass through to exact f64 on tier={tier:?}"
        );
        let mut z = vec![99.0f64; n];
        let mut cache = QueryKktCache::default();
        assert!(
            qp.verify_active_set_candidate_cached(
                &[0.0],
                &ru,
                Some(&ru_f),
                &act,
                &mut z,
                true,
                None,
                None,
                None,
                0,
                tier,
                &mut cache
            ),
            "verify_active_set_candidate_cached(use_f32_pf=true) must certify optimal z*=0 on tier={tier:?}"
        );
        let kr = verify_kkt_orig(&raw, &[0.0], &z, &lam_true);
        assert!(
            kr.max_scaled <= 1e-9,
            "f32 prefilter KKT failed: {:.3e}",
            kr.max_scaled
        );
    }
}

#[test]
fn test_small_dim_near_singular_degen_fallback() {
    // n=2, m=3, k=3 (d = 5 <= 48, m <= 256):
    // Three constraints meeting at z* = [0, 0] with a nearly dependent 3rd row:
    //   z0 <= 0, z1 <= 0, z0 + z1 <= 0, f = [-1.0, -1.0].
    // Saddle matrix K is rank-deficient (d=5, rank=4); whether RowEquilibratedKktSolver::factor
    // returns Err or Ok with non-converged / uncertified multipliers, BOTH uncached and cached
    // small-dim paths MUST fall back to `verify_primal_degenerate_active_set` and certify z*=[0,0].
    let raw = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-1.0, -1.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        b: vec![0.0, 0.0, 0.0],
        b_th: vec![0.0, 0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore degenerate");
    let th = [0.0];
    let act = [0u32, 1u32, 2u32];
    let mut z_unc = [5.0f64; 2];
    assert!(
        qp.fast_saddle_verify_general(&th, &act, &mut z_unc, None, None, None, 0),
        "uncached small-dim path must certify degenerate active set"
    );
    assert!(z_unc[0].abs() <= 1e-12 && z_unc[1].abs() <= 1e-12);

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache = QueryKktCache::default();
        let mut z_cac = [5.0f64; 2];
        assert!(
            qp.fast_saddle_verify_general_cached(
                &th, &act, &mut z_cac, None, None, None, 0, &mut cache, tier
            ),
            "cached small-dim path must certify degenerate active set on tier={tier:?}"
        );
        assert!(z_cac[0].abs() <= 1e-12 && z_cac[1].abs() <= 1e-12);
    }

    // Also test a nearly-collinear 2-constraint active set where `RowEquilibratedKktSolver::factor`
    // can succeed with a tiny singular value (~1e-14) while `solve_with_eft_ir` fails or returns
    // uncertified huge multipliers: a0 = [1, 0], a1 = [1, 1e-14], b = [0, 0], f = [-1, 0] (z*=[0, 0]).
    let raw_near = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-1.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0, 1e-14],
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_near = SchurQpCore::try_from_raw(&raw_near).expect("SchurQpCore near-sing");
    let act_near = [0u32, 1u32];
    let mut z_n1 = [5.0f64; 2];
    assert!(
        qp_near.fast_saddle_verify_general(&th, &act_near, &mut z_n1, None, None, None, 0),
        "uncached small-dim path must certify near-singular active set"
    );
    assert!(z_n1[0].abs() <= 1e-11 && z_n1[1].abs() <= 1e-11);
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache = QueryKktCache::default();
        let mut z_n2 = [5.0f64; 2];
        assert!(
            qp_near.fast_saddle_verify_general_cached(
                &th, &act_near, &mut z_n2, None, None, None, 0, &mut cache, tier
            ),
            "cached small-dim path must certify near-singular active set on tier={tier:?}"
        );
        assert!(z_n2[0].abs() <= 1e-11 && z_n2[1].abs() <= 1e-11);
    }
}

#[test]
fn test_eft_ru_cancellation_gates_well_conditioned_flag() {
    // Catastrophic cancellation in `b - A x_e0`: pre-cancellation magnitude is 2.4e12,
    // where standard f64 arithmetic has ULP 2.44e-4 and rounds `ru0[0]` to 0.0, falsely
    // admitting `act = []`. Verify BOTH:
    //   (a) exact `b = [0.0]` (`ru0 = -6.9849e-5`), where `act = []` must be rejected;
    //   (b) `b = [-4.5e-5]` (`ru0 = -1.1485e-4`, still < 0.5 ULP of 1.2e12 so standard f64
    //       still loses it, while `fl(z*)` rounds cleanly onto the feasible side `a^T z <= b`),
    //       where `act = []` must be rejected AND `act = [0]` must certify with KKT <= 1e-9.
    let p31 = 2.0f64.powi(-31);
    let p32 = 2.0f64.powi(-32);
    let a_base = [
        3.0e7,
        -(3.0e6 - p31),
        -(3.0e6 - p31),
        -(2.0e6 - p32),
        -(4.0e6 + p31),
    ];
    let f_base = [-4.0e4, -1.0e5, -1.0e5, -1.0e5, -1.0e5];
    let mut h5 = vec![0.0f64; 25];
    for i in 0..5 {
        h5[i * 5 + i] = 1.0;
    }
    let th = [0.0];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];

    for &(b0, expected_ru0, expect_cert_act0) in &[
        (0.0f64, -6.984_919_309_616_089e-5, false),
        (-4.5e-5f64, -1.148_491_930_961_608_9e-4, true),
    ] {
        let raw = MpqpRaw {
            n: 5,
            m: 1,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: h5.clone(),
            f: f_base.to_vec(),
            f_th: vec![0.0; 5],
            a: a_base.to_vec(),
            b: vec![b0],
            b_th: vec![0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore cancellation case");
        assert!(
            !qp.well_conditioned_ru,
            "large pre-cancellation magnitude must disable well_conditioned_ru (b0={b0:e})"
        );
        assert!(
            (qp.ru0[0] - expected_ru0).abs() <= 1e-12 * expected_ru0.abs(),
            "106-bit EFT ru0[0] mismatch: got {:e}, expected {:e}",
            qp.ru0[0],
            expected_ru0
        );
        let mut ru = vec![0.0f64; qp.m_pad];
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
            let mut z_empty = [0.0f64; 5];
            let mut cache = QueryKktCache::default();
            assert!(
                !qp.verify_active_set_candidate(
                    &th,
                    &ru,
                    None,
                    &[],
                    &mut z_empty,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                ),
                "uncached verifier must reject infeasible empty active set (b0={b0:e}, tier={tier:?})"
            );
            assert!(
                !qp.verify_active_set_candidate_cached(
                    &th,
                    &ru,
                    None,
                    &[],
                    &mut z_empty,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                ),
                "cached verifier must reject infeasible empty active set (b0={b0:e}, tier={tier:?})"
            );

            if expect_cert_act0 {
                let mut z_opt = [0.0f64; 5];
                assert!(
                    qp.verify_active_set_candidate(
                        &th,
                        &ru,
                        None,
                        &[0],
                        &mut z_opt,
                        false,
                        None,
                        None,
                        None,
                        0,
                        tier,
                    ),
                    "uncached verifier must certify optimal active set [0] (b0={b0:e}, tier={tier:?})"
                );
                let mut lam_exact = [0.0f64; 1];
                let mut z_chk = [0.0f64; 5];
                assert!(qp.solve_saddle_exact(&th, &[0], &mut z_chk, None, Some(&mut lam_exact)));
                let kr = verify_kkt_orig(&raw, &th, &z_opt, &lam_exact);
                assert!(
                    kr.max_scaled <= 1e-9,
                    "uncached certified solution KKT error {:e} > 1e-9",
                    kr.max_scaled
                );

                let mut z_opt_c = [0.0f64; 5];
                assert!(
                    qp.verify_active_set_candidate_cached(
                        &th,
                        &ru,
                        None,
                        &[0],
                        &mut z_opt_c,
                        false,
                        None,
                        None,
                        None,
                        0,
                        tier,
                        &mut cache,
                    ),
                    "cached verifier must certify optimal active set [0] (b0={b0:e}, tier={tier:?})"
                );
                let kr_c = verify_kkt_orig(&raw, &th, &z_opt_c, &lam_exact);
                assert!(
                    kr_c.max_scaled <= 1e-9,
                    "cached certified solution KKT error {:e} > 1e-9",
                    kr_c.max_scaled
                );
            }
        }

        // Orthogonal equality variant `z_5 = 0` (`n=6, m=2, n_eq=1`).
        let mut h6 = vec![0.0f64; 36];
        for i in 0..6 {
            h6[i * 6 + i] = 1.0;
        }
        let mut f6 = f_base.to_vec();
        f6.push(0.0);
        let mut a6 = a_base.to_vec();
        a6.push(0.0);
        a6.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let raw_eq = MpqpRaw {
            n: 6,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 1,
            flags: 0,
            h: h6,
            f: f6,
            f_th: vec![0.0; 6],
            a: a6,
            b: vec![b0, 0.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![1],
            meta_json: String::new(),
        };
        let qp_eq = SchurQpCore::try_from_raw(&raw_eq).expect("SchurQpCore cancellation + eq");
        assert!(!qp_eq.well_conditioned_ru);
        let mut ru_eq = vec![0.0f64; qp_eq.m_pad];
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            qp_eq.compute_ru(&th, &mut ru_eq, None, &mut vl, &mut vs, tier);
            let mut z_e = [0.0f64; 6];
            let mut cache = QueryKktCache::default();
            assert!(!qp_eq.verify_active_set_candidate(
                &th,
                &ru_eq,
                None,
                &[],
                &mut z_e,
                false,
                None,
                None,
                None,
                0,
                tier,
            ));
            assert!(!qp_eq.verify_active_set_candidate_cached(
                &th,
                &ru_eq,
                None,
                &[],
                &mut z_e,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache,
            ));

            if expect_cert_act0 {
                let mut z_o = [0.0f64; 6];
                assert!(qp_eq.verify_active_set_candidate(
                    &th,
                    &ru_eq,
                    None,
                    &[0],
                    &mut z_o,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                ));
                let mut lam_eq = [0.0f64; 2];
                let mut z_chk = [0.0f64; 6];
                assert!(qp_eq.solve_saddle_exact(&th, &[0], &mut z_chk, None, Some(&mut lam_eq)));
                assert!(verify_kkt_orig(&raw_eq, &th, &z_o, &lam_eq).max_scaled <= 1e-9);

                let mut z_oc = [0.0f64; 6];
                assert!(qp_eq.verify_active_set_candidate_cached(
                    &th,
                    &ru_eq,
                    None,
                    &[0],
                    &mut z_oc,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                ));
                assert!(verify_kkt_orig(&raw_eq, &th, &z_oc, &lam_eq).max_scaled <= 1e-9);
            }
        }
    }
}

#[test]
fn test_equality_projected_conditioning_product_and_ldlt_escalation() {
    // All-O(1) equality-constrained QP (`n=10, n_eq=8, m=10, p=1, H=I_10`) whose individual
    // factors `h_cond_ratio = 1.0`, `me_cond_ratio ~ 1.34e-4 >= 1e-4`, and
    // `min_eq_proj_ratio ~ 1.96e-2 >= 1e-2` each pass separate thresholds, yet their product
    // `~ 2.6e-6 < 1e-4` trips the coupled product gate. Additionally, even when the LDLT path
    // is entered with a small negative multiplier perturbation under `n_eq > 0` and
    // `cond_ratio ~ 2.5e-5`, escalation to exact saddle must certify `[8, 9]` with KKT <= 1e-9.
    let (n, m, n_eq, p) = (10usize, 10usize, 8usize, 1usize);
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
    // 8x8 orthogonal normalized Walsh-Hadamard matrix Q_8 (entries +/- 1/sqrt(8)).
    let s8 = 1.0 / (8.0f64).sqrt();
    let mut q8 = vec![0.0f64; 64];
    for i in 0..8usize {
        for j in 0..8usize {
            let sign = if ((i & j).count_ones() & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            q8[i * 8 + j] = sign * s8;
        }
    }
    // Unit lower-triangular L_e with -0.7 strictly below diagonal -> `me_cond_ratio ~ 1.34e-4`.
    let mut a = vec![0.0f64; m * n];
    for r in 0..n_eq {
        for c in 0..8 {
            let mut sum = q8[r * 8 + c];
            for k in 0..r {
                sum += -0.7 * q8[k * 8 + c];
            }
            a[r * n + c] = sum;
        }
    }
    // Two O(1) inequalities projected onto the 2D nullspace of A_eq with nearly parallel tails.
    let u_eq = [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5];
    for c in 0..8 {
        a[8 * n + c] = u_eq[c];
        a[9 * n + c] = u_eq[c];
    }
    a[8 * n + 8] = 0.2;
    a[8 * n + 9] = 0.0;
    a[9 * n + 8] = 0.2;
    a[9 * n + 9] = 0.002;

    let mut f = vec![0.0f64; n];
    f[8] = -100.0;
    f[9] = -2.0e-6;
    let mut b = vec![0.0f64; m];
    b[8] = 0.2;
    b[9] = 0.2;

    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq,
        flags: 0,
        h,
        f,
        f_th: vec![0.0; n * p],
        a,
        b,
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: (0..n_eq as u32).collect(),
        meta_json: String::new(),
    };

    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore equality-projected O(1)");
    assert!(
        !qp.well_conditioned_ru,
        "coupled conditioning product h_cond * me_cond * min_eq_proj < 1e-4 must disable well_conditioned_ru"
    );

    let th = [0.0];
    let act = [8u32, 9u32];
    let mut lam_exact = vec![0.0f64; m];
    let mut z_ref = vec![0.0f64; n];
    assert!(qp.solve_saddle_exact(&th, &act, &mut z_ref, None, Some(&mut lam_exact)));
    assert!(lam_exact[8] > 0.0 && lam_exact[9] > 0.0);

    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
        let mut z_u = vec![0.0f64; n];
        assert!(qp.verify_active_set_candidate(
            &th, &ru, None, &act, &mut z_u, false, None, None, None, 0, tier
        ));
        assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_exact).max_scaled <= 1e-9);

        let mut cache = QueryKktCache::default();
        let mut z_c = vec![0.0f64; n];
        assert!(qp.verify_active_set_candidate_cached(
            &th, &ru, None, &act, &mut z_c, false, None, None, None, 0, tier, &mut cache
        ));
        assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_exact).max_scaled <= 1e-9);
    }

    // Exercise the LDLT negative-multiplier escalation gate directly by overriding
    // `well_conditioned_ru = true` and perturbing `ru[9]` so LDLT produces a slightly
    // negative `lam[1]` while `cond_ratio` lies in [1e-6, 1e-3).
    let mut qp_forced = qp.clone();
    qp_forced.well_conditioned_ru = true;
    let mut ru_pert = ru.clone();
    ru_pert[9] += 5.0e-7;
    let mut lam_ldlt = [0.0f64; 2];
    let (mn, mx, cr) = qp_forced
        .solve_ldlt_f64(&act, &ru_pert, &mut lam_ldlt)
        .expect("perturbed LDLT succeeds");
    assert!(
        (1e-6..1e-3).contains(&cr),
        "expected Schur cond_ratio in [1e-6, 1e-3), got {cr:e}"
    );
    assert!(
        mn < -1e-6 * mx,
        "expected perturbed LDLT negative multiplier mn={mn:e} < -1e-6 * {mx:e}"
    );
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z_u = vec![0.0f64; n];
        assert!(
            qp_forced.verify_active_set_candidate(
                &th, &ru_pert, None, &act, &mut z_u, false, None, None, None, 0, tier
            ),
            "uncached verifier must escalate perturbed LDLT to exact saddle on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_exact).max_scaled <= 1e-9);

        let mut cache = QueryKktCache::default();
        let mut z_c = vec![0.0f64; n];
        assert!(
            qp_forced.verify_active_set_candidate_cached(
                &th, &ru_pert, None, &act, &mut z_c, false, None, None, None, 0, tier, &mut cache
            ),
            "cached verifier must escalate perturbed LDLT to exact saddle on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_exact).max_scaled <= 1e-9);
    }
}

#[test]
fn test_prefilter_kkt_f32_ascending_diag_and_large_scale_inactive_row() {
    let (n, m, p) = (10usize, 10usize, 1usize);
    let act: Vec<u32> = (0..9).collect();

    // 1. Ascending diagonal Schur matrix (`M_{0,0} = 1`, ..., `M_{8,8} = 1e4`):
    //    `min_d / max_m_diag = 1e-4 < 2e-3` must defer to exact f64 even when `ru_f[0] = +10`
    //    would otherwise trigger a negative-multiplier rejection in f32 back-substitution.
    let mut h_asc = vec![0.0f64; n * n];
    for i in 0..n {
        h_asc[i * n + i] = 1.0;
    }
    let mut a_asc = vec![0.0f64; m * n];
    for i in 0..8 {
        a_asc[i * n + i] = 1.0;
    }
    a_asc[8 * n + 8] = 100.0; // M_{8,8} = 1e4
    a_asc[9 * n + 9] = 1.0;
    let raw_asc = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h_asc,
        f: vec![-1.0; n],
        f_th: vec![0.0; n],
        a: a_asc,
        b: vec![0.0; m],
        b_th: vec![0.0; m],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_asc = SchurQpCore::try_from_raw(&raw_asc).expect("SchurQpCore ascending diag");
    let mut ru_f_asc = vec![-1.0f32; qp_asc.m_pad8];
    ru_f_asc[0] = 10.0f32; // would yield lam_f32[0] = -10.0 if post-loop min_d check were missing
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        assert!(
            qp_asc.prefilter_kkt_f32(&act, &ru_f_asc, tier),
            "ascending diagonal with min_d <= 2e-3 * max_m_diag must pass through to f64 (tier={tier:?})"
        );
    }

    // 2. Large-scale cancelling inactive row `a_9 = [scale, -scale, 0..]` across f32 rounding
    //    (`1e6`), f64 rounding (`1e12`), and f32 overflow to Inf/NaN (`1e22`):
    //    neither prefilter_kkt_f32 nor schur_primal_screen_f64 may reject the optimal `[0..9]`.
    for scale in [1.0e6f64, 1.0e12f64, 1.0e22f64] {
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut a = vec![0.0f64; m * n];
        for i in 0..9 {
            a[i * n + i] = 1.0;
        }
        // Slight off-diagonal coupling on row 0 makes f32/f64 rounding perturb `lam[0] - lam[1]`
        // while keeping `z* = 0` exact and feasible for `a_9^T z = 0 <= 0`.
        a[1] = 1.0e-3;
        a[9 * n] = scale;
        a[9 * n + 1] = -scale;
        let mut f = vec![-1.0f64; n];
        f[0] = -(1.0 + 1.0e-7);
        f[1] = -(1.0 + 1.0e-3 * (1.0 + 1.0e-7));
        f[9] = 0.0;
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f,
            f_th: vec![0.0; n],
            a,
            b: vec![0.0; m],
            b_th: vec![0.0; m],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let mut qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore large inactive row");
        // Force well_conditioned_ru = true so both prefilter_kkt_f32 and schur_primal_screen_f64
        // execute directly on the large-scale inactive row.
        qp.well_conditioned_ru = true;
        let th = [0.0];
        let mut ru = vec![0.0f64; qp.m_pad];
        let mut ru_f = vec![0.0f32; qp.m_pad8];
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        let mut lam_exact = vec![0.0f64; m];
        let mut z_ref = vec![0.0f64; n];
        assert!(qp.solve_saddle_exact(&th, &act, &mut z_ref, None, Some(&mut lam_exact)));
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            qp.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
            // Perturb inactive row 9 residual slightly to simulate cancellation tail in f32/f64.
            let mut ru_test = ru.clone();
            let mut ru_f_test = ru_f.clone();
            if scale <= 1.0e12 {
                ru_test[9] -= if scale >= 1.0e12 { 1.0e-4 } else { 0.0 };
                ru_f_test[9] -= 0.1f32;
            }
            assert!(
                qp.prefilter_kkt_f32(&act, &ru_f_test, tier),
                "prefilter_kkt_f32 must pass through for scale={scale:e} on tier={tier:?}"
            );
            let mut z_u = vec![5.0f64; n];
            assert!(
                qp.verify_active_set_candidate(
                    &th,
                    &ru_test,
                    Some(&ru_f_test),
                    &act,
                    &mut z_u,
                    true,
                    None,
                    None,
                    None,
                    0,
                    tier,
                ),
                "uncached verifier must certify optimal [0..9] for scale={scale:e} on tier={tier:?}"
            );
            assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_exact).max_scaled <= 1e-9);

            let mut cache = QueryKktCache::default();
            let mut z_c = vec![5.0f64; n];
            assert!(
                qp.verify_active_set_candidate_cached(
                    &th,
                    &ru_test,
                    Some(&ru_f_test),
                    &act,
                    &mut z_c,
                    true,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                ),
                "cached verifier must certify optimal [0..9] for scale={scale:e} on tier={tier:?}"
            );
            assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_exact).max_scaled <= 1e-9);
        }
    }
}

#[test]
fn test_large_dim_degenerate_active_set_falls_back_to_cone_recovery() {
    // Large-dimension (`n = 26, k = 27 => d = 53 > 48`) primal-degenerate active set where the
    // minimum-norm SVD saddle solution yields a negative multiplier (`lam_1 = -0.2667 < 0`)
    // even though a valid non-negative normal-cone multiplier exists (`lam_0 = 1.0, lam_1 = 0.1,
    // lam_26 = 0.0`). The large-dim fallback must route to `verify_primal_degenerate_active_set`.
    let (n, m, p) = (26usize, 27usize, 1usize);
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
    let mut f = vec![-1.0f64; n];
    f[1] = -0.1;
    let mut a = vec![0.0f64; m * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
    }
    a[26 * n] = 1.0;
    a[26 * n + 1] = 1.0;
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th: vec![0.0; n],
        a,
        b: vec![0.0; m],
        b_th: vec![0.0; m],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore large-dim degenerate");
    let th = [0.0];
    let act: Vec<u32> = (0..m as u32).collect();

    // Confirm solve_saddle_exact itself converges with a negative minimum-norm multiplier.
    let mut x_svd = vec![0.0f64; n];
    let mut lam_svd = vec![0.0f64; m];
    let svd_ok = qp.solve_saddle_exact(&th, &act, &mut x_svd, Some(&mut lam_svd), None);
    if svd_ok {
        assert!(
            lam_svd[1] < -0.1,
            "expected SVD min-norm multiplier lam_1 < -0.1, got {}",
            lam_svd[1]
        );
    }

    let mut z_unc = vec![5.0f64; n];
    assert!(
        qp.fast_saddle_verify_general(&th, &act, &mut z_unc, None, None, None, 0),
        "large-dim uncached path must recover valid cone multipliers"
    );
    for &zi in &z_unc {
        assert!(zi.abs() <= 1e-11, "expected z*=0, got {zi:e}");
    }

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache = QueryKktCache::default();
        let mut z_cac = vec![5.0f64; n];
        assert!(
            qp.fast_saddle_verify_general_cached(
                &th, &act, &mut z_cac, None, None, None, 0, &mut cache, tier
            ),
            "large-dim cached path must recover valid cone multipliers on tier={tier:?}"
        );
        for &zi in &z_cac {
            assert!(zi.abs() <= 1e-11, "expected z*=0, got {zi:e}");
        }
    }
}

#[test]
fn test_schur_fast_bypass_m_cancellation_guard() {
    // Large |M| * ||lam||_1 cancellation on an inactive row can mask a primal violation inside
    // `schur_primal_screen_f64` (`fmadd(+M_02, lam_0, -viol) + M_12 * lam_1 == 0.0 -> p_state=1`).
    // The `((k + 2) * eps * max_m_abs * lam_l1 <= 1e-12)` gate must disable the no-KKT fast
    // bypass and force full KKT certification.
    //
    // Cases 1 & 2 use exact dyadic coefficients (`a_0=[16,0]`, `a_1=[-16,0.375]`, `b_1=-576`)
    // so `well_conditioned_ru == true`, `cond_ratio = 1.37e-4 >= 1e-4`, `lam = [4096, 4096]`
    // exactly, and `schur_primal_screen_f64` loses `-5e-8` / `-5e-6` to rounding (`p_state=1`).
    // Case 3 tests the `a_0=[15,0]`, `a_1=[-15,0.31]`, `b_1=-864.9`, `a_2=[4999,0]` instance
    // directly: with exact Banach/EFT `ru_err_ub ~ 7.7e-13 <= 1e-12`, `well_conditioned_ru`
    // holds and the `max_m_abs * lam_l1` guard disables the no-KKT fast bypass.
    for &(a00, a11, b1_val, a2_scale, b2_viol, expect_well_cond, expect_p1, must_reject) in &[
        (
            16.0f64,
            0.375f64,
            -576.0f64,
            16_384.0f64,
            -5.0e-8f64,
            true,
            true,
            false,
        ),
        (
            16.0f64,
            0.375f64,
            -576.0f64,
            2_097_152.0f64,
            -5.0e-6f64,
            true,
            true,
            true,
        ),
        (
            15.0f64, 0.31f64, -864.9f64, 4_999.0f64, -5.0e-8f64, true, false, false,
        ),
    ] {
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
            a: vec![a00, 0.0, -a00, a11, a2_scale, 0.0],
            b: vec![0.0, b1_val, b2_viol],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let mut qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore m_cancel case");
        assert_eq!(
            qp.well_conditioned_ru, expect_well_cond,
            "unexpected well_conditioned_ru for b1={b1_val}, a2_scale={a2_scale}"
        );
        qp.well_conditioned_ru = true;
        let th = [0.0];
        let act = [0u32, 1u32];
        let mut ru = vec![0.0f64; qp.m_pad];
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
            let mut lam_chk = [0.0f64; 2];
            let (mn, mx, cr) = qp.solve_ldlt_f64(&act, &ru, &mut lam_chk).unwrap();
            assert!(mn >= 0.0 && mx < 1e4 && cr >= 1e-4);
            if expect_p1 {
                let p_st = simd_index::schur_primal_screen_f64(
                    &ru,
                    &qp.m_mat,
                    qp.m_pad,
                    &act,
                    &lam_chk,
                    0.0,
                    0.0,
                    &qp.a_row_l1,
                    tier,
                );
                assert_eq!(
                    p_st, 1,
                    "expected raw schur_primal_screen_f64 to mask violation via cancellation"
                );
            }

            let mut cache = QueryKktCache::default();
            let mut z_c = [0.0f64; 2];
            let ok_c = qp.verify_active_set_candidate_cached(
                &th, &ru, None, &act, &mut z_c, false, None, None, None, 0, tier, &mut cache,
            );
            assert!(
                cache.fast_ready,
                "fast no-KKT bypass must be disabled by max_m_abs * lam_l1 guard (a2_scale={a2_scale})"
            );
            let mut z_u = [0.0f64; 2];
            let ok_u = qp.verify_active_set_candidate(
                &th, &ru, None, &act, &mut z_u, false, None, None, None, 0, tier,
            );
            if must_reject {
                assert!(
                    !ok_c && !ok_u,
                    "violated candidate (scaled viol > 1e-9) must be rejected on tier={tier:?}"
                );
            }
        }
    }
}

#[test]
fn test_large_h_small_min_d_negative_multiplier_escalates_to_saddle() {
    // When `H = 1e6 * I_2`, `M = 1e-6 * A A^T` has `min_d ~ 4.2e-10` while `cond_ratio >= 1e-4`.
    // A slightly negative perturbed LDLT multiplier (`mn ~ -5e-5`) has tiny scaled dual error
    // `5e-5 / 1e6 = 5e-11 <= 1e-9` and must escalate to exact saddle instead of hard-rejecting.
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0e6, 0.0, 0.0, 1.0e6],
        f: vec![-2.0, -2.05e-2],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0, 2.05e-2],
        b: vec![0.0, 0.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore large H");
    assert!(qp.well_conditioned_ru);
    let th = [0.0];
    let act = [0u32, 1u32];
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);

    // Perturb `ru[1]` slightly so LDLT yields `mn ~ -5e-5 < -1e-6 * mx` while `cond_ratio >= 1e-4`.
    let mut ru_pert = ru.clone();
    ru_pert[1] += 4.2025e-10 * (1.0 + 5.0e-5);
    let mut lam_chk = [0.0f64; 2];
    let (mn, mx, cr, min_d, _inv_norm_ub) = qp
        .solve_ldlt_f64_with_min_d(&act, &ru_pert, &mut lam_chk)
        .expect("perturbed LDLT ok");
    assert!(cr >= 1e-4, "expected cond_ratio >= 1e-4, got {cr:e}");
    assert!(min_d < 1e-9, "expected tiny min_d, got {min_d:e}");
    assert!(
        mn < -1e-6 * mx && mn > -1e-3 * mx,
        "expected small negative multiplier mn={mn:e} vs mx={mx:e}"
    );

    let mut lam_exact = [0.0f64; 2];
    let mut z_ref = [0.0f64; 2];
    assert!(qp.solve_saddle_exact(&th, &act, &mut z_ref, None, Some(&mut lam_exact)));
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z_u = [5.0f64; 2];
        assert!(
            qp.verify_active_set_candidate(
                &th, &ru_pert, None, &act, &mut z_u, false, None, None, None, 0, tier
            ),
            "uncached verifier must escalate large-H small-min_d negative multiplier on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_exact).max_scaled <= 1e-9);

        let mut cache = QueryKktCache::default();
        let mut z_c = [5.0f64; 2];
        assert!(
            qp.verify_active_set_candidate_cached(
                &th, &ru_pert, None, &act, &mut z_c, false, None, None, None, 0, tier,
                &mut cache
            ),
            "cached verifier must escalate large-H small-min_d negative multiplier on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_exact).max_scaled <= 1e-9);
    }
}

#[test]
fn test_schur_primal_cancellation_and_nonfinite_theta_bounds_disable_fast_path() {
    // 1. Single-sided NaN or non-finite theta bounds must never be swallowed by `.max()`.
    for &(lo, hi) in &[
        (f64::NAN, 1.0),
        (-1.0, f64::NAN),
        (f64::NEG_INFINITY, 1.0),
        (-1.0, f64::INFINITY),
    ] {
        let raw_bad_th = MpqpRaw {
            n: 2,
            m: 1,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0],
            b: vec![1.0],
            b_th: vec![0.0],
            thmin: vec![lo],
            thmax: vec![hi],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp_bad = SchurQpCore::try_from_raw(&raw_bad_th).expect("SchurQpCore nonfinite th");
        assert!(
            !qp_bad.well_conditioned_ru,
            "non-finite theta bounds ({lo}, {hi}) must disable well_conditioned_ru"
        );
    }

    // 2. Cross-parameter cancellation in `xe0 + xe * th` (`H = I_2, f = [1, 0],
    //    f_th = [[2^54, -2^54], [0, 0]]`) where constraint `a = [0, 1]` does not observe x_0:
    //    naive back-substitution loses `x_0 = -1` to `0.0`; verifier must disable fast path
    //    and certify exact `z* = [-1, 0]` via saddle.
    let big = (1u64 << 54) as f64;
    let raw_cross = MpqpRaw {
        n: 2,
        m: 1,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![1.0, 0.0],
        f_th: vec![big, -big, 0.0, 0.0],
        a: vec![0.0, 1.0],
        b: vec![1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_cross = SchurQpCore::try_from_raw(&raw_cross).expect("SchurQpCore cross cancel");
    assert!(
        !qp_cross.well_conditioned_ru,
        "cross-parameter x cancellation must disable well_conditioned_ru"
    );
    let th_cross = [1.0, 1.0];
    let mut ru_cross = vec![0.0f64; qp_cross.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_cross.compute_ru(&th_cross, &mut ru_cross, None, &mut vl, &mut vs, tier);
        let mut z_u = [9.0f64; 2];
        assert!(
            qp_cross.verify_active_set_candidate(
                &th_cross,
                &ru_cross,
                None,
                &[],
                &mut z_u,
                false,
                None,
                None,
                None,
                0,
                tier
            ),
            "uncached verifier must certify exact unconstrained solution on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw_cross, &th_cross, &z_u, &[0.0]).max_scaled <= 1e-9);
        assert!((z_u[0] + 1.0).abs() <= 1e-11 && z_u[1].abs() <= 1e-11);

        let mut cache = QueryKktCache::default();
        let mut z_c = [9.0f64; 2];
        assert!(
            qp_cross.verify_active_set_candidate_cached(
                &th_cross,
                &ru_cross,
                None,
                &[],
                &mut z_c,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache
            ),
            "cached verifier must certify exact unconstrained solution on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw_cross, &th_cross, &z_c, &[0.0]).max_scaled <= 1e-9);
        assert!((z_c[0] + 1.0).abs() <= 1e-11 && z_c[1].abs() <= 1e-11);
    }

    // 3. Coupled Hessian cancellation (`H = [[2,-1],[-1,2]], f = [1e14+1, -2e14],
    //    f_th = [-1e14, 2e14], a = [1, 0], b = [-0.67]`) at `th = [1.0]`:
    //    `act = []` must NOT be falsely accepted and optimal `act = [0]` must be certified
    //    with original-space `KKT <= 1e-9`.
    let raw_coupled = MpqpRaw {
        n: 2,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0, -1.0, -1.0, 2.0],
        f: vec![1.0e14 + 1.0, -2.0e14],
        f_th: vec![-1.0e14, 2.0e14],
        a: vec![1.0, 0.0],
        b: vec![-0.67],
        b_th: vec![0.0],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_coupled = SchurQpCore::try_from_raw(&raw_coupled).expect("SchurQpCore coupled cancel");
    assert!(
        !qp_coupled.well_conditioned_ru,
        "coupled H^-1 f cancellation must disable well_conditioned_ru"
    );
    let th_c = [1.0];
    let mut ru_c = vec![0.0f64; qp_coupled.m_pad];
    let mut lam_opt = [0.0f64; 1];
    let mut z_ref = [0.0f64; 2];
    assert!(qp_coupled.solve_saddle_exact(&th_c, &[0], &mut z_ref, None, Some(&mut lam_opt)));
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_coupled.compute_ru(&th_c, &mut ru_c, None, &mut vl, &mut vs, tier);

        let mut z_empty_u = [0.0f64; 2];
        assert!(
            !qp_coupled.verify_active_set_candidate(
                &th_c,
                &ru_c,
                None,
                &[],
                &mut z_empty_u,
                false,
                None,
                None,
                None,
                0,
                tier
            ),
            "infeasible act=[] must be rejected (uncached, tier={tier:?})"
        );
        let mut cache_empty = QueryKktCache::default();
        let mut z_empty_c = [0.0f64; 2];
        assert!(
            !qp_coupled.verify_active_set_candidate_cached(
                &th_c,
                &ru_c,
                None,
                &[],
                &mut z_empty_c,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache_empty
            ),
            "infeasible act=[] must be rejected (cached, tier={tier:?})"
        );

        let mut z_act_u = [5.0f64; 2];
        assert!(
            qp_coupled.verify_active_set_candidate(
                &th_c,
                &ru_c,
                None,
                &[0],
                &mut z_act_u,
                false,
                None,
                None,
                None,
                0,
                tier
            ),
            "optimal act=[0] must be certified (uncached, tier={tier:?})"
        );
        assert!(verify_kkt_orig(&raw_coupled, &th_c, &z_act_u, &lam_opt).max_scaled <= 1e-9);

        let mut cache_act = QueryKktCache::default();
        let mut z_act_c = [5.0f64; 2];
        assert!(
            qp_coupled.verify_active_set_candidate_cached(
                &th_c,
                &ru_c,
                None,
                &[0],
                &mut z_act_c,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache_act
            ),
            "optimal act=[0] must be certified (cached, tier={tier:?})"
        );
        assert!(verify_kkt_orig(&raw_coupled, &th_c, &z_act_c, &lam_opt).max_scaled <= 1e-9);
    }
}

#[test]
fn test_schur_fast_bypass_requires_nonnegative_dual_and_stationarity_closure() {
    // 1. 1D counterexample (`H=[1], a=[8.4e6], b=[700], act=[0]`): `lam = -9.92e-12` lies in
    //    `[-1e-11, 0)` while `a_inf_norm * |lam| = 8.33e-5 >> 1e-9`. Strict `min_lam >= 0.0`
    //    must block the no-KKT bypass so `act=[0]` is rejected and optimal `act=[]` succeeds.
    let raw_1d = MpqpRaw {
        n: 1,
        m: 1,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![0.0],
        a: vec![8.4e6],
        b: vec![700.0],
        b_th: vec![0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_1d = SchurQpCore::try_from_raw(&raw_1d).expect("SchurQpCore 1D dual gate");
    assert!(qp_1d.well_conditioned_ru);
    let th_1d = [0.0];
    let mut ru_1d = vec![0.0f64; qp_1d.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp_1d.compute_ru(&th_1d, &mut ru_1d, None, &mut vl, &mut vs, CpuTier::Scalar);
    let mut lam_chk = [0.0f64; 1];
    let (mn, _mx, cr) = qp_1d.solve_ldlt_f64(&[0], &ru_1d, &mut lam_chk).unwrap();
    assert!((-1e-11..0.0).contains(&mn) && cr >= 1e-4);

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut z_u = [0.0f64; 1];
        assert!(
            !qp_1d.verify_active_set_candidate(
                &th_1d, &ru_1d, None, &[0], &mut z_u, false, None, None, None, 0, tier
            ),
            "strictly negative multiplier with large a_inf_norm must be rejected (uncached, tier={tier:?})"
        );
        let mut cache = QueryKktCache::default();
        let mut z_c = [0.0f64; 1];
        assert!(
            !qp_1d.verify_active_set_candidate_cached(
                &th_1d, &ru_1d, None, &[0], &mut z_c, false, None, None, None, 0, tier,
                &mut cache
            ),
            "strictly negative multiplier with large a_inf_norm must be rejected (cached, tier={tier:?})"
        );

        // True optimum `act = []` (`z* = 0`) is certified.
        let mut z_opt = [5.0f64; 1];
        assert!(qp_1d.verify_active_set_candidate(
            &th_1d,
            &ru_1d,
            None,
            &[],
            &mut z_opt,
            false,
            None,
            None,
            None,
            0,
            tier
        ));
        assert!(verify_kkt_orig(&raw_1d, &th_1d, &z_opt, &[0.0]).max_scaled <= 1e-9);
    }

    // 2. High `a_inf_norm` with well-conditioned `H = 1e8 * I_2` (`M = I_2`, `max_m_abs = 1`,
    //    `cond_ratio = 1`, `lam = [10, 0]`): exact stationarity is 0 so the condition-number-free
    //    fast-accept certifies cleanly, while elevating `g_stat_err` or `xe_stat_err` past the
    //    `stat_ub <= 2.5e-10` stationarity closure budget MUST disable the no-KKT fast bypass.
    let raw_ha = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0e8, 0.0, 0.0, 1.0e8],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0e4, 0.0, 0.0, 1.0e4],
        b: vec![-10.0, 10.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_ha = SchurQpCore::try_from_raw(&raw_ha).expect("SchurQpCore high a_inf");
    assert!(qp_ha.well_conditioned_ru);
    assert!(qp_ha.h_cond_ratio >= 0.99);
    assert!((qp_ha.max_m_abs - 1.0).abs() <= 1e-12);
    let mut qp_ha_gstat = qp_ha.clone();
    qp_ha_gstat.g_stat_err = 3.0e-10 * (1.0 + qp_ha.h_inf_norm) / 10.0;
    let mut qp_ha_xestat = qp_ha.clone();
    qp_ha_xestat.xe_stat_err = 3.0e-10 * (1.0 + qp_ha.h_inf_norm);
    let mut ru_ha = vec![0.0f64; qp_ha.m_pad];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_ha.compute_ru(&[0.0], &mut ru_ha, None, &mut vl, &mut vs, tier);
        let mut cache = QueryKktCache::default();
        let mut z_c = [5.0f64; 2];
        assert!(
            qp_ha.verify_active_set_candidate_cached(
                &[0.0],
                &ru_ha,
                None,
                &[0],
                &mut z_c,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache
            ),
            "high a_inf_norm optimal candidate must certify cleanly (tier={tier:?})"
        );
        assert!(verify_kkt_orig(&raw_ha, &[0.0], &z_c, &[10.0, 0.0]).max_scaled <= 1e-9);

        for (label, qp_bad) in [("g_stat_err", &qp_ha_gstat), ("xe_stat_err", &qp_ha_xestat)] {
            let mut cache_bad = QueryKktCache::default();
            let mut z_bad = [5.0f64; 2];
            assert!(
                qp_bad.verify_active_set_candidate_cached(
                    &[0.0],
                    &ru_ha,
                    None,
                    &[0],
                    &mut z_bad,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache_bad
                ),
                "elevated {label} optimal candidate must still certify via full KKT (tier={tier:?})"
            );
            assert!(
                cache_bad.fast_ready,
                "elevated {label} exceeding stat_ub <= 2.5e-10 must disable no-KKT fast bypass"
            );
            assert!(verify_kkt_orig(&raw_ha, &[0.0], &z_bad, &[10.0, 0.0]).max_scaled <= 1e-9);
        }
    }
}

#[test]
fn test_schur_bidiagonal_dual_tolerance_escalates_to_saddle() {
    // 10D bidiagonal `A = 1e-6 * L` (`L_{ii} = 1, L_{i,i-1} = -1.35`) with cancelling
    // `b_th = [130, -130]` at `th = [1, 1]`. `M = 1e-12 * L L^T` has `min_d = 1e-12`,
    // `l_inv_ub ~ 54.6`, and `cond_ratio = 1.19e-4 >= 1e-4`, so cancellation in `ru` produces
    // `min_lam ~ -11.8` exceeding the simple `1 / min_d` tolerance (`10.0`). The strict matrix
    // norm bound `k * l_inv_ub^2 / min_d` + `max_ru_est` must escalate to saddle and certify.
    let n = 10usize;
    let p = 2usize;
    let mut h = vec![0.0f64; n * n];
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
        a[i * n + i] = 1.0e-6;
        if i > 0 {
            a[i * n + (i - 1)] = -1.35e-6;
        }
    }
    let lam_true = vec![0.1f64; n];
    let mut f = vec![0.0f64; n];
    for i in 0..n {
        for j in 0..n {
            f[j] -= a[i * n + j] * lam_true[i];
        }
    }
    let mut b_th = vec![0.0f64; n * p];
    for i in 0..n {
        b_th[i * p] = 130.0;
        b_th[i * p + 1] = -130.0;
    }
    let raw = MpqpRaw {
        n,
        m: n,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th: vec![0.0; n * p],
        a,
        b: vec![0.0; n],
        b_th,
        thmin: vec![0.0, 0.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 10D bidiagonal");
    assert!(qp.well_conditioned_ru);
    let th = [1.0, 1.0];
    let act: Vec<u32> = (0..n as u32).collect();
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut ru_f = vec![0.0f32; qp.m_pad8];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(
        &th,
        &mut ru,
        Some(&mut ru_f),
        &mut vl,
        &mut vs,
        CpuTier::Scalar,
    );

    let mut lam_chk = vec![0.0f64; n];
    let (mn, _mx, cr, min_d, inv_norm_ub) = qp
        .solve_ldlt_f64_with_min_d(&act, &ru, &mut lam_chk)
        .expect("bidiagonal LDLT ok");
    assert!(cr >= 1e-4, "expected cond_ratio >= 1e-4, got {cr:e}");
    assert!(
        mn < -10.0,
        "expected cancellation-induced negative multiplier mn < -10, got {mn:e}"
    );
    assert!(
        inv_norm_ub > 1e3 / min_d,
        "expected inv_norm_ub ({inv_norm_ub:e}) >> 1/min_d ({:e})",
        1.0 / min_d
    );

    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
        let mut z_u = vec![5.0f64; n];
        assert!(
            qp.verify_active_set_candidate(
                &th,
                &ru,
                Some(&ru_f),
                &act,
                &mut z_u,
                true,
                None,
                None,
                None,
                0,
                tier
            ),
            "uncached verifier must escalate and certify optimal [0..10] on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

        let mut cache = QueryKktCache::default();
        let mut z_c = vec![5.0f64; n];
        assert!(
            qp.verify_active_set_candidate_cached(
                &th,
                &ru,
                Some(&ru_f),
                &act,
                &mut z_c,
                true,
                None,
                None,
                None,
                0,
                tier,
                &mut cache
            ),
            "cached verifier must escalate and certify optimal [0..10] on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
    }
}

#[test]
fn test_prefilter_kkt_f32_large_multiplier_range_and_coupled_conditioning() {
    // 1. 9D optimal active set (`A = sqrt(2e-6) * L`, `L_{ii}=1`, `L_{i,0}=0.81`,
    //    `lam* = [0.01, 5e5, ...]`) where f32 back-substitution perturbs `lam[0]` slightly
    //    negative relative to `1 + |ru[0]|` yet tiny relative to `max_lam`. `prefilter_kkt_f32`
    //    must defer to f64 instead of prematurely hard-rejecting inside the back-sub loop.
    let k = 9usize;
    let scale = (2.0e-6f64).sqrt();
    let mut h = vec![0.0f64; k * k];
    let mut a = vec![0.0f64; k * k];
    for i in 0..k {
        h[i * k + i] = 1.0;
        a[i * k + i] = scale;
        if i > 0 {
            a[i * k] = 0.81 * scale;
        }
    }
    let mut lam_true = vec![5.0e5f64; k];
    lam_true[0] = 0.01;
    let mut f = vec![0.0f64; k];
    for i in 0..k {
        for j in 0..k {
            f[j] -= a[i * k + j] * lam_true[i];
        }
    }
    let raw = MpqpRaw {
        n: k,
        m: k,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
        f_th: vec![0.0; k],
        a,
        b: vec![0.0; k],
        b_th: vec![0.0; k],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 9D f32 range");
    assert!(qp.well_conditioned_ru);
    let th = [0.0];
    let act: Vec<u32> = (0..k as u32).collect();
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut ru_f = vec![0.0f32; qp.m_pad8];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
        assert!(
            qp.prefilter_kkt_f32(&act, &ru_f, tier),
            "prefilter_kkt_f32 must not hard-reject optimal 9D active set (tier={tier:?})"
        );
        let mut z_u = vec![5.0f64; k];
        assert!(
            qp.verify_active_set_candidate(
                &th,
                &ru,
                Some(&ru_f),
                &act,
                &mut z_u,
                true,
                None,
                None,
                None,
                0,
                tier
            ),
            "uncached verifier must certify optimal 9D active set (tier={tier:?})"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

        let mut cache = QueryKktCache::default();
        let mut z_c = vec![5.0f64; k];
        assert!(
            qp.verify_active_set_candidate_cached(
                &th,
                &ru,
                Some(&ru_f),
                &act,
                &mut z_c,
                true,
                None,
                None,
                None,
                0,
                tier,
                &mut cache
            ),
            "cached verifier must certify optimal 9D active set (tier={tier:?})"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
    }

    // 2. Coupled conditioning gate: `min_d / max_m_diag ~ 0.01 > 2e-3` AND `l_inv_ub ~ 9 <= 16`
    //    individually pass, yet `(min_d / max_m_diag) / l_inv_ub^2 ~ 1.2e-4 <= 2e-3` must
    //    cause `prefilter_kkt_f32` to defer to exact f64 even on negative `ru_f`.
    let mut h2 = vec![0.0f64; k * k];
    let mut a2 = vec![0.0f64; k * k];
    for i in 0..k {
        h2[i * k + i] = 1.0;
        a2[i * k + i] = 1.0;
        if i > 0 {
            a2[i * k + (i - 1)] = -1.0;
        }
    }
    // Make last diagonal entry `a2[8,8] = 10.0` so `max_m_diag = 101`, `min_d = 1`,
    // `min_d / max_m_diag ~ 0.01 > 2e-3`, while bidiagonal unit lower factor has `l_inv_ub = 9`.
    a2[8 * k + 8] = 10.0;
    let raw_coupled = MpqpRaw {
        n: k,
        m: k,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h2,
        f: vec![-1.0; k],
        f_th: vec![0.0; k],
        a: a2,
        b: vec![0.0; k],
        b_th: vec![0.0; k],
        thmin: vec![0.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_c = SchurQpCore::try_from_raw(&raw_coupled).expect("SchurQpCore coupled f32");
    let mut ru_f_neg = vec![-1.0f32; qp_c.m_pad8];
    ru_f_neg[0] = 100.0f32; // forces strongly negative f32 multiplier if not gated out
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        assert!(
            qp_c.prefilter_kkt_f32(&act, &ru_f_neg, tier),
            "coupled f32 condition ratio <= 2e-3 must defer to f64 (tier={tier:?})"
        );
    }
}

#[test]
fn test_frozen_param_domain_padding_and_inverted_bounds() {
    // (a) Frozen parameter dimension (`thmin[1] == thmax[1] == 0.0`) with large `f_th[0, 1]`
    //     must receive nonzero domain padding so `lin_inf_lb` / `s_d_lb` cannot overestimate
    //     dual scaling and `well_conditioned_ru` disables fast shortcuts.
    let raw_sd = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![5000.0, 0.0],
        f_th: vec![0.0, -5.0e10, 0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![-1.0, 0.0],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0, 0.0],
        thmax: vec![1.0, 0.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_sd = SchurQpCore::try_from_raw(&raw_sd).expect("SchurQpCore frozen s_d_lb");
    assert!(
        !qp_sd.well_conditioned_ru,
        "frozen parameter dimension with large f_th must disable well_conditioned_ru"
    );
    let th_sd = [0.0, 1.0e-7]; // f + f_th * th == [0.0, 0.0], unconstrained x_u = [0, 0] violates x_0 <= -1
    let mut ru_sd = vec![0.0f64; qp_sd.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_sd.compute_ru(&th_sd, &mut ru_sd, None, &mut vl, &mut vs, tier);
        let mut z_u = [0.0f64; 2];
        assert!(
            !qp_sd.verify_active_set_candidate(
                &th_sd,
                &ru_sd,
                None,
                &[],
                &mut z_u,
                false,
                None,
                None,
                None,
                0,
                tier,
            ),
            "infeasible empty active set must be rejected on uncached path (tier={tier:?})"
        );
        let mut cache = QueryKktCache::default();
        let mut z_c = [0.0f64; 2];
        assert!(
            !qp_sd.verify_active_set_candidate_cached(
                &th_sd,
                &ru_sd,
                None,
                &[],
                &mut z_c,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache,
            ),
            "infeasible empty active set must be rejected on cached path (tier={tier:?})"
        );
        assert!(
            qp_sd.verify_active_set_candidate(
                &th_sd,
                &ru_sd,
                None,
                &[0],
                &mut z_u,
                false,
                None,
                None,
                None,
                0,
                tier,
            ),
            "optimal active set [0] must be certified on uncached path (tier={tier:?})"
        );
        assert!((z_u[0] + 1.0).abs() <= 1e-10 && z_u[1].abs() <= 1e-10);
    }

    // (b) Frozen dimensions with large cancelling `f_th = [0, 2^80, -2^80]` swallow the
    //     `-0.5` violation in floating-point `ru[0]` at `theta = [0, 1e-7, 1e-7]`; domain
    //     padding must mark `well_conditioned_ru == false` and reject infeasible `act = []`.
    let big = 2.0f64.powi(80);
    let raw_cancel = MpqpRaw {
        n: 2,
        m: 1,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![1.0, 0.0],
        f_th: vec![0.0, big, -big, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0],
        b: vec![-1.5],
        b_th: vec![0.0, 0.0, 0.0],
        thmin: vec![-1.0, 0.0, 0.0],
        thmax: vec![1.0, 0.0, 0.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_cancel =
        SchurQpCore::try_from_raw(&raw_cancel).expect("SchurQpCore frozen cancellation");
    assert!(
        !qp_cancel.well_conditioned_ru,
        "frozen cancelling f_th must set well_conditioned_ru = false"
    );
    let th_cancel = [0.0, 1.0e-7, 1.0e-7];
    let mut ru_cancel = vec![0.0f64; qp_cancel.m_pad];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_cancel.compute_ru(&th_cancel, &mut ru_cancel, None, &mut vl, &mut vs, tier);
        assert_eq!(
            ru_cancel[0], 0.0,
            "expected floating-point ru[0] cancellation to mask -0.5 violation"
        );
        let mut z_u = [0.0f64; 2];
        assert!(
            !qp_cancel.verify_active_set_candidate(
                &th_cancel,
                &ru_cancel,
                None,
                &[],
                &mut z_u,
                false,
                None,
                None,
                None,
                0,
                tier,
            ),
            "uncached verifier must reject infeasible act=[] under frozen cancellation (tier={tier:?})"
        );
        let mut cache = QueryKktCache::default();
        let mut z_c = [0.0f64; 2];
        assert!(
            !qp_cancel.verify_active_set_candidate_cached(
                &th_cancel,
                &ru_cancel,
                None,
                &[],
                &mut z_c,
                false,
                None,
                None,
                None,
                0,
                tier,
                &mut cache,
            ),
            "cached verifier must reject infeasible act=[] under frozen cancellation (tier={tier:?})"
        );
        assert!(
            qp_cancel.verify_active_set_candidate(
                &th_cancel,
                &ru_cancel,
                None,
                &[0],
                &mut z_u,
                false,
                None,
                None,
                None,
                0,
                tier,
            ),
            "uncached verifier must certify optimal act=[0] (tier={tier:?})"
        );
        assert!(verify_kkt_orig(&raw_cancel, &th_cancel, &z_u, &[0.5]).max_scaled <= 1e-9);
    }

    // (c) Inverted parameter bounds (`lo > hi`) and extreme wide bounds must disable
    //     `well_conditioned_ru` cleanly without overflow.
    let raw_inv = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![1.0],
        thmax: vec![-1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_inv = SchurQpCore::try_from_raw(&raw_inv).expect("SchurQpCore inverted bounds");
    assert!(
        !qp_inv.well_conditioned_ru,
        "inverted parameter interval lo > hi must set well_conditioned_ru = false"
    );

    let mut raw_wide = raw_inv.clone();
    raw_wide.thmin = vec![-f64::MAX];
    raw_wide.thmax = vec![f64::MAX];
    let qp_wide = SchurQpCore::try_from_raw(&raw_wide).expect("SchurQpCore extreme wide bounds");
    assert!(
        !qp_wide.well_conditioned_ru,
        "overflowing padded parameter bound must set well_conditioned_ru = false"
    );
}

#[test]
fn test_schur_primal_screen_multiplier_error_propagation() {
    // Helper: run the exact f32 LDLT back-substitution used by `prefilter_kkt_f32` to verify
    // that each counterexample genuinely fails `schur_primal_screen_f32` with `lam_err_ub=0.0`.
    fn solve_ldlt_f32_raw(qp: &SchurQpCore, act: &[u32], ru_f: &[f32]) -> Vec<f32> {
        let k = act.len();
        let mut l = vec![0.0f32; k * k];
        let mut d_inv = vec![0.0f32; k];
        let mut v = vec![0.0f32; k];
        let mut y = vec![0.0f32; k];
        let mut lam = vec![0.0f32; k];
        for i in 0..k {
            let ai = act[i] as usize;
            let mi = &qp.m_f32_pad8[ai * qp.m_pad8..(ai + 1) * qp.m_pad8];
            let mut s_diag = mi[ai];
            for j in 0..i {
                let mut s = mi[act[j] as usize];
                for t in 0..j {
                    s -= l[j * k + t] * v[t];
                }
                v[j] = s;
                let lij = s * d_inv[j];
                l[i * k + j] = lij;
                s_diag -= lij * s;
            }
            d_inv[i] = 1.0f32 / s_diag;
            let mut sy = -ru_f[ai];
            for j in 0..i {
                sy -= l[i * k + j] * y[j];
            }
            y[i] = sy;
        }
        for i in (0..k).rev() {
            let mut s = y[i] * d_inv[i];
            for t in (i + 1)..k {
                s -= l[t * k + i] * lam[t];
            }
            lam[i] = s;
        }
        lam
    }

    // (a) f32 regular active-set conditioning (`n=16, m=17, k=16, alpha=150`):
    //     `A[0] = e_0`, `A[i] = 3.8 e_0 + e_i` (i=1..15), `lam* = [1e-6, 0.8, ...]`.
    //     Row 16 is orthogonal to `A[1..15]` with `M[0, 16] = ±150`, amplifying the f32
    //     LDLT cancellation error on `lam[0]` past `-2e-2 * (1 + |ru|) - 1e-4 * abs_sum`.
    {
        let (n, m, p) = (16usize, 17usize, 1usize);
        let act: Vec<u32> = (0..16u32).collect();
        let mut lam_true = vec![0.8f64; m];
        lam_true[0] = 1.0e-6;
        lam_true[16] = 0.0;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut saw_zero_ub_reject = false;
        for &alpha in &[150.0f64, -150.0f64] {
            let mut a = vec![0.0f64; m * n];
            a[0] = 1.0;
            for i in 1..n {
                a[i * n] = 3.8;
                a[i * n + i] = 1.0;
            }
            a[16 * n] = alpha;
            for j in 1..n {
                a[16 * n + j] = -3.8 * alpha;
            }
            let mut z_true = vec![0.0f64; n];
            for i in 0..n {
                for j in 0..n {
                    z_true[j] -= a[i * n + j] * lam_true[i];
                }
            }
            let mut b = vec![0.0f64; m];
            for i in 0..n {
                b[i] = eft_affine_eval(0.0, &a[i * n..(i + 1) * n], &z_true);
            }
            b[16] = eft_affine_eval(0.0, &a[16 * n..17 * n], &z_true);
            let raw = MpqpRaw {
                n,
                m,
                p,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: h.clone(),
                f: vec![0.0; n],
                f_th: vec![0.0; n],
                a,
                b,
                b_th: vec![0.0; m],
                thmin: vec![0.0],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 16D f32 screen");
            assert!(qp.well_conditioned_ru);
            let th = [0.0];
            let mut ru = vec![0.0f64; qp.m_pad];
            let mut ru_f = vec![0.0f32; qp.m_pad8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            for tier in [CpuTier::Scalar, CpuTier::active()] {
                qp.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
                let lam_f = solve_ldlt_f32_raw(&qp, &act, &ru_f);
                if !simd_index::schur_primal_screen_f32(
                    &ru_f,
                    &qp.m_f32_pad8,
                    qp.m_pad8,
                    &act,
                    &lam_f,
                    0.0,
                    0.0,
                    &qp.a_row_l1_f32,
                    tier,
                ) {
                    saw_zero_ub_reject = true;
                }
                assert!(
                    qp.prefilter_kkt_f32(&act, &ru_f, tier),
                    "prefilter_kkt_f32 must not reject optimal 16D active set (alpha={alpha}, tier={tier:?})"
                );
                let mut z_u = vec![5.0f64; n];
                assert!(
                    qp.verify_active_set_candidate(
                        &th,
                        &ru,
                        Some(&ru_f),
                        &act,
                        &mut z_u,
                        true,
                        None,
                        None,
                        None,
                        0,
                        tier,
                    ),
                    "uncached verifier must certify optimal 16D active set (alpha={alpha}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

                let mut cache = QueryKktCache::default();
                let mut z_c = vec![5.0f64; n];
                assert!(
                    qp.verify_active_set_candidate_cached(
                        &th,
                        &ru,
                        Some(&ru_f),
                        &act,
                        &mut z_c,
                        true,
                        None,
                        None,
                        None,
                        0,
                        tier,
                        &mut cache,
                    ),
                    "cached verifier must certify optimal 16D active set (alpha={alpha}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
            }
        }
        assert!(
            saw_zero_ub_reject,
            "at least one sign of 16D inactive row must trip zero-bound f32 primal screen"
        );
    }

    // (b) f32 well-conditioned active set (`n=9, m=10, k=9, cond_f32 ~ 0.123`):
    //     `A[0]=[1,0,0..]`, `A[1]=[0.3,1,0..]`, `A[2]=[0.7,0.4,1..]`, `A[3..8]=e_i`,
    //     `A[9] = ±1e8 * [1, -0.3, -0.58, 0..]`, `lam* = [1e-8, 1, ..., 1]`.
    {
        let (n, m, p) = (9usize, 10usize, 1usize);
        let act: Vec<u32> = (0..9u32).collect();
        let mut lam_true = vec![1.0f64; m];
        lam_true[0] = 1.0e-8;
        lam_true[9] = 0.0;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut saw_zero_ub_reject = false;
        for &scale in &[1.0e8f64, -1.0e8f64] {
            let mut a = vec![0.0f64; m * n];
            a[0] = 1.0;
            a[n] = 0.3;
            a[n + 1] = 1.0;
            a[2 * n] = 0.7;
            a[2 * n + 1] = 0.4;
            a[2 * n + 2] = 1.0;
            for i in 3..n {
                a[i * n + i] = 1.0;
            }
            a[9 * n] = scale;
            a[9 * n + 1] = -0.3 * scale;
            a[9 * n + 2] = -0.58 * scale;
            let mut z_true = vec![0.0f64; n];
            for i in 0..n {
                for j in 0..n {
                    z_true[j] -= a[i * n + j] * lam_true[i];
                }
            }
            let mut b = vec![0.0f64; m];
            for i in 0..m {
                b[i] = eft_affine_eval(0.0, &a[i * n..(i + 1) * n], &z_true);
            }
            let raw = MpqpRaw {
                n,
                m,
                p,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: h.clone(),
                f: vec![0.0; n],
                f_th: vec![0.0; n],
                a,
                b,
                b_th: vec![0.0; m],
                thmin: vec![0.0],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 9D f32 screen");
            assert!(qp.well_conditioned_ru);
            let th = [0.0];
            let mut ru = vec![0.0f64; qp.m_pad];
            let mut ru_f = vec![0.0f32; qp.m_pad8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            for tier in [CpuTier::Scalar, CpuTier::active()] {
                qp.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
                let lam_f = solve_ldlt_f32_raw(&qp, &act, &ru_f);
                if !simd_index::schur_primal_screen_f32(
                    &ru_f,
                    &qp.m_f32_pad8,
                    qp.m_pad8,
                    &act,
                    &lam_f,
                    0.0,
                    0.0,
                    &qp.a_row_l1_f32,
                    tier,
                ) {
                    saw_zero_ub_reject = true;
                }
                assert!(
                    qp.prefilter_kkt_f32(&act, &ru_f, tier),
                    "prefilter_kkt_f32 must not reject well-conditioned 9D active set (scale={scale:e}, tier={tier:?})"
                );
                let mut z_u = vec![5.0f64; n];
                assert!(
                    qp.verify_active_set_candidate(
                        &th,
                        &ru,
                        Some(&ru_f),
                        &act,
                        &mut z_u,
                        true,
                        None,
                        None,
                        None,
                        0,
                        tier,
                    ),
                    "uncached verifier must certify optimal 9D active set (scale={scale:e}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

                let mut cache = QueryKktCache::default();
                let mut z_c = vec![5.0f64; n];
                assert!(
                    qp.verify_active_set_candidate_cached(
                        &th,
                        &ru,
                        Some(&ru_f),
                        &act,
                        &mut z_c,
                        true,
                        None,
                        None,
                        None,
                        0,
                        tier,
                        &mut cache,
                    ),
                    "cached verifier must certify optimal 9D active set (scale={scale:e}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
            }
        }
        assert!(
            saw_zero_ub_reject,
            "at least one sign of 9D 1e8 inactive row must trip zero-bound f32 primal screen"
        );
    }

    // (c) f64 1-ULP multiplier amplification (`n=3, m=4, k=3`):
    //     `A[0]=[1,0,0]`, `A[1]=[0.3,1,0]`, `A[2]=[0.7,0.4,1]`,
    //     `A[3] = ±1e15 * [1, -0.3, -0.58]`, `lam* = [1e-17, 1, 1]`.
    //     1-ULP rounding in `f64` LDLT multiplier `lam[0]` gets amplified by `|M[0, 3]| = 1e15`
    //     into an O(0.1) spurious negative residual that must downgrade to borderline (2) and
    //     certify via exact verification rather than hard-rejecting.
    {
        let (n, m, p) = (3usize, 4usize, 1usize);
        let act = [0u32, 1u32, 2u32];
        let lam_true = [1.0e-17f64, 1.0, 1.0, 0.0];
        let h = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let z_true = [-1.0f64, -1.4, -1.0];
        let mut saw_zero_ub_reject = false;
        for &scale in &[-1.0e15f64, 1.0e15f64] {
            let a = vec![
                1.0,
                0.0,
                0.0,
                0.3,
                1.0,
                0.0,
                0.7,
                0.4,
                1.0,
                scale,
                -0.3 * scale,
                -0.58 * scale,
            ];
            let b = vec![-1.0, -1.7, -2.26, eft_affine_eval(0.0, &a[9..12], &z_true)];
            let raw = MpqpRaw {
                n,
                m,
                p,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: h.clone(),
                f: vec![-1.0e-17, 0.0, 0.0],
                f_th: vec![0.0; n],
                a,
                b,
                b_th: vec![0.0; m],
                thmin: vec![0.0],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 3D f64 1-ULP screen");
            assert!(qp.well_conditioned_ru);
            let th = [0.0];
            let mut ru = vec![0.0f64; qp.m_pad];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            for tier in [CpuTier::Scalar, CpuTier::active()] {
                qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
                let mut lam_chk = [0.0f64; 3];
                let _ = qp
                    .solve_ldlt_f64_with_min_d(&act, &ru, &mut lam_chk)
                    .expect("3D LDLT ok");
                if simd_index::schur_primal_screen_f64(
                    &ru,
                    &qp.m_mat,
                    qp.m_pad,
                    &act,
                    &lam_chk,
                    0.0,
                    0.0,
                    &qp.a_row_l1,
                    tier,
                ) == 0
                {
                    saw_zero_ub_reject = true;
                }
                let mut z_u = [5.0f64; 3];
                assert!(
                    qp.verify_active_set_candidate(
                        &th, &ru, None, &act, &mut z_u, false, None, None, None, 0, tier,
                    ),
                    "uncached verifier must certify optimal 3D active set (scale={scale:e}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

                let mut cache = QueryKktCache::default();
                let mut z_c = [5.0f64; 3];
                assert!(
                    qp.verify_active_set_candidate_cached(
                        &th, &ru, None, &act, &mut z_c, false, None, None, None, 0, tier,
                        &mut cache,
                    ),
                    "cached verifier must certify optimal 3D active set (scale={scale:e}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
            }
        }
        assert!(
            saw_zero_ub_reject,
            "at least one sign of 1e15 inactive row must trip zero-bound f64 primal screen"
        );
    }
}

#[test]
fn test_schur_primal_screen_matrix_formation_error_orthogonal_scale_contrast() {
    let active_tier = CpuTier::active();

    // Helper: raw f32 LDLT multiplier solve matching `prefilter_kkt_f32` to verify zero-bound rejection.
    let solve_ldlt_f32_raw = |qp: &SchurQpCore, act: &[u32], ru_f: &[f32]| -> Vec<f32> {
        let k = act.len();
        let mut l = vec![0.0f32; k * k];
        let mut d_inv = vec![0.0f32; k];
        let mut v = vec![0.0f32; k];
        let mut y = vec![0.0f32; k];
        for i in 0..k {
            let ai = act[i] as usize;
            let mi = &qp.m_f32_pad8[ai * qp.m_pad8..(ai + 1) * qp.m_pad8];
            let mut s_diag = mi[ai];
            for j in 0..i {
                let mut s = mi[act[j] as usize];
                for t in 0..j {
                    s -= l[j * k + t] * v[t];
                }
                v[j] = s;
                let lij = s * d_inv[j];
                l[i * k + j] = lij;
                s_diag -= lij * s;
            }
            d_inv[i] = 1.0f32 / s_diag;
            let mut sy = -ru_f[ai];
            for j in 0..i {
                sy -= l[i * k + j] * y[j];
            }
            y[i] = sy;
        }
        let mut lam = vec![0.0f32; k];
        for i in (0..k).rev() {
            let mut s = y[i] * d_inv[i];
            for t in (i + 1)..k {
                s -= l[t * k + i] * lam[t];
            }
            lam[i] = s;
        }
        lam
    };

    // (a) 2D exact-dyadic 3-4-5 rotated Hessian (`cond_2(H) = 2^10`, non-dyadic `H^-1` with
    //     denominator 625) with exact orthogonal huge-scale inactive row:
    //     `H = 2^-5 * (25 q1 q1^T + 25*2^-10 q2 q2^T)`, `q1 = [3, 4]/5`, `q2 = [-4, 3]/5`,
    //     `a[0] = [3, 4]`, `a[1] = s * [-4, 3]` (`|s| in {1e7, 1e10}`), `z* = [-3, -4]`.
    //     Exact `a[0]^T H^-1 a[1] == 0`, yet even optimal 0.5-ULP EFT-IR `H^-1` rounding leaks
    //     into `m_mat[0, 1]` (~ -9.1e-3 at s = -1e10).
    {
        let e10 = 2.0f64.powi(-10);
        let s32 = 1.0 / 32.0;
        let h00 = (9.0 + 16.0 * e10) * s32;
        let h01 = (12.0 - 12.0 * e10) * s32;
        let h11 = (16.0 + 9.0 * e10) * s32;
        let h = vec![h00, h01, h01, h11];
        let act = [0u32];
        let z_true = [-3.0f64, -4.0];
        let lam_true = [25.0 * s32, 0.0];
        let mut saw_zero_form_err_reject = false;

        for &mag in &[1.0e7f64, 1.0e10f64] {
            for &sgn in &[-1.0f64, 1.0f64] {
                let s = sgn * mag;
                let a = vec![3.0, 4.0, -4.0 * s, 3.0 * s];
                let b = vec![-25.0, 0.0];
                let raw = MpqpRaw {
                    n: 2,
                    m: 2,
                    p: 1,
                    k_th: 0,
                    n_eq: 0,
                    flags: 0,
                    h: h.clone(),
                    f: vec![0.0, 0.0],
                    f_th: vec![0.0, 0.0],
                    a,
                    b,
                    b_th: vec![0.0, 0.0],
                    thmin: vec![0.0],
                    thmax: vec![1.0],
                    ath: Vec::new(),
                    bth: Vec::new(),
                    eq: Vec::new(),
                    meta_json: String::new(),
                };
                let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 2D orthogonal");
                assert!(qp.well_conditioned_ru);
                let th = [0.0];
                let mut ru = vec![0.0f64; qp.m_pad];
                let mut vl = [0u64; 2];
                let mut vs = [0u64; 2];
                for tier in [CpuTier::Scalar, active_tier] {
                    qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
                    let mut lam_chk = [0.0f64; 1];
                    let _ = qp
                        .solve_ldlt_f64_with_min_d(&act, &ru, &mut lam_chk)
                        .expect("2D LDLT ok");
                    if simd_index::schur_primal_screen_f64(
                        &ru,
                        &qp.m_mat,
                        qp.m_pad,
                        &act,
                        &lam_chk,
                        0.0,
                        0.0,
                        &qp.a_row_l1,
                        tier,
                    ) == 0
                    {
                        saw_zero_form_err_reject = true;
                    }
                    let mut z_u = [5.0f64; 2];
                    assert!(
                        qp.verify_active_set_candidate(
                            &th, &ru, None, &act, &mut z_u, false, None, None, None, 0, tier,
                        ),
                        "uncached verifier must certify optimal 2D active set (s={s:e}, tier={tier:?})"
                    );
                    assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);
                    assert!((z_u[0] - z_true[0]).abs() <= 1e-10);
                    assert!((z_u[1] - z_true[1]).abs() <= 1e-10);

                    let mut cache = QueryKktCache::default();
                    let mut z_c = [5.0f64; 2];
                    assert!(
                        qp.verify_active_set_candidate_cached(
                            &th, &ru, None, &act, &mut z_c, false, None, None, None, 0, tier,
                            &mut cache,
                        ),
                        "cached verifier must certify optimal 2D active set (s={s:e}, tier={tier:?})"
                    );
                    assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
                }
            }
        }
        assert!(
            saw_zero_form_err_reject,
            "at least one 2D orthogonal scale-contrast case must trip unguarded f64 primal screen"
        );
    }

    // (b) 4D exact-identity Hessian (`H = I_4`) with non-EFT `m_mat[0, 1]` dot cancellation:
    //     `a[0] = [1, 1, 1, 1]`, `a[1] = ±[2^54, 2, 2, -(2^54 + 4)]`.
    //     Exact `a[0] . a[1] == 0`, yet sequential `fmadd` accumulates `((2^54 + 2) + 2) - (2^54 + 4) = -4.0`.
    {
        let big = (1u64 << 54) as f64;
        let h = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let act = [0u32];
        let z_true = [-1.0f64, -1.0, -1.0, -1.0];
        let lam_true = [1.0f64, 0.0];
        let mut saw_zero_form_err_reject = false;

        for &sgn in &[1.0f64, -1.0f64] {
            let a = vec![
                1.0,
                1.0,
                1.0,
                1.0,
                sgn * big,
                sgn * 2.0,
                sgn * 2.0,
                -sgn * (big + 4.0),
            ];
            let b = vec![-4.0, 0.0];
            let raw = MpqpRaw {
                n: 4,
                m: 2,
                p: 1,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: h.clone(),
                f: vec![0.0; 4],
                f_th: vec![0.0; 4],
                a,
                b,
                b_th: vec![0.0, 0.0],
                thmin: vec![0.0],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 4D dot cancellation");
            assert!(qp.well_conditioned_ru);
            assert!(
                (qp.m_mat[1] - (-4.0 * sgn)).abs() <= 1e-12,
                "expected sequential fmadd m_mat[0,1] = {}, got {}",
                -4.0 * sgn,
                qp.m_mat[1]
            );
            let th = [0.0];
            let mut ru = vec![0.0f64; qp.m_pad];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            for tier in [CpuTier::Scalar, active_tier] {
                qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
                let mut lam_chk = [0.0f64; 1];
                let _ = qp
                    .solve_ldlt_f64_with_min_d(&act, &ru, &mut lam_chk)
                    .expect("4D LDLT ok");
                if simd_index::schur_primal_screen_f64(
                    &ru,
                    &qp.m_mat,
                    qp.m_pad,
                    &act,
                    &lam_chk,
                    0.0,
                    0.0,
                    &qp.a_row_l1,
                    tier,
                ) == 0
                {
                    saw_zero_form_err_reject = true;
                }
                let mut z_u = [5.0f64; 4];
                assert!(
                    qp.verify_active_set_candidate(
                        &th, &ru, None, &act, &mut z_u, false, None, None, None, 0, tier,
                    ),
                    "uncached verifier must certify optimal 4D active set (sgn={sgn}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);
                for j in 0..4 {
                    assert!((z_u[j] - z_true[j]).abs() <= 1e-10);
                }

                let mut cache = QueryKktCache::default();
                let mut z_c = [5.0f64; 4];
                assert!(
                    qp.verify_active_set_candidate_cached(
                        &th, &ru, None, &act, &mut z_c, false, None, None, None, 0, tier,
                        &mut cache,
                    ),
                    "cached verifier must certify optimal 4D active set (sgn={sgn}, tier={tier:?})"
                );
                assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
            }
        }
        assert!(
            saw_zero_form_err_reject,
            "4D dot-cancellation case must trip unguarded f64 primal screen"
        );
    }

    // (c) 12D `prefilter_kkt_f32` (`k = 9 > 8`) embedding the 4D `2^54` dot-cancellation
    //     block in coordinates `0..4`, verifying `prefilter_kkt_f32`, uncached, and cached
    //     paths on both Scalar and AVX2.
    {
        let (n, m, p) = (12usize, 10usize, 1usize);
        let big = (1u64 << 54) as f64;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let act: Vec<u32> = (0..9).map(|i| i as u32).collect();
        let mut a = vec![0.0f64; m * n];
        // Active row 0: [1, 1, 1, 1, 0...]
        for j in 0..4 {
            a[j] = 1.0;
        }
        // Active rows 1..9: e_{4..12}
        for i in 1..9 {
            a[i * n + (i + 3)] = 1.0;
        }
        // Inactive row 9: [2^54, 2, 2, -(2^54 + 4), 0...] (exact dot with row 0 is 0, fmadd gives -4.0)
        a[9 * n] = big;
        a[9 * n + 1] = 2.0;
        a[9 * n + 2] = 2.0;
        a[9 * n + 3] = -(big + 4.0);

        let mut z_true = vec![-1.0f64; n];
        for zj in z_true.iter_mut().skip(4) {
            *zj = -1.0;
        }
        let mut lam_true = vec![1.0f64; m];
        lam_true[9] = 0.0;
        let mut b = vec![-1.0f64; m];
        b[0] = -4.0;
        b[9] = 0.0;

        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f: vec![0.0; n],
            f_th: vec![0.0; n],
            a,
            b,
            b_th: vec![0.0; m],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 12D f32 dot cancel");
        assert!(qp.well_conditioned_ru);
        let th = [0.0];
        let mut ru = vec![0.0f64; qp.m_pad];
        let mut ru_f = vec![0.0f32; qp.m_pad8];
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        let mut saw_zero_f32_reject = false;
        for tier in [CpuTier::Scalar, active_tier] {
            qp.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
            let lam_f = solve_ldlt_f32_raw(&qp, &act, &ru_f);
            if !simd_index::schur_primal_screen_f32(
                &ru_f,
                &qp.m_f32_pad8,
                qp.m_pad8,
                &act,
                &lam_f,
                0.0,
                0.0,
                &qp.a_row_l1_f32,
                tier,
            ) {
                saw_zero_f32_reject = true;
            }
            assert!(
                qp.prefilter_kkt_f32(&act, &ru_f, tier),
                "prefilter_kkt_f32 must defer on 12D Schur formation error (tier={tier:?})"
            );
            let mut z_u = vec![5.0f64; n];
            assert!(
                qp.verify_active_set_candidate(
                    &th,
                    &ru,
                    Some(&ru_f),
                    &act,
                    &mut z_u,
                    true,
                    None,
                    None,
                    None,
                    0,
                    tier,
                ),
                "uncached verifier must certify 12D active set (tier={tier:?})"
            );
            assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

            let mut cache = QueryKktCache::default();
            let mut z_c = vec![5.0f64; n];
            assert!(
                qp.verify_active_set_candidate_cached(
                    &th,
                    &ru,
                    Some(&ru_f),
                    &act,
                    &mut z_c,
                    true,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                ),
                "cached verifier must certify 12D active set (tier={tier:?})"
            );
            assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
        }
        assert!(
            saw_zero_f32_reject,
            "12D dot-cancellation case must trip unguarded f32 primal screen"
        );
    }

    // (d) Equality-eliminated (`n_eq = 1`, `n = 5`) Schur formation error case:
    //     equality `z_4 == 0`, active `a[1] = [1, 1, 1, 1, 0]`, inactive `a[2] = [2^54, 2, 2, -(2^54+4), 0]`.
    {
        let big = (1u64 << 54) as f64;
        let n = 5usize;
        let m = 3usize;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let a = vec![
            0.0,
            0.0,
            0.0,
            0.0,
            1.0, // row 0 (eq): z4 == 0
            1.0,
            1.0,
            1.0,
            1.0,
            0.0, // row 1 (active)
            big,
            2.0,
            2.0,
            -(big + 4.0),
            0.0, // row 2 (inactive)
        ];
        let raw = MpqpRaw {
            n,
            m,
            p: 1,
            k_th: 0,
            n_eq: 1,
            flags: 0,
            h,
            f: vec![0.0; n],
            f_th: vec![0.0; n],
            a,
            b: vec![0.0, -4.0, 0.0],
            b_th: vec![0.0; m],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };
        let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore 5D eq dot cancel");
        assert!(qp.well_conditioned_ru);
        let act = [1u32];
        let lam_true = [0.0f64, 1.0, 0.0];
        let th = [0.0];
        let mut ru = vec![0.0f64; qp.m_pad];
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        for tier in [CpuTier::Scalar, active_tier] {
            qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
            let mut z_u = vec![5.0f64; n];
            assert!(
                qp.verify_active_set_candidate(
                    &th, &ru, None, &act, &mut z_u, false, None, None, None, 0, tier,
                ),
                "uncached verifier must certify equality-eliminated active set (tier={tier:?})"
            );
            assert!(verify_kkt_orig(&raw, &th, &z_u, &lam_true).max_scaled <= 1e-9);

            let mut cache = QueryKktCache::default();
            let mut z_c = vec![5.0f64; n];
            assert!(
                qp.verify_active_set_candidate_cached(
                    &th, &ru, None, &act, &mut z_c, false, None, None, None, 0, tier, &mut cache,
                ),
                "cached verifier must certify equality-eliminated active set (tier={tier:?})"
            );
            assert!(verify_kkt_orig(&raw, &th, &z_c, &lam_true).max_scaled <= 1e-9);
        }
    }
}

#[test]
fn test_banach_invert_sym_pd_20d_dense_well_conditioned_vs_ill_conditioned() {
    // 1. Well-conditioned 20D dense SPD Hessian with off-diagonal coupling whose Cholesky
    //    M-matrix recursion severely overestimates `||L^{-1}||_inf` (false-positive `< 1e-4`),
    //    while exact Banach certification recovers the true `1 / kappa_inf(H) >= 1e-3` and
    //    106-bit EFT-IR keeps `well_conditioned_ru == true`.
    let n = 20usize;
    let p = 4usize;
    let m = 2 * n;
    let mut h_dense = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            // Gram-like correlated SPD matrix: H = 0.05 I + G^T G with G_{ki} = 0.45^(|k-i|).
            let mut s = if i == j { 0.05 } else { 0.0 };
            for k in 0..n {
                let gi = 0.45f64.powi((k as i32 - i as i32).abs());
                let gj = 0.45f64.powi((k as i32 - j as i32).abs());
                s += gi * gj;
            }
            h_dense[i * n + j] = s;
        }
    }
    let mut a_box = vec![0.0f64; m * n];
    for i in 0..n {
        a_box[i * n + i] = 1.0;
        a_box[(n + i) * n + i] = -1.0;
    }
    let mut f_th = vec![0.0f64; n * p];
    for i in 0..n {
        f_th[i * p + (i % p)] = -1.0;
    }
    let raw_good = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h_dense,
        f: vec![0.1; n],
        f_th,
        a: a_box.clone(),
        b: vec![0.5; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_good = SchurQpCore::try_from_raw(&raw_good).expect("20D dense SPD SchurQpCore");
    assert!(
        qp_good.h_cond_ratio >= 1e-3,
        "Banach certification must not suffer M-matrix explosion on well-conditioned 20D SPD (got {:e})",
        qp_good.h_cond_ratio
    );
    assert!(
        qp_good.well_conditioned_ru,
        "well-conditioned 20D dense SPD problem must keep well_conditioned_ru == true"
    );
    // Verify unconstrained active set certifies identically on Scalar and active SIMD tiers.
    let th_zero = [0.0f64; 4];
    let mut ru = vec![0.0f64; qp_good.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_good.compute_ru(&th_zero, &mut ru, None, &mut vl, &mut vs, tier);
        let mut z_out = vec![0.0f64; n];
        assert!(qp_good.verify_active_set_candidate(
            &th_zero,
            &ru,
            None,
            &[],
            &mut z_out,
            false,
            None,
            None,
            None,
            0,
            tier
        ));
        let lam_zero = vec![0.0f64; m];
        assert!(verify_kkt_orig(&raw_good, &th_zero, &z_out, &lam_zero).max_scaled <= 1e-12);
    }

    // 2. Truly ill-conditioned 20D bidiagonal SPD (`L_{ii}=1, L_{i,i-1}=-1.35`, kappa_2 >> 1e5)
    //    must still fail closed (`h_cond_ratio < 1e-4`, `well_conditioned_ru == false`).
    let mut l_ill = vec![0.0f64; n * n];
    for i in 0..n {
        l_ill[i * n + i] = 1.0;
        if i > 0 {
            l_ill[i * n + (i - 1)] = -1.35;
        }
    }
    let mut h_ill = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f64;
            for k in 0..n {
                s += l_ill[i * n + k] * l_ill[j * n + k];
            }
            h_ill[i * n + j] = s;
        }
    }
    let raw_ill = MpqpRaw {
        h: h_ill,
        ..raw_good.clone()
    };
    let qp_ill = SchurQpCore::try_from_raw(&raw_ill).expect("20D ill-conditioned SchurQpCore");
    assert!(
        qp_ill.h_cond_ratio < 1e-4 && !qp_ill.well_conditioned_ru,
        "ill-conditioned 20D bidiagonal SPD must fail closed (h_cond_ratio={:e})",
        qp_ill.h_cond_ratio
    );

    // 3. Large offline cancellation (`f = -1e8`, `b = 1e8 + 1` so `ru0 = 1.0` after 1e8 cancel)
    //    must still fail closed (`well_conditioned_ru == false`) via `max_ru_pre_abs` / `dx_offline_ub`.
    let raw_cancel = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![-1.0e8, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![1.0e8 + 1.0, 1.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_cancel = SchurQpCore::try_from_raw(&raw_cancel).expect("large cancel SchurQpCore");
    assert!(
        !qp_cancel.well_conditioned_ru,
        "1e8 offline cancellation must fail closed to well_conditioned_ru == false"
    );
}

#[test]
fn test_online_x_slice_rounding_primal_projection_fail_closed() {
    // Exact dyadic counterexample (`n = 3, m = 1, p = 2000, n_eq = 0`, `H = 2^28 I_3`):
    // EFT `ru` cancels near 0 (`max_ru_est ~ 3.6e-9`) and `lin_inf_lb` scales down `x_err_ub`,
    // yet non-EFT online evaluation of `x_slice` accumulates `a_0^T (x_slice - x_u*) = 1.82e-9 > 1e-9`.
    // The `term_x_on = (p + 2) * eps * sum_k |a_ik| * xe_online[k]` term in `max_ru_err_exact`
    // must force `well_conditioned_ru == false` and prevent false KKT certification.
    let n = 3usize;
    let m = 1usize;
    let p = 2000usize;
    let h_scale = (1u64 << 28) as f64;
    let delta = 2.0f64.powi(-42) + 2.0f64.powi(-60);
    let c2 = 2048.0 + 2000.0 * 2.0f64.powi(-41);

    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = h_scale;
    }
    let f = vec![9000.0 * h_scale, -2048.0 * h_scale, c2 * h_scale];
    let mut f_th = vec![0.0f64; n * p];
    for j in 0..p {
        f_th[p + j] = -delta * h_scale;
        f_th[2 * p + j] = -delta * h_scale;
    }
    let a = vec![0.0, 2.0, 2.0];
    let b = vec![-4000.0 * 2.0f64.powi(-41)];
    let mut b_th = vec![0.0f64; m * p];
    b_th[0] = 8000.0 * delta;

    let raw = MpqpRaw {
        n,
        m,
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
        thmin: vec![0.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let qp = SchurQpCore::try_from_raw(&raw).expect("p=2000 SchurQpCore");
    assert!(
        !qp.well_conditioned_ru,
        "projected online x_slice rounding error (> 1e-12) must disable well_conditioned_ru"
    );

    let th = vec![1.0f64; p];
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
        let mut z_u = vec![0.0f64; n];
        if qp.verify_active_set_candidate(
            &th,
            &ru,
            None,
            &[],
            &mut z_u,
            false,
            None,
            None,
            None,
            0,
            tier,
        ) {
            let kr = verify_kkt_orig(&raw, &th, &z_u, &[0.0]).max_scaled;
            assert!(
                kr <= 1e-9,
                "uncached verifier falsely certified KKT > 1e-9 ({kr:e}) on {tier:?}"
            );
        }
        let mut cache = QueryKktCache::default();
        let mut z_c = vec![0.0f64; n];
        if qp.verify_active_set_candidate_cached(
            &th,
            &ru,
            None,
            &[],
            &mut z_c,
            false,
            None,
            None,
            None,
            0,
            tier,
            &mut cache,
        ) {
            let kr = verify_kkt_orig(&raw, &th, &z_c, &[0.0]).max_scaled;
            assert!(
                kr <= 1e-9,
                "cached verifier falsely certified KKT > 1e-9 ({kr:e}) on {tier:?}"
            );
        }
    }
}

#[test]
fn test_ldlt_banach_cert_eliminates_m_matrix_overestimation_on_16d_schur() {
    // 1. 16D dense correlated Schur M_{WW} = A H^{-1} A^T with moderate true kappa_inf ~ 200
    //    whose O(k^2) M-matrix recursion severely overestimates ||L^{-1}||_inf (cond_raw < 1e-6),
    //    whereas exact Banach certification recovers cond_ratio >= 1e-4 and tight inv_norm_ub.
    let n = 16usize;
    let m = 16usize;
    let p = 1usize;
    let mut h = vec![0.0f64; n * n];
    let mut a = vec![0.0f64; m * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
        for j in 0..n {
            a[i * n + j] = 0.65f64.powi((i as i32 - j as i32).abs());
        }
        a[i * n + i] += 0.15;
    }
    // Construct strictly dual-feasible RHS `b_good = -M * lam_true` for `lam_true = [0.1; 16]`,
    // so `z* = -A^T lam_true` and all 16 constraints are strictly active with `lam_i* = 0.1 > 0`.
    let lam_true = vec![0.1f64; m];
    let mut z_star = vec![0.0f64; n];
    for i in 0..m {
        for j in 0..n {
            z_star[j] -= a[i * n + j] * lam_true[i];
        }
    }
    let mut b_good = vec![0.0f64; m];
    for i in 0..m {
        let mut s = 0.0f64;
        for j in 0..n {
            s += a[i * n + j] * z_star[j];
        }
        b_good[i] = s;
    }
    let raw_good = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h.clone(),
        f: vec![0.0; n],
        f_th: vec![0.0; n * p],
        a,
        b: b_good.clone(),
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_good = SchurQpCore::try_from_raw(&raw_good).expect("16D SchurQpCore");
    assert!(qp_good.well_conditioned_ru);
    let act: Vec<u32> = (0..m as u32).collect();

    // Independently verify M-matrix raw estimate actually falls below 1e-6 on this matrix,
    // proving the Banach branch was genuinely exercised (prevents false-pass regressions).
    let mut l_chk = vec![0.0f64; m * m];
    let mut d_chk = vec![0.0f64; m];
    let mut v_chk = vec![0.0f64; m];
    let mut v_inv = vec![1.0f64; m];
    let mut min_d = f64::INFINITY;
    let mut max_diag = 0.0f64;
    for i in 0..m {
        let m_diag = qp_good.m_mat[i * qp_good.m_pad + i];
        let mut s_diag = m_diag;
        let mut vi = 1.0f64;
        for j in 0..i {
            let mut s = qp_good.m_mat[i * qp_good.m_pad + j];
            for t in 0..j {
                s -= l_chk[j * m + t] * v_chk[t];
            }
            v_chk[j] = s;
            let lij = s / d_chk[j];
            l_chk[i * m + j] = lij;
            s_diag -= lij * s;
            vi += lij.abs() * v_inv[j];
        }
        d_chk[i] = s_diag;
        v_inv[i] = vi;
        min_d = min_d.min(s_diag);
        max_diag = max_diag.max(m_diag);
    }
    let l_inv_mmat = v_inv.iter().copied().fold(1.0f64, f64::max);
    let cond_mmat = (min_d / max_diag) / (l_inv_mmat * l_inv_mmat);
    let inv_mmat = (m as f64) * (l_inv_mmat * l_inv_mmat) / min_d;
    assert!(
        cond_mmat < 1e-6,
        "precondition failed: expected M-matrix cond_raw < 1e-6, got {cond_mmat:e}"
    );

    let mut ru = vec![0.0f64; qp_good.m_pad];
    ru[..m].copy_from_slice(&b_good);
    let mut lam_u = vec![0.0f64; m];
    let mut lam_c = vec![0.0f64; m];
    let mut cache = QueryKktCache::default();
    let (_, _, cr_u, _, inv_u) = qp_good
        .solve_ldlt_f64_with_min_d(&act, &ru, &mut lam_u)
        .expect("uncached LDLT succeeds");
    let (_, _, cr_c, _, inv_c) = qp_good
        .solve_ldlt_f64_cached_with_min_d(&act, &ru, &mut lam_c, &mut cache)
        .expect("cached LDLT succeeds");
    assert!(
        cr_u >= 1e-4 && cr_c >= 1e-4,
        "Banach LDLT cert must recover true conditioning on 16D correlated M (cr_u={cr_u:e}, cr_c={cr_c:e})"
    );
    assert!(
        inv_u < 1e-3 * inv_mmat && inv_u >= 1.0,
        "Banach inv_norm_ub ({inv_u:e}) must be orders of magnitude tighter than M-matrix ({inv_mmat:e})"
    );
    assert!((cr_u - cr_c).abs() <= 1e-15 && (inv_u - inv_c).abs() <= 1e-12 * inv_u);
    for i in 0..m {
        assert!(
            (lam_u[i] - lam_true[i]).abs() <= 1e-11 && (lam_c[i] - lam_true[i]).abs() <= 1e-11,
            "LDLT multiplier mismatch at i={i}: lam_u={} lam_c={}",
            lam_u[i],
            lam_c[i]
        );
    }

    // End-to-end active-set certification across Scalar and SIMD tiers.
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    let mut ru_q = vec![0.0f64; qp_good.m_pad];
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp_good.compute_ru(&[0.0], &mut ru_q, None, &mut vl, &mut vs, tier);
        let mut z_u = vec![0.0f64; n];
        let mut z_c = vec![0.0f64; n];
        let mut qcache = QueryKktCache::default();
        assert!(qp_good.verify_active_set_candidate(
            &[0.0],
            &ru_q,
            None,
            &act,
            &mut z_u,
            false,
            None,
            None,
            None,
            0,
            tier,
        ));
        assert!(qp_good.verify_active_set_candidate_cached(
            &[0.0],
            &ru_q,
            None,
            &act,
            &mut z_c,
            false,
            None,
            None,
            None,
            0,
            tier,
            &mut qcache,
        ));
        assert!(verify_kkt_orig(&raw_good, &[0.0], &z_u, &lam_true).max_scaled <= 1e-9);
        assert!(verify_kkt_orig(&raw_good, &[0.0], &z_c, &lam_true).max_scaled <= 1e-9);
    }

    // 2. Truly ill-conditioned 16D bidiagonal A (L_{ii}=1, L_{i,i-1}=-1.5, true kappa > 1e6)
    //    must stay strictly below 1e-6 under Banach certification too.
    let mut a_ill = vec![0.0f64; m * n];
    for i in 0..n {
        a_ill[i * n + i] = 1.0;
        if i > 0 {
            a_ill[i * n + (i - 1)] = -1.5;
        }
    }
    let raw_ill = MpqpRaw {
        a: a_ill,
        ..raw_good
    };
    let qp_ill = SchurQpCore::try_from_raw(&raw_ill).expect("16D ill SchurQpCore");
    let (_, _, cr_ill_u, _, _) = qp_ill
        .solve_ldlt_f64_with_min_d(&act, &ru, &mut lam_u)
        .expect("ill uncached LDLT succeeds");
    let (_, _, cr_ill_c, _, _) = qp_ill
        .solve_ldlt_f64_cached_with_min_d(&act, &ru, &mut lam_c, &mut cache)
        .expect("ill cached LDLT succeeds");
    assert!(
        cr_ill_u < 1e-6 && cr_ill_c < 1e-6,
        "truly ill-conditioned 16D bidiagonal M must stay < 1e-6 (cr_ill_u={cr_ill_u:e}, cr_ill_c={cr_ill_c:e})"
    );

    // 3. Verify bit-exact symmetry of `SchurQpCore::m_mat` even with correlated non-identity H
    //    and extreme row-scale contrast, plus direct negative tests on `banach_certify_ldlt_bounds`.
    for i in 0..m {
        for j in (i + 1)..m {
            assert_eq!(
                qp_good.m_mat[i * qp_good.m_pad + j],
                qp_good.m_mat[j * qp_good.m_pad + i],
                "SchurQpCore::m_mat must be bit-exact symmetric at ({i}, {j})"
            );
        }
    }
    {
        let h_corr = vec![4.0, 1.3, 0.7, 1.3, 3.0, 0.9, 0.7, 0.9, 2.5];
        let a_scale = vec![1e-4, 2e-4, -3e-4, 1e4, -2e4, 5e3];
        let raw_sym = MpqpRaw {
            n: 3,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: h_corr,
            f: vec![0.0; 3],
            f_th: vec![0.0; 3],
            a: a_scale,
            b: vec![1.0, 1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp_sym = SchurQpCore::try_from_raw(&raw_sym).expect("scale-contrast SchurQpCore");
        assert_eq!(
            qp_sym.m_mat[1], qp_sym.m_mat[qp_sym.m_pad],
            "scale-contrast non-identity H m_mat must be bit-exact symmetric"
        );
        assert_eq!(
            qp_sym.m_f32_pad8[1], qp_sym.m_f32_pad8[qp_sym.m_pad8],
            "scale-contrast m_f32_pad8 must be bit-exact symmetric"
        );
    }
    let d_inv_2 = [1.0f64, 1.0];
    let l_2 = [0.0f64; 4];
    let m_asym = [1.0, 1e-8, 0.0, 1.0];
    assert!(
        banach_certify_ldlt_bounds(&m_asym, 2, &[0, 1], &l_2, &d_inv_2).is_none(),
        "asymmetric M_WW with asym_ub * inv_norm_ub > 1e-12 must fail closed"
    );
    let m_nan = [1.0, f64::NAN, 0.0, 1.0];
    assert!(
        banach_certify_ldlt_bounds(&m_nan, 2, &[0, 1], &l_2, &d_inv_2).is_none(),
        "NaN M_WW must fail closed"
    );
}

#[test]
fn test_n_eq_symmetry_dual_branch_and_h_inv_symmetrization() {
    // Non-identity correlated SPD H (`n = 4, m = 4, n_eq = 1, p = 1`) with large row-scale
    // contrast across inequalities so off-diagonal symmetrization exercises BOTH `use_ij = true`
    // (`b_ij <= b_ji`) and `use_ij = false` (`b_ij > b_ji`) branches while keeping `is_eq`
    // rows/columns identically zero and `|M_ij - M_ij_exact| <= min(b_ij, b_ji)`.
    let n = 4usize;
    let m = 4usize;
    let h = vec![
        10.0, 1.3, 0.4, 0.2, // row 0: stiff direction -> small H_tilde_00
        1.3, 2.0, 0.5, 0.1, // row 1
        0.4, 0.5, 0.5, 0.15, // row 2: soft direction -> large H_tilde_22
        0.2, 0.1, 0.15, 4.0, // row 3
    ];
    let (h_inv, h_cr, _, _) = invert_sym_pd(n, &h).expect("invert_sym_pd 4x4");
    assert!(h_cr >= 1e-2);
    for i in 0..n {
        for j in (i + 1)..n {
            assert_eq!(
                h_inv[i * n + j].to_bits(),
                h_inv[j * n + i].to_bits(),
                "invert_sym_pd must produce bit-exact symmetric inverse at ({i}, {j})"
            );
        }
    }

    let a = vec![
        0.2, -0.3, 0.1, 1.0, // row 0 (eq)
        0.0, 0.0, 1.0e-3, 0.0, // row 1 (ineq, soft direction, small scale -> large g_inf/l1)
        1.0e3, 0.0, 0.0, 0.0, // row 2 (ineq, stiff direction, large scale -> small g_inf/l1)
        0.1, 0.5, 10.0, -0.2, // row 3 (ineq, soft direction, medium scale -> large g_inf/l1)
    ];
    let raw = MpqpRaw {
        n,
        m,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h,
        f: vec![0.0; n],
        f_th: vec![0.0; n],
        a: a.clone(),
        b: vec![0.0, 1.0, 1.0, 1.0],
        b_th: vec![0.0; m],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore n_eq=1 sym");
    assert!(qp.well_conditioned_h);
    assert_eq!(qp.g_max_abs, 0.0);
    assert!(qp.g_stat_err.is_infinite());
    assert!(qp.xe_stat_err.is_infinite());

    // Confirm both `use_ij = false` (`(1, 2)`) and `use_ij = true` (`(2, 3)`) branches are hit!
    let b_12 = qp.g_err_ub[1] * qp.a_row_l1[2];
    let b_21 = qp.g_err_ub[2] * qp.a_row_l1[1];
    let b_23 = qp.g_err_ub[2] * qp.a_row_l1[3];
    let b_32 = qp.g_err_ub[3] * qp.a_row_l1[2];
    assert!(
        b_12 > b_21 && b_23 < b_32,
        "expected both use_ij=false (b_12={b_12:e} > b_21={b_21:e}) and use_ij=true (b_23={b_23:e} < b_32={b_32:e})"
    );

    // Bit-exact symmetry of m_mat and m_f32_pad8 + exact zero on equality row/col 0.
    for i in 0..m {
        assert_eq!(qp.m_mat[i].to_bits(), 0.0f64.to_bits());
        assert_eq!(qp.m_mat[i * qp.m_pad].to_bits(), 0.0f64.to_bits());
        assert_eq!(qp.m_f32_pad8[i].to_bits(), 0.0f32.to_bits());
        assert_eq!(qp.m_f32_pad8[i * qp.m_pad8].to_bits(), 0.0f32.to_bits());
        for j in (i + 1)..m {
            assert_eq!(
                qp.m_mat[i * qp.m_pad + j].to_bits(),
                qp.m_mat[j * qp.m_pad + i].to_bits(),
                "m_mat must be bit-exact symmetric at ({i}, {j})"
            );
            assert_eq!(
                qp.m_f32_pad8[i * qp.m_pad8 + j].to_bits(),
                qp.m_f32_pad8[j * qp.m_pad8 + i].to_bits(),
                "m_f32_pad8 must be bit-exact symmetric at ({i}, {j})"
            );
        }
    }

    // Verify `|m_mat[i, j] - a_i^T H_tilde a_j| <= min(b_ij, b_ji)` via 106-bit saddle reference.
    let d_s = n + 1;
    let mut kmat = vec![0.0f64; d_s * d_s];
    qp.fill_saddle_kkt(&[0usize], &mut kmat);
    let mut rhs = vec![0.0f64; d_s];
    let mut sol = vec![0.0f64; d_s];
    for j in 1..m {
        rhs[..n].copy_from_slice(&a[j * n..(j + 1) * n]);
        rhs[n] = 0.0;
        assert!(solve_linear_pivoted_ir(&kmat, &rhs, d_s, &mut sol));
        for i in 1..m {
            let m_exact = eft_dot_value(&a[i * n..(i + 1) * n], &sol[..n]);
            let err = (qp.m_mat[i * qp.m_pad + j] - m_exact).abs();
            let bound = (qp.g_err_ub[i] * qp.a_row_l1[j]).min(qp.g_err_ub[j] * qp.a_row_l1[i]);
            assert!(
                err <= bound,
                "m_mat[{i},{j}] error {err:e} exceeds min(b_ij, b_ji) = {bound:e}"
            );
        }
    }

    // Ill-conditioned equality Schur (`M_e` nearly singular) must fail closed on `g_err_ub`
    // (`h_tilde_err_factor` incorporates `me_inv_err_inf_ub` and Banach `alpha`).
    let raw_ill_eq = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 2,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0e3, 0.0, 1.0e3, 1.0e-4, 0.0, 1.0],
        b: vec![0.0, 0.0, 1.0],
        b_th: vec![0.0; 3],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let qp_ill_eq = SchurQpCore::try_from_raw(&raw_ill_eq).expect("SchurQpCore ill eq");
    assert!(!qp_ill_eq.well_conditioned_h);
    assert!(
        qp_ill_eq.g_err_ub[2].is_infinite() || qp_ill_eq.g_err_ub[2] > 1.0e-5,
        "ill-conditioned M_e must fail closed or reflect large error bound (got {:e})",
        qp_ill_eq.g_err_ub[2]
    );
}

#[test]
fn test_fast_accept_guard_blocks_large_m_form_err_scale() {
    // Well-conditioned 2D problem where all other fast-accept terms (`stat_ub`, `LDL^T` residual,
    // `prim_inact_round`) are <= 2.5e-11, isolating the guard
    // `m_form_err_scale.is_finite() && (m_form_err_scale * self.a_inf_norm) <= 2.5e-10`
    // as well as `g_stat_err` / `xe_stat_err` non-finite and budget guards.
    let raw = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![-1.0, 2.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp = SchurQpCore::try_from_raw(&raw).expect("SchurQpCore fast-accept");
    assert!(qp.well_conditioned_ru);
    let th = [0.0];
    let act = [0u32];
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);

    // 1. Baseline: tiny `m_form_err_scale * a_inf_norm << 2.5e-10` uses fast-accept (no KKT cache fill).
    let mut cache_fast = QueryKktCache::default();
    let mut z_fast = [0.0f64; 2];
    assert!(qp.verify_active_set_candidate_cached(
        &th,
        &ru,
        None,
        &act,
        &mut z_fast,
        false,
        None,
        None,
        None,
        0,
        CpuTier::Scalar,
        &mut cache_fast,
    ));
    assert!(
        !cache_fast.fast_ready,
        "baseline tiny m_form_err_scale should take fast-accept without KKT cache"
    );

    // 2. Elevated `g_err_ub[0] = 3e-10` (`m_form_err_scale * a_inf_norm = 3e-10 > 2.5e-10`) MUST
    //    disable the no-KKT fast-accept bypass and force full KKT verification (`fast_ready == true`).
    let mut qp_guarded = qp.clone();
    qp_guarded.g_err_ub[0] = 3.0e-10;
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        let mut cache_g = QueryKktCache::default();
        let mut z_g = [0.0f64; 2];
        assert!(qp_guarded.verify_active_set_candidate_cached(
            &th,
            &ru,
            None,
            &act,
            &mut z_g,
            false,
            None,
            None,
            None,
            0,
            tier,
            &mut cache_g,
        ));
        assert!(
            cache_g.fast_ready,
            "m_form_err_scale * a_inf_norm > 2.5e-10 must disable fast-accept bypass on tier={tier:?}"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_g, &[1.0, 0.0]).max_scaled <= 1e-12);
    }

    // 3. Elevated or non-finite `g_stat_err` / `xe_stat_err` (`sd_lb = 2.0`, so `6e-10 / 2 = 3e-10 > 2.5e-10`)
    //    must also disable fast-accept and force full KKT verification.
    let mut qp_gstat = qp.clone();
    qp_gstat.g_stat_err = 6.0e-10;
    let mut qp_xestat = qp.clone();
    qp_xestat.xe_stat_err = 6.0e-10;
    let mut qp_gstat_inf = qp.clone();
    qp_gstat_inf.g_stat_err = f64::INFINITY;
    for (label, qp_bad) in [
        ("g_stat_err=6e-10", &qp_gstat),
        ("xe_stat_err=6e-10", &qp_xestat),
        ("g_stat_err=+Inf", &qp_gstat_inf),
    ] {
        let mut cache_b = QueryKktCache::default();
        let mut z_b = [0.0f64; 2];
        assert!(qp_bad.verify_active_set_candidate_cached(
            &th,
            &ru,
            None,
            &act,
            &mut z_b,
            false,
            None,
            None,
            None,
            0,
            CpuTier::Scalar,
            &mut cache_b,
        ));
        assert!(
            cache_b.fast_ready,
            "{label} must disable fast-accept bypass"
        );
        assert!(verify_kkt_orig(&raw, &th, &z_b, &[1.0, 0.0]).max_scaled <= 1e-12);
    }

    // 4. Non-finite `g_err_ub[0]` must also fail closed out of fast-accept and reject a tampered
    //    infeasible problem whose raw `ru` looks strictly interior (`p_state == 1`).
    let mut qp_infeas = qp.clone();
    qp_infeas.g_err_ub[0] = f64::INFINITY;
    qp_infeas.raw.b[1] = -1.0e-5; // z = [-1, 0] violates z_1 <= -1e-5!
    let mut cache_inf = QueryKktCache::default();
    let mut z_inf = [0.0f64; 2];
    assert!(
        !qp_infeas.verify_active_set_candidate_cached(
            &th,
            &ru,
            None,
            &act,
            &mut z_inf,
            false,
            None,
            None,
            None,
            0,
            CpuTier::Scalar,
            &mut cache_inf,
        ),
        "non-finite m_form_err_scale must block fast-accept so full KKT rejects infeasible candidate"
    );
    assert!(cache_inf.fast_ready);
}

#[test]
fn test_banach_certify_ldlt_bounds_edge_cases() {
    // 1. k = 0 -> None.
    assert!(banach_certify_ldlt_bounds(&[1.0], 1, &[], &[], &[]).is_none());

    // 2. k = 1 valid scalar SPD.
    let (cr1, inv1) = banach_certify_ldlt_bounds(&[4.0], 1, &[0], &[0.0], &[0.25])
        .expect("k=1 Banach certification");
    assert!(cr1 > 0.99 && cr1 <= 1.0, "k=1 cond_ratio={cr1:e}");
    assert!(
        (0.25..=0.25 * (1.0 + 1e-12)).contains(&inv1),
        "k=1 inv_norm_ub={inv1:e}"
    );

    // 3. k = 32 tridiagonal diagonally-dominant SPD (`M_ii = 4, M_{i,i+-1} = 0.5`).
    let k32 = 32usize;
    let mut m32 = vec![0.0f64; k32 * k32];
    for i in 0..k32 {
        m32[i * k32 + i] = 4.0;
        if i > 0 {
            m32[i * k32 + (i - 1)] = 0.5;
            m32[(i - 1) * k32 + i] = 0.5;
        }
    }
    let mut l32 = vec![0.0f64; k32 * k32];
    let mut d_inv32 = vec![0.0f64; k32];
    let mut v32 = vec![0.0f64; k32];
    for i in 0..k32 {
        let mut s_diag = m32[i * k32 + i];
        for j in 0..i {
            let mut s = m32[i * k32 + j];
            for t in 0..j {
                s -= l32[j * k32 + t] * v32[t];
            }
            v32[j] = s;
            let lij = s * d_inv32[j];
            l32[i * k32 + j] = lij;
            s_diag -= lij * s;
        }
        d_inv32[i] = 1.0 / s_diag;
    }
    let act32: Vec<u32> = (0..k32 as u32).collect();
    let (cr32, inv32) = banach_certify_ldlt_bounds(&m32, k32, &act32, &l32, &d_inv32)
        .expect("k=32 Banach certification");
    assert!(
        cr32 > 0.1 && cr32 <= 1.0 && inv32 > 0.2 && inv32 < 1.0,
        "k=32 unexpected bounds: cr={cr32:e}, inv={inv32:e}"
    );

    // 4. k = 33 exceeds stack cap -> None.
    let k33 = 33usize;
    let mut m33 = vec![0.0f64; k33 * k33];
    for i in 0..k33 {
        m33[i * k33 + i] = 1.0;
    }
    let act33: Vec<u32> = (0..k33 as u32).collect();
    assert!(
        banach_certify_ldlt_bounds(&m33, k33, &act33, &vec![0.0; k33 * k33], &vec![1.0; k33])
            .is_none(),
        "k=33 must return None"
    );

    // 5. Inf / -Inf entries -> None.
    let l2 = [0.0f64; 4];
    let d2 = [1.0f64; 2];
    let m_inf = [f64::INFINITY, 0.0, 0.0, 1.0];
    let m_ninf = [1.0, f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0];
    assert!(banach_certify_ldlt_bounds(&m_inf, 2, &[0, 1], &l2, &d2).is_none());
    assert!(banach_certify_ldlt_bounds(&m_ninf, 2, &[0, 1], &l2, &d2).is_none());

    // 6. Out-of-bounds `act` (row OOB, col OOB, multiplication overflow) and short buffers -> None.
    let m2 = [1.0, 0.0, 0.0, 1.0];
    assert!(banach_certify_ldlt_bounds(&m2, 2, &[0, 2], &l2, &d2).is_none());
    assert!(banach_certify_ldlt_bounds(&m2, 2, &[2, 0], &l2, &d2).is_none());
    assert!(banach_certify_ldlt_bounds(&m2, usize::MAX, &[u32::MAX], &[0.0], &[1.0]).is_none());
    assert!(banach_certify_ldlt_bounds(&m2, 2, &[0, 1], &[0.0; 3], &d2).is_none());
    assert!(banach_certify_ldlt_bounds(&m2, 2, &[0, 1], &l2, &[1.0]).is_none());
}

#[test]
fn test_schur_core_conditioning_and_stationarity_fields() {
    // 1. Well-conditioned `n_eq == 0` non-identity H: verify `well_conditioned_h`, `g_max_abs`,
    //    `g_stat_err`, and `xe_stat_err`.
    let raw_good = MpqpRaw {
        n: 2,
        m: 3,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![3.0, 0.7, 0.7, 2.0],
        f: vec![1.5, -2.25],
        f_th: vec![0.5, -0.25, -0.75, 1.0],
        a: vec![1.0, 0.5, -0.5, 2.0, 3.0, -1.0],
        b: vec![2.0, 3.0, 4.0],
        b_th: vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
        thmin: vec![-2.0, -1.0],
        thmax: vec![2.0, 3.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp_good = SchurQpCore::try_from_raw(&raw_good).expect("good SchurQpCore");
    assert!(qp_good.well_conditioned_h);
    assert!(qp_good.well_conditioned_ru);
    let expected_g_max = qp_good
        .g_mat
        .iter()
        .fold(0.0f64, |acc, &v| acc.max(v.abs()));
    assert_eq!(qp_good.g_max_abs.to_bits(), expected_g_max.to_bits());
    assert!(
        qp_good.g_stat_err.is_finite() && qp_good.g_stat_err <= 1e-13,
        "expected tight 106-bit g_stat_err <= 1e-13, got {:e}",
        qp_good.g_stat_err
    );
    assert!(
        qp_good.xe_stat_err.is_finite() && qp_good.xe_stat_err <= 1e-13,
        "expected tight 106-bit xe_stat_err <= 1e-13, got {:e}",
        qp_good.xe_stat_err
    );

    // 2. Large `f` disables `well_conditioned_ru`, yet well-conditioned H keeps `well_conditioned_h == true`.
    let mut raw_big_f = raw_good.clone();
    raw_big_f.f = vec![1.0e6, -1.0e6];
    let qp_big_f = SchurQpCore::try_from_raw(&raw_big_f).expect("big-f SchurQpCore");
    assert!(qp_big_f.well_conditioned_h);
    assert!(!qp_big_f.well_conditioned_ru);

    // 3. Ill-conditioned H (`kappa ~ 1e6`) clears `well_conditioned_h`.
    let mut raw_ill_h = raw_good.clone();
    raw_ill_h.h = vec![1.0, 0.0, 0.0, 1.0e6];
    let qp_ill_h = SchurQpCore::try_from_raw(&raw_ill_h).expect("ill-H SchurQpCore");
    assert!(!qp_ill_h.well_conditioned_h);
    assert!(!qp_ill_h.well_conditioned_ru);

    // 4. Non-finite domain bounds fail closed on `well_conditioned_h` and `xe_stat_err`.
    let mut raw_inf_dom = raw_good;
    raw_inf_dom.thmin[0] = f64::NEG_INFINITY;
    let qp_inf_dom = SchurQpCore::try_from_raw(&raw_inf_dom).expect("inf-dom SchurQpCore");
    assert!(!qp_inf_dom.well_conditioned_h);
    assert!(qp_inf_dom.xe_stat_err.is_infinite());
}

#[test]
fn test_bf16_banach_precert_monotonicity_and_runtime_equivalence() {
    // 1. BF16 directed-rounding monotonicity across normal, subnormal, boundary, and sentinel values.
    let min_bf16_sub = f32::from_bits(0x0001_0000) as f64; // 2^-133
    let max_bf16_fin = f32::from_bits(0x7F7F_0000) as f64;
    let samples = [
        min_bf16_sub,
        1.0e-30,
        1.0e-6,
        1.234_567_89e-4,
        1.0 - 1.0e-7,
        1.0,
        1.0 + 1.0e-7,
        123.456_789,
        1.0e20,
        max_bf16_fin,
    ];
    for &c in &samples {
        for &inv in &samples {
            let packed = CompactActiveSets::encode_ldlt_banach_bf16(c, inv);
            assert_ne!(packed, CompactActiveSets::BANACH_BF16_UNCERTIFIED);
            assert_ne!(packed, CompactActiveSets::BANACH_BF16_NOT_COMPUTED);
            let (c_lb, inv_ub) =
                CompactActiveSets::decode_ldlt_banach_bf16(packed).expect("valid bf16");
            assert!(
                c_lb.is_finite() && c_lb > 0.0 && c_lb <= c,
                "cond_ratio BF16 downward monotonicity violated: c={c:e}, c_lb={c_lb:e}"
            );
            assert!(
                inv_ub.is_finite() && inv_ub >= inv,
                "inv_norm_ub BF16 upward monotonicity violated: inv={inv:e}, inv_ub={inv_ub:e}"
            );
        }
    }
    // Exact BF16 values round-trip bit-for-bit.
    let exact_c = f32::from_bits(0x3A81_0000) as f64;
    let exact_inv = f32::from_bits(0x42C8_0000) as f64;
    let exact_packed = CompactActiveSets::encode_ldlt_banach_bf16(exact_c, exact_inv);
    assert_eq!(
        CompactActiveSets::decode_ldlt_banach_bf16(exact_packed),
        Some((exact_c, exact_inv))
    );

    // Underflow / overflow / non-positive / non-finite must fail closed to UNCERTIFIED.
    let below_min_bf16 = 2.0f64.powi(-134);
    let above_max_bf16 = f32::from_bits(0x7F7F_0001) as f64;
    for &(c, inv) in &[
        (below_min_bf16, 1.0),
        (1.0, above_max_bf16),
        (1.0, 1.0e40),
        (0.0, 1.0),
        (-1.0e-4, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
    ] {
        assert_eq!(
            CompactActiveSets::encode_ldlt_banach_bf16(c, inv),
            CompactActiveSets::BANACH_BF16_UNCERTIFIED,
            "expected UNCERTIFIED for ({c:e}, {inv:e})"
        );
    }
    // Sentinels and malformed bit patterns decode to None.
    for &bad in &[
        CompactActiveSets::BANACH_BF16_UNCERTIFIED,
        CompactActiveSets::BANACH_BF16_NOT_COMPUTED,
        0u32,
        0x0000_3F80,
        0x3F80_0000,
        0x8001_3F80,
        0x3F80_8001,
        0x7F80_3F80,
        0x3F80_7F80,
        0x7F81_3F80,
    ] {
        assert!(
            CompactActiveSets::decode_ldlt_banach_bf16(bad).is_none(),
            "malformed/sentinel packed=0x{bad:08X} must decode to None"
        );
    }

    // 2. Runtime equivalence on 16D correlated Schur (`cond_raw < 1e-6`, Banach recovers >= 1e-4)
    //    plus PreprocessedPartition::build offline precert integration & 0-byte unused guarantee.
    let n = 16usize;
    let m = 16usize;
    let p = 1usize;
    let mut h = vec![0.0f64; n * n];
    let mut a = vec![0.0f64; m * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
        for j in 0..n {
            a[i * n + j] = 0.65f64.powi((i as i32 - j as i32).abs());
        }
        a[i * n + i] += 0.15;
    }
    let lam_true = vec![0.1f64; m];
    let mut z_star = vec![0.0f64; n];
    for i in 0..m {
        for j in 0..n {
            z_star[j] -= a[i * n + j] * lam_true[i];
        }
    }
    let mut b_good = vec![0.0f64; m];
    for i in 0..m {
        let mut s = 0.0f64;
        for j in 0..n {
            s += a[i * n + j] * z_star[j];
        }
        b_good[i] = s;
    }
    let raw16 = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f: vec![0.0; n],
        f_th: vec![0.0; n * p],
        a,
        b: b_good,
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let act16: Vec<u32> = (0..m as u32).collect();

    // Build single-region ExplicitSolution (with and without primal laws) and verify offline precert.
    for with_laws in [true, false] {
        let sol16 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m,
            p,
            min_norm_radius: 0.5,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![1.0, -1.0],
            b_reg: vec![1.0, 1.0],
            cheb_centers: vec![0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, m as u64],
            active_indices: act16.clone(),
            f_z: if with_laws {
                vec![0.0; n * p]
            } else {
                Vec::new()
            },
            g_z: if with_laws {
                z_star.clone()
            } else {
                Vec::new()
            },
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let base_bytes = CompactActiveSets::build(&sol16, None).memory_bytes();
        let prep = PreprocessedPartition::build(&sol16, Some(&raw16), 1e-9, false, 1)
            .expect("PreprocessedPartition 16D");
        assert_eq!(
            prep.active_sets.ldlt_banach_bf16.len(),
            1,
            "16D correlated Schur must trigger offline Banach precert (with_laws={with_laws})"
        );
        assert_eq!(
            prep.active_sets.memory_bytes(),
            base_bytes + 4 + prep.active_sets.lu_banach_cert_bits.len() * 8
        );
        let hint = prep.active_sets.banach_hint(0).expect("hint present");
        let (cr_lb, inv_ub) =
            CompactActiveSets::decode_ldlt_banach_bf16(hint).expect("valid 16D bf16 hint");
        assert!(cr_lb >= 1e-4 && inv_ub.is_finite() && inv_ub > 0.0);

        let qp = prep.qp_core.as_ref().expect("qp_core present");
        let mut ru = vec![0.0f64; qp.m_pad];
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        qp.compute_ru(&[0.0], &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);

        // Verify 3-state `solve_ldlt_f64_cached_with_precert` semantics directly.
        let mut cache = QueryKktCache::default();
        let mut lam_p = vec![0.0f64; m];
        let (_, _, cr_p, _, inv_p) = qp
            .solve_ldlt_f64_cached_with_precert(&act16, &ru, &mut lam_p, &mut cache, Some(hint))
            .expect("precert LDLT ok");
        assert!(cr_p >= cr_lb && cr_p >= 1e-4 && inv_p <= inv_ub);

        let (_, _, cr_uncert, _, _) = qp
            .solve_ldlt_f64_cached_with_precert(
                &act16,
                &ru,
                &mut lam_p,
                &mut cache,
                Some(CompactActiveSets::BANACH_BF16_UNCERTIFIED),
            )
            .expect("UNCERTIFIED skips online Banach");
        assert!(
            cr_uncert < 1e-6,
            "BANACH_BF16_UNCERTIFIED must skip online Banach (got cr={cr_uncert:e})"
        );

        // End-to-end equivalence across all hint states & CPU tiers.
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            qp.compute_ru(&[0.0], &mut ru, None, &mut vl, &mut vs, tier);
            for h_opt in [
                None,
                Some(CompactActiveSets::BANACH_BF16_NOT_COMPUTED),
                Some(hint),
                Some(CompactActiveSets::BANACH_BF16_UNCERTIFIED),
            ] {
                let mut qcache = QueryKktCache::default();
                let mut z = vec![99.0f64; n];
                assert!(
                    qp.verify_active_set_candidate_cached_with_precert(
                        &[0.0],
                        &ru,
                        None,
                        &act16,
                        &mut z,
                        false,
                        None,
                        None,
                        None,
                        0,
                        tier,
                        &mut qcache,
                        h_opt,
                    ),
                    "precert equivalence failed for hint={h_opt:?}, tier={tier:?}"
                );
                assert!(verify_kkt_orig(&raw16, &[0.0], &z, &lam_true).max_scaled <= 1e-9);
            }
        }
    }

    // 3. Well-conditioned 2D partition (`cond_raw == 1.0 >= 2e-4`) must keep `ldlt_banach_bf16`
    //    completely empty (`0 B` overhead!).
    let raw2 = MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![-1.0, 2.0],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let sol2 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 2,
        p: 1,
        min_norm_radius: 0.5,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 1],
        active_indices: vec![0],
        f_z: vec![0.0, 0.0],
        g_z: vec![-1.0, 0.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let prep2 = PreprocessedPartition::build(&sol2, Some(&raw2), 1e-9, false, 1)
        .expect("PreprocessedPartition 2D");
    assert!(
        prep2.active_sets.ldlt_banach_bf16.is_empty(),
        "well-conditioned partition (cond_raw >= 2e-4) must allocate 0 B for ldlt_banach_bf16"
    );
    assert!(prep2.active_sets.banach_hint(0).is_none());
}

#[test]
fn test_20d_dense_spd_eft_ir_cond_free_fast_accept_and_f32_skip() {
    use empqp_core::eft::eft_affine_sub;
    use empqp_core::linalg::{cholesky_lower, cholesky_solve_in_place};

    // 1. Construct a 20D dense SPD problem (`kappa_2(H) = 250`, `m = 40`):
    //    - Dense Householder-rotated `H = Q * diag(lambda) * Q^T` with exact `kappa_2(H) = 250`
    //      (`lambda_r = 1 + 249 * (r/19)^2`) and `kappa_inf(H) ~ 1,070`;
    //    - `m = 40` scaled box constraints (`-s_i x_i <= 0`, `s_i x_i <= 2.0`) with
    //      `s_0 = 1.7, s_19 = 0.6, s_{1..18} = 1.0`, active set `W = [0..15, 19]` (`k = 16`),
    //      yielding dense `M_{WW}` with `kappa_inf(M_{WW}) ~ 4,300` (`cond_ratio in [1e-4, 1e-3)`).
    let n = 20usize;
    let m = 2 * n;
    let p = 4usize;

    let mut w = vec![0.0f64; n];
    let mut w_norm2 = 0.0f64;
    for (i, wi) in w.iter_mut().enumerate() {
        let v = 1.0 + 0.04 * (i as f64);
        *wi = v;
        w_norm2 += v * v;
    }
    let inv_wnrm = 1.0 / w_norm2.sqrt();
    for wi in &mut w {
        *wi *= inv_wnrm;
    }
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            q[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - 2.0 * w[i] * w[j];
        }
    }
    let mut eig = vec![0.0f64; n];
    for (i, ei) in eig.iter_mut().enumerate() {
        let t = (i as f64) / ((n - 1) as f64);
        *ei = 1.0 + 249.0 * t * t;
    }
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f64;
            for r in 0..n {
                s += q[i * n + r] * eig[r] * q[j * n + r];
            }
            h[i * n + j] = s;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (h[i * n + j] + h[j * n + i]);
            h[i * n + j] = sym;
            h[j * n + i] = sym;
        }
    }

    // Verify 1-step offline 106-bit EFT-IR in `invert_sym_pd` strictly tightens the 106-bit
    // residual norm relative to unrefined symmetrized Cholesky inversion and keeps `h_inv_err_inf_ub`
    // well below `1e-12`.
    let mut l_raw = vec![0.0f64; n * n];
    cholesky_lower(&h, n, &mut l_raw).expect("20D Cholesky");
    let mut inv_unrefined = vec![0.0f64; n * n];
    let mut rhs = vec![0.0f64; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        cholesky_solve_in_place(&l_raw, n, &mut rhs);
        for i in 0..n {
            inv_unrefined[i * n + col] = rhs[i];
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (inv_unrefined[i * n + j] + inv_unrefined[j * n + i]);
            inv_unrefined[i * n + j] = sym;
            inv_unrefined[j * n + i] = sym;
        }
    }
    let eft_res_inf = |inv_m: &[f64]| -> f64 {
        let mut r_inf = 0.0f64;
        for i in 0..n {
            let h_row = &h[i * n..(i + 1) * n];
            let mut rs = 0.0f64;
            for j in 0..n {
                let delta = if i == j { 1.0 } else { 0.0 };
                rs += eft_affine_sub(delta, h_row, &inv_m[j * n..(j + 1) * n]).abs();
            }
            r_inf = r_inf.max(rs);
        }
        r_inf
    };
    let r_inf_unrefined = eft_res_inf(&inv_unrefined);
    let (h_inv_ir, h_cr, _h_inv_ub, h_inv_err_ub) =
        invert_sym_pd(n, &h).expect("20D invert_sym_pd");
    let r_inf_refined = eft_res_inf(&h_inv_ir);
    for i in 0..n {
        for j in (i + 1)..n {
            assert_eq!(
                h_inv_ir[i * n + j].to_bits(),
                h_inv_ir[j * n + i].to_bits(),
                "post-IR h_inv must remain bit-exact symmetric at ({i}, {j})"
            );
        }
    }
    assert!(
        r_inf_refined < r_inf_unrefined,
        "1-step EFT-IR must strictly reduce 106-bit residual: refined={r_inf_refined:e} vs unrefined={r_inf_unrefined:e}"
    );
    assert!(
        h_inv_err_ub.is_finite() && h_inv_err_ub <= 1.0e-12 && h_cr >= 5.0e-4,
        "expected tight post-IR h_inv_err_ub <= 1e-12 and h_cr >= 5e-4, got err={h_inv_err_ub:e}, cr={h_cr:e}"
    );

    // Build scaled NNLS/box constraints and exact primal-dual optimum on `W = [0..15, 19]`.
    let mut scales = vec![1.0f64; n];
    scales[0] = 1.7;
    scales[n - 1] = 0.6;
    let mut a = vec![0.0f64; m * n];
    let mut b = vec![0.0f64; m];
    for i in 0..n {
        a[i * n + i] = -scales[i];
        b[i] = 0.0;
        a[(n + i) * n + i] = scales[i];
        b[n + i] = 2.0;
    }
    let mut act: Vec<u32> = (0..15u32).collect();
    act.push((n - 1) as u32);

    let mut z_star = vec![0.0f64; n];
    for zj in z_star.iter_mut().take(19).skip(15) {
        *zj = 0.1;
    }
    let mut lam_full = vec![0.0f64; m];
    for &ci in &act {
        lam_full[ci as usize] = 0.5;
    }
    let mut f = vec![0.0f64; n];
    for i in 0..n {
        let mut hz = 0.0f64;
        for j in 0..n {
            hz += h[i * n + j] * z_star[j];
        }
        let mut atl = 0.0f64;
        for c in 0..m {
            atl += a[c * n + i] * lam_full[c];
        }
        f[i] = -(hz + atl);
    }
    let mut f_th = vec![0.0f64; n * p];
    for i in 0..n {
        f_th[i * p + (i % p)] = 0.01;
    }
    let raw = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h,
        f,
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
    let qp = SchurQpCore::try_from_raw(&raw).expect("20D dense SchurQpCore");
    assert!(qp.well_conditioned_h && qp.well_conditioned_ru);

    let th = [0.0f64; 4];
    let mut ru = vec![0.0f64; qp.m_pad];
    let mut vl = [0u64; 2];
    let mut vs = [0u64; 2];
    qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, CpuTier::Scalar);

    let mut lam_chk = vec![0.0f64; act.len()];
    let mut ldlt_cache = QueryKktCache::default();
    let (mn, mx, cr, _, _) = qp
        .solve_ldlt_f64_cached_with_min_d(&act, &ru, &mut lam_chk, &mut ldlt_cache)
        .expect("20D dense LDLT ok");
    assert!(
        lam_chk.iter().all(|&v| (v - 0.5).abs() < 1e-6)
            && mn >= 0.0
            && mx <= 1.0
            && (1.0e-4..1.0e-3).contains(&cr),
        "expected active multipliers ~0.5 and cond_ratio in [1e-4, 1e-3) (kappa(M)~4300), got mn={mn:e}, mx={mx:e}, cr={cr:e}, lam0={:e}",
        lam_chk[0]
    );
    let m_form_err = qp.m_form_err_scale_f64(&act, &lam_chk) * qp.a_inf_norm;
    assert!(
        m_form_err.is_finite() && m_form_err < 1.0e-11,
        "n_eq == 0 m_form_err_scale * a_inf_norm must be << 1e-11 after removing / cond_prod + EFT-IR, got {m_form_err:e}"
    );

    // Condition-number-free CPU fast-accept MUST hit (`!cache.fast_ready`) with KKT <= 1e-9.
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        qp.compute_ru(&th, &mut ru, None, &mut vl, &mut vs, tier);
        let mut cache = QueryKktCache::default();
        let mut z = vec![9.0f64; n];
        assert!(
            qp.verify_active_set_candidate_cached(
                &th, &ru, None, &act, &mut z, false, None, None, None, 0, tier, &mut cache,
            ),
            "20D dense NNLS problem must certify on tier={tier:?}"
        );
        assert!(
            !cache.fast_ready,
            "condition-number-free CPU fast-accept must hit without KKT cache fill on tier={tier:?}"
        );
        let kr = verify_kkt_orig(&raw, &th, &z, &lam_full).max_scaled;
        assert!(
            kr <= 1.0e-9,
            "fast-accepted 20D dense solution must satisfy verify_kkt_orig <= 1e-9 (got {kr:e})"
        );
    }

    // 2. Verify `prefilter_kkt_f32` remains active for `k > 8` regardless of offline Banach
    //    `precert` (so false BVH candidates on 20D dense SPD saddles still reject in ~30 ns
    //    `f32` instead of paying full `f64` LDLT), while valid `ru_f` certifies cleanly.
    let n10 = 10usize;
    let mut h10 = vec![0.0f64; n10 * n10];
    let mut a10 = vec![0.0f64; n10 * n10];
    for i in 0..n10 {
        h10[i * n10 + i] = 1.0;
        a10[i * n10 + i] = 1.0;
    }
    let raw10 = MpqpRaw {
        n: n10,
        m: n10,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: h10,
        f: vec![0.0; n10],
        f_th: vec![0.0; n10],
        a: a10,
        b: vec![-1.0; n10],
        b_th: vec![0.0; n10],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let qp10 = SchurQpCore::try_from_raw(&raw10).expect("10D f32 prefilter test");
    let act10: Vec<u32> = (0..n10 as u32).collect();
    let lam10 = vec![1.0f64; n10];
    let mut ru10 = vec![0.0f64; qp10.m_pad];
    let mut ru10_f = vec![0.0f32; qp10.m_pad8];
    qp10.compute_ru(
        &[0.0],
        &mut ru10,
        Some(&mut ru10_f),
        &mut vl,
        &mut vs,
        CpuTier::Scalar,
    );
    // Poisoned `ru_f` causes `prefilter_kkt_f32` to reject immediately if invoked.
    let ru_f_poison = vec![100.0f32; qp10.m_pad8];
    let packed_valid = CompactActiveSets::encode_ldlt_banach_bf16(1.0, 1.0);
    for tier in [CpuTier::Scalar, CpuTier::active()] {
        for pf_hint in [
            None,
            Some(CompactActiveSets::BANACH_BF16_NOT_COMPUTED),
            Some(packed_valid),
            Some(CompactActiveSets::BANACH_BF16_UNCERTIFIED),
        ] {
            let mut cache = QueryKktCache::default();
            let mut z = vec![0.0f64; n10];
            assert!(
                !qp10.verify_active_set_candidate_cached_with_precert(
                    &[0.0],
                    &ru10,
                    Some(&ru_f_poison),
                    &act10,
                    &mut z,
                    true,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                    pf_hint,
                ),
                "prefilter_kkt_f32 must still reject false candidates for k > 8 (hint={pf_hint:?})"
            );
            let mut cache_ok = QueryKktCache::default();
            assert!(
                qp10.verify_active_set_candidate_cached_with_precert(
                    &[0.0],
                    &ru10,
                    Some(&ru10_f),
                    &act10,
                    &mut z,
                    true,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache_ok,
                    pf_hint,
                ),
                "valid ru_f must certify cleanly with prefilter_kkt_f32 enabled (hint={pf_hint:?})"
            );
            assert!(verify_kkt_orig(&raw10, &[0.0], &z, &lam10).max_scaled <= 1.0e-9);
        }
    }
}
