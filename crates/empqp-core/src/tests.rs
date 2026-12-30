//! Comprehensive unit tests for `empqp-core`.
//!
//! # Architectural Boundary
//! Validates error-free transformations, KKT linear solvers, runtime CPU tier selection,
//! Structure-of-Arrays SIMD kernels, binary serialization integrity, and mixed-precision
//! Chebyshev ball LP certification across scalar and AVX2+FMA execution paths.
//!
//! # Core Test Suites
//! - EFT & Linear Algebra: Exact `two_sum`/`two_prod`/`eft_dot`, 106-bit EFT-IR conditioning ladder,
//!   Cholesky `inv_l_fro2`, pivoted QR LICQ early abort, and rank-deficient equality elimination.
//! - Runtime SIMD & SoA Safety: `CpuTier` clamping, `AlignedVec`, `NaN`-poisoned tail lane isolation,
//!   competing-row `f32` ray-shoot certification traps, and `Scalar` vs `Avx2Fma` bit/numerical parity.
//! - Simplex, Chebyshev LP, & Serialization: `DualSimplexLp` warm cuts and anti-cycling, `lp_f32`
//!   certification/escalation, four-tier `ActiveSetKey`, and `EMPQPSOL 1.0` CRC32 corruption rejection.

use crate::cpu::{AlignedVec, CpuTier};
use crate::eft::{eft_dot_value, eft_kkt_residual, two_prod, two_sum};
use crate::io::{crc32_ieee, EMPSOL10_HEADER_SIZE, EMPSOL10_MAGIC, FLAG_ROW_MAJOR};
use crate::linalg::{
    cert_below_from_y_f64, cholesky_lower, estimate_cond2_from_chol, inv_l_fro2,
    solve_unwhitened_kkt_eft_ir, verify_kkt_orig, RowEquilibratedKktSolver,
};
use crate::lp::{solve_chebyshev_ball_lp, solve_fixed_lp, ChebStatus, DualSimplexLp, LpStatus};
use crate::lp_f32::{
    solve_chebyshev_ball_lp_f32, solve_chebyshev_ball_lp_fast, ChebLpF32Warm, ChebLpScratch,
};
use crate::problem::{
    compute_mutex_partners, dyadic_mul_canonical, exact_antiparallel_normals, f64_dyadic_parts,
    NormalizedProblem,
};
use crate::simd::{
    build_kkt_rows_f64_batch_opts, build_kkt_rows_f64_for_ids_dispatch, price_max_f32,
    ray_shoot_f64, HalfspaceSoA, KktBatchOutcome, KktRowOutOpts, LANE_ALIGN,
};

#[allow(clippy::too_many_arguments)]
fn test_kkt_batch_with_tier(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    is_active: &[bool],
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_mag: f64,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    inactive_ids: &mut Vec<usize>,
    tier: CpuTier,
) -> bool {
    inactive_ids.clear();
    inactive_ids.extend((0..m_ineq).filter(|&i| !is_active[i]));
    match build_kkt_rows_f64_for_ids_dispatch(
        a_u_unit,
        w_const_unit,
        w_th_unit,
        a_u_norms,
        f_u,
        g_u,
        inactive_ids,
        m_ineq,
        n_red,
        p_eff,
        amp,
        u_mag,
        None,
        None,
        a_rows,
        b_rhs,
        row_err_norm,
        None,
        CpuTier::clamp_to_native(tier, CpuTier::native()),
    ) {
        KktBatchOutcome::Ok {
            all_nonzero_finite, ..
        } => all_nonzero_finite,
        KktBatchOutcome::BoxInfeasible { .. } => unreachable!(),
    }
}
use crate::types::{
    ActiveSetKey, ExplicitAuxData, ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags,
    SolveDiagnostics, SolveSettings, SolveStatus, R_MIN,
};

// ---------------------------------------------------------------------------
// 1. EFT-IR Synthetic Conditioning Ladder (1e4 .. 1e12 + singular rejection)
// ---------------------------------------------------------------------------

#[test]
fn test_eft_primitives_exactness() {
    let a = 1.0 + 2.0f64.powi(-52);
    let b = 2.0f64.powi(-53);
    let (s, e) = two_sum(a, b);
    assert_eq!(s + e, s); // rounded back
    assert!(e.abs() > 0.0);

    let x = 1.0 + 2.0f64.powi(-27);
    let y = 1.0 + 2.0f64.powi(-26);
    let (p, ep) = two_prod(x, y);
    assert!(ep.abs() > 0.0);
    // Exact product has exact low bit 2^-53
    assert!((ep - 2.0f64.powi(-53)).abs() < 1e-30);
    let _ = p;

    // Severe cancellation dot product: [1e16, 1.0, -1e16] . [1, 1, 1] == 1.0
    let u = [1e16, 1.0, -1e16];
    let v = [1.0, 1.0, 1.0];
    assert_eq!(eft_dot_value(&u, &v), 1.0);
}

#[test]
fn test_eft_ir_conditioning_ladder_1e4_to_1e12() {
    // Construct symmetric saddle-point KKT systems K = [H, A^T; A, 0] with exact solution x_true
    // across cond in {1e4, 1e6, 1e8, 1e10, 1e12}.
    let n = 4usize;
    let k = 2usize;
    let d = n + k;

    // Fixed orthogonal rotation Q (4x4 Hadamard / 2) to mix scales across all entries.
    let q = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];

    // Exact dyadic conditioning ladder covering cond in {~1e4, ~1e6, ~1e8, ~1e10, ~1e12}.
    // Using exact negative powers of 2 in H = Q D Q^T ensures mat * x_true is bit-exact in f64
    // (zero input rhs rounding error), allowing direct verification of true 53-bit forward accuracy!
    let x_true = [1.0, -1.0, 0.5, -0.5, 0.25, -0.25];

    for &exp_max in &[13i32, 20, 27, 33, 40] {
        let cond = 2.0f64.powi(exp_max);
        let diag = [
            1.0,
            2.0f64.powi(-(exp_max / 3)),
            2.0f64.powi(-(2 * exp_max / 3)),
            2.0f64.powi(-exp_max),
        ];
        let mut mat = vec![0.0f64; d * d];
        for i in 0..n {
            for j in 0..n {
                let mut hij = 0.0;
                for r in 0..n {
                    hij += q[i][r] * diag[r] * q[j][r];
                }
                mat[i * d + j] = hij;
            }
        }
        // Full-row-rank active constraints A (2 x 4) with exact dyadic entries
        let a = [[1.0, 0.5, -0.25, 0.125], [0.0, 1.0, 0.75, -0.5]];
        for ri in 0..k {
            for j in 0..n {
                mat[j * d + (n + ri)] = a[ri][j];
                mat[(n + ri) * d + j] = a[ri][j];
            }
        }
        let mut rhs = vec![0.0f64; d];
        for i in 0..d {
            rhs[i] = eft_dot_value(&mat[i * d..(i + 1) * d], &x_true);
        }

        let mut x_sol = vec![0.0f64; d];
        let res = solve_unwhitened_kkt_eft_ir(&mat, d, &rhs, &mut x_sol)
            .unwrap_or_else(|e| panic!("cond={cond:.1e} failed: {e}"));
        assert!(
            res.converged && res.scaled_residual <= 1e-11,
            "cond={cond:.1e}: scaled_res={:.3e}, fwd={:.3e}",
            res.scaled_residual,
            res.forward_error_bound
        );

        let mut check_r = vec![0.0f64; d];
        eft_kkt_residual(&mat, &x_sol, &rhs, d, &mut check_r);
        let max_fwd_err = x_sol
            .iter()
            .zip(x_true.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_fwd_err <= 1e-9,
            "cond={cond:.1e}: max_fwd_err={max_fwd_err:.3e}, iters={}",
            res.iters
        );
    }
}

#[test]
fn test_eft_ir_rejects_singular_and_extreme_cond() {
    // Genuinely singular KKT matrix (duplicate constraint rows) -> Err -> NumericalError.
    let mat = [
        2.0, 0.0, 1.0, 1.0, //
        0.0, 2.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
    ];
    let res = RowEquilibratedKktSolver::factor(&mat, 4);
    assert!(res.is_err(), "singular KKT must return Err");

    // Unequilibratable extreme cond ~ 2e15 (nearly collinear rows) -> must reject cleanly.
    let mat_ext = [1.0, 1.0, 1.0, 1.0 + 1e-15];
    assert!(RowEquilibratedKktSolver::factor(&mat_ext, 2).is_err());
}

#[test]
fn test_cholesky_cond_and_inv_fro2() {
    let h = [4.0, 2.0, 2.0, 5.0];
    let mut l = [0.0; 4];
    cholesky_lower(&h, 2, &mut l).unwrap();
    // L = [[2, 0], [1, 2]] -> L^{-1} = [[0.5, 0], [-0.25, 0.5]], ||L^{-1}||_F^2 = 0.25 + 0.0625 + 0.25 = 0.5625
    assert!((inv_l_fro2(&l, 2) - 0.5625).abs() < 1e-14);
    let cond = estimate_cond2_from_chol(&l, 2);
    // Eigenvalues of [[4,2],[2,5]] are 4.5 ± sqrt(4.25) ≈ 6.56155, 2.43845 -> cond ≈ 2.69087
    assert!((cond - 2.69087).abs() < 0.05, "got cond={cond}");
}

// ---------------------------------------------------------------------------
// 2. CpuTier, AlignedVec (64B), and HalfspaceSoA NaN-Poison Guard
// ---------------------------------------------------------------------------

#[test]
fn test_cpu_tier_clamping_and_aligned_vec() {
    assert_eq!(
        CpuTier::resolve(CpuTier::Scalar, Some("avx512")),
        CpuTier::Scalar
    );
    assert_eq!(
        CpuTier::resolve(CpuTier::Avx2Fma, Some("avx512")),
        CpuTier::Avx2Fma
    );
    assert_eq!(
        CpuTier::resolve(CpuTier::Avx2Fma, Some("scalar")),
        CpuTier::Scalar
    );
    assert_eq!(
        CpuTier::resolve(CpuTier::Avx2Fma, Some("neon")),
        CpuTier::Scalar
    );
    assert_eq!(CpuTier::resolve(CpuTier::Neon, Some("neon")), CpuTier::Neon);

    for &cap in &[1usize, 3, 16, 65, 257] {
        let mut v: AlignedVec<f64> = AlignedVec::with_capacity(cap);
        assert!(v.is_aligned_64(), "cap={cap} not 64B aligned");
        for i in 0..cap {
            v.push(i as f64);
        }
        assert!(v.is_aligned_64());
        assert_eq!(v.len(), cap);
    }
}

#[test]
fn test_soa_nan_poison_tail_safety() {
    for &p in &[1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17] {
        for &q in &[1usize, 7, 8, 9, 15, 16, 17] {
            let mut hs = HalfspaceSoA::<f64>::new();
            // Pre-poison arena with NaN and +inf.
            let q_pad = crate::simd::align_up(q, LANE_ALIGN);
            hs.a_cols.resize(p * q_pad, f64::NAN);
            hs.b.resize(q_pad, f64::INFINITY);
            hs.norm_inv.resize(q_pad, f64::NAN);
            hs.active_mask.resize(q_pad, 1);

            let mut a = vec![0.0f64; q * p];
            let mut b = vec![1.0f64; q];
            for i in 0..q {
                a[i * p + (i % p)] = 1.0;
                b[i] = 1.0 + 0.1 * (i as f64);
            }
            hs.load_row_major(&a, &b, q, p);
            hs.debug_assert_padding_invariants();

            let x = vec![0.25; p];
            let dir = vec![1.0; p];
            let hit = ray_shoot_f64(&hs, &x, &dir, None, 1e-12);
            assert!(hit.hit_idx.is_some());
            assert!(hit.hit_idx.unwrap() < q);
            assert!(hit.t_min.is_finite());

            // Also verify `HalfspaceSoA<f32>::reset` seals poisoned SIMD tail lanes cleanly.
            let mut hs32 = HalfspaceSoA::<f32>::new();
            hs32.a_cols.resize(p * q_pad, f32::NAN);
            hs32.b.resize(q_pad, f32::INFINITY);
            hs32.active_mask.resize(q_pad, 1);
            hs32.reset(q, p);
            for i in 0..q {
                for j in 0..p {
                    hs32.a_cols[j * q_pad + i] = a[i * p + j] as f32;
                }
                hs32.b[i] = b[i] as f32;
                hs32.norm_inv[i] = 1.0;
            }
            hs32.debug_assert_padding_invariants();
            let x32 = vec![0.25f32; p];
            let (p_idx, p_val) = price_max_f32(&hs32, &x32);
            assert!(p_idx < q && p_val.is_finite());
        }
    }
}

// ---------------------------------------------------------------------------
// 3. LP & Chebyshev Ball LP (feasible, infeasible, cycling, a_i == 0, r_upper_64)
// ---------------------------------------------------------------------------

#[test]
fn test_lp_basic_and_push_cut_rows_warmstart() {
    // min -x - 2y  s.t.  x + y <= 4, x <= 3, y <= 3, -x <= 0, -y <= 0
    // Optimal: (1, 3), obj = -7.
    let c = [-1.0, -2.0];
    let a = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    let b = [4.0, 3.0, 3.0, 0.0, 0.0];
    let mut lp = DualSimplexLp::new(2, &c, &a, &b);
    let cert = lp.solve();
    assert_eq!(cert.status, LpStatus::Optimal);
    assert!((cert.objective - (-7.0)).abs() < 1e-11);
    assert!((cert.x[0] - 1.0).abs() < 1e-11 && (cert.x[1] - 3.0).abs() < 1e-11);

    // Warm-start push cut: y <= 2 -> optimal becomes (2, 2), obj = -6.
    lp.push_cut_rows(&[0.0, 1.0], &[2.0]);
    let cert2 = lp.solve();
    assert_eq!(cert2.status, LpStatus::Optimal);
    assert!((cert2.objective - (-6.0)).abs() < 1e-11);
    assert!((cert2.x[0] - 2.0).abs() < 1e-11 && (cert2.x[1] - 2.0).abs() < 1e-11);

    // Compare against cold-start.
    let mut a_cold = a.to_vec();
    a_cold.extend_from_slice(&[0.0, 1.0]);
    let mut b_cold = b.to_vec();
    b_cold.push(2.0);
    let mut lp_cold = DualSimplexLp::new(2, &c, &a_cold, &b_cold);
    let cert_cold = lp_cold.solve();
    assert!((cert2.objective - cert_cold.objective).abs() < 1e-12);
}

#[test]
fn test_lp_infeasible_unbounded_and_degenerate_beale() {
    // Infeasible: x <= -1 and -x <= -1 (x >= 1)
    let mut lp_inf = DualSimplexLp::new(1, &[1.0], &[1.0, -1.0], &[-1.0, -1.0]);
    let cert_inf = lp_inf.solve();
    assert_eq!(cert_inf.status, LpStatus::Infeasible);

    // Unbounded: min -x s.t. -x <= 0 (x >= 0)
    let mut lp_unb = DualSimplexLp::new(1, &[-1.0], &[-1.0], &[0.0]);
    assert_eq!(lp_unb.solve().status, LpStatus::Unbounded);

    // Beale's classic cycling LP (dual form / primal constraints with heavy degeneracy):
    // max 0.75 x1 - 20 x2 + 0.5 x3 - 6 x4
    // s.t. 0.25 x1 - 8 x2 - x3 + 9 x4 <= 0
    //      0.50 x1 - 12 x2 - 0.5 x3 + 3 x4 <= 0
    //      x3 <= 1, x >= 0
    // Known optimum: x = (1, 0, 1, 0), min(-obj) = -1.25.
    let c = [-0.75, 20.0, -0.5, 6.0];
    let a = [
        0.25, -8.0, -1.0, 9.0, //
        0.50, -12.0, -0.5, 3.0, //
        0.0, 0.0, 1.0, 0.0, //
        -1.0, 0.0, 0.0, 0.0, //
        0.0, -1.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 0.0, 0.0, -1.0, //
    ];
    let b = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let mut lp_beale = DualSimplexLp::new(4, &c, &a, &b);
    let cert = lp_beale.solve();
    assert_eq!(cert.status, LpStatus::Optimal);
    assert!(
        (cert.objective - (-1.25)).abs() < 1e-10,
        "Beale obj={}",
        cert.objective
    );
}

#[test]
fn test_chebyshev_lp_constant_rows_and_r_upper_64() {
    // Square [0, 0.5] x [0, 0.5] with non-unit row scales (10x and 0.01x) + tautological 0*theta <= 5.
    let a = [
        10.0, 0.0, // 10*x <= 5 -> x <= 0.5
        -0.01, 0.0, // -0.01*x <= 0 -> x >= 0
        0.0, 2.0, // 2*y <= 1 -> y <= 0.5
        0.0, -2.0, // -2*y <= 0 -> y >= 0
        0.0, 0.0, // tautological constant row
    ];
    let b = [5.0, 0.0, 1.0, 0.0, 5.0];
    let errs = [1e-10, 2e-10, 1e-10, 1e-10, 0.0];
    let res = solve_chebyshev_ball_lp(&a, &b, Some(&errs), 5, 2, true);
    assert_eq!(res.status, ChebStatus::Optimal);
    assert!((res.radius - 0.25).abs() < 1e-12);
    assert!(res.r_lower_64 <= res.radius && res.r_lower_64 > 0.25 - 1e-9);
    assert!(res.r_upper_64 >= res.radius && res.r_upper_64 < 0.25 + 1e-9);

    // Direct cert_below_from_y_f64 check with non-unit norms and per-row weighted error.
    let norms = [10.0, 0.01, 2.0, 2.0, 0.0];
    let ru = cert_below_from_y_f64(&a, &b, &norms, &errs, 5, 2, &res.dual_y).unwrap();
    assert!((0.25..0.25 + 1e-9).contains(&ru));

    // Infeasible constant row 0*theta <= -1.0
    let res_inf = solve_chebyshev_ball_lp(&[0.0, 0.0], &[-1.0], None, 1, 2, true);
    assert_eq!(res_inf.status, ChebStatus::Infeasible);
    assert!(res_inf.r_upper_64 < 0.0);

    // Ambiguous constant row 0*theta <= 0.0
    let res_amb = solve_chebyshev_ball_lp(&[0.0, 0.0], &[0.0], None, 1, 2, true);
    assert_eq!(
        res_amb.status,
        ChebStatus::AmbiguousConstantRow { row_idx: 0 }
    );
}

// ---------------------------------------------------------------------------
// 4. Canonical Odd-Mantissa `u128` Dyadic `mutex_partner` (Wide Exponents & 1-ULP)
// ---------------------------------------------------------------------------

#[test]
fn test_u128_dyadic_mutex_partner_wide_exponents_and_1ulp() {
    // Signed zeros map identically.
    assert_eq!(f64_dyadic_parts(0.0), (false, 0, 0));
    assert_eq!(f64_dyadic_parts(-0.0), (false, 0, 0));

    // Subnormal dyadic decomposition.
    let sub = f64::from_bits(3); // 3 * 2^-1074
    assert_eq!(f64_dyadic_parts(sub), (false, 3, -1074));
    let (p, e) = dyadic_mul_canonical(3, -1074, 5, 971);
    assert_eq!((p, e), (15, -103));

    // Antiparallel pair scaled by 1e-200 and 1e+200 (alpha = 1e400 overflows f64!).
    let s_lo = 2.0f64.powi(-664); // ~1.3e-200 exact power of 2
    let s_hi = 2.0f64.powi(664); // ~7.6e+199 exact power of 2
    let r0 = [3.0 * s_lo, -5.0 * s_lo];
    let r1 = [-3.0 * s_hi, 5.0 * s_hi];
    assert!(exact_antiparallel_normals(&r0, &r1).is_some());

    // 1-ULP near-miss must be REJECTED!
    let r1_miss = [-3.0 * s_hi, f64::from_bits((5.0 * s_hi).to_bits() + 1)];
    assert!(exact_antiparallel_normals(&r0, &r1_miss).is_none());

    // Full mutex_partner test with wide exponents + subnormal pair + 1-ULP decoy.
    let a = [
        r0[0], r0[1], // row 0: scaled 2^-664
        r1[0], r1[1], // row 1: antiparallel scaled 2^+664, separated RHS
        r1_miss[0], r1_miss[1], // row 2: 1-ULP near-miss
        sub, -sub, // row 3: subnormal
        -sub, sub, // row 4: antiparallel subnormal, separated RHS
    ];
    let b = [1.0 * s_lo, 1.0 * s_hi, 1.0 * s_hi, sub, sub];
    let b_th = [0.0; 5];
    let partners = compute_mutex_partners(&a, &b, &b_th, &[-1.0], &[1.0], 5, 2, 1, &[false; 5]);
    assert_eq!(partners[0], Some(1));
    assert_eq!(partners[1], Some(0));
    assert_eq!(partners[2], None);
    assert_eq!(partners[3], Some(4));
    assert_eq!(partners[4], Some(3));
}

// ---------------------------------------------------------------------------
// 5. ActiveSetKey 4-Tier Bitset & SolveSettings Validation
// ---------------------------------------------------------------------------

#[test]
fn test_active_set_key_four_tiers() {
    for (m, bits) in [
        (32usize, vec![0usize, 5, 31]),
        (100, vec![0, 63, 64, 99]),
        (200, vec![1, 127, 128, 199]),
        (320, vec![0, 64, 191, 256, 319]),
    ] {
        let k = ActiveSetKey::from_indices(m, &bits);
        assert_eq!(k.len(), bits.len());
        assert_eq!(k.to_vec_usize(), bits);
        for &b in &bits {
            assert!(k.contains(b));
        }
        let k_flip = k.flipped(bits[0]);
        assert!(!k_flip.contains(bits[0]));
        assert_eq!(k_flip.with_inserted(bits[0]), k);
        assert_eq!(k.with_removed(bits[0]), k_flip);
    }

    assert!(SolveSettings::default().validate().is_ok());
    assert!(SolveSettings::benchmark().validate().is_ok());
    assert!(SolveSettings::with_min_radius(1e-10).validate().is_ok());
    for &bad in &[-1.0, 0.0, 1e-12, 9.99999e-11, f64::NAN, f64::INFINITY] {
        assert_eq!(
            SolveSettings::with_min_radius(bad).validate(),
            Err(SolveStatus::InvalidInput)
        );
    }
}

// ---------------------------------------------------------------------------
// 6. EMPQPSOL 1.0 Roundtrip & Corruption Rejection
// ---------------------------------------------------------------------------

fn sample_solution() -> ExplicitSolution {
    ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, 0.0, 0.0, 1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![0.5],
        region_flags: vec![RegionFlags::USED_QR_PROTECTION],
        active_offsets: vec![0, 1],
        active_indices: vec![2],
        f_z: vec![1.0, 0.0, 0.0, 1.0],
        g_z: vec![0.25, -0.5],
        aux: Some(ExplicitAuxData {
            has_duals: true,
            dual_offsets: vec![0, 1],
            dual_indices: vec![2],
            dual_f: vec![0.5, 0.25],
            dual_g: vec![1.0],
            has_value_fn: true,
            val_q: vec![2.0, 0.0, 0.0, 2.0],
            val_c: vec![1.0, -1.0],
            val_d: vec![0.5],
            has_output_map: true,
            ny: 1,
            out_f: vec![1.0, 1.0],
            out_g: vec![0.0],
        }),
        diagnostics: SolveDiagnostics::default(),
    }
}

#[test]
fn test_empqpsol10_roundtrip_and_corruption_rejection() {
    let sol = sample_solution();
    assert_eq!(
        sol.aux.as_ref().unwrap().eval_value(0, &[1.0, 2.0]),
        Some(4.5)
    );

    let bytes = sol.to_empqpsol_bytes().unwrap();
    assert_eq!(&bytes[0..8], EMPSOL10_MAGIC);
    assert!(bytes.len() > EMPSOL10_HEADER_SIZE);

    let decoded = ExplicitSolution::from_empqpsol_bytes(&bytes).unwrap();
    assert_eq!(decoded, sol);

    // 1. Bad magic
    let mut bad = bytes.clone();
    bad[0] ^= 0xFF;
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 2. Flipped payload byte -> CRC mismatch
    let mut bad = bytes.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 3. Non-zero reserved byte (with recomputed CRC would still fail; here CRC or reserved fails)
    let mut bad = bytes.clone();
    bad[75] = 1;
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 4. Truncated file
    assert!(ExplicitSolution::from_empqpsol_bytes(&bytes[..40]).is_err());
    assert!(ExplicitSolution::from_empqpsol_bytes(&bytes[..bytes.len() - 4]).is_err());

    // 5. Bad RegionFlags rejected on serialize
    let mut bad_sol = sol.clone();
    bad_sol.region_flags[0] = 1 << 10;
    assert!(bad_sol.to_empqpsol_bytes().is_err());

    // 6. min_norm_radius < R_MIN_FLOOR (1e-10) rejected; 1e-10 accepted
    let mut ok_small_sol = sol.clone();
    ok_small_sol.min_norm_radius = 1e-10;
    assert!(ok_small_sol.to_empqpsol_bytes().is_ok());

    let mut bad_sol = sol.clone();
    bad_sol.min_norm_radius = 1e-11;
    assert!(bad_sol.to_empqpsol_bytes().is_err());
}

// ---------------------------------------------------------------------------
// 7. Synthetic mpQP Normalization & Original KKT Smoke Test
// ---------------------------------------------------------------------------

#[test]
fn test_synthetic_mpqp_normalization_and_kkt_smoke() {
    // Self-contained synthetic dense strict-convex mpQP normalization & original KKT smoke check.
    let raw = MpqpRaw {
        n: 3,
        m: 6,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![3.0, 0.5, -0.2, 0.5, 2.5, 0.3, -0.2, 0.3, 2.0],
        f: vec![0.1, -0.2, 0.05],
        f_th: vec![-1.2, 0.3, 0.2, -1.1, -0.4, -0.8],
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        b: vec![0.6; 6],
        b_th: vec![0.0; 12],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let norm = NormalizedProblem::from_raw(&raw).expect("normalize synthetic smoke mpQP");
    assert_eq!(norm.class, ProblemClass::StrictConvexQp);
    assert!(norm.l_h.is_some());
    let z0 = vec![0.0; raw.n];
    let lam0 = vec![0.0; raw.m];
    assert!(raw.eval_objective(&z0, &norm.theta_center).is_finite());
    assert!(verify_kkt_orig(&raw, &norm.theta_center, &z0, &lam0)
        .max_scaled
        .is_finite());
}

// ---------------------------------------------------------------------------
// 8. Runtime SIMD Parity, Certified f32 Ray-Shooting, and Mixed-Precision Chebyshev LP
// ---------------------------------------------------------------------------

#[test]
fn test_simd_batch_kernels_parity_and_padding() {
    use crate::simd::ray_shoot_certified_f32;

    for &p in &[2usize, 4, 7, 8, 12, 16] {
        for &q in &[1usize, 7, 8, 9, 15, 16, 17, 33, 65] {
            let mut a32 = vec![0.0f32; q * p];
            let mut b32 = vec![0.0f32; q];
            let mut a64 = vec![0.0f64; q * p];
            let mut b64 = vec![0.0f64; q];
            for i in 0..q {
                let mut n2 = 0.0f64;
                for j in 0..p {
                    let v = (((i * 37 + j * 13 + 7) % 97) as f64 - 48.0) / 31.0;
                    a64[i * p + j] = v;
                    n2 += v * v;
                }
                let inv = 1.0 / n2.sqrt().max(1e-12);
                for j in 0..p {
                    a64[i * p + j] *= inv;
                    a32[i * p + j] = a64[i * p + j] as f32;
                }
                b64[i] = 0.25 + ((i * 19 + 3) % 41) as f64 * 0.03;
                b32[i] = b64[i] as f32;
            }
            let mut hs32 = HalfspaceSoA::<f32>::from_row_major(&a32, &b32, q, p);
            // Mask out every 5th row to test active_mask handling.
            for i in (0..q).step_by(5) {
                if q > 1 {
                    hs32.active_mask[i] = 0;
                }
            }
            let x64: Vec<f64> = (0..p).map(|j| ((j as f64) * 0.37 - 0.5).sin()).collect();
            let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();

            // Price max f32 vs scalar reference
            let (idx32, val32) = price_max_f32(&hs32, &x32);
            let (mut ref_i32, mut ref_v32) = (usize::MAX, f32::NEG_INFINITY);
            for i in 0..q {
                if hs32.active_mask[i] == 0 {
                    continue;
                }
                let mut s = 0.0f32;
                for j in 0..p {
                    s = crate::cpu::fmadd_f32(a32[i * p + j], x32[j], s);
                }
                let v = s - b32[i];
                if v > ref_v32 {
                    ref_v32 = v;
                    ref_i32 = i;
                }
            }
            assert_eq!(idx32, ref_i32, "price_max_f32 idx mismatch p={p} q={q}");
            assert!(
                (val32 - ref_v32).abs() <= 1e-5,
                "price_max_f32 val mismatch p={p} q={q}"
            );

            // Ray shoot certified sanity
            let inv_s: Vec<f32> = (0..q).map(|i| 1.0 / b32[i]).collect();
            let skip = vec![0u8; q];
            let d_norm = x32.iter().map(|v| v * v).sum::<f32>().sqrt();
            let rc = ray_shoot_certified_f32(&hs32, &inv_s, &x32, d_norm, &skip);
            if rc.certified {
                assert!(rc.best_row < q && hs32.active_mask[rc.best_row] != 0);
                assert!(rc.best_u > rc.second_u);
            }
        }
    }

    // Fused inactive KKT row builder parity across `4x4` (`1..=4`), `4x8` (`5..=8`), and `9..=12` (`Avx2Fma` vs `Scalar`)
    for p in 1..=12 {
        let (m, n) = (27usize, 7usize);
        let a_u_unit: Vec<f64> = (0..m * n).map(|k| ((k * 17 + 5) as f64).sin()).collect();
        let w_const: Vec<f64> = (0..m).map(|k| 0.5 + 0.1 * (k as f64)).collect();
        let mut w_th: Vec<f64> = (0..m * p)
            .map(|k| ((k * 11 + 3) as f64).cos() * 0.4)
            .collect();
        let mut a_u = a_u_unit;
        // Include an exact zero row (`row 13`) to test constant/zero-norm fallback parity.
        a_u[13 * n..14 * n].fill(0.0);
        w_th[13 * p..14 * p].fill(0.0);
        let norms: Vec<f64> = (0..m).map(|i| if i == 13 { 0.0 } else { 1.0 }).collect();
        let f_u: Vec<f64> = (0..n * p)
            .map(|k| ((k * 23 + 1) as f64).sin() * 0.7)
            .collect();
        let g_u: Vec<f64> = (0..n).map(|k| 0.2 * (k as f64) - 0.5).collect();
        let is_active: Vec<bool> = (0..m).map(|i| i % 6 == 0).collect();

        let (mut ar, mut br, mut er, mut ids) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let ok_nat = match build_kkt_rows_f64_batch_opts(
            &a_u,
            &w_const,
            &w_th,
            &norms,
            &f_u,
            &g_u,
            Some(&is_active),
            &mut ids,
            m,
            n,
            p,
            1e-14,
            2.0,
            KktRowOutOpts {
                comp: None,
                box_filter: None,
                raw_grad_norm: None,
            },
            &mut ar,
            &mut br,
            &mut er,
        ) {
            KktBatchOutcome::Ok {
                all_nonzero_finite, ..
            } => all_nonzero_finite,
            KktBatchOutcome::BoxInfeasible { .. } => unreachable!(),
        };
        let (mut ar_sc, mut br_sc, mut er_sc, mut ids_sc) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let ok_sc = test_kkt_batch_with_tier(
            &a_u,
            &w_const,
            &w_th,
            &norms,
            &f_u,
            &g_u,
            &is_active,
            m,
            n,
            p,
            1e-14,
            2.0,
            &mut ar_sc,
            &mut br_sc,
            &mut er_sc,
            &mut ids_sc,
            CpuTier::Scalar,
        );
        assert!(!ok_nat && !ok_sc);
        assert_eq!(ids, ids_sc);
        assert_eq!(ids.len(), m - is_active.iter().filter(|&&b| b).count());
        assert_eq!(br.len(), ids.len());
        assert_eq!(ar.len(), ids.len() * p);
        for k in 0..ar.len() {
            assert!(
                (ar[k] - ar_sc[k]).abs() <= 1e-14,
                "a_rows mismatch at p={p}, k={k}: {} vs {}",
                ar[k],
                ar_sc[k]
            );
        }
        for k in 0..br.len() {
            assert!(
                (br[k] - br_sc[k]).abs() <= 4e-15 * (1.0 + br_sc[k].abs())
                    && (er[k] - er_sc[k]).abs() <= 4e-15 * er_sc[k].abs().max(1e-30),
                "b/err mismatch at p={p}, k={k}: b=({} vs {}), err=({} vs {})",
                br[k],
                br_sc[k],
                er[k],
                er_sc[k]
            );
        }
    }
}

#[test]
fn test_f32_ray_shoot_competing_row_trap_uncertified() {
    use crate::simd::ray_shoot_certified_f32;

    // Competing-row sign-flip trap: row 0 is clear hit (a_0 . d = 1, s_0 = 1 => u = 1.0),
    // while row 1 has fl32(a_1 . d) = -1e-8 <= 0 (so naive `dot > 0` skips it!),
    // yet true alpha_hi = dot + (p+4)*eps*d_norm ~ 9.5e-7 > 0 with tiny slack s_1 = 5e-7
    // => u_hi[1] ~ 1.9 > u_lo[0] ~ 1.0! Certified ray-shoot MUST refuse certification!
    let p = 4usize;
    let a = vec![
        1.0f32, 0.0, 0.0, 0.0, // row 0: hits at t = 1.0
        -1e-8f32, 1.0, 0.0,
        0.0, // row 1: negative dot in f32, tiny slack -> potential blocker!
    ];
    let b = vec![1.0f32, 5e-7f32];
    let hs = HalfspaceSoA::<f32>::from_row_major(&a, &b, 2, p);
    let inv_s = vec![1.0f32, 1.0 / 5e-7f32];
    let d = vec![1.0f32, 0.0, 0.0, 0.0];
    let skip = vec![0u8; 2];

    let cert = ray_shoot_certified_f32(&hs, &inv_s, &d, 1.0, &skip);
    assert!(
        !cert.certified,
        "certified f32 ray-shoot MUST NOT certify when competing row has alpha_hi > 0 and u_hi > u_lo: {cert:?}"
    );
    assert!(cert.second_u > cert.best_u);

    // When row 1 has safe slack s_1 = 1e-2, u_hi[1] ~ 1e-4 << u_lo[0] ~ 1.0 => MUST certify row 0!
    let inv_s_safe = vec![1.0f32, 100.0f32];
    let cert_ok = ray_shoot_certified_f32(&hs, &inv_s_safe, &d, 1.0, &skip);
    assert!(cert_ok.certified && cert_ok.best_row == 0);

    // NaN parity in ray_shoot_certified_f32 across Scalar and SIMD.
    let mut hs_nan = hs.clone();
    hs_nan.a_cols[1] = f32::NAN;
    let cert_nan = ray_shoot_certified_f32(&hs_nan, &inv_s_safe, &d, 1.0, &skip);
    assert!(!cert_nan.certified, "NaN dot MUST return uncertified");
}

#[test]
fn test_lp_f32_fast_accept_and_borderline_escalation() {
    use crate::lp_f32::solve_chebyshev_ball_lp_f32;

    let p = 3usize;
    let r_cut = 1e-7;

    // 1. Well-interior box [-0.5, 0.5]^3 inside [-1, 1]^3 => exact radius 0.5.
    let mut a = Vec::new();
    let mut b = Vec::new();
    for j in 0..p {
        for &sgn in &[1.0f64, -1.0] {
            for k in 0..p {
                a.push(if k == j { sgn } else { 0.0 });
            }
            b.push(0.5);
        }
    }
    let res32 = solve_chebyshev_ball_lp_f32(&a, &b, None, b.len(), p, true, r_cut);
    assert_eq!(res32.status, ChebStatus::Optimal);
    assert!((res32.r_lower_64 - 0.5).abs() < 1e-5);
    assert!(res32.r_lower_64 >= r_cut && res32.r_upper_64 >= res32.r_lower_64);

    // 2. Clearly infeasible: x0 <= -0.2 and -x0 <= -0.2 (x0 >= 0.2) => r* = -0.2.
    let a_inf = vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
    let b_inf = vec![-0.2, -0.2];
    let res_inf = solve_chebyshev_ball_lp_f32(&a_inf, &b_inf, None, 2, p, true, r_cut);
    assert!(
        res_inf.r_upper_64 < -0.1,
        "expected certified infeasible: {res_inf:?}"
    );

    // 3. Borderline slivers around r_cut = 1e-7, ZeroOrSubEps (0.0), and sub-cut infeasible (-5e-8):
    for &half_w in &[
        1.5e-7_f64,
        1.0005e-7_f64,
        0.9995e-7_f64,
        5.0e-8_f64,
        0.0_f64,
    ] {
        let a_sl = vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        let b_sl = vec![half_w, half_w];
        let r32 = solve_chebyshev_ball_lp_f32(&a_sl, &b_sl, None, 2, p, true, r_cut);
        let r64 = solve_chebyshev_ball_lp(&a_sl, &b_sl, None, 2, p, true);
        assert_eq!(r32.status, ChebStatus::Optimal);
        assert!(
            (r32.radius - half_w).abs() < 1e-12,
            "half_w={half_w}: got {}",
            r32.radius
        );
        assert!((r32.r_lower_64 - r64.r_lower_64).abs() < 1e-12);
        assert!((r32.r_upper_64 - r64.r_upper_64).abs() < 1e-12);
    }
    let r_neg = solve_chebyshev_ball_lp_f32(
        &[1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        &[-5.0e-8, -5.0e-8],
        None,
        2,
        p,
        true,
        r_cut,
    );
    assert_eq!(r_neg.status, ChebStatus::Infeasible);
    assert!(
        r_neg.r_upper_64 < 0.0,
        "expected r_upper_64 < 0, got {r_neg:?}"
    );

    // 4. Incremental warm-start `ChebLpF32Warm`: start on [-1,1]^3, push cut x0 <= 0.2 then x0 <= -0.4!
    let (mut aw, mut bw, mut ew) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..p {
        for &sgn in &[1.0f64, -1.0] {
            for k in 0..p {
                aw.push(if k == j { sgn } else { 0.0 });
            }
            bw.push(1.0);
            ew.push(0.0);
        }
    }
    let mut warm_scratch = ChebLpScratch::new();
    let mut warm = crate::lp_f32::ChebLpF32Warm::new(
        &mut warm_scratch,
        &aw,
        &bw,
        &ew,
        bw.len(),
        bw.len() + 4,
        p,
    )
    .unwrap()
    .expect("warm lp init");
    let r0 = warm.solve_current(&aw, &bw, r_cut).unwrap();
    assert!((r0.radius - 1.0).abs() < 1e-10);
    // Push cut x0 <= 0.2 -> box [-1, 0.2] x [-1, 1]^2 has Chebyshev radius 0.6!
    let idx1 = bw.len();
    aw.extend_from_slice(&[1.0, 0.0, 0.0]);
    bw.push(0.2);
    ew.push(0.0);
    assert!(warm
        .push_row(&[1.0, 0.0, 0.0], 0.2, 0.0, idx1, bw.len())
        .unwrap());
    let r1 = warm.solve_current(&aw, &bw, r_cut).unwrap();
    assert!(
        (r1.radius - 0.6).abs() < 1e-10,
        "expected r=0.6, got {}",
        r1.radius
    );
    // Push cut -x0 <= -0.5 (x0 >= 0.5) -> infeasible (r* = -0.15)!
    let idx2 = bw.len();
    aw.extend_from_slice(&[-1.0, 0.0, 0.0]);
    bw.push(-0.5);
    ew.push(0.0);
    assert!(warm
        .push_row(&[-1.0, 0.0, 0.0], -0.5, 0.0, idx2, bw.len())
        .unwrap());
    let r2 = warm.solve_current(&aw, &bw, r_cut).unwrap();
    assert!(
        r2.r_upper_64 < -0.1,
        "expected infeasible after warm cut, got {r2:?}"
    );
}

#[test]
fn test_pivoted_qr_licq_and_degenerate_cheb_dual_feas() {
    // 1. Early-abort `pivoted_qr_or_licq`: rank-deficient 5x4 returns None; full-rank returns Some.
    let rank_def = vec![
        1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
    ];
    assert!(crate::linalg::pivoted_qr_or_licq(&rank_def, 5, 4, 1e-13, 1e-13).is_none());
    let full_rk = vec![1.0, 0.2, 0.0, 0.0, 1.0, 0.3, 0.1, 0.0, 1.0, 0.2, 0.1, 0.0];
    let qr = crate::linalg::pivoted_qr_or_licq(&full_rk, 4, 3, 1e-13, 1e-13).expect("full rank");
    assert_eq!(qr.rank, 3);

    // 2. Degenerate near-coplanar Chebyshev LP: `DualSimplexLp` MUST maintain tight `r_upper - r_lower`.
    let p = 5;
    let mut a_rows = Vec::new();
    let mut b_rhs = Vec::new();
    // Create 18 nearly-coplanar opposing slabs around x_0 = 0 with tiny infeasible gap -1e-10
    // plus redundant rotated hyperplanes to force degeneracy & Harris ties.
    for k in 0..9 {
        let eps = 1e-8 * (k as f64);
        let mut r_pos = vec![0.0; p];
        r_pos[0] = 1.0;
        r_pos[1 + (k % (p - 1))] = eps;
        let nrm = r_pos.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut r_pos {
            *v /= nrm;
        }
        a_rows.extend_from_slice(&r_pos);
        b_rhs.push(-1e-10);
        for &v in &r_pos {
            a_rows.push(-v);
        }
        b_rhs.push(-1e-10);
    }
    let cheb = solve_chebyshev_ball_lp(&a_rows, &b_rhs, None, b_rhs.len(), p, true);
    assert_eq!(cheb.status, ChebStatus::Optimal);
    assert!(
        cheb.r_upper_64 < 0.0,
        "degenerate infeasible slab must certify r_upper_64 < 0 (got lo={:.3e}, r={:.3e}, hi={:.3e})",
        cheb.r_lower_64, cheb.radius, cheb.r_upper_64
    );
    assert!(
        (cheb.r_upper_64 - cheb.r_lower_64).abs() < 1e-11,
        "dual feasibility drift too large: hi-lo={:.3e}",
        cheb.r_upper_64 - cheb.r_lower_64
    );
}

#[test]
fn test_high_growth_near_collinear_cheb_no_2cycle() {
    // Exercises a `d=8, m~70` near-collinear high-growth basis regime
    // (`u_lv ~ 3e-5`, `u_max ~ 3e4`, `rc ~ 1e-10`) to ensure Sherman-Morrison updates
    // do not enter a fake-reduced-cost 2-cycle up to `max_iters = 20,000`.
    let p = 7usize;
    for &(shift, expect_neg) in &[(-1e-10f64, true), (5e-5f64, false)] {
        let mut a_rows = Vec::new();
        let mut b_rhs = Vec::new();
        let mut push_norm = |mut row: Vec<f64>, b: f64| {
            let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in &mut row {
                *v /= nrm;
            }
            a_rows.extend_from_slice(&row);
            b_rhs.push(b);
        };
        // Ill-conditioned simplex cone with tiny angular separations (`3e-5`, `1e-4`) and tight RHS ties.
        for j in 0..p {
            let mut r1 = vec![0.0; p];
            r1[j] = 1.0;
            r1[(j + 1) % p] = 3e-5;
            push_norm(r1.clone(), shift);
            r1[(j + 1) % p] = 6e-5;
            push_norm(r1, shift + 2.5e-10);
            let mut r2 = vec![0.0; p];
            r2[j] = -1.0;
            r2[(j + 2) % p] = 2.95e-5;
            push_norm(r2.clone(), shift);
            r2[(j + 2) % p] = -2.95e-5;
            push_norm(r2, shift + 1.5e-10);
        }
        // Additional near-parallel oblique constraints (`m ~ 70` total including unit box).
        for k in 0..28 {
            let mut r = vec![0.0; p];
            for j in 0..p {
                let s = ((k * 7 + j * 13) % 11) as f64 - 5.0;
                r[j] = if j == (k % p) { 1.0 } else { 1e-4 * s };
            }
            push_norm(r, shift + (k as f64) * 1e-10);
        }
        let cheb = solve_chebyshev_ball_lp(&a_rows, &b_rhs, None, b_rhs.len(), p, true);
        assert_eq!(cheb.status, ChebStatus::Optimal);
        assert!(
            cheb.iterations < 200,
            "high-growth near-collinear Chebyshev LP stalled: {} iters",
            cheb.iterations
        );
        assert!(
            cheb.r_lower_64 <= cheb.r_upper_64 + 1e-12
                && (cheb.r_upper_64 - cheb.r_lower_64).abs() < 1e-10,
            "certified gap too wide: lo={:.3e} hi={:.3e}",
            cheb.r_lower_64,
            cheb.r_upper_64
        );
        if expect_neg {
            assert!(
                cheb.r_upper_64 < 0.0,
                "expected r_upper_64 < 0, got {:.3e}",
                cheb.r_upper_64
            );
        } else {
            assert!(
                cheb.r_lower_64 > 0.0,
                "expected r_lower_64 > 0, got {:.3e}",
                cheb.r_lower_64
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Additional Chebyshev LP Branch Coverage Tests
// ---------------------------------------------------------------------------

#[test]
fn test_cheb_lp_p1_analytical_and_box_hit_kill() {
    let mut scratch = ChebLpScratch::new();
    let r_cut = 1e-7;

    // 1. Asymmetric 1D interval [0.1, 0.7] with non-unit norms, tautological constant row, and row_err_norm.
    let a = [5.0, -2.0, 0.0, 1.0];
    let b = [3.5, -0.2, 4.0, 0.9];
    let errs = [1e-10, 3e-10, 0.0, 1e-10];
    let r64 = solve_chebyshev_ball_lp(&a, &b, Some(&errs), 4, 1, true);
    let r32 = solve_chebyshev_ball_lp_f32(&a, &b, Some(&errs), 4, 1, true, r_cut);
    let r_fast = solve_chebyshev_ball_lp_fast(&mut scratch, &a, &b, Some(&errs), 4, 1, true, r_cut);

    for res in [&r64, &r32, &r_fast] {
        assert_eq!(res.status, ChebStatus::Optimal);
        assert_eq!(res.iterations, 0);
        assert!((res.center[0] - 0.4).abs() < 1e-9);
        assert!((res.radius - 0.3).abs() < 1e-9);
        assert!(res.r_lower_64 <= res.radius && res.r_upper_64 >= res.radius);
    }

    // 2. Unit-box clamping: [-5.0, 0.5] intersected with [-1.0, 1.0] => [-1.0, 0.5], c = -0.25, r = 0.75.
    let rc = solve_chebyshev_ball_lp_fast(
        &mut scratch,
        &[1.0, -1.0],
        &[0.5, 5.0],
        None,
        2,
        1,
        true,
        r_cut,
    );
    assert_eq!(rc.status, ChebStatus::Optimal);
    assert!((rc.center[0] - (-0.25)).abs() < 1e-12);
    assert!((rc.radius - 0.75).abs() < 1e-12);

    // 3. Unbounded 1D interval without unit box => NumericalError; opposing bounds => r_upper_64 < 0.
    let r_unb = solve_chebyshev_ball_lp(&[1.0], &[0.5], None, 1, 1, false);
    assert_eq!(r_unb.status, ChebStatus::NumericalError);
    let r_inf1 = solve_chebyshev_ball_lp_fast(
        &mut scratch,
        &[1.0, -1.0],
        &[-0.3, -0.2],
        None,
        2,
        1,
        true,
        r_cut,
    );
    assert_eq!(r_inf1.status, ChebStatus::Infeasible);
    assert!(r_inf1.r_upper_64 < -0.2);

    // 4. Constant infeasible & ambiguous constant rows at p == 1.
    assert_eq!(
        solve_chebyshev_ball_lp_fast(&mut scratch, &[0.0], &[-1e-5], None, 1, 1, true, r_cut)
            .status,
        ChebStatus::Infeasible
    );
    assert_eq!(
        solve_chebyshev_ball_lp_fast(&mut scratch, &[0.0], &[0.0], None, 1, 1, true, r_cut).status,
        ChebStatus::AmbiguousConstantRow { row_idx: 0 }
    );

    // 5. 0-Pivot single-row Box-Hit infeasibility at p = 4 (`x0 + x1 <= -2.5` on `[-1, 1]^4`).
    let a_bh = [1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
    let b_bh = [-2.5, 0.5];
    let r_bh = solve_chebyshev_ball_lp_fast(&mut scratch, &a_bh, &b_bh, None, 2, 4, true, r_cut);
    assert_eq!(r_bh.status, ChebStatus::Infeasible);
    assert_eq!(r_bh.iterations, 0);
    assert!(r_bh.r_upper_64 < -0.3);
}

#[test]
fn test_lp_f32_zero_or_sub_eps_direct_cert_and_scratch_reuse() {
    let r_cut = 1e-7;
    let p = 4usize;

    // 1. Exact r* = 0 degenerate facet (`x0 <= 0.25` and `-x0 <= -0.25` inside `[-1, 1]^4`):
    // `ChebLpF32Warm::solve_current` NEVER falls back to `f64`, so returning `Some(...)` proves
    // 100% direct `cert_zero_or_sub` acceptance inside `lp_f32`!
    let (mut aw, mut bw, mut ew) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..p {
        for &sgn in &[1.0f64, -1.0] {
            for k in 0..p {
                aw.push(if k == j { sgn } else { 0.0 });
            }
            bw.push(1.0);
            ew.push(0.0);
        }
    }
    let mut warm_scratch2 = ChebLpScratch::new();
    let mut warm = ChebLpF32Warm::new(&mut warm_scratch2, &aw, &bw, &ew, bw.len(), bw.len() + 4, p)
        .unwrap()
        .expect("warm init");
    for &(sgn, rhs) in &[(1.0f64, 0.25), (-1.0, -0.25)] {
        let idx = bw.len();
        let row = [sgn, 0.0, 0.0, 0.0];
        aw.extend_from_slice(&row);
        bw.push(rhs);
        ew.push(0.0);
        assert!(warm.push_row(&row, rhs, 0.0, idx, bw.len()).unwrap());
    }
    let r_zero = warm
        .solve_current(&aw, &bw, r_cut)
        .expect("r* = 0 MUST certify directly in lp_f32 via cert_zero_or_sub without escalating!");
    assert_eq!(r_zero.status, ChebStatus::Optimal);
    assert!(r_zero.r_lower_64 <= 0.0 && r_zero.r_lower_64 > -1e-13);
    assert!(r_zero.r_upper_64 >= 0.0 && r_zero.r_upper_64 < 1e-11);

    // 2. Reuse a single `ChebLpScratch` across shrinking/growing dimensions and `row_err_norm` gap!
    let mut scratch = ChebLpScratch::with_capacity(64, 8);
    let mut a8 = Vec::new();
    let mut b8 = Vec::new();
    for i in 0..24 {
        for j in 0..8 {
            a8.push((((i * 11 + j * 7) % 13) as f64 - 6.0) * 0.2);
        }
        b8.push(0.4);
    }
    let res8 = solve_chebyshev_ball_lp_fast(&mut scratch, &a8, &b8, None, 24, 8, true, r_cut);
    assert_eq!(res8.status, ChebStatus::Optimal);
    assert!(res8.r_lower_64 > 0.0);

    // Shrink to p = 3 with unit-box rows + large row_err_norm = 2e-5 (exercises `2.5 * sum_err` in cert_region
    // AND verifies stale `a_cols` coefficients from the p = 8 solve never leak into unit-box columns!).
    let a3 = [1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
    let b3 = [0.3, 0.3];
    let e3 = [2e-5, 2e-5];
    let res3 = solve_chebyshev_ball_lp_fast(&mut scratch, &a3, &b3, Some(&e3), 2, 3, true, r_cut);
    assert_eq!(res3.status, ChebStatus::Optimal);
    assert!((res3.r_lower_64 - (0.3 - 2e-5)).abs() < 1e-10);
    assert!(res3.r_upper_64 - res3.r_lower_64 <= 5e-5);
}

#[test]
fn test_cross_cpu_tier_scalar_vs_avx2_parity() {
    use crate::simd::{
        price_max_f32_with_tier, ray_shoot_certified_f32_with_tier, ray_shoot_f64_with_tier,
    };

    for &p in &[1usize, 3, 8, 9, 16] {
        for &q in &[1usize, 7, 8, 9, 16, 17, 35] {
            let mut a32 = vec![0.0f32; q * p];
            let mut b32 = vec![0.0f32; q];
            let mut a64 = vec![0.0f64; q * p];
            let mut b64 = vec![0.0f64; q];
            for i in 0..q {
                let mut n2 = 0.0f64;
                for j in 0..p {
                    let v = (((i * 29 + j * 17 + 5) % 89) as f64 - 44.0) / 29.0;
                    a64[i * p + j] = v;
                    n2 += v * v;
                }
                let inv = 1.0 / n2.sqrt().max(1e-12);
                for j in 0..p {
                    a64[i * p + j] *= inv;
                    a32[i * p + j] = a64[i * p + j] as f32;
                }
                b64[i] = 0.3 + ((i * 23 + 7) % 37) as f64 * 0.04;
                b32[i] = b64[i] as f32;
            }
            let mut hs32 = HalfspaceSoA::<f32>::from_row_major(&a32, &b32, q, p);
            let mut hs64 = HalfspaceSoA::<f64>::from_row_major(&a64, &b64, q, p);
            for i in (0..q).step_by(6) {
                if q > 1 {
                    hs32.active_mask[i] = 0;
                    hs64.active_mask[i] = 0;
                }
            }
            let x64: Vec<f64> = (0..p).map(|j| ((j as f64) * 0.41 + 0.2).cos()).collect();
            let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();

            // 1. price_max_f32 Scalar vs Avx2Fma
            let (i_sc, v_sc) = price_max_f32_with_tier(&hs32, &x32, CpuTier::Scalar);
            let (i_av, v_av) = price_max_f32_with_tier(&hs32, &x32, CpuTier::Avx2Fma);
            assert_eq!(i_sc, i_av, "price_max_f32 tier idx mismatch p={p} q={q}");
            assert!(
                (v_sc - v_av).abs() <= 1e-5,
                "price_max_f32 tier val mismatch p={p} q={q}"
            );

            // 2. ray_shoot_certified_f32 Scalar vs Avx2Fma
            let inv_s: Vec<f32> = (0..q).map(|i| 1.0 / b32[i]).collect();
            let skip: Vec<u8> = (0..q).map(|i| u8::from(i % 7 == 2 && q > 2)).collect();
            let d_norm = x32.iter().map(|v| v * v).sum::<f32>().sqrt();
            let r_sc = ray_shoot_certified_f32_with_tier(
                &hs32,
                &inv_s,
                &x32,
                d_norm,
                &skip,
                CpuTier::Scalar,
            );
            let r_av = ray_shoot_certified_f32_with_tier(
                &hs32,
                &inv_s,
                &x32,
                d_norm,
                &skip,
                CpuTier::Avx2Fma,
            );
            assert_eq!(
                r_sc.certified, r_av.certified,
                "ray_shoot_certified_f32 p={p} q={q}"
            );
            if r_sc.certified {
                assert_eq!(r_sc.best_row, r_av.best_row);
                assert!((r_sc.best_u - r_av.best_u).abs() <= 1e-5);
            }

            // 3. ray_shoot_f64 Scalar vs Avx2Fma
            let orig = vec![0.05; p];
            let rs_sc =
                ray_shoot_f64_with_tier(&hs64, &orig, &x64, Some(&skip), 1e-12, CpuTier::Scalar);
            let rs_av =
                ray_shoot_f64_with_tier(&hs64, &orig, &x64, Some(&skip), 1e-12, CpuTier::Avx2Fma);
            assert_eq!(rs_sc.hit_idx, rs_av.hit_idx);
            if rs_sc.hit_idx.is_some() {
                assert!((rs_sc.t_min - rs_av.t_min).abs() <= 1e-12);
            }
        }
    }

    // 5. build_kkt_rows_f64_batch Scalar vs Avx2Fma
    let (m, n, p) = (19usize, 5usize, 11usize);
    let a_u: Vec<f64> = (0..m * n).map(|k| ((k * 13 + 3) as f64).sin()).collect();
    let wc: Vec<f64> = (0..m).map(|k| 0.4 + 0.07 * (k as f64)).collect();
    let wt: Vec<f64> = (0..m * p)
        .map(|k| ((k * 7 + 1) as f64).cos() * 0.3)
        .collect();
    let nrms = vec![1.0f64; m];
    let fu: Vec<f64> = (0..n * p)
        .map(|k| ((k * 19 + 2) as f64).sin() * 0.5)
        .collect();
    let gu: Vec<f64> = (0..n).map(|k| 0.1 * (k as f64) - 0.2).collect();
    let act: Vec<bool> = (0..m).map(|i| i % 4 == 0).collect();
    let (mut a1, mut b1, mut e1, mut id1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a2, mut b2, mut e2, mut id2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    test_kkt_batch_with_tier(
        &a_u,
        &wc,
        &wt,
        &nrms,
        &fu,
        &gu,
        &act,
        m,
        n,
        p,
        1e-14,
        1.5,
        &mut a1,
        &mut b1,
        &mut e1,
        &mut id1,
        CpuTier::Scalar,
    );
    test_kkt_batch_with_tier(
        &a_u,
        &wc,
        &wt,
        &nrms,
        &fu,
        &gu,
        &act,
        m,
        n,
        p,
        1e-14,
        1.5,
        &mut a2,
        &mut b2,
        &mut e2,
        &mut id2,
        CpuTier::Avx2Fma,
    );
    assert_eq!(id1, id2);
    for (u, v) in a1.iter().zip(a2.iter()) {
        assert!((u - v).abs() <= 1e-13);
    }
    for (u, v) in b1.iter().zip(b2.iter()) {
        assert!((u - v).abs() <= 1e-13);
    }

    // 6. Direct `lp_f32` Scalar vs AVX2+FMA Tile-of-8 simplex kernel parity across all tile tiers.
    #[cfg(target_arch = "x86_64")]
    if CpuTier::native() >= CpuTier::Avx2Fma {
        use crate::lp_f32::{run_cheb_dual_simplex_soa_scalar, ChebDualSimplexState};
        use crate::lp_f32_avx2::run_cheb_dual_simplex_soa_avx2;

        for &p_lp in &[2usize, 7, 8, 9, 12, 16, 17, 20, 25] {
            let d_lp = p_lp + 1;
            let n_obl = 14usize;
            let q_lp = n_obl + 2 * p_lp;
            let mut a_lp = Vec::with_capacity(q_lp * d_lp);
            let mut b_lp = Vec::with_capacity(q_lp);
            for i in 0..n_obl {
                let mut n2 = 0.0f32;
                let mut row = vec![0.0f32; p_lp];
                for j in 0..p_lp {
                    row[j] = (((i * 19 + j * 11 + 3) % 31) as f32 - 15.0) * 0.1;
                    n2 += row[j] * row[j];
                }
                let inv = 1.0 / n2.sqrt();
                for j in 0..p_lp {
                    a_lp.push(row[j] * inv);
                }
                a_lp.push(1.0);
                b_lp.push(0.25 + (i as f32) * 0.02);
            }
            for j in 0..p_lp {
                for &sgn in &[1.0f32, -1.0f32] {
                    for k in 0..p_lp {
                        a_lp.push(if k == j { sgn } else { 0.0 });
                    }
                    a_lp.push(1.0);
                    b_lp.push(1.0);
                }
            }
            let mut soa_sc = HalfspaceSoA::<f32>::from_row_major(&a_lp, &b_lp, q_lp, d_lp);
            let mut init_bas = Vec::with_capacity(d_lp);
            init_bas.push(n_obl);
            init_bas.push(n_obl + 1);
            for j in 1..p_lp {
                init_bas.push(n_obl + 2 * j);
            }
            let mut st_sc = ChebDualSimplexState::default();
            st_sc.init_unit_box_soa(&mut soa_sc, p_lp, &init_bas);

            let (mut soa_av, mut st_av) = (soa_sc.clone(), st_sc.clone());
            let (mut sk_sc, mut sk_av) = (Vec::new(), Vec::new());
            let stop_sc = run_cheb_dual_simplex_soa_scalar(
                &mut soa_sc,
                &mut st_sc,
                &mut sk_sc,
                -2e-4,
                f32::INFINITY,
            );
            let stop_av = unsafe {
                run_cheb_dual_simplex_soa_avx2(
                    &mut soa_av,
                    &mut st_av,
                    &mut sk_av,
                    -2e-4,
                    f32::INFINITY,
                )
            };
            assert!(
                stop_sc.is_some() && stop_av.is_some(),
                "simplex parity failed at p={p_lp}: sc={stop_sc:?} av={stop_av:?}"
            );
            assert!(
                (st_sc.x[p_lp] - st_av.x[p_lp]).abs() <= 1e-5,
                "p={p_lp} r_sc={} r_av={}",
                st_sc.x[p_lp],
                st_av.x[p_lp]
            );
        }
    }
}

#[test]
fn test_lp_set_deadline_and_cheb_non_optimal_mapping() {
    use std::time::{Duration, Instant};

    let c = [-1.0, -2.0, -0.5];
    let a = [
        1.0, 1.0, 1.0, //
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 1.0, //
        -1.0, 0.0, 0.0, //
        0.0, -1.0, 0.0, //
        0.0, 0.0, -1.0, //
    ];
    let b = [5.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0];
    let mut lp = DualSimplexLp::new(3, &c, &a, &b);
    assert_eq!(lp.dim(), 3);

    // Expired deadline interrupts immediately with `LpStatus::IterationLimit`.
    lp.set_deadline(Some(Instant::now() - Duration::from_millis(10)));
    assert_eq!(lp.solve().status, LpStatus::IterationLimit);

    // Clearing deadline recovers clean `LpStatus::Optimal`.
    lp.set_deadline(None);
    let cert = lp.solve();
    assert_eq!(cert.status, LpStatus::Optimal);
    assert!((cert.objective - (-8.0)).abs() < 1e-11);

    // Warm-start deadline interruption on `push_cut_rows`.
    lp.push_cut_rows(&[0.0, 1.0, 0.0], &[1.5]);
    lp.set_deadline(Some(Instant::now() - Duration::from_millis(10)));
    assert_eq!(lp.solve().status, LpStatus::IterationLimit);

    // Unbounded Chebyshev LP (`include_unit_box == false`) maps to `NumericalError`, NEVER `Infeasible`.
    let cheb_unb = solve_chebyshev_ball_lp(&[1.0, 0.0, 0.0, 1.0], &[1.0, 1.0], None, 2, 2, false);
    assert_eq!(cheb_unb.status, ChebStatus::NumericalError);

    // Fixed-parameter LP with equality constraint `z0 + z1 = 2`, `z >= 0`, `min z0 + 3 z1` => z = (2, 0), obj = 2.
    let (st, z, lam, obj, _) = solve_fixed_lp(
        2,
        3,
        &[1.0, 3.0],
        &[1.0, 1.0, -1.0, 0.0, 0.0, -1.0],
        &[2.0, 0.0, 0.0],
        &[0],
    );
    assert_eq!(st, LpStatus::Optimal);
    assert!((obj - 2.0).abs() < 1e-11 && (z[0] - 2.0).abs() < 1e-11 && z[1].abs() < 1e-11);
    assert!((lam[0] - (-1.0)).abs() < 1e-11);
}

#[test]
fn test_rank_deficient_equality_elimination() {
    let make_raw = |b_eq1: f64, b_th_eq1_0: f64| MpqpRaw {
        n: 3,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 2,
        flags: FLAG_ROW_MAJOR,
        h: vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
        f: vec![0.0; 3],
        f_th: vec![0.0; 6],
        a: vec![
            1.0, 1.0, 0.0, // row 0 (eq): z0 + z1 = 1 + 0.5 * th0
            2.0, 2.0,
            0.0, // row 1 (eq): 2*(z0 + z1) = b_eq1 + b_th_eq1_0 * th0 (rank-deficient!)
            0.0, 0.0, 1.0, // row 2 (ineq): z2 <= 5
            0.0, 0.0, -1.0, // row 3 (ineq): -z2 <= 5
        ],
        b: vec![1.0, b_eq1, 5.0, 5.0],
        b_th: vec![
            0.5, 0.0, //
            b_th_eq1_0, 0.0, //
            0.0, 0.0, //
            0.0, 0.0, //
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };

    // 1. Rank-deficient CONSISTENT equalities (`2*(z0 + z1) = 2 + 1.0 * th0`).
    let raw_ok = make_raw(2.0, 1.0);
    let norm_ok = NormalizedProblem::from_raw(&raw_ok).expect("consistent rank-def eq");
    assert_eq!(norm_ok.class, ProblemClass::StrictConvexQp);
    assert_eq!(norm_ok.rank_eq, 1);
    assert_eq!(norm_ok.n_red, 2);
    assert_eq!(norm_ok.k_th_norm, 0);
    let mut z_orig = vec![0.0; 3];
    norm_ok.z_red_to_orig(&[0.3, -0.7], &[0.4, -0.2], &mut z_orig);
    assert!((z_orig[0] + z_orig[1] - (1.0 + 0.5 * 0.4)).abs() < 1e-12);

    // 2. Rank-deficient PARAMETER-CONSTRAINING dependent equality (`2*(z0 + z1) = 2 + 0.0 * th0` => forces `th0 == 0`).
    let raw_th = make_raw(2.0, 0.0);
    let norm_th = NormalizedProblem::from_raw(&raw_th).expect("param-constraining eq");
    assert_eq!(norm_th.class, ProblemClass::StrictConvexQp);
    assert_eq!(norm_th.rank_eq, 1);
    assert_eq!(norm_th.k_th_norm, 2);

    // 3. Rank-deficient INCONSISTENT equalities (`2*(z0 + z1) = 3.0 + 1.0 * th0` != `2.0 + 1.0 * th0`).
    let raw_inf = make_raw(3.0, 1.0);
    let norm_inf = NormalizedProblem::from_raw(&raw_inf).expect("inconsistent rank-def eq");
    assert_eq!(norm_inf.class, ProblemClass::Infeasible);
}

#[test]
fn test_empqpsol10_recomputed_crc_corruptions_and_non_solved_roundtrip() {
    let reseal_crc = |buf: &mut [u8]| {
        let mut msg = Vec::with_capacity(buf.len() - 4);
        msg.extend_from_slice(&buf[0..68]);
        msg.extend_from_slice(&buf[72..]);
        let crc = crc32_ieee(&msg);
        buf[68..72].copy_from_slice(&crc.to_le_bytes());
    };

    let base = sample_solution();
    let valid_bytes = base.to_empqpsol_bytes().unwrap();

    // 1. Invalid ProblemClass code (byte 17) with recomputed valid CRC32 -> must fail post-CRC check!
    let mut bad = valid_bytes.clone();
    bad[17] = 99;
    reseal_crc(&mut bad);
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 2. Invalid sol_flags bit (bytes 18..20) with valid CRC32 -> must fail!
    let mut bad = valid_bytes.clone();
    bad[18] |= 0x40;
    reseal_crc(&mut bad);
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 3. min_norm_radius < R_MIN_FLOOR (bytes 52..60) with valid CRC32 -> must fail!
    let mut bad = valid_bytes.clone();
    bad[52..60].copy_from_slice(&1e-11_f64.to_le_bytes());
    reseal_crc(&mut bad);
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 4. Non-zero `ny` without HAS_OUTPUT_MAP flag with valid CRC32 -> must fail!
    let mut bad = valid_bytes.clone();
    bad[18] &= !(1 << 3); // clear SOL_FLAG_HAS_OUTPUT_MAP
    reseal_crc(&mut bad);
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 5. Non-finite `f64::NAN` in `theta_center` payload (offset 80..88) with valid CRC32 -> must fail!
    let mut bad = valid_bytes.clone();
    bad[80..88].copy_from_slice(&f64::NAN.to_le_bytes());
    reseal_crc(&mut bad);
    assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

    // 6. Roundtrip ALL non-`Solved` statuses (0 regions, including multi-byte UTF-8 `NumericalError` reason)!
    let statuses = [
        SolveStatus::Infeasible,
        SolveStatus::EmptyParameterDomain,
        SolveStatus::NonConvex,
        SolveStatus::Unbounded,
        SolveStatus::InvalidInput,
        SolveStatus::TimeLimitReached,
        SolveStatus::RegionLimitReached,
        SolveStatus::MemoryLimitReached,
        SolveStatus::NumericalError {
            reason: "奇异 KKT 鞍点块: cond=2.4e16 (Δθ UTF-8 校验)".to_string(),
        },
    ];
    for st in statuses {
        let empty_sol = ExplicitSolution {
            status: st.clone(),
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 3,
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
        let enc = empty_sol.to_empqpsol_bytes().unwrap();
        let dec = ExplicitSolution::from_empqpsol_bytes(&enc).unwrap();
        assert_eq!(dec.status, st);
        assert_eq!(dec, empty_sol);

        // Corrupt UTF-8 byte in `NumericalError` reason and reseal CRC32 -> must reject invalid UTF-8!
        if matches!(st, SolveStatus::NumericalError { .. }) {
            let mut bad_utf8 = enc.clone();
            let last = bad_utf8.len() - 1;
            bad_utf8[last] = 0xFF;
            reseal_crc(&mut bad_utf8);
            assert!(ExplicitSolution::from_empqpsol_bytes(&bad_utf8).is_err());
        }
    }
}

#[test]
fn test_eft_fma_overflow_inf_no_nan_parity() {
    use crate::eft::{eft_dot, eft_dot_value, two_prod, two_prod_scalar};

    // Direct FMA vs Scalar `two_prod` overflow parity (`Inf - Inf` must NEVER yield `NaN` error term!).
    for &(a, b, pos_inf) in &[
        (1e200_f64, 1e200_f64, true),
        (-1e200_f64, 1e200_f64, false),
        (f64::MAX, 2.0_f64, true),
    ] {
        let (ps, es) = two_prod_scalar(a, b);
        let (ph, eh) = two_prod(a, b);
        assert!(ps.is_infinite() && ps.is_sign_positive() == pos_inf);
        assert_eq!(es, 0.0, "scalar error must be 0.0 on overflow");
        assert_eq!(
            (ph, eh),
            (ps, es),
            "two_prod hardware/scalar overflow parity failed"
        );
        assert!(!(ph + eh).is_nan());
    }

    // `eft_dot` / `eft_dot_value` overflow in 1-elem, <4-elem, and >=8-elem AVX2 lanes:
    let a8 = [1e200, 1.0, 2.0, 3.0, 4.0, -5.0, 6.0, 7.0, 8.0];
    let b8 = [1e200, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let (hi8, lo8) = eft_dot(&a8, &b8);
    assert_eq!(hi8, f64::INFINITY);
    assert_eq!(lo8, 0.0);
    assert_eq!(eft_dot_value(&a8, &b8), f64::INFINITY);

    let a2 = [f64::MAX, f64::MAX];
    let b2 = [1.0, 1.0];
    let (hi2, lo2) = eft_dot(&a2, &b2);
    assert_eq!(hi2, f64::INFINITY);
    assert_eq!(lo2, 0.0);
    assert_eq!(eft_dot_value(&a2, &b2), f64::INFINITY);

    let aneg = [-1e200, 1.0, 2.0];
    let bneg = [1e200, 1.0, 2.0];
    assert_eq!(eft_dot(&aneg, &bneg), (f64::NEG_INFINITY, 0.0));
    assert_eq!(eft_dot_value(&aneg, &bneg), f64::NEG_INFINITY);
}

#[test]
fn test_lp_f32_const_p_avx2_vs_scalar_and_ridge_zero_blindspot() {
    use crate::lp_f32::solve_chebyshev_ball_lp_fast_opts;

    let mut scratch = ChebLpScratch::new();
    let r_cut = 1e-6;

    for p in 2..=8 {
        // Build 20 oblique unit-normalized rows around origin in R^p.
        let q_obl = 20usize;
        let mut a_base = Vec::with_capacity((q_obl + 2 * p) * p);
        for i in 0..q_obl {
            let mut row = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                let v = (((i * 23 + j * 13 + 5) % 41) as f64 - 20.0) * 0.07;
                row[j] = v;
                n2 += v * v;
            }
            if n2 == 0.0 {
                row[0] = 1.0;
                n2 = 1.0;
            }
            let inv = 1.0 / n2.sqrt();
            for v in &mut row {
                *v *= inv;
            }
            a_base.extend_from_slice(&row);
        }

        // Case 1: Interior polytope (`r* ~ 0.25`)
        let b_int = vec![0.25f64; q_obl];
        let err_int = vec![2e-10f64; q_obl];
        let res_int = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_base,
            &b_int,
            Some(&err_int),
            q_obl,
            p,
            true,
            true,
            false,
            r_cut,
        );
        let ref_int = solve_chebyshev_ball_lp(&a_base, &b_int, Some(&err_int), q_obl, p, true);
        assert_eq!(res_int.status, ChebStatus::Optimal);
        assert!(
            res_int.dual_y.is_empty(),
            "must certify directly in lp_f32 without DualSimplexLp fallback at p={p}"
        );
        assert!((res_int.r_lower_64 - ref_int.r_lower_64).abs() <= 1e-6);

        // Case 2: Thin sliver (`r* = 5e-8 < r_cut = 1e-6`)
        let mut a_thin = a_base.clone();
        let mut b_thin = vec![0.3f64; q_obl];
        let mut err_thin = vec![1e-10f64; q_obl];
        let mut r_pos = vec![0.0f64; p];
        r_pos[0] = 1.0;
        let mut r_neg = vec![0.0f64; p];
        r_neg[0] = -1.0;
        a_thin.extend_from_slice(&r_pos);
        b_thin.push(0.15 + 5e-8);
        err_thin.push(1e-10);
        a_thin.extend_from_slice(&r_neg);
        b_thin.push(-0.15 + 5e-8);
        err_thin.push(1e-10);
        let q_thin = b_thin.len();
        let res_thin = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_thin,
            &b_thin,
            Some(&err_thin),
            q_thin,
            p,
            true,
            true,
            true,
            r_cut,
        );
        assert_eq!(res_thin.status, ChebStatus::Optimal);
        assert!(
            res_thin.dual_y.is_empty(),
            "thin sliver must certify in lp_f32 at p={p}"
        );
        assert!(res_thin.r_lower_64 > 4e-8 && res_thin.r_upper_64 < 6e-8);
        assert_eq!(res_thin.center.len(), p);

        // Case 3: Exact ridge (`r* = 0` with `row_err_norm = 5e-10` > `1e-11`)!
        // `DualSimplexLp` populates non-empty `dual_y`; direct `lp_f32` `cert_zero_or_sub` leaves `dual_y` empty!
        let mut a_ridge = a_base.clone();
        let mut b_ridge = vec![0.3f64; q_obl];
        let mut err_ridge = vec![5e-10f64; q_obl];
        a_ridge.extend_from_slice(&r_pos);
        b_ridge.push(0.12);
        err_ridge.push(5e-10);
        a_ridge.extend_from_slice(&r_neg);
        b_ridge.push(-0.12);
        err_ridge.push(5e-10);
        let q_ridge = b_ridge.len();
        let res_ridge = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_ridge,
            &b_ridge,
            Some(&err_ridge),
            q_ridge,
            p,
            true,
            true,
            true,
            r_cut,
        );
        assert_eq!(res_ridge.status, ChebStatus::Optimal);
        assert!(
            res_ridge.dual_y.is_empty(),
            "r*=0 ridge with row_err_norm=5e-10 MUST certify directly in lp_f32 (0 DualSimplexLp fallback) at p={p}!"
        );
        assert!(res_ridge.r_lower_64 <= 0.0);
        assert!(res_ridge.r_upper_64 <= 1e-9 && res_ridge.r_upper_64 < r_cut);

        // Also test trailing explicit unit-box rows (`include_unit_box = false`, matching `KktSystem`)!
        let mut a_trail = a_ridge.clone();
        let mut b_trail = b_ridge.clone();
        let mut err_trail = err_ridge.clone();
        for j in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                for k in 0..p {
                    a_trail.push(if k == j { sgn } else { 0.0 });
                }
                b_trail.push(1.0);
                err_trail.push(0.0);
            }
        }
        let res_trail = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_trail,
            &b_trail,
            Some(&err_trail),
            b_trail.len(),
            p,
            false,
            true,
            false,
            r_cut,
        );
        assert_eq!(res_trail.status, ChebStatus::Optimal);
        assert!(res_trail.dual_y.is_empty());
        assert!(res_trail.r_lower_64 <= 0.0 && res_trail.r_upper_64 <= 1e-9);

        // Case 4: Shallow infeasible (`r* = -4e-6`), verifying tightened `early_stop_r` & certified `r_upper_64 < 0`!
        let mut a_inf = a_base.clone();
        let mut b_inf = vec![0.3f64; q_obl];
        let mut err_inf = vec![2e-10f64; q_obl];
        a_inf.extend_from_slice(&r_pos);
        b_inf.push(0.10 - 4e-6);
        err_inf.push(2e-10);
        a_inf.extend_from_slice(&r_neg);
        b_inf.push(-0.10 - 4e-6);
        err_inf.push(2e-10);
        let q_inf = b_inf.len();
        let res_inf = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_inf,
            &b_inf,
            Some(&err_inf),
            q_inf,
            p,
            true,
            true,
            true,
            r_cut,
        );
        assert_eq!(res_inf.status, ChebStatus::Infeasible);
        assert!(
            res_inf.r_upper_64 < 0.0,
            "expected r_upper_64 < 0 at p={p}, got {res_inf:?}"
        );
        assert!(
            res_inf.dual_y.is_empty(),
            "infeasible candidate must certify in lp_f32 at p={p}"
        );

        // Direct AVX2 vs Scalar Simplex kernel parity on identical normalized problem (`p in 2..=8`).
        #[cfg(target_arch = "x86_64")]
        if CpuTier::native() >= CpuTier::Avx2Fma {
            let mut sc_av = ChebLpScratch::new();
            let out_av = unsafe {
                crate::lp_f32_avx2::solve_cheb_unit_box_fast_avx2(
                    &mut sc_av,
                    &a_base,
                    &b_int,
                    Some(&err_int),
                    q_obl,
                    p,
                    q_obl,
                    true,
                    true,
                    false,
                    r_cut,
                    None,
                )
            };
            let av_rad = match out_av {
                crate::lp_f32_avx2::FastBoxAvx2Out::Terminal(res) => {
                    assert_eq!(res.status, ChebStatus::Optimal);
                    res.radius
                }
                crate::lp_f32_avx2::FastBoxAvx2Out::NeedStage2 { .. } => sc_av.simplex.x[p] as f64,
                crate::lp_f32_avx2::FastBoxAvx2Out::Fallback => {
                    panic!("unexpected Fallback outcome at p={p}");
                }
            };
            assert!(
                (av_rad - ref_int.radius).abs() <= 1e-5,
                "const-P AVX2 radius mismatch at p={p}: av={av_rad} ref={}",
                ref_int.radius
            );
        }
    }
}

#[test]
fn test_cheb_lp_near_parallel_and_trailing_box_screen() {
    for &p in &[12usize, 20usize] {
        let mut a_rows = Vec::new();
        let mut b_rhs = Vec::new();
        let mut errs = Vec::new();

        // Near-parallel active facets (`1e-13` and `1e-11` perturbations) + redundant Big-M rows.
        for j in 0..p {
            let mut r1 = vec![0.0f64; p];
            r1[j] = 1.0;
            r1[(j + 1) % p] = 0.25;
            let n1 = r1.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in &mut r1 {
                *v /= n1;
            }
            let mut r2 = r1.clone();
            r2[(j + 2) % p] += 5e-14;
            let mut r3 = r1.clone();
            r3[(j + 3) % p] -= 2e-11;

            for (row, rhs) in [(r1, 0.15), (r2, 0.15 + 1e-13), (r3, 0.15 + 3e-10)] {
                a_rows.extend_from_slice(&row);
                b_rhs.push(rhs);
                errs.push(1e-12);
            }

            let mut big_m = vec![0.1f64; p];
            big_m[j] = 1.0;
            a_rows.extend_from_slice(&big_m);
            b_rhs.push(1e4);
            errs.push(0.0);
        }

        // Trailing explicit unit-box rows (`include_unit_box = false`).
        for j in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                for k in 0..p {
                    a_rows.push(if k == j { sgn } else { 0.0 });
                }
                b_rhs.push(1.0);
                errs.push(0.0);
            }
        }

        let res = solve_chebyshev_ball_lp(&a_rows, &b_rhs, Some(&errs), b_rhs.len(), p, false);
        assert_eq!(res.status, ChebStatus::Optimal, "failed at p={p}: {res:?}");
        assert!(res.r_lower_64 > 0.1 && res.r_upper_64 >= res.r_lower_64);
        assert!((res.r_upper_64 - res.r_lower_64) <= 1e-6);
    }
}

#[test]
fn test_stack_dual_simplex_dir_and_cheb_high_dim() {
    use crate::lp::{StackDualSimplex64, StackLpOutcome, STACK_LP_MAX_D};

    let mut lp = StackDualSimplex64::new();

    // 1) Directional optimization (`init_dir_box`) for pf = 12, 20 (including > 256 constraints for fallback bitset).
    for &pf in &[12usize, 20usize] {
        assert!(pf < STACK_LP_MAX_D);
        let mut lp_a = Vec::new();
        let mut lp_b = Vec::new();
        // Add 260 non-tight oblique rows to exercise `i >= 256` basis lookup, plus one tight tilted facet.
        for r in 0..260usize {
            let mut row = vec![0.0f64; pf];
            row[r % pf] = 1.0;
            row[(r + 1) % pf] = 0.25;
            let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in &mut row {
                *v /= nrm;
            }
            lp_a.extend_from_slice(&row);
            lp_b.push(2.0 + 0.01 * (r as f64));
        }
        // Tight constraint: x_0 + x_1 <= 0.35 (normalized)
        let mut tight = vec![0.0f64; pf];
        tight[0] = std::f64::consts::FRAC_1_SQRT_2;
        tight[1] = std::f64::consts::FRAC_1_SQRT_2;
        lp_a.extend_from_slice(&tight);
        lp_b.push(0.35 * std::f64::consts::FRAC_1_SQRT_2);

        let box_base = lp_b.len();
        for k in 0..pf {
            for &(sgn, bnd) in &[(1.0f64, 1.0f64), (-1.0f64, 1.0f64)] {
                for col in 0..pf {
                    lp_a.push(if col == k { sgn } else { 0.0 });
                }
                lp_b.push(bnd);
            }
        }
        let m_lp = lp_b.len();
        let mut dir = vec![0.0f64; pf];
        dir[0] = 1.0;
        dir[1] = 1.0;

        lp.init_dir_box(pf, box_base, &dir, &lp_b);
        let out = lp.run_phase2(&lp_a, &lp_b, m_lp, 64, |_| false);
        assert_eq!(out, StackLpOutcome::Optimal, "dir LP failed at pf={pf}");
        let obj: f64 = (0..pf).map(|j| dir[j] * lp.x()[j]).sum();
        assert!(
            (obj - 0.35).abs() <= 1e-9,
            "expected obj=0.35 at pf={pf}, got {obj}"
        );

        let mut y = vec![0.0f64; m_lp];
        assert!(lp.extract_dual_for_dir(&dir, 1e-9, &mut y));
        let dual_obj: f64 = y.iter().zip(lp_b.iter()).map(|(yi, bi)| yi * bi).sum();
        assert!(
            (dual_obj - 0.35).abs() <= 1e-8,
            "dual obj mismatch at pf={pf}: {dual_obj}"
        );
        for j in 0..pf {
            let at_y: f64 = (0..m_lp).map(|i| y[i] * lp_a[i * pf + j]).sum();
            assert!(
                (at_y - dir[j]).abs() <= 1e-8,
                "dual stationarity mismatch dim {j} at pf={pf}: {at_y} vs {}",
                dir[j]
            );
        }
    }

    // 2) Chebyshev separator (`init_cheb_box`) for pf = 12, 20 with early-stop callback.
    for &pf in &[12usize, 20usize] {
        let d = pf + 1;
        let mut lp_a = Vec::new();
        let mut lp_b = Vec::new();
        // Separating pair: x_0 + r <= 0.1 and -x_0 + r <= -0.1 => max r = 0.0
        for &(s0, rhs) in &[(1.0f64, 0.1f64), (-1.0f64, -0.1f64)] {
            for col in 0..pf {
                lp_a.push(if col == 0 { s0 } else { 0.0 });
            }
            lp_a.push(1.0);
            lp_b.push(rhs);
        }
        let box_base = lp_b.len();
        for k in 0..pf {
            for &(sgn, bnd) in &[(1.0f64, 1.0f64), (-1.0f64, 1.0f64)] {
                for col in 0..pf {
                    lp_a.push(if col == k { sgn } else { 0.0 });
                }
                lp_a.push(1.0);
                lp_b.push(bnd);
            }
        }
        let m_lp = lp_b.len();
        lp.init_cheb_box(pf, box_base, 0, &lp_b);
        let out = lp.run_phase2(&lp_a, &lp_b, m_lp, 56, |s| s.x()[pf] <= 1e-4);
        assert!(
            matches!(out, StackLpOutcome::Optimal | StackLpOutcome::EarlyStopped),
            "cheb LP failed at pf={pf}: {out:?}"
        );
        assert!(lp.x()[pf] <= 1e-4);
        let mut dir_r = vec![0.0f64; d];
        dir_r[pf] = 1.0;
        let mut y_bas = vec![0.0f64; d];
        assert!(lp.extract_basis_dual_for_dir(&dir_r, 1e-7, &mut y_bas));
        let sum_y: f64 = y_bas.iter().sum();
        assert!(sum_y > 0.5 && sum_y.is_finite());
        let dual_ub: f64 = (0..d).map(|s| y_bas[s] * lp_b[lp.basis()[s]]).sum::<f64>() / sum_y;
        assert!(
            dual_ub <= 1e-8,
            "expected weak-dual r_ub <= 0 at pf={pf}, got {dual_ub}"
        );
    }
}

#[test]
fn test_tile8_cheb_lp_warm_polish_and_kkt_batch_high_dims() {
    use crate::cheb_lp::{polish_cheb_basis_f64, BasisPolishScratch, PolishBasisOut};
    use crate::lp_f32::{solve_chebyshev_ball_lp_fast_opts, ChebLpF32Warm, ChebLpScratch};
    // (uses crate-level `test_kkt_batch_with_tier` helper)

    let r_cut = 1e-6_f64;
    let mut scratch = ChebLpScratch::new();

    for &p in &[2usize, 7, 8, 9, 12, 16, 17, 20, 25] {
        // 1) Feasible interior problem: `lp_f32` certifies directly without `DualSimplexLp` fallback.
        let q_obl = (p + 8).min(50);
        let mut a = Vec::with_capacity(q_obl * p);
        let mut b = Vec::with_capacity(q_obl);
        let errs = vec![1e-11f64; q_obl];
        for i in 0..q_obl {
            let mut row = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                let v = (((i * 23 + j * 13 + 7) % 29) as f64 - 14.0) * 0.1;
                row[j] = v;
                n2 += v * v;
            }
            let inv = 1.0 / n2.sqrt();
            for v in &mut row {
                *v *= inv;
            }
            a.extend_from_slice(&row);
            b.push(0.32 + 0.015 * (i as f64));
        }

        let res_fast = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a,
            &b,
            Some(&errs),
            q_obl,
            p,
            true,
            true,
            false,
            r_cut,
        );
        let res_ref = solve_chebyshev_ball_lp(&a, &b, Some(&errs), q_obl, p, true);
        assert_eq!(res_fast.status, ChebStatus::Optimal, "failed at p={p}");
        assert_eq!(res_ref.status, ChebStatus::Optimal, "ref failed at p={p}");
        assert!(
            res_fast.dual_y.is_empty(),
            "expected direct f32+f64 cert (0 DualSimplexLp fallback) at p={p}"
        );
        assert!(
            (res_fast.radius - res_ref.radius).abs() <= 1e-6,
            "radius mismatch at p={p}: fast={} ref={}",
            res_fast.radius,
            res_ref.radius
        );
        assert!(res_fast.r_lower_64 <= res_fast.r_upper_64 + 1e-12);

        // 2) `ChebLpF32Warm` incremental cuts at every dimension including p = 17, 20, 25!
        let mut a_warm = Vec::new();
        let mut b_warm = Vec::new();
        let mut e_warm = Vec::new();
        for j in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                for k in 0..p {
                    a_warm.push(if k == j { sgn } else { 0.0 });
                }
                b_warm.push(1.0);
                e_warm.push(0.0);
            }
        }
        let q_init = 2 * p;
        let q_total = q_init + q_obl;
        a_warm.extend_from_slice(&a);
        b_warm.extend_from_slice(&b);
        e_warm.extend_from_slice(&errs);

        let mut warm = ChebLpF32Warm::new_unit_box_prefix(
            &mut scratch,
            &a_warm[..q_init * p],
            &b_warm[..q_init],
            &e_warm[..q_init],
            q_init,
            q_total,
            p,
        )
        .expect("warm init not infeas")
        .expect("warm init must succeed at any p >= 1");
        let mid = q_obl / 2;
        for i in 0..mid {
            let idx = q_init + i;
            assert!(warm
                .push_unit_row(
                    &a_warm[idx * p..(idx + 1) * p],
                    b_warm[idx],
                    e_warm[idx],
                    idx
                )
                .expect("not infeas"));
        }
        let r_mid = warm
            .solve_current(
                &a_warm[..(q_init + mid) * p],
                &b_warm[..q_init + mid],
                r_cut,
            )
            .expect("warm solve mid");
        assert_eq!(r_mid.status, ChebStatus::Optimal);
        for i in mid..q_obl {
            let idx = q_init + i;
            assert!(warm
                .push_unit_row(
                    &a_warm[idx * p..(idx + 1) * p],
                    b_warm[idx],
                    e_warm[idx],
                    idx
                )
                .expect("not infeas"));
        }
        let r_end = warm
            .solve_current(&a_warm, &b_warm, r_cut)
            .expect("warm solve end");
        assert_eq!(r_end.status, ChebStatus::Optimal);
        assert!(
            (r_end.radius - res_ref.radius).abs() <= 1e-6,
            "warm radius mismatch at p={p}: warm={} ref={}",
            r_end.radius,
            res_ref.radius
        );
        let _ = warm;

        // 3) Certified infeasible with full Farkas ray (especially verifying p = 25 never drops cert!).
        let mut a_inf = Vec::new();
        let mut b_inf = Vec::new();
        let mut e_inf = Vec::new();
        // Simplex-like infeasible system needing `p + 1` rows in the Farkas ray:
        // x_j <= -0.02 for j=0..p-1, and -sum_j x_j / sqrt(p) <= -0.02
        for j in 0..p {
            let mut rj = vec![0.0f64; p];
            rj[j] = 1.0;
            a_inf.extend_from_slice(&rj);
            b_inf.push(-0.02);
            e_inf.push(1e-12);
        }
        let inv_sp = 1.0 / (p as f64).sqrt();
        a_inf.extend(std::iter::repeat_n(-inv_sp, p));
        b_inf.push(-0.02);
        e_inf.push(1e-12);
        let q_inf = b_inf.len();
        let res_inf = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_inf,
            &b_inf,
            Some(&e_inf),
            q_inf,
            p,
            true,
            true,
            false,
            r_cut,
        );
        assert_eq!(
            res_inf.status,
            ChebStatus::Infeasible,
            "infeas failed at p={p}"
        );
        assert!(res_inf.r_upper_64 < 0.0);
        assert!(
            !scratch.cert_rows.is_empty(),
            "Farkas cert_rows must be non-empty at p={p} (even for p >= 25!)"
        );
        let mut g_cert = vec![0.0f64; p];
        let mut yb_cert = 0.0f64;
        for &(r_u32, w) in &scratch.cert_rows {
            let ri = r_u32 as usize;
            assert!(ri < q_inf && w.is_finite() && w > 0.0);
            yb_cert += w * b_inf[ri];
            for j in 0..p {
                g_cert[j] += w * a_inf[ri * p + j];
            }
        }
        let ub_box = yb_cert + g_cert.iter().map(|v| v.abs()).sum::<f64>();
        assert!(
            ub_box < 0.0,
            "invalid Farkas cert at p={p}: ub_box={ub_box:.3e}"
        );
    }

    // 4) Direct `polish_cheb_basis_f64` at high parameter dimensions p = 17, 20, 25.
    let mut pws = BasisPolishScratch::default();
    for &p in &[17usize, 20, 25] {
        let d = p + 1;
        let q = p + 2;
        let mut a = Vec::with_capacity(q * p);
        let mut b = Vec::with_capacity(q);
        for i in 0..q {
            let mut row = vec![0.0f64; p];
            row[i % p] = if i < p { 1.0 } else { -1.0 };
            row[(i + 1) % p] = 0.2;
            let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in &mut row {
                *v /= nrm;
            }
            a.extend_from_slice(&row);
            b.push(0.4);
        }
        let kept_idx: Vec<usize> = (0..q).collect();
        let kept_nrm = vec![1.0f64; q];
        let kept_err = vec![0.0f64; q];
        // Start from unit-box basis (not optimal) and let `polish_cheb_basis_f64` run.
        let mut basis = Vec::with_capacity(d);
        basis.push(q);
        basis.push(q + 1);
        for j in 1..p {
            basis.push(q + 2 * j);
        }
        let out = polish_cheb_basis_f64(
            &mut pws, &a, &b, &kept_idx, &kept_nrm, &kept_err, q, p, true, &mut basis,
        );
        assert!(
            matches!(out, Some(PolishBasisOut::Optimal { .. })),
            "polish_cheb_basis_f64 failed at p={p}"
        );
    }

    // 5) `build_kkt_rows_f64_batch` AVX2 vs Scalar parity at high dimensions (`p_eff = 25, 32, 70`).
    for &p_eff in &[25usize, 32, 70] {
        let (n_red, m_ineq) = (6usize, 5usize);
        let a_u_unit: Vec<f64> = (0..m_ineq * n_red)
            .map(|k| (((k * 7 + 3) % 19) as f64 - 9.0) * 0.1)
            .collect();
        let w_const_unit: Vec<f64> = (0..m_ineq).map(|i| 0.5 + 0.1 * (i as f64)).collect();
        let w_th_unit: Vec<f64> = (0..m_ineq * p_eff)
            .map(|k| (((k * 11 + 5) % 23) as f64 - 11.0) * 0.05)
            .collect();
        let a_u_norms = vec![1.0f64; m_ineq];
        let f_u: Vec<f64> = (0..n_red * p_eff)
            .map(|k| (((k * 13 + 1) % 17) as f64 - 8.0) * 0.08)
            .collect();
        let g_u = vec![0.1, -0.2, 0.3, -0.1, 0.05, 0.2];
        let is_active = vec![false; m_ineq];

        let (mut a_sc, mut b_sc, mut e_sc, mut id_sc) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut a_av, mut b_av, mut e_av, mut id_av) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let ok_sc = test_kkt_batch_with_tier(
            &a_u_unit,
            &w_const_unit,
            &w_th_unit,
            &a_u_norms,
            &f_u,
            &g_u,
            &is_active,
            m_ineq,
            n_red,
            p_eff,
            1e-14,
            1.0,
            &mut a_sc,
            &mut b_sc,
            &mut e_sc,
            &mut id_sc,
            CpuTier::Scalar,
        );
        let ok_av = test_kkt_batch_with_tier(
            &a_u_unit,
            &w_const_unit,
            &w_th_unit,
            &a_u_norms,
            &f_u,
            &g_u,
            &is_active,
            m_ineq,
            n_red,
            p_eff,
            1e-14,
            1.0,
            &mut a_av,
            &mut b_av,
            &mut e_av,
            &mut id_av,
            CpuTier::native(),
        );
        assert_eq!(ok_sc, ok_av);
        assert_eq!(a_sc.len(), a_av.len());
        for (x, y) in a_sc.iter().zip(a_av.iter()) {
            assert!((x - y).abs() <= 1e-13, "p_eff={p_eff} a diff: {x} vs {y}");
        }
        for (x, y) in b_sc.iter().zip(b_av.iter()) {
            assert!((x - y).abs() <= 1e-13, "p_eff={p_eff} b diff: {x} vs {y}");
        }
        for (x, y) in e_sc.iter().zip(e_av.iter()) {
            assert!((x - y).abs() <= 1e-13, "p_eff={p_eff} e diff: {x} vs {y}");
        }
    }
}

#[test]
fn test_degenerate_nan_and_overflow_handling() {
    use crate::cheb_lp::{solve_chebyshev_ball_lp_with_cert, ChebStatus};
    use crate::cpu::CpuTier;
    use crate::lp::{StackDualSimplex64, StackLpOutcome};
    use crate::lp_f32::{
        solve_chebyshev_ball_lp_fast_opts, solve_chebyshev_ball_lp_fast_trailing_box, ChebLpScratch,
    };
    // (uses crate-level `test_kkt_batch_with_tier` helper)

    // 4 degenerate constant-row counterexamples on both `CAP_P=8` (`p=2`) and
    // `CAP_P=32` (`p=10`) must match the f64 reference & scalar tier identically.
    let mut sc = ChebLpScratch::new();
    for &p in &[2usize, 10] {
        let mut a_zero = vec![0.0f64; p];
        let mut a_tiny = vec![0.0f64; p];
        a_tiny[0] = 1e-15;

        let cases: &[(&str, &[f64], f64, Option<&[f64]>, bool)] = &[
            ("zero_row_err_1e10", &a_zero, -1e-12, Some(&[1e-10]), false),
            ("tiny_row_neg_b", &a_tiny, -5e-16, None, false),
            ("tiny_row_pos_b", &a_tiny, 5e-16, None, false),
            ("unit_zero_row_neg_b", &a_zero, -1e-15, None, true),
        ];
        for &(name, row, b_val, err_opt, unit_rows) in cases {
            let b = [b_val];
            let r_fast = solve_chebyshev_ball_lp_fast_opts(
                &mut sc, row, &b, err_opt, 1, p, true, unit_rows, false, 1e-6,
            );
            let r_ref = solve_chebyshev_ball_lp_with_cert(row, &b, err_opt, 1, p, true, None, None);
            assert_eq!(
                r_fast.status,
                ChebStatus::AmbiguousConstantRow { row_idx: 0 },
                "p={p} case={name}: fast path must return AmbiguousConstantRow, got {:?}",
                r_fast.status
            );
            assert_eq!(
                r_fast.status, r_ref.status,
                "p={p} case={name}: fast vs f64 reference mismatch"
            );
        }

        // Overflow-safe norm for `||a_i||_2 > 1.34e154`.
        a_zero[0] = 1e200;
        let r_inf = solve_chebyshev_ball_lp_fast_opts(
            &mut sc,
            &a_zero,
            &[-2e200],
            None,
            1,
            p,
            true,
            false,
            false,
            1e-6,
        );
        let r_inf_ref =
            solve_chebyshev_ball_lp_with_cert(&a_zero, &[-2e200], None, 1, p, true, None, None);
        assert_eq!(r_inf.status, ChebStatus::Infeasible, "p={p} 1e200 infeas");
        assert_eq!(r_inf.status, r_inf_ref.status);
        assert!(r_inf.r_upper_64 < 0.0 && !sc.cert_rows.is_empty());

        let r_opt = solve_chebyshev_ball_lp_fast_opts(
            &mut sc,
            &a_zero,
            &[1e200],
            None,
            1,
            p,
            true,
            false,
            false,
            1e-6,
        );
        let r_opt_ref =
            solve_chebyshev_ball_lp_with_cert(&a_zero, &[1e200], None, 1, p, true, None, None);
        assert_eq!(r_opt.status, ChebStatus::Optimal, "p={p} 1e200 optimal");
        assert_eq!(r_opt.status, r_opt_ref.status);
        assert!(
            (r_opt.radius - 1.0).abs() <= 1e-6,
            "p={p} radius={}",
            r_opt.radius
        );
        assert!(
            (r_opt.r_lower_64 - 1.0).abs() <= 1e-6,
            "p={p} r_lower={}",
            r_opt.r_lower_64
        );

        let a_ovf = vec![1.5e308; p];
        let r_ovf = solve_chebyshev_ball_lp_fast_opts(
            &mut sc,
            &a_ovf,
            &[0.0],
            None,
            1,
            p,
            true,
            false,
            false,
            1e-6,
        );
        let r_ovf_ref =
            solve_chebyshev_ball_lp_with_cert(&a_ovf, &[0.0], None, 1, p, true, None, None);
        assert_eq!(
            r_ovf.status,
            ChebStatus::NumericalError,
            "p={p} >f64::MAX norm must fail closed"
        );
        assert_eq!(r_ovf.status, r_ovf_ref.status);
    }

    // `solve_chebyshev_ball_lp_fast_trailing_box` with `q < 2*p` must not underflow.
    let r_short = solve_chebyshev_ball_lp_fast_trailing_box(
        &mut sc,
        &[1.0, 0.0],
        &[0.5],
        None,
        1,
        2,
        true,
        false,
        1e-6,
    );
    let r_short_ref =
        solve_chebyshev_ball_lp_with_cert(&[1.0, 0.0], &[0.5], None, 1, 2, false, None, None);
    assert_eq!(r_short.status, r_short_ref.status);

    // `build_kkt_rows_f64_batch` must emit `row_err_norm == INFINITY` on NaN (never swallow NaN).
    for &p_eff in &[3usize, 6, 12, 25, 70] {
        let (m_ineq, n_red) = (5usize, 3usize);
        let a_u_unit = vec![0.5f64; m_ineq * n_red];
        let mut w_const_unit = vec![-1.0f64; m_ineq];
        let mut w_th_unit = vec![0.25f64; m_ineq * p_eff];
        // Inject NaN in both bulk slot (row 1) and tail slot (row 4).
        w_th_unit[p_eff] = f64::NAN;
        w_const_unit[4] = f64::NAN;
        let a_u_norms = vec![1.0f64; m_ineq];
        let f_u = vec![0.1f64; n_red * p_eff];
        let g_u = vec![0.1f64; n_red];
        let is_active = vec![false; m_ineq];

        for tier in [CpuTier::Scalar, CpuTier::native()] {
            let (mut a_o, mut b_o, mut e_o, mut id_o) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let ok = test_kkt_batch_with_tier(
                &a_u_unit,
                &w_const_unit,
                &w_th_unit,
                &a_u_norms,
                &f_u,
                &g_u,
                &is_active,
                m_ineq,
                n_red,
                p_eff,
                1e-14,
                1.0,
                &mut a_o,
                &mut b_o,
                &mut e_o,
                &mut id_o,
                tier,
            );
            assert!(
                !ok,
                "p_eff={p_eff} tier={tier:?} must report !all_nonzero_finite on NaN"
            );
            assert_eq!(
                e_o[1],
                f64::INFINITY,
                "p_eff={p_eff} tier={tier:?} bulk NaN row must emit +Inf err"
            );
            assert_eq!(
                e_o[4],
                f64::INFINITY,
                "p_eff={p_eff} tier={tier:?} tail NaN row must emit +Inf err"
            );
            assert!(e_o[0].is_finite() && e_o[2].is_finite() && e_o[3].is_finite());
        }
    }

    // `StackDualSimplex64::run_phase2` must fail closed (`DualUnbounded`) on NaN in `lp_a`/`lp_b`.
    let d = 3usize;
    let mut lp_a = vec![
        1.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        -1.0,
        f64::NAN,
        1.0,
        0.0,
    ];
    let mut lp_b = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    let mut sx = StackDualSimplex64::new();
    let dir = [1.0, 0.0, 0.0];
    sx.init_dir_box(d, 0, &dir, &lp_b);
    assert_eq!(
        sx.run_phase2(&lp_a, &lp_b, 7, 32, |_| false),
        StackLpOutcome::DualUnbounded,
        "NaN in lp_a must fail closed to DualUnbounded"
    );

    lp_a[6 * d] = 1.0;
    lp_b[6] = f64::NAN;
    sx.init_dir_box(d, 0, &dir, &lp_b);
    assert_eq!(
        sx.run_phase2(&lp_a, &lp_b, 7, 32, |_| false),
        StackLpOutcome::DualUnbounded,
        "NaN in lp_b must fail closed to DualUnbounded"
    );
}

#[test]
fn test_eft_whitening_refinement_and_diag_invariance() {
    use crate::eft::{eft_dot, two_sum};
    use crate::linalg::solve_lower_in_place;

    // 1. Ill-conditioned dense SPD H = L L^T with signed off-diagonals across cond(L_H) in {1e2, 1e3, 1e4}.
    let n = 10usize;
    let m = 8usize;
    let p = 3usize;
    for &cond_target in &[1e2_f64, 1e3, 1e4] {
        let mut l_true = vec![0.0f64; n * n];
        for i in 0..n {
            let t = (i as f64) / ((n - 1) as f64);
            let diag = cond_target.powf(-t);
            l_true[i * n + i] = diag;
            for j in 0..i {
                let sgn = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                l_true[i * n + j] = sgn * 0.45 * diag * (1.0 + 0.1 * ((i * 3 + j) % 5) as f64);
            }
        }
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f64;
                for c in 0..=i.min(j) {
                    s += l_true[i * n + c] * l_true[j * n + c];
                }
                h[i * n + j] = s;
            }
        }
        let f: Vec<f64> = (0..n)
            .map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) * 1.7)
            .collect();
        let f_th: Vec<f64> = (0..n * p)
            .map(|k| (((k * 13 + 5) % 17) as f64 - 8.0) * 0.6)
            .collect();
        let mut a = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                a[i * n + j] = (((i * 19 + j * 7 + 1) % 23) as f64 - 11.0) * 0.3;
            }
        }
        let b: Vec<f64> = (0..m).map(|i| 2.0 + 0.5 * (i as f64)).collect();
        let b_th: Vec<f64> = (0..m * p)
            .map(|k| (((k * 5 + 2) % 9) as f64 - 4.0) * 0.25)
            .collect();

        let raw = MpqpRaw {
            n,
            m,
            p,
            n_eq: 0,
            k_th: 0,
            h,
            f: f.clone(),
            f_th: f_th.clone(),
            a: a.clone(),
            b: b.clone(),
            b_th: b_th.clone(),
            eq: Vec::new(),
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            flags: 0,
            meta_json: String::new(),
        };
        let prob = NormalizedProblem::from_raw(&raw).expect("dense SPD problem normalizes");
        assert!(prob.cond_l_h > 10.0);
        let lh = prob.l_h.as_deref().expect("Cholesky factor");
        let au = prob.a_u.as_deref().expect("a_u");
        let uc = prob.u_shift_c.as_deref().expect("u_shift_c");
        let uth = prob.u_shift_th.as_deref().expect("u_shift_th");
        let wc = prob.w_const.as_deref().expect("w_const");
        let wt = prob.w_th.as_deref().expect("w_th");

        // Compare 106-bit residual of refined vs unrefined solve for u_c and every row of a_u.
        let mut uc_plain: Vec<f64> = prob.f_red.iter().map(|&v| -v).collect();
        solve_lower_in_place(lh, n, &mut uc_plain);
        let res_l2 = |rhs: &[f64], x: &[f64]| -> f64 {
            let mut s2 = 0.0f64;
            for d in 0..n {
                let (dh, dl) = eft_dot(&lh[d * n..=d * n + d], &x[..=d]);
                let (sh, sl) = two_sum(rhs[d], -dh);
                let r = sh + (sl - dl);
                s2 += r * r;
            }
            s2.sqrt()
        };
        let neg_f: Vec<f64> = prob.f_red.iter().map(|&v| -v).collect();
        let r_uc_ref = res_l2(&neg_f, uc);
        let r_uc_plain = res_l2(&neg_f, &uc_plain);
        let f_norm = neg_f.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            r_uc_ref <= r_uc_plain * (1.0 + 1e-12),
            "EFT-refined u_c residual ({r_uc_ref:.3e}) must not exceed plain ({r_uc_plain:.3e})"
        );
        assert!(
            r_uc_ref <= 1e-14 * f_norm * cond_target.max(1.0),
            "refined u_c residual too large at cond={cond_target}: {r_uc_ref:.3e}"
        );

        for i in 0..m {
            let a_row = &prob.a_ineq[i * n..(i + 1) * n];
            let au_row = &au[i * n..(i + 1) * n];
            let mut au_plain = a_row.to_vec();
            solve_lower_in_place(lh, n, &mut au_plain);
            let r_ref = res_l2(a_row, au_row);
            let r_plain = res_l2(a_row, &au_plain);
            assert!(
                r_ref <= r_plain * (1.0 + 1e-12),
                "row {i} EFT residual ({r_ref:.3e}) > plain ({r_plain:.3e})"
            );

            // Check 106-bit w_const and w_th formation accuracy.
            let (dh, dl) = eft_dot(au_row, uc);
            let (sh, sl) = two_sum(prob.b_ineq[i], -dh);
            let wc_ref = sh + (sl - dl);
            let scale_c =
                prob.b_ineq[i].abs() + (0..n).map(|d| (au_row[d] * uc[d]).abs()).sum::<f64>() + 1.0;
            assert!(
                (wc[i] - wc_ref).abs() <= 1e-15 * scale_c,
                "w_const[{i}] mismatch: {:.3e}",
                (wc[i] - wc_ref).abs()
            );
            for t in 0..p {
                let col: Vec<f64> = (0..n).map(|d| uth[d * p + t]).collect();
                let (th_h, th_l) = eft_dot(au_row, &col);
                let (st_h, st_l) = two_sum(prob.b_th_ineq[i * p + t], -th_h);
                let wt_ref = st_h + (st_l - th_l);
                let scale_t = prob.b_th_ineq[i * p + t].abs()
                    + (0..n).map(|d| (au_row[d] * col[d]).abs()).sum::<f64>()
                    + 1.0;
                assert!(
                    (wt[i * p + t] - wt_ref).abs() <= 1e-15 * scale_t,
                    "w_th[{i},{t}] mismatch: {:.3e}",
                    (wt[i * p + t] - wt_ref).abs()
                );
            }
        }
    }

    // 2. Diagonal H invariance: exact elementwise division (zero EFT branch overhead/drift).
    let n_d = 6usize;
    let mut h_diag = vec![0.0f64; n_d * n_d];
    let diags = [1.0, 1e-2, 1e-4, 1e-6, 1e-8, 4.0];
    for i in 0..n_d {
        h_diag[i * n_d + i] = diags[i];
    }
    let raw_d = MpqpRaw {
        n: n_d,
        m: 4,
        p: 2,
        n_eq: 0,
        k_th: 0,
        h: h_diag,
        f: vec![1.0, -2.0, 0.5, 3.0, -1.5, 0.25],
        f_th: vec![0.3; n_d * 2],
        a: (0..4 * n_d).map(|k| ((k % 7) as f64) - 3.0).collect(),
        b: vec![2.0; 4],
        b_th: vec![0.1; 8],
        eq: Vec::new(),
        thmin: vec![-1.0; 2],
        thmax: vec![1.0; 2],
        ath: Vec::new(),
        bth: Vec::new(),
        flags: 0,
        meta_json: String::new(),
    };
    let prob_d = NormalizedProblem::from_raw(&raw_d).expect("diag problem normalizes");
    assert!(prob_d.cond_l_h >= 1e4 - 1.0);
    let lh_d = prob_d.l_h.as_deref().unwrap();
    let au_d = prob_d.a_u.as_deref().unwrap();
    for i in 0..4 {
        for j in 0..n_d {
            let expected = prob_d.a_ineq[i * n_d + j] / lh_d[j * n_d + j];
            assert_eq!(
                au_d[i * n_d + j].to_bits(),
                expected.to_bits(),
                "diagonal H whitening must remain exact bit-for-bit division"
            );
        }
    }
}

#[test]
fn test_k_th_extreme_shift_overflow_underflow_and_nonpow2() {
    // 1. Huge `theta_center = [1e8, -1e8]` translation cancellation + non-pow2 `theta_scale`
    //    + extreme `1e200` / `1e-200` parameter polytope rows:
    //    `A_th` is column-major `(p x k_th)` = `ath[j * k_th + c]`.
    let k_th = 3usize;
    let ath = vec![
        // j = 0 across c = 0, 1, 2
        1.0, 1e200, 0.0, // j = 1 across c = 0, 1, 2
        1.0, 0.0, 1e-200,
    ];
    // c = 0: th0 + th1 <= 0.3  (at theta_center = [1e8, -1e8], exact shifted rhs = 0.3!)
    // c = 1: 1e200 * (th0 - 1e8) <= 0.5e200 -> after shift with theta_center[0] = 1e8:
    //        use bth[1] = 1e200 * (1e8 + 0.5) = 1.000000005e208 -> test pure 1e200 scaling with zero center below!
    // Here test cancellation at c=0 with theta_center = [1e8, -1e8], theta_scale = [1.0, 1.0].
    let raw_shift = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        n_eq: 0,
        k_th: 1,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![1.0, 0.0, 0.0, 1.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0; 4],
        eq: Vec::new(),
        thmin: vec![1e8 - 1.0, -1e8 - 1.0],
        thmax: vec![1e8 + 1.0, -1e8 + 1.0],
        ath: vec![1.0, 1.0],
        bth: vec![0.3],
        flags: 0,
        meta_json: String::new(),
    };
    let prob_shift = NormalizedProblem::from_raw(&raw_shift).expect("shift k_th normalizes");
    assert_eq!(prob_shift.k_th_norm, 1);
    assert!(prob_shift.a_th_norm_is_unit);
    let expected_b = 0.3 / 2.0_f64.sqrt();
    assert!(
        (prob_shift.b_th_norm[0] - expected_b).abs() <= 1e-15,
        "106-bit shifted b_th_norm={:.17e} vs expected={:.17e}",
        prob_shift.b_th_norm[0],
        expected_b
    );
    assert!(
        prob_shift.b_th_norm_err[0].is_finite() && prob_shift.b_th_norm_err[0] < 1e-14,
        "b_th_norm_err should be tight: {:.3e}",
        prob_shift.b_th_norm_err[0]
    );
    let nrm0 = (prob_shift.a_th_norm[0].powi(2) + prob_shift.a_th_norm[1].powi(2)).sqrt();
    assert!((nrm0 - 1.0).abs() <= 1e-15);

    // 2. Overflow (`1e200`) and underflow (`1e-200`) unitization with non-power-of-2 `theta_scale = [0.3, 0.7]`.
    let raw_ext = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        n_eq: 0,
        k_th,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![1.0, 0.0, 0.0, 1.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0; 4],
        eq: Vec::new(),
        thmin: vec![-0.3, -0.7],
        thmax: vec![0.3, 0.7],
        ath,
        bth: vec![0.5, 0.15e200, 0.35e-200],
        flags: 0,
        meta_json: String::new(),
    };
    let prob_ext = NormalizedProblem::from_raw(&raw_ext).expect("extreme scale k_th normalizes");
    assert_eq!(
        prob_ext.k_th_norm, 3,
        "1e-200 row must NOT be dropped as zero"
    );
    assert!(prob_ext.a_th_norm_is_unit);
    assert_eq!(prob_ext.b_th_norm_err.len(), 3);
    // Row 1: 1e200 * (0.3 * th_norm_0) <= 0.15e200 => th_norm_0 <= 0.5
    assert!((prob_ext.a_th_norm[2] - 1.0).abs() <= 1e-15 && prob_ext.a_th_norm[3] == 0.0);
    assert!((prob_ext.b_th_norm[1] - 0.5).abs() <= 1e-15);
    // Row 2: 1e-200 * (0.7 * th_norm_1) <= 0.35e-200 => th_norm_1 <= 0.5
    assert!(prob_ext.a_th_norm[4] == 0.0 && (prob_ext.a_th_norm[5] - 1.0).abs() <= 1e-15);
    assert!((prob_ext.b_th_norm[2] - 0.5).abs() <= 1e-15);
    // Non-power-of-2 theta_scale must produce non-zero scaling error in b_th_norm_err.
    for c in 0..3 {
        assert!(
            prob_ext.b_th_norm_err[c].is_finite() && prob_ext.b_th_norm_err[c] >= f64::EPSILON,
            "row {c} b_th_norm_err={:.3e} must include non-pow2 scaling error",
            prob_ext.b_th_norm_err[c]
        );
    }
}

#[test]
fn test_k_th_extreme_thmax_1e307_no_slope_underflow_and_nonfinite() {
    use crate::problem::NormalizedProblem;

    // 1. Extreme tilt case: `thmax = 1e307`, `ath = [1.0, 1e-135]`,
    //    `theta_scale = [1e175, 1e307]`, `bth = 1e307`.
    //    Naive scaling with `pre_sc ~ 1e-307` would flush `ath[1] * pre_sc = 1e-442 -> 0.0`;
    //    exponent-separated slope scaling must preserve the `1e-3` tilt to full precision.
    let raw_tilt = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        n_eq: 0,
        k_th: 1,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0; 4],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![1.0, 1.0],
        b_th: vec![0.0; 4],
        eq: Vec::new(),
        thmin: vec![0.0, 0.0],
        thmax: vec![2e175, 2e307], // theta_center = [1e175, 1e307], theta_scale = [1e175, 1e307]
        ath: vec![1.0, 1e-135],    // v_th = [1e175, 1e172] => 1e-3 tilt!
        bth: vec![1.5e175 + 1e172],
        flags: 0,
        meta_json: String::new(),
    };
    let prob_tilt = NormalizedProblem::from_raw(&raw_tilt).expect("normalize extreme tilt");
    assert_eq!(prob_tilt.k_th_norm, 1);
    assert!(prob_tilt.a_th_norm_is_unit);
    let expected_ratio = 1e-3_f64;
    let got_ratio = prob_tilt.a_th_norm[1] / prob_tilt.a_th_norm[0];
    assert!(
        (got_ratio - expected_ratio).abs() <= 1e-12 * expected_ratio,
        "1e-3 tilt MUST NOT be flushed to zero: got ratio={got_ratio:.15e}, expected={expected_ratio:.15e}"
    );
    let nrm = (prob_tilt.a_th_norm[0].powi(2) + prob_tilt.a_th_norm[1].powi(2)).sqrt();
    assert!((nrm - 1.0).abs() <= 1e-14);
    assert!(prob_tilt.b_th_norm[0].is_finite() && prob_tilt.b_th_norm_err[0].is_finite());

    // 2. True >2^960 intra-row slope dynamic range must fail closed (`b_th_norm_err = INF`,
    //    `a_th_norm_is_unit = false`) instead of silently dropping the tiny slope entry.
    let mut raw_uf = raw_tilt.clone();
    raw_uf.thmin = vec![-1e307, -1e307];
    raw_uf.thmax = vec![1e307, 1e307];
    raw_uf.ath = vec![1.0, 1e-300];
    raw_uf.bth = vec![1e307];
    let prob_uf = NormalizedProblem::from_raw(&raw_uf).expect("normalize slope underflow");
    assert!(!prob_uf.a_th_norm_is_unit);
    assert!(prob_uf.b_th_norm_err[0].is_infinite());

    // 3. Huge `theta_scale = [1e307, 1e307]` with `ath = [1e10, 1e10]` must NOT overflow!
    let mut raw_ov = raw_tilt.clone();
    raw_ov.thmin = vec![-1e307, -1e307];
    raw_ov.thmax = vec![1e307, 1e307];
    raw_ov.ath = vec![1e10, 1e10];
    raw_ov.bth = vec![1e307];
    let prob_ov = NormalizedProblem::from_raw(&raw_ov).expect("normalize huge theta_scale");
    assert_eq!(prob_ov.k_th_norm, 1);
    assert!(prob_ov.a_th_norm_is_unit);
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    assert!((prob_ov.a_th_norm[0] - inv_s2).abs() <= 1e-14);
    assert!((prob_ov.a_th_norm[1] - inv_s2).abs() <= 1e-14);
    assert!((prob_ov.b_th_norm[0] - 1e-10 * inv_s2).abs() <= 1e-22);

    // 4. Non-finite `raw.bth[0]` / `raw.ath` must reject or fail closed.
    let mut raw_nan = raw_tilt.clone();
    raw_nan.bth = vec![f64::NAN];
    match NormalizedProblem::from_raw(&raw_nan) {
        Err(_) => {}
        Ok(p) => {
            assert!(!p.a_th_norm_is_unit);
            assert!(p.b_th_norm_err[0].is_infinite());
        }
    }
}

#[test]
fn test_packed_cheb_basis_encode_decode_and_flips() {
    use crate::cheb_lp::{
        PackedChebBasis, PackedChebRow, PACKED_CHEB_BASIS_MAX_D, PACKED_CHEB_BASIS_MAX_IDX,
    };

    assert_eq!(std::mem::size_of::<PackedChebBasis>(), 68);
    assert!(PackedChebBasis::empty().is_empty());

    let sample_rows = [
        PackedChebRow::Dual(0),
        PackedChebRow::Dual(PACKED_CHEB_BASIS_MAX_IDX as u16),
        PackedChebRow::Inactive(0),
        PackedChebRow::Inactive(PACKED_CHEB_BASIS_MAX_IDX as u16),
        PackedChebRow::DomainBox(0),
        PackedChebRow::DomainBox(63),
        PackedChebRow::DomainCut(0),
        PackedChebRow::DomainCut(PACKED_CHEB_BASIS_MAX_IDX as u16),
    ];
    let basis = PackedChebBasis::from_rows(&sample_rows).expect("valid 8-row packed basis");
    assert_eq!(basis.len(), sample_rows.len());
    for (k, &expected) in sample_rows.iter().enumerate() {
        assert_eq!(
            PackedChebBasis::decode_slot(basis.rows[k]),
            Some(expected),
            "slot {k} round-trip mismatch"
        );
    }

    // Out-of-range indices MUST return `None` (never silently truncate/collide!).
    assert_eq!(
        PackedChebBasis::encode_dual(PACKED_CHEB_BASIS_MAX_IDX + 1),
        None
    );
    assert_eq!(
        PackedChebBasis::encode_inactive(PACKED_CHEB_BASIS_MAX_IDX + 1),
        None
    );
    assert_eq!(
        PackedChebBasis::encode_domain_cut(PACKED_CHEB_BASIS_MAX_IDX + 1),
        None
    );
    assert_eq!(PackedChebBasis::encode_domain_box(64), None);
    assert_eq!(PackedChebBasis::encode_domain_box_dim_sign(32, 1), None);
    assert_eq!(PackedChebBasis::encode_domain_box_dim_sign(0, 0), None);
    assert_eq!(
        PackedChebBasis::encode_domain_box_dim_sign(5, 1),
        PackedChebBasis::encode_domain_box(10)
    );
    assert_eq!(
        PackedChebBasis::encode_domain_box_dim_sign(5, -1),
        PackedChebBasis::encode_domain_box(11)
    );
    assert_eq!(PackedChebBasis::from_rows(&[]), None);
    assert_eq!(
        PackedChebBasis::from_rows(&[PackedChebRow::Dual(0); PACKED_CHEB_BASIS_MAX_D + 1]),
        None
    );
    assert!(
        PackedChebBasis::from_rows(&[PackedChebRow::Dual(1); PACKED_CHEB_BASIS_MAX_D]).is_some()
    );

    // Pure in-place and copy flips (`Inactive <-> Dual` and 1-exchange).
    let (f1, s1) = basis.flipped_inactive_to_dual(PACKED_CHEB_BASIS_MAX_IDX);
    assert_eq!(s1, Some(3));
    assert_eq!(
        PackedChebBasis::decode_slot(f1.rows[3]),
        Some(PackedChebRow::Dual(PACKED_CHEB_BASIS_MAX_IDX as u16))
    );
    let (f2, s2) = f1.flipped_dual_to_inactive(0);
    assert_eq!(s2, Some(0));
    assert_eq!(
        PackedChebBasis::decode_slot(f2.rows[0]),
        Some(PackedChebRow::Inactive(0))
    );
    let (fx, sx) = basis.flipped_exchange(0, PACKED_CHEB_BASIS_MAX_IDX);
    assert_eq!(sx, Some(3));
    assert_eq!(
        PackedChebBasis::decode_slot(fx.rows[0]),
        Some(PackedChebRow::Inactive(0))
    );
    assert_eq!(
        PackedChebBasis::decode_slot(fx.rows[3]),
        Some(PackedChebRow::Dual(PACKED_CHEB_BASIS_MAX_IDX as u16))
    );
}

#[test]
fn test_warm_basis_cases_1_2_3_dual_path_and_zero_trust() {
    use crate::cheb_lp::{PACKED_CHEB_BASIS_MAX_D, WARM_BASIS_INVALID};
    use crate::lp_f32::{
        solve_chebyshev_ball_lp_fast_opts_warm, try_init_warm_basis_box_inner_f32,
        try_init_warm_basis_soa_f32, ChebDualSimplexState, ChebLpF32Warm, ChebLpScratch,
        ScalarCertOps, FAST_LD,
    };

    let r_cut = 1e-6_f64;
    let mut scratch = ChebLpScratch::new();

    // 1. Case 1 (0-pivot optimal + 0-pivot infeasible) across dims `p = 2, 5, 8, 12`
    //    exercising BOTH implicit-box (AVX2 on x86_64) AND explicit leading-box SoA paths!
    for &p in &[2usize, 5, 8, 12] {
        let d = p + 1;
        // Include inner box `±e_j <= 0.4` strictly inside `[-1, 1]^p` plus 10 oblique rows
        // so all optimal basis rows are real (`sum_{real} y_k == 1.0`), ensuring shifted RHS
        // gives exact `r_0 = -0.08` without tripping single-row box screen.
        let q_obl = 2 * p + 10;
        let mut a = Vec::with_capacity(q_obl * p);
        let mut b = Vec::with_capacity(q_obl);
        let errs = vec![1e-12f64; q_obl];
        for j in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                for k in 0..p {
                    a.push(if k == j { sgn } else { 0.0 });
                }
                b.push(0.4);
            }
        }
        for i in 0..10 {
            let mut row = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                let v = (((i * 17 + j * 11 + 5) % 23) as f64 - 11.0) * 0.1;
                row[j] = v;
                n2 += v * v;
            }
            let inv = 1.0 / n2.sqrt();
            for v in &mut row {
                *v *= inv;
            }
            a.extend_from_slice(&row);
            b.push(0.32 + 0.015 * (i as f64));
        }

        // 1a. Implicit-box cold solve exports terminal basis; warm re-solve converges in 0 pivots!
        let mut basis_io = [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D];
        let res_cold = solve_chebyshev_ball_lp_fast_opts_warm(
            &mut scratch,
            &a,
            &b,
            Some(&errs),
            q_obl,
            p,
            true,
            true,
            false,
            r_cut,
            Some(&mut basis_io[..d]),
        );
        let res_ref = solve_chebyshev_ball_lp(&a, &b, Some(&errs), q_obl, p, true);
        assert_eq!(res_cold.status, ChebStatus::Optimal);
        assert_eq!(res_ref.status, ChebStatus::Optimal);
        assert!(
            res_cold.iterations > 0,
            "p={p}: cold solve must take >= 1 pivot"
        );
        assert!((res_cold.radius - res_ref.radius).abs() <= 1e-6);
        assert!(basis_io[..d].iter().all(|&r| r != WARM_BASIS_INVALID));

        let mut warm_copy = basis_io;
        let res_warm = solve_chebyshev_ball_lp_fast_opts_warm(
            &mut scratch,
            &a,
            &b,
            Some(&errs),
            q_obl,
            p,
            true,
            true,
            false,
            r_cut,
            Some(&mut warm_copy[..d]),
        );
        assert_eq!(res_warm.status, ChebStatus::Optimal);
        assert_eq!(
            res_warm.iterations, 0,
            "p={p}: exact warm optimal basis must converge in 0 pivots (got {})",
            res_warm.iterations
        );
        assert!((res_warm.radius - res_cold.radius).abs() <= 1e-11);
        assert!((res_warm.r_lower_64 - res_cold.r_lower_64).abs() <= 1e-11);
        assert!((res_warm.r_upper_64 - res_cold.r_upper_64).abs() <= 1e-11);

        // 1b. 0-pivot infeasible instant-kill: tighten RHS uniformly so `r* = -0.08 < -1e-4`.
        let b_inf: Vec<f64> = b.iter().map(|&bi| bi - (res_cold.radius + 0.08)).collect();
        let mut inf_basis = basis_io;
        let res_inf_warm = solve_chebyshev_ball_lp_fast_opts_warm(
            &mut scratch,
            &a,
            &b_inf,
            Some(&errs),
            q_obl,
            p,
            true,
            true,
            false,
            r_cut,
            Some(&mut inf_basis[..d]),
        );
        let res_inf_ref = solve_chebyshev_ball_lp(&a, &b_inf, Some(&errs), q_obl, p, true);
        assert!(
            res_inf_ref.status == ChebStatus::Infeasible || res_inf_ref.r_upper_64 < -0.05,
            "p={p}: reference f64 solve must certify negative Chebyshev radius (status={:?}, r_upper={})",
            res_inf_ref.status,
            res_inf_ref.r_upper_64
        );
        assert_eq!(res_inf_warm.status, ChebStatus::Infeasible);
        assert!(res_inf_warm.r_upper_64 < 0.0);
        assert_eq!(
            res_inf_warm.iterations, 0,
            "p={p}: warm infeasible basis must certify Infeasible in 0 pivots (got {})",
            res_inf_warm.iterations
        );
        assert!(!scratch.cert_rows.is_empty());

        // 1c. Explicit leading-box SoA path (`include_unit_box = false`) parity + `ChebLpF32Warm` warm init!
        let q_lead = 2 * p + q_obl;
        let mut a_lead = Vec::with_capacity(q_lead * p);
        let mut b_lead = Vec::with_capacity(q_lead);
        let mut e_lead = Vec::with_capacity(q_lead);
        for j in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                for k in 0..p {
                    a_lead.push(if k == j { sgn } else { 0.0 });
                }
                b_lead.push(1.0);
                e_lead.push(0.0);
            }
        }
        a_lead.extend_from_slice(&a);
        b_lead.extend_from_slice(&b);
        e_lead.extend_from_slice(&errs);

        let mut soa_io = [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D];
        let res_soa_cold = solve_chebyshev_ball_lp_fast_opts_warm(
            &mut scratch,
            &a_lead,
            &b_lead,
            Some(&e_lead),
            q_lead,
            p,
            false,
            true,
            false,
            r_cut,
            Some(&mut soa_io[..d]),
        );
        assert_eq!(res_soa_cold.status, ChebStatus::Optimal);
        assert!((res_soa_cold.radius - res_cold.radius).abs() <= 1e-6);
        assert!(soa_io[..d].iter().all(|&r| r != WARM_BASIS_INVALID));

        let mut soa_warm_io = soa_io;
        let res_soa_warm = solve_chebyshev_ball_lp_fast_opts_warm(
            &mut scratch,
            &a_lead,
            &b_lead,
            Some(&e_lead),
            q_lead,
            p,
            false,
            true,
            false,
            r_cut,
            Some(&mut soa_warm_io[..d]),
        );
        assert_eq!(res_soa_warm.status, ChebStatus::Optimal);
        assert_eq!(
            res_soa_warm.iterations, 0,
            "p={p}: SoA warm optimal basis must converge in 0 pivots"
        );
        assert!((res_soa_warm.radius - res_cold.radius).abs() <= 1e-6);

        // `ChebLpF32Warm::new_unit_box_prefix_warm` + `export_basis_rows`.
        let mut warm_lp = ChebLpF32Warm::new_unit_box_prefix_warm(
            &mut scratch,
            &a_lead,
            &b_lead,
            &e_lead,
            q_lead,
            q_lead + 4,
            p,
            Some(&soa_io[..d]),
        )
        .expect("warm_lp init")
        .expect("warm_lp Some");
        let res_inc = warm_lp
            .solve_current(&a_lead, &b_lead, r_cut)
            .expect("warm_lp solve_current");
        assert_eq!(res_inc.status, ChebStatus::Optimal);
        assert_eq!(res_inc.iterations, 0);
        let mut exp_rows = [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D];
        assert!(warm_lp.export_basis_rows(&mut exp_rows[..d]));
        assert!(exp_rows[..d].iter().all(|&r| r < q_lead as u32));

        // 1d. Zero-trust adversarial forged bases: duplicates, OOB, collinear, wrong-sign rows
        //     must NEVER return uncertified or wrong answers on either feasible or infeasible LPs!
        let bad_bases: [[u32; 33]; 4] = [
            // Duplicate rows
            [0; 33],
            // Out of bounds
            [999_999; 33],
            // All-positive unit box faces (non-opposing cone -> dual infeasible!)
            {
                let mut arr = [0u32; 33];
                for k in 0..d {
                    arr[k] = (q_obl + (2 * k).min(2 * p - 1)) as u32;
                }
                arr
            },
            // Sentinel invalid
            [WARM_BASIS_INVALID; 33],
        ];
        for mut forged in bad_bases {
            let rf = solve_chebyshev_ball_lp_fast_opts_warm(
                &mut scratch,
                &a,
                &b,
                Some(&errs),
                q_obl,
                p,
                true,
                true,
                false,
                r_cut,
                Some(&mut forged[..d]),
            );
            assert_eq!(rf.status, ChebStatus::Optimal);
            assert!((rf.radius - res_ref.radius).abs() <= 1e-6);
            assert!(rf.r_lower_64 <= rf.r_upper_64 + 1e-11);

            let ri = solve_chebyshev_ball_lp_fast_opts_warm(
                &mut scratch,
                &a,
                &b_inf,
                Some(&errs),
                q_obl,
                p,
                true,
                true,
                false,
                r_cut,
                Some(&mut forged[..d]),
            );
            assert_eq!(ri.status, ChebStatus::Infeasible);
            assert!(ri.r_upper_64 < 0.0);
        }
    }

    // 2. Direct Case 2 (1-step Sherman-Morrison dual repair) & axis-aligned 1-flip box collision
    //    & Case 3 (NaN / zero-norm / singular rejection) on BOTH implicit-box and SoA initializers!
    //    Exact `p = 2` Case-2 construction:
    //      row 0 = (0.6, 0.8), row 1 = (0.6, -0.8), row 2 = (1.0, 0.0)
    //      => B y = e_p gives y = (+1.25, +1.25, -1.5) (exact 1 negative component at slot 2!).
    //      1-step repair replaces slot 2 with Box(-0) = (-1, 0), yielding y' = (0.3125, 0.3125, 0.375)!
    let mut at32 = vec![0.0f32; 2 * FAST_LD];
    let mut b32 = vec![f32::INFINITY; FAST_LD];
    at32[0] = 0.6;
    at32[FAST_LD] = 0.8;
    b32[0] = 0.5;
    at32[1] = 0.6;
    at32[FAST_LD + 1] = -0.8;
    b32[1] = 0.5;
    at32[2] = 1.0;
    at32[FAST_LD + 2] = 0.0;
    b32[2] = 0.2;
    // Row 3 = (-1.0, 0.0) for axis-aligned 1-flip collision test against Box(-0) = row 5 (`n_kept + 1`).
    at32[3] = -1.0;
    at32[FAST_LD + 3] = 0.0;
    b32[3] = 0.0;
    // Row 4 = NaN poisoned row for Case 3 rejection.
    at32[4] = f32::NAN;
    at32[FAST_LD + 4] = 0.0;
    b32[4] = 0.5;
    let n_kept = 5usize;

    let mut st_box = ChebDualSimplexState::default();
    assert!(
        try_init_warm_basis_box_inner_f32::<ScalarCertOps>(
            &at32,
            &b32,
            n_kept,
            2,
            &[0, 1, 2],
            &mut st_box
        ),
        "Case 2 (1 negative y_b) must repair in 1 step on implicit-box initializer"
    );
    assert_eq!(
        st_box.basis[2],
        n_kept + 1,
        "repaired slot 2 must be Box(-0)"
    );
    assert!((st_box.y_b()[0] - 0.3125).abs() < 1e-4);
    assert!((st_box.y_b()[1] - 0.3125).abs() < 1e-4);
    assert!((st_box.y_b()[2] - 0.375).abs() < 1e-4);

    // Axis-aligned 1-flip collision: `[row 3 (-e_0), Box(-0) (-e_0), Box(+1) (+e_1)]` -> swaps Box(-0) to Box(+0)!
    assert!(
        try_init_warm_basis_box_inner_f32::<ScalarCertOps>(
            &at32,
            &b32,
            n_kept,
            2,
            &[3, n_kept + 1, n_kept + 2],
            &mut st_box
        ),
        "axis-aligned 1-flip box collision must swap colliding box face to opposite face"
    );
    assert_eq!(
        st_box.basis[1], n_kept,
        "colliding Box(-0) must flip to Box(+0)"
    );
    assert!((st_box.x[0] - 0.5).abs() < 1e-4 && (st_box.x[2] - 0.5).abs() < 1e-4);

    // Case 3: NaN row & duplicate row must unconditionally reject!
    assert!(!try_init_warm_basis_box_inner_f32::<ScalarCertOps>(
        &at32,
        &b32,
        n_kept,
        2,
        &[0, 1, 4],
        &mut st_box
    ));
    assert!(!try_init_warm_basis_box_inner_f32::<ScalarCertOps>(
        &at32,
        &b32,
        n_kept,
        2,
        &[0, 0, 1],
        &mut st_box
    ));

    // Identical Case 2 + collision + Case 3 verification on `try_init_warm_basis_soa_f32`!
    let mut soa = HalfspaceSoA::<f32>::new();
    soa.prepare_warm(16, 3);
    let q_pad = soa.q_pad;
    let rows_soa: [([f32; 2], f32); 9] = [
        ([0.6, 0.8], 0.5),
        ([0.6, -0.8], 0.5),
        ([1.0, 0.0], 0.2),
        ([-1.0, 0.0], 0.0),
        ([f32::NAN, 0.0], 0.5),
        ([1.0, 0.0], 1.0),  // pos_box[0] = 5
        ([-1.0, 0.0], 1.0), // neg_box[0] = 6
        ([0.0, 1.0], 1.0),  // pos_box[1] = 7
        ([0.0, -1.0], 1.0), // neg_box[1] = 8
    ];
    for (r, &(a_r, b_r)) in rows_soa.iter().enumerate() {
        soa.a_cols[r] = a_r[0];
        soa.a_cols[q_pad + r] = a_r[1];
        soa.a_cols[2 * q_pad + r] = 1.0;
        soa.b[r] = b_r;
        soa.norm_inv[r] = 1.0;
        soa.src_idx[r] = r as u32;
        soa.active_mask[r] = 1;
    }
    soa.q = rows_soa.len();
    soa.seal_tail();
    let pos_box = [5usize, 7];
    let neg_box = [6usize, 8];

    let mut st_soa = ChebDualSimplexState::default();
    assert!(try_init_warm_basis_soa_f32::<ScalarCertOps>(
        &mut soa,
        2,
        &pos_box,
        &neg_box,
        &[0, 1, 2],
        &mut st_soa
    ));
    assert_eq!(st_soa.basis[2], 6);
    assert!((st_soa.y_b()[0] - 0.3125).abs() < 1e-4);
    assert!((st_soa.y_b()[1] - 0.3125).abs() < 1e-4);
    assert!((st_soa.y_b()[2] - 0.375).abs() < 1e-4);
    assert_eq!(soa.active_mask[0], 0);
    assert_eq!(soa.active_mask[1], 0);
    assert_eq!(soa.active_mask[6], 0);
    assert_eq!(soa.active_mask[2], 1);

    assert!(try_init_warm_basis_soa_f32::<ScalarCertOps>(
        &mut soa,
        2,
        &pos_box,
        &neg_box,
        &[3, 6, 7],
        &mut st_soa
    ));
    assert_eq!(st_soa.basis[1], 5);

    // Failed Case 3 must NOT corrupt `soa.active_mask`.
    soa.active_mask[..soa.q].fill(1);
    assert!(!try_init_warm_basis_soa_f32::<ScalarCertOps>(
        &mut soa,
        2,
        &pos_box,
        &neg_box,
        &[0, 1, 4],
        &mut st_soa
    ));
    assert!(soa.active_mask[..soa.q].iter().all(|&m| m == 1));
}

#[test]
fn test_mpqp_raw_view_and_eft_affine_single_source() {
    use crate::eft::{eft_affine_eval, eft_affine_sub, eft_dot_value};
    use crate::eft_cert::{
        verify_kkt_orig, verify_kkt_orig_view, verify_kkt_orig_view_ws, verify_kkt_orig_ws,
    };
    use crate::problem::NormalizedProblem;
    use crate::types::{MpqpRawView, RegionSink};

    // 1) 106-bit EFT affine evaluation & subtraction: catastrophic cancellation + IEEE Inf/NaN.
    let g_big = 1e16_f64;
    let row = [1e16_f64, 1.0_f64];
    let x_add = [-1.0_f64, 1e-3_f64];
    let x_sub = [1.0_f64, -1e-3_f64];
    // Naive `g + eft_dot_value(row, x)` loses the low bits of `1e-3` at 1e16 scale.
    let naive_add = g_big + eft_dot_value(&row, &x_add);
    let exact_add = eft_affine_eval(g_big, &row, &x_add);
    assert!(
        (naive_add - 1e-3).abs() > 1e-4,
        "precondition: naive add must suffer cancellation (got {naive_add:e})"
    );
    assert!(
        (exact_add - 1e-3).abs() <= 1e-18,
        "eft_affine_eval must preserve 106-bit tail (got {exact_add:.17e})"
    );
    let exact_sub = eft_affine_sub(g_big, &row, &x_sub);
    assert!(
        (exact_sub - 1e-3).abs() <= 1e-18,
        "eft_affine_sub must preserve 106-bit tail (got {exact_sub:.17e})"
    );
    // Empty slices return `g`.
    assert_eq!(eft_affine_eval(3.25, &[], &[]), 3.25);
    assert_eq!(eft_affine_sub(3.25, &[], &[]), 3.25);
    // Overflow & infinity preservation (must NOT produce NaN when signs agree!).
    assert_eq!(
        eft_affine_eval(f64::MAX, &[f64::MAX], &[1.0]),
        f64::INFINITY
    );
    assert_eq!(
        eft_affine_sub(f64::MAX, &[-f64::MAX], &[1.0]),
        f64::INFINITY
    );
    assert_eq!(eft_affine_eval(1.0, &[1e200], &[1e200]), f64::INFINITY);
    assert_eq!(eft_affine_sub(1.0, &[1e200], &[1e200]), f64::NEG_INFINITY);
    assert!(eft_affine_eval(f64::INFINITY, &[1e200], &[-1e200]).is_nan());
    assert!(eft_affine_sub(f64::INFINITY, &[1e200], &[1e200]).is_nan());
    assert!(eft_affine_eval(f64::NAN, &[1.0], &[1.0]).is_nan());
    assert!(eft_affine_sub(f64::NAN, &[1.0], &[1.0]).is_nan());
    // Finite extreme inputs where Knuth `two_sum` intermediate `s - g` overflows (`e = NaN`)
    // MUST return finite `s` rather than degrading to `NaN`.
    let g_ext = -3.0 * 2.0f64.powi(970);
    let eval_pos = eft_affine_eval(g_ext, &[f64::MAX], &[1.0]);
    let eval_neg = eft_affine_eval(-g_ext, &[-f64::MAX], &[1.0]);
    assert!(eval_pos.is_finite() && eval_pos == g_ext + f64::MAX);
    assert!(eval_neg.is_finite() && eval_neg == -g_ext - f64::MAX);
    let sub_pos = eft_affine_sub(g_ext, &[-f64::MAX], &[1.0]);
    let sub_neg = eft_affine_sub(-g_ext, &[f64::MAX], &[1.0]);
    assert!(sub_pos.is_finite() && sub_pos == g_ext + f64::MAX);
    assert!(sub_neg.is_finite() && sub_neg == -g_ext - f64::MAX);

    // 2) Zero-copy `MpqpRawView` constructed directly from stack slices (asymmetric H, eq, ath/bth).
    let h = [2.0, 0.3, 0.5, 3.0];
    let f = [0.1, -0.2];
    let f_th = [-1.0, 0.25, 0.5, -1.5];
    let a = [1.0, 1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0];
    let b = [0.5, 0.8, 0.8, 0.9];
    let b_th = [0.2, -0.1, 0.0, 0.1, 0.0, -0.1, 0.05, 0.0];
    let thmin = [-1.0, -2.0];
    let thmax = [1.0, 2.0];
    let ath = [1.0, 1.0];
    let bth = [2.5];
    let eq = [0u32];

    let view = MpqpRawView {
        n: 2,
        m: 4,
        p: 2,
        k_th: 1,
        n_eq: 1,
        flags: FLAG_ROW_MAJOR,
        h: &h,
        f: &f,
        f_th: &f_th,
        a: &a,
        b: &b,
        b_th: &b_th,
        thmin: &thmin,
        thmax: &thmax,
        ath: &ath,
        bth: &bth,
        eq: &eq,
    };
    assert!(view.validate_structure().is_ok());
    let owned = view.to_owned_raw();
    assert_eq!(MpqpRawView::from(&owned), view);
    assert_eq!(owned.as_view(), view);
    assert!(owned.meta_json.is_empty());

    // Method parity (`MpqpRawView` vs `&MpqpRaw`).
    assert_eq!(view.h_sym(0, 1).to_bits(), owned.h_sym(0, 1).to_bits());
    assert!((view.h_sym(0, 1) - 0.4).abs() < 1e-15);
    let z = [0.2, 0.3];
    let theta = [0.4, -0.5];
    let lam = [0.1, 0.0, 0.0, 0.25];
    assert_eq!(
        view.eval_objective(&z, &theta).to_bits(),
        owned.eval_objective(&z, &theta).to_bits()
    );
    assert_eq!(
        view.max_primal_violation(&z, &theta).to_bits(),
        owned.max_primal_violation(&z, &theta).to_bits()
    );
    assert_eq!(
        view.build_kkt_matrix(&[0, 1]),
        owned.build_kkt_matrix(&[0, 1])
    );

    let r_view = verify_kkt_orig_view(view, &theta, &z, &lam);
    let r_raw = verify_kkt_orig(&owned, &theta, &z, &lam);
    assert_eq!(r_view, r_raw);
    let mut ws1 = vec![0.0; view.m + 2 * view.n];
    let mut ws2 = vec![0.0; owned.m + 2 * owned.n];
    assert_eq!(
        verify_kkt_orig_view_ws(view, &theta, &z, &lam, &mut ws1),
        verify_kkt_orig_ws(&owned, &theta, &z, &lam, &mut ws2)
    );

    let norm_v = NormalizedProblem::from_view(view).expect("normalize view");
    let norm_v_u = NormalizedProblem::from_view_unchecked(view).expect("normalize view unchecked");
    let norm_r = NormalizedProblem::from_raw(&owned).expect("normalize raw");
    assert_eq!(norm_v.class, norm_r.class);
    assert_eq!(norm_v.h_red, norm_r.h_red);
    assert_eq!(norm_v.a_ineq, norm_r.a_ineq);
    assert_eq!(norm_v.b_ineq, norm_r.b_ineq);
    assert_eq!(norm_v_u.h_red, norm_r.h_red);

    // Validation error checks on `MpqpRawView`.
    let mut bad_dim = view;
    bad_dim.n = 0;
    assert!(bad_dim.validate_structure().is_err());
    let mut bad_len = view;
    bad_len.b = &b[..3];
    assert!(bad_len.validate_structure().is_err());
    let bad_nan_h = [2.0, f64::NAN, 0.5, 3.0];
    let mut bad_nan = view;
    bad_nan.h = &bad_nan_h;
    assert!(bad_nan.validate_structure().is_err());
    let bad_eq_unsorted = [2u32, 1u32];
    let mut bad_eq = view;
    bad_eq.n_eq = 2;
    bad_eq.eq = &bad_eq_unsorted;
    assert!(bad_eq.validate_structure().is_err());

    // Default `RegionSink::current_bytes` returns 0.
    struct DummySink;
    impl RegionSink for DummySink {
        fn on_region(
            &mut self,
            _v: &crate::types::RegionView<'_>,
        ) -> Result<(), crate::types::SolveStatus> {
            Ok(())
        }
    }
    assert_eq!(DummySink.current_bytes(), 0);
}

#[test]
fn test_dual_simplex_tiny_objective_non_axis_aligned_2d() {
    // Brute-force exact 2D LP solver over all pairwise row intersections to certify exact optimal vertex.
    let brute_2d_opt = |a: &[f64], b: &[f64], c: &[f64]| -> ([f64; 2], f64) {
        let m = b.len();
        let mut best_x = [f64::NAN; 2];
        let mut best_obj = f64::INFINITY;
        for i in 0..m {
            for j in (i + 1)..m {
                let (a00, a01) = (a[2 * i], a[2 * i + 1]);
                let (a10, a11) = (a[2 * j], a[2 * j + 1]);
                let det = a00 * a11 - a01 * a10;
                if det.abs() <= 1e-13 {
                    continue;
                }
                let x0 = (b[i] * a11 - a01 * b[j]) / det;
                let x1 = (a00 * b[j] - b[i] * a10) / det;
                let feas = (0..m).all(|k| a[2 * k] * x0 + a[2 * k + 1] * x1 <= b[k] + 1e-11);
                if feas {
                    let obj = c[0] * x0 + c[1] * x1;
                    if obj < best_obj {
                        best_obj = obj;
                        best_x = [x0, x1];
                    }
                }
            }
        }
        assert!(
            best_obj.is_finite(),
            "2D test polytope must be bounded & feasible"
        );
        (best_x, best_obj)
    };

    let assert_cert_exact =
        |label: &str, a: &[f64], b: &[f64], c: &[f64], x_tol: f64, cert: &crate::lp::LpCert| {
            assert_eq!(
                cert.status,
                LpStatus::Optimal,
                "{label}: expected Optimal, got {:?}",
                cert.status
            );
            let c_norm = c[0].hypot(c[1]);
            let (x_ref, obj_ref) = brute_2d_opt(a, b, c);
            let x_err = (cert.x[0] - x_ref[0])
                .abs()
                .max((cert.x[1] - x_ref[1]).abs());
            assert!(
            x_err <= x_tol,
            "{label}: wrong optimal vertex: got {:?}, expected {:?} (err={x_err:e}, tol={x_tol:e})",
            cert.x,
            x_ref
        );
            // Primal feasibility.
            let m = b.len();
            let mut max_pviol = 0.0f64;
            for i in 0..m {
                let viol = a[2 * i] * cert.x[0] + a[2 * i + 1] * cert.x[1] - b[i];
                max_pviol = max_pviol.max(viol);
            }
            assert!(
                max_pviol <= 1e-12,
                "{label}: primal violation {max_pviol:e}"
            );
            // Dual feasibility and stationarity ||A^T y + c||_inf <= 1e-12 * ||c||.
            assert!(
                cert.y.iter().all(|&v| v.is_finite() && v >= 0.0),
                "{label}: negative/non-finite dual {:?}",
                cert.y
            );
            let mut aty = [0.0f64; 2];
            let mut bty = 0.0f64;
            for i in 0..m {
                aty[0] += a[2 * i] * cert.y[i];
                aty[1] += a[2 * i + 1] * cert.y[i];
                bty += b[i] * cert.y[i];
                let slack = b[i] - (a[2 * i] * cert.x[0] + a[2 * i + 1] * cert.x[1]);
                assert!(
                    (cert.y[i] * slack).abs() <= 1e-12 * c_norm * (1.0 + b[i].abs()),
                    "{label}: complementary slackness failure on row {i}: y={:e}, slack={:e}",
                    cert.y[i],
                    slack
                );
            }
            let dual_res = (aty[0] + c[0]).abs().max((aty[1] + c[1]).abs());
            assert!(
                dual_res <= 1e-12 * c_norm,
                "{label}: dual stationarity residual {dual_res:e} > 1e-12 * ||c|| ({:e})",
                1e-12 * c_norm
            );
            let x_scale = 1.0 + cert.x[0].abs().max(cert.x[1].abs());
            let gap = (cert.objective + bty).abs();
            assert!(
                gap <= 1e-12 * c_norm * x_scale,
                "{label}: duality gap {gap:e} > 1e-12 * ||c|| * (1+||x||)"
            );
            assert!(
                (cert.objective - obj_ref).abs() <= (1e-12 + x_tol) * c_norm * x_scale,
                "{label}: objective mismatch {:e} vs {:e}",
                cert.objective,
                obj_ref
            );
        };

    // 1. Oblique non-axis-aligned 2D polytope with closely spaced ratios at ||c|| = 1e-13
    //    (verifies scale-aware Harris pass-2, Bland tie-breaking, and Phase-I tolerances).
    let a = [
        0.8, 0.6, 0.55, 0.835, -0.7, 0.714, -0.92, -0.392, 0.28, -0.96, 0.96, -0.28,
    ];
    let b = [1.4, 1.38, 1.1, 1.25, 1.15, 1.35];

    let angles = [0.23_f64, 0.78, 1.31, 2.17, 3.42, 4.61, 5.54];
    for (idx, &ang) in angles.iter().enumerate() {
        let c_tiny = [1e-13 * ang.cos(), 1e-13 * ang.sin()];
        let mut lp = DualSimplexLp::new(2, &c_tiny, &a, &b);
        let cert = lp.solve();
        assert_cert_exact(
            &format!("cold_tiny_angle_{idx}"),
            &a,
            &b,
            &c_tiny,
            1e-12,
            &cert,
        );
    }

    // 2. Warm `reoptimize_objective` switching between ||c|| = 1 and ||c|| = 1e-13 across oblique directions.
    let c_unit_0 = [0.6_f64.cos(), 0.6_f64.sin()];
    let mut lp_warm = DualSimplexLp::new(2, &c_unit_0, &a, &b);
    let cert0 = lp_warm.solve();
    assert_cert_exact("warm_init_unit", &a, &b, &c_unit_0, 1e-12, &cert0);

    let seq: [(&str, [f64; 2]); 6] = [
        (
            "unit_to_tiny_opp",
            [-1e-13 * 0.6_f64.cos(), -1e-13 * 0.6_f64.sin()],
        ),
        (
            "tiny_to_tiny_rot1",
            [1e-13 * 1.15_f64.cos(), 1e-13 * 1.15_f64.sin()],
        ),
        (
            "tiny_to_tiny_rot2",
            [1e-13 * 2.45_f64.cos(), 1e-13 * 2.45_f64.sin()],
        ),
        ("tiny_to_unit", [4.1_f64.cos(), 4.1_f64.sin()]),
        (
            "unit_to_tiny_close",
            [1e-13 * 0.79_f64.cos(), 1e-13 * 0.79_f64.sin()],
        ),
        (
            "tiny_to_tiny_same_cone",
            [1e-13 * 0.80_f64.cos(), 1e-13 * 0.80_f64.sin()],
        ),
    ];
    for (name, c_next) in seq {
        let cert = lp_warm.reoptimize_objective(&c_next);
        assert_cert_exact(name, &a, &b, &c_next, 1e-12, &cert);
    }

    // 3. Ill-conditioned 2D oblique basis (cond ~ 1e7 & 1e9) at ||c|| = 1e-13: verifies `y_res_floor`
    //    engages 106-bit EFT-IR refinement on `y_b` instead of being blinded by a hardcoded `1.0` floor.
    for &(eps, x_tol) in &[(1e-7_f64, 1e-8_f64), (1e-9_f64, 1e-6_f64)] {
        let a_ill = [1.0, 1.0, 1.0, 1.0 + eps, -0.6, -0.8, -0.8, 0.6, 0.6, -0.8];
        let b_ill = [1.0, 1.0 + eps / 3.0, 2.0, 2.0, 2.0];
        let c_ill_unit = [
            -(2.0 + 0.3 * eps) / 8.0_f64.sqrt(),
            -(2.0 + 1.3 * eps) / 8.0_f64.sqrt(),
        ];
        let c_ill_tiny = [c_ill_unit[0] * 1e-13, c_ill_unit[1] * 1e-13];

        let mut lp_ill_cold = DualSimplexLp::new(2, &c_ill_tiny, &a_ill, &b_ill);
        let cert_ill_cold = lp_ill_cold.solve();
        assert_cert_exact(
            &format!("ill_cond_{eps:e}_cold_tiny"),
            &a_ill,
            &b_ill,
            &c_ill_tiny,
            x_tol,
            &cert_ill_cold,
        );

        let mut lp_ill_warm = DualSimplexLp::new(2, &[0.6, 0.8], &a_ill, &b_ill);
        let _ = lp_ill_warm.solve();
        let cert_ill_warm = lp_ill_warm.reoptimize_objective(&c_ill_tiny);
        assert_cert_exact(
            &format!("ill_cond_{eps:e}_warm_unit_to_tiny"),
            &a_ill,
            &b_ill,
            &c_ill_tiny,
            x_tol,
            &cert_ill_warm,
        );
        let cert_ill_back = lp_ill_warm.reoptimize_objective(&c_ill_unit);
        assert_cert_exact(
            &format!("ill_cond_{eps:e}_warm_tiny_to_unit"),
            &a_ill,
            &b_ill,
            &c_ill_unit,
            x_tol,
            &cert_ill_back,
        );
    }
}

#[test]
fn dual_simplex_extreme_column_scales_1e12_and_1e_minus_12() {
    // Extreme norm-scaling regression (a): ||A|| = 1e12, cold c=[-1], then reoptimize c=[1], [1e13], [1e-13].
    let a_big = [1e12, -1e12];
    let b_big = [1e12, 1e12];
    let mut lp_big = DualSimplexLp::new(1, &[-1.0], &a_big, &b_big);
    let c0 = lp_big.solve();
    assert_eq!(c0.status, LpStatus::Optimal);
    assert!((c0.x[0] - 1.0).abs() <= 1e-12, "cold big-A x={:?}", c0.x);
    let res0 = (a_big[0] * c0.y[0] + a_big[1] * c0.y[1] + (-1.0)).abs();
    assert!(res0 <= 1e-12, "cold big-A dual res={res0:e}");

    for &c_val in &[1.0f64, 1e13, 1e-13] {
        let cert = lp_big.reoptimize_objective(&[c_val]);
        assert_eq!(
            cert.status,
            LpStatus::Optimal,
            "big-A reopt c={c_val:e} status={:?}",
            cert.status
        );
        assert!(
            (cert.x[0] - (-1.0)).abs() <= 1e-12,
            "big-A reopt c={c_val:e}: expected x=[-1.0], got {:?}",
            cert.x
        );
        let dual_res = (a_big[0] * cert.y[0] + a_big[1] * cert.y[1] + c_val).abs();
        assert!(
            dual_res <= 1e-12 * c_val.abs(),
            "big-A reopt c={c_val:e}: |A^T y + c|={dual_res:e} > 1e-12*|c|"
        );
        assert!(cert.y[0] >= 0.0 && cert.y[1] >= 0.0);
    }

    // Extreme norm-scaling regression (b): ||A|| = 1e-12, cold c=[1.0] must return Optimal (not NumericalError).
    let a_small = [1e-12, -1e-12];
    let b_small = [1e-12, 1e-12];
    let mut lp_small = DualSimplexLp::new(1, &[1.0], &a_small, &b_small);
    let cs0 = lp_small.solve();
    assert_eq!(
        cs0.status,
        LpStatus::Optimal,
        "small-A cold solve must return Optimal, got {:?}",
        cs0.status
    );
    assert!(
        (cs0.x[0] - (-1.0)).abs() <= 1e-12,
        "small-A cold solve expected x=[-1.0], got {:?}",
        cs0.x
    );
    let res_s0 = (a_small[0] * cs0.y[0] + a_small[1] * cs0.y[1] + 1.0).abs();
    assert!(res_s0 <= 1e-12, "small-A cold solve |A^T y + c|={res_s0:e}");
    assert!(cs0.y[0] >= 0.0 && cs0.y[1] >= 0.0);

    for &(c_val, exp_x) in &[(-1.0f64, 1.0f64), (1e13, -1.0), (-1e-13, 1.0)] {
        let cert = lp_small.reoptimize_objective(&[c_val]);
        assert_eq!(
            cert.status,
            LpStatus::Optimal,
            "small-A reopt c={c_val:e} status={:?}",
            cert.status
        );
        assert!(
            (cert.x[0] - exp_x).abs() <= 1e-12,
            "small-A reopt c={c_val:e}: expected x=[{exp_x}], got {:?}",
            cert.x
        );
        let dual_res = (a_small[0] * cert.y[0] + a_small[1] * cert.y[1] + c_val).abs();
        assert!(
            dual_res <= 1e-12 * c_val.abs(),
            "small-A reopt c={c_val:e}: |A^T y + c|={dual_res:e}"
        );
        assert!(cert.y[0] >= 0.0 && cert.y[1] >= 0.0);
    }

    // Extreme underflow (< 1.5e-162), sparse subnormal, zero, and NaN row norms.
    assert!((DualSimplexLp::row_norm_l2(&[1e-170]) - 1e-170).abs() <= 1e-184);
    assert!((DualSimplexLp::row_norm_l2(&[1e-320, 0.0]) - 1e-320).abs() <= 1e-323);
    assert_eq!(DualSimplexLp::row_norm_l2(&[0.0, 0.0]), 0.0);
    assert!(DualSimplexLp::row_norm_l2(&[f64::NAN]).is_nan());
}

#[test]
fn test_dependent_equality_extreme_scale_no_overflow_or_nan() {
    // Dependent equality at 1e308 scale: must neither overflow to Inf nor produce NaN.
    let make_dep = |b1: f64, b_th1: f64| MpqpRaw {
        n: 2,
        m: 2,
        p: 1,
        n_eq: 2,
        k_th: 0,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0],
        a: vec![1.0, 0.0, 1.0, 0.0],
        b: vec![1e308, b1],
        b_th: vec![0.0, b_th1],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0, 1],
        meta_json: String::new(),
    };

    // Consistent duplicate: z0 = 1e308, z0 = 1e308 -> stays feasible with finite domain data.
    let raw_ok = make_dep(1e308, 0.0);
    let norm_ok = NormalizedProblem::from_raw(&raw_ok)
        .expect("consistent 1e308 dependent equality must not error");
    assert_eq!(norm_ok.class, ProblemClass::StrictConvexQp);
    assert!(norm_ok.a_th_norm.iter().all(|v| v.is_finite()));
    assert!(norm_ok.b_th_norm.iter().all(|v| v.is_finite()));

    // Inconsistent duplicate: z0 = 1e308, z0 = -1e308 -> must detect Infeasible (never drop as NaN).
    let raw_inf = make_dep(-1e308, 0.0);
    let norm_inf = NormalizedProblem::from_raw(&raw_inf)
        .expect("inconsistent 1e308 dependent equality must classify cleanly");
    assert_eq!(norm_inf.class, ProblemClass::Infeasible);

    // Parameter-constraining 1e308 dependent equality: z0 = 1e308 and z0 = 1e308 + 1e308*th -> finite unit normal.
    let raw_param = make_dep(1e308, 1e308);
    let norm_param = NormalizedProblem::from_raw(&raw_param)
        .expect("parameter-constraining 1e308 dependent equality must normalize cleanly");
    assert_eq!(norm_param.k_th_norm, 2);
    assert!(norm_param.a_th_norm.iter().all(|v| v.is_finite()));
    assert!(norm_param.b_th_norm.iter().all(|v| v.is_finite()));
}

#[test]
fn test_hessian_classification_scale_invariance_and_micro_negative_eigenvalues() {
    use crate::{classify_problem_with_chol, symmetric_eig_minmax};
    // 1. Micro-negative eigenvalues must classify as NonConvex (never silently PSD).
    for &neg_ev in &[-5e-10_f64, -1e-11_f64] {
        let h = [1.0, 0.0, 0.0, neg_ev];
        let (cls, chol, _, _) = classify_problem_with_chol(&h, 2);
        assert_eq!(
            cls,
            ProblemClass::NonConvex,
            "diag(1.0, {neg_ev:e}) must be NonConvex"
        );
        assert!(chol.is_none());
    }

    // 2. Tiny indefinite Hessians at 1e-15 / 1e-14 must classify as NonConvex (not LinearProgram).
    let h_indef_15 = [1e-15, 2e-15, 2e-15, 1e-15];
    let (e_min, e_max) = symmetric_eig_minmax(&h_indef_15, 2);
    assert!((e_min - (-1e-15)).abs() <= 1e-28);
    assert!((e_max - 3e-15).abs() <= 1e-28);
    assert_eq!(
        classify_problem_with_chol(&h_indef_15, 2).0,
        ProblemClass::NonConvex
    );
    assert_eq!(
        classify_problem_with_chol(&[1e-14, 0.0, 0.0, -1e-14], 2).0,
        ProblemClass::NonConvex
    );

    // 3. Tiny strictly positive-definite Hessians must retain StrictConvexQp with valid Cholesky.
    for &scale in &[1e-15_f64, 1e-20_f64, 1e-150_f64] {
        let h_pd = [scale, 0.0, 0.0, scale];
        let (cls, chol_opt, cond_l, cond_h) = classify_problem_with_chol(&h_pd, 2);
        assert_eq!(
            cls,
            ProblemClass::StrictConvexQp,
            "{scale:e} * I_2 must classify as StrictConvexQp"
        );
        let l = chol_opt.expect("Cholesky factor must exist for tiny SPD Hessian");
        let expected_diag = scale.sqrt();
        assert!((l[0] - expected_diag).abs() <= 1e-12 * expected_diag);
        assert!((l[3] - expected_diag).abs() <= 1e-12 * expected_diag);
        assert!((cond_l - 1.0).abs() <= 1e-9 && (cond_h - 1.0).abs() <= 1e-9);
    }

    // 4. Legitimate rank-deficient symmetric PSD outer product remains PositiveSemidefiniteQp.
    let v = [1.0_f64, 1.0 / 3.0, 7.0_f64.sqrt(), -0.6];
    let mut h_psd = vec![0.0; 16];
    for i in 0..4 {
        for j in 0..4 {
            h_psd[i * 4 + j] = v[i] * v[j];
        }
    }
    assert_eq!(
        classify_problem_with_chol(&h_psd, 4).0,
        ProblemClass::PositiveSemidefiniteQp
    );

    // 5. Exact zero Hessian remains LinearProgram, and equality-projected zero H_red remains LinearProgram.
    assert_eq!(
        classify_problem_with_chol(&[0.0; 4], 2).0,
        ProblemClass::LinearProgram
    );
    let raw_eq_zero = MpqpRaw {
        n: 2,
        m: 3,
        p: 1,
        k_th: 0,
        n_eq: 1,
        flags: 0,
        h: vec![1.0, 0.0, 0.0, 0.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 1.0],
        a: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.0, 1.0, 1.0],
        b_th: vec![1.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: vec![0],
        meta_json: String::new(),
    };
    let norm = NormalizedProblem::from_raw(&raw_eq_zero).expect("normalize eq-projected LP");
    assert_eq!(norm.class, ProblemClass::LinearProgram);
}

#[test]
fn test_verify_kkt_orig_rejects_nonfinite_and_scale_overflow() {
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![1.0, 1.0],
        b_th: vec![1.0, 1.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e308, -1e308] {
        let r_th = verify_kkt_orig(&raw, &[bad], &[0.0], &[0.0, 0.0]);
        assert!(
            !r_th.max_scaled.is_finite() || r_th.max_scaled > 1e-9,
            "theta={bad:e} must not pass KKT verification (got {})",
            r_th.max_scaled
        );
    }
    let r_z_nan = verify_kkt_orig(&raw, &[0.0], &[f64::NAN], &[0.0, 0.0]);
    assert_eq!(r_z_nan.max_scaled, f64::INFINITY);
    let r_lam_nan = verify_kkt_orig(&raw, &[0.0], &[0.0], &[f64::NAN, 0.0]);
    assert_eq!(r_lam_nan.max_scaled, f64::INFINITY);
}

#[test]
fn test_malformed_binary_inputs_valid_crc32_no_oom_or_panic() {
    let reseal_empsol_crc = |buf: &mut [u8]| {
        let mut msg = Vec::with_capacity(buf.len() - 4);
        msg.extend_from_slice(&buf[0..68]);
        msg.extend_from_slice(&buf[72..]);
        let crc = crc32_ieee(&msg);
        buf[68..72].copy_from_slice(&crc.to_le_bytes());
    };

    let base = sample_solution();
    let valid_sol = base.to_empqpsol_bytes().unwrap();

    // 1. Huge n_regions = 0xFFFF_FFFF & u64::MAX with recomputed valid CRC32 (must return Err, zero OOM).
    for &huge_nr in &[0xFFFF_FFFFu64, u64::MAX] {
        let mut bad = valid_sol.clone();
        bad[36..44].copy_from_slice(&huge_nr.to_le_bytes());
        reseal_empsol_crc(&mut bad);
        assert!(
            ExplicitSolution::from_empqpsol_bytes(&bad).is_err(),
            "huge n_regions={huge_nr:#x} with valid CRC32 must fail gracefully"
        );
    }

    // 2. Huge n_halfspaces = 0xFFFF_FFFF with valid CRC32.
    {
        let mut bad = valid_sol.clone();
        bad[44..52].copy_from_slice(&0xFFFF_FFFFu64.to_le_bytes());
        reseal_empsol_crc(&mut bad);
        assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());
    }

    // 3. Invalid SolveStatus enum tag (10 and 255) with valid CRC32.
    for &bad_st in &[10u8, 255u8] {
        let mut bad = valid_sol.clone();
        bad[16] = bad_st;
        reseal_empsol_crc(&mut bad);
        assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());
    }

    // 4. Non-zero reserved header bytes (bytes 72..80) with valid CRC32.
    {
        let mut bad = valid_sol.clone();
        bad[79] = 1;
        reseal_empsol_crc(&mut bad);
        assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());
    }

    // 5. Inverted / non-zero-start / out-of-range halfspace CSR offsets with valid CRC32.
    //    Payload layout starts at 80: theta_center(p*8) + theta_scale(p*8) -> hs_offsets at 80 + 16*p.
    let hs_off_pos = 80 + 16 * base.p;
    {
        // Non-zero start offset
        let mut bad = valid_sol.clone();
        bad[hs_off_pos..hs_off_pos + 8].copy_from_slice(&1u64.to_le_bytes());
        reseal_empsol_crc(&mut bad);
        assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());

        // Inverted CSR offset (region 1 offset < region 0 end)
        if base.n_regions >= 2 {
            let mut bad_inv = valid_sol.clone();
            bad_inv[hs_off_pos + 8..hs_off_pos + 16].copy_from_slice(&100u64.to_le_bytes());
            reseal_empsol_crc(&mut bad_inv);
            assert!(ExplicitSolution::from_empqpsol_bytes(&bad_inv).is_err());
        }
    }

    // 6. Truncated tail with updated payload_len and recomputed valid CRC32.
    {
        let mut trunc = valid_sol[..valid_sol.len() - 16].to_vec();
        let new_plen = (trunc.len() - EMPSOL10_HEADER_SIZE) as u64;
        trunc[60..68].copy_from_slice(&new_plen.to_le_bytes());
        reseal_empsol_crc(&mut trunc);
        assert!(ExplicitSolution::from_empqpsol_bytes(&trunc).is_err());
    }

    // 7. Non-finite +Inf / -Inf / NaN in payload coefficients with valid CRC32.
    for &bad_f in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = valid_sol.clone();
        // Corrupt first entry of theta_scale (`80 + 8*p`).
        let off = 80 + 8 * base.p;
        bad[off..off + 8].copy_from_slice(&bad_f.to_le_bytes());
        reseal_empsol_crc(&mut bad);
        assert!(ExplicitSolution::from_empqpsol_bytes(&bad).is_err());
    }

    // 8. Duplicate active index within one region with valid CRC32.
    {
        let mut dup_sol = base.clone();
        if dup_sol.n_regions >= 1 && dup_sol.m >= 1 {
            dup_sol.active_offsets = vec![0; dup_sol.n_regions + 1];
            dup_sol.active_offsets[1..].fill(2);
            dup_sol.active_indices = vec![0, 0];
            let enc = dup_sol.to_empqpsol_bytes().unwrap();
            assert!(
                ExplicitSolution::from_empqpsol_bytes(&enc).is_err(),
                "duplicate active index in region must be rejected on load"
            );
        }
    }

    // 9. Malformed `.mpqpbin` v1 buffers with recomputed valid CRC32.
    let build_mpqpbin = |n: u32, m: u32, p: u32, k_th: u32, n_eq: u32, payload: &[u8]| -> Vec<u8> {
        let mut buf = Vec::with_capacity(64 + payload.len());
        buf.extend_from_slice(b"MPQPBIN\0"); // 0..8
        buf.extend_from_slice(&1u32.to_le_bytes()); // 8..12 version
        buf.extend_from_slice(&FLAG_ROW_MAJOR.to_le_bytes()); // 12..16 flags
        buf.extend_from_slice(&n.to_le_bytes()); // 16..20
        buf.extend_from_slice(&m.to_le_bytes()); // 20..24
        buf.extend_from_slice(&p.to_le_bytes()); // 24..28
        buf.extend_from_slice(&k_th.to_le_bytes()); // 28..32
        buf.extend_from_slice(&n_eq.to_le_bytes()); // 32..36
        buf.extend_from_slice(&0u32.to_le_bytes()); // 36..40 meta_len
        let crc = crc32_ieee(payload);
        buf.extend_from_slice(&crc.to_le_bytes()); // 40..44 crc32
        buf.extend_from_slice(&64u32.to_le_bytes()); // 44..48 header_size
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes()); // 48..56 payload_bytes
        buf.extend_from_slice(&[0u8; 8]); // 56..64 reserved
        buf.extend_from_slice(payload);
        buf
    };

    // Valid minimal 1x1x1 mpQP payload: H(1), f(1), f_th(1), A(1), b(1), b_th(1), thmin(1), thmax(1) = 8 f64s.
    let mut ok_payload = Vec::new();
    for v in [2.0f64, 0.0, -1.0, 1.0, 1.0, 0.0, -1.0, 1.0] {
        ok_payload.extend_from_slice(&v.to_le_bytes());
    }
    let ok_bin = build_mpqpbin(1, 1, 1, 0, 0, &ok_payload);
    assert!(MpqpRaw::from_mpqpbin_bytes(&ok_bin, "ok").is_ok());

    // Huge n = 0xFFFF_FFFF, m = 0xFFFF_FFFF, k_th = 0xFFFF_FFFF with valid CRC32 -> no OOM!
    for &(n, m, p, k_th) in &[
        (0xFFFF_FFFF, 1, 1, 0),
        (1, 0xFFFF_FFFF, 1, 0),
        (1, 1, 1, 0xFFFF_FFFF),
        (0, 1, 1, 0),
        (1, 1, 0, 0),
    ] {
        let bad = build_mpqpbin(n, m, p, k_th, 0, &ok_payload);
        assert!(MpqpRaw::from_mpqpbin_bytes(&bad, "huge_dim").is_err());
    }

    // NaN / +Inf in H payload with valid CRC32.
    for &bad_f in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p_nan = ok_payload.clone();
        p_nan[0..8].copy_from_slice(&bad_f.to_le_bytes());
        let bad = build_mpqpbin(1, 1, 1, 0, 0, &p_nan);
        assert!(MpqpRaw::from_mpqpbin_bytes(&bad, "nonfinite").is_err());
    }

    // Non-ascending / out-of-range eq indices with valid CRC32.
    let mut eq_bad_payload = Vec::new();
    // n=1, m=2, p=1: H(1), f(1), f_th(1), A(2), b(2), b_th(2), thmin(1), thmax(1) = 11 f64s + 2 u32 eq
    for v in [2.0f64, 0.0, -1.0, 1.0, -1.0, 1.0, 1.0, 0.0, 0.0, -1.0, 1.0] {
        eq_bad_payload.extend_from_slice(&v.to_le_bytes());
    }
    eq_bad_payload.extend_from_slice(&1u32.to_le_bytes());
    eq_bad_payload.extend_from_slice(&0u32.to_le_bytes()); // descending eq indices!
    let bad_eq_desc = build_mpqpbin(1, 2, 1, 0, 2, &eq_bad_payload);
    assert!(MpqpRaw::from_mpqpbin_bytes(&bad_eq_desc, "eq_desc").is_err());

    // Truncated .mpqpbin with valid CRC32.
    let bad_trunc = build_mpqpbin(1, 1, 1, 0, 0, &ok_payload[..ok_payload.len() - 8]);
    assert!(MpqpRaw::from_mpqpbin_bytes(&bad_trunc, "trunc").is_err());
}

#[test]
fn test_empqpsol_large_index_duplicate_validation_linearithmic() {
    use std::time::Instant;

    let k = 50_000usize;
    let distinct: Vec<u32> = (0..k as u32).collect();

    let make_large_sol = |active_idx: Vec<u32>, dual_idx: Vec<u32>| ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: k,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![-1.0, 1.0],
        b_reg: vec![1.0, 1.0],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, active_idx.len() as u64],
        active_indices: active_idx,
        f_z: vec![1.0],
        g_z: vec![0.0],
        aux: Some(ExplicitAuxData {
            has_duals: true,
            dual_offsets: vec![0, dual_idx.len() as u64],
            dual_f: vec![0.0; dual_idx.len()],
            dual_g: vec![0.0; dual_idx.len()],
            dual_indices: dual_idx,
            ..ExplicitAuxData::default()
        }),
        diagnostics: SolveDiagnostics::default(),
    };

    // 1. 50,000 distinct active & dual indices load cleanly in O(k log k) time.
    let ok_bytes = make_large_sol(distinct.clone(), distinct.clone())
        .to_empqpsol_bytes()
        .unwrap();
    let t0 = Instant::now();
    let decoded = ExplicitSolution::from_empqpsol_bytes(&ok_bytes)
        .expect("50,000 distinct active and dual indices must deserialize cleanly");
    let elapsed_ok = t0.elapsed();
    assert_eq!(decoded.active_indices.len(), k);
    assert_eq!(decoded.aux.as_ref().unwrap().dual_indices.len(), k);
    assert!(
        elapsed_ok.as_secs_f64() < 2.0,
        "deserializing 50,000 distinct indices took too long: {elapsed_ok:?}"
    );

    // 2. Duplicate at the very end of active_indices rejected cleanly and quickly.
    let mut dup_active = distinct.clone();
    dup_active[k - 1] = dup_active[0];
    let bad_act_bytes = make_large_sol(dup_active, distinct.clone())
        .to_empqpsol_bytes()
        .unwrap();
    let t1 = Instant::now();
    let err_act = ExplicitSolution::from_empqpsol_bytes(&bad_act_bytes)
        .expect_err("tail duplicate in active_indices must be rejected");
    let elapsed_act = t1.elapsed();
    assert!(err_act.contains("duplicate active index"), "got: {err_act}");
    assert!(
        elapsed_act.as_secs_f64() < 2.0,
        "rejecting 50,000 active indices with tail duplicate took too long: {elapsed_act:?}"
    );

    // 3. Duplicate at the very end of dual_indices rejected cleanly and quickly.
    let mut dup_dual = distinct.clone();
    dup_dual[k - 1] = dup_dual[k - 2];
    let bad_dual_bytes = make_large_sol(distinct, dup_dual)
        .to_empqpsol_bytes()
        .unwrap();
    let t2 = Instant::now();
    let err_dual = ExplicitSolution::from_empqpsol_bytes(&bad_dual_bytes)
        .expect_err("tail duplicate in dual_indices must be rejected");
    let elapsed_dual = t2.elapsed();
    assert!(err_dual.contains("duplicate dual index"), "got: {err_dual}");
    assert!(
        elapsed_dual.as_secs_f64() < 2.0,
        "rejecting 50,000 dual indices with tail duplicate took too long: {elapsed_dual:?}"
    );
}

#[test]
#[should_panic(expected = "HalfspaceSoA")]
fn test_halfspace_soa_mutated_bounds_panics_cleanly_in_price_max_f32() {
    let mut hs = HalfspaceSoA::<f32>::new();
    hs.q = 16;
    hs.q_pad = 16;
    hs.p = 1;
    let _ = price_max_f32(&hs, &[1.0f32]);
}

#[test]
fn test_output_map_rejects_zero_ny_and_eval_output_checks_bounds() {
    use crate::types::{ExplicitAuxData, OutputMap};

    let zero_map = OutputMap {
        ny: 0,
        c: Vec::new(),
        d: Vec::new(),
    };
    assert!(
        zero_map.validate(2).is_err(),
        "OutputMap with ny == 0 must be rejected"
    );

    let valid_map = OutputMap {
        ny: 1,
        c: vec![1.0, -2.0],
        d: vec![0.5],
    };
    assert!(valid_map.validate(2).is_ok());

    let aux_zero_ny = ExplicitAuxData {
        has_output_map: true,
        ny: 0,
        out_f: Vec::new(),
        out_g: Vec::new(),
        ..ExplicitAuxData::default()
    };
    assert!(!aux_zero_ny.eval_output(0, &[1.0], &mut []));
    assert!(!aux_zero_ny.eval_output(usize::MAX, &[1.0], &mut []));

    let aux_valid = ExplicitAuxData {
        has_output_map: true,
        ny: 2,
        out_f: vec![2.0, -1.0],
        out_g: vec![0.5, 3.0],
        ..ExplicitAuxData::default()
    };
    let mut out = [0.0f64; 2];
    assert!(aux_valid.eval_output(0, &[1.5], &mut out));
    assert!((out[0] - 3.5).abs() <= 1e-15);
    assert!((out[1] - 1.5).abs() <= 1e-15);
    assert!(!aux_valid.eval_output(1, &[1.5], &mut out));
    assert!(!aux_valid.eval_output(usize::MAX, &[1.5], &mut out));
    assert!(!aux_valid.eval_output(usize::MAX / 2, &[1.5], &mut out));
}
