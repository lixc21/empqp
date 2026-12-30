//! Core unit and regression test suite for `empqp-offline`.
//!
//! # Architectural Boundary
//! Validates active-set KKT builders (`Tier-1`, `Tier-1` MGS QR, and `Tier-2` Householder QR + EFT-IR),
//! minimal dependent `licq_circuit` caching, minimal H-representation extraction (`minrep_f32` / `minrep_f64`),
//! streaming `RegionSink` outputs, and full-ball `<= 1e-9` KKT soundness.
//!
//! # Primary Helpers & Suites
//! - [`make_raw`] & [`verify_solution_kkt_and_online`]: Synthetic mpQP problem builder and grid KKT/online oracle checker.
//! - End-to-end tests covering Tier-1 Cholesky, Tier-1 MGS QR, and Tier-2 KKT laws, `minrep` SIMD vs scalar parity, and resource limits.

use empqp_core::linalg::verify_kkt_orig;
use empqp_core::types::{
    ActiveSetKey, MpqpRaw, OutputMap, OutputOptions, ProblemClass, SolveSettings, SolveStatus,
    BENCHMARK_RADIUS, R_MIN,
};
use empqp_online::OnlineSolver;

use crate::aux_data::estimate_explicit_aux_bytes;
use crate::engine::{
    solve_explicit, solve_with_settings, solve_with_settings_prof, solve_with_sink,
};
use crate::sinks::{BoundaryOnlySink, CountOnlySink, FullExplicitSink, LipschitzSink};

pub(crate) fn make_raw(
    n: usize,
    m: usize,
    p: usize,
    h: Vec<f64>,
    f: Vec<f64>,
    f_th: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    b_th: Vec<f64>,
    thmin: Vec<f64>,
    thmax: Vec<f64>,
) -> MpqpRaw {
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin,
        thmax,
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn test_make_stack_entry(
    key: ActiveSetKey,
    center: empqp_core::lp::CenterVec,
    radius: f64,
    r_lower_64: f64,
    is_radius_lower_bound: bool,
    used_mgs_qr: bool,
    used_tier2: bool,
    used_nullspace: bool,
    used_eft_ir: bool,
    max_kkt_residual: f64,
    cached_sys: Option<Box<crate::kkt::KktSystem>>,
    cached_dual: Option<Box<crate::kkt::CachedTier1Dual>>,
) -> crate::graph::StackEntry {
    use crate::graph::{f64_to_f32_round_up, StackEntry, WarmHandle, WarmPayload};
    let gap = WarmPayload::compute_r_lower_gap_f32(radius, r_lower_64);
    let warm = WarmHandle::from_single(WarmPayload::from_parts(
        center.as_slice(),
        radius,
        gap,
        None,
        cached_sys,
        cached_dual,
    ));
    let mut entry = StackEntry {
        key,
        warm: Some(warm),
        max_kkt_residual_f32: f64_to_f32_round_up(max_kkt_residual),
        flags: StackEntry::encode_flags(
            is_radius_lower_bound,
            used_mgs_qr,
            used_tier2,
            used_nullspace,
            used_eft_ir,
        ),
        heap_bytes_u24: [0xFF; 3],
    };
    let _ = entry.refresh_heap_bytes_cache();
    entry
}

fn test_dd_solve_active_kkt_laws(
    prob: &empqp_core::problem::NormalizedProblem<'_>,
    active_ineq: &[usize],
    anchor_pt: Option<&[f64]>,
    out_f_z_red: &mut [f64],
    out_g_z_red: &mut [f64],
    out_f_lam: &mut [f64],
    out_g_lam: &mut [f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let raw_solve = crate::kkt_dd::dd_solve_active_kkt_raw(prob, active_ineq, anchor_pt, None)?;
    crate::kkt_dd::write_dd_f64_laws(
        prob,
        active_ineq,
        anchor_pt,
        0.0,
        true,
        &raw_solve,
        out_f_z_red,
        out_g_z_red,
        out_f_lam,
        out_g_lam,
    )
}

#[allow(clippy::too_many_arguments)]
fn test_prune_dominated_drops_by_ratio(
    prob: &empqp_core::problem::NormalizedProblem<'_>,
    a_u_unit: &[f64],
    cache: &crate::kkt_rank1::ParentFactorCache,
    cur_key: &ActiveSetKey,
    add_j: usize,
    drops: &mut Vec<usize>,
    f_a: &[f64],
    f_b: f64,
    theta_c: &[f64],
    theta_f_opt: Option<&[f64]>,
    facets: &crate::minrep::FacetBatch,
    f_idx: usize,
) -> usize {
    let max_orig = facets.orig_rows.iter().copied().max().unwrap_or(0);
    let zero_errs = vec![0.0f64; max_orig + 1];
    let mut sd = crate::kkt_rank1::SmallDrops::from_slice(drops);
    let pr = crate::kkt_rank1::prune_dominated_drops_by_ratio_with_whiten(
        prob,
        None,
        a_u_unit,
        cache,
        cur_key,
        add_j,
        &mut sd,
        f_a,
        f_b,
        theta_c,
        theta_f_opt,
        facets,
        f_idx,
        None,
        None,
        Some(&zero_errs),
        None,
    );
    drops.clear();
    for i in 0..sd.len() {
        drops.push(sd.get(i));
    }
    pr
}

pub(crate) fn verify_solution_kkt_and_online(
    raw: &MpqpRaw,
    sol: &empqp_core::types::ExplicitSolution,
    tol: f64,
) {
    assert_eq!(sol.status, SolveStatus::Solved);
    let online = OnlineSolver::from_raw(raw).unwrap();
    let mut z_eval = vec![0.0; raw.n];
    for r in 0..sol.n_regions {
        let th_c = sol.region_cheb_center(r);
        assert!(sol.eval_primal(r, th_c, &mut z_eval));
        let on = online.solve_at(th_c);
        assert_eq!(
            on.status,
            empqp_online::OnlineStatus::Optimal,
            "region {r} center not optimal in OnlineSolver"
        );
        let obj_exp = raw.eval_objective(&z_eval, th_c);
        let obj_on = raw.eval_objective(&on.z, th_c);
        let obj_gap = (obj_exp - obj_on).abs();
        assert!(
            obj_gap <= tol * (1.0 + obj_on.abs()),
            "region {r} objective gap {obj_gap:.3e} > tol"
        );
        let p_viol = raw.max_primal_violation(&z_eval, th_c);
        assert!(
            p_viol <= tol * (1.0 + raw.b.iter().fold(0.0f64, |a, &v| a.max(v.abs()))),
            "region {r} primal viol {p_viol:.3e}"
        );
        if sol.problem_class == ProblemClass::StrictConvexQp {
            let z_diff = z_eval
                .iter()
                .zip(on.z.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                z_diff <= tol * (1.0 + on.z.iter().fold(0.0f64, |a, &v| a.max(v.abs()))),
                "region {r} z diff {z_diff:.3e} vs OnlineSolver"
            );
        }
    }
    assert_eq!(sol.diagnostics.inward_probes, 0, "inward probe violation");
    assert_eq!(
        sol.diagnostics.zero_vol_expanded, 0,
        "zero-volume expansion violation"
    );
}

// ---------------------------------------------------------------------------
// ExplicitAuxData (incl. 5e-15*z <= 0 -> lam=2e14 & n=100,k_max=1 QR cap)
// ---------------------------------------------------------------------------

#[test]
fn test_aux_scaled_duals_value_fn_output_map_and_qr_scratch_cap() {
    // 1) Scaled duals test: min 0.5 z^2 - (1 + th) z  s.t.  5e-15 * z <= 0,  th in [-0.5, 0.5]
    //    Active on all of [-0.5, 0.5] with z*(th) = 0 and 5e-15 * lam(th) = 1 + th
    //    => lam(th) = 2e14 * (1 + th)!
    let raw_scaled = make_raw(
        1,
        1,
        1,
        vec![1.0],
        vec![-1.0],
        vec![-1.0],
        vec![5e-15],
        vec![0.0],
        vec![0.0],
        vec![-0.5],
        vec![0.5],
    );
    let settings = SolveSettings {
        output: OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: Some(OutputMap {
                ny: 2,
                c: vec![3.0, -2.0],
                d: vec![1.0, 5.0],
            }),
        },
        ..SolveSettings::default()
    };
    let sol = solve_with_settings(&raw_scaled, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 1);
    let aux = sol.aux.as_ref().expect("aux must be computed");
    assert!(aux.has_duals && aux.has_value_fn && aux.has_output_map);
    assert_eq!(aux.dual_indices, vec![0]);
    assert!(
        (aux.dual_g[0] - 2e14).abs() <= 1e4,
        "expected lam_g = 2e14, got {:e}",
        aux.dual_g[0]
    );
    assert!(
        (aux.dual_f[0] - 2e14).abs() <= 1e4,
        "expected lam_f = 2e14, got {:e}",
        aux.dual_f[0]
    );

    // 2) Value function + OutputMap verification on a 2-region 2D mpQP
    let raw_vf = make_raw(
        2,
        2,
        2,
        vec![2.0, 0.5, 0.5, 3.0],
        vec![0.3, -0.7],
        vec![-1.0, 0.2, 0.4, -1.5],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.2, 0.3],
        vec![0.1, -0.1, 0.0, 0.2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let s_vf = SolveSettings {
        output: OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: Some(OutputMap {
                ny: 1,
                c: vec![2.0, -3.0],
                d: vec![0.5],
            }),
        },
        ..SolveSettings::default()
    };
    let sol_vf = solve_with_settings(&raw_vf, &s_vf);
    assert_eq!(sol_vf.status, SolveStatus::Solved);
    let aux_vf = sol_vf.aux.as_ref().unwrap();
    let mut z_eval = vec![0.0; 2];
    let mut y_eval = vec![0.0; 1];
    for r in 0..sol_vf.n_regions {
        let th = sol_vf.region_cheb_center(r);
        assert!(sol_vf.eval_primal(r, th, &mut z_eval));
        let v_direct = raw_vf.eval_objective(&z_eval, th);
        let v_aux = aux_vf.eval_value(r, th).unwrap();
        assert!(
            (v_direct - v_aux).abs() <= 1e-10,
            "V*(th) mismatch on region {r}: {v_direct} vs {v_aux}"
        );
        assert!(aux_vf.eval_output(r, th, &mut y_eval));
        let y_direct = 2.0 * z_eval[0] - 3.0 * z_eval[1] + 0.5;
        assert!((y_eval[0] - y_direct).abs() <= 1e-12);

        // Verify original-coordinate KKT using aux dual laws!
        let mut lam = vec![0.0; 2];
        let ds = aux_vf.dual_offsets[r] as usize;
        let de = aux_vf.dual_offsets[r + 1] as usize;
        for pos in ds..de {
            let idx = aux_vf.dual_indices[pos] as usize;
            lam[idx] = aux_vf.dual_g[pos]
                + aux_vf.dual_f[pos * 2] * th[0]
                + aux_vf.dual_f[pos * 2 + 1] * th[1];
        }
        let kkt = verify_kkt_orig(&raw_vf, th, &z_eval, &lam);
        assert!(
            kkt.max_scaled <= 1e-10,
            "aux dual KKT = {:.3e}",
            kkt.max_scaled
        );
    }

    // 3) QR scratch memory cap test (`n = 100, k_max = 1`):
    //    Peak QR scratch alone is `(100*100 + 2*100*1 + 4*1 + 100) * 8 = 82,432` bytes!
    let opts_duals = OutputOptions {
        compute_primal_laws: true,
        compute_duals: true,
        ..OutputOptions::default()
    };
    let est = estimate_explicit_aux_bytes(100, 1, 1, 1, 1, &opts_duals).unwrap();
    let qr_scratch_bytes = (100 * 100 + 2 * 100 + 4 + 100) * 8;
    assert!(
        est >= qr_scratch_bytes,
        "aux estimate {est} must include QR peak scratch {qr_scratch_bytes}"
    );
}

// ---------------------------------------------------------------------------
// All 4 Sinks, ResourceLimits, `min_norm_radius` Validation & Terminal Statuses
// ---------------------------------------------------------------------------

#[test]
fn test_all_four_sinks_and_lipschitz_exact() {
    // 1D mpQP: min 0.5 z^2 - 3*th * z  s.t.  z <= 1  => F_0 = [3.0] on [-1, 1/3], F_1 = [0.0] on [1/3, 1].
    // Exact global Lipschitz constant = max(||F_R||_2) = 3.0!
    let raw = make_raw(
        1,
        1,
        1,
        vec![1.0],
        vec![0.0],
        vec![-3.0],
        vec![1.0],
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let settings = SolveSettings::default();

    let mut full = FullExplicitSink::new(1, 1, 1, true, None);
    let (st1, _, _) = solve_with_sink(&raw, &settings, &mut full);
    assert_eq!(st1, SolveStatus::Solved);
    assert_eq!(full.n_regions, 2);

    let mut count = CountOnlySink::new();
    let (st2, _, _) = solve_with_sink(&raw, &settings, &mut count);
    assert_eq!(st2, SolveStatus::Solved);
    assert_eq!(count.n_regions, 2);

    let mut bnd = BoundaryOnlySink::new(1, None);
    let (st3, _, _) = solve_with_sink(&raw, &settings, &mut bnd);
    assert_eq!(st3, SolveStatus::Solved);
    assert_eq!(bnd.n_regions, 2);

    let mut lip = LipschitzSink::new(1, 1);
    let (st4, _, _) = solve_with_sink(&raw, &settings, &mut lip);
    assert_eq!(st4, SolveStatus::Solved);
    assert_eq!(lip.n_regions, 2);
    assert!(
        (lip.max_spectral_norm - 3.0).abs() <= 1e-12,
        "expected exact Lipschitz 3.0, got {}",
        lip.max_spectral_norm
    );
}

#[test]
fn test_min_norm_radius_validation_resource_limits_and_terminal_statuses() {
    let raw_ok = make_raw(
        2,
        4,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.3, 0.3, 0.3, 0.3],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );

    // 1) min_norm_radius < R_MIN_FLOOR (1e-10) or non-finite -> InvalidInput
    for &bad_r in &[-1.0, 0.0, 1e-12, 9.99999e-11, f64::NAN, f64::INFINITY] {
        let s = SolveSettings::with_min_radius(bad_r);
        let sol = solve_with_settings(&raw_ok, &s);
        assert_eq!(sol.status, SolveStatus::InvalidInput, "bad_r={bad_r}");
    }
    for &good_r in &[
        empqp_core::types::R_MIN_FLOOR,
        R_MIN,
        BENCHMARK_RADIUS,
        1e-4,
    ] {
        let s = SolveSettings::with_min_radius(good_r);
        let sol = solve_with_settings(&raw_ok, &s);
        assert_eq!(sol.status, SolveStatus::Solved, "good_r={good_r}");
    }

    // 2) ResourceLimits: RegionLimitReached and MemoryLimitReached
    let mut s_reg = SolveSettings::default();
    s_reg.limits.max_regions = Some(2);
    let sol_reg = solve_with_settings(&raw_ok, &s_reg);
    assert_eq!(sol_reg.status, SolveStatus::RegionLimitReached);

    let mut s_mem = SolveSettings::default();
    s_mem.limits.max_memory_bytes = Some(128);
    let sol_mem = solve_with_settings(&raw_ok, &s_mem);
    assert_eq!(sol_mem.status, SolveStatus::MemoryLimitReached);

    // 3) NonConvex
    let raw_nc = make_raw(
        2,
        1,
        1,
        vec![1.0, 0.0, 0.0, -2.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    assert_eq!(solve_explicit(&raw_nc).status, SolveStatus::NonConvex);

    // 4) EmptyParameterDomain
    let raw_empty = make_raw(
        1,
        1,
        1,
        vec![1.0],
        vec![0.0],
        vec![0.0],
        vec![1.0],
        vec![1.0],
        vec![0.0],
        vec![2.0],
        vec![1.0],
    );
    assert_eq!(
        solve_explicit(&raw_empty).status,
        SolveStatus::EmptyParameterDomain
    );

    // 5) Infeasible
    let raw_inf = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![0.0],
        vec![1.0, -1.0],
        vec![-2.0, -2.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    assert_eq!(solve_explicit(&raw_inf).status, SolveStatus::Infeasible);

    // 6) Unbounded LP
    let raw_unb = make_raw(
        1,
        1,
        1,
        vec![0.0],
        vec![-1.0],
        vec![0.0],
        vec![-1.0],
        vec![0.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    assert_eq!(solve_explicit(&raw_unb).status, SolveStatus::Unbounded);

    // 7) Unsolvable extreme conditioning (dense 12x12 Hilbert Hessian, cond ~ 1.7e16,
    //    unequilibratable by diagonal Ruiz scaling -> SolveStatus::NumericalError loudly!)
    let nh = 11usize;
    let mut h_hilb = vec![0.0f64; nh * nh];
    for i in 0..nh {
        for j in 0..nh {
            h_hilb[i * nh + j] = 1.0 / ((i + j + 1) as f64);
        }
    }
    let mut a_hilb = vec![0.0f64; nh];
    a_hilb[0] = 1.0;
    let raw_ill_kkt = make_raw(
        nh,
        1,
        1,
        h_hilb,
        vec![1.0; nh],
        (0..nh)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
        a_hilb,
        vec![1e6],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let st_ill = solve_explicit(&raw_ill_kkt).status;
    assert!(
        matches!(st_ill, SolveStatus::NumericalError { .. }),
        "expected NumericalError on unequilibratable Hilbert cond > 1e14 KKT, got {:?}",
        st_ill
    );
}

// ---------------------------------------------------------------------------
// Synthetic Dense-H & 3D Multi-Region Smoke Checks
// ---------------------------------------------------------------------------

#[test]
fn test_smoke_dense_2d_exact_kkt() {
    let raw = make_raw(
        2,
        6,
        2,
        vec![2.5, 0.4, 0.4, 1.9],
        vec![0.1, -0.15],
        vec![-1.6, 0.2, 0.3, -1.5],
        vec![
            1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ],
        vec![0.5, 0.5, 0.5, 0.5, 0.65, 0.65],
        vec![0.0; 12],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 10);
    assert_eq!(sol.diagnostics.inward_probes, 0);
    assert!(sol.diagnostics.max_kkt_residual <= 1e-9);
    verify_solution_kkt_and_online(&raw, &sol, 1e-8);
}

#[test]
fn test_smoke_3d_multi_region_exact_kkt() {
    let raw = make_raw(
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
    let sol = solve_with_settings(&raw, &SolveSettings::benchmark());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 20);
    assert_eq!(sol.diagnostics.inward_probes, 0);
    assert!(sol.diagnostics.max_kkt_residual <= 1e-9);
}

#[test]
fn test_minrep_p2_polar_vs_clarkson_f64_random_and_degenerate() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep, compute_minrep_f64};
    use empqp_core::linalg::neumaier_dot;

    // 1) 25 deterministic random 2D polytopes with 8..32 halfspaces around theta_c = (0.1, -0.15)
    let mut seed: u64 = 0x517c_c1b7_2722_0a95;
    let mut next_f64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let theta_c = [0.1f64, -0.15];

    for case in 0..25usize {
        let m = 8 + (case % 25);
        let mut a = Vec::with_capacity((m + 4) * 2);
        let mut b = Vec::with_capacity(m + 4);
        let mut kinds = Vec::with_capacity(m + 4);
        // Unit box [-1, 1]^2 ensures bounded polytope
        for &(ax, ay, rhs, k) in &[
            (1.0, 0.0, 1.0, RowKind::DomainBox(0, 1)),
            (-1.0, 0.0, 1.0, RowKind::DomainBox(0, -1)),
            (0.0, 1.0, 1.0, RowKind::DomainBox(1, 1)),
            (0.0, -1.0, 1.0, RowKind::DomainBox(1, -1)),
        ] {
            a.push(ax);
            a.push(ay);
            b.push(rhs);
            kinds.push(k);
        }
        for i in 0..m {
            let ang = next_f64() * std::f64::consts::TAU;
            let (ax, ay) = (ang.cos(), ang.sin());
            let slack = 0.08 + 0.65 * next_f64();
            let rhs = ax * theta_c[0] + ay * theta_c[1] + slack;
            a.push(ax);
            a.push(ay);
            b.push(rhs);
            kinds.push(RowKind::Inactive(i as u32));
        }
        let q = b.len();
        let res_p2 = compute_minrep(&a, &b, &kinds, q, 2, &theta_c, 0.05, false);
        let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, 2, &theta_c, 0.05);
        let ids_p2: Vec<usize> = res_p2.facets.iter().map(|f| f.orig_row).collect();
        let ids_f64: Vec<usize> = res_f64.facets.iter().map(|f| f.orig_row).collect();
        assert_eq!(
            ids_p2, ids_f64,
            "2D polar vs f64 Clarkson mismatch on case {case}"
        );
        assert_eq!(
            res_p2.lp_calls, 0,
            "well-conditioned 2D case {case} should take 0 LPs"
        );
        for (fi, f) in res_p2.facets.iter().enumerate() {
            let wit = f
                .witness
                .as_ref()
                .expect("every 2D facet must export strict witness");
            assert!(
                neumaier_dot(&f.normal, wit) > f.rhs,
                "witness must violate own facet {fi}"
            );
            for (fj, other) in res_p2.facets.iter().enumerate() {
                if fj != fi {
                    assert!(
                        neumaier_dot(&other.normal, wit) < other.rhs,
                        "witness must satisfy other facet {fj}"
                    );
                }
            }
        }
    }

    // 2) Near-collinear / degenerate 2D diamond + nearly-tangent row at corner (1e-13 margin):
    // must safely fall back and match exact f64 Clarkson with zero false deletions!
    let mut a_deg = vec![
        1.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -1.0, // unit square [-0.5, 0.5]^2
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2, // passes right near (0.5, 0.5)
    ];
    let mut b_deg = vec![
        0.5,
        0.5,
        0.5,
        0.5,
        std::f64::consts::FRAC_1_SQRT_2 * (1.0 - 1e-13),
    ];
    let mut k_deg = vec![
        RowKind::Inactive(0),
        RowKind::Inactive(1),
        RowKind::Inactive(2),
        RowKind::Inactive(3),
        RowKind::Inactive(4),
    ];
    // Add an obviously redundant outer row
    a_deg.extend_from_slice(&[0.6, 0.8]);
    b_deg.push(5.0);
    k_deg.push(RowKind::Inactive(5));
    let res_deg = compute_minrep(
        &a_deg,
        &b_deg,
        &k_deg,
        b_deg.len(),
        2,
        &[0.0, 0.0],
        0.5,
        false,
    );
    let res_ref = compute_minrep_f64(&a_deg, &b_deg, &k_deg, b_deg.len(), 2, &[0.0, 0.0], 0.5);
    let ids_deg: Vec<usize> = res_deg.facets.iter().map(|f| f.orig_row).collect();
    let ids_ref: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
    assert_eq!(
        ids_deg, ids_ref,
        "degenerate 2D fallback must match exact f64 Clarkson"
    );
    assert!(
        !ids_deg.contains(&5),
        "distant redundant row 5 must be eliminated"
    );
}

#[test]
fn test_rank1_add_drop_exchange_and_licq_accuracy() {
    use crate::kkt::{rebuild_kkt_for_expand, KktWorkspace};
    use crate::kkt_rank1::{try_rank1_from_parent_ws_with_cond, Rank1WsOutcome};
    use empqp_core::problem::NormalizedProblem;

    // 4-var, 2-param strict-convex QP; row 4 = 0.6 * row 0 + 0.8 * row 1 (exact LICQ with {0, 1}).
    let (n, m, p) = (4, 6, 2);
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.3 * (i as f64);
    }
    h[1] = 0.25;
    h[n] = 0.25;
    h[2 * n + 3] = -0.2;
    h[3 * n + 2] = -0.2;

    let a = vec![
        1.0, 0.2, 0.0, 0.1, // 0
        0.1, 1.0, -0.2, 0.0, // 1
        0.0, 0.3, 1.0, 0.2, // 2
        -0.2, 0.0, 0.1, 1.0, // 3
        0.68, 0.92, -0.16, 0.06, // 4 = 0.6 * row0 + 0.8 * row1
        0.5, -0.5, 0.4, 0.3, // 5
    ];
    let b = vec![0.4, 0.5, 0.6, 0.7, 0.64, 0.8];
    let b_th = vec![
        1.0, 0.2, -0.3, 1.0, 0.5, -0.4, -0.2, 0.7, 0.36, 0.92, 0.4, 0.5,
    ];
    let raw = make_raw(
        n,
        m,
        p,
        h,
        vec![0.1, -0.2, 0.15, -0.05],
        vec![0.2, -0.1, 0.0, 0.3, -0.2, 0.1, 0.1, -0.2],
        a,
        b,
        b_th,
        vec![-1.0; p],
        vec![1.0; p],
    );
    let prob = NormalizedProblem::from_raw(&raw).unwrap();
    let mut ws = KktWorkspace::new(&prob);

    let parent_key = ActiveSetKey::empty(m).with_inserted(0).with_inserted(1);
    let _sys_p = rebuild_kkt_for_expand(&prob, &parent_key, false, false, true, &mut ws).unwrap();
    assert!(
        ws.parent_cache.valid,
        "parent_cache must be valid for well-conditioned parent"
    );

    // 1) Exact LICQ add: {0, 1, 4}
    let licq_key = parent_key.with_inserted(4);
    let (mut active_ineq, mut f_lam_tilde, mut g_lam_tilde) = (Vec::new(), Vec::new(), Vec::new());
    let out_licq = try_rank1_from_parent_ws_with_cond(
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
        &licq_key,
        &mut active_ineq,
        &mut f_lam_tilde,
        &mut g_lam_tilde,
    );
    assert!(
        matches!(out_licq, Rank1WsOutcome::ExactLicq(_)),
        "dependent add must trigger ExactLicq"
    );

    // 2) Compare 1-bit add {0,1,2}, 1-bit drops {1} and {0}, and 1-exchanges {1,2}, {0,3}, {0,5}
    // against fresh Tier-1 KKT solve!
    let cands = [
        parent_key.with_inserted(2),
        parent_key.with_removed(0),
        parent_key.with_removed(1),
        parent_key.with_removed(0).with_inserted(2),
        parent_key.with_removed(1).with_inserted(3),
        parent_key.with_removed(1).with_inserted(5),
    ];
    for cand in &cands {
        let out = try_rank1_from_parent_ws_with_cond(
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
            cand,
            &mut active_ineq,
            &mut f_lam_tilde,
            &mut g_lam_tilde,
        );
        let Rank1WsOutcome::Updated { .. } = out else {
            panic!(
                "expected Rank1WsOutcome::Updated for {:?}",
                cand.to_vec_usize()
            );
        };
        let mut ws_ref = KktWorkspace::new(&prob);
        let sys = rebuild_kkt_for_expand(&prob, cand, false, true, true, &mut ws_ref)
            .expect("fresh KKT solve failed");
        assert_eq!(active_ineq.len(), sys.active_ineq.len());
        for (pos, &ii) in active_ineq.iter().enumerate() {
            let ref_pos = sys.active_ineq.iter().position(|&x| x == ii).unwrap();
            let s = ws.pre.a_u_norms[ii];
            let g_err = (g_lam_tilde[pos] / s - sys.g_lam[ref_pos]).abs();
            assert!(
                g_err < 1e-12,
                "g_lam mismatch {g_err:.3e} on cand {:?}",
                cand.to_vec_usize()
            );
            for t in 0..p {
                let f_err = (f_lam_tilde[pos * p + t] / s - sys.f_lam[ref_pos * p + t]).abs();
                assert!(
                    f_err < 1e-12,
                    "f_lam mismatch {f_err:.3e} on cand {:?}",
                    cand.to_vec_usize()
                );
            }
        }
    }
}

#[test]
fn test_primal_sign_farkas_and_dual_degeneracy() {
    use crate::kkt::{rebuild_kkt_for_expand, KktWorkspace};
    use crate::kkt_rank1::{screen_inactive_add_for_parent, InactiveAddScreen};
    use empqp_core::problem::NormalizedProblem;

    // Part A: 2D primal H = I, A = {0: z0 <= ..., 1: z1 <= ...} (|A| == n_red == 2).
    // Row 2: -z0 - z1 <= ... -> v = (-1, -1)/sqrt(2) -> FarkasPrimalInfeasible!
    // Row 3:  z0 - z1 <= ... -> v = (+1, -1)/sqrt(2) -> KeepDrops { survivors: [0], pruned: 1 }!
    let raw_sign = make_raw(
        2,
        4,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0; 4],
        vec![1.0, 0.0, 0.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        vec![0.5, 0.5, 0.5, 0.5],
        vec![1.0, 0.0, 0.0, 1.0, 0.2, 0.2, 0.3, -0.3],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw_sign).unwrap();
    let mut ws = KktWorkspace::new(&prob);
    let key = ActiveSetKey::empty(4).with_inserted(0).with_inserted(1);
    let _ = rebuild_kkt_for_expand(&prob, &key, false, false, true, &mut ws).unwrap();
    assert_eq!(
        screen_inactive_add_for_parent(&prob, &ws, &key, 2),
        InactiveAddScreen::FarkasPrimalInfeasible
    );
    assert_eq!(
        screen_inactive_add_for_parent(&prob, &ws, &key, 3),
        InactiveAddScreen::KeepDrops {
            survivors: vec![0],
            pruned: 1
        }
    );

    // Part B: Symmetric dual-degeneracy counterexample:
    // min 0.5 * z^2  s.t.  z <= theta,  z <= -theta,  -1 <= theta <= 1.
    // Must NEVER prune Dual(r) and must recover both regions ({0} on [-1, 0], {1} on [0, 1]).
    let raw_degen = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![0.0],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![1.0, -1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol = solve_explicit(&raw_degen);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(
        sol.n_regions, 2,
        "dual-degeneracy counterexample must yield exactly 2 CRs"
    );
    assert_eq!(sol.diagnostics.inward_probes, 0);
    let online = OnlineSolver::from_raw(&raw_degen).unwrap();
    for &th in &[-0.75, -0.25, 0.25, 0.75] {
        let z_ref = online.solve_at(&[th]).z[0];
        let mut covered = false;
        for r in 0..sol.n_regions {
            let (a_r, b_r) = sol.region_halfspaces(r);
            if (0..b_r.len()).all(|i| a_r[i] * th <= b_r[i] + 1e-10) {
                let (f_sol, g_sol) = sol.region_law(r).unwrap();
                let z_exp = f_sol[0] * th + g_sol[0];
                assert!(
                    (z_exp - z_ref).abs() < 1e-10,
                    "primal law mismatch at theta={th}"
                );
                covered = true;
            }
        }
        assert!(
            covered,
            "dual-degeneracy counterexample missing coverage at theta={th}"
        );
    }
}

#[test]
fn test_lazy_cut_and_chord_witness_exact_equivalence() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::prof::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    // 4-var, 20-ineq, 2-param strict-convex mpQP exercising lazy KKT, rank-1 Cholesky, exact screens, and chord witnesses.
    let (n, m, p) = (4, 20, 2);
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.5 * (i as f64);
    }
    h[1] = 0.2;
    h[n] = 0.2;
    h[n + 2] = -0.15;
    h[2 * n + 1] = -0.15;
    let mut a = Vec::with_capacity(m * n);
    let mut b = Vec::with_capacity(m);
    let mut b_th = Vec::with_capacity(m * p);
    let mut seed: u64 = 0x5EED_2A2D_1234_5678;
    let mut next_u = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    for i in 0..m {
        if i < 2 * n {
            let dim = i / 2;
            let sgn = if i % 2 == 0 { 1.0 } else { -1.0 };
            for j in 0..n {
                a.push(if j == dim { sgn } else { 0.0 });
            }
            b.push(0.45);
            b_th.push(0.5 * next_u());
            b_th.push(0.5 * next_u());
        } else {
            for _ in 0..n {
                a.push(next_u());
            }
            b.push(0.4 + 0.3 * next_u().abs());
            b_th.push(0.7 * next_u());
            b_th.push(0.7 * next_u());
        }
    }
    let raw = make_raw(
        n,
        m,
        p,
        h,
        vec![0.1, -0.1, 0.05, -0.05],
        vec![0.8, -0.3, -0.4, 0.9, 0.5, 0.6, -0.7, 0.2],
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let (sol, _pstats, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.n_regions >= 4,
        "expected nontrivial partition, got {}",
        sol.n_regions
    );
    assert_eq!(sol.diagnostics.inward_probes, 0);

    // Cross-check every emitted region's affine law and Chebyshev center against fresh full evaluation!
    let prob = NormalizedProblem::from_raw(&raw).unwrap();
    let online = OnlineSolver::from_raw(&raw).unwrap();
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    for r in 0..sol.n_regions {
        let act = sol.region_active_set(r);
        let mut key = ActiveSetKey::empty(prob.m_ineq);
        for &orig_i in act {
            let ii = prob
                .ineq_orig_indices
                .iter()
                .position(|&x| x == orig_i as usize)
                .unwrap();
            key = key.with_inserted(ii);
        }
        let used_qr =
            (sol.region_flags[r] & empqp_core::types::RegionFlags::USED_QR_PROTECTION) != 0;
        let KktEvalResult::Evaluated { sys, cheb, .. } =
            evaluate_active_set(&prob, &key, R_MIN, &mut ws, &mut prof, used_qr)
        else {
            panic!("full evaluate_active_set failed on emitted region {r}");
        };
        assert!(
            sol.cheb_radii_norm[r] <= cheb.r_upper_64 + 1e-7,
            "region {r} radius {} exceeded exact upper bound {}",
            sol.cheb_radii_norm[r],
            cheb.r_upper_64
        );
        let c_orig = sol.region_cheb_center(r);
        let z_ref = online.solve_at(c_orig).z;
        let mut f_ref = vec![0.0; n * p];
        let mut g_ref = vec![0.0; n];
        prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, &mut f_ref, &mut g_ref);
        let (f_sol, g_sol) = sol.region_law(r).unwrap();
        for k in 0..f_ref.len() {
            assert!(
                (f_ref[k] - f_sol[k]).abs() < 1e-11,
                "F_z mismatch on region {r}"
            );
        }
        for k in 0..g_ref.len() {
            assert!(
                (g_ref[k] - g_sol[k]).abs() < 1e-11,
                "g_z mismatch on region {r}"
            );
        }
        for i in 0..n {
            let z_e = g_sol[i] + (0..p).map(|t| f_sol[i * p + t] * c_orig[t]).sum::<f64>();
            assert!(
                (z_e - z_ref[i]).abs() < 1e-9,
                "online mismatch at center of region {r}"
            );
        }
    }
}

#[test]
fn test_max_time_secs_deadline_responsiveness_1t_and_mt() {
    // 1) Invalid `max_time_secs` values rejected cleanly as `InvalidInput`.
    let raw_small = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![0.5, 0.5],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    for &bad_t in &[0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut s = SolveSettings::default();
        s.limits.max_time_secs = Some(bad_t);
        assert_eq!(
            solve_with_settings(&raw_small, &s).status,
            SolveStatus::InvalidInput
        );
    }

    // 2) 6D coupled box mpQP (`3^6 = 729` regions): sub-millisecond `max_time_secs` aborts promptly
    //    with `SolveStatus::TimeLimitReached` under both `threads = 1` and `threads = 4`.
    let (n, m, p) = (6, 12, 6);
    let mut h = vec![0.0; n * n];
    let mut f_th = vec![0.0; n * p];
    let mut a = vec![0.0; m * n];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.19 * (i as f64);
        if i + 1 < n {
            h[i * n + i + 1] = 0.23;
            h[(i + 1) * n + i] = 0.23;
        }
        f_th[i * p + i] = -(1.7 + 0.11 * (i as f64));
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
    }
    let raw_6d = make_raw(
        n,
        m,
        p,
        h,
        vec![0.03, -0.05, 0.07, -0.02, 0.04, -0.06],
        f_th,
        a,
        vec![
            0.31, 0.29, 0.33, 0.27, 0.35, 0.28, 0.32, 0.30, 0.34, 0.26, 0.36, 0.25,
        ],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );

    for &threads in &[1usize, 4usize] {
        let mut s_tl = SolveSettings {
            threads,
            ..SolveSettings::default()
        };
        s_tl.limits.max_time_secs = Some(5e-5);
        let t_start = std::time::Instant::now();
        let sol_tl = solve_with_settings(&raw_6d, &s_tl);
        let elapsed = t_start.elapsed().as_secs_f64();
        assert_eq!(
            sol_tl.status,
            SolveStatus::TimeLimitReached,
            "expected TimeLimitReached for threads={threads}, got {:?}",
            sol_tl.status
        );
        assert!(
            elapsed < 0.5,
            "deadline abort took {elapsed:.3}s (>= 0.5s) on threads={threads}"
        );
    }
}

#[test]
fn test_output_options_no_primal_laws_and_aux_mem_cap() {
    // 1) `compute_primal_laws = false`: geometry emitted without `f_z`/`g_z`; aux + no primal -> InvalidInput.
    let raw_witness = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.3, 0.3, 2.0],
        vec![0.0, 0.0],
        vec![-1.5, 0.0, 0.0, -1.5],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.3, 0.3, 0.3, 0.3],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mut s_nop = SolveSettings::default();
    s_nop.output.compute_primal_laws = false;
    let sol_nop = solve_with_settings(&raw_witness, &s_nop);
    assert_eq!(sol_nop.status, SolveStatus::Solved);
    assert_eq!(sol_nop.n_regions, 9);
    assert!(!sol_nop.has_primal_laws());
    assert!(sol_nop.f_z.is_empty() && sol_nop.g_z.is_empty());

    let mut s_bad = s_nop.clone();
    s_bad.output.compute_duals = true;
    assert_eq!(
        solve_with_settings(&raw_witness, &s_bad).status,
        SolveStatus::InvalidInput
    );

    // 2) FullExplicitSink direct streaming parity on shared-law 1D witness (`z*(th) = 0`).
    let raw_dup = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let mut sink_full = FullExplicitSink::new(1, 2, 1, true, None);
    let (st_dup, _, _) = solve_with_sink(&raw_dup, &SolveSettings::default(), &mut sink_full);
    assert_eq!(st_dup, SolveStatus::Solved);
    assert_eq!(sink_full.n_regions, 2);
    let sol_dup = solve_with_settings(&raw_dup, &SolveSettings::default());
    assert_eq!(sol_dup.status, SolveStatus::Solved);
    assert_eq!(sol_dup.n_regions, 2);
    verify_solution_kkt_and_online(&raw_dup, &sol_dup, 1e-10);

    // 3) `ExplicitAuxData` memory limit enforcement (`compute_duals` QR peak scratch pushes past cap).
    let n_big = 24usize;
    let mut h_big = vec![0.0; n_big * n_big];
    for i in 0..n_big {
        h_big[i * n_big + i] = 1.0;
    }
    let mut a_big = vec![0.0; n_big];
    a_big[0] = 1.0;
    let mut f_th_big = vec![0.0; n_big];
    f_th_big[0] = -1.0;
    let raw_aux_cap = make_raw(
        n_big,
        1,
        1,
        h_big,
        vec![0.0; n_big],
        f_th_big,
        a_big,
        vec![0.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    // Without aux, a generous 9,000-byte cap easily solves the 2-region problem;
    // with `compute_duals = true`, `n_big = 24` adds `(24*24 + 48 + 4 + 24) * 8 = 5,216` bytes of QR scratch!
    let mut s_base_ok = SolveSettings::default();
    s_base_ok.limits.max_memory_bytes = Some(9_000);
    assert_eq!(
        solve_with_settings(&raw_aux_cap, &s_base_ok).status,
        SolveStatus::Solved
    );

    let mut s_aux_oom = s_base_ok;
    s_aux_oom.output.compute_duals = true;
    s_aux_oom.output.compute_value_fn = true;
    assert_eq!(
        solve_with_settings(&raw_aux_cap, &s_aux_oom).status,
        SolveStatus::MemoryLimitReached
    );
}

#[test]
fn test_minrep_workspace_reuse_smaller_m_clean_tail_lanes() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_f64, compute_minrep_ws, MinrepWorkspace};
    use empqp_core::simd::align_up;

    let p = 3usize;
    let mut ws = MinrepWorkspace::new();

    // Call 1: large `q = 40` (`p = 3`), populating >16 `kept` facets across multiple SIMD blocks.
    let q_big = 40usize;
    let (mut a_big, mut b_big, mut k_big) = (
        Vec::with_capacity(q_big * p),
        Vec::with_capacity(q_big),
        Vec::with_capacity(q_big),
    );
    for j in 0..p {
        for sgn in [1.0f64, -1.0f64] {
            for c in 0..p {
                a_big.push(if c == j { sgn } else { 0.0 });
            }
            b_big.push(1.0);
            k_big.push(RowKind::DomainBox(j as u16, if sgn > 0.0 { 1 } else { -1 }));
        }
    }
    for idx in 6..q_big {
        let t = idx as f64;
        let (x, y, z) = ((0.73 * t).sin(), (1.19 * t).cos(), (0.41 * t + 0.5).sin());
        let nrm = (x * x + y * y + z * z).sqrt();
        a_big.extend_from_slice(&[x / nrm, y / nrm, z / nrm]);
        b_big.push(0.45);
        k_big.push(RowKind::Inactive(idx as u32));
    }
    let res_big = compute_minrep_ws(
        &mut ws, &a_big, &b_big, &k_big, q_big, p, &[0.0; 3], 0.4, false, None, None,
    );
    assert!(
        res_big.facets.len() >= 16,
        "expected >= 16 facets on big polyhedron, got {}",
        res_big.facets.len()
    );

    // Call 2: reuse the SAME `ws` on a smaller `q_small = 9` (`m <= 9`, `kept_stride = 16`).
    // Verify tail lanes `[kept.len()..kept_stride]` in `ws.kept_cols32` are cleanly zeroed (`0.0`)
    // and `ws.kept_b32` tail lanes are `+inf`, matching fresh `compute_minrep_f64` 100%!
    let q_sm = 9usize;
    let mut a_sm = vec![
        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 0.5, 0.2, -0.3,
        0.4, // redundant (`0.2 + 0.3 + 0.4 = 0.9 < 2.5`)
    ];
    let b_sm = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.1, 2.5];
    let k_sm = vec![
        RowKind::DomainBox(0, 1),
        RowKind::DomainBox(0, -1),
        RowKind::DomainBox(1, 1),
        RowKind::DomainBox(1, -1),
        RowKind::DomainBox(2, 1),
        RowKind::DomainBox(2, -1),
        RowKind::Inactive(0),
        RowKind::Inactive(1),
        RowKind::Inactive(2),
    ];
    let res_sm = compute_minrep_ws(
        &mut ws, &a_sm, &b_sm, &k_sm, q_sm, p, &[0.0; 3], 0.3, false, None, None,
    );
    let ref_sm = compute_minrep_f64(&a_sm, &b_sm, &k_sm, q_sm, p, &[0.0; 3], 0.3);
    let ids_ws: Vec<usize> = res_sm.facets.iter().map(|f| f.orig_row).collect();
    let ids_ref: Vec<usize> = ref_sm.facets.iter().map(|f| f.orig_row).collect();
    assert_eq!(
        ids_ws, ids_ref,
        "reused MinrepWorkspace facets must match f64 reference"
    );

    if !ws.kept_cols32.is_empty() {
        let kept_stride = align_up(ws.b_flat.len().max(8), 8);
        let n_kept = ws.kept.len();
        for j in 0..p {
            for lane in n_kept..kept_stride {
                assert_eq!(
                    ws.kept_cols32[j * kept_stride + lane],
                    0.0,
                    "stale non-zero kept_cols32 tail at dim={j}, lane={lane}"
                );
            }
        }
        for lane in n_kept..kept_stride {
            assert_eq!(
                ws.kept_b32[lane],
                f32::INFINITY,
                "stale kept_b32 tail at lane={lane}"
            );
        }
    }
    let _ = &mut a_sm;
}

#[test]
fn test_multirow_farkas_tiny_scale_and_tier2_dual_scale_alignment() {
    use crate::kkt::{rebuild_kkt_for_expand, KktEvalResult, KktWorkspace};
    use crate::kkt_rank1::{screen_inactive_add_for_parent, InactiveAddScreen};
    use crate::kkt_tier2::evaluate_tier2_unwhitened_prof;
    use empqp_core::problem::NormalizedProblem;

    // 1) Multi-row Farkas per-column residual check:
    //    `n = 3, p = 1, H = I_3`, parent `A = {0, 1}`:
    //    row 0: `z_0 <= 0`
    //    row 1: `z_1 + 1e-13 * z_2 <= 0`
    //    row 2 (PRIMAL FEASIBLE at `(0, 1, -1e13)`!): `-z_0 - z_1 <= -1`
    //      -> Col 2 has `s_2 = 1e-13 / sqrt(2) == col_l1[2] > 0` (`> 1e-13 * col_l1[2]`), so MUST NOT prune!
    //    row 3 (TRULY INFEASIBLE): `-z_0 - z_1 - 1e-13 * z_2 <= -1`
    //      -> Exact cancellation in all 3 columns (`s_col == 0`) with `c0 = -1 < 0` -> `FarkasPrimalInfeasible`!
    let raw_fk = make_raw(
        3,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0; 3],
        vec![0.0; 3],
        vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 1e-13, -1.0, -1.0, 0.0, -1.0, -1.0, -1e-13,
        ],
        vec![0.0, 0.0, -1.0, -1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    let prob_fk = NormalizedProblem::from_raw(&raw_fk).unwrap();
    let mut ws_fk = KktWorkspace::new(&prob_fk);
    let parent_fk = ActiveSetKey::empty(4).with_inserted(0).with_inserted(1);
    let _ = rebuild_kkt_for_expand(&prob_fk, &parent_fk, false, false, true, &mut ws_fk).unwrap();

    assert!(
        matches!(screen_inactive_add_for_parent(&prob_fk, &ws_fk, &parent_fk, 2), InactiveAddScreen::KeepDrops { .. }),
        "feasible {{0,1,2}} (satisfied at z=(0, 1, -1e13)) must NOT be falsely pruned by tiny col 2!"
    );
    assert_eq!(
        screen_inactive_add_for_parent(&prob_fk, &ws_fk, &parent_fk, 3),
        InactiveAddScreen::FarkasPrimalInfeasible,
        "exact 3-column cancellation {{0,1,3}} must be certified FarkasPrimalInfeasible"
    );

    // 2) Tier-2 `s_d_col` alignment:
    //    Nearly opposing active rows `z_0 - z_1 <= 0` and `-z_0 + (1 + 1e-7) z_1 <= 0` with
    //    `b_th = [0.1, -0.1]` keep `z = (0.1*th, 0)` exact (`O(0.1)`), while `f = [-1.0, 0.0]`
    //    produces `lam ~ +1e7` (`||A_A^T|_abs * |lam|| ~ 2e7 >> s_d ~ 2.1`) across `[-1, 1]`.
    //    Tier-2 MUST measure stationarity against `s_d` (not `a_lam_abs`), triggering EFT-IR to `<= 1e-9`!
    let raw_t2 = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1e-9],
        vec![-1.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, -1.0, -1.0, 1.0 + 1e-7],
        vec![0.0, 0.0],
        vec![0.1, -0.1],
        vec![-1.0],
        vec![1.0],
    );
    let prob_t2 = NormalizedProblem::from_raw(&raw_t2).unwrap();
    let mut ws_t2 = KktWorkspace::new(&prob_t2);
    let key_t2 = ActiveSetKey::empty(2).with_inserted(0).with_inserted(1);
    ws_t2.tier1.active_idx = vec![0, 1];
    match evaluate_tier2_unwhitened_prof(&prob_t2, &key_t2, 1e-7, 1e-9, None, &mut ws_t2, None) {
        KktEvalResult::Evaluated {
            sys,
            cheb,
            max_kkt_residual,
        } => {
            assert!(cheb.r_upper_64 > 1e-7);
            assert!(
                sys.used_eft_ir,
                "huge-multiplier active set must trigger EFT-IR without a_lam_abs masking"
            );
            assert!(
                max_kkt_residual <= 1e-9,
                "Tier-2 original-scale KKT residual must be <= 1e-9 without a_lam_abs masking, got {max_kkt_residual:.3e}"
            );
        }
        other => panic!("expected Tier-2 Evaluated on huge-multiplier active set, got {other:?}"),
    }

    // 3a) Tier-2 `m2 == 0` near-LICQ active set (`a_svd_ratio ~ 1.25e-11`) where `lam(theta) >> 0`
    //     across `[-1, 1]`: `eval_sr` componentwise scaling certifies exact nullspace EFT-IR.
    let raw_near_licq_feas = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![-1.0, 0.0],
        vec![0.3, -0.2],
        vec![1.0, -1.0, -1.0, 1.0 + 5e-11],
        vec![0.0, 0.0],
        vec![0.1, -0.1],
        vec![-1.0],
        vec![1.0],
    );
    let prob_nlf = NormalizedProblem::from_raw(&raw_near_licq_feas).unwrap();
    let mut ws_nlf = KktWorkspace::new(&prob_nlf);
    let key_nlf = ActiveSetKey::empty(2).with_inserted(0).with_inserted(1);
    ws_nlf.tier1.active_idx = vec![0, 1];
    match evaluate_tier2_unwhitened_prof(&prob_nlf, &key_nlf, 1e-6, 1e-9, None, &mut ws_nlf, None) {
        KktEvalResult::Evaluated {
            max_kkt_residual, ..
        } => assert!(max_kkt_residual <= 1e-9),
        other => {
            panic!("expected Evaluated on strictly feasible near-LICQ active set, got {other:?}")
        }
    }

    // 3b) Tier-2 `m2 == 0` near-LICQ active set (`a_svd_ratio ~ 2.5e-11` in `[1e-12, 1e-10)`)
    //     coupled with ill-conditioned `H` (`cond(H) ~ 4e7`) so both nullspace EFT-IR (`fwd > 1e-2`)
    //     and saddle EFT-IR exhaust precision (matching `036` / `095`):
    //     `classify_tier2_near_licq_or_err` MUST return `StructuralLicq` instead of `NumericalError`!
    let eps_nl = 5e-11_f64;
    let raw_near_licq = make_raw(
        2,
        2,
        1,
        vec![5e9, -5e9 + 1.0, -5e9 + 1.0, 5e9],
        vec![-1.0, 0.5],
        vec![0.4, -0.2],
        vec![0.6, -0.8, -0.6, 0.8 + eps_nl],
        vec![-0.7, 0.7],
        vec![0.3, -0.3],
        vec![-1.0],
        vec![1.0],
    );
    let prob_nl = NormalizedProblem::from_raw(&raw_near_licq).unwrap();
    let mut ws_nl = KktWorkspace::new(&prob_nl);
    let key_nl = ActiveSetKey::empty(2).with_inserted(0).with_inserted(1);
    ws_nl.tier1.active_idx = vec![0, 1];
    let res_nl =
        evaluate_tier2_unwhitened_prof(&prob_nl, &key_nl, 1e-6, 1e-9, None, &mut ws_nl, None);
    assert!(
        matches!(res_nl, KktEvalResult::StructuralLicq),
        "Tier-2 m2 == 0 near-LICQ active set must return StructuralLicq instead of NumericalError, got {res_nl:?}"
    );

    // 4) Pre-factorization `jacobi_svd` `< 1e-12` rejection (`a_svd_ratio ~ 2.5e-13`, `m2 == 0`)
    //    also returns `StructuralLicq` immediately without entering KKT solves.
    let raw_pre_nl = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![-1.0, 0.0],
        vec![0.3, -0.2],
        vec![1.0, -1.0, -1.0, 1.0 + 1e-12],
        vec![0.0, 0.0],
        vec![0.1, -0.1],
        vec![-1.0],
        vec![1.0],
    );
    let prob_pnl = NormalizedProblem::from_raw(&raw_pre_nl).unwrap();
    let mut ws_pnl = KktWorkspace::new(&prob_pnl);
    let key_pnl = ActiveSetKey::empty(2).with_inserted(0).with_inserted(1);
    ws_pnl.tier1.active_idx = vec![0, 1];
    let res_pnl =
        evaluate_tier2_unwhitened_prof(&prob_pnl, &key_pnl, 1e-6, 1e-9, None, &mut ws_pnl, None);
    assert!(
        matches!(res_pnl, KktEvalResult::StructuralLicq),
        "Tier-2 m2 == 0 `< 1e-12` active set must return StructuralLicq, got {res_pnl:?}"
    );
}

#[test]
fn test_minrep_clarkson_const_p_avx2_vs_scalar_and_zero_cold_lp64() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_f64, compute_minrep_ws, MinrepWorkspace};

    let mut ws_fast = MinrepWorkspace::new();
    let mut ws_scal = MinrepWorkspace::new();
    let mut rng = 0x517C_C1B7_2722_0A95_u64;

    for p in 3..=8usize {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();
        for d in 0..p {
            let mut rp = vec![0.0; p];
            rp[d] = 1.0;
            a.extend_from_slice(&rp);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, 1));

            let mut rn = vec![0.0; p];
            rn[d] = -1.0;
            a.extend_from_slice(&rn);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, -1));
        }

        // Add 14 random true cuts at slack ~ 0.35 + 10 near-facet redundant cone combinations (`+1e-7` slack)
        let mut cut_rows = Vec::new();
        for c in 0..14usize {
            let mut row = vec![0.0; p];
            let mut n2 = 0.0f64;
            for v in row.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
                *v = u;
                n2 += u * u;
            }
            let nrm = n2.sqrt();
            for v in row.iter_mut() {
                *v /= nrm;
            }
            let rhs = 0.35 + 0.02 * (c as f64);
            cut_rows.push((row.clone(), rhs));
            a.extend_from_slice(&row);
            b.push(rhs);
            kinds.push(RowKind::Inactive(c as u32));
        }
        for r in 0..10usize {
            let (ref r0, b0) = cut_rows[r];
            let (ref r1, b1) = cut_rows[(r + 3) % cut_rows.len()];
            let mut comb = vec![0.0; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                comb[j] = 0.6 * r0[j] + 0.4 * r1[j];
                n2 += comb[j] * comb[j];
            }
            let nrm = n2.sqrt();
            for v in comb.iter_mut() {
                *v /= nrm;
            }
            // Tight near-facet redundant constraint (`1e-6` margin) must be certified cleanly.
            let rhs_red = (0.6 * b0 + 0.4 * b1) / nrm + 1.0e-6;
            a.extend_from_slice(&comb);
            b.push(rhs_red);
            kinds.push(RowKind::Inactive((100 + r) as u32));
        }

        let q = b.len();
        let center = vec![0.02; p];
        let res_fast = compute_minrep_ws(
            &mut ws_fast,
            &a,
            &b,
            &kinds,
            q,
            p,
            &center,
            0.2,
            false,
            None,
            None,
        );
        let res_ref = compute_minrep_f64(&a, &b, &kinds, q, p, &center, 0.2);

        let ids_fast: Vec<usize> = res_fast.facets.iter().map(|f| f.orig_row).collect();
        let ids_ref: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
        assert_eq!(
            ids_fast, ids_ref,
            "p={p}: AVX2 const-P minrep facets must match f64 reference"
        );
        assert!(
            ws_fast.fallback_lp64.is_none(),
            "p={p}: centered minrep must allocate 0 cold DualSimplexLp instances"
        );

        // Also verify forced-f64 warm Clarkson path on p == 5 with zero cold DualSimplexLp allocation
        if p == 5 {
            let res_scal = compute_minrep_ws(
                &mut ws_scal,
                &a,
                &b,
                &kinds,
                q,
                p,
                &center,
                0.2,
                true,
                None,
                None,
            );
            let ids_s: Vec<usize> = res_scal.facets.iter().map(|f| f.orig_row).collect();
            assert_eq!(
                ids_s, ids_ref,
                "p=5: forced-f64 compute_minrep_ws must match f64 reference"
            );
            assert!(
                ws_scal.fallback_lp64.is_none(),
                "p=5: forced-f64 centered minrep must allocate 0 cold DualSimplexLp instances"
            );
        }
    }
}

#[test]
fn test_tier1_mgs_qr_and_licq_circuit_cache_and_mt_timeout_abort() {
    use crate::graph::ExplorationCtx;
    use crate::kkt::{rebuild_kkt_for_expand, KktWorkspace};
    use crate::kkt_lazy::{evaluate_candidate, CandidateEval};
    use crate::kkt_mgs_qr::is_licq_circuit_superset;
    use crate::mt::run_exploration_mt;
    use crate::prof::PhaseProfiler;
    use crate::visited::CellState;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ResourceLimits;

    // 1. Tier-1 MGS QR: `sigma_min(A_u) ~ 1e-5` (`r_min / r_max = 2e-5 >= 1e-5`) makes Gram
    //    `G_A = A_u A_u^T` fail Tier-1 Cholesky (`min_d / max_d = 2e-5 < 1e-4`), while linear
    //    `amp_qr_dual <= 2e-5 <= 0.05` succeeds in Tier-1 without escalating to Tier-2.
    let raw_mgs = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![-2.0, -2e-5],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 1.0, 2e-5],
        vec![0.0, 0.0],
        vec![0.1, 0.1],
        vec![-1.0],
        vec![1.0],
    );
    let prob_mgs = NormalizedProblem::from_raw(&raw_mgs).unwrap();
    let mut ws_mgs = KktWorkspace::new(&prob_mgs);
    let mut prof_mgs = PhaseProfiler::new();
    let key_mgs = ActiveSetKey::from_indices(2, &[0, 1]);
    match evaluate_candidate(&prob_mgs, &key_mgs, 1e-6, None, &mut ws_mgs, &mut prof_mgs) {
        CandidateEval::Fast {
            state,
            entry: Some(entry),
            ..
        } => {
            assert_eq!(state, CellState::Region);
            assert!(
                !entry.used_tier2(),
                "Tier-1 MGS QR must certify active set without Tier-2 escalation"
            );
            let sys = rebuild_kkt_for_expand(&prob_mgs, &key_mgs, false, false, true, &mut ws_mgs)
                .expect("Tier-1 KKT system must rebuild cleanly");
            for &th in &[-0.8, 0.0, 0.8] {
                let kkt_err = ws_mgs.check_orig_kkt_at(&prob_mgs, &sys, &[th]);
                assert!(
                    kkt_err <= 1e-9,
                    "Tier-1 KKT residual {kkt_err:.3e} exceeds 1e-9 at theta={th}"
                );
            }
        }
        other => panic!("expected Tier-1 CandidateEval::Fast Region, got {other:?}"),
    }

    // 2. `licq_circuit` minimal dependent subset extraction & superset pruning (`n = 4, m = 5`):
    //    Rows `{0, 1, 2}` form a 3-row minimal linear dependence, while row 3 and row 4 are orthogonal.
    let raw_circ = make_raw(
        4,
        5,
        1,
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        vec![0.0; 4],
        vec![-1.0; 4],
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0,
        ],
        vec![0.2; 5],
        vec![0.0; 5],
        vec![-1.0],
        vec![1.0],
    );
    let prob_circ = NormalizedProblem::from_raw(&raw_circ).unwrap();
    let mut ws_circ = KktWorkspace::new(&prob_circ);
    let mut prof_circ = PhaseProfiler::new();
    let key_sup1 = ActiveSetKey::from_indices(5, &[0, 1, 2, 3]);
    assert!(matches!(
        evaluate_candidate(
            &prob_circ,
            &key_sup1,
            1e-6,
            None,
            &mut ws_circ,
            &mut prof_circ
        ),
        CandidateEval::StructuralLicq
    ));
    assert!(
        ws_circ.cache.licq_circuits64.contains(&0b00111),
        "expected minimal 3-bit circuit {{0,1,2}} (0b00111) in licq_circuits64, got {:?}",
        ws_circ.cache.licq_circuits64
    );
    let key_sup2 = ActiveSetKey::from_indices(5, &[0, 1, 2, 4]);
    assert!(is_licq_circuit_superset(
        &ws_circ.cache.licq_circuits64,
        &ws_circ.cache.licq_circuits_compact,
        &key_sup2
    ));
    assert!(matches!(
        evaluate_candidate(
            &prob_circ,
            &key_sup2,
            1e-6,
            None,
            &mut ws_circ,
            &mut prof_circ
        ),
        CandidateEval::StructuralLicq
    ));

    // 3. Multi-threaded `mt.rs` timeout / `stop_flag` abort must return `Err(SolveStatus::TimeLimitReached)` cleanly.
    let n_mt = 4usize;
    let m_mt = 8usize;
    let p_mt = 4usize;
    let mut h_mt = vec![0.0; n_mt * n_mt];
    let mut f_th_mt = vec![0.0; n_mt * p_mt];
    let mut a_mt = Vec::with_capacity(m_mt * n_mt);
    for i in 0..n_mt {
        h_mt[i * n_mt + i] = 1.0;
        f_th_mt[i * p_mt + i] = -1.5;
        let mut rp = vec![0.0; n_mt];
        rp[i] = 1.0;
        a_mt.extend_from_slice(&rp);
        let mut rn = vec![0.0; n_mt];
        rn[i] = -1.0;
        a_mt.extend_from_slice(&rn);
    }
    let raw_mt = make_raw(
        n_mt,
        m_mt,
        p_mt,
        h_mt,
        vec![0.0; n_mt],
        f_th_mt,
        a_mt,
        vec![0.35; m_mt],
        vec![0.0; m_mt * p_mt],
        vec![-1.0; p_mt],
        vec![1.0; p_mt],
    );
    let prob_mt = NormalizedProblem::from_raw(&raw_mt).unwrap();
    let online_mt = OnlineSolver::from_normalized(&prob_mt).unwrap();
    let seed_limits = ResourceLimits::default();
    let mut ctx_mt = ExplorationCtx::new(
        &prob_mt,
        &online_mt,
        R_MIN,
        true,
        &seed_limits,
        std::time::Instant::now(),
        0,
        None,
    );
    assert!(ctx_mt
        .classify_seed_key(ActiveSetKey::empty(prob_mt.m_ineq))
        .unwrap()
        .is_expandable());
    // Expire deadline immediately before launching MT workers so `stop_flag` / deadline aborts mid-claim.
    ctx_mt.deadline = Some(std::time::Instant::now());
    let mut sink_mt = CountOnlySink::default();
    let (mt_res, _, _, _) = run_exploration_mt(ctx_mt, 4, &mut sink_mt);
    assert_eq!(mt_res, Err(SolveStatus::TimeLimitReached));
}

#[test]
fn test_tier1_dual_mgs_qr_perturbation_bound_and_escalation() {
    use crate::kkt::{
        eff_whitening_cond_lh, emit_tier1_dual_rows_unit, tier1_amp_and_input_scales_cond,
        KktWorkspace, RowKind,
    };
    use crate::kkt_mgs_qr::{try_factor_and_solve_tier1_mgs_qr_ws_with_whiten, MgsQrOutcome};
    use empqp_core::problem::NormalizedProblem;

    // Case A: Exact dyadic L_H = [[1, 0], [0.75, 1/512]] (cond_l_h ~ 800 <= 1e4) with two active
    // rows at whitened angle 3e-7 and ||u*|| ~ 20 while exact lambda_tilde_1(theta) = 0.02 - theta.
    let inv_512 = 1.0 / 512.0;
    let h_a = vec![1.0, 0.75, 0.75, 0.75 * 0.75 + inv_512 * inv_512];
    let alpha_a = 3e-7_f64;
    let c_a = (1.0 - alpha_a * alpha_a).sqrt();
    let m0 = [0.6_f64, 0.8_f64];
    let m1 = [0.6 * c_a + 0.8 * alpha_a, 0.8 * c_a - 0.6 * alpha_a];
    let a0 = [m0[0], 0.75 * m0[0] + inv_512 * m0[1]];
    let a1 = [m1[0], 0.75 * m1[0] + inv_512 * m1[1]];
    let dot01 = m0[0] * m1[0] + m0[1] * m1[1];
    // Exact active solution: lambda_tilde_0(th) = 20.0 + th, lambda_tilde_1(th) = 0.02 - th,
    // u*(th) = -m0 * lambda_tilde_0(th) - m1 * lambda_tilde_1(th), w_i(th) = m_i^T u*(th).
    let b0_c = -(20.0 + 0.02 * dot01);
    let b0_th = -(1.0 - dot01);
    let b1_c = -(20.0 * dot01 + 0.02);
    let b1_th = -(dot01 - 1.0);
    let raw_a = make_raw(
        2,
        2,
        1,
        h_a,
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![a0[0], a0[1], a1[0], a1[1]],
        vec![b0_c, b1_c],
        vec![b0_th, b1_th],
        vec![-1.0],
        vec![1.0],
    );
    let prob_a = NormalizedProblem::from_raw(&raw_a).unwrap();
    assert!(prob_a.cond_l_h <= 1e4);
    let mut ws_a = KktWorkspace::new(&prob_a);
    let act = [0usize, 1usize];
    let out_mgs_a = try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
        &prob_a,
        None,
        &ws_a.pre.a_u_unit,
        &ws_a.pre.w_const_unit,
        &ws_a.pre.w_th_unit,
        &ws_a.pre.a_u_norms,
        &ws_a.pre.a_ineq_norms,
        &act,
        &mut ws_a.mgs,
        &mut ws_a.cache.licq_circuits64,
        &mut ws_a.cache.licq_circuits_compact,
        &mut ws_a.tier1.f_lam_tilde,
        &mut ws_a.tier1.g_lam_tilde,
        &mut ws_a.tier1.f_u,
        &mut ws_a.tier1.g_u,
    );
    assert!(
        matches!(out_mgs_a, MgsQrOutcome::Escalate),
        "whitened angle 3e-7 (< 1e-5) must escalate to Tier-2 instead of emitting under-bounded dual rows"
    );
    let (_, amp_dual_a, _, _) = tier1_amp_and_input_scales_cond(
        &prob_a,
        eff_whitening_cond_lh(&prob_a),
        None,
        &ws_a.pre.w_input_scale,
        &act,
        &[1.0, -1.0],
        &[20.0, 0.02],
        2.0 / (alpha_a * alpha_a),
    );
    assert!(amp_dual_a > 0.05);

    let sol_a = solve_explicit(&raw_a);
    assert_eq!(sol_a.status, SolveStatus::Solved);
    assert!(sol_a.diagnostics.max_kkt_residual <= 1e-9);
    assert!(
        (0..sol_a.n_regions).any(|r| sol_a.region_cheb_center(r)[0] < 0.02),
        "genuine critical region {{0, 1}} on [-1, 0.02] must not be falsely pruned"
    );

    // Case B: Inside MGS-QR admitted band (cond_l_h ~ 100, angle 2e-5 >= 1e-5, nonzero f / u_shift),
    // verify MGS-QR solves and `row_err_norm` strictly bounds exact dual halfspace error.
    let inv_64 = 1.0 / 64.0;
    let h_b = vec![1.0, 0.75, 0.75, 0.75 * 0.75 + inv_64 * inv_64];
    let alpha_b = 2e-5_f64;
    let c_b = (1.0 - alpha_b * alpha_b).sqrt();
    let m1_b = [0.6 * c_b + 0.8 * alpha_b, 0.8 * c_b - 0.6 * alpha_b];
    let a0_b = [m0[0], 0.75 * m0[0] + inv_64 * m0[1]];
    let a1_b = [m1_b[0], 0.75 * m1_b[0] + inv_64 * m1_b[1]];
    let dot_b = m0[0] * m1_b[0] + m0[1] * m1_b[1];
    // Include nonzero linear cost f = L_H * [10.0, -10.0]^T so u_shift = [-10.0, 10.0]^T != 0.
    let u_shift_ex = [-10.0_f64, 10.0_f64];
    let f_b = vec![
        -u_shift_ex[0],
        -(0.75 * u_shift_ex[0] + inv_64 * u_shift_ex[1]),
    ];
    let shift_w0 = m0[0] * u_shift_ex[0] + m0[1] * u_shift_ex[1];
    let shift_w1 = m1_b[0] * u_shift_ex[0] + m1_b[1] * u_shift_ex[1];
    let raw_b = make_raw(
        2,
        2,
        1,
        h_b,
        f_b,
        vec![0.0, 0.0],
        vec![a0_b[0], a0_b[1], a1_b[0], a1_b[1]],
        vec![
            shift_w0 - (20.0 + 0.25 * dot_b),
            shift_w1 - (20.0 * dot_b + 0.25),
        ],
        vec![-(1.0 - dot_b), -(dot_b - 1.0)],
        vec![-1.0],
        vec![1.0],
    );
    let prob_b = NormalizedProblem::from_raw(&raw_b).unwrap();
    let mut ws_b = KktWorkspace::new(&prob_b);
    let out_mgs_b = try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
        &prob_b,
        None,
        &ws_b.pre.a_u_unit,
        &ws_b.pre.w_const_unit,
        &ws_b.pre.w_th_unit,
        &ws_b.pre.a_u_norms,
        &ws_b.pre.a_ineq_norms,
        &act,
        &mut ws_b.mgs,
        &mut ws_b.cache.licq_circuits64,
        &mut ws_b.cache.licq_circuits_compact,
        &mut ws_b.tier1.f_lam_tilde,
        &mut ws_b.tier1.g_lam_tilde,
        &mut ws_b.tier1.f_u,
        &mut ws_b.tier1.g_u,
    );
    let MgsQrOutcome::Solved {
        amp_qr_dual,
        inv_r_fro2,
        ..
    } = out_mgs_b
    else {
        panic!("expected MgsQrOutcome::Solved at angle 2e-5 and cond_l_h ~ 100");
    };
    let (_, _, w_sc_b, _) = tier1_amp_and_input_scales_cond(
        &prob_b,
        eff_whitening_cond_lh(&prob_b),
        None,
        &ws_b.pre.w_input_scale,
        &act,
        &ws_b.tier1.f_lam_tilde,
        &ws_b.tier1.g_lam_tilde,
        inv_r_fro2,
    );
    let (mut a_rows, mut b_rhs, mut row_err, mut row_gn, mut kinds) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    emit_tier1_dual_rows_unit(
        &act,
        &ws_b.tier1.f_lam_tilde,
        &ws_b.tier1.g_lam_tilde,
        1,
        amp_qr_dual,
        None,
        w_sc_b,
        ws_b.pre.u_shift_mag,
        &mut a_rows,
        &mut b_rhs,
        &mut row_err,
        Some(&mut row_gn),
        &mut kinds,
    );
    // Exact normalized dual halfspace for row 1 (`0.25 - theta >= 0` => `theta <= 0.25`): a = 1.0, b = 0.25.
    let pos1 = kinds
        .iter()
        .position(|&k| k == RowKind::Dual(1))
        .expect("dual row 1 emitted");
    let actual_err = (a_rows[pos1] - 1.0).abs() + (b_rhs[pos1] - 0.25).abs();
    assert!(
        row_err[pos1] >= actual_err,
        "row_err_norm ({:.3e}) must bound actual dual halfspace error ({:.3e})",
        row_err[pos1],
        actual_err
    );
}

#[test]
fn test_tier1_cholesky_metric_perturbation_bound_and_cond_gate() {
    use crate::kkt::{
        eff_whitening_cond_lh, evaluate_active_set_with_hint, tier1_amp_and_input_scales_cond,
        KktEvalResult, KktWorkspace, RowKind,
    };
    use crate::prof::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    // High-conditioning Cholesky metric counterexample:
    // H = diag([[3, 3*(1 - 2e-13)], [3*(1 - 2e-13), 3]], 1) => cond_l_h ~ 3.162e6 > 1e4.
    let eps_hi = 2e-13_f64;
    let off_hi = 3.0 * (1.0 - eps_hi);
    let h_hi = vec![3.0, off_hi, 0.0, off_hi, 3.0, 0.0, 0.0, 0.0, 1.0];
    let gap_hi = 3.0 - off_hi;
    let raw_hi = make_raw(
        3,
        2,
        1,
        h_hi,
        vec![gap_hi, -gap_hi, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0, -1.0, 0.0],
        vec![-0.5, -1.75],
        vec![0.1, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_hi = NormalizedProblem::from_raw(&raw_hi).unwrap();
    assert!(prob_hi.cond_l_h > 1e4);
    let mut ws_hi = KktWorkspace::new(&prob_hi);
    let (amp_hi, amp_dual_hi, _, _) = tier1_amp_and_input_scales_cond(
        &prob_hi,
        eff_whitening_cond_lh(&prob_hi),
        None,
        &ws_hi.pre.w_input_scale,
        &[0],
        &[0.1],
        &[0.5],
        1.0,
    );
    assert!(
        amp_hi > 0.05 && amp_dual_hi > 0.05,
        "cond_lh^2 Cholesky metric perturbation must push amp ({amp_hi:.3e}) above 0.05"
    );

    let mut prof = PhaseProfiler::new();
    // Both k = 0 and k = 1 must escalate past Tier-1 when cond_l_h > 1e4.
    for key in [ActiveSetKey::empty(2), ActiveSetKey::from_indices(2, &[0])] {
        match evaluate_active_set_with_hint(
            &prob_hi, &key, 1e-6, None, &mut ws_hi, &mut prof, false,
        ) {
            KktEvalResult::Evaluated { sys, .. } => assert!(
                sys.used_qr_protection,
                "cond_l_h > 1e4 must escalate to Tier-2 QR protection (key={key:?})"
            ),
            other => panic!("unexpected KKT eval outcome for {key:?}: {other:?}"),
        }
    }
    let eps_solve = 2e-11_f64;
    let off_solve = 3.0 * (1.0 - eps_solve);
    let gap_solve = 3.0 - off_solve;
    let raw_solve = make_raw(
        3,
        2,
        1,
        vec![3.0, off_solve, 0.0, off_solve, 3.0, 0.0, 0.0, 0.0, 1.0],
        vec![gap_solve, -gap_solve, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0, -1.0, 0.0],
        vec![-0.5, -1.75],
        vec![0.1, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    let sol_hi = solve_explicit(&raw_solve);
    assert_eq!(sol_hi.status, SolveStatus::Solved);
    assert!(sol_hi.diagnostics.max_kkt_residual <= 1e-9);
    assert_eq!(sol_hi.n_regions, 2);

    // Moderate-conditioning regime inside Tier-1 (`cond_l_h ~ 3162 <= 1e4`):
    // verify Tier-1 inactive halfspace `row_err_norm` bounds actual Cholesky metric error.
    let eps_mod = 2e-7_f64;
    let off_mod = 3.0 * (1.0 - eps_mod);
    let h_mod = vec![3.0, off_mod, 0.0, off_mod, 3.0, 0.0, 0.0, 0.0, 1.0];
    let z_diff_mod = -2.0 / (3.0 - off_mod);
    let raw_mod = make_raw(
        3,
        2,
        1,
        h_mod,
        vec![1.0, -1.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0, -1.0, 0.0],
        vec![-0.5, z_diff_mod + 0.25],
        vec![0.1, 1.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_mod = NormalizedProblem::from_raw(&raw_mod).unwrap();
    assert!(prob_mod.cond_l_h > 1e3 && prob_mod.cond_l_h <= 1e4);
    let mut ws_mod = KktWorkspace::new(&prob_mod);
    let key1 = ActiveSetKey::from_indices(2, &[0]);
    let KktEvalResult::Evaluated { sys, .. } =
        evaluate_active_set_with_hint(&prob_mod, &key1, 1e-6, None, &mut ws_mod, &mut prof, false)
    else {
        panic!("expected Evaluated on moderate cond_l_h");
    };
    assert!(
        !sys.used_qr_protection,
        "cond_l_h <= 1e4 should stay in Tier-1"
    );
    let pos_inact = sys
        .row_kinds
        .iter()
        .position(|&k| k == RowKind::Inactive(1))
        .expect("inactive row 1 emitted");
    // Exact inactive constraint `z0* - z1* <= (z_diff_mod + 0.25) + th` => `-th <= 0.25` (`a = -1, b = 0.25`).
    let actual_inact_err =
        (sys.a_rows[pos_inact] - (-1.0)).abs() + (sys.b_rhs[pos_inact] - 0.25).abs();
    assert!(
        sys.row_err_norm[pos_inact] >= actual_inact_err,
        "Tier-1 inactive row_err_norm ({:.3e}) must bound Cholesky metric error ({:.3e})",
        sys.row_err_norm[pos_inact],
        actual_inact_err
    );
}

#[test]
fn test_dd_solve_active_kkt_laws_aligns_large_slope_intercept() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // 4D parameter / 4D primal near-collinear active vertex (`a_svd ~ 5e-6`, `scale = 5.0`),
    // constructed around a feasible KKT point `z_star = O(1), lam_star ~ 1.8e5 > 0` at `apt`
    // while `||F_z|| ~ 6e5` and `||g_z|| ~ 4e5` (`0.5 ULP ~ 3e-11`).
    let (n, m, p) = (4, 4, 4);
    let h = vec![
        2.0, 0.2, 0.0, 0.0, 0.2, 2.5, 0.1, 0.0, 0.0, 0.1, 1.8, 0.2, 0.0, 0.0, 0.2, 2.2,
    ];
    let eps = 5e-6_f64;
    let a = vec![
        1.0,
        0.3,
        -0.2,
        0.1,
        1.0,
        0.3 + eps,
        -0.2,
        0.1,
        0.0,
        0.4,
        1.0,
        -0.3,
        -0.2,
        0.1,
        0.2,
        1.0,
    ];
    let b_th = vec![
        0.31, -0.27, 0.19, -0.23, -0.29, 0.33, -0.17, 0.21, 0.13, -0.11, 0.25, -0.15, -0.19, 0.23,
        -0.13, 0.17,
    ];
    let f_th = vec![0.1; n * p];
    let apt = [
        0.6658239857590638,
        -0.6957406725079086,
        0.5544376343544274,
        0.7830003239727853,
    ];
    let th_orig: Vec<f64> = apt.iter().map(|&v| 5.0 * v).collect();
    let z_star = [1.2_f64, -0.7, 0.9, -0.4];
    let lam_star = [1.8e5_f64, 1.8e5, 3.5, 4.2];
    let b: Vec<f64> = (0..m)
        .map(|r| {
            let az: f64 = (0..n).map(|j| a[r * n + j] * z_star[j]).sum();
            let bt: f64 = (0..p).map(|t| b_th[r * p + t] * th_orig[t]).sum();
            az - bt
        })
        .collect();
    let f: Vec<f64> = (0..n)
        .map(|i| {
            let hz: f64 = (0..n).map(|j| h[i * n + j] * z_star[j]).sum();
            let atl: f64 = (0..m).map(|r| a[r * n + i] * lam_star[r]).sum();
            let ft: f64 = (0..p).map(|t| f_th[i * p + t] * th_orig[t]).sum();
            -(hz + atl + ft)
        })
        .collect();
    let raw = make_raw(n, m, p, h, f, f_th, a, b, b_th, vec![-5.0; p], vec![5.0; p]);
    let prob = NormalizedProblem::from_raw(&raw).unwrap();
    let ws = KktWorkspace::new(&prob);
    let act = [0usize, 1, 2, 3];
    let mut f_z = vec![0.0; n * p];
    let mut g_z = vec![0.0; n];
    let mut f_l = vec![0.0; m * p];
    let mut g_l = vec![0.0; m];
    let (zc, lc) = test_dd_solve_active_kkt_laws(
        &prob,
        &act,
        Some(&apt),
        &mut f_z,
        &mut g_z,
        &mut f_l,
        &mut g_l,
    )
    .expect("106-bit Dd active KKT solve succeeds");
    assert!(zc.iter().all(|v| v.is_finite()) && lc.iter().all(|v| v.is_finite()));
    let sys = crate::kkt::KktSystem {
        key: ActiveSetKey::from_indices(m, &act),
        active_ineq: act.to_vec(),
        q_rows: 0,
        p_eff: p,
        a_rows: Vec::new(),
        b_rhs: Vec::new(),
        row_err_norm: Vec::new(),
        row_raw_grad_norm: Vec::new(),
        row_kinds: Vec::new(),
        f_z_red: f_z,
        g_z_red: g_z,
        f_lam: f_l,
        g_lam: g_l,
        used_qr_protection: true,
        used_eft_ir: true,
        used_nullspace: false,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: f64::INFINITY,
        tier1_inv_r_fro: f64::INFINITY,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: f64::INFINITY,
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::None,
    };
    let det = ws.check_orig_kkt_detail(&prob, &sys, &apt);
    assert!(
        det.primal <= 1e-13 && det.comp <= 1e-9 && det.stationarity <= 1e-9,
        "expected <= 1e-9 KKT residual after Dd + ULP alignment, got {det:?}"
    );
}

#[test]
fn test_mt_caching_parity_and_memory_eviction() {
    // 6D box-constrained mpQP generating > 64 regions (triggers 24-pop 1T -> 4T escalation).
    let n = 6usize;
    let p = 6usize;
    let m = 2 * n;
    let mut h = vec![0.0; n * n];
    let mut a = vec![0.0; m * n];
    let mut b = vec![1.0; m];
    let mut b_th = vec![0.0; m * p];
    let mut f_th = vec![0.0; n * p];
    for i in 0..n {
        h[i * n + i] = 2.0 + 0.25 * (i as f64);
        f_th[i * p + i] = -2.5;
        if i + 1 < p {
            f_th[i * p + (i + 1)] = 0.75;
        }
        a[(2 * i) * n + i] = 1.0;
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i] = 0.8;
        b[2 * i + 1] = 0.8;
        b_th[(2 * i) * p + ((i + 2) % p)] = 0.2;
    }
    let raw = make_raw(
        n,
        m,
        p,
        h,
        vec![0.1; n],
        f_th,
        a,
        b,
        b_th,
        vec![-2.0; p],
        vec![2.0; p],
    );

    let sol_1t = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 1,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_1t.status, SolveStatus::Solved);
    assert!(sol_1t.n_regions >= 120);

    let sol_4t = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 4,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_4t.status, SolveStatus::Solved);
    assert_eq!(sol_4t.n_regions, sol_1t.n_regions);
    assert!(sol_4t.diagnostics.max_kkt_residual <= 1e-9);

    // Moderate cap (4 MB): optional frontier caches stay bounded / evict cleanly and solve succeeds!
    let sol_4t_mod = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 4,
            limits: crate::ResourceLimits {
                max_memory_bytes: Some(4 * 1024 * 1024),
                ..crate::ResourceLimits::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_4t_mod.status, SolveStatus::Solved);
    assert_eq!(sol_4t_mod.n_regions, sol_1t.n_regions);

    // Tiny cap (8 KB): must cleanly return MemoryLimitReached without panicking or hanging.
    let sol_4t_tiny = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 4,
            limits: crate::ResourceLimits {
                max_memory_bytes: Some(8 * 1024),
                ..crate::ResourceLimits::default()
            },
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_4t_tiny.status, SolveStatus::MemoryLimitReached);
}

#[test]
fn test_extreme_row_scale_inactive_ball_kkt_certification() {
    // High-magnitude inactive primal inequality row A = [[-1e12, 1e12]], B_th = [[-1e6]]:
    // verifies that pre-export ball certification audits inactive-row primal residuals across
    // the full inscribed Chebyshev ball and triggers EFT-IR polish rather than accepting
    // unwhitened 53-bit cancellation error.
    let raw = make_raw(
        2,
        1,
        1,
        vec![3.0, 1.1, 1.1, 3.0],
        vec![-4.1, -4.1],
        vec![0.0, 0.0],
        vec![-1e12, 1e12],
        vec![0.0],
        vec![-1e6],
        vec![-1.0],
        vec![1.0],
    );
    let settings = SolveSettings::with_min_radius(1e-7);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "max_kkt_residual = {:.3e} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );

    let report = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        report.passed,
        "verify_solution failed ({:?}): {:?}",
        report.status, report.fail_reasons
    );
    assert!(
        report.max_kkt_err <= 1e-9,
        "verify max_kkt_err = {:.3e} > 1e-9",
        report.max_kkt_err
    );
    assert_eq!(report.true_gaps + report.unresolved_gaps, 0);
    assert_eq!(report.overlap_errors, 0);
}

#[test]
fn test_extreme_row_scale_unconstrained_53bit_cancellation() {
    // High-magnitude inactive row whose uncompensated 53-bit residual cancels to 0.0 on the
    // unconstrained active set (k = 0), requiring Higham cancellation escalation to 106-bit EFT
    // evaluation and law polish so full-ball original-space KKT stays <= 1e-9.
    let raw = make_raw(
        2,
        1,
        1,
        vec![3.0, 1.1, 1.1, 3.0],
        vec![-4.1598600000011, -4.159860000003],
        vec![0.0, 0.0],
        vec![-1e12, 1e12],
        vec![1.0],
        vec![-1e-4],
        vec![-1.0],
        vec![1.0],
    );
    let settings = SolveSettings::with_min_radius(1e-7);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "max_kkt_residual = {:.3e} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );
    let report = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        report.passed,
        "verify_solution failed ({:?}): {:?}",
        report.status, report.fail_reasons
    );
    assert!(
        report.max_kkt_err <= 1e-9,
        "verify max_kkt_err = {:.3e} > 1e-9",
        report.max_kkt_err
    );
    assert_eq!(report.true_gaps + report.unresolved_gaps, 0);
    assert_eq!(report.overlap_errors, 0);
}

#[test]
fn test_extreme_row_scale_active_53bit_cancellation() {
    // High-magnitude active row (k = 1) whose uncompensated 53-bit primal residual cancels to 0.0,
    // verifying Higham cancellation escalation triggers 106-bit EFT evaluation and polish.
    let raw = make_raw(
        2,
        1,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![-1.1185, -2.1185],
        vec![0.0, 0.0],
        vec![-1e12, 1e12],
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let settings = SolveSettings::with_min_radius(1e-7);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "max_kkt_residual = {:.3e} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );
    let report = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        report.passed,
        "verify_solution failed ({:?}): {:?}",
        report.status, report.fail_reasons
    );
    assert!(
        report.max_kkt_err <= 1e-9,
        "verify max_kkt_err = {:.3e} > 1e-9",
        report.max_kkt_err
    );
    assert_eq!(report.true_gaps + report.unresolved_gaps, 0);
    assert_eq!(report.overlap_errors, 0);
}

#[test]
fn test_one_exchange_entry_hint_no_phantom_redundant_facet() {
    // 3D strictly convex mpQP where expanding {0} across Inactive(1) hits sub-epsilon slab {0, 1}
    // and falls back to 2-bit 1-exchange {1}. Dual(1) (-(th2 + th3)/sqrt(2) <= 0) is strictly
    // separated from CR({1}) and must not be marked kept via a 1-bit flip entry hint.
    let raw = make_raw(
        2,
        4,
        3,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, 0.0, -1.0, -1.0],
        vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0, 4e-8, -0.2],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        vec![-1.0, -1.0, -1.0],
        vec![1.0, 1.0, 1.0],
    );
    let settings = SolveSettings::with_min_radius(1e-6);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    let reg_idx = (0..sol.n_regions)
        .find(|&r| sol.region_active_set(r) == [1u32])
        .expect("expected active set {1} in explicit solution");
    let (a_reg, b_reg) = sol.region_halfspaces(reg_idx);
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..b_reg.len() {
        let a = &a_reg[i * 3..(i + 1) * 3];
        let nrm = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let dot_dual1 = (-inv_s2 * a[1] - inv_s2 * a[2]) / nrm.max(1e-30);
        let b_unit = b_reg[i] / nrm.max(1e-30);
        assert!(
            !(dot_dual1 > 1.0 - 1e-6 && b_unit.abs() < 1e-5),
            "region {{1}} emitted strictly redundant phantom Dual(1) facet: a={a:?}, b={}",
            b_reg[i]
        );
    }
    let report = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        report.passed,
        "verify_solution failed ({:?}): {:?}",
        report.status, report.fail_reasons
    );
    assert!(
        report.max_kkt_err <= 1e-9,
        "verify max_kkt_err = {:.3e} > 1e-9",
        report.max_kkt_err
    );
    assert_eq!(report.true_gaps + report.unresolved_gaps, 0);
    assert_eq!(report.overlap_errors, 0);
}

#[test]
fn test_diag_h_large_a_u_norm_no_dropped_row() {
    // 2D strictly-convex diagonal-H problem (`H = diag(1e-14, 1e-14)`, `d = 1e-7`) where
    // unscaled `||a_u[1]||_2^2` would overflow `f64::MAX` (`1e157^2 = +Inf`). Overflow-safe
    // inf-norm scaling keeps `a_u_norms[1]` finite so row 1 is never dropped and end-to-end
    // KKT and partition verification pass with `max_kkt <= 1e-9`.
    let raw = make_raw(
        2,
        2,
        1,
        vec![1e-14, 0.0, 0.0, 1e-14],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 1e150, 1e140],
        vec![0.0, 0.5e150],
        vec![-2.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("valid problem");
    assert_eq!(prob.class, empqp_core::types::ProblemClass::StrictConvexQp);
    let ws = crate::kkt::KktWorkspace::new(&prob);
    assert!(ws.pre.a_u_norms[1].is_finite() && ws.pre.a_u_norms[1] > 1e156);
    assert!(ws.pre.tier1_a_u_valid && ws.pre.h_diag_safe);

    let settings = SolveSettings::with_min_radius(1e-7);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "max_kkt_residual = {:.3e} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );
    let report = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        report.passed,
        "verify_solution failed ({:?}): {:?}",
        report.status, report.fail_reasons
    );
    assert!(
        report.max_kkt_err <= 1e-9,
        "verify max_kkt_err = {:.3e} > 1e-9",
        report.max_kkt_err
    );
    assert_eq!(report.true_gaps + report.unresolved_gaps, 0);
    assert_eq!(report.overlap_errors, 0);

    // Extreme `a_u_norm > 1e250` must disable both Tier-1 whitening and `h_diag_safe`.
    let raw_extreme = make_raw(
        2,
        2,
        1,
        vec![1e-14, 0.0, 0.0, 1e-14],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 1e250, 0.0],
        vec![0.0, 0.5e250],
        vec![-2.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_ext =
        empqp_core::problem::NormalizedProblem::from_raw(&raw_extreme).expect("valid extreme");
    let ws_ext = crate::kkt::KktWorkspace::new(&prob_ext);
    assert!(!ws_ext.pre.tier1_a_u_valid);
    assert!(!ws_ext.pre.h_diag_safe);
}

#[test]
fn test_qr_nullspace_rotated_stiff_h_refinement_and_fwd_bound() {
    // Rotated 3D ill-conditioned `H = blockdiag(Q diag(5e12, 1) Q^T, 1)` where the active
    // constraints align with the stiff eigenspace `(1, 2)/sqrt(5)` while `z` lies in the soft
    // nullspace `(-2, 1, 0)/sqrt(5)`. Verifies outer nullspace refinement runs to convergence
    // and `fwd` rigorously bounds `true_rel_err_z`.
    // Use exact integer/dyadic `z_true` in the soft eigenspace `(-2, 1, 0)` so both
    // `H * z_true == z_true` and `rhs_z = z_true + a_0^T * 1e10` are exact in IEEE-754 `f64`.
    let h00 = 1e12 + 0.8;
    let h01 = 2e12 - 0.4;
    let h11 = 4e12 + 0.2;
    let raw = make_raw(
        3,
        2,
        1,
        vec![h00, h01, 0.0, h01, h11, 0.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 2.0, 0.0, 1.0, 2.0, 1e-7],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob =
        empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("valid rotated 3D problem");
    let mut ws = crate::kkt::KktWorkspace::new(&prob);
    let active = [0usize, 1usize];
    let a_svd =
        crate::kkt_tier2_solve::factor_tier2_qr_a_ws(&prob, &active, false, 1e-13, &mut ws.tier2)
            .expect("full-rank active constraints");
    let fac = crate::kkt_tier2_solve::factor_tier2_qr_h22_ws(&prob, 2, a_svd, &mut ws.tier2)
        .expect("positive-definite reduced Hessian");

    for z_scale in [64.0f64, 8192.0f64] {
        let z_true = [-2.0 * z_scale, z_scale, 0.0];
        let lam_true = [1e10f64, 0.0];
        let rhs_z = [
            z_true[0] + lam_true[0],
            z_true[1] + 2.0 * lam_true[0],
            z_true[2],
        ];
        let rhs_b = [0.0f64, 0.0];
        let mut arena = vec![0.0f64; 64];
        let mut out_z = [0.0f64; 3];
        let mut out_lam = [0.0f64; 2];
        let (z_fwd, lam_fwd, _) = crate::kkt_tier2_solve::solve_qr_nullspace_col_ws(
            &prob,
            &active,
            &fac,
            &ws.tier2,
            &rhs_z,
            &rhs_b,
            &mut arena,
            &mut out_z,
            &mut out_lam,
        )
        .expect("QR nullspace solve should converge");
        let fwd = z_fwd.max(lam_fwd);
        let err_z_inf = (0..3)
            .map(|i| (out_z[i] - z_true[i]).abs())
            .fold(0.0f64, f64::max);
        let z_inf = z_true.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let true_rel_err_z = err_z_inf / (1.0 + z_inf);
        assert!(
            true_rel_err_z <= 1e-13,
            "z_scale={z_scale}: true_rel_err_z={true_rel_err_z:.3e} > 1e-13 (fwd={fwd:.3e})"
        );
        assert!(
            fwd >= true_rel_err_z,
            "z_scale={z_scale}: fwd={fwd:.3e} underestimated true_rel_err_z={true_rel_err_z:.3e}"
        );
        assert!(
            fwd <= 1e-9,
            "z_scale={z_scale}: fwd={fwd:.3e} unexpectedly loose (> 1e-9)"
        );
    }
}

#[test]
fn test_tier1_comp_bounds_decouple_bigm_row() {
    // Diagonal-Hessian 2D QP where active row 0 (`z_0 <= 1 + th_0`) is orthogonal to active row 1
    // (`z_1 <= 1e8`), and inactive row 2 (`-z_0 <= 1 - th_0`) only depends on `z_0`.
    // Normwise bounds smear the `1e8` RHS scale onto row 0 and row 2 (~1e-6), whereas
    // componentwise Higham bounds keep decoupled rows at machine precision (< 1e-12).
    let raw = make_raw(
        2,
        3,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
        vec![1.0, 1e8, 1.0],
        vec![1.0, 0.0, -1.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("valid 2D QP");
    let mut ws = crate::kkt::KktWorkspace::new(&prob);
    let active = [0usize, 1usize];
    let stats = crate::kkt::factor_and_solve_tier1_gram(
        &ws.pre.a_u_unit,
        &ws.pre.w_const_unit,
        &ws.pre.w_th_unit,
        &ws.pre.a_u_norms,
        &active,
        prob.n_red,
        prob.p_eff,
        1e-5,
        0.0,
        1e7,
        &mut ws.tier1.arena_f64,
        &mut ws.tier1.col,
        &mut ws.tier1.f_lam_tilde,
        &mut ws.tier1.g_lam_tilde,
    )
    .expect("Tier-1 Gram Cholesky succeeds");
    let (amp, amp_dual, w_sc, u_lc) = crate::kkt::tier1_amp_and_input_scales_cond(
        &prob,
        crate::kkt::eff_whitening_cond_lh(&prob),
        None,
        &ws.pre.w_input_scale,
        &active,
        &ws.tier1.f_lam_tilde,
        &ws.tier1.g_lam_tilde,
        stats.inv_r_fro2,
    );
    assert!(
        amp_dual * w_sc > 1e-7 && amp * (w_sc + u_lc) > 1e-7,
        "normwise scale should reflect the active 1e8 row"
    );

    let arena_sl = ws.tier1.arena_f64.as_slice();
    let k = active.len();
    let (mut inv_l_buf, mut abs_ginv_buf, mut eg_buf) = (Vec::new(), Vec::new(), Vec::new());
    let c_w = crate::kkt::compute_tier1_comp_dual_err_with_cw_ws(
        ws.pre.h_red_is_diag,
        1.0,
        None,
        &ws.pre.a_u_unit,
        &ws.pre.w_input_scale,
        &active,
        &arena_sl[k * k..2 * k * k],
        Some(&arena_sl[2 * k * k..3 * k * k]),
        &ws.tier1.f_lam_tilde,
        &ws.tier1.g_lam_tilde,
        prob.n_red,
        prob.p_eff,
        1.0,
        &mut ws.tier1.comp.err_lam,
        &mut ws.tier1.comp.lam_box,
        &mut inv_l_buf,
        &mut abs_ginv_buf,
        &mut eg_buf,
    )
    .expect("componentwise dual bound should succeed");
    assert!(c_w > 0.0 && c_w < 1e-13);
    assert!(
        ws.tier1.comp.err_lam[0] < 1e-12,
        "decoupled row 0 dual error must remain < 1e-12, got {:.3e}",
        ws.tier1.comp.err_lam[0]
    );
    assert!(
        ws.tier1.comp.err_lam[1] > ws.tier1.comp.err_lam[0] * 1e5,
        "big-M row 1 dual error should stay proportional to 1e8"
    );

    let _ = crate::kkt::accumulate_tier1_u_law(
        &ws.pre.a_u_unit,
        &active,
        &ws.tier1.f_lam_tilde,
        &ws.tier1.g_lam_tilde,
        prob.n_red,
        prob.p_eff,
        &mut ws.tier1.f_u,
        &mut ws.tier1.g_u,
    );
    let (_, _, dense_u_err) = crate::kkt::compute_tier1_comp_primal_err_with_cw(
        ws.pre.h_red_is_diag,
        1.0,
        None,
        &ws.pre.a_u_unit,
        ws.pre.u_shift_mag,
        &active,
        &ws.tier1.comp.err_lam,
        &ws.tier1.comp.lam_box,
        &ws.tier1.f_u,
        &ws.tier1.g_u,
        prob.n_red,
        prob.p_eff,
        &mut ws.tier1.comp.err_u_tot,
        &mut ws.tier1.comp.u_box_mag,
    );
    assert_eq!(dense_u_err, 0.0);
    assert!(
        ws.tier1.comp.err_u_tot[0] < 1e-12,
        "coordinate 0 primal error must stay decoupled from big-M coordinate 1, got {:.3e}",
        ws.tier1.comp.err_u_tot[0]
    );
}

#[test]
fn test_screen_inactive_add_local_rhs_farkas_gate() {
    use crate::kkt_rank1::{
        refresh_parent_cache_from_key, screen_inactive_add_for_parent, InactiveAddScreen,
    };

    // 2D QP with global `max_rhs_ratio > 1e8` caused solely by an uninvolved Big-M row 3
    // (`z_0 <= 1e9`), while well-scaled rows 0 (`z_0 <= 1`), 1 (`z_1 <= 1`), and 2
    // (`-z_0 - z_1 <= 1`) form a square exact Farkas certificate (`y_0 a_2 + y_1 a_0 + y_2 a_1 = 0`).
    let raw = make_raw(
        2,
        4,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0, -1.0, -1.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0, 1e9],
        vec![1.0, 0.0, -1.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("valid 2D QP");
    assert!(
        prob.max_rhs_ratio > 1e8,
        "global max_rhs_ratio must exceed 1e7, got {:.3e}",
        prob.max_rhs_ratio
    );
    let mut ws = crate::kkt::KktWorkspace::new(&prob);

    // Local active set `{0, 1}` + inactive `2`: local RHS ratio is O(1) <= 1e7 -> Farkas proves empty.
    let key_clean = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
    refresh_parent_cache_from_key(&prob, &key_clean, &mut ws);
    assert_eq!(
        screen_inactive_add_for_parent(&prob, &ws, &key_clean, 2),
        InactiveAddScreen::FarkasPrimalInfeasible
    );

    // When the 1e9 Big-M row 3 itself participates in `{3, 1}` + inactive `2`, local RHS ratio > 1e7,
    // so the local gate must conservatively return `KeepDrops { survivors: [], .. }` rather than Farkas.
    let key_bigm = ActiveSetKey::from_indices(prob.m_ineq, &[1, 3]);
    refresh_parent_cache_from_key(&prob, &key_bigm, &mut ws);
    assert!(
        matches!(
            screen_inactive_add_for_parent(&prob, &ws, &key_bigm, 2),
            InactiveAddScreen::KeepDrops {
                ref survivors,
                pruned: 2
            } if survivors.is_empty()
        ),
        "involved 1e9 Big-M row must not trigger FarkasPrimalInfeasible"
    );
}

#[test]
fn test_mgs_comp_bounds_upper_bound_cross_column_error() {
    use crate::kkt_mgs_qr::{
        compute_mgs_comp_bounds_with_whiten, try_factor_and_solve_tier1_mgs_qr_ws_with_whiten,
        MgsQrOutcome,
    };

    // Diagonal-Hessian 2D QP with nearly collinear active rows (`eps = 1e-5`) and large canceling
    // multipliers so cross-column MGS orthogonality error dominates the second dual component.
    let eps = 1e-5f64;
    let raw = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 1.0, eps],
        vec![-1e4, -1e4],
        vec![-1.0, -1.0 + 1e-3],
        vec![-1.0],
        vec![1.0],
    );
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("valid 2D QP");
    let mut ws = crate::kkt::KktWorkspace::new(&prob);
    let active = [0usize, 1usize];

    let outcome = try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
        &prob,
        None,
        &ws.pre.a_u_unit,
        &ws.pre.w_const_unit,
        &ws.pre.w_th_unit,
        &ws.pre.a_u_norms,
        &ws.pre.a_ineq_norms,
        &active,
        &mut ws.mgs,
        &mut ws.cache.licq_circuits64,
        &mut ws.cache.licq_circuits_compact,
        &mut ws.tier1.f_lam_tilde,
        &mut ws.tier1.g_lam_tilde,
        &mut ws.tier1.f_u,
        &mut ws.tier1.g_u,
    );
    assert!(
        matches!(outcome, MgsQrOutcome::Solved { .. }),
        "MGS QR should solve eps=1e-5 system"
    );

    let res = compute_mgs_comp_bounds_with_whiten(
        &mut ws.mgs,
        ws.pre.h_red_is_diag,
        1.0,
        None,
        &ws.pre.a_u_unit,
        &ws.pre.w_input_scale,
        ws.pre.u_shift_mag,
        &active,
        &ws.tier1.f_lam_tilde,
        &ws.tier1.g_lam_tilde,
        &ws.tier1.f_u,
        &ws.tier1.g_u,
        prob.n_red,
        prob.p_eff,
        &mut ws.tier1.comp.err_lam,
        &mut ws.tier1.comp.err_u_tot,
        &mut ws.tier1.comp.u_box_mag,
    );
    assert!(res.is_some(), "componentwise MGS bounds should succeed");

    // Verify bounds strictly exceed actual errors against 106-bit `Dd` reference solution.
    let mut dd_fz = vec![0.0f64; 2];
    let mut dd_gz = vec![0.0f64; 2];
    let mut dd_fl = vec![0.0f64; 2];
    let mut dd_gl = vec![0.0f64; 2];
    test_dd_solve_active_kkt_laws(
        &prob, &active, None, &mut dd_fz, &mut dd_gz, &mut dd_fl, &mut dd_gl,
    )
    .expect("Dd reference solve succeeds");

    for r in 0..2 {
        let scale = ws.pre.a_u_norms[active[r]];
        let err_g = (ws.tier1.g_lam_tilde[r] - dd_gl[r] * scale).abs();
        let err_f = (ws.tier1.f_lam_tilde[r] - dd_fl[r] * scale).abs();
        assert!(
            ws.tier1.comp.err_lam[r] > err_g + err_f,
            "MGS dual bound[{r}]={:.3e} must exceed actual error {:.3e}",
            ws.tier1.comp.err_lam[r],
            err_g + err_f
        );
    }
    for d in 0..2 {
        let err_g = (ws.tier1.g_u[d] - dd_gz[d]).abs();
        let err_f = (ws.tier1.f_u[d] - dd_fz[d]).abs();
        assert!(
            ws.tier1.comp.err_u_tot[d] > err_g + err_f,
            "MGS primal bound[{d}]={:.3e} must exceed actual error {:.3e}",
            ws.tier1.comp.err_u_tot[d],
            err_g + err_f
        );
    }

    // Check worst-case cross-column MGS orthogonality leak (`O(eps_mach * |lam_0| / R[1,1])`)
    // is explicitly covered by `comp.err_lam[1]`.
    let lam0_box = ws.tier1.g_lam_tilde[0].abs() + ws.tier1.f_lam_tilde[0].abs();
    let r11 = ws.mgs.r[3].abs();
    let min_cross_leak = f64::EPSILON * lam0_box / r11;
    assert!(
        ws.tier1.comp.err_lam[1] > min_cross_leak,
        "MGS dual bound[1]={:.3e} must cover cross-column leak {:.3e}",
        ws.tier1.comp.err_lam[1],
        min_cross_leak
    );
}

#[test]
fn test_dense_hessian_comp_primal_err_includes_lam_l1() {
    use crate::kkt::compute_tier1_comp_primal_err_with_cw;

    // Dense Hessian (`!h_red_is_diag`) where two large multipliers cancel in `u` so
    // `||u_box||_2` is O(1) while `||lam_box||_1` is 2e8.
    let n_red = 2usize;
    let p_eff = 1usize;
    let cond_lh = 100.0f64;
    let a_u_unit = vec![1.0, 0.0, -1.0, 0.0];
    let active = [0usize, 1usize];
    let err_lam = [1e-6, 1e-6];
    let lam_box = [1e8, 1e8];
    let f_u = vec![0.1, 0.0];
    let g_u = vec![0.5, 0.0];
    let u_shift_mag = 1.0f64;
    let mut err_u_tot = Vec::new();
    let mut u_box_mag = Vec::new();

    let (c_w, _c_self, dense_u_err) = compute_tier1_comp_primal_err_with_cw(
        false,
        cond_lh,
        None,
        &a_u_unit,
        u_shift_mag,
        &active,
        &err_lam,
        &lam_box,
        &f_u,
        &g_u,
        n_red,
        p_eff,
        &mut err_u_tot,
        &mut u_box_mag,
    );

    // Worst-case whitening perturbation `||sum_r Delta a_{u,r} lam_r||_2` reaches `c_w * ||lam_box||_1`.
    let lam_box_l1 = lam_box[0] + lam_box[1];
    let actual_whitening_pert = c_w * lam_box_l1;
    assert!(
        dense_u_err >= actual_whitening_pert,
        "dense_u_err={dense_u_err:.3e} must cover dense whitening error {actual_whitening_pert:.3e}"
    );
}

#[test]
fn test_dual_drop_screen_preserves_feasible_exchange() {
    use crate::kkt_rank1::{prepare_dual_drop_screen, refresh_parent_cache_from_key};

    // 2D QP with active set `{0, 1}` crossing `Dual(0)` and inactive constraint `2`.
    let raw = make_raw(
        2,
        3,
        1,
        vec![2.0, 0.4, 0.4, 2.0],
        vec![0.0, 0.0],
        vec![-1.0, -0.5],
        vec![1.0, 0.0, 0.0, 1.0, 0.6, 0.8],
        vec![0.5, 0.5, 0.5],
        vec![0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("valid 2D QP");
    let mut ws = crate::kkt::KktWorkspace::new(&prob);
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
    refresh_parent_cache_from_key(&prob, &key, &mut ws);
    let scr = prepare_dual_drop_screen(&prob, &ws, &key, 0)
        .expect("prepare_dual_drop_screen succeeds on well-conditioned parent");

    // Case A: slightly negative slack (`-5e-13`) with tiny `tilde_lam_d_out = -1e-14` leaves
    // `s_u(u_B) < 0` (`tilde_lam'_2 > 0`), so the 1-exchange neighbor is feasible and must NOT be pruned.
    assert!(
        !scr.cert_infeas(-1e-14, 0.5, -5e-13, 1e-12),
        "feasible 1-exchange with small negative slack must not be pruned"
    );

    // Case B: tiny positive slack (`2e-9`) with tiny negative `u_k = -1e-12` and large negative
    // `tilde_lam_d_out = -1e5` makes `tilde_lam_d_out * delta_d * u_k > s_u_out`, so `s_u(u_B) < 0`
    // and the 1-exchange neighbor is strictly feasible and must NOT be pruned.
    assert!(
        !scr.cert_infeas(-1e5, -1e-12, 2e-9, 1e-12),
        "feasible 1-exchange with large negative multiplier and negative u_k must not be pruned"
    );

    // Case C: strictly positive slack (`1e-2`) with positive `u_k = 0.5` and negative `tilde_lam_d_out`
    // makes `s_u(u_B) > 0` (`tilde_lam'_2 < 0`), so pruning IS rigorously certified.
    assert!(
        scr.cert_infeas(-1e-4, 0.5, 1e-2, 1e-10),
        "provably dual-infeasible 1-exchange should be pruned"
    );
}

#[test]
fn test_fast64_clause_store_unit_prop_margin_soundness_and_mgs_tier2_learning() {
    use crate::farkas_clause::{ClauseRecord, ConstFail};
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace, Tier1TriFactor};
    use crate::kkt_mgs_qr::{try_factor_and_solve_tier1_mgs_qr_ws_with_whiten, MgsQrOutcome};
    use crate::prof::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    // 2D strictly convex mpQP with 5 constraints:
    //   0:  z0 <= 0.4 + 0.5 * th0
    //   1: -z0 <= 0.4 - 0.5 * th0   (parallel opposite pair with 0: active {0, 1} impossible!)
    //   2:  z1 <= 0.3 + 0.5 * th1
    //   3: -z1 <= 0.3 - 0.5 * th1
    //   4:  z0 <= 2.5 + 0.5 * th0   (strictly dominated by 0; when 0 is active, mu_4 >= 2.1!)
    // On [-1, 1]^2, if {0} is active then z0 = 0.4 + 0.5*th0, so constraint 4 has exact slack
    // mu_4 = 2.1 > 0 and constraint 1 has exact slack mu_1 = 0.8 > 0 for every theta in [-1, 1]^2.
    let raw = make_raw(
        2,
        5,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-1.5, 0.0, 0.0, -1.5],
        vec![
            1.0, 0.0, // 0
            -1.0, 0.0, // 1
            0.0, 1.0, // 2
            0.0, -1.0, // 3
            1.0, 0.0, // 4
        ],
        vec![0.4, 0.4, 0.3, 0.3, 2.5],
        vec![
            0.5, 0.0, // 0
            -0.5, 0.0, // 1
            0.0, 0.5, // 2
            0.0, -0.5, // 3
            0.5, 0.0, // 4
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 2D mpQP");
    let mut ws = KktWorkspace::new(&prob);
    assert!(ws.cache.clause_cache.is_unit_prop_enabled());

    // 1. Learn a clause via MGS-QR UpperR on infeasible active set {4} when constraint 0 is violated:
    //    Active set {4} forces z0 = 2.5 + 0.5*th0, which violates constraint 0 (`z0 <= 0.4 + 0.5*th0`)
    //    with constant negative slack -2.1 on all of [-1, 1]^2!
    let act4 = [4usize];
    let mgs_out = try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
        &prob,
        None,
        &ws.pre.a_u_unit,
        &ws.pre.w_const_unit,
        &ws.pre.w_th_unit,
        &ws.pre.a_u_norms,
        &ws.pre.a_ineq_norms,
        &act4,
        &mut ws.mgs,
        &mut ws.cache.licq_circuits64,
        &mut ws.cache.licq_circuits_compact,
        &mut ws.tier1.f_lam_tilde,
        &mut ws.tier1.g_lam_tilde,
        &mut ws.tier1.f_u,
        &mut ws.tier1.g_u,
    );
    assert!(matches!(mgs_out, MgsQrOutcome::Solved { .. }));
    assert!(ws.cache.clause_cache.learn_from_const_row(
        &act4,
        Some(Tier1TriFactor::MgsQr(&ws.mgs.r[..1])),
        ConstFail::InactiveIneq(0),
        &ws.pre.a_u_unit,
        &ws.pre.a_u_norms,
        &ws.pre.w_const_unit,
        &ws.pre.w_th_unit,
        &ws.pre.w_input_scale,
        ws.pre.eq.as_ref(),
        None,
    ));
    assert!(ws
        .cache
        .clause_cache
        .is_cand_infeasible(&ActiveSetKey::from_indices(5, &[4])));
    assert!(!ws
        .cache
        .clause_cache
        .is_cand_infeasible(&ActiveSetKey::from_indices(5, &[0])));

    // 2. Unit-propagation on feasible active set {0}: must derive a sound positive lower bound
    //    `mu_s_lo[4]` strictly bounded above by exact whitened slack `mu_tilde_4 = 2.1 / a_u_norms[4]`.
    let mut mu_lo = [0.0f32; 64];
    let mut lam_lo = [0.0f32; 64];
    let hit = ws.cache.clause_cache.screen_implied_redundant(
        &ActiveSetKey::from_indices(5, &[0]),
        &mut mu_lo,
        &mut lam_lo,
    );
    assert!(
        hit,
        "expected unit-propagation hit for inactive constraint 4"
    );
    let exact_mu_tilde_4 = 2.1 / ws.pre.a_u_norms[4];
    assert!(
        mu_lo[4] > 0.0 && (mu_lo[4] as f64) <= exact_mu_tilde_4,
        "certified mu_s_lo[4]={} must lie in (0, {:.6}]",
        mu_lo[4],
        exact_mu_tilde_4
    );

    // 3. Learn from Tier-2 unwhitened infeasibility on active set {4} directly via `evaluate_active_set(..., true)`.
    let mut ws2 = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    let res_t2 = evaluate_active_set(
        &prob,
        &ActiveSetKey::from_indices(5, &[4]),
        1e-6,
        &mut ws2,
        &mut prof,
        true,
    );
    assert!(matches!(res_t2, KktEvalResult::Evaluated { .. }));
    assert!(
        ws2.cache.clause_cache.len() >= 1,
        "Tier-2 infeasibility on {{4}} must learn a certified clause"
    );
    assert!(ws2
        .cache
        .clause_cache
        .is_cand_infeasible(&ActiveSetKey::from_indices(5, &[4])));

    // 4. Exhaustive brute-force parity over 1-, 2-, and 3+-literal clauses including watch completeness.
    let mut cache = crate::farkas_clause::FarkasClauseCache::new(&prob);
    let raw_recs: &[(u64, u64, f32, f32)] = &[
        (1u64 << 0, 0, 0.1, 0.0),
        (0, 1u64 << 1, 0.0, 0.2),
        ((1u64 << 2) | (1u64 << 3), 0, 0.3, 0.0),
        (1u64 << 2, 1u64 << 4, 0.35, 0.4),
        (0, (1u64 << 3) | (1u64 << 4), 0.0, 0.5),
        ((1u64 << 1) | (1u64 << 3) | (1u64 << 4), 1u64 << 2, 0.6, 0.7),
    ];
    for &(nm0, pm0, s_mu, s_lam) in raw_recs {
        assert!(cache.insert_record(&ClauseRecord::from_w1(nm0, pm0, s_mu, s_lam)));
    }
    for a in 0u64..32u64 {
        let key = ActiveSetKey::U64(a);
        let ref_inf = raw_recs
            .iter()
            .any(|&(nm0, pm0, _, _)| ((nm0 & !a) | (pm0 & a)) == 0);
        assert_eq!(cache.is_cand_infeasible(&key), ref_inf);
        let mut ref_mu = [0.0f32; 64];
        let mut ref_lam = [0.0f32; 64];
        let mut ref_any = false;
        for &(nm0, pm0, s_mu, s_lam) in raw_recs {
            let bad = (nm0 & !a) | (pm0 & a);
            if bad != 0 && (bad & bad.wrapping_sub(1)) == 0 {
                let bit = bad.trailing_zeros() as usize;
                if ((a >> bit) & 1) == 0 {
                    if s_mu > ref_mu[bit] {
                        ref_mu[bit] = s_mu;
                        ref_any = true;
                    }
                } else if s_lam > ref_lam[bit] {
                    ref_lam[bit] = s_lam;
                    ref_any = true;
                }
            }
        }
        let mut got_mu = [0.0f32; 64];
        let mut got_lam = [0.0f32; 64];
        let got_any = cache.screen_implied_redundant(&key, &mut got_mu, &mut got_lam);
        assert_eq!(got_any, ref_any);
        assert_eq!(got_mu, ref_mu);
        assert_eq!(got_lam, ref_lam);
    }

    // 5. Full explicit solve + independent zero-trust verification.
    let sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(rep.passed, "verify_solution failed: {:?}", rep.fail_reasons);
    assert!(rep.max_kkt_err <= 1e-9);
}

#[test]
fn test_eval_ball_metrics_5_catches_ill_conditioned_dual_perturbation() {
    use crate::kkt::{KktSystem, KktWorkspace, RowKind};
    use crate::kkt_polish::eval_ball_metrics_5;
    use empqp_core::problem::NormalizedProblem;

    // Nearly collinear active constraints with H = I_2, p = 1, k = 2:
    //   a_0 = [1, 0], a_1 = [sqrt(1 - 1e-12), 1e-6].
    // Exact z(th) = -A^T lam(th) for lam(th) = [1, 0.1 + th] on B(0, 0.1).
    // Perturbing g_z[1] by 1e-11 yields stationarity residual 1e-11 (5e-12 scaled)
    // and zero unshifted dual violation, yet the exact dual perturbation is ~5e-6 >> 1e-9.
    let s = 1e-6_f64;
    let c = (1.0 - s * s).sqrt();
    let g_z_exact = [-1.0 - 0.1 * c, -0.1 * s];
    let f_z_exact = [-c, -s];
    let b0 = g_z_exact[0];
    let b1 = c * g_z_exact[0] + s * g_z_exact[1];
    let bth0 = f_z_exact[0];
    let bth1 = c * f_z_exact[0] + s * f_z_exact[1];

    let raw = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0, c, s],
        vec![b0, b1],
        vec![bth0, bth1],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid problem");
    let mut ws = KktWorkspace::new(&prob);

    // R = [[1, c], [0, s]] => R^{-1} = [[1, -c/s], [0, 1/s]], ||R^{-1}||_F = sqrt(1 + (c^2 + 1)/s^2).
    let inv_r_fro = (1.0 + (c * c + 1.0) / (s * s)).sqrt();
    let mut sys = KktSystem {
        key: ActiveSetKey::from_indices(2, &[0, 1]),
        active_ineq: vec![0, 1],
        q_rows: 2,
        p_eff: 1,
        a_rows: vec![1.0, -1.0],
        b_rhs: vec![1.0, 1.0],
        row_err_norm: vec![0.0, 0.0],
        row_raw_grad_norm: vec![1.0, 1.0],
        row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
        f_z_red: vec![f_z_exact[0], f_z_exact[1]],
        g_z_red: vec![g_z_exact[0], g_z_exact[1] + 1e-11],
        f_lam: vec![0.0, 1.0],
        g_lam: vec![1.0, 0.1],
        used_qr_protection: false,
        used_eft_ir: false,
        used_nullspace: false,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: 1.0,
        tier1_inv_r_fro: inv_r_fro,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: (c * c + s * s).sqrt(),
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::None,
    };

    let m = eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws)
        .expect("eval_ball_metrics_5 should return metrics");
    assert!(
        m.ball_dual_sc > 1e-6 && m.ball_max > 5e-10 && m.fast_max > 5e-10,
        "dual sensitivity shift must catch ill-conditioned perturbation (got {m:?})"
    );

    // Non-finite tier1_inv_r_fro on an unprotected Tier-1 system must fail closed (infinity),
    // even when used_mgs_qr is false.
    sys.tier1_inv_r_fro = f64::INFINITY;
    let m_inf = eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws)
        .expect("eval_ball_metrics_5 should return metrics");
    assert!(
        !m_inf.ball_dual_sc.is_finite() || m_inf.ball_max > 5e-10,
        "non-finite tier1_inv_r_fro must not silently zero dual sensitivity (got {m_inf:?})"
    );
}

#[test]
fn test_certified_tier1_export_bound_rejects_ill_conditioned_dense_h_slope_residual() {
    use crate::kkt::{KktSystem, KktWorkspace, RowKind};
    use crate::kkt_polish::try_certified_tier1_export_bound;
    use empqp_core::problem::NormalizedProblem;

    // Dense ill-conditioned H = U diag(1, 1e-8) U^T with U = 1/sqrt(2) [[1, 1], [1, -1]].
    // Unconstrained (k = 0) with f_th = [1, -1], exact f_z = [-1e8, 1e8].
    // Perturbing f_z by [1e-4, 1e-4] produces slope stationarity residual [1e-4, 1e-4]
    // (scaled ~5e-5 >> 1e-9), while ball residual on B(0, 1e-6) is ~5e-11 and |H F_z| ~ 1e8.
    let h_diag_val = 0.5 * (1.0 + 1e-8);
    let h_off_val = 0.5 * (1.0 - 1e-8);
    let raw = make_raw(
        2,
        1,
        1,
        vec![h_diag_val, h_off_val, h_off_val, h_diag_val],
        vec![0.0, 0.0],
        vec![1.0, -1.0],
        vec![1e-10, 0.0],
        vec![1e6],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid dense ill-conditioned problem");
    let mut ws = KktWorkspace::new(&prob);
    assert!(
        !ws.pre.h_red_is_diag,
        "test requires dense non-diagonal H to exercise dense-H MGS-QR stationarity scaling"
    );

    let sys = KktSystem {
        key: ActiveSetKey::from_indices(1, &[]),
        active_ineq: Vec::new(),
        q_rows: 2,
        p_eff: 1,
        a_rows: vec![1.0, -1.0],
        b_rhs: vec![1.0, 1.0],
        row_err_norm: vec![0.0, 0.0],
        row_raw_grad_norm: vec![1.0, 1.0],
        row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
        f_z_red: vec![-1e8 + 1e-4, 1e8 + 1e-4],
        g_z_red: vec![0.0, 0.0],
        f_lam: Vec::new(),
        g_lam: Vec::new(),
        used_qr_protection: false,
        used_eft_ir: false,
        used_nullspace: false,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: 1.0,
        tier1_inv_r_fro: 1.0,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: 1.0,
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::MgsQr {
            r_a: Vec::new(),
            r_min: 1.0,
            r_max: 1.0,
            inv_r_fro2: 1.0,
        },
    };

    let bound = try_certified_tier1_export_bound(
        &prob,
        &sys,
        &[0.0],
        1e-6,
        1e-6,
        1e-6,
        Some((1.0, 0.0)),
        &mut ws,
    );
    assert!(
        bound.is_none(),
        "must reject 5e-5 dense-H slope stationarity residual (got {bound:?})"
    );
}

#[test]
fn test_inv_lh_fro_neumann_protection_ill_conditioned_4x4() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // Dense 4x4 SPD placeholder so KktWorkspace::new exercises the dense lower-triangular branch.
    let h_dense = vec![
        2.0, 0.2, 0.1, 0.05, 0.2, 2.0, 0.2, 0.1, 0.1, 0.2, 2.0, 0.2, 0.05, 0.1, 0.2, 2.0,
    ];
    let raw = make_raw(
        4,
        1,
        1,
        h_dense,
        vec![0.0; 4],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![10.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let mut prob = NormalizedProblem::from_raw(&raw).expect("valid dense 4x4 problem");

    // Severe ill-conditioned 4x4 lower-triangular L_H with exact ||L_H^{-1}||_2 =
    // 2.0199009876729777e13 (>= 1.9561304327865121e13), where unprotected f64 forward-sub
    // underestimates ||L_H^{-1}||_2 on both scalar and FMA paths. Neumann protection must
    // yield a sound upper bound >= exact ||L_H^{-1}||_2.
    prob.l_h = Some(vec![
        1.0,
        0.0,
        0.0,
        0.0,
        1e7,
        0.9,
        0.0,
        0.0,
        1e7 + 10.0,
        0.9,
        1e-6,
        0.0,
        0.0,
        0.0,
        1.0,
        5e-7,
    ]);
    let ws_severe = KktWorkspace::new(&prob);
    assert!(!ws_severe.pre.h_red_is_diag);
    assert!(
        ws_severe.pre.inv_lh_fro >= 2.0199009876729777e13,
        "Neumann-protected inv_lh_fro must upper-bound ill-conditioned 4x4 ||L_H^{{-1}}||_2 (got {:e})",
        ws_severe.pre.inv_lh_fro
    );

    // Moderately ill-conditioned 4x4 L_H (rho < 0.5) with exact ||L_H^{-1}||_2 =
    // 1.0099505049276338e9: bound must remain finite and strictly >= exact norm.
    prob.l_h = Some(vec![
        1.0,
        0.0,
        0.0,
        0.0,
        1e5,
        0.9,
        0.0,
        0.0,
        1e5 + 10.0,
        0.9,
        1e-4,
        0.0,
        0.0,
        0.0,
        1.0,
        1e-4,
    ]);
    let ws_mod = KktWorkspace::new(&prob);
    assert!(
        ws_mod.pre.inv_lh_fro.is_finite() && ws_mod.pre.inv_lh_fro >= 1.0099505049276338e9,
        "finite Neumann-protected inv_lh_fro must upper-bound moderate 4x4 ||L_H^{{-1}}||_2 (got {:e})",
        ws_mod.pre.inv_lh_fro
    );
}

#[test]
fn test_eval_ball_metrics_5_nan_center_or_radius_fails_closed() {
    use crate::kkt::{KktSystem, KktWorkspace, RowKind};
    use crate::kkt_polish::eval_ball_metrics_5;
    use empqp_core::problem::NormalizedProblem;

    let raw = make_raw(
        2,
        1,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0],
        vec![10.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid problem");
    let mut ws = KktWorkspace::new(&prob);
    let mut sys = KktSystem {
        key: ActiveSetKey::from_indices(1, &[]),
        active_ineq: Vec::new(),
        q_rows: 2,
        p_eff: 1,
        a_rows: vec![1.0, -1.0],
        b_rhs: vec![1.0, 1.0],
        row_err_norm: vec![0.0, 0.0],
        row_raw_grad_norm: vec![1.0, 1.0],
        row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
        f_z_red: vec![-1.0, 0.0],
        g_z_red: vec![0.0, 0.0],
        f_lam: Vec::new(),
        g_lam: Vec::new(),
        used_qr_protection: false,
        used_eft_ir: false,
        used_nullspace: false,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: 1.0,
        tier1_inv_r_fro: 1.0,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: 1.0,
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::None,
    };

    assert!(eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws).is_some());
    assert!(eval_ball_metrics_5(&prob, &sys, &[f64::NAN], 0.1, &mut ws).is_none());
    assert!(eval_ball_metrics_5(&prob, &sys, &[0.0], f64::NAN, &mut ws).is_none());
    assert!(eval_ball_metrics_5(&prob, &sys, &[f64::INFINITY], 0.1, &mut ws).is_none());
    assert!(eval_ball_metrics_5(&prob, &sys, &[0.0], -0.1, &mut ws).is_none());

    sys.g_z_red[0] = f64::NAN;
    assert!(eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws).is_none());

    // Infinite or overflow-inducing finite f_z_red must fail closed (None or non-finite fast_max),
    // never returning a finite fast_max <= 5e-10 via 0.0_f64.max(NaN).
    sys.g_z_red[0] = 0.0;
    sys.f_z_red = vec![f64::INFINITY, 0.0];
    let m_fz_inf = eval_ball_metrics_5(&prob, &sys, &[1.0], 0.1, &mut ws);
    assert!(
        m_fz_inf.is_none() || m_fz_inf.is_some_and(|m| !m.fast_max.is_finite()),
        "Inf f_z_red must fail closed (got {m_fz_inf:?})"
    );

    sys.f_z_red = vec![1e305, 0.0];
    let m_fz_big = eval_ball_metrics_5(&prob, &sys, &[1.0], 0.1, &mut ws);
    assert!(
        m_fz_big.is_none() || m_fz_big.is_some_and(|m| !m.fast_max.is_finite()),
        "overflowing finite f_z_red=1e305 must fail closed (got {m_fz_big:?})"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_refine_x_basis_tile_rejects_nonfinite_and_enforces_residual_contract() {
    use crate::minrep::MinrepWorkspace;
    use crate::minrep_f64::refine_x_basis_tile_tol;

    if !(std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("popcnt"))
    {
        return;
    }

    let mut ws = MinrepWorkspace::new();
    ws.a_flat = vec![0.0; 16];
    ws.a_flat[0] = 1.0;
    ws.a_flat[3] = 1.0;
    ws.slacks_64 = vec![1.0, 1.0];
    let mut basis = [0u16; 8];
    basis[0] = 0;
    basis[1] = 1;
    let box_pos = [1.0f64; 8];
    let box_neg = [1.0f64; 8];
    let mut bt_id = [[0.0f32; 8]; 8];
    bt_id[0][0] = 1.0;
    bt_id[1][1] = 1.0;
    let x_near = [1.0f32 + 5e-8, 1.0f32 - 5e-8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // Valid inverse converges to <= 1e-12 residual.
    let ok = unsafe {
        refine_x_basis_tile_tol::<1, 8, 2>(
            &ws, &basis, &bt_id, &x_near, &box_pos, &box_neg, 2, 2, 1.0, 1e-12,
        )
    }
    .expect("well-conditioned refinement should succeed");
    assert!((ok[0] - 1.0).abs() <= 1e-12 && (ok[1] - 1.0).abs() <= 1e-12);

    // Corrupted inverse when pass-0 residual is <= 1e-7 must NOT early-exit with unverified x.
    let mut bt_bad = [[0.0f32; 8]; 8];
    bt_bad[0][0] = 100.0;
    bt_bad[1][1] = 100.0;
    let bad = unsafe {
        refine_x_basis_tile_tol::<1, 8, 2>(
            &ws, &basis, &bt_bad, &x_near, &box_pos, &box_neg, 2, 2, 1.0, 1e-12,
        )
    };
    assert!(
        bad.is_none(),
        "diverged refinement must fail residual contract instead of early-exiting (got {bad:?})"
    );

    // Non-finite inputs (NaN RHS, NaN B^{-1}, NaN initial x) must all fail closed to None.
    let mut bt_nan = [[0.0f32; 8]; 8];
    bt_nan[0][0] = f32::NAN;
    bt_nan[1][1] = 1.0;
    assert!(unsafe {
        refine_x_basis_tile_tol::<1, 8, 2>(
            &ws, &basis, &bt_nan, &x_near, &box_pos, &box_neg, 2, 2, 1.0, 1e-12,
        )
    }
    .is_none());

    let x_nan = [f32::NAN, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(unsafe {
        refine_x_basis_tile_tol::<1, 8, 2>(
            &ws, &basis, &bt_id, &x_nan, &box_pos, &box_neg, 2, 2, 1.0, 1e-12,
        )
    }
    .is_none());

    ws.slacks_64[0] = f64::NAN;
    assert!(unsafe {
        refine_x_basis_tile_tol::<1, 8, 2>(
            &ws, &basis, &bt_id, &x_near, &box_pos, &box_neg, 2, 2, 1.0, 1e-12,
        )
    }
    .is_none());

    // Multi-tile (T=4, CAP=32, P_FIXED=0, p=25) residual + NaN rejection check.
    let p_hi = 25usize;
    let mut ws_hi = MinrepWorkspace::new();
    ws_hi.a_flat = vec![0.0; p_hi * p_hi + 32];
    ws_hi.slacks_64 = vec![1.0; p_hi];
    let mut basis_hi = [0u16; 32];
    let mut bt_hi = [[0.0f32; 32]; 32];
    let mut x_hi = [0.0f32; 32];
    for j in 0..p_hi {
        ws_hi.a_flat[j * p_hi + j] = 1.0;
        basis_hi[j] = j as u16;
        bt_hi[j][j] = 1.0;
        x_hi[j] = 1.0 + if (j & 1) == 0 { 5e-8 } else { -5e-8 };
    }
    let bp32 = [1.0f64; 32];
    let bn32 = [1.0f64; 32];
    let ok_hi = unsafe {
        refine_x_basis_tile_tol::<4, 32, 0>(
            &ws_hi, &basis_hi, &bt_hi, &x_hi, &bp32, &bn32, p_hi, p_hi, 1.0, 1e-12,
        )
    }
    .expect("25D identity refinement should succeed");
    for j in 0..p_hi {
        assert!((ok_hi[j] - 1.0).abs() <= 1e-12);
    }
    let mut x_hi_nan = x_hi;
    x_hi_nan[24] = f32::NAN;
    assert!(unsafe {
        refine_x_basis_tile_tol::<4, 32, 0>(
            &ws_hi, &basis_hi, &bt_hi, &x_hi_nan, &bp32, &bn32, p_hi, p_hi, 1.0, 1e-12,
        )
    }
    .is_none());
}

#[test]
fn test_minrep_tile_of_8_dual_path_parity_and_hints_p2_to_p32() {
    use crate::kkt::RowKind;
    use crate::minrep::{
        compute_minrep_recenter_batch_unit_ws, AnchorVec, EntryFacetHint, MinrepWorkspace,
    };

    // Deterministic xorshift64 PRNG so test cases are 100% reproducible across runs.
    let mut seed: u64 = 0x51a7_93c2_4b1d_8e0f;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut next_f64 = || -> f64 {
        let u = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    };

    let dims = [2usize, 7, 8, 9, 12, 16, 17, 20, 25, 32];
    let mut ws_fast = MinrepWorkspace::new();
    let mut ws_ref = MinrepWorkspace::new();

    for &p in &dims {
        for &thin_mode in &[false, true] {
            for &rows_are_unit in &[true, false] {
                let mut a_rows: Vec<f64> = Vec::new();
                let mut b_rhs: Vec<f64> = Vec::new();
                let mut kinds: Vec<RowKind> = Vec::new();

                // Center slightly offset from origin inside [-1, 1]^p.
                let mut theta_c = vec![0.0f64; p];
                for j in 0..p {
                    theta_c[j] = if thin_mode {
                        0.05 * ((j as f64) / (p as f64) - 0.5)
                    } else {
                        0.15 * next_f64()
                    };
                }

                // 1) Oblique irredundant & redundant polyhedral constraints.
                let n_tight = (p + 4).min(24);
                let n_extra_red = p + 6;
                let base_r = if thin_mode { 2e-7 } else { 0.35 };

                // Pair of close parallel slabs along axis 0 in thin mode so radial scaling triggers.
                if thin_mode {
                    let mut e0 = vec![0.0; p];
                    e0[0] = 1.0;
                    let s_scale = if rows_are_unit { 1.0 } else { 2.5 };
                    a_rows.extend(e0.iter().map(|&v| v * s_scale));
                    b_rhs.push((theta_c[0] + base_r) * s_scale);
                    kinds.push(RowKind::Inactive(0));

                    a_rows.extend(e0.iter().map(|&v| -v * s_scale));
                    b_rhs.push((-theta_c[0] + base_r) * s_scale);
                    kinds.push(RowKind::Inactive(1));

                    // Coincident copy of Inactive(0) to exercise copy_kinds + dedup.
                    a_rows.extend(e0.iter().map(|&v| v * s_scale));
                    b_rhs.push((theta_c[0] + base_r) * s_scale);
                    kinds.push(RowKind::Dual(0));
                }

                // Active oblique planes at varied distances from theta_c.
                let mut first_oblique_anchor: Option<(RowKind, Vec<f64>)> = None;
                for i in 0..n_tight {
                    let mut v = vec![0.0f64; p];
                    let mut nrm2 = 0.0f64;
                    for j in 0..p {
                        let x = next_f64();
                        v[j] = x;
                        nrm2 += x * x;
                    }
                    let inv = 1.0 / nrm2.sqrt();
                    for x in &mut v {
                        *x *= inv;
                    }
                    let dot_c: f64 = v.iter().zip(&theta_c).map(|(&a, &c)| a * c).sum();
                    let dist = if i == 0 && !thin_mode {
                        // Guaranteed tight closest facet so we can also build an exact EntryFacetHint.
                        0.12
                    } else if thin_mode {
                        base_r * (4.0 + 3.0 * (i as f64) / (n_tight as f64))
                    } else {
                        0.32 + 0.45 * ((i as f64) / (n_tight as f64))
                    };
                    let bi = dot_c + dist;
                    let rk = RowKind::Inactive((i + 10) as u32);
                    if i == 0 && !thin_mode {
                        let anch: Vec<f64> = theta_c
                            .iter()
                            .zip(&v)
                            .map(|(&c, &a)| c + dist * a)
                            .collect();
                        first_oblique_anchor = Some((rk, anch));
                    }
                    let scale = if rows_are_unit {
                        1.0
                    } else {
                        0.5 + ((i % 5) as f64) * 0.7
                    };
                    a_rows.extend(v.iter().map(|&x| x * scale));
                    b_rhs.push(bi * scale);
                    kinds.push(rk);

                    // Add a strictly dominated parallel plane for half of them.
                    if (i & 1) == 0 {
                        let push = if thin_mode { 1e-3 } else { 0.25 };
                        a_rows.extend(v.iter().map(|&x| x * scale));
                        b_rhs.push((bi + push) * scale);
                        kinds.push(RowKind::Dual((i + 50) as u32));
                    }
                }

                // Extra non-negative conic combinations of earlier rows (guaranteed redundant).
                for i in 0..n_extra_red {
                    let mut v = vec![0.0f64; p];
                    let mut nrm2 = 0.0f64;
                    for j in 0..p {
                        let x = next_f64();
                        v[j] = x;
                        nrm2 += x * x;
                    }
                    let inv = 1.0 / nrm2.sqrt();
                    for x in &mut v {
                        *x *= inv;
                    }
                    let l1: f64 = v.iter().map(|x| x.abs()).sum();
                    // Strictly outside [-1, 1]^p box so guaranteed redundant via box screening.
                    let bi = l1 + 0.15 + 0.05 * ((i % 3) as f64);
                    a_rows.extend_from_slice(&v);
                    b_rhs.push(bi);
                    kinds.push(RowKind::Dual((i + 200) as u32));
                }

                // 2) Full canonical unit box [-1, 1]^p appended at the tail (exercises exact_unit_tail).
                for d in 0..p {
                    for sgn in [1i8, -1i8] {
                        let mut row = vec![0.0f64; p];
                        row[d] = sgn as f64;
                        a_rows.extend_from_slice(&row);
                        b_rhs.push(1.0);
                        kinds.push(RowKind::DomainBox(d as u16, sgn));
                    }
                }

                let q = b_rhs.len();
                let r_c = if thin_mode { 0.5 * base_r } else { 0.05 };

                // Attach EntryFacetHint (including p > 8) on the fast path.
                ws_fast.entry_facet_hints.clear();
                ws_ref.entry_facet_hints.clear();
                if let Some((rk, ref anch)) = first_oblique_anchor {
                    let hint = EntryFacetHint {
                        kind: rk,
                        anchor: AnchorVec::from_slice(anch),
                        exact_1bit_flip: false,
                    };
                    ws_fast.entry_facet_hints.push(hint.clone());
                    ws_ref.entry_facet_hints.push(hint);
                }

                let imp_fast = compute_minrep_recenter_batch_unit_ws(
                    &mut ws_fast,
                    &a_rows,
                    &b_rhs,
                    &kinds,
                    q,
                    p,
                    &theta_c,
                    r_c,
                    false,
                    thin_mode,
                    rows_are_unit,
                    None,
                    None,
                    None,
                    None,
                );
                let res_fast = ws_fast.batch.to_minrep_result();

                let imp_ref = compute_minrep_recenter_batch_unit_ws(
                    &mut ws_ref,
                    &a_rows,
                    &b_rhs,
                    &kinds,
                    q,
                    p,
                    &theta_c,
                    r_c,
                    true,
                    thin_mode,
                    rows_are_unit,
                    None,
                    None,
                    None,
                    None,
                );
                let res_ref = ws_ref.batch.to_minrep_result();

                let mut fast_rows: Vec<usize> =
                    res_fast.facets.iter().map(|f| f.orig_row).collect();
                let mut ref_rows: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
                fast_rows.sort_unstable();
                ref_rows.sort_unstable();
                assert_eq!(
                    fast_rows, ref_rows,
                    "AVX2 Tile-of-8 vs scalar f64 facet mismatch for p={p}, thin={thin_mode}, unit={rows_are_unit}"
                );

                // Verify every kept facet has matching copy_kinds & touches_domain_boundary and valid strict witness.
                for (ff, fr) in res_fast.facets.iter().zip(res_ref.facets.iter()) {
                    assert_eq!(ff.orig_row, fr.orig_row);
                    assert_eq!(ff.touches_domain_boundary, fr.touches_domain_boundary);
                    assert_eq!(ff.copy_kinds.len(), fr.copy_kinds.len());
                    if let Some(ref w) = ff.witness {
                        assert_eq!(w.len(), p);
                        let dot_self: f64 = ff.normal.iter().zip(w).map(|(&a, &x)| a * x).sum();
                        assert!(
                            dot_self > ff.rhs,
                            "witness must strictly violate own facet (p={p}, dot={dot_self}, rhs={})",
                            ff.rhs
                        );
                        for other in &res_fast.facets {
                            if other.orig_row == ff.orig_row {
                                continue;
                            }
                            let dot_o: f64 = other.normal.iter().zip(w).map(|(&a, &x)| a * x).sum();
                            assert!(
                                dot_o < other.rhs + 1e-12,
                                "witness violated other facet (p={p}, dot={dot_o}, rhs={})",
                                other.rhs
                            );
                        }
                    }
                }
                if let Some((ref c_f, r_f)) = imp_fast {
                    assert_eq!(c_f.len(), p);
                    assert!(r_f > 0.0 && r_f.is_finite());
                }
                if let Some((ref c_r, r_r)) = imp_ref {
                    assert_eq!(c_r.len(), p);
                    assert!(r_r > 0.0 && r_r.is_finite());
                }
            }
        }
    }
}

#[test]
fn test_minrep_tile_of_8_high_dim_stress_kbox_many_kept_and_p33_fallback() {
    use crate::kkt::RowKind;
    use crate::minrep::{
        compute_minrep_recenter_batch_unit_ws, AnchorVec, EntryFacetHint, MinrepWorkspace,
    };
    use crate::presolve::TightParamBox;

    let mut ws_fast = MinrepWorkspace::new();
    let mut ws_ref = MinrepWorkspace::new();

    // 1) Pure 32D unit box + k_box pruning side 63 (verifies bit 63 u64 masks & AXIS_HASH_BUCKETS[63])
    //    plus >= 40 active polyhedral cuts at p=12 and p=25 (verifies nb >= 5 streaming paths,
    //    cone_scan_batch_avx2 dense streaming, cone_scan_dom_box_avx2, and exact_1bit_flip hints).
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let u = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    };

    for &p in &[12usize, 20, 32] {
        let mut a_rows: Vec<f64> = Vec::new();
        let mut b_rhs: Vec<f64> = Vec::new();
        let mut kinds: Vec<RowKind> = Vec::new();
        let theta_c = vec![0.0f64; p];

        // 48 tangent planes to sphere of radius 0.85 -> all ~48 are irredundant (forces nb >= 5!).
        let n_sphere = 48usize;
        let mut first_hint_vec = Vec::new();
        for i in 0..n_sphere {
            let mut v = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                let x = next_f64();
                v[j] = x;
                n2 += x * x;
            }
            let inv = 1.0 / n2.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            let r_i = if i == 0 { 0.80 } else { 0.85 };
            if i == 0 {
                first_hint_vec = v.iter().map(|&x| x * r_i).collect();
            }
            a_rows.extend_from_slice(&v);
            b_rhs.push(r_i);
            kinds.push(RowKind::Inactive(i as u32));
        }
        // Plus 40 strictly redundant planes at radius 1.4.
        for i in 0..40usize {
            let mut v = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                let x = next_f64();
                v[j] = x;
                n2 += x * x;
            }
            let inv = 1.0 / n2.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            a_rows.extend_from_slice(&v);
            b_rhs.push(1.4);
            kinds.push(RowKind::Dual((100 + i) as u32));
        }
        // Append canonical unit box at tail.
        for d in 0..p {
            for sgn in [1i8, -1i8] {
                let mut row = vec![0.0f64; p];
                row[d] = sgn as f64;
                a_rows.extend_from_slice(&row);
                b_rhs.push(1.0);
                kinds.push(RowKind::DomainBox(d as u16, sgn));
            }
        }
        let q = b_rhs.len();

        // TightParamBox supports p <= 32; exercise it at p=12 with `[f64; 32]`/`[bool; 64]` and full 64-bit masks at p=32.
        if p <= 16 {
            let mut far_box = [false; 64];
            far_box[2 * p - 1] = true;
            let mut lb = [-1.0f64; 32];
            lb[p - 1] = -0.95;
            let ub = [1.0f64; 32];
            let kb = TightParamBox {
                p,
                lb,
                ub,
                far_box,
                any_tight: true,
            };
            ws_fast.k_box = Some(kb);
            ws_ref.k_box = Some(kb);
        } else {
            ws_fast.k_box = None;
            ws_ref.k_box = None;
        }

        let hint = EntryFacetHint {
            kind: RowKind::Inactive(0),
            anchor: AnchorVec::from_slice(&first_hint_vec),
            exact_1bit_flip: true,
        };
        ws_fast.entry_facet_hints.clear();
        ws_fast.entry_facet_hints.push(hint.clone());
        ws_ref.entry_facet_hints.clear();
        ws_ref.entry_facet_hints.push(hint);

        let _ = compute_minrep_recenter_batch_unit_ws(
            &mut ws_fast,
            &a_rows,
            &b_rhs,
            &kinds,
            q,
            p,
            &theta_c,
            0.2,
            false,
            false,
            true,
            None,
            None,
            None,
            None,
        );
        let mut fast_rows: Vec<usize> = ws_fast.batch.orig_rows.clone();
        fast_rows.sort_unstable();

        let _ = compute_minrep_recenter_batch_unit_ws(
            &mut ws_ref,
            &a_rows,
            &b_rhs,
            &kinds,
            q,
            p,
            &theta_c,
            0.2,
            true,
            false,
            true,
            None,
            None,
            None,
            None,
        );
        let mut ref_rows: Vec<usize> = ws_ref.batch.orig_rows.clone();
        ref_rows.sort_unstable();

        assert!(
            fast_rows.len() >= 40,
            "expected >= 40 kept facets to exercise nb >= 5 path (p={p}, got {})",
            fast_rows.len()
        );
        assert_eq!(
            fast_rows, ref_rows,
            "many-kept + k_box + exact_1bit_flip parity failed at p={p}"
        );
    }

    // 2) Verify p = 33 cleanly falls back to scalar f64 Clarkson without panicking.
    ws_fast.k_box = None;
    let p33 = 33usize;
    let mut a33 = Vec::with_capacity(2 * p33 * p33);
    let mut b33 = Vec::with_capacity(2 * p33);
    let mut k33 = Vec::with_capacity(2 * p33);
    for d in 0..p33 {
        for sgn in [1i8, -1i8] {
            let mut row = vec![0.0f64; p33];
            row[d] = sgn as f64;
            a33.extend_from_slice(&row);
            b33.push(1.0);
            k33.push(RowKind::DomainBox(d as u16, sgn));
        }
    }
    let th33 = vec![0.0f64; p33];
    let _ = compute_minrep_recenter_batch_unit_ws(
        &mut ws_fast,
        &a33,
        &b33,
        &k33,
        2 * p33,
        p33,
        &th33,
        0.5,
        false,
        false,
        true,
        None,
        None,
        None,
        None,
    );
    assert_eq!(ws_fast.batch.n_facets, 2 * p33);
}

#[test]
fn test_minrep_dedup_nan_not_swallowed_by_vmaxpd() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_recenter_batch_unit_ws, MinrepWorkspace};

    let mut ws_fast = MinrepWorkspace::new();
    let mut ws_ref = MinrepWorkspace::new();

    // Test p = 3, 4 (T=1) and p = 6 (T=1 hi-lane) and p = 10 (T=2 tiled).
    for &p in &[3usize, 4, 6, 10] {
        let theta_c = vec![0.0f64; p];
        let mut a_rows: Vec<f64> = Vec::new();
        let mut b_rhs: Vec<f64> = Vec::new();
        let mut kinds: Vec<RowKind> = Vec::new();

        // Row 0: NaN in coord 1 BEFORE finite 1.0 in coord 2 (in 4-wide SIMD batch).
        // Non-finite inputs must propagate fail-closed and never emit this row.
        let mut nan_row1 = vec![0.0f64; p];
        nan_row1[1] = f64::NAN;
        nan_row1[2] = 1.0;
        a_rows.extend_from_slice(&nan_row1);
        b_rhs.push(0.5);
        kinds.push(RowKind::Inactive(0));

        // Row 1: NaN in coord 0 BEFORE finite 1.0 in coord 2 (in 4-wide SIMD batch).
        let mut nan_row2 = vec![0.0f64; p];
        nan_row2[0] = f64::NAN;
        nan_row2[2] = 1.0;
        a_rows.extend_from_slice(&nan_row2);
        b_rhs.push(0.4);
        kinds.push(RowKind::Inactive(1));

        // Row 2: Valid row collinear with the finite part of nan_row1/nan_row2 (`e_2 <= 0.6`).
        let mut valid_e2 = vec![0.0f64; p];
        valid_e2[2] = 1.0;
        a_rows.extend_from_slice(&valid_e2);
        b_rhs.push(0.6);
        kinds.push(RowKind::Inactive(2));

        // Row 3: +Inf in coord 1 BEFORE finite 1.0 in coord 2 (in 4-wide SIMD batch).
        let mut inf_row = vec![0.0f64; p];
        inf_row[1] = f64::INFINITY;
        inf_row[2] = 1.0;
        a_rows.extend_from_slice(&inf_row);
        b_rhs.push(0.5);
        kinds.push(RowKind::Inactive(3));

        // Row 4: Valid diagonal cut (`(e_0 + e_1)/sqrt(2) <= 0.7`).
        let mut diag = vec![0.0f64; p];
        diag[0] = core::f64::consts::FRAC_1_SQRT_2;
        diag[1] = core::f64::consts::FRAC_1_SQRT_2;
        a_rows.extend_from_slice(&diag);
        b_rhs.push(0.7);
        kinds.push(RowKind::Inactive(4));

        // Canonical unit box placed BEFORE the trailing NaN row so `exact_unit_tail == false`
        // AND the trailing NaN row lands in the scalar tail (`i >= safe_rows`, `row_off + need > total_a`).
        for d in 0..p {
            for sgn in [1i8, -1i8] {
                let mut row = vec![0.0f64; p];
                row[d] = sgn as f64;
                a_rows.extend_from_slice(&row);
                b_rhs.push(1.0);
                kinds.push(RowKind::DomainBox(d as u16, sgn));
            }
        }

        // Trailing NaN row in the scalar tail (coord 0 = NaN, coord p-1 = 1.0).
        let mut tail_nan = vec![0.0f64; p];
        tail_nan[0] = f64::NAN;
        tail_nan[p - 1] = 1.0;
        a_rows.extend_from_slice(&tail_nan);
        b_rhs.push(0.45);
        kinds.push(RowKind::Inactive(99));

        let q = b_rhs.len();
        for &rows_are_unit in &[true, false] {
            let _ = compute_minrep_recenter_batch_unit_ws(
                &mut ws_fast,
                &a_rows,
                &b_rhs,
                &kinds,
                q,
                p,
                &theta_c,
                0.2,
                false,
                false,
                rows_are_unit,
                None,
                None,
                None,
                None,
            );
            let res_fast = ws_fast.batch.to_minrep_result();

            let _ = compute_minrep_recenter_batch_unit_ws(
                &mut ws_ref,
                &a_rows,
                &b_rhs,
                &kinds,
                q,
                p,
                &theta_c,
                0.2,
                true,
                false,
                rows_are_unit,
                None,
                None,
                None,
                None,
            );
            let res_ref = ws_ref.batch.to_minrep_result();

            let mut fast_rows: Vec<usize> = res_fast.facets.iter().map(|f| f.orig_row).collect();
            let mut ref_rows: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
            fast_rows.sort_unstable();
            ref_rows.sort_unstable();
            assert_eq!(
                fast_rows, ref_rows,
                "NaN/Inf dedup parity failed at p={p}, rows_are_unit={rows_are_unit}"
            );
            // None of the NaN/Inf rows (0, 1, 3, q-1) may survive, and valid rows (2, 4) MUST survive.
            for &bad in &[0usize, 1, 3, q - 1] {
                assert!(
                    !fast_rows.contains(&bad),
                    "non-finite row {bad} leaked into facets at p={p}, unit={rows_are_unit}"
                );
            }
            assert!(
                fast_rows.contains(&2) && fast_rows.contains(&4),
                "valid rows 2 and 4 must survive alongside NaN rows at p={p}, unit={rows_are_unit}"
            );
            for f in &res_fast.facets {
                assert!(f.rhs.is_finite());
                assert!(f.normal.iter().all(|x| x.is_finite()));
            }
        }
    }
}

#[test]
fn test_minrep_partial_tile_dims_cached_lu_cone_stage_and_fail_closed() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_recenter_batch_unit_ws, MinrepWorkspace};

    let mut ws_fast = MinrepWorkspace::new();
    let mut ws_ref = MinrepWorkspace::new();

    // Deterministic PRNG for partial-tile dimensions where `4 * nq < CAP` or `p % 4 != 0`:
    // p = 3, 5, 7 (T=1), 10 (T=2, 4*nq=12 < 16), 18 (T=3, 4*nq=20 < 24), 26 (T=4, 4*nq=28 < 32).
    let mut seed: u64 = 0xd1b5_4a32_d192_ed03;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let u = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    };

    for &p in &[3usize, 5, 7, 10, 18, 26] {
        let mut a_rows: Vec<f64> = Vec::new();
        let mut b_rhs: Vec<f64> = Vec::new();
        let mut kinds: Vec<RowKind> = Vec::new();
        let theta_c = vec![0.0f64; p];

        // 16 tight irredundant facets (radius 0.72) to force LU basis refreshes & cone scans.
        for i in 0..16usize {
            let mut v = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for x in &mut v {
                let r = next_f64();
                *x = r;
                n2 += r * r;
            }
            let inv = 1.0 / n2.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            a_rows.extend_from_slice(&v);
            b_rhs.push(0.72);
            kinds.push(RowKind::Inactive(i as u32));
        }

        // 24 redundant rows formed as positive conic combinations of active rows + positive slack
        // so `ConeStageBuf` (`push_block_t1`, `push_block_staged_cols`, `classify_sparse`) and
        // `CachedBasisLu` (`solve_basis_lu_tile`, `certify_from_b_inv_tile`) are heavily exercised.
        for i in 0..24usize {
            let r0 = i % 16;
            let r1 = (i * 3 + 1) % 16;
            let r2 = (i * 5 + 2) % 16;
            let mut v = vec![0.0f64; p];
            let mut n2 = 0.0f64;
            for j in 0..p {
                let val =
                    0.5 * a_rows[r0 * p + j] + 0.3 * a_rows[r1 * p + j] + 0.2 * a_rows[r2 * p + j];
                v[j] = val;
                n2 += val * val;
            }
            let norm = n2.sqrt();
            if norm > 1e-6 {
                for x in &mut v {
                    *x /= norm;
                }
                let rhs = (0.5 * 0.72 + 0.3 * 0.72 + 0.2 * 0.72) / norm + 0.02;
                a_rows.extend_from_slice(&v);
                b_rhs.push(rhs);
                kinds.push(RowKind::Dual((100 + i) as u32));
            }
        }

        // Canonical unit box tail.
        for d in 0..p {
            for sgn in [1i8, -1i8] {
                let mut row = vec![0.0f64; p];
                row[d] = sgn as f64;
                a_rows.extend_from_slice(&row);
                b_rhs.push(1.0);
                kinds.push(RowKind::DomainBox(d as u16, sgn));
            }
        }

        let q = b_rhs.len();
        let _ = compute_minrep_recenter_batch_unit_ws(
            &mut ws_fast,
            &a_rows,
            &b_rhs,
            &kinds,
            q,
            p,
            &theta_c,
            0.2,
            false,
            false,
            true,
            None,
            None,
            None,
            None,
        );
        let res_fast = ws_fast.batch.to_minrep_result();

        let _ = compute_minrep_recenter_batch_unit_ws(
            &mut ws_ref,
            &a_rows,
            &b_rhs,
            &kinds,
            q,
            p,
            &theta_c,
            0.2,
            true,
            false,
            true,
            None,
            None,
            None,
            None,
        );
        let res_ref = ws_ref.batch.to_minrep_result();

        let mut fast_rows: Vec<usize> = res_fast.facets.iter().map(|f| f.orig_row).collect();
        let mut ref_rows: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
        fast_rows.sort_unstable();
        ref_rows.sort_unstable();
        assert_eq!(
            fast_rows, ref_rows,
            "partial-tile CachedBasisLu/ConeStageBuf parity failed at p={p}"
        );
        for f in &res_fast.facets {
            if let Some(ref w) = f.witness {
                let dot_self: f64 = f.normal.iter().zip(w).map(|(&a, &x)| a * x).sum();
                assert!(dot_self > f.rhs, "witness must violate own facet at p={p}");
                for o in &res_fast.facets {
                    if o.orig_row != f.orig_row {
                        let dot_o: f64 = o.normal.iter().zip(w).map(|(&a, &x)| a * x).sum();
                        assert!(
                            dot_o < o.rhs + 1e-12,
                            "witness violated other facet at p={p}"
                        );
                    }
                }
            }
        }
    }

    // Direct fail-closed check on `ray_shoot_soa_f64_avx2` for NaN direction and NaN active row.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("popcnt")
    {
        use crate::minrep_avx2::ray_shoot_soa_f64_avx2;

        let hs = &mut ws_fast.hs64;
        hs.q = 4;
        hs.q_pad = 4;
        hs.p = 4;
        hs.a_cols.clear();
        hs.a_cols.extend_from_slice(&[
            1.0, 0.0, -1.0, 0.0, // col 0
            0.0, 1.0, 0.0, -1.0, // col 1
            0.0, 0.0, 0.0, 0.0, // col 2
            0.0, 0.0, 0.0, 0.0, // col 3
        ]);
        hs.b.clear();
        hs.b.extend_from_slice(&[1.0; 4]);
        hs.active_mask.clear();
        hs.active_mask.extend_from_slice(&[1u8; 4]);
        let inv_s = vec![1.0f64; 4];
        let skip = vec![0u8; 4];

        // NaN direction -> strictly fail-closed (None, +Inf, +Inf).
        let dir_nan = [1.0, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (h1, t1, _) =
            unsafe { ray_shoot_soa_f64_avx2::<1, 8, 4>(hs, &inv_s, &dir_nan, &skip, 4) };
        assert!(h1.is_none() && t1.is_infinite());

        // Valid direction with NaN in an active row -> strictly fail-closed (None, +Inf, +Inf).
        hs.a_cols[1] = f64::NAN;
        let dir_ok = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (h2, t2, _) =
            unsafe { ray_shoot_soa_f64_avx2::<1, 8, 4>(hs, &inv_s, &dir_ok, &skip, 4) };
        assert!(h2.is_none() && t2.is_infinite());

        // Inactive row containing NaN (active_mask == 0) must NOT poison valid active rows.
        hs.active_mask[1] = 0;
        let (h3, t3, _) =
            unsafe { ray_shoot_soa_f64_avx2::<1, 8, 4>(hs, &inv_s, &dir_ok, &skip, 4) };
        assert_eq!(h3, Some(0));
        assert!(t3.is_finite() && (t3 - 1.0).abs() < 1e-12);
    }
}

#[test]
fn test_compact_licq_shared_mt_stress_and_eviction_publish() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_mgs_qr::{
        is_licq_circuit_superset, record_licq_circuit_indices, CompactCircuit, LicqCircuitEntry,
        SharedLicqCircuits, LICQ_CIRCUIT_CAP, MAX_COMPACT_LICQ_M, MAX_LICQ_CIRCUIT_BITS,
    };
    use empqp_core::problem::NormalizedProblem;
    use std::collections::HashSet;
    use std::sync::Arc;

    // 1. Verify `publish_local_licq` broadcasts newly inserted entries even when eviction replaces a middle slot (both `m <= 64` and `m > 64`).
    //    Fill local cache to `LICQ_CIRCUIT_CAP` (128) with a 4-bit circuit placed in the middle (slot 10)
    //    and an older 3-bit circuit at `.last()` (slot 127). Recording a new 3-bit circuit evicts slot 10,
    //    NOT `.last()`, and `publish_local_licq(entry)` MUST broadcast the newly inserted circuit!
    for &m_ev in &[64usize, 200usize] {
        let raw = make_raw(
            2,
            m_ev,
            1,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0; 2],
            vec![0.0; 2],
            (0..m_ev)
                .flat_map(|i| {
                    let ang = 0.01 * (i as f64 + 1.0);
                    [ang.cos(), ang.sin()]
                })
                .collect(),
            vec![1.0; m_ev],
            vec![0.0; m_ev],
            vec![-1.0],
            vec![1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("valid eviction test QP");
        let mut ws1 = KktWorkspace::new(&prob);
        ws1.cache.licq_circuits64.clear();
        ws1.cache.licq_circuits_compact.clear();

        // Fill 128 distinct antichain circuits: slot 10 is 4-bit, all other 127 slots are 3-bit.
        let mut triples: Vec<[usize; 3]> = Vec::new();
        'outer: for a in 0..16usize {
            for b in (a + 1)..16usize {
                for c in (b + 1)..16usize {
                    triples.push([a, b, c]);
                    if triples.len() >= LICQ_CIRCUIT_CAP + 4 {
                        break 'outer;
                    }
                }
            }
        }
        for i in 0..LICQ_CIRCUIT_CAP {
            if i == 10 {
                // 4-bit circuit using disjoint high indices `[20, 21, 22, 23]` so it isn't subsumed.
                let e = record_licq_circuit_indices(
                    &mut ws1.cache.licq_circuits64,
                    &mut ws1.cache.licq_circuits_compact,
                    m_ev,
                    &[20, 21, 22, 23],
                );
                assert!(e.is_some());
            } else {
                let t = triples[i];
                let e = record_licq_circuit_indices(
                    &mut ws1.cache.licq_circuits64,
                    &mut ws1.cache.licq_circuits_compact,
                    m_ev,
                    &t,
                );
                assert!(e.is_some());
            }
        }
        let shared = Arc::new(SharedLicqCircuits::from_seed(
            m_ev,
            &ws1.cache.licq_circuits64,
            &ws1.cache.licq_circuits_compact,
        ));
        let init_len = shared.len_hint();
        assert_eq!(init_len, LICQ_CIRCUIT_CAP);
        ws1.attach_shared_licq(Arc::clone(&shared), init_len);

        let mut ws2 = ws1.clone_for_worker();

        // New 3-bit circuit on disjoint indices `[30, 31, 32]` (or Bloom-colliding `[30, 94, 158]`)
        // evicts middle 4-bit slot 10 (NOT `.last()`!).
        let new_circ = if m_ev <= 64 {
            [30usize, 31, 32]
        } else {
            [30usize, 94, 158]
        };
        let recorded = record_licq_circuit_indices(
            &mut ws1.cache.licq_circuits64,
            &mut ws1.cache.licq_circuits_compact,
            m_ev,
            &new_circ,
        );
        assert!(
            recorded.is_some(),
            "new 3-bit circuit must evict 4-bit middle slot at m={m_ev}"
        );
        if m_ev <= 64 {
            let expected_mask =
                (1u64 << new_circ[0]) | (1u64 << new_circ[1]) | (1u64 << new_circ[2]);
            assert_eq!(recorded, Some(LicqCircuitEntry::Bits64(expected_mask)));
            assert_ne!(
                ws1.cache.licq_circuits64.last().copied(),
                Some(expected_mask)
            );
        } else {
            let expected_cc = CompactCircuit::from_indices(m_ev, &new_circ).unwrap();
            assert_eq!(recorded, Some(LicqCircuitEntry::Compact(expected_cc)));
            assert_ne!(
                ws1.cache.licq_circuits_compact.last().copied(),
                Some(expected_cc)
            );
        }

        // Duplicate insertion must return None.
        assert_eq!(
            record_licq_circuit_indices(
                &mut ws1.cache.licq_circuits64,
                &mut ws1.cache.licq_circuits_compact,
                m_ev,
                &new_circ,
            ),
            None
        );

        ws1.publish_local_licq(recorded);
        ws2.sync_from_shared_licq();

        let sup_key =
            ActiveSetKey::from_indices(m_ev, &[new_circ[0], new_circ[1], new_circ[2], 45]);
        assert!(
            is_licq_circuit_superset(
                &ws2.cache.licq_circuits64,
                &ws2.cache.licq_circuits_compact,
                &sup_key
            ),
            "worker 2 must receive middle-evicted circuit at m={m_ev}"
        );
        if m_ev > 64 {
            // Bloom-collision negative check: indices `[30, 94, 158]` share bit 30 mod 64,
            // so `[30, 94, 45]` has the exact same folded Bloom bit 30, yet is NOT a superset!
            let false_hit_key = ActiveSetKey::from_indices(m_ev, &[30, 94, 45]);
            assert!(
                !is_licq_circuit_superset(
                    &ws2.cache.licq_circuits64,
                    &ws2.cache.licq_circuits_compact,
                    &false_hit_key,
                ),
                "Bloom collision must never cause false pruning"
            );
        }
    }

    // 2. Boundary checks for `MAX_COMPACT_LICQ_M` (`65_534`).
    let mut c64 = Vec::new();
    let mut ccomp = Vec::new();
    assert!(record_licq_circuit_indices(
        &mut c64,
        &mut ccomp,
        MAX_COMPACT_LICQ_M,
        &[0, 64, 65_533],
    )
    .is_some());
    assert!(
        record_licq_circuit_indices(&mut c64, &mut ccomp, MAX_COMPACT_LICQ_M + 1, &[0, 1],)
            .is_none()
    );

    // 3. Multithreaded lock-free `SharedLicqCircuits::Compact` concurrent stress test at `m = 200` & `m = 1350`.
    for &m_mt in &[200usize, 1350usize] {
        let shared = Arc::new(SharedLicqCircuits::from_seed(m_mt, &[], &[]));
        let n_workers = 4usize;
        let per_worker = 24usize;
        let mut expected_set: HashSet<[u16; MAX_LICQ_CIRCUIT_BITS]> = HashSet::new();
        let mut worker_inputs: Vec<Vec<CompactCircuit>> = Vec::with_capacity(n_workers);
        for tid in 0..n_workers {
            let mut batch = Vec::with_capacity(per_worker);
            for j in 0..per_worker {
                let anchor = tid * per_worker + j;
                let i0 = anchor;
                let i1 = (anchor + 64) % m_mt;
                let i2 = (m_mt - 1 - anchor) % m_mt;
                let i3 = (m_mt / 2 + anchor) % m_mt;
                let mut raw_idx = [i0, i1, i2, i3];
                raw_idx.sort_unstable();
                let mut uniq = Vec::with_capacity(4);
                for &x in &raw_idx {
                    let mut v = x;
                    while uniq.contains(&v) {
                        v = (v + 1) % m_mt;
                    }
                    uniq.push(v);
                }
                let cc = CompactCircuit::from_indices(m_mt, &uniq).expect("valid MT circuit");
                expected_set.insert(cc.idx);
                batch.push(cc);
            }
            worker_inputs.push(batch);
        }

        let expected_arc = Arc::new(expected_set);
        let all_synced: Vec<Vec<CompactCircuit>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for batch in worker_inputs {
                let sh = Arc::clone(&shared);
                let exp = Arc::clone(&expected_arc);
                handles.push(scope.spawn(move || {
                    let mut local64 = Vec::new();
                    let mut local_comp = Vec::new();
                    let mut synced = 0usize;
                    for cc in batch {
                        sh.publish(LicqCircuitEntry::Compact(cc));
                        sh.sync_into(&mut synced, &mut local64, &mut local_comp);
                        for cur in &local_comp {
                            assert!(
                                cur.is_valid_for(m_mt),
                                "torn/invalid CompactCircuit detected at m={m_mt}: {cur:?}"
                            );
                            assert!(
                                exp.contains(&cur.idx),
                                "corrupted circuit indices at m={m_mt}: {:?}",
                                cur.idx
                            );
                        }
                    }
                    (local_comp, synced)
                }));
            }
            let joined: Vec<(Vec<CompactCircuit>, usize)> = handles
                .into_iter()
                .map(|h| h.join().expect("worker join"))
                .collect();
            joined
                .into_iter()
                .map(|(mut local_comp, mut synced)| {
                    let mut local64 = Vec::new();
                    shared.sync_into(&mut synced, &mut local64, &mut local_comp);
                    assert_eq!(
                        synced,
                        shared.len_hint(),
                        "sync_into must drain all committed slots without skipping at m={m_mt}"
                    );
                    local_comp
                })
                .collect()
        });

        assert_eq!(
            shared.len_hint(),
            expected_arc.len(),
            "all unique circuits must be published at m={m_mt}"
        );
        for (wid, local_comp) in all_synced.iter().enumerate() {
            assert_eq!(
                local_comp.len(),
                expected_arc.len(),
                "worker {wid} missed circuits at m={m_mt}"
            );
            for cc in local_comp {
                assert!(expected_arc.contains(&cc.idx));
                let indices: Vec<usize> = cc.idx[..cc.len as usize]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                let sup_key = ActiveSetKey::from_indices(m_mt, &indices);
                assert!(is_licq_circuit_superset(&[], local_comp, &sup_key));
            }
        }
    }
}

#[test]
fn test_large_dual_drop_screen_and_ratio_prune_soundness_and_nan_fail_closed() {
    use crate::kkt::KktWorkspace;
    use crate::kkt::RowKind;
    use crate::kkt_rank1::{prepare_dual_drop_screen, refresh_parent_cache_from_key, DualDropVec};
    use crate::minrep::{FacetBatch, MinimalFacet};
    use empqp_core::cpu::fmadd;
    use empqp_core::problem::NormalizedProblem;

    // Part A: `DualDropScreen` for `n_red = 80 > 64, k = 70 > 64`.
    let n = 80usize;
    let k_act = 70usize;
    let m = 82usize;
    let p = 4usize;
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 2.0;
    }
    let mut a = vec![0.0f64; m * n];
    for r in 0..k_act {
        a[r * n + r] = 1.0;
    }
    a[70 * n] = 0.6;
    a[70 * n + 75] = 0.8;
    a[71 * n] = -0.6;
    a[71 * n + 76] = 0.8;
    for r in 72..m {
        a[r * n + (r - 2)] = 1.0;
    }
    let raw_dd = make_raw(
        n,
        m,
        p,
        h,
        vec![0.0; n],
        vec![0.0; n * p],
        a,
        vec![0.5; m],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );
    let prob_dd = NormalizedProblem::from_raw(&raw_dd).expect("valid 80D QP");
    let mut ws_dd = KktWorkspace::new(&prob_dd);
    let act_70: Vec<usize> = (0..k_act).collect();
    let key_70 = ActiveSetKey::from_indices(prob_dd.m_ineq, &act_70);
    refresh_parent_cache_from_key(&prob_dd, &key_70, &mut ws_dd);
    assert!(ws_dd.parent_cache.valid);

    let scr = prepare_dual_drop_screen(&prob_dd, &ws_dd, &key_70, 0)
        .expect("prepare_dual_drop_screen must succeed at n_red=80, k=70");
    assert!(matches!(scr.v_w, DualDropVec::Heap(ref v) if v.len() == n));

    let v_w = scr.v_w.as_slice(n);
    let mut u_70 = 0.0f64;
    let mut u_71 = 0.0f64;
    for col in 0..n {
        u_70 = fmadd(ws_dd.pre.a_u_unit[70 * n + col], v_w[col], u_70);
        u_71 = fmadd(ws_dd.pre.a_u_unit[71 * n + col], v_w[col], u_71);
    }
    assert!((u_70 - 0.6).abs() < 1e-12, "expected u_70=0.6, got {u_70}");
    assert!((u_71 + 0.6).abs() < 1e-12, "expected u_71=-0.6, got {u_71}");

    // Zero false pruning vs exact scalar formula `s_u(u_B) = s_u_out - tilde_lam_d_out * delta_d * u_k`.
    assert!(!scr.cert_infeas(-1e-2, u_71, 5e-3, 1e-10));
    assert!(scr.cert_infeas(-1e-2, u_70, 5e-3, 1e-10));

    // Strict `NaN`/`Inf`/overflow fail-closed on `cert_infeas`:
    assert!(!scr.cert_infeas(f64::NAN, u_70, 1.0, 1e-10));
    assert!(!scr.cert_infeas(-1e-2, f64::NAN, 1.0, 1e-10));
    assert!(!scr.cert_infeas(-1e-2, u_70, f64::NAN, 1e-10));
    assert!(!scr.cert_infeas(-1e-2, u_70, 1.0, f64::NAN));
    assert!(!scr.cert_infeas(-1e-2, u_70, 1.0, -1e-6));
    assert!(!scr.cert_infeas(f64::NEG_INFINITY, u_70, 1.0, 1e-10));
    assert!(!scr.cert_infeas(-1e308, 1e308, 1.0, 1e-10));
    assert!(!scr.cert_infeas(0.0, f64::INFINITY, 1.0, 1e-10));

    // Strict `NaN`/`Inf` fail-closed on `prepare_dual_drop_screen` workspace inputs:
    let mut ws_bad = ws_dd.clone_for_worker();
    refresh_parent_cache_from_key(&prob_dd, &key_70, &mut ws_bad);
    std::sync::Arc::make_mut(&mut ws_bad.pre).w_input_scale[0] = f64::NAN;
    assert!(prepare_dual_drop_screen(&prob_dd, &ws_bad, &key_70, 0).is_none());

    std::sync::Arc::make_mut(&mut ws_bad.pre).w_input_scale[0] = ws_dd.pre.w_input_scale[0];
    ws_bad.parent_cache.g_lam_tilde[3] = f64::NAN;
    assert!(prepare_dual_drop_screen(&prob_dd, &ws_bad, &key_70, 0).is_none());

    ws_bad.parent_cache.g_lam_tilde[3] = ws_dd.parent_cache.g_lam_tilde[3];
    ws_bad.parent_cache.f_lam_tilde[5] = f64::INFINITY;
    assert!(prepare_dual_drop_screen(&prob_dd, &ws_bad, &key_70, 0).is_none());

    ws_bad.parent_cache.f_lam_tilde[5] = ws_dd.parent_cache.f_lam_tilde[5];
    ws_bad.parent_cache.inv_r_fro2 = f64::NAN;
    assert!(prepare_dual_drop_screen(&prob_dd, &ws_bad, &key_70, 0).is_none());

    // Part B: `prune_dominated_drops_by_ratio` for `k = 40 > 32, drops = 38 > 32, p = 20 > 16`.
    let n_r = 42usize;
    let k_r = 40usize;
    let m_r = 42usize;
    let p_r = 20usize;
    let mut h_r = vec![0.0f64; n_r * n_r];
    for i in 0..n_r {
        h_r[i * n_r + i] = 1.0;
    }
    let mut a_r = vec![0.0f64; m_r * n_r];
    for r in 0..k_r {
        a_r[r * n_r + r] = 1.0;
    }
    let inv_sk = 1.0 / (k_r as f64).sqrt();
    for r in 0..k_r {
        a_r[40 * n_r + r] = inv_sk;
    }
    a_r[41 * n_r + 41] = 1.0;

    let mut b_r = vec![0.5f64; m_r];
    let mut b_th_r = vec![0.0f64; m_r * p_r];
    b_r[0] = -0.10;
    for r in 1..20 {
        b_r[r] = -1.0;
        let d = 1 + ((r - 1) % (p_r - 1));
        b_th_r[r * p_r + d] = -0.05;
    }
    for r in 20..38 {
        b_r[r] = -0.12;
        let d = 1 + (r - 20);
        b_th_r[r * p_r + d] = 0.50;
    }
    let raw_rt = make_raw(
        n_r,
        m_r,
        p_r,
        h_r,
        vec![0.0; n_r],
        vec![0.0; n_r * p_r],
        a_r,
        b_r,
        b_th_r,
        vec![-1.0; p_r],
        vec![1.0; p_r],
    );
    let prob_rt = NormalizedProblem::from_raw(&raw_rt).expect("valid 42D/20P QP");
    let mut ws_rt = KktWorkspace::new(&prob_rt);
    let act_40: Vec<usize> = (0..k_r).collect();
    let key_40 = ActiveSetKey::from_indices(prob_rt.m_ineq, &act_40);
    refresh_parent_cache_from_key(&prob_rt, &key_40, &mut ws_rt);
    assert!(ws_rt.parent_cache.valid);

    let mut min_facets = Vec::new();
    let mut f0_n = vec![0.0f64; p_r];
    f0_n[0] = 1.0;
    min_facets.push(MinimalFacet {
        orig_row: 0,
        kind: RowKind::Inactive(40),
        copy_kinds: Vec::new(),
        touches_domain_boundary: false,
        normal: f0_n.clone(),
        rhs: 0.5,
        witness: None,
    });
    for d in 0..p_r {
        if d > 0 {
            let mut np = vec![0.0f64; p_r];
            np[d] = 1.0;
            min_facets.push(MinimalFacet {
                orig_row: 2 * d,
                kind: RowKind::DomainBox(d as u16, 1),
                copy_kinds: Vec::new(),
                touches_domain_boundary: true,
                normal: np,
                rhs: 1.0,
                witness: None,
            });
        }
        let mut nm = vec![0.0f64; p_r];
        nm[d] = -1.0;
        min_facets.push(MinimalFacet {
            orig_row: 2 * d + 1,
            kind: RowKind::DomainBox(d as u16, -1),
            copy_kinds: Vec::new(),
            touches_domain_boundary: true,
            normal: nm,
            rhs: 1.0,
            witness: None,
        });
    }
    let facets = FacetBatch::from_facets(&min_facets, p_r);
    let theta_c = vec![0.0f64; p_r];
    let mut theta_f = vec![0.0f64; p_r];
    theta_f[0] = 0.5;

    let mut drops: Vec<usize> = (0..38).collect();
    let pruned = test_prune_dominated_drops_by_ratio(
        &prob_rt,
        &ws_rt.pre.a_u_unit,
        &ws_rt.parent_cache,
        &key_40,
        40,
        &mut drops,
        &f0_n,
        0.5,
        &theta_c,
        Some(&theta_f),
        &facets,
        0,
    );
    assert_eq!(
        pruned, 19,
        "must prune exactly the 19 strictly dominated drops 1..20"
    );
    let mut expected_survivors: Vec<usize> = vec![0];
    expected_survivors.extend(20..38);
    assert_eq!(
        drops, expected_survivors,
        "zero false pruning: winner 0 and all 18 competing drops 20..38 must survive"
    );

    for r in 1..20 {
        for &sgn in &[-1.0f64, 1.0f64] {
            let phi_r = (1.0 + 0.05 * sgn) / inv_sk;
            let phi_0 = 0.10 / inv_sk;
            assert!(phi_r > phi_0 + 1e-6);
        }
        let _ = r;
    }

    // Strict `NaN`/`Inf` fail-closed on `prune_dominated_drops_by_ratio`:
    let orig_drops: Vec<usize> = (0..38).collect();
    let mut drops_nan = orig_drops.clone();
    assert_eq!(
        test_prune_dominated_drops_by_ratio(
            &prob_rt,
            &ws_rt.pre.a_u_unit,
            &ws_rt.parent_cache,
            &key_40,
            40,
            &mut drops_nan,
            &f0_n,
            f64::NAN,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        ),
        0
    );
    assert_eq!(drops_nan, orig_drops);

    let mut f0_nan = f0_n.clone();
    f0_nan[1] = f64::NAN;
    assert_eq!(
        test_prune_dominated_drops_by_ratio(
            &prob_rt,
            &ws_rt.pre.a_u_unit,
            &ws_rt.parent_cache,
            &key_40,
            40,
            &mut drops_nan,
            &f0_nan,
            0.5,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        ),
        0
    );
    assert_eq!(drops_nan, orig_drops);

    ws_rt.parent_cache.inv_r_fro2 = f64::NAN;
    assert_eq!(
        test_prune_dominated_drops_by_ratio(
            &prob_rt,
            &ws_rt.pre.a_u_unit,
            &ws_rt.parent_cache,
            &key_40,
            40,
            &mut drops_nan,
            &f0_n,
            0.5,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        ),
        0
    );
    assert_eq!(drops_nan, orig_drops);
}

#[test]
fn test_shared_licq_boundaries_and_capacity_saturation() {
    use std::collections::HashSet;
    use std::sync::Arc;

    use crate::kkt_mgs_qr::{
        is_licq_circuit_superset, CompactCircuit, LicqCircuitEntry, SharedLicqCircuits,
        LICQ_CIRCUIT_CAP, MAX_COMPACT_LICQ_M, MAX_LICQ_CIRCUIT_BITS, SHARED_LICQ_CAP,
    };

    // 1. U64/U128 boundary at `m = 65`: end-to-end `publish`/`sync_into` round-trip & Bloom collision guard.
    let shared65 = SharedLicqCircuits::from_seed(65, &[], &[]);
    let cc65 = CompactCircuit::from_indices(65, &[0, 63, 64]).expect("valid m=65 circuit");
    assert_eq!(cc65.len, 3);
    assert!(cc65.is_valid_for(65));
    shared65.publish(LicqCircuitEntry::Compact(cc65));
    let (mut synced65, mut l64_65, mut lcomp_65) = (0usize, Vec::new(), Vec::new());
    shared65.sync_into(&mut synced65, &mut l64_65, &mut lcomp_65);
    assert_eq!(synced65, 1);
    assert!(l64_65.is_empty());
    assert_eq!(lcomp_65, vec![cc65]);
    assert!(is_licq_circuit_superset(
        &l64_65,
        &lcomp_65,
        &ActiveSetKey::from_indices(65, &[0, 17, 63, 64]),
    ));
    // `[0, 63]` shares the exact folded 64-bit Bloom signature with `[0, 63, 64]` because `64 & 63 == 0`.
    assert!(!is_licq_circuit_superset(
        &l64_65,
        &lcomp_65,
        &ActiveSetKey::from_indices(65, &[0, 63]),
    ));
    // Publishing a superset of an already-published circuit must be deduplicated.
    let cc65_sup = CompactCircuit::from_indices(65, &[0, 12, 63, 64]).expect("valid superset");
    shared65.publish(LicqCircuitEntry::Compact(cc65_sup));
    assert_eq!(shared65.len_hint(), 1);

    // 2. Maximum index boundary `m = 65_534` with `65_533` landing in `idx[4]` (`len = 5`).
    assert_eq!(MAX_COMPACT_LICQ_M, 65_534);
    let cc_max = CompactCircuit::from_indices(MAX_COMPACT_LICQ_M, &[0, 64, 1024, 32_768, 65_533])
        .expect("valid max-index 5-circuit");
    assert_eq!(cc_max.len, 5);
    assert_eq!(cc_max.idx[4], 65_533);
    assert!(cc_max.is_valid_for(MAX_COMPACT_LICQ_M));
    assert!(CompactCircuit::from_indices(MAX_COMPACT_LICQ_M, &[0, 1, 2, 3, 65_534]).is_none());

    let shared_max = SharedLicqCircuits::from_seed(MAX_COMPACT_LICQ_M, &[], &[]);
    shared_max.publish(LicqCircuitEntry::Compact(cc_max));
    let (mut synced_max, mut l64_max, mut lcomp_max) = (0usize, Vec::new(), Vec::new());
    shared_max.sync_into(&mut synced_max, &mut l64_max, &mut lcomp_max);
    assert_eq!(synced_max, 1);
    assert!(l64_max.is_empty());
    assert_eq!(lcomp_max.len(), 1);
    assert_eq!(lcomp_max[0], cc_max);
    assert_eq!(lcomp_max[0].idx[4], 65_533);
    assert_eq!(lcomp_max[0].len, 5);
    assert!(is_licq_circuit_superset(
        &l64_max,
        &lcomp_max,
        &ActiveSetKey::from_indices(MAX_COMPACT_LICQ_M, &[0, 1, 64, 1024, 32_768, 65_533]),
    ));
    // Bloom-colliding non-superset (`(65_533 - 64) & 63 == 65_533 & 63`).
    assert!(!is_licq_circuit_superset(
        &l64_max,
        &lcomp_max,
        &ActiveSetKey::from_indices(MAX_COMPACT_LICQ_M, &[0, 64, 1024, 32_768, 65_533 - 64]),
    ));

    // 3. 4-thread write saturation stress test exceeding `SHARED_LICQ_CAP = 1024`.
    let m_sat = 2048usize;
    let n_workers = 4usize;
    let per_worker = 320usize; // 1280 strictly incomparable 3-circuits > SHARED_LICQ_CAP (1024).
    let shared_sat = Arc::new(SharedLicqCircuits::from_seed(m_sat, &[], &[]));
    let mut expected_set: HashSet<[u16; MAX_LICQ_CIRCUIT_BITS]> =
        HashSet::with_capacity(n_workers * per_worker);
    let mut batches: Vec<Vec<CompactCircuit>> = Vec::with_capacity(n_workers);
    for tid in 0..n_workers {
        let mut batch = Vec::with_capacity(per_worker);
        for j in 0..per_worker {
            let id = tid * per_worker + j;
            let cc = CompactCircuit::from_indices(m_sat, &[id / 64, 64 + (id % 64), 128 + id])
                .expect("valid saturation circuit");
            expected_set.insert(cc.idx);
            batch.push(cc);
        }
        batches.push(batch);
    }
    let expected_arc = Arc::new(expected_set);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for batch in batches {
            let sh = Arc::clone(&shared_sat);
            let exp = Arc::clone(&expected_arc);
            handles.push(scope.spawn(move || {
                let mut l64 = Vec::new();
                let mut lcomp = Vec::new();
                let mut synced = 0usize;
                for cc in batch {
                    sh.publish(LicqCircuitEntry::Compact(cc));
                    sh.sync_into(&mut synced, &mut l64, &mut lcomp);
                    assert!(l64.is_empty());
                    assert!(lcomp.len() <= LICQ_CIRCUIT_CAP);
                    for cur in &lcomp {
                        assert!(cur.is_valid_for(m_sat), "invalid/torn circuit: {cur:?}");
                        assert!(exp.contains(&cur.idx), "corrupted indices: {:?}", cur.idx);
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("saturation worker panicked");
        }
    });

    assert_eq!(shared_sat.len_hint(), SHARED_LICQ_CAP);
    // Extra post-saturation publish must cleanly no-op without panicking or overflowing capacity.
    let extra = CompactCircuit::from_indices(m_sat, &[0, 1, m_sat - 1]).expect("valid extra");
    shared_sat.publish(LicqCircuitEntry::Compact(extra));
    assert_eq!(shared_sat.len_hint(), SHARED_LICQ_CAP);

    let (mut final_synced, mut final_l64, mut final_lcomp) = (0usize, Vec::new(), Vec::new());
    shared_sat.sync_into(&mut final_synced, &mut final_l64, &mut final_lcomp);
    assert_eq!(final_synced, SHARED_LICQ_CAP);
    assert!(final_l64.is_empty());
    assert!(!final_lcomp.is_empty());
    assert!(final_lcomp.len() <= LICQ_CIRCUIT_CAP);
    for cur in &final_lcomp {
        assert!(cur.is_valid_for(m_sat));
        assert!(expected_arc.contains(&cur.idx));
    }
}

#[test]
fn test_ratio_prune_adversarial_counterexamples_zero_false_prune() {
    use crate::kkt::{KktWorkspace, RowKind};
    use crate::kkt_rank1::refresh_parent_cache_from_key;
    use crate::minrep::{FacetBatch, MinimalFacet};
    use empqp_core::problem::NormalizedProblem;

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    // 1. Ill-conditioned Hessian `cond_l_h = 1e4` (plus entry gates `cond_l_h > 1e4`, `min_d < 1e-4`, `inv_r_fro2 > 1e5`).
    {
        let (n, m, p) = (3usize, 3usize, 2usize);
        let mut h = vec![0.0f64; n * n];
        h[0] = 1.0;
        h[4] = 1e-8;
        h[8] = 1.0;
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0; // a_u_0 = [1, 0, 0]
        a[4] = 1e-4; // a_u_1 = [0, 1, 0]
        a[6] = 1.0;
        a[7] = 1e-4; // a_u_2 = [1, 1, 0] / sqrt(2)
                     // `w_const_unit[0] = b_0 / ||a_u_0|| = -1.0`, `w_const_unit[1] = b_1 / ||a_u_1|| = -(1.0 + 1e-6)`
                     // with `||a_u_0|| = 1.0`, `||a_u_1|| = 1.0`.
        let b = vec![-1.0, -(1.0 + 1e-6), 0.5];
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
        let prob = NormalizedProblem::from_raw(&raw).expect("valid cond_l_h=1e4 QP");
        assert!(
            (prob.cond_l_h - 1e4).abs() < 1e-6,
            "expected cond_l_h == 1e4, got {}",
            prob.cond_l_h
        );
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        refresh_parent_cache_from_key(&prob, &key, &mut ws);
        assert!(ws.parent_cache.valid);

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
        let theta_c = vec![0.0, 0.0];
        let theta_f = vec![0.0, 0.0];
        let mut drops = vec![0usize, 1usize];
        let pruned = test_prune_dominated_drops_by_ratio(
            &prob,
            &ws.pre.a_u_unit,
            &ws.parent_cache,
            &key,
            2,
            &mut drops,
            &[1.0, 0.0],
            0.0,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        );
        assert_eq!(
            pruned, 0,
            "cond_l_h=1e4 margin must protect 1e-6 gap from false pruning"
        );
        assert_eq!(drops, vec![0, 1]);

        // Verify entry gates fail closed even when gap is huge (`g_lam_tilde = [0.1, 10.0]`).
        let mut cache_big = ws.parent_cache.clone();
        cache_big.g_lam_tilde[0] = 0.1;
        cache_big.g_lam_tilde[1] = 10.0;
        let mut prob_over = prob.clone();
        prob_over.cond_l_h = 1.0001e4;
        let mut drops_g = vec![0usize, 1usize];
        assert_eq!(
            test_prune_dominated_drops_by_ratio(
                &prob_over,
                &ws.pre.a_u_unit,
                &cache_big,
                &key,
                2,
                &mut drops_g,
                &[1.0, 0.0],
                0.0,
                &theta_c,
                Some(&theta_f),
                &facets,
                0,
            ),
            0
        );
        let mut cache_bad_d = cache_big.clone();
        cache_bad_d.min_d = 9.9e-5;
        assert_eq!(
            test_prune_dominated_drops_by_ratio(
                &prob,
                &ws.pre.a_u_unit,
                &cache_bad_d,
                &key,
                2,
                &mut drops_g,
                &[1.0, 0.0],
                0.0,
                &theta_c,
                Some(&theta_f),
                &facets,
                0,
            ),
            0
        );
        let mut cache_bad_r = cache_big.clone();
        cache_bad_r.inv_r_fro2 = 1.0001e5;
        assert_eq!(
            test_prune_dominated_drops_by_ratio(
                &prob,
                &ws.pre.a_u_unit,
                &cache_bad_r,
                &key,
                2,
                &mut drops_g,
                &[1.0, 0.0],
                0.0,
                &theta_c,
                Some(&theta_f),
                &facets,
                0,
            ),
            0
        );
    }

    // 2. Large multiplier coupling `lam_all_box ~ 1e10` on a non-candidate active row.
    {
        let (n, m, p) = (4usize, 4usize, 2usize);
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0;
        a[5] = 1.0;
        a[10] = 1.0;
        a[12] = inv_s2;
        a[13] = inv_s2;
        let b = vec![-1.0, -1.001, -1e10, 0.5];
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
        let prob = NormalizedProblem::from_raw(&raw).expect("valid lam_all_box QP");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1, 2]);
        refresh_parent_cache_from_key(&prob, &key, &mut ws);
        assert!(ws.parent_cache.valid);

        let f0 = MinimalFacet {
            orig_row: 0,
            kind: RowKind::Inactive(3),
            copy_kinds: Vec::new(),
            touches_domain_boundary: false,
            normal: vec![1.0, 0.0],
            rhs: 0.0,
            witness: None,
        };
        let facets = FacetBatch::from_facets(&[f0], p);
        let theta_c = vec![0.0, 0.0];
        let theta_f = vec![0.0, 0.0];
        let mut drops = vec![0usize, 1usize];
        let pruned = test_prune_dominated_drops_by_ratio(
            &prob,
            &ws.pre.a_u_unit,
            &ws.parent_cache,
            &key,
            3,
            &mut drops,
            &[1.0, 0.0],
            0.0,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        );
        assert_eq!(
            pruned, 0,
            "lam_all_box ~ 1e10 must enlarge err_lam and prevent false pruning of 1e-3 gap"
        );
        assert_eq!(drops, vec![0, 1]);
    }

    // 3. `p = 1002`, `cpmax = 1e-11` zero-error counterexample must not be falsely pruned.
    {
        let (n, m, p) = (3usize, 3usize, 1002usize);
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0;
        a[4] = 1.0;
        a[6] = inv_s2;
        a[7] = inv_s2;
        // `v[0] = v[1] = inv_s2`:
        // `phi_0(theta) = 0.5`, `phi_1(theta) = (0.5 + 1.0005e-8) - sum_{d=1..1002} 1e-11 * theta_d`.
        // At `theta_f = 0`, `phi_0 = 0.5 < phi_1`, `dp = -1.0005e-8`, `cpmax = 1e-11`,
        // yet at feasible facet corner `(0, 1, ..., 1)`: `phi_1 = 0.5 - 5e-12 < phi_0`!
        let b = vec![-0.5 * inv_s2, -(0.5 + 1.0005e-8) * inv_s2, 0.5];
        let mut b_th = vec![0.0f64; m * p];
        for d in 1..p {
            b_th[p + d] = 1e-11 * inv_s2;
        }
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
        let prob = NormalizedProblem::from_raw(&raw).expect("valid p=1002 QP");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        refresh_parent_cache_from_key(&prob, &key, &mut ws);
        assert!(ws.parent_cache.valid);

        let mut f_n = vec![0.0f64; p];
        f_n[0] = 1.0;
        let f0 = MinimalFacet {
            orig_row: 0,
            kind: RowKind::Inactive(2),
            copy_kinds: Vec::new(),
            touches_domain_boundary: false,
            normal: f_n.clone(),
            rhs: 0.0,
            witness: None,
        };
        let facets = FacetBatch::from_facets(&[f0], p);
        let theta_c = vec![0.0f64; p];
        let theta_f = vec![0.0f64; p];
        let mut drops = vec![0usize, 1usize];
        let pruned = test_prune_dominated_drops_by_ratio(
            &prob,
            &ws.pre.a_u_unit,
            &ws.parent_cache,
            &key,
            2,
            &mut drops,
            &f_n,
            0.0,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        );
        assert_eq!(
            pruned, 0,
            "p=1002 cpmax=1e-11 counterexample must never prune drop 1 (wins at corner (0,1,...,1))"
        );
        assert_eq!(drops, vec![0, 1]);
    }

    // 4. Non-unit normal facet `[2.0, 0.0]` (`2 * theta_0 <= -0.8`, i.e., `theta_0 <= -0.4`).
    {
        let (n, m, p) = (3usize, 3usize, 2usize);
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0;
        a[4] = 1.0;
        a[6] = inv_s2;
        a[7] = inv_s2;
        // `phi_0(theta) = 0.5`, `phi_1(theta) = -theta_0`.
        // At `theta_f = [-0.6, 0.0]`: `phi_1 = 0.6 > 0.5 = phi_0` (winner is drop 0).
        // On the TRUE facet `theta_1 = 0, theta_0 <= -0.4`, at `theta = [-0.4, 0.0]`:
        // `phi_1 = 0.4 < 0.5 = phi_0`, so drop 1 wins!
        // Mis-tightening `hi_b[0]` to `br = -0.8` would falsely conclude `phi_0 < phi_1` everywhere.
        let b = vec![-0.5 * inv_s2, 0.0, 0.5];
        let b_th = vec![0.0, 0.0, inv_s2, 0.0, 0.0, 0.0];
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
        let prob = NormalizedProblem::from_raw(&raw).expect("valid non-unit normal QP");
        let mut ws = KktWorkspace::new(&prob);
        let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
        refresh_parent_cache_from_key(&prob, &key, &mut ws);
        assert!(ws.parent_cache.valid);

        let f0 = MinimalFacet {
            orig_row: 0,
            kind: RowKind::Inactive(2),
            copy_kinds: Vec::new(),
            touches_domain_boundary: false,
            normal: vec![0.0, 1.0],
            rhs: 0.0,
            witness: None,
        };
        let f_nonunit = MinimalFacet {
            orig_row: 1,
            kind: RowKind::DomainPoly(0),
            copy_kinds: Vec::new(),
            touches_domain_boundary: true,
            normal: vec![2.0, 0.0],
            rhs: -0.8,
            witness: None,
        };
        let facets = FacetBatch::from_facets(&[f0, f_nonunit], p);
        let theta_c = vec![-0.6, -0.2];
        let theta_f = vec![-0.6, 0.0];
        let mut drops = vec![0usize, 1usize];
        let pruned = test_prune_dominated_drops_by_ratio(
            &prob,
            &ws.pre.a_u_unit,
            &ws.parent_cache,
            &key,
            2,
            &mut drops,
            &[0.0, 1.0],
            0.0,
            &theta_c,
            Some(&theta_f),
            &facets,
            0,
        );
        assert_eq!(
            pruned, 0,
            "non-unit normal facet [2.0, 0.0] must not over-tighten box or falsely prune drop 1"
        );
        assert_eq!(drops, vec![0, 1]);
    }
}

#[test]
fn test_prepare_dual_drop_screen_k100_wnorm_higham_bound() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_rank1::{prepare_dual_drop_screen, refresh_parent_cache_from_key};
    use empqp_core::cpu::fmadd;
    use empqp_core::problem::NormalizedProblem;

    // Construct `k = 100, n_red = 100` unit-norm active rows where `||w||_1` (`wnorm`)
    // exceeds `||R^{-1}||_F^2` (`inv_r_fro2`) by the `O(sqrt(k))` Higham factor:
    //   a_0 = c_0 * e_0 + sum_{i=1..100} s * e_i,  a_i = e_i (i = 1..100),  c_0^2 + 99 * s^2 = 1.
    // Exact inverse Gram `G^{-1} = A^{-T} A^{-1}` gives:
    //   inv_r_fro2 = tr(G^{-1}) = 2 / c_0^2 + (k - 2) = 898.0
    //   wnorm = ||G^{-1} e_0||_1 = (1 + 99 * s) / c_0^2 ~= 4375.04 > 4.8 * inv_r_fro2.
    let k = 100usize;
    let n = 100usize;
    let m = 101usize;
    let p = 2usize;
    let c0 = 0.05f64;
    let s = ((1.0 - c0 * c0) / ((k - 1) as f64)).sqrt();

    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
    let mut a = vec![0.0f64; m * n];
    a[0] = c0;
    for i in 1..k {
        a[i] = s;
        a[i * n + i] = 1.0;
    }
    a[100 * n] = 1.0; // Inactive row `e_0` -> exact `u_100 = (1/c_0^2) * c_0 = 1/c_0 = 20.0`.

    let raw = make_raw(
        n,
        m,
        p,
        h,
        vec![0.0; n],
        vec![0.0; n * p],
        a,
        vec![-1.0; m],
        vec![0.0; m * p],
        vec![-1.0; p],
        vec![1.0; p],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid k=100 QP");
    let mut ws = KktWorkspace::new(&prob);
    let act: Vec<usize> = (0..k).collect();
    let key = ActiveSetKey::from_indices(prob.m_ineq, &act);
    refresh_parent_cache_from_key(&prob, &key, &mut ws);
    assert!(ws.parent_cache.valid);

    let inv_r_fro2_exact = 2.0 / (c0 * c0) + ((k - 2) as f64);
    assert!(
        (ws.parent_cache.inv_r_fro2 - inv_r_fro2_exact).abs() < 1e-6 * inv_r_fro2_exact,
        "expected inv_r_fro2 ~ {inv_r_fro2_exact}, got {}",
        ws.parent_cache.inv_r_fro2
    );

    let scr = prepare_dual_drop_screen(&prob, &ws, &key, 0)
        .expect("prepare_dual_drop_screen must succeed at k=100");
    let wnorm_exact = (1.0 + ((k - 1) as f64) * s) / (c0 * c0);
    assert!(
        wnorm_exact > 4.5 * ws.parent_cache.inv_r_fro2,
        "expected wnorm ({wnorm_exact}) >> inv_r_fro2 ({})",
        ws.parent_cache.inv_r_fro2
    );

    let dim_fac_expected = (3 * k + n + p + 8) as f64;
    let amp_c_expected = dim_fac_expected * f64::EPSILON * wnorm_exact;
    let err_u_expected = amp_c_expected * wnorm_exact;
    // Compare against the looser `inv_r_fro2`-only bound (without `max(inv_r_fro2, wnorm)`).
    let old_dim_fac = (k + n + p + 4) as f64;
    let old_err_u = (old_dim_fac * f64::EPSILON * ws.parent_cache.inv_r_fro2) * wnorm_exact;
    assert!(
        scr.err_u >= 0.999_999 * err_u_expected,
        "err_u ({}) must cover updated Higham wnorm bound ({err_u_expected})",
        scr.err_u
    );
    assert!(
        scr.err_u > 8.0 * old_err_u,
        "err_u ({}) must strictly dominate old inv_r_fro2-only bound ({old_err_u})",
        scr.err_u
    );

    let mut lam_all_box = 0.0f64;
    for r in 0..k {
        lam_all_box += ws.parent_cache.g_lam_tilde[r].abs();
    }
    assert!(
        scr.err_lam_d >= 0.999_999 * amp_c_expected * (1.0 + lam_all_box),
        "err_lam_d ({}) must cover updated amp_c * (1 + lam_all_box)",
        scr.err_lam_d
    );

    let v_w = scr.v_w.as_slice(n);
    let mut u_100 = 0.0f64;
    for col in 0..n {
        u_100 = fmadd(ws.pre.a_u_unit[100 * n + col], v_w[col], u_100);
    }
    let u_100_exact = 1.0 / c0;
    assert!(
        (u_100 - u_100_exact).abs() < scr.err_u,
        "computed u_100 ({u_100}) differs from exact ({u_100_exact}) by more than err_u ({})",
        scr.err_u
    );
}

#[test]
fn test_parent_cache_mgs_upper_r_solve_gram_parity() {
    use crate::kkt::{factor_and_solve_tier1_gram, KktWorkspace, RowKind, Tier1TriFactor};
    use crate::kkt_mgs_qr::{try_factor_and_solve_tier1_mgs_qr_ws_with_whiten, MgsQrOutcome};
    use crate::kkt_rank1::{
        prepare_dual_drop_screen, screen_inactive_add_for_parent,
        try_rank1_from_parent_ws_with_cond, InactiveAddScreen, Rank1WsOutcome,
    };
    use crate::minrep::{FacetBatch, MinimalFacet};
    use empqp_core::problem::NormalizedProblem;

    // 3D strictly convex QP with non-orthogonal active rows `{0, 1}` so MGS `R` is genuinely
    // non-diagonal upper-triangular (`R != R^T`), plus inactive rows:
    //   2: dependent Farkas-infeasible (`-a_0 - a_1`, negative RHS sum)
    //   3: independent inactive row
    //   4: positive combination (`a_0 + a_1`) for ratio-pruning test
    let raw = make_raw(
        3,
        5,
        2,
        vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0; 6],
        vec![
            1.0, 0.25, 0.0, // 0 (active)
            0.35, 1.0, 0.0, // 1 (active)
            -1.35, -1.25, 0.0, // 2 (Farkas opposite of 0+1)
            0.0, 0.0, 1.0, // 3 (independent)
            0.7, 0.9, 0.0, // 4 (positive combo)
        ],
        vec![-1.0, -5.0, -1.0, 1.0, 0.2],
        vec![
            0.1, 0.0, // 0
            0.0, 0.1, // 1
            -0.1, -0.1, // 2
            0.0, 0.0, // 3
            0.0, 0.0, // 4
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 3D QP");
    let active = [0usize, 1usize];
    let key = ActiveSetKey::from_indices(prob.m_ineq, &active);
    let k = active.len();

    // 1. Build Cholesky parent cache.
    let mut ws_chol = KktWorkspace::new(&prob);
    let chol_stats = factor_and_solve_tier1_gram(
        &ws_chol.pre.a_u_unit,
        &ws_chol.pre.w_const_unit,
        &ws_chol.pre.w_th_unit,
        &ws_chol.pre.a_u_norms,
        &active,
        prob.n_red,
        prob.p_eff,
        1e-5,
        0.0,
        1e7,
        &mut ws_chol.tier1.arena_f64,
        &mut ws_chol.tier1.col,
        &mut ws_chol.tier1.f_lam_tilde,
        &mut ws_chol.tier1.g_lam_tilde,
    )
    .expect("Cholesky succeeds");
    ws_chol.parent_cache.refresh(
        &key,
        &active,
        Tier1TriFactor::Cholesky(&ws_chol.tier1.arena_f64[k * k..2 * k * k]),
        &ws_chol.tier1.f_lam_tilde[..k * prob.p_eff],
        &ws_chol.tier1.g_lam_tilde[..k],
        chol_stats.min_d,
        chol_stats.max_d,
        chol_stats.inv_r_fro2,
        prob.p_eff,
        ws_chol.pre.eff_cond_lh(&prob),
        prob.cond_l_h,
    );
    assert!(ws_chol.parent_cache.valid && !ws_chol.parent_cache.factor_is_upper);

    // 2. Build native MGS Upper-R parent cache (zero transpose copy!).
    let mut ws_mgs = KktWorkspace::new(&prob);
    let MgsQrOutcome::Solved {
        r_min,
        r_max,
        inv_r_fro2,
        ..
    } = try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
        &prob,
        None,
        &ws_mgs.pre.a_u_unit,
        &ws_mgs.pre.w_const_unit,
        &ws_mgs.pre.w_th_unit,
        &ws_mgs.pre.a_u_norms,
        &ws_mgs.pre.a_ineq_norms,
        &active,
        &mut ws_mgs.mgs,
        &mut ws_mgs.cache.licq_circuits64,
        &mut ws_mgs.cache.licq_circuits_compact,
        &mut ws_mgs.tier1.f_lam_tilde,
        &mut ws_mgs.tier1.g_lam_tilde,
        &mut ws_mgs.tier1.f_u,
        &mut ws_mgs.tier1.g_u,
    )
    else {
        panic!("MGS QR must solve non-orthogonal active set");
    };
    ws_mgs.parent_cache.refresh(
        &key,
        &active,
        Tier1TriFactor::MgsQr(&ws_mgs.mgs.r[..k * k]),
        &ws_mgs.tier1.f_lam_tilde[..k * prob.p_eff],
        &ws_mgs.tier1.g_lam_tilde[..k],
        r_min,
        r_max,
        inv_r_fro2,
        prob.p_eff,
        ws_mgs.pre.eff_cond_lh(&prob),
        prob.cond_l_h,
    );
    assert!(ws_mgs.parent_cache.valid && ws_mgs.parent_cache.factor_is_upper);
    assert!(
        ws_mgs.parent_cache.l_a[1].abs() > 0.1 && ws_mgs.parent_cache.l_a[2].abs() < 1e-15,
        "MGS cache must store raw upper-triangular R without transposing"
    );

    // 3. Verify `solve_gram` parity on non-symmetric RHS.
    let rhs = [1.3, -0.7];
    let mut tmp = [0.0f64; 2];
    let mut out_chol = [0.0f64; 2];
    let mut out_mgs = [0.0f64; 2];
    ws_chol
        .parent_cache
        .solve_gram(&rhs, &mut tmp, &mut out_chol);
    ws_mgs.parent_cache.solve_gram(&rhs, &mut tmp, &mut out_mgs);
    for r in 0..k {
        assert!(
            (out_chol[r] - out_mgs[r]).abs() < 1e-13,
            "solve_gram mismatch at {r}: chol={} vs mgs={}",
            out_chol[r],
            out_mgs[r]
        );
    }

    // 4. Verify `screen_inactive_add_for_parent` parity on Farkas-infeasible (2) & independent (3).
    assert_eq!(
        screen_inactive_add_for_parent(&prob, &ws_mgs, &key, 2),
        InactiveAddScreen::FarkasPrimalInfeasible
    );
    assert_eq!(
        screen_inactive_add_for_parent(&prob, &ws_mgs, &key, 2),
        screen_inactive_add_for_parent(&prob, &ws_chol, &key, 2)
    );
    assert_eq!(
        screen_inactive_add_for_parent(&prob, &ws_mgs, &key, 3),
        screen_inactive_add_for_parent(&prob, &ws_chol, &key, 3)
    );

    // 5. Verify `prepare_dual_drop_screen` parity.
    let scr_chol = prepare_dual_drop_screen(&prob, &ws_chol, &key, 0).expect("chol dual screen");
    let scr_mgs = prepare_dual_drop_screen(&prob, &ws_mgs, &key, 0).expect("mgs dual screen");
    for j in 0..prob.n_red {
        assert!(
            (scr_chol.v_w.as_slice(prob.n_red)[j] - scr_mgs.v_w.as_slice(prob.n_red)[j]).abs()
                < 1e-12
        );
    }
    assert!((scr_chol.err_u - scr_mgs.err_u).abs() < 1e-12 * scr_chol.err_u.max(1.0));

    // 6. Verify `prune_dominated_drops_by_ratio` parity.
    let f0 = MinimalFacet {
        orig_row: 0,
        kind: RowKind::Inactive(4),
        copy_kinds: Vec::new(),
        touches_domain_boundary: false,
        normal: vec![1.0, 0.0],
        rhs: 0.0,
        witness: None,
    };
    let facets = FacetBatch::from_facets(&[f0], prob.p_eff);
    let mut drops_chol = vec![0usize, 1usize];
    let mut drops_mgs = vec![0usize, 1usize];
    let p_chol = test_prune_dominated_drops_by_ratio(
        &prob,
        &ws_chol.pre.a_u_unit,
        &ws_chol.parent_cache,
        &key,
        4,
        &mut drops_chol,
        &[1.0, 0.0],
        0.0,
        &[0.0, 0.0],
        Some(&[0.0, 0.0]),
        &facets,
        0,
    );
    let p_mgs = test_prune_dominated_drops_by_ratio(
        &prob,
        &ws_mgs.pre.a_u_unit,
        &ws_mgs.parent_cache,
        &key,
        4,
        &mut drops_mgs,
        &[1.0, 0.0],
        0.0,
        &[0.0, 0.0],
        Some(&[0.0, 0.0]),
        &facets,
        0,
    );
    assert_eq!(p_chol, p_mgs);
    assert_eq!(drops_chol, drops_mgs);

    // 7. Verify `try_rank1_from_parent_ws` safely refuses UpperR MGS cache with `Fallback`.
    let cand = key.with_inserted(3);
    let (mut act_out, mut fl_out, mut gl_out) = (Vec::new(), Vec::new(), Vec::new());
    let r1 = try_rank1_from_parent_ws_with_cond(
        &prob,
        prob.cond_l_h.max(1.0),
        &ws_mgs.pre.a_u_unit,
        &ws_mgs.pre.w_const_unit,
        &ws_mgs.pre.w_th_unit,
        &ws_mgs.pre.a_u_norms,
        &ws_mgs.pre.a_ineq_norms,
        &mut ws_mgs.parent_cache,
        &mut ws_mgs.cache.licq_circuits64,
        &mut ws_mgs.cache.licq_circuits_compact,
        &cand,
        &mut act_out,
        &mut fl_out,
        &mut gl_out,
    );
    assert!(
        matches!(r1, Rank1WsOutcome::Fallback),
        "rank-1 Cholesky update must cleanly fall back on UpperR MGS parent cache"
    );
}

#[test]
fn test_workspace_arc_precomp_clone_and_memory_accounting() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;
    use std::sync::Arc;

    let raw = make_raw(
        4,
        6,
        3,
        vec![
            2.0, 0.1, 0.0, 0.0, 0.1, 2.0, 0.1, 0.0, 0.0, 0.1, 2.0, 0.1, 0.0, 0.0, 0.1, 2.0,
        ],
        vec![0.1, -0.2, 0.3, -0.1],
        vec![0.2; 12],
        vec![
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        vec![1.0; 6],
        vec![0.1; 18],
        vec![-1.0; 3],
        vec![1.0; 3],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 4D QP");
    let mut ws1 = KktWorkspace::new(&prob);
    ws1.tier1.active_idx.push(0);
    ws1.parent_cache.valid = true;

    let mut ws2 = ws1.clone_for_worker();
    assert!(
        Arc::ptr_eq(&ws1.pre, &ws2.pre),
        "clone_for_worker must share read-only ProblemKktPrecomp via Arc without deep copying"
    );
    assert!(ws1.shared_precomp_bytes() > 0);
    assert_eq!(ws1.shared_precomp_bytes(), ws2.shared_precomp_bytes());
    assert!(ws2.tier1.active_idx.is_empty());
    assert!(!ws2.parent_cache.valid);

    let ws1_mem_before = ws1.memory_bytes();
    let ws2_mem_before = ws2.memory_bytes();
    ws2.tier1.arena_f64.resize(4096, 0.0);
    let ws2_mem_after = ws2.memory_bytes();
    assert!(
        ws2_mem_after >= ws2_mem_before + 4096 * std::mem::size_of::<f64>(),
        "worker memory_bytes must track private scratch growth"
    );
    assert_eq!(
        ws1.memory_bytes(),
        ws1_mem_before,
        "mutating worker ws2 scratch must not alter ws1 memory_bytes"
    );
}

#[test]
fn test_lazy_cut_warm_polish_revalidates_unmaterialized_and_rcert() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::kkt_lazy::{evaluate_candidate, CandidateEval};
    use crate::prof::PhaseProfiler;
    use crate::visited::CellState;
    use empqp_core::problem::NormalizedProblem;
    use empqp_verify::verify_solution;

    // Build an `m = 72 > 64` problem (`n_unmat >= 36`) that deterministically enters `use_lazy_cuts`:
    //   min 0.5 * (z_0^2 + z_1^2) - th_0 * z_0 - th_1 * z_1,  th in [-1, 1]^2
    //   row 0 (active):  z_0 <= 1.0 - 2 * half_w  => dual `th_0 >= 1 - 2*half_w`, `z_1*(th) = th_1`
    //   row 1 (unmat):   z_1 <= z1_cap            => cuts `th_1 <= z1_cap` off the subset strip
    //   rows 2..72:      70 non-binding inactive bounds `±z_1 <= 2.5 + 0.05 * i`
    let build_lazy_strip_raw = |half_w: f64, z1_cap: f64| -> MpqpRaw {
        let m = 72usize;
        let mut a = vec![0.0f64; m * 2];
        let mut b = vec![0.0f64; m];
        let b_th = vec![0.0f64; m * 2];
        // Row 0: z_0 <= 1 - 2 * half_w
        a[0] = 1.0;
        b[0] = 1.0 - 2.0 * half_w;
        // Row 1: unmaterialized cut z_1 <= z1_cap
        a[2 + 1] = 1.0;
        b[1] = z1_cap;
        // Rows 2..72: 70 slack inactive rows ensuring m > 64 and n_unmat >= 36
        for i in 2..m {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            a[i * 2 + 1] = sign;
            b[i] = 2.5 + 0.05 * (i as f64);
        }
        make_raw(
            2,
            m,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0],
            vec![-1.0, 0.0, 0.0, -1.0],
            a,
            b,
            b_th,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        )
    };

    let r_cut = 1e-4;
    let key_act0 = ActiveSetKey::empty(72).with_inserted(0);

    // Case 1 (Thin trap): subset strip `[1 - 2.1e-4, 1] x [-1, 1]` has `r_sub = 1.05 * r_cut`,
    // while unmaterialized row 1 `z_1 <= -1 + 0.5*r_cut` restricts the true polytope to
    // `[1 - 2.1e-4, 1] x [-1, -1 + 0.5*r_cut]` whose exact Chebyshev radius is `0.25 * r_cut < r_cut`.
    // Must NEVER be accepted as `CellState::Region` or with `r_cert < r_cut`.
    let raw_thin = build_lazy_strip_raw(1.05 * r_cut, -1.0 + 0.5 * r_cut);
    let prob_thin = NormalizedProblem::from_raw(&raw_thin).expect("valid thin problem");
    let mut ws_thin = KktWorkspace::new(&prob_thin);
    let mut prof_thin = PhaseProfiler::new();
    match evaluate_candidate(
        &prob_thin,
        &key_act0,
        r_cut,
        None,
        &mut ws_thin,
        &mut prof_thin,
    ) {
        CandidateEval::Fast { state, entry, .. } => {
            assert_ne!(
                state,
                CellState::Region,
                "unmaterialized cut shrinks true radius to 0.25*r_cut; must not emit Region"
            );
            assert_eq!(state, CellState::Thin);
            if let Some(e) = entry {
                let ec = e.center().expect("warm payload center");
                assert!(
                    ec[1] <= -1.0 + 0.5 * r_cut + 1e-9,
                    "Thin witness center {:?} must satisfy unmaterialized cut",
                    ec
                );
                assert!(e.radius().expect("warm payload radius") < r_cut);
            }
        }
        CandidateEval::Full(KktEvalResult::Evaluated { cheb, .. }) => {
            assert!(
                cheb.r_upper_64 < r_cut,
                "Tier-2 fallback must also see true radius < r_cut (got {})",
                cheb.r_upper_64
            );
        }
        other => panic!("unexpected Thin outcome: {:?}", other),
    }

    // Case 2 (Infeas trap): subset strip has `r_sub = 1.05 * r_cut`, while unmaterialized
    // row 1 `z_1 <= -1.001` makes the full polytope strictly infeasible on `[-1, 1]^2`.
    let raw_infeas = build_lazy_strip_raw(1.05 * r_cut, -1.001);
    let prob_infeas = NormalizedProblem::from_raw(&raw_infeas).expect("valid infeas problem");
    let mut ws_infeas = KktWorkspace::new(&prob_infeas);
    let mut prof_infeas = PhaseProfiler::new();
    match evaluate_candidate(
        &prob_infeas,
        &key_act0,
        r_cut,
        None,
        &mut ws_infeas,
        &mut prof_infeas,
    ) {
        CandidateEval::Fast { state, entry, .. } => {
            assert_eq!(state, CellState::Infeas);
            assert!(entry.is_none());
        }
        CandidateEval::Full(KktEvalResult::Evaluated { cheb, .. }) => {
            assert!(cheb.r_upper_64 < 0.0 || cheb.status == empqp_core::lp::ChebStatus::Infeasible);
        }
        other => panic!("unexpected Infeas outcome: {:?}", other),
    }

    // Case 3 (Valid Region cut off-center by unmaterialized row 1): subset strip `[1 - 4e-4, 1] x [-1, 1]`
    // has unconstrained center at `th_1 = 0`, which VIOLATES `z_1 <= -0.5`; valid cut polytope
    // `[1 - 4e-4, 1] x [-1, -0.5]` has `r_true = 2 * r_cut >= r_cut`. Returned Region witness MUST
    // satisfy `th_1 <= -0.5` and `r_lower_64 >= r_cut`.
    let raw_reg = build_lazy_strip_raw(2.0 * r_cut, -0.5);
    let prob_reg = NormalizedProblem::from_raw(&raw_reg).expect("valid region problem");
    let mut ws_reg = KktWorkspace::new(&prob_reg);
    let mut prof_reg = PhaseProfiler::new();
    match evaluate_candidate(
        &prob_reg,
        &key_act0,
        r_cut,
        None,
        &mut ws_reg,
        &mut prof_reg,
    ) {
        CandidateEval::Fast { state, entry, .. } => {
            assert_eq!(state, CellState::Region);
            let e = entry.expect("Region must include StackEntry");
            let e_rad = e.radius().expect("warm payload radius");
            let e_center = e.center().expect("warm payload center");
            assert!(
                e.r_lower_64() >= r_cut && e_rad >= r_cut,
                "Region certificate must satisfy r_lower >= r_cut: r={}, r_lo={}",
                e_rad,
                e.r_lower_64()
            );
            assert!(
                e_center[0] >= 1.0 - 4.0 * r_cut + r_cut * 0.99
                    && e_center[1] <= -0.5 - r_cut * 0.99,
                "Region center {:?} must lie strictly inside unmaterialized cut z_1 <= -0.5",
                e_center
            );
        }
        CandidateEval::Full(KktEvalResult::Evaluated { cheb, .. }) => {
            assert!(cheb.r_lower_64 >= r_cut);
            assert!(cheb.center[1] <= -0.5 - r_cut * 0.99);
        }
        other => panic!("unexpected Region outcome: {:?}", other),
    }

    // Case 4 (Tight f32-uncertainty strip forcing `w.solve_current` polish in the lazy-cut branch):
    // At `r_cut = 1e-5`, `half_w = 1.005 * r_cut` sits within `f32` rounding of `r_cut` near `th_0 = 1`,
    // while unmaterialized `z_1 <= -1 + 0.4 * r_cut` shrinks the true radius to `0.2 * r_cut < r_cut`.
    let r_cut_tight = 1e-5;
    let raw_f32_edge = build_lazy_strip_raw(1.005 * r_cut_tight, -1.0 + 0.4 * r_cut_tight);
    let prob_f32_edge = NormalizedProblem::from_raw(&raw_f32_edge).expect("valid f32-edge problem");
    let mut ws_f32_edge = KktWorkspace::new(&prob_f32_edge);
    let mut prof_f32_edge = PhaseProfiler::new();
    match evaluate_candidate(
        &prob_f32_edge,
        &key_act0,
        r_cut_tight,
        None,
        &mut ws_f32_edge,
        &mut prof_f32_edge,
    ) {
        CandidateEval::Fast { state, entry, .. } => {
            assert_ne!(
                state,
                CellState::Region,
                "post-polish subset center must be re-checked against unmaterialized cuts"
            );
            assert_eq!(state, CellState::Thin);
            if let Some(e) = entry {
                assert!(e.radius().expect("warm payload radius") < r_cut_tight);
                assert!(
                    e.center().expect("warm payload center")[1] <= -1.0 + 0.4 * r_cut_tight + 1e-9
                );
            }
        }
        CandidateEval::Full(KktEvalResult::Evaluated { cheb, .. }) => {
            assert!(cheb.r_upper_64 < r_cut_tight);
        }
        other => panic!("unexpected f32-edge outcome: {:?}", other),
    }

    // Case 5 (End-to-end zero-gap / zero-overlap / KKT contract via `empqp-verify`):
    // Solve `raw_thin` and `raw_reg` with `min_norm_radius = r_cut` and certify via `verify_solution`.
    for (tag, raw_case) in [("thin_cut", &raw_thin), ("reg_cut", &raw_reg)] {
        let settings = SolveSettings {
            min_norm_radius: r_cut,
            ..SolveSettings::default()
        };
        let sol = solve_with_settings(raw_case, &settings);
        assert_eq!(sol.status, SolveStatus::Solved, "{tag} must solve cleanly");
        assert_eq!(
            sol.diagnostics.inward_probes, 0,
            "{tag} inward_probes must be 0"
        );
        verify_solution_kkt_and_online(raw_case, &sol, 1e-10);
        let report = verify_solution(raw_case, &sol);
        assert!(
            report.passed,
            "{tag} must pass independent empqp-verify: {:?}",
            report.fail_reasons
        );
    }
}

#[test]
fn test_whiten_error_precomp_and_inv_lh_bounds_adversarial() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_polish::bound_inv_lh_l2_raw;
    use empqp_core::eft::{eft_dot, two_sum};
    use empqp_core::linalg::solve_lower_in_place;
    use empqp_core::problem::NormalizedProblem;

    // Helper: construct dense SPD H = L L^T with signed off-diagonals and target cond(L).
    let build_dense_h_raw = |n: usize, m: usize, p: usize, cond_target: f64, zero_f: bool| {
        let mut l_true = vec![0.0f64; n * n];
        for i in 0..n {
            let t = (i as f64) / ((n.saturating_sub(1)).max(1) as f64);
            let diag = cond_target.powf(-t);
            l_true[i * n + i] = diag;
            for j in 0..i {
                let sgn = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                l_true[i * n + j] = sgn * 0.4 * diag;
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
        let f = if zero_f {
            vec![0.0f64; n]
        } else {
            (0..n)
                .map(|i| (((i * 7 + 2) % 13) as f64 - 6.0) * 0.5)
                .collect()
        };
        let f_th = if zero_f {
            vec![0.0f64; n * p]
        } else {
            (0..n * p)
                .map(|k| (((k * 11 + 3) % 15) as f64 - 7.0) * 0.2)
                .collect()
        };
        let mut a = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                a[i * n + j] = (((i * 17 + j * 5 + 1) % 19) as f64 - 9.0) * 0.25;
            }
        }
        let mut b: Vec<f64> = (0..m).map(|i| 1.5 + 0.3 * (i as f64)).collect();
        let mut b_th: Vec<f64> = (0..m * p)
            .map(|k| (((k * 3 + 1) % 7) as f64 - 3.0) * 0.15)
            .collect();
        if zero_f && m > 0 {
            b[0] = 0.0;
            for t in 0..p {
                b_th[t] = 0.0;
            }
        }
        make_raw(n, m, p, h, f, f_th, a, b, b_th, vec![-1.0; p], vec![1.0; p])
    };

    // 1. Sweep cond(L_H) in {1e2, 1e3, 1e4, 1e6} + homogeneous zero-f case:
    //    verify WhitenErrorPrecomp upper-bounds high-precision exact residuals and beats cond_lh^2.
    for &(cond_target, zero_f) in &[
        (1e2_f64, false),
        (1e3, false),
        (1e4, false),
        (1e4, true),
        (1e6, false),
    ] {
        let (n, m, p) = (10usize, 8usize, 3usize);
        let raw = build_dense_h_raw(n, m, p, cond_target, zero_f);
        let prob = NormalizedProblem::from_raw(&raw).expect("valid dense problem");
        let ws = KktWorkspace::new(&prob);
        let pre = &ws.pre;
        assert!(!pre.h_red_is_diag);
        let we = &pre.whiten_err;
        assert!(
            we.valid,
            "WhitenErrorPrecomp must be valid at cond={cond_target} zero_f={zero_f} (eps_h={:.3e}, eps_au={:.3e})",
            we.eps_h, we.eps_au_max
        );
        assert!(we.eta_h >= we.eps_h / (1.0 - we.eps_h));
        let dim_fac = 16.0_f64.max((n + p) as f64);
        let naive_cw = dim_fac * f64::EPSILON * prob.cond_l_h * prob.cond_l_h;
        assert!(
            we.c_w_eff < naive_cw * 1e-2,
            "measured c_w_eff ({:.3e}) must be >>100x tighter than blind cond_lh^2 ({:.3e}) at cond={cond_target}",
            we.c_w_eff,
            naive_cw
        );

        // Reference check: compute refined L_H^{-1} (a_i - L_H a_u[i]) and verify eps_au_row[i] >= exact.
        let lh = prob.l_h.as_deref().unwrap();
        let au = prob.a_u.as_deref().unwrap();
        let solve_lh_ref = |r: &[f64]| -> Vec<f64> {
            let mut x = r.to_vec();
            solve_lower_in_place(lh, n, &mut x);
            for _ in 0..2 {
                let mut res = vec![0.0f64; n];
                for d in 0..n {
                    let (dh, dl) = eft_dot(&lh[d * n..=d * n + d], &x[..=d]);
                    let (sh, sl) = two_sum(r[d], -dh);
                    res[d] = sh + (sl - dl);
                }
                solve_lower_in_place(lh, n, &mut res);
                for d in 0..n {
                    x[d] += res[d];
                }
            }
            x
        };
        for i in 0..m {
            let a_row = &prob.a_ineq[i * n..(i + 1) * n];
            let au_row = &au[i * n..(i + 1) * n];
            let mut res = vec![0.0f64; n];
            for d in 0..n {
                let (dh, dl) = eft_dot(&lh[d * n..=d * n + d], &au_row[..=d]);
                let (sh, sl) = two_sum(a_row[d], -dh);
                res[d] = sh + (sl - dl);
            }
            let exact_da = solve_lh_ref(&res);
            let exact_rel = exact_da.iter().map(|v| v * v).sum::<f64>().sqrt() / pre.a_u_norms[i];
            assert!(
                we.eps_au_row[i] >= exact_rel,
                "cond={cond_target} row {i}: eps_au_row ({:.3e}) < exact ({:.3e})",
                we.eps_au_row[i],
                exact_rel
            );
        }
        // Reference check for u_c:
        let uc = prob.u_shift_c.as_deref().unwrap();
        let mut res_uc = vec![0.0f64; n];
        for d in 0..n {
            let (dh, dl) = eft_dot(&lh[d * n..=d * n + d], &uc[..=d]);
            let (sh, sl) = two_sum(-prob.f_red[d], -dh);
            res_uc[d] = sh + (sl - dl);
        }
        let exact_duc = solve_lh_ref(&res_uc);
        let exact_duc_l2 = exact_duc.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            we.eps_u_c >= exact_duc_l2,
            "cond={cond_target}: eps_u_c ({:.3e}) < exact ({:.3e})",
            we.eps_u_c,
            exact_duc_l2
        );

        // Reference check for E_H = L_H^{-1} (H_red - L_H L_H^T) L_H^{-T}:
        let mut r_h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let (dh, dl) = eft_dot(&lh[i * n..=i * n + j], &lh[j * n..=j * n + j]);
                let (sh, sl) = two_sum(prob.h_red[i * n + j], -dh);
                let val = sh + (sl - dl);
                r_h[i * n + j] = val;
                r_h[j * n + i] = val;
            }
        }
        // Compute E_H columns: first Y[:, j] = L_H^{-1} R_H[:, j], then E_H[i, :]^T = L_H^{-1} Y[i, :]^T.
        let mut y_mat = vec![0.0f64; n * n];
        for j in 0..n {
            let col: Vec<f64> = (0..n).map(|i| r_h[i * n + j]).collect();
            let y_col = solve_lh_ref(&col);
            for i in 0..n {
                y_mat[i * n + j] = y_col[i];
            }
        }
        let mut eh_fro2 = 0.0f64;
        for i in 0..n {
            let row = &y_mat[i * n..(i + 1) * n];
            let e_row = solve_lh_ref(row);
            for v in e_row {
                eh_fro2 += v * v;
            }
        }
        let exact_eh_fro = eh_fro2.sqrt();
        assert!(
            we.eps_h >= exact_eh_fro,
            "cond={cond_target}: eps_h ({:.3e}) < exact ||E_H||_F ({:.3e})",
            we.eps_h,
            exact_eh_fro
        );
    }

    // 2. Fail-closed verification: corrupt `l_h` so ||E_H|| >= 0.1 -> `whiten_err.valid == false`
    //    and `pre.whiten_c_w` falls back to conservative `dim_fac * eps * cond_lh^2`.
    {
        let raw = build_dense_h_raw(6, 4, 2, 1e3, false);
        let mut prob = NormalizedProblem::from_raw(&raw).expect("valid dense problem");
        if let Some(ref mut lh) = prob.l_h {
            lh[0] *= 0.8; // injects ~0.56 relative error into L_H L_H^T vs H_red!
        }
        let ws_tmp = KktWorkspace::new(&prob);
        let pre = &ws_tmp.pre;
        assert!(
            !pre.whiten_err.valid,
            "corrupted L_H with ||E_H|| >= 0.1 must fail closed to whiten_err.valid == false"
        );
        assert!(!pre.whiten_err.c_w_eff.is_finite());
        let dim_fac = 16.0_f64.max((prob.n_red + prob.p_eff) as f64);
        let expected_fallback = dim_fac * f64::EPSILON * prob.cond_l_h * prob.cond_l_h;
        assert!(
            (pre.whiten_c_w(&prob) - expected_fallback).abs() <= 1e-12 * expected_fallback,
            "fail-closed whiten_c_w must fall back to conservative cond_lh^2 bound"
        );
    }

    // 3. `bound_inv_lh_l2_raw` on n = 20 dense signed lower-triangular L_H where a naive M-matrix
    //    inverse explodes exponentially (`~1.9^20`), while exact `|X_hat| r_ub` stays tight & sound.
    {
        let n = 20usize;
        let mut l_mat = vec![0.0f64; n * n];
        for i in 0..n {
            l_mat[i * n + i] = 1.0;
            for j in 0..i {
                // Classic unit-lower matrix `L = I + 0.9 * strict_lower`: `||L^{-1}||_2 < 3`,
                // while a naive M-matrix inverse `|L|^{-1} 1` explodes exponentially as `1.9^n ~ 3.8e5`.
                l_mat[i * n + j] = 0.9;
            }
        }
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f64;
                for c in 0..=i.min(j) {
                    s += l_mat[i * n + c] * l_mat[j * n + c];
                }
                h[i * n + j] = s;
            }
        }
        let raw = make_raw(
            n,
            2,
            1,
            h,
            vec![0.0; n],
            vec![0.0; n],
            vec![1.0; 2 * n],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![-1.0],
            vec![1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("valid n=20 dense problem");
        let ws_tmp = KktWorkspace::new(&prob);
        let pre = &ws_tmp.pre;
        let lh = prob.l_h.as_deref().unwrap();
        assert_eq!(pre.inv_lh_lower.len(), n * n);
        assert!(pre.whiten_err.inv_lh_rho < 1e-10);

        // Compute naive M-matrix inverse norm on r_ub = [1, 1, ..., 1] to verify exponential gap.
        let r_ones = vec![1.0f64; n];
        let mut m_y = vec![0.0f64; n];
        for i in 0..n {
            let mut s = r_ones[i];
            for j in 0..i {
                s += lh[i * n + j].abs() * m_y[j];
            }
            m_y[i] = s / lh[i * n + i];
        }
        let old_m_bound = m_y.iter().map(|v| v * v).sum::<f64>().sqrt();
        let new_bound = bound_inv_lh_l2_raw(
            &prob,
            false,
            &pre.inv_lh_diag,
            pre.inv_lh_fro,
            &pre.inv_lh_lower,
            pre.whiten_err.inv_lh_rho,
            &r_ones,
        );
        assert!(
            new_bound * 100.0 < old_m_bound,
            "new bound ({new_bound:.3e}) must beat old M-matrix bound ({old_m_bound:.3e}) by >100x"
        );

        // Verify strict upper-bound soundness across 20 deterministic signed vectors r with |r| <= r_ub.
        for seed in 0..20usize {
            let mut r_signed = vec![0.0f64; n];
            let mut r_ub = vec![0.0f64; n];
            for i in 0..n {
                let v = (((seed * 31 + i * 17 + 5) % 41) as f64 - 20.0) * 0.1;
                r_signed[i] = v;
                r_ub[i] = v.abs();
            }
            let mut y_exact = r_signed.clone();
            solve_lower_in_place(lh, n, &mut y_exact);
            let y_l2 = y_exact.iter().map(|v| v * v).sum::<f64>().sqrt();
            let bnd = bound_inv_lh_l2_raw(
                &prob,
                false,
                &pre.inv_lh_diag,
                pre.inv_lh_fro,
                &pre.inv_lh_lower,
                pre.whiten_err.inv_lh_rho,
                &r_ub,
            );
            assert!(
                bnd >= y_l2,
                "seed {seed}: bound_inv_lh_l2_raw ({bnd:.6e}) < ||L_H^{{-1}} r||_2 ({y_l2:.6e})"
            );
        }

        // Fail-closed checks: negative r_ub, NaN, and rho >= 0.5.
        let mut r_neg = r_ones.clone();
        r_neg[3] = -1e-6;
        assert!(!bound_inv_lh_l2_raw(
            &prob,
            false,
            &pre.inv_lh_diag,
            pre.inv_lh_fro,
            &pre.inv_lh_lower,
            pre.whiten_err.inv_lh_rho,
            &r_neg,
        )
        .is_finite());
        let mut r_nan = r_ones.clone();
        r_nan[0] = f64::NAN;
        assert!(!bound_inv_lh_l2_raw(
            &prob,
            false,
            &pre.inv_lh_diag,
            pre.inv_lh_fro,
            &pre.inv_lh_lower,
            pre.whiten_err.inv_lh_rho,
            &r_nan,
        )
        .is_finite());
        // rho >= 0.5 falls back safely to `inv_lh_fro * ||r_ub||_2` (still finite & >= new_bound).
        let bnd_rho_bad = bound_inv_lh_l2_raw(
            &prob,
            false,
            &pre.inv_lh_diag,
            pre.inv_lh_fro,
            &pre.inv_lh_lower,
            0.5,
            &r_ones,
        );
        assert!(bnd_rho_bad >= new_bound && bnd_rho_bad.is_finite());
    }
}

#[test]
fn test_dense_h_export_cert_soundness_and_parity() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_polish::{polish_region_for_export, try_certified_tier1_export_bound};
    use crate::kkt_rank1::FactorReusePolicy;
    use crate::prof::PhaseProfiler;
    use empqp_core::lp::CenterVec;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;
    use empqp_verify::verify_solution;

    // 1. Healthy dense H with cond(L_H) = 1e3 (cond(H) = 1e6), n = 6, p = 2, box constraints:
    //    must accept the standard Cholesky path without spurious QR/EFT-IR escalation.
    let n = 6usize;
    let p = 2usize;
    let mut l_mat = vec![0.0f64; n * n];
    for i in 0..n {
        let diag = (1e3_f64).powf(-(i as f64) / ((n - 1) as f64));
        l_mat[i * n + i] = diag;
        for j in 0..i {
            l_mat[i * n + j] = (if (i + j) % 2 == 0 { 0.35 } else { -0.35 }) * diag;
        }
    }
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f64;
            for c in 0..=i.min(j) {
                s += l_mat[i * n + c] * l_mat[j * n + c];
            }
            h[i * n + j] = s;
        }
    }
    // f(theta) = F_th * theta where F_th = L_H * G_u so unconstrained u_shift is O(1).
    let mut f_th = vec![0.0f64; n * p];
    for i in 0..n {
        for t in 0..p {
            let mut s = 0.0f64;
            for c in 0..=i {
                let gu = if (c + t) % 2 == 0 { 0.4 } else { -0.3 };
                s += l_mat[i * n + c] * gu;
            }
            f_th[i * p + t] = s;
        }
    }
    // 2*n whitened-aligned box-like inequalities: +/- (L_H e_i)^T z <= 0.5 + 0.1 * theta_0
    let m = 2 * n;
    let mut a = vec![0.0f64; m * n];
    let mut b = vec![0.5f64; m];
    let mut b_th = vec![0.0f64; m * p];
    for i in 0..n {
        for j in 0..=i {
            a[i * n + j] = l_mat[i * n + j];
            a[(n + i) * n + j] = -l_mat[i * n + j];
        }
        b[i] = 0.35 + 0.05 * (i as f64);
        b[n + i] = 0.35 + 0.05 * (i as f64);
        b_th[i * p + (i % p)] = 0.25;
        b_th[(n + i) * p + ((i + 1) % p)] = -0.25;
    }
    let raw = make_raw(
        n,
        m,
        p,
        h,
        vec![0.0; n],
        f_th,
        a,
        b,
        b_th,
        vec![-1.0; p],
        vec![1.0; p],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid dense problem");
    assert!(prob.cond_l_h >= 500.0 && prob.cond_l_h <= 1e4);
    let mut ws = KktWorkspace::new(&prob);
    assert!(ws.pre.whiten_err.valid);
    assert!(ws.pre.whiten_c_w(&prob) < 1e-12);

    // Verify `FactorReusePolicy::can_export_rank1_child` accepts healthy dense-H even with cond_l_h > 100
    // and rejects high c_w_eff or NaN.
    assert!(FactorReusePolicy::can_export_rank1_child(
        1,
        0.5,
        10.0,
        1e-13,
        1e-13,
        ws.pre.whiten_c_w(&prob)
    ));
    assert!(!FactorReusePolicy::can_export_rank1_child(
        1, 0.5, 10.0, 1e-13, 1e-13, 1e-10
    ));
    assert!(!FactorReusePolicy::can_export_rank1_child(
        1,
        0.5,
        10.0,
        1e-13,
        1e-13,
        f64::NAN
    ));

    // Evaluate an active set directly and verify `try_certified_tier1_export_bound` certifies it!
    let key0 = ActiveSetKey::empty(m);
    let mut prof0 = PhaseProfiler::new();
    let KktEvalResult::Evaluated { sys, cheb, .. } =
        evaluate_active_set(&prob, &key0, 1e-7, &mut ws, &mut prof0, false)
    else {
        panic!("expected unconstrained active set to evaluate on dense H");
    };
    assert!(!sys.used_qr_protection && !sys.used_eft_ir);
    assert!(cheb.r_lower_64 > 1e-3);
    let cert_ub = try_certified_tier1_export_bound(
        &prob,
        &sys,
        &cheb.center,
        cheb.radius,
        cheb.r_lower_64,
        1e-7,
        None,
        &mut ws,
    )
    .expect("dense-H export certifier must accept healthy cond(L_H)=1e3 Tier-1 region!");
    let orig_kkt = ws.check_orig_kkt_at(&prob, &sys, &cheb.center);
    assert!(
        cert_ub <= 5e-10 && cert_ub >= orig_kkt,
        "cert_ub ({cert_ub:.3e}) must be <= 5e-10 and >= actual orig KKT ({orig_kkt:.3e})"
    );

    // 2. Hostile counterexample: perturb `prob.l_h` by 1e-5 (still `< 0.1` so `whiten_err.valid == true`,
    //    with measured `eps_h ~ 2e-5 > 5e-10`). Verify `try_certified_tier1_export_bound` strictly REFUSES
    //    fast certification (`None`) and `polish_region_for_export` escalates & recovers `post_kkt <= 1e-9`!
    {
        let mut prob_bad_lh = NormalizedProblem::from_raw(&raw).expect("valid dense problem");
        if let Some(ref mut lh) = prob_bad_lh.l_h {
            lh[0] *= 1.0 + 1e-5;
        }
        let mut ws_bad = KktWorkspace::new(&prob_bad_lh);
        assert!(
            ws_bad.pre.whiten_err.valid && ws_bad.pre.whiten_err.eps_h >= 1e-5,
            "perturbed L_H must have valid WhitenErrorPrecomp with measured eps_h >= 1e-5 (got {:.3e})",
            ws_bad.pre.whiten_err.eps_h
        );
        let mut prof_bad = PhaseProfiler::new();
        let KktEvalResult::Evaluated {
            sys: mut sys_bad,
            cheb: cheb_bad,
            ..
        } = evaluate_active_set(&prob_bad_lh, &key0, 1e-7, &mut ws_bad, &mut prof_bad, false)
        else {
            panic!("expected unconstrained active set evaluation on perturbed L_H");
        };
        assert!(
            try_certified_tier1_export_bound(
                &prob_bad_lh,
                &sys_bad,
                &cheb_bad.center,
                cheb_bad.radius,
                cheb_bad.r_lower_64,
                1e-7,
                None,
                &mut ws_bad,
            )
            .is_none(),
            "inaccurate Cholesky factor (eps_h ~ 2e-5) MUST be refused by fast export certifier"
        );
        let mut bad_center = CenterVec::from_slice(&cheb_bad.center);
        let mut bad_rad = cheb_bad.radius;
        let mut bad_rl = cheb_bad.r_lower_64;
        let mut bad_lb = false;
        let _ = polish_region_for_export(
            &prob_bad_lh,
            &mut sys_bad,
            &mut bad_center,
            &mut bad_rad,
            &mut bad_rl,
            &mut bad_lb,
            1e-7,
            &mut ws_bad,
        )
        .expect("polish must escalate and recover valid law on perturbed L_H");
        let post_kkt = ws_bad.check_orig_kkt_at(&prob_bad_lh, &sys_bad, &bad_center);
        assert!(
            post_kkt <= 1e-9,
            "post-polish KKT ({post_kkt:.3e}) must be strictly <= 1e-9 after L_H perturbation"
        );
    }

    // 3. Full end-to-end solve + independent verifier (`empqp-verify`): 0 QR, 0 EFT-IR, 0 inward probes!
    let sol = solve_explicit(&raw);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    assert_eq!(
        sol.diagnostics.n_qr_protected, 0,
        "healthy cond(L_H)=1e3 dense H must not escalate to QR"
    );
    assert_eq!(
        sol.diagnostics.n_eft_ir_calls, 0,
        "healthy cond(L_H)=1e3 dense H must not escalate to EFT-IR"
    );
    assert_eq!(sol.diagnostics.inward_probes, 0);
    assert!(sol.diagnostics.max_kkt_residual <= 1e-9);
    verify_solution_kkt_and_online(&raw, &sol, 1e-10);
    let report = verify_solution(&raw, &sol);
    assert!(
        report.passed,
        "dense-H cond(L_H)=1e3 full partition must pass empqp-verify: {:?}",
        report.fail_reasons
    );

    // 4. Large-multiplier cancellation dense-H counterexample:
    //    Two nearly antiparallel active rows (angle ~ 2e-4) under dense H with cond(L_H) ~ 500
    //    produce O(1e4) opposing multipliers cancelling to O(1) u*(theta) while lam_1 approaches 0
    //    near the ball boundary. Verify `try_certified_tier1_export_bound` NEVER falsely certifies
    //    (`None` or strictly >= independent `check_orig_kkt_at` at center & boundary probes), and
    //    full solve passes independent `empqp-verify`!
    {
        let inv_512 = 1.0 / 512.0;
        let h_c = vec![1.0, 0.75, 0.75, 0.75 * 0.75 + inv_512 * inv_512];
        let alpha = 2e-4_f64;
        let c_a = (1.0 - alpha * alpha).sqrt();
        // Nearly opposing unit whitened normals m0 and m1 (`m0 . m1 = -c_a`) so large positive
        // multipliers `lam0 ~ 5e3, lam1 ~ 5e3` cancel to O(1) primal `u*`!
        let m0 = [0.6_f64, 0.8_f64];
        let m1 = [-(0.6 * c_a + 0.8 * alpha), -(0.8 * c_a - 0.6 * alpha)];
        let a0 = [m0[0], 0.75 * m0[0] + inv_512 * m0[1]];
        let a1 = [m1[0], 0.75 * m1[0] + inv_512 * m1[1]];
        // Exact active multipliers: lam_tilde_0(th) = 5e3 + th, lam_tilde_1(th) = 5e3 - 5e3 * (1 - 1e-6) + ...
        // Choose lam0(th) = 5e3 + 2.0 * th, lam1(th) = 5e3 - 2.0 * th on [-1, 1] -> huge opposing multipliers!
        // Plus add a 3rd constraint perpendicular to force non-trivial region & boundary near lam_min.
        let dot01 = m0[0] * m1[0] + m0[1] * m1[1];
        let lam0_c = 5000.0_f64;
        let lam0_t = 2.0_f64;
        let lam1_c = 5000.0_f64;
        let lam1_t = -2.0_f64;
        // w_i = -G lam_tilde => b_i = -(lam_i + dot01 * lam_other)
        let b0_c = -(lam0_c + dot01 * lam1_c);
        let b0_t = -(lam0_t + dot01 * lam1_t);
        let b1_c = -(lam1_c + dot01 * lam0_c);
        let b1_t = -(lam1_t + dot01 * lam0_t);
        let raw_cancel = make_raw(
            2,
            2,
            1,
            h_c,
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![a0[0], a0[1], a1[0], a1[1]],
            vec![b0_c, b1_c],
            vec![b0_t, b1_t],
            vec![-1.0],
            vec![1.0],
        );
        let prob_c = NormalizedProblem::from_raw(&raw_cancel).expect("valid cancel dense problem");
        let mut ws_c = KktWorkspace::new(&prob_c);
        let key_both = ActiveSetKey::empty(2).with_inserted(0).with_inserted(1);
        let mut prof_c = PhaseProfiler::new();
        if let KktEvalResult::Evaluated {
            sys: sys_c,
            cheb: cheb_c,
            ..
        } = evaluate_active_set(&prob_c, &key_both, 1e-7, &mut ws_c, &mut prof_c, false)
        {
            if let Some(ub_c) = try_certified_tier1_export_bound(
                &prob_c,
                &sys_c,
                &cheb_c.center,
                cheb_c.radius,
                cheb_c.r_lower_64,
                1e-7,
                None,
                &mut ws_c,
            ) {
                let r_b = cheb_c.radius.max(cheb_c.r_lower_64).max(0.0);
                let probes = [
                    cheb_c.center[0],
                    (cheb_c.center[0] + 0.99 * r_b).clamp(-1.0, 1.0),
                    (cheb_c.center[0] - 0.99 * r_b).clamp(-1.0, 1.0),
                ];
                for th in probes {
                    let actual = ws_c.check_orig_kkt_at(&prob_c, &sys_c, &[th]);
                    assert!(
                        ub_c >= actual && ub_c <= 5e-10,
                        "large-multiplier dense-H cert_ub ({ub_c:.3e}) must strictly bound actual KKT ({actual:.3e}) at th={th}"
                    );
                }
            }
        }
        let sol_c = solve_explicit(&raw_cancel);
        assert_eq!(sol_c.status, SolveStatus::Solved);
        assert!(sol_c.diagnostics.max_kkt_residual <= 1e-9);
        assert_eq!(sol_c.diagnostics.inward_probes, 0);
        let rep_c = verify_solution(&raw_cancel, &sol_c);
        assert!(
            rep_c.passed,
            "large-multiplier cancellation dense-H problem must pass empqp-verify: {:?}",
            rep_c.fail_reasons
        );
    }
}

#[test]
fn test_extreme_dual_slope_origin_cancel_and_roundtrip_verify() {
    use crate::kkt::{KktSystem, KktWorkspace, RowKind};
    use crate::kkt_polish::eval_ball_metrics_5;
    use empqp_core::problem::NormalizedProblem;
    use empqp_verify::verify_solution;

    // Dense H with two nearly collinear active constraints (angle alpha = 1e-4) and steep
    // parametric forcing so ||F_lam||_2 ~ 1e8, with an active region of radius ~2e-6 centered
    // far from the origin (theta_norm ~ 0.73, domain [-2.5, 2.5]).
    // This reproduces the exact failure mode where:
    //  (a) origin-anchored g_lam loses 6-9 digits of precision at center, AND
    //  (b) even exact f64 center round-trip (~1e-16) * ||F_lam||_2 (~1e8) > 1e-9 * s_d!
    let h = vec![1.0, 0.7, 0.7, 0.5];
    // L_H = [[1, 0], [0.7, sqrt(0.01) = 0.1]]
    let l10 = 0.7_f64;
    let l11 = (0.5_f64 - 0.49_f64).sqrt();
    let alpha = 1e-4_f64;
    let c_a = (1.0 - alpha * alpha).sqrt();
    // Unit whitened rows m0, m1 nearly parallel (dot = +c_a) -> G^{-1} has entries ~ 1/(alpha^2) = 1e8,
    // while opposing dual slopes f_lam0 = +1e8, f_lam1 = -1e8 cancel in A^T F_lam to O(1) primal z!
    let m0 = [1.0_f64, 0.0_f64];
    let m1 = [c_a, alpha];
    // Original rows a_i^T = L_H m_i where L_H = [[1, 0], [l10, l11]]:
    let a0 = [m0[0], l10 * m0[0] + l11 * m0[1]];
    let a1 = [m1[0], l10 * m1[0] + l11 * m1[1]];
    // Target exact multipliers on normalized theta_n in [-1, 1] (theta_orig = 2.5 * theta_n):
    //   lam_0(theta_n) = 1e8 * (theta_n - (0.73 - 2e-6)) >= 0  for theta_n >= 0.73 - 2e-6
    //   lam_1(theta_n) = 1e8 * ((0.73 + 2e-6) - theta_n) >= 0  for theta_n <= 0.73 + 2e-6
    // So active set {0, 1} is an exact interval [0.73 - 2e-6, 0.73 + 2e-6] (center=0.73, r=2e-6)
    // with ||F_lam||_2 = 1e8 and |g_lam| = 7.3e7, while primal RHS b_0, b_1 stay O(100)!
    let slope_n = 1e8_f64;
    let c0 = 0.73_f64;
    let half_w = 2e-6_f64;
    let g_lam0 = -slope_n * (c0 - half_w);
    let f_lam0_n = slope_n;
    let g_lam1 = slope_n * (c0 + half_w);
    let f_lam1_n = -slope_n;
    // Exact w_i = -(G lam)_i => b_i + b_th_i * theta_orig = -(lam_i + (+c_a) * lam_other).
    // Compute in cancellation-free algebraic form:
    //   g_lam0 + c_a * g_lam1 = (g_lam0 + g_lam1) - (1 - c_a) * g_lam1
    let one_m_ca = (alpha * alpha) / (1.0 + c_a);
    let sum_gl = 2.0 * slope_n * half_w; // exact g_lam0 + g_lam1 = 400.0
    let b0 = -(sum_gl - one_m_ca * g_lam1);
    let bth0 = -(one_m_ca * f_lam0_n) / 2.5;
    let b1 = -(sum_gl - one_m_ca * g_lam0);
    let bth1 = -(one_m_ca * f_lam1_n) / 2.5;

    let raw = make_raw(
        2,
        2,
        1,
        h,
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![a0[0], a0[1], a1[0], a1[1]],
        vec![b0, b1],
        vec![bth0, bth1],
        vec![-2.5],
        vec![2.5],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid extreme dual slope problem");
    let mut ws = KktWorkspace::new(&prob);

    // 1) Direct unit check on `eval_ball_metrics_5`: even on a Tier-2 EFT-IR system
    //    (`used_qr_protection = true, used_eft_ir = true`), a tiny +1e-5 origin-anchoring
    //    bias in `g_lam[0]` (leaving `ball_stat_sc << 1e-10`) MUST be caught by the extreme
    //    dual-slope center recovery + round-trip margin check!
    // Exact u*(theta_n) = -a_u^T lam = -(m0 * lam0 + m1 * lam1), z = L_H^{-T} u:
    let g_u0 = -(m0[0] * g_lam0 + m1[0] * g_lam1);
    let g_u1 = -(m0[1] * g_lam0 + m1[1] * g_lam1);
    let f_u0 = -(m0[0] * f_lam0_n + m1[0] * f_lam1_n);
    let f_u1 = -(m0[1] * f_lam0_n + m1[1] * f_lam1_n);
    let g_z1 = g_u1 / l11;
    let g_z0 = g_u0 - l10 * g_z1;
    let f_z1 = f_u1 / l11;
    let f_z0 = f_u0 - l10 * f_z1;
    let sys_biased = KktSystem {
        key: ActiveSetKey::from_indices(2, &[0, 1]),
        active_ineq: vec![0, 1],
        q_rows: 2,
        p_eff: 1,
        a_rows: vec![-1.0, 1.0],
        b_rhs: vec![-(c0 - half_w), c0 + half_w],
        row_err_norm: vec![0.0, 0.0],
        row_raw_grad_norm: vec![slope_n, slope_n],
        row_kinds: vec![RowKind::Dual(0), RowKind::Dual(1)],
        f_z_red: vec![f_z0, f_z1],
        g_z_red: vec![g_z0, g_z1],
        f_lam: vec![f_lam0_n, f_lam1_n],
        // Corrupt g_lam[0] upward by +2e-5 (tiny vs |g_lam0|=7.3e7, yet pushes lam0(c)-r*slope to +2e-5!)
        g_lam: vec![g_lam0 + 2e-5, g_lam1],
        used_qr_protection: true,
        used_eft_ir: true,
        used_nullspace: true,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: 1.0,
        tier1_inv_r_fro: 1.0 / alpha,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: (f_u0 * f_u0 + f_u1 * f_u1).sqrt(),
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::None,
    };
    let m_bias = eval_ball_metrics_5(&prob, &sys_biased, &[c0], half_w + 1e-13, &mut ws)
        .expect("eval_ball_metrics_5 should evaluate");
    assert!(
        m_bias.ball_dual_sc > 5e-10,
        "extreme dual-slope audit must catch biased g_lam / unmargined radius on Tier-2 EFT-IR system (got {m_bias:?})"
    );

    // 2) Full explicit solve + independent zero-trust verification (`verify_solution`):
    //    must emit the thin extreme-slope active set {0, 1} AND pass every KKT/H-rep/gap check!
    let sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "solver max_kkt {} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );
    let mut found_both = false;
    for r in 0..sol.n_regions {
        let s = sol.active_offsets[r] as usize;
        let e = sol.active_offsets[r + 1] as usize;
        if sol.active_indices[s..e] == [0u32, 1u32] {
            found_both = true;
            assert!(
                sol.cheb_radii_norm[r] >= 1e-6 && sol.cheb_radii_norm[r] <= half_w,
                "active set {{0,1}} radius {} outside [1e-6, {half_w}]",
                sol.cheb_radii_norm[r]
            );
        }
    }
    assert!(
        found_both,
        "expected extreme-slope active set {{0, 1}} to be emitted (n_regions={})",
        sol.n_regions
    );
    let rep = verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.kkt_failures == 0 && rep.max_kkt_err <= 1e-9,
        "extreme dual-slope dense-H problem must pass empqp-verify: status={:?} max_kkt={:.3e} reasons={:?}",
        rep.status,
        rep.max_kkt_err,
        rep.fail_reasons
    );
}

#[test]
fn test_export_cert_and_whitening_adversarial_counterexamples() {
    use crate::graph_expand::compute_z_mag_and_dense_backsolve_u_err;
    use crate::kkt::{
        eft_residual_with_err, higham_gamma_kkt, KktSystem, KktWorkspace, RowKind,
        WhitenErrorPrecomp,
    };
    use crate::kkt_mgs_qr::{compute_mgs_comp_bounds_with_whiten, MgsQrScratch};
    use crate::kkt_polish::{
        try_certified_tier1_export_bound, try_clamp_radius_for_high_slope_dual_with_sens,
    };
    use empqp_core::problem::NormalizedProblem;

    // -------------------------------------------------------------------------
    // Non-power-of-2 theta_scale = 3.0 rounding error pushed through
    // dense L_H^{-1} (cond(L_H) ~ 1e6) must NOT be zeroed when theta_center == 0,
    // and must cause `try_certified_tier1_export_bound` to reject `delta_lam / s_d ~ 2e-8`!
    // -------------------------------------------------------------------------
    {
        let l10 = 0.8_f64;
        let l11 = 1e-6_f64;
        // H = L_H L_H^T = [[1, 0.8], [0.8, 0.64 + 1e-12]]
        let h = vec![1.0, l10, l10, l10 * l10 + l11 * l11];
        // Choose raw.f_th so `raw.f_th * 3.0` incurs rounding error in f64 (~0.5*eps*3 ~ 3.3e-16),
        // amplified by L_H^{-1} (entry 1/l11 = 1e6) to ~3.3e-10, and by inv_r_fro ~ 200 to ~6e-8 >> 5e-10!
        let fth_raw = vec![0.1_f64, 0.7_f64];
        // Two active constraints in whitened space with angle 5e-3 (inv_r_fro ~ 280):
        let alpha = 5e-3_f64;
        let c_a = (1.0 - alpha * alpha).sqrt();
        let m0 = [1.0_f64, 0.0_f64];
        let m1 = [c_a, alpha];
        let a0 = [m0[0], l10 * m0[0] + l11 * m0[1]];
        let a1 = [m1[0], l10 * m1[0] + l11 * m1[1]];

        // Compare exact power-of-2 domain [-2, 2] vs non-power-of-2 domain [-3, 3]:
        let raw_p2 = make_raw(
            2,
            2,
            1,
            h.clone(),
            vec![0.0, 0.0],
            fth_raw.clone(),
            vec![a0[0], a0[1], a1[0], a1[1]],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![-2.0],
            vec![2.0],
        );
        let prob_p2 = NormalizedProblem::from_raw(&raw_p2).expect("pow2 prob");
        let ws_p2 = KktWorkspace::new(&prob_p2);
        assert_eq!(
            ws_p2.pre.u_raw_f_th_scale_err_l2, 0.0,
            "exact power-of-2 theta_scale=2.0 must keep zero scale-err overhead"
        );

        let raw_np2 = make_raw(
            2,
            2,
            1,
            h.clone(),
            vec![0.0, 0.0],
            fth_raw.clone(),
            vec![a0[0], a0[1], a1[0], a1[1]],
            vec![-1.0, -1.0],
            vec![0.0, 0.0],
            vec![-3.0],
            vec![3.0],
        );
        let prob_np2 = NormalizedProblem::from_raw(&raw_np2).expect("non-pow2 prob");
        let mut ws_np2 = KktWorkspace::new(&prob_np2);
        assert!(
            ws_np2.pre.u_raw_f_th_scale_err_l2 > 1e-10,
            "non-pow2 theta_scale=3.0 must push scaling error through L_H^-1 (got {:.3e})",
            ws_np2.pre.u_raw_f_th_scale_err_l2
        );
        assert!(
            ws_np2.pre.whiten_err.eps_u_th_fro >= ws_np2.pre.u_raw_f_th_scale_err_l2,
            "whiten_err.eps_u_th_fro ({:.3e}) must cover u_raw_f_th_scale_err_l2 ({:.3e})",
            ws_np2.pre.whiten_err.eps_u_th_fro,
            ws_np2.pre.u_raw_f_th_scale_err_l2
        );
        // Build an exact Tier-1 system whose nominal dual slack at boundary is ~0 so any
        // `shift_r = 1.1 * inv_r_fro * inv_lh_l2 / au_nrm ~ 6e-8` MUST reject certification!
        let inv_r_fro = (1.0 + (1.0 + c_a * c_a) / (alpha * alpha)).sqrt();
        // Choose g_z, f_z matching active rows a0.z = -1, a1.z = -1 (zero primal err) and lam(th) = 1e-3 + 1e-2*(th - 0.5) on B(0.5, 0.1)
        let f_z_0 = [0.0, 0.0];
        let g_z_0 = [-1.0, (-(1.0 - c_a)) / (alpha * l11) + l10 / l11]; // exact enough for stationarity test via direct construction
        let _ = g_z_0;
        let b0_c = a0[0] * 0.0 + a0[1] * 0.0;
        let _ = b0_c;
        // Construct exact feasible system via a0.g_z = b0, a1.g_z = b1 with g_z = [0, 0], f_z = [0, 0], b = [0, 0]:
        let raw_cert = make_raw(
            2,
            2,
            1,
            h,
            vec![0.0, 0.0],
            fth_raw,
            vec![a0[0], a0[1], a1[0], a1[1]],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![-3.0],
            vec![3.0],
        );
        let prob_cert = NormalizedProblem::from_raw(&raw_cert).expect("cert prob");
        let mut ws_cert = KktWorkspace::new(&prob_cert);
        let sys_np2 = KktSystem {
            key: ActiveSetKey::from_indices(2, &[0, 1]),
            active_ineq: vec![0, 1],
            q_rows: 2,
            p_eff: 1,
            a_rows: vec![1.0, -1.0],
            b_rhs: vec![1.0, 1.0],
            row_err_norm: vec![0.0, 0.0],
            row_raw_grad_norm: vec![1.0, 1.0],
            row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
            f_z_red: vec![f_z_0[0], f_z_0[1]],
            g_z_red: vec![0.0, 0.0],
            f_lam: vec![0.0, 0.0],
            // Tight dual boundary: lam0 = 0, lam1 = 0, so any non-zero shift_r > 5e-10 * s_d rejects!
            g_lam: vec![0.0, 0.0],
            used_qr_protection: false,
            used_eft_ir: false,
            used_nullspace: false,
            is_degen_dual: false,
            is_degen_primal: false,
            tier1_gram_amp: 1.0,
            tier1_inv_r_fro: inv_r_fro,
            tier2_a_sigma_min_lb: 0.0,
            f_u_fro: 0.0,
            halfspace_gen: 0,
            psd_max_inact_u_norm: f64::INFINITY,
            psd_max_inact_raw_err: f64::INFINITY,
            psd_inact_dropped_near_const: true,
            ambiguous_radius_kept: false,
            tier1_factor: crate::kkt::CachedTier1Factor::None,
        };
        let cert_np2 = try_certified_tier1_export_bound(
            &prob_cert,
            &sys_np2,
            &[0.5],
            0.1,
            0.1,
            1e-6,
            Some((0.5, 0.0)),
            &mut ws_cert,
        );
        assert!(
            cert_np2.is_none(),
            "non-pow2 theta_scale=3.0 amplified dual shift MUST reject Tier-1 fast cert (got {cert_np2:?})"
        );
        let _ = &mut ws_np2;
    }

    // -------------------------------------------------------------------------
    // NaN fail-closed in `try_certified_tier1_export_bound` and `eft_residual_with_err`
    // and `eft_residual_with_err`.
    // -------------------------------------------------------------------------
    {
        let (r_nan, e_nan) = eft_residual_with_err(1.0, &[f64::NAN], &[0.0]);
        assert!(
            !r_nan.is_finite() && !e_nan.is_finite(),
            "eft_residual_with_err must fail closed on NaN * 0 (got {r_nan}, {e_nan})"
        );
        let raw_ok = make_raw(
            2,
            1,
            1,
            vec![1.0, 0.4, 0.4, 1.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0],
            vec![0.0],
            vec![-1.0],
            vec![1.0],
        );
        let prob_ok = NormalizedProblem::from_raw(&raw_ok).expect("valid ok prob");
        let mut ws_ok = KktWorkspace::new(&prob_ok);
        let base_sys = KktSystem {
            key: ActiveSetKey::from_indices(1, &[0]),
            active_ineq: vec![0],
            q_rows: 2,
            p_eff: 1,
            a_rows: vec![1.0, -1.0],
            b_rhs: vec![1.0, 1.0],
            row_err_norm: vec![0.0, 0.0],
            row_raw_grad_norm: vec![1.0, 1.0],
            row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
            f_z_red: vec![0.0, 0.0],
            g_z_red: vec![0.0, 0.0],
            f_lam: vec![0.0],
            g_lam: vec![1.0],
            used_qr_protection: false,
            used_eft_ir: false,
            used_nullspace: false,
            is_degen_dual: false,
            is_degen_primal: false,
            tier1_gram_amp: 1.0,
            tier1_inv_r_fro: 1.0,
            tier2_a_sigma_min_lb: 0.0,
            f_u_fro: 0.0,
            halfspace_gen: 0,
            psd_max_inact_u_norm: f64::INFINITY,
            psd_max_inact_raw_err: f64::INFINITY,
            psd_inact_dropped_near_const: true,
            ambiguous_radius_kept: false,
            tier1_factor: crate::kkt::CachedTier1Factor::None,
        };
        assert!(
            try_certified_tier1_export_bound(
                &prob_ok,
                &base_sys,
                &[0.0],
                0.5,
                0.5,
                1e-6,
                Some((1.0, 0.0)),
                &mut ws_ok
            )
            .is_some(),
            "clean baseline dense-H system must certify"
        );
        for case in 0..3 {
            let mut bad = base_sys.clone();
            match case {
                0 => bad.g_lam[0] = f64::NAN,
                1 => bad.f_lam[0] = f64::NAN,
                _ => bad.g_z_red[0] = f64::NAN,
            }
            let res = try_certified_tier1_export_bound(
                &prob_ok,
                &bad,
                &[0.0],
                0.5,
                0.5,
                1e-6,
                Some((1.0, 0.0)),
                &mut ws_ok,
            );
            assert!(
                res.is_none(),
                "NaN injection case {case} must strictly return None (got {res:?})"
            );
        }
    }

    // -------------------------------------------------------------------------
    // `try_clamp_radius_for_high_slope_dual` must NEVER demote to thin
    // (`r_safe < r_cut`), NEVER hide > max_rt_clamp dual errors, and MUST set
    // `is_radius_lower_bound = true` on valid sub-picometer quantization clamp.
    // -------------------------------------------------------------------------
    {
        let h = vec![1.0, 0.7, 0.7, 0.5];
        let l10 = 0.7_f64;
        let l11 = (0.5_f64 - 0.49_f64).sqrt();
        let alpha = 1e-4_f64;
        let c_a = (1.0 - alpha * alpha).sqrt();
        let m0 = [1.0_f64, 0.0_f64];
        let m1 = [c_a, alpha];
        let a0 = [m0[0], l10 * m0[0] + l11 * m0[1]];
        let a1 = [m1[0], l10 * m1[0] + l11 * m1[1]];
        let slope_n = 1e8_f64;
        let c0 = 0.73_f64;
        let half_w = 2e-6_f64;
        let g_lam0 = -slope_n * (c0 - half_w);
        let g_lam1 = slope_n * (c0 + half_w);
        let one_m_ca = (alpha * alpha) / (1.0 + c_a);
        let sum_gl = 2.0 * slope_n * half_w;
        let b0 = -(sum_gl - one_m_ca * g_lam1);
        let bth0 = -(one_m_ca * slope_n) / 2.5;
        let b1 = -(sum_gl - one_m_ca * g_lam0);
        let bth1 = -(one_m_ca * (-slope_n)) / 2.5;
        let raw_hs = make_raw(
            2,
            2,
            1,
            h,
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![a0[0], a0[1], a1[0], a1[1]],
            vec![b0, b1],
            vec![bth0, bth1],
            vec![-2.5],
            vec![2.5],
        );
        let prob_hs = NormalizedProblem::from_raw(&raw_hs).expect("valid high slope prob");
        let g_u0 = -(m0[0] * g_lam0 + m1[0] * g_lam1);
        let g_u1 = -(m0[1] * g_lam0 + m1[1] * g_lam1);
        let f_u0 = -(m0[0] * slope_n + m1[0] * (-slope_n));
        let f_u1 = -(m0[1] * slope_n + m1[1] * (-slope_n));
        let g_z1 = g_u1 / l11;
        let g_z0 = g_u0 - l10 * g_z1;
        let f_z1 = f_u1 / l11;
        let f_z0 = f_u0 - l10 * f_z1;
        let sys_hs = KktSystem {
            key: ActiveSetKey::from_indices(2, &[0, 1]),
            active_ineq: vec![0, 1],
            q_rows: 2,
            p_eff: 1,
            a_rows: vec![-1.0, 1.0],
            b_rhs: vec![-(c0 - half_w), c0 + half_w],
            row_err_norm: vec![0.0, 0.0],
            row_raw_grad_norm: vec![slope_n, slope_n],
            row_kinds: vec![RowKind::Dual(0), RowKind::Dual(1)],
            f_z_red: vec![f_z0, f_z1],
            g_z_red: vec![g_z0, g_z1],
            f_lam: vec![slope_n, -slope_n],
            g_lam: vec![g_lam0, g_lam1],
            used_qr_protection: true,
            used_eft_ir: true,
            used_nullspace: true,
            is_degen_dual: false,
            is_degen_primal: false,
            tier1_gram_amp: 1.0,
            tier1_inv_r_fro: 1.0 / alpha,
            tier2_a_sigma_min_lb: 0.0,
            f_u_fro: (f_u0 * f_u0 + f_u1 * f_u1).sqrt(),
            halfspace_gen: 0,
            psd_max_inact_u_norm: f64::INFINITY,
            psd_max_inact_raw_err: f64::INFINITY,
            psd_inact_dropped_near_const: true,
            ambiguous_radius_kept: false,
            tier1_factor: crate::kkt::CachedTier1Factor::None,
        };
        // (a) r_safe < r_cut: must return false (never demote / drop region!)
        let (mut rad_a, mut rl_a, mut lb_a, mut rb_a) = (half_w, half_w, false, half_w);
        assert!(
            !try_clamp_radius_for_high_slope_dual_with_sens(
                &prob_hs,
                &sys_hs,
                &[c0],
                &mut rad_a,
                &mut rl_a,
                &mut lb_a,
                &mut rb_a,
                half_w - 1e-16,
                0.0,
                None,
                None,
                0.0,
            ),
            "clamp dropping below r_cut must return false (never demote)"
        );
        assert_eq!(rad_a, half_w);
        assert!(!lb_a);
        // (b) Violation > max_rt_clamp (5e-11 >> 1e-12): must refuse to mask real law error
        let (mut rad_b, mut rl_b, mut lb_b, mut rb_b) =
            (half_w + 5e-11, half_w + 5e-11, false, half_w + 5e-11);
        assert!(
            !try_clamp_radius_for_high_slope_dual_with_sens(
                &prob_hs,
                &sys_hs,
                &[c0],
                &mut rad_b,
                &mut rl_b,
                &mut lb_b,
                &mut rb_b,
                1e-6,
                0.0,
                None,
                None,
                0.0,
            ),
            "> max_rt_clamp dual violation must NOT be masked by clamp"
        );
        assert!(!lb_b);
        // (c) Valid sub-picometer export quantization clamp: must shrink and set is_radius_lower_bound = true
        let (mut rad_c, mut rl_c, mut lb_c, mut rb_c) = (half_w, half_w, false, half_w);
        assert!(
            try_clamp_radius_for_high_slope_dual_with_sens(
                &prob_hs,
                &sys_hs,
                &[c0],
                &mut rad_c,
                &mut rl_c,
                &mut lb_c,
                &mut rb_c,
                1e-6,
                0.0,
                None,
                None,
                0.0,
            ),
            "valid sub-picometer quantization clamp must succeed"
        );
        assert!(rad_c < half_w && rad_c >= 1e-6 && (half_w - rad_c) <= 1e-12);
        assert!(
            lb_c,
            "successful clamp must set is_radius_lower_bound = true"
        );
        assert_eq!(rb_c, rad_c);
    }

    // -------------------------------------------------------------------------
    // `compute_mgs_comp_bounds_with_whiten` inactive-row and off-triangular whitening bounds
    // `eps_au_max * (u_box_l2 + err_u_l2)` term (k=1 2x underbound) AND full-matrix
    // off-triangular whitening coupling (`k=2, alpha=3e-4`).
    // -------------------------------------------------------------------------
    {
        // Case A: k = 1, n_red = 2, eps_h = 0, eps_au_max = 1e-6, u_box_l2 = 1, lam_box_l1 = 1
        let mut mgs1 = MgsQrScratch {
            q: vec![1.0, 0.0],
            r: vec![1.0],
            rinv: vec![1.0],
            z_box: vec![1.0],
            ..MgsQrScratch::default()
        };
        let mut we1 = WhitenErrorPrecomp::invalid();
        we1.valid = true;
        we1.eps_h = 0.0;
        we1.eta_h = 0.0;
        we1.eps_au_max = 1e-6;
        we1.eps_rhs = 1e-15;
        we1.c_w_eff = 1e-6;
        let mut err_lam1 = Vec::new();
        let mut err_u1 = Vec::new();
        let mut u_box1 = Vec::new();
        let (_, _, dense_u_err1) = compute_mgs_comp_bounds_with_whiten(
            &mut mgs1,
            false,
            1.0,
            Some(&we1),
            &[1.0, 0.0],
            &[1.0],
            0.0,
            &[0],
            &[0.0],
            &[1.0],
            &[0.0, 0.0],
            &[-1.0, 0.0],
            2,
            1,
            &mut err_lam1,
            &mut err_u1,
            &mut u_box1,
        )
        .expect("k=1 MGS bounds should succeed");
        assert!(
            dense_u_err1 >= 2.0 * we1.eps_au_max,
            "dense_u_err ({dense_u_err1:.3e}) must cover BOTH u_box_l2 and lam_box_l1 (>= {:.3e})",
            2.0 * we1.eps_au_max
        );

        // Case B: k = 2, alpha = 3e-4, full-matrix whitening coupling (|R^{-1}| * k * eps_au_max >= 0.5)
        let alpha = 3e-4_f64;
        let c_a = (1.0 - alpha * alpha).sqrt();
        let mut mgs2 = MgsQrScratch {
            q: vec![1.0, 0.0, 0.0, 1.0],
            r: vec![1.0, c_a, 0.0, alpha],
            rinv: vec![1.0, -c_a / alpha, 0.0, 1.0 / alpha],
            z_box: vec![1.0, 1.0],
            ..MgsQrScratch::default()
        };
        let a_u2 = vec![1.0, 0.0, c_a, alpha];
        let mut we2 = WhitenErrorPrecomp::invalid();
        we2.valid = true;
        we2.eps_h = 0.0;
        we2.eta_h = 0.0;
        // ||R^{-1}||_inf * (k * eps_au_max) = ((1 + c_a)/alpha) * (2 * 1e-4) ~ 1.33 >= 0.5 => MUST reject (None)!
        we2.eps_au_max = 1e-4;
        we2.eps_rhs = 1e-15;
        we2.c_w_eff = 1e-4;
        let mut err_lam2 = Vec::new();
        let mut err_u2 = Vec::new();
        let mut u_box2 = Vec::new();
        let res_non_contract = compute_mgs_comp_bounds_with_whiten(
            &mut mgs2,
            false,
            1.0,
            Some(&we2),
            &a_u2,
            &[1.0, 1.0],
            0.0,
            &[0, 1],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[-1.0, -1.0],
            2,
            1,
            &mut err_lam2,
            &mut err_u2,
            &mut u_box2,
        );
        assert!(
            res_non_contract.is_none(),
            "full-matrix whitening off-triangular coupling m_rt_inf >= 0.5 MUST return None (got {res_non_contract:?})"
        );
        // Smaller eps_au_max = 1e-5 gives m_rt_inf ~ 0.133 < 0.5 and must produce a larger 2nd-order bound
        // than the zero-coupling case (confirming `whiten_full_eps * err_z0_l1` and `err_l0_l1` are active).
        we2.eps_au_max = 1e-5;
        we2.c_w_eff = 1e-5;
        let res_tight = compute_mgs_comp_bounds_with_whiten(
            &mut mgs2,
            false,
            1.0,
            Some(&we2),
            &a_u2,
            &[1.0, 1.0],
            0.0,
            &[0, 1],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[-1.0, -1.0],
            2,
            1,
            &mut err_lam2,
            &mut err_u2,
            &mut u_box2,
        )
        .expect("m_rt_inf ~ 0.133 < 0.5 should return Some");
        let _ = res_tight;
        assert!(
            err_lam2[0] > 1e-2 / alpha && err_lam2[1] > 0.0,
            "off-triangular whitening amplification must propagate into err_lam2={err_lam2:?}"
        );
    }

    // -------------------------------------------------------------------------
    // `compute_z_mag_and_dense_backsolve_u_err` cross-column cancellation
    // where `z_red_out = g_z + F_z * th_out == [0, 0]` must still bound back-solve
    // error via `z_mag = |g_z| + |F_z||th_out|`.
    // -------------------------------------------------------------------------
    {
        let l10 = 0.8_f64;
        let l11 = 1e-4_f64;
        let h = vec![1.0, l10, l10, l10 * l10 + l11 * l11];
        let raw_cc = make_raw(
            2,
            1,
            1,
            h,
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0],
            vec![0.0],
            vec![-1.0],
            vec![1.0],
        );
        let prob_cc = NormalizedProblem::from_raw(&raw_cc).expect("valid cc prob");
        let ws_cc = KktWorkspace::new(&prob_cc);
        let mut sys_mat = KktSystem::empty(ActiveSetKey::empty(1), 1);
        sys_mat.g_z_red = vec![1e6, -1e6];
        sys_mat.f_z_red = vec![-1e6, 1e6];
        let mut z_mag = [0.0f64; 2];
        let (z_out_l2, z_bs) = compute_z_mag_and_dense_backsolve_u_err(
            &prob_cc,
            &ws_cc.pre,
            &sys_mat,
            &[1.0],
            &[0.0, 0.0],
            true,
            &mut z_mag,
        );
        assert_eq!(z_mag, [2e6, 2e6]);
        assert!(z_out_l2 > 2.8e6);
        let expected_floor = higham_gamma_kkt(4) * (2e6_f64 * (1.0 + l10));
        assert!(
            z_bs >= expected_floor,
            "cross-column cancelled z_red_out==0 must yield z_bs ({z_bs:.3e}) >= {expected_floor:.3e}"
        );
        // Non-materialized single-point parent_cache branch uses z_red_out directly:
        let sys_unmat = KktSystem::empty(ActiveSetKey::empty(1), 1);
        let (z_l2_unmat, z_bs_unmat) = compute_z_mag_and_dense_backsolve_u_err(
            &prob_cc,
            &ws_cc.pre,
            &sys_unmat,
            &[1.0],
            &[0.0, 0.0],
            true,
            &mut z_mag,
        );
        assert_eq!(z_l2_unmat, 0.0);
        assert_eq!(z_bs_unmat, 0.0);
    }
}

#[test]
fn test_k_th_extreme_polytope_solve_and_non_unit_fail_closed() {
    use crate::kkt::{append_domain_poly_rows, KktSystem, KktWorkspace};
    use crate::kkt_polish::{min_slack_and_max_err_on_sys, sys_rows_are_unit};
    use empqp_core::problem::NormalizedProblem;

    // 1a. Overflow/underflow-safe unitization at `1e200` / `1e-200` + `1e8` center-shift cancellation
    //     on `NormalizedProblem`, `KktSystem`, `sys_rows_are_unit`, and `min_slack_and_max_err_on_sys`.
    let mut raw_ext = make_raw(
        2,
        4,
        2,
        vec![3.0, 0.5, 0.5, 2.5],
        vec![0.1, -0.2],
        vec![0.4, 0.4, -0.3, -0.3], // orthogonal to [1e8, -1e8] so F_orig * theta_center == 0!
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.6, 0.6, 0.6, 0.6],
        vec![0.0; 8],
        vec![1e8 - 0.3, -1e8 - 0.7],
        vec![1e8 + 0.3, -1e8 + 0.7],
    );
    raw_ext.k_th = 3;
    // Column-major (p x k_th):
    // c=0: th0 + th1 <= 0.4  (cancels 1e8 - 1e8 -> exact 0.4!)
    // c=1: 1e200 * (th0 + th1) <= 0.45e200  (overflow-safe L2)
    // c=2: -1e-200 * (th0 + th1) <= 0.45e-200  (underflow-safe L2)
    raw_ext.ath = vec![
        1.0, 1e200, -1e-200, // j = 0
        1.0, 1e200, -1e-200, // j = 1
    ];
    raw_ext.bth = vec![0.4, 0.45e200, 0.45e-200];

    let prob = NormalizedProblem::from_raw(&raw_ext).expect("normalize extreme k_th");
    assert_eq!(prob.k_th_norm, 3);
    assert!(prob.a_th_norm_is_unit);
    assert!(
        sys_rows_are_unit(&prob),
        "normal k_th > 0 strict convex QP must unlock sys_rows_are_unit"
    );
    for c in 0..3 {
        let row = &prob.a_th_norm[c * 2..(c + 1) * 2];
        let nrm = (row[0] * row[0] + row[1] * row[1]).sqrt();
        assert!((nrm - 1.0).abs() <= 1e-12, "row {c} norm={nrm}");
        assert!(prob.b_th_norm[c].is_finite() && prob.b_th_norm[c] > 0.0);
        assert!(prob.b_th_norm_err[c].is_finite() && prob.b_th_norm_err[c] >= 0.0);
    }

    // 1b. End-to-end solve + independent `empqp-verify` on huge `theta_center = [1e8, -1e8]`,
    //     non-pow2 `theta_scale = [0.3, 0.7]`, and wide-scale `a_th` (`1e50`, `1e-10`) within
    //     `empqp-verify`'s naive `f64` norm range.
    let mut raw_ver = raw_ext.clone();
    raw_ver.ath = vec![
        1.0, 1e50, -1e-10, // j = 0
        1.0, 1e50, -1e-10, // j = 1
    ];
    raw_ver.bth = vec![0.4, 0.45e50, 0.45e-10];
    let sol = solve_with_settings(&raw_ver, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 1);
    let rep = empqp_verify::verify_solution(&raw_ver, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "extreme k_th verify failed: passed={} kkt={:.3e} reasons={:?}",
        rep.passed,
        rep.max_kkt_err,
        rep.fail_reasons
    );

    // 2. Corrupted non-unit `a_th_norm` row fail-closed: `a_th_norm_is_unit == false` disables unit path
    //    and non-unit slack evaluator divides by row norm properly.
    let mut prob_bad = prob.clone();
    prob_bad.a_th_norm[0] *= 2.5;
    prob_bad.a_th_norm[1] *= 2.5;
    prob_bad.b_th_norm[0] *= 2.5;
    prob_bad.a_th_norm_is_unit = false;
    assert!(!sys_rows_are_unit(&prob_bad));
    let mut sys = KktSystem::empty(ActiveSetKey::empty(prob_bad.m_ineq), prob_bad.p_eff);
    append_domain_poly_rows(
        &prob_bad,
        &mut sys.a_rows,
        &mut sys.b_rhs,
        &mut sys.row_err_norm,
        &mut sys.row_kinds,
    );
    sys.q_rows = sys.b_rhs.len();
    let (s_nonunit, e_nonunit) = min_slack_and_max_err_on_sys(false, &sys, &[0.0, 0.0]);
    let (s_orig, _) = {
        let mut sys_ok = KktSystem::empty(ActiveSetKey::empty(prob.m_ineq), prob.p_eff);
        append_domain_poly_rows(
            &prob,
            &mut sys_ok.a_rows,
            &mut sys_ok.b_rhs,
            &mut sys_ok.row_err_norm,
            &mut sys_ok.row_kinds,
        );
        sys_ok.q_rows = sys_ok.b_rhs.len();
        min_slack_and_max_err_on_sys(true, &sys_ok, &[0.0, 0.0])
    };
    assert!(
        (s_nonunit - s_orig).abs() <= 1e-14,
        "non-unit fallback slack {s_nonunit:.15e} must match unit slack {s_orig:.15e}"
    );
    assert!(e_nonunit >= 4e-15 && e_nonunit.is_finite());

    // 3. NaN `b_th_norm_err` must fail closed to `INFINITY` in `append_domain_poly_rows` & `min_slack`.
    let mut prob_nan = prob.clone();
    prob_nan.b_th_norm_err[0] = f64::NAN;
    let mut sys_nan = KktSystem::empty(ActiveSetKey::empty(prob_nan.m_ineq), prob_nan.p_eff);
    append_domain_poly_rows(
        &prob_nan,
        &mut sys_nan.a_rows,
        &mut sys_nan.b_rhs,
        &mut sys_nan.row_err_norm,
        &mut sys_nan.row_kinds,
    );
    sys_nan.q_rows = sys_nan.b_rhs.len();
    assert!(!sys_nan.row_err_norm[0].is_finite());
    let (_, e_nan) = min_slack_and_max_err_on_sys(true, &sys_nan, &[0.0, 0.0]);
    assert!(e_nan.is_infinite());
    let _ = KktWorkspace::new(&prob);
}

#[test]
fn test_n_eq_high_lam_eq_complementarity_nonpow2_and_redundant() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_polish::{
        min_slack_and_max_err_on_sys, polish_region_for_export, sys_rows_are_unit,
        try_certified_tier1_export_bound,
    };
    use crate::prof::PhaseProfiler;
    use empqp_core::lp::ChebStatus;
    use empqp_core::problem::NormalizedProblem;

    // -------------------------------------------------------------------------
    // A. High `||lam_eq|| ~ 1e8` equality complementarity red-line test!
    //    Equality `1e-8 * z0 + 1e-8 * z1 = 0` with `f = [1, 1, 0]`, `H = I` has
    //    `||lam_eq|| ~ 1e8` while `s_d ~ 3`, `s_p ~ 2`.
    // -------------------------------------------------------------------------
    let mut raw_hi = make_raw(
        3,
        5,
        2,
        vec![2.0, 0.2, 0.0, 0.2, 2.0, 0.1, 0.0, 0.1, 2.0],
        vec![1.0, 1.0, -0.2],
        vec![0.1, -0.1, 0.1, 0.1, 0.4, -0.3],
        vec![
            1e-8, 1e-8, 0.0, // row 0: equality with tiny norm -> ||lam_eq|| ~ 1e8!
            1.0, 0.0, 0.0, // row 1
            -1.0, 0.0, 0.0, // row 2
            0.0, 0.0, 1.0, // row 3
            0.0, 0.0, -1.0, // row 4
        ],
        vec![0.0, 0.5, 0.5, 0.4, 0.4],
        vec![0.0, 0.0, 0.2, -0.1, 0.1, 0.2, 0.2, 0.1, -0.1, 0.2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_hi.n_eq = 1;
    raw_hi.eq = vec![0];

    let sol_hi = solve_with_settings(&raw_hi, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol_hi.status, SolveStatus::Solved);
    let rep_hi = empqp_verify::verify_solution(&raw_hi, &sol_hi);
    assert!(
        rep_hi.passed && rep_hi.max_kkt_err <= 1e-9,
        "high ||lam_eq|| clean solve must pass independent verify: kkt={:.3e} reasons={:?}",
        rep_hi.max_kkt_err,
        rep_hi.fail_reasons
    );

    // Hostile perturbation: inject `1e-5` shift in `z0_const[0]` -> primal residual is only `1e-13`,
    // YET equality complementarity `|lam_eq * resid| / (s_p * s_d) ~ 1e8 * 1e-13 / 6 ~ 1.6e-6 >> 1e-9`!
    // BOTH `try_certified_tier1_export_bound` AND `polish_region_for_export` MUST reject!
    let mut prob_hi_bad = NormalizedProblem::from_raw(&raw_hi).expect("norm hi");
    prob_hi_bad.z0_const[0] += 1e-5;
    let mut ws_hi_bad = KktWorkspace::new(&prob_hi_bad);
    let eq_bad = ws_hi_bad.pre.eq.as_ref().expect("eq precomp");
    assert!(
        eq_bad.eq_prim_c_inf >= 5e-14 && eq_bad.eq_pinv_fro >= 5e7,
        "EqPrecomp must detect eq_prim_c_inf={:.3e} and eq_pinv_fro={:.3e}",
        eq_bad.eq_prim_c_inf,
        eq_bad.eq_pinv_fro
    );
    let mut prof = PhaseProfiler::new();
    let KktEvalResult::Evaluated { mut sys, cheb, .. } = evaluate_active_set(
        &prob_hi_bad,
        &ActiveSetKey::empty(prob_hi_bad.m_ineq),
        1e-6,
        &mut ws_hi_bad,
        &mut prof,
        false,
    ) else {
        panic!("expected Evaluated on unconstrained key");
    };
    assert_eq!(cheb.status, ChebStatus::Optimal);
    let se = min_slack_and_max_err_on_sys(sys_rows_are_unit(&prob_hi_bad), &sys, &cheb.center);
    let r_nom = cheb.radius.min(se.0);
    assert!(
        try_certified_tier1_export_bound(
            &prob_hi_bad,
            &sys,
            &cheb.center,
            r_nom,
            cheb.r_lower_64.min(r_nom),
            1e-6,
            Some(se),
            &mut ws_hi_bad,
        )
        .is_none(),
        "RED-LINE VIOLATION: high ||lam_eq|| equality complementarity (> 1e-6) MUST be rejected by fast Tier-1 cert!"
    );
    let mut c_mut = cheb.center.clone();
    let mut r_mut = r_nom;
    let mut rl_mut = cheb.r_lower_64.min(r_nom);
    let mut lb_mut = false;
    let pol_res = polish_region_for_export(
        &prob_hi_bad,
        &mut sys,
        &mut c_mut,
        &mut r_mut,
        &mut rl_mut,
        &mut lb_mut,
        1e-6,
        &mut ws_hi_bad,
    );
    assert!(
        pol_res.is_err(),
        "polish_region_for_export MUST fail closed on corrupted z0_const violating equality complementarity, got {pol_res:?}"
    );

    // -------------------------------------------------------------------------
    // B. Non-power-of-2 `theta_scale = [0.3, 0.7]`, non-zero `theta_center = [0.1, 0.2]`,
    //    dense H + 2 equalities + 8 inequalities: fast cert must accept clean regions AND
    //    its `fast_ub` must upper-bound exact original-coordinate KKT across the ball.
    // -------------------------------------------------------------------------
    let mut raw_eq = make_raw(
        5,
        10,
        2,
        vec![
            4.0, 0.5, -0.3, 0.2, 0.1, 0.5, 3.5, 0.4, -0.2, 0.2, -0.3, 0.4, 5.0, 0.3, -0.1, 0.2,
            -0.2, 0.3, 3.0, 0.4, 0.1, 0.2, -0.1, 0.4, 4.5,
        ],
        vec![0.2, -0.3, 0.1, -0.2, 0.15],
        vec![1.1, -0.4, -0.5, 0.9, 0.6, 0.8, -0.7, 0.5, 0.9, -0.6],
        vec![
            // 2 full-row-rank equalities (rows 0, 1):
            1.0, 0.5, -0.5, 0.0, 0.2, 0.0, 1.0, 0.3, -0.4, 0.5,
            // 8 inequalities (rows 2..10):
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0,
        ],
        vec![0.1, -0.05, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
        vec![
            0.3, -0.2, -0.2, 0.4, // equality parametric RHS
            0.1, -0.05, -0.1, 0.1, 0.05, 0.1, -0.05, -0.1, 0.1, 0.05, -0.1, 0.05, 0.05, -0.1,
            -0.05, 0.1,
        ],
        vec![-0.2, -0.5],
        vec![0.4, 0.9],
    );
    raw_eq.n_eq = 2;
    raw_eq.eq = vec![0, 1];

    let prob_eq = NormalizedProblem::from_raw(&raw_eq).expect("norm eq");
    assert_eq!(prob_eq.rank_eq, 2);
    assert_eq!(prob_eq.n_red, 3);
    assert!(!prob_eq.all_free_theta_scale_pow2);
    let mut ws_eq = KktWorkspace::new(&prob_eq);
    let eq_pre = ws_eq.pre.eq.as_ref().expect("eq precomp present");
    assert!(eq_pre.valid, "well-conditioned full-rank eq must be valid");
    assert!(eq_pre.eq_qr_rcond > 0.1 && eq_pre.eq_pinv_fro.is_finite());
    assert!(
        ws_eq.cache.clause_cache.is_enabled(),
        "Farkas clause cache should be enabled when eq drift is tiny ({:.3e})",
        eq_pre.eq_farkas_drift
    );

    let mut certified = 0usize;
    for bits in 0u64..(1u64 << prob_eq.m_ineq) {
        if bits.count_ones() as usize > prob_eq.n_red {
            continue;
        }
        let key = ActiveSetKey::U64(bits);
        let KktEvalResult::Evaluated { sys, cheb, .. } =
            evaluate_active_set(&prob_eq, &key, 1e-6, &mut ws_eq, &mut prof, false)
        else {
            continue;
        };
        if cheb.status != ChebStatus::Optimal || cheb.radius < 1e-6 {
            continue;
        }
        let se = min_slack_and_max_err_on_sys(sys_rows_are_unit(&prob_eq), &sys, &cheb.center);
        let r_nom = cheb.radius.min(se.0);
        if r_nom < 1e-6 {
            continue;
        }
        if let Some(ub) = try_certified_tier1_export_bound(
            &prob_eq,
            &sys,
            &cheb.center,
            r_nom,
            cheb.r_lower_64.min(r_nom),
            1e-6,
            Some(se),
            &mut ws_eq,
        ) {
            certified += 1;
            assert!(ub <= 5e-10);
            let mut max_orig = ws_eq.check_orig_kkt_at(&prob_eq, &sys, &cheb.center);
            let mut probe = cheb.center.to_vec();
            for t in 0..prob_eq.p_eff {
                for sgn in [-1.0_f64, 1.0_f64] {
                    probe.copy_from_slice(&cheb.center);
                    probe[t] = (probe[t] + sgn * r_nom).clamp(-1.0, 1.0);
                    max_orig = max_orig.max(ws_eq.check_orig_kkt_at(&prob_eq, &sys, &probe));
                }
            }
            assert!(
                max_orig <= ub && max_orig <= 1e-9,
                "bits={bits}: exact orig KKT {max_orig:.3e} exceeded fast_ub {ub:.3e}"
            );
        }
    }
    assert!(
        certified >= 4,
        "expected Tier-1 fast cert to unlock on clean n_eq > 0 problem, got {certified}"
    );
    let sol_eq = solve_with_settings(&raw_eq, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol_eq.status, SolveStatus::Solved);
    assert!(sol_eq.n_regions >= 4);
    let rep_eq = empqp_verify::verify_solution(&raw_eq, &sol_eq);
    assert!(
        rep_eq.passed && rep_eq.max_kkt_err <= 1e-9,
        "n_eq non-pow2 solve verify failed: kkt={:.3e} reasons={:?}",
        rep_eq.max_kkt_err,
        rep_eq.fail_reasons
    );

    // -------------------------------------------------------------------------
    // C. Redundant equalities (`raw.n_eq = 2 > rank_eq = 1`) safe fail-closed fallback!
    // -------------------------------------------------------------------------
    let mut raw_red = make_raw(
        3,
        6,
        2,
        vec![2.0, 0.1, 0.0, 0.1, 2.0, 0.1, 0.0, 0.1, 2.0],
        vec![0.1, -0.2, 0.3],
        vec![0.8, -0.3, -0.4, 0.7, 0.5, 0.6],
        vec![
            1.0, 1.0, 0.0, // row 0: eq
            2.0, 2.0, 0.0, // row 1: redundant 2x row 0!
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        ],
        vec![0.2, 0.4, 0.6, 0.6, 0.6, 0.6],
        vec![
            0.2, -0.1, // row 0
            0.4, -0.2, // row 1: consistent 2x row 0
            0.1, 0.0, 0.0, 0.1, 0.1, -0.1, -0.1, 0.1,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw_red.n_eq = 2;
    raw_red.eq = vec![0, 1];
    let prob_red = NormalizedProblem::from_raw(&raw_red).expect("norm redundant eq");
    assert_eq!(prob_red.raw.n_eq, 2);
    assert_eq!(prob_red.rank_eq, 1);
    let mut ws_red = KktWorkspace::new(&prob_red);
    assert!(!ws_red.pre.eq.as_ref().unwrap().valid);
    assert!(!ws_red.cache.clause_cache.is_enabled());
    if let KktEvalResult::Evaluated { sys, cheb, .. } = evaluate_active_set(
        &prob_red,
        &ActiveSetKey::empty(prob_red.m_ineq),
        1e-6,
        &mut ws_red,
        &mut prof,
        false,
    ) {
        assert!(try_certified_tier1_export_bound(
            &prob_red,
            &sys,
            &cheb.center,
            cheb.radius,
            cheb.r_lower_64,
            1e-6,
            None,
            &mut ws_red,
        )
        .is_none());
    }
    let sol_red = solve_with_settings(&raw_red, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol_red.status, SolveStatus::Solved);
    let rep_red = empqp_verify::verify_solution(&raw_red, &sol_red);
    assert!(
        rep_red.passed && rep_red.max_kkt_err <= 1e-9,
        "redundant eq fallback verify failed: kkt={:.3e} reasons={:?}",
        rep_red.max_kkt_err,
        rep_red.fail_reasons
    );
}

#[test]
fn test_rank_eq_dd_halfspace_assembly_and_verify() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // 4-var, 1-eq (`rank_eq = 1`, `n_red = 3`), 5-ineq, 2-param mpQP with near-collinear active
    // constraints (angle ~ 1e-8) causing severe 53-bit facet cancellation in Tier-2 unless direct
    // 106-bit `Dd` reduced-coordinate halfspace assembly is unlocked for `rank_eq > 0`.
    // 1. At `eps_ang = 1e-4` (above the `O(u / eps_ang^2)` 53-bit reduction floor), direct 106-bit `Dd`
    //    assembly achieves tight certified `row_err_norm < 1e-7` and solves + verifies cleanly.
    let make_near_collinear_eq = |eps_ang: f64| {
        let mut raw = make_raw(
            4,
            6,
            2,
            vec![
                3.0, 0.4, -0.2, 0.0, 0.4, 2.5, 0.3, 0.0, -0.2, 0.3, 4.0, 0.0, 0.0, 0.0, 0.0, 3.5,
            ],
            vec![0.1, -0.2, -6.0, -0.35 - 2.0 * eps_ang],
            vec![
                0.4,
                -0.3,
                -0.3,
                0.4,
                0.5,
                -0.5,
                0.175 - 0.5 * eps_ang,
                -0.175 + 0.5 * eps_ang,
            ],
            vec![
                1.0, 0.5, 0.0, 0.0, // row 0: equality
                0.0, 0.0, 1.0, 0.0, // row 1 (ineq 0)
                0.0, 0.0, 1.0, eps_ang, // row 2 (ineq 1): near-parallel to ineq 0!
                0.0, 0.0, -1.0, 0.0, // row 3 (ineq 2)
                0.0, 0.0, 0.0, 1.0, // row 4 (ineq 3)
                0.0, 0.0, 0.0, -1.0, // row 5 (ineq 4)
            ],
            vec![0.05, 0.2, 0.2 + 0.1 * eps_ang, 0.5, 0.5, 0.5],
            vec![
                0.1,
                -0.1, // eq
                0.2,
                0.1, // ineq 0
                0.2 - 0.05 * eps_ang,
                0.1 + 0.05 * eps_ang, // ineq 1
                -0.1,
                0.1, // ineq 2
                0.1,
                -0.15, // ineq 3
                -0.1,
                0.15, // ineq 4
            ],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        raw.n_eq = 1;
        raw.eq = vec![0];
        raw
    };

    let raw = make_near_collinear_eq(1e-4);
    let prob = NormalizedProblem::from_raw(&raw).expect("norm rank_eq dd");
    assert_eq!(prob.rank_eq, 1);
    assert_eq!(prob.n_red, 3);
    let mut ws = KktWorkspace::new(&prob);
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(&[0, 1]);
    let key = ActiveSetKey::U64(0b11);
    let (dd_sys, dd_laws, dd_infeas) = crate::kkt_dd::dd_solve_and_assemble_tier2_ws(
        &prob, &key, 1e-4, None, &mut ws,
    )
    .expect("106-bit Dd reduced-coordinate halfspace assembly must succeed for rank_eq > 0");
    assert!(!dd_infeas);
    assert!(dd_sys.used_qr_protection && dd_sys.used_eft_ir);
    let max_row_err = dd_sys
        .row_err_norm
        .iter()
        .copied()
        .fold(0.0_f64, crate::kkt::max_fail_closed);
    assert!(
        max_row_err.is_finite() && max_row_err < 1e-7,
        "direct Dd reduced-coord row_err_norm should stay tight at eps_ang=1e-4, got max={max_row_err:.3e}"
    );
    ws.tier2.recycle_laws(dd_laws);
    ws.recycle_sys(dd_sys);

    // 2. At extreme `eps_ang = 1e-7`:
    //    (a) With clean orthonormal `Q_2` (`n_orig + n_eq + k <= 256`), the original
    //        augmented 106-bit DD solve eliminates 53-bit reduction drift (`row_err_norm < 1e-10`).
    //    (b) On the reduced fallback path (triggered e.g. by tiny leaky `Q_2` or `d > 256`),
    //        53-bit reduction drift amplified by `||M_red^{-1}|| ~ 1/eps_ang^2` MUST still be
    //        honestly reported (`>= 1e-4`), NOT hidden!
    let raw_ext = make_near_collinear_eq(1e-7);
    let prob_ext = NormalizedProblem::from_raw(&raw_ext).expect("norm rank_eq dd ext");
    let mut ws_ext = KktWorkspace::new(&prob_ext);
    ws_ext.tier1.active_idx.clear();
    ws_ext.tier1.active_idx.extend_from_slice(&[0, 1]);
    let (dd_sys_ext, dd_laws_ext, dd_inf_ext) =
        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(&prob_ext, &key, 1e-7, None, &mut ws_ext)
            .expect("orig-aug 106-bit DD must succeed cleanly at eps_ang=1e-7");
    assert!(!dd_inf_ext);
    let max_err_ext = dd_sys_ext
        .row_err_norm
        .iter()
        .copied()
        .fold(0.0_f64, crate::kkt::max_fail_closed);
    assert!(
        max_err_ext.is_finite() && max_err_ext < 1e-10,
        "orig-aug 106-bit DD at eps_ang=1e-7 must eliminate 53-bit reduction drift, got {max_err_ext:.3e}"
    );
    ws_ext.tier2.recycle_laws(dd_laws_ext);
    ws_ext.recycle_sys(dd_sys_ext);

    let mut prob_ext_red = prob_ext.clone();
    prob_ext_red.nullspace_z[0] += 1e-10; // force reduced fallback (`z_leak_beta > 1e-11`)
    let mut ws_ext_red = KktWorkspace::new(&prob_ext_red);
    ws_ext_red.tier1.active_idx.clear();
    ws_ext_red.tier1.active_idx.extend_from_slice(&[0, 1]);
    if let Some((dd_sys_r, dd_laws_r, dd_inf_r)) = crate::kkt_dd::dd_solve_and_assemble_tier2_ws(
        &prob_ext_red,
        &key,
        1e-7,
        None,
        &mut ws_ext_red,
    ) {
        assert!(!dd_inf_r);
        let max_err_r = dd_sys_r
            .row_err_norm
            .iter()
            .copied()
            .fold(0.0_f64, crate::kkt::max_fail_closed);
        assert!(
            max_err_r >= 1e-4,
            "reduced fallback at eps_ang=1e-7 must honestly reflect drift (>= 1e-4), got {max_err_r:.3e}"
        );
        ws_ext_red.tier2.recycle_laws(dd_laws_r);
        ws_ext_red.recycle_sys(dd_sys_r);
    }

    let sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    let rep = empqp_verify::verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.max_kkt_err <= 1e-9,
        "rank_eq DD solve verify failed: kkt={:.3e} reasons={:?}",
        rep.max_kkt_err,
        rep.fail_reasons
    );
}

#[test]
fn test_eq_farkas_drift_and_no_false_clause() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // 3-var, 1-eq (`n_red = 2`) counterexample with stiff Hessian (`H = diag(1, 1e6, 1)`).
    let mut raw = make_raw(
        3,
        5,
        2,
        vec![1.0, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, 1.0],
        vec![0.1, -0.2, 0.05],
        vec![0.3, -0.2, 0.1, 0.2, -0.4, 0.3],
        vec![
            1.0, 1.0, 0.0, // row 0: equality
            1.0, 0.0, 0.0, // ineq 0
            -1.0, 0.0, 0.0, // ineq 1
            0.0, 0.0, 1.0, // ineq 2
            0.0, 0.0, -1.0, // ineq 3
        ],
        vec![0.0, 0.5, 0.5, 0.5, 0.5],
        vec![
            0.1, -0.1, // eq
            0.1, 0.0, 0.0, 0.1, 0.1, -0.1, -0.1, 0.1,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw.n_eq = 1;
    raw.eq = vec![0];

    // 1. Inject `z0_const` primal violation (`eq_prim_c_inf ~ 1e-3`): `eq_dz0_ub` & `eq_farkas_drift`
    //    must explode and fail-closed disable `FarkasClauseCache` (zero false clauses!).
    let mut prob_prim = NormalizedProblem::from_raw(&raw).expect("norm");
    prob_prim.z0_const[0] += 1e-3;
    let ws_prim = KktWorkspace::new(&prob_prim);
    let eq_prim = ws_prim.pre.eq.as_ref().expect("eq");
    assert!(
        eq_prim.eq_dz0_ub >= 5e-4 && eq_prim.eq_farkas_drift >= 0.01,
        "z0_const drift must inflate eq_dz0_ub ({:.3e}) and eq_farkas_drift ({:.3e})",
        eq_prim.eq_dz0_ub,
        eq_prim.eq_farkas_drift
    );
    assert!(
        !ws_prim.cache.clause_cache.is_enabled(),
        "FarkasClauseCache MUST be disabled under high eq_prim_c_inf!"
    );

    // 2. Inject tiny nullspace leakage (`1e-5`) amplified by stiff `H = 1e6`: unamplified
    //    `z_leak_beta ~ 1e-5` stays `< 0.01`, whereas amplified `leak_amp + dual_leak`
    //    must push `eq_farkas_drift >= 0.01` and disable `FarkasClauseCache`.
    let mut prob_leak = NormalizedProblem::from_raw(&raw).expect("norm");
    prob_leak.nullspace_z[0] += 1e-5;
    let ws_leak = KktWorkspace::new(&prob_leak);
    let eq_leak = ws_leak.pre.eq.as_ref().expect("eq");
    assert!(
        eq_leak.eq_farkas_drift >= 0.01,
        "nullspace leakage amplified by stiff H must trigger eq_farkas_drift >= 0.01, got {:.3e}",
        eq_leak.eq_farkas_drift
    );
    assert!(
        !ws_leak.cache.clause_cache.is_enabled(),
        "FarkasClauseCache MUST be disabled under amplified nullspace/dual leakage!"
    );

    // 3. Inject large `h_red` drift (`eps_h_eq >= 0.5`): `eq_farkas_drift` must be `INFINITY`.
    let mut prob_h = NormalizedProblem::from_raw(&raw).expect("norm");
    prob_h.h_red[0] += 10.0;
    let ws_h = KktWorkspace::new(&prob_h);
    assert!(ws_h.pre.eq.as_ref().unwrap().eq_farkas_drift.is_infinite());
    assert!(!ws_h.cache.clause_cache.is_enabled());
}

#[test]
fn test_eq_early_exit_cancel_and_dual_sens() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_polish::eq_ball_early_exit_ub;
    use crate::prof::PhaseProfiler;
    use empqp_core::lp::ChebStatus;
    use empqp_core::problem::NormalizedProblem;

    // 5-var, 1-eq (`n_red = 4`), active set `k = 1`.
    let mut raw = make_raw(
        5,
        7,
        2,
        vec![
            2.0, 0.2, 0.0, 0.0, 0.0, 0.2, 2.0, 0.1, 0.0, 0.0, 0.0, 0.1, 2.0, 0.1, 0.0, 0.0, 0.0,
            0.1, 2.0, 0.1, 0.0, 0.0, 0.0, 0.1, 2.0,
        ],
        vec![0.1, -0.1, -1.5, 0.0, 0.0],
        vec![0.2, -0.1, -0.1, 0.2, 0.3, -0.2, 0.1, 0.1, -0.1, 0.2],
        vec![
            1.0, 1.0, 0.0, 0.0, 0.0, // row 0: eq
            0.0, 0.0, 1.0, 0.0, 0.0, // ineq 0 (active!)
            0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0,
        ],
        vec![0.0, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0],
        vec![
            0.0, 0.0, 0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw.n_eq = 1;
    raw.eq = vec![0];

    let prob = NormalizedProblem::from_raw(&raw).expect("norm");
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    let KktEvalResult::Evaluated { mut sys, cheb, .. } = evaluate_active_set(
        &prob,
        &ActiveSetKey::U64(0b1),
        1e-6,
        &mut ws,
        &mut prof,
        false,
    ) else {
        panic!("expected active set [0] to evaluate");
    };
    assert_eq!(cheb.status, ChebStatus::Optimal);
    assert_eq!(sys.active_ineq.len(), 1);
    let r_b = cheb.radius.min(0.05);

    // Sanity: clean region with small `red_cert_max = 1e-13` passes early-exit audit.
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &cheb.center, r_b, 1e-13, 1e-13, 0.0, &ws).is_some(),
        "clean eq region should pass eq_ball_early_exit_ub"
    );

    // 1. `cancel_ub`-augmented `red_cert_max = 4e-10` with `n_red = 4`
    //    (`sqrt(4) * 4e-10 = 8e-10 > 5e-10`) MUST be rejected!
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &cheb.center, r_b, 4e-10, 1e-13, 0.0, &ws).is_none(),
        "sqrt(n_red) * red_cert_max > 5e-10 MUST block early exit!"
    );

    // 2. Missing `tier1_inv_r_fro = INFINITY` with `k > 0` and nonzero equality drift
    //    MUST fail closed (`None`) instead of skipping active dual sensitivity!
    let saved_inv_r = sys.tier1_inv_r_fro;
    sys.tier1_inv_r_fro = f64::INFINITY;
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &cheb.center, r_b, 0.0, 0.0, 0.0, &ws).is_none(),
        "non-finite tier1_inv_r_fro on k>0 eq region MUST block early exit!"
    );

    // 3. Tiny active dual slack (`1e-9`) destroyed by equality dual sensitivity shift
    //    (large `tier1_inv_r_fro = 1e8` * `eq_dual_stat_l2 > 1e-14`) MUST be rejected even at `red_cert_max = 0`!
    sys.tier1_inv_r_fro = 1e8;
    sys.g_lam[0] = 1e-9;
    sys.f_lam.fill(0.0);
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &cheb.center, r_b, 0.0, 0.0, 0.0, &ws).is_none(),
        "active dual slack eaten by equality stationarity drift MUST block early exit!"
    );
    sys.tier1_inv_r_fro = saved_inv_r;
}

#[test]
fn test_rank_eq_dd_drift_no_false_const_infeas() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // 3-var, 1-eq (`rank_eq = 1`, `n_red = 2`), feasible unconstrained active set `k = 0` where
    // an inactive inequality `z2 <= 1e-7` is strictly satisfied at `z* = (0, 0, 0)` with slack `1e-7`.
    let mut raw = make_raw(
        3,
        4,
        2,
        vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0; 6],
        vec![
            1.0, 1.0, 0.0, // row 0: equality z0 + z1 = 0
            0.0, 0.0, 1.0, // ineq 0: z2 <= 1e-7 (strictly feasible with slack 1e-7!)
            0.0, 0.0, -1.0, // ineq 1: -z2 <= 1.0
            1.0, 0.0, 0.0, // ineq 2: z0 <= 1.0
        ],
        vec![0.0, 1e-7, 1.0, 1.0],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw.n_eq = 1;
    raw.eq = vec![0];

    // Corrupt `prob.b_ineq[0]` by `-2e-7` (simulating 53-bit reduction drift making reduced `b_ineq[0] = -1e-7 < 0`).
    // `EqPrecomp` measures `eq_ineq_b_drift_c >= 2e-7`: `dd_solve_and_assemble_tier2_ws` MUST NOT
    // falsely declare `const_infeas = true`!
    let mut prob_drift = NormalizedProblem::from_raw(&raw).expect("norm");
    prob_drift.b_ineq[0] -= 2e-7;
    let mut ws = KktWorkspace::new(&prob_drift);
    assert!(ws.pre.eq.as_ref().unwrap().eq_ineq_b_drift_c >= 1.9e-7);
    ws.tier1.active_idx.clear();
    let key = ActiveSetKey::empty(prob_drift.m_ineq);
    if let Some((dd_sys, dd_laws, dd_infeas)) =
        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(&prob_drift, &key, 1.0, None, &mut ws)
    {
        assert!(
            !dd_infeas,
            "53-bit reduction drift (-2e-7) on genuinely feasible inactive row MUST NOT trigger false const_infeas!"
        );
        ws.tier2.recycle_laws(dd_laws);
        ws.recycle_sys(dd_sys);
    }

    // Invalid `EqPrecomp` must fail closed (`None`), never returning `const_infeas = true`.
    let mut ws_bad = KktWorkspace::new(&prob_drift);
    std::sync::Arc::make_mut(&mut ws_bad.pre)
        .eq
        .as_mut()
        .unwrap()
        .valid = false;
    ws_bad.tier1.active_idx.clear();
    assert!(
        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(&prob_drift, &key, 1.0, None, &mut ws_bad)
            .is_none(),
        "invalid EqPrecomp must disable reduced-coord DD assembly (return None)"
    );
}

#[test]
fn test_non_unit_k_th_lazy_and_polish_error_scaling() {
    use crate::kkt::{append_domain_poly_rows, KktEvalResult, KktSystem, KktWorkspace};
    use crate::kkt_lazy::{evaluate_candidate, CandidateEval};
    use crate::kkt_polish::{min_slack_and_max_err_on_sys, try_certified_tier1_export_bound};
    use crate::prof::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    let mut raw = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![0.2, 0.0, 0.0, 0.2],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw.k_th = 1;
    raw.ath = vec![1.0, 0.0]; // th0 <= -0.2 (box [-1, -0.2] x [-1, 1], true radius = 0.4)
    raw.bth = vec![-0.2];

    let prob_ok = NormalizedProblem::from_raw(&raw).expect("norm ok");
    assert!(prob_ok.a_th_norm_is_unit);
    let mut prob_scaled = prob_ok.clone();
    // Scale row norm by 2.5x and set `a_th_norm_is_unit = false`:
    // `kkt_lazy` must account for non-unit row norms rather than overestimating radius by 2.5x.
    prob_scaled.a_th_norm[0] *= 2.5;
    prob_scaled.b_th_norm[0] *= 2.5;
    prob_scaled.a_th_norm_is_unit = false;

    let mut ws = KktWorkspace::new(&prob_scaled);
    let mut prof = PhaseProfiler::new();
    let key = ActiveSetKey::empty(prob_scaled.m_ineq);
    let eval = evaluate_candidate(&prob_scaled, &key, 1e-6, None, &mut ws, &mut prof);
    let rad_got = match eval {
        CandidateEval::Full(KktEvalResult::Evaluated { cheb, .. }) => cheb.radius,
        CandidateEval::Fast { .. } => {
            panic!("non-unit a_th_norm MUST escalate out of kkt_lazy Fast path!")
        }
        other => panic!("unexpected eval outcome: {other:?}"),
    };
    assert!(
        (rad_got - 0.4).abs() <= 1e-9,
        "non-unit a_th_norm via kkt_lazy MUST NOT overestimate radius by 2.5x: got {rad_got:.12}, expected 0.4"
    );

    // Verify `min_slack_and_max_err_on_sys` and `is_radius_ambiguous_at_center` scale `row_err_norm`
    // by `1 / nrm` when `all_unit == false && nrm = 0.2 < 1.0`!
    let mut prob_small = prob_ok.clone();
    prob_small.a_th_norm[0] *= 0.2;
    prob_small.b_th_norm[0] *= 0.2;
    prob_small.b_th_norm_err[0] = 1e-7;
    prob_small.a_th_norm_is_unit = false;
    let mut sys_small = KktSystem::empty(key.clone(), prob_small.p_eff);
    append_domain_poly_rows(
        &prob_small,
        &mut sys_small.a_rows,
        &mut sys_small.b_rhs,
        &mut sys_small.row_err_norm,
        &mut sys_small.row_kinds,
    );
    sys_small.q_rows = sys_small.b_rhs.len();
    let (s_small, e_small) = min_slack_and_max_err_on_sys(false, &sys_small, &[-0.6, 0.0]);
    assert!((s_small - 0.4).abs() <= 1e-12);
    assert!(
        e_small >= 5e-7 - 1e-15,
        "non-unit row with nrm=0.2 < 1.0 must scale err 1e-7 -> >= 5e-7, got {e_small:.3e}"
    );
    // Radius ambiguity check: `sl = 1.5e-6`, `r_cut = 1e-6`, `err_raw = 1.2e-7` (unscaled `sl - err_raw = 1.38e-6 >= r_cut`,
    // YET scaled `err = 6e-7` gives `sl - err = 9e-7 < r_cut` -> MUST be rejected as ambiguous!).
    sys_small.b_rhs[0] = (-0.6 + 1.5e-6) * 0.2;
    sys_small.row_err_norm[0] = 1.2e-7;
    sys_small.g_z_red = vec![0.0, 0.0];
    sys_small.f_z_red = vec![0.0; 4];
    sys_small.tier1_gram_amp = 1e-15;
    let mut ws_small = KktWorkspace::new(&prob_small);
    assert!(
        try_certified_tier1_export_bound(
            &prob_small,
            &sys_small,
            &[-0.6, 0.0],
            1.5e-6,
            1.5e-6,
            1e-6,
            None,
            &mut ws_small,
        )
        .is_none(),
        "is_radius_ambiguous_at_center must scale err by 1/nrm for nrm=0.2 < 1.0!"
    );
}

#[test]
fn test_dimensionless_small_ha_and_large_f_leak() {
    use crate::kkt::{evaluate_active_set, KktWorkspace};
    use crate::prof::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    // Counterexample 1A: Small H = 1e-4 * I_3 + small A (`a_0 = [1e-4, 1e-8, 0]`) + leaky Z
    // (`z_leak_beta = 1e-5`). On the true problem (`z_0 = 0`, `z_unc* = [0, 1, 0]`), ineq 0 gives
    // `1e-8 < 1.05e-8`, so `A* = empty` is the unique optimal active set. In the leaky reduced
    // problem, `a_red_0 = [1.1e-8, 0]` flips `w_const[0] = -5e-10 < 0` (constantly infeasible!).
    // Dimensionless `eq_farkas_drift` must cover `z_leak_beta * inv_lh_fro * a_over_s_max`,
    // disable `FarkasClauseCache`, and NEVER emit a false clause pruning `A* = empty`.
    let mut raw_small = make_raw(
        3,
        4,
        1,
        vec![1e-4, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 1e-4],
        vec![0.0, -1e-4, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0: equality z_0 = 0
            1e-4, 1e-8, 0.0, // ineq 0: small A with component along A_eq
            0.0, 1.0, 0.0, // ineq 1
            0.0, 0.0, 1.0, // ineq 2
        ],
        vec![0.0, 1.05e-8, 10.0, 10.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    raw_small.n_eq = 1;
    raw_small.eq = vec![0];

    let mut prob_small = NormalizedProblem::from_raw(&raw_small).expect("norm small H/A");
    let beta = 1e-5_f64;
    // Row-major (3 x 2) leaky basis: col 0 = [1e-5, 1, 0], col 1 = [0, 0, 1].
    prob_small.nullspace_z = vec![beta, 0.0, 1.0, 0.0, 0.0, 1.0];
    let h00 = 1e-4 * (1.0 + beta * beta);
    let l00 = h00.sqrt();
    let l11 = 1e-2_f64;
    prob_small.h_red = vec![h00, 0.0, 0.0, 1e-4];
    prob_small.f_red = vec![-1e-4, 0.0];
    prob_small.f_th_red = vec![0.0, 0.0];
    let a00 = 1e-4 * beta + 1e-8;
    prob_small.a_ineq = vec![a00, 0.0, 1.0, 0.0, 0.0, 1.0];
    prob_small.b_ineq = vec![1.05e-8, 10.0, 10.0];
    prob_small.b_th_ineq = vec![0.0, 0.0, 0.0];
    prob_small.l_h = Some(vec![l00, 0.0, 0.0, l11]);
    let u0 = 1e-4 / l00;
    prob_small.u_shift_c = Some(vec![u0, 0.0]);
    prob_small.u_shift_th = Some(vec![0.0, 0.0]);
    let au00 = a00 / l00;
    prob_small.a_u = Some(vec![au00, 0.0, 1.0 / l00, 0.0, 0.0, 1.0 / l11]);
    prob_small.w_const = Some(vec![1.05e-8 - au00 * u0, 10.0 - u0 / l00, 10.0]);
    prob_small.w_th = Some(vec![0.0, 0.0, 0.0]);

    let mut ws_small = KktWorkspace::new(&prob_small);
    let eq_small = ws_small.pre.eq.as_ref().expect("eq precomp");
    assert!(
        eq_small.z_leak_beta >= 9.9e-6 && eq_small.z_leak_beta <= 1.1e-5,
        "expected z_leak_beta ~ 1e-5, got {:.3e}",
        eq_small.z_leak_beta
    );
    assert!(
        eq_small.eq_farkas_drift >= 0.1,
        "dimensionless eq_farkas_drift must explode on small H/A + leaky Z (got {:.3e})",
        eq_small.eq_farkas_drift
    );
    assert!(
        !ws_small.cache.clause_cache.is_enabled(),
        "FarkasClauseCache MUST be disabled on small H/A + leaky Z!"
    );
    let mut prof = PhaseProfiler::new();
    let empty_key = ActiveSetKey::empty(prob_small.m_ineq);
    let _ = evaluate_active_set(
        &prob_small,
        &empty_key,
        1e-6,
        &mut ws_small,
        &mut prof,
        false,
    );
    assert_eq!(
        ws_small.cache.clause_cache.len(),
        0,
        "must never learn a clause on small H/A + leaky Z"
    );
    assert!(
        !ws_small.cache.clause_cache.is_cand_infeasible(&empty_key),
        "must never prune unique optimal active set A* = empty!"
    );

    // Counterexample 1B: Large `f = [1e6, 0, 0]` orthogonal to exact `ker(A_eq)` + leaky Z
    // (`z_leak_beta = 1e-5`). On the true problem (`z_0 = 0`, `z_unc* = [0, 0, 0]`), ineq 0
    // (`z_1 <= 1`) has slack `+1.0`, so `A* = empty` is the unique optimal active set.
    // Under leaky Z, `-Delta Z^T f = -10.0` drives `w_const[0] = -9.0 < 0`!
    // `eps_u_eq` must include `z_leak_beta * eq_f_orig_c_l2` and disable `FarkasClauseCache`.
    let mut raw_f = make_raw(
        3,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![1e6, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0: equality z_0 = 0
            0.0, 1.0, 0.0, // ineq 0: z_1 <= 1.0
            0.0, -1.0, 0.0, // ineq 1: -z_1 <= 10.0
            0.0, 0.0, 1.0, // ineq 2: z_2 <= 10.0
        ],
        vec![0.0, 1.0, 10.0, 10.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    raw_f.n_eq = 1;
    raw_f.eq = vec![0];

    let mut prob_f = NormalizedProblem::from_raw(&raw_f).expect("norm large f");
    prob_f.nullspace_z = vec![-beta, 0.0, 1.0, 0.0, 0.0, 1.0];
    let hf00 = 1.0 + beta * beta;
    let lf00 = hf00.sqrt();
    prob_f.h_red = vec![hf00, 0.0, 0.0, 1.0];
    prob_f.f_red = vec![-beta * 1e6, 0.0];
    prob_f.f_th_red = vec![0.0, 0.0];
    prob_f.a_ineq = vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0];
    prob_f.b_ineq = vec![1.0, 10.0, 10.0];
    prob_f.b_th_ineq = vec![0.0, 0.0, 0.0];
    prob_f.l_h = Some(vec![lf00, 0.0, 0.0, 1.0]);
    let uf0 = (beta * 1e6) / lf00;
    prob_f.u_shift_c = Some(vec![uf0, 0.0]);
    prob_f.u_shift_th = Some(vec![0.0, 0.0]);
    prob_f.a_u = Some(vec![1.0 / lf00, 0.0, -1.0 / lf00, 0.0, 0.0, 1.0]);
    prob_f.w_const = Some(vec![1.0 - uf0 / lf00, 10.0 + uf0 / lf00, 10.0]);
    prob_f.w_th = Some(vec![0.0, 0.0, 0.0]);

    let mut ws_f = KktWorkspace::new(&prob_f);
    let eq_f = ws_f.pre.eq.as_ref().expect("eq precomp");
    assert!(
        eq_f.z_leak_beta >= 9.9e-6 && eq_f.z_leak_beta <= 1.1e-5,
        "expected z_leak_beta ~ 1e-5, got {:.3e}",
        eq_f.z_leak_beta
    );
    assert!(
        eq_f.eq_farkas_drift >= 0.5,
        "eq_farkas_drift must cover -Delta Z^T f leak on f=[1e6,0,0] (got {:.3e})",
        eq_f.eq_farkas_drift
    );
    assert!(
        !ws_f.cache.clause_cache.is_enabled(),
        "FarkasClauseCache MUST be disabled on f=[1e6,0,0] + leaky Z!"
    );
    let empty_key_f = ActiveSetKey::empty(prob_f.m_ineq);
    let _ = evaluate_active_set(&prob_f, &empty_key_f, 1e-6, &mut ws_f, &mut prof, false);
    assert_eq!(ws_f.cache.clause_cache.len(), 0);
    assert!(
        !ws_f.cache.clause_cache.is_cand_infeasible(&empty_key_f),
        "must never prune unique optimal active set A* = empty under f=[1e6,0,0] leak!"
    );
}

#[test]
fn test_eq_early_exit_merges_red_and_eq_dual_shifts() {
    use crate::kkt::{KktSystem, KktWorkspace, RowKind};
    use crate::kkt_polish::{eq_ball_early_exit_ub, eval_ball_metrics_5};
    use empqp_core::problem::NormalizedProblem;

    // 3-var, 1-eq (`z_0 = 0`, `n_red = 2`), `H = I_3`, active ineq 0 (`z_1 <= 0`), `p = 1`.
    // Exact active dual is `lam_0 = 1e-4` (`dual_slack_lo = 1e-4`, `au_nrm = 1.0`).
    let mut raw = make_raw(
        3,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0, -1e-4, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0: equality z_0 = 0
            0.0, 1.0, 0.0, // ineq 0 (active): z_1 <= 0
            0.0, -1.0, 0.0, // ineq 1: -z_1 <= 1
            0.0, 0.0, 1.0, // ineq 2: z_2 <= 1
        ],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    raw.n_eq = 1;
    raw.eq = vec![0];

    let prob = NormalizedProblem::from_raw(&raw).expect("norm");
    let mut ws = KktWorkspace::new(&prob);
    let au_nrm = ws.pre.a_u_norms[0];
    assert!((au_nrm - 1.0).abs() <= 1e-12);

    // Inject tiny `eq_stat_f_c_drift = 1e-13` (so `stat_comb <= 1e-12 << 5e-10`) and choose
    // `tier1_inv_r_fro` so that `shift_eq_0 = 0.9e-4 < dual_slack_lo = 1e-4` AND
    // `shift_red_0 = 0.9e-4 < dual_slack_lo = 1e-4` individually, yet combined
    // `shift_red_0 + shift_eq_0 = 1.8e-4 > 1e-4`!
    {
        let pre_mut = std::sync::Arc::make_mut(&mut ws.pre);
        let eq_mut = pre_mut.eq.as_mut().expect("eq precomp");
        eq_mut.eq_stat_f_c_drift = 1e-13;
        eq_mut.eq_stat_h_drift = 0.0;
        eq_mut.eq_stat_f_th_drift = 0.0;
        eq_mut.eq_stat_a_drift = 0.0;
        eq_mut.eq_null_fro_ub = 0.0;
        eq_mut.z_leak_beta = 0.0;
        eq_mut.eq_dz0_ub = 0.0;
    }
    let eq_drift = 1e-13_f64;
    let target_eq_shift = 1e-4_f64;
    let inv_r_exact = target_eq_shift / (1.1 * ws.pre.inv_lh_fro * eq_drift);

    let mut sys = KktSystem {
        key: ActiveSetKey::U64(0b1),
        active_ineq: vec![0],
        q_rows: 2,
        p_eff: 1,
        a_rows: vec![1.0, -1.0],
        b_rhs: vec![1.0, 1.0],
        row_err_norm: vec![0.0, 0.0],
        row_raw_grad_norm: vec![1.0, 1.0],
        row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
        f_z_red: vec![0.0, 0.0],
        g_z_red: vec![0.0, 0.0],
        f_lam: vec![0.0],
        g_lam: vec![1e-4],
        used_qr_protection: false,
        used_eft_ir: false,
        used_nullspace: false,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: 1.0,
        tier1_inv_r_fro: inv_r_exact * 0.9,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: 0.0,
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::None,
    };

    // 1. Direct counterexample: `shift_red_0 = 1e-4`, `shift_eq_0 = 0.9e-4` (and `1e-4`),
    //    `dual_slack_lo = 1e-4`. Without `red_dual_sens_base`, `shift_eq_0 = 0.9e-4` alone
    //    passes early exit (`Some`), whereas with `red_dual_sens_base = 1e-4 * au_nrm`
    //    (combined shift `1.9e-4 > 1e-4`), `eq_ball_early_exit_ub` MUST reject (`None`)!
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &[0.0], 0.1, 1e-13, 1e-13, 0.0, &ws).is_some(),
        "sanity: shift_eq = 0.9e-4 alone leaves positive dual slack 1e-5"
    );
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &[0.0], 0.1, 1e-13, 1e-13, 1e-4 * au_nrm, &ws).is_none(),
        "merged shift_red (1e-4) + shift_eq (0.9e-4) > dual_slack_lo (1e-4) MUST block early exit!"
    );
    sys.tier1_inv_r_fro = inv_r_exact;
    assert!(
        eq_ball_early_exit_ub(&prob, &sys, &[0.0], 0.1, 1e-13, 1e-13, 1e-4 * au_nrm, &ws).is_none(),
        "merged shift_red (1e-4) + shift_eq (1e-4) > dual_slack_lo (1e-4) MUST block early exit!"
    );

    // 2. End-to-end `eval_ball_metrics_5` -> `eq_ball_early_exit_ub`: perturb `g_z_red` by
    //    `1.3e-13` so `shift_red ~ 0.9e-4 < 1e-4` (so `eval_ball_metrics_5` passes `fast_max <= 5e-10`),
    //    while `shift_eq = 0.9e-4 < 1e-4`, and their sum `~1.8e-4 > 1e-4` MUST block early exit!
    sys.tier1_inv_r_fro = inv_r_exact * 0.9;
    let red_stat_pert = (0.9e-4) / (1.1 * sys.tier1_inv_r_fro);
    sys.g_z_red[0] = red_stat_pert;
    let m = eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws)
        .expect("eval_ball_metrics_5 succeeds");
    assert!(
        m.fast_max <= 5e-10 && m.ball_dual_sc <= 5e-10,
        "sanity: reduced metrics alone pass (got {m:?})"
    );
    assert!(
        m.red_dual_sens_base >= 0.85e-4 && m.red_dual_sens_base <= 0.99e-4,
        "expected red_dual_sens_base ~ 0.9e-4, got {:.3e}",
        m.red_dual_sens_base
    );
    assert!(
        eq_ball_early_exit_ub(
            &prob,
            &sys,
            &[0.0],
            0.1,
            m.cert_max,
            m.ball_max,
            m.red_dual_sens_base,
            &ws,
        )
        .is_none(),
        "end-to-end merged red_dual_sens_base + eq_sens_base MUST block early exit!"
    );

    // 3. Tier-2 (`k > 0`, `used_eft_ir = true`) must populate `red_dual_sens_base = INFINITY`
    //    and fail closed (`None`) in `eq_ball_early_exit_ub`.
    sys.used_eft_ir = true;
    let m_t2 = eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws)
        .expect("eval_ball_metrics_5 succeeds on Tier-2");
    assert!(m_t2.red_dual_sens_base.is_infinite());
    assert!(
        eq_ball_early_exit_ub(
            &prob,
            &sys,
            &[0.0],
            0.1,
            m_t2.cert_max,
            m_t2.ball_max,
            m_t2.red_dual_sens_base,
            &ws,
        )
        .is_none(),
        "Tier-2 k>0 system must fail closed in eq_ball_early_exit_ub"
    );

    // 4. `recover_point_duals_at` replacement branch in `eval_ball_metrics_5_eft`:
    //    `sys.g_lam[0] = 2e-4` (stale dual off from true `lam_rec[0] = 1e-4`), `g_z_red = [0, 0]`,
    //    `eq_stat_f_c_drift = 1e-13`, `tier1_inv_r_fro = 8.18e6`. Because `sys.g_lam` is NOT
    //    updated to `lam_rec`, `eval_ball_metrics_5` MUST return `red_dual_sens_base == INFINITY`
    //    so `eq_ball_early_exit_ub` fails closed (`None`) instead of pairing `lam_rec`'s tiny
    //    sensitivity with stale `sys.g_lam[0] = 2e-4` for a false `KeepRegion`!
    sys.used_eft_ir = false;
    sys.g_z_red = vec![0.0, 0.0];
    sys.g_lam = vec![2e-4];
    sys.tier1_inv_r_fro = 8.18e6;
    let m_rec = eval_ball_metrics_5(&prob, &sys, &[0.0], 0.1, &mut ws)
        .expect("eval_ball_metrics_5 succeeds via recover_point_duals_at");
    assert!(
        m_rec.fast_max <= 5e-10,
        "sanity: recover_point_duals_at replacement branch must have fired (got {m_rec:?})"
    );
    assert!(
        m_rec.red_dual_sens_base == f64::INFINITY,
        "recover_point_duals_at branch must fail-close red_dual_sens_base to INFINITY (got {:e})",
        m_rec.red_dual_sens_base
    );
    assert!(
        eq_ball_early_exit_ub(
            &prob,
            &sys,
            &[0.0],
            0.1,
            m_rec.cert_max,
            m_rec.ball_max,
            m_rec.red_dual_sens_base,
            &ws,
        )
        .is_none(),
        "recover_point_duals_at mismatch with stale sys.g_lam MUST block eq_ball_early_exit_ub!"
    );
}

#[test]
fn test_rank_eq_dd_stage2_z_leak_no_false_const_infeas() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // Counterexample: `k = 0`, 3-var, 1-eq (`z_0 = 0`, `n_red = 2`), `H = I_3`, `f = [0, -10, 0]`,
    // true unconstrained optimum `z* = [0, 10, 0]` satisfies `10^2 z_0 <= 10^-4` strictly with
    // slack `+1e-4`. With leaky `Z` (`z_leak_beta = 1e-5`, col 0 = `[1e-5, 1, 0]`), the consistent
    // reduced row `a_red_0 = [1e-3, 0]` evaluates to `1e-4 - 1e-3 * 10 = -9.9e-3 < 0` with
    // `eq_ineq_a_drift ~ 0`, `eq_ineq_b_drift = 0`, `eq_dz0_ub = 0`.
    // Stage 2 MUST add `eq_orig_a_row_l2[0] * z_leak_beta * z_box_l2 >= 1e-2` and NEVER return
    // false `const_infeas = true`!
    let mut raw = make_raw(
        3,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0, -10.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0: equality z_0 = 0
            1e2, 0.0, 0.0, // ineq 0: 10^2 * z_0 <= 10^-4 (strictly feasible on z_0 = 0!)
            0.0, 1.0, 0.0, // ineq 1: z_1 <= 20
            0.0, -1.0, 0.0, // ineq 2: -z_1 <= 20
        ],
        vec![0.0, 1e-4, 20.0, 20.0],
        vec![0.0; 4],
        vec![-1.0],
        vec![1.0],
    );
    raw.n_eq = 1;
    raw.eq = vec![0];

    let mut prob = NormalizedProblem::from_raw(&raw).expect("norm");
    let beta = 1e-5_f64;
    prob.nullspace_z = vec![beta, 0.0, 1.0, 0.0, 0.0, 1.0];
    prob.h_red = vec![1.0 + beta * beta, 0.0, 0.0, 1.0];
    prob.f_red = vec![-10.0, 0.0];
    prob.f_th_red = vec![0.0, 0.0];
    prob.a_ineq = vec![1e2 * beta, 0.0, 1.0, 0.0, -1.0, 0.0];
    prob.b_ineq = vec![1e-4, 20.0, 20.0];
    prob.b_th_ineq = vec![0.0, 0.0, 0.0];

    let mut ws = KktWorkspace::new(&prob);
    let eq = ws.pre.eq.as_ref().expect("eq precomp");
    assert!(eq.valid, "leaky Z with beta=1e-5 still has valid EqPrecomp");
    assert!(
        eq.z_leak_beta >= 9.9e-6 && eq.z_leak_beta <= 1.1e-5,
        "expected z_leak_beta ~ 1e-5, got {:.3e}",
        eq.z_leak_beta
    );
    assert!(
        eq.eq_ineq_a_drift < 1e-12 && eq.eq_dz0_ub < 1e-12,
        "drift must come purely from z_leak_beta (got a_drift={:.3e}, dz0={:.3e})",
        eq.eq_ineq_a_drift,
        eq.eq_dz0_ub
    );

    ws.tier1.active_idx.clear();
    let key = ActiveSetKey::empty(prob.m_ineq);
    let (dd_sys, dd_laws, dd_infeas) =
        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(&prob, &key, 1.0, None, &mut ws)
            .expect("Stage 2 must run (theta_eff << 0.5) and not fail closed here");
    assert!(
        !dd_infeas,
        "Stage 2 MUST cover eq_orig_a_row_l2 * z_leak_beta * z_box_l2 and NEVER emit false const_infeas!"
    );
    ws.tier2.recycle_laws(dd_laws);
    ws.recycle_sys(dd_sys);

    // Also verify Neumann `dm_row` includes `z_leak_beta * (2*||Z|| + z_leak_beta) * ||H||`:
    // with stiff `H = diag(1e6, 1, 1)` and `z_leak_beta = 1e-5`, `dm_h_pert >= 20 >> 0.5`
    // MUST push `theta_eff >= 0.5` and fail closed (`None`)!
    let mut raw_stiff = raw.clone();
    raw_stiff.h[0] = 1e6;
    let mut prob_stiff = NormalizedProblem::from_raw(&raw_stiff).expect("norm stiff");
    prob_stiff.nullspace_z = vec![beta, 0.0, 1.0, 0.0, 0.0, 1.0];
    prob_stiff.h_red = vec![1.0 + 1e6 * beta * beta, 0.0, 0.0, 1.0];
    prob_stiff.f_red = vec![-10.0, 0.0];
    prob_stiff.f_th_red = vec![0.0, 0.0];
    prob_stiff.a_ineq = vec![1e2 * beta, 0.0, 1.0, 0.0, -1.0, 0.0];
    let mut ws_stiff = KktWorkspace::new(&prob_stiff);
    ws_stiff.tier1.active_idx.clear();
    assert!(
        crate::kkt_dd::dd_solve_and_assemble_tier2_ws(&prob_stiff, &key, 1.0, None, &mut ws_stiff)
            .is_none(),
        "stiff H with z_leak_beta=1e-5 must trigger Neumann theta_eff >= 0.5 fail-closed (None)"
    );
}

#[test]
fn test_high_slope_pad_r_dd_gate_and_preclamp_closure() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_polish::{
        eval_ball_metrics_5, polish_region_for_export, polish_region_law_ball,
        try_clamp_radius_for_high_slope_dual_with_sens, PolishExportOutcome,
    };
    use crate::prof::PhaseProfiler;
    use empqp_core::lp::{solve_chebyshev_ball_lp, ChebStatus};
    use empqp_core::problem::NormalizedProblem;
    use empqp_verify::verify_solution;

    // Dense-H 2-var, 2-ineq, 1-param mpQP with non-power-of-2 theta_scale = 5.0 ([-5, 5])
    // and nearly parallel scaled active rows (a_svd ~ 8e-6) producing ||F_lam||_2 = 4e12 on
    // active region {0, 1} = [0.73 - 2e-6, 0.73 + 2e-6] (center = 0.73, radius = 2e-6) with
    // exact z*(theta) = [0, 0] across the region:
    //   - s_d ~= 4.3, pad_r ~= 4e12 * 2.30e-15 ~= 9.2e-3 => pad_r / s_d ~= 2.14e-3 >= 1e-3.
    //   - High `pad_r / s_d` must not mask the double-double export gate (`max_orig < 1e-3`).
    let h = vec![1.0, 0.7, 0.7, 0.5];
    let a0 = [1e-7_f64, 0.7e-7_f64];
    let a1 = [1e-7_f64, 0.7e-7_f64 + 1e-12_f64];
    let slope_n = 4e12_f64;
    let c0 = 0.73_f64;
    let half_w = 2e-6_f64;
    // Target exact multipliers on theta_n in [c0 - half_w, c0 + half_w] (theta_orig = 5 * theta_n):
    //   lam_0(theta_n) = slope_n * (theta_n - (c0 - half_w))
    //   lam_1(theta_n) = slope_n * ((c0 + half_w) - theta_n)
    //   a0 * lam_0 + a1 * lam_1 = a0 * (2 * slope_n * half_w) + (a1 - a0) * lam_1
    let sum_lam = 2.0 * slope_n * half_w;
    let da1 = a1[1] - a0[1];
    let f0 = -(a0[0] * sum_lam);
    let f1 = -(a0[1] * sum_lam + da1 * slope_n * (c0 + half_w));
    let fth0 = 0.0_f64;
    let fth1 = (da1 * slope_n) / 5.0;

    let raw = make_raw(
        2,
        2,
        1,
        h,
        vec![f0, f1],
        vec![fth0, fth1],
        vec![a0[0], a0[1], a1[0], a1[1]],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-5.0],
        vec![5.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid high-slope dense-H problem");
    assert!(
        !prob.all_free_theta_scale_pow2,
        "theta_scale=5.0 must be non-pow2"
    );
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    let key = ActiveSetKey::from_indices(2, &[0, 1]);
    let KktEvalResult::Evaluated { sys, cheb, .. } =
        evaluate_active_set(&prob, &key, 1e-6, &mut ws, &mut prof, false)
    else {
        panic!("expected active set {{0, 1}} to evaluate");
    };
    assert_eq!(cheb.status, ChebStatus::Optimal);
    assert!(
        cheb.radius >= 1.5e-6,
        "expected region radius ~2e-6, got {}",
        cheb.radius
    );
    // Exact nominal Chebyshev ball (zero row_err_norm slack) touches both steep dual facets,
    // exercising the export boundary where `pad_r / s_d >= 1e-3`.
    let c_nom = solve_chebyshev_ball_lp(&sys.a_rows, &sys.b_rhs, None, sys.q_rows, 1, false);
    assert_eq!(c_nom.status, ChebStatus::Optimal);
    assert!(
        c_nom.radius >= 1.5e-6,
        "expected nominal radius ~2e-6, got {}",
        c_nom.radius
    );

    // 1) Inject a slope error in f_z_red[0] compensated at `c_nom.center` so center primal/dual
    //    stay exact (`ball_dual_sc == pad_r / s_d >= 1e-3` purely from export round-trip padding)
    //    while `col_stat_sc` yields a Tier-2 non-dual residual. Verify `non_dual_cert_max` cleanly
    //    separates non-dual residual from `ball_dual_sc >= 1e-3`, and `polish_region_for_export`
    //    closes to <= 1e-9 via pre-clamp + DD.
    let mut sys_pert = sys.clone();
    sys_pert.used_qr_protection = true;
    sys_pert.used_eft_ir = true;
    let slope_pert = 5e-3_f64;
    sys_pert.f_z_red[0] += slope_pert;
    sys_pert.g_z_red[0] -= slope_pert * c_nom.center[0];
    let m_pert = eval_ball_metrics_5(&prob, &sys_pert, &c_nom.center, c_nom.radius, &mut ws)
        .expect("eval_ball_metrics_5 on perturbed sys");
    assert!(
        m_pert.ball_dual_sc >= 1e-3,
        "expected pad_r / s_d >= 1e-3 to trigger DD-gate mask, got {:.3e}",
        m_pert.ball_dual_sc
    );
    assert!(
        m_pert.non_dual_cert_max > 1e-9 && m_pert.non_dual_cert_max < 1e-3,
        "expected non_dual_cert_max in (1e-9, 1e-3), got {:.3e}",
        m_pert.non_dual_cert_max
    );

    let mut c_exp = c_nom.center.clone();
    let mut r_exp = c_nom.radius;
    let mut rl_exp = c_nom.r_lower_64;
    let mut lb_exp = false;
    let out = polish_region_for_export(
        &prob,
        &mut sys_pert,
        &mut c_exp,
        &mut r_exp,
        &mut rl_exp,
        &mut lb_exp,
        1e-6,
        &mut ws,
    )
    .expect("pre-clamp + DD upgrade closure must succeed without NumericalError");
    match out {
        PolishExportOutcome::KeepRegion(res) => {
            assert!(
                res.is_finite() && res <= 1e-9,
                "post-polish residual {res:.3e} > 1e-9"
            );
        }
        other => panic!("expected KeepRegion, got {other:?}"),
    }
    assert!(r_exp >= 1e-6 && r_exp <= c_nom.radius);
    let m_after =
        eval_ball_metrics_5(&prob, &sys_pert, &c_exp, r_exp, &mut ws).expect("post-polish metrics");
    assert!(
        m_after.ball_max.is_finite() && m_after.ball_max <= 1e-9,
        "post-polish ball_max {:.3e} > 1e-9",
        m_after.ball_max
    );

    // 2) Non-tight interior ball must clear per-row dual cancellation without false dual violation.
    let m_inner = eval_ball_metrics_5(&prob, &sys_pert, &c_exp, 0.5 * r_exp, &mut ws)
        .expect("interior ball metrics");
    assert!(
        m_inner.ball_dual_sc == 0.0 && m_inner.fast_max <= 5e-10,
        "non-tight high-slope dual must pass cleanly (got {m_inner:?})"
    );

    // 3) Genuine high-slope violation and tampered g_lam MUST still be 100% intercepted!
    let mut sys_tamper = sys_pert.clone();
    sys_tamper.g_lam[0] += 10.0;
    let m_tamper = eval_ball_metrics_5(
        &prob,
        &sys_tamper,
        &c_nom.center,
        c_nom.radius + 1e-12,
        &mut ws,
    )
    .expect("tampered eval_ball_metrics_5");
    assert!(
        m_tamper.ball_dual_sc > 5e-10,
        "tampered high-slope g_lam must still be caught (got {m_tamper:?})"
    );
    let (mut rad_bad, mut rl_bad, mut lb_bad, mut rb_bad) = (
        c_nom.radius + 5e-11,
        c_nom.radius + 5e-11,
        false,
        c_nom.radius + 5e-11,
    );
    assert!(
        !try_clamp_radius_for_high_slope_dual_with_sens(
            &prob,
            &sys_pert,
            &c_nom.center,
            &mut rad_bad,
            &mut rl_bad,
            &mut lb_bad,
            &mut rb_bad,
            1e-6,
            0.0,
            None,
            None,
            0.0,
        ),
        "violation > max_rt_clamp must NEVER be masked by clamp"
    );
    let mut sys_fixed = sys_pert.clone();
    assert!(
        polish_region_law_ball(
            &prob,
            &mut sys_fixed,
            &c_nom.center,
            c_nom.radius + 5e-11,
            &mut ws
        )
        .is_err(),
        "fixed-ball audit must reject genuine high-slope dual violation"
    );

    // 4) End-to-end explicit solve + independent zero-trust verification.
    let sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(1e-6));
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "solver max_kkt {:.3e} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );
    let rep = verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.kkt_failures == 0 && rep.max_kkt_err <= 1e-9,
        "high-slope pad_r dense-H problem must pass empqp-verify: status={:?} max_kkt={:.3e} reasons={:?}",
        rep.status,
        rep.max_kkt_err,
        rep.fail_reasons
    );
}

#[test]
fn test_high_dual_slope_dense_h_end_to_end_1e6() {
    use empqp_verify::verify_solution;

    // Self-contained synthetic multi-region high-dual-slope dense-H mpQP.
    let h = vec![1.0, 0.7, 0.2, 0.7, 0.5, 0.14, 0.2, 0.14, 1.0];
    let a0 = [1e-7_f64, 0.7e-7_f64];
    let a1 = [1e-7_f64, 0.7e-7_f64 + 1e-12_f64];
    let slope_n = 4e12_f64;
    let c0 = 0.73_f64;
    let half_w = 2e-6_f64;
    let sum_lam = 2.0 * slope_n * half_w;
    let da1 = a1[1] - a0[1];
    let f0 = -(a0[0] * sum_lam);
    let f1 = -(a0[1] * sum_lam + da1 * slope_n * (c0 + half_w));
    let fth1 = (da1 * slope_n) / 5.0;
    let a = vec![
        a0[0], a0[1], 0.0, a1[0], a1[1], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
    ];
    let raw = make_raw(
        3,
        4,
        2,
        h,
        vec![f0, f1, 0.1],
        vec![0.0, 0.0, fth1, 0.0, 0.6, -0.4],
        a,
        vec![0.0, 0.0, 0.4, 0.4],
        vec![0.0, 0.0, 0.0, 0.0, 0.2, -0.1, -0.1, 0.2],
        vec![-5.0, -5.0],
        vec![5.0, 5.0],
    );
    let settings = SolveSettings {
        threads: 1,
        ..SolveSettings::with_min_radius(1e-6)
    };
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(
        sol.status,
        SolveStatus::Solved,
        "dense-H high-slope mpQP at r_cut=1e-6 must solve cleanly (got {:?})",
        sol.status
    );
    assert!(sol.n_regions > 0);
    assert!(
        sol.diagnostics.max_kkt_residual <= 1e-9,
        "max_kkt_residual = {:.3e} > 1e-9",
        sol.diagnostics.max_kkt_residual
    );
    let rep = verify_solution(&raw, &sol);
    assert!(
        rep.passed && rep.kkt_failures == 0 && rep.max_kkt_err <= 1e-9,
        "empqp-verify failed: status={:?} kkt_failures={} max_kkt={:.3e} reasons={:?}",
        rep.status,
        rep.kkt_failures,
        rep.max_kkt_err,
        rep.fail_reasons
    );
}

#[test]
fn test_tier2_near_nullspace_g_lam_blocked() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_polish::{eval_ball_metrics_5, polish_region_for_export, PolishExportOutcome};
    use crate::prof::PhaseProfiler;
    use empqp_core::lp::{solve_chebyshev_ball_lp, ChebStatus};
    use empqp_core::problem::NormalizedProblem;

    // Based on `test_high_slope_pad_r_dd_gate_and_preclamp_closure`:
    // Ill-conditioned active matrix `a0=[1e-7, 0.7e-7]`, `a1=[1e-7, 0.7e-7 + 1e-12]` whose
    // near-nullspace direction `delta_g_lam = [+1.0, -1.0]` perturbs stationarity by only
    // `1e-12 / s_d ~ 2.3e-13 << 1e-9`, while masking a real `-0.4` (`0.093 >> 1e-9`) dual
    // violation at the ball endpoint if `!check_tier1_dual_sens` skips `eval_ball_metrics_5_eft`.
    let h = vec![1.0, 0.7, 0.7, 0.5];
    let a0 = [1e-7_f64, 0.7e-7_f64];
    let a1 = [1e-7_f64, 0.7e-7_f64 + 1e-12_f64];
    let slope_n = 4e12_f64;
    let c0 = 0.73_f64;
    let half_w = 2e-6_f64;
    let sum_lam = 2.0 * slope_n * half_w;
    let da1 = a1[1] - a0[1];
    let f0 = -(a0[0] * sum_lam);
    let f1 = -(a0[1] * sum_lam + da1 * slope_n * (c0 + half_w));
    let fth1 = (da1 * slope_n) / 5.0;

    let raw = make_raw(
        2,
        2,
        1,
        h,
        vec![f0, f1],
        vec![0.0, fth1],
        vec![a0[0], a0[1], a1[0], a1[1]],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![-5.0],
        vec![5.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid dense-H problem");
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    let key = ActiveSetKey::from_indices(2, &[0, 1]);
    let KktEvalResult::Evaluated { sys, cheb, .. } =
        evaluate_active_set(&prob, &key, 1e-6, &mut ws, &mut prof, false)
    else {
        panic!("expected active set {{0, 1}} to evaluate");
    };
    assert_eq!(cheb.status, ChebStatus::Optimal);
    let c_nom = solve_chebyshev_ball_lp(&sys.a_rows, &sys.b_rhs, None, sys.q_rows, 1, false);
    assert_eq!(c_nom.status, ChebStatus::Optimal);

    // Choose `(c_bad, r_bad)` so left edge `c_bad - r_bad = c0 - half_w - 1e-13` (true `lam_0 = -0.4`,
    // scaled violation `|-0.4| / s_d ~= 0.093 >> 1e-9`) and right edge `c_bad + r_bad = c0 + half_w - 5e-13`
    // (true `lam_1 = +2.0`). Injecting near-nullspace `delta_g_lam = [+1.0, -1.0]` into Tier-2 `sys`
    // makes BOTH tampered slacks strictly positive (`+0.6 >> err_d_0` and `+1.0 >> err_d_1`) with
    // stationarity shift `1e-12 / s_d ~ 2.3e-13 << 1e-9`.
    let mut sys_tampered = sys.clone();
    sys_tampered.used_qr_protection = true;
    sys_tampered.used_eft_ir = true;
    sys_tampered.g_lam[0] += 1.0;
    sys_tampered.g_lam[1] -= 1.0;
    for (ri, &rk) in sys_tampered.row_kinds.iter().enumerate() {
        if rk == crate::kkt::RowKind::Dual(0) {
            sys_tampered.b_rhs[ri] += 2.5e-13;
        }
    }
    let mut c_bad = c_nom.center.clone();
    c_bad[0] -= 3.0e-13;
    let r_bad = half_w - 2.0e-13;

    // 1) `eval_ball_metrics_5` MUST route to `eval_ball_metrics_5_eft` and expose `ball_dual_sc ~ 0.037`
    //    even though `non_dual_fast_max` stays `~2.3e-13 << 1e-9` under near-nullspace tampering.
    let m_bad = eval_ball_metrics_5(&prob, &sys_tampered, &c_bad, r_bad, &mut ws)
        .expect("eval_ball_metrics_5 on tampered Tier-2 sys");
    assert!(
        m_bad.non_dual_fast_max <= 1e-12 && m_bad.ball_dual_sc > 1e-2 && m_bad.fast_max > 1e-2,
        "near-nullspace delta_g_lam=[+1,-1] escaped Tier-2 eval_ball_metrics_5: {m_bad:?}"
    );

    // 2) Fixed-ball `polish_region_law_ball` at `(c_bad, r_bad)` MUST reject (Err).
    let mut sys_fixed = sys_tampered.clone();
    let res_fixed =
        crate::kkt_polish::polish_region_law_ball(&prob, &mut sys_fixed, &c_bad, r_bad, &mut ws);
    assert!(
        res_fixed.is_err(),
        "fixed-ball polish accepted tampered ball with 0.093 dual violation: {res_fixed:?}"
    );

    // 3) `polish_region_for_export` with `r_cut = 1e-6` MUST NOT early-exit keeping `(c_bad, r_bad)`:
    //    if it returns `KeepRegion`, the exported ball MUST be repaired inside true `[c0-half_w, c0+half_w]`.
    let mut c_exp = c_bad;
    let mut r_exp = r_bad;
    let mut rl_exp = r_bad;
    let mut lb_exp = false;
    let res_exp = polish_region_for_export(
        &prob,
        &mut sys_tampered,
        &mut c_exp,
        &mut r_exp,
        &mut rl_exp,
        &mut lb_exp,
        1e-6,
        &mut ws,
    );
    if let Ok(PolishExportOutcome::KeepRegion(kkt_out)) = res_exp {
        let true_lam0_lo = slope_n * ((c_exp[0] - r_exp) - (c0 - half_w));
        assert!(
            kkt_out <= 1e-9 && true_lam0_lo >= -1e-9 * 5.0,
            "polish_region_for_export kept violating ball: kkt={kkt_out:.3e} true_lam0_lo={true_lam0_lo:.3e}"
        );
    }
}

#[test]
fn test_eval_ball_metrics_none_fail_closed() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_polish::{eval_ball_metrics_5, polish_region_for_export, PolishExportOutcome};
    use crate::prof::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    // Simple 1-var, 2-ineq, 1-param mpQP: `min 0.5 z^2 - theta z s.t. z <= 0.5, z <= 0.5`.
    // Use `k = 2 > n_red = 1` (`!can_polish`) so Tier-2 polish & DD cannot overwrite the system,
    // and test two `eval_ball_metrics_5 == None` triggers:
    //   (a) `g_lam[0] = NaN`
    //   (b) `radius = NaN` (where `check_orig_kkt_at(center)` alone returns `0.0 <= 1e-9`!)
    // Both MUST fail closed (never returning `Ok(KeepRegion(_))`).
    let raw = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![0.5, 0.5],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 1D problem");
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    let key = ActiveSetKey::from_indices(2, &[0]);
    let KktEvalResult::Evaluated { sys, cheb, .. } =
        evaluate_active_set(&prob, &key, 1e-6, &mut ws, &mut prof, false)
    else {
        panic!("expected active set {{0}} to evaluate");
    };

    // Case (a): Tier-2 `sys` with `g_lam[0] = NaN` and `!can_polish` (`active_ineq.len() = 2 > n_red = 1`).
    let mut sys_nan = sys.clone();
    sys_nan.used_qr_protection = true;
    sys_nan.used_eft_ir = true;
    sys_nan.active_ineq = vec![0, 0];
    sys_nan.g_lam = vec![f64::NAN, 0.0];
    sys_nan.f_lam = vec![1.0, 0.0];
    assert!(
        eval_ball_metrics_5(&prob, &sys_nan, &cheb.center, cheb.radius, &mut ws).is_none(),
        "g_lam=NaN must force eval_ball_metrics_5 == None"
    );
    let mut c_a = cheb.center.clone();
    let mut r_a = cheb.radius;
    let mut rl_a = cheb.r_lower_64;
    let mut lb_a = false;
    let res_a = polish_region_for_export(
        &prob,
        &mut sys_nan,
        &mut c_a,
        &mut r_a,
        &mut rl_a,
        &mut lb_a,
        1e-6,
        &mut ws,
    );
    assert!(
        !matches!(res_a, Ok(PolishExportOutcome::KeepRegion(_))),
        "g_lam=NaN (eval_ball_metrics_5==None) must fail closed, got {res_a:?}"
    );

    // Case (b): Valid law at center (`check_orig_kkt_at == 0.0`) with `!can_polish` (`k = 2 > n_red = 1`)
    // and `radius = NaN` so `eval_ball_metrics_5 == None` must fail closed rather than keeping the region.
    let mut sys_rnan = sys;
    sys_rnan.used_qr_protection = true;
    sys_rnan.used_eft_ir = true;
    sys_rnan.active_ineq = vec![0, 0];
    sys_rnan.g_lam = vec![sys_rnan.g_lam[0], 0.0];
    sys_rnan.f_lam = vec![sys_rnan.f_lam[0], 0.0];
    let mut c_b = cheb.center;
    let mut r_b = f64::NAN;
    let mut rl_b = f64::NAN;
    let mut lb_b = false;
    assert!(
        eval_ball_metrics_5(&prob, &sys_rnan, &c_b, r_b, &mut ws).is_none(),
        "radius=NaN must force eval_ball_metrics_5 == None"
    );
    let res_b = polish_region_for_export(
        &prob,
        &mut sys_rnan,
        &mut c_b,
        &mut r_b,
        &mut rl_b,
        &mut lb_b,
        1e-6,
        &mut ws,
    );
    assert!(
        !matches!(res_b, Ok(PolishExportOutcome::KeepRegion(_))),
        "radius=NaN (eval_ball_metrics_5==None) must fail closed, got {res_b:?}"
    );
}

#[test]
fn test_align_anchored_row_f64_p7_periodic_and_aperiodic() {
    use empqp_core::cpu::fmadd;
    use empqp_core::eft::{eft_dot, two_prod, two_sum};

    let base_f = [
        -7.834_129_1e5_f64,
        6.412_883_7e5,
        -5.291_774_3e5,
        8.124_551_9e5,
        -4.773_108_2e5,
        6.952_441_6e5,
        -3.618_927_5e5,
    ];
    let base_apt = [
        0.317_421_89_f64,
        -0.482_119_73,
        0.619_304_51,
        0.274_881_17,
        -0.553_912_46,
        0.411_765_83,
        -0.388_249_11,
    ];
    let target = 0.371_25_f64;
    let nz_ctr = [1.3_f64, -2.1, 0.7, -0.4, 3.2, -1.5, 0.9];
    let z_ctr = [0.0_f64; 7];

    let eval_norm_orig =
        |rf: &[f64], g: f64, apt: &[f64], sc: &[f64], ctr: &[f64], tho: &[f64]| -> (f64, f64) {
            let (fh, fl) = eft_dot(rf, apt);
            let (sh, sl) = two_sum(g, fh);
            let zn = sh + (sl + fl);
            let en = (zn - target).abs();

            let mut f_orig = [0.0f64; 7];
            let (mut g_hi, mut g_lo) = (g, 0.0f64);
            for t in 0..7 {
                f_orig[t] = rf[t] / sc[t];
                if ctr[t] != 0.0 {
                    let (sp, se) = two_prod(-f_orig[t], ctr[t]);
                    let (nh, nl) = two_sum(g_hi, sp);
                    g_hi = nh;
                    g_lo += nl + se;
                }
            }
            let g_orig = g_hi + g_lo;
            let (oh, ol) = eft_dot(&f_orig, tho);
            let (osh, osl) = two_sum(g_orig, oh);
            let zo = osh + (osl + ol);
            let eo = (zo - target).abs();
            (en, eo)
        };

    // (label, scales, center, n_perturb, max_allowed_err)
    // Note: for `sc=3.0` (`3^7 = 2187` residues at `|F_z| ~ 8e5`), the exact theoretical
    // `±0.5 * |diff|` floor is `~1e-13`; for `sc=5.0` (`5^7 = 78125`) it is `~1e-15`.
    let cases: &[(&str, [f64; 7], [f64; 7], usize, f64)] = &[
        ("sc=5.0 ctr=0", [5.0; 7], z_ctr, 12, 5e-14),
        ("sc=5.0 ctr!=0", [5.0; 7], nz_ctr, 6, 5e-12),
        ("sc=3.0 ctr=0", [3.0; 7], z_ctr, 6, 2e-13),
        ("sc=3.0 ctr!=0", [3.0; 7], nz_ctr, 4, 5e-12),
        ("sc=7.0 ctr=0", [7.0; 7], z_ctr, 6, 5e-14),
        ("sc=7.0 ctr!=0", [7.0; 7], nz_ctr, 4, 5e-12),
        ("sc=0.1 ctr=0", [0.1; 7], z_ctr, 6, 5e-12),
        ("sc=0.1 ctr!=0", [0.1; 7], nz_ctr, 4, 5e-10),
        ("sc=1.7 ctr=0", [1.7; 7], z_ctr, 6, 5e-12),
        ("sc=1.7 ctr!=0", [1.7; 7], nz_ctr, 4, 5e-10),
        (
            "mixed ctr!=0",
            [2.0, 5.0, 3.0, 5.0, 4.0, 7.0, 5.0],
            nz_ctr,
            4,
            5e-12,
        ),
    ];

    for &(label, sc, ctr, n_pert, max_err) in cases {
        for k in 0..n_pert {
            let mut apt = base_apt;
            for t in 0..7 {
                let delta = ((k as f64 + 1.0) * 1.37e-7)
                    * if (k + t) % 2 == 0 { 1.0 } else { -1.0 }
                    * (1.0 + 0.13 * t as f64);
                apt[t] += delta;
            }
            let mut tho = [0.0f64; 7];
            for t in 0..7 {
                tho[t] = fmadd(sc[t], apt[t], ctr[t]);
            }
            let mut rf = base_f;
            let g = crate::kkt_dd::align_anchored_row_f64_with_radius(
                &mut rf,
                target,
                &apt,
                Some((&sc, &ctr, &tho)),
                0.0,
            );
            let (en, eo) = eval_norm_orig(&rf, g, &apt, &sc, &ctr, &tho);
            let err = en.max(eo);
            assert!(
                err.is_finite() && err <= max_err,
                "align_anchored_row_f64 [{label}] pert={k}: en={en:.3e} eo={eo:.3e} > {max_err:.3e}"
            );
            // Verify slopes stayed within a bounded ULP neighborhood.
            for t in 0..7 {
                let rel = (rf[t] - base_f[t]).abs() / base_f[t].abs();
                assert!(
                    rel <= 1e-13,
                    "align_anchored_row_f64 [{label}] pert={k} coord={t}: excessive slope rel shift {rel:.3e}"
                );
            }
        }
    }

    // Dual row (`orig_ctx = None`) spiral-order minimum-ULP check.
    let mut dual_f = base_f.map(|v| v * 1e3);
    let dual_orig = dual_f;
    let g_dual =
        crate::kkt_dd::align_anchored_row_f64_with_radius(&mut dual_f, 1.25, &base_apt, None, 0.0);
    let (dh, dl) = eft_dot(&dual_f, &base_apt);
    let (dsh, dsl) = two_sum(g_dual, dh);
    let dual_err = ((dsh + (dsl + dl)) - 1.25).abs();
    assert!(
        dual_err <= 1e-14,
        "dual align_anchored_row_f64 residual {dual_err:.3e} > 1e-14"
    );
    for t in 0..7 {
        let ulp_diff = (dual_f[t].to_bits() as i128 - dual_orig[t].to_bits() as i128).abs();
        assert!(
            ulp_diff <= 24,
            "dual align_anchored_row_f64 coord={t} shifted by {ulp_diff} ULPs > 24"
        );
    }
}

#[test]
fn test_dd_p7_high_cancellation_theta_scale_5_orig_kkt() {
    use empqp_core::cpu::fmadd;
    use empqp_core::problem::NormalizedProblem;

    // Synthetic p=7 near-parallel active constraints (`|F_z| ~ 5e5..9e5`, `|g_z| ~ 5e5`,
    // `|z(apt)| ~ 1`, `|lam(apt)| ~ 2e3`, `theta_scale = 5.0`) reproducing high-cancellation
    // complementarity amplification under both `theta_center = 0` and nonzero `theta_center`.
    let n = 2usize;
    let m = 2usize;
    let p = 7usize;
    let h = vec![2.0, 0.3, 0.3, 1.5];
    let eps_a = 1e-4_f64;
    let a = vec![1.0, 1.0, 1.0, 1.0 + eps_a];
    let b_th0 = [0.11_f64, -0.17, 0.13, -0.19, 0.09, -0.15, 0.12];
    let b_th_diff = [12.3_f64, -15.7, 11.1, 16.4, -13.9, 14.2, -10.8];
    let mut b_th = Vec::with_capacity(m * p);
    b_th.extend_from_slice(&b_th0);
    for t in 0..p {
        b_th.push(b_th0[t] + b_th_diff[t]);
    }
    let f = vec![-2500.0, -2499.9];
    let f_th = vec![
        0.001, -0.0012, 0.0008, -0.0015, 0.0011, -0.0009, 0.0014, -0.0011, 0.0009, -0.0013, 0.0012,
        -0.0008, 0.0015, -0.001,
    ];
    let base_apt = [0.21_f64, -0.34, 0.17, 0.29, -0.41, 0.15, -0.26];

    let centers: &[(&str, [f64; 7])] = &[
        ("ctr=0", [0.0; 7]),
        ("ctr!=0", [1.3, -0.7, 0.4, -1.1, 0.9, -0.5, 0.8]),
    ];
    for &(label, ctr) in centers {
        let thmin: Vec<f64> = ctr.iter().map(|&c| c - 5.0).collect();
        let thmax: Vec<f64> = ctr.iter().map(|&c| c + 5.0).collect();
        // Anchor `b` at `base_apt` so `z(base_apt) = [0.5, 0.5]`, `lam ~ [1000, 1500]`,
        // and `F_z * apt + g_z` cancels from `~5e5..9e5` down to `0.5`.
        let mut dot0 = 0.0f64;
        let mut dot_diff = 0.0f64;
        for t in 0..p {
            let th_o = fmadd(5.0, base_apt[t], ctr[t]);
            dot0 = fmadd(b_th0[t], th_o, dot0);
            dot_diff = fmadd(b_th_diff[t], th_o, dot_diff);
        }
        let b0 = 1.0 - dot0;
        let b = vec![b0, b0 - dot_diff + 0.5 * eps_a];
        let raw = make_raw(
            n,
            m,
            p,
            h.clone(),
            f.clone(),
            f_th.clone(),
            a.clone(),
            b,
            b_th.clone(),
            thmin,
            thmax,
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("valid p=7 high-cancellation problem");
        for pert in 0..8usize {
            let mut apt = base_apt;
            for t in 0..p {
                apt[t] +=
                    (pert as f64 + 1.0) * 1.1e-9 * if (pert + t) % 2 == 0 { 1.0 } else { -1.0 };
            }
            let mut f_z_red = vec![0.0f64; n * p];
            let mut g_z_red = vec![0.0f64; n];
            let mut f_lam = vec![0.0f64; 2 * p];
            let mut g_lam = vec![0.0f64; 2];
            test_dd_solve_active_kkt_laws(
                &prob,
                &[0, 1],
                Some(&apt),
                &mut f_z_red,
                &mut g_z_red,
                &mut f_lam,
                &mut g_lam,
            )
            .expect("dd_solve_active_kkt_laws must succeed");

            // Confirm true high-cancellation regime (`|F_z| >= 5e5`).
            let max_fz = f_z_red.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(max_fz >= 5e5, "expected |F_z| >= 5e5, got {max_fz:.3e}");

            let mut f_z_orig = vec![0.0f64; n * p];
            let mut g_z_orig = vec![0.0f64; n];
            prob.law_red_to_orig(&f_z_red, &g_z_red, &mut f_z_orig, &mut g_z_orig);

            let mut th_orig = vec![0.0f64; p];
            prob.theta_norm_to_orig(&apt, &mut th_orig);
            let mut z_orig = vec![0.0f64; n];
            for i in 0..n {
                let (dh, dl) = empqp_core::eft::eft_dot(&f_z_orig[i * p..(i + 1) * p], &th_orig);
                let (sh, sl) = empqp_core::eft::two_sum(g_z_orig[i], dh);
                z_orig[i] = sh + (sl + dl);
            }
            let mut lam = vec![0.0f64; m];
            for r in 0..2 {
                let (dh, dl) = empqp_core::eft::eft_dot(&f_lam[r * p..(r + 1) * p], &apt);
                let (sh, sl) = empqp_core::eft::two_sum(g_lam[r], dh);
                lam[r] = sh + (sl + dl);
            }
            let res = verify_kkt_orig(&raw, &th_orig, &z_orig, &lam);
            assert!(
                res.stationarity <= 5e-10
                    && res.primal <= 5e-10
                    && res.dual <= 5e-10
                    && res.comp <= 5e-10,
                "DD p=7 theta_scale=5.0 [{label}] pert={pert}: stat={:.3e} prim={:.3e} dual={:.3e} comp={:.3e}",
                res.stationarity,
                res.primal,
                res.dual,
                res.comp
            );
        }
    }
}

#[test]
fn test_exported_f_orig_ball_slope_guard_theta_scale_5() {
    // Non-pow2 `theta_scale = 5.0` where `a_0^T F_z_red` cancels to 0 in
    // normalized coordinates, while `F_orig[i,j] = F_z_red[i,j] / 5.0` introduces ~0.5*eps*|F|
    // slope quantization amplified by `lam = 2000` and `r_b = 0.05` into ball comp > 1e-9.
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;
    let p = 7usize;
    let n = 2usize;
    let mut b_th = vec![0.0f64; p];
    let mut f_z_red = vec![0.0f64; n * p];
    for j in 0..p {
        let mut v = 1_048_576.0f64 + (j as f64) * 17.0;
        while (((3.0 * v) / 5.0) * 5.0 + ((-v) / 5.0) * 5.0 - 2.0 * v).abs() < 1e-11 {
            v = f64::from_bits(v.to_bits() + 1);
        }
        f_z_red[j] = 3.0 * v;
        f_z_red[p + j] = -v;
        b_th[j] = (2.0 * v) / 5.0;
    }
    let raw2 = make_raw(
        n,
        1,
        p,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0; n],
        vec![0.0; n * p],
        vec![1.0, 1.0],
        vec![0.0],
        b_th,
        vec![-5.0; p],
        vec![5.0; p],
    );
    let prob2 = NormalizedProblem::from_raw(&raw2).expect("valid problem 2");
    let mut ws2 = crate::kkt::KktWorkspace::new(&prob2);
    let mut sys = crate::kkt::KktSystem::empty(ActiveSetKey::from_indices(1, &[0]), p);
    sys.active_ineq = vec![0];
    sys.f_z_red = f_z_red;
    sys.g_z_red = vec![0.0; n];
    sys.f_lam = vec![0.0; p];
    sys.g_lam = vec![2000.0];
    let center = vec![0.0; p];
    let m = crate::kkt_polish::eval_ball_metrics_5(&prob2, &sys, &center, 0.05, &mut ws2)
        .expect("metrics");
    assert!(
        !m.ball_max.is_finite() || m.ball_max > 1e-9,
        "exported F_orig slope quantization must trigger ball_max > 1e-9, got {:.3e}",
        m.ball_max
    );
}

#[test]
fn test_align_anchored_row_f64_strict_monotonicity() {
    // Greedy per-coord minimization breaks cross-coord cancellation;
    // Stage 2 MUST NEVER overwrite a better `row_f` with a regressed candidate.
    use empqp_core::eft::{eft_dot, two_sum};
    let sc = [2.0f64, 2.0, 2.0, 2.0, 1.7];
    let ctr = [10.0f64, 0.0, 0.0, 0.0, 0.0];
    let apt = [0.3125f64, -0.4375, 0.25, -0.1875, 0.61234567890123];
    let mut tho = [0.0f64; 5];
    for t in 0..5 {
        tho[t] = sc[t] * apt[t] + ctr[t];
    }
    let eval_max_err = |rf: &[f64], g: f64, target: f64| -> f64 {
        let (nh, nl) = eft_dot(rf, &apt);
        let (sh, sl) = two_sum(g, nh);
        let en = ((sh + (sl + nl)) - target).abs();
        let fo: Vec<f64> = (0..5).map(|t| rf[t] / sc[t]).collect();
        let (ch, cl) = eft_dot(&fo, &ctr);
        let (gh, gl) = two_sum(g, -ch);
        let g_orig = gh + (gl - cl);
        let (oh, ol) = eft_dot(&fo, &tho);
        let (soh, sol) = two_sum(g_orig, oh);
        let eo = ((soh + (sol + ol)) - target).abs();
        en.max(eo)
    };
    let target = 0.5f64;
    let init_f = [1.0e7f64, -1.0e7, 0.5e7, -0.5e7, 1.23456789e7];
    let (nh0, nl0) = eft_dot(&init_f, &apt);
    let (s0, e0) = two_sum(target, -nh0);
    let g0 = s0 + (e0 - nl0);
    let err0 = eval_max_err(&init_f, g0, target);
    let mut rf = init_f;
    let g_out = crate::kkt_dd::align_anchored_row_f64_with_radius(
        &mut rf,
        target,
        &apt,
        Some((&sc, &ctr, &tho)),
        0.0,
    );
    let err_out = eval_max_err(&rf, g_out, target);
    assert!(
        err_out <= err0 + 1e-30,
        "align_anchored_row_f64 regressed: err_out={err_out:.3e} > err0={err0:.3e}"
    );
}

#[test]
fn test_align_anchored_row_f64_radius_aware() {
    // Large ball radius `r_b = 0.5` with `theta_scale = 11.0` must never
    // accept multi-ULP slope shifts whose `pt_err + r_b * ||dF||_2` worsens unshifted error.
    use empqp_core::eft::{eft_dot, two_sum};
    let sc = [11.0f64; 4];
    let ctr = [0.0f64; 4];
    let apt = [0.1f64, -0.1, 0.1, -0.1];
    let tho = [1.1f64, -1.1, 1.1, -1.1];
    let target = 0.5f64;
    let r_b = 0.5f64;
    let init_f = [1.0e4f64, -1.2e4, 0.9e4, -1.1e4];
    let (nh0, nl0) = eft_dot(&init_f, &apt);
    let (s0, e0) = two_sum(target, -nh0);
    let g0 = s0 + (e0 - nl0);
    let (sh0, sl0) = two_sum(g0, nh0);
    let en0 = ((sh0 + (sl0 + nl0)) - target).abs();
    let fo0: Vec<f64> = (0..4).map(|t| init_f[t] / sc[t]).collect();
    let (oh0, ol0) = eft_dot(&fo0, &tho);
    let (soh0, sol0) = two_sum(g0, oh0);
    let err0 = en0.max(((soh0 + (sol0 + ol0)) - target).abs());

    let mut rf = init_f;
    let g_out = crate::kkt_dd::align_anchored_row_f64_with_radius(
        &mut rf,
        target,
        &apt,
        Some((&sc, &ctr, &tho)),
        r_b,
    );
    let df_l2 = (0..4)
        .map(|t| (rf[t] - init_f[t]).powi(2))
        .sum::<f64>()
        .sqrt();
    let (nh, nl) = eft_dot(&rf, &apt);
    let (sh, sl) = two_sum(g_out, nh);
    let en = ((sh + (sl + nl)) - target).abs();
    let fo: Vec<f64> = (0..4).map(|t| rf[t] / sc[t]).collect();
    let (oh, ol) = eft_dot(&fo, &tho);
    let (soh, sol) = two_sum(g_out, oh);
    let pt_err = en.max(((soh + (sol + ol)) - target).abs());
    let ball_err = pt_err + r_b * df_l2;
    assert!(
        ball_err <= err0 + 1e-30,
        "radius-aware align worsened ball error: {ball_err:.3e} > {err0:.3e} (df_l2={df_l2:.3e})"
    );
}

#[test]
fn test_align_anchored_row_f64_ug_small_ugo_large() {
    // `u_g <= tol` while `ctr = 50.0` gives `u_go >> tol`; Stage 2/3 must
    // still run on `so mod u_go` and eliminate the original-coordinate residual.
    use empqp_core::eft::{eft_dot, two_sum};
    let p = 7usize;
    let sc = [5.0f64; 7];
    let ctr = [50.0f64; 7];
    let cases: &[(&str, [f64; 7], [f64; 7], f64)] = &[
        (
            "sym_degenerate",
            [1.0e6; 7],
            [0.3, -0.3, 0.3, -0.3, 0.3, -0.3, 1e-6],
            1e-10,
        ),
        (
            "generic_cancel",
            [1.0e6, 1.0e6, 1.13e6, 1.13e6, 0.87e6, 0.87e6, 1.0e6],
            [0.313, -0.313, 0.277, -0.277, 0.193, -0.193, 1e-6],
            1e-13,
        ),
    ];
    for &(label, init_rf, apt, max_eo) in cases {
        let mut tho = [0.0f64; 7];
        for t in 0..p {
            tho[t] = sc[t] * apt[t] + ctr[t];
        }
        let mut rf = init_rf;
        let target = 0.5f64;
        let g_out = crate::kkt_dd::align_anchored_row_f64_with_radius(
            &mut rf,
            target,
            &apt,
            Some((&sc, &ctr, &tho)),
            0.0,
        );
        let (nh, nl) = eft_dot(&rf, &apt);
        let (sh, sl) = two_sum(g_out, nh);
        let en = ((sh + (sl + nl)) - target).abs();
        let fo: Vec<f64> = (0..p).map(|t| rf[t] / sc[t]).collect();
        let (ch, cl) = eft_dot(&fo, &ctr);
        let (gh, gl) = two_sum(g_out, -ch);
        let g_orig = gh + (gl - cl);
        let (oh, ol) = eft_dot(&fo, &tho);
        let (soh, sol) = two_sum(g_orig, oh);
        let eo = ((soh + (sol + ol)) - target).abs();
        assert!(
            en <= 1e-13 && eo <= max_eo,
            "u_g <= tol < u_go [{label}] failed: en={en:.3e} eo={eo:.3e} > {max_eo:.3e}"
        );
    }
}

#[test]
fn test_min_slack_unit_avx2_cross_row_inf_mask() {
    // `P = 3`, row 1 has `+Inf` in column 0 (`a_1[0] = +Inf`); AVX2
    // cross-row load of row 0 must mask lanes `P..4` so `Inf * 0.0` never poisons `min_s` to NaN.
    use empqp_core::types::ActiveSetKey;
    let mut sys = crate::kkt::KktSystem::empty(ActiveSetKey::empty(0), 3);
    sys.q_rows = 3;
    sys.a_rows = vec![1.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0];
    sys.b_rhs = vec![1.0, 1.0, 1.0];
    sys.row_err_norm = vec![0.0, 0.0, 0.0];
    let center = [-1.0, 0.0, 0.0];
    let (min_s, max_err) = crate::kkt_polish::min_slack_and_max_err_on_sys(true, &sys, &center);
    assert!(
        min_s.is_finite() && (min_s - 1.0).abs() <= 1e-15 && max_err == 0.0,
        "expected finite min_s=1.0 without cross-row Inf*0=NaN poisoning, got min_s={min_s:?} max_err={max_err:?}"
    );
}

#[test]
fn test_tier1_export_shifted_theta_center_and_k0_ineq_stat() {
    // Shifted theta_center Tier-1 export bound + k=0 inequality stationarity regression:
    // (1) Shifted theta_center (~1e6) with active k=2 must NOT pass `try_certified_tier1_export_bound`,
    //     and `eval_ball_metrics_5` must catch exported `g_orig` complementarity > 1e-9.
    // (2) `k == 0` non-pow2 `theta_scale = 7` inactive primal quantization (`u_exp ~ 1.3e-6`)
    //     must be caught by `eval_ball_metrics_5`.
    // (3) `k == 0` non-pow2 `theta_scale = 7` stationarity slope quantization (`~2e-9`)
    //     must be caught by `eval_ball_metrics_5`.
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // (1) Case A: choose `f` so `prob_a.f_red = f + f_th * theta_center == [0, -1, 0]`
    // (normalized stationarity is ~0 while exported `g_orig` complementarity is ~9.3e-7 >> 1e-9).
    let raw_a = make_raw(
        3,
        2,
        2,
        vec![1e-3, 0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 1e-3],
        vec![33000.3, -1.0, -11000.1],
        vec![-0.03, -0.003, 0.0, 0.0, 0.01, 0.001],
        vec![1.0, 0.0, 3.0, -1.0, 1e-3, -3.0],
        vec![0.0, 0.0],
        vec![0.0; 4],
        vec![1e6 - 1.0, 1e6 + 0.1 - 1.0],
        vec![1e6 + 1.0, 1e6 + 0.1 + 1.0],
    );
    let prob_a = NormalizedProblem::from_raw(&raw_a).expect("valid prob_a");
    let mut ws_a = crate::kkt::KktWorkspace::new(&prob_a);
    let mut sys_a = crate::kkt::KktSystem::empty(ActiveSetKey::from_indices(2, &[0, 1]), 2);
    sys_a.active_ineq = vec![0, 1];
    sys_a.g_z_red = vec![0.0, 0.0, 0.0];
    sys_a.f_z_red = vec![30.0, 3.0, 0.0, 0.0, -10.0, -1.0];
    sys_a.g_lam = vec![1e3, 1e3];
    sys_a.f_lam = vec![0.0; 4];
    sys_a.tier1_gram_amp = 0.0;
    sys_a.tier1_inv_r_fro = 1.0;
    sys_a.q_rows = 1;
    sys_a.a_rows = vec![1.0, 0.0];
    sys_a.b_rhs = vec![1.0];
    sys_a.row_err_norm = vec![0.0];
    let center_a = [0.0, 0.0];
    assert!(
        crate::kkt_polish::try_certified_tier1_export_bound(
            &prob_a, &sys_a, &center_a, 1e-2, 1e-2, 1e-7, None, &mut ws_a
        )
        .is_none(),
        "try_certified_tier1_export_bound must bail out on shifted theta_center export risk"
    );
    let m_a = crate::kkt_polish::eval_ball_metrics_5(&prob_a, &sys_a, &center_a, 1e-2, &mut ws_a)
        .expect("metrics_a");
    assert!(
        !m_a.ball_max.is_finite() || m_a.ball_max > 1e-9,
        "shifted theta_center export comp must exceed 1e-9, got {:.3e}",
        m_a.ball_max
    );

    // (2) [MEDIUM-A] k == 0 inactive primal export quantization:
    let raw_b = make_raw(
        2,
        1,
        2,
        vec![1e-10, 0.0, 0.0, 1e-10],
        vec![0.0, 0.0],
        vec![-3.0 / 7.0, 0.0, 1.0 / 7.0, 0.0],
        vec![1.0, 3.0],
        vec![1e-12],
        vec![0.0, 0.0],
        vec![-7.0, -7.0],
        vec![7.0, 7.0],
    );
    let prob_b = NormalizedProblem::from_raw(&raw_b).expect("valid prob_b");
    let mut ws_b = crate::kkt::KktWorkspace::new(&prob_b);
    let mut sys_b = crate::kkt::KktSystem::empty(ActiveSetKey::empty(1), 2);
    sys_b.g_z_red = vec![0.0, 0.0];
    // Normalized `a_0^T F_z_red == 0` while `F_orig = F_z_red / 7.0` has non-exact division by 7.
    sys_b.f_z_red = vec![3.0e10, 0.0, -1.0e10, 0.0];
    let center_b = [0.0, 0.0];
    let m_b = crate::kkt_polish::eval_ball_metrics_5(&prob_b, &sys_b, &center_b, 1.0, &mut ws_b)
        .expect("metrics_b");
    assert!(
        !m_b.ball_ineq_sc.is_finite() || m_b.ball_ineq_sc > 1e-9,
        "[MEDIUM-A] k==0 inactive primal export quantization must exceed 1e-9, got {:.3e}",
        m_b.ball_ineq_sc
    );

    // (3) [MEDIUM-A] k == 0 stationarity slope export quantization:
    let h01 = (1.0f64 / 3.0) - 1e-8;
    let raw_c = make_raw(
        2,
        0,
        1,
        vec![1.0, h01, h01, 1.0 / 9.0],
        vec![0.0, 0.0],
        vec![3.0, -1.0],
        vec![],
        vec![],
        vec![],
        vec![-7.0],
        vec![7.0],
    );
    let prob_c = NormalizedProblem::from_raw(&raw_c).expect("valid prob_c");
    let mut ws_c = crate::kkt::KktWorkspace::new(&prob_c);
    let mut sys_c = crate::kkt::KktSystem::empty(ActiveSetKey::empty(0), 1);
    sys_c.g_z_red = vec![0.0, 0.0];
    // Solve H * f = -f_th * 7 = [-21, 7]
    let det = 1.0 * (1.0 / 9.0) - h01 * h01;
    let f0 = ((1.0 / 9.0) * (-21.0) - h01 * 7.0) / det;
    let f1 = (-h01 * (-21.0) + 1.0 * 7.0) / det;
    sys_c.f_z_red = vec![f0, f1];
    let center_c = [0.0];
    let m_c = crate::kkt_polish::eval_ball_metrics_5(&prob_c, &sys_c, &center_c, 1.0, &mut ws_c)
        .expect("metrics_c");
    assert!(
        !m_c.ball_max.is_finite() || m_c.ball_max > 1e-9,
        "[MEDIUM-A] k==0 stationarity slope export quantization must exceed 1e-9, got {:.3e}",
        m_c.ball_max
    );
}

#[test]
fn test_12bit_compact_circuit_and_higham_guard() {
    use crate::kkt_mgs_qr::{
        is_licq_circuit_superset, verify_and_record_unwhitened_circuit, CompactCircuit,
        LicqCircuitEntry, SharedLicqCircuits, MAX_COMPACT_LICQ_M, MAX_LICQ_CIRCUIT_BITS,
    };
    use empqp_core::problem::NormalizedProblem;

    assert_eq!(MAX_LICQ_CIRCUIT_BITS, 16);
    // 1. 12-bit CompactCircuit packing/unpacking across data words + meta sentinel.
    let idx12 = [
        0, 5, 64, 129, 257, 513, 1025, 2049, 4097, 8193, 32_768, 65_533,
    ];
    let cc12 =
        CompactCircuit::from_indices(MAX_COMPACT_LICQ_M, &idx12).expect("valid 12-bit circuit");
    assert_eq!(cc12.len, 12);
    assert_eq!(cc12.idx[11], 65_533);
    assert!(cc12.is_valid_for(MAX_COMPACT_LICQ_M));
    assert!(CompactCircuit::from_indices(
        MAX_COMPACT_LICQ_M,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    )
    .is_none());

    let shared = SharedLicqCircuits::from_seed(MAX_COMPACT_LICQ_M, &[], &[]);
    assert!(shared.memory_bytes() >= 1024 * 40);
    shared.publish(LicqCircuitEntry::Compact(cc12));
    let (mut synced, mut l64, mut lcomp) = (0usize, Vec::new(), Vec::new());
    shared.sync_into(&mut synced, &mut l64, &mut lcomp);
    assert_eq!(synced, 1);
    assert_eq!(lcomp, vec![cc12]);
    assert!(is_licq_circuit_superset(
        &l64,
        &lcomp,
        &ActiveSetKey::from_indices(
            MAX_COMPACT_LICQ_M,
            &[0, 1, 5, 64, 129, 257, 513, 1025, 2049, 4097, 8193, 32_768, 65_533],
        ),
    ));
    // Bloom-colliding non-superset (replace 65_533 with 65_533 - 64).
    assert!(!is_licq_circuit_superset(
        &l64,
        &lcomp,
        &ActiveSetKey::from_indices(
            MAX_COMPACT_LICQ_M,
            &[
                0,
                5,
                64,
                129,
                257,
                513,
                1025,
                2049,
                4097,
                8193,
                32_768,
                65_533 - 64
            ],
        ),
    ));

    // 2. Verify `solve_small_gram` + Higham guard on an exact 12-row dependent circuit
    //    vs a full-rank 12-row near-dependent set (perturbation 1e-11 must be REJECTED).
    let n = 12usize;
    let m = 13usize; // rows 0..11 = e_0..e_10, row 11 = sum_{i=0..11} e_i (exact dep), row 12 = sum + 1e-11 e_11 (full rank)
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
    let mut a = vec![0.0f64; m * n];
    for i in 0..11 {
        a[i * n + i] = 1.0;
    }
    for i in 0..11 {
        a[11 * n + i] = 1.0;
        a[12 * n + i] = 1.0;
    }
    a[12 * n + 11] = 1e-11;
    let raw = make_raw(
        n,
        m,
        1,
        h,
        vec![0.0; n],
        vec![0.0; n],
        a,
        vec![1.0; m],
        vec![0.0; m],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 12D QP");
    let ws = crate::kkt::KktWorkspace::new(&prob);
    let supp: Vec<usize> = (0..11).collect();
    let (mut c64, mut ccomp) = (Vec::new(), Vec::new());
    let (ver_dep, rec_dep) = verify_and_record_unwhitened_circuit(
        &prob,
        &ws.pre.a_ineq_norms,
        11,
        &supp,
        None,
        &mut c64,
        &mut ccomp,
    );
    assert!(ver_dep, "exact 12-row linear dependence must be verified");
    assert!(rec_dep.is_some(), "exact 12-row circuit must be recorded");
    assert!(is_licq_circuit_superset(
        &c64,
        &ccomp,
        &ActiveSetKey::from_indices(m, &(0..12).collect::<Vec<_>>()),
    ));

    // Row 12 has orthogonal component 1e-11 -> sigma_min/sigma_max ~ 3e-12 > 1e-13 -> MUST NOT be misclassified.
    let (ver_full, rec_full) = verify_and_record_unwhitened_circuit(
        &prob,
        &ws.pre.a_ineq_norms,
        12,
        &supp,
        None,
        &mut c64,
        &mut ccomp,
    );
    assert!(
        !ver_full && rec_full.is_none(),
        "full-rank 12-row set must NEVER be misclassified as LICQ circuit"
    );
}

#[test]
fn test_stage_a_measured_residual_and_stage_b_lazy_parity() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::kkt_tier2::{assemble_tier2_system_ws, evaluate_tier2_unwhitened_prof};
    use crate::kkt_tier2_solve::{
        factor_tier2_qr_a_ws, factor_tier2_qr_h22_ws, solve_kkt_qr_nullspace_coarse_ws,
        solve_kkt_qr_nullspace_ws,
    };
    use empqp_core::lp::ChebStatus;
    use empqp_core::problem::NormalizedProblem;

    // 1. Stage-A measured residual bound on near-coplanar `a_svd ~ 1e-7` with sparse `r_b == 0`
    //    vs adversarial 2x2 valid region (must NEVER false-prune).
    let delta = 1e-7;
    let raw_nc = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![-1.0, 0.0], // z* = (1, 0), lam = (1, 0) for A = [[1,0],[1,delta]] if b = [1, 1]? Wait: Hz + A^T lam = -f => [1,0] + [l0+l1, delta*l1] = [1,0] => l0=l1=0
        vec![-0.5, 0.0],
        vec![1.0, 0.0, 1.0, delta],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_nc = NormalizedProblem::from_raw(&raw_nc).expect("valid near-coplanar QP");
    let mut ws_nc = KktWorkspace::new(&prob_nc);
    ws_nc.tier1.active_idx = vec![0, 1];
    let a_svd = factor_tier2_qr_a_ws(&prob_nc, &[0, 1], true, 1e-13, &mut ws_nc.tier2)
        .expect("full rank at delta=1e-7");
    assert!(a_svd < 1e-6);
    let fac = factor_tier2_qr_h22_ws(&prob_nc, 2, a_svd, &mut ws_nc.tier2).expect("h22 fac");
    let _ = solve_kkt_qr_nullspace_coarse_ws(&prob_nc, &fac, &mut ws_nc).expect("coarse solve");
    // Column t=0 has rhs_b = [0, 0] -> exact primal residual 0 -> coarse_stat_err_cols[1] must stay O(eps), NOT O(1/a_svd)!
    assert!(
        ws_nc.tier2.coarse_stat_err_cols[1] < 1e-12,
        "expected O(eps) measured stat bound for zero-rhs_b col, got {:.3e}",
        ws_nc.tier2.coarse_stat_err_cols[1]
    );
    // And evaluating valid active set {0} on near-coplanar problem must not falsely prune.
    let key0 = ActiveSetKey::from_indices(2, &[0]);
    ws_nc.tier1.active_idx = vec![0];
    match evaluate_tier2_unwhitened_prof(&prob_nc, &key0, 1e-6, 1e-9, None, &mut ws_nc, None) {
        KktEvalResult::Evaluated { cheb, .. } => {
            assert_eq!(cheb.status, ChebStatus::Optimal);
            assert!(cheb.r_lower_64 > 0.1, "valid region must be preserved");
        }
        other => panic!("unexpected outcome: {other:?}"),
    }

    // 2. Stage-B two-stage lazy tight-row refinement parity for `m_ineq = 100 >= 64`.
    let n = 3usize;
    let p = 2usize;
    let m = 100usize;
    let mut a = Vec::with_capacity(m * n);
    let mut b = Vec::with_capacity(m);
    let mut b_th = Vec::with_capacity(m * p);
    // Row 0: z0 <= 0.5 + 0.5*th0 (active candidate with valid region)
    a.extend_from_slice(&[1.0, 0.0, 0.0]);
    b.push(0.5);
    b_th.extend_from_slice(&[0.5, 0.0]);
    // Row 1: -z0 <= -0.8 + 0.0*th (contradicts row 0 when th0 < 0.6; valid region when th0 > 0.6!)
    a.extend_from_slice(&[-1.0, 0.0, 0.0]);
    b.push(-0.8);
    b_th.extend_from_slice(&[0.0, 0.0]);
    // Row 2: z1 <= -2.0 (always violated if z1 >= -1.0 -> makes any set forcing z1=0 infeasible via inactive row!)
    a.extend_from_slice(&[0.0, 1.0, 0.0]);
    b.push(5.0);
    b_th.extend_from_slice(&[0.0, 0.0]);
    // Row 3: z2 <= -0.5, Row 4: -z2 <= -0.6 (infeasible pair if row 3 is active -> z2=-0.5 violates row 4: -(-0.5)=0.5 > -0.6!)
    a.extend_from_slice(&[0.0, 0.0, 1.0]);
    b.push(-0.5);
    b_th.extend_from_slice(&[0.0, 0.0]);
    a.extend_from_slice(&[0.0, 0.0, -1.0]);
    b.push(-0.6);
    b_th.extend_from_slice(&[0.0, 0.0]);
    // Remaining 95 loose box/angled constraints so m - k >= 64 triggers lazy Stage B.
    for idx in 5..m {
        let ang = 0.07 * (idx as f64);
        a.extend_from_slice(&[ang.cos(), ang.sin(), 0.25 * (ang * 1.7).cos()]);
        b.push(10.0 + 0.01 * (idx as f64));
        b_th.extend_from_slice(&[0.05 * ang.sin(), 0.05 * ang.cos()]);
    }
    let raw_m100 = make_raw(
        n,
        m,
        p,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![-1.0, 0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -0.5, 0.0, 0.0],
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob_m100 = NormalizedProblem::from_raw(&raw_m100).expect("valid m=100 QP");
    let mut ws_eval = KktWorkspace::new(&prob_m100);
    let mut ws_ref = KktWorkspace::new(&prob_m100);

    // Compare `evaluate_tier2_unwhitened` (lazy Stage B) against direct full `assemble_tier2_system_ws`
    // across valid Region (`&[0]`), dual-infeasible (`&[2]`), and inactive-conflict (`&[3]`).
    for active in [&[0usize][..], &[2usize][..], &[3usize][..]] {
        let key = ActiveSetKey::from_indices(m, active);
        ws_eval.tier1.active_idx.clear();
        ws_eval.tier1.active_idx.extend_from_slice(active);
        let ev =
            evaluate_tier2_unwhitened_prof(&prob_m100, &key, 1e-6, 1e-9, None, &mut ws_eval, None);

        ws_ref.tier1.active_idx.clear();
        ws_ref.tier1.active_idx.extend_from_slice(active);
        let a_s = factor_tier2_qr_a_ws(&prob_m100, active, true, 1e-13, &mut ws_ref.tier2)
            .expect("full rank");
        let laws = solve_kkt_qr_nullspace_ws(&prob_m100, a_s, &mut ws_ref).expect("laws");
        let (ref_sys, ref_ci) =
            assemble_tier2_system_ws(&prob_m100, &key, &laws, None, &mut ws_ref);
        let ref_infeas = ref_ci || {
            let c = crate::kkt::solve_cheb_lp_sys(&mut ws_ref.cheb_scratch, &ref_sys, true, 1e-6);
            c.status == ChebStatus::Infeasible || c.r_upper_64 < 0.0
        };
        match ev {
            KktEvalResult::Evaluated { cheb, .. } => {
                let ev_infeas = cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 < 0.0;
                assert_eq!(
                    ev_infeas, ref_infeas,
                    "lazy Stage-B feasibility mismatch on active={active:?}"
                );
                if !ref_infeas {
                    assert!(
                        cheb.r_lower_64 >= 1e-6,
                        "valid region must survive lazy Stage B on active={active:?}"
                    );
                }
            }
            other => panic!("unexpected Stage-B eval outcome on active={active:?}: {other:?}"),
        }
    }
}

#[test]
fn test_kkt_dd_f64_input_quantization_noise_does_not_amplify_spurious_cut() {
    use crate::kkt::{KktWorkspace, RowKind};
    use crate::kkt_dd::dd_solve_and_assemble_tier2_ws;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // Reproduces an exact algebraic primal degeneracy mechanism in asymmetric MPC:
    // Row 2 is algebraically `((1 + rho) / rho) * Row 0 - (1 / rho) * Row 1` (`rho = 3.0`),
    // whose IEEE-754 `f64` representation carries `~0.25..1 ULP` quantization residual.
    // Row 3 has a genuine tiny slope `1e-11 * th0 <= 1e-11`, which MUST be preserved!
    let rho = 3.0f64;
    let c0 = (1.0 + rho) / rho; // 4/3 (non-dyadic f64 rounding)
    let c1 = -1.0 / rho; // -1/3 (non-dyadic f64 rounding)
    let a0 = [1.0, 0.3];
    let a1 = [0.2, 1.0];
    let b0 = 0.7;
    let b1 = 0.6;
    let bt0 = [0.8, -0.3];
    let bt1 = [-0.2, 0.9];
    // Combine in f64 so Row 2 has genuine IEEE-754 quantization dust relative to {Row 0, Row 1}.
    let a2 = [c0 * a0[0] + c1 * a1[0], c0 * a0[1] + c1 * a1[1]];
    let b2 = c0 * b0 + c1 * b1;
    let bt2 = [c0 * bt0[0] + c1 * bt1[0], c0 * bt0[1] + c1 * bt1[1]];
    // Row 3: real tiny parametric slope (`1e-11`) far above f64 quantization floor.
    let a3 = [0.0, 0.0];
    let b3 = 1e-11;
    let bt3 = [1e-11, 0.0];

    let raw = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.1, 0.1, 2.0],
        vec![-3.0, -3.0],
        vec![-2.0, 0.0, 0.0, -2.0],
        vec![a0[0], a0[1], a1[0], a1[1], a2[0], a2[1], a3[0], a3[1]],
        vec![b0, b1, b2, b3],
        vec![
            bt0[0], bt0[1], bt1[0], bt1[1], bt2[0], bt2[1], bt3[0], bt3[1],
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid degenerate QP");
    let mut ws = KktWorkspace::new(&prob);
    let key = ActiveSetKey::from_indices(4, &[0, 1]);
    ws.tier1.active_idx = vec![0, 1];

    let (sys, _laws, const_infeas) =
        dd_solve_and_assemble_tier2_ws(&prob, &key, 1.0, None, &mut ws)
            .expect("DD KKT solve must succeed on full-rank {0, 1}");
    assert!(
        !const_infeas,
        "f64 quantization dust on exact degenerate row 2 must NOT trigger const_infeas"
    );
    assert!(
        !sys.row_kinds.contains(&RowKind::Inactive(2)),
        "f64 quantization dust on degenerate row 2 must NOT be normalized into a spurious cut (row_kinds={:?})",
        sys.row_kinds
    );
    assert!(
        sys.row_kinds.contains(&RowKind::Inactive(3)),
        "genuine 1e-11 slope on row 3 must NOT be dropped by quantization floor (row_kinds={:?})",
        sys.row_kinds
    );
}

#[test]
fn test_presolve_dedup_non_pow2_scaled_duplicates_keeps_cliques_exact() {
    use crate::presolve::presolve_dedup_identical_ineq;
    use empqp_core::problem::NormalizedProblem;

    // Row 0: base row; Row 1: exact non-pow2 multiple (alpha = 3.0);
    // Row 2: exact non-pow2 multiple (alpha = 0.3 with f64 rounding);
    // Row 3: near-parallel differing by 1e-12 in b (MUST NOT be dropped);
    // Row 4: violates exact zero preservation (`a[1] = 1e-16` instead of `0.0`, MUST NOT be dropped);
    // Row 5: independent constraint.
    let s1 = 3.0f64;
    let s2 = 0.3f64;
    let raw = make_raw(
        2,
        6,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![
            1.0,
            0.0,
            s1 * 1.0,
            0.0,
            s2 * 1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1e-16,
            0.0,
            1.0,
        ],
        vec![0.5, s1 * 0.5, s2 * 0.5, 0.5 + 1e-12, 0.5, 0.5],
        vec![
            0.3,
            -0.2,
            s1 * 0.3,
            s1 * -0.2,
            s2 * 0.3,
            s2 * -0.2,
            0.3,
            -0.2,
            0.3,
            -0.2,
            0.0,
            0.4,
        ],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mut prob = NormalizedProblem::from_raw(&raw).expect("valid QP");
    assert_eq!(prob.m_ineq, 6);
    // Exact dyadic rational cliques must NOT conflate non-pow2 `0.3` with `1.0`.
    let dropped = presolve_dedup_identical_ineq(&mut prob);
    assert_eq!(
        dropped, 2,
        "must drop exactly the 2 non-pow2 scaled duplicates (rows 1 and 2), keeping rows 0, 3, 4, 5"
    );
    assert_eq!(prob.m_ineq, 4);
    assert_eq!(prob.ineq_orig_indices, vec![0, 3, 4, 5]);
}

#[test]
fn test_cheb_lp_deadline_aborts_without_forging_infeasible() {
    use empqp_core::cheb_lp::{solve_chebyshev_ball_lp_with_cert_deadline, ChebStatus};
    use std::time::{Duration, Instant};

    // Valid feasible 2D unit box with an already-expired deadline: must abort cleanly without
    // claiming Infeasible.
    let a = vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
    let b = vec![0.5, 0.5, 0.5, 0.5];
    let past = Instant::now() - Duration::from_millis(5);
    let mut cert = Vec::new();
    let res = solve_chebyshev_ball_lp_with_cert_deadline(
        &a,
        &b,
        None,
        4,
        2,
        true,
        Some(&mut cert),
        Some(1e-6),
        Some(past),
    );
    assert_ne!(
        res.status,
        ChebStatus::Infeasible,
        "expired deadline must never forge a false Infeasible certificate"
    );
}

#[test]
fn test_stage_b_non_unit_domain_poly_preserves_unit_box() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::kkt_tier2::{assemble_tier2_system_ws, evaluate_tier2_unwhitened_prof};
    use crate::kkt_tier2_solve::{factor_tier2_qr_a_ws, solve_kkt_qr_nullspace_ws};
    use empqp_core::lp::ChebStatus;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // m = 72 >= 64 triggers Stage-B two-stage lazy tight-row refinement;
    // non-unit `DomainPoly` (`a_th_norm_is_unit == false`) catches swapped `(include_unit_box, unit_rows)`!
    let (n, p, m) = (3usize, 2usize, 72usize);
    let mut a = Vec::with_capacity(m * n);
    let mut b = Vec::with_capacity(m);
    let mut b_th = Vec::with_capacity(m * p);
    // Row 0: z0 <= 1.8 - 1.0*th0; with f_z0 = 0, f_th = 0 -> lam0 = -z0 = th0 - 1.8 >= 0 => th0 >= 1.8!
    // Infeasible inside [-1, 1]^2, ONLY feasible outside the unit box (`th0 >= 1.8`)!
    // If `include_unit_box` was accidentally `false`, Phase B1 drops the unit box and misclassifies it!
    a.extend_from_slice(&[1.0, 0.0, 0.0]);
    b.push(1.8);
    b_th.extend_from_slice(&[-1.0, 0.0]);
    // Row 1: valid region inside [-1, 1]^2 (z0 <= 0.2 - 1.0*th0 -> lam0 = th0 - 0.2 >= 0 => th0 >= 0.2,
    // infeasible at theta=0 so Stage A/B must actually run the Chebyshev LP with non-unit DomainPoly!).
    a.extend_from_slice(&[1.0, 0.0, 0.0]);
    b.push(0.2);
    b_th.extend_from_slice(&[-1.0, 0.0]);
    for idx in 2..m {
        let ang = 0.09 * (idx as f64);
        a.extend_from_slice(&[ang.cos(), ang.sin(), 0.2 * (ang * 1.3).cos()]);
        b.push(10.0 + 0.01 * (idx as f64));
        b_th.extend_from_slice(&[0.02 * ang.sin(), 0.02 * ang.cos()]);
    }
    // Use H = diag(1.0, 1.0, 1e-12) so Stage A fails closed to Stage B (`H22Solver::Equil`),
    // guaranteeing both Case A and Case B execute `try_lazy_stage_b_refine_ws`!
    let raw = make_raw(
        n,
        m,
        p,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-12],
        vec![0.0; n],
        vec![0.0; n * p],
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let mut prob = NormalizedProblem::from_raw(&raw).expect("valid m=72 QP");
    // Attach a non-unit DomainPoly cut (`||[5, 12]||_2 = 13 != 1`, `5*th0 + 12*th1 <= 13*0.4`) so `unit_rows == false`.
    prob.k_th_norm = 1;
    prob.a_th_norm = vec![5.0, 12.0];
    prob.b_th_norm = vec![13.0 * 0.4];
    prob.b_th_norm_err = vec![0.0];
    prob.a_th_norm_is_unit = false;
    assert!(!prob.a_th_norm_is_unit);

    let mut ws = KktWorkspace::new(&prob);
    let mut ws_ref = KktWorkspace::new(&prob);

    // Case A: active {0} requires th0 >= 1.8 -> MUST be certified Infeasible inside [-1, 1]^2
    // (if `include_unit_box` was swapped to `false`, Stage B would drop the unit box!).
    let key0 = ActiveSetKey::from_indices(m, &[0]);
    ws.tier1.active_idx = vec![0];
    match evaluate_tier2_unwhitened_prof(&prob, &key0, 1e-6, 1e-9, None, &mut ws, None) {
        KktEvalResult::Evaluated { cheb, .. } => {
            assert!(
                cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 < 0.0,
                "active {{0}} (th0 >= 1.8) must be infeasible inside unit box, got {cheb:?}"
            );
        }
        other => panic!("unexpected outcome on active {{0}}: {other:?}"),
    }

    // Case B: active {1} is feasible inside [-1, 1]^2 & non-unit DomainPoly (`th0 >= 0.2`, `5*th0+12*th1 <= 5.2`).
    // Verify certified ball respects BOTH the unit box and the true norm `13.0` of the non-unit DomainPoly!
    let key1 = ActiveSetKey::from_indices(m, &[1]);
    ws.tier1.active_idx = vec![1];
    ws_ref.tier1.active_idx = vec![1];
    let a_s = factor_tier2_qr_a_ws(&prob, &[1], true, 1e-13, &mut ws_ref.tier2).unwrap();
    let laws_ref = solve_kkt_qr_nullspace_ws(&prob, a_s, &mut ws_ref).unwrap();
    let (sys_ref, ci_ref) = assemble_tier2_system_ws(&prob, &key1, &laws_ref, None, &mut ws_ref);
    assert!(!ci_ref);
    let cheb_ref = crate::kkt::solve_cheb_lp_sys(&mut ws_ref.cheb_scratch, &sys_ref, false, 1e-6);
    assert_eq!(cheb_ref.status, ChebStatus::Optimal);
    match evaluate_tier2_unwhitened_prof(&prob, &key1, 1e-6, 1e-9, None, &mut ws, None) {
        KktEvalResult::Evaluated { cheb, .. } => {
            assert_eq!(cheb.status, ChebStatus::Optimal);
            assert!(
                cheb.r_lower_64 >= 1e-6 && cheb.r_lower_64 <= cheb_ref.r_upper_64 + 1e-7,
                "Stage B with non-unit DomainPoly must certify valid radius ({} <= {})",
                cheb.r_lower_64,
                cheb_ref.r_upper_64
            );
            let c = &cheb.center;
            assert!(
                c[0].abs() + cheb.r_lower_64 <= 1.0 + 1e-7
                    && c[1].abs() + cheb.r_lower_64 <= 1.0 + 1e-7,
                "ball must lie inside unit box [-1, 1]^2: center={c:?}, r={}",
                cheb.r_lower_64
            );
            let poly_lhs = 5.0 * c[0] + 12.0 * c[1] + 13.0 * cheb.r_lower_64;
            assert!(
                poly_lhs <= 13.0 * 0.4 + 1e-6,
                "ball must respect true L2 norm=13 of non-unit DomainPoly: lhs={poly_lhs} > 5.2"
            );
        }
        other => panic!("unexpected outcome on active {{1}}: {other:?}"),
    }
}

#[test]
fn test_stage_a_equil_h22_fails_closed_to_stage_b() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::kkt_tier2::evaluate_tier2_unwhitened_prof;
    use crate::kkt_tier2_solve::{
        factor_tier2_qr_a_ws, factor_tier2_qr_h22_ws, solve_kkt_qr_nullspace_coarse_ws, H22Solver,
    };
    use empqp_core::lp::ChebStatus;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // H = diag(1.0, 1.0, 1e-12) with active {0} (`z0 <= 0.2 + 0.5*th0`):
    // H_22 = diag(1.0, 1e-12) has cond = 1e12 > 1e11, forcing `H22Solver::Equil`!
    // Stage A MUST NOT use Ruiz equilibrated `s.rcond` as `lambda_min(H_22)`; it must return
    // `(Inf, Inf)` so Stage A fails closed to Stage B EFT-IR.
    let raw = make_raw(
        3,
        2,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-12],
        vec![-1.0, 0.0, 0.0],
        vec![-0.5, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.2, 5.0],
        vec![0.5, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid ill-conditioned H QP");
    let mut ws = KktWorkspace::new(&prob);
    let active = [0usize];
    ws.tier1.active_idx = active.to_vec();
    let a_s = factor_tier2_qr_a_ws(&prob, &active, true, 1e-13, &mut ws.tier2)
        .expect("full-rank single constraint");
    let fac = factor_tier2_qr_h22_ws(&prob, 1, a_s, &mut ws.tier2).expect("factor H22");
    assert!(
        matches!(fac.h22_solver, Some(H22Solver::Equil(_))),
        "expected H22Solver::Equil for cond(H_22)=1e12 > 1e11"
    );
    let _ = solve_kkt_qr_nullspace_coarse_ws(&prob, &fac, &mut ws).expect("coarse solve returns");
    assert!(
        ws.tier2
            .coarse_stat_err_cols
            .iter()
            .all(|v| v.is_infinite()),
        "H22Solver::Equil must emit Inf coarse_stat_err_cols to fail-closed to Stage B, got {:?}",
        ws.tier2.coarse_stat_err_cols
    );
    assert!(
        ws.tier2.coarse_dz_ub.iter().all(|v| v.is_infinite()),
        "H22Solver::Equil must emit Inf coarse_dz_ub to fail-closed to Stage B, got {:?}",
        ws.tier2.coarse_dz_ub
    );

    // Full Tier-2 evaluation must still succeed cleanly via Stage B EFT-IR.
    let key0 = ActiveSetKey::from_indices(2, &active);
    match evaluate_tier2_unwhitened_prof(&prob, &key0, 1e-6, 1e-9, None, &mut ws, None) {
        KktEvalResult::Evaluated { cheb, .. } => {
            assert_eq!(cheb.status, ChebStatus::Optimal);
            assert!(
                cheb.r_lower_64 > 0.5,
                "Stage B EFT-IR must preserve valid region under H22Solver::Equil"
            );
        }
        other => panic!("unexpected outcome under H22Solver::Equil: {other:?}"),
    }
}

#[test]
fn test_stage_a_orthogonal_inactive_row_never_zeros_err() {
    use crate::kkt::{KktEvalResult, KktWorkspace};
    use crate::kkt_tier2::evaluate_tier2_unwhitened_prof;
    use crate::kkt_tier2_solve::{
        factor_tier2_qr_a_ws, factor_tier2_qr_h22_ws, solve_kkt_qr_nullspace_coarse_ws,
    };
    use empqp_core::lp::ChebStatus;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // Active {0, 1} are near-coplanar on (z0, z1) (`eps = 1e-7`) with exact solution
    // `z0 = 0.1 + 0.2*th, z1 = 0, z2 = 0`, `lam0 = 0.9 - 0.2*th >= 0.7 > 0`, `lam1 = 1.0 > 0`
    // over all `th in [-1, 1]`, while `coarse_dz_ub[0]` is finite & nontrivial (`> 1e-10`).
    // Inactive row 2 is `[0, 0, 1] * z <= 0.0` (strictly orthogonal to `[z0, z1, 0]` so `dot_abs == 0`).
    // Stage A MUST use `a_nrm * coarse_dz_ub` (NEVER `.min(fwd_coarse * dot_abs)` = 0) and preserve the region!
    let eps = 1e-7f64;
    let raw = make_raw(
        3,
        3,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![-2.0, -eps, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0 (active)
            1.0, eps, 0.0, // row 1 (active, near-coplanar with row 0)
            0.0, 0.0, 1.0, // row 2 (inactive, orthogonal to active span & z)
        ],
        vec![0.1, 0.1, 0.0],
        vec![0.2, 0.2, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid orthogonal-inactive QP");
    let mut ws = KktWorkspace::new(&prob);
    let active = [0usize, 1usize];
    ws.tier1.active_idx = active.to_vec();
    let a_s = factor_tier2_qr_a_ws(&prob, &active, true, 1e-13, &mut ws.tier2)
        .expect("full-rank near-coplanar pair");
    let fac = factor_tier2_qr_h22_ws(&prob, 2, a_s, &mut ws.tier2).expect("factor H22");
    assert!(
        fac.a_sigma_min_lb > 0.0 && fac.a_sigma_min_lb < 1e-6,
        "a_sigma_min_lb should reflect true near-coplanar conditioning, got {:e}",
        fac.a_sigma_min_lb
    );
    let _ = solve_kkt_qr_nullspace_coarse_ws(&prob, &fac, &mut ws).expect("coarse solve");
    assert!(
        ws.tier2.coarse_dz_ub[0].is_finite() && ws.tier2.coarse_dz_ub[0] > 0.0,
        "expected finite positive coarse_dz_ub[0], got {:e}",
        ws.tier2.coarse_dz_ub[0]
    );

    // Valid active set {0, 1} must be evaluated as Optimal full-dimensional region (never falsely
    // killed by orthogonal-row zeroing in Stage A).
    let key = ActiveSetKey::from_indices(3, &active);
    match evaluate_tier2_unwhitened_prof(&prob, &key, 1e-6, 1e-9, None, &mut ws, None) {
        KktEvalResult::Evaluated { cheb, .. } => {
            assert_eq!(cheb.status, ChebStatus::Optimal);
            assert!(
                cheb.r_lower_64 > 0.5,
                "orthogonal inactive row must never collapse error bound and kill valid region"
            );
        }
        other => panic!("unexpected outcome on orthogonal-inactive test: {other:?}"),
    }
}

#[test]
fn test_dd_large_fz_preserves_small_slope_and_const_infeas() {
    use crate::kkt::{KktWorkspace, RowKind};
    use crate::kkt_dd::dd_solve_and_assemble_tier2_ws;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ActiveSetKey;

    // Well-conditioned 106-bit DD active set {0, 1, 2} (`A_A = I_3`, `raw_err ~ 1e-20`) with
    // large parametric scale `F_z ~ 1e10` (`z0 = 0`, `z1 = 1e10 * th`, `z2 = (1e10 - delta) * th`),
    // `g_z = 0`, while inactive row 3 has `a_3 = [0, 1, -1]`, `b_th_3 = 0` (`data_scale = sqrt(2)`,
    // `dot_abs_fz_sum ~ 2e10`, so uncapped `8 * eps * dot_abs_fz_sum ~ 3.55e-5`!).
    //
    // Subtest A (`delta ~ 1e-5`, `b_3 = 0`): true slope is `~1e-5 * th` (real small slope < 3.55e-5!).
    // `input_slope_quant` capped by `1e-13 * data_scale` must NOT swallow `RowKind::Inactive(3)`.
    let b_th_1 = 1e10_f64;
    let b_th_2_a = b_th_1 - 1e-5_f64; // exact f64 diff ~ 9.54e-6 < 8*eps*2e10 (~3.55e-5)
    assert!(b_th_1 - b_th_2_a > 5e-6 && b_th_1 - b_th_2_a < 2e-5);
    let raw_a = make_raw(
        3,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0 (active)
            0.0, 1.0, 0.0, // row 1 (active) -> z1 = 1e10 * th
            0.0, 0.0, 1.0, // row 2 (active) -> z2 = (1e10 - 1e-5) * th
            0.0, 1.0, -1.0, // row 3 (inactive) -> (z1 - z2) = ~1e-5 * th
        ],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![0.0, b_th_1, b_th_2_a, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_a = NormalizedProblem::from_raw(&raw_a).expect("valid large-Fz slope QP");
    let mut ws_a = KktWorkspace::new(&prob_a);
    let key = ActiveSetKey::from_indices(4, &[0, 1, 2]);
    ws_a.tier1.active_idx = vec![0, 1, 2];
    let (sys_a, _laws_a, ci_a) =
        dd_solve_and_assemble_tier2_ws(&prob_a, &key, 1.0, None, &mut ws_a)
            .expect("DD KKT solve must succeed");
    assert!(
        !ci_a,
        "valid halfspace +1e-5*th <= 0 must not be const_infeas"
    );
    assert!(
        sys_a.row_kinds.contains(&RowKind::Inactive(3)),
        "106-bit DD with F_z ~ 1e10 must NOT swallow real 1e-5 slope (row_kinds={:?})",
        sys_a.row_kinds
    );

    // Subtest B (`delta = 0`, `b_3 = -1e-6`): exact constant infeasible row `0 <= -1e-6` while
    // `dot_abs_fz_sum ~ 2e10` and `dot_abs_gz = 0`. `input_const_quant` (strictly free of
    // `F_z`/`b_th` terms) must NOT mask `-1e-6` as feasible noise!
    let raw_b = make_raw(
        3,
        4,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![
            1.0, 0.0, 0.0, // row 0 (active)
            0.0, 1.0, 0.0, // row 1 (active) -> z1 = 1e10 * th
            0.0, 0.0, 1.0, // row 2 (active) -> z2 = 1e10 * th
            0.0, 1.0, -1.0, // row 3 (inactive) -> 0 <= -1e-6 (strictly infeasible!)
        ],
        vec![0.0, 0.0, 0.0, -1e-6],
        vec![0.0, b_th_1, b_th_1, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_b = NormalizedProblem::from_raw(&raw_b).expect("valid large-Fz const-infeas QP");
    let mut ws_b = KktWorkspace::new(&prob_b);
    ws_b.tier1.active_idx = vec![0, 1, 2];
    let (_sys_b, _laws_b, ci_b) =
        dd_solve_and_assemble_tier2_ws(&prob_b, &key, 1.0, None, &mut ws_b)
            .expect("DD KKT solve must succeed");
    assert!(
        ci_b,
        "106-bit DD with F_z ~ 1e10 must certify constant infeasible row (0 <= -1e-6) as const_infeas"
    );
}

#[test]
fn test_mplp_1_vs_1_plus_3eps_never_deduped_to_unbounded() {
    use crate::presolve::presolve_dedup_identical_ineq;
    use empqp_core::problem::NormalizedProblem;
    use empqp_core::types::ProblemClass;

    // 2D mpLP (`H = 0`):
    // - Row 0: `1.0 * z0 + 1.0 * z1 <= 1.0`
    // - Row 1: `1.0 * z0 + (1.0 + 3*eps) * z1 <= 1.0` (`alpha = 1.0` exact pow2 -> bit-exact required!)
    // - Row 2: `(1.0 + eps) * z0 + 1.0 * z1 <= 1.0` (`alpha = 1 + eps` non-pow2 -> forbidden on mpLP!)
    // - Row 3: `2.0 * z0 + 2.0 * z1 <= 2.0` (exact pow2 duplicate of Row 0 -> MUST be dropped!)
    // - Row 4, 5: lower bounds `-z0 <= 1`, `-z1 <= 1`
    let raw = make_raw(
        2,
        6,
        1,
        vec![0.0, 0.0, 0.0, 0.0],
        vec![0.0, -1.0],
        vec![0.0, 0.0],
        vec![
            1.0,
            1.0,
            1.0,
            1.0 + 3.0 * f64::EPSILON,
            1.0 + f64::EPSILON,
            1.0,
            2.0,
            2.0,
            -1.0,
            0.0,
            0.0,
            -1.0,
        ],
        vec![1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let mut prob = NormalizedProblem::from_raw(&raw).expect("valid 2D mpLP");
    assert_eq!(prob.class, ProblemClass::LinearProgram);
    let dropped = presolve_dedup_identical_ineq(&mut prob);
    assert_eq!(
        dropped, 1,
        "2D mpLP must drop ONLY exact pow2 duplicate (row 3), preserving both `1+3*eps` and `1+eps` rows"
    );
    assert_eq!(prob.ineq_orig_indices, vec![0, 1, 2, 4, 5]);
}

#[test]
fn test_visited_small256_lifecycle_and_memory() {
    use crate::visited::{hash_active_set_key, CellState, LocalVisited, SharedVisited};

    let mut tbl = LocalVisited::with_capacity_for_m(16, 200);
    assert!(tbl.is_small256(), "128 < m <= 256 must select Small256");
    assert_eq!(tbl.m_hint(), 256);
    assert_eq!(
        tbl.memory_bytes(),
        16 * 34,
        "Small256 SwissTable must use 34 B/slot (32B key + 2B SwissMetaGroup)"
    );

    // Zero key + keys spanning all 4 u64 words (bits 0, 65, 130, 255).
    let k0 = ActiveSetKey::empty(200);
    assert_eq!(tbl.insert_if_absent(k0.clone(), CellState::Pending), None);
    assert_eq!(
        tbl.insert_if_absent(k0.clone(), CellState::Region),
        Some(CellState::Pending)
    );
    assert_eq!(tbl.get(&k0), Some(CellState::Pending));
    tbl.upsert_with_hash(k0.clone(), hash_active_set_key(&k0), CellState::Region);
    assert_eq!(tbl.get(&k0), Some(CellState::Region));

    let mut keys = Vec::new();
    for idx in 0..80usize {
        let k = ActiveSetKey::from_indices(256, &[idx, 64 + idx, 128 + idx, 255 - idx]);
        assert_eq!(tbl.insert_if_absent(k.clone(), CellState::Infeas), None);
        keys.push(k);
    }
    assert_eq!(tbl.len(), 81);
    assert!(tbl.is_small256(), "rehash must preserve Small256");
    assert_eq!(tbl.m_hint(), 256);
    assert_eq!(tbl.memory_bytes() % 34, 0);
    for k in &keys {
        assert_eq!(tbl.get(k), Some(CellState::Infeas));
    }
    assert_eq!(tbl.get(&k0), Some(CellState::Region));

    // Upgrade from Small256 -> General on key with m = 300 (> 256).
    let k_big = ActiveSetKey::from_indices(300, &[0, 129, 260, 299]);
    assert_eq!(tbl.insert_if_absent(k_big.clone(), CellState::Thin), None);
    assert!(!tbl.is_small256());
    assert_eq!(
        tbl.m_hint(),
        65_535,
        "m > 256 upgrade from Small256 must transition to General (sentinel MAX_PACKED_K_M + 1)"
    );
    assert_eq!(tbl.get(&k0), Some(CellState::Region));
    assert_eq!(tbl.get(&k_big), Some(CellState::Thin));
    for k in &keys {
        assert_eq!(tbl.get(k), Some(CellState::Infeas));
    }

    // SharedVisited::from_local round-trip on Small256.
    let mut tbl2 = LocalVisited::with_capacity_for_m(16, 220);
    for k in &keys[..10] {
        assert_eq!(tbl2.insert_if_absent(k.clone(), CellState::Region), None);
    }
    let shared = SharedVisited::from_local(tbl2);
    for k in &keys[..10] {
        assert_eq!(shared.get(k), Some(CellState::Region));
    }
}

#[test]
fn test_rank_eq_orig_aug_dd_eliminates_eq_noise() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_dd::dd_solve_and_assemble_tier2_ws;
    use empqp_core::problem::NormalizedProblem;

    // 5-var, 2-eq (n_red = 3), 5-ineq (7 total rows), 2-param stiff strict-convex QP.
    // Original augmented (5 + 2 + 2 = 9) 106-bit DD solve must eliminate EqPrecomp noise
    // (`row_err_norm << 1e-12`) and certify original KKT <= 1e-13.
    let n = 5usize;
    let m = 7usize;
    let p = 2usize;
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = if i < 2 { 1e5 } else { 1.0 + 0.3 * (i as f64) };
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.25;
            h[(i + 1) * n + i] = 0.25;
        }
    }
    let f = vec![0.3, -0.7, 0.2, -0.5, 0.4];
    let f_th = vec![1.0, -0.5, 0.2, 0.8, -0.3, 0.4, 0.6, -0.2, -0.7, 0.9];
    let a = vec![
        // eq 0, eq 1:
        1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 1.0, // ineq 0..5:
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
    ];
    let b = vec![1.0, 0.5, 0.2, 0.3, 2.0, 2.0, 3.0];
    let b_th = vec![
        0.1, -0.2, -0.1, 0.3, 0.2, 0.1, -0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let mut raw = make_raw(
        n,
        m,
        p,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    raw.n_eq = 2;
    raw.eq = vec![0, 1];

    let prob = NormalizedProblem::from_raw(&raw).expect("valid rank_eq=2 problem");
    assert_eq!(prob.rank_eq, 2);
    assert_eq!(prob.n_red, 3);
    let mut ws = KktWorkspace::new(&prob);
    ws.tier1.active_idx = vec![0, 1];
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
    let (dd_sys, _dd_laws, dd_infeas) =
        dd_solve_and_assemble_tier2_ws(&prob, &key, 1.0, Some(&[0.25, -0.35]), &mut ws)
            .expect("orig-aug 106-bit DD solve must succeed on rank_eq=2");
    assert!(!dd_infeas);
    let max_row_err = dd_sys.row_err_norm.iter().copied().fold(0.0f64, f64::max);
    assert!(
        max_row_err < 1e-12,
        "orig-aug DD must have zero EqPrecomp noise inflation (max_row_err={max_row_err:.3e})"
    );
    let det = ws.check_orig_kkt_detail(&prob, &dd_sys, &[0.25, -0.35]);
    assert!(
        det.stationarity <= 1e-12 && det.primal <= 1e-12 && det.comp <= 1e-12,
        "orig-aug DD KKT residual at anchor must be <= 1e-12, got {det:?}"
    );
}

#[test]
fn test_mgs_qr_comp_bounds_above_64_active() {
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::kkt_mgs_qr::{compute_mgs_comp_bounds_with_whiten, MgsQrScratch};
    use empqp_core::problem::NormalizedProblem;

    // n = 72, k = 70 (> 64), diagonal SPD H, orthogonal active rows `e_0..e_69`.
    let n = 72usize;
    let m = 72usize;
    let p = 2usize;
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0 + 0.05 * (i as f64);
    }
    let mut a = vec![0.0f64; m * n];
    for i in 0..m {
        a[i * n + i] = 1.0;
    }
    let mut b_th = vec![0.0f64; m * p];
    for i in 0..m {
        b_th[i * p] = 0.1;
    }
    let raw = make_raw(
        n,
        m,
        p,
        h,
        vec![-10.0; n],
        vec![0.0; n * p],
        a,
        vec![1.0; m],
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid n=72 problem");
    let mut ws = KktWorkspace::new(&prob);
    let active: Vec<usize> = (0..70).collect();
    let k = active.len();

    // 1. Direct `compute_mgs_comp_bounds_with_whiten` with `k = 70 > 64` + `comp_buf` reuse check.
    let mut mgs = MgsQrScratch::new();
    mgs.q = vec![0.0f64; k * n];
    mgs.r = vec![0.0f64; k * k];
    mgs.rinv = vec![0.0f64; k * k];
    mgs.z_box = vec![1.0f64; k];
    let mut a_u_unit = vec![0.0f64; m * n];
    for i in 0..m {
        a_u_unit[i * n + i] = 1.0;
    }
    for i in 0..k {
        mgs.q[i * n + i] = 1.0;
        mgs.r[i * k + i] = 1.0;
        mgs.rinv[i * k + i] = 1.0;
    }
    let w_input_scale = vec![1.0f64; m];
    let f_lt = vec![0.0f64; k * p];
    let g_lt = vec![1.0f64; k];
    let f_u = vec![0.0f64; n * p];
    let g_u = vec![1.0f64; n];
    let mut err_lam = Vec::new();
    let mut err_u = Vec::new();
    let mut u_box = Vec::new();

    let b1 = compute_mgs_comp_bounds_with_whiten(
        &mut mgs,
        true,
        1.0,
        None,
        &a_u_unit,
        &w_input_scale,
        0.0,
        &active,
        &f_lt,
        &g_lt,
        &f_u,
        &g_u,
        n,
        p,
        &mut err_lam,
        &mut err_u,
        &mut u_box,
    )
    .expect("k=70 > 64 must succeed via reusable MgsQrScratch::comp_buf");
    assert!(b1.0.is_finite() && b1.1.is_finite() && b1.2.is_finite());
    let cap_after_first = mgs.comp_buf.capacity();
    assert!(cap_after_first >= 12 * k + 2 * n);

    let b2 = compute_mgs_comp_bounds_with_whiten(
        &mut mgs,
        true,
        1.0,
        None,
        &a_u_unit,
        &w_input_scale,
        0.0,
        &active,
        &f_lt,
        &g_lt,
        &f_u,
        &g_u,
        n,
        p,
        &mut err_lam,
        &mut err_u,
        &mut u_box,
    )
    .expect("second call must succeed");
    assert_eq!(
        mgs.comp_buf.capacity(),
        cap_after_first,
        "second k=70 call must reuse comp_buf without reallocation"
    );
    assert_eq!(b1, b2);

    // 2. End-to-end Tier-1 MGS-QR evaluation on `k = 70 > 64` stays on Tier-1 (`!used_qr_protection`).
    let key = ActiveSetKey::from_indices(m, &active);
    let mut prof = crate::prof::PhaseProfiler::default();
    match evaluate_active_set(&prob, &key, 1e-6, &mut ws, &mut prof, false) {
        KktEvalResult::Evaluated { sys, .. } => {
            assert!(
                !sys.used_qr_protection,
                "well-conditioned k=70 > 64 must stay on Tier-1 MGS-QR instead of dropping to Tier-2"
            );
        }
        other => panic!("expected Evaluated on k=70, got {other:?}"),
    }
}

#[test]
fn test_tier2_dual_sensitivity_bound_catches_small_sigma_min() {
    use crate::kkt::{KktSystem, KktWorkspace, RowKind};
    use crate::kkt_polish::eval_ball_metrics_5;
    use empqp_core::problem::NormalizedProblem;

    // Two nearly parallel active rows (`alpha = 1e-6`, `sigma_min(A_act) ~ 7e-7`) on a Tier-2
    // EFT-IR system (`used_qr_protection = true, used_eft_ir = true`). A tiny `1e-11` perturbation
    // in `g_z_red` induces `r_stat ~ 1e-11` (<< 1e-9), yet shifts reconstructed `lam_verify` by
    // `r_stat / sigma_min ~ 1.4e-5 >> 1e-9`; sensitivity shift `shift_r` must capture this amplification.
    let alpha = 1e-6_f64;
    let c = (1.0 - alpha * alpha).sqrt();
    let raw = make_raw(
        2,
        2,
        1,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0, c, alpha],
        vec![-1.0, -(c + 0.1 * alpha)],
        vec![0.0, -alpha],
        vec![-1.0],
        vec![1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid near-parallel active problem");
    let mut ws = KktWorkspace::new(&prob);
    let sys = KktSystem {
        key: ActiveSetKey::from_indices(2, &[0, 1]),
        active_ineq: vec![0, 1],
        q_rows: 2,
        p_eff: 1,
        a_rows: vec![1.0, -1.0],
        b_rhs: vec![1.0, 1.0],
        row_err_norm: vec![0.0, 0.0],
        row_raw_grad_norm: vec![1.0, 1.0],
        row_kinds: vec![RowKind::DomainBox(0, 1), RowKind::DomainBox(0, -1)],
        f_z_red: vec![0.0, -1.0],
        // Exact g_z = [-1.0, -0.1]; perturb by +1e-11 on coord 1 -> r_stat ~ 1e-11.
        g_z_red: vec![-1.0, -0.1 + 1e-11],
        f_lam: vec![-c / alpha, 1.0 / alpha],
        // Tight dual boundary on B(0.0, 0.05): lam_1(0) = 0.1 -> min over B is near 0.
        g_lam: vec![1.0 - 0.1 * c / alpha, 0.1 / alpha],
        used_qr_protection: true,
        used_eft_ir: true,
        used_nullspace: true,
        is_degen_dual: false,
        is_degen_primal: false,
        tier1_gram_amp: f64::INFINITY,
        tier1_inv_r_fro: f64::INFINITY,
        tier2_a_sigma_min_lb: 0.0,
        f_u_fro: f64::INFINITY,
        halfspace_gen: 0,
        psd_max_inact_u_norm: f64::INFINITY,
        psd_max_inact_raw_err: f64::INFINITY,
        psd_inact_dropped_near_const: true,
        ambiguous_radius_kept: false,
        tier1_factor: crate::kkt::CachedTier1Factor::None,
    };

    let m = eval_ball_metrics_5(&prob, &sys, &[0.0], 1e-7, &mut ws)
        .expect("eval_ball_metrics_5 must evaluate");
    assert!(
        m.tier2_dual_sens_base > 1e-6 && m.tier2_dual_sens_base.is_finite(),
        "Tier-2 EFT-IR system must compute non-zero dual sensitivity shift_base ~ 1e-5, got {m:?}"
    );
    // At a tight dual point where lam_1(center) = 1e-7, shift_r ~ 1e-5 must push ball_dual_sc > 1e-6!
    let mut sys_tight = sys.clone();
    sys_tight.f_lam = vec![0.0, 0.0];
    sys_tight.g_lam = vec![1.0, 0.0];
    sys_tight.f_z_red = vec![0.0, 0.0];
    sys_tight.g_z_red = vec![-1.0, 1e-11];
    let m_tight = eval_ball_metrics_5(&prob, &sys_tight, &[0.0], 1e-7, &mut ws)
        .expect("eval_ball_metrics_5 tight must evaluate");
    assert!(
        m_tight.ball_dual_sc > 1e-6 && m_tight.ball_max > 5e-10,
        "Tier-2 dual sensitivity shift_r must catch small sigma_min dual leakage (got {m_tight:?})"
    );
}

#[test]
fn test_directional_dual_shifts_overdetermined_and_beta_fail_closed() {
    use crate::kkt_tier2_solve::compute_tier2_directional_dual_shifts;
    use empqp_core::problem::NormalizedProblem;

    // Part A: Overdetermined `k = 2 < n_red = 3` with `r_c = [0, 0, 1.0]` strictly orthogonal to
    // `range(A_act^T)` (`Q_1^T r_c = 0`, `Q_2^T r_c = 1.0`). Also pass empty `a_ineq_norms = &[]`
    // to verify `row_nrms` caching prevents out-of-bounds panic.
    let alpha = 1e-6_f64;
    let c = (1.0 - alpha * alpha).sqrt();
    let raw_od = make_raw(
        3,
        2,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0; 3],
        vec![0.0; 3],
        vec![1.0, 0.0, 0.0, c, alpha, 0.0],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_od = NormalizedProblem::from_raw(&raw_od).expect("valid overdetermined problem");
    let mut shifts = vec![0.0f64; 2];
    let max_tilde = compute_tier2_directional_dual_shifts(
        &prob_od,
        &[0, 1],
        &[], // empty norms slice must fall back safely to cached `row_nrms`!
        &[0.0, 0.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        0.1,
        &mut shifts,
    )
    .expect("overdetermined k=2<n=3 with alpha=1e-6 must succeed with non-zero Q2^T v bound");
    // Expected `beta * r_ls_ub * inv_r_row_l2_cert ~ (1/alpha)^2 * qr_shift * 1.0 ~ 1e12 * 2e-14 ~ 0.02`.
    assert!(
        max_tilde > 1e-4 && shifts[0] > 1e-4 && shifts[1] > 1e-4 && max_tilde.is_finite(),
        "overdetermined Q2^T v normal-equation leakage must produce positive bound (>1e-4), got max_tilde={max_tilde:.3e} shifts={shifts:?}"
    );

    // Part B: Extreme ill-conditioning (`alpha = 5e-14` => `qr.rank == 2`, `rho_r ~ 0.05 < 0.5`,
    // yet `inv_r_fro ~ 2.8e13`, `beta = inv_r_fro_cert * qr_shift ~ 0.75 >= 0.5`)
    // MUST fail closed (`None`) specifically on the `beta >= 0.5` guard!
    let alpha_bad = 5e-14_f64;
    let c_bad = (1.0 - alpha_bad * alpha_bad).sqrt();
    let raw_bad = make_raw(
        3,
        2,
        1,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.0; 3],
        vec![0.0; 3],
        vec![1.0, 0.0, 0.0, c_bad, alpha_bad, 0.0],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_bad = NormalizedProblem::from_raw(&raw_bad).expect("valid extreme alpha problem");
    let mut shifts_bad = vec![0.0f64; 2];
    let res_bad = compute_tier2_directional_dual_shifts(
        &prob_bad,
        &[0, 1],
        &[1.0, 1.0],
        &[0.0, 0.0, 1e-12],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        0.1,
        &mut shifts_bad,
    );
    assert!(
        res_bad.is_none(),
        "beta >= 0.5 at alpha=1e-13 must strictly fail closed (None), got {res_bad:?}"
    );
}

#[test]
fn test_per_row_dir_shift_and_dual_tol_high_slope_clamp() {
    use crate::kkt::KktSystem;
    use crate::kkt_polish::try_clamp_radius_for_high_slope_dual_with_sens;
    use empqp_core::problem::NormalizedProblem;

    // 2D strict-convex QP with two tight dual rows:
    // - row 0: low slope `||F_lam[0]||_2 = 10.0`, tight at `r_b = 1.01e-6`, small shift `5e-11`
    //          (already well below `2e-10 * s_d_min`!).
    // - row 1: high slope `||F_lam[1]||_2 = 1e10`, tight at `r_b = 1.01e-6`, large shift `1e-7`
    //          + `rt_margin * ls ~ 2e-5 >> 1e-9 * s_d_min`, needing only a `~2e-15` clamp.
    let raw = make_raw(
        2,
        2,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![0.0; 4],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-10.0, 0.0, 0.0, -1e10],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 2D problem");
    let mut sys = KktSystem::empty(ActiveSetKey::from_indices(2, &[0, 1]), 2);
    sys.active_ineq = vec![0, 1];
    sys.g_z_red = vec![0.0, 0.0];
    sys.f_z_red = vec![-10.0, 0.0, 0.0, -1e10];
    sys.g_lam = vec![0.0, 0.0];
    sys.f_lam = vec![10.0, 0.0, 0.0, 1e10];
    sys.used_qr_protection = true;
    sys.used_eft_ir = true;
    let center = [1.01e-6_f64, 1.01e-6_f64];
    let r_cut = 1e-6_f64;
    let a_norms = [1.0_f64, 1.0_f64];
    let s_d_min = 2.0_f64;

    // 1. Per-row directional shifts `[5e-11, 1e-7]` with `s_d_min = 2.0` must succeed with a
    //    sub-picometer clamp (`<= 1e-12`) without being poisoned by row 0's small `ls = 10.0`.
    let (mut rad, mut rl, mut is_lb, mut rb) = (1.01e-6, 1.01e-6, false, 1.01e-6);
    let ok_dir = try_clamp_radius_for_high_slope_dual_with_sens(
        &prob,
        &sys,
        &center,
        &mut rad,
        &mut rl,
        &mut is_lb,
        &mut rb,
        r_cut,
        1e-7,
        Some(&[5e-11, 1e-7]),
        Some(&a_norms),
        s_d_min,
    );
    assert!(
        ok_dir,
        "per-row directional shift + dual_tol must allow sub-picometer high-slope clamp"
    );
    assert!(is_lb && rad >= r_cut && rad < 1.01e-6 && (1.01e-6 - rad) <= 1e-13);

    // 2. Scalar fallback (`None`) with `tier2_sens_base = 1e-7` smears `1e-7` onto row 0
    //    (`1e-7 / 10 = 1e-8 > 1e-12`) and conservatively fails closed.
    let (mut rad_s, mut rl_s, mut is_lb_s, mut rb_s) = (1.01e-6, 1.01e-6, false, 1.01e-6);
    let ok_scalar = try_clamp_radius_for_high_slope_dual_with_sens(
        &prob,
        &sys,
        &center,
        &mut rad_s,
        &mut rl_s,
        &mut is_lb_s,
        &mut rb_s,
        r_cut,
        1e-7,
        None,
        Some(&a_norms),
        s_d_min,
    );
    assert!(
        !ok_scalar && rad_s == 1.01e-6,
        "scalar fallback with 1e-7 on low-slope row must fail closed"
    );

    // 3. Genuine low-slope dual violation (`dir_shifts = [1e-7, 1e-7]`) MUST still fail closed
    //    and leave `radius` unchanged (zero false negatives!).
    let (mut rad_g, mut rl_g, mut is_lb_g, mut rb_g) = (1.01e-6, 1.01e-6, false, 1.01e-6);
    let ok_genuine = try_clamp_radius_for_high_slope_dual_with_sens(
        &prob,
        &sys,
        &center,
        &mut rad_g,
        &mut rl_g,
        &mut is_lb_g,
        &mut rb_g,
        r_cut,
        1e-7,
        Some(&[1e-7, 1e-7]),
        Some(&a_norms),
        s_d_min,
    );
    assert!(
        !ok_genuine && rad_g == 1.01e-6 && !is_lb_g,
        "genuine low-slope dual violation requiring >1e-12 clamp must strictly fail closed"
    );
}

#[test]
fn test_stack_entry_size_and_conservative_rounding() {
    use crate::graph::{
        f64_to_f32_round_up, FrontierCenter, StackEntry, WarmPayload, FRONTIER_CENTER_INLINE,
    };
    use crate::kkt::RowKind;
    use crate::minrep::{AnchorVec, EntryFacetHint};
    use empqp_core::lp::CenterVec;

    assert_eq!(std::mem::align_of::<ActiveSetKey>(), 8);
    assert_eq!(std::mem::size_of::<ActiveSetKey>(), 40);
    assert_eq!(
        std::mem::size_of::<StackEntry>(),
        56,
        "StackEntry must stay exactly 56 B"
    );
    assert_eq!(std::mem::size_of::<FrontierCenter>(), 72);
    assert_eq!(FRONTIER_CENTER_INLINE, 8);

    // Conservative upward rounding `f64 -> f32` must never underestimate.
    for &v in &[
        0.0_f64,
        1e-45_f64,
        1e-38_f64,
        1e-15_f64,
        1e-12_f64,
        9.999_999_999e-10_f64,
        1.0 + 1e-15_f64,
        1.234_567_890_123_456_f64,
        f64::INFINITY,
    ] {
        let r = f64_to_f32_round_up(v);
        assert!(
            (r as f64) >= v,
            "f64_to_f32_round_up({v:.17e}) = {r:.9e} underestimated!"
        );
    }
    assert!(f64_to_f32_round_up(f64::NAN).is_nan());

    // Inline center (p = 8 -> 0 heap bytes) vs heap center (p = 12 -> 96 heap bytes).
    let c8 = CenterVec::from_slice(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]);
    let mut e8 = test_make_stack_entry(
        ActiveSetKey::U64(0b1011),
        c8.clone(),
        1.25e-5,
        1.24e-5,
        true,
        true,
        false,
        true,
        false,
        5.123_456_789e-10,
        None,
        None,
    );
    let warm_sz = crate::graph::WARM_SLOT_BYTES;
    assert_eq!(std::mem::size_of::<WarmPayload>(), 112);
    assert_eq!(warm_sz, 120);
    assert_eq!(e8.center().unwrap().heap_bytes(), 0);
    assert_eq!(e8.heap_bytes(), warm_sz);
    assert_eq!(
        e8.center().unwrap().to_center_vec().as_slice(),
        c8.as_slice()
    );
    assert!(e8.is_radius_lower_bound());
    assert!(e8.used_mgs_qr());
    assert!(!e8.used_tier2());
    assert!(e8.used_nullspace());
    assert!(!e8.used_eft_ir());
    assert!(e8.max_kkt_residual() >= 5.123_456_789e-10);
    assert!(e8.r_lower_64() <= 1.24e-5 && (e8.r_lower_64() - 1.24e-5).abs() <= 1e-12);

    // Exact equality when `r_lower_64 == radius`.
    let e_exact = test_make_stack_entry(
        ActiveSetKey::U64(1),
        CenterVec::from_slice(&[0.25; 12]),
        1e-6,
        1e-6,
        false,
        false,
        true,
        false,
        true,
        0.0,
        None,
        None,
    );
    assert_eq!(e_exact.r_lower_64(), 1e-6);
    assert_eq!(e_exact.center().unwrap().heap_bytes(), 12 * 8);
    assert_eq!(e_exact.heap_bytes(), warm_sz + 12 * 8);
    assert!(e_exact.used_tier2() && e_exact.used_eft_ir() && !e_exact.used_mgs_qr());

    // Boxed `first_hint` heap accounting + one-step `evict_warm()` to pure 56 B skeleton.
    let hint = EntryFacetHint {
        kind: RowKind::Dual(2),
        anchor: AnchorVec::from_slice(&[0.5; 10]),
        exact_1bit_flip: true,
    };
    let expected_hint_b = std::mem::size_of::<EntryFacetHint>() + 10 * 8;
    e8.warm.as_mut().unwrap().first_hint = Some(Box::new(hint));
    assert_eq!(e8.heap_bytes(), warm_sz + expected_hint_b);
    e8.latch_well_conditioned(1e-7);
    let freed = e8.evict_warm();
    assert_eq!(freed, warm_sz + expected_hint_b);
    assert_eq!(e8.heap_bytes(), 0);
    assert!(e8.warm.is_none());
    assert!(e8.is_fast_well_conditioned(1e-7));
    assert!(e8.is_radius_lower_bound() && e8.used_mgs_qr() && e8.used_nullspace());

    // `ActiveSetKey::Dyn` (`m > 256`) backing slice bytes remain accounted before & after `evict_warm()`.
    let key_dyn = ActiveSetKey::from_indices(1024, &[0, 300, 999]);
    let expected_dyn_b = 1024usize.div_ceil(64) * 8 + 16;
    let mut e_dyn = test_make_stack_entry(
        key_dyn,
        c8.clone(),
        1e-4,
        1e-4,
        true,
        false,
        false,
        false,
        false,
        1e-12,
        None,
        None,
    );
    assert_eq!(e_dyn.heap_bytes(), warm_sz + expected_dyn_b);
    assert_eq!(e_dyn.heap_bytes_cached(), warm_sz + expected_dyn_b);
    let freed_dyn = e_dyn.evict_warm();
    assert_eq!(freed_dyn, warm_sz);
    assert_eq!(e_dyn.heap_bytes(), expected_dyn_b);
    assert_eq!(e_dyn.heap_bytes_cached(), expected_dyn_b);
}

#[test]
fn test_visited_smallk16_smallk32_general_migration_and_mem() {
    use crate::visited::{hash_active_set_key, CellState, LocalVisited, SharedVisited};

    let m = 1000usize;
    let mut lv = LocalVisited::with_capacity_for_m(16, m);
    assert!(lv.is_smallk16());
    assert_eq!(lv.m_hint(), m);
    assert_eq!(lv.memory_bytes(), 16 * 34);

    // 1. Insert empty set (k = 0) + 25 sparse keys (k = 1..=16, triggering SmallK16 rehash).
    let mut expected: Vec<(ActiveSetKey, CellState)> = Vec::new();
    let k0 = ActiveSetKey::empty(m);
    assert_eq!(lv.insert_if_absent(k0.clone(), CellState::Region), None);
    expected.push((k0.clone(), CellState::Region));
    for i in 0..24usize {
        let len = (i % 16) + 1;
        let idxs: Vec<usize> = (0..len).map(|j| (i * 37 + j * 19) % m).collect();
        let key = ActiveSetKey::from_indices(m, &idxs);
        let st = match i % 3 {
            0 => CellState::Region,
            1 => CellState::Thin,
            _ => CellState::Infeas,
        };
        if lv.get(&key).is_none() {
            assert_eq!(lv.insert_if_absent(key.clone(), st), None);
            expected.push((key, st));
        }
    }
    assert!(lv.is_smallk16(), "all k<=16 keys must remain in SmallK16");
    assert_eq!(lv.memory_bytes() % 34, 0);
    // Test upsert on existing key (k0).
    let h0 = hash_active_set_key(&k0);
    assert_eq!(
        lv.upsert_with_hash(k0.clone(), h0, CellState::Thin),
        Some(CellState::Region)
    );
    expected[0].1 = CellState::Thin;
    for (k, st) in &expected {
        assert_eq!(lv.get(k), Some(*st));
    }

    // 2. Migrate 1T -> MT while in SmallK16 and verify SharedVisited preserves all entries + upgrades.
    let sv = SharedVisited::from_local_for_threads(lv.clone(), 4, None);
    assert_eq!(sv.total_entries(), expected.len());
    for (k, st) in &expected {
        assert_eq!(sv.get(k), Some(*st));
    }
    let k17 = ActiveSetKey::from_indices(m, &(0..17).map(|j| j * 53).collect::<Vec<_>>());
    let k33 = ActiveSetKey::from_indices(m, &(0..33).map(|j| j * 29).collect::<Vec<_>>());
    assert_eq!(
        sv.try_claim(k17.clone()),
        crate::visited::ClaimResult::Claimed
    );
    sv.finalize(k17.clone(), CellState::Region);
    assert_eq!(sv.get(&k17), Some(CellState::Region));
    assert_eq!(
        sv.try_claim(k33.clone()),
        crate::visited::ClaimResult::Claimed
    );
    sv.finalize(k33.clone(), CellState::Licq);
    assert_eq!(sv.get(&k33), Some(CellState::Licq));
    assert!(sv.estimated_bytes() > 0);

    // 3. LocalVisited SmallK16 -> SmallK32 -> General promotion + exact preservation & memory accounting.
    assert_eq!(lv.insert_if_absent(k17.clone(), CellState::Region), None);
    assert!(lv.is_smallk32(), "k=17 must promote SmallK16 -> SmallK32");
    assert_eq!(lv.memory_bytes() % 66, 0);
    expected.push((k17.clone(), CellState::Region));
    for (k, st) in &expected {
        assert_eq!(lv.get(k), Some(*st));
    }

    assert_eq!(lv.insert_if_absent(k33.clone(), CellState::Licq), None);
    assert!(
        !lv.is_smallk16() && !lv.is_smallk32(),
        "k=33 must promote SmallK32 -> General"
    );
    expected.push((k33.clone(), CellState::Licq));
    for (k, st) in &expected {
        assert_eq!(lv.get(k), Some(*st));
    }
    // General must account for dyn_heap_bytes (`n_words * 8` per stored Dyn key).
    let n_words = m.div_ceil(64);
    assert!(lv.memory_bytes() >= expected.len() * n_words * 8);
    let drained: Vec<_> = lv.drain_entries().collect();
    assert_eq!(drained.len(), expected.len());
}

#[test]
fn test_circuit_directed_drop_zero_false_negatives() {
    use crate::graph_expand::find_circuit_for_add_key;
    use crate::kkt::KktWorkspace;
    use crate::kkt_mgs_qr::record_licq_circuit_indices;
    use empqp_core::problem::NormalizedProblem;

    // n = 4, m = 6, p = 2:
    // rows 0..3 = I_4 (full-rank cur_key = {0, 1, 2, 3}),
    // row 4 = e_0 + e_1 (forms minimal dependent circuit C = {0, 1, 4}!).
    // Drops 2, 3 leave {0, 1, 4} intact (guaranteed Licq); drops 0, 1 break the circuit!
    let mut a = vec![0.0f64; 6 * 4];
    a[0] = 1.0;
    a[5] = 1.0;
    a[2 * 4 + 2] = 1.0;
    a[3 * 4 + 3] = 1.0;
    a[4 * 4] = 1.0;
    a[4 * 4 + 1] = 1.0;
    a[5 * 4 + 2] = 1.0;
    a[5 * 4 + 3] = 1.0;
    let raw = make_raw(
        4,
        6,
        2,
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        vec![0.0; 4],
        vec![1.0, 0.0, 0.0, 1.0, 0.5, -0.5, -0.5, 0.5],
        a,
        vec![0.5, 0.5, 0.5, 0.5, 0.8, 0.5],
        vec![0.0; 12],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 4D problem");
    let mut ws = KktWorkspace::new(&prob);
    let rec = record_licq_circuit_indices(
        &mut ws.cache.licq_circuits64,
        &mut ws.cache.licq_circuits_compact,
        prob.m_ineq,
        &[0, 1, 4],
    );
    assert!(rec.is_some());

    let cur_key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1, 2, 3]);
    let cc = find_circuit_for_add_key(&prob, None, &mut ws, &cur_key, 4)
        .expect("must return certified circuit {0, 1, 4} for add_c = 4");
    assert_eq!(cc.len, 3);
    assert!(cc.contains(0) && cc.contains(1) && cc.contains(4));
    assert!(!cc.contains(2) && !cc.contains(3));

    // Fail-closed check: for `add_c = 5`, circuit `{0, 1, 4}` does not match `{0,1,2,3,5}`;
    // even if a spurious circuit `{0, 1}` (not containing `add_c = 5`) existed, it MUST return None.
    let _ = record_licq_circuit_indices(
        &mut ws.cache.licq_circuits64,
        &mut ws.cache.licq_circuits_compact,
        prob.m_ineq,
        &[0, 1],
    );
    assert!(
        find_circuit_for_add_key(&prob, None, &mut ws, &cur_key, 5).is_none(),
        "circuit not containing add_c must fail closed to None"
    );

    // End-to-end 1T vs 4T parity on this multi-circuit problem.
    let sol_1t = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let sol_4t = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 4,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol_1t.status, SolveStatus::Solved);
    assert_eq!(sol_4t.status, SolveStatus::Solved);
    assert_eq!(sol_1t.n_regions, sol_4t.n_regions);
    assert!(sol_1t.n_regions >= 4);
}

#[test]
fn test_zero_alloc_prepare_orbit_regions_equivalence() {
    use crate::graph::{
        fill_prepared_region_in_place, for_each_prepared_orbit_member, prepare_orbit_regions,
        OrbitScratch, PreparedRegion,
    };
    use crate::kkt::{evaluate_active_set, KktEvalResult, KktWorkspace};
    use crate::minrep::{compute_minrep_recenter_batch_unit_ws, MinrepWorkspace};
    use crate::symmetry::SymmetryGroup;
    use crate::PhaseProfiler;
    use empqp_core::problem::NormalizedProblem;

    // Symmetric 2D QP (sign-flip symmetry theta -> -theta, z -> -z).
    let raw = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.2, 0.2, 2.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.4, 0.4, 0.4, 0.4],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid symmetric QP");
    let sym = SymmetryGroup::detect(&prob).expect("must detect non-trivial sign-flip symmetry");
    assert!(sym.order() >= 2);

    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0]);
    let mut ws = KktWorkspace::new(&prob);
    let mut prof = PhaseProfiler::new();
    let KktEvalResult::Evaluated { sys, cheb, .. } =
        evaluate_active_set(&prob, &key, 1e-6, &mut ws, &mut prof, false)
    else {
        panic!("expected evaluated region for symmetric active set {{0}}");
    };
    let mut mws = MinrepWorkspace::new();
    let mut center = cheb.center.to_vec();
    let mut radius = cheb.radius;
    if let Some((nc, nr)) = compute_minrep_recenter_batch_unit_ws(
        &mut mws,
        &sys.a_rows,
        &sys.b_rhs,
        &sys.row_kinds,
        sys.q_rows,
        prob.p_eff,
        &center,
        radius,
        false,
        false,
        true,
        Some(&sys.row_err_norm),
        None,
        None,
        None,
    ) {
        center = nc;
        radius = nr;
    }
    let facets = mws.batch;

    let mut idx_buf = Vec::new();
    let ref_batch = prepare_orbit_regions(
        &prob,
        Some(&sym),
        true,
        &sys,
        &center,
        radius,
        cheb.r_lower_64,
        false,
        1e-6,
        &facets,
        None,
        &mut ws,
        &mut idx_buf,
    )
    .expect("prepare_orbit_regions must succeed");
    assert!(ref_batch.len() >= 2);

    // Stream through reusable `OrbitScratch` + reusable `PreparedRegion` slot (0 alloc after warmup).
    let mut orbit = OrbitScratch::default();
    let mut reusable = PreparedRegion::default();
    let mut idx = 0usize;
    for_each_prepared_orbit_member(
        &prob,
        Some(&sym),
        true,
        &sys,
        &center,
        radius,
        cheb.r_lower_64,
        false,
        1e-6,
        &facets,
        None,
        false,
        &mut ws,
        &mut idx_buf,
        &mut orbit,
        |member| {
            fill_prepared_region_in_place(
                &mut reusable,
                &prob,
                true,
                &sys.active_ineq,
                member.perm_m,
                member.a_norm,
                member.b_norm,
                member.center,
                member.radius,
                member.f_z_red,
                member.g_z_red,
                member.flags,
            );
            let r = &ref_batch[idx];
            assert_eq!(reusable.active_orig_u32, r.active_orig_u32);
            assert_eq!(reusable.n_facets, r.n_facets);
            assert_eq!(reusable.a_norm, r.a_norm);
            assert_eq!(reusable.b_norm, r.b_norm);
            assert_eq!(reusable.a_orig, r.a_orig);
            assert_eq!(reusable.b_orig, r.b_orig);
            assert_eq!(reusable.center_norm, r.center_norm);
            assert_eq!(reusable.center_orig, r.center_orig);
            assert_eq!(reusable.radius, r.radius);
            assert_eq!(reusable.f_z, r.f_z);
            assert_eq!(reusable.g_z, r.g_z);
            assert_eq!(reusable.flags, r.flags);
            idx += 1;
            Ok(())
        },
    )
    .expect("for_each_prepared_orbit_member must succeed");
    assert_eq!(idx, ref_batch.len());

    // End-to-end 1T and 4T parity with symmetry enabled.
    let s1 = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let s4 = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 4,
            ..SolveSettings::default()
        },
    );
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, s4.n_regions);
}

#[test]
fn test_collinear_eq_ok_guard() {
    use crate::graph_expand::collinear_eq_ok;
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // 1) No equalities: always allowed.
    let raw_no_eq = make_raw(
        2,
        2,
        1,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 0.0, -1.0, 0.0],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let prob_no_eq = NormalizedProblem::from_raw(&raw_no_eq).expect("valid no-eq");
    let ws_no_eq = KktWorkspace::new(&prob_no_eq);
    assert!(collinear_eq_ok(&prob_no_eq, &ws_no_eq.pre));

    // 2) Full-rank equality (`n_eq == rank_eq == 1`): allowed iff `eq.valid && eq_farkas_drift <= 1e-13`.
    let mut raw_eq = make_raw(
        2,
        3,
        1,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![1.0, 0.5],
        vec![1.0, 1.0, 1.0, 0.0, -1.0, 0.0],
        vec![0.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    raw_eq.eq = vec![0];
    raw_eq.n_eq = 1;
    let prob_eq = NormalizedProblem::from_raw(&raw_eq).expect("valid normalized eq");
    let ws_eq = KktWorkspace::new(&prob_eq);
    let mut pre = (*ws_eq.pre).clone();
    assert_eq!(prob_eq.raw.n_eq, 1);
    assert_eq!(prob_eq.rank_eq, 1);
    assert!(collinear_eq_ok(&prob_eq, &pre));

    pre.eq.as_mut().unwrap().eq_farkas_drift = 2e-13;
    assert!(!collinear_eq_ok(&prob_eq, &pre));
    pre.eq.as_mut().unwrap().eq_farkas_drift = f64::NAN;
    assert!(!collinear_eq_ok(&prob_eq, &pre));
    pre.eq.as_mut().unwrap().eq_farkas_drift = f64::INFINITY;
    assert!(!collinear_eq_ok(&prob_eq, &pre));
    pre.eq.as_mut().unwrap().eq_farkas_drift = 1e-14;
    pre.eq.as_mut().unwrap().valid = false;
    assert!(!collinear_eq_ok(&prob_eq, &pre));
    pre.eq = None;
    assert!(!collinear_eq_ok(&prob_eq, &pre));

    // 3) Rank-deficient equalities (`n_eq = 2 > rank_eq = 1`): must fail closed (`false`).
    let mut raw_dup_eq = make_raw(
        2,
        4,
        1,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![1.0, 0.5],
        vec![1.0, 1.0, 2.0, 2.0, 1.0, 0.0, -1.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    raw_dup_eq.eq = vec![0, 1];
    raw_dup_eq.n_eq = 2;
    let prob_dup = NormalizedProblem::from_raw(&raw_dup_eq).expect("valid normalized dup eq");
    let ws_dup = KktWorkspace::new(&prob_dup);
    assert!(prob_dup.raw.n_eq > prob_dup.rank_eq);
    assert!(!collinear_eq_ok(&prob_dup, &ws_dup.pre));
}

#[test]
fn test_circuit_drop_fail_closed_and_w_th_unit_l1() {
    use crate::kkt::KktWorkspace;
    use empqp_core::problem::NormalizedProblem;

    // 2D QP where a dependent circuit `{0, 1, 2}` has `a_2 = a_0 + a_1` and tight corner geometry
    // requiring ray-rescue / full exchange exploration (never falsely suppressed as outer boundary).
    let raw = make_raw(
        2,
        5,
        2,
        vec![2.0, 0.3, 0.3, 2.0],
        vec![0.0, 0.0],
        vec![3.0, 0.0, 0.0, 3.0],
        vec![
            1.0, 0.0, // row 0: z0 <= b0
            0.0, 1.0, // row 1: z1 <= b1
            1.0, 1.0, // row 2: z0 + z1 <= b2 (minimal circuit {0,1,2})
            -1.0, 0.0, // row 3: -z0 <= b3
            0.0, -1.0, // row 4: -z1 <= b4
        ],
        vec![0.5, 0.5, 0.9, 0.5, 0.5],
        vec![0.1, -0.2, -0.1, 0.3, 0.0, 0.1, 0.2, 0.0, 0.0, -0.2],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("valid 2D circuit problem");
    let ws = KktWorkspace::new(&prob);
    // Verify `ProblemKktPrecomp::w_th_unit_l1` matches row-wise L1 norm of `w_th_unit`.
    assert_eq!(ws.pre.w_th_unit_l1.len(), prob.m_ineq);
    for i in 0..prob.m_ineq {
        let expected_l1: f64 = ws.pre.w_th_unit[i * prob.p_eff..(i + 1) * prob.p_eff]
            .iter()
            .map(|v| v.abs())
            .sum();
        assert!((ws.pre.w_th_unit_l1[i] - expected_l1).abs() <= 1e-15);
    }
    assert!(ws.pre.memory_bytes() >= ws.pre.w_th_unit_l1.capacity() * 8);

    // End-to-end solve with 1T and 4T must produce identical complete partitions.
    let s1 = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 1,
            ..SolveSettings::default()
        },
    );
    let s4 = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 4,
            ..SolveSettings::default()
        },
    );
    assert_eq!(s1.status, SolveStatus::Solved);
    assert_eq!(s4.status, SolveStatus::Solved);
    assert_eq!(s1.n_regions, s4.n_regions);
    assert!(s1.n_regions >= 6);

    // Direct test of `verify_circuit_unwhitened_farkas`:
    // 1) Mixed-sign circuit {0, 1, 2} (`a_2 = +a_0 + a_1`) is NOT a Farkas cone -> must fail closed (`false`).
    let cc_mixed =
        crate::kkt_mgs_qr::CompactCircuit::from_indices(prob.m_ineq, &[0, 1, 2]).unwrap();
    assert!(
        !crate::kkt_rank1::verify_circuit_unwhitened_farkas(&prob, &ws.pre, cc_mixed, 2),
        "positive combination a_2 = a_0 + a_1 is NOT a Farkas cone"
    );
    // 2) Exact Farkas cone {2, 3, 4} (`a_2 + a_3 + a_4 = 0`, all positive weights) -> must certify `true`.
    let cc_farkas =
        crate::kkt_mgs_qr::CompactCircuit::from_indices(prob.m_ineq, &[2, 3, 4]).unwrap();
    assert!(
        crate::kkt_rank1::verify_circuit_unwhitened_farkas(&prob, &ws.pre, cc_farkas, 2),
        "exact unwhitened Farkas cone a_2 + a_3 + a_4 = 0 must certify true"
    );
    // 3) 3D tilted near-circuit (`a_0 = [-1,0,0]`, `a_1 = [0,-1,0]`, `a_2 = [1, 1, 5e-7]`) ->
    //    `5e-7` out-of-plane component makes `y_0 a_2 + y_1 a_0 + y_2 a_1 != 0`, must fail closed (`false`).
    let raw_tilt_3d = make_raw(
        3,
        3,
        1,
        vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
        vec![0.0; 3],
        vec![1.0, 1.0, 0.0],
        vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 5e-7],
        vec![1.0, 1.0, 1.0],
        vec![0.0; 3],
        vec![-1.0],
        vec![1.0],
    );
    let prob_tilt = NormalizedProblem::from_raw(&raw_tilt_3d).expect("valid 3D tilted problem");
    let ws_tilt = KktWorkspace::new(&prob_tilt);
    let cc_tilt = crate::kkt_mgs_qr::CompactCircuit::from_indices(3, &[0, 1, 2]).unwrap();
    assert!(
        !crate::kkt_rank1::verify_circuit_unwhitened_farkas(&prob_tilt, &ws_tilt.pre, cc_tilt, 2),
        "3D tilted 5e-7 out-of-plane near-circuit must fail closed"
    );
}

#[test]
fn test_f32_round_up_neg_overflow_and_r_lower_gap_guard() {
    use crate::graph::f64_to_f32_round_up;
    use empqp_core::lp::CenterVec;

    // Negative overflow on finite f64 must clamp to -f32::MAX (never -inf).
    assert_eq!(f64_to_f32_round_up(-1e40_f64), -f32::MAX);
    assert_eq!(f64_to_f32_round_up(-f64::INFINITY), -f32::INFINITY);
    assert_eq!(f64_to_f32_round_up(1e40_f64), f32::INFINITY);
    assert!(f64_to_f32_round_up(f64::NAN).is_nan());
    assert_eq!(f64_to_f32_round_up(0.0), 0.0);

    // Double-rounding guard: `e.r_lower_64()` must NEVER exceed the original `r_lower_64`!
    let traps = [
        (1.0_f64, 1.0 - 3e-16),
        (1.0_f64, 1.0 - 1e-7),
        (1.0_f64, 1.0 - f32::EPSILON as f64 * 0.49),
        (1e-3_f64, 1e-3 - 1e-11),
        (1e-6_f64, 1e-6 - 1e-14),
        (0.123_456_789_012_345_67_f64, 0.123_456_789_012_345_f64),
    ];
    for &(rad, r_lo) in &traps {
        let e = test_make_stack_entry(
            ActiveSetKey::U64(1),
            CenterVec::from_slice(&[0.0, 0.0]),
            rad,
            r_lo,
            true,
            false,
            false,
            false,
            false,
            1e-12,
            None,
            None,
        );
        assert!(
            e.r_lower_64() <= r_lo,
            "double-rounding violation for rad={rad:e}, r_lo={r_lo:e}: got {:e}",
            e.r_lower_64()
        );
    }
}

#[test]
fn test_swiss_table_simd_swar_h2_orthogonality_and_single_lock() {
    use crate::graph::ClaimOutcome;
    use crate::visited::{
        hash_active_set_key, match_empty_group16_simd, match_empty_group16_swar,
        match_h2_group16_simd, match_h2_group16_swar, swiss_h2, CellState, LocalVisited,
        SharedVisited, VisitedEntry, FLAG_STRICT_INFEAS,
    };

    // 1) `swiss_h2` uses bits 45..51 strictly orthogonal to shard bits (52..63) and slot bits (0..44).
    for shard_top in [0u64, 1, 0x555, 0xFFF] {
        for slot_low in [0u64, 1, 0x1FFF_FFFF_FFFF & ((1u64 << 45) - 1)] {
            for tag in 0u8..128 {
                let h = (shard_top << 52) | ((tag as u64) << 45) | slot_low;
                assert_eq!(swiss_h2(h), tag);
            }
        }
    }

    // 2) Bit-exact SIMD == SWAR across borrow-trap groups and 2,048 pseudo-random 16-byte groups.
    let traps: [[u8; 16]; 5] = [
        [
            0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x7F, 0x80, 0x00, 0x01,
            0x80, 0x00,
        ],
        [0x00; 16],
        [0x7F; 16],
        [0x80; 16],
        [
            0x80, 0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0x00, 0x01, 0x80, 0x00, 0x00, 0x01, 0x7F,
            0x80, 0x01,
        ],
    ];
    for grp in &traps {
        assert_eq!(match_empty_group16_simd(grp), match_empty_group16_swar(grp));
        for needle in 0u8..128 {
            assert_eq!(
                match_h2_group16_simd(grp, needle),
                match_h2_group16_swar(grp, needle),
                "SIMD/SWAR mismatch on trap group for needle={needle:#x}"
            );
        }
    }
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..2048 {
        let mut grp = [0u8; 16];
        for b in &mut grp {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (rng >> 56) as u8;
            *b = if r & 3 == 0 { 0x80 } else { r & 0x7F };
        }
        assert_eq!(
            match_empty_group16_simd(&grp),
            match_empty_group16_swar(&grp)
        );
        let needle = ((rng >> 48) as u8) & 0x7F;
        assert_eq!(
            match_h2_group16_simd(&grp, needle),
            match_h2_group16_swar(&grp, needle)
        );
    }

    // 3) Single-lock `SharedVisited::try_claim_unless_dead_with_hash`: zero writes on dead, zero `is_dead` on hits.
    let sv = SharedVisited::from_local_for_threads(LocalVisited::for_m_ineq(1000), 4, None);
    let init_bytes = sv.estimated_bytes();
    let k_dead = ActiveSetKey::from_indices(1000, &[3, 17, 501, 999]);
    let h_dead = hash_active_set_key(&k_dead);
    let mut dead_calls = 0usize;
    let out_dead = sv.try_claim_unless_dead_with_hash(&k_dead, h_dead, || {
        dead_calls += 1;
        true
    });
    assert_eq!(out_dead, ClaimOutcome::PrunedLicq);
    assert_eq!(dead_calls, 1);
    assert_eq!(sv.total_entries(), 0);
    assert_eq!(sv.estimated_bytes(), init_bytes);
    assert_eq!(sv.get(&k_dead), None);

    let k_live = ActiveSetKey::from_indices(1000, &[0, 64, 512, 998]);
    let h_live = hash_active_set_key(&k_live);
    let out_live = sv.try_claim_unless_dead_with_hash(&k_live, h_live, || {
        dead_calls += 1;
        false
    });
    assert_eq!(out_live, ClaimOutcome::Claimed);
    assert_eq!(dead_calls, 2);
    sv.finalize_with_hash(k_live.clone(), h_live, CellState::Region);
    // Re-claiming existing key MUST return Existing WITHOUT invoking `is_dead`!
    let out_hit = sv.try_claim_unless_dead_with_hash(&k_live, h_live, || {
        panic!("is_dead must never be invoked on existing key hits")
    });
    assert_eq!(
        out_hit,
        ClaimOutcome::Existing(VisitedEntry::from_state(CellState::Region))
    );

    // 4) Zero-byte `FLAG_STRICT_INFEAS` preservation across `SmallK16 -> SmallK32 -> General`.
    let mut lv = LocalVisited::with_capacity_for_m(16, 1000);
    let k1 = ActiveSetKey::from_indices(1000, &[1, 200, 999]);
    let h1 = hash_active_set_key(&k1);
    let raw_strict = (CellState::Infeas as u8) | FLAG_STRICT_INFEAS;
    assert_eq!(lv.insert_raw_if_absent_with_hash(&k1, h1, raw_strict), None);
    let k17 = ActiveSetKey::from_indices(1000, &(0..17).map(|i| i * 31).collect::<Vec<_>>());
    assert_eq!(lv.insert_if_absent(k17.clone(), CellState::Region), None);
    assert!(lv.is_smallk32());
    let ve1 = lv
        .get_raw_with_hash(&k1, h1)
        .expect("k1 preserved in SmallK32");
    assert_eq!(ve1.state(), CellState::Infeas);
    assert!(ve1.is_strict_infeas());
    let k33 = ActiveSetKey::from_indices(1000, &(0..33).map(|i| i * 29).collect::<Vec<_>>());
    assert_eq!(lv.insert_if_absent(k33.clone(), CellState::Thin), None);
    let ve1_gen = lv
        .get_raw_with_hash(&k1, h1)
        .expect("k1 preserved in General");
    assert_eq!(ve1_gen.state(), CellState::Infeas);
    assert!(ve1_gen.is_strict_infeas());

    // 5) `upsert_with_hash` & `SharedVisited::finalize_with_hash` must preserve high flag bits
    //    across `Bucket64` (`m <= 64`), `SwissTable` (`Small128` / `SmallK16`), and `General`.
    assert_eq!(
        lv.upsert_with_hash(k1.clone(), h1, CellState::Thin),
        Some(CellState::Infeas)
    );
    let ve1_gen_up = lv.get_raw_with_hash(&k1, h1).unwrap();
    assert_eq!(ve1_gen_up.state(), CellState::Thin);
    assert!(
        ve1_gen_up.is_strict_infeas(),
        "General upsert_with_hash must preserve FLAG_STRICT_INFEAS"
    );

    for &(m_tier, ref k_tier) in &[
        (64usize, ActiveSetKey::U64(0x55)),
        (100usize, ActiveSetKey::from_u128((1u128 << 70) | 3)),
        (1000usize, ActiveSetKey::from_indices(1000, &[2, 400, 999])),
    ] {
        let h_t = hash_active_set_key(k_tier);
        let mut lv_t = LocalVisited::with_capacity_for_m(16, m_tier);
        assert_eq!(
            lv_t.insert_raw_if_absent_with_hash(
                k_tier,
                h_t,
                (CellState::Infeas as u8) | FLAG_STRICT_INFEAS
            ),
            None
        );
        assert_eq!(
            lv_t.upsert_with_hash(k_tier.clone(), h_t, CellState::Licq),
            Some(CellState::Infeas)
        );
        let ve_t = lv_t.get_raw_with_hash(k_tier, h_t).unwrap();
        assert_eq!(ve_t.state(), CellState::Licq);
        assert!(
            ve_t.is_strict_infeas(),
            "LocalVisited m={m_tier} upsert_with_hash must preserve FLAG_STRICT_INFEAS"
        );
        let sv_t = SharedVisited::from_local_for_threads(lv_t, 4, None);
        sv_t.finalize_with_hash(k_tier.clone(), h_t, CellState::Region);
        let sve_t = sv_t.get_raw_with_hash(k_tier, h_t).unwrap();
        assert_eq!(sve_t.state(), CellState::Region);
        assert!(
            sve_t.is_strict_infeas(),
            "SharedVisited m={m_tier} finalize_with_hash must preserve FLAG_STRICT_INFEAS"
        );
    }
}

#[test]
fn test_tier1_box_filter_and_0lp_kill() {
    use crate::kkt::{append_tier1_inactive_rows_unit, ConstRowOutcome, KktWorkspace, RowKind};

    // Build strictly convex n=4, p=4, m=96 mpQP exercising:
    //  - 8 genuine active/boundary box constraints on z_j in [-0.5 + 0.4*th_j, 0.5 + 0.4*th_j],
    //  - 40 far-outside constraints (O(1) Cauchy-Schwarz fast-skip),
    //  - 40 moderately slack constraints (O(n) tight box-skip, not O(1)),
    //  - 4 near-boundary constraints inside 1 + 1e-6 inflation margin (must be kept),
    //  - 4 zero-gradient tautological constraints (must be skipped safely).
    let (n, p, m) = (4usize, 4usize, 96usize);
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.0;
    }
    let f = vec![0.0; n];
    let mut f_th = vec![0.0; n * p];
    for i in 0..n {
        f_th[i * p + i] = -1.0; // unconstrained z*(th) = 0.5 * th
    }
    let mut a = vec![0.0; m * n];
    let mut b = vec![0.0; m];
    let mut b_th = vec![0.0; m * p];

    // 0..8: genuine box bounds on z
    for j in 0..n {
        a[(2 * j) * n + j] = 1.0;
        b[2 * j] = 0.25;
        b_th[(2 * j) * p + j] = 0.1;

        a[(2 * j + 1) * n + j] = -1.0;
        b[2 * j + 1] = 0.25;
        b_th[(2 * j + 1) * p + j] = -0.1;
    }
    // 8..48: 40 far-outside rows (b = 50.0) -> skipped by O(1) Cauchy-Schwarz
    for r in 8..48 {
        let j = r % n;
        a[r * n + j] = 1.0;
        b[r] = 50.0;
        b_th[r * p + j] = 0.1;
    }
    // 48..88: 40 moderately slack rows (a orthogonal to large g_u component when z_0 active, b = 1.8)
    for r in 48..88 {
        let j = 1 + (r % (n - 1));
        a[r * n + j] = 1.0;
        b[r] = 1.8;
        b_th[r * p + j] = 0.05;
    }
    // 88..92: 4 tight boundary rows right at the inflated 1 + 1e-6 edge (must NOT be skipped)
    for k in 0..4 {
        let r = 88 + k;
        a[r * n + k] = 1.0;
        b[r] = 0.5 + 1e-8;
        b_th[r * p + k] = 0.0;
    }
    // 92..96: 4 zero-gradient tautological rows (z_k - 0.5*th_k <= 20.0 -> 0*th <= 20.0 at A=empty)
    for k in 0..4 {
        let r = 92 + k;
        a[r * n + k] = 1.0;
        b[r] = 20.0;
        b_th[r * p + k] = 0.5;
    }

    let raw = make_raw(n, m, p, h, f, f_th, a, b, b_th, vec![-1.0; p], vec![1.0; p]);
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw)
        .expect("normalized box-filter problem");
    let mut ws = KktWorkspace::new(&prob);
    let pre = &*ws.pre;

    // Evaluate at empty active set (g_u = 0, F_u = -L_H^{-1} F_th = (1/sqrt(2)) I)
    let is_active = vec![false; m];
    let g_u = vec![0.0; n];
    let mut f_u = vec![0.0; n * p];
    for j in 0..n {
        f_u[j * p + j] = 1.0 / (2.0_f64).sqrt();
    }
    let mut a_rows = Vec::new();
    let mut b_rhs = Vec::new();
    let mut row_err = Vec::new();
    let mut raw_gn = Vec::new();
    let mut row_kinds = Vec::new();
    let mut inact_ids = Vec::new();
    let out = append_tier1_inactive_rows_unit(
        pre,
        &f_u,
        &g_u,
        &is_active,
        m,
        n,
        p,
        1e-13,
        1.0,
        None,
        &mut a_rows,
        &mut b_rhs,
        &mut row_err,
        Some(&mut raw_gn),
        &mut row_kinds,
        &mut inact_ids,
    );
    assert!(matches!(out, ConstRowOutcome::Ok));
    // Far-outside (40), moderately slack (40), and zero-grad tautological (4) rows must be skipped!
    assert!(
        row_kinds.len() <= 16,
        "expected box-filter pre-screening to skip >=80 redundant rows, kept {}",
        row_kinds.len()
    );
    // All 4 near-boundary rows (88..92) MUST be retained (1 + 1e-6 box inflation guard).
    for r in 88..92 {
        assert!(
            row_kinds.contains(&RowKind::Inactive(r as u32)),
            "near-boundary row {r} must be retained under 1 + 1e-6 inflation"
        );
    }
    // Every skipped row must stay strictly slack across all 16 corners of [-(1+1e-8), +(1+1e-8)]^4.
    for i in 0..m {
        if row_kinds.contains(&RowKind::Inactive(i as u32)) {
            continue;
        }
        for mask in 0..(1usize << p) {
            let mut th = [0.0f64; 4];
            for t in 0..p {
                th[t] = if ((mask >> t) & 1) == 0 {
                    1.0 + 1e-8
                } else {
                    -(1.0 + 1e-8)
                };
            }
            let z = [0.5 * th[0], 0.5 * th[1], 0.5 * th[2], 0.5 * th[3]];
            let mut lhs = 0.0;
            for j in 0..n {
                lhs += raw.a[i * n + j] * z[j];
            }
            let mut rhs = raw.b[i];
            for t in 0..p {
                rhs += raw.b_th[i * p + t] * th[t];
            }
            assert!(
                rhs - lhs > 1e-9,
                "skipped row {i} violated outward-box slack at corner {mask}: {}",
                rhs - lhs
            );
        }
    }

    // Fail-closed NaN guard: corrupting one row's w_const_unit to NaN must NOT skip it.
    let mut bad_pre = pre.clone();
    bad_pre.w_const_unit[10] = f64::NAN;
    bad_pre.w_const_unit_f32[10] = f32::NAN;
    bad_pre.w_const_abs_f32_hi[10] = f32::INFINITY;
    a_rows.clear();
    b_rhs.clear();
    row_err.clear();
    raw_gn.clear();
    row_kinds.clear();
    let out_nan = append_tier1_inactive_rows_unit(
        &bad_pre,
        &f_u,
        &g_u,
        &is_active,
        m,
        n,
        p,
        1e-13,
        1.0,
        None,
        &mut a_rows,
        &mut b_rhs,
        &mut row_err,
        Some(&mut raw_gn),
        &mut row_kinds,
        &mut inact_ids,
    );
    assert!(
        matches!(out_nan, ConstRowOutcome::Ambiguous),
        "NaN row must fail closed to Ambiguous, got {out_nan:?}"
    );

    // 0-LP box infeasibility kill: shift row 9 to b = -2.0 (strictly violated on all of [-1, 1]^4
    // even with nonzero gradient!).
    let mut infeas_pre = pre.clone();
    infeas_pre.w_const_unit[9] = -2.0;
    infeas_pre.w_const_unit_f32[9] = -2.0;
    infeas_pre.w_const_abs_f32_hi[9] = 2.0;
    a_rows.clear();
    b_rhs.clear();
    row_err.clear();
    raw_gn.clear();
    row_kinds.clear();
    let out_infeas = append_tier1_inactive_rows_unit(
        &infeas_pre,
        &f_u,
        &g_u,
        &is_active,
        m,
        n,
        p,
        1e-13,
        1.0,
        None,
        &mut a_rows,
        &mut b_rhs,
        &mut row_err,
        Some(&mut raw_gn),
        &mut row_kinds,
        &mut inact_ids,
    );
    match out_infeas {
        ConstRowOutcome::Infeasible(Some((row_i, box_hi))) => {
            assert_eq!(row_i, 9);
            assert!(box_hi < -0.5, "expected box_hi < -0.5, got {box_hi}");
            assert!(
                row_kinds.is_empty(),
                "0-LP box kill must exit before emitting rows"
            );
        }
        other => panic!("expected ConstRowOutcome::Infeasible(Some((9, _))), got {other:?}"),
    }

    // End-to-end solve parity: 4 independent box-clipped coordinates -> exactly 3^4 = 81 CRs!
    let sol = solve_with_settings(
        &raw,
        &SolveSettings {
            min_norm_radius: 1e-6,
            threads: 1,
            ..SolveSettings::default()
        },
    );
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 81, "exact 3^4 = 81 CRs expected");
    assert!(sol.diagnostics.max_kkt_residual <= 1e-9);

    // Also exercise `4x8` (`p=6`) and `wide` (`p=10`) SIMD kernels (and Scalar fallback under
    // `EMPQP_FORCE_SCALAR=1`) for skip parity, Stage-2/3 0-LP kill, and NaN fail-closed behavior.
    for &p_k in &[6usize, 10usize] {
        let (n_k, m_k) = (p_k, 80usize);
        let mut h_k = vec![0.0; n_k * n_k];
        for i in 0..n_k {
            h_k[i * n_k + i] = 2.0;
        }
        let mut f_th_k = vec![0.0; n_k * p_k];
        for i in 0..n_k {
            f_th_k[i * p_k + i] = -1.0;
        }
        let mut a_k = vec![0.0; m_k * n_k];
        let mut b_k = vec![0.0; m_k];
        let b_th_k = vec![0.0; m_k * p_k];
        for r in 0..m_k {
            let j = r % n_k;
            a_k[r * n_k + j] = 1.0;
            // 0..16 tight/boundary (must keep), 16..48 moderate (Stage 2/3 skip), 48..80 far (Stage 1 O(1) skip)
            b_k[r] = if r < 16 {
                0.5 + 1e-8
            } else if r < 48 {
                1.2
            } else {
                50.0
            };
        }
        let raw_k = make_raw(
            n_k,
            m_k,
            p_k,
            h_k,
            vec![0.0; n_k],
            f_th_k,
            a_k,
            b_k,
            b_th_k,
            vec![-1.0; p_k],
            vec![1.0; p_k],
        );
        let prob_k = empqp_core::problem::NormalizedProblem::from_raw(&raw_k).expect("norm");
        let ws_k = KktWorkspace::new(&prob_k);
        let pre_k = &*ws_k.pre;
        let is_act_k = vec![false; m_k];
        let g_u_k = vec![0.0; n_k];
        let mut f_u_k = vec![0.0; n_k * p_k];
        for j in 0..n_k {
            f_u_k[j * p_k + j] = 1.0 / (2.0_f64).sqrt();
        }
        let (mut ar, mut br, mut er, mut gn, mut rk, mut ids) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let out_k = append_tier1_inactive_rows_unit(
            pre_k,
            &f_u_k,
            &g_u_k,
            &is_act_k,
            m_k,
            n_k,
            p_k,
            1e-13,
            1.0,
            None,
            &mut ar,
            &mut br,
            &mut er,
            Some(&mut gn),
            &mut rk,
            &mut ids,
        );
        assert!(matches!(out_k, ConstRowOutcome::Ok));
        assert_eq!(
            rk.len(),
            16,
            "p={p_k}: expected exact 16 tight rows kept (64 skipped across Stage 1/2/3), got {}",
            rk.len()
        );
        assert_eq!(ar.len(), 16 * p_k);
        assert_eq!(br.len(), 16);
        assert_eq!(er.len(), 16);
        assert_eq!(gn.len(), 16);
        for r in 0..16 {
            assert!(rk.contains(&RowKind::Inactive(r as u32)));
        }

        // 0-LP box infeasibility kill on row 17
        let mut pre_inf = pre_k.clone();
        pre_inf.w_const_unit[17] = -3.0;
        pre_inf.w_const_unit_f32[17] = -3.0;
        pre_inf.w_const_abs_f32_hi[17] = 3.0;
        ar.clear();
        br.clear();
        er.clear();
        gn.clear();
        rk.clear();
        let out_inf = append_tier1_inactive_rows_unit(
            &pre_inf,
            &f_u_k,
            &g_u_k,
            &is_act_k,
            m_k,
            n_k,
            p_k,
            1e-13,
            1.0,
            None,
            &mut ar,
            &mut br,
            &mut er,
            Some(&mut gn),
            &mut rk,
            &mut ids,
        );
        assert!(
            matches!(out_inf, ConstRowOutcome::Infeasible(Some((17, bh))) if bh < -0.5),
            "p={p_k}: expected 0-LP box kill on row 17, got {out_inf:?}"
        );
        assert!(ar.is_empty() && br.is_empty() && er.is_empty() && gn.is_empty());

        // Fail-closed NaN guard on row 50
        let mut pre_nan = pre_k.clone();
        pre_nan.w_const_unit[50] = f64::NAN;
        pre_nan.w_const_unit_f32[50] = f32::NAN;
        pre_nan.w_const_abs_f32_hi[50] = f32::INFINITY;
        ar.clear();
        br.clear();
        er.clear();
        gn.clear();
        rk.clear();
        let out_nan = append_tier1_inactive_rows_unit(
            &pre_nan,
            &f_u_k,
            &g_u_k,
            &is_act_k,
            m_k,
            n_k,
            p_k,
            1e-13,
            1.0,
            None,
            &mut ar,
            &mut br,
            &mut er,
            Some(&mut gn),
            &mut rk,
            &mut ids,
        );
        assert!(
            matches!(out_nan, ConstRowOutcome::Ambiguous),
            "p={p_k}: NaN row must fail closed to Ambiguous, got {out_nan:?}"
        );
    }
    let _ = &mut ws;
}

/// 13-16 element LICQ circuit extraction + `CompactCircuitIndex` zero-alloc
/// `&[u64]` matching, AND `verify_key_covers_facet_pointwise` parity vs `rebuild_kkt_for_cover`
/// including strict gray-band / invalid-input fail-closed fallback (`None`).
#[test]
fn test_16bit_licq_circuit_index_and_pointwise_cover_fallback() {
    use crate::kkt::KktWorkspace;
    use crate::kkt_cover::{rebuild_kkt_for_cover, verify_key_covers_facet_pointwise};
    use crate::kkt_mgs_qr::{
        verify_and_record_unwhitened_circuit, CompactCircuit, LicqCircuitEntry, SharedLicqCircuits,
        MAX_COMPACT_LICQ_M, MAX_LICQ_CIRCUIT_BITS,
    };
    use empqp_core::problem::NormalizedProblem;

    assert_eq!(MAX_LICQ_CIRCUIT_BITS, 16);

    // 1. 16-element exact dependent circuit (`n = 16`, rows 0..15 = e_0..e_14, row 15 = sum e_0..e_14,
    //    row 16 = sum + 1e-11 e_15) plus 13-element circuit (12D high-dimensional MOAS regime).
    for &(dep_len, n_dim) in &[(13usize, 13usize), (16usize, 16usize)] {
        let supp_len = dep_len - 1;
        let m = dep_len + 1;
        let mut h = vec![0.0f64; n_dim * n_dim];
        for i in 0..n_dim {
            h[i * n_dim + i] = 1.0;
        }
        let mut a = vec![0.0f64; m * n_dim];
        for i in 0..supp_len {
            a[i * n_dim + i] = 1.0;
            a[supp_len * n_dim + i] = 1.0;
            a[dep_len * n_dim + i] = 1.0;
        }
        a[dep_len * n_dim + supp_len] = 1e-11;
        let raw = make_raw(
            n_dim,
            m,
            1,
            h,
            vec![0.0; n_dim],
            vec![0.0; n_dim],
            a,
            vec![1.0; m],
            vec![0.0; m],
            vec![-1.0],
            vec![1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).expect("valid LICQ QP");
        let mut ws = KktWorkspace::new(&prob);
        let supp: Vec<usize> = (0..supp_len).collect();
        let (ver_dep, rec_dep) = verify_and_record_unwhitened_circuit(
            &prob,
            &ws.pre.a_ineq_norms,
            supp_len,
            &supp,
            None,
            &mut ws.cache.licq_circuits64,
            &mut ws.cache.licq_circuits_compact,
        );
        assert!(ver_dep, "{dep_len}-row exact dependence must be verified");
        let rec = rec_dep.expect("circuit entry");

        // Full-rank perturbed row MUST NOT be misclassified.
        let (ver_full, rec_full) = verify_and_record_unwhitened_circuit(
            &prob,
            &ws.pre.a_ineq_norms,
            dep_len,
            &supp,
            None,
            &mut ws.cache.licq_circuits64,
            &mut ws.cache.licq_circuits_compact,
        );
        assert!(
            !ver_full && rec_full.is_none(),
            "{dep_len}-row full-rank set must NEVER be misclassified"
        );

        // Round-trip through `SharedLicqCircuits` -> `KktWorkspace` -> `CompactCircuitIndex` (including Dyn words!).
        let shared =
            std::sync::Arc::new(SharedLicqCircuits::from_seed(MAX_COMPACT_LICQ_M, &[], &[]));
        if dep_len == 16 {
            let idx16 = [
                0, 7, 65, 130, 260, 520, 1030, 2060, 4120, 8240, 12_000, 18_000, 25_000, 35_000,
                50_000, 65_530,
            ];
            let cc16 = CompactCircuit::from_indices(MAX_COMPACT_LICQ_M, &idx16)
                .expect("16-bit CompactCircuit");
            assert_eq!(cc16.len, 16);
            shared.publish(LicqCircuitEntry::Compact(cc16));
            ws.attach_shared_licq(shared, 0);
            ws.sync_from_shared_licq();
            let sup_key = ActiveSetKey::from_indices(
                MAX_COMPACT_LICQ_M,
                &[
                    0, 3, 7, 65, 130, 260, 520, 1030, 2060, 4120, 8240, 12_000, 18_000, 25_000,
                    35_000, 50_000, 65_530,
                ],
            );
            assert!(ws.cache.is_licq_superset(&sup_key));
            let ActiveSetKey::Dyn(ref words) = sup_key else {
                panic!("expected Dyn key for MAX_COMPACT_LICQ_M");
            };
            assert!(ws.cache.find_matching_licq_compact_words(words).is_some());
            let non_sup = ActiveSetKey::from_indices(
                MAX_COMPACT_LICQ_M,
                &[
                    0, 7, 65, 130, 260, 520, 1030, 2060, 4120, 8240, 12_000, 18_000, 25_000,
                    35_000, 50_000, 65_529,
                ],
            );
            assert!(!ws.cache.is_licq_superset(&non_sup));
            let ActiveSetKey::Dyn(ref words_ns) = non_sup else {
                panic!("expected Dyn key");
            };
            assert!(ws
                .cache
                .find_matching_licq_compact_words(words_ns)
                .is_none());
        } else {
            ws.publish_local_licq(Some(rec));
            let sup = ActiveSetKey::from_indices(m, &(0..dep_len).collect::<Vec<_>>());
            assert!(ws.cache.is_licq_superset(&sup));
            let non_sup = ActiveSetKey::from_indices(m, &(0..supp_len).collect::<Vec<_>>());
            assert!(!ws.cache.is_licq_superset(&non_sup));
        }
    }

    // 2. `verify_key_covers_facet_pointwise` parity vs `rebuild_kkt_for_cover` + gray-band fallback.
    // 2D QP: min 0.5 ||z - theta||^2 s.t. z_0 <= 0.4, z_1 <= 0.4, -z_0 <= 0.4, -z_1 <= 0.4.
    // Active set {0} covers theta_0 >= 0.4, |theta_1| <= 0.4; shared facet with {} is theta_0 = 0.4.
    let raw = make_raw(
        2,
        4,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
        vec![0.4, 0.4, 0.4, 0.4],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize 2D box QP");
    let mut ws = KktWorkspace::new(&prob);
    let key_0 = ActiveSetKey::from_indices(prob.m_ineq, &[0]);
    let r_cut: f64 = 1e-6;

    // Helper matching `graph_expand::eval_sys_cover_pair`.
    let ref_cover = |ws: &mut KktWorkspace, theta_f: &[f64], fn_v: &[f64], want_rcut: bool| {
        let sys = rebuild_kkt_for_cover(&prob, &key_0, ws).expect("rebuild_kkt_for_cover");
        let step_out = (1e-3 * r_cut).clamp(1e-11, 1e-8);
        let mut cov_out = true;
        let mut cov_rcut = want_rcut;
        let tp = [theta_f[0] + r_cut * fn_v[0], theta_f[1] + r_cut * fn_v[1]];
        if tp[0].abs() >= 1.0 - 1e-9 || tp[1].abs() >= 1.0 - 1e-9 {
            cov_rcut = false;
        }
        for r in 0..sys.q_rows {
            let row = &sys.a_rows[r * 2..(r + 1) * 2];
            let nrm = (row[0] * row[0] + row[1] * row[1]).sqrt();
            let rhs = sys.b_rhs[r];
            let dot_f = row[0] * theta_f[0] + row[1] * theta_f[1];
            let dot_n = row[0] * fn_v[0] + row[1] * fn_v[1];
            if (dot_f - rhs) / nrm > 1e-5 || (dot_n / nrm > 0.999 && (rhs - dot_f) / nrm < step_out)
            {
                cov_out = false;
            }
            let sl_p = rhs - (row[0] * tp[0] + row[1] * tp[1]);
            if sl_p <= sys.row_err_norm[r] + 1e-9 * nrm {
                cov_rcut = false;
            }
        }
        (cov_out, cov_rcut)
    };

    // Case A: Exact shared facet `theta_f = (0.4, 0.0)`, outward normal `(+1, 0)` -> covered `(true, true)`.
    let pw_cov = verify_key_covers_facet_pointwise(
        &prob,
        &key_0,
        true,
        &[0.4, 0.0],
        &[1.0, 0.0],
        r_cut,
        true,
        &mut ws,
    );
    let ref_cov = ref_cover(&mut ws, &[0.4, 0.0], &[1.0, 0.0], true);
    assert_eq!(pw_cov, Some(ref_cov));
    assert_eq!(ref_cov, (true, true));

    // Case B: Non-covering facet `theta_f = (-0.4, 0.0)`, outward normal `(-1, 0)` -> `(false, false)`.
    let pw_miss = verify_key_covers_facet_pointwise(
        &prob,
        &key_0,
        true,
        &[-0.4, 0.0],
        &[-1.0, 0.0],
        r_cut,
        true,
        &mut ws,
    );
    let ref_miss = ref_cover(&mut ws, &[-0.4, 0.0], &[-1.0, 0.0], true);
    assert_eq!(pw_miss, Some(ref_miss));
    assert_eq!(ref_miss, (false, false));

    // Case C: Non-finite input (`NaN`) -> strict fail-closed `None`.
    let pw_nan = verify_key_covers_facet_pointwise(
        &prob,
        &key_0,
        true,
        &[f64::NAN, 0.0],
        &[1.0, 0.0],
        r_cut,
        true,
        &mut ws,
    );
    assert!(pw_nan.is_none(), "NaN theta_f must fail closed to None");

    // Case D: Gray-band `r_cut` probe right on the `1e-9` boundary (`theta_f = (0.4, 0.4)`,
    // outward normal `(+1, 0)` -> inactive constraint `z_1 <= 0.4` has slack 0 at probe;
    // slightly inside at `theta_f = (0.4, 0.4 - 5e-10)` sits squarely in the `r_cut` gray band).
    let pw_gray = verify_key_covers_facet_pointwise(
        &prob,
        &key_0,
        true,
        &[0.4, 0.4 - 5e-10],
        &[1.0, 0.0],
        r_cut,
        true,
        &mut ws,
    );
    assert!(
        pw_gray.is_none(),
        "gray-band r_cut probe must fail closed to None (fallback to rebuild_kkt_for_cover), got {pw_gray:?}"
    );
}

/// High `inv_r_fro` MGS-QR dual row whose `r_cut`
/// probe slack `sl_p` falls inside the `d_fac_dw * (1 + sqrt(k) * rinv_r * inv_r_fro) * scale`
/// error gray band must strictly return `None` to fall back
/// to `rebuild_kkt_for_cover`.
#[test]
fn test_pointwise_cover_mgs_qr_dual_err_gray_band() {
    use crate::kkt::{factor_and_solve_tier1_active, KktWorkspace, Tier1ActiveOutcome};
    use crate::kkt_cover::verify_key_covers_facet_pointwise;
    use empqp_core::problem::NormalizedProblem;

    // Dense ill-conditioned SPD H (`cond(L_H) ~ 700 <= 1e4`) + two nearly collinear active rows
    // (`inv_r_fro2 >> 1e5`) forces Tier-1 Cholesky -> Tier-1 MGS-QR with large `inv_r_fro` and
    // non-zero `d_fac_dw = 2 * whiten_c_w`.
    let raw = make_raw(
        2,
        2,
        2,
        vec![10000.0, 99.0, 99.0, 1.0],
        vec![0.0, 0.0],
        vec![-10.0, 0.0, 0.0, -10.0],
        vec![1.0, 0.0, 1.0, 5e-5],
        vec![0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob = NormalizedProblem::from_raw(&raw).expect("normalize MGS-QR dual-err QP");
    let mut ws = KktWorkspace::new(&prob);
    let key = ActiveSetKey::from_indices(prob.m_ineq, &[0, 1]);
    let r_cut: f64 = 1e-7;

    let solved =
        match factor_and_solve_tier1_active(&prob, &key, false, false, false, r_cut, &mut ws, None)
        {
            Tier1ActiveOutcome::Solved(s) => s,
            Tier1ActiveOutcome::StructuralLicq(_) => {
                panic!("expected Tier-1 MGS-QR Solved, got StructuralLicq")
            }
            Tier1ActiveOutcome::Escalate => panic!("expected Tier-1 MGS-QR Solved, got Escalate"),
        };
    assert!(
        solved.is_mgs_qr(),
        "high inv_r_fro2 active set must take MGS-QR path"
    );

    let k = solved.k;
    let p_eff = prob.p_eff;
    let d_fac_dw = 2.0 * ws.pre.whiten_c_w(&prob);
    let inv_r_fro = solved.inv_r_fro2.sqrt();
    let k_sqrt = (k as f64).sqrt();
    let dual_scale = solved.active_w_input_scale + ws.pre.u_shift_mag;

    let mut gn = [0.0f64; 2];
    let mut gr = [0.0f64; 2];
    let mut old_thresh = [0.0f64; 2];
    let mut new_thresh = [0.0f64; 2];
    for r in 0..k {
        let fl = &ws.tier1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
        gn[r] = (fl[0] * fl[0] + fl[1] * fl[1]).sqrt();
        gr[r] = ws.tier1.g_lam_tilde[r];
        let base = ws.mgs.row_dual_base[r];
        let rinv_r = ws.mgs.row_rinv_l2[r];
        let old_raw = base
            + d_fac_dw * rinv_r * dual_scale
            + 4.0 * ((p_eff + 4) as f64) * f64::EPSILON * (1.0 + inv_r_fro) * (gn[r] + gr[r].abs());
        let new_raw = base
            + d_fac_dw * (1.0 + k_sqrt * rinv_r * inv_r_fro) * dual_scale
            + 8.0 * ((p_eff + 4) as f64) * f64::EPSILON * (gn[r] + gr[r].abs());
        old_thresh[r] = old_raw + 1e-9 * gn[r];
        new_thresh[r] = new_raw + 1e-9 * gn[r];
    }

    // Target row 0 to sit strictly between the naive and conservative thresholds (`old < target < new`),
    // while row 1 has generous slack well above `new_thresh[1]`, and choose `facet_normal`
    // orthogonal to row 0's gradient (pointing inward for row 1) so `sl_p(0) == target_0`.
    assert!(
        new_thresh[0] > 10.0 * old_thresh[0],
        "expected wide gap between old ({:.3e}) and new ({:.3e}) MGS-QR dual error bounds",
        old_thresh[0],
        new_thresh[0]
    );
    let fl0 = [ws.tier1.f_lam_tilde[0], ws.tier1.f_lam_tilde[1]];
    let fl1 = [ws.tier1.f_lam_tilde[2], ws.tier1.f_lam_tilde[3]];
    let det = fl0[0] * fl1[1] - fl0[1] * fl1[0];
    assert!(det.abs() > 1e-6, "dual gradients must span R^2, det={det}");

    let target0 = 0.5 * (old_thresh[0] + new_thresh[0]);
    // Solve `fl0 . theta_f + gr[0] = target0`, `fl1 . theta_f + gr[1] = target1` keeping
    // `theta_f` strictly inside `[-0.5, 0.5]^2` while `target1 > 2 * new_thresh[1]`.
    let mut target1 = 4.0 * new_thresh[1];
    let mut theta_f = [0.0f64; 2];
    let mut found = false;
    for scale in [4.0, 2.5, 1.5, 1.05, 10.0, 50.0, 500.0] {
        target1 = scale * new_thresh[1];
        let rhs0 = target0 - gr[0];
        let rhs1 = target1 - gr[1];
        let t0 = (rhs0 * fl1[1] - fl0[1] * rhs1) / det;
        let t1 = (fl0[0] * rhs1 - rhs0 * fl1[0]) / det;
        if t0.abs() < 0.8 && t1.abs() < 0.8 {
            theta_f = [t0, t1];
            found = true;
            break;
        }
    }
    assert!(
        found,
        "failed to find interior theta_f in [-0.8, 0.8]^2 (gr={gr:?}, old={old_thresh:?}, new={new_thresh:?})"
    );
    let mut fn_v = [-fl0[1] / gn[0], fl0[0] / gn[0]];
    if fl1[0] * fn_v[0] + fl1[1] * fn_v[1] < 0.0 {
        fn_v = [-fn_v[0], -fn_v[1]];
    }
    let sl_p0 =
        gr[0] + fl0[0] * (theta_f[0] + r_cut * fn_v[0]) + fl0[1] * (theta_f[1] + r_cut * fn_v[1]);
    let sl_p1 =
        gr[1] + fl1[0] * (theta_f[0] + r_cut * fn_v[0]) + fl1[1] * (theta_f[1] + r_cut * fn_v[1]);
    assert!(
        sl_p0 > old_thresh[0] && sl_p0 < new_thresh[0],
        "row 0 probe slack {sl_p0:.6e} must sit strictly inside ({:.6e}, {:.6e})",
        old_thresh[0],
        new_thresh[0]
    );
    assert!(
        sl_p1 > new_thresh[1],
        "row 1 probe slack {sl_p1:.6e} must stay above {:.6e} (target1={target1:.6e})",
        new_thresh[1]
    );

    let out =
        verify_key_covers_facet_pointwise(&prob, &key, true, &theta_f, &fn_v, r_cut, true, &mut ws);
    assert!(
        out.is_none(),
        "MGS-QR dual row inside high-inv_r_fro error gray band MUST return None, got {out:?}"
    );
}

/// Pointwise/scan cover ambiguity, missing error-bound fail-closed, and circuit-index version sync:
/// 1) `has_au` constant inactive row with `sf_lo <= row_raw_err_ub + 1e-9` and `want_rcut_probe = false`
///    MUST trigger `CoverScanOut::GrayBand` (and `verify_key_covers_facet_pointwise == None`), never `Pass`.
/// 2) Missing / `NaN` `b_th_norm_err` fails closed (`cov_rcut == false`).
/// 3) `CompactCircuitIndex` version sync detects same-length middle-slot eviction without false stale hits.
#[test]
fn test_scan_cover_const_inact_ambiguous_gray_band() {
    use crate::kkt::{mark_active_flags, KktWorkspace};
    use crate::kkt_cover::{
        scan_cover_inactive_f32, verify_key_covers_facet_pointwise, CoverScanOut,
    };
    use crate::kkt_mgs_qr::{CompactCircuit, LICQ_CIRCUIT_CAP};
    use empqp_core::problem::NormalizedProblem;

    // 1a. End-to-end `verify_key_covers_facet_pointwise(..., want_rcut_probe = false)`:
    // H = I, f_th = -I -> u_shift_th = I. Row 0: `z_0 <= 5e-10 + theta_0` has `has_au = true`,
    // `w_th = [0, 0]`, `w_const = 5e-10`. For empty active set `u = 0`, row 0 is a constant
    // inactive row `0 * theta <= 5e-10` inside `<= row_raw_err_ub + 1e-9`.
    let raw_small = make_raw(
        2,
        2,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![5e-10, 0.5],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob_small = NormalizedProblem::from_raw(&raw_small).expect("normalize const-row QP");
    let mut ws_small = KktWorkspace::new(&prob_small);
    let key_empty = ActiveSetKey::from_indices(prob_small.m_ineq, &[]);
    let pw_res = verify_key_covers_facet_pointwise(
        &prob_small,
        &key_empty,
        true,
        &[0.0, 0.0],
        &[1.0, 0.0],
        1e-6,
        false,
        &mut ws_small,
    );
    assert!(
        pw_res.is_none(),
        "constant has_au inactive row with sf_lo <= 1e-9 and want_rcut_probe=false MUST return None, got {pw_res:?}"
    );

    // 1b. Direct `scan_cover_inactive_f32` when `sf_lo = 5e-8 > 1e-9` yet `sf_lo <= row_raw_err_ub + 1e-9`:
    // MUST return `CoverScanOut::GrayBand` (not `Pass`), whereas `sf_lo = 1.0 >> row_raw_err_ub + 1e-9` passes.
    let raw_mid = make_raw(
        2,
        2,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![5e-8, 0.5],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob_mid = NormalizedProblem::from_raw(&raw_mid).expect("normalize mid const-row QP");
    let mut ws_mid = KktWorkspace::new(&prob_mid);
    ws_mid.tier1.active_idx.clear();
    ws_mid.tier1.lazy.u0.resize(2, 0.0);
    ws_mid.tier1.lazy.u0.fill(0.0);
    ws_mid.tier1.lazy.ud.resize(2, 0.0);
    ws_mid.tier1.lazy.ud.fill(0.0);
    mark_active_flags(&mut ws_mid.tier1.is_active, prob_mid.m_ineq, &[]);
    let out_gray = scan_cover_inactive_f32(
        &prob_mid,
        &ws_mid.pre,
        &mut ws_mid.tier1,
        false,
        &[0.0, 0.0],
        &[1.0, 0.0],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1e-4, // row_raw_err_ub >= 2e-4 >> sf = 5e-8
        1e-14,
        1e-6,
        1e-9,
        false,
    );
    assert!(
        matches!(out_gray, CoverScanOut::GrayBand),
        "constant has_au row with 1e-9 < sf_lo <= row_raw_err_ub + 1e-9 MUST return GrayBand, got {out_gray:?}"
    );

    let raw_safe = make_raw(
        2,
        2,
        2,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![1.0, 0.5],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let prob_safe = NormalizedProblem::from_raw(&raw_safe).expect("normalize safe const-row QP");
    let mut ws_safe = KktWorkspace::new(&prob_safe);
    ws_safe.tier1.active_idx.clear();
    ws_safe.tier1.lazy.u0.resize(2, 0.0);
    ws_safe.tier1.lazy.u0.fill(0.0);
    ws_safe.tier1.lazy.ud.resize(2, 0.0);
    ws_safe.tier1.lazy.ud.fill(0.0);
    mark_active_flags(&mut ws_safe.tier1.is_active, prob_safe.m_ineq, &[]);
    let out_pass = scan_cover_inactive_f32(
        &prob_safe,
        &ws_safe.pre,
        &mut ws_safe.tier1,
        false,
        &[0.0, 0.0],
        &[1.0, 0.0],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1e-4,
        1e-14,
        1e-6,
        1e-9,
        false,
    );
    assert!(
        matches!(out_pass, CoverScanOut::Pass { cov_rcut: false }),
        "strictly positive constant row (sf_lo >> row_raw_err_ub + 1e-9) should pass, got {out_pass:?}"
    );

    // 2. Missing / NaN `b_th_norm_err` fails closed (`cov_rcut == false`).
    let mut prob_dom = NormalizedProblem::from_raw(&raw_safe).expect("norm");
    prob_dom.k_th_norm = 1;
    prob_dom.a_th_norm = vec![1.0, 0.0];
    prob_dom.b_th_norm = vec![0.5];
    for bad_err in [Vec::new(), vec![f64::NAN]] {
        prob_dom.b_th_norm_err = bad_err;
        let mut ws_d = KktWorkspace::new(&prob_dom);
        let res = verify_key_covers_facet_pointwise(
            &prob_dom,
            &key_empty,
            true,
            &[0.0, 0.0],
            &[1.0, 0.0],
            1e-6,
            true,
            &mut ws_d,
        );
        assert!(
            matches!(res, Some((true, false)) | None),
            "missing/NaN b_th_norm_err must fail closed (cov_rcut=false), got {res:?}"
        );
    }

    // 3. `CompactCircuitIndex` exact version sync detects same-length middle-slot eviction.
    let m_big = 400usize;
    let mut ws_idx = KktWorkspace::new(&prob_safe);
    ws_idx.cache.licq_circuits_compact.clear();
    for i in 0..LICQ_CIRCUIT_CAP {
        let cc = CompactCircuit::from_indices(m_big, &[i, i + 1, i + 2]).expect("cc3");
        ws_idx.cache.licq_circuits_compact.push(cc);
    }
    ws_idx.cache.bump_licq_compact_version();
    ws_idx.cache.rebuild_licq_compact_index();
    assert!(ws_idx.cache.licq_compact_index.is_synced_with(
        &ws_idx.cache.licq_circuits_compact,
        ws_idx.cache.licq_compact_version
    ));
    // Evict middle slot (preserving len == 256 and circuits[0].sig) + bump version.
    let evicted_in = CompactCircuit::from_indices(m_big, &[300, 350]).expect("cc2");
    ws_idx.cache.licq_circuits_compact[128] = evicted_in;
    ws_idx.cache.bump_licq_compact_version();
    assert!(
        !ws_idx.cache.licq_compact_index.is_synced_with(
            &ws_idx.cache.licq_circuits_compact,
            ws_idx.cache.licq_compact_version
        ),
        "version mismatch must immediately invalidate stale CompactCircuitIndex"
    );
    let key_new = ActiveSetKey::from_indices(m_big, &[300, 350, 399]);
    assert!(
        ws_idx.cache.is_licq_superset(&key_new),
        "stale index must fall back to linear scan and match evicted-in circuit"
    );
}

#[test]
fn test_d_one_cone_boundary_and_dense_soa_matches_f64() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_f64, compute_minrep_ws, MinrepWorkspace};

    let mut ws = MinrepWorkspace::new();
    let mut rng = 0xD1C0_4E50_A55A_1337_u64;
    let next_u = |s: &mut u64| -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    for &p in &[4usize, 8, 12, 20] {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        // Domain box [-1, 1]^p
        for d in 0..p {
            let mut rp = vec![0.0; p];
            rp[d] = 1.0;
            a.extend_from_slice(&rp);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, 1));

            let mut rn = vec![0.0; p];
            rn[d] = -1.0;
            a.extend_from_slice(&rn);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, -1));
        }

        // 24 true cuts tangent to sphere radius ~0.55 (guaranteed irredundant)
        let mut base_cuts: Vec<(Vec<f64>, f64)> = Vec::new();
        for c in 0..24usize {
            let mut row = vec![0.0; p];
            let mut n2 = 0.0f64;
            for v in row.iter_mut() {
                let u = next_u(&mut rng);
                *v = u;
                n2 += u * u;
            }
            let nrm = n2.sqrt();
            for v in row.iter_mut() {
                *v /= nrm;
            }
            let rhs = 0.52 + 0.002 * (c as f64);
            base_cuts.push((row.clone(), rhs));
            a.extend_from_slice(&row);
            b.push(rhs);
            kinds.push(RowKind::Inactive(c as u32));
        }

        // 56 additional rows (total m_poly = 80 >= 48 -> exercises d_one filter & dense compacted SoA):
        // Mix of tight redundant cone combos, slight negative-y boundary cuts, and ill-conditioned near-collinear rows.
        for r in 0..56usize {
            let (ref r0, b0) = base_cuts[r % base_cuts.len()];
            let (ref r1, b1) = base_cuts[(r * 7 + 3) % base_cuts.len()];
            let (ref r2, b2) = base_cuts[(r * 11 + 5) % base_cuts.len()];
            let mut comb = vec![0.0; p];
            let mut n2 = 0.0f64;
            let rhs_raw = if r < 20 {
                // Tight redundant positive combination (+2e-6 slack)
                for j in 0..p {
                    comb[j] = 0.5 * r0[j] + 0.35 * r1[j] + 0.15 * r2[j];
                    n2 += comb[j] * comb[j];
                }
                0.5 * b0 + 0.35 * b1 + 0.15 * b2 + 2.0e-6
            } else if r < 38 {
                // Near-cone boundary perturbation (tiny negative weight ~ -4e-4 right at d_one boundary)
                for j in 0..p {
                    comb[j] = 0.7 * r0[j] + 0.3 * r1[j] - 4.0e-4 * r2[j];
                    n2 += comb[j] * comb[j];
                }
                // Half slightly redundant, half slightly irredundant (must NOT be misclassified by d_one!)
                let delta = if r % 2 == 0 { 1.5e-5 } else { -2.5e-2 };
                0.7 * b0 + 0.3 * b1 + delta
            } else {
                // Near-collinear ill-conditioned pair (stresses large ||d_one||_2 error margin)
                for j in 0..p {
                    comb[j] = 0.9995 * r0[j] + 0.0005 * r1[j];
                    n2 += comb[j] * comb[j];
                }
                let delta = if r % 2 == 0 { 5.0e-6 } else { -8.0e-3 };
                0.9995 * b0 + 0.0005 * b1 + delta
            };
            let nrm = n2.sqrt();
            for v in comb.iter_mut() {
                *v /= nrm;
            }
            a.extend_from_slice(&comb);
            b.push(rhs_raw / nrm);
            kinds.push(RowKind::Inactive((100 + r) as u32));
        }

        let q = b.len();
        let center = vec![0.015; p];
        let res_fast = compute_minrep_ws(
            &mut ws, &a, &b, &kinds, q, p, &center, 0.15, false, None, None,
        );
        let res_ref = compute_minrep_f64(&a, &b, &kinds, q, p, &center, 0.15);

        let mut ids_fast: Vec<usize> = res_fast.facets.iter().map(|f| f.orig_row).collect();
        let mut ids_ref: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
        ids_fast.sort_unstable();
        ids_ref.sort_unstable();
        assert_eq!(
            ids_fast, ids_ref,
            "d_one + dense SoA facet set mismatch vs f64 oracle at p={p}"
        );
    }
}

#[test]
fn test_diff_early_exit_and_asym_kbox_zero_outside_matches_f64() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_recenter_batch_unit_ws, MinrepWorkspace};
    use crate::presolve::TightParamBox;

    let mut ws_fast = MinrepWorkspace::new();
    let mut ws_ref = MinrepWorkspace::new();
    let mut rng = 0xA57B_0C3E_9911_4201_u64;
    let next_u = |s: &mut u64| -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    // Case 0: origin strictly OUTSIDE k_box ([0.25, 0.95]^p -> zero_in_poly_box == false, sym_poly_box == false)
    // Case 1: asymmetric k_box containing origin ([-0.25, 0.95]^p -> zero_in_poly_box == true, sym_poly_box == false)
    // Case 2: symmetric k_box ([-0.85, 0.85]^p -> zero_in_poly_box == true, sym_poly_box == true)
    let cases = [
        (0.25f64, 0.95f64, 0.58f64, 0.08f64),
        (-0.25f64, 0.95f64, 0.28f64, 0.10f64),
        (-0.85f64, 0.85f64, 0.04f64, 0.12f64),
    ];

    for &(lo, hi, c_val, r_c) in &cases {
        for &p in &[4usize, 8, 12] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();

            // Domain box matching [lo, hi]^p (so k_box is 100% valid for the polytope)
            for d in 0..p {
                let mut rp = vec![0.0; p];
                rp[d] = 1.0;
                a.extend_from_slice(&rp);
                b.push(hi);
                kinds.push(RowKind::DomainBox(d as u16, 1));

                let mut rn = vec![0.0; p];
                rn[d] = -1.0;
                a.extend_from_slice(&rn);
                b.push(-lo);
                kinds.push(RowKind::DomainBox(d as u16, -1));
            }

            let center = vec![c_val; p];
            let rad_box = (hi - c_val).min(c_val - lo);
            let mut base_cuts: Vec<(Vec<f64>, f64)> = Vec::new();
            for c in 0..16usize {
                let mut row = vec![0.0; p];
                let mut n2 = 0.0f64;
                for v in row.iter_mut() {
                    let u = next_u(&mut rng);
                    *v = u;
                    n2 += u * u;
                }
                let nrm = n2.sqrt();
                let mut dot_c = 0.0f64;
                for j in 0..p {
                    row[j] /= nrm;
                    dot_c += row[j] * center[j];
                }
                let slack = (0.45 + 0.015 * (c as f64)) * rad_box;
                let rhs = dot_c + slack;
                base_cuts.push((row.clone(), rhs));
                a.extend_from_slice(&row);
                b.push(rhs);
                kinds.push(RowKind::Inactive(c as u32));
            }

            // Add tight redundant and near-redundant combinations around center (stressing diff early exit & skip_lu)
            for r in 0..16usize {
                let (ref r0, b0) = base_cuts[r];
                let (ref r1, b1) = base_cuts[(r + 5) % base_cuts.len()];
                let mut comb = vec![0.0; p];
                let mut n2 = 0.0f64;
                for j in 0..p {
                    comb[j] = 0.55 * r0[j] + 0.45 * r1[j];
                    n2 += comb[j] * comb[j];
                }
                let nrm = n2.sqrt();
                for v in comb.iter_mut() {
                    *v /= nrm;
                }
                let shift = if r % 2 == 0 {
                    1.0e-6
                } else {
                    -1.5e-2 * rad_box
                };
                let rhs = (0.55 * b0 + 0.45 * b1) / nrm + shift;
                a.extend_from_slice(&comb);
                b.push(rhs);
                kinds.push(RowKind::Inactive((100 + r) as u32));
            }

            let mut lb = [-1.0f64; 32];
            let mut ub = [1.0f64; 32];
            for d in 0..p {
                lb[d] = lo;
                ub[d] = hi;
            }
            let kb = TightParamBox {
                p,
                lb,
                ub,
                far_box: [false; 64],
                any_tight: true,
            };
            ws_fast.k_box = Some(kb);
            ws_ref.k_box = Some(kb);

            let q = b.len();
            let _ = compute_minrep_recenter_batch_unit_ws(
                &mut ws_fast,
                &a,
                &b,
                &kinds,
                q,
                p,
                &center,
                r_c,
                false,
                false,
                true,
                None,
                None,
                None,
                None,
            );
            let _ = compute_minrep_recenter_batch_unit_ws(
                &mut ws_ref,
                &a,
                &b,
                &kinds,
                q,
                p,
                &center,
                r_c,
                true,
                false,
                true,
                None,
                None,
                None,
                None,
            );

            let mut fast_rows: Vec<usize> = ws_fast.batch.orig_rows.clone();
            let mut ref_rows: Vec<usize> = ws_ref.batch.orig_rows.clone();
            fast_rows.sort_unstable();
            ref_rows.sort_unstable();
            assert_eq!(
                fast_rows, ref_rows,
                "diff early-exit / k_box [{lo}, {hi}] mismatch at p={p}"
            );
        }
    }
}

#[test]
fn test_early_farkas_cert_and_failure_resume_matches_f64() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_f64, compute_minrep_ws, MinrepWorkspace};

    let mut ws = MinrepWorkspace::new();
    let mut rng = 0xFA4C_A511_BEEF_7701_u64;
    let next_u = |s: &mut u64| -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    // p >= 9 activates EarlyFarkas fast-cert + failure-resume in maximize_cand_impl
    for &p in &[10usize, 14] {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        for d in 0..p {
            let mut rp = vec![0.0; p];
            rp[d] = 1.0;
            a.extend_from_slice(&rp);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, 1));

            let mut rn = vec![0.0; p];
            rn[d] = -1.0;
            a.extend_from_slice(&rn);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, -1));
        }

        // 28 true cuts forming a tight polytope inside [-1, 1]^p (also triggers pre-loop FBBT on dom box)
        let mut base_cuts: Vec<(Vec<f64>, f64)> = Vec::new();
        for c in 0..28usize {
            let mut row = vec![0.0; p];
            let mut n2 = 0.0f64;
            for v in row.iter_mut() {
                let u = next_u(&mut rng);
                *v = u;
                n2 += u * u;
            }
            let nrm = n2.sqrt();
            for v in row.iter_mut() {
                *v /= nrm;
            }
            let rhs = 0.45 + 0.005 * (c as f64);
            base_cuts.push((row.clone(), rhs));
            a.extend_from_slice(&row);
            b.push(rhs);
            kinds.push(RowKind::Inactive(c as u32));
        }

        // Mix of: (a) 24 multi-facet redundant combinations (EarlyFarkas fast wins)
        // and (b) 20 barely-irredundant cuts shaved just -5e-4..-2e-3 below a positive combo
        // (triggers EarlyFarkas screen -> f64 cert rejection -> seamless resume from current vtx!)
        for r in 0..44usize {
            let mut comb = vec![0.0; p];
            let mut rhs_sum = 0.0f64;
            let k_terms = 3 + (r % 3);
            for t in 0..k_terms {
                let (ref rt, bt) = base_cuts[(r * 5 + t * 7) % base_cuts.len()];
                let w = 1.0 / (k_terms as f64);
                for j in 0..p {
                    comb[j] += w * rt[j];
                }
                rhs_sum += w * bt;
            }
            let nrm = comb.iter().map(|&v| v * v).sum::<f64>().sqrt();
            for v in comb.iter_mut() {
                *v /= nrm;
            }
            let delta = if r < 24 {
                if r % 2 == 0 {
                    1.0e-5
                } else {
                    5.0e-4
                }
            } else {
                if r % 2 == 0 {
                    -5.0e-4
                } else {
                    -2.5e-3
                }
            };
            a.extend_from_slice(&comb);
            b.push(rhs_sum / nrm + delta);
            kinds.push(RowKind::Inactive((200 + r) as u32));
        }

        let q = b.len();
        let center = vec![0.01; p];
        let res_fast = compute_minrep_ws(
            &mut ws, &a, &b, &kinds, q, p, &center, 0.12, false, None, None,
        );
        let res_ref = compute_minrep_f64(&a, &b, &kinds, q, p, &center, 0.12);

        let mut ids_fast: Vec<usize> = res_fast.facets.iter().map(|f| f.orig_row).collect();
        let mut ids_ref: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
        ids_fast.sort_unstable();
        ids_ref.sort_unstable();
        assert_eq!(
            ids_fast, ids_ref,
            "EarlyFarkas cert & failure-resume facet mismatch at p={p}"
        );
        assert!(
            ws.fallback_lp64.is_none(),
            "EarlyFarkas test at p={p} must not defer to cold DualSimplexLp"
        );
    }
}

#[test]
fn test_nb_gt_4_incremental_slack_ratio_matches_f64() {
    use crate::kkt::RowKind;
    use crate::minrep::{compute_minrep_f64, compute_minrep_ws, MinrepWorkspace};

    let mut ws = MinrepWorkspace::new();
    let mut rng = 0x4B67_89AB_CDEF_0123_u64;
    let next_u = |s: &mut u64| -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    // Run largest p first, then smaller p on the SAME reused workspace to check kept_sl_buf / kept_ad_buf reuse!
    for &(p, n_true) in &[(20usize, 56usize), (14usize, 52usize), (10usize, 48usize)] {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        for d in 0..p {
            let mut rp = vec![0.0; p];
            rp[d] = 1.0;
            a.extend_from_slice(&rp);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, 1));

            let mut rn = vec![0.0; p];
            rn[d] = -1.0;
            a.extend_from_slice(&rn);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(d as u16, -1));
        }

        // n_true >= 48 unit-normal cuts all tangent to sphere radius 0.55 around origin:
        // Strictly convex sphere -> every single cut is strictly irredundant, guaranteeing n_kept >= 48 (nb >= 6 > 4)!
        let mut true_cuts: Vec<Vec<f64>> = Vec::with_capacity(n_true);
        for c in 0..n_true {
            let mut row = vec![0.0; p];
            let mut n2 = 0.0f64;
            for v in row.iter_mut() {
                let u = next_u(&mut rng);
                *v = u;
                n2 += u * u;
            }
            let nrm = n2.sqrt();
            for v in row.iter_mut() {
                *v /= nrm;
            }
            true_cuts.push(row.clone());
            a.extend_from_slice(&row);
            b.push(0.55);
            kinds.push(RowKind::Inactive(c as u32));
        }

        // Add 24 redundant cuts (12 obvious radius 0.62, 12 tight positive combinations at +2e-6)
        for r in 0..24usize {
            let mut comb = vec![0.0; p];
            let rhs = if r < 12 {
                let mut n2 = 0.0f64;
                for v in comb.iter_mut() {
                    let u = next_u(&mut rng);
                    *v = u;
                    n2 += u * u;
                }
                let nrm = n2.sqrt();
                for v in comb.iter_mut() {
                    *v /= nrm;
                }
                0.62
            } else {
                let r0 = &true_cuts[r % n_true];
                let r1 = &true_cuts[(r * 3 + 7) % n_true];
                let mut n2 = 0.0f64;
                for j in 0..p {
                    comb[j] = 0.6 * r0[j] + 0.4 * r1[j];
                    n2 += comb[j] * comb[j];
                }
                let nrm = n2.sqrt();
                for v in comb.iter_mut() {
                    *v /= nrm;
                }
                0.55 / nrm + 2.0e-6
            };
            a.extend_from_slice(&comb);
            b.push(rhs);
            kinds.push(RowKind::Inactive((300 + r) as u32));
        }

        let q = b.len();
        let center = vec![0.0; p];
        let res_fast = compute_minrep_ws(
            &mut ws, &a, &b, &kinds, q, p, &center, 0.2, false, None, None,
        );
        let res_ref = compute_minrep_f64(&a, &b, &kinds, q, p, &center, 0.2);

        let mut ids_fast: Vec<usize> = res_fast.facets.iter().map(|f| f.orig_row).collect();
        let mut ids_ref: Vec<usize> = res_ref.facets.iter().map(|f| f.orig_row).collect();
        ids_fast.sort_unstable();
        ids_ref.sort_unstable();
        assert!(
            ids_ref.len() >= n_true,
            "Expected >= {n_true} kept facets (nb >= 6) at p={p}, got {}",
            ids_ref.len()
        );
        assert_eq!(
            ids_fast,
            ids_ref,
            "nb > 4 incremental slack ratio facet mismatch at p={p} (n_kept={})",
            ids_ref.len()
        );
    }
}

#[test]
fn test_accumulate_u_law_avx2_parity_and_nan_pad() {
    use crate::kkt::{accumulate_tier1_u_law, accumulate_tier1_u_law_scalar};

    let mut s = 0x6B01_DEAD_BEEF_u64;
    let mut next_f = || -> f64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    for &p_eff in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 25] {
        for &k in &[0usize, 1, 5, 17, 70] {
            let n_red = 19usize;
            let m_ineq = k + 10;
            let a_u_unit: Vec<f64> = (0..m_ineq * n_red).map(|_| next_f()).collect();
            let active_ineq: Vec<usize> = (0..k).map(|r| (r * 3 + 1) % m_ineq).collect();
            let f_lt: Vec<f64> = (0..k * p_eff).map(|_| next_f()).collect();
            let g_lt: Vec<f64> = (0..k).map(|_| next_f()).collect();

            let (mut fu_av, mut gu_av) = (Vec::new(), Vec::new());
            let (mut fu_sc, mut gu_sc) = (Vec::new(), Vec::new());
            let (uf_av, up_av) = accumulate_tier1_u_law(
                &a_u_unit,
                &active_ineq,
                &f_lt,
                &g_lt,
                n_red,
                p_eff,
                &mut fu_av,
                &mut gu_av,
            );
            let (uf_sc, up_sc) = accumulate_tier1_u_law_scalar(
                &a_u_unit,
                &active_ineq,
                &f_lt,
                &g_lt,
                n_red,
                p_eff,
                &mut fu_sc,
                &mut gu_sc,
            );
            assert_eq!(fu_av.len(), fu_sc.len());
            assert_eq!(gu_av.len(), gu_sc.len());
            assert!(
                (uf_av - uf_sc).abs() <= 1e-12 * (1.0 + uf_sc),
                "uf mismatch p={p_eff} k={k}: av={uf_av} sc={uf_sc}"
            );
            assert!(
                (up_av - up_sc).abs() <= 1e-12 * (1.0 + up_sc),
                "upost mismatch p={p_eff} k={k}: av={up_av} sc={up_sc}"
            );
            for i in 0..fu_sc.len() {
                assert!(
                    (fu_av[i] - fu_sc[i]).abs() <= 1e-12 * (1.0 + fu_sc[i].abs()),
                    "f_u[{i}] mismatch p={p_eff} k={k}"
                );
            }
            for j in 0..gu_sc.len() {
                assert!(
                    (gu_av[j] - gu_sc[j]).abs() <= 1e-12 * (1.0 + gu_sc[j].abs()),
                    "g_u[{j}] mismatch p={p_eff} k={k}"
                );
            }
        }
    }

    // Critical NaN-pad safety test: `(-Inf) * 0.0` in pad lanes of `p_eff` not divisible by 4
    // must NEVER pollute `f_u_fro` with NaN when all active lanes are non-zero.
    for &p_eff in &[1usize, 2, 3, 5, 6, 7, 9, 10, 11] {
        let (n_red, k) = (5usize, 2usize);
        let mut a_u_unit = vec![0.5f64; 4 * n_red];
        a_u_unit[2] = f64::INFINITY;
        a_u_unit[n_red + 3] = f64::NEG_INFINITY;
        let active_ineq = [0usize, 1usize];
        let f_lt = vec![1.0f64; k * p_eff];
        let g_lt = vec![1.0f64; k];
        let (mut fu_av, mut gu_av) = (Vec::new(), Vec::new());
        let (mut fu_sc, mut gu_sc) = (Vec::new(), Vec::new());
        let (uf_av, up_av) = accumulate_tier1_u_law(
            &a_u_unit,
            &active_ineq,
            &f_lt,
            &g_lt,
            n_red,
            p_eff,
            &mut fu_av,
            &mut gu_av,
        );
        let (uf_sc, up_sc) = accumulate_tier1_u_law_scalar(
            &a_u_unit,
            &active_ineq,
            &f_lt,
            &g_lt,
            n_red,
            p_eff,
            &mut fu_sc,
            &mut gu_sc,
        );
        assert!(
            uf_av.is_infinite() && !uf_av.is_nan(),
            "pad-lane NaN leaked into f_u_fro at p={p_eff}: av={uf_av} sc={uf_sc}"
        );
        assert!(
            up_av.is_infinite() && !up_av.is_nan(),
            "pad-lane NaN leaked into upost at p={p_eff}: av={up_av} sc={up_sc}"
        );
        assert_eq!(uf_av.is_infinite(), uf_sc.is_infinite());
        assert_eq!(up_av.is_infinite(), up_sc.is_infinite());
        for i in 0..fu_sc.len() {
            assert_eq!(
                fu_av[i].is_nan(),
                fu_sc[i].is_nan(),
                "f_u[{i}] NaN mismatch p={p_eff}"
            );
        }
    }
}

#[test]
fn test_f32_soa_box_screen_parity_and_adversarial() {
    use crate::kkt::{append_tier1_inactive_rows_unit, ConstRowOutcome, KktWorkspace};
    use empqp_core::simd::ComponentwiseRowErr;

    // 1. Parity across `p in [5, 8, 10, 12, 13, 16]` with `m = 160` (exercising both 1-pass and
    //    2-pass Pass-B, Stage 1, Pass A, and comp/non-comp modes) vs exact `f64` (`f32_soa_valid=false`).
    for &p in &[5usize, 8, 10, 12, 13, 16] {
        let (n, m) = (p.min(10), 160usize);
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let mut f_th = vec![0.0; n * p];
        for i in 0..n {
            f_th[i * p + (i % p)] = -1.0;
        }
        let mut a = vec![0.0; m * n];
        let mut b = vec![0.0; m];
        let mut b_th = vec![0.0; m * p];
        for r in 0..m {
            let j0 = r % n;
            let j1 = (r + 1) % n;
            a[r * n + j0] = 1.0;
            a[r * n + j1] = if r % 3 == 0 { 0.4 } else { -0.2 };
            b[r] = if r < 24 {
                0.35 // tight / active zone (must keep)
            } else if r < 96 {
                2.5 // Pass B (exact a_l1) skip zone
            } else if r < 128 {
                12.0 // Pass A (dot_gu) skip zone
            } else {
                80.0 // Stage 1 (O(1)) skip zone
            };
            b_th[r * p + (r % p)] = 0.2;
        }
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            f_th,
            a,
            b,
            b_th,
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("norm");
        let ws = KktWorkspace::new(&prob);
        let pre = &*ws.pre;
        assert!(pre.f32_soa_valid);
        assert_eq!(pre.w_th_unit_l1_f32_hi.len(), pre.m_pad8);

        let mut pre_no_f32 = pre.clone();
        pre_no_f32.f32_soa_valid = false;
        let is_act = vec![false; m];
        let g_u: Vec<f64> = (0..n).map(|j| 0.05 * ((j as f64) - 1.5)).collect();
        let mut f_u = vec![0.0; n * p];
        for j in 0..n {
            f_u[j * p + (j % p)] = 0.7;
            f_u[j * p + ((j + 1) % p)] = -0.15;
        }
        let err_u_tot = vec![1e-12; n];
        let u_box_mag = vec![2.0; n];
        let comp_val = ComponentwiseRowErr {
            w_input_scale: &pre.w_input_scale,
            err_u_tot: &err_u_tot,
            u_box_mag: &u_box_mag,
            c_w: 1e-13,
            c_self: 1e-13,
            dense_u_err: 1e-13,
        };

        for &use_comp in &[false, true] {
            let c_opt = use_comp.then_some(comp_val);
            let (mut a1, mut b1, mut e1, mut g1, mut k1, mut id1) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let out1 = append_tier1_inactive_rows_unit(
                pre,
                &f_u,
                &g_u,
                &is_act,
                m,
                n,
                p,
                1e-12,
                5.0,
                c_opt,
                &mut a1,
                &mut b1,
                &mut e1,
                Some(&mut g1),
                &mut k1,
                &mut id1,
            );
            let (mut a2, mut b2, mut e2, mut g2, mut k2, mut id2) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let out2 = append_tier1_inactive_rows_unit(
                &pre_no_f32,
                &f_u,
                &g_u,
                &is_act,
                m,
                n,
                p,
                1e-12,
                5.0,
                c_opt,
                &mut a2,
                &mut b2,
                &mut e2,
                Some(&mut g2),
                &mut k2,
                &mut id2,
            );
            assert!(matches!(out1, ConstRowOutcome::Ok));
            assert!(matches!(out2, ConstRowOutcome::Ok));
            assert_eq!(
                k1, k2,
                "f32 SoA box screen kept-row mismatch vs f64 at p={p} comp={use_comp}"
            );
            assert!(
                k1.len() <= 28,
                "expected >130 skips at p={p}, kept {}",
                k1.len()
            );
        }

        // 2. Adversarial negative-b BoxInfeasible: f32 screen must NEVER skip or return BoxInfeasible
        //    itself; it must pass row 50 to f64 which returns `ConstRowOutcome::Infeasible(Some((50, _)))`.
        let mut pre_inf = pre.clone();
        pre_inf.w_const_unit[50] = -10.0;
        pre_inf.w_const_unit_f32[50] = -10.0;
        pre_inf.w_const_abs_f32_hi[50] = 10.0;
        let (mut a1, mut b1, mut e1, mut k1, mut id1) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let out_inf = append_tier1_inactive_rows_unit(
            &pre_inf, &f_u, &g_u, &is_act, m, n, p, 1e-12, 5.0, None, &mut a1, &mut b1, &mut e1,
            None, &mut k1, &mut id1,
        );
        assert!(
            matches!(out_inf, ConstRowOutcome::Infeasible(Some((50, bh))) if bh < -1.0),
            "p={p}: negative-b row must reach f64 BoxInfeasible, got {out_inf:?}"
        );

        // 3. Adversarial NaN / Inf in SoA row 140 (Stage-1/Pass-A zone): must fail closed (Ambiguous).
        for &bad_v in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut pre_bad = pre.clone();
            pre_bad.w_const_unit[140] = bad_v;
            pre_bad.w_const_unit_f32[140] = bad_v as f32;
            pre_bad.w_const_abs_f32_hi[140] = f32::INFINITY;
            let (mut a1, mut b1, mut e1, mut k1, mut id1) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let out_bad = append_tier1_inactive_rows_unit(
                &pre_bad, &f_u, &g_u, &is_act, m, n, p, 1e-12, 5.0, None, &mut a1, &mut b1,
                &mut e1, None, &mut k1, &mut id1,
            );
            assert!(
                matches!(out_bad, ConstRowOutcome::Ambiguous),
                "p={p} bad_v={bad_v}: must NOT skip corrupted row, got {out_bad:?}"
            );
        }
    }

    // 4. Adversarial subnormal underflow (`1e-40 * 1e35 = 1e-5`):
    //    `a_u[row 10, col 1] = 1e-40` underflows to 0 in `f32`, while `g_u[1] = 1e35` and `w_c = 1e-5`,
    //    so exact `b = w_c - a_u·g_u = 0` (NOT redundant!), whereas naive f32 gives `b = 1e-5 > box_tol`.
    //    Certified Higham subnormal term `(2n+6)*eta32*(1+g_u_ub)` MUST prevent skipping row 10!
    #[cfg(target_arch = "x86_64")]
    if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
        let (n, m, p) = (6usize, 128usize, 6usize);
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let mut a = vec![0.0; m * n];
        let mut b = vec![10.0; m];
        for r in 0..m {
            a[r * n + (r % n)] = 1.0;
        }
        a[10 * n] = 1.0;
        a[10 * n + 1] = 1e-40;
        b[10] = 1e-5;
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
        let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("norm");
        let ws = KktWorkspace::new(&prob);
        let pre = &*ws.pre;
        let mut g_u = vec![0.0f64; n];
        g_u[1] = 1e35;
        let f_u = vec![0.0f64; n * p];
        let is_act = vec![false; m];
        let mut kept_ids = Vec::new();
        let _ = unsafe {
            crate::kkt::screen_inactive_box_f32_soa_avx2(
                pre,
                &f_u,
                &g_u,
                &is_act,
                m,
                n,
                p,
                0.0,
                1e35 * 1.00001,
                1.0 + 1e-12,
                1e-13,
                1e35,
                (p as f64).sqrt(),
                1.0 + 2e-6,
                1e-9,
                1e-14,
                None,
                &mut kept_ids,
            )
        };
        assert!(
            kept_ids.contains(&10),
            "subnormal 1e-40 * 1e35 row 10 MUST NOT be falsely skipped by f32 box screen"
        );
        let _ = crate::kkt::RowKind::Inactive(10);
    }
}

#[test]
fn test_warm_page_steal_seal_evict_and_hint_recycle() {
    use crate::graph::{
        WarmPageWriter, WarmPayload, WARM_PAGE_CAP_NORMAL, WARM_PAGE_CAP_TIGHT, WARM_SLOT_BYTES,
    };
    use crate::kkt::{KktWorkspace, RowKind};
    use crate::minrep::{AnchorVec, EntryFacetHint};

    // 1. Exact struct layouts & memory-limit page cap gating (<32 MiB => 16, >=32 MiB/None => 256).
    assert_eq!(std::mem::size_of::<WarmPayload>(), 112);
    assert_eq!(WARM_SLOT_BYTES, 120);
    assert_eq!(
        WarmPageWriter::cap_for_mem_limit(Some(4 * 1024 * 1024)),
        WARM_PAGE_CAP_TIGHT
    );
    assert_eq!(
        WarmPageWriter::cap_for_mem_limit(Some(16 * 1024 * 1024)),
        WARM_PAGE_CAP_TIGHT
    );
    assert_eq!(
        WarmPageWriter::cap_for_mem_limit(Some(32 * 1024 * 1024)),
        WARM_PAGE_CAP_NORMAL
    );
    assert_eq!(
        WarmPageWriter::cap_for_mem_limit(None),
        WARM_PAGE_CAP_NORMAL
    );

    // 2. Cross-thread steal + writer exit partial seal + arbitrary drop order + evict_optional.
    let raw = make_raw(
        2,
        4,
        2,
        vec![2.0, 0.0, 0.0, 2.0],
        vec![0.0; 2],
        vec![-1.0, 0.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![1.0; 4],
        vec![0.0; 8],
        vec![-1.0; 2],
        vec![1.0; 2],
    );
    let prob = empqp_core::problem::NormalizedProblem::from_raw(&raw).expect("norm");
    let mut ws = KktWorkspace::new(&prob);
    ws.set_warm_page_cap_for_mem_limit(Some(16 * 1024 * 1024));
    assert_eq!(ws.cache.warm_page_writer.cap(), WARM_PAGE_CAP_TIGHT);
    assert_eq!(ws.cache.warm_page_writer.unissued_bytes(), 0);

    // Allocate 20 handles: 1 full 16-slot page (0-atomic full seal) + 4 slots on a partial page.
    let mut handles = Vec::new();
    for i in 0..20usize {
        let fh = if i % 2 == 0 {
            Some(ws.box_hint(EntryFacetHint {
                kind: RowKind::Dual(i as u32),
                anchor: AnchorVec::from_slice(&[i as f64, -(i as f64)]),
                exact_1bit_flip: true,
            }))
        } else {
            None
        };
        handles.push(ws.box_warm(&[i as f64, 0.5], 1.0 + i as f64, 0.5, fh, None, None, true));
    }
    assert_eq!(
        ws.cache.warm_page_writer.unissued_bytes(),
        crate::graph::WARM_PAGE_HEADER_BYTES + (WARM_PAGE_CAP_TIGHT as usize - 4) * WARM_SLOT_BYTES
    );

    // Hint recycling round-trip + evict_optional zeroes both recycled_hints and unissued slack.
    let first_fh = handles[0].first_hint.take().expect("even handle has hint");
    let unboxed = ws.unbox_hint(first_fh);
    assert_eq!(unboxed.kind, RowKind::Dual(0));
    assert_eq!(ws.cache.recycled_hints.len(), 1);
    ws.evict_optional_caches();
    assert_eq!(ws.cache.recycled_hints.len(), 0);
    assert_eq!(ws.cache.warm_page_writer.unissued_bytes(), 0);

    // Steal half the handles across 2 threads while mutating & dropping concurrently (tests AcqRel dealloc).
    let right = handles.split_off(10);
    let mut cloned = right[0].clone();
    cloned.radius = 42.0;
    assert_eq!(cloned.radius, 42.0);
    assert_ne!(right[0].radius, 42.0);
    let t1 = std::thread::spawn(move || {
        let mut sum = 0.0;
        for mut h in right.into_iter().rev() {
            sum += h.as_mut().radius;
        }
        sum
    });
    let mut local_sum = 0.0;
    for mut h in handles {
        local_sum += h.as_mut().radius;
    }
    let remote_sum = t1.join().expect("steal thread");
    assert!((local_sum + remote_sum - (0..20).map(|i| 1.0 + i as f64).sum::<f64>()).abs() < 1e-12);
    drop(cloned);

    // 3. Panic safety under catch_unwind: dropping a WarmHandle while unwinding must not double-free or leak.
    let mut w_panic = WarmPageWriter::new(4);
    let h_keep = w_panic.alloc(WarmPayload::from_parts(
        &[1.0; 2], 2.0, 0.0, None, None, None,
    ));
    let h_drop = w_panic.alloc(WarmPayload::from_parts(
        &[2.0; 2], 3.0, 0.0, None, None, None,
    ));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _move_in = h_drop;
        panic!("intentional unwind holding WarmHandle");
    }));
    assert!(res.is_err());
    drop(w_panic);
    assert_eq!(h_keep.radius, 2.0);
    drop(h_keep);

    // 4. 64B cache-line-isolated header, exact live-page byte tracking, and cold/fast page isolation.
    let tracker = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    ws.set_warm_page_cap_for_mem_limit(None);
    ws.attach_warm_page_tracker(Some(std::sync::Arc::clone(&tracker)));
    let fast_page_bytes =
        crate::graph::WARM_PAGE_HEADER_BYTES + (WARM_PAGE_CAP_NORMAL as usize) * WARM_SLOT_BYTES;
    let cold_page_bytes = crate::graph::WARM_PAGE_HEADER_BYTES
        + (crate::graph::WARM_PAGE_CAP_COLD as usize) * WARM_SLOT_BYTES;
    let mut fast_hs: Vec<_> = (0..10usize)
        .map(|i| ws.box_warm(&[i as f64, 0.0], 1.0, 1.0, None, None, None, true))
        .collect();
    let cold_h = ws.box_warm(&[99.0, 0.0], 1e-6, 1e-6, None, None, None, false);
    assert_eq!(
        tracker.load(std::sync::atomic::Ordering::Relaxed),
        fast_page_bytes + cold_page_bytes
    );
    ws.seal_warm_pages();
    // Dropping all fast handles releases the entire 30.7 KiB fast page immediately even while `cold_h` lives!
    fast_hs.clear();
    assert_eq!(
        tracker.load(std::sync::atomic::Ordering::Relaxed),
        cold_page_bytes
    );
    drop(cold_h);
    assert_eq!(tracker.load(std::sync::atomic::Ordering::Relaxed), 0);
    ws.attach_warm_page_tracker(None);
}

#[test]
fn test_extreme_max_time_secs_does_not_panic() {
    let raw = make_raw(
        1,
        2,
        1,
        vec![2.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![0.5, 0.5],
        vec![0.0, 0.0],
        vec![-2.0],
        vec![2.0],
    );
    let mut settings = SolveSettings::default();
    settings.limits.max_time_secs = Some(1e20);
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 3);

    // Streaming sink path must also avoid Duration::from_secs_f64 overflow.
    let mut count_sink = CountOnlySink::new();
    let (st, _, _) = solve_with_sink(&raw, &settings, &mut count_sink);
    assert_eq!(st, SolveStatus::Solved);
    assert_eq!(count_sink.n_regions, 3);
}

#[test]
fn test_zero_region_solution_has_consistent_empty_aux() {
    let raw = make_raw(
        1,
        2,
        1,
        vec![1.0],
        vec![0.0],
        vec![-1.0],
        vec![1.0, -1.0],
        vec![0.05, 0.05],
        vec![0.0, 0.0],
        vec![-1.0],
        vec![1.0],
    );
    let settings = SolveSettings {
        min_norm_radius: 1.0,
        output: empqp_core::types::OutputOptions {
            compute_primal_laws: true,
            compute_duals: true,
            compute_value_fn: true,
            output_map: Some(empqp_core::types::OutputMap {
                ny: 1,
                c: vec![1.0],
                d: vec![0.0],
            }),
        },
        ..SolveSettings::default()
    };
    let sol = solve_with_settings(&raw, &settings);
    assert_eq!(sol.status, SolveStatus::Solved);
    assert_eq!(sol.n_regions, 0);
    assert!(!sol.has_primal_laws());
    assert!(
        sol.aux.is_none(),
        "0-region solution must not carry contradictory aux payload flags"
    );

    // Invalid output_map must still be rejected even when 0 regions survive radius filtering.
    let mut bad_settings = settings;
    bad_settings.output.output_map = Some(empqp_core::types::OutputMap {
        ny: 1,
        c: vec![1.0, 2.0], // wrong length for n=1
        d: vec![0.0],
    });
    let bad_sol = solve_with_settings(&raw, &bad_settings);
    assert_eq!(bad_sol.status, SolveStatus::InvalidInput);
}
