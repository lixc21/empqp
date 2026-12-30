//! Top-level explicit mpQP and mpLP enumeration pipeline and public solver entry points.
//!
//! # Architectural Boundary
//! Coordinates end-to-end explicit enumeration from input validation through structural presolve,
//! normalization, symmetry detection, initial seed region discovery, single-threaded (`ExplorationCtx`)
//! and lazy multi-threaded (`run_exploration_mt`) active-set graph traversal, and post-solve auxiliary
//! data synthesis under strict memory and wall-clock resource limits.
//!
//! # Key Types
//! - Consumes [`MpqpRaw`], [`SolveSettings`], and [`RegionSink`]; produces [`ExplicitSolution`],
//!   [`SolveDiagnostics`], and [`PhaseStats`].
//!
//! # Core Functions & Data Flow
//! - [`solve_explicit`], [`solve_with_settings`], [`solve_with_settings_prof`], & [`solve_with_sink`]:
//!   Validate inputs, run [`solve_with_sink_inner`], and attach [`compute_explicit_aux_with_deadline`].
//! - [`solve_with_sink_inner`]: Dispatches unused-parameter reduction and independent block decomposition,
//!   normalizes the problem, runs Big-M redundancy elimination and symmetry group detection, finds an
//!   interior seed parameter (`find_feasible_seed_theta`), seeds the initial frontier (`seed_initial_frontier`),
//!   and runs 1T exploration with automatic lazy escalation to `mt::run_exploration_mt` when `threads >= 2`.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::linalg::neumaier_dot;
use empqp_core::lp::{
    solve_chebyshev_ball_lp_with_cert_deadline, ChebStatus, DualSimplexLp, LpStatus,
};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{
    ActiveSetKey, ExplicitSolution, MpqpRaw, MpqpRawView, ProblemClass, RegionFlags, RegionSink,
    RegionView, SolveDiagnostics, SolveSettings, SolveStatus,
};
use empqp_online::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use crate::aux_data::compute_explicit_aux_view_with_deadline;
use crate::graph::{ExplorationCtx, OnlineRef};
use crate::kkt::overflow_safe_l2;
use crate::presolve::{
    detect_independent_blocks_view, detect_primal_equilibration_view, detect_unused_params_view,
    equilibrate_equality_rows_view, presolve_bigm_box_fast, presolve_certified_bigm_with_deadline,
    presolve_dedup_identical_ineq_with_aliases, solve_block_decomposed, solve_primal_equilibrated,
    solve_unused_param_reduced,
};
use crate::prof::PhaseStats;
use crate::psd::extract_canonical_psd_keys_from_online;
use crate::ray_rescue::{compute_dual_scale_orig, extract_caratheodory_licq_keys};
use crate::sinks::FullExplicitSink;
use crate::symmetry::SymmetryGroup;

#[inline]
pub fn solve_explicit(raw: &MpqpRaw) -> ExplicitSolution {
    solve_explicit_view(raw.as_view())
}

#[inline]
pub fn solve_explicit_view(raw: MpqpRawView<'_>) -> ExplicitSolution {
    solve_with_settings_view(raw, &SolveSettings::default())
}

#[inline]
pub fn solve_with_settings(raw: &MpqpRaw, settings: &SolveSettings) -> ExplicitSolution {
    solve_with_settings_view(raw.as_view(), settings)
}

#[inline]
pub fn solve_with_settings_view(
    raw: MpqpRawView<'_>,
    settings: &SolveSettings,
) -> ExplicitSolution {
    solve_with_settings_prof_view(raw, settings).0
}

#[inline]
pub fn solve_with_settings_prof(
    raw: &MpqpRaw,
    settings: &SolveSettings,
) -> (ExplicitSolution, PhaseStats, f64) {
    solve_with_settings_prof_view(raw.as_view(), settings)
}

pub fn solve_with_settings_prof_view(
    raw: MpqpRawView<'_>,
    settings: &SolveSettings,
) -> (ExplicitSolution, PhaseStats, f64) {
    let t0 = Instant::now();
    if let Err(st) = validate_inputs(raw, settings) {
        return (
            make_terminal_solution(raw, st, ProblemClass::StrictConvexQp, settings, t0),
            PhaseStats::default(),
            0.0,
        );
    }

    let deadline = settings.limits.max_time_secs.and_then(|s| {
        Duration::try_from_secs_f64(s.max(0.0))
            .ok()
            .and_then(|d| t0.checked_add(d))
    });

    let mut sink = FullExplicitSink::new(
        raw.n,
        raw.m,
        raw.p,
        settings.output.compute_primal_laws,
        settings.limits.max_memory_bytes,
    );

    let (status, problem_class, theta_center, theta_scale, mut diag, scratch_bytes, pstats, prep_s) =
        solve_with_sink_inner(raw, settings, &mut sink, t0);
    let sink_bytes = sink.current_bytes();
    let mut sol = sink.into_solution(
        status.clone(),
        problem_class,
        settings.min_norm_radius,
        theta_center,
        theta_scale,
        None,
        diag.clone(),
    );

    if status == SolveStatus::Solved {
        let base_bytes = sink_bytes.saturating_add(scratch_bytes);
        match compute_explicit_aux_view_with_deadline(
            raw,
            &sol,
            &settings.output,
            base_bytes,
            settings.limits.max_memory_bytes,
            deadline,
        ) {
            Ok(aux) => sol.aux = aux,
            Err(err_st) => sol.status = err_st,
        }
    }

    diag.solve_time_secs = t0.elapsed().as_secs_f64();
    sol.diagnostics = diag;
    (sol, pstats, prep_s)
}

#[inline]
pub fn solve_with_sink<S: RegionSink>(
    raw: &MpqpRaw,
    settings: &SolveSettings,
    sink: &mut S,
) -> (SolveStatus, ProblemClass, SolveDiagnostics) {
    let (status, class, diag, _, _) = solve_with_dyn_sink_prof_view(raw.as_view(), settings, sink);
    (status, class, diag)
}

#[inline]
pub fn solve_with_sink_view<S: RegionSink>(
    raw: MpqpRawView<'_>,
    settings: &SolveSettings,
    sink: &mut S,
) -> (SolveStatus, ProblemClass, SolveDiagnostics) {
    let (status, class, diag, _, _) = solve_with_dyn_sink_prof_view(raw, settings, sink);
    (status, class, diag)
}

#[inline]
pub fn solve_with_sink_prof<S: RegionSink>(
    raw: &MpqpRaw,
    settings: &SolveSettings,
    sink: &mut S,
) -> (SolveStatus, ProblemClass, SolveDiagnostics, PhaseStats, f64) {
    solve_with_dyn_sink_prof_view(raw.as_view(), settings, sink)
}

#[inline]
pub fn solve_with_sink_prof_view<S: RegionSink>(
    raw: MpqpRawView<'_>,
    settings: &SolveSettings,
    sink: &mut S,
) -> (SolveStatus, ProblemClass, SolveDiagnostics, PhaseStats, f64) {
    solve_with_dyn_sink_prof_view(raw, settings, sink)
}

fn solve_with_dyn_sink_prof_view(
    raw: MpqpRawView<'_>,
    settings: &SolveSettings,
    sink: &mut dyn RegionSink,
) -> (SolveStatus, ProblemClass, SolveDiagnostics, PhaseStats, f64) {
    let t0 = Instant::now();
    if let Err(st) = validate_inputs(raw, settings) {
        let diag = SolveDiagnostics {
            solve_time_secs: t0.elapsed().as_secs_f64(),
            cpu_tier_used: CpuTier::active().to_string(),
            ..SolveDiagnostics::default()
        };
        return (
            st,
            ProblemClass::StrictConvexQp,
            diag,
            PhaseStats::default(),
            0.0,
        );
    }
    let (status, class, _, _, diag, _, pstats, prep_s) =
        solve_with_sink_inner(raw, settings, sink, t0);
    (status, class, diag, pstats, prep_s)
}

fn validate_inputs(raw: MpqpRawView<'_>, settings: &SolveSettings) -> Result<(), SolveStatus> {
    settings.validate()?;
    raw.validate_structure()
        .map_err(|_| SolveStatus::InvalidInput)?;
    if let Some(ref om) = settings.output.output_map {
        om.validate(raw.n).map_err(|_| SolveStatus::InvalidInput)?;
    }
    let needs_primal = settings.output.compute_duals
        || settings.output.compute_value_fn
        || settings.output.output_map.is_some();
    if needs_primal && !settings.output.compute_primal_laws {
        return Err(SolveStatus::InvalidInput);
    }
    Ok(())
}

type InnerSolveResult = (
    SolveStatus,
    ProblemClass,
    Vec<f64>,
    Vec<f64>,
    SolveDiagnostics,
    usize,
    PhaseStats,
    f64,
);

pub(crate) fn solve_with_sink_inner(
    raw: MpqpRawView<'_>,
    settings: &SolveSettings,
    sink: &mut dyn RegionSink,
    t0: Instant,
) -> InnerSolveResult {
    let deadline = settings.limits.max_time_secs.and_then(|s| {
        Duration::try_from_secs_f64(s.max(0.0))
            .ok()
            .and_then(|d| t0.checked_add(d))
    });

    // Exact power-of-2 row equilibration for extreme-scaled equality constraints (`raw.eq`)
    // so downstream dependent-equality consistency checks are scale-invariant (e.g. `1e-12` or `1e+12`).
    let eq_scaled_raw = equilibrate_equality_rows_view(raw);
    let raw = match eq_scaled_raw.as_ref() {
        Some(r) => r.as_view(),
        None => raw,
    };

    if let Some(used_cols) = detect_unused_params_view(raw) {
        return solve_unused_param_reduced(raw, &used_cols, settings, sink, t0);
    }

    let no_aux = settings.output.output_map.is_none()
        && !settings.output.compute_value_fn
        && !settings.output.compute_duals;
    if no_aux {
        if let Some(blocks) = detect_independent_blocks_view(raw) {
            return solve_block_decomposed(raw, &blocks, settings, sink, t0);
        }
    }

    if let Some(primal_shifts) = detect_primal_equilibration_view(raw) {
        return solve_primal_equilibrated(raw, &primal_shifts, settings, sink, t0);
    }

    let tier_name = CpuTier::active().to_string();
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        let diag = SolveDiagnostics {
            solve_time_secs: t0.elapsed().as_secs_f64(),
            cpu_tier_used: tier_name,
            ..SolveDiagnostics::default()
        };
        return (
            SolveStatus::TimeLimitReached,
            ProblemClass::StrictConvexQp,
            vec![0.0; raw.p],
            vec![0.0; raw.p],
            diag,
            0,
            PhaseStats::default(),
            t0.elapsed().as_secs_f64(),
        );
    }

    let mut prob = match NormalizedProblem::from_view_unchecked(raw) {
        Ok(p) => p,
        Err(_) => {
            let diag = SolveDiagnostics {
                solve_time_secs: t0.elapsed().as_secs_f64(),
                cpu_tier_used: tier_name,
                ..SolveDiagnostics::default()
            };
            return (
                SolveStatus::InvalidInput,
                ProblemClass::StrictConvexQp,
                vec![0.0; raw.p],
                vec![0.0; raw.p],
                diag,
                0,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
    };

    let class = prob.class;
    let th_c = prob.theta_center.clone();
    let th_s = prob.theta_scale.clone();

    let finish_early = |status: SolveStatus,
                        diag_opt: Option<SolveDiagnostics>,
                        pstats: PhaseStats,
                        prep_s: f64|
     -> InnerSolveResult {
        let mut diag = diag_opt.unwrap_or_default();
        diag.solve_time_secs = t0.elapsed().as_secs_f64();
        diag.cpu_tier_used = tier_name.clone();
        (
            status,
            class,
            th_c.clone(),
            th_s.clone(),
            diag,
            0,
            pstats,
            prep_s,
        )
    };

    match class {
        ProblemClass::EmptyParameterDomain => {
            return finish_early(
                SolveStatus::EmptyParameterDomain,
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        ProblemClass::NonConvex => {
            return finish_early(
                SolveStatus::NonConvex,
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        ProblemClass::Infeasible => {
            return finish_early(
                SolveStatus::Infeasible,
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        ProblemClass::Unbounded => {
            return finish_early(
                SolveStatus::Unbounded,
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        ProblemClass::StrictConvexQp
        | ProblemClass::PositiveSemidefiniteQp
        | ProblemClass::LinearProgram => {}
    }

    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return finish_early(
            SolveStatus::TimeLimitReached,
            None,
            PhaseStats::default(),
            t0.elapsed().as_secs_f64(),
        );
    }

    let (_, dedup_aliases) = presolve_dedup_identical_ineq_with_aliases(&mut prob);

    if prob.p_eff == 0 {
        let online = match OnlineSolver::from_normalized(&prob) {
            Ok(s) => s,
            Err(_) => {
                return finish_early(
                    SolveStatus::InvalidInput,
                    None,
                    PhaseStats::default(),
                    t0.elapsed().as_secs_f64(),
                )
            }
        };
        let prep_s = t0.elapsed().as_secs_f64();
        return solve_fixed_parameter_only(
            &prob, &online, settings, sink, t0, deadline, tier_name, prep_s,
        );
    }

    // Step 1: Parameter domain `K_norm` Chebyshev center (`0` LP when `prob.k_th_norm == 0`!).
    let k_center = if prob.k_th_norm == 0 {
        vec![0.0f64; prob.p_eff]
    } else {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return finish_early(
                SolveStatus::TimeLimitReached,
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        let k_cheb = solve_chebyshev_ball_lp_with_cert_deadline(
            &prob.a_th_norm,
            &prob.b_th_norm,
            None,
            prob.k_th_norm,
            prob.p_eff,
            true,
            None,
            None,
            deadline,
        );
        if k_cheb.status == ChebStatus::Infeasible || k_cheb.r_upper_64 < 0.0 {
            return finish_early(
                SolveStatus::EmptyParameterDomain,
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        if k_cheb.status != ChebStatus::Optimal {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return finish_early(
                    SolveStatus::TimeLimitReached,
                    None,
                    PhaseStats::default(),
                    t0.elapsed().as_secs_f64(),
                );
            }
            return finish_early(
                SolveStatus::NumericalError {
                    reason: "parameter domain Chebyshev LP failed".to_string(),
                },
                None,
                PhaseStats::default(),
                t0.elapsed().as_secs_f64(),
            );
        }
        k_cheb.center.into_vec()
    };

    // Four-layer certified Big-M presolve: Layer-0 0-LP FBBT + Layers 1-3 (scale-invariant gated internally).
    let mut bigm_dropped = presolve_bigm_box_fast(&mut prob);
    if prob.m_ineq >= 2 && prob.n_red >= 1 {
        bigm_dropped += presolve_certified_bigm_with_deadline(&mut prob, deadline);
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return finish_early(
            SolveStatus::TimeLimitReached,
            None,
            PhaseStats::default(),
            t0.elapsed().as_secs_f64(),
        );
    }

    let sym_group = SymmetryGroup::detect(&prob);
    let sym_order = sym_group.as_ref().map_or(1, SymmetryGroup::order);

    // Lazy `OnceLock<OnlineSolver>`: NOT constructed unless unconstrained `theta = 0` seed misses or `ray_rescue` fires!
    let online_cell: OnceLock<Result<OnlineSolver, String>> = OnceLock::new();
    let r_cut = settings.min_norm_radius;

    // Density-adaptive cooperative coarse-leaf domain decomposition:
    // - Explicit `--decomp-budget > 0`: run domain decomposition on any `RegionSink` (except
    //   non-`Z_2` higher-order symmetry groups, which safely fall back to monolithic).
    // - Auto (`--decomp-budget == 0`): active when `--max-mem > 0 && (sink.is_count_only() || sink.is_lipschitz_only())`;
    //   unbounded streaming sinks and materializing sinks run zero-overhead monolithic `1T -> MT`.
    let z2_flip_dim = sym_group
        .as_ref()
        .and_then(crate::domain_decomp::find_z2_axis_flip_dim);
    let decomp_sym_ok = sym_group.is_none() || z2_flip_dim.is_some();
    let use_decomp = decomp_sym_ok
        && (settings.decomp_budget > 0
            || (settings.limits.max_memory_bytes.is_some_and(|m| m > 0)
                && (sink.is_count_only() || sink.is_lipschitz_only())));
    if use_decomp {
        let prep_s = t0.elapsed().as_secs_f64();
        let fast_globally_feas = prob.class == ProblemClass::StrictConvexQp
            && prob.b_th_norm.iter().all(|&b| b >= 0.0)
            && prob
                .w_const
                .as_deref()
                .is_some_and(|wc| wc.iter().all(|&w| w >= 0.0));
        let online_ref = OnlineRef::Lazy {
            prob: &prob,
            cell: &online_cell,
        };
        if !fast_globally_feas {
            let online = match online_ref.get() {
                Ok(s) => s,
                Err(st) => return finish_early(st, None, PhaseStats::default(), prep_s),
            };
            let mut seed_ws = OnlineWorkspace::default();
            seed_ws.set_deadline(deadline);
            match find_feasible_seed_theta(&prob, online, &k_center, &mut seed_ws, deadline) {
                Ok(Some(_)) => {}
                Ok(None) => {
                    return finish_early(
                        SolveStatus::Infeasible,
                        None,
                        PhaseStats::default(),
                        prep_s,
                    );
                }
                Err(st) => return finish_early(st, None, PhaseStats::default(), prep_s),
            }
        }
        if settings.limits.max_regions == Some(0) {
            return finish_early(
                SolveStatus::RegionLimitReached,
                None,
                PhaseStats::default(),
                prep_s,
            );
        }
        let leaf_budget = if settings.decomp_budget > 0 {
            settings.decomp_budget
        } else {
            crate::domain_decomp::compute_auto_decomp_budget(
                prob.m_ineq,
                settings.limits.max_memory_bytes,
            )
        };
        let root_budget = leaf_budget;
        let z2_pair = sym_group.as_ref().zip(z2_flip_dim);
        let (run_res, mut diag, mut pstats, scratch_bytes) =
            crate::domain_decomp::run_domain_decomp(
                &prob,
                online_ref,
                z2_pair,
                &dedup_aliases,
                r_cut,
                settings.strict_radius_cut,
                settings.output.compute_primal_laws,
                &settings.limits,
                deadline,
                settings.threads,
                root_budget,
                leaf_budget,
                sink,
            );
        let final_status = match run_res {
            Ok(()) => SolveStatus::Solved,
            Err(st) => st,
        };
        pstats.presolve.sym_order = sym_order;
        pstats.presolve.bigm_dropped = bigm_dropped;
        diag.solve_time_secs = t0.elapsed().as_secs_f64();
        diag.cpu_tier_used = tier_name;
        return (
            final_status,
            class,
            th_c,
            th_s,
            diag,
            scratch_bytes,
            pstats,
            prep_s,
        );
    }

    let mut ctx = ExplorationCtx::new_lazy_with_aliases(
        &prob,
        &online_cell,
        r_cut,
        settings.output.compute_primal_laws,
        &settings.limits,
        t0,
        0,
        sym_group.as_ref(),
        &dedup_aliases,
    );
    ctx.kkt_ws.set_strict_radius_cut(settings.strict_radius_cut);
    ctx.kkt_ws.cheb_scratch.set_deadline(ctx.deadline);
    let prep_s = t0.elapsed().as_secs_f64();

    // 20ns Unconstrained `theta = 0` Seed Fast-Path: when `StrictConvexQp` has `0 in K_norm` and
    // `u_red = 0` satisfies `w_const >= 0`, `ActiveSetKey::empty` is optimal at `0` without `OnlineSolver`!
    let mut fast_seeded = false;
    if prob.class == ProblemClass::StrictConvexQp
        && prob.b_th_norm.iter().all(|&b| b >= 0.0)
        && prob
            .w_const
            .as_deref()
            .is_some_and(|wc| wc.iter().all(|&w| w >= 0.0))
    {
        match ctx.classify_seed_key(ActiveSetKey::empty(prob.m_ineq)) {
            Ok(st) if st.is_expandable() => fast_seeded = true,
            Ok(_) => {}
            Err(err_st) => {
                ctx.diag.n_ambiguous_radius_thin += ctx.kkt_ws.n_ambiguous_radius_thin;
                let pstats = ctx.prof.stats();
                return finish_early(err_st, Some(ctx.diag), pstats, prep_s);
            }
        }
    }

    if !fast_seeded {
        let online_ref = ctx.online;
        let online = match online_ref.get() {
            Ok(s) => s,
            Err(st) => return finish_early(st, None, PhaseStats::default(), prep_s),
        };
        let seed_theta_norm = match find_feasible_seed_theta(
            &prob,
            online,
            &k_center,
            &mut ctx.online_ws,
            deadline,
        ) {
            Ok(Some(th)) => th,
            Ok(None) => {
                return finish_early(SolveStatus::Infeasible, None, PhaseStats::default(), prep_s)
            }
            Err(st) => return finish_early(st, None, PhaseStats::default(), prep_s),
        };
        if let Err(st) = seed_initial_frontier(&mut ctx, online_ref, &seed_theta_norm) {
            ctx.diag.n_lp_calls += ctx.kkt_ws.cheb_scratch.n_lp_calls;
            ctx.diag.n_ambiguous_radius_thin += ctx.kkt_ws.n_ambiguous_radius_thin;
            let pstats = ctx.prof.stats();
            return finish_early(st, Some(ctx.diag), pstats, prep_s);
        }
    }

    const SERIAL_WARMUP_POPS: usize = 24;
    let use_mt = settings.threads > 1;
    let max_pops = if use_mt {
        Some(SERIAL_WARMUP_POPS)
    } else {
        None
    };
    let min_frontier = if use_mt {
        settings.threads.clamp(8, 32)
    } else {
        usize::MAX
    };

    let per_worker_kkt = ctx.kkt_ws.memory_bytes();
    let shared_precomp_kkt = ctx.kkt_ws.shared_precomp_bytes();
    let t_solve = ctx.prof.start_solve();
    let escalate_res = ctx.run_exploration_until(sink, max_pops, min_frontier);
    ctx.prof.stop_solve(t_solve);

    let (run_res, mut diag, mut pstats, scratch_bytes) = match escalate_res {
        Ok(true) => {
            let (res, diag_mt, pstats_mt, visited_bytes) =
                crate::mt::run_exploration_mt(ctx, settings.threads, sink);
            let scratch = shared_precomp_kkt
                .saturating_add(per_worker_kkt.saturating_mul(settings.threads))
                .saturating_add(visited_bytes);
            (res, diag_mt, pstats_mt, scratch)
        }
        Ok(false) => {
            ctx.diag.n_lp_calls += ctx.kkt_ws.cheb_scratch.n_lp_calls;
            ctx.diag.n_ambiguous_radius_thin += ctx.kkt_ws.n_ambiguous_radius_thin;
            let scratch = ctx.scratch_memory_bytes();
            (Ok(()), ctx.diag, ctx.prof.stats(), scratch)
        }
        Err(st) => {
            ctx.diag.n_lp_calls += ctx.kkt_ws.cheb_scratch.n_lp_calls;
            ctx.diag.n_ambiguous_radius_thin += ctx.kkt_ws.n_ambiguous_radius_thin;
            let scratch = ctx.scratch_memory_bytes();
            (Err(st), ctx.diag, ctx.prof.stats(), scratch)
        }
    };

    let final_status = match run_res {
        Ok(()) => SolveStatus::Solved,
        Err(st) => st,
    };
    pstats.presolve.sym_order = sym_order;
    pstats.presolve.bigm_dropped = bigm_dropped;
    diag.solve_time_secs = t0.elapsed().as_secs_f64();
    diag.cpu_tier_used = tier_name;

    (
        final_status,
        class,
        th_c,
        th_s,
        diag,
        scratch_bytes,
        pstats,
        prep_s,
    )
}

pub(crate) fn find_feasible_seed_theta(
    prob: &NormalizedProblem<'_>,
    online: &OnlineSolver,
    k_center: &[f64],
    online_ws: &mut OnlineWorkspace,
    deadline: Option<Instant>,
) -> Result<Option<Vec<f64>>, SolveStatus> {
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }
    online_ws.set_deadline(deadline);

    let mut theta_orig = vec![0.0f64; prob.p_orig];
    prob.theta_norm_to_orig(k_center, &mut theta_orig);
    let sol = online.solve_at_into(&theta_orig, online_ws);
    match sol.status {
        OnlineStatus::Optimal => return Ok(Some(k_center.to_vec())),
        OnlineStatus::Unbounded => return Err(SolveStatus::Unbounded),
        OnlineStatus::NonConvex => return Err(SolveStatus::NonConvex),
        OnlineStatus::NumericalError => {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            return Ok(Some(k_center.to_vec()));
        }
        OnlineStatus::Infeasible => {}
    }

    match solve_joint_feasibility_cheb_ball_adaptive(prob, deadline) {
        Some((LpStatus::Optimal, theta_opt, r_opt)) => {
            if !r_opt.is_finite() || r_opt < -1e-9 {
                return Ok(None);
            }
            prob.theta_norm_to_orig(&theta_opt, &mut theta_orig);
            let sol2 = online.solve_at_into(&theta_orig, online_ws);
            match sol2.status {
                OnlineStatus::Optimal => Ok(Some(theta_opt)),
                OnlineStatus::Unbounded => Err(SolveStatus::Unbounded),
                OnlineStatus::NonConvex => Err(SolveStatus::NonConvex),
                OnlineStatus::NumericalError => {
                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                        Err(SolveStatus::TimeLimitReached)
                    } else {
                        Ok(Some(theta_opt))
                    }
                }
                OnlineStatus::Infeasible => {
                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                        Err(SolveStatus::TimeLimitReached)
                    } else {
                        Ok(None)
                    }
                }
            }
        }
        Some((LpStatus::Infeasible, _, _)) => Ok(None),
        None
        | Some((LpStatus::NumericalError | LpStatus::IterationLimit | LpStatus::Unbounded, _, _)) => {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                Err(SolveStatus::TimeLimitReached)
            } else {
                Err(SolveStatus::NumericalError {
                    reason: "joint feasibility Chebyshev LP could not certify feasibility or global infeasibility"
                        .to_string(),
                })
            }
        }
    }
}

/// Exact unbiased binary exponent `floor(log2(|x|))` for any nonzero finite `f64` (including subnormals).
#[inline]
fn f64_bin_exp(x: f64) -> Option<i32> {
    if x == 0.0 || !x.is_finite() {
        return None;
    }
    let ax = x.abs();
    let (y, bias) = if ax < f64::MIN_POSITIVE {
        (ax * f64::from_bits((1023u64 + 64) << 52), 64i32)
    } else {
        (ax, 0i32)
    };
    let exp_bits = ((y.to_bits() >> 52) & 0x7ff) as i32;
    Some(exp_bits - 1023 - bias)
}

/// Exact power-of-two scaling `x * 2^shift` applied in bounded chunks so large positive/negative
/// shifts never overflow or underflow intermediate powers of two.
#[inline]
fn scale_f64_pow2(mut x: f64, mut shift: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || shift == 0 {
        return x;
    }
    while shift > 1000 {
        x *= f64::from_bits(((1023 + 1000) as u64) << 52);
        shift -= 1000;
    }
    while shift < -1000 {
        x *= f64::from_bits(((1023 - 1000) as u64) << 52);
        shift += 1000;
    }
    x * f64::from_bits(((1023 + shift) as u64) << 52)
}

/// Exact power-of-two exponent `e_z >= 0` for `z_red = 2^{e_z} * z_tilde`: stays `0` for boxes
/// `<= 1e12` (preserving full precision on oblique thin strips in `theta`), and rescales larger
/// boxes so `|z_tilde| <= 1e8` stays well-conditioned.
#[inline]
pub(crate) fn pow2_z_exp_for_box(z_box: f64) -> i32 {
    if !z_box.is_finite() || z_box <= 1e12 {
        return 0;
    }
    let target = (z_box / 1e8).max(1.0);
    let exp_bits = ((target.to_bits() >> 52) & 0x7ff) as i32;
    (exp_bits - 1023 + 1).clamp(0, 340)
}

/// Append exponent-domain row-equilibrated inequality constraints
/// `(a_i * 2^{z_exp}) . z_tilde - b_th_i . theta_norm <= b_ineq[i]` into `(lp_a, lp_b)`.
/// Every row's maximum binary exponent spans `a_j * 2^{z_exp}`, `b_th_t`, AND `b_ineq[i]`,
/// preventing any intermediate overflow or underflow across extreme coefficient/RHS ratios.
/// Returns `false` if any input or scaled entry is non-finite.
pub(crate) fn push_scaled_joint_ineq_rows(
    prob: &NormalizedProblem<'_>,
    z_exp: i32,
    append_r_col: bool,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
) -> bool {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    for i in 0..prob.m_ineq {
        let a_row = &prob.a_ineq[i * n_red..(i + 1) * n_red];
        let bth_row = &prob.b_th_ineq[i * p_eff..(i + 1) * p_eff];
        let b_i = prob.b_ineq[i];
        if !b_i.is_finite() {
            return false;
        }
        let mut e_max: Option<i32> = f64_bin_exp(b_i);
        let mut is_zero_a = true;
        for &v in a_row {
            if !v.is_finite() {
                return false;
            }
            if v != 0.0 {
                is_zero_a = false;
            }
            if let Some(ev) = f64_bin_exp(v) {
                let eff = ev.saturating_add(z_exp);
                e_max = Some(e_max.map_or(eff, |m| m.max(eff)));
            }
        }
        for &v in bth_row {
            if !v.is_finite() {
                return false;
            }
            if let Some(ev) = f64_bin_exp(v) {
                e_max = Some(e_max.map_or(ev, |m| m.max(ev)));
            }
        }
        let row_shift = -e_max.unwrap_or(0);
        let row_start = lp_a.len();
        let mut row_ok = true;
        for &v in a_row {
            let sv = scale_f64_pow2(v, z_exp.saturating_add(row_shift));
            if !sv.is_finite() {
                row_ok = false;
            }
            lp_a.push(sv);
        }
        for &v in bth_row {
            let sv = scale_f64_pow2(-v, row_shift);
            if !sv.is_finite() {
                row_ok = false;
            }
            lp_a.push(sv);
        }
        if append_r_col {
            // Pure parameter-cutting rows (`a_i == 0`) do not depend on `z`, so the inscribed
            // ball `B_2(theta, r)` must satisfy `(-b_th_i) . theta + ||b_th_i||_2 * r <= b_i`.
            let r_coeff = if is_zero_a {
                overflow_safe_l2(&lp_a[row_start + n_red..row_start + n_red + p_eff])
            } else {
                0.0
            };
            if !r_coeff.is_finite() {
                row_ok = false;
            }
            lp_a.push(r_coeff);
        }
        let sb = scale_f64_pow2(b_i, row_shift);
        if !row_ok || !sb.is_finite() {
            lp_a.truncate(row_start);
            return false;
        }
        lp_b.push(sb);
    }
    true
}

/// Estimate natural `z_red` coordinate magnitude from row ratios `(|b_i| + ||b_th_i||_1) / ||a_i||_inf`.
pub(crate) fn estimate_primal_scale_hint(prob: &NormalizedProblem<'_>) -> f64 {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let mut z_est = 1.0f64;
    if n_red == 0 {
        return z_est;
    }
    for i in 0..prob.m_ineq {
        let a_max = prob.a_ineq[i * n_red..(i + 1) * n_red]
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if a_max > 0.0 && a_max.is_finite() {
            let mut rhs_mag = prob.b_ineq[i].abs();
            for t in 0..p_eff {
                rhs_mag += prob.b_th_ineq[i * p_eff + t].abs();
            }
            let ratio = rhs_mag / a_max;
            if ratio.is_finite() && ratio > z_est {
                z_est = ratio;
            }
        }
    }
    z_est
}

/// Adaptive-scale joint feasibility Chebyshev ball LP over `(z_red, theta_norm, r)`:
/// starts at moderate `z_box` and escalates with exact power-of-two variable and row scaling
/// whenever an infeasibility certificate relies on the artificial `|z_red| <= z_box` bounds,
/// stopping immediately on a box-free Farkas certificate of global infeasibility.
pub(crate) fn solve_joint_feasibility_cheb_ball_adaptive(
    prob: &NormalizedProblem<'_>,
    deadline: Option<Instant>,
) -> Option<(LpStatus, Vec<f64>, f64)> {
    const MAX_Z_BOX: f64 = 1e100;
    let z_est = estimate_primal_scale_hint(prob);
    let mut ladder = vec![1e6_f64, 1e12_f64];
    let hint_box = (z_est * 1e3).min(MAX_Z_BOX);
    if hint_box > 1e12 {
        ladder.push(hint_box);
    }

    let mut last_status = None;
    let mut idx = 0usize;
    while idx < ladder.len() {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Some((LpStatus::IterationLimit, Vec::new(), 0.0));
        }
        let z_box = ladder[idx];
        let (st, th, rad, box_active) =
            solve_joint_feasibility_cheb_ball_scaled(prob, z_box, deadline)?;
        match st {
            LpStatus::Optimal => return Some((LpStatus::Optimal, th, rad)),
            LpStatus::Infeasible => {
                if !box_active {
                    return Some((LpStatus::Infeasible, Vec::new(), 0.0));
                }
                last_status = Some(LpStatus::NumericalError);
                if idx + 1 == ladder.len() && z_box < MAX_Z_BOX {
                    let next_box = (z_box * 1e6).min(MAX_Z_BOX);
                    if next_box > z_box {
                        ladder.push(next_box);
                    }
                }
            }
            LpStatus::IterationLimit if deadline.is_some_and(|dl| Instant::now() >= dl) => {
                return Some((LpStatus::IterationLimit, Vec::new(), 0.0));
            }
            other => {
                last_status = Some(other);
            }
        }
        idx += 1;
    }
    last_status.map(|st| (st, Vec::new(), 0.0))
}

fn solve_joint_feasibility_cheb_ball_scaled(
    prob: &NormalizedProblem<'_>,
    z_box: f64,
    deadline: Option<Instant>,
) -> Option<(LpStatus, Vec<f64>, f64, bool)> {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let d = n_red + p_eff + 1;
    let r_col = n_red + p_eff;
    let mut c = vec![0.0f64; d];
    c[r_col] = -1.0;

    let z_exp = pow2_z_exp_for_box(z_box);
    let z_scale = f64::from_bits(((1023 + z_exp) as u64) << 52);
    let box_scaled = z_box / z_scale;

    let n_rows = prob.m_ineq + prob.k_th_norm + 2 * p_eff + 2 * n_red + 2;
    let (mut lp_a, mut lp_b) = (Vec::with_capacity(n_rows * d), Vec::with_capacity(n_rows));

    if !push_scaled_joint_ineq_rows(prob, z_exp, true, &mut lp_a, &mut lp_b) {
        return None;
    }
    for c_idx in 0..prob.k_th_norm {
        let row = &prob.a_th_norm[c_idx * p_eff..(c_idx + 1) * p_eff];
        lp_a.resize(lp_a.len() + n_red, 0.0);
        lp_a.extend_from_slice(row);
        lp_a.push(1.0);
        lp_b.push(prob.b_th_norm[c_idx]);
    }
    for t in 0..p_eff {
        for sgn in [1.0f64, -1.0f64] {
            for col in 0..d {
                lp_a.push(if col == n_red + t {
                    sgn
                } else if col == r_col {
                    1.0
                } else {
                    0.0
                });
            }
            lp_b.push(1.0);
        }
    }
    let box_row_start = lp_b.len();
    for j in 0..n_red {
        for sgn in [1.0f64, -1.0f64] {
            for col in 0..d {
                lp_a.push(if col == j { sgn } else { 0.0 });
            }
            lp_b.push(box_scaled);
        }
    }
    let box_row_end = lp_b.len();
    for col in 0..d {
        lp_a.push(if col == r_col { 1.0 } else { 0.0 });
    }
    lp_b.push(2.0);
    // Enforce `r >= 0` (`-r <= 0`) so `theta_norm` is strictly restricted to `K_norm` and
    // any mpQP that is infeasible across `K_norm` certifies `LpStatus::Infeasible` instead
    // of escaping outside `[-1, 1]^{p_eff}` with a negative radius `r < 0`.
    for col in 0..d {
        lp_a.push(if col == r_col { -1.0 } else { 0.0 });
    }
    lp_b.push(0.0);

    let mut lp = DualSimplexLp::new(d, &c, &lp_a, &lp_b);
    lp.set_deadline(deadline);
    let cert = lp.solve();
    if cert.status == LpStatus::Optimal {
        Some((
            LpStatus::Optimal,
            cert.x[n_red..n_red + p_eff].to_vec(),
            cert.x[r_col],
            false,
        ))
    } else {
        let box_active = cert.status == LpStatus::Infeasible
            && cert
                .y
                .get(box_row_start..box_row_end)
                .is_some_and(|ys| ys.iter().any(|&v| v > 1e-15 || v * box_scaled > 1e-12));
        Some((cert.status, Vec::new(), 0.0, box_active))
    }
}

/// Probe a single normalized parameter point via `OnlineSolver` and classify candidate active sets
/// (raw active, tight, strictly positive duals, Carathéodory / canonical PSD extraction, and empty).
/// Returns `(seeded_expandable, online_reported_optimal)`.
fn try_seed_point(
    ctx: &mut ExplorationCtx<'_, '_>,
    online: &OnlineSolver,
    theta_orig: &mut [f64],
    saw_numerical_error: &mut bool,
    saw_any_optimal: &mut bool,
    th_norm: &[f64],
) -> Result<(bool, bool), SolveStatus> {
    let p_eff = ctx.prob.p_eff;
    if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }
    for &v in th_norm {
        if !(-1.0 - 1e-12..=1.0 + 1e-12).contains(&v) {
            return Ok((false, false));
        }
    }
    for c in 0..ctx.prob.k_th_norm {
        let row = &ctx.prob.a_th_norm[c * p_eff..(c + 1) * p_eff];
        if neumaier_dot(row, th_norm) > ctx.prob.b_th_norm[c] + 1e-11 {
            return Ok((false, false));
        }
    }

    ctx.prob.theta_norm_to_orig(th_norm, theta_orig);
    ctx.online_ws.set_deadline(ctx.deadline);
    let sol = online.solve_at_into(theta_orig, &mut ctx.online_ws);
    match sol.status {
        OnlineStatus::Unbounded => Err(SolveStatus::Unbounded),
        OnlineStatus::NonConvex => Err(SolveStatus::NonConvex),
        OnlineStatus::Infeasible => Ok((false, false)),
        OnlineStatus::NumericalError => {
            if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            *saw_numerical_error = true;
            let _ = ctx.classify_seed_key(ActiveSetKey::empty(ctx.prob.m_ineq))?;
            Ok((!ctx.frontier_is_empty(), false))
        }
        OnlineStatus::Optimal => {
            *saw_any_optimal = true;
            let key = ctx.key_from_orig_active(&sol.active_set);
            if ctx.classify_seed_key(key.clone())?.is_expandable() {
                return Ok((true, true));
            }
            let tight_key = ctx.key_from_tight_at(&sol.z, theta_orig);
            if tight_key != key && ctx.classify_seed_key(tight_key.clone())?.is_expandable() {
                return Ok((true, true));
            }
            let s_d = compute_dual_scale_orig(ctx.prob.raw, theta_orig);
            let lam_tol = 1e-10 * s_d;
            let strict_orig: Vec<usize> = sol
                .active_set
                .iter()
                .copied()
                .filter(|&orig_i| sol.lambda[orig_i] > lam_tol)
                .collect();
            if strict_orig.len() < sol.active_set.len() {
                let skey = ctx.key_from_orig_active(&strict_orig);
                if ctx.classify_seed_key(skey)?.is_expandable() {
                    return Ok((true, true));
                }
            }
            let extracted_keys = if ctx.is_psd_or_lp {
                extract_canonical_psd_keys_from_online(
                    ctx.prob,
                    &ctx.orig_to_ineq,
                    &ctx.online_ws,
                    &ctx.kkt_ws,
                    Some(th_norm),
                )
            } else {
                extract_caratheodory_licq_keys(
                    ctx.prob,
                    &ctx.orig_to_ineq,
                    &sol.active_set,
                    &sol.lambda,
                    &tight_key,
                    s_d,
                )
            };
            for cand_key in extracted_keys {
                if cand_key != key
                    && cand_key != tight_key
                    && ctx.classify_seed_key(cand_key)?.is_expandable()
                {
                    return Ok((true, true));
                }
            }
            Ok((
                ctx.classify_seed_key(ActiveSetKey::empty(ctx.prob.m_ineq))?
                    .is_expandable(),
                true,
            ))
        }
    }
}

/// Probe axial cross-polytopes `center_th +/- d_try * e_j` with geometric backoff down to
/// `2 * sqrt(p_eff) * r_cut`, returning `Ok(true)` immediately if any probe seeds an expandable
/// region and updating `certified_inscribed_r` whenever all `2 * p_eff` unclamped probes succeed.
#[allow(clippy::too_many_arguments)]
fn probe_axial_cross_seed(
    ctx: &mut ExplorationCtx<'_, '_>,
    online: &OnlineSolver,
    theta_orig: &mut [f64],
    saw_numerical_error: &mut bool,
    saw_any_optimal: &mut bool,
    center_th: &[f64],
    init_step: f64,
    r_cut: f64,
    pt_buf: &mut [f64],
    certified_inscribed_r: &mut f64,
) -> Result<bool, SolveStatus> {
    let p_eff = ctx.prob.p_eff;
    if p_eff == 0 || !init_step.is_finite() || !(init_step > 0.0) {
        return Ok(false);
    }
    let sqrt_p = (p_eff as f64).sqrt();
    let d_cert_min = (2.0 * sqrt_p * r_cut).min(0.25);
    let mut steps = [0.0f64; 5];
    let mut n_steps = 0usize;
    steps[n_steps] = init_step.max(r_cut).min(0.25);
    n_steps += 1;
    for &cand in &[1e-3, 1e-4, 1e-5, d_cert_min] {
        if cand > 0.0 && cand < steps[n_steps - 1] * 0.5 && cand >= d_cert_min * 0.999 {
            steps[n_steps] = cand;
            n_steps += 1;
        }
    }
    for &d_try in &steps[..n_steps] {
        let mut all_axis_optimal = true;
        for dim in 0..p_eff {
            for sign in [1.0f64, -1.0f64] {
                pt_buf.copy_from_slice(center_th);
                let shifted = fmadd(sign, d_try, pt_buf[dim]);
                if !(-1.0..=1.0).contains(&shifted) {
                    all_axis_optimal = false;
                }
                pt_buf[dim] = shifted.clamp(-1.0, 1.0);
                let (seeded, opt) = try_seed_point(
                    ctx,
                    online,
                    theta_orig,
                    saw_numerical_error,
                    saw_any_optimal,
                    pt_buf,
                )?;
                if seeded {
                    return Ok(true);
                }
                if !opt {
                    all_axis_optimal = false;
                }
            }
        }
        if all_axis_optimal {
            *certified_inscribed_r = certified_inscribed_r.max(d_try / sqrt_p);
            break;
        }
    }
    Ok(false)
}

fn seed_initial_frontier(
    ctx: &mut ExplorationCtx<'_, '_>,
    online_ref: OnlineRef<'_, '_>,
    seed_theta_norm: &[f64],
) -> Result<(), SolveStatus> {
    let online = online_ref.get()?;
    let (p_eff, r_cut, prob_ref, deadline) = (ctx.prob.p_eff, ctx.r_cut, ctx.prob, ctx.deadline);
    let mut saw_numerical_error = false;
    let mut saw_any_optimal = false;
    let mut theta_orig = vec![0.0f64; ctx.prob.p_orig];

    if try_seed_point(
        ctx,
        online,
        &mut theta_orig,
        &mut saw_numerical_error,
        &mut saw_any_optimal,
        seed_theta_norm,
    )?
    .0
    {
        return Ok(());
    }

    let mut pt = seed_theta_norm.to_vec();
    for &step in &[r_cut, (10.0 * r_cut).min(1e-4), 1e-3, 1e-2, 1e-1, 0.35] {
        let d = step.max(r_cut);
        for dim in 0..p_eff {
            for sign in [1.0f64, -1.0f64] {
                pt.copy_from_slice(seed_theta_norm);
                pt[dim] = fmadd(sign, d, pt[dim]).clamp(-1.0, 1.0);
                if try_seed_point(
                    ctx,
                    online,
                    &mut theta_orig,
                    &mut saw_numerical_error,
                    &mut saw_any_optimal,
                    &pt,
                )?
                .0
                {
                    return Ok(());
                }
            }
        }
        for sign in [1.0f64, -1.0f64] {
            for j in 0..p_eff {
                let s = if j % 2 == 0 { sign } else { -sign };
                pt[j] = fmadd(s, d, seed_theta_norm[j]).clamp(-1.0, 1.0);
            }
            if try_seed_point(
                ctx,
                online,
                &mut theta_orig,
                &mut saw_numerical_error,
                &mut saw_any_optimal,
                &pt,
            )?
            .0
            {
                return Ok(());
            }
        }
    }

    // Fallback: if the initial seed point and local perturbations did not hit any full-dimensional
    // region (e.g. initial point sat on a numerically near-feasible boundary), query the adaptive
    // joint-feasibility Chebyshev center of `Theta_feas` and seed directly from its interior.
    // By convexity of `Theta_feas`, if all `2 * p_eff` unclamped axis-aligned probes
    // `th_ball +/- d_ball * e_j` return `OnlineStatus::Optimal`, their convex hull (L1 cross-polytope)
    // certifies an inscribed L2 ball of radius `d_ball / sqrt(p_eff)` strictly inside `Theta_feas`.
    let mut certified_inscribed_r = 0.0f64;
    if let Some((LpStatus::Optimal, th_ball, r_ball)) =
        solve_joint_feasibility_cheb_ball_adaptive(prob_ref, deadline)
    {
        if try_seed_point(
            ctx,
            online,
            &mut theta_orig,
            &mut saw_numerical_error,
            &mut saw_any_optimal,
            &th_ball,
        )?
        .0
        {
            return Ok(());
        }
        let d_ball = (0.25 * r_ball).max(r_cut).min(0.25);
        if probe_axial_cross_seed(
            ctx,
            online,
            &mut theta_orig,
            &mut saw_numerical_error,
            &mut saw_any_optimal,
            &th_ball,
            d_ball,
            r_cut,
            &mut pt,
            &mut certified_inscribed_r,
        )? {
            return Ok(());
        }
        // Deterministic low-discrepancy irrational unit-direction probes strictly inside the
        // certified inscribed ball `B_2(th_ball, certified_inscribed_r) <= Theta_feas` (with
        // `0.5 * r_ball` fallback only if no certified ball exists or the first radius missed):
        // escapes symmetric rational/polygonal normal-fan rays where all axis and diagonal probes
        // land on 1D dual-degenerate faces (zero cost when standard seeding succeeds).
        if p_eff > 0
            && ((r_ball.is_finite() && r_ball > 0.0)
                || (certified_inscribed_r.is_finite() && certified_inscribed_r > 0.0))
        {
            const PRIMES: [f64; 16] = [
                2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0, 43.0,
                47.0, 53.0,
            ];
            let mut probe_radii = [0.0f64; 2];
            let mut n_radii = 0usize;
            if certified_inscribed_r.is_finite() && certified_inscribed_r > 0.0 {
                probe_radii[n_radii] = (0.5 * certified_inscribed_r).min(0.35);
                n_radii += 1;
            }
            if r_ball.is_finite() && r_ball > 0.0 {
                let r_fallback = (0.5 * r_ball).min(0.35);
                if r_fallback > 0.0
                    && (n_radii == 0 || (r_fallback - probe_radii[0]).abs() > 1e-12 * r_fallback)
                {
                    probe_radii[n_radii] = r_fallback;
                    n_radii += 1;
                }
            }
            let mut dir = vec![0.0f64; p_eff];
            for &r_probe in &probe_radii[..n_radii] {
                for k_probe in 0..8usize {
                    let kf = (k_probe + 1) as f64;
                    for (j, dj) in dir.iter_mut().enumerate() {
                        let alpha = if j < PRIMES.len() {
                            PRIMES[j].sqrt()
                        } else {
                            (((j - PRIMES.len() + 1) as f64) * 0.618_033_988_749_894_9 + 2.0).sqrt()
                        };
                        let u = kf * alpha;
                        *dj = 2.0 * (u - u.floor()) - 1.0;
                    }
                    let nrm = overflow_safe_l2(&dir);
                    if !(nrm > 0.0 && nrm.is_finite()) {
                        continue;
                    }
                    let inv_nrm = 1.0 / nrm;
                    for j in 0..p_eff {
                        pt[j] = fmadd(r_probe, dir[j] * inv_nrm, th_ball[j]).clamp(-1.0, 1.0);
                    }
                    if try_seed_point(
                        ctx,
                        online,
                        &mut theta_orig,
                        &mut saw_numerical_error,
                        &mut saw_any_optimal,
                        &pt,
                    )?
                    .0
                    {
                        return Ok(());
                    }
                }
            }
        }
    }

    // Final fail-closed projection guard before allowing an empty `Solved(0)` return when
    // `OnlineSolver` certified feasibility at some point: project `Theta_feas` onto coordinate
    // and oblique orthogonal directions. If `Theta_feas` is truly zero-measure / `< 2*r_cut` thin,
    // `probe_leaf_feasible_projection` returns `Ok(None)` and `Solved(0)` is mathematically certified;
    // otherwise probe the strict interior centroid of the projection witnesses and fail closed if
    // a full-dimensional feasible ball (`>= 2*r_cut`) still yielded `0` expandable regions.
    if ctx.frontier_is_empty()
        && ctx.diag.n_thin_traversed == 0
        && saw_any_optimal
        && p_eff > 0
        && certified_inscribed_r < 2.0 * r_cut
    {
        if let Some(witnesses) =
            crate::domain_decomp::probe_leaf_feasible_projection(prob_ref, r_cut, 1e12, deadline)?
        {
            if !witnesses.is_empty() {
                let mut th_mid = vec![0.0f64; p_eff];
                let inv_k = 1.0 / (witnesses.len() as f64);
                for w in &witnesses {
                    for t in 0..p_eff {
                        th_mid[t] = fmadd(w[t], inv_k, th_mid[t]);
                    }
                }
                if try_seed_point(
                    ctx,
                    online,
                    &mut theta_orig,
                    &mut saw_numerical_error,
                    &mut saw_any_optimal,
                    &th_mid,
                )?
                .0
                {
                    return Ok(());
                }
                if probe_axial_cross_seed(
                    ctx,
                    online,
                    &mut theta_orig,
                    &mut saw_numerical_error,
                    &mut saw_any_optimal,
                    &th_mid,
                    1e-2,
                    r_cut,
                    &mut pt,
                    &mut certified_inscribed_r,
                )? {
                    return Ok(());
                }
            }
        }
    }

    if ctx.frontier_is_empty() && saw_numerical_error {
        return Err(SolveStatus::NumericalError {
            reason: "seeding failed: OnlineSolver reported NumericalError with 0 seeded regions"
                .to_string(),
        });
    }
    if ctx.frontier_is_empty()
        && ctx.diag.n_thin_traversed == 0
        && certified_inscribed_r.is_finite()
        && certified_inscribed_r >= 2.0 * r_cut
    {
        return Err(SolveStatus::NumericalError {
            reason: format!(
                "seeding failed: certified feasible ball (r_inscr={certified_inscribed_r:.3e} >= 2*r_cut) yielded 0 expandable regions"
            ),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_fixed_parameter_only(
    prob: &NormalizedProblem<'_>,
    online: &OnlineSolver,
    settings: &SolveSettings,
    sink: &mut dyn RegionSink,
    t0: Instant,
    deadline: Option<Instant>,
    tier_name: String,
    prep_s: f64,
) -> InnerSolveResult {
    let mut online_ws = OnlineWorkspace::default();
    online_ws.set_deadline(deadline);
    let sol = online.solve_at_into(&prob.theta_center, &mut online_ws);
    let mut diag = SolveDiagnostics {
        cpu_tier_used: tier_name,
        ..SolveDiagnostics::default()
    };
    let status = match sol.status {
        OnlineStatus::Optimal => {
            if settings.limits.max_regions == Some(0) {
                SolveStatus::RegionLimitReached
            } else {
                let active_u32: Vec<u32> = sol.active_set.iter().map(|&i| i as u32).collect();
                let f_z = settings
                    .output
                    .compute_primal_laws
                    .then(|| vec![0.0f64; prob.n_orig * prob.p_orig]);
                let g_z = settings.output.compute_primal_laws.then(|| sol.z.clone());
                let view = RegionView {
                    region_idx: 0,
                    active_set: &active_u32,
                    n_facets: 0,
                    a_norm: &[],
                    b_norm: &[],
                    a_orig: &[],
                    b_orig: &[],
                    cheb_center_norm: &[],
                    cheb_center_orig: &prob.theta_center,
                    cheb_radius_norm: 0.0,
                    f_z: f_z.as_deref(),
                    g_z: g_z.as_deref(),
                    flags: RegionFlags::empty(),
                };
                match sink.on_region(&view) {
                    Ok(()) => {
                        diag.n_regions = 1;
                        diag.max_kkt_residual = sol.kkt_residual;
                        SolveStatus::Solved
                    }
                    Err(st) => st,
                }
            }
        }
        OnlineStatus::Infeasible => SolveStatus::Infeasible,
        OnlineStatus::Unbounded => SolveStatus::Unbounded,
        OnlineStatus::NonConvex => SolveStatus::NonConvex,
        OnlineStatus::NumericalError => {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                SolveStatus::TimeLimitReached
            } else {
                SolveStatus::NumericalError {
                    reason: "fixed-parameter solve failed numerically".to_string(),
                }
            }
        }
    };
    diag.solve_time_secs = t0.elapsed().as_secs_f64();
    (
        status,
        prob.class,
        prob.theta_center.clone(),
        prob.theta_scale.clone(),
        diag,
        0,
        PhaseStats::default(),
        prep_s,
    )
}

fn make_terminal_solution(
    raw: MpqpRawView<'_>,
    status: SolveStatus,
    problem_class: ProblemClass,
    settings: &SolveSettings,
    t0: Instant,
) -> ExplicitSolution {
    let diag = SolveDiagnostics {
        solve_time_secs: t0.elapsed().as_secs_f64(),
        cpu_tier_used: CpuTier::active().to_string(),
        ..SolveDiagnostics::default()
    };
    ExplicitSolution {
        status,
        problem_class,
        n: raw.n,
        m: raw.m,
        p: raw.p,
        min_norm_radius: settings.min_norm_radius,
        theta_center: vec![0.0; raw.p],
        theta_scale: vec![0.0; raw.p],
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
        diagnostics: diag,
    }
}
