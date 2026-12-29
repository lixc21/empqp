//! Online explicit evaluator (single + zero-copy parallel batch + active Jacobian `F_z` export)
//! and direct fixed-parameter `OnlineSolver` FFI entry points.
//!
//! # Architectural Boundary
//! Provides thread-safe, allocation-amortized evaluation over precomputed [`ExplicitSolution`]
//! tables via [`ExplicitEvaluator`] and direct active-set QP/LP solving via [`OnlineSolver`].
//! Thread-local [`OnlineWorkspace`] buffers eliminate heap churn and mutex contention across
//! concurrent single-query calls while [`empqp_evaluator_eval_batch_f64`] writes `z*(theta)`,
//! `region_id`, `status`, and the exact `n x p` feedback Jacobian `F_z = dz*/dtheta` directly
//! into caller-owned C/NumPy memory with optional `std::thread::scope` parallelism.

use std::cell::RefCell;
use std::mem::size_of;
use std::ptr;

use empqp_core::types::{EvalStatus, FallbackPolicy};
use empqp_online::{
    compute_online_kkt_jacobian_from_active, ExplicitEvaluator, OnlineSolver, OnlineWorkspace,
    REGION_NONE,
};

use crate::error::{
    check_all_finite, check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned,
    check_ptrs_disjoint, checked_mul_len, err_arg, ffi_guard, ffi_guard_void, slice_from_raw,
    slice_from_raw_mut,
};
use crate::types::{
    eval_status_to_code, fallback_policy_from_code, online_status_to_code, precision_from_code,
    EmpqpEvaluator, EmpqpOnlineSolver, EmpqpProblem, EmpqpSolution, EMPQP_REGION_NONE,
};

const DEFAULT_NEAREST_SNAP_TOL: f64 = 1e-3;
const BATCH_TILE: usize = 512;
const BATCH_WORKER_STACK_BYTES: usize = 4 * 1024 * 1024;
const ISOLATION_AND_SOA_MAX_REGIONS: usize = 8192;

thread_local! {
    static TLS_WORKSPACE: RefCell<OnlineWorkspace> = RefCell::new(OnlineWorkspace::default());
}

fn with_tls_workspace<R>(f: impl FnOnce(&mut OnlineWorkspace) -> R) -> R {
    let mut f_opt = Some(f);
    match TLS_WORKSPACE.try_with(|cell| {
        let func = f_opt.take().unwrap();
        if let Ok(mut ws) = cell.try_borrow_mut() {
            func(&mut ws)
        } else {
            let mut tmp = OnlineWorkspace::default();
            func(&mut tmp)
        }
    }) {
        Ok(res) => res,
        Err(_) => {
            let func = f_opt.take().unwrap();
            let mut tmp = OnlineWorkspace::default();
            func(&mut tmp)
        }
    }
}

fn resolve_eval_threads(requested: u32, n_batch: usize, heavy: bool) -> usize {
    let req = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64)
    } else {
        (requested as usize).clamp(1, 64)
    };
    let min_per_thread = if heavy { 256 } else { 1024 };
    if req <= 1 || n_batch < 2 * min_per_thread {
        1
    } else {
        req.min((n_batch / min_per_thread).max(1))
    }
}

/// Zero-allocation L1-tiled batch chunk evaluation with fused status conversion and optional
/// exact `F_z = dz*/dtheta` Jacobian export (preserving `AMAC-12` and trajectory locality).
#[allow(clippy::too_many_arguments)]
fn eval_batch_chunk_tiled(
    eval: &EmpqpEvaluator,
    thetas: &[f64],
    z_out: &mut [f64],
    mut reg_out: Option<&mut [u32]>,
    mut st_out: Option<&mut [i32]>,
    mut fz_out: Option<&mut [f64]>,
    ws: &mut OnlineWorkspace,
) {
    let sol = eval.inner.solution();
    let (n, p) = (sol.n, sol.p);
    let np = n * p;
    let raw_fb = eval.fallback_solver.as_ref().map(OnlineSolver::raw);
    let n_chunk = thetas.len() / p;
    let mut st_tile = [EvalStatus::OutOfDomain; BATCH_TILE];
    let mut reg_tile = [REGION_NONE; BATCH_TILE];

    let mut base = 0usize;
    while base < n_chunk {
        let tlen = (n_chunk - base).min(BATCH_TILE);
        let th_t = &thetas[base * p..(base + tlen) * p];
        let z_t = &mut z_out[base * n..(base + tlen) * n];
        let st_t = &mut st_tile[..tlen];
        let reg_t: &mut [u32] = match reg_out.as_deref_mut() {
            Some(r) => &mut r[base..base + tlen],
            None => &mut reg_tile[..tlen],
        };

        eval.inner
            .evaluate_batch_into(th_t, z_t, st_t, Some(reg_t), ws);

        if let Some(s_dst) = st_out.as_deref_mut() {
            let s_t = &mut s_dst[base..base + tlen];
            for q in 0..tlen {
                s_t[q] = eval_status_to_code(st_t[q]);
            }
        }

        if let Some(fz_dst) = fz_out.as_deref_mut() {
            let fz_t = &mut fz_dst[base * np..(base + tlen) * np];
            for q in 0..tlen {
                let fz_slot = &mut fz_t[q * np..(q + 1) * np];
                let reg = reg_t[q];
                if reg != REGION_NONE {
                    if let Some((fz, _gz)) = sol.region_law(reg as usize) {
                        fz_slot.copy_from_slice(fz);
                    } else {
                        fz_slot.fill(0.0);
                    }
                } else if st_t[q] == EvalStatus::HitOnlineFallback {
                    if let Some(raw) = raw_fb {
                        let th_q = &th_t[q * p..(q + 1) * p];
                        let z_q = &mut z_t[q * n..(q + 1) * n];
                        let _ = eval.inner.evaluate_into(th_q, z_q, ws);
                        compute_online_kkt_jacobian_from_active(
                            raw,
                            th_q,
                            z_q,
                            &ws.active_out,
                            fz_slot,
                        );
                    } else {
                        fz_slot.fill(0.0);
                    }
                } else {
                    fz_slot.fill(0.0);
                }
            }
        }

        base += tlen;
    }
}

/// Single-scope parallel driver for [`eval_batch_chunk_tiled`].
#[allow(clippy::too_many_arguments)]
fn eval_batch_tiled_dispatch(
    eval: &EmpqpEvaluator,
    thetas: &[f64],
    z_out: &mut [f64],
    reg_out: Option<&mut [u32]>,
    st_out: Option<&mut [i32]>,
    fz_out: Option<&mut [f64]>,
    threads: usize,
) {
    let sol = eval.inner.solution();
    let (n, m, p) = (sol.n, sol.m, sol.p);
    let np = n * p;
    let n_batch = thetas.len() / p;

    if threads <= 1 {
        with_tls_workspace(|ws| {
            eval_batch_chunk_tiled(eval, thetas, z_out, reg_out, st_out, fz_out, ws);
        });
        return;
    }

    let chunk_q = n_batch.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut rem_th = thetas;
        let mut rem_z = z_out;
        let mut rem_r = reg_out;
        let mut rem_s = st_out;
        let mut rem_fz = fz_out;
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        while !rem_th.is_empty() {
            let rem_q = rem_th.len() / p;
            let take = chunk_q.min(rem_q);
            let (th_h, th_t) = rem_th.split_at(take * p);
            let (z_h, z_t) = rem_z.split_at_mut(take * n);
            let r_h = match rem_r {
                Some(r_slice) => {
                    let (a, b) = r_slice.split_at_mut(take);
                    rem_r = Some(b);
                    Some(a)
                }
                None => None,
            };
            let s_h = match rem_s {
                Some(s_slice) => {
                    let (a, b) = s_slice.split_at_mut(take);
                    rem_s = Some(b);
                    Some(a)
                }
                None => None,
            };
            let fz_h = match rem_fz {
                Some(fz_slice) => {
                    let (a, b) = fz_slice.split_at_mut(take * np);
                    rem_fz = Some(b);
                    Some(a)
                }
                None => None,
            };
            rem_th = th_t;
            rem_z = z_t;
            if rem_th.is_empty() {
                with_tls_workspace(|ws| {
                    eval_batch_chunk_tiled(eval, th_h, z_h, r_h, s_h, fz_h, ws);
                });
            } else {
                let handle = std::thread::Builder::new()
                    .stack_size(BATCH_WORKER_STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        let mut ws = OnlineWorkspace::new(n, m);
                        eval_batch_chunk_tiled(eval, th_h, z_h, r_h, s_h, fz_h, &mut ws);
                    })
                    .expect("failed to spawn empqp batch evaluator worker thread");
                handles.push(handle);
            }
        }
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

/// Construct an [`EmpqpEvaluator`] from an [`EmpqpSolution`] and optional [`EmpqpProblem`]
/// (required when `fallback_policy == EMPQP_FALLBACK_ONLINE`, optional for
/// `EMPQP_FALLBACK_EXPLICIT_ONLY` / `EMPQP_FALLBACK_NEAREST_REGION` exact index verification
/// and primal-feasibility arbitration).
#[no_mangle]
pub unsafe extern "C" fn empqp_evaluator_new(
    sol: *const EmpqpSolution,
    prob_opt: *const EmpqpProblem,
    fallback_policy: i32,
    precision: i32,
    out_eval: *mut *mut EmpqpEvaluator,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(sol, 1, out_eval, 1, "sol", "out_eval")?;
        check_no_overlap(prob_opt, 1, out_eval, 1, "prob_opt", "out_eval")?;
        unsafe {
            *check_non_null_mut(out_eval, "out_eval")? = ptr::null_mut();
        }

        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let policy = fallback_policy_from_code(fallback_policy).ok_or_else(|| {
            err_arg(format!(
                "invalid fallback_policy {fallback_policy} (expected 0..=2)"
            ))
        })?;
        let prec = precision_from_code(precision)
            .ok_or_else(|| err_arg(format!("invalid precision {precision} (expected 0..=2)")))?;

        let online_opt = if prob_opt.is_null() {
            None
        } else {
            let prob_ref = unsafe { check_non_null(prob_opt, "prob_opt")? };
            if prob_ref.raw.n != sol_ref.inner.n
                || prob_ref.raw.m != sol_ref.inner.m
                || prob_ref.raw.p != sol_ref.inner.p
            {
                return Err(err_arg(format!(
                    "problem dims ({}, {}, {}) do not match solution dims ({}, {}, {})",
                    prob_ref.raw.n,
                    prob_ref.raw.m,
                    prob_ref.raw.p,
                    sol_ref.inner.n,
                    sol_ref.inner.m,
                    sol_ref.inner.p
                )));
            }
            Some(OnlineSolver::from_raw(&prob_ref.raw).map_err(err_arg)?)
        };

        let fallback_solver = online_opt.clone();
        let evaluator = match policy {
            FallbackPolicy::ExplicitOnly => ExplicitEvaluator::try_with_config(
                sol_ref.inner.clone(),
                FallbackPolicy::ExplicitOnly,
                online_opt,
                1e-7,
                0.0,
                empqp_online::IndexBuildConfig::default(),
            ),
            FallbackPolicy::NearestRegion => ExplicitEvaluator::try_with_config(
                sol_ref.inner.clone(),
                FallbackPolicy::NearestRegion,
                online_opt,
                1e-7_f64.min(DEFAULT_NEAREST_SNAP_TOL),
                DEFAULT_NEAREST_SNAP_TOL,
                empqp_online::IndexBuildConfig::default(),
            ),
            FallbackPolicy::AllowOnlineFallback => {
                let solver = online_opt.ok_or_else(|| {
                    err_arg("EMPQP_FALLBACK_ONLINE requires a non-null prob_opt handle")
                })?;
                ExplicitEvaluator::try_with_config(
                    sol_ref.inner.clone(),
                    FallbackPolicy::AllowOnlineFallback,
                    Some(solver),
                    1e-7,
                    0.0,
                    empqp_online::IndexBuildConfig::default(),
                )
            }
        }
        .map_err(err_arg)?
        .with_precision(prec);

        let raw_eval = Box::into_raw(Box::new(EmpqpEvaluator {
            inner: evaluator,
            fallback_solver,
        }));
        unsafe {
            *check_non_null_mut(out_eval, "out_eval")? = raw_eval;
        }
        Ok(())
    })
}

/// Query `(n, p)` dimensions of an [`EmpqpEvaluator`]. Output pointers are optional (`NULL` skips).
#[no_mangle]
pub unsafe extern "C" fn empqp_evaluator_dims(
    eval: *const EmpqpEvaluator,
    n_out: *mut usize,
    p_out: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let eval_ref = unsafe { check_non_null(eval, "eval")? };
        check_opt_aligned(n_out, "n_out")?;
        check_opt_aligned(p_out, "p_out")?;
        let su = size_of::<usize>();
        check_ptrs_disjoint(&[
            (eval.cast::<u8>(), size_of::<EmpqpEvaluator>(), "eval"),
            (n_out.cast::<u8>(), su, "n_out"),
            (p_out.cast::<u8>(), su, "p_out"),
        ])?;
        if !n_out.is_null() {
            unsafe { *n_out = eval_ref.inner.solution().n };
        }
        if !p_out.is_null() {
            unsafe { *p_out = eval_ref.inner.solution().p };
        }
        Ok(())
    })
}

/// Evaluate a single parameter vector `theta` (`[p]`) into `z_out` (`[n]`).
///
/// Writes `region_id_out` (`EMPQP_REGION_NONE` on miss) and `status_out` (`EMPQP_EVAL_*`)
/// when non-null. Thread-safe across concurrent callers sharing the same evaluator.
#[no_mangle]
pub unsafe extern "C" fn empqp_evaluator_eval_single_f64(
    eval: *const EmpqpEvaluator,
    theta: *const f64,
    z_out: *mut f64,
    region_id_out: *mut u32,
    status_out: *mut i32,
) -> i32 {
    ffi_guard(|| {
        let eval_ref = unsafe { check_non_null(eval, "eval")? };
        let sol = eval_ref.inner.solution();
        let (n, p) = (sol.n, sol.p);

        check_no_overlap(theta, p, z_out, n, "theta", "z_out")?;
        check_no_overlap(theta, p, region_id_out, 1, "theta", "region_id_out")?;
        check_no_overlap(theta, p, status_out, 1, "theta", "status_out")?;
        check_no_overlap(z_out, n, region_id_out, 1, "z_out", "region_id_out")?;
        check_no_overlap(z_out, n, status_out, 1, "z_out", "status_out")?;
        check_no_overlap(
            region_id_out,
            1,
            status_out,
            1,
            "region_id_out",
            "status_out",
        )?;

        let th_slice = unsafe { slice_from_raw(theta, p, "theta")? };
        check_all_finite(th_slice, "theta")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, n, "z_out")? };
        let rid_slot = if region_id_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(region_id_out, "region_id_out")? })
        };
        let st_slot = if status_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(status_out, "status_out")? })
        };

        let outcome = with_tls_workspace(|ws| eval_ref.inner.evaluate_into(th_slice, z_slice, ws));

        if let Some(slot) = rid_slot {
            *slot = outcome
                .region_idx
                .and_then(|r| u32::try_from(r).ok())
                .unwrap_or(EMPQP_REGION_NONE);
        }
        if let Some(slot) = st_slot {
            *slot = eval_status_to_code(outcome.status);
        }
        Ok(())
    })
}

/// Zero-copy batch evaluation over row-major `thetas_row_major` (`[n_batch * p]`).
///
/// - Writes `z_out` (`[n_batch * n]` row-major).
/// - Optionally writes `region_ids_out_opt` (`[n_batch]`), `status_out_opt` (`[n_batch]`), and
///   `fz_jacobian_out_opt` (`[n_batch * n * p]` row-major, exact `F_z = dz*/dtheta` per query).
/// - `threads == 0` auto-selects available parallelism clamped to `[1, 64]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_evaluator_eval_batch_f64(
    eval: *const EmpqpEvaluator,
    thetas_row_major: *const f64,
    n_batch: usize,
    threads: u32,
    z_out: *mut f64,
    region_ids_out_opt: *mut u32,
    status_out_opt: *mut i32,
    fz_jacobian_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let eval_ref = unsafe { check_non_null(eval, "eval")? };
        if n_batch == 0 {
            return Ok(());
        }
        let sol = eval_ref.inner.solution();
        let (n, p) = (sol.n, sol.p);

        let th_len = checked_mul_len(n_batch, p, "n_batch * p")?;
        let z_len = checked_mul_len(n_batch, n, "n_batch * n")?;
        let np = checked_mul_len(n, p, "n * p")?;
        let fz_len = if fz_jacobian_out_opt.is_null() {
            0
        } else {
            checked_mul_len(n_batch, np, "n_batch * n * p")?
        };

        // Guard against aliasing UB between input and any mutable output buffer.
        check_no_overlap(thetas_row_major, th_len, z_out, z_len, "thetas", "z_out")?;
        if !region_ids_out_opt.is_null() {
            check_no_overlap(
                thetas_row_major,
                th_len,
                region_ids_out_opt,
                n_batch,
                "thetas",
                "region_ids_out_opt",
            )?;
            check_no_overlap(
                z_out,
                z_len,
                region_ids_out_opt,
                n_batch,
                "z_out",
                "region_ids_out_opt",
            )?;
        }
        if !status_out_opt.is_null() {
            check_no_overlap(
                thetas_row_major,
                th_len,
                status_out_opt,
                n_batch,
                "thetas",
                "status_out_opt",
            )?;
            check_no_overlap(
                z_out,
                z_len,
                status_out_opt,
                n_batch,
                "z_out",
                "status_out_opt",
            )?;
            if !region_ids_out_opt.is_null() {
                check_no_overlap(
                    region_ids_out_opt,
                    n_batch,
                    status_out_opt,
                    n_batch,
                    "region_ids_out_opt",
                    "status_out_opt",
                )?;
            }
        }
        if !fz_jacobian_out_opt.is_null() {
            check_no_overlap(
                thetas_row_major,
                th_len,
                fz_jacobian_out_opt,
                fz_len,
                "thetas",
                "fz_jacobian_out_opt",
            )?;
            check_no_overlap(
                z_out,
                z_len,
                fz_jacobian_out_opt,
                fz_len,
                "z_out",
                "fz_jacobian_out_opt",
            )?;
            if !region_ids_out_opt.is_null() {
                check_no_overlap(
                    region_ids_out_opt,
                    n_batch,
                    fz_jacobian_out_opt,
                    fz_len,
                    "region_ids_out_opt",
                    "fz_jacobian_out_opt",
                )?;
            }
            if !status_out_opt.is_null() {
                check_no_overlap(
                    status_out_opt,
                    n_batch,
                    fz_jacobian_out_opt,
                    fz_len,
                    "status_out_opt",
                    "fz_jacobian_out_opt",
                )?;
            }
        }

        let thetas = unsafe { slice_from_raw(thetas_row_major, th_len, "thetas_row_major")? };
        check_all_finite(thetas, "thetas_row_major")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, z_len, "z_out")? };
        let reg_slice = if region_ids_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(region_ids_out_opt, n_batch, "region_ids_out_opt")? })
        };
        let st_slice = if status_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(status_out_opt, n_batch, "status_out_opt")? })
        };
        let fz_slice = if fz_jacobian_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(fz_jacobian_out_opt, fz_len, "fz_jacobian_out_opt")? })
        };

        let may_online_fb = eval_ref.fallback_solver.is_some()
            && eval_ref.inner.fallback_policy() != FallbackPolicy::ExplicitOnly;
        let heavy_queries = sol.n_regions > ISOLATION_AND_SOA_MAX_REGIONS || may_online_fb;
        let eff_threads = resolve_eval_threads(threads, n_batch, heavy_queries);

        eval_batch_tiled_dispatch(
            eval_ref,
            thetas,
            z_slice,
            reg_slice,
            st_slice,
            fz_slice,
            eff_threads,
        );
        Ok(())
    })
}

/// Free an [`EmpqpEvaluator`] handle. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn empqp_evaluator_free(eval: *mut EmpqpEvaluator) {
    ffi_guard_void(|| {
        if !eval.is_null() {
            drop(unsafe { Box::from_raw(eval) });
        }
    });
}

// ---------------------------------------------------------------------------
// Direct Online QP / LP Solver
// ---------------------------------------------------------------------------

/// Construct a direct fixed-parameter [`EmpqpOnlineSolver`] from an [`EmpqpProblem`].
#[no_mangle]
pub unsafe extern "C" fn empqp_online_solver_new(
    prob: *const EmpqpProblem,
    out_solver: *mut *mut EmpqpOnlineSolver,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(prob, 1, out_solver, 1, "prob", "out_solver")?;
        unsafe {
            *check_non_null_mut(out_solver, "out_solver")? = ptr::null_mut();
        }

        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let solver = OnlineSolver::from_raw(&prob_ref.raw).map_err(err_arg)?;
        let raw_solver = Box::into_raw(Box::new(EmpqpOnlineSolver { inner: solver }));
        unsafe {
            *check_non_null_mut(out_solver, "out_solver")? = raw_solver;
        }
        Ok(())
    })
}

/// Query `(n, p)` dimensions of an [`EmpqpOnlineSolver`]. Output pointers are optional (`NULL` skips).
#[no_mangle]
pub unsafe extern "C" fn empqp_online_solver_dims(
    solver: *const EmpqpOnlineSolver,
    n_out: *mut usize,
    p_out: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let solver_ref = unsafe { check_non_null(solver, "solver")? };
        check_opt_aligned(n_out, "n_out")?;
        check_opt_aligned(p_out, "p_out")?;
        let su = size_of::<usize>();
        check_ptrs_disjoint(&[
            (
                solver.cast::<u8>(),
                size_of::<EmpqpOnlineSolver>(),
                "solver",
            ),
            (n_out.cast::<u8>(), su, "n_out"),
            (p_out.cast::<u8>(), su, "p_out"),
        ])?;
        if !n_out.is_null() {
            unsafe { *n_out = solver_ref.inner.raw().n };
        }
        if !p_out.is_null() {
            unsafe { *p_out = solver_ref.inner.raw().p };
        }
        Ok(())
    })
}

/// Solve the fixed-parameter QP/LP at `theta` (`[p]`), writing `z_out` (`[n]`), optional
/// `obj_out`, and optional `status_out` (`EMPQP_ONLINE_*`).
#[no_mangle]
pub unsafe extern "C" fn empqp_online_solver_solve_f64(
    solver: *const EmpqpOnlineSolver,
    theta: *const f64,
    z_out: *mut f64,
    obj_out: *mut f64,
    status_out: *mut i32,
) -> i32 {
    ffi_guard(|| {
        let solver_ref = unsafe { check_non_null(solver, "solver")? };
        let raw = solver_ref.inner.raw();
        let (n, p) = (raw.n, raw.p);

        check_no_overlap(theta, p, z_out, n, "theta", "z_out")?;
        check_no_overlap(theta, p, obj_out, 1, "theta", "obj_out")?;
        check_no_overlap(theta, p, status_out, 1, "theta", "status_out")?;
        check_no_overlap(z_out, n, obj_out, 1, "z_out", "obj_out")?;
        check_no_overlap(z_out, n, status_out, 1, "z_out", "status_out")?;
        check_no_overlap(obj_out, 1, status_out, 1, "obj_out", "status_out")?;

        let th_slice = unsafe { slice_from_raw(theta, p, "theta")? };
        check_all_finite(th_slice, "theta")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, n, "z_out")? };
        let obj_slot = if obj_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(obj_out, "obj_out")? })
        };
        let st_slot = if status_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(status_out, "status_out")? })
        };

        let (status, objective) = with_tls_workspace(|ws| {
            let (st, obj, _kkt, _iters) =
                solver_ref.inner.solve_at_warm_noalloc(th_slice, None, ws);
            if ws.z.len() == n {
                z_slice.copy_from_slice(&ws.z);
            } else {
                z_slice.fill(0.0);
            }
            (st, obj)
        });

        if let Some(slot) = obj_slot {
            *slot = objective;
        }
        if let Some(slot) = st_slot {
            *slot = online_status_to_code(status);
        }
        Ok(())
    })
}

/// Free an [`EmpqpOnlineSolver`] handle. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn empqp_online_solver_free(solver: *mut EmpqpOnlineSolver) {
    ffi_guard_void(|| {
        if !solver.is_null() {
            drop(unsafe { Box::from_raw(solver) });
        }
    });
}
