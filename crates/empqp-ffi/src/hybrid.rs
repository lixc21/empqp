//! Semi-explicit Top-K `HybridEvaluator` FFI entry points (`hybrid`).
//!
//! # Architectural Boundary
//! Exposes [`empqp_online::HybridEvaluator`] (Top-K explicit Tøndel-OHDD fast path + authorized
//! active-set warm-start via Apollonius KD-tree + zero-trust exact `OnlineSolver` fallback) behind
//! a thread-safe, panic-safe, zero-padding C99 ABI supporting single, parallel-batch, and
//! sequential trajectory-chained evaluation.

use std::cell::RefCell;
use std::mem::size_of;
use std::ptr;

use empqp_core::types::EvalStatus;
use empqp_online::{HybridEvaluator, HybridMemoryReport, HybridPath, HybridWorkspace};

use crate::error::{
    check_all_finite, check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned,
    check_ptrs_disjoint, check_rw_disjoint, checked_byte_len, checked_mul_len, err_arg, ffi_guard,
    ffi_guard_void, slice_from_raw, slice_from_raw_mut,
};
use crate::types::{
    eval_status_to_code, hybrid_path_to_code, precision_from_code, topk_ranking_from_code,
    EmpqpProblem, EmpqpSolution, EMPQP_REGION_NONE,
};

const HYBRID_BATCH_TILE: usize = 512;
const HYBRID_WORKER_STACK_BYTES: usize = 4 * 1024 * 1024;

/// Opaque handle owning a [`HybridEvaluator`].
pub struct EmpqpHybridEvaluator {
    pub(crate) inner: HybridEvaluator,
}

/// Transparent RAM accounting mirrored from [`HybridMemoryReport`].
///
/// Layout: 40 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EmpqpHybridMemoryReport {
    pub top_k_regions: u64,
    pub explicit_solution_bytes: u64,
    pub bsp_index_bytes: u64,
    pub nn_hint_bytes: u64,
    pub total_table_bytes: u64,
}

impl From<HybridMemoryReport> for EmpqpHybridMemoryReport {
    fn from(r: HybridMemoryReport) -> Self {
        Self {
            top_k_regions: r.top_k_regions as u64,
            explicit_solution_bytes: r.explicit_solution_bytes as u64,
            bsp_index_bytes: r.bsp_index_bytes as u64,
            nn_hint_bytes: r.nn_hint_bytes as u64,
            total_table_bytes: r.total_table_bytes as u64,
        }
    }
}

thread_local! {
    static TLS_HYBRID_WORKSPACE: RefCell<HybridWorkspace> = RefCell::new(HybridWorkspace::default());
}

fn with_tls_hybrid_workspace<R>(f: impl FnOnce(&mut HybridWorkspace) -> R) -> R {
    let mut f_opt = Some(f);
    match TLS_HYBRID_WORKSPACE.try_with(|cell| {
        let func = f_opt.take().unwrap();
        if let Ok(mut ws) = cell.try_borrow_mut() {
            func(&mut ws)
        } else {
            let mut tmp = HybridWorkspace::default();
            func(&mut tmp)
        }
    }) {
        Ok(res) => res,
        Err(_) => {
            let func = f_opt.take().unwrap();
            let mut tmp = HybridWorkspace::default();
            func(&mut tmp)
        }
    }
}

fn resolve_hybrid_threads(requested: u32, n_batch: usize) -> usize {
    const MIN_PER_THREAD: usize = 64;
    let req = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64)
    } else {
        (requested as usize).clamp(1, 64)
    };
    if req <= 1 || n_batch < 2 * MIN_PER_THREAD {
        1
    } else {
        req.min((n_batch / MIN_PER_THREAD).max(1))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_hybrid_chunk_tiled(
    hybrid: &HybridEvaluator,
    thetas: &[f64],
    z_out: &mut [f64],
    mut paths_out: Option<&mut [i32]>,
    mut st_out: Option<&mut [i32]>,
    mut reg_out: Option<&mut [u32]>,
    mut iters_out: Option<&mut [u32]>,
    trajectory: bool,
    ws: &mut HybridWorkspace,
) {
    let raw = hybrid.online_solver().raw();
    let (n, p) = (raw.n, raw.p);
    let n_chunk = thetas.len() / p;
    let mut path_tile = [HybridPath::OutOfDomain; HYBRID_BATCH_TILE];
    let mut st_tile = [EvalStatus::OutOfDomain; HYBRID_BATCH_TILE];

    let mut base = 0usize;
    while base < n_chunk {
        let tlen = (n_chunk - base).min(HYBRID_BATCH_TILE);
        let th_t = &thetas[base * p..(base + tlen) * p];
        let z_t = &mut z_out[base * n..(base + tlen) * n];
        let p_t = &mut path_tile[..tlen];
        let s_t = &mut st_tile[..tlen];
        let reg_t = reg_out.as_deref_mut().map(|r| &mut r[base..base + tlen]);
        let it_t = iters_out
            .as_deref_mut()
            .map(|it| &mut it[base..base + tlen]);

        if trajectory {
            hybrid.eval_trajectory_into(th_t, z_t, p_t, s_t, reg_t, it_t, ws);
        } else {
            hybrid.eval_batch_into(th_t, z_t, p_t, s_t, reg_t, it_t, ws);
        }

        if let Some(dst) = paths_out.as_deref_mut() {
            let dst_t = &mut dst[base..base + tlen];
            for q in 0..tlen {
                dst_t[q] = hybrid_path_to_code(p_t[q]);
            }
        }
        if let Some(dst) = st_out.as_deref_mut() {
            let dst_t = &mut dst[base..base + tlen];
            for q in 0..tlen {
                dst_t[q] = eval_status_to_code(s_t[q]);
            }
        }
        base += tlen;
    }
}

/// Construct an [`EmpqpHybridEvaluator`] selecting Top-`top_k` regions from `sol` under `ranking`
/// (`EMPQP_TOPK_*`) and numerical `precision` (`EMPQP_PRECISION_*`).
#[no_mangle]
pub unsafe extern "C" fn empqp_hybrid_new(
    sol: *const EmpqpSolution,
    prob: *const EmpqpProblem,
    top_k: usize,
    ranking: i32,
    precision: i32,
    out_hybrid: *mut *mut EmpqpHybridEvaluator,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(sol, 1, out_hybrid, 1, "sol", "out_hybrid")?;
        check_no_overlap(prob, 1, out_hybrid, 1, "prob", "out_hybrid")?;
        unsafe {
            *check_non_null_mut(out_hybrid, "out_hybrid")? = ptr::null_mut();
        }

        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let rank = topk_ranking_from_code(ranking)
            .ok_or_else(|| err_arg(format!("invalid ranking {ranking} (expected 0..=3)")))?;
        let prec = precision_from_code(precision)
            .ok_or_else(|| err_arg(format!("invalid precision {precision} (expected 0..=2)")))?;

        let hybrid = HybridEvaluator::from_top_k_solution_with_ranking(
            &sol_ref.inner,
            &prob_ref.raw,
            top_k,
            rank,
        )
        .map_err(err_arg)?
        .with_precision(prec);

        let out_slot = unsafe { check_non_null_mut(out_hybrid, "out_hybrid")? };
        *out_slot = Box::into_raw(Box::new(EmpqpHybridEvaluator { inner: hybrid }));
        Ok(())
    })
}

/// Query `(n, m, p, top_k)` dimensions of an [`EmpqpHybridEvaluator`]. Output pointers are optional.
#[no_mangle]
pub unsafe extern "C" fn empqp_hybrid_dims(
    hybrid: *const EmpqpHybridEvaluator,
    n_out: *mut usize,
    m_out: *mut usize,
    p_out: *mut usize,
    top_k_out: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let h_ref = unsafe { check_non_null(hybrid, "hybrid")? };
        check_opt_aligned(n_out, "n_out")?;
        check_opt_aligned(m_out, "m_out")?;
        check_opt_aligned(p_out, "p_out")?;
        check_opt_aligned(top_k_out, "top_k_out")?;
        let su = size_of::<usize>();
        check_ptrs_disjoint(&[
            (
                hybrid.cast::<u8>(),
                size_of::<EmpqpHybridEvaluator>(),
                "hybrid",
            ),
            (n_out.cast::<u8>(), su, "n_out"),
            (m_out.cast::<u8>(), su, "m_out"),
            (p_out.cast::<u8>(), su, "p_out"),
            (top_k_out.cast::<u8>(), su, "top_k_out"),
        ])?;
        let raw = h_ref.inner.online_solver().raw();
        if !n_out.is_null() {
            unsafe { *n_out = raw.n };
        }
        if !m_out.is_null() {
            unsafe { *m_out = raw.m };
        }
        if !p_out.is_null() {
            unsafe { *p_out = raw.p };
        }
        if !top_k_out.is_null() {
            unsafe { *top_k_out = h_ref.inner.top_k_count() };
        }
        Ok(())
    })
}

/// Copy transparent RAM accounting from `hybrid` into `report_out`.
#[no_mangle]
pub unsafe extern "C" fn empqp_hybrid_memory_report(
    hybrid: *const EmpqpHybridEvaluator,
    report_out: *mut EmpqpHybridMemoryReport,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(hybrid, 1, report_out, 1, "hybrid", "report_out")?;
        let h_ref = unsafe { check_non_null(hybrid, "hybrid")? };
        let rep_slot = unsafe { check_non_null_mut(report_out, "report_out")? };
        *rep_slot = EmpqpHybridMemoryReport::from(h_ref.inner.memory_report());
        Ok(())
    })
}

/// Evaluate a single independent parameter vector `theta` (`[p]`) into `z_out` (`[n]`).
///
/// All scalar telemetry output pointers (`path_out_opt`, `status_out_opt`, `region_id_out_opt`,
/// `iters_out_opt`, `obj_out_opt`, `kkt_out_opt`) are optional (`NULL` skips).
/// Thread-safe across concurrent callers sharing the same `const EmpqpHybridEvaluator*`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_hybrid_eval_single_f64(
    hybrid: *const EmpqpHybridEvaluator,
    theta: *const f64,
    z_out: *mut f64,
    path_out_opt: *mut i32,
    status_out_opt: *mut i32,
    region_id_out_opt: *mut u32,
    iters_out_opt: *mut u32,
    obj_out_opt: *mut f64,
    kkt_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let h_ref = unsafe { check_non_null(hybrid, "hybrid")? };
        let raw = h_ref.inner.online_solver().raw();
        let (n, p) = (raw.n, raw.p);

        check_rw_disjoint(
            &[
                (
                    hybrid.cast::<u8>(),
                    size_of::<EmpqpHybridEvaluator>(),
                    "hybrid",
                ),
                (
                    theta.cast::<u8>(),
                    checked_byte_len::<f64>(p, "theta")?,
                    "theta",
                ),
            ],
            &[
                (
                    z_out.cast::<u8>(),
                    checked_byte_len::<f64>(n, "z_out")?,
                    "z_out",
                ),
                (path_out_opt.cast::<u8>(), size_of::<i32>(), "path_out_opt"),
                (
                    status_out_opt.cast::<u8>(),
                    size_of::<i32>(),
                    "status_out_opt",
                ),
                (
                    region_id_out_opt.cast::<u8>(),
                    size_of::<u32>(),
                    "region_id_out_opt",
                ),
                (
                    iters_out_opt.cast::<u8>(),
                    size_of::<u32>(),
                    "iters_out_opt",
                ),
                (obj_out_opt.cast::<u8>(), size_of::<f64>(), "obj_out_opt"),
                (kkt_out_opt.cast::<u8>(), size_of::<f64>(), "kkt_out_opt"),
            ],
        )?;

        let th_slice = unsafe { slice_from_raw(theta, p, "theta")? };
        check_all_finite(th_slice, "theta")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, n, "z_out")? };
        let path_slot = if path_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(path_out_opt, "path_out_opt")? })
        };
        let st_slot = if status_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(status_out_opt, "status_out_opt")? })
        };
        let rid_slot = if region_id_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(region_id_out_opt, "region_id_out_opt")? })
        };
        let it_slot = if iters_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(iters_out_opt, "iters_out_opt")? })
        };
        let obj_slot = if obj_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(obj_out_opt, "obj_out_opt")? })
        };
        let kkt_slot = if kkt_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(kkt_out_opt, "kkt_out_opt")? })
        };

        let out =
            with_tls_hybrid_workspace(|ws| h_ref.inner.eval_single_into(th_slice, z_slice, ws));

        if let Some(slot) = path_slot {
            *slot = hybrid_path_to_code(out.path);
        }
        if let Some(slot) = st_slot {
            *slot = eval_status_to_code(out.status);
        }
        if let Some(slot) = rid_slot {
            *slot = out
                .region_idx
                .and_then(|r| u32::try_from(r).ok())
                .unwrap_or(EMPQP_REGION_NONE);
        }
        if let Some(slot) = it_slot {
            *slot = u32::try_from(out.iterations).unwrap_or(u32::MAX);
        }
        if let Some(slot) = obj_slot {
            *slot = out.objective;
        }
        if let Some(slot) = kkt_slot {
            *slot = out.kkt_residual;
        }
        Ok(())
    })
}

/// Evaluate a row-major batch of independent queries `thetas_row_major` (`[n_batch * p]`) with
/// optional `std::thread::scope` parallelism (`threads == 0` auto-detects cores).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_hybrid_eval_batch_f64(
    hybrid: *const EmpqpHybridEvaluator,
    thetas_row_major: *const f64,
    n_batch: usize,
    threads: u32,
    z_out: *mut f64,
    paths_out_opt: *mut i32,
    status_out_opt: *mut i32,
    region_ids_out_opt: *mut u32,
    iters_out_opt: *mut u32,
) -> i32 {
    ffi_guard(|| {
        let h_ref = unsafe { check_non_null(hybrid, "hybrid")? };
        if n_batch == 0 {
            return Ok(());
        }
        let raw = h_ref.inner.online_solver().raw();
        let (n, p) = (raw.n, raw.p);
        let th_len = checked_mul_len(n_batch, p, "n_batch * p")?;
        let z_len = checked_mul_len(n_batch, n, "n_batch * n")?;

        check_rw_disjoint(
            &[
                (
                    hybrid.cast::<u8>(),
                    size_of::<EmpqpHybridEvaluator>(),
                    "hybrid",
                ),
                (
                    thetas_row_major.cast::<u8>(),
                    checked_byte_len::<f64>(th_len, "thetas_row_major")?,
                    "thetas_row_major",
                ),
            ],
            &[
                (
                    z_out.cast::<u8>(),
                    checked_byte_len::<f64>(z_len, "z_out")?,
                    "z_out",
                ),
                (
                    paths_out_opt.cast::<u8>(),
                    if paths_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<i32>(n_batch, "paths_out_opt")?
                    },
                    "paths_out_opt",
                ),
                (
                    status_out_opt.cast::<u8>(),
                    if status_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<i32>(n_batch, "status_out_opt")?
                    },
                    "status_out_opt",
                ),
                (
                    region_ids_out_opt.cast::<u8>(),
                    if region_ids_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<u32>(n_batch, "region_ids_out_opt")?
                    },
                    "region_ids_out_opt",
                ),
                (
                    iters_out_opt.cast::<u8>(),
                    if iters_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<u32>(n_batch, "iters_out_opt")?
                    },
                    "iters_out_opt",
                ),
            ],
        )?;

        let thetas = unsafe { slice_from_raw(thetas_row_major, th_len, "thetas_row_major")? };
        check_all_finite(thetas, "thetas_row_major")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, z_len, "z_out")? };
        let path_slice = if paths_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(paths_out_opt, n_batch, "paths_out_opt")? })
        };
        let st_slice = if status_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(status_out_opt, n_batch, "status_out_opt")? })
        };
        let reg_slice = if region_ids_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(region_ids_out_opt, n_batch, "region_ids_out_opt")? })
        };
        let it_slice = if iters_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(iters_out_opt, n_batch, "iters_out_opt")? })
        };

        let eff_threads = resolve_hybrid_threads(threads, n_batch);
        if eff_threads <= 1 {
            with_tls_hybrid_workspace(|ws| {
                eval_hybrid_chunk_tiled(
                    &h_ref.inner,
                    thetas,
                    z_slice,
                    path_slice,
                    st_slice,
                    reg_slice,
                    it_slice,
                    false,
                    ws,
                );
            });
            return Ok(());
        }

        let chunk_q = n_batch.div_ceil(eff_threads);
        std::thread::scope(|scope| {
            let mut rem_th = thetas;
            let mut rem_z = z_slice;
            let mut rem_p = path_slice;
            let mut rem_s = st_slice;
            let mut rem_r = reg_slice;
            let mut rem_it = it_slice;
            let mut handles = Vec::with_capacity(eff_threads.saturating_sub(1));
            while !rem_th.is_empty() {
                let rem_q = rem_th.len() / p;
                let take = chunk_q.min(rem_q);
                let (th_h, th_t) = rem_th.split_at(take * p);
                let (z_h, z_t) = rem_z.split_at_mut(take * n);
                let p_h = match rem_p {
                    Some(sl) => {
                        let (a, b) = sl.split_at_mut(take);
                        rem_p = Some(b);
                        Some(a)
                    }
                    None => None,
                };
                let s_h = match rem_s {
                    Some(sl) => {
                        let (a, b) = sl.split_at_mut(take);
                        rem_s = Some(b);
                        Some(a)
                    }
                    None => None,
                };
                let r_h = match rem_r {
                    Some(sl) => {
                        let (a, b) = sl.split_at_mut(take);
                        rem_r = Some(b);
                        Some(a)
                    }
                    None => None,
                };
                let it_h = match rem_it {
                    Some(sl) => {
                        let (a, b) = sl.split_at_mut(take);
                        rem_it = Some(b);
                        Some(a)
                    }
                    None => None,
                };
                rem_th = th_t;
                rem_z = z_t;
                if rem_th.is_empty() {
                    with_tls_hybrid_workspace(|ws| {
                        eval_hybrid_chunk_tiled(
                            &h_ref.inner,
                            th_h,
                            z_h,
                            p_h,
                            s_h,
                            r_h,
                            it_h,
                            false,
                            ws,
                        );
                    });
                } else {
                    let h_inner = &h_ref.inner;
                    let handle = std::thread::Builder::new()
                        .stack_size(HYBRID_WORKER_STACK_BYTES)
                        .spawn_scoped(scope, move || {
                            let mut ws = h_inner.new_workspace();
                            eval_hybrid_chunk_tiled(
                                h_inner, th_h, z_h, p_h, s_h, r_h, it_h, false, &mut ws,
                            );
                        })
                        .expect("failed to spawn empqp hybrid batch worker thread");
                    handles.push(handle);
                }
            }
            for h in handles {
                if let Err(payload) = h.join() {
                    std::panic::resume_unwind(payload);
                }
            }
        });
        Ok(())
    })
}

/// Evaluate a sequential trajectory `thetas_row_major` (`[n_steps * p]`), chaining both
/// Stage-1 region locality and Stage-2 active-set warm starts across consecutive time steps.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_hybrid_eval_trajectory_f64(
    hybrid: *const EmpqpHybridEvaluator,
    thetas_row_major: *const f64,
    n_steps: usize,
    z_out: *mut f64,
    paths_out_opt: *mut i32,
    status_out_opt: *mut i32,
    region_ids_out_opt: *mut u32,
    iters_out_opt: *mut u32,
) -> i32 {
    ffi_guard(|| {
        let h_ref = unsafe { check_non_null(hybrid, "hybrid")? };
        if n_steps == 0 {
            return Ok(());
        }
        let raw = h_ref.inner.online_solver().raw();
        let (n, p) = (raw.n, raw.p);
        let th_len = checked_mul_len(n_steps, p, "n_steps * p")?;
        let z_len = checked_mul_len(n_steps, n, "n_steps * n")?;

        check_rw_disjoint(
            &[
                (
                    hybrid.cast::<u8>(),
                    size_of::<EmpqpHybridEvaluator>(),
                    "hybrid",
                ),
                (
                    thetas_row_major.cast::<u8>(),
                    checked_byte_len::<f64>(th_len, "thetas_row_major")?,
                    "thetas_row_major",
                ),
            ],
            &[
                (
                    z_out.cast::<u8>(),
                    checked_byte_len::<f64>(z_len, "z_out")?,
                    "z_out",
                ),
                (
                    paths_out_opt.cast::<u8>(),
                    if paths_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<i32>(n_steps, "paths_out_opt")?
                    },
                    "paths_out_opt",
                ),
                (
                    status_out_opt.cast::<u8>(),
                    if status_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<i32>(n_steps, "status_out_opt")?
                    },
                    "status_out_opt",
                ),
                (
                    region_ids_out_opt.cast::<u8>(),
                    if region_ids_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<u32>(n_steps, "region_ids_out_opt")?
                    },
                    "region_ids_out_opt",
                ),
                (
                    iters_out_opt.cast::<u8>(),
                    if iters_out_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<u32>(n_steps, "iters_out_opt")?
                    },
                    "iters_out_opt",
                ),
            ],
        )?;

        let thetas = unsafe { slice_from_raw(thetas_row_major, th_len, "thetas_row_major")? };
        check_all_finite(thetas, "thetas_row_major")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, z_len, "z_out")? };
        let path_slice = if paths_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(paths_out_opt, n_steps, "paths_out_opt")? })
        };
        let st_slice = if status_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(status_out_opt, n_steps, "status_out_opt")? })
        };
        let reg_slice = if region_ids_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(region_ids_out_opt, n_steps, "region_ids_out_opt")? })
        };
        let it_slice = if iters_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(iters_out_opt, n_steps, "iters_out_opt")? })
        };

        with_tls_hybrid_workspace(|ws| {
            ws.reset_trajectory();
            eval_hybrid_chunk_tiled(
                &h_ref.inner,
                thetas,
                z_slice,
                path_slice,
                st_slice,
                reg_slice,
                it_slice,
                true,
                ws,
            );
        });
        Ok(())
    })
}

/// Free an [`EmpqpHybridEvaluator`] handle. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn empqp_hybrid_free(hybrid: *mut EmpqpHybridEvaluator) {
    ffi_guard_void(|| {
        if !hybrid.is_null() {
            drop(unsafe { Box::from_raw(hybrid) });
        }
    });
}
