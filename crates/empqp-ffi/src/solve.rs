//! Offline explicit solver, `.empqpsol` I/O, solution introspection, and verifier FFI entry points.
//!
//! # Architectural Boundary
//! Wraps `empqp-offline` ([`solve_with_settings`], [`solve_with_sink`] with [`CountOnlySink`]),
//! `empqp-core` (`EMPQPSOL 1.0` serialization/deserialization), and `empqp-verify`
//! ([`verify_solution_with_config`]) behind a panic-safe, leak-free C99 ABI.

use std::ffi::c_char;
use std::mem::size_of;
use std::ptr;
use std::time::{Duration, Instant};

use empqp_core::types::{
    ExplicitSolution, OutputOptions, ResourceLimits, SolveDiagnostics, SolveSettings, SolveStatus,
    R_MIN,
};
use empqp_offline::{solve_with_settings, solve_with_sink, CountOnlySink};
use empqp_verify::{verify_solution_with_config, VerifyConfig};

use crate::error::{
    check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned, check_ptrs_disjoint,
    checked_mul_len, cstr_to_str, err_arg, err_null, ffi_guard, ffi_guard_void, slice_from_raw_mut,
    FfiResult, EMPQP_ERR_IO, EMPQP_ERR_OUT_OF_MEMORY, EMPQP_ERR_SOLVE_FAILED,
};
use crate::types::{
    problem_class_to_code, solve_status_to_code, verify_status_to_code, EmpqpProblem,
    EmpqpSolution, EmpqpSolveConfig, EmpqpSolveStats, EmpqpVerifyReport, EMPQP_SINK_COUNT_ONLY,
    EMPQP_SINK_FULL, EMPQP_SOL_HAS_DUALS, EMPQP_SOL_HAS_OUTPUT_MAP, EMPQP_SOL_HAS_PRIMAL_LAWS,
    EMPQP_SOL_HAS_VALUE_FN, EMPQP_VERIFY_NOT_RUN,
};

/// Return a default-initialized [`EmpqpSolveConfig`] (`radius = 1e-7`, `threads = 1`, `sink_mode = Full`).
#[no_mangle]
pub extern "C" fn empqp_solve_config_default() -> EmpqpSolveConfig {
    EmpqpSolveConfig::default()
}

fn resolve_threads(requested: u32) -> usize {
    if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64)
    } else {
        (requested as usize).clamp(1, 64)
    }
}

fn check_bool_flag(v: u32, name: &str) -> FfiResult<bool> {
    match v {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(err_arg(format!("`{name}` must be 0 or 1, got {v}"))),
    }
}

fn populate_stats_base(
    stats: &mut EmpqpSolveStats,
    n_regions: u64,
    n_halfspaces: u64,
    min_radius: f64,
    max_radius: f64,
    status: &SolveStatus,
    class: empqp_core::types::ProblemClass,
    diag: &SolveDiagnostics,
) {
    *stats = EmpqpSolveStats {
        n_regions,
        n_halfspaces,
        n_candidates_checked: diag.n_candidates_checked as u64,
        n_lp_calls: diag.n_lp_calls as u64,
        n_qr_protected: diag.n_qr_protected as u64,
        n_ray_rescues: diag.n_ray_rescues as u64,
        inward_probes: diag.inward_probes as u64,
        zero_vol_expanded: diag.zero_vol_expanded as u64,
        max_kkt_residual: diag.max_kkt_residual,
        solve_time_secs: diag.solve_time_secs,
        min_radius_norm: min_radius,
        max_radius_norm: max_radius,
        solve_status: solve_status_to_code(status),
        problem_class: problem_class_to_code(class),
        verify_status: EMPQP_VERIFY_NOT_RUN,
        verify_passed: -1,
    };
}

/// Solve an [`EmpqpProblem`] offline using `empqp-offline`.
///
/// - If `config` is `NULL`, uses [`empqp_solve_config_default()`].
/// - If `stats_out` is non-null, writes solve telemetry even when solve returns
///   `EMPQP_ERR_SOLVE_FAILED`.
/// - In `EMPQP_SINK_FULL` mode (`0`), `sol_out` must be non-null; on error `*sol_out` is set to
///   `NULL` (no handle leak).
/// - In `EMPQP_SINK_COUNT_ONLY` mode (`1`), `sol_out` may be `NULL` (if non-null, set to `NULL`).
#[no_mangle]
pub unsafe extern "C" fn empqp_solve_offline(
    prob: *const EmpqpProblem,
    config: *const EmpqpSolveConfig,
    stats_out: *mut EmpqpSolveStats,
    sol_out: *mut *mut EmpqpSolution,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(prob, 1, stats_out, 1, "prob", "stats_out")?;
        check_no_overlap(prob, 1, sol_out, 1, "prob", "sol_out")?;
        check_no_overlap(config, 1, stats_out, 1, "config", "stats_out")?;
        check_no_overlap(config, 1, sol_out, 1, "config", "sol_out")?;
        check_no_overlap(stats_out, 1, sol_out, 1, "stats_out", "sol_out")?;
        if !sol_out.is_null() {
            unsafe {
                *check_non_null_mut(sol_out, "sol_out")? = ptr::null_mut();
            }
        }
        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let cfg = if config.is_null() {
            EmpqpSolveConfig::default()
        } else {
            *unsafe { check_non_null(config, "config")? }
        };
        let stats_slot = if stats_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(stats_out, "stats_out")? })
        };

        if cfg.sink_mode != EMPQP_SINK_FULL && cfg.sink_mode != EMPQP_SINK_COUNT_ONLY {
            return Err(err_arg(format!(
                "invalid sink_mode {} (expected 0=Full or 1=CountOnly)",
                cfg.sink_mode
            )));
        }
        let verify_flag = check_bool_flag(cfg.verify_flag, "verify_flag")?;
        let compute_duals = check_bool_flag(cfg.compute_duals, "compute_duals")?;
        let compute_value_fn = check_bool_flag(cfg.compute_value_fn, "compute_value_fn")?;
        if cfg.reserved_flags != 0 {
            return Err(err_arg(format!(
                "invalid reserved_flags {} (must be 0)",
                cfg.reserved_flags
            )));
        }

        if cfg.sink_mode == EMPQP_SINK_FULL && sol_out.is_null() {
            return Err(err_null("sol_out"));
        }
        if cfg.sink_mode == EMPQP_SINK_COUNT_ONLY && verify_flag {
            return Err(err_arg(
                "verify_flag=1 is unsupported when sink_mode=EMPQP_SINK_COUNT_ONLY",
            ));
        }

        let min_norm_radius = if cfg.radius == 0.0 {
            R_MIN
        } else if cfg.radius.is_finite() && cfg.radius >= R_MIN {
            cfg.radius
        } else {
            return Err(err_arg(format!(
                "invalid radius {} (must be 0.0 or finite >= R_MIN={R_MIN})",
                cfg.radius
            )));
        };

        if !cfg.timeout_s.is_finite() || cfg.timeout_s < 0.0 || cfg.timeout_s > 1e12 {
            return Err(err_arg(format!(
                "invalid timeout_s {} (must be finite and in [0.0, 1e12])",
                cfg.timeout_s
            )));
        }
        let max_time_secs = if cfg.timeout_s > 0.0 {
            let dur = Duration::try_from_secs_f64(cfg.timeout_s)
                .map_err(|_| err_arg(format!("invalid timeout_s {}", cfg.timeout_s)))?;
            if Instant::now().checked_add(dur).is_none() {
                return Err(err_arg(format!(
                    "timeout_s {} exceeds platform clock range",
                    cfg.timeout_s
                )));
            }
            Some(cfg.timeout_s)
        } else {
            None
        };
        let max_memory_bytes = if cfg.max_mem_bytes > 0 {
            Some(
                usize::try_from(cfg.max_mem_bytes)
                    .map_err(|_| err_arg("max_mem_bytes exceeds usize"))?,
            )
        } else {
            None
        };
        let max_regions = if cfg.max_regions > 0 {
            Some(
                usize::try_from(cfg.max_regions)
                    .map_err(|_| err_arg("max_regions exceeds usize"))?,
            )
        } else {
            None
        };
        let decomp_budget = usize::try_from(cfg.decomp_budget)
            .map_err(|_| err_arg("decomp_budget exceeds usize"))?;
        let eff_threads = resolve_threads(cfg.threads);

        let settings = SolveSettings {
            min_norm_radius,
            threads: eff_threads,
            limits: ResourceLimits {
                max_regions,
                max_time_secs,
                max_memory_bytes,
            },
            output: OutputOptions {
                compute_primal_laws: cfg.sink_mode == EMPQP_SINK_FULL,
                compute_duals: cfg.sink_mode == EMPQP_SINK_FULL && compute_duals,
                compute_value_fn: cfg.sink_mode == EMPQP_SINK_FULL && compute_value_fn,
                output_map: if cfg.sink_mode == EMPQP_SINK_FULL {
                    prob_ref.output_map.clone()
                } else {
                    None
                },
            },
            decomp_budget,
        };
        settings
            .validate()
            .map_err(|st| err_arg(format!("invalid solve settings: {st}")))?;

        let t0 = Instant::now();
        let mut local_stats = EmpqpSolveStats::default();

        if cfg.sink_mode == EMPQP_SINK_COUNT_ONLY {
            let mut sink = CountOnlySink::new();
            let (status, class, diag) = solve_with_sink(&prob_ref.raw, &settings, &mut sink);
            let min_r = if sink.n_regions > 0 && sink.min_radius_norm.is_finite() {
                sink.min_radius_norm
            } else {
                0.0
            };
            populate_stats_base(
                &mut local_stats,
                sink.n_regions as u64,
                sink.total_halfspaces as u64,
                min_r,
                sink.max_radius_norm,
                &status,
                class,
                &diag,
            );
            if let Some(slot) = stats_slot {
                *slot = local_stats;
            }
            if status != SolveStatus::Solved {
                let code = if status == SolveStatus::MemoryLimitReached {
                    EMPQP_ERR_OUT_OF_MEMORY
                } else {
                    EMPQP_ERR_SOLVE_FAILED
                };
                return Err((
                    code,
                    format!("offline count-only solve terminated with status {status}"),
                ));
            }
            return Ok(());
        }

        // Full explicit solution mode.
        let sol = solve_with_settings(&prob_ref.raw, &settings);
        let (min_r, max_r) = if sol.cheb_radii_norm.is_empty() {
            (0.0, 0.0)
        } else {
            let mut mn = f64::INFINITY;
            let mut mx = 0.0f64;
            for &r in &sol.cheb_radii_norm {
                if r < mn {
                    mn = r;
                }
                if r > mx {
                    mx = r;
                }
            }
            (if mn.is_finite() { mn } else { 0.0 }, mx)
        };
        populate_stats_base(
            &mut local_stats,
            sol.n_regions as u64,
            sol.n_halfspaces() as u64,
            min_r,
            max_r,
            &sol.status,
            sol.problem_class,
            &sol.diagnostics,
        );

        if sol.status != SolveStatus::Solved {
            if let Some(slot) = stats_slot {
                *slot = local_stats;
            }
            let code = if sol.status == SolveStatus::MemoryLimitReached {
                EMPQP_ERR_OUT_OF_MEMORY
            } else {
                EMPQP_ERR_SOLVE_FAILED
            };
            return Err((
                code,
                format!("offline solve terminated with status {}", sol.status),
            ));
        }

        if verify_flag {
            let remaining_timeout =
                max_time_secs.map(|lim| (lim - t0.elapsed().as_secs_f64()).max(0.0));
            let vcfg = VerifyConfig {
                threads: eff_threads,
                max_time_secs: remaining_timeout,
                ..VerifyConfig::default()
            };
            let report = verify_solution_with_config(&prob_ref.raw, &sol, &vcfg);
            local_stats.verify_status = verify_status_to_code(report.status);
            local_stats.verify_passed = i32::from(report.passed);
            if !report.passed {
                if let Some(slot) = stats_slot {
                    *slot = local_stats;
                }
                let detail = report
                    .fail_reasons
                    .first()
                    .map(String::as_str)
                    .unwrap_or("verification failed");
                return Err((
                    EMPQP_ERR_SOLVE_FAILED,
                    format!("verification failed ({:?}): {detail}", report.status),
                ));
            }
        }

        if let Some(slot) = stats_slot {
            *slot = local_stats;
        }
        let raw_sol = Box::into_raw(Box::new(EmpqpSolution { inner: sol }));
        unsafe {
            *check_non_null_mut(sol_out, "sol_out")? = raw_sol;
        }
        Ok(())
    })
}

/// Serialize an [`EmpqpSolution`] to disk in official `EMPQPSOL 1.0` binary format (with CRC32).
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_save_file(
    sol: *const EmpqpSolution,
    path_utf8: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let path = unsafe { cstr_to_str(path_utf8, "path_utf8")? };
        sol_ref
            .inner
            .save_empqpsol(path)
            .map_err(|e| (EMPQP_ERR_IO, e))
    })
}

/// Deserialize an `EMPQPSOL 1.0` solution file from disk with full CRC32 and structural checks.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_load_file(
    path_utf8: *const c_char,
    out_sol: *mut *mut EmpqpSolution,
) -> i32 {
    ffi_guard(|| {
        unsafe {
            *check_non_null_mut(out_sol, "out_sol")? = ptr::null_mut();
        }

        let path = unsafe { cstr_to_str(path_utf8, "path_utf8")? };
        let sol = ExplicitSolution::load_empqpsol(path).map_err(|e| (EMPQP_ERR_IO, e))?;
        let raw_sol = Box::into_raw(Box::new(EmpqpSolution { inner: sol }));
        unsafe {
            *check_non_null_mut(out_sol, "out_sol")? = raw_sol;
        }
        Ok(())
    })
}

/// Query the number of critical regions in an [`EmpqpSolution`].
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_num_regions(
    sol: *const EmpqpSolution,
    out_n_regions: *mut u64,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(sol, 1, out_n_regions, 1, "sol", "out_n_regions")?;
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let out_slot = unsafe { check_non_null_mut(out_n_regions, "out_n_regions")? };
        *out_slot = sol_ref.inner.n_regions as u64;
        Ok(())
    })
}

/// Query dimensions of an [`EmpqpSolution`]. Each output pointer is optional (`NULL` skips it).
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_dims(
    sol: *const EmpqpSolution,
    n_out: *mut usize,
    m_out: *mut usize,
    p_out: *mut usize,
    ny_out: *mut usize,
    n_halfspaces_out: *mut u64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        check_opt_aligned(n_out, "n_out")?;
        check_opt_aligned(m_out, "m_out")?;
        check_opt_aligned(p_out, "p_out")?;
        check_opt_aligned(ny_out, "ny_out")?;
        check_opt_aligned(n_halfspaces_out, "n_halfspaces_out")?;
        let su = size_of::<usize>();
        check_ptrs_disjoint(&[
            (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            (n_out.cast::<u8>(), su, "n_out"),
            (m_out.cast::<u8>(), su, "m_out"),
            (p_out.cast::<u8>(), su, "p_out"),
            (ny_out.cast::<u8>(), su, "ny_out"),
            (
                n_halfspaces_out.cast::<u8>(),
                size_of::<u64>(),
                "n_halfspaces_out",
            ),
        ])?;
        if !n_out.is_null() {
            unsafe { *n_out = sol_ref.inner.n };
        }
        if !m_out.is_null() {
            unsafe { *m_out = sol_ref.inner.m };
        }
        if !p_out.is_null() {
            unsafe { *p_out = sol_ref.inner.p };
        }
        if !ny_out.is_null() {
            let ny = sol_ref
                .inner
                .aux
                .as_ref()
                .filter(|a| a.has_output_map)
                .map_or(0, |a| a.ny);
            unsafe { *ny_out = ny };
        }
        if !n_halfspaces_out.is_null() {
            unsafe { *n_halfspaces_out = sol_ref.inner.n_halfspaces() as u64 };
        }
        Ok(())
    })
}

/// Copy the primal affine feedback law `z*(theta) = F_z * theta + g_z` of region `region_idx`.
///
/// - `fz_out_opt`: optional row-major `[n * p]` buffer.
/// - `gz_out_opt`: optional `[n]` buffer.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_law_f64(
    sol: *const EmpqpSolution,
    region_idx: u64,
    fz_out_opt: *mut f64,
    gz_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        let (fz, gz) = sol_ref.inner.region_law(r).ok_or_else(|| {
            err_arg("solution does not store primal affine laws (compute_primal_laws=false)")
        })?;
        let np = checked_mul_len(sol_ref.inner.n, sol_ref.inner.p, "n * p")?;
        check_no_overlap(sol, 1, fz_out_opt, np, "sol", "fz_out_opt")?;
        check_no_overlap(sol, 1, gz_out_opt, sol_ref.inner.n, "sol", "gz_out_opt")?;
        if !fz_out_opt.is_null() && !gz_out_opt.is_null() {
            check_no_overlap(
                fz_out_opt,
                np,
                gz_out_opt,
                sol_ref.inner.n,
                "fz_out_opt",
                "gz_out_opt",
            )?;
        }
        // Validate both output buffers before mutating either.
        let fz_dst = if fz_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(fz_out_opt, np, "fz_out_opt")? })
        };
        let gz_dst = if gz_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(gz_out_opt, sol_ref.inner.n, "gz_out_opt")? })
        };
        if let Some(dst) = fz_dst {
            dst.copy_from_slice(fz);
        }
        if let Some(dst) = gz_dst {
            dst.copy_from_slice(gz);
        }
        Ok(())
    })
}

/// Query payload availability bitflags (`EMPQP_SOL_HAS_*`) on an [`EmpqpSolution`].
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_aux_flags(
    sol: *const EmpqpSolution,
    flags_out: *mut u32,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(sol, 1, flags_out, 1, "sol", "flags_out")?;
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let out_slot = unsafe { check_non_null_mut(flags_out, "flags_out")? };
        let mut flags = 0u32;
        if sol_ref.inner.has_primal_laws() {
            flags |= EMPQP_SOL_HAS_PRIMAL_LAWS;
        }
        if let Some(ref aux) = sol_ref.inner.aux {
            if aux.has_duals {
                flags |= EMPQP_SOL_HAS_DUALS;
            }
            if aux.has_value_fn {
                flags |= EMPQP_SOL_HAS_VALUE_FN;
            }
            if aux.has_output_map {
                flags |= EMPQP_SOL_HAS_OUTPUT_MAP;
            }
        }
        *out_slot = flags;
        Ok(())
    })
}

/// Copy the projected output affine law `y*(theta) = F_y * theta + g_y` of region `region_idx`.
///
/// - `fy_out_opt`: optional row-major `[ny * p]` buffer.
/// - `gy_out_opt`: optional `[ny]` buffer.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_output_law_f64(
    sol: *const EmpqpSolution,
    region_idx: u64,
    fy_out_opt: *mut f64,
    gy_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        let aux = sol_ref
            .inner
            .aux
            .as_ref()
            .filter(|a| a.has_output_map && a.ny > 0)
            .ok_or_else(|| err_arg("solution does not store output map laws"))?;
        let p = sol_ref.inner.p;
        let ny = aux.ny;
        let f_stride = checked_mul_len(ny, p, "ny * p")?;
        let f_start = checked_mul_len(r, f_stride, "region_idx * ny * p")?;
        let g_start = checked_mul_len(r, ny, "region_idx * ny")?;
        let f_end = f_start
            .checked_add(f_stride)
            .ok_or_else(|| err_arg("output law offset overflow"))?;
        let g_end = g_start
            .checked_add(ny)
            .ok_or_else(|| err_arg("output law offset overflow"))?;
        if f_end > aux.out_f.len() || g_end > aux.out_g.len() {
            return Err(err_arg("malformed output map buffers in solution"));
        }
        check_no_overlap(sol, 1, fy_out_opt, f_stride, "sol", "fy_out_opt")?;
        check_no_overlap(sol, 1, gy_out_opt, ny, "sol", "gy_out_opt")?;
        if !fy_out_opt.is_null() && !gy_out_opt.is_null() {
            check_no_overlap(
                fy_out_opt,
                f_stride,
                gy_out_opt,
                ny,
                "fy_out_opt",
                "gy_out_opt",
            )?;
        }
        let fy_dst = if fy_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(fy_out_opt, f_stride, "fy_out_opt")? })
        };
        let gy_dst = if gy_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(gy_out_opt, ny, "gy_out_opt")? })
        };
        if let Some(dst) = fy_dst {
            dst.copy_from_slice(&aux.out_f[f_start..f_end]);
        }
        if let Some(dst) = gy_dst {
            dst.copy_from_slice(&aux.out_g[g_start..g_end]);
        }
        Ok(())
    })
}

/// Query active dual count and optional dual affine laws `lambda_A*(theta) = F_lam * theta + g_lam`
/// of region `region_idx`.
///
/// - `n_duals_out`: required non-null pointer receiving `k` (number of active dual rows).
/// - `indices_out_opt`: optional `[k]` constraint indices (`uint32_t`).
/// - `f_lam_out_opt`: optional row-major `[k * p]` buffer (`double`).
/// - `g_lam_out_opt`: optional `[k]` buffer (`double`).
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_duals_f64(
    sol: *const EmpqpSolution,
    region_idx: u64,
    n_duals_out: *mut usize,
    indices_out_opt: *mut u32,
    f_lam_out_opt: *mut f64,
    g_lam_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        if n_duals_out.is_null() {
            return Err(err_null("n_duals_out"));
        }
        check_opt_aligned(n_duals_out, "n_duals_out")?;
        check_no_overlap(sol, 1, n_duals_out, 1, "sol", "n_duals_out")?;
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        let aux = sol_ref
            .inner
            .aux
            .as_ref()
            .filter(|a| a.has_duals)
            .ok_or_else(|| err_arg("solution does not store active dual affine laws"))?;
        if r + 1 >= aux.dual_offsets.len() {
            return Err(err_arg("malformed dual_offsets in solution"));
        }
        let d0 = usize::try_from(aux.dual_offsets[r])
            .map_err(|_| err_arg("dual offset exceeds platform usize"))?;
        let d1 = usize::try_from(aux.dual_offsets[r + 1])
            .map_err(|_| err_arg("dual offset exceeds platform usize"))?;
        if d1 < d0 || d1 > aux.dual_indices.len() || d1 > aux.dual_g.len() {
            return Err(err_arg("malformed dual slice bounds in solution"));
        }
        let k = d1 - d0;
        let p = sol_ref.inner.p;
        let kp = checked_mul_len(k, p, "k * p")?;
        let f0 = checked_mul_len(d0, p, "d0 * p")?;
        let f1 = checked_mul_len(d1, p, "d1 * p")?;
        if f1 > aux.dual_f.len() {
            return Err(err_arg("malformed dual_f buffer in solution"));
        }

        // Check overlap across all non-null output pointers before mutating any buffer.
        check_no_overlap(sol, 1, indices_out_opt, k, "sol", "indices_out_opt")?;
        check_no_overlap(sol, 1, f_lam_out_opt, kp, "sol", "f_lam_out_opt")?;
        check_no_overlap(sol, 1, g_lam_out_opt, k, "sol", "g_lam_out_opt")?;
        if !indices_out_opt.is_null() {
            check_no_overlap(
                n_duals_out,
                1,
                indices_out_opt,
                k,
                "n_duals_out",
                "indices_out_opt",
            )?;
        }
        if !f_lam_out_opt.is_null() {
            check_no_overlap(
                n_duals_out,
                1,
                f_lam_out_opt,
                kp,
                "n_duals_out",
                "f_lam_out_opt",
            )?;
            if !indices_out_opt.is_null() {
                check_no_overlap(
                    indices_out_opt,
                    k,
                    f_lam_out_opt,
                    kp,
                    "indices_out_opt",
                    "f_lam_out_opt",
                )?;
            }
        }
        if !g_lam_out_opt.is_null() {
            check_no_overlap(
                n_duals_out,
                1,
                g_lam_out_opt,
                k,
                "n_duals_out",
                "g_lam_out_opt",
            )?;
            if !indices_out_opt.is_null() {
                check_no_overlap(
                    indices_out_opt,
                    k,
                    g_lam_out_opt,
                    k,
                    "indices_out_opt",
                    "g_lam_out_opt",
                )?;
            }
            if !f_lam_out_opt.is_null() {
                check_no_overlap(
                    f_lam_out_opt,
                    kp,
                    g_lam_out_opt,
                    k,
                    "f_lam_out_opt",
                    "g_lam_out_opt",
                )?;
            }
        }

        let n_slot = unsafe { check_non_null_mut(n_duals_out, "n_duals_out")? };
        let idx_dst = if indices_out_opt.is_null() || k == 0 {
            if !indices_out_opt.is_null() {
                check_opt_aligned(indices_out_opt, "indices_out_opt")?;
            }
            None
        } else {
            Some(unsafe { slice_from_raw_mut(indices_out_opt, k, "indices_out_opt")? })
        };
        let fl_dst = if f_lam_out_opt.is_null() || kp == 0 {
            if !f_lam_out_opt.is_null() {
                check_opt_aligned(f_lam_out_opt, "f_lam_out_opt")?;
            }
            None
        } else {
            Some(unsafe { slice_from_raw_mut(f_lam_out_opt, kp, "f_lam_out_opt")? })
        };
        let gl_dst = if g_lam_out_opt.is_null() || k == 0 {
            if !g_lam_out_opt.is_null() {
                check_opt_aligned(g_lam_out_opt, "g_lam_out_opt")?;
            }
            None
        } else {
            Some(unsafe { slice_from_raw_mut(g_lam_out_opt, k, "g_lam_out_opt")? })
        };

        *n_slot = k;
        if let Some(dst) = idx_dst {
            dst.copy_from_slice(&aux.dual_indices[d0..d1]);
        }
        if let Some(dst) = fl_dst {
            dst.copy_from_slice(&aux.dual_f[f0..f1]);
        }
        if let Some(dst) = gl_dst {
            dst.copy_from_slice(&aux.dual_g[d0..d1]);
        }
        Ok(())
    })
}

/// Copy the piecewise-quadratic value function `V*(theta) = 0.5 theta^T Q_R theta + c_R^T theta + d_R`
/// of region `region_idx`.
///
/// - `q_out_opt`: optional row-major symmetric `[p * p]` buffer (`double`).
/// - `c_out_opt`: optional `[p]` buffer (`double`).
/// - `d_out_opt`: optional scalar pointer (`double *`).
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_value_fn_f64(
    sol: *const EmpqpSolution,
    region_idx: u64,
    q_out_opt: *mut f64,
    c_out_opt: *mut f64,
    d_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        let aux = sol_ref
            .inner
            .aux
            .as_ref()
            .filter(|a| a.has_value_fn)
            .ok_or_else(|| {
                err_arg("solution does not store piecewise-quadratic value functions")
            })?;
        let p = sol_ref.inner.p;
        let pp = checked_mul_len(p, p, "p * p")?;
        let q_start = checked_mul_len(r, pp, "region_idx * p * p")?;
        let c_start = checked_mul_len(r, p, "region_idx * p")?;
        let q_end = q_start
            .checked_add(pp)
            .ok_or_else(|| err_arg("value_fn offset overflow"))?;
        let c_end = c_start
            .checked_add(p)
            .ok_or_else(|| err_arg("value_fn offset overflow"))?;
        if q_end > aux.val_q.len() || c_end > aux.val_c.len() || r >= aux.val_d.len() {
            return Err(err_arg("malformed value_fn buffers in solution"));
        }

        check_no_overlap(sol, 1, q_out_opt, pp, "sol", "q_out_opt")?;
        check_no_overlap(sol, 1, c_out_opt, p, "sol", "c_out_opt")?;
        check_no_overlap(sol, 1, d_out_opt, 1, "sol", "d_out_opt")?;
        if !q_out_opt.is_null() && !c_out_opt.is_null() {
            check_no_overlap(q_out_opt, pp, c_out_opt, p, "q_out_opt", "c_out_opt")?;
        }
        if !q_out_opt.is_null() && !d_out_opt.is_null() {
            check_no_overlap(q_out_opt, pp, d_out_opt, 1, "q_out_opt", "d_out_opt")?;
        }
        if !c_out_opt.is_null() && !d_out_opt.is_null() {
            check_no_overlap(c_out_opt, p, d_out_opt, 1, "c_out_opt", "d_out_opt")?;
        }

        let q_dst = if q_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(q_out_opt, pp, "q_out_opt")? })
        };
        let c_dst = if c_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(c_out_opt, p, "c_out_opt")? })
        };
        let d_dst = if d_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(d_out_opt, "d_out_opt")? })
        };

        if let Some(dst) = q_dst {
            dst.copy_from_slice(&aux.val_q[q_start..q_end]);
        }
        if let Some(dst) = c_dst {
            dst.copy_from_slice(&aux.val_c[c_start..c_end]);
        }
        if let Some(dst) = d_dst {
            *dst = aux.val_d[r];
        }
        Ok(())
    })
}

/// Free an [`EmpqpSolution`] handle. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_free(sol: *mut EmpqpSolution) {
    ffi_guard_void(|| {
        if !sol.is_null() {
            drop(unsafe { Box::from_raw(sol) });
        }
    });
}

/// Run the independent verifier (`empqp-verify`) on `sol` against `prob`.
///
/// Returns `EMPQP_OK` whenever verification executed cleanly; inspect `report_out->passed`
/// (`1` = pass, `0` = fail) and `report_out->status` for the audit verdict.
#[no_mangle]
pub unsafe extern "C" fn empqp_verify_solution(
    prob: *const EmpqpProblem,
    sol: *const EmpqpSolution,
    threads: u32,
    report_out: *mut EmpqpVerifyReport,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(prob, 1, report_out, 1, "prob", "report_out")?;
        check_no_overlap(sol, 1, report_out, 1, "sol", "report_out")?;
        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let rep_slot = unsafe { check_non_null_mut(report_out, "report_out")? };
        let cfg = VerifyConfig {
            threads: resolve_threads(threads),
            ..VerifyConfig::default()
        };
        let report = verify_solution_with_config(&prob_ref.raw, &sol_ref.inner, &cfg);
        *rep_slot = EmpqpVerifyReport::from(&report);
        Ok(())
    })
}
