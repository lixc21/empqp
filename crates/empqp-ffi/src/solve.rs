//! Offline explicit solver, `.empqpsol` I/O, solution introspection, and verifier FFI entry points.
//!
//! # Architectural Boundary
//! Wraps `empqp-offline` ([`solve_with_settings`], [`solve_with_sink`] with [`CountOnlySink`]),
//! `empqp-core` (`EMPQPSOL 1.0` serialization/deserialization), and `empqp-verify`
//! ([`verify_solution_with_config`]) behind a panic-safe, leak-free C99 ABI.

use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::ptr;
use std::time::{Duration, Instant};

use empqp_core::types::{
    ExplicitSolution, OutputOptions, ProblemClass, RegionSink, RegionView, ResourceLimits,
    SolveDiagnostics, SolveSettings, SolveStatus, R_MIN, R_MIN_FLOOR,
};
use empqp_offline::{
    solve_with_settings, solve_with_sink, BoundaryOnlySink, CountOnlySink, LipschitzSink,
};
use empqp_verify::{
    audit_external_tier_a, compute_tier_b_distinct_laws, verify_solution_with_config,
    ExternalRegion, ExternalTable, VerifyConfig,
};

use crate::error::{
    check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned, check_ptrs_disjoint,
    check_rw_disjoint, checked_byte_len, checked_mul_len, cstr_to_str, err_arg, err_null,
    ffi_guard, ffi_guard_void, slice_from_raw, slice_from_raw_mut, try_alloc_copy,
    try_vec_with_capacity, write_fixed_c_char_buf, write_utf8_cstr_truncated, FfiResult,
    EMPQP_ERR_IO, EMPQP_ERR_OUT_OF_MEMORY, EMPQP_ERR_SOLVE_FAILED,
};
use crate::types::{
    audit_status_to_code, problem_class_to_code, solve_status_to_code, verify_status_to_code,
    EmpqpFairAuditReport, EmpqpProblem, EmpqpRegionCallback, EmpqpRegionCallbackView,
    EmpqpSolution, EmpqpSolveConfig, EmpqpSolveConfigEx, EmpqpSolveStats, EmpqpSolveStatsEx,
    EmpqpVerifyReport, EMPQP_SINK_BOUNDARY, EMPQP_SINK_COUNT_ONLY, EMPQP_SINK_FULL,
    EMPQP_SINK_LIPSCHITZ, EMPQP_SOLVE_STATUS_NUMERICAL_ERROR, EMPQP_SOLVE_STATUS_REGION_LIMIT,
    EMPQP_SOL_HAS_DUALS, EMPQP_SOL_HAS_OUTPUT_MAP, EMPQP_SOL_HAS_PRIMAL_LAWS,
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
        } else if cfg.radius.is_finite() && cfg.radius >= R_MIN_FLOOR {
            cfg.radius
        } else {
            return Err(err_arg(format!(
                "invalid radius {} (must be 0.0 or finite >= R_MIN_FLOOR={R_MIN_FLOOR})",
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
            strict_radius_cut: false,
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
                expected_output_map: prob_ref.output_map.clone(),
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
        let out_slot = unsafe { check_non_null_mut(sol_out, "sol_out")? };
        *out_slot = Box::into_raw(Box::new(EmpqpSolution { inner: sol }));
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
        let out_slot = unsafe { check_non_null_mut(out_sol, "out_sol")? };
        *out_slot = Box::into_raw(Box::new(EmpqpSolution { inner: sol }));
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
            expected_output_map: prob_ref.output_map.clone(),
            ..VerifyConfig::default()
        };
        let report = verify_solution_with_config(&prob_ref.raw, &sol_ref.inner, &cfg);
        *rep_slot = EmpqpVerifyReport::from(&report);
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// ABI v1.1 Extended Offline Solve, Streaming Callback, Geometry & Fair Audit
// ---------------------------------------------------------------------------

fn validate_timeout_s(timeout_s: f64) -> FfiResult<Option<f64>> {
    if !timeout_s.is_finite() || timeout_s < 0.0 || timeout_s > 1e12 {
        return Err(err_arg(format!(
            "invalid timeout_s {timeout_s} (must be finite and in [0.0, 1e12])"
        )));
    }
    if timeout_s > 0.0 {
        let dur = Duration::try_from_secs_f64(timeout_s)
            .map_err(|_| err_arg(format!("invalid timeout_s {timeout_s}")))?;
        if Instant::now().checked_add(dur).is_none() {
            return Err(err_arg(format!(
                "timeout_s {timeout_s} exceeds platform clock range"
            )));
        }
        Ok(Some(timeout_s))
    } else {
        Ok(None)
    }
}

fn compute_solution_sink_bytes(sol: &ExplicitSolution) -> u64 {
    let words8 = sol.region_halfspace_offsets.len()
        + sol.a_reg.len()
        + sol.b_reg.len()
        + sol.cheb_centers.len()
        + sol.cheb_radii_norm.len()
        + sol.active_offsets.len()
        + sol.f_z.len()
        + sol.g_z.len();
    let words4 = sol.region_flags.len() + sol.active_indices.len();
    words8
        .saturating_mul(8)
        .saturating_add(words4.saturating_mul(4)) as u64
}

fn compute_min_max_radii(radii: &[f64]) -> (f64, f64) {
    if radii.is_empty() {
        return (0.0, 0.0);
    }
    let mut mn = f64::INFINITY;
    let mut mx = 0.0f64;
    for &r in radii {
        if r < mn {
            mn = r;
        }
        if r > mx {
            mx = r;
        }
    }
    (if mn.is_finite() { mn } else { 0.0 }, mx)
}

#[allow(clippy::too_many_arguments)]
fn populate_stats_ex_base(
    stats: &mut EmpqpSolveStatsEx,
    n_regions: u64,
    n_halfspaces: u64,
    min_radius: f64,
    max_radius: f64,
    sink_bytes: u64,
    status: &SolveStatus,
    class: ProblemClass,
    diag: &SolveDiagnostics,
) {
    *stats = EmpqpSolveStatsEx {
        n_regions,
        n_halfspaces,
        n_candidates_checked: diag.n_candidates_checked as u64,
        n_lp_calls: diag.n_lp_calls as u64,
        n_qr_protected: diag.n_qr_protected as u64,
        n_ray_rescues: diag.n_ray_rescues as u64,
        inward_probes: diag.inward_probes as u64,
        zero_vol_expanded: diag.zero_vol_expanded as u64,
        n_thin_traversed: diag.n_thin_traversed as u64,
        n_eft_ir_calls: diag.n_eft_ir_calls as u64,
        n_ambiguous_radius_kept: diag.n_ambiguous_radius_kept as u64,
        n_ambiguous_radius_thin: diag.n_ambiguous_radius_thin as u64,
        lipschitz_worst_region_idx: u64::MAX,
        sink_bytes,
        max_kkt_residual: diag.max_kkt_residual,
        solve_time_secs: diag.solve_time_secs,
        min_radius_norm: min_radius,
        max_radius_norm: max_radius,
        lipschitz_max_spectral_norm: 0.0,
        lipschitz_max_frobenius_norm: 0.0,
        lipschitz_max_l1_norm: 0.0,
        lipschitz_max_linf_norm: 0.0,
        solve_status: solve_status_to_code(status),
        problem_class: problem_class_to_code(class),
        verify_status: EMPQP_VERIFY_NOT_RUN,
        verify_passed: -1,
        status_reason: [0; 256],
    };
    if let SolveStatus::NumericalError { ref reason } = status {
        write_fixed_c_char_buf(&mut stats.status_reason, reason);
    }
}

/// Return a default-initialized [`EmpqpSolveConfigEx`].
#[no_mangle]
pub extern "C" fn empqp_solve_config_ex_default() -> EmpqpSolveConfigEx {
    EmpqpSolveConfigEx::default()
}

/// Extended offline solve supporting `FULL` (including `compute_primal_laws=0`), `COUNT_ONLY`,
/// `BOUNDARY`, and `LIPSCHITZ` streaming sinks plus `strict_radius_cut` and extended telemetry.
///
/// - In `EMPQP_SINK_LIPSCHITZ` mode:
///   - If `lip_row_indices_opt` is provided (`n_lip_rows > 0`) AND `prob` already has an attached
///     `output_map`, returns `EMPQP_ERR_INVALID_ARG` to prevent ambiguity.
///   - If `lip_row_indices_opt` is NULL (`n_lip_rows == 0`) and `prob` has an `output_map`,
///     computes projected norms `||C * F_z||`.
///   - Even on timeout / memory / region limit, writes retained `lipschitz_max_*` metrics into
///     `stats_out` and retained worst witness into `lip_worst_center_out_opt` /
///     `lip_worst_active_out_opt` / `lip_worst_active_len_inout_opt`.
/// - `lip_worst_active_len_inout_opt` contract:
///   - When `lip_worst_active_out_opt != NULL`, `lip_worst_active_len_inout_opt` MUST be non-null;
///     on entry it holds buffer capacity `cap` (in `uint32_t` elements), at most `min(cap, actual)`
///     indices are copied, and on return it is set to the full `actual` active-set length.
///   - When `lip_worst_active_out_opt == NULL` and `lip_worst_active_len_inout_opt != NULL`,
///     writes the full `actual` active-set length.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_solve_offline_ex(
    prob: *const EmpqpProblem,
    config: *const EmpqpSolveConfigEx,
    lip_row_indices_opt: *const usize,
    n_lip_rows: usize,
    stats_out: *mut EmpqpSolveStatsEx,
    sol_out: *mut *mut EmpqpSolution,
    lip_worst_center_out_opt: *mut f64,
    lip_worst_active_out_opt: *mut u32,
    lip_worst_active_len_inout_opt: *mut usize,
) -> i32 {
    ffi_guard(|| {
        check_opt_aligned(sol_out, "sol_out")?;
        check_opt_aligned(stats_out, "stats_out")?;
        check_opt_aligned(lip_worst_center_out_opt, "lip_worst_center_out_opt")?;
        check_opt_aligned(lip_worst_active_out_opt, "lip_worst_active_out_opt")?;
        check_opt_aligned(
            lip_worst_active_len_inout_opt,
            "lip_worst_active_len_inout_opt",
        )?;

        let clear_sol_out_if_disjoint = || -> FfiResult<()> {
            if !sol_out.is_null() {
                check_no_overlap(prob, 1, sol_out, 1, "prob", "sol_out")?;
                check_no_overlap(config, 1, sol_out, 1, "config", "sol_out")?;
                check_no_overlap(stats_out, 1, sol_out, 1, "stats_out", "sol_out")?;
                check_no_overlap(
                    lip_worst_center_out_opt,
                    1,
                    sol_out,
                    1,
                    "lip_worst_center_out_opt",
                    "sol_out",
                )?;
                check_no_overlap(
                    lip_worst_active_out_opt,
                    1,
                    sol_out,
                    1,
                    "lip_worst_active_out_opt",
                    "sol_out",
                )?;
                check_no_overlap(
                    lip_worst_active_len_inout_opt,
                    1,
                    sol_out,
                    1,
                    "lip_worst_active_len_inout_opt",
                    "sol_out",
                )?;
                if !lip_row_indices_opt.is_null() {
                    check_no_overlap(
                        lip_row_indices_opt,
                        1,
                        sol_out,
                        1,
                        "lip_row_indices_opt",
                        "sol_out",
                    )?;
                }
                unsafe {
                    *check_non_null_mut(sol_out, "sol_out")? = ptr::null_mut();
                }
            }
            Ok(())
        };

        let prob_ref = match unsafe { check_non_null(prob, "prob") } {
            Ok(r) => r,
            Err(e) => {
                clear_sol_out_if_disjoint()?;
                return Err(e);
            }
        };
        let (n, p) = (prob_ref.raw.n, prob_ref.raw.p);

        let active_cap = if !lip_worst_active_out_opt.is_null() {
            if lip_worst_active_len_inout_opt.is_null() {
                clear_sol_out_if_disjoint()?;
                return Err(err_null("lip_worst_active_len_inout_opt"));
            }
            *unsafe {
                check_non_null(
                    lip_worst_active_len_inout_opt,
                    "lip_worst_active_len_inout_opt",
                )?
            }
        } else {
            0
        };

        // Bound lip_rows_bytes to at most n elements (or 1 if n == 0) during overlap checking so
        // an invalid n_lip_rows > n never triggers a huge address-range overflow before the
        // explicit dimension guard below.
        let lip_rows_check_elems = if lip_row_indices_opt.is_null() || n_lip_rows == 0 {
            0
        } else if n_lip_rows <= n {
            n_lip_rows
        } else {
            n.max(1)
        };
        let lip_rows_bytes = if lip_rows_check_elems == 0 {
            0
        } else {
            checked_byte_len::<usize>(lip_rows_check_elems, "lip_row_indices_opt")?
        };
        let center_bytes = if lip_worst_center_out_opt.is_null() {
            0
        } else {
            checked_byte_len::<f64>(p, "lip_worst_center_out_opt")?
        };
        let active_bytes = if lip_worst_active_out_opt.is_null() || active_cap == 0 {
            0
        } else {
            checked_byte_len::<u32>(active_cap, "lip_worst_active_out_opt")?
        };

        check_rw_disjoint(
            &[
                (prob.cast::<u8>(), size_of::<EmpqpProblem>(), "prob"),
                (
                    config.cast::<u8>(),
                    if config.is_null() {
                        0
                    } else {
                        size_of::<EmpqpSolveConfigEx>()
                    },
                    "config",
                ),
                (
                    lip_row_indices_opt.cast::<u8>(),
                    lip_rows_bytes,
                    "lip_row_indices_opt",
                ),
            ],
            &[
                (
                    stats_out.cast::<u8>(),
                    if stats_out.is_null() {
                        0
                    } else {
                        size_of::<EmpqpSolveStatsEx>()
                    },
                    "stats_out",
                ),
                (
                    sol_out.cast::<u8>(),
                    if sol_out.is_null() {
                        0
                    } else {
                        size_of::<*mut EmpqpSolution>()
                    },
                    "sol_out",
                ),
                (
                    lip_worst_center_out_opt.cast::<u8>(),
                    center_bytes,
                    "lip_worst_center_out_opt",
                ),
                (
                    lip_worst_active_out_opt.cast::<u8>(),
                    active_bytes,
                    "lip_worst_active_out_opt",
                ),
                (
                    lip_worst_active_len_inout_opt.cast::<u8>(),
                    if lip_worst_active_len_inout_opt.is_null() {
                        0
                    } else {
                        size_of::<usize>()
                    },
                    "lip_worst_active_len_inout_opt",
                ),
            ],
        )?;

        if !sol_out.is_null() {
            unsafe {
                *check_non_null_mut(sol_out, "sol_out")? = ptr::null_mut();
            }
        }

        if n_lip_rows == 0 && !lip_row_indices_opt.is_null() {
            return Err(err_arg(
                "lip_row_indices_opt must be NULL when n_lip_rows == 0",
            ));
        }
        if n_lip_rows > 0 && lip_row_indices_opt.is_null() {
            return Err(err_null("lip_row_indices_opt"));
        }
        if n_lip_rows > n {
            return Err(err_arg(format!(
                "n_lip_rows ({n_lip_rows}) exceeds problem dimension n ({n})"
            )));
        }

        let cfg = if config.is_null() {
            EmpqpSolveConfigEx::default()
        } else {
            *unsafe { check_non_null(config, "config")? }
        };

        if cfg.sink_mode > EMPQP_SINK_LIPSCHITZ {
            return Err(err_arg(format!(
                "invalid sink_mode {} (expected 0=Full, 1=CountOnly, 2=Boundary, 3=Lipschitz)",
                cfg.sink_mode
            )));
        }
        let verify_flag = check_bool_flag(cfg.verify_flag, "verify_flag")?;
        let compute_primal_laws = check_bool_flag(cfg.compute_primal_laws, "compute_primal_laws")?;
        let compute_duals = check_bool_flag(cfg.compute_duals, "compute_duals")?;
        let compute_value_fn = check_bool_flag(cfg.compute_value_fn, "compute_value_fn")?;
        let strict_radius_cut = check_bool_flag(cfg.strict_radius_cut, "strict_radius_cut")?;
        if cfg.reserved_flags != 0 {
            return Err(err_arg(format!(
                "invalid reserved_flags {} (must be 0)",
                cfg.reserved_flags
            )));
        }

        if cfg.sink_mode == EMPQP_SINK_FULL && sol_out.is_null() {
            return Err(err_null("sol_out"));
        }
        if cfg.sink_mode != EMPQP_SINK_FULL && (verify_flag || compute_duals || compute_value_fn) {
            return Err(err_arg(
                "verify_flag/compute_duals/compute_value_fn require sink_mode=EMPQP_SINK_FULL",
            ));
        }
        if cfg.sink_mode == EMPQP_SINK_FULL
            && !compute_primal_laws
            && (verify_flag || compute_duals || compute_value_fn)
        {
            return Err(err_arg(
                "verify_flag/compute_duals/compute_value_fn require compute_primal_laws=1",
            ));
        }
        if cfg.sink_mode == EMPQP_SINK_LIPSCHITZ && !compute_primal_laws {
            return Err(err_arg(
                "EMPQP_SINK_LIPSCHITZ requires compute_primal_laws=1",
            ));
        }
        if n_lip_rows > 0 && cfg.sink_mode != EMPQP_SINK_LIPSCHITZ {
            return Err(err_arg(
                "lip_row_indices_opt is only supported when sink_mode=EMPQP_SINK_LIPSCHITZ",
            ));
        }
        if cfg.sink_mode == EMPQP_SINK_LIPSCHITZ && n_lip_rows > 0 && prob_ref.output_map.is_some()
        {
            return Err(err_arg(
                "ambiguous Lipschitz target: both prob output_map and lip_row_indices_opt are set",
            ));
        }

        let min_norm_radius = if cfg.radius == 0.0 {
            R_MIN
        } else if cfg.radius.is_finite() && cfg.radius >= R_MIN_FLOOR {
            cfg.radius
        } else {
            return Err(err_arg(format!(
                "invalid radius {} (must be 0.0 or finite >= R_MIN_FLOOR={R_MIN_FLOOR})",
                cfg.radius
            )));
        };
        let max_time_secs = validate_timeout_s(cfg.timeout_s)?;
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

        let lip_rows_vec = if n_lip_rows > 0 {
            let slice =
                unsafe { slice_from_raw(lip_row_indices_opt, n_lip_rows, "lip_row_indices_opt")? };
            Some(try_alloc_copy(slice, "lip_row_indices_opt")?)
        } else {
            None
        };

        // Pre-validate optional output buffers before running solve.
        let stats_slot = if stats_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(stats_out, "stats_out")? })
        };
        let lip_center_dst = if lip_worst_center_out_opt.is_null() {
            None
        } else {
            Some(unsafe {
                slice_from_raw_mut(lip_worst_center_out_opt, p, "lip_worst_center_out_opt")?
            })
        };
        let lip_active_dst = if lip_worst_active_out_opt.is_null() {
            None
        } else {
            Some(unsafe {
                slice_from_raw_mut(
                    lip_worst_active_out_opt,
                    active_cap,
                    "lip_worst_active_out_opt",
                )?
            })
        };
        let lip_active_len_slot = if lip_worst_active_len_inout_opt.is_null() {
            None
        } else {
            Some(unsafe {
                check_non_null_mut(
                    lip_worst_active_len_inout_opt,
                    "lip_worst_active_len_inout_opt",
                )?
            })
        };

        let effective_primal = match cfg.sink_mode {
            EMPQP_SINK_FULL => compute_primal_laws,
            EMPQP_SINK_LIPSCHITZ => true,
            EMPQP_SINK_COUNT_ONLY | EMPQP_SINK_BOUNDARY => false,
            _ => unreachable!(),
        };

        let settings = SolveSettings {
            min_norm_radius,
            threads: eff_threads,
            limits: ResourceLimits {
                max_regions,
                max_time_secs,
                max_memory_bytes,
            },
            output: OutputOptions {
                compute_primal_laws: effective_primal,
                compute_duals: cfg.sink_mode == EMPQP_SINK_FULL && compute_duals,
                compute_value_fn: cfg.sink_mode == EMPQP_SINK_FULL && compute_value_fn,
                output_map: if cfg.sink_mode == EMPQP_SINK_FULL && compute_primal_laws {
                    prob_ref.output_map.clone()
                } else {
                    None
                },
            },
            decomp_budget,
            strict_radius_cut,
        };
        settings
            .validate()
            .map_err(|st| err_arg(format!("invalid solve settings: {st}")))?;

        let clear_lip_outputs = |center: Option<&mut [f64]>,
                                 active: Option<&mut [u32]>,
                                 len_slot: Option<&mut usize>| {
            if let Some(c_dst) = center {
                c_dst.fill(0.0);
            }
            if let Some(a_dst) = active {
                a_dst.fill(0);
            }
            if let Some(slot) = len_slot {
                *slot = 0;
            }
        };

        let t0 = Instant::now();
        let mut local_stats = EmpqpSolveStatsEx::default();

        match cfg.sink_mode {
            EMPQP_SINK_COUNT_ONLY => {
                clear_lip_outputs(lip_center_dst, lip_active_dst, lip_active_len_slot);
                let mut sink = CountOnlySink::new();
                let (status, class, diag) = solve_with_sink(&prob_ref.raw, &settings, &mut sink);
                let min_r = if sink.n_regions > 0 && sink.min_radius_norm.is_finite() {
                    sink.min_radius_norm
                } else {
                    0.0
                };
                populate_stats_ex_base(
                    &mut local_stats,
                    sink.n_regions as u64,
                    sink.total_halfspaces as u64,
                    min_r,
                    sink.max_radius_norm,
                    0,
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
                Ok(())
            }
            EMPQP_SINK_BOUNDARY => {
                clear_lip_outputs(lip_center_dst, lip_active_dst, lip_active_len_slot);
                let mut sink = BoundaryOnlySink::new(p, settings.limits.max_memory_bytes);
                let (status, class, diag) = solve_with_sink(&prob_ref.raw, &settings, &mut sink);
                let (min_r, max_r) = compute_min_max_radii(&sink.cheb_radii_norm);
                let sink_bytes = sink.current_bytes() as u64;
                populate_stats_ex_base(
                    &mut local_stats,
                    sink.n_regions as u64,
                    sink.b_reg.len() as u64,
                    min_r,
                    max_r,
                    sink_bytes,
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
                        format!("offline boundary-only solve terminated with status {status}"),
                    ));
                }
                if !sol_out.is_null() {
                    let mut theta_center = Vec::with_capacity(p);
                    let mut theta_scale = Vec::with_capacity(p);
                    for j in 0..p {
                        let lo = prob_ref.raw.thmin[j];
                        let hi = prob_ref.raw.thmax[j];
                        if lo == hi {
                            theta_center.push(lo);
                            theta_scale.push(0.0);
                        } else {
                            theta_center.push(0.5 * lo + 0.5 * hi);
                            theta_scale.push(0.5 * hi - 0.5 * lo);
                        }
                    }
                    let sol = ExplicitSolution {
                        status,
                        problem_class: class,
                        n,
                        m: prob_ref.raw.m,
                        p,
                        min_norm_radius,
                        theta_center,
                        theta_scale,
                        n_regions: sink.n_regions,
                        region_halfspace_offsets: sink.region_halfspace_offsets,
                        a_reg: sink.a_reg,
                        b_reg: sink.b_reg,
                        cheb_centers: sink.cheb_centers,
                        cheb_radii_norm: sink.cheb_radii_norm,
                        region_flags: sink.region_flags,
                        active_offsets: sink.active_offsets,
                        active_indices: sink.active_indices,
                        f_z: Vec::new(),
                        g_z: Vec::new(),
                        aux: None,
                        diagnostics: diag,
                    };
                    let out_slot = unsafe { check_non_null_mut(sol_out, "sol_out")? };
                    *out_slot = Box::into_raw(Box::new(EmpqpSolution { inner: sol }));
                }
                Ok(())
            }
            EMPQP_SINK_LIPSCHITZ => {
                let mut sink = if let Some(rows) = lip_rows_vec {
                    LipschitzSink::try_with_row_indices(n, p, rows).map_err(err_arg)?
                } else if let Some(ref om) = prob_ref.output_map {
                    LipschitzSink::with_output_map(n, p, om.clone())
                } else {
                    LipschitzSink::new(n, p)
                };

                let (status, class, diag) = solve_with_sink(&prob_ref.raw, &settings, &mut sink);
                let sink_bytes = <LipschitzSink as RegionSink>::current_bytes(&sink) as u64;
                populate_stats_ex_base(
                    &mut local_stats,
                    sink.n_regions as u64,
                    0,
                    0.0,
                    0.0,
                    sink_bytes,
                    &status,
                    class,
                    &diag,
                );
                local_stats.lipschitz_max_spectral_norm = sink.max_spectral_norm;
                local_stats.lipschitz_max_frobenius_norm = sink.max_frobenius_norm;
                local_stats.lipschitz_max_l1_norm = sink.max_l1_norm;
                local_stats.lipschitz_max_linf_norm = sink.max_linf_norm;
                local_stats.lipschitz_worst_region_idx =
                    sink.worst_region_idx.map(|i| i as u64).unwrap_or(u64::MAX);

                if let Some(slot) = stats_slot {
                    *slot = local_stats;
                }
                let has_witness = sink.worst_cheb_center_orig.len() == p;
                if let Some(c_dst) = lip_center_dst {
                    if has_witness {
                        c_dst.copy_from_slice(&sink.worst_cheb_center_orig);
                    } else {
                        c_dst.fill(f64::NAN);
                    }
                }
                let actual_act_len = if has_witness {
                    sink.worst_active_set.len()
                } else {
                    0
                };
                if let Some(a_dst) = lip_active_dst {
                    let copy_n = actual_act_len.min(a_dst.len());
                    a_dst[..copy_n].copy_from_slice(&sink.worst_active_set[..copy_n]);
                }
                if let Some(len_slot) = lip_active_len_slot {
                    *len_slot = actual_act_len;
                }

                if status != SolveStatus::Solved {
                    let code = if status == SolveStatus::MemoryLimitReached {
                        EMPQP_ERR_OUT_OF_MEMORY
                    } else {
                        EMPQP_ERR_SOLVE_FAILED
                    };
                    return Err((
                        code,
                        format!("offline lipschitz solve terminated with status {status}"),
                    ));
                }
                Ok(())
            }
            EMPQP_SINK_FULL => {
                clear_lip_outputs(lip_center_dst, lip_active_dst, lip_active_len_slot);
                let sol = solve_with_settings(&prob_ref.raw, &settings);
                let (min_r, max_r) = compute_min_max_radii(&sol.cheb_radii_norm);
                let sink_bytes = compute_solution_sink_bytes(&sol);
                populate_stats_ex_base(
                    &mut local_stats,
                    sol.n_regions as u64,
                    sol.n_halfspaces() as u64,
                    min_r,
                    max_r,
                    sink_bytes,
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
                        expected_output_map: prob_ref.output_map.clone(),
                        ..VerifyConfig::default()
                    };
                    let report = verify_solution_with_config(&prob_ref.raw, &sol, &vcfg);
                    local_stats.verify_status = verify_status_to_code(report.status);
                    local_stats.verify_passed = i32::from(report.passed);
                    if !report.passed {
                        let detail = report
                            .fail_reasons
                            .first()
                            .map(String::as_str)
                            .unwrap_or("verification failed");
                        write_fixed_c_char_buf(&mut local_stats.status_reason, detail);
                        if let Some(slot) = stats_slot {
                            *slot = local_stats;
                        }
                        return Err((
                            EMPQP_ERR_SOLVE_FAILED,
                            format!("verification failed ({:?}): {detail}", report.status),
                        ));
                    }
                }

                if let Some(slot) = stats_slot {
                    *slot = local_stats;
                }
                let out_slot = unsafe { check_non_null_mut(sol_out, "sol_out")? };
                *out_slot = Box::into_raw(Box::new(EmpqpSolution { inner: sol }));
                Ok(())
            }
            _ => unreachable!(),
        }
    })
}

struct StreamCallbackSink {
    callback: EmpqpRegionCallback,
    user_data: *mut c_void,
    n_regions: usize,
    total_halfspaces: usize,
    min_radius_norm: f64,
    max_radius_norm: f64,
    stopped_early: bool,
    callback_error: Option<i32>,
}

impl RegionSink for StreamCallbackSink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        let c_view = EmpqpRegionCallbackView {
            region_idx: view.region_idx as u64,
            cheb_radius_norm: view.cheb_radius_norm,
            n_facets: view.n_facets,
            n_active: view.active_set.len(),
            active_set: if view.active_set.is_empty() {
                ptr::null()
            } else {
                view.active_set.as_ptr()
            },
            a_orig: if view.a_orig.is_empty() {
                ptr::null()
            } else {
                view.a_orig.as_ptr()
            },
            b_orig: if view.b_orig.is_empty() {
                ptr::null()
            } else {
                view.b_orig.as_ptr()
            },
            cheb_center_orig: if view.cheb_center_orig.is_empty() {
                ptr::null()
            } else {
                view.cheb_center_orig.as_ptr()
            },
            f_z: view
                .f_z
                .filter(|s| !s.is_empty())
                .map_or(ptr::null(), |s| s.as_ptr()),
            g_z: view
                .g_z
                .filter(|s| !s.is_empty())
                .map_or(ptr::null(), |s| s.as_ptr()),
            flags: view.flags.bits(),
            _pad: 0,
        };

        self.n_regions += 1;
        self.total_halfspaces += view.n_facets;
        self.min_radius_norm = self.min_radius_norm.min(view.cheb_radius_norm);
        self.max_radius_norm = self.max_radius_norm.max(view.cheb_radius_norm);

        let rc = unsafe { (self.callback)(&c_view, self.user_data) };
        if rc == 0 {
            Ok(())
        } else if rc > 0 {
            self.stopped_early = true;
            Err(SolveStatus::RegionLimitReached)
        } else {
            self.callback_error = Some(rc);
            Err(SolveStatus::NumericalError {
                reason: format!("aborted by callback error (code {rc})"),
            })
        }
    }
}

/// Stream critical regions directly to a C callback without storing the full explicit table.
///
/// Callback return convention:
/// - `0`: continue enumeration;
/// - `> 0`: clean early stop (`empqp_solve_stream` returns `EMPQP_OK`, sets
///   `stats_out->solve_status = EMPQP_SOLVE_STATUS_REGION_LIMIT` and
///   `stats_out->status_reason = "stopped by callback"`);
/// - `< 0`: abort with error (`empqp_solve_stream` returns `EMPQP_ERR_SOLVE_FAILED`).
#[no_mangle]
pub unsafe extern "C" fn empqp_solve_stream(
    prob: *const EmpqpProblem,
    config: *const EmpqpSolveConfigEx,
    callback: Option<EmpqpRegionCallback>,
    user_data: *mut c_void,
    stats_out: *mut EmpqpSolveStatsEx,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(prob, 1, stats_out, 1, "prob", "stats_out")?;
        check_no_overlap(config, 1, stats_out, 1, "config", "stats_out")?;
        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let cb = callback.ok_or_else(|| err_null("callback"))?;
        let cfg = if config.is_null() {
            EmpqpSolveConfigEx::default()
        } else {
            *unsafe { check_non_null(config, "config")? }
        };
        let stats_slot = if stats_out.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(stats_out, "stats_out")? })
        };

        if cfg.sink_mode != EMPQP_SINK_FULL {
            return Err(err_arg(
                "empqp_solve_stream requires config.sink_mode == EMPQP_SINK_FULL (0)",
            ));
        }
        let verify_flag = check_bool_flag(cfg.verify_flag, "verify_flag")?;
        let compute_primal_laws = check_bool_flag(cfg.compute_primal_laws, "compute_primal_laws")?;
        let compute_duals = check_bool_flag(cfg.compute_duals, "compute_duals")?;
        let compute_value_fn = check_bool_flag(cfg.compute_value_fn, "compute_value_fn")?;
        let strict_radius_cut = check_bool_flag(cfg.strict_radius_cut, "strict_radius_cut")?;
        if cfg.reserved_flags != 0 {
            return Err(err_arg(format!(
                "invalid reserved_flags {} (must be 0)",
                cfg.reserved_flags
            )));
        }
        if verify_flag || compute_duals || compute_value_fn {
            return Err(err_arg(
                "verify_flag/compute_duals/compute_value_fn are unsupported in empqp_solve_stream",
            ));
        }

        let min_norm_radius = if cfg.radius == 0.0 {
            R_MIN
        } else if cfg.radius.is_finite() && cfg.radius >= R_MIN_FLOOR {
            cfg.radius
        } else {
            return Err(err_arg(format!(
                "invalid radius {} (must be 0.0 or finite >= R_MIN_FLOOR={R_MIN_FLOOR})",
                cfg.radius
            )));
        };
        let max_time_secs = validate_timeout_s(cfg.timeout_s)?;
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
                compute_primal_laws,
                compute_duals: false,
                compute_value_fn: false,
                output_map: None,
            },
            decomp_budget,
            strict_radius_cut,
        };
        settings
            .validate()
            .map_err(|st| err_arg(format!("invalid solve settings: {st}")))?;

        let mut sink = StreamCallbackSink {
            callback: cb,
            user_data,
            n_regions: 0,
            total_halfspaces: 0,
            min_radius_norm: f64::INFINITY,
            max_radius_norm: 0.0,
            stopped_early: false,
            callback_error: None,
        };

        let (status, class, diag) = solve_with_sink(&prob_ref.raw, &settings, &mut sink);
        let min_r = if sink.n_regions > 0 && sink.min_radius_norm.is_finite() {
            sink.min_radius_norm
        } else {
            0.0
        };
        let mut local_stats = EmpqpSolveStatsEx::default();
        populate_stats_ex_base(
            &mut local_stats,
            sink.n_regions as u64,
            sink.total_halfspaces as u64,
            min_r,
            sink.max_radius_norm,
            0,
            &status,
            class,
            &diag,
        );

        if sink.stopped_early {
            local_stats.solve_status = EMPQP_SOLVE_STATUS_REGION_LIMIT;
            write_fixed_c_char_buf(&mut local_stats.status_reason, "stopped by callback");
            if let Some(slot) = stats_slot {
                *slot = local_stats;
            }
            return Ok(());
        }
        if let Some(cb_code) = sink.callback_error {
            let reason = format!("aborted by callback error (code {cb_code})");
            local_stats.solve_status = EMPQP_SOLVE_STATUS_NUMERICAL_ERROR;
            write_fixed_c_char_buf(&mut local_stats.status_reason, &reason);
            if let Some(slot) = stats_slot {
                *slot = local_stats;
            }
            return Err((EMPQP_ERR_SOLVE_FAILED, reason));
        }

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
                format!("offline stream solve terminated with status {status}"),
            ));
        }
        Ok(())
    })
}

/// Query affine parameter normalization `(theta_center[p], theta_scale[p], min_norm_radius)`
/// stored on an [`EmpqpSolution`]. All output pointers are optional (`NULL` skips).
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_domain_normalization(
    sol: *const EmpqpSolution,
    theta_center_out_opt: *mut f64,
    theta_scale_out_opt: *mut f64,
    min_norm_radius_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let p = sol_ref.inner.p;
        if sol_ref.inner.theta_center.len() != p || sol_ref.inner.theta_scale.len() != p {
            return Err(err_arg(
                "malformed theta_center/theta_scale buffers in solution",
            ));
        }
        let p_bytes = checked_byte_len::<f64>(p, "p")?;
        check_ptrs_disjoint(&[
            (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            (
                theta_center_out_opt.cast::<u8>(),
                if theta_center_out_opt.is_null() {
                    0
                } else {
                    p_bytes
                },
                "theta_center_out_opt",
            ),
            (
                theta_scale_out_opt.cast::<u8>(),
                if theta_scale_out_opt.is_null() {
                    0
                } else {
                    p_bytes
                },
                "theta_scale_out_opt",
            ),
            (
                min_norm_radius_out_opt.cast::<u8>(),
                if min_norm_radius_out_opt.is_null() {
                    0
                } else {
                    size_of::<f64>()
                },
                "min_norm_radius_out_opt",
            ),
        ])?;

        let tc_dst = if theta_center_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(theta_center_out_opt, p, "theta_center_out_opt")? })
        };
        let ts_dst = if theta_scale_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(theta_scale_out_opt, p, "theta_scale_out_opt")? })
        };
        let rmin_dst = if min_norm_radius_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(min_norm_radius_out_opt, "min_norm_radius_out_opt")? })
        };

        if let Some(dst) = tc_dst {
            dst.copy_from_slice(&sol_ref.inner.theta_center);
        }
        if let Some(dst) = ts_dst {
            dst.copy_from_slice(&sol_ref.inner.theta_scale);
        }
        if let Some(dst) = rmin_dst {
            *dst = sol_ref.inner.min_norm_radius;
        }
        Ok(())
    })
}

/// Query facet count and optional original-coordinate halfspaces `A_orig * theta <= b_orig`
/// of region `region_idx`.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_halfspaces_f64(
    sol: *const EmpqpSolution,
    region_idx: u64,
    n_facets_out: *mut usize,
    a_orig_out_opt: *mut f64,
    b_orig_out_opt: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        if n_facets_out.is_null() {
            return Err(err_null("n_facets_out"));
        }
        check_opt_aligned(n_facets_out, "n_facets_out")?;
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        if r + 1 >= sol_ref.inner.region_halfspace_offsets.len() {
            return Err(err_arg("malformed region_halfspace_offsets in solution"));
        }
        let h0 = usize::try_from(sol_ref.inner.region_halfspace_offsets[r])
            .map_err(|_| err_arg("halfspace offset exceeds platform usize"))?;
        let h1 = usize::try_from(sol_ref.inner.region_halfspace_offsets[r + 1])
            .map_err(|_| err_arg("halfspace offset exceeds platform usize"))?;
        if h1 < h0 || h1 > sol_ref.inner.b_reg.len() {
            return Err(err_arg("malformed halfspace slice bounds in solution"));
        }
        let nf = h1 - h0;
        let p = sol_ref.inner.p;
        let nfp = checked_mul_len(nf, p, "n_facets * p")?;
        let a0 = checked_mul_len(h0, p, "h0 * p")?;
        let a1 = checked_mul_len(h1, p, "h1 * p")?;
        if a1 > sol_ref.inner.a_reg.len() {
            return Err(err_arg("malformed a_reg buffer in solution"));
        }

        check_ptrs_disjoint(&[
            (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            (
                n_facets_out.cast::<u8>(),
                size_of::<usize>(),
                "n_facets_out",
            ),
            (
                a_orig_out_opt.cast::<u8>(),
                if a_orig_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(nfp, "a_orig_out_opt")?
                },
                "a_orig_out_opt",
            ),
            (
                b_orig_out_opt.cast::<u8>(),
                if b_orig_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(nf, "b_orig_out_opt")?
                },
                "b_orig_out_opt",
            ),
        ])?;

        let nf_slot = unsafe { check_non_null_mut(n_facets_out, "n_facets_out")? };
        let a_dst = if a_orig_out_opt.is_null() || nfp == 0 {
            if !a_orig_out_opt.is_null() {
                check_opt_aligned(a_orig_out_opt, "a_orig_out_opt")?;
            }
            None
        } else {
            Some(unsafe { slice_from_raw_mut(a_orig_out_opt, nfp, "a_orig_out_opt")? })
        };
        let b_dst = if b_orig_out_opt.is_null() || nf == 0 {
            if !b_orig_out_opt.is_null() {
                check_opt_aligned(b_orig_out_opt, "b_orig_out_opt")?;
            }
            None
        } else {
            Some(unsafe { slice_from_raw_mut(b_orig_out_opt, nf, "b_orig_out_opt")? })
        };

        *nf_slot = nf;
        if let Some(dst) = a_dst {
            dst.copy_from_slice(&sol_ref.inner.a_reg[a0..a1]);
        }
        if let Some(dst) = b_dst {
            dst.copy_from_slice(&sol_ref.inner.b_reg[h0..h1]);
        }
        Ok(())
    })
}

/// Query original-coordinate Chebyshev center (`[p]`) and normalized Chebyshev radius of
/// region `region_idx`. Both output pointers are optional (`NULL` skips).
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_cheb_ball_f64(
    sol: *const EmpqpSolution,
    region_idx: u64,
    center_orig_out_opt: *mut f64,
    radius_norm_out_opt: *mut f64,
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
        let p = sol_ref.inner.p;
        let c0 = checked_mul_len(r, p, "region_idx * p")?;
        let c1 = c0
            .checked_add(p)
            .ok_or_else(|| err_arg("cheb_center offset overflow"))?;
        if c1 > sol_ref.inner.cheb_centers.len() || r >= sol_ref.inner.cheb_radii_norm.len() {
            return Err(err_arg("malformed Chebyshev ball buffers in solution"));
        }

        check_ptrs_disjoint(&[
            (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            (
                center_orig_out_opt.cast::<u8>(),
                if center_orig_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(p, "center_orig_out_opt")?
                },
                "center_orig_out_opt",
            ),
            (
                radius_norm_out_opt.cast::<u8>(),
                if radius_norm_out_opt.is_null() {
                    0
                } else {
                    size_of::<f64>()
                },
                "radius_norm_out_opt",
            ),
        ])?;

        let c_dst = if center_orig_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(center_orig_out_opt, p, "center_orig_out_opt")? })
        };
        let r_dst = if radius_norm_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(radius_norm_out_opt, "radius_norm_out_opt")? })
        };

        if let Some(dst) = c_dst {
            dst.copy_from_slice(&sol_ref.inner.cheb_centers[c0..c1]);
        }
        if let Some(dst) = r_dst {
            *dst = sol_ref.inner.cheb_radii_norm[r];
        }
        Ok(())
    })
}

/// Query active-set length and optional 0-based active constraint indices of region `region_idx`.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_active_set(
    sol: *const EmpqpSolution,
    region_idx: u64,
    n_active_out: *mut usize,
    indices_out_opt: *mut u32,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        if n_active_out.is_null() {
            return Err(err_null("n_active_out"));
        }
        check_opt_aligned(n_active_out, "n_active_out")?;
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        if r + 1 >= sol_ref.inner.active_offsets.len() {
            return Err(err_arg("malformed active_offsets in solution"));
        }
        let a0 = usize::try_from(sol_ref.inner.active_offsets[r])
            .map_err(|_| err_arg("active offset exceeds platform usize"))?;
        let a1 = usize::try_from(sol_ref.inner.active_offsets[r + 1])
            .map_err(|_| err_arg("active offset exceeds platform usize"))?;
        if a1 < a0 || a1 > sol_ref.inner.active_indices.len() {
            return Err(err_arg("malformed active_indices slice bounds in solution"));
        }
        let k = a1 - a0;

        check_ptrs_disjoint(&[
            (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            (
                n_active_out.cast::<u8>(),
                size_of::<usize>(),
                "n_active_out",
            ),
            (
                indices_out_opt.cast::<u8>(),
                if indices_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<u32>(k, "indices_out_opt")?
                },
                "indices_out_opt",
            ),
        ])?;

        let n_slot = unsafe { check_non_null_mut(n_active_out, "n_active_out")? };
        let idx_dst = if indices_out_opt.is_null() || k == 0 {
            if !indices_out_opt.is_null() {
                check_opt_aligned(indices_out_opt, "indices_out_opt")?;
            }
            None
        } else {
            Some(unsafe { slice_from_raw_mut(indices_out_opt, k, "indices_out_opt")? })
        };

        *n_slot = k;
        if let Some(dst) = idx_dst {
            dst.copy_from_slice(&sol_ref.inner.active_indices[a0..a1]);
        }
        Ok(())
    })
}

/// Query per-region `EMPQP_REGION_FLAG_*` provenance/degeneracy bitmask of region `region_idx`.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_get_region_flags(
    sol: *const EmpqpSolution,
    region_idx: u64,
    flags_out: *mut u32,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(sol, 1, flags_out, 1, "sol", "flags_out")?;
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let out_slot = unsafe { check_non_null_mut(flags_out, "flags_out")? };
        let r = usize::try_from(region_idx)
            .map_err(|_| err_arg("region_idx exceeds platform usize"))?;
        if r >= sol_ref.inner.n_regions {
            return Err(err_arg(format!(
                "region_idx {r} out of range (n_regions={})",
                sol_ref.inner.n_regions
            )));
        }
        if r >= sol_ref.inner.region_flags.len() {
            return Err(err_arg("malformed region_flags buffer in solution"));
        }
        *out_slot = sol_ref.inner.region_flags[r];
        Ok(())
    })
}

/// Bulk-copy the entire CSR region geometry of `sol` in one FFI call (zero temp files).
///
/// Buffer lengths (query via `empqp_solution_dims` + `empqp_solution_num_regions`):
/// - `offsets_out_opt`: `[n_regions + 1]` (`uint64_t`)
/// - `a_reg_out_opt`: `[n_halfspaces * p]` (`double`, row-major)
/// - `b_reg_out_opt`: `[n_halfspaces]` (`double`)
/// - `cheb_centers_out_opt`: `[n_regions * p]` (`double`, row-major)
/// - `cheb_radii_norm_out_opt`: `[n_regions]` (`double`)
/// - `region_flags_out_opt`: `[n_regions]` (`uint32_t`)
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_copy_all_geometry_f64(
    sol: *const EmpqpSolution,
    offsets_out_opt: *mut u64,
    a_reg_out_opt: *mut f64,
    b_reg_out_opt: *mut f64,
    cheb_centers_out_opt: *mut f64,
    cheb_radii_norm_out_opt: *mut f64,
    region_flags_out_opt: *mut u32,
) -> i32 {
    ffi_guard(|| {
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let inner = &sol_ref.inner;
        let nr = inner.n_regions;
        let p = inner.p;
        let nh = inner.b_reg.len();
        let nr_plus_1 = nr
            .checked_add(1)
            .ok_or_else(|| err_arg("n_regions + 1 overflow"))?;
        let nh_p = checked_mul_len(nh, p, "n_halfspaces * p")?;
        let nr_p = checked_mul_len(nr, p, "n_regions * p")?;

        if inner.region_halfspace_offsets.len() != nr_plus_1
            || inner.a_reg.len() != nh_p
            || inner.cheb_centers.len() != nr_p
            || inner.cheb_radii_norm.len() != nr
            || inner.region_flags.len() != nr
        {
            return Err(err_arg("malformed geometry buffers in solution"));
        }

        check_opt_aligned(offsets_out_opt, "offsets_out_opt")?;
        check_opt_aligned(a_reg_out_opt, "a_reg_out_opt")?;
        check_opt_aligned(b_reg_out_opt, "b_reg_out_opt")?;
        check_opt_aligned(cheb_centers_out_opt, "cheb_centers_out_opt")?;
        check_opt_aligned(cheb_radii_norm_out_opt, "cheb_radii_norm_out_opt")?;
        check_opt_aligned(region_flags_out_opt, "region_flags_out_opt")?;

        check_ptrs_disjoint(&[
            (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            (
                offsets_out_opt.cast::<u8>(),
                if offsets_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<u64>(nr_plus_1, "offsets_out_opt")?
                },
                "offsets_out_opt",
            ),
            (
                a_reg_out_opt.cast::<u8>(),
                if a_reg_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(nh_p, "a_reg_out_opt")?
                },
                "a_reg_out_opt",
            ),
            (
                b_reg_out_opt.cast::<u8>(),
                if b_reg_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(nh, "b_reg_out_opt")?
                },
                "b_reg_out_opt",
            ),
            (
                cheb_centers_out_opt.cast::<u8>(),
                if cheb_centers_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(nr_p, "cheb_centers_out_opt")?
                },
                "cheb_centers_out_opt",
            ),
            (
                cheb_radii_norm_out_opt.cast::<u8>(),
                if cheb_radii_norm_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<f64>(nr, "cheb_radii_norm_out_opt")?
                },
                "cheb_radii_norm_out_opt",
            ),
            (
                region_flags_out_opt.cast::<u8>(),
                if region_flags_out_opt.is_null() {
                    0
                } else {
                    checked_byte_len::<u32>(nr, "region_flags_out_opt")?
                },
                "region_flags_out_opt",
            ),
        ])?;

        let off_dst = if offsets_out_opt.is_null() {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(offsets_out_opt, nr_plus_1, "offsets_out_opt")? })
        };
        let a_dst = if a_reg_out_opt.is_null() || nh_p == 0 {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(a_reg_out_opt, nh_p, "a_reg_out_opt")? })
        };
        let b_dst = if b_reg_out_opt.is_null() || nh == 0 {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(b_reg_out_opt, nh, "b_reg_out_opt")? })
        };
        let c_dst = if cheb_centers_out_opt.is_null() || nr_p == 0 {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(cheb_centers_out_opt, nr_p, "cheb_centers_out_opt")? })
        };
        let r_dst = if cheb_radii_norm_out_opt.is_null() || nr == 0 {
            None
        } else {
            Some(unsafe {
                slice_from_raw_mut(cheb_radii_norm_out_opt, nr, "cheb_radii_norm_out_opt")?
            })
        };
        let f_dst = if region_flags_out_opt.is_null() || nr == 0 {
            None
        } else {
            Some(unsafe { slice_from_raw_mut(region_flags_out_opt, nr, "region_flags_out_opt")? })
        };

        if let Some(dst) = off_dst {
            dst.copy_from_slice(&inner.region_halfspace_offsets);
        }
        if let Some(dst) = a_dst {
            dst.copy_from_slice(&inner.a_reg);
        }
        if let Some(dst) = b_dst {
            dst.copy_from_slice(&inner.b_reg);
        }
        if let Some(dst) = c_dst {
            dst.copy_from_slice(&inner.cheb_centers);
        }
        if let Some(dst) = r_dst {
            dst.copy_from_slice(&inner.cheb_radii_norm);
        }
        if let Some(dst) = f_dst {
            dst.copy_from_slice(&inner.region_flags);
        }
        Ok(())
    })
}

/// Extended independent verification supporting `timeout_s` (`0.0` => unlimited) and UTF-8
/// failure-reason diagnostic export (`\n`-joined, NUL-terminated, truncated strictly on a valid
/// UTF-8 character boundary; `*reasons_len_out_opt` receives the full byte length excluding NUL).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_verify_solution_ex(
    prob: *const EmpqpProblem,
    sol: *const EmpqpSolution,
    threads: u32,
    timeout_s: f64,
    report_out: *mut EmpqpVerifyReport,
    reasons_buf_opt: *mut c_char,
    reasons_buf_cap: usize,
    reasons_len_out_opt: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if reasons_buf_opt.is_null() && reasons_buf_cap > 0 {
            return Err(err_null("reasons_buf_opt"));
        }
        let max_time_secs = validate_timeout_s(timeout_s)?;
        check_opt_aligned(reasons_len_out_opt, "reasons_len_out_opt")?;
        check_rw_disjoint(
            &[
                (prob.cast::<u8>(), size_of::<EmpqpProblem>(), "prob"),
                (sol.cast::<u8>(), size_of::<EmpqpSolution>(), "sol"),
            ],
            &[
                (
                    report_out.cast::<u8>(),
                    if report_out.is_null() {
                        0
                    } else {
                        size_of::<EmpqpVerifyReport>()
                    },
                    "report_out",
                ),
                (
                    reasons_buf_opt.cast::<u8>(),
                    if reasons_buf_opt.is_null() {
                        0
                    } else {
                        checked_byte_len::<u8>(reasons_buf_cap, "reasons_buf_opt")?
                    },
                    "reasons_buf_opt",
                ),
                (
                    reasons_len_out_opt.cast::<u8>(),
                    if reasons_len_out_opt.is_null() {
                        0
                    } else {
                        size_of::<usize>()
                    },
                    "reasons_len_out_opt",
                ),
            ],
        )?;

        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        let rep_slot = unsafe { check_non_null_mut(report_out, "report_out")? };
        let reasons_dst = if reasons_buf_opt.is_null() || reasons_buf_cap == 0 {
            None
        } else {
            Some(unsafe {
                slice_from_raw_mut(
                    reasons_buf_opt.cast::<u8>(),
                    reasons_buf_cap,
                    "reasons_buf_opt",
                )?
            })
        };
        let len_slot = if reasons_len_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(reasons_len_out_opt, "reasons_len_out_opt")? })
        };

        let cfg = VerifyConfig {
            threads: resolve_threads(threads),
            max_time_secs,
            expected_output_map: prob_ref.output_map.clone(),
            ..VerifyConfig::default()
        };
        let report = verify_solution_with_config(&prob_ref.raw, &sol_ref.inner, &cfg);
        *rep_slot = EmpqpVerifyReport::from(&report);

        let joined = report.fail_reasons.join("\n");
        let full_len = if let Some(dst) = reasons_dst {
            write_utf8_cstr_truncated(dst, &joined)
        } else {
            joined.len()
        };
        if let Some(slot) = len_slot {
            *slot = full_len;
        }
        Ok(())
    })
}

/// Run cross-solver Tier-A fair audit (and optional Tier-B exact-law deduplication for strictly
/// convex problems) certifying `emp_sol` against `prob` and auditing `ext_sol_opt` (or
/// self-auditing `emp_sol` when `ext_sol_opt == NULL`, matching `empqp-cli fair-audit prob sol`).
///
/// - Rejects `(n, p)` dimension mismatches between `prob` and `emp_sol` (or `ext_sol_opt`) with
///   `EMPQP_ERR_INVALID_ARG`.
/// - Rejects solutions with `n_regions > 0` lacking materialized primal laws (`emp_sol` in both
///   self-audit and cross-audit modes, and `ext_sol_opt` when non-NULL) with `EMPQP_ERR_INVALID_ARG`.
/// - When `compute_tier_b == 1` on a non-strictly-convex (PSD / mpLP) problem, Tier-B is safely
///   skipped (`has_tier_b = 0`, `is_strictly_convex = 0`) without failing Tier-A.
#[no_mangle]
pub unsafe extern "C" fn empqp_fair_audit(
    prob: *const EmpqpProblem,
    emp_sol: *const EmpqpSolution,
    ext_sol_opt: *const EmpqpSolution,
    compute_tier_b: u32,
    report_out: *mut EmpqpFairAuditReport,
) -> i32 {
    ffi_guard(|| {
        check_rw_disjoint(
            &[
                (prob.cast::<u8>(), size_of::<EmpqpProblem>(), "prob"),
                (emp_sol.cast::<u8>(), size_of::<EmpqpSolution>(), "emp_sol"),
                (
                    ext_sol_opt.cast::<u8>(),
                    if ext_sol_opt.is_null() {
                        0
                    } else {
                        size_of::<EmpqpSolution>()
                    },
                    "ext_sol_opt",
                ),
            ],
            &[(
                report_out.cast::<u8>(),
                if report_out.is_null() {
                    0
                } else {
                    size_of::<EmpqpFairAuditReport>()
                },
                "report_out",
            )],
        )?;

        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let emp_ref = unsafe { check_non_null(emp_sol, "emp_sol")? };
        let (ext_ref, ext_label) = if ext_sol_opt.is_null() {
            (emp_ref, "emp_sol")
        } else {
            (
                unsafe { check_non_null(ext_sol_opt, "ext_sol_opt")? },
                "ext_sol_opt",
            )
        };
        let want_tier_b = check_bool_flag(compute_tier_b, "compute_tier_b")?;
        let rep_slot = unsafe { check_non_null_mut(report_out, "report_out")? };

        let emp_inner = &emp_ref.inner;
        if emp_inner.n != prob_ref.raw.n || emp_inner.p != prob_ref.raw.p {
            return Err(err_arg(format!(
                "emp_sol dims (n={}, p={}) do not match prob dims (n={}, p={})",
                emp_inner.n, emp_inner.p, prob_ref.raw.n, prob_ref.raw.p
            )));
        }
        if emp_inner.n_regions > 0 && !emp_inner.has_primal_laws() {
            return Err(err_arg(
                "emp_sol must contain materialized primal laws for fair audit",
            ));
        }

        let ext_inner = &ext_ref.inner;
        if !ext_sol_opt.is_null() {
            if ext_inner.n != prob_ref.raw.n || ext_inner.p != prob_ref.raw.p {
                return Err(err_arg(format!(
                    "ext_sol_opt dims (n={}, p={}) do not match prob dims (n={}, p={})",
                    ext_inner.n, ext_inner.p, prob_ref.raw.n, prob_ref.raw.p
                )));
            }
            if ext_inner.n_regions > 0 && !ext_inner.has_primal_laws() {
                return Err(err_arg(
                    "ext_sol_opt must contain materialized primal laws for Tier-A fair audit",
                ));
            }
        }

        let t0 = Instant::now();
        let mut out = EmpqpFairAuditReport::default();

        let mut regions = try_vec_with_capacity(ext_inner.n_regions, "ext_regions")?;
        for r in 0..ext_inner.n_regions {
            let (a_orig, b_orig) = ext_inner.region_halfspaces(r);
            let (f_z, g_z) = ext_inner
                .region_law(r)
                .ok_or_else(|| err_arg(format!("{ext_label} missing primal law")))?;
            regions.push(ExternalRegion {
                a_orig: try_alloc_copy(a_orig, "ext_a_orig")?,
                b_orig: try_alloc_copy(b_orig, "ext_b_orig")?,
                f_z: try_alloc_copy(f_z, "ext_f_z")?,
                g_z: try_alloc_copy(g_z, "ext_g_z")?,
            });
        }
        let ext_table = ExternalTable::new(ext_inner.n, ext_inner.p, regions);
        let tier_a = audit_external_tier_a(&prob_ref.raw, &emp_ref.inner, &ext_table);
        out.n_emp_ge_1e7 = tier_a.n_emp_ge_rmin as u64;
        out.n_emp_gt_1e6 = tier_a.n_emp_gt_1e6 as u64;
        out.n_certified_witnesses = tier_a.n_certified_witnesses as u64;
        out.n_evaluated = tier_a.n_evaluated as u64;
        out.n_unresolved = tier_a.n_unresolved as u64;
        out.n_ext = ext_inner.n_regions as u64;
        out.missed_uncovered = tier_a.missed_uncovered as u64;
        out.missed_infeasible = tier_a.missed_infeasible as u64;
        out.missed_suboptimal = tier_a.missed_suboptimal as u64;
        out.missed_total = tier_a.missed_total as u64;
        out.missed_upper_bound = tier_a.missed_upper_bound as u64;
        out.strict_status = audit_status_to_code(tier_a.strict_status);
        out.relaxed_status = audit_status_to_code(tier_a.relaxed_status);

        if want_tier_b {
            if let Ok(tb) = compute_tier_b_distinct_laws(&prob_ref.raw, &emp_ref.inner) {
                out.has_tier_b = 1;
                out.is_strictly_convex = i32::from(tb.is_strictly_convex);
                out.n_distinct_laws_gt_1e6 = tb.n_distinct_laws_gt_1e6 as u64;
            } else {
                out.has_tier_b = 0;
                out.is_strictly_convex =
                    i32::from(emp_ref.inner.problem_class == ProblemClass::StrictConvexQp);
                out.n_distinct_laws_gt_1e6 = 0;
            }
        } else {
            out.has_tier_b = 0;
            out.is_strictly_convex =
                i32::from(emp_ref.inner.problem_class == ProblemClass::StrictConvexQp);
        }

        out.runtime_secs = t0.elapsed().as_secs_f64();
        *rep_slot = out;
        Ok(())
    })
}
