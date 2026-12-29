//! Freestanding zero-heap embedded C99 code generation FFI entry points (`codegen`).
//!
//! # Architectural Boundary
//! Exposes [`empqp_codegen_c::generate_c99`] behind a panic-safe, leak-free C99 ABI owning
//! NUL-terminated UTF-8 `.h`/`.c` buffers and exact zero-padding [`EmpqpCodegenWcet`] telemetry.

use std::ffi::{c_char, CStr, CString};
use std::fs;
use std::path::Path;
use std::ptr;

use empqp_codegen_c::{
    generate_c99, CodegenError, CodegenIndexMode, CodegenOptions, OhddCodegenConfig, ScalarType,
    WcetReport, DEFAULT_MAX_BVH_LEAF_SIZE, DEFAULT_PREFIX,
};

use crate::error::{
    check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned, cstr_to_str, err_arg,
    err_null, ffi_guard, ffi_guard_void, slice_from_raw, try_alloc_copy, FfiResult, EMPQP_ERR_IO,
};
use crate::types::EmpqpSolution;

// ---------------------------------------------------------------------------
// ABI Constants & `#[repr(C)]` POD Structs
// ---------------------------------------------------------------------------

/// Flat Binned-SAH BVH codegen index mode (`EmpqpCodegenOptions::index_mode`).
pub const EMPQP_CODEGEN_INDEX_BVH: u32 = 0;
/// Zero-backtracking Tøndel OHDD codegen index mode (`EmpqpCodegenOptions::index_mode`).
pub const EMPQP_CODEGEN_INDEX_TONDEL_OHDD: u32 = 1;

/// 64-bit IEEE-754 `double` C99 scalar precision (`EmpqpCodegenOptions::scalar_type`).
pub const EMPQP_CODEGEN_SCALAR_F64: u32 = 0;
/// 32-bit IEEE-754 `float` C99 scalar precision (`EmpqpCodegenOptions::scalar_type`).
pub const EMPQP_CODEGEN_SCALAR_F32: u32 = 1;

/// Opaque handle owning generated C99 `.h`/`.c` source buffers and static WCET report.
pub struct EmpqpCodegenOutput {
    prefix: String,
    header_c: CString,
    header_len: usize,
    source_c: CString,
    source_len: usize,
    wcet: EmpqpCodegenWcet,
}

/// Embedded C99 codegen configuration passed to `empqp_solution_codegen_c99`.
///
/// Layout: 56 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EmpqpCodegenOptions {
    /// `-1.0` => default (`1e-7` for F64, `1e-5` for F32); finite `>= 0.0` => explicit override.
    pub tol_override: f64,
    /// OHDD dual-branch guard `eps_frag` (`0.0` => auto-calibrated).
    pub ohdd_eps_frag: f64,
    /// `EMPQP_CODEGEN_INDEX_BVH` (0) or `EMPQP_CODEGEN_INDEX_TONDEL_OHDD` (1).
    pub index_mode: u32,
    /// `EMPQP_CODEGEN_SCALAR_F64` (0) or `EMPQP_CODEGEN_SCALAR_F32` (1).
    pub scalar_type: u32,
    /// Emit ISO C99 compile-time static assertions (`0` = off, `1` = on).
    pub emit_static_asserts: u32,
    /// Maximum regions per BVH leaf (`0` => default `8`).
    pub max_bvh_leaf_size: u32,
    /// Maximum regions per OHDD leaf (`0` => default `4`).
    pub ohdd_max_leaf: u32,
    /// Maximum OHDD depth (`0` => auto).
    pub ohdd_max_depth: u32,
    /// Hard internal node cap for OHDD (`0` => default `500_000`).
    pub ohdd_max_nodes: u32,
    /// Enable 128-bit Zobrist subset DAG merging (`0` = off, `1` = on).
    pub ohdd_enable_dag: u32,
    /// Maximum alternate dual-branch leaves (`0` => strict zero-backtrack).
    pub ohdd_max_dual: u32,
    /// Reserved for future flags; must be `0`.
    pub reserved_flags: u32,
}

impl Default for EmpqpCodegenOptions {
    fn default() -> Self {
        Self {
            tol_override: -1.0,
            ohdd_eps_frag: 0.0,
            index_mode: EMPQP_CODEGEN_INDEX_BVH,
            scalar_type: EMPQP_CODEGEN_SCALAR_F64,
            emit_static_asserts: 1,
            max_bvh_leaf_size: 0,
            ohdd_max_leaf: 0,
            ohdd_max_depth: 0,
            ohdd_max_nodes: 0,
            ohdd_enable_dag: 0,
            ohdd_max_dual: 0,
            reserved_flags: 0,
        }
    }
}

/// Static Flash, Stack, and WCET report mirrored from [`WcetReport`].
///
/// Layout: 136 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EmpqpCodegenWcet {
    pub flash_bytes_total: u64,
    pub flash_bytes_bvh: u64,
    pub flash_bytes_ohdd: u64,
    pub flash_bytes_halfspaces: u64,
    pub flash_bytes_laws: u64,
    pub stack_bytes_est: u64,
    pub worst_case_halfspace_dots: u64,
    pub worst_case_flops: u64,
    pub n_regions: u64,
    pub n_bvh_nodes: u64,
    pub n_halfspaces: u64,
    pub n_out: u64,
    pub index_mode: u32,
    pub max_bvh_depth: u32,
    pub ohdd_max_depth: u32,
    pub ohdd_n_internal: u32,
    pub ohdd_n_leaves: u32,
    pub ohdd_n_planes: u32,
    pub ohdd_max_leaf_regions: u32,
    pub ohdd_max_leaf_halfspaces: u32,
    pub ohdd_max_dual_branches: u32,
    pub ohdd_dag_merges: u32,
}

impl From<&WcetReport> for EmpqpCodegenWcet {
    fn from(w: &WcetReport) -> Self {
        let idx_code = match w.index_mode {
            CodegenIndexMode::Bvh => EMPQP_CODEGEN_INDEX_BVH,
            CodegenIndexMode::TondelOhdd => EMPQP_CODEGEN_INDEX_TONDEL_OHDD,
        };
        Self {
            flash_bytes_total: w.flash_bytes_total as u64,
            flash_bytes_bvh: w.flash_bytes_bvh as u64,
            flash_bytes_ohdd: w.flash_bytes_ohdd as u64,
            flash_bytes_halfspaces: w.flash_bytes_halfspaces as u64,
            flash_bytes_laws: w.flash_bytes_laws as u64,
            stack_bytes_est: w.stack_bytes_est as u64,
            worst_case_halfspace_dots: w.worst_case_halfspace_dots as u64,
            worst_case_flops: w.worst_case_flops as u64,
            n_regions: w.n_regions as u64,
            n_bvh_nodes: w.n_bvh_nodes as u64,
            n_halfspaces: w.n_halfspaces as u64,
            n_out: w.n_out as u64,
            index_mode: idx_code,
            max_bvh_depth: w.max_bvh_depth as u32,
            ohdd_max_depth: w.ohdd_max_depth as u32,
            ohdd_n_internal: w.ohdd_n_internal as u32,
            ohdd_n_leaves: w.ohdd_n_leaves as u32,
            ohdd_n_planes: w.ohdd_n_planes as u32,
            ohdd_max_leaf_regions: w.ohdd_max_leaf_regions as u32,
            ohdd_max_leaf_halfspaces: w.ohdd_max_leaf_halfspaces as u32,
            ohdd_max_dual_branches: w.ohdd_max_dual_branches as u32,
            ohdd_dag_merges: w.ohdd_dag_merges as u32,
        }
    }
}

fn check_bool_u32(v: u32, name: &str) -> FfiResult<bool> {
    match v {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(err_arg(format!("`{name}` must be 0 or 1, got {v}"))),
    }
}

fn build_codegen_options(
    prefix: &str,
    cfg: &EmpqpCodegenOptions,
    u_indices: Option<Vec<usize>>,
) -> FfiResult<CodegenOptions> {
    if cfg.reserved_flags != 0 {
        return Err(err_arg(format!(
            "invalid reserved_flags {} (must be 0)",
            cfg.reserved_flags
        )));
    }
    let index_mode = match cfg.index_mode {
        EMPQP_CODEGEN_INDEX_BVH => CodegenIndexMode::Bvh,
        EMPQP_CODEGEN_INDEX_TONDEL_OHDD => CodegenIndexMode::TondelOhdd,
        other => {
            return Err(err_arg(format!(
                "invalid index_mode {other} (expected 0=Bvh or 1=TondelOhdd)"
            )))
        }
    };
    let scalar = match cfg.scalar_type {
        EMPQP_CODEGEN_SCALAR_F64 => ScalarType::F64,
        EMPQP_CODEGEN_SCALAR_F32 => ScalarType::F32,
        other => {
            return Err(err_arg(format!(
                "invalid scalar_type {other} (expected 0=F64 or 1=F32)"
            )))
        }
    };
    let emit_static_asserts = check_bool_u32(cfg.emit_static_asserts, "emit_static_asserts")?;
    let ohdd_enable_dag = check_bool_u32(cfg.ohdd_enable_dag, "ohdd_enable_dag")?;
    let tol_override = if cfg.tol_override == -1.0 {
        None
    } else if cfg.tol_override.is_finite() && cfg.tol_override >= 0.0 {
        Some(cfg.tol_override)
    } else {
        return Err(err_arg(format!(
            "invalid tol_override {} (expected -1.0 for default or finite >= 0.0)",
            cfg.tol_override
        )));
    };
    if !cfg.ohdd_eps_frag.is_finite() || cfg.ohdd_eps_frag < 0.0 {
        return Err(err_arg(format!(
            "invalid ohdd_eps_frag {} (must be finite and >= 0.0)",
            cfg.ohdd_eps_frag
        )));
    }

    let mut ohdd = OhddCodegenConfig::default();
    if cfg.ohdd_max_leaf > 0 {
        ohdd.max_leaf = cfg.ohdd_max_leaf as usize;
    }
    ohdd.max_depth = cfg.ohdd_max_depth as usize;
    if cfg.ohdd_max_nodes > 0 {
        ohdd.max_nodes = cfg.ohdd_max_nodes as usize;
    }
    ohdd.enable_dag = ohdd_enable_dag;
    ohdd.max_dual_branches = cfg.ohdd_max_dual as usize;
    ohdd.eps_frag = cfg.ohdd_eps_frag;

    let mut opts = CodegenOptions::default()
        .with_prefix(prefix)
        .with_scalar(scalar)
        .with_index_mode(index_mode)
        .with_ohdd_config(ohdd)
        .with_static_asserts(emit_static_asserts)
        .with_max_bvh_leaf_size(if cfg.max_bvh_leaf_size > 0 {
            cfg.max_bvh_leaf_size as usize
        } else {
            DEFAULT_MAX_BVH_LEAF_SIZE
        });
    if let Some(t) = tol_override {
        opts = opts.with_tol_override(t);
    }
    if let Some(idxs) = u_indices {
        opts = opts.with_output_indices(idxs);
    }
    Ok(opts)
}

// ---------------------------------------------------------------------------
// Extern "C" Entry Points
// ---------------------------------------------------------------------------

/// Return default-initialized [`EmpqpCodegenOptions`].
#[no_mangle]
pub extern "C" fn empqp_codegen_options_default() -> EmpqpCodegenOptions {
    EmpqpCodegenOptions::default()
}

/// Generate self-contained ISO C99 `.h`/`.c` source code and static WCET report from `sol`.
#[no_mangle]
pub unsafe extern "C" fn empqp_solution_codegen_c99(
    sol: *const EmpqpSolution,
    prefix_utf8_opt: *const c_char,
    opts_opt: *const EmpqpCodegenOptions,
    u_indices_opt: *const usize,
    n_u_indices: usize,
    out_codegen: *mut *mut EmpqpCodegenOutput,
) -> i32 {
    ffi_guard(|| {
        if out_codegen.is_null() {
            return Err(err_null("out_codegen"));
        }
        check_no_overlap(opts_opt, 1, out_codegen, 1, "opts_opt", "out_codegen")?;
        check_no_overlap(sol, 1, out_codegen, 1, "sol", "out_codegen")?;
        if !prefix_utf8_opt.is_null() {
            let raw_prefix_len =
                unsafe { CStr::from_ptr(prefix_utf8_opt).to_bytes_with_nul().len() };
            check_no_overlap(
                prefix_utf8_opt,
                raw_prefix_len,
                out_codegen,
                1,
                "prefix_utf8_opt",
                "out_codegen",
            )?;
        }
        if sol.is_null() {
            unsafe {
                *check_non_null_mut(out_codegen, "out_codegen")? = ptr::null_mut();
            }
            return Err(err_null("sol"));
        }
        let sol_ref = unsafe { check_non_null(sol, "sol")? };
        if n_u_indices > 0 {
            if u_indices_opt.is_null() {
                unsafe {
                    *check_non_null_mut(out_codegen, "out_codegen")? = ptr::null_mut();
                }
                return Err(err_null("u_indices_opt"));
            }
            if n_u_indices > sol_ref.inner.n {
                unsafe {
                    *check_non_null_mut(out_codegen, "out_codegen")? = ptr::null_mut();
                }
                return Err(err_arg(format!(
                    "n_u_indices ({n_u_indices}) exceeds solution dimension n ({})",
                    sol_ref.inner.n
                )));
            }
            check_no_overlap(
                u_indices_opt,
                n_u_indices,
                out_codegen,
                1,
                "u_indices_opt",
                "out_codegen",
            )?;
        }
        unsafe {
            *check_non_null_mut(out_codegen, "out_codegen")? = ptr::null_mut();
        }

        let prefix = if prefix_utf8_opt.is_null() {
            DEFAULT_PREFIX.to_string()
        } else {
            unsafe { cstr_to_str(prefix_utf8_opt, "prefix_utf8_opt")? }.to_string()
        };
        let cfg = if opts_opt.is_null() {
            EmpqpCodegenOptions::default()
        } else {
            *unsafe { check_non_null(opts_opt, "opts_opt")? }
        };

        let u_indices = if n_u_indices == 0 {
            if !u_indices_opt.is_null() {
                return Err(err_arg(
                    "u_indices_opt must be NULL when n_u_indices == 0 (pass NULL/0 for full z*)",
                ));
            }
            None
        } else {
            let slice = unsafe { slice_from_raw(u_indices_opt, n_u_indices, "u_indices_opt")? };
            Some(try_alloc_copy(slice, "u_indices_opt")?)
        };

        if sol_ref.inner.n_regions == 0 {
            return Err(err_arg(
                "cannot generate C99 for empty ExplicitSolution (0 regions)",
            ));
        }

        let opts = build_codegen_options(&prefix, &cfg, u_indices)?;
        let generated = generate_c99(&sol_ref.inner, &opts).map_err(|e| match e {
            CodegenError::IoError(io_e) => (EMPQP_ERR_IO, format!("codegen I/O error: {io_e}")),
            other => err_arg(other.to_string()),
        })?;

        let header_len = generated.header_h.len();
        let source_len = generated.source_c.len();
        let header_c = CString::new(generated.header_h)
            .map_err(|_| err_arg("generated header unexpectedly contained interior NUL byte"))?;
        let source_c = CString::new(generated.source_c)
            .map_err(|_| err_arg("generated source unexpectedly contained interior NUL byte"))?;
        let wcet = EmpqpCodegenWcet::from(&generated.wcet);

        let boxed = Box::new(EmpqpCodegenOutput {
            prefix,
            header_c,
            header_len,
            source_c,
            source_len,
            wcet,
        });
        unsafe {
            *check_non_null_mut(out_codegen, "out_codegen")? = Box::into_raw(boxed);
        }
        Ok(())
    })
}

/// Borrow NUL-terminated UTF-8 `.h` header source (valid until `empqp_codegen_output_free`).
#[no_mangle]
pub unsafe extern "C" fn empqp_codegen_output_header(
    out: *const EmpqpCodegenOutput,
    ptr_out: *mut *const c_char,
    len_out_opt: *mut usize,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(out, 1, ptr_out, 1, "out", "ptr_out")?;
        check_no_overlap(out, 1, len_out_opt, 1, "out", "len_out_opt")?;
        check_no_overlap(ptr_out, 1, len_out_opt, 1, "ptr_out", "len_out_opt")?;
        check_opt_aligned(len_out_opt, "len_out_opt")?;
        let ptr_slot = unsafe { check_non_null_mut(ptr_out, "ptr_out")? };
        *ptr_slot = ptr::null();
        let out_ref = unsafe { check_non_null(out, "out")? };
        *ptr_slot = out_ref.header_c.as_ptr();
        if !len_out_opt.is_null() {
            unsafe {
                *len_out_opt = out_ref.header_len;
            }
        }
        Ok(())
    })
}

/// Borrow NUL-terminated UTF-8 `.c` implementation source (valid until `empqp_codegen_output_free`).
#[no_mangle]
pub unsafe extern "C" fn empqp_codegen_output_source(
    out: *const EmpqpCodegenOutput,
    ptr_out: *mut *const c_char,
    len_out_opt: *mut usize,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(out, 1, ptr_out, 1, "out", "ptr_out")?;
        check_no_overlap(out, 1, len_out_opt, 1, "out", "len_out_opt")?;
        check_no_overlap(ptr_out, 1, len_out_opt, 1, "ptr_out", "len_out_opt")?;
        check_opt_aligned(len_out_opt, "len_out_opt")?;
        let ptr_slot = unsafe { check_non_null_mut(ptr_out, "ptr_out")? };
        *ptr_slot = ptr::null();
        let out_ref = unsafe { check_non_null(out, "out")? };
        *ptr_slot = out_ref.source_c.as_ptr();
        if !len_out_opt.is_null() {
            unsafe {
                *len_out_opt = out_ref.source_len;
            }
        }
        Ok(())
    })
}

/// Copy exact static Flash/Stack/WCET metrics from `out` into `wcet_out`.
#[no_mangle]
pub unsafe extern "C" fn empqp_codegen_output_wcet(
    out: *const EmpqpCodegenOutput,
    wcet_out: *mut EmpqpCodegenWcet,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(out, 1, wcet_out, 1, "out", "wcet_out")?;
        let out_ref = unsafe { check_non_null(out, "out")? };
        let wcet_slot = unsafe { check_non_null_mut(wcet_out, "wcet_out")? };
        *wcet_slot = out_ref.wcet;
        Ok(())
    })
}

/// Write `<out_dir_utf8>/<prefix>.h` and `<out_dir_utf8>/<prefix>.c` to disk.
#[no_mangle]
pub unsafe extern "C" fn empqp_codegen_output_write_files(
    out: *const EmpqpCodegenOutput,
    out_dir_utf8: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let out_ref = unsafe { check_non_null(out, "out")? };
        if out_dir_utf8.is_null() {
            return Err(err_null("out_dir_utf8"));
        }
        let dir_str = unsafe { cstr_to_str(out_dir_utf8, "out_dir_utf8")? };
        if dir_str.is_empty() {
            return Err(err_arg("`out_dir_utf8` must not be empty"));
        }
        let dir = Path::new(dir_str);
        fs::create_dir_all(dir).map_err(|e| {
            (
                EMPQP_ERR_IO,
                format!("failed to create dir `{dir_str}`: {e}"),
            )
        })?;
        let h_path = dir.join(format!("{}.h", out_ref.prefix));
        let c_path = dir.join(format!("{}.c", out_ref.prefix));
        fs::write(&h_path, out_ref.header_c.as_bytes()).map_err(|e| {
            (
                EMPQP_ERR_IO,
                format!("failed to write `{}`: {e}", h_path.display()),
            )
        })?;
        fs::write(&c_path, out_ref.source_c.as_bytes()).map_err(|e| {
            (
                EMPQP_ERR_IO,
                format!("failed to write `{}`: {e}", c_path.display()),
            )
        })?;
        Ok(())
    })
}

/// Free an [`EmpqpCodegenOutput`] handle (`NULL` is a safe no-op).
#[no_mangle]
pub unsafe extern "C" fn empqp_codegen_output_free(out: *mut EmpqpCodegenOutput) {
    ffi_guard_void(|| {
        if !out.is_null() {
            drop(unsafe { Box::from_raw(out) });
        }
    });
}
