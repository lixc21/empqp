//! C ABI entrypoints exported by `libempqp_cuda` (`cdylib`) for Python (`ctypes`) and C/C++.
//!
//! Exposes both [`CudaExplicitTable`] and [`CudaParetoTable`] with zero-copy GPU-resident device
//! tensor pointers (`data_ptr()`), O(1) warm-start `prev_slot` fast paths, optional analytical
//! Jacobians `F_z = dz*/dtheta`, and host-staged pinned DMA evaluation. Every entrypoint is guarded
//! by `catch_unwind`, checked overflow arithmetic, pointer alignment checks, and disjoint byte-range
//! overlap checks so malformed FFI inputs never trigger Rust aliasing UB or unwind across C ABI.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use empqp_core::types::{ExplicitSolution, MpqpRaw};
use empqp_online::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};

use crate::{CudaExplicitTable, CudaParetoTable, CudaParetoTiming, CudaPrecision, CudaTiming};

static FALLBACK_TLS_ERR: &[u8] = b"thread-local error storage unavailable\0";

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap());
    let _ = LAST_ERR.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = cs;
        }
    });
}

fn clear_last_error() {
    let _ = LAST_ERR.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = CString::new("").unwrap();
        }
    });
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic across FFI boundary: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic across FFI boundary: {s}")
    } else {
        "internal panic across FFI boundary".to_string()
    }
}

fn ffi_guard_i32<F: FnOnce() -> i32>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(payload) => {
            set_last_error(format_panic_payload(payload));
            -99
        }
    }
}

fn check_slice_len_bytes<T>(n_elems: usize, name: &str) -> Result<usize, String> {
    let bytes = n_elems
        .checked_mul(size_of::<T>())
        .ok_or_else(|| format!("{name} byte length overflow"))?;
    if bytes > isize::MAX as usize {
        return Err(format!("{name} byte length {bytes} exceeds isize::MAX"));
    }
    Ok(n_elems)
}

fn check_aligned_const<T>(ptr: *const T, name: &str) -> Result<(), String> {
    let align = align_of::<T>();
    if align > 1 && !(ptr as usize).is_multiple_of(align) {
        return Err(format!(
            "{name} pointer {:p} is not aligned to {align} bytes",
            ptr
        ));
    }
    Ok(())
}

fn check_aligned_mut<T>(ptr: *mut T, name: &str) -> Result<(), String> {
    let align = align_of::<T>();
    if align > 1 && !(ptr as usize).is_multiple_of(align) {
        return Err(format!(
            "{name} pointer {:p} is not aligned to {align} bytes",
            ptr
        ));
    }
    Ok(())
}

/// Verify that no mutable byte interval overlaps with any other non-empty byte interval
/// (mutable or immutable) before constructing Rust slices or launching CUDA kernels.
fn check_no_overlap_labeled(
    ranges: &[(usize, usize, bool, &str)],
    space: &str,
) -> Result<(), String> {
    for &(addr, len, _, name) in ranges {
        if addr != 0 && len > 0 && addr.checked_add(len).is_none() {
            return Err(format!("{name} address range overflows pointer space"));
        }
    }
    for i in 0..ranges.len() {
        let (a_start, a_len, a_mut, a_name) = ranges[i];
        if a_start == 0 || a_len == 0 {
            continue;
        }
        let a_end = a_start + a_len;
        for &(b_start, b_len, b_mut, b_name) in &ranges[(i + 1)..] {
            if b_start == 0 || b_len == 0 {
                continue;
            }
            if !a_mut && !b_mut {
                continue;
            }
            let b_end = b_start + b_len;
            if a_start < b_end && b_start < a_end {
                return Err(format!(
                    "overlapping {space} buffers: {a_name} overlaps {b_name}"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn check_no_overlap(ranges: &[(usize, usize, bool, &str)]) -> Result<(), String> {
    check_no_overlap_labeled(ranges, "host")
}

fn resolve_c_api_threads(threads: u32) -> usize {
    if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 64))
            .unwrap_or(1)
    } else {
        (threads as usize).clamp(1, 256)
    }
}

#[repr(C)]
#[derive(Default)]
pub struct EmpqpCudaCTiming {
    pub h2d_ms: f64,
    pub kernel_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
    pub kernel_qps_per_sec: f64,
    pub qps_per_sec: f64,
}

impl From<CudaTiming> for EmpqpCudaCTiming {
    fn from(t: CudaTiming) -> Self {
        Self {
            h2d_ms: t.h2d_ms,
            kernel_ms: t.kernel_ms,
            d2h_ms: t.d2h_ms,
            total_ms: t.total_ms,
            kernel_qps_per_sec: t.kernel_qps_per_sec,
            qps_per_sec: t.qps_per_sec,
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub struct EmpqpCudaCTableMeta {
    pub n: u32,
    pub p: u32,
    pub n_regions: u32,
    pub n_bvh_nodes: u32,
    pub n_halfspaces: u32,
    pub precision: u32,
    pub kernel_path: u32,
    pub has_primal_laws: u32,
    pub vram_bytes: u64,
    pub smem_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct EmpqpCudaCParetoMeta {
    pub n: u32,
    pub m: u32,
    pub p: u32,
    pub n_regions: u32,
    pub vram_bytes: u64,
    pub tree_bytes: u64,
    pub hot_hrep_bytes: u64,
    pub hot_law_bytes: u64,
    pub bvh_bytes: u64,
    pub cold_i8_bytes: u64,
    pub active_sets_bytes: u64,
    pub qp_core_bytes: u64,
    pub exact_hrep_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct EmpqpCudaCParetoTiming {
    pub total_ms: f64,
    pub mqps: f64,
    pub route_ms: f64,
    pub sort_ms: f64,
    pub leaf8_hot_ms: f64,
    pub extra_nbr_esc_ms: f64,
    pub p2_trav_ms: f64,
    pub p2_cert_ms: f64,
    pub p2_retry_ms: f64,
    pub n_miss1: u32,
    pub n_esc: u32,
    pub n_p2_miss: u32,
    pub n_p2_retry: u32,
    pub n_warm_hits: u32,
    pub _pad: u32,
}

impl From<CudaParetoTiming> for EmpqpCudaCParetoTiming {
    fn from(t: CudaParetoTiming) -> Self {
        Self {
            total_ms: t.total_ms,
            mqps: t.mqps,
            route_ms: t.route_ms,
            sort_ms: t.sort_ms,
            leaf8_hot_ms: t.leaf8_hot_ms,
            extra_nbr_esc_ms: t.extra_nbr_esc_ms,
            p2_trav_ms: t.p2_trav_ms,
            p2_cert_ms: t.p2_cert_ms,
            p2_retry_ms: t.p2_retry_ms,
            n_miss1: t.n_miss1,
            n_esc: t.n_esc,
            n_p2_miss: t.n_p2_miss,
            n_p2_retry: t.n_p2_retry,
            n_warm_hits: t.n_warm_hits,
            _pad: 0,
        }
    }
}

#[no_mangle]
pub extern "C" fn empqp_cuda_rs_is_available() -> i32 {
    ffi_guard_i32(|| if crate::is_cuda_available() { 1 } else { 0 })
}

#[no_mangle]
pub extern "C" fn empqp_cuda_rs_last_error() -> *const c_char {
    match catch_unwind(AssertUnwindSafe(|| {
        LAST_ERR
            .try_with(|cell| {
                cell.try_borrow()
                    .map(|c| c.as_ptr())
                    .unwrap_or(FALLBACK_TLS_ERR.as_ptr() as *const c_char)
            })
            .unwrap_or(FALLBACK_TLS_ERR.as_ptr() as *const c_char)
    })) {
        Ok(ptr) => ptr,
        Err(_) => FALLBACK_TLS_ERR.as_ptr() as *const c_char,
    }
}

/// Load a `.empqpsol` / `.empsol` binary file directly into a GPU [`CudaExplicitTable`].
///
/// Pass `tol < 0.0` to use the precision default (`1e-5` for `F32`, `1e-7` for `F64`/`MixedF32F64`).
/// Returns `0` on success, non-zero on error (inspect `empqp_cuda_rs_last_error()`).
///
/// # Safety
/// `path_utf8` must be a valid NUL-terminated UTF-8 string and `out_handle` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_table_from_empqpsol(
    path_utf8: *const c_char,
    precision: u32,
    tol: f64,
    device_id: i32,
    out_handle: *mut *mut c_void,
) -> i32 {
    ffi_guard_i32(|| {
        clear_last_error();
        if path_utf8.is_null() || out_handle.is_null() {
            set_last_error("null pointer passed to empqp_cuda_rs_table_from_empqpsol");
            return -1;
        }
        if let Err(msg) = check_aligned_mut(out_handle, "out_handle") {
            set_last_error(msg);
            return -1;
        }
        *out_handle = std::ptr::null_mut();

        if device_id < 0 {
            set_last_error(format!("invalid negative device_id {device_id}"));
            return -2;
        }
        let Some(prec) = CudaPrecision::from_u32(precision) else {
            set_last_error(format!("invalid precision code {precision}"));
            return -2;
        };
        if tol.is_nan() || tol.is_infinite() {
            set_last_error(format!("non-finite tol {tol}"));
            return -2;
        }
        let path_str = match CStr::from_ptr(path_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 path: {e}"));
                return -3;
            }
        };
        let sol = match ExplicitSolution::load_empqpsol(path_str) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("failed to load empqpsol: {e}"));
                return -4;
            }
        };
        let eff_tol = if tol < 0.0 { prec.default_tol() } else { tol };
        let table = match CudaExplicitTable::from_solution_on_device(&sol, prec, eff_tol, device_id)
        {
            Ok(t) => t,
            Err(e) => {
                set_last_error(e.to_string());
                return -5;
            }
        };
        *out_handle = Box::into_raw(Box::new(table)) as *mut c_void;
        0
    })
}

/// Destroy a table handle created by [`empqp_cuda_rs_table_from_empqpsol`].
///
/// # Safety
/// `handle` must be null or a valid pointer previously returned by `empqp_cuda_rs_table_from_empqpsol`.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_table_free(handle: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle as *mut CudaExplicitTable));
        }
    }));
}

/// Query table metadata (`n`, `p`, `n_regions`, `kernel_path`, `vram_bytes`, `smem_bytes`).
///
/// # Safety
/// `handle` and `out_meta` must be non-null valid pointers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_table_meta(
    handle: *const c_void,
    out_meta: *mut EmpqpCudaCTableMeta,
) -> i32 {
    ffi_guard_i32(|| {
        clear_last_error();
        if handle.is_null() || out_meta.is_null() {
            set_last_error("null pointer passed to empqp_cuda_rs_table_meta");
            return -1;
        }
        if let Err(msg) = check_aligned_mut(out_meta, "out_meta") {
            set_last_error(msg);
            return -1;
        }
        let table = &*(handle as *const CudaExplicitTable);
        let to_u32 = |val: usize, name: &str| -> Result<u32, String> {
            u32::try_from(val).map_err(|_| format!("{name}={val} exceeds u32::MAX"))
        };
        let (Ok(n), Ok(p), Ok(n_regions), Ok(n_bvh_nodes), Ok(n_halfspaces)) = (
            to_u32(table.n(), "n"),
            to_u32(table.p(), "p"),
            to_u32(table.n_regions(), "n_regions"),
            to_u32(table.n_bvh_nodes(), "n_bvh_nodes"),
            to_u32(table.n_halfspaces(), "n_halfspaces"),
        ) else {
            set_last_error("table metadata dimension exceeds u32::MAX");
            return -2;
        };
        *out_meta = EmpqpCudaCTableMeta {
            n,
            p,
            n_regions,
            n_bvh_nodes,
            n_halfspaces,
            precision: table.precision() as u32,
            kernel_path: table.kernel_path() as u32,
            has_primal_laws: u32::from(table.has_primal_laws()),
            vram_bytes: table.vram_bytes(),
            smem_bytes: table.smem_bytes(),
        };
        0
    })
}

struct ValidatedLengths {
    theta_len: usize,
    z_len: usize,
    jac_len: usize,
}

#[allow(clippy::too_many_arguments)]
fn validate_eval_buffers<T, Timing>(
    space: &str,
    n: usize,
    p: usize,
    n_batch: usize,
    theta_ptr: *const T,
    prev_slot_ptr: *const u32,
    z_ptr: *mut T,
    reg_ptr: *mut u32,
    status_ptr: *mut u8,
    jac_ptr: *mut T,
    timing_ptr: *mut Timing,
    check_timing_overlap: bool,
    names: (&str, &str, &str, &str, &str, &str),
) -> Result<ValidatedLengths, String> {
    let (n_th, n_prev, n_z, n_reg, n_st, n_jac) = names;
    if theta_ptr.is_null() || z_ptr.is_null() {
        return Err(format!("null {n_th} or {n_z} pointer"));
    }
    check_aligned_const(theta_ptr, n_th)?;
    check_aligned_mut(z_ptr, n_z)?;
    let theta_len = n_batch
        .checked_mul(p)
        .ok_or_else(|| "n_batch * p overflow".to_string())
        .and_then(|len| check_slice_len_bytes::<T>(len, n_th))?;
    let z_len = n_batch
        .checked_mul(n)
        .ok_or_else(|| "n_batch * n overflow".to_string())
        .and_then(|len| check_slice_len_bytes::<T>(len, n_z))?;
    let prev_bytes = if prev_slot_ptr.is_null() {
        0usize
    } else {
        check_aligned_const(prev_slot_ptr, n_prev)?;
        check_slice_len_bytes::<u32>(n_batch, n_prev)?;
        n_batch * size_of::<u32>()
    };
    let reg_bytes = if reg_ptr.is_null() {
        0usize
    } else {
        check_aligned_mut(reg_ptr, n_reg)?;
        check_slice_len_bytes::<u32>(n_batch, n_reg)?;
        n_batch * size_of::<u32>()
    };
    let st_bytes = if status_ptr.is_null() {
        0usize
    } else {
        check_slice_len_bytes::<u8>(n_batch, n_st)?;
        n_batch
    };
    let jac_len = if jac_ptr.is_null() {
        0usize
    } else {
        z_len
            .checked_mul(p)
            .ok_or_else(|| "n_batch * n * p overflow".to_string())
            .and_then(|len| check_slice_len_bytes::<T>(len, n_jac))
            .and_then(|len| check_aligned_mut(jac_ptr, n_jac).map(|_| len))?
    };
    let timing_bytes = if check_timing_overlap && !timing_ptr.is_null() {
        size_of::<Timing>()
    } else {
        0usize
    };
    let ranges = [
        (theta_ptr as usize, theta_len * size_of::<T>(), false, n_th),
        (prev_slot_ptr as usize, prev_bytes, false, n_prev),
        (z_ptr as usize, z_len * size_of::<T>(), true, n_z),
        (reg_ptr as usize, reg_bytes, true, n_reg),
        (status_ptr as usize, st_bytes, true, n_st),
        (jac_ptr as usize, jac_len * size_of::<T>(), true, n_jac),
        (timing_ptr as usize, timing_bytes, true, "timing_out"),
    ];
    check_no_overlap_labeled(&ranges, space)?;
    Ok(ValidatedLengths {
        theta_len,
        z_len,
        jac_len,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_explicit_device_c<T, F>(
    handle: *const c_void,
    d_theta: *const T,
    n_batch: usize,
    d_z_out: *mut T,
    d_region_ids_opt: *mut u32,
    d_status_opt: *mut u8,
    d_fz_out_opt: *mut T,
    timing_out: *mut EmpqpCudaCTiming,
    check_prec: impl FnOnce(CudaPrecision) -> Result<(), String>,
    run: F,
) -> i32
where
    F: FnOnce(&CudaExplicitTable, bool) -> Result<CudaTiming, crate::CudaError>,
{
    ffi_guard_i32(|| {
        clear_last_error();
        if handle.is_null() {
            set_last_error("null table handle");
            return -1;
        }
        if !timing_out.is_null() {
            if let Err(msg) = check_aligned_mut(timing_out, "timing_out") {
                set_last_error(msg);
                return -1;
            }
        }
        let table = &*(handle as *const CudaExplicitTable);
        if let Err(msg) = check_prec(table.precision()) {
            set_last_error(msg);
            return -2;
        }
        if n_batch == 0 {
            if let Some(out) = timing_out.as_mut() {
                *out = CudaTiming::default().into();
            }
            return 0;
        }
        if let Err(msg) = validate_eval_buffers(
            "device",
            table.n(),
            table.p(),
            n_batch,
            d_theta,
            std::ptr::null(),
            d_z_out,
            d_region_ids_opt,
            d_status_opt,
            d_fz_out_opt,
            timing_out,
            false,
            (
                "d_theta",
                "",
                "d_z_out",
                "d_region_ids_opt",
                "d_status_opt",
                "d_fz_out_opt",
            ),
        ) {
            set_last_error(msg);
            return -1;
        }
        match run(table, !timing_out.is_null()) {
            Ok(t) => {
                if let Some(out) = timing_out.as_mut() {
                    *out = t.into();
                }
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -2
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_explicit_host_c<T, F>(
    handle: *const c_void,
    h_theta: *const T,
    n_batch: usize,
    h_z_out: *mut T,
    h_region_ids_opt: *mut u32,
    h_status_opt: *mut u8,
    h_fz_out_opt: *mut T,
    timing_out: *mut EmpqpCudaCTiming,
    check_prec: impl FnOnce(CudaPrecision) -> Result<(), String>,
    run: F,
) -> i32
where
    F: FnOnce(
        &CudaExplicitTable,
        &[T],
        &mut [T],
        Option<&mut [u32]>,
        Option<&mut [u8]>,
        Option<&mut [T]>,
    ) -> Result<CudaTiming, crate::CudaError>,
{
    ffi_guard_i32(|| {
        clear_last_error();
        if handle.is_null() {
            set_last_error("null table handle");
            return -1;
        }
        if !timing_out.is_null() {
            if let Err(msg) = check_aligned_mut(timing_out, "timing_out") {
                set_last_error(msg);
                return -1;
            }
        }
        let table = &*(handle as *const CudaExplicitTable);
        if let Err(msg) = check_prec(table.precision()) {
            set_last_error(msg);
            return -2;
        }
        if n_batch == 0 {
            if let Some(out) = timing_out.as_mut() {
                *out = CudaTiming::default().into();
            }
            return 0;
        }
        let lens = match validate_eval_buffers(
            "host",
            table.n(),
            table.p(),
            n_batch,
            h_theta,
            std::ptr::null(),
            h_z_out,
            h_region_ids_opt,
            h_status_opt,
            h_fz_out_opt,
            timing_out,
            true,
            (
                "h_theta",
                "",
                "h_z_out",
                "h_region_ids_opt",
                "h_status_opt",
                "h_fz_out_opt",
            ),
        ) {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return -1;
            }
        };
        let thetas = slice::from_raw_parts(h_theta, lens.theta_len);
        let z_out = slice::from_raw_parts_mut(h_z_out, lens.z_len);
        let reg_out = (!h_region_ids_opt.is_null())
            .then(|| slice::from_raw_parts_mut(h_region_ids_opt, n_batch));
        let status_out =
            (!h_status_opt.is_null()).then(|| slice::from_raw_parts_mut(h_status_opt, n_batch));
        let fz_out = (!h_fz_out_opt.is_null())
            .then(|| slice::from_raw_parts_mut(h_fz_out_opt, lens.jac_len));
        match run(table, thetas, z_out, reg_out, status_out, fz_out) {
            Ok(t) => {
                if let Some(out) = timing_out.as_mut() {
                    *out = t.into();
                }
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -2
            }
        }
    })
}

/// Zero-copy GPU-resident FP32 batch evaluation (supports PyTorch `tensor.data_ptr()`).
///
/// Rejects misaligned or overlapping device buffers (returns `-1`) before launching kernels.
///
/// # Safety
/// All non-null device pointers must reference valid CUDA allocations on the table's device.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_eval_device_f32(
    handle: *const c_void,
    d_theta: *const f32,
    n_batch: usize,
    d_z_out: *mut f32,
    d_region_ids_opt: *mut u32,
    d_status_opt: *mut u8,
    d_fz_out_opt: *mut f32,
    cuda_stream: *mut c_void,
    timing_out: *mut EmpqpCudaCTiming,
) -> i32 {
    eval_explicit_device_c(
        handle,
        d_theta,
        n_batch,
        d_z_out,
        d_region_ids_opt,
        d_status_opt,
        d_fz_out_opt,
        timing_out,
        |prec| {
            (prec == CudaPrecision::F32)
                .then_some(())
                .ok_or_else(|| format!("eval_device_f32 requires F32 table, got {prec:?}"))
        },
        |table, record_timing| {
            table.eval_batch_device_ptr_f32(
                d_theta,
                n_batch,
                d_z_out,
                d_region_ids_opt,
                d_status_opt,
                d_fz_out_opt,
                cuda_stream,
                record_timing,
            )
        },
    )
}

/// Zero-copy GPU-resident FP64 / Mixed-certified batch evaluation (supports PyTorch `tensor.data_ptr()`).
///
/// Rejects misaligned or overlapping device buffers (returns `-1`) before launching kernels.
///
/// # Safety
/// All non-null device pointers must reference valid CUDA allocations on the table's device.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_eval_device_f64(
    handle: *const c_void,
    d_theta: *const f64,
    n_batch: usize,
    d_z_out: *mut f64,
    d_region_ids_opt: *mut u32,
    d_status_opt: *mut u8,
    d_fz_out_opt: *mut f64,
    cuda_stream: *mut c_void,
    timing_out: *mut EmpqpCudaCTiming,
) -> i32 {
    eval_explicit_device_c(
        handle,
        d_theta,
        n_batch,
        d_z_out,
        d_region_ids_opt,
        d_status_opt,
        d_fz_out_opt,
        timing_out,
        |prec| {
            matches!(prec, CudaPrecision::F64 | CudaPrecision::MixedF32F64)
                .then_some(())
                .ok_or_else(|| {
                    format!("eval_device_f64 requires F64 or MixedF32F64 table, got {prec:?}")
                })
        },
        |table, record_timing| {
            table.eval_batch_device_ptr_f64(
                d_theta,
                n_batch,
                d_z_out,
                d_region_ids_opt,
                d_status_opt,
                d_fz_out_opt,
                cuda_stream,
                record_timing,
            )
        },
    )
}

/// Host-staged pinned FP32 batch evaluation for NumPy / C host buffers.
///
/// # Safety
/// Non-null host pointers must reference properly aligned, non-overlapping contiguous buffers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_eval_host_f32(
    handle: *const c_void,
    h_theta: *const f32,
    n_batch: usize,
    h_z_out: *mut f32,
    h_region_ids_opt: *mut u32,
    h_status_opt: *mut u8,
    h_fz_out_opt: *mut f32,
    timing_out: *mut EmpqpCudaCTiming,
) -> i32 {
    eval_explicit_host_c(
        handle,
        h_theta,
        n_batch,
        h_z_out,
        h_region_ids_opt,
        h_status_opt,
        h_fz_out_opt,
        timing_out,
        |prec| {
            (prec == CudaPrecision::F32)
                .then_some(())
                .ok_or_else(|| format!("eval_host_f32 requires F32 table, got {prec:?}"))
        },
        |table, th, z, r, s, fz| table.eval_batch_host_f32_into_raw(th, z, r, s, fz),
    )
}

/// Host-staged pinned FP64 / Mixed-certified batch evaluation for NumPy / C host buffers.
///
/// # Safety
/// Non-null host pointers must reference properly aligned, non-overlapping contiguous buffers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_eval_host_f64(
    handle: *const c_void,
    h_theta: *const f64,
    n_batch: usize,
    h_z_out: *mut f64,
    h_region_ids_opt: *mut u32,
    h_status_opt: *mut u8,
    h_fz_out_opt: *mut f64,
    timing_out: *mut EmpqpCudaCTiming,
) -> i32 {
    eval_explicit_host_c(
        handle,
        h_theta,
        n_batch,
        h_z_out,
        h_region_ids_opt,
        h_status_opt,
        h_fz_out_opt,
        timing_out,
        |prec| {
            matches!(prec, CudaPrecision::F64 | CudaPrecision::MixedF32F64)
                .then_some(())
                .ok_or_else(|| {
                    format!("eval_host_f64 requires F64 or MixedF32F64 table, got {prec:?}")
                })
        },
        |table, th, z, r, s, fz| table.eval_batch_host_f64_into_raw(th, z, r, s, fz),
    )
}

// ============================================================================
// Pareto-Slim C ABI (`CudaParetoTable`: Warm-Start + Analytical Jacobian + Multi-Stream)
// ============================================================================

/// Build and upload a [`CudaParetoTable`] from `.empsol`/`.empqpsol` and optional `.mpqpbin`.
///
/// Pass `prob_path_utf8_opt == NULL` for exact H-rep fallback mode; pass `threads == 0` for auto.
///
/// # Safety
/// `sol_path_utf8` and `out_handle` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_from_files(
    sol_path_utf8: *const c_char,
    prob_path_utf8_opt: *const c_char,
    device_id: i32,
    threads: u32,
    out_handle: *mut *mut c_void,
) -> i32 {
    ffi_guard_i32(|| {
        clear_last_error();
        if sol_path_utf8.is_null() || out_handle.is_null() {
            set_last_error("null pointer passed to empqp_cuda_rs_pareto_from_files");
            return -1;
        }
        if let Err(msg) = check_aligned_mut(out_handle, "out_handle") {
            set_last_error(msg);
            return -1;
        }
        *out_handle = std::ptr::null_mut();

        if device_id < 0 {
            set_last_error(format!("invalid negative device_id {device_id}"));
            return -2;
        }
        let sol_path = match CStr::from_ptr(sol_path_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 sol_path: {e}"));
                return -3;
            }
        };
        let sol = match ExplicitSolution::load_empqpsol(sol_path) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("failed to load empqpsol: {e}"));
                return -4;
            }
        };
        let raw_opt = if prob_path_utf8_opt.is_null() {
            None
        } else {
            let prob_path = match CStr::from_ptr(prob_path_utf8_opt).to_str() {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(format!("invalid UTF-8 prob_path: {e}"));
                    return -3;
                }
            };
            let raw = match MpqpRaw::load_mpqpbin(prob_path) {
                Ok(r) => r,
                Err(e) => {
                    set_last_error(format!("failed to load mpqpbin: {e}"));
                    return -4;
                }
            };
            if raw.n != sol.n || raw.m != sol.m || raw.p != sol.p {
                set_last_error(format!(
                    "dimension mismatch between prob ({},{},{}) and sol ({},{},{})",
                    raw.n, raw.m, raw.p, sol.n, sol.m, sol.p
                ));
                return -2;
            }
            Some(raw)
        };

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.threads = resolve_c_api_threads(threads);
        let idx = match ExactSearchIndex::build(&sol, raw_opt.as_ref(), &cfg) {
            Ok(i) => i,
            Err(e) => {
                set_last_error(format!("failed to build ExactSearchIndex: {e}"));
                return -5;
            }
        };
        let table = match CudaParetoTable::from_index_on_device(&idx, device_id) {
            Ok(t) => t,
            Err(e) => {
                set_last_error(e.to_string());
                return -5;
            }
        };
        *out_handle = Box::into_raw(Box::new(table)) as *mut c_void;
        0
    })
}

/// Destroy a handle created by [`empqp_cuda_rs_pareto_from_files`].
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `empqp_cuda_rs_pareto_from_files`.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_free(handle: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle as *mut CudaParetoTable));
        }
    }));
}

/// Query metadata and VRAM breakdown for a [`CudaParetoTable`].
///
/// # Safety
/// `handle` and `out_meta` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_meta(
    handle: *const c_void,
    out_meta: *mut EmpqpCudaCParetoMeta,
) -> i32 {
    ffi_guard_i32(|| {
        clear_last_error();
        if handle.is_null() || out_meta.is_null() {
            set_last_error("null pointer passed to empqp_cuda_rs_pareto_meta");
            return -1;
        }
        if let Err(msg) = check_aligned_mut(out_meta, "out_meta") {
            set_last_error(msg);
            return -1;
        }
        let table = &*(handle as *const CudaParetoTable);
        let (Ok(n), Ok(m), Ok(p), Ok(n_regions)) = (
            u32::try_from(table.n()),
            u32::try_from(table.m()),
            u32::try_from(table.p()),
            u32::try_from(table.n_regions()),
        ) else {
            set_last_error("pareto metadata dimension exceeds u32::MAX");
            return -2;
        };
        let rep = table.memory_report();
        *out_meta = EmpqpCudaCParetoMeta {
            n,
            m,
            p,
            n_regions,
            vram_bytes: table.vram_bytes(),
            tree_bytes: rep.tree_bytes as u64,
            hot_hrep_bytes: rep.hot_hrep_bytes as u64,
            hot_law_bytes: rep.hot_law_bytes as u64,
            bvh_bytes: rep.bvh_bytes as u64,
            cold_i8_bytes: rep.cold_i8_bytes as u64,
            active_sets_bytes: rep.active_sets_bytes as u64,
            qp_core_bytes: rep.qp_core_bytes as u64,
            exact_hrep_bytes: rep.exact_hrep_bytes as u64,
        };
        0
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_pareto_device_c<T, F>(
    handle: *const c_void,
    d_theta: *const T,
    n_batch: usize,
    d_prev_slot_opt: *const u32,
    d_z_out: *mut T,
    d_orig_region_opt: *mut u32,
    d_jac_out_opt: *mut T,
    timing_out: *mut EmpqpCudaCParetoTiming,
    run: F,
) -> i32
where
    F: FnOnce(&CudaParetoTable, bool) -> Result<CudaParetoTiming, crate::CudaError>,
{
    ffi_guard_i32(|| {
        clear_last_error();
        if handle.is_null() {
            set_last_error("null pareto table handle");
            return -1;
        }
        if !timing_out.is_null() {
            if let Err(msg) = check_aligned_mut(timing_out, "timing_out") {
                set_last_error(msg);
                return -1;
            }
        }
        let table = &*(handle as *const CudaParetoTable);
        if n_batch == 0 {
            if let Some(out) = timing_out.as_mut() {
                *out = CudaParetoTiming::default().into();
            }
            return 0;
        }
        if let Err(msg) = validate_eval_buffers(
            "device",
            table.n(),
            table.p(),
            n_batch,
            d_theta,
            d_prev_slot_opt,
            d_z_out,
            d_orig_region_opt,
            std::ptr::null_mut(),
            d_jac_out_opt,
            timing_out,
            false,
            (
                "d_theta",
                "d_prev_slot_opt",
                "d_z_out",
                "d_orig_region_opt",
                "",
                "d_jac_out_opt",
            ),
        ) {
            set_last_error(msg);
            return -1;
        }
        match run(table, !timing_out.is_null()) {
            Ok(t) => {
                if let Some(out) = timing_out.as_mut() {
                    *out = t.into();
                }
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -2
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_pareto_host_c<T, F>(
    handle: *const c_void,
    h_theta: *const T,
    n_batch: usize,
    h_prev_slot_opt: *const u32,
    h_z_out: *mut T,
    h_orig_region_opt: *mut u32,
    h_status_opt: *mut u8,
    h_jac_out_opt: *mut T,
    timing_out: *mut EmpqpCudaCTiming,
    run: F,
) -> i32
where
    F: FnOnce(
        &CudaParetoTable,
        &[T],
        Option<&[u32]>,
        &mut [T],
        Option<&mut [u32]>,
        Option<&mut [u8]>,
        Option<&mut [T]>,
    ) -> Result<CudaTiming, crate::CudaError>,
{
    ffi_guard_i32(|| {
        clear_last_error();
        if handle.is_null() {
            set_last_error("null pareto table handle");
            return -1;
        }
        if !timing_out.is_null() {
            if let Err(msg) = check_aligned_mut(timing_out, "timing_out") {
                set_last_error(msg);
                return -1;
            }
        }
        let table = &*(handle as *const CudaParetoTable);
        if n_batch == 0 {
            if let Some(out) = timing_out.as_mut() {
                *out = CudaTiming::default().into();
            }
            return 0;
        }
        let lens = match validate_eval_buffers(
            "host",
            table.n(),
            table.p(),
            n_batch,
            h_theta,
            h_prev_slot_opt,
            h_z_out,
            h_orig_region_opt,
            h_status_opt,
            h_jac_out_opt,
            timing_out,
            true,
            (
                "h_theta",
                "h_prev_slot_opt",
                "h_z_out",
                "h_orig_region_opt",
                "h_status_opt",
                "h_jac_out_opt",
            ),
        ) {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return -1;
            }
        };
        let thetas = slice::from_raw_parts(h_theta, lens.theta_len);
        let prev_opt =
            (!h_prev_slot_opt.is_null()).then(|| slice::from_raw_parts(h_prev_slot_opt, n_batch));
        let z_out = slice::from_raw_parts_mut(h_z_out, lens.z_len);
        let reg_out = (!h_orig_region_opt.is_null())
            .then(|| slice::from_raw_parts_mut(h_orig_region_opt, n_batch));
        let st_out =
            (!h_status_opt.is_null()).then(|| slice::from_raw_parts_mut(h_status_opt, n_batch));
        let jac_out = (!h_jac_out_opt.is_null())
            .then(|| slice::from_raw_parts_mut(h_jac_out_opt, lens.jac_len));
        match run(table, thetas, prev_opt, z_out, reg_out, st_out, jac_out) {
            Ok(t) => {
                if let Some(out) = timing_out.as_mut() {
                    *out = t.into();
                }
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -2
            }
        }
    })
}

/// Zero-copy GPU-resident FP64 evaluation on [`CudaParetoTable`] with optional `prev_slot` and `jac_out`.
///
/// Rejects misaligned or overlapping device buffers (including `d_prev_slot_opt` overlapping
/// `d_orig_region_opt`, since CUDA kernels declare `__restrict__`) with return code `-1`.
///
/// # Safety
/// Non-null device pointers must reference valid CUDA allocations on the table's device.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_eval_device_f64(
    handle: *const c_void,
    d_theta: *const f64,
    n_batch: usize,
    d_prev_slot_opt: *const u32,
    d_z_out: *mut f64,
    d_orig_region_opt: *mut u32,
    d_jac_out_opt: *mut f64,
    cuda_stream: *mut c_void,
    timing_out: *mut EmpqpCudaCParetoTiming,
) -> i32 {
    eval_pareto_device_c(
        handle,
        d_theta,
        n_batch,
        d_prev_slot_opt,
        d_z_out,
        d_orig_region_opt,
        d_jac_out_opt,
        timing_out,
        |table, record_timing| {
            table.eval_batch_device_warm_ptr_f64(
                d_theta,
                n_batch,
                d_prev_slot_opt,
                d_z_out,
                d_orig_region_opt,
                d_jac_out_opt,
                cuda_stream,
                record_timing,
            )
        },
    )
}

/// Zero-copy GPU-resident FP32-I/O evaluation on [`CudaParetoTable`] with optional `prev_slot` and `jac_out`.
///
/// Rejects misaligned or overlapping device buffers (including `d_prev_slot_opt` overlapping
/// `d_orig_region_opt`, since CUDA kernels declare `__restrict__`) with return code `-1`.
///
/// # Safety
/// Non-null device pointers must reference valid CUDA allocations on the table's device.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_eval_device_f32(
    handle: *const c_void,
    d_theta: *const f32,
    n_batch: usize,
    d_prev_slot_opt: *const u32,
    d_z_out: *mut f32,
    d_orig_region_opt: *mut u32,
    d_jac_out_opt: *mut f32,
    cuda_stream: *mut c_void,
    timing_out: *mut EmpqpCudaCParetoTiming,
) -> i32 {
    eval_pareto_device_c(
        handle,
        d_theta,
        n_batch,
        d_prev_slot_opt,
        d_z_out,
        d_orig_region_opt,
        d_jac_out_opt,
        timing_out,
        |table, record_timing| {
            table.eval_batch_device_warm_ptr_f32(
                d_theta,
                n_batch,
                d_prev_slot_opt,
                d_z_out,
                d_orig_region_opt,
                d_jac_out_opt,
                cuda_stream,
                record_timing,
            )
        },
    )
}

/// Host-staged 4-stream FP64 evaluation on [`CudaParetoTable`] with optional `prev_slot` and `jac_out`.
///
/// # Safety
/// Non-null host pointers must reference properly aligned, non-overlapping contiguous buffers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_eval_host_f64(
    handle: *const c_void,
    h_theta: *const f64,
    n_batch: usize,
    h_prev_slot_opt: *const u32,
    h_z_out: *mut f64,
    h_orig_region_opt: *mut u32,
    h_status_opt: *mut u8,
    h_jac_out_opt: *mut f64,
    timing_out: *mut EmpqpCudaCTiming,
) -> i32 {
    eval_pareto_host_c(
        handle,
        h_theta,
        n_batch,
        h_prev_slot_opt,
        h_z_out,
        h_orig_region_opt,
        h_status_opt,
        h_jac_out_opt,
        timing_out,
        |table, th, prev, z, reg, st, jac| {
            table.eval_batch_host_warm_f64_into(th, prev, z, reg, st, jac)
        },
    )
}

/// Host-staged 4-stream FP32-I/O evaluation on [`CudaParetoTable`] with optional `prev_slot` and `jac_out`.
///
/// # Safety
/// Non-null host pointers must reference properly aligned, non-overlapping contiguous buffers.
#[no_mangle]
pub unsafe extern "C" fn empqp_cuda_rs_pareto_eval_host_f32_io(
    handle: *const c_void,
    h_theta: *const f32,
    n_batch: usize,
    h_prev_slot_opt: *const u32,
    h_z_out: *mut f32,
    h_orig_region_opt: *mut u32,
    h_status_opt: *mut u8,
    h_jac_out_opt: *mut f32,
    timing_out: *mut EmpqpCudaCTiming,
) -> i32 {
    eval_pareto_host_c(
        handle,
        h_theta,
        n_batch,
        h_prev_slot_opt,
        h_z_out,
        h_orig_region_opt,
        h_status_opt,
        h_jac_out_opt,
        timing_out,
        |table, th, prev, z, reg, st, jac| {
            table.eval_batch_host_warm_f32_io_into(th, prev, z, reg, st, jac)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    #[test]
    fn check_no_overlap_detects_aliasing_and_allows_disjoint() {
        assert!(check_no_overlap(&[
            (1000, 16, false, "a"),
            (1016, 16, true, "b"),
            (1032, 8, true, "c"),
        ])
        .is_ok());
        // Read-only buffers may overlap each other.
        assert!(check_no_overlap(&[(1000, 16, false, "r1"), (1008, 16, false, "r2")]).is_ok());
        // Read + write overlap is rejected.
        assert!(check_no_overlap(&[(1000, 16, false, "in"), (1008, 16, true, "out")]).is_err());
        // Write + write overlap is rejected.
        assert!(check_no_overlap(&[(1000, 16, true, "w1"), (1000, 4, true, "w2")]).is_err());
    }

    #[test]
    fn c_api_rejects_invalid_args_safely() {
        unsafe {
            let mut out_handle: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                empqp_cuda_rs_table_from_empqpsol(std::ptr::null(), 0, -1.0, 0, &mut out_handle),
                -1
            );
            assert!(out_handle.is_null());

            let path = CString::new("/nonexistent/test.empsol").unwrap();
            assert_eq!(
                empqp_cuda_rs_table_from_empqpsol(path.as_ptr(), 0, -1.0, -1, &mut out_handle),
                -2
            );
            assert_eq!(
                empqp_cuda_rs_table_from_empqpsol(path.as_ptr(), 0, f64::NAN, 0, &mut out_handle),
                -2
            );
            assert_eq!(
                empqp_cuda_rs_table_from_empqpsol(
                    path.as_ptr(),
                    0,
                    f64::INFINITY,
                    0,
                    &mut out_handle
                ),
                -2
            );
            assert_eq!(
                empqp_cuda_rs_table_from_empqpsol(path.as_ptr(), 99, -1.0, 0, &mut out_handle),
                -2
            );
            assert_eq!(
                empqp_cuda_rs_table_from_empqpsol(path.as_ptr(), 0, -1.0, 0, &mut out_handle),
                -4
            );
            let err_c = empqp_cuda_rs_last_error();
            assert!(!err_c.is_null());
            let err_str = CStr::from_ptr(err_c).to_string_lossy();
            assert!(!err_str.is_empty());

            let mut meta = EmpqpCudaCTableMeta::default();
            assert_eq!(empqp_cuda_rs_table_meta(std::ptr::null(), &mut meta), -1);
            assert_eq!(
                empqp_cuda_rs_eval_host_f32(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            empqp_cuda_rs_table_free(std::ptr::null_mut());

            // Pareto C ABI null & invalid checks
            assert_eq!(
                empqp_cuda_rs_pareto_from_files(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    1,
                    &mut out_handle
                ),
                -1
            );
            assert_eq!(
                empqp_cuda_rs_pareto_from_files(
                    path.as_ptr(),
                    std::ptr::null(),
                    -1,
                    1,
                    &mut out_handle
                ),
                -2
            );
            assert_eq!(
                empqp_cuda_rs_pareto_from_files(
                    path.as_ptr(),
                    std::ptr::null(),
                    0,
                    1,
                    &mut out_handle
                ),
                -4
            );
            let mut pmeta = EmpqpCudaCParetoMeta::default();
            assert_eq!(empqp_cuda_rs_pareto_meta(std::ptr::null(), &mut pmeta), -1);
            empqp_cuda_rs_pareto_free(std::ptr::null_mut());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn c_api_empty_batch_alignment_overlap_and_pareto_roundtrip() {
        use empqp_core::types::{ExplicitSolution, ProblemClass, SolveDiagnostics, SolveStatus};

        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 4],
            a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            b_reg: vec![1.0, 1.0, 1.0, 1.0],
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.0, 0.0, 0.0, 1.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let tbl = CudaExplicitTable::from_solution(&sol, CudaPrecision::F32).expect("upload");
        let handle = Box::into_raw(Box::new(tbl)) as *mut c_void;

        unsafe {
            let mut timing = EmpqpCudaCTiming::default();
            assert_eq!(
                empqp_cuda_rs_eval_host_f32(
                    handle,
                    std::ptr::without_provenance::<f32>(1),
                    0,
                    std::ptr::without_provenance_mut::<f32>(3),
                    std::ptr::without_provenance_mut::<u32>(5),
                    std::ptr::without_provenance_mut::<u8>(7),
                    std::ptr::without_provenance_mut::<f32>(9),
                    &mut timing,
                ),
                0
            );

            let raw_bytes = [0u8; 32];
            let misaligned_theta = raw_bytes.as_ptr().add(1) as *const f32;
            let mut z_out = [0.0f32; 2];
            assert_eq!(
                empqp_cuda_rs_eval_host_f32(
                    handle,
                    misaligned_theta,
                    1,
                    z_out.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );

            // Aliasing h_theta == h_z_out must be rejected cleanly with -1.
            let mut aliased = [0.25f32, -0.5f32];
            assert_eq!(
                empqp_cuda_rs_eval_host_f32(
                    handle,
                    aliased.as_ptr(),
                    1,
                    aliased.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );

            // Overflowing n_batch rejected cleanly with -1.
            let theta = [0.0f32; 2];
            assert_eq!(
                empqp_cuda_rs_eval_host_f32(
                    handle,
                    theta.as_ptr(),
                    usize::MAX,
                    z_out.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );

            empqp_cuda_rs_table_free(handle);
        }

        // Pareto C ABI roundtrip + overlap check + warm-start + Jacobian
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, None, &cfg).expect("build pareto");
        let ptbl = CudaParetoTable::from_index(&idx).expect("upload pareto");
        let phandle = Box::into_raw(Box::new(ptbl)) as *mut c_void;
        unsafe {
            let mut pmeta = EmpqpCudaCParetoMeta::default();
            assert_eq!(empqp_cuda_rs_pareto_meta(phandle, &mut pmeta), 0);
            assert_eq!(pmeta.n, 2);
            assert_eq!(pmeta.p, 2);
            assert_eq!(pmeta.n_regions, 1);

            let mut aliased64 = [0.25f64, -0.5f64];
            assert_eq!(
                empqp_cuda_rs_pareto_eval_host_f64(
                    phandle,
                    aliased64.as_ptr(),
                    1,
                    std::ptr::null(),
                    aliased64.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );

            let th = [0.25f64, -0.5f64];
            let prev = [0u32];
            let mut z = [0.0f64; 2];
            let mut reg = [u32::MAX; 1];
            let mut st = [99u8; 1];
            let mut jac = [0.0f64; 4];
            let mut t = EmpqpCudaCTiming::default();
            assert_eq!(
                empqp_cuda_rs_pareto_eval_host_f64(
                    phandle,
                    th.as_ptr(),
                    1,
                    prev.as_ptr(),
                    z.as_mut_ptr(),
                    reg.as_mut_ptr(),
                    st.as_mut_ptr(),
                    jac.as_mut_ptr(),
                    &mut t,
                ),
                0
            );
            assert_eq!(reg[0], 0);
            assert_eq!(st[0], 0);
            assert!((z[0] - 0.25).abs() <= 1e-12 && (z[1] - (-0.5)).abs() <= 1e-12);
            assert!((jac[0] - 1.0).abs() <= 1e-12 && (jac[3] - 1.0).abs() <= 1e-12);

            empqp_cuda_rs_pareto_free(phandle);
        }

        // Device-pointer C ABI alignment & overlap validation tests
        let tbl32 = CudaExplicitTable::from_solution(&sol, CudaPrecision::F32).expect("upload f32");
        let h32 = Box::into_raw(Box::new(tbl32)) as *mut c_void;
        let tbl64 = CudaExplicitTable::from_solution(&sol, CudaPrecision::F64).expect("upload f64");
        let h64 = Box::into_raw(Box::new(tbl64)) as *mut c_void;
        let ptbl2 = CudaParetoTable::from_index(&idx).expect("upload pareto 2");
        let ph2 = Box::into_raw(Box::new(ptbl2)) as *mut c_void;
        unsafe {
            // 1. Misaligned device pointers rejected with -1 before CUDA launch.
            assert_eq!(
                empqp_cuda_rs_eval_device_f32(
                    h32,
                    0x1001usize as *const f32,
                    1,
                    0x2000usize as *mut f32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                empqp_cuda_rs_eval_device_f64(
                    h64,
                    0x1004usize as *const f64,
                    1,
                    0x2000usize as *mut f64,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                empqp_cuda_rs_pareto_eval_device_f64(
                    ph2,
                    0x1000usize as *const f64,
                    1,
                    0x3002usize as *const u32,
                    0x2000usize as *mut f64,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                empqp_cuda_rs_pareto_eval_device_f32(
                    ph2,
                    0x1000usize as *const f32,
                    1,
                    std::ptr::null(),
                    0x2002usize as *mut f32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );

            // 2. Overlapping device pointers rejected with -1 before CUDA launch.
            assert_eq!(
                empqp_cuda_rs_eval_device_f32(
                    h32,
                    0x1000usize as *const f32,
                    2,
                    0x1004usize as *mut f32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                empqp_cuda_rs_eval_device_f64(
                    h64,
                    0x1000usize as *const f64,
                    2,
                    0x2000usize as *mut f64,
                    0x2008usize as *mut u32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            // Aliasing d_prev_slot_opt == d_orig_region_opt rejected cleanly with -1.
            assert_eq!(
                empqp_cuda_rs_pareto_eval_device_f64(
                    ph2,
                    0x1000usize as *const f64,
                    2,
                    0x3000usize as *const u32,
                    0x2000usize as *mut f64,
                    0x3000usize as *mut u32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                empqp_cuda_rs_pareto_eval_device_f32(
                    ph2,
                    0x1000usize as *const f32,
                    2,
                    std::ptr::null(),
                    0x2000usize as *mut f32,
                    std::ptr::null_mut(),
                    0x2004usize as *mut f32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );

            // 3. Empty batch (n_batch == 0) succeeds safely without dereferencing device pointers.
            let mut pt = EmpqpCudaCParetoTiming::default();
            assert_eq!(
                empqp_cuda_rs_pareto_eval_device_f64(
                    ph2,
                    std::ptr::without_provenance::<f64>(1),
                    0,
                    std::ptr::without_provenance::<u32>(3),
                    std::ptr::without_provenance_mut::<f64>(5),
                    std::ptr::without_provenance_mut::<u32>(7),
                    std::ptr::without_provenance_mut::<f64>(9),
                    std::ptr::null_mut(),
                    &mut pt,
                ),
                0
            );

            empqp_cuda_rs_table_free(h32);
            empqp_cuda_rs_table_free(h64);
            empqp_cuda_rs_pareto_free(ph2);
        }
    }
}
