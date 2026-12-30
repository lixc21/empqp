//! Error codes, thread-local error messages, panic-safety guards, and FFI pointer validation.
//!
//! # Architectural Boundary
//! Ensures no Rust panic can ever unwind across an `extern "C"` boundary, validates all raw C
//! pointers for nullness, alignment, integer overflow, aliasing overlap, and finite floating-point
//! inputs before constructing Rust slices, and exposes the last thread-local UTF-8 error message
//! through [`empqp_last_error`].

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::mem::{align_of, size_of};
use std::panic::AssertUnwindSafe;
use std::slice;

/// Packed ABI version for v1.0 (`major << 16 | minor`): `0x0001_0000`.
pub const EMPQP_ABI_VERSION_1_0: u32 = 0x0001_0000;
/// Packed ABI version for v1.1 (`major << 16 | minor`): `0x0001_0001`.
pub const EMPQP_ABI_VERSION_1_1: u32 = 0x0001_0001;
/// Current packed ABI version (`v1.1`, `0x0001_0001`).
pub const EMPQP_ABI_VERSION: u32 = EMPQP_ABI_VERSION_1_1;

/// Operation succeeded.
pub const EMPQP_OK: i32 = 0;
/// A required pointer argument was `NULL`.
pub const EMPQP_ERR_NULL: i32 = -1;
/// An argument had invalid dimensions, alignment, overlap, enum tag, or non-finite float values.
pub const EMPQP_ERR_INVALID_ARG: i32 = -2;
/// Offline solve or integrated verification terminated unsuccessfully.
pub const EMPQP_ERR_SOLVE_FAILED: i32 = -3;
/// File or binary serialization/deserialization I/O failure.
pub const EMPQP_ERR_IO: i32 = -4;
/// An internal Rust panic was caught at the FFI boundary.
pub const EMPQP_ERR_PANIC: i32 = -5;
/// Requested operation or mode is unsupported for the provided object.
pub const EMPQP_ERR_UNSUPPORTED: i32 = -6;
/// Memory limit or allocation overflow prevented completion.
pub const EMPQP_ERR_OUT_OF_MEMORY: i32 = -7;

pub(crate) type FfiResult<T = ()> = Result<T, (i32, String)>;

static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

pub(crate) fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut s) = slot.try_borrow_mut() {
            if !s.as_bytes().is_empty() {
                *s = CString::default();
            }
        }
    });
}

pub(crate) fn set_last_error(msg: impl Into<String>) {
    let raw = msg.into();
    let sanitized = if raw.as_bytes().contains(&0) {
        raw.replace('\0', " ")
    } else {
        raw
    };
    let cstr = CString::new(sanitized).unwrap_or_default();
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut s) = slot.try_borrow_mut() {
            *s = cstr;
        }
    });
}

/// Execute an FFI body with panic catching and thread-local error reporting.
pub(crate) fn ffi_guard<F>(f: F) -> i32
where
    F: FnOnce() -> FfiResult<()>,
{
    clear_last_error();
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            EMPQP_OK
        }
        Ok(Err((code, msg))) => {
            set_last_error(msg);
            code
        }
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("internal panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("internal panic: {s}")
            } else {
                "internal panic (unknown payload)".to_string()
            };
            set_last_error(msg);
            EMPQP_ERR_PANIC
        }
    }
}

/// Execute a `void` FFI destructor safely without ever unwinding into C.
pub(crate) fn ffi_guard_void<F>(f: F)
where
    F: FnOnce(),
{
    if let Err(payload) = std::panic::catch_unwind(AssertUnwindSafe(f)) {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic during cleanup: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic during cleanup: {s}")
        } else {
            "internal panic during cleanup".to_string()
        };
        set_last_error(msg);
    }
}

/// Return packed ABI version (`0x0001_0001` for v1.1).
#[no_mangle]
pub extern "C" fn empqp_abi_version() -> u32 {
    EMPQP_ABI_VERSION
}

/// Return a pointer to the thread-local NUL-terminated UTF-8 error string from the most recent
/// failing `empqp_*` call on the calling thread, or `""` if the last call succeeded.
///
/// The returned pointer remains valid until the next `empqp_*` call on the same thread.
#[no_mangle]
pub extern "C" fn empqp_last_error() -> *const c_char {
    match std::panic::catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(s) => s.as_ptr(),
                Err(_) => EMPTY_CSTR.as_ptr().cast(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast())
    })) {
        Ok(ptr) => ptr,
        Err(_) => EMPTY_CSTR.as_ptr().cast(),
    }
}

#[inline]
pub(crate) fn err_null(name: &str) -> (i32, String) {
    (EMPQP_ERR_NULL, format!("required pointer `{name}` is NULL"))
}

#[inline]
pub(crate) fn err_arg(msg: impl Into<String>) -> (i32, String) {
    (EMPQP_ERR_INVALID_ARG, msg.into())
}

#[inline]
pub(crate) unsafe fn check_non_null<'a, T>(ptr: *const T, name: &str) -> FfiResult<&'a T> {
    if ptr.is_null() {
        return Err(err_null(name));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(err_arg(format!("pointer `{name}` is not properly aligned")));
    }
    Ok(unsafe { &*ptr })
}

#[inline]
pub(crate) unsafe fn check_non_null_mut<'a, T>(ptr: *mut T, name: &str) -> FfiResult<&'a mut T> {
    if ptr.is_null() {
        return Err(err_null(name));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(err_arg(format!("pointer `{name}` is not properly aligned")));
    }
    Ok(unsafe { &mut *ptr })
}

#[inline]
pub(crate) fn check_opt_aligned<T>(ptr: *mut T, name: &str) -> FfiResult<()> {
    if !ptr.is_null() && !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(err_arg(format!("pointer `{name}` is not properly aligned")));
    }
    Ok(())
}

#[inline]
pub(crate) fn checked_mul_len(a: usize, b: usize, name: &str) -> FfiResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err_arg(format!("dimension overflow computing `{name}` ({a} * {b})")))
}

#[inline]
pub(crate) fn checked_byte_len<T>(len: usize, name: &str) -> FfiResult<usize> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| err_arg(format!("byte length overflow for `{name}`")))?;
    if bytes > isize::MAX as usize {
        return Err(err_arg(format!(
            "byte length for `{name}` exceeds addressable limit"
        )));
    }
    Ok(bytes)
}

/// Safely construct a borrowed slice from a raw C pointer after validating nullness, alignment,
/// and `isize::MAX` byte-size bounds. When `len == 0`, returns `&[]` without dereferencing `ptr`.
pub(crate) unsafe fn slice_from_raw<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> FfiResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(err_null(name));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(err_arg(format!("pointer `{name}` is not properly aligned")));
    }
    let _ = checked_byte_len::<T>(len, name)?;
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Safely construct a borrowed mutable slice from a raw C pointer after validating nullness,
/// alignment, and `isize::MAX` byte-size bounds. When `len == 0`, returns `&mut []`.
pub(crate) unsafe fn slice_from_raw_mut<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> FfiResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(err_null(name));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(err_arg(format!("pointer `{name}` is not properly aligned")));
    }
    let _ = checked_byte_len::<T>(len, name)?;
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// Validate that every entry in a borrowed `f64` slice is finite (not `NaN`, not `+/-Inf`).
pub(crate) fn check_all_finite(vals: &[f64], name: &str) -> FfiResult<()> {
    // IEEE-754 binary64: non-finite iff all 11 exponent bits are set.
    const EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
    let mut any_bad = false;
    let (chunks, rem) = vals.as_chunks::<8>();
    for c in chunks {
        let bad = ((c[0].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[1].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[2].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[3].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[4].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[5].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[6].to_bits() & EXP_MASK) == EXP_MASK)
            | ((c[7].to_bits() & EXP_MASK) == EXP_MASK);
        if bad {
            any_bad = true;
            break;
        }
    }
    if !any_bad {
        for &v in rem {
            if (v.to_bits() & EXP_MASK) == EXP_MASK {
                any_bad = true;
                break;
            }
        }
    }
    if any_bad {
        for (idx, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(err_arg(format!(
                    "`{name}` contains non-finite value {v} at index {idx}"
                )));
            }
        }
    }
    Ok(())
}

/// Reject overlapping byte ranges between raw C buffers before creating mutable Rust references.
pub(crate) fn check_no_overlap<A, B>(
    a_ptr: *const A,
    a_len: usize,
    b_ptr: *const B,
    b_len: usize,
    a_name: &str,
    b_name: &str,
) -> FfiResult<()> {
    if a_len == 0 || b_len == 0 || a_ptr.is_null() || b_ptr.is_null() {
        return Ok(());
    }
    let a_bytes = checked_byte_len::<A>(a_len, a_name)?;
    let b_bytes = checked_byte_len::<B>(b_len, b_name)?;
    let a_start = a_ptr as usize;
    let b_start = b_ptr as usize;
    let a_end = a_start.checked_add(a_bytes).ok_or_else(|| {
        err_arg(format!(
            "buffer `{a_name}` address range overflows address space"
        ))
    })?;
    let b_end = b_start.checked_add(b_bytes).ok_or_else(|| {
        err_arg(format!(
            "buffer `{b_name}` address range overflows address space"
        ))
    })?;
    if a_start < b_end && b_start < a_end {
        return Err(err_arg(format!(
            "buffers `{a_name}` and `{b_name}` must not overlap"
        )));
    }
    Ok(())
}

/// Reject pairwise byte-range overlap among a small set of raw pointers `(ptr, byte_len, name)`.
pub(crate) fn check_ptrs_disjoint(ptrs: &[(*const u8, usize, &str)]) -> FfiResult<()> {
    for i in 0..ptrs.len() {
        let (pi, si, ni) = ptrs[i];
        if pi.is_null() || si == 0 {
            continue;
        }
        for &(pj, sj, nj) in &ptrs[i + 1..] {
            if pj.is_null() || sj == 0 {
                continue;
            }
            check_no_overlap(pi, si, pj, sj, ni, nj)?;
        }
    }
    Ok(())
}

/// Reject overlap between any `const` input buffer and any mutable output buffer, as well as
/// pairwise overlap among mutable output buffers (allowing `const` inputs to alias one another).
pub(crate) fn check_rw_disjoint(
    inputs: &[(*const u8, usize, &str)],
    outputs: &[(*const u8, usize, &str)],
) -> FfiResult<()> {
    check_ptrs_disjoint(outputs)?;
    for &(pi, si, ni) in inputs {
        if pi.is_null() || si == 0 {
            continue;
        }
        for &(po, so, no) in outputs {
            if po.is_null() || so == 0 {
                continue;
            }
            check_no_overlap(pi, si, po, so, ni, no)?;
        }
    }
    Ok(())
}

/// Fallibly allocate an empty `Vec<T>` with exact capacity, returning `EMPQP_ERR_OUT_OF_MEMORY`
/// instead of aborting the host process on allocation failure.
#[inline]
pub(crate) fn try_vec_with_capacity<T>(cap: usize, name: &str) -> FfiResult<Vec<T>> {
    if cap == 0 {
        return Ok(Vec::new());
    }
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        (
            EMPQP_ERR_OUT_OF_MEMORY,
            format!("out of memory allocating `{name}` ({cap} elements)"),
        )
    })?;
    Ok(v)
}

/// Fallibly allocate a zero-initialized `Vec<T>` of `len` elements.
#[inline]
pub(crate) fn try_alloc_zeros<T: Copy + Default>(len: usize, name: &str) -> FfiResult<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut v = try_vec_with_capacity::<T>(len, name)?;
    v.resize(len, T::default());
    Ok(v)
}

/// Fallibly copy a slice into a newly allocated `Vec<T>`.
#[inline]
pub(crate) fn try_alloc_copy<T: Copy>(src: &[T], name: &str) -> FfiResult<Vec<T>> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let mut v = try_vec_with_capacity::<T>(src.len(), name)?;
    v.extend_from_slice(src);
    Ok(v)
}

/// Convert a NUL-terminated UTF-8 C string pointer to `&str`.
pub(crate) unsafe fn cstr_to_str<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err(err_null(name));
    }
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let s = cstr
        .to_str()
        .map_err(|_| err_arg(format!("`{name}` is not valid UTF-8")))?;
    if s.is_empty() {
        return Err(err_arg(format!("`{name}` must not be empty")));
    }
    Ok(s)
}

/// Write `msg` into a NUL-terminated UTF-8 byte buffer `dst`, replacing interior NUL bytes with
/// spaces and truncating strictly on a valid UTF-8 character boundary when `msg.len() >= dst.len()`.
///
/// Returns the total sanitized byte length (excluding the trailing NUL) before truncation.
pub(crate) fn write_utf8_cstr_truncated(dst: &mut [u8], msg: &str) -> usize {
    let sanitized_owned;
    let clean: &str = if msg.as_bytes().contains(&0) {
        sanitized_owned = msg.replace('\0', " ");
        &sanitized_owned
    } else {
        msg
    };
    let full_len = clean.len();
    if dst.is_empty() {
        return full_len;
    }
    let max_content = dst.len() - 1;
    let mut cut = full_len.min(max_content);
    while cut > 0 && !clean.is_char_boundary(cut) {
        cut -= 1;
    }
    dst[..cut].copy_from_slice(&clean.as_bytes()[..cut]);
    dst[cut] = 0;
    full_len
}

/// Write `msg` into a fixed-size `[c_char; N]` field (zero-filled and NUL-terminated on a valid
/// UTF-8 character boundary).
pub(crate) fn write_fixed_c_char_buf<const N: usize>(dst: &mut [c_char; N], msg: &str) {
    dst.fill(0);
    if N == 0 || msg.is_empty() {
        return;
    }
    let mut tmp = [0u8; N];
    let _ = write_utf8_cstr_truncated(&mut tmp, msg);
    for (d, &b) in dst.iter_mut().zip(tmp.iter()) {
        *d = b as c_char;
    }
}
