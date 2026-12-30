//! Problem construction, `.mpqpbin` loading, dimension inspection, and cleanup FFI entry points.
//!
//! # Mathematical Convention
//! ```text
//! min_z  0.5 * z^T H z + (c + F * theta)^T z
//! s.t.   A z <= b + S * theta
//!        A_eq z == b_eq + S_eq * theta
//!        lb_th <= theta <= ub_th
//!        G_th * theta <= h_th
//! ```
//! Optional linear output map: `y*(theta) = u_map_c * z*(theta) + u_map_d`.
//! All input matrices are dense row-major `f64` arrays. Inputs are borrowed zero-copy during
//! dimension, alignment, and finiteness validation before materializing an owned [`MpqpRaw`].

use std::ffi::c_char;
use std::mem::size_of;
use std::ptr;

use empqp_core::io::FLAG_ROW_MAJOR;
use empqp_core::types::{MpqpRaw, OutputMap};

use crate::error::{
    check_all_finite, check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned,
    check_ptrs_disjoint, checked_byte_len, checked_mul_len, cstr_to_str, err_arg, err_null,
    ffi_guard, ffi_guard_void, slice_from_raw, try_alloc_copy, try_alloc_zeros,
    try_vec_with_capacity, FfiResult, EMPQP_ERR_IO,
};
use crate::types::EmpqpProblem;

fn check_u32_dim(v: usize, name: &str) -> FfiResult<()> {
    u32::try_from(v)
        .map(|_| ())
        .map_err(|_| err_arg(format!("dimension `{name}`={v} exceeds u32::MAX")))
}

unsafe fn optional_finite_slice<'a>(
    ptr: *const f64,
    len: usize,
    name: &str,
) -> FfiResult<Option<&'a [f64]>> {
    if ptr.is_null() || len == 0 {
        return Ok(None);
    }
    let s = unsafe { slice_from_raw(ptr, len, name)? };
    check_all_finite(s, name)?;
    Ok(Some(s))
}

unsafe fn required_finite_slice<'a>(
    ptr: *const f64,
    len: usize,
    name: &str,
) -> FfiResult<&'a [f64]> {
    let s = unsafe { slice_from_raw(ptr, len, name)? };
    check_all_finite(s, name)?;
    Ok(s)
}

/// Construct an [`EmpqpProblem`] from dense row-major `f64` C arrays.
///
/// Zero-copy borrows all provided arrays during dimension, alignment, and finiteness validation
/// before allocating the owned [`MpqpRaw`].
///
/// - Required non-null pointers: `lb_th`, `ub_th`, `out_prob`; `a` and `b` when `m_ineq > 0`;
///   `a_eq` and `b_eq` when `m_eq > 0`; `g_th` and `h_th` when `m_th > 0`; `u_map_c` when `ny > 0`.
/// - Optional pointers (`NULL` treated as all zeros): `h` (pure mpLP when `NULL`), `c`, `f`,
///   `s`, `s_eq`, `u_map_d`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empqp_problem_new_dense_f64(
    n: usize,
    m_ineq: usize,
    p: usize,
    h: *const f64,
    c: *const f64,
    f: *const f64,
    a: *const f64,
    b: *const f64,
    s: *const f64,
    m_eq: usize,
    a_eq: *const f64,
    b_eq: *const f64,
    s_eq: *const f64,
    lb_th: *const f64,
    ub_th: *const f64,
    m_th: usize,
    g_th: *const f64,
    h_th: *const f64,
    ny: usize,
    u_map_c: *const f64,
    u_map_d: *const f64,
    out_prob: *mut *mut EmpqpProblem,
) -> i32 {
    ffi_guard(|| {
        unsafe {
            *check_non_null_mut(out_prob, "out_prob")? = ptr::null_mut();
        }

        if n == 0 || p == 0 {
            return Err(err_arg(format!(
                "invalid problem dimensions: n={n}, p={p} (both must be >= 1)"
            )));
        }
        let m_total = m_ineq
            .checked_add(m_eq)
            .ok_or_else(|| err_arg("m_ineq + m_eq overflow"))?;
        check_u32_dim(n, "n")?;
        check_u32_dim(m_total, "m_ineq + m_eq")?;
        check_u32_dim(p, "p")?;
        check_u32_dim(m_th, "m_th")?;
        check_u32_dim(ny, "ny")?;

        let nn = checked_mul_len(n, n, "n * n")?;
        let np = checked_mul_len(n, p, "n * p")?;
        let m_ineq_n = checked_mul_len(m_ineq, n, "m_ineq * n")?;
        let m_ineq_p = checked_mul_len(m_ineq, p, "m_ineq * p")?;
        let m_eq_n = checked_mul_len(m_eq, n, "m_eq * n")?;
        let m_eq_p = checked_mul_len(m_eq, p, "m_eq * p")?;
        let m_total_n = checked_mul_len(m_total, n, "m_total * n")?;
        let m_total_p = checked_mul_len(m_total, p, "m_total * p")?;
        let m_th_p = checked_mul_len(m_th, p, "m_th * p")?;
        let ny_n = checked_mul_len(ny, n, "ny * n")?;

        // Validate addressable byte bounds upfront even for optional NULL arrays.
        let _ = checked_byte_len::<f64>(nn, "h")?;
        let _ = checked_byte_len::<f64>(n, "c")?;
        let _ = checked_byte_len::<f64>(np, "f")?;
        let _ = checked_byte_len::<f64>(m_total_n, "a")?;
        let _ = checked_byte_len::<f64>(m_total, "b")?;
        let _ = checked_byte_len::<f64>(m_total_p, "b_th")?;
        let _ = checked_byte_len::<f64>(p, "theta")?;
        let _ = checked_byte_len::<f64>(m_th_p, "g_th")?;
        let _ = checked_byte_len::<f64>(m_th, "h_th")?;
        let _ = checked_byte_len::<u32>(m_eq, "eq")?;
        let _ = checked_byte_len::<f64>(ny_n, "u_map_c")?;
        let _ = checked_byte_len::<f64>(ny, "u_map_d")?;

        // Phase 1: Zero-copy borrow and validate all inputs before allocating owned buffers.
        let h_opt = unsafe { optional_finite_slice(h, nn, "h")? };
        let c_opt = unsafe { optional_finite_slice(c, n, "c")? };
        let f_opt = unsafe { optional_finite_slice(f, np, "f")? };

        let (a_slice, b_slice, s_opt) = if m_ineq > 0 {
            let a_s = unsafe { required_finite_slice(a, m_ineq_n, "a")? };
            let b_s = unsafe { required_finite_slice(b, m_ineq, "b")? };
            let s_s = unsafe { optional_finite_slice(s, m_ineq_p, "s")? };
            (a_s, b_s, s_s)
        } else {
            (&[][..], &[][..], None)
        };

        let (aeq_slice, beq_slice, seq_opt) = if m_eq > 0 {
            let ae_s = unsafe { required_finite_slice(a_eq, m_eq_n, "a_eq")? };
            let be_s = unsafe { required_finite_slice(b_eq, m_eq, "b_eq")? };
            let se_s = unsafe { optional_finite_slice(s_eq, m_eq_p, "s_eq")? };
            (ae_s, be_s, se_s)
        } else {
            (&[][..], &[][..], None)
        };

        let lb_slice = unsafe { required_finite_slice(lb_th, p, "lb_th")? };
        let ub_slice = unsafe { required_finite_slice(ub_th, p, "ub_th")? };

        let (gth_slice, hth_slice) = if m_th > 0 {
            let g_s = unsafe { required_finite_slice(g_th, m_th_p, "g_th")? };
            let h_s = unsafe { required_finite_slice(h_th, m_th, "h_th")? };
            (g_s, h_s)
        } else {
            (&[][..], &[][..])
        };

        let (umap_c_opt, umap_d_opt) = if ny > 0 {
            let uc = unsafe { required_finite_slice(u_map_c, ny_n, "u_map_c")? };
            let ud = unsafe { optional_finite_slice(u_map_d, ny, "u_map_d")? };
            (Some(uc), ud)
        } else {
            (None, None)
        };

        // Reject inverted parameter box bounds before allocating owned buffers.
        for j in 0..p {
            if lb_slice[j] > ub_slice[j] {
                return Err(err_arg(format!(
                    "thmin[{j}]={} > thmax[{j}]={}",
                    lb_slice[j], ub_slice[j]
                )));
            }
        }

        // Phase 2: Fallibly materialize owned `MpqpRaw` and optional `OutputMap`.
        let h_vec = match h_opt {
            Some(v) => try_alloc_copy(v, "h")?,
            None => try_alloc_zeros(nn, "h")?,
        };
        let f_vec = match c_opt {
            Some(v) => try_alloc_copy(v, "c")?,
            None => try_alloc_zeros(n, "c")?,
        };
        let f_th_vec = match f_opt {
            Some(v) => try_alloc_copy(v, "f")?,
            None => try_alloc_zeros(np, "f")?,
        };

        let mut a_vec = try_vec_with_capacity::<f64>(m_total_n, "a")?;
        a_vec.extend_from_slice(a_slice);
        a_vec.extend_from_slice(aeq_slice);

        let mut b_vec = try_vec_with_capacity::<f64>(m_total, "b")?;
        b_vec.extend_from_slice(b_slice);
        b_vec.extend_from_slice(beq_slice);

        let mut b_th_vec = try_vec_with_capacity::<f64>(m_total_p, "b_th")?;
        if let Some(ss) = s_opt {
            b_th_vec.extend_from_slice(ss);
        } else {
            b_th_vec.resize(m_ineq_p, 0.0);
        }
        if let Some(ses) = seq_opt {
            b_th_vec.extend_from_slice(ses);
        } else {
            b_th_vec.resize(m_total_p, 0.0);
        }

        // Transpose row-major `G_th` `(m_th, p)` into `MpqpRaw.ath` `(p, m_th)` (`A_theta^T`).
        let mut ath_vec = try_alloc_zeros::<f64>(m_th_p, "ath")?;
        for row in 0..m_th {
            for j in 0..p {
                ath_vec[j * m_th + row] = gth_slice[row * p + j];
            }
        }
        let bth_vec = try_alloc_copy(hth_slice, "bth")?;
        let thmin = try_alloc_copy(lb_slice, "lb_th")?;
        let thmax = try_alloc_copy(ub_slice, "ub_th")?;

        let mut eq_vec = try_vec_with_capacity::<u32>(m_eq, "eq")?;
        eq_vec.extend((m_ineq..m_total).map(|idx| idx as u32));

        let raw = MpqpRaw {
            n,
            m: m_total,
            p,
            k_th: m_th,
            n_eq: m_eq,
            flags: FLAG_ROW_MAJOR,
            h: h_vec,
            f: f_vec,
            f_th: f_th_vec,
            a: a_vec,
            b: b_vec,
            b_th: b_th_vec,
            thmin,
            thmax,
            ath: ath_vec,
            bth: bth_vec,
            eq: eq_vec,
            meta_json: String::new(),
        };
        raw.validate_structure().map_err(err_arg)?;

        let output_map = if let Some(uc) = umap_c_opt {
            let om = OutputMap {
                ny,
                c: try_alloc_copy(uc, "u_map_c")?,
                d: match umap_d_opt {
                    Some(v) => try_alloc_copy(v, "u_map_d")?,
                    None => try_alloc_zeros(ny, "u_map_d")?,
                },
            };
            om.validate(n).map_err(err_arg)?;
            Some(om)
        } else {
            None
        };

        let raw_handle = Box::into_raw(Box::new(EmpqpProblem { raw, output_map }));
        unsafe {
            *check_non_null_mut(out_prob, "out_prob")? = raw_handle;
        }
        Ok(())
    })
}

/// Load an `.mpqpbin` v1 problem file from disk into an owned [`EmpqpProblem`].
#[no_mangle]
pub unsafe extern "C" fn empqp_problem_load_file(
    path_utf8: *const c_char,
    out_prob: *mut *mut EmpqpProblem,
) -> i32 {
    ffi_guard(|| {
        unsafe {
            *check_non_null_mut(out_prob, "out_prob")? = ptr::null_mut();
        }

        let path = unsafe { cstr_to_str(path_utf8, "path_utf8")? };
        let raw = MpqpRaw::load_mpqpbin(path).map_err(|e| (EMPQP_ERR_IO, e))?;
        raw.validate_structure().map_err(err_arg)?;
        let raw_handle = Box::into_raw(Box::new(EmpqpProblem {
            raw,
            output_map: None,
        }));
        unsafe {
            *check_non_null_mut(out_prob, "out_prob")? = raw_handle;
        }
        Ok(())
    })
}

/// Save an [`EmpqpProblem`] to disk in `.mpqpbin` v1 binary format (with CRC32).
#[no_mangle]
pub unsafe extern "C" fn empqp_problem_save_file(
    prob: *const EmpqpProblem,
    path_utf8: *const c_char,
) -> i32 {
    ffi_guard(|| {
        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let path = unsafe { cstr_to_str(path_utf8, "path_utf8")? };
        prob_ref
            .raw
            .save_mpqpbin(path)
            .map_err(|e| (EMPQP_ERR_IO, e))
    })
}

/// Query dimensions of an [`EmpqpProblem`]. Each output pointer is optional (`NULL` skips it).
#[no_mangle]
pub unsafe extern "C" fn empqp_problem_dims(
    prob: *const EmpqpProblem,
    n_out: *mut usize,
    m_out: *mut usize,
    p_out: *mut usize,
    m_eq_out: *mut usize,
    m_th_out: *mut usize,
    ny_out: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        check_opt_aligned(n_out, "n_out")?;
        check_opt_aligned(m_out, "m_out")?;
        check_opt_aligned(p_out, "p_out")?;
        check_opt_aligned(m_eq_out, "m_eq_out")?;
        check_opt_aligned(m_th_out, "m_th_out")?;
        check_opt_aligned(ny_out, "ny_out")?;
        let su = size_of::<usize>();
        check_ptrs_disjoint(&[
            (prob.cast::<u8>(), size_of::<EmpqpProblem>(), "prob"),
            (n_out.cast::<u8>(), su, "n_out"),
            (m_out.cast::<u8>(), su, "m_out"),
            (p_out.cast::<u8>(), su, "p_out"),
            (m_eq_out.cast::<u8>(), su, "m_eq_out"),
            (m_th_out.cast::<u8>(), su, "m_th_out"),
            (ny_out.cast::<u8>(), su, "ny_out"),
        ])?;
        if !n_out.is_null() {
            unsafe { *n_out = prob_ref.raw.n };
        }
        if !m_out.is_null() {
            unsafe { *m_out = prob_ref.raw.m };
        }
        if !p_out.is_null() {
            unsafe { *p_out = prob_ref.raw.p };
        }
        if !m_eq_out.is_null() {
            unsafe { *m_eq_out = prob_ref.raw.n_eq };
        }
        if !m_th_out.is_null() {
            unsafe { *m_th_out = prob_ref.raw.k_th };
        }
        if !ny_out.is_null() {
            unsafe { *ny_out = prob_ref.output_map.as_ref().map_or(0, |om| om.ny) };
        }
        Ok(())
    })
}

/// Attach or clear an optional output map `y*(theta) = C z*(theta) + d` on an [`EmpqpProblem`].
///
/// Passing `ny == 0` clears any previously attached output map.
#[no_mangle]
pub unsafe extern "C" fn empqp_problem_set_output_map(
    prob: *mut EmpqpProblem,
    ny: usize,
    u_map_c: *const f64,
    u_map_d: *const f64,
) -> i32 {
    ffi_guard(|| {
        if ny == 0 {
            let prob_mut = unsafe { check_non_null_mut(prob, "prob")? };
            prob_mut.output_map = None;
            return Ok(());
        }
        let n = unsafe { check_non_null(prob, "prob")? }.raw.n;
        check_u32_dim(ny, "ny")?;
        let ny_n = checked_mul_len(ny, n, "ny * n")?;
        if u_map_c.is_null() {
            return Err(err_null("u_map_c"));
        }
        check_no_overlap(prob, 1, u_map_c, ny_n, "prob", "u_map_c")?;
        check_no_overlap(prob, 1, u_map_d, ny, "prob", "u_map_d")?;
        let uc = unsafe { required_finite_slice(u_map_c, ny_n, "u_map_c")? };
        let ud = unsafe { optional_finite_slice(u_map_d, ny, "u_map_d")? };
        let om = OutputMap {
            ny,
            c: try_alloc_copy(uc, "u_map_c")?,
            d: match ud {
                Some(v) => try_alloc_copy(v, "u_map_d")?,
                None => try_alloc_zeros(ny, "u_map_d")?,
            },
        };
        om.validate(n).map_err(err_arg)?;
        let prob_mut = unsafe { check_non_null_mut(prob, "prob")? };
        prob_mut.output_map = Some(om);
        Ok(())
    })
}

/// Free an [`EmpqpProblem`] handle. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn empqp_problem_free(prob: *mut EmpqpProblem) {
    ffi_guard_void(|| {
        if !prob.is_null() {
            drop(unsafe { Box::from_raw(prob) });
        }
    });
}
