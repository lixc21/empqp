//! Double-precision warm-basis Clarkson solver (`minrep_f64`) for ultra-thin cells, `p > 8`, and edge survivors.
//!
//! # Architectural Boundary
//! Resolves `RowState::Unknown` constraints in `f64` precision without heap allocations. When a strictly
//! interior center `cur_theta` is available (`min_s_64 > 1e-15`), `x = 0` is strictly primal feasible and
//! the perturbed outer-box corner `init_corner_f64` is analytically dual feasible (`cond(B) == 1`), so
//! [`ClarksonVertexF64::resolve_rows_ws`] prices over all non-redundant constraints `r != cand` with zero
//! cold `DualSimplexLp` Phase-I/Phase-II calls. `DualSimplexLp::reset_in_place` is retained exclusively
//! behind `min_s_64 <= 1e-15` for uncentered degenerate polyhedra via [`resolve_row_lp_fallback_f64`].
//!
//! # Primary Types & Entry Points
//! - [`MinrepCtx64`]: Shared problem-view context eliminating multi-slice pass-through boilerplate.
//! - [`ClarksonVertexF64`]: Warm `p x p` `f64` Simplex resolver (`resolve_rows_ws`) with kept-basis
//!   normal-cone batch redundancy sweeps.
//! - [`run_minrep_clarkson_f64_ws`]: Full `f64` minimal H-representation pipeline with `HalfspaceSoA<f64>`
//!   SIMD ray-shooting (`empqp_core::simd::ray_shoot_f64`) + warm `ClarksonVertexF64` resolution.
//! - [`refactorize_f64_ctx`] and [`row_dot_x_f64`]: Shared `f64` basis LU and residual helpers.

use std::time::Instant;

use empqp_core::cpu::fmadd;
#[cfg(target_arch = "x86_64")]
use empqp_core::cpu::CpuTier;
use empqp_core::linalg::neumaier_dot;
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::simd::{align_up, ray_shoot_f64, HalfspaceSoA, LANE_ALIGN};

use crate::minrep::{
    accept_hit_with_f64_witness_flat, certify_dual_ub_basis, check_witness_row_scalar,
    fbbt_dom_box_f64, fill_batch_from_kept, verify_strict_witness_ws, MinrepWorkspace, RowState,
    MAX_P_F32,
};
#[cfg(target_arch = "x86_64")]
use crate::minrep_avx2::{init_inv_s64_avx2, init_inv_s64_only_avx2, ray_shoot_soa_f64_avx2};

/// Shared borrowed context for double-precision `minrep` basis factorization, Simplex, and certification.
#[derive(Clone, Copy)]
pub(crate) struct MinrepCtx64<'a> {
    pub a_flat: &'a [f64],
    pub b_flat: &'a [f64],
    pub row_err_flat: &'a [f64],
    pub cur_theta: &'a [f64],
    pub slacks_64: &'a [f64],
    pub box_pos: &'a [f64],
    pub box_neg: &'a [f64],
    pub m: usize,
    pub p: usize,
    pub outer_box_bound: f64,
    #[cfg(target_arch = "x86_64")]
    pub use_avx2: bool,
}

struct SimplexWork64<'a> {
    basis: &'a mut [usize],
    b_inv_t: &'a mut [f64],
    x: &'a mut [f64],
    y: &'a mut [f64],
    nrm2: &'a mut [f64],
    d: &'a mut [f64],
    u: &'a mut [f64],
    c0: &'a mut [f64],
    lu: &'a mut [f64],
    perm: &'a mut [usize],
    rhs_tmp: &'a mut [f64],
    sol_tmp: &'a mut [f64],
}

#[inline(always)]
fn row_rhs_f64(ctx: &MinrepCtx64<'_>, r: usize) -> f64 {
    if r < ctx.m {
        ctx.slacks_64[r]
    } else if (r - ctx.m).is_multiple_of(2) {
        ctx.box_pos[(r - ctx.m) / 2]
    } else {
        ctx.box_neg[(r - ctx.m) / 2]
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_dot_x_f64(
    r: usize,
    m: usize,
    p: usize,
    a_flat: &[f64],
    rhs_rows: &[f64],
    box_pos: &[f64],
    box_neg: &[f64],
    x: &[f64],
) -> (f64, f64, f64) {
    if r < m {
        let row = &a_flat[r * p..(r + 1) * p];
        let mut dot = 0.0f64;
        let mut abs_s = 0.0f64;
        for j in 0..p {
            dot = fmadd(row[j], x[j], dot);
            abs_s = fmadd(row[j].abs(), x[j].abs(), abs_s);
        }
        (dot, rhs_rows[r], abs_s)
    } else {
        let dim = (r - m) / 2;
        let is_pos = (r - m).is_multiple_of(2);
        let v = if is_pos { x[dim] } else { -x[dim] };
        let rhs = if is_pos { box_pos[dim] } else { box_neg[dim] };
        (v, rhs, v.abs())
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn refactorize_f64_avx2_cap<const CAP: usize>(
    ctx: &MinrepCtx64<'_>,
    basis: &[usize],
    b_inv_t: &mut [f64],
    x_out: &mut [f64],
) -> bool {
    use core::arch::x86_64::*;
    let m = ctx.m;
    let p = ctx.p;
    debug_assert!(p >= 1 && p <= CAP && b_inv_t.len() >= p * p && x_out.len() >= p);
    let nq = (p + 3) >> 2;
    let a_ptr = ctx.a_flat.as_ptr();
    let mut mm = MatTile([[0.0f64; CAP]; CAP]);
    let mut inv = MatTile([[0.0f64; CAP]; CAP]);
    let mut bbv = [0.0f64; CAP];

    for k in 0..p {
        let r = *basis.get_unchecked(k);
        if r < m {
            let rp = a_ptr.add(r * p);
            let dst = mm.0[k].as_mut_ptr();
            let mut j = 0usize;
            while j + 4 <= p {
                _mm256_store_pd(dst.add(j), _mm256_loadu_pd(rp.add(j)));
                j += 4;
            }
            while j < p {
                *dst.add(j) = *rp.add(j);
                j += 1;
            }
            bbv[k] = *ctx.slacks_64.get_unchecked(r);
        } else {
            let o = r - m;
            let dim = o >> 1;
            if (o & 1) == 0 {
                mm.0[k][dim] = 1.0;
                bbv[k] = *ctx.box_pos.get_unchecked(dim);
            } else {
                mm.0[k][dim] = -1.0;
                bbv[k] = *ctx.box_neg.get_unchecked(dim);
            }
        }
        inv.0[k][k] = 1.0;
    }

    for col in 0..p {
        let mut piv = col;
        let mut best = mm.0[col][col].abs();
        for r in (col + 1)..p {
            let v = mm.0[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best < 1e-13 {
            return false;
        }
        if piv != col {
            mm.0.swap(col, piv);
            inv.0.swap(col, piv);
        }
        let inv_d = 1.0 / mm.0[col][col];
        if !inv_d.is_finite() {
            return false;
        }
        let vg = _mm256_set1_pd(inv_d);
        let q_start = col >> 2;
        for q4 in q_start..nq {
            let off = 4 * q4;
            let v = _mm256_mul_pd(_mm256_load_pd(mm.0[col].as_ptr().add(off)), vg);
            _mm256_store_pd(mm.0[col].as_mut_ptr().add(off), v);
        }
        for q4 in 0..nq {
            let off = 4 * q4;
            let v = _mm256_mul_pd(_mm256_load_pd(inv.0[col].as_ptr().add(off)), vg);
            _mm256_store_pd(inv.0[col].as_mut_ptr().add(off), v);
        }
        for r in 0..p {
            if r == col {
                continue;
            }
            let h = mm.0[r][col];
            if !h.is_finite() {
                return false;
            }
            if h != 0.0 {
                let vnh = _mm256_set1_pd(-h);
                for q4 in q_start..nq {
                    let off = 4 * q4;
                    let mr = _mm256_fmadd_pd(
                        vnh,
                        _mm256_load_pd(mm.0[col].as_ptr().add(off)),
                        _mm256_load_pd(mm.0[r].as_ptr().add(off)),
                    );
                    _mm256_store_pd(mm.0[r].as_mut_ptr().add(off), mr);
                }
                for q4 in 0..nq {
                    let off = 4 * q4;
                    let ir = _mm256_fmadd_pd(
                        vnh,
                        _mm256_load_pd(inv.0[col].as_ptr().add(off)),
                        _mm256_load_pd(inv.0[r].as_ptr().add(off)),
                    );
                    _mm256_store_pd(inv.0[r].as_mut_ptr().add(off), ir);
                }
            }
        }
    }

    // Transpose `inv` (`B^{-1}`) into `mm` (`B^{-T}`), then copy packed rows to `b_inv_t` and compute `x_out`.
    let v_zero = _mm256_setzero_pd();
    for qr in 0..nq {
        let r_base = 4 * qr;
        for qc in 0..nq {
            let c_base = 4 * qc;
            let r0 = _mm256_load_pd(inv.0[r_base].as_ptr().add(c_base));
            let r1 = if r_base + 1 < p {
                _mm256_load_pd(inv.0[r_base + 1].as_ptr().add(c_base))
            } else {
                v_zero
            };
            let r2 = if r_base + 2 < p {
                _mm256_load_pd(inv.0[r_base + 2].as_ptr().add(c_base))
            } else {
                v_zero
            };
            let r3 = if r_base + 3 < p {
                _mm256_load_pd(inv.0[r_base + 3].as_ptr().add(c_base))
            } else {
                v_zero
            };
            let (c0, c1, c2, c3) = transpose_4x4_pd_tile(r0, r1, r2, r3);
            let cols = [c0, c1, c2, c3];
            let nc = (p - c_base).min(4);
            for j in 0..nc {
                _mm256_store_pd(mm.0[c_base + j].as_mut_ptr().add(r_base), cols[j]);
            }
        }
    }

    let b_out = b_inv_t.as_mut_ptr();
    for k in 0..p {
        let src = mm.0[k].as_ptr();
        let dst = b_out.add(k * p);
        let mut j = 0usize;
        while j + 4 <= p {
            let v = _mm256_load_pd(src.add(j));
            if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_sub_pd(v, v), v_zero)) != 0xF {
                return false;
            }
            _mm256_storeu_pd(dst.add(j), v);
            j += 4;
        }
        while j < p {
            let v = *src.add(j);
            if !v.is_finite() {
                return false;
            }
            *dst.add(j) = v;
            j += 1;
        }
    }

    let mut xv = VecTile([0.0f64; CAP]);
    for q4 in 0..nq {
        let off = 4 * q4;
        let mut acc = v_zero;
        for k in 0..p {
            acc = _mm256_fmadd_pd(
                _mm256_load_pd(mm.0[k].as_ptr().add(off)),
                _mm256_set1_pd(bbv[k]),
                acc,
            );
        }
        _mm256_store_pd(xv.0.as_mut_ptr().add(off), acc);
    }
    let mut res = [0.0f64; CAP];
    for k in 0..p {
        let r = *basis.get_unchecked(k);
        let ax = if r < m {
            let rp = a_ptr.add(r * p);
            let mut acc = v_zero;
            let mut j = 0usize;
            while j + 4 <= p {
                acc = _mm256_fmadd_pd(
                    _mm256_loadu_pd(rp.add(j)),
                    _mm256_load_pd(xv.0.as_ptr().add(j)),
                    acc,
                );
                j += 4;
            }
            let mut s = hsum256_pd_tile(acc);
            while j < p {
                s = fma64_tile(*rp.add(j), xv.0[j], s);
                j += 1;
            }
            s
        } else {
            let o = r - m;
            let dim = o >> 1;
            if (o & 1) == 0 {
                xv.0[dim]
            } else {
                -xv.0[dim]
            }
        };
        res[k] = bbv[k] - ax;
    }
    for q4 in 0..nq {
        let off = 4 * q4;
        let mut acc = _mm256_load_pd(xv.0.as_ptr().add(off));
        for k in 0..p {
            acc = _mm256_fmadd_pd(
                _mm256_load_pd(mm.0[k].as_ptr().add(off)),
                _mm256_set1_pd(res[k]),
                acc,
            );
        }
        _mm256_store_pd(xv.0.as_mut_ptr().add(off), acc);
    }
    let x_ptr = x_out.as_mut_ptr();
    for j in 0..p {
        let v = xv.0[j];
        if !v.is_finite() {
            return false;
        }
        *x_ptr.add(j) = v;
    }
    true
}

#[inline(never)]
pub(crate) fn refactorize_f64_ctx(
    ctx: &MinrepCtx64<'_>,
    basis: &[usize],
    lu: &mut [f64],
    perm: &mut [usize],
    rhs_tmp: &mut [f64],
    sol_tmp: &mut [f64],
    b_inv_t: &mut [f64],
    x_out: &mut [f64],
) -> bool {
    let m = ctx.m;
    let p = ctx.p;
    #[cfg(target_arch = "x86_64")]
    if ctx.use_avx2 && (4..=32).contains(&p) {
        return unsafe {
            if p <= 8 {
                refactorize_f64_avx2_cap::<8>(ctx, basis, b_inv_t, x_out)
            } else if p <= 16 {
                refactorize_f64_avx2_cap::<16>(ctx, basis, b_inv_t, x_out)
            } else {
                refactorize_f64_avx2_cap::<32>(ctx, basis, b_inv_t, x_out)
            }
        };
    }
    for (i, slot) in perm[..p].iter_mut().enumerate() {
        *slot = i;
    }
    for (col, &r) in basis[..p].iter().enumerate() {
        if r < m {
            for i in 0..p {
                lu[i * p + col] = ctx.a_flat[r * p + i];
            }
        } else {
            let d = (r - m) / 2;
            let s = if (r - m).is_multiple_of(2) { 1.0 } else { -1.0 };
            for i in 0..p {
                lu[i * p + col] = if i == d { s } else { 0.0 };
            }
        }
    }
    for k in 0..p {
        let mut piv_r = k;
        let mut max_v = lu[k * p + k].abs();
        for i in (k + 1)..p {
            let v = lu[i * p + k].abs();
            if v > max_v {
                max_v = v;
                piv_r = i;
            }
        }
        if !max_v.is_finite() || max_v < 1e-13 {
            return false;
        }
        if piv_r != k {
            perm.swap(k, piv_r);
            for j in 0..p {
                lu.swap(k * p + j, piv_r * p + j);
            }
        }
        let inv_d = 1.0 / lu[k * p + k];
        for i in (k + 1)..p {
            let mult = lu[i * p + k] * inv_d;
            lu[i * p + k] = mult;
            for j in (k + 1)..p {
                lu[i * p + j] = fmadd(-mult, lu[k * p + j], lu[i * p + j]);
            }
        }
    }
    for j in 0..p {
        for i in 0..p {
            rhs_tmp[i] = if perm[i] == j { 1.0 } else { 0.0 };
            let mut s = rhs_tmp[i];
            for c in 0..i {
                s = fmadd(-lu[i * p + c], sol_tmp[c], s);
            }
            sol_tmp[i] = s;
        }
        for i in (0..p).rev() {
            let mut s = sol_tmp[i];
            for c in (i + 1)..p {
                s = fmadd(-lu[i * p + c], sol_tmp[c], s);
            }
            let v = s / lu[i * p + i];
            if !v.is_finite() {
                return false;
            }
            sol_tmp[i] = v;
            b_inv_t[i * p + j] = v;
        }
    }
    x_out[..p].fill(0.0);
    for (k, &br_idx) in basis[..p].iter().enumerate() {
        let bk = row_rhs_f64(ctx, br_idx);
        let off = k * p;
        for j in 0..p {
            x_out[j] = fmadd(b_inv_t[off + j], bk, x_out[j]);
        }
    }
    for (k, &br_idx) in basis[..p].iter().enumerate() {
        let (ax, bk, _) = row_dot_x_f64(
            br_idx,
            m,
            p,
            ctx.a_flat,
            ctx.slacks_64,
            ctx.box_pos,
            ctx.box_neg,
            x_out,
        );
        rhs_tmp[k] = bk - ax;
    }
    for k in 0..p {
        let rk = rhs_tmp[k];
        let off = k * p;
        for j in 0..p {
            x_out[j] = fmadd(b_inv_t[off + j], rk, x_out[j]);
        }
    }
    x_out[..p].iter().all(|v| v.is_finite())
}

#[inline]
fn init_corner_f64(ctx: &MinrepCtx64<'_>, cand_dir: &[f64], w: &mut SimplexWork64<'_>) {
    let p = ctx.p;
    let m = ctx.m;
    w.b_inv_t[..p * p].fill(0.0);
    for j in 0..p {
        let raw = cand_dir[j];
        let cj = if raw.abs() >= 1e-6 {
            raw
        } else if (j & 1) == 0 {
            1e-3
        } else {
            -1e-3
        };
        w.c0[j] = cj;
        if cj >= 0.0 {
            w.basis[j] = m + 2 * j;
            w.b_inv_t[j * p + j] = 1.0;
            w.x[j] = ctx.box_pos[j];
            w.y[j] = cj;
        } else {
            w.basis[j] = m + 2 * j + 1;
            w.b_inv_t[j * p + j] = -1.0;
            w.x[j] = -ctx.box_neg[j];
            w.y[j] = -cj;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_binv_vec_f64_avx2(b_inv_t: &[f64], vec: &[f64], out: &mut [f64], p: usize) -> f64 {
    use core::arch::x86_64::*;
    debug_assert!(b_inv_t.len() >= p * p && vec.len() >= p && out.len() >= p);
    let b_ptr = b_inv_t.as_ptr();
    let v_ptr = vec.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let mut u_max = 0.0f64;
    for k in 0..p {
        let rk = b_ptr.add(k * p);
        let mut acc = _mm256_setzero_pd();
        let mut j = 0usize;
        while j + 4 <= p {
            acc = _mm256_fmadd_pd(
                _mm256_loadu_pd(rk.add(j)),
                _mm256_loadu_pd(v_ptr.add(j)),
                acc,
            );
            j += 4;
        }
        let mut lo = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd::<1>(acc));
        if j + 2 <= p {
            lo = _mm_fmadd_pd(_mm_loadu_pd(rk.add(j)), _mm_loadu_pd(v_ptr.add(j)), lo);
            j += 2;
        }
        let mut s = _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
        if j < p {
            s = fma64_tile(*rk.add(j), *v_ptr.add(j), s);
        }
        *o_ptr.add(k) = s;
        let a = s.abs();
        if a > u_max {
            u_max = a;
        }
    }
    u_max
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn init_y_nrm2_f64_avx2(
    b_inv_t: &[f64],
    a_c: &[f64],
    y: &mut [f64],
    nrm2: &mut [f64],
    p: usize,
) {
    use core::arch::x86_64::*;
    debug_assert!(b_inv_t.len() >= p * p && a_c.len() >= p && y.len() >= p && nrm2.len() >= p);
    let b_ptr = b_inv_t.as_ptr();
    let a_ptr = a_c.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let n_ptr = nrm2.as_mut_ptr();
    for k in 0..p {
        let rk = b_ptr.add(k * p);
        let mut yv = _mm256_setzero_pd();
        let mut nv = _mm256_setzero_pd();
        let mut j = 0usize;
        while j + 4 <= p {
            let rj = _mm256_loadu_pd(rk.add(j));
            yv = _mm256_fmadd_pd(rj, _mm256_loadu_pd(a_ptr.add(j)), yv);
            nv = _mm256_fmadd_pd(rj, rj, nv);
            j += 4;
        }
        let mut y2 = _mm_add_pd(_mm256_castpd256_pd128(yv), _mm256_extractf128_pd::<1>(yv));
        let mut n2 = _mm_add_pd(_mm256_castpd256_pd128(nv), _mm256_extractf128_pd::<1>(nv));
        if j + 2 <= p {
            let rj = _mm_loadu_pd(rk.add(j));
            y2 = _mm_fmadd_pd(rj, _mm_loadu_pd(a_ptr.add(j)), y2);
            n2 = _mm_fmadd_pd(rj, rj, n2);
            j += 2;
        }
        let mut yk = _mm_cvtsd_f64(_mm_add_sd(y2, _mm_unpackhi_pd(y2, y2)));
        let mut nk = _mm_cvtsd_f64(_mm_add_sd(n2, _mm_unpackhi_pd(n2, n2)));
        if j < p {
            let rj = *rk.add(j);
            yk = fma64_tile(rj, *a_ptr.add(j), yk);
            nk = fma64_tile(rj, rj, nk);
        }
        *y_ptr.add(k) = yk;
        *n_ptr.add(k) = nk;
    }
}

#[inline]
fn matvec_binv_vec_f64(
    ctx: &MinrepCtx64<'_>,
    b_inv_t: &[f64],
    vec: &[f64],
    out: &mut [f64],
) -> f64 {
    let p = ctx.p;
    #[cfg(target_arch = "x86_64")]
    if ctx.use_avx2 && p >= 4 {
        return unsafe { matvec_binv_vec_f64_avx2(b_inv_t, vec, out, p) };
    }
    let mut u_max = 0.0f64;
    for k in 0..p {
        let mut s = 0.0f64;
        for j in 0..p {
            s = fmadd(b_inv_t[k * p + j], vec[j], s);
        }
        out[k] = s;
        u_max = u_max.max(s.abs());
    }
    u_max
}

#[inline]
fn init_y_nrm2_f64(
    ctx: &MinrepCtx64<'_>,
    b_inv_t: &[f64],
    a_c: &[f64],
    y: &mut [f64],
    nrm2: &mut [f64],
) {
    let p = ctx.p;
    #[cfg(target_arch = "x86_64")]
    if ctx.use_avx2 && p >= 4 {
        unsafe {
            init_y_nrm2_f64_avx2(b_inv_t, a_c, y, nrm2, p);
        }
        return;
    }
    for k in 0..p {
        let off = k * p;
        let mut yk = 0.0f64;
        let mut n2 = 0.0f64;
        for j in 0..p {
            let bkj = b_inv_t[off + j];
            yk = fmadd(bkj, a_c[j], yk);
            n2 = fmadd(bkj, bkj, n2);
        }
        y[k] = yk;
        nrm2[k] = n2;
    }
}

#[inline]
fn matvec_binv_row_f64(ctx: &MinrepCtx64<'_>, b_inv_t: &[f64], enter: usize, u: &mut [f64]) -> f64 {
    let p = ctx.p;
    if enter < ctx.m {
        let a_ent = &ctx.a_flat[enter * p..(enter + 1) * p];
        matvec_binv_vec_f64(ctx, b_inv_t, a_ent, u)
    } else {
        let mut u_max = 0.0f64;
        let dim = (enter - ctx.m) / 2;
        let sgn = if (enter - ctx.m).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        for k in 0..p {
            let s = sgn * b_inv_t[k * p + dim];
            u[k] = s;
            u_max = u_max.max(s.abs());
        }
        u_max
    }
}

#[inline]
fn basis_residuals_ok_f64(ctx: &MinrepCtx64<'_>, basis: &[usize], x: &[f64]) -> bool {
    for &br in &basis[..ctx.p] {
        let (ax, bk, ax_abs) = row_dot_x_f64(
            br,
            ctx.m,
            ctx.p,
            ctx.a_flat,
            ctx.slacks_64,
            ctx.box_pos,
            ctx.box_neg,
            x,
        );
        if !ax.is_finite() || (ax - bk).abs() > 1e-11 * (bk.abs() + ax_abs) {
            return false;
        }
    }
    true
}

#[inline(never)]
fn verify_strict_witness_active(
    active_rows: &[usize],
    a_flat: &[f64],
    b_flat: &[f64],
    p: usize,
    target: usize,
    theta_w: &[f64],
) -> bool {
    let p_th_inf = (p as f64) * theta_w.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let higham_g = ((p + 3) as f64) * (0.5 * f64::EPSILON);
    if !check_witness_row_scalar(
        &a_flat[target * p..(target + 1) * p],
        b_flat[target],
        theta_w,
        higham_g,
        p_th_inf,
        true,
    ) {
        return false;
    }
    for &k in active_rows {
        if k == target {
            continue;
        }
        if !check_witness_row_scalar(
            &a_flat[k * p..(k + 1) * p],
            b_flat[k],
            theta_w,
            higham_g,
            p_th_inf,
            false,
        ) {
            return false;
        }
    }
    true
}

#[inline(never)]
fn kick_cand_from_basis_f64(
    ctx: &MinrepCtx64<'_>,
    active_rows: &[usize],
    cand: usize,
    k_cand: usize,
    w: &mut SimplexWork64<'_>,
) -> bool {
    let m = ctx.m;
    let p = ctx.p;
    let l_off = k_cand * p;
    let mut d_inf = 0.0f64;
    for j in 0..p {
        w.d[j] = w.b_inv_t[l_off + j];
        d_inf = d_inf.max(w.d[j].abs());
    }
    let dir_floor = (1e-11 * d_inf).max(1e-13);
    let mut ent_opt = None;
    let mut min_t = f64::INFINITY;
    let mut best_ad = 0.0f64;
    for r in active_rows.iter().copied().chain(m..m + 2 * p) {
        if r == cand || w.basis[..p].contains(&r) {
            continue;
        }
        let (ad, ax, br) = if r < m {
            let row = &ctx.a_flat[r * p..(r + 1) * p];
            let mut sd = 0.0f64;
            let mut sx = 0.0f64;
            for j in 0..p {
                sd = fmadd(row[j], w.d[j], sd);
                sx = fmadd(row[j], w.x[j], sx);
            }
            (sd, sx, ctx.slacks_64[r])
        } else {
            let dim = (r - m) / 2;
            let sgn = if (r - m).is_multiple_of(2) { 1.0 } else { -1.0 };
            (sgn * w.d[dim], sgn * w.x[dim], row_rhs_f64(ctx, r))
        };
        if ad <= dir_floor {
            continue;
        }
        let b_lt = ent_opt.is_none_or(|_| ad > best_ad);
        update_min_ratio_f64(
            &mut ent_opt,
            &mut min_t,
            &mut best_ad,
            r,
            (br - ax).max(0.0) / ad,
            ad,
            1e-11,
            b_lt,
        );
    }
    let Some(enter) = ent_opt else {
        return false;
    };
    let u_max = matvec_binv_row_f64(ctx, w.b_inv_t, enter, w.u);
    if !w.u[k_cand].is_finite() || w.u[k_cand] <= (1e-11 * u_max).max(1e-13) {
        return false;
    }
    if !pivot_sm_f64::<false>(ctx, w, k_cand, enter) {
        return false;
    }
    if w.u[k_cand].abs() < 1e-6 * u_max {
        return refactorize_f64_ctx(
            ctx, w.basis, w.lu, w.perm, w.rhs_tmp, w.sol_tmp, w.b_inv_t, w.x,
        );
    }
    true
}

#[inline]
fn pivot_sm_f64<const UPDATE_NRM: bool>(
    ctx: &MinrepCtx64<'_>,
    w: &mut SimplexWork64<'_>,
    leave: usize,
    enter: usize,
) -> bool {
    let p = ctx.p;
    let piv = w.u[leave];
    if !piv.is_finite() || piv.abs() < 1e-12 {
        return false;
    }
    let (ax_ent, b_ent, _) = row_dot_x_f64(
        enter,
        ctx.m,
        p,
        ctx.a_flat,
        ctx.slacks_64,
        ctx.box_pos,
        ctx.box_neg,
        w.x,
    );
    let delta = b_ent - ax_ent;
    if !delta.is_finite() {
        return false;
    }
    let inv_piv = 1.0 / piv;
    let l_off = leave * p;
    let mut n2_l = 0.0f64;
    for j in 0..p {
        let blj = w.b_inv_t[l_off + j] * inv_piv;
        w.b_inv_t[l_off + j] = blj;
        w.x[j] = fmadd(blj, delta, w.x[j]);
        if UPDATE_NRM {
            n2_l = fmadd(blj, blj, n2_l);
        }
    }
    if UPDATE_NRM {
        w.nrm2[leave] = n2_l;
    }
    for k in 0..p {
        if k != leave && w.u[k] != 0.0 {
            let uk = w.u[k];
            let k_off = k * p;
            let mut n2_k = 0.0f64;
            for j in 0..p {
                let v = fmadd(-uk, w.b_inv_t[l_off + j], w.b_inv_t[k_off + j]);
                w.b_inv_t[k_off + j] = v;
                if UPDATE_NRM {
                    n2_k = fmadd(v, v, n2_k);
                }
            }
            if UPDATE_NRM {
                w.nrm2[k] = n2_k;
            }
        }
    }
    w.basis[leave] = enter;
    w.x[..p].iter().all(|v| v.is_finite())
}

#[inline(always)]
fn update_min_ratio_f64(
    opt: &mut Option<usize>,
    min_v: &mut f64,
    best_a: &mut f64,
    idx: usize,
    v: f64,
    a: f64,
    tie_eps: f64,
    bland_lt: bool,
) {
    if !v.is_finite() {
        return;
    }
    let tie = tie_eps * (1.0 + min_v.abs());
    if opt.is_none() || v < *min_v - tie {
        *min_v = v;
        *best_a = a;
        *opt = Some(idx);
    } else if (v - *min_v).abs() <= tie && bland_lt {
        *best_a = a;
        *opt = Some(idx);
    }
}

/// Dual-Simplex repair pricing either over `(kept, first_enter)` (`kept_mode = Some(...)`)
/// or over all non-redundant rows `r != exclude_cand` (`kept_mode = None`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn repair_rows_f64(
    ctx: &MinrepCtx64<'_>,
    state: &[RowState],
    kept_mode: Option<(&[usize], Option<usize>)>,
    exclude_cand: usize,
    has_preset_c0: bool,
    max_iters: usize,
    deadline: Option<Instant>,
    timed_out: &mut bool,
    w: &mut SimplexWork64<'_>,
) -> bool {
    let m = ctx.m;
    let p = ctx.p;
    if !has_preset_c0 {
        w.c0[..p].fill(0.0);
        for (k, &r) in w.basis[..p].iter().enumerate() {
            let wk = 1.0 + 0.03125 * (k as f64);
            w.y[k] = wk;
            if r < m {
                for j in 0..p {
                    w.c0[j] = fmadd(wk, ctx.a_flat[r * p + j], w.c0[j]);
                }
            } else {
                let sgn = if (r - m).is_multiple_of(2) { 1.0 } else { -1.0 };
                w.c0[(r - m) / 2] += wk * sgn;
            }
        }
    }

    let refact_and_yb = |w: &mut SimplexWork64<'_>, check_dual: bool| -> bool {
        if !refactorize_f64_ctx(
            ctx, w.basis, w.lu, w.perm, w.rhs_tmp, w.sol_tmp, w.b_inv_t, w.x,
        ) {
            return false;
        }
        matvec_binv_vec_f64(ctx, w.b_inv_t, w.c0, w.y);
        for k in 0..p {
            let s = w.y[k];
            if check_dual && (!s.is_finite() || s < -1e-7) {
                return false;
            }
            w.y[k] = s.max(0.0);
        }
        true
    };

    let row_viol = |r: usize, x_vec: &[f64]| -> f64 {
        let (ax, br, ax_abs) = row_dot_x_f64(
            r,
            m,
            p,
            ctx.a_flat,
            ctx.slacks_64,
            ctx.box_pos,
            ctx.box_neg,
            x_vec,
        );
        let v = ax - br;
        if v > 1e-11 + 1e-13 * (br.abs() + ax_abs) {
            v
        } else {
            0.0
        }
    };

    let mut piv_since = 0usize;
    for iter in 0..max_iters {
        if (iter & 31) == 31 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            *timed_out = true;
            return false;
        }
        let use_bland = iter >= 16;
        let mut enter_opt: Option<(usize, f64)> = None;

        if let Some((kept, first_enter)) = kept_mode {
            if iter == 0 {
                if let Some(fe) = first_enter {
                    if fe != exclude_cand && !w.basis[..p].contains(&fe) {
                        let viol = row_viol(fe, w.x);
                        if viol > 0.0 {
                            enter_opt = Some((fe, viol));
                        }
                    }
                }
            }
            if enter_opt.is_none() {
                for r in kept.iter().copied().chain(m..m + 2 * p) {
                    if r == exclude_cand || w.basis[..p].contains(&r) {
                        continue;
                    }
                    let viol = row_viol(r, w.x);
                    if viol > 0.0
                        && enter_opt
                            .is_none_or(|(pr, bv)| if use_bland { r < pr } else { viol > bv })
                    {
                        enter_opt = Some((r, viol));
                    }
                }
            }
        } else {
            for r in (0..m).chain(m..m + 2 * p) {
                if r == exclude_cand
                    || (r < m && state[r] == RowState::Redundant)
                    || w.basis[..p].contains(&r)
                {
                    continue;
                }
                let viol = row_viol(r, w.x);
                if viol > 0.0
                    && enter_opt.is_none_or(|(pr, bv)| if use_bland { r < pr } else { viol > bv })
                {
                    enter_opt = Some((r, viol));
                }
            }
        }

        let Some((enter, _)) = enter_opt else {
            if piv_since > 0 && (piv_since >= 6 || !basis_residuals_ok_f64(ctx, w.basis, w.x)) {
                if !refact_and_yb(w, true) {
                    return false;
                }
                piv_since = 0;
                let any_viol = if let Some((kept, _)) = kept_mode {
                    kept.iter().copied().chain(m..m + 2 * p).any(|r| {
                        r != exclude_cand && !w.basis[..p].contains(&r) && {
                            let (ax, br, ax_abs) = row_dot_x_f64(
                                r,
                                m,
                                p,
                                ctx.a_flat,
                                ctx.slacks_64,
                                ctx.box_pos,
                                ctx.box_neg,
                                w.x,
                            );
                            ax - br > 2e-11 + 2e-13 * (br.abs() + ax_abs)
                        }
                    })
                } else {
                    (0..m).chain(m..m + 2 * p).any(|r| {
                        r != exclude_cand
                            && (r >= m || state[r] != RowState::Redundant)
                            && !w.basis[..p].contains(&r)
                            && {
                                let (ax, br, ax_abs) = row_dot_x_f64(
                                    r,
                                    m,
                                    p,
                                    ctx.a_flat,
                                    ctx.slacks_64,
                                    ctx.box_pos,
                                    ctx.box_neg,
                                    w.x,
                                );
                                ax - br > 2e-11 + 2e-13 * (br.abs() + ax_abs)
                            }
                    })
                };
                if any_viol {
                    continue;
                }
            }
            return true;
        };

        let u_max = matvec_binv_row_f64(ctx, w.b_inv_t, enter, w.u);
        let piv_floor = (1e-11 * u_max).max(1e-13);
        let mut leave_opt = None;
        let mut min_r = f64::INFINITY;
        let mut best_u = 0.0f64;
        for k in 0..p {
            if w.u[k] > piv_floor {
                let b_lt = leave_opt.is_none_or(|pr| {
                    if use_bland {
                        w.basis[k] < w.basis[pr]
                    } else {
                        w.u[k] > best_u
                    }
                });
                update_min_ratio_f64(
                    &mut leave_opt,
                    &mut min_r,
                    &mut best_u,
                    k,
                    w.y[k].max(0.0) / w.u[k],
                    w.u[k],
                    1e-12,
                    b_lt,
                );
            }
        }
        let Some(leave) = leave_opt else {
            return false;
        };
        let old_r = w.basis[leave];
        let step = (w.y[leave] / w.u[leave]).max(0.0);
        let small_piv = w.u[leave].abs() < 1e-5 * u_max;
        for k in 0..p {
            if k != leave {
                w.y[k] = fmadd(-w.u[k], step, w.y[k]).max(0.0);
            }
        }
        w.y[leave] = step;

        if !pivot_sm_f64::<false>(ctx, w, leave, enter) {
            w.basis[leave] = enter;
            if !refact_and_yb(w, false) {
                w.basis[leave] = old_r;
                return false;
            }
            piv_since = 0;
        } else {
            piv_since += 1;
            if piv_since >= 24 || small_piv {
                if !refact_and_yb(w, false) {
                    return false;
                }
                piv_since = 0;
            }
        }
    }
    false
}

/// Primal-Simplex maximization of `a_cand^T x` either over `kept` + `outer_box`
/// (`kept_only = Some(kept)`) or over all non-redundant rows `r != cand` (`kept_only = None`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn maximize_cand_rows_f64(
    ctx: &MinrepCtx64<'_>,
    cand: usize,
    state: &[RowState],
    kept_only: Option<&[usize]>,
    deadline: Option<Instant>,
    timed_out: &mut bool,
    w: &mut SimplexWork64<'_>,
) -> bool {
    let m = ctx.m;
    let p = ctx.p;
    let a_c = &ctx.a_flat[cand * p..(cand + 1) * p];
    let mut piv_s = 0usize;
    let mut stall_m = 0usize;
    let mut best_m = neumaier_dot(a_c, &w.x[..p]);
    let max_iters = if kept_only.is_some() {
        8 * p + 32
    } else {
        12 * p + 48
    };
    init_y_nrm2_f64(ctx, w.b_inv_t, a_c, w.y, w.nrm2);

    for iter in 0..max_iters {
        if (iter & 31) == 31 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            *timed_out = true;
            return false;
        }
        let use_bland = stall_m >= 12;
        let mut lv_opt = None;
        let mut best_se = 0.0f64;
        for k in 0..p {
            let yk = w.y[k];
            if !yk.is_finite() {
                return false;
            }
            if yk < -1e-11 {
                if use_bland {
                    if lv_opt.is_none_or(|pr| w.basis[k] < w.basis[pr]) {
                        lv_opt = Some(k);
                    }
                } else {
                    let se = (yk * yk) / w.nrm2[k].max(1e-30);
                    if lv_opt.is_none() || se > best_se {
                        best_se = se;
                        lv_opt = Some(k);
                    }
                }
            }
        }

        let Some(leave) = lv_opt else {
            if piv_s > 0 {
                if piv_s >= 6 || !basis_residuals_ok_f64(ctx, w.basis, w.x) {
                    if !refactorize_f64_ctx(
                        ctx, w.basis, w.lu, w.perm, w.rhs_tmp, w.sol_tmp, w.b_inv_t, w.x,
                    ) {
                        return false;
                    }
                    piv_s = 0;
                    init_y_nrm2_f64(ctx, w.b_inv_t, a_c, w.y, w.nrm2);
                } else {
                    matvec_binv_vec_f64(ctx, w.b_inv_t, a_c, w.y);
                }
                let mut still_neg = false;
                for k in 0..p {
                    if !w.y[k].is_finite() {
                        return false;
                    }
                    if w.y[k] < -1e-11 {
                        still_neg = true;
                    }
                }
                if still_neg {
                    continue;
                }
            }
            for v in w.y.iter_mut().take(p) {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            return true;
        };

        let l_off = leave * p;
        let mut d_inf = 0.0f64;
        for j in 0..p {
            w.d[j] = -w.b_inv_t[l_off + j];
            d_inf = d_inf.max(w.d[j].abs());
        }
        let dir_floor = (1e-11 * d_inf).max(1e-13);
        let mut ent_opt = None;
        let mut min_t = f64::INFINITY;
        let mut best_ad = 0.0f64;

        let consider_row = |r: usize,
                            ent_opt: &mut Option<usize>,
                            min_t: &mut f64,
                            best_ad: &mut f64,
                            basis: &[usize],
                            d_vec: &[f64],
                            x_vec: &[f64]| {
            if r == cand || basis[..p].contains(&r) {
                return;
            }
            let (ad, ax, br) = if r < m {
                let row = &ctx.a_flat[r * p..(r + 1) * p];
                let mut sd = 0.0f64;
                let mut sx = 0.0f64;
                for j in 0..p {
                    sd = fmadd(row[j], d_vec[j], sd);
                    sx = fmadd(row[j], x_vec[j], sx);
                }
                (sd, sx, ctx.slacks_64[r])
            } else {
                let dim = (r - m) / 2;
                let sgn = if (r - m).is_multiple_of(2) { 1.0 } else { -1.0 };
                (sgn * d_vec[dim], sgn * x_vec[dim], row_rhs_f64(ctx, r))
            };
            if ad <= dir_floor {
                return;
            }
            let b_lt = ent_opt.is_none_or(|pr| if use_bland { r < pr } else { ad > *best_ad });
            update_min_ratio_f64(
                ent_opt,
                min_t,
                best_ad,
                r,
                (br - ax).max(0.0) / ad,
                ad,
                1e-11,
                b_lt,
            );
        };

        if let Some(kept) = kept_only {
            for r in kept.iter().copied().chain(m..m + 2 * p) {
                consider_row(r, &mut ent_opt, &mut min_t, &mut best_ad, w.basis, w.d, w.x);
            }
        } else {
            for r in (0..m).chain(m..m + 2 * p) {
                if r >= m || state[r] != RowState::Redundant {
                    consider_row(r, &mut ent_opt, &mut min_t, &mut best_ad, w.basis, w.d, w.x);
                }
            }
        }

        let Some(enter) = ent_opt else {
            return false;
        };
        let u_max = matvec_binv_row_f64(ctx, w.b_inv_t, enter, w.u);
        let leave_u = w.u[leave];
        if !pivot_sm_f64::<true>(ctx, w, leave, enter) {
            return false;
        }
        piv_s += 1;
        if piv_s >= p.clamp(16, 28) || leave_u.abs() < 1e-6 * u_max {
            if !refactorize_f64_ctx(
                ctx, w.basis, w.lu, w.perm, w.rhs_tmp, w.sol_tmp, w.b_inv_t, w.x,
            ) {
                return false;
            }
            init_y_nrm2_f64(ctx, w.b_inv_t, a_c, w.y, w.nrm2);
            piv_s = 0;
        } else {
            let y_lv = w.y[leave] / leave_u;
            if !y_lv.is_finite() {
                return false;
            }
            for k in 0..p {
                if k != leave {
                    w.y[k] = fmadd(-w.u[k], y_lv, w.y[k]);
                }
            }
            w.y[leave] = y_lv;
        }
        let cur_obj = neumaier_dot(a_c, &w.x[..p]);
        if cur_obj > best_m + 1e-11 * (1.0 + best_m.abs()) {
            best_m = cur_obj;
            stall_m = 0;
        } else {
            stall_m += 1;
        }
    }
    false
}

/// Cold `DualSimplexLp` fallback used strictly when `min_s_64 <= 1e-15` (uncentered degenerate input).
#[allow(clippy::too_many_arguments)]
fn resolve_row_lp_fallback_f64(
    ctx: &MinrepCtx64<'_>,
    target: usize,
    deadline: Option<Instant>,
    state: &mut [RowState],
    skip_mask: &mut [u8],
    kept: &mut Vec<usize>,
    has_witness: &mut [u8],
    fallback_lp64: &mut Option<Box<DualSimplexLp>>,
    lp64_a: &mut Vec<f64>,
    lp64_b: &mut Vec<f64>,
    lp64_row_map: &mut Vec<usize>,
    lp64_y: &mut Vec<f64>,
    c_neg: &mut [f64],
    lp_calls: &mut usize,
    timed_out: &mut bool,
) {
    let m = ctx.m;
    let p = ctx.p;
    *lp_calls += 1;
    let a_tgt = &ctx.a_flat[target * p..(target + 1) * p];
    for j in 0..p {
        c_neg[j] = -a_tgt[j];
    }
    lp64_a.clear();
    lp64_b.clear();
    lp64_row_map.clear();
    for (r, &st) in state[..m].iter().enumerate() {
        if r != target && st != RowState::Redundant {
            lp64_a.extend_from_slice(&ctx.a_flat[r * p..(r + 1) * p]);
            lp64_b.push(ctx.b_flat[r]);
            lp64_row_map.push(r);
        }
    }
    for j in 0..p {
        for (sgn, code) in [(1.0f64, m + 2 * j), (-1.0f64, m + 2 * j + 1)] {
            let s = lp64_a.len();
            lp64_a.resize(s + p, 0.0);
            lp64_a[s + j] = sgn;
            lp64_b.push(ctx.outer_box_bound);
            lp64_row_map.push(code);
        }
    }
    let lp = fallback_lp64.get_or_insert_with(|| Box::new(DualSimplexLp::empty()));
    lp.reset_in_place(p, &c_neg[..p], lp64_a, lp64_b);
    lp.set_deadline(deadline);
    let cert = lp.solve();
    if cert.status != LpStatus::Optimal || cert.x.len() != p {
        if cert.status == LpStatus::IterationLimit
            && deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            *timed_out = true;
        }
        state[target] = RowState::Kept;
        has_witness[target] = 0;
        kept.push(target);
        return;
    }
    let v = neumaier_dot(a_tgt, &cert.x) - ctx.b_flat[target];
    if v <= 0.0 {
        lp64_y.clear();
        let mut supp_rows = Vec::new();
        for (ri, &yi) in cert.y.iter().enumerate() {
            if yi > 0.0 && ri < lp64_row_map.len() {
                supp_rows.push(lp64_row_map[ri]);
                lp64_y.push(yi);
            }
        }
        if certify_dual_ub_basis(
            &supp_rows,
            ctx.a_flat,
            ctx.b_flat,
            ctx.row_err_flat,
            m,
            p,
            None,
            ctx.outer_box_bound,
            target,
            lp64_y,
        )
        .is_some_and(|ub| ub <= 0.0)
        {
            state[target] = RowState::Redundant;
            skip_mask[target] = 1;
            return;
        }
    }
    state[target] = RowState::Kept;
    has_witness[target] = 0;
    kept.push(target);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn certify_red_or_refact_f64(
    ctx: &MinrepCtx64<'_>,
    cand: usize,
    a_c: &[f64],
    work: &mut SimplexWork64<'_>,
) -> bool {
    if certify_dual_ub_basis(
        work.basis,
        ctx.a_flat,
        ctx.b_flat,
        ctx.row_err_flat,
        ctx.m,
        ctx.p,
        None,
        ctx.outer_box_bound,
        cand,
        &work.y[..ctx.p],
    )
    .is_some_and(|ub| ub <= 0.0)
    {
        return true;
    }
    if !refactorize_f64_ctx(
        ctx,
        work.basis,
        work.lu,
        work.perm,
        work.rhs_tmp,
        work.sol_tmp,
        work.b_inv_t,
        work.x,
    ) {
        return false;
    }
    let p = ctx.p;
    matvec_binv_vec_f64(ctx, work.b_inv_t, a_c, work.y);
    for k in 0..p {
        let s = work.y[k];
        if !s.is_finite() || s < -1e-9 {
            return false;
        }
        work.y[k] = s.max(0.0);
    }
    certify_dual_ub_basis(
        work.basis,
        ctx.a_flat,
        ctx.b_flat,
        ctx.row_err_flat,
        ctx.m,
        p,
        None,
        ctx.outer_box_bound,
        cand,
        &work.y[..p],
    )
    .is_some_and(|ub| ub <= 0.0)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resolve_small_tail_f64(
    ctx: &MinrepCtx64<'_>,
    state: &mut [RowState],
    skip_mask: &mut [u8],
    kept: &mut Vec<usize>,
    active_rows: &mut Vec<usize>,
    witness_flat: &mut [f64],
    has_witness: &mut [u8],
    hs64: &mut HalfspaceSoA<f64>,
    inv_s64: &mut [f64],
    hs64_ready: bool,
    inv_s64_ready: bool,
    row_buf: &mut [f64],
    work: &mut SimplexWork64<'_>,
    vtx_valid: &mut bool,
    mut n_unknown: usize,
    deadline: Option<Instant>,
    lp_calls: &mut usize,
    timed_out: &mut bool,
) {
    let m = ctx.m;
    let p = ctx.p;
    let mut unknowns = [0usize; 8];
    let mut n_unk_list = 0usize;
    for (r, &st) in state[..m].iter().enumerate() {
        if st == RowState::Unknown && n_unk_list < 8 {
            unknowns[n_unk_list] = r;
            n_unk_list += 1;
        }
    }
    for i in 1..n_unk_list {
        let key = unknowns[i];
        let sk = ctx.slacks_64[key];
        let mut j = i;
        while j > 0 && ctx.slacks_64[unknowns[j - 1]] > sk {
            unknowns[j] = unknowns[j - 1];
            j -= 1;
        }
        unknowns[j] = key;
    }
    active_rows.clear();
    active_rows.extend_from_slice(kept);
    for &u in &unknowns[..n_unk_list] {
        active_rows.push(u);
    }
    let mut last_kept_viol: Option<usize> = None;
    for ui in 0..n_unk_list {
        if n_unknown == 0 {
            break;
        }
        let cand = unknowns[ui];
        if state[cand] != RowState::Unknown {
            continue;
        }
        if *timed_out || deadline.is_some_and(|dl| Instant::now() >= dl) {
            *timed_out = true;
            for &r in &unknowns[ui..n_unk_list] {
                if state[r] == RowState::Unknown {
                    state[r] = RowState::Kept;
                    has_witness[r] = 0;
                    kept.push(r);
                }
            }
            return;
        }
        let a_c = &ctx.a_flat[cand * p..(cand + 1) * p];
        let s_c = ctx.slacks_64[cand];
        *lp_calls += 1;

        if *vtx_valid
            && work.basis[..p]
                .iter()
                .any(|&r| r < m && state[r] == RowState::Redundant)
        {
            *vtx_valid = false;
        }
        let mut ready = false;
        if *vtx_valid {
            ready = repair_rows_f64(
                ctx,
                state,
                Some((active_rows.as_slice(), last_kept_viol)),
                cand,
                false,
                8 * p + 32,
                deadline,
                timed_out,
                work,
            );
            if ready {
                if let Some(k_cand) = work.basis[..p].iter().position(|&r| r == cand) {
                    ready = kick_cand_from_basis_f64(ctx, active_rows, cand, k_cand, work);
                }
            }
        }
        if !ready {
            init_corner_f64(ctx, a_c, work);
            ready = repair_rows_f64(
                ctx,
                state,
                Some((active_rows.as_slice(), None)),
                cand,
                true,
                12 * p + 48,
                deadline,
                timed_out,
                work,
            );
        }
        let solve_ok = ready
            && maximize_cand_rows_f64(
                ctx,
                cand,
                state,
                Some(active_rows.as_slice()),
                deadline,
                timed_out,
                work,
            );
        *vtx_valid = solve_ok;
        last_kept_viol = None;

        if !solve_ok {
            state[cand] = RowState::Kept;
            has_witness[cand] = 0;
            kept.push(cand);
            n_unknown -= 1;
            continue;
        }

        for j in 0..p {
            row_buf[j] = ctx.cur_theta[j] + work.x[j];
        }
        let viol = neumaier_dot(a_c, &row_buf[..p]) - ctx.b_flat[cand];
        if viol <= 0.0 {
            if certify_red_or_refact_f64(ctx, cand, a_c, work) {
                state[cand] = RowState::Redundant;
                skip_mask[cand] = 1;
                if hs64_ready && cand < hs64.active_mask.len() {
                    hs64.active_mask[cand] = 0;
                }
                if inv_s64_ready && cand < inv_s64.len() {
                    inv_s64[cand] = 0.0;
                }
                if let Some(pos) = active_rows.iter().position(|&r| r == cand) {
                    active_rows.swap_remove(pos);
                }
                n_unknown -= 1;
                for &r in &unknowns[ui + 1..n_unk_list] {
                    if state[r] != RowState::Unknown || work.basis[..p].contains(&r) {
                        continue;
                    }
                    if try_certify_row_redundant_from_basis(ctx, r, ctx.outer_box_bound, work) {
                        state[r] = RowState::Redundant;
                        skip_mask[r] = 1;
                        if hs64_ready && r < hs64.active_mask.len() {
                            hs64.active_mask[r] = 0;
                        }
                        if inv_s64_ready && r < inv_s64.len() {
                            inv_s64[r] = 0.0;
                        }
                        if let Some(pos) = active_rows.iter().position(|&x| x == r) {
                            active_rows.swap_remove(pos);
                        }
                        n_unknown -= 1;
                    }
                }
            } else {
                state[cand] = RowState::Kept;
                has_witness[cand] = 0;
                kept.push(cand);
                n_unknown -= 1;
            }
        } else {
            let alpha = (0.5 * viol) / (viol + s_c.max(1e-15));
            for j in 0..p {
                work.d[j] = (1.0 - alpha) * row_buf[j] + alpha * ctx.cur_theta[j];
            }
            state[cand] = RowState::Kept;
            kept.push(cand);
            n_unknown -= 1;
            if verify_strict_witness_active(
                active_rows,
                ctx.a_flat,
                ctx.b_flat,
                p,
                cand,
                &work.d[..p],
            ) {
                witness_flat[cand * p..(cand + 1) * p].copy_from_slice(&work.d[..p]);
                has_witness[cand] = 1;
            } else {
                has_witness[cand] = 0;
            }
            last_kept_viol = Some(cand);
        }
    }
}

pub(crate) struct ClarksonVertexF64;

#[inline]
fn populate_hs64_fields(
    hs64: &mut HalfspaceSoA<f64>,
    a_flat: &[f64],
    slacks_64: &[f64],
    state: &[RowState],
    m: usize,
    p: usize,
) {
    let q_pad = align_up(m, LANE_ALIGN);
    hs64.prepare_warm(m, p);
    hs64.q = m;
    hs64.q_pad = q_pad;
    hs64.p = p;
    let mut i = 0usize;
    while i + 4 <= m {
        let r0 = &a_flat[i * p..(i + 1) * p];
        let r1 = &a_flat[(i + 1) * p..(i + 2) * p];
        let r2 = &a_flat[(i + 2) * p..(i + 3) * p];
        let r3 = &a_flat[(i + 3) * p..(i + 4) * p];
        for j in 0..p {
            let dst = &mut hs64.a_cols[j * q_pad + i..j * q_pad + i + 4];
            dst[0] = r0[j];
            dst[1] = r1[j];
            dst[2] = r2[j];
            dst[3] = r3[j];
        }
        for l in 0..4 {
            let idx = i + l;
            let s = slacks_64[idx];
            hs64.b[idx] = if s.is_finite() { s } else { 0.0 };
            hs64.norm_inv[idx] = 1.0;
            hs64.src_idx[idx] = idx as u32;
            hs64.active_mask[idx] = u8::from(state[idx] != RowState::Redundant);
        }
        i += 4;
    }
    while i < m {
        let row = &a_flat[i * p..(i + 1) * p];
        for j in 0..p {
            hs64.a_cols[j * q_pad + i] = row[j];
        }
        let s = slacks_64[i];
        hs64.b[i] = if s.is_finite() { s } else { 0.0 };
        hs64.norm_inv[i] = 1.0;
        hs64.src_idx[i] = i as u32;
        hs64.active_mask[i] = u8::from(state[i] != RowState::Redundant);
        i += 1;
    }
    hs64.seal_tail();
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cone_sweep_f64(
    hs64_ready: bool,
    inv_s64_ready: bool,
    ctx: &MinrepCtx64<'_>,
    hs64: &mut HalfspaceSoA<f64>,
    inv_s64: &mut [f64],
    start_r: usize,
    outer_box_bound: f64,
    work: &mut SimplexWork64<'_>,
    state: &mut [RowState],
    skip_mask: &mut [u8],
) -> usize {
    let act_m: &mut [u8] = if hs64_ready {
        &mut hs64.active_mask
    } else {
        &mut []
    };
    let inv_s: &mut [f64] = if inv_s64_ready { inv_s64 } else { &mut [] };
    ClarksonVertexF64::cone_sweep_kept_f64(
        ctx,
        start_r,
        outer_box_bound,
        work,
        state,
        skip_mask,
        act_m,
        inv_s,
    )
}

#[inline(always)]
fn try_certify_row_redundant_from_basis(
    ctx: &MinrepCtx64<'_>,
    r: usize,
    outer_box_bound: f64,
    work: &mut SimplexWork64<'_>,
) -> bool {
    let p = ctx.p;
    let ar = &ctx.a_flat[r * p..(r + 1) * p];
    let sr = ctx.slacks_64[r];
    let mut ax = 0.0f64;
    for j in 0..p {
        ax = fmadd(ar[j], work.x[j], ax);
    }
    if !ax.is_finite() || ax > sr + 1e-10 * (1.0 + sr.abs()) {
        return false;
    }
    for k in 0..p {
        let off = k * p;
        let mut yk = 0.0f64;
        for j in 0..p {
            yk = fmadd(work.b_inv_t[off + j], ar[j], yk);
        }
        if !yk.is_finite() || yk < -1e-9 {
            return false;
        }
        work.u[k] = yk.max(0.0);
    }
    certify_dual_ub_basis(
        work.basis,
        ctx.a_flat,
        ctx.b_flat,
        ctx.row_err_flat,
        ctx.m,
        p,
        None,
        outer_box_bound,
        r,
        &work.u[..p],
    )
    .is_some_and(|ub| ub <= 0.0)
}

impl ClarksonVertexF64 {
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn cone_sweep_kept_f64(
        ctx: &MinrepCtx64<'_>,
        start_r: usize,
        outer_box_bound: f64,
        work: &mut SimplexWork64<'_>,
        state: &mut [RowState],
        skip_mask: &mut [u8],
        active_mask: &mut [u8],
        inv_s64: &mut [f64],
    ) -> usize {
        let (m, p) = (ctx.m, ctx.p);
        let mut killed = 0usize;
        for r in start_r..m {
            if state[r] != RowState::Unknown || work.basis[..p].contains(&r) {
                continue;
            }
            if try_certify_row_redundant_from_basis(ctx, r, outer_box_bound, work) {
                state[r] = RowState::Redundant;
                skip_mask[r] = 1;
                if r < active_mask.len() {
                    active_mask[r] = 0;
                }
                if r < inv_s64.len() {
                    inv_s64[r] = 0.0;
                }
                killed += 1;
            }
        }
        killed
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_rows_ws(
        ws: &mut MinrepWorkspace,
        m: usize,
        p: usize,
        min_s_64: f64,
        outer_box_bound: f64,
        r_c: f64,
        warm_basis: Option<&[usize]>,
        mut hs64_ready: bool,
        mut inv_s64_ready: bool,
        deadline: Option<Instant>,
        lp_calls: &mut usize,
    ) {
        let centered = min_s_64 > 1e-15 && min_s_64.is_finite();
        let r_eff = r_c.max(1e-13);
        let pp = p * p;
        ws.f64_idx_buf.resize(2 * p, 0);
        ws.f64_mat_buf.resize(2 * pp + 11 * p, 0.0);

        let MinrepWorkspace {
            ref a_flat,
            ref b_flat,
            ref row_err_flat,
            ref cur_theta,
            ref slacks_64,
            ref mut hs64,
            ref mut inv_s64,
            ref mut state,
            ref mut skip_mask,
            ref mut kept,
            ref order,
            ref mut witness_flat,
            ref mut has_witness,
            ref mut f64_idx_buf,
            ref mut f64_mat_buf,
            ref mut fallback_lp64,
            ref mut lp64_a,
            ref mut lp64_b,
            ref mut lp64_row_map,
            ref mut lp64_y,
            ref mut timed_out,
            ..
        } = *ws;

        let (vtx_basis, perm) = f64_idx_buf[..2 * p].split_at_mut(p);
        let (vtx_b_inv_t, m_rest) = f64_mat_buf[..2 * pp + 11 * p].split_at_mut(pp);
        let (lu, vecs) = m_rest.split_at_mut(pp);
        let (vtx_x, v1) = vecs.split_at_mut(p);
        let (rhs_tmp, v2) = v1.split_at_mut(p);
        let (sol_tmp, v3) = v2.split_at_mut(p);
        let (u_buf, v4) = v3.split_at_mut(p);
        let (y_buf, v5) = v4.split_at_mut(p);
        let (nrm2_buf, v6) = v5.split_at_mut(p);
        let (d_buf, v7) = v6.split_at_mut(p);
        let (c0_buf, v8) = v7.split_at_mut(p);
        let (row_buf, boxes) = v8.split_at_mut(p);
        let (box_pos, box_neg) = boxes.split_at_mut(p);

        for j in 0..p {
            box_pos[j] = (outer_box_bound - cur_theta[j]).max(1e-15);
            box_neg[j] = (outer_box_bound + cur_theta[j]).max(1e-15);
        }
        #[cfg(target_arch = "x86_64")]
        let has_avx2_fma = CpuTier::active() >= CpuTier::Avx2Fma;
        let ctx = MinrepCtx64 {
            a_flat,
            b_flat,
            row_err_flat,
            cur_theta,
            slacks_64,
            box_pos,
            box_neg,
            m,
            p,
            outer_box_bound,
            #[cfg(target_arch = "x86_64")]
            use_avx2: has_avx2_fma,
        };

        if !centered {
            for cand in 0..m {
                if state[cand] != RowState::Unknown {
                    continue;
                }
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    *timed_out = true;
                    for r in cand..m {
                        if state[r] == RowState::Unknown {
                            state[r] = RowState::Kept;
                            has_witness[r] = 0;
                            kept.push(r);
                        }
                    }
                    return;
                }
                resolve_row_lp_fallback_f64(
                    &ctx,
                    cand,
                    deadline,
                    state,
                    skip_mask,
                    kept,
                    has_witness,
                    fallback_lp64,
                    lp64_a,
                    lp64_b,
                    lp64_row_map,
                    lp64_y,
                    c0_buf,
                    lp_calls,
                    timed_out,
                );
            }
            return;
        }

        let mut work = SimplexWork64 {
            basis: vtx_basis,
            b_inv_t: vtx_b_inv_t,
            x: vtx_x,
            y: y_buf,
            nrm2: nrm2_buf,
            d: d_buf,
            u: u_buf,
            c0: c0_buf,
            lu,
            perm,
            rhs_tmp,
            sol_tmp,
        };

        let mut vtx_valid = warm_basis.is_some_and(|wb| {
            wb.len() == p && {
                work.basis.copy_from_slice(wb);
                refactorize_f64_ctx(
                    &ctx,
                    work.basis,
                    work.lu,
                    work.perm,
                    work.rhs_tmp,
                    work.sol_tmp,
                    work.b_inv_t,
                    work.x,
                )
            }
        });
        if !vtx_valid {
            work.b_inv_t.fill(0.0);
            for j in 0..p {
                work.basis[j] = m + 2 * j;
                work.b_inv_t[j * p + j] = 1.0;
                work.x[j] = ctx.box_pos[j];
            }
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2_f64 = (2..=32).contains(&p) && has_avx2_fma;
        let q_pad_chk = align_up(m, LANE_ALIGN);
        if hs64_ready
            && (hs64.q != m
                || hs64.p != p
                || hs64.q_pad != q_pad_chk
                || hs64.a_cols.len() < p * q_pad_chk
                || hs64.b.len() < q_pad_chk
                || hs64.active_mask.len() < q_pad_chk)
        {
            hs64_ready = false;
        }
        if inv_s64_ready && (!hs64_ready || inv_s64.len() < q_pad_chk) {
            inv_s64_ready = false;
        }

        let mut n_unknown = state[..m]
            .iter()
            .filter(|&&s| s == RowState::Unknown)
            .count();

        if n_unknown > 8 {
            vtx_valid = repair_rows_f64(
                &ctx,
                &[],
                Some((kept, None)),
                usize::MAX,
                false,
                8 * p + 32,
                deadline,
                timed_out,
                &mut work,
            );

            let mut zero_origin = [0.0f64; 64];
            let mut zero_heap = Vec::new();
            let origin_ref: &[f64] = if p <= 64 {
                &zero_origin[..p]
            } else {
                zero_heap.resize(p, 0.0);
                let _ = &mut zero_origin;
                &zero_heap
            };

            let mut ord_cursor = 0usize;
            let mut scan_cursor = 0usize;
            while n_unknown > 8 {
                if *timed_out || deadline.is_some_and(|dl| Instant::now() >= dl) {
                    *timed_out = true;
                    for r in 0..m {
                        if state[r] == RowState::Unknown {
                            state[r] = RowState::Kept;
                            has_witness[r] = 0;
                            kept.push(r);
                        }
                    }
                    return;
                }
                let mut cand = usize::MAX;
                while ord_cursor < order.len() {
                    let r = order[ord_cursor];
                    ord_cursor += 1;
                    if r < m && state[r] == RowState::Unknown {
                        cand = r;
                        break;
                    }
                }
                if cand == usize::MAX {
                    while scan_cursor < m && state[scan_cursor] != RowState::Unknown {
                        scan_cursor += 1;
                    }
                    if scan_cursor >= m {
                        break;
                    }
                    cand = scan_cursor;
                }
                let a_c = &ctx.a_flat[cand * p..(cand + 1) * p];
                let s_c = ctx.slacks_64[cand];

                let mut resolved = false;
                if vtx_valid && !work.basis[..p].contains(&cand) {
                    for _cut in 0..16 {
                        *lp_calls += 1;
                        if !maximize_cand_rows_f64(
                            &ctx,
                            cand,
                            &[],
                            Some(kept),
                            deadline,
                            timed_out,
                            &mut work,
                        ) {
                            vtx_valid = false;
                            break;
                        }
                        for j in 0..p {
                            row_buf[j] = ctx.cur_theta[j] + work.x[j];
                        }
                        let viol = neumaier_dot(a_c, &row_buf[..p]) - ctx.b_flat[cand];
                        if viol <= 0.0 {
                            if certify_red_or_refact_f64(&ctx, cand, a_c, &mut work) {
                                state[cand] = RowState::Redundant;
                                skip_mask[cand] = 1;
                                if hs64_ready && cand < hs64.active_mask.len() {
                                    hs64.active_mask[cand] = 0;
                                }
                                if inv_s64_ready && cand < inv_s64.len() {
                                    inv_s64[cand] = 0.0;
                                }
                                n_unknown -= 1;
                                resolved = true;
                                if n_unknown > 0 {
                                    n_unknown -= cone_sweep_f64(
                                        hs64_ready,
                                        inv_s64_ready,
                                        &ctx,
                                        hs64,
                                        inv_s64.as_mut_slice(),
                                        0,
                                        outer_box_bound,
                                        &mut work,
                                        state,
                                        skip_mask,
                                    );
                                }
                            }
                            break;
                        }
                        let alpha = (0.5 * viol) / (viol + s_c.max(1e-15));
                        for j in 0..p {
                            work.d[j] = (1.0 - alpha) * row_buf[j] + alpha * ctx.cur_theta[j];
                        }
                        if verify_strict_witness_ws(
                            ctx.a_flat,
                            ctx.b_flat,
                            state,
                            m,
                            p,
                            cand,
                            &work.d[..p],
                        ) {
                            state[cand] = RowState::Kept;
                            kept.push(cand);
                            witness_flat[cand * p..(cand + 1) * p].copy_from_slice(&work.d[..p]);
                            has_witness[cand] = 1;
                            n_unknown -= 1;
                            if n_unknown > 8 {
                                vtx_valid = repair_rows_f64(
                                    &ctx,
                                    &[],
                                    Some((kept, Some(cand))),
                                    usize::MAX,
                                    false,
                                    8 * p + 32,
                                    deadline,
                                    timed_out,
                                    &mut work,
                                );
                            }
                            resolved = true;
                            break;
                        }
                        let mut nrm2 = 0.0f64;
                        for j in 0..p {
                            nrm2 = fmadd(work.x[j], work.x[j], nrm2);
                        }
                        let nrm = nrm2.sqrt();
                        let mut added = None;
                        if nrm.is_finite() && nrm > 1e-15 {
                            let inv_n = 1.0 / nrm;
                            for j in 0..p {
                                work.d[j] = work.x[j] * inv_n;
                            }
                            #[cfg(target_arch = "x86_64")]
                            let (hit_opt, t_second) = if use_avx2_f64 {
                                if !inv_s64_ready {
                                    let q_pad = align_up(m, LANE_ALIGN);
                                    if inv_s64.len() < q_pad {
                                        inv_s64.resize(q_pad, 0.0);
                                    }
                                    if !hs64_ready {
                                        hs64.prepare_warm(m, p);
                                        hs64.q = m;
                                        hs64.q_pad = q_pad;
                                        hs64.p = p;
                                        unsafe {
                                            init_inv_s64_avx2::<0>(
                                                a_flat,
                                                slacks_64,
                                                state,
                                                hs64,
                                                &mut inv_s64[..q_pad],
                                                m,
                                                p,
                                                q_pad,
                                            );
                                        }
                                        hs64_ready = true;
                                    } else {
                                        debug_assert_eq!(hs64.q, m);
                                        debug_assert_eq!(hs64.p, p);
                                        debug_assert_eq!(hs64.q_pad, q_pad);
                                        unsafe {
                                            init_inv_s64_only_avx2(
                                                state,
                                                hs64,
                                                &mut inv_s64[..q_pad],
                                                m,
                                                q_pad,
                                            );
                                        }
                                    }
                                    inv_s64_ready = true;
                                }
                                let mut dir32 = [0.0f64; 32];
                                dir32[..p].copy_from_slice(&work.d[..p]);
                                let (h_opt, _, u2_hi) = unsafe {
                                    ray_shoot_soa_f64_avx2::<4, 32, 0>(
                                        hs64,
                                        inv_s64.as_slice(),
                                        &dir32,
                                        skip_mask,
                                        p,
                                    )
                                };
                                let t2 = if u2_hi > 0.0 && u2_hi.is_finite() {
                                    1.0 / u2_hi
                                } else {
                                    f64::INFINITY
                                };
                                (h_opt, t2)
                            } else {
                                if !hs64_ready {
                                    populate_hs64_fields(hs64, a_flat, slacks_64, state, m, p);
                                    hs64_ready = true;
                                }
                                let shoot = ray_shoot_f64(
                                    hs64,
                                    origin_ref,
                                    &work.d[..p],
                                    Some(skip_mask),
                                    1e-13,
                                );
                                (shoot.hit_idx, shoot.t_second)
                            };
                            #[cfg(not(target_arch = "x86_64"))]
                            let (hit_opt, t_second) = {
                                if !hs64_ready {
                                    populate_hs64_fields(hs64, a_flat, slacks_64, state, m, p);
                                    hs64_ready = true;
                                }
                                let shoot = ray_shoot_f64(
                                    hs64,
                                    origin_ref,
                                    &work.d[..p],
                                    Some(skip_mask),
                                    1e-13,
                                );
                                (shoot.hit_idx, shoot.t_second)
                            };
                            if let Some(h) = hit_opt {
                                let was_unk = h < m && state[h] == RowState::Unknown;
                                if accept_hit_with_f64_witness_flat(
                                    ctx.a_flat,
                                    ctx.b_flat,
                                    ctx.slacks_64,
                                    m,
                                    p,
                                    ctx.cur_theta,
                                    &work.d[..p],
                                    h,
                                    t_second,
                                    r_eff,
                                    state,
                                    kept,
                                    witness_flat,
                                    has_witness,
                                ) {
                                    if was_unk {
                                        n_unknown -= 1;
                                    }
                                    added = Some(h);
                                }
                            }
                        }
                        let Some(hit_r) = added else {
                            break;
                        };
                        if n_unknown > 8 || hit_r != cand {
                            vtx_valid = repair_rows_f64(
                                &ctx,
                                &[],
                                Some((kept, Some(hit_r))),
                                usize::MAX,
                                false,
                                8 * p + 32,
                                deadline,
                                timed_out,
                                &mut work,
                            );
                        }
                        if hit_r == cand {
                            resolved = true;
                            break;
                        }
                        if !vtx_valid || *timed_out {
                            break;
                        }
                    }
                }
                if *timed_out {
                    break;
                }
                if resolved || state[cand] != RowState::Unknown {
                    continue;
                }

                // Warm-start all-non-redundant `r != cand` repair from `work` when valid; fall back to `init_corner_f64`.
                *lp_calls += 1;
                let mut ready = false;
                if vtx_valid && !work.basis[..p].contains(&cand) {
                    ready = repair_rows_f64(
                        &ctx,
                        state,
                        None,
                        cand,
                        false,
                        8 * p + 32,
                        deadline,
                        timed_out,
                        &mut work,
                    );
                }
                if *timed_out {
                    break;
                }
                if !ready {
                    init_corner_f64(&ctx, a_c, &mut work);
                    ready = repair_rows_f64(
                        &ctx,
                        state,
                        None,
                        cand,
                        true,
                        12 * p + 48,
                        deadline,
                        timed_out,
                        &mut work,
                    );
                }
                if *timed_out {
                    break;
                }
                let solve_ok = ready
                    && maximize_cand_rows_f64(
                        &ctx, cand, state, None, deadline, timed_out, &mut work,
                    );
                if *timed_out {
                    break;
                }
                vtx_valid = solve_ok;

                if !solve_ok {
                    state[cand] = RowState::Kept;
                    has_witness[cand] = 0;
                    kept.push(cand);
                    n_unknown -= 1;
                    continue;
                }

                for j in 0..p {
                    row_buf[j] = ctx.cur_theta[j] + work.x[j];
                }
                let viol = neumaier_dot(a_c, &row_buf[..p]) - ctx.b_flat[cand];
                if viol <= 0.0 {
                    if certify_red_or_refact_f64(&ctx, cand, a_c, &mut work) {
                        state[cand] = RowState::Redundant;
                        skip_mask[cand] = 1;
                        if hs64_ready && cand < hs64.active_mask.len() {
                            hs64.active_mask[cand] = 0;
                        }
                        if inv_s64_ready && cand < inv_s64.len() {
                            inv_s64[cand] = 0.0;
                        }
                        n_unknown -= 1;
                        if n_unknown > 0 {
                            n_unknown -= cone_sweep_f64(
                                hs64_ready,
                                inv_s64_ready,
                                &ctx,
                                hs64,
                                inv_s64.as_mut_slice(),
                                0,
                                outer_box_bound,
                                &mut work,
                                state,
                                skip_mask,
                            );
                        }
                    } else {
                        state[cand] = RowState::Kept;
                        has_witness[cand] = 0;
                        kept.push(cand);
                        n_unknown -= 1;
                    }
                } else {
                    let alpha = (0.5 * viol) / (viol + s_c.max(1e-15));
                    for j in 0..p {
                        work.d[j] = (1.0 - alpha) * row_buf[j] + alpha * ctx.cur_theta[j];
                    }
                    state[cand] = RowState::Kept;
                    kept.push(cand);
                    n_unknown -= 1;
                    if verify_strict_witness_ws(
                        ctx.a_flat,
                        ctx.b_flat,
                        state,
                        m,
                        p,
                        cand,
                        &work.d[..p],
                    ) {
                        witness_flat[cand * p..(cand + 1) * p].copy_from_slice(&work.d[..p]);
                        has_witness[cand] = 1;
                    } else {
                        has_witness[cand] = 0;
                    }
                }
                if n_unknown > 8 && state[cand] == RowState::Kept && vtx_valid {
                    vtx_valid = repair_rows_f64(
                        &ctx,
                        &[],
                        Some((kept, Some(cand))),
                        usize::MAX,
                        false,
                        8 * p + 32,
                        deadline,
                        timed_out,
                        &mut work,
                    );
                }
            }
        }

        // Compact `active_rows = kept ∪ unknowns` fast path for `1..=8` remaining unknowns:
        // zero `populate_hs64_fields`, zero redundant-row scans, single warm LP per unknown.
        if n_unknown > 0 && n_unknown <= 8 {
            resolve_small_tail_f64(
                &ctx,
                state,
                skip_mask,
                kept,
                lp64_row_map,
                witness_flat,
                has_witness,
                hs64,
                inv_s64.as_mut_slice(),
                hs64_ready,
                inv_s64_ready,
                row_buf,
                &mut work,
                &mut vtx_valid,
                n_unknown,
                deadline,
                lp_calls,
                timed_out,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_minrep_clarkson_f64_ws(
    ws: &mut MinrepWorkspace,
    m: usize,
    p: usize,
    min_s_64: f64,
    outer_box_bound: f64,
    has_unit_box: bool,
    r_c: f64,
    deadline: Option<Instant>,
) {
    let mut lp_calls = 0usize;
    let r_eff = r_c.max(1e-13);
    let hint_prefix = ws.hint_entries.len().min(m);
    if min_s_64.is_finite() && m > hint_prefix {
        let rem = &mut ws.order[hint_prefix..m];
        let k_sel = if rem.len() <= 96 {
            rem.len()
        } else {
            (4 * p + 16).min(rem.len())
        };
        let sl = &ws.slacks_64;
        if rem.len() > k_sel {
            rem.select_nth_unstable_by(k_sel - 1, |&i, &j| sl[i].total_cmp(&sl[j]));
        }
        rem[..k_sel].sort_unstable_by(|&i, &j| sl[i].total_cmp(&sl[j]));
    }
    if min_s_64 > 0.0 && min_s_64.is_finite() {
        ws.row_tmp.resize(p, 0.0);
        let mut zero_origin = [0.0f64; 64];
        let mut zero_heap = Vec::new();
        let origin_ref: &[f64] = if p <= 64 {
            &zero_origin[..p]
        } else {
            zero_heap.resize(p, 0.0);
            let _ = &mut zero_origin;
            &zero_heap
        };

        let MinrepWorkspace {
            ref a_flat,
            ref b_flat,
            ref cur_theta,
            ref slacks_64,
            ref order,
            ref hs64,
            ref mut row_tmp,
            ref mut state,
            ref mut skip_mask,
            ref mut kept,
            ref mut witness_flat,
            ref mut has_witness,
            ..
        } = *ws;

        let mut miss = 0usize;
        for &cand_i in order.iter().take(m.min(2 * p)) {
            if state[cand_i] != RowState::Unknown {
                continue;
            }
            row_tmp[..p].copy_from_slice(&a_flat[cand_i * p..(cand_i + 1) * p]);
            let shoot = ray_shoot_f64(hs64, origin_ref, &row_tmp[..p], Some(skip_mask), 1e-13);
            if shoot.hit_idx.is_some_and(|h| {
                accept_hit_with_f64_witness_flat(
                    a_flat,
                    b_flat,
                    slacks_64,
                    m,
                    p,
                    cur_theta,
                    &row_tmp[..p],
                    h,
                    shoot.t_second,
                    r_eff,
                    state,
                    kept,
                    witness_flat,
                    has_witness,
                )
            }) {
                miss = 0;
            } else {
                miss += 1;
                if miss >= 4 {
                    break;
                }
            }
        }
        for j in 0..p {
            for sign in [1.0f64, -1.0f64] {
                row_tmp[..p].fill(0.0);
                row_tmp[j] = sign;
                let shoot = ray_shoot_f64(hs64, origin_ref, &row_tmp[..p], Some(skip_mask), 1e-13);
                if let Some(h) = shoot.hit_idx {
                    accept_hit_with_f64_witness_flat(
                        a_flat,
                        b_flat,
                        slacks_64,
                        m,
                        p,
                        cur_theta,
                        &row_tmp[..p],
                        h,
                        shoot.t_second,
                        r_eff,
                        state,
                        kept,
                        witness_flat,
                        has_witness,
                    );
                }
            }
        }
    }
    if has_unit_box
        && (2..=MAX_P_F32).contains(&p)
        && !ws.kept.is_empty()
        && ws.dom_box_side.len() >= m
        && m < u16::MAX as usize
    {
        let mut undec_dom_rows = [[u16::MAX; 2]; MAX_P_F32];
        let mut undec_dom_mask = 0u64;
        for r in 0..m {
            if ws.state[r] == RowState::Unknown {
                let side = ws.dom_box_side[r] as usize;
                if side < 2 * p {
                    undec_dom_mask |= 1u64 << side;
                    undec_dom_rows[side >> 1][side & 1] = r as u16;
                }
            }
        }
        if undec_dom_mask != 0 {
            let unit_cert_bnd = 1.0 + ws.max_box_err.max(0.0);
            let fbbt_killed = fbbt_dom_box_f64(
                &ws.a_flat,
                &ws.b_flat,
                &ws.row_err_flat,
                &ws.kept,
                &undec_dom_rows[..p],
                undec_dom_mask,
                unit_cert_bnd,
                m,
                p,
            );
            let mut km = fbbt_killed;
            while km != 0 {
                let side = km.trailing_zeros() as usize;
                km &= km - 1;
                let r = undec_dom_rows[side >> 1][side & 1] as usize;
                if r < m && ws.state[r] == RowState::Unknown {
                    ws.state[r] = RowState::Redundant;
                    ws.skip_mask[r] = 1;
                    if r < ws.hs64.active_mask.len() {
                        ws.hs64.active_mask[r] = 0;
                    }
                    if r < ws.inv_s64.len() {
                        ws.inv_s64[r] = 0.0;
                    }
                }
            }
        }
    }
    ClarksonVertexF64::resolve_rows_ws(
        ws,
        m,
        p,
        min_s_64,
        outer_box_bound,
        r_c,
        None,
        true,
        false,
        deadline,
        &mut lp_calls,
    );
    fill_batch_from_kept(ws, p, lp_calls);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
const fn eff_p_tile<const P_FIXED: usize>(p_dyn: usize) -> usize {
    if P_FIXED > 0 {
        P_FIXED
    } else {
        p_dyn
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct PdMasks4([[i64; 4]; 5]);

#[cfg(target_arch = "x86_64")]
static PD_MASK_4_TILE: PdMasks4 = PdMasks4([
    [0, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, -1, 0, 0],
    [-1, -1, -1, 0],
    [-1, -1, -1, -1],
]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
pub(crate) struct CachedBasisLu<const CAP: usize> {
    pub b_rows: core::mem::MaybeUninit<[[f64; CAP]; CAP]>,
    pub x_64: core::mem::MaybeUninit<[f64; CAP]>,
    pub valid: bool,
}

#[cfg(target_arch = "x86_64")]
impl<const CAP: usize> CachedBasisLu<CAP> {
    #[inline(always)]
    pub unsafe fn init_invalid_at(ptr: *mut Self) {
        core::ptr::addr_of_mut!((*ptr).valid).write(false);
    }

    #[inline(always)]
    pub unsafe fn x_64_copy(&self) -> [f64; CAP] {
        debug_assert!(self.valid);
        self.x_64.assume_init()
    }

    #[inline(always)]
    pub unsafe fn b_rows_ptr(&self) -> *const f64 {
        debug_assert!(self.valid);
        self.b_rows.as_ptr().cast::<f64>()
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct MatTile<const CAP: usize>([[f64; CAP]; CAP]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct VecTile<const CAP: usize>([f64; CAP]);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_pd_tile(v: core::arch::x86_64::__m256d) -> f64 {
    use core::arch::x86_64::*;
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd::<1>(v);
    let s = _mm_add_pd(lo, hi);
    _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fma64_tile(a: f64, b: f64, c: f64) -> f64 {
    use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pd_mask4_tile(nl: usize) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::*;
    _mm256_castsi256_pd(_mm256_load_si256(
        PD_MASK_4_TILE.0[nl].as_ptr() as *const __m256i
    ))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn transpose_4x4_pd_tile(
    r0: core::arch::x86_64::__m256d,
    r1: core::arch::x86_64::__m256d,
    r2: core::arch::x86_64::__m256d,
    r3: core::arch::x86_64::__m256d,
) -> (
    core::arch::x86_64::__m256d,
    core::arch::x86_64::__m256d,
    core::arch::x86_64::__m256d,
    core::arch::x86_64::__m256d,
) {
    use core::arch::x86_64::*;
    let t0 = _mm256_unpacklo_pd(r0, r1);
    let t1 = _mm256_unpackhi_pd(r0, r1);
    let t2 = _mm256_unpacklo_pd(r2, r3);
    let t3 = _mm256_unpackhi_pd(r2, r3);
    let c0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
    let c1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
    let c2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
    let c3 = _mm256_permute2f128_pd::<0x31>(t1, t3);
    (c0, c1, c2, c3)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_row_quad_pd_tile(
    a_ptr: *const f64,
    r: usize,
    p: usize,
    q4: usize,
) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::*;
    let col_off = 4 * q4;
    let nl = (p - col_off).min(4);
    let raw = _mm256_loadu_pd(a_ptr.add(r * p + col_off));
    if nl < 4 {
        _mm256_and_pd(raw, pd_mask4_tile(nl))
    } else {
        raw
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn solve_basis_lu_tile<const T: usize, const CAP: usize, const P_FIXED: usize>(
    ws: &MinrepWorkspace,
    basis_usz: &[usize; CAP],
    box_pos64: &[f64; CAP],
    box_neg64: &[f64; CAP],
    m: usize,
    p_dyn: usize,
    _outer_box_bound: f64,
    out: &mut CachedBasisLu<CAP>,
) -> bool {
    use core::arch::x86_64::*;
    out.valid = false;
    let p = eff_p_tile::<P_FIXED>(p_dyn);
    let nq = (p + 3) >> 2;
    debug_assert!(CAP == 8 * T && p >= 1 && p <= CAP && ws.a_flat.len() >= m * p + CAP);
    let a_ptr = ws.a_flat.as_ptr();

    let mut mm = MatTile([[0.0f64; CAP]; CAP]);
    let mut inv = MatTile([[0.0f64; CAP]; CAP]);
    let mut bbv = [0.0f64; CAP];
    for k in 0..p {
        let r = basis_usz[k];
        if r < m {
            for q4 in 0..nq {
                let v = load_row_quad_pd_tile(a_ptr, r, p, q4);
                _mm256_store_pd(mm.0[k].as_mut_ptr().add(4 * q4), v);
            }
            bbv[k] = *ws.slacks_64.get_unchecked(r);
        } else {
            let o = r - m;
            let dim = o >> 1;
            if (o & 1) == 0 {
                mm.0[k][dim] = 1.0;
                bbv[k] = box_pos64[dim];
            } else {
                mm.0[k][dim] = -1.0;
                bbv[k] = box_neg64[dim];
            }
        }
        inv.0[k][k] = 1.0;
    }

    for col in 0..p {
        let mut piv = col;
        let mut best = mm.0[col][col].abs();
        for r in (col + 1)..p {
            let v = mm.0[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best < 1e-13 {
            return false;
        }
        if piv != col {
            mm.0.swap(col, piv);
            inv.0.swap(col, piv);
        }
        let vg = _mm256_set1_pd(1.0 / mm.0[col][col]);
        let q_start = col >> 2;
        for q4 in q_start..nq {
            let off = 4 * q4;
            let v = _mm256_mul_pd(_mm256_load_pd(mm.0[col].as_ptr().add(off)), vg);
            _mm256_store_pd(mm.0[col].as_mut_ptr().add(off), v);
        }
        for q4 in 0..nq {
            let off = 4 * q4;
            let v = _mm256_mul_pd(_mm256_load_pd(inv.0[col].as_ptr().add(off)), vg);
            _mm256_store_pd(inv.0[col].as_mut_ptr().add(off), v);
        }

        for r in 0..p {
            if r == col {
                continue;
            }
            let h = mm.0[r][col];
            if !h.is_finite() {
                return false;
            }
            if h != 0.0 {
                let vnh = _mm256_set1_pd(-h);
                for q4 in q_start..nq {
                    let off = 4 * q4;
                    let mr = _mm256_fmadd_pd(
                        vnh,
                        _mm256_load_pd(mm.0[col].as_ptr().add(off)),
                        _mm256_load_pd(mm.0[r].as_ptr().add(off)),
                    );
                    _mm256_store_pd(mm.0[r].as_mut_ptr().add(off), mr);
                }
                for q4 in 0..nq {
                    let off = 4 * q4;
                    let ir = _mm256_fmadd_pd(
                        vnh,
                        _mm256_load_pd(inv.0[col].as_ptr().add(off)),
                        _mm256_load_pd(inv.0[r].as_ptr().add(off)),
                    );
                    _mm256_store_pd(inv.0[r].as_mut_ptr().add(off), ir);
                }
            }
        }
    }

    let v_zero = _mm256_setzero_pd();
    let out_b = out.b_rows.as_mut_ptr().cast::<f64>();
    for k in 0..p {
        for q4 in 0..nq {
            _mm256_store_pd(out_b.add(k * CAP + 4 * q4), v_zero);
        }
    }
    for qr in 0..nq {
        let r_base = 4 * qr;
        for qc in 0..nq {
            let c_base = 4 * qc;
            let r0 = _mm256_load_pd(inv.0[r_base].as_ptr().add(c_base));
            let r1 = if r_base + 1 < p {
                _mm256_load_pd(inv.0[r_base + 1].as_ptr().add(c_base))
            } else {
                v_zero
            };
            let r2 = if r_base + 2 < p {
                _mm256_load_pd(inv.0[r_base + 2].as_ptr().add(c_base))
            } else {
                v_zero
            };
            let r3 = if r_base + 3 < p {
                _mm256_load_pd(inv.0[r_base + 3].as_ptr().add(c_base))
            } else {
                v_zero
            };
            let (c0, c1, c2, c3) = transpose_4x4_pd_tile(r0, r1, r2, r3);
            let cols = [c0, c1, c2, c3];
            let nc = (p - c_base).min(4);
            for j in 0..nc {
                _mm256_store_pd(out_b.add((c_base + j) * CAP + r_base), cols[j]);
            }
        }
    }

    let out_x = out.x_64.write([0.0f64; CAP]);
    for q4 in 0..nq {
        let off = 4 * q4;
        let nl = (p - off).min(4);
        let mut xq = v_zero;
        for k in 0..p {
            let vb = _mm256_set1_pd(bbv[k]);
            xq = _mm256_fmadd_pd(_mm256_load_pd(out_b.add(k * CAP + off)), vb, xq);
        }
        let fin =
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_sub_pd(xq, xq), v_zero)) as u32;
        let need: u32 = (1u32 << nl) - 1;
        if (fin & need) != need {
            return false;
        }
        let out_q = if nl < 4 {
            _mm256_and_pd(xq, pd_mask4_tile(nl))
        } else {
            xq
        };
        _mm256_store_pd(out_x.as_mut_ptr().add(off), out_q);
    }
    out.valid = true;
    true
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn certify_from_b_inv_tile<const T: usize, const CAP: usize, const P_FIXED: usize>(
    ws: &MinrepWorkspace,
    basis_usz: &[usize; CAP],
    b_inv_rows: *const f64,
    virt_bnd: &[[f64; 2]; CAP],
    cert_lb: &[f64; CAP],
    cert_ub: &[f64; CAP],
    m: usize,
    p_dyn: usize,
    cert_bnd: f64,
    cand: usize,
    strict_lt: bool,
) -> bool {
    use core::arch::x86_64::*;
    let p = eff_p_tile::<P_FIXED>(p_dyn);
    let nq = (p + 3) >> 2;
    debug_assert!(CAP == 8 * T && p >= 1 && p <= CAP && ws.a_flat.len() >= m * p + CAP);
    debug_assert!(cert_bnd.is_finite());
    let a_ptr = ws.a_flat.as_ptr();
    let sg = _mm256_set1_pd(-0.0);
    let v_zero = _mm256_setzero_pd();

    let mut ac = VecTile([0.0f64; CAP]);
    let mut e = VecTile([0.0f64; CAP]);
    let mut g = VecTile([0.0f64; CAP]);
    for q4 in 0..nq {
        let off = 4 * q4;
        let v = load_row_quad_pd_tile(a_ptr, cand, p, q4);
        _mm256_store_pd(ac.0.as_mut_ptr().add(off), v);
        _mm256_store_pd(e.0.as_mut_ptr().add(off), v);
        _mm256_store_pd(g.0.as_mut_ptr().add(off), _mm256_andnot_pd(sg, v));
    }

    let mut y_ex = [0.0f64; CAP];
    for k in 0..p {
        let mut acc = v_zero;
        for q4 in 0..nq {
            let off = 4 * q4;
            acc = _mm256_fmadd_pd(
                _mm256_load_pd(b_inv_rows.add(k * CAP + off)),
                _mm256_load_pd(ac.0.as_ptr().add(off)),
                acc,
            );
        }
        let s = hsum256_pd_tile(acc);
        if !s.is_finite() || s < -1e-2 {
            return false;
        }
        y_ex[k] = if s > 0.0 { s } else { 0.0 };
    }

    let mut e_box = [0.0f64; CAP];
    let mut g_box = [0.0f64; CAP];
    let mut any_box = false;

    let mut sum_yb = 0.0f64;
    let mut abs_yb = 0.0f64;
    let err_cand = ws.row_err_flat[cand];
    if !err_cand.is_finite() {
        return false;
    }
    let mut err_sum = err_cand.max(0.0);
    for k in 0..p {
        let yi = y_ex[k];
        if !yi.is_finite() {
            return false;
        }
        if yi <= 0.0 {
            continue;
        }
        let r = basis_usz[k];
        let br = if r < m {
            let er = ws.row_err_flat[r];
            if !er.is_finite() {
                return false;
            }
            err_sum = fma64_tile(yi, er.max(0.0), err_sum);
            ws.b_flat[r]
        } else {
            let o = r - m;
            virt_bnd[o >> 1][o & 1]
        };
        sum_yb = fma64_tile(yi, br, sum_yb);
        abs_yb = fma64_tile(yi, br.abs(), abs_yb);
        if r < m {
            let vy = _mm256_set1_pd(yi);
            for q4 in 0..nq {
                let off = 4 * q4;
                let rq = load_row_quad_pd_tile(a_ptr, r, p, q4);
                let eq = _mm256_fnmadd_pd(vy, rq, _mm256_load_pd(e.0.as_ptr().add(off)));
                let gq = _mm256_fmadd_pd(
                    vy,
                    _mm256_andnot_pd(sg, rq),
                    _mm256_load_pd(g.0.as_ptr().add(off)),
                );
                _mm256_store_pd(e.0.as_mut_ptr().add(off), eq);
                _mm256_store_pd(g.0.as_mut_ptr().add(off), gq);
            }
        } else {
            let o = r - m;
            let dim = o >> 1;
            let sgn = if (o & 1) == 0 { 1.0 } else { -1.0 };
            e_box[dim] = fma64_tile(-yi, sgn, e_box[dim]);
            g_box[dim] += yi;
            any_box = true;
        }
    }

    let mut eb_v = v_zero;
    let mut el1_v = v_zero;
    let mut gab_v = v_zero;
    for q4 in 0..nq {
        let off = 4 * q4;
        let mut eq = _mm256_load_pd(e.0.as_ptr().add(off));
        let mut gq = _mm256_load_pd(g.0.as_ptr().add(off));
        if any_box {
            eq = _mm256_add_pd(eq, _mm256_loadu_pd(e_box.as_ptr().add(off)));
            gq = _mm256_add_pd(gq, _mm256_loadu_pd(g_box.as_ptr().add(off)));
        }
        let nl = (p - off).min(4);
        if nl < 4 {
            let mq = pd_mask4_tile(nl);
            eq = _mm256_and_pd(eq, mq);
            gq = _mm256_and_pd(gq, mq);
        }
        let ub_q = _mm256_loadu_pd(cert_ub.as_ptr().add(off));
        let lb_q = _mm256_loadu_pd(cert_lb.as_ptr().add(off));
        eb_v = _mm256_add_pd(
            eb_v,
            _mm256_max_pd(_mm256_mul_pd(eq, ub_q), _mm256_mul_pd(eq, lb_q)),
        );
        el1_v = _mm256_add_pd(el1_v, _mm256_andnot_pd(sg, eq));
        gab_v = _mm256_add_pd(gab_v, gq);
    }
    let e_bnd = hsum256_pd_tile(eb_v);
    let e_l1 = hsum256_pd_tile(el1_v);
    let g_abs_sum = hsum256_pd_tile(gab_v);

    let b_cand = ws.b_flat[cand];
    let gamma = ((p + 6) as f64) * f64::EPSILON;
    let eps = gamma
        * (sum_yb.abs() + abs_yb + b_cand.abs() + cert_bnd * (e_l1 + g_abs_sum) + err_sum + 1.0);
    let ub = (sum_yb - b_cand) + e_bnd + err_sum + eps;
    ub.is_finite() && if strict_lt { ub < 0.0 } else { ub <= 0.0 }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn certify_exact_lu_tile<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    ws: &MinrepWorkspace,
    basis_u16: &[u16; CAP],
    cached_lu: &mut CachedBasisLu<CAP>,
    box_pos64: &[f64; CAP],
    box_neg64: &[f64; CAP],
    virt_bnd: &[[f64; 2]; CAP],
    cert_lb: &[f64; CAP],
    cert_ub: &[f64; CAP],
    m: usize,
    p_dyn: usize,
    outer_box_bound: f64,
    cert_bnd: f64,
    cand: usize,
    strict_lt: bool,
) -> bool {
    let p = eff_p_tile::<P_FIXED>(p_dyn);
    let mut basis_usz = [0usize; CAP];
    for k in 0..p {
        basis_usz[k] = basis_u16[k] as usize;
    }
    if !cached_lu.valid
        && !solve_basis_lu_tile::<T, CAP, P_FIXED>(
            ws,
            &basis_usz,
            box_pos64,
            box_neg64,
            m,
            p,
            outer_box_bound,
            cached_lu,
        )
    {
        return false;
    }
    certify_from_b_inv_tile::<T, CAP, P_FIXED>(
        ws,
        &basis_usz,
        cached_lu.b_rows_ptr(),
        virt_bnd,
        cert_lb,
        cert_ub,
        m,
        p,
        cert_bnd,
        cand,
        strict_lt,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn refine_x_basis_tile_tol<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
>(
    ws: &MinrepWorkspace,
    basis_u16: &[u16; CAP],
    bt: &[[f32; CAP]; CAP],
    x32: &[f32; CAP],
    box_pos64: &[f64; CAP],
    box_neg64: &[f64; CAP],
    m: usize,
    p_dyn: usize,
    inv_scale_x: f64,
    res_tol: f64,
) -> Option<[f64; CAP]> {
    use core::arch::x86_64::*;
    let p = eff_p_tile::<P_FIXED>(p_dyn);
    let nq = (p + 3) >> 2;
    debug_assert!(CAP == 8 * T && p >= 1 && p <= CAP && ws.a_flat.len() >= m * p + CAP);
    let a_ptr = ws.a_flat.as_ptr();
    let sg = _mm256_set1_pd(-0.0);
    let v_zero = _mm256_setzero_pd();
    let v_inv = _mm256_set1_pd(inv_scale_x);

    let mut x = VecTile([0.0f64; CAP]);
    if T == 1 && P_FIXED > 0 {
        let nl0 = P_FIXED.min(4);
        let raw0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(x32.as_ptr())), v_inv);
        let mut x_lo = if nl0 < 4 {
            _mm256_and_pd(raw0, pd_mask4_tile(nl0))
        } else {
            raw0
        };
        let fin0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(
            _mm256_sub_pd(x_lo, x_lo),
            v_zero,
        )) as u32;
        let need0: u32 = (1u32 << nl0) - 1;
        if (fin0 & need0) != need0 {
            return None;
        }
        _mm256_store_pd(x.0.as_mut_ptr(), x_lo);
        let mut x_hi = if P_FIXED > 4 {
            let nl1 = P_FIXED - 4;
            let raw1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(x32.as_ptr().add(4))), v_inv);
            let xh = if nl1 < 4 {
                _mm256_and_pd(raw1, pd_mask4_tile(nl1))
            } else {
                raw1
            };
            let fin1 =
                _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_sub_pd(xh, xh), v_zero))
                    as u32;
            let need1: u32 = (1u32 << nl1) - 1;
            if (fin1 & need1) != need1 {
                return None;
            }
            _mm256_store_pd(x.0.as_mut_ptr().add(4), xh);
            xh
        } else {
            v_zero
        };

        let m_lo = if P_FIXED < 4 {
            pd_mask4_tile(P_FIXED)
        } else {
            _mm256_castsi256_pd(_mm256_set1_epi64x(-1))
        };
        let m_hi = if P_FIXED > 4 && P_FIXED < 8 {
            pd_mask4_tile(P_FIXED - 4)
        } else {
            _mm256_castsi256_pd(_mm256_set1_epi64x(-1))
        };

        for pass in 0..3 {
            let mut r_vec = VecTile([0.0f64; CAP]);
            let mut max_res = 0.0f64;
            let mut rhs_scale = 1.0f64;
            let ax_lo = _mm256_andnot_pd(sg, x_lo);
            let ax_hi = if P_FIXED > 4 {
                _mm256_andnot_pd(sg, x_hi)
            } else {
                v_zero
            };
            for k in 0..P_FIXED {
                let r = basis_u16[k] as usize;
                let (ax, bk, ax_abs) = if r < m {
                    let rp = a_ptr.add(r * P_FIXED);
                    let mut rq0 = _mm256_loadu_pd(rp);
                    if P_FIXED < 4 {
                        rq0 = _mm256_and_pd(rq0, m_lo);
                    }
                    let mut d_v = _mm256_mul_pd(rq0, x_lo);
                    let mut a_v = _mm256_mul_pd(_mm256_andnot_pd(sg, rq0), ax_lo);
                    if P_FIXED > 4 {
                        let mut rq1 = _mm256_loadu_pd(rp.add(4));
                        if P_FIXED < 8 {
                            rq1 = _mm256_and_pd(rq1, m_hi);
                        }
                        d_v = _mm256_fmadd_pd(rq1, x_hi, d_v);
                        a_v = _mm256_fmadd_pd(_mm256_andnot_pd(sg, rq1), ax_hi, a_v);
                    }
                    (
                        hsum256_pd_tile(d_v),
                        *ws.slacks_64.get_unchecked(r),
                        hsum256_pd_tile(a_v),
                    )
                } else {
                    let o = r - m;
                    let dim = o >> 1;
                    if (o & 1) == 0 {
                        (x.0[dim], box_pos64[dim], x.0[dim].abs())
                    } else {
                        (-x.0[dim], box_neg64[dim], x.0[dim].abs())
                    }
                };
                let rk = bk - ax;
                r_vec.0[k] = rk;
                let ar = rk.abs();
                let sc = bk.abs() + ax_abs;
                if !ar.is_finite() || !sc.is_finite() {
                    return None;
                }
                if ar > max_res {
                    max_res = ar;
                }
                if sc > rhs_scale {
                    rhs_scale = sc;
                }
            }
            if max_res <= res_tol * rhs_scale {
                return Some(x.0);
            }
            if pass == 2 {
                return None;
            }
            let r_lo = _mm256_load_pd(r_vec.0.as_ptr());
            let r_hi = if P_FIXED > 4 {
                _mm256_load_pd(r_vec.0.as_ptr().add(4))
            } else {
                v_zero
            };
            for j in 0..P_FIXED {
                let mut bt0 = _mm256_cvtps_pd(_mm_loadu_ps(bt[j].as_ptr()));
                if P_FIXED < 4 {
                    bt0 = _mm256_and_pd(bt0, m_lo);
                }
                let mut acc = _mm256_mul_pd(bt0, r_lo);
                if P_FIXED > 4 {
                    let mut bt1 = _mm256_cvtps_pd(_mm_loadu_ps(bt[j].as_ptr().add(4)));
                    if P_FIXED < 8 {
                        bt1 = _mm256_and_pd(bt1, m_hi);
                    }
                    acc = _mm256_fmadd_pd(bt1, r_hi, acc);
                }
                x.0[j] += hsum256_pd_tile(acc);
                if !x.0[j].is_finite() {
                    return None;
                }
            }
            x_lo = _mm256_load_pd(x.0.as_ptr());
            if P_FIXED > 4 {
                x_hi = _mm256_load_pd(x.0.as_ptr().add(4));
            }
        }
        return None;
    }

    for q4 in 0..nq {
        let off = 4 * q4;
        let nl = (p - off).min(4);
        let raw = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(x32.as_ptr().add(off))), v_inv);
        let xq = if nl < 4 {
            _mm256_and_pd(raw, pd_mask4_tile(nl))
        } else {
            raw
        };
        let fin =
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_sub_pd(xq, xq), v_zero)) as u32;
        let need: u32 = (1u32 << nl) - 1;
        if (fin & need) != need {
            return None;
        }
        _mm256_store_pd(x.0.as_mut_ptr().add(off), xq);
    }

    for pass in 0..3 {
        let mut r_vec = VecTile([0.0f64; CAP]);
        let mut max_res = 0.0f64;
        let mut rhs_scale = 1.0f64;
        for k in 0..p {
            let r = basis_u16[k] as usize;
            let (ax, bk, ax_abs) = if r < m {
                let mut d_v = v_zero;
                let mut a_v = v_zero;
                for q4 in 0..nq {
                    let off = 4 * q4;
                    let rq = load_row_quad_pd_tile(a_ptr, r, p, q4);
                    let xq = _mm256_load_pd(x.0.as_ptr().add(off));
                    d_v = _mm256_fmadd_pd(rq, xq, d_v);
                    a_v = _mm256_fmadd_pd(_mm256_andnot_pd(sg, rq), _mm256_andnot_pd(sg, xq), a_v);
                }
                (
                    hsum256_pd_tile(d_v),
                    *ws.slacks_64.get_unchecked(r),
                    hsum256_pd_tile(a_v),
                )
            } else {
                let o = r - m;
                let dim = o >> 1;
                if (o & 1) == 0 {
                    (x.0[dim], box_pos64[dim], x.0[dim].abs())
                } else {
                    (-x.0[dim], box_neg64[dim], x.0[dim].abs())
                }
            };
            let rk = bk - ax;
            r_vec.0[k] = rk;
            let ar = rk.abs();
            let sc = bk.abs() + ax_abs;
            if !ar.is_finite() || !sc.is_finite() {
                return None;
            }
            if ar > max_res {
                max_res = ar;
            }
            if sc > rhs_scale {
                rhs_scale = sc;
            }
        }
        if max_res <= res_tol * rhs_scale {
            return Some(x.0);
        }
        if pass == 2 {
            return None;
        }
        for j in 0..p {
            let mut acc = v_zero;
            for q4 in 0..nq {
                let off = 4 * q4;
                let nl = (p - off).min(4);
                let mut bt_q = _mm256_cvtps_pd(_mm_loadu_ps(bt[j].as_ptr().add(off)));
                if nl < 4 {
                    bt_q = _mm256_and_pd(bt_q, pd_mask4_tile(nl));
                }
                acc = _mm256_fmadd_pd(bt_q, _mm256_load_pd(r_vec.0.as_ptr().add(off)), acc);
            }
            x.0[j] += hsum256_pd_tile(acc);
            if !x.0[j].is_finite() {
                return None;
            }
        }
    }
    None
}
