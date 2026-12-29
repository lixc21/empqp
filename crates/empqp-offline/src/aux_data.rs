//! Post-solve explicit dual law, quadratic value-function, and linear output-map synthesis.
//!
//! # Architectural Boundary
//! Computes optional [`ExplicitAuxData`] payloads over an [`ExplicitSolution`] after region
//! enumeration completes, enforcing checked peak memory limits (`max_memory_bytes`, including
//! Householder QR scratch buffers) and wall-clock `deadline` checks before and during synthesis.
//!
//! # Key Types
//! - [`ExplicitAuxData`], [`OutputOptions`], & [`OutputMap`]: Compressed dual multiplier laws,
//!   piecewise-quadratic value function `(Q_r, c_r, d_r)`, and projected output laws `y*(theta) = C z*(theta) + d`.
//!
//! # Core Functions & Data Flow
//! - [`estimate_explicit_aux_bytes`]: Overflow-checked byte estimator covering output arrays and peak QR workspace.
//! - [`compute_explicit_aux`] & [`compute_explicit_aux_with_deadline`]:
//!   1. Recover active inequality + equality dual laws `(F_lam, g_lam)` via unit-2-norm column-equilibrated
//!      Householder QR with 2-step 106-bit EFT residual refinement (`solve_dual_qr_refined`).
//!   2. Assemble exact piecewise-quadratic value functions `V*(theta) = 0.5 theta^T Q_r theta + c_r^T theta + d_r`.
//!   3. Project primal laws `(F_z, g_z)` through `OutputMap` `(C, d)` using compensated inner products.

use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::eft::{two_prod, two_sum};
use empqp_core::linalg::{pivoted_qr, qr_solve_ls, PivotedQr};
use empqp_core::types::{
    ExplicitAuxData, ExplicitSolution, MpqpRaw, MpqpRawView, OutputOptions, SolveStatus,
};

/// Checked byte-size estimate for `ExplicitAuxData`, including peak QR scratch.
pub fn estimate_explicit_aux_bytes(
    n: usize,
    p: usize,
    n_regions: usize,
    total_active_duals: usize,
    k_max: usize,
    output: &OutputOptions,
) -> Option<usize> {
    let mut total = 0usize;
    if output.compute_duals {
        let offsets = n_regions.checked_add(1)?.checked_mul(8)?;
        let indices = total_active_duals.checked_mul(4)?;
        let dual_f = total_active_duals.checked_mul(p)?.checked_mul(8)?;
        let dual_g = total_active_duals.checked_mul(8)?;
        let qr_scratch = n
            .checked_mul(n)?
            .checked_add(2usize.checked_mul(n)?.checked_mul(k_max)?)?
            .checked_add(4usize.checked_mul(k_max)?)?
            .checked_add(n)?
            .checked_mul(8)?;
        total = total
            .checked_add(offsets)?
            .checked_add(indices)?
            .checked_add(dual_f)?
            .checked_add(dual_g)?
            .checked_add(qr_scratch)?;
    }
    if output.compute_value_fn {
        let pp = p.checked_mul(p)?;
        total = total
            .checked_add(n_regions.checked_mul(pp)?.checked_mul(8)?)?
            .checked_add(n_regions.checked_mul(p)?.checked_mul(8)?)?
            .checked_add(n_regions.checked_mul(8)?)?;
    }
    if let Some(ref om) = output.output_map {
        total = total
            .checked_add(
                n_regions
                    .checked_mul(om.ny)?
                    .checked_mul(p)?
                    .checked_mul(8)?,
            )?
            .checked_add(n_regions.checked_mul(om.ny)?.checked_mul(8)?)?;
    }
    Some(total)
}

/// Compute `ExplicitAuxData` (duals, value function, output map) for `sol` directly against `raw`.
#[inline]
pub fn compute_explicit_aux(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    output: &OutputOptions,
    base_bytes: usize,
    max_memory_bytes: Option<usize>,
) -> Result<Option<ExplicitAuxData>, SolveStatus> {
    compute_explicit_aux_view_with_deadline(
        raw.as_view(),
        sol,
        output,
        base_bytes,
        max_memory_bytes,
        None,
    )
}

/// Compute `ExplicitAuxData` with optional wall-clock `deadline`, hoisted QR scratch buffers,
/// and 2-step 106-bit EFT residual refinement whenever dual QR least-squares residual `> 1e-11`.
#[inline]
pub fn compute_explicit_aux_with_deadline(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    output: &OutputOptions,
    base_bytes: usize,
    max_memory_bytes: Option<usize>,
    deadline: Option<Instant>,
) -> Result<Option<ExplicitAuxData>, SolveStatus> {
    compute_explicit_aux_view_with_deadline(
        raw.as_view(),
        sol,
        output,
        base_bytes,
        max_memory_bytes,
        deadline,
    )
}

/// Zero-copy [`MpqpRawView`] implementation of [`compute_explicit_aux_with_deadline`].
pub(crate) fn compute_explicit_aux_view_with_deadline(
    raw: MpqpRawView<'_>,
    sol: &ExplicitSolution,
    output: &OutputOptions,
    base_bytes: usize,
    max_memory_bytes: Option<usize>,
    deadline: Option<Instant>,
) -> Result<Option<ExplicitAuxData>, SolveStatus> {
    if !(output.compute_duals || output.compute_value_fn || output.output_map.is_some()) {
        return Ok(None);
    }
    if sol.n_regions > 0 && !sol.has_primal_laws() {
        return Err(SolveStatus::InvalidInput);
    }

    let (n, p, n_regions) = (raw.n, raw.p, sol.n_regions);
    let (mut total_active_duals, mut k_max, mut merged_active) =
        (0usize, 0usize, Vec::with_capacity(n + raw.n_eq));
    if output.compute_duals {
        for r in 0..n_regions {
            collect_region_active_rows(raw, sol.region_active_set(r), &mut merged_active);
            let k = merged_active.len();
            total_active_duals = total_active_duals
                .checked_add(k)
                .ok_or(SolveStatus::MemoryLimitReached)?;
            k_max = k_max.max(k);
        }
    }

    let est_aux_bytes =
        estimate_explicit_aux_bytes(n, p, n_regions, total_active_duals, k_max, output)
            .ok_or(SolveStatus::MemoryLimitReached)?;
    if let Some(limit) = max_memory_bytes {
        if base_bytes
            .checked_add(est_aux_bytes)
            .ok_or(SolveStatus::MemoryLimitReached)?
            > limit
        {
            return Err(SolveStatus::MemoryLimitReached);
        }
    }

    let mut aux = ExplicitAuxData::default();
    let need_h_sym = output.compute_duals || output.compute_value_fn;
    let mut h_sym = Vec::with_capacity(if need_h_sym { n * n } else { 0 });
    if need_h_sym {
        for i in 0..n {
            for j in 0..n {
                h_sym.push(raw.h_sym(i, j));
            }
        }
    }

    // 1. Active dual laws via unit-2-norm column-equilibrated Householder QR + 2-step EFT-IR.
    if output.compute_duals {
        aux.has_duals = true;
        aux.dual_offsets = Vec::with_capacity(n_regions + 1);
        aux.dual_offsets.push(0);
        aux.dual_indices = Vec::with_capacity(total_active_duals);
        aux.dual_f = Vec::with_capacity(total_active_duals * p);
        aux.dual_g = Vec::with_capacity(total_active_duals);

        let (mut rhs_col, mut res_buf) = (vec![0.0f64; n], vec![0.0f64; n]);
        let mut m_scaled = vec![0.0f64; n * k_max];
        let (mut col_norms, mut lam_tilde, mut corr_buf) = (
            vec![0.0f64; k_max],
            vec![0.0f64; k_max],
            vec![0.0f64; k_max],
        );

        for r in 0..n_regions {
            if (r & 63) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            collect_region_active_rows(raw, sol.region_active_set(r), &mut merged_active);
            let k = merged_active.len();
            let (fz, gz) = sol.region_law(r).ok_or(SolveStatus::InvalidInput)?;
            aux.dual_indices.extend_from_slice(&merged_active);
            if k == 0 {
                aux.dual_offsets.push(aux.dual_indices.len() as u64);
                continue;
            }

            let m_slice = &mut m_scaled[..n * k];
            m_slice.fill(0.0);
            for (c, &row_u32) in merged_active.iter().enumerate() {
                let row = &raw.a[(row_u32 as usize) * n..(row_u32 as usize + 1) * n];
                let nrm = row.iter().fold(0.0f64, |acc, &v| fmadd(v, v, acc)).sqrt();
                col_norms[c] = nrm;
                if nrm > 0.0 {
                    let inv = 1.0 / nrm;
                    for i in 0..n {
                        m_slice[i * k + c] = row[i] * inv;
                    }
                }
            }

            let qr = pivoted_qr(m_slice, n, k, 1e-12);
            for i in 0..n {
                let h_row = &h_sym[i * n..(i + 1) * n];
                rhs_col[i] = -(0..n).fold(raw.f[i], |acc, j| fmadd(h_row[j], gz[j], acc));
            }
            solve_dual_qr_refined(
                &qr,
                m_slice,
                n,
                k,
                &rhs_col,
                &mut lam_tilde[..k],
                &mut res_buf,
                &mut corr_buf[..k],
            )
            .map_err(|reason| SolveStatus::NumericalError {
                reason: format!("dual constant solve failed on region {r}: {reason}"),
            })?;
            for c in 0..k {
                aux.dual_g.push(if col_norms[c] > 0.0 {
                    lam_tilde[c] / col_norms[c]
                } else {
                    0.0
                });
            }

            let base_f = aux.dual_f.len();
            aux.dual_f.resize(base_f + k * p, 0.0);
            for t in 0..p {
                for i in 0..n {
                    let h_row = &h_sym[i * n..(i + 1) * n];
                    rhs_col[i] = -(0..n).fold(raw.f_th[i * p + t], |acc, j| {
                        fmadd(h_row[j], fz[j * p + t], acc)
                    });
                }
                solve_dual_qr_refined(
                    &qr,
                    m_slice,
                    n,
                    k,
                    &rhs_col,
                    &mut lam_tilde[..k],
                    &mut res_buf,
                    &mut corr_buf[..k],
                )
                .map_err(|reason| SolveStatus::NumericalError {
                    reason: format!("dual slope solve failed on region {r} col {t}: {reason}"),
                })?;
                for c in 0..k {
                    aux.dual_f[base_f + c * p + t] = if col_norms[c] > 0.0 {
                        lam_tilde[c] / col_norms[c]
                    } else {
                        0.0
                    };
                }
            }
            aux.dual_offsets.push(aux.dual_indices.len() as u64);
        }
    }

    // 2. Exact piecewise-quadratic value function.
    if output.compute_value_fn {
        aux.has_value_fn = true;
        aux.val_q = Vec::with_capacity(n_regions * p * p);
        aux.val_c = Vec::with_capacity(n_regions * p);
        aux.val_d = Vec::with_capacity(n_regions);
        let (mut hf, mut hg, mut q_block) =
            (vec![0.0f64; n * p], vec![0.0f64; n], vec![0.0f64; p * p]);

        for r in 0..n_regions {
            if (r & 63) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            let (fz, gz) = sol.region_law(r).ok_or(SolveStatus::InvalidInput)?;
            for i in 0..n {
                let h_row = &h_sym[i * n..(i + 1) * n];
                hg[i] = (0..n).fold(0.0, |acc, k| fmadd(h_row[k], gz[k], acc));
                for t in 0..p {
                    hf[i * p + t] = (0..n).fold(0.0, |acc, k| fmadd(h_row[k], fz[k * p + t], acc));
                }
            }
            for a in 0..p {
                for b in 0..p {
                    let mut s = 0.0;
                    for i in 0..n {
                        let (f_ia, f_ib) = (fz[i * p + a], fz[i * p + b]);
                        s = fmadd(f_ia, hf[i * p + b], s);
                        s = fmadd(f_ia, raw.f_th[i * p + b], s);
                        s = fmadd(raw.f_th[i * p + a], f_ib, s);
                    }
                    q_block[a * p + b] = s;
                }
            }
            for a in 0..p {
                for b in (a + 1)..p {
                    let avg = 0.5 * (q_block[a * p + b] + q_block[b * p + a]);
                    q_block[a * p + b] = avg;
                    q_block[b * p + a] = avg;
                }
            }
            aux.val_q.extend_from_slice(&q_block);
            for a in 0..p {
                let mut s = 0.0;
                for i in 0..n {
                    s = fmadd(fz[i * p + a], hg[i] + raw.f[i], s);
                    s = fmadd(raw.f_th[i * p + a], gz[i], s);
                }
                aux.val_c.push(s);
            }
            aux.val_d
                .push((0..n).fold(0.0, |acc, i| fmadd(gz[i], 0.5 * hg[i] + raw.f[i], acc)));
        }
    }

    // 3. Projected linear output map: y*(theta) = (C F_r) theta + (C g_r + d)
    if let Some(ref om) = output.output_map {
        om.validate(n).map_err(|_| SolveStatus::InvalidInput)?;
        let ny = om.ny;
        aux.has_output_map = true;
        aux.ny = ny;
        aux.out_f = Vec::with_capacity(n_regions * ny * p);
        aux.out_g = Vec::with_capacity(n_regions * ny);

        for r in 0..n_regions {
            if (r & 63) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            let (fz, gz) = sol.region_law(r).ok_or(SolveStatus::InvalidInput)?;
            for row in 0..ny {
                let c_row = &om.c[row * n..(row + 1) * n];
                aux.out_g
                    .push((0..n).fold(om.d[row], |acc, k| fmadd(c_row[k], gz[k], acc)));
                for t in 0..p {
                    aux.out_f
                        .push((0..n).fold(0.0, |acc, k| fmadd(c_row[k], fz[k * p + t], acc)));
                }
            }
        }
    }

    Ok(Some(aux))
}

fn eft_rect_residual(
    m_mat: &[f64],
    x: &[f64],
    rhs: &[f64],
    n: usize,
    k: usize,
    out_res: &mut [f64],
) -> f64 {
    let mut max_rel = 0.0f64;
    for i in 0..n {
        let row = &m_mat[i * k..(i + 1) * k];
        let (mut p, mut s, mut ax_abs) = (rhs[i], 0.0f64, rhs[i].abs());
        for c in 0..k {
            let (m_ic, xc) = (row[c], x[c]);
            ax_abs = fmadd(m_ic.abs(), xc.abs(), ax_abs);
            let (h, r) = two_prod(-m_ic, xc);
            let (p_next, q) = two_sum(p, h);
            p = p_next;
            s += q + r;
        }
        let ri = p + s;
        out_res[i] = ri;
        if ax_abs > 0.0 {
            let rel = ri.abs() / ax_abs;
            if !rel.is_finite() {
                return f64::INFINITY;
            }
            max_rel = max_rel.max(rel);
        }
    }
    max_rel
}

#[allow(clippy::too_many_arguments)]
fn solve_dual_qr_refined(
    qr: &PivotedQr,
    m_mat: &[f64],
    n: usize,
    k: usize,
    rhs: &[f64],
    lam_tilde: &mut [f64],
    res_buf: &mut [f64],
    corr_buf: &mut [f64],
) -> Result<(), String> {
    qr_solve_ls(qr, rhs, lam_tilde)?;
    let mut cur_rel = eft_rect_residual(m_mat, lam_tilde, rhs, n, k, res_buf);
    if cur_rel <= 1e-11 {
        return Ok(());
    }
    for _ in 0..2 {
        if qr_solve_ls(qr, res_buf, corr_buf).is_err() || corr_buf.iter().any(|v| !v.is_finite()) {
            break;
        }
        for c in 0..k {
            lam_tilde[c] += corr_buf[c];
        }
        let next_rel = eft_rect_residual(m_mat, lam_tilde, rhs, n, k, res_buf);
        if !next_rel.is_finite() || next_rel > cur_rel * 2.0 {
            for c in 0..k {
                lam_tilde[c] -= corr_buf[c];
            }
            break;
        }
        if next_rel >= cur_rel || next_rel <= 1e-14 {
            break;
        }
        cur_rel = next_rel;
    }
    Ok(())
}

fn collect_region_active_rows(raw: MpqpRawView<'_>, active_ineq: &[u32], out: &mut Vec<u32>) {
    out.clear();
    out.extend_from_slice(raw.eq);
    out.extend_from_slice(active_ineq);
    out.sort_unstable();
    out.dedup();
}
