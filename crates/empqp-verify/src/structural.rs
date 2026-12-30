//! Structural, dimensional, CSR offset, diagnostic-invariant, and auxiliary-data validator.
//!
//! # Architectural Boundary
//! Executes Stage 1 of [`crate::verify_solution_with_config`] directly against `&MpqpRaw` and
//! `&ExplicitSolution` before any geometric or linear-algebraic routines run, rejecting malformed
//! CSR offsets, non-finite payloads, dimension mismatches, illegal inward/zero-volume diagnostic
//! counts, or inconsistent [`ExplicitAuxData`] tables.
//!
//! # Key Types
//! - Mutates [`VerifyReport`] in-place according to [`VerifyConfig`] (`check_aux_data`, `max_fail_reasons`).
//!
//! # Core Functions & Data Flow
//! - [`validate_structure`]: Checks `&MpqpRaw::validate_structure`, solution status, dimensions `(n, m, p)`,
//!   `(theta_center, theta_scale)` consistency with `(thmin, thmax)`, CSR offsets, finiteness, and diagnostic invariants.
//! - `validate_aux_data` & `eval_law_eft`: Independently verify dual laws, quadratic value functions,
//!   and linear output maps at each region center using 106-bit EFT inner products.

pub(crate) use empqp_core::eft::{eft_affine_eval, eft_affine_sub};
use empqp_core::types::{ExplicitAuxData, ExplicitSolution, MpqpRaw, RegionFlags, R_MIN_FLOOR};

use crate::types::{VerifyConfig, VerifyReport};

/// Validate every structural invariant of `sol` against `raw` without consulting
/// `NormalizedProblem` or any `empqp-offline` logic.
pub fn validate_structure(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    config: &VerifyConfig,
    report: &mut VerifyReport,
) {
    let cap = config.max_fail_reasons;
    let mut err = |msg: String| {
        report.structural_errors += 1;
        report.push_reason(format!("[structural] {msg}"), cap);
    };

    if let Err(e) = raw.validate_structure() {
        err(format!("MpqpRaw invalid: {e}"));
        return;
    }

    let n = raw.n;
    let m = raw.m;
    let p = raw.p;

    for j in 0..p {
        if raw.thmin[j] > raw.thmax[j] {
            err(format!(
                "MpqpRaw inverted parameter bounds at dim {j}: thmin={} > thmax={}",
                raw.thmin[j], raw.thmax[j]
            ));
        }
    }

    if sol.n != n || sol.m != m || sol.p != p {
        err(format!(
            "dimension mismatch: solution ({}, {}, {}) != raw ({n}, {m}, {p})",
            sol.n, sol.m, sol.p
        ));
    }

    if !sol.min_norm_radius.is_finite() || sol.min_norm_radius < R_MIN_FLOOR {
        err(format!(
            "invalid min_norm_radius={} (must be finite and >= R_MIN_FLOOR={R_MIN_FLOOR:.1e})",
            sol.min_norm_radius
        ));
    }

    if sol.theta_center.len() != p || sol.theta_scale.len() != p {
        err(format!(
            "theta_center/theta_scale length ({}, {}) != p ({p})",
            sol.theta_center.len(),
            sol.theta_scale.len()
        ));
    } else {
        for j in 0..p {
            let c_sol = sol.theta_center[j];
            let s_sol = sol.theta_scale[j];
            if !c_sol.is_finite() || !s_sol.is_finite() || s_sol < 0.0 {
                err(format!(
                    "invalid theta normalization at dim {j}: center={c_sol}, scale={s_sol}"
                ));
                continue;
            }
            let c_raw = 0.5 * raw.thmin[j] + 0.5 * raw.thmax[j];
            let s_raw = 0.5 * raw.thmax[j] - 0.5 * raw.thmin[j];
            let tol = 1e-11 * (1.0 + c_raw.abs() + s_raw.abs());
            if (c_sol - c_raw).abs() > tol || (s_sol - s_raw).abs() > tol {
                err(format!(
                    "theta normalization mismatch at dim {j}: sol=({c_sol:.6e}, {s_sol:.6e}) vs raw=({c_raw:.6e}, {s_raw:.6e})"
                ));
            }
        }
    }

    let nr = sol.n_regions;
    let p_eff = (0..p).filter(|&j| raw.thmax[j] > raw.thmin[j]).count();

    // Validate region_halfspace_offsets CSR.
    if nr.checked_add(1) != Some(sol.region_halfspace_offsets.len()) {
        err(format!(
            "region_halfspace_offsets.len()={} != n_regions+1 (n_regions={nr})",
            sol.region_halfspace_offsets.len()
        ));
    } else {
        if sol.region_halfspace_offsets[0] != 0 {
            err(format!(
                "region_halfspace_offsets[0]={} != 0",
                sol.region_halfspace_offsets[0]
            ));
        }
        let mut prev = sol.region_halfspace_offsets[0];
        let mut hs_monotonic = true;
        for r in 0..nr {
            let cur = sol.region_halfspace_offsets[r + 1];
            if cur < prev {
                err(format!(
                    "region_halfspace_offsets not monotonic at region {r}: {cur} < {prev}"
                ));
                hs_monotonic = false;
                break;
            }
            if cur == prev && !(p_eff == 0 && nr == 1) {
                err(format!("region {r} has 0 halfspaces"));
            }
            prev = cur;
        }
        let total_hs = sol.b_reg.len();
        if hs_monotonic && prev != total_hs as u64 {
            err(format!(
                "region_halfspace_offsets last={prev} != b_reg.len()={total_hs}"
            ));
        }
        match total_hs.checked_mul(p) {
            Some(exp_a) if sol.a_reg.len() == exp_a => {}
            _ => err(format!(
                "a_reg.len()={} != b_reg.len()*p ({total_hs}*{p})",
                sol.a_reg.len()
            )),
        }
    }

    if sol.a_reg.iter().any(|v| !v.is_finite()) || sol.b_reg.iter().any(|v| !v.is_finite()) {
        err("non-finite value in a_reg or b_reg".to_string());
    }

    // Validate cheb_centers, cheb_radii_norm, region_flags.
    match nr.checked_mul(p) {
        Some(exp) if sol.cheb_centers.len() == exp => {}
        _ => err(format!(
            "cheb_centers.len()={} != n_regions*p ({nr}*{p})",
            sol.cheb_centers.len()
        )),
    }
    if sol.cheb_centers.iter().any(|v| !v.is_finite()) {
        err("non-finite value in cheb_centers".to_string());
    }
    if sol.cheb_radii_norm.len() != nr {
        err(format!(
            "cheb_radii_norm.len()={} != n_regions ({nr})",
            sol.cheb_radii_norm.len()
        ));
    } else {
        for (r, &rad) in sol.cheb_radii_norm.iter().enumerate() {
            if !rad.is_finite() || rad < 0.0 {
                err(format!("invalid cheb_radii_norm[{r}]={rad}"));
            }
        }
    }
    if sol.region_flags.len() != nr {
        err(format!(
            "region_flags.len()={} != n_regions ({nr})",
            sol.region_flags.len()
        ));
    } else {
        for (r, &bits) in sol.region_flags.iter().enumerate() {
            if !RegionFlags::is_valid_bits(bits) {
                err(format!(
                    "region {r} has invalid RegionFlags bits 0x{bits:x}"
                ));
            }
        }
    }

    // Validate active_offsets CSR and active_indices bounds / uniqueness.
    if nr.checked_add(1) != Some(sol.active_offsets.len()) {
        err(format!(
            "active_offsets.len()={} != n_regions+1 (n_regions={nr})",
            sol.active_offsets.len()
        ));
    } else {
        if sol.active_offsets[0] != 0 {
            err(format!("active_offsets[0]={} != 0", sol.active_offsets[0]));
        }
        let mut prev = sol.active_offsets[0];
        let mut act_monotonic = true;
        let mut dup_scratch: Vec<u32> = Vec::new();
        for r in 0..nr {
            let cur = sol.active_offsets[r + 1];
            if cur < prev {
                err(format!(
                    "active_offsets not monotonic at region {r}: {cur} < {prev}"
                ));
                act_monotonic = false;
                break;
            }
            if let (Ok(p_u), Ok(c_u)) = (usize::try_from(prev), usize::try_from(cur)) {
                if c_u <= sol.active_indices.len() {
                    let slice = &sol.active_indices[p_u..c_u];
                    for (k, &idx) in slice.iter().enumerate() {
                        if (idx as usize) >= m {
                            err(format!("region {r} active_idx[{k}]={idx} >= m ({m})"));
                        }
                    }
                    if slice.len() <= 32 {
                        for (k, &idx) in slice.iter().enumerate() {
                            for &other in &slice[k + 1..] {
                                if other == idx {
                                    err(format!("region {r} has duplicate active index {idx}"));
                                }
                            }
                        }
                    } else {
                        dup_scratch.clear();
                        dup_scratch.extend_from_slice(slice);
                        dup_scratch.sort_unstable();
                        for w in dup_scratch.windows(2) {
                            if w[0] == w[1] {
                                err(format!("region {r} has duplicate active index {}", w[0]));
                            }
                        }
                    }
                }
            } else {
                err(format!("region {r} active offset exceeds usize range"));
            }
            prev = cur;
        }
        if act_monotonic && prev != sol.active_indices.len() as u64 {
            err(format!(
                "active_offsets last={prev} != active_indices.len()={}",
                sol.active_indices.len()
            ));
        }
    }

    // Validate primal affine laws layout and finiteness.
    let laws_empty = sol.f_z.is_empty() && sol.g_z.is_empty();
    if !laws_empty {
        let exp_f = nr.checked_mul(n).and_then(|v| v.checked_mul(p));
        let exp_g = nr.checked_mul(n);
        if exp_f != Some(sol.f_z.len()) || exp_g != Some(sol.g_z.len()) {
            err(format!(
                "primal law lengths (f_z={}, g_z={}) mismatch expected ({:?}, {:?})",
                sol.f_z.len(),
                sol.g_z.len(),
                exp_f,
                exp_g
            ));
        }
        if sol.f_z.iter().any(|v| !v.is_finite()) || sol.g_z.iter().any(|v| !v.is_finite()) {
            err("non-finite value in f_z or g_z".to_string());
        }
    } else if nr > 0 {
        err("n_regions > 0 but primal laws (f_z, g_z) are empty".to_string());
    }

    // Validate strict completeness diagnostic invariants.
    if sol.diagnostics.inward_probes != 0 {
        err(format!(
            "diagnostics.inward_probes={} != 0 (inward < r_cut probing forbidden)",
            sol.diagnostics.inward_probes
        ));
    }
    if sol.diagnostics.zero_vol_expanded != 0 {
        err(format!(
            "diagnostics.zero_vol_expanded={} != 0 (zero-volume expansion forbidden)",
            sol.diagnostics.zero_vol_expanded
        ));
    }

    // Validate optional ExplicitAuxData.
    if config.check_aux_data {
        if let Some(aux) = &sol.aux {
            validate_aux_data(raw, sol, aux, config, report);
        }
    }
}

fn record_aux_err(report: &mut VerifyReport, cap: usize, msg: String) {
    report.structural_errors += 1;
    report.push_reason(format!("[aux] {msg}"), cap);
}

fn validate_aux_data(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    aux: &ExplicitAuxData,
    config: &VerifyConfig,
    report: &mut VerifyReport,
) {
    let cap = config.max_fail_reasons;
    let nr = sol.n_regions;
    let m = raw.m;
    let p = raw.p;

    if aux.has_duals {
        if nr.checked_add(1) != Some(aux.dual_offsets.len()) {
            record_aux_err(
                report,
                cap,
                format!(
                    "dual_offsets.len()={} != n_regions+1 (n_regions={nr})",
                    aux.dual_offsets.len()
                ),
            );
        } else {
            if aux.dual_offsets[0] != 0 {
                record_aux_err(
                    report,
                    cap,
                    format!("dual_offsets[0]={} != 0", aux.dual_offsets[0]),
                );
            }
            let mut prev = aux.dual_offsets[0];
            for r in 0..nr {
                let cur = aux.dual_offsets[r + 1];
                if cur < prev {
                    record_aux_err(
                        report,
                        cap,
                        format!("dual_offsets not monotonic at region {r}"),
                    );
                    break;
                }
                prev = cur;
            }
            let total_opt = usize::try_from(prev).ok();
            let exp_dual_f = total_opt.and_then(|t| t.checked_mul(p));
            if total_opt != Some(aux.dual_indices.len())
                || total_opt != Some(aux.dual_g.len())
                || exp_dual_f != Some(aux.dual_f.len())
            {
                record_aux_err(
                    report,
                    cap,
                    format!(
                        "dual aux array lengths mismatch total={prev}: idx={}, f={}, g={}",
                        aux.dual_indices.len(),
                        aux.dual_f.len(),
                        aux.dual_g.len()
                    ),
                );
            }
            for (k, &idx) in aux.dual_indices.iter().enumerate() {
                if (idx as usize) >= m {
                    record_aux_err(report, cap, format!("dual_indices[{k}]={idx} >= m ({m})"));
                }
            }
            if aux.dual_f.iter().any(|v| !v.is_finite())
                || aux.dual_g.iter().any(|v| !v.is_finite())
            {
                record_aux_err(
                    report,
                    cap,
                    "non-finite value in aux dual_f or dual_g".to_string(),
                );
            }
        }
    }

    if aux.has_value_fn {
        let exp_q = nr.checked_mul(p).and_then(|v| v.checked_mul(p));
        let exp_c = nr.checked_mul(p);
        if exp_q != Some(aux.val_q.len()) || exp_c != Some(aux.val_c.len()) || aux.val_d.len() != nr
        {
            record_aux_err(
                report,
                cap,
                format!(
                    "value_fn lengths (q={}, c={}, d={}) mismatch n_regions={nr}, p={p}",
                    aux.val_q.len(),
                    aux.val_c.len(),
                    aux.val_d.len()
                ),
            );
        } else if aux.val_q.iter().any(|v| !v.is_finite())
            || aux.val_c.iter().any(|v| !v.is_finite())
            || aux.val_d.iter().any(|v| !v.is_finite())
        {
            record_aux_err(report, cap, "non-finite value in aux value_fn".to_string());
        } else if report.structural_errors == 0 && sol.has_primal_laws() {
            // Independently verify V*(theta) = 0.5 theta^T Q_R theta + c_R^T theta + d_R against
            // direct substitution of z(theta) = F_z theta + g_z into the original quadratic objective:
            //   1) Center value V*(theta_c) == J(z*(theta_c), theta_c),
            //   2) Normalized gradient s_j * (Q_R theta_c + c_R)_j == s_j * (F_z^T(H z_c + f + F_th theta_c) + F_th^T z_c)_j,
            //   3) Normalized symmetric Hessian s_i s_j Q_R[i,j] == s_i s_j (F_z^T H F_z + F_z^T F_th + F_th^T F_z)[i,j].
            let n = raw.n;
            let mut z = vec![0.0f64; n];
            let mut h_row = vec![0.0f64; n];
            let mut g_z_c = vec![0.0f64; n];
            let mut hf = vec![0.0f64; n * p];
            let mut c_free_bound = vec![0.0f64; p];
            let pp = p * p;
            for r in 0..nr {
                let theta_c = sol.region_cheb_center(r);
                let Some((f_z, _g_z)) = sol.region_law(r) else {
                    continue;
                };
                if !sol.eval_primal(r, theta_c, &mut z) {
                    continue;
                }
                let Some(v_aux) = aux.eval_value(r, theta_c) else {
                    continue;
                };
                let q_mat = &aux.val_q[r * pp..(r + 1) * pp];
                let c_vec = &aux.val_c[r * p..(r + 1) * p];
                let v_ref = raw.eval_objective(&z, theta_c);

                // 1) Explicit symmetry check over all (i, j) so anti-symmetric off-diagonal noise
                //    can never cancel in `eval_value` while inflating tolerances.
                let mut bad_poly = false;
                'sym_check: for i in 0..p {
                    for j in (i + 1)..p {
                        let q_ij = q_mat[i * p + j];
                        let q_ji = q_mat[j * p + i];
                        let q_sym = 0.5 * q_ij + 0.5 * q_ji;
                        let asym = (q_ij - q_ji).abs();
                        let asym_tol = 1e-12 * (1.0 + q_sym.abs());
                        if !asym.is_finite() || !asym_tol.is_finite() || asym > asym_tol {
                            report.kkt_failures += 1;
                            report.push_reason(
                                format!(
                                    "[aux] region {r} value_fn Hessian asymmetry at ({i},{j}): |Q_ij - Q_ji|={asym:.3e} > tol={asym_tol:.3e}"
                                ),
                                cap,
                            );
                            bad_poly = true;
                            break 'sym_check;
                        }
                    }
                }
                if bad_poly {
                    continue;
                }

                // 2) Compute g_z_c = H z_c + f + F_th theta_c and hf = H F_z using 106-bit EFT
                //    (matching `aux_data.rs` on high-cancellation Hessians).
                for i in 0..n {
                    for k in 0..n {
                        h_row[k] = raw.h_sym(i, k);
                    }
                    let lin_c = eft_affine_eval(raw.f[i], &raw.f_th[i * p..(i + 1) * p], theta_c);
                    g_z_c[i] = eft_affine_eval(lin_c, &h_row, &z);
                    for j in 0..p {
                        let mut s_hi = 0.0f64;
                        let mut s_lo = 0.0f64;
                        for k in 0..n {
                            let (pr, er) = empqp_core::eft::two_prod(h_row[k], f_z[k * p + j]);
                            let (sn, q) = empqp_core::eft::two_sum(s_hi, pr);
                            s_hi = sn;
                            s_lo += q + er;
                        }
                        hf[i * p + j] = if !s_hi.is_finite() { s_hi } else { s_hi + s_lo };
                    }
                }

                // 3) Verify normalized symmetric Hessian on all free (i, j) pairs first.
                'hess_check: for i in 0..p {
                    let si = sol.theta_scale[i];
                    if si <= 0.0 {
                        continue;
                    }
                    for j in i..p {
                        let sj = sol.theta_scale[j];
                        if sj <= 0.0 {
                            continue;
                        }
                        let q_aux = 0.5 * q_mat[i * p + j] + 0.5 * q_mat[j * p + i];
                        let q_aux_scaled = (q_aux * si) * sj;
                        let mut q_hi = 0.0f64;
                        let mut q_lo = 0.0f64;
                        let mut q_abs_scaled = 0.0f64;
                        for k in 0..n {
                            let fi_s = f_z[k * p + i] * si;
                            let fj_s = f_z[k * p + j] * sj;
                            let hfj_s = hf[k * p + j] * sj;
                            let fthi_s = raw.f_th[k * p + i] * si;
                            let fthj_s = raw.f_th[k * p + j] * sj;
                            for (u, v) in [(fi_s, hfj_s), (fi_s, fthj_s), (fthi_s, fj_s)] {
                                let (pr, er) = empqp_core::eft::two_prod(u, v);
                                let (sn, q) = empqp_core::eft::two_sum(q_hi, pr);
                                q_hi = sn;
                                q_lo += q + er;
                                q_abs_scaled =
                                    empqp_core::cpu::fmadd(u.abs(), v.abs(), q_abs_scaled);
                            }
                        }
                        let q_ref_scaled = if !q_hi.is_finite() { q_hi } else { q_hi + q_lo };
                        let q_diff = (q_aux_scaled - q_ref_scaled).abs();
                        let q_tol = 1e-7 * (1.0 + q_ref_scaled.abs() + q_abs_scaled);
                        if !q_diff.is_finite() || !q_tol.is_finite() || q_diff > q_tol {
                            report.kkt_failures += 1;
                            report.push_reason(
                                format!(
                                    "[aux] region {r} value_fn Hessian mismatch at ({i},{j}): diff={q_diff:.3e} > tol={q_tol:.3e}"
                                ),
                                cap,
                            );
                            bad_poly = true;
                            break 'hess_check;
                        }
                    }
                }
                if bad_poly {
                    continue;
                }

                // 4) Verify normalized gradient on all free dimensions and record reference-based
                //    bounds `c_free_bound[j]` for the final center-value quantization floor.
                c_free_bound.fill(0.0);
                for j in 0..p {
                    let sj = sol.theta_scale[j];
                    if sj <= 0.0 {
                        continue;
                    }
                    let (mut g_hi, mut g_lo) = (c_vec[j], 0.0f64);
                    let mut free_grad_abs = 0.0f64;
                    for k in 0..p {
                        let q_sym = 0.5 * q_mat[j * p + k] + 0.5 * q_mat[k * p + j];
                        let (pr, er) = empqp_core::eft::two_prod(q_sym, theta_c[k]);
                        let (su, qu) = empqp_core::eft::two_sum(g_hi, pr);
                        g_hi = su;
                        g_lo += qu + er;
                        if sol.theta_scale[k] > 0.0 {
                            free_grad_abs = empqp_core::cpu::fmadd(
                                q_sym.abs(),
                                theta_c[k].abs(),
                                free_grad_abs,
                            );
                        }
                    }
                    let grad_aux = if !g_hi.is_finite() { g_hi } else { g_hi + g_lo };
                    let mut gr_hi = 0.0f64;
                    let mut gr_lo = 0.0f64;
                    let mut grad_abs = 0.0f64;
                    for i in 0..n {
                        let fz_ij = f_z[i * p + j];
                        let fth_ij = raw.f_th[i * p + j];
                        for (u, v) in [(fz_ij, g_z_c[i]), (fth_ij, z[i])] {
                            let (pr, er) = empqp_core::eft::two_prod(u, v);
                            let (sn, q) = empqp_core::eft::two_sum(gr_hi, pr);
                            gr_hi = sn;
                            gr_lo += q + er;
                            grad_abs = empqp_core::cpu::fmadd(u.abs(), v.abs(), grad_abs);
                        }
                    }
                    let grad_ref = if !gr_hi.is_finite() { gr_hi } else { gr_hi + gr_lo };
                    let c_bound_j = grad_ref.abs() + free_grad_abs;
                    c_free_bound[j] = c_bound_j;
                    let c_j_capped = c_vec[j].abs().min(c_bound_j);
                    let grad_aux_abs = c_j_capped + free_grad_abs;
                    let g_diff = ((grad_aux - grad_ref) * sj).abs();
                    let g_tol = 1e-7 * (1.0 + (grad_ref * sj).abs() + grad_abs * sj + v_ref.abs())
                        + 4.0 * f64::EPSILON * grad_aux_abs * sj;
                    if !g_diff.is_finite() || !g_tol.is_finite() || g_diff > g_tol {
                        report.kkt_failures += 1;
                        report.push_reason(
                            format!(
                                "[aux] region {r} value_fn gradient mismatch at dim {j}: diff={g_diff:.3e} > tol={g_tol:.3e}"
                            ),
                            cap,
                        );
                        bad_poly = true;
                        break;
                    }
                }
                if bad_poly {
                    continue;
                }

                // 5) Verify center value using strictly verified free-dimension bounds (immune to
                //    anti-symmetric `val_q` or fixed-dimension `val_q[free, fixed]` tolerance inflation).
                let mut free_poly_abs = 0.0f64;
                for i in 0..p {
                    if sol.theta_scale[i] <= 0.0 {
                        continue;
                    }
                    let c_i_capped = c_vec[i].abs().min(c_free_bound[i]);
                    free_poly_abs =
                        empqp_core::cpu::fmadd(c_i_capped, theta_c[i].abs(), free_poly_abs);
                    let mut qt_abs = 0.0f64;
                    for j in 0..p {
                        if sol.theta_scale[j] <= 0.0 {
                            continue;
                        }
                        let q_sym = 0.5 * q_mat[i * p + j] + 0.5 * q_mat[j * p + i];
                        qt_abs = empqp_core::cpu::fmadd(q_sym.abs(), theta_c[j].abs(), qt_abs);
                    }
                    free_poly_abs =
                        empqp_core::cpu::fmadd(0.5 * theta_c[i].abs(), qt_abs, free_poly_abs);
                }
                let val_d_capped = aux.val_d[r].abs().min(v_ref.abs() + free_poly_abs);
                let val_aux_abs = val_d_capped + free_poly_abs;
                let diff = (v_aux - v_ref).abs();
                let tol = 1e-8 * (1.0 + v_ref.abs()) + 4.0 * f64::EPSILON * val_aux_abs;
                if !diff.is_finite() || !tol.is_finite() || diff > tol {
                    report.kkt_failures += 1;
                    report.push_reason(
                        format!(
                            "[aux] region {r} value_fn mismatch at center: aux={v_aux:.6e} vs raw={v_ref:.6e} (diff={diff:.3e})"
                        ),
                        cap,
                    );
                }
            }
        }
    }

    if aux.has_output_map {
        let ny = aux.ny;
        if ny == 0 {
            record_aux_err(
                report,
                cap,
                "has_output_map is true but ny == 0".to_string(),
            );
        } else {
            let exp_f = nr.checked_mul(ny).and_then(|v| v.checked_mul(p));
            let exp_g = nr.checked_mul(ny);
            if exp_f != Some(aux.out_f.len()) || exp_g != Some(aux.out_g.len()) {
                record_aux_err(
                    report,
                    cap,
                    format!(
                        "output_map lengths (f={}, g={}) mismatch ny={ny}, nr={nr}, p={p}",
                        aux.out_f.len(),
                        aux.out_g.len()
                    ),
                );
            } else if aux.out_f.iter().any(|v| !v.is_finite())
                || aux.out_g.iter().any(|v| !v.is_finite())
            {
                record_aux_err(
                    report,
                    cap,
                    "non-finite value in aux out_f or out_g".to_string(),
                );
            } else if let Some(ref om) = config.expected_output_map {
                if let Err(msg) = om.validate(raw.n) {
                    record_aux_err(report, cap, format!("invalid expected output_map: {msg}"));
                } else if om.ny != ny {
                    record_aux_err(
                        report,
                        cap,
                        format!(
                            "output_map dimension mismatch: solution ny={ny} vs problem ny={}",
                            om.ny
                        ),
                    );
                } else if report.structural_errors == 0 && sol.has_primal_laws() {
                    let n = raw.n;
                    let mut z = vec![0.0f64; n];
                    for r in 0..nr {
                        let theta_c = sol.region_cheb_center(r);
                        let Some((f_z, _g_z)) = sol.region_law(r) else {
                            continue;
                        };
                        if !sol.eval_primal(r, theta_c, &mut z) {
                            continue;
                        }
                        'row_loop: for row in 0..ny {
                            let c_row = &om.c[row * n..(row + 1) * n];
                            let out_idx = r * ny + row;
                            let out_f_row = &aux.out_f[out_idx * p..(out_idx + 1) * p];
                            let out_g_val = aux.out_g[out_idx];

                            let y_aux = eft_affine_eval(out_g_val, out_f_row, theta_c);
                            let y_ref = eft_affine_eval(om.d[row], c_row, &z);
                            let mut y_ref_abs = om.d[row].abs();
                            for k in 0..n {
                                y_ref_abs =
                                    empqp_core::cpu::fmadd(c_row[k].abs(), z[k].abs(), y_ref_abs);
                            }
                            let mut free_y_abs = 0.0f64;
                            for j in 0..p {
                                if sol.theta_scale[j] <= 0.0 {
                                    continue;
                                }
                                free_y_abs = empqp_core::cpu::fmadd(
                                    out_f_row[j].abs(),
                                    theta_c[j].abs(),
                                    free_y_abs,
                                );
                            }
                            let out_g_capped = out_g_val.abs().min(y_ref.abs() + free_y_abs);
                            let y_aux_abs = out_g_capped + free_y_abs;
                            let y_diff = (y_aux - y_ref).abs();
                            let y_tol = 1e-8 * (1.0 + y_ref.abs() + y_ref_abs)
                                + 4.0 * f64::EPSILON * y_aux_abs;
                            if !y_diff.is_finite() || !y_tol.is_finite() || y_diff > y_tol {
                                report.kkt_failures += 1;
                                report.push_reason(
                                    format!(
                                        "[aux] region {r} output_map mismatch at center row {row}: aux={y_aux:.6e} vs ref={y_ref:.6e} (diff={y_diff:.3e})"
                                    ),
                                    cap,
                                );
                                break 'row_loop;
                            }

                            for j in 0..p {
                                let sj = sol.theta_scale[j];
                                if sj <= 0.0 {
                                    continue;
                                }
                                let mut f_hi = 0.0f64;
                                let mut f_lo = 0.0f64;
                                let mut f_abs = 0.0f64;
                                for k in 0..n {
                                    let fz_kj = f_z[k * p + j];
                                    let (pr, er) = empqp_core::eft::two_prod(c_row[k], fz_kj);
                                    let (sn, q) = empqp_core::eft::two_sum(f_hi, pr);
                                    f_hi = sn;
                                    f_lo += q + er;
                                    f_abs = empqp_core::cpu::fmadd(
                                        c_row[k].abs(),
                                        fz_kj.abs(),
                                        f_abs,
                                    );
                                }
                                let f_ref = f_hi + f_lo;
                                let f_diff = ((out_f_row[j] - f_ref) * sj).abs();
                                let f_tol = 1e-7 * (1.0 + (f_ref * sj).abs() + f_abs * sj);
                                if !f_diff.is_finite() || !f_tol.is_finite() || f_diff > f_tol {
                                    report.kkt_failures += 1;
                                    report.push_reason(
                                        format!(
                                            "[aux] region {r} output_map slope mismatch at ({row},{j}): diff={f_diff:.3e} > tol={f_tol:.3e}"
                                        ),
                                        cap,
                                    );
                                    break 'row_loop;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Helper: evaluate original-coordinate primal law `z = F_z theta + g_z` using 106-bit EFT dot
/// and compensated intercept addition (`two_sum(g_z[i], hi) + lo`).
pub(crate) fn eval_law_eft(
    f_z: &[f64],
    g_z: &[f64],
    n: usize,
    p: usize,
    theta: &[f64],
    out: &mut [f64],
) {
    debug_assert_eq!(f_z.len(), n * p);
    debug_assert_eq!(g_z.len(), n);
    debug_assert_eq!(theta.len(), p);
    debug_assert_eq!(out.len(), n);
    for i in 0..n {
        let row = &f_z[i * p..(i + 1) * p];
        out[i] = eft_affine_eval(g_z[i], row, theta);
    }
}
