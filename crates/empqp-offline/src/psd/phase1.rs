//! Phase-1 fast solvers (QR-only pure mpLP & precomputed `(V_H, N_H)` PSD-QP) and Phase-2
//! secondary minimum-L2-norm dual recovery (`mu_{A_0}(theta) >= 0`).

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_sum};
use empqp_core::linalg::{
    pivoted_qr_into, pivoted_qr_or_licq_into, qr_apply_qt, qr_solve_ls_into, PivotedQr,
    RowEquilibratedKktSolver,
};
use empqp_core::problem::NormalizedProblem;

use crate::kkt::overflow_safe_l2;

use super::{
    build_a_nh_qr, factor_active_at_qr, fill_unit_at_cols, lift_psd_z_col, mat_mul_add, mat_t_mul,
    qr_back_sub, qr_forward_sub_rt, PsdPrecomp, PsdScratch,
};

pub(super) enum SolvePhase1 {
    Ok { max_fwd_err: f64, used_eft_ir: bool },
    Licq,
    Infeas,
    NumErr(String),
}

pub(super) fn solve_mplp_fast(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    sc: &mut PsdScratch,
) -> SolvePhase1 {
    let (n_red, k, p_eff) = (prob.n_red, active_ineq.len(), prob.p_eff);
    sc.f_z_red.resize(n_red * p_eff, 0.0);
    sc.g_z_red.resize(n_red, 0.0);
    sc.f_lam.resize(k * p_eff, 0.0);
    sc.g_lam.resize(k, 0.0);
    if k == 0 {
        if !pre.nh_f_is_zero {
            return SolvePhase1::Infeas;
        }
        sc.g_z_red[..n_red].fill(0.0);
        sc.f_z_red[..n_red * p_eff].fill(0.0);
        return SolvePhase1::Ok {
            max_fwd_err: 4e-16,
            used_eft_ir: false,
        };
    }

    let Some(rcond_est) = factor_active_at_qr(prob, pre, active_ineq, sc) else {
        return SolvePhase1::Licq;
    };
    let d_0 = n_red - k;
    let rel_tol = ((n_red as f64) * 1e-13).clamp(1e-12, 1e-11);
    let check_eft = rcond_est < 1e-5;
    let mut max_fwd_err = (((n_red as f64) * 8.0 * f64::EPSILON) / rcond_est.max(1e-14)).max(4e-16);
    let mut used_eft_ir = false;

    sc.qtb.resize(n_red, 0.0);
    sc.vec_n.resize(n_red, 0.0);
    sc.vec_n2.resize(n_red, 0.0);
    sc.vec_k.resize(k, 0.0);
    sc.vec_k2.resize(k, 0.0);
    sc.rhs.resize(k, 0.0);

    // Dual constant + parameter columns with per-column nullspace stationarity tolerance:
    // prevents giant `f` (or `F_th[:, t1]`) from masking suboptimal non-zero nullspace cost in another column.
    for col in 0..=p_eff {
        if col == 0 && pre.f_const_max == 0.0 {
            sc.g_lam[..k].fill(0.0);
            continue;
        }
        if col > 0 && pre.f_th_is_zero {
            sc.f_lam[..k * p_eff].fill(0.0);
            break;
        }
        if col > 0 && pre.f_th_col_max[col - 1] == 0.0 {
            for r in 0..k {
                sc.f_lam[r * p_eff + (col - 1)] = 0.0;
            }
            continue;
        }
        let mut nz = false;
        for i in 0..n_red {
            let v = if col == 0 {
                prob.f_red[i]
            } else {
                prob.f_th_red[i * p_eff + (col - 1)]
            };
            sc.vec_n2[i] = v;
            sc.qtb[i] = -v;
            nz |= v != 0.0;
        }
        if col > 0 && !nz {
            for r in 0..k {
                sc.f_lam[r * p_eff + (col - 1)] = 0.0;
            }
            continue;
        }
        qr_apply_qt(&sc.qr_a, &mut sc.qtb[..n_red]);
        let col_scale = if col == 0 {
            pre.f_const_max
        } else {
            pre.f_th_col_max[col - 1]
        };
        if d_0 > 0
            && col_scale > 0.0
            && sc.qtb[k..n_red]
                .iter()
                .any(|v| v.abs() > rel_tol * col_scale)
        {
            return SolvePhase1::Infeas;
        }
        let out_slice = if col == 0 {
            &mut sc.g_lam[..k]
        } else {
            &mut sc.vec_k2[..k]
        };
        match solve_dual_col_qr_eft(
            prob,
            pre,
            active_ineq,
            &sc.qr_a,
            &sc.vec_n2[..n_red],
            &sc.qtb[..k],
            out_slice,
            &mut sc.vec_n[..n_red],
            &mut sc.vec_k[..k],
            &mut sc.rhs[..k],
            rcond_est,
            check_eft,
            &mut used_eft_ir,
        ) {
            Ok(fe) => max_fwd_err = max_fwd_err.max(fe),
            Err(e) => return SolvePhase1::NumErr(e),
        }
        if col == 0 && pre.f_th_is_zero {
            let dual_neg_tol = (1e2 * max_fwd_err).clamp(1e-13, 1e-10) * pre.f_max.max(1.0);
            for (r, &idx) in active_ineq.iter().enumerate() {
                let ls = sc.g_lam[r] * pre.a_norms[idx];
                if !ls.is_finite() {
                    return SolvePhase1::NumErr("non-finite mpLP constant dual".into());
                }
                if ls < -dual_neg_tol {
                    return SolvePhase1::Infeas;
                }
            }
        } else if col > 0 {
            for r in 0..k {
                sc.f_lam[r * p_eff + (col - 1)] = sc.vec_k2[r];
            }
        }
    }

    // Primal minimum-L2-norm constant + parameter columns:
    for col in 0..=p_eff {
        let mut nz = false;
        for (r, &idx) in active_ineq.iter().enumerate() {
            let bv = if col == 0 {
                prob.b_ineq[idx]
            } else {
                prob.b_th_ineq[idx * p_eff + (col - 1)]
            };
            sc.vec_k[r] = bv;
            nz |= bv != 0.0;
        }
        if !nz {
            if col == 0 {
                sc.g_z_red[..n_red].fill(0.0);
            } else {
                for i in 0..n_red {
                    sc.f_z_red[i * p_eff + (col - 1)] = 0.0;
                }
            }
            continue;
        }
        let out_z = if col == 0 {
            &mut sc.g_z_red[..n_red]
        } else {
            &mut sc.vec_n2[..n_red]
        };
        match solve_primal_min_norm_qr_eft(
            prob,
            pre,
            active_ineq,
            &sc.qr_a,
            &sc.vec_k[..k],
            out_z,
            &mut sc.vec_n[..n_red],
            &mut sc.vec_k2[..k],
            &mut sc.rhs[..k],
            rcond_est,
            check_eft,
            &mut used_eft_ir,
        ) {
            Ok(fe) => max_fwd_err = max_fwd_err.max(fe),
            Err(e) => return SolvePhase1::NumErr(e),
        }
        if col > 0 {
            for i in 0..n_red {
                sc.f_z_red[i * p_eff + (col - 1)] = sc.vec_n2[i];
            }
        }
    }
    SolvePhase1::Ok {
        max_fwd_err,
        used_eft_ir,
    }
}

pub(super) fn solve_psd_fast(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    sc: &mut PsdScratch,
) -> SolvePhase1 {
    let (n_red, k, p_eff) = (prob.n_red, active_ineq.len(), prob.p_eff);
    let (r_h, d_h) = (pre.r_h, pre.d_h);
    sc.f_z_red.resize(n_red * p_eff, 0.0);
    sc.g_z_red.resize(n_red, 0.0);
    sc.f_lam.resize(k * p_eff, 0.0);
    sc.g_lam.resize(k, 0.0);

    if k > 0 && factor_active_at_qr(prob, pre, active_ineq, sc).is_none() {
        return SolvePhase1::Licq;
    }
    let r_n = if d_h == 0 || k == 0 {
        0
    } else {
        build_a_nh_qr(pre, active_ineq, None, &mut sc.b_nh, &mut sc.qr_b)
    };
    let (d_0, r_u) = (d_h - r_n, r_h + r_n);
    let d_kkt = r_u + k;

    if d_0 > 0 && !pre.nh_f_is_zero {
        let rel_tol = ((n_red as f64) * 1e-13).clamp(1e-12, 1e-11);
        sc.vec_dh.resize(d_h, 0.0);
        if pre.nh_f_norm > 0.0
            && !check_nh_stationarity(
                &pre.nh_f,
                r_n,
                &sc.qr_b,
                rel_tol * pre.nh_f_max,
                &mut sc.vec_dh[..d_h],
            )
        {
            return SolvePhase1::Infeas;
        }
        if !pre.f_th_is_zero {
            for t in 0..p_eff {
                if pre.nh_f_th_norms[t] > 0.0
                    && !check_nh_stationarity(
                        &pre.nh_f_th[t * d_h..(t + 1) * d_h],
                        r_n,
                        &sc.qr_b,
                        rel_tol * pre.nh_f_max,
                        &mut sc.vec_dh[..d_h],
                    )
                {
                    return SolvePhase1::Infeas;
                }
            }
        }
    }
    if d_kkt == 0 {
        sc.g_z_red[..n_red].fill(0.0);
        sc.f_z_red[..n_red * p_eff].fill(0.0);
        return SolvePhase1::Ok {
            max_fwd_err: 4e-16,
            used_eft_ir: false,
        };
    }

    let r_b_min = if k > 0 && r_n == k {
        sc.qr_b.qr[(k - 1) * k + (k - 1)].abs()
    } else {
        0.0
    };

    // Exact decoupled 3-step spectral block solve when `ker(H)` is algebraically clean and
    // `A_act * N_H` has full column rank `k`:
    //   1) `R_B (P_B^T D_a lam) = -Q_{B,1}^T N_H^T f_col` (free of `s_H` and `ker(H)` primal `y_N`);
    //   2) `H_{V_H} y_V = -(V_H^T f_col + (A_act V_H)^T (D_a lam)) / s_H`;
    //   3) `R_B^T y_N = P_B^T (D_a^{-1} b_col - (A_act V_H) y_V)`, `z = V_H y_V + N_H Q_{B,1} y_N`.
    // Eliminates both raw `H * (N_H y_N)` cancellation noise and `s_H * ||y_N||` force inflation.
    if pre.has_clean_nullspace && k > 0 && r_n == k && r_b_min > 1e-12 {
        sc.used_decoupled_rn_k = true;
        let h_vh_solver = if r_h > 0 {
            match RowEquilibratedKktSolver::factor(&pre.h_vh, r_h) {
                Ok(s) => Some(s),
                Err(reason) => {
                    return SolvePhase1::NumErr(format!(
                        "PSD spectral H_vh singular/ill-conditioned (r_h={r_h}): {reason}"
                    ));
                }
            }
        } else {
            None
        };
        let r_b_max = sc.qr_b.qr[0].abs();
        let r_b_rcond = if r_b_max > 0.0 && r_b_max.is_finite() {
            (r_b_min / r_b_max).clamp(1e-15, 1.0)
        } else {
            1e-15
        };
        let lam_fwd = (16.0 * ((d_h + k) as f64) * f64::EPSILON / r_b_rcond).min(1.0);

        sc.rhs.resize(r_h.max(1), 0.0);
        sc.sol.resize(r_h.max(1), 0.0);
        sc.eft_ws.resize(4 * r_h.max(1), 0.0);
        sc.vec_n.resize(n_red, 0.0);
        sc.vec_dh.resize(d_h.max(1), 0.0);
        let mut lam_tilde = vec![0.0f64; k];
        let mut lam_perm = vec![0.0f64; k];
        let mut rhs_k = vec![0.0f64; k];
        let mut used_eft_ir = false;
        let mut max_fwd_err = 1e-14_f64;

        for col in 0..=p_eff {
            let (nh_src, nh_nrm) = if col == 0 {
                (&pre.nh_f[..], pre.nh_f_norm)
            } else {
                (
                    &pre.nh_f_th[(col - 1) * d_h..col * d_h],
                    pre.nh_f_th_norms[col - 1],
                )
            };
            let exact_zero_lam = nh_nrm == 0.0;
            if exact_zero_lam {
                lam_tilde.fill(0.0);
            } else {
                sc.vec_dh[..d_h].copy_from_slice(nh_src);
                qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
                for j in 0..k {
                    rhs_k[j] = -sc.vec_dh[j];
                }
                if !qr_back_sub(&sc.qr_b, &rhs_k, &mut lam_perm) {
                    return SolvePhase1::NumErr(
                        "PSD decoupled dual back-substitution failed".into(),
                    );
                }
                for j in 0..k {
                    let v = lam_perm[j];
                    if !v.is_finite() {
                        return SolvePhase1::NumErr("non-finite PSD decoupled dual".into());
                    }
                    lam_tilde[sc.qr_b.perm[j]] = v;
                }
                max_fwd_err = max_fwd_err.max(lam_fwd);
            }

            if r_h > 0 {
                let vh_src = if col == 0 {
                    &pre.vh_f[..]
                } else {
                    &pre.vh_f_th[(col - 1) * r_h..col * r_h]
                };
                let mut vh_nz = false;
                for j in 0..r_h {
                    let mut acc = vh_src[j];
                    for (r, &idx) in active_ineq.iter().enumerate() {
                        acc = fmadd(pre.a_vh[idx * r_h + j], lam_tilde[r], acc);
                    }
                    let v = -acc * pre.inv_s_h;
                    if !v.is_finite() {
                        return SolvePhase1::NumErr("non-finite PSD range RHS".into());
                    }
                    sc.rhs[j] = v;
                    vh_nz |= v != 0.0;
                }
                if !vh_nz {
                    sc.sol[..r_h].fill(0.0);
                } else {
                    let fe = match solve_equil_kkt_cond_eft(
                        h_vh_solver.as_ref().expect("r_h > 0 implies h_vh_solver"),
                        &sc.rhs[..r_h],
                        &mut sc.sol[..r_h],
                        &mut sc.eft_ws,
                        &mut used_eft_ir,
                    ) {
                        Ok(fe) => fe,
                        Err(e) => return SolvePhase1::NumErr(e),
                    };
                    max_fwd_err = max_fwd_err.max(fe);
                    // Spectral range-space quadratic force `s_H * (|H_{V_H}| * |y_V|)_inf`
                    // (algebraically free of `ker(H)` primal components).
                    for i in 0..r_h {
                        let row = &pre.h_vh[i * r_h..(i + 1) * r_h];
                        let mut hv = 0.0f64;
                        for j in 0..r_h {
                            hv = fmadd(row[j].abs(), sc.sol[j].abs(), hv);
                        }
                        sc.hz_force_max = sc.hz_force_max.max(pre.s_h * hv);
                    }
                }
            }

            let mut rhs_n_nz = false;
            for (r, &idx) in active_ineq.iter().enumerate() {
                let bv = if col == 0 {
                    prob.b_ineq[idx]
                } else {
                    prob.b_th_ineq[idx * p_eff + (col - 1)]
                };
                let mut rhs_r = bv / pre.a_norms[idx];
                if r_h > 0 {
                    let av_row = &pre.a_vh[idx * r_h..(idx + 1) * r_h];
                    for j in 0..r_h {
                        rhs_r = fmadd(-av_row[j], sc.sol[j], rhs_r);
                    }
                }
                if !rhs_r.is_finite() {
                    return SolvePhase1::NumErr("non-finite PSD nullspace RHS".into());
                }
                rhs_k[r] = rhs_r;
                rhs_n_nz |= rhs_r != 0.0;
            }

            let z_out = if col == 0 {
                &mut sc.g_z_red[..n_red]
            } else {
                &mut sc.vec_n[..n_red]
            };
            z_out.fill(0.0);
            if r_h > 0 {
                mat_mul_add(&pre.v_h, n_red, r_h, &sc.sol[..r_h], z_out);
            }
            if rhs_n_nz {
                if !qr_forward_sub_rt(&sc.qr_b, &rhs_k, &mut sc.vec_dh[..d_h]) {
                    return SolvePhase1::NumErr(
                        "PSD decoupled nullspace forward-substitution failed".into(),
                    );
                }
                mat_mul_add(&pre.n_h, n_red, d_h, &sc.vec_dh[..d_h], z_out);
            }
            if !z_out.iter().all(|v| v.is_finite()) {
                return SolvePhase1::NumErr("non-finite PSD primal solution".into());
            }

            if col == 0 {
                for (r, &idx) in active_ineq.iter().enumerate() {
                    sc.g_lam[r] = lam_tilde[r] / pre.a_norms[idx];
                }
            } else {
                for i in 0..n_red {
                    sc.f_z_red[i * p_eff + (col - 1)] = sc.vec_n[i];
                }
                for (r, &idx) in active_ineq.iter().enumerate() {
                    sc.f_lam[r * p_eff + (col - 1)] = lam_tilde[r] / pre.a_norms[idx];
                }
            }
        }
        return SolvePhase1::Ok {
            max_fwd_err,
            used_eft_ir,
        };
    }

    // General coupled spectral KKT path: solve in the decoupled `(V_H, N_H)` basis whenever
    // `ker(H)` is algebraically clean so `H` never multiplies `ker(H)` primal coordinates; when
    // `!has_clean_nullspace` (truncated continuous ill-conditioned spectrum) and `d_0 == 0`, solve
    // the exact un-truncated raw KKT system so dropped small positive eigenvalues do not corrupt
    // affine slopes.
    let direct_raw = d_h == 0 || (d_0 == 0 && !pre.has_clean_nullspace);
    let solver = match assemble_and_factor_psd_kkt(pre, active_ineq, direct_raw, r_n, sc) {
        Ok(s) => s,
        Err(e) => return SolvePhase1::NumErr(e),
    };

    sc.rhs.resize(d_kkt, 0.0);
    sc.sol.resize(d_kkt, 0.0);
    sc.eft_ws.resize(4 * d_kkt, 0.0);
    sc.vec_n.resize(n_red, 0.0);
    sc.vec_dh.resize(d_h.max(1), 0.0);
    let mut used_eft_ir = false;
    let mut max_fwd_err = 1e-14_f64;

    for col in 0..=p_eff {
        let mut rhs_nz = col == 0;
        if direct_raw {
            for i in 0..n_red {
                let v = -(if col == 0 {
                    prob.f_red[i]
                } else {
                    prob.f_th_red[i * p_eff + (col - 1)]
                }) * pre.inv_s_h;
                sc.rhs[i] = v;
                rhs_nz |= v != 0.0;
            }
        } else {
            let vh_src = if col == 0 {
                &pre.vh_f[..]
            } else {
                &pre.vh_f_th[(col - 1) * r_h..col * r_h]
            };
            for j in 0..r_h {
                let v = -vh_src[j] * pre.inv_s_h;
                sc.rhs[j] = v;
                rhs_nz |= v != 0.0;
            }
            if r_n > 0 {
                let nh_src = if col == 0 {
                    &pre.nh_f[..]
                } else {
                    &pre.nh_f_th[(col - 1) * d_h..col * d_h]
                };
                sc.vec_dh[..d_h].copy_from_slice(nh_src);
                qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
                for j in 0..r_n {
                    let v = -sc.vec_dh[j] * pre.inv_s_h;
                    sc.rhs[r_h + j] = v;
                    rhs_nz |= v != 0.0;
                }
            }
        }
        for (r, &idx) in active_ineq.iter().enumerate() {
            let bv = if col == 0 {
                prob.b_ineq[idx]
            } else {
                prob.b_th_ineq[idx * p_eff + (col - 1)]
            };
            let v = bv / pre.a_norms[idx];
            sc.rhs[r_u + r] = v;
            rhs_nz |= v != 0.0;
        }
        if col > 0 && !rhs_nz {
            for i in 0..n_red {
                sc.f_z_red[i * p_eff + (col - 1)] = 0.0;
            }
            for r in 0..k {
                sc.f_lam[r * p_eff + (col - 1)] = 0.0;
            }
            continue;
        }
        let fe = match solve_equil_kkt_cond_eft(
            &solver,
            &sc.rhs[..d_kkt],
            &mut sc.sol[..d_kkt],
            &mut sc.eft_ws,
            &mut used_eft_ir,
        ) {
            Ok(fe) => fe,
            Err(e) => return SolvePhase1::NumErr(e),
        };
        max_fwd_err = max_fwd_err.max(fe);
        let z_out = if col == 0 {
            &mut sc.g_z_red[..n_red]
        } else {
            &mut sc.vec_n[..n_red]
        };
        lift_psd_z_col(
            pre,
            direct_raw,
            r_n,
            &sc.qr_b,
            &sc.sol[..r_u],
            &mut sc.vec_dh,
            z_out,
        );
        // Compute quadratic force strictly on `col(H)` in the spectral basis (`s_H * |H_{V_H}| * |y_V|`)
        // so large `ker(H)` primal components never inflate `kkt_force` and swallow genuine duals.
        if direct_raw {
            for i in 0..n_red {
                let row = &prob.h_red[i * n_red..(i + 1) * n_red];
                let mut hz_abs = 0.0f64;
                for j in 0..n_red {
                    hz_abs = fmadd(row[j].abs(), z_out[j].abs(), hz_abs);
                }
                sc.hz_force_max = sc.hz_force_max.max(hz_abs);
            }
        } else {
            for i in 0..r_h {
                let row = &pre.h_vh[i * r_h..(i + 1) * r_h];
                let mut hv = 0.0f64;
                for j in 0..r_h {
                    hv = fmadd(row[j].abs(), sc.sol[j].abs(), hv);
                }
                sc.hz_force_max = sc.hz_force_max.max(pre.s_h * hv);
            }
        }
        if col == 0 {
            for (r, &idx) in active_ineq.iter().enumerate() {
                sc.g_lam[r] = sc.sol[r_u + r] * (pre.s_h / pre.a_norms[idx]);
            }
        } else {
            for i in 0..n_red {
                sc.f_z_red[i * p_eff + (col - 1)] = sc.vec_n[i];
            }
            for (r, &idx) in active_ineq.iter().enumerate() {
                sc.f_lam[r * p_eff + (col - 1)] = sc.sol[r_u + r] * (pre.s_h / pre.a_norms[idx]);
            }
        }
    }
    SolvePhase1::Ok {
        max_fwd_err,
        used_eft_ir,
    }
}

pub(super) fn assemble_and_factor_psd_kkt(
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    direct_raw: bool,
    r_n: usize,
    sc: &mut PsdScratch,
) -> Result<RowEquilibratedKktSolver, String> {
    let (n_red, r_h, d_h, k) = (pre.n_red, pre.r_h, pre.d_h, active_ineq.len());
    let r_u = r_h + r_n;
    let d_kkt = r_u + k;
    sc.kkt_u.resize(d_kkt * d_kkt, 0.0);
    sc.kkt_u[..d_kkt * d_kkt].fill(0.0);
    if direct_raw {
        for i in 0..n_red {
            sc.kkt_u[i * d_kkt..i * d_kkt + n_red]
                .copy_from_slice(&pre.h_scaled[i * n_red..(i + 1) * n_red]);
        }
        for r in 0..k {
            for j in 0..n_red {
                let v = sc.at_norm[j * k + r];
                sc.kkt_u[j * d_kkt + (n_red + r)] = v;
                sc.kkt_u[(n_red + r) * d_kkt + j] = v;
            }
        }
    } else {
        for i in 0..r_h {
            sc.kkt_u[i * d_kkt..i * d_kkt + r_h].copy_from_slice(&pre.h_vh[i * r_h..(i + 1) * r_h]);
        }
        sc.vec_dh.resize(d_h.max(1), 0.0);
        for (r, &idx) in active_ineq.iter().enumerate() {
            let av_row = &pre.a_vh[idx * r_h..(idx + 1) * r_h];
            for j in 0..r_h {
                sc.kkt_u[j * d_kkt + (r_u + r)] = av_row[j];
                sc.kkt_u[(r_u + r) * d_kkt + j] = av_row[j];
            }
            if r_n > 0 {
                sc.vec_dh[..d_h].copy_from_slice(&pre.a_nh[idx * d_h..(idx + 1) * d_h]);
                qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
                for j in 0..r_n {
                    let v = sc.vec_dh[j];
                    sc.kkt_u[(r_h + j) * d_kkt + (r_u + r)] = v;
                    sc.kkt_u[(r_u + r) * d_kkt + (r_h + j)] = v;
                }
            }
        }
    }
    RowEquilibratedKktSolver::factor(&sc.kkt_u[..d_kkt * d_kkt], d_kkt).map_err(|reason| {
        format!("PSD reduced KKT singular/ill-conditioned (r_u={r_u}, k={k}): {reason}")
    })
}

#[inline]
pub(super) fn solve_equil_kkt_cond_eft(
    solver: &RowEquilibratedKktSolver,
    rhs: &[f64],
    out: &mut [f64],
    eft_ws: &mut [f64],
    used_eft_ir: &mut bool,
) -> Result<f64, String> {
    let r0 = solver.solve_with_eft_ir_ws(rhs, out, 0, eft_ws)?;
    let est0 = r0.scaled_residual / solver.rcond.max(1e-14);
    if r0.scaled_residual <= 1e-12 && est0 <= 1e-11 {
        return Ok(est0.max(4e-16));
    }
    *used_eft_ir = true;
    let r1 = solver.solve_with_eft_ir_ws(rhs, out, 4, eft_ws)?;
    if !r1.converged {
        return Err(format!(
            "PSD EFT-IR failed (res={:.3e})",
            r1.scaled_residual
        ));
    }
    Ok(r1.forward_error_bound.max(r1.scaled_residual).max(4e-16))
}

#[inline]
fn check_nh_stationarity(
    nh_vec: &[f64],
    r_n: usize,
    qr_b: &PivotedQr,
    tol: f64,
    buf: &mut [f64],
) -> bool {
    let d_h = nh_vec.len();
    buf.copy_from_slice(nh_vec);
    if r_n > 0 {
        qr_apply_qt(qr_b, buf);
    }
    !buf[r_n..d_h].iter().any(|v| v.abs() > tol)
}

#[allow(clippy::too_many_arguments)]
fn solve_dual_col_qr_eft(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    qr: &PivotedQr,
    c_vec: &[f64],
    qtb_top: &[f64],
    out_lam: &mut [f64],
    res_buf: &mut [f64],
    x_perm: &mut [f64],
    d_buf: &mut [f64],
    rcond_est: f64,
    check_eft: bool,
    used_eft_ir: &mut bool,
) -> Result<f64, String> {
    let (n_red, k) = (prob.n_red, active_ineq.len());
    if !qr_back_sub(qr, qtb_top, x_perm) {
        return Err("singular R in mpLP dual back-substitution".into());
    }
    for i in 0..k {
        let orig_c = qr.perm[i];
        let v = x_perm[i] / pre.a_norms[active_ineq[orig_c]];
        if !v.is_finite() {
            return Err("non-finite mpLP dual multiplier".into());
        }
        out_lam[orig_c] = v;
    }
    let c_inf = c_vec.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    if c_inf == 0.0 {
        out_lam.fill(0.0);
        return Ok(4e-16);
    }
    if !check_eft {
        return Ok((((n_red as f64) * 8.0 * f64::EPSILON) / rcond_est.max(1e-14)).max(4e-16));
    }

    let eval_res = |lam: &[f64], res: &mut [f64], col_a: &mut [f64]| -> (f64, f64) {
        let (mut r_inf, mut mag) = (0.0f64, c_inf);
        for j in 0..n_red {
            for (r, &idx) in active_ineq.iter().enumerate() {
                let a = prob.a_ineq[idx * n_red + j];
                col_a[r] = a;
                mag = mag.max((a * lam[r]).abs());
            }
            let (at_hi, at_lo) = eft_dot(&col_a[..k], &lam[..k]);
            let (s_hi, s_lo) = two_sum(-c_vec[j], -at_hi);
            let rj = s_hi + (s_lo - at_lo);
            res[j] = rj;
            r_inf = r_inf.max(rj.abs());
        }
        (r_inf, mag.max(1e-300))
    };

    let (mut r_inf, mut scale) = eval_res(out_lam, res_buf, d_buf);
    let mut scaled_res = r_inf / scale;
    if scaled_res <= 1e-12 && scaled_res <= 1e-11 * rcond_est {
        return Ok((scaled_res / rcond_est.max(1e-14)).max(4e-16));
    }
    *used_eft_ir = true;
    for _ in 0..3 {
        qr_apply_qt(qr, res_buf);
        if !qr_back_sub(qr, &res_buf[..k], x_perm) {
            return Err("singular R in mpLP dual EFT-IR".into());
        }
        let mut step_inf = 0.0f64;
        for i in 0..k {
            let orig_c = qr.perm[i];
            let dl = x_perm[i] / pre.a_norms[active_ineq[orig_c]];
            if !dl.is_finite() {
                return Err("non-finite mpLP dual EFT-IR step".into());
            }
            out_lam[orig_c] += dl;
            step_inf = step_inf.max((dl * pre.a_norms[active_ineq[orig_c]]).abs());
        }
        (r_inf, scale) = eval_res(out_lam, res_buf, d_buf);
        scaled_res = r_inf / scale;
        if scaled_res <= 1e-13 || step_inf <= 1e-15 * scale {
            break;
        }
    }
    if !scaled_res.is_finite() || scaled_res > 1e-9 {
        return Err(format!("mpLP dual EFT-IR failed (res={scaled_res:.3e})"));
    }
    Ok((scaled_res / rcond_est.max(1e-14)).max(4e-16))
}

#[allow(clippy::too_many_arguments)]
fn solve_primal_min_norm_qr_eft(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    qr: &PivotedQr,
    b_vec: &[f64],
    out_z: &mut [f64],
    dz_buf: &mut [f64],
    res_k: &mut [f64],
    scaled_k: &mut [f64],
    rcond_est: f64,
    check_eft: bool,
    used_eft_ir: &mut bool,
) -> Result<f64, String> {
    let n_red = prob.n_red;
    for (r, &idx) in active_ineq.iter().enumerate() {
        scaled_k[r] = b_vec[r] / pre.a_norms[idx];
    }
    if !qr_forward_sub_rt(qr, scaled_k, out_z) || !out_z.iter().all(|v| v.is_finite()) {
        return Err("singular R^T or non-finite mpLP primal solution".into());
    }
    if !check_eft {
        return Ok((((n_red as f64) * 8.0 * f64::EPSILON) / rcond_est.max(1e-14)).max(4e-16));
    }

    let z_l2 = overflow_safe_l2(out_z);
    let eval_res = |z: &[f64], res: &mut [f64]| -> f64 {
        let mut max_rel = 0.0f64;
        for (r, &idx) in active_ineq.iter().enumerate() {
            let (az_hi, az_lo) = eft_dot(&prob.a_ineq[idx * n_red..(idx + 1) * n_red], z);
            let (s_hi, s_lo) = two_sum(b_vec[r], -az_hi);
            let rr = s_hi + (s_lo - az_lo);
            res[r] = rr;
            let row_sc = b_vec[r].abs() + pre.a_norms[idx] * z_l2;
            if row_sc > 0.0 {
                max_rel = max_rel.max(rr.abs() / row_sc);
            }
        }
        max_rel
    };

    let mut scaled_res = eval_res(out_z, res_k);
    if scaled_res <= 1e-12 && scaled_res <= 1e-11 * rcond_est {
        return Ok((scaled_res / rcond_est.max(1e-14)).max(4e-16));
    }
    *used_eft_ir = true;
    for _ in 0..3 {
        for (r, &idx) in active_ineq.iter().enumerate() {
            scaled_k[r] = res_k[r] / pre.a_norms[idx];
        }
        if !qr_forward_sub_rt(qr, scaled_k, dz_buf) {
            return Err("singular R^T in mpLP primal EFT-IR".into());
        }
        let mut dz_inf = 0.0f64;
        for i in 0..n_red {
            if !dz_buf[i].is_finite() {
                return Err("non-finite mpLP primal EFT-IR step".into());
            }
            out_z[i] += dz_buf[i];
            dz_inf = dz_inf.max(dz_buf[i].abs());
        }
        scaled_res = eval_res(out_z, res_k);
        if scaled_res <= 1e-13 || dz_inf <= 1e-15 * z_l2.max(1.0) {
            break;
        }
    }
    if !scaled_res.is_finite() || scaled_res > 1e-9 {
        return Err(format!("mpLP primal EFT-IR failed (res={scaled_res:.3e})"));
    }
    Ok((scaled_res / rcond_est.max(1e-14)).max(4e-16))
}

// ---------------------------------------------------------------------------
// Phase-2 Secondary Minimum-L2-Norm Duals (`mu_{A_0}(theta) >= 0`)
// ---------------------------------------------------------------------------

pub(super) enum SecDualStatus {
    Ok,
    Infeas,
    NumErr(String),
}

pub(super) fn build_q_sec_basis(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    pos_ineq: &[usize],
    sc: &mut PsdScratch,
) -> (usize, usize) {
    let (n_red, k_pos) = (prob.n_red, pos_ineq.len());
    if pre.is_lp {
        if k_pos == 0 {
            return (n_red, 0);
        }
        fill_unit_at_cols(prob, pre, pos_ineq, &mut sc.sec_mat);
        pivoted_qr_into(
            &sc.sec_mat[..n_red * k_pos],
            n_red,
            k_pos,
            1e-12,
            &mut sc.qr_pos,
        );
        (n_red - sc.qr_pos.rank, sc.qr_pos.rank)
    } else {
        if pre.d_h == 0 || k_pos == 0 {
            return (pre.d_h, 0);
        }
        let r = build_a_nh_qr(pre, pos_ineq, None, &mut sc.sec_mat, &mut sc.qr_pos);
        (pre.d_h - r, r)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn project_onto_q_sec(
    pre: &PsdPrecomp,
    qr_pos: &PivotedQr,
    k_pos: usize,
    r_pos_eff: usize,
    d_sec: usize,
    v: &[f64],
    tmp_n: &mut [f64],
    tmp_dh: &mut [f64],
    out: &mut [f64],
) {
    if pre.is_lp {
        tmp_n[..pre.n_red].copy_from_slice(&v[..pre.n_red]);
        if k_pos > 0 {
            qr_apply_qt(qr_pos, &mut tmp_n[..pre.n_red]);
        }
        out[..d_sec].copy_from_slice(&tmp_n[r_pos_eff..pre.n_red]);
    } else {
        mat_t_mul(
            &pre.n_h,
            pre.n_red,
            pre.d_h,
            &v[..pre.n_red],
            &mut tmp_dh[..pre.d_h],
        );
        if k_pos > 0 {
            qr_apply_qt(qr_pos, &mut tmp_dh[..pre.d_h]);
        }
        out[..d_sec].copy_from_slice(&tmp_dh[r_pos_eff..pre.d_h]);
    }
}

pub(super) fn compute_secondary_duals_fast(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    sc: &mut PsdScratch,
) -> SecDualStatus {
    let (n_red, p_eff, k_pos, k0) = (
        prob.n_red,
        prob.p_eff,
        sc.a_pos_pos.len(),
        sc.a_zero_pos.len(),
    );
    let mut pos_stack = [0usize; 64];
    let mut pos_heap = Vec::new();
    let pos_ineq: &[usize] = if k_pos <= 64 {
        for (i, &r) in sc.a_pos_pos.iter().enumerate() {
            pos_stack[i] = active_ineq[r];
        }
        &pos_stack[..k_pos]
    } else {
        pos_heap.extend(sc.a_pos_pos.iter().map(|&r| active_ineq[r]));
        &pos_heap[..]
    };
    let (d_sec, r_pos_eff) = build_q_sec_basis(prob, pre, pos_ineq, sc);
    sc.sec_d = d_sec;
    sc.sec_r_pos_eff = r_pos_eff;
    sc.sec_k_pos = k_pos;
    if d_sec < k0 {
        return SecDualStatus::Infeas;
    }

    sc.m_sec.resize(d_sec * k0, 0.0);
    sc.col_norms.resize(k0, 0.0);
    sc.vec_n.resize(n_red, 0.0);
    sc.vec_n2.resize(n_red, 0.0);
    sc.vec_dh.resize(pre.d_h.max(1), 0.0);
    sc.qtb.resize(d_sec, 0.0);
    for (c, &r_pos) in sc.a_zero_pos.iter().enumerate() {
        let idx = active_ineq[r_pos];
        project_onto_q_sec(
            pre,
            &sc.qr_pos,
            k_pos,
            r_pos_eff,
            d_sec,
            &prob.a_ineq[idx * n_red..(idx + 1) * n_red],
            &mut sc.vec_n,
            &mut sc.vec_dh,
            &mut sc.qtb[..d_sec],
        );
        let nrm = overflow_safe_l2(&sc.qtb[..d_sec]);
        if !nrm.is_finite() || !(nrm > 1e-12 * pre.a_norms[idx]) {
            return SecDualStatus::Infeas;
        }
        sc.col_norms[c] = nrm;
        let inv = 1.0 / nrm;
        for q_i in 0..d_sec {
            sc.m_sec[q_i * k0 + c] = if inv.is_finite() {
                sc.qtb[q_i] * inv
            } else {
                sc.qtb[q_i] / nrm
            };
        }
    }
    if !pivoted_qr_or_licq_into(
        &sc.m_sec[..d_sec * k0],
        d_sec,
        k0,
        1e-12,
        1e-12,
        &mut sc.qr_sec,
    ) {
        return SecDualStatus::Infeas;
    }

    sc.sec_dual_pos.extend_from_slice(&sc.a_zero_pos);
    sc.sec_dual_g.resize(k0, 0.0);
    sc.sec_dual_f.resize(k0 * p_eff, 0.0);
    sc.sec_dual_scale.resize(k0, 0.0);
    sc.vec_k.resize(k0, 0.0);
    sc.vec_k2.resize(d_sec, 0.0);

    let mut z_q_mag = 0.0f64;
    for col in 0..=p_eff {
        let src: &[f64] = if col == 0 {
            &sc.g_z_red[..n_red]
        } else {
            for j in 0..n_red {
                sc.vec_n2[j] = sc.f_z_red[j * p_eff + (col - 1)];
            }
            &sc.vec_n2[..n_red]
        };
        project_onto_q_sec(
            pre,
            &sc.qr_pos,
            k_pos,
            r_pos_eff,
            d_sec,
            src,
            &mut sc.vec_n,
            &mut sc.vec_dh,
            &mut sc.qtb[..d_sec],
        );
        let col_mag = overflow_safe_l2(&sc.qtb[..d_sec]);
        z_q_mag += col_mag;
        if col > 0 && col_mag == 0.0 {
            for c in 0..k0 {
                sc.sec_dual_f[c * p_eff + (col - 1)] = 0.0;
            }
            continue;
        }
        for v in &mut sc.qtb[..d_sec] {
            *v = -*v;
        }
        if qr_solve_ls_into(
            &sc.qr_sec,
            &sc.qtb[..d_sec],
            &mut sc.vec_k[..k0],
            &mut sc.vec_k2[..d_sec],
        )
        .is_err()
        {
            return SecDualStatus::NumErr("secondary min-norm QR solve failed".into());
        }
        for c in 0..k0 {
            let v = sc.vec_k[c] / sc.col_norms[c];
            if col == 0 {
                sc.sec_dual_g[c] = v;
            } else {
                sc.sec_dual_f[c * p_eff + (col - 1)] = v;
            }
        }
    }
    for c in 0..k0 {
        sc.sec_dual_scale[c] = z_q_mag / sc.col_norms[c];
    }
    SecDualStatus::Ok
}
