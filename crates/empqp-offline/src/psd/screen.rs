//! Parent-QR `O(n^2)` Simplex pivot / LICQ / certified-Farkas drop screen and Primal Simplex 1D
//! flat-face edge-ray entering-constraint finder for PSD-QP and pure mpLP facet expansion.

use std::sync::Arc;

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_sum};
use empqp_core::linalg::{pivoted_qr_or_licq_into, qr_apply_qt};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::graph_expand::collinear_eq_ok;
use crate::kkt::{overflow_safe_l2, KktSystem, ProblemKktPrecomp};
use crate::kkt_rank1::SmallDrops;

use super::{
    build_a_nh_qr, dot_f64, fill_unit_at_cols, mat_mul_add, qr_apply_q, qr_back_sub,
    qr_forward_sub_rt, with_psd_state, PsdPrecomp, PsdScratch,
};

pub(crate) enum PsdDropScreen {
    Screened { pruned: usize },
    FarkasOuterBoundary,
    Unscreened,
}

fn ensure_parent_qr(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    cur_key: &ActiveSetKey,
    active_ineq: &[usize],
    sc: &mut PsdScratch,
) -> Option<f64> {
    let (n_red, k) = (prob.n_red, active_ineq.len());
    if sc.parent_key.as_ref() != Some(cur_key) {
        sc.parent_active.clear();
        sc.parent_active.extend_from_slice(active_ineq);
        if !fill_unit_at_cols(prob, pre, &sc.parent_active, &mut sc.at_norm)
            || !pivoted_qr_or_licq_into(
                &sc.at_norm[..n_red * k],
                n_red,
                k,
                1e-12,
                1e-12,
                &mut sc.parent_qr,
            )
        {
            sc.parent_key = None;
            return None;
        }
        let r00 = sc.parent_qr.qr[0].abs();
        let r_last = sc.parent_qr.qr[(k - 1) * k + (k - 1)].abs();
        sc.parent_rcond = if r00 > 0.0 { r_last / r00 } else { 0.0 };
        sc.parent_key = Some(cur_key.clone());
    }
    sc.parent_rcond.is_finite().then_some(sc.parent_rcond)
}

/// Exact `O(n^2)` Simplex pivot, stationarity, LICQ, and certified 106-bit Farkas screen for
/// `1 <= |A| <= n_red` PSD/mpLP 1-exchanges using a cached parent QR factor.
pub(crate) fn screen_psd_inactive_drops(
    prob: &NormalizedProblem<'_>,
    pre_arc: &Arc<ProblemKktPrecomp>,
    cur_key: &ActiveSetKey,
    sys: &KktSystem,
    add_c: usize,
    drops: &mut SmallDrops,
) -> PsdDropScreen {
    let (n_red, k) = (prob.n_red, cur_key.len());
    if n_red == 0 || k == 0 || k > n_red || sys.active_ineq.len() != k || add_c >= prob.m_ineq {
        return PsdDropScreen::Unscreened;
    }

    with_psd_state(prob, pre_arc, |pre, sc| {
        let a_add_nrm = pre.a_norms[add_c];
        if !a_add_nrm.is_finite() || !(a_add_nrm > 0.0) {
            return PsdDropScreen::Unscreened;
        }
        let Some(rcond) = ensure_parent_qr(prob, pre, cur_key, &sys.active_ineq, sc) else {
            return PsdDropScreen::Unscreened;
        };
        if rcond < 1e-10 {
            return PsdDropScreen::Unscreened;
        }

        sc.qtb.resize(n_red, 0.0);
        let add_row = &prob.a_ineq[add_c * n_red..(add_c + 1) * n_red];
        for i in 0..n_red {
            sc.qtb[i] = add_row[i] / a_add_nrm;
        }
        qr_apply_qt(&sc.parent_qr, &mut sc.qtb[..n_red]);

        let use_ratio =
            pre.is_lp
                && pre.f_th_is_zero
                && sys.g_lam.len() == k
                && sys.g_lam.iter().enumerate().all(|(r, &gl)| {
                    gl * pre.a_norms[sys.active_ineq[r]] > 1e-10 * pre.f_max.max(1.0)
                });

        let orth_norm = if k < n_red {
            overflow_safe_l2(&sc.qtb[k..n_red])
        } else {
            0.0
        };
        if !orth_norm.is_finite() {
            return PsdDropScreen::Unscreened;
        }
        if k < n_red {
            if orth_norm > 1e-9 {
                return if use_ratio {
                    drops.clear();
                    PsdDropScreen::Screened { pruned: k }
                } else {
                    PsdDropScreen::Unscreened
                };
            }
            // Conservative `(1e-13, 1e-9]` gray zone: almost-collinear rows must NOT be treated as
            // in `rowspan(A_B)` (prevents false LICQ pruning or bogus Farkas certificates).
            if orth_norm > 1e-13 {
                return PsdDropScreen::Unscreened;
            }
        }

        sc.vec_k.resize(k, 0.0);
        if !qr_back_sub(&sc.parent_qr, &sc.qtb[..k], &mut sc.vec_k[..k]) {
            return PsdDropScreen::Unscreened;
        }
        sc.vec_k2.resize(k, 0.0);
        let mut alpha_inf = 0.0f64;
        for i in 0..k {
            let v = sc.vec_k[i];
            if !v.is_finite() {
                return PsdDropScreen::Unscreened;
            }
            sc.vec_k2[sc.parent_qr.perm[i]] = v;
            alpha_inf = alpha_inf.max(v.abs());
        }
        if !(alpha_inf > 0.0) {
            return PsdDropScreen::Unscreened;
        }

        // Strict LICQ threshold capped at `1e-12 * alpha_inf`.
        let licq_tol = 1e-12 * alpha_inf;
        drops.clear();
        if !use_ratio {
            let mut pruned = 0usize;
            for (pos, &d) in sc.parent_active.iter().enumerate() {
                if sc.vec_k2[pos].abs() > licq_tol {
                    drops.push(d);
                } else {
                    pruned += 1;
                }
            }
            return PsdDropScreen::Screened { pruned };
        }

        let lam_scale = pre.f_max.max(1.0);
        let pos_tol = (1e-12 / rcond.max(1e-10)).min(1e-11) * alpha_inf;
        let mut min_ratio = f64::INFINITY;
        let mut any_pos_tol = false;
        let mut all_nonpos_strict = true;
        for (pos, &d) in sc.parent_active.iter().enumerate() {
            let a = sc.vec_k2[pos];
            if a > 0.0 {
                all_nonpos_strict = false;
            }
            if a > pos_tol {
                any_pos_tol = true;
                min_ratio = min_ratio.min((sys.g_lam[pos] * pre.a_norms[d]).max(0.0) / a);
            }
        }
        if !any_pos_tol {
            // Only emit certified `FarkasOuterBoundary` when ALL 3 hard proofs pass:
            // (1) certified equality quality, (2) `k == n_red || orth_norm <= 1e-13`,
            // (3) strictly `alpha_r <= 0` for all `r` AND 106-bit `eft_dot` cone residual <= 1e-13!
            let eq_ok =
                collinear_eq_ok(prob, pre_arc) && (prob.rank_eq == 0 || prob.max_rhs_ratio <= 1e8);
            if eq_ok && all_nonpos_strict && (k == n_red || orth_norm <= 1e-13) {
                sc.rhs.resize(k, 0.0);
                for pos in 0..k {
                    sc.rhs[pos] = -sc.vec_k2[pos]; // >= 0.0 strictly
                }
                sc.vec_n.resize(n_red, 0.0);
                for j in 0..n_red {
                    for (pos, &d) in sc.parent_active.iter().enumerate() {
                        sc.vec_k[pos] = prob.a_ineq[d * n_red + j] / pre.a_norms[d];
                    }
                    let (hi, lo) = eft_dot(&sc.vec_k[..k], &sc.rhs[..k]);
                    let (shi, slo) = two_sum(hi, add_row[j] / a_add_nrm);
                    sc.vec_n[j] = shi + (slo + lo);
                }
                let farkas_res = overflow_safe_l2(&sc.vec_n[..n_red]);
                if farkas_res.is_finite() && farkas_res <= 1e-13 {
                    return PsdDropScreen::FarkasOuterBoundary;
                }
            }
            // Fail closed: keep any strictly positive `alpha_r > 0` drops or fall back to `Unscreened`.
            for (pos, &d) in sc.parent_active.iter().enumerate() {
                if sc.vec_k2[pos] > 0.0 {
                    drops.push(d);
                }
            }
            return if drops.is_empty() {
                PsdDropScreen::Unscreened
            } else {
                PsdDropScreen::Screened {
                    pruned: k - drops.len(),
                }
            };
        }

        let ratio_tol = min_ratio * 1e-7 + 1e-9 * lam_scale / alpha_inf;
        let mut pruned = 0usize;
        for (pos, &d) in sc.parent_active.iter().enumerate() {
            let a = sc.vec_k2[pos];
            let tl = (sys.g_lam[pos] * pre.a_norms[d]).max(0.0);
            if (a > pos_tol && (tl / a) <= min_ratio + ratio_tol)
                || (a.abs() > pos_tol && tl <= 1e-10 * lam_scale)
            {
                drops.push(d);
            } else {
                pruned += 1;
            }
        }
        PsdDropScreen::Screened { pruned }
    })
}

/// Exact Primal Simplex 1D flat-face edge-ray entering-constraint finder for `RowKind::Dual(drop_d)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_psd_dual_drop_entering(
    prob: &NormalizedProblem<'_>,
    pre_arc: &Arc<ProblemKktPrecomp>,
    cur_key: &ActiveSetKey,
    sys: &KktSystem,
    drop_d: usize,
    z_red_f: &[f64],
    tf: &[f64],
    out_cands: &mut Vec<usize>,
) {
    out_cands.clear();
    let (n_red, m_ineq, p_eff) = (prob.n_red, prob.m_ineq, prob.p_eff);
    let k = sys.active_ineq.len();
    if n_red == 0 || k == 0 || z_red_f.len() != n_red || tf.len() != p_eff {
        return;
    }
    let Some(drop_pos) = sys.active_ineq.iter().position(|&x| x == drop_d) else {
        return;
    };

    with_psd_state(prob, pre_arc, |pre, sc| {
        sc.vec_n.resize(n_red, 0.0);
        if pre.is_lp {
            let Some(rcond) = ensure_parent_qr(prob, pre, cur_key, &sys.active_ineq, sc) else {
                return;
            };
            if rcond < 1e-11 {
                return;
            }
            sc.vec_k.resize(k, 0.0);
            sc.vec_k[..k].fill(0.0);
            sc.vec_k[drop_pos] = -1.0;
            if !qr_forward_sub_rt(&sc.parent_qr, &sc.vec_k[..k], &mut sc.vec_n[..n_red]) {
                return;
            }
        } else {
            let d_h = pre.d_h;
            if d_h == 0 || pre.a_nh_norm[drop_d] <= 1e-12 {
                return;
            }
            let r_b = build_a_nh_qr(
                pre,
                &sys.active_ineq,
                Some(drop_d),
                &mut sc.b_nh,
                &mut sc.qr_b,
            );
            if r_b >= d_h {
                return;
            }
            sc.vec_dh.resize(d_h, 0.0);
            sc.vec_dh[..d_h].copy_from_slice(&pre.a_nh[drop_d * d_h..(drop_d + 1) * d_h]);
            if k > 1 {
                qr_apply_qt(&sc.qr_b, &mut sc.vec_dh[..d_h]);
            }
            sc.vec_dh[..r_b].fill(0.0);
            let mut nn2 = 0.0f64;
            for v in &mut sc.vec_dh[r_b..d_h] {
                *v = -*v;
                nn2 = fmadd(*v, *v, nn2);
            }
            if !nn2.is_finite() || nn2 <= 1e-22 {
                return;
            }
            if k > 1 {
                qr_apply_q(&sc.qr_b, &mut sc.vec_dh[..d_h]);
            }
            sc.vec_n[..n_red].fill(0.0);
            mat_mul_add(
                &pre.n_h,
                n_red,
                d_h,
                &sc.vec_dh[..d_h],
                &mut sc.vec_n[..n_red],
            );
        }

        let v_nrm = overflow_safe_l2(&sc.vec_n[..n_red]);
        if !v_nrm.is_finite() || !(v_nrm > 1e-14) {
            return;
        }
        let mut hits: Vec<(f64, usize)> = Vec::new();
        let mut t_min = f64::INFINITY;
        for i in 0..m_ineq {
            if cur_key.contains(i) || !pre.a_norms[i].is_finite() || !(pre.a_norms[i] > 1e-14) {
                continue;
            }
            let a_row = &prob.a_ineq[i * n_red..(i + 1) * n_red];
            let denom = dot_f64(a_row, &sc.vec_n[..n_red]);
            if !(denom > 1e-11 * pre.a_norms[i] * v_nrm) {
                continue;
            }
            let rhs = prob.b_ineq[i] + dot_f64(&prob.b_th_ineq[i * p_eff..(i + 1) * p_eff], tf);
            let t_hit = (rhs - dot_f64(a_row, z_red_f)).max(0.0) / denom;
            if t_hit.is_finite() {
                t_min = t_min.min(t_hit);
                hits.push((t_hit, i));
            }
        }
        if !t_min.is_finite() {
            return;
        }
        let tol = 1e-7 * (1.0 + t_min);
        hits.retain(|&(t, _)| t <= t_min + tol);
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        if hits.len() <= 8 {
            out_cands.extend(hits.iter().map(|&(_, i)| i));
        } else {
            select_psd_entering_hits(prob, &pre.a_norms, &hits, out_cands);
        }
    });
}

#[cold]
#[inline(never)]
fn select_psd_entering_hits(
    prob: &NormalizedProblem<'_>,
    a_norms: &[f64],
    hits: &[(f64, usize)],
    out_cands: &mut Vec<usize>,
) {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let mut picked = [0usize; 12];
    let mut n_picked = 0usize;
    let mut distinct_a = 0usize;
    // Pass 1: preserve exact original order up to 8 candidates while skipping positively
    // collinear replicas that share the same `(a_ineq, b_th_ineq)` parametric direction.
    for &(_, i) in hits {
        let a_i = &prob.a_ineq[i * n_red..(i + 1) * n_red];
        let bt_i = &prob.b_th_ineq[i * p_eff..(i + 1) * p_eff];
        let n_i = a_norms[i];
        let mut is_par_a = false;
        let mut is_joint_par = false;
        for &p in &picked[..n_picked] {
            let a_p = &prob.a_ineq[p * n_red..(p + 1) * n_red];
            let n_p = a_norms[p];
            if dot_f64(a_i, a_p) > (1.0 - 1e-10) * n_i * n_p {
                is_par_a = true;
                let scale = n_i / n_p;
                let bt_p = &prob.b_th_ineq[p * p_eff..(p + 1) * p_eff];
                let mut diff2 = 0.0f64;
                let mut ref2 = 0.0f64;
                for t in 0..p_eff {
                    let d = bt_i[t] - scale * bt_p[t];
                    diff2 = fmadd(d, d, diff2);
                    ref2 = fmadd(bt_i[t], bt_i[t], ref2);
                }
                if diff2 <= 1e-12 * (1.0 + ref2) {
                    is_joint_par = true;
                    break;
                }
            }
        }
        if !is_joint_par {
            picked[n_picked] = i;
            n_picked += 1;
            if !is_par_a {
                distinct_a += 1;
            }
            if n_picked == 8 {
                break;
            }
        }
    }
    // Pass 2: if Pass 1 hit 8 candidates with fewer than 8 distinct `a_ineq` normal directions,
    // append up to 4 additional distinct-direction candidates from the tail without perturbing
    // the exact head ordering.
    if n_picked == 8 && distinct_a < 8 {
        for &(_, i) in hits {
            if picked[..n_picked].contains(&i) {
                continue;
            }
            let a_i = &prob.a_ineq[i * n_red..(i + 1) * n_red];
            let n_i = a_norms[i];
            let is_par_a = picked[..n_picked].iter().any(|&p| {
                let a_p = &prob.a_ineq[p * n_red..(p + 1) * n_red];
                dot_f64(a_i, a_p) > (1.0 - 1e-10) * n_i * a_norms[p]
            });
            if !is_par_a {
                picked[n_picked] = i;
                n_picked += 1;
                if n_picked == picked.len() {
                    break;
                }
            }
        }
    }
    out_cands.extend_from_slice(&picked[..n_picked]);
}
