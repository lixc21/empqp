//! Positive-semidefinite (PSD) mpQP and pure mpLP two-phase minimum-L2-norm active-set engine.
//!
//! # Architectural Boundary
//! Evaluates candidate active sets for `ProblemClass::PositiveSemidefiniteQp` and
//! `ProblemClass::LinearProgram` via exact two-phase canonical minimum-Euclidean-norm selection:
//! 1. Phase 1 optimality over `min 0.5 z^T H_red z + (f_red + F_th_red theta)^T z` s.t. `A z <= b + B_th theta`;
//! 2. Phase 2 unique minimum-L2-norm selection `min 0.5 ||z||_2^2` on the flat Phase-1 optimal face
//!    `ker([H_red; A_+])`, enforcing exact secondary dual feasibility `mu_{A_0}(theta) >= 0`;
//! 3. Deterministic dual-lexicographic canonical basis selection (`w_j - a_j^T u >= 0`) on both
//!    primary (`A_+`) and secondary (`A_0` inside `Q_sec`) primal-degenerate active sets, guaranteeing
//!    zero overlap and thread-order-independent `1T == MT == Scalar` determinism.
//!
//! # Submodules
//! - `phase1`: QR-only pure mpLP & precomputed `(V_H, N_H)` PSD-QP solvers + secondary min-norm duals;
//! - `polish`: export-time ball/KKT certification, Primal Active-Set multiscale seed polish, and
//!   unified subspace `w`-canonical dual LP;
//! - `screen`: parent-QR Simplex pivot/LICQ/certified-Farkas screen and 1D flat-face edge-ray finder.

mod phase1;
mod polish;
mod screen;

use std::cell::RefCell;
use std::sync::{Arc, Weak};

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_sum};
use empqp_core::linalg::{
    jacobi_svd, pivoted_qr_into, pivoted_qr_or_licq_into, qr_apply_qt, PivotedQr,
};
use empqp_core::lp::{
    solve_chebyshev_ball_lp, CenterVec, ChebLpResult, ChebStatus, DualSimplexLp, LpCert,
};
use empqp_core::lp_f32::solve_chebyshev_ball_lp_fast;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{ActiveSetKey, ProblemClass};

use crate::kkt::{
    append_domain_rows, overflow_safe_l2, CachedTier1Factor, KktEvalResult, KktSystem,
    KktWorkspace, ProblemKktPrecomp, RowKind,
};
use crate::prof::{PhaseBucket, PhaseProfiler};

use phase1::{
    compute_secondary_duals_fast, project_onto_q_sec, solve_mplp_fast, solve_psd_fast,
    SecDualStatus, SolvePhase1,
};
use polish::{identify_secondary_min_norm_red, solve_w_canonical_dual_lp};

#[cfg(test)]
pub(crate) use polish::psd_ball_dual_fast_ok;
pub(crate) use polish::{certify_psd_region_for_export, extract_canonical_psd_keys_from_online};
pub(crate) use screen::{find_psd_dual_drop_entering, screen_psd_inactive_drops, PsdDropScreen};

// ---------------------------------------------------------------------------
// 1. Per-Problem Spectral Precomputation & Thread-Local Zero-Alloc Scratch
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
pub(super) struct DroppedInqRow {
    pub(super) a_red: Vec<f64>,
    pub(super) a_red_err_l2: f64,
    pub(super) u_th: Vec<f64>,
    pub(super) u_th_err_l2: f64,
    pub(super) b_lo: f64,
}

#[derive(Default)]
pub(super) struct PsdPrecomp {
    pub(super) is_lp: bool,
    pub(super) n_red: usize,
    pub(super) m_ineq: usize,
    pub(super) p_eff: usize,
    pub(super) a_norms: Vec<f64>,
    pub(super) f_const_max: f64,
    pub(super) f_th_col_max: Vec<f64>,
    pub(super) f_max: f64,
    pub(super) f_th_is_zero: bool,
    pub(super) s_h: f64,
    pub(super) inv_s_h: f64,
    pub(super) h_scaled: Vec<f64>,
    pub(super) r_h: usize,
    pub(super) d_h: usize,
    /// True when `ker(H_red)` is algebraically clean (no continuous ill-conditioned spectrum
    /// cut off at `tol_h * s0`, so dropping `H_red * N_H` incurs zero macro stationarity error).
    pub(super) has_clean_nullspace: bool,
    pub(super) v_h: Vec<f64>,
    pub(super) n_h: Vec<f64>,
    pub(super) h_vh: Vec<f64>,
    pub(super) a_vh: Vec<f64>,
    pub(super) a_nh: Vec<f64>,
    pub(super) a_vh_norm: Vec<f64>,
    pub(super) a_nh_norm: Vec<f64>,
    pub(super) vh_f: Vec<f64>,
    pub(super) vh_f_th: Vec<f64>,
    pub(super) nh_f: Vec<f64>,
    pub(super) nh_f_th: Vec<f64>,
    pub(super) nh_f_norm: f64,
    pub(super) nh_f_th_norms: Vec<f64>,
    pub(super) nh_f_max: f64,
    pub(super) nh_f_is_zero: bool,
    pub(super) dropped_ineq_rows: Vec<DroppedInqRow>,
    pub(super) dropped_ineq_rows_valid: bool,
}

impl PsdPrecomp {
    fn build(prob: &NormalizedProblem<'_>) -> Self {
        let (n_red, m_ineq, p_eff) = (prob.n_red, prob.m_ineq, prob.p_eff);
        let a_norms: Vec<f64> = (0..m_ineq)
            .map(|i| overflow_safe_l2(&prob.a_ineq[i * n_red..(i + 1) * n_red]))
            .collect();
        let f_const_max = prob.f_red.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let f_th_col_max: Vec<f64> = (0..p_eff)
            .map(|t| (0..n_red).fold(0.0f64, |a, i| a.max(prob.f_th_red[i * p_eff + t].abs())))
            .collect();
        let f_th_max = f_th_col_max.iter().copied().fold(0.0f64, f64::max);
        let f_max = f_const_max.max(f_th_max);
        let f_th_is_zero = f_th_max == 0.0;

        // Elementwise pre-cancellation linear cost scale vectors in reduced coordinates:
        // tracks shifted-box `|f| + |F_th||theta_center|` and equality-elimination `|Q_2|^T(|H||z_0| + |f|)`
        // per column and per coordinate without cross-block or cross-column contamination.
        let mut f_const_red_abs: Vec<f64> = prob.f_red.iter().map(|v| v.abs()).collect();
        let mut f_th_red_abs: Vec<Vec<f64>> = (0..p_eff)
            .map(|t| {
                (0..n_red)
                    .map(|r| prob.f_th_red[r * p_eff + t].abs())
                    .collect()
            })
            .collect();
        if n_red > 0 && (!prob.is_zero_theta_center || prob.rank_eq > 0) {
            let raw = prob.raw;
            let (n_orig, p_orig) = (prob.n_orig, prob.p_orig);
            let mut abs_orig = vec![0.0f64; n_orig];
            for i in 0..n_orig {
                let mut acc = raw.f[i].abs();
                if !prob.is_zero_theta_center {
                    for j in 0..p_orig {
                        acc = fmadd(
                            raw.f_th[i * p_orig + j].abs(),
                            prob.theta_center[j].abs(),
                            acc,
                        );
                    }
                }
                if prob.rank_eq > 0 {
                    for j in 0..n_orig {
                        acc = fmadd(raw.h_sym(i, j).abs(), prob.z0_const[j].abs(), acc);
                    }
                }
                abs_orig[i] = acc;
            }
            if prob.rank_eq == 0 {
                for r in 0..n_red {
                    if abs_orig[r].is_finite() {
                        f_const_red_abs[r] = f_const_red_abs[r].max(abs_orig[r]);
                    }
                }
            } else if prob.nullspace_z.len() == n_orig * n_red {
                for r in 0..n_red {
                    let mut s = 0.0f64;
                    for i in 0..n_orig {
                        s = fmadd(prob.nullspace_z[i * n_red + r].abs(), abs_orig[i], s);
                    }
                    if s.is_finite() {
                        f_const_red_abs[r] = f_const_red_abs[r].max(s);
                    }
                }
                for (t, dst) in f_th_red_abs.iter_mut().enumerate() {
                    let oj = prob.free_param_indices[t];
                    let sc = prob.theta_scale[oj].abs();
                    for i in 0..n_orig {
                        let mut acc = raw.f_th[i * p_orig + oj].abs() * sc;
                        for j in 0..n_orig {
                            acc =
                                fmadd(raw.h_sym(i, j).abs(), prob.z0_th[j * p_eff + t].abs(), acc);
                        }
                        abs_orig[i] = acc;
                    }
                    for r in 0..n_red {
                        let mut s = 0.0f64;
                        for i in 0..n_orig {
                            s = fmadd(prob.nullspace_z[i * n_red + r].abs(), abs_orig[i], s);
                        }
                        if s.is_finite() {
                            dst[r] = dst[r].max(s);
                        }
                    }
                }
            }
        }
        let nh_rel_tol = ((n_red.max(1) as f64) * 64.0 * f64::EPSILON).clamp(1e-12, 1e-11);

        let (dropped_ineq_rows, dropped_ineq_rows_valid) =
            build_dropped_ineq_rows(prob, n_red, p_eff);

        let h_max = prob.h_red.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        if prob.class == ProblemClass::LinearProgram || h_max == 0.0 || n_red == 0 {
            let f_const_cancel = f_const_red_abs.iter().copied().fold(0.0f64, f64::max);
            let f_const_eff_max = if f_const_cancel > f_const_max
                && f_const_cancel.is_finite()
                && f_const_max <= nh_rel_tol * f_const_cancel
            {
                0.0
            } else {
                f_const_max
            };
            let mut f_th_eff_col_max = Vec::with_capacity(p_eff);
            for (t, &c_max) in f_th_col_max.iter().enumerate() {
                let c_cancel = f_th_red_abs[t].iter().copied().fold(0.0f64, f64::max);
                if c_cancel > c_max && c_cancel.is_finite() && c_max <= nh_rel_tol * c_cancel {
                    f_th_eff_col_max.push(0.0);
                } else {
                    f_th_eff_col_max.push(c_max);
                }
            }
            let f_th_eff_max = f_th_eff_col_max.iter().copied().fold(0.0f64, f64::max);
            let f_eff_max = f_const_eff_max.max(f_th_eff_max);
            let lp_eff_zero = f_eff_max == 0.0;
            return Self {
                is_lp: true,
                n_red,
                m_ineq,
                p_eff,
                a_norms,
                f_const_max: f_const_eff_max,
                f_th_col_max: f_th_eff_col_max,
                f_max: f_eff_max,
                f_th_is_zero: f_th_eff_max == 0.0,
                s_h: 1.0,
                inv_s_h: 1.0,
                d_h: n_red,
                has_clean_nullspace: true,
                nh_f_max: f_eff_max,
                nh_f_is_zero: lp_eff_zero,
                dropped_ineq_rows,
                dropped_ineq_rows_valid,
                ..Self::default()
            };
        }

        let (s_h, inv_s_h) = pow2_scale_pair(h_max);
        let mut h_scaled = vec![0.0f64; n_red * n_red];
        for i in 0..n_red {
            h_scaled[i * n_red + i] = prob.h_red[i * n_red + i] * inv_s_h;
            for j in (i + 1)..n_red {
                let v =
                    (0.5 * prob.h_red[i * n_red + j] + 0.5 * prob.h_red[j * n_red + i]) * inv_s_h;
                h_scaled[i * n_red + j] = v;
                h_scaled[j * n_red + i] = v;
            }
        }
        let svd_h = jacobi_svd(&h_scaled, n_red, n_red);
        let s0 = svd_h.s.first().copied().unwrap_or(0.0);
        let tol_h = ((n_red as f64) * 64.0 * f64::EPSILON).clamp(1e-13, 1e-11);
        let r_h = if !s0.is_finite() || !(s0 > 0.0) {
            0
        } else {
            svd_h.s.iter().filter(|&&sv| sv > tol_h * s0).count()
        };
        let d_h = n_red - r_h;
        let has_clean_nullspace = if d_h == 0 || r_h == 0 || !(s0 > 0.0) {
            true
        } else {
            let s_nh_max = svd_h.s[r_h];
            let s_vh_min = svd_h.s[r_h - 1];
            let noise_floor = (n_red as f64).max(16.0) * 4.0 * f64::EPSILON * s0;
            s_nh_max == 0.0 || (s_nh_max <= noise_floor && s_vh_min >= 1e3 * s_nh_max)
        };

        let mut v_h = vec![0.0f64; n_red * r_h];
        let mut n_h = vec![0.0f64; n_red * d_h];
        for i in 0..n_red {
            v_h[i * r_h..(i + 1) * r_h].copy_from_slice(&svd_h.v[i * n_red..i * n_red + r_h]);
            n_h[i * d_h..(i + 1) * d_h].copy_from_slice(&svd_h.v[i * n_red + r_h..(i + 1) * n_red]);
        }

        let mut hv_tmp = vec![0.0f64; n_red * r_h];
        for i in 0..n_red {
            mat_t_mul(
                &v_h,
                n_red,
                r_h,
                &h_scaled[i * n_red..(i + 1) * n_red],
                &mut hv_tmp[i * r_h..(i + 1) * r_h],
            );
        }
        let mut h_vh = vec![0.0f64; r_h * r_h];
        for i in 0..r_h {
            for j in i..r_h {
                let mut s = 0.0;
                for l in 0..n_red {
                    s = fmadd(v_h[l * r_h + i], hv_tmp[l * r_h + j], s);
                }
                h_vh[i * r_h + j] = s;
                h_vh[j * r_h + i] = s;
            }
        }

        let mut a_vh = vec![0.0f64; m_ineq * r_h];
        let mut a_nh = vec![0.0f64; m_ineq * d_h];
        let mut a_vh_norm = vec![0.0f64; m_ineq];
        let mut a_nh_norm = vec![0.0f64; m_ineq];
        let mut unit_row = vec![0.0f64; n_red];
        for i in 0..m_ineq {
            let nrm = a_norms[i];
            if !nrm.is_finite() || !(nrm > 0.0) {
                continue;
            }
            let row = &prob.a_ineq[i * n_red..(i + 1) * n_red];
            let inv = 1.0 / nrm;
            for l in 0..n_red {
                unit_row[l] = if inv.is_finite() {
                    row[l] * inv
                } else {
                    row[l] / nrm
                };
            }
            mat_t_mul(
                &v_h,
                n_red,
                r_h,
                &unit_row,
                &mut a_vh[i * r_h..(i + 1) * r_h],
            );
            mat_t_mul(
                &n_h,
                n_red,
                d_h,
                &unit_row,
                &mut a_nh[i * d_h..(i + 1) * d_h],
            );
            a_vh_norm[i] = overflow_safe_l2(&a_vh[i * r_h..(i + 1) * r_h]);
            a_nh_norm[i] = overflow_safe_l2(&a_nh[i * d_h..(i + 1) * d_h]);
        }

        let mut vh_f = vec![0.0f64; r_h];
        let mut nh_f = vec![0.0f64; d_h];
        mat_t_mul(&v_h, n_red, r_h, &prob.f_red, &mut vh_f);
        mat_t_mul(&n_h, n_red, d_h, &prob.f_red, &mut nh_f);
        let mut vh_f_th = vec![0.0f64; p_eff * r_h];
        let mut nh_f_th = vec![0.0f64; p_eff * d_h];
        for t in 0..p_eff {
            for i in 0..n_red {
                unit_row[i] = prob.f_th_red[i * p_eff + t];
            }
            mat_t_mul(
                &v_h,
                n_red,
                r_h,
                &unit_row,
                &mut vh_f_th[t * r_h..(t + 1) * r_h],
            );
            mat_t_mul(
                &n_h,
                n_red,
                d_h,
                &unit_row,
                &mut nh_f_th[t * d_h..(t + 1) * d_h],
            );
        }
        // Single problem-level nullspace cost zero threshold built from elementwise `|N_H|^T`
        // projections of pre-cancellation scales: isolates orthogonal `V_H` blocks (so large
        // range-space terms never mask genuine small `ker(H)` objectives) while stripping rotated
        // cancellation / SVD rounding noise identically across all Phase-1 / Phase-2 regions.
        let abs_nt_l2 = |v_abs: &[f64]| -> f64 {
            let mut sum_sq = 0.0f64;
            for c in 0..d_h {
                let mut s = 0.0f64;
                for i in 0..n_red {
                    s = fmadd(n_h[i * d_h + c].abs(), v_abs[i], s);
                }
                sum_sq = fmadd(s, s, sum_sq);
            }
            sum_sq.sqrt()
        };
        let mut nh_cancel_glob = abs_nt_l2(&f_const_red_abs);
        for v_t in &f_th_red_abs {
            nh_cancel_glob = nh_cancel_glob.max(abs_nt_l2(v_t));
        }
        let nh_tol = if nh_cancel_glob.is_finite() {
            nh_rel_tol * nh_cancel_glob
        } else {
            0.0
        };
        let mut nh_const_nrm = overflow_safe_l2(&nh_f);
        if nh_const_nrm <= nh_tol {
            nh_f.fill(0.0);
            nh_const_nrm = 0.0;
        }
        let mut nh_f_max = nh_const_nrm;
        let mut nh_f_th_norms = Vec::with_capacity(p_eff);
        for t in 0..p_eff {
            let col = &mut nh_f_th[t * d_h..(t + 1) * d_h];
            let mut nrm = overflow_safe_l2(col);
            if nrm <= nh_tol {
                col.fill(0.0);
                nrm = 0.0;
            }
            nh_f_th_norms.push(nrm);
            nh_f_max = nh_f_max.max(nrm);
        }
        let nh_f_is_zero = nh_f_max == 0.0;

        Self {
            is_lp: false,
            n_red,
            m_ineq,
            p_eff,
            a_norms,
            f_const_max,
            f_th_col_max,
            f_max,
            f_th_is_zero,
            s_h,
            inv_s_h,
            h_scaled,
            r_h,
            d_h,
            has_clean_nullspace,
            v_h,
            n_h,
            h_vh,
            a_vh,
            a_nh,
            a_vh_norm,
            a_nh_norm,
            vh_f,
            vh_f_th,
            nh_f,
            nh_f_th,
            nh_f_norm: nh_const_nrm,
            nh_f_th_norms,
            nh_f_max,
            nh_f_is_zero,
            dropped_ineq_rows,
            dropped_ineq_rows_valid,
        }
    }

    #[inline]
    pub(super) fn row_force(&self, idx: usize, nh_force: f64, global_force: f64) -> f64 {
        if self.is_lp {
            self.f_max
        } else if self.a_vh_norm[idx] <= 1e-12 && nh_force > 0.0 {
            nh_force
        } else {
            global_force
        }
    }
}

#[derive(Default)]
pub(super) struct PsdScratch {
    pub(super) at_norm: Vec<f64>,
    pub(super) qr_a: PivotedQr,
    pub(super) qr_b: PivotedQr,
    pub(super) qr_pos: PivotedQr,
    pub(super) qr_sec: PivotedQr,
    pub(super) sec_d: usize,
    pub(super) sec_r_pos_eff: usize,
    pub(super) sec_k_pos: usize,
    pub(super) parent_key: Option<ActiveSetKey>,
    pub(super) parent_qr: PivotedQr,
    pub(super) parent_rcond: f64,
    pub(super) parent_active: Vec<usize>,
    pub(super) b_nh: Vec<f64>,
    pub(super) kkt_u: Vec<f64>,
    pub(super) rhs: Vec<f64>,
    pub(super) sol: Vec<f64>,
    pub(super) eft_ws: Vec<f64>,
    pub(super) qtb: Vec<f64>,
    pub(super) vec_n: Vec<f64>,
    pub(super) vec_n2: Vec<f64>,
    pub(super) vec_k: Vec<f64>,
    pub(super) vec_k2: Vec<f64>,
    pub(super) vec_dh: Vec<f64>,
    pub(super) f_z_red: Vec<f64>,
    pub(super) g_z_red: Vec<f64>,
    pub(super) f_lam: Vec<f64>,
    pub(super) g_lam: Vec<f64>,
    pub(super) fz_t: Vec<f64>,
    pub(super) fz_col_norms: Vec<f64>,
    pub(super) a_pos_pos: Vec<usize>,
    pub(super) a_zero_pos: Vec<usize>,
    pub(super) id_tight_inact: Vec<usize>,
    pub(super) sec_mat: Vec<f64>,
    pub(super) m_sec: Vec<f64>,
    pub(super) col_norms: Vec<f64>,
    pub(super) sec_dual_f: Vec<f64>,
    pub(super) sec_dual_g: Vec<f64>,
    pub(super) sec_dual_pos: Vec<usize>,
    pub(super) sec_dual_scale: Vec<f64>,
    pub(super) is_active: Vec<bool>,
    pub(super) row_tmp: Vec<f64>,
    pub(super) hz_force_max: f64,
    pub(super) used_decoupled_rn_k: bool,
}

#[derive(Default)]
struct PsdThreadState {
    pre_weak: Weak<ProblemKktPrecomp>,
    pre: PsdPrecomp,
    scratch: PsdScratch,
    canon_redirect: Option<ActiveSetKey>,
}

thread_local! {
    static PSD_STATE: RefCell<PsdThreadState> = RefCell::new(PsdThreadState::default());
}

/// Take the one-shot `w`-canonical basis redirect emitted when `evaluate_psd_active_set` rejects
/// a feasible non-canonical primal-degenerate basis (avoids `OnlineSolver` ray rescue).
#[inline]
pub(crate) fn take_psd_canon_redirect() -> Option<ActiveSetKey> {
    PSD_STATE.with(|cell| cell.borrow_mut().canon_redirect.take())
}

pub(super) fn with_psd_state<R>(
    prob: &NormalizedProblem<'_>,
    pre_arc: &Arc<ProblemKktPrecomp>,
    f: impl FnOnce(&PsdPrecomp, &mut PsdScratch) -> R,
) -> R {
    PSD_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        let hit = st.pre_weak.strong_count() > 0
            && st.pre_weak.as_ptr() == Arc::as_ptr(pre_arc)
            && st.pre.n_red == prob.n_red
            && st.pre.m_ineq == prob.m_ineq
            && st.pre.p_eff == prob.p_eff;
        if !hit {
            st.pre = PsdPrecomp::build(prob);
            st.pre_weak = Arc::downgrade(pre_arc);
            st.scratch.parent_key = None;
        }
        let PsdThreadState { pre, scratch, .. } = &mut *st;
        f(pre, scratch)
    })
}

/// Deterministic strictly-positive generic weight `w_i in [1.0, 2.0)` (Weyl golden sequence)
/// for canonical dual-lexicographic tie-breaking on primal/secondary degenerate active sets.
#[inline]
pub(super) fn canon_dual_weight(idx: usize) -> f64 {
    const PHI_INV: f64 = 0.618_033_988_749_894_9;
    let x = ((idx as f64) + 1.0) * PHI_INV;
    1.0 + (x - x.floor())
}

// ---------------------------------------------------------------------------
// 2. Public Evaluator Entry Points
// ---------------------------------------------------------------------------

/// Evaluate an active set `key` for a `PositiveSemidefiniteQp` or `LinearProgram` with exact
/// two-phase canonical minimum-L2-norm selection and Chebyshev ball certification.
pub fn evaluate_psd_active_set(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
) -> KktEvalResult {
    // Always clear any stale redirect before cache lookup so cached hits never emit old redirects.
    PSD_STATE.with(|cell| cell.borrow_mut().canon_redirect = None);
    if let Some((ref ck, ref sys, ref cheb, kkt_res)) = ws.cache.last_lp {
        if ck == key {
            return KktEvalResult::Evaluated {
                sys: sys.clone(),
                cheb: cheb.clone(),
                max_kkt_residual: kkt_res,
            };
        }
    }
    let t0 = prof.start();
    let res = evaluate_psd_inner(prob, key, r_cut, ws, true);
    prof.stop(PhaseBucket::ChkQrEft, t0);
    if let KktEvalResult::Evaluated {
        ref sys,
        ref cheb,
        max_kkt_residual,
    } = res
    {
        ws.cache.last_lp = Some((key.clone(), sys.clone(), cheb.clone(), max_kkt_residual));
    }
    res
}

/// Fast halfspace-only PSD/mpLP builder for outward-facet coverage checks on already-visited
/// neighbors (skips the Chebyshev ball LP and original-space KKT audit).
pub(crate) fn evaluate_psd_cover_only(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
) -> Option<KktSystem> {
    if let Some((ref ck, ref sys, _, _)) = ws.cache.last_lp {
        if ck == key {
            return (sys.q_rows > 0).then(|| sys.clone());
        }
    }
    let t0 = prof.start();
    let res = evaluate_psd_inner(prob, key, 0.0, ws, false);
    prof.stop(PhaseBucket::ChkQrEft, t0);
    match res {
        KktEvalResult::Evaluated { sys, .. } if sys.q_rows > 0 => Some(sys),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 3. Core Two-Phase Evaluator + Primal/Secondary w-Canonical Filter
// ---------------------------------------------------------------------------

fn evaluate_psd_inner(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    ws: &mut KktWorkspace,
    run_cheb: bool,
) -> KktEvalResult {
    PSD_STATE.with(|cell| cell.borrow_mut().canon_redirect = None);
    let (k, n_red, p_eff) = (key.len(), prob.n_red, prob.p_eff);
    if k > n_red {
        return KktEvalResult::StructuralLicq;
    }
    if n_red == 0 {
        return evaluate_psd_zero_dim(prob, key, r_cut, ws, run_cheb);
    }

    key.write_usize_indices(&mut ws.tier1.active_idx);
    let pre_arc = Arc::clone(&ws.pre);
    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);

    enum BuildStep {
        Licq,
        Infeas,
        NonCanonical {
            tight_all: Vec<usize>,
            has_secondary: bool,
        },
        NumErr(String),
        Ready,
    }

    let active_ineq: &[usize] = &ws.tier1.active_idx;
    let step = with_psd_state(prob, &pre_arc, |pre, sc| {
        sc.hz_force_max = 0.0;
        sc.used_decoupled_rn_k = false;
        let phase1 = if pre.is_lp {
            solve_mplp_fast(prob, pre, active_ineq, sc)
        } else {
            solve_psd_fast(prob, pre, active_ineq, sc)
        };
        let (max_fwd_err, used_eft_ir) = match phase1 {
            SolvePhase1::Ok {
                max_fwd_err,
                used_eft_ir,
            } => (max_fwd_err, used_eft_ir),
            SolvePhase1::Licq => return BuildStep::Licq,
            SolvePhase1::Infeas => return BuildStep::Infeas,
            SolvePhase1::NumErr(e) => return BuildStep::NumErr(e),
        };

        // Step 2: Split `A_+` vs `A_0`. In the decoupled `r_n == k` spectral solve, primary duals
        // depend strictly on the pre-cleaned `N_H^T f` (zero dependence on per-region `hz_force_max`),
        // guaranteeing region-invariant Phase-1 / Phase-2 semantics.
        let nh_force = pre.nh_f_max;
        let kkt_force = pre.f_max.max(sc.hz_force_max);
        let mut lam_force = 0.0f64;
        for (r, &idx) in active_ineq.iter().enumerate() {
            let mag =
                overflow_safe_l2(&sc.f_lam[r * p_eff..(r + 1) * p_eff]).max(sc.g_lam[r].abs());
            if !mag.is_finite() || !pre.a_norms[idx].is_finite() {
                return BuildStep::NumErr("non-finite PSD dual multiplier".into());
            }
            lam_force = lam_force.max(mag * pre.a_norms[idx]);
        }
        if !nh_force.is_finite() || !kkt_force.is_finite() || !lam_force.is_finite() {
            return BuildStep::NumErr("non-finite PSD force scale".into());
        }
        let rel_zero_tol = (32.0 * max_fwd_err).clamp(1e-14, 1e-12);

        sc.a_pos_pos.clear();
        sc.a_zero_pos.clear();
        for (r, &idx) in active_ineq.iter().enumerate() {
            let mag =
                overflow_safe_l2(&sc.f_lam[r * p_eff..(r + 1) * p_eff]).max(sc.g_lam[r].abs());
            let row_scale = if sc.used_decoupled_rn_k {
                nh_force
            } else {
                pre.row_force(idx, nh_force, kkt_force)
            };
            if mag * pre.a_norms[idx] <= rel_zero_tol * row_scale {
                sc.a_zero_pos.push(r);
            } else {
                sc.a_pos_pos.push(r);
            }
        }
        let global_force = if sc.used_decoupled_rn_k {
            lam_force.max(rel_zero_tol * nh_force)
        } else {
            lam_force.max(rel_zero_tol * kkt_force)
        };

        sc.sec_dual_pos.clear();
        sc.sec_dual_g.clear();
        sc.sec_dual_f.clear();
        sc.sec_dual_scale.clear();
        let mut is_degen_dual = false;
        if !sc.a_zero_pos.is_empty() {
            match compute_secondary_duals_fast(prob, pre, active_ineq, sc) {
                SecDualStatus::Ok => {}
                SecDualStatus::Infeas => return BuildStep::Infeas,
                SecDualStatus::NumErr(e) => return BuildStep::NumErr(e),
            }
        }

        sys.active_ineq.extend_from_slice(active_ineq);
        sys.f_z_red.extend_from_slice(&sc.f_z_red[..n_red * p_eff]);
        sys.g_z_red.extend_from_slice(&sc.g_z_red[..n_red]);
        sys.f_lam.extend_from_slice(&sc.f_lam[..k * p_eff]);
        sys.g_lam.extend_from_slice(&sc.g_lam[..k]);

        let cap = prob.m_ineq + prob.k_th_norm + 2 * p_eff;
        sys.a_rows.reserve(cap * p_eff);
        sys.b_rhs.reserve(cap);
        sys.row_err_norm.reserve(cap);
        sys.row_kinds.reserve(cap);

        let mut is_degen_primal = false;
        let mut const_infeas = false;
        let err_factor = (8.0 * max_fwd_err).max(1e-13);
        sc.row_tmp.resize(p_eff, 0.0);

        // 3a. Primary dual rows `lambda_r(theta) >= 0`.
        for pi in 0..sc.a_pos_pos.len() {
            let r = sc.a_pos_pos[pi];
            let idx = active_ineq[r];
            let s_g_l1 = negate_and_l1(
                &sc.f_lam[r * p_eff..(r + 1) * p_eff],
                &mut sc.row_tmp[..p_eff],
            );
            let b_val = sc.g_lam[r];
            let dual_floor =
                pre.row_force(idx, nh_force, global_force) / pre.a_norms[idx].max(1e-30);
            let s_g_eff = s_g_l1.max(if pre.f_th_is_zero { 0.0 } else { dual_floor });
            match push_psd_halfspace(
                &sc.row_tmp[..p_eff],
                b_val,
                b_val.abs().max(dual_floor),
                s_g_eff,
                err_factor,
                max_fwd_err,
                RowKind::Dual(idx as u32),
                &mut sys,
                &mut is_degen_dual,
                None,
            ) {
                RowPushStatus::Ok | RowPushStatus::IdTight => {}
                RowPushStatus::ConstInfeas => {
                    const_infeas = true;
                    break;
                }
                RowPushStatus::NonFinite => {
                    return BuildStep::NumErr("non-finite primary dual halfspace".into())
                }
            }
        }

        // 3b. Secondary minimum-norm dual rows `mu_r(theta) >= 0`.
        if !const_infeas {
            for ci in 0..sc.sec_dual_pos.len() {
                let idx = active_ineq[sc.sec_dual_pos[ci]];
                let s_g_l1 = negate_and_l1(
                    &sc.sec_dual_f[ci * p_eff..(ci + 1) * p_eff],
                    &mut sc.row_tmp[..p_eff],
                );
                let b_val = sc.sec_dual_g[ci];
                let sec_sc = sc.sec_dual_scale[ci];
                match push_psd_halfspace(
                    &sc.row_tmp[..p_eff],
                    b_val,
                    b_val.abs().max(sec_sc),
                    s_g_l1.max(sec_sc),
                    err_factor,
                    max_fwd_err,
                    RowKind::Dual(idx as u32),
                    &mut sys,
                    &mut is_degen_dual,
                    None,
                ) {
                    RowPushStatus::Ok | RowPushStatus::IdTight => {}
                    RowPushStatus::ConstInfeas => {
                        const_infeas = true;
                        break;
                    }
                    RowPushStatus::NonFinite => {
                        return BuildStep::NumErr("non-finite secondary dual halfspace".into())
                    }
                }
            }
        }

        // 3c. Inactive primal feasibility rows with contiguous transposed `F_z` and on-demand EFT.
        sc.id_tight_inact.clear();
        if !const_infeas {
            let mut max_inact_u_norm = 0.0f64;
            let mut max_inact_raw_err = 0.0f64;
            let mut inact_dropped_near_const = false;
            let law_eval_gamma = crate::kkt_precomp::higham_gamma_kkt(n_red + 4);
            let gz_norm = overflow_safe_l2(&sc.g_z_red[..n_red]);
            sc.fz_t.resize(p_eff * n_red, 0.0);
            sc.fz_col_norms.resize(p_eff, 0.0);
            for t in 0..p_eff {
                let col = &mut sc.fz_t[t * n_red..(t + 1) * n_red];
                for j in 0..n_red {
                    col[j] = sc.f_z_red[j * p_eff + t];
                }
                sc.fz_col_norms[t] = overflow_safe_l2(col);
            }
            sc.is_active.resize(prob.m_ineq, false);
            sc.is_active.fill(false);
            for &idx in active_ineq {
                sc.is_active[idx] = true;
            }
            for i in 0..prob.m_ineq {
                if sc.is_active[i] {
                    continue;
                }
                let a_row = &prob.a_ineq[i * n_red..(i + 1) * n_red];
                let a_nrm = pre.a_norms[i];
                let b_i = prob.b_ineq[i];
                let s_b = b_i.abs() + a_nrm * gz_norm;
                let mut b_val = b_i - dot_f64(a_row, &sc.g_z_red[..n_red]);
                if b_val.abs() <= 1e-5 * s_b {
                    let (hi, lo) = eft_dot(a_row, &sc.g_z_red[..n_red]);
                    let (shi, slo) = two_sum(b_i, -hi);
                    b_val = shi + (slo - lo);
                }
                let mut s_g_l1 = 0.0f64;
                for t in 0..p_eff {
                    let fz_col = &sc.fz_t[t * n_red..(t + 1) * n_red];
                    let b_it = prob.b_th_ineq[i * p_eff + t];
                    let s_t = b_it.abs() + a_nrm * sc.fz_col_norms[t];
                    let mut v = dot_f64(a_row, fz_col) - b_it;
                    if v.abs() <= 1e-5 * s_t {
                        let (hi, lo) = eft_dot(a_row, fz_col);
                        let (shi, slo) = two_sum(hi, -b_it);
                        v = shi + (slo + lo);
                    }
                    sc.row_tmp[t] = v;
                    s_g_l1 += s_t;
                }
                match push_psd_halfspace(
                    &sc.row_tmp[..p_eff],
                    b_val,
                    s_b,
                    s_g_l1,
                    err_factor,
                    max_fwd_err,
                    RowKind::Inactive(i as u32),
                    &mut sys,
                    &mut is_degen_primal,
                    Some((
                        &mut max_inact_u_norm,
                        &mut max_inact_raw_err,
                        &mut inact_dropped_near_const,
                        law_eval_gamma,
                    )),
                ) {
                    RowPushStatus::Ok => {}
                    RowPushStatus::IdTight => {
                        is_degen_primal = true;
                        sc.id_tight_inact.push(i);
                    }
                    RowPushStatus::ConstInfeas => {
                        const_infeas = true;
                        break;
                    }
                    RowPushStatus::NonFinite => {
                        return BuildStep::NumErr("non-finite inactive primal halfspace".into())
                    }
                }
            }
            if !const_infeas {
                sys.psd_max_inact_u_norm = max_inact_u_norm;
                sys.psd_max_inact_raw_err = max_inact_raw_err;
                sys.psd_inact_dropped_near_const = inact_dropped_near_const;
            }
        }
        if const_infeas {
            return BuildStep::Infeas;
        }

        append_domain_rows(
            prob,
            &mut sys.a_rows,
            &mut sys.b_rhs,
            &mut sys.row_err_norm,
            &mut sys.row_kinds,
        );
        sys.q_rows = sys.b_rhs.len();
        sys.used_qr_protection = true;
        sys.used_eft_ir = used_eft_ir;
        sys.used_nullspace = false;
        sys.is_degen_dual = is_degen_dual;
        sys.is_degen_primal = is_degen_primal;
        sys.tier1_gram_amp = f64::INFINITY;
        sys.tier1_inv_r_fro = f64::INFINITY;
        sys.tier2_a_sigma_min_lb = 0.0;
        sys.f_u_fro = f64::INFINITY;
        sys.tier1_factor = CachedTier1Factor::None;

        // 4. Unified primary & secondary dual-lexicographic `w`-canonical filter (`O(n k)`).
        if !sc.id_tight_inact.is_empty()
            && k > 0
            && !check_w_canonical_basis(prob, pre, active_ineq, sc)
        {
            if !run_cheb {
                return BuildStep::Infeas;
            }
            let mut tight_all = Vec::with_capacity(k + sc.id_tight_inact.len());
            tight_all.extend_from_slice(active_ineq);
            tight_all.extend_from_slice(&sc.id_tight_inact);
            tight_all.sort_unstable();
            return BuildStep::NonCanonical {
                tight_all,
                has_secondary: !sc.a_zero_pos.is_empty(),
            };
        }
        BuildStep::Ready
    });

    match step {
        BuildStep::Licq => {
            ws.recycle_sys(sys);
            KktEvalResult::StructuralLicq
        }
        BuildStep::Infeas => {
            ws.recycle_sys(sys);
            make_infeas_psd(key, &ws.tier1.active_idx, n_red, p_eff)
        }
        BuildStep::NonCanonical {
            tight_all,
            has_secondary,
        } => {
            emit_w_canonical_redirect(
                prob,
                &pre_arc,
                key,
                &sys,
                &tight_all,
                has_secondary,
                r_cut,
                ws,
            );
            ws.recycle_sys(sys);
            make_infeas_psd(key, &ws.tier1.active_idx, n_red, p_eff)
        }
        BuildStep::NumErr(e) => {
            ws.recycle_sys(sys);
            KktEvalResult::NumericalError(e)
        }
        BuildStep::Ready => finalize_psd_cheb_and_kkt(prob, key, sys, r_cut, ws, run_cheb),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_w_canonical_redirect(
    prob: &NormalizedProblem<'_>,
    pre_arc: &Arc<ProblemKktPrecomp>,
    key: &ActiveSetKey,
    sys: &KktSystem,
    tight_all: &[usize],
    has_secondary: bool,
    r_cut: f64,
    ws: &mut KktWorkspace,
) {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let assume_unit = prob.k_th_norm == 0 || prob.a_th_norm_is_unit;
    let cheb = solve_chebyshev_ball_lp_fast(
        &mut ws.cheb_scratch,
        &sys.a_rows,
        &sys.b_rhs,
        Some(&sys.row_err_norm),
        sys.q_rows,
        p_eff,
        assume_unit,
        r_cut,
    );
    if cheb.status != ChebStatus::Optimal
        || cheb.r_upper_64 < r_cut
        || !(cheb.radius >= 0.0)
        || cheb.center.len() != p_eff
    {
        return;
    }
    let mut z_mid = vec![0.0f64; n_red];
    for i in 0..n_red {
        z_mid[i] = sys.g_z_red[i] + dot_f64(&sys.f_z_red[i * p_eff..(i + 1) * p_eff], &cheb.center);
    }
    let mut c_red = vec![0.0f64; n_red];
    for i in 0..n_red {
        let mut s =
            prob.f_red[i] + dot_f64(&prob.f_th_red[i * p_eff..(i + 1) * p_eff], &cheb.center);
        if prob.class != ProblemClass::LinearProgram {
            s += dot_f64(&prob.h_red[i * n_red..(i + 1) * n_red], &z_mid);
        }
        c_red[i] = s;
    }
    let redirect = with_psd_state(prob, pre_arc, |pre, sc| {
        solve_w_canonical_dual_lp(prob, pre, &c_red, tight_all, sc).and_then(
            |(mut lp_basis, lp_pos)| {
                let chosen = if has_secondary {
                    let sec_idx =
                        identify_secondary_min_norm_red(prob, pre, &z_mid, &lp_pos, tight_all, sc);
                    let mut combined = lp_pos.clone();
                    combined.extend_from_slice(&sec_idx);
                    combined.sort_unstable();
                    combined.dedup();
                    if !combined.is_empty() && combined.len() <= n_red {
                        combined
                    } else {
                        return None;
                    }
                } else if !lp_basis.is_empty() && lp_basis.len() <= n_red {
                    lp_basis.sort_unstable();
                    lp_basis
                } else if !lp_pos.is_empty() && lp_pos.len() <= n_red {
                    lp_pos
                } else {
                    return None;
                };
                let b_star = ActiveSetKey::from_indices(prob.m_ineq, &chosen);
                (&b_star != key).then_some(b_star)
            },
        )
    });
    if let Some(b_star) = redirect {
        PSD_STATE.with(|cell| cell.borrow_mut().canon_redirect = Some(b_star));
    }
}

fn finalize_psd_cheb_and_kkt(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    sys: KktSystem,
    r_cut: f64,
    ws: &mut KktWorkspace,
    run_cheb: bool,
) -> KktEvalResult {
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    if !run_cheb {
        return KktEvalResult::Evaluated {
            sys,
            cheb: ChebLpResult {
                status: ChebStatus::Optimal,
                center: CenterVec::zeros(p_eff),
                radius: 0.0,
                r_lower_64: 0.0,
                r_upper_64: 0.0,
                dual_y: Vec::new(),
                active_rows: Vec::new(),
                iterations: 0,
            },
            max_kkt_residual: 0.0,
        };
    }

    let assume_unit = prob.k_th_norm == 0 || prob.a_th_norm_is_unit;
    let mut cheb = solve_chebyshev_ball_lp_fast(
        &mut ws.cheb_scratch,
        &sys.a_rows,
        &sys.b_rhs,
        Some(&sys.row_err_norm),
        sys.q_rows,
        p_eff,
        assume_unit,
        r_cut,
    );
    if cheb.status == ChebStatus::Optimal
        && (cheb.r_lower_64 < 0.0 || (ws.strict_radius_cut && cheb.r_lower_64 < r_cut))
        && cheb.r_upper_64 >= r_cut
    {
        cheb = solve_chebyshev_ball_lp(
            &sys.a_rows,
            &sys.b_rhs,
            Some(&sys.row_err_norm),
            sys.q_rows,
            p_eff,
            assume_unit,
        );
        if ws.strict_radius_cut
            && cheb.status == ChebStatus::Optimal
            && cheb.r_lower_64 < r_cut
            && cheb.r_upper_64 >= r_cut
        {
            crate::kkt_polish::tighten_cheb_r_upper_slices(
                &sys.a_rows,
                &sys.b_rhs,
                &sys.row_err_norm,
                sys.q_rows,
                p_eff,
                &mut cheb,
            );
            if cheb.r_lower_64 < r_cut && cheb.r_upper_64 >= r_cut {
                return KktEvalResult::NumericalError(format!(
                    "PSD/mpLP certified radius interval [r_lo={:.3e}, r_hi={:.3e}] renders r_cut={r_cut:.1e} ambiguous",
                    cheb.r_lower_64, cheb.r_upper_64
                ));
            }
        } else if !ws.strict_radius_cut
            && cheb.status == ChebStatus::Optimal
            && cheb.radius.is_finite()
            && cheb.radius >= 0.0
            && cheb.radius < r_cut
        {
            cheb.r_upper_64 = cheb.radius;
        }
    }
    if matches!(
        cheb.status,
        ChebStatus::NumericalError | ChebStatus::AmbiguousConstantRow { .. }
    ) {
        return KktEvalResult::NumericalError(format!(
            "Chebyshev LP failed in PSD/mpLP solver ({:?})",
            cheb.status
        ));
    }
    if cheb.status == ChebStatus::Optimal
        && cheb.r_upper_64 >= r_cut
        && (!cheb.radius.is_finite() || cheb.radius < 0.0 || cheb.center.len() != p_eff)
    {
        return make_infeas_psd(key, &sys.active_ineq, n_red, p_eff);
    }

    let kkt_res = if cheb.status == ChebStatus::Optimal
        && cheb.r_upper_64 >= r_cut
        && cheb.radius >= 0.0
        && cheb.center.len() == p_eff
    {
        let r = ws.check_orig_kkt_at(prob, &sys, &cheb.center);
        if !r.is_finite() || r > 1e-9 {
            return KktEvalResult::NumericalError(format!(
                "PSD/mpLP KKT residual {r:.3e} exceeds 1e-9"
            ));
        }
        r
    } else {
        0.0
    };
    KktEvalResult::Evaluated {
        sys,
        cheb,
        max_kkt_residual: kkt_res,
    }
}

/// Check dual-lexicographic `w`-canonical optimality (`w_j - \tilde{a}_j^T u >= 0`) on BOTH:
/// 1. Phase-1 primary active set `A_+` (`A_B` when `A_0 == empty`), and
/// 2. Phase-2 secondary active set `A_0` inside `Q_sec = ker([H_red; A_+])` reusing `sc.qr_sec`.
fn check_w_canonical_basis(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    sc: &mut PsdScratch,
) -> bool {
    let n_red = prob.n_red;
    if sc.a_zero_pos.is_empty() {
        return check_w_canonical_on_raw_qr(prob, pre, active_ineq, sc);
    }

    // Double-degeneracy Phase-1 check on `A_+` (if non-empty).
    if !sc.a_pos_pos.is_empty() {
        let mut pos_stack = [0usize; 64];
        let mut pos_heap = Vec::new();
        let pos_ineq: &[usize] = if sc.a_pos_pos.len() <= 64 {
            for (i, &r) in sc.a_pos_pos.iter().enumerate() {
                pos_stack[i] = active_ineq[r];
            }
            &pos_stack[..sc.a_pos_pos.len()]
        } else {
            pos_heap.extend(sc.a_pos_pos.iter().map(|&r| active_ineq[r]));
            &pos_heap[..]
        };
        let k_pos = pos_ineq.len();
        if fill_unit_at_cols(prob, pre, pos_ineq, &mut sc.at_norm)
            && pivoted_qr_or_licq_into(
                &sc.at_norm[..n_red * k_pos],
                n_red,
                k_pos,
                1e-12,
                1e-12,
                &mut sc.qr_a,
            )
            && !check_w_canonical_on_raw_qr(prob, pre, pos_ineq, sc)
        {
            return false;
        }
    }

    // Double-degeneracy Phase-2 check on `A_0` inside `Q_sec` reusing already-factored `sc.qr_sec`.
    let (d_sec, k0) = (sc.sec_d, sc.a_zero_pos.len());
    if d_sec == 0 || k0 == 0 || sc.qr_sec.m != d_sec || sc.qr_sec.n != k0 {
        return true;
    }
    sc.vec_k.resize(k0, 0.0);
    for (c, &r_pos) in sc.a_zero_pos.iter().enumerate() {
        sc.vec_k[c] = canon_dual_weight(active_ineq[r_pos]);
    }
    sc.vec_k2.resize(d_sec, 0.0);
    if !qr_forward_sub_rt(&sc.qr_sec, &sc.vec_k[..k0], &mut sc.vec_k2[..d_sec]) {
        return true;
    }
    let u_sec_norm = overflow_safe_l2(&sc.vec_k2[..d_sec]);
    if !u_sec_norm.is_finite() {
        return true;
    }
    let tol = 1e-10 * (1.0 + u_sec_norm);
    sc.vec_n.resize(n_red, 0.0);
    sc.vec_dh.resize(pre.d_h.max(1), 0.0);
    sc.qtb.resize(d_sec, 0.0);
    sc.rhs.resize(d_sec, 0.0);
    for &j_idx in &sc.id_tight_inact {
        let a_nrm = pre.a_norms[j_idx];
        if !a_nrm.is_finite() || !(a_nrm > 0.0) {
            continue;
        }
        let row = &prob.a_ineq[j_idx * n_red..(j_idx + 1) * n_red];
        project_onto_q_sec(
            pre,
            &sc.qr_pos,
            sc.sec_k_pos,
            sc.sec_r_pos_eff,
            d_sec,
            row,
            &mut sc.vec_n,
            &mut sc.vec_dh,
            &mut sc.qtb[..d_sec],
        );
        let vn = overflow_safe_l2(&sc.qtb[..d_sec]);
        if !vn.is_finite() || vn <= 1e-11 * a_nrm {
            continue;
        }
        for v in &mut sc.qtb[..d_sec] {
            *v /= vn;
        }
        if k0 < d_sec {
            sc.rhs[..d_sec].copy_from_slice(&sc.qtb[..d_sec]);
            qr_apply_qt(&sc.qr_sec, &mut sc.rhs[..d_sec]);
            if overflow_safe_l2(&sc.rhs[k0..d_sec]) > 1e-11 {
                continue;
            }
        }
        let cbar = canon_dual_weight(j_idx) - dot_f64(&sc.qtb[..d_sec], &sc.vec_k2[..d_sec]);
        if cbar.is_finite() && cbar < -tol {
            return false;
        }
    }
    true
}

fn check_w_canonical_on_raw_qr(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    basis_ineq: &[usize],
    sc: &mut PsdScratch,
) -> bool {
    let (n_red, k) = (prob.n_red, basis_ineq.len());
    sc.vec_k.resize(k, 0.0);
    for (r, &idx) in basis_ineq.iter().enumerate() {
        sc.vec_k[r] = canon_dual_weight(idx);
    }
    sc.vec_n.resize(n_red, 0.0);
    if !qr_forward_sub_rt(&sc.qr_a, &sc.vec_k[..k], &mut sc.vec_n[..n_red]) {
        return true;
    }
    let u_norm = overflow_safe_l2(&sc.vec_n[..n_red]);
    if !u_norm.is_finite() {
        return true;
    }
    let tol = 1e-10 * (1.0 + u_norm);
    sc.qtb.resize(n_red, 0.0);
    for &j_idx in &sc.id_tight_inact {
        let a_nrm = pre.a_norms[j_idx];
        if !a_nrm.is_finite() || !(a_nrm > 0.0) {
            continue;
        }
        let row = &prob.a_ineq[j_idx * n_red..(j_idx + 1) * n_red];
        if k < n_red {
            for i in 0..n_red {
                sc.qtb[i] = row[i] / a_nrm;
            }
            qr_apply_qt(&sc.qr_a, &mut sc.qtb[..n_red]);
            if overflow_safe_l2(&sc.qtb[k..n_red]) > 1e-11 {
                continue;
            }
        }
        let cbar = canon_dual_weight(j_idx) - dot_f64(row, &sc.vec_n[..n_red]) / a_nrm;
        if cbar.is_finite() && cbar < -tol {
            return false;
        }
    }
    true
}

enum RowPushStatus {
    Ok,
    IdTight,
    ConstInfeas,
    NonFinite,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_psd_halfspace(
    row_tmp: &[f64],
    b_val: f64,
    s_b: f64,
    s_g_l1: f64,
    err_factor: f64,
    max_fwd_err: f64,
    kind: RowKind,
    sys: &mut KktSystem,
    is_degen_flag: &mut bool,
    inact_track: Option<(&mut f64, &mut f64, &mut bool, f64)>,
) -> RowPushStatus {
    let norm = overflow_safe_l2(row_tmp);
    if !norm.is_finite() || !b_val.is_finite() || !s_b.is_finite() || !s_g_l1.is_finite() {
        return RowPushStatus::NonFinite;
    }
    let s_tot = s_b + s_g_l1;
    let raw_err = err_factor * s_tot;
    let grad_floor = (16.0 * max_fwd_err * s_g_l1)
        .min(1e-9 * s_g_l1)
        .max(1e-12 * s_g_l1)
        .max(1e-13 * s_b);
    if !(norm > grad_floor) {
        let a_l1: f64 = row_tmp.iter().map(|v| v.abs()).sum();
        let const_margin = raw_err + a_l1;
        if b_val < -const_margin {
            return RowPushStatus::ConstInfeas;
        }
        if let Some((_, max_raw_err, dropped_near_const, law_eval_gamma)) = inact_track {
            // For the concrete exported affine law `(F_z_red, g_z_red)`, dot-product rounding
            // error on `[-1, 1]^{p_eff}` is bounded by `law_eval_gamma * s_tot`, so
            // `d_law(theta) <= a_l1 + law_eval_err - b_val`. Flag whenever box-wide feasibility
            // cannot be certified inside `2e-10`; otherwise fold the exact positive upper bound
            // into `max_raw_err` so identically tight (`b_val == 0`) degenerate rows stay on the
            // fast certification path without masking any `> 2e-10` violation.
            let law_const_margin = law_eval_gamma * s_tot + a_l1;
            let dropped_ub =
                (law_const_margin - b_val) + 4.0 * f64::EPSILON * (law_const_margin + b_val.abs());
            if !dropped_ub.is_finite() || dropped_ub > 2e-10 {
                *dropped_near_const = true;
            } else if dropped_ub > *max_raw_err {
                *max_raw_err = dropped_ub;
            }
        }
        if b_val <= 1e-9 * s_tot.max(1.0) {
            *is_degen_flag = true;
            if b_val.abs() <= const_margin.max(1e-10 * s_tot.max(1.0)) {
                return RowPushStatus::IdTight;
            }
        }
        return RowPushStatus::Ok;
    }
    if let Some((max_u_norm, max_raw_err, _, law_eval_gamma)) = inact_track {
        if norm > *max_u_norm {
            *max_u_norm = norm;
        }
        let law_eval_err = law_eval_gamma * s_tot;
        if law_eval_err > *max_raw_err || !law_eval_err.is_finite() {
            *max_raw_err = law_eval_err;
        }
    }
    let inv = 1.0 / norm;
    if inv.is_finite() {
        sys.a_rows.extend(row_tmp.iter().map(|&v| v * inv));
        sys.b_rhs.push(b_val * inv);
        sys.row_err_norm.push(raw_err * inv);
    } else {
        sys.a_rows.extend(row_tmp.iter().map(|&v| v / norm));
        sys.b_rhs.push(b_val / norm);
        sys.row_err_norm.push(raw_err / norm);
    }
    sys.row_kinds.push(kind);
    RowPushStatus::Ok
}

// ---------------------------------------------------------------------------
// 4. Shared Compact Linear Algebra, Boxed LP & Zero-Dim Primitives
// ---------------------------------------------------------------------------

fn build_dropped_ineq_rows(
    prob: &NormalizedProblem<'_>,
    n_red: usize,
    p_eff: usize,
) -> (Vec<DroppedInqRow>, bool) {
    let raw = prob.raw;
    let (n_orig, m_raw, p_orig) = (prob.n_orig, raw.m, prob.p_orig);
    if raw.n_eq != prob.rank_eq || prob.m_ineq + raw.n_eq >= m_raw {
        return (Vec::new(), false);
    }
    let has_eq = prob.rank_eq > 0;
    if has_eq
        && (prob.nullspace_z.len() != n_orig * n_red
            || prob.z0_const.len() != n_orig
            || prob.z0_th.len() != n_orig * p_eff)
    {
        return (Vec::new(), false);
    }
    if !has_eq && n_red != n_orig {
        return (Vec::new(), false);
    }
    let n_dropped = m_raw - prob.m_ineq - raw.n_eq;
    if n_dropped > 32 {
        return (Vec::new(), false);
    }
    let mut skip = vec![false; m_raw];
    for &eq_u32 in raw.eq {
        if (eq_u32 as usize) < m_raw {
            skip[eq_u32 as usize] = true;
        }
    }
    for &oi in &prob.ineq_orig_indices {
        if oi < m_raw {
            skip[oi] = true;
        }
    }
    let g_n4 = crate::kkt_precomp::higham_gamma_kkt(n_orig + 4);
    let g_np4 = crate::kkt_precomp::higham_gamma_kkt(n_orig + p_orig + 6);
    let mut col_buf = vec![0.0f64; n_orig];
    let mut a_red_err = vec![0.0f64; n_red];
    let mut u_th_err = vec![0.0f64; p_eff];
    let mut out = Vec::with_capacity(n_dropped);
    for oi in 0..m_raw {
        if skip[oi] {
            continue;
        }
        let a_orig = &raw.a[oi * n_orig..(oi + 1) * n_orig];
        let bth_orig = &raw.b_th[oi * p_orig..(oi + 1) * p_orig];
        let mut a_red = vec![0.0f64; n_red];
        let a_red_err_l2 = if has_eq {
            for j in 0..n_red {
                let mut abs_s = 0.0f64;
                for i in 0..n_orig {
                    let zij = prob.nullspace_z[i * n_red + j];
                    col_buf[i] = zij;
                    abs_s = fmadd(a_orig[i].abs(), zij.abs(), abs_s);
                }
                let (hi, lo) = eft_dot(a_orig, &col_buf);
                a_red[j] = hi + lo;
                a_red_err[j] = g_n4 * abs_s;
            }
            overflow_safe_l2(&a_red_err) * (1.0 + g_n4)
        } else {
            a_red.copy_from_slice(a_orig);
            0.0
        };

        let (bt_hi, bt_lo) = eft_dot(bth_orig, &prob.theta_center);
        let (s1, e1) = two_sum(raw.b[oi], bt_hi);
        let mut abs_b = raw.b[oi].abs();
        for j in 0..p_orig {
            abs_b = fmadd(bth_orig[j].abs(), prob.theta_center[j].abs(), abs_b);
        }
        let b_norm = if has_eq {
            let (az_hi, az_lo) = eft_dot(a_orig, &prob.z0_const);
            let (s2, e2) = two_sum(s1, -az_hi);
            for i in 0..n_orig {
                abs_b = fmadd(a_orig[i].abs(), prob.z0_const[i].abs(), abs_b);
            }
            s2 + (e2 + e1 + bt_lo - az_lo)
        } else {
            s1 + (e1 + bt_lo)
        };
        let b_lo = b_norm - 2.0 * g_np4 * abs_b - 1e-300;

        let mut u_th = vec![0.0f64; p_eff];
        for t in 0..p_eff {
            let oj = prob.free_param_indices[t];
            let bt_s = bth_orig[oj] * prob.theta_scale[oj];
            if has_eq {
                let mut abs_t = bt_s.abs();
                for i in 0..n_orig {
                    let zt = prob.z0_th[i * p_eff + t];
                    col_buf[i] = zt;
                    abs_t = fmadd(a_orig[i].abs(), zt.abs(), abs_t);
                }
                let (hi, lo) = eft_dot(a_orig, &col_buf);
                let (us, ue) = two_sum(hi, -bt_s);
                u_th[t] = us + (ue + lo);
                u_th_err[t] = g_n4 * abs_t;
            } else {
                u_th[t] = -bt_s;
                u_th_err[t] = f64::EPSILON * bt_s.abs();
            }
        }
        let u_th_err_l2 = overflow_safe_l2(&u_th_err) * (1.0 + g_n4);
        if !a_red_err_l2.is_finite()
            || !u_th_err_l2.is_finite()
            || !b_lo.is_finite()
            || a_red.iter().any(|v| !v.is_finite())
            || u_th.iter().any(|v| !v.is_finite())
        {
            return (Vec::new(), false);
        }
        out.push(DroppedInqRow {
            a_red,
            a_red_err_l2,
            u_th,
            u_th_err_l2,
            b_lo,
        });
    }
    (out, true)
}

#[inline]
pub(super) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s = fmadd(x, y, s);
    }
    s
}

#[inline]
fn negate_and_l1(src: &[f64], dst: &mut [f64]) -> f64 {
    let mut l1 = 0.0f64;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = -s;
        l1 += s.abs();
    }
    l1
}

/// Compute `out = mat^T * v` for row-major `rows x cols` matrix `mat`.
#[inline]
pub(super) fn mat_t_mul(mat: &[f64], rows: usize, cols: usize, v: &[f64], out: &mut [f64]) {
    out[..cols].fill(0.0);
    for i in 0..rows {
        let vi = v[i];
        if vi == 0.0 {
            continue;
        }
        let row = &mat[i * cols..(i + 1) * cols];
        for c in 0..cols {
            out[c] = fmadd(row[c], vi, out[c]);
        }
    }
}

/// Accumulate `out += mat * v` for row-major `rows x cols` matrix `mat`.
#[inline]
pub(super) fn mat_mul_add(mat: &[f64], rows: usize, cols: usize, v: &[f64], out: &mut [f64]) {
    for i in 0..rows {
        out[i] += dot_f64(&mat[i * cols..(i + 1) * cols], &v[..cols]);
    }
}

/// Solve `min c^T v s.t. A_rows v <= b_rows, -box_bound <= v_j <= box_bound` via `DualSimplexLp`.
pub(super) fn solve_boxed_dual_simplex_lp(
    dim: usize,
    c_obj: &[f64],
    mut lp_a: Vec<f64>,
    mut lp_b: Vec<f64>,
    box_bound: f64,
) -> LpCert {
    let m_base = lp_b.len();
    lp_a.reserve(2 * dim * dim);
    lp_b.reserve(2 * dim);
    for col in 0..dim {
        for sgn in [1.0f64, -1.0f64] {
            for j in 0..dim {
                lp_a.push(if j == col { sgn } else { 0.0 });
            }
            lp_b.push(box_bound);
        }
    }
    let mut lp = DualSimplexLp::empty();
    lp.reset_in_place(dim, c_obj, &lp_a, &lp_b);
    lp.set_max_iters((m_base + dim).saturating_mul(16).clamp(256, 4096));
    lp.solve()
}

pub(super) fn fill_unit_at_cols(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    idxs: &[usize],
    out: &mut Vec<f64>,
) -> bool {
    let (n_red, k) = (prob.n_red, idxs.len());
    out.resize(n_red * k, 0.0);
    for (c, &idx) in idxs.iter().enumerate() {
        let nrm = pre.a_norms[idx];
        if !nrm.is_finite() || !(nrm > 0.0) {
            return false;
        }
        let row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let inv = 1.0 / nrm;
        for i in 0..n_red {
            out[i * k + c] = if inv.is_finite() {
                row[i] * inv
            } else {
                row[i] / nrm
            };
        }
    }
    true
}

pub(super) fn factor_active_at_qr(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    active_ineq: &[usize],
    sc: &mut PsdScratch,
) -> Option<f64> {
    let (n_red, k) = (prob.n_red, active_ineq.len());
    if !fill_unit_at_cols(prob, pre, active_ineq, &mut sc.at_norm)
        || !pivoted_qr_or_licq_into(
            &sc.at_norm[..n_red * k],
            n_red,
            k,
            1e-13,
            1e-13,
            &mut sc.qr_a,
        )
    {
        return None;
    }
    let r00 = sc.qr_a.qr[0].abs();
    let rcond = if r00 > 0.0 {
        sc.qr_a.qr[(k - 1) * k + (k - 1)].abs() / r00
    } else {
        0.0
    };
    if rcond < 1e-12 {
        let svd = jacobi_svd(&sc.at_norm[..n_red * k], n_red, k);
        let (s0, s_last) = (
            svd.s.first().copied().unwrap_or(0.0),
            svd.s.last().copied().unwrap_or(0.0),
        );
        return (s0 > 0.0 && (s_last / s0) >= 1e-13).then_some(s_last / s0);
    }
    Some(rcond)
}

pub(super) fn check_active_rows_full_rank(
    prob: &NormalizedProblem<'_>,
    pre: &PsdPrecomp,
    idxs: &[usize],
    sc: &mut PsdScratch,
) -> bool {
    let (n_red, k) = (prob.n_red, idxs.len());
    k == 0
        || (k <= n_red
            && fill_unit_at_cols(prob, pre, idxs, &mut sc.at_norm)
            && pivoted_qr_or_licq_into(
                &sc.at_norm[..n_red * k],
                n_red,
                k,
                1e-12,
                1e-12,
                &mut sc.qr_a,
            ))
}

pub(super) fn build_a_nh_qr(
    pre: &PsdPrecomp,
    idxs: &[usize],
    skip: Option<usize>,
    buf: &mut Vec<f64>,
    qr: &mut PivotedQr,
) -> usize {
    let d_h = pre.d_h;
    let cols = idxs.len() - usize::from(skip.is_some());
    if d_h == 0 || cols == 0 {
        return 0;
    }
    buf.resize(d_h * cols, 0.0);
    let mut c = 0usize;
    for &idx in idxs {
        if skip == Some(idx) {
            continue;
        }
        let row_nh = &pre.a_nh[idx * d_h..(idx + 1) * d_h];
        for i in 0..d_h {
            buf[i * cols + c] = row_nh[i];
        }
        c += 1;
    }
    pivoted_qr_into(&buf[..d_h * cols], d_h, cols, 1e-12, qr);
    // Each column of `buf` is a unit normal projected onto `N_H` (`||col||_2 <= 1`),
    // so pivots `<= 1e-12` are within the SVD nullspace orthogonality noise floor.
    let mut eff_rank = 0usize;
    while eff_rank < qr.rank && qr.qr[eff_rank * cols + eff_rank].abs() > 1e-12 {
        eff_rank += 1;
    }
    qr.rank = eff_rank;
    qr.rank
}

#[inline]
pub(super) fn qr_back_sub(qr: &PivotedQr, rhs: &[f64], out: &mut [f64]) -> bool {
    let k = qr.n;
    for i in (0..k).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..k {
            s = fmadd(-qr.qr[i * k + j], out[j], s);
        }
        let diag = qr.qr[i * k + i];
        if !diag.is_finite() || diag == 0.0 {
            return false;
        }
        out[i] = s / diag;
    }
    true
}

/// Solve `R^T y = P^T rhs_orig` and apply `Q` (`out = Q_1 (R^T)^{-1} P^T rhs_orig`).
#[inline]
pub(super) fn qr_forward_sub_rt(qr: &PivotedQr, rhs_orig: &[f64], out: &mut [f64]) -> bool {
    let k = qr.n;
    out.fill(0.0);
    for i in 0..k {
        let mut s = rhs_orig[qr.perm[i]];
        for j in 0..i {
            s = fmadd(-qr.qr[j * k + i], out[j], s);
        }
        let diag = qr.qr[i * k + i];
        if !diag.is_finite() || diag == 0.0 {
            return false;
        }
        out[i] = s / diag;
    }
    qr_apply_q(qr, out);
    true
}

#[inline]
pub(super) fn qr_apply_q(qr: &PivotedQr, vec: &mut [f64]) {
    for k in (0..qr.m.min(qr.n)).rev() {
        let beta = qr.tau[k];
        if beta == 0.0 {
            continue;
        }
        let mut dot = vec[k];
        for i in (k + 1)..qr.m {
            dot = fmadd(qr.qr[i * qr.n + k], vec[i], dot);
        }
        let scale = beta * dot;
        vec[k] -= scale;
        for i in (k + 1)..qr.m {
            vec[i] = fmadd(-scale, qr.qr[i * qr.n + k], vec[i]);
        }
    }
}

#[inline]
pub(super) fn lift_psd_z_col(
    pre: &PsdPrecomp,
    direct_raw: bool,
    r_n: usize,
    qr_b: &PivotedQr,
    y_u: &[f64],
    dh_buf: &mut Vec<f64>,
    out_z: &mut [f64],
) {
    let n_red = pre.n_red;
    if direct_raw {
        out_z[..n_red].copy_from_slice(&y_u[..n_red]);
        return;
    }
    out_z[..n_red].fill(0.0);
    mat_mul_add(&pre.v_h, n_red, pre.r_h, &y_u[..pre.r_h], out_z);
    if r_n > 0 {
        let d_h = pre.d_h;
        dh_buf.resize(d_h, 0.0);
        dh_buf[..r_n].copy_from_slice(&y_u[pre.r_h..pre.r_h + r_n]);
        dh_buf[r_n..d_h].fill(0.0);
        qr_apply_q(qr_b, &mut dh_buf[..d_h]);
        mat_mul_add(&pre.n_h, n_red, d_h, &dh_buf[..d_h], out_z);
    }
}

#[inline]
fn pow2_scale_pair(val: f64) -> (f64, f64) {
    if !val.is_finite() || !(val > 0.0) {
        return (1.0, 1.0);
    }
    let exp_bits = ((val.to_bits() >> 52) & 0x7ff) as i32;
    let shift = if exp_bits == 0 {
        -1022
    } else {
        (exp_bits - 1023).clamp(-1000, 1000)
    };
    (
        f64::from_bits(((1023 + shift) as u64) << 52),
        f64::from_bits(((1023 - shift) as u64) << 52),
    )
}

fn evaluate_psd_zero_dim(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    ws: &mut KktWorkspace,
    run_cheb: bool,
) -> KktEvalResult {
    let p_eff = prob.p_eff;
    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);
    let mut row_tmp = vec![0.0f64; p_eff];
    let mut is_degen = false;
    let mut max_inact_u_norm = 0.0f64;
    let mut max_inact_raw_err = 0.0f64;
    let mut inact_dropped_near_const = false;
    for i in 0..prob.m_ineq {
        let s_g_l1 = negate_and_l1(&prob.b_th_ineq[i * p_eff..(i + 1) * p_eff], &mut row_tmp);
        let b_val = prob.b_ineq[i];
        match push_psd_halfspace(
            &row_tmp,
            b_val,
            b_val.abs(),
            s_g_l1,
            1e-13,
            4e-16,
            RowKind::Inactive(i as u32),
            &mut sys,
            &mut is_degen,
            Some((
                &mut max_inact_u_norm,
                &mut max_inact_raw_err,
                &mut inact_dropped_near_const,
                4.0 * f64::EPSILON,
            )),
        ) {
            RowPushStatus::Ok | RowPushStatus::IdTight => {}
            RowPushStatus::ConstInfeas => {
                ws.recycle_sys(sys);
                return make_infeas_psd(key, &[], 0, p_eff);
            }
            RowPushStatus::NonFinite => {
                ws.recycle_sys(sys);
                return KktEvalResult::NumericalError("non-finite zero-dim halfspace".into());
            }
        }
    }
    append_domain_rows(
        prob,
        &mut sys.a_rows,
        &mut sys.b_rhs,
        &mut sys.row_err_norm,
        &mut sys.row_kinds,
    );
    sys.q_rows = sys.b_rhs.len();
    sys.used_qr_protection = true;
    sys.is_degen_primal = is_degen;
    sys.tier1_gram_amp = f64::INFINITY;
    sys.tier1_inv_r_fro = f64::INFINITY;
    sys.f_u_fro = f64::INFINITY;
    sys.tier1_factor = CachedTier1Factor::None;
    sys.psd_max_inact_u_norm = max_inact_u_norm;
    sys.psd_max_inact_raw_err = max_inact_raw_err;
    sys.psd_inact_dropped_near_const = inact_dropped_near_const;
    finalize_psd_cheb_and_kkt(prob, key, sys, r_cut, ws, run_cheb)
}

fn make_infeas_psd(
    key: &ActiveSetKey,
    active_ineq: &[usize],
    n_red: usize,
    p_eff: usize,
) -> KktEvalResult {
    KktEvalResult::Evaluated {
        sys: KktSystem {
            key: key.clone(),
            active_ineq: active_ineq.to_vec(),
            q_rows: 0,
            p_eff,
            a_rows: Vec::new(),
            b_rhs: Vec::new(),
            row_err_norm: Vec::new(),
            row_raw_grad_norm: Vec::new(),
            row_kinds: Vec::new(),
            f_z_red: vec![0.0; n_red * p_eff],
            g_z_red: vec![0.0; n_red],
            f_lam: vec![0.0; active_ineq.len() * p_eff],
            g_lam: vec![0.0; active_ineq.len()],
            used_qr_protection: true,
            used_eft_ir: false,
            used_nullspace: false,
            is_degen_dual: false,
            is_degen_primal: false,
            tier1_gram_amp: f64::INFINITY,
            tier1_inv_r_fro: f64::INFINITY,
            tier2_a_sigma_min_lb: 0.0,
            f_u_fro: f64::INFINITY,
            tier1_factor: CachedTier1Factor::None,
            halfspace_gen: 0,
            psd_max_inact_u_norm: f64::INFINITY,
            psd_max_inact_raw_err: f64::INFINITY,
            psd_inact_dropped_near_const: true,
            ambiguous_radius_kept: false,
        },
        cheb: ChebLpResult {
            status: ChebStatus::Infeasible,
            center: CenterVec::new(),
            radius: f64::NEG_INFINITY,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: -1.0,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations: 0,
        },
        max_kkt_residual: 0.0,
    }
}
