//! Analytical Chebyshev-ball KKT audit, EFT-IR affine-law polish, and ball center recalibration.
//!
//! # Architectural Boundary
//! Certifies that an accepted critical region's affine primal/dual laws satisfy the `<= 1e-9`
//! scaled KKT contract across its entire inscribed Chebyshev ball before `minrep` and export.
//! Evaluates full-ball five-metric KKT upper bounds (stationarity, active primal equality, inactive
//! primal inequality, dual non-negativity, and complementarity), escalates ill-conditioned or
//! boundary-ambiguous regions to in-place Tier-2 Householder QR + EFT-IR law/halfspace polishing,
//! and falls back on the cold `> 1e-9` path to [`crate::kkt_dd::dd_solve_and_assemble_tier2_ws`]
//! 106-bit `Dd` active-KKT law and halfspace polish.
//!
//! # Primary Types & Entry Points
//! - [`PolishExportOutcome`]: Pre-`minrep` polish verdict (`KeepRegion`, `DemoteThin`, or `Prune`).
//! - [`try_certified_tier1_export_bound`]: Analytical Higham backward/forward-error ball KKT upper
//!   bound (`<= 5e-10`) with unconditional `s_min >= r_b` ball containment for Tier-1 regions.
//! - [`polish_region_for_export`], [`polish_region_for_export_with_slack`], & [`polish_region_law_ball`]:
//!   Full-ball KKT certification, center recalibration, and EFT-IR polish routines.
//! - [`check_orig_kkt_detail_ws`], [`min_nominal_slack_on_sys`], & [`tighten_cheb_r_upper_slices`]:
//!   Original-space KKT residual verifier, nominal slack evaluator, and basis upper-bound tightener.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, eft_dot_value, two_prod, two_sum};
use empqp_core::linalg::{
    cert_below_from_y_f64, neumaier_dot, neumaier_dot_with_err, pivoted_qr, qr_rank_and_rcond,
    qr_solve_ls, qr_solve_ls_into, verify_kkt_orig_view_ws, KktResiduals, PivotedQr,
    RowEquilibratedKktSolver,
};
use empqp_core::lp::{solve_chebyshev_ball_lp, CenterVec, ChebLpResult, ChebStatus};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ProblemClass;

use crate::kkt::{
    max_fail_closed, overflow_safe_l2, pos_fail_closed, solve_cheb_lp_sys, EqPrecomp, KktSystem,
    KktWorkspace,
};
pub(crate) use crate::kkt_precomp::bound_inv_lh_l2_raw;
use crate::kkt_tier2::{
    polish_kkt_laws_and_halfspaces_in_place, reanchor_tier2_laws_at_center_exact,
    refresh_tier2_anchored_halfspaces_in_place,
};

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PolishExportOutcome {
    KeepRegion(f64),
    DemoteThin,
    Prune,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct BallMetrics5 {
    pub(crate) fast_max: f64,
    pub(crate) cert_max: f64,
    pub(crate) ball_max: f64,
    pub(crate) ball_dual_sc: f64,
    pub(crate) ball_ineq_sc: f64,
    pub(crate) ball_comp_obj_sc: f64,
    pub(crate) non_dual_fast_max: f64,
    pub(crate) non_dual_cert_max: f64,
    pub(crate) red_dual_sens_base: f64,
    pub(crate) tier2_dual_sens_base: f64,
    pub(crate) worst_t: usize,
}

impl BallMetrics5 {
    #[inline]
    fn all_inf(worst_t: usize) -> Self {
        Self {
            fast_max: f64::INFINITY,
            cert_max: f64::INFINITY,
            ball_max: f64::INFINITY,
            ball_dual_sc: f64::INFINITY,
            ball_ineq_sc: f64::INFINITY,
            ball_comp_obj_sc: f64::INFINITY,
            non_dual_fast_max: f64::INFINITY,
            non_dual_cert_max: f64::INFINITY,
            red_dual_sens_base: f64::INFINITY,
            tier2_dual_sens_base: f64::INFINITY,
            worst_t,
        }
    }
}

macro_rules! stack_or_heap_buf {
    ($name:ident, $ty:ty, $len:expr, $cap:expr, $init:expr) => {
        let _sh_len = $len;
        let _sh_init: $ty = $init;
        let mut _sh_stack = [_sh_init; $cap];
        let mut _sh_heap = Vec::new();
        let $name: &mut [$ty] = if _sh_len <= $cap {
            &mut _sh_stack[.._sh_len]
        } else {
            _sh_heap.resize(_sh_len, _sh_init);
            &mut _sh_heap[..]
        };
    };
}
pub(crate) use stack_or_heap_buf;

macro_rules! stack_or_heap_f64 {
    ($name:ident, $len:expr, $cap:expr) => {
        crate::kkt_polish::stack_or_heap_buf!($name, f64, $len, $cap, 0.0f64);
    };
    ($name:ident, $len:expr, $cap:expr, $init:expr) => {
        crate::kkt_polish::stack_or_heap_buf!($name, f64, $len, $cap, $init);
    };
}
pub(crate) use stack_or_heap_f64;

#[inline(always)]
fn div_pos_or_inf(num: f64, den: f64) -> f64 {
    if den > 0.0 && den.is_finite() && num.is_finite() {
        num / den
    } else {
        f64::INFINITY
    }
}

#[inline]
fn eft_eval_affine_vec(f_mat: &[f64], g_vec: &[f64], x: &[f64], out: &mut [f64]) {
    let p = x.len();
    for (i, dst) in out.iter_mut().enumerate() {
        let (hi, lo) = eft_dot(&f_mat[i * p..(i + 1) * p], x);
        let (s, e) = two_sum(g_vec[i], hi);
        *dst = s + (e + lo);
    }
}

#[inline]
fn eval_active_at_lam_res_eft(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    rhs: &[f64],
    rhs_lo: &[f64],
    lam: &[f64],
    ca: &mut [f64],
    mut out_sr: Option<&mut [f64]>,
) -> f64 {
    let (n, k) = (prob.n_red, active_ineq.len());
    let mut inf_nrm = 0.0f64;
    for i in 0..n {
        for (c, &idx) in active_ineq.iter().enumerate() {
            ca[c] = prob.a_ineq[idx * n + i];
        }
        let (atl_hi, atl_lo) = eft_dot(&ca[..k], &lam[..k]);
        let (s, e) = two_sum(rhs[i], -atl_hi);
        let ri = s + (e + rhs_lo[i] - atl_lo);
        if let Some(ref mut dst) = out_sr {
            dst[i] = ri;
        }
        inf_nrm = max_fail_closed(inf_nrm, ri.abs());
    }
    inf_nrm
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_tier1_dual_sens_base(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    h_red_is_diag: bool,
    inv_lh_diag: &[f64],
    inv_lh_fro: f64,
    inv_lh_lower: &[f64],
    inv_lh_rho: f64,
    r_stat_ub: &[f64],
) -> f64 {
    let inv_lh_r_stat_l2 = bound_inv_lh_l2_raw(
        prob,
        h_red_is_diag,
        inv_lh_diag,
        inv_lh_fro,
        inv_lh_lower,
        inv_lh_rho,
        r_stat_ub,
    );
    if sys.tier1_inv_r_fro.is_finite() && inv_lh_r_stat_l2.is_finite() {
        1.1 * sys.tier1_inv_r_fro * inv_lh_r_stat_l2
    } else {
        f64::INFINITY
    }
}

#[inline]
fn tier2_dual_shift_r(
    r: usize,
    active_idx: usize,
    dir_shifts: Option<&[f64]>,
    sens_base: f64,
    a_ineq_norms: Option<&[f64]>,
) -> f64 {
    if let Some(ds) = dir_shifts {
        if r < ds.len() {
            let s = ds[r];
            return if s.is_finite() && s >= 0.0 {
                s
            } else {
                f64::INFINITY
            };
        }
    }
    if sens_base > 0.0 {
        let a_nrm = a_ineq_norms.map_or(0.0, |v| v[active_idx]);
        div_pos_or_inf(sens_base, a_nrm)
    } else {
        0.0
    }
}

#[inline(always)]
fn aggregate_ball_metrics_5(
    ball_stat: f64,
    col_stat: f64,
    ball_prim: f64,
    col_prim: f64,
    ball_ineq: f64,
    ball_dual: f64,
    ball_comp: f64,
) -> (f64, f64, f64) {
    let non_dual_ball = max_fail_closed(
        max_fail_closed(ball_stat, ball_prim),
        max_fail_closed(ball_ineq, ball_comp),
    );
    let ball_max = max_fail_closed(non_dual_ball, ball_dual);
    let non_dual_fast = max_fail_closed(non_dual_ball, max_fail_closed(col_stat, col_prim));
    let fast_max = max_fail_closed(non_dual_fast, ball_dual);
    (ball_max, non_dual_fast, fast_max)
}

#[inline]
fn ball_comp_obj_scaled(
    prob: &NormalizedProblem<'_>,
    z_c: &[f64],
    center: &[f64],
    sum_comp: f64,
) -> f64 {
    if !sum_comp.is_finite() {
        f64::INFINITY
    } else if sum_comp > 5e-10 {
        let j_c = eval_orig_obj_at(prob, z_c, center);
        if j_c.is_finite() {
            sum_comp / (1.0 + j_c.abs())
        } else {
            f64::INFINITY
        }
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_exported_orig_row_ball(
    prob: &NormalizedProblem<'_>,
    orig_idx: usize,
    f_orig: &[f64],
    th_o: &[f64],
    z_orig_exp: &[f64],
    f_orig_col: &mut [f64],
    u_exp: &mut [f64],
) -> (f64, f64) {
    let (n_orig, p_orig, p_eff) = (prob.n_orig, prob.p_orig, prob.p_eff);
    let a_row_orig = &prob.raw.a[orig_idx * n_orig..(orig_idx + 1) * n_orig];
    let (az_hi, az_lo) = eft_dot(a_row_orig, z_orig_exp);
    let (bt_hi, bt_lo) = eft_dot(
        &prob.raw.b_th[orig_idx * p_orig..(orig_idx + 1) * p_orig],
        th_o,
    );
    let (s1, e1) = two_sum(-prob.raw.b[orig_idx], -bt_hi);
    let (s2, e2) = two_sum(s1, az_hi);
    let d_exp = s2 + (e1 + e2 - bt_lo + az_lo);
    for fj in 0..p_eff {
        let oj = prob.free_param_indices[fj];
        for i in 0..n_orig {
            f_orig_col[i] = f_orig[i * p_orig + oj];
        }
        u_exp[fj] = empqp_core::eft::eft_affine_eval(
            -prob.raw.b_th[orig_idx * p_orig + oj],
            a_row_orig,
            f_orig_col,
        ) * prob.theta_scale[oj];
    }
    (d_exp, overflow_safe_l2(u_exp))
}

/// Cold-path certified lower bound on `sigma_min(A_tilde_act)` for Tier-2 / EFT-IR dual sensitivity.
#[cold]
#[inline(never)]
fn tier2_active_sigma_min_lb(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    a_ineq_norms: &[f64],
) -> f64 {
    if sys.active_ineq.is_empty() {
        return 1.0;
    }
    if sys.tier2_a_sigma_min_lb > 0.0 && sys.tier2_a_sigma_min_lb.is_finite() {
        return sys.tier2_a_sigma_min_lb;
    }
    crate::kkt_tier2_solve::compute_active_a_sigma_min_lb(prob, &sys.active_ineq, a_ineq_norms)
}

/// Cold-path original-space objective `J(z, theta) = 0.5 z^T H z + (f + F_th theta)^T z`,
/// evaluated only when unscaled active complementarity `sum_r |lam_r * r_r| > 5e-10`.
#[cold]
#[inline(never)]
fn eval_orig_obj_at(prob: &NormalizedProblem<'_>, z_red: &[f64], center: &[f64]) -> f64 {
    let (n_orig, p_orig) = (prob.n_orig, prob.p_orig);
    stack_or_heap_f64!(th_orig, p_orig, 32);
    stack_or_heap_f64!(z_orig, n_orig, 64);
    prob.theta_norm_to_orig(center, th_orig);
    prob.z_red_to_orig(z_red, center, z_orig);
    let raw = prob.raw;
    let mut quad = 0.0f64;
    let mut lin = 0.0f64;
    for i in 0..n_orig {
        let zi = z_orig[i];
        let mut hz_i = 0.0f64;
        for j in 0..n_orig {
            hz_i = fmadd(raw.h_sym(i, j), z_orig[j], hz_i);
        }
        quad = fmadd(zi, hz_i, quad);
        let ft_i = raw.f[i] + eft_dot_value(&raw.f_th[i * p_orig..(i + 1) * p_orig], th_orig);
        lin = fmadd(ft_i, zi, lin);
    }
    0.5 * quad + lin
}

pub(crate) fn check_orig_kkt_detail_ws(
    eq_qr: &Option<(PivotedQr, Vec<f64>)>,
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    theta_norm: &[f64],
) -> KktResiduals {
    check_orig_kkt_detail_ws_with_recovery(eq_qr, prob, sys, theta_norm).0
}

/// Same as `check_orig_kkt_detail_ws`, additionally returning `true` iff `recover_point_duals_at`
/// replaced `sys`'s stored affine dual multipliers to achieve a smaller residual.
pub(crate) fn check_orig_kkt_detail_ws_with_recovery(
    eq_qr: &Option<(PivotedQr, Vec<f64>)>,
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    theta_norm: &[f64],
) -> (KktResiduals, bool) {
    let (n_red, k) = (prob.n_red, sys.active_ineq.len());
    stack_or_heap_f64!(zl_buf, n_red + k, 128);
    let (z_red, lam_act) = zl_buf.split_at_mut(n_red);
    eft_eval_affine_vec(&sys.f_z_red, &sys.g_z_red, theta_norm, z_red);
    eft_eval_affine_vec(&sys.f_lam, &sys.g_lam, theta_norm, lam_act);
    let res =
        verify_orig_kkt_from_reduced(prob, eq_qr, &sys.active_ineq, theta_norm, z_red, lam_act);
    if res.max_scaled <= 1e-9 || res.primal > 1e-9 || k == 0 || n_red == 0 {
        return (res, false);
    }
    if recover_point_duals_at(prob, &sys.active_ineq, theta_norm, z_red, lam_act) {
        let res2 =
            verify_orig_kkt_from_reduced(prob, eq_qr, &sys.active_ineq, theta_norm, z_red, lam_act);
        if res2.max_scaled < res.max_scaled {
            return (res2, true);
        }
    }
    (res, false)
}

/// Stack-only column-pivoted Householder QR (`m >= n`, `m, n <= 32`) returning `(rank, rcond)`.
fn stack_pivoted_qr_factor(
    a: &mut [f64],
    m: usize,
    n: usize,
    rtol: f64,
    tau: &mut [f64],
    perm: &mut [usize],
) -> (usize, f64) {
    for c in 0..n {
        perm[c] = c;
        tau[c] = 0.0;
    }
    let mut r00 = 0.0f64;
    for col in 0..n {
        let (mut piv, mut best_n2) = (col, -1.0f64);
        for j in col..n {
            let mut s = 0.0f64;
            for i in col..m {
                let v = a[i * n + j];
                s = fmadd(v, v, s);
            }
            if s > best_n2 {
                best_n2 = s;
                piv = j;
            }
        }
        if piv != col {
            perm.swap(col, piv);
            for i in 0..m {
                a.swap(i * n + col, i * n + piv);
            }
        }
        let norm = best_n2.sqrt();
        if col == 0 {
            r00 = norm;
            if !norm.is_finite() || norm <= 0.0 {
                return (0, 0.0);
            }
        } else if !norm.is_finite() || norm <= rtol * r00 {
            return (col, 0.0);
        }
        let x0 = a[col * n + col];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_norm2 = 1.0f64;
        for i in (col + 1)..m {
            let vi = a[i * n + col] / v0;
            a[i * n + col] = vi;
            v_norm2 = fmadd(vi, vi, v_norm2);
        }
        let beta = 2.0 / v_norm2;
        a[col * n + col] = alpha;
        tau[col] = beta;
        for j in (col + 1)..n {
            let mut dot = a[col * n + j];
            for i in (col + 1)..m {
                dot = fmadd(a[i * n + col], a[i * n + j], dot);
            }
            let sc = beta * dot;
            a[col * n + j] -= sc;
            for i in (col + 1)..m {
                a[i * n + j] = fmadd(-sc, a[i * n + col], a[i * n + j]);
            }
        }
    }
    let r_last = a[(n - 1) * n + (n - 1)].abs();
    let rcond = if r00 > 0.0 && r_last.is_finite() {
        (r_last / r00).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (n, rcond)
}

/// Zero-allocation least-squares solve for a full-rank factor from [`stack_pivoted_qr_factor`].
fn stack_pivoted_qr_solve(
    qr: &[f64],
    tau: &[f64],
    perm: &[usize],
    m: usize,
    n: usize,
    rhs: &[f64],
    out_x: &mut [f64],
    qtb: &mut [f64],
) -> bool {
    qtb[..m].copy_from_slice(&rhs[..m]);
    for col in 0..n {
        let beta = tau[col];
        if beta == 0.0 {
            continue;
        }
        let mut dot = qtb[col];
        for i in (col + 1)..m {
            dot = fmadd(qr[i * n + col], qtb[i], dot);
        }
        let sc = beta * dot;
        qtb[col] -= sc;
        for i in (col + 1)..m {
            qtb[i] = fmadd(-sc, qr[i * n + col], qtb[i]);
        }
    }
    out_x[..n].fill(0.0);
    for i in (0..n).rev() {
        let mut s = qtb[i];
        for j in (i + 1)..n {
            s = fmadd(-qr[i * n + j], out_x[perm[j]], s);
        }
        let diag = qr[i * n + i];
        if !diag.is_finite() || diag == 0.0 {
            return false;
        }
        out_x[perm[i]] = s / diag;
    }
    true
}

/// Cold-path full saddle-point EFT-IR dual recovery at `theta_norm` for ill-conditioned `A_act`,
/// eliminating spurious `||A_act^{-T} H delta_z||` amplification while strictly verifying
/// `||H z_red + A_act^T lam* + f(theta_norm)||_inf / s_d <= 5e-10` before adopting `lam*`.
#[cold]
#[inline(never)]
fn recover_point_duals_saddle_eft_ir(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    theta_norm: &[f64],
    rhs: &[f64],
    rhs_lo: &[f64],
    out_lam: &mut [f64],
) -> bool {
    let (n, p, k) = (prob.n_red, prob.p_eff, active_ineq.len());
    let d = n + k;
    let mut kkt_mat = vec![0.0f64; d * d];
    for i in 0..n {
        let h_row = &prob.h_red[i * n..(i + 1) * n];
        kkt_mat[i * d..i * d + n].copy_from_slice(h_row);
    }
    for (r, &idx) in active_ineq.iter().enumerate() {
        let a_row = &prob.a_ineq[idx * n..(idx + 1) * n];
        for j in 0..n {
            let v = a_row[j];
            kkt_mat[j * d + (n + r)] = v;
            kkt_mat[(n + r) * d + j] = v;
        }
    }
    let Ok(solver) = RowEquilibratedKktSolver::factor(&kkt_mat, d) else {
        return false;
    };
    let mut rhs_sp = vec![0.0f64; d];
    let mut rhs_sp_lo = vec![0.0f64; d];
    let mut f_inf = 0.0f64;
    if prob.rank_eq == 0 {
        let p_orig = prob.p_orig;
        stack_or_heap_f64!(th_orig, p_orig, 32);
        prob.theta_norm_to_orig(theta_norm, th_orig);
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&prob.raw.f_th[i * p_orig..(i + 1) * p_orig], th_orig);
            let (f_hi, f_e) = two_sum(prob.raw.f[i], ft_hi);
            let f_lo = f_e + ft_lo;
            f_inf = max_fail_closed(f_inf, (f_hi + f_lo).abs());
            rhs_sp[i] = -f_hi;
            rhs_sp_lo[i] = -f_lo;
        }
        for (r, &idx) in active_ineq.iter().enumerate() {
            let orig_idx = prob.ineq_orig_indices[idx];
            let (bt_hi, bt_lo) = eft_dot(
                &prob.raw.b_th[orig_idx * p_orig..(orig_idx + 1) * p_orig],
                th_orig,
            );
            let (b_hi, b_e) = two_sum(prob.raw.b[orig_idx], bt_hi);
            rhs_sp[n + r] = b_hi;
            rhs_sp_lo[n + r] = b_e + bt_lo;
        }
    } else {
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&prob.f_th_red[i * p..(i + 1) * p], theta_norm);
            let (f_hi, f_e) = two_sum(prob.f_red[i], ft_hi);
            let f_lo = f_e + ft_lo;
            f_inf = max_fail_closed(f_inf, (f_hi + f_lo).abs());
            rhs_sp[i] = -f_hi;
            rhs_sp_lo[i] = -f_lo;
        }
        for (r, &idx) in active_ineq.iter().enumerate() {
            let (bt_hi, bt_lo) = eft_dot(&prob.b_th_ineq[idx * p..(idx + 1) * p], theta_norm);
            let (b_hi, b_e) = two_sum(prob.b_ineq[idx], bt_hi);
            rhs_sp[n + r] = b_hi;
            rhs_sp_lo[n + r] = b_e + bt_lo;
        }
    }
    let mut x_sp = vec![0.0f64; d];
    let mut ir_ws = vec![0.0f64; 4 * d];
    let Ok(ir) = solver.solve_with_eft_ir_ws(&rhs_sp, &mut x_sp, 4, &mut ir_ws) else {
        return false;
    };
    if !ir.converged {
        return false;
    }
    // 106-bit compensated RHS refinement: incorporate `rhs_sp_lo` together with the exact 106-bit
    // residual `(rhs_sp + rhs_sp_lo) - K x_sp` so `G^{-1} = O(1/alpha^2)` never amplifies 53-bit
    // RHS truncation of `b(theta)`.
    let mut rem = vec![0.0f64; d];
    let mut dx = vec![0.0f64; d];
    for _ in 0..2 {
        let mut any_nz = false;
        for i in 0..d {
            let (kx_hi, kx_lo) = eft_dot(&kkt_mat[i * d..(i + 1) * d], &x_sp);
            let (s, e) = two_sum(rhs_sp[i], -kx_hi);
            let ri = s + (e + rhs_sp_lo[i] - kx_lo);
            if !ri.is_finite() {
                return false;
            }
            if ri != 0.0 {
                any_nz = true;
            }
            rem[i] = ri;
        }
        if !any_nz {
            break;
        }
        if solver
            .solve_with_eft_ir_ws(&rem, &mut dx, 2, &mut ir_ws)
            .is_ok_and(|ir2| ir2.converged && dx.iter().all(|v| v.is_finite()))
        {
            for i in 0..d {
                x_sp[i] += dx[i];
            }
        } else {
            break;
        }
    }
    let lam_sp = &x_sp[n..d];
    if !lam_sp.iter().all(|v| v.is_finite()) {
        return false;
    }

    stack_or_heap_f64!(ca, k, 32);
    let stat_sp_inf = eval_active_at_lam_res_eft(prob, active_ineq, rhs, rhs_lo, lam_sp, ca, None);

    let ok = if prob.rank_eq == 0 {
        let mut h_inf = 0.0f64;
        for i in 0..n {
            let mut rs = 0.0f64;
            for &v in &prob.h_red[i * n..(i + 1) * n] {
                rs += v.abs();
            }
            h_inf = max_fail_closed(h_inf, rs);
        }
        let s_d_ref = 1.0 + h_inf + f_inf;
        stat_sp_inf.is_finite() && s_d_ref.is_finite() && stat_sp_inf <= 5e-10 * s_d_ref
    } else {
        let n_orig = prob.n_orig;
        let mut raw_h_inf = 0.0f64;
        for i in 0..n_orig {
            let mut rs = 0.0f64;
            for j in 0..n_orig {
                rs += prob.raw.h_sym(i, j).abs();
            }
            raw_h_inf = max_fail_closed(raw_h_inf, rs);
        }
        let mut z_l1_max = 1.0f64;
        if prob.nullspace_z.len() == n_orig * n {
            for i in 0..n_orig {
                let mut zl1 = 0.0f64;
                for &v in &prob.nullspace_z[i * n..(i + 1) * n] {
                    zl1 += v.abs();
                }
                z_l1_max = max_fail_closed(z_l1_max, zl1);
            }
        }
        let s_d_ref = 1.0 + raw_h_inf;
        stat_sp_inf.is_finite()
            && s_d_ref.is_finite()
            && z_l1_max.is_finite()
            && (z_l1_max * stat_sp_inf) <= 5e-10 * s_d_ref
    };
    if ok {
        out_lam[..k].copy_from_slice(lam_sp);
        true
    } else {
        false
    }
}

#[inline(never)]
fn recover_point_duals_at(
    prob: &NormalizedProblem<'_>,
    active_ineq: &[usize],
    theta_norm: &[f64],
    z_red: &[f64],
    out_lam: &mut [f64],
) -> bool {
    let (n, p, k) = (prob.n_red, prob.p_eff, active_ineq.len());
    if k == 0 || k > n || out_lam.len() < k {
        return false;
    }
    let use_stack = n <= 32 && k <= 32;
    stack_or_heap_f64!(at_sc, n * k, 32 * 32);
    stack_or_heap_f64!(norms, k, 32, 1.0);
    stack_or_heap_f64!(rhs, n, 32);
    stack_or_heap_f64!(rhs_lo, n, 32);
    stack_or_heap_f64!(lt, k, 32);
    stack_or_heap_f64!(sr, n, 32);
    stack_or_heap_f64!(ca, k, 32);
    stack_or_heap_f64!(dlt, k, 32);

    for (c, &idx) in active_ineq.iter().enumerate() {
        let row = &prob.a_ineq[idx * n..(idx + 1) * n];
        let nrm = row.iter().fold(0.0f64, |acc, &v| fmadd(v, v, acc)).sqrt();
        if nrm <= 0.0 || !nrm.is_finite() {
            return false;
        }
        norms[c] = nrm;
        let inv = 1.0 / nrm;
        for i in 0..n {
            at_sc[i * k + c] = row[i] * inv;
        }
    }

    let mut f_inf = 0.0f64;
    if prob.rank_eq == 0 {
        let p_orig = prob.p_orig;
        stack_or_heap_f64!(th_orig, p_orig, 32);
        prob.theta_norm_to_orig(theta_norm, th_orig);
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&prob.raw.f_th[i * p_orig..(i + 1) * p_orig], th_orig);
            let (f_hi, f_e) = two_sum(prob.raw.f[i], ft_hi);
            f_inf = max_fail_closed(f_inf, (f_hi + (f_e + ft_lo)).abs());
            let (hz_hi, hz_lo) = eft_dot(&prob.h_red[i * n..(i + 1) * n], z_red);
            let (s_hi, s_e) = two_sum(f_hi, hz_hi);
            let (r_hi, r_lo) = two_sum(-s_hi, -(s_e + f_e + ft_lo + hz_lo));
            rhs[i] = r_hi;
            rhs_lo[i] = r_lo;
        }
    } else {
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&prob.f_th_red[i * p..(i + 1) * p], theta_norm);
            let (f_hi, f_e) = two_sum(prob.f_red[i], ft_hi);
            f_inf = max_fail_closed(f_inf, (f_hi + (f_e + ft_lo)).abs());
            let (hz_hi, hz_lo) = eft_dot(&prob.h_red[i * n..(i + 1) * n], z_red);
            let (s_hi, s_e) = two_sum(f_hi, hz_hi);
            let (r_hi, r_lo) = two_sum(-s_hi, -(s_e + f_e + ft_lo + hz_lo));
            rhs[i] = r_hi;
            rhs_lo[i] = r_lo;
        }
    }

    let mut tau = [0.0f64; 32];
    let mut perm = [0usize; 32];
    let mut qtb = [0.0f64; 32];
    let mut heap_qr = None;
    let (rank, qr_rcond) = if use_stack {
        stack_pivoted_qr_factor(at_sc, n, k, 1e-13, &mut tau[..k], &mut perm[..k])
    } else {
        let qr = pivoted_qr(at_sc, n, k, 1e-13);
        let rr = qr_rank_and_rcond(&qr);
        heap_qr = Some(qr);
        rr
    };
    let mut solve_qr = |b: &[f64], x: &mut [f64]| -> bool {
        if let Some(ref qr) = heap_qr {
            qr_solve_ls(qr, b, x).is_ok()
        } else {
            stack_pivoted_qr_solve(at_sc, &tau[..k], &perm[..k], n, k, b, x, &mut qtb[..n])
        }
    };
    let mut qr_ok = rank == k && solve_qr(rhs, lt);
    if qr_ok {
        for c in 0..k {
            out_lam[c] = lt[c] / norms[c];
        }
        let _ = eval_active_at_lam_res_eft(prob, active_ineq, rhs, rhs_lo, out_lam, ca, Some(sr));
        if solve_qr(sr, dlt) {
            for c in 0..k {
                let v = out_lam[c] + dlt[c] / norms[c];
                if v.is_finite() {
                    out_lam[c] = v;
                }
            }
        }
        qr_ok = out_lam[..k].iter().all(|v| v.is_finite());
    }

    let stat_qr_inf = if qr_ok {
        eval_active_at_lam_res_eft(prob, active_ineq, rhs, rhs_lo, out_lam, ca, None)
    } else {
        f64::INFINITY
    };
    let s_d_lb = 1.0 + f_inf;
    if (!qr_ok
        || !qr_rcond.is_finite()
        || qr_rcond < 1e-3
        || !stat_qr_inf.is_finite()
        || stat_qr_inf > 1e-10 * s_d_lb)
        && recover_point_duals_saddle_eft_ir(prob, active_ineq, theta_norm, rhs, rhs_lo, out_lam)
    {
        return true;
    }
    qr_ok
}

#[inline]
fn has_eccentric_or_aspect_export_risk(prob: &NormalizedProblem<'_>) -> bool {
    if prob.is_zero_theta_center && prob.all_free_theta_scale_pow2 {
        return false;
    }
    let (mut ctr_ratio, mut s_min, mut s_max) = (0.0f64, f64::INFINITY, 0.0f64);
    for &oj in &prob.free_param_indices {
        let sc = prob.theta_scale[oj].abs();
        if sc > 0.0 && sc.is_finite() {
            ctr_ratio = ctr_ratio.max((prob.theta_center[oj] / sc).abs());
            s_min = s_min.min(sc);
            s_max = s_max.max(sc);
        } else {
            return true;
        }
    }
    !ctr_ratio.is_finite() || ctr_ratio > 1e3 || (s_min > 0.0 && s_max >= 1e5 * s_min)
}

#[inline]
fn high_cond_primal_drift_risk(prob: &NormalizedProblem<'_>, res_ub: f64, r_cut: f64) -> bool {
    prob.cond_h > 1e9
        && prob.cond_h.is_finite()
        && res_ub.is_finite()
        && prob.cond_h * res_ub.max(f64::EPSILON) > 0.1 * r_cut
}

/// Evaluate original-space KKT residual on the exact exported `(F_z_orig, g_z_orig)` primal law
/// using compensated 106-bit affine evaluation matching `empqp-verify` Stage 3 (`eval_law_eft`).
pub(crate) fn check_exported_orig_kkt_at(
    eq_qr: &Option<(PivotedQr, Vec<f64>)>,
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    f_orig: &[f64],
    g_orig: &[f64],
    theta_norm: &[f64],
) -> f64 {
    let (n_orig, n_red, p_orig, k) = (prob.n_orig, prob.n_red, prob.p_orig, sys.active_ineq.len());
    stack_or_heap_f64!(th_orig, p_orig, 32);
    stack_or_heap_f64!(z_orig_eft, n_orig, 64);
    stack_or_heap_f64!(lam_act, k, 64);
    prob.theta_norm_to_orig(theta_norm, th_orig);
    eft_eval_affine_vec(f_orig, g_orig, th_orig, z_orig_eft);
    eft_eval_affine_vec(&sys.f_lam, &sys.g_lam, theta_norm, lam_act);
    let res =
        verify_orig_kkt_from_z_orig(prob, eq_qr, &sys.active_ineq, th_orig, z_orig_eft, lam_act);
    if res.max_scaled <= 1e-9 || res.primal > 1e-9 || k == 0 || n_red == 0 {
        return res.max_scaled;
    }
    stack_or_heap_f64!(z_red, n_red, 64);
    eft_eval_affine_vec(&sys.f_z_red, &sys.g_z_red, theta_norm, z_red);
    if recover_point_duals_at(prob, &sys.active_ineq, theta_norm, z_red, lam_act) {
        let res2 = verify_orig_kkt_from_z_orig(
            prob,
            eq_qr,
            &sys.active_ineq,
            th_orig,
            z_orig_eft,
            lam_act,
        );
        if res2.max_scaled < res.max_scaled {
            return res2.max_scaled;
        }
    }
    res.max_scaled
}

pub(crate) fn verify_orig_kkt_from_reduced(
    prob: &NormalizedProblem<'_>,
    eq_qr: &Option<(PivotedQr, Vec<f64>)>,
    active_ineq: &[usize],
    theta_norm: &[f64],
    z_red: &[f64],
    lam_active: &[f64],
) -> KktResiduals {
    let (n, p) = (prob.n_orig, prob.p_orig);
    stack_or_heap_f64!(th_z_buf, p + n, 128);
    let (theta_orig, z_orig) = th_z_buf.split_at_mut(p);
    prob.theta_norm_to_orig(theta_norm, theta_orig);
    prob.z_red_to_orig(z_red, theta_norm, z_orig);
    verify_orig_kkt_from_z_orig(prob, eq_qr, active_ineq, theta_orig, z_orig, lam_active)
}

fn verify_orig_kkt_from_z_orig(
    prob: &NormalizedProblem<'_>,
    eq_qr: &Option<(PivotedQr, Vec<f64>)>,
    active_ineq: &[usize],
    theta_orig: &[f64],
    z_orig: &[f64],
    lam_active: &[f64],
) -> KktResiduals {
    let (n, m, p, k_eq) = (prob.n_orig, prob.raw.m, prob.p_orig, prob.raw.n_eq);
    let total = if eq_qr.is_some() {
        m + 4 * n + k_eq
    } else {
        m + (m + 2 * n)
    };
    stack_or_heap_f64!(buf, total, 1024);
    let (lam_orig, rest) = buf.split_at_mut(m);

    lam_orig.fill(0.0);
    for (r, &ii) in active_ineq.iter().enumerate() {
        lam_orig[prob.ineq_orig_indices[ii]] = lam_active[r];
    }

    if let Some((ref qr, ref col_norms)) = *eq_qr {
        let raw = prob.raw;
        let (rhs, eq_rest) = rest.split_at_mut(n);
        let (g_hi_buf, eq_rest) = eq_rest.split_at_mut(n);
        let (g_lo_buf, eq_rest) = eq_rest.split_at_mut(n);
        let (qtb_ws, lam_tilde) = eq_rest.split_at_mut(n);
        let mut h_inf = 0.0f64;
        let mut lin_inf = 0.0f64;
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&raw.f_th[i * p..(i + 1) * p], theta_orig);
            let (c_hi, c_lo) = two_sum(raw.f[i], ft_hi);
            let c_i = c_hi + (c_lo + ft_lo);
            lin_inf = max_fail_closed(lin_inf, c_i.abs());
            let mut g_hi = c_hi;
            let mut g_lo = c_lo + ft_lo;
            let mut row_s = 0.0f64;
            for j in 0..n {
                let hij = raw.h_sym(i, j);
                row_s += hij.abs();
                let (p_hi, p_lo) = two_prod(hij, z_orig[j]);
                let (s_hi, s_lo) = two_sum(g_hi, p_hi);
                g_hi = s_hi;
                g_lo += s_lo + p_lo;
            }
            h_inf = max_fail_closed(h_inf, row_s);
            for &ii in active_ineq {
                let orig_idx = prob.ineq_orig_indices[ii];
                let (p_hi, p_lo) = two_prod(raw.a[orig_idx * n + i], lam_orig[orig_idx]);
                let (s_hi, s_lo) = two_sum(g_hi, p_hi);
                g_hi = s_hi;
                g_lo += s_lo + p_lo;
            }
            g_hi_buf[i] = g_hi;
            g_lo_buf[i] = g_lo;
            rhs[i] = -(g_hi + g_lo);
        }
        if qr_solve_ls_into(qr, rhs, &mut lam_tilde[..k_eq], qtb_ws).is_ok() {
            for c in 0..k_eq {
                let orig_idx = raw.eq[c] as usize;
                lam_orig[orig_idx] = if col_norms[c] > 0.0 {
                    lam_tilde[c] / col_norms[c]
                } else {
                    0.0
                };
            }
        }
        let s_d = 1.0 + h_inf + lin_inf;

        // Single-pass primal/dual/complementarity audit + `s_p` without duplicating `H z_orig`.
        let mut rhs_inf = 0.0f64;
        let (mut eq_ptr, mut max_primal, mut max_dual, mut max_comp) =
            (0usize, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..m {
            while eq_ptr < raw.eq.len() && (raw.eq[eq_ptr] as usize) < i {
                eq_ptr += 1;
            }
            let is_eq = eq_ptr < raw.eq.len() && (raw.eq[eq_ptr] as usize) == i;
            let r_i = raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], theta_orig);
            rhs_inf = max_fail_closed(rhs_inf, r_i.abs());
            let resid = eft_dot_value(&raw.a[i * n..(i + 1) * n], z_orig) - r_i;
            max_primal = max_fail_closed(
                max_primal,
                if is_eq {
                    resid.abs()
                } else {
                    pos_fail_closed(resid)
                },
            );
            if !is_eq {
                max_dual = max_fail_closed(max_dual, pos_fail_closed(-lam_orig[i]));
            }
            max_comp = max_fail_closed(max_comp, (lam_orig[i] * resid).abs());
        }
        let s_p = 1.0 + rhs_inf;

        // Stationarity reuses precomputed 106-bit `(g_hi_buf, g_lo_buf)` + `k_eq` equality terms.
        let mut max_stat = 0.0f64;
        for i in 0..n {
            let mut st_hi = g_hi_buf[i];
            let mut st_lo = g_lo_buf[i];
            for &eq_u32 in raw.eq {
                let eq_r = eq_u32 as usize;
                let (p_hi, p_lo) = two_prod(raw.a[eq_r * n + i], lam_orig[eq_r]);
                let (s_hi, s_lo) = two_sum(st_hi, p_hi);
                st_hi = s_hi;
                st_lo += s_lo + p_lo;
            }
            max_stat = max_fail_closed(max_stat, (st_hi + st_lo).abs());
        }
        let primal = max_primal / s_p;
        let dual = max_dual / s_d;
        let comp = max_comp / (s_p * s_d);
        let stationarity = max_stat / s_d;
        let max_scaled = max_fail_closed(
            max_fail_closed(primal, dual),
            max_fail_closed(comp, stationarity),
        );
        if has_eccentric_or_aspect_export_risk(prob)
            || ((!prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2)
                && max_scaled > 1e-11)
        {
            stack_or_heap_f64!(vws, m + 2 * n, 192);
            let v_res = verify_kkt_orig_view_ws(prob.raw, theta_orig, z_orig, lam_orig, vws);
            if !v_res.max_scaled.is_finite() || v_res.max_scaled > max_scaled {
                return v_res;
            }
        }
        return KktResiduals {
            primal,
            dual,
            comp,
            stationarity,
            s_p,
            s_d,
            max_scaled,
        };
    }

    let verify_ws = &mut rest[..m + 2 * n];
    let v_res = verify_kkt_orig_view_ws(prob.raw, theta_orig, z_orig, lam_orig, verify_ws);
    if v_res.max_scaled > 1e-9
        && v_res.primal <= 1e-9
        && v_res.dual <= 1e-9
        && v_res.comp <= 1e-9
        && !prob.is_zero_theta_center
    {
        // Under severe shifted-box cancellation in `raw.f[i] + raw.f_th[i,:] * theta_orig`,
        // `verify_kkt_orig_view_ws` rounds `eft_dot_value(f_th, theta_orig)` to 53 bits before
        // adding `raw.f[i]`. Re-evaluate stationarity in full 106-bit compensated arithmetic
        // (matching `empqp-verify`'s `eft_affine_eval` and the `eq_qr` branch above).
        let raw = prob.raw;
        let mut h_inf = 0.0f64;
        let mut lin_inf = 0.0f64;
        let mut max_stat = 0.0f64;
        for i in 0..n {
            let (ft_hi, ft_lo) = eft_dot(&raw.f_th[i * p..(i + 1) * p], theta_orig);
            let (c_hi, c_lo) = two_sum(raw.f[i], ft_hi);
            let c_i = c_hi + (c_lo + ft_lo);
            lin_inf = max_fail_closed(lin_inf, c_i.abs());
            let mut g_hi = c_hi;
            let mut g_lo = c_lo + ft_lo;
            let mut row_s = 0.0f64;
            for j in 0..n {
                let hij = raw.h_sym(i, j);
                row_s += hij.abs();
                let (p_hi, p_lo) = two_prod(hij, z_orig[j]);
                let (s_hi, s_lo) = two_sum(g_hi, p_hi);
                g_hi = s_hi;
                g_lo += s_lo + p_lo;
            }
            h_inf = max_fail_closed(h_inf, row_s);
            for &ii in active_ineq {
                let orig_idx = prob.ineq_orig_indices[ii];
                let (p_hi, p_lo) = two_prod(raw.a[orig_idx * n + i], lam_orig[orig_idx]);
                let (s_hi, s_lo) = two_sum(g_hi, p_hi);
                g_hi = s_hi;
                g_lo += s_lo + p_lo;
            }
            max_stat = max_fail_closed(max_stat, (g_hi + g_lo).abs());
        }
        let s_d = 1.0 + h_inf + lin_inf;
        let stationarity = max_stat / s_d;
        let max_scaled = max_fail_closed(
            max_fail_closed(v_res.primal, v_res.dual),
            max_fail_closed(v_res.comp, stationarity),
        );
        if max_scaled.is_finite() && max_scaled < v_res.max_scaled {
            return KktResiduals {
                primal: v_res.primal,
                dual: v_res.dual,
                comp: v_res.comp,
                stationarity,
                s_p: v_res.s_p,
                s_d,
                max_scaled,
            };
        }
    }
    v_res
}

pub(crate) fn sys_rows_are_unit(prob: &NormalizedProblem<'_>) -> bool {
    (prob.k_th_norm == 0 || prob.a_th_norm_is_unit)
        && prob.n_red > 0
        && prob.class == ProblemClass::StrictConvexQp
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn min_slack_and_max_err_unit_avx2<const P: usize, const WRITE_SLACKS: bool>(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    center: &[f64],
    out_slacks: *mut f64,
) -> (f64, f64) {
    use core::arch::x86_64::*;

    let mut c_arr = [0.0f64; 8];
    c_arr[..P].copy_from_slice(&center[..P]);
    let c_lo = _mm256_loadu_pd(c_arr.as_ptr());
    let c_hi = _mm256_loadu_pd(c_arr.as_ptr().add(4));
    let mut m_arr = [0u64; 8];
    for d in 0..P {
        m_arr[d] = u64::MAX;
    }
    let mask_lo = _mm256_castsi256_pd(_mm256_loadu_si256(m_arr.as_ptr() as *const __m256i));
    let mask_hi = _mm256_castsi256_pd(_mm256_loadu_si256(m_arr.as_ptr().add(4) as *const __m256i));
    let a_ptr = a_rows.as_ptr();
    let total_a = q_rows * P;
    let b_ptr = b_rhs.as_ptr();
    let e_ptr = row_err_norm.as_ptr();

    let mut min_s = f64::INFINITY;
    let mut max_err = 0.0f64;
    for i in 0..q_rows {
        let off = i * P;
        let dot_v = if off + 8 <= total_a {
            let r_lo_raw = _mm256_loadu_pd(a_ptr.add(off));
            let r_lo = if P < 4 {
                _mm256_and_pd(r_lo_raw, mask_lo)
            } else {
                r_lo_raw
            };
            if P > 4 {
                let r_hi_raw = _mm256_loadu_pd(a_ptr.add(off + 4));
                let r_hi = if P < 8 {
                    _mm256_and_pd(r_hi_raw, mask_hi)
                } else {
                    r_hi_raw
                };
                _mm256_fmadd_pd(r_hi, c_hi, _mm256_mul_pd(r_lo, c_lo))
            } else {
                _mm256_mul_pd(r_lo, c_lo)
            }
        } else {
            let mut tmp = [0.0f64; 8];
            core::ptr::copy_nonoverlapping(a_ptr.add(off), tmp.as_mut_ptr(), P);
            let r_lo = _mm256_loadu_pd(tmp.as_ptr());
            if P > 4 {
                let r_hi = _mm256_loadu_pd(tmp.as_ptr().add(4));
                _mm256_fmadd_pd(r_hi, c_hi, _mm256_mul_pd(r_lo, c_lo))
            } else {
                _mm256_mul_pd(r_lo, c_lo)
            }
        };
        let hi128 = _mm256_extractf128_pd(dot_v, 1);
        let sum128 = _mm_add_pd(_mm256_castpd256_pd128(dot_v), hi128);
        let dot = _mm_cvtsd_f64(_mm_add_sd(sum128, _mm_unpackhi_pd(sum128, sum128)));
        let s = *b_ptr.add(i) - dot;
        if WRITE_SLACKS {
            *out_slacks.add(i) = s;
        }
        if s < min_s || s.is_nan() {
            min_s = s;
        }
        let e = *e_ptr.add(i);
        if e.is_finite() {
            if e > max_err {
                max_err = e;
            }
        } else {
            max_err = f64::INFINITY;
        }
    }
    (min_s, max_err)
}

#[cold]
#[inline(never)]
fn min_slack_and_max_err_unit_neumaier<const WRITE_SLACKS: bool>(
    a_rows: &[f64],
    b_rhs: &[f64],
    q_rows: usize,
    p: usize,
    center: &[f64],
    max_err: f64,
    out_slacks: &mut [f64],
) -> (f64, f64) {
    let mut min_s = f64::INFINITY;
    for i in 0..q_rows {
        let s = b_rhs[i] - neumaier_dot(&a_rows[i * p..(i + 1) * p], &center[..p]);
        if WRITE_SLACKS {
            out_slacks[i] = s;
        }
        if s < min_s || s.is_nan() {
            min_s = s;
        }
    }
    (min_s, max_err)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn min_slack_and_max_err_unit_dyn_avx2<const WRITE_SLACKS: bool>(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p: usize,
    center: &[f64],
    out_slacks: *mut f64,
) -> (f64, f64) {
    use core::arch::x86_64::*;

    let a_ptr = a_rows.as_ptr();
    let c_ptr = center.as_ptr();
    let b_ptr = b_rhs.as_ptr();
    let e_ptr = row_err_norm.as_ptr();
    let mut min_s = f64::INFINITY;
    let mut max_err = 0.0f64;
    for i in 0..q_rows {
        let row_p = a_ptr.add(i * p);
        let mut acc = _mm256_setzero_pd();
        let mut t = 0usize;
        while t + 4 <= p {
            let rv = _mm256_loadu_pd(row_p.add(t));
            let cv = _mm256_loadu_pd(c_ptr.add(t));
            acc = _mm256_fmadd_pd(rv, cv, acc);
            t += 4;
        }
        let hi128 = _mm256_extractf128_pd(acc, 1);
        let sum128 = _mm_add_pd(_mm256_castpd256_pd128(acc), hi128);
        let mut dot = _mm_cvtsd_f64(_mm_add_sd(sum128, _mm_unpackhi_pd(sum128, sum128)));
        while t < p {
            dot = _mm_cvtsd_f64(_mm_fmadd_sd(
                _mm_set_sd(*row_p.add(t)),
                _mm_set_sd(*c_ptr.add(t)),
                _mm_set_sd(dot),
            ));
            t += 1;
        }
        let s = *b_ptr.add(i) - dot;
        if WRITE_SLACKS {
            *out_slacks.add(i) = s;
        }
        if s < min_s || s.is_nan() {
            min_s = s;
        }
        let e = *e_ptr.add(i);
        if e.is_finite() {
            if e > max_err {
                max_err = e;
            }
        } else {
            max_err = f64::INFINITY;
        }
    }
    (min_s, max_err)
}

fn min_slack_and_max_err_unit_scalar<const WRITE_SLACKS: bool>(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p: usize,
    center: &[f64],
    out_slacks: &mut [f64],
) -> (f64, f64) {
    let mut min_s = f64::INFINITY;
    let mut max_err = 0.0f64;
    for i in 0..q_rows {
        let row = &a_rows[i * p..(i + 1) * p];
        let mut dot = 0.0f64;
        for t in 0..p {
            dot = fmadd(row[t], center[t], dot);
        }
        let s = b_rhs[i] - dot;
        if WRITE_SLACKS {
            out_slacks[i] = s;
        }
        if s < min_s || s.is_nan() {
            min_s = s;
        }
        let e = row_err_norm[i];
        if e.is_finite() {
            if e > max_err {
                max_err = e;
            }
        } else {
            max_err = f64::INFINITY;
        }
    }
    (min_s, max_err)
}

fn min_slack_and_max_err_unit_dispatch<const WRITE_SLACKS: bool>(
    sys: &KktSystem,
    center: &[f64],
    out_slacks: &mut Vec<f64>,
) -> (f64, f64) {
    let p = sys.p_eff;
    let q_rows = sys.q_rows;
    assert!(
        sys.a_rows.len() >= q_rows * p
            && sys.b_rhs.len() >= q_rows
            && sys.row_err_norm.len() >= q_rows
    );
    if WRITE_SLACKS {
        out_slacks.clear();
        out_slacks.reserve(q_rows);
    }
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut simd_res: Option<(f64, f64)> = None;
    #[cfg(target_arch = "x86_64")]
    if p >= 2 && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
        let ptr = if WRITE_SLACKS {
            out_slacks.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        // SAFETY: Runtime CPU check verified AVX2+FMA; when `WRITE_SLACKS`, `out_slacks` has
        // capacity >= `q_rows` and every element `0..q_rows` is written before `set_len`.
        unsafe {
            macro_rules! dispatch_p {
                ($($d:literal),+) => {
                    match p {
                        $($d => min_slack_and_max_err_unit_avx2::<$d, WRITE_SLACKS>(&sys.a_rows, &sys.b_rhs, &sys.row_err_norm, q_rows, center, ptr),)+
                        _ => min_slack_and_max_err_unit_dyn_avx2::<WRITE_SLACKS>(&sys.a_rows, &sys.b_rhs, &sys.row_err_norm, q_rows, p, center, ptr),
                    }
                };
            }
            let r = dispatch_p!(2, 3, 4, 5, 6, 7, 8);
            if WRITE_SLACKS {
                out_slacks.set_len(q_rows);
            }
            simd_res = Some(r);
        }
    }
    let (min_s, max_err) = simd_res.unwrap_or_else(|| {
        if WRITE_SLACKS {
            out_slacks.resize(q_rows, 0.0);
        }
        min_slack_and_max_err_unit_scalar::<WRITE_SLACKS>(
            &sys.a_rows,
            &sys.b_rhs,
            &sys.row_err_norm,
            q_rows,
            p,
            center,
            out_slacks.as_mut_slice(),
        )
    });
    if min_s.is_finite() && min_s.abs() <= 1e-9 {
        return min_slack_and_max_err_unit_neumaier::<WRITE_SLACKS>(
            &sys.a_rows,
            &sys.b_rhs,
            q_rows,
            p,
            center,
            max_err,
            out_slacks.as_mut_slice(),
        );
    }
    (min_s, max_err)
}

pub(crate) fn min_slack_and_max_err_on_sys_into(
    all_unit: bool,
    sys: &KktSystem,
    center: &[f64],
    out_slacks: &mut Vec<f64>,
) -> (f64, f64) {
    if !all_unit || center.len() != sys.p_eff || sys.q_rows == 0 {
        out_slacks.clear();
        return min_slack_and_max_err_on_sys(all_unit, sys, center);
    }
    min_slack_and_max_err_unit_dispatch::<true>(sys, center, out_slacks)
}

pub(crate) fn min_slack_and_max_err_on_sys(
    all_unit: bool,
    sys: &KktSystem,
    center: &[f64],
) -> (f64, f64) {
    let p = sys.p_eff;
    if center.len() != p || sys.q_rows == 0 {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    if all_unit {
        let mut dummy = Vec::new();
        return min_slack_and_max_err_unit_dispatch::<false>(sys, center, &mut dummy);
    }

    let mut min_s = f64::INFINITY;
    let mut max_err = 0.0f64;
    let mut any = false;
    for i in 0..sys.q_rows {
        let row = &sys.a_rows[i * p..(i + 1) * p];
        let mut dot = 0.0f64;
        for t in 0..p {
            dot = fmadd(row[t], center[t], dot);
        }
        let nrm = overflow_safe_l2(row);
        let bi = sys.b_rhs[i];
        let e = sys.row_err_norm[i];
        if nrm > 1e-14 * nrm.max(bi.abs()).max(1.0) && nrm.is_finite() {
            any = true;
            let e_eff = if e.is_finite() {
                if nrm < 1.0 {
                    e.max(e / nrm)
                } else {
                    e
                }
            } else {
                f64::INFINITY
            };
            max_err = max_fail_closed(max_err, e_eff);
            let s = (bi - dot) / nrm;
            if s < min_s || s.is_nan() {
                min_s = s;
            }
        } else if !nrm.is_finite() || !bi.is_finite() || bi < 0.0 {
            return (
                if bi.is_finite() {
                    bi
                } else {
                    f64::NEG_INFINITY
                },
                f64::INFINITY,
            );
        } else {
            max_err = max_fail_closed(max_err, if e.is_finite() { e } else { f64::INFINITY });
        }
    }
    if any {
        (min_s, max_err)
    } else {
        (f64::NEG_INFINITY, max_err)
    }
}

pub fn min_nominal_slack_on_sys(sys: &KktSystem, center: &[f64]) -> f64 {
    min_slack_and_max_err_on_sys(false, sys, center).0
}

pub(crate) fn eval_ball_metrics_5(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    ws: &mut KktWorkspace,
) -> Option<BallMetrics5> {
    macro_rules! dispatch_eval_p {
        ($f:ident) => {
            match prob.p_eff {
                1 => $f::<1>(prob, sys, center, r_b, ws),
                2 => $f::<2>(prob, sys, center, r_b, ws),
                3 => $f::<3>(prob, sys, center, r_b, ws),
                4 => $f::<4>(prob, sys, center, r_b, ws),
                5 => $f::<5>(prob, sys, center, r_b, ws),
                6 => $f::<6>(prob, sys, center, r_b, ws),
                7 => $f::<7>(prob, sys, center, r_b, ws),
                8 => $f::<8>(prob, sys, center, r_b, ws),
                _ => $f::<0>(prob, sys, center, r_b, ws),
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
        // SAFETY: Runtime CPU capability check verified AVX2+FMA support.
        return unsafe { dispatch_eval_p!(eval_ball_metrics_5_avx2_p) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        eval_ball_metrics_5_scalar_p::<0>(prob, sys, center, r_b, ws)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        dispatch_eval_p!(eval_ball_metrics_5_scalar_p)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn eval_ball_metrics_5_avx2_p<const P_FIXED: usize>(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    ws: &mut KktWorkspace,
) -> Option<BallMetrics5> {
    eval_ball_metrics_5_core::<P_FIXED>(prob, sys, center, r_b, ws)
}

#[inline(never)]
fn eval_ball_metrics_5_scalar_p<const P_FIXED: usize>(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    ws: &mut KktWorkspace,
) -> Option<BallMetrics5> {
    eval_ball_metrics_5_core::<P_FIXED>(prob, sys, center, r_b, ws)
}

#[inline(always)]
fn geom_rt_base_l2(p_eff: usize, th_c_l2: f64) -> f64 {
    let rt = (4.0 * (p_eff.max(1) as f64).sqrt() + 8.0) * (0.5 * f64::EPSILON) * (1.0 + th_c_l2);
    if rt.is_finite() {
        rt
    } else {
        f64::INFINITY
    }
}

/// Round-trip a normalized center through original coordinates (`theta_norm -> theta_orig -> theta_norm`),
/// matching `empqp-verify`'s `orig_to_norm(region_cheb_center)`. Returns `||out_c_rt - center||_2`.
fn roundtrip_center_norm(
    prob: &NormalizedProblem<'_>,
    center: &[f64],
    out_c_rt: &mut [f64],
) -> f64 {
    let mut diff_sq = 0.0f64;
    for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
        let sc = prob.theta_scale[orig_j];
        let tc = prob.theta_center[orig_j];
        let rt = if sc != 0.0 && sc.is_finite() {
            let th_o = fmadd(sc, center[fj], tc);
            (th_o - tc) / sc
        } else {
            center[fj]
        };
        out_c_rt[fj] = rt;
        let d = rt - center[fj];
        diff_sq = fmadd(d, d, diff_sq);
    }
    diff_sq.sqrt()
}

/// Maximum certified sub-picometer radius reduction (`<= 1e-12`) allowed for `f64` center/H-rep
/// export round-trip quantization on extreme-slope dual hyperplanes.
#[inline]
fn max_rt_clamp_for_center(prob: &NormalizedProblem<'_>, center: &[f64], cur_r: f64) -> f64 {
    let p_eff = prob.p_eff;
    if center.len() != p_eff || !cur_r.is_finite() {
        return 0.0;
    }
    let th_l2 = center.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
    let rt_margin = geom_rt_base_l2(p_eff, th_l2);
    if !rt_margin.is_finite() {
        return 0.0;
    }
    let cap = (4.0 * rt_margin + 64.0 * f64::EPSILON * (1.0 + cur_r)).min(1e-12);
    if cap.is_finite() && cap > 0.0 {
        cap
    } else {
        0.0
    }
}

/// Certified radius clamp for extreme-slope dual hyperplanes (`||F_lam||_2 >> 1e5`),
/// where irreducible `f64` center/H-rep export quantization (`~few * 1e-15`) times `||F_lam||_2`
/// exceeds `1e-9 * s_d`. Only clamps when the required geometric reduction is
/// `<= min(4 * rt_margin + 64 * eps * (1 + cur_r), 1e-12)` AND `r_safe >= r_cut` (never demotes
/// to thin, never hides genuine dual violations, and sets `*is_radius_lower_bound = true`).
#[cold]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_clamp_radius_for_high_slope_dual_with_sens(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    radius: &mut f64,
    r_lower_64: &mut f64,
    is_radius_lower_bound: &mut bool,
    r_b: &mut f64,
    r_cut: f64,
    tier2_sens_base: f64,
    tier2_dir_shifts: Option<&[f64]>,
    a_ineq_norms: Option<&[f64]>,
    s_d_min: f64,
) -> bool {
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
    if k == 0
        || k > n_red
        || center.len() != p_eff
        || !radius.is_finite()
        || !(*r_b > 0.0 && r_b.is_finite())
        || sys.g_z_red.len() != n_red
        || sys.f_z_red.len() != n_red * p_eff
        || sys.f_lam.len() != k * p_eff
    {
        return false;
    }
    stack_or_heap_f64!(c_rt, p_eff, 32);
    let _ = roundtrip_center_norm(prob, center, c_rt);
    let th_rt_l2 = c_rt.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
    let rt_margin = geom_rt_base_l2(p_eff, th_rt_l2);
    if !rt_margin.is_finite() {
        return false;
    }
    stack_or_heap_f64!(z_rt, n_red, 32);
    eft_eval_affine_vec(&sys.f_z_red, &sys.g_z_red, c_rt, z_rt);
    stack_or_heap_f64!(lam_rec, k, 32);
    if !recover_point_duals_at(prob, &sys.active_ineq, c_rt, z_rt, lam_rec) {
        return false;
    }
    let cur_r = *radius;
    let max_rt_clamp = if tier2_sens_base > 0.0 && tier2_sens_base.is_finite() {
        1e-12
    } else {
        (4.0 * rt_margin + 64.0 * f64::EPSILON * (1.0 + cur_r)).min(1e-12)
    };
    if !max_rt_clamp.is_finite() {
        return false;
    }
    let dual_tol = if s_d_min > 0.0 && s_d_min.is_finite() {
        2e-10 * s_d_min
    } else {
        0.0
    };
    let mut r_safe = cur_r;
    let dir_shifts_k = tier2_dir_shifts.filter(|v| v.len() == k);
    for r in 0..k {
        let fl_row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        let lam_s = crate::kkt::overflow_safe_l2(fl_row);
        if !lam_s.is_finite() || !lam_rec[r].is_finite() {
            return false;
        }
        let shift_r = tier2_dual_shift_r(
            r,
            sys.active_ineq[r],
            dir_shifts_k,
            tier2_sens_base,
            a_ineq_norms,
        );
        if !shift_r.is_finite() {
            return false;
        }
        let pad_r =
            lam_s * rt_margin + 16.0 * f64::EPSILON * (lam_rec[r].abs() + (*r_b) * lam_s) + shift_r;
        let viol_r = -(lam_rec[r] - (*r_b) * lam_s - pad_r);
        if !viol_r.is_finite() {
            return false;
        }
        if viol_r <= dual_tol {
            continue;
        }
        if lam_s == 0.0 {
            return false;
        }
        let pad_eff = (pad_r - 0.5 * dual_tol).max(0.0);
        let numer = lam_rec[r] - pad_eff;
        let r_allow = if numer > 0.0 {
            (numer / lam_s) * (1.0 - 4.0 * f64::EPSILON)
        } else {
            numer / lam_s
        };
        if !r_allow.is_finite() {
            return false;
        }
        if r_allow < r_safe {
            r_safe = r_allow;
        }
    }
    if !(r_safe < cur_r && r_safe >= r_cut && (cur_r - r_safe) <= max_rt_clamp) {
        return false;
    }
    *radius = r_safe;
    *r_lower_64 = (*r_lower_64).min(r_safe);
    *is_radius_lower_bound = true;
    *r_b = r_safe;
    true
}

use crate::kkt_precomp::higham_gamma_kkt as higham_gamma;

#[inline(never)]
fn compute_s_p_bounds(
    prob: &NormalizedProblem<'_>,
    bth_s_inf: f64,
    center: &[f64],
    r_b: f64,
) -> (f64, f64) {
    stack_or_heap_f64!(th_o, prob.p_orig, 32);
    prob.theta_norm_to_orig(center, th_o);
    let mut rhs_c_inf = 0.0f64;
    for i in 0..prob.raw.m {
        let ri = prob.raw.b[i]
            + eft_dot_value(&prob.raw.b_th[i * prob.p_orig..(i + 1) * prob.p_orig], th_o);
        rhs_c_inf = rhs_c_inf.max(ri.abs());
    }
    let s_p_c = 1.0 + rhs_c_inf;
    (s_p_c + r_b * bth_s_inf, (s_p_c - r_b * bth_s_inf).max(1.0))
}

#[derive(Copy, Clone)]
struct BallCancelBounds {
    prim_err: f64,
    prim_col_err: f64,
    ineq_err: f64,
    comp_err: f64,
}

/// Rigorous `O(1)` Higham 53-bit inner-product cancellation bounds for plain-`f64` ball KKT checks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn compute_ball_cancel_bounds(
    ws: &KktWorkspace,
    n_red: usize,
    m_ineq: usize,
    p_eff: usize,
    k: usize,
    r_b: f64,
    th_c_l2: f64,
    gz_l2: f64,
    zc_l2: f64,
    fz_fro: f64,
    gl_l2: f64,
    fl_fro: f64,
    act_a_max: f64,
    act_b_max: f64,
    act_bth_max: f64,
    lam_ball_max: f64,
    prim_abs_max: f64,
    max_ball_comp: f64,
) -> BallCancelBounds {
    let th_ball_l2 = th_c_l2 + r_b;
    let z_ball_abs = gz_l2 + fz_fro * th_ball_l2;
    let z_eff_ball = zc_l2.max(gz_l2 + fz_fro * th_c_l2) + r_b * fz_fro;
    let lam_ball_abs = gl_l2 + fl_fro * th_ball_l2;
    let g_np = higham_gamma(n_red + p_eff + 5);
    let g_n = higham_gamma(n_red + 3);
    let (prim_err, prim_col_err, comp_err) = if k > 0 {
        let pe = g_np * (act_b_max + act_bth_max * th_ball_l2 + act_a_max * z_ball_abs);
        let pce = g_n * (act_b_max + act_bth_max + act_a_max * (gz_l2 + fz_fro));
        let de = higham_gamma(p_eff + 3) * lam_ball_abs + fl_fro * geom_rt_base_l2(p_eff, th_c_l2);
        let ce = lam_ball_max * pe + de * (prim_abs_max + pe) + 2.0 * f64::EPSILON * max_ball_comp;
        (pe, pce, ce)
    } else {
        (0.0, 0.0, 0.0)
    };
    let ineq_err = if m_ineq > k {
        let pre = &*ws.pre;
        higham_gamma(n_red + 2 * p_eff + 5)
            * (pre.max_b_ineq_abs
                + pre.max_b_th_ineq_norm * th_ball_l2
                + pre.max_a_ineq_norm * z_eff_ball)
    } else {
        0.0
    };
    BallCancelBounds {
        prim_err,
        prim_col_err,
        ineq_err,
        comp_err,
    }
}

/// Unified single-source full-ball five-metric KKT evaluator (`P_FIXED > 0` specializes fixed
/// parameter dimension `p <= 8`; `P_FIXED == 0` handles arbitrary dynamic `p`).
#[inline(always)]
fn eval_ball_metrics_5_core<const P_FIXED: usize>(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    ws: &mut KktWorkspace,
) -> Option<BallMetrics5> {
    if !ws.tier2.last_dir_shifts.is_empty() {
        ws.tier2.last_dir_shifts.clear();
    }
    let p = if P_FIXED > 0 { P_FIXED } else { prob.p_eff };
    let (n_red, m_ineq) = (prob.n_red, prob.m_ineq);
    let k = sys.active_ineq.len();
    if sys.g_z_red.len() != n_red
        || sys.f_z_red.len() != n_red * p
        || center.len() < p
        || !r_b.is_finite()
        || r_b < 0.0
    {
        return None;
    }
    let center_p = &center[..p];
    let pre = &*ws.pre;

    let mut lin_c_inf = 0.0f64;
    for i in 0..prob.n_orig {
        let row = &pre.f_th_norm_orig[i * p..(i + 1) * p];
        let mut s = pre.f_norm_orig[i];
        for t in 0..p {
            s = fmadd(row[t], center_p[t], s);
        }
        lin_c_inf = lin_c_inf.max(s.abs());
    }
    let s_d_c = 1.0 + pre.raw_h_inf + lin_c_inf;
    let s_d_ball = s_d_c + r_b * pre.fth_s_inf;
    let s_d_min = (s_d_c - r_b * pre.fth_s_inf).max(1.0 + pre.raw_h_inf);

    let mut th_c_l2_sq = 0.0f64;
    for t in 0..p {
        let ct = center_p[t];
        th_c_l2_sq = fmadd(ct, ct, th_c_l2_sq);
    }
    let th_c_l2 = th_c_l2_sq.sqrt();
    let th_ball_l2 = th_c_l2 + r_b;
    if !th_ball_l2.is_finite() || !s_d_ball.is_finite() {
        return None;
    }

    ws.tier1.z_col.resize(n_red, 0.0);
    ws.tier1.is_active.resize(m_ineq, false);
    ws.tier1.is_active.fill(false);
    let check_tier1_dual_sens = !sys.used_qr_protection && !sys.used_eft_ir && k > 0;
    let check_tier2_dual_sens = (sys.used_qr_protection || sys.used_eft_ir)
        && k > 0
        && k <= n_red
        && (prob.class == ProblemClass::StrictConvexQp || k == n_red);
    let scratch_need = p + 4 * n_red + 4 * k;
    if ws.eft_scratch.len() < scratch_need {
        ws.eft_scratch.resize(scratch_need, 0.0);
    }
    let (rst, rest) = ws.eft_scratch.split_at_mut(p);
    let (fz_row_nrm, rest) = rest.split_at_mut(n_red);
    let (z_row_ball, rest) = rest.split_at_mut(n_red);
    let (z_row_col, rest) = rest.split_at_mut(n_red);
    let (r_stat_ub, rest) = rest.split_at_mut(n_red);
    let (lam_row_ball, rest) = rest.split_at_mut(k);
    let (lam_row_col, rest) = rest.split_at_mut(k);
    let (dual_slack_lo, rest) = rest.split_at_mut(k);
    let (dual_err_row, _) = rest.split_at_mut(k);

    let mut fz_fro2 = 0.0f64;
    let mut gz_l2_sq = 0.0f64;
    let mut zc_l2_sq = 0.0f64;
    let mut g_check = 0.0f64;
    for j in 0..n_red {
        let fz_row = &sys.f_z_red[j * p..(j + 1) * p];
        let gj = sys.g_z_red[j];
        let mut zj = gj;
        gz_l2_sq = fmadd(gj, gj, gz_l2_sq);
        g_check += gj * 0.0;
        let mut row_n2 = 0.0f64;
        for t in 0..p {
            let fv = fz_row[t];
            zj = fmadd(fv, center_p[t], zj);
            row_n2 = fmadd(fv, fv, row_n2);
            g_check += fv * 0.0;
        }
        fz_fro2 += row_n2;
        let rn = row_n2.sqrt();
        fz_row_nrm[j] = rn;
        let ga = gj.abs();
        z_row_ball[j] = fmadd(rn, th_ball_l2, ga);
        z_row_col[j] = ga + rn;
        ws.tier1.z_col[j] = zj;
        zc_l2_sq = fmadd(zj, zj, zc_l2_sq);
    }

    let rt_base = geom_rt_base_l2(p, th_c_l2);
    let g_dual_row = higham_gamma(p + 40);
    let mut gl_l2_sq = 0.0f64;
    let mut fl_fro2 = 0.0f64;
    for r in 0..k {
        let gl = sys.g_lam[r];
        gl_l2_sq = fmadd(gl, gl, gl_l2_sq);
        g_check += gl * 0.0;
        let fl_row = &sys.f_lam[r * p..(r + 1) * p];
        let mut rn2 = 0.0f64;
        for t in 0..p {
            let fl = fl_row[t];
            rn2 = fmadd(fl, fl, rn2);
            g_check += fl * 0.0;
        }
        fl_fro2 += rn2;
        let rn = rn2.sqrt();
        let ga = gl.abs();
        let lrb = fmadd(rn, th_ball_l2, ga);
        lam_row_ball[r] = lrb;
        lam_row_col[r] = ga + rn;
        dual_err_row[r] = fmadd(rn, rt_base, g_dual_row * lrb);
    }
    if !fz_fro2.is_finite()
        || !fl_fro2.is_finite()
        || !g_check.is_finite()
        || !th_ball_l2.is_finite()
        || !zc_l2_sq.is_finite()
    {
        if fz_fro2.is_nan()
            || fl_fro2.is_nan()
            || !g_check.is_finite()
            || !th_ball_l2.is_finite()
            || zc_l2_sq.is_nan()
        {
            return None;
        }
        let (s_p_ball, s_p_min) = compute_s_p_bounds(prob, pre.bth_s_inf, center, r_b);
        return Some(eval_ball_metrics_5_eft(
            prob, sys, center, r_b, s_d_ball, s_d_min, s_p_ball, s_p_min, 0, ws,
        ));
    }
    let fz_fro = fz_fro2.sqrt();
    let gz_l2 = gz_l2_sq.sqrt();
    let zc_l2 = zc_l2_sq.sqrt();
    let gl_l2 = gl_l2_sq.sqrt();
    let fl_fro = fl_fro2.sqrt();

    let (mut max_col_stat, mut max_ball_stat, mut worst_t, mut worst_t_val) =
        (0.0f64, 0.0f64, 0usize, 0.0f64);
    let mut max_row_stat_err = 0.0f64;
    let mut max_row_stat_col_err = 0.0f64;
    let h_diag = pre.h_red_is_diag;
    let n_stat_terms = 1 + (if h_diag { 1 } else { n_red }) + k;
    let g_stat_ball = higham_gamma(n_stat_terms + p + 5);
    let g_stat_col = higham_gamma(n_stat_terms + 3);
    for i in 0..n_red {
        let mut rs0 = prob.f_red[i];
        let fth_row = &prob.f_th_red[i * p..(i + 1) * p];
        let mut fth_n2 = 0.0f64;
        for t in 0..p {
            let fv = fth_row[t];
            rst[t] = fv;
            fth_n2 = fmadd(fv, fv, fth_n2);
        }
        let (h_term_ball, h_term_col) = if h_diag {
            let hii = prob.h_red[i * n_red + i];
            if hii != 0.0 {
                rs0 = fmadd(hii, sys.g_z_red[i], rs0);
                let fz_row = &sys.f_z_red[i * p..(i + 1) * p];
                for t in 0..p {
                    rst[t] = fmadd(hii, fz_row[t], rst[t]);
                }
            }
            let ah = hii.abs();
            (ah * z_row_ball[i], ah * z_row_col[i])
        } else {
            let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
            let mut htb = 0.0f64;
            let mut htc = 0.0f64;
            for j in 0..n_red {
                let hij = h_row[j];
                if hij == 0.0 {
                    continue;
                }
                let ah = hij.abs();
                htb = fmadd(ah, z_row_ball[j], htb);
                htc = fmadd(ah, z_row_col[j], htc);
                rs0 = fmadd(hij, sys.g_z_red[j], rs0);
                let fz_row = &sys.f_z_red[j * p..(j + 1) * p];
                for t in 0..p {
                    rst[t] = fmadd(hij, fz_row[t], rst[t]);
                }
            }
            (htb, htc)
        };
        let mut a_term_ball = 0.0f64;
        let mut a_term_col = 0.0f64;
        for r in 0..k {
            let idx = sys.active_ineq[r];
            let a_ri = prob.a_ineq[idx * n_red + i];
            if a_ri == 0.0 {
                continue;
            }
            let aa = a_ri.abs();
            a_term_ball = fmadd(aa, lam_row_ball[r], a_term_ball);
            a_term_col = fmadd(aa, lam_row_col[r], a_term_col);
            rs0 = fmadd(a_ri, sys.g_lam[r], rs0);
            let fl_row = &sys.f_lam[r * p..(r + 1) * p];
            for t in 0..p {
                rst[t] = fmadd(a_ri, fl_row[t], rst[t]);
            }
        }
        max_col_stat = max_fail_closed(max_col_stat, rs0.abs());
        let (mut rs_c, mut rs_s2) = (rs0, 0.0f64);
        for t in 0..p {
            let v = rst[t];
            let av = v.abs();
            max_col_stat = max_fail_closed(max_col_stat, av);
            if av > worst_t_val {
                worst_t_val = av;
                worst_t = t;
            }
            rs_c = fmadd(v, center_p[t], rs_c);
            rs_s2 = fmadd(v, v, rs_s2);
        }
        let stat_ball_i = rs_c.abs() + r_b * rs_s2.sqrt();
        max_ball_stat = max_fail_closed(max_ball_stat, stat_ball_i);
        let f_abs = prob.f_red[i].abs();
        let fth_nrm = fth_n2.sqrt();
        let row_stat_err = g_stat_ball * (f_abs + fth_nrm * th_ball_l2 + h_term_ball + a_term_ball);
        let row_stat_col_err = g_stat_col * (f_abs + fth_nrm + h_term_col + a_term_col);
        max_row_stat_err = max_fail_closed(max_row_stat_err, row_stat_err);
        max_row_stat_col_err = max_fail_closed(max_row_stat_col_err, row_stat_col_err);
        if check_tier1_dual_sens {
            r_stat_ub[i] = stat_ball_i + row_stat_err;
        } else if check_tier2_dual_sens {
            r_stat_ub[i] = stat_ball_i + row_stat_err + 4.0 * f64::EPSILON * (1.0 + s_d_ball);
        }
    }

    let (
        mut max_col_prim,
        mut max_ball_prim,
        mut max_ball_comp,
        mut sum_ball_comp,
        mut max_ball_dual,
    ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut act_a_max, mut act_b_max, mut act_bth_max) = (0.0f64, 0.0f64, 0.0f64);
    let (mut lam_ball_max, mut prim_abs_max) = (0.0f64, 0.0f64);
    for r in 0..k {
        let idx = sys.active_ineq[r];
        ws.tier1.is_active[idx] = true;
        act_a_max = act_a_max.max(pre.a_ineq_norms[idx]);
        act_b_max = act_b_max.max(prob.b_ineq[idx].abs());
        act_bth_max = act_bth_max.max(pre.b_th_ineq_norms[idx]);
        let a_row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let mut rp0 = -prob.b_ineq[idx];
        let bth_act = &prob.b_th_ineq[idx * p..(idx + 1) * p];
        for t in 0..p {
            rst[t] = -bth_act[t];
        }
        for j in 0..n_red {
            let aij = a_row[j];
            if aij == 0.0 {
                continue;
            }
            rp0 = fmadd(aij, sys.g_z_red[j], rp0);
            let fz_row = &sys.f_z_red[j * p..(j + 1) * p];
            for t in 0..p {
                rst[t] = fmadd(aij, fz_row[t], rst[t]);
            }
        }
        max_col_prim = max_fail_closed(max_col_prim, rp0.abs());
        let (mut rp_c, mut rp_s2) = (rp0, 0.0f64);
        for t in 0..p {
            let v = rst[t];
            max_col_prim = max_fail_closed(max_col_prim, v.abs());
            rp_c = fmadd(v, center_p[t], rp_c);
            rp_s2 = fmadd(v, v, rp_s2);
        }
        let rp_s = rp_s2.sqrt();
        let prim_ineq_r = pos_fail_closed(rp_c + r_b * rp_s);
        let prim_abs_r = rp_c.abs() + r_b * rp_s;
        prim_abs_max = max_fail_closed(prim_abs_max, prim_abs_r);
        max_ball_prim = max_fail_closed(max_ball_prim, prim_ineq_r);

        let (mut lam_c, mut lam_s2) = (sys.g_lam[r], 0.0f64);
        let fl_row = &sys.f_lam[r * p..(r + 1) * p];
        for t in 0..p {
            let fl = fl_row[t];
            lam_c = fmadd(fl, center_p[t], lam_c);
            lam_s2 = fmadd(fl, fl, lam_s2);
        }
        let lam_s = lam_s2.sqrt();
        let lam_ball_r = lam_c.abs() + r_b * lam_s;
        lam_ball_max = max_fail_closed(lam_ball_max, lam_ball_r);
        let dual_lo_r = lam_c - r_b * lam_s;
        dual_slack_lo[r] = dual_lo_r;
        max_ball_dual = max_fail_closed(max_ball_dual, pos_fail_closed(-dual_lo_r));
        let comp_r = lam_ball_r * prim_abs_r;
        max_ball_comp = max_fail_closed(max_ball_comp, comp_r);
        sum_ball_comp += comp_r;
    }

    let mut max_ball_ineq = 0.0f64;
    for idx in 0..m_ineq {
        if ws.tier1.is_active[idx] {
            continue;
        }
        let a_row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let bth_row = &prob.b_th_ineq[idx * p..(idx + 1) * p];
        let mut d_c = -prob.b_ineq[idx];
        let u_ub = if n_red <= 64 {
            let mut af_ub = pre.b_th_ineq_norms[idx];
            for j in 0..n_red {
                let aj = a_row[j];
                d_c = fmadd(aj, ws.tier1.z_col[j], d_c);
                af_ub = fmadd(aj.abs(), fz_row_nrm[j], af_ub);
            }
            af_ub.min(fmadd(
                pre.a_ineq_norms[idx],
                fz_fro,
                pre.b_th_ineq_norms[idx],
            ))
        } else {
            for j in 0..n_red {
                d_c = fmadd(a_row[j], ws.tier1.z_col[j], d_c);
            }
            fmadd(pre.a_ineq_norms[idx], fz_fro, pre.b_th_ineq_norms[idx])
        };
        for t in 0..p {
            d_c = fmadd(-bth_row[t], center_p[t], d_c);
        }
        let ineq_ub_i = d_c + r_b * u_ub;
        if !(ineq_ub_i <= 0.0) {
            for t in 0..p {
                rst[t] = -bth_row[t];
            }
            for j in 0..n_red {
                let aij = a_row[j];
                if aij == 0.0 {
                    continue;
                }
                let fz_row = &sys.f_z_red[j * p..(j + 1) * p];
                for t in 0..p {
                    rst[t] = fmadd(aij, fz_row[t], rst[t]);
                }
            }
            let mut u_ex2 = 0.0f64;
            for t in 0..p {
                u_ex2 = fmadd(rst[t], rst[t], u_ex2);
            }
            max_ball_ineq =
                max_fail_closed(max_ball_ineq, pos_fail_closed(d_c + r_b * u_ex2.sqrt()));
        }
    }

    let mut max_ball_dual_cert = 0.0f64;
    let mut high_slope_tight_dual = false;
    let mut tier2_dual_sens_base = 0.0f64;
    let red_dual_sens_base = if k == 0 {
        0.0
    } else if check_tier1_dual_sens || check_tier2_dual_sens {
        let (sens_base, row_norms, red_ret) = if check_tier1_dual_sens {
            let sb = compute_tier1_dual_sens_base(
                prob,
                sys,
                pre.h_red_is_diag,
                &pre.inv_lh_diag,
                pre.inv_lh_fro,
                &pre.inv_lh_lower,
                pre.whiten_err.inv_lh_rho,
                r_stat_ub,
            );
            (sb, pre.a_u_norms.as_slice(), sb)
        } else {
            let sigma_min_lb = tier2_active_sigma_min_lb(prob, sys, &pre.a_ineq_norms);
            tier2_dual_sens_base = div_pos_or_inf(overflow_safe_l2(r_stat_ub), sigma_min_lb);
            (
                tier2_dual_sens_base,
                pre.a_ineq_norms.as_slice(),
                f64::INFINITY,
            )
        };
        for r in 0..k {
            let shift_r = div_pos_or_inf(sens_base, row_norms[sys.active_ineq[r]]);
            let sl_shifted = dual_slack_lo[r] - shift_r;
            max_ball_dual = max_fail_closed(max_ball_dual, pos_fail_closed(-sl_shifted));
            let err_d_r = dual_err_row[r];
            let cert_margin_r = sl_shifted - err_d_r;
            if !cert_margin_r.is_finite() || cert_margin_r < 0.0 {
                max_ball_dual_cert =
                    max_fail_closed(max_ball_dual_cert, pos_fail_closed(-cert_margin_r));
                if !err_d_r.is_finite() || err_d_r > 2e-10 * s_d_min {
                    high_slope_tight_dual = true;
                }
            }
        }
        red_ret
    } else {
        for r in 0..k {
            let err_d_r = dual_err_row[r];
            if !err_d_r.is_finite() || err_d_r > 2e-10 * s_d_min {
                high_slope_tight_dual = true;
            }
            let cert_margin_r = dual_slack_lo[r] - err_d_r;
            if !cert_margin_r.is_finite() || cert_margin_r < 0.0 {
                max_ball_dual_cert =
                    max_fail_closed(max_ball_dual_cert, pos_fail_closed(-cert_margin_r));
            }
        }
        f64::INFINITY
    };

    let cb = compute_ball_cancel_bounds(
        ws,
        n_red,
        m_ineq,
        p,
        k,
        r_b,
        th_c_l2,
        gz_l2,
        zc_l2,
        fz_fro,
        gl_l2,
        fl_fro,
        act_a_max,
        act_b_max,
        act_bth_max,
        lam_ball_max,
        prim_abs_max,
        max_ball_comp,
    );

    let (s_p_ball, s_p_min) = if max_col_prim + cb.prim_col_err <= 2e-10
        && max_ball_prim + cb.prim_err <= 2e-10
        && max_ball_ineq + cb.ineq_err <= 2e-10
        && max_ball_comp + cb.comp_err <= 2e-10 * s_d_min
    {
        (1.0, 1.0)
    } else {
        compute_s_p_bounds(prob, pre.bth_s_inf, center, r_b)
    };

    let col_stat_sc = (pre.nullspace_row_l1_max * max_col_stat) / s_d_ball;
    let ball_stat_sc = (pre.nullspace_row_l1_max * max_ball_stat) / s_d_min;
    let col_prim_sc = max_col_prim / s_p_ball;
    let ball_prim_sc = max_ball_prim / s_p_min;
    let ball_ineq_sc = max_ball_ineq / s_p_min;
    let ball_dual_sc = max_ball_dual / s_d_min;
    let ball_comp_sc = max_ball_comp / (s_d_min * s_p_min);
    let (ball_max, non_dual_fast_max, fast_max) = aggregate_ball_metrics_5(
        ball_stat_sc,
        col_stat_sc,
        ball_prim_sc,
        col_prim_sc,
        ball_ineq_sc,
        ball_dual_sc,
        ball_comp_sc,
    );

    let (ball_cert_max, non_dual_cert_max, cert_max) = aggregate_ball_metrics_5(
        ball_stat_sc + (pre.nullspace_row_l1_max * max_row_stat_err) / s_d_min,
        col_stat_sc + (pre.nullspace_row_l1_max * max_row_stat_col_err) / s_d_ball,
        ball_prim_sc + cb.prim_err / s_p_min,
        col_prim_sc + cb.prim_col_err / s_p_ball,
        ball_ineq_sc + cb.ineq_err / s_p_min,
        max_ball_dual_cert / s_d_min,
        ball_comp_sc + cb.comp_err / (s_d_min * s_p_min),
    );

    let (eq_act, eq_ineq, eq_stat, _) = export_quant_risk_flags(
        prob,
        pre,
        k,
        m_ineq,
        r_b,
        gz_l2,
        fz_fro,
        act_a_max,
        lam_ball_max,
        s_p_min,
        s_d_min,
    );
    let export_scale_risk = eq_act || eq_ineq || eq_stat;

    let ball_comp_obj_sc = ball_comp_obj_scaled(prob, &ws.tier1.z_col, center, sum_ball_comp);
    let comp_obj_needs_eft = !sum_ball_comp.is_finite()
        || !cb.comp_err.is_finite()
        || !(ball_comp_obj_scaled(
            prob,
            &ws.tier1.z_col,
            center,
            sum_ball_comp + (k as f64) * cb.comp_err,
        ) <= 1e-9);

    if high_slope_tight_dual
        || export_scale_risk
        || comp_obj_needs_eft
        || !ball_max.is_finite()
        || !fast_max.is_finite()
        || !ball_cert_max.is_finite()
        || !cert_max.is_finite()
        || ball_cert_max > 5e-10
        || (fast_max <= 5e-10 && cert_max > 5e-10)
    {
        return Some(eval_ball_metrics_5_eft(
            prob, sys, center, r_b, s_d_ball, s_d_min, s_p_ball, s_p_min, worst_t, ws,
        ));
    }
    Some(BallMetrics5 {
        fast_max,
        cert_max,
        ball_max,
        ball_dual_sc,
        ball_ineq_sc,
        ball_comp_obj_sc,
        non_dual_fast_max,
        non_dual_cert_max,
        red_dual_sens_base,
        tier2_dual_sens_base,
        worst_t,
    })
}

/// Fast `O(p)` upper-bound screen for `law_red_to_orig` export quantization risk
/// (`F_orig = F_z_red / sc`, `g_orig = g_z_red - F_orig * theta_center`) when
/// `!prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2`.
/// Returns `(need_active_or_comp, need_ineq, need_stat, z_export_q)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn export_quant_risk_flags(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
    k: usize,
    m_ineq: usize,
    r_b: f64,
    gz_l2: f64,
    fz_fro: f64,
    act_a_max: f64,
    lam_ball_max: f64,
    s_p_min: f64,
    s_d_min: f64,
) -> (bool, bool, bool, f64) {
    if prob.is_zero_theta_center && prob.all_free_theta_scale_pow2 && prob.rank_eq == 0 {
        return (false, false, false, 0.0);
    }
    let mut ctr_ratio_max = 0.0f64;
    if !prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2 {
        for &oj in &prob.free_param_indices {
            let sc = prob.theta_scale[oj];
            let ratio = if sc > 0.0 && sc.is_finite() {
                (prob.theta_center[oj] / sc).abs()
            } else {
                f64::INFINITY
            };
            ctr_ratio_max = max_fail_closed(ctr_ratio_max, ratio);
        }
    }
    if prob.raw.n_eq > 0 || prob.rank_eq > 0 {
        let Some(eq) = pre
            .eq
            .as_ref()
            .filter(|eq| eq.valid && prob.raw.n_eq == prob.rank_eq)
        else {
            return (k > 0, m_ineq > k, true, f64::INFINITY);
        };
        let p_sqrt = (prob.p_eff.max(1) as f64).sqrt();
        let z_const_l2 = eq.z0_const_l2 + eq.z_norm_op_ub * gz_l2;
        let z_slope_fro = eq.z0_th_fro + eq.z_norm_op_ub * fz_fro;
        let z_orig_mag_est = z_const_l2 + (1.0 + r_b + ctr_ratio_max) * p_sqrt * z_slope_fro;
        let z_export_q = 4.0 * f64::EPSILON * z_orig_mag_est;
        let orig_a_ub = max_fail_closed(act_a_max, eq.eq_orig_a_max_l2);
        let prim_q = z_export_q * orig_a_ub;
        let comp_q = lam_ball_max * prim_q;
        let ineq_q = z_export_q * max_fail_closed(pre.max_a_ineq_norm, eq.eq_orig_a_max_l2);
        let stat_h_ub = max_fail_closed(
            pre.raw_h_inf.max(pre.h_red_inf),
            eq.eq_orig_h_op_ub * max_fail_closed(eq.z_subspace_amp, 1.0),
        );
        let stat_q = z_export_q * stat_h_ub;
        let eq_prim_q = z_export_q * eq.eq_a_row_l2_max;
        let g_orig_ub = eq.eq_orig_h_op_ub * (z_orig_mag_est + z_export_q)
            + eq.eq_f_orig_c_l2
            + eq.eq_f_orig_th_col_l2_sum * (1.0 + r_b)
            + (k as f64) * eq.eq_orig_a_max_l2 * lam_ball_max;
        let eq_lam_ub = eq.eq_pinv_fro * g_orig_ub * (1.0 + 4.0 * eq.eq_qr_ls_fac);
        let eq_comp_q = eq_lam_ub * eq_prim_q;
        let eq_risk = !eq_prim_q.is_finite()
            || !eq_comp_q.is_finite()
            || eq_prim_q > 1e-10 * s_p_min
            || eq_comp_q > 1e-10 * s_d_min * s_p_min;
        let need_act = k > 0
            && (eq_risk
                || !prim_q.is_finite()
                || !comp_q.is_finite()
                || prim_q > 1e-10 * s_p_min
                || comp_q > 1e-10 * s_d_min * s_p_min);
        let need_ineq = m_ineq > k && (!ineq_q.is_finite() || ineq_q > 1e-10 * s_p_min);
        let need_stat = eq_risk || !stat_q.is_finite() || stat_q > 1e-10 * s_d_min;
        return (need_act, need_ineq, need_stat, z_export_q);
    }
    let z_mag_est = gz_l2 + (1.0 + r_b + ctr_ratio_max) * fz_fro;
    let z_export_q = 4.0 * f64::EPSILON * z_mag_est;
    let prim_q = z_export_q * act_a_max;
    let comp_q = lam_ball_max * prim_q;
    let ineq_q = z_export_q * pre.max_a_ineq_norm;
    let stat_q = z_export_q * pre.raw_h_inf.max(pre.h_red_inf);
    let need_act = k > 0
        && (!prim_q.is_finite()
            || !comp_q.is_finite()
            || prim_q > 1e-10 * s_p_min
            || comp_q > 1e-10 * s_d_min * s_p_min);
    let need_ineq = m_ineq > k && (!ineq_q.is_finite() || ineq_q > 1e-10 * s_p_min);
    let need_stat = !stat_q.is_finite() || stat_q > 1e-10 * s_d_min;
    (need_act, need_ineq, need_stat, z_export_q)
}

#[allow(clippy::too_many_arguments)]
fn eft_row_dc_and_slope(
    a_row: &[f64],
    b_in: f64,
    bth_row: &[f64],
    z_c: &[f64],
    center: &[f64],
    f_z_red: &[f64],
    n_red: usize,
    p_eff: usize,
    fz_c: &mut [f64],
) -> (f64, f64, f64) {
    let ((az_hi, az_lo), (bt_hi, bt_lo)) = (eft_dot(a_row, z_c), eft_dot(bth_row, center));
    let (s1, e1) = two_sum(-b_in, -bt_hi);
    let (s2, e2) = two_sum(s1, az_hi);
    let (dc, mut s2_acc, mut c_max) = (s2 + (e1 + e2 - bt_lo + az_lo), 0.0f64, 0.0f64);
    for t in 0..p_eff {
        for j in 0..n_red {
            fz_c[j] = f_z_red[j * p_eff + t];
        }
        let (af_hi, af_lo) = eft_dot(a_row, fz_c);
        let (st, et) = two_sum(af_hi, -bth_row[t]);
        let vt = st + (et + af_lo);
        c_max = max_fail_closed(c_max, vt.abs());
        s2_acc = fmadd(vt, vt, s2_acc);
    }
    (dc, s2_acc.sqrt(), c_max)
}

#[allow(clippy::too_many_arguments)]
fn eft_eval_stat_dual(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    s_d_ball: f64,
    z_export_q: f64,
    init_worst_t: usize,
    h_red_is_diag: bool,
    inv_lh_diag: &[f64],
    inv_lh_fro: f64,
    inv_lh_lower: &[f64],
    inv_lh_rho: f64,
    a_u_norms: &[f64],
    a_ineq_norms: &[f64],
    z_c: &[f64],
    lc: &[f64],
    prim_ball_vec: &[f64],
    fz_c: &mut [f64],
    fl_c: &mut [f64],
    ca_c: &mut [f64],
    r_stat_row: &mut [f64],
    out_t2_dir_shifts: &mut Vec<f64>,
    out_t2_eta: &mut Vec<f64>,
    out_slope_rel: &mut f64,
) -> (f64, f64, f64, f64, f64, f64, f64, usize) {
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
    out_t2_dir_shifts.clear();
    out_t2_eta.clear();
    *out_slope_rel = 0.0;
    let check_tier1_dual_sens = !sys.used_qr_protection && !sys.used_eft_ir && k > 0;
    let check_tier2_dual_sens = (sys.used_qr_protection || sys.used_eft_ir)
        && k > 0
        && k <= n_red
        && (prob.class == ProblemClass::StrictConvexQp || k == n_red);
    let (mut m_stat, mut m_col_s, mut wt, mut wtv) = (0.0f64, 0.0f64, init_worst_t, 0.0f64);
    let mut t2_rc = if check_tier2_dual_sens {
        vec![0.0f64; n_red]
    } else {
        Vec::new()
    };
    let mut t2_rm = if check_tier2_dual_sens {
        vec![0.0f64; n_red * p_eff]
    } else {
        Vec::new()
    };
    let z_ball = if check_tier2_dual_sens {
        out_t2_eta.resize(n_red, 0.0);
        (0..n_red)
            .map(|j| {
                let fz_l2 = overflow_safe_l2(&sys.f_z_red[j * p_eff..(j + 1) * p_eff]);
                z_c[j].abs() + r_b * fz_l2
            })
            .collect::<Vec<f64>>()
    } else {
        Vec::new()
    };
    let gamma_z_eval = higham_gamma(p_eff + 4);
    for i in 0..n_red {
        let fth_row = &prob.f_th_red[i * p_eff..(i + 1) * p_eff];
        for r in 0..k {
            ca_c[r] = prob.a_ineq[sys.active_ineq[r] * n_red + i];
        }
        let (ft_hi, ft_lo) = eft_dot(fth_row, center);
        let (hz_hi, hz_lo) = if h_red_is_diag {
            two_prod(prob.h_red[i * n_red + i], z_c[i])
        } else {
            eft_dot(&prob.h_red[i * n_red..(i + 1) * n_red], z_c)
        };
        let (al_hi, al_lo) = eft_dot(ca_c, lc);
        let (s1, e1) = two_sum(prob.f_red[i], ft_hi);
        let (s2, e2) = two_sum(s1, hz_hi);
        let (s3, e3) = two_sum(s2, al_hi);
        let rs_c = s3 + (e1 + e2 + e3 + ft_lo + hz_lo + al_lo);
        let mut rs_s2 = 0.0f64;
        let hii = if h_red_is_diag {
            prob.h_red[i * n_red + i]
        } else {
            0.0
        };
        let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
        for t in 0..p_eff {
            let (hf_hi, hf_lo) = if h_red_is_diag {
                two_prod(hii, sys.f_z_red[i * p_eff + t])
            } else {
                for j in 0..n_red {
                    fz_c[j] = sys.f_z_red[j * p_eff + t];
                }
                eft_dot(h_row, fz_c)
            };
            let mut af_abs = 0.0f64;
            for r in 0..k {
                let fl = sys.f_lam[r * p_eff + t];
                fl_c[r] = fl;
                af_abs = fmadd(ca_c[r].abs(), fl.abs(), af_abs);
            }
            let (af_hi, af_lo) = eft_dot(ca_c, fl_c);
            let (st1, et1) = two_sum(fth_row[t], hf_hi);
            let m_it = st1 + (et1 + hf_lo);
            let (st2, et2) = two_sum(st1, af_hi);
            let vt = st2 + (et1 + et2 + hf_lo + af_lo);
            if check_tier2_dual_sens {
                t2_rm[i * p_eff + t] = vt;
            }
            let av = vt.abs();
            if av > wtv {
                wtv = av;
                wt = t;
            }
            let sc_it = s_d_ball + m_it.abs() + af_abs;
            let sr_it = if sc_it > 0.0 && sc_it.is_finite() {
                av / sc_it
            } else {
                f64::INFINITY
            };
            *out_slope_rel = max_fail_closed(*out_slope_rel, sr_it);
            m_col_s = max_fail_closed(m_col_s, av / (1.0 + af_abs / s_d_ball));
            rs_s2 = fmadd(vt, vt, rs_s2);
        }
        let stat_i = rs_c.abs() + r_b * rs_s2.sqrt();
        m_stat = max_fail_closed(m_stat, stat_i);
        if check_tier2_dual_sens {
            // Componentwise perturbation bound `|H| * (gamma(p+4) * z_ball + z_export_q)` at
            // row `i`: prevents dense ill-conditioned `H_{i,:} z ~= 0` cancellation from
            // underestimating exported `z_verify - z_sys` rounding.
            let abs_h_z_ball_i = if h_red_is_diag {
                hii.abs() * z_ball[i]
            } else {
                h_row
                    .iter()
                    .zip(z_ball.iter())
                    .fold(0.0f64, |acc, (&hij, &zb)| fmadd(hij.abs(), zb, acc))
            };
            let h_row_l1 = if z_export_q > 0.0 {
                if h_red_is_diag {
                    hii.abs()
                } else {
                    h_row.iter().fold(0.0f64, |acc, &v| acc + v.abs())
                }
            } else {
                0.0
            };
            let eta_i = gamma_z_eval * abs_h_z_ball_i + h_row_l1 * z_export_q;
            t2_rc[i] = rs_c;
            out_t2_eta[i] = eta_i;
            r_stat_row[i] = stat_i + eta_i;
        } else {
            r_stat_row[i] = stat_i;
        }
    }
    let (mut m_dual, mut m_comp, mut sum_comp) = (0.0f64, 0.0f64, 0.0f64);
    let sens_base = if check_tier1_dual_sens {
        compute_tier1_dual_sens_base(
            prob,
            sys,
            h_red_is_diag,
            inv_lh_diag,
            inv_lh_fro,
            inv_lh_lower,
            inv_lh_rho,
            r_stat_row,
        )
    } else {
        0.0
    };
    let tier2_sens_base = if check_tier2_dual_sens {
        let sigma_min_lb = tier2_active_sigma_min_lb(prob, sys, a_ineq_norms);
        let norm_base = div_pos_or_inf(overflow_safe_l2(r_stat_row), sigma_min_lb);
        let min_a_nrm = sys
            .active_ineq
            .iter()
            .fold(f64::INFINITY, |acc, &idx| acc.min(a_ineq_norms[idx]));
        if div_pos_or_inf(norm_base, min_a_nrm) <= 2e-10 {
            norm_base
        } else {
            out_t2_dir_shifts.resize(k, f64::INFINITY);
            match crate::kkt_tier2_solve::compute_tier2_directional_dual_shifts(
                prob,
                &sys.active_ineq,
                a_ineq_norms,
                &t2_rc,
                &t2_rm,
                out_t2_eta,
                r_b,
                out_t2_dir_shifts,
            ) {
                Some(dir_base) => dir_base,
                None => {
                    out_t2_dir_shifts.clear();
                    norm_base
                }
            }
        }
    } else {
        0.0
    };
    for r in 0..k {
        let fl_row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        let mut lam_s2 = 0.0f64;
        for t in 0..p_eff {
            let v = fl_row[t];
            lam_s2 = fmadd(v, v, lam_s2);
        }
        let lam_s = lam_s2.sqrt();
        let shift_r = if check_tier1_dual_sens {
            div_pos_or_inf(sens_base, a_u_norms[sys.active_ineq[r]])
        } else if check_tier2_dual_sens {
            tier2_dual_shift_r(
                r,
                sys.active_ineq[r],
                Some(out_t2_dir_shifts.as_slice()),
                tier2_sens_base,
                Some(a_ineq_norms),
            )
        } else {
            0.0
        };
        m_dual = max_fail_closed(m_dual, pos_fail_closed(-(lc[r] - r_b * lam_s - shift_r)));
        let comp_r = (lc[r].abs() + r_b * lam_s) * prim_ball_vec[r];
        m_comp = max_fail_closed(m_comp, comp_r);
        sum_comp += comp_r;
    }
    let red_dual_sens_base = if k == 0 {
        0.0
    } else if check_tier1_dual_sens && sens_base.is_finite() {
        sens_base
    } else {
        f64::INFINITY
    };
    (
        m_stat,
        m_col_s,
        m_dual,
        m_comp,
        sum_comp,
        red_dual_sens_base,
        tier2_sens_base,
        wt,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_ball_metrics_5_eft(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    s_d_ball: f64,
    s_d_min: f64,
    s_p_ball: f64,
    s_p_min: f64,
    init_worst_t: usize,
    ws: &mut KktWorkspace,
) -> BallMetrics5 {
    if !ws.tier2.last_dir_shifts.is_empty() {
        ws.tier2.last_dir_shifts.clear();
    }
    if !r_b.is_finite()
        || r_b < 0.0
        || !s_d_ball.is_finite()
        || !(s_d_ball > 0.0)
        || !s_d_min.is_finite()
        || !(s_d_min > 0.0)
        || !s_p_ball.is_finite()
        || !(s_p_ball > 0.0)
        || !s_p_min.is_finite()
        || !(s_p_min > 0.0)
    {
        return BallMetrics5::all_inf(init_worst_t);
    }
    let (n_red, m_ineq, p_eff, k) = (prob.n_red, prob.m_ineq, prob.p_eff, sys.active_ineq.len());
    let need = 3 * n_red + 5 * k;
    if ws.eft_scratch.len() < need {
        ws.eft_scratch.resize(need, 0.0);
    }
    ws.tier1.is_active.resize(m_ineq, false);
    ws.tier1.is_active.fill(false);

    let pre = &*ws.pre;
    let h_red_is_diag = pre.h_red_is_diag;
    let inv_lh_fro = pre.inv_lh_fro;
    let inv_lh_lower = &pre.inv_lh_lower;
    let inv_lh_rho = pre.whiten_err.inv_lh_rho;
    let nullspace_row_l1_max = pre.nullspace_row_l1_max;
    let inv_lh_diag = &pre.inv_lh_diag;
    let a_u_norms = &pre.a_u_norms;
    let a_ineq_norms = &pre.a_ineq_norms;
    let is_active = &mut ws.tier1.is_active;

    let (z_c, rest) = ws.eft_scratch.split_at_mut(n_red);
    let (fz_col, rest) = rest.split_at_mut(n_red);
    let (r_stat_row, rest) = rest.split_at_mut(n_red);
    let (lam_c, rest) = rest.split_at_mut(k);
    let (fl_col, rest) = rest.split_at_mut(k);
    let (ca_col, rest) = rest.split_at_mut(k);
    let (prim_ball_vec, rest) = rest.split_at_mut(k);
    let (lam_rec, _) = rest.split_at_mut(k);

    eft_eval_affine_vec(&sys.f_z_red, &sys.g_z_red, center, z_c);
    eft_eval_affine_vec(&sys.f_lam, &sys.g_lam, center, lam_c);

    let (mut max_col_prim, mut max_ball_prim, mut max_ball_ineq) = (0.0f64, 0.0f64, 0.0f64);
    let mut act_a_max_eft = 0.0f64;
    stack_or_heap_f64!(rp_s_vec, k, 32);
    for r in 0..k {
        let idx = sys.active_ineq[r];
        is_active[idx] = true;
        act_a_max_eft = max_fail_closed(act_a_max_eft, pre.a_ineq_norms[idx]);
        let (rp_c, rp_s, c_mx) = eft_row_dc_and_slope(
            &prob.a_ineq[idx * n_red..(idx + 1) * n_red],
            prob.b_ineq[idx],
            &prob.b_th_ineq[idx * p_eff..(idx + 1) * p_eff],
            z_c,
            center,
            &sys.f_z_red,
            n_red,
            p_eff,
            fz_col,
        );
        max_col_prim = max_fail_closed(max_col_prim, c_mx);
        rp_s_vec[r] = rp_s;
        prim_ball_vec[r] = rp_c.abs() + r_b * rp_s;
        max_ball_prim = max_fail_closed(max_ball_prim, pos_fail_closed(rp_c + r_b * rp_s));
    }
    // Cold-path exported-law quantization guard for non-power-of-2 / shifted theta scaling or
    // equality-reduced high-condition laws: covers active primal/comp, inactive primal, and stat.
    let (eq_act, eq_ineq, mut eq_stat, z_export_q) =
        if !prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2 || prob.rank_eq > 0 {
            let mut lam_max_est = 0.0f64;
            for r in 0..k {
                let ls = crate::kkt::overflow_safe_l2(&sys.f_lam[r * p_eff..(r + 1) * p_eff]);
                lam_max_est = max_fail_closed(lam_max_est, lam_c[r].abs() + r_b * ls);
            }
            let gz_l2_eft = crate::kkt::overflow_safe_l2(&sys.g_z_red);
            let fz_fro_eft = crate::kkt::overflow_safe_l2(&sys.f_z_red);
            export_quant_risk_flags(
                prob,
                &ws.pre,
                k,
                m_ineq,
                r_b,
                gz_l2_eft,
                fz_fro_eft,
                act_a_max_eft,
                lam_max_est,
                s_p_min,
                s_d_min,
            )
        } else {
            (false, false, false, 0.0)
        };
    let check_tier2_dual_sens_eft = (sys.used_qr_protection || sys.used_eft_ir)
        && k > 0
        && k <= n_red
        && (prob.class == ProblemClass::StrictConvexQp || k == n_red);
    if check_tier2_dual_sens_eft && z_export_q > 0.0 && !eq_stat {
        let sigma_lb_chk = tier2_active_sigma_min_lb(prob, sys, a_ineq_norms);
        let min_a_nrm_chk = sys
            .active_ineq
            .iter()
            .fold(f64::INFINITY, |acc, &idx| acc.min(a_ineq_norms[idx]));
        let stat_q_amp = if sigma_lb_chk > 0.0
            && sigma_lb_chk.is_finite()
            && min_a_nrm_chk > 0.0
            && min_a_nrm_chk.is_finite()
        {
            (z_export_q * pre.raw_h_inf.max(pre.h_red_inf) * (n_red as f64).sqrt())
                / (min_a_nrm_chk * sigma_lb_chk)
        } else {
            f64::INFINITY
        };
        if !stat_q_amp.is_finite() || stat_q_amp > 1e-10 * s_d_min {
            eq_stat = true;
        }
    }
    let exported_law = if eq_act || eq_ineq || eq_stat {
        let (n_orig, p_orig) = (prob.n_orig, prob.p_orig);
        let mut f_orig = vec![0.0f64; n_orig * p_orig];
        let mut g_orig = vec![0.0f64; n_orig];
        prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, &mut f_orig, &mut g_orig);
        let mut th_o = vec![0.0f64; p_orig];
        prob.theta_norm_to_orig(center, &mut th_o);
        let mut z_orig_exp = vec![0.0f64; n_orig];
        eft_eval_affine_vec(&f_orig, &g_orig, &th_o, &mut z_orig_exp);
        Some((f_orig, th_o, z_orig_exp))
    } else {
        None
    };
    let need_orig_row_buf = eq_act || eq_ineq || (prob.raw.n_eq > 0 && exported_law.is_some());
    let mut f_orig_col_exp = if need_orig_row_buf {
        vec![0.0f64; prob.n_orig]
    } else {
        Vec::new()
    };
    let mut u_exp_buf = if need_orig_row_buf {
        vec![0.0f64; p_eff]
    } else {
        Vec::new()
    };
    if eq_act {
        if let Some((ref f_orig, ref th_o, ref z_orig_exp)) = exported_law {
            for r in 0..k {
                let orig_idx = prob.ineq_orig_indices[sys.active_ineq[r]];
                let (rp_exp, u_exp_norm) = eval_exported_orig_row_ball(
                    prob,
                    orig_idx,
                    f_orig,
                    th_o,
                    z_orig_exp,
                    &mut f_orig_col_exp,
                    &mut u_exp_buf,
                );
                let rp_s_eff = max_fail_closed(rp_s_vec[r], u_exp_norm);
                let rp_exp_ball = rp_exp.abs() + r_b * rp_s_eff;
                prim_ball_vec[r] = max_fail_closed(prim_ball_vec[r], rp_exp_ball);
                max_ball_prim =
                    max_fail_closed(max_ball_prim, pos_fail_closed(rp_exp + r_b * rp_s_eff));
            }
        }
    }
    if prob.raw.n_eq > 0 {
        if let Some((ref f_orig, ref th_o, ref z_orig_exp)) = exported_law {
            for &eq_u32 in prob.raw.eq {
                let orig_idx = eq_u32 as usize;
                let (rp_exp, u_exp_norm) = eval_exported_orig_row_ball(
                    prob,
                    orig_idx,
                    f_orig,
                    th_o,
                    z_orig_exp,
                    &mut f_orig_col_exp,
                    &mut u_exp_buf,
                );
                let rp_eq_ball = rp_exp.abs() + r_b * u_exp_norm;
                max_ball_prim = max_fail_closed(max_ball_prim, rp_eq_ball);
            }
        }
    }
    for idx in 0..m_ineq {
        if is_active[idx] {
            continue;
        }
        let (d_c, u_s, _) = eft_row_dc_and_slope(
            &prob.a_ineq[idx * n_red..(idx + 1) * n_red],
            prob.b_ineq[idx],
            &prob.b_th_ineq[idx * p_eff..(idx + 1) * p_eff],
            z_c,
            center,
            &sys.f_z_red,
            n_red,
            p_eff,
            fz_col,
        );
        let ineq_val = d_c + r_b * u_s;
        max_ball_ineq = max_fail_closed(max_ball_ineq, pos_fail_closed(ineq_val));
        if eq_ineq {
            let row_a_norm = ws
                .pre
                .eq
                .as_ref()
                .and_then(|eq| eq.eq_orig_a_row_l2.get(idx).copied())
                .map_or(ws.pre.a_ineq_norms[idx], |on| {
                    max_fail_closed(ws.pre.a_ineq_norms[idx], on)
                });
            let row_q = z_export_q * row_a_norm;
            if !ineq_val.is_finite() || !row_q.is_finite() || ineq_val + row_q > 0.0 {
                if let Some((ref f_orig, ref th_o, ref z_orig_exp)) = exported_law {
                    let orig_idx = prob.ineq_orig_indices[idx];
                    let (d_exp, u_exp_n) = eval_exported_orig_row_ball(
                        prob,
                        orig_idx,
                        f_orig,
                        th_o,
                        z_orig_exp,
                        &mut f_orig_col_exp,
                        &mut u_exp_buf,
                    );
                    max_ball_ineq =
                        max_fail_closed(max_ball_ineq, pos_fail_closed(d_exp + r_b * u_exp_n));
                }
            }
        }
    }

    // When `eq_stat` is active, exact exported-law stationarity `(g_orig_stat, m_orig_stat)` is
    // evaluated directly below (so pass `0.0` blind `z_export_q` into `eft_eval_stat_dual` to
    // avoid double-counting coarse `||F_z|| * eps` over-approximation).
    let z_export_q_blind = if eq_stat { 0.0 } else { z_export_q };
    let mut t2_dir_shifts = Vec::new();
    let mut t2_eta = Vec::new();
    let mut m_slope_rel = 0.0f64;
    let (
        mut m_stat,
        mut m_col_s,
        mut m_dual,
        mut m_comp,
        mut sum_comp,
        mut red_dual_sens_base,
        mut tier2_dual_sens_base,
        mut worst_t,
    ) = eft_eval_stat_dual(
        prob,
        sys,
        center,
        r_b,
        s_d_ball,
        z_export_q_blind,
        init_worst_t,
        h_red_is_diag,
        inv_lh_diag,
        inv_lh_fro,
        inv_lh_lower,
        inv_lh_rho,
        a_u_norms,
        a_ineq_norms,
        z_c,
        lam_c,
        prim_ball_vec,
        fz_col,
        fl_col,
        ca_col,
        r_stat_row,
        &mut t2_dir_shifts,
        &mut t2_eta,
        &mut m_slope_rel,
    );
    let mut lam_rec_valid_at_center = false;
    let mut used_lam_rec = false;
    if !((nullspace_row_l1_max * m_stat) / s_d_min <= 5e-10) && k > 0 && k <= n_red {
        lam_rec.fill(0.0);
        if recover_point_duals_at(prob, &sys.active_ineq, center, z_c, lam_rec) {
            lam_rec_valid_at_center = true;
            let mut t2_dir_shifts2 = Vec::new();
            let mut t2_eta2 = Vec::new();
            let mut m_slope_rel2 = 0.0f64;
            let (s2, cs2, d2, c2, sc2, _sb2, t2b2, wt2) = eft_eval_stat_dual(
                prob,
                sys,
                center,
                r_b,
                s_d_ball,
                z_export_q_blind,
                init_worst_t,
                h_red_is_diag,
                inv_lh_diag,
                inv_lh_fro,
                inv_lh_lower,
                inv_lh_rho,
                a_u_norms,
                a_ineq_norms,
                z_c,
                lam_rec,
                prim_ball_vec,
                fz_col,
                fl_col,
                ca_col,
                r_stat_row,
                &mut t2_dir_shifts2,
                &mut t2_eta2,
                &mut m_slope_rel2,
            );
            let cur_w = max_fail_closed(
                max_fail_closed((nullspace_row_l1_max * m_stat) / s_d_min, m_dual / s_d_min),
                m_comp / (s_d_min * s_p_min),
            );
            let rec_w = max_fail_closed(
                max_fail_closed((nullspace_row_l1_max * s2) / s_d_min, d2 / s_d_min),
                c2 / (s_d_min * s_p_min),
            );
            if rec_w.is_finite() && rec_w < cur_w {
                m_stat = s2;
                m_col_s = cs2;
                m_slope_rel = m_slope_rel2;
                m_dual = d2;
                m_comp = c2;
                sum_comp = sc2;
                // `sys.g_lam` / `sys.f_lam` were not updated to `lam_rec`, so `eq_ball_early_exit_ub`
                // must fail closed for `n_eq > 0` instead of pairing `lam_rec` sensitivity with stale
                // `sys.g_lam` slacks (`n_eq == 0` early-returns before using this field).
                red_dual_sens_base = f64::INFINITY;
                tier2_dual_sens_base = t2b2;
                t2_dir_shifts = t2_dir_shifts2;
                t2_eta = t2_eta2;
                worst_t = wt2;
                used_lam_rec = true;
            }
        }
    }

    if eq_stat {
        if let Some((ref f_orig, ref th_o, ref z_orig_exp)) = exported_law {
            let (n_orig, p_orig) = (prob.n_orig, prob.p_orig);
            let lam_eff: &[f64] = if used_lam_rec { lam_rec } else { lam_c };
            let mut h_row = vec![0.0f64; n_orig];
            let mut f_orig_col = vec![0.0f64; n_orig];
            let mut ca_orig = vec![0.0f64; k];
            let mut g_orig_stat = vec![0.0f64; n_orig];
            let mut m_orig_stat = vec![0.0f64; n_orig * p_eff];
            let mut m_hf_abs_mat = vec![0.0f64; n_orig * p_eff];
            let mut af_abs_mat = vec![0.0f64; n_orig * p_eff];
            for i in 0..n_orig {
                for j in 0..n_orig {
                    h_row[j] = prob.raw.h_sym(i, j);
                }
                let (hz_hi, hz_lo) = eft_dot(&h_row, z_orig_exp);
                let (ft_hi, ft_lo) = eft_dot(&prob.raw.f_th[i * p_orig..(i + 1) * p_orig], th_o);
                for r in 0..k {
                    let orig_idx = prob.ineq_orig_indices[sys.active_ineq[r]];
                    ca_orig[r] = prob.raw.a[orig_idx * n_orig + i];
                }
                let (al_hi, al_lo) = eft_dot(&ca_orig, &lam_eff[..k]);
                let (s1, e1) = two_sum(prob.raw.f[i], ft_hi);
                let (s2, e2) = two_sum(s1, hz_hi);
                let (s3, e3) = two_sum(s2, al_hi);
                g_orig_stat[i] = s3 + (e1 + e2 + e3 + ft_lo + hz_lo + al_lo);
                for fj in 0..p_eff {
                    let oj = prob.free_param_indices[fj];
                    for j in 0..n_orig {
                        f_orig_col[j] = f_orig[j * p_orig + oj];
                    }
                    let m_hf = empqp_core::eft::eft_affine_eval(
                        prob.raw.f_th[i * p_orig + oj],
                        &h_row,
                        &f_orig_col,
                    ) * prob.theta_scale[oj];
                    let mut af_abs_ij = 0.0f64;
                    for r in 0..k {
                        let fl = sys.f_lam[r * p_eff + fj];
                        fl_col[r] = fl;
                        af_abs_ij = fmadd(ca_orig[r].abs(), fl.abs(), af_abs_ij);
                    }
                    let (af_hi, af_lo) = eft_dot(&ca_orig, &fl_col[..k]);
                    let (st, et) = two_sum(m_hf, af_hi);
                    m_orig_stat[i * p_eff + fj] = st + (et + af_lo);
                    m_hf_abs_mat[i * p_eff + fj] = m_hf.abs();
                    af_abs_mat[i * p_eff + fj] = af_abs_ij;
                }
            }
            let mut apply_t2_dir_shifts = |rc: &[f64], rm: &[f64]| {
                if !(check_tier2_dual_sens_eft && t2_eta.len() == n_red) {
                    return;
                }
                let mut exp_shifts = vec![f64::INFINITY; k];
                match crate::kkt_tier2_solve::compute_tier2_directional_dual_shifts(
                    prob,
                    &sys.active_ineq,
                    a_ineq_norms,
                    rc,
                    rm,
                    &t2_eta,
                    r_b,
                    &mut exp_shifts,
                ) {
                    Some(exp_base) => {
                        tier2_dual_sens_base = max_fail_closed(tier2_dual_sens_base, exp_base);
                        if t2_dir_shifts.len() != k {
                            t2_dir_shifts = exp_shifts.clone();
                        } else {
                            for r in 0..k {
                                t2_dir_shifts[r] = max_fail_closed(t2_dir_shifts[r], exp_shifts[r]);
                            }
                        }
                        for r in 0..k {
                            let ls = overflow_safe_l2(&sys.f_lam[r * p_eff..(r + 1) * p_eff]);
                            m_dual = max_fail_closed(
                                m_dual,
                                pos_fail_closed(-(lam_eff[r] - r_b * ls - exp_shifts[r])),
                            );
                        }
                    }
                    None => {
                        tier2_dual_sens_base = f64::INFINITY;
                        t2_dir_shifts.clear();
                        m_dual = f64::INFINITY;
                    }
                }
            };
            if prob.rank_eq == 0 {
                for i in 0..n_orig {
                    let s_row =
                        crate::kkt::overflow_safe_l2(&m_orig_stat[i * p_eff..(i + 1) * p_eff]);
                    m_stat = max_fail_closed(m_stat, g_orig_stat[i].abs() + r_b * s_row);
                    for fj in 0..p_eff {
                        let sc_ij =
                            s_d_ball + m_hf_abs_mat[i * p_eff + fj] + af_abs_mat[i * p_eff + fj];
                        if sc_ij > 0.0 && sc_ij.is_finite() {
                            m_slope_rel = max_fail_closed(
                                m_slope_rel,
                                m_orig_stat[i * p_eff + fj].abs() / sc_ij,
                            );
                        } else {
                            m_slope_rel = f64::INFINITY;
                        }
                    }
                }
                apply_t2_dir_shifts(&g_orig_stat, &m_orig_stat);
            } else if prob.nullspace_z.len() == n_orig * n_red {
                let mut z_col = vec![0.0f64; n_orig];
                let mut m_col = vec![0.0f64; n_orig];
                let mut s_vec = vec![0.0f64; p_eff];
                let mut exp_rc = if check_tier2_dual_sens_eft {
                    vec![0.0f64; n_red]
                } else {
                    Vec::new()
                };
                let mut exp_rm = if check_tier2_dual_sens_eft {
                    vec![0.0f64; n_red * p_eff]
                } else {
                    Vec::new()
                };
                for i in 0..n_red {
                    for j in 0..n_orig {
                        z_col[j] = prob.nullspace_z[j * n_red + i];
                    }
                    let rc = empqp_core::eft::eft_dot_value(&z_col, &g_orig_stat);
                    for fj in 0..p_eff {
                        for j in 0..n_orig {
                            m_col[j] = m_orig_stat[j * p_eff + fj];
                        }
                        s_vec[fj] = empqp_core::eft::eft_dot_value(&z_col, &m_col);
                    }
                    if check_tier2_dual_sens_eft {
                        exp_rc[i] = rc;
                        exp_rm[i * p_eff..(i + 1) * p_eff].copy_from_slice(&s_vec);
                    }
                    let s_row = crate::kkt::overflow_safe_l2(&s_vec);
                    m_stat = max_fail_closed(m_stat, rc.abs() + r_b * s_row);
                }
                apply_t2_dir_shifts(&exp_rc, &exp_rm);
                // Exact original-coordinate slope stationarity with equality multiplier elimination
                // via `eq_qr` (matches `empqp-verify` Stage 3 `eval_ball_stat_err_ws`).
                if let Some((ref eq_qr, ref eq_col_norms)) = ws.pre.eq_qr {
                    let k_eq = eq_col_norms.len();
                    if k_eq > 0 && k_eq <= prob.raw.eq.len() {
                        let mut rhs_eq = vec![0.0f64; n_orig];
                        let mut qtb_eq = vec![0.0f64; n_orig];
                        let mut x_eq = vec![0.0f64; k_eq];
                        let mut dx_eq = vec![0.0f64; k_eq];
                        let mut f_nu_col = vec![0.0f64; k_eq];
                        let mut orig_slope_ok = true;
                        let mut orig_e_slope = vec![0.0f64; n_orig * p_eff];
                        for fj in 0..p_eff {
                            for i in 0..n_orig {
                                rhs_eq[i] = -m_orig_stat[i * p_eff + fj];
                            }
                            if qr_solve_ls_into(eq_qr, &rhs_eq, &mut x_eq, &mut qtb_eq).is_err() {
                                orig_slope_ok = false;
                                m_slope_rel = f64::INFINITY;
                                break;
                            }
                            for q in 0..k_eq {
                                f_nu_col[q] = if eq_col_norms[q] > 0.0 {
                                    x_eq[q] / eq_col_norms[q]
                                } else {
                                    0.0
                                };
                            }
                            // 1-step EFT-IR on `f_nu[:, fj]`.
                            for i in 0..n_orig {
                                let (mut s_hi, mut s_lo) = (m_orig_stat[i * p_eff + fj], 0.0f64);
                                for (q, &eq_u32) in prob.raw.eq.iter().enumerate().take(k_eq) {
                                    let (p, e) = two_prod(
                                        prob.raw.a[(eq_u32 as usize) * n_orig + i],
                                        f_nu_col[q],
                                    );
                                    let (sn, qq) = two_sum(s_hi, p);
                                    s_hi = sn;
                                    s_lo += qq + e;
                                }
                                rhs_eq[i] = -(s_hi + s_lo);
                            }
                            if qr_solve_ls_into(eq_qr, &rhs_eq, &mut dx_eq, &mut qtb_eq).is_ok() {
                                for q in 0..k_eq {
                                    if eq_col_norms[q] > 0.0 && dx_eq[q].is_finite() {
                                        f_nu_col[q] += dx_eq[q] / eq_col_norms[q];
                                    }
                                }
                            }
                            for i in 0..n_orig {
                                let (mut s_hi, mut s_lo) = (m_orig_stat[i * p_eff + fj], 0.0f64);
                                let mut aeq_f_abs = 0.0f64;
                                for (q, &eq_u32) in prob.raw.eq.iter().enumerate().take(k_eq) {
                                    let a_qi = prob.raw.a[(eq_u32 as usize) * n_orig + i];
                                    let fq = f_nu_col[q];
                                    let (p, e) = two_prod(a_qi, fq);
                                    let (sn, qq) = two_sum(s_hi, p);
                                    s_hi = sn;
                                    s_lo += qq + e;
                                    aeq_f_abs = fmadd(a_qi.abs(), fq.abs(), aeq_f_abs);
                                }
                                let e_ij = s_hi + s_lo;
                                orig_e_slope[i * p_eff + fj] = e_ij;
                                let sc_ij = s_d_ball
                                    + m_hf_abs_mat[i * p_eff + fj]
                                    + af_abs_mat[i * p_eff + fj]
                                    + aeq_f_abs;
                                if e_ij.is_finite() && sc_ij > 0.0 && sc_ij.is_finite() {
                                    m_slope_rel = max_fail_closed(m_slope_rel, e_ij.abs() / sc_ij);
                                } else {
                                    m_slope_rel = f64::INFINITY;
                                }
                            }
                        }
                        if orig_slope_ok {
                            for i in 0..n_orig {
                                rhs_eq[i] = -g_orig_stat[i];
                            }
                            if qr_solve_ls_into(eq_qr, &rhs_eq, &mut x_eq, &mut qtb_eq).is_ok() {
                                for q in 0..k_eq {
                                    f_nu_col[q] = if eq_col_norms[q] > 0.0 {
                                        x_eq[q] / eq_col_norms[q]
                                    } else {
                                        0.0
                                    };
                                }
                                for i in 0..n_orig {
                                    let (mut s_hi, mut s_lo) = (g_orig_stat[i], 0.0f64);
                                    for (q, &eq_u32) in prob.raw.eq.iter().enumerate().take(k_eq) {
                                        let (p, e) = two_prod(
                                            prob.raw.a[(eq_u32 as usize) * n_orig + i],
                                            f_nu_col[q],
                                        );
                                        let (sn, qq) = two_sum(s_hi, p);
                                        s_hi = sn;
                                        s_lo += qq + e;
                                    }
                                    rhs_eq[i] = -(s_hi + s_lo);
                                }
                                if qr_solve_ls_into(eq_qr, &rhs_eq, &mut dx_eq, &mut qtb_eq).is_ok()
                                {
                                    for q in 0..k_eq {
                                        if eq_col_norms[q] > 0.0 && dx_eq[q].is_finite() {
                                            f_nu_col[q] += dx_eq[q] / eq_col_norms[q];
                                        }
                                    }
                                }
                                for i in 0..n_orig {
                                    let (mut s_hi, mut s_lo) = (g_orig_stat[i], 0.0f64);
                                    for (q, &eq_u32) in prob.raw.eq.iter().enumerate().take(k_eq) {
                                        let (p, e) = two_prod(
                                            prob.raw.a[(eq_u32 as usize) * n_orig + i],
                                            f_nu_col[q],
                                        );
                                        let (sn, qq) = two_sum(s_hi, p);
                                        s_hi = sn;
                                        s_lo += qq + e;
                                    }
                                    let ec_i = s_hi + s_lo;
                                    let s_row = crate::kkt::overflow_safe_l2(
                                        &orig_e_slope[i * p_eff..(i + 1) * p_eff],
                                    );
                                    let bs_orig = (ec_i.abs() + r_b * s_row) / s_d_ball;
                                    m_slope_rel = max_fail_closed(m_slope_rel, bs_orig);
                                }
                            } else {
                                m_slope_rel = f64::INFINITY;
                            }
                        }
                    }
                }
            }
        }
    }

    // Extreme dual-slope / origin-anchoring audit: when `||F_lam[r]||_2 * rt_eps` or
    // `|g_lam[r]| * eps` is non-negligible relative to `s_d_min`, `sys.g_lam + sys.f_lam . center`
    // can suffer severe origin-anchoring cancellation (`~1e-14 * ||F_lam||`) or export round-trip
    // quantization (`~1e-15 * ||F_lam||`). Recover the exact center dual directly at the exported
    // round-tripped center `c_rt` so neither origin cancellation nor `f64` export shift escapes.
    if k > 0 && k <= n_red && center.len() == p_eff {
        let th_c_l2 = center.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
        let rt_base = geom_rt_base_l2(p_eff, th_c_l2);
        let high_dual_slope = (0..k).any(|r| {
            let fl = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
            let ls = crate::kkt::overflow_safe_l2(fl);
            !ls.is_finite()
                || ls * rt_base > 2e-10 * s_d_min
                || sys.g_lam[r].abs() * (8.0 * f64::EPSILON) > 2e-10 * s_d_min
        });
        if high_dual_slope {
            stack_or_heap_f64!(c_rt, p_eff, 32);
            let rt_diff = roundtrip_center_norm(prob, center, c_rt);
            let th_rt_l2 = c_rt.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
            let rt_margin = geom_rt_base_l2(p_eff, th_rt_l2);
            let rec_ok = if rt_diff == 0.0 {
                if lam_rec_valid_at_center {
                    true
                } else {
                    lam_rec.fill(0.0);
                    recover_point_duals_at(prob, &sys.active_ineq, center, z_c, lam_rec)
                }
            } else {
                stack_or_heap_f64!(z_rt, n_red, 32);
                eft_eval_affine_vec(&sys.f_z_red, &sys.g_z_red, c_rt, z_rt);
                lam_rec.fill(0.0);
                recover_point_duals_at(prob, &sys.active_ineq, c_rt, z_rt, lam_rec)
            };
            for r in 0..k {
                let fl = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
                let ls = crate::kkt::overflow_safe_l2(fl);
                let (lc_eff, extra_rt) = if rec_ok {
                    (lam_rec[r], rt_margin)
                } else {
                    (lam_c[r], rt_margin + rt_diff)
                };
                let shift_r = tier2_dual_shift_r(
                    r,
                    sys.active_ineq[r],
                    Some(t2_dir_shifts.as_slice()),
                    tier2_dual_sens_base,
                    Some(a_ineq_norms),
                );
                let pad_r =
                    ls * extra_rt + 16.0 * f64::EPSILON * (lc_eff.abs() + r_b * ls) + shift_r;
                m_dual = max_fail_closed(m_dual, pos_fail_closed(-(lc_eff - r_b * ls - pad_r)));
            }
        }
    }

    let ball_ineq_sc = max_ball_ineq / s_p_min;
    let ball_dual_sc = m_dual / s_d_min;
    let ball_comp_obj_sc = ball_comp_obj_scaled(prob, z_c, center, sum_comp);
    let ball_stat_sc = max_fail_closed((nullspace_row_l1_max * m_stat) / s_d_min, m_slope_rel);
    let (ball_max, non_dual_fast_max, fast_max) = aggregate_ball_metrics_5(
        ball_stat_sc,
        nullspace_row_l1_max * m_col_s / s_d_ball,
        max_ball_prim / s_p_min,
        max_col_prim / s_p_ball,
        ball_ineq_sc,
        ball_dual_sc,
        m_comp / (s_d_min * s_p_min),
    );
    if t2_dir_shifts.len() == k {
        ws.tier2.last_dir_shifts = t2_dir_shifts;
    } else if !ws.tier2.last_dir_shifts.is_empty() {
        ws.tier2.last_dir_shifts.clear();
    }
    BallMetrics5 {
        fast_max,
        cert_max: fast_max,
        ball_max,
        ball_dual_sc,
        ball_ineq_sc,
        ball_comp_obj_sc,
        non_dual_fast_max,
        non_dual_cert_max: non_dual_fast_max,
        red_dual_sens_base,
        tier2_dual_sens_base,
        worst_t,
    }
}

fn check_orig_center_and_probes(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    worst_t: usize,
    ws: &KktWorkspace,
) -> f64 {
    let mut max_orig = ws.check_orig_kkt_at(prob, sys, center);
    let check_exported = has_eccentric_or_aspect_export_risk(prob)
        || ((!prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2)
            && (!max_orig.is_finite() || max_orig > 1e-11));
    let exported_law = if check_exported {
        let mut f_orig = vec![0.0f64; prob.n_orig * prob.p_orig];
        let mut g_orig = vec![0.0f64; prob.n_orig];
        prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, &mut f_orig, &mut g_orig);
        Some((f_orig, g_orig))
    } else {
        None
    };
    if let Some((ref f_orig, ref g_orig)) = exported_law {
        max_orig = max_fail_closed(
            max_orig,
            check_exported_orig_kkt_at(&ws.pre.eq_qr, prob, sys, f_orig, g_orig, center),
        );
    }
    let p_eff = prob.p_eff;
    if r_b > 0.0 && p_eff > 0 && worst_t < p_eff {
        stack_or_heap_f64!(probe, p_eff, 32);
        let step = 0.95 * r_b;
        for sgn in [1.0f64, -1.0f64] {
            probe.copy_from_slice(center);
            probe[worst_t] = fmadd(sgn, step, probe[worst_t]).clamp(-1.0, 1.0);
            max_orig = max_fail_closed(max_orig, ws.check_orig_kkt_at(prob, sys, probe));
            if let Some((ref f_orig, ref g_orig)) = exported_law {
                max_orig = max_fail_closed(
                    max_orig,
                    check_exported_orig_kkt_at(&ws.pre.eq_qr, prob, sys, f_orig, g_orig, probe),
                );
            }
        }
    }
    max_orig
}

/// Full-ball original-space certification for well-conditioned `n_eq > 0` early-keep when
/// analytical `eq_ball_early_exit_ub` fails solely due to conservative `eq_qr_ls_fac`:
/// 1) Enforces `red_dual_sens_base.is_finite()` (never bypassing `used_lam_rec == true`) and
///    `eq.valid && eq.eq_qr_rcond >= 1e-10`;
/// 2) Certifies EVERY original equality row over the ENTIRE Euclidean ball `B(center, r_b)` via
///    exact Cauchy-Schwarz `(|r_i(c)| + err_c + r_b * (||s_i||_2 + err_s)) / s_p_lb <= 5e-10`
///    (catching any equality violation perpendicular to `worst_t`);
/// 3) Superimposes `check_orig_center_and_probes(..., worst_t) <= 5e-10`.
#[allow(clippy::too_many_arguments)]
fn verify_orig_eq_ball_early_keep(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    worst_t: usize,
    red_dual_sens_base: f64,
    ws: &KktWorkspace,
) -> Option<f64> {
    let (n_orig, n_red, p_orig, p_eff) = (prob.n_orig, prob.n_red, prob.p_orig, prob.p_eff);
    if prob.raw.n_eq == 0
        || prob.raw.n_eq != prob.rank_eq
        || center.len() != p_eff
        || !r_b.is_finite()
        || r_b < 0.0
        || !red_dual_sens_base.is_finite()
        || red_dual_sens_base < 0.0
        || sys.g_z_red.len() != n_red
        || sys.f_z_red.len() != n_red * p_eff
    {
        return None;
    }
    let eq = ws.pre.eq.as_ref()?;
    if !eq.valid || eq.eq_qr_rcond < 1e-10 {
        return None;
    }
    let (_, s_p_lb) = compute_s_d_min_and_s_p_lb(prob, &ws.pre, center, r_b)?;
    if !(s_p_lb > 0.0 && s_p_lb.is_finite()) {
        return None;
    }

    // Center original coordinates & normalized-parameter sensitivity columns `F_z_orig_norm[:, t]`.
    let mut z_red_c = vec![0.0f64; n_red];
    eft_eval_affine_vec(&sys.f_z_red, &sys.g_z_red, center, &mut z_red_c);
    let mut z_orig_c = vec![0.0f64; n_orig];
    prob.z_red_to_orig(&z_red_c, center, &mut z_orig_c);
    let mut th_orig_c = vec![0.0f64; p_orig];
    prob.theta_norm_to_orig(center, &mut th_orig_c);

    let mut f_z_orig_cols = vec![0.0f64; p_eff * n_orig];
    for t in 0..p_eff {
        let dst = &mut f_z_orig_cols[t * n_orig..(t + 1) * n_orig];
        for i in 0..n_orig {
            let mut v = prob.z0_th[i * p_eff + t];
            let q_row = &prob.nullspace_z[i * n_red..(i + 1) * n_red];
            for j in 0..n_red {
                v = fmadd(q_row[j], sys.f_z_red[j * p_eff + t], v);
            }
            dst[i] = v;
        }
    }

    stack_or_heap_f64!(slopes, p_eff, 32);
    stack_or_heap_f64!(slope_errs, p_eff, 32);
    let mut max_eq_prim = 0.0f64;
    for &eq_u32 in prob.raw.eq {
        let orig_r = eq_u32 as usize;
        let a_eq = &prob.raw.a[orig_r * n_orig..(orig_r + 1) * n_orig];
        let b_th_eq = &prob.raw.b_th[orig_r * p_orig..(orig_r + 1) * p_orig];
        let b_eq = prob.raw.b[orig_r];
        let (az_c, e_az) = neumaier_dot_with_err(a_eq, &z_orig_c);
        let (bt_c, e_bt) = neumaier_dot_with_err(b_th_eq, &th_orig_c);
        let rc = az_c - b_eq - bt_c;
        let err_rc = e_az + e_bt + 4.0 * f64::EPSILON * (az_c.abs() + b_eq.abs() + bt_c.abs());
        for t in 0..p_eff {
            let f_col = &f_z_orig_cols[t * n_orig..(t + 1) * n_orig];
            let (az_t, e_az_t) = neumaier_dot_with_err(a_eq, f_col);
            let orig_j = prob.free_param_indices[t];
            let bt_t = b_th_eq[orig_j] * prob.theta_scale[orig_j];
            slopes[t] = az_t - bt_t;
            slope_errs[t] = e_az_t + 4.0 * f64::EPSILON * (az_t.abs() + bt_t.abs());
        }
        let s_l2 = overflow_safe_l2(slopes);
        let err_s_l2 = overflow_safe_l2(slope_errs);
        let eq_ub = (rc.abs() + err_rc + r_b * (s_l2 + err_s_l2)) / s_p_lb;
        if !eq_ub.is_finite() || eq_ub > 5e-10 {
            return None;
        }
        max_eq_prim = max_fail_closed(max_eq_prim, eq_ub);
    }

    let max_orig = check_orig_center_and_probes(prob, sys, center, r_b, worst_t, ws);
    if !max_orig.is_finite() || max_orig > 5e-10 {
        return None;
    }
    Some(max_fail_closed(max_eq_prim, max_orig))
}

#[inline]
fn is_radius_ambiguous_at_center(
    all_unit: bool,
    sys: &KktSystem,
    center: &[f64],
    radius: f64,
    r_b: f64,
    r_cut: f64,
) -> bool {
    let p_eff = sys.p_eff;
    !radius.is_finite()
        || radius < r_cut
        || (p_eff > 0 && center.len() == p_eff && {
            let near_cap = 2.0 * r_b.max(1e-3);
            (0..sys.q_rows).any(|i| {
                let row = &sys.a_rows[i * p_eff..(i + 1) * p_eff];
                let dot = (0..p_eff).fold(0.0f64, |s, t| fmadd(row[t], center[t], s));
                let raw_sl = sys.b_rhs[i] - dot;
                let (sl, err) = if all_unit {
                    (raw_sl, sys.row_err_norm[i])
                } else {
                    let nrm = overflow_safe_l2(row);
                    if !(nrm > 0.0 && nrm.is_finite()) {
                        return true;
                    }
                    let e_raw = sys.row_err_norm[i];
                    let e_eff = if e_raw.is_finite() {
                        if nrm < 1.0 {
                            e_raw.max(e_raw / nrm)
                        } else {
                            e_raw
                        }
                    } else {
                        f64::INFINITY
                    };
                    (raw_sl / nrm, e_eff)
                };
                !sl.is_finite()
                    || !err.is_finite()
                    || sl - err < r_cut
                    || (sl < near_cap && err > 1e-4 * sl.abs().max(1.0))
            })
        })
}

struct EqBallAudit {
    r_eq_prim: f64,
    eq_comp_ub: f64,
    eq_ineq_drift: f64,
    eq_stat_drift_l2: f64,
    g_orig_ball_l2: f64,
    lam_eq_l2_ub: f64,
    lam_eq_inf_ub: f64,
    orig_back_err: f64,
}

#[allow(clippy::too_many_arguments)]
fn compute_eq_ball_audit(
    eq: &EqPrecomp,
    n_red: usize,
    p_eff: usize,
    th_ball_l2: f64,
    th_ball_inf: f64,
    gz_l2: f64,
    fz_fro: f64,
    z_col_ball_l2: f64,
    sum_act_a_orig_lam_stat: f64,
    sum_act_lam_stat: f64,
) -> EqBallAudit {
    const U: f64 = 0.5 * f64::EPSILON;
    let p_sqrt = (p_eff.max(1) as f64).sqrt();
    let th_stat_l2 = th_ball_l2.max(1.0);
    let th_stat_inf = th_ball_inf.max(1.0);
    let z_stat_red_l2 = z_col_ball_l2.max(gz_l2 + fz_fro * th_stat_l2);

    let z_const_l2_ub = eq.z0_const_l2 + eq.z_norm_op_ub * gz_l2;
    let z_slope_fro_ub = eq.z0_th_fro + eq.z_norm_op_ub * fz_fro;
    let z_eval_back = higham_gamma(p_eff + n_red + 8)
        * (eq.z0_const_l2 + eq.z0_th_fro * th_stat_l2 + eq.z_fro_ub * z_stat_red_l2);
    let z_export_back = 4.0
        * U
        * (z_const_l2_ub + (th_stat_l2 + eq.eq_center_over_scale_max) * z_slope_fro_ub * p_sqrt);
    let orig_back_err = z_eval_back + z_export_back;

    let z_orig_ball_l2 = eq.z0_const_l2
        + eq.z0_th_fro * th_stat_l2
        + eq.z_norm_op_ub * z_stat_red_l2
        + orig_back_err;

    let r_eq_prim = eq.eq_prim_c_inf
        + eq.eq_prim_th_inf * th_ball_inf
        + eq.eq_null_inf * z_col_ball_l2
        + eq.eq_a_row_l2_max * orig_back_err
        + 2.0 * U * (eq.eq_a_row_l2_max * z_orig_ball_l2);

    let g_orig_ball_l2 = eq.eq_orig_h_op_ub * z_orig_ball_l2
        + eq.eq_f_orig_c_l2
        + eq.eq_f_orig_th_col_l2_sum * th_stat_inf
        + sum_act_a_orig_lam_stat;

    let lam_eq_l2_ub = eq.eq_pinv_fro * g_orig_ball_l2 * (1.0 + 4.0 * eq.eq_qr_ls_fac);
    let lam_eq_inf_ub = lam_eq_l2_ub;
    let eq_comp_ub = lam_eq_inf_ub * r_eq_prim;

    let eq_ineq_drift = eq.eq_ineq_a_drift * z_col_ball_l2
        + eq.eq_ineq_b_drift_c
        + eq.eq_ineq_b_drift_th * th_ball_inf
        + eq.eq_orig_a_max_l2 * orig_back_err;

    let eq_stat_drift_l2 = eq.eq_stat_h_drift * z_stat_red_l2
        + eq.eq_stat_f_c_drift
        + eq.eq_stat_f_th_drift * th_stat_inf
        + eq.eq_stat_a_drift * sum_act_lam_stat
        + eq.z_norm_op_ub * eq.eq_orig_h_op_ub * orig_back_err;

    EqBallAudit {
        r_eq_prim,
        eq_comp_ub,
        eq_ineq_drift,
        eq_stat_drift_l2,
        g_orig_ball_l2,
        lam_eq_l2_ub,
        lam_eq_inf_ub,
        orig_back_err,
    }
}

fn compute_s_d_min_and_s_p_lb(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
    center: &[f64],
    r_b: f64,
) -> Option<(f64, f64)> {
    let p_eff = prob.p_eff;
    let gamma_p = ((p_eff + 3) as f64) * (0.5 * f64::EPSILON);
    let (mut lin_c_inf, mut lin_err_max) = (0.0f64, 0.0f64);
    for i in 0..prob.n_orig {
        let row = &pre.f_th_norm_orig[i * p_eff..(i + 1) * p_eff];
        let mut s = pre.f_norm_orig[i];
        let mut abs_s = s.abs();
        for t in 0..p_eff {
            let prod = row[t] * center[t];
            abs_s += prod.abs();
            s = fmadd(row[t], center[t], s);
        }
        lin_c_inf = max_fail_closed(lin_c_inf, s.abs());
        lin_err_max = max_fail_closed(lin_err_max, gamma_p * abs_s);
    }
    let s_d_c =
        1.0 + pre.raw_h_inf + pos_fail_closed(lin_c_inf - lin_err_max - pre.max_raw_f_shift_err);
    let s_d_min = (s_d_c - r_b * pre.fth_s_inf).max(1.0 + pre.raw_h_inf);
    let s_p_lb = (1.0 + pre.max_const_raw_b_abs - r_b * pre.bth_s_inf).max(1.0);
    (s_d_min.is_finite() && s_p_lb.is_finite()).then_some((s_d_min, s_p_lb))
}

/// Certified `O((n_red + k) * p_eff)` original-space equality audit for `eval_ball_metrics_5`
/// early-exit gating when `prob.raw.n_eq > 0`. Returns `Some(total_ub <= 5e-10)` only when the
/// combined reduced-space (`red_cert_max` including `cancel_ub`) + equality primal, complementarity,
/// inequality-drift, original-space stationarity projection, and active-dual sensitivity bounds
/// all clear `5e-10`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eq_ball_early_exit_ub(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    r_b: f64,
    red_cert_max: f64,
    red_ball_max: f64,
    red_dual_sens_base: f64,
    ws: &KktWorkspace,
) -> Option<f64> {
    if !red_cert_max.is_finite() || !red_ball_max.is_finite() {
        return None;
    }
    if prob.raw.n_eq == 0 {
        return (red_cert_max <= 5e-10).then_some(red_ball_max);
    }
    if prob.raw.n_eq != prob.rank_eq {
        return None;
    }
    let eq = ws.pre.eq.as_ref()?;
    if !eq.valid
        || eq.eq_qr_rcond < 1e-10
        || !eq.eq_pinv_fro.is_finite()
        || !eq.z_subspace_amp.is_finite()
        || !(eq.z_orth_err < 0.5)
    {
        return None;
    }
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
    if center.len() != p_eff
        || !r_b.is_finite()
        || r_b < 0.0
        || sys.g_z_red.len() != n_red
        || sys.f_z_red.len() != n_red * p_eff
        || sys.g_lam.len() != k
        || sys.f_lam.len() != k * p_eff
    {
        return None;
    }
    let (mut th_c_l2_sq, mut th_ball_inf) = (0.0f64, 0.0f64);
    for &ct in center {
        if !ct.is_finite() {
            return None;
        }
        th_c_l2_sq = fmadd(ct, ct, th_c_l2_sq);
        th_ball_inf = max_fail_closed(th_ball_inf, ct.abs() + r_b);
    }
    let th_c_l2 = th_c_l2_sq.sqrt();
    let th_ball_l2 = th_c_l2 + r_b;
    let th_stat_l2 = th_ball_l2.max(1.0);
    let (s_d_min, s_p_lb) = compute_s_d_min_and_s_p_lb(prob, &ws.pre, center, r_b)?;

    let gz_l2 = overflow_safe_l2(&sys.g_z_red);
    let fz_fro = overflow_safe_l2(&sys.f_z_red);
    let z_col_ball_l2 = gz_l2 + fz_fro * th_ball_l2;
    let (mut sum_act_a_orig_lam_stat, mut sum_act_lam_stat, mut max_act_lam_ball) =
        (0.0f64, 0.0f64, 0.0f64);
    stack_or_heap_f64!(dual_slack_lo, k, 32);
    let gamma_p = ((p_eff + 3) as f64) * (0.5 * f64::EPSILON);
    let rt_base = geom_rt_base_l2(p_eff, th_c_l2);
    for (r, &idx) in sys.active_ineq.iter().enumerate() {
        let gl = sys.g_lam[r];
        let fl_row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        let mut lam_c = gl;
        let mut abs_lam = gl.abs();
        for t in 0..p_eff {
            let fl = fl_row[t];
            abs_lam += (fl * center[t]).abs();
            lam_c = fmadd(fl, center[t], lam_c);
        }
        let lam_s = overflow_safe_l2(fl_row) * (1.0 + 4.0 * (0.5 * f64::EPSILON));
        let lam_c_err = gamma_p * abs_lam + lam_s * rt_base;
        let d_lo = lam_c - lam_c_err - r_b * lam_s;
        if !gl.is_finite() || !lam_c.is_finite() || !lam_s.is_finite() || !d_lo.is_finite() {
            return None;
        }
        dual_slack_lo[r] = d_lo;
        let lam_stat_r = (lam_c.abs() + lam_c_err + r_b * lam_s).max(gl.abs() + lam_s * th_stat_l2);
        max_act_lam_ball = max_fail_closed(max_act_lam_ball, lam_stat_r);
        sum_act_lam_stat += lam_stat_r;
        sum_act_a_orig_lam_stat += eq.eq_orig_a_row_l2[idx] * lam_stat_r;
    }
    let audit = compute_eq_ball_audit(
        eq,
        n_red,
        p_eff,
        th_ball_l2,
        th_ball_inf,
        gz_l2,
        fz_fro,
        z_col_ball_l2,
        sum_act_a_orig_lam_stat,
        sum_act_lam_stat,
    );
    let eq_dual_stat_l2 = audit.eq_stat_drift_l2 + eq.eq_null_fro_ub * audit.lam_eq_l2_ub;
    let mut eq_dual_viol = 0.0f64;
    if k > 0 {
        if !eq_dual_stat_l2.is_finite()
            || eq_dual_stat_l2 < 0.0
            || !red_dual_sens_base.is_finite()
            || red_dual_sens_base < 0.0
        {
            return None;
        }
        let eq_sens_base = if eq_dual_stat_l2 > 0.0 {
            if !sys.tier1_inv_r_fro.is_finite()
                || sys.tier1_inv_r_fro < 0.0
                || !ws.pre.inv_lh_fro.is_finite()
                || ws.pre.inv_lh_fro < 0.0
                || ws.pre.a_u_norms.len() != prob.m_ineq
            {
                return None;
            }
            1.1 * sys.tier1_inv_r_fro * ws.pre.inv_lh_fro * eq_dual_stat_l2
        } else {
            0.0
        };
        let total_sens = red_dual_sens_base + eq_sens_base;
        if !total_sens.is_finite() || total_sens < 0.0 {
            return None;
        }
        if total_sens > 0.0 && ws.pre.a_u_norms.len() != prob.m_ineq {
            return None;
        }
        for (r, &idx) in sys.active_ineq.iter().enumerate() {
            let shift_r = if total_sens > 0.0 {
                let au_nrm = ws.pre.a_u_norms[idx];
                if !(au_nrm > 0.0 && au_nrm.is_finite()) {
                    return None;
                }
                total_sens / au_nrm
            } else {
                0.0
            };
            if !shift_r.is_finite() {
                return None;
            }
            eq_dual_viol =
                max_fail_closed(eq_dual_viol, pos_fail_closed(-(dual_slack_lo[r] - shift_r)));
        }
    }
    let eq_stat_extra = eq.z_subspace_amp
        * (audit.eq_stat_drift_l2 + eq.z_leak_beta * audit.g_orig_ball_l2)
        + eq.eq_qr_ls_fac * audit.g_orig_ball_l2
        + f64::EPSILON * (eq.eq_a_fro_ub * audit.lam_eq_inf_ub + audit.g_orig_ball_l2);
    let stat_comb =
        eq.z_subspace_amp * (n_red as f64).sqrt() * red_cert_max + eq_stat_extra / s_d_min;
    let prim_comb = max_fail_closed(
        red_cert_max + audit.eq_ineq_drift / s_p_lb,
        audit.r_eq_prim / s_p_lb,
    );
    let comp_comb = max_fail_closed(
        red_cert_max + (max_act_lam_ball * audit.eq_ineq_drift) / (s_d_min * s_p_lb),
        audit.eq_comp_ub / (s_d_min * s_p_lb),
    );
    let dual_comb = max_fail_closed(red_cert_max, eq_dual_viol / s_d_min);
    let total_ub = max_fail_closed(
        max_fail_closed(stat_comb, prim_comb),
        max_fail_closed(comp_comb, dual_comb),
    );
    (total_ub.is_finite() && total_ub <= 5e-10).then_some(total_ub)
}

/// Analytical Higham backward/forward-error ball KKT upper bound for well-conditioned Tier-1
/// critical regions (`n_eq == 0` or full-row-rank `raw.n_eq == rank_eq`), in
/// `O((n_red + k) * p_eff + k * n_red)` with zero `O(m)` scan.
///
/// Returns `Some(fast_ub)` only when `fast_ub <= 5e-10` rigorously upper-bounds all five scaled
/// Chebyshev-ball KKT residuals (`eval_ball_metrics_5_eft` and original-coordinate `verify_kkt_orig_ws`,
/// including equality primal, equality complementarity, and original-space stationarity projection
/// when `raw.n_eq > 0`) across `B(center, max(radius, r_lower_64))` AND `s_min >= r_b` proves
/// unconditional ball containment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_certified_tier1_export_bound(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    center: &[f64],
    radius: f64,
    r_lower_64: f64,
    r_cut: f64,
    known_slack_err: Option<(f64, f64)>,
    ws: &mut KktWorkspace,
) -> Option<f64> {
    const U64_HALF_EPS: f64 = 0.5 * f64::EPSILON;
    const FAST_CERT_CAP: f64 = 5e-10;
    let (n_red, p_eff, k) = (prob.n_red, prob.p_eff, sys.active_ineq.len());
    let has_eq = prob.raw.n_eq > 0;
    if (has_eq && prob.raw.n_eq != prob.rank_eq)
        || n_red == 0
        || prob.l_h.is_none()
        || sys.used_qr_protection
        || sys.used_eft_ir
        || sys.used_nullspace
        || sys.is_degen_dual
        || !sys.tier1_gram_amp.is_finite()
    {
        return None;
    }
    if has_eq {
        let eq = ws.pre.eq.as_ref()?;
        if !eq.valid
            || eq.eq_qr_rcond < 1e-10
            || !eq.eq_pinv_fro.is_finite()
            || !eq.r_eq_inv_op_ub.is_finite()
            || !eq.z_subspace_amp.is_finite()
            || !(eq.z_orth_err < 0.5)
        {
            return None;
        }
    }
    if !radius.is_finite()
        || radius < r_cut
        || k > n_red
        || center.len() != p_eff
        || sys.g_z_red.len() != n_red
        || sys.f_z_red.len() != n_red * p_eff
        || sys.g_lam.len() != k
        || sys.f_lam.len() != k * p_eff
    {
        return None;
    }

    if r_lower_64.is_nan() || (ws.strict_radius_cut && r_lower_64 < r_cut) {
        return None;
    }
    let r_b = radius.max(r_lower_64).max(0.0);
    if !r_b.is_finite() {
        return None;
    }

    let all_unit = sys_rows_are_unit(prob);
    let (s_min, max_err) =
        known_slack_err.unwrap_or_else(|| min_slack_and_max_err_on_sys(all_unit, sys, center));
    if !s_min.is_finite() || !max_err.is_finite() || s_min < r_b {
        return None;
    }
    let clean_err = all_unit && s_min - max_err >= r_cut && max_err <= 1e-4;
    if !clean_err && is_radius_ambiguous_at_center(all_unit, sys, center, radius, r_b, r_cut) {
        return None;
    }

    let mut th_c_l2_sq = 0.0f64;
    let mut th_c_l1 = 0.0f64;
    let mut th_ball_inf = 0.0f64;
    for &ct in center {
        if !ct.is_finite() {
            return None;
        }
        th_c_l2_sq = fmadd(ct, ct, th_c_l2_sq);
        let ac = ct.abs();
        th_c_l1 += ac;
        th_ball_inf = max_fail_closed(th_ball_inf, ac + r_b);
    }
    let th_c_l2 = th_c_l2_sq.sqrt();
    let th_ball_l2 = th_c_l2 + r_b;
    let p_sqrt = (p_eff as f64).sqrt();
    if th_ball_l2 > 1.05 * p_sqrt.max(1.0) {
        return None;
    }

    let pre = &*ws.pre;
    let eq_pre = if has_eq { pre.eq.as_ref() } else { None };
    let gamma_p = ((p_eff + 3) as f64) * U64_HALF_EPS;
    let (s_d_min, s_p_lb) = if sys.is_mgs_qr() {
        compute_s_d_min_and_s_p_lb(prob, pre, center, r_b)?
    } else {
        let s_d_floor = 1.0 + pre.raw_h_inf;
        let s_p_raw = 1.0 + pre.max_const_raw_b_abs - r_b * pre.bth_s_inf;
        let s_p = s_p_raw.max(1.0);
        if !(s_d_floor.is_finite()
            && s_d_floor > 0.0
            && !s_p_raw.is_nan()
            && s_p.is_finite()
            && s_p > 0.0)
        {
            return None;
        }
        (s_d_floor, s_p)
    };

    let diag_h = pre.h_diag_safe;
    let we = &pre.whiten_err;
    let want_dense_whiten = !diag_h && we.valid;
    let lh_slice = prob.l_h.as_deref();
    ws.tier1.z_col.resize(n_red, 0.0);
    let th_stat_l2 = th_ball_l2.max(1.0);
    let mut zc_l2_sq = 0.0f64;
    let mut gz_l2_sq = 0.0f64;
    let mut fz_fro_sq = 0.0f64;
    let mut z_eval_err_sq = 0.0f64;
    let mut u_diag_l2_sq = 0.0f64;
    for j in 0..n_red {
        let gj = sys.g_z_red[j];
        let fz_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
        let mut zj = gj;
        let mut abs_z = gj.abs();
        let mut row_n2 = 0.0f64;
        for t in 0..p_eff {
            let fv = fz_row[t];
            abs_z += (fv * center[t]).abs();
            zj = fmadd(fv, center[t], zj);
            row_n2 = fmadd(fv, fv, row_n2);
        }
        if !zj.is_finite() || !row_n2.is_finite() {
            return None;
        }
        ws.tier1.z_col[j] = zj;
        zc_l2_sq = fmadd(zj, zj, zc_l2_sq);
        gz_l2_sq = fmadd(gj, gj, gz_l2_sq);
        fz_fro_sq += row_n2;
        let ze = gamma_p * abs_z;
        z_eval_err_sq = fmadd(ze, ze, z_eval_err_sq);
        if diag_h {
            if let Some(lh) = lh_slice {
                let row_n = row_n2.sqrt();
                let z_row_ub = (zj.abs() + r_b * row_n + ze).max(gj.abs() + row_n * th_ball_l2);
                let uj = lh[j * n_red + j] * z_row_ub;
                u_diag_l2_sq = fmadd(uj, uj, u_diag_l2_sq);
            }
        }
    }
    let zc_l2 = zc_l2_sq.sqrt();
    let gz_l2 = gz_l2_sq.sqrt();
    let fz_fro = fz_fro_sq.sqrt();
    let z_eval_err_l2 = z_eval_err_sq.sqrt();
    let u_diag_l2 = u_diag_l2_sq.sqrt();
    let gamma_chol = higham_gamma(n_red + 2);
    let gamma_tri = higham_gamma(n_red + 1);
    let gamma_lh_op = higham_gamma(n_red + 4);
    let lh_fro_ub = pre.l_h_fro * (1.0 + gamma_lh_op);
    let lh_op_sq = pre.h_red_inf + gamma_chol * lh_fro_ub * lh_fro_ub;
    let lh_op_ub = if lh_op_sq.is_finite() && lh_op_sq >= 0.0 {
        (lh_op_sq.sqrt() * (1.0 + gamma_lh_op)).min(lh_fro_ub)
    } else {
        lh_fro_ub
    };
    let lh_eff = (lh_op_ub + gamma_tri * lh_fro_ub).min(lh_fro_ub * (1.0 + gamma_tri));
    let lt_abs_z_stat_l2 = if want_dense_whiten {
        // Sound O(1) upper bound `|| |L_H^T| z_stat ||_2 <= ||L_H||_F * (||g_z||_2 + ||F_z||_F * th_stat_l2)`.
        // Only spend the exact O(n^2/2) triangular matvec when the O(1) bound is not already << FAST_CERT_CAP.
        let z_stat_l2_ub =
            (gz_l2 + fz_fro * th_stat_l2) * (1.0 + higham_gamma(n_red.saturating_mul(p_eff) + 6));
        let lt_cheap = lh_fro_ub * z_stat_l2_ub;
        let sens_mult = if k > 0 && sys.tier1_inv_r_fro.is_finite() {
            sys.tier1_inv_r_fro.max(1.0)
        } else {
            1.0
        };
        let cheap_ok = lt_cheap.is_finite()
            && higham_gamma(n_red + 2) * lt_cheap * (lh_op_ub.max(pre.max_a_u_norm).max(sens_mult))
                <= 1e-11 * s_d_min.min(s_p_lb)
            && we.eps_h * lt_cheap * lh_op_ub.max(sens_mult) <= 1e-11 * s_d_min
            && we.eps_au_max * pre.max_a_u_norm * lt_cheap <= 1e-11 * s_p_lb;
        if cheap_ok {
            lt_cheap
        } else if let Some(lh) = lh_slice {
            if lh.len() == n_red * n_red {
                stack_or_heap_f64!(z_stat_buf, n_red, 64);
                for j in 0..n_red {
                    let fz_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
                    let mut rn2 = 0.0f64;
                    for &fv in fz_row {
                        rn2 = fmadd(fv, fv, rn2);
                    }
                    z_stat_buf[j] = sys.g_z_red[j].abs() + rn2.sqrt() * th_stat_l2;
                }
                stack_or_heap_f64!(lt_z, n_red, 64);
                for i in 0..n_red {
                    let mut s = 0.0f64;
                    for j in i..n_red {
                        s = fmadd(lh[j * n_red + i].abs(), z_stat_buf[j], s);
                    }
                    lt_z[i] = s;
                }
                let exact = crate::kkt::overflow_safe_l2(lt_z)
                    * (1.0 + higham_gamma(2 * n_red + p_eff + 8));
                if lt_cheap.is_finite() {
                    exact.min(lt_cheap)
                } else {
                    exact
                }
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let use_dense_whiten = want_dense_whiten && lt_abs_z_stat_l2.is_finite();
    let z_ball_l2 = zc_l2 + r_b * fz_fro + z_eval_err_l2;
    let u_ball_l2 = lh_eff * z_ball_l2 + pre.u_shift_c_norm + pre.u_shift_th_fro * th_ball_l2;
    let gu_l2_ub = lh_eff * gz_l2 + pre.u_shift_c_norm;
    let fu_fro_ub = if sys.f_u_fro.is_finite() {
        sys.f_u_fro
    } else {
        lh_eff * fz_fro + pre.u_shift_th_fro
    };

    let n_sqrt = (n_red as f64).sqrt();
    let gamma_n = ((2 * n_red + 6) as f64) * U64_HALF_EPS;
    let gamma_np = ((n_red + p_eff + 8) as f64) * U64_HALF_EPS;
    let z_col_ball_l2 = z_ball_l2.max(gz_l2 + fz_fro * th_ball_l2);

    // Active rows exact O(k * (n_red + p_eff)) primal, dual, and complementarity bounds:
    stack_or_heap_f64!(rst, p_eff, 32);
    let mut max_col_prim = 0.0f64;
    let mut max_ball_prim = 0.0f64;
    let mut max_ball_dual = 0.0f64;
    let mut max_ball_comp = 0.0f64;
    let mut sum_ball_comp = 0.0f64;
    stack_or_heap_f64!(dual_slack_lo, k, 32);
    let mut sum_act_a_lam = 0.0f64;
    let mut sum_act_a_gl = 0.0f64;
    let mut sum_act_au_lam = 0.0f64;
    let mut sum_act_au_gl = 0.0f64;
    let mut sum_act_au_fl = 0.0f64;
    let mut sum_act_a_fl = 0.0f64;
    let mut sum_act_au_stat = 0.0f64;
    let mut sum_act_eps_au_stat = 0.0f64;
    let mut sum_act_lam_stat = 0.0f64;
    let mut sum_act_a_orig_lam_stat = 0.0f64;
    let mut max_act_lam_ball = 0.0f64;
    let mut max_act_a_norm = 0.0f64;

    for (r, &idx) in sys.active_ineq.iter().enumerate() {
        max_act_a_norm = max_fail_closed(max_act_a_norm, pre.a_ineq_norms[idx]);
        let a_row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let bth_row = &prob.b_th_ineq[idx * p_eff..(idx + 1) * p_eff];
        let b_in = prob.b_ineq[idx];

        let mut rp0 = -b_in;
        let mut abs_rp0 = b_in.abs();
        let mut abs_azc = b_in.abs();
        for t in 0..p_eff {
            rst[t] = -bth_row[t];
        }
        for j in 0..n_red {
            let aij = a_row[j];
            if aij == 0.0 {
                continue;
            }
            let gj = sys.g_z_red[j];
            abs_rp0 += (aij * gj).abs();
            abs_azc += (aij * ws.tier1.z_col[j]).abs();
            rp0 = fmadd(aij, gj, rp0);
            let fz_row = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
            for (dst, &fv) in rst.iter_mut().zip(fz_row.iter()) {
                *dst = fmadd(aij, fv, *dst);
            }
        }
        let rp0_err = gamma_n * abs_rp0 + pre.max_raw_b_shift_err;
        if !rp0.is_finite() || !rp0_err.is_finite() {
            return None;
        }
        max_col_prim = max_fail_closed(max_col_prim, rp0.abs() + rp0_err);

        let col_slope_err = gamma_n * (pre.a_ineq_norms[idx] * fz_fro + pre.b_th_ineq_norms[idx])
            + pre.max_raw_b_th_scale_err;
        let mut rp_c = rp0;
        let mut rp_s2 = 0.0f64;
        for t in 0..p_eff {
            let vt = rst[t];
            let vt_ub = vt.abs() + col_slope_err;
            max_col_prim = max_fail_closed(max_col_prim, vt_ub);
            abs_azc += (bth_row[t] * center[t]).abs();
            rp_c = fmadd(vt, center[t], rp_c);
            rp_s2 = fmadd(vt_ub, vt_ub, rp_s2);
        }
        let rp_c_err =
            gamma_np * (abs_azc + abs_rp0) + col_slope_err * th_c_l1 + pre.max_raw_b_shift_err;
        if !rp_c.is_finite() || !rp_c_err.is_finite() || !rp_s2.is_finite() {
            return None;
        }
        let prim_abs_r = rp_c.abs() + rp_c_err + r_b * rp_s2.sqrt();
        max_ball_prim = max_fail_closed(max_ball_prim, prim_abs_r);

        let gl = sys.g_lam[r];
        let fl_row = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
        let mut lam_c = gl;
        let mut abs_lam = gl.abs();
        let mut lam_s2 = 0.0f64;
        for t in 0..p_eff {
            let fl = fl_row[t];
            abs_lam += (fl * center[t]).abs();
            lam_c = fmadd(fl, center[t], lam_c);
            lam_s2 = fmadd(fl, fl, lam_s2);
        }
        let lam_s = lam_s2.sqrt() * (1.0 + 4.0 * U64_HALF_EPS);
        let rt_base = geom_rt_base_l2(p_eff, th_c_l2);
        let lam_c_err = gamma_p * abs_lam + lam_s * rt_base;
        let d_lo = lam_c - lam_c_err - r_b * lam_s;
        if !gl.is_finite()
            || !lam_c.is_finite()
            || !abs_lam.is_finite()
            || !lam_s.is_finite()
            || !d_lo.is_finite()
        {
            return None;
        }
        dual_slack_lo[r] = d_lo;
        max_ball_dual = max_fail_closed(max_ball_dual, pos_fail_closed(-d_lo));
        let lam_ball_abs = lam_c.abs() + lam_c_err + r_b * lam_s;
        max_act_lam_ball = max_fail_closed(max_act_lam_ball, lam_ball_abs);
        let comp_r = lam_ball_abs * prim_abs_r;
        max_ball_comp = max_fail_closed(max_ball_comp, comp_r);
        sum_ball_comp += comp_r;

        let gl_abs = gl.abs();
        let au_nrm = pre.a_u_norms[idx];
        if (diag_h || use_dense_whiten) && !(1e-250..=1e250).contains(&au_nrm) {
            return None;
        }
        let lam_stat_r = lam_ball_abs.max(gl_abs + lam_s * th_stat_l2);
        sum_act_lam_stat += lam_stat_r;
        if let Some(eq) = eq_pre {
            sum_act_a_orig_lam_stat += eq.eq_orig_a_row_l2[idx] * lam_stat_r;
        }
        sum_act_a_lam += pre.a_ineq_norms[idx] * lam_ball_abs;
        sum_act_a_gl += pre.a_ineq_norms[idx] * gl_abs;
        sum_act_a_fl += pre.a_ineq_norms[idx] * lam_s;
        sum_act_au_lam += au_nrm * lam_ball_abs;
        sum_act_au_gl += au_nrm * gl_abs;
        sum_act_au_fl += au_nrm * lam_s;
        sum_act_au_stat += au_nrm * lam_stat_r;
        if use_dense_whiten {
            sum_act_eps_au_stat += we.eps_au_row[idx] * au_nrm * lam_stat_r;
        }
    }

    let g_u_tight = 1.0 + higham_gamma(n_red + k + 8);
    let (u_ball_l2_t, gu_l2_t, fu_fro_t) = if !sys.is_mgs_qr() {
        if k == 0 {
            (0.0, 0.0, 0.0)
        } else {
            (
                (g_u_tight * sum_act_au_lam).min(u_ball_l2),
                (g_u_tight * sum_act_au_gl).min(gu_l2_ub),
                fu_fro_ub.min(g_u_tight * sum_act_au_fl),
            )
        }
    } else {
        (u_ball_l2, gu_l2_ub, fu_fro_ub)
    };
    let u_shift_stat_l2 = pre.u_shift_c_norm + pre.u_shift_th_fro * th_stat_l2;
    let u_stat_l2_t = u_ball_l2_t.max(gu_l2_t + fu_fro_t * th_stat_l2);
    let tri_back_u = higham_gamma(n_red + 2) * lt_abs_z_stat_l2
        + 2.0 * U64_HALF_EPS * (u_stat_l2_t + u_shift_stat_l2);
    let lt_z_stat_ub = lt_abs_z_stat_l2.min(u_stat_l2_t + u_shift_stat_l2 + tri_back_u);

    // Inactive inequality O(1) analytical upper bound across all 0..m_ineq on B(center, r_b).
    // - Diagonal H: `sqrt(h_j)` cancels identically between `a_u` and `z`.
    // - Dense H with valid `WhitenErrorPrecomp`: uses exact measured `eps_au_max`, `w_form_err`,
    //   and `L_H^T z = u + u_shift` back-solve error `tri_back_u` (eliminating `cond(L_H)` blowup).
    let (whiten_z_err, whiten_rhs_err, unit_row_err) = if diag_h {
        let z_shift_ball_l2 = pre.z_shift_c_norm + pre.z_shift_th_fro * th_ball_l2;
        let gamma_dz = ((2 * n_red + 8) as f64) * U64_HALF_EPS;
        let gamma_dnp = ((2 * n_red + p_eff + 12) as f64) * U64_HALF_EPS;
        let subnorm_pad = (n_red as f64) * 1e-240;
        let wz = gamma_dz * pre.max_a_ineq_norm * z_col_ball_l2 + subnorm_pad;
        let wr = gamma_dnp
            * (pre.max_a_ineq_norm * z_shift_ball_l2
                + pre.max_b_ineq_abs
                + pre.max_b_th_ineq_norm * th_ball_l2)
            + pre.max_raw_b_shift_err
            + subnorm_pad;
        let ur = gamma_dnp
            * (pre.max_a_ineq_norm
                * (z_col_ball_l2 + z_shift_ball_l2 + (fz_fro + pre.z_shift_th_fro) * th_ball_l2)
                + pre.max_w_th_raw_norm * th_ball_l2
                + pre.max_w_const_abs)
            + subnorm_pad;
        (wz, wr, ur)
    } else if use_dense_whiten {
        let g_unit = higham_gamma(n_red + p_eff + 10);
        let wz = pre.max_a_u_norm * (tri_back_u + we.eps_au_max * lt_z_stat_ub);
        let wr = we.max_w_const_form_err
            + we.max_w_th_form_err_l2 * th_ball_l2
            + pre.max_raw_b_shift_err;
        let ur = g_unit
            * (pre.max_a_u_norm * (u_ball_l2_t.max(gu_l2_t) + fu_fro_t * th_ball_l2)
                + pre.max_w_th_raw_norm * th_ball_l2
                + pre.max_w_const_abs);
        (wz, wr, ur)
    } else {
        let g_tri_dot = higham_gamma(n_red + 2);
        let g_rhs = higham_gamma(n_red + p_eff + 4);
        let g_unit = higham_gamma(n_red + p_eff + 6);
        let wz = g_tri_dot
            * (2.0 * pre.max_a_u_norm * pre.l_h_fro + pre.max_a_ineq_norm)
            * z_col_ball_l2;
        let wr = g_rhs
            * (pre.max_a_u_norm * (pre.u_shift_c_norm + pre.u_shift_th_fro * th_ball_l2)
                + pre.max_b_ineq_abs
                + pre.max_b_th_ineq_norm * th_ball_l2)
            + pre.max_raw_b_shift_err;
        let ur = g_unit
            * (pre.max_a_u_norm * (u_ball_l2.max(gu_l2_ub) + fu_fro_ub * th_ball_l2)
                + pre.max_w_th_raw_norm * th_ball_l2
                + pre.max_w_const_abs);
        (wz, wr, ur)
    };
    let eq_audit = eq_pre.map(|eq| {
        compute_eq_ball_audit(
            eq,
            n_red,
            p_eff,
            th_ball_l2,
            th_ball_inf,
            gz_l2,
            fz_fro,
            z_col_ball_l2,
            sum_act_a_orig_lam_stat,
            sum_act_lam_stat,
        )
    });
    if let Some(ref audit) = eq_audit {
        if !audit.r_eq_prim.is_finite()
            || !audit.eq_comp_ub.is_finite()
            || !audit.eq_ineq_drift.is_finite()
            || !audit.eq_stat_drift_l2.is_finite()
            || !audit.g_orig_ball_l2.is_finite()
            || !audit.lam_eq_l2_ub.is_finite()
        {
            return None;
        }
        if k > 0 {
            max_ball_prim = max_fail_closed(max_ball_prim, max_ball_prim + audit.eq_ineq_drift);
            max_ball_comp = max_fail_closed(
                max_ball_comp,
                max_ball_comp + max_act_lam_ball * audit.eq_ineq_drift,
            );
        }
    }

    let ineq_ub = if prob.m_ineq > k {
        let eq_in_drift = eq_audit.as_ref().map_or(0.0, |a| a.eq_ineq_drift);
        (whiten_z_err + whiten_rhs_err + unit_row_err + eq_in_drift) / s_p_lb
    } else {
        0.0
    };
    if !ineq_ub.is_finite() || ineq_ub > FAST_CERT_CAP {
        return None;
    }

    // Stationarity upper bound across ball and affine columns:
    // - For MGS-QR regions, evaluate the exact original-coordinate stationarity residual over
    //   `B(center, r_b)` with rigorous Higham rounding bounds (capturing any discrepancy between
    //   `u_hat = -Q^T z` and `-A_u^T lam_tilde_hat`).
    // - For Cholesky regions, `u_hat = -A_u^T lam_tilde_hat` holds identically up to `O(u)`
    //   accumulation rounding, so the `O(1)` Higham backward-error bound is unconditionally sound.
    let act_a_stat = sum_act_a_lam.max(sum_act_a_gl).max(sum_act_a_fl);
    let (stat_raw_ub, col_stat_ub, inv_lh_r_stat_l2) = if sys.is_mgs_qr() {
        stack_or_heap_f64!(abs_rst, p_eff, 32);
        stack_or_heap_f64!(abs_at_f, p_eff, 32);
        let h_diag = pre.h_red_is_diag;
        stack_or_heap_f64!(r_stat_ub, if k > 0 && !h_diag { n_red } else { 0 }, 64);
        let n_terms = (if h_diag { 1 } else { n_red }) + k + 1;
        let gamma_s = ((2 * n_terms + 6) as f64) * U64_HALF_EPS;
        let mut max_mgs_stat_ball = 0.0f64;
        let mut max_mgs_col_stat = 0.0f64;
        let mut diag_inv_lh_sq = 0.0f64;
        let mut diag_inv_lh_ok = h_diag && pre.inv_lh_diag.len() == n_red;
        for i in 0..n_red {
            let mut r0 = prob.f_red[i];
            let mut abs_r0 = r0.abs();
            let fth_row = &prob.f_th_red[i * p_eff..(i + 1) * p_eff];
            for t in 0..p_eff {
                let fv = fth_row[t];
                rst[t] = fv;
                abs_rst[t] = fv.abs();
                abs_at_f[t] = 0.0;
            }
            if h_diag {
                let hii = prob.h_red[i * n_red + i];
                if hii != 0.0 {
                    let gi = sys.g_z_red[i];
                    let hii_abs = hii.abs();
                    r0 = fmadd(hii, gi, r0);
                    abs_r0 = fmadd(hii_abs, gi.abs(), abs_r0);
                    let fz_i = &sys.f_z_red[i * p_eff..(i + 1) * p_eff];
                    for t in 0..p_eff {
                        let v = fz_i[t];
                        rst[t] = fmadd(hii, v, rst[t]);
                        abs_rst[t] = fmadd(hii_abs, v.abs(), abs_rst[t]);
                    }
                }
            } else {
                let h_row = &prob.h_red[i * n_red..(i + 1) * n_red];
                for j in 0..n_red {
                    let hij = h_row[j];
                    if hij == 0.0 {
                        continue;
                    }
                    let gj = sys.g_z_red[j];
                    let hij_abs = hij.abs();
                    r0 = fmadd(hij, gj, r0);
                    abs_r0 = fmadd(hij_abs, gj.abs(), abs_r0);
                    let fz_j = &sys.f_z_red[j * p_eff..(j + 1) * p_eff];
                    for t in 0..p_eff {
                        let v = fz_j[t];
                        rst[t] = fmadd(hij, v, rst[t]);
                        abs_rst[t] = fmadd(hij_abs, v.abs(), abs_rst[t]);
                    }
                }
            }
            for (r, &idx) in sys.active_ineq.iter().enumerate() {
                let a_ri = prob.a_ineq[idx * n_red + i];
                if a_ri == 0.0 {
                    continue;
                }
                let a_ri_abs = a_ri.abs();
                let gl = sys.g_lam[r];
                r0 = fmadd(a_ri, gl, r0);
                abs_r0 = fmadd(a_ri_abs, gl.abs(), abs_r0);
                let fl_r = &sys.f_lam[r * p_eff..(r + 1) * p_eff];
                for t in 0..p_eff {
                    let v = fl_r[t];
                    rst[t] = fmadd(a_ri, v, rst[t]);
                    abs_at_f[t] = fmadd(a_ri_abs, v.abs(), abs_at_f[t]);
                }
            }
            let e0 = gamma_s * abs_r0 + pre.max_raw_f_shift_err;
            let mut rc = r0;
            let mut abs_rc = r0.abs();
            let mut e_c_sum = e0;
            let mut slope_sq = 0.0f64;
            for t in 0..p_eff {
                let vt = rst[t];
                let et = gamma_s * (abs_rst[t] + abs_at_f[t]) + pre.max_raw_f_th_scale_err;
                let vt_ub = vt.abs() + et;
                max_mgs_col_stat =
                    max_fail_closed(max_mgs_col_stat, vt_ub / (s_d_min + abs_at_f[t]));
                let ct = center[t];
                abs_rc = fmadd(vt.abs(), ct.abs(), abs_rc);
                rc = fmadd(vt, ct, rc);
                e_c_sum = fmadd(et, ct.abs(), e_c_sum);
                slope_sq = fmadd(vt_ub, vt_ub, slope_sq);
            }
            let slope_ub = slope_sq.sqrt() * (1.0 + ((p_eff + 4) as f64) * U64_HALF_EPS);
            let stat_ball_i = rc.abs() + gamma_p * abs_rc + e_c_sum + r_b * slope_ub;
            max_mgs_stat_ball = max_fail_closed(max_mgs_stat_ball, stat_ball_i);
            if k > 0 {
                if h_diag {
                    if diag_inv_lh_ok {
                        let id = pre.inv_lh_diag[i];
                        if stat_ball_i.is_finite() && id.is_finite() && id > 0.0 {
                            let w = stat_ball_i * id;
                            diag_inv_lh_sq = fmadd(w, w, diag_inv_lh_sq);
                        } else {
                            diag_inv_lh_ok = false;
                        }
                    }
                } else {
                    r_stat_ub[i] = stat_ball_i;
                }
            }
        }
        let inv_lh_l2 = if k > 0 {
            if h_diag {
                if diag_inv_lh_ok && diag_inv_lh_sq.is_finite() {
                    diag_inv_lh_sq.sqrt()
                } else {
                    f64::INFINITY
                }
            } else {
                bound_inv_lh_l2_raw(
                    prob,
                    false,
                    &pre.inv_lh_diag,
                    pre.inv_lh_fro,
                    &pre.inv_lh_lower,
                    pre.whiten_err.inv_lh_rho,
                    r_stat_ub,
                )
            }
        } else {
            0.0
        };
        (max_mgs_stat_ball, max_mgs_col_stat, inv_lh_l2)
    } else if diag_h {
        let z_stat_diag = z_col_ball_l2.max(gz_l2).max(fz_fro);
        let act_a_stat_diag = act_a_stat.max(sum_act_a_gl + sum_act_a_fl * th_ball_l2);
        let chol_h_err = 4.0 * U64_HALF_EPS * pre.h_red_inf * z_stat_diag;
        let solve_z_err = 4.0 * U64_HALF_EPS * pre.h_red_inf * z_stat_diag;
        let shift_f_err = 6.0
            * U64_HALF_EPS
            * (pre.f_red_norm + pre.f_th_red_fro * th_ball_l2).max(pre.f_th_red_fro)
            + pre.max_raw_f_shift_err;
        let dual_u_err = ((k + 12) as f64) * U64_HALF_EPS * act_a_stat_diag;
        let subnorm_pad = ((k + 1) as f64) * 1e-240;
        // Direct whitened-space bound `||L_H^{-1} r_stat||_2` where `sqrt(h_ii)` cancels per row.
        let u_shift_ball_l2 = pre.u_shift_c_norm + pre.u_shift_th_fro * th_ball_l2;
        let act_au_stat_diag = sum_act_au_lam.max(sum_act_au_gl + sum_act_au_fl * th_ball_l2);
        let inv_lh_l2 = 8.0 * U64_HALF_EPS * u_diag_l2
            + 6.0 * U64_HALF_EPS * u_shift_ball_l2
            + pre.u_raw_f_shift_err_l2
            + pre.u_raw_f_th_scale_err_l2 * th_stat_l2
            + ((k + 12) as f64) * U64_HALF_EPS * act_au_stat_diag
            + n_sqrt * subnorm_pad;
        (
            chol_h_err + solve_z_err + shift_f_err + dual_u_err + subnorm_pad,
            0.0,
            inv_lh_l2,
        )
    } else if use_dense_whiten {
        // Exact whitened-space stationarity identity (zero `inv_lh_fro` / `l_h_fro^2` blowup):
        // L_H^{-1} r_stat = E_H (L_H^T z) + (L_H^T z - (u + u_shift)) + (u_shift + L_H^{-1} f_raw)
        //   + (u + sum_r a_{u,unit,r} s_r lam_r)
        //   + sum_r (L_H^{-1} a_r^T / s_r - a_{u,unit,r}) s_r lam_r.
        // Note: `we.eps_u_c` and `we.eps_u_th_fro` already include raw center-shift and
        // non-power-of-2 `theta_scale` rounding errors pushed through `L_H^{-1}`.
        if !(we.eps_h < 0.05
            && (k == 0 || (k as f64).sqrt() * we.eps_au_max * sys.tier1_inv_r_fro < 0.04))
        {
            return None;
        }
        let gamma_k = higham_gamma(k + 4);
        let one_p = 1.0 + higham_gamma(n_red + 4);
        let term1 = we.eps_h * lt_z_stat_ub;
        let term2 = tri_back_u;
        let term3 = we.eps_u_c + we.eps_u_th_fro * th_stat_l2;
        let term5 = (gamma_k + 4.0 * U64_HALF_EPS) * one_p * sum_act_au_stat;
        let term6 = (1.0 + 4.0 * U64_HALF_EPS) * sum_act_eps_au_stat;
        let subnorm_pad = ((k + 1) as f64) * 1e-50;
        let u_core = term1 + term2 + term3 + term5 + term6 + subnorm_pad;
        let inv_lh_l2 = u_core;
        let stat_raw_ub = lh_op_ub * u_core + pre.max_raw_f_shift_err;
        (stat_raw_ub, 0.0, inv_lh_l2)
    } else {
        let gamma_k = higham_gamma(k + 4);
        let gamma_f = higham_gamma(p_eff + 3);
        let z_stat_l2 = z_col_ball_l2.max(gz_l2).max(fz_fro);
        let u_stat_l2 = u_ball_l2
            .max(gu_l2_ub + fu_fro_ub * th_ball_l2)
            .max(fu_fro_ub);
        let act_au_stat = sum_act_au_lam
            .max(sum_act_au_gl + sum_act_au_fl * th_ball_l2)
            .max(sum_act_au_fl);
        let u_shift_ball_l2 =
            (pre.u_shift_c_norm + pre.u_shift_th_fro * th_ball_l2).max(pre.u_shift_th_fro);
        let f_ball_l2 = (pre.f_red_norm + pre.f_th_red_fro * th_ball_l2).max(pre.f_th_red_fro);
        let chol_h_err = gamma_chol * pre.l_h_fro * pre.l_h_fro * z_stat_l2;
        let solve_z_u_err = gamma_tri * pre.l_h_fro * z_stat_l2
            + 2.0 * U64_HALF_EPS * (u_stat_l2 + u_shift_ball_l2);
        let solve_z_err = lh_op_ub * solve_z_u_err;
        let shift_raw_err = gamma_tri * pre.l_h_fro * u_shift_ball_l2 + gamma_f * f_ball_l2;
        let shift_f_err = shift_raw_err + pre.max_raw_f_shift_err;
        let dual_u_space = (gamma_k + 4.0 * U64_HALF_EPS) * act_au_stat;
        let dual_raw_space =
            gamma_tri * pre.l_h_fro * act_au_stat + 4.0 * U64_HALF_EPS * act_a_stat;
        let dual_u_err = lh_op_ub * dual_u_space + dual_raw_space;
        // Whitened-space bound `||L_H^{-1} r_stat||_2`: `L_H^{-1}` cancels `L_H` identically on
        // triangular back-solve (`solve_z_u_err`) and dual accumulation (`dual_u_space`), while
        // `pre.inv_lh_fro` (upper-bounding `||L_H^{-1}||_2`) applies only to raw-space residuals.
        let inv_lh_l2 = pre.inv_lh_fro * (chol_h_err + shift_raw_err + dual_raw_space)
            + pre.u_raw_f_shift_err_l2
            + pre.u_raw_f_th_scale_err_l2 * th_stat_l2
            + solve_z_u_err
            + dual_u_space;
        (
            chol_h_err + solve_z_err + shift_f_err + dual_u_err,
            0.0,
            inv_lh_l2,
        )
    };
    let (stat_num_ub, col_stat_eff, stat_sc_ub, inv_lh_r_stat_l2_eff, max_col_prim_eff) =
        if let (Some(eq), Some(audit)) = (eq_pre, eq_audit.as_ref()) {
            let r_stat_red_l2 = if sys.is_mgs_qr() {
                n_sqrt * stat_raw_ub
            } else {
                stat_raw_ub + n_sqrt * pre.max_raw_f_shift_err
            };
            let stat_orig_ub = eq.z_subspace_amp
                * (r_stat_red_l2 + audit.eq_stat_drift_l2 + eq.z_leak_beta * audit.g_orig_ball_l2)
                + eq.eq_qr_ls_fac * audit.g_orig_ball_l2
                + 2.0
                    * U64_HALF_EPS
                    * (eq.eq_a_fro_ub * audit.lam_eq_inf_ub + audit.g_orig_ball_l2);
            let col_stat_eff = if sys.is_mgs_qr() {
                eq.z_subspace_amp * n_sqrt * col_stat_ub
                    + (eq.z_subspace_amp
                        * (audit.eq_stat_drift_l2 + eq.z_leak_beta * audit.g_orig_ball_l2)
                        + eq.eq_qr_ls_fac * audit.g_orig_ball_l2)
                        / s_d_min
            } else {
                col_stat_ub
            };
            let inv_lh_eff = inv_lh_r_stat_l2
                + pre.inv_lh_fro
                    * (audit.eq_stat_drift_l2 + eq.eq_null_fro_ub * audit.lam_eq_l2_ub);
            let col_prim_eff = max_col_prim
                + eq.eq_ineq_a_drift * (gz_l2 + fz_fro)
                + eq.eq_ineq_b_drift_c
                + eq.eq_ineq_b_drift_th
                + eq.eq_orig_a_max_l2 * audit.orig_back_err;
            (
                stat_orig_ub,
                col_stat_eff,
                max_fail_closed(stat_orig_ub / s_d_min, col_stat_eff),
                inv_lh_eff,
                col_prim_eff,
            )
        } else {
            (
                stat_raw_ub,
                col_stat_ub,
                max_fail_closed(stat_raw_ub / s_d_min, col_stat_ub),
                inv_lh_r_stat_l2,
                max_col_prim,
            )
        };

    if k > 0 {
        if !sys.tier1_inv_r_fro.is_finite() || !inv_lh_r_stat_l2_eff.is_finite() {
            return None;
        }
        let base_sens = 1.1 * sys.tier1_inv_r_fro * inv_lh_r_stat_l2_eff;
        for (r, &idx) in sys.active_ineq.iter().enumerate() {
            let au_nrm = pre.a_u_norms[idx];
            if !(au_nrm > 0.0 && au_nrm.is_finite()) {
                return None;
            }
            let shift_r = base_sens / au_nrm;
            if !shift_r.is_finite() {
                return None;
            }
            max_ball_dual = max_fail_closed(
                max_ball_dual,
                pos_fail_closed(-(dual_slack_lo[r] - shift_r)),
            );
        }
    }

    let r_eq_prim = eq_audit.as_ref().map_or(0.0, |a| a.r_eq_prim);
    let eq_comp_ub = eq_audit.as_ref().map_or(0.0, |a| a.eq_comp_ub);
    let prim_sc_ub =
        max_fail_closed(max_fail_closed(max_ball_prim, max_col_prim_eff), r_eq_prim) / s_p_lb;
    let combine_fast_ub = |stat_sc: f64, dual_sc: f64, comp_sc: f64| {
        max_fail_closed(
            max_fail_closed(
                max_fail_closed(stat_sc, prim_sc_ub),
                max_fail_closed(ineq_ub, dual_sc),
            ),
            comp_sc,
        )
    };
    let fast_ub = combine_fast_ub(
        stat_sc_ub,
        max_ball_dual / s_d_min,
        max_fail_closed(max_ball_comp, eq_comp_ub) / (s_d_min * s_p_lb),
    );

    if !has_eq || !prob.is_zero_theta_center || !prob.all_free_theta_scale_pow2 {
        let (eq_act, eq_ineq, eq_stat, _) = export_quant_risk_flags(
            prob,
            pre,
            k,
            prob.m_ineq,
            r_b,
            gz_l2,
            fz_fro,
            max_act_a_norm,
            max_act_lam_ball,
            s_p_lb,
            s_d_min,
        );
        if eq_act || eq_ineq || eq_stat {
            return None;
        }
    }

    if !(ball_comp_obj_scaled(prob, &ws.tier1.z_col, center, sum_ball_comp) <= 1e-9) {
        return None;
    }

    if fast_ub.is_finite()
        && fast_ub <= FAST_CERT_CAP
        && !high_cond_primal_drift_risk(prob, fast_ub, r_cut)
    {
        return Some(fast_ub);
    }
    if !sys.is_mgs_qr()
        && prim_sc_ub.is_finite()
        && prim_sc_ub <= FAST_CERT_CAP
        && ineq_ub.is_finite()
        && ineq_ub <= FAST_CERT_CAP
    {
        let (s_d_exact, _) = compute_s_d_min_and_s_p_lb(prob, pre, center, r_b)?;
        if s_d_exact.is_finite() && s_d_exact > s_d_min {
            let fast_ub2 = combine_fast_ub(
                max_fail_closed(stat_num_ub / s_d_exact, col_stat_eff),
                max_ball_dual / s_d_exact,
                max_fail_closed(max_ball_comp, eq_comp_ub) / (s_d_exact * s_p_lb),
            );
            if fast_ub2.is_finite()
                && fast_ub2 <= FAST_CERT_CAP
                && !high_cond_primal_drift_risk(prob, fast_ub2, r_cut)
            {
                return Some(fast_ub2);
            }
        }
    }
    None
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn try_upgrade_mgs_export_in_place(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &[f64],
    radius: f64,
    r_lower_64: f64,
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> Option<f64> {
    let mgs_sys =
        crate::kkt::try_upgrade_tier1_mgs_for_export(prob, &sys.key, &sys.active_ineq, r_cut, ws)?;
    if let Some(fast_ub) = try_certified_tier1_export_bound(
        prob, &mgs_sys, center, radius, r_lower_64, r_cut, None, ws,
    ) {
        let old_sys = sys.replace_preserving_gen(mgs_sys);
        ws.recycle_sys(old_sys);
        let k = sys.active_ineq.len();
        let p_eff = prob.p_eff;
        let mut refreshed = false;
        if k > 0
            && sys.g_lam.len() == k
            && sys.f_lam.len() == k * p_eff
            && sys.tier1_factor.has_factor(k)
        {
            ws.tier1.g_lam_tilde.resize(k, 0.0);
            ws.tier1.f_lam_tilde.resize(k * p_eff, 0.0);
            for r in 0..k {
                let s = ws.pre.a_u_norms[sys.active_ineq[r]];
                ws.tier1.g_lam_tilde[r] = sys.g_lam[r] * s;
                for t in 0..p_eff {
                    ws.tier1.f_lam_tilde[r * p_eff + t] = sys.f_lam[r * p_eff + t] * s;
                }
            }
            let eff_cond_lh = ws.pre.eff_cond_lh(prob);
            refreshed = sys.tier1_factor.refresh_parent_cache(
                &sys.key,
                &sys.active_ineq,
                &ws.tier1.f_lam_tilde,
                &ws.tier1.g_lam_tilde,
                p_eff,
                eff_cond_lh,
                prob.cond_l_h,
                &mut ws.parent_cache,
            );
        }
        if !refreshed {
            ws.parent_cache.invalidate();
        }
        Some(fast_ub)
    } else {
        ws.recycle_sys(mgs_sys);
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn polish_region_for_export(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &mut CenterVec,
    radius: &mut f64,
    r_lower_64: &mut f64,
    is_radius_lower_bound: &mut bool,
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> Result<PolishExportOutcome, String> {
    polish_region_for_export_with_slack(
        prob,
        sys,
        center,
        radius,
        r_lower_64,
        is_radius_lower_bound,
        r_cut,
        None,
        ws,
    )
}

/// Recalibrate Chebyshev ball `(center, radius, r_lower_64, is_lb, r_b)` on `sys` in place.
#[allow(clippy::too_many_arguments)]
fn recalibrate_export_ball(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &mut CenterVec,
    radius: &mut f64,
    r_lower_64: &mut f64,
    is_lb: &mut bool,
    r_b: &mut f64,
    r_cut: f64,
    force_f64: bool,
    ran_dd: bool,
    ws: &mut KktWorkspace,
) -> Result<Option<PolishExportOutcome>, String> {
    let p_eff = prob.p_eff;
    let unit_rows = sys_rows_are_unit(prob);
    let solve_once = |use_f64: bool,
                      ws: &mut KktWorkspace|
     -> Result<Result<ChebLpResult, PolishExportOutcome>, String> {
        let cheb = if use_f64 {
            solve_chebyshev_ball_lp(
                &sys.a_rows,
                &sys.b_rhs,
                Some(&sys.row_err_norm),
                sys.q_rows,
                p_eff,
                false,
            )
        } else {
            solve_cheb_lp_sys(&mut ws.cheb_scratch, sys, unit_rows, r_cut)
        };
        if cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 <= 0.0 {
            return Ok(Err(PolishExportOutcome::Prune));
        }
        if cheb.status != ChebStatus::Optimal {
            return Err(format!(
                "Chebyshev LP failed after EFT-IR halfspace refresh ({:?})",
                cheb.status
            ));
        }
        Ok(Ok(cheb))
    };

    let max_row_err_sys = sys.row_err_norm[..sys.q_rows]
        .iter()
        .fold(0.0f64, |a, &v| a.max(v));
    let commit_ball = |cheb_res: ChebLpResult,
                       r_val: f64,
                       center: &mut CenterVec,
                       radius: &mut f64,
                       r_lower_64: &mut f64,
                       is_lb: &mut bool,
                       r_b: &mut f64| {
        *center = cheb_res.center;
        *radius = r_val;
        *r_lower_64 = cheb_res.r_lower_64.min(r_val);
        *is_lb = cheb_res.r_lower_64 < r_cut
            || r_val < r_cut
            || !cheb_res.r_upper_64.is_finite()
            || (cheb_res.r_upper_64 - r_val) > 5e-7 * (1.0 + r_val.abs())
            || !max_row_err_sys.is_finite()
            || max_row_err_sys > 5e-7 * (1.0 + r_val.abs());
        *r_b = r_val;
    };

    let clamp_to_slack = |c: &ChebLpResult| -> (f64, f64) {
        let s = min_nominal_slack_on_sys(sys, &c.center);
        let r = if s.is_finite() {
            c.radius.min(s).max(0.0)
        } else {
            c.radius.max(0.0)
        };
        (s, r)
    };
    let mut cheb = match solve_once(force_f64, ws)? {
        Ok(c) => c,
        Err(out) => return Ok(Some(out)),
    };
    let (mut cur_s_nom, mut r_clamped) = clamp_to_slack(&cheb);
    if cheb.r_upper_64 < r_cut {
        if cheb.status == ChebStatus::Optimal && cheb.r_lower_64 > 0.0 {
            commit_ball(cheb, r_clamped, center, radius, r_lower_64, is_lb, r_b);
        }
        return Ok(Some(PolishExportOutcome::DemoteThin));
    }
    if (r_clamped < r_cut || (ws.strict_radius_cut && cheb.r_lower_64 < r_cut)) && !force_f64 {
        cheb = match solve_once(true, ws)? {
            Ok(c) => c,
            Err(out) => return Ok(Some(out)),
        };
        (cur_s_nom, r_clamped) = clamp_to_slack(&cheb);
    }
    if r_clamped < r_cut || (ws.strict_radius_cut && cheb.r_lower_64 < r_cut) {
        tighten_cheb_r_upper_slices(
            &sys.a_rows,
            &sys.b_rhs,
            &sys.row_err_norm,
            sys.q_rows,
            p_eff,
            &mut cheb,
        );
        if cheb.r_upper_64 <= 0.0 {
            return Ok(Some(PolishExportOutcome::Prune));
        }
        if cheb.r_upper_64 < r_cut {
            if cheb.status == ChebStatus::Optimal && cheb.r_lower_64 > 0.0 {
                commit_ball(cheb, r_clamped, center, radius, r_lower_64, is_lb, r_b);
            }
            return Ok(Some(PolishExportOutcome::DemoteThin));
        }
        if ran_dd && ws.strict_radius_cut {
            return Err(format!(
                "Post-DD certified radius interval [r_lo={:.3e}, r_hi={:.3e}] (r_clamped={r_clamped:.3e}) renders r_cut={r_cut:.1e} ambiguous",
                cheb.r_lower_64, cheb.r_upper_64
            ));
        }
        if r_clamped >= r_cut {
            commit_ball(cheb, r_clamped, center, radius, r_lower_64, is_lb, r_b);
            return Ok(None);
        }
        let mut c_nom =
            solve_chebyshev_ball_lp(&sys.a_rows, &sys.b_rhs, None, sys.q_rows, p_eff, false);
        if c_nom.status == ChebStatus::Optimal {
            tighten_cheb_r_upper_slices(
                &sys.a_rows,
                &sys.b_rhs,
                &vec![0.0; sys.q_rows],
                sys.q_rows,
                p_eff,
                &mut c_nom,
            );
        }
        let nom_bad = c_nom.status != ChebStatus::Optimal
            || !c_nom.r_upper_64.is_finite()
            || c_nom.r_upper_64 < r_cut;
        if c_nom.status == ChebStatus::Optimal
            && c_nom.r_upper_64.is_finite()
            && (!nom_bad || c_nom.r_upper_64 > 0.0)
        {
            let s_c_nom = min_nominal_slack_on_sys(sys, &c_nom.center);
            if s_c_nom.is_finite() && (!cur_s_nom.is_finite() || s_c_nom > cur_s_nom) {
                cheb.center = c_nom.center;
                r_clamped = c_nom.radius.min(s_c_nom).max(0.0);
            }
        }
        if nom_bad {
            if cheb.status == ChebStatus::Optimal && cheb.r_upper_64 > 0.0 {
                commit_ball(cheb, r_clamped, center, radius, r_lower_64, is_lb, r_b);
            }
            // Only demote/prune after 106-bit DD has run; before DD let the caller escalate to
            // 106-bit DD first. After DD:
            // - Only certified `ChebStatus::Infeasible` or `Optimal && r_upper_64 < r_cut - 5e-9`
            //   may demote/prune; `NumericalError` / `AmbiguousConstantRow` (`Failed`) NEVER
            //   silently prunes (keep-bias if `r_clamped > 0`, else fail closed).
            // - If `!strict_radius_cut` and `r_clamped > 0` with `nom` not certified `< r_cut - 5e-9`:
            //   mark `sys.ambiguous_radius_kept = true` and let full `<= 1e-9` ball KKT decide.
            if ran_dd {
                let r_cut_keep_lb = r_cut - 5e-9;
                match c_nom.status {
                    ChebStatus::Infeasible => {
                        if !(r_clamped > 0.0) {
                            if !ws.strict_radius_cut {
                                ws.n_ambiguous_radius_thin += 1;
                                return Ok(Some(PolishExportOutcome::Prune));
                            }
                            return Ok(Some(PolishExportOutcome::DemoteThin));
                        }
                        if !ws.strict_radius_cut {
                            // Contradiction between LP infeasibility and positive `r_clamped`:
                            // keep-bias rather than silently pruning a positive-slack point.
                            sys.ambiguous_radius_kept = true;
                        }
                    }
                    ChebStatus::Optimal if c_nom.r_upper_64.is_finite() => {
                        if !ws.strict_radius_cut && c_nom.r_upper_64 < r_cut_keep_lb {
                            ws.n_ambiguous_radius_thin += 1;
                            return Ok(Some(PolishExportOutcome::Prune));
                        }
                        if !(r_clamped > 0.0) {
                            if !ws.strict_radius_cut {
                                if c_nom.r_upper_64 <= 0.0 {
                                    ws.n_ambiguous_radius_thin += 1;
                                    return Ok(Some(PolishExportOutcome::Prune));
                                }
                                return Err(format!(
                                    "post-DD nominal Chebyshev LP returned non-positive clamped radius with r_hi={:.3e} >= r_cut={r_cut:.1e}",
                                    c_nom.r_upper_64
                                ));
                            }
                            return Ok(Some(PolishExportOutcome::DemoteThin));
                        }
                        if !ws.strict_radius_cut {
                            sys.ambiguous_radius_kept = true;
                        }
                    }
                    _ => {
                        // Nominal LP failed (`NumericalError` / `AmbiguousConstantRow` / non-finite):
                        // keep-bias only if `r_clamped > 0`, otherwise fail closed!
                        if !(r_clamped > 0.0) {
                            return Err(format!(
                                "post-DD nominal Chebyshev LP failed ({:?}) with non-positive clamped radius",
                                c_nom.status
                            ));
                        }
                        if !ws.strict_radius_cut {
                            sys.ambiguous_radius_kept = true;
                        }
                    }
                }
            }
            return Ok(None);
        }
    }
    commit_ball(cheb, r_clamped, center, radius, r_lower_64, is_lb, r_b);
    Ok(None)
}

/// Upgrade `sys` in place via 106-bit `Dd` active-KKT solve + direct halfspace assembly (works for
/// both `rank_eq == 0` and `rank_eq > 0`). Returns `Some(dd_infeas)` on success.
fn upgrade_sys_via_dd_in_place(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    anchor_pt: &[f64],
    ball_radius: f64,
    allow_slope_align: bool,
    ws: &mut KktWorkspace,
) -> Option<bool> {
    let k = sys.active_ineq.len();
    let a_svd = if k == 0 {
        ws.tier2.last_a_sigma_min_lb = 1.0;
        1.0
    } else {
        crate::kkt_tier2_solve::factor_tier2_qr_a_ws(
            prob,
            &sys.active_ineq,
            false,
            1e-15,
            &mut ws.tier2,
        )
        .unwrap_or(1e-15)
    };
    let a_sigma_min_lb = ws.tier2.last_a_sigma_min_lb;
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(&sys.active_ineq);
    let (mut dd_sys, dd_laws, dd_infeas) = crate::kkt_dd::dd_solve_and_assemble_tier2_with_opts(
        prob,
        &sys.key,
        a_svd,
        Some(anchor_pt),
        ball_radius,
        allow_slope_align,
        ws,
    )?;
    dd_sys.tier2_a_sigma_min_lb = a_sigma_min_lb;
    ws.tier2.recycle_laws(dd_laws);
    let old = sys.replace_preserving_gen(dd_sys);
    ws.recycle_sys(old);
    ws.parent_cache.invalidate();
    Some(dd_infeas)
}

struct ExportBallCtx<'a> {
    center: &'a mut CenterVec,
    radius: &'a mut f64,
    r_lower_64: &'a mut f64,
    is_radius_lower_bound: &'a mut bool,
    r_cut: f64,
}

#[inline]
fn cur_ball_center<'a>(ctx: &'a Option<ExportBallCtx<'_>>, fixed: &'a [f64]) -> &'a [f64] {
    ctx.as_ref().map_or(fixed, |e| e.center.as_slice())
}

/// Safely snap `r_b` to `min_nominal_slack` (when `< r_b` by at most `max_rt_clamp`) and run
/// [`try_clamp_radius_for_high_slope_dual`], strictly enforcing cumulative reduction
/// `<= max_rt_clamp <= 1e-12`, `r_safe >= ctx.r_cut`, never demoting to thin, and setting
/// `*ctx.is_radius_lower_bound = true`. Rolls back completely if cumulative reduction violates
/// the cap or if re-evaluated `ball_dual_sc` still exceeds `5e-10`.
fn try_preclamp_and_reeval_high_slope_dual(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    ctx: &mut ExportBallCtx<'_>,
    r_b: &mut f64,
    tier2_sens_base: f64,
    ws: &mut KktWorkspace,
) -> Option<BallMetrics5> {
    let orig_r = *ctx.radius;
    let orig_rl = *ctx.r_lower_64;
    let orig_lb = *ctx.is_radius_lower_bound;
    let orig_rb = *r_b;
    if !orig_r.is_finite() || !orig_rb.is_finite() || orig_rb <= 0.0 {
        return None;
    }
    let max_clamp = if tier2_sens_base > 0.0 && tier2_sens_base.is_finite() {
        1e-12
    } else {
        max_rt_clamp_for_center(prob, ctx.center, orig_r)
    };
    if !(max_clamp > 0.0 && max_clamp.is_finite()) {
        return None;
    }
    let s_nom = min_slack_and_max_err_on_sys(sys_rows_are_unit(prob), sys, ctx.center).0;
    if !s_nom.is_finite() {
        return None;
    }
    let mut changed = false;
    if s_nom < *r_b {
        if s_nom >= ctx.r_cut && (orig_r - s_nom) <= max_clamp && (orig_rb - s_nom) <= max_clamp {
            *ctx.radius = s_nom;
            *ctx.r_lower_64 = (*ctx.r_lower_64).min(s_nom);
            *ctx.is_radius_lower_bound = true;
            *r_b = s_nom;
            changed = true;
        } else {
            return None;
        }
    }
    let s_d_min =
        compute_s_d_min_and_s_p_lb(prob, &ws.pre, ctx.center, *r_b).map_or(0.0, |(sd, _)| sd);
    let dir_shifts_opt: Option<&[f64]> = if ws.tier2.last_dir_shifts.len() == sys.active_ineq.len()
    {
        Some(ws.tier2.last_dir_shifts.as_slice())
    } else {
        None
    };
    if try_clamp_radius_for_high_slope_dual_with_sens(
        prob,
        sys,
        ctx.center,
        ctx.radius,
        ctx.r_lower_64,
        ctx.is_radius_lower_bound,
        r_b,
        ctx.r_cut,
        tier2_sens_base,
        dir_shifts_opt,
        Some(&ws.pre.a_ineq_norms),
        s_d_min,
    ) {
        changed = *ctx.radius >= ctx.r_cut && (orig_r - *ctx.radius) <= max_clamp;
    }
    if changed {
        let saved_dir_shifts = ws.tier2.last_dir_shifts.clone();
        if let Some(re_m) = eval_ball_metrics_5(prob, sys, ctx.center, *r_b, ws) {
            if re_m.ball_dual_sc.is_finite() && re_m.ball_dual_sc <= 5e-10 {
                return Some(re_m);
            }
        }
        ws.tier2.last_dir_shifts = saved_dir_shifts;
    }
    *ctx.radius = orig_r;
    *ctx.r_lower_64 = orig_rl;
    *ctx.is_radius_lower_bound = orig_lb;
    *r_b = orig_rb;
    None
}

#[derive(Copy, Clone)]
enum PreclampGate {
    NonDualCert1e9,
    NonDualFast5e10,
    NonDualCert1e3AndIneq,
    IneqOnly,
}

impl PreclampGate {
    #[inline(always)]
    fn matches(self, m: &BallMetrics5) -> bool {
        if m.ball_dual_sc <= 5e-10 {
            return false;
        }
        match self {
            Self::NonDualCert1e9 => m.non_dual_cert_max.is_finite() && m.non_dual_cert_max <= 1e-9,
            Self::NonDualFast5e10 => {
                m.non_dual_fast_max.is_finite() && m.non_dual_fast_max <= 5e-10
            }
            Self::NonDualCert1e3AndIneq => {
                m.non_dual_cert_max.is_finite()
                    && m.non_dual_cert_max < 1e-3
                    && m.ball_ineq_sc <= 5e-10
            }
            Self::IneqOnly => m.ball_ineq_sc <= 5e-10,
        }
    }
}

#[inline(always)]
fn ball_law_viol(m: BallMetrics5) -> bool {
    !(m.ball_dual_sc <= 5e-10) || !(m.ball_ineq_sc <= 5e-10)
}

/// Mutable state machine shared across the Tier-2 / 106-bit `Dd` export-polish cascade.
struct PolishBallState<'a, 'b, 'raw> {
    prob: &'a NormalizedProblem<'raw>,
    sys: &'a mut KktSystem,
    export_ctx: Option<ExportBallCtx<'b>>,
    fixed_center: &'a [f64],
    r_b: f64,
    all_unit: bool,
    r_cut_eff: f64,
    worst_t: usize,
    ws: &'a mut KktWorkspace,
}

impl<'a, 'b, 'raw> PolishBallState<'a, 'b, 'raw> {
    #[inline]
    fn cur_center_snap(&self) -> Vec<f64> {
        cur_ball_center(&self.export_ctx, self.fixed_center).to_vec()
    }

    #[inline]
    fn min_slack(&self) -> f64 {
        let c = cur_ball_center(&self.export_ctx, self.fixed_center);
        min_slack_and_max_err_on_sys(self.all_unit, self.sys, c).0
    }

    #[inline]
    fn is_rad_ambig(&self) -> bool {
        self.export_ctx.as_ref().is_some_and(|ctx| {
            (self.ws.strict_radius_cut && *ctx.r_lower_64 < ctx.r_cut)
                || is_radius_ambiguous_at_center(
                    self.all_unit,
                    self.sys,
                    ctx.center,
                    *ctx.radius,
                    self.r_b,
                    ctx.r_cut,
                )
        })
    }

    #[inline]
    fn export_radius_needs_dd_recal(&self) -> bool {
        self.export_ctx.as_ref().is_some_and(|ctx| {
            *ctx.radius < ctx.r_cut
                || (self.ws.strict_radius_cut
                    && (*ctx.r_lower_64 < ctx.r_cut
                        || is_radius_ambiguous_at_center(
                            self.all_unit,
                            self.sys,
                            ctx.center,
                            *ctx.radius,
                            self.r_b,
                            ctx.r_cut,
                        )))
        })
    }

    #[inline]
    fn eval_metrics(&mut self) -> Option<BallMetrics5> {
        let c = cur_ball_center(&self.export_ctx, self.fixed_center);
        eval_ball_metrics_5(self.prob, self.sys, c, self.r_b, self.ws)
    }

    #[inline]
    fn eval_with_preclamp(
        &mut self,
        gate: PreclampGate,
        update_worst_t: bool,
    ) -> (Option<BallMetrics5>, bool) {
        let Some(mut m) = self.eval_metrics() else {
            return (None, false);
        };
        if update_worst_t {
            self.worst_t = m.worst_t;
        }
        let mut preclamped = false;
        if gate.matches(&m) {
            if let Some(ctx) = self.export_ctx.as_mut() {
                if let Some(re_m) = try_preclamp_and_reeval_high_slope_dual(
                    self.prob,
                    self.sys,
                    ctx,
                    &mut self.r_b,
                    m.tier2_dual_sens_base,
                    self.ws,
                ) {
                    m = re_m;
                    if update_worst_t {
                        self.worst_t = m.worst_t;
                    }
                    preclamped = true;
                }
            }
        }
        (Some(m), preclamped)
    }

    #[inline]
    fn try_early_keep_ub(&mut self, m: &BallMetrics5) -> Option<f64> {
        if m.fast_max.is_finite() && m.fast_max <= 5e-10 && m.ball_comp_obj_sc <= 1e-9 {
            let c = cur_ball_center(&self.export_ctx, self.fixed_center);
            let ub = eq_ball_early_exit_ub(
                self.prob,
                self.sys,
                c,
                self.r_b,
                m.cert_max,
                m.ball_max,
                m.red_dual_sens_base,
                self.ws,
            )
            .map(|eq_ub| max_fail_closed(m.ball_max, eq_ub))?;
            if high_cond_primal_drift_risk(self.prob, ub, self.r_cut_eff) {
                return None;
            }
            Some(ub)
        } else {
            None
        }
    }

    #[inline]
    fn sync_radius_lb_flag(&mut self) {
        if let Some(ctx) = self.export_ctx.as_mut() {
            if !*ctx.is_radius_lower_bound && self.prob.p_eff > 0 && self.sys.q_rows > 0 {
                let (s_nom, max_err) =
                    min_slack_and_max_err_on_sys(self.all_unit, self.sys, ctx.center);
                let tol = 5e-7 * (1.0 + ctx.radius.abs());
                if *ctx.radius < ctx.r_cut
                    || *ctx.r_lower_64 < ctx.r_cut
                    || !max_err.is_finite()
                    || max_err > tol
                    || (s_nom.is_finite() && s_nom - *ctx.radius > tol)
                {
                    *ctx.is_radius_lower_bound = true;
                }
            }
        }
    }

    #[inline]
    fn recal(
        &mut self,
        force_lp: bool,
        ran_dd: bool,
    ) -> Result<Option<PolishExportOutcome>, String> {
        let Some(ctx) = self.export_ctx.as_mut() else {
            return Ok(None);
        };
        recalibrate_export_ball(
            self.prob,
            self.sys,
            ctx.center,
            ctx.radius,
            ctx.r_lower_64,
            ctx.is_radius_lower_bound,
            &mut self.r_b,
            ctx.r_cut,
            force_lp,
            ran_dd,
            self.ws,
        )
    }

    #[inline]
    fn try_small_rt_clamp(&mut self, s_nom: f64) -> bool {
        let Some(ctx) = self.export_ctx.as_mut() else {
            return false;
        };
        let max_clamp = max_rt_clamp_for_center(self.prob, ctx.center, *ctx.radius);
        if s_nom.is_finite()
            && s_nom < self.r_b
            && s_nom >= ctx.r_cut
            && (*ctx.radius - s_nom) <= max_clamp
        {
            *ctx.radius = s_nom;
            *ctx.r_lower_64 = (*ctx.r_lower_64).min(s_nom);
            *ctx.is_radius_lower_bound = true;
            self.r_b = s_nom;
            true
        } else {
            false
        }
    }

    #[inline]
    fn recal_or_clamp_after_dd(
        &mut self,
        law_ball_viol: bool,
    ) -> Result<Option<PolishExportOutcome>, String> {
        let s_nom_dd = self.min_slack();
        let below_rcut = self.export_radius_needs_dd_recal();
        if (!(s_nom_dd >= self.r_b) || law_ball_viol || below_rcut)
            && (law_ball_viol || below_rcut || !self.try_small_rt_clamp(s_nom_dd))
        {
            if let Some(early) = self.recal(true, true)? {
                return Ok(Some(early));
            }
            let _ = self.eval_with_preclamp(PreclampGate::IneqOnly, true);
        }
        Ok(None)
    }

    #[inline]
    fn check_orig_probes(&mut self) -> f64 {
        let c = cur_ball_center(&self.export_ctx, self.fixed_center);
        check_orig_center_and_probes(self.prob, self.sys, c, self.r_b, self.worst_t, self.ws)
    }

    #[inline]
    fn eval_orig_and_ball(&mut self, update_worst_t: bool) -> (f64, Option<BallMetrics5>) {
        let probes = self.check_orig_probes();
        if let Some(m) = self.eval_metrics() {
            if update_worst_t {
                self.worst_t = m.worst_t;
            }
            (max_fail_closed(probes, m.ball_max), Some(m))
        } else {
            (f64::INFINITY, None)
        }
    }

    #[inline]
    fn try_inward_bias(&mut self, max_orig: f64) -> f64 {
        if max_orig > 1e-9 {
            let c = cur_ball_center(&self.export_ctx, self.fixed_center);
            try_inward_ulp_feasible_bias(
                self.prob,
                self.sys,
                c,
                self.r_b,
                self.worst_t,
                max_orig,
                self.ws,
            )
        } else {
            max_orig
        }
    }

    #[inline]
    fn recal_dd_preserving_halfspaces(
        &mut self,
        dd_m: Option<BallMetrics5>,
        center_snap: &[f64],
        dual_only_viol: bool,
    ) -> Result<Option<PolishExportOutcome>, String> {
        if dual_only_viol {
            // Preserve 106-bit DD halfspaces verbatim (never overwrite via f64
            // `refresh_tier2_halfspaces_from_aligned_laws_in_place`); temporarily add
            // `rt_margin` + Tier-2 dual sensitivity shift to Dual rows' `row_err_norm`.
            let c = cur_ball_center(&self.export_ctx, self.fixed_center);
            let th_l2 = c.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
            let rt_margin = geom_rt_base_l2(self.prob.p_eff, th_l2);
            let dual_err_pad = rt_margin + 32.0 * f64::EPSILON * (1.0 + self.r_b);
            let dd_sens_base = dd_m.map_or(0.0, |m| m.tier2_dual_sens_base);
            let dd_dir_shifts = self.ws.tier2.last_dir_shifts.clone();
            let dual_tol_dd = compute_s_d_min_and_s_p_lb(self.prob, &self.ws.pre, c, self.r_b)
                .map_or(0.0, |(sd, _)| 2e-10 * sd);
            let saved_err = self.sys.row_err_norm.clone();
            if dual_err_pad.is_finite() && dual_err_pad > 0.0 {
                let p_eff = self.prob.p_eff;
                for (ri, &rk) in self.sys.row_kinds.iter().enumerate() {
                    if let crate::kkt::RowKind::Dual(act_r) = rk {
                        if ri < self.sys.row_err_norm.len() {
                            let mut extra_ri = dual_err_pad;
                            if let Some(pos) = self
                                .sys
                                .active_ineq
                                .iter()
                                .position(|&x| x == act_r as usize)
                            {
                                let ls = overflow_safe_l2(
                                    &self.sys.f_lam[pos * p_eff..(pos + 1) * p_eff],
                                );
                                let shift_pos = tier2_dual_shift_r(
                                    pos,
                                    act_r as usize,
                                    (dd_dir_shifts.len() == self.sys.active_ineq.len())
                                        .then_some(dd_dir_shifts.as_slice()),
                                    dd_sens_base,
                                    Some(&self.ws.pre.a_ineq_norms),
                                );
                                let excess = (shift_pos - 0.5 * dual_tol_dd).max(0.0);
                                if ls > 0.0 && ls.is_finite() && excess.is_finite() {
                                    let sh = excess / ls;
                                    if sh.is_finite() && sh > 0.0 {
                                        extra_ri += sh.min(1e-8);
                                    }
                                }
                            }
                            self.sys.row_err_norm[ri] += extra_ri;
                        }
                    }
                }
            }
            let recal_res = self.recal(true, true);
            self.sys.row_err_norm = saved_err;
            if let Some(early) = recal_res? {
                return Ok(Some(early));
            }
        } else {
            if dd_m.is_some_and(|m| !(m.ball_ineq_sc <= 5e-10))
                && crate::kkt_tier2::refresh_tier2_halfspaces_from_aligned_laws_in_place(
                    self.prob,
                    self.sys,
                    center_snap,
                    self.ws,
                )
            {
                return Ok(Some(PolishExportOutcome::Prune));
            }
            if let Some(early) = self.recal(true, true)? {
                return Ok(Some(early));
            }
        }
        let _ = self.eval_with_preclamp(PreclampGate::IneqOnly, true);
        Ok(None)
    }

    #[inline]
    fn run_dd_single_pass(
        &mut self,
        align_ulp: bool,
        ran_dd: &mut bool,
        max_orig: &mut f64,
    ) -> Result<Option<PolishExportOutcome>, String> {
        let center_snap = self.cur_center_snap();
        let r_align = if align_ulp { self.r_b } else { 0.0 };
        let Some(dd_infeas) = upgrade_sys_via_dd_in_place(
            self.prob,
            self.sys,
            &center_snap,
            r_align,
            align_ulp,
            self.ws,
        ) else {
            return Ok(None);
        };
        if align_ulp {
            *ran_dd = true;
        }
        if dd_infeas && self.export_ctx.is_some() {
            return Ok(Some(PolishExportOutcome::Prune));
        }
        if self.export_ctx.is_some() {
            let (m_dd, _) = self.eval_with_preclamp(PreclampGate::IneqOnly, true);
            let law_viol = !align_ulp && m_dd.is_some_and(ball_law_viol);
            if let Some(early) = self.recal_or_clamp_after_dd(law_viol)? {
                return Ok(Some(early));
            }
        }
        let cand = self.eval_orig_and_ball(!align_ulp).0;
        let cand = self.try_inward_bias(cand);
        if align_ulp || (cand.is_finite() && cand <= 1e-9) {
            *max_orig = cand;
        }
        Ok(None)
    }
}

/// Shared Tier-2 + 106-bit `Dd` law/halfspace polishing core for both mutable-ball export polish
/// ([`polish_region_for_export_with_slack`]) and fixed-ball audit ([`polish_region_law_ball`]).
#[allow(clippy::too_many_arguments)]
fn polish_tier2_and_dd_core(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    export_ctx: Option<ExportBallCtx<'_>>,
    fixed_center: &[f64],
    r_b: f64,
    rad_ambig: bool,
    mut known_s_nom: Option<f64>,
    ws: &mut KktWorkspace,
) -> Result<PolishExportOutcome, String> {
    if prob.n_red == 0 {
        let r = ws.check_orig_kkt_at(prob, sys, cur_ball_center(&export_ctx, fixed_center));
        return if r.is_finite() && r <= 1e-9 {
            Ok(PolishExportOutcome::KeepRegion(r))
        } else {
            Err(format!("zero-dim ball KKT residual {r:.3e} exceeds 1e-9"))
        };
    }

    let (n_red, k) = (prob.n_red, sys.active_ineq.len());
    let r_cut_eff = export_ctx.as_ref().map_or(1e-7, |e| e.r_cut);
    let mut st = PolishBallState {
        prob,
        sys,
        export_ctx,
        fixed_center,
        r_b,
        all_unit: sys_rows_are_unit(prob),
        r_cut_eff,
        worst_t: 0,
        ws,
    };
    let mut initial_non_dual_cert_max = f64::INFINITY;

    // 1. Initial full-ball metric check + early certified keep.
    if let (Some(export_metrics), _) = st.eval_with_preclamp(PreclampGate::NonDualCert1e9, true) {
        initial_non_dual_cert_max = export_metrics.non_dual_cert_max;
        if export_metrics.fast_max.is_finite()
            && export_metrics.fast_max <= 5e-10
            && export_metrics.ball_comp_obj_sc <= 1e-9
        {
            if let Some(ub) = st.try_early_keep_ub(&export_metrics) {
                if !rad_ambig {
                    st.sync_radius_lb_flag();
                    return Ok(PolishExportOutcome::KeepRegion(ub));
                }
                if st
                    .export_ctx
                    .as_ref()
                    .is_some_and(|ctx| *ctx.is_radius_lower_bound)
                {
                    if let Some(early) = st.recal(false, false)? {
                        return Ok(early);
                    }
                    known_s_nom = None;
                    if !st.is_rad_ambig() {
                        if let (Some(re_m), _) =
                            st.eval_with_preclamp(PreclampGate::NonDualCert1e9, false)
                        {
                            if let Some(ub2) = st.try_early_keep_ub(&re_m) {
                                st.sync_radius_lb_flag();
                                return Ok(PolishExportOutcome::KeepRegion(ub2));
                            }
                        }
                    }
                }
            } else if !rad_ambig
                && prob.raw.n_eq > 0
                && export_metrics.cert_max.is_finite()
                && export_metrics.cert_max <= 5e-10
                && export_metrics.ball_max.is_finite()
                && export_metrics.ball_max <= 5e-10
                && export_metrics.red_dual_sens_base.is_finite()
                && export_metrics.red_dual_sens_base >= 0.0
                && st
                    .ws
                    .pre
                    .eq
                    .as_ref()
                    .is_some_and(|eq| eq.valid && eq.eq_qr_rcond >= 1e-10)
            {
                let s_ok = st.export_ctx.is_none()
                    || known_s_nom.unwrap_or_else(|| st.min_slack()) >= st.r_b;
                if s_ok {
                    let c = cur_ball_center(&st.export_ctx, st.fixed_center);
                    if let Some(orig_ub) = verify_orig_eq_ball_early_keep(
                        st.prob,
                        st.sys,
                        c,
                        st.r_b,
                        st.worst_t,
                        export_metrics.red_dual_sens_base,
                        st.ws,
                    ) {
                        let total_res = max_fail_closed(orig_ub, export_metrics.ball_max);
                        if total_res.is_finite()
                            && total_res <= 5e-10
                            && !high_cond_primal_drift_risk(prob, total_res, st.r_cut_eff)
                        {
                            st.sync_radius_lb_flag();
                            return Ok(PolishExportOutcome::KeepRegion(total_res));
                        }
                    }
                }
            }
        } else if !rad_ambig
            && prob.raw.n_eq == 0
            && st.sys.used_qr_protection
            && st.sys.used_eft_ir
            && export_metrics.cert_max.is_finite()
            && export_metrics.cert_max <= 1e-9
            && export_metrics.ball_max.is_finite()
            && export_metrics.ball_max <= 1e-9
            && export_metrics.ball_comp_obj_sc <= 1e-9
        {
            // Already-polished Tier-2/DD system certified <= 1e-9 across the entire ball: verify
            // center+probes and keep immediately instead of overwriting 106-bit DD with f64 Tier-2.
            let s_ok =
                st.export_ctx.is_none() || known_s_nom.unwrap_or_else(|| st.min_slack()) >= st.r_b;
            if s_ok {
                let total_res = max_fail_closed(st.check_orig_probes(), export_metrics.ball_max);
                if total_res.is_finite()
                    && total_res <= 1e-9
                    && !high_cond_primal_drift_risk(prob, total_res, st.r_cut_eff)
                {
                    st.sync_radius_lb_flag();
                    return Ok(PolishExportOutcome::KeepRegion(total_res));
                }
            }
        }
    }

    // 2. In-place Tier-2 EFT-IR law & halfspace polish (unless already Tier-2/DD certified).
    let can_polish = (prob.class == ProblemClass::StrictConvexQp || k == n_red) && k <= n_red;
    let skip_redundant_tier2_polish = st.sys.used_qr_protection
        && st.sys.used_eft_ir
        && initial_non_dual_cert_max.is_finite()
        && initial_non_dual_cert_max <= 1e-9;
    if can_polish && !skip_redundant_tier2_polish {
        let old_slack = if st.export_ctx.is_some() {
            known_s_nom.unwrap_or_else(|| st.min_slack())
        } else {
            0.0
        };
        if polish_kkt_laws_and_halfspaces_in_place(prob, st.sys, st.r_cut_eff, st.ws)?
            && st.export_ctx.is_some()
        {
            return Ok(PolishExportOutcome::Prune);
        }
        if st.export_ctx.is_some() {
            let new_slack = st.min_slack();
            let ctx = st.export_ctx.as_mut().unwrap();
            if new_slack.is_finite()
                && new_slack >= ctx.r_cut
                && (*ctx.is_radius_lower_bound
                    || (new_slack - old_slack).abs() <= 1e-6 * (1.0 + new_slack.abs()))
            {
                if *ctx.is_radius_lower_bound {
                    *ctx.radius = (*ctx.radius).min(new_slack);
                } else if (new_slack - *ctx.radius).abs() > 1e-12 {
                    *ctx.radius = new_slack;
                    *ctx.is_radius_lower_bound = true;
                }
                *ctx.r_lower_64 = (*ctx.r_lower_64).min(*ctx.radius);
                st.r_b = *ctx.radius;
            } else if !new_slack.is_finite()
                || new_slack < st.r_b.max(ctx.r_cut)
                || (new_slack - old_slack).abs() > 1e-12
            {
                if let Some(early) = st.recal(false, false)? {
                    return Ok(early);
                }
            }
        }
    } else if st.export_ctx.is_some() {
        let rad_below = st.export_radius_needs_dd_recal();
        let slack_bad = skip_redundant_tier2_polish && {
            let s_nom_cur = known_s_nom.unwrap_or_else(|| st.min_slack());
            !s_nom_cur.is_finite() || s_nom_cur < st.r_b
        };
        if rad_below || slack_bad {
            if let Some(early) = st.recal(true, false)? {
                return Ok(early);
            }
        }
    }

    // 3. Post-Tier-2 ball audit + optional center recalibration.
    let mut need_anchor = false;
    if let (Some(m), _) = st.eval_with_preclamp(PreclampGate::NonDualFast5e10, true) {
        if let Some(ub) = st.try_early_keep_ub(&m) {
            if !st.is_rad_ambig() {
                st.sync_radius_lb_flag();
                return Ok(PolishExportOutcome::KeepRegion(ub));
            }
        }
        if st.export_ctx.is_some() && ball_law_viol(m) {
            if let Some(early) = st.recal(true, false)? {
                return Ok(early);
            }
            if let (Some(re_m), _) = st.eval_with_preclamp(PreclampGate::NonDualFast5e10, true) {
                if let Some(ub) = st.try_early_keep_ub(&re_m) {
                    if !st.is_rad_ambig() {
                        st.sync_radius_lb_flag();
                        return Ok(PolishExportOutcome::KeepRegion(ub));
                    }
                }
                need_anchor = !re_m.ball_max.is_finite()
                    || re_m.ball_max > 5e-10
                    || re_m.ball_comp_obj_sc > 1e-9;
            }
        } else if !m.ball_max.is_finite() || m.ball_max > 5e-10 || m.ball_comp_obj_sc > 1e-9 {
            need_anchor = true;
        }
    }

    // 4. Center/probe verification + exact center re-anchoring if needed.
    let mut max_orig = st.check_orig_probes();
    if (need_anchor || !max_orig.is_finite() || max_orig > 1e-9) && can_polish {
        let center_snap = st.cur_center_snap();
        if let Some((zc, lc)) =
            reanchor_tier2_laws_at_center_exact(prob, st.sys, &center_snap, st.ws)
        {
            if refresh_tier2_anchored_halfspaces_in_place(
                prob,
                st.sys,
                &center_snap,
                &zc,
                &lc,
                st.r_cut_eff,
                st.ws,
            ) && st.export_ctx.is_some()
            {
                return Ok(PolishExportOutcome::Prune);
            }
            if st.export_ctx.is_some() {
                let (re_m, _) = st.eval_with_preclamp(PreclampGate::NonDualFast5e10, false);
                if !(st.min_slack() >= st.r_b) || re_m.is_some_and(ball_law_viol) {
                    if let Some(early) = st.recal(true, false)? {
                        return Ok(early);
                    }
                }
            }
            max_orig = st.check_orig_probes();
        }
    }

    // 5. Final pre-DD full-ball evaluation.
    let (mut non_dual_cert_max, mut final_comp_obj_sc) = (f64::INFINITY, 0.0f64);
    if let (Some(final_m), preclamped) =
        st.eval_with_preclamp(PreclampGate::NonDualCert1e3AndIneq, true)
    {
        if preclamped {
            max_orig = st.check_orig_probes();
        }
        non_dual_cert_max = final_m.non_dual_cert_max;
        final_comp_obj_sc = final_m.ball_comp_obj_sc;
        if st.export_ctx.is_some() && ball_law_viol(final_m) {
            if let Some(early) = st.recal(true, false)? {
                return Ok(early);
            }
            let (tot, re_m) = st.eval_orig_and_ball(true);
            max_orig = tot;
            if let Some(re_m) = re_m {
                non_dual_cert_max = re_m.non_dual_cert_max;
                final_comp_obj_sc = re_m.ball_comp_obj_sc;
            }
        } else {
            max_orig = max_fail_closed(max_orig, final_m.ball_max);
        }
    } else {
        max_orig = f64::INFINITY;
    }

    // 6. Cold 106-bit `Dd` upgrade (up to 2 passes with halfspace-preserving recalibration).
    let mut ran_dd = false;
    let high_cond_drift = high_cond_primal_drift_risk(prob, max_orig, st.r_cut_eff);
    if k <= n_red
        && max_orig.is_finite()
        && ((max_orig > 1e-9
            && (max_orig < 1e-3 || (non_dual_cert_max.is_finite() && non_dual_cert_max < 1e-3)))
            || final_comp_obj_sc > 1e-9
            || high_cond_drift
            || st.export_radius_needs_dd_recal())
    {
        let max_passes = if st.export_ctx.is_some() { 2 } else { 1 };
        for pass in 0..max_passes {
            let center_snap = st.cur_center_snap();
            let Some(dd_infeas) =
                upgrade_sys_via_dd_in_place(prob, st.sys, &center_snap, st.r_b, true, st.ws)
            else {
                break;
            };
            ran_dd = true;
            if dd_infeas && st.export_ctx.is_some() {
                return Ok(PolishExportOutcome::Prune);
            }
            let mut did_recal = false;
            if st.export_ctx.is_some() {
                let (mut dd_m, preclamped) = st.eval_with_preclamp(PreclampGate::IneqOnly, true);
                if !preclamped && dd_m.is_some_and(|m| !PreclampGate::IneqOnly.matches(&m)) {
                    let s_nom_dd = st.min_slack();
                    if st.try_small_rt_clamp(s_nom_dd) {
                        dd_m = st.eval_metrics();
                        if let Some(m2) = dd_m {
                            st.worst_t = m2.worst_t;
                        }
                    }
                }
                let dual_only_viol = dd_m.is_some_and(|m| {
                    !(m.ball_dual_sc <= 5e-10)
                        && m.ball_ineq_sc <= 5e-10
                        && m.non_dual_cert_max.is_finite()
                        && m.non_dual_cert_max <= 1e-9
                });
                let law_ball_viol = dd_m.is_some_and(ball_law_viol);
                let below_rcut = st.export_radius_needs_dd_recal();
                if !(st.min_slack() >= st.r_b) || law_ball_viol || below_rcut || high_cond_drift {
                    did_recal = true;
                    if let Some(early) =
                        st.recal_dd_preserving_halfspaces(dd_m, &center_snap, dual_only_viol)?
                    {
                        return Ok(early);
                    }
                }
            }
            max_orig = st.eval_orig_and_ball(true).0;
            if max_orig.is_finite() && max_orig <= 1e-9 {
                break;
            }
            if did_recal && pass == 0 {
                continue;
            }
            max_orig = st.try_inward_bias(max_orig);
            break;
        }
    }

    // 7. Post-DD high-slope preclamp, safety-net single DD pass, and unaligned 0-ULP DD fallback.
    if st.export_ctx.is_some() && max_orig.is_finite() && max_orig > 1e-9 {
        if let (Some(cm), true) = st.eval_with_preclamp(PreclampGate::IneqOnly, false) {
            st.worst_t = cm.worst_t;
            max_orig = max_fail_closed(st.check_orig_probes(), cm.ball_max);
        }
        // Safety net: if clamping cleared `pad_r` and uncovered a `(1e-9, 1e-3)` residual on a
        // region that had not yet run 106-bit DD, run 1 DD upgrade + clamp pass before failing.
        if !ran_dd && k <= n_red && max_orig.is_finite() && max_orig > 1e-9 && max_orig < 1e-3 {
            if let Some(early) = st.run_dd_single_pass(true, &mut ran_dd, &mut max_orig)? {
                return Ok(early);
            }
        }
    }
    if ran_dd && k <= n_red && (!max_orig.is_finite() || max_orig > 1e-9) {
        // Fallback: retry pure 0-ULP unaligned 106-bit `Dd -> f64` slopes in case coupled
        // multi-row ULP alignment shifts degraded ball-boundary KKT accuracy.
        if let Some(early) = st.run_dd_single_pass(false, &mut ran_dd, &mut max_orig)? {
            return Ok(early);
        }
    }

    if !max_orig.is_finite() || max_orig > 1e-9 {
        return Err(format!(
            "Critical-region ball KKT residual {max_orig:.3e} exceeds 1e-9 after EFT-IR polish"
        ));
    }
    if st.ws.strict_radius_cut {
        if let Some(ref ctx) = st.export_ctx {
            if *ctx.radius < ctx.r_cut || *ctx.r_lower_64 < ctx.r_cut {
                return Err(format!(
                    "Post-polish certified radius (r={:.3e}, r_lo={:.3e}) renders r_cut={:.1e} ambiguous",
                    *ctx.radius, *ctx.r_lower_64, ctx.r_cut
                ));
            }
        }
    }
    st.sync_radius_lb_flag();
    Ok(PolishExportOutcome::KeepRegion(max_orig))
}

#[allow(clippy::too_many_arguments)]
pub fn polish_region_for_export_with_slack(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &mut CenterVec,
    radius: &mut f64,
    r_lower_64: &mut f64,
    is_radius_lower_bound: &mut bool,
    r_cut: f64,
    known_slack_err: Option<(f64, f64)>,
    ws: &mut KktWorkspace,
) -> Result<PolishExportOutcome, String> {
    ws.tier2.last_const_infeas_kind = None;
    let r_b = if radius.is_finite() && *radius > 0.0 {
        *radius
    } else {
        0.0
    };
    if prob.n_red > 0 {
        if let Some(fast_ub) = try_certified_tier1_export_bound(
            prob,
            sys,
            center,
            *radius,
            *r_lower_64,
            r_cut,
            known_slack_err,
            ws,
        ) {
            if !*is_radius_lower_bound {
                let tol = 5e-7 * (1.0 + radius.abs());
                let shrink_risk = match known_slack_err {
                    Some((s_min, max_err)) => {
                        !max_err.is_finite()
                            || max_err > tol
                            || (s_min.is_finite() && s_min - *radius > tol)
                    }
                    None => sys.row_err_norm[..sys.q_rows]
                        .iter()
                        .any(|&e| !e.is_finite() || e > tol),
                };
                if shrink_risk {
                    *is_radius_lower_bound = true;
                }
            }
            return Ok(PolishExportOutcome::KeepRegion(fast_ub));
        }
    }
    let all_unit = sys_rows_are_unit(prob);
    let rad_ambig = if ws.strict_radius_cut && *r_lower_64 < r_cut {
        true
    } else if prob.n_red == 0
        || (all_unit
            && *radius >= r_cut
            && known_slack_err.is_some_and(|(s_min, max_err)| {
                s_min.is_finite()
                    && max_err.is_finite()
                    && s_min - max_err >= r_cut
                    && max_err <= 1e-4
            }))
    {
        false
    } else {
        is_radius_ambiguous_at_center(all_unit, sys, center, *radius, r_b, r_cut)
    };
    let k = sys.active_ineq.len();
    if rad_ambig
        && prob.raw.n_eq == prob.rank_eq
        && !sys.is_mgs_qr()
        && !sys.used_qr_protection
        && !sys.used_eft_ir
        && !sys.used_nullspace
        && !sys.is_degen_dual
        && prob.l_h.is_some()
        && prob.cond_l_h <= 1e4
        && k > 0
        && k <= prob.n_red
    {
        if let Some(fast_ub) =
            try_upgrade_mgs_export_in_place(prob, sys, center, *radius, *r_lower_64, r_cut, ws)
        {
            if !*is_radius_lower_bound {
                let tol = 5e-7 * (1.0 + radius.abs());
                if sys.row_err_norm[..sys.q_rows]
                    .iter()
                    .any(|&e| !e.is_finite() || e > tol)
                {
                    *is_radius_lower_bound = true;
                }
            }
            return Ok(PolishExportOutcome::KeepRegion(fast_ub));
        }
    }
    polish_tier2_and_dd_core(
        prob,
        sys,
        Some(ExportBallCtx {
            center,
            radius,
            r_lower_64,
            is_radius_lower_bound,
            r_cut,
        }),
        &[],
        r_b,
        rad_ambig,
        known_slack_err.map(|(s_min, _)| s_min),
        ws,
    )
}

#[inline]
fn shift_ulp_f64(x: f64, delta: i32) -> f64 {
    if delta == 0 || !x.is_finite() || x.abs() <= 1e-290 {
        return x;
    }
    if x > 0.0 {
        f64::from_bits((x.to_bits() as i64 + delta as i64) as u64)
    } else {
        -f64::from_bits(((-x).to_bits() as i64 - delta as i64) as u64)
    }
}

/// Cold-path ULP intercept bias for extreme-norm active inequalities (`||a_r|| >> 1e9`),
/// shifting `g_z_red` inward by up to 2 ULPs when 53-bit evaluation quantization of `z(theta)`
/// causes a small positive primal residual near `b(theta) = 0`.
#[cold]
fn try_inward_ulp_feasible_bias(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &[f64],
    r_b: f64,
    worst_t: usize,
    cur_max: f64,
    ws: &mut KktWorkspace,
) -> f64 {
    let n_red = prob.n_red;
    if sys.g_z_red.len() != n_red || sys.active_ineq.is_empty() {
        return cur_max;
    }
    let saved_g = sys.g_z_red.clone();
    let mut best = cur_max;
    let mut best_g = saved_g.clone();
    for &idx in &sys.active_ineq.clone() {
        let a_row = &prob.a_ineq[idx * n_red..(idx + 1) * n_red];
        let max_a = a_row.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        if max_a < 1e8 {
            continue;
        }
        for step in 1..=3i32 {
            sys.g_z_red.copy_from_slice(&saved_g);
            for j in 0..n_red {
                let aj = a_row[j];
                if aj.abs() >= 0.25 * max_a {
                    let dir = if aj > 0.0 { -step } else { step };
                    sys.g_z_red[j] = shift_ulp_f64(saved_g[j], dir);
                }
            }
            let c_val = check_orig_center_and_probes(prob, sys, center, r_b, worst_t, ws);
            let b_val = eval_ball_metrics_5(prob, sys, center, r_b, ws)
                .map_or(f64::INFINITY, |m| m.ball_max);
            let cand = max_fail_closed(c_val, b_val);
            if cand < best {
                best = cand;
                best_g.copy_from_slice(&sys.g_z_red);
                if best <= 1e-9 {
                    sys.g_z_red.copy_from_slice(&best_g);
                    return best;
                }
            }
        }
    }
    sys.g_z_red.copy_from_slice(&best_g);
    best
}

pub fn polish_region_law_ball(
    prob: &NormalizedProblem<'_>,
    sys: &mut KktSystem,
    center: &[f64],
    r_ball: f64,
    ws: &mut KktWorkspace,
) -> Result<f64, String> {
    let r_b = if r_ball.is_finite() && r_ball > 0.0 {
        r_ball
    } else {
        0.0
    };
    match polish_tier2_and_dd_core(prob, sys, None, center, r_b, false, None, ws)? {
        PolishExportOutcome::KeepRegion(max_orig) => Ok(max_orig),
        other => Err(format!(
            "unexpected non-keep outcome in fixed-ball polish: {other:?}"
        )),
    }
}

pub(crate) fn tighten_cheb_r_upper_slices(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q: usize,
    p: usize,
    cheb: &mut ChebLpResult,
) {
    if cheb.status != ChebStatus::Optimal
        || !cheb.radius.is_finite()
        || cheb.r_upper_64 - cheb.radius <= 1e-8
    {
        return;
    }
    let d = p + 1;
    if cheb.active_rows.len() != d {
        return;
    }
    let mut b_mat = vec![0.0f64; d * d];
    stack_or_heap_f64!(an_slice, d, 33);
    for (col, &r_idx) in cheb.active_rows.iter().enumerate() {
        if r_idx >= q {
            return;
        }
        let row = &a_rows[r_idx * p..(r_idx + 1) * p];
        let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm <= 0.0 {
            return;
        }
        an_slice[col] = nrm;
        for j in 0..p {
            b_mat[j * d + col] = row[j];
        }
        b_mat[p * d + col] = nrm;
    }
    let mut rhs = vec![0.0f64; d];
    rhs[p] = 1.0;
    let mut y_b = vec![0.0f64; d];
    let solved = if let Ok(solver) = RowEquilibratedKktSolver::factor(&b_mat, d) {
        solver.solve_with_eft_ir(&rhs, &mut y_b, 6).is_ok()
    } else {
        let qr = pivoted_qr(&b_mat, d, d, 1e-14);
        qr.rank == d && qr_solve_ls(&qr, &rhs, &mut y_b).is_ok()
    };
    if !solved || y_b.iter().any(|&v| !v.is_finite() || v < -1e-6) {
        return;
    }

    let mut sp_a = Vec::with_capacity(d * p);
    let (mut sp_b, mut sp_n, mut sp_e, mut sp_y) = (
        Vec::with_capacity(d),
        Vec::with_capacity(d),
        Vec::with_capacity(d),
        Vec::with_capacity(d),
    );
    for (col, &r_idx) in cheb.active_rows.iter().enumerate() {
        let yc = y_b[col].max(0.0);
        if yc > 0.0 {
            sp_a.extend_from_slice(&a_rows[r_idx * p..(r_idx + 1) * p]);
            sp_b.push(b_rhs[r_idx]);
            sp_n.push(an_slice[col]);
            sp_e.push(row_err_norm[r_idx]);
            sp_y.push(yc);
        }
    }
    if sp_y.is_empty() {
        return;
    }
    if let Some(r_tight) = cert_below_from_y_f64(&sp_a, &sp_b, &sp_n, &sp_e, sp_y.len(), p, &sp_y) {
        if r_tight < cheb.r_upper_64 {
            cheb.r_upper_64 = r_tight;
            if cheb.dual_y.len() != q {
                cheb.dual_y.resize(q, 0.0);
            }
            cheb.dual_y.fill(0.0);
            for (col, &r_idx) in cheb.active_rows.iter().enumerate() {
                cheb.dual_y[r_idx] = y_b[col].max(0.0);
            }
        }
    }
}

#[cfg(test)]
mod polish_cert_tests {
    use super::*;
    use crate::kkt::{evaluate_active_set, KktEvalResult};
    use crate::prof::PhaseProfiler;
    use crate::tests::make_raw;
    use empqp_core::types::{ActiveSetKey, SolveSettings, SolveStatus};

    fn eval_exact_eft_and_orig(
        prob: &NormalizedProblem<'_>,
        sys: &KktSystem,
        center: &[f64],
        r_b: f64,
        ws: &mut KktWorkspace,
    ) -> (BallMetrics5, f64) {
        let p = prob.p_eff;
        let mut th_o = vec![0.0f64; prob.p_orig];
        prob.theta_norm_to_orig(center, &mut th_o);
        let mut lin_c_inf = 0.0f64;
        for i in 0..prob.n_orig {
            let ci = prob.raw.f[i]
                + eft_dot_value(
                    &prob.raw.f_th[i * prob.p_orig..(i + 1) * prob.p_orig],
                    &th_o,
                );
            lin_c_inf = lin_c_inf.max(ci.abs());
        }
        let (s_d_ball, s_d_min, s_p_ball, s_p_min) = {
            let pre = &*ws.pre;
            let s_d_c = 1.0 + pre.raw_h_inf + lin_c_inf;
            let s_d_ball = s_d_c + r_b * pre.fth_s_inf;
            let s_d_min = (s_d_c - r_b * pre.fth_s_inf).max(1.0 + pre.raw_h_inf);

            let mut rhs_c_inf = 0.0f64;
            for i in 0..prob.raw.m {
                let ri = prob.raw.b[i]
                    + eft_dot_value(
                        &prob.raw.b_th[i * prob.p_orig..(i + 1) * prob.p_orig],
                        &th_o,
                    );
                rhs_c_inf = rhs_c_inf.max(ri.abs());
            }
            let s_p_c = 1.0 + rhs_c_inf;
            let s_p_ball = s_p_c + r_b * pre.bth_s_inf;
            let s_p_min = (s_p_c - r_b * pre.bth_s_inf).max(1.0);
            (s_d_ball, s_d_min, s_p_ball, s_p_min)
        };

        let eft_m = eval_ball_metrics_5_eft(
            prob, sys, center, r_b, s_d_ball, s_d_min, s_p_ball, s_p_min, 0, ws,
        );
        let mut max_orig = ws.check_orig_kkt_at(prob, sys, center);
        let mut probe = center.to_vec();
        for t in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                probe.copy_from_slice(center);
                probe[t] = (center[t] + sgn * r_b).clamp(-1.0, 1.0);
                max_orig = max_orig.max(ws.check_orig_kkt_at(prob, sys, &probe));
            }
        }
        if p >= 2 {
            let diag_step = r_b / (p as f64).sqrt();
            for mask in 0..(1usize << p.min(4)) {
                probe.copy_from_slice(center);
                for t in 0..p.min(4) {
                    let sgn = if ((mask >> t) & 1) == 0 { 1.0 } else { -1.0 };
                    probe[t] = (center[t] + sgn * diag_step).clamp(-1.0, 1.0);
                }
                max_orig = max_orig.max(ws.check_orig_kkt_at(prob, sys, &probe));
            }
        }
        (eft_m, max_orig)
    }

    #[test]
    fn test_fast_tier1_export_bound_soundness_and_scale_rejection() {
        // 1. Multi-region non-trivial mpQP: audit every feasible active set and verify fast_ub
        //    upper-bounds both eval_ball_metrics_5_eft and verify_kkt_orig_ws across the ball.
        let raw_multi = make_raw(
            4,
            10,
            3,
            vec![
                4.0, 0.6, -0.3, 0.2, 0.6, 3.5, 0.4, -0.2, -0.3, 0.4, 5.0, 0.5, 0.2, -0.2, 0.5, 3.0,
            ],
            vec![0.3, -0.4, 0.2, -0.1],
            vec![
                1.2, -0.5, 0.3, -0.4, 1.5, -0.2, 0.7, 0.3, 1.4, -0.2, 0.6, -1.1,
            ],
            vec![
                1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
                1.0, 1.0, 0.5, -0.5, -0.8, 0.6, 1.1, 0.9,
            ],
            vec![0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.6, 0.7],
            vec![
                0.2, -0.1, 0.0, -0.1, 0.2, 0.1, 0.0, 0.15, -0.2, 0.1, 0.0, 0.2, -0.15, 0.1, 0.1,
                0.2, -0.1, -0.1, 0.1, 0.2, -0.15, -0.2, 0.05, 0.1, 0.3, -0.2, 0.1, -0.1, 0.25,
                -0.2,
            ],
            vec![-2.0, -2.0, -2.0],
            vec![2.0, 2.0, 2.0],
        );
        let sol = crate::solve_with_settings(&raw_multi, &SolveSettings::with_min_radius(1e-6));
        assert_eq!(sol.status, SolveStatus::Solved);
        assert!(sol.n_regions >= 15);
        let rep = empqp_verify::verify_solution(&raw_multi, &sol);
        assert!(rep.passed && rep.max_kkt_err <= 1e-9);

        let prob = NormalizedProblem::from_raw(&raw_multi).unwrap();
        let mut ws = KktWorkspace::new(&prob);
        let mut prof = PhaseProfiler::new();
        let r_cut = 1e-6;
        let mut certified_count = 0usize;
        for bits in 0u64..(1u64 << prob.m_ineq) {
            if bits.count_ones() as usize > prob.n_red {
                continue;
            }
            let key = ActiveSetKey::U64(bits);
            let KktEvalResult::Evaluated { sys, cheb, .. } =
                evaluate_active_set(&prob, &key, r_cut, &mut ws, &mut prof, false)
            else {
                continue;
            };
            if cheb.status != ChebStatus::Optimal || cheb.radius < r_cut {
                continue;
            }
            let se = min_slack_and_max_err_on_sys(sys_rows_are_unit(&prob), &sys, &cheb.center);
            let r_nom = cheb.radius.min(se.0);
            if r_nom < r_cut {
                continue;
            }
            let ub_some = try_certified_tier1_export_bound(
                &prob,
                &sys,
                &cheb.center,
                r_nom,
                cheb.r_lower_64.min(r_nom),
                r_cut,
                Some(se),
                &mut ws,
            );
            let ub_none = try_certified_tier1_export_bound(
                &prob,
                &sys,
                &cheb.center,
                r_nom,
                cheb.r_lower_64.min(r_nom),
                r_cut,
                None,
                &mut ws,
            );
            assert_eq!(ub_some.is_some(), ub_none.is_some());
            if let Some(ub) = ub_some {
                certified_count += 1;
                assert!(ub <= 5e-10);
                let r_b = r_nom.max(cheb.r_lower_64.min(r_nom));
                let (eft_m, max_orig) =
                    eval_exact_eft_and_orig(&prob, &sys, &cheb.center, r_b, &mut ws);
                assert!(
                    eft_m.fast_max <= ub * 10.0 && eft_m.fast_max <= 1e-9,
                    "eft.fast_max={:.3e} vs ub={:.3e}",
                    eft_m.fast_max,
                    ub
                );
                assert!(
                    max_orig <= ub * 10.0 && max_orig <= 1e-9,
                    "max_orig={:.3e} vs ub={:.3e}",
                    max_orig,
                    ub
                );
            }
            // Ball containment check: inflating radius past s_min with known_slack_err = None MUST be rejected.
            assert!(try_certified_tier1_export_bound(
                &prob,
                &sys,
                &cheb.center,
                se.0 + 1e-4,
                cheb.r_lower_64,
                r_cut,
                None,
                &mut ws,
            )
            .is_none());
        }
        assert!(
            certified_count >= 15,
            "expected fast cert to accept >= 15 clean regions, got {certified_count}"
        );

        // 2. Extreme inactive row scale counterexample A = [[-1e12, 1e12]]: MUST return None!
        let raw_ext = make_raw(
            2,
            1,
            1,
            vec![3.0, 1.1, 1.1, 3.0],
            vec![-4.1, -4.1],
            vec![0.0, 0.0],
            vec![-1e12, 1e12],
            vec![0.0],
            vec![-1e6],
            vec![-1.0],
            vec![1.0],
        );
        let prob_ext = NormalizedProblem::from_raw(&raw_ext).unwrap();
        let mut ws_ext = KktWorkspace::new(&prob_ext);
        let KktEvalResult::Evaluated { sys, cheb, .. } = evaluate_active_set(
            &prob_ext,
            &ActiveSetKey::U64(0),
            1e-7,
            &mut ws_ext,
            &mut prof,
            false,
        ) else {
            panic!("expected Evaluated on unconstrained key");
        };
        assert!(
            try_certified_tier1_export_bound(
                &prob_ext,
                &sys,
                &cheb.center,
                cheb.radius,
                cheb.r_lower_64,
                1e-7,
                None,
                &mut ws_ext,
            )
            .is_none(),
            "extreme-scale row MUST be rejected by fast Tier-1 export cert"
        );

        // 3. Deterministic pseudo-random ill-conditioned Hessian / row / shifted-center sweep:
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for trial in 0..24usize {
            let h_scale = 10.0_f64.powi(((trial % 7) as i32) - 2);
            let a_scale = 10.0_f64.powi((((trial / 2) % 9) as i32) - 2);
            let shift = if trial % 3 == 0 { 1e6 } else { 0.0 };
            let mut h = vec![0.0f64; 9];
            let mut b_factor = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    b_factor[i][j] = next_u();
                }
                b_factor[i][i] += if i == 0 { 2.5 } else { 0.4 };
            }
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = 0.0;
                    for l in 0..3 {
                        s += b_factor[l][i] * b_factor[l][j];
                    }
                    h[i * 3 + j] = s * h_scale;
                }
            }
            let f: Vec<f64> = (0..3).map(|_| next_u() * h_scale).collect();
            let f_th: Vec<f64> = (0..6).map(|_| next_u() * h_scale).collect();
            let a: Vec<f64> = (0..15).map(|_| next_u() * a_scale).collect();
            let b_th: Vec<f64> = (0..10).map(|_| next_u() * a_scale).collect();
            let b: Vec<f64> = (0..5)
                .map(|i| {
                    let cancel = b_th[i * 2] * shift + b_th[i * 2 + 1] * shift;
                    (0.5 + next_u().abs()) * a_scale - cancel
                })
                .collect();
            let raw_t = make_raw(
                3,
                5,
                2,
                h,
                f,
                f_th,
                a,
                b,
                b_th,
                vec![shift - 1.0, shift - 1.0],
                vec![shift + 1.0, shift + 1.0],
            );
            let Ok(prob_t) = NormalizedProblem::from_raw(&raw_t) else {
                continue;
            };
            if prob_t.n_red == 0 {
                continue;
            }
            let mut ws_t = KktWorkspace::new(&prob_t);
            for bits in 0u64..(1u64 << prob_t.m_ineq) {
                if bits.count_ones() as usize > prob_t.n_red {
                    continue;
                }
                let key = ActiveSetKey::U64(bits);
                let KktEvalResult::Evaluated { sys, cheb, .. } =
                    evaluate_active_set(&prob_t, &key, 1e-6, &mut ws_t, &mut prof, false)
                else {
                    continue;
                };
                if cheb.status != ChebStatus::Optimal || cheb.radius < 1e-6 {
                    continue;
                }
                let se =
                    min_slack_and_max_err_on_sys(sys_rows_are_unit(&prob_t), &sys, &cheb.center);
                let r_nom = cheb.radius.min(se.0);
                if let Some(ub) = try_certified_tier1_export_bound(
                    &prob_t,
                    &sys,
                    &cheb.center,
                    r_nom,
                    cheb.r_lower_64.min(r_nom),
                    1e-6,
                    Some(se),
                    &mut ws_t,
                ) {
                    let r_b = r_nom.max(cheb.r_lower_64.min(r_nom));
                    let (eft_m, max_orig) =
                        eval_exact_eft_and_orig(&prob_t, &sys, &cheb.center, r_b, &mut ws_t);
                    assert!(
                        eft_m.fast_max <= ub * 10.0 && eft_m.fast_max <= 1e-9,
                        "trial={trial} bits={bits}: eft={:.3e} vs ub={:.3e}",
                        eft_m.fast_max,
                        ub
                    );
                    assert!(
                        max_orig <= ub * 10.0 && max_orig <= 1e-9,
                        "trial={trial} bits={bits}: orig={:.3e} vs ub={:.3e}",
                        max_orig,
                        ub
                    );
                }
            }
        }
    }

    #[test]
    fn test_fast_tier1_export_bound_diagonal_h_cond_and_extreme_row() {
        // Ill-conditioned diagonal Hessian (`cond_L_H = 1e4`, `cond_H = 1e8`):
        // clean well-scaled constraints must be certified with `fast_ub` upper-bounding
        // exact 106-bit EFT and original-coordinate KKT residuals.
        let raw_clean = make_raw(
            2,
            4,
            2,
            vec![1.0, 0.0, 0.0, 1.0e8],
            vec![0.1, -2.0e4],
            vec![1.0, -0.5, 1.0e4, 0.5e4],
            vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            vec![0.4, 0.4, 0.4, 0.4],
            vec![0.3, 0.1, 0.2, -0.1, 0.1, 0.2, -0.1, 0.2],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw_clean).expect("normalize diag clean");
        let mut ws = KktWorkspace::new(&prob);
        assert!(ws.pre.h_diag_safe);
        let mut prof = PhaseProfiler::new();
        let r_cut = 1e-6;
        let mut accepted = 0usize;
        for bits in 0u64..(1u64 << 4) {
            if bits.count_ones() > 2 {
                continue;
            }
            let key = ActiveSetKey::U64(bits);
            let KktEvalResult::Evaluated { sys, cheb, .. } =
                evaluate_active_set(&prob, &key, r_cut, &mut ws, &mut prof, false)
            else {
                continue;
            };
            if cheb.status != ChebStatus::Optimal || cheb.radius < r_cut {
                continue;
            }
            let se = min_slack_and_max_err_on_sys(sys_rows_are_unit(&prob), &sys, &cheb.center);
            let r_nom = cheb.radius.min(se.0);
            if r_nom < r_cut {
                continue;
            }
            if let Some(ub) = try_certified_tier1_export_bound(
                &prob,
                &sys,
                &cheb.center,
                r_nom,
                cheb.r_lower_64.min(r_nom),
                r_cut,
                Some(se),
                &mut ws,
            ) {
                accepted += 1;
                assert!(ub <= 5e-10, "fast_ub={ub:.3e}");
                let r_b = r_nom.max(cheb.r_lower_64.min(r_nom));
                let (eft_m, max_orig) =
                    eval_exact_eft_and_orig(&prob, &sys, &cheb.center, r_b, &mut ws);
                assert!(
                    eft_m.fast_max <= ub && eft_m.fast_max <= 1e-9,
                    "bits={bits}: eft={:.3e} > ub={:.3e}",
                    eft_m.fast_max,
                    ub
                );
                assert!(
                    max_orig <= ub && max_orig <= 1e-9,
                    "bits={bits}: orig={:.3e} > ub={:.3e}",
                    max_orig,
                    ub
                );
            }
        }
        assert!(
            accepted >= 2,
            "expected diagonal-H zero-amp bound to certify regions at cond_L_H=1e4, got {accepted}"
        );

        // Extreme cancellation row `A = [[-1e12, 1e12]]` on the same ill-conditioned diagonal H
        // MUST still be rejected by `try_certified_tier1_export_bound`.
        let raw_ext = make_raw(
            2,
            1,
            1,
            vec![1.0, 0.0, 0.0, 1.0e8],
            vec![-1.0, -1.0e8],
            vec![-0.25, -0.25e8],
            vec![-1.0e12, 1.0e12],
            vec![1.0],
            vec![0.0],
            vec![-1.0],
            vec![1.0],
        );
        let prob_ext = NormalizedProblem::from_raw(&raw_ext).expect("normalize diag extreme");
        let mut ws_ext = KktWorkspace::new(&prob_ext);
        assert!(ws_ext.pre.h_diag_safe);
        for bits in [0u64, 1u64] {
            let key = ActiveSetKey::U64(bits);
            if let KktEvalResult::Evaluated { sys, cheb, .. } =
                evaluate_active_set(&prob_ext, &key, r_cut, &mut ws_ext, &mut prof, false)
            {
                if cheb.status == ChebStatus::Optimal && cheb.radius >= r_cut {
                    let se = min_slack_and_max_err_on_sys(
                        sys_rows_are_unit(&prob_ext),
                        &sys,
                        &cheb.center,
                    );
                    let r_nom = cheb.radius.min(se.0);
                    if r_nom >= r_cut {
                        let ub = try_certified_tier1_export_bound(
                            &prob_ext,
                            &sys,
                            &cheb.center,
                            r_nom,
                            cheb.r_lower_64.min(r_nom),
                            r_cut,
                            Some(se),
                            &mut ws_ext,
                        );
                        assert!(
                            ub.is_none(),
                            "extreme row A=[[-1e12, 1e12]] bits={bits} must be rejected, got {ub:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_orig_eq_ball_early_keep_catches_perp_violation_and_blocks_ill_cond_or_lam_rec() {
        // Regression: 2D parameter equality-constrained QP (`z0 + z1 = theta_0`).
        // 1) A perturbed law that is exact at `center` and along axis 0 (`worst_t=0`) yet violates
        //    original stationarity/inequality/equality along perpendicular axis 1 MUST be rejected.
        // 2) `red_dual_sens_base = INFINITY` (`used_lam_rec == true`) MUST fail closed to `None`.
        // 3) Ill-conditioned `A_eq` (`eq_qr_rcond < 1e-10`) MUST fail closed to `None`.
        let mut raw = make_raw(
            2,
            2,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0],
            vec![-1.0, 0.0, 0.0, -1.0],
            vec![1.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.5],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        raw.n_eq = 1;
        raw.eq = vec![0];
        let mut prob = NormalizedProblem::from_raw(&raw).expect("normalize eq QP");
        let mut ws = KktWorkspace::new(&prob);
        let mut prof = PhaseProfiler::new();
        let key = ActiveSetKey::U64(0);
        let KktEvalResult::Evaluated { sys, cheb, .. } =
            evaluate_active_set(&prob, &key, 1e-6, &mut ws, &mut prof, false)
        else {
            panic!("expected Evaluated");
        };
        // Clean system passes full-ball early-keep check.
        assert!(verify_orig_eq_ball_early_keep(
            &prob,
            &sys,
            &cheb.center,
            cheb.radius,
            0,
            0.0,
            &ws,
        )
        .is_some());
        // `red_dual_sens_base = INFINITY` (`used_lam_rec == true`) MUST fail closed.
        assert!(verify_orig_eq_ball_early_keep(
            &prob,
            &sys,
            &cheb.center,
            cheb.radius,
            0,
            f64::INFINITY,
            &ws,
        )
        .is_none());
        // Perturb `z0_th` along perpendicular axis 1 (`t = 1`) only: center (`theta_1 == 0`) and
        // `+-e_0` (`worst_t = 0`) still satisfy `A_eq z = b_eq` to 0.0, yet axis 1 violates the
        // equality constraint on `B(center, r_b)` -> full-ball Cauchy-Schwarz MUST return `None`.
        prob.z0_th[1] += 1e-3;
        assert!(
            verify_orig_eq_ball_early_keep(&prob, &sys, &cheb.center, cheb.radius, 0, 0.0, &ws)
                .is_none(),
            "perpendicular equality violation must be caught by full-ball Cauchy-Schwarz check"
        );

        // Ill-conditioned equality rows (`eq_qr_rcond < 1e-10`) MUST fail closed.
        let mut raw_ill = make_raw(
            3,
            3,
            1,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![-1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0, 1e-11, 0.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.5],
            vec![0.0, 0.0, 0.0],
            vec![-1.0],
            vec![1.0],
        );
        raw_ill.n_eq = 2;
        raw_ill.eq = vec![0, 1];
        let prob_ill = NormalizedProblem::from_raw(&raw_ill).expect("normalize ill eq QP");
        assert_eq!(prob_ill.rank_eq, 2);
        let mut ws_ill = KktWorkspace::new(&prob_ill);
        assert!(
            ws_ill
                .pre
                .eq
                .as_ref()
                .is_some_and(|eq| eq.eq_qr_rcond < 1e-10),
            "expected eq_qr_rcond < 1e-10"
        );
        let key_ill = ActiveSetKey::U64(0);
        if let KktEvalResult::Evaluated {
            sys: sys_ill,
            cheb: cheb_ill,
            ..
        } = evaluate_active_set(&prob_ill, &key_ill, 1e-6, &mut ws_ill, &mut prof, false)
        {
            assert!(
                verify_orig_eq_ball_early_keep(
                    &prob_ill,
                    &sys_ill,
                    &cheb_ill.center,
                    cheb_ill.radius,
                    0,
                    0.0,
                    &ws_ill,
                )
                .is_none(),
                "ill-conditioned A_eq (eq_qr_rcond < 1e-10) must fail closed"
            );
        }
    }
}
