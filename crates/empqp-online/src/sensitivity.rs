//! Canonical online KKT primal sensitivity (`dz*/dtheta`) for active-set QP, degenerate PSD-QP,
//! and pure mpLP solutions (`empqp-online`).
//!
//! # Architectural Boundary
//! Computes exact `n x p` row-major primal Jacobians `F_z = dz*/dtheta` directly from an
//! [`MpqpRaw`] problem, query parameter `theta`, canonical optimal primal point `z_star`, and
//! active inequality set `active_ineq`. Handles degenerate PSD QPs and pure mpLPs by identifying
//! secondary active constraints `A_0` on the flat optimal face `ker([H; A_+])` and enforcing the
//! canonical minimum-Euclidean-norm projection `N^T dz* = 0`.

#![forbid(unsafe_code)]

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_affine_eval, eft_dot_value};
use empqp_core::linalg::{jacobi_svd, pivoted_qr, svd_solve_min_norm, RowEquilibratedKktSolver};
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::types::MpqpRaw;

use crate::solver::safe_l2_norm;

/// Select a linearly independent subset of constraint rows (preserving priority order) via
/// unit-row-normalized column-pivoted Householder QR.
fn select_independent_constraint_rows(raw: &MpqpRaw, candidates: &[usize]) -> Vec<usize> {
    let n = raw.n;
    let mut indep: Vec<usize> = Vec::with_capacity(candidates.len().min(n));
    let mut normed_cols: Vec<f64> = Vec::new();
    for &r in candidates {
        if indep.len() >= n || r >= raw.m {
            break;
        }
        let row = &raw.a[r * n..(r + 1) * n];
        let nrm = row.iter().fold(0.0f64, |acc, &v| fmadd(v, v, acc)).sqrt();
        if !nrm.is_finite() || nrm <= 1e-14 {
            continue;
        }
        let inv = 1.0 / nrm;
        let k_try = indep.len() + 1;
        let mut at = vec![0.0f64; n * k_try];
        for c in 0..indep.len() {
            for i in 0..n {
                at[i * k_try + c] = normed_cols[c * n + i];
            }
        }
        for i in 0..n {
            at[i * k_try + indep.len()] = row[i] * inv;
        }
        if k_try == 1 || pivoted_qr(&at, n, k_try, 1e-12).rank == k_try {
            indep.push(r);
            for &v in row {
                normed_cols.push(v * inv);
            }
        }
    }
    indep
}

/// Identify secondary active inequalities `A_0` (zero primary multiplier, strictly positive
/// secondary minimum-norm multiplier `mu > 0`) on the flat optimal face `ker([H; A_+])` of
/// degenerate PSD QPs and pure mpLPs.
pub fn identify_secondary_min_norm_rows(
    raw: &MpqpRaw,
    theta: &[f64],
    z_star: &[f64],
    primary_rows: &[usize],
    q_sec: &[f64],
    d_sec: usize,
) -> Vec<usize> {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    if d_sec == 0 || m == 0 || z_star.len() != n || theta.len() != p {
        return Vec::new();
    }
    let mut q_z = vec![0.0f64; d_sec];
    for c in 0..d_sec {
        let mut s = 0.0f64;
        for i in 0..n {
            s = fmadd(q_sec[i * d_sec + c], z_star[i], s);
        }
        q_z[c] = s;
    }
    let q_z_norm = safe_l2_norm(&q_z);
    let z_norm = safe_l2_norm(z_star);
    if !q_z_norm.is_finite() || q_z_norm <= 1e-11 * (1.0 + z_norm) {
        return Vec::new();
    }
    let q_hat: Vec<f64> = q_z.iter().map(|&v| v / q_z_norm).collect();
    if !q_hat.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }

    let z_inf = z_star.iter().fold(1.0f64, |acc, &v| acc.max(v.abs()));
    let mut cand_rows: Vec<usize> = Vec::new();
    let mut cand_vhat: Vec<f64> = Vec::new();
    let mut v_tmp = vec![0.0f64; d_sec];

    for r in 0..m {
        if primary_rows.binary_search(&r).is_ok() {
            continue;
        }
        let a_row = &raw.a[r * n..(r + 1) * n];
        let a_nrm = safe_l2_norm(a_row);
        if !a_nrm.is_finite() || a_nrm <= 1e-14 {
            continue;
        }
        let rhs_r = eft_affine_eval(raw.b[r], &raw.b_th[r * p..(r + 1) * p], theta);
        let az_r = eft_dot_value(a_row, z_star);
        let row_scale = 1.0 + rhs_r.abs() + a_nrm * z_inf;
        if (rhs_r - az_r).abs() > 1e-7 * row_scale {
            continue;
        }
        for c in 0..d_sec {
            let mut s = 0.0f64;
            for i in 0..n {
                s = fmadd(q_sec[i * d_sec + c], a_row[i], s);
            }
            v_tmp[c] = s;
        }
        let vn = safe_l2_norm(&v_tmp);
        if !vn.is_finite() || vn <= 1e-11 * a_nrm {
            continue;
        }
        let inv_vn = 1.0 / vn;
        for vc in &mut v_tmp {
            *vc = if inv_vn.is_finite() {
                *vc * inv_vn
            } else {
                *vc / vn
            };
        }
        if !v_tmp.iter().all(|v| v.is_finite()) {
            continue;
        }
        // Deduplicate positive-collinear cone generators (`v_i · v_j >= 1 - 1e-11`) while
        // preserving opposite-direction rays (`v_i · v_j ~ -1`).
        let mut is_dup = false;
        for prev in 0..cand_rows.len() {
            let prev_v = &cand_vhat[prev * d_sec..(prev + 1) * d_sec];
            let mut dot = 0.0f64;
            for c in 0..d_sec {
                dot = fmadd(prev_v[c], v_tmp[c], dot);
            }
            if dot >= 1.0 - 1e-11 {
                is_dup = true;
                break;
            }
        }
        if is_dup {
            continue;
        }
        cand_rows.push(r);
        cand_vhat.extend_from_slice(&v_tmp);
    }

    let n_cand = cand_rows.len();
    if n_cand == 0 {
        return Vec::new();
    }

    // Solve scale-invariant `min t` s.t. `|V_hat mu + q_hat|_inf <= t`, `0 <= mu <= big`, `0 <= t <= big`.
    let nv = n_cand + 1;
    let mut c_obj = vec![0.0f64; nv];
    c_obj[n_cand] = 1.0;
    let big = 1e8_f64;
    let mut lp_a = Vec::with_capacity((2 * d_sec + 2 * nv) * nv);
    let mut lp_b = Vec::with_capacity(2 * d_sec + 2 * nv);
    for q in 0..d_sec {
        for &sgn in &[1.0f64, -1.0f64] {
            for r_i in 0..n_cand {
                lp_a.push(sgn * cand_vhat[r_i * d_sec + q]);
            }
            lp_a.push(-1.0);
            lp_b.push(-sgn * q_hat[q]);
        }
    }
    for col in 0..nv {
        for &(sgn, bound) in &[(-1.0f64, 0.0f64), (1.0f64, big)] {
            for j in 0..nv {
                lp_a.push(if j == col { sgn } else { 0.0 });
            }
            lp_b.push(bound);
        }
    }
    let mut lp = DualSimplexLp::empty();
    lp.reset_in_place(nv, &c_obj, &lp_a, &lp_b);
    lp.set_max_iters(nv.saturating_mul(32).clamp(256, 4096));
    let cert = lp.solve();
    if cert.status != LpStatus::Optimal || !cert.objective.is_finite() || cert.objective > 1e-6 {
        return Vec::new();
    }

    let mu_tol = 1e-10_f64;
    let mut ranked: Vec<(f64, usize)> = (0..n_cand)
        .filter_map(|idx| {
            let mu = cert.x[idx];
            (mu.is_finite() && mu > mu_tol).then_some((mu, idx))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Keep an independent basis of secondary active rows in `Q_sec` (max `d_sec` rows).
    let mut chosen_rows: Vec<usize> = Vec::with_capacity(d_sec);
    let mut chosen_v: Vec<f64> = Vec::new();
    for &(_, idx) in &ranked {
        if chosen_rows.len() >= d_sec {
            break;
        }
        let k_try = chosen_rows.len() + 1;
        let mut vt = vec![0.0f64; d_sec * k_try];
        for c in 0..chosen_rows.len() {
            for q in 0..d_sec {
                vt[q * k_try + c] = chosen_v[c * d_sec + q];
            }
        }
        for q in 0..d_sec {
            vt[q * k_try + chosen_rows.len()] = cand_vhat[idx * d_sec + q];
        }
        if k_try == 1 || pivoted_qr(&vt, d_sec, k_try, 1e-11).rank == k_try {
            chosen_rows.push(cand_rows[idx]);
            chosen_v.extend_from_slice(&cand_vhat[idx * d_sec..(idx + 1) * d_sec]);
        }
    }
    chosen_rows
}

/// Compute exact canonical KKT primal sensitivity `dz*/dtheta` (`n x p` row-major) from the
/// active inequality set `active_ineq` and canonical optimal primal point `z_star` recorded by
/// `OnlineSolver`, enforcing canonical minimum-Euclidean-norm projection `N^T dz* = 0` and
/// secondary optimal-face active constraints `A_0` for degenerate PSD QPs and pure mpLPs.
pub fn compute_online_kkt_jacobian_from_active(
    raw: &MpqpRaw,
    theta: &[f64],
    z_star: &[f64],
    active_ineq: &[usize],
    fz_out: &mut [f64],
) {
    let (n, p) = (raw.n, raw.p);
    fz_out.fill(0.0);
    if n == 0 || p == 0 {
        return;
    }

    // 1. Collect primary active rows `A_+ = eq U active_ineq`.
    let mut primary_rows: Vec<usize> = Vec::with_capacity(raw.eq.len() + active_ineq.len());
    for &eq_r in &raw.eq {
        let r = eq_r as usize;
        if r < raw.m {
            primary_rows.push(r);
        }
    }
    for &act_r in active_ineq {
        if act_r < raw.m {
            primary_rows.push(act_r);
        }
    }
    primary_rows.sort_unstable();
    primary_rows.dedup();

    // 2. Inspect nullspace `Q_sec = ker([H; A_+])` to recover secondary active constraints `A_0`
    //    whenever `z_star` lies on a flat optimal face of a degenerate PSD QP or pure mpLP.
    let m_plus_rows = n + primary_rows.len();
    let mut m_plus = vec![0.0f64; m_plus_rows * n];
    for i in 0..n {
        for j in 0..n {
            m_plus[i * n + j] = raw.h_sym(i, j);
        }
    }
    for (ri, &r) in primary_rows.iter().enumerate() {
        m_plus[(n + ri) * n..(n + ri + 1) * n].copy_from_slice(&raw.a[r * n..(r + 1) * n]);
    }
    let svd_plus = jacobi_svd(&m_plus, m_plus_rows, n);
    let s0_plus = svd_plus.s.first().copied().unwrap_or(0.0);
    let r_plus = if s0_plus <= 1e-14 {
        0
    } else {
        svd_plus
            .s
            .iter()
            .filter(|&&sv| sv > 1e-11 * s0_plus)
            .count()
    };
    let d_sec = n - r_plus;

    let mut combined_rows = primary_rows.clone();
    if d_sec > 0 {
        let mut q_sec = vec![0.0f64; n * d_sec];
        for i in 0..n {
            for c in 0..d_sec {
                q_sec[i * d_sec + c] = svd_plus.v[i * n + (r_plus + c)];
            }
        }
        let sec_rows =
            identify_secondary_min_norm_rows(raw, theta, z_star, &primary_rows, &q_sec, d_sec);
        combined_rows.extend_from_slice(&sec_rows);
    }

    // 3. Extract a full-row-rank active basis `A_indep` (prioritizing `A_+` over `A_0`).
    let indep_rows = select_independent_constraint_rows(raw, &combined_rows);
    let k = indep_rows.len();

    // 4. Compute orthonormal range/nullspace split `(U, N)` of `[H; A_indep]` so `z_dot = U y_dot`
    //    strictly enforces canonical minimum-Euclidean-norm projection `N^T z_dot = 0`.
    let m_rows = n + k;
    let mut m_mat = vec![0.0f64; m_rows * n];
    for i in 0..n {
        for j in 0..n {
            m_mat[i * n + j] = raw.h_sym(i, j);
        }
    }
    for (ri, &r) in indep_rows.iter().enumerate() {
        m_mat[(n + ri) * n..(n + ri + 1) * n].copy_from_slice(&raw.a[r * n..(r + 1) * n]);
    }
    let svd_m = jacobi_svd(&m_mat, m_rows, n);
    let s0 = svd_m.s.first().copied().unwrap_or(0.0);
    let r_u = if s0 <= 1e-14 {
        0
    } else {
        svd_m.s.iter().filter(|&&sv| sv > 1e-11 * s0).count()
    };
    if r_u == 0 {
        return;
    }

    let mut u_mat = vec![0.0f64; n * r_u];
    for i in 0..n {
        for c in 0..r_u {
            u_mat[i * r_u + c] = svd_m.v[i * n + c];
        }
    }

    // 5. Assemble reduced non-singular saddle matrix `K_U = [U^T H U, (A_indep U)^T; A_indep U, 0]`.
    let d_u = r_u + k;
    let mut hu_tmp = vec![0.0f64; n * r_u];
    for i in 0..n {
        for c in 0..r_u {
            let mut s = 0.0f64;
            for l in 0..n {
                s = fmadd(raw.h_sym(i, l), u_mat[l * r_u + c], s);
            }
            hu_tmp[i * r_u + c] = s;
        }
    }
    let mut kkt_u = vec![0.0f64; d_u * d_u];
    for i in 0..r_u {
        for j in 0..r_u {
            let mut s = 0.0f64;
            for l in 0..n {
                s = fmadd(u_mat[l * r_u + i], hu_tmp[l * r_u + j], s);
            }
            kkt_u[i * d_u + j] = s;
        }
    }
    for i in 0..r_u {
        for j in (i + 1)..r_u {
            let sym = 0.5 * (kkt_u[i * d_u + j] + kkt_u[j * d_u + i]);
            kkt_u[i * d_u + j] = sym;
            kkt_u[j * d_u + i] = sym;
        }
    }
    for (ri, &row_idx) in indep_rows.iter().enumerate() {
        let a_row = &raw.a[row_idx * n..(row_idx + 1) * n];
        for c in 0..r_u {
            let mut s = 0.0f64;
            for l in 0..n {
                s = fmadd(a_row[l], u_mat[l * r_u + c], s);
            }
            kkt_u[c * d_u + (r_u + ri)] = s;
            kkt_u[(r_u + ri) * d_u + c] = s;
        }
    }

    let solver_opt = RowEquilibratedKktSolver::factor(&kkt_u, d_u).ok();
    let mut svd_u_opt = if solver_opt.is_none() {
        Some(jacobi_svd(&kkt_u, d_u, d_u))
    } else {
        None
    };

    let mut rhs = vec![0.0f64; d_u];
    let mut col_sol = vec![0.0f64; d_u];
    let mut dz_col = vec![0.0f64; n];
    for j in 0..p {
        for c in 0..r_u {
            let mut s = 0.0f64;
            for i in 0..n {
                s = fmadd(u_mat[i * r_u + c], raw.f_th[i * p + j], s);
            }
            rhs[c] = -s;
        }
        for (ri, &row_idx) in indep_rows.iter().enumerate() {
            rhs[r_u + ri] = raw.b_th[row_idx * p + j];
        }
        let solved_direct = solver_opt.as_ref().is_some_and(|solver| {
            solver
                .solve_with_eft_ir(&rhs, &mut col_sol, 4)
                .is_ok_and(|res| res.converged)
                && col_sol[..r_u].iter().all(|v| v.is_finite())
        });
        if !solved_direct {
            let svd_u = svd_u_opt.get_or_insert_with(|| jacobi_svd(&kkt_u, d_u, d_u));
            let _ = svd_solve_min_norm(svd_u, &rhs, 1e-12, &mut col_sol);
        }
        if col_sol[..r_u].iter().all(|v| v.is_finite()) {
            let mut all_finite = true;
            for i in 0..n {
                let mut s = 0.0f64;
                for c in 0..r_u {
                    s = fmadd(u_mat[i * r_u + c], col_sol[c], s);
                }
                if !s.is_finite() {
                    all_finite = false;
                    break;
                }
                dz_col[i] = s;
            }
            if all_finite {
                for i in 0..n {
                    fz_out[i * p + j] = dz_col[i];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_1_SQRT_2;

    use empqp_core::types::{MpqpRaw, ProblemClass};

    use super::{compute_online_kkt_jacobian_from_active, identify_secondary_min_norm_rows};
    use crate::{OnlineSolver, OnlineStatus};

    fn central_fd_jacobian(solver: &OnlineSolver, theta: &[f64], eps: f64) -> Vec<f64> {
        let (n, p) = (solver.raw().n, solver.raw().p);
        let mut fd = vec![0.0f64; n * p];
        let mut tp = theta.to_vec();
        let mut tm = theta.to_vec();
        for j in 0..p {
            tp.copy_from_slice(theta);
            tm.copy_from_slice(theta);
            tp[j] += eps;
            tm[j] -= eps;
            let sp = solver.solve_at(&tp);
            let sm = solver.solve_at(&tm);
            assert_eq!(sp.status, OnlineStatus::Optimal);
            assert_eq!(sm.status, OnlineStatus::Optimal);
            for i in 0..n {
                fd[i * p + j] = (sp.z[i] - sm.z[i]) / (2.0 * eps);
            }
        }
        fd
    }

    #[test]
    fn test_degenerate_psd_qp_secondary_rows_and_jacobian_fd() {
        // 3D degenerate PSD QP (`H = diag(1, 0, 0)`):
        //   min 0.5 z0^2 - th0 * z0
        //   s.t. z0 + z1 <= -1.0 + th1, -10 <= z0, z1, z2 <= 10.
        let mut b_th = vec![0.0; 14];
        b_th[1] = 1.0;
        let raw = MpqpRaw {
            n: 3,
            m: 7,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            f: vec![0.0; 3],
            f_th: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            a: vec![
                1.0, 1.0, 0.0, // row 0: z0 + z1 <= -1 + th1
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, -1.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
            ],
            b: vec![-1.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            b_th,
            thmin: vec![-2.0, -2.0],
            thmax: vec![2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let solver = OnlineSolver::from_raw(&raw).expect("build PSD OnlineSolver");
        assert_eq!(solver.problem_class(), ProblemClass::PositiveSemidefiniteQp);

        // `ker(H) = span{e_1, e_2}` (`3 x 2` row-major orthonormal basis).
        let q_sec = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let cases: [([f64; 2], &[usize], [f64; 6]); 2] = [
            // Secondary active row 0 (`z0* = 0.2, z1* = -1.5, z2* = 0`).
            ([0.2, -0.3], &[0], [1.0, 0.0, -1.0, 1.0, 0.0, 0.0]),
            // Strictly interior flat face (`z0* = -0.8, z1* = 0, z2* = 0`).
            ([-0.8, 0.8], &[], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ];

        for (th, expected_sec, expected_fz) in cases {
            let sol = solver.solve_at(&th);
            assert_eq!(sol.status, OnlineStatus::Optimal);

            let sec = identify_secondary_min_norm_rows(&raw, &th, &sol.z, &[], &q_sec, 2);
            assert_eq!(sec.as_slice(), expected_sec);

            let mut fz_direct = [0.0f64; 6];
            compute_online_kkt_jacobian_from_active(&raw, &th, &sol.z, &[], &mut fz_direct);

            let mut fz_method = [0.0f64; 6];
            solver.compute_kkt_jacobian(&th, &sol.z, &sol.active_set, &mut fz_method);

            let fd = central_fd_jacobian(&solver, &th, 1e-6);
            for idx in 0..6 {
                assert!(
                    (fz_direct[idx] - expected_fz[idx]).abs() < 1e-10,
                    "PSD direct Jacobian mismatch at th={th:?}, idx={idx}: got {}, exp {}",
                    fz_direct[idx],
                    expected_fz[idx]
                );
                assert!(
                    (fz_method[idx] - expected_fz[idx]).abs() < 1e-10,
                    "PSD method Jacobian mismatch at th={th:?}, idx={idx}: got {}, exp {}",
                    fz_method[idx],
                    expected_fz[idx]
                );
                assert!(
                    (fz_direct[idx] - fd[idx]).abs() < 1e-7,
                    "PSD central-FD mismatch at th={th:?}, idx={idx}: got {}, fd {}",
                    fz_direct[idx],
                    fd[idx]
                );
            }
        }
    }

    #[test]
    fn test_pure_mplp_secondary_rows_and_jacobian_fd() {
        // 2D pure mpLP (`H = 0`):
        //   min -z0 - z1
        //   s.t. z0 + z1 <= 1.0 + th1 (primary active, lambda = 1)
        //        -z0 <= -0.8 - th0    (secondary active when 0.8 + th0 > 0.5 + 0.5*th1)
        //        -z1 <= 5.0, z0 <= 5.0, z1 <= 5.0.
        let raw = MpqpRaw {
            n: 2,
            m: 5,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![0.0; 4],
            f: vec![-1.0, -1.0],
            f_th: vec![0.0; 4],
            a: vec![
                1.0, 1.0, // row 0: z0 + z1 <= 1.0 + th1
                -1.0, 0.0, // row 1: -z0 <= -0.8 - th0
                0.0, -1.0, // row 2: -z1 <= 5.0
                1.0, 0.0, // row 3: z0 <= 5.0
                0.0, 1.0, // row 4: z1 <= 5.0
            ],
            b: vec![1.0, -0.8, 5.0, 5.0, 5.0],
            b_th: vec![0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            thmin: vec![-1.0, -0.5],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let solver = OnlineSolver::from_raw(&raw).expect("build mpLP OnlineSolver");
        assert_eq!(solver.problem_class(), ProblemClass::LinearProgram);

        // `ker([0; a_0]) = span{[1, -1] / sqrt(2)}` (`2 x 1` orthonormal basis).
        let q_sec = [FRAC_1_SQRT_2, -FRAC_1_SQRT_2];
        let cases: [([f64; 2], &[usize], [f64; 4]); 2] = [
            // Interior of 1D optimal face (`z* = [0.6, 0.6]`, `F_z = [[0, 0.5], [0, 0.5]]`).
            ([-0.5, 0.2], &[], [0.0, 0.5, 0.0, 0.5]),
            // Pinned by secondary row 1 (`z* = [0.9, 0.1]`, `F_z = [[1, 0], [-1, 1]]`).
            ([0.1, 0.0], &[1], [1.0, 0.0, -1.0, 1.0]),
        ];

        for (th, expected_sec, expected_fz) in cases {
            let sol = solver.solve_at(&th);
            assert_eq!(sol.status, OnlineStatus::Optimal);

            let sec = identify_secondary_min_norm_rows(&raw, &th, &sol.z, &[0], &q_sec, 1);
            assert_eq!(sec.as_slice(), expected_sec);

            let mut fz_direct = [0.0f64; 4];
            compute_online_kkt_jacobian_from_active(&raw, &th, &sol.z, &[0], &mut fz_direct);

            let mut fz_method = [0.0f64; 4];
            solver.compute_kkt_jacobian(&th, &sol.z, &sol.active_set, &mut fz_method);

            let fd = central_fd_jacobian(&solver, &th, 1e-6);
            for idx in 0..4 {
                assert!(
                    (fz_direct[idx] - expected_fz[idx]).abs() < 1e-10,
                    "mpLP direct Jacobian mismatch at th={th:?}, idx={idx}: got {}, exp {}",
                    fz_direct[idx],
                    expected_fz[idx]
                );
                assert!(
                    (fz_method[idx] - expected_fz[idx]).abs() < 1e-10,
                    "mpLP method Jacobian mismatch at th={th:?}, idx={idx}: got {}, exp {}",
                    fz_method[idx],
                    expected_fz[idx]
                );
                assert!(
                    (fz_direct[idx] - fd[idx]).abs() < 1e-7,
                    "mpLP central-FD mismatch at th={th:?}, idx={idx}: got {}, fd {}",
                    fz_direct[idx],
                    fd[idx]
                );
            }
        }
    }
}
