//! Runtime active-set KKT certification for [`SchurQpCore`]: zero-cost ZST-monomorphized
//! cached/uncached Schur verification, Higham fast-then-EFT KKT checks, vertex LU acceleration,
//! cached saddle EFT-IR, equilibrated rescue, and primal-degenerate normal-cone LP recovery.

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::{eft_affine_eval, eft_dot_value};
use empqp_core::linalg::{verify_kkt_orig, RowEquilibratedKktSolver};
use empqp_core::lp::{DualSimplexLp, LpStatus};

use crate::index::simd_index;

use super::lu_banach::{
    degen_cone_lp_max_iters, lu_cert_bounds, lu_solve_packed, matrix_inf_norm,
    solve_linear_pivoted_ir, SmallPivotedLu, LU_IR_BANACH_FAST_MAX_ITERS, LU_IR_BANACH_MAX_ITERS,
    LU_IR_CERT_RHO_MAX,
};
use super::schur_core::{QueryKktCache, SchurQpCore};

/// Record a strictly better fallback KKT candidate `(cand_kkt, cand_z, cur_reg)` when provided.
#[inline]
fn record_best_kkt(
    best_kkt: Option<&mut f64>,
    best_z: Option<&mut [f64]>,
    best_reg: Option<&mut u32>,
    cand_kkt: f64,
    cand_z: &[f64],
    cur_reg: u32,
) {
    if let Some(bk) = best_kkt {
        if cand_kkt < *bk {
            *bk = cand_kkt;
            if let Some(bz) = best_z {
                bz[..cand_z.len()].copy_from_slice(cand_z);
            }
            if let Some(br) = best_reg {
                *br = cur_reg;
            }
        }
    }
}

/// Two-pass Modified Gram-Schmidt orthogonalization of `v[..n]` against orthonormal basis rows
/// `q_cols[0..rank * n]`, returning the residual squared Euclidean norm `||v||_2^2`.
#[inline]
fn mgs_orth_2pass(q_cols: &[f64], rank: usize, n: usize, v: &mut [f64]) -> f64 {
    for _pass in 0..2 {
        for prev in 0..rank {
            let q_prev = &q_cols[prev * n..(prev + 1) * n];
            let mut dot = 0.0f64;
            for j in 0..n {
                dot = fmadd(q_prev[j], v[j], dot);
            }
            for j in 0..n {
                v[j] = fmadd(-dot, q_prev[j], v[j]);
            }
        }
    }
    let mut nrm2 = 0.0f64;
    for &vj in &v[..n] {
        nrm2 = fmadd(vj, vj, nrm2);
    }
    nrm2
}

/// Compile-time monomorphization strategy unifying cached and uncached active-set verification
/// with zero runtime branching (`Option<&mut QueryKktCache>` is NEVER passed on the hot path).
trait KktVerifyMode {
    #[allow(clippy::too_many_arguments)]
    fn solve_ldlt(
        &mut self,
        qp: &SchurQpCore,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool>;

    fn verify_kkt_schur(
        &mut self,
        qp: &SchurQpCore,
        th: &[f64],
        act: &[u32],
        lam_slice: &[f64],
        x_slice: &[f64],
    ) -> f64;

    #[allow(clippy::too_many_arguments)]
    fn fast_saddle_verify(
        &mut self,
        qp: &SchurQpCore,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        lu_banach_tier: u8,
    ) -> bool;
}

/// Zero-sized uncached mode (`size_of::<UncachedMode>() == 0`).
struct UncachedMode;

struct CachedMode<'a>(&'a mut QueryKktCache);

impl KktVerifyMode for UncachedMode {
    #[inline(always)]
    fn solve_ldlt(
        &mut self,
        qp: &SchurQpCore,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        qp.solve_ldlt_f64_with_precert(act, ru, lam_out, precert)
    }

    #[cold]
    #[inline(never)]
    fn verify_kkt_schur(
        &mut self,
        qp: &SchurQpCore,
        th: &[f64],
        act: &[u32],
        lam_slice: &[f64],
        x_slice: &[f64],
    ) -> f64 {
        let mut lam_stack = [0.0f64; 256];
        let mut lam_heap = Vec::new();
        let lam_full: &mut [f64] = if qp.m <= 256 {
            &mut lam_stack[..qp.m]
        } else {
            lam_heap.resize(qp.m, 0.0);
            &mut lam_heap
        };
        qp.fill_full_lambda_from_schur(th, act, lam_slice, lam_full);
        let kr = verify_kkt_orig(&qp.raw, th, x_slice, lam_full).max_scaled;
        if kr <= 1e-6 {
            kr.max(qp.max_rowwise_primal_rel(th, x_slice))
        } else {
            kr
        }
    }

    #[cold]
    #[inline(never)]
    fn fast_saddle_verify(
        &mut self,
        qp: &SchurQpCore,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        lu_banach_tier: u8,
    ) -> bool {
        let d = qp.n + qp.n_eq + act.len();
        if d > 48 || qp.m > 256 || qp.n > 64 {
            return qp
                .fast_saddle_verify_large_dim(th, act, z_out, best_kkt, best_z, best_reg, cur_reg);
        }
        let mut cache = QueryKktCache::default();
        qp.fast_saddle_verify_cached_inner(
            th,
            act,
            z_out,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            &mut cache,
            tier,
            lu_banach_tier,
        )
    }
}

impl KktVerifyMode for CachedMode<'_> {
    #[inline(always)]
    fn solve_ldlt(
        &mut self,
        qp: &SchurQpCore,
        act: &[u32],
        ru: &[f64],
        lam_out: &mut [f64],
        precert: Option<u32>,
    ) -> Result<(f64, f64, f64, f64, f64), bool> {
        qp.solve_ldlt_f64_cached_with_precert(act, ru, lam_out, self.0, precert)
    }

    #[inline(always)]
    fn verify_kkt_schur(
        &mut self,
        qp: &SchurQpCore,
        th: &[f64],
        act: &[u32],
        lam_slice: &[f64],
        x_slice: &[f64],
    ) -> f64 {
        let k = act.len();
        let ka = qp.n_eq + k;
        if ka <= 64 && qp.m <= 256 && qp.n <= 64 {
            let mut all_w = [0usize; 64];
            let mut lam_w = [0.0f64; 64];
            for e in 0..qp.n_eq {
                let mut le = qp.lame0[e];
                for (d, &td) in th.iter().enumerate() {
                    le = fmadd(qp.lame[e * qp.p + d], td, le);
                }
                for (i, &c) in act.iter().enumerate() {
                    le = fmadd(
                        -qp.me_inv_ae_hinv_at[e * qp.m + (c as usize)],
                        lam_slice[i],
                        le,
                    );
                }
                all_w[e] = qp.raw.eq[e] as usize;
                lam_w[e] = le;
            }
            for i in 0..k {
                all_w[qp.n_eq + i] = act[i] as usize;
                lam_w[qp.n_eq + i] = lam_slice[i];
            }
            qp.verify_kkt_fast_then_eft(th, x_slice, &all_w[..ka], &lam_w[..ka], self.0)
        } else {
            UncachedMode.verify_kkt_schur(qp, th, act, lam_slice, x_slice)
        }
    }

    #[inline(always)]
    fn fast_saddle_verify(
        &mut self,
        qp: &SchurQpCore,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        lu_banach_tier: u8,
    ) -> bool {
        qp.fast_saddle_verify_cached_inner(
            th,
            act,
            z_out,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            self.0,
            tier,
            lu_banach_tier,
        )
    }
}

impl SchurQpCore {
    /// Exact 106-bit row-wise scaled primal feasibility residual
    /// `max_i viol_i / (1 + |rhs_i| + sum_j |a_ij| |x_j|)`.
    /// Prevents redundant Big-M rows from masking O(1) constraint violations.
    fn max_rowwise_primal_rel(&self, th: &[f64], x: &[f64]) -> f64 {
        let (n, m, p) = (self.n, self.m, self.p);
        let mut max_rel = 0.0f64;
        for i in 0..m {
            let a_row = &self.raw.a[i * n..(i + 1) * n];
            let az = eft_dot_value(a_row, &x[..n]);
            let rhs = eft_affine_eval(self.raw.b[i], &self.raw.b_th[i * p..(i + 1) * p], th);
            let resid = az - rhs;
            if !resid.is_finite() {
                return f64::INFINITY;
            }
            let pv = if self.is_eq[i] {
                resid.abs()
            } else {
                resid.max(0.0)
            };
            if pv > 0.0 {
                let mut a_abs = 0.0f64;
                for j in 0..n {
                    a_abs = fmadd(a_row[j].abs(), x[j].abs(), a_abs);
                }
                let row_sc = 1.0 + rhs.abs() + a_abs;
                if !row_sc.is_finite() {
                    return f64::INFINITY;
                }
                let rel = pv / row_sc;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
        }
        max_rel
    }

    /// Sound upper bound on the row-wise scaled primal feasibility error matching
    /// [`Self::max_rowwise_primal_rel`], preventing Big-M `s_p_lo` from underestimating
    /// O(1)-row primal uncertainty during Higham fast-rejection checks.
    #[inline]
    fn rowwise_primal_err_ub(
        &self,
        x_inf: f64,
        dx_ub: f64,
        b_vals: &[f64],
        b_abs: &[f64],
        eft_b: bool,
    ) -> f64 {
        let (n, m) = (self.n, self.m);
        if !x_inf.is_finite() || !dx_ub.is_finite() {
            return f64::INFINITY;
        }
        let b_err_coeff = if eft_b {
            let p_sc = (2 * self.p + 6) as f64;
            p_sc * p_sc * f64::EPSILON * f64::EPSILON
        } else {
            4.0 * ((self.p + 2) as f64) * f64::EPSILON
        };
        let mut ub = 0.0f64;
        for i in 0..m {
            let a_row = &self.raw.a[i * n..(i + 1) * n];
            let mut a_l1 = 0.0f64;
            for &v in a_row {
                a_l1 += v.abs();
            }
            let bi_abs = b_vals[i].abs();
            let ba_i = b_abs[i];
            let b_err_i = if eft_b {
                2.0 * f64::EPSILON * (bi_abs + 1.0) + b_err_coeff * ba_i
            } else {
                b_err_coeff * ba_i
            };
            let row_sc_lo = (1.0 + (bi_abs - b_err_i).max(0.0)).max(1.0);
            let prim_eps_i = 4.0 * f64::EPSILON * (a_l1 * x_inf + ba_i) + b_err_i;
            let err_i = (a_l1 * dx_ub + prim_eps_i) / row_sc_lo;
            if !err_i.is_finite() {
                return f64::INFINITY;
            }
            if err_i > ub {
                ub = err_i;
            }
        }
        ub
    }
    #[inline]
    pub fn ensure_fast_kkt_cache(&self, th: &[f64], cache: &mut QueryKktCache) {
        if cache.fast_ready || self.m > 256 || self.n > 64 {
            return;
        }
        let (n, m, p) = (self.n, self.m, self.p);
        let mut rhs_inf = 0.0f64;
        let mut b_abs_max = 0.0f64;
        for i in 0..m {
            let mut bi = self.raw.b[i];
            let mut ba = bi.abs();
            let bt = &self.raw.b_th[i * p..(i + 1) * p];
            for j in 0..p {
                let btj = bt[j];
                let thj = th[j];
                bi = fmadd(btj, thj, bi);
                ba = fmadd(btj.abs(), thj.abs(), ba);
            }
            cache.b_val[i] = bi;
            cache.b_abs[i] = ba;
            if !bi.is_finite() || !ba.is_finite() {
                rhs_inf = f64::INFINITY;
                b_abs_max = f64::INFINITY;
            } else {
                rhs_inf = rhs_inf.max(bi.abs());
                b_abs_max = b_abs_max.max(ba);
            }
        }
        let mut lin_inf = 0.0f64;
        let mut c_abs_max = 0.0f64;
        for i in 0..n {
            let mut ci = self.raw.f[i];
            let mut ca = ci.abs();
            let ft = &self.raw.f_th[i * p..(i + 1) * p];
            for j in 0..p {
                let ftj = ft[j];
                let thj = th[j];
                ci = fmadd(ftj, thj, ci);
                ca = fmadd(ftj.abs(), thj.abs(), ca);
            }
            cache.c_val[i] = ci;
            cache.c_abs[i] = ca;
            if !ci.is_finite() || !ca.is_finite() {
                lin_inf = f64::INFINITY;
                c_abs_max = f64::INFINITY;
            } else {
                lin_inf = lin_inf.max(ci.abs());
                c_abs_max = c_abs_max.max(ca);
            }
        }
        cache.s_p = 1.0 + rhs_inf;
        cache.s_d = 1.0 + self.h_inf_norm + lin_inf;
        cache.b_abs_max = b_abs_max;
        cache.c_abs_max = c_abs_max;
        cache.fast_ready = true;
    }

    #[inline]
    fn ensure_eft_kkt_cache(&self, th: &[f64], cache: &mut QueryKktCache) {
        if cache.eft_ready || self.m > 256 || self.n > 64 {
            return;
        }
        let (n, m, p) = (self.n, self.m, self.p);
        let mut rhs_inf = 0.0f64;
        for i in 0..m {
            let r = eft_affine_eval(self.raw.b[i], &self.raw.b_th[i * p..(i + 1) * p], th);
            cache.b_eft[i] = r;
            if !r.is_finite() {
                rhs_inf = f64::INFINITY;
            } else {
                rhs_inf = rhs_inf.max(r.abs());
            }
        }
        let mut lin_inf = 0.0f64;
        for i in 0..n {
            let c_i = eft_affine_eval(self.raw.f[i], &self.raw.f_th[i * p..(i + 1) * p], th);
            cache.c_eft[i] = c_i;
            if !c_i.is_finite() {
                lin_inf = f64::INFINITY;
            } else {
                lin_inf = lin_inf.max(c_i.abs());
            }
        }
        cache.s_p_eft = 1.0 + rhs_inf;
        cache.s_d_eft = 1.0 + self.h_inf_norm + lin_inf;
        cache.eft_ready = true;
    }

    /// Ultra-fast `f64` early-exit primal/dual/sparse-stationarity screen with sound Higham
    /// a-posteriori floating-point rounding bound, falling back to exact 106-bit EFT sparse-active
    /// KKT verification ONLY when `f64` rounding uncertainty leaves certification ambiguous.
    #[inline]
    pub(crate) fn verify_kkt_fast_then_eft(
        &self,
        th: &[f64],
        x: &[f64],
        all_w: &[usize],
        lam_w: &[f64],
        cache: &mut QueryKktCache,
    ) -> f64 {
        self.verify_kkt_fast_then_eft_ex(th, x, all_w, lam_w, cache)
            .0
    }

    pub(super) fn verify_kkt_fast_then_eft_ex(
        &self,
        th: &[f64],
        x: &[f64],
        all_w: &[usize],
        lam_w: &[f64],
        cache: &mut QueryKktCache,
    ) -> (f64, f64) {
        let (n, m) = (self.n, self.m);
        if m > 256 || n > 64 {
            let mut lam_full = vec![0.0f64; m];
            for (idx, &row) in all_w.iter().enumerate() {
                lam_full[row] = lam_w[idx];
            }
            let kr = verify_kkt_orig(&self.raw, th, x, &lam_full);
            let combined = if kr.max_scaled <= 1e-6 {
                kr.max_scaled.max(self.max_rowwise_primal_rel(th, x))
            } else {
                kr.max_scaled
            };
            return (combined, kr.stationarity);
        }
        self.ensure_fast_kkt_cache(th, cache);

        let ka = all_w.len();
        let s_p = cache.s_p;
        let s_d = cache.s_d;
        if !s_p.is_finite()
            || !s_d.is_finite()
            || !cache.b_abs_max.is_finite()
            || !cache.c_abs_max.is_finite()
        {
            return (f64::INFINITY, f64::INFINITY);
        }
        // Sound Higham a-posteriori floating-point rounding constants (covering BOTH A*x/H*x/A^T*lam
        // AND pre-cancellation RHS magnitudes `b_abs` / `c_abs` AND scale perturbation in `s_p`/`s_d`).
        let gn_p = 4.0e-15 * ((n + self.p + 4) as f64);
        let gn_d = 4.0e-15 * ((n + ka + self.p + 4) as f64);
        let s_p_lo = (s_p - gn_p * cache.b_abs_max).max(1.0);
        let s_p_hi = s_p + gn_p * cache.b_abs_max;
        let s_d_lo = (s_d - gn_d * cache.c_abs_max).max(1.0 + self.h_inf_norm);
        let s_d_hi = s_d + gn_d * cache.c_abs_max;
        let prim_abort = 1e-3 * s_p_hi;

        // 1. Fast f64 primal feasibility scan with sound cancellation-guarded early-exit
        //    tracking BOTH global `s_p`-scaled and row-wise `(1 + |b_i| + |A_i||x|)`-scaled
        //    residuals so redundant Big-M rows never mask O(1) constraint violations.
        let mut fast_res = [0.0f64; 256];
        let mut row_tot_abs = [0.0f64; 256];
        let mut max_primal = 0.0f64;
        let mut max_primal_lb = 0.0f64;
        let mut max_row_prim_lb = 0.0f64;
        let mut max_row_prim_ub = 0.0f64;
        let mut xnorm = 1.0f64;
        for &xj in &x[..n] {
            if !xj.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            xnorm = xnorm.max(xj.abs());
        }
        let mut max_row_abs = 0.0f64;
        for i in 0..m {
            let a_row = &self.raw.a[i * n..(i + 1) * n];
            let mut az = 0.0f64;
            let mut a_abs = 0.0f64;
            for j in 0..n {
                let aij = a_row[j];
                let xj = x[j];
                az = fmadd(aij, xj, az);
                a_abs = fmadd(aij.abs(), xj.abs(), a_abs);
            }
            let r = az - cache.b_val[i];
            if !r.is_finite() || !a_abs.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            fast_res[i] = r;
            let tot_abs = a_abs + cache.b_abs[i] + 1.0;
            if !tot_abs.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            row_tot_abs[i] = tot_abs;
            if tot_abs > max_row_abs {
                max_row_abs = tot_abs;
            }
            let pv = if self.is_eq[i] { r.abs() } else { r.max(0.0) };
            let pv_lb = (pv - gn_p * tot_abs).max(0.0);
            if pv_lb > prim_abort {
                return (pv_lb / s_p_hi, f64::INFINITY);
            }
            if pv_lb > 1e-3 * tot_abs {
                return (pv_lb / tot_abs, f64::INFINITY);
            }
            if pv > 0.0 {
                if pv > max_primal {
                    max_primal = pv;
                }
                let row_ub = (pv + gn_p * tot_abs) / tot_abs;
                if row_ub > max_row_prim_ub {
                    max_row_prim_ub = row_ub;
                }
                if pv_lb > 0.0 {
                    if pv_lb > max_primal_lb {
                        max_primal_lb = pv_lb;
                    }
                    let row_lb = pv_lb / tot_abs;
                    if row_lb > max_row_prim_lb {
                        max_row_prim_lb = row_lb;
                    }
                }
            }
        }

        // 2. Fast f64 dual & complementarity (sparse over all_w)
        let mut max_dual = 0.0f64;
        let mut max_comp = 0.0f64;
        let mut max_comp_lb = 0.0f64;
        let mut max_lam_abs = 0.0f64;
        let mut is_act_row = [false; 256];
        for idx in 0..ka {
            let row = all_w[idx];
            let lv = lam_w[idx];
            if !lv.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            is_act_row[row] = true;
            max_lam_abs = max_lam_abs.max(lv.abs());
            if !self.is_eq[row] && lv < 0.0 {
                max_dual = max_dual.max(-lv);
            }
            let cv = (lv * fast_res[row]).abs();
            if !cv.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            max_comp = max_comp.max(cv);
            let cv_lb = (cv - lv.abs() * gn_p * row_tot_abs[row]).max(0.0);
            max_comp_lb = max_comp_lb.max(cv_lb);
        }
        let pdc_lb = (max_primal_lb / s_p_hi)
            .max(max_row_prim_lb)
            .max(max_dual / s_d_hi)
            .max(max_comp_lb / (s_p_hi * s_d_hi));
        if !pdc_lb.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if pdc_lb > 1e-4 {
            return (pdc_lb, f64::INFINITY);
        }

        // 3. Fast f64 sparse stationarity + active equality residual (proves linear solve accuracy)
        let mut max_act_eq = 0.0f64;
        let mut max_act_row_abs = 0.0f64;
        for &row in &all_w[..ka] {
            max_act_eq = max_act_eq.max(fast_res[row].abs());
            max_act_row_abs = max_act_row_abs.max(row_tot_abs[row]);
        }
        let mut max_stat = 0.0f64;
        let mut max_stat_lb = 0.0f64;
        let mut max_stat_abs = 0.0f64;
        for i in 0..n {
            let mut s = cache.c_val[i];
            let mut s_abs = cache.c_abs[i] + 1.0;
            for j in 0..n {
                let hij = self.raw.h_sym(i, j);
                let xj = x[j];
                s = fmadd(hij, xj, s);
                s_abs = fmadd(hij.abs(), xj.abs(), s_abs);
            }
            for idx in 0..ka {
                let row = all_w[idx];
                let a_ri = self.raw.a[row * n + i];
                let lv = lam_w[idx];
                s = fmadd(a_ri, lv, s);
                s_abs = fmadd(a_ri.abs(), lv.abs(), s_abs);
            }
            if !s.is_finite() || !s_abs.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            let sa = s.abs();
            max_stat = max_stat.max(sa);
            max_stat_lb = max_stat_lb.max((sa - gn_d * s_abs).max(0.0));
            max_stat_abs = max_stat_abs.max(s_abs);
        }
        let stat_lb = max_stat_lb / s_d_hi;
        let stat_ub = (max_stat + gn_d * max_stat_abs) / s_d_lo;
        let act_eq_ub = (max_act_eq + gn_p * max_act_row_abs) / s_p_lo;
        let lin_eq_ub = stat_ub.max(act_eq_ub);
        let all_lb = pdc_lb.max(stat_lb);
        if !all_lb.is_finite() || !lin_eq_ub.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if all_lb > 1e-4 {
            return (all_lb, lin_eq_ub);
        }

        // Sound Higham a-posteriori upper/lower bounds (zero EFT when provably certified!)
        let p_ub = ((max_primal + gn_p * max_row_abs) / s_p_lo).max(max_row_prim_ub);
        let d_ub = max_dual / s_d_lo;
        let c_ub = (max_comp + gn_p * max_lam_abs * max_act_row_abs) / (s_p_lo * s_d_lo);
        let all_ub = p_ub.max(d_ub).max(c_ub).max(stat_ub);
        if all_ub.is_finite() {
            if all_ub <= 1.5e-10 {
                return (all_ub, lin_eq_ub);
            }
            if lin_eq_ub <= 1e-10 && pdc_lb > 1e-8 {
                return (pdc_lb, lin_eq_ub);
            }
        }

        // 4. Exact 106-bit EFT sparse-active KKT certification (mathematically identical to verify_kkt_orig)
        self.ensure_eft_kkt_cache(th, cache);
        let s_pe = cache.s_p_eft;
        let s_de = cache.s_d_eft;
        if !s_pe.is_finite() || !s_de.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let slack_safe = -1e-4 * (s_pe + xnorm);
        let mut e_primal = 0.0f64;
        let mut e_primal_row = 0.0f64;
        let mut e_dual = 0.0f64;
        let mut e_comp = 0.0f64;
        let mut e_act_eq = 0.0f64;

        for i in 0..m {
            let row_err = gn_p * row_tot_abs[i];
            if !is_act_row[i]
                && !self.is_eq[i]
                && row_err.is_finite()
                && fast_res[i] + 4.0 * row_err < slack_safe
            {
                // Non-active inequality strictly interior even after worst-case A*x & RHS
                // cancellation rounding: provably < 0 in exact arithmetic, lam[i] == 0.
                continue;
            }
            let resid = eft_dot_value(&self.raw.a[i * n..(i + 1) * n], &x[..n]) - cache.b_eft[i];
            if !resid.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            let pv = if self.is_eq[i] {
                resid.abs()
            } else {
                resid.max(0.0)
            };
            if pv > 0.0 {
                e_primal = e_primal.max(pv);
                let row_sc = row_tot_abs[i].max(1.0 + cache.b_eft[i].abs());
                e_primal_row = e_primal_row.max(pv / row_sc);
            }
        }
        for idx in 0..ka {
            let row = all_w[idx];
            let lv = lam_w[idx];
            if !self.is_eq[row] && lv < 0.0 {
                e_dual = e_dual.max(-lv);
            }
            let resid =
                eft_dot_value(&self.raw.a[row * n..(row + 1) * n], &x[..n]) - cache.b_eft[row];
            let ar = resid.abs();
            let cv = (lv * resid).abs();
            if !ar.is_finite() || !cv.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            e_act_eq = e_act_eq.max(ar);
            e_comp = e_comp.max(cv);
        }

        let mut h_row = [0.0f64; 64];
        let mut col_a = [0.0f64; 64];
        let mut e_stat = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                h_row[j] = self.raw.h_sym(i, j);
            }
            let hz = eft_dot_value(&h_row[..n], &x[..n]);
            let atl = if ka <= 64 {
                for idx in 0..ka {
                    col_a[idx] = self.raw.a[all_w[idx] * n + i];
                }
                eft_dot_value(&col_a[..ka], &lam_w[..ka])
            } else {
                let mut ca = vec![0.0f64; ka];
                for idx in 0..ka {
                    ca[idx] = self.raw.a[all_w[idx] * n + i];
                }
                eft_dot_value(&ca, &lam_w[..ka])
            };
            let sv = (hz + cache.c_eft[i] + atl).abs();
            if !sv.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            e_stat = e_stat.max(sv);
        }

        let primal = (e_primal / s_pe).max(e_primal_row);
        let dual = e_dual / s_de;
        let comp = e_comp / (s_pe * s_de);
        let stationarity = e_stat / s_de;
        (
            primal.max(dual).max(comp).max(stationarity),
            stationarity.max(e_act_eq / s_pe),
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fast_saddle_verify_vertex_cached(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        cache: &mut QueryKktCache,
        tier: CpuTier,
    ) -> Option<bool> {
        let (n, m, n_eq) = (self.n, self.m, self.n_eq);
        if m > 256 || n > 24 {
            return None;
        }
        let k = act.len();
        self.ensure_fast_kkt_cache(th, cache);
        if !cache.s_p.is_finite() || !cache.s_d.is_finite() {
            return None;
        }
        let mut rows = [0usize; 24];
        for e in 0..n_eq {
            rows[e] = self.raw.eq[e] as usize;
        }
        for i in 0..k {
            rows[n_eq + i] = act[i] as usize;
        }
        let mut a_mat = [0.0f64; 24 * 24];
        let mut rhs = [0.0f64; 24];
        for i in 0..n {
            let ri = rows[i];
            a_mat[i * n..(i + 1) * n].copy_from_slice(&self.raw.a[ri * n..(ri + 1) * n]);
            rhs[i] = cache.b_val[ri];
        }
        let lu = SmallPivotedLu::<24, 576>::factor_with_tier(&a_mat[..n * n], n, 1e-13, tier)?;
        let inv_norm_ub = lu.inv_inf_norm_ub();
        let a_inf_norm = matrix_inf_norm(&a_mat[..n * n], n);
        // `lu.inv_inf_norm_ub()` invokes `lu_cert_bounds`, which fails closed to `+Inf`
        // whenever `eta_solve >= 0.5` or any pivot/overflow fails; any finite positive bound
        // strictly certifies nonsingularity and `||A_W^{-1}||_inf <= inv_norm_ub`.
        let vertex_cert_finite =
            inv_norm_ub.is_finite() && inv_norm_ub > 0.0 && a_inf_norm.is_finite();
        let mut x = [0.0f64; 24];
        lu.solve(&rhs[..n], &mut x[..n]);
        let mut xnorm = 1.0f64;
        let mut x_inf_raw = 0.0f64;
        for &xj in &x[..n] {
            if !xj.is_finite() {
                return None;
            }
            let xa = xj.abs();
            xnorm = xnorm.max(xa);
            x_inf_raw = x_inf_raw.max(xa);
        }
        // Rigorous a-posteriori primal forward error bound `||x_hat - x*||_inf <= dx_ub`
        // using exact Higham M-matrix `inv_norm_ub >= ||A_W^{-1}||_inf` (NOT dimensionless `u_cond`).
        let eval_eps_n = ((2 * n + 4) as f64) * f64::EPSILON;
        let mut act_eq_err = 0.0f64;
        for i in 0..n {
            let mut s = 0.0f64;
            let mut s_abs = rhs[i].abs();
            for j in 0..n {
                let aij = a_mat[i * n + j];
                s = fmadd(aij, x[j], s);
                s_abs = fmadd(aij.abs(), x[j].abs(), s_abs);
            }
            let d = (s - rhs[i]).abs() + eval_eps_n * s_abs;
            if !d.is_finite() {
                return None;
            }
            act_eq_err = act_eq_err.max(d);
        }
        let rhs_b_err = ((2 * self.p + 6) as f64) * f64::EPSILON * cache.b_abs_max;
        let rhs_c_err = ((2 * self.p + 6) as f64) * f64::EPSILON * cache.c_abs_max;
        let dx_ub = inv_norm_ub * (act_eq_err + rhs_b_err);
        let gn_p_v = 4.0e-15 * ((n + self.p + 4) as f64);
        let prim_tol = 1e-4 * (cache.s_p + xnorm);

        let mut drhs = [0.0f64; 24];
        let mut lam_all = [0.0f64; 24];
        let mut need_eft_ir = false;

        for ci in 0..m {
            let a_row = &self.raw.a[ci * n..(ci + 1) * n];
            let mut az = 0.0f64;
            let mut a_abs = 0.0f64;
            let mut a_l1 = 0.0f64;
            for j in 0..n {
                let aij = a_row[j];
                az = fmadd(aij, x[j], az);
                a_abs = fmadd(aij.abs(), x[j].abs(), a_abs);
                a_l1 += aij.abs();
            }
            let viol = az - cache.b_val[ci];
            if viol > prim_tol {
                let row_fwd_err = a_l1 * dx_ub + gn_p_v * (a_abs + cache.b_abs[ci] + 1.0);
                if vertex_cert_finite
                    && dx_ub.is_finite()
                    && row_fwd_err.is_finite()
                    && row_fwd_err < 0.01 * viol
                {
                    return Some(false);
                }
                need_eft_ir = true;
                break;
            }
        }

        if !need_eft_ir {
            // Solve A_W^T lam = -(H x + c) using the same LU^T factorization.
            let mut drhs_eval_err = 0.0f64;
            for i in 0..n {
                let mut s = cache.c_val[i];
                let mut s_abs = cache.c_val[i].abs();
                for j in 0..n {
                    let hij = self.raw.h_sym(i, j);
                    s = fmadd(hij, x[j], s);
                    s_abs = fmadd(hij.abs(), x[j].abs(), s_abs);
                }
                drhs[i] = -s;
                let de = eval_eps_n * s_abs;
                if !de.is_finite() {
                    drhs_eval_err = f64::INFINITY;
                } else {
                    drhs_eval_err = drhs_eval_err.max(de);
                }
            }
            lu.solve_t(&drhs[..n], &mut lam_all[..n]);
            let mut min_lam = 0.0f64;
            let mut max_lam_ineq = 1.0f64;
            let mut max_lam_all = 1.0f64;
            let mut lam_fin = true;
            for (idx, &lv) in lam_all[..n].iter().enumerate() {
                if !lv.is_finite() {
                    lam_fin = false;
                    break;
                }
                let av = lv.abs();
                max_lam_all = max_lam_all.max(av);
                if idx >= n_eq {
                    max_lam_ineq = max_lam_ineq.max(av);
                    if lv < min_lam {
                        min_lam = lv;
                    }
                }
            }
            let compute_dual_eq_err = |lam_vec: &[f64], drhs_vec: &[f64]| -> f64 {
                let mut derr = 0.0f64;
                for j in 0..n {
                    let mut s = 0.0f64;
                    let mut s_abs = drhs_vec[j].abs();
                    for i in 0..n {
                        let aij = a_mat[i * n + j];
                        s = fmadd(aij, lam_vec[i], s);
                        s_abs = fmadd(aij.abs(), lam_vec[i].abs(), s_abs);
                    }
                    let d = (s - drhs_vec[j]).abs() + eval_eps_n * s_abs;
                    if !d.is_finite() {
                        return f64::INFINITY;
                    }
                    derr = derr.max(d);
                }
                derr
            };
            if !lam_fin {
                need_eft_ir = true;
            } else if min_lam < -1e-4 * (1.0 + max_lam_ineq) {
                if vertex_cert_finite && dx_ub.is_finite() {
                    let dual_eq_err = compute_dual_eq_err(&lam_all[..n], &drhs[..n]);
                    // ||A_W^{-T}||_inf <= n * ||A_W^{-T}||_1 = n * ||A_W^{-1}||_inf <= n * inv_norm_ub.
                    let dlam_ub = (n as f64)
                        * inv_norm_ub
                        * (self.h_inf_norm * dx_ub + rhs_c_err + drhs_eval_err + dual_eq_err);
                    if dlam_ub.is_finite() && dlam_ub < 0.01 * (-min_lam) {
                        return Some(false);
                    }
                }
                need_eft_ir = true;
            } else {
                let mut lam_clamped = lam_all;
                for i in 0..k {
                    if lam_clamped[n_eq + i] < 0.0 {
                        lam_clamped[n_eq + i] = 0.0;
                    }
                }
                let kr = self.verify_kkt_fast_then_eft(
                    th,
                    &x[..n],
                    &rows[..n],
                    &lam_clamped[..n],
                    cache,
                );
                if kr <= 2e-10 {
                    if let Some(bk) = best_kkt {
                        if kr < *bk {
                            *bk = kr;
                        }
                    }
                    z_out[..n].copy_from_slice(&x[..n]);
                    return Some(true);
                }
                if vertex_cert_finite && dx_ub.is_finite() && kr.is_finite() && kr > 1e-8 {
                    let dual_eq_err = compute_dual_eq_err(&lam_all[..n], &drhs[..n]);
                    let dlam_ub = (n as f64)
                        * inv_norm_ub
                        * (self.h_inf_norm * dx_ub + rhs_c_err + drhs_eval_err + dual_eq_err);
                    let s_p_lo = (cache.s_p - rhs_b_err).max(1.0);
                    let s_d_lo = (cache.s_d - rhs_c_err).max(1.0 + self.h_inf_norm);
                    let prim_eval_eps =
                        4.0 * f64::EPSILON * (self.a_inf_norm * x_inf_raw + cache.b_abs_max);
                    let stat_eval_eps = 8.0
                        * f64::EPSILON
                        * (self.h_inf_norm * x_inf_raw
                            + (n as f64) * a_inf_norm * max_lam_all
                            + cache.c_abs_max);
                    let prim_err_ub = ((self.a_inf_norm * dx_ub + prim_eval_eps) / s_p_lo).max(
                        self.rowwise_primal_err_ub(
                            x_inf_raw,
                            dx_ub,
                            &cache.b_val,
                            &cache.b_abs,
                            false,
                        ),
                    );
                    let dual_err_ub = dlam_ub / s_d_lo;
                    let comp_err_ub = (max_lam_all * (act_eq_err + rhs_b_err + prim_eval_eps))
                        / (s_p_lo * s_d_lo);
                    let stat_err_ub = (self.h_inf_norm * dx_ub
                        + (n as f64) * a_inf_norm * dlam_ub
                        + stat_eval_eps)
                        / s_d_lo;
                    let kkt_fwd_ub = prim_err_ub
                        .max(dual_err_ub)
                        .max(comp_err_ub)
                        .max(stat_err_ub);
                    if kkt_fwd_ub.is_finite() && kkt_fwd_ub < 0.01 * kr {
                        return Some(false);
                    }
                }
                need_eft_ir = true;
            }
        }

        // Decoupled n x n primal + dual 106-bit EFT-IR (solves systems up to cond(A_W) ~ 1e14
        // where coupled 2n x 2n saddle has cond(K) ~ cond(A_W)^2).
        if need_eft_ir {
            self.ensure_eft_kkt_cache(th, cache);
            for i in 0..n {
                rhs[i] = cache.b_eft[rows[i]];
            }
            if rhs[..n].iter().all(|v| v.is_finite()) {
                lu.solve(&rhs[..n], &mut x[..n]);
                if lu.refine_eft_ir(&a_mat[..n * n], &rhs[..n], &mut x[..n], 2) {
                    let mut x_inf2 = 0.0f64;
                    let mut x2_fin = true;
                    for &xj in &x[..n] {
                        if !xj.is_finite() {
                            x2_fin = false;
                            break;
                        }
                        x_inf2 = x_inf2.max(xj.abs());
                    }
                    if !x2_fin {
                        return None;
                    }
                    for i in 0..n {
                        let mut h_row = [0.0f64; 24];
                        for j in 0..n {
                            h_row[j] = self.raw.h_sym(i, j);
                        }
                        let hz = eft_dot_value(&h_row[..n], &x[..n]);
                        drhs[i] = -(hz + cache.c_eft[i]);
                    }
                    if drhs[..n].iter().all(|v| v.is_finite()) {
                        lu.solve_t(&drhs[..n], &mut lam_all[..n]);
                        let dual_ir_ok =
                            lu.refine_t_eft_ir(&a_mat[..n * n], &drhs[..n], &mut lam_all[..n], 2);
                        let mut mn = 0.0f64;
                        let mut max_lam_ineq = 1.0f64;
                        let mut max_lam_all = 1.0f64;
                        for (idx, &lv) in lam_all[..n].iter().enumerate() {
                            if !lv.is_finite() {
                                return None;
                            }
                            let av = lv.abs();
                            max_lam_all = max_lam_all.max(av);
                            if idx >= n_eq {
                                max_lam_ineq = max_lam_ineq.max(av);
                                if lv < mn {
                                    mn = lv;
                                }
                            }
                        }
                        // Compute post-EFT-IR rigorous forward error bounds `(dx_ub2, dlam_ub2)`
                        // using the UNCLAMPED `lam_all` when `A_W` is certified nonsingular so
                        // refutable `k == n` false vertices return `Some(false)` immediately
                        // without re-solving the `2n x 2n` general saddle system.
                        // Copy `s_p_eft`/`s_d_eft`/`b_abs_max`/`c_abs_max` (already finalized by
                        // `ensure_eft_kkt_cache`) so the closure does not borrow `cache` across
                        // `verify_kkt_fast_then_eft_ex`.
                        let s_p_eft = cache.s_p_eft;
                        let s_d_eft = cache.s_d_eft;
                        let b_abs_max = cache.b_abs_max;
                        let c_abs_max = cache.c_abs_max;
                        let eft_p_scale = (2 * self.p + 6) as f64;
                        let eft_rhs_c2 = eft_p_scale * eft_p_scale * f64::EPSILON * f64::EPSILON;
                        let post_ir_bounds = |lam_unclamped: &[f64]| -> (f64, f64, f64, f64) {
                            if !(vertex_cert_finite
                                && dual_ir_ok
                                && s_p_eft.is_finite()
                                && s_d_eft.is_finite()
                                && b_abs_max.is_finite()
                                && c_abs_max.is_finite())
                            {
                                return (
                                    f64::INFINITY,
                                    f64::INFINITY,
                                    f64::INFINITY,
                                    f64::INFINITY,
                                );
                            }
                            let mut act_eq_err2 = 0.0f64;
                            for i in 0..n {
                                let mut s = 0.0f64;
                                let mut s_abs = rhs[i].abs();
                                for j in 0..n {
                                    let aij = a_mat[i * n + j];
                                    s = fmadd(aij, x[j], s);
                                    s_abs = fmadd(aij.abs(), x[j].abs(), s_abs);
                                }
                                let d = (s - rhs[i]).abs() + eval_eps_n * s_abs;
                                if !d.is_finite() {
                                    return (
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        f64::INFINITY,
                                    );
                                }
                                act_eq_err2 = act_eq_err2.max(d);
                            }
                            let rhs_b_eft_err =
                                2.0 * f64::EPSILON * (s_p_eft + 1.0) + eft_rhs_c2 * b_abs_max;
                            let dx_ub2 = inv_norm_ub * (act_eq_err2 + rhs_b_eft_err);
                            let mut dual_eq_err2 = 0.0f64;
                            for j in 0..n {
                                let mut s = 0.0f64;
                                let mut s_abs = drhs[j].abs();
                                for i in 0..n {
                                    let aij = a_mat[i * n + j];
                                    s = fmadd(aij, lam_unclamped[i], s);
                                    s_abs = fmadd(aij.abs(), lam_unclamped[i].abs(), s_abs);
                                }
                                let d = (s - drhs[j]).abs() + eval_eps_n * s_abs;
                                if !d.is_finite() {
                                    return (
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        f64::INFINITY,
                                    );
                                }
                                dual_eq_err2 = dual_eq_err2.max(d);
                            }
                            let drhs_err2 =
                                4.0 * f64::EPSILON * (self.h_inf_norm * x_inf2 + s_d_eft)
                                    + eft_rhs_c2 * c_abs_max;
                            let dlam_ub2 = (n as f64)
                                * inv_norm_ub
                                * (self.h_inf_norm * dx_ub2 + drhs_err2 + dual_eq_err2);
                            (act_eq_err2, rhs_b_eft_err, dx_ub2, dlam_ub2)
                        };

                        if max_lam_all.is_finite()
                            && mn >= -1e-7 * (1.0 + self.h_inf_norm + max_lam_ineq)
                        {
                            let mut lam_clamped = lam_all;
                            for i in 0..k {
                                if lam_clamped[n_eq + i] < 0.0 {
                                    lam_clamped[n_eq + i] = 0.0;
                                }
                            }
                            let (kr2, lin2) = self.verify_kkt_fast_then_eft_ex(
                                th,
                                &x[..n],
                                &rows[..n],
                                &lam_clamped[..n],
                                cache,
                            );
                            if kr2 <= 5e-10 {
                                if let Some(bk) = best_kkt {
                                    if kr2 < *bk {
                                        *bk = kr2;
                                    }
                                }
                                z_out[..n].copy_from_slice(&x[..n]);
                                return Some(true);
                            }
                            if lin2 <= 1e-10 {
                                record_best_kkt(best_kkt, best_z, best_reg, kr2, &x[..n], cur_reg);
                            }
                            if kr2.is_finite() && kr2 > 2e-9 {
                                let (act_eq_err2, rhs_b_eft_err, dx_ub2, dlam_ub2) =
                                    post_ir_bounds(&lam_all[..n]);
                                if dx_ub2.is_finite() && dlam_ub2.is_finite() {
                                    let s_p_lo2 =
                                        (cache.s_p_eft * (1.0 - 4.0 * f64::EPSILON)).max(1.0);
                                    let s_d_lo2 = (cache.s_d_eft * (1.0 - 4.0 * f64::EPSILON))
                                        .max(1.0 + self.h_inf_norm);
                                    let prim_eval_eps2 = 4.0
                                        * f64::EPSILON
                                        * (self.a_inf_norm * x_inf2 + cache.b_abs_max);
                                    let stat_eval_eps2 = 8.0
                                        * f64::EPSILON
                                        * (self.h_inf_norm * x_inf2
                                            + (n as f64) * a_inf_norm * max_lam_all
                                            + cache.c_abs_max);
                                    let prim_err_ub2 =
                                        ((self.a_inf_norm * dx_ub2 + prim_eval_eps2) / s_p_lo2)
                                            .max(self.rowwise_primal_err_ub(
                                                x_inf2,
                                                dx_ub2,
                                                &cache.b_eft,
                                                &cache.b_abs,
                                                true,
                                            ));
                                    let dual_err_ub2 = dlam_ub2 / s_d_lo2;
                                    let comp_err_ub2 = (max_lam_all
                                        * (act_eq_err2 + rhs_b_eft_err + prim_eval_eps2))
                                        / (s_p_lo2 * s_d_lo2);
                                    let stat_err_ub2 = (self.h_inf_norm * dx_ub2
                                        + (n as f64) * a_inf_norm * dlam_ub2
                                        + stat_eval_eps2)
                                        / s_d_lo2;
                                    let kkt_fwd_ub2 = prim_err_ub2
                                        .max(dual_err_ub2)
                                        .max(comp_err_ub2)
                                        .max(stat_err_ub2);
                                    if kkt_fwd_ub2.is_finite() && kkt_fwd_ub2 < 0.01 * kr2 {
                                        return Some(false);
                                    }
                                }
                            }
                        } else if max_lam_all.is_finite() && mn < 0.0 {
                            let (_, _, dx_ub2, dlam_ub2) = post_ir_bounds(&lam_all[..n]);
                            if dx_ub2.is_finite() && dlam_ub2.is_finite() && dlam_ub2 < 0.01 * (-mn)
                            {
                                return Some(false);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Large-dimension fallback (`d > 48 || m > 256 || n > 64`) without allocating `QueryKktCache`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn fast_saddle_verify_large_dim(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        mut best_kkt: Option<&mut f64>,
        mut best_z: Option<&mut [f64]>,
        mut best_reg: Option<&mut u32>,
        cur_reg: u32,
    ) -> bool {
        let (n, m) = (self.n, self.m);
        let k = act.len();
        let mut x_tmp = vec![0.0f64; n];
        let mut lam_ineq = vec![0.0f64; k];
        let mut lam_full = vec![0.0f64; m];
        if self.solve_saddle_exact(
            th,
            act,
            &mut x_tmp,
            Some(&mut lam_ineq),
            Some(&mut lam_full),
        ) {
            let mut min_l = 0.0f64;
            let mut max_l = 1.0f64;
            for &lv in &lam_ineq {
                max_l = max_l.max(lv.abs());
                if lv < min_l {
                    min_l = lv;
                }
            }
            if min_l >= -1e-7 * (1.0 + self.h_inf_norm + max_l) {
                for &ci in act {
                    if lam_full[ci as usize] < 0.0 {
                        lam_full[ci as usize] = 0.0;
                    }
                }
                let kr = verify_kkt_orig(&self.raw, th, &x_tmp, &lam_full);
                let combined = if kr.max_scaled <= 1e-6 {
                    kr.max_scaled.max(self.max_rowwise_primal_rel(th, &x_tmp))
                } else {
                    kr.max_scaled
                };
                if combined <= 5e-10 {
                    if let Some(bk) = best_kkt {
                        if combined < *bk {
                            *bk = combined;
                        }
                    }
                    z_out[..n].copy_from_slice(&x_tmp);
                    return true;
                }
                record_best_kkt(
                    best_kkt.as_deref_mut(),
                    best_z.as_deref_mut(),
                    best_reg.as_deref_mut(),
                    combined,
                    &x_tmp,
                    cur_reg,
                );
            }
        }
        k > 0
            && self.verify_primal_degenerate_active_set(
                th, act, z_out, best_kkt, best_z, best_reg, cur_reg,
            )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn fast_saddle_verify_general_cached(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        cache: &mut QueryKktCache,
        tier: CpuTier,
    ) -> bool {
        self.fast_saddle_verify_general_cached_with_banach(
            th, act, z_out, best_kkt, best_z, best_reg, cur_reg, cache, tier, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(super) fn fast_saddle_verify_general_cached_with_banach(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        mut best_kkt: Option<&mut f64>,
        mut best_z: Option<&mut [f64]>,
        mut best_reg: Option<&mut u32>,
        cur_reg: u32,
        cache: &mut QueryKktCache,
        tier: CpuTier,
        lu_banach_tier: u8,
    ) -> bool {
        let lu_banach_certified = lu_banach_tier > 0;
        let (n, m, n_eq) = (self.n, self.m, self.n_eq);
        let k = act.len();
        let ka = n_eq + k;
        let d = n + ka;

        if d > 48 || m > 256 || n > 64 {
            return self
                .fast_saddle_verify_large_dim(th, act, z_out, best_kkt, best_z, best_reg, cur_reg);
        }

        self.ensure_fast_kkt_cache(th, cache);
        if !cache.s_p.is_finite() || !cache.s_d.is_finite() {
            return false;
        }
        if cache.kmat.len() < d * d {
            cache.kmat.resize(48 * 48, 0.0);
            cache.lu.resize(48 * 48, 0.0);
            cache.piv.resize(48, 0);
        }
        let mut all_w = [0usize; 48];
        for e in 0..n_eq {
            all_w[e] = self.raw.eq[e] as usize;
        }
        for i in 0..k {
            all_w[n_eq + i] = act[i] as usize;
        }
        self.fill_saddle_kkt(&all_w[..ka], &mut cache.kmat[..d * d]);
        cache.lu[..d * d].copy_from_slice(&cache.kmat[..d * d]);
        for i in 0..d {
            cache.piv[i] = i;
        }
        let mut rhs = [0.0f64; 48];
        let mut x = [0.0f64; 48];
        let mut y = [0.0f64; 48];
        let mut lam_w = [0.0f64; 48];
        let mut kr2 = f64::INFINITY;
        let mut eft_rhs_ready = false;
        let mut lu_ir_certified = false;
        let mut ir_ran_ok = false;

        let lu_ok = simd_index::pivoted_lu_factor_f64(
            &mut cache.lu[..d * d],
            &mut cache.piv[..d],
            d,
            1e-15,
            tier,
        );
        if lu_ok {
            for i in 0..n {
                rhs[i] = -cache.c_val[i];
            }
            for a in 0..ka {
                rhs[n + a] = cache.b_val[all_w[a]];
            }
            // Solve P K = L U => L y = P rhs, U x = y (zero heap, zero memset).
            lu_solve_packed(
                &cache.lu[..d * d],
                &cache.piv[..d],
                d,
                &rhs[..d],
                &mut y[..d],
                &mut x[..d],
            );

            if x[..d].iter().all(|v| v.is_finite()) {
                let mut x_primal_inf = 0.0f64;
                for &xv in &x[..n] {
                    x_primal_inf = x_primal_inf.max(xv.abs());
                }
                let mut max_lam_ineq = 1.0f64;
                let mut max_lam_all = 1.0f64;
                let mut min_lam = 0.0f64;
                let mut x_all_inf = x_primal_inf;
                for a in 0..ka {
                    let lv = x[n + a];
                    let av = lv.abs();
                    x_all_inf = x_all_inf.max(av);
                    max_lam_all = max_lam_all.max(av);
                    if a >= n_eq {
                        max_lam_ineq = max_lam_ineq.max(av);
                        if lv < min_lam {
                            min_lam = lv;
                        }
                    }
                }

                // Fast-accept likely true hits (non-negative multiplier within loose dual margin)
                // via KKT certification BEFORE computing `matrix_inf_norm`, `lu_cert_bounds`, and
                // `raw_lin_res` (`~5 d^2` FLOPs only needed for fast-reject or EFT-IR).
                let neg_lam = min_lam < -1e-4 * (1.0 + max_lam_ineq);
                let pre_kr = if !neg_lam {
                    lam_w[..ka].copy_from_slice(&x[n..(ka + n)]);
                    for i in 0..k {
                        if lam_w[n_eq + i] < 0.0 {
                            lam_w[n_eq + i] = 0.0;
                        }
                    }
                    let kr0 = self.verify_kkt_fast_then_eft(
                        th,
                        &x[..n],
                        &all_w[..ka],
                        &lam_w[..ka],
                        cache,
                    );
                    if kr0 <= 2e-10 {
                        if let Some(bk) = best_kkt {
                            if kr0 < *bk {
                                *bk = kr0;
                            }
                        }
                        z_out[..n].copy_from_slice(&x[..n]);
                        return true;
                    }
                    Some(kr0)
                } else {
                    None
                };

                // Lazy O(d^2) Higham M-matrix upper bound on ||K^{-1}||_inf, cond_inf(K),
                // dimensionless EFT-IR contraction factor `rho_ir`, and raw linear residual
                // — evaluated ONLY when needed for Gate 1/2 fast-reject or EFT-IR.
                let kmat_inf_norm = matrix_inf_norm(&cache.kmat[..d * d], d);
                let lu_bounds = lu_cert_bounds(&cache.lu[..d * d], d);
                let saddle_inv_ub = lu_bounds.inv_inf_ub;
                let mmat_lu_ir_certified =
                    lu_bounds.rho_ir.is_finite() && lu_bounds.rho_ir <= LU_IR_CERT_RHO_MAX;
                lu_ir_certified = mmat_lu_ir_certified || lu_banach_certified;
                // `lu_cert_bounds` fails closed to `+Inf` whenever `eta_solve >= 0.5`; any finite
                // positive `saddle_inv_ub` with `rho_ir < 1.0` strictly certifies nonsingularity and
                // `||K^{-1}||_inf <= saddle_inv_ub`, enabling sound Higham forward-error fast reject
                // even on high-condition problems (e.g. `cond(H) ~ 6e6`).
                let saddle_cert_finite = saddle_inv_ub.is_finite()
                    && saddle_inv_ub > 0.0
                    && kmat_inf_norm.is_finite()
                    && lu_bounds.rho_ir.is_finite()
                    && lu_bounds.rho_ir < 1.0;

                let rhs_b_err = ((2 * self.p + 6) as f64) * f64::EPSILON * cache.b_abs_max;
                let rhs_c_err = ((2 * self.p + 6) as f64) * f64::EPSILON * cache.c_abs_max;
                let rhs_err = rhs_b_err.max(rhs_c_err);
                let (raw_lin_res, saddle_fwd_ub) = if saddle_cert_finite && rhs_err.is_finite() {
                    let mut r_max = 0.0f64;
                    let eval_eps = ((2 * d + 4) as f64) * f64::EPSILON;
                    for i in 0..d {
                        let row = &cache.kmat[i * d..(i + 1) * d];
                        let mut s = 0.0f64;
                        let mut s_abs = rhs[i].abs();
                        for j in 0..d {
                            let kij = row[j];
                            s = fmadd(kij, x[j], s);
                            s_abs = fmadd(kij.abs(), x[j].abs(), s_abs);
                        }
                        let diff = (s - rhs[i]).abs() + eval_eps * s_abs;
                        if !diff.is_finite() {
                            r_max = f64::INFINITY;
                            break;
                        }
                        r_max = r_max.max(diff);
                    }
                    (r_max, saddle_inv_ub * (r_max + rhs_err))
                } else {
                    (f64::INFINITY, f64::INFINITY)
                };

                let kr = if let Some(kr0) = pre_kr {
                    kr0
                } else {
                    if saddle_cert_finite
                        && saddle_fwd_ub.is_finite()
                        && saddle_fwd_ub < 0.01 * (-min_lam)
                    {
                        return false;
                    }
                    lam_w[..ka].copy_from_slice(&x[n..(ka + n)]);
                    for i in 0..k {
                        if lam_w[n_eq + i] < 0.0 {
                            lam_w[n_eq + i] = 0.0;
                        }
                    }
                    let kr1 = self.verify_kkt_fast_then_eft(
                        th,
                        &x[..n],
                        &all_w[..ka],
                        &lam_w[..ka],
                        cache,
                    );
                    if kr1 <= 2e-10 {
                        if let Some(bk) = best_kkt {
                            if kr1 < *bk {
                                *bk = kr1;
                            }
                        }
                        z_out[..n].copy_from_slice(&x[..n]);
                        return true;
                    }
                    kr1
                };
                // Skip EFT-IR ONLY when `lu_cert_bounds` certifies `||K^{-1}||_inf <= saddle_inv_ub`
                // AND the componentwise Higham forward error bound across (primal, dual, comp, stat)
                // is strictly `< 0.01 * kr` (zero cross-pollution of `h_inf_norm / s_p_lo`).
                let s_p_lo = (cache.s_p - rhs_b_err).max(1.0);
                let s_d_lo = (cache.s_d - rhs_c_err).max(1.0 + self.h_inf_norm);
                let prim_eval_eps =
                    4.0 * f64::EPSILON * (self.a_inf_norm * x_primal_inf + cache.b_abs_max);
                let stat_eval_eps =
                    8.0 * f64::EPSILON * (kmat_inf_norm * x_all_inf + cache.c_abs_max);
                let prim_err_ub = ((self.a_inf_norm * saddle_fwd_ub + prim_eval_eps) / s_p_lo).max(
                    self.rowwise_primal_err_ub(
                        x_primal_inf,
                        saddle_fwd_ub,
                        &cache.b_val,
                        &cache.b_abs,
                        false,
                    ),
                );
                let dual_err_ub = saddle_fwd_ub / s_d_lo;
                let comp_err_ub =
                    (max_lam_all * (raw_lin_res + rhs_err + prim_eval_eps)) / (s_p_lo * s_d_lo);
                let stat_err_ub = (kmat_inf_norm * saddle_fwd_ub + stat_eval_eps) / s_d_lo;
                let kkt_fwd_ub = prim_err_ub
                    .max(dual_err_ub)
                    .max(comp_err_ub)
                    .max(stat_err_ub);
                if saddle_cert_finite
                    && kr.is_finite()
                    && kr > 1e-8
                    && kkt_fwd_ub.is_finite()
                    && kkt_fwd_ub < 0.01 * kr
                {
                    return false;
                }

                // Surviving or ill-conditioned candidate: cached 106-bit EFT rhs + fused AVX2 EFT-IR.
                self.ensure_eft_kkt_cache(th, cache);
                for i in 0..n {
                    rhs[i] = -cache.c_eft[i];
                }
                for a in 0..ka {
                    rhs[n + a] = cache.b_eft[all_w[a]];
                }
                eft_rhs_ready = true;
                let mut res = [0.0f64; 48];
                let mut dx = [0.0f64; 48];
                let need_banach_ir = !mmat_lu_ir_certified && lu_banach_certified;
                let mut ir_ok = rhs[..d].iter().all(|v| v.is_finite());
                if ir_ok && need_banach_ir {
                    lu_solve_packed(
                        &cache.lu[..d * d],
                        &cache.piv[..d],
                        d,
                        &rhs[..d],
                        &mut y[..d],
                        &mut x[..d],
                    );
                    ir_ok = x[..d].iter().all(|v| v.is_finite());
                }
                let max_ir_iters = if need_banach_ir {
                    if lu_banach_tier == 1 {
                        LU_IR_BANACH_FAST_MAX_ITERS
                    } else {
                        LU_IR_BANACH_MAX_ITERS
                    }
                } else {
                    3
                };
                if ir_ok {
                    for iter in 0..max_ir_iters {
                        let max_r = simd_index::eft_matvec_res(
                            d,
                            &rhs[..d],
                            &cache.kmat[..d * d],
                            &x[..d],
                            &mut res[..d],
                            tier,
                        );
                        if !max_r.is_finite() {
                            ir_ok = false;
                            break;
                        }
                        if max_r == 0.0 {
                            break;
                        }
                        lu_solve_packed(
                            &cache.lu[..d * d],
                            &cache.piv[..d],
                            d,
                            &res[..d],
                            &mut y[..d],
                            &mut dx[..d],
                        );
                        let mut changed = false;
                        let mut dx_inf = 0.0f64;
                        let mut x_inf = 0.0f64;
                        let mut max_l_ineq = 1.0f64;
                        let mut max_lam_all = 1.0f64;
                        for i in 0..d {
                            let dxi = dx[i];
                            let x_new = x[i] + dxi;
                            if !dxi.is_finite() || !x_new.is_finite() {
                                ir_ok = false;
                                break;
                            }
                            if x_new != x[i] {
                                changed = true;
                            }
                            let xa = x_new.abs();
                            dx_inf = dx_inf.max(dxi.abs());
                            x_inf = x_inf.max(xa);
                            if i >= n {
                                max_lam_all = max_lam_all.max(xa);
                                if i >= n + n_eq {
                                    max_l_ineq = max_l_ineq.max(xa);
                                }
                            }
                            x[i] = x_new;
                        }
                        if !ir_ok || !changed {
                            break;
                        }
                        // Certified Banach contraction (`rho_ir <= 0.1`):
                        // `||x^{(t+1)} - x*||_inf <= (rho_ir / (1 - rho_ir)) * dx_inf <= (1/9) dx_inf`,
                        // avoiding `+-1 ULP` oscillation over all 18 iterations while certifying
                        // `< 0.25 ULP` coordinate error, `min_l` dual tolerance, primal/stationarity
                        // residual error, and complementarity residual error (`< 1.2e-12`).
                        if lu_ir_certified
                            && iter >= 1
                            && dx_inf.is_finite()
                            && x_inf.is_finite()
                            && cache.s_p_eft.is_finite()
                            && cache.s_d_eft.is_finite()
                            && dx_inf <= 2.0 * f64::EPSILON * x_inf.max(1.0)
                            && dx_inf <= 1e-10 * (1.0 + self.h_inf_norm + max_l_ineq)
                            && self.a_inf_norm * dx_inf <= 1e-11 * cache.s_p_eft
                            && kmat_inf_norm * dx_inf <= 1e-11 * cache.s_d_eft
                            && (max_lam_all / cache.s_d_eft) * (self.a_inf_norm * dx_inf)
                                <= 1e-11 * cache.s_p_eft
                        {
                            break;
                        }
                    }
                }
                ir_ran_ok = ir_ok;
                if ir_ok {
                    let mut min_l = 0.0f64;
                    let mut max_l_ineq = 1.0f64;
                    let mut all_fin = true;
                    for a in 0..ka {
                        let lv = x[n + a];
                        if !lv.is_finite() {
                            all_fin = false;
                            break;
                        }
                        if a >= n_eq {
                            max_l_ineq = max_l_ineq.max(lv.abs());
                            if lv < min_l {
                                min_l = lv;
                            }
                        }
                    }
                    if all_fin && min_l >= -1e-7 * (1.0 + self.h_inf_norm + max_l_ineq) {
                        lam_w[..ka].copy_from_slice(&x[n..(ka + n)]);
                        for i in 0..k {
                            if lam_w[n_eq + i] < 0.0 {
                                lam_w[n_eq + i] = 0.0;
                            }
                        }
                        kr2 = self.verify_kkt_fast_then_eft(
                            th,
                            &x[..n],
                            &all_w[..ka],
                            &lam_w[..ka],
                            cache,
                        );
                        if kr2 <= 5e-10 {
                            if let Some(bk) = best_kkt {
                                if kr2 < *bk {
                                    *bk = kr2;
                                }
                            }
                            z_out[..n].copy_from_slice(&x[..n]);
                            return true;
                        }
                    }
                }
            }
        }

        // Equilibrated KKT rescue: skipped ONLY when unscaled LU + EFT-IR completed finitely on a
        // matrix with provable contraction (`rho_ir <= 1e-4` via M-matrix 3-iter, or `rho_ir <= 0.1`
        // via offline Banach Tier-0+ with EFT-RHS re-solve + 18-iter EFT-IR).
        if !(lu_ok && lu_ir_certified && ir_ran_ok) {
            if !eft_rhs_ready {
                self.ensure_eft_kkt_cache(th, cache);
                for i in 0..n {
                    rhs[i] = -cache.c_eft[i];
                }
                for a in 0..ka {
                    rhs[n + a] = cache.b_eft[all_w[a]];
                }
            }
            if rhs[..d].iter().all(|v| v.is_finite()) {
                let mut eq_full_rank_solved = false;
                if let Ok(eq_kkt) = RowEquilibratedKktSolver::factor(&cache.kmat[..d * d], d) {
                    let mut x_eq = [0.0f64; 48];
                    let eq_res = eq_kkt
                        .solve_with_eft_ir(&rhs[..d], &mut x_eq[..d], 4)
                        .ok()
                        .filter(|res| res.converged && x_eq[..d].iter().all(|v| v.is_finite()));
                    if let Some(res) = eq_res {
                        let mut min_l = 0.0f64;
                        let mut max_l = 1.0f64;
                        for i in 0..k {
                            let lv = x_eq[n + n_eq + i];
                            max_l = max_l.max(lv.abs());
                            if lv < min_l {
                                min_l = lv;
                            }
                        }
                        if min_l >= -1e-7 * (1.0 + self.h_inf_norm + max_l) {
                            lam_w[..ka].copy_from_slice(&x_eq[n..(ka + n)]);
                            for i in 0..k {
                                if lam_w[n_eq + i] < 0.0 {
                                    lam_w[n_eq + i] = 0.0;
                                }
                            }
                            let kr_eq = self.verify_kkt_fast_then_eft(
                                th,
                                &x_eq[..n],
                                &all_w[..ka],
                                &lam_w[..ka],
                                cache,
                            );
                            if kr_eq <= 5e-10 {
                                if let Some(bk) = best_kkt {
                                    if kr_eq < *bk {
                                        *bk = kr_eq;
                                    }
                                }
                                z_out[..n].copy_from_slice(&x_eq[..n]);
                                return true;
                            }
                            if kr_eq < kr2 {
                                kr2 = kr_eq;
                                x[..n].copy_from_slice(&x_eq[..n]);
                            }
                        }
                        if k > 0
                            && ka <= n
                            && res.scaled_residual <= 1e-12
                            && res.forward_error_bound <= 1e-7
                        {
                            let eff_max = if res.scaled_residual > 0.0 {
                                ((1e-7 / res.scaled_residual) * (1.0 + 4.0 * f64::EPSILON))
                                    .min(1e10)
                            } else {
                                1e10
                            };
                            match eq_kkt.certified_full_rank_cond_ub_fast(eff_max) {
                                Some(orig_cond_ub)
                                    if res.scaled_residual * orig_cond_ub <= 1e-7 =>
                                {
                                    eq_full_rank_solved = true;
                                }
                                Some(_)
                                    if eq_kkt.certified_full_rank_cond_ub(1e10).is_some_and(
                                        |orig_cond_ub| res.scaled_residual * orig_cond_ub <= 1e-7,
                                    ) =>
                                {
                                    eq_full_rank_solved = true;
                                }
                                Some(_) | None => {}
                            }
                        }
                    }
                }
                if !eq_full_rank_solved
                    && k > 0
                    && self.verify_primal_degenerate_active_set(
                        th,
                        act,
                        z_out,
                        best_kkt.as_deref_mut(),
                        best_z.as_deref_mut(),
                        best_reg.as_deref_mut(),
                        cur_reg,
                    )
                {
                    return true;
                }
            }
        }
        record_best_kkt(best_kkt, best_z, best_reg, kr2, &x[..n], cur_reg);
        false
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(super) fn fast_saddle_verify_general(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
    ) -> bool {
        let d = self.n + self.n_eq + act.len();
        if d > 48 || self.m > 256 || self.n > 64 {
            return self
                .fast_saddle_verify_large_dim(th, act, z_out, best_kkt, best_z, best_reg, cur_reg);
        }
        let mut cache = QueryKktCache::default();
        self.fast_saddle_verify_general_cached(
            th,
            act,
            z_out,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            &mut cache,
            CpuTier::Scalar,
        )
    }

    /// Certify a primal-degenerate (`k > n_red`) or rank-deficient active set where the full
    /// saddle matrix `[H, A_W^T; A_W, 0]` is singular: extract a full-row-rank basis `W_B` of
    /// `A_W` (preserving all problem equalities), solve the unique strictly convex primal `z*`,
    /// and recover valid non-negative multipliers `lam_A >= 0` in the active normal cone.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn verify_primal_degenerate_active_set(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        mut best_kkt: Option<&mut f64>,
        mut best_z: Option<&mut [f64]>,
        mut best_reg: Option<&mut u32>,
        cur_reg: u32,
    ) -> bool {
        let (n, m, p, n_eq) = (self.n, self.m, self.p, self.n_eq);
        let k = act.len();
        if k == 0 || n == 0 {
            return false;
        }
        let ka = n_eq + k;

        let mut q_cols: Vec<f64> = Vec::with_capacity(n * n);
        let mut basis_w: Vec<usize> = Vec::with_capacity(n);
        let mut v_tmp = vec![0.0f64; n];

        let mut eq_scales = Vec::with_capacity(n_eq);
        for e in 0..n_eq {
            let row = self.raw.eq[e] as usize;
            let a_row = &self.raw.a[row * n..(row + 1) * n];
            let mut r_inf = 0.0f64;
            for &val in a_row {
                r_inf = r_inf.max(val.abs());
            }
            if !(r_inf > 0.0 && r_inf.is_finite()) {
                return false;
            }
            eq_scales.push(r_inf);
            for j in 0..n {
                v_tmp[j] = a_row[j] / r_inf;
            }
            let nrm2 = mgs_orth_2pass(&q_cols, basis_w.len(), n, &mut v_tmp);
            if !(nrm2 > 1e-24 && nrm2.is_finite()) {
                return false;
            }
            let inv_nrm = 1.0 / nrm2.sqrt();
            for &vj in &v_tmp {
                q_cols.push(vj * inv_nrm);
            }
            basis_w.push(row);
        }

        let mut act_scales = Vec::with_capacity(k);
        for &ai in act {
            let row = ai as usize;
            let a_row = &self.raw.a[row * n..(row + 1) * n];
            let mut r_inf = 0.0f64;
            for &val in a_row {
                r_inf = r_inf.max(val.abs());
            }
            act_scales.push(if r_inf > 0.0 && r_inf.is_finite() {
                r_inf
            } else {
                0.0
            });
        }

        let mut used = vec![false; k];
        while basis_w.len() < n {
            let rank = basis_w.len();
            let mut best_j: Option<usize> = None;
            let mut best_nrm2 = 0.0f64;
            for j in 0..k {
                if used[j] || act_scales[j] == 0.0 {
                    continue;
                }
                let row = act[j] as usize;
                let a_row = &self.raw.a[row * n..(row + 1) * n];
                let inv_sc = 1.0 / act_scales[j];
                for c in 0..n {
                    v_tmp[c] = a_row[c] * inv_sc;
                }
                let nrm2 = mgs_orth_2pass(&q_cols, rank, n, &mut v_tmp);
                if nrm2.is_finite() && nrm2 > best_nrm2 {
                    best_nrm2 = nrm2;
                    best_j = Some(j);
                }
            }
            let Some(bj) = best_j else {
                break;
            };
            if best_nrm2 <= 1e-20 {
                break;
            }
            used[bj] = true;
            let row = act[bj] as usize;
            let a_row = &self.raw.a[row * n..(row + 1) * n];
            let inv_sc = 1.0 / act_scales[bj];
            for c in 0..n {
                v_tmp[c] = a_row[c] * inv_sc;
            }
            let nrm2 = mgs_orth_2pass(&q_cols, rank, n, &mut v_tmp);
            if !(nrm2 > 1e-24 && nrm2.is_finite()) {
                break;
            }
            let inv_nrm = 1.0 / nrm2.sqrt();
            for &vc in &v_tmp {
                q_cols.push(vc * inv_nrm);
            }
            basis_w.push(row);
        }

        // Only handle genuinely rank-deficient / primal-degenerate active sets here.
        if basis_w.len() >= ka {
            return false;
        }

        let d_b = n + basis_w.len();
        let mut kmat_b = vec![0.0f64; d_b * d_b];
        let mut rhs_b = vec![0.0f64; d_b];
        let mut sol_b = vec![0.0f64; d_b];
        self.fill_saddle_kkt(&basis_w, &mut kmat_b);
        let mut c_eft = vec![0.0f64; n];
        for i in 0..n {
            c_eft[i] = eft_affine_eval(self.raw.f[i], &self.raw.f_th[i * p..(i + 1) * p], th);
            rhs_b[i] = -c_eft[i];
        }
        for (a, &row) in basis_w.iter().enumerate() {
            rhs_b[n + a] =
                eft_affine_eval(self.raw.b[row], &self.raw.b_th[row * p..(row + 1) * p], th);
        }
        if !rhs_b.iter().all(|v| v.is_finite()) {
            return false;
        }

        let mut solved = solve_linear_pivoted_ir(&kmat_b, &rhs_b, d_b, &mut sol_b);
        if !solved {
            if let Ok(eq_kkt) = RowEquilibratedKktSolver::factor(&kmat_b, d_b) {
                if matches!(eq_kkt.solve_with_eft_ir(&rhs_b, &mut sol_b, 4), Ok(r) if r.converged)
                    && sol_b.iter().all(|v| v.is_finite())
                {
                    solved = true;
                }
            }
        }
        if !solved || !sol_b.iter().all(|v| v.is_finite()) {
            return false;
        }
        let z = &sol_b[..n];

        // 0) Sound O(m * (n + p)) primal-feasibility fast reject BEFORE verify_kkt_orig & DualSimplexLp:
        //    both Step 1 and Step 2 keep this exact `z` fixed and accept only when
        //    `verify_kkt_orig(..., z, &lam_full).max_scaled <= 5e-10`. Since `max_scaled >= primal(z)`
        //    for EVERY multiplier vector `lam_full`, any proven primal violation `> 1e-5` (10,000x
        //    above `INDEX_KKT_CERT_TOL = 1e-9`) can never certify `z` (0 false rejects, skips LP!).
        {
            let gn_p = 4.0e-15 * ((n + p + 4) as f64);
            let mut rhs_inf = 0.0f64;
            let mut b_abs_max = 0.0f64;
            let mut max_pv_lb = 0.0f64;
            let mut prim_check_fin = true;
            for i in 0..m {
                let mut bi = self.raw.b[i];
                let mut ba = bi.abs();
                let bt = &self.raw.b_th[i * p..(i + 1) * p];
                for j in 0..p {
                    let btj = bt[j];
                    let thj = th[j];
                    bi = fmadd(btj, thj, bi);
                    ba = fmadd(btj.abs(), thj.abs(), ba);
                }
                let a_row = &self.raw.a[i * n..(i + 1) * n];
                let mut az = 0.0f64;
                let mut a_abs = 0.0f64;
                for j in 0..n {
                    let aij = a_row[j];
                    let zj = z[j];
                    az = fmadd(aij, zj, az);
                    a_abs = fmadd(aij.abs(), zj.abs(), a_abs);
                }
                let r = az - bi;
                let tot_abs = a_abs + ba + 1.0;
                if !(bi.is_finite() && ba.is_finite() && r.is_finite() && tot_abs.is_finite()) {
                    prim_check_fin = false;
                    break;
                }
                rhs_inf = rhs_inf.max(bi.abs());
                b_abs_max = b_abs_max.max(ba);
                let pv = if self.is_eq[i] { r.abs() } else { r.max(0.0) };
                let pv_lb = (pv - gn_p * tot_abs).max(0.0);
                if pv_lb > max_pv_lb {
                    max_pv_lb = pv_lb;
                }
            }
            if prim_check_fin {
                let s_p_hi = 1.0 + rhs_inf + gn_p * b_abs_max;
                if s_p_hi.is_finite() && max_pv_lb > 1e-5 * s_p_hi {
                    return false;
                }
            }
        }

        // 1) Fast check: test whether the selected basis multipliers already satisfy dual >= 0.
        let mut lam_full = vec![0.0f64; m];
        let mut min_l = 0.0f64;
        let mut max_l = 1.0f64;
        for a in n_eq..basis_w.len() {
            let lv = sol_b[n + a];
            max_l = max_l.max(lv.abs());
            if lv < min_l {
                min_l = lv;
            }
        }
        if min_l >= -1e-7 * (1.0 + self.h_inf_norm + max_l) {
            for (a, &row) in basis_w.iter().enumerate() {
                lam_full[row] = if a >= n_eq {
                    sol_b[n + a].max(0.0)
                } else {
                    sol_b[n + a]
                };
            }
            let kr = verify_kkt_orig(&self.raw, th, z, &lam_full);
            let combined = if kr.max_scaled <= 1e-6 {
                kr.max_scaled.max(self.max_rowwise_primal_rel(th, z))
            } else {
                kr.max_scaled
            };
            if combined <= 5e-10 {
                if let Some(bk) = best_kkt {
                    if combined < *bk {
                        *bk = combined;
                    }
                }
                z_out[..n].copy_from_slice(z);
                return true;
            }
            record_best_kkt(
                best_kkt.as_deref_mut(),
                best_z.as_deref_mut(),
                best_reg.as_deref_mut(),
                combined,
                z,
                cur_reg,
            );
        }

        // 2) Complete cone membership LP: min t s.t. |A_E^T lam_E + A_A^T lam_A - g|_inf <= t, lam_A >= 0, t >= 0.
        let mut g = vec![0.0f64; n];
        let mut h_row = vec![0.0f64; n];
        let mut g_scale = 1.0f64;
        for i in 0..n {
            for j in 0..n {
                h_row[j] = self.raw.h_sym(i, j);
            }
            let gi = -(eft_dot_value(&h_row, z) + c_eft[i]);
            if !gi.is_finite() {
                return false;
            }
            g[i] = gi;
            g_scale = g_scale.max(gi.abs());
        }

        let nv = ka + 1; // [lam_eq (n_eq), lam_act (k), t (1)]
        let n_rows = 2 * n + k + 1;
        let mut lp_c = vec![0.0f64; nv];
        lp_c[ka] = 1.0;
        let mut lp_a = vec![0.0f64; n_rows * nv];
        let mut lp_b = vec![0.0f64; n_rows];

        for i in 0..n {
            let rp = i;
            let rn = n + i;
            for e in 0..n_eq {
                let row = self.raw.eq[e] as usize;
                let aij = self.raw.a[row * n + i] / eq_scales[e];
                lp_a[rp * nv + e] = aij;
                lp_a[rn * nv + e] = -aij;
            }
            for j in 0..k {
                if act_scales[j] > 0.0 {
                    let row = act[j] as usize;
                    let aij = self.raw.a[row * n + i] / act_scales[j];
                    lp_a[rp * nv + n_eq + j] = aij;
                    lp_a[rn * nv + n_eq + j] = -aij;
                }
            }
            lp_a[rp * nv + ka] = -1.0;
            lp_a[rn * nv + ka] = -1.0;
            let gi_sc = g[i] / g_scale;
            lp_b[rp] = gi_sc;
            lp_b[rn] = -gi_sc;
        }
        for j in 0..k {
            lp_a[(2 * n + j) * nv + n_eq + j] = -1.0;
        }
        lp_a[(2 * n + k) * nv + ka] = -1.0;

        let mut cone_lp = DualSimplexLp::new(nv, &lp_c, &lp_a, &lp_b);
        cone_lp.set_max_iters(degen_cone_lp_max_iters(nv));
        let lp_cert = cone_lp.solve();
        if lp_cert.status == LpStatus::Optimal
            && lp_cert.x.len() == nv
            && lp_cert.x.iter().all(|v| v.is_finite())
        {
            let x_lp = &lp_cert.x;
            lam_full.fill(0.0);
            for e in 0..n_eq {
                let row = self.raw.eq[e] as usize;
                lam_full[row] = (x_lp[e] * g_scale) / eq_scales[e];
            }
            for j in 0..k {
                if act_scales[j] > 0.0 {
                    let row = act[j] as usize;
                    lam_full[row] = (x_lp[n_eq + j].max(0.0) * g_scale) / act_scales[j];
                }
            }
            if lam_full.iter().all(|v| v.is_finite()) {
                let kr = verify_kkt_orig(&self.raw, th, z, &lam_full);
                let combined = if kr.max_scaled <= 1e-6 {
                    kr.max_scaled.max(self.max_rowwise_primal_rel(th, z))
                } else {
                    kr.max_scaled
                };
                if combined <= 5e-10 {
                    if let Some(bk) = best_kkt {
                        if combined < *bk {
                            *bk = combined;
                        }
                    }
                    z_out[..n].copy_from_slice(z);
                    return true;
                }
                record_best_kkt(best_kkt, best_z, best_reg, combined, z, cur_reg);
            }
        }
        false
    }

    /// Vertex-accelerated (`ka == n`: compact `24x24` primal LU + `LU^T` dual backsub -> `6x` faster!)
    /// + lazy EFT-IR saddle verifier for ill-conditioned problems (`cond(H) ~ 6e6`).
    #[allow(clippy::too_many_arguments)]
    #[cold]
    #[inline(never)]
    pub fn fast_saddle_verify(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
    ) -> bool {
        let d = self.n + self.n_eq + act.len();
        if d > 48 || self.m > 256 || self.n > 64 {
            return self
                .fast_saddle_verify_large_dim(th, act, z_out, best_kkt, best_z, best_reg, cur_reg);
        }
        let mut cache = QueryKktCache::default();
        self.fast_saddle_verify_cached(
            th,
            act,
            z_out,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            &mut cache,
            CpuTier::Scalar,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn fast_saddle_verify_cached(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        cache: &mut QueryKktCache,
        tier: CpuTier,
    ) -> bool {
        self.fast_saddle_verify_cached_inner(
            th, act, z_out, best_kkt, best_z, best_reg, cur_reg, cache, tier, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn fast_saddle_verify_cached_inner(
        &self,
        th: &[f64],
        act: &[u32],
        z_out: &mut [f64],
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        cache: &mut QueryKktCache,
        tier: CpuTier,
        lu_banach_tier: u8,
    ) -> bool {
        let mut bk = best_kkt;
        let mut bz = best_z;
        let mut br = best_reg;
        if self.n_eq + act.len() == self.n && self.n <= 24 {
            if let Some(ans) = self.fast_saddle_verify_vertex_cached(
                th,
                act,
                z_out,
                bk.as_deref_mut(),
                bz.as_deref_mut(),
                br.as_deref_mut(),
                cur_reg,
                cache,
                tier,
            ) {
                return ans;
            }
        }
        self.fast_saddle_verify_general_cached_with_banach(
            th,
            act,
            z_out,
            bk,
            bz,
            br,
            cur_reg,
            cache,
            tier,
            lu_banach_tier,
        )
    }

    /// Monomorphized core active-set candidate verifier (`true` iff certified KKT `<= 1e-9`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn verify_active_set_candidate_core<M: KktVerifyMode>(
        &self,
        th: &[f64],
        ru: &[f64],
        ru_f: Option<&[f32]>,
        act: &[u32],
        z_out: &mut [f64],
        use_f32_pf: bool,
        mut best_kkt: Option<&mut f64>,
        mut best_z: Option<&mut [f64]>,
        mut best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        precert: Option<u32>,
        lu_banach_tier: u8,
        mode: &mut M,
    ) -> bool {
        let k = act.len();
        if !self.well_conditioned_ru && k > 0 {
            return mode.fast_saddle_verify(
                self,
                th,
                act,
                z_out,
                best_kkt,
                best_z,
                best_reg,
                cur_reg,
                tier,
                lu_banach_tier,
            );
        }

        let mut lam = [0.0f64; 64];
        let mut lam_dyn;
        let lam_slice: &mut [f64] = if k <= 64 {
            &mut lam[..k]
        } else {
            lam_dyn = vec![0.0f64; k];
            &mut lam_dyn
        };

        let mut min_lam = 0.0f64;
        let mut max_lam = 1.0f64;
        let mut cond_ratio_val = 1.0f64;
        let mut lam_err_ub_f64 = 0.0f64;
        let mut ru_scale = if self.max_ru_est.is_finite() {
            0.0f64.max(self.max_ru_est)
        } else {
            f64::INFINITY
        };
        let mut need_saddle = false;

        if k > 0 {
            if use_f32_pf && self.well_conditioned_ru && k > 8 {
                if let Some(rf) = ru_f {
                    if !self.prefilter_kkt_f32(act, rf, tier) {
                        return false;
                    }
                }
            }
            match mode.solve_ldlt(self, act, ru, lam_slice, precert) {
                Ok((mn, mx, cond_ratio, _min_d, inv_norm_ub)) => {
                    min_lam = mn;
                    max_lam = mx;
                    cond_ratio_val = cond_ratio;
                    if (!self.well_conditioned_ru && cond_ratio < 1e-4)
                        || cond_ratio < 1e-6
                        || (self.n_eq > 0 && cond_ratio < 1e-3)
                    {
                        need_saddle = true;
                    } else {
                        let mut max_abs_ru = 0.0f64;
                        for &ci in act {
                            let ra = ru[ci as usize].abs();
                            if !ra.is_finite() {
                                max_abs_ru = f64::INFINITY;
                                break;
                            }
                            if ra > max_abs_ru {
                                max_abs_ru = ra;
                            }
                        }
                        ru_scale = if max_abs_ru.is_finite() && self.max_ru_est.is_finite() {
                            max_abs_ru.max(self.max_ru_est)
                        } else {
                            f64::INFINITY
                        };
                        let err_raw = 1e-11 * inv_norm_ub * (1.0 + ru_scale)
                            + 1e-12 * ((k as f64) / cond_ratio_val) * mx;
                        lam_err_ub_f64 = if err_raw.is_finite() && err_raw >= 0.0 {
                            err_raw
                        } else {
                            f64::INFINITY
                        };
                        if mn < -1e-6 * mx {
                            let lam_tol = 1e-6 * mx.max(self.h_inf_norm)
                                + 1e-11 * inv_norm_ub * (1.0 + ru_scale);
                            if !lam_tol.is_finite()
                                || mn >= -lam_tol
                                || ((!self.well_conditioned_ru || cond_ratio < 1e-4)
                                    && mn >= -1e-2 * mx)
                            {
                                need_saddle = true;
                            } else {
                                return false;
                            }
                        }
                    }
                }
                Err(is_sing) => {
                    if self.well_conditioned_ru && !is_sing {
                        return false;
                    }
                    need_saddle = true;
                }
            }
        }

        if !need_saddle {
            let m_form_err_scale = self.m_form_err_scale_f64(act, lam_slice);
            let p_state = simd_index::schur_primal_screen_f64(
                ru,
                &self.m_mat,
                self.m_pad,
                act,
                lam_slice,
                lam_err_ub_f64,
                m_form_err_scale,
                &self.a_row_l1,
                tier,
            );
            if p_state == 0 {
                if !self.well_conditioned_ru {
                    need_saddle = true;
                } else {
                    return false;
                }
            } else {
                let n = self.n;
                let p = self.p;
                let mut x_tmp = [0.0f64; 64];
                let mut x_dyn;
                let x_slice: &mut [f64] = if n <= 64 {
                    &mut x_tmp[..n]
                } else {
                    x_dyn = vec![0.0f64; n];
                    &mut x_dyn
                };
                let mut max_x_abs_sum = 0.0f64;
                for j in 0..n {
                    let xe0_j = self.xe0[j];
                    let mut v = xe0_j;
                    let mut abs_j = xe0_j.abs();
                    let xej = &self.xe[j * p..(j + 1) * p];
                    for d in 0..p {
                        let xejd = xej[d];
                        let td = th[d];
                        v = fmadd(xejd, td, v);
                        abs_j = fmadd(xejd.abs(), td.abs(), abs_j);
                    }
                    for (i, &c) in act.iter().enumerate() {
                        let gij = self.g_mat[(c as usize) * n + j];
                        let li = lam_slice[i];
                        v = fmadd(-gij, li, v);
                        abs_j = fmadd(gij.abs(), li.abs(), abs_j);
                    }
                    x_slice[j] = v;
                    if !abs_j.is_finite() {
                        max_x_abs_sum = f64::INFINITY;
                    } else if max_x_abs_sum.is_finite() && abs_j > max_x_abs_sum {
                        max_x_abs_sum = abs_j;
                    }
                }
                if self.n_eq == 0
                    && self.well_conditioned_ru
                    && p_state == 1
                    && min_lam >= 0.0
                    && cond_ratio_val >= 1e-4
                    && max_lam < 1e4
                {
                    let mut lam_l1 = 0.0f64;
                    for &lv in lam_slice.iter() {
                        let la = lv.abs();
                        if !la.is_finite() {
                            lam_l1 = f64::INFINITY;
                            break;
                        }
                        lam_l1 += la;
                    }
                    let mut max_act_diag = 0.0f64;
                    for &ci in act {
                        let diag = self.m_mat[(ci as usize) * self.m_pad + (ci as usize)];
                        if !diag.is_finite() || diag < 0.0 {
                            max_act_diag = f64::INFINITY;
                            break;
                        }
                        if diag > max_act_diag {
                            max_act_diag = diag;
                        }
                    }
                    let th_in_dom = self.raw.thmin.len() >= p
                        && self.raw.thmax.len() >= p
                        && (0..p).all(|d| {
                            let td = th[d];
                            let lo = self.raw.thmin[d];
                            let hi = self.raw.thmax[d];
                            if !(td.is_finite() && lo.is_finite() && hi.is_finite() && lo <= hi) {
                                return false;
                            }
                            let s_raw = 0.5 * hi - 0.5 * lo;
                            let dom_pad = if s_raw.is_finite() && s_raw > 0.0 {
                                1e-3 * s_raw
                            } else {
                                1.0
                            };
                            let tm = lo.abs().max(hi.abs()) + dom_pad;
                            tm.is_finite() && td.abs() <= tm
                        });
                    let sd_lb = 1.0 + self.h_inf_norm;
                    let stat_ub = (self.xe_stat_err + self.g_stat_err * lam_l1) / sd_lb
                        + ((n + p + k + 4) as f64)
                            * f64::EPSILON
                            * (max_x_abs_sum + (self.a_inf_norm * lam_l1) / sd_lb)
                        + 5.0e-12;
                    let m_form_err = m_form_err_scale * self.a_inf_norm;
                    let prim_shared = (((p + k + 3) as f64) * max_x_abs_sum
                        + ((n + 1) as f64) * self.g_max_abs * lam_l1)
                        * f64::EPSILON
                        * self.a_inf_norm
                        + 2.0 * (n as f64) * self.g_stat_err * self.g_max_abs * lam_l1
                        + m_form_err;
                    let prim_act_ub = ((2 * k + 4) as f64) * f64::EPSILON * max_act_diag * lam_l1
                        + prim_shared
                        + 1.0e-11;
                    let prim_inact_ub =
                        ((k + 2) as f64) * f64::EPSILON * (ru_scale + self.max_m_abs * lam_l1)
                            + prim_shared
                            + 2.0e-11;
                    let comp_ub = (prim_act_ub * (1.0 + max_lam)
                        + ((k + 2) as f64)
                            * f64::EPSILON
                            * (self.max_m_abs * lam_l1)
                            * (1.0 + max_lam))
                        / sd_lb;
                    let inputs_ok = th_in_dom
                        && x_slice[..n].iter().all(|v| v.is_finite())
                        && self.g_stat_err.is_finite()
                        && self.g_stat_err >= 0.0
                        && self.xe_stat_err.is_finite()
                        && self.xe_stat_err >= 0.0
                        && self.g_max_abs.is_finite()
                        && self.g_max_abs >= 0.0
                        && self.h_inf_norm.is_finite()
                        && self.h_inf_norm >= 0.0
                        && self.h_inf_norm <= 1.0e295
                        && self.a_inf_norm.is_finite()
                        && self.a_inf_norm >= 0.0
                        && self.max_m_abs.is_finite()
                        && self.max_m_abs >= 0.0
                        && m_form_err_scale.is_finite()
                        && m_form_err_scale >= 0.0
                        && ru_scale.is_finite()
                        && ru_scale >= 0.0
                        && lam_l1.is_finite()
                        && max_act_diag.is_finite()
                        && max_x_abs_sum.is_finite();
                    if inputs_ok
                        && m_form_err.is_finite()
                        && m_form_err <= 2.5e-10
                        && stat_ub.is_finite()
                        && stat_ub <= 2.5e-10
                        && prim_act_ub.is_finite()
                        && prim_act_ub <= 2.5e-10
                        && prim_inact_ub.is_finite()
                        && prim_inact_ub <= 2.5e-10
                        && comp_ub.is_finite()
                        && comp_ub <= 2.5e-10
                    {
                        z_out[..n].copy_from_slice(x_slice);
                        return true;
                    }
                }

                for lv in lam_slice.iter_mut() {
                    if *lv < 0.0 {
                        *lv = 0.0;
                    }
                }
                let kr_val = mode.verify_kkt_schur(self, th, act, lam_slice, x_slice);
                let thresh = if self.well_conditioned_ru {
                    5e-10
                } else {
                    1e-10
                };
                if kr_val <= thresh {
                    z_out[..n].copy_from_slice(x_slice);
                    return true;
                }
                let kkt_escalate_tol = (1e-4f64).max(1e-11 * self.a_inf_norm * (1.0 + max_lam));
                if !kkt_escalate_tol.is_finite()
                    || !kr_val.is_finite()
                    || kr_val < kkt_escalate_tol
                    || !self.well_conditioned_ru
                {
                    need_saddle = true;
                } else {
                    record_best_kkt(
                        best_kkt.as_deref_mut(),
                        best_z.as_deref_mut(),
                        best_reg.as_deref_mut(),
                        kr_val,
                        x_slice,
                        cur_reg,
                    );
                    return false;
                }
            }
        }

        if need_saddle {
            return mode.fast_saddle_verify(
                self,
                th,
                act,
                z_out,
                best_kkt,
                best_z,
                best_reg,
                cur_reg,
                tier,
                lu_banach_tier,
            );
        }
        false
    }

    /// Unified deterministic active-set candidate verifier (`true` iff certified KKT `<= 1e-9`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_active_set_candidate(
        &self,
        th: &[f64],
        ru: &[f64],
        ru_f: Option<&[f32]>,
        act: &[u32],
        z_out: &mut [f64],
        use_f32_pf: bool,
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
    ) -> bool {
        let mut mode = UncachedMode;
        self.verify_active_set_candidate_core(
            th, ru, ru_f, act, z_out, use_f32_pf, best_kkt, best_z, best_reg, cur_reg, tier, None,
            0, &mut mode,
        )
    }

    /// Fast cached active-set verifier (zero-alloc AVX2 LU + cached LDLT + Higham fast-then-EFT KKT).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_active_set_candidate_cached(
        &self,
        th: &[f64],
        ru: &[f64],
        ru_f: Option<&[f32]>,
        act: &[u32],
        z_out: &mut [f64],
        use_f32_pf: bool,
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        cache: &mut QueryKktCache,
    ) -> bool {
        self.verify_active_set_candidate_cached_with_precert(
            th, ru, ru_f, act, z_out, use_f32_pf, best_kkt, best_z, best_reg, cur_reg, tier, cache,
            None,
        )
    }

    /// Fast cached active-set verifier with optional offline BF16 Banach LDLT pre-certification hint
    /// (`banach_hint = active_sets.banach_hint(region_id)`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_active_set_candidate_cached_with_precert(
        &self,
        th: &[f64],
        ru: &[f64],
        ru_f: Option<&[f32]>,
        act: &[u32],
        z_out: &mut [f64],
        use_f32_pf: bool,
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        cache: &mut QueryKktCache,
        banach_hint: Option<u32>,
    ) -> bool {
        self.verify_active_set_candidate_cached_with_hints(
            th,
            ru,
            ru_f,
            act,
            z_out,
            use_f32_pf,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            tier,
            cache,
            banach_hint,
            false,
        )
    }

    /// Fast cached active-set verifier with both offline BF16 Banach LDLT pre-certification hint
    /// (`banach_hint`) and offline Banach LU+EFT-IR Tier-0+ flag (`lu_banach_certified`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_active_set_candidate_cached_with_hints(
        &self,
        th: &[f64],
        ru: &[f64],
        ru_f: Option<&[f32]>,
        act: &[u32],
        z_out: &mut [f64],
        use_f32_pf: bool,
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        cache: &mut QueryKktCache,
        banach_hint: Option<u32>,
        lu_banach_certified: bool,
    ) -> bool {
        self.verify_active_set_candidate_cached_with_tier(
            th,
            ru,
            ru_f,
            act,
            z_out,
            use_f32_pf,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            tier,
            cache,
            banach_hint,
            if lu_banach_certified { 2 } else { 0 },
        )
    }

    /// Internal fast cached verifier accepting the two-tier Banach LU+EFT-IR class (`0`, `1` = 4-iter, `2` = 18-iter).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_active_set_candidate_cached_with_tier(
        &self,
        th: &[f64],
        ru: &[f64],
        ru_f: Option<&[f32]>,
        act: &[u32],
        z_out: &mut [f64],
        use_f32_pf: bool,
        best_kkt: Option<&mut f64>,
        best_z: Option<&mut [f64]>,
        best_reg: Option<&mut u32>,
        cur_reg: u32,
        tier: CpuTier,
        cache: &mut QueryKktCache,
        banach_hint: Option<u32>,
        lu_banach_tier: u8,
    ) -> bool {
        let mut mode = CachedMode(cache);
        self.verify_active_set_candidate_core(
            th,
            ru,
            ru_f,
            act,
            z_out,
            use_f32_pf,
            best_kkt,
            best_z,
            best_reg,
            cur_reg,
            tier,
            banach_hint,
            lu_banach_tier,
            &mut mode,
        )
    }
}

#[cfg(test)]
mod saddle_fast_reject_tests {
    use super::*;
    use empqp_core::types::MpqpRaw;

    #[test]
    fn test_ill_cond_d16_saddle_cert_finite_fast_reject_and_true_accept() {
        // High-condition strictly convex QP (`n = 9, m = 9, p = 2, n_eq = 0`, `cond(H) = 6.25e6`):
        //   H = diag(d_h^2), A = diag(d_h), d_h[1] = 2500.0, d_h[j != 1] = 1.0.
        // True active set at th = [0.5, 0.5]: W* = [0, 1, 2, 3, 4, 5, 6] (k = 7 < n = 9),
        // with z*_j = 1 / d_h[j], lam*_{0..7} = 1.0 > 0, and slacks b[7] = 6.0, b[8] = 6.0.
        // `saddle_cond_ub > 1e7 >> 1e5`, so the old `saddle_well_cond` cap blocked fast reject;
        // `saddle_cert_finite` MUST fast-reject obvious dual- and primal-infeasible candidates
        // WITHOUT calling `ensure_eft_kkt_cache` (`!cache.eft_ready`), while certifying `W*`!
        let n = 9usize;
        let m = 9usize;
        let p = 2usize;
        let mut d_h = [1.0f64; 9];
        d_h[1] = 2500.0;
        let mut h = vec![0.0f64; n * n];
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![0.0f64; m];
        let mut f = vec![0.0f64; n];
        let mut z_star = [0.0f64; 9];
        for i in 0..n {
            h[i * n + i] = d_h[i] * d_h[i];
            a[i * n + i] = d_h[i];
            z_star[i] = 1.0 / d_h[i];
            if i < 7 {
                b[i] = 1.0;
                f[i] = -2.0 * d_h[i];
            } else {
                b[i] = 6.0;
                f[i] = -d_h[i];
            }
        }
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f,
            f_th: vec![0.0; n * p],
            a,
            b,
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp = SchurQpCore::try_from_raw(&raw).expect("d=16 ill-cond SchurQpCore");
        assert!(
            !qp.well_conditioned_ru,
            "cond(H) = 6.25e6 must have !well_conditioned_ru"
        );
        let th = [0.5, 0.5];
        let act_true = [0u32, 1, 2, 3, 4, 5, 6];
        let act_false_dual = [0u32, 1, 2, 3, 4, 5, 6, 7]; // forces lam_7 = -5.0
        let act_false_prim = [1u32, 2, 3, 4, 5, 6]; // forces z_0 = 2.0 > b_0 = 1.0 (lam >= 0)
        let act_false_vertex = [0u32, 1, 2, 3, 4, 5, 6, 7, 8]; // k == n false vertex

        // Confirm `saddle_cond_ub > 1e5` while `lu_cert_bounds` certifies finite `inv_inf_ub` & `rho_ir < 1`.
        let all_w_dual: Vec<usize> = act_false_dual.iter().map(|&c| c as usize).collect();
        let d_dual = n + all_w_dual.len();
        let mut kmat = vec![0.0f64; d_dual * d_dual];
        qp.fill_saddle_kkt(&all_w_dual, &mut kmat);
        let k_inf = matrix_inf_norm(&kmat, d_dual);
        let mut lu = kmat.clone();
        let mut piv: Vec<usize> = (0..d_dual).collect();
        assert!(simd_index::pivoted_lu_factor_f64(
            &mut lu,
            &mut piv,
            d_dual,
            1e-15,
            CpuTier::Scalar
        ));
        let bnd = lu_cert_bounds(&lu, d_dual);
        assert!(bnd.inv_inf_ub.is_finite() && bnd.inv_inf_ub > 0.0 && bnd.rho_ir < 1.0);
        assert!(
            bnd.inv_inf_ub * k_inf > 1e5,
            "fixture must exceed old saddle_well_cond 1e5 cap (got {:e})",
            bnd.inv_inf_ub * k_inf
        );

        for tier in [CpuTier::Scalar, CpuTier::active()] {
            // 1. False dual candidate fast-rejected in Gate 1 WITHOUT touching EFT cache.
            let mut cache = QueryKktCache::default();
            let mut z = [0.0f64; 9];
            assert!(
                !qp.fast_saddle_verify_general_cached_with_banach(
                    &th,
                    &act_false_dual,
                    &mut z,
                    None,
                    None,
                    None,
                    0,
                    &mut cache,
                    tier,
                    2,
                ),
                "false dual candidate must reject on tier={tier:?}"
            );
            assert!(
                !cache.eft_ready,
                "false dual candidate must fast-reject BEFORE ensure_eft_kkt_cache on tier={tier:?}"
            );

            // 2. False primal candidate (all lam >= 0) fast-rejected in Gate 2 WITHOUT EFT cache.
            cache.reset();
            z = [0.0; 9];
            assert!(
                !qp.fast_saddle_verify_general_cached_with_banach(
                    &th,
                    &act_false_prim,
                    &mut z,
                    None,
                    None,
                    None,
                    0,
                    &mut cache,
                    tier,
                    2,
                ),
                "false primal candidate must reject on tier={tier:?}"
            );
            assert!(
                !cache.eft_ready,
                "false primal candidate must fast-reject BEFORE ensure_eft_kkt_cache on tier={tier:?}"
            );

            // 3. False `k == n` vertex fast-rejected directly by `fast_saddle_verify_vertex_cached`.
            cache.reset();
            z = [0.0; 9];
            assert_eq!(
                qp.fast_saddle_verify_vertex_cached(
                    &th,
                    &act_false_vertex,
                    &mut z,
                    None,
                    None,
                    None,
                    0,
                    &mut cache,
                    tier,
                ),
                Some(false),
                "false k==n vertex must return Some(false) without falling into 2n x 2n saddle"
            );
            assert!(!cache.eft_ready);

            // 4. True active set `W*` certifies 100% accurately on both tiers.
            cache.reset();
            z = [0.0; 9];
            assert!(
                qp.fast_saddle_verify_general_cached_with_banach(
                    &th, &act_true, &mut z, None, None, None, 0, &mut cache, tier, 2,
                ),
                "true d=16 ill-cond active set must certify on tier={tier:?}"
            );
            for j in 0..n {
                assert!(
                    (z[j] - z_star[j]).abs() <= 1e-12,
                    "z[{j}] mismatch on tier={tier:?}: {} vs {}",
                    z[j],
                    z_star[j]
                );
            }
        }
    }

    #[test]
    fn test_primal_degenerate_primal_infeasible_fast_reject_and_valid_accept() {
        // 1. Degenerate primal-infeasible active set (`k = 3 > n = 2`):
        //    A_0: z0 <= 0, A_1: z1 <= 0, A_2: z0 + z1 <= 0, A_3: z0 + z1 <= -2.0.
        //    Active set [0, 1, 2] yields unique basis primal z_B = [0, 0], which violates A_3
        //    by +2.0 -> MUST fast-reject before DualSimplexLp!
        let raw_infeas = MpqpRaw {
            n: 2,
            m: 4,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![-1.0, -1.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            b: vec![0.0, 0.0, 0.0, -2.0],
            b_th: vec![0.0; 4],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp_infeas = SchurQpCore::try_from_raw(&raw_infeas).expect("qp_infeas");
        let th = [0.5];
        let act_bad = [0u32, 1, 2];
        let mut z = [9.0f64; 2];
        assert!(
            !qp_infeas
                .verify_primal_degenerate_active_set(&th, &act_bad, &mut z, None, None, None, 0),
            "primal-infeasible degenerate active set must fast-reject"
        );
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let mut cache = QueryKktCache::default();
            assert!(!qp_infeas.fast_saddle_verify_general_cached(
                &th, &act_bad, &mut z, None, None, None, 0, &mut cache, tier
            ));
        }

        // 2. Valid primal-degenerate active sets requiring DualSimplexLp cone recovery:
        //    A_0: z0 <= 0, A_1: z1 <= 0, A_2: z0 - z1 <= 0, A_3: z0 + z1 <= 0 (all 4 truly
        //    active at z* = [0, 0]); H = I, f = [-0.5, -1.0] => -f = [0.5, 1.0].
        //    Valid KKT multipliers include lam = [0.5, 1.0, 0.0, 0.0] (valid for both [0, 1, 2]
        //    and [0, 1, 2, 3]) and lam = [0.0, 0.5, 0.0, 0.5] (for [0, 1, 2, 3]).
        //    MGS picks basis_w = [2, 0] for [0, 1, 2] (lam_2 = -1.0 < 0) and basis_w = [2, 3]
        //    for [0, 1, 2, 3] (lam_2 = -0.25 < 0), forcing DualSimplexLp to recover lam >= 0.
        let raw_valid = MpqpRaw {
            n: 2,
            m: 4,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![-0.5, -1.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0],
            b: vec![0.0, 0.0, 0.0, 0.0],
            b_th: vec![0.0; 4],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp_valid = SchurQpCore::try_from_raw(&raw_valid).expect("qp_valid");
        for act_ok in [&[0u32, 1, 2][..], &[0u32, 1, 2, 3][..]] {
            z = [9.0; 2];
            assert!(
                qp_valid
                    .verify_primal_degenerate_active_set(&th, act_ok, &mut z, None, None, None, 0),
                "valid degenerate active set {act_ok:?} must certify via DualSimplexLp"
            );
            assert!(z[0].abs() <= 1e-12 && z[1].abs() <= 1e-12);
            for tier in [CpuTier::Scalar, CpuTier::active()] {
                let mut cache = QueryKktCache::default();
                z = [9.0; 2];
                assert!(
                    qp_valid.fast_saddle_verify_general_cached(
                        &th, act_ok, &mut z, None, None, None, 0, &mut cache, tier,
                    ),
                    "valid degenerate {act_ok:?} must certify via saddle on tier={tier:?}"
                );
                assert!(z[0].abs() <= 1e-12 && z[1].abs() <= 1e-12);
            }
        }

        // 3. Strictly inactive constraint A_3: z0 + z1 <= 0.5 (slack = -0.5 at z* = [0, 0]):
        //    - True degenerate active set [0, 1, 2] MUST still certify (Step-0 fast primal reject
        //      never falsely rejects negative slacks on non-active constraints).
        //    - Fake degenerate active set [0, 1, 2, 3] falsely claims strictly inactive A_3 is
        //      active; MGS selects basis_w = [2, 3], solving z = [0.25, 0.25] which violates
        //      A_0: z0 <= 0 by +0.25, so it MUST be rejected and never falsely certified.
        let raw_with_slack = MpqpRaw {
            b: vec![0.0, 0.0, 0.0, 0.5],
            ..raw_valid
        };
        let qp_with_slack = SchurQpCore::try_from_raw(&raw_with_slack).expect("qp_with_slack");
        let act_ok = [0u32, 1, 2];
        let act_fake = [0u32, 1, 2, 3];
        z = [9.0; 2];
        assert!(
            qp_with_slack
                .verify_primal_degenerate_active_set(&th, &act_ok, &mut z, None, None, None, 0),
            "valid degenerate [0, 1, 2] with inactive negative-slack A_3 must certify"
        );
        assert!(z[0].abs() <= 1e-12 && z[1].abs() <= 1e-12);

        z = [9.0; 2];
        assert!(
            !qp_with_slack
                .verify_primal_degenerate_active_set(&th, &act_fake, &mut z, None, None, None, 0),
            "fake degenerate [0, 1, 2, 3] with strictly inactive A_3 must reject"
        );
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let mut cache = QueryKktCache::default();
            z = [9.0; 2];
            assert!(
                !qp_with_slack.fast_saddle_verify_general_cached(
                    &th, &act_fake, &mut z, None, None, None, 0, &mut cache, tier,
                ),
                "fake degenerate [0, 1, 2, 3] with inactive A_3 must reject on tier={tier:?}"
            );
        }
    }
}
