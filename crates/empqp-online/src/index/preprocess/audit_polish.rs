//! Offline primal law audit, single-pass parallel Banach LDLT pre-certification,
//! and exact single-factorization 106-bit EFT-IR saddle-point law polish.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use empqp_core::cpu::{fmadd, CpuTier, HugeVec};
use empqp_core::eft::eft_dot_value;
use empqp_core::linalg::verify_kkt_orig;
use empqp_core::types::{ExplicitSolution, ProblemClass, RegionFlags};

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch, EvalPrecision};
use crate::evaluator_simd;
use crate::solver::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use super::active_sets::CompactActiveSets;
use super::lu_banach::solve_kkt_affine_law_eft_ir;
use super::schur_core::SchurQpCore;
use super::INDEX_KKT_CERT_TOL;

/// Offline audit & saddle-point law polish results (including ill-conditioned saddle systems).
#[derive(Clone, Debug, Default)]
pub struct RawLawAudit {
    /// `true` => raw law is steep/unpolishable; MUST use deterministic exact runtime saddle solve.
    pub is_bad: Vec<bool>,
    /// Rescued exact laws (`region_id -> [F_z (n*p), g_z (n)]`).
    pub polished_fg: HashMap<u32, Vec<f64>>,
    pub n_raw_bad: usize,
    pub n_polished_ok: usize,
    pub n_bad: usize,
}

impl RawLawAudit {
    /// Borrow `(F_z, g_z)` for region `r`, returning the polished law when available.
    #[inline]
    pub fn get_fg<'a>(
        &'a self,
        sol: &'a ExplicitSolution,
        r: usize,
    ) -> Option<(&'a [f64], &'a [f64])> {
        let np = sol.n * sol.p;
        if let Some(buf) = self.polished_fg.get(&(r as u32)) {
            return Some((&buf[..np], &buf[np..np + sol.n]));
        }
        sol.region_law(r)
    }

    /// Run parallel offline law audit & saddle-point polish using `qp` (or empty audit if `qp` is `None`).
    pub fn run(
        sol: &ExplicitSolution,
        qp: Option<&SchurQpCore>,
        kkt_thresh: f64,
        threads: usize,
    ) -> Self {
        Self::run_with_banach_precert(sol, qp, kkt_thresh, threads, None)
    }

    /// Run single-pass parallel offline law audit + saddle-point polish while simultaneously
    /// populating `active_sets.ldlt_banach_bf16` with packed BF16 offline Banach LDLT hints
    /// whenever `qp.well_conditioned_ru` holds and at least one region has `cond_raw < 2e-4`
    /// (`0 B` allocated when unused).
    pub(super) fn run_with_banach_precert(
        sol: &ExplicitSolution,
        qp: Option<&SchurQpCore>,
        kkt_thresh: f64,
        threads: usize,
        mut active_sets: Option<&mut CompactActiveSets>,
    ) -> Self {
        let nr = sol.n_regions;
        let (n, p) = (sol.n, sol.p);
        let want_banach =
            active_sets.is_some() && qp.is_some_and(|q| q.well_conditioned_ru) && nr > 0;

        if !sol.has_primal_laws() {
            if want_banach {
                if let (Some(qp), Some(aset)) = (qp, active_sets.as_deref_mut()) {
                    let mut banach_buf = vec![CompactActiveSets::BANACH_BF16_NOT_COMPUTED; nr];
                    let any_triggered = AtomicBool::new(false);
                    {
                        let aset_ro: &CompactActiveSets = aset;
                        let precert_one = |r: usize, act_buf: &mut Vec<u32>| -> u32 {
                            act_buf.resize(qp.m, 0);
                            let k = aset_ro.decode(r, act_buf);
                            act_buf.truncate(k);
                            if k == 0 || k > 32 {
                                return CompactActiveSets::BANACH_BF16_NOT_COMPUTED;
                            }
                            match qp.solve_ldlt_f64_for_audit(act_buf, None, &mut [], true) {
                                Ok((_, packed, triggered)) => {
                                    if triggered {
                                        any_triggered.store(true, Ordering::Relaxed);
                                    }
                                    packed
                                }
                                Err(_) => CompactActiveSets::BANACH_BF16_UNCERTIFIED,
                            }
                        };
                        let (n_threads, chunk_r) = resolve_parallel_batch_plan(nr, threads);
                        if n_threads <= 1 || nr < 1024 {
                            let mut act_buf = Vec::with_capacity(qp.m);
                            for (r, slot) in banach_buf.iter_mut().enumerate() {
                                *slot = precert_one(r, &mut act_buf);
                            }
                        } else {
                            let mut chunks = Vec::with_capacity(n_threads);
                            let mut rem = banach_buf.as_mut_slice();
                            let mut r_off = 0usize;
                            while !rem.is_empty() {
                                let take = chunk_r.min(rem.len());
                                let (h, t) = rem.split_at_mut(take);
                                chunks.push((r_off, h));
                                r_off += take;
                                rem = t;
                            }
                            run_scoped_batch(chunks, |(base, dst)| {
                                let mut act_buf = Vec::with_capacity(qp.m);
                                for (local, slot) in dst.iter_mut().enumerate() {
                                    *slot = precert_one(base + local, &mut act_buf);
                                }
                            });
                        }
                    }
                    if any_triggered.load(Ordering::Relaxed) {
                        aset.ldlt_banach_bf16 = HugeVec::from_slice(&banach_buf);
                    }
                }
            }
            return Self {
                is_bad: vec![true; nr],
                polished_fg: HashMap::new(),
                n_raw_bad: nr,
                n_polished_ok: 0,
                n_bad: nr,
            };
        }
        let Some(qp) = qp else {
            return Self {
                is_bad: vec![false; nr],
                polished_fg: HashMap::new(),
                n_raw_bad: 0,
                n_polished_ok: 0,
                n_bad: 0,
            };
        };

        let fmax_cap = if qp.well_conditioned_ru { 1e5 } else { 3e3 };
        let cond_cap = if qp.well_conditioned_ru { 1e-6 } else { 5e-5 };
        let mut need_polish = vec![false; nr];
        let mut banach_buf = if want_banach {
            vec![CompactActiveSets::BANACH_BF16_NOT_COMPUTED; nr]
        } else {
            Vec::new()
        };
        let any_triggered = AtomicBool::new(false);

        {
            let aset_ro: Option<&CompactActiveSets> = active_sets.as_deref();
            let check_one = |r: usize,
                             ru_buf: &mut [f64],
                             lam_w: &mut Vec<f64>,
                             lam_full: &mut [f64],
                             z_raw: &mut [f64],
                             z_pol: &mut [f64],
                             act_buf: &mut Vec<u32>,
                             banach_slot: Option<&mut u32>|
             -> bool {
                if let Some(aset) = aset_ro {
                    act_buf.resize(qp.m, 0);
                    let k = aset.decode(r, act_buf);
                    act_buf.truncate(k);
                } else {
                    act_buf.clear();
                    for &c in sol.region_active_set(r) {
                        let ci = c as usize;
                        if ci < qp.m && !qp.is_eq[ci] {
                            act_buf.push(c);
                        }
                    }
                }
                let k = act_buf.len();

                let mut early_bad = sol
                    .region_flags
                    .get(r)
                    .is_some_and(|&f| (f & RegionFlags::USED_QR_PROTECTION) != 0);
                if !early_bad {
                    if let Some((f_r, g_r)) = sol.region_law(r) {
                        let mut fmax = 0.0f64;
                        for &v in f_r {
                            if !v.is_finite() {
                                early_bad = true;
                                break;
                            }
                            fmax = fmax.max(v.abs());
                        }
                        if !early_bad {
                            for &v in g_r {
                                if !v.is_finite() {
                                    early_bad = true;
                                    break;
                                }
                                fmax = fmax.max(v.abs());
                            }
                        }
                        if fmax > fmax_cap {
                            early_bad = true;
                        }
                    } else {
                        early_bad = true;
                    }
                }
                if early_bad {
                    if let Some(slot) = banach_slot {
                        if k > 0 && k <= 32 {
                            match qp.solve_ldlt_f64_for_audit(act_buf, None, &mut [], true) {
                                Ok((_, packed, triggered)) => {
                                    if triggered {
                                        any_triggered.store(true, Ordering::Relaxed);
                                    }
                                    *slot = packed;
                                }
                                Err(_) => {
                                    *slot = CompactActiveSets::BANACH_BF16_UNCERTIFIED;
                                }
                            }
                        }
                    }
                    return true;
                }

                let cr = sol.region_cheb_center(r);
                lam_w.resize(k, 0.0);
                if k > 0 {
                    let mut vl = [0u64; 2];
                    let mut vs = [0u64; 2];
                    // Single `compute_ru` + single `LDL^T` pass (also produces BF16 Banach hint when enabled).
                    qp.compute_ru(cr, ru_buf, None, &mut vl, &mut vs, CpuTier::Scalar);
                    match qp.solve_ldlt_f64_for_audit(act_buf, Some(ru_buf), lam_w, want_banach) {
                        Ok((cratio, packed, triggered)) => {
                            if let Some(slot) = banach_slot {
                                *slot = packed;
                            }
                            if triggered {
                                any_triggered.store(true, Ordering::Relaxed);
                            }
                            if cratio < cond_cap {
                                return true;
                            }
                        }
                        Err(_) => {
                            if let Some(slot) = banach_slot {
                                if k <= 32 {
                                    *slot = CompactActiveSets::BANACH_BF16_UNCERTIFIED;
                                }
                            }
                            return true;
                        }
                    }
                }

                sol.eval_primal(r, cr, z_raw);
                let ok_lam = if qp.well_conditioned_ru {
                    // Reuse the exact `lam_w` already computed above (zero duplicate `compute_ru`/`LDL^T`).
                    for lv in lam_w.iter_mut() {
                        if *lv < 0.0 {
                            *lv = 0.0;
                        }
                    }
                    qp.fill_full_lambda_from_schur(cr, act_buf, lam_w, lam_full);
                    true
                } else {
                    let ok = qp.solve_saddle_exact(cr, act_buf, z_pol, None, Some(lam_full));
                    if ok {
                        for i in 0..qp.m {
                            if !qp.is_eq[i] && lam_full[i] < 0.0 {
                                lam_full[i] = 0.0;
                            }
                        }
                    }
                    ok
                };
                if !ok_lam {
                    return true;
                }
                let kr = verify_kkt_orig(&qp.raw, cr, z_raw, lam_full);
                !kr.max_scaled.is_finite() || kr.max_scaled > kkt_thresh
            };

            let (n_threads, chunk_r) = resolve_parallel_batch_plan(nr, threads);
            if n_threads <= 1 || nr < 1024 {
                let mut ru_buf = vec![0.0f64; qp.m_pad];
                let mut lam_w = Vec::with_capacity(n + 4);
                let mut lam_full = vec![0.0f64; qp.m];
                let mut z_raw = vec![0.0f64; n];
                let mut z_pol = vec![0.0f64; n];
                let mut act_buf = Vec::with_capacity(n + 4);
                for (r, slot) in need_polish.iter_mut().enumerate() {
                    let b_slot = banach_buf.get_mut(r);
                    *slot = check_one(
                        r,
                        &mut ru_buf,
                        &mut lam_w,
                        &mut lam_full,
                        &mut z_raw,
                        &mut z_pol,
                        &mut act_buf,
                        b_slot,
                    );
                }
            } else {
                let mut chunks = Vec::with_capacity(n_threads);
                let mut rem = need_polish.as_mut_slice();
                let mut rem_b = banach_buf.as_mut_slice();
                let mut r_off = 0usize;
                while !rem.is_empty() {
                    let take = chunk_r.min(rem.len());
                    let (h, t) = rem.split_at_mut(take);
                    let (bh, bt) = if want_banach {
                        let (a, b) = rem_b.split_at_mut(take);
                        (Some(a), b)
                    } else {
                        (None, rem_b)
                    };
                    chunks.push((r_off, h, bh));
                    r_off += take;
                    rem = t;
                    rem_b = bt;
                }
                run_scoped_batch(chunks, |(base, dst, mut dst_b)| {
                    let mut ru_buf = vec![0.0f64; qp.m_pad];
                    let mut lam_w = Vec::with_capacity(n + 4);
                    let mut lam_full = vec![0.0f64; qp.m];
                    let mut z_raw = vec![0.0f64; n];
                    let mut z_pol = vec![0.0f64; n];
                    let mut act_buf = Vec::with_capacity(n + 4);
                    for (local, slot) in dst.iter_mut().enumerate() {
                        let b_slot = dst_b.as_deref_mut().map(|s| &mut s[local]);
                        *slot = check_one(
                            base + local,
                            &mut ru_buf,
                            &mut lam_w,
                            &mut lam_full,
                            &mut z_raw,
                            &mut z_pol,
                            &mut act_buf,
                            b_slot,
                        );
                    }
                });
            }
        }

        if want_banach && any_triggered.load(Ordering::Relaxed) {
            if let Some(aset) = active_sets {
                aset.ldlt_banach_bf16 = HugeVec::from_slice(&banach_buf);
            }
        }

        let bad_list: Vec<usize> = need_polish
            .iter()
            .enumerate()
            .filter_map(|(r, &b)| b.then_some(r))
            .collect();
        let n_raw_bad = bad_list.len();
        let mut is_bad = vec![false; nr];
        let mut polished_fg = HashMap::new();
        let mut n_polished_ok = 0usize;
        let mut n_bad = 0usize;

        if !bad_list.is_empty() {
            let polish_one = |r: usize| -> Option<Vec<f64>> {
                let mut act = Vec::new();
                for &c in sol.region_active_set(r) {
                    let ci = c as usize;
                    if ci < qp.m && !qp.is_eq[ci] {
                        act.push(c);
                    }
                }
                let fg = qp.solve_saddle_law_direct(&act)?;
                let g_off = n * p;
                let fmax = fg.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
                if !fmax.is_finite() || fmax > fmax_cap {
                    return None;
                }

                // Verify polished law with EXACT 53-bit runtime evaluation across center + 2*p probes!
                let cr = sol.region_cheb_center(r);
                let rad = sol.cheb_radii_norm[r];
                let mut th_t = vec![0.0f64; p];
                let mut z_ev = vec![0.0f64; n];
                let mut z_ex = vec![0.0f64; n];
                let mut lam_ex = vec![0.0f64; qp.m];
                for pi in 0..=(2 * p) {
                    th_t.copy_from_slice(cr);
                    if pi > 0 {
                        let ax = (pi - 1) / 2;
                        let sgn = if ((pi - 1) & 1) != 0 { -1.0 } else { 1.0 };
                        let sc = sol.theta_scale.get(ax).copied().unwrap_or(1.0);
                        th_t[ax] += sgn * 0.5 * rad * sc;
                    }
                    for i in 0..n {
                        let mut acc = fg[g_off + i];
                        let row = &fg[i * p..(i + 1) * p];
                        for j in 0..p {
                            acc = fmadd(row[j], th_t[j], acc);
                        }
                        z_ev[i] = acc;
                    }
                    if !qp.solve_saddle_exact(&th_t, &act, &mut z_ex, None, Some(&mut lam_ex)) {
                        return None;
                    }
                    for i in 0..qp.m {
                        if !qp.is_eq[i] && lam_ex[i] < 0.0 {
                            lam_ex[i] = 0.0;
                        }
                    }
                    let kr = verify_kkt_orig(&qp.raw, &th_t, &z_ev, &lam_ex);
                    if !kr.max_scaled.is_finite() || kr.max_scaled > kkt_thresh {
                        return None;
                    }
                }
                Some(fg)
            };

            let mut results: Vec<Option<Vec<f64>>> = vec![None; bad_list.len()];
            let (nt_p, chunk_p) = resolve_parallel_batch_plan(bad_list.len(), threads);
            if nt_p <= 1 || bad_list.len() < 64 {
                for (idx, &r) in bad_list.iter().enumerate() {
                    results[idx] = polish_one(r);
                }
            } else {
                let mut chunks = Vec::with_capacity(nt_p);
                let mut rem_ids = bad_list.as_slice();
                let mut rem_res = results.as_mut_slice();
                while !rem_ids.is_empty() {
                    let take = chunk_p.min(rem_ids.len());
                    let (ih, it) = rem_ids.split_at(take);
                    let (rh, rt) = rem_res.split_at_mut(take);
                    chunks.push((ih, rh));
                    rem_ids = it;
                    rem_res = rt;
                }
                run_scoped_batch(chunks, |(ids, dst)| {
                    for (local, &r) in ids.iter().enumerate() {
                        dst[local] = polish_one(r);
                    }
                });
            }

            for (idx, &r) in bad_list.iter().enumerate() {
                if let Some(fg) = results[idx].take() {
                    polished_fg.insert(r as u32, fg);
                    n_polished_ok += 1;
                } else {
                    is_bad[r] = true;
                    n_bad += 1;
                }
            }
        }

        Self {
            is_bad,
            polished_fg,
            n_raw_bad,
            n_polished_ok,
            n_bad,
        }
    }
}

/// Hardened in-place single-factorization 106-bit EFT-IR law polish for `ExplicitSolution` tables
/// (used by [`crate::HybridEvaluator`] and offline tooling; immune to big-M residual masking).
pub fn polish_solution_laws_in_place(
    sol: &mut ExplicitSolution,
    online: &OnlineSolver,
    scale_eff: &[f64],
) {
    if online.problem_class() != ProblemClass::StrictConvexQp || !sol.has_primal_laws() {
        return;
    }
    let raw = online.raw();
    let (n, m, p, nr, np) = (raw.n, raw.m, raw.p, sol.n_regions, raw.n * raw.p);
    let tier = CpuTier::active();
    let (mut z_law, mut z_new, mut lam_full) = (vec![0.0; n], vec![0.0; n], vec![0.0; m]);
    let mut ws = OnlineWorkspace::new(n, m);
    let (mut ws_rows, mut ws_ineq, mut lam_sub) = (
        Vec::with_capacity(n + 2),
        Vec::with_capacity(n + 2),
        Vec::new(),
    );
    let mut th_pert = vec![0.0f64; p];

    let check_kkt_eft = |th: &[f64],
                         fz: &[f64],
                         gz: &[f64],
                         flam: &[f64],
                         glam: &[f64],
                         w_rows: &[usize],
                         z_buf: &mut [f64],
                         ls_buf: &mut [f64],
                         lf_buf: &mut [f64]|
     -> bool {
        evaluator_simd::eval_primal_law_simd(
            fz,
            gz,
            th,
            n,
            p,
            z_buf,
            EvalPrecision::ExactEft106,
            tier,
        );
        if !w_rows.is_empty() {
            evaluator_simd::eval_primal_law_simd(
                flam,
                glam,
                th,
                w_rows.len(),
                p,
                ls_buf,
                EvalPrecision::ExactEft106,
                tier,
            );
        }
        lf_buf.fill(0.0);
        for (pos, &row) in w_rows.iter().enumerate() {
            lf_buf[row] = ls_buf[pos];
        }
        verify_kkt_orig(raw, th, z_buf, lf_buf).max_scaled <= INDEX_KKT_CERT_TOL
    };

    for r in 0..nr {
        let center = &sol.cheb_centers[r * p..(r + 1) * p];
        evaluator_simd::eval_primal_law_simd(
            &sol.f_z[r * np..(r + 1) * np],
            &sol.g_z[r * n..(r + 1) * n],
            center,
            n,
            p,
            &mut z_law,
            EvalPrecision::ExactEft106,
            tier,
        );
        let z_inf = z_law.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        if !z_inf.is_finite() {
            continue;
        }
        let act_s = sol.active_offsets[r] as usize;
        let act_e = sol.active_offsets[r + 1] as usize;
        let mut max_res = 0.0f64;
        for i in 0..m {
            let diff = eft_dot_value(&raw.a[i * n..(i + 1) * n], &z_law)
                - (raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], center));
            let viol = if online.is_eq[i] {
                diff.abs()
            } else {
                diff.max(0.0)
            };
            let rhs_abs = (raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], center)).abs();
            max_res = max_res.max(viol / (1.0 + rhs_abs + online.a_row_norms[i] * z_inf));
        }
        for &a_u32 in &sol.active_indices[act_s..act_e] {
            let i = a_u32 as usize;
            if i < m {
                let rhs_i = raw.b[i] + eft_dot_value(&raw.b_th[i * p..(i + 1) * p], center);
                let diff = eft_dot_value(&raw.a[i * n..(i + 1) * n], &z_law) - rhs_i;
                max_res =
                    max_res.max(diff.abs() / (1.0 + rhs_i.abs() + online.a_row_norms[i] * z_inf));
            }
        }
        if !max_res.is_finite() || max_res <= 5e-14 {
            continue;
        }

        ws_rows.clear();
        ws_ineq.clear();
        let mut all_indep = true;
        for &eq_idx in &raw.eq {
            let row = eq_idx as usize;
            if row >= m || !online.is_row_independent_qr(&ws_rows, row, &mut ws.qr_scratch) {
                all_indep = false;
                break;
            }
            ws_rows.push(row);
        }
        for &a_u32 in &sol.active_indices[act_s..act_e] {
            if !all_indep {
                break;
            }
            let row = a_u32 as usize;
            if row >= m {
                all_indep = false;
                break;
            }
            if online.is_eq[row] || ws_rows.contains(&row) {
                continue;
            }
            if !online.is_row_independent_qr(&ws_rows, row, &mut ws.qr_scratch) {
                all_indep = false;
                break;
            }
            ws_rows.push(row);
            ws_ineq.push(row);
        }
        if !all_indep {
            continue;
        }
        ws_ineq.sort_unstable();
        let (st, _, kkt, _) = online.solve_at_warm_noalloc(center, Some(&ws_rows), &mut ws);
        if st != OnlineStatus::Optimal || kkt > INDEX_KKT_CERT_TOL || ws.active_out != ws_ineq {
            continue;
        }

        let Some((fg, Some((flam_new, glam_new)))) =
            solve_kkt_affine_law_eft_ir(raw, &ws_rows, true)
        else {
            continue;
        };
        let (fz_new, gz_new) = (&fg[..np], &fg[np..np + n]);
        lam_sub.resize(ws_rows.len(), 0.0);
        if !check_kkt_eft(
            center,
            fz_new,
            gz_new,
            &flam_new,
            &glam_new,
            &ws_rows,
            &mut z_new,
            &mut lam_sub,
            &mut lam_full,
        ) {
            continue;
        }
        let err_new = z_new
            .iter()
            .zip(ws.z.iter())
            .fold(0.0f64, |a, (&x, &y)| a.max((x - y).abs()));
        let err_old = z_law
            .iter()
            .zip(ws.z.iter())
            .fold(0.0f64, |a, (&x, &y)| a.max((x - y).abs()));
        if !(err_new < err_old && err_new <= 1e-10 * (1.0 + z_inf)) {
            continue;
        }

        let rad = sol.cheb_radii_norm[r];
        let mut ball_ok = true;
        if rad.is_finite() && rad > 0.0 {
            th_pert.copy_from_slice(center);
            for j in 0..p {
                let delta = 0.5 * rad * scale_eff[j];
                if !(delta > 0.0 && delta.is_finite()) {
                    continue;
                }
                th_pert[j] = center[j] + delta;
                if !check_kkt_eft(
                    &th_pert,
                    fz_new,
                    gz_new,
                    &flam_new,
                    &glam_new,
                    &ws_rows,
                    &mut z_new,
                    &mut lam_sub,
                    &mut lam_full,
                ) {
                    ball_ok = false;
                    break;
                }
                th_pert[j] = center[j];
            }
        }
        if ball_ok {
            sol.f_z[r * np..(r + 1) * np].copy_from_slice(fz_new);
            sol.g_z[r * n..(r + 1) * n].copy_from_slice(gz_new);
        }
    }
}
