//! Unified zero-redundancy leaf storage: `ParetoHotAtlas`, `ColdHrepI8`, `ExactColdHrepF64`, and `Rank1LawForest`.
//!
//! # Architectural Boundary
//! Single Source of Truth for compact H-rep screening and affine law storage shared by
//! `ExactSearchIndex` (CPU `ParetoSlim` / `MaxSpeed` / `UltraSlim` / `TondelOhdd`) and `empqp-cuda`.
//! - `#![forbid(unsafe_code)]`: all 8-wide SIMD screening & law evaluation kernels delegate to
//!   [`crate::index::simd_index`].
//! - Large runtime buffers use [`HugeVec`] (64-byte aligned, Linux `2 MiB` THP `MADV_HUGEPAGE`).
//! - Dynamic dimension-, norm-, and `tol`-aware sound error margins guarantee zero false accepts
//!   and zero false rejects for any `p >= 1`, `||q_hat||`, and `cfg.tol`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};

use empqp_core::cpu::{fmadd, CpuTier, HugeVec};
use empqp_core::eft::eft_affine_eval;
use empqp_core::types::ExplicitSolution;

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch};
use crate::index::preprocess::{CenteredHalfspaces, RawLawAudit};
use crate::index::simd_index;

/// Hard cap on Rank-1 delta chain depth (matches fixed `[usize; 16]` stack buffer).
pub const MAX_RANK1_DEPTH: usize = 16;

/// Primal law compression mode inside [`ParetoHotAtlas`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HotLawMode {
    /// Store full transposed `f64` `(F_z, g_z)` for every hot region (`8*(p+1)*n_pad` B/CR).
    FullF64,
    /// Pin top `force_root_top_k` as full `f64` roots and compress remaining hot laws via
    /// [`Rank1LawForest`] (`D <= d_max <= 16` delta chains with amplification & chain error guards).
    HybridRank1 {
        force_root_top_k: usize,
        d_max: usize,
    },
}

/// Sound `(eps_accept, eps_reject)` margins for 8-wide `f32` L3-Hot H-rep screening.
///
/// Guarantees:
/// - `acc <= -eps_accept` => exact `a_hat^T q_hat - b_hat < 0` (strictly interior);
/// - `acc > eps_reject` => exact `a_hat^T q_hat - b_hat > tol` (provably outside even within `tol`).
#[inline]
pub fn l3_eps_accept_reject(p: usize, q_l1: f32, tol: f32) -> (f32, f32) {
    let err = ((p as f32) + 4.0) * 1.2e-7_f32 * (1.0_f32 + q_l1);
    let accept = err.max(tol.max(1e-7_f32));
    (accept, accept + tol.max(0.0))
}

/// Sound `(eps_accept, eps_reject)` margins for 8-wide center-shifted `i16 + f32` Warm-Hot screening.
#[inline]
pub fn warm_eps_accept_reject(p: usize, dq_l1: f32, q_l1: f32, tol: f32) -> (f32, f32) {
    let err = (0.52_f32 / 32_767.0_f32) * dq_l1
        + ((p as f32) + 4.0) * 1.2e-7_f32 * (1.0_f32 + dq_l1 + q_l1);
    let accept = err.max(2.0e-6_f32);
    (accept, accept + tol.max(0.0))
}

/// Sound conservative rejection margin `err_a` for 8-wide chunk-centered `i8 + f16` ColdHrepI8.
#[inline]
pub fn cold_i8_err_a(p: usize, dq_l1: f32, q_l1: f32, tol: f32) -> f32 {
    (0.52_f32 / 127.0_f32) * dq_l1
        + ((p as f32) + 4.0) * 1.2e-7_f32 * (1.0_f32 + dq_l1 + q_l1)
        + tol.max(0.0)
        + 2.0e-6_f32
}

// ---------------------------------------------------------------------------
// 1. Unified Rank-1 Law Forest (Subset or Full-Table, Exact Active-Set Checks)
// ---------------------------------------------------------------------------

/// Direct-parent `Rank-1` primal law forest (`D <= 16`) with exact active-set equality matching,
/// amplification cap, and Chebyshev-center accumulated chain error verification.
///
/// Shared by `ParetoHotAtlas` (`HybridRank1` in both `ParetoSlim` and `MaxSpeed`).
#[derive(Clone, Debug)]
pub struct Rank1LawForest {
    pub n: usize,
    pub p: usize,
    pub n_pad: usize,
    pub n_slots: usize,
    pub n_roots: usize,
    pub n_children: usize,
    pub child_stride: usize,
    pub actual_max_depth: usize,
    /// Per-slot meta: `bit 31 == 1` => root index `val & 0x7FFF_FFFF`; `bit 31 == 0` => child slot.
    pub reg_meta: HugeVec<u32>,
    /// Transposed full `f64` root laws `[n_roots * (p + 1) * n_pad]`.
    pub root_laws: HugeVec<f64>,
    /// Direct parent meta (`bit 31 == 1` => root index, else parent child slot).
    pub child_parent: HugeVec<u32>,
    /// Packed `[v (p+1), u (n_pad)]` per child (`[n_children * child_stride]`).
    pub child_data: HugeVec<f64>,
}

impl Rank1LawForest {
    /// Build a full-table `Rank-1` law forest across `0..sol.n_regions`.
    pub fn build(
        sol: &ExplicitSolution,
        audit: &RawLawAudit,
        d_max: usize,
        amp_cap: f64,
        chain_err_tol: f64,
    ) -> Self {
        let ids: Vec<u32> = (0..sol.n_regions as u32).collect();
        Self::build_subset(sol, audit, &ids, 0, d_max, amp_cap, chain_err_tol)
    }

    /// Build a `Rank-1` law forest over the ordered slot subset `slot_to_orig[0..k]`.
    ///
    /// Pins slots `0..force_root_top_k.min(k)` as depth-0 roots (0-hop fast evaluation for L3-Hot),
    /// then grows depth `<= d_max.min(16)` BFS chains over verified active-set single-facet neighbors.
    #[allow(clippy::too_many_arguments)]
    pub fn build_subset(
        sol: &ExplicitSolution,
        audit: &RawLawAudit,
        slot_to_orig: &[u32],
        force_root_top_k: usize,
        d_max: usize,
        amp_cap: f64,
        chain_err_tol: f64,
    ) -> Self {
        let (n, p) = (sol.n, sol.p);
        let k_slots = slot_to_orig.len();
        let n_pad = (n + 3) & !3;
        let cols = p + 1;
        let child_stride = cols + n_pad;
        let d_cap = d_max.min(MAX_RANK1_DEPTH);

        let hash_as = |act: &[u32], skip: Option<usize>| -> u64 {
            let k = act.len();
            let eff_k = if skip.is_some() { k - 1 } else { k };
            let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (eff_k as u64);
            for (i, &c) in act.iter().enumerate() {
                if Some(i) == skip {
                    continue;
                }
                h ^= (c as u64)
                    .wrapping_add(0x9E37_79B9_7F4A_7C15u64)
                    .wrapping_add(h << 6)
                    .wrapping_add(h >> 2);
            }
            h
        };

        let mut exact_map: HashMap<u64, Vec<u32>> = HashMap::with_capacity(k_slots * 2);
        let mut slot_fnorm = vec![0.0f64; k_slots];
        for (s, &r_u32) in slot_to_orig.iter().enumerate() {
            let r = r_u32 as usize;
            let a0 = sol.active_offsets[r] as usize;
            let a1 = sol.active_offsets[r + 1] as usize;
            exact_map
                .entry(hash_as(&sol.active_indices[a0..a1], None))
                .or_default()
                .push(s as u32);
            if let Some((f_z, g_z)) = audit.get_fg(sol, r) {
                let mut fnm = 0.0f64;
                for &v in f_z {
                    fnm = fnm.max(v.abs());
                }
                for &v in g_z {
                    fnm = fnm.max(v.abs());
                }
                slot_fnorm[s] = fnm;
            }
        }

        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); k_slots];
        for (s, &r_u32) in slot_to_orig.iter().enumerate() {
            let r = r_u32 as usize;
            if audit.is_bad.get(r).copied().unwrap_or(false) {
                continue;
            }
            let a0 = sol.active_offsets[r] as usize;
            let a1 = sol.active_offsets[r + 1] as usize;
            let act = &sol.active_indices[a0..a1];
            let k = act.len();
            for skip in 0..k {
                let hs = hash_as(act, Some(skip));
                let Some(bucket) = exact_map.get(&hs) else {
                    continue;
                };
                for &u_slot_u32 in bucket {
                    let u_slot = u_slot_u32 as usize;
                    if u_slot == s {
                        continue;
                    }
                    let u_reg = slot_to_orig[u_slot] as usize;
                    if audit.is_bad.get(u_reg).copied().unwrap_or(false) {
                        continue;
                    }
                    let u0 = sol.active_offsets[u_reg] as usize;
                    let u1 = sol.active_offsets[u_reg + 1] as usize;
                    if u1 - u0 != k - 1 {
                        continue;
                    }
                    let u_act = &sol.active_indices[u0..u1];
                    let mut eq = true;
                    let mut ui = 0usize;
                    for (i, &c) in act.iter().enumerate() {
                        if i == skip {
                            continue;
                        }
                        if c != u_act[ui] {
                            eq = false;
                            break;
                        }
                        ui += 1;
                    }
                    if eq {
                        adj[s].push(u_slot as u32);
                        adj[u_slot].push(s as u32);
                    }
                }
            }
        }
        drop(exact_map);

        let mut depth = vec![-1i8; k_slots];
        let mut root_slot_of = vec![u32::MAX; k_slots];
        let mut reg_meta = vec![u32::MAX; k_slots];
        let mut root_slots: Vec<u32> = Vec::new();
        let mut child_parent: Vec<u32> = Vec::new();
        let mut child_data: Vec<f64> = Vec::new();

        let mut d_mat = vec![0.0f64; n * cols];
        let mut u_tmp = vec![0.0f64; n];
        let mut v_tmp = vec![0.0f64; cols];
        let mut z_chk = vec![0.0f64; n];
        let mut z_ref = vec![0.0f64; n];

        let decompose_r1 = |u_reg: usize,
                            v_reg: usize,
                            d_mat: &mut [f64],
                            u_out: &mut [f64],
                            v_out: &mut [f64]|
         -> f64 {
            let (Some((fu, gu)), Some((fv, gv))) =
                (audit.get_fg(sol, u_reg), audit.get_fg(sol, v_reg))
            else {
                return f64::INFINITY;
            };
            let mut best_cn2 = -1.0f64;
            let mut max_abs = 0.0f64;
            let mut best_c = 0usize;
            for j in 0..cols {
                let mut cn2 = 0.0f64;
                for i in 0..n {
                    let val = if j < p {
                        fv[i * p + j] - fu[i * p + j]
                    } else {
                        gv[i] - gu[i]
                    };
                    d_mat[i * cols + j] = val;
                    cn2 = fmadd(val, val, cn2);
                    max_abs = max_abs.max(val.abs());
                }
                if cn2 > best_cn2 {
                    best_cn2 = cn2;
                    best_c = j;
                }
            }
            if best_cn2 <= 1e-30 {
                u_out.fill(0.0);
                v_out.fill(0.0);
                return 0.0;
            }
            let inv = 1.0 / best_cn2.sqrt();
            for i in 0..n {
                u_out[i] = d_mat[i * cols + best_c] * inv;
            }
            for _ in 0..2 {
                let mut vn2 = 0.0f64;
                for j in 0..cols {
                    let mut s = 0.0f64;
                    for i in 0..n {
                        s = fmadd(d_mat[i * cols + j], u_out[i], s);
                    }
                    v_out[j] = s;
                    vn2 = fmadd(s, s, vn2);
                }
                if vn2 <= 1e-30 {
                    break;
                }
                let mut un2 = 0.0f64;
                for i in 0..n {
                    let mut s = 0.0f64;
                    for j in 0..cols {
                        s = fmadd(d_mat[i * cols + j], v_out[j], s);
                    }
                    u_out[i] = s;
                    un2 = fmadd(s, s, un2);
                }
                if un2 <= 1e-30 {
                    break;
                }
                let uinv = 1.0 / un2.sqrt();
                for ui in u_out.iter_mut() {
                    *ui *= uinv;
                }
            }
            for j in 0..cols {
                let mut s = 0.0f64;
                for i in 0..n {
                    s = fmadd(d_mat[i * cols + j], u_out[i], s);
                }
                v_out[j] = s;
            }
            let mut max_res = 0.0f64;
            for i in 0..n {
                for j in 0..cols {
                    max_res = max_res.max((d_mat[i * cols + j] - u_out[i] * v_out[j]).abs());
                }
            }
            max_res / (1.0 + max_abs)
        };

        let mut q = VecDeque::new();
        let mut max_d = 0usize;

        #[allow(clippy::too_many_arguments)]
        let mut drain_bfs = |q: &mut VecDeque<usize>,
                             depth: &mut [i8],
                             root_slot_of: &mut [u32],
                             reg_meta: &mut [u32],
                             child_parent: &mut Vec<u32>,
                             child_data: &mut Vec<f64>,
                             max_d: &mut usize| {
            while let Some(u) = q.pop_front() {
                if (depth[u] as usize) >= d_cap {
                    continue;
                }
                let u_reg = slot_to_orig[u] as usize;
                for &v_u32 in &adj[u] {
                    let v = v_u32 as usize;
                    let v_reg = slot_to_orig[v] as usize;
                    if depth[v] >= 0 || audit.is_bad.get(v_reg).copied().unwrap_or(false) {
                        continue;
                    }
                    let anc_slot = root_slot_of[u] as usize;
                    if slot_fnorm[anc_slot] > amp_cap * (1.0 + slot_fnorm[v]) {
                        continue;
                    }
                    let rel_err = decompose_r1(u_reg, v_reg, &mut d_mat, &mut u_tmp, &mut v_tmp);
                    if !rel_err.is_finite() || rel_err > 1e-12 {
                        continue;
                    }
                    // Verify accumulated chain at region v's Chebyshev center.
                    let c = &sol.cheb_centers[v_reg * p..(v_reg + 1) * p];
                    let mut chain = [0usize; MAX_RANK1_DEPTH];
                    let mut clen = 0usize;
                    let mut meta_cur = reg_meta[u];
                    while (meta_cur & 0x8000_0000u32) == 0 && clen < MAX_RANK1_DEPTH {
                        chain[clen] = meta_cur as usize;
                        clen += 1;
                        meta_cur = child_parent[meta_cur as usize];
                    }
                    if (meta_cur & 0x8000_0000u32) == 0 {
                        continue;
                    }
                    let anc_reg = slot_to_orig[anc_slot] as usize;
                    let (Some((fa, ga)), Some((fv, gv))) =
                        (audit.get_fg(sol, anc_reg), audit.get_fg(sol, v_reg))
                    else {
                        continue;
                    };
                    for i in 0..n {
                        let mut acc = ga[i];
                        let mut acc_ref = gv[i];
                        for j in 0..p {
                            acc = fmadd(fa[i * p + j], c[j], acc);
                            acc_ref = fmadd(fv[i * p + j], c[j], acc_ref);
                        }
                        z_chk[i] = acc;
                        z_ref[i] = acc_ref;
                    }
                    for &cid in chain[..clen].iter().rev() {
                        let cd = &child_data[cid * child_stride..(cid + 1) * child_stride];
                        let mut alpha = cd[p];
                        for j in 0..p {
                            alpha = fmadd(cd[j], c[j], alpha);
                        }
                        let uu = &cd[cols..cols + n];
                        for i in 0..n {
                            z_chk[i] = fmadd(alpha, uu[i], z_chk[i]);
                        }
                    }
                    let mut alpha_new = v_tmp[p];
                    for j in 0..p {
                        alpha_new = fmadd(v_tmp[j], c[j], alpha_new);
                    }
                    let mut err = 0.0f64;
                    let mut ref_n = 1.0f64;
                    for i in 0..n {
                        let zv = fmadd(alpha_new, u_tmp[i], z_chk[i]);
                        err = err.max((zv - z_ref[i]).abs());
                        ref_n = ref_n.max(z_ref[i].abs());
                    }
                    if !err.is_finite() || err > chain_err_tol * ref_n {
                        continue;
                    }

                    let cslot = child_parent.len() as u32;
                    child_parent.push(reg_meta[u]);
                    let off = child_data.len();
                    child_data.resize(off + child_stride, 0.0);
                    child_data[off..off + cols].copy_from_slice(&v_tmp);
                    child_data[off + cols..off + cols + n].copy_from_slice(&u_tmp);
                    reg_meta[v] = cslot;
                    depth[v] = depth[u] + 1;
                    root_slot_of[v] = root_slot_of[u];
                    *max_d = (*max_d).max(depth[v] as usize);
                    q.push_back(v);
                }
            }
        };

        // 1. Pin top `force_root_top_k` slots as depth-0 roots (0-hop L3-Hot fast path).
        let n_pin = k_slots.min(force_root_top_k);
        for s in 0..n_pin {
            let rid = root_slots.len() as u32;
            root_slots.push(s as u32);
            depth[s] = 0;
            root_slot_of[s] = s as u32;
            reg_meta[s] = 0x8000_0000u32 | rid;
            let r = slot_to_orig[s] as usize;
            if d_cap > 0 && !audit.is_bad.get(r).copied().unwrap_or(false) {
                q.push_back(s);
            }
        }
        drain_bfs(
            &mut q,
            &mut depth,
            &mut root_slot_of,
            &mut reg_meta,
            &mut child_parent,
            &mut child_data,
            &mut max_d,
        );

        // 2. Seed remaining slots ordered by descending Chebyshev radius (or existing hot rank).
        let mut rem_order: Vec<usize> = (n_pin..k_slots).collect();
        if force_root_top_k == 0 {
            let rad_key = |slot: usize| -> f64 {
                let v = sol.cheb_radii_norm[slot_to_orig[slot] as usize];
                if v.is_finite() {
                    v
                } else {
                    f64::NEG_INFINITY
                }
            };
            rem_order.sort_unstable_by(|&a, &b| {
                rad_key(b).total_cmp(&rad_key(a)).then_with(|| a.cmp(&b))
            });
        }
        for seed in rem_order {
            if depth[seed] >= 0 {
                continue;
            }
            let rid = root_slots.len() as u32;
            root_slots.push(seed as u32);
            depth[seed] = 0;
            root_slot_of[seed] = seed as u32;
            reg_meta[seed] = 0x8000_0000u32 | rid;
            let r = slot_to_orig[seed] as usize;
            if d_cap == 0 || audit.is_bad.get(r).copied().unwrap_or(false) {
                continue;
            }
            q.push_back(seed);
            drain_bfs(
                &mut q,
                &mut depth,
                &mut root_slot_of,
                &mut reg_meta,
                &mut child_parent,
                &mut child_data,
                &mut max_d,
            );
        }

        let law_stride = (p + 1) * n_pad;
        let mut root_laws = HugeVec::from_elem(0.0f64, root_slots.len() * law_stride);
        for (ri, &s_u32) in root_slots.iter().enumerate() {
            let r = slot_to_orig[s_u32 as usize] as usize;
            if let Some((f_z, g_z)) = audit.get_fg(sol, r) {
                let dst = &mut root_laws[ri * law_stride..(ri + 1) * law_stride];
                for i in 0..n {
                    dst[i] = g_z[i];
                    for j in 0..p {
                        dst[(1 + j) * n_pad + i] = f_z[i * p + j];
                    }
                }
            }
        }

        Self {
            n,
            p,
            n_pad,
            n_slots: k_slots,
            n_roots: root_slots.len(),
            n_children: child_parent.len(),
            child_stride,
            actual_max_depth: max_d,
            reg_meta: HugeVec::from_vec(reg_meta),
            root_laws,
            child_parent: HugeVec::from_vec(child_parent),
            child_data: HugeVec::from_vec(child_data),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.reg_meta.len() * 4
            + self.root_laws.len() * 8
            + self.child_parent.len() * 4
            + self.child_data.len() * 8
    }

    #[inline]
    pub fn prefetch_slot(&self, slot: usize, tier: CpuTier) {
        if slot < self.reg_meta.len() {
            let m = self.reg_meta[slot];
            if (m & 0x8000_0000u32) != 0 {
                let ri = (m & 0x7FFF_FFFFu32) as usize;
                let stride = (self.p + 1) * self.n_pad;
                simd_index::prefetch_lines_t0(&self.root_laws, ri * stride, 2, tier);
            }
        }
    }

    /// Evaluate the exact `f64` primal law for `slot` (`root + <= 16 Rank-1 updates`).
    #[inline]
    pub fn eval_law(&self, slot: usize, theta: &[f64], z_out: &mut [f64], tier: CpuTier) {
        let (n, p, n_pad) = (self.n, self.p, self.n_pad);
        let cols = p + 1;
        let law_stride = cols * n_pad;
        let m0 = self.reg_meta[slot];
        if (m0 & 0x8000_0000u32) != 0 {
            let ri = (m0 & 0x7FFF_FFFFu32) as usize;
            simd_index::eval_law_transposed_f64(
                &self.root_laws[ri * law_stride..(ri + 1) * law_stride],
                n,
                n_pad,
                &theta[..p],
                &mut z_out[..n],
                tier,
            );
            return;
        }
        let mut chain = [0usize; MAX_RANK1_DEPTH];
        let mut clen = 0usize;
        let mut cur = m0;
        while (cur & 0x8000_0000u32) == 0 && clen < MAX_RANK1_DEPTH {
            chain[clen] = cur as usize;
            clen += 1;
            cur = self.child_parent[cur as usize];
        }
        let ri = (cur & 0x7FFF_FFFFu32) as usize;
        simd_index::eval_law_transposed_f64(
            &self.root_laws[ri * law_stride..(ri + 1) * law_stride],
            n,
            n_pad,
            &theta[..p],
            &mut z_out[..n],
            tier,
        );
        for &cid in chain[..clen].iter().rev() {
            let cd = &self.child_data[cid * self.child_stride..(cid + 1) * self.child_stride];
            let mut alpha = cd[p];
            for j in 0..p {
                alpha = fmadd(cd[j], theta[j], alpha);
            }
            simd_index::axpy_f64(&mut z_out[..n], &cd[cols..cols + n], alpha, tier);
        }
    }

    /// Evaluate the primal law for `slot` with 106-bit compensated EFT summation (`has_large_offset`).
    pub fn eval_law_eft106(&self, slot: usize, theta: &[f64], z_out: &mut [f64]) {
        let (n, p, n_pad) = (self.n, self.p, self.n_pad);
        let cols = p + 1;
        let law_stride = cols * n_pad;
        let mut chain = [0usize; MAX_RANK1_DEPTH];
        let mut clen = 0usize;
        let mut cur = self.reg_meta[slot];
        while (cur & 0x8000_0000u32) == 0 && clen < MAX_RANK1_DEPTH {
            chain[clen] = cur as usize;
            clen += 1;
            cur = self.child_parent[cur as usize];
        }
        let ri = (cur & 0x7FFF_FFFFu32) as usize;
        let rlaw = &self.root_laws[ri * law_stride..(ri + 1) * law_stride];
        let mut row_buf = [0.0f64; 64];
        let mut row_heap = Vec::new();
        let row: &mut [f64] = if p <= 64 {
            &mut row_buf[..p]
        } else {
            row_heap.resize(p, 0.0);
            &mut row_heap
        };
        for i in 0..n {
            for j in 0..p {
                row[j] = rlaw[(1 + j) * n_pad + i];
            }
            z_out[i] = eft_affine_eval(rlaw[i], row, &theta[..p]);
        }
        for &cid in chain[..clen].iter().rev() {
            let cd = &self.child_data[cid * self.child_stride..(cid + 1) * self.child_stride];
            let alpha = eft_affine_eval(cd[p], &cd[..p], &theta[..p]);
            let uu = &cd[cols..cols + n];
            for i in 0..n {
                z_out[i] = fmadd(alpha, uu[i], z_out[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Two-Tier ParetoHotAtlas (L3-Hot f32 + Warm-Hot i16+f32 + FullF64 / Rank-1)
// ---------------------------------------------------------------------------

/// Two-tier hot region atlas combining:
/// - **L3-Hot** (`slots 0..k_l3`): 8-wide `f32` H-rep with packed single-load `l3_off_nb`;
/// - **Warm-Hot** (`slots k_l3..k_hot`): center-shifted 8-wide `i16 + f32` H-rep (`16 B/facet` at `p=6`);
/// - **Primal Laws**: `FullF64` or unified [`Rank1LawForest`].
#[derive(Clone, Debug)]
pub struct ParetoHotAtlas {
    pub n: usize,
    pub p: usize,
    pub n_pad: usize,
    pub k_hot: usize,
    pub k_l3: usize,
    pub tol: f32,
    pub law_mode: HotLawMode,
    /// Hot slot -> original region ID (`[k_hot]`).
    pub orig_reg: HugeVec<u32>,
    /// Original region ID -> hot slot (`u32::MAX` if cold), `[n_regions]`.
    pub orig_to_slot: Vec<u32>,

    // L3-Hot 8-wide f32 H-rep (`slots 0..k_l3`), single packed load `(b0 << 6) | nb8`.
    pub l3_off_nb: HugeVec<u32>,
    pub l3_hrep_f32: HugeVec<f32>,

    // Warm-Hot 8-wide inline-packed center-shifted i16 + f32 H-rep (`slots k_l3..k_hot`).
    pub warm_hdr_bytes: usize,
    pub warm_blk_bytes: usize,
    pub warm_u32_off: HugeVec<u32>,
    pub warm_blob: HugeVec<u8>,

    // FullF64 laws (`[k_hot * (p + 1) * n_pad]`), or unified Rank1LawForest.
    pub laws_f64: HugeVec<f64>,
    pub rank1: Option<Rank1LawForest>,
}

impl ParetoHotAtlas {
    /// Build an empty atlas.
    pub fn empty(n: usize, p: usize, n_regions: usize, tol: f64) -> Self {
        Self {
            n,
            p,
            n_pad: (n + 3) & !3,
            k_hot: 0,
            k_l3: 0,
            tol: tol.max(0.0) as f32,
            law_mode: HotLawMode::FullF64,
            orig_reg: HugeVec::new(),
            orig_to_slot: vec![u32::MAX; n_regions],
            l3_off_nb: HugeVec::new(),
            l3_hrep_f32: HugeVec::new(),
            warm_hdr_bytes: 0,
            warm_blk_bytes: 0,
            warm_u32_off: HugeVec::new(),
            warm_blob: HugeVec::new(),
            laws_f64: HugeVec::new(),
            rank1: None,
        }
    }

    /// Build a two-tier hot atlas ranked by offline probe hits and Chebyshev radius.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        sol: &ExplicitSolution,
        centered: &CenteredHalfspaces,
        audit: &RawLawAudit,
        probe_regs: &[u32],
        k_hot_max: usize,
        k_l3_max: usize,
        law_mode: HotLawMode,
        tol: f64,
        threads: usize,
    ) -> Self {
        let (n, p, nr) = (sol.n, sol.p, sol.n_regions);
        let n_pad = (n + 3) & !3;
        if k_hot_max == 0 || nr == 0 || !sol.has_primal_laws() {
            return Self::empty(n, p, nr, tol);
        }

        let mut hits = vec![0u32; nr];
        for &r in probe_regs {
            if (r as usize) < nr {
                hits[r as usize] = hits[r as usize].saturating_add(1);
            }
        }

        let mut ranked: Vec<(u32, u32)> = Vec::with_capacity(nr.min(k_hot_max * 2 + 4096));
        for r in 0..nr {
            let nf = (centered.hs_offsets[r + 1] - centered.hs_offsets[r]) as usize;
            if nf == 0 || audit.is_bad.get(r).copied().unwrap_or(false) {
                continue;
            }
            if hits[r] > 0 {
                ranked.push((hits[r], r as u32));
            }
        }
        if ranked.len() < k_hot_max {
            for r in 0..nr {
                let nf = (centered.hs_offsets[r + 1] - centered.hs_offsets[r]) as usize;
                if nf == 0 || audit.is_bad.get(r).copied().unwrap_or(false) {
                    continue;
                }
                if hits[r] == 0 {
                    ranked.push((0, r as u32));
                }
            }
        }

        let rad_key = |r: u32| -> f64 {
            let v = centered.norm_cheb_radii[r as usize];
            if v.is_finite() {
                v
            } else {
                f64::NEG_INFINITY
            }
        };
        ranked.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| rad_key(b.1).total_cmp(&rad_key(a.1)))
                .then_with(|| a.1.cmp(&b.1))
        });

        let k_hot = ranked.len().min(k_hot_max);
        let k_l3 = k_hot.min(k_l3_max);
        let k_warm = k_hot - k_l3;
        if k_hot == 0 {
            return Self::empty(n, p, nr, tol);
        }

        let mut orig_reg_vec = Vec::with_capacity(k_hot);
        let mut orig_to_slot = vec![u32::MAX; nr];
        for (s, &(_, r)) in ranked[..k_hot].iter().enumerate() {
            orig_reg_vec.push(r);
            orig_to_slot[r as usize] = s as u32;
        }

        // L3-Hot 8-wide f32 H-rep with single-load packed `(b0 << 6) | nb8`.
        let mut l3_off_nb = HugeVec::from_elem(0u32, k_l3);
        let mut tot_l3_blk = 0usize;
        for s in 0..k_l3 {
            let r = orig_reg_vec[s] as usize;
            let h0 = centered.hs_offsets[r] as usize;
            let h1 = centered.hs_offsets[r + 1] as usize;
            let nf = h1 - h0;
            let nb = (nf + 7) >> 3;
            let all_fin = centered.b_hat[h0..h1]
                .iter()
                .all(|&v| v.is_finite() && (v as f32).is_finite());
            if all_fin && nb > 0 && nb <= 63 && tot_l3_blk + nb < (1usize << 26) {
                l3_off_nb[s] = ((tot_l3_blk as u32) << 6) | (nb as u32);
                tot_l3_blk += nb;
            } else {
                // Overflow or > 504 facets: nb = 0 cleanly escalates to exact verification.
                l3_off_nb[s] = 0;
            }
        }

        let l3_stride = (p + 1) * 8;
        let mut l3_hrep_f32 = HugeVec::from_elem(0.0f32, tot_l3_blk * l3_stride);
        for s in 0..k_l3 {
            let packed = l3_off_nb[s];
            let nb = (packed & 63) as usize;
            if nb == 0 {
                continue;
            }
            let b0 = (packed >> 6) as usize;
            let r = orig_reg_vec[s] as usize;
            let h0 = centered.hs_offsets[r] as usize;
            let h1 = centered.hs_offsets[r + 1] as usize;
            let nf = h1 - h0;
            for b in 0..nb {
                let blk = &mut l3_hrep_f32[(b0 + b) * l3_stride..(b0 + b + 1) * l3_stride];
                for l in 0..8 {
                    let i = b * 8 + l;
                    if i < nf {
                        let h = h0 + i;
                        blk[l] = (-centered.b_hat[h]) as f32;
                        for j in 0..p {
                            blk[(1 + j) * 8 + l] = centered.a_hat[h * p + j] as f32;
                        }
                    } else {
                        blk[l] = -1.0f32;
                        for j in 0..p {
                            blk[(1 + j) * 8 + l] = 0.0f32;
                        }
                    }
                }
            }
        }

        // Warm-Hot 8-wide inline-packed center-shifted i16 + f32 H-rep.
        let warm_hdr_bytes = ((p + 1) * 4 + 31) & !31;
        let warm_blk_bytes = (4 + 2 * p) * 8;
        let mut warm_u32_off = HugeVec::from_elem(0u32, k_warm);
        let mut warm_nb = Vec::with_capacity(k_warm);
        let mut tot_warm_bytes = 0usize;
        for w in 0..k_warm {
            let r = orig_reg_vec[k_l3 + w] as usize;
            let nf = (centered.hs_offsets[r + 1] - centered.hs_offsets[r]) as usize;
            let nb = (nf + 7) >> 3;
            warm_u32_off[w] = (tot_warm_bytes / 16) as u32;
            warm_nb.push(nb);
            tot_warm_bytes += warm_hdr_bytes + nb * warm_blk_bytes;
        }
        let mut warm_blob = HugeVec::from_elem(0u8, tot_warm_bytes);

        if k_warm > 0 {
            let mut ord_buf: Vec<(f64, usize)> = Vec::with_capacity(64);
            let mut cr_qh = vec![0.0f64; p];
            for w in 0..k_warm {
                let r = orig_reg_vec[k_l3 + w] as usize;
                let base_off = (warm_u32_off[w] as usize) * 16;
                let nb = warm_nb[w];
                let slot_bytes =
                    &mut warm_blob[base_off..base_off + warm_hdr_bytes + nb * warm_blk_bytes];
                let c_src = &centered.norm_cheb_centers[r * p..(r + 1) * p];
                let mut finite_ok = true;
                for j in 0..p {
                    let cf = c_src[j] as f32;
                    if !cf.is_finite() {
                        finite_ok = false;
                    }
                    slot_bytes[j * 4..(j + 1) * 4].copy_from_slice(&cf.to_le_bytes());
                    cr_qh[j] = cf as f64;
                }

                let h0 = centered.hs_offsets[r] as usize;
                let h1 = centered.hs_offsets[r + 1] as usize;
                ord_buf.clear();
                for h in h0..h1 {
                    let mut b_rel = centered.b_hat[h];
                    let a_row = &centered.a_hat[h * p..(h + 1) * p];
                    for j in 0..p {
                        b_rel = fmadd(-a_row[j], cr_qh[j], b_rel);
                    }
                    if !b_rel.is_finite() || b_rel.abs() > 1e30 {
                        finite_ok = false;
                    }
                    ord_buf.push((b_rel, h));
                }
                if !finite_ok {
                    slot_bytes[p * 4..(p + 1) * 4].copy_from_slice(&0u32.to_le_bytes());
                    continue;
                }
                slot_bytes[p * 4..(p + 1) * 4].copy_from_slice(&(nb as u32).to_le_bytes());
                ord_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

                for b in 0..nb {
                    let blk = &mut slot_bytes[warm_hdr_bytes + b * warm_blk_bytes
                        ..warm_hdr_bytes + (b + 1) * warm_blk_bytes];
                    for l in 0..8 {
                        let idx = b * 8 + l;
                        if idx < ord_buf.len() {
                            let (b_rel, h) = ord_buf[idx];
                            blk[l * 4..(l + 1) * 4]
                                .copy_from_slice(&((-b_rel) as f32).to_le_bytes());
                            for j in 0..p {
                                let q = (centered.a_hat[h * p + j] * 32_767.0)
                                    .clamp(-32_767.0, 32_767.0)
                                    .round() as i16;
                                let ao = 32 + j * 16 + l * 2;
                                blk[ao..ao + 2].copy_from_slice(&q.to_le_bytes());
                            }
                        } else {
                            blk[l * 4..(l + 1) * 4].copy_from_slice(&(-4.0f32).to_le_bytes());
                        }
                    }
                }
            }
        }

        let (laws_f64, rank1) = match law_mode {
            HotLawMode::FullF64 => {
                let law_stride = (p + 1) * n_pad;
                let mut laws = HugeVec::from_elem(0.0f64, k_hot * law_stride);
                let (n_threads, chunk_s) = resolve_parallel_batch_plan(k_hot, threads);
                if n_threads <= 1 || k_hot < 2048 {
                    for s in 0..k_hot {
                        let r = orig_reg_vec[s] as usize;
                        if let Some((f_z, g_z)) = audit.get_fg(sol, r) {
                            let dst = &mut laws[s * law_stride..(s + 1) * law_stride];
                            for i in 0..n {
                                dst[i] = g_z[i];
                                for j in 0..p {
                                    dst[(1 + j) * n_pad + i] = f_z[i * p + j];
                                }
                            }
                        }
                    }
                } else {
                    let orig_ref = &orig_reg_vec;
                    let mut chunks = Vec::with_capacity(n_threads);
                    let mut rem = laws.as_mut_slice();
                    let mut s_off = 0usize;
                    while !rem.is_empty() {
                        let take = chunk_s.min(rem.len() / law_stride);
                        let (hd, tl) = rem.split_at_mut(take * law_stride);
                        chunks.push((s_off, hd));
                        s_off += take;
                        rem = tl;
                    }
                    run_scoped_batch(chunks, |(base, dst_all)| {
                        let cnt = dst_all.len() / law_stride;
                        for local in 0..cnt {
                            let r = orig_ref[base + local] as usize;
                            if let Some((f_z, g_z)) = audit.get_fg(sol, r) {
                                let dst =
                                    &mut dst_all[local * law_stride..(local + 1) * law_stride];
                                for i in 0..n {
                                    dst[i] = g_z[i];
                                    for j in 0..p {
                                        dst[(1 + j) * n_pad + i] = f_z[i * p + j];
                                    }
                                }
                            }
                        }
                    });
                }
                (laws, None)
            }
            HotLawMode::HybridRank1 {
                force_root_top_k,
                d_max,
            } => (
                HugeVec::new(),
                Some(Rank1LawForest::build_subset(
                    sol,
                    audit,
                    &orig_reg_vec,
                    force_root_top_k,
                    d_max,
                    10.0,
                    1e-12,
                )),
            ),
        };

        Self {
            n,
            p,
            n_pad,
            k_hot,
            k_l3,
            tol: tol.max(0.0) as f32,
            law_mode,
            orig_reg: HugeVec::from_vec(orig_reg_vec),
            orig_to_slot,
            l3_off_nb,
            l3_hrep_f32,
            warm_hdr_bytes,
            warm_blk_bytes,
            warm_u32_off,
            warm_blob,
            laws_f64,
            rank1,
        }
    }

    /// H-rep footprint in bytes (excluding build-time `orig_to_slot`).
    pub fn hrep_bytes(&self) -> usize {
        self.orig_reg.len() * 4
            + self.l3_off_nb.len() * 4
            + self.l3_hrep_f32.len() * 4
            + self.warm_u32_off.len() * 4
            + self.warm_blob.len()
    }

    /// Primal law footprint in bytes.
    pub fn law_bytes(&self) -> usize {
        match &self.rank1 {
            Some(r1) => r1.memory_bytes(),
            None => self.laws_f64.len() * 8,
        }
    }

    /// Total runtime footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.hrep_bytes() + self.law_bytes()
    }

    #[inline]
    pub fn prefetch_hrep(&self, slot: usize, tier: CpuTier) {
        if slot < self.k_l3 {
            let b0 = (self.l3_off_nb[slot] >> 6) as usize;
            simd_index::prefetch_lines_t0(&self.l3_hrep_f32, b0 * (self.p + 1) * 8, 4, tier);
        } else if slot < self.k_hot {
            let w = slot - self.k_l3;
            let off = (self.warm_u32_off[w] as usize) * 16;
            simd_index::prefetch_lines_t0(&self.warm_blob, off, 3, tier);
        }
    }

    #[inline]
    pub fn prefetch_law(&self, slot: usize, tier: CpuTier) {
        if let Some(ref r1) = self.rank1 {
            r1.prefetch_slot(slot, tier);
        } else {
            let stride = (self.p + 1) * self.n_pad;
            simd_index::prefetch_lines_t0(&self.laws_f64, slot * stride, 4, tier);
        }
    }

    /// Three-state sound H-rep screener (`0 = outside`, `1 = strictly inside`, `2 = borderline`).
    #[inline]
    pub fn screen_hrep_3state(
        &self,
        slot: usize,
        q_hat: &[f64],
        q_f32: &[f32],
        tier: CpuTier,
    ) -> u8 {
        let p = self.p;
        let mut q_l1 = 0.0f32;
        for j in 0..p {
            q_l1 += q_f32[j].abs();
        }
        if !q_l1.is_finite() {
            return 0;
        }
        if slot < self.k_l3 {
            let packed = self.l3_off_nb[slot];
            let nb = (packed & 63) as usize;
            if nb == 0 {
                return 2;
            }
            let b0 = (packed >> 6) as usize;
            let stride = (p + 1) * 8;
            let (eps_acc, eps_rej) = l3_eps_accept_reject(p, q_l1, self.tol);
            return simd_index::hot_l3_screen_f32(
                &self.l3_hrep_f32[b0 * stride..(b0 + nb) * stride],
                nb,
                &q_f32[..p],
                eps_acc,
                eps_rej,
                tier,
            );
        }
        let w = slot - self.k_l3;
        let off = (self.warm_u32_off[w] as usize) * 16;
        let hdr = &self.warm_blob[off..off + self.warm_hdr_bytes];
        let nb = u32::from_le_bytes([hdr[p * 4], hdr[p * 4 + 1], hdr[p * 4 + 2], hdr[p * 4 + 3]])
            as usize;
        if nb == 0 {
            return 2;
        }
        let mut dq_stack = [0.0f32; 32];
        let mut dq_dyn;
        let dq_s: &mut [f32] = if p <= 32 {
            &mut dq_stack[..p]
        } else {
            dq_dyn = vec![0.0f32; p];
            &mut dq_dyn
        };
        let inv32767 = 1.0f32 / 32_767.0f32;
        let mut dq_l1 = 0.0f32;
        for j in 0..p {
            let wcj =
                f32::from_le_bytes([hdr[j * 4], hdr[j * 4 + 1], hdr[j * 4 + 2], hdr[j * 4 + 3]]);
            let d = (q_hat[j] as f32) - wcj;
            dq_l1 += d.abs();
            dq_s[j] = d * inv32767;
        }
        if !dq_l1.is_finite() {
            return 0;
        }
        let (eps_acc, eps_rej) = warm_eps_accept_reject(p, dq_l1, q_l1, self.tol);
        let blk_start = off + self.warm_hdr_bytes;
        simd_index::hot_warm_screen_i16_packed(
            &self.warm_blob[blk_start..blk_start + nb * self.warm_blk_bytes],
            nb,
            dq_s,
            eps_acc,
            eps_rej,
            tier,
        )
    }

    /// Strict interior check (`true` iff strictly inside with zero borderline uncertainty).
    #[inline]
    pub fn check_hrep_strict(
        &self,
        slot: usize,
        q_hat: &[f64],
        q_f32: &[f32],
        tier: CpuTier,
    ) -> bool {
        self.screen_hrep_3state(slot, q_hat, q_f32, tier) == 1
    }

    /// Evaluate the exact `f64` primal law for hot `slot` into `z_out[..n]`.
    #[inline]
    pub fn eval_law(&self, slot: usize, theta: &[f64], z_out: &mut [f64], tier: CpuTier) {
        if let Some(ref r1) = self.rank1 {
            r1.eval_law(slot, theta, z_out, tier);
        } else {
            let (n, p, n_pad) = (self.n, self.p, self.n_pad);
            let law_stride = (p + 1) * n_pad;
            simd_index::eval_law_transposed_f64(
                &self.laws_f64[slot * law_stride..(slot + 1) * law_stride],
                n,
                n_pad,
                &theta[..p],
                &mut z_out[..n],
                tier,
            );
        }
    }

    /// Evaluate the polished primal law for hot `slot` with 106-bit EFT summation (`has_large_offset`).
    pub fn eval_law_eft106(&self, slot: usize, theta: &[f64], z_out: &mut [f64]) {
        if let Some(ref r1) = self.rank1 {
            r1.eval_law_eft106(slot, theta, z_out);
            return;
        }
        let (n, p, n_pad) = (self.n, self.p, self.n_pad);
        let law_stride = (p + 1) * n_pad;
        let law = &self.laws_f64[slot * law_stride..(slot + 1) * law_stride];
        let mut row_buf = [0.0f64; 64];
        let mut row_heap = Vec::new();
        let row: &mut [f64] = if p <= 64 {
            &mut row_buf[..p]
        } else {
            row_heap.resize(p, 0.0);
            &mut row_heap
        };
        for i in 0..n {
            for j in 0..p {
                row[j] = law[(1 + j) * n_pad + i];
            }
            z_out[i] = eft_affine_eval(law[i], row, &theta[..p]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. ColdHrepI8 — Chunk-Centered 8 B/Facet Sound Screener (Zero False Negatives)
// ---------------------------------------------------------------------------

/// Chunk-centered `i8 + f16` sound H-rep screener for cold regions (`8 B/facet` at `p=6`, 64B aligned).
///
/// `reg_meta[r]`:
/// - Bit `31 == 1`: region `r` is in [`ParetoHotAtlas`] at slot `reg_meta[r] & 0x7FFF_FFFF`.
/// - Bit `31 == 0`: region `r` is cold with `blk_off = reg_meta[r] >> 4`, `nb8 = reg_meta[r] & 15`.
#[derive(Clone, Debug)]
pub struct ColdHrepI8 {
    pub p: usize,
    pub n_regions: usize,
    pub enabled: bool,
    pub tol: f32,
    pub chunk_shift: u32,
    pub n_chunks: usize,
    /// Bytes per 8-facet block: `(2 + p) * 8` (`64 B` = 1 exact cache line for `p = 6`!).
    pub blk_bytes: usize,
    pub reg_meta: HugeVec<u32>,
    pub reg_chunk_u16: HugeVec<u16>,
    pub chunk_centers: HugeVec<f32>,
    /// Single 64B-aligned contiguous interleaved block buffer: `[neg_b_f16 (16 B), a_i8 (p * 8 B)]`.
    pub blocks: HugeVec<u8>,
}

impl ColdHrepI8 {
    /// Build chunk-centered `ColdHrepI8` aligned with `bvh_leaf_orig_reg` spatial order.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        centered: &CenteredHalfspaces,
        hot: &ParetoHotAtlas,
        bvh_leaf_orig_reg: &[u32],
        enabled: bool,
        max_facets: usize,
        tol: f64,
        threads: usize,
    ) -> Self {
        let (p, nr) = (centered.p, centered.n_regions);
        let blk_bytes = (2 + p) * 8;
        let tol_f32 = tol.max(0.0) as f32;
        let mut reg_meta = HugeVec::from_elem(0u32, nr);
        if !enabled || nr == 0 || bvh_leaf_orig_reg.len() != nr {
            for r in 0..nr {
                let hs = hot.orig_to_slot[r];
                reg_meta[r] = if hs != u32::MAX {
                    0x8000_0000u32 | hs
                } else {
                    0u32
                };
            }
            return Self {
                p,
                n_regions: nr,
                enabled: false,
                tol: tol_f32,
                chunk_shift: 5,
                n_chunks: 0,
                blk_bytes,
                reg_meta,
                reg_chunk_u16: HugeVec::new(),
                chunk_centers: HugeVec::new(),
                blocks: HugeVec::new(),
            };
        }

        let mut chunk_shift = 5u32;
        while ((nr + (1usize << chunk_shift) - 1) >> chunk_shift) > (u16::MAX as usize) {
            chunk_shift += 1;
        }
        let chunk_len = 1usize << chunk_shift;
        let n_chunks = (nr + chunk_len - 1) >> chunk_shift;
        let mut reg_chunk_u16 = HugeVec::from_elem(0u16, nr);
        let mut chunk_centers = HugeVec::from_elem(0.0f32, n_chunks * p);

        let mut tot_blk8 = 0usize;
        let mut acc = vec![0.0f64; p];
        for cid in 0..n_chunks {
            let s0 = cid << chunk_shift;
            let s1 = (s0 + chunk_len).min(nr);
            acc.fill(0.0);
            for &r_u32 in &bvh_leaf_orig_reg[s0..s1] {
                let r = r_u32 as usize;
                reg_chunk_u16[r] = cid as u16;
                let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
                for j in 0..p {
                    acc[j] += cr[j];
                }
                let hs = hot.orig_to_slot[r];
                if hs != u32::MAX {
                    reg_meta[r] = 0x8000_0000u32 | hs;
                } else {
                    let mut nf = (centered.hs_offsets[r + 1] - centered.hs_offsets[r]) as usize;
                    if max_facets > 0 && nf > max_facets {
                        nf = max_facets;
                    }
                    let nb8 = ((nf + 7) >> 3).min(15);
                    if tot_blk8 + nb8 < (1usize << 27) {
                        reg_meta[r] = ((tot_blk8 as u32) << 4) | (nb8 as u32);
                        tot_blk8 += nb8;
                    } else {
                        reg_meta[r] = 0u32;
                    }
                }
            }
            let inv = 1.0 / ((s1 - s0).max(1) as f64);
            for j in 0..p {
                chunk_centers[cid * p + j] = (acc[j] * inv) as f32;
            }
        }

        // Guard against f16 saturation (`|b_rel| > 65000`): disable cold H-rep on saturated regions.
        for cid in 0..n_chunks {
            let cc = &chunk_centers[cid * p..(cid + 1) * p];
            let s0 = cid << chunk_shift;
            let s1 = (s0 + chunk_len).min(nr);
            let cc_fin = cc.iter().all(|v| v.is_finite());
            for &r_u32 in &bvh_leaf_orig_reg[s0..s1] {
                let r = r_u32 as usize;
                let mval = reg_meta[r];
                if (mval & 0x8000_0000u32) != 0 || (mval & 15u32) == 0 {
                    continue;
                }
                if !cc_fin {
                    reg_meta[r] = 0;
                    continue;
                }
                let h0 = centered.hs_offsets[r] as usize;
                let h1 = centered.hs_offsets[r + 1] as usize;
                for h in h0..h1 {
                    let mut b_rel = centered.b_hat[h];
                    let a_row = &centered.a_hat[h * p..(h + 1) * p];
                    for j in 0..p {
                        b_rel = fmadd(-a_row[j], cc[j] as f64, b_rel);
                    }
                    if !b_rel.is_finite() || b_rel.abs() > 65_000.0 {
                        reg_meta[r] = 0;
                        break;
                    }
                }
            }
        }

        let mut blocks = HugeVec::from_elem(0u8, tot_blk8 * blk_bytes);

        let fill_chunk =
            |cid: usize, ord_buf: &mut Vec<(f64, usize)>, dst_blks: &mut [u8], base_blk: usize| {
                let cc = &chunk_centers[cid * p..(cid + 1) * p];
                let s0 = cid << chunk_shift;
                let s1 = (s0 + chunk_len).min(nr);
                for &r_u32 in &bvh_leaf_orig_reg[s0..s1] {
                    let r = r_u32 as usize;
                    let mval = reg_meta[r];
                    if (mval & 0x8000_0000u32) != 0 {
                        continue;
                    }
                    let nb8 = (mval & 15u32) as usize;
                    let boff = (mval >> 4) as usize;
                    if nb8 == 0 {
                        continue;
                    }
                    let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
                    let h0 = centered.hs_offsets[r] as usize;
                    let h1 = centered.hs_offsets[r + 1] as usize;
                    ord_buf.clear();
                    for h in h0..h1 {
                        let mut d = centered.b_hat[h];
                        let a_row = &centered.a_hat[h * p..(h + 1) * p];
                        for j in 0..p {
                            d = fmadd(-a_row[j], cr[j], d);
                        }
                        ord_buf.push((d, h));
                    }
                    ord_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    let nf_use = ord_buf.len().min(nb8 * 8);

                    let loc_boff = boff - base_blk;
                    for b in 0..nb8 {
                        let blk = &mut dst_blks
                            [(loc_boff + b) * blk_bytes..(loc_boff + b + 1) * blk_bytes];
                        for l in 0..8 {
                            let idx = b * 8 + l;
                            if idx < nf_use {
                                let h = ord_buf[idx].1;
                                let mut b_rel = centered.b_hat[h];
                                let a_row = &centered.a_hat[h * p..(h + 1) * p];
                                for j in 0..p {
                                    let aj = a_row[j];
                                    b_rel = fmadd(-aj, cc[j] as f64, b_rel);
                                    blk[16 + j * 8 + l] =
                                        ((aj * 127.0).clamp(-127.0, 127.0).round() as i8) as u8;
                                }
                                let nb16 = simd_index::f32_to_f16((-b_rel) as f32).to_le_bytes();
                                blk[l * 2] = nb16[0];
                                blk[l * 2 + 1] = nb16[1];
                            } else {
                                let nb16 = simd_index::f32_to_f16(-4.0f32).to_le_bytes();
                                blk[l * 2] = nb16[0];
                                blk[l * 2 + 1] = nb16[1];
                            }
                        }
                    }
                }
            };

        let mut chunk_blk_off = vec![0usize; n_chunks + 1];
        let mut cur_b = 0usize;
        for cid in 0..n_chunks {
            chunk_blk_off[cid] = cur_b;
            let s0 = cid << chunk_shift;
            let s1 = (s0 + chunk_len).min(nr);
            for &r_u32 in &bvh_leaf_orig_reg[s0..s1] {
                let mval = reg_meta[r_u32 as usize];
                if (mval & 0x8000_0000u32) == 0 {
                    let nb = (mval & 15u32) as usize;
                    if nb > 0 {
                        let end_b = (mval >> 4) as usize + nb;
                        if end_b > cur_b {
                            cur_b = end_b;
                        }
                    }
                }
            }
        }
        chunk_blk_off[n_chunks] = tot_blk8;

        let (n_threads, chunk_c) = resolve_parallel_batch_plan(n_chunks, threads);
        if n_threads <= 1 || n_chunks < 256 {
            let mut ord_buf = Vec::with_capacity(64);
            for cid in 0..n_chunks {
                let b0 = chunk_blk_off[cid];
                let b1 = chunk_blk_off[cid + 1];
                fill_chunk(
                    cid,
                    &mut ord_buf,
                    &mut blocks[b0 * blk_bytes..b1 * blk_bytes],
                    b0,
                );
            }
        } else {
            let mut tasks = Vec::with_capacity(n_threads);
            let mut rem_blks = blocks.as_mut_slice();
            let mut cid_start = 0usize;
            while cid_start < n_chunks {
                let cid_end = (cid_start + chunk_c).min(n_chunks);
                let b0 = chunk_blk_off[cid_start];
                let b1 = chunk_blk_off[cid_end];
                let nblks = b1 - b0;
                let (bh, bt) = rem_blks.split_at_mut(nblks * blk_bytes);
                tasks.push((cid_start, cid_end, b0, bh));
                rem_blks = bt;
                cid_start = cid_end;
            }
            let chunk_blk_ref = &chunk_blk_off;
            run_scoped_batch(tasks, |(c0, c1, b_base, dst_blks)| {
                let mut ord_buf = Vec::with_capacity(64);
                for cid in c0..c1 {
                    let lb0 = chunk_blk_ref[cid] - b_base;
                    let lb1 = chunk_blk_ref[cid + 1] - b_base;
                    fill_chunk(
                        cid,
                        &mut ord_buf,
                        &mut dst_blks[lb0 * blk_bytes..lb1 * blk_bytes],
                        chunk_blk_ref[cid],
                    );
                }
            });
        }

        Self {
            p,
            n_regions: nr,
            enabled: true,
            tol: tol_f32,
            chunk_shift,
            n_chunks,
            blk_bytes,
            reg_meta,
            reg_chunk_u16,
            chunk_centers,
            blocks,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.reg_meta.len() * 4
            + self.reg_chunk_u16.len() * 2
            + self.chunk_centers.len() * 4
            + self.blocks.len()
    }

    /// Screen a single cold region `r` (`mval = reg_meta[r]`) using its chunk center.
    #[inline]
    pub fn pass_single(&self, r: usize, mval: u32, q_hat: &[f64], tier: CpuTier) -> bool {
        if !self.enabled {
            return true;
        }
        let nb8 = (mval & 15u32) as usize;
        if nb8 == 0 {
            return true;
        }
        let boff = (mval >> 4) as usize;
        let cid = self.reg_chunk_u16[r] as usize;
        let cc = &self.chunk_centers[cid * self.p..(cid + 1) * self.p];
        let mut dq_stack = [0.0f32; 32];
        let mut dq_dyn;
        let dq_s: &mut [f32] = if self.p <= 32 {
            &mut dq_stack[..self.p]
        } else {
            dq_dyn = vec![0.0f32; self.p];
            &mut dq_dyn
        };
        let inv127 = 1.0f32 / 127.0f32;
        let mut dq_l1 = 0.0f32;
        let mut q_l1 = 0.0f32;
        for j in 0..self.p {
            let qf = q_hat[j] as f32;
            let d = qf - cc[j];
            dq_l1 += d.abs();
            q_l1 += qf.abs();
            dq_s[j] = d * inv127;
        }
        if !dq_l1.is_finite() || !q_l1.is_finite() {
            return false;
        }
        let err_a = cold_i8_err_a(self.p, dq_l1, q_l1, self.tol);
        simd_index::cold_hrep_i8_pass_packed(
            &self.blocks[boff * self.blk_bytes..(boff + nb8) * self.blk_bytes],
            nb8,
            dq_s,
            err_a,
            tier,
        )
    }

    /// Screen cold region with precomputed chunk `(dq_scaled, err_a)` returning `max_viol`
    /// (`f32::INFINITY` = provably rejected or `NaN`, `-1.0` = uncovered).
    #[inline]
    pub fn margin_with_dq(&self, mval: u32, dq_scaled: &[f32], err_a: f32, tier: CpuTier) -> f32 {
        let nb8 = (mval & 15u32) as usize;
        if nb8 == 0 {
            return -1.0;
        }
        let boff = (mval >> 4) as usize;
        simd_index::cold_hrep_i8_margin_packed(
            &self.blocks[boff * self.blk_bytes..(boff + nb8) * self.blk_bytes],
            nb8,
            dq_scaled,
            err_a,
            tier,
        )
    }

    /// Screen cold region with precomputed chunk `(dq_scaled, err_a)` (used in Tier-2 BVH leaf loop).
    #[inline]
    pub fn pass_with_dq(&self, mval: u32, dq_scaled: &[f32], err_a: f32, tier: CpuTier) -> bool {
        let nb8 = (mval & 15u32) as usize;
        if nb8 == 0 {
            return true;
        }
        let boff = (mval >> 4) as usize;
        simd_index::cold_hrep_i8_pass_packed(
            &self.blocks[boff * self.blk_bytes..(boff + nb8) * self.blk_bytes],
            nb8,
            dq_scaled,
            err_a,
            tier,
        )
    }

    #[inline]
    pub fn prefetch_cold(&self, r: usize, mval: u32, tier: CpuTier) {
        if !self.enabled || (mval & 0x8000_0000u32) != 0 {
            return;
        }
        let boff = (mval >> 4) as usize;
        simd_index::prefetch_t0(&self.blocks, boff * self.blk_bytes, tier);
        simd_index::prefetch_t0(&self.reg_chunk_u16, r, tier);
    }

    /// Prefetch only the single `64 B` block cache line (used in Tier-2 BVH where chunk ID comes from `lis`).
    #[inline]
    pub fn prefetch_cold_block_only(&self, mval: u32, tier: CpuTier) {
        if !self.enabled || (mval & 0x8000_0000u32) != 0 {
            return;
        }
        let boff = (mval >> 4) as usize;
        simd_index::prefetch_t0(&self.blocks, boff * self.blk_bytes, tier);
    }
}

// ---------------------------------------------------------------------------
// 4. Compact Deduplicated `f64` Exact Stage-2 Cold & Borderline H-Rep Filter
// ---------------------------------------------------------------------------

/// Immediate-verification violation threshold for [`ExactColdHrepF64::margin_region`].
///
/// Dominates `.empsol` facet precision drift (`~1e-12`) while staying `~100x` below false
/// adjacent-neighbor margins (`~5e-9`), allowing borderline `(EXACT_IMMED_EPS, tol_eff]`
/// neighbors to be deferred from Tier-1 to Tier-2 BVH (and checked after strictly-interior
/// regions in ascending violation order).
pub const EXACT_IMMED_EPS: f64 = 5.0e-11;

/// Compact canonical-plane-deduplicated `f64` H-rep filter (`a_hat^T q_hat <= b_hat + tol`)
/// sealing Stage-1 `ColdHrepI8` survivors and `ParetoHotAtlas` borderline (`sc == 2`) slots.
#[derive(Clone, Debug, Default)]
pub struct ExactColdHrepF64 {
    pub p: usize,
    pub enabled: bool,
    pub tol: f64,
    pub reg_off: HugeVec<u32>,
    pub reg_cnt: HugeVec<u16>,
    /// Encoded canonical facet IDs: `bit 31 = sign_flip`, `bits 0..31 = plane_id`.
    pub facet_ids: HugeVec<u32>,
    /// Contiguous deduplicated canonical planes `[n_planes * (p + 1)]`: `[a_0..a_{p-1}, b]`.
    pub planes: HugeVec<f64>,
}

impl ExactColdHrepF64 {
    /// Build deduplicated exact `f64` H-rep in canonical `0..nr` region order for regions with
    /// `cheb_r <= sliver_r_thresh` (plus all `HotAtlas` regions when `cover_hot == true`, sealing
    /// `sc == 2` borderline slots).
    pub fn build(
        centered: &CenteredHalfspaces,
        hot: &ParetoHotAtlas,
        sliver_r_thresh: f64,
        cover_hot: bool,
        tol: f64,
    ) -> Self {
        Self::build_with_order(centered, hot, &[], sliver_r_thresh, cover_hot, tol)
    }

    /// Build deduplicated exact `f64` H-rep localizing `facet_ids` and canonical `planes` along
    /// `bvh_leaf_orig_reg` spatial leaf order (`reg_off[r]` / `reg_cnt[r]` remain indexed by
    /// original region ID `r`, zero API or RAM overhead). Smoothly falls back to `0..nr` and
    /// guarantees every region ID in `0..nr` is visited exactly once even if `bvh_leaf_orig_reg`
    /// is empty, partial, or contains duplicates / out-of-range entries.
    pub fn build_with_order(
        centered: &CenteredHalfspaces,
        hot: &ParetoHotAtlas,
        bvh_leaf_orig_reg: &[u32],
        sliver_r_thresh: f64,
        cover_hot: bool,
        tol: f64,
    ) -> Self {
        let (p, nr) = (centered.p, centered.n_regions);
        let safe_tol = if tol.is_finite() { tol.max(1e-8) } else { 1e-8 };
        let Some(stride) = p.checked_add(1) else {
            return Self {
                p,
                enabled: false,
                tol: safe_tol,
                reg_off: HugeVec::new(),
                reg_cnt: HugeVec::new(),
                facet_ids: HugeVec::new(),
                planes: HugeVec::new(),
            };
        };
        if !(sliver_r_thresh > 0.0) || nr == 0 || p == 0 {
            return Self {
                p,
                enabled: false,
                tol: safe_tol,
                reg_off: HugeVec::new(),
                reg_cnt: HugeVec::new(),
                facet_ids: HugeVec::new(),
                planes: HugeVec::new(),
            };
        }

        let mut reg_off = HugeVec::from_elem(0u32, nr);
        let mut reg_cnt = HugeVec::from_elem(0u16, nr);
        let mut facet_ids: Vec<u32> = Vec::new();
        let mut planes: Vec<f64> = Vec::new();

        // Build complete deduplicated region visit order covering `0..nr` exactly once.
        let mut visited = vec![false; nr];
        let mut order: Vec<usize> = Vec::with_capacity(nr);
        for &r_u32 in bvh_leaf_orig_reg {
            let r = r_u32 as usize;
            if r < nr && !visited[r] {
                visited[r] = true;
                order.push(r);
            }
        }
        if order.len() < nr {
            for (r, &seen) in visited.iter().enumerate() {
                if !seen {
                    order.push(r);
                }
            }
        }

        // Quantized bucket dedup matching `CanonicalPartition` (`dedup_tol = 1e-11`).
        const DEDUP_TOL: f64 = 1e-11;
        const INV_BUCKET: f64 = 1e9;
        let mut buckets: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut ord_buf: Vec<(f64, usize)> = Vec::with_capacity(64);
        let mut a_canon = vec![0.0f64; p];

        let mut n_covered = 0usize;
        for r in order {
            let is_hot = hot.orig_to_slot[r] != u32::MAX;
            if !cover_hot && is_hot {
                continue;
            }
            if !(is_hot && cover_hot) && centered.norm_cheb_radii[r] > sliver_r_thresh {
                continue;
            }
            let h0 = centered.hs_offsets[r] as usize;
            let h1 = centered.hs_offsets[r + 1] as usize;
            let nf = h1.saturating_sub(h0);
            if nf == 0 || nf > (u16::MAX as usize) {
                continue;
            }
            // Fail-open (`reg_cnt[r] = 0`) if any facet entry is non-finite.
            let mut all_finite = true;
            for h in h0..h1 {
                if !centered.b_hat[h].is_finite()
                    || centered.a_hat[h * p..(h + 1) * p]
                        .iter()
                        .any(|v| !v.is_finite())
                {
                    all_finite = false;
                    break;
                }
            }
            if !all_finite {
                continue;
            }
            // Guard `u32` facet offset and 31-bit plane ID encoding (`bit 31 = sign_flip`).
            if facet_ids
                .len()
                .checked_add(nf)
                .is_none_or(|end| end > (u32::MAX as usize))
            {
                break;
            }
            if (planes.len() / stride).saturating_add(nf) > 0x7FFF_FFFFusize {
                break;
            }
            n_covered += 1;

            // Sort facets by ascending slack at region Chebyshev center (tightest walls first!).
            let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            ord_buf.clear();
            for h in h0..h1 {
                let mut d = centered.b_hat[h];
                let a_row = &centered.a_hat[h * p..(h + 1) * p];
                for j in 0..p {
                    d = fmadd(-a_row[j], cr[j], d);
                }
                ord_buf.push((d, h));
            }
            ord_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            reg_off[r] = facet_ids.len() as u32;
            reg_cnt[r] = nf as u16;

            for &(_, h) in &ord_buf {
                let a_row = &centered.a_hat[h * p..(h + 1) * p];
                let b_val = centered.b_hat[h];
                // Canonical sign: first entry with |a_j| > 1e-9 is positive.
                let mut sign = 1.0f64;
                for &v in a_row {
                    if v.abs() > 1e-9 {
                        if v < 0.0 {
                            sign = -1.0;
                        }
                        break;
                    }
                }
                let flipped = sign < 0.0;
                for j in 0..p {
                    a_canon[j] = a_row[j] * sign;
                }
                let b_canon = b_val * sign;

                let mut hkey = 0x9E37_79B9_7F4A_7C15u64;
                for &ac in &a_canon {
                    let q = (ac * INV_BUCKET).clamp(-4.0e18, 4.0e18).round() as i64 as u64;
                    hkey ^= q.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    hkey = hkey.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
                }
                let qb = (b_canon * INV_BUCKET).clamp(-4.0e18, 4.0e18).round() as i64 as u64;
                hkey ^= qb.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                hkey ^= hkey >> 31;

                let mut found_pid = u32::MAX;
                if let Some(list) = buckets.get(&hkey) {
                    'cand: for &pid in list {
                        let base = (pid as usize) * stride;
                        if (planes[base + p] - b_canon).abs() > DEDUP_TOL {
                            continue;
                        }
                        for j in 0..p {
                            if (planes[base + j] - a_canon[j]).abs() > DEDUP_TOL {
                                continue 'cand;
                            }
                        }
                        found_pid = pid;
                        break;
                    }
                }
                if found_pid == u32::MAX {
                    found_pid = (planes.len() / stride) as u32;
                    planes.extend_from_slice(&a_canon);
                    planes.push(b_canon);
                    buckets.entry(hkey).or_default().push(found_pid);
                }
                let enc = if flipped {
                    0x8000_0000u32 | found_pid
                } else {
                    found_pid
                };
                facet_ids.push(enc);
            }
        }

        if n_covered == 0 {
            return Self {
                p,
                enabled: false,
                tol: safe_tol,
                reg_off: HugeVec::new(),
                reg_cnt: HugeVec::new(),
                facet_ids: HugeVec::new(),
                planes: HugeVec::new(),
            };
        }

        Self {
            p,
            enabled: true,
            tol: safe_tol,
            reg_off,
            reg_cnt,
            facet_ids: HugeVec::from_vec(facet_ids),
            planes: HugeVec::from_vec(planes),
        }
    }

    /// Exact heap footprint in bytes across all retained `HugeVec` buffers.
    pub fn memory_bytes(&self) -> usize {
        self.reg_off.len() * 4
            + self.reg_cnt.len() * 2
            + self.facet_ids.len() * 4
            + self.planes.len() * 8
    }

    /// Number of unique canonical planes stored.
    #[inline]
    pub fn num_planes(&self) -> usize {
        let stride = self.p + 1;
        self.planes.len().checked_div(stride).unwrap_or(0)
    }

    /// Exact `f64` H-rep margin test for region `r`:
    /// - `f64::NEG_INFINITY`: uncovered (disabled or `cnt == 0`) -> verify immediately
    /// - `f64::INFINITY`: provably outside (`viol > tol_eff`) or non-finite query -> reject
    /// - `<= EXACT_IMMED_EPS`: interior (within `.empsol` facet precision) -> verify immediately
    /// - `(EXACT_IMMED_EPS, tol_eff]`: borderline neighbor -> defer sorted by ascending margin
    #[inline]
    pub fn margin_region(&self, r: usize, q_hat: &[f64], q_l1: f64) -> f64 {
        if !self.enabled {
            return f64::NEG_INFINITY;
        }
        if !q_l1.is_finite() || q_l1 < 0.0 || q_hat.len() < self.p {
            return f64::INFINITY;
        }
        if r >= self.reg_cnt.len() {
            return f64::NEG_INFINITY;
        }
        let cnt = self.reg_cnt[r] as usize;
        if cnt == 0 {
            return f64::NEG_INFINITY;
        }
        let off = self.reg_off[r] as usize;
        let p = self.p;
        let stride = p + 1;
        // Strictly dominates dedup_tol (1e-11) * (1 + q_l1) + f64 rounding.
        let tol_eff = self.tol + 2e-10 * (1.0 + q_l1);
        if !tol_eff.is_finite() {
            return f64::INFINITY;
        }
        let fids = &self.facet_ids[off..off + cnt];
        let pl = self.planes.as_slice();
        let mut max_v = f64::NEG_INFINITY;
        if p == 6 {
            let (q0, q1, q2, q3, q4, q5) =
                (q_hat[0], q_hat[1], q_hat[2], q_hat[3], q_hat[4], q_hat[5]);
            if !(q0.is_finite()
                && q1.is_finite()
                && q2.is_finite()
                && q3.is_finite()
                && q4.is_finite()
                && q5.is_finite())
            {
                return f64::INFINITY;
            }
            for &enc in fids {
                let pid = (enc & 0x7FFF_FFFFu32) as usize;
                let base = pid * 7;
                let row = &pl[base..base + 7];
                let s0 = fmadd(row[0], q0, row[1] * q1);
                let s1 = fmadd(row[2], q2, row[3] * q3);
                let s2 = fmadd(row[4], q4, row[5] * q5);
                let dot = (s0 + s1) + s2;
                let b = row[6];
                let viol = if (enc & 0x8000_0000u32) != 0 {
                    b - dot
                } else {
                    dot - b
                };
                if !(viol <= tol_eff) {
                    return f64::INFINITY;
                }
                if viol > max_v {
                    max_v = viol;
                }
            }
            return max_v;
        }
        for &qj in &q_hat[..p] {
            if !qj.is_finite() {
                return f64::INFINITY;
            }
        }
        for &enc in fids {
            let pid = (enc & 0x7FFF_FFFFu32) as usize;
            let base = pid * stride;
            let row = &pl[base..base + stride];
            let mut dot = 0.0f64;
            for j in 0..p {
                dot = fmadd(row[j], q_hat[j], dot);
            }
            let b = row[p];
            let viol = if (enc & 0x8000_0000u32) != 0 {
                b - dot
            } else {
                dot - b
            };
            if !(viol <= tol_eff) {
                return f64::INFINITY;
            }
            if viol > max_v {
                max_v = viol;
            }
        }
        max_v
    }

    /// Exact `f64` H-rep test for region `r` (`true` => passes or uncovered, `false` => provably outside).
    #[inline]
    pub fn pass_region(&self, r: usize, q_hat: &[f64], q_l1: f64) -> bool {
        self.margin_region(r, q_hat, q_l1) < f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::types::{ProblemClass, RegionFlags, SolveDiagnostics, SolveStatus};

    fn make_grid_4x4() -> ExplicitSolution {
        let (p, n, grid) = (2usize, 1usize, 4usize);
        let nr = grid * grid;
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        for ix in 0..grid {
            let lx = -1.0 + 2.0 * (ix as f64) / (grid as f64);
            let hx = -1.0 + 2.0 * ((ix + 1) as f64) / (grid as f64);
            for iy in 0..grid {
                let ly = -1.0 + 2.0 * (iy as f64) / (grid as f64);
                let hy = -1.0 + 2.0 * ((iy + 1) as f64) / (grid as f64);
                a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
                b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
                hs_offsets.push(b_reg.len() as u64);
                cheb_centers.extend_from_slice(&[0.5 * (lx + hx), 0.5 * (ly + hy)]);
                cheb_radii.push(0.5 * (hx - lx));
            }
        }
        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m: 0,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: nr,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![RegionFlags::empty().bits(); nr],
            active_offsets: vec![0u64; nr + 1],
            active_indices: Vec::new(),
            f_z: vec![0.0; nr * p],
            g_z: (0..nr).map(|r| r as f64).collect(),
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    }

    #[test]
    fn test_exact_cold_hrep_f64_bvh_leaf_order_equivalence() {
        let sol = make_grid_4x4();
        let nr = sol.n_regions;
        let centered = CenteredHalfspaces::build(&sol, None, 1).expect("centered");
        let audit = RawLawAudit::run(&sol, None, 1e-8, 1);
        let hot = ParetoHotAtlas::build(
            &sol,
            &centered,
            &audit,
            &[],
            0,
            0,
            HotLawMode::FullF64,
            1e-8,
            1,
        );

        let exact_def = ExactColdHrepF64::build(&centered, &hot, f64::INFINITY, true, 1e-8);
        // Custom shuffled permutation of `0..nr`.
        let perm: Vec<u32> = (0..nr as u32).map(|i| (i * 7 + 3) % (nr as u32)).collect();
        let exact_perm =
            ExactColdHrepF64::build_with_order(&centered, &hot, &perm, f64::INFINITY, true, 1e-8);
        // Malformed partial permutation with duplicates and out-of-range IDs must still cover `0..nr` once!
        let partial_dup = [15u32, 2, 15, u32::MAX, 999, 7, 2, 0];
        let exact_partial = ExactColdHrepF64::build_with_order(
            &centered,
            &hot,
            &partial_dup,
            f64::INFINITY,
            true,
            1e-8,
        );

        assert!(exact_def.enabled && exact_perm.enabled && exact_partial.enabled);
        assert_eq!(exact_def.num_planes(), exact_perm.num_planes());
        assert_eq!(exact_def.num_planes(), exact_partial.num_planes());
        assert_eq!(exact_def.memory_bytes(), exact_perm.memory_bytes());
        assert_eq!(exact_def.memory_bytes(), exact_partial.memory_bytes());

        // Verify `reg_off` follows `perm` monotonically (confirming BVH leaf-order layout).
        for w in perm.windows(2) {
            assert!(exact_perm.reg_off[w[0] as usize] < exact_perm.reg_off[w[1] as usize]);
        }

        // Verify `margin_region(r, q, q_l1)` matches identically across all `r in 0..nr` and test points.
        let mut pts: Vec<[f64; 2]> = Vec::new();
        for r in 0..nr {
            pts.push([
                centered.norm_cheb_centers[r * 2],
                centered.norm_cheb_centers[r * 2 + 1],
            ]);
        }
        pts.push([-0.5 + 1.0e-11, -0.75]); // <= EXACT_IMMED_EPS
        pts.push([-0.5 + 5.0e-9, -0.75]); // borderline deferred
        pts.push([0.0, 0.0]); // 4-way corner
        pts.push([f64::NAN, 0.0]); // fail-closed NaN

        for th in &pts {
            let ql1 = th[0].abs() + th[1].abs();
            for r in 0..nr {
                let m0 = exact_def.margin_region(r, th, ql1);
                let m1 = exact_perm.margin_region(r, th, ql1);
                let m2 = exact_partial.margin_region(r, th, ql1);
                assert_eq!(m0.is_finite(), m1.is_finite());
                assert_eq!(m0.is_finite(), m2.is_finite());
                if m0.is_finite() {
                    assert!((m0 - m1).abs() <= 1e-14, "r={r} th={th:?} m0={m0} m1={m1}");
                    assert!((m0 - m2).abs() <= 1e-14, "r={r} th={th:?} m0={m0} m2={m2}");
                } else {
                    assert_eq!(m0, m1);
                    assert_eq!(m0, m2);
                }
            }
        }
    }
}
