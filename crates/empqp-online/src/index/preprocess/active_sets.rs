//! Compact lossless active-set storage (`8–24 B/CR`) with 1-cycle violation bitmask
//! filtering and optional packed BF16 offline Banach LDLT pre-certification hints.

use std::collections::HashMap;

use empqp_core::cpu::{CpuTier, HugeVec};
use empqp_core::eft::{f64_to_f32_down, f64_to_f32_up};
use empqp_core::types::ExplicitSolution;

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch};
use crate::index::simd_index;

use super::lu_banach::{
    banach_certify_lu_ir_full, lu_cert_bounds, LU_IR_BANACH_FAST_RHO_MAX, LU_IR_BANACH_RHO_MAX,
    LU_IR_CERT_RHO_MAX,
};
use super::schur_core::SchurQpCore;

/// Internal compact representation selected automatically from problem constraint count `m`.
#[derive(Clone, Debug)]
pub enum ActiveSetStorage {
    /// `m <= 64`: 8 B/CR bitmask (2 MiB THP backed for large tables).
    Mask64(HugeVec<u64>),
    /// `64 < m <= 128`: 16 B/CR bitmask (2 MiB THP backed for large tables).
    Mask128(HugeVec<[u64; 2]>),
    /// `128 < m <= 255`: CSR packed `u8` indices.
    PackedU8 { offsets: Vec<u32>, indices: Vec<u8> },
    /// `m > 255`: CSR packed `u32` indices.
    PackedU32 {
        offsets: Vec<u32>,
        indices: Vec<u32>,
    },
}

/// Lossless `1.00x` zero-duplication active-set table indexed directly by original `region_id`.
#[derive(Clone, Debug)]
pub struct CompactActiveSets {
    pub m: usize,
    pub n_regions: usize,
    pub max_k: usize,
    pub storage: ActiveSetStorage,
    /// Optional per-region packed BF16 offline Banach LDLT bounds
    /// (`low16 = cond_ratio_lb`, `high16 = inv_norm_ub`); empty (`0 B`) when unused.
    pub ldlt_banach_bf16: HugeVec<u32>,
    /// Optional `+1 bit/CR` offline Banach LU+EFT-IR Tier-0+ certification bitset
    /// (set iff BOTH `CpuTier::Scalar` and `CpuTier::active()` pass `rho_ir <= LU_IR_BANACH_RHO_MAX`
    /// while at least one tier fails `O(d^2)` Higham M-matrix `rho_ir <= LU_IR_CERT_RHO_MAX`);
    /// empty (`0 B`) when unused.
    pub lu_banach_cert_bits: Vec<u64>,
    /// Optional `+1 bit/CR` slow-contraction sub-bitset for Tier-0+ regions requiring `18`-step
    /// EFT-IR (`LU_IR_BANACH_FAST_RHO_MAX < rho_ir <= LU_IR_BANACH_RHO_MAX`); empty (`0 B`) when
    /// every Tier-0+ region satisfies `rho_ir <= LU_IR_BANACH_FAST_RHO_MAX` (`4`-step EFT-IR).
    pub lu_banach_slow_bits: Vec<u64>,
}

impl CompactActiveSets {
    /// Sentinel: offline Banach LDLT certification failed or underflowed/overflowed BF16.
    pub const BANACH_BF16_UNCERTIFIED: u32 = 0x7F80_0000;
    /// Sentinel: offline Banach LDLT certification was not triggered (`cond_raw >= 2e-4`, `k == 0`, or `k > 32`).
    pub const BANACH_BF16_NOT_COMPUTED: u32 = 0xFFFF_FFFF;

    /// Build compact active-set store from `sol` (stripping equalities when `is_eq` is provided).
    pub fn build(sol: &ExplicitSolution, is_eq: Option<&[bool]>) -> Self {
        let m = sol.m;
        let nr = sol.n_regions;
        let mut max_k = 0usize;
        for r in 0..nr {
            let k = sol
                .region_active_set(r)
                .iter()
                .filter(|&&c| (c as usize) < m && !is_eq.is_some_and(|eq| eq[c as usize]))
                .count();
            if k > max_k {
                max_k = k;
            }
        }
        let storage = if m <= 64 {
            let mut masks = HugeVec::from_elem(0u64, nr);
            for r in 0..nr {
                let mut w = 0u64;
                for &idx_u32 in sol.region_active_set(r) {
                    let c = idx_u32 as usize;
                    if c < m && !is_eq.is_some_and(|eq| eq[c]) {
                        w |= 1u64 << c;
                    }
                }
                masks[r] = w;
            }
            ActiveSetStorage::Mask64(masks)
        } else if m <= 128 {
            let mut masks = HugeVec::from_elem([0u64; 2], nr);
            for r in 0..nr {
                let mut lo = 0u64;
                let mut hi = 0u64;
                for &idx_u32 in sol.region_active_set(r) {
                    let c = idx_u32 as usize;
                    if c < m && !is_eq.is_some_and(|eq| eq[c]) {
                        if c < 64 {
                            lo |= 1u64 << c;
                        } else {
                            hi |= 1u64 << (c - 64);
                        }
                    }
                }
                masks[r] = [lo, hi];
            }
            ActiveSetStorage::Mask128(masks)
        } else if m <= 255 {
            let mut offsets = Vec::with_capacity(nr + 1);
            let mut indices = Vec::with_capacity(sol.active_indices.len());
            for r in 0..nr {
                offsets.push(indices.len() as u32);
                for &idx_u32 in sol.region_active_set(r) {
                    let c = idx_u32 as usize;
                    if c < m && !is_eq.is_some_and(|eq| eq[c]) {
                        indices.push(c as u8);
                    }
                }
            }
            offsets.push(indices.len() as u32);
            ActiveSetStorage::PackedU8 { offsets, indices }
        } else {
            let mut offsets = Vec::with_capacity(nr + 1);
            let mut indices = Vec::with_capacity(sol.active_indices.len());
            for r in 0..nr {
                offsets.push(indices.len() as u32);
                for &idx_u32 in sol.region_active_set(r) {
                    let c = idx_u32 as usize;
                    if c < m && !is_eq.is_some_and(|eq| eq[c]) {
                        indices.push(idx_u32);
                    }
                }
            }
            offsets.push(indices.len() as u32);
            ActiveSetStorage::PackedU32 { offsets, indices }
        };

        Self {
            m,
            n_regions: nr,
            max_k,
            storage,
            ldlt_banach_bf16: HugeVec::new(),
            lu_banach_cert_bits: Vec::new(),
            lu_banach_slow_bits: Vec::new(),
        }
    }

    /// Encode `(cond_ratio, inv_norm_ub)` into packed directed-rounded BF16:
    /// - low 16 bits: `cond_ratio` rounded strictly downward (`<= cond_ratio`) to positive finite BF16;
    /// - high 16 bits: `inv_norm_ub` rounded strictly upward (`>= inv_norm_ub`) to positive finite BF16.
    ///
    /// Fails closed to [`Self::BANACH_BF16_UNCERTIFIED`] on non-positive/non-finite inputs,
    /// downward underflow to `0.0`, or upward overflow to `+Inf`.
    #[inline]
    pub fn encode_ldlt_banach_bf16(cond_ratio: f64, inv_norm_ub: f64) -> u32 {
        if !(cond_ratio.is_finite()
            && cond_ratio > 0.0
            && inv_norm_ub.is_finite()
            && inv_norm_ub > 0.0)
        {
            return Self::BANACH_BF16_UNCERTIFIED;
        }
        let c_f32 = f64_to_f32_down(cond_ratio);
        if !(c_f32.is_finite() && c_f32 > 0.0) {
            return Self::BANACH_BF16_UNCERTIFIED;
        }
        let cond_bf = (c_f32.to_bits() >> 16) as u16;
        if cond_bf == 0 || cond_bf >= 0x7F80 {
            return Self::BANACH_BF16_UNCERTIFIED;
        }
        let i_f32 = f64_to_f32_up(inv_norm_ub);
        if !(i_f32.is_finite() && i_f32 > 0.0) {
            return Self::BANACH_BF16_UNCERTIFIED;
        }
        let inv_bf = ((i_f32.to_bits() + 0xFFFF) >> 16) as u16;
        if inv_bf == 0 || inv_bf >= 0x7F80 {
            return Self::BANACH_BF16_UNCERTIFIED;
        }
        ((inv_bf as u32) << 16) | (cond_bf as u32)
    }

    /// Decode packed BF16 offline Banach bounds `(cond_ratio_lb, inv_norm_ub)`.
    /// Returns `None` for both sentinels and any non-finite or non-positive bit pattern.
    #[inline]
    pub fn decode_ldlt_banach_bf16(packed: u32) -> Option<(f64, f64)> {
        if packed == Self::BANACH_BF16_UNCERTIFIED || packed == Self::BANACH_BF16_NOT_COMPUTED {
            return None;
        }
        let cond_bf = (packed & 0xFFFF) as u16;
        let inv_bf = (packed >> 16) as u16;
        if cond_bf == 0 || cond_bf >= 0x7F80 || inv_bf == 0 || inv_bf >= 0x7F80 {
            return None;
        }
        let cond_lb = f32::from_bits((cond_bf as u32) << 16) as f64;
        let inv_ub = f32::from_bits((inv_bf as u32) << 16) as f64;
        if cond_lb.is_finite() && cond_lb > 0.0 && inv_ub.is_finite() && inv_ub > 0.0 {
            Some((cond_lb, inv_ub))
        } else {
            None
        }
    }

    /// Return the optional packed BF16 offline Banach pre-certification hint for region `r`.
    #[inline]
    pub fn banach_hint(&self, r: usize) -> Option<u32> {
        self.ldlt_banach_bf16.get(r).copied()
    }

    /// Return `true` iff region `r` is offline-certified for Tier-0+ Banach LU + EFT-IR.
    #[inline]
    pub fn is_lu_banach_certified(&self, r: usize) -> bool {
        if r >= self.n_regions {
            return false;
        }
        self.lu_banach_cert_bits
            .get(r >> 6)
            .is_some_and(|&w| ((w >> (r & 63)) & 1) != 0)
    }

    /// Return offline Banach LU+EFT-IR Tier-0+ level for region `r`:
    /// `0` = not Tier-0+, `1` = fast (`<= 4` EFT-IR iters, `rho_ir <= 1e-5`),
    /// `2` = slow (`<= 18` EFT-IR iters, `rho_ir <= 0.1`).
    #[inline]
    pub(crate) fn lu_banach_tier(&self, r: usize) -> u8 {
        if !self.is_lu_banach_certified(r) {
            return 0;
        }
        if self
            .lu_banach_slow_bits
            .get(r >> 6)
            .is_some_and(|&w| ((w >> (r & 63)) & 1) != 0)
        {
            2
        } else {
            1
        }
    }

    /// Populate the optional `+1 bit/CR` offline Banach LU+EFT-IR Tier-0+ bitset (plus optional
    /// slow-tier bitset when `rho_ir > LU_IR_BANACH_FAST_RHO_MAX`) via exact row-order active-set
    /// deduplication and dual-tier (`Scalar` + `CpuTier::active()`) certification.
    ///
    /// Leaves `self.lu_banach_cert_bits` empty (`0 B`) whenever `d > 48`, dimensions exceed cached
    /// saddle limits, or every region already passes `O(d^2)` Higham M-matrix certification on both tiers.
    pub(crate) fn populate_lu_banach_cert_bits(&mut self, qp: &SchurQpCore, threads: usize) {
        self.lu_banach_cert_bits.clear();
        self.lu_banach_slow_bits.clear();
        let nr = self.n_regions;
        if nr == 0
            || qp.m > 256
            || qp.n > 64
            || qp.n.saturating_add(qp.n_eq) > 48
            || qp.raw.eq.len() < qp.n_eq
        {
            return;
        }
        let max_k_allowed = 48usize - (qp.n + qp.n_eq);

        // Exact row-order deduplication (NEVER sorts PackedU8/PackedU32 slices so pivot order
        // matches online `fill_saddle_kkt` bit-for-bit!).
        let mut reg_to_uid = vec![u32::MAX; nr];
        let mut unique_rep_reg: Vec<u32> = Vec::new();
        match &self.storage {
            ActiveSetStorage::Mask64(v) => {
                let mut map: HashMap<u64, u32> = HashMap::with_capacity(nr.min(4096));
                for r in 0..nr {
                    let mask = v[r];
                    if (mask.count_ones() as usize) > max_k_allowed {
                        continue;
                    }
                    let uid = *map.entry(mask).or_insert_with(|| {
                        let id = unique_rep_reg.len() as u32;
                        unique_rep_reg.push(r as u32);
                        id
                    });
                    reg_to_uid[r] = uid;
                }
            }
            ActiveSetStorage::Mask128(v) => {
                let mut map: HashMap<[u64; 2], u32> = HashMap::with_capacity(nr.min(4096));
                for r in 0..nr {
                    let mask = v[r];
                    if ((mask[0].count_ones() + mask[1].count_ones()) as usize) > max_k_allowed {
                        continue;
                    }
                    let uid = *map.entry(mask).or_insert_with(|| {
                        let id = unique_rep_reg.len() as u32;
                        unique_rep_reg.push(r as u32);
                        id
                    });
                    reg_to_uid[r] = uid;
                }
            }
            ActiveSetStorage::PackedU8 { offsets, indices } => {
                let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(nr.min(4096));
                for r in 0..nr {
                    let s = offsets[r] as usize;
                    let e = offsets[r + 1] as usize;
                    if e.saturating_sub(s) > max_k_allowed {
                        continue;
                    }
                    let key = &indices[s..e];
                    let uid = *map.entry(key).or_insert_with(|| {
                        let id = unique_rep_reg.len() as u32;
                        unique_rep_reg.push(r as u32);
                        id
                    });
                    reg_to_uid[r] = uid;
                }
            }
            ActiveSetStorage::PackedU32 { offsets, indices } => {
                let mut map: HashMap<&[u32], u32> = HashMap::with_capacity(nr.min(4096));
                for r in 0..nr {
                    let s = offsets[r] as usize;
                    let e = offsets[r + 1] as usize;
                    if e.saturating_sub(s) > max_k_allowed {
                        continue;
                    }
                    let key = &indices[s..e];
                    let uid = *map.entry(key).or_insert_with(|| {
                        let id = unique_rep_reg.len() as u32;
                        unique_rep_reg.push(r as u32);
                        id
                    });
                    reg_to_uid[r] = uid;
                }
            }
        }

        let n_unique = unique_rep_reg.len();
        if n_unique == 0 {
            return;
        }

        let active_tier = CpuTier::active();
        // Per-unique-active-set Tier-0+ class: 0 = none/M-matrix, 1 = fast (4-iter), 2 = slow (18-iter).
        let mut unique_tier = vec![0u8; n_unique];
        {
            let this_ro: &CompactActiveSets = self;
            let certify_uid = |uid: usize,
                               act_buf: &mut [u32; 48],
                               all_w: &mut [usize; 48],
                               kmat: &mut [f64],
                               lu: &mut [f64],
                               piv: &mut [usize; 48]|
             -> u8 {
                let rep_r = unique_rep_reg[uid] as usize;
                let k = this_ro.decode(rep_r, act_buf);
                let ka = qp.n_eq + k;
                let d = qp.n + ka;
                if d > 48 {
                    return 0;
                }
                for e in 0..qp.n_eq {
                    let row = qp.raw.eq[e] as usize;
                    if row >= qp.m {
                        return 0;
                    }
                    all_w[e] = row;
                }
                for i in 0..k {
                    let row = act_buf[i] as usize;
                    if row >= qp.m {
                        return 0;
                    }
                    all_w[qp.n_eq + i] = row;
                }
                qp.fill_saddle_kkt(&all_w[..ka], &mut kmat[..d * d]);

                // Returns `(mmat_ok, banach_tier)` where `banach_tier` is 0=fail, 1=fast (<=1e-5), 2=slow (<=0.1).
                let mut eval_tier = |tier: CpuTier| -> (bool, u8) {
                    lu[..d * d].copy_from_slice(&kmat[..d * d]);
                    for (i, slot) in piv[..d].iter_mut().enumerate() {
                        *slot = i;
                    }
                    if !simd_index::pivoted_lu_factor_f64(
                        &mut lu[..d * d],
                        &mut piv[..d],
                        d,
                        1e-15,
                        tier,
                    ) {
                        return (false, 0);
                    }
                    let b = lu_cert_bounds(&lu[..d * d], d);
                    if b.rho_ir.is_finite() && b.rho_ir <= LU_IR_CERT_RHO_MAX {
                        return (true, 0);
                    }
                    let bt = banach_certify_lu_ir_full(
                        &kmat[..d * d],
                        &lu[..d * d],
                        &piv[..d],
                        d,
                        LU_IR_BANACH_FAST_RHO_MAX,
                    )
                    .map_or(0, |c| {
                        if c.rho_ir.is_finite() && c.rho_ir <= LU_IR_BANACH_FAST_RHO_MAX {
                            1
                        } else if c.rho_ir.is_finite() && c.rho_ir <= LU_IR_BANACH_RHO_MAX {
                            2
                        } else {
                            0
                        }
                    });
                    (false, bt)
                };

                let (s_mmat, s_bt) = eval_tier(CpuTier::Scalar);
                if !(s_mmat || s_bt > 0) {
                    return 0;
                }
                let (a_mmat, a_bt) = if active_tier == CpuTier::Scalar {
                    (s_mmat, s_bt)
                } else {
                    eval_tier(active_tier)
                };
                if s_mmat && a_mmat {
                    return 0;
                }
                if (s_mmat || s_bt > 0) && (a_mmat || a_bt > 0) {
                    s_bt.max(a_bt)
                } else {
                    0
                }
            };

            let (n_threads, chunk_u) = resolve_parallel_batch_plan(n_unique, threads);
            if n_threads <= 1 || n_unique < 32 {
                let mut act_buf = [0u32; 48];
                let mut all_w = [0usize; 48];
                let mut kmat = vec![0.0f64; 48 * 48];
                let mut lu = vec![0.0f64; 48 * 48];
                let mut piv = [0usize; 48];
                for (uid, slot) in unique_tier.iter_mut().enumerate() {
                    *slot =
                        certify_uid(uid, &mut act_buf, &mut all_w, &mut kmat, &mut lu, &mut piv);
                }
            } else {
                let mut tasks = Vec::with_capacity(n_threads);
                let mut rem = unique_tier.as_mut_slice();
                let mut u0 = 0usize;
                while u0 < n_unique {
                    let take = chunk_u.min(n_unique - u0);
                    let (hd, tl) = rem.split_at_mut(take);
                    tasks.push((u0, hd));
                    rem = tl;
                    u0 += take;
                }
                run_scoped_batch(tasks, |(base, dst)| {
                    let mut act_buf = [0u32; 48];
                    let mut all_w = [0usize; 48];
                    let mut kmat = vec![0.0f64; 48 * 48];
                    let mut lu = vec![0.0f64; 48 * 48];
                    let mut piv = [0usize; 48];
                    for (local, slot) in dst.iter_mut().enumerate() {
                        *slot = certify_uid(
                            base + local,
                            &mut act_buf,
                            &mut all_w,
                            &mut kmat,
                            &mut lu,
                            &mut piv,
                        );
                    }
                });
            }
        }

        if unique_tier.iter().any(|&v| v > 0) {
            let mut bits = vec![0u64; (nr + 63) >> 6];
            let has_slow = unique_tier.contains(&2);
            let mut slow_bits = if has_slow {
                vec![0u64; (nr + 63) >> 6]
            } else {
                Vec::new()
            };
            for (r, &uid) in reg_to_uid.iter().enumerate() {
                if uid != u32::MAX {
                    let t = unique_tier[uid as usize];
                    if t > 0 {
                        bits[r >> 6] |= 1u64 << (r & 63);
                        if t == 2 {
                            slow_bits[r >> 6] |= 1u64 << (r & 63);
                        }
                    }
                }
            }
            self.lu_banach_cert_bits = bits;
            self.lu_banach_slow_bits = slow_bits;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let storage_bytes = match &self.storage {
            ActiveSetStorage::Mask64(v) => v.len() * 8,
            ActiveSetStorage::Mask128(v) => v.len() * 16,
            ActiveSetStorage::PackedU8 { offsets, indices } => offsets.len() * 4 + indices.len(),
            ActiveSetStorage::PackedU32 { offsets, indices } => {
                offsets.len() * 4 + indices.len() * 4
            }
        };
        storage_bytes
            + self.ldlt_banach_bf16.len() * 4
            + self.lu_banach_cert_bits.len() * 8
            + self.lu_banach_slow_bits.len() * 8
    }

    /// 1-cycle mathematically exact violation bitmask theorem filter (`false` = provably suboptimal).
    #[inline]
    pub fn pass_viol_bitmask(
        &self,
        r: usize,
        viol_loose: &[u64; 2],
        viol_strict: &[u64; 2],
    ) -> bool {
        match &self.storage {
            ActiveSetStorage::Mask64(v) => {
                let w = v[r];
                if w == 0 {
                    viol_strict[0] == 0
                } else {
                    (w & viol_loose[0]) != 0
                }
            }
            ActiveSetStorage::Mask128(v) => {
                let [w0, w1] = v[r];
                if (w0 | w1) == 0 {
                    (viol_strict[0] | viol_strict[1]) == 0
                } else {
                    ((w0 & viol_loose[0]) | (w1 & viol_loose[1])) != 0
                }
            }
            ActiveSetStorage::PackedU8 { .. } | ActiveSetStorage::PackedU32 { .. } => true,
        }
    }

    /// Decode active inequality indices for region `r` into `out`, returning count `k`.
    #[inline]
    pub fn decode(&self, r: usize, out: &mut [u32]) -> usize {
        let mut k = 0usize;
        match &self.storage {
            ActiveSetStorage::Mask64(v) => {
                let mut w = v[r];
                while w != 0 && k < out.len() {
                    out[k] = w.trailing_zeros();
                    k += 1;
                    w &= w - 1;
                }
            }
            ActiveSetStorage::Mask128(v) => {
                let mut w0 = v[r][0];
                while w0 != 0 && k < out.len() {
                    out[k] = w0.trailing_zeros();
                    k += 1;
                    w0 &= w0 - 1;
                }
                let mut w1 = v[r][1];
                while w1 != 0 && k < out.len() {
                    out[k] = 64 + w1.trailing_zeros();
                    k += 1;
                    w1 &= w1 - 1;
                }
            }
            ActiveSetStorage::PackedU8 { offsets, indices } => {
                let s = offsets[r] as usize;
                let e = offsets[r + 1] as usize;
                for &c in &indices[s..e] {
                    if k < out.len() {
                        out[k] = c as u32;
                        k += 1;
                    }
                }
            }
            ActiveSetStorage::PackedU32 { offsets, indices } => {
                let s = offsets[r] as usize;
                let e = offsets[r + 1] as usize;
                for &c in &indices[s..e] {
                    if k < out.len() {
                        out[k] = c;
                        k += 1;
                    }
                }
            }
        }
        k
    }
}
