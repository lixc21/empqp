//! Tier-1 whitened two-pass Modified Gram-Schmidt QR solver and minimal `licq_circuit` cache.
//!
//! # Architectural Boundary
//! Bridges the conditioning gap between Tier-1 Gram Cholesky ($\kappa(G_A) = \kappa(A_{u,A})^2$) and
//! Tier-2 unwhitened Householder QR + EFT-IR. When Tier-1 Cholesky fails or exceeds `amp > 0.05` on a
//! strictly convex problem with `cond(L_H) <= 1e4`, [`try_factor_and_solve_tier1_mgs_qr_ws`] factors
//! the tall matrix $M = A_{u,\text{unit},A}^T = Q R$ directly via two-pass Modified Gram-Schmidt with
//! linear conditioning $\kappa(R) = \kappa(A_{u,A})$, computing the primal whitened law $[g_u, f_u] = -Q^T Z$
//! from orthonormal $Q$ (zero $R^{-1}$ amplification) and the dual law $[\tilde{g}_\lambda, \tilde{f}_\lambda] = R^{-1} Z$
//! with one residual refinement step. Also maintains the antichain-minimal `licq_circuit` dependent
//! inequality bitmask cache (`<= 16` bits, capacity `256`) shared by Tier-1 Cholesky, Tier-1 MGS QR, and Tier-2.
//!
//! # Primary Types & Entry Points
//! - [`MgsQrScratch`] & [`MgsQrOutcome`]: Reusable workspace buffers and Tier-1 MGS QR outcome.
//! - [`try_factor_and_solve_tier1_mgs_qr_ws`]: Two-pass MGS QR factorization, conditioning gate, and law solver.
//! - [`CompactCircuit`] & [`SharedLicqCircuits`]: Cache-friendly `m <= 65_534` minimal dependent
//!   circuit cache (`1..=16` indices) and lock-free cross-worker publication hub (`5`-word release/acquire slots).
//! - [`is_licq_circuit_superset`], [`seed_collinear_licq_circuits`], & [`verify_and_record_unwhitened_circuit`]:
//!   `O(1)` bitwise/Bloom superset lookup and certified unwhitened minimal dependent circuit extraction.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use empqp_core::cpu::fmadd;
#[cfg(target_arch = "x86_64")]
use empqp_core::cpu::CpuTier;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

pub(crate) const LICQ_CIRCUIT_CAP: usize = 256;
pub(crate) const SHARED_LICQ_CAP: usize = 1024;
pub(crate) const MAX_LICQ_CIRCUIT_BITS: usize = 16;
pub(crate) const MAX_LICQ_SUPP: usize = MAX_LICQ_CIRCUIT_BITS - 1;
pub(crate) const MAX_COMPACT_LICQ_M: usize = 65_534;

/// Compact value-type minimal dependent inequality subset (`1..=16` indices, `m_ineq <= 65_534`)
/// with a 64-bit folded Bloom signature for single-instruction rejection (48 bytes, fits in 1 cache line).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompactCircuit {
    pub idx: [u16; MAX_LICQ_CIRCUIT_BITS],
    pub len: u8,
    pub sig: u64,
}

impl CompactCircuit {
    /// Construct a canonical strictly-ascending compact circuit from `indices`.
    #[inline]
    pub(crate) fn from_indices(m_ineq: usize, indices: &[usize]) -> Option<Self> {
        if m_ineq == 0
            || m_ineq > MAX_COMPACT_LICQ_M
            || indices.is_empty()
            || indices.len() > MAX_LICQ_CIRCUIT_BITS
        {
            return None;
        }
        let mut raw = [u16::MAX; MAX_LICQ_CIRCUIT_BITS];
        for (t, &b) in indices.iter().enumerate() {
            if b >= m_ineq || b >= MAX_COMPACT_LICQ_M {
                return None;
            }
            raw[t] = b as u16;
        }
        let n_raw = indices.len();
        raw[..n_raw].sort_unstable();
        let mut idx = [u16::MAX; MAX_LICQ_CIRCUIT_BITS];
        let mut len = 0usize;
        let mut sig = 0u64;
        for &b in &raw[..n_raw] {
            if len == 0 || b != idx[len - 1] {
                idx[len] = b;
                sig |= 1u64 << (b & 63);
                len += 1;
            }
        }
        if len == 0 || len > MAX_LICQ_CIRCUIT_BITS {
            return None;
        }
        Some(Self {
            idx,
            len: len as u8,
            sig,
        })
    }

    /// Construct a compact circuit from a `u64` bitmask (`1..=MAX_LICQ_CIRCUIT_BITS` bits set).
    #[inline]
    pub(crate) fn from_mask64(mask: u64) -> Option<Self> {
        let bits = mask.count_ones() as usize;
        if bits == 0 || bits > MAX_LICQ_CIRCUIT_BITS {
            return None;
        }
        let mut idx = [u16::MAX; MAX_LICQ_CIRCUIT_BITS];
        let mut rem = mask;
        let mut len = 0usize;
        while rem != 0 {
            idx[len] = rem.trailing_zeros() as u16;
            rem &= rem - 1;
            len += 1;
        }
        Some(Self {
            idx,
            len: len as u8,
            sig: mask,
        })
    }

    #[inline(always)]
    pub(crate) fn contains(&self, bit: usize) -> bool {
        if bit > u16::MAX as usize || ((self.sig >> (bit & 63)) & 1) == 0 {
            return false;
        }
        let target = bit as u16;
        let len = self.len as usize;
        for t in 0..len {
            if self.idx[t] == target {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn is_valid_for(&self, m_ineq: usize) -> bool {
        let len = self.len as usize;
        if len == 0 || len > MAX_LICQ_CIRCUIT_BITS || m_ineq > MAX_COMPACT_LICQ_M {
            return false;
        }
        let mut expected_sig = 0u64;
        for t in 0..len {
            let b = self.idx[t] as usize;
            if b >= m_ineq || b >= MAX_COMPACT_LICQ_M {
                return false;
            }
            if t > 0 && self.idx[t] <= self.idx[t - 1] {
                return false;
            }
            expected_sig |= 1u64 << (b & 63);
        }
        for &unused in &self.idx[len..MAX_LICQ_CIRCUIT_BITS] {
            if unused != u16::MAX {
                return false;
            }
        }
        self.sig == expected_sig
    }

    #[inline]
    pub(crate) fn is_subset_of(&self, sup: &CompactCircuit) -> bool {
        if self.len > sup.len || (sup.sig & self.sig) != self.sig {
            return false;
        }
        let s_len = self.len as usize;
        let p_len = sup.len as usize;
        let mut j = 0usize;
        for i in 0..s_len {
            let target = self.idx[i];
            while j < p_len && sup.idx[j] < target {
                j += 1;
            }
            if j >= p_len || sup.idx[j] != target {
                return false;
            }
            j += 1;
        }
        true
    }

    #[inline(always)]
    pub(crate) fn is_subset_of_words(&self, cand_fold: u64, words: &[u64]) -> bool {
        if (cand_fold & self.sig) != self.sig {
            return false;
        }
        let len = self.len as usize;
        for t in 0..len {
            let bit = self.idx[t] as usize;
            let w = bit >> 6;
            if w >= words.len() || ((words[w] >> (bit & 63)) & 1) == 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn pack(&self) -> (u64, u64, u64, u64, u64) {
        let w0 = (self.idx[0] as u64)
            | ((self.idx[1] as u64) << 16)
            | ((self.idx[2] as u64) << 32)
            | ((self.idx[3] as u64) << 48);
        let w1 = (self.idx[4] as u64)
            | ((self.idx[5] as u64) << 16)
            | ((self.idx[6] as u64) << 32)
            | ((self.idx[7] as u64) << 48);
        let w2 = (self.idx[8] as u64)
            | ((self.idx[9] as u64) << 16)
            | ((self.idx[10] as u64) << 32)
            | ((self.idx[11] as u64) << 48);
        let w3 = (self.idx[12] as u64)
            | ((self.idx[13] as u64) << 16)
            | ((self.idx[14] as u64) << 32)
            | ((self.idx[15] as u64) << 48);
        let meta = self.len as u64;
        (w0, w1, w2, w3, meta)
    }

    #[inline]
    fn unpack(w0: u64, w1: u64, w2: u64, w3: u64, meta: u64, m_ineq: usize) -> Option<Self> {
        let len_u64 = meta;
        if len_u64 == 0 || len_u64 > MAX_LICQ_CIRCUIT_BITS as u64 || m_ineq > MAX_COMPACT_LICQ_M {
            return None;
        }
        let len = len_u64 as usize;
        let idx = [
            (w0 & 0xFFFF) as u16,
            ((w0 >> 16) & 0xFFFF) as u16,
            ((w0 >> 32) & 0xFFFF) as u16,
            ((w0 >> 48) & 0xFFFF) as u16,
            (w1 & 0xFFFF) as u16,
            ((w1 >> 16) & 0xFFFF) as u16,
            ((w1 >> 32) & 0xFFFF) as u16,
            ((w1 >> 48) & 0xFFFF) as u16,
            (w2 & 0xFFFF) as u16,
            ((w2 >> 16) & 0xFFFF) as u16,
            ((w2 >> 32) & 0xFFFF) as u16,
            ((w2 >> 48) & 0xFFFF) as u16,
            (w3 & 0xFFFF) as u16,
            ((w3 >> 16) & 0xFFFF) as u16,
            ((w3 >> 32) & 0xFFFF) as u16,
            ((w3 >> 48) & 0xFFFF) as u16,
        ];
        let mut sig = 0u64;
        for t in 0..len {
            let b = idx[t] as usize;
            if b >= m_ineq || b >= MAX_COMPACT_LICQ_M {
                return None;
            }
            if t > 0 && idx[t] <= idx[t - 1] {
                return None;
            }
            sig |= 1u64 << (b & 63);
        }
        for &unused in &idx[len..MAX_LICQ_CIRCUIT_BITS] {
            if unused != u16::MAX {
                return None;
            }
        }
        Some(Self {
            idx,
            len: len as u8,
            sig,
        })
    }
}

/// Low-overhead 64-bucket first-index accelerator for `CompactCircuit` superset queries,
/// eliminating linear scans across up to 256 48-byte circuits by filtering via `idx[0] & 63`
/// buckets and contiguous 8-byte Bloom signatures before touching full `CompactCircuit` structs.
#[derive(Clone, Debug)]
pub(crate) struct CompactCircuitIndex {
    pub(crate) synced_version: u64,
    pub(crate) synced_len: usize,
    pub(crate) nonempty_mask: u64,
    pub(crate) buckets: [(u16, u16); 64],
    pub(crate) sigs: Vec<u64>,
    pub(crate) first_idx: Vec<u16>,
    pub(crate) orig_pos: Vec<u16>,
}

impl Default for CompactCircuitIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactCircuitIndex {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            synced_version: 0,
            synced_len: 0,
            nonempty_mask: 0,
            buckets: [(0, 0); 64],
            sigs: Vec::new(),
            first_idx: Vec::new(),
            orig_pos: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.sigs.capacity() * 8 + (self.first_idx.capacity() + self.orig_pos.capacity()) * 2
    }

    #[inline]
    pub(crate) fn is_synced_with(&self, circuits: &[CompactCircuit], version: u64) -> bool {
        self.synced_version == version && self.synced_len == circuits.len()
    }

    pub(crate) fn rebuild(&mut self, circuits: &[CompactCircuit], version: u64) {
        let n = circuits.len();
        self.synced_version = version;
        self.synced_len = n;
        self.nonempty_mask = 0;
        self.buckets = [(0, 0); 64];
        self.sigs.clear();
        self.first_idx.clear();
        self.orig_pos.clear();
        if n == 0 {
            return;
        }
        let mut counts = [0u16; 64];
        for c in circuits {
            if c.len > 0 {
                let b = (c.idx[0] as usize) & 63;
                counts[b] += 1;
            }
        }
        let mut cur = 0u16;
        for b in 0..64 {
            let cnt = counts[b];
            if cnt > 0 {
                self.nonempty_mask |= 1u64 << b;
                self.buckets[b] = (cur, cur + cnt);
                cur += cnt;
            }
        }
        let total = cur as usize;
        self.sigs.resize(total, 0);
        self.first_idx.resize(total, 0);
        self.orig_pos.resize(total, 0);
        let mut write = [0u16; 64];
        for b in 0..64 {
            write[b] = self.buckets[b].0;
        }
        for (pos, c) in circuits.iter().enumerate() {
            if c.len > 0 {
                let b = (c.idx[0] as usize) & 63;
                let slot = write[b] as usize;
                write[b] += 1;
                self.sigs[slot] = c.sig;
                self.first_idx[slot] = c.idx[0];
                self.orig_pos[slot] = pos as u16;
            }
        }
    }

    #[inline]
    pub(crate) fn find_matching_words(
        &self,
        circuits: &[CompactCircuit],
        cand_fold: u64,
        words: &[u64],
    ) -> Option<CompactCircuit> {
        let mut active_buckets = cand_fold & self.nonempty_mask;
        while active_buckets != 0 {
            let b = active_buckets.trailing_zeros() as usize;
            active_buckets &= active_buckets - 1;
            let (start, end) = self.buckets[b];
            for slot in (start as usize)..(end as usize) {
                let sig = self.sigs[slot];
                if (cand_fold & sig) != sig {
                    continue;
                }
                let fi = self.first_idx[slot] as usize;
                let fw = fi >> 6;
                if fw >= words.len() || ((words[fw] >> (fi & 63)) & 1) == 0 {
                    continue;
                }
                let cc = &circuits[self.orig_pos[slot] as usize];
                if cc.is_subset_of_words(cand_fold, words) {
                    return Some(*cc);
                }
            }
        }
        None
    }

    #[inline]
    pub(crate) fn is_superset_words(
        &self,
        circuits: &[CompactCircuit],
        cand_fold: u64,
        words: &[u64],
    ) -> bool {
        self.find_matching_words(circuits, cand_fold, words)
            .is_some()
    }
}

/// Newly recorded local LICQ circuit entry for targeted lock-free publication.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LicqCircuitEntry {
    Bits64(u64),
    Compact(CompactCircuit),
}

#[repr(align(64))]
struct CachePaddedAtomicUsize(AtomicUsize);

const _: () = assert!(std::mem::size_of::<CachePaddedAtomicUsize>() == 64);
const _: () = assert!(std::mem::align_of::<CachePaddedAtomicUsize>() == 64);

struct AtomicCompactSlot {
    w0: AtomicU64,
    w1: AtomicU64,
    w2: AtomicU64,
    w3: AtomicU64,
    meta: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<AtomicCompactSlot>() == 40);

impl AtomicCompactSlot {
    #[inline]
    fn zero() -> Self {
        Self {
            w0: AtomicU64::new(0),
            w1: AtomicU64::new(0),
            w2: AtomicU64::new(0),
            w3: AtomicU64::new(0),
            meta: AtomicU64::new(0),
        }
    }
}

enum SharedLicqStorage {
    Bits64(Box<[AtomicU64]>),
    Compact(Box<[AtomicCompactSlot]>),
}

/// Lock-free cross-worker cache of minimal LICQ rank-deficient circuits (`1 <= m_ineq <= 65_534`).
pub(crate) struct SharedLicqCircuits {
    m_ineq: usize,
    len: CachePaddedAtomicUsize,
    storage: SharedLicqStorage,
}

impl SharedLicqCircuits {
    pub fn from_seed(m_ineq: usize, seed64: &[u64], seed_compact: &[CompactCircuit]) -> Self {
        if m_ineq <= 64 {
            let masks: Box<[AtomicU64]> = (0..SHARED_LICQ_CAP)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let mut n = 0usize;
            for &m in seed64 {
                let bits = m.count_ones() as usize;
                let in_range = m_ineq == 64 || (m >> m_ineq) == 0;
                if bits > 0 && bits <= MAX_LICQ_CIRCUIT_BITS && in_range && n < SHARED_LICQ_CAP {
                    masks[n].store(m, Ordering::Relaxed);
                    n += 1;
                }
            }
            Self {
                m_ineq,
                len: CachePaddedAtomicUsize(AtomicUsize::new(n)),
                storage: SharedLicqStorage::Bits64(masks),
            }
        } else {
            let slots: Box<[AtomicCompactSlot]> = (0..SHARED_LICQ_CAP)
                .map(|_| AtomicCompactSlot::zero())
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let mut n = 0usize;
            for &cc in seed_compact {
                if cc.is_valid_for(m_ineq) && n < SHARED_LICQ_CAP {
                    let (w0, w1, w2, w3, meta) = cc.pack();
                    slots[n].w0.store(w0, Ordering::Relaxed);
                    slots[n].w1.store(w1, Ordering::Relaxed);
                    slots[n].w2.store(w2, Ordering::Relaxed);
                    slots[n].w3.store(w3, Ordering::Relaxed);
                    slots[n].meta.store(meta, Ordering::Relaxed);
                    n += 1;
                }
            }
            Self {
                m_ineq,
                len: CachePaddedAtomicUsize(AtomicUsize::new(n)),
                storage: SharedLicqStorage::Compact(slots),
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let storage_b = match &self.storage {
            SharedLicqStorage::Bits64(m) => m.len() * std::mem::size_of::<AtomicU64>(),
            SharedLicqStorage::Compact(s) => s.len() * std::mem::size_of::<AtomicCompactSlot>(),
        };
        std::mem::size_of::<Self>() + storage_b
    }

    #[inline]
    pub fn len_hint(&self) -> usize {
        self.len.0.load(Ordering::Acquire).min(SHARED_LICQ_CAP)
    }

    #[inline]
    pub fn sync_into(
        &self,
        synced_len: &mut usize,
        local64: &mut Vec<u64>,
        local_compact: &mut Vec<CompactCircuit>,
    ) -> bool {
        let cur = self.len_hint();
        if *synced_len >= cur {
            return false;
        }
        let mut compact_changed = false;
        match &self.storage {
            SharedLicqStorage::Bits64(masks) => {
                while *synced_len < cur {
                    let mask = masks[*synced_len].load(Ordering::Acquire);
                    if mask == 0 {
                        break;
                    }
                    let _ = insert_circuit_mask64(local64, mask);
                    *synced_len += 1;
                }
            }
            SharedLicqStorage::Compact(slots) => {
                while *synced_len < cur {
                    let meta = slots[*synced_len].meta.load(Ordering::Acquire);
                    if meta == 0 {
                        break;
                    }
                    let w0 = slots[*synced_len].w0.load(Ordering::Relaxed);
                    let w1 = slots[*synced_len].w1.load(Ordering::Relaxed);
                    let w2 = slots[*synced_len].w2.load(Ordering::Relaxed);
                    let w3 = slots[*synced_len].w3.load(Ordering::Relaxed);
                    if let Some(cc) = CompactCircuit::unpack(w0, w1, w2, w3, meta, self.m_ineq) {
                        if insert_circuit_compact(local_compact, cc) {
                            compact_changed = true;
                        }
                    }
                    *synced_len += 1;
                }
            }
        }
        compact_changed
    }

    pub fn publish(&self, entry: LicqCircuitEntry) {
        let cur = self.len_hint();
        if cur >= SHARED_LICQ_CAP {
            return;
        }
        match (&self.storage, entry) {
            (SharedLicqStorage::Bits64(masks), LicqCircuitEntry::Bits64(mask)) => {
                let bits = mask.count_ones() as usize;
                let in_range = self.m_ineq == 64 || (mask >> self.m_ineq) == 0;
                if bits == 0 || bits > MAX_LICQ_CIRCUIT_BITS || !in_range {
                    return;
                }
                for mask_slot in masks.iter().take(cur) {
                    let ex = mask_slot.load(Ordering::Acquire);
                    if ex != 0 && (mask & ex) == ex {
                        return;
                    }
                }
                let slot = self.len.0.fetch_add(1, Ordering::AcqRel);
                if slot < SHARED_LICQ_CAP {
                    masks[slot].store(mask, Ordering::Release);
                }
            }
            (SharedLicqStorage::Compact(slots), LicqCircuitEntry::Compact(cc)) => {
                if !cc.is_valid_for(self.m_ineq) {
                    return;
                }
                for slot_ref in slots.iter().take(cur) {
                    let meta = slot_ref.meta.load(Ordering::Acquire);
                    if meta == 0 {
                        continue;
                    }
                    let w0 = slot_ref.w0.load(Ordering::Relaxed);
                    let w1 = slot_ref.w1.load(Ordering::Relaxed);
                    let w2 = slot_ref.w2.load(Ordering::Relaxed);
                    let w3 = slot_ref.w3.load(Ordering::Relaxed);
                    if let Some(ex) = CompactCircuit::unpack(w0, w1, w2, w3, meta, self.m_ineq) {
                        if ex.is_subset_of(&cc) {
                            return;
                        }
                    }
                }
                let slot = self.len.0.fetch_add(1, Ordering::AcqRel);
                if slot < SHARED_LICQ_CAP {
                    let (w0, w1, w2, w3, meta) = cc.pack();
                    slots[slot].w0.store(w0, Ordering::Relaxed);
                    slots[slot].w1.store(w1, Ordering::Relaxed);
                    slots[slot].w2.store(w2, Ordering::Relaxed);
                    slots[slot].w3.store(w3, Ordering::Relaxed);
                    slots[slot].meta.store(meta, Ordering::Release);
                }
            }
            _ => {}
        }
    }
}

/// Reusable scratch buffers for Tier-1 two-pass Modified Gram-Schmidt QR.
#[derive(Clone, Debug, Default)]
pub(crate) struct MgsQrScratch {
    pub q: Vec<f64>,
    pub r: Vec<f64>,
    pub rinv: Vec<f64>,
    pub row_rinv_l2: Vec<f64>,
    pub row_dual_base: Vec<f64>,
    pub z_box: Vec<f64>,
    pub z: Vec<f64>,
    pub dz: Vec<f64>,
    pub rp: Vec<f64>,
    pub rs: Vec<f64>,
    pub dlam: Vec<f64>,
    pub rhs_d: Vec<f64>,
    pub u_col: Vec<f64>,
    pub lam_col: Vec<f64>,
    /// Reusable scratch slab for `compute_mgs_comp_bounds_with_whiten` when `k > 64` or `n_red > 64`
    /// (zero-capacity for small `k, n_red <= 64`).
    pub comp_buf: Vec<f64>,
}

impl MgsQrScratch {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        (self.q.capacity()
            + self.r.capacity()
            + self.rinv.capacity()
            + self.row_rinv_l2.capacity()
            + self.row_dual_base.capacity()
            + self.z_box.capacity()
            + self.z.capacity()
            + self.dz.capacity()
            + self.rp.capacity()
            + self.rs.capacity()
            + self.dlam.capacity()
            + self.rhs_d.capacity()
            + self.u_col.capacity()
            + self.lam_col.capacity()
            + self.comp_buf.capacity())
            * std::mem::size_of::<f64>()
    }
}

/// Outcome of Tier-1 whitened two-pass MGS QR evaluation.
#[derive(Copy, Clone, Debug)]
pub(crate) enum MgsQrOutcome {
    Solved {
        amp_qr: f64,
        amp_qr_dual: f64,
        inv_r_fro2: f64,
        r_min: f64,
        r_max: f64,
        u_f_fro: f64,
        u_post_mag: f64,
    },
    StructuralLicq(Option<LicqCircuitEntry>),
    Escalate,
}

/// Fast `< 15 ns` lookup returning the first certified minimal rank-deficient circuit contained
/// in `key`, or `None` if no cached circuit matches.
#[inline]
pub(crate) fn find_matching_licq_circuit(
    circuits64: &[u64],
    circuits_compact: &[CompactCircuit],
    key: &ActiveSetKey,
) -> Option<CompactCircuit> {
    match key {
        &ActiveSetKey::U64(cand_bits) => {
            for &c in circuits64 {
                if (cand_bits & c) == c {
                    if let Some(cc) = CompactCircuit::from_mask64(c) {
                        return Some(cc);
                    }
                }
            }
            None
        }
        ActiveSetKey::U128(words) => {
            if circuits_compact.is_empty() {
                return None;
            }
            let cand_fold = words[0] | words[1];
            circuits_compact
                .iter()
                .find(|c| c.is_subset_of_words(cand_fold, words))
                .copied()
        }
        ActiveSetKey::U256(words) => {
            if circuits_compact.is_empty() {
                return None;
            }
            let cand_fold = words[0] | words[1] | words[2] | words[3];
            circuits_compact
                .iter()
                .find(|c| c.is_subset_of_words(cand_fold, words))
                .copied()
        }
        ActiveSetKey::Dyn(words) => {
            if circuits_compact.is_empty() {
                return None;
            }
            let cand_fold = words.iter().fold(0u64, |acc, &w| acc | w);
            circuits_compact
                .iter()
                .find(|c| c.is_subset_of_words(cand_fold, words))
                .copied()
        }
    }
}

/// Fast `< 15 ns` check whether `key` contains any previously certified minimal rank-deficient circuit.
#[inline]
#[allow(clippy::manual_contains)] // Rust 1.99 false positive on bitmask subset `(cand_bits & c) == c`
pub(crate) fn is_licq_circuit_superset(
    circuits64: &[u64],
    circuits_compact: &[CompactCircuit],
    key: &ActiveSetKey,
) -> bool {
    match key {
        &ActiveSetKey::U64(cand_bits) => circuits64.iter().any(|&c| (cand_bits & c) == c),
        ActiveSetKey::U128(words) => {
            if circuits_compact.is_empty() {
                return false;
            }
            let cand_fold = words[0] | words[1];
            circuits_compact
                .iter()
                .any(|c| c.is_subset_of_words(cand_fold, words))
        }
        ActiveSetKey::U256(words) => {
            if circuits_compact.is_empty() {
                return false;
            }
            let cand_fold = words[0] | words[1] | words[2] | words[3];
            circuits_compact
                .iter()
                .any(|c| c.is_subset_of_words(cand_fold, words))
        }
        ActiveSetKey::Dyn(words) => {
            if circuits_compact.is_empty() {
                return false;
            }
            let cand_fold = words.iter().fold(0u64, |acc, &w| acc | w);
            circuits_compact
                .iter()
                .any(|c| c.is_subset_of_words(cand_fold, words))
        }
    }
}

#[inline]
#[allow(clippy::manual_contains)] // Rust 1.99 false positive on bitmask subset `(mask & c) == c`
pub(crate) fn insert_circuit_mask64(circuits64: &mut Vec<u64>, mask: u64) -> bool {
    let bits = mask.count_ones() as usize;
    if bits == 0 || bits > MAX_LICQ_CIRCUIT_BITS {
        return false;
    }
    if circuits64.iter().any(|&c| (mask & c) == c) {
        return false;
    }
    circuits64.retain(|&c| (c & mask) != mask);
    if circuits64.len() < LICQ_CIRCUIT_CAP {
        circuits64.push(mask);
        true
    } else if let Some((evict_pos, &evict_mask)) = circuits64
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c.count_ones())
    {
        if (bits as u32) <= evict_mask.count_ones() {
            circuits64[evict_pos] = mask;
            true
        } else {
            false
        }
    } else {
        false
    }
}

#[inline]
pub(crate) fn insert_circuit_compact(
    circuits_compact: &mut Vec<CompactCircuit>,
    cc: CompactCircuit,
) -> bool {
    let bits = cc.len as usize;
    if bits == 0 || bits > MAX_LICQ_CIRCUIT_BITS {
        return false;
    }
    if circuits_compact.iter().any(|c| c.is_subset_of(&cc)) {
        return false;
    }
    circuits_compact.retain(|c| !cc.is_subset_of(c));
    if circuits_compact.len() < LICQ_CIRCUIT_CAP {
        circuits_compact.push(cc);
        true
    } else if let Some((evict_pos, evict_len)) = circuits_compact
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c.len))
        .max_by_key(|&(_, l)| l)
    {
        if cc.len <= evict_len {
            circuits_compact[evict_pos] = cc;
            true
        } else {
            false
        }
    } else {
        false
    }
}

/// Record a certified minimal dependent inequality subset (`1..=MAX_LICQ_CIRCUIT_BITS`) into the cache.
/// Returns `Some(entry)` iff `entry` was newly stored into the local cache.
pub(crate) fn record_licq_circuit_indices(
    circuits64: &mut Vec<u64>,
    circuits_compact: &mut Vec<CompactCircuit>,
    m_ineq: usize,
    indices: &[usize],
) -> Option<LicqCircuitEntry> {
    if m_ineq == 0 || indices.is_empty() || indices.len() > MAX_LICQ_CIRCUIT_BITS {
        return None;
    }
    if m_ineq <= 64 {
        let mut mask = 0u64;
        for &idx in indices {
            if idx >= m_ineq {
                return None;
            }
            mask |= 1u64 << idx;
        }
        insert_circuit_mask64(circuits64, mask).then_some(LicqCircuitEntry::Bits64(mask))
    } else {
        let cc = CompactCircuit::from_indices(m_ineq, indices)?;
        insert_circuit_compact(circuits_compact, cc).then_some(LicqCircuitEntry::Compact(cc))
    }
}

/// Pre-seed `licq_circuits` with exact zero-norm rows and exact dyadic collinear pairs from `prob`.
pub(crate) fn seed_collinear_licq_circuits(
    prob: &NormalizedProblem<'_>,
    a_ineq_norms: &[f64],
    circuits64: &mut Vec<u64>,
    circuits_compact: &mut Vec<CompactCircuit>,
) {
    if prob.n_red == 0 || prob.m_ineq == 0 {
        return;
    }
    for (i, &nrm) in a_ineq_norms.iter().enumerate() {
        if nrm == 0.0 {
            let _ = record_licq_circuit_indices(circuits64, circuits_compact, prob.m_ineq, &[i]);
        }
    }
    if prob.collinear_cliques.len() == prob.m_ineq {
        for i in 0..prob.m_ineq {
            for &(j, _) in &prob.collinear_cliques[i] {
                if i < j {
                    let _ = record_licq_circuit_indices(
                        circuits64,
                        circuits_compact,
                        prob.m_ineq,
                        &[i, j],
                    );
                }
            }
        }
    }
}

/// Solve small `s x s` (`1 <= s <= MAX_LICQ_SUPP = 15`) SPD Gram system `G v = rhs` on stack `[f64; 225]`.
#[cold]
#[inline(never)]
pub(crate) fn solve_small_gram(
    g: &[f64; MAX_LICQ_SUPP * MAX_LICQ_SUPP],
    rhs: &[f64; MAX_LICQ_SUPP],
    s: usize,
    out_v: &mut [f64; MAX_LICQ_SUPP],
) -> bool {
    let mut l = [0.0f64; MAX_LICQ_SUPP * MAX_LICQ_SUPP];
    for i in 0..s {
        for j in 0..=i {
            let mut sum = g[i * s + j];
            for c in 0..j {
                sum = fmadd(-l[i * s + c], l[j * s + c], sum);
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return false;
                }
                l[i * s + i] = sum.sqrt();
            } else {
                l[i * s + j] = sum / l[j * s + j];
            }
        }
    }
    let mut y = [0.0f64; MAX_LICQ_SUPP];
    for i in 0..s {
        let mut sum = rhs[i];
        for c in 0..i {
            sum = fmadd(-l[i * s + c], y[c], sum);
        }
        y[i] = sum / l[i * s + i];
    }
    for i in (0..s).rev() {
        let mut sum = y[i];
        for c in (i + 1)..s {
            sum = fmadd(-l[c * s + i], out_v[c], sum);
        }
        let val = sum / l[i * s + i];
        if !val.is_finite() {
            return false;
        }
        out_v[i] = val;
    }
    true
}

/// Verify on unit-normalized unwhitened rows `prob.a_ineq` that `dep_ineq` is linearly dependent
/// on `supp_ineq` (`1 <= supp_ineq.len() <= 15`) within strict Higham-padded `1e-13` singular-value
/// ratio, and record the resulting `2..=16`-bit circuit into `(circuits64, circuits_compact)`.
///
/// Returns `(verified_dependent, newly_recorded_entry)`.
#[cold]
#[inline(never)]
pub(crate) fn verify_and_record_unwhitened_circuit(
    prob: &NormalizedProblem<'_>,
    a_ineq_norms: &[f64],
    dep_ineq: usize,
    supp_ineq: &[usize],
    fallback_v: Option<&[f64]>,
    circuits64: &mut Vec<u64>,
    circuits_compact: &mut Vec<CompactCircuit>,
) -> (bool, Option<LicqCircuitEntry>) {
    let n_red = prob.n_red;
    if dep_ineq >= prob.m_ineq || n_red == 0 {
        return (false, None);
    }
    let dep_nrm = a_ineq_norms[dep_ineq];
    if dep_nrm == 0.0 {
        let recorded =
            record_licq_circuit_indices(circuits64, circuits_compact, prob.m_ineq, &[dep_ineq]);
        return (true, recorded);
    }
    if !dep_nrm.is_finite() || dep_nrm < 0.0 {
        return (false, None);
    }

    let s = supp_ineq.len();
    if s == 0 || s > MAX_LICQ_SUPP || s + 1 > MAX_LICQ_CIRCUIT_BITS {
        return (false, None);
    }
    let mut inv_supp = [0.0f64; MAX_LICQ_SUPP];
    for p in 0..s {
        let idx = supp_ineq[p];
        if idx >= prob.m_ineq || idx == dep_ineq || supp_ineq[..p].contains(&idx) {
            return (false, None);
        }
        let nrm = a_ineq_norms[idx];
        if !nrm.is_finite() || nrm <= 0.0 {
            return (false, None);
        }
        inv_supp[p] = 1.0 / nrm;
    }
    let inv_dep = 1.0 / dep_nrm;
    let dep_row = &prob.a_ineq[dep_ineq * n_red..(dep_ineq + 1) * n_red];

    let mut gram = [0.0f64; MAX_LICQ_SUPP * MAX_LICQ_SUPP];
    let mut rhs = [0.0f64; MAX_LICQ_SUPP];
    for p1 in 0..s {
        let r1 = &prob.a_ineq[supp_ineq[p1] * n_red..(supp_ineq[p1] + 1) * n_red];
        let s1 = inv_supp[p1];
        gram[p1 * s + p1] = 1.0;
        for p2 in 0..p1 {
            let r2 = &prob.a_ineq[supp_ineq[p2] * n_red..(supp_ineq[p2] + 1) * n_red];
            let s2 = inv_supp[p2];
            let mut dot = 0.0f64;
            for d in 0..n_red {
                dot = fmadd(r1[d] * s1, r2[d] * s2, dot);
            }
            gram[p1 * s + p2] = dot;
            gram[p2 * s + p1] = dot;
        }
        let mut dot_dep = 0.0f64;
        for d in 0..n_red {
            dot_dep = fmadd(r1[d] * s1, dep_row[d] * inv_dep, dot_dep);
        }
        rhs[p1] = dot_dep;
    }

    let mut v = [0.0f64; MAX_LICQ_SUPP];
    if !solve_small_gram(&gram, &rhs, s, &mut v) {
        if let Some(fv) = fallback_v {
            if fv.len() == s {
                v[..s].copy_from_slice(fv);
            } else {
                return (false, None);
            }
        } else {
            return (false, None);
        }
    }

    let mut rem_nrm2 = 0.0f64;
    for d in 0..n_red {
        let mut rem = dep_row[d] * inv_dep;
        for p in 0..s {
            let rp = prob.a_ineq[supp_ineq[p] * n_red + d] * inv_supp[p];
            rem = fmadd(-v[p], rp, rem);
        }
        rem_nrm2 = fmadd(rem, rem, rem_nrm2);
    }
    let rem_nrm = rem_nrm2.sqrt();
    let mut v_l1 = 0.0f64;
    let mut v_nrm2 = 0.0f64;
    for &vp in &v[..s] {
        if !vp.is_finite() {
            return (false, None);
        }
        v_l1 += vp.abs();
        v_nrm2 = fmadd(vp, vp, v_nrm2);
    }

    if !v_nrm2.is_finite() || !v_l1.is_finite() {
        return (false, None);
    }

    // Rigorous Courant-Fischer bound with explicit Higham rounding compensation:
    // sigma_min(M_A) / sigma_max(M_A) <= (rem_nrm + round_pad) / sqrt(1 + ||v||_2^2).
    let round_pad = ((s + 4) as f64) * f64::EPSILON * (1.0 + v_l1) * (n_red as f64).sqrt();
    let rem_safe = rem_nrm + round_pad;
    if rem_safe.is_finite()
        && v_nrm2.is_finite()
        && rem_safe < 1e-13 * (1.0 + v_nrm2).sqrt()
        && rem_safe <= 1e-12 * (1.0 + v_l1)
    {
        let mut circ = [0usize; MAX_LICQ_CIRCUIT_BITS];
        circ[..s].copy_from_slice(supp_ineq);
        circ[s] = dep_ineq;
        let recorded =
            record_licq_circuit_indices(circuits64, circuits_compact, prob.m_ineq, &circ[..s + 1]);
        return (true, recorded);
    }
    (false, None)
}

/// Factor $M = A_{u,\text{unit},A}^T = Q R$ via two-pass Modified Gram-Schmidt and compute decoupled
/// primal ($[g_u, f_u] = -Q^T Z$) and dual ($[\tilde{g}_\lambda, \tilde{f}_\lambda] = R^{-1} Z$) laws
/// with one residual refinement step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
    prob: &NormalizedProblem<'_>,
    whiten_err: Option<&crate::kkt::WhitenErrorPrecomp>,
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    a_ineq_norms: &[f64],
    active_ineq: &[usize],
    mgs: &mut MgsQrScratch,
    licq64: &mut Vec<u64>,
    licq_compact: &mut Vec<CompactCircuit>,
    out_f_lt: &mut Vec<f64>,
    out_g_lt: &mut Vec<f64>,
    out_f_u: &mut Vec<f64>,
    out_g_u: &mut Vec<f64>,
) -> MgsQrOutcome {
    let k = active_ineq.len();
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    if k == 0
        || k > n_red
        || prob.l_h.is_none()
        || prob.cond_l_h > 1e4
        || a_u_unit.len() != prob.m_ineq * n_red
    {
        return MgsQrOutcome::Escalate;
    }
    for &idx in active_ineq {
        if a_ineq_norms[idx] == 0.0 {
            let recorded = record_licq_circuit_indices(licq64, licq_compact, prob.m_ineq, &[idx]);
            return MgsQrOutcome::StructuralLicq(recorded);
        }
        if a_u_norms[idx] <= 0.0 || !a_u_norms[idx].is_finite() {
            return MgsQrOutcome::Escalate;
        }
    }

    mgs.q.resize(k * n_red, 0.0);
    mgs.r.resize(k * k, 0.0);
    mgs.r.fill(0.0);

    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0f64;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = CpuTier::active() >= CpuTier::Avx2Fma;
    for j in 0..k {
        let idx_j = active_ineq[j];
        mgs.q[j * n_red..(j + 1) * n_red]
            .copy_from_slice(&a_u_unit[idx_j * n_red..(idx_j + 1) * n_red]);

        for _pass in 0..2 {
            for i in 0..j {
                let qi_base = i * n_red;
                let qj_base = j * n_red;
                let dot = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2 && n_red >= 4 {
                            // SAFETY: `i < j < k` so `qi` and `qj` are disjoint `n_red`-element slices,
                            // and `use_avx2` verified AVX2+FMA support at runtime.
                            unsafe {
                                let ptr = mgs.q.as_mut_ptr();
                                mgs_ortho_pair_avx2(ptr.add(qi_base), ptr.add(qj_base), n_red)
                            }
                        } else {
                            let mut d_acc = 0.0f64;
                            for d in 0..n_red {
                                d_acc = fmadd(mgs.q[qi_base + d], mgs.q[qj_base + d], d_acc);
                            }
                            for d in 0..n_red {
                                mgs.q[qj_base + d] =
                                    fmadd(-d_acc, mgs.q[qi_base + d], mgs.q[qj_base + d]);
                            }
                            d_acc
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let mut d_acc = 0.0f64;
                        for d in 0..n_red {
                            d_acc = fmadd(mgs.q[qi_base + d], mgs.q[qj_base + d], d_acc);
                        }
                        for d in 0..n_red {
                            mgs.q[qj_base + d] =
                                fmadd(-d_acc, mgs.q[qi_base + d], mgs.q[qj_base + d]);
                        }
                        d_acc
                    }
                };
                mgs.r[i * k + j] += dot;
            }
        }

        let qj_slice = &mut mgs.q[j * n_red..(j + 1) * n_red];
        let mut nrm2 = 0.0f64;
        for &v in qj_slice.iter() {
            nrm2 = fmadd(v, v, nrm2);
        }
        let r_jj = nrm2.sqrt();
        if !r_jj.is_finite() {
            return MgsQrOutcome::Escalate;
        }
        if r_jj <= 1e-13 {
            if j == 0 {
                return MgsQrOutcome::Escalate;
            }
            mgs.z.resize(j, 0.0);
            for i in (0..j).rev() {
                let mut s = mgs.r[i * k + j];
                for c in (i + 1)..j {
                    s = fmadd(-mgs.r[i * k + c], mgs.z[c], s);
                }
                let diag = mgs.r[i * k + i];
                if !diag.is_finite() || diag.abs() <= 1e-15 {
                    return MgsQrOutcome::Escalate;
                }
                mgs.z[i] = s / diag;
            }

            let mut supp_idx = [0usize; MAX_LICQ_SUPP];
            let mut supp_len = 0usize;
            let mut over_cap = false;
            for i in 0..j {
                if mgs.z[i].abs() > 1e-11 {
                    if supp_len < MAX_LICQ_SUPP {
                        supp_idx[supp_len] = active_ineq[i];
                        supp_len += 1;
                    } else {
                        over_cap = true;
                    }
                }
            }
            if !over_cap && supp_len > 0 {
                let (verified, recorded) = verify_and_record_unwhitened_circuit(
                    prob,
                    a_ineq_norms,
                    idx_j,
                    &supp_idx[..supp_len],
                    None,
                    licq64,
                    licq_compact,
                );
                if verified {
                    return MgsQrOutcome::StructuralLicq(recorded);
                }
            }

            // Larger-support rank deficiency check in unwhitened unit-row coordinates (`cond_l_h <= 1e3`).
            if prob.cond_l_h <= 1e3 && a_ineq_norms[idx_j] > 0.0 {
                let scale_dep = a_u_norms[idx_j] / a_ineq_norms[idx_j];
                let mut v_nrm2 = 0.0f64;
                for i in 0..j {
                    let act_i = active_ineq[i];
                    let v_unw = mgs.z[i] * scale_dep * (a_ineq_norms[act_i] / a_u_norms[act_i]);
                    mgs.z[i] = v_unw;
                    v_nrm2 = fmadd(v_unw, v_unw, v_nrm2);
                }
                let inv_dep = 1.0 / a_ineq_norms[idx_j];
                let mut rem_nrm2 = 0.0f64;
                for d in 0..n_red {
                    let mut rem = prob.a_ineq[idx_j * n_red + d] * inv_dep;
                    for i in 0..j {
                        if mgs.z[i].abs() > 1e-12 {
                            let act_i = active_ineq[i];
                            let a_id = prob.a_ineq[act_i * n_red + d] / a_ineq_norms[act_i];
                            rem = fmadd(-mgs.z[i], a_id, rem);
                        }
                    }
                    rem_nrm2 = fmadd(rem, rem, rem_nrm2);
                }
                if rem_nrm2.is_finite() && rem_nrm2.sqrt() < 1e-13 * (1.0 + v_nrm2).sqrt() {
                    return MgsQrOutcome::StructuralLicq(None);
                }
            }
            return MgsQrOutcome::Escalate;
        }

        mgs.r[j * k + j] = r_jj;
        r_min = r_min.min(r_jj);
        r_max = r_max.max(r_jj);
        let inv_rjj = 1.0 / r_jj;
        for v in qj_slice.iter_mut() {
            *v *= inv_rjj;
        }
    }

    let h_diag = crate::kkt::is_h_red_diag(prob);
    let use_measured_whiten = !h_diag && whiten_err.is_some_and(|w| w.valid);
    let cond_lh = if h_diag { 1.0 } else { prob.cond_l_h.max(1.0) };
    let whiten_cond = if use_measured_whiten {
        whiten_err.unwrap().whiten_cond_eff
    } else {
        cond_lh
    };
    let r_min_tol = 1e-8 * whiten_cond;
    if r_min < r_min_tol * r_max.max(1.0) {
        return MgsQrOutcome::Escalate;
    }

    // Back-solve upper-triangular R^{-1} (`k x k`) to measure ||R^{-1}||_F and per-row ||R^{-1}_{r,:}||_2 cleanly.
    mgs.rinv.resize(k * k, 0.0);
    mgs.rinv.fill(0.0);
    let mut inv_r_fro2 = 0.0f64;
    for j in 0..k {
        let d_jj = 1.0 / mgs.r[j * k + j];
        mgs.rinv[j * k + j] = d_jj;
        inv_r_fro2 = fmadd(d_jj, d_jj, inv_r_fro2);
        for i in (0..j).rev() {
            let mut s = 0.0f64;
            for c in (i + 1)..=j {
                s = fmadd(-mgs.r[i * k + c], mgs.rinv[c * k + j], s);
            }
            let val = s / mgs.r[i * k + i];
            mgs.rinv[i * k + j] = val;
            inv_r_fro2 = fmadd(val, val, inv_r_fro2);
        }
    }
    if !inv_r_fro2.is_finite() {
        return MgsQrOutcome::Escalate;
    }
    mgs.row_rinv_l2.resize(k, 0.0);
    for r_idx in 0..k {
        let mut r2 = 0.0f64;
        for c in r_idx..k {
            let v = mgs.rinv[r_idx * k + c];
            r2 = fmadd(v, v, r2);
        }
        mgs.row_rinv_l2[r_idx] = r2.sqrt();
    }

    let dim_fac = 16.0_f64.max((n_red + p_eff) as f64);
    let k_f = k as f64;
    let k_sqrt = k_f.sqrt();
    let fro2 = inv_r_fro2.max(0.0);
    let fro = fro2.sqrt();
    let (amp_qr, amp_qr_dual, comp_eligible, row_dual_scale) = if use_measured_whiten {
        let w = whiten_err.unwrap();
        let c_w = w.c_w_eff;
        let base_eps = dim_fac * f64::EPSILON;
        let a_qr = c_w * (1.0 + k_sqrt * fro);
        let dual_fro2_fac = k_f * w.eps_whiten_gram + w.eps_rhs + k_sqrt * base_eps;
        let a_dual = (c_w * (1.0 + k_sqrt * fro) + dual_fro2_fac * fro2).max(a_qr);
        let c_elig = whiten_cond * fro <= 1e8
            && c_w <= 1e-8
            && ((k_sqrt * w.eps_whiten_gram + base_eps) * fro2 <= 0.05);
        (a_qr, a_dual, c_elig, 2.0 * (base_eps + w.eps_whiten_gram))
    } else {
        let chol_metric = cond_lh * cond_lh * (1.0 + k_sqrt * fro);
        let a_qr = dim_fac * f64::EPSILON * chol_metric;
        let a_dual = dim_fac * f64::EPSILON * (chol_metric + cond_lh * k_sqrt * fro2);
        let c_elig = cond_lh * fro <= 1e8
            && (cond_lh * cond_lh) * dim_fac * f64::EPSILON <= 1e-8
            && (h_diag || (cond_lh * cond_lh) * dim_fac * f64::EPSILON * fro2 <= 0.05);
        (a_qr, a_dual, c_elig, 2.0 * dim_fac * f64::EPSILON * cond_lh)
    };
    if !amp_qr.is_finite()
        || amp_qr > 0.05
        || !amp_qr_dual.is_finite()
        || (!comp_eligible && amp_qr_dual > 0.05)
    {
        return MgsQrOutcome::Escalate;
    }

    let m_cols = 1 + p_eff;
    let do_refine = r_min <= 1e-2 * r_max || inv_r_fro2 >= 1e3;
    mgs.rhs_d.resize(k * m_cols, 0.0);
    for (r_idx, &ineq_i) in active_ineq.iter().enumerate() {
        let w_row = &mut mgs.rhs_d[r_idx * m_cols..(r_idx + 1) * m_cols];
        w_row[0] = w_const_unit[ineq_i];
        w_row[1..].copy_from_slice(&w_th_unit[ineq_i * p_eff..(ineq_i + 1) * p_eff]);
    }
    mgs.z.resize(k * m_cols, 0.0);
    mgs.u_col.resize(n_red * m_cols, 0.0);
    mgs.lam_col.resize(k * m_cols, 0.0);
    if do_refine {
        mgs.dz.resize(k * m_cols, 0.0);
        mgs.rp.resize(k * m_cols, 0.0);
        mgs.rs.resize(n_red * m_cols, 0.0);
        mgs.dlam.resize(k * m_cols, 0.0);
    }

    solve_mgs_batch_scalar(
        a_u_unit,
        active_ineq,
        &mgs.q,
        &mgs.r,
        &mgs.rinv,
        &mgs.rhs_d,
        k,
        n_red,
        m_cols,
        do_refine,
        &mut mgs.z,
        &mut mgs.u_col,
        &mut mgs.lam_col,
        &mut mgs.rp,
        &mut mgs.dz,
        &mut mgs.rs,
        &mut mgs.dlam,
    );

    mgs.z_box.resize(k, 0.0);
    for i in 0..k {
        let mut s = 0.0f64;
        let z_row = &mgs.z[i * m_cols..(i + 1) * m_cols];
        for &v in z_row {
            s += v.abs();
        }
        mgs.z_box[i] = s;
    }

    out_g_u.resize(n_red, 0.0);
    out_f_u.resize(n_red * p_eff, 0.0);
    let mut f_u_fro2 = 0.0f64;
    let mut g_u_nrm2 = 0.0f64;
    for d in 0..n_red {
        let row = &mgs.u_col[d * m_cols..(d + 1) * m_cols];
        let g = row[0];
        if !g.is_finite() {
            return MgsQrOutcome::Escalate;
        }
        out_g_u[d] = g;
        g_u_nrm2 = fmadd(g, g, g_u_nrm2);
        let dst = &mut out_f_u[d * p_eff..(d + 1) * p_eff];
        for t in 0..p_eff {
            let v = row[1 + t];
            if !v.is_finite() {
                return MgsQrOutcome::Escalate;
            }
            dst[t] = v;
            f_u_fro2 = fmadd(v, v, f_u_fro2);
        }
    }

    out_g_lt.resize(k, 0.0);
    out_f_lt.resize(k * p_eff, 0.0);
    let mut f_l_fro2 = 0.0f64;
    let mut g_l_nrm2 = 0.0f64;
    for r_idx in 0..k {
        let row = &mgs.lam_col[r_idx * m_cols..(r_idx + 1) * m_cols];
        let g = row[0];
        if !g.is_finite() {
            return MgsQrOutcome::Escalate;
        }
        out_g_lt[r_idx] = g;
        g_l_nrm2 = fmadd(g, g, g_l_nrm2);
        let dst = &mut out_f_lt[r_idx * p_eff..(r_idx + 1) * p_eff];
        for t in 0..p_eff {
            let v = row[1 + t];
            if !v.is_finite() {
                return MgsQrOutcome::Escalate;
            }
            dst[t] = v;
            f_l_fro2 = fmadd(v, v, f_l_fro2);
        }
    }
    let p_sqrt = (p_eff.max(1) as f64).sqrt();
    let u_ball_l2 = g_u_nrm2.sqrt() + p_sqrt * f_u_fro2.sqrt();
    let lam_ball_l2 = g_l_nrm2.sqrt() + p_sqrt * f_l_fro2.sqrt();
    mgs.row_dual_base.resize(k, 0.0);
    for r_idx in 0..k {
        let ri = mgs.row_rinv_l2[r_idx];
        // Per-row Higham perturbation bound on `e_r^T delta(tilde_lam)` from:
        // `+ R^{-1} R^{-T} Delta M^T u^* - R^{-1} Q^T Delta M tilde_lam^*` and triangular solve rounding.
        mgs.row_dual_base[r_idx] = row_dual_scale * k_sqrt * ri * (fro * u_ball_l2 + lam_ball_l2);
    }
    MgsQrOutcome::Solved {
        amp_qr,
        amp_qr_dual,
        inv_r_fro2,
        r_min,
        r_max,
        u_f_fro: f_u_fro2.sqrt(),
        u_post_mag: (f_u_fro2 + g_u_nrm2).sqrt(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mgs_ortho_pair_avx2(qi: *const f64, qj: *mut f64, n_red: usize) -> f64 {
    use core::arch::x86_64::*;

    let mut d = 0usize;
    let mut acc = _mm256_setzero_pd();
    while d + 4 <= n_red {
        let vi = _mm256_loadu_pd(qi.add(d));
        let vj = _mm256_loadu_pd(qj.add(d));
        acc = _mm256_fmadd_pd(vi, vj, acc);
        d += 4;
    }
    let hi128 = _mm256_extractf128_pd(acc, 1);
    let sum128 = _mm_add_pd(_mm256_castpd256_pd128(acc), hi128);
    let mut dot = _mm_cvtsd_f64(_mm_add_sd(sum128, _mm_unpackhi_pd(sum128, sum128)));
    while d < n_red {
        dot = fmadd(*qi.add(d), *qj.add(d), dot);
        d += 1;
    }

    let neg_dot = -dot;
    let neg_v = _mm256_set1_pd(neg_dot);
    d = 0;
    while d + 4 <= n_red {
        let vi = _mm256_loadu_pd(qi.add(d));
        let vj = _mm256_loadu_pd(qj.add(d));
        _mm256_storeu_pd(qj.add(d), _mm256_fmadd_pd(neg_v, vi, vj));
        d += 4;
    }
    while d < n_red {
        *qj.add(d) = fmadd(neg_dot, *qi.add(d), *qj.add(d));
        d += 1;
    }
    dot
}

/// Forward substitution `R^T out = -rhs` over `m_cols` RHS columns.
#[inline]
fn mgs_tri_fwd_neg_rt(
    r_mat: &[f64],
    rinv: &[f64],
    rhs: &[f64],
    k: usize,
    m_cols: usize,
    out: &mut [f64],
) {
    for i in 0..k {
        let inv_d = rinv[i * k + i];
        for c in 0..m_cols {
            let mut s = -rhs[i * m_cols + c];
            for m in 0..i {
                s = fmadd(-r_mat[m * k + i], out[m * m_cols + c], s);
            }
            out[i * m_cols + c] = s * inv_d;
        }
    }
}

/// Back-substitution `R out = rhs` over `m_cols` RHS columns.
#[inline]
fn mgs_tri_back_r(
    r_mat: &[f64],
    rinv: &[f64],
    rhs: &[f64],
    k: usize,
    m_cols: usize,
    out: &mut [f64],
) {
    for i in (0..k).rev() {
        let inv_d = rinv[i * k + i];
        for c in 0..m_cols {
            let mut s = rhs[i * m_cols + c];
            for j in (i + 1)..k {
                s = fmadd(-r_mat[i * k + j], out[j * m_cols + c], s);
            }
            out[i * m_cols + c] = s * inv_d;
        }
    }
}

/// Accumulate `out[d, c] += sum_j (-q[j, d]) * rhs[j, c]` for all `d in 0..n_red, c in 0..m_cols`.
#[inline]
fn mgs_sub_qt_mul(
    q: &[f64],
    rhs: &[f64],
    k: usize,
    n_red: usize,
    m_cols: usize,
    zero_first: bool,
    out: &mut [f64],
) {
    for d in 0..n_red {
        let o_row = &mut out[d * m_cols..(d + 1) * m_cols];
        if zero_first {
            o_row.fill(0.0);
        }
        for j in 0..k {
            let neg_qjd = -q[j * n_red + d];
            let r_row = &rhs[j * m_cols..(j + 1) * m_cols];
            for c in 0..m_cols {
                o_row[c] = fmadd(neg_qjd, r_row[c], o_row[c]);
            }
        }
    }
}

/// Add finite columns of `delta` (`k x m_cols`) into `dst` (optionally updating `u_buf -= Q^T delta`).
#[inline]
fn mgs_apply_finite_delta(
    dst: &mut [f64],
    delta: &[f64],
    q_and_u: Option<(&[f64], &mut [f64], usize)>,
    k: usize,
    m_cols: usize,
) {
    if delta.iter().all(|v| v.is_finite()) {
        for idx in 0..(k * m_cols) {
            dst[idx] += delta[idx];
        }
        if let Some((q, u_buf, n_red)) = q_and_u {
            mgs_sub_qt_mul(q, delta, k, n_red, m_cols, false, u_buf);
        }
    } else if let Some((q, u_buf, n_red)) = q_and_u {
        for c in 0..m_cols {
            if (0..k).all(|j| delta[j * m_cols + c].is_finite()) {
                for j in 0..k {
                    let dj = delta[j * m_cols + c];
                    dst[j * m_cols + c] += dj;
                    let neg_dj = -dj;
                    for d in 0..n_red {
                        u_buf[d * m_cols + c] =
                            fmadd(neg_dj, q[j * n_red + d], u_buf[d * m_cols + c]);
                    }
                }
            }
        }
    } else {
        for c in 0..m_cols {
            if (0..k).all(|j| delta[j * m_cols + c].is_finite()) {
                for j in 0..k {
                    dst[j * m_cols + c] += delta[j * m_cols + c];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_mgs_batch_scalar(
    a_u_unit: &[f64],
    active_ineq: &[usize],
    q: &[f64],
    r_mat: &[f64],
    rinv: &[f64],
    w_buf: &[f64],
    k: usize,
    n_red: usize,
    m_cols: usize,
    do_refine: bool,
    z_buf: &mut [f64],
    u_buf: &mut [f64],
    lam_buf: &mut [f64],
    rp_buf: &mut [f64],
    dz_buf: &mut [f64],
    rs_buf: &mut [f64],
    dlam_buf: &mut [f64],
) {
    // 1. Forward substitution R^T Z = -W, then primal law U = -Q^T Z.
    mgs_tri_fwd_neg_rt(r_mat, rinv, w_buf, k, m_cols, z_buf);
    mgs_sub_qt_mul(q, z_buf, k, n_red, m_cols, true, u_buf);

    // 2. Optional one-step active primal residual refinement (`do_refine`).
    if do_refine {
        for (r_idx, &ineq_i) in active_ineq.iter().enumerate() {
            let a_row = &a_u_unit[ineq_i * n_red..(ineq_i + 1) * n_red];
            let rp_row = &mut rp_buf[r_idx * m_cols..(r_idx + 1) * m_cols];
            rp_row.copy_from_slice(&w_buf[r_idx * m_cols..(r_idx + 1) * m_cols]);
            for d in 0..n_red {
                let neg_ad = -a_row[d];
                let u_row = &u_buf[d * m_cols..(d + 1) * m_cols];
                for c in 0..m_cols {
                    rp_row[c] = fmadd(neg_ad, u_row[c], rp_row[c]);
                }
            }
        }
        mgs_tri_fwd_neg_rt(r_mat, rinv, rp_buf, k, m_cols, dz_buf);
        mgs_apply_finite_delta(z_buf, dz_buf, Some((q, u_buf, n_red)), k, m_cols);
    }

    // 3. Back-substitution R Lam = Z.
    mgs_tri_back_r(r_mat, rinv, z_buf, k, m_cols, lam_buf);

    // 4. Optional one-step stationarity refinement (`do_refine`).
    if do_refine {
        for d in 0..n_red {
            let rs_row = &mut rs_buf[d * m_cols..(d + 1) * m_cols];
            let u_row = &u_buf[d * m_cols..(d + 1) * m_cols];
            for c in 0..m_cols {
                rs_row[c] = -u_row[c];
            }
            for (r_idx, &ineq_i) in active_ineq.iter().enumerate() {
                let neg_ard = -a_u_unit[ineq_i * n_red + d];
                let lam_row = &lam_buf[r_idx * m_cols..(r_idx + 1) * m_cols];
                for c in 0..m_cols {
                    rs_row[c] = fmadd(neg_ard, lam_row[c], rs_row[c]);
                }
            }
        }
        for j in 0..k {
            let rp_row = &mut rp_buf[j * m_cols..(j + 1) * m_cols];
            rp_row.fill(0.0);
            for d in 0..n_red {
                let qjd = q[j * n_red + d];
                let rs_row = &rs_buf[d * m_cols..(d + 1) * m_cols];
                for c in 0..m_cols {
                    rp_row[c] = fmadd(qjd, rs_row[c], rp_row[c]);
                }
            }
        }
        mgs_tri_back_r(r_mat, rinv, rp_buf, k, m_cols, dlam_buf);
        mgs_apply_finite_delta(lam_buf, dlam_buf, None, k, m_cols);
    }
}

/// Compute componentwise Higham primal and dual perturbation bounds for a solved Tier-1 MGS QR system.
///
/// Exploits block-diagonal sparsity of `(Q, R, R^{-1})` on diagonal Hessians so large-RHS rows never
/// smear perturbation bounds across decoupled coordinates, while applying rigorous Neumann series
/// convergence bounds (`eta < 0.5`) and dense-whitening coupling floors when `!h_red_is_diag`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_mgs_comp_bounds_with_whiten(
    mgs: &mut MgsQrScratch,
    h_red_is_diag: bool,
    cond_lh: f64,
    whiten_err: Option<&crate::kkt::WhitenErrorPrecomp>,
    a_u_unit: &[f64],
    w_input_scale: &[f64],
    u_shift_mag: f64,
    active_ineq: &[usize],
    f_lt: &[f64],
    g_lt: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    n_red: usize,
    p_eff: usize,
    out_err_lam: &mut Vec<f64>,
    out_err_u_tot: &mut Vec<f64>,
    out_u_box_mag: &mut Vec<f64>,
) -> Option<(f64, f64, f64)> {
    let k = active_ineq.len();
    if k == 0 || mgs.r.len() < k * k || mgs.rinv.len() < k * k || mgs.q.len() < k * n_red {
        return None;
    }
    let mgs_q = &mgs.q;
    let mgs_r = &mgs.r;
    let mgs_rinv = &mgs.rinv;
    let mgs_z_box = &mgs.z_box;

    let dim_fac = 16.0_f64.max((n_red + p_eff) as f64);
    let measured = (!h_red_is_diag)
        .then(|| whiten_err.filter(|w| w.valid))
        .flatten();
    let (c_w, c_mgs) = if let Some(w) = measured {
        (
            w.c_w_eff,
            (dim_fac * f64::EPSILON + 1.2 * w.eps_au_max) * (1.0 + 2.0 * f64::EPSILON),
        )
    } else {
        (
            dim_fac * f64::EPSILON * (cond_lh * cond_lh),
            dim_fac * f64::EPSILON * cond_lh,
        )
    };
    let c_u_dot = ((n_red + p_eff + 8) as f64) * f64::EPSILON;
    let c_self = 8.0 * ((p_eff + 4) as f64) * f64::EPSILON;

    out_u_box_mag.resize(n_red, 0.0);
    let mut u_box_l2_sq = 0.0f64;
    for d in 0..n_red {
        let mut s = g_u[d].abs();
        let row = &f_u[d * p_eff..(d + 1) * p_eff];
        for &v in row {
            s += v.abs();
        }
        out_u_box_mag[d] = s;
        u_box_l2_sq = fmadd(s, s, u_box_l2_sq);
    }
    let u_box_l2 = u_box_l2_sq.sqrt();

    // Stack-only fast path for `k <= 64, n_red <= 64`; zero-alloc reusable `mgs.comp_buf` slab for larger dims.
    let mut stack_k = [0.0f64; 12 * 64];
    let mut stack_n = [0.0f64; 2 * 64];
    let need_k_heap = k > 64;
    let need_n_heap = n_red > 64;
    let slab_need =
        (if need_k_heap { 12 * k } else { 0 }) + (if need_n_heap { 2 * n_red } else { 0 });
    if slab_need > 0 && mgs.comp_buf.len() < slab_need {
        mgs.comp_buf.resize(slab_need, 0.0);
    }
    let (k_slab, n_slab): (&mut [f64], &mut [f64]) = match (need_k_heap, need_n_heap) {
        (false, false) => (&mut stack_k[..12 * k], &mut stack_n[..2 * n_red]),
        (true, false) => (&mut mgs.comp_buf[..12 * k], &mut stack_n[..2 * n_red]),
        (false, true) => (&mut stack_k[..12 * k], &mut mgs.comp_buf[..2 * n_red]),
        (true, true) => {
            let (ks, ns) = mgs.comp_buf.split_at_mut(12 * k);
            (ks, &mut ns[..2 * n_red])
        }
    };
    let (lam_box, rest_k) = k_slab.split_at_mut(k);
    let (qu_abs, rest_k) = rest_k.split_at_mut(k);
    let (e_rt, rest_k) = rest_k.split_at_mut(k);
    let (r_col_l1, rest_k) = rest_k.split_at_mut(k);
    let (err_z0, rest_k) = rest_k.split_at_mut(k);
    let (e_rt2, rest_k) = rest_k.split_at_mut(k);
    let (err_z, rest_k) = rest_k.split_at_mut(k);
    let (r_lam, rest_k) = rest_k.split_at_mut(k);
    let (r_row_l1, rest_k) = rest_k.split_at_mut(k);
    let (res_z, rest_k) = rest_k.split_at_mut(k);
    let (err_l0, res_z2) = rest_k.split_at_mut(k);
    let (abs_at_lam, v_cross) = n_slab.split_at_mut(n_red);

    let mut lam_box_l1 = 0.0f64;
    for q in 0..k {
        let mut s = g_lt[q].abs();
        let row = &f_lt[q * p_eff..(q + 1) * p_eff];
        for &v in row {
            s += v.abs();
        }
        lam_box[q] = s;
        lam_box_l1 += s;
    }

    for j in 0..k {
        let qj = &mgs_q[j * n_red..(j + 1) * n_red];
        let mut s = 0.0f64;
        for d in 0..n_red {
            s = fmadd(qj[d].abs(), out_u_box_mag[d], s);
        }
        qu_abs[j] = s;
    }

    let dense_rt_pad = if h_red_is_diag {
        0.0
    } else if let Some(w) = measured {
        w.eps_au_max * u_box_l2
    } else {
        c_w * u_box_l2
    };
    for s in 0..k {
        let idx_s = active_ineq[s];
        let a_row = &a_u_unit[idx_s * n_red..(idx_s + 1) * n_red];
        let mut au_u = 0.0f64;
        for d in 0..n_red {
            au_u = fmadd(a_row[d].abs(), out_u_box_mag[d], au_u);
        }
        let mut rz = 0.0f64;
        let mut col_l1 = 0.0f64;
        for j in 0..=s {
            let rjs = mgs_r[j * k + s].abs();
            col_l1 += rjs;
            rz = fmadd(rjs, qu_abs[j] + mgs_z_box[j], rz);
        }
        r_col_l1[s] = col_l1;
        let w_scale_s = if let Some(w) = measured {
            w.eps_rhs * w_input_scale[idx_s]
        } else {
            c_w * w_input_scale[idx_s]
        };
        e_rt[s] = w_scale_s + c_mgs * (rz + au_u) + dense_rt_pad;
    }

    let whiten_full_eps = measured.map_or(0.0, |w| (1.0 + w.eta_h) * w.eps_au_max);
    let mut err_z0_inf = 0.0f64;
    let mut err_z0_l1 = 0.0f64;
    let mut m_rt_inf = 0.0f64;
    for i in 0..k {
        let mut ez = 0.0f64;
        let mut eta_i = 0.0f64;
        for s in 0..=i {
            let rinv_si = mgs_rinv[s * k + i].abs();
            ez = fmadd(rinv_si, e_rt[s], ez);
            eta_i = fmadd(
                rinv_si,
                c_mgs * r_col_l1[s] + whiten_full_eps * (k as f64),
                eta_i,
            );
        }
        err_z0[i] = ez;
        err_z0_l1 += ez;
        err_z0_inf = err_z0_inf.max(ez);
        m_rt_inf = m_rt_inf.max(eta_i);
    }
    if !m_rt_inf.is_finite() || m_rt_inf >= 0.5 || !err_z0_inf.is_finite() || !err_z0_l1.is_finite()
    {
        return None;
    }
    let tail_z = (m_rt_inf * m_rt_inf / (1.0 - m_rt_inf)) * err_z0_inf;
    for s in 0..k {
        let mut rz2 = 0.0f64;
        for j in 0..=s {
            rz2 = fmadd(mgs_r[j * k + s].abs(), err_z0[j], rz2);
        }
        e_rt2[s] = c_mgs * rz2 + whiten_full_eps * err_z0_l1;
    }
    for i in 0..k {
        let mut ez2 = 0.0f64;
        for s in 0..=i {
            ez2 = fmadd(mgs_rinv[s * k + i].abs(), e_rt2[s], ez2);
        }
        err_z[i] = err_z0[i] + ez2 + tail_z;
    }

    out_err_u_tot.resize(n_red, 0.0);
    for d in 0..n_red {
        let mut eu = c_u_dot * out_u_box_mag[d];
        for i in 0..k {
            eu = fmadd(
                mgs_q[i * n_red + d].abs(),
                err_z[i] + c_mgs * mgs_z_box[i],
                eu,
            );
        }
        out_err_u_tot[d] = eu;
    }

    // Stationarity and two-pass MGS cross-column residual vectors per coordinate d.
    abs_at_lam.fill(0.0);
    for q in 0..k {
        let a_row = &a_u_unit[active_ineq[q] * n_red..(active_ineq[q] + 1) * n_red];
        let lq = lam_box[q];
        for d in 0..n_red {
            abs_at_lam[d] = fmadd(a_row[d].abs(), lq, abs_at_lam[d]);
        }
    }

    for i in 0..k {
        let mut rl = 0.0f64;
        let mut row_l1 = 0.0f64;
        for q in i..k {
            let riq = mgs_r[i * k + q].abs();
            row_l1 += riq;
            rl = fmadd(riq, lam_box[q], rl);
        }
        r_lam[i] = rl;
        r_row_l1[i] = row_l1;
    }

    // Factor `sum_q (|q_i|^T (|a_q| + sum_{j<=q} |R[j, q]| |q_j|)) * lam_box[q]`
    // as `|q_i|^T v_cross` where `v_cross = abs_at_lam + sum_j |q_j| * r_lam[j]`.
    v_cross.copy_from_slice(abs_at_lam);
    for j in 0..k {
        let rlj = r_lam[j];
        let qj = &mgs_q[j * n_red..(j + 1) * n_red];
        for d in 0..n_red {
            v_cross[d] = fmadd(qj[d].abs(), rlj, v_cross[d]);
        }
    }

    let err_u_l2 = crate::kkt::overflow_safe_l2(out_err_u_tot);
    let dense_stat_pad = if h_red_is_diag {
        0.0
    } else if let Some(w) = measured {
        w.eta_h * (u_box_l2 + err_u_l2 + u_shift_mag)
            + (1.0 + w.eta_h) * w.eps_au_max * (u_box_l2 + err_u_l2 + lam_box_l1)
    } else {
        c_w * (u_box_l2 + lam_box_l1)
    };
    for i in 0..k {
        let qi = &mgs_q[i * n_red..(i + 1) * n_red];
        let mut cross_i = 0.0f64;
        for d in 0..n_red {
            cross_i = fmadd(qi[d].abs(), v_cross[d], cross_i);
        }
        let q_stat = if h_red_is_diag {
            let mut qs = 0.0f64;
            for d in 0..n_red {
                qs = fmadd(qi[d].abs(), abs_at_lam[d], qs);
            }
            4.0 * f64::EPSILON * qs
        } else {
            dense_stat_pad
        };
        res_z[i] = err_z[i] + c_mgs * (qu_abs[i].max(mgs_z_box[i]) + r_lam[i] + cross_i) + q_stat;
    }

    let mut err_l0_inf = 0.0f64;
    let mut err_l0_l1 = 0.0f64;
    let mut m_r_inf = 0.0f64;
    for r in 0..k {
        let mut el = 0.0f64;
        let mut eta_r = 0.0f64;
        for i in r..k {
            let rinv_ri = mgs_rinv[r * k + i].abs();
            el = fmadd(rinv_ri, res_z[i], el);
            eta_r = fmadd(
                rinv_ri,
                c_mgs * r_row_l1[i] + whiten_full_eps * (k as f64),
                eta_r,
            );
        }
        err_l0[r] = el;
        err_l0_l1 += el;
        err_l0_inf = err_l0_inf.max(el);
        m_r_inf = m_r_inf.max(eta_r);
    }
    if !m_r_inf.is_finite() || m_r_inf >= 0.5 || !err_l0_inf.is_finite() || !err_l0_l1.is_finite() {
        return None;
    }
    let tail_l = (m_r_inf * m_r_inf / (1.0 - m_r_inf)) * err_l0_inf;
    for i in 0..k {
        let mut rl2 = 0.0f64;
        for q in i..k {
            rl2 = fmadd(mgs_r[i * k + q].abs(), err_l0[q], rl2);
        }
        res_z2[i] = c_mgs * rl2 + whiten_full_eps * err_l0_l1;
    }
    out_err_lam.resize(k, 0.0);
    for r in 0..k {
        let mut el2 = 0.0f64;
        for i in r..k {
            el2 = fmadd(mgs_rinv[r * k + i].abs(), res_z2[i], el2);
        }
        let val = err_l0[r] + el2 + tail_l;
        if !val.is_finite() {
            return None;
        }
        out_err_lam[r] = val;
    }
    if !out_err_u_tot.iter().all(|v| v.is_finite()) {
        return None;
    }
    let err_lam_l1: f64 = out_err_lam.iter().take(k).sum();
    let dense_u_err = if h_red_is_diag {
        0.0
    } else if let Some(w) = measured {
        (1.0 + w.eta_h)
            * (w.eps_h * (u_box_l2 + err_u_l2 + u_shift_mag)
                + w.eps_au_max * (u_box_l2 + err_u_l2 + lam_box_l1 + err_lam_l1))
    } else {
        c_w * (u_box_l2 + u_shift_mag + lam_box_l1 + err_lam_l1)
    };
    Some((c_w, c_self, dense_u_err))
}
