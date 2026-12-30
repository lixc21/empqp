//! Cache-friendly active-set visited tables: 64-byte cache-line [`Bucket64Table`] for the
//! `m <= 64` hot tier and a single generic append-only [`SwissTable<K>`] across all `m > 64`
//! key-width tiers (`m <= 128`, `m <= 256`, `SmallK16`, `SmallK32`, and `General`), plus
//! dynamically sharded lock-striped [`SharedVisited`].
//!
//! # Architectural Boundary
//! - Append-only (no tombstones): 87.5% load factor (`len * 8 <= cap * 7`), power-of-two capacity
//!   `>= 16`, 32-byte-aligned [`SwissMetaGroup`] co-locating 16 `ctrl` bytes + 16 `states` bytes
//!   in the same 64-byte cache line with aligned-group triangular probing (`step += 1`).
//! - Three-way bit-orthogonal hashing: low bits index groups, middle bits `45..51` form the
//!   7-bit `h2` control tag (`swiss_h2`), and top bits `52..63` route `SharedVisited` shards.
//! - True single-lock `SharedVisited::try_claim_unless_dead_with_hash`: probes once under the shard
//!   mutex, returns `Existing` with zero clones / zero dead-checks on revisits, invokes `is_dead()`
//!   only on absent keys, and writes `Pending` directly into the discovered empty slot when live.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use empqp_core::cpu::CpuTier;
use empqp_core::types::ActiveSetKey;

/// Exact classification state for a candidate active set in the exploration graph.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CellState {
    Unvisited = 0,
    /// Full-dimensional critical region with certified `r_norm >= r_cut` (or keep-biased gray band).
    Region = 1,
    /// Feasible full-dimensional thin sliver (`0 < r_lower && r_upper < r_cut`):
    /// traversed via `f64 minrep` + neighbor gen, skipping law/aux/sink emission.
    Thin = 2,
    /// Zero-volume or sub-epsilon face (`r_lower <= 0 <= r_upper < r_cut`):
    /// NEVER expanded; triggers parent Layer-2 outward ray rescue.
    ZeroOrSubEps = 3,
    /// Certified infeasible (`r_upper < 0`).
    Infeas = 4,
    /// Certified structural LICQ / rank-deficient active set (`A_A` rank < `|A|`).
    Licq = 5,
    /// Concurrent claim in progress by another MT worker; peers spin/yield until finalized.
    Pending = 6,
}

pub(crate) const STATE_MASK: u8 = 0x07;
#[cfg(test)]
pub(crate) const FLAG_STRICT_INFEAS: u8 = 1 << 3;

/// Packed visited entry byte: low 3 bits hold [`CellState`] (`0..=6`), high bits hold flags.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct VisitedEntry(pub(crate) u8);

impl VisitedEntry {
    #[inline(always)]
    pub(crate) const fn state(self) -> CellState {
        CellState::from_raw_byte(self.0)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) const fn from_state(st: CellState) -> Self {
        Self(st as u8)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) const fn is_strict_infeas(self) -> bool {
        (self.0 & FLAG_STRICT_INFEAS) != 0
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) const fn with_strict_infeas(self) -> Self {
        Self(self.0 | FLAG_STRICT_INFEAS)
    }
}

impl CellState {
    #[inline]
    pub const fn is_expandable(self) -> bool {
        matches!(self, Self::Region | Self::Thin)
    }

    #[inline(always)]
    pub(crate) const fn from_raw_byte(b: u8) -> Self {
        match b & STATE_MASK {
            0 => Self::Unvisited,
            1 => Self::Region,
            2 => Self::Thin,
            3 => Self::ZeroOrSubEps,
            4 => Self::Infeas,
            5 => Self::Licq,
            6 => Self::Pending,
            _ => Self::Unvisited,
        }
    }
}

// ===========================================================================
// SplitMix64 Hashing & Bit-Exact Streaming Sparse-Key Hashing
// ===========================================================================

#[inline(always)]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn hash_u128_words(ws: [u64; 2]) -> u64 {
    mix64(ws[0] ^ mix64(ws[1].wrapping_add(1)))
}

#[inline(always)]
fn hash_u256(ws: [u64; 4]) -> u64 {
    let mut h = mix64(ws[0]);
    h = mix64(h ^ ws[1].wrapping_add(0x517C_C1B7_2722_0A95));
    h = mix64(h ^ ws[2].wrapping_add(0x9E37_79B9_7F4A_7C15));
    mix64(h ^ ws[3].wrapping_add(0xD6E8_FEB8_6659_FD93))
}

/// Sparse-aware `O(words)` hash over `Dyn` bitset words that skips zero words so [`hash_packed_k`]
/// can compute the exact same hash in `O(k)` with zero stack buffer allocation.
#[inline(always)]
pub(crate) fn hash_dyn_words(ws: &[u64]) -> u64 {
    let mut h = mix64(0x243F_6A88_85A3_08D3u64 ^ (ws.len() as u64));
    for (idx, &w) in ws.iter().enumerate() {
        if w != 0 {
            h = mix64(h ^ w.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        }
    }
    h
}

/// Fast SplitMix64 hash over `ActiveSetKey` bitset words (zero allocations).
#[inline]
pub fn hash_active_set_key(key: &ActiveSetKey) -> u64 {
    match key {
        ActiveSetKey::U64(w) => mix64(*w),
        ActiveSetKey::U128(ws) => hash_u128_words(*ws),
        ActiveSetKey::U256(ws) => hash_u256(*ws),
        ActiveSetKey::Dyn(ws) => hash_dyn_words(ws),
    }
}

const MAX_PACKED_K_M: usize = 65_534;

/// Pack a `Dyn` active-set key (with exact word count `expected_words`) into strictly ascending
/// `u16` indices padded with `u16::MAX`. Returns `None` if variant/word-count mismatches, `k > N`,
/// or any bit index is `>= u16::MAX`.
/// Pack a raw `Dyn` bitset word slice into strictly ascending `u16` indices padded with `u16::MAX`.
#[inline]
fn pack_words_u16<const N: usize>(ws: &[u64], expected_words: usize) -> Option<[u16; N]> {
    if ws.len() != expected_words {
        return None;
    }
    let mut out = [u16::MAX; N];
    let mut len = 0usize;
    for (wi, &word_raw) in ws.iter().enumerate() {
        let mut w = word_raw;
        while w != 0 {
            let bit = (wi << 6) + (w.trailing_zeros() as usize);
            if bit >= u16::MAX as usize || len == N {
                return None;
            }
            out[len] = bit as u16;
            len += 1;
            w &= w - 1;
        }
    }
    Some(out)
}

#[inline]
fn pack_key_u16<const N: usize>(key: &ActiveSetKey, expected_words: usize) -> Option<[u16; N]> {
    let ActiveSetKey::Dyn(ws) = key else {
        return None;
    };
    pack_words_u16::<N>(ws, expected_words)
}

#[inline]
fn unpack_key_u16<const N: usize>(packed: &[u16; N], m_ineq: usize) -> ActiveSetKey {
    let n_words = m_ineq.div_ceil(64);
    let mut ws = vec![0u64; n_words].into_boxed_slice();
    for &b in packed {
        if b == u16::MAX {
            break;
        }
        let bit = b as usize;
        ws[bit >> 6] |= 1u64 << (bit & 63);
    }
    ActiveSetKey::Dyn(ws)
}

/// Bit-exact `O(k)` streaming equivalent of [`hash_dyn_words`] using only two scalar registers
/// (zero stack buffer allocation).
#[inline]
fn hash_packed_k<const N: usize>(packed: &[u16; N], m_ineq: usize) -> u64 {
    let n_words = m_ineq.div_ceil(64);
    let mut h = mix64(0x243F_6A88_85A3_08D3u64 ^ (n_words as u64));
    let mut p = 0usize;
    while p < N {
        let b = packed[p];
        if b == u16::MAX {
            break;
        }
        let wi = (b as usize) >> 6;
        let mut word = 0u64;
        while p < N {
            let bp = packed[p];
            if bp == u16::MAX || ((bp as usize) >> 6) != wi {
                break;
            }
            word |= 1u64 << ((bp as usize) & 63);
            p += 1;
        }
        h = mix64(h ^ word.wrapping_add((wi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    }
    h
}

// ===========================================================================
// 16-Way Control-Byte Probing (SSE2/NEON SIMD + Bit-Exact Portable SWAR)
// ===========================================================================

const CTRL_EMPTY: u8 = 0x80;
const GROUP_WIDTH: usize = 16;

/// Middle-bit 7-bit SwissTable tag (`bits 45..51`), strictly orthogonal to both low slot index
/// bits (`0..log2(cap)`) and high `SharedVisited` shard routing bits (`52..63`).
#[inline(always)]
pub(crate) const fn swiss_h2(h: u64) -> u8 {
    ((h >> 45) as u8) & 0x7F
}

#[inline(always)]
fn match_byte_swar8(w: u64, needle: u8) -> u8 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const PACK: u64 = 0x0102_0408_1020_4080;
    let x = w ^ LO.wrapping_mul(needle as u64);
    // Setting bit 7 before subtracting `LO` prevents any cross-byte borrow; `& !x & HI` then
    // isolates exact zero bytes with 100% bit-exact parity against `_mm_cmpeq_epi8`.
    let z = !((x | HI).wrapping_sub(LO)) & !x & HI;
    ((z >> 7).wrapping_mul(PACK) >> 56) as u8
}

#[inline(always)]
fn match_empty_swar8(w: u64) -> u8 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const PACK: u64 = 0x0102_0408_1020_4080;
    (((w & HI) >> 7).wrapping_mul(PACK) >> 56) as u8
}

#[inline(always)]
pub(crate) fn match_h2_group16_swar(ctrl: &[u8; 16], h2: u8) -> u16 {
    let lo = u64::from_le_bytes(ctrl[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(ctrl[8..16].try_into().unwrap());
    (match_byte_swar8(lo, h2) as u16) | ((match_byte_swar8(hi, h2) as u16) << 8)
}

#[inline(always)]
pub(crate) fn match_empty_group16_swar(ctrl: &[u8; 16]) -> u16 {
    let lo = u64::from_le_bytes(ctrl[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(ctrl[8..16].try_into().unwrap());
    (match_empty_swar8(lo) as u16) | ((match_empty_swar8(hi) as u16) << 8)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn match_h2_group16_simd(ctrl: &[u8; 16], h2: u8) -> u16 {
    use core::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8};
    // SAFETY: SSE2 is guaranteed baseline on x86_64 and `ctrl` is exactly 16 readable bytes.
    unsafe {
        let g = _mm_loadu_si128(ctrl.as_ptr() as *const _);
        let needle = _mm_set1_epi8(h2 as i8);
        _mm_movemask_epi8(_mm_cmpeq_epi8(g, needle)) as u16
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn match_empty_group16_simd(ctrl: &[u8; 16]) -> u16 {
    use core::arch::x86_64::{_mm_loadu_si128, _mm_movemask_epi8};
    // SAFETY: SSE2 is baseline on x86_64; every occupied ctrl byte has bit 7 == 0 and CTRL_EMPTY == 0x80.
    unsafe {
        let g = _mm_loadu_si128(ctrl.as_ptr() as *const _);
        _mm_movemask_epi8(g) as u16
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn match_h2_group16_simd(ctrl: &[u8; 16], h2: u8) -> u16 {
    use core::arch::aarch64::{
        vaddv_u8, vandq_u8, vceqq_u8, vdupq_n_u8, vget_high_u8, vget_low_u8, vld1q_u8,
    };
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: NEON is guaranteed on aarch64 and `ctrl` is exactly 16 readable bytes.
    unsafe {
        let g = vld1q_u8(ctrl.as_ptr());
        let cmp = vceqq_u8(g, vdupq_n_u8(h2));
        let masked = vandq_u8(cmp, vld1q_u8(WEIGHTS.as_ptr()));
        let lo = vaddv_u8(vget_low_u8(masked)) as u16;
        let hi = vaddv_u8(vget_high_u8(masked)) as u16;
        lo | (hi << 8)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn match_empty_group16_simd(ctrl: &[u8; 16]) -> u16 {
    match_h2_group16_simd(ctrl, CTRL_EMPTY)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
pub(crate) fn match_h2_group16_simd(ctrl: &[u8; 16], h2: u8) -> u16 {
    match_h2_group16_swar(ctrl, h2)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
pub(crate) fn match_empty_group16_simd(ctrl: &[u8; 16]) -> u16 {
    match_empty_group16_swar(ctrl)
}

#[inline(always)]
fn use_simd_probing() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        CpuTier::active() >= CpuTier::Avx2Fma
    }
    #[cfg(target_arch = "aarch64")]
    {
        CpuTier::active() == CpuTier::Neon
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

// ===========================================================================
// Generic Key Trait + 6 Compact Key Representations
// ===========================================================================

trait VisitedKey: Clone {
    type Ctx: Copy;

    fn empty() -> Self;
    fn encode(key: &ActiveSetKey, ctx: Self::Ctx) -> Option<Self>;
    fn decode(&self, ctx: Self::Ctx) -> ActiveSetKey;
    fn eq_key(&self, other: &Self) -> bool;
    fn hash_self(&self, ctx: Self::Ctx) -> u64;

    #[inline(always)]
    fn extra_heap_bytes(&self) -> usize {
        0
    }
}

/// Single 64-byte cache-line bucket exclusively for `m_ineq <= 64` (`Small64` hot tier):
/// packs 7 `u64` keys + 7 raw `VisitedEntry` bytes + 1 occupancy count in 1 cache line so every
/// lookup touches 1 cache line instead of 3 separate `SwissTable` arrays.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug)]
struct Bucket64 {
    keys: [u64; 7],
    states: [u8; 7],
    count: u8,
}

const _: () = assert!(std::mem::size_of::<Bucket64>() == 64);

impl Bucket64 {
    const EMPTY: Self = Self {
        keys: [0; 7],
        states: [0; 7],
        count: 0,
    };

    /// Branchless 7-slot equality mask restricted to occupied lanes `0..self.count`.
    #[inline(always)]
    fn match_mask(&self, w: u64) -> u32 {
        let eq = u32::from(self.keys[0] == w)
            | (u32::from(self.keys[1] == w) << 1)
            | (u32::from(self.keys[2] == w) << 2)
            | (u32::from(self.keys[3] == w) << 3)
            | (u32::from(self.keys[4] == w) << 4)
            | (u32::from(self.keys[5] == w) << 5)
            | (u32::from(self.keys[6] == w) << 6);
        eq & ((1u32 << (self.count as u32)) - 1)
    }
}

#[derive(Clone, Debug)]
struct Bucket64Table {
    buckets: Vec<Bucket64>,
    len: usize,
}

impl Bucket64Table {
    fn with_capacity(min_cap: usize) -> Self {
        let n_buckets = min_cap.max(16).div_ceil(7).next_power_of_two();
        Self {
            buckets: vec![Bucket64::EMPTY; n_buckets],
            len: 0,
        }
    }

    #[inline(always)]
    fn cap(&self) -> usize {
        self.buckets.len() * 7
    }

    #[inline(always)]
    fn would_grow(&self) -> bool {
        (self.len + 1) * 10 > self.cap() * 7
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<Bucket64>()
    }

    #[inline(always)]
    fn prefetch_hash(&self, h: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = (h as usize) & (self.buckets.len() - 1);
            // SAFETY: `_mm_prefetch` is a non-faulting hint available on all x86_64 CPUs.
            unsafe {
                core::arch::x86_64::_mm_prefetch(
                    self.buckets.as_ptr().add(idx) as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = h;
    }

    #[inline(always)]
    fn probe(&self, w: u64, h: u64) -> Result<(usize, usize), (usize, usize)> {
        let mask = self.buckets.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let b = &self.buckets[idx];
            let m = b.match_mask(w);
            if m != 0 {
                return Ok((idx, m.trailing_zeros() as usize));
            }
            let c = b.count as usize;
            if c < 7 {
                return Err((idx, c));
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    fn insert_known_distinct(&mut self, w: u64, h: u64, raw: u8) {
        let mask = self.buckets.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let b = &mut self.buckets[idx];
            let c = b.count as usize;
            if c < 7 {
                b.keys[c] = w;
                b.states[c] = raw;
                b.count = (c + 1) as u8;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_rehash(&mut self) {
        let new_n = (self.buckets.len() * 2).max(4);
        let mut next = Self {
            buckets: vec![Bucket64::EMPTY; new_n],
            len: 0,
        };
        for b in &self.buckets {
            let c = b.count as usize;
            for j in 0..c {
                let w = b.keys[j];
                next.insert_known_distinct(w, mix64(w), b.states[j]);
            }
        }
        *self = next;
    }

    #[inline(always)]
    fn write_new_at(&mut self, idx: usize, c: usize, w: u64, h: u64, raw: u8) {
        if self.would_grow() {
            self.grow_rehash();
            self.insert_known_distinct(w, h, raw);
        } else {
            let b = &mut self.buckets[idx];
            b.keys[c] = w;
            b.states[c] = raw;
            b.count = (c + 1) as u8;
            self.len += 1;
        }
    }

    #[inline(always)]
    fn get_raw(&self, w: u64, h: u64) -> Option<VisitedEntry> {
        self.probe(w, h)
            .ok()
            .map(|(idx, slot)| VisitedEntry(self.buckets[idx].states[slot]))
    }

    #[inline(always)]
    fn insert_raw_if_absent(&mut self, w: u64, h: u64, raw: u8) -> Option<VisitedEntry> {
        match self.probe(w, h) {
            Ok((idx, slot)) => Some(VisitedEntry(self.buckets[idx].states[slot])),
            Err((idx, c)) => {
                self.write_new_at(idx, c, w, h, raw);
                None
            }
        }
    }

    #[inline(always)]
    fn claim_raw_unless_dead<F: FnOnce() -> bool>(
        &mut self,
        w: u64,
        h: u64,
        is_dead: F,
    ) -> crate::graph::ClaimOutcome {
        match self.probe(w, h) {
            Ok((idx, slot)) => {
                crate::graph::ClaimOutcome::Existing(VisitedEntry(self.buckets[idx].states[slot]))
            }
            Err((idx, c)) => {
                if is_dead() {
                    return crate::graph::ClaimOutcome::PrunedLicq;
                }
                self.write_new_at(idx, c, w, h, CellState::Pending as u8);
                crate::graph::ClaimOutcome::Claimed
            }
        }
    }

    #[inline(always)]
    fn upsert_raw(
        &mut self,
        w: u64,
        h: u64,
        raw: u8,
        preserve_flags: bool,
    ) -> Option<VisitedEntry> {
        match self.probe(w, h) {
            Ok((idx, slot)) => {
                let prev = VisitedEntry(self.buckets[idx].states[slot]);
                let next_raw = if preserve_flags {
                    (prev.0 & !STATE_MASK) | (raw & STATE_MASK)
                } else {
                    raw
                };
                self.buckets[idx].states[slot] = next_raw;
                Some(prev)
            }
            Err((idx, c)) => {
                self.write_new_at(idx, c, w, h, raw);
                None
            }
        }
    }

    fn drain_raw_into(&mut self, out: &mut Vec<(ActiveSetKey, u8)>) {
        out.reserve(self.len);
        for b in &self.buckets {
            let c = b.count as usize;
            for j in 0..c {
                out.push((ActiveSetKey::U64(b.keys[j]), b.states[j]));
            }
        }
        self.len = 0;
    }

    fn upgrade_into_general(self) -> SwissTable<KeyDyn> {
        let mut gen = SwissTable::<KeyDyn>::with_capacity(self.cap(), ());
        for b in &self.buckets {
            let c = b.count as usize;
            for j in 0..c {
                let w = b.keys[j];
                let h = mix64(w);
                let dst = gen.find_first_empty(h);
                gen.insert_into_empty(dst, KeyDyn(ActiveSetKey::U64(w)), h, b.states[j]);
            }
        }
        gen
    }

    fn clear_for_drop(&mut self) {
        self.buckets = Vec::new();
        self.len = 0;
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct KeyU128([u64; 2]);

const _: () = assert!(std::mem::size_of::<KeyU128>() == 16);

impl VisitedKey for KeyU128 {
    type Ctx = ();
    #[inline(always)]
    fn empty() -> Self {
        Self([0; 2])
    }
    #[inline(always)]
    fn encode(key: &ActiveSetKey, _ctx: ()) -> Option<Self> {
        match *key {
            ActiveSetKey::U128(ws) => Some(Self(ws)),
            _ => None,
        }
    }
    #[inline(always)]
    fn decode(&self, _ctx: ()) -> ActiveSetKey {
        ActiveSetKey::U128(self.0)
    }
    #[inline(always)]
    fn eq_key(&self, other: &Self) -> bool {
        self.0 == other.0
    }
    #[inline(always)]
    fn hash_self(&self, _ctx: ()) -> u64 {
        hash_u128_words(self.0)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct KeyU256([u64; 4]);

const _: () = assert!(std::mem::size_of::<KeyU256>() == 32);

impl VisitedKey for KeyU256 {
    type Ctx = ();
    #[inline(always)]
    fn empty() -> Self {
        Self([0; 4])
    }
    #[inline(always)]
    fn encode(key: &ActiveSetKey, _ctx: ()) -> Option<Self> {
        match key {
            ActiveSetKey::U256(ws) => Some(Self(*ws)),
            _ => None,
        }
    }
    #[inline(always)]
    fn decode(&self, _ctx: ()) -> ActiveSetKey {
        ActiveSetKey::U256(self.0)
    }
    #[inline(always)]
    fn eq_key(&self, other: &Self) -> bool {
        self.0 == other.0
    }
    #[inline(always)]
    fn hash_self(&self, _ctx: ()) -> u64 {
        hash_u256(self.0)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct KeyPacked<const N: usize>([u16; N]);

impl<const N: usize> VisitedKey for KeyPacked<N> {
    type Ctx = usize;
    #[inline(always)]
    fn empty() -> Self {
        Self([u16::MAX; N])
    }
    #[inline(always)]
    fn encode(key: &ActiveSetKey, m_ineq: usize) -> Option<Self> {
        pack_key_u16::<N>(key, m_ineq.div_ceil(64)).map(Self)
    }
    #[inline(always)]
    fn decode(&self, m_ineq: usize) -> ActiveSetKey {
        unpack_key_u16(&self.0, m_ineq)
    }
    #[inline(always)]
    fn eq_key(&self, other: &Self) -> bool {
        self.0 == other.0
    }
    #[inline(always)]
    fn hash_self(&self, m_ineq: usize) -> u64 {
        hash_packed_k(&self.0, m_ineq)
    }
}

type KeyK16 = KeyPacked<16>;
type KeyK32 = KeyPacked<32>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct KeyDyn(ActiveSetKey);

impl VisitedKey for KeyDyn {
    type Ctx = ();
    #[inline(always)]
    fn empty() -> Self {
        Self(ActiveSetKey::U64(0))
    }
    #[inline(always)]
    fn encode(key: &ActiveSetKey, _ctx: ()) -> Option<Self> {
        Some(Self(key.clone()))
    }
    #[inline(always)]
    fn decode(&self, _ctx: ()) -> ActiveSetKey {
        self.0.clone()
    }
    #[inline(always)]
    fn eq_key(&self, other: &Self) -> bool {
        self.0 == other.0
    }
    #[inline(always)]
    fn hash_self(&self, _ctx: ()) -> u64 {
        hash_active_set_key(&self.0)
    }
    #[inline(always)]
    fn extra_heap_bytes(&self) -> usize {
        match &self.0 {
            // Include 16 B per heap-boxed `Box<[u64]>` allocation for glibc malloc chunk
            // header/alignment overhead so `m > 256` memory accounting tracks real RSS.
            ActiveSetKey::Dyn(ws) if !ws.is_empty() => ws
                .len()
                .saturating_mul(std::mem::size_of::<u64>())
                .saturating_add(16),
            _ => 0,
        }
    }
}

// ===========================================================================
// Single Generic Append-Only SwissTable<K: VisitedKey>
// ===========================================================================

/// 32-byte-aligned metadata group co-locating 16 SwissTable `ctrl` tags and their 16 `states`
/// bytes in the same 64-byte cache line (eliminating the separate `states` cache miss and the
/// 16-byte mirror tail).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct SwissMetaGroup {
    ctrl: [u8; 16],
    states: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<SwissMetaGroup>() == 32);

impl SwissMetaGroup {
    const EMPTY: Self = Self {
        ctrl: [CTRL_EMPTY; 16],
        states: [0u8; 16],
    };
}

#[derive(Clone, Debug)]
struct SwissTable<K: VisitedKey> {
    meta: Vec<SwissMetaGroup>,
    keys: Vec<K>,
    len: usize,
    ctx: K::Ctx,
    dyn_heap_bytes: usize,
    use_simd: bool,
}

impl<K: VisitedKey> SwissTable<K> {
    fn with_capacity(min_cap: usize, ctx: K::Ctx) -> Self {
        let cap = min_cap.max(GROUP_WIDTH).next_power_of_two();
        let n_groups = cap >> 4;
        Self {
            meta: vec![SwissMetaGroup::EMPTY; n_groups],
            keys: vec![K::empty(); cap],
            len: 0,
            ctx,
            dyn_heap_bytes: 0,
            use_simd: use_simd_probing(),
        }
    }

    #[inline(always)]
    fn cap(&self) -> usize {
        self.meta.len() << 4
    }

    #[inline(always)]
    fn would_grow(&self) -> bool {
        (self.len + 1) * 8 > self.cap() * 7
    }

    #[inline(always)]
    fn state_at(&self, slot: usize) -> u8 {
        self.meta[slot >> 4].states[slot & 15]
    }

    #[inline(always)]
    fn set_state_at(&mut self, slot: usize, raw: u8) {
        self.meta[slot >> 4].states[slot & 15] = raw;
    }

    #[inline(always)]
    fn match_h2(&self, ctrl: &[u8; 16], h2: u8) -> u16 {
        if self.use_simd {
            match_h2_group16_simd(ctrl, h2)
        } else {
            match_h2_group16_swar(ctrl, h2)
        }
    }

    #[inline(always)]
    fn match_empty(&self, ctrl: &[u8; 16]) -> u16 {
        if self.use_simd {
            match_empty_group16_simd(ctrl)
        } else {
            match_empty_group16_swar(ctrl)
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        self.meta
            .capacity()
            .saturating_mul(std::mem::size_of::<SwissMetaGroup>())
            .saturating_add(
                self.keys
                    .capacity()
                    .saturating_mul(std::mem::size_of::<K>()),
            )
            .saturating_add(self.dyn_heap_bytes)
    }

    #[inline(always)]
    fn prefetch_hash(&self, h: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let g = (h as usize) & (self.meta.len() - 1);
            // SAFETY: `_mm_prefetch` is a non-faulting hint available on all x86_64 CPUs.
            unsafe {
                core::arch::x86_64::_mm_prefetch(
                    self.meta.as_ptr().add(g) as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = h;
    }

    /// Single-pass aligned-group triangular probe returning `Ok(found_slot)` or `Err(first_empty_slot)`.
    #[inline(always)]
    fn probe_by<E: FnMut(&K) -> bool>(&self, h: u64, mut eq: E) -> Result<usize, usize> {
        let g_mask = self.meta.len() - 1;
        let h2 = swiss_h2(h);
        let mut g = (h as usize) & g_mask;
        let mut step = 0usize;
        loop {
            let ctrl = &self.meta[g].ctrl;
            let mut m = self.match_h2(ctrl, h2);
            let base = g << 4;
            while m != 0 {
                let off = m.trailing_zeros() as usize;
                let slot = base | off;
                if eq(&self.keys[slot]) {
                    return Ok(slot);
                }
                m &= m - 1;
            }
            let em = self.match_empty(ctrl);
            if em != 0 {
                return Err(base | (em.trailing_zeros() as usize));
            }
            step += 1;
            g = (g + step) & g_mask;
        }
    }

    /// Find first empty slot for a known-distinct key during rehash.
    #[inline(always)]
    fn find_first_empty(&self, h: u64) -> usize {
        let g_mask = self.meta.len() - 1;
        let mut g = (h as usize) & g_mask;
        let mut step = 0usize;
        loop {
            let em = self.match_empty(&self.meta[g].ctrl);
            if em != 0 {
                return (g << 4) | (em.trailing_zeros() as usize);
            }
            step += 1;
            g = (g + step) & g_mask;
        }
    }

    #[inline(always)]
    fn insert_into_empty(&mut self, slot: usize, ek: K, h: u64, raw: u8) {
        self.dyn_heap_bytes = self.dyn_heap_bytes.saturating_add(ek.extra_heap_bytes());
        let grp = &mut self.meta[slot >> 4];
        let off = slot & 15;
        grp.ctrl[off] = swiss_h2(h);
        grp.states[off] = raw;
        self.keys[slot] = ek;
        self.len += 1;
    }

    #[inline(always)]
    fn insert_or_grow(&mut self, empty_slot: usize, ek: K, h: u64, raw: u8) {
        if self.would_grow() {
            self.grow_rehash();
            let dst = self.find_first_empty(h);
            self.insert_into_empty(dst, ek, h, raw);
        } else {
            self.insert_into_empty(empty_slot, ek, h, raw);
        }
    }

    #[inline]
    fn for_each_occupied_mut(&mut self, mut f: impl FnMut(K, u8)) {
        for (g_idx, grp) in self.meta.iter().enumerate() {
            let base = g_idx << 4;
            for off in 0..GROUP_WIDTH {
                let st = grp.states[off];
                if st != 0 {
                    let k = std::mem::replace(&mut self.keys[base | off], K::empty());
                    f(k, st);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_rehash(&mut self) {
        let new_cap = (self.cap() * 2).max(GROUP_WIDTH);
        let ctx = self.ctx;
        let mut next = Self::with_capacity(new_cap, ctx);
        self.for_each_occupied_mut(|k, st| {
            let h = k.hash_self(ctx);
            let dst = next.find_first_empty(h);
            next.insert_into_empty(dst, k, h, st);
        });
        *self = next;
    }

    #[inline(always)]
    fn get_raw_encoded(&self, ek: &K, h: u64) -> Option<VisitedEntry> {
        self.probe_by(h, |k| k.eq_key(ek))
            .ok()
            .map(|slot| VisitedEntry(self.state_at(slot)))
    }

    #[inline(always)]
    fn insert_raw_if_absent_by<Q, E: FnMut(&K, &Q) -> bool, Make: FnOnce(Q) -> K>(
        &mut self,
        query: Q,
        h: u64,
        raw: u8,
        mut eq: E,
        make: Make,
    ) -> Option<VisitedEntry> {
        match self.probe_by(h, |k| eq(k, &query)) {
            Ok(slot) => Some(VisitedEntry(self.state_at(slot))),
            Err(empty_slot) => {
                self.insert_or_grow(empty_slot, make(query), h, raw);
                None
            }
        }
    }

    /// Single-pass probe-and-claim: returns `Existing` immediately on hit (zero `is_dead` call,
    /// zero grow); on miss invokes `is_dead()` and returns `PrunedLicq` with 0 writes when true,
    /// else writes `Pending` directly into the discovered empty slot.
    #[inline(always)]
    fn claim_raw_unless_dead_by<
        Q,
        E: FnMut(&K, &Q) -> bool,
        Make: FnOnce(Q) -> K,
        F: FnOnce() -> bool,
    >(
        &mut self,
        query: Q,
        h: u64,
        mut eq: E,
        make: Make,
        is_dead: F,
    ) -> crate::graph::ClaimOutcome {
        match self.probe_by(h, |k| eq(k, &query)) {
            Ok(slot) => crate::graph::ClaimOutcome::Existing(VisitedEntry(self.state_at(slot))),
            Err(empty_slot) => {
                if is_dead() {
                    return crate::graph::ClaimOutcome::PrunedLicq;
                }
                self.insert_or_grow(empty_slot, make(query), h, CellState::Pending as u8);
                crate::graph::ClaimOutcome::Claimed
            }
        }
    }

    #[inline(always)]
    fn upsert_raw_by<Q, E: FnMut(&K, &Q) -> bool, Make: FnOnce(Q) -> K>(
        &mut self,
        query: Q,
        h: u64,
        raw: u8,
        preserve_flags: bool,
        mut eq: E,
        make: Make,
    ) -> Option<VisitedEntry> {
        match self.probe_by(h, |k| eq(k, &query)) {
            Ok(slot) => {
                let prev = VisitedEntry(self.state_at(slot));
                let next_raw = if preserve_flags {
                    (prev.0 & !STATE_MASK) | (raw & STATE_MASK)
                } else {
                    raw
                };
                self.set_state_at(slot, next_raw);
                Some(prev)
            }
            Err(empty_slot) => {
                self.insert_or_grow(empty_slot, make(query), h, raw);
                None
            }
        }
    }

    fn drain_raw_into(&mut self, out: &mut Vec<(ActiveSetKey, u8)>) {
        out.reserve(self.len);
        let ctx = self.ctx;
        self.for_each_occupied_mut(|k, st| out.push((k.decode(ctx), st)));
        self.len = 0;
        self.dyn_heap_bytes = 0;
    }

    fn upgrade_into_general(mut self) -> SwissTable<KeyDyn> {
        let ctx = self.ctx;
        let mut gen = SwissTable::<KeyDyn>::with_capacity(self.cap(), ());
        self.for_each_occupied_mut(|k, st| {
            let full = k.decode(ctx);
            let h = hash_active_set_key(&full);
            let dst = gen.find_first_empty(h);
            gen.insert_into_empty(dst, KeyDyn(full), h, st);
        });
        gen
    }

    fn clear_for_drop(&mut self) {
        self.meta = Vec::new();
        self.keys = Vec::new();
        self.len = 0;
        self.dyn_heap_bytes = 0;
    }
}

/// Zero-rehash in-place promotion from `SmallK16` (`[u16; 16]`) to `SmallK32` (`[u16; 32]`):
/// `hash_packed_k` and `cap` are identical, so `meta` and every slot position stay exact.
fn promote_k16_to_k32(tbl: SwissTable<KeyK16>) -> SwissTable<KeyK32> {
    let cap = tbl.cap();
    let mut new_keys = vec![KeyK32::empty(); cap];
    for (g_idx, grp) in tbl.meta.iter().enumerate() {
        let base = g_idx << 4;
        for off in 0..GROUP_WIDTH {
            if grp.states[off] != 0 {
                let idx = base | off;
                new_keys[idx].0[..16].copy_from_slice(&tbl.keys[idx].0);
            }
        }
    }
    SwissTable {
        meta: tbl.meta,
        keys: new_keys,
        len: tbl.len,
        ctx: tbl.ctx,
        dyn_heap_bytes: 0,
        use_simd: tbl.use_simd,
    }
}

// ===========================================================================
// Single-Threaded Adaptive `LocalVisited`
// ===========================================================================

#[derive(Clone, Debug)]
enum VisitedStorage {
    Small64(Bucket64Table),
    Small128(SwissTable<KeyU128>),
    Small256(SwissTable<KeyU256>),
    SmallK16(SwissTable<KeyK16>),
    SmallK32(SwissTable<KeyK32>),
    General(SwissTable<KeyDyn>),
}

/// Single-threaded adaptive active-set visited table (`Bucket64` for `m <= 64`, generic
/// [`SwissTable`] for all `m > 64` tiers).
#[derive(Clone, Debug)]
pub struct LocalVisited {
    storage: VisitedStorage,
}

macro_rules! dispatch_storage {
    ($self:expr, $t:ident => $body:expr) => {
        match $self {
            VisitedStorage::Small64($t) => $body,
            VisitedStorage::Small128($t) => $body,
            VisitedStorage::Small256($t) => $body,
            VisitedStorage::SmallK16($t) => $body,
            VisitedStorage::SmallK32($t) => $body,
            VisitedStorage::General($t) => $body,
        }
    };
}

macro_rules! dispatch_swiss {
    ($self:expr, $t:ident => $body:expr) => {
        match $self {
            VisitedStorage::Small64(_) => None,
            VisitedStorage::Small128($t) => $body,
            VisitedStorage::Small256($t) => $body,
            VisitedStorage::SmallK16($t) => $body,
            VisitedStorage::SmallK32($t) => $body,
            VisitedStorage::General($t) => $body,
        }
    };
}

impl LocalVisited {
    pub fn new() -> Self {
        Self::with_capacity_for_m(64, 64)
    }

    pub fn for_m_ineq(m_ineq: usize) -> Self {
        Self::with_capacity_for_m(64, m_ineq)
    }

    pub fn with_capacity(min_cap: usize) -> Self {
        Self::with_capacity_for_m(min_cap.max(64), 64)
    }

    pub fn with_capacity_for_m(min_cap: usize, m_ineq: usize) -> Self {
        let storage = if m_ineq <= 64 {
            VisitedStorage::Small64(Bucket64Table::with_capacity(min_cap))
        } else if m_ineq <= 128 {
            VisitedStorage::Small128(SwissTable::with_capacity(min_cap, ()))
        } else if m_ineq <= 256 {
            VisitedStorage::Small256(SwissTable::with_capacity(min_cap, ()))
        } else if m_ineq <= MAX_PACKED_K_M {
            VisitedStorage::SmallK16(SwissTable::with_capacity(min_cap, m_ineq))
        } else {
            VisitedStorage::General(SwissTable::with_capacity(min_cap, ()))
        };
        Self { storage }
    }

    #[inline]
    pub fn len(&self) -> usize {
        dispatch_storage!(&self.storage, t => t.len)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_small64(&self) -> bool {
        matches!(self.storage, VisitedStorage::Small64(_))
    }

    #[inline]
    pub fn is_small128(&self) -> bool {
        matches!(self.storage, VisitedStorage::Small128(_))
    }

    #[inline]
    pub fn is_small256(&self) -> bool {
        matches!(self.storage, VisitedStorage::Small256(_))
    }

    #[inline]
    pub fn is_smallk16(&self) -> bool {
        matches!(self.storage, VisitedStorage::SmallK16(_))
    }

    #[inline]
    pub fn is_smallk32(&self) -> bool {
        matches!(self.storage, VisitedStorage::SmallK32(_))
    }

    #[inline]
    pub fn m_hint(&self) -> usize {
        match &self.storage {
            VisitedStorage::Small64(_) => 64,
            VisitedStorage::Small128(_) => 128,
            VisitedStorage::Small256(_) => 256,
            VisitedStorage::SmallK16(t) => t.ctx,
            VisitedStorage::SmallK32(t) => t.ctx,
            VisitedStorage::General(_) => MAX_PACKED_K_M + 1,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        dispatch_storage!(&self.storage, t => t.memory_bytes())
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn capacity_slots(&self) -> usize {
        dispatch_storage!(&self.storage, t => t.cap())
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn would_grow(&self) -> bool {
        dispatch_storage!(&self.storage, t => t.would_grow())
    }

    #[inline(always)]
    pub(crate) fn prefetch_hash(&self, h: u64) {
        dispatch_storage!(&self.storage, t => t.prefetch_hash(h));
    }

    #[cold]
    #[inline(never)]
    fn upgrade_storage_for_key(&mut self, key: &ActiveSetKey) {
        let old = std::mem::replace(
            &mut self.storage,
            VisitedStorage::General(SwissTable::with_capacity(GROUP_WIDTH, ())),
        );
        self.storage = match (old, key) {
            (VisitedStorage::Small64(t), ActiveSetKey::U128(_)) if t.len == 0 => {
                VisitedStorage::Small128(SwissTable::with_capacity(t.cap(), ()))
            }
            (VisitedStorage::Small64(t), ActiveSetKey::U256(_)) if t.len == 0 => {
                VisitedStorage::Small256(SwissTable::with_capacity(t.cap(), ()))
            }
            (VisitedStorage::Small128(t), ActiveSetKey::U256(_)) if t.len == 0 => {
                VisitedStorage::Small256(SwissTable::with_capacity(t.cap(), ()))
            }
            (VisitedStorage::SmallK16(t), key) if KeyK32::encode(key, t.ctx).is_some() => {
                VisitedStorage::SmallK32(promote_k16_to_k32(t))
            }
            (VisitedStorage::General(t), _) => VisitedStorage::General(t),
            (other, _) => {
                VisitedStorage::General(dispatch_storage!(other, t => t.upgrade_into_general()))
            }
        };
    }

    /// Look up the classified `CellState` of `key` if already visited.
    #[inline]
    pub fn get(&self, key: &ActiveSetKey) -> Option<CellState> {
        self.get_with_hash(key, hash_active_set_key(key))
    }

    /// Look up the packed [`VisitedEntry`] reusing `h`. Keeps `Small64` hot path inlined.
    #[inline(always)]
    pub(crate) fn get_raw_with_hash(&self, key: &ActiveSetKey, h: u64) -> Option<VisitedEntry> {
        if let (VisitedStorage::Small64(t), &ActiveSetKey::U64(w)) = (&self.storage, key) {
            return t.get_raw(w, h);
        }
        self.get_raw_with_hash_other(key, h)
    }

    #[inline]
    fn get_raw_with_hash_other(&self, key: &ActiveSetKey, h: u64) -> Option<VisitedEntry> {
        match &self.storage {
            VisitedStorage::Small64(_) => None,
            VisitedStorage::General(t) => t
                .probe_by(h, |k| k.0 == *key)
                .ok()
                .map(|s| VisitedEntry(t.state_at(s))),
            #[allow(clippy::unit_arg)]
            other => {
                dispatch_swiss!(other, t => VisitedKey::encode(key, t.ctx).and_then(|ek| t.get_raw_encoded(&ek, h)))
            }
        }
    }

    /// Zero-allocation read-only lookup for a `Dyn` bitset represented as `&[u64]` words.
    #[inline]
    pub(crate) fn get_raw_dyn_words_with_hash(
        &self,
        words: &[u64],
        h: u64,
    ) -> Option<VisitedEntry> {
        match &self.storage {
            VisitedStorage::Small64(_)
            | VisitedStorage::Small128(_)
            | VisitedStorage::Small256(_) => None,
            VisitedStorage::SmallK16(t) => pack_words_u16::<16>(words, t.ctx.div_ceil(64))
                .and_then(|packed| t.get_raw_encoded(&KeyPacked(packed), h)),
            VisitedStorage::SmallK32(t) => pack_words_u16::<32>(words, t.ctx.div_ceil(64))
                .and_then(|packed| t.get_raw_encoded(&KeyPacked(packed), h)),
            VisitedStorage::General(t) => t
                .probe_by(
                    h,
                    |k| matches!(&k.0, ActiveSetKey::Dyn(ws) if &ws[..] == words),
                )
                .ok()
                .map(|s| VisitedEntry(t.state_at(s))),
        }
    }

    #[inline]
    pub fn get_with_hash(&self, key: &ActiveSetKey, h: u64) -> Option<CellState> {
        self.get_raw_with_hash(key, h).map(VisitedEntry::state)
    }

    #[inline]
    pub fn insert_if_absent(&mut self, key: ActiveSetKey, state: CellState) -> Option<CellState> {
        let h = hash_active_set_key(&key);
        self.insert_if_absent_with_hash(key, h, state)
    }

    #[inline]
    pub fn insert_if_absent_with_hash(
        &mut self,
        key: ActiveSetKey,
        h: u64,
        state: CellState,
    ) -> Option<CellState> {
        self.insert_raw_if_absent_with_hash(&key, h, state as u8)
            .map(VisitedEntry::state)
    }

    /// Insert `(key, raw)` if absent (encoding `key` at most once).
    #[inline]
    pub(crate) fn insert_raw_if_absent_with_hash(
        &mut self,
        key: &ActiveSetKey,
        h: u64,
        raw: u8,
    ) -> Option<VisitedEntry> {
        assert_ne!(raw & STATE_MASK, 0);
        if let (VisitedStorage::Small64(t), &ActiveSetKey::U64(w)) = (&mut self.storage, key) {
            return t.insert_raw_if_absent(w, h, raw);
        }
        self.insert_raw_if_absent_with_hash_other(key, h, raw)
    }

    #[inline(never)]
    fn insert_raw_if_absent_with_hash_other(
        &mut self,
        key: &ActiveSetKey,
        h: u64,
        raw: u8,
    ) -> Option<VisitedEntry> {
        if let VisitedStorage::General(t) = &mut self.storage {
            return t.insert_raw_if_absent_by(
                key,
                h,
                raw,
                |k, q| k.0 == **q,
                |q| KeyDyn(q.clone()),
            );
        }
        loop {
            #[allow(clippy::unit_arg)]
            if let Some(res) = dispatch_swiss!(&mut self.storage, t => {
                VisitedKey::encode(key, t.ctx)
                    .map(|ek| t.insert_raw_if_absent_by(ek, h, raw, |k, q| k.eq_key(q), |q| q))
            }) {
                return res;
            }
            self.upgrade_storage_for_key(key);
        }
    }

    /// Single-pass probe-and-claim without cloning `key` on hits or dead prunes.
    #[inline]
    pub(crate) fn claim_raw_unless_dead_with_hash<F: FnOnce() -> bool>(
        &mut self,
        key: &ActiveSetKey,
        h: u64,
        is_dead: F,
    ) -> crate::graph::ClaimOutcome {
        if let (VisitedStorage::Small64(t), &ActiveSetKey::U64(w)) = (&mut self.storage, key) {
            return t.claim_raw_unless_dead(w, h, is_dead);
        }
        self.claim_raw_unless_dead_with_hash_other(key, h, is_dead)
    }

    #[inline(never)]
    fn claim_raw_unless_dead_with_hash_other<F: FnOnce() -> bool>(
        &mut self,
        key: &ActiveSetKey,
        h: u64,
        is_dead: F,
    ) -> crate::graph::ClaimOutcome {
        if let VisitedStorage::General(t) = &mut self.storage {
            return t.claim_raw_unless_dead_by(
                key,
                h,
                |k, q| k.0 == **q,
                |q| KeyDyn(q.clone()),
                is_dead,
            );
        }
        let mut is_dead = Some(is_dead);
        #[allow(clippy::unit_arg)]
        if let Some(out) = dispatch_swiss!(&mut self.storage, t => {
            VisitedKey::encode(key, t.ctx).map(|ek| {
                t.claim_raw_unless_dead_by(
                    ek,
                    h,
                    |k, q| k.eq_key(q),
                    |q| q,
                    is_dead.take().unwrap(),
                )
            })
        }) {
            return out;
        }
        // Key doesn't fit current tier: if dead, prune with 0 writes and WITHOUT upgrading tier!
        if (is_dead.take().unwrap())() {
            return crate::graph::ClaimOutcome::PrunedLicq;
        }
        self.upgrade_storage_for_key(key);
        match self.insert_raw_if_absent_with_hash(key, h, CellState::Pending as u8) {
            None => crate::graph::ClaimOutcome::Claimed,
            Some(existing) => crate::graph::ClaimOutcome::Existing(existing),
        }
    }

    /// Insert or overwrite `state` for `key`, encoding `key` at most once, never growing on
    /// updates, and preserving high flag bits (such as `FLAG_STRICT_INFEAS`) on existing slots.
    #[inline]
    pub fn upsert_with_hash(
        &mut self,
        key: ActiveSetKey,
        h: u64,
        state: CellState,
    ) -> Option<CellState> {
        self.upsert_raw_mode_with_hash(&key, h, state as u8, true)
            .map(VisitedEntry::state)
    }

    #[inline]
    fn upsert_raw_mode_with_hash(
        &mut self,
        key: &ActiveSetKey,
        h: u64,
        raw: u8,
        preserve_flags: bool,
    ) -> Option<VisitedEntry> {
        assert_ne!(raw & STATE_MASK, 0);
        if let (VisitedStorage::Small64(t), &ActiveSetKey::U64(w)) = (&mut self.storage, key) {
            return t.upsert_raw(w, h, raw, preserve_flags);
        }
        self.upsert_raw_mode_with_hash_other(key, h, raw, preserve_flags)
    }

    #[inline(never)]
    fn upsert_raw_mode_with_hash_other(
        &mut self,
        key: &ActiveSetKey,
        h: u64,
        raw: u8,
        preserve_flags: bool,
    ) -> Option<VisitedEntry> {
        if let VisitedStorage::General(t) = &mut self.storage {
            return t.upsert_raw_by(
                key,
                h,
                raw,
                preserve_flags,
                |k, q| k.0 == **q,
                |q| KeyDyn(q.clone()),
            );
        }
        loop {
            #[allow(clippy::unit_arg)]
            if let Some(res) = dispatch_swiss!(&mut self.storage, t => {
                VisitedKey::encode(key, t.ctx).map(|ek| {
                    t.upsert_raw_by(ek, h, raw, preserve_flags, |k, q| k.eq_key(q), |q| q)
                })
            }) {
                return res;
            }
            self.upgrade_storage_for_key(key);
        }
    }

    pub(crate) fn drain_raw_entries(mut self) -> impl Iterator<Item = (ActiveSetKey, u8)> {
        let mut out = Vec::new();
        dispatch_storage!(&mut self.storage, t => t.drain_raw_into(&mut out));
        out.into_iter()
    }

    pub fn drain_entries(self) -> impl Iterator<Item = (ActiveSetKey, CellState)> {
        self.drain_raw_entries()
            .map(|(k, raw)| (k, CellState::from_raw_byte(raw)))
    }

    /// Release all heap buffers in place with zero replacement allocation.
    /// Exclusively invoked inside `SharedVisited::drop` immediately before dropping the shard array.
    fn clear_storage_for_drop(&mut self) {
        dispatch_storage!(&mut self.storage, t => t.clear_for_drop());
    }
}

impl Default for LocalVisited {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// Dynamically Sharded Cache-Line-Aligned Concurrent `SharedVisited`
// ===========================================================================

const DEFAULT_NUM_SHARDS: usize = 256;
const PARALLEL_DROP_ENTRY_THRESHOLD: usize = 65_536;
const PARALLEL_DROP_MAX_THREADS: usize = 16;

#[inline]
fn default_drop_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, PARALLEL_DROP_MAX_THREADS)
}

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

#[repr(align(64))]
struct CacheAlignedShard {
    table: Mutex<LocalVisited>,
    count: AtomicUsize,
    bytes: AtomicUsize,
}

/// Result of attempting to claim ownership of a candidate active set in `SharedVisited`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClaimResult {
    /// Caller exclusively claimed the key (`CellState::Pending` inserted) and MUST evaluate & `finalize`.
    Claimed,
    /// Key was already present (may be `CellState::Pending` if another worker is mid-evaluation).
    Existing(CellState),
}

/// Dynamically sharded (`64..=4096`) cache-line-aligned concurrent visited table supporting all 6
/// `SwissTable` tiers with zero global atomic hotspots, orthogonal single-hash shard routing,
/// true single-lock `try_claim_unless_dead_with_hash`, exponential spin-backoff `Pending` waits,
/// and panic-safe parallel shard teardown (`Drop`).
pub struct SharedVisited {
    shards: Box<[CacheAlignedShard]>,
    shard_shift: u32,
    drop_threads: usize,
    total_bytes: AlignedAtomicUsize,
}

impl SharedVisited {
    pub fn new() -> Self {
        Self::new_for_m(64)
    }

    pub fn new_for_m(m_ineq: usize) -> Self {
        Self::new_with_shards(m_ineq, DEFAULT_NUM_SHARDS, 64, default_drop_threads())
    }

    fn compute_shard_config(n_threads: usize, max_memory_bytes: Option<usize>) -> (usize, usize) {
        let mut num_shards = n_threads
            .max(1)
            .saturating_mul(64)
            .checked_next_power_of_two()
            .unwrap_or(4096)
            .clamp(256, 4096);
        if let Some(max_mem) = max_memory_bytes {
            if max_mem < 2 * 1024 * 1024 {
                num_shards = num_shards.min(64);
            } else if max_mem < 32 * 1024 * 1024 {
                num_shards = num_shards.min(256);
            }
        }
        let mut init_cap = if num_shards >= 1024 { 16 } else { 64 };
        if max_memory_bytes.is_some_and(|m| m < 2 * 1024 * 1024) {
            init_cap = 16;
        }
        (num_shards, init_cap)
    }

    fn new_with_shards(
        m_ineq: usize,
        num_shards: usize,
        init_cap: usize,
        drop_threads: usize,
    ) -> Self {
        let num_shards = num_shards.max(1).next_power_of_two().min(4096);
        let shard_shift = if num_shards == 1 {
            0
        } else {
            64 - num_shards.trailing_zeros()
        };
        let mut shards = Vec::with_capacity(num_shards);
        let mut total_init_bytes = 0usize;
        for _ in 0..num_shards {
            let lv = LocalVisited::with_capacity_for_m(init_cap, m_ineq);
            let init_bytes = lv.memory_bytes();
            total_init_bytes = total_init_bytes.saturating_add(init_bytes);
            shards.push(CacheAlignedShard {
                table: Mutex::new(lv),
                count: AtomicUsize::new(0),
                bytes: AtomicUsize::new(init_bytes),
            });
        }
        Self {
            shards: shards.into_boxed_slice(),
            shard_shift,
            drop_threads: drop_threads.clamp(1, PARALLEL_DROP_MAX_THREADS),
            total_bytes: AlignedAtomicUsize(AtomicUsize::new(total_init_bytes)),
        }
    }

    pub fn from_local(local: LocalVisited) -> Self {
        let m_hint = local.m_hint();
        let shared = Self::new_with_shards(m_hint, DEFAULT_NUM_SHARDS, 64, default_drop_threads());
        shared.populate_from_local(local);
        shared
    }

    pub fn from_local_for_threads(
        local: LocalVisited,
        n_threads: usize,
        max_memory_bytes: Option<usize>,
    ) -> Self {
        let m_hint = local.m_hint();
        let (num_shards, init_cap) = Self::compute_shard_config(n_threads, max_memory_bytes);
        let shared = Self::new_with_shards(m_hint, num_shards, init_cap, n_threads.max(1));
        shared.populate_from_local(local);
        shared
    }

    pub(crate) fn from_local_for_leaf(
        local: LocalVisited,
        n_threads: usize,
        leaf_budget: usize,
        leaf_mem_cap: Option<usize>,
    ) -> Self {
        let m_hint = local.m_hint();
        let (max_shards, base_cap) = Self::compute_shard_config(n_threads, leaf_mem_cap);
        let budget_shards = (leaf_budget / 32)
            .max(16)
            .checked_next_power_of_two()
            .unwrap_or(max_shards)
            .clamp(16, max_shards);
        let init_cap = if leaf_budget <= 8_192 { 16 } else { base_cap };
        let shared = Self::new_with_shards(m_hint, budget_shards, init_cap, n_threads.max(1));
        shared.populate_from_local(local);
        shared
    }

    #[inline(always)]
    fn sync_shard_bytes(&self, shard: &CacheAlignedShard, new_b: usize) {
        let old_b = shard.bytes.load(Ordering::Relaxed);
        if new_b != old_b {
            shard.bytes.store(new_b, Ordering::Relaxed);
            if new_b > old_b {
                self.total_bytes
                    .0
                    .fetch_add(new_b - old_b, Ordering::Relaxed);
            } else {
                self.total_bytes
                    .0
                    .fetch_sub(old_b - new_b, Ordering::Relaxed);
            }
        }
    }

    fn populate_from_local(&self, local: LocalVisited) {
        for (key, raw) in local.drain_raw_entries() {
            let h = hash_active_set_key(&key);
            let shard_idx = self.shard_index_from_hash(h);
            let shard = &self.shards[shard_idx];
            let mut guard = shard.table.lock().unwrap();
            if guard.insert_raw_if_absent_with_hash(&key, h, raw).is_none() {
                shard.count.store(guard.len(), Ordering::Relaxed);
                self.sync_shard_bytes(shard, guard.memory_bytes());
            }
        }
    }

    #[inline(always)]
    fn shard_index_from_hash(&self, h: u64) -> usize {
        if self.shard_shift == 0 {
            0
        } else {
            (h >> self.shard_shift) as usize
        }
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn total_entries(&self) -> usize {
        self.shards.iter().fold(0usize, |acc, s| {
            acc.saturating_add(s.count.load(Ordering::Relaxed))
        })
    }

    #[inline]
    pub fn estimated_bytes(&self) -> usize {
        self.total_bytes.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn get(&self, key: &ActiveSetKey) -> Option<CellState> {
        self.get_with_hash(key, hash_active_set_key(key))
    }

    #[inline]
    pub(crate) fn get_raw_with_hash(&self, key: &ActiveSetKey, h: u64) -> Option<VisitedEntry> {
        let shard_idx = self.shard_index_from_hash(h);
        let guard = self.shards[shard_idx].table.lock().unwrap();
        guard.get_raw_with_hash(key, h)
    }

    #[inline]
    pub(crate) fn get_raw_dyn_words_with_hash(
        &self,
        words: &[u64],
        h: u64,
    ) -> Option<VisitedEntry> {
        let shard_idx = self.shard_index_from_hash(h);
        let guard = self.shards[shard_idx].table.lock().unwrap();
        guard.get_raw_dyn_words_with_hash(words, h)
    }

    #[inline]
    pub fn get_with_hash(&self, key: &ActiveSetKey, h: u64) -> Option<CellState> {
        self.get_raw_with_hash(key, h).map(VisitedEntry::state)
    }

    /// True single-lock probe-and-claim: acquires the shard mutex ONCE, probes once, returns
    /// `Existing` immediately on hit (zero `is_dead` call, zero `key.clone()`), invokes `is_dead`
    /// only on absent keys (returning `PrunedLicq` with 0 writes when true), and writes `Pending`
    /// directly into the discovered empty slot when live.
    pub(crate) fn try_claim_unless_dead_with_hash<F: FnOnce() -> bool>(
        &self,
        key: &ActiveSetKey,
        h: u64,
        is_dead: F,
    ) -> crate::graph::ClaimOutcome {
        let shard_idx = self.shard_index_from_hash(h);
        let shard = &self.shards[shard_idx];
        let mut guard = shard.table.lock().unwrap();
        let outcome = guard.claim_raw_unless_dead_with_hash(key, h, is_dead);
        if matches!(outcome, crate::graph::ClaimOutcome::Claimed) {
            shard.count.store(guard.len(), Ordering::Relaxed);
            self.sync_shard_bytes(shard, guard.memory_bytes());
        }
        outcome
    }

    #[inline]
    pub(crate) fn try_claim_raw_with_hash(
        &self,
        key: &ActiveSetKey,
        h: u64,
    ) -> crate::graph::ClaimOutcome {
        self.try_claim_unless_dead_with_hash(key, h, || false)
    }

    #[inline]
    pub fn try_claim(&self, key: ActiveSetKey) -> ClaimResult {
        let h = hash_active_set_key(&key);
        self.try_claim_with_hash(key, h)
    }

    #[inline]
    pub fn try_claim_with_hash(&self, key: ActiveSetKey, h: u64) -> ClaimResult {
        match self.try_claim_raw_with_hash(&key, h) {
            crate::graph::ClaimOutcome::Claimed => ClaimResult::Claimed,
            crate::graph::ClaimOutcome::Existing(ve) => ClaimResult::Existing(ve.state()),
            crate::graph::ClaimOutcome::PrunedLicq | crate::graph::ClaimOutcome::PrunedClause => {
                unreachable!()
            }
        }
    }

    #[inline]
    pub fn finalize(&self, key: ActiveSetKey, state: CellState) {
        let h = hash_active_set_key(&key);
        self.finalize_with_hash(key, h, state);
    }

    pub fn finalize_with_hash(&self, key: ActiveSetKey, h: u64, state: CellState) {
        assert_ne!(state, CellState::Pending);
        assert_ne!(state, CellState::Unvisited);
        let shard_idx = self.shard_index_from_hash(h);
        let shard = &self.shards[shard_idx];
        let mut guard = shard.table.lock().unwrap();
        let _ = guard.upsert_raw_mode_with_hash(&key, h, state as u8, true);
        shard.count.store(guard.len(), Ordering::Relaxed);
        self.sync_shard_bytes(shard, guard.memory_bytes());
    }

    pub(crate) fn wait_if_pending_raw_with_hash(
        &self,
        key: &ActiveSetKey,
        h: u64,
        stop_flag: &AtomicBool,
        deadline: Option<Instant>,
    ) -> VisitedEntry {
        let shard_idx = self.shard_index_from_hash(h);
        let mut backoff = 4u32;
        let mut rounds = 0u32;
        loop {
            let cur = {
                let guard = self.shards[shard_idx].table.lock().unwrap();
                guard.get_raw_with_hash(key, h)
            };
            match cur {
                Some(ve) if ve.state() == CellState::Pending => {
                    if stop_flag.load(Ordering::Acquire) {
                        return VisitedEntry(0);
                    }
                    if rounds >= 5 {
                        if let Some(dl) = deadline {
                            if Instant::now() >= dl {
                                return VisitedEntry(0);
                            }
                        }
                    }
                    if backoff <= 256 {
                        for _ in 0..backoff {
                            std::hint::spin_loop();
                        }
                        backoff <<= 1;
                    } else {
                        for _ in 0..64 {
                            std::hint::spin_loop();
                        }
                        std::thread::yield_now();
                    }
                    rounds = rounds.saturating_add(1);
                }
                Some(final_ve) => return final_ve,
                None => return VisitedEntry(0),
            }
        }
    }

    #[inline]
    pub fn wait_if_pending_with_hash(
        &self,
        key: &ActiveSetKey,
        h: u64,
        stop_flag: &AtomicBool,
        deadline: Option<Instant>,
    ) -> CellState {
        self.wait_if_pending_raw_with_hash(key, h, stop_flag, deadline)
            .state()
    }
}

impl Default for SharedVisited {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SharedVisited {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let n_shards = self.shards.len();
        if n_shards <= 1 || std::thread::panicking() {
            return;
        }
        if self.total_entries() < PARALLEL_DROP_ENTRY_THRESHOLD {
            return;
        }
        let workers = self
            .drop_threads
            .min(PARALLEL_DROP_MAX_THREADS)
            .min(n_shards);
        if workers <= 1 {
            return;
        }
        let chunk_size = n_shards.div_ceil(workers);
        let drop_chunk = |chunk: &mut [CacheAlignedShard]| {
            for shard in chunk.iter_mut() {
                let table = match shard.table.get_mut() {
                    Ok(t) => t,
                    Err(poisoned) => poisoned.into_inner(),
                };
                table.clear_storage_for_drop();
            }
        };
        std::thread::scope(|scope| {
            let mut chunks = self.shards.chunks_mut(chunk_size);
            let first = chunks.next();
            for chunk in chunks {
                // If OS thread spawning fails under tight resource limits, drop silently falls
                // back to sequential field teardown after `Drop::drop` returns (never panics).
                let _ = std::thread::Builder::new().spawn_scoped(scope, move || drop_chunk(chunk));
            }
            if let Some(chunk) = first {
                drop_chunk(chunk);
            }
        });
    }
}

// ===========================================================================
// Worker-Local Exact-Key Direct-Mapped L1 Visited Cache (0 locks, 0 atomics)
// ===========================================================================

const LOCAL_L1_SLOTS_64: usize = 4096;
const LOCAL_L1_MASK_64: usize = LOCAL_L1_SLOTS_64 - 1;
const LOCAL_L1_SLOTS_128: usize = 2048;
const LOCAL_L1_MASK_128: usize = LOCAL_L1_SLOTS_128 - 1;
const LOCAL_L1_SLOTS_256: usize = 1024;
const LOCAL_L1_MASK_256: usize = LOCAL_L1_SLOTS_256 - 1;

#[derive(Copy, Clone)]
pub(crate) struct L1Slot64 {
    key: u64,
    raw: u8,
}

const _: () = assert!(std::mem::size_of::<L1Slot64>() == 16);

impl L1Slot64 {
    const EMPTY: Self = Self { key: 0, raw: 0 };
}

#[derive(Copy, Clone)]
pub(crate) struct L1Slot128 {
    key: [u64; 2],
    raw: u8,
}

const _: () = assert!(std::mem::size_of::<L1Slot128>() == 24);

impl L1Slot128 {
    const EMPTY: Self = Self {
        key: [0; 2],
        raw: 0,
    };
}

#[derive(Copy, Clone)]
pub(crate) struct L1Slot256 {
    key: [u64; 4],
    raw: u8,
}

const _: () = assert!(std::mem::size_of::<L1Slot256>() == 40);

impl L1Slot256 {
    const EMPTY: Self = Self {
        key: [0; 4],
        raw: 0,
    };
}

/// Strictly worker-local L2-resident direct-mapped cache (`64 KiB` for `m <= 64`, `48 KiB` for
/// `65..=128`, `40 KiB` for `129..=256`, disabled for `m > 256` or tight `--max-mem`).
///
/// **Safety invariant**: Stores ONLY immutable finalized [`CellState`] values (`1..=5`:
/// `Region`, `Thin`, `ZeroOrSubEps`, `Infeas`, `Licq`), NEVER `Unvisited (0)` or `Pending (6)`.
/// Must be cleared unconditionally across distinct `domain_decomp` leaves.
pub(crate) enum LocalVisitedL1 {
    Disabled,
    U64(Box<[Cell<L1Slot64>]>),
    U128(Box<[Cell<L1Slot128>]>),
    U256(Box<[Cell<L1Slot256>]>),
}

const _: () = assert!(std::mem::size_of::<LocalVisitedL1>() == 24);

impl LocalVisitedL1 {
    #[inline]
    pub(crate) fn for_m_ineq(
        m_ineq: usize,
        max_memory_bytes: Option<usize>,
        n_threads: usize,
    ) -> Self {
        let min_mem = (8 * 1024 * 1024usize).max(n_threads.saturating_mul(512 * 1024));
        if max_memory_bytes.is_some_and(|lim| lim < min_mem) {
            return Self::Disabled;
        }
        if m_ineq <= 64 {
            Self::U64(vec![Cell::new(L1Slot64::EMPTY); LOCAL_L1_SLOTS_64].into_boxed_slice())
        } else if m_ineq <= 128 {
            Self::U128(vec![Cell::new(L1Slot128::EMPTY); LOCAL_L1_SLOTS_128].into_boxed_slice())
        } else if m_ineq <= 256 {
            Self::U256(vec![Cell::new(L1Slot256::EMPTY); LOCAL_L1_SLOTS_256].into_boxed_slice())
        } else {
            Self::Disabled
        }
    }

    #[inline(always)]
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    #[inline(always)]
    pub(crate) fn is_finalized_raw(raw: u8) -> bool {
        let st = raw & STATE_MASK;
        (1..=5).contains(&st)
    }

    #[inline(always)]
    pub(crate) fn get(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        match (self, key) {
            (Self::U64(slots), &ActiveSetKey::U64(w)) => {
                let s = slots[(hash as usize) & LOCAL_L1_MASK_64].get();
                if s.raw != 0 && s.key == w {
                    Some(VisitedEntry(s.raw))
                } else {
                    None
                }
            }
            (Self::U128(slots), &ActiveSetKey::U128(ws)) => {
                let s = slots[(hash as usize) & LOCAL_L1_MASK_128].get();
                if s.raw != 0 && s.key == ws {
                    Some(VisitedEntry(s.raw))
                } else {
                    None
                }
            }
            (Self::U256(slots), &ActiveSetKey::U256(ws)) => {
                let s = slots[(hash as usize) & LOCAL_L1_MASK_256].get();
                if s.raw != 0 && s.key == ws {
                    Some(VisitedEntry(s.raw))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn insert_finalized(&self, key: &ActiveSetKey, hash: u64, ve: VisitedEntry) {
        if !Self::is_finalized_raw(ve.0) {
            return;
        }
        match (self, key) {
            (Self::U64(slots), &ActiveSetKey::U64(w)) => {
                slots[(hash as usize) & LOCAL_L1_MASK_64].set(L1Slot64 { key: w, raw: ve.0 });
            }
            (Self::U128(slots), &ActiveSetKey::U128(ws)) => {
                slots[(hash as usize) & LOCAL_L1_MASK_128].set(L1Slot128 { key: ws, raw: ve.0 });
            }
            (Self::U256(slots), &ActiveSetKey::U256(ws)) => {
                slots[(hash as usize) & LOCAL_L1_MASK_256].set(L1Slot256 { key: ws, raw: ve.0 });
            }
            _ => {}
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        match self {
            Self::Disabled => {}
            Self::U64(slots) => {
                for s in slots.iter() {
                    s.set(L1Slot64::EMPTY);
                }
            }
            Self::U128(slots) => {
                for s in slots.iter() {
                    s.set(L1Slot128::EMPTY);
                }
            }
            Self::U256(slots) => {
                for s in slots.iter() {
                    s.set(L1Slot256::EMPTY);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn evict(&mut self) {
        *self = Self::Disabled;
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Disabled => 0,
            Self::U64(slots) => slots.len().saturating_mul(std::mem::size_of::<L1Slot64>()),
            Self::U128(slots) => slots.len().saturating_mul(std::mem::size_of::<L1Slot128>()),
            Self::U256(slots) => slots.len().saturating_mul(std::mem::size_of::<L1Slot256>()),
        }
    }
}

#[cfg(test)]
mod visited_swiss_tests {
    use super::*;

    #[test]
    fn test_swiss_load_boundary_zero_key_and_overflow_wrap() {
        // `with_capacity_for_m(16, 100)` (`Small128` SwissTable) -> cap = 16 slots; 87.5% load = 14
        // entries fit without grow, 15th triggers grow to cap = 32.
        let mut lv = LocalVisited::with_capacity_for_m(16, 100);
        assert!(lv.is_small128());
        assert_eq!(lv.capacity_slots(), 16);
        assert_eq!(lv.memory_bytes(), 16 * 18);

        let k0 = ActiveSetKey::from_u128(0);
        let h0 = hash_active_set_key(&k0);
        assert_eq!(lv.get_raw_with_hash(&k0, h0), None);
        assert_eq!(
            lv.insert_if_absent_with_hash(k0.clone(), h0, CellState::Region),
            None
        );
        let ve0 = lv.get_raw_with_hash(&k0, h0).unwrap();
        assert_eq!(ve0.state(), CellState::Region);
        assert!(!ve0.is_strict_infeas());
        assert!(ve0.with_strict_infeas().is_strict_infeas());
        assert_eq!(ve0.with_strict_infeas().state(), CellState::Region);

        for b in 1u128..14 {
            let kb = ActiveSetKey::from_u128(b);
            let hb = hash_active_set_key(&kb);
            assert_eq!(
                lv.insert_if_absent_with_hash(kb, hb, CellState::Infeas),
                None
            );
        }
        assert_eq!(lv.len(), 14);
        assert_eq!(lv.capacity_slots(), 16);
        assert!(lv.would_grow());

        // Upserting an existing key at exact 87.5% boundary updates in place WITHOUT growing.
        assert_eq!(
            lv.upsert_with_hash(k0.clone(), h0, CellState::Thin),
            Some(CellState::Region)
        );
        assert_eq!(lv.len(), 14);
        assert_eq!(lv.capacity_slots(), 16);
        assert_eq!(lv.get_with_hash(&k0, h0), Some(CellState::Thin));

        // Upserting a NEW key at 87.5% grows to 32 and inserts cleanly.
        let k_new = ActiveSetKey::from_u128(999);
        let h_new = hash_active_set_key(&k_new);
        assert_eq!(
            lv.upsert_with_hash(k_new.clone(), h_new, CellState::Licq),
            None
        );
        assert_eq!(lv.len(), 15);
        assert_eq!(lv.capacity_slots(), 32);
        assert_eq!(lv.get_with_hash(&k_new, h_new), Some(CellState::Licq));
        assert_eq!(lv.get_with_hash(&k0, h0), Some(CellState::Thin));

        // 2) Forced aligned-group overflow (> 16 keys hashing into group 1 of a 2-group SwissTable).
        let mut lv_ov = LocalVisited::with_capacity_for_m(32, 100);
        let mut colliding = Vec::new();
        let mut cand = 0u128;
        while colliding.len() < 24 {
            let h = hash_u128_words([cand as u64, (cand >> 64) as u64]);
            if (h as usize) & 1 == 1 {
                colliding.push((cand, h));
            }
            cand += 1;
        }
        for (idx, &(w, h)) in colliding.iter().enumerate() {
            let st = if idx % 2 == 0 {
                CellState::Region
            } else {
                CellState::Infeas
            };
            assert_eq!(
                lv_ov.insert_if_absent_with_hash(ActiveSetKey::from_u128(w), h, st),
                None
            );
        }
        assert_eq!(lv_ov.capacity_slots(), 32);
        assert_eq!(lv_ov.memory_bytes(), 32 * 18);
        for (idx, &(w, h)) in colliding.iter().enumerate() {
            let exp_st = if idx % 2 == 0 {
                CellState::Region
            } else {
                CellState::Infeas
            };
            lv_ov.prefetch_hash(h);
            assert_eq!(
                lv_ov.get_with_hash(&ActiveSetKey::from_u128(w), h),
                Some(exp_st)
            );
        }
        let drained: Vec<(ActiveSetKey, u8)> = lv_ov.drain_raw_entries().collect();
        assert_eq!(drained.len(), 24);

        // 3) Branchless `Bucket64::match_mask` edge cases (`count = 0..=7`, zero-key vs empty pad).
        let mut b = Bucket64::EMPTY;
        assert_eq!(b.match_mask(0), 0);
        b.keys[0] = 0;
        b.count = 1;
        assert_eq!(b.match_mask(0), 1);
        assert_eq!(b.match_mask(7), 0);
        for lane in 1..7usize {
            b.keys[lane] = (lane as u64) * 11;
            b.count = (lane + 1) as u8;
            assert_eq!(b.match_mask((lane as u64) * 11), 1u32 << lane);
            assert_eq!(b.match_mask(0), 1);
        }
        assert_eq!(b.match_mask(999), 0);
    }

    #[test]
    fn test_local_visited_l1_and_shared_warm_pool() {
        // 1) LocalVisitedL1: finalized-only invariant, exact-key verification, clear & evict.
        let mut l1_64 = LocalVisitedL1::for_m_ineq(64, None, 4);
        assert!(l1_64.is_enabled());
        assert_eq!(l1_64.memory_bytes(), 4096 * std::mem::size_of::<L1Slot64>());
        let k0 = ActiveSetKey::U64(0x1234);
        let h0 = hash_active_set_key(&k0);
        l1_64.insert_finalized(&k0, h0, VisitedEntry::from_state(CellState::Unvisited));
        assert_eq!(l1_64.get(&k0, h0), None);
        l1_64.insert_finalized(&k0, h0, VisitedEntry::from_state(CellState::Pending));
        assert_eq!(l1_64.get(&k0, h0), None);
        for st in [
            CellState::Region,
            CellState::Thin,
            CellState::ZeroOrSubEps,
            CellState::Infeas,
            CellState::Licq,
        ] {
            let ve = VisitedEntry::from_state(st);
            l1_64.insert_finalized(&k0, h0, ve);
            assert_eq!(l1_64.get(&k0, h0), Some(ve));
        }
        // Different key colliding on the same slot must miss (exact-key verification).
        let k_other = ActiveSetKey::U64(0x9999);
        assert_eq!(l1_64.get(&k_other, h0), None);
        l1_64.clear();
        assert_eq!(l1_64.get(&k0, h0), None);
        l1_64.evict();
        assert!(!l1_64.is_enabled());
        assert_eq!(l1_64.memory_bytes(), 0);

        // 128-bit variant + tight max-mem disable + n_threads scaling + m > 128 disable.
        let l1_128 = LocalVisitedL1::for_m_ineq(100, Some(16 * 1024 * 1024), 4);
        assert!(l1_128.is_enabled());
        assert_eq!(
            l1_128.memory_bytes(),
            2048 * std::mem::size_of::<L1Slot128>()
        );
        let k128 = ActiveSetKey::from_u128((1u128 << 80) | 7);
        let h128 = hash_active_set_key(&k128);
        l1_128.insert_finalized(&k128, h128, VisitedEntry::from_state(CellState::Pending));
        assert_eq!(l1_128.get(&k128, h128), None);
        l1_128.insert_finalized(&k128, h128, VisitedEntry::from_state(CellState::Region));
        assert_eq!(
            l1_128.get(&k128, h128),
            Some(VisitedEntry::from_state(CellState::Region))
        );
        assert_eq!(
            LocalVisitedL1::for_m_ineq(64, Some(4 * 1024 * 1024), 4).memory_bytes(),
            0
        );
        // 32 threads requires at least 16 MiB (32 * 512 KiB) -> 12 MiB disables L1.
        assert_eq!(
            LocalVisitedL1::for_m_ineq(64, Some(12 * 1024 * 1024), 32).memory_bytes(),
            0
        );
        // 256-bit variant (129..=256) uses 1024 * 40 B = 40 KiB; m > 256 disables L1.
        let mut l1_256 = LocalVisitedL1::for_m_ineq(200, Some(16 * 1024 * 1024), 4);
        assert!(l1_256.is_enabled());
        assert_eq!(
            l1_256.memory_bytes(),
            LOCAL_L1_SLOTS_256 * std::mem::size_of::<L1Slot256>()
        );
        let k256 = ActiveSetKey::U256([7, 11, 13, 1u64 << 63]);
        let h256 = hash_active_set_key(&k256);
        l1_256.insert_finalized(&k256, h256, VisitedEntry::from_state(CellState::Pending));
        assert_eq!(l1_256.get(&k256, h256), None);
        l1_256.insert_finalized(&k256, h256, VisitedEntry::from_state(CellState::Thin));
        assert_eq!(
            l1_256.get(&k256, h256),
            Some(VisitedEntry::from_state(CellState::Thin))
        );
        let k256_other = ActiveSetKey::U256([7, 11, 13, 0]);
        assert_eq!(l1_256.get(&k256_other, h256), None);
        l1_256.clear();
        assert_eq!(l1_256.get(&k256, h256), None);
        l1_256.evict();
        assert!(!l1_256.is_enabled());
        assert_eq!(l1_256.memory_bytes(), 0);
        assert_eq!(LocalVisitedL1::for_m_ineq(257, None, 4).memory_bytes(), 0);

        // 2) WarmPageWriter bulk allocation, full/partial seal, and exact unissued_bytes accounting.
        let mut writer = crate::graph::WarmPageWriter::new(4);
        assert_eq!(writer.unissued_bytes(), 0);
        let h0 = writer.alloc(crate::graph::WarmPayload::from_parts(
            &[1.0, 2.0],
            0.5,
            0.0,
            None,
            None,
            None,
        ));
        assert_eq!(
            writer.unissued_bytes(),
            crate::graph::WARM_PAGE_HEADER_BYTES + 3 * crate::graph::WARM_SLOT_BYTES
        );
        let h1 = writer.alloc(crate::graph::WarmPayload::from_parts(
            &[3.0, 4.0],
            0.25,
            0.0,
            None,
            None,
            None,
        ));
        let h2 = writer.alloc(crate::graph::WarmPayload::from_parts(
            &[5.0, 6.0],
            0.125,
            0.0,
            None,
            None,
            None,
        ));
        let h3 = writer.alloc(crate::graph::WarmPayload::from_parts(
            &[7.0, 8.0],
            0.0625,
            0.0,
            None,
            None,
            None,
        ));
        // Full seal drops writer's unissued_bytes to 0 with 0 atomics.
        assert_eq!(writer.unissued_bytes(), 0);
        assert_eq!(h0.radius, 0.5);
        assert_eq!(h3.radius, 0.0625);
        drop(h0);
        drop(h2);
        drop(h1);
        drop(h3);
        let h_part = writer.alloc(crate::graph::WarmPayload::from_parts(
            &[9.0, 10.0],
            1.0,
            0.0,
            None,
            None,
            None,
        ));
        assert!(writer.unissued_bytes() > 0);
        writer.seal();
        assert_eq!(writer.unissued_bytes(), 0);
        assert_eq!(h_part.radius, 1.0);
        drop(h_part);

        // 3) KeyDyn (+16 B malloc header accounting for m > 256 heap-boxed ActiveSetKey::Dyn).
        let mut lv_dyn = LocalVisited::with_capacity_for_m(16, 300);
        // Trigger upgrade to General(SwissTable<KeyDyn>) via a key with > 32 active bits.
        let mut words = vec![0u64; 5];
        words[0] = 0xFFFF_FFFF_FFFF_FFFFu64; // 64 active bits -> forces General(KeyDyn)
        let k_dyn = ActiveSetKey::Dyn(words.into_boxed_slice());
        let h_dyn = hash_active_set_key(&k_dyn);
        assert_eq!(
            lv_dyn.insert_if_absent_with_hash(k_dyn.clone(), h_dyn, CellState::Region),
            None
        );
        let mem_1 = lv_dyn.memory_bytes();
        let mut words2 = vec![0u64; 5];
        words2[0] = 0xFFFF_FFFF_FFFF_FFFEu64;
        words2[1] = 1u64;
        let k_dyn2 = ActiveSetKey::Dyn(words2.into_boxed_slice());
        let h_dyn2 = hash_active_set_key(&k_dyn2);
        assert_eq!(
            lv_dyn.insert_if_absent_with_hash(k_dyn2, h_dyn2, CellState::Infeas),
            None
        );
        let mem_2 = lv_dyn.memory_bytes();
        // Each 5-word Dyn key adds 5*8 + 16 = 56 B of heap accounting (no rehash from 1 -> 2).
        assert_eq!(mem_2 - mem_1, 5 * std::mem::size_of::<u64>() + 16);
    }

    #[test]
    fn test_u256_tier_boundaries_and_size_invariants() {
        use crate::domain_decomp::est_visited_entry_bytes;

        // 1) Strict zero-bloat size invariants across hot frontier & visited types.
        assert_eq!(std::mem::size_of::<ActiveSetKey>(), 40);
        assert_eq!(std::mem::align_of::<ActiveSetKey>(), 8);
        assert_eq!(std::mem::size_of::<crate::graph::StackEntry>(), 56);
        assert_eq!(std::mem::size_of::<crate::graph::WarmPayload>(), 112);
        assert_eq!(std::mem::size_of::<Bucket64>(), 64);
        assert_eq!(std::mem::size_of::<SwissMetaGroup>(), 32);
        assert_eq!(std::mem::size_of::<KeyU128>(), 16);
        assert_eq!(std::mem::size_of::<KeyU256>(), 32);
        assert_eq!(std::mem::size_of::<L1Slot64>(), 16);
        assert_eq!(std::mem::size_of::<L1Slot128>(), 24);
        assert_eq!(std::mem::size_of::<L1Slot256>(), 40);
        assert_eq!(std::mem::size_of::<LocalVisitedL1>(), 24);

        // 2) Tier selection, exact slot bytes, and est_visited_entry_bytes monotonicity across
        //    m = 64, 65, 128, 129, 140, 256, 257.
        let mut prev_est = 0usize;
        for m in [64usize, 65, 128, 129, 140, 256, 257] {
            let est = est_visited_entry_bytes(m);
            assert!(
                est >= prev_est,
                "est_visited_entry_bytes must be monotonic at m={m}"
            );
            prev_est = est;

            let mut lv = LocalVisited::with_capacity_for_m(16, m);
            let l1 = LocalVisitedL1::for_m_ineq(m, None, 4);
            if m <= 64 {
                assert!(lv.is_small64());
                assert!(l1.is_enabled());
            } else if m <= 128 {
                assert!(lv.is_small128());
                assert_eq!(lv.memory_bytes(), 16 * 18);
                assert!(l1.is_enabled());
            } else if m <= 256 {
                assert!(lv.is_small256());
                // Zero-heap U256 SwissTable: exact 34 B/slot (32 B key + 2 B meta), no malloc hdr.
                assert_eq!(lv.memory_bytes(), 16 * 34);
                assert!(l1.is_enabled());
                assert_eq!(l1.memory_bytes(), LOCAL_L1_SLOTS_256 * 40);
            } else {
                assert!(lv.is_smallk16());
                assert!(!l1.is_enabled());
            }

            // Boundary bit insert, duplicate, thin/finalized flag preservation, overwrite & SharedVisited parity.
            let k_zero = ActiveSetKey::empty(m);
            let k_hi = ActiveSetKey::from_indices(m, &[0, m / 2, m - 1]);
            let h_zero = hash_active_set_key(&k_zero);
            let h_hi = hash_active_set_key(&k_hi);

            assert_eq!(
                lv.insert_raw_if_absent_with_hash(
                    &k_zero,
                    h_zero,
                    (CellState::Infeas as u8) | FLAG_STRICT_INFEAS
                ),
                None
            );
            assert_eq!(
                lv.insert_raw_if_absent_with_hash(&k_zero, h_zero, CellState::Region as u8),
                Some(VisitedEntry::from_state(CellState::Infeas).with_strict_infeas())
            );
            assert_eq!(
                lv.upsert_with_hash(k_zero.clone(), h_zero, CellState::Thin),
                Some(CellState::Infeas)
            );
            let ve_zero = lv.get_raw_with_hash(&k_zero, h_zero).unwrap();
            assert_eq!(ve_zero.state(), CellState::Thin);
            assert!(ve_zero.is_strict_infeas());

            assert_eq!(
                lv.insert_if_absent_with_hash(k_hi.clone(), h_hi, CellState::Region),
                None
            );
            assert_eq!(lv.get_with_hash(&k_hi, h_hi), Some(CellState::Region));
            if m <= 256 {
                // Zero heap growth for U64/U128/U256 inserts below load threshold.
                let expected_slot_b = if m <= 64 {
                    4 * 64 // 16.div_ceil(7).next_power_of_two() = 4 Bucket64 buckets
                } else if m <= 128 {
                    16 * 18
                } else {
                    16 * 34
                };
                assert_eq!(lv.memory_bytes(), expected_slot_b);
            }

            let sv = SharedVisited::from_local_for_threads(lv, 4, None);
            assert_eq!(sv.total_entries(), 2);
            assert_eq!(sv.get_with_hash(&k_zero, h_zero), Some(CellState::Thin));
            assert_eq!(sv.get_with_hash(&k_hi, h_hi), Some(CellState::Region));
            let k_claim = ActiveSetKey::from_indices(m, &[m - 1]);
            let h_claim = hash_active_set_key(&k_claim);
            assert_eq!(
                sv.try_claim_with_hash(k_claim.clone(), h_claim),
                ClaimResult::Claimed
            );
            assert_eq!(
                sv.try_claim_with_hash(k_claim.clone(), h_claim),
                ClaimResult::Existing(CellState::Pending)
            );
            sv.finalize_with_hash(k_claim.clone(), h_claim, CellState::Region);
            assert_eq!(sv.get_with_hash(&k_claim, h_claim), Some(CellState::Region));
        }

        // Strict monotonicity across all 4 tier boundaries.
        assert!(est_visited_entry_bytes(64) < est_visited_entry_bytes(65));
        assert!(est_visited_entry_bytes(128) < est_visited_entry_bytes(129));
        assert_eq!(est_visited_entry_bytes(129), est_visited_entry_bytes(140));
        assert_eq!(est_visited_entry_bytes(140), est_visited_entry_bytes(256));
        assert!(est_visited_entry_bytes(256) < est_visited_entry_bytes(257));
    }

    #[test]
    fn test_shared_visited_parallel_drop_u256_and_keydyn() {
        // 1) Parallel shard Drop on Small256 (`m = 140`, >= 65_536 entries, zero per-entry heap).
        let n_u256 = PARALLEL_DROP_ENTRY_THRESHOLD + 4_464; // 70_000 entries
        let sv_u256 = SharedVisited::new_with_shards(140, 256, 64, 4);
        for i in 0..n_u256 {
            let k = ActiveSetKey::U256([
                i as u64,
                (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                1u64 << (i & 63),
                1u64 << ((i >> 6) & 11),
            ]);
            let h = hash_active_set_key(&k);
            assert_eq!(
                sv_u256.try_claim_with_hash(k.clone(), h),
                ClaimResult::Claimed
            );
            sv_u256.finalize_with_hash(k, h, CellState::Region);
        }
        assert_eq!(sv_u256.total_entries(), n_u256);
        assert_eq!(sv_u256.estimated_bytes() % 34, 0);
        drop(sv_u256);

        // 2) Parallel shard Drop on General(KeyDyn) (`m = 300`, k > 32 active bits -> forces KeyDyn
        //    with 70_000 individual heap `Box<[u64]>` allocations freed across scoped worker threads).
        let n_dyn = PARALLEL_DROP_ENTRY_THRESHOLD + 4_464; // 70_000 entries
        let sv_dyn = SharedVisited::new_with_shards(300, 128, 64, 4);
        for i in 0..n_dyn {
            let mut words = vec![0u64; 5];
            words[0] = 0xFFFF_FFFF_0000_0000u64 | (i as u64); // >= 33 bits set -> General(KeyDyn)
            words[4] = 1u64 << (i % 44);
            let k = ActiveSetKey::Dyn(words.into_boxed_slice());
            let h = hash_active_set_key(&k);
            assert_eq!(
                sv_dyn.try_claim_with_hash(k.clone(), h),
                ClaimResult::Claimed
            );
            sv_dyn.finalize_with_hash(k, h, CellState::Infeas);
        }
        assert_eq!(sv_dyn.total_entries(), n_dyn);
        // Must include per-entry 5*8 + 16 = 56 B heap accounting for every KeyDyn entry.
        assert!(sv_dyn.estimated_bytes() >= n_dyn * (5 * std::mem::size_of::<u64>() + 16));
        drop(sv_dyn);

        // 3) Single-shard & drop_threads == 1 & poisoned-shard drop edge cases (zero panic).
        let sv_one = SharedVisited::new_with_shards(140, 1, 16, 1);
        let k0 = ActiveSetKey::from_indices(140, &[0, 139]);
        assert_eq!(sv_one.try_claim(k0.clone()), ClaimResult::Claimed);
        sv_one.finalize(k0, CellState::Region);
        drop(sv_one);

        let sv_poison = std::sync::Arc::new(SharedVisited::new_with_shards(140, 16, 16, 4));
        for i in 0..(PARALLEL_DROP_ENTRY_THRESHOLD + 64) {
            let k = ActiveSetKey::U256([i as u64, 1, 2, 3]);
            let h = hash_active_set_key(&k);
            let _ = sv_poison.try_claim_with_hash(k.clone(), h);
            sv_poison.finalize_with_hash(k, h, CellState::Region);
        }
        let sv_clone = std::sync::Arc::clone(&sv_poison);
        let _ = std::thread::spawn(move || {
            let _guard = sv_clone.shards[0].table.lock().unwrap();
            panic!("intentional poison for parallel drop safety test");
        })
        .join();
        assert!(sv_poison.shards[0].table.is_poisoned());
        drop(sv_poison);
    }
}
