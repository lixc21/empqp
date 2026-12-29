//! Certified KKT complementarity Farkas clause cache, 64-byte-aligned AVX2 watchlist,
//! sound unit-propagation pre-screening, and multi-worker broadcast hub.
//!
//! # Architectural Boundary
//! Eliminates primal variables `u` algebraically via unit-whitened KKT stationarity
//! `u + A_{u,unit}^T lam_tilde = 0`, yielding the universal complementarity identity
//! `mu_tilde(theta) - K lam_tilde(theta) = d_unit(theta)` (`K = A_{u,unit} A_{u,unit}^T`) with
//! zero dependence on primal box bounds. Whenever a candidate active set is certified infeasible
//! (via Tier-1 Cholesky, Tier-1 MGS-QR, or Tier-2 unwhitened QR/saddle), [`FarkasClauseCache`]
//! solves a `k x k` active Gram system for a candidate vector `z`, independently verifies
//! `-z^T d_unit(theta) >= kappa > 1e-11` across `[-1, 1]^{p_eff}` in `f64` with directed rounding
//! and whitening-conditioning guards, derives conservative lower-bound margins `(s_mu, s_lam)`,
//! and commits the resulting clause.
//!
//! Clause storage scales smoothly across `m = 1..=65,534` inequalities via two unified backends:
//! - [`BitMaskStore<W>`] (`m <= 512`, monomorphized for `W = 1, 2, 4, 8`): L1 unit/2-literal
//!   bitmasks with cold per-literal margin sidecars, plus L2 64-byte-aligned 4-wide SIMD clause
//!   buckets (`WordBucket4<W>`) with [`ClauseMeta4`] sidecars and complete two-watch placement.
//!   `W = 1, 2` keep zero-indirection inline tables; `W = 4, 8` box per-bit tables off the stack.
//! - [`SparseClauseStore`] (`513 <= m <= 65,534`): two-watch sparse literal buckets with 64-bit
//!   folded Bloom signatures (`sig_n`) and compacting positive-literal pools (`pos_pool`)
//!   supporting both infeasibility pruning and complete unit-propagation screening.
//!
//! # Primary Types & Entry Points
//! - [`ClauseMask`], [`ClauseRecord`], & [`SharedClauseHub`]: Cross-worker clause broadcast hub
//!   backed by `RwLock` and an `AtomicUsize` `published_len` hint for lock-free steady-state sync.
//! - [`Tier1TriFactor`]: Active Gram triangular factor (`Cholesky` `L` or `MgsQr` `R`).
//! - [`FarkasClauseCache`]: Worker-local clause store providing `is_cand_infeasible`,
//!   `screen_implied_redundant`, `learn_from_kkt_farkas`, `learn_from_const_row`,
//!   and `learn_from_tier2_farkas`.

use std::ops::{Index, IndexMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

use empqp_core::cpu::fmadd;
#[cfg(target_arch = "x86_64")]
use empqp_core::cpu::CpuTier;
use empqp_core::linalg::cholesky_solve_in_place;
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::kkt::{RowKind, Tier1TriFactor};

const MAX_CLAUSES: usize = 8192;
const MAX_PENDING_PUBLISH: usize = 64;
const MAX_PER_WATCH: usize = 128;
const MAX_NEG_LITERALS: u32 = 16;
const MAX_NEG_LITS_USIZE: usize = MAX_NEG_LITERALS as usize;
const MAX_NEG_LITERALS_SPARSE: u32 = 16;
const MAX_NEG_LITS_SPARSE_USIZE: usize = MAX_NEG_LITERALS_SPARSE as usize;
const LONG_CLAUSE_NEG_CUTOFF: u32 = 8;
const LONG_CLAUSE_MAX_CLAUSES: usize = 2048;
const LONG_CLAUSE_MAX_PER_WATCH: usize = 32;
const MAX_PROP_AUX_NEG: u32 = 8;
const MAX_PROP_AUX_POS: u32 = 40;
const MAX_M_INEQ: usize = 65_534;
const SEEN_Z_CAP: usize = 1024;
const SEEN_Z_MASK: usize = SEEN_Z_CAP - 1;
const CERT_TOL: f64 = 1e-11;
const AUX_SMALL_N: u16 = u16::MAX - 1;
const AUX_NONE: u16 = u16::MAX;

/// Representation of `(N, P)` literal sets across `m = 1..=65,534` (zero heap alloc for `m <= 256`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ClauseMask {
    W1([u64; 1], [u64; 1]),
    W2([u64; 2], [u64; 2]),
    W4([u64; 4], [u64; 4]),
    W8(Box<([u64; 8], [u64; 8])>),
    Sparse {
        neg: [u16; MAX_NEG_LITS_SPARSE_USIZE],
        n_neg: u8,
        sig_n: u64,
        pos: Box<[u16]>,
    },
}

impl ClauseMask {
    #[inline]
    fn n_neg(&self) -> u32 {
        match self {
            Self::W1(n, _) => n[0].count_ones(),
            Self::W2(n, _) => n.iter().map(|w| w.count_ones()).sum(),
            Self::W4(n, _) => n.iter().map(|w| w.count_ones()).sum(),
            Self::W8(b) => b.0.iter().map(|w| w.count_ones()).sum(),
            Self::Sparse { n_neg, .. } => *n_neg as u32,
        }
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        match self {
            Self::W1(_, _) | Self::W2(_, _) | Self::W4(_, _) => 0,
            Self::W8(_) => std::mem::size_of::<([u64; 8], [u64; 8])>(),
            Self::Sparse { pos, .. } => pos.len() * std::mem::size_of::<u16>(),
        }
    }

    #[inline]
    fn subsumes(&self, other: &Self) -> bool {
        fn words_sub(en: &[u64], ep: &[u64], rn: &[u64], rp: &[u64]) -> bool {
            (0..en.len()).fold(0u64, |d, w| d | (en[w] & !rn[w]) | (ep[w] & !rp[w])) == 0
        }
        match (self, other) {
            (Self::W1(en, ep), Self::W1(rn, rp)) => words_sub(en, ep, rn, rp),
            (Self::W2(en, ep), Self::W2(rn, rp)) => words_sub(en, ep, rn, rp),
            (Self::W4(en, ep), Self::W4(rn, rp)) => words_sub(en, ep, rn, rp),
            (Self::W8(e), Self::W8(r)) => words_sub(&e.0, &e.1, &r.0, &r.1),
            (
                Self::Sparse {
                    neg: en,
                    n_neg: enn,
                    sig_n: esig,
                    pos: ep,
                },
                Self::Sparse {
                    neg: rn,
                    n_neg: rnn,
                    sig_n: rsig,
                    pos: rp,
                },
            ) => {
                let (enn, rnn) = (*enn as usize, *rnn as usize);
                enn <= MAX_NEG_LITS_SPARSE_USIZE
                    && rnn <= MAX_NEG_LITS_SPARSE_USIZE
                    && (esig & !rsig) == 0
                    && enn <= rnn
                    && ep.len() <= rp.len()
                    && is_sorted_subset(&en[..enn], &rn[..rnn])
                    && is_sorted_subset(ep, rp)
            }
            _ => false,
        }
    }
}

/// Certified complementarity clause over `m = 1..=65,534` inequality constraints.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ClauseRecord {
    pub mask: ClauseMask,
    pub s_mu: f32,
    pub s_lam: f32,
}

#[inline]
fn is_sorted_subset(sub: &[u16], sup: &[u16]) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let mut j = 0usize;
    for &x in sub {
        while j < sup.len() && sup[j] < x {
            j += 1;
        }
        if j >= sup.len() || sup[j] != x {
            return false;
        }
        j += 1;
    }
    true
}

#[inline]
fn is_strictly_sorted_below(lits: &[u16], m_ineq: usize) -> bool {
    let mut prev: Option<u16> = None;
    for &x in lits {
        if (x as usize) >= m_ineq || prev.is_some_and(|p| x <= p) {
            return false;
        }
        prev = Some(x);
    }
    true
}

#[inline]
fn upsert_pair_margin(list: &mut Vec<(u16, f32)>, other: u16, s_lo: f32) {
    if !(s_lo > 0.0 && s_lo.is_finite()) {
        return;
    }
    for entry in list.iter_mut() {
        if entry.0 == other {
            entry.1 = entry.1.max(s_lo);
            return;
        }
    }
    list.push((other, s_lo));
}

#[inline]
fn lookup_pair_margin(list: &[(u16, f32)], other: u16) -> f32 {
    list.iter()
        .find(|&&(k, _)| k == other)
        .map_or(0.0, |&(_, s)| s)
}

/// 64-byte-aligned 4-wide multi-word clause block (`nm` and `pm` masks).
/// Unused lanes MUST hold `u64::MAX` in ALL `W` words so empty lanes never trigger.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug)]
struct WordBucket4<const W: usize> {
    nm: [[u64; 4]; W],
    pm: [[u64; 4]; W],
}

const _: () = assert!(std::mem::size_of::<WordBucket4<1>>() == 64);
const _: () = assert!(std::mem::align_of::<WordBucket4<1>>() == 64);
const _: () = assert!(std::mem::size_of::<WordBucket4<2>>() == 128);
const _: () = assert!(std::mem::align_of::<WordBucket4<2>>() == 64);
const _: () = assert!(std::mem::size_of::<WordBucket4<4>>() == 256);
const _: () = assert!(std::mem::align_of::<WordBucket4<4>>() == 64);
const _: () = assert!(std::mem::size_of::<WordBucket4<8>>() == 512);
const _: () = assert!(std::mem::align_of::<WordBucket4<8>>() == 64);

impl<const W: usize> WordBucket4<W> {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            nm: [[u64::MAX; 4]; W],
            pm: [[u64::MAX; 4]; W],
        }
    }

    #[inline(always)]
    fn get_lane(&self, lane: usize) -> (FixedMask<W>, FixedMask<W>) {
        let (mut nm, mut pm) = ([0u64; W], [0u64; W]);
        for w in 0..W {
            nm[w] = self.nm[w][lane];
            pm[w] = self.pm[w][lane];
        }
        (FixedMask(nm), FixedMask(pm))
    }

    #[inline(always)]
    fn set_lane(&mut self, lane: usize, nm: FixedMask<W>, pm: FixedMask<W>) {
        for w in 0..W {
            self.nm[w][lane] = nm.0[w];
            self.pm[w][lane] = pm.0[w];
        }
    }

    #[inline(always)]
    fn clear_lane(&mut self, lane: usize) {
        for w in 0..W {
            self.nm[w][lane] = u64::MAX;
            self.pm[w][lane] = u64::MAX;
        }
    }
}

/// 32-byte-aligned sidecar margins for [`WordBucket4`], read only on unit-propagation hits.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug)]
struct ClauseMeta4 {
    s_mu: [f32; 4],
    s_lam: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ClauseMeta4>() == 32);
const _: () = assert!(std::mem::align_of::<ClauseMeta4>() == 32);

impl ClauseMeta4 {
    #[inline(always)]
    const fn zero() -> Self {
        Self {
            s_mu: [0.0; 4],
            s_lam: [0.0; 4],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_infeas_avx2<const W: usize>(buckets: &[WordBucket4<W>], a: [u64; W]) -> bool {
    use core::arch::x86_64::*;
    let vzero = _mm256_setzero_si256();
    let ptr = buckets.as_ptr();
    let len = buckets.len();
    if W == 1 {
        let va0 = _mm256_set1_epi64x(a[0] as i64);
        let mut i = 0usize;
        while i + 2 <= len {
            let p0 = ptr.add(i);
            let p1 = ptr.add(i + 1);
            let vn0 = _mm256_load_si256((*p0).nm[0].as_ptr() as *const __m256i);
            let vp0 = _mm256_load_si256((*p0).pm[0].as_ptr() as *const __m256i);
            let bad0 = _mm256_or_si256(_mm256_andnot_si256(va0, vn0), _mm256_and_si256(vp0, va0));
            let eq0 = _mm256_cmpeq_epi64(bad0, vzero);

            let vn1 = _mm256_load_si256((*p1).nm[0].as_ptr() as *const __m256i);
            let vp1 = _mm256_load_si256((*p1).pm[0].as_ptr() as *const __m256i);
            let bad1 = _mm256_or_si256(_mm256_andnot_si256(va0, vn1), _mm256_and_si256(vp1, va0));
            let eq1 = _mm256_cmpeq_epi64(bad1, vzero);

            let any_eq = _mm256_or_si256(eq0, eq1);
            if _mm256_movemask_pd(_mm256_castsi256_pd(any_eq)) != 0 {
                return true;
            }
            i += 2;
        }
        if i < len {
            let p0 = ptr.add(i);
            let vn0 = _mm256_load_si256((*p0).nm[0].as_ptr() as *const __m256i);
            let vp0 = _mm256_load_si256((*p0).pm[0].as_ptr() as *const __m256i);
            let bad0 = _mm256_or_si256(_mm256_andnot_si256(va0, vn0), _mm256_and_si256(vp0, va0));
            let eq0 = _mm256_cmpeq_epi64(bad0, vzero);
            if _mm256_movemask_pd(_mm256_castsi256_pd(eq0)) != 0 {
                return true;
            }
        }
        return false;
    }

    let mut va = [vzero; W];
    let mut w = 0usize;
    while w < W {
        va[w] = _mm256_set1_epi64x(a[w] as i64);
        w += 1;
    }
    let mut p = ptr;
    let end = ptr.add(len);
    while p < end {
        let vn0 = _mm256_load_si256((*p).nm[0].as_ptr() as *const __m256i);
        let vp0 = _mm256_load_si256((*p).pm[0].as_ptr() as *const __m256i);
        let mut bad = _mm256_or_si256(
            _mm256_andnot_si256(va[0], vn0),
            _mm256_and_si256(vp0, va[0]),
        );
        if _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(bad, vzero))) != 0 {
            let mut ww = 1usize;
            while ww < W {
                let vn = _mm256_load_si256((*p).nm[ww].as_ptr() as *const __m256i);
                let vp = _mm256_load_si256((*p).pm[ww].as_ptr() as *const __m256i);
                let bw = _mm256_or_si256(
                    _mm256_andnot_si256(va[ww], vn),
                    _mm256_and_si256(vp, va[ww]),
                );
                bad = _mm256_or_si256(bad, bw);
                ww += 1;
            }
            let eq0 = _mm256_cmpeq_epi64(bad, vzero);
            if _mm256_movemask_pd(_mm256_castsi256_pd(eq0)) != 0 {
                return true;
            }
        }
        p = p.add(1);
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_subsuming_lane_avx2<const W: usize>(
    buckets: &[WordBucket4<W>],
    len: usize,
    nm: [u64; W],
    pm: [u64; W],
) -> Option<usize> {
    use core::arch::x86_64::*;
    let vzero = _mm256_setzero_si256();
    let mut vnm = [vzero; W];
    let mut vpm = [vzero; W];
    let mut w = 0usize;
    while w < W {
        vnm[w] = _mm256_set1_epi64x(nm[w] as i64);
        vpm[w] = _mm256_set1_epi64x(pm[w] as i64);
        w += 1;
    }
    let n_bkt = buckets.len();
    let ptr = buckets.as_ptr();
    let mut bi = 0usize;
    while bi < n_bkt {
        let bp = ptr.add(bi);
        let en0 = _mm256_load_si256((*bp).nm[0].as_ptr() as *const __m256i);
        let ep0 = _mm256_load_si256((*bp).pm[0].as_ptr() as *const __m256i);
        let mut bad = _mm256_or_si256(
            _mm256_andnot_si256(vnm[0], en0),
            _mm256_andnot_si256(vpm[0], ep0),
        );
        let mut mask =
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(bad, vzero))) as u32;
        if mask != 0 {
            if W > 1 {
                let mut ww = 1usize;
                while ww < W {
                    let en = _mm256_load_si256((*bp).nm[ww].as_ptr() as *const __m256i);
                    let ep = _mm256_load_si256((*bp).pm[ww].as_ptr() as *const __m256i);
                    let bw = _mm256_or_si256(
                        _mm256_andnot_si256(vnm[ww], en),
                        _mm256_andnot_si256(vpm[ww], ep),
                    );
                    bad = _mm256_or_si256(bad, bw);
                    ww += 1;
                }
                mask =
                    _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(bad, vzero))) as u32;
            }
            if mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                let idx = (bi << 2) + lane;
                if idx < len {
                    return Some(idx);
                }
            }
        }
        bi += 1;
    }
    None
}

#[inline]
fn sorted_slices_overlap(a: &[u16], b: &[u16]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            return true;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

#[inline]
fn find_subsuming_lane_dispatch<const W: usize>(
    use_avx2: bool,
    list: &BucketList<W>,
    nm: FixedMask<W>,
    pm: FixedMask<W>,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && !list.buckets.is_empty() {
        // SAFETY: `use_avx2` is true only when `CpuTier::active() >= CpuTier::Avx2Fma`.
        return unsafe { find_subsuming_lane_avx2::<W>(&list.buckets, list.len, nm.0, pm.0) };
    }
    let _ = use_avx2;
    for idx in 0..list.len {
        let (bidx, lane) = (idx >> 2, idx & 3);
        let (ex_nm, ex_pm) = list.buckets[bidx].get_lane(lane);
        if ex_nm.andnot(nm).bitor(ex_pm.andnot(pm)).is_zero() {
            return Some(idx);
        }
    }
    None
}

#[inline]
fn scan_infeas_dispatch<const W: usize>(
    use_avx2: bool,
    buckets: &[WordBucket4<W>],
    a: [u64; W],
) -> bool {
    if buckets.is_empty() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: `use_avx2` is true only when `CpuTier::active() >= CpuTier::Avx2Fma`.
        return unsafe { scan_infeas_avx2::<W>(buckets, a) };
    }
    let _ = use_avx2;
    scan_infeas_scalar::<W>(buckets, a)
}

#[inline]
fn scan_unit_prop_dispatch<const W: usize>(
    use_avx2: bool,
    list: &BucketList<W>,
    a: [u64; W],
    m_ineq: usize,
    mu_s_lo: &mut [f32],
    lam_s_lo: &mut [f32],
) -> bool {
    if list.buckets.is_empty() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: `use_avx2` is true only when `CpuTier::active() >= CpuTier::Avx2Fma`.
        return unsafe {
            scan_unit_prop_avx2::<W>(&list.buckets, &list.metas, a, m_ineq, mu_s_lo, lam_s_lo)
        };
    }
    let _ = use_avx2;
    scan_unit_prop_scalar::<W>(&list.buckets, &list.metas, a, m_ineq, mu_s_lo, lam_s_lo)
}

#[cfg_attr(target_arch = "x86_64", cold, inline(never))]
fn scan_infeas_scalar<const W: usize>(buckets: &[WordBucket4<W>], a: [u64; W]) -> bool {
    let mut na = [0u64; W];
    for w in 0..W {
        na[w] = !a[w];
    }
    for b in buckets {
        'lane: for lane in 0..4 {
            for w in 0..W {
                if ((b.nm[w][lane] & na[w]) | (b.pm[w][lane] & a[w])) != 0 {
                    continue 'lane;
                }
            }
            return true;
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_unit_prop_avx2<const W: usize>(
    buckets: &[WordBucket4<W>],
    metas: &[ClauseMeta4],
    a: [u64; W],
    m_ineq: usize,
    mu_s_lo: &mut [f32],
    lam_s_lo: &mut [f32],
) -> bool {
    use core::arch::x86_64::*;
    debug_assert_eq!(buckets.len(), metas.len());
    debug_assert!(mu_s_lo.len() >= m_ineq && lam_s_lo.len() >= m_ineq);
    let vzero = _mm256_setzero_si256();
    let vone = _mm256_set1_epi64x(1);
    let mut va = [vzero; W];
    let mut w = 0usize;
    while w < W {
        va[w] = _mm256_set1_epi64x(a[w] as i64);
        w += 1;
    }
    let (n, b_ptr, m_ptr) = (buckets.len(), buckets.as_ptr(), metas.as_ptr());
    let mut any_hit = false;
    let mut bi = 0usize;
    while bi < n {
        let bp = b_ptr.add(bi);
        let vn0 = _mm256_load_si256((*bp).nm[0].as_ptr() as *const __m256i);
        let vp0 = _mm256_load_si256((*bp).pm[0].as_ptr() as *const __m256i);
        let bad0 = _mm256_or_si256(
            _mm256_andnot_si256(va[0], vn0),
            _mm256_and_si256(vp0, va[0]),
        );
        let mut all_zero = _mm256_cmpeq_epi64(bad0, vzero);
        let cl0 = _mm256_and_si256(bad0, _mm256_sub_epi64(bad0, vone));
        let mut exactly_one = _mm256_andnot_si256(all_zero, _mm256_cmpeq_epi64(cl0, vzero));

        let mut ww = 1usize;
        while ww < W {
            let vn = _mm256_load_si256((*bp).nm[ww].as_ptr() as *const __m256i);
            let vp = _mm256_load_si256((*bp).pm[ww].as_ptr() as *const __m256i);
            let bw = _mm256_or_si256(
                _mm256_andnot_si256(va[ww], vn),
                _mm256_and_si256(vp, va[ww]),
            );
            let z_w = _mm256_cmpeq_epi64(bw, vzero);
            let cl_w = _mm256_and_si256(bw, _mm256_sub_epi64(bw, vone));
            let u_w = _mm256_andnot_si256(z_w, _mm256_cmpeq_epi64(cl_w, vzero));
            exactly_one = _mm256_or_si256(
                _mm256_and_si256(exactly_one, z_w),
                _mm256_and_si256(all_zero, u_w),
            );
            all_zero = _mm256_and_si256(all_zero, z_w);
            ww += 1;
        }

        let mut mask = _mm256_movemask_pd(_mm256_castsi256_pd(exactly_one)) as u32;
        if mask != 0 {
            let mp = &*m_ptr.add(bi);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let mut hw = 0usize;
                while hw < W {
                    let bw = ((*bp).nm[hw][lane] & !a[hw]) | ((*bp).pm[hw][lane] & a[hw]);
                    if bw != 0 {
                        let tz = bw.trailing_zeros() as usize;
                        let bit = (hw << 6) + tz;
                        debug_assert!(bit < m_ineq);
                        if ((a[hw] >> tz) & 1) == 0 {
                            let s = mp.s_mu[lane];
                            if s > mu_s_lo[bit] {
                                mu_s_lo[bit] = s;
                                any_hit = true;
                            }
                        } else {
                            let s = mp.s_lam[lane];
                            if s > lam_s_lo[bit] {
                                lam_s_lo[bit] = s;
                                any_hit = true;
                            }
                        }
                        break;
                    }
                    hw += 1;
                }
            }
        }
        bi += 1;
    }
    any_hit
}

#[cfg_attr(target_arch = "x86_64", cold, inline(never))]
fn scan_unit_prop_scalar<const W: usize>(
    buckets: &[WordBucket4<W>],
    metas: &[ClauseMeta4],
    a: [u64; W],
    m_ineq: usize,
    mu_s_lo: &mut [f32],
    lam_s_lo: &mut [f32],
) -> bool {
    debug_assert_eq!(buckets.len(), metas.len());
    debug_assert!(mu_s_lo.len() >= m_ineq && lam_s_lo.len() >= m_ineq);
    let mut na = [0u64; W];
    for w in 0..W {
        na[w] = !a[w];
    }
    let mut any_hit = false;
    for (b, m) in buckets.iter().zip(metas.iter()) {
        'lane: for lane in 0..4 {
            let (mut hit_word, mut hit_bad) = (usize::MAX, 0u64);
            for w in 0..W {
                let bw = (b.nm[w][lane] & na[w]) | (b.pm[w][lane] & a[w]);
                if bw != 0 {
                    if hit_word != usize::MAX || (bw & bw.wrapping_sub(1)) != 0 {
                        continue 'lane;
                    }
                    hit_word = w;
                    hit_bad = bw;
                }
            }
            if hit_word != usize::MAX {
                let tz = hit_bad.trailing_zeros() as usize;
                let bit = (hit_word << 6) + tz;
                debug_assert!(bit < m_ineq);
                if ((a[hit_word] >> tz) & 1) == 0 {
                    if m.s_mu[lane] > mu_s_lo[bit] {
                        mu_s_lo[bit] = m.s_mu[lane];
                        any_hit = true;
                    }
                } else if m.s_lam[lane] > lam_s_lo[bit] {
                    lam_s_lo[bit] = m.s_lam[lane];
                    any_hit = true;
                }
            }
        }
    }
    any_hit
}

/// Fixed-size inline table for `W = 1, 2` (zero extra pointer indirection).
#[derive(Clone, Debug)]
struct InlineTable<T, const N: usize>([T; N]);

impl<T, const N: usize> Index<usize> for InlineTable<T, N> {
    type Output = T;
    #[inline(always)]
    fn index(&self, idx: usize) -> &T {
        &self.0[idx]
    }
}
impl<T, const N: usize> IndexMut<usize> for InlineTable<T, N> {
    #[inline(always)]
    fn index_mut(&mut self, idx: usize) -> &mut T {
        &mut self.0[idx]
    }
}

/// Heap-allocated table for `W = 4, 8` (avoids Windows thread-stack overflow).
#[derive(Clone, Debug)]
struct BoxedTable<T>(Box<[T]>);

impl<T> Index<usize> for BoxedTable<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, idx: usize) -> &T {
        &self.0[idx]
    }
}
impl<T> IndexMut<usize> for BoxedTable<T> {
    #[inline(always)]
    fn index_mut(&mut self, idx: usize) -> &mut T {
        &mut self.0[idx]
    }
}

/// Per-bit table storage abstraction (stable GAT): inline for `m <= 128`, boxed for `m = 129..=512`.
trait BitTable<T>: Clone + std::fmt::Debug + Index<usize, Output = T> + IndexMut<usize> {
    fn from_fn(n: usize, f: impl FnMut(usize) -> T) -> Self;
    fn extra_heap_bytes(&self) -> usize;
}

impl<T: Clone + std::fmt::Debug, const N: usize> BitTable<T> for InlineTable<T, N> {
    #[inline]
    fn from_fn(n: usize, f: impl FnMut(usize) -> T) -> Self {
        debug_assert_eq!(n, N);
        Self(std::array::from_fn(f))
    }
    #[inline(always)]
    fn extra_heap_bytes(&self) -> usize {
        0
    }
}

impl<T: Clone + std::fmt::Debug> BitTable<T> for BoxedTable<T> {
    #[inline]
    fn from_fn(n: usize, f: impl FnMut(usize) -> T) -> Self {
        Self((0..n).map(f).collect::<Vec<T>>().into_boxed_slice())
    }
    #[inline(always)]
    fn extra_heap_bytes(&self) -> usize {
        self.0.len() * std::mem::size_of::<T>()
    }
}

/// Stable GAT mapping `W in {1, 2, 4, 8}` to per-bit table storage and `ClauseMask` variant.
trait MaskConfig<const W: usize> {
    type Table<T: Clone + std::fmt::Debug>: BitTable<T>;
    fn to_clause_mask(nm: [u64; W], pm: [u64; W]) -> ClauseMask;
}

struct MaskCfg;

impl MaskConfig<1> for MaskCfg {
    type Table<T: Clone + std::fmt::Debug> = InlineTable<T, 64>;
    #[inline(always)]
    fn to_clause_mask(nm: [u64; 1], pm: [u64; 1]) -> ClauseMask {
        ClauseMask::W1(nm, pm)
    }
}
impl MaskConfig<2> for MaskCfg {
    type Table<T: Clone + std::fmt::Debug> = InlineTable<T, 128>;
    #[inline(always)]
    fn to_clause_mask(nm: [u64; 2], pm: [u64; 2]) -> ClauseMask {
        ClauseMask::W2(nm, pm)
    }
}
impl MaskConfig<4> for MaskCfg {
    type Table<T: Clone + std::fmt::Debug> = BoxedTable<T>;
    #[inline(always)]
    fn to_clause_mask(nm: [u64; 4], pm: [u64; 4]) -> ClauseMask {
        ClauseMask::W4(nm, pm)
    }
}
impl MaskConfig<8> for MaskCfg {
    type Table<T: Clone + std::fmt::Debug> = BoxedTable<T>;
    #[inline(always)]
    fn to_clause_mask(nm: [u64; 8], pm: [u64; 8]) -> ClauseMask {
        ClauseMask::W8(Box::new((nm, pm)))
    }
}

/// Ascending bit-index iterator over a `W`-word bitmask (constant-folded to single `u64` for `W == 1`).
struct FixedBitIter<const W: usize> {
    words: [u64; W],
    wi: usize,
    cur: u64,
}

impl<const W: usize> Iterator for FixedBitIter<W> {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if W == 1 {
            let w = self.cur;
            if w == 0 {
                return None;
            }
            self.cur = w & (w - 1);
            return Some(w.trailing_zeros() as usize);
        }
        while self.cur == 0 {
            self.wi += 1;
            if self.wi >= W {
                return None;
            }
            self.cur = self.words[self.wi];
        }
        let tz = self.cur.trailing_zeros() as usize;
        self.cur &= self.cur - 1;
        Some((self.wi << 6) + tz)
    }
}

/// Fixed-width `W * 64`-bit mask (`W in {1, 2, 4, 8}`); `FixedMask<1>` has identical ABI to `u64`.
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct FixedMask<const W: usize>([u64; W]);

impl<const W: usize> FixedMask<W> {
    const BITS: usize = W * 64;

    #[inline(always)]
    const fn zero() -> Self {
        Self([0; W])
    }

    #[inline(always)]
    fn valid_mask(m_ineq: usize) -> Self {
        let mut out = [0u64; W];
        for w in 0..W {
            let base = w << 6;
            if m_ineq >= base + 64 {
                out[w] = u64::MAX;
            } else if m_ineq > base {
                out[w] = (1u64 << (m_ineq - base)) - 1;
            }
        }
        Self(out)
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        if W == 1 {
            return self.0[0] == 0;
        }
        let mut acc = 0u64;
        for w in 0..W {
            acc |= self.0[w];
        }
        acc == 0
    }
    #[inline(always)]
    fn bit(idx: usize) -> Self {
        let mut out = [0u64; W];
        if W == 1 {
            out[0] = 1u64 << (idx & 63);
        } else {
            out[idx >> 6] = 1u64 << (idx & 63);
        }
        Self(out)
    }
    #[inline(always)]
    fn set_bit(&mut self, idx: usize) {
        if W == 1 {
            self.0[0] |= 1u64 << (idx & 63);
        } else {
            self.0[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    #[inline(always)]
    fn clear_bit(&mut self, idx: usize) {
        if W == 1 {
            self.0[0] &= !(1u64 << (idx & 63));
        } else {
            self.0[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }
    #[inline(always)]
    fn test_bit(self, idx: usize) -> bool {
        if W == 1 {
            ((self.0[0] >> (idx & 63)) & 1) != 0
        } else {
            ((self.0[idx >> 6] >> (idx & 63)) & 1) != 0
        }
    }
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        let mut out = [0u64; W];
        for w in 0..W {
            out[w] = self.0[w] & rhs.0[w];
        }
        Self(out)
    }
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        let mut out = [0u64; W];
        for w in 0..W {
            out[w] = self.0[w] | rhs.0[w];
        }
        Self(out)
    }
    #[inline(always)]
    fn bitnot(self) -> Self {
        let mut out = [0u64; W];
        for w in 0..W {
            out[w] = !self.0[w];
        }
        Self(out)
    }
    #[inline(always)]
    fn andnot(self, rhs: Self) -> Self {
        let mut out = [0u64; W];
        for w in 0..W {
            out[w] = self.0[w] & !rhs.0[w];
        }
        Self(out)
    }
    #[inline(always)]
    fn intersects(self, rhs: Self) -> bool {
        if W == 1 {
            return (self.0[0] & rhs.0[0]) != 0;
        }
        let mut acc = 0u64;
        for w in 0..W {
            acc |= self.0[w] & rhs.0[w];
        }
        acc != 0
    }
    #[inline(always)]
    fn count_ones(self) -> u32 {
        if W == 1 {
            return self.0[0].count_ones();
        }
        let mut c = 0u32;
        for w in 0..W {
            c += self.0[w].count_ones();
        }
        c
    }

    #[inline(always)]
    fn first_bit(self) -> usize {
        for w in 0..W {
            if self.0[w] != 0 {
                return (w << 6) + (self.0[w].trailing_zeros() as usize);
            }
        }
        0
    }

    #[inline(always)]
    fn first_two_bits(self) -> (usize, usize) {
        let mut first = usize::MAX;
        for w in 0..W {
            let mut x = self.0[w];
            if x != 0 {
                if first == usize::MAX {
                    first = (w << 6) + (x.trailing_zeros() as usize);
                    x &= x - 1;
                    if x != 0 {
                        return (first, (w << 6) + (x.trailing_zeros() as usize));
                    }
                } else {
                    return (first, (w << 6) + (x.trailing_zeros() as usize));
                }
            }
        }
        (first, first)
    }

    #[inline(always)]
    fn mask_above(idx: usize) -> Self {
        let next = idx + 1;
        if next >= Self::BITS {
            return Self::zero();
        }
        let mut out = [0u64; W];
        let sw = next >> 6;
        out[sw] = !0u64 << (next & 63);
        for w in (sw + 1)..W {
            out[w] = u64::MAX;
        }
        Self(out)
    }

    #[inline(always)]
    fn iter_bits(self) -> FixedBitIter<W> {
        FixedBitIter {
            words: self.0,
            wi: 0,
            cur: self.0[0],
        }
    }
}

enum SubsumedOutcome {
    NotSubsumed,
    SubsumedNoChange,
    UpgradedExisting {
        aux_link: (u16, u16),
        new_mu: f32,
        new_lam: f32,
    },
}

/// Dense vector of 4-wide SIMD clause buckets paired with cold sidecar metadata and links.
#[derive(Clone, Debug)]
struct BucketList<const W: usize> {
    buckets: Vec<WordBucket4<W>>,
    metas: Vec<ClauseMeta4>,
    /// Primary buckets: `(aux_bucket_id, aux_lane_idx)`. Auxiliary buckets: `(prim_w0, prim_idx)`.
    links: Vec<(u16, u16)>,
    len: usize,
}

impl<const W: usize> Default for BucketList<W> {
    #[inline]
    fn default() -> Self {
        Self {
            buckets: Vec::new(),
            metas: Vec::new(),
            links: Vec::new(),
            len: 0,
        }
    }
}

impl<const W: usize> BucketList<W> {
    #[inline]
    fn memory_bytes(&self) -> usize {
        self.buckets.capacity() * std::mem::size_of::<WordBucket4<W>>()
            + self.metas.capacity() * std::mem::size_of::<ClauseMeta4>()
            + self.links.capacity() * std::mem::size_of::<(u16, u16)>()
    }

    #[inline]
    fn push(
        &mut self,
        nm: FixedMask<W>,
        pm: FixedMask<W>,
        s_mu: f32,
        s_lam: f32,
        link: (u16, u16),
    ) -> usize {
        let idx = self.len;
        let (bidx, lane) = (idx >> 2, idx & 3);
        if lane == 0 {
            self.buckets.push(WordBucket4::empty());
            self.metas.push(ClauseMeta4::zero());
        }
        self.buckets[bidx].set_lane(lane, nm, pm);
        self.metas[bidx].s_mu[lane] = s_mu;
        self.metas[bidx].s_lam[lane] = s_lam;
        self.links.push(link);
        self.len = idx + 1;
        idx
    }

    #[inline]
    fn overwrite(
        &mut self,
        idx: usize,
        nm: FixedMask<W>,
        pm: FixedMask<W>,
        s_mu: f32,
        s_lam: f32,
        link: (u16, u16),
    ) {
        let (bidx, lane) = (idx >> 2, idx & 3);
        self.buckets[bidx].set_lane(lane, nm, pm);
        self.metas[bidx].s_mu[lane] = s_mu;
        self.metas[bidx].s_lam[lane] = s_lam;
        self.links[idx] = link;
    }

    #[inline]
    fn upgrade_margin(&mut self, idx: usize, s_mu: f32, s_lam: f32) {
        let (bidx, lane) = (idx >> 2, idx & 3);
        self.metas[bidx].s_mu[lane] = self.metas[bidx].s_mu[lane].max(s_mu);
        self.metas[bidx].s_lam[lane] = self.metas[bidx].s_lam[lane].max(s_lam);
    }
}

/// Unified two-level bitmask clause store covering `m <= 64, 128, 256, 512` (`W = 1, 2, 4, 8`).
#[derive(Clone, Debug)]
struct BitMaskStore<const W: usize>
where
    MaskCfg: MaskConfig<W>,
{
    use_avx2: bool,
    m_ineq: usize,
    valid_mask: FixedMask<W>,
    n_clauses: usize,
    l2_count: usize,
    unit_infeas_act: FixedMask<W>,
    unit_infeas_inact: FixedMask<W>,
    unit_s_mu: <MaskCfg as MaskConfig<W>>::Table<f32>,
    unit_s_lam: <MaskCfg as MaskConfig<W>>::Table<f32>,
    aa_nonempty: FixedMask<W>,
    ai_nonempty: FixedMask<W>,
    ia_nonempty: FixedMask<W>,
    ii_nonempty: FixedMask<W>,
    aa_mask: <MaskCfg as MaskConfig<W>>::Table<FixedMask<W>>,
    ai_mask: <MaskCfg as MaskConfig<W>>::Table<FixedMask<W>>,
    ia_mask: <MaskCfg as MaskConfig<W>>::Table<FixedMask<W>>,
    ii_mask: <MaskCfg as MaskConfig<W>>::Table<FixedMask<W>>,
    aa_margins: <MaskCfg as MaskConfig<W>>::Table<Vec<(u16, f32)>>,
    ai_margins: <MaskCfg as MaskConfig<W>>::Table<Vec<(u16, f32)>>,
    ia_margins: <MaskCfg as MaskConfig<W>>::Table<Vec<(u16, f32)>>,
    ii_margins: <MaskCfg as MaskConfig<W>>::Table<Vec<(u16, f32)>>,
    infeas_bkt_nonempty: FixedMask<W>,
    infeas_prop_nonempty: FixedMask<W>,
    prop_aux_nonempty: FixedMask<W>,
    bucket_max_neg: <MaskCfg as MaskConfig<W>>::Table<u8>,
    bucket_min_neg: <MaskCfg as MaskConfig<W>>::Table<u8>,
    infeas_buckets: <MaskCfg as MaskConfig<W>>::Table<BucketList<W>>,
    prop_aux_buckets: <MaskCfg as MaskConfig<W>>::Table<BucketList<W>>,
    prop_small_n_buckets: BucketList<W>,
    no_n_buckets: BucketList<W>,
}

impl<const W: usize> BitMaskStore<W>
where
    MaskCfg: MaskConfig<W>,
{
    const BITS: usize = W * 64;

    fn new(m_ineq: usize) -> Self {
        debug_assert!(m_ineq <= Self::BITS);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = CpuTier::active() >= CpuTier::Avx2Fma;
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        let b = Self::BITS;
        Self {
            use_avx2,
            m_ineq,
            valid_mask: FixedMask::valid_mask(m_ineq),
            n_clauses: 0,
            l2_count: 0,
            unit_infeas_act: FixedMask::zero(),
            unit_infeas_inact: FixedMask::zero(),
            unit_s_mu: BitTable::from_fn(b, |_| 0.0),
            unit_s_lam: BitTable::from_fn(b, |_| 0.0),
            aa_nonempty: FixedMask::zero(),
            ai_nonempty: FixedMask::zero(),
            ia_nonempty: FixedMask::zero(),
            ii_nonempty: FixedMask::zero(),
            aa_mask: BitTable::from_fn(b, |_| FixedMask::zero()),
            ai_mask: BitTable::from_fn(b, |_| FixedMask::zero()),
            ia_mask: BitTable::from_fn(b, |_| FixedMask::zero()),
            ii_mask: BitTable::from_fn(b, |_| FixedMask::zero()),
            aa_margins: BitTable::from_fn(b, |_| Vec::new()),
            ai_margins: BitTable::from_fn(b, |_| Vec::new()),
            ia_margins: BitTable::from_fn(b, |_| Vec::new()),
            ii_margins: BitTable::from_fn(b, |_| Vec::new()),
            infeas_bkt_nonempty: FixedMask::zero(),
            infeas_prop_nonempty: FixedMask::zero(),
            prop_aux_nonempty: FixedMask::zero(),
            bucket_max_neg: BitTable::from_fn(b, |_| 0),
            bucket_min_neg: BitTable::from_fn(b, |_| u8::MAX),
            infeas_buckets: BitTable::from_fn(b, |_| BucketList::default()),
            prop_aux_buckets: BitTable::from_fn(b, |_| BucketList::default()),
            prop_small_n_buckets: BucketList::default(),
            no_n_buckets: BucketList::default(),
        }
    }

    fn memory_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>()
            + self.unit_s_mu.extra_heap_bytes()
            + self.unit_s_lam.extra_heap_bytes()
            + self.aa_mask.extra_heap_bytes()
            + self.ai_mask.extra_heap_bytes()
            + self.ia_mask.extra_heap_bytes()
            + self.ii_mask.extra_heap_bytes()
            + self.aa_margins.extra_heap_bytes()
            + self.ai_margins.extra_heap_bytes()
            + self.ia_margins.extra_heap_bytes()
            + self.ii_margins.extra_heap_bytes()
            + self.bucket_max_neg.extra_heap_bytes()
            + self.bucket_min_neg.extra_heap_bytes()
            + self.infeas_buckets.extra_heap_bytes()
            + self.prop_aux_buckets.extra_heap_bytes()
            + self.prop_small_n_buckets.memory_bytes()
            + self.no_n_buckets.memory_bytes();
        for i in 0..Self::BITS {
            bytes += (self.aa_margins[i].capacity()
                + self.ai_margins[i].capacity()
                + self.ia_margins[i].capacity()
                + self.ii_margins[i].capacity())
                * std::mem::size_of::<(u16, f32)>()
                + self.infeas_buckets[i].memory_bytes()
                + self.prop_aux_buckets[i].memory_bytes();
        }
        bytes
    }

    #[inline]
    fn can_accept_lits(&self, neg_lits: &[u16]) -> bool {
        let n_neg = neg_lits.len() as u32;
        if n_neg >= 2 {
            let nm = FixedMask(lits_to_words::<W>(neg_lits));
            let n_dist = nm.count_ones();
            // L1 negative-literal subsumption early-out BEFORE `certify_and_commit_z`:
            // - `n_dist >= 2` guarantees `n_lits >= 2`, preserving unit (`n_lits == 1`) margin upgrades;
            // - `n_dist >= 3` guarantees `n_neg != 2`, preserving `n_neg == 2 && n_pos == 0` margin upgrades.
            if n_dist >= 2 && self.unit_infeas_act.intersects(nm) {
                return false;
            }
            if n_dist >= 3 {
                for i in nm.bitand(self.aa_nonempty).iter_bits() {
                    if self.aa_mask[i].intersects(nm) {
                        return false;
                    }
                }
            }
        }
        if n_neg <= 2 {
            return true;
        }
        let (max_c, max_w) = if n_neg > LONG_CLAUSE_NEG_CUTOFF {
            (LONG_CLAUSE_MAX_CLAUSES, LONG_CLAUSE_MAX_PER_WATCH)
        } else {
            (MAX_CLAUSES, MAX_PER_WATCH)
        };
        if self.l2_count < max_c
            && neg_lits
                .iter()
                .any(|&u| self.infeas_buckets[u as usize].len < max_w)
        {
            return true;
        }
        neg_lits.iter().any(|&u| {
            let ui = u as usize;
            self.infeas_buckets[ui].len > 0 && self.bucket_max_neg[ui] > (n_neg as u8)
        })
    }

    #[inline]
    fn is_saturated_for_active(&self, active_ineq: &[usize]) -> (bool, bool) {
        let (max_c, max_w) = if active_ineq.len() > LONG_CLAUSE_NEG_CUTOFF as usize {
            (LONG_CLAUSE_MAX_CLAUSES, LONG_CLAUSE_MAX_PER_WATCH)
        } else {
            (MAX_CLAUSES, MAX_PER_WATCH)
        };
        let has_open_slot = self.l2_count < max_c
            && active_ineq
                .iter()
                .any(|&u| u < self.m_ineq && self.infeas_buckets[u].len < max_w);
        if has_open_slot {
            return (false, false);
        }
        let can_evict_l2 = active_ineq.iter().any(|&u| {
            u < self.m_ineq && self.infeas_buckets[u].len > 0 && self.bucket_max_neg[u] > 2
        });
        (true, !can_evict_l2)
    }

    fn check_subsumed_in_list(
        list: &mut BucketList<W>,
        use_avx2: bool,
        nm: FixedMask<W>,
        pm: FixedMask<W>,
        s_mu: f32,
        s_lam: f32,
    ) -> SubsumedOutcome {
        let hit_idx = find_subsuming_lane_dispatch::<W>(use_avx2, list, nm, pm);
        if let Some(idx) = hit_idx {
            let (bidx, lane) = (idx >> 2, idx & 3);
            let (ex_nm, ex_pm) = list.buckets[bidx].get_lane(lane);
            if ex_nm == nm && ex_pm == pm {
                let (old_mu, old_lam) = (list.metas[bidx].s_mu[lane], list.metas[bidx].s_lam[lane]);
                if s_mu > old_mu || s_lam > old_lam {
                    let (new_mu, new_lam) = (old_mu.max(s_mu), old_lam.max(s_lam));
                    list.metas[bidx].s_mu[lane] = new_mu;
                    list.metas[bidx].s_lam[lane] = new_lam;
                    return SubsumedOutcome::UpgradedExisting {
                        aux_link: list.links[idx],
                        new_mu,
                        new_lam,
                    };
                }
            }
            return SubsumedOutcome::SubsumedNoChange;
        }
        SubsumedOutcome::NotSubsumed
    }

    fn apply_aux_margin_upgrade(&mut self, (aux_bkt, aux_idx): (u16, u16), s_mu: f32, s_lam: f32) {
        if (aux_bkt as usize) < Self::BITS {
            self.prop_aux_buckets[aux_bkt as usize].upgrade_margin(aux_idx as usize, s_mu, s_lam);
        } else if aux_bkt == AUX_SMALL_N {
            self.prop_small_n_buckets
                .upgrade_margin(aux_idx as usize, s_mu, s_lam);
        }
    }

    fn remove_aux_entry(&mut self, (aux_bkt, aux_idx_u16): (u16, u16)) {
        if aux_bkt == AUX_NONE {
            return;
        }
        let aux_idx = aux_idx_u16 as usize;
        let moved_primary = {
            let aux_list = if (aux_bkt as usize) < Self::BITS {
                &mut self.prop_aux_buckets[aux_bkt as usize]
            } else {
                &mut self.prop_small_n_buckets
            };
            debug_assert!(aux_idx < aux_list.len);
            let last_idx = aux_list.len - 1;
            let (lb, ll) = (last_idx >> 2, last_idx & 3);
            let moved = if aux_idx != last_idx {
                let (ab, al) = (aux_idx >> 2, aux_idx & 3);
                let (lnm, lpm) = aux_list.buckets[lb].get_lane(ll);
                aux_list.buckets[ab].set_lane(al, lnm, lpm);
                aux_list.metas[ab].s_mu[al] = aux_list.metas[lb].s_mu[ll];
                aux_list.metas[ab].s_lam[al] = aux_list.metas[lb].s_lam[ll];
                let moved_link = aux_list.links[last_idx];
                aux_list.links[aux_idx] = moved_link;
                Some(moved_link)
            } else {
                None
            };
            // CRITICAL: clear ALL W words of the vacated lane to `u64::MAX`.
            aux_list.buckets[lb].clear_lane(ll);
            aux_list.metas[lb].s_mu[ll] = 0.0;
            aux_list.metas[lb].s_lam[ll] = 0.0;
            aux_list.links.pop();
            aux_list.len = last_idx;
            if ll == 0 {
                aux_list.buckets.pop();
                aux_list.metas.pop();
            }
            if (aux_bkt as usize) < Self::BITS && aux_list.len == 0 {
                self.prop_aux_nonempty.clear_bit(aux_bkt as usize);
            }
            moved
        };
        if let Some((pw, pidx)) = moved_primary {
            self.infeas_buckets[pw as usize].links[pidx as usize].1 = aux_idx_u16;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_aux_for_primary(
        &mut self,
        w0: usize,
        prim_idx: usize,
        nm: FixedMask<W>,
        pm: FixedMask<W>,
        s_mu: f32,
        s_lam: f32,
        n_neg: u32,
        n_pos: u32,
    ) -> (u16, u16) {
        if n_neg > MAX_PROP_AUX_NEG || n_pos > MAX_PROP_AUX_POS {
            return (AUX_NONE, 0);
        }
        let back = (w0 as u16, prim_idx as u16);
        if n_neg >= 2 {
            let mut rem = nm;
            rem.clear_bit(w0);
            let (mut best_w1, mut best_len) = (usize::MAX, usize::MAX);
            for u in rem.iter_bits() {
                let l = self.prop_aux_buckets[u].len;
                if l < best_len {
                    best_len = l;
                    best_w1 = u;
                    if l == 0 {
                        break;
                    }
                }
            }
            let aux_idx = self.prop_aux_buckets[best_w1].push(nm, pm, s_mu, s_lam, back);
            self.prop_aux_nonempty.set_bit(best_w1);
            (best_w1 as u16, aux_idx as u16)
        } else {
            let aux_idx = self.prop_small_n_buckets.push(nm, pm, s_mu, s_lam, back);
            (AUX_SMALL_N, aux_idx as u16)
        }
    }

    fn recompute_bucket_neg_bounds(&mut self, w: usize) {
        let list = &self.infeas_buckets[w];
        let mut mx = 0u8;
        let mut mn = u8::MAX;
        let mut has_prop = false;
        for idx in 0..list.len {
            let (nm, pm) = list.buckets[idx >> 2].get_lane(idx & 3);
            let nn = nm.count_ones();
            let np = pm.count_ones();
            mx = mx.max(nn as u8);
            mn = mn.min(nn as u8);
            if nn <= MAX_PROP_AUX_NEG && np <= MAX_PROP_AUX_POS {
                has_prop = true;
            }
        }
        self.bucket_max_neg[w] = mx;
        self.bucket_min_neg[w] = mn;
        if has_prop {
            self.infeas_prop_nonempty.set_bit(w);
        } else {
            self.infeas_prop_nonempty.clear_bit(w);
        }
    }

    fn insert(
        &mut self,
        nm: FixedMask<W>,
        pm: FixedMask<W>,
        s_mu: f32,
        s_lam: f32,
        max_pos_lits: u32,
    ) -> bool {
        if !nm.andnot(self.valid_mask).is_zero() || !pm.andnot(self.valid_mask).is_zero() {
            return false;
        }
        let (n_neg, n_pos) = (nm.count_ones(), pm.count_ones());
        let n_lits = n_neg + n_pos;
        if n_neg > MAX_NEG_LITERALS || (n_pos > 0 && n_pos > max_pos_lits) {
            return false;
        }

        // 1. L1 unit subsumption / duplicate margin upgrade.
        if self.unit_infeas_act.intersects(nm) || self.unit_infeas_inact.intersects(pm) {
            if n_lits == 1 {
                if n_neg == 1 {
                    let i = nm.first_bit();
                    self.unit_s_mu[i] = self.unit_s_mu[i].max(s_mu);
                } else {
                    let j = pm.first_bit();
                    self.unit_s_lam[j] = self.unit_s_lam[j].max(s_lam);
                }
            }
            return false;
        }

        // 2. Insert L1 unit clause (`|N| + |P| == 1`).
        if n_lits == 1 {
            if n_neg == 1 {
                let i = nm.first_bit();
                self.unit_infeas_act.set_bit(i);
                self.unit_s_mu[i] = s_mu.max(0.0);
            } else {
                let j = pm.first_bit();
                self.unit_infeas_inact.set_bit(j);
                self.unit_s_lam[j] = s_lam.max(0.0);
            }
            self.n_clauses += 1;
            return true;
        }

        // 3. L1 2-literal subsumption / duplicate margin upgrade.
        for i in nm
            .bitand(self.aa_nonempty.bitor(self.ai_nonempty))
            .iter_bits()
        {
            if self.aa_mask[i].intersects(nm) {
                if n_neg == 2 && n_pos == 0 {
                    let (i0, j0) = nm.first_two_bits();
                    upsert_pair_margin(&mut self.aa_margins[i0], j0 as u16, s_mu);
                    upsert_pair_margin(&mut self.aa_margins[j0], i0 as u16, s_mu);
                }
                return false;
            }
            if self.ai_mask[i].intersects(pm) {
                if n_neg == 1 && n_pos == 1 {
                    let (i0, j0) = (nm.first_bit(), pm.first_bit());
                    upsert_pair_margin(&mut self.ai_margins[i0], j0 as u16, s_lam);
                    upsert_pair_margin(&mut self.ia_margins[j0], i0 as u16, s_mu);
                }
                return false;
            }
        }
        for i in pm.bitand(self.ii_nonempty).iter_bits() {
            if self.ii_mask[i].intersects(pm) {
                if n_neg == 0 && n_pos == 2 {
                    let (i0, j0) = pm.first_two_bits();
                    upsert_pair_margin(&mut self.ii_margins[i0], j0 as u16, s_lam);
                    upsert_pair_margin(&mut self.ii_margins[j0], i0 as u16, s_lam);
                }
                return false;
            }
        }

        // 4. Insert L1 2-literal clause (`|N| + |P| == 2`).
        if n_lits == 2 {
            if n_neg == 2 {
                let (i, j) = nm.first_two_bits();
                self.aa_mask[i].set_bit(j);
                self.aa_mask[j].set_bit(i);
                self.aa_nonempty = self.aa_nonempty.bitor(nm);
                upsert_pair_margin(&mut self.aa_margins[i], j as u16, s_mu);
                upsert_pair_margin(&mut self.aa_margins[j], i as u16, s_mu);
            } else if n_neg == 1 {
                let (i, j) = (nm.first_bit(), pm.first_bit());
                self.ai_mask[i].set_bit(j);
                self.ai_nonempty.set_bit(i);
                self.ia_mask[j].set_bit(i);
                self.ia_nonempty.set_bit(j);
                upsert_pair_margin(&mut self.ai_margins[i], j as u16, s_lam);
                upsert_pair_margin(&mut self.ia_margins[j], i as u16, s_mu);
            } else {
                let (i, j) = pm.first_two_bits();
                self.ii_mask[i].set_bit(j);
                self.ii_mask[j].set_bit(i);
                self.ii_nonempty = self.ii_nonempty.bitor(pm);
                upsert_pair_margin(&mut self.ii_margins[i], j as u16, s_lam);
                upsert_pair_margin(&mut self.ii_margins[j], i as u16, s_lam);
            }
            self.n_clauses += 1;
            return true;
        }

        // 5. L2 deduplication & subsumption across `no_n_buckets` and every `u in nm`.
        let use_avx2 = self.use_avx2;
        if self.no_n_buckets.len > 0
            && !matches!(
                Self::check_subsumed_in_list(&mut self.no_n_buckets, use_avx2, nm, pm, s_mu, s_lam),
                SubsumedOutcome::NotSubsumed
            )
        {
            return false;
        }
        for u in nm.bitand(self.infeas_bkt_nonempty).iter_bits() {
            match Self::check_subsumed_in_list(
                &mut self.infeas_buckets[u],
                use_avx2,
                nm,
                pm,
                s_mu,
                s_lam,
            ) {
                SubsumedOutcome::NotSubsumed => {}
                SubsumedOutcome::SubsumedNoChange => return false,
                SubsumedOutcome::UpgradedExisting {
                    aux_link,
                    new_mu,
                    new_lam,
                } => {
                    self.apply_aux_margin_upgrade(aux_link, new_mu, new_lam);
                    return false;
                }
            }
        }

        // 6. Insert or evict in L2 64B-aligned buckets.
        let s_mu_clean = if s_mu > 0.0 { s_mu } else { 0.0 };
        let s_lam_clean = if s_lam > 0.0 { s_lam } else { 0.0 };
        if nm.is_zero() {
            if self.l2_count >= MAX_CLAUSES || self.no_n_buckets.len >= MAX_PER_WATCH {
                return false;
            }
            self.no_n_buckets
                .push(nm, pm, s_mu_clean, s_lam_clean, (AUX_NONE, 0));
            self.l2_count += 1;
            self.n_clauses += 1;
            return true;
        }

        let (mut best_w0, mut best_len) = (usize::MAX, usize::MAX);
        for u in nm.iter_bits() {
            let l = self.infeas_buckets[u].len;
            if l < best_len {
                best_len = l;
                best_w0 = u;
                if l == 0 {
                    break;
                }
            }
        }
        let (max_c, max_w) = if n_neg > LONG_CLAUSE_NEG_CUTOFF {
            (LONG_CLAUSE_MAX_CLAUSES, LONG_CLAUSE_MAX_PER_WATCH)
        } else {
            (MAX_CLAUSES, MAX_PER_WATCH)
        };
        if self.l2_count < max_c && best_len < max_w {
            let prim_idx =
                self.infeas_buckets[best_w0].push(nm, pm, s_mu_clean, s_lam_clean, (AUX_NONE, 0));
            self.infeas_bkt_nonempty.set_bit(best_w0);
            if n_neg <= MAX_PROP_AUX_NEG && n_pos <= MAX_PROP_AUX_POS {
                self.infeas_prop_nonempty.set_bit(best_w0);
            }
            self.bucket_max_neg[best_w0] = self.bucket_max_neg[best_w0].max(n_neg as u8);
            self.bucket_min_neg[best_w0] = self.bucket_min_neg[best_w0].min(n_neg as u8);
            let aux_link = self.insert_aux_for_primary(
                best_w0,
                prim_idx,
                nm,
                pm,
                s_mu_clean,
                s_lam_clean,
                n_neg,
                n_pos,
            );
            self.infeas_buckets[best_w0].links[prim_idx] = aux_link;
            self.l2_count += 1;
            self.n_clauses += 1;
            return true;
        }

        let (mut evict_w, mut best_max) = (usize::MAX, n_neg as u8);
        for u in nm.iter_bits() {
            if self.infeas_buckets[u].len > 0 && self.bucket_max_neg[u] > best_max {
                best_max = self.bucket_max_neg[u];
                evict_w = u;
            }
        }
        if evict_w == usize::MAX {
            return false;
        }
        let (mut victim_idx, mut victim_key) = (usize::MAX, (n_neg, n_pos));
        let list = &self.infeas_buckets[evict_w];
        for idx in 0..list.len {
            let (enm, epm) = list.buckets[idx >> 2].get_lane(idx & 3);
            let (nn, np) = (enm.count_ones(), epm.count_ones());
            if nn > n_neg && (nn, np) > victim_key {
                victim_key = (nn, np);
                victim_idx = idx;
            }
        }
        if victim_idx == usize::MAX {
            return false;
        }
        let old_aux = self.infeas_buckets[evict_w].links[victim_idx];
        self.remove_aux_entry(old_aux);
        let new_aux = self.insert_aux_for_primary(
            evict_w,
            victim_idx,
            nm,
            pm,
            s_mu_clean,
            s_lam_clean,
            n_neg,
            n_pos,
        );
        self.infeas_buckets[evict_w].overwrite(
            victim_idx,
            nm,
            pm,
            s_mu_clean,
            s_lam_clean,
            new_aux,
        );
        self.recompute_bucket_neg_bounds(evict_w);
        true
    }

    #[inline]
    fn is_infeasible(&self, a: FixedMask<W>) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        let na = a.bitnot();
        if !self
            .unit_infeas_act
            .bitand(a)
            .bitor(self.unit_infeas_inact.bitand(na))
            .is_zero()
        {
            return true;
        }
        for i in a
            .bitand(self.aa_nonempty.bitor(self.ai_nonempty))
            .iter_bits()
        {
            if !self.aa_mask[i]
                .bitand(a)
                .bitor(self.ai_mask[i].bitand(na))
                .is_zero()
            {
                return true;
            }
        }
        for i in na.bitand(self.ii_nonempty).iter_bits() {
            if self.ii_mask[i].intersects(na) {
                return true;
            }
        }
        let act_l2 = a.bitand(self.infeas_bkt_nonempty);
        if self.no_n_buckets.len == 0 && act_l2.is_zero() {
            return false;
        }
        let a_pop = a.count_ones().min(u8::MAX as u32) as u8;
        if scan_infeas_dispatch::<W>(self.use_avx2, &self.no_n_buckets.buckets, a.0) {
            return true;
        }
        for w in act_l2.iter_bits() {
            if a_pop < self.bucket_min_neg[w] {
                continue;
            }
            if scan_infeas_dispatch::<W>(self.use_avx2, &self.infeas_buckets[w].buckets, a.0) {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn scan_pair_table(
        src: FixedMask<W>,
        tgt: FixedMask<W>,
        masks: &<MaskCfg as MaskConfig<W>>::Table<FixedMask<W>>,
        margins: &<MaskCfg as MaskConfig<W>>::Table<Vec<(u16, f32)>>,
        out: &mut [f32],
    ) -> bool {
        let mut hit = false;
        for i in src.iter_bits() {
            let hits = masks[i].bitand(tgt);
            if !hits.is_zero() {
                for &(j_u16, s) in &margins[i] {
                    let j = j_u16 as usize;
                    if hits.test_bit(j) && s > out[j] {
                        out[j] = s;
                        hit = true;
                    }
                }
            }
        }
        hit
    }

    fn screen_implied_redundant(
        &self,
        a: FixedMask<W>,
        mu_s_lo: &mut [f32],
        lam_s_lo: &mut [f32],
    ) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        let na = a.bitnot();
        let act_prim = a.bitand(self.infeas_prop_nonempty);
        let act_aux = a.bitand(self.prop_aux_nonempty);
        let has_unit_pair = !self.unit_infeas_act.bitand(na).is_zero()
            || !self.unit_infeas_inact.bitand(a).is_zero()
            || !a.bitand(self.aa_nonempty).is_zero()
            || !a.bitand(self.ai_nonempty).is_zero()
            || !na.bitand(self.ia_nonempty).is_zero()
            || !na.bitand(self.ii_nonempty).is_zero();
        let has_bucket = !self.no_n_buckets.buckets.is_empty()
            || self.prop_small_n_buckets.len != 0
            || !act_prim.is_zero()
            || !act_aux.is_zero();
        if !has_unit_pair && !has_bucket {
            return false;
        }
        let m_ineq = self.m_ineq;
        debug_assert!(mu_s_lo.len() >= m_ineq && lam_s_lo.len() >= m_ineq);
        mu_s_lo[..m_ineq].fill(0.0);
        lam_s_lo[..m_ineq].fill(0.0);
        let mut any_hit = false;

        if has_unit_pair {
            for i in self.unit_infeas_act.bitand(na).iter_bits() {
                if self.unit_s_mu[i] > mu_s_lo[i] {
                    mu_s_lo[i] = self.unit_s_mu[i];
                    any_hit = true;
                }
            }
            for j in self.unit_infeas_inact.bitand(a).iter_bits() {
                if self.unit_s_lam[j] > lam_s_lo[j] {
                    lam_s_lo[j] = self.unit_s_lam[j];
                    any_hit = true;
                }
            }
            any_hit |= Self::scan_pair_table(
                a.bitand(self.aa_nonempty),
                na,
                &self.aa_mask,
                &self.aa_margins,
                mu_s_lo,
            );
            any_hit |= Self::scan_pair_table(
                a.bitand(self.ai_nonempty),
                a,
                &self.ai_mask,
                &self.ai_margins,
                lam_s_lo,
            );
            any_hit |= Self::scan_pair_table(
                na.bitand(self.ia_nonempty),
                na,
                &self.ia_mask,
                &self.ia_margins,
                mu_s_lo,
            );
            any_hit |= Self::scan_pair_table(
                na.bitand(self.ii_nonempty),
                a,
                &self.ii_mask,
                &self.ii_margins,
                lam_s_lo,
            );
        }

        if !has_bucket {
            return any_hit;
        }
        let a_pop_p1 = a.count_ones().saturating_add(1).min(u8::MAX as u32) as u8;
        any_hit |= scan_unit_prop_dispatch::<W>(
            self.use_avx2,
            &self.no_n_buckets,
            a.0,
            m_ineq,
            mu_s_lo,
            lam_s_lo,
        );
        any_hit |= scan_unit_prop_dispatch::<W>(
            self.use_avx2,
            &self.prop_small_n_buckets,
            a.0,
            m_ineq,
            mu_s_lo,
            lam_s_lo,
        );
        for w in act_prim.iter_bits() {
            if a_pop_p1 < self.bucket_min_neg[w] {
                continue;
            }
            any_hit |= scan_unit_prop_dispatch::<W>(
                self.use_avx2,
                &self.infeas_buckets[w],
                a.0,
                m_ineq,
                mu_s_lo,
                lam_s_lo,
            );
        }
        for w in act_aux.iter_bits() {
            any_hit |= scan_unit_prop_dispatch::<W>(
                self.use_avx2,
                &self.prop_aux_buckets[w],
                a.0,
                m_ineq,
                mu_s_lo,
                lam_s_lo,
            );
        }
        any_hit
    }

    fn export_records(&self, out: &mut Vec<ClauseRecord>) {
        out.reserve(self.n_clauses);
        let push = |out: &mut Vec<ClauseRecord>,
                    nm: FixedMask<W>,
                    pm: FixedMask<W>,
                    s_mu: f32,
                    s_lam: f32| {
            out.push(ClauseRecord {
                mask: <MaskCfg as MaskConfig<W>>::to_clause_mask(nm.0, pm.0),
                s_mu,
                s_lam,
            });
        };
        for i in self.unit_infeas_act.iter_bits() {
            push(
                out,
                FixedMask::bit(i),
                FixedMask::zero(),
                self.unit_s_mu[i],
                0.0,
            );
        }
        for j in self.unit_infeas_inact.iter_bits() {
            push(
                out,
                FixedMask::zero(),
                FixedMask::bit(j),
                0.0,
                self.unit_s_lam[j],
            );
        }
        for i in self.aa_nonempty.iter_bits() {
            for j in self.aa_mask[i].bitand(FixedMask::mask_above(i)).iter_bits() {
                push(
                    out,
                    FixedMask::bit(i).bitor(FixedMask::bit(j)),
                    FixedMask::zero(),
                    lookup_pair_margin(&self.aa_margins[i], j as u16),
                    0.0,
                );
            }
        }
        for i in self.ai_nonempty.iter_bits() {
            for j in self.ai_mask[i].iter_bits() {
                push(
                    out,
                    FixedMask::bit(i),
                    FixedMask::bit(j),
                    lookup_pair_margin(&self.ia_margins[j], i as u16),
                    lookup_pair_margin(&self.ai_margins[i], j as u16),
                );
            }
        }
        for i in self.ii_nonempty.iter_bits() {
            for j in self.ii_mask[i].bitand(FixedMask::mask_above(i)).iter_bits() {
                push(
                    out,
                    FixedMask::zero(),
                    FixedMask::bit(i).bitor(FixedMask::bit(j)),
                    0.0,
                    lookup_pair_margin(&self.ii_margins[i], j as u16),
                );
            }
        }
        let export_list = |out: &mut Vec<ClauseRecord>, list: &BucketList<W>| {
            for idx in 0..list.len {
                let (bidx, lane) = (idx >> 2, idx & 3);
                let (nm, pm) = list.buckets[bidx].get_lane(lane);
                push(
                    out,
                    nm,
                    pm,
                    list.metas[bidx].s_mu[lane],
                    list.metas[bidx].s_lam[lane],
                );
            }
        };
        export_list(out, &self.no_n_buckets);
        for w in self.infeas_bkt_nonempty.iter_bits() {
            export_list(out, &self.infeas_buckets[w]);
        }
    }
}

/// Compact sparse literal clause entry for `m = 513..=65,534`.
#[derive(Copy, Clone, Debug)]
struct SparseClauseEntry {
    neg: [u16; MAX_NEG_LITS_SPARSE_USIZE],
    n_neg: u8,
    sig_n: u64,
    pos_off: u32,
    n_pos: u16,
    s_mu: f32,
    s_lam: f32,
    link: (u16, u16),
}

#[derive(Copy, Clone)]
struct SparseClauseRef<'a> {
    neg: &'a [u16],
    sig_n: u64,
    pos: &'a [u16],
    s_mu: f32,
    s_lam: f32,
}

/// Bucket of sparse clauses with contiguous positive-literal pool and lazy dead-space compaction.
#[derive(Clone, Debug, Default)]
struct SparseBucket {
    entries: Vec<SparseClauseEntry>,
    pos_pool: Vec<u16>,
    dead_pos: usize,
}

impl SparseBucket {
    #[inline]
    fn memory_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<SparseClauseEntry>()
            + self.pos_pool.capacity() * std::mem::size_of::<u16>()
    }

    #[inline]
    fn pos_slice(&self, e: &SparseClauseEntry) -> &[u16] {
        let off = e.pos_off as usize;
        &self.pos_pool[off..off + (e.n_pos as usize)]
    }

    #[inline]
    fn pack_entry(&mut self, c: SparseClauseRef<'_>, link: (u16, u16)) -> SparseClauseEntry {
        let pos_off = self.pos_pool.len() as u32;
        self.pos_pool.extend_from_slice(c.pos);
        let mut neg = [0u16; MAX_NEG_LITS_SPARSE_USIZE];
        neg[..c.neg.len()].copy_from_slice(c.neg);
        SparseClauseEntry {
            neg,
            n_neg: c.neg.len() as u8,
            sig_n: c.sig_n,
            pos_off,
            n_pos: c.pos.len() as u16,
            s_mu: c.s_mu,
            s_lam: c.s_lam,
            link,
        }
    }

    #[inline]
    fn push(&mut self, c: SparseClauseRef<'_>, link: (u16, u16)) -> usize {
        let idx = self.entries.len();
        let entry = self.pack_entry(c, link);
        self.entries.push(entry);
        idx
    }

    #[inline]
    fn overwrite(&mut self, idx: usize, c: SparseClauseRef<'_>, link: (u16, u16)) {
        self.dead_pos += self.entries[idx].n_pos as usize;
        self.entries[idx] = self.pack_entry(c, link);
        self.maybe_compact();
    }

    #[inline]
    fn swap_remove(&mut self, idx: usize) -> Option<(u16, u16)> {
        self.dead_pos += self.entries[idx].n_pos as usize;
        let last = self.entries.len() - 1;
        let moved = if idx != last {
            let e = self.entries[last];
            self.entries[idx] = e;
            Some(e.link)
        } else {
            None
        };
        self.entries.pop();
        self.maybe_compact();
        moved
    }

    #[inline]
    fn upgrade_margin(&mut self, idx: usize, s_mu: f32, s_lam: f32) {
        self.entries[idx].s_mu = self.entries[idx].s_mu.max(s_mu);
        self.entries[idx].s_lam = self.entries[idx].s_lam.max(s_lam);
    }

    fn maybe_compact(&mut self) {
        if self.entries.is_empty() {
            self.pos_pool.clear();
            self.dead_pos = 0;
            return;
        }
        if self.dead_pos * 2 > self.pos_pool.len() && self.pos_pool.len() > 256 {
            let mut new_pool =
                Vec::with_capacity(self.pos_pool.len().saturating_sub(self.dead_pos));
            for e in &mut self.entries {
                let off = e.pos_off as usize;
                e.pos_off = new_pool.len() as u32;
                new_pool.extend_from_slice(&self.pos_pool[off..off + (e.n_pos as usize)]);
            }
            self.pos_pool = new_pool;
            self.dead_pos = 0;
        }
    }
}

#[inline(always)]
fn words_test_bit(words: &[u64], idx: usize) -> bool {
    let w = idx >> 6;
    w < words.len() && ((words[w] >> (idx & 63)) & 1) != 0
}

#[inline(always)]
fn fold_words(words: &[u64]) -> u64 {
    words.iter().fold(0u64, |acc, &w| acc | w)
}

#[inline]
fn scan_sparse_infeas(bkt: &SparseBucket, words: &[u64], cand_fold: u64) -> bool {
    'entry: for e in &bkt.entries {
        if (cand_fold & e.sig_n) != e.sig_n {
            continue;
        }
        for &u in &e.neg[..e.n_neg as usize] {
            if !words_test_bit(words, u as usize) {
                continue 'entry;
            }
        }
        for &p in bkt.pos_slice(e) {
            if words_test_bit(words, p as usize) {
                continue 'entry;
            }
        }
        return true;
    }
    false
}

#[inline]
fn scan_sparse_unit_prop(
    bkt: &SparseBucket,
    words: &[u64],
    cand_fold: u64,
    mu_s_lo: &mut [f32],
    lam_s_lo: &mut [f32],
) -> bool {
    let mut any_hit = false;
    'entry: for e in &bkt.entries {
        if (e.n_neg as u32) > MAX_PROP_AUX_NEG || (e.n_pos as u32) > MAX_PROP_AUX_POS {
            continue;
        }
        // Sound necessary condition: `popcount(sig_n & !cand_fold) <= |N \ C|`.
        let miss_sig = e.sig_n & !cand_fold;
        if (miss_sig & miss_sig.wrapping_sub(1)) != 0 {
            continue;
        }
        let (mut bad_lit, mut bad_is_pos) = (u16::MAX, false);
        for &u in &e.neg[..e.n_neg as usize] {
            if !words_test_bit(words, u as usize) {
                if bad_lit != u16::MAX {
                    continue 'entry;
                }
                bad_lit = u;
            }
        }
        for &p in bkt.pos_slice(e) {
            if words_test_bit(words, p as usize) {
                if bad_lit != u16::MAX {
                    continue 'entry;
                }
                bad_lit = p;
                bad_is_pos = true;
            }
        }
        if bad_lit != u16::MAX {
            let bit = bad_lit as usize;
            if !bad_is_pos {
                if e.s_mu > mu_s_lo[bit] {
                    mu_s_lo[bit] = e.s_mu;
                    any_hit = true;
                }
            } else if e.s_lam > lam_s_lo[bit] {
                lam_s_lo[bit] = e.s_lam;
                any_hit = true;
            }
        }
    }
    any_hit
}

/// Two-watch sparse literal clause store covering `m = 513..=65,534`.
#[derive(Clone, Debug)]
struct SparseClauseStore {
    m_ineq: usize,
    n_clauses: usize,
    infeas_nonempty: Vec<u64>,
    infeas_prop_nonempty: Vec<u64>,
    prop_aux_nonempty: Vec<u64>,
    bucket_max_neg: Vec<u8>,
    infeas_buckets: Vec<Option<Box<SparseBucket>>>,
    prop_aux_buckets: Vec<Option<Box<SparseBucket>>>,
    prop_small_n_buckets: SparseBucket,
    no_n_buckets: SparseBucket,
}

impl SparseClauseStore {
    fn new(m_ineq: usize) -> Self {
        debug_assert!(m_ineq <= MAX_M_INEQ);
        let n_words = m_ineq.div_ceil(64);
        Self {
            m_ineq,
            n_clauses: 0,
            infeas_nonempty: vec![0u64; n_words],
            infeas_prop_nonempty: vec![0u64; n_words],
            prop_aux_nonempty: vec![0u64; n_words],
            bucket_max_neg: vec![0u8; m_ineq],
            infeas_buckets: vec![None; m_ineq],
            prop_aux_buckets: vec![None; m_ineq],
            prop_small_n_buckets: SparseBucket::default(),
            no_n_buckets: SparseBucket::default(),
        }
    }

    fn memory_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>()
            + (self.infeas_nonempty.capacity()
                + self.infeas_prop_nonempty.capacity()
                + self.prop_aux_nonempty.capacity())
                * 8
            + self.bucket_max_neg.capacity()
            + (self.infeas_buckets.capacity() + self.prop_aux_buckets.capacity())
                * std::mem::size_of::<Option<Box<SparseBucket>>>()
            + self.prop_small_n_buckets.memory_bytes()
            + self.no_n_buckets.memory_bytes();
        for b in self
            .infeas_buckets
            .iter()
            .chain(self.prop_aux_buckets.iter())
            .flatten()
        {
            bytes += std::mem::size_of::<SparseBucket>() + b.memory_bytes();
        }
        bytes
    }

    #[inline]
    fn infeas_len(&self, u: usize) -> usize {
        self.infeas_buckets[u]
            .as_ref()
            .map_or(0, |b| b.entries.len())
    }

    #[inline]
    fn can_accept_lits(&self, neg_lits: &[u16]) -> bool {
        let n_neg = neg_lits.len() as u32;
        if n_neg <= 1 {
            return true;
        }
        let (max_c, max_w) = if n_neg > LONG_CLAUSE_NEG_CUTOFF {
            (LONG_CLAUSE_MAX_CLAUSES, LONG_CLAUSE_MAX_PER_WATCH)
        } else {
            (MAX_CLAUSES, MAX_PER_WATCH)
        };
        if self.n_clauses < max_c
            && neg_lits
                .iter()
                .any(|&u| self.infeas_len(u as usize) < max_w)
        {
            return true;
        }
        neg_lits.iter().any(|&u| {
            let ui = u as usize;
            self.infeas_len(ui) > 0 && self.bucket_max_neg[ui] > (n_neg as u8)
        })
    }

    #[inline]
    fn is_saturated_for_active(&self, active_ineq: &[usize]) -> (bool, bool) {
        let (max_c, max_w) = if active_ineq.len() > LONG_CLAUSE_NEG_CUTOFF as usize {
            (LONG_CLAUSE_MAX_CLAUSES, LONG_CLAUSE_MAX_PER_WATCH)
        } else {
            (MAX_CLAUSES, MAX_PER_WATCH)
        };
        let has_open_slot = self.n_clauses < max_c
            && active_ineq
                .iter()
                .any(|&u| u < self.m_ineq && self.infeas_len(u) < max_w);
        if has_open_slot {
            return (false, false);
        }
        let can_evict = active_ineq
            .iter()
            .any(|&u| u < self.m_ineq && self.infeas_len(u) > 0 && self.bucket_max_neg[u] > 2);
        (true, !can_evict)
    }

    fn check_subsumed_in_bucket(bkt: &mut SparseBucket, c: SparseClauseRef<'_>) -> SubsumedOutcome {
        for idx in 0..bkt.entries.len() {
            let e = bkt.entries[idx];
            if (e.sig_n & !c.sig_n) != 0
                || (e.n_neg as usize) > c.neg.len()
                || (e.n_pos as usize) > c.pos.len()
            {
                continue;
            }
            if is_sorted_subset(&e.neg[..e.n_neg as usize], c.neg)
                && is_sorted_subset(bkt.pos_slice(&e), c.pos)
            {
                if (e.n_neg as usize) == c.neg.len()
                    && (e.n_pos as usize) == c.pos.len()
                    && (c.s_mu > e.s_mu || c.s_lam > e.s_lam)
                {
                    let (new_mu, new_lam) = (e.s_mu.max(c.s_mu), e.s_lam.max(c.s_lam));
                    bkt.entries[idx].s_mu = new_mu;
                    bkt.entries[idx].s_lam = new_lam;
                    return SubsumedOutcome::UpgradedExisting {
                        aux_link: e.link,
                        new_mu,
                        new_lam,
                    };
                }
                return SubsumedOutcome::SubsumedNoChange;
            }
        }
        SubsumedOutcome::NotSubsumed
    }

    fn apply_aux_margin_upgrade(&mut self, (aux_bkt, aux_idx): (u16, u16), s_mu: f32, s_lam: f32) {
        if (aux_bkt as usize) < self.m_ineq {
            if let Some(ref mut b) = self.prop_aux_buckets[aux_bkt as usize] {
                b.upgrade_margin(aux_idx as usize, s_mu, s_lam);
            }
        } else if aux_bkt == AUX_SMALL_N {
            self.prop_small_n_buckets
                .upgrade_margin(aux_idx as usize, s_mu, s_lam);
        }
    }

    fn remove_aux_entry(&mut self, (aux_bkt, aux_idx_u16): (u16, u16)) {
        if aux_bkt == AUX_NONE {
            return;
        }
        let aux_idx = aux_idx_u16 as usize;
        let moved_primary = if (aux_bkt as usize) < self.m_ineq {
            let b_idx = aux_bkt as usize;
            let bkt = self.prop_aux_buckets[b_idx]
                .as_mut()
                .expect("aux bucket must exist");
            let moved = bkt.swap_remove(aux_idx);
            if bkt.entries.is_empty() {
                self.prop_aux_nonempty[b_idx >> 6] &= !(1u64 << (b_idx & 63));
            }
            moved
        } else {
            self.prop_small_n_buckets.swap_remove(aux_idx)
        };
        if let Some((pw, pidx)) = moved_primary {
            if let Some(ref mut pb) = self.infeas_buckets[pw as usize] {
                pb.entries[pidx as usize].link.1 = aux_idx_u16;
            }
        }
    }

    fn insert_aux_for_primary(
        &mut self,
        w0: usize,
        prim_idx: usize,
        c: SparseClauseRef<'_>,
    ) -> (u16, u16) {
        if (c.neg.len() as u32) > MAX_PROP_AUX_NEG || (c.pos.len() as u32) > MAX_PROP_AUX_POS {
            return (AUX_NONE, 0);
        }
        let back = (w0 as u16, prim_idx as u16);
        if c.neg.len() >= 2 {
            let (mut best_w1, mut best_len) = (usize::MAX, usize::MAX);
            for &u_u16 in c.neg {
                let u = u_u16 as usize;
                if u == w0 {
                    continue;
                }
                let l = self.prop_aux_buckets[u]
                    .as_ref()
                    .map_or(0, |b| b.entries.len());
                if l < best_len {
                    best_len = l;
                    best_w1 = u;
                    if l == 0 {
                        break;
                    }
                }
            }
            let bkt = self.prop_aux_buckets[best_w1]
                .get_or_insert_with(|| Box::new(SparseBucket::default()));
            let aux_idx = bkt.push(c, back);
            self.prop_aux_nonempty[best_w1 >> 6] |= 1u64 << (best_w1 & 63);
            (best_w1 as u16, aux_idx as u16)
        } else {
            (AUX_SMALL_N, self.prop_small_n_buckets.push(c, back) as u16)
        }
    }

    fn insert(
        &mut self,
        neg: &[u16],
        pos: &[u16],
        s_mu: f32,
        s_lam: f32,
        max_pos_lits: u32,
    ) -> bool {
        let (n_neg, n_pos) = (neg.len() as u32, pos.len() as u32);
        if n_neg > MAX_NEG_LITERALS_SPARSE
            || (n_pos > 0 && n_pos > max_pos_lits)
            || !is_strictly_sorted_below(neg, self.m_ineq)
            || !is_strictly_sorted_below(pos, self.m_ineq)
        {
            return false;
        }
        let sig_n = neg
            .iter()
            .fold(0u64, |acc, &u| acc | (1u64 << ((u as usize) & 63)));
        let s_mu_clean = if s_mu > 0.0 { s_mu } else { 0.0 };
        let s_lam_clean = if s_lam > 0.0 { s_lam } else { 0.0 };
        let c = SparseClauseRef {
            neg,
            sig_n,
            pos,
            s_mu: s_mu_clean,
            s_lam: s_lam_clean,
        };

        if !self.no_n_buckets.entries.is_empty()
            && !matches!(
                Self::check_subsumed_in_bucket(&mut self.no_n_buckets, c),
                SubsumedOutcome::NotSubsumed
            )
        {
            return false;
        }
        for &u_u16 in neg {
            let u = u_u16 as usize;
            if let Some(ref mut bkt) = self.infeas_buckets[u] {
                match Self::check_subsumed_in_bucket(bkt, c) {
                    SubsumedOutcome::NotSubsumed => {}
                    SubsumedOutcome::SubsumedNoChange => return false,
                    SubsumedOutcome::UpgradedExisting {
                        aux_link,
                        new_mu,
                        new_lam,
                    } => {
                        self.apply_aux_margin_upgrade(aux_link, new_mu, new_lam);
                        return false;
                    }
                }
            }
        }

        if neg.is_empty() {
            if self.n_clauses < MAX_CLAUSES && self.no_n_buckets.entries.len() < MAX_PER_WATCH {
                self.no_n_buckets.push(c, (AUX_NONE, 0));
                self.n_clauses += 1;
                return true;
            }
            if let Some((v_idx, _)) = self
                .no_n_buckets
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| (e.n_pos as u32) > n_pos)
                .max_by_key(|(_, e)| e.n_pos)
            {
                self.no_n_buckets.overwrite(v_idx, c, (AUX_NONE, 0));
                return true;
            }
            return false;
        }

        let (mut best_w0, mut best_len) = (usize::MAX, usize::MAX);
        for &u_u16 in neg {
            let u = u_u16 as usize;
            let l = self.infeas_len(u);
            if l < best_len {
                best_len = l;
                best_w0 = u;
                if l == 0 {
                    break;
                }
            }
        }
        let (max_c, max_w) = if n_neg > LONG_CLAUSE_NEG_CUTOFF {
            (LONG_CLAUSE_MAX_CLAUSES, LONG_CLAUSE_MAX_PER_WATCH)
        } else {
            (MAX_CLAUSES, MAX_PER_WATCH)
        };
        if self.n_clauses < max_c && best_len < max_w {
            let bkt = self.infeas_buckets[best_w0]
                .get_or_insert_with(|| Box::new(SparseBucket::default()));
            let prim_idx = bkt.push(c, (AUX_NONE, 0));
            self.infeas_nonempty[best_w0 >> 6] |= 1u64 << (best_w0 & 63);
            if n_neg <= MAX_PROP_AUX_NEG && n_pos <= MAX_PROP_AUX_POS {
                self.infeas_prop_nonempty[best_w0 >> 6] |= 1u64 << (best_w0 & 63);
            }
            self.bucket_max_neg[best_w0] = self.bucket_max_neg[best_w0].max(n_neg as u8);
            let aux_link = self.insert_aux_for_primary(best_w0, prim_idx, c);
            self.infeas_buckets[best_w0].as_mut().unwrap().entries[prim_idx].link = aux_link;
            self.n_clauses += 1;
            return true;
        }

        let allow_unit_evict = n_neg == 1 && n_pos == 0;
        let (mut evict_w, mut best_max) =
            (usize::MAX, if allow_unit_evict { 0 } else { n_neg as u8 });
        for &u_u16 in neg {
            let u = u_u16 as usize;
            if self.infeas_len(u) > 0 && self.bucket_max_neg[u] > best_max {
                best_max = self.bucket_max_neg[u];
                evict_w = u;
            }
        }
        if evict_w == usize::MAX {
            return false;
        }
        let (mut victim_idx, mut victim_key) = (usize::MAX, (n_neg, n_pos));
        if let Some(ref bkt) = self.infeas_buckets[evict_w] {
            for (idx, e) in bkt.entries.iter().enumerate() {
                let (nn, np) = (e.n_neg as u32, e.n_pos as u32);
                if (nn > n_neg || (allow_unit_evict && np > 0)) && (nn, np) > victim_key {
                    victim_key = (nn, np);
                    victim_idx = idx;
                }
            }
        }
        if victim_idx == usize::MAX {
            return false;
        }
        let old_aux = self.infeas_buckets[evict_w].as_ref().unwrap().entries[victim_idx].link;
        self.remove_aux_entry(old_aux);
        let new_aux = self.insert_aux_for_primary(evict_w, victim_idx, c);
        let bkt = self.infeas_buckets[evict_w].as_mut().unwrap();
        bkt.overwrite(victim_idx, c, new_aux);
        self.bucket_max_neg[evict_w] = bkt.entries.iter().map(|e| e.n_neg).max().unwrap_or(0);
        let has_prop = bkt
            .entries
            .iter()
            .any(|e| (e.n_neg as u32) <= MAX_PROP_AUX_NEG && (e.n_pos as u32) <= MAX_PROP_AUX_POS);
        if has_prop {
            self.infeas_prop_nonempty[evict_w >> 6] |= 1u64 << (evict_w & 63);
        } else {
            self.infeas_prop_nonempty[evict_w >> 6] &= !(1u64 << (evict_w & 63));
        }
        true
    }

    #[inline]
    fn is_infeasible(&self, words: &[u64]) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        let cand_fold = fold_words(words);
        if !self.no_n_buckets.entries.is_empty()
            && scan_sparse_infeas(&self.no_n_buckets, words, cand_fold)
        {
            return true;
        }
        for (wi, &nonempty) in self.infeas_nonempty.iter().enumerate() {
            let mut hits = words.get(wi).copied().unwrap_or(0) & nonempty;
            let base = wi << 6;
            while hits != 0 {
                let w = base + (hits.trailing_zeros() as usize);
                hits &= hits - 1;
                if self.infeas_buckets[w]
                    .as_ref()
                    .is_some_and(|b| scan_sparse_infeas(b, words, cand_fold))
                {
                    return true;
                }
            }
        }
        false
    }

    fn screen_implied_redundant(
        &self,
        words: &[u64],
        mu_s_lo: &mut [f32],
        lam_s_lo: &mut [f32],
    ) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        let m_ineq = self.m_ineq;
        debug_assert!(mu_s_lo.len() >= m_ineq && lam_s_lo.len() >= m_ineq);
        mu_s_lo[..m_ineq].fill(0.0);
        lam_s_lo[..m_ineq].fill(0.0);
        let cand_fold = fold_words(words);
        let mut any_hit = false;
        if !self.no_n_buckets.entries.is_empty() {
            any_hit |=
                scan_sparse_unit_prop(&self.no_n_buckets, words, cand_fold, mu_s_lo, lam_s_lo);
        }
        if !self.prop_small_n_buckets.entries.is_empty() {
            any_hit |= scan_sparse_unit_prop(
                &self.prop_small_n_buckets,
                words,
                cand_fold,
                mu_s_lo,
                lam_s_lo,
            );
        }
        for wi in 0..self.infeas_nonempty.len() {
            let cw = words.get(wi).copied().unwrap_or(0);
            if cw == 0 {
                continue;
            }
            let base = wi << 6;
            let mut prim = cw & self.infeas_prop_nonempty[wi];
            while prim != 0 {
                let w = base + (prim.trailing_zeros() as usize);
                prim &= prim - 1;
                if let Some(ref bkt) = self.infeas_buckets[w] {
                    any_hit |= scan_sparse_unit_prop(bkt, words, cand_fold, mu_s_lo, lam_s_lo);
                }
            }
            let mut aux = cw & self.prop_aux_nonempty[wi];
            while aux != 0 {
                let w = base + (aux.trailing_zeros() as usize);
                aux &= aux - 1;
                if let Some(ref bkt) = self.prop_aux_buckets[w] {
                    any_hit |= scan_sparse_unit_prop(bkt, words, cand_fold, mu_s_lo, lam_s_lo);
                }
            }
        }
        any_hit
    }

    fn export_records(&self, out: &mut Vec<ClauseRecord>) {
        out.reserve(self.n_clauses);
        let push_bkt = |out: &mut Vec<ClauseRecord>, bkt: &SparseBucket| {
            for e in &bkt.entries {
                out.push(ClauseRecord {
                    mask: ClauseMask::Sparse {
                        neg: e.neg,
                        n_neg: e.n_neg,
                        sig_n: e.sig_n,
                        pos: bkt.pos_slice(e).into(),
                    },
                    s_mu: e.s_mu,
                    s_lam: e.s_lam,
                });
            }
        };
        push_bkt(out, &self.no_n_buckets);
        for (wi, &word) in self.infeas_nonempty.iter().enumerate() {
            let (mut bits, base) = (word, wi << 6);
            while bits != 0 {
                let w = base + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                if let Some(ref bkt) = self.infeas_buckets[w] {
                    push_bkt(out, bkt);
                }
            }
        }
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct CachePadded<T>(T);

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct ClauseSig {
    sig_n: u64,
    sig_p: u64,
}

impl ClauseSig {
    #[inline(never)]
    fn from_mask(mask: &ClauseMask) -> Self {
        match mask {
            ClauseMask::W1(n, p) => Self {
                sig_n: n[0],
                sig_p: p[0],
            },
            ClauseMask::W2(n, p) => Self {
                sig_n: n[0] | n[1],
                sig_p: p[0] | p[1],
            },
            ClauseMask::W4(n, p) => Self {
                sig_n: n[0] | n[1] | n[2] | n[3],
                sig_p: p[0] | p[1] | p[2] | p[3],
            },
            ClauseMask::W8(b) => {
                let mut sn = 0u64;
                let mut sp = 0u64;
                for w in 0..8 {
                    sn |= b.0[w];
                    sp |= b.1[w];
                }
                Self {
                    sig_n: sn,
                    sig_p: sp,
                }
            }
            ClauseMask::Sparse { sig_n, pos, .. } => {
                let mut sp = 0u64;
                for &u in pos.iter() {
                    sp |= 1u64 << ((u as usize) & 63);
                }
                Self {
                    sig_n: *sig_n,
                    sig_p: sp,
                }
            }
        }
    }
}

impl ClauseMask {
    #[inline]
    fn neg_len(&self) -> usize {
        match self {
            Self::W1(n, _) => n[0].count_ones() as usize,
            Self::W2(n, _) => (n[0].count_ones() + n[1].count_ones()) as usize,
            Self::W4(n, _) => n.iter().map(|w| w.count_ones() as usize).sum(),
            Self::W8(b) => b.0.iter().map(|w| w.count_ones() as usize).sum(),
            Self::Sparse { n_neg, .. } => *n_neg as usize,
        }
    }

    #[inline]
    fn pos_len(&self) -> usize {
        match self {
            Self::W1(_, p) => p[0].count_ones() as usize,
            Self::W2(_, p) => (p[0].count_ones() + p[1].count_ones()) as usize,
            Self::W4(_, p) => p.iter().map(|w| w.count_ones() as usize).sum(),
            Self::W8(b) => b.1.iter().map(|w| w.count_ones() as usize).sum(),
            Self::Sparse { pos, .. } => pos.len(),
        }
    }
}

#[derive(Debug)]
struct SharedClauseInner {
    records: Vec<ClauseRecord>,
    sigs: Vec<ClauseSig>,
}

impl SharedClauseInner {
    #[inline]
    fn is_subsumed(&self, rec: &ClauseRecord, sig: ClauseSig) -> bool {
        let not_rn = !sig.sig_n;
        let not_rp = !sig.sig_p;
        for (i, s) in self.sigs.iter().enumerate() {
            if ((s.sig_n & not_rn) | (s.sig_p & not_rp)) == 0
                && self.records[i].mask.subsumes(&rec.mask)
            {
                return true;
            }
        }
        false
    }
}

/// Multi-worker append-only clause broadcast hub with lock-free atomic length check,
/// compact 128-bit folded-signature subsumption pre-filter, and non-blocking
/// `try_read`/`try_write` synchronization for high-core-count scaling.
#[derive(Debug)]
pub(crate) struct SharedClauseHub {
    published_len: CachePadded<AtomicUsize>,
    cached_heap_bytes: CachePadded<AtomicUsize>,
    inner: RwLock<SharedClauseInner>,
}

impl SharedClauseHub {
    pub(crate) fn from_local(local: &FarkasClauseCache) -> Self {
        let mut records = Vec::with_capacity(local.len());
        local.export_records(&mut records);
        let mut sigs = Vec::with_capacity(records.len());
        for r in &records {
            sigs.push(ClauseSig::from_mask(&r.mask));
        }
        let init_bytes = records
            .capacity()
            .saturating_mul(std::mem::size_of::<ClauseRecord>())
            .saturating_add(
                sigs.capacity()
                    .saturating_mul(std::mem::size_of::<ClauseSig>()),
            )
            .saturating_add(
                records
                    .iter()
                    .fold(0usize, |acc, r| acc.saturating_add(r.mask.heap_bytes())),
            );
        let init_len = records.len();
        Self {
            published_len: CachePadded(AtomicUsize::new(init_len)),
            cached_heap_bytes: CachePadded(AtomicUsize::new(init_bytes)),
            inner: RwLock::new(SharedClauseInner { records, sigs }),
        }
    }

    #[inline]
    pub(crate) fn len_hint(&self) -> usize {
        self.published_len.0.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn heap_bytes(&self) -> usize {
        self.cached_heap_bytes.0.load(Ordering::Relaxed)
    }

    #[inline(never)]
    fn commit_heap_delta(
        &self,
        old_rec_cap: usize,
        old_sig_cap: usize,
        mask_bytes: usize,
        guard: &SharedClauseInner,
    ) {
        let delta_bytes = guard
            .records
            .capacity()
            .saturating_sub(old_rec_cap)
            .saturating_mul(std::mem::size_of::<ClauseRecord>())
            .saturating_add(
                guard
                    .sigs
                    .capacity()
                    .saturating_sub(old_sig_cap)
                    .saturating_mul(std::mem::size_of::<ClauseSig>()),
            )
            .saturating_add(mask_bytes);
        if delta_bytes > 0 {
            let prev = self.cached_heap_bytes.0.load(Ordering::Relaxed);
            self.cached_heap_bytes
                .0
                .store(prev.saturating_add(delta_bytes), Ordering::Relaxed);
        }
    }

    /// Attempt to publish a single clause without blocking. Returns `Err(rec)` on write-lock
    /// contention so callers can retain the clause in a local pending buffer instead of dropping it.
    #[inline(never)]
    pub(crate) fn try_publish_or_return(&self, rec: ClauseRecord) -> Result<bool, ClauseRecord> {
        let cap = if rec.mask.n_neg() > LONG_CLAUSE_NEG_CUTOFF {
            LONG_CLAUSE_MAX_CLAUSES
        } else {
            MAX_CLAUSES
        };
        if self.published_len.0.load(Ordering::Relaxed) >= cap {
            return Ok(false);
        }
        let Ok(mut guard) = self.inner.try_write() else {
            return Err(rec);
        };
        if guard.records.len() >= cap {
            return Ok(false);
        }
        let sig = ClauseSig::from_mask(&rec.mask);
        if guard.is_subsumed(&rec, sig) {
            return Ok(false);
        }
        let old_rec_cap = guard.records.capacity();
        let old_sig_cap = guard.sigs.capacity();
        let rec_mask_bytes = rec.mask.heap_bytes();
        guard.records.push(rec);
        guard.sigs.push(sig);
        self.commit_heap_delta(old_rec_cap, old_sig_cap, rec_mask_bytes, &guard);
        self.published_len
            .0
            .store(guard.records.len(), Ordering::Release);
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn publish(&self, rec: ClauseRecord) -> bool {
        self.try_publish_or_return(rec).unwrap_or(false)
    }

    /// Attempt a single non-blocking batch publish of buffered clauses. Leaves `pending` untouched
    /// on write-lock contention so clauses are never silently lost; clears `pending` once committed
    /// or once the hub reaches `MAX_CLAUSES`.
    #[inline(never)]
    pub(crate) fn publish_batch(&self, pending: &mut Vec<ClauseRecord>) -> usize {
        if pending.is_empty() {
            return 0;
        }
        if self.published_len.0.load(Ordering::Relaxed) >= MAX_CLAUSES {
            pending.clear();
            return 0;
        }
        let Ok(mut guard) = self.inner.try_write() else {
            return 0;
        };
        if guard.records.len() >= MAX_CLAUSES {
            pending.clear();
            return 0;
        }
        let old_rec_cap = guard.records.capacity();
        let old_sig_cap = guard.sigs.capacity();
        let mut mask_bytes = 0usize;
        let mut inserted = 0usize;
        for rec in pending.drain(..) {
            let cap = if rec.mask.n_neg() > LONG_CLAUSE_NEG_CUTOFF {
                LONG_CLAUSE_MAX_CLAUSES
            } else {
                MAX_CLAUSES
            };
            if guard.records.len() >= cap {
                if guard.records.len() >= MAX_CLAUSES {
                    break;
                }
                continue;
            }
            let sig = ClauseSig::from_mask(&rec.mask);
            if guard.is_subsumed(&rec, sig) {
                continue;
            }
            mask_bytes = mask_bytes.saturating_add(rec.mask.heap_bytes());
            guard.records.push(rec);
            guard.sigs.push(sig);
            inserted += 1;
        }
        if inserted > 0 {
            self.commit_heap_delta(old_rec_cap, old_sig_cap, mask_bytes, &guard);
            self.published_len
                .0
                .store(guard.records.len(), Ordering::Release);
        }
        inserted
    }

    #[inline]
    pub(crate) fn sync_into(&self, synced_len: &mut usize, local: &mut FarkasClauseCache) {
        if *synced_len >= self.len_hint() {
            return;
        }
        // Snapshot only the delta slice while holding the read lock, then release immediately
        // before running local watchlist insertions so writers are never starved at 64T.
        let batch = {
            let Ok(guard) = self.inner.try_read() else {
                return;
            };
            let end = guard.records.len();
            if *synced_len >= end {
                return;
            }
            let copied = guard.records[*synced_len..end].to_vec();
            *synced_len = end;
            copied
        };
        for rec in &batch {
            local.insert_record(rec);
        }
    }
}

#[inline(always)]
fn conservative_margin_f32(kappa: f64, denom: f64) -> f32 {
    if !(kappa > CERT_TOL && denom > 0.0 && denom.is_finite()) {
        return 0.0;
    }
    let val = (kappa / denom) * (1.0 - 1e-6);
    if !val.is_finite() || val <= 0.0 {
        return 0.0;
    }
    let f = val as f32;
    if !f.is_finite() || f <= 0.0 {
        return 0.0;
    }
    if (f as f64) > val {
        f32::from_bits(f.to_bits() - 1)
    } else {
        f
    }
}

#[inline]
fn solve_gram_in_place(gram: Tier1TriFactor<'_>, k: usize, rhs: &mut [f64]) -> bool {
    if k == 0 {
        return true;
    }
    match gram {
        Tier1TriFactor::Cholesky(l_a) => {
            if l_a.len() < k * k
                || (0..k).any(|r| {
                    let d = l_a[r * k + r];
                    !d.is_finite() || d <= 1e-14
                })
            {
                return false;
            }
            cholesky_solve_in_place(&l_a[..k * k], k, &mut rhs[..k]);
            true
        }
        Tier1TriFactor::MgsQr(r_mat) => {
            if r_mat.len() < k * k
                || (0..k).any(|r| {
                    let d = r_mat[r * k + r];
                    !d.is_finite() || d.abs() <= 1e-14
                })
            {
                return false;
            }
            for i in 0..k {
                let mut s = rhs[i];
                for m in 0..i {
                    s = fmadd(-r_mat[m * k + i], rhs[m], s);
                }
                rhs[i] = s / r_mat[i * k + i];
            }
            for i in (0..k).rev() {
                let mut s = rhs[i];
                for j in (i + 1)..k {
                    s = fmadd(-r_mat[i * k + j], rhs[j], s);
                }
                rhs[i] = s / r_mat[i * k + i];
            }
            true
        }
    }
}

#[inline(always)]
fn key_to_fixed_mask<const W: usize>(key: &ActiveSetKey) -> Option<FixedMask<W>> {
    if W == 1 {
        return match *key {
            ActiveSetKey::U64(b) => {
                let mut out = [0u64; W];
                out[0] = b;
                Some(FixedMask(out))
            }
            _ => None,
        };
    }
    let mut out = [0u64; W];
    match key {
        ActiveSetKey::U64(b) => out[0] = *b,
        ActiveSetKey::U128(ws) => {
            out[0] = ws[0];
            out[1] = ws[1];
        }
        ActiveSetKey::U256(ws) if W >= 4 => out[..4].copy_from_slice(ws),
        ActiveSetKey::Dyn(ws) if ws.len() <= W => out[..ws.len()].copy_from_slice(ws),
        _ => return None,
    }
    Some(FixedMask(out))
}

#[inline(always)]
fn with_key_words<R>(key: &ActiveSetKey, f: impl FnOnce(&[u64]) -> R) -> R {
    match key {
        ActiveSetKey::U64(w) => f(&[*w]),
        ActiveSetKey::U128(ws) => f(ws),
        ActiveSetKey::U256(ws) => f(ws),
        ActiveSetKey::Dyn(ws) => f(ws),
    }
}

#[inline(always)]
fn lits_to_words<const W: usize>(lits: &[u16]) -> [u64; W] {
    let mut out = [0u64; W];
    for &idx in lits {
        let u = idx as usize;
        out[u >> 6] |= 1u64 << (u & 63);
    }
    out
}

use crate::visited::mix64;

#[derive(Clone, Debug)]
enum ClauseStoreBackend {
    Disabled,
    M64(Option<Box<BitMaskStore<1>>>),
    M128(Option<Box<BitMaskStore<2>>>),
    M256(Option<Box<BitMaskStore<4>>>),
    M512(Option<Box<BitMaskStore<8>>>),
    Sparse(Option<Box<SparseClauseStore>>),
}

macro_rules! for_each_store_ref {
    ($store:expr, $s:ident => $body:expr, $default:expr) => {
        match $store {
            ClauseStoreBackend::M64(Some($s)) => $body,
            ClauseStoreBackend::M128(Some($s)) => $body,
            ClauseStoreBackend::M256(Some($s)) => $body,
            ClauseStoreBackend::M512(Some($s)) => $body,
            ClauseStoreBackend::Sparse(Some($s)) => $body,
            _ => $default,
        }
    };
}

/// Reusable scratch buffers for clause learning (never cloned across workers).
#[derive(Clone, Debug, Default)]
struct LearnScratch {
    sat_fail_streak: u32,
    sat_skip_rem: u32,
    seen_z_hashes: Vec<u64>,
    z_sparse_buf: Vec<(usize, f64)>,
    base_rhs_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
    shift_mask_buf: Vec<bool>,
    uz_buf: Vec<f64>,
    uz_abs_buf: Vec<f64>,
    nz_cols_buf: Vec<u32>,
    pos_lits_buf: Vec<u16>,
    alpha_buf: Vec<f64>,
    beta_buf: Vec<(usize, f64)>,
    r_work_buf: Vec<f64>,
    g_th_buf: Vec<f64>,
    g_abs_buf: Vec<f64>,
    tier2_q_buf: Vec<f64>,
    tier2_r_buf: Vec<f64>,
}

impl LearnScratch {
    fn memory_bytes(&self) -> usize {
        (self.seen_z_hashes.capacity()
            + self.base_rhs_buf.capacity()
            + self.rhs_buf.capacity()
            + self.uz_buf.capacity()
            + self.uz_abs_buf.capacity()
            + self.alpha_buf.capacity()
            + self.r_work_buf.capacity()
            + self.g_th_buf.capacity()
            + self.g_abs_buf.capacity()
            + self.tier2_q_buf.capacity()
            + self.tier2_r_buf.capacity())
            * 8
            + self.shift_mask_buf.capacity()
            + self.nz_cols_buf.capacity() * 4
            + self.pos_lits_buf.capacity() * 2
            + (self.z_sparse_buf.capacity() + self.beta_buf.capacity())
                * std::mem::size_of::<(usize, f64)>()
    }
}

enum CertifyOut {
    Certified {
        neg_lits: [u16; MAX_NEG_LITS_SPARSE_USIZE],
        n_neg: usize,
        s_mu: f32,
        s_lam: f32,
        gamma_kz: f64,
        whiten_kz_err: f64,
        z_au_l1: f64,
        z_eq_a_l1: f64,
        ortho_skip_ok: bool,
    },
    PosOverflow {
        gamma_kz: f64,
        whiten_kz_err: f64,
        z_au_l1: f64,
        z_eq_a_l1: f64,
        ortho_skip_ok: bool,
    },
    Failed,
}

/// Worker-local Farkas clause store covering `m = 1..=65,534` via unified generic
/// `BitMaskStore<W>` (`m <= 512`) and `SparseClauseStore` (`m = 513..=65,534`).
#[derive(Clone, Debug)]
pub struct FarkasClauseCache {
    n_clauses: usize,
    store: ClauseStoreBackend,
    m: usize,
    n_red: usize,
    p_eff: usize,
    max_pos_lits: u32,
    gamma_whiten: f64,
    exact_ortho_zero_skip: bool,
    has_eq: bool,
    sc: LearnScratch,
    pending_publish: Vec<ClauseRecord>,
}

impl FarkasClauseCache {
    #[cfg(test)]
    pub fn new(prob: &NormalizedProblem<'_>) -> Self {
        Self::new_with_whiten_and_eq(prob, None, None, None, false)
    }

    pub(crate) fn new_with_whiten_and_eq(
        prob: &NormalizedProblem<'_>,
        whiten_err: Option<&crate::kkt::WhitenErrorPrecomp>,
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        w_input_scale: Option<&[f64]>,
        h_diag_exact_ortho_safe: bool,
    ) -> Self {
        let p_sqrt = (prob.p_eff.max(1) as f64).sqrt();
        let base_whiten = if let Some(w) = whiten_err.filter(|w| w.valid) {
            let base_diag = 2.0 * p_sqrt * ((prob.n_red + prob.p_eff + 8) as f64) * f64::EPSILON;
            (2.0 * w.c_w_eff).max(base_diag)
        } else {
            let cond_lh = crate::kkt::eff_whitening_cond_lh(prob);
            2.0 * p_sqrt * ((prob.n_red + prob.p_eff + 8) as f64) * f64::EPSILON * cond_lh * cond_lh
        };
        let (eq_ok, eq_drift) = if prob.rank_eq == 0 {
            (true, 0.0)
        } else if let Some(eq) = eq_pre.filter(|e| e.valid) {
            let base = eq.eq_farkas_global_base;
            let has_usable_row = eq.eq_w_err.len() == prob.m_ineq
                && eq.eq_a_err.len() == prob.m_ineq
                && w_input_scale.is_some_and(|ws| {
                    ws.len() == prob.m_ineq
                        && (0..prob.m_ineq).any(|i| {
                            let wi = ws[i];
                            let we = eq.eq_w_err[i];
                            let ae = eq.eq_a_err[i];
                            wi > 0.0
                                && wi.is_finite()
                                && we.is_finite()
                                && we >= 0.0
                                && we / wi < 0.01
                                && ae.is_finite()
                                && (0.0..0.01).contains(&ae)
                        })
                });
            (
                base.is_finite()
                    && (0.0..0.01).contains(&base)
                    && eq.z_leak_beta.is_finite()
                    && eq.z_leak_beta >= 0.0
                    && eq.z_leak_beta < 1e-6
                    && eq.eq_qr_rcond >= 1e-10
                    && eq.eq_dz0_ub.is_finite()
                    && eq.eq_pinv_fro.is_finite()
                    && has_usable_row,
                base,
            )
        } else {
            (false, f64::INFINITY)
        };
        let gamma_whiten_raw = base_whiten + 2.0 * eq_drift;
        let enabled = prob.l_h.is_some()
            && prob.cond_l_h.is_finite()
            && prob.cond_l_h <= 1e4
            && eq_ok
            && gamma_whiten_raw.is_finite()
            && gamma_whiten_raw < 0.05
            && prob.n_red > 0
            && prob.p_eff > 0
            && prob.raw.n_eq == prob.rank_eq
            && (1..=MAX_M_INEQ).contains(&prob.m_ineq);
        let m = if enabled { prob.m_ineq } else { 0 };
        let store = match m {
            0 => ClauseStoreBackend::Disabled,
            1..=64 => ClauseStoreBackend::M64(None),
            65..=128 => ClauseStoreBackend::M128(None),
            129..=256 => ClauseStoreBackend::M256(None),
            257..=512 => ClauseStoreBackend::M512(None),
            _ => ClauseStoreBackend::Sparse(None),
        };
        Self {
            n_clauses: 0,
            store,
            m,
            n_red: if enabled { prob.n_red } else { 0 },
            p_eff: if enabled { prob.p_eff } else { 0 },
            max_pos_lits: if enabled {
                if m > 512 {
                    (m * 3 / 5).clamp(128, 1024) as u32
                } else {
                    (m * 3 / 4).clamp(32, 384) as u32
                }
            } else {
                0
            },
            gamma_whiten: if enabled { gamma_whiten_raw } else { 0.0 },
            exact_ortho_zero_skip: enabled && h_diag_exact_ortho_safe && prob.raw.n_eq == 0,
            has_eq: prob.rank_eq > 0,
            sc: LearnScratch::default(),
            pending_publish: Vec::new(),
        }
    }

    /// Clone learned clauses into a fresh worker cache without copying temporary learning scratch.
    pub(crate) fn clone_for_worker(&self) -> Self {
        Self {
            n_clauses: self.n_clauses,
            store: self.store.clone(),
            m: self.m,
            n_red: self.n_red,
            p_eff: self.p_eff,
            max_pos_lits: self.max_pos_lits,
            gamma_whiten: self.gamma_whiten,
            exact_ortho_zero_skip: self.exact_ortho_zero_skip,
            has_eq: self.has_eq,
            sc: LearnScratch::default(),
            pending_publish: Vec::new(),
        }
    }

    #[inline(always)]
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self.store, ClauseStoreBackend::Disabled)
    }
    #[inline(always)]
    pub(crate) fn is_unit_prop_enabled(&self) -> bool {
        self.is_enabled()
    }
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn can_learn(&self) -> bool {
        self.is_enabled()
    }
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.n_clauses
    }

    #[inline]
    pub(crate) fn try_consume_learn_budget(&mut self, active_ineq: &[usize]) -> bool {
        if !self.is_enabled() {
            return false;
        }
        if active_ineq.len() <= LONG_CLAUSE_NEG_CUTOFF as usize {
            return true;
        }
        let (saturated, dead_active) = for_each_store_ref!(
            &self.store,
            s => s.is_saturated_for_active(active_ineq),
            (false, false)
        );
        if saturated && dead_active {
            return false;
        }
        if self.sc.sat_skip_rem > 0 {
            self.sc.sat_skip_rem -= 1;
            return false;
        }
        true
    }

    #[inline]
    fn record_learn_outcome(&mut self, active_ineq: &[usize], inserted: bool) -> bool {
        if inserted {
            self.sc.sat_fail_streak = 0;
            self.sc.sat_skip_rem = 0;
        } else if active_ineq.len() > LONG_CLAUSE_NEG_CUTOFF as usize {
            let (saturated, _) = for_each_store_ref!(
                &self.store,
                s => s.is_saturated_for_active(active_ineq),
                (false, false)
            );
            self.sc.sat_fail_streak = self.sc.sat_fail_streak.saturating_add(1);
            if saturated {
                self.sc.sat_skip_rem = (1u32 << self.sc.sat_fail_streak.min(5)) - 1;
            } else if self.sc.sat_fail_streak > 16 {
                self.sc.sat_skip_rem = (1u32 << (self.sc.sat_fail_streak - 16).min(3)) - 1;
            }
        }
        inserted
    }

    pub(crate) fn export_records(&self, out: &mut Vec<ClauseRecord>) {
        for_each_store_ref!(&self.store, s => s.export_records(out), ());
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let pending_b = self
            .pending_publish
            .capacity()
            .saturating_mul(std::mem::size_of::<ClauseRecord>())
            .saturating_add(
                self.pending_publish
                    .iter()
                    .fold(0usize, |acc, r| acc.saturating_add(r.mask.heap_bytes())),
            );
        for_each_store_ref!(&self.store, s => s.memory_bytes(), 0)
            .saturating_add(self.sc.memory_bytes())
            .saturating_add(pending_b)
    }

    #[inline(always)]
    pub(crate) fn pending_publish_is_empty(&self) -> bool {
        self.pending_publish.is_empty()
    }

    #[inline(never)]
    pub(crate) fn flush_pending_publish(&mut self, hub: &SharedClauseHub) {
        if !self.pending_publish.is_empty() {
            hub.publish_batch(&mut self.pending_publish);
        }
    }

    #[cold]
    #[inline(never)]
    fn buffer_pending_clause_into(pending: &mut Vec<ClauseRecord>, rec: ClauseRecord) {
        if pending.len() < MAX_PENDING_PUBLISH {
            pending.push(rec);
            return;
        }
        // Prefer retaining shorter clauses (smaller `n_neg`, tie-break smaller `n_pos`).
        let new_key = (rec.mask.neg_len(), rec.mask.pos_len());
        let mut worst_idx = None;
        let mut worst_key = new_key;
        for (i, ex) in pending.iter().enumerate() {
            let k = (ex.mask.neg_len(), ex.mask.pos_len());
            if k > worst_key {
                worst_key = k;
                worst_idx = Some(i);
            }
        }
        if let Some(idx) = worst_idx {
            pending[idx] = rec;
        }
    }

    #[cold]
    #[inline(never)]
    fn queue_or_publish_clause_into(
        pending: &mut Vec<ClauseRecord>,
        hub: &SharedClauseHub,
        rec: ClauseRecord,
    ) {
        if hub.len_hint() >= MAX_CLAUSES {
            pending.clear();
            return;
        }
        if pending.is_empty() {
            if let Err(unpub) = hub.try_publish_or_return(rec) {
                Self::buffer_pending_clause_into(pending, unpub);
            }
        } else {
            Self::buffer_pending_clause_into(pending, rec);
            hub.publish_batch(pending);
        }
    }

    #[cfg(test)]
    fn queue_or_publish_clause(&mut self, hub: &SharedClauseHub, rec: ClauseRecord) {
        Self::queue_or_publish_clause_into(&mut self.pending_publish, hub, rec);
    }

    pub(crate) fn clear_and_shrink(&mut self) {
        self.n_clauses = 0;
        match &mut self.store {
            ClauseStoreBackend::Disabled => {}
            ClauseStoreBackend::M64(s) => *s = None,
            ClauseStoreBackend::M128(s) => *s = None,
            ClauseStoreBackend::M256(s) => *s = None,
            ClauseStoreBackend::M512(s) => *s = None,
            ClauseStoreBackend::Sparse(s) => *s = None,
        }
        self.sc = LearnScratch::default();
        self.pending_publish = Vec::new();
    }

    #[inline(always)]
    fn max_neg_lits(&self) -> usize {
        if self.m > 512 {
            MAX_NEG_LITS_SPARSE_USIZE
        } else {
            MAX_NEG_LITS_USIZE
        }
    }

    #[inline]
    fn can_accept_lits(&self, neg_lits: &[u16]) -> bool {
        self.is_enabled()
            && for_each_store_ref!(&self.store, s => s.can_accept_lits(neg_lits), true)
    }

    pub(crate) fn insert_record(&mut self, rec: &ClauseRecord) -> bool {
        let (m, max_pos) = (self.m, self.max_pos_lits);
        let (ins, new_len) = match (&mut self.store, &rec.mask) {
            (ClauseStoreBackend::M64(slot), ClauseMask::W1(nm, pm)) => {
                let s = slot.get_or_insert_with(|| Box::new(BitMaskStore::new(m)));
                let ins = s.insert(FixedMask(*nm), FixedMask(*pm), rec.s_mu, rec.s_lam, max_pos);
                (ins, s.n_clauses)
            }
            (ClauseStoreBackend::M128(slot), ClauseMask::W2(nm, pm)) => {
                let s = slot.get_or_insert_with(|| Box::new(BitMaskStore::new(m)));
                let ins = s.insert(FixedMask(*nm), FixedMask(*pm), rec.s_mu, rec.s_lam, max_pos);
                (ins, s.n_clauses)
            }
            (ClauseStoreBackend::M256(slot), ClauseMask::W4(nm, pm)) => {
                let s = slot.get_or_insert_with(|| Box::new(BitMaskStore::new(m)));
                let ins = s.insert(FixedMask(*nm), FixedMask(*pm), rec.s_mu, rec.s_lam, max_pos);
                (ins, s.n_clauses)
            }
            (ClauseStoreBackend::M512(slot), ClauseMask::W8(b)) => {
                let s = slot.get_or_insert_with(|| Box::new(BitMaskStore::new(m)));
                let ins = s.insert(FixedMask(b.0), FixedMask(b.1), rec.s_mu, rec.s_lam, max_pos);
                (ins, s.n_clauses)
            }
            (
                ClauseStoreBackend::Sparse(slot),
                ClauseMask::Sparse {
                    neg, n_neg, pos, ..
                },
            ) => {
                let nn = *n_neg as usize;
                if nn > MAX_NEG_LITS_SPARSE_USIZE {
                    return false;
                }
                let s = slot.get_or_insert_with(|| Box::new(SparseClauseStore::new(m)));
                let ins = s.insert(&neg[..nn], pos, rec.s_mu, rec.s_lam, max_pos);
                (ins, s.n_clauses)
            }
            _ => return false,
        };
        self.n_clauses = new_len;
        ins
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_bitmask_and_publish<const W: usize>(
        slot: &mut Option<Box<BitMaskStore<W>>>,
        m: usize,
        max_pos: u32,
        neg_lits: &[u16],
        pos_lits: &[u16],
        s_mu: f32,
        s_lam: f32,
        hub: Option<&SharedClauseHub>,
        pending: &mut Vec<ClauseRecord>,
    ) -> (bool, usize)
    where
        MaskCfg: MaskConfig<W>,
    {
        let (nm, pm) = (lits_to_words::<W>(neg_lits), lits_to_words::<W>(pos_lits));
        let s = slot.get_or_insert_with(|| Box::new(BitMaskStore::new(m)));
        let ins = s.insert(FixedMask(nm), FixedMask(pm), s_mu, s_lam, max_pos);
        let new_len = s.n_clauses;
        if ins {
            if let Some(h) = hub {
                Self::queue_or_publish_clause_into(
                    pending,
                    h,
                    ClauseRecord {
                        mask: <MaskCfg as MaskConfig<W>>::to_clause_mask(nm, pm),
                        s_mu,
                        s_lam,
                    },
                );
            }
        }
        (ins, new_len)
    }

    fn insert_and_maybe_publish_lits(
        &mut self,
        neg_lits: &[u16],
        s_mu: f32,
        s_lam: f32,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        let (m, max_pos, pos_lits) = (self.m, self.max_pos_lits, self.sc.pos_lits_buf.as_slice());
        let pending = &mut self.pending_publish;
        let (ins, new_len) = match &mut self.store {
            ClauseStoreBackend::Disabled => return false,
            ClauseStoreBackend::M64(s) => Self::insert_bitmask_and_publish(
                s, m, max_pos, neg_lits, pos_lits, s_mu, s_lam, hub, pending,
            ),
            ClauseStoreBackend::M128(s) => Self::insert_bitmask_and_publish(
                s, m, max_pos, neg_lits, pos_lits, s_mu, s_lam, hub, pending,
            ),
            ClauseStoreBackend::M256(s) => Self::insert_bitmask_and_publish(
                s, m, max_pos, neg_lits, pos_lits, s_mu, s_lam, hub, pending,
            ),
            ClauseStoreBackend::M512(s) => Self::insert_bitmask_and_publish(
                s, m, max_pos, neg_lits, pos_lits, s_mu, s_lam, hub, pending,
            ),
            ClauseStoreBackend::Sparse(slot) => {
                let s = slot.get_or_insert_with(|| Box::new(SparseClauseStore::new(m)));
                let ins = s.insert(neg_lits, pos_lits, s_mu, s_lam, max_pos);
                let new_len = s.n_clauses;
                if ins {
                    if let Some(h) = hub {
                        let mut neg_arr = [0u16; MAX_NEG_LITS_SPARSE_USIZE];
                        let mut sig_n = 0u64;
                        for (i, &u) in neg_lits.iter().enumerate() {
                            neg_arr[i] = u;
                            sig_n |= 1u64 << ((u as usize) & 63);
                        }
                        Self::queue_or_publish_clause_into(
                            pending,
                            h,
                            ClauseRecord {
                                mask: ClauseMask::Sparse {
                                    neg: neg_arr,
                                    n_neg: neg_lits.len() as u8,
                                    sig_n,
                                    pos: pos_lits.into(),
                                },
                                s_mu,
                                s_lam,
                            },
                        );
                    }
                }
                (ins, new_len)
            }
        };
        self.n_clauses = new_len;
        ins
    }

    /// Candidate infeasibility check: returns `true` when any certified clause satisfies
    /// `N subseteq C` and `P cap C == empty`.
    #[inline(always)]
    pub(crate) fn is_cand_infeasible(&self, key: &ActiveSetKey) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        if let ClauseStoreBackend::M64(ref slot) = self.store {
            let Some(ref s) = slot else {
                return false;
            };
            let ActiveSetKey::U64(a) = *key else {
                return false;
            };
            return s.is_infeasible(FixedMask([a]));
        }
        match &self.store {
            ClauseStoreBackend::M128(Some(s)) => {
                key_to_fixed_mask::<2>(key).is_some_and(|a| s.is_infeasible(a))
            }
            ClauseStoreBackend::M256(Some(s)) => {
                key_to_fixed_mask::<4>(key).is_some_and(|a| s.is_infeasible(a))
            }
            ClauseStoreBackend::M512(Some(s)) => {
                key_to_fixed_mask::<8>(key).is_some_and(|a| s.is_infeasible(a))
            }
            ClauseStoreBackend::Sparse(Some(s)) => with_key_words(key, |ws| s.is_infeasible(ws)),
            _ => false,
        }
    }

    /// Zero-allocation raw-words infeasibility check for Stage-2 `ActiveSetKey::Dyn` probing.
    #[inline(always)]
    pub(crate) fn is_cand_words_infeasible(&self, words: &[u64]) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        match &self.store {
            ClauseStoreBackend::M64(Some(s)) => {
                s.is_infeasible(FixedMask([words.first().copied().unwrap_or(0)]))
            }
            ClauseStoreBackend::M128(Some(s)) => {
                let mut out = [0u64; 2];
                let n = words.len().min(2);
                out[..n].copy_from_slice(&words[..n]);
                s.is_infeasible(FixedMask(out))
            }
            ClauseStoreBackend::M256(Some(s)) => {
                let mut out = [0u64; 4];
                let n = words.len().min(4);
                out[..n].copy_from_slice(&words[..n]);
                s.is_infeasible(FixedMask(out))
            }
            ClauseStoreBackend::M512(Some(s)) => {
                let mut out = [0u64; 8];
                let n = words.len().min(8);
                out[..n].copy_from_slice(&words[..n]);
                s.is_infeasible(FixedMask(out))
            }
            ClauseStoreBackend::Sparse(Some(s)) => s.is_infeasible(words),
            _ => false,
        }
    }

    /// Unit-propagation margin screening for `m = 1..=65,534`.
    #[inline]
    pub(crate) fn screen_implied_redundant(
        &self,
        key: &ActiveSetKey,
        mu_s_lo: &mut [f32],
        lam_s_lo: &mut [f32],
    ) -> bool {
        if self.n_clauses == 0 {
            return false;
        }
        if let ClauseStoreBackend::M64(ref slot) = self.store {
            let Some(ref s) = slot else {
                return false;
            };
            let ActiveSetKey::U64(a) = *key else {
                return false;
            };
            return s.screen_implied_redundant(FixedMask([a]), mu_s_lo, lam_s_lo);
        }
        match &self.store {
            ClauseStoreBackend::M128(Some(s)) => key_to_fixed_mask::<2>(key)
                .is_some_and(|a| s.screen_implied_redundant(a, mu_s_lo, lam_s_lo)),
            ClauseStoreBackend::M256(Some(s)) => key_to_fixed_mask::<4>(key)
                .is_some_and(|a| s.screen_implied_redundant(a, mu_s_lo, lam_s_lo)),
            ClauseStoreBackend::M512(Some(s)) => key_to_fixed_mask::<8>(key)
                .is_some_and(|a| s.screen_implied_redundant(a, mu_s_lo, lam_s_lo)),
            ClauseStoreBackend::Sparse(Some(s)) => {
                with_key_words(key, |ws| s.screen_implied_redundant(ws, mu_s_lo, lam_s_lo))
            }
            _ => false,
        }
    }

    /// Unpack a sparse Chebyshev LP Farkas ray into `(alpha, beta)` weights and certify the clause.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn learn_from_kkt_farkas(
        &mut self,
        active_ineq: &[usize],
        gram: Tier1TriFactor<'_>,
        f_lam_tilde: &[f64],
        f_u: &[f64],
        cert_rows: &[(u32, f64)],
        row_offset: usize,
        row_kinds: &[RowKind],
        raw_grad_norms: Option<&[f64]>,
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        if !self.is_enabled() || cert_rows.is_empty() {
            return false;
        }
        let (k, n_red, p_eff) = (active_ineq.len(), self.n_red, self.p_eff);
        if f_lam_tilde.len() != k * p_eff {
            return false;
        }
        let gn_aligned = raw_grad_norms.filter(|g| g.len() == row_kinds.len());
        self.sc.alpha_buf.resize(k, 0.0);
        self.sc.alpha_buf.fill(0.0);
        self.sc.beta_buf.clear();
        let mut r_stack = [0.0f64; 32];
        if p_eff > 32 {
            self.sc.r_work_buf.resize(p_eff, 0.0);
        }

        for &(orig_u32, y_q) in cert_rows {
            if !y_q.is_finite() || y_q <= 0.0 {
                continue;
            }
            let Some(row_idx) = (orig_u32 as usize).checked_add(row_offset) else {
                return false;
            };
            let Some(&rk) = row_kinds.get(row_idx) else {
                return false;
            };
            let cached_gn = gn_aligned
                .and_then(|g| g.get(row_idx))
                .copied()
                .filter(|&gn| gn > 0.0 && gn.is_finite());
            match rk {
                RowKind::DomainPoly(_) => return false,
                RowKind::DomainBox(_, _) => continue,
                RowKind::Dual(act_idx) => {
                    let Some(r) = active_ineq.iter().position(|&x| x == act_idx as usize) else {
                        return false;
                    };
                    let nrm = match cached_gn {
                        Some(gn) => gn,
                        None => f_lam_tilde[r * p_eff..(r + 1) * p_eff]
                            .iter()
                            .fold(0.0f64, |s, &v| fmadd(v, v, s))
                            .sqrt(),
                    };
                    if !nrm.is_finite() || nrm <= 0.0 {
                        return false;
                    }
                    self.sc.alpha_buf[r] += y_q / nrm;
                }
                RowKind::Inactive(j) => {
                    let j = j as usize;
                    if j >= self.m || f_u.len() != n_red * p_eff {
                        return false;
                    }
                    let nrm = match cached_gn {
                        Some(gn) => gn,
                        None => {
                            let r_buf = if p_eff <= 32 {
                                &mut r_stack[..p_eff]
                            } else {
                                &mut self.sc.r_work_buf[..p_eff]
                            };
                            for t in 0..p_eff {
                                r_buf[t] = -w_th_unit[j * p_eff + t];
                            }
                            let au_j = &a_u_unit[j * n_red..(j + 1) * n_red];
                            for c in 0..n_red {
                                let aij = au_j[c];
                                if aij != 0.0 {
                                    let fu_c = &f_u[c * p_eff..(c + 1) * p_eff];
                                    for t in 0..p_eff {
                                        r_buf[t] = fmadd(aij, fu_c[t], r_buf[t]);
                                    }
                                }
                            }
                            r_buf.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt()
                        }
                    };
                    if !nrm.is_finite() || nrm <= 0.0 {
                        return false;
                    }
                    let w_j = y_q / nrm;
                    if let Some(ex) = self.sc.beta_buf.iter_mut().find(|x| x.0 == j) {
                        ex.1 += w_j;
                    } else {
                        self.sc.beta_buf.push((j, w_j));
                    }
                }
            }
        }
        self.solve_and_commit_from_buffers(
            active_ineq,
            gram,
            a_u_unit,
            a_u_norms,
            w_const_unit,
            w_th_unit,
            w_input_scale,
            eq_pre,
            hub,
        )
    }

    /// Learn a clause directly from a 0-LP constant/box infeasible dual or inactive primal row
    /// (Tier-1 when `gram` is `Some`, Tier-2 MGS when `gram` is `None`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn learn_from_const_row(
        &mut self,
        active_ineq: &[usize],
        gram: Option<Tier1TriFactor<'_>>,
        fail: ConstFail,
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        let k = active_ineq.len();
        let enabled = if gram.is_some() {
            self.is_enabled()
        } else {
            self.is_unit_prop_enabled()
        };
        if !enabled {
            return false;
        }
        match fail {
            ConstFail::DualSlot(slot) if slot >= k => return false,
            ConstFail::InactiveIneq(ineq) if ineq >= self.m => return false,
            _ => {}
        }
        if gram.is_none() && !self.try_consume_learn_budget(active_ineq) {
            return false;
        }
        self.sc.alpha_buf.resize(k, 0.0);
        self.sc.alpha_buf.fill(0.0);
        self.sc.beta_buf.clear();
        match fail {
            ConstFail::DualSlot(slot) => self.sc.alpha_buf[slot] = 1.0,
            ConstFail::InactiveIneq(ineq) => self.sc.beta_buf.push((ineq, 1.0)),
        }
        match gram {
            Some(g) => self.solve_and_commit_from_buffers(
                active_ineq,
                g,
                a_u_unit,
                a_u_norms,
                w_const_unit,
                w_th_unit,
                w_input_scale,
                eq_pre,
                hub,
            ),
            None => self.solve_and_commit_from_tier2_mgs(
                active_ineq,
                a_u_unit,
                a_u_norms,
                w_const_unit,
                w_th_unit,
                w_input_scale,
                eq_pre,
                hub,
            ),
        }
    }

    /// Build a quick two-pass MGS `R` factor of `A_{u,unit,A}^T` into internal scratch buffers.
    fn factor_mgs_r_for_tier2(
        &mut self,
        active_ineq: &[usize],
        a_u_unit: &[f64],
        a_u_norms: &[f64],
    ) -> bool {
        let (k, n_red) = (active_ineq.len(), self.n_red);
        if k == 0 {
            return true;
        }
        if k > n_red
            || a_u_unit.len() != self.m * n_red
            || active_ineq
                .iter()
                .any(|&idx| idx >= self.m || !(a_u_norms[idx] > 0.0 && a_u_norms[idx].is_finite()))
        {
            return false;
        }
        self.sc.tier2_q_buf.resize(k * n_red, 0.0);
        self.sc.tier2_r_buf.resize(k * k, 0.0);
        self.sc.tier2_r_buf.fill(0.0);
        for j in 0..k {
            let idx_j = active_ineq[j];
            self.sc.tier2_q_buf[j * n_red..(j + 1) * n_red]
                .copy_from_slice(&a_u_unit[idx_j * n_red..(idx_j + 1) * n_red]);
            for _pass in 0..2 {
                for i in 0..j {
                    let (qi, qj) = (i * n_red, j * n_red);
                    let mut dot = 0.0f64;
                    for d in 0..n_red {
                        dot = fmadd(
                            self.sc.tier2_q_buf[qi + d],
                            self.sc.tier2_q_buf[qj + d],
                            dot,
                        );
                    }
                    for d in 0..n_red {
                        self.sc.tier2_q_buf[qj + d] = fmadd(
                            -dot,
                            self.sc.tier2_q_buf[qi + d],
                            self.sc.tier2_q_buf[qj + d],
                        );
                    }
                    self.sc.tier2_r_buf[i * k + j] += dot;
                }
            }
            let qj = &mut self.sc.tier2_q_buf[j * n_red..(j + 1) * n_red];
            let r_jj = qj.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
            if !r_jj.is_finite() || r_jj <= 1e-13 {
                return false;
            }
            self.sc.tier2_r_buf[j * k + j] = r_jj;
            let inv = 1.0 / r_jj;
            for v in qj.iter_mut() {
                *v *= inv;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_and_commit_from_tier2_mgs(
        &mut self,
        active_ineq: &[usize],
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        if !self.factor_mgs_r_for_tier2(active_ineq, a_u_unit, a_u_norms) {
            return false;
        }
        let k = active_ineq.len();
        let r_buf = std::mem::take(&mut self.sc.tier2_r_buf);
        let ok = self.solve_and_commit_from_buffers(
            active_ineq,
            Tier1TriFactor::MgsQr(&r_buf[..k * k]),
            a_u_unit,
            a_u_norms,
            w_const_unit,
            w_th_unit,
            w_input_scale,
            eq_pre,
            hub,
        );
        self.sc.tier2_r_buf = r_buf;
        ok
    }

    /// Learn a clause from a Tier-2 unwhitened Chebyshev LP Farkas ray.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn learn_from_tier2_farkas(
        &mut self,
        prob: &NormalizedProblem<'_>,
        active_ineq: &[usize],
        f_lam_unw: &[f64],
        f_z_red: &[f64],
        cert_rows: &[(u32, f64)],
        row_kinds: &[RowKind],
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        let (k, n_red, p_eff) = (active_ineq.len(), self.n_red, self.p_eff);
        if !self.is_unit_prop_enabled()
            || cert_rows.is_empty()
            || f_lam_unw.len() < k * p_eff
            || !self.try_consume_learn_budget(active_ineq)
        {
            return false;
        }
        self.sc.alpha_buf.resize(k, 0.0);
        self.sc.alpha_buf.fill(0.0);
        self.sc.beta_buf.clear();
        let mut r_stack = [0.0f64; 32];
        if p_eff > 32 {
            self.sc.r_work_buf.resize(p_eff, 0.0);
        }

        for &(orig_u32, y_q) in cert_rows {
            if !y_q.is_finite() || y_q <= 0.0 {
                continue;
            }
            let Some(&rk) = row_kinds.get(orig_u32 as usize) else {
                return false;
            };
            match rk {
                RowKind::DomainPoly(_) => return false,
                RowKind::DomainBox(_, _) => continue,
                RowKind::Dual(act_idx) => {
                    let act_idx = act_idx as usize;
                    if act_idx >= self.m {
                        return false;
                    }
                    let Some(r) = active_ineq.iter().position(|&x| x == act_idx) else {
                        return false;
                    };
                    let au_nrm = a_u_norms[act_idx];
                    let nrm = f_lam_unw[r * p_eff..(r + 1) * p_eff]
                        .iter()
                        .fold(0.0f64, |s, &v| fmadd(v, v, s))
                        .sqrt();
                    if !au_nrm.is_finite() || au_nrm <= 0.0 || !nrm.is_finite() || nrm <= 0.0 {
                        return false;
                    }
                    self.sc.alpha_buf[r] += y_q / (nrm * au_nrm);
                }
                RowKind::Inactive(j) => {
                    let j = j as usize;
                    if j >= self.m || f_z_red.len() < n_red * p_eff {
                        return false;
                    }
                    let r_buf = if p_eff <= 32 {
                        &mut r_stack[..p_eff]
                    } else {
                        &mut self.sc.r_work_buf[..p_eff]
                    };
                    for t in 0..p_eff {
                        r_buf[t] = -prob.b_th_ineq[j * p_eff + t];
                    }
                    let a_row = &prob.a_ineq[j * n_red..(j + 1) * n_red];
                    for c in 0..n_red {
                        let aij = a_row[c];
                        if aij != 0.0 {
                            let fz_c = &f_z_red[c * p_eff..(c + 1) * p_eff];
                            for t in 0..p_eff {
                                r_buf[t] = fmadd(aij, fz_c[t], r_buf[t]);
                            }
                        }
                    }
                    let nrm = r_buf.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
                    let an_j = a_u_norms[j];
                    if !an_j.is_finite() || an_j < 0.0 {
                        return false;
                    }
                    let scale_j = if an_j > 0.0 { an_j } else { 1.0 };
                    let w_j = if nrm.is_finite() && nrm > 0.0 {
                        y_q * scale_j / nrm
                    } else {
                        0.0
                    };
                    if !w_j.is_finite() || w_j <= 0.0 {
                        return false;
                    }
                    if let Some(ex) = self.sc.beta_buf.iter_mut().find(|x| x.0 == j) {
                        ex.1 += w_j;
                    } else {
                        self.sc.beta_buf.push((j, w_j));
                    }
                }
            }
        }
        self.solve_and_commit_from_tier2_mgs(
            active_ineq,
            a_u_unit,
            a_u_norms,
            w_const_unit,
            w_th_unit,
            w_input_scale,
            eq_pre,
            hub,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_row_kz_hi_from_scratch(
        &self,
        k_idx: usize,
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        gamma_kz: f64,
        whiten_kz_err: f64,
        eq_a_err: Option<&[f64]>,
        z_au_l1: f64,
        z_eq_a_l1: f64,
        ortho_skip_ok: bool,
    ) -> Option<f64> {
        let n_red = self.n_red;
        let ank = a_u_norms[k_idx];
        if !ank.is_finite() || ank < 0.0 {
            return None;
        }
        let dk = eq_a_err.map_or(0.0, |s| s[k_idx]);
        if ank == 0.0 {
            if eq_a_err.is_none() || dk == 0.0 {
                return Some(0.0);
            }
            if !dk.is_finite() || dk < 0.0 {
                return Some(f64::INFINITY);
            }
            return Some(2.0 * (dk * z_au_l1 + dk * z_eq_a_l1));
        }
        if eq_a_err.is_some() && (!dk.is_finite() || dk < 0.0) {
            return Some(f64::INFINITY);
        }
        let au_k = &a_u_unit[k_idx * n_red..(k_idx + 1) * n_red];
        let (mut wk, mut wabs) = (0.0f64, 0.0f64);
        if self.sc.nz_cols_buf.len() * 2 < n_red {
            for &c_u32 in &self.sc.nz_cols_buf {
                let c = c_u32 as usize;
                let av = au_k[c];
                wk = fmadd(av, self.sc.uz_buf[c], wk);
                wabs = fmadd(av.abs(), self.sc.uz_abs_buf[c], wabs);
            }
        } else {
            for c in 0..n_red {
                let av = au_k[c];
                wk = fmadd(av, self.sc.uz_buf[c], wk);
                wabs = fmadd(av.abs(), self.sc.uz_abs_buf[c], wabs);
            }
        }
        if ortho_skip_ok && wabs == 0.0 && wk == 0.0 {
            return Some(0.0);
        }
        let row_eq_kz = if eq_a_err.is_some() {
            2.0 * (dk * z_au_l1 + z_eq_a_l1 + dk * z_eq_a_l1)
        } else {
            0.0
        };
        let kz_hi = wk + gamma_kz * (wabs + 1e-30) + whiten_kz_err + row_eq_kz;
        if kz_hi.is_finite() {
            Some(kz_hi)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_and_commit_from_buffers(
        &mut self,
        active_ineq: &[usize],
        gram: Tier1TriFactor<'_>,
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        let inserted = self.solve_and_commit_from_buffers_inner(
            active_ineq,
            gram,
            a_u_unit,
            a_u_norms,
            w_const_unit,
            w_th_unit,
            w_input_scale,
            eq_pre,
            hub,
        );
        self.record_learn_outcome(active_ineq, inserted)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_and_commit_from_buffers_inner(
        &mut self,
        active_ineq: &[usize],
        gram: Tier1TriFactor<'_>,
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
        hub: Option<&SharedClauseHub>,
    ) -> bool {
        let (k, n_red) = (active_ineq.len(), self.n_red);
        let mut w_max = 0.0f64;
        for &a in &self.sc.alpha_buf {
            if !a.is_finite() || a < 0.0 {
                return false;
            }
            if a > w_max {
                w_max = a;
            }
        }
        for &(_, b) in &self.sc.beta_buf {
            if !b.is_finite() || b < 0.0 {
                return false;
            }
            if b > w_max {
                w_max = b;
            }
        }
        if !w_max.is_finite() || w_max <= 0.0 {
            return false;
        }

        let base_eps_shift =
            (1e-11_f64.max(8.0 * self.gamma_whiten * ((k + 4) as f64))).min(1e-6) * w_max;
        self.sc.base_rhs_buf.resize(k, 0.0);
        self.sc.rhs_buf.resize(k, 0.0);
        if self.sc.beta_buf.is_empty() {
            for r in 0..k {
                self.sc.base_rhs_buf[r] = self.sc.alpha_buf[r];
            }
        } else {
            self.sc.uz_buf.resize(n_red, 0.0);
            self.sc.uz_buf.fill(0.0);
            for &(j, bj) in &self.sc.beta_buf {
                if j >= self.m {
                    return false;
                }
                if bj > 0.0 && a_u_norms[j] > 0.0 {
                    let au_j = &a_u_unit[j * n_red..(j + 1) * n_red];
                    for c in 0..n_red {
                        self.sc.uz_buf[c] = fmadd(au_j[c], bj, self.sc.uz_buf[c]);
                    }
                }
            }
            for r in 0..k {
                let idx_r = active_ineq[r];
                if idx_r >= self.m {
                    return false;
                }
                let dot_kb = if a_u_norms[idx_r] > 0.0 {
                    let au_r = &a_u_unit[idx_r * n_red..(idx_r + 1) * n_red];
                    (0..n_red).fold(0.0f64, |s, c| fmadd(au_r[c], self.sc.uz_buf[c], s))
                } else {
                    0.0
                };
                self.sc.base_rhs_buf[r] = self.sc.alpha_buf[r] + dot_kb;
            }
        }

        let eq_a_err = if self.has_eq {
            let Some(eq) = eq_pre.filter(|e| e.valid && e.eq_a_err.len() == self.m) else {
                return false;
            };
            Some(eq.eq_a_err.as_slice())
        } else {
            None
        };

        let mut selective_eps_shift = base_eps_shift;
        for attempt in 0..2usize {
            if attempt == 0 {
                self.sc.rhs_buf[..k].copy_from_slice(&self.sc.base_rhs_buf[..k]);
            } else {
                for r in 0..k {
                    self.sc.rhs_buf[r] = self.sc.base_rhs_buf[r]
                        + if self.sc.shift_mask_buf[r] {
                            selective_eps_shift
                        } else {
                            0.0
                        };
                }
            }
            if !solve_gram_in_place(gram, k, &mut self.sc.rhs_buf[..k]) {
                return false;
            }

            let mut raw_max_abs = 0.0f64;
            for r in 0..k {
                let zi = -self.sc.rhs_buf[r];
                if !zi.is_finite() {
                    return false;
                }
                let az = zi.abs();
                if az > raw_max_abs {
                    raw_max_abs = az;
                }
            }
            for &(_, bj) in &self.sc.beta_buf {
                if !bj.is_finite() {
                    return false;
                }
                let ab = bj.abs();
                if ab > raw_max_abs {
                    raw_max_abs = ab;
                }
            }
            if !raw_max_abs.is_finite() || raw_max_abs <= 0.0 {
                return false;
            }
            let noise_thr = 1e-13 * raw_max_abs;

            self.sc.z_sparse_buf.clear();
            for (r, &idx) in active_ineq.iter().enumerate() {
                if idx >= self.m {
                    return false;
                }
                let zi = -self.sc.rhs_buf[r];
                if zi == 0.0 {
                    continue;
                }
                let can_prune =
                    self.sc.alpha_buf[r] == 0.0 && (attempt == 0 || !self.sc.shift_mask_buf[r]);
                if can_prune && zi.abs() < noise_thr {
                    continue;
                }
                self.sc.z_sparse_buf.push((idx, zi));
            }
            for &(j, bj) in &self.sc.beta_buf {
                if j >= self.m || !bj.is_finite() {
                    return false;
                }
                if bj > 0.0 {
                    if let Some(ex) = self.sc.z_sparse_buf.iter_mut().find(|x| x.0 == j) {
                        ex.1 += bj;
                        if !ex.1.is_finite() {
                            return false;
                        }
                    } else {
                        self.sc.z_sparse_buf.push((j, bj));
                    }
                }
            }
            if self.sc.z_sparse_buf.is_empty() {
                return false;
            }
            let mut max_abs_z = 0.0f64;
            for &(_, zv) in &self.sc.z_sparse_buf {
                if !zv.is_finite() {
                    return false;
                }
                let az = zv.abs();
                if az > max_abs_z {
                    max_abs_z = az;
                }
            }
            if !max_abs_z.is_finite() || max_abs_z <= 0.0 {
                return false;
            }
            let inv_max = 1.0 / max_abs_z;
            if !inv_max.is_finite() || inv_max <= 0.0 {
                return false;
            }

            let max_neg = self.max_neg_lits();
            let (mut neg_lits, mut n_neg) = ([0u16; MAX_NEG_LITS_SPARSE_USIZE], 0usize);
            for &mut (idx, ref mut zv) in &mut self.sc.z_sparse_buf {
                *zv *= inv_max;
                if !zv.is_finite() {
                    return false;
                }
                if *zv < 0.0 {
                    if n_neg >= max_neg {
                        return false;
                    }
                    neg_lits[n_neg] = idx as u16;
                    n_neg += 1;
                }
            }
            if !self.can_accept_lits(&neg_lits[..n_neg]) {
                return false;
            }

            self.sc.z_sparse_buf.sort_unstable_by_key(|x| x.0);
            if attempt == 0 {
                let mut h_z = 0xcbf2_9ce4_8422_2325_u64;
                for &(idx, zv) in &self.sc.z_sparse_buf {
                    let qv = (zv * 1.0e9).round() as i64 as u64;
                    h_z = mix64(h_z ^ ((idx as u64).wrapping_shl(48) ^ qv));
                }
                if h_z == 0 {
                    h_z = 1;
                }
                if self.sc.seen_z_hashes.is_empty() {
                    self.sc.seen_z_hashes.resize(SEEN_Z_CAP, 0);
                }
                let z_slot = (h_z as usize) & SEEN_Z_MASK;
                if self.sc.seen_z_hashes[z_slot] == h_z {
                    return false;
                }
                self.sc.seen_z_hashes[z_slot] = h_z;
            }

            // CRITICAL SOUNDNESS: every sparsified/unshifted or selectively shifted `z`
            // passes full independent certification on the unshifted problem arrays.
            if attempt == 1 {
                return match self.certify_z_only(
                    a_u_unit,
                    a_u_norms,
                    w_const_unit,
                    w_th_unit,
                    w_input_scale,
                    eq_pre,
                ) {
                    CertifyOut::Certified {
                        neg_lits: cert_neg,
                        n_neg: cert_n_neg,
                        s_mu,
                        s_lam,
                        ..
                    } => {
                        if sorted_slices_overlap(&cert_neg[..cert_n_neg], &self.sc.pos_lits_buf) {
                            return false;
                        }
                        self.insert_and_maybe_publish_lits(
                            &cert_neg[..cert_n_neg],
                            s_mu,
                            s_lam,
                            hub,
                        )
                    }
                    CertifyOut::PosOverflow { .. } | CertifyOut::Failed => false,
                };
            }
            match self.certify_z_only(
                a_u_unit,
                a_u_norms,
                w_const_unit,
                w_th_unit,
                w_input_scale,
                eq_pre,
            ) {
                CertifyOut::Certified {
                    neg_lits: cert_neg,
                    n_neg: cert_n_neg,
                    s_mu,
                    s_lam,
                    gamma_kz,
                    whiten_kz_err,
                    z_au_l1,
                    z_eq_a_l1,
                    ortho_skip_ok,
                } => {
                    if k > 0 && !self.sc.pos_lits_buf.is_empty() {
                        let mut any_active_pos = false;
                        for &idx in active_ineq {
                            if self.sc.pos_lits_buf.binary_search(&(idx as u16)).is_ok() {
                                any_active_pos = true;
                                break;
                            }
                        }
                        if any_active_pos {
                            self.sc.shift_mask_buf.resize(k, false);
                            self.sc.shift_mask_buf.fill(false);
                            let mut max_act_kz = 0.0f64;
                            for (r, &idx) in active_ineq.iter().enumerate() {
                                if self.sc.pos_lits_buf.binary_search(&(idx as u16)).is_ok() {
                                    self.sc.shift_mask_buf[r] = true;
                                    if let Some(kz) = self.eval_row_kz_hi_from_scratch(
                                        idx,
                                        a_u_unit,
                                        a_u_norms,
                                        gamma_kz,
                                        whiten_kz_err,
                                        eq_a_err,
                                        z_au_l1,
                                        z_eq_a_l1,
                                        ortho_skip_ok,
                                    ) {
                                        if kz.is_finite() && kz > max_act_kz {
                                            max_act_kz = kz;
                                        }
                                    }
                                }
                            }
                            let needed = 4.0 * max_act_kz * max_abs_z;
                            selective_eps_shift = if needed.is_finite() && needed > base_eps_shift {
                                needed.min(1e-4 * w_max)
                            } else {
                                base_eps_shift
                            };
                            continue;
                        }
                    }
                    if sorted_slices_overlap(&cert_neg[..cert_n_neg], &self.sc.pos_lits_buf) {
                        return false;
                    }
                    return self.insert_and_maybe_publish_lits(
                        &cert_neg[..cert_n_neg],
                        s_mu,
                        s_lam,
                        hub,
                    );
                }
                CertifyOut::PosOverflow {
                    gamma_kz,
                    whiten_kz_err,
                    z_au_l1,
                    z_eq_a_l1,
                    ortho_skip_ok,
                } => {
                    if k > 0 {
                        self.sc.shift_mask_buf.resize(k, false);
                        self.sc.shift_mask_buf.fill(false);
                        let mut any_active_pos = false;
                        let mut max_act_kz = 0.0f64;
                        for (r, &idx) in active_ineq.iter().enumerate() {
                            if let Some(kz) = self.eval_row_kz_hi_from_scratch(
                                idx,
                                a_u_unit,
                                a_u_norms,
                                gamma_kz,
                                whiten_kz_err,
                                eq_a_err,
                                z_au_l1,
                                z_eq_a_l1,
                                ortho_skip_ok,
                            ) {
                                if kz > 0.0 {
                                    self.sc.shift_mask_buf[r] = true;
                                    any_active_pos = true;
                                    if kz.is_finite() && kz > max_act_kz {
                                        max_act_kz = kz;
                                    }
                                }
                            }
                        }
                        if any_active_pos {
                            let needed = 4.0 * max_act_kz * max_abs_z;
                            selective_eps_shift = if needed.is_finite() && needed > base_eps_shift {
                                needed.min(1e-4 * w_max)
                            } else {
                                base_eps_shift
                            };
                            continue;
                        }
                    }
                    return false;
                }
                CertifyOut::Failed => return false,
            }
        }
        false
    }

    /// Independent certification core on unshifted problem arrays without committing to the store.
    fn certify_z_only(
        &mut self,
        a_u_unit: &[f64],
        a_u_norms: &[f64],
        w_const_unit: &[f64],
        w_th_unit: &[f64],
        w_input_scale: &[f64],
        eq_pre: Option<&crate::kkt::EqPrecomp>,
    ) -> CertifyOut {
        let (m, n_red, p_eff) = (self.m, self.n_red, self.p_eff);
        let max_neg = self.max_neg_lits();
        if !self.is_enabled() || p_eff == 0 || self.sc.z_sparse_buf.is_empty() {
            return CertifyOut::Failed;
        }
        let (eq_w_err, eq_a_err) = if self.has_eq {
            let Some(eq) =
                eq_pre.filter(|e| e.valid && e.eq_w_err.len() == m && e.eq_a_err.len() == m)
            else {
                return CertifyOut::Failed;
            };
            (Some(eq.eq_w_err.as_slice()), Some(eq.eq_a_err.as_slice()))
        } else {
            (None, None)
        };

        let (mut g_th_stack, mut g_abs_stack) = ([0.0f64; 32], [0.0f64; 32]);
        let (g_th, g_abs): (&mut [f64], &mut [f64]) = if p_eff <= 32 {
            (&mut g_th_stack[..p_eff], &mut g_abs_stack[..p_eff])
        } else {
            self.sc.g_th_buf.resize(p_eff, 0.0);
            self.sc.g_th_buf.fill(0.0);
            self.sc.g_abs_buf.resize(p_eff, 0.0);
            self.sc.g_abs_buf.fill(0.0);
            (
                &mut self.sc.g_th_buf[..p_eff],
                &mut self.sc.g_abs_buf[..p_eff],
            )
        };

        let (mut c0, mut c0_abs, mut whiten_w_err) = (0.0f64, 0.0f64, 0.0f64);
        let (mut eq_z_w_err, mut z_eq_a_l1) = (0.0f64, 0.0f64);
        let (mut z_au_l1, mut max_neg_z, mut nnz_z) = (0.0f64, 0.0f64, 0usize);
        let mut z_min_abs = f64::INFINITY;
        let (mut neg_lits, mut n_neg) = ([0u16; MAX_NEG_LITS_SPARSE_USIZE], 0usize);

        self.sc.uz_buf.resize(n_red, 0.0);
        self.sc.uz_buf.fill(0.0);
        self.sc.uz_abs_buf.resize(n_red, 0.0);
        self.sc.uz_abs_buf.fill(0.0);

        for &(i, zi) in &self.sc.z_sparse_buf {
            if zi == 0.0 {
                continue;
            }
            if i >= m || !zi.is_finite() {
                return CertifyOut::Failed;
            }
            let az = zi.abs();
            z_min_abs = z_min_abs.min(az);
            if zi < 0.0 {
                if n_neg >= max_neg {
                    return CertifyOut::Failed;
                }
                neg_lits[n_neg] = i as u16;
                n_neg += 1;
                max_neg_z = max_neg_z.max(az);
            }
            nnz_z += 1;
            let wc_i = w_const_unit[i];
            c0 = fmadd(zi, wc_i, c0);
            c0_abs = fmadd(az, wc_i.abs(), c0_abs);
            whiten_w_err = fmadd(az, w_input_scale[i], whiten_w_err);
            if let Some(eq_w) = eq_w_err {
                let we = eq_w[i];
                if !we.is_finite() || we < 0.0 {
                    return CertifyOut::Failed;
                }
                eq_z_w_err = fmadd(az, we, eq_z_w_err);
            }
            if let Some(eq_a) = eq_a_err {
                let ae = eq_a[i];
                if !ae.is_finite() || ae < 0.0 {
                    return CertifyOut::Failed;
                }
                z_eq_a_l1 = fmadd(az, ae, z_eq_a_l1);
            }

            let wt_row = &w_th_unit[i * p_eff..(i + 1) * p_eff];
            for t in 0..p_eff {
                let wv = wt_row[t];
                g_th[t] = fmadd(zi, wv, g_th[t]);
                g_abs[t] = fmadd(az, wv.abs(), g_abs[t]);
            }
            let an = a_u_norms[i];
            if !an.is_finite() || an < 0.0 {
                return CertifyOut::Failed;
            }
            if an > 0.0 {
                z_au_l1 += az;
                let au_row = &a_u_unit[i * n_red..(i + 1) * n_red];
                for c in 0..n_red {
                    let av = au_row[c];
                    self.sc.uz_buf[c] = fmadd(av, zi, self.sc.uz_buf[c]);
                    self.sc.uz_abs_buf[c] = fmadd(av.abs(), az, self.sc.uz_abs_buf[c]);
                }
            }
        }
        if nnz_z == 0 {
            return CertifyOut::Failed;
        }

        let (mut ub, mut dot_abs) = (c0, c0_abs);
        for t in 0..p_eff {
            ub += g_th[t].abs();
            dot_abs += g_abs[t];
        }
        let gamma_dot = (((nnz_z + p_eff + 8) as f64) * f64::EPSILON).max(1e-13);
        let ub_safe =
            ub + gamma_dot * (1.0 + dot_abs) + self.gamma_whiten * whiten_w_err + 2.0 * eq_z_w_err;
        if !ub_safe.is_finite() || ub_safe >= -CERT_TOL {
            return CertifyOut::Failed;
        }
        let kappa = -ub_safe;

        if n_neg > 1 {
            neg_lits[..n_neg].sort_unstable();
            let mut w = 1usize;
            for r in 1..n_neg {
                if neg_lits[r] != neg_lits[w - 1] {
                    neg_lits[w] = neg_lits[r];
                    w += 1;
                }
            }
            n_neg = w;
        }

        let gamma_kz = (((n_red + nnz_z + 4) as f64) * f64::EPSILON).max(1e-13);
        let whiten_kz_err = self.gamma_whiten * z_au_l1;
        if !z_au_l1.is_finite() || !z_eq_a_l1.is_finite() || !whiten_kz_err.is_finite() {
            return CertifyOut::Failed;
        }
        let ortho_skip_ok = self.exact_ortho_zero_skip && z_min_abs >= 1e-100;
        self.sc.pos_lits_buf.clear();
        let mut max_pos_kz = 0.0f64;
        let mut has_unbounded_pos_kz = false;

        if z_au_l1 > 0.0 || z_eq_a_l1 > 0.0 {
            // CRITICAL SOUNDNESS: filter ONLY by `uz_abs_buf[c] > 0.0`, NEVER `uz_buf[c] != 0.0`,
            // so cancellation (`uz_buf[c] == 0.0` with `uz_abs_buf[c] > 0.0`) keeps its exact `wabs`.
            self.sc.nz_cols_buf.clear();
            for c in 0..n_red {
                let uz = self.sc.uz_buf[c];
                let uza = self.sc.uz_abs_buf[c];
                if !uz.is_finite() || !uza.is_finite() {
                    return CertifyOut::Failed;
                }
                if uza > 0.0 {
                    self.sc.nz_cols_buf.push(c as u32);
                }
            }
            let use_sparse_cols = self.sc.nz_cols_buf.len() * 2 < n_red;
            for k_idx in 0..m {
                let ank = a_u_norms[k_idx];
                if !ank.is_finite() || ank < 0.0 {
                    return CertifyOut::Failed;
                }
                let dk = eq_a_err.map_or(0.0, |s| s[k_idx]);
                if ank == 0.0 {
                    if eq_a_err.is_none() || dk == 0.0 {
                        continue;
                    }
                    if self.sc.pos_lits_buf.len() >= (self.max_pos_lits as usize) {
                        return CertifyOut::PosOverflow {
                            gamma_kz,
                            whiten_kz_err,
                            z_au_l1,
                            z_eq_a_l1,
                            ortho_skip_ok,
                        };
                    }
                    self.sc.pos_lits_buf.push(k_idx as u16);
                    if !dk.is_finite() || dk < 0.0 {
                        has_unbounded_pos_kz = true;
                    } else {
                        let eq_kz = 2.0 * (dk * z_au_l1 + dk * z_eq_a_l1);
                        if !eq_kz.is_finite() {
                            has_unbounded_pos_kz = true;
                        } else {
                            max_pos_kz = max_pos_kz.max(eq_kz);
                        }
                    }
                    continue;
                }
                if eq_a_err.is_some() && (!dk.is_finite() || dk < 0.0) {
                    if self.sc.pos_lits_buf.len() >= (self.max_pos_lits as usize) {
                        return CertifyOut::PosOverflow {
                            gamma_kz,
                            whiten_kz_err,
                            z_au_l1,
                            z_eq_a_l1,
                            ortho_skip_ok,
                        };
                    }
                    self.sc.pos_lits_buf.push(k_idx as u16);
                    has_unbounded_pos_kz = true;
                    continue;
                }
                let au_k = &a_u_unit[k_idx * n_red..(k_idx + 1) * n_red];
                let (mut wk, mut wabs) = (0.0f64, 0.0f64);
                if use_sparse_cols {
                    for &c_u32 in &self.sc.nz_cols_buf {
                        let c = c_u32 as usize;
                        let av = au_k[c];
                        wk = fmadd(av, self.sc.uz_buf[c], wk);
                        wabs = fmadd(av.abs(), self.sc.uz_abs_buf[c], wabs);
                    }
                } else {
                    for c in 0..n_red {
                        let av = au_k[c];
                        wk = fmadd(av, self.sc.uz_buf[c], wk);
                        wabs = fmadd(av.abs(), self.sc.uz_abs_buf[c], wabs);
                    }
                }
                if ortho_skip_ok && wabs == 0.0 && wk == 0.0 {
                    continue;
                }
                let row_eq_kz = if eq_a_err.is_some() {
                    2.0 * (dk * z_au_l1 + z_eq_a_l1 + dk * z_eq_a_l1)
                } else {
                    0.0
                };
                let kz_hi = wk + gamma_kz * (wabs + 1e-30) + whiten_kz_err + row_eq_kz;
                if !kz_hi.is_finite() {
                    return CertifyOut::Failed;
                }
                if kz_hi > 0.0 {
                    if self.sc.pos_lits_buf.len() >= (self.max_pos_lits as usize) {
                        return CertifyOut::PosOverflow {
                            gamma_kz,
                            whiten_kz_err,
                            z_au_l1,
                            z_eq_a_l1,
                            ortho_skip_ok,
                        };
                    }
                    self.sc.pos_lits_buf.push(k_idx as u16);
                    max_pos_kz = max_pos_kz.max(kz_hi);
                }
            }
        }

        let s_mu = conservative_margin_f32(kappa, max_neg_z);
        let s_lam = if has_unbounded_pos_kz {
            0.0
        } else {
            conservative_margin_f32(kappa, max_pos_kz)
        };
        CertifyOut::Certified {
            neg_lits,
            n_neg,
            s_mu,
            s_lam,
            gamma_kz,
            whiten_kz_err,
            z_au_l1,
            z_eq_a_l1,
            ortho_skip_ok,
        }
    }
}

/// Failing constant/box row kind passed to [`FarkasClauseCache::learn_from_const_row`].
#[derive(Copy, Clone, Debug)]
pub(crate) enum ConstFail {
    DualSlot(usize),
    InactiveIneq(usize),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::make_raw;
    use empqp_core::lp::ChebStatus;
    use empqp_core::lp_f32::{solve_chebyshev_ball_lp_fast_opts, ChebLpScratch};

    impl FarkasClauseCache {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn certify_and_commit_z(
            &mut self,
            a_u_unit: &[f64],
            a_u_norms: &[f64],
            w_const_unit: &[f64],
            w_th_unit: &[f64],
            w_input_scale: &[f64],
            eq_pre: Option<&crate::kkt::EqPrecomp>,
            hub: Option<&SharedClauseHub>,
        ) -> bool {
            match self.certify_z_only(
                a_u_unit,
                a_u_norms,
                w_const_unit,
                w_th_unit,
                w_input_scale,
                eq_pre,
            ) {
                CertifyOut::Certified {
                    neg_lits,
                    n_neg,
                    s_mu,
                    s_lam,
                    ..
                } => self.insert_and_maybe_publish_lits(&neg_lits[..n_neg], s_mu, s_lam, hub),
                CertifyOut::PosOverflow { .. } | CertifyOut::Failed => false,
            }
        }
    }

    impl ClauseRecord {
        pub(crate) fn from_w1(nm0: u64, pm0: u64, s_mu: f32, s_lam: f32) -> Self {
            Self {
                mask: ClauseMask::W1([nm0], [pm0]),
                s_mu,
                s_lam,
            }
        }

        pub(crate) fn from_w2(nm: [u64; 2], pm: [u64; 2], s_mu: f32, s_lam: f32) -> Self {
            Self {
                mask: ClauseMask::W2(nm, pm),
                s_mu,
                s_lam,
            }
        }

        pub(crate) fn from_lits(
            m: usize,
            neg: &[usize],
            pos: &[usize],
            s_mu: f32,
            s_lam: f32,
        ) -> Self {
            let mut ns: Vec<u16> = neg.iter().map(|&x| x as u16).collect();
            ns.sort_unstable();
            ns.dedup();
            let mut ps: Vec<u16> = pos.iter().map(|&x| x as u16).collect();
            ps.sort_unstable();
            ps.dedup();
            let mask = if m <= 64 {
                ClauseMask::W1(lits_to_words::<1>(&ns), lits_to_words::<1>(&ps))
            } else if m <= 128 {
                ClauseMask::W2(lits_to_words::<2>(&ns), lits_to_words::<2>(&ps))
            } else if m <= 256 {
                ClauseMask::W4(lits_to_words::<4>(&ns), lits_to_words::<4>(&ps))
            } else if m <= 512 {
                ClauseMask::W8(Box::new((lits_to_words::<8>(&ns), lits_to_words::<8>(&ps))))
            } else {
                let mut neg_arr = [0u16; MAX_NEG_LITS_SPARSE_USIZE];
                let n_neg = ns.len().min(MAX_NEG_LITS_SPARSE_USIZE);
                let mut sig_n = 0u64;
                for i in 0..n_neg {
                    neg_arr[i] = ns[i];
                    sig_n |= 1u64 << ((ns[i] as usize) & 63);
                }
                ClauseMask::Sparse {
                    neg: neg_arr,
                    n_neg: n_neg as u8,
                    sig_n,
                    pos: ps.into_boxed_slice(),
                }
            };
            Self { mask, s_mu, s_lam }
        }
    }

    fn make_dummy_cache(m: usize) -> FarkasClauseCache {
        let mut a = vec![0.0f64; m * 2];
        for i in 0..m {
            a[i * 2] = 1.0;
            a[i * 2 + 1] = (i + 1) as f64;
        }
        let raw = make_raw(
            2,
            m,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0; 4],
            a,
            vec![1.0f64; m],
            vec![0.0f64; m * 2],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        FarkasClauseCache::new(&prob)
    }

    fn force_scalar(cache: &mut FarkasClauseCache) {
        match &mut cache.store {
            ClauseStoreBackend::M64(Some(s)) => s.use_avx2 = false,
            ClauseStoreBackend::M128(Some(s)) => s.use_avx2 = false,
            ClauseStoreBackend::M256(Some(s)) => s.use_avx2 = false,
            ClauseStoreBackend::M512(Some(s)) => s.use_avx2 = false,
            _ => {}
        }
    }

    fn naive_eval_records(
        m: usize,
        records: &[ClauseRecord],
        key: &ActiveSetKey,
    ) -> (bool, bool, Vec<f32>, Vec<f32>) {
        let (mut ref_infeas, mut ref_any) = (false, false);
        let (mut ref_mu, mut ref_lam) = (vec![0.0f32; m], vec![0.0f32; m]);

        with_key_words(key, |words| {
            fn eval_words(
                words: &[u64],
                nm: &[u64],
                pm: &[u64],
                s_mu: f32,
                s_lam: f32,
                ref_infeas: &mut bool,
                ref_any: &mut bool,
                ref_mu: &mut [f32],
                ref_lam: &mut [f32],
            ) {
                let (mut total_bad, mut hit_bit, mut hit_is_act) = (0u32, 0usize, false);
                for w in 0..nm.len() {
                    let cw = words.get(w).copied().unwrap_or(0);
                    let bw = (nm[w] & !cw) | (pm[w] & cw);
                    let cnt = bw.count_ones();
                    total_bad += cnt;
                    if cnt == 1 {
                        let tz = bw.trailing_zeros() as usize;
                        hit_bit = (w << 6) + tz;
                        hit_is_act = ((cw >> tz) & 1) != 0;
                    }
                }
                if total_bad == 0 {
                    *ref_infeas = true;
                } else if total_bad == 1 {
                    if !hit_is_act {
                        if s_mu > ref_mu[hit_bit] {
                            ref_mu[hit_bit] = s_mu;
                            *ref_any = true;
                        }
                    } else if s_lam > ref_lam[hit_bit] {
                        ref_lam[hit_bit] = s_lam;
                        *ref_any = true;
                    }
                }
            }

            for rec in records {
                match &rec.mask {
                    ClauseMask::W1(nm, pm) => eval_words(
                        words,
                        nm,
                        pm,
                        rec.s_mu,
                        rec.s_lam,
                        &mut ref_infeas,
                        &mut ref_any,
                        &mut ref_mu,
                        &mut ref_lam,
                    ),
                    ClauseMask::W2(nm, pm) => eval_words(
                        words,
                        nm,
                        pm,
                        rec.s_mu,
                        rec.s_lam,
                        &mut ref_infeas,
                        &mut ref_any,
                        &mut ref_mu,
                        &mut ref_lam,
                    ),
                    ClauseMask::W4(nm, pm) => eval_words(
                        words,
                        nm,
                        pm,
                        rec.s_mu,
                        rec.s_lam,
                        &mut ref_infeas,
                        &mut ref_any,
                        &mut ref_mu,
                        &mut ref_lam,
                    ),
                    ClauseMask::W8(b) => eval_words(
                        words,
                        &b.0,
                        &b.1,
                        rec.s_mu,
                        rec.s_lam,
                        &mut ref_infeas,
                        &mut ref_any,
                        &mut ref_mu,
                        &mut ref_lam,
                    ),
                    ClauseMask::Sparse {
                        neg, n_neg, pos, ..
                    } => {
                        let (mut bad_cnt, mut hit_bit, mut hit_is_pos) = (0u32, 0usize, false);
                        for &u in &neg[..*n_neg as usize] {
                            if !words_test_bit(words, u as usize) {
                                bad_cnt += 1;
                                hit_bit = u as usize;
                                hit_is_pos = false;
                            }
                        }
                        for &p in pos.iter() {
                            if words_test_bit(words, p as usize) {
                                bad_cnt += 1;
                                hit_bit = p as usize;
                                hit_is_pos = true;
                            }
                        }
                        if bad_cnt == 0 {
                            ref_infeas = true;
                        } else if bad_cnt == 1 {
                            if !hit_is_pos {
                                if rec.s_mu > ref_mu[hit_bit] {
                                    ref_mu[hit_bit] = rec.s_mu;
                                    ref_any = true;
                                }
                            } else if rec.s_lam > ref_lam[hit_bit] {
                                ref_lam[hit_bit] = rec.s_lam;
                                ref_any = true;
                            }
                        }
                    }
                }
            }
        });
        (ref_infeas, ref_any, ref_mu, ref_lam)
    }

    #[test]
    fn test_watchlist_u64_u128_pure_pm_subsumption_and_eviction() {
        let mut c64 = make_dummy_cache(56);
        assert!(c64.can_learn() && c64.is_unit_prop_enabled());

        assert!(c64.insert_record(&ClauseRecord::from_w1(
            (1u64 << 2) | (1u64 << 7),
            1u64 << 10,
            0.25,
            0.5
        )));
        assert!(!c64.insert_record(&ClauseRecord::from_w1(
            (1u64 << 2) | (1u64 << 7),
            1u64 << 10,
            0.4,
            0.5
        )));
        assert_eq!(c64.len(), 1);
        assert!(!c64.insert_record(&ClauseRecord::from_w1(
            (1u64 << 2) | (1u64 << 7) | (1u64 << 9),
            (1u64 << 10) | (1u64 << 11),
            0.1,
            0.1
        )));
        // High bits >= m_ineq (56..64) MUST be rejected.
        assert!(!c64.insert_record(&ClauseRecord::from_w1(1u64 << 56, 0, 0.5, 0.5)));
        assert!(!c64.insert_record(&ClauseRecord::from_w1(0, 1u64 << 63, 0.5, 0.5)));
        assert_eq!(c64.len(), 1);

        assert!(c64.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[2, 5, 7])));
        assert!(!c64.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[2, 5])));
        assert!(!c64.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[2, 7, 10])));

        assert!(c64.insert_record(&ClauseRecord::from_w1(
            0,
            (1u64 << 3) | (1u64 << 12),
            0.0,
            0.75
        )));
        assert!(c64.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[1, 4])));
        assert!(!c64.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[1, 3])));
        assert!(!c64.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[3, 12])));

        let mut ce = make_dummy_cache(56);
        let base_long = (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << 3);
        let mut inserted = 0usize;
        for i in 0..24usize {
            for j in 0..24usize {
                if inserted >= 4 * MAX_PER_WATCH {
                    break;
                }
                assert!(ce.insert_record(&ClauseRecord::from_w1(
                    base_long,
                    (1u64 << (4 + i)) | (1u64 << (28 + j)),
                    0.05,
                    0.05
                )));
                inserted += 1;
            }
        }
        assert_eq!(ce.len(), 4 * MAX_PER_WATCH);
        assert!(ce.insert_record(&ClauseRecord::from_w1(
            (1u64 << 0) | (1u64 << 1),
            1u64 << 52,
            0.6,
            0.7
        )));
        assert_eq!(ce.len(), 4 * MAX_PER_WATCH);
        assert!(ce.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[0, 1, 5])));
        assert!(!ce.is_cand_infeasible(&ActiveSetKey::from_indices(56, &[0, 1, 52])));
        let (mut mu_lo, mut lam_lo) = ([99.0f32; 64], [99.0f32; 64]);
        assert!(ce.screen_implied_redundant(
            &ActiveSetKey::from_indices(56, &[1, 5]),
            &mut mu_lo,
            &mut lam_lo
        ));
        assert!((mu_lo[0] - 0.6).abs() < 1e-6);
        assert_eq!(mu_lo[56], 99.0);
        assert_eq!(lam_lo[63], 99.0);

        let mut c128 = make_dummy_cache(100);
        assert!(c128.insert_record(&ClauseRecord::from_w2(
            [1u64 << 63, 1u64 << (70 - 64)],
            [0, 1u64 << (95 - 64)],
            0.45,
            0.55
        )));
        assert!(c128.is_cand_infeasible(&ActiveSetKey::from_indices(100, &[1, 63, 70])));
        let k_miss70 = ActiveSetKey::from_indices(100, &[1, 63]);
        let k_viol95 = ActiveSetKey::from_indices(100, &[63, 70, 95]);
        assert!(!c128.is_cand_infeasible(&k_miss70));
        assert!(!c128.is_cand_infeasible(&k_viol95));
        let (mut mu128, mut lam128) = ([0.0f32; 100], [0.0f32; 100]);
        assert!(c128.screen_implied_redundant(&k_miss70, &mut mu128, &mut lam128));
        assert!((mu128[70] - 0.45).abs() < 1e-6);
        assert!(c128.screen_implied_redundant(&k_viol95, &mut mu128, &mut lam128));
        assert!((lam128[95] - 0.55).abs() < 1e-6);
    }

    #[test]
    fn test_farkas_cert_export_avx2_and_scalar_valid_ray() {
        let (p, q) = (3usize, 4usize);
        let a_rows = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.6, 0.8, 0.0, -0.6, -0.8, 0.0];
        let b_rhs = vec![0.2, 0.1, -0.3, -0.2];
        let errs = vec![0.0; q];

        let mut scratch = ChebLpScratch::new();
        let res = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_rows,
            &b_rhs,
            Some(&errs),
            q,
            p,
            true,
            true,
            false,
            1e-6,
        );
        assert_eq!(res.status, ChebStatus::Infeasible);
        assert!(scratch.cert_rows.len() >= 2);
        let (mut g, mut yb) = ([0.0f64; 3], 0.0f64);
        for &(r_u32, w) in &scratch.cert_rows {
            let r = r_u32 as usize;
            assert!(r < q && w > 0.0);
            yb += w * b_rhs[r];
            for t in 0..p {
                g[t] += w * a_rows[r * p + t];
            }
        }
        assert!(yb + g.iter().map(|v| v.abs()).sum::<f64>() < -1e-6);

        let res_ok = solve_chebyshev_ball_lp_fast_opts(
            &mut scratch,
            &a_rows,
            &[0.5, 0.5, 0.5, 0.5],
            Some(&errs),
            q,
            p,
            true,
            true,
            false,
            1e-6,
        );
        assert_eq!(res_ok.status, ChebStatus::Optimal);
        assert!(scratch.cert_rows.is_empty());
    }

    #[test]
    fn test_all_tiers_random_parity_avx2_scalar_and_hub_sync() {
        for &m in &[48usize, 100, 200, 450, 600, 1350] {
            let mut cache = make_dummy_cache(m);
            assert!(cache.is_enabled() && cache.is_unit_prop_enabled());
            let mut seed = 0x1234_5678_9abc_def0_u64 ^ (m as u64);
            let mut next_u64 = || {
                seed = mix64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
                seed
            };

            let mut boundary_bits: Vec<usize> = [0, 63, 64, 127, 128, 255, 256, 511, m - 1]
                .into_iter()
                .filter(|&b| b < m)
                .collect();
            boundary_bits.sort_unstable();
            boundary_bits.dedup();
            if boundary_bits.len() >= 3 {
                let (b0, b_mid, b_hi) = (
                    boundary_bits[0],
                    boundary_bits[boundary_bits.len() / 2],
                    *boundary_bits.last().unwrap(),
                );
                cache.insert_record(&ClauseRecord::from_lits(
                    m,
                    &[b0, b_mid],
                    &[b_hi],
                    0.42,
                    0.84,
                ));
                let b1 = boundary_bits[1];
                if b1 != b_mid && b1 != b_hi && m >= 10 {
                    cache.insert_record(&ClauseRecord::from_lits(
                        m,
                        &[b1, b_mid, b_hi],
                        &[2, m - 2],
                        0.33,
                        0.66,
                    ));
                }
            }

            let n_ins = if m <= 512 { 700 } else { 500 };
            for _ in 0..n_ins {
                let (n_neg, n_pos) = ((next_u64() % 9) as usize, (next_u64() % 5) as usize);
                let (mut neg, mut pos) = (Vec::with_capacity(n_neg), Vec::with_capacity(n_pos));
                for _ in 0..n_neg {
                    let b = (next_u64() as usize) % m;
                    if !neg.contains(&b) {
                        neg.push(b);
                    }
                }
                for _ in 0..n_pos {
                    let b = (next_u64() as usize) % m;
                    if !neg.contains(&b) && !pos.contains(&b) {
                        pos.push(b);
                    }
                }
                if neg.is_empty() && pos.is_empty() {
                    continue;
                }
                let s_mu = ((next_u64() % 1000) as f32 + 1.0) * 1e-3;
                let s_lam = ((next_u64() % 1000) as f32 + 1.0) * 1e-3;
                cache.insert_record(&ClauseRecord::from_lits(m, &neg, &pos, s_mu, s_lam));
            }

            let hub = SharedClauseHub::from_local(&cache);
            let mut synced_cache = make_dummy_cache(m);
            let mut synced_len = 0usize;
            hub.sync_into(&mut synced_len, &mut synced_cache);
            assert_eq!(synced_len, hub.len_hint());

            let mut scalar_cache = cache.clone();
            force_scalar(&mut scalar_cache);

            let (mut exported, mut synced_exported) = (Vec::new(), Vec::new());
            cache.export_records(&mut exported);
            synced_cache.export_records(&mut synced_exported);
            assert_eq!(exported.len(), cache.len(), "m={m} export count mismatch");
            assert_eq!(
                synced_exported.len(),
                synced_cache.len(),
                "m={m} synced export mismatch"
            );

            let n_queries = if m <= 512 { 300 } else { 200 };
            for q_idx in 0..n_queries {
                let mut idx_vec = Vec::new();
                if q_idx == 0 {
                    idx_vec.extend_from_slice(&boundary_bits);
                } else if q_idx == 1 && boundary_bits.len() >= 2 {
                    idx_vec.extend_from_slice(&[boundary_bits[0], *boundary_bits.last().unwrap()]);
                } else {
                    let k_sz = (next_u64() % 10) as usize;
                    for _ in 0..k_sz {
                        let b = (next_u64() as usize) % m;
                        if !idx_vec.contains(&b) {
                            idx_vec.push(b);
                        }
                    }
                }
                let key = ActiveSetKey::from_indices(m, &idx_vec);
                let (ref_inf, ref_any, ref_mu, ref_lam) = naive_eval_records(m, &exported, &key);
                let (sref_inf, sref_any, sref_mu, sref_lam) =
                    naive_eval_records(m, &synced_exported, &key);

                assert_eq!(cache.is_cand_infeasible(&key), ref_inf);
                assert_eq!(scalar_cache.is_cand_infeasible(&key), ref_inf);
                assert_eq!(synced_cache.is_cand_infeasible(&key), ref_inf);
                assert_eq!(sref_inf, ref_inf);

                for (label, c) in [("avx2", &cache), ("scalar", &scalar_cache)] {
                    let (mut mu, mut lam) = (vec![123.0f32; m], vec![123.0f32; m]);
                    assert_eq!(
                        c.screen_implied_redundant(&key, &mut mu, &mut lam),
                        ref_any,
                        "m={m} {label}"
                    );
                    assert_eq!(mu, ref_mu, "m={m} {label} mu");
                    assert_eq!(lam, ref_lam, "m={m} {label} lam");
                }
                let (mut mu_h, mut lam_h) = (vec![123.0f32; m], vec![123.0f32; m]);
                assert_eq!(
                    synced_cache.screen_implied_redundant(&key, &mut mu_h, &mut lam_h),
                    sref_any
                );
                assert_eq!(mu_h, sref_mu);
                assert_eq!(lam_h, sref_lam);
            }
        }
    }

    #[test]
    fn test_eviction_clears_all_words_to_u64_max_and_compacts_sparse_pos_pool() {
        for &(m, w0, w1, w2, w3, hi_p) in &[
            (256usize, 63usize, 127usize, 191usize, 255usize, 250usize),
            (512usize, 63usize, 191usize, 383usize, 511usize, 500usize),
        ] {
            let mut ce = make_dummy_cache(m);
            let mut inserted = 0usize;
            for i in 0..24usize {
                for j in 0..24usize {
                    if inserted >= 4 * MAX_PER_WATCH {
                        break;
                    }
                    assert!(ce.insert_record(&ClauseRecord::from_lits(
                        m,
                        &[w0, w1, w2, w3],
                        &[10 + i, 70 + j],
                        0.05,
                        0.05
                    )));
                    inserted += 1;
                }
            }
            assert_eq!(ce.len(), 4 * MAX_PER_WATCH);
            assert!(ce.insert_record(&ClauseRecord::from_lits(m, &[w0, w3], &[hi_p], 0.85, 0.9)));
            assert_eq!(ce.len(), 4 * MAX_PER_WATCH);
            assert!(ce.is_cand_infeasible(&ActiveSetKey::from_indices(m, &[w0, w3, 5])));
            assert!(!ce.is_cand_infeasible(&ActiveSetKey::from_indices(m, &[w0, w3, hi_p])));
            assert!(!ce.is_cand_infeasible(&ActiveSetKey::from_indices(m, &[1, 2, 3])));

            let mut ce_scalar = ce.clone();
            force_scalar(&mut ce_scalar);
            let mut exported = Vec::new();
            ce.export_records(&mut exported);
            for test_idxs in [
                vec![w0, w3],
                vec![w0, w3, hi_p],
                vec![w3, 5],
                vec![w0, 5],
                vec![1, 2, 3],
            ] {
                let key = ActiveSetKey::from_indices(m, &test_idxs);
                let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
                assert_eq!(ce.is_cand_infeasible(&key), ri);
                assert_eq!(ce_scalar.is_cand_infeasible(&key), ri);
                let (mut ma, mut la) = (vec![0.0f32; m], vec![0.0f32; m]);
                let (mut ms, mut ls) = (vec![0.0f32; m], vec![0.0f32; m]);
                assert_eq!(ce.screen_implied_redundant(&key, &mut ma, &mut la), ra);
                assert_eq!(
                    ce_scalar.screen_implied_redundant(&key, &mut ms, &mut ls),
                    ra
                );
                assert_eq!(ma, rm);
                assert_eq!(ms, rm);
                assert_eq!(la, rl);
                assert_eq!(ls, rl);
            }
            if let ClauseStoreBackend::M512(Some(ref store)) = ce.store {
                for b_idx in 0..512usize {
                    for list in [&store.infeas_buckets[b_idx], &store.prop_aux_buckets[b_idx]] {
                        let rem = list.len & 3;
                        if rem != 0 {
                            let last = list.buckets.last().unwrap();
                            for lane in rem..4 {
                                for w in 0..8 {
                                    assert_eq!(last.nm[w][lane], u64::MAX);
                                    assert_eq!(last.pm[w][lane], u64::MAX);
                                }
                            }
                        }
                    }
                }
            }
        }

        // SparseClauseStore eviction + pos_pool compaction (m = 1350).
        let m = 1350usize;
        let mut cs = make_dummy_cache(m);
        let neg4 = [10usize, 500, 990, 1349];
        let mut inserted = 0usize;
        for i in 0..32usize {
            for j in 0..32usize {
                if inserted >= 4 * MAX_PER_WATCH {
                    break;
                }
                let pos = [100 + i, 200 + j, 300 + i, 400 + j, 600 + i, 700 + j];
                assert!(cs.insert_record(&ClauseRecord::from_lits(m, &neg4, &pos, 0.05, 0.05)));
                inserted += 1;
            }
        }
        assert_eq!(cs.len(), 4 * MAX_PER_WATCH);
        for k in 0..(2 * MAX_PER_WATCH) {
            assert!(cs.insert_record(&ClauseRecord::from_lits(
                m,
                &[10, 1349],
                &[1000 + k],
                0.75,
                0.88
            )));
        }
        assert_eq!(cs.len(), 4 * MAX_PER_WATCH);
        if let ClauseStoreBackend::Sparse(Some(ref store)) = cs.store {
            for b in store.infeas_buckets.iter().flatten() {
                let live: usize = b.entries.iter().map(|e| e.n_pos as usize).sum();
                assert_eq!(b.pos_pool.len(), live + b.dead_pos);
                assert!(b.pos_pool.len() <= live * 2 + 256);
            }
        } else {
            panic!("expected Sparse backend");
        }
        let mut exported = Vec::new();
        cs.export_records(&mut exported);
        assert_eq!(exported.len(), cs.len());
        for idxs in [
            vec![10, 1349],
            vec![10, 1349, 1105],
            vec![1349, 5],
            vec![10, 5],
            vec![10, 500, 990, 1349],
        ] {
            let key = ActiveSetKey::from_indices(m, &idxs);
            let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
            assert_eq!(cs.is_cand_infeasible(&key), ri);
            let (mut got_mu, mut got_lam) = (vec![0.0f32; m], vec![0.0f32; m]);
            assert_eq!(
                cs.screen_implied_redundant(&key, &mut got_mu, &mut got_lam),
                ra
            );
            assert_eq!(got_mu, rm);
            assert_eq!(got_lam, rl);
        }
    }

    #[test]
    fn test_certify_sparse_cols_preserves_cancelled_uz_abs_error_bound() {
        let (n, m, p) = (6usize, 4usize, 2usize);
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0;
        a[n] = -1.0;
        a[2 * n] = 1.0;
        a[3 * n + 1] = 1.0;
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            vec![1.0; m],
            vec![0.0; m * p],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut cache = FarkasClauseCache::new(&prob);
        cache.gamma_whiten = 0.0;
        // Exact cancellation on col 0: uz_buf[0] = 0.0, uz_abs_buf[0] = 2.0 > 0.0.
        // Row 2 has wk = -1.5e-13; ONLY with col 0 kept (wabs = 2.0) is kz_hi = +0.5e-13 > 0.
        cache.sc.z_sparse_buf = vec![(0, -1.0), (1, -1.0), (3, -1e-12)];
        let mut a_u_unit = vec![0.0f64; m * n];
        a_u_unit[0] = 1.0;
        a_u_unit[n] = -1.0;
        a_u_unit[2 * n] = 1.0;
        a_u_unit[2 * n + 1] = 0.15;
        a_u_unit[3 * n + 1] = 1.0;
        assert!(cache.certify_and_commit_z(
            &a_u_unit,
            &vec![1.0; m],
            &[1.0, 1.0, 0.0, 0.0],
            &vec![0.0; m * p],
            &vec![1.0; m],
            None,
            None
        ));
        let mut recs = Vec::new();
        cache.export_records(&mut recs);
        assert_eq!(recs.len(), 1);
        match &recs[0].mask {
            ClauseMask::W1(_, pm) => assert_ne!(
                pm[0] & (1u64 << 2),
                0,
                "cancelled col 0 must contribute to wabs"
            ),
            other => panic!("expected W1, got {other:?}"),
        }
    }

    #[test]
    fn test_multithread_hub_sync_and_large_p_k_learning() {
        use std::sync::Arc;
        use std::thread;

        for &m in &[450usize, 1350] {
            let hub = Arc::new(SharedClauseHub::from_local(&make_dummy_cache(m)));
            let handles: Vec<_> = (0..4usize)
                .map(|tid| {
                    let h = Arc::clone(&hub);
                    thread::spawn(move || {
                        let mut local = make_dummy_cache(m);
                        let mut synced = 0usize;
                        for step in 0..40usize {
                            let a = (tid * 97 + step * 7) % m;
                            let b = (a + 13 + tid) % m;
                            let c = (b + 29 + step) % m;
                            let rec = ClauseRecord::from_lits(
                                m,
                                &[a, b],
                                &[c],
                                0.1 + 0.01 * (tid as f32),
                                0.2 + 0.01 * (step as f32),
                            );
                            if local.insert_record(&rec) {
                                h.publish(rec);
                            }
                            if step % 5 == 0 {
                                h.sync_into(&mut synced, &mut local);
                            }
                        }
                        h.sync_into(&mut synced, &mut local);
                        local
                    })
                })
                .collect();
            let workers: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

            let mut ref_cache = make_dummy_cache(m);
            let mut synced_ref = 0usize;
            hub.sync_into(&mut synced_ref, &mut ref_cache);
            assert!(ref_cache.len() > 20);
            let mut exported = Vec::new();
            ref_cache.export_records(&mut exported);
            assert_eq!(exported.len(), ref_cache.len());

            // Hub-synced `ref_cache` must match naive evaluation of `hub`'s exported clauses exactly.
            for probe in 0..40usize {
                let idxs = [(probe * 11) % m, (probe * 23 + 3) % m, (probe * 37 + 7) % m];
                let key = ActiveSetKey::from_indices(m, &idxs);
                let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
                assert_eq!(ref_cache.is_cand_infeasible(&key), ri);
                let (mut mu, mut lam) = (vec![0.0f32; m], vec![0.0f32; m]);
                assert_eq!(
                    ref_cache.screen_implied_redundant(&key, &mut mu, &mut lam),
                    ra
                );
                assert_eq!(mu, rm);
                assert_eq!(lam, rl);
            }

            // Because `SharedClauseHub::publish` uses non-blocking `try_write`, a worker's local
            // store may retain extra un-broadcast local clauses in addition to every hub clause:
            // each worker must match naive evaluation of its own clauses AND dominate `hub`.
            for mut w in workers {
                let mut s = 0usize;
                hub.sync_into(&mut s, &mut w);
                let mut w_exported = Vec::new();
                w.export_records(&mut w_exported);
                assert_eq!(w_exported.len(), w.len());
                for probe in 0..40usize {
                    let idxs = [(probe * 11) % m, (probe * 23 + 3) % m, (probe * 37 + 7) % m];
                    let key = ActiveSetKey::from_indices(m, &idxs);
                    let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
                    let (wi, wa, wm, wl) = naive_eval_records(m, &w_exported, &key);
                    let got_i = w.is_cand_infeasible(&key);
                    assert_eq!(got_i, wi);
                    if ri {
                        assert!(
                            got_i,
                            "worker synced from hub must dominate hub infeasibility"
                        );
                    }
                    let (mut mu, mut lam) = (vec![0.0f32; m], vec![0.0f32; m]);
                    let got_a = w.screen_implied_redundant(&key, &mut mu, &mut lam);
                    assert_eq!(got_a, wa);
                    assert_eq!(mu, wm);
                    assert_eq!(lam, wl);
                    if !got_i {
                        if ra {
                            assert!(got_a, "worker synced from hub must dominate hub unit-prop");
                        }
                        for j in 0..m {
                            assert!(mu[j] >= rm[j]);
                            assert!(lam[j] >= rl[j]);
                        }
                    }
                }
            }
        }

        // Verify `p_eff > 32` (`p = 40`) and Tier-2 `k > 32` (`k = 36`) learn & certify!
        // Star-coupled normals `a_0 = e_0`, `a_r = 0.25 * e_0 + e_r` ensure `G_A^{-1} e_0` has
        // positive entry 0 and negative entries `1..36`, so `z_0 < 0` (`n_neg = 1 <= 8`) and `z_r > 0`.
        let (n, m, p) = (40usize, 40usize, 40usize);
        let (mut h, mut a, mut b) = (vec![0.0f64; n * n], vec![0.0f64; m * n], vec![0.0f64; m]);
        for i in 0..n {
            h[i * n + i] = 1.0;
            a[i * n + i] = 1.0;
            if i > 0 {
                a[i * n] = 0.25;
            }
        }
        b[0] = 1.0;
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut ws = crate::kkt::KktWorkspace::new(&prob);
        let active_36: Vec<usize> = (0..36).collect();
        assert!(
            ws.cache.clause_cache.learn_from_const_row(
                &active_36,
                None,
                ConstFail::DualSlot(0),
                &ws.pre.a_u_unit,
                &ws.pre.a_u_norms,
                &ws.pre.w_const_unit,
                &ws.pre.w_th_unit,
                &ws.pre.w_input_scale,
                ws.pre.eq.as_ref(),
                None,
            ),
            "Tier-2 learning must succeed for k=36 > 32 and p_eff=40 > 32"
        );
        assert!(ws
            .cache
            .clause_cache
            .is_cand_infeasible(&ActiveSetKey::from_indices(m, &active_36)));

        // Also exercise Tier-1 `learn_from_kkt_farkas` with `p_eff = 40 > 32` and an Inactive row (`r_work_buf`).
        let mut ws_t1 = crate::kkt::KktWorkspace::new(&prob);
        let active_1 = [0usize];
        let l_a = [1.0f64];
        let mut f_lam_1 = vec![0.0f64; p];
        f_lam_1[0] = 1.0;
        let mut f_u_1 = vec![0.0f64; n * p];
        f_u_1[0] = 1.0;
        let mut w_const_t1 = ws_t1.pre.w_const_unit.clone();
        w_const_t1[0] = 1.0;
        w_const_t1[39] = -2.0; // Inactive row 39 has negative constant slack -> Farkas ray on (Dual(0), Inactive(39))
        let mut w_th_t1 = ws_t1.pre.w_th_unit.clone();
        w_th_t1[39 * p + 39] = 0.01;
        let row_kinds = [RowKind::Dual(0), RowKind::Inactive(39)];
        let cert_rows = [(0u32, 1.0f64), (1u32, 1.0f64)];
        let expected_norms = [1.0f64, (1.0f64 * 1.0f64 + 0.01f64 * 0.01f64).sqrt()];
        assert!(
            ws_t1.cache.clause_cache.learn_from_kkt_farkas(
                &active_1,
                Tier1TriFactor::Cholesky(&l_a),
                &f_lam_1,
                &f_u_1,
                &cert_rows,
                0,
                &row_kinds,
                Some(&expected_norms),
                &ws_t1.pre.a_u_unit,
                &ws_t1.pre.a_u_norms,
                &w_const_t1,
                &w_th_t1,
                &ws_t1.pre.w_input_scale,
                ws_t1.pre.eq.as_ref(),
                None,
            ),
            "Tier-1 learn_from_kkt_farkas must succeed for p_eff=40 > 32 with cached raw_grad_norms"
        );
        assert!(ws_t1.cache.clause_cache.len() >= 1);

        // Also verify fallback with `raw_grad_norms = None` produces identical clause!
        let mut ws_t1_none = crate::kkt::KktWorkspace::new(&prob);
        assert!(
            ws_t1_none.cache.clause_cache.learn_from_kkt_farkas(
                &active_1,
                Tier1TriFactor::Cholesky(&l_a),
                &f_lam_1,
                &f_u_1,
                &cert_rows,
                0,
                &row_kinds,
                None,
                &ws_t1_none.pre.a_u_unit,
                &ws_t1_none.pre.a_u_norms,
                &w_const_t1,
                &w_th_t1,
                &ws_t1_none.pre.w_input_scale,
                ws_t1_none.pre.eq.as_ref(),
                None,
            ),
            "Tier-1 learn_from_kkt_farkas must succeed for p_eff=40 > 32 with None raw_grad_norms"
        );
        assert_eq!(
            ws_t1.cache.clause_cache.len(),
            ws_t1_none.cache.clause_cache.len()
        );
    }

    #[test]
    fn test_solve_gram_upper_r_matches_cholesky() {
        let r_mat = [2.0, 0.5, -1.0, 0.0, 1.5, 0.75, 0.0, 0.0, 0.8];
        let x_true = [1.25, -0.75, 2.5];
        let mut rx = [0.0f64; 3];
        for i in 0..3 {
            for j in i..3 {
                rx[i] += r_mat[i * 3 + j] * x_true[j];
            }
        }
        let mut rhs = [0.0f64; 3];
        for i in 0..3 {
            for m in 0..=i {
                rhs[i] += r_mat[m * 3 + i] * rx[m];
            }
        }
        assert!(solve_gram_in_place(
            Tier1TriFactor::MgsQr(&r_mat),
            3,
            &mut rhs
        ));
        for i in 0..3 {
            assert!((rhs[i] - x_true[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn test_certify_nonfinite_and_sparse_n_neg_fail_closed() {
        // Case 1: H = I_4, finite z = [(0, -1.5e308), (1, -1.5e308), (2, +1e250)].
        let (n, m, p) = (4usize, 4usize, 2usize);
        let mut h = vec![0.0f64; n * n];
        let mut a = vec![0.0f64; m * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
            a[i * n + i] = 1.0;
        }
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a.clone(),
            vec![1.0; m],
            vec![0.0; m * p],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut cache = FarkasClauseCache::new(&prob);
        cache.gamma_whiten = 0.0;
        let norms = vec![1.0f64; m];
        let w_th = vec![0.0f64; m * p];
        let w_scale = vec![1.0f64; m];

        // Case 1a-i: `ub_safe` overflows to -inf / NaN.
        cache.sc.z_sparse_buf = vec![(0, -1.5e308), (1, -1.5e308), (2, 1.0e250)];
        assert!(!cache.certify_and_commit_z(
            &a,
            &norms,
            &[1.0, 1.0, 0.0, 0.0],
            &w_th,
            &w_scale,
            None,
            None
        ));
        assert_eq!(cache.len(), 0);

        // Case 1a-ii: `ub_safe` stays finite (`-0.75e308 < -CERT_TOL`) while `z_au_l1` overflows to +inf.
        cache.sc.z_sparse_buf = vec![(0, -1.5e308), (1, -1.5e308), (2, 1.0e250)];
        assert!(!cache.certify_and_commit_z(
            &a,
            &norms,
            &[0.25, 0.25, 0.0, 0.0],
            &w_th,
            &w_scale,
            None,
            None
        ));
        assert_eq!(cache.len(), 0);

        // Case 1b: finite `ub_safe` & `z_au_l1`, but `uz_abs_buf[0] = NaN` (via `a_u_unit[0] = NaN`).
        let mut a_nan = a.clone();
        a_nan[0] = f64::NAN;
        cache.sc.z_sparse_buf = vec![(0, -1.0)];
        assert!(!cache.certify_and_commit_z(
            &a_nan,
            &norms,
            &[1.0, 0.0, 0.0, 0.0],
            &w_th,
            &w_scale,
            None,
            None
        ));
        assert_eq!(cache.len(), 0);

        // Case 1c: non-finite / negative `a_u_norms[i]` and `a_u_norms[k_idx]`.
        for &bad_nrm in &[f64::NAN, f64::INFINITY, -1.0] {
            let mut nrm_i = norms.clone();
            nrm_i[0] = bad_nrm;
            cache.sc.z_sparse_buf = vec![(0, -1.0)];
            assert!(!cache.certify_and_commit_z(
                &a,
                &nrm_i,
                &[1.0, 0.0, 0.0, 0.0],
                &w_th,
                &w_scale,
                None,
                None
            ));
            let mut nrm_k = norms.clone();
            nrm_k[2] = bad_nrm;
            cache.sc.z_sparse_buf = vec![(0, -1.0)];
            assert!(!cache.certify_and_commit_z(
                &a,
                &nrm_k,
                &[1.0, 0.0, 0.0, 0.0],
                &w_th,
                &w_scale,
                None,
                None
            ));
        }
        assert_eq!(cache.len(), 0);

        // Case 1d: finite `ub_safe`, `z_au_l1`, `uz_buf`, `uz_abs_buf`, but `kz_hi` becomes `NaN` (`-inf + inf`).
        let mut a_kz_nan = a.clone();
        a_kz_nan[2 * n] = 1.0e20;
        cache.sc.z_sparse_buf = vec![(0, -1.0e307)];
        assert!(!cache.certify_and_commit_z(
            &a_kz_nan,
            &norms,
            &[1.0e-300, 0.0, 0.0, 0.0],
            &w_th,
            &w_scale,
            None,
            None
        ));
        assert_eq!(cache.len(), 0);

        // Case 2: NaN weight in `alpha_buf`/`beta_buf` must NOT be swallowed by `f64::max`.
        let eye_r = [1.0, 0.0, 0.0, 1.0];
        cache.sc.alpha_buf = vec![1.0, f64::NAN];
        cache.sc.beta_buf.clear();
        assert!(!cache.solve_and_commit_from_buffers(
            &[0, 1],
            Tier1TriFactor::MgsQr(&eye_r),
            &a,
            &norms,
            &[1.0, 1.0, 0.0, 0.0],
            &w_th,
            &w_scale,
            None,
            None,
        ));
        cache.sc.alpha_buf = vec![1.0, 0.0];
        cache.sc.beta_buf = vec![(2, f64::NAN)];
        assert!(!cache.solve_and_commit_from_buffers(
            &[0, 1],
            Tier1TriFactor::MgsQr(&eye_r),
            &a,
            &norms,
            &[1.0, 1.0, 0.0, 0.0],
            &w_th,
            &w_scale,
            None,
            None,
        ));
        assert_eq!(cache.len(), 0);

        // Case 3: `ClauseMask::Sparse` with `n_neg > MAX_NEG_LITS_SPARSE_USIZE` (32) must be rejected, NEVER truncated.
        let mut sparse_cache = make_dummy_cache(600);
        let neg_full: [u16; MAX_NEG_LITS_SPARSE_USIZE] = std::array::from_fn(|i| i as u16);
        let neg_full_usize: Vec<usize> = (0..MAX_NEG_LITS_SPARSE_USIZE).collect();
        let bad_rec = ClauseRecord {
            mask: ClauseMask::Sparse {
                neg: neg_full,
                n_neg: (MAX_NEG_LITS_SPARSE_USIZE + 1) as u8,
                sig_n: (1u64 << MAX_NEG_LITS_SPARSE_USIZE) - 1,
                pos: Box::new([]),
            },
            s_mu: 0.5,
            s_lam: 0.0,
        };
        let good_rec = ClauseRecord::from_lits(600, &neg_full_usize, &[], 0.5, 0.0);
        assert!(!sparse_cache.insert_record(&bad_rec));
        assert_eq!(sparse_cache.len(), 0);
        assert!(!bad_rec.mask.subsumes(&good_rec.mask));
        assert!(!good_rec.mask.subsumes(&bad_rec.mask));
    }

    #[test]
    fn test_full_width_and_cross_word_two_bad_unit_prop() {
        // Part 1: Full word widths `m = 64, 128, 256, 512` (including bit `m - 1`), AVX2 vs scalar vs naive.
        for &m in &[64usize, 128, 256, 512] {
            let mut c_avx = make_dummy_cache(m);
            let mut c_sca = make_dummy_cache(m);
            let mut rng =
                0x51a7_c0de_1234_9876_u64 ^ (m as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let hi = m - 1;
            let fixed = [
                ClauseRecord::from_lits(m, &[0, 63, hi], &[1], 0.4, 0.5),
                ClauseRecord::from_lits(m, &[63, hi], &[0, 2], 0.6, 0.7),
                ClauseRecord::from_lits(m, &[hi], &[63], 0.8, 0.9),
                ClauseRecord::from_lits(m, &[], &[0, 63, hi], 0.0, 0.35),
            ];
            for r in &fixed {
                assert!(c_avx.insert_record(r));
                assert!(c_sca.insert_record(r));
            }
            for step in 0..80usize {
                let nn = (next_u64() % 5) as usize;
                let np = (next_u64() % 4) as usize;
                if nn + np == 0 {
                    continue;
                }
                let neg: Vec<usize> = (0..nn).map(|_| (next_u64() as usize) % m).collect();
                let pos: Vec<usize> = (0..np).map(|_| (next_u64() as usize) % m).collect();
                let rec = ClauseRecord::from_lits(
                    m,
                    &neg,
                    &pos,
                    0.1 + 0.005 * (step as f32),
                    0.2 + 0.005 * (step as f32),
                );
                let r1 = c_avx.insert_record(&rec);
                let r2 = c_sca.insert_record(&rec);
                assert_eq!(r1, r2);
            }
            force_scalar(&mut c_sca);
            let mut exported = Vec::new();
            c_avx.export_records(&mut exported);
            for probe in 0..80usize {
                let mut idxs = Vec::new();
                if probe % 3 == 0 {
                    idxs.push(hi);
                }
                if probe % 2 == 0 {
                    idxs.push(63);
                }
                let k = (next_u64() % 7) as usize;
                for _ in 0..k {
                    idxs.push((next_u64() as usize) % m);
                }
                let key = ActiveSetKey::from_indices(m, &idxs);
                let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
                assert_eq!(c_avx.is_cand_infeasible(&key), ri);
                assert_eq!(c_sca.is_cand_infeasible(&key), ri);
                let (mut mu_a, mut lam_a) = (vec![0.0f32; m], vec![0.0f32; m]);
                let (mut mu_s, mut lam_s) = (vec![0.0f32; m], vec![0.0f32; m]);
                assert_eq!(
                    c_avx.screen_implied_redundant(&key, &mut mu_a, &mut lam_a),
                    ra
                );
                assert_eq!(
                    c_sca.screen_implied_redundant(&key, &mut mu_s, &mut lam_s),
                    ra
                );
                assert_eq!(mu_a, rm);
                assert_eq!(lam_a, rl);
                assert_eq!(mu_s, rm);
                assert_eq!(lam_s, rl);
            }
        }

        // Part 2: Deterministic "word 0 ONLY bit 63 bad + word (W-1) ONLY bit (m-1) bad" for W=4 (m=256) & W=8 (m=512).
        // Must NEVER be misclassified as `exactly_one` by AVX2 or scalar `scan_unit_prop`.
        for &m in &[256usize, 512] {
            let hi = m - 1;
            let cases: &[(&[usize], &[usize], &[usize], &[usize], bool, usize)] = &[
                // (neg, pos, two_bad_key, one_bad_key, one_bad_is_pos, one_bad_bit)
                (&[0, 63, hi], &[], &[0], &[0, 63], false, hi),
                (&[0, 63], &[hi], &[0, hi], &[0, 63, hi], true, hi),
                (&[0], &[63, hi], &[0, 63, hi], &[0, hi], true, hi),
                (&[], &[63, hi], &[63, hi], &[hi], true, hi),
            ];
            for &(neg, pos, two_bad, one_bad, one_is_pos, one_bit) in cases {
                let mut c_avx = make_dummy_cache(m);
                let mut c_sca = make_dummy_cache(m);
                let rec = ClauseRecord::from_lits(m, neg, pos, 0.77, 0.88);
                assert!(c_avx.insert_record(&rec));
                assert!(c_sca.insert_record(&rec));
                force_scalar(&mut c_sca);

                let key2 = ActiveSetKey::from_indices(m, two_bad);
                assert!(!c_avx.is_cand_infeasible(&key2));
                assert!(!c_sca.is_cand_infeasible(&key2));
                let (mut mu_a, mut lam_a) = (vec![0.0f32; m], vec![0.0f32; m]);
                let (mut mu_s, mut lam_s) = (vec![0.0f32; m], vec![0.0f32; m]);
                assert!(!c_avx.screen_implied_redundant(&key2, &mut mu_a, &mut lam_a));
                assert!(!c_sca.screen_implied_redundant(&key2, &mut mu_s, &mut lam_s));
                assert!(mu_a.iter().all(|&v| v == 0.0) && lam_a.iter().all(|&v| v == 0.0));
                assert!(mu_s.iter().all(|&v| v == 0.0) && lam_s.iter().all(|&v| v == 0.0));

                let key1 = ActiveSetKey::from_indices(m, one_bad);
                assert!(c_avx.screen_implied_redundant(&key1, &mut mu_a, &mut lam_a));
                assert!(c_sca.screen_implied_redundant(&key1, &mut mu_s, &mut lam_s));
                assert_eq!(mu_a, mu_s);
                assert_eq!(lam_a, lam_s);
                if one_is_pos {
                    assert!((lam_a[one_bit] - 0.88).abs() < 1e-6);
                } else {
                    assert!((mu_a[one_bit] - 0.77).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn test_sparse_unit_evict_no_n_evict_and_m_boundaries() {
        // Part 1: `m = 513` first Sparse tier: `allow_unit_evict` with cross-watch `prop_small_n_buckets.swap_remove`
        // rewriting `link.1` back-pointer, followed by evicting the moved entry, plus `no_n_buckets` eviction.
        let m = 513usize;
        let mut cs = make_dummy_cache(m);
        assert!(matches!(cs.store, ClauseStoreBackend::Sparse(_)));
        assert!(!cs.insert_record(&ClauseRecord::from_lits(m, &[513], &[], 0.5, 0.5)));

        // Fill watch 10 (entry 5 has n_pos=3, others n_pos=2) and watch 11 (LAST entry 127 has n_pos=3).
        for i in 0..MAX_PER_WATCH {
            let pos: Vec<usize> = if i == 5 {
                vec![20 + i, 200 + i, 405]
            } else {
                vec![20 + i, 200 + i]
            };
            assert!(cs.insert_record(&ClauseRecord::from_lits(m, &[10], &pos, 0.1, 0.1)));
        }
        for i in 0..MAX_PER_WATCH {
            let pos: Vec<usize> = if i == MAX_PER_WATCH - 1 {
                vec![20 + i, 200 + i, 450]
            } else {
                vec![20 + i, 200 + i]
            };
            assert!(cs.insert_record(&ClauseRecord::from_lits(m, &[11], &pos, 0.1, 0.1)));
        }
        assert_eq!(cs.len(), 2 * MAX_PER_WATCH);

        // Unit clause on watch 10 triggers `allow_unit_evict`, swap-removing `prop_small_n_buckets[5]`
        // and relocating `(w=11, prim=127)` from slot 255 into slot 5 (updating its `link.1 = 5`).
        assert!(cs.insert_record(&ClauseRecord::from_lits(m, &[10], &[], 0.91, 0.0)));
        assert_eq!(cs.len(), 2 * MAX_PER_WATCH);
        // Unit clause on watch 11 evicts `(w=11, prim=127)` via its UPDATED `link.1 = 5`!
        assert!(cs.insert_record(&ClauseRecord::from_lits(m, &[11], &[], 0.92, 0.0)));
        assert_eq!(cs.len(), 2 * MAX_PER_WATCH);

        // Fill `no_n_buckets` with 128 clauses (`n_pos = 3`), then evict with a shorter `n_pos = 1` clause.
        for i in 0..MAX_PER_WATCH {
            assert!(cs.insert_record(&ClauseRecord::from_lits(
                m,
                &[],
                &[50 + i, 200 + i, 350 + i],
                0.0,
                0.15
            )));
        }
        assert_eq!(cs.len(), 3 * MAX_PER_WATCH);
        assert!(cs.insert_record(&ClauseRecord::from_lits(m, &[], &[512], 0.0, 0.88)));
        assert_eq!(cs.len(), 3 * MAX_PER_WATCH);

        // Verify exact naive-scan parity after all `swap_remove` and `no_n_buckets` evictions.
        let mut exported = Vec::new();
        cs.export_records(&mut exported);
        assert_eq!(exported.len(), cs.len());
        let probes: &[&[usize]] = &[
            &[],
            &[10],
            &[11],
            &[512],
            &[10, 512],
            &[11, 512],
            &[25, 205, 512],
        ];
        for &idxs in probes {
            let key = ActiveSetKey::from_indices(m, idxs);
            let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
            assert_eq!(cs.is_cand_infeasible(&key), ri);
            let (mut mu, mut lam) = (vec![0.0f32; m], vec![0.0f32; m]);
            assert_eq!(cs.screen_implied_redundant(&key, &mut mu, &mut lam), ra);
            assert_eq!(mu, rm);
            assert_eq!(lam, rl);
        }

        // Part 2: Boundary `m = 65_534` (index `65_533` right below `AUX_SMALL_N = 65_534`) & `m = 65_535` disabled.
        // Build `NormalizedProblem` from a tiny raw problem and override `m_ineq` to avoid O(m^2) debug collinear scan.
        let m_max = MAX_M_INEQ;
        assert_eq!(m_max, 65_534);
        let raw_tiny = make_raw(
            2,
            2,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0; 4],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 1.0],
            vec![0.0; 4],
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
        );
        let mut prob_bnd = NormalizedProblem::from_raw(&raw_tiny).unwrap();
        prob_bnd.m_ineq = m_max;
        let mut c_max = FarkasClauseCache::new(&prob_bnd);
        assert!(c_max.is_enabled());
        assert!(matches!(c_max.store, ClauseStoreBackend::Sparse(_)));
        let hi = m_max - 1; // 65_533
        assert!(!c_max.insert_record(&ClauseRecord::from_lits(m_max, &[m_max], &[], 0.5, 0.5)));
        assert!(c_max.insert_record(&ClauseRecord::from_lits(
            m_max,
            &[0, hi],
            &[hi - 1],
            0.42,
            0.63
        )));
        assert!(c_max.insert_record(&ClauseRecord::from_lits(
            m_max,
            &[hi],
            &[hi - 2],
            0.55,
            0.71
        )));
        assert!(c_max.insert_record(&ClauseRecord::from_lits(
            m_max,
            &[],
            &[hi - 3, hi],
            0.0,
            0.33
        )));
        let mut exp_max = Vec::new();
        c_max.export_records(&mut exp_max);
        assert_eq!(exp_max.len(), 3);
        let max_probes: &[&[usize]] = &[
            &[0, hi],
            &[0],
            &[hi],
            &[hi, hi - 1],
            &[hi, hi - 2],
            &[hi - 3],
            &[hi - 3, hi],
        ];
        for &idxs in max_probes {
            let key = ActiveSetKey::from_indices(m_max, idxs);
            let (ri, ra, rm, rl) = naive_eval_records(m_max, &exp_max, &key);
            assert_eq!(c_max.is_cand_infeasible(&key), ri);
            let (mut mu, mut lam) = (vec![0.0f32; m_max], vec![0.0f32; m_max]);
            assert_eq!(c_max.screen_implied_redundant(&key, &mut mu, &mut lam), ra);
            assert_eq!(mu, rm);
            assert_eq!(lam, rl);
        }
        prob_bnd.m_ineq = MAX_M_INEQ + 1;
        let c_over = FarkasClauseCache::new(&prob_bnd);
        assert!(!c_over.is_enabled());
    }

    #[test]
    fn test_tier2_farkas_large_p_k_shrink_and_z_norm() {
        // Star-coupled two-group problem (`n = 40, m = 40, p = 40`):
        // group 1 (`0..36`) rooted at row 0; group 2 (`36..40`) rooted at row 36.
        let (n, m, p) = (40usize, 40usize, 40usize);
        let (mut h, mut a, mut b) = (vec![0.0f64; n * n], vec![0.0f64; m * n], vec![0.0f64; m]);
        for i in 0..n {
            h[i * n + i] = 1.0;
            a[i * n + i] = 1.0;
            if i < 36 {
                a[i * n + 36] = 0.1;
                if i > 0 {
                    a[i * n] = 0.25;
                }
            } else if i > 36 {
                a[i * n + 36] = 0.25;
            }
        }
        b[0] = 1.0;
        b[36] = 1.0;
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();

        let active_36: Vec<usize> = (0..36).collect();
        let mut f_lam_36 = vec![0.0f64; 36 * p];
        f_lam_36[0] = 1.0;
        let f_z_zero = vec![0.0f64; n * p];
        let rk_0 = [RowKind::Dual(0)];

        // Learn at `p_eff = 40, k = 36` with huge ray weight `1e200` (`||z||_inf` normalization).
        let mut ws_huge = crate::kkt::KktWorkspace::new(&prob);
        assert!(ws_huge.cache.clause_cache.learn_from_tier2_farkas(
            &prob,
            &active_36,
            &f_lam_36,
            &f_z_zero,
            &[(0u32, 1.0e200)],
            &rk_0,
            &ws_huge.pre.a_u_unit,
            &ws_huge.pre.a_u_norms,
            &ws_huge.pre.w_const_unit,
            &ws_huge.pre.w_th_unit,
            &ws_huge.pre.w_input_scale,
            ws_huge.pre.eq.as_ref(),
            None,
        ));
        let mut ws_unit = crate::kkt::KktWorkspace::new(&prob);
        assert!(ws_unit.cache.clause_cache.learn_from_tier2_farkas(
            &prob,
            &active_36,
            &f_lam_36,
            &f_z_zero,
            &[(0u32, 1.0)],
            &rk_0,
            &ws_unit.pre.a_u_unit,
            &ws_unit.pre.a_u_norms,
            &ws_unit.pre.w_const_unit,
            &ws_unit.pre.w_th_unit,
            &ws_unit.pre.w_input_scale,
            ws_unit.pre.eq.as_ref(),
            None,
        ));
        let (mut rec_huge, mut rec_unit) = (Vec::new(), Vec::new());
        ws_huge.cache.clause_cache.export_records(&mut rec_huge);
        ws_unit.cache.clause_cache.export_records(&mut rec_unit);
        assert_eq!(rec_huge.len(), 1);
        assert_eq!(rec_unit.len(), 1);
        assert_eq!(rec_huge[0].mask, rec_unit[0].mask);
        assert!((rec_huge[0].s_mu - rec_unit[0].s_mu).abs() < 1e-6);
        assert!((rec_huge[0].s_lam - rec_unit[0].s_lam).abs() < 1e-6);

        // Reuse the SAME `ws_huge` (`LearnScratch` sized for k=36) while shrinking to `k = 4`.
        let active_4 = [36usize, 37, 38, 39];
        let mut f_lam_4 = vec![0.0f64; 4 * p];
        f_lam_4[0] = 1.0;
        let rk_36 = [RowKind::Dual(36)];
        assert!(ws_huge.cache.clause_cache.learn_from_tier2_farkas(
            &prob,
            &active_4,
            &f_lam_4,
            &f_z_zero,
            &[(0u32, 1.0e150)],
            &rk_36,
            &ws_huge.pre.a_u_unit,
            &ws_huge.pre.a_u_norms,
            &ws_huge.pre.w_const_unit,
            &ws_huge.pre.w_th_unit,
            &ws_huge.pre.w_input_scale,
            ws_huge.pre.eq.as_ref(),
            None,
        ));
        assert_eq!(ws_huge.cache.clause_cache.len(), 2);
        assert!(ws_huge
            .cache
            .clause_cache
            .is_cand_infeasible(&ActiveSetKey::from_indices(m, &active_36)));
        assert!(ws_huge
            .cache
            .clause_cache
            .is_cand_infeasible(&ActiveSetKey::from_indices(m, &active_4)));

        // Out-of-bounds `RowKind::Dual(99)` must fail closed without panicking.
        assert!(!ws_huge.cache.clause_cache.learn_from_tier2_farkas(
            &prob,
            &[99usize],
            &f_lam_4,
            &f_z_zero,
            &[(0u32, 1.0)],
            &[RowKind::Dual(99)],
            &ws_huge.pre.a_u_unit,
            &ws_huge.pre.a_u_norms,
            &ws_huge.pre.w_const_unit,
            &ws_huge.pre.w_th_unit,
            &ws_huge.pre.w_input_scale,
            ws_huge.pre.eq.as_ref(),
            None,
        ));
    }

    #[test]
    fn test_l1_subsumption_min_neg_and_avx2_word0_parity() {
        // 1. L1 negative-literal subsumption early-out in `can_accept_lits`, preserving pair margin upgrades.
        let mut s1 = BitMaskStore::<1>::new(48);
        assert!(s1.insert(FixedMask([1u64 << 2]), FixedMask([0]), 0.5, 0.0, 4));
        assert!(s1.insert(
            FixedMask([(1u64 << 5) | (1u64 << 7)]),
            FixedMask([0]),
            0.25,
            0.0,
            4
        ));
        // Unit subsumption: `n_neg >= 2` containing bit 2 is rejected immediately.
        assert!(!s1.can_accept_lits(&[2, 9]));
        assert!(!s1.can_accept_lits(&[1, 2, 9]));
        // Unit margin upgrade (`n_neg == 1`) is STILL accepted.
        assert!(s1.can_accept_lits(&[2]));
        // Pair `aa_mask` subsumption: `n_neg >= 3` containing `{5, 7}` is rejected immediately,
        // while `n_neg == 2` (`{5, 7}`) is STILL accepted so `n_neg == 2 && n_pos == 0` can upgrade margin!
        assert!(s1.can_accept_lits(&[5, 7]));
        assert!(!s1.can_accept_lits(&[5, 7, 11]));
        assert!(s1.can_accept_lits(&[5, 11, 13]));

        // 2. `bucket_min_neg` tracking + W=1 odd/even 2x-unroll AVX2 vs scalar parity.
        let mut s1_scalar = BitMaskStore::<1>::new(64);
        s1_scalar.use_avx2 = false;
        let mut s1_avx2 = BitMaskStore::<1>::new(64);
        // Insert 11 distinct 4-neg clauses sharing bit 0 (3 buckets -> tests 2x unroll + odd tail!).
        for idx in 0..11usize {
            let nm = FixedMask([(1u64 << 0)
                | (1u64 << (1 + idx))
                | (1u64 << (20 + idx))
                | (1u64 << (40 + idx))]);
            let pm = FixedMask([1u64 << (55 + (idx % 8))]);
            assert!(s1_scalar.insert(nm, pm, 0.1, 0.1, 4));
            assert!(s1_avx2.insert(nm, pm, 0.1, 0.1, 4));
        }
        // Duplicate / subsumed insert must match across scalar & AVX2 `check_subsumed_in_list`.
        let dup_nm = FixedMask([(1u64 << 0) | (1u64 << 10) | (1u64 << 29) | (1u64 << 49)]);
        let dup_pm = FixedMask([1u64 << (55 + (9 % 8))]);
        assert!(!s1_scalar.insert(dup_nm, dup_pm, 0.5, 0.5, 4));
        assert!(!s1_avx2.insert(dup_nm, dup_pm, 0.5, 0.5, 4));
        // Verify `bucket_min_neg` skips candidate with fewer bits than min_neg while hitting exact matches.
        for bit0 in [0u64, 1u64] {
            for idx in 0..11usize {
                let hit = FixedMask([bit0
                    | (1u64 << (1 + idx))
                    | (1u64 << (20 + idx))
                    | (1u64 << (40 + idx))]);
                assert_eq!(s1_scalar.is_infeasible(hit), s1_avx2.is_infeasible(hit));
                assert_eq!(s1_avx2.is_infeasible(hit), bit0 == 1);
                // Positive literal active -> not infeasible.
                let blocked = FixedMask([hit.0[0] | (1u64 << (55 + (idx % 8)))]);
                assert!(!s1_scalar.is_infeasible(blocked));
                assert!(!s1_avx2.is_infeasible(blocked));
            }
            // Small candidate (`popcount == 2 < min_neg == 4`) must return false cleanly.
            let small = FixedMask([bit0 | (1u64 << 3)]);
            assert!(!s1_scalar.is_infeasible(small));
            assert!(!s1_avx2.is_infeasible(small));
        }

        // 3. W=2 (`m = 100 > 64`) word-0 short-circuit AVX2 vs scalar parity.
        let mut s2_scalar = BitMaskStore::<2>::new(100);
        s2_scalar.use_avx2 = false;
        let mut s2_avx2 = BitMaskStore::<2>::new(100);
        for idx in 0..9usize {
            let nm = FixedMask([
                (1u64 << 3) | (1u64 << (10 + idx)),
                (1u64 << idx) | (1u64 << (16 + idx)),
            ]);
            let pm = FixedMask([0, 1u64 << (30 + (idx % 4))]);
            assert!(s2_scalar.insert(nm, pm, 0.1, 0.1, 4));
            assert!(s2_avx2.insert(nm, pm, 0.1, 0.1, 4));
        }
        // Cases where word-0 misses (short-circuit taken), word-0 matches & word-1 misses, and both match!
        for idx in 0..9usize {
            let w0_hit = (1u64 << 3) | (1u64 << (10 + idx));
            let w1_hit = (1u64 << idx) | (1u64 << (16 + idx));
            for cand in [
                FixedMask([1u64 << 3, w1_hit]),   // word-0 miss -> short-circuit
                FixedMask([w0_hit, 1u64 << idx]), // word-0 hit, word-1 miss
                FixedMask([w0_hit, w1_hit]),      // full hit
                FixedMask([w0_hit, w1_hit | (1u64 << (30 + (idx % 4)))]), // blocked by pm in word 1
            ] {
                assert_eq!(s2_scalar.is_infeasible(cand), s2_avx2.is_infeasible(cand));
            }
            assert!(s2_avx2.is_infeasible(FixedMask([w0_hit, w1_hit])));
        }
    }

    #[test]
    fn test_margin_upgrade_and_eviction_parity() {
        // Exercises margin upgrades, shorter-clause evictions, bidirectional aux-link invariants,
        // and exact naive-oracle parity across BitMaskStore<1>, BitMaskStore<2>, and SparseClauseStore.
        fn check_bitmask<const W: usize>(m: usize)
        where
            MaskCfg: MaskConfig<W>,
        {
            let mut st = BitMaskStore::<W>::new(m);
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            for k in 0..MAX_PER_WATCH {
                let mut nm = FixedMask::<W>::bit(0);
                let mut pm = FixedMask::<W>::zero();
                let b1 = 1 + (k % 11);
                let b2 = 12 + ((k / 11) % 11);
                let b3 = 23 + (k % 7);
                let b4 = (m - 1) - (k % 5);
                nm.set_bit(b1);
                nm.set_bit(b2);
                nm.set_bit(b3);
                nm.set_bit(b4);
                pm.set_bit(30 + (k % 8));
                let (sm, sl) = if k % 3 == 0 {
                    (0.25 + (k as f32) * 1e-3, 0.0)
                } else {
                    (0.0, 0.0)
                };
                let _ = st.insert(nm, pm, sm, sl, 4);
            }
            for k in (1..MAX_PER_WATCH).step_by(3) {
                let mut nm = FixedMask::<W>::bit(0);
                let mut pm = FixedMask::<W>::zero();
                nm.set_bit(1 + (k % 11));
                nm.set_bit(12 + ((k / 11) % 11));
                nm.set_bit(23 + (k % 7));
                nm.set_bit((m - 1) - (k % 5));
                pm.set_bit(30 + (k % 8));
                assert!(!st.insert(nm, pm, 0.0, 0.75, 4));
            }
            for k in 0..48usize {
                let mut nm = FixedMask::<W>::bit(0);
                nm.set_bit(2 + (k % 9));
                nm.set_bit(13 + ((k / 9) % 9));
                let pm = FixedMask::<W>::bit(31 + (k % 7));
                let (sm, sl) = if k % 2 == 0 { (0.0, 0.0) } else { (0.5, 0.2) };
                let _ = st.insert(nm, pm, sm, sl, 4);
            }
            let mut no_n_pm = FixedMask::<W>::bit(4);
            no_n_pm.set_bit(5);
            no_n_pm.set_bit(6);
            assert!(st.insert(FixedMask::<W>::zero(), no_n_pm, 0.0, 0.0, 4));
            assert!(!st.insert(FixedMask::<W>::zero(), no_n_pm, 0.0, 0.42, 4));

            for w in 0..m {
                let list = &st.infeas_buckets[w];
                assert_eq!(st.infeas_bkt_nonempty.test_bit(w), list.len > 0);
                for idx in 0..list.len {
                    let (ab, ai) = list.links[idx];
                    assert_ne!(ab, AUX_NONE);
                    let back = if (ab as usize) < BitMaskStore::<W>::BITS {
                        st.prop_aux_buckets[ab as usize].links[ai as usize]
                    } else {
                        st.prop_small_n_buckets.links[ai as usize]
                    };
                    assert_eq!(back, (w as u16, idx as u16));
                }
            }

            let mut exported = Vec::new();
            st.export_records(&mut exported);
            for _ in 0..64 {
                let mut idxs = Vec::new();
                for bit in 0..m {
                    if (next() & 3) == 0 {
                        idxs.push(bit);
                    }
                }
                let key = ActiveSetKey::from_indices(m, &idxs);
                let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
                let mut mask = FixedMask::<W>::zero();
                for &b in &idxs {
                    mask.set_bit(b);
                }
                assert_eq!(st.is_infeasible(mask), ri);
                let (mut mu, mut lam) = (vec![0.0f32; m], vec![0.0f32; m]);
                assert_eq!(st.screen_implied_redundant(mask, &mut mu, &mut lam), ra);
                assert_eq!(mu, rm);
                assert_eq!(lam, rl);
            }
        }

        check_bitmask::<1>(48);
        check_bitmask::<2>(100);

        let m = 520usize;
        let mut sp = SparseClauseStore::new(m);
        for k in 0..MAX_PER_WATCH {
            let mut neg = [
                0u16,
                (1 + (k % 13)) as u16,
                (20 + ((k / 13) % 13)) as u16,
                (40 + (k % 11)) as u16,
                (500 + (k % 19)) as u16,
            ];
            neg.sort_unstable();
            let pos = [(100 + (k % 9)) as u16];
            let (sm, sl) = if k % 3 == 0 { (0.3, 0.0) } else { (0.0, 0.0) };
            let _ = sp.insert(&neg, &pos, sm, sl, 4);
        }
        for k in (1..MAX_PER_WATCH).step_by(3) {
            let mut neg = [
                0u16,
                (1 + (k % 13)) as u16,
                (20 + ((k / 13) % 13)) as u16,
                (40 + (k % 11)) as u16,
                (500 + (k % 19)) as u16,
            ];
            neg.sort_unstable();
            let pos = [(100 + (k % 9)) as u16];
            assert!(!sp.insert(&neg, &pos, 0.0, 0.6, 4));
        }
        for k in 0..48usize {
            let neg = [0u16, (2 + (k % 11)) as u16, (21 + ((k / 11) % 11)) as u16];
            let pos = [(101 + (k % 7)) as u16];
            let (sm, sl) = if k % 2 == 0 { (0.0, 0.0) } else { (0.4, 0.15) };
            let _ = sp.insert(&neg, &pos, sm, sl, 4);
        }
        assert!(sp.insert(&[], &[10, 11, 12], 0.0, 0.0, 4));
        assert!(!sp.insert(&[], &[10, 11, 12], 0.0, 0.5, 4));

        for w in 0..m {
            if let Some(ref bkt) = sp.infeas_buckets[w] {
                for (idx, e) in bkt.entries.iter().enumerate() {
                    let (ab, ai) = e.link;
                    assert_ne!(ab, AUX_NONE);
                    let back = if (ab as usize) < m {
                        sp.prop_aux_buckets[ab as usize].as_ref().unwrap().entries[ai as usize].link
                    } else {
                        sp.prop_small_n_buckets.entries[ai as usize].link
                    };
                    assert_eq!(back, (w as u16, idx as u16));
                }
            }
        }
        let mut exported = Vec::new();
        sp.export_records(&mut exported);
        let probes: &[&[usize]] = &[
            &[0, 2, 21],
            &[0, 2],
            &[0, 1, 20, 40, 500],
            &[0, 1, 20, 40],
            &[10, 11],
            &[10, 11, 12],
        ];
        for &idxs in probes {
            let key = ActiveSetKey::from_indices(m, idxs);
            let (ri, ra, rm, rl) = naive_eval_records(m, &exported, &key);
            let mut words = vec![0u64; m.div_ceil(64)];
            for &b in idxs {
                words[b >> 6] |= 1u64 << (b & 63);
            }
            assert_eq!(sp.is_infeasible(&words), ri);
            let (mut mu, mut lam) = (vec![0.0f32; m], vec![0.0f32; m]);
            assert_eq!(sp.screen_implied_redundant(&words, &mut mu, &mut lam), ra);
            assert_eq!(mu, rm);
            assert_eq!(lam, rl);
        }
    }

    #[test]
    fn test_shared_hub_sig_subsumption_and_lossless_pending_batch_publish() {
        // 1. Verify `ClauseSig` pre-filter has zero false negatives across all `ClauseMask` widths.
        for &m in &[32usize, 100, 220, 450, 900] {
            let hub = SharedClauseHub::from_local(&make_dummy_cache(m));
            let base = ClauseRecord::from_lits(m, &[1, m / 2], &[3], 0.2, 0.1);
            let sup = ClauseRecord::from_lits(m, &[1, m / 2, m - 2], &[3, m - 1], 0.2, 0.1);
            let disjoint = ClauseRecord::from_lits(m, &[2, m - 2], &[4], 0.2, 0.1);
            assert!(base.mask.subsumes(&sup.mask));
            assert!(hub.publish(base));
            assert!(
                !hub.publish(sup),
                "subsumed clause must be rejected for m={m}"
            );
            assert!(
                hub.publish(disjoint),
                "non-subsumed clause must be accepted for m={m}"
            );
            assert_eq!(hub.len_hint(), 2);
            assert!(hub.heap_bytes() > 0);
        }

        // 2. Verify write-lock contention buffers clauses (preferring shortest `n_neg` when full)
        //    and commits them losslessly via `flush_pending_publish` once contention clears.
        let m = 48usize;
        let hub = SharedClauseHub::from_local(&make_dummy_cache(m));
        let mut cache = make_dummy_cache(m);
        {
            let _write_hold = hub.inner.write().unwrap();
            // Fill pending buffer to `MAX_PENDING_PUBLISH` with long (`n_neg = 4`) clauses.
            for i in 0..MAX_PENDING_PUBLISH {
                let a = i % 10;
                let b = 10 + (i % 10);
                let c = 20 + ((i / 10) % 10);
                let d = 30 + (i % 18);
                let rec = ClauseRecord::from_lits(m, &[a, b, c, d], &[], 0.1, 0.0);
                cache.queue_or_publish_clause(&hub, rec);
            }
            assert_eq!(cache.pending_publish.len(), MAX_PENDING_PUBLISH);
            // A short unit clause (`n_neg = 1`) must evict one of the longer clauses rather than drop.
            let unit = ClauseRecord::from_lits(m, &[47], &[], 0.5, 0.0);
            cache.queue_or_publish_clause(&hub, unit.clone());
            assert_eq!(cache.pending_publish.len(), MAX_PENDING_PUBLISH);
            assert!(cache.pending_publish.contains(&unit));
            assert_eq!(hub.len_hint(), 0);
        }
        cache.flush_pending_publish(&hub);
        assert!(cache.pending_publish_is_empty());
        assert!(hub.len_hint() > 0);
        let mut synced = 0usize;
        let mut peer = make_dummy_cache(m);
        hub.sync_into(&mut synced, &mut peer);
        assert!(
            peer.is_cand_infeasible(&ActiveSetKey::from_indices(m, &[47])),
            "short buffered unit clause must survive contention and propagate to peers"
        );
    }

    #[test]
    fn test_sparse_clause_m_gt_512_unlock() {
        // 1. `MAX_NEG_LITERALS = 16` across both `BitMaskStore<W>` and `SparseClauseStore`,
        //    `m = 512` gets `max_pos_lits = (512 * 3 / 4).clamp(32, 384) = 384`, and `m = 990` gets 594.
        let mut cache990 = make_dummy_cache(990);
        assert_eq!(cache990.max_pos_lits, 594);
        assert_eq!(cache990.max_neg_lits(), 16);

        let mut cache512 = make_dummy_cache(512);
        assert_eq!(cache512.max_pos_lits, 384);
        assert_eq!(cache512.max_neg_lits(), 16);
        let neg16: Vec<usize> = (0..16).collect();
        let neg17: Vec<usize> = (0..17).collect();
        assert!(
            cache512.insert_record(&ClauseRecord::from_lits(512, &neg16, &[400], 0.5, 0.0)),
            "BitMaskStore (m <= 512) must accept n_neg = 16"
        );
        assert!(
            !cache512.insert_record(&ClauseRecord::from_lits(512, &neg17, &[], 0.5, 0.0)),
            "BitMaskStore (m <= 512) must enforce MAX_NEG_LITERALS = 16"
        );

        // 2. Insert a 12-negative, 350-positive sparse clause at `m = 990`, verify infeas check
        //    + SharedClauseHub propagation, AND verify `mr_screen` `prop_aux` gating skips long
        //    clauses (`n_neg > 8 || n_pos > 24`) while indexing short clauses (`n_neg <= 8 && n_pos <= 24`).
        let neg12: Vec<usize> = (0..12).map(|i| i * 17 + 3).collect();
        let pos350: Vec<usize> = (300..650).collect();
        let rec_big = ClauseRecord::from_lits(990, &neg12, &pos350, 0.4, 0.25);
        assert!(
            cache990.insert_record(&rec_big),
            "m=990 SparseClauseStore must accept n_neg=12 and n_pos=350"
        );
        assert_eq!(cache990.len(), 1);
        assert!(cache990.is_cand_infeasible(&ActiveSetKey::from_indices(990, &neg12)));
        let mut with_pos = neg12.clone();
        with_pos.push(300);
        assert!(!cache990.is_cand_infeasible(&ActiveSetKey::from_indices(990, &with_pos)));

        // Long clause (`n_neg = 12 > 8, n_pos = 350 > 24`) must NOT bloat `prop_aux` / `mr_screen`:
        let mut mu_lo = vec![0.0f32; 990];
        let mut lam_lo = vec![0.0f32; 990];
        assert!(!cache990.screen_implied_redundant(
            &ActiveSetKey::from_indices(990, &neg12[..11]),
            &mut mu_lo,
            &mut lam_lo,
        ));

        // Short clause (`n_neg = 8, n_pos = 24`) MUST fire unit propagation in `mr_screen`:
        let neg8: Vec<usize> = (0..8).map(|i| i * 19 + 5).collect();
        let pos24: Vec<usize> = (700..724).collect();
        assert!(cache990.insert_record(&ClauseRecord::from_lits(990, &neg8, &pos24, 0.45, 0.3)));
        let hit = cache990.screen_implied_redundant(
            &ActiveSetKey::from_indices(990, &neg8[..7]),
            &mut mu_lo,
            &mut lam_lo,
        );
        assert!(hit);
        assert!((mu_lo[neg8[7]] - 0.45).abs() < 1e-6);

        // Hub broadcast round-trip preserves both clauses.
        let hub = SharedClauseHub::from_local(&cache990);
        let mut peer = make_dummy_cache(990);
        let mut synced = 0usize;
        hub.sync_into(&mut synced, &mut peer);
        assert_eq!(peer.len(), 2);
        assert!(peer.is_cand_infeasible(&ActiveSetKey::from_indices(990, &neg12)));
        assert!(!peer.is_cand_infeasible(&ActiveSetKey::from_indices(990, &with_pos)));
        assert!(peer.is_cand_infeasible(&ActiveSetKey::from_indices(990, &neg8)));
    }

    #[test]
    fn test_clause_revival_eq_k_gt_8_m_gt_128_and_unshifted_sparsity() {
        // 1. `m = 160 > 128`, `k = 14 > 8`, diagonal H (`h_diag_safe && n_eq == 0`):
        //    Active rows 0..14 are orthonormal, row 0 has `b[0] = 1.0` (const-infeasible dual),
        //    rows 1..14 are strictly orthogonal to row 0 -> unshifted solve + exact ortho zero-skip
        //    must learn a 1-literal unit clause `N={0}, P={}` instead of failing on `k > 8` or `pos_lits`!
        let (n, m, p) = (20usize, 160usize, 4usize);
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let mut a = vec![0.0f64; m * n];
        let mut b = vec![0.5f64; m];
        for i in 0..m {
            let col = i % n;
            a[i * n + col] = if (i / n) % 2 == 0 { 1.0 } else { -1.0 };
        }
        b[0] = 2.0;
        let raw = make_raw(
            n,
            m,
            p,
            h,
            vec![0.0; n],
            vec![0.0; n * p],
            a,
            b,
            vec![0.0; m * p],
            vec![-1.0; p],
            vec![1.0; p],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut ws = crate::kkt::KktWorkspace::new(&prob);
        assert!(ws.pre.h_diag_safe);
        assert!(ws.cache.clause_cache.exact_ortho_zero_skip);
        assert_eq!(ws.cache.clause_cache.max_pos_lits, 120);
        let active_14: Vec<usize> = (0..14).collect();
        let mut eye14 = vec![0.0f64; 14 * 14];
        for i in 0..14 {
            eye14[i * 14 + i] = 1.0;
        }
        assert!(
            ws.cache.clause_cache.learn_from_const_row(
                &active_14,
                Some(Tier1TriFactor::Cholesky(&eye14)),
                ConstFail::DualSlot(0),
                &ws.pre.a_u_unit,
                &ws.pre.a_u_norms,
                &ws.pre.w_const_unit,
                &ws.pre.w_th_unit,
                &ws.pre.w_input_scale,
                ws.pre.eq.as_ref(),
                None,
            ),
            "unshifted solve + ortho zero-skip must learn on m=160, k=14"
        );
        // Must learn a SHORT clause (n_neg == 1, pruning {0} alone, not just all 14!).
        assert!(ws
            .cache
            .clause_cache
            .is_cand_infeasible(&ActiveSetKey::from_indices(m, &[0])));
        // Check `is_cand_words_infeasible` parity with `is_cand_infeasible` on M256.
        let mut words = [0u64; 3];
        words[0] = 1u64;
        assert!(ws.cache.clause_cache.is_cand_words_infeasible(&words));
        words[0] = 1u64 << 1;
        assert!(!ws.cache.clause_cache.is_cand_words_infeasible(&words));

        // 2. Dense coupled `k = 12 > 8` active block (all 12 active rows positively coupled):
        //    must learn a 12-negative-literal clause.
        let (n2, m2, p2) = (16usize, 140usize, 3usize);
        let mut h2 = vec![0.0f64; n2 * n2];
        for i in 0..n2 {
            h2[i * n2 + i] = 2.0;
            if i + 1 < n2 {
                h2[i * n2 + (i + 1)] = 0.2;
                h2[(i + 1) * n2 + i] = 0.2;
            }
        }
        let mut a2 = vec![0.0f64; m2 * n2];
        let mut b2 = vec![1.0f64; m2];
        for i in 0..12 {
            a2[i * n2 + i] = 1.0;
            if i > 0 {
                a2[i * n2 + (i - 1)] = -0.35;
            }
        }
        for i in 12..m2 {
            a2[i * n2 + (i % n2)] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        b2[0] = 2.0;
        let raw2 = make_raw(
            n2,
            m2,
            p2,
            h2,
            vec![0.0; n2],
            vec![0.0; n2 * p2],
            a2,
            b2,
            vec![0.0; m2 * p2],
            vec![-1.0; p2],
            vec![1.0; p2],
        );
        let prob2 = NormalizedProblem::from_raw(&raw2).unwrap();
        let mut ws2 = crate::kkt::KktWorkspace::new(&prob2);
        assert!(!ws2.pre.h_diag_safe);
        assert!(!ws2.cache.clause_cache.exact_ortho_zero_skip);
        let active_12: Vec<usize> = (0..12).collect();
        assert!(
            ws2.cache.clause_cache.learn_from_const_row(
                &active_12,
                None,
                ConstFail::DualSlot(0),
                &ws2.pre.a_u_unit,
                &ws2.pre.a_u_norms,
                &ws2.pre.w_const_unit,
                &ws2.pre.w_th_unit,
                &ws2.pre.w_input_scale,
                ws2.pre.eq.as_ref(),
                None,
            ),
            "coupled k=12 > 8 dense-H clause must be learned under lifted MAX_NEG_LITERALS=32"
        );
        assert!(ws2
            .cache
            .clause_cache
            .is_cand_infeasible(&ActiveSetKey::from_indices(m2, &active_12)));

        // 3. `n_eq > 0` with a near-nullspace inequality row (`s_bad ~ 1e-16` blowing up global
        //    `eq_farkas_drift`), while other rows are well-conditioned:
        //    - Clause cache MUST remain enabled via per-row `eq_w_err`/`eq_a_err`;
        //    - Clauses supported on well-conditioned rows MUST be learned;
        //    - Clauses supported on the near-nullspace row MUST fail closed!
        let (n3, m3_raw, p3) = (6usize, 13usize, 2usize);
        let mut h3 = vec![0.0f64; n3 * n3];
        for i in 0..n3 {
            h3[i * n3 + i] = 2.0;
        }
        let mut a3 = vec![0.0f64; m3_raw * n3];
        let mut b3 = vec![1.0f64; m3_raw];
        // Row 0: equality z_0 + z_1 = 0
        a3[0] = 1.0;
        a3[1] = 1.0;
        b3[0] = 0.0;
        // Row 1 (ineq 0): near-nullspace row almost parallel to A_eq -> tiny `s_0 ~ 1e-15`!
        a3[n3] = 1.0;
        a3[n3 + 1] = 1.0;
        a3[n3 + 2] = 1e-15;
        b3[1] = 1.0;
        // Rows 2..13 (ineqs 1..12): clean box inequalities on z_2..z_5
        for j in 0..4 {
            a3[(2 + 2 * j) * n3 + (2 + j)] = 1.0;
            a3[(3 + 2 * j) * n3 + (2 + j)] = -1.0;
        }
        a3[10 * n3 + 2] = 0.6;
        a3[10 * n3 + 3] = 0.8;
        a3[11 * n3 + 4] = 0.6;
        a3[11 * n3 + 5] = -0.8;
        a3[12 * n3 + 2] = -0.6;
        a3[12 * n3 + 3] = 0.8;
        // Make ineq 1 (`z_2 <= 2.0`) have positive w_const_unit so const-dual on {1} is infeasible!
        b3[2] = 2.0;
        let mut raw3 = make_raw(
            n3,
            m3_raw,
            p3,
            h3,
            vec![0.0; n3],
            vec![0.0; n3 * p3],
            a3,
            b3,
            vec![0.0; m3_raw * p3],
            vec![-1.0; p3],
            vec![1.0; p3],
        );
        raw3.n_eq = 1;
        raw3.eq = vec![0];
        let prob3 = NormalizedProblem::from_raw(&raw3).unwrap();
        let mut ws3 = crate::kkt::KktWorkspace::new(&prob3);
        let eq3 = ws3.pre.eq.as_ref().expect("eq precomp");
        assert!(eq3.valid);
        assert!(eq3.memory_bytes() >= (eq3.eq_w_err.capacity() + eq3.eq_a_err.capacity()) * 8);
        assert!(
            ws3.cache.clause_cache.is_enabled(),
            "n_eq > 0 with single near-nullspace row must keep clause cache enabled via per-row eq drift"
        );
        assert!(!ws3.cache.clause_cache.exact_ortho_zero_skip);
        assert!(
            ws3.cache.clause_cache.learn_from_const_row(
                &[1usize],
                None,
                ConstFail::DualSlot(0),
                &ws3.pre.a_u_unit,
                &ws3.pre.a_u_norms,
                &ws3.pre.w_const_unit,
                &ws3.pre.w_th_unit,
                &ws3.pre.w_input_scale,
                ws3.pre.eq.as_ref(),
                None,
            ),
            "n_eq > 0 must learn certified clause on well-conditioned row"
        );
        assert!(ws3
            .cache
            .clause_cache
            .is_cand_infeasible(&ActiveSetKey::from_indices(prob3.m_ineq, &[1])));
        // Fail closed when `eq_pre = None` on `has_eq == true`!
        ws3.cache.clause_cache.sc.z_sparse_buf = vec![(1, -1.0)];
        assert!(!ws3.cache.clause_cache.certify_and_commit_z(
            &ws3.pre.a_u_unit,
            &ws3.pre.a_u_norms,
            &ws3.pre.w_const_unit,
            &ws3.pre.w_th_unit,
            &ws3.pre.w_input_scale,
            None,
            None,
        ));
    }

    #[test]
    fn test_exact_ortho_zero_skip_underflow_soundness() {
        // Orthogonal-skip underflow regression: H = I_3, n_eq = 0, p = 1:
        //   Row 0: [1e-165, 1,  0] u <= -1
        //   Row 1: [1e-165, 0,  1] u <=  0
        //   Row 2: [0,      0, -1] u <= -2
        // Exact dot product a_0^T a_1 = 1e-330 > 0 underflows to 0.0 in f64!
        // `exact_ortho_zero_skip` MUST be disabled by `h_diag_exact_ortho_safe`, and
        // `learn_from_const_inactive_row` MUST NOT commit the false clause N={}, P={0}
        // that would falsely prune the feasible active set {1, 2}.
        let h = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let a = vec![1e-165, 1.0, 0.0, 1e-165, 0.0, 1.0, 0.0, 0.0, -1.0];
        let b = vec![-1.0, 0.0, -2.0];
        let raw = make_raw(
            3,
            3,
            1,
            h.clone(),
            vec![0.0; 3],
            vec![0.0; 3],
            a,
            b,
            vec![0.0; 3],
            vec![-1.0],
            vec![1.0],
        );
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut ws = crate::kkt::KktWorkspace::new(&prob);
        assert!(ws.pre.h_diag_safe);
        assert!(
            !ws.pre.h_diag_exact_ortho_safe,
            "tiny nonzero a_u_unit entry 1e-165 < 1e-100 must disable h_diag_exact_ortho_safe"
        );
        assert!(!ws.cache.clause_cache.exact_ortho_zero_skip);
        let _ = ws.cache.clause_cache.learn_from_const_row(
            &[],
            Some(Tier1TriFactor::Cholesky(&[])),
            ConstFail::InactiveIneq(0),
            &ws.pre.a_u_unit,
            &ws.pre.a_u_norms,
            &ws.pre.w_const_unit,
            &ws.pre.w_th_unit,
            &ws.pre.w_input_scale,
            ws.pre.eq.as_ref(),
            None,
        );
        // Active set {1, 2} has K_{1,0} = 1e-330 > 0 so row 1 MUST be in P (cannot prune {1, 2})!
        assert!(
            !ws.cache
                .clause_cache
                .is_cand_infeasible(&ActiveSetKey::from_indices(3, &[1, 2])),
            "ortho-skip regression: false clause N={{}}, P={{0}} must NEVER prune {{1, 2}}"
        );
        assert!(
            !ws.cache
                .clause_cache
                .is_cand_infeasible(&ActiveSetKey::from_indices(3, &[1])),
            "ortho-skip regression: row 1 must be in P"
        );

        // Second defense layer (`z_min_abs >= 1e-100`): even when every nonzero |a_u_unit| >= 1e-100
        // (so `exact_ortho_zero_skip == true`), a tiny |z_0| = 1e-150 with |a_{0,0}| = |a_{1,0}| = 1e-90
        // would underflow 1e-90 * 1e-90 * 1e-150 = 1e-330 to 0.0 without the `z_min_abs >= 1e-100` gate.
        let a2 = vec![1e-90, 1.0, 0.0, 1e-90, 0.0, 1.0, 0.0, 0.0, -1.0];
        let b2 = vec![-1e150, 0.0, -2.0];
        let raw2 = make_raw(
            3,
            3,
            1,
            h,
            vec![0.0; 3],
            vec![0.0; 3],
            a2,
            b2,
            vec![0.0; 3],
            vec![-1.0],
            vec![1.0],
        );
        let prob2 = NormalizedProblem::from_raw(&raw2).unwrap();
        let mut ws2 = crate::kkt::KktWorkspace::new(&prob2);
        assert!(ws2.pre.h_diag_exact_ortho_safe);
        assert!(ws2.cache.clause_cache.exact_ortho_zero_skip);
        ws2.cache.clause_cache.sc.z_sparse_buf = vec![(0, 1e-150)];
        let _ = ws2.cache.clause_cache.certify_and_commit_z(
            &ws2.pre.a_u_unit,
            &ws2.pre.a_u_norms,
            &ws2.pre.w_const_unit,
            &ws2.pre.w_th_unit,
            &ws2.pre.w_input_scale,
            ws2.pre.eq.as_ref(),
            None,
        );
        assert!(
            !ws2.cache
                .clause_cache
                .is_cand_infeasible(&ActiveSetKey::from_indices(3, &[1, 2])),
            "ortho-skip second layer: z_min_abs < 1e-100 must disable ortho skip and NEVER prune {{1, 2}}"
        );
    }
}
